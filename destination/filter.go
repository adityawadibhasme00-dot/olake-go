package destination

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/compute"
	"github.com/apache/arrow-go/v18/arrow/decimal256"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/apache/arrow-go/v18/arrow/scalar"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/logger"
	"github.com/datazip-inc/olake/utils/typeutils"
)

// The stream filter runs on the finished Arrow record, with Arrow's own compute kernels: one
// boolean mask per record, then the filter kernel drops the rows. The record keeps its schema
// pointer and field IDs (FilterRecordBatch builds its result with batch.Schema()). It keeps the
// same rows as the row filter of earlier OLake versions, which ran on converted values.

// rowFilter is one table's filter, parsed once when the table opens. Each value is typed per record
// by its column in that record's schema: a column's type can change during a sync (Parquet widens
// an int column to string), and a kernel refuses a value of another type.
type rowFilter struct {
	conditions []types.FilterCondition // Column holds the destination name
	joinWithOr bool                    // OR between the conditions; AND otherwise
	allocator  memory.Allocator
	metrics    *Metrics
}

// FilterOptions say how one unit applies its table's filter.
type FilterOptions struct {
	Apply       bool // CDC, incremental, and backfill of sources that can't push the filter down
	KeepDeletes bool // Kafka: (<filter>) OR _op_type = 'd', since a tombstone has no filter columns
}

// compareFuncs maps a filter operator to its Arrow compare function.
var compareFuncs = map[string]string{
	"=": "equal", "!=": "not_equal",
	"<": "less", "<=": "less_equal", ">": "greater", ">=": "greater_equal",
}

// newRowFilter parses the table's filter. nil means nothing to filter: no filter, a legacy one
// (pushed down to the source's query), or a raw table (never filtered).
func newRowFilter(settings *types.TableSettings, allocator memory.Allocator, metrics *Metrics) *rowFilter {
	if settings.Raw || settings.Filter == nil || len(settings.Filter.Conditions) == 0 {
		return nil
	}
	filter := &rowFilter{
		conditions: settings.Filter.Conditions,
		joinWithOr: strings.EqualFold(strings.TrimSpace(settings.Filter.LogicalOperator), "OR"),
		allocator:  allocator,
		metrics:    metrics,
	}
	for _, condition := range filter.conditions {
		if _, ok := compareFuncs[condition.Operator]; !ok {
			// The condition matches no row, and a pushed-down filter sends the operator to the
			// source as written. The warning makes a typo visible.
			logger.Warnf("stream[%s]: unknown filter operator [%s]: the condition matches no row",
				settings.Table.StreamID, condition.Operator)
		}
	}
	return filter
}

// serialExec keeps the kernels on the calling goroutine (the batch's), so a panic inside one is
// recovered by that goroutine's own handler and the filter adds no goroutines of its own.
var serialExec = func() compute.ExecCtx {
	execCtx := compute.DefaultExecCtx()
	execCtx.NumParallel = 1
	return execCtx
}()

// apply keeps the rows the filter accepts and drops the records left empty. It returns records as
// they are when there is nothing to filter or the unit doesn't apply it. It owns records: on error
// every record, filtered or not, is released.
func (f *rowFilter) apply(ctx context.Context, records []arrow.RecordBatch, options FilterOptions,
) ([]arrow.RecordBatch, error) {
	if f == nil || !options.Apply {
		return records, nil
	}
	defer f.metrics.AddElapsed(&f.metrics.Filter, time.Now())
	ctx = compute.WithAllocator(compute.SetExecCtx(ctx, serialExec), f.allocator)
	kept := make([]arrow.RecordBatch, 0, len(records))
	for index, record := range records {
		filtered, err := f.filterRecord(ctx, record, options.KeepDeletes)
		if err != nil {
			releaseRecords(kept)
			releaseRecords(records[index+1:])
			return nil, err
		}
		if filtered != nil {
			kept = append(kept, filtered)
		}
	}
	return kept, nil
}

// filterRecord keeps the rows the filter accepts. It owns record and returns nil when no row is left.
func (f *rowFilter) filterRecord(ctx context.Context, record arrow.RecordBatch, keepDeletes bool,
) (arrow.RecordBatch, error) {
	mask, err := f.keepMask(ctx, record, keepDeletes)
	if err != nil {
		record.Release()
		return nil, err
	}
	defer mask.Release()
	// A null in the mask drops its row: FilterOptions' zero NullSelection is DropNulls.
	filtered, err := compute.FilterRecordBatch(ctx, record, mask, compute.DefaultFilterOptions())
	record.Release()
	if err != nil {
		return nil, fmt.Errorf("failed to filter records: %w", err)
	}
	if filtered.NumRows() == 0 {
		filtered.Release()
		return nil, nil //nolint:nilnil // nil is "every row filtered out", which the caller skips
	}
	return filtered, nil
}

// keepMask returns one boolean per row of record, in row order: true keeps the row, false or null
// drops it. AND and OR use Kleene logic, where a null acts as false for the final keep: null OR
// true is true, null AND false is false, and every other null stays null and drops. Nothing
// negates a joined mask, so a null never turns into a keep.
func (f *rowFilter) keepMask(ctx context.Context, record arrow.RecordBatch, keepDeletes bool,
) (arrow.Array, error) {
	var deletes compute.Datum
	// Kafka: a delete passes whatever the filter says. A row's _op_type comes with its
	// OLake columns, so a record without the column has no deletes.
	if keepDeletes && len(record.Schema().FieldIndices(constants.OpType)) > 0 {
		var err error
		if deletes, err = matchCondition(ctx, record,
			types.FilterCondition{Column: constants.OpType, Operator: "=", Value: "d"}); err != nil {
			return nil, err
		}
		// Only the rows that aren't deletes are filtered, so a record of deletes alone never
		// reads the filter's columns.
		if allTrue(deletes) {
			defer deletes.Release()
			return deletes.(*compute.ArrayDatum).MakeArray(), nil
		}
	}
	joinKernel := "and_kleene"
	if f.joinWithOr {
		joinKernel = "or_kleene"
	}
	var mask compute.Datum
	// compileFilter returns nil for no conditions, so the first one always runs.
	for conditionIndex, condition := range f.conditions {
		conditionMask, err := matchCondition(ctx, record, condition)
		if err != nil {
			releaseDatums(mask, deletes)
			return nil, err
		}
		if conditionIndex == 0 {
			mask = conditionMask
			continue
		}
		if mask, err = combine(ctx, joinKernel, mask, conditionMask); err != nil {
			releaseDatums(deletes)
			return nil, err
		}
	}
	if deletes != nil {
		var err error
		if mask, err = combine(ctx, "or_kleene", mask, deletes); err != nil {
			return nil, err
		}
	}
	defer mask.Release()
	return mask.(*compute.ArrayDatum).MakeArray(), nil // the array holds its own reference
}

// matchCondition compares one column of record with one filter value, with the same results as the
// earlier versions' row filter, which ordered values with typeutils.Compare:
//   - null = null is true; x != null and null != v are true; every other comparison with a null
//     is false. A compare kernel returns null for a null input, and null drops, so only
//     "= null", "!= null" and "!=" need more than the kernel;
//   - booleans order false < true; Arrow has no boolean ordering kernels, so both sides are
//     compared as int8;
//   - a NaN compares equal to every value (Compare finds it neither less nor greater), which the
//     IEEE compare kernels don't do, so NaN rows and NaN values are fixed up by hand;
//   - an unknown operator matches no row.
func matchCondition(ctx context.Context, record arrow.RecordBatch, condition types.FilterCondition,
) (compute.Datum, error) {
	indexes := record.Schema().FieldIndices(condition.Column)
	if len(indexes) == 0 {
		return nil, fmt.Errorf("filter column [%s] missing from schema", condition.Column)
	}
	columnType := record.Schema().Field(indexes[0]).Type
	filterValue, err := filterScalar(columnType, condition.Value)
	if err != nil {
		return nil, fmt.Errorf("failed to parse filter value for column [%s]: %w", condition.Column, err)
	}
	kernel, known := compareFuncs[condition.Operator]
	if !known {
		return allFalse(ctx, record.NumRows())
	}
	columnDatum := compute.NewDatumWithoutOwning(record.Column(indexes[0])) // borrowed: record keeps it alive
	switch {
	case !filterValue.IsValid() && condition.Operator == "=":
		return compute.CallFunction(ctx, "is_null", nil, columnDatum)
	case !filterValue.IsValid() && condition.Operator == "!=":
		return compute.CallFunction(ctx, "is_not_null", nil, columnDatum)
	case !filterValue.IsValid():
		return allFalse(ctx, record.NumRows()) // an ordering against null is false
	case isNaNScalar(filterValue):
		return matchNaNValue(ctx, columnDatum, condition.Operator, record.NumRows())
	case columnType.ID() == arrow.BOOL && condition.Operator != "=" && condition.Operator != "!=":
		if columnDatum, filterValue, err = boolsAsInt8(ctx, columnDatum, filterValue); err != nil {
			return nil, err
		}
		defer columnDatum.Release()
	}
	valueDatum := compute.NewDatum(filterValue)
	defer valueDatum.Release()
	matches, err := compute.CallFunction(ctx, kernel, nil, columnDatum, valueDatum)
	if err != nil {
		return nil, err
	}
	if isFloat(columnType) {
		if matches, err = fixNaNRows(ctx, matches, columnDatum, record.Column(indexes[0]).NullN() > 0, condition.Operator); err != nil {
			return nil, err
		}
	}
	if condition.Operator != "!=" {
		return matches, nil
	}
	// null != v is true; the kernel says null.
	nulls, err := compute.CallFunction(ctx, "is_null", nil, columnDatum)
	if err != nil {
		matches.Release()
		return nil, err
	}
	return combine(ctx, "or_kleene", matches, nulls)
}

// equalOrdering reports whether an operator is true for two values that compare equal.
func equalOrdering(operator string) bool {
	return operator == "=" || operator == "<=" || operator == ">="
}

// matchNaNValue is the mask for a NaN filter value: every non-null row compares equal to it, and
// a null row only matches "!=".
func matchNaNValue(ctx context.Context, columnDatum compute.Datum, operator string, rowCount int64) (compute.Datum, error) {
	switch {
	case equalOrdering(operator):
		return compute.CallFunction(ctx, "is_not_null", nil, columnDatum)
	case operator == "!=":
		return compute.CallFunction(ctx, "is_null", nil, columnDatum)
	}
	return allFalse(ctx, rowCount)
}

// fixNaNRows makes the NaN rows of a float column compare equal to any value: true for =, <= and
// >=, false for !=; < and > are already false. It releases matches.
func fixNaNRows(ctx context.Context, matches, columnDatum compute.Datum, hasNulls bool, operator string,
) (compute.Datum, error) {
	var joinKernel string
	switch {
	case equalOrdering(operator):
		joinKernel = "or_kleene" // matches OR nanMask
	case operator == "!=":
		joinKernel = "and_not_kleene" // matches AND NOT nanMask
	default:
		return matches, nil
	}
	nanMask, err := nanRows(ctx, columnDatum, hasNulls)
	if err != nil {
		matches.Release()
		return nil, err
	}
	return combine(ctx, joinKernel, matches, nanMask)
}

// nanRows is true for the rows that hold a NaN. is_nan reads the value slot even of a null row,
// so with nulls it is joined with is_not_null: a null row is never a NaN.
func nanRows(ctx context.Context, columnDatum compute.Datum, hasNulls bool) (compute.Datum, error) {
	nanMask, err := compute.CallFunction(ctx, "is_nan", nil, columnDatum)
	if err != nil || !hasNulls {
		return nanMask, err
	}
	valid, err := compute.CallFunction(ctx, "is_not_null", nil, columnDatum)
	if err != nil {
		nanMask.Release()
		return nil, err
	}
	return combine(ctx, "and_kleene", nanMask, valid)
}

// filterScalar types a filter value for a column of type columnType: typeutils.ParseFilterValue with the
// column's OLake type, then an Arrow scalar of type columnType, because a kernel refuses a timestamp of
// another zone. A time becomes microseconds in the column's zone; a decimal becomes a decimal128 at the column's
// precision and scale when it fits there, else (more digits than the column keeps) an exact
// decimal256 that the kernel widens the column to, so both compare exactly; bytes of another
// width than a fixed column's are binary, which the kernel compares byte by byte. A null value
// (typeutils.ErrNullValue) is a null scalar of type columnType.
func filterScalar(columnType arrow.DataType, value any) (scalar.Scalar, error) {
	parsed, err := typeutils.ParseFilterValue(OlakeType(columnType), value)
	switch {
	case errors.Is(err, typeutils.ErrNullValue) || (err == nil && parsed == nil):
		return scalar.MakeNullScalar(columnType), nil
	case err != nil:
		return nil, err
	}
	switch typedValue := parsed.(type) {
	case time.Time:
		if timestampType, ok := columnType.(*arrow.TimestampType); ok {
			return scalar.NewTimestampScalar(timestampIn(timestampType.Unit, typedValue), columnType), nil
		}
	case typeutils.Date:
		if columnType.ID() == arrow.DATE32 {
			return scalar.NewDate32Scalar(arrow.Date32(typedValue.EpochDays())), nil
		}
	case typeutils.DateTime:
		if timestampType, ok := columnType.(*arrow.TimestampType); ok {
			return scalar.NewTimestampScalar(timestampIn(timestampType.Unit, typedValue.Time), columnType), nil
		}
	case typeutils.Decimal:
		return decimalScalar(columnType, typedValue)
	case []byte:
		if fixed, ok := columnType.(*arrow.FixedSizeBinaryType); ok && len(typedValue) != fixed.ByteWidth {
			return scalar.MakeScalarParam(typedValue, arrow.BinaryTypes.Binary)
		}
	}
	return scalar.MakeScalarParam(parsed, columnType)
}

// decimalScalar is decimalValue as a scalar to compare with a decimal column of type columnType.
func decimalScalar(columnType arrow.DataType, decimalValue typeutils.Decimal) (scalar.Scalar, error) {
	if decimalColumn, ok := columnType.(*arrow.Decimal128Type); ok {
		if unscaled, err := typeutils.DecimalUnscaled(decimalValue, decimalColumn.Precision, decimalColumn.Scale); err == nil {
			return scalar.NewDecimal128Scalar(unscaled, columnType), nil
		}
	}
	isDecimal, precision, scale := types.IsDecimal(decimalValue.Type())
	if !isDecimal {
		return nil, fmt.Errorf("filter value [%s] is not a decimal", decimalValue)
	}
	unscaled, err := typeutils.DecimalUnscaled(decimalValue, precision, scale)
	if err != nil {
		return nil, err
	}
	decimalType := &arrow.Decimal256Type{Precision: precision, Scale: scale}
	return scalar.NewDecimal256Scalar(decimal256.FromDecimal128(unscaled), decimalType), nil
}

// isFloat reports whether columnType is a float column, the only kind with NaN values.
func isFloat(columnType arrow.DataType) bool {
	return columnType.ID() == arrow.FLOAT32 || columnType.ID() == arrow.FLOAT64
}

// isNaNScalar reports whether a filter value is a float NaN.
func isNaNScalar(value scalar.Scalar) bool {
	switch typedValue := value.(type) {
	case *scalar.Float32:
		return math.IsNaN(float64(typedValue.Value))
	case *scalar.Float64:
		return math.IsNaN(typedValue.Value)
	}
	return false
}

// allFalse is a boolean array of rowCount false values: the mask of a condition that matches no row.
func allFalse(ctx context.Context, rowCount int64) (compute.Datum, error) {
	builder := array.NewBooleanBuilder(compute.GetAllocator(ctx))
	defer builder.Release()
	builder.AppendEmptyValues(int(rowCount))
	values := builder.NewArray()
	defer values.Release()
	return compute.NewDatum(values), nil
}

// allTrue reports whether every value of a boolean mask is true (no false, no null).
func allTrue(maskDatum compute.Datum) bool {
	maskArray := maskDatum.(*compute.ArrayDatum).MakeArray()
	defer maskArray.Release()
	mask := maskArray.(*array.Boolean)
	if mask.NullN() > 0 {
		return false
	}
	for rowIndex := range mask.Len() {
		if !mask.Value(rowIndex) {
			return false
		}
	}
	return true
}

// combine calls a two-input boolean kernel (and_kleene, or_kleene, and_not_kleene) and releases
// both inputs.
func combine(ctx context.Context, kernel string, left, right compute.Datum) (compute.Datum, error) {
	defer left.Release()
	defer right.Release()
	return compute.CallFunction(ctx, kernel, nil, left, right)
}

// boolsAsInt8 casts a boolean column and a boolean value to int8: false = 0, true = 1, so the
// ordering kernels see false < true. The returned column is owned by the caller.
func boolsAsInt8(ctx context.Context, columnDatum compute.Datum, filterValue scalar.Scalar,
) (compute.Datum, scalar.Scalar, error) {
	int8Column, err := compute.CastDatum(ctx, columnDatum, compute.SafeCastOptions(arrow.PrimitiveTypes.Int8))
	if err != nil {
		return nil, nil, err
	}
	boolValue, ok := filterValue.(*scalar.Boolean)
	if !ok {
		int8Column.Release()
		return nil, nil, fmt.Errorf("boolean column compared with a %s value", filterValue.DataType())
	}
	var intValue int8
	if boolValue.Value {
		intValue = 1
	}
	return int8Column, scalar.NewInt8Scalar(intValue), nil
}

// releaseDatums releases every datum that is set.
func releaseDatums(datums ...compute.Datum) {
	for _, datum := range datums {
		if datum != nil {
			datum.Release()
		}
	}
}
