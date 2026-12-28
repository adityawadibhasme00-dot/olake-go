package destination

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"runtime"
	"slices"
	"sync/atomic"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"golang.org/x/sync/errgroup"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
	"github.com/datazip-inc/olake/utils/logger"
	"github.com/datazip-inc/olake/utils/typeutils"
)

// Convert runs on the batch's goroutine. Rows become Arrow once, here, for every destination. It is
// an optimistic build: almost every batch fits the table's schema, so convert builds with it
// straight away. Only when a row doesn't fit does it detect over the batch and build again.
//
//	tableSchema = table.Schema()           atomic load, once per batch: the latest committed schema
//	raw mode → raw path, no filter; done
//	split rows into n parts               n = min(rows/256, GOMAXPROCS), at least 1; contiguous
//	build with tableSchema, in parallel:   append each value straight to its column (no per-row map)
//	                                         a key it lacks, or a value that doesn't fit → stop
//	no part stopped (almost every batch) → one record per part, same schema pointer; done
//	a part stopped                       → drop the records built so far, then:
//	detect, parts in parallel:            flatten again; note every value tableSchema can't hold; merge
//	evolvedSchema = writer.EvolveSchema(the columns seen)
//	                                       the table evolves and returns its schema, field IDs included
//	build with evolvedSchema, in parallel: every value fits

// converter turns one table's rows into Arrow records. Built once per table; read-only after, so
// every unit of the table shares it.
type converter struct {
	settings  *types.TableSettings
	allocator memory.Allocator
	metrics   *Metrics
}

// convert turns one batch of rows into Arrow records: one per part, in part order, all with one
// schema: tableSchema, or the one writer evolves the table to when the batch needs new or wider
// columns.
func (c *converter) convert(ctx context.Context, tableSchema *arrow.Schema, writer Writer,
	rows []types.RawRecord) ([]arrow.RecordBatch, error) {
	if len(rows) == 0 {
		return nil, nil
	}
	if c.settings.Raw {
		defer c.metrics.AddElapsed(&c.metrics.Build, time.Now())
		return c.convertRaw(tableSchema, rows)
	}
	parts := splitRows(rows, partCount(len(rows))) // contiguous, so part order is source order
	tableColumns := newColumns(tableSchema)

	// Almost every batch ends here: built once, with the table's schema.
	start := time.Now()
	records, misfit, err := c.buildParts(tableSchema, tableColumns, parts)
	c.metrics.AddElapsed(&c.metrics.Build, start)
	if err != nil || misfit == nil {
		return records, err
	}

	// A row needs a new or wider column: detect over the whole batch, have the table evolve, and
	// build again with the table's own schema (field IDs included): Write then writes as it is.
	evolvedSchema, err := c.evolve(ctx, writer, tableColumns, parts)
	if err != nil {
		return nil, err
	}
	start = time.Now()
	records, misfit, err = c.buildParts(evolvedSchema, newColumns(evolvedSchema), parts)
	c.metrics.AddElapsed(&c.metrics.Build, start)
	if err == nil && misfit != nil {
		// evolvedSchema holds every detected column, same type or wider, unless the engine answered
		// with a schema that ignores the proposal: a retry can't fix it.
		err = fmt.Errorf("batch doesn't fit the evolved schema: column [%s]", *misfit)
	}
	return records, err
}

// evolve detects every new or wider column the batch needs and has the table take them through
// writer. It returns the table's new schema, field IDs included.
func (c *converter) evolve(ctx context.Context, writer Writer, tableColumns *columns,
	parts [][]types.RawRecord) (*arrow.Schema, error) {
	start := time.Now()
	seen, err := c.detectParts(tableColumns, parts)
	c.metrics.AddElapsed(&c.metrics.Detect, start)
	if err != nil {
		return nil, err
	}
	logger.Infof("Table[%s]: evolving schema: %d new or wider column(s)", c.settings.Table.StreamID, len(seen))
	start = time.Now()
	evolvedSchema, err := writer.EvolveSchema(ctx, neededColumns(seen)) // an error: the table can't take it
	c.metrics.AddElapsed(&c.metrics.Evolve, start)
	c.metrics.Evolutions.Add(1)
	if err != nil {
		return nil, fmt.Errorf("failed to evolve schema: %w", err)
	}
	if evolvedSchema == nil {
		return nil, errors.New("failed to evolve schema: the destination returned no schema")
	}
	return evolvedSchema, nil
}

// partRows is the fewest rows worth a part of their own: below it, a goroutine costs more than
// it saves.
const partRows = 256

// partCount is one part per partRows rows, at most GOMAXPROCS parts.
// A small batch is one part.
// TODO: add a Pool-wide cap on parallel convert workers across writers
func partCount(rows int) int {
	return max(1, min(rows/partRows, runtime.GOMAXPROCS(0)))
}

// splitRows cuts rows into count contiguous parts, in order; their sizes differ by at most one row.
func splitRows(rows []types.RawRecord, count int) [][]types.RawRecord {
	count = max(1, min(count, len(rows)))
	parts := make([][]types.RawRecord, count)
	size, extra := len(rows)/count, len(rows)%count
	start := 0
	for partIndex := range parts {
		end := start + size
		if partIndex < extra {
			end++
		}
		parts[partIndex] = rows[start:end:end]
		start = end
	}
	return parts
}

// runPartsInParallel runs work for every part at once, waits for all of them and returns the first error.
func (c *converter) runPartsInParallel(count int, work func(partIndex int) error) error {
	var group errgroup.Group
	for partIndex := range count {
		group.Go(func() (err error) {
			defer RecoverPanic("convert["+c.settings.Table.StreamID+"]", &err)
			return work(partIndex)
		})
	}
	return group.Wait()
}

// buildParts builds one record per part, in parallel. A part stops at its first row schema can't
// hold, and the others stop at their next row; the first such column in part order is returned
// as misfit and every record built is released. misfit is nil when every row fits: a pointer, not a
// name, because a source column can be named "".
func (c *converter) buildParts(schema *arrow.Schema, tableColumns *columns, parts [][]types.RawRecord,
) (_ []arrow.RecordBatch, misfit *string, _ error) {
	records := make([]arrow.RecordBatch, len(parts))
	misfits := make([]*string, len(parts))
	var stop atomic.Bool
	err := c.runPartsInParallel(len(parts), func(partIndex int) (err error) {
		records[partIndex], misfits[partIndex], err = c.buildPart(schema, tableColumns, parts[partIndex], &stop)
		return err
	})
	for _, partMisfit := range misfits {
		if partMisfit != nil {
			misfit = partMisfit
			break
		}
	}
	if err != nil || misfit != nil {
		releaseRecords(records)
		return nil, misfit, err
	}
	return records, nil, nil
}

// buildPart appends each row's values straight to schema's builders, with no per-row map. A row with
// a key schema lacks or a value that doesn't fit its column stops the part and sets stop, so the other
// parts stop too; the builders are dropped, so a half-appended row does no harm.
//
// Builders are per column, so every row appends exactly one value to every column: filledColumns marks the
// columns a row filled, and the rest get a null. A row's OLake columns go first, so they win over a
// source column of the same name.
func (c *converter) buildPart(schema *arrow.Schema, tableColumns *columns, rows []types.RawRecord, stop *atomic.Bool,
) (arrow.RecordBatch, *string, error) {
	recordBuilder := array.NewRecordBuilder(c.allocator, schema)
	defer recordBuilder.Release()
	recordBuilder.Reserve(len(rows))
	filledColumns := make([]bool, len(tableColumns.fields))                       // the columns this row filled
	olakeColumnIndexes, sourceColumnIndexes := map[string]int{}, map[string]int{} // key → column, -1 if schema lacks it
	keepKey := func(key string) string { return key }
	// fill appends a row's non-nil values. It returns the name of a column schema lacks or a value can't go
	// in, nil when the whole row fits.
	fill := func(values map[string]any, resolveName func(string) string, columnIndexes map[string]int) (*string, error) {
		for key, value := range values {
			if value == nil {
				continue
			}
			columnIndex, ok := columnIndexes[key]
			if !ok { // first time this part sees key: resolve it once
				columnIndex = -1
				if foundIndex, exists := tableColumns.indexByName[resolveName(key)]; exists {
					columnIndex = foundIndex
				}
				columnIndexes[key] = columnIndex
			}
			if columnIndex < 0 {
				missing := resolveName(key)
				return &missing, nil
			}
			if filledColumns[columnIndex] {
				continue // this row already filled the column
			}
			isMisfit, err := appendValue(recordBuilder.Field(columnIndex), tableColumns, columnIndex, value)
			if err != nil {
				return nil, err
			}
			if isMisfit {
				return &tableColumns.fields[columnIndex].Name, nil
			}
			filledColumns[columnIndex] = true
		}
		return nil, nil //nolint:nilnil // nil is "the whole row fits", not a missing value
	}
	for rowIndex := range rows {
		if stop.Load() {
			return nil, nil, nil // another part found a misfit: this batch is built again
		}
		clear(filledColumns)
		misfit, err := fill(rows[rowIndex].OlakeColumns, keepKey, olakeColumnIndexes)
		if misfit == nil && err == nil {
			misfit, err = fill(rows[rowIndex].Data, c.settings.ResolveColumn, sourceColumnIndexes)
		}
		if misfit != nil || err != nil {
			if misfit != nil {
				stop.Store(true)
			}
			return nil, misfit, err
		}
		for columnIndex, filled := range filledColumns {
			if !filled {
				recordBuilder.Field(columnIndex).AppendNull()
			}
		}
	}
	return recordBuilder.NewRecordBatch(), nil, nil // its Schema() is schema, the pointer the table published
}

// appendValue appends value to column columnIndex: flattened (nested values as JSON text), checked with fits and
// appended by appendValueToBuilder. isMisfit: the column can't hold value without a schema change; nothing appended.
// An append error is a WriteFailure naming the column; a flatten error is returned as it is.
func appendValue(builder array.Builder, tableColumns *columns, columnIndex int, value any) (isMisfit bool, err error) {
	flattenedValue, err := typeutils.FlattenValue(value)
	if err != nil {
		return false, err
	}
	// A string column holds any string: skip TypeFromValue, whose date parse is ~5% of CPU.
	if _, isString := flattenedValue.(string); !isString || tableColumns.olakeTypes[columnIndex] != types.String {
		if !tableColumns.fits(columnIndex, typeutils.TypeFromValue(flattenedValue)) {
			return true, nil
		}
	}
	if err := appendValueToBuilder(builder, flattenedValue); err != nil {
		return false, WriteFailure(fmt.Errorf("column %s: %w", tableColumns.fields[columnIndex].Name, err))
	}
	return false, nil
}

// detectParts flattens every row again, into one reused map per part, and notes the type of
// every value the table's schema can't hold as is. The parts' findings are merged with the common ancestor.
func (c *converter) detectParts(tableColumns *columns, parts [][]types.RawRecord,
) (map[string]types.DataType, error) {
	seen := make([]map[string]types.DataType, len(parts))
	err := c.runPartsInParallel(len(parts), func(partIndex int) error {
		flattener, row := typeutils.NewFlattener(c.settings.ResolveColumn), make(map[string]any, len(tableColumns.fields))
		seen[partIndex] = map[string]types.DataType{}
		for rowIndex := range parts[partIndex] {
			if err := flattener.Flatten(&parts[partIndex][rowIndex], row); err != nil {
				return err
			}
			detectMisfitTypes(tableColumns, row, seen[partIndex])
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for _, partSeen := range seen[1:] {
		for columnName, dataType := range partSeen {
			if seenType, ok := seen[0][columnName]; ok {
				dataType = types.GetCommonAncestorType(seenType, dataType)
			}
			seen[0][columnName] = dataType
		}
	}
	return seen[0], nil
}

// detectMisfitTypes records the type of every value that tableColumns can't hold as is: a new column, or a misfit.
func detectMisfitTypes(tableColumns *columns, row map[string]any, seen map[string]types.DataType) {
	for columnName, value := range row {
		columnIndex, ok := tableColumns.indexByName[columnName]
		if _, isString := value.(string); ok && isString && tableColumns.olakeTypes[columnIndex] == types.String {
			continue // a string column holds any string
		}
		dataType := typeutils.TypeFromValue(value)
		if ok && tableColumns.fits(columnIndex, dataType) {
			continue
		}
		if seenType, exists := seen[columnName]; exists {
			dataType = types.GetCommonAncestorType(seenType, dataType) // int + string → string
		}
		seen[columnName] = dataType
	}
}

// neededColumns is what the batch needs, for Writer.EvolveSchema: every column seen, with the type
// of its values, sorted by name so every run proposes the same. The engine merges them into its
// latest schema (SchemaChanges); convert has no engine rules.
func neededColumns(seen map[string]types.DataType) []arrow.Field {
	columns := make([]arrow.Field, 0, len(seen))
	for _, columnName := range slices.Sorted(maps.Keys(seen)) {
		columns = append(columns, arrow.Field{Name: columnName, Type: ArrowType(seen[columnName]), Nullable: true})
	}
	return columns
}

// appendValueToBuilder appends one value to a column builder, converting it as earlier OLake
// versions did so existing tables get the same values. A timestamp is written in the column's own
// unit, and a NaN into a decimal column is null (as typeutils.ReformatValue makes it) instead of
// failing the batch.
func appendValueToBuilder(builder array.Builder, value any) error {
	switch builder := builder.(type) {
	case *array.BooleanBuilder:
		boolValue, err := typeutils.ReformatBool(value)
		if err != nil {
			return err
		}
		builder.Append(boolValue)
	case *array.Int32Builder:
		intValue, err := typeutils.ReformatInt32(value)
		if err != nil {
			return err
		}
		builder.Append(intValue)
	case *array.Int64Builder:
		longValue, err := typeutils.ReformatInt64(value)
		if err != nil {
			return err
		}
		builder.Append(longValue)
	case *array.Float32Builder:
		floatValue, err := typeutils.ReformatFloat32(value)
		if err != nil {
			return err
		}
		builder.Append(floatValue)
	case *array.Float64Builder:
		doubleValue, err := typeutils.ReformatFloat64(value)
		if err != nil {
			return err
		}
		builder.Append(doubleValue)
	case *array.TimestampBuilder:
		timeValue, err := typeutils.ReformatDate(value, true)
		if err != nil {
			return err
		}
		builder.Append(timestampIn(builder.Type().(*arrow.TimestampType).Unit, timeValue))
	case *array.Date32Builder:
		timeValue, err := typeutils.ReformatDate(value, true)
		if err != nil {
			return err
		}
		builder.Append(arrow.Date32(typeutils.NewDate(timeValue).EpochDays()))
	case *array.BinaryBuilder:
		bytesValue, err := typeutils.ReformatBytes(value)
		if err != nil {
			return err
		}
		builder.Append(bytesValue)
	case *array.FixedSizeBinaryBuilder:
		bytesValue, err := typeutils.ReformatBytes(value)
		if err != nil {
			return err
		}
		if width := builder.Type().(*arrow.FixedSizeBinaryType).ByteWidth; len(bytesValue) != width {
			return fmt.Errorf("fixed[%d] holds exactly %d bytes, got %d", width, width, len(bytesValue))
		}
		builder.Append(bytesValue)
	case *array.Decimal128Builder:
		decimalType := builder.Type().(*arrow.Decimal128Type)
		unscaled, err := typeutils.DecimalUnscaled(value, decimalType.Precision, decimalType.Scale)
		if err != nil {
			if isNaNDecimal(value) {
				builder.AppendNull()
				return nil
			}
			return err
		}
		builder.Append(unscaled)
	case *array.StringBuilder:
		// a map is JSON text, as convertRaw writes it
		if mapValue, ok := value.(map[string]any); ok {
			jsonBytes, err := json.Marshal(mapValue)
			if err != nil {
				return fmt.Errorf("failed to marshal map to JSON: %s", err)
			}
			builder.Append(string(jsonBytes))
		} else {
			builder.Append(utils.ConvertToString(value))
		}
	default:
		return fmt.Errorf("unsupported builder type: %T", builder)
	}
	return nil
}

// timestampIn is timestamp in a timestamp column's unit. ArrowType makes every timestamp column µs; a
// column the table already had in another unit keeps it.
func timestampIn(unit arrow.TimeUnit, timestamp time.Time) arrow.Timestamp {
	switch unit {
	case arrow.Second:
		return arrow.Timestamp(timestamp.Unix())
	case arrow.Millisecond:
		return arrow.Timestamp(timestamp.UnixMilli())
	case arrow.Nanosecond:
		return arrow.Timestamp(timestamp.UnixNano())
	}
	return arrow.Timestamp(timestamp.UnixMicro())
}

// isNaNDecimal reports whether a value a decimal column refused is a NaN, which
// typeutils.ReformatValue turns into a null (and warns once a sync).
func isNaNDecimal(value any) bool {
	_, err := typeutils.ReformatValue(types.BigDecimal, value)
	return errors.Is(err, typeutils.ErrNullValue)
}

// releaseRecords releases every non-nil record.
func releaseRecords(records []arrow.RecordBatch) {
	for _, record := range records {
		if record != nil {
			record.Release()
		}
	}
}

// convertRaw builds the fixed raw layout (normalization off): no flatten, no check against the schema, no
// evolve, no filter. tableSchema is the schema built once in tableSettings (rawSchema), with the engine's
// field IDs. One record per part, as in convert.
func (c *converter) convertRaw(tableSchema *arrow.Schema, rows []types.RawRecord) ([]arrow.RecordBatch, error) {
	fields := tableSchema.Fields()
	parts := splitRows(rows, partCount(len(rows)))
	records := make([]arrow.RecordBatch, len(parts))
	err := c.runPartsInParallel(len(parts), func(partIndex int) (err error) {
		records[partIndex], err = c.buildRawPart(tableSchema, fields, parts[partIndex])
		return err
	})
	if err != nil {
		releaseRecords(records)
		return nil, err
	}
	return records, nil
}

// buildRawPart builds one raw record: data, the OLake columns and the partition source columns.
func (c *converter) buildRawPart(tableSchema *arrow.Schema, fields []arrow.Field, rows []types.RawRecord,
) (arrow.RecordBatch, error) {
	recordBuilder := array.NewRecordBuilder(c.allocator, tableSchema)
	defer recordBuilder.Release()
	recordBuilder.Reserve(len(rows))
	for rowIndex := range rows {
		record := &rows[rowIndex]
		for columnIndex := range fields {
			columnName, builder := fields[columnIndex].Name, recordBuilder.Field(columnIndex)
			var value any
			if columnName == constants.StringifiedData {
				// encoding/json, not a faster encoder: users read data with JSON functions, so the
				// bytes must not change (sorted keys, HTML escaping, nulls kept, RFC 3339 times).
				text, err := json.Marshal(record.Data)
				if err != nil { // NaN or ±Inf fails the batch
					return nil, WriteFailure(fmt.Errorf("failed to marshal raw data: %w", err))
				}
				value = string(text)
			} else {
				var ok bool
				if value, ok = record.OlakeColumns[columnName]; !ok { // _olake_id, _op_type, _olake_timestamp, driver extras
					value = c.rawPartitionValue(record, columnName)
				}
			}
			if value == nil {
				builder.AppendNull()
				continue
			}
			if err := appendValueToBuilder(builder, value); err != nil {
				return nil, WriteFailure(fmt.Errorf("column %s: %w", columnName, err))
			}
		}
	}
	return recordBuilder.NewRecordBatch(), nil
}

// rawPartitionValue reads a partition column's value from the source row: by
// PartitionField.Source, the text as written, else by the resolved name (the two differ only when
// a source row has both keys). A column that is no partition column, or a key the row lacks, is
// null.
func (c *converter) rawPartitionValue(record *types.RawRecord, columnName string) any {
	for _, partitionField := range c.settings.Partitions {
		if partitionField.Column != columnName {
			continue
		}
		if value, ok := record.Data[partitionField.Source]; ok {
			return value
		}
		return record.Data[partitionField.Column]
	}
	return nil
}

// columns is what convert needs from a schema: built once per batch from the table's schema,
// and once more from the evolved one when the batch changes it. A few fields each, so no cache.
type columns struct {
	fields      []arrow.Field    // schema.Fields(), copied once
	indexByName map[string]int   // column name → position
	olakeTypes  []types.DataType // OlakeType of every field, for fits
}

// newColumns reads a schema once: its fields, name → position and every field's OLake type.
func newColumns(schema *arrow.Schema) *columns {
	fields := schema.Fields()
	schemaColumns := &columns{
		fields:      fields,
		indexByName: make(map[string]int, len(fields)),
		olakeTypes:  make([]types.DataType, len(fields)),
	}
	for columnIndex, schemaField := range fields {
		if _, exists := schemaColumns.indexByName[schemaField.Name]; !exists { // a duplicate name keeps its first position
			schemaColumns.indexByName[schemaField.Name] = columnIndex
		}
		schemaColumns.olakeTypes[columnIndex] = OlakeType(schemaField.Type)
	}
	return schemaColumns
}

// fits reports whether column columnIndex holds a value of type valueType without a schema change.
func (c *columns) fits(columnIndex int, valueType types.DataType) bool {
	return holds(c.fields[columnIndex].Type, c.olakeTypes[columnIndex], valueType)
}
