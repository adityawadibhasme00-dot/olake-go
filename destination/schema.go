package destination

import (
	"fmt"

	"github.com/apache/arrow-go/v18/arrow"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/types"
)

// ArrowType is the OLake → Arrow type map convert builds records with. Every engine must store each
// of these Arrow types as is; a type an engine would change sends every batch down convert's slow
// path. Decimal(p,s) becomes decimal128(p, s) and fixed_binary(n) fixed_size_binary(n). A date is
// date32 and a date-time without zone a µs timestamp without zone. Anything else (string, object,
// array, null, unknown, a type OLake doesn't declare) travels as a string: nested values are JSON
// text.
func ArrowType(dataType types.DataType) arrow.DataType {
	switch dataType {
	case types.Bool:
		return arrow.FixedWidthTypes.Boolean
	case types.Int32:
		return arrow.PrimitiveTypes.Int32
	case types.Int64:
		return arrow.PrimitiveTypes.Int64
	case types.Float32:
		return arrow.PrimitiveTypes.Float32
	case types.Float64:
		return arrow.PrimitiveTypes.Float64
	case types.Timestamp, types.TimestampMilli, types.TimestampMicro, types.TimestampNano:
		return arrow.FixedWidthTypes.Timestamp_us // µs, UTC: Iceberg timestamptz
	case types.Date:
		return arrow.FixedWidthTypes.Date32
	case types.DateTime:
		return &arrow.TimestampType{Unit: arrow.Microsecond} // no zone: Iceberg timestamp
	case types.Binary:
		return arrow.BinaryTypes.Binary
	}
	if isDecimal, precision, scale := types.IsDecimal(dataType); isDecimal {
		return &arrow.Decimal128Type{Precision: precision, Scale: scale}
	}
	if width, isFixed := types.FixedBinaryWidth(dataType); isFixed {
		return &arrow.FixedSizeBinaryType{ByteWidth: width}
	}
	return arrow.BinaryTypes.String
}

// OlakeType is the reverse of ArrowType. A timestamp with a zone reads back as timestamp_micro, the
// type earlier OLake versions gave an Iceberg timestamptz, and one without a zone as a date-time. An
// Arrow type ArrowType never makes (a column created outside OLake) is Unknown: no value fits it.
func OlakeType(arrowType arrow.DataType) types.DataType {
	switch arrowType.ID() {
	case arrow.BOOL:
		return types.Bool
	case arrow.INT32:
		return types.Int32
	case arrow.INT64:
		return types.Int64
	case arrow.FLOAT32:
		return types.Float32
	case arrow.FLOAT64:
		return types.Float64
	case arrow.TIMESTAMP:
		if arrowType.(*arrow.TimestampType).TimeZone == "" {
			return types.DateTime
		}
		return types.TimestampMicro
	case arrow.DATE32:
		return types.Date
	case arrow.BINARY:
		return types.Binary
	case arrow.FIXED_SIZE_BINARY:
		return types.FixedBinaryOf(arrowType.(*arrow.FixedSizeBinaryType).ByteWidth)
	case arrow.DECIMAL128:
		decimalType := arrowType.(*arrow.Decimal128Type)
		return types.DecimalOf(int(decimalType.Precision), int(decimalType.Scale))
	case arrow.STRING:
		return types.String
	}
	return types.Unknown
}

// StartingSchema is the schema a new table is created with: the columns the stream writes (OLake
// columns and the selected ones), each nullable, sorted by name, with no field IDs: the engine adds
// its own. With normalization off, the selected partition source columns and the data column, which
// holds the whole row as JSON text. Whether a column is required is the engine's choice.
func StartingSchema(settings *types.TableSettings) *arrow.Schema {
	columns := settings.WrittenColumns()
	fields := make([]arrow.Field, 0, len(columns)+1)
	for _, column := range columns {
		fields = append(fields, arrow.Field{Name: column.Name, Type: ArrowType(column.Type), Nullable: true})
	}
	if settings.Raw {
		fields = append(fields, arrow.Field{Name: constants.StringifiedData, Type: arrow.BinaryTypes.String, Nullable: true})
	}
	return arrow.NewSchema(fields, nil)
}

// SchemaChanges is the one type rule of every table: what table needs to also take the columns a
// batch needs. Each engine calls it under its table's lock, against its latest schema, so a column
// another Writer added or widened meanwhile is taken as it is. In columns' order:
//
//	a column table lacks                   → added, nullable, no field ID (the engine assigns it)
//	a column whose type holds the new one  → nothing (holds: OLake's type tree)
//	any other column                       → widened to the common ancestor, same name and metadata
//
// It fails on a type OLake doesn't write and on two types no column type holds. Whether the
// engine may make a change (Iceberg widens int → long only, for one) is the engine's check.
func SchemaChanges(table *arrow.Schema, columns []arrow.Field) ([]arrow.Field, error) {
	var changes []arrow.Field
	for _, column := range columns {
		indexes := table.FieldIndices(column.Name)
		if len(indexes) > 0 && arrow.TypeEqual(table.Field(indexes[0]).Type, column.Type) {
			continue // the column as it is: a type OLake doesn't write too (Iceberg uuid, time)
		}
		valueType := OlakeType(column.Type)
		if valueType == types.Unknown || len(indexes) == 0 && !arrow.TypeEqual(ArrowType(valueType), column.Type) {
			// A new column is created with its type; an existing one only needs to know the value's.
			return nil, fmt.Errorf("column %q: type %s is not one OLake writes", column.Name, column.Type)
		}
		if len(indexes) == 0 {
			changes = append(changes, arrow.Field{Name: column.Name, Type: column.Type, Nullable: true})
			continue
		}
		tableField := table.Field(indexes[0])
		tableType := OlakeType(tableField.Type)
		if holds(tableField.Type, tableType, valueType) {
			continue
		}
		// Two fixed_binary widths meet at the family's pattern, which is no column type.
		wider := types.GetCommonAncestorType(tableType, valueType)
		if tableType == types.Unknown || wider == types.Unknown || wider == types.FixedBinary {
			return nil, fmt.Errorf("column %q: no column type holds both %s and %s", column.Name, tableField.Type, column.Type)
		}
		tableField.Type = ArrowType(wider)
		changes = append(changes, tableField)
	}
	return changes, nil
}

// EvolvedSchema is table with SchemaChanges applied: a widened column in place, a new one appended.
// It returns table itself, the same pointer, when nothing changes, and the changes.
func EvolvedSchema(table *arrow.Schema, columns []arrow.Field) (*arrow.Schema, []arrow.Field, error) {
	changes, err := SchemaChanges(table, columns)
	if err != nil || len(changes) == 0 {
		return table, nil, err
	}
	fields := table.Fields()
	for _, change := range changes {
		if indexes := table.FieldIndices(change.Name); len(indexes) > 0 {
			fields[indexes[0]] = change
		} else {
			fields = append(fields, change)
		}
	}
	metadata := table.Metadata()
	return arrow.NewSchema(fields, &metadata), changes, nil
}

// holds reports whether a column of arrowType, OLake type columnType, takes a value of valueType
// as it is:
//   - valueType is the column's own value type: a fixed_binary(n) column holds binary values, since a
//     value can't show its width (types.DataType.ValueType);
//   - or their common ancestor is the column's type: an int into a long column, an int into a
//     string column. Compared as Arrow types, as Iceberg compares after its own mapping: the four
//     timestamp kinds are all µs (ArrowType), so time.Now(), detected as nanoseconds on Linux,
//     fits a column read back as timestamp_micro;
//   - or valueType is any timestamp and the column is any timestamp (µs or ns, with or without zone):
//     convert writes the value in the column's unit.
func holds(arrowType arrow.DataType, columnType, valueType types.DataType) bool {
	if valueType == columnType || valueType == columnType.ValueType() {
		return true
	}
	if arrowType.ID() == arrow.TIMESTAMP && isTimestamp(valueType) {
		return true
	}
	wider := types.GetCommonAncestorType(columnType, valueType)
	return wider == columnType || arrow.TypeEqual(ArrowType(wider), arrowType)
}

// isTimestamp reports whether dataType is one of OLake's timestamp types.
func isTimestamp(dataType types.DataType) bool {
	switch dataType {
	case types.Timestamp, types.TimestampMilli, types.TimestampMicro, types.TimestampNano:
		return true
	}
	return false
}
