package filewriter

import (
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/parquet"
	"github.com/apache/arrow-go/v18/parquet/pqarrow"
	"github.com/apache/arrow-go/v18/parquet/schema"

	"github.com/datazip-inc/olake/types"
)

type wantColumn struct {
	physical parquet.Type
	logical  string // LogicalType().String(); "" = no annotation
	length   int    // fixed length; 0 = not fixed
	required bool
}

func checkColumns(t *testing.T, parquetSchema *schema.Schema, want map[string]wantColumn) {
	t.Helper()
	if parquetSchema.NumColumns() != len(want) {
		t.Fatalf("%d columns, want %d", parquetSchema.NumColumns(), len(want))
	}
	for name, expected := range want {
		columnIndex := parquetSchema.ColumnIndexByName(name)
		if columnIndex < 0 {
			t.Errorf("column %s missing", name)
			continue
		}
		parquetColumn := parquetSchema.Column(columnIndex)
		if parquetColumn.PhysicalType() != expected.physical {
			t.Errorf("%s: physical %s, want %s", name, parquetColumn.PhysicalType(), expected.physical)
		}
		logical := ""
		if logicalType := parquetColumn.LogicalType(); logicalType != nil && logicalType.IsValid() && !logicalType.IsNone() {
			logical = logicalType.String()
		}
		if logical != expected.logical {
			t.Errorf("%s: logical %q, want %q", name, logical, expected.logical)
		}
		if expected.length > 0 && parquetColumn.TypeLength() != expected.length {
			t.Errorf("%s: length %d, want %d", name, parquetColumn.TypeLength(), expected.length)
		}
		if got := parquetColumn.SchemaNode().RepetitionType() == parquet.Repetitions.Required; got != expected.required {
			t.Errorf("%s: required %v, want %v", name, got, expected.required)
		}
	}
}

func TestSchema(t *testing.T) {
	arrowSchema := allTypes(true)
	parquetSchema, err := ParquetSchema(arrowSchema, true)
	if err != nil {
		t.Fatal(err)
	}
	if parquetSchema.Root().Name() != "table" {
		t.Errorf("root %q", parquetSchema.Root().Name())
	}
	tsUTC := schema.NewTimestampLogicalType(true, schema.TimeUnitMicros).String()
	checkColumns(t, parquetSchema, map[string]wantColumn{
		"_olake_id": {physical: parquet.Types.ByteArray, logical: schema.StringLogicalType{}.String(), required: true},
		"b":         {physical: parquet.Types.Boolean},
		"i32":       {physical: parquet.Types.Int32, logical: schema.NewIntLogicalType(32, true).String()},
		"i64":       {physical: parquet.Types.Int64, logical: schema.NewIntLogicalType(64, true).String()},
		"f32":       {physical: parquet.Types.Float},
		"f64":       {physical: parquet.Types.Double},
		"s":         {physical: parquet.Types.ByteArray, logical: schema.StringLogicalType{}.String()},
		"bin":       {physical: parquet.Types.ByteArray},
		"fixed":     {physical: parquet.Types.FixedLenByteArray, length: 16},
		"ts":        {physical: parquet.Types.Int64, logical: tsUTC},
		"d":         {physical: parquet.Types.Int32, logical: schema.DateLogicalType{}.String()},
		"dec9":      {physical: parquet.Types.Int32, logical: schema.NewDecimalLogicalType(9, 2).String()},
		"dec18":     {physical: parquet.Types.Int64, logical: schema.NewDecimalLogicalType(18, 4).String()},
		"dec25":     {physical: parquet.Types.FixedLenByteArray, logical: schema.NewDecimalLogicalType(25, 0).String(), length: 11},
		"dec38":     {physical: parquet.Types.FixedLenByteArray, logical: schema.NewDecimalLogicalType(38, 10).String(), length: 16},
	})
	// Arrow order and the fields' IDs are kept.
	for columnIndex, field := range arrowSchema.Fields() {
		if parquetColumn := parquetSchema.Column(columnIndex); parquetColumn.Name() != field.Name || int(parquetColumn.SchemaNode().FieldID()) != columnIndex+1 {
			t.Errorf("column %d: %s with ID %d, want %s with ID %d", columnIndex, parquetColumn.Name(), parquetColumn.SchemaNode().FieldID(), field.Name, columnIndex+1)
		}
	}

	// Without a time zone a timestamp is not UTC-adjusted; without an ID a column has -1; with
	// JSONKey a string column is annotated JSON.
	other, err := ParquetSchema(arrow.NewSchema([]arrow.Field{
		{Name: "zeta", Type: &arrow.TimestampType{Unit: arrow.Microsecond}, Nullable: true},
		{Name: "data", Type: arrow.BinaryTypes.String, Metadata: arrow.NewMetadata([]string{JSONKey}, []string{"true"})},
	}, nil), true)
	if err != nil {
		t.Fatal(err)
	}
	checkColumns(t, other, map[string]wantColumn{
		"zeta": {physical: parquet.Types.Int64, logical: schema.NewTimestampLogicalType(false, schema.TimeUnitMicros).String()},
		"data": {physical: parquet.Types.ByteArray, logical: schema.JSONLogicalType{}.String(), required: true},
	})
	for columnIndex := range other.NumColumns() {
		if id := other.Column(columnIndex).SchemaNode().FieldID(); id != -1 {
			t.Errorf("%s: field ID %d for a field without one", other.Column(columnIndex).Name(), id)
		}
	}
	if got := other.Column(0).Name(); got != "zeta" {
		t.Errorf("first column %s: the Arrow order is kept, not sorted", got)
	}
}

// Iceberg's files carry INT32 and INT64 without the INT annotation, as Iceberg's own writer does.
func TestSchemaIntsWithoutAnnotation(t *testing.T) {
	parquetSchema, err := ParquetSchema(allTypes(true), false)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"i32", "i64"} {
		logicalType := parquetSchema.Column(parquetSchema.ColumnIndexByName(name)).LogicalType()
		if logicalType != nil && logicalType.IsValid() && !logicalType.IsNone() {
			t.Errorf("%s: annotation %s, want none", name, logicalType)
		}
	}
}

func TestDecimalWidths(t *testing.T) {
	// pqarrow writes a wide decimal's bytes at its own width; the column must have that width.
	for precision := int32(1); precision <= 38; precision++ {
		if got, want := types.DecimalBytes(precision), pqarrow.DecimalSize(precision); got != want {
			t.Errorf("precision %d: %d bytes, pqarrow writes %d", precision, got, want)
		}
	}
	for precision, want := range map[int32]parquet.Type{
		1: parquet.Types.Int32, 9: parquet.Types.Int32, 10: parquet.Types.Int64, 18: parquet.Types.Int64,
		19: parquet.Types.FixedLenByteArray, 38: parquet.Types.FixedLenByteArray,
	} {
		parquetSchema, err := ParquetSchema(arrow.NewSchema([]arrow.Field{{Name: "d", Type: &arrow.Decimal128Type{Precision: precision, Scale: 0}}}, nil), false)
		if err != nil {
			t.Fatal(err)
		}
		if got := parquetSchema.Column(0).PhysicalType(); got != want {
			t.Errorf("precision %d: %s, want %s", precision, got, want)
		}
	}
}

func TestSchemaErrors(t *testing.T) {
	for _, field := range []arrow.Field{
		{Name: "list", Type: arrow.ListOf(arrow.PrimitiveTypes.Int32)},
		{Name: "struct", Type: arrow.StructOf(arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int32})},
		{Name: "ms", Type: &arrow.TimestampType{Unit: arrow.Millisecond, TimeZone: "UTC"}},
		{Name: "time_ns", Type: arrow.FixedWidthTypes.Time64ns},
		{Name: "u8", Type: arrow.PrimitiveTypes.Uint8},
		withID(arrow.Field{Name: "bad id", Type: arrow.PrimitiveTypes.Int32}, 0),
	} {
		if field.Name == "bad id" {
			field.Metadata = arrow.NewMetadata([]string{FieldIDKey}, []string{"x1"})
		}
		arrowSchema := arrow.NewSchema([]arrow.Field{field}, nil)
		if _, err := ParquetSchema(arrowSchema, true); err == nil {
			t.Errorf("%s: no error", field.Name)
		}
	}
}
