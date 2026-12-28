package iceberg

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"strconv"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/extensions"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/apache/arrow-go/v18/parquet"
	"github.com/apache/arrow-go/v18/parquet/file"
	"github.com/apache/arrow-go/v18/parquet/pqarrow"
	"github.com/apache/arrow-go/v18/parquet/schema"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
)

// icebergTypes are the Iceberg types the engine reads and writes, with their Arrow type.
var icebergTypes = []struct {
	name      string
	arrowType arrow.DataType
}{
	{"boolean", arrow.FixedWidthTypes.Boolean},
	{"int", arrow.PrimitiveTypes.Int32},
	{"long", arrow.PrimitiveTypes.Int64},
	{"float", arrow.PrimitiveTypes.Float32},
	{"double", arrow.PrimitiveTypes.Float64},
	{"string", arrow.BinaryTypes.String},
	{"binary", arrow.BinaryTypes.Binary},
	{"timestamptz", &arrow.TimestampType{Unit: arrow.Microsecond, TimeZone: "UTC"}},
	{"timestamp", &arrow.TimestampType{Unit: arrow.Microsecond}},
	{"timestamptz_ns", &arrow.TimestampType{Unit: arrow.Nanosecond, TimeZone: "UTC"}},
	{"timestamp_ns", &arrow.TimestampType{Unit: arrow.Nanosecond}},
	{"date", arrow.FixedWidthTypes.Date32},
	{"time", arrow.FixedWidthTypes.Time64us},
	{"uuid", extensions.NewUUIDType()},
	{"fixed[1]", &arrow.FixedSizeBinaryType{ByteWidth: 1}},
	{"fixed[16]", &arrow.FixedSizeBinaryType{ByteWidth: 16}},
	{"decimal(1, 0)", &arrow.Decimal128Type{Precision: 1, Scale: 0}},
	{"decimal(9, 2)", &arrow.Decimal128Type{Precision: 9, Scale: 2}},
	{"decimal(18, 18)", &arrow.Decimal128Type{Precision: 18, Scale: 18}},
	{"decimal(38, 10)", &arrow.Decimal128Type{Precision: 38, Scale: 10}},
}

func TestArrowTypeOf(t *testing.T) {
	for _, typeCase := range icebergTypes {
		got, err := arrowTypeOf(typeCase.name)
		require.NoError(t, err, typeCase.name)
		assert.True(t, arrow.TypeEqual(typeCase.arrowType, got), "%s: got %s, want %s", typeCase.name, got, typeCase.arrowType)
		back, err := icebergTypeOf(got)
		require.NoError(t, err, typeCase.name)
		assert.Equal(t, typeCase.name, back, "round trip")
	}
	for _, refused := range []string{
		"", "variant", "unknown", "geometry", "geography", "struct<1: a: int>", "list<int>",
		"map<string, int>", "decimal(39, 0)", "decimal(5, 6)", "fixed[0]", "fixed[x]", "Long", "timestamp_ms",
	} {
		_, err := arrowTypeOf(refused)
		assert.Error(t, err, "%q", refused)
	}
	for _, refused := range []arrow.DataType{
		arrow.PrimitiveTypes.Int8, arrow.PrimitiveTypes.Uint32, arrow.BinaryTypes.LargeString,
		arrow.BinaryTypes.LargeBinary, arrow.FixedWidthTypes.Time64ns, arrow.FixedWidthTypes.Time32ms,
		arrow.FixedWidthTypes.Timestamp_s, arrow.FixedWidthTypes.Timestamp_ms, arrow.FixedWidthTypes.Date64,
		&arrow.Decimal256Type{Precision: 40, Scale: 0}, arrow.ListOf(arrow.PrimitiveTypes.Int32),
		arrow.StructOf(arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int32}), arrow.Null,
	} {
		_, err := icebergTypeOf(refused)
		assert.Error(t, err, "%s", refused)
	}
}

// allTypesSchema is a table with one column of every Iceberg type the engine handles, field IDs
// that are not column positions, and some columns required.
func allTypesSchema() *proto.IcebergSchema {
	icebergSchema := &proto.IcebergSchema{SchemaId: 4, IdentifierFieldIds: []int32{100}}
	for index, typeCase := range icebergTypes {
		icebergSchema.Fields = append(icebergSchema.Fields, &proto.IcebergField{
			Id:       int32(100 + 3*index), // #nosec G115 -- a few dozen columns
			Name:     "c_" + strconv.Itoa(index),
			Type:     typeCase.name,
			Required: index%3 == 0,
		})
	}
	return icebergSchema
}

func TestArrowSchemaWithIDs(t *testing.T) {
	icebergSchema := allTypesSchema()
	tableSchema, err := publishedSchema(icebergSchema)
	require.NoError(t, err)
	require.Equal(t, len(icebergSchema.Fields), tableSchema.NumFields())
	for index, field := range tableSchema.Fields() {
		want := icebergSchema.Fields[index]
		assert.Equal(t, want.Name, field.Name, "table column order")
		assert.True(t, arrow.TypeEqual(icebergTypes[index].arrowType, field.Type), field.Name)
		assert.Equal(t, !want.Required, field.Nullable, field.Name)
		id, ok := fieldID(field)
		require.True(t, ok, field.Name)
		assert.Equal(t, int(want.Id), id, field.Name)
		parquetFieldID, _ := field.Metadata.GetValue("PARQUET:field_id")
		assert.Equal(t, strconv.Itoa(int(want.Id)), parquetFieldID)
	}

	empty, err := publishedSchema(&proto.IcebergSchema{})
	require.NoError(t, err)
	assert.Zero(t, empty.NumFields())

	for _, testCase := range []struct {
		name   string
		schema *proto.IcebergSchema
		err    string
	}{
		{"nil", nil, "no iceberg schema"},
		{"no field ID", &proto.IcebergSchema{Fields: []*proto.IcebergField{{Name: "a", Type: "int"}}}, `"a" has no field ID`},
		{"negative field ID", &proto.IcebergSchema{Fields: []*proto.IcebergField{{Id: -1, Name: "a", Type: "int"}}}, `"a" has no field ID`},
		{"nested", &proto.IcebergSchema{Fields: []*proto.IcebergField{{Id: 1, Name: "s", Type: "struct<2: x: int>",
			Fields: []*proto.IcebergField{{Id: 2, Name: "x", Type: "int"}}}}}, "nested type"},
		{"unsupported", &proto.IcebergSchema{Fields: []*proto.IcebergField{{Id: 1, Name: "v", Type: "variant"}}}, `column "v": iceberg type "variant"`},
	} {
		_, err := publishedSchema(testCase.schema)
		assert.ErrorContains(t, err, testCase.err, testCase.name)
	}
}

// TestIcebergSchemaJSON checks the JSON form against Iceberg's (spec appendix C) and that it reads
// back to the same Arrow schema.
func TestIcebergSchemaJSON(t *testing.T) {
	tableSchema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "_olake_id", Type: "string", Required: true},
		{Id: 2, Name: "amount", Type: "decimal(10, 2)"},
		{Id: 5, Name: "at", Type: "timestamptz"},
		{Id: 3, Name: "raw", Type: "fixed[16]"},
	}})
	require.NoError(t, err)
	schemaText, err := icebergSchemaJSON(tableSchema, 7, []int32{1, 99})
	require.NoError(t, err)
	assert.JSONEq(t, `{
		"type": "struct",
		"schema-id": 7,
		"identifier-field-ids": [1],
		"fields": [
			{"id": 1, "name": "_olake_id", "required": true, "type": "string"},
			{"id": 2, "name": "amount", "required": false, "type": "decimal(10, 2)"},
			{"id": 5, "name": "at", "required": false, "type": "timestamptz"},
			{"id": 3, "name": "raw", "required": false, "type": "fixed[16]"}
		]
	}`, schemaText)

	noIDs, err := icebergSchemaJSON(tableSchema, 0, nil)
	require.NoError(t, err)
	assert.NotContains(t, noIDs, "identifier-field-ids")

	t.Run("round trip of every type", func(t *testing.T) {
		icebergSchema := allTypesSchema()
		tableSchema, err := publishedSchema(icebergSchema)
		require.NoError(t, err)
		schemaText, err := icebergSchemaJSON(tableSchema, icebergSchema.SchemaId, icebergSchema.IdentifierFieldIds)
		require.NoError(t, err)
		var parsed schemaJSON
		require.NoError(t, json.Unmarshal([]byte(schemaText), &parsed))
		back := &proto.IcebergSchema{SchemaId: parsed.SchemaID, IdentifierFieldIds: parsed.IdentifierFieldIDs}
		for _, field := range parsed.Fields {
			back.Fields = append(back.Fields, &proto.IcebergField{
				Id: int32(field.ID), Name: field.Name, Type: field.Type, Required: field.Required, // #nosec G115 -- IDs below 200
			})
		}
		again, err := publishedSchema(back)
		require.NoError(t, err)
		assert.True(t, tableSchema.Equal(again), "got %s, want %s", again, tableSchema)
		assert.Equal(t, icebergSchema.IdentifierFieldIds, back.IdentifierFieldIds)
		assert.Equal(t, icebergSchema.SchemaId, back.SchemaId)
	})
	t.Run("errors", func(t *testing.T) {
		_, err := icebergSchemaJSON(arrow.NewSchema([]arrow.Field{{Name: "a", Type: arrow.PrimitiveTypes.Int32}}, nil), 0, nil)
		assert.ErrorContains(t, err, `"a" has no field ID`)
		_, err = icebergSchemaJSON(arrow.NewSchema([]arrow.Field{fieldWithID("a", arrow.PrimitiveTypes.Int8, true, 1)}, nil), 0, nil)
		assert.ErrorContains(t, err, `column "a"`)
	})
}

func TestFieldID(t *testing.T) {
	fieldWithMetadata := func(fieldIDText string) arrow.Field {
		return arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int32,
			Metadata: arrow.NewMetadata([]string{filewriter.FieldIDKey}, []string{fieldIDText})}
	}
	id, ok := fieldID(fieldWithID("a", arrow.PrimitiveTypes.Int32, true, 42))
	assert.True(t, ok)
	assert.Equal(t, 42, id)
	id, ok = fieldID(fieldWithMetadata(strconv.Itoa(math.MaxInt32)))
	assert.True(t, ok)
	assert.Equal(t, math.MaxInt32, id)

	for _, invalidID := range []string{"", "x", "0", "-3", "2147483648", "1.5"} {
		_, ok := fieldID(fieldWithMetadata(invalidID))
		assert.False(t, ok, "%q", invalidID)
	}
	_, ok = fieldID(arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int32})
	assert.False(t, ok)

	field := fieldWithID("a", arrow.BinaryTypes.String, false, 9)
	assert.Equal(t, "a", field.Name)
	assert.False(t, field.Nullable)
	assert.Equal(t, arrow.BinaryTypes.String, field.Type)
}

// changesTable is the table the changes tests propose against.
func changesTable(t *testing.T) *arrow.Schema {
	t.Helper()
	tableSchema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "_olake_id", Type: "string", Required: true},
		{Id: 2, Name: "id", Type: "long", Required: true},
		{Id: 3, Name: "n", Type: "int"},
		{Id: 4, Name: "f", Type: "float"},
		{Id: 5, Name: "d", Type: "decimal(10, 2)"},
		{Id: 6, Name: "s", Type: "string"},
		{Id: 7, Name: "ts", Type: "timestamptz"},
		{Id: 8, Name: "b", Type: "boolean"},
		{Id: 9, Name: "dt", Type: "date"},
		{Id: 10, Name: "u", Type: "uuid"},
		{Id: 11, Name: "bin", Type: "binary"},
		{Id: 12, Name: "fx", Type: "fixed[16]"},
		{Id: 13, Name: "dbl", Type: "double"},
		{Id: 14, Name: "ntz", Type: "timestamp"},
	}})
	require.NoError(t, err)
	return tableSchema
}

func proposed(name, iceType string) arrow.Field {
	dataType, err := arrowTypeOf(iceType)
	if err != nil {
		panic(err)
	}
	return arrow.Field{Name: name, Type: dataType, Nullable: true}
}

// TestChangesTypeRules checks one proposed column against each table column type: nothing to do,
// a widening, or an error the table can't take.
func TestChangesTypeRules(t *testing.T) {
	table := changesTable(t)
	const (
		none     = "nothing"
		widen    = "widen"
		conflict = "conflict"
	)
	cases := []struct {
		column, proposed, want string
	}{
		// Same type.
		{"id", "long", none}, {"n", "int", none}, {"s", "string", none}, {"dt", "date", none},
		{"u", "uuid", none}, {"fx", "fixed[16]", none}, {"ntz", "timestamp", none}, {"d", "decimal(10, 2)", none},
		// Iceberg promotions: to the common ancestor of the column's type and the value's.
		{"n", "long", widen}, {"f", "double", widen}, {"d", "decimal(12, 2)", widen}, {"d", "decimal(38, 2)", widen},
		{"f", "int", widen}, {"f", "long", widen}, {"f", "decimal(10, 2)", widen}, {"d", "decimal(10, 0)", widen},
		// The table already holds the proposed type.
		{"id", "int", none}, {"id", "boolean", none}, {"dbl", "float", none}, {"dbl", "long", none},
		{"dbl", "int", none}, {"s", "long", none}, {"s", "double", none}, {"s", "boolean", none},
		{"s", "timestamptz", none}, {"bin", "string", none}, {"bin", "fixed[16]", none}, {"bin", "long", none},
		{"fx", "binary", none}, {"d", "decimal(8, 2)", none}, {"d", "decimal(9, 1)", none},
		{"dbl", "decimal(10, 2)", none}, {"bin", "timestamptz", none},
		// Any timestamp fits any timestamp column (convert writes it in the column's unit).
		{"ts", "timestamp", none}, {"ntz", "timestamptz", none}, {"ts", "timestamptz_ns", none},
		// Anything else.
		{"id", "string", conflict}, {"id", "double", conflict}, {"n", "double", conflict}, {"n", "string", conflict},
		{"b", "int", conflict}, {"b", "string", conflict},
		{"ts", "long", conflict}, {"ts", "string", conflict},
		{"s", "binary", conflict}, {"s", "fixed[16]", conflict}, {"d", "decimal(12, 3)", conflict},
		{"d", "long", conflict}, {"d", "double", conflict},
		{"dt", "timestamptz", conflict}, {"u", "string", conflict}, {"fx", "fixed[8]", conflict},
		{"fx", "string", conflict}, {"_olake_id", "binary", conflict},
	}
	// The type a widened column gets when it is not the proposed one.
	widenedTo := map[string]arrow.DataType{
		"f<-int": arrow.PrimitiveTypes.Float64, "f<-long": arrow.PrimitiveTypes.Float64,
		"f<-decimal(10, 2)": arrow.PrimitiveTypes.Float64, "d<-decimal(10, 0)": &arrow.Decimal128Type{Precision: 12, Scale: 2},
	}
	for _, testCase := range cases {
		t.Run(testCase.column+"<-"+testCase.proposed, func(t *testing.T) {
			proposal := proposed(testCase.column, testCase.proposed)
			columnChanges, err := icebergSchemaChanges(table, []arrow.Field{proposal})
			switch testCase.want {
			case none:
				require.NoError(t, err)
				assert.Empty(t, columnChanges)
			case widen:
				require.NoError(t, err)
				require.Len(t, columnChanges, 1)
				current, _ := table.FieldsByName(testCase.column)
				want := current[0]
				want.Type = widenedTo[testCase.column+"<-"+testCase.proposed]
				if want.Type == nil {
					want.Type = proposal.Type
				}
				assert.True(t, want.Equal(columnChanges[0]), "got %s, want %s", columnChanges[0], want)
				id, ok := fieldID(columnChanges[0])
				assert.True(t, ok, "a widened column keeps its field ID")
				curID, _ := fieldID(current[0])
				assert.Equal(t, curID, id)
			case conflict:
				require.Error(t, err)
				assert.Contains(t, err.Error(), `column "`+testCase.column+`"`)
				assert.Nil(t, columnChanges)
			}
		})
	}
	t.Run("a proposed type OLake doesn't write", func(t *testing.T) {
		_, err := icebergSchemaChanges(table, []arrow.Field{{Name: "n", Type: arrow.PrimitiveTypes.Int8}})
		assert.Error(t, err)
	})
}

func TestChangesNewColumns(t *testing.T) {
	table := changesTable(t)
	creatable := []string{"boolean", "int", "long", "float", "double", "string", "binary", "timestamptz", "fixed[4]", "decimal(20, 5)"}
	for _, typeName := range creatable {
		columnChanges, err := icebergSchemaChanges(table, []arrow.Field{{Name: "new", Type: iceType(t, typeName), Nullable: false,
			Metadata: arrow.NewMetadata([]string{filewriter.FieldIDKey}, []string{"77"})}})
		require.NoError(t, err, typeName)
		require.Len(t, columnChanges, 1)
		// Added optional, without a field ID: Iceberg assigns it.
		assert.True(t, arrow.Field{Name: "new", Type: iceType(t, typeName), Nullable: true}.Equal(columnChanges[0]), typeName)
		_, hasID := fieldID(columnChanges[0])
		assert.False(t, hasID)
	}
}

// TestChangesMany checks a proposal of many columns: what it needs, in proposed order, and that
// one conflict fails it whole.
func TestChangesMany(t *testing.T) {
	table := changesTable(t)
	proposals := []arrow.Field{
		proposed("z_new", "string"),
		proposed("id", "int"),
		proposed("f", "double"),
		proposed("s", "long"),
		proposed("a_new", "decimal(12, 2)"),
		proposed("n", "long"),
	}
	columnChanges, err := icebergSchemaChanges(table, proposals)
	require.NoError(t, err)
	var names []string
	for _, field := range columnChanges {
		names = append(names, field.Name)
	}
	assert.Equal(t, []string{"z_new", "f", "a_new", "n"}, names)
	assert.True(t, arrow.TypeEqual(arrow.PrimitiveTypes.Float64, columnChanges[1].Type))
	assert.True(t, arrow.TypeEqual(arrow.PrimitiveTypes.Int64, columnChanges[3].Type))

	// Proposing exactly the table needs nothing.
	columnChanges, err = icebergSchemaChanges(table, table.Fields())
	require.NoError(t, err)
	assert.Empty(t, columnChanges)
	columnChanges, err = icebergSchemaChanges(table, nil)
	require.NoError(t, err)
	assert.Empty(t, columnChanges)

	columnChanges, err = icebergSchemaChanges(table, append(proposals, proposed("ts", "long")))
	assert.Nil(t, columnChanges)
	assert.ErrorContains(t, err, `column "ts"`)

	_, err = icebergSchemaChanges(table, []arrow.Field{{Type: arrow.PrimitiveTypes.Int32}})
	assert.ErrorContains(t, err, "no name")
}

func TestDeleteSchemas(t *testing.T) {
	require.Equal(t, 2, positionDeleteSchema.NumFields())
	for index, want := range []struct {
		name      string
		arrowType arrow.DataType
		id        int
	}{
		{"file_path", arrow.BinaryTypes.String, 2147483546},
		{"pos", arrow.PrimitiveTypes.Int64, 2147483545},
	} {
		field := positionDeleteSchema.Field(index)
		assert.Equal(t, want.name, field.Name)
		assert.True(t, arrow.TypeEqual(want.arrowType, field.Type))
		assert.False(t, field.Nullable)
		id, ok := fieldID(field)
		assert.True(t, ok)
		assert.Equal(t, want.id, id)
	}

	table := changesTable(t)
	equalitySchema, err := equalityDeleteSchema(table)
	require.NoError(t, err)
	require.Equal(t, 1, equalitySchema.NumFields())
	field := equalitySchema.Field(0)
	assert.Equal(t, "_olake_id", field.Name)
	assert.False(t, field.Nullable)
	id, _ := fieldID(field)
	assert.Equal(t, 1, id)

	_, err = equalityDeleteSchema(arrow.NewSchema([]arrow.Field{fieldWithID("id", arrow.PrimitiveTypes.Int64, false, 1)}, nil))
	assert.ErrorContains(t, err, "_olake_id not found")
	_, err = equalityDeleteSchema(arrow.NewSchema([]arrow.Field{{Name: "_olake_id", Type: arrow.BinaryTypes.String}}, nil))
	assert.ErrorContains(t, err, "_olake_id has no field ID")
}

func TestParquetSchema(t *testing.T) {
	tableSchema, err := publishedSchema(allTypesSchema())
	require.NoError(t, err)
	parquetSchema, err := filewriter.ParquetSchema(tableSchema, false)
	require.NoError(t, err)
	assert.Equal(t, "table", parquetSchema.Root().Name())
	assert.Equal(t, parquet.Repetitions.Required, parquetSchema.Root().RepetitionType())
	require.Equal(t, tableSchema.NumFields(), parquetSchema.NumColumns())

	type want struct {
		physical parquet.Type
		logical  schema.LogicalType
		length   int
	}
	none := schema.NoLogicalType{}
	wants := map[string]want{
		"boolean":         {parquet.Types.Boolean, none, -1},
		"int":             {parquet.Types.Int32, none, -1}, // no INT annotation, as Iceberg's writer
		"long":            {parquet.Types.Int64, none, -1},
		"float":           {parquet.Types.Float, none, -1},
		"double":          {parquet.Types.Double, none, -1},
		"string":          {parquet.Types.ByteArray, schema.StringLogicalType{}, -1},
		"binary":          {parquet.Types.ByteArray, none, -1},
		"timestamptz":     {parquet.Types.Int64, schema.NewTimestampLogicalType(true, schema.TimeUnitMicros), -1},
		"timestamp":       {parquet.Types.Int64, schema.NewTimestampLogicalType(false, schema.TimeUnitMicros), -1},
		"timestamptz_ns":  {parquet.Types.Int64, schema.NewTimestampLogicalType(true, schema.TimeUnitNanos), -1},
		"timestamp_ns":    {parquet.Types.Int64, schema.NewTimestampLogicalType(false, schema.TimeUnitNanos), -1},
		"date":            {parquet.Types.Int32, schema.DateLogicalType{}, -1},
		"time":            {parquet.Types.Int64, schema.NewTimeLogicalType(false, schema.TimeUnitMicros), -1},
		"uuid":            {parquet.Types.FixedLenByteArray, schema.UUIDLogicalType{}, 16},
		"fixed[1]":        {parquet.Types.FixedLenByteArray, none, 1},
		"fixed[16]":       {parquet.Types.FixedLenByteArray, none, 16},
		"decimal(1, 0)":   {parquet.Types.Int32, schema.NewDecimalLogicalType(1, 0), -1},
		"decimal(9, 2)":   {parquet.Types.Int32, schema.NewDecimalLogicalType(9, 2), -1},
		"decimal(18, 18)": {parquet.Types.Int64, schema.NewDecimalLogicalType(18, 18), -1},
		"decimal(38, 10)": {parquet.Types.FixedLenByteArray, schema.NewDecimalLogicalType(38, 10), 16},
	}
	for index, field := range tableSchema.Fields() {
		column := parquetSchema.Column(index)
		expected, ok := wants[icebergTypes[index].name]
		require.True(t, ok, icebergTypes[index].name)
		assert.Equal(t, field.Name, column.Name())
		assert.Equal(t, expected.physical, column.PhysicalType(), field.Name)
		assert.True(t, expected.logical.Equals(column.LogicalType()), "%s: got %s, want %s", field.Name, column.LogicalType(), expected.logical)
		if expected.length > 0 {
			assert.Equal(t, expected.length, column.TypeLength(), field.Name)
		}
		id, _ := fieldID(field)
		assert.Equal(t, int32(id), column.SchemaNode().FieldID(), field.Name) // #nosec G115 -- IDs below 200
		repetition := parquet.Repetitions.Optional
		if !field.Nullable {
			repetition = parquet.Repetitions.Required
		}
		assert.Equal(t, repetition, column.SchemaNode().RepetitionType(), field.Name)
	}

	t.Run("delete file schemas", func(t *testing.T) {
		positionSchema, err := filewriter.ParquetSchema(positionDeleteSchema, false)
		require.NoError(t, err)
		assert.Equal(t, int32(2147483546), positionSchema.Column(0).SchemaNode().FieldID())
		assert.Equal(t, int32(2147483545), positionSchema.Column(1).SchemaNode().FieldID())
	})
	t.Run("errors", func(t *testing.T) {
		for _, field := range []arrow.Field{
			fieldWithID("int8", arrow.PrimitiveTypes.Int8, true, 1),
			fieldWithID("time_ns", arrow.FixedWidthTypes.Time64ns, true, 1),
			fieldWithID("ts_ms", arrow.FixedWidthTypes.Timestamp_ms, true, 1),
			fieldWithID("fixed_0", &arrow.FixedSizeBinaryType{ByteWidth: 0}, true, 1),
			fieldWithID("list", arrow.ListOf(arrow.PrimitiveTypes.Int32), true, 1),
		} {
			_, err := filewriter.ParquetSchema(arrow.NewSchema([]arrow.Field{field}, nil), false)
			assert.ErrorContains(t, err, field.Name)
		}
	})
}

// TestParquetRoundTrip writes a record of every type through filewriter.ParquetSchema the way the
// writer does (file.NewParquetWriter, pqarrow.WriteArrowToColumn) and reads it back with pqarrow:
// the Arrow schema read back, field IDs included, and every value must match.
func TestParquetRoundTrip(t *testing.T) {
	allocator := newCheckedAllocator(t)
	icebergSchema := allTypesSchema()
	tableSchema, err := publishedSchema(icebergSchema)
	require.NoError(t, err)
	sampleTime := time.Date(1969, 12, 31, 23, 59, 59, 999999000, time.UTC)
	samples := map[string][]any{
		"boolean":         {true, false, true},
		"int":             {int32(math.MinInt32), int32(0), int32(7)},
		"long":            {int64(math.MaxInt64), int64(-1), int64(0)},
		"float":           {float32(1.5), float32(-0.25), float32(0)},
		"double":          {2.5, -1e300, 0.0},
		"string":          {"日本語", "", "x"},
		"binary":          {[]byte{0, 1}, []byte{}, []byte{0xff}},
		"timestamptz":     {sampleTime, time.Time{}, time.Date(9999, 12, 31, 23, 59, 59, 999999000, time.UTC)},
		"timestamp":       {sampleTime, time.Time{}, sampleTime},
		"timestamptz_ns":  {sampleTime.Add(999), sampleTime, sampleTime},
		"timestamp_ns":    {sampleTime.Add(1), sampleTime, sampleTime},
		"date":            {sampleTime, time.Time{}, sampleTime},
		"time":            {time.Duration(0), 23*time.Hour + 59*time.Minute, time.Microsecond},
		"uuid":            {"f79c3e09-677c-4bbd-a479-3f349cb785e7", "00000000-0000-0000-0000-000000000000", "ffffffff-ffff-ffff-ffff-ffffffffffff"},
		"fixed[1]":        {[]byte{1}, []byte{0}, []byte{0xff}},
		"fixed[16]":       {bytes.Repeat([]byte{1}, 16), make([]byte, 16), bytes.Repeat([]byte{0xff}, 16)},
		"decimal(1, 0)":   {"-9", "0", "9"},
		"decimal(9, 2)":   {"-9999999.99", "0.01", "1234567.89"},
		"decimal(18, 18)": {"-0.999999999999999999", "0", "0.000000000000000001"},
		"decimal(38, 10)": {"-9999999999999999999999999999.9999999999", "0", "1.5"},
	}
	columns := make([][]any, tableSchema.NumFields())
	for index, field := range tableSchema.Fields() {
		values := samples[icebergTypes[index].name]
		require.Len(t, values, 3, icebergTypes[index].name)
		columns[index] = values
		if field.Nullable {
			columns[index] = []any{values[0], nil, values[1], values[2]}
		} else {
			columns[index] = []any{values[0], values[0], values[1], values[2]}
		}
	}
	record := buildRecord(t, allocator, tableSchema, columns...)
	defer record.Release()

	var buffer bytes.Buffer
	parquetSchema, err := filewriter.ParquetSchema(tableSchema, false)
	require.NoError(t, err)
	writer := file.NewParquetWriter(&buffer, parquetSchema.Root(), file.WithWriterProps(parquet.NewWriterProperties()))
	rowGroupWriter, err := writer.AppendBufferedRowGroupChecked()
	require.NoError(t, err)
	ctx := pqarrow.NewArrowWriteContext(context.Background(), nil)
	for columnIndex, field := range tableSchema.Fields() {
		columnWriter, err := rowGroupWriter.Column(columnIndex)
		require.NoError(t, err)
		var defLevels []int16
		if field.Nullable {
			defLevels = make([]int16, record.NumRows())
			for row := range defLevels {
				if record.Column(columnIndex).IsValid(row) {
					defLevels[row] = 1
				}
			}
		}
		require.NoError(t, pqarrow.WriteArrowToColumn(ctx, columnWriter, record.Column(columnIndex), defLevels, nil, field.Nullable), field.Name)
	}
	require.NoError(t, rowGroupWriter.Close())
	require.NoError(t, writer.Close())

	reader, err := file.NewParquetReader(bytes.NewReader(buffer.Bytes()))
	require.NoError(t, err)
	defer reader.Close()
	fileReader, err := pqarrow.NewFileReader(reader, pqarrow.ArrowReadProperties{}, memory.DefaultAllocator)
	require.NoError(t, err)
	table, err := fileReader.ReadTable(context.Background())
	require.NoError(t, err)
	defer table.Release()

	require.Equal(t, tableSchema.NumFields(), table.Schema().NumFields())
	for columnIndex, want := range tableSchema.Fields() {
		got := table.Schema().Field(columnIndex)
		assert.Equal(t, want.Name, got.Name)
		assert.True(t, arrow.TypeEqual(want.Type, got.Type), "%s (%s): read back as %s", want.Name, icebergTypes[columnIndex].name, got.Type)
		assert.Equal(t, want.Nullable, got.Nullable, want.Name)
		gotID, _ := got.Metadata.GetValue(filewriter.FieldIDKey)
		wantID, _ := want.Metadata.GetValue(filewriter.FieldIDKey)
		assert.Equal(t, wantID, gotID, want.Name)

		chunks := table.Column(columnIndex).Data().Chunks()
		require.Len(t, chunks, 1)
		if arrow.TypeEqual(want.Type, got.Type) {
			assert.True(t, array.Equal(record.Column(columnIndex), chunks[0]), "%s: got %s, want %s", want.Name, chunks[0], record.Column(columnIndex))
		}
	}
}
