package destination

import (
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/extensions"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSchemaChanges(t *testing.T) {
	fieldIDMetadata := arrow.MetadataFrom(map[string]string{"PARQUET:field_id": "1"})
	table := arrow.NewSchema([]arrow.Field{
		{Name: "n", Type: arrow.PrimitiveTypes.Int32, Nullable: true, Metadata: fieldIDMetadata},
		{Name: "s", Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "fx", Type: &arrow.FixedSizeBinaryType{ByteWidth: 16}, Nullable: true},
		{Name: "ts", Type: &arrow.TimestampType{Unit: arrow.Nanosecond}, Nullable: true},
		{Name: "u", Type: extensions.NewUUIDType(), Nullable: true},
	}, nil)
	column := func(name string, dataType arrow.DataType) arrow.Field {
		return arrow.Field{Name: name, Type: dataType, Nullable: true}
	}

	t.Run("held as it is", func(t *testing.T) {
		changes, err := SchemaChanges(table, []arrow.Field{
			column("n", arrow.PrimitiveTypes.Int32),
			column("s", arrow.PrimitiveTypes.Int64),          // a string column holds a long
			column("fx", arrow.BinaryTypes.Binary),           // a value can't show its width
			column("ts", arrow.FixedWidthTypes.Timestamp_us), // any timestamp, in the column's unit
			column("u", extensions.NewUUIDType()),            // a type OLake doesn't write, unchanged
		})
		require.NoError(t, err)
		assert.Empty(t, changes)
	})
	t.Run("added and widened, in order", func(t *testing.T) {
		changes, err := SchemaChanges(table, []arrow.Field{
			column("new", arrow.FixedWidthTypes.Boolean),
			column("n", arrow.PrimitiveTypes.Float32),
		})
		require.NoError(t, err)
		require.Len(t, changes, 2)
		assert.True(t, column("new", arrow.FixedWidthTypes.Boolean).Equal(changes[0]))
		assert.Equal(t, "n", changes[1].Name)
		assert.Equal(t, arrow.PrimitiveTypes.Float64, changes[1].Type, "int + float: double")
		assert.Equal(t, fieldIDMetadata, changes[1].Metadata, "a widened column keeps its field ID")
	})
	t.Run("refused", func(t *testing.T) {
		_, err := SchemaChanges(table, []arrow.Field{column("n", arrow.PrimitiveTypes.Int8)})
		assert.ErrorContains(t, err, `column "n": type int8 is not one OLake writes`)
		_, err = SchemaChanges(table, []arrow.Field{column("fx", &arrow.FixedSizeBinaryType{ByteWidth: 8})})
		assert.ErrorContains(t, err, `column "fx": no column type holds both`)
		_, err = SchemaChanges(table, []arrow.Field{column("u", arrow.BinaryTypes.String)})
		assert.ErrorContains(t, err, `column "u": no column type holds both`)
	})
}

func TestEvolvedSchema(t *testing.T) {
	metadata := arrow.MetadataFrom(map[string]string{"iceberg.schema-id": "3"})
	table := arrow.NewSchema([]arrow.Field{
		{Name: "n", Type: arrow.PrimitiveTypes.Int32, Nullable: true},
		{Name: "s", Type: arrow.BinaryTypes.String, Nullable: true},
	}, &metadata)

	unchanged, changes, err := EvolvedSchema(table, []arrow.Field{{Name: "s", Type: arrow.PrimitiveTypes.Int64}})
	require.NoError(t, err)
	assert.Same(t, table, unchanged)
	assert.Empty(t, changes)

	evolved, changes, err := EvolvedSchema(table, []arrow.Field{
		{Name: "a", Type: arrow.BinaryTypes.String},
		{Name: "n", Type: arrow.PrimitiveTypes.Int64},
	})
	require.NoError(t, err)
	assert.Len(t, changes, 2)
	assert.Equal(t, []string{"n", "s", "a"}, []string{evolved.Field(0).Name, evolved.Field(1).Name, evolved.Field(2).Name})
	assert.Equal(t, arrow.PrimitiveTypes.Int64, evolved.Field(0).Type, "widened in place")
	assert.Equal(t, metadata, evolved.Metadata())
	assert.Equal(t, arrow.PrimitiveTypes.Int32, table.Field(0).Type, "table is not changed")
}
