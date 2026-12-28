package destination

import (
	"math"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/typeutils"
)

func mustDecimal(t testing.TB, dataType types.DataType, text string) typeutils.Decimal {
	t.Helper()
	value, err := typeutils.ReformatDecimal(dataType, text)
	require.NoError(t, err)
	return value
}

func TestConvertSplit(t *testing.T) {
	rows := make([]types.RawRecord, 10)
	for _, count := range []int{1, 3, 4, 10, 20} {
		parts := splitRows(rows, count)
		total := 0
		for _, part := range parts {
			total += len(part)
			assert.LessOrEqual(t, len(part), len(rows)/len(parts)+1)
		}
		assert.Equal(t, len(rows), total)
		assert.Equal(t, min(count, len(rows)), len(parts))
	}
	assert.Equal(t, 1, partCount(0))
	assert.Equal(t, 1, partCount(partRows-1))
}

func TestConvertNaNDecimalIsNull(t *testing.T) {
	allocator := memory.NewCheckedAllocator(memory.NewGoAllocator())
	defer allocator.AssertSize(t, 0)
	builder := array.NewDecimal128Builder(allocator, &arrow.Decimal128Type{Precision: 10, Scale: 2})
	defer builder.Release()
	// NaN is written as null instead of failing the batch.
	require.NoError(t, appendValueToBuilder(builder, math.NaN()))
	require.NoError(t, appendValueToBuilder(builder, "NaN"))
	require.NoError(t, appendValueToBuilder(builder, mustDecimal(t, types.DecimalOf(10, 2), "1.50")))
	// Any other value the column can't hold still fails.
	require.ErrorContains(t, appendValueToBuilder(builder, "1.234"), "digits after the point")
	require.ErrorContains(t, appendValueToBuilder(builder, "abc"), "to decimal")
	values := builder.NewArray()
	defer values.Release()
	require.Equal(t, 3, values.Len())
	assert.True(t, values.IsNull(0))
	assert.True(t, values.IsNull(1))
	assert.Equal(t, "1.50", typeutils.DecimalText(values.(*array.Decimal128).Value(2), 2))
}

func TestConvertTimestampUnits(t *testing.T) {
	when := time.Date(2024, 1, 2, 3, 4, 5, 678901234, time.UTC)
	for unit, want := range map[arrow.TimeUnit]int64{
		arrow.Second: when.Unix(), arrow.Millisecond: when.UnixMilli(),
		arrow.Microsecond: when.UnixMicro(), arrow.Nanosecond: when.UnixNano(),
	} {
		assert.Equal(t, arrow.Timestamp(want), timestampIn(unit, when), unit.String())
	}
}

func TestConvertDateAndDateTime(t *testing.T) {
	day := time.Date(1969, 12, 31, 0, 0, 0, 0, time.UTC)
	wall := time.Date(2024, 3, 10, 10, 0, 0, 123456000, time.UTC)

	dates := array.NewDate32Builder(memory.DefaultAllocator)
	defer dates.Release()
	require.NoError(t, appendValueToBuilder(dates, typeutils.NewDate(day)))
	require.NoError(t, appendValueToBuilder(dates, "2024-03-10"))
	dateArray := dates.NewDate32Array()
	defer dateArray.Release()
	assert.Equal(t, []arrow.Date32{-1, arrow.Date32FromTime(wall)}, dateArray.Date32Values())

	// a date-time without zone stores its wall clock read as UTC; a date in a timestamptz column
	// (a table of an older sync) is midnight UTC
	for _, arrowType := range []arrow.DataType{ArrowType(types.DateTime), ArrowType(types.TimestampMicro)} {
		builder := array.NewTimestampBuilder(memory.DefaultAllocator, arrowType.(*arrow.TimestampType))
		require.NoError(t, appendValueToBuilder(builder, typeutils.NewDateTime(wall)))
		require.NoError(t, appendValueToBuilder(builder, typeutils.NewDate(day)))
		timestamps := builder.NewTimestampArray()
		assert.Equal(t, []arrow.Timestamp{arrow.Timestamp(wall.UnixMicro()), arrow.Timestamp(day.UnixMicro())},
			timestamps.TimestampValues(), "%s", arrowType)
		timestamps.Release()
		builder.Release()
	}
}

func TestNeededColumns(t *testing.T) {
	got := neededColumns(map[string]types.DataType{"z": types.Bool, "a": types.Float32, "c": types.TimestampNano})
	assert.Equal(t, []arrow.Field{
		{Name: "a", Type: arrow.PrimitiveTypes.Float32, Nullable: true},
		{Name: "c", Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: "z", Type: arrow.FixedWidthTypes.Boolean, Nullable: true},
	}, got, "sorted by name, as ArrowType")
}

func TestColumnsFits(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "i", Type: ArrowType(types.Int32)},
		{Name: "l", Type: ArrowType(types.Int64)},
		{Name: "f", Type: ArrowType(types.Float32)},
		{Name: "d", Type: ArrowType(types.Float64)},
		{Name: "s", Type: ArrowType(types.String)},
		{Name: "b", Type: ArrowType(types.Bool)},
		{Name: "ts", Type: ArrowType(types.TimestampMicro)},
		{Name: "dec", Type: ArrowType(types.DecimalOf(10, 2))},
		{Name: "fix", Type: ArrowType(types.FixedBinaryOf(4))},
		{Name: "bin", Type: ArrowType(types.Binary)},
		{Name: "odd", Type: arrow.BinaryTypes.LargeString}, // a column created outside OLake
		// timestamp columns created outside OLake: timestamp_ns, timestamptz_ns, timestamp
		{Name: "ts_ns", Type: &arrow.TimestampType{Unit: arrow.Nanosecond}},
		{Name: "tstz_ns", Type: &arrow.TimestampType{Unit: arrow.Nanosecond, TimeZone: "UTC"}},
		{Name: "ts_local", Type: &arrow.TimestampType{Unit: arrow.Microsecond}},
		{Name: "day", Type: ArrowType(types.Date)},
		{Name: "i", Type: ArrowType(types.String)}, // a duplicate name keeps the first
	}, nil)
	schemaColumns := newColumns(schema)
	cases := []struct {
		columnName string
		valueType  types.DataType
		want       bool
	}{
		{"i", types.Int32, true},
		{"i", types.Int64, false},
		{"l", types.Int32, true},
		{"l", types.Float64, false},
		{"f", types.Float32, true},
		{"f", types.Float64, false},
		{"d", types.Float32, true},
		{"d", types.Int64, true},
		{"s", types.Int64, true},
		{"s", types.Bool, true},
		{"s", types.TimestampNano, true},
		{"b", types.Bool, true},
		{"b", types.Int32, false},
		{"ts", types.TimestampNano, true},
		{"ts", types.Timestamp, true},
		{"ts", types.String, false},
		{"dec", types.DecimalOf(10, 2), true},
		{"dec", types.DecimalOf(12, 2), false},
		{"fix", types.Binary, true},
		{"fix", types.FixedBinaryOf(4), true},
		{"bin", types.Binary, true},
		{"bin", types.String, true}, // a string's bytes (typeutils.ReformatBytes)
		{"odd", types.String, false},
		{"ts_ns", types.TimestampNano, true}, // every precision fits every timestamp column
		{"ts_ns", types.Timestamp, true},
		{"tstz_ns", types.TimestampNano, true},
		{"tstz_ns", types.TimestampMilli, true},
		{"ts_local", types.TimestampNano, true},
		{"ts_ns", types.String, false},
		{"ts_ns", types.Int64, false},
		// a date column takes only dates: Iceberg can't widen it to a timestamp
		{"day", types.Date, true},
		{"day", types.DateTime, false},
		{"day", types.TimestampMicro, false},
		{"ts", types.Date, true}, // a timestamptz column of an older sync
		{"ts", types.DateTime, true},
		{"ts_local", types.Date, true},
		{"ts_local", types.DateTime, true},
		{"s", types.Date, true},
	}
	for _, testCase := range cases {
		columnIndex, ok := schemaColumns.indexByName[testCase.columnName]
		require.True(t, ok)
		assert.Equalf(t, testCase.want, schemaColumns.fits(columnIndex, testCase.valueType), "%s into %s column", testCase.valueType, testCase.columnName)
	}
	assert.Equal(t, 0, schemaColumns.indexByName["i"])
}
