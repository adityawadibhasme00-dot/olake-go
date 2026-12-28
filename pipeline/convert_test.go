package pipeline

import (
	"context"
	encjson "encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/typeutils"
)

// todayArrowType is the Iceberg type → Arrow map of earlier OLake versions, kept as the reference
// the pipeline's own map must agree with.
func todayArrowType(icebergType string) arrow.DataType {
	switch icebergType {
	case "boolean":
		return arrow.FixedWidthTypes.Boolean
	case "int":
		return arrow.PrimitiveTypes.Int32
	case "long":
		return arrow.PrimitiveTypes.Int64
	case "float":
		return arrow.PrimitiveTypes.Float32
	case "double":
		return arrow.PrimitiveTypes.Float64
	case "timestamptz":
		return arrow.FixedWidthTypes.Timestamp_us
	case "timestamp":
		return &arrow.TimestampType{Unit: arrow.Microsecond}
	case "date":
		return arrow.FixedWidthTypes.Date32
	case "binary":
		return arrow.BinaryTypes.Binary
	default:
		if width, isFixed := types.IcebergFixedWidth(icebergType); isFixed {
			return &arrow.FixedSizeBinaryType{ByteWidth: width}
		}
		if precision, scale, isDecimal := types.IcebergDecimalParams(icebergType); isDecimal {
			return &arrow.Decimal128Type{Precision: precision, Scale: scale}
		}
		return arrow.BinaryTypes.String
	}
}

// todayConvert is the v1 reference's normalized path (v1_reference_test.go): flatten with the OLake columns
// merged, seed the stream's discovered fields, process every record, then reformat.
func todayConvert(t *testing.T, stream types.StreamInterface, rows []types.RawRecord) (todayFields, []types.Record) {
	t.Helper()
	fields := todayFields{}
	fields.fromSchema(stream.Schema(), stream.ResolveColumnName)
	flattener := typeutils.NewFlattener(stream.ResolveColumnName)
	result := make([]types.Record, len(rows))
	for rowIndex := range rows {
		flat := types.Record{}
		require.NoError(t, flattener.Flatten(&rows[rowIndex], flat)) // OLake columns merged
		fields.process(flat)
		result[rowIndex] = flat
	}
	for _, record := range result {
		require.NoError(t, fields.reformat(record))
	}
	return fields, result
}

// todayValue is a value of a v1-converted row in goValue's form.
func todayValue(value any) any {
	switch typedValue := value.(type) {
	case time.Time:
		return typedValue.UnixMicro()
	case typeutils.Decimal:
		return typedValue.String()
	}
	return value
}

// sameValue compares two values in goValue's form; NaN equals NaN.
func sameValue(left, right any) bool {
	switch left := left.(type) {
	case float64:
		if right, ok := right.(float64); ok && math.IsNaN(left) && math.IsNaN(right) {
			return true
		}
	case float32:
		if right, ok := right.(float32); ok && math.IsNaN(float64(left)) && math.IsNaN(float64(right)) {
			return true
		}
	}
	return fmt.Sprint(left) == fmt.Sprint(right) && fmt.Sprintf("%T", left) == fmt.Sprintf("%T", right)
}

// runV2 pushes rows through one Thread of a fresh Pool and returns the table.
func runV2(t *testing.T, engine *fakeEngine, stream types.StreamInterface, batch int64, rows []types.RawRecord) *fakeTable {
	t.Helper()
	pool := newTestPool(t, engine, batch, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{ThreadID: "t1"})
	for _, record := range rows {
		require.NoError(t, thread.Push(context.Background(), record, 10))
	}
	require.NoError(t, thread.Close(context.Background(), &types.MetadataState{}))
	return engine.table(stream.ID())
}

// assertParity checks that the pipeline builds the v1 reference's column types and values for rows.
func assertParity(t *testing.T, stream types.StreamInterface, rows []types.RawRecord) {
	t.Helper()
	engine := &fakeEngine{}
	table := runV2(t, engine, stream, int64(len(rows)+1), rows)
	got := committedRows(table)
	require.Len(t, got, len(rows))

	fields, want := todayConvert(t, stream, rows)
	schema := table.Schema()
	for columnName, field := range fields {
		indexes := schema.FieldIndices(columnName)
		require.Lenf(t, indexes, 1, "column %s", columnName)
		wantType := todayArrowType(field.Type().ToIceberg())
		assert.Truef(t, arrow.TypeEqual(wantType, schema.Field(indexes[0]).Type),
			"column %s: today %s (%s), v2 %s", columnName, wantType, field.Type(), schema.Field(indexes[0]).Type)
	}
	for rowIndex := range rows {
		wantRow := map[string]any{}
		for columnName, value := range want[rowIndex] {
			if value != nil {
				wantRow[columnName] = todayValue(value)
			}
		}
		require.Equalf(t, slices.Sorted(maps.Keys(wantRow)), slices.Sorted(maps.Keys(got[rowIndex])), "row %d columns", rowIndex)
		for columnName, value := range wantRow {
			assert.Truef(t, sameValue(value, got[rowIndex][columnName]), "row %d column %s: today %#v, v2 %#v", rowIndex, columnName, value, got[rowIndex][columnName])
		}
	}
}

func mustDecimal(t testing.TB, dataType types.DataType, text string) typeutils.Decimal {
	t.Helper()
	value, err := typeutils.ReformatDecimal(dataType, text)
	require.NoError(t, err)
	return value
}

func TestConvertParityWithToday(t *testing.T) {
	nanosecondTime := time.Date(2023, 1, 2, 3, 4, 5, 123456789, time.UTC)
	cases := []struct {
		testName string
		schema   map[string]types.DataType
		rows     func(t *testing.T) []types.RawRecord
	}{
		{
			testName: "scalars, nulls and unicode",
			schema:   map[string]types.DataType{"id": types.Int64, "name": types.String},
			rows: func(*testing.T) []types.RawRecord {
				return []types.RawRecord{
					testRecord(0, "r", map[string]any{"id": int64(1), "name": "héllo 世界 🚀", "score": 1.5, "ok": true, "small": int32(7), "big": uint64(math.MaxUint64)}),
					testRecord(1, "r", map[string]any{"id": int64(2), "name": nil, "score": float64(-0.25), "ok": false, "small": int8(-3)}),
					testRecord(2, "r", map[string]any{"id": nil, "name": "", "extra": "only here"}),
				}
			},
		},
		{
			testName: "MongoDB-style mixed types per key",
			rows: func(*testing.T) []types.RawRecord {
				return []types.RawRecord{
					testRecord(0, "c", map[string]any{"v": int32(1), "flag": true, "doc": map[string]any{"a": 1, "b": []any{1, "x"}}, "arr": []any{1, 2.5, "s"}, "when": nanosecondTime}),
					testRecord(1, "c", map[string]any{"v": int64(1 << 40), "flag": int32(1), "doc": "plain", "arr": []any{}, "when": "2024-01-02T03:04:05Z"}),
					testRecord(2, "u", map[string]any{"v": 2.75, "flag": false, "doc": nil, "when": "not a date"}),
					testRecord(3, "d", map[string]any{"v": "text", "doc": map[string]any{"nested": map[string]any{"deep": nil}}}),
				}
			},
		},
		{
			testName: "Kafka json.Number with sparse keys",
			rows: func(*testing.T) []types.RawRecord {
				return []types.RawRecord{
					testRecord(0, "c", map[string]any{"n": encjson.Number("12"), "f": encjson.Number("1.5")}),
					testRecord(1, "c", map[string]any{"n": encjson.Number("9223372036854775807"), "g": encjson.Number("3")}),
					testRecord(2, "c", map[string]any{"f": encjson.Number("2"), "h": "x"}),
				}
			},
		},
		{
			testName: "timestamps of every precision and date text",
			schema:   map[string]types.DataType{"created": types.TimestampMicro},
			rows: func(*testing.T) []types.RawRecord {
				return []types.RawRecord{
					testRecord(0, "r", map[string]any{"created": nanosecondTime, "day": "2024-02-29", "ms": time.UnixMilli(1700000000123).UTC(), "sec": time.Unix(1700000000, 0).UTC()}),
					testRecord(1, "r", map[string]any{"created": "2024-01-02 03:04:05", "day": "2024-03-01", "ms": nanosecondTime}),
					testRecord(2, "r", map[string]any{"created": time.Date(1969, 12, 31, 23, 59, 59, 999999000, time.UTC)}),
				}
			},
		},
		{
			testName: "decimals and bytes",
			schema:   map[string]types.DataType{"price": types.DecimalOf(10, 2), "blob": types.Binary, "uuid": types.FixedBinaryOf(4)},
			rows: func(t *testing.T) []types.RawRecord {
				return []types.RawRecord{
					testRecord(0, "r", map[string]any{"price": mustDecimal(t, types.DecimalOf(10, 2), "12.34"), "blob": []byte{0, 1, 2, 255}, "uuid": []byte{1, 2, 3, 4}}),
					testRecord(1, "r", map[string]any{"price": mustDecimal(t, types.DecimalOf(10, 2), "-0.01"), "blob": []byte{}, "uuid": []byte{9, 9, 9, 9}}),
					testRecord(2, "r", map[string]any{"price": mustDecimal(t, types.DecimalOf(12, 2), "1234567890.12"), "wide": mustDecimal(t, types.DecimalOf(38, 10), "-1234567890123456789012345678.0123456789")}),
				}
			},
		},
		{
			testName: "a value widens a column the batch adds",
			rows: func(*testing.T) []types.RawRecord {
				return []types.RawRecord{
					testRecord(0, "c", map[string]any{"a": int32(1), "b": float32(1.5), "c": true}),
					testRecord(1, "c", map[string]any{"a": int64(1 << 33), "b": 2.5, "c": "yes"}),
				}
			},
		},
	}
	for _, testCase := range cases {
		t.Run(testCase.testName, func(t *testing.T) {
			assertParity(t, testStream("parity", testCase.schema), testCase.rows(t))
		})
	}
}

func TestConvertParityVeryWideRows(t *testing.T) {
	const width = 400
	schema := map[string]types.DataType{}
	for columnIndex := range width / 2 { // half discovered, half new to the table
		schema[fmt.Sprintf("Col_%03d", columnIndex)] = types.Int64
	}
	rows := make([]types.RawRecord, 50)
	for rowIndex := range rows {
		data := map[string]any{}
		for columnIndex := range width {
			switch columnIndex % 4 {
			case 0:
				data[fmt.Sprintf("Col_%03d", columnIndex)] = int64(rowIndex * columnIndex)
			case 1:
				data[fmt.Sprintf("Col_%03d", columnIndex)] = fmt.Sprintf("v%d-%d", rowIndex, columnIndex)
			case 2:
				data[fmt.Sprintf("Col_%03d", columnIndex)] = float64(rowIndex) / 3
			default:
				if rowIndex%3 != 0 {
					data[fmt.Sprintf("Col_%03d", columnIndex)] = testTime.Add(time.Duration(rowIndex) * time.Hour)
				}
			}
		}
		rows[rowIndex] = testRecord(rowIndex, "r", data)
	}
	assertParity(t, testStream("wide", schema), rows)
}

func TestConvertParityAcrossParts(t *testing.T) {
	withGOMAXPROCS(t, 8)
	rows := make([]types.RawRecord, 8*testPartRows+17)
	for rowIndex := range rows {
		data := map[string]any{"id": int64(rowIndex), "label": "row " + strconv.Itoa(rowIndex)}
		if rowIndex%997 == 0 {
			data["late"] = float64(rowIndex) // a column only some parts see
		}
		if rowIndex == len(rows)-1 {
			data["id"] = "last" // the last part widens id to string
		}
		rows[rowIndex] = testRecord(rowIndex, "r", data)
	}
	assertParity(t, testStream("parts", map[string]types.DataType{"id": types.Int64}), rows)
}

func TestConvertEmptyBatch(t *testing.T) {
	engine := &fakeEngine{}
	stream := testStream("empty", nil)
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	records, err := thread.prepare(context.Background(), nil)
	require.NoError(t, err)
	assert.Empty(t, records)
	require.NoError(t, thread.Close(context.Background(), &types.MetadataState{}))
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Equal(t, 0, writer.writes)
	assert.Equal(t, 1, writer.commits)
}

func TestConvertOlakeColumnWins(t *testing.T) {
	withGOMAXPROCS(t, 4)
	engine := &fakeEngine{}
	stream := testStream("repeat", nil)
	rows := make([]types.RawRecord, 4*testPartRows)
	for rowIndex := range rows {
		// A source column named like an OLake column loses to it, in every pass and every part.
		rows[rowIndex] = testRecord(rowIndex, "c", map[string]any{"name": int64(rowIndex), constants.OpType: "x"})
	}
	rows[len(rows)-1].Data["new_col"] = true // forces detect and a second build
	table := runV2(t, engine, stream, int64(len(rows)), rows)
	got := committedRows(table)
	require.Len(t, got, len(rows))
	for rowIndex, rowValues := range got {
		assert.Equal(t, int64(rowIndex), rowValues["name"], "row %d", rowIndex)
		assert.Equal(t, "c", rowValues[constants.OpType], "row %d", rowIndex)
	}
	indexes := table.Schema().FieldIndices("name")
	require.Len(t, indexes, 1)
	assert.Equal(t, arrow.PrimitiveTypes.Int64, table.Schema().Field(indexes[0]).Type)

	// A row with only the losing key keeps its value.
	flattener := typeutils.NewFlattener(stream.ResolveColumnName)
	result := map[string]any{}
	require.NoError(t, flattener.Flatten(&types.RawRecord{Data: map[string]any{"name": int64(5), "Name": nil}}, result))
	assert.Equal(t, map[string]any{"name": int64(5)}, result)
}

func TestOptimisticBuildFastPath(t *testing.T) {
	withGOMAXPROCS(t, 4)
	engine := &fakeEngine{}
	stream := testStream("fast", map[string]types.DataType{"id": types.Int64, "name": types.String, "at": types.TimestampMicro})
	pool := newTestPool(t, engine, 100000, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	table := engine.table(stream.ID())
	tableSchema := table.Schema()
	rows := make([]types.RawRecord, 4*testPartRows)
	for rowIndex := range rows {
		// time.Now() is nanoseconds on Linux: it must fit the µs column without an evolve.
		rows[rowIndex] = testRecord(rowIndex, "r", map[string]any{"id": int32(rowIndex % testPartRows), "name": rowIndex, "at": time.Now()})
	}
	records, err := thread.prepare(context.Background(), rows)
	require.NoError(t, err)
	defer releaseRecords(records)
	require.Len(t, records, 4)
	for _, record := range records {
		assert.Same(t, tableSchema, record.Schema(), "built with the table's published schema")
	}
	assert.Equal(t, 0, table.writerList()[0].evolves)
	assert.Empty(t, table.proposalList())
	assert.Equal(t, consecutiveIDs(0, len(rows)), olakeIDs(recordRows(records)))
	require.NoError(t, thread.Close(context.Background(), nil))
}

// TestConvertExternalNanosecondColumns: timestamp_ns, timestamptz_ns and timestamp columns made
// outside OLake take every timestamp value without an evolve, written in the column's own unit.
func TestConvertExternalNanosecondColumns(t *testing.T) {
	stream := testStream("ns", map[string]types.DataType{"id": types.Int64, "ns": types.TimestampMicro,
		"ns_local": types.TimestampMicro, "us_local": types.TimestampMicro})
	_, schema, err := tableSettings(stream)
	require.NoError(t, err)
	fields := schema.Fields()
	for fieldIndex := range fields {
		switch fields[fieldIndex].Name {
		case "ns":
			fields[fieldIndex].Type = &arrow.TimestampType{Unit: arrow.Nanosecond, TimeZone: "UTC"}
		case "ns_local":
			fields[fieldIndex].Type = &arrow.TimestampType{Unit: arrow.Nanosecond}
		case "us_local":
			fields[fieldIndex].Type = &arrow.TimestampType{Unit: arrow.Microsecond}
		}
	}
	engine := &fakeEngine{initial: map[string]*arrow.Schema{stream.ID(): arrow.NewSchema(fields, nil)}}
	pool := newTestPool(t, engine, 100000, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	table := engine.table(stream.ID())

	nanos := time.Date(2024, 1, 2, 3, 4, 5, 678901234, time.UTC)
	seconds := time.Date(2024, 1, 2, 3, 4, 5, 0, time.UTC)
	rows := []types.RawRecord{
		testRecord(0, "c", map[string]any{"id": int64(0), "ns": nanos, "ns_local": nanos, "us_local": nanos}),
		testRecord(1, "c", map[string]any{"id": int64(1), "ns": seconds, "ns_local": seconds, "us_local": seconds}),
	}
	records, err := thread.prepare(context.Background(), rows)
	require.NoError(t, err)
	defer releaseRecords(records)
	assert.Equal(t, 0, table.writerList()[0].evolves, "no evolve: every timestamp fits")
	require.Len(t, records, 1)
	record := records[0]
	value := func(columnName string, rowIndex int) arrow.Timestamp {
		return record.Column(record.Schema().FieldIndices(columnName)[0]).(*array.Timestamp).Value(rowIndex)
	}
	assert.Equal(t, arrow.Timestamp(nanos.UnixNano()), value("ns", 0))
	assert.Equal(t, arrow.Timestamp(nanos.UnixNano()), value("ns_local", 0))
	assert.Equal(t, arrow.Timestamp(nanos.UnixMicro()), value("us_local", 0))
	assert.Equal(t, arrow.Timestamp(seconds.UnixNano()), value("ns", 1))
	require.NoError(t, thread.Close(context.Background(), nil))
}

func TestOptimisticBuildNewColumn(t *testing.T) {
	engine := &fakeEngine{}
	stream := testStream("newcol", map[string]types.DataType{"id": types.Int64})
	table := runV2(t, engine, stream, 10, []types.RawRecord{
		testRecord(0, "c", map[string]any{"id": int64(1)}),
		testRecord(1, "c", map[string]any{"id": int64(2), "email": "a@b.c", "age": int32(3)}),
	})
	proposals := table.proposalList()
	require.Len(t, proposals, 1)
	proposed := proposals[0]
	// Only what the batch needs, sorted, nullable, without IDs: the table's own columns aren't sent.
	require.Equal(t, 2, proposed.NumFields())
	assert.Equal(t, "age", proposed.Field(0).Name)
	assert.Equal(t, "email", proposed.Field(1).Name)
	assert.Equal(t, arrow.PrimitiveTypes.Int32, proposed.Field(0).Type)
	for _, schemaField := range proposed.Fields() {
		assert.True(t, schemaField.Nullable)
		_, hasID := schemaField.Metadata.GetValue(fieldIDKey)
		assert.False(t, hasID)
	}
	units := table.commits()
	require.Len(t, units, 1)
	for _, record := range units[0].records {
		assert.Same(t, table.Schema(), record.Schema(), "the batch is built with the evolved schema")
	}
	got := committedRows(table)
	assert.Equal(t, "a@b.c", got[1]["email"])
	assert.NotContains(t, got[0], "email")
}

func TestOptimisticBuildWiderColumn(t *testing.T) {
	engine := &fakeEngine{widen: icebergWiden}
	stream := testStream("wider", map[string]types.DataType{"n": types.Int32, "f": types.Float32})
	table := runV2(t, engine, stream, 10, []types.RawRecord{
		testRecord(0, "c", map[string]any{"n": int32(1), "f": float32(1)}),
		testRecord(1, "c", map[string]any{"n": int64(1 << 40), "f": 2.5}),
	})
	schema := table.Schema()
	assert.Equal(t, arrow.PrimitiveTypes.Int64, schema.Field(schema.FieldIndices("n")[0]).Type)
	assert.Equal(t, arrow.PrimitiveTypes.Float64, schema.Field(schema.FieldIndices("f")[0]).Type)
	id, _ := schema.Field(schema.FieldIndices("n")[0]).Metadata.GetValue(fieldIDKey)
	assert.NotEmpty(t, id, "a widened column keeps its field ID")
	got := committedRows(table)
	assert.Equal(t, int64(1), got[0]["n"])
	assert.Equal(t, int64(1<<40), got[1]["n"])
}

// A source column can be named "" (a CSV exported with its index). It must count as a column the table lacks,
// or as one a value doesn't fit, never as "the row fits": that would commit half-filled rows.
func TestOptimisticBuildEmptyColumnName(t *testing.T) {
	cases := []struct {
		testName string
		columns  map[string]types.DataType
		value    any
	}{
		{"the table lacks the column",
			map[string]types.DataType{"id": types.Int64, "a": types.String, "b": types.String}, int64(1)},
		{"the value does not fit the column",
			map[string]types.DataType{"id": types.Int64, "a": types.String, "b": types.String, "": types.Int64}, "text"},
	}
	for _, testCase := range cases {
		t.Run(testCase.testName, func(t *testing.T) {
			var rows []types.RawRecord
			for rowIndex := range 200 { // map order is random: many rows, so a lost value shows on every run
				rows = append(rows, testRecord(rowIndex, "r", map[string]any{"id": int64(rowIndex), "a": "a", "b": "b", "": testCase.value}))
			}
			got := committedRows(runV2(t, &fakeEngine{}, testStream("emptyname", testCase.columns), 1000, rows))
			require.Len(t, got, len(rows))
			for _, rowValues := range got {
				for _, columnName := range []string{"id", "a", "b", ""} {
					require.NotNil(t, rowValues[columnName], "column %q lost its value", columnName)
				}
			}
		})
	}
}

func TestOptimisticBuildMisfitAfterEvolve(t *testing.T) {
	engine := &fakeEngine{ignoreAsk: true} // answers with the old schema, without an error
	stream := testStream("misfit", map[string]types.DataType{"n": types.Int32})
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	require.NoError(t, thread.Push(context.Background(), testRecord(0, "c", map[string]any{"n": "text"}), 1))
	err := thread.Close(context.Background(), nil)
	require.ErrorContains(t, err, "batch doesn't fit the evolved schema: column [n]")
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Equal(t, 0, writer.commits)
	assert.Equal(t, 1, writer.aborts)
}

func TestOptimisticBuildEvolveRefused(t *testing.T) {
	engine := &fakeEngine{widen: icebergWiden}
	stream := testStream("refused", map[string]types.DataType{"n": types.Int64})
	pool := newTestPool(t, engine, 1, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	ctx := context.Background()
	require.NoError(t, thread.Push(ctx, testRecord(0, "c", map[string]any{"n": int64(1)}), 1))
	require.NoError(t, thread.Push(ctx, testRecord(1, "c", map[string]any{"n": "abc"}), 1)) // long → string: refused
	// The next batch starts only after this one failed, so by the push after
	// that, Push returns the error.
	err := thread.Push(ctx, testRecord(2, "c", map[string]any{"n": int64(3)}), 1)
	if err == nil {
		err = thread.Push(ctx, testRecord(3, "c", map[string]any{"n": int64(4)}), 1)
	}
	require.ErrorContains(t, err, "can't change")
	require.ErrorContains(t, thread.Close(ctx, nil), "can't change")
	table := engine.table(stream.ID())
	assert.Empty(t, table.commits())
	assert.Equal(t, 1, table.writerList()[0].aborts)
}

func TestOptimisticBuildIsDeterministic(t *testing.T) {
	withGOMAXPROCS(t, 4)
	rows := func() []types.RawRecord {
		result := make([]types.RawRecord, 3*testPartRows)
		for rowIndex := range result {
			data := map[string]any{"z": int32(rowIndex % testPartRows), "a": "x", "m": float32(rowIndex)}
			switch rowIndex % 5 {
			case 1:
				data["k1"] = int64(rowIndex)
			case 2:
				data["k2"] = "s"
				data["z"] = int64(rowIndex)
			case 3:
				data["k3"] = true
				data["m"] = 1.5
			case 4:
				data["k1"] = 2.5
			}
			result[rowIndex] = testRecord(rowIndex, "c", data)
		}
		return result
	}
	var first []string
	for run := range 10 {
		engine := &fakeEngine{}
		table := runV2(t, engine, testStream("det", map[string]types.DataType{"z": types.Int32}), 100000, rows())
		proposals := table.proposalList()
		require.Len(t, proposals, 1)
		description := []string{proposals[0].String(), table.Schema().String()}
		if run == 0 {
			first = description
			continue
		}
		require.Equal(t, first, description, "run %d", run)
	}
}

func TestConvertPartOrderIsSourceOrder(t *testing.T) {
	withGOMAXPROCS(t, 8)
	engine := &fakeEngine{}
	stream := testStream("order", map[string]types.DataType{"id": types.Int64})
	rows := make([]types.RawRecord, 10_000)
	for rowIndex := range rows {
		rows[rowIndex] = testRecord(rowIndex, "r", map[string]any{"id": int64(rowIndex)})
	}
	rows[9_000].Data["late"] = "evolves in the last part"
	table := runV2(t, engine, stream, int64(len(rows)), rows)
	writer := table.writerList()[0]
	assert.Equal(t, 8, writer.writes, "one record per part")
	assert.Equal(t, consecutiveIDs(0, len(rows)), olakeIDs(committedRows(table)))
}

// panicJSON panics when flatten marshals it.
type panicJSON struct{}

func (panicJSON) MarshalJSON() ([]byte, error) { panic("marshal exploded") }

func TestConvertPanicInHelperIsRecovered(t *testing.T) {
	withGOMAXPROCS(t, 4)
	engine := &fakeEngine{}
	stream := testStream("panic", nil)
	pool := newTestPool(t, engine, 100000, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{ThreadID: "t-panic"})
	rows := make([]types.RawRecord, 4*testPartRows)
	for rowIndex := range rows {
		rows[rowIndex] = testRecord(rowIndex, "c", map[string]any{"id": int64(rowIndex)})
	}
	rows[3*testPartRows+5].Data["boom"] = panicJSON{} // in the last part's goroutine
	for _, record := range rows {
		require.NoError(t, thread.Push(context.Background(), record, 1))
	}
	err := thread.Close(context.Background(), nil)
	require.ErrorContains(t, err, "panic in convert[db.panic]: marshal exploded")
	assert.Equal(t, 1, engine.table(stream.ID()).writerList()[0].aborts)
}

func TestConvertValueErrorIsWriteFailure(t *testing.T) {
	engine := &fakeEngine{}
	stream := testStream("fixed", map[string]types.DataType{"uuid": types.FixedBinaryOf(4)})
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	records, err := thread.prepare(context.Background(), []types.RawRecord{testRecord(0, "c", map[string]any{"uuid": []byte{1, 2}})})
	require.Error(t, err)
	assert.Nil(t, records)
	assert.True(t, destination.IsWriteFailure(err))
	assert.Contains(t, err.Error(), "column uuid: fixed[4] holds exactly 4 bytes, got 2")
	require.NoError(t, thread.Close(context.Background(), nil))
}

func TestConvertEvolveErrorWraps(t *testing.T) {
	cause := errors.New("catalog down")
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.evolveErr = cause }}
	stream := testStream("evolveerr", nil)
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	_, err := thread.prepare(context.Background(), []types.RawRecord{testRecord(0, "c", map[string]any{"x": 1})})
	require.ErrorContains(t, err, "failed to evolve schema: catalog down")
	require.ErrorIs(t, err, cause)
	require.NoError(t, thread.Close(context.Background(), nil))
}

func TestConvertStringSkipsDetection(t *testing.T) {
	// A date-like string into a string column stays its text: the table's type wins.
	engine := &fakeEngine{}
	stream := testStream("strcol", map[string]types.DataType{"note": types.String})
	table := runV2(t, engine, stream, 10, []types.RawRecord{testRecord(0, "c", map[string]any{"note": "2024-01-02"})})
	assert.Equal(t, "2024-01-02", committedRows(table)[0]["note"])
	assert.Empty(t, table.proposalList())
}

// A convert scenario: a discovered stream and 10 batches of rows with the Go values its driver
// pushes. Batch numbers drive the schema changes, so every batch must be converted on its own.
type convertScenario struct {
	scenarioName string
	schema       map[string]types.DataType
	rowData      func(tb testing.TB, rowNumber, batch int) map[string]any
}

const scenarioBatches = 10

var scenarioBase = time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)

var convertScenarios = []convertScenario{
	{ // Postgres: 15 typed columns, stable schema
		scenarioName: "pg_typed",
		schema: map[string]types.DataType{
			"id": types.Int64, "c_int": types.Int32, "c_bigint": types.Int64, "c_num": types.DecimalOf(18, 4),
			"c_text": types.String, "c_varchar": types.String, "c_tstz": types.Timestamp, "c_ts": types.Timestamp,
			"c_date": types.Timestamp, "c_bool": types.Bool, "c_double": types.Float64, "c_jsonb": types.String,
			"c_uuid": types.String, "c_bytea": types.String, "c_null_text": types.String,
		},
		rowData: func(tb testing.TB, rowNumber, _ int) map[string]any {
			rowID := int64(rowNumber)
			data := map[string]any{
				"id": rowID, "c_int": int32(rowID % 100000), "c_bigint": rowID * 7919,
				"c_num":     mustDecimal(tb, types.DecimalOf(18, 4), fmt.Sprintf("%.4f", float64(rowID%1000000)*1.2345)),
				"c_text":    "text-" + strconv.FormatInt(rowID*31, 16) + strings.Repeat("x", 40),
				"c_varchar": "user_" + strconv.FormatInt(rowID%50000, 10),
				"c_tstz":    scenarioBase.Add(time.Duration(rowID%86400) * time.Second),
				"c_ts":      scenarioBase.Add(time.Duration(rowID*3) * time.Second),
				"c_date":    scenarioBase.AddDate(0, 0, int(rowID%3650)),
				"c_bool":    rowID%3 == 0, "c_double": float64(rowID)*0.001 + 0.5,
				"c_jsonb": fmt.Sprintf(`{"f": %v, "k": %d}`, rowID%2 == 0, rowID%1000),
				"c_uuid":  fmt.Sprintf("%08x-0000-4000-8000-%012x", rowID, rowID*7),
				"c_bytea": "b" + strconv.FormatInt(rowID%100000, 10),
			}
			if rowID%2 == 1 {
				data["c_null_text"] = "n" + strconv.FormatInt(rowID, 10)
			}
			return data
		},
	},
	{ // Postgres: 100 columns, 10% nulls
		scenarioName: "pg_wide100",
		schema:       wideScenarioSchema(),
		rowData: func(_ testing.TB, rowNumber, _ int) map[string]any {
			data := make(map[string]any, 100)
			for columnIndex := range 100 {
				columnName := fmt.Sprintf("col_%03d", columnIndex)
				switch {
				case (rowNumber+columnIndex)%10 == 0:
					data[columnName] = nil
				case columnIndex%5 == 0:
					data[columnName] = int64(rowNumber * columnIndex)
				case columnIndex%5 == 1:
					data[columnName] = "v" + strconv.Itoa(rowNumber) + "-" + strconv.Itoa(columnIndex)
				case columnIndex%5 == 2:
					data[columnName] = float64(rowNumber) / float64(columnIndex+1)
				case columnIndex%5 == 3:
					data[columnName] = scenarioBase.Add(time.Duration(rowNumber+columnIndex) * time.Second)
				default:
					data[columnName] = (rowNumber+columnIndex)%2 == 0
				}
			}
			return data
		},
	},
	{ // MongoDB: missing fields, nested values; batch 3 adds promo and score, batch 6 widens qty
		// (int → long), batch 8 adds the nested meta
		scenarioName: "mongo_evolve",
		schema: map[string]types.DataType{
			"_id": types.String, "name": types.String, "qty": types.Int32, "views": types.Int64,
			"price": types.Float64, "active": types.Bool, "created": types.Timestamp,
			"address": types.Object, "tags": types.Array,
		},
		rowData: func(_ testing.TB, rowNumber, batch int) map[string]any {
			data := map[string]any{
				"_id": fmt.Sprintf("%024x", rowNumber), "name": "item-" + strconv.Itoa(rowNumber%5000), "qty": int32(rowNumber % 1000),
				"views": int64(rowNumber) * 13, "price": float64(rowNumber%10000) / 100, "active": rowNumber%4 != 0,
				"created": scenarioBase.Add(time.Duration(rowNumber) * time.Minute),
			}
			if rowNumber%5 != 0 {
				data["address"] = map[string]any{"city": "c" + strconv.Itoa(rowNumber%300), "zip": int32(10000 + rowNumber%900)}
			}
			if rowNumber%2 == 0 {
				data["tags"] = []any{"t" + strconv.Itoa(rowNumber%7), "t" + strconv.Itoa(rowNumber%11)}
			}
			if batch >= 3 && rowNumber%3 == 0 {
				data["promo"], data["score"] = "P"+strconv.Itoa(rowNumber%97), float64(rowNumber%100)/7
			}
			if batch >= 6 {
				data["qty"] = int64(3_000_000_000) + int64(rowNumber)
			}
			if batch >= 8 && rowNumber%4 == 0 {
				data["meta"] = map[string]any{"src": "app", "v": int32(rowNumber % 3)}
			}
			return data
		},
	},
	{ // Kafka: JSON decoded with UseNumber, nested payload; batch 5 adds region and retry
		scenarioName: "kafka_evolve",
		schema: map[string]types.DataType{
			"id": types.Int64, "user": types.String, "amount": types.Float64, "ok": types.Bool,
			"ts": types.String, "payload": types.Object,
		},
		rowData: func(_ testing.TB, rowNumber, batch int) map[string]any {
			data := map[string]any{
				"id": encjson.Number(strconv.Itoa(rowNumber)), "user": "u" + strconv.Itoa(rowNumber%20000),
				"amount":  encjson.Number(strconv.FormatFloat(float64(rowNumber%100000)/100, 'f', 2, 64)),
				"ok":      rowNumber%2 == 0,
				"ts":      scenarioBase.Add(time.Duration(rowNumber%86400) * time.Second).Format(time.RFC3339),
				"payload": map[string]any{"a": encjson.Number(strconv.Itoa(rowNumber % 50)), "b": "x" + strconv.Itoa(rowNumber%9)},
			}
			if batch >= 5 {
				data["region"], data["retry"] = "r"+strconv.Itoa(rowNumber%4), encjson.Number(strconv.Itoa(rowNumber%3))
			}
			return data
		},
	},
	{ // Big rows: 8 KB and 4 KB text, a 50-key nested document, 8 numbers
		scenarioName: "big_rows",
		schema:       bigScenarioSchema(),
		rowData: func(_ testing.TB, rowNumber, _ int) map[string]any {
			data := map[string]any{
				"id": int64(rowNumber), "body": strings.Repeat(string(rune('a'+rowNumber%26)), 8192),
				"body2": strings.Repeat(string(rune('A'+rowNumber%26)), 4096), "doc": bigScenarioDoc(rowNumber % 50),
			}
			for columnIndex := range 8 {
				if columnIndex%2 == 0 {
					data["n"+strconv.Itoa(columnIndex)] = int64(rowNumber * columnIndex)
				} else {
					data["n"+strconv.Itoa(columnIndex)] = float64(rowNumber) * 1.5
				}
			}
			return data
		},
	},
}

func wideScenarioSchema() map[string]types.DataType {
	kinds := []types.DataType{types.Int64, types.String, types.Float64, types.Timestamp, types.Bool}
	schema := map[string]types.DataType{}
	for columnIndex := range 100 {
		schema[fmt.Sprintf("col_%03d", columnIndex)] = kinds[columnIndex%5]
	}
	return schema
}

func bigScenarioSchema() map[string]types.DataType {
	schema := map[string]types.DataType{"id": types.Int64, "body": types.String, "body2": types.String, "doc": types.Object}
	for columnIndex := range 8 {
		schema["n"+strconv.Itoa(columnIndex)] = map[bool]types.DataType{true: types.Int64, false: types.Float64}[columnIndex%2 == 0]
	}
	return schema
}

func bigScenarioDoc(seed int) map[string]any {
	data := make(map[string]any, 50)
	for fieldIndex := range 50 {
		data["field_"+strconv.Itoa(fieldIndex)] = "value-" + strconv.Itoa(seed*fieldIndex)
	}
	return data
}

// batches are the scenario's rows, perBatch rows per batch.
func (s convertScenario) batches(tb testing.TB, perBatch int) [][]types.RawRecord {
	result := make([][]types.RawRecord, scenarioBatches)
	for batchIndex := range result {
		result[batchIndex] = make([]types.RawRecord, perBatch)
		for offset := range result[batchIndex] {
			rowIndex := batchIndex*perBatch + offset
			result[batchIndex][offset] = testRecord(rowIndex, "r", s.rowData(tb, rowIndex, batchIndex))
		}
	}
	return result
}

// TestConvertScenarios runs every scenario through the pipeline, one batch per scenario batch,
// and checks the evolved schema and sample values.
func TestConvertScenarios(t *testing.T) {
	const perBatch = 500
	for _, scenario := range convertScenarios {
		t.Run(scenario.scenarioName, func(t *testing.T) {
			withGOMAXPROCS(t, 4)
			var rows []types.RawRecord
			for _, batch := range scenario.batches(t, perBatch) {
				rows = append(rows, batch...)
			}
			engine := &fakeEngine{}
			table := runV2(t, engine, testStream(scenario.scenarioName, scenario.schema), perBatch, rows)
			got := committedRows(table)
			require.Len(t, got, len(rows))
			typeOf := func(columnName string) arrow.DataType {
				indexes := table.Schema().FieldIndices(columnName)
				require.Len(t, indexes, 1, columnName)
				return table.Schema().Field(indexes[0]).Type
			}
			switch scenario.scenarioName {
			case "pg_typed":
				assert.EqualValues(t, 7, got[7]["id"])
				assert.Equal(t, false, got[7]["c_bool"])
				assert.Equal(t, "n7", got[7]["c_null_text"])
				assert.Nil(t, got[8]["c_null_text"])
			case "pg_wide100":
				assert.Nil(t, got[0]["col_000"])
				assert.Equal(t, "v1-1", got[1]["col_001"])
				assert.Equal(t, false, got[1]["col_004"])
			case "mongo_evolve":
				assert.Equal(t, arrow.PrimitiveTypes.Int64, typeOf("qty"))
				assert.Equal(t, arrow.BinaryTypes.String, typeOf("promo"))
				assert.Equal(t, arrow.PrimitiveTypes.Float64, typeOf("score"))
				assert.Equal(t, arrow.BinaryTypes.String, typeOf("meta"))
				assert.Nil(t, got[0]["address"])
				assert.Equal(t, `{"city":"c1","zip":10001}`, got[1]["address"])
				assert.Equal(t, `["t2","t2"]`, got[2]["tags"])
				assert.EqualValues(t, 1, got[1]["qty"])
				last := len(got) - 1
				assert.EqualValues(t, 3_000_000_000+int64(last), got[last]["qty"])
				assert.Nil(t, got[0]["promo"])
				assert.Equal(t, fmt.Sprintf(`{"src":"app","v":%d}`, (last-3)%3), got[last-3]["meta"])
			case "kafka_evolve":
				assert.Equal(t, arrow.BinaryTypes.String, typeOf("region"))
				assert.Equal(t, arrow.PrimitiveTypes.Int64, typeOf("retry"))
				assert.EqualValues(t, 3, got[3]["id"])
				assert.Equal(t, `{"a":1,"b":"x1"}`, got[1]["payload"])
				assert.Nil(t, got[0]["region"])
				assert.Equal(t, "r1", got[5*perBatch+1]["region"])
			case "big_rows":
				assert.Len(t, got[1]["body"], 8192)
				assert.Contains(t, got[1]["doc"], `"field_2":"value-2"`)
			}
		})
	}
}

// BenchmarkConvert converts every scenario's 10 batches of 10,000 rows on a fresh table per op,
// schema changes included.
func BenchmarkConvert(b *testing.B) {
	const perBatch = 10000
	for _, scenario := range convertScenarios {
		b.Run(scenario.scenarioName, func(b *testing.B) {
			batches := scenario.batches(b, perBatch)
			b.ReportAllocs()
			b.StopTimer()
			for range b.N {
				stream := testStream(scenario.scenarioName, scenario.schema)
				pool, err := NewPool(context.Background(), &fakeEngine{}, []types.StreamInterface{stream}, perBatch)
				require.NoError(b, err)
				thread, _, err := pool.NewThread(context.Background(), stream, ThreadOptions{})
				require.NoError(b, err)
				b.StartTimer()
				for _, rows := range batches {
					records, err := thread.prepare(context.Background(), rows)
					if err != nil {
						b.Fatal(err)
					}
					releaseRecords(records)
				}
				b.StopTimer()
				_ = thread.Close(context.Background(), nil)
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*scenarioBatches*perBatch), "ns/row")
		})
	}
}

func TestRawDataIsTodaysJSON(t *testing.T) {
	stream := testStream("raw", map[string]types.DataType{"Region": types.String, "day": types.TimestampMicro},
		withRaw(), withPartition("/{Region, identity}/{day, day}/{now(), hour}"))
	when := time.Date(2024, 2, 3, 4, 5, 6, 789123456, time.FixedZone("x", 3600))
	rows := []types.RawRecord{
		testRecord(0, "c", map[string]any{
			"Region": "eu", "day": when, "html": "<a href=\"x\">&</a>", "unicode": "héllo 世界  ",
			"nested": map[string]any{"z": 1, "a": []any{1, "two", nil, 3.5}}, "nil": nil,
			"bytes": []byte{0, 1, 2, 255}, "big": int64(math.MaxInt64), "num": encjson.Number("12.50"),
			"float": 1e21, "small": 1e-7, "bool": true,
		}),
		testRecord(1, "u", map[string]any{}),
		testRecord(2, "d", map[string]any{"region": "lower-case key", "day": "2024-01-01"}),
	}
	engine := &fakeEngine{}
	table := runV2(t, engine, stream, 10, rows)
	got := committedRows(table)
	require.Len(t, got, len(rows))
	for rowIndex, record := range rows {
		want, err := encjson.Marshal(record.Data) // today: iceberg.go and parquet.go raw paths
		require.NoError(t, err)
		assert.Equal(t, string(want), got[rowIndex][constants.StringifiedData], "row %d", rowIndex)
		assert.Equal(t, record.OlakeColumns[constants.OlakeID], got[rowIndex][constants.OlakeID])
		assert.Equal(t, record.OlakeColumns[constants.OpType], got[rowIndex][constants.OpType])
		assert.Equal(t, testTime.UnixMicro(), got[rowIndex][constants.OlakeTimestamp])
	}
	// Partition columns, read from the source row by the regex's name (Source), else by the
	// destination name.
	assert.Equal(t, "eu", got[0]["region"])
	assert.Equal(t, when.UnixMicro(), got[0]["day"])
	assert.NotContains(t, got[1], "region")
	assert.NotContains(t, got[1], "day")
	assert.Equal(t, "lower-case key", got[2]["region"])
	assert.Equal(t, time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC).UnixMicro(), got[2]["day"])

	// A raw table never evolves: new keys stay inside data.
	assert.Empty(t, table.proposalList())
	assert.Zero(t, table.writerList()[0].evolves)
}

func TestRawPartitionSourceWinsOverDestinationName(t *testing.T) {
	stream := testStream("rawboth", map[string]types.DataType{"Region": types.String},
		withRaw(), withPartition("/{Region, identity}"))
	table := runV2(t, &fakeEngine{}, stream, 10, []types.RawRecord{
		testRecord(0, "c", map[string]any{"Region": "from source key", "region": "from destination key"}),
	})
	assert.Equal(t, "from source key", committedRows(table)[0]["region"])
}

func TestRawUnmarshalableDataFailsTheBatch(t *testing.T) {
	stream := testStream("rawnan", nil, withRaw())
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	require.NoError(t, thread.Push(context.Background(), testRecord(0, "c", map[string]any{"f": math.NaN()}), 1))
	err := thread.Close(context.Background(), nil)
	require.ErrorContains(t, err, "failed to marshal raw data")
	assert.True(t, destination.IsWriteFailure(err))
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
}

func TestRawPartitionValueThatDoesntFit(t *testing.T) {
	stream := testStream("rawbad", map[string]types.DataType{"day": types.TimestampMicro},
		withRaw(), withPartition("/{day, day}"))
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	require.NoError(t, thread.Push(context.Background(), testRecord(0, "c", map[string]any{"day": "not a date"}), 1))
	err := thread.Close(context.Background(), nil)
	require.ErrorContains(t, err, "column day")
	assert.True(t, destination.IsWriteFailure(err))
}

func TestRawFilterIsNeverApplied(t *testing.T) {
	stream := testStream("rawfilter", map[string]types.DataType{"v": types.Int64}, withRaw(),
		withFilter("", types.FilterCondition{Column: "v", Operator: ">", Value: 100.0}))
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{Filter: destination.FilterOptions{Apply: true}})
	require.NoError(t, thread.Push(context.Background(), testRecord(0, "c", map[string]any{"v": int64(1)}), 1))
	require.NoError(t, thread.Close(context.Background(), nil))
	assert.Equal(t, []string{"0"}, olakeIDs(committedRows(engine.table(stream.ID()))))
	assert.Zero(t, pool.GetStats().RecordsFiltered.Load())
}

func TestRawAcrossPartsKeepsOrder(t *testing.T) {
	withGOMAXPROCS(t, 3)
	stream := testStream("rawparts", nil, withRaw())
	rows := make([]types.RawRecord, 1000)
	for rowIndex := range rows {
		rows[rowIndex] = testRecord(rowIndex, "c", map[string]any{"i": rowIndex})
	}
	table := runV2(t, &fakeEngine{}, stream, 1000, rows)
	assert.Equal(t, consecutiveIDs(0, 1000), olakeIDs(committedRows(table)))
	assert.Len(t, table.writerList()[0].records, 3)
}
