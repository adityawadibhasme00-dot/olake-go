package pipeline

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/typeutils"
)

// filterColumns is the discovered schema of the filter parity stream.
var filterColumns = map[string]types.DataType{
	"i":  types.Int64,
	"n":  types.Int32,
	"f":  types.Float64,
	"g":  types.Float32,
	"s":  types.String,
	"b":  types.Bool,
	"ts": types.TimestampMicro,
	"d":  types.DecimalOf(10, 2),
}

// filterRows covers every kind of value the filter meets: nulls in every column, NaN and
// infinities, -0, empty strings, unicode, booleans both ways, deletes and a column ("m") whose
// values mix ints and strings, which a batch converts to string.
func filterRows(t *testing.T) []types.RawRecord {
	t.Helper()
	timeOnDay := func(dayOfMonth int) time.Time { return time.Date(2024, 1, dayOfMonth, 10, 0, 0, 0, time.UTC) }
	twoPlaceDecimal := func(text string) typeutils.Decimal { return mustDecimal(t, types.DecimalOf(10, 2), text) }
	return []types.RawRecord{
		testRecord(0, "c", map[string]any{"i": int64(5), "n": int32(1), "f": 1.5, "g": float32(1.5), "s": "apple", "b": true, "ts": timeOnDay(1), "d": twoPlaceDecimal("1.50"), "m": int64(10)}),
		testRecord(1, "c", map[string]any{"i": int64(-3), "n": int32(-7), "f": math.NaN(), "g": float32(math.NaN()), "s": "Banana", "b": false, "ts": timeOnDay(2), "d": twoPlaceDecimal("-2.25"), "m": "x"}),
		testRecord(2, "u", map[string]any{"i": nil, "n": nil, "f": nil, "g": nil, "s": nil, "b": nil, "ts": nil, "d": nil, "m": nil}),
		testRecord(3, "d", map[string]any{"i": int64(10), "n": int32(0), "f": math.Copysign(0, -1), "g": float32(0), "s": "", "b": true, "ts": timeOnDay(3), "d": twoPlaceDecimal("1.5"), "m": int64(9)}),
		testRecord(4, "r", map[string]any{"i": int64(5), "n": int32(100), "f": math.Inf(1), "g": float32(math.Inf(-1)), "s": "apple pie", "b": false, "ts": timeOnDay(1), "d": twoPlaceDecimal("99999999.99")}),
		testRecord(5, "c", map[string]any{"i": int64(0), "n": int32(1), "f": -2.5, "g": float32(3.25), "s": "ünïcödé 世界", "b": true, "ts": timeOnDay(31), "d": twoPlaceDecimal("0")}),
		testRecord(6, "d", map[string]any{"i": nil, "f": 7.0, "s": "zebra", "ts": timeOnDay(2), "m": "10"}),
		testRecord(7, "u", map[string]any{"i": int64(math.MaxInt64), "n": int32(math.MinInt32), "f": 1e300, "s": "apple", "b": false, "d": twoPlaceDecimal("-0.01")}),
	}
}

// todayFilter runs the v1 reference on rows: todayConvert, then todayFilterRecords with the batch's
// fields. It returns the kept rows' IDs.
func todayFilter(t *testing.T, stream *types.ConfiguredStream, rows []types.RawRecord, keepDeletes bool,
) ([]string, error) {
	t.Helper()
	fields, converted := todayConvert(t, stream, rows)
	records := make([]types.RawRecord, len(rows))
	for rowIndex := range rows {
		records[rowIndex] = types.RawRecord{Data: converted[rowIndex], OlakeColumns: rows[rowIndex].OlakeColumns}
	}
	filter, legacy, err := stream.GetFilter()
	require.NoError(t, err)
	kept, err := todayFilterRecords(records, filter, legacy, fields, stream.ResolveColumnName, keepDeletes)
	if err != nil {
		return nil, err
	}
	result := make([]string, len(kept))
	for recordIndex, record := range kept {
		result[recordIndex], _ = record.OlakeColumns[constants.OlakeID].(string)
	}
	return result, nil
}

// v2Filter pushes rows through one filtering Thread, as one batch, and returns the committed
// rows' IDs and the RecordsFiltered count.
func v2Filter(t *testing.T, stream *types.ConfiguredStream, rows []types.RawRecord, keepDeletes bool,
) ([]string, int64, error) {
	t.Helper()
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, int64(len(rows)+1), stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{ThreadID: "f", Filter: destination.FilterOptions{Apply: true, KeepDeletes: keepDeletes}})
	for _, record := range rows {
		require.NoError(t, thread.Push(context.Background(), record, 1))
	}
	if err := thread.Close(context.Background(), &types.MetadataState{}); err != nil {
		return nil, 0, err
	}
	return olakeIDs(committedRows(engine.table(stream.ID()))), pool.GetStats().RecordsFiltered.Load(), nil
}

// assertFilterParity checks that the pipeline keeps exactly the rows the v1 reference keeps, in order,
// and counts the rest as filtered.
func assertFilterParity(t *testing.T, logicalOperator string, keepDeletes bool, conditions ...types.FilterCondition) {
	t.Helper()
	stream := testStream("filtered", filterColumns, withFilter(logicalOperator, conditions...))
	rows := filterRows(t)
	want, wantErr := todayFilter(t, stream, rows, keepDeletes)
	got, filtered, err := v2Filter(t, stream, rows, keepDeletes)
	if wantErr != nil {
		require.Errorf(t, err, "today failed with %v", wantErr)
		return
	}
	require.NoError(t, err)
	assert.Equal(t, want, got)
	assert.Equal(t, int64(len(rows)-len(want)), filtered)
}

func TestFilterParityEveryOperatorAndType(t *testing.T) {
	operators := []string{"=", "!=", "<", "<=", ">", ">="}
	values := map[string][]any{
		"i":  {5.0, "5", -3.0, 0.0, 4.5, "10", float64(math.MaxInt64), nil},
		"n":  {1.0, "0", -7.0, 100.5, nil},
		"f":  {1.5, "1.5", 0.0, -2.5, 7.0, "NaN", "Inf", "-Inf", 1e300, nil},
		"g":  {1.5, 3.25, 0.0, "NaN", "-Inf", nil},
		"s":  {"apple", "Banana", "", "apple pie", "ünïcödé 世界", 10.0, "zebra", nil},
		"b":  {true, false, "true", "false", nil},
		"ts": {"2024-01-02T10:00:00Z", "2024-01-01", "2024-01-31T10:00:00+00:00", "2024-01-02 10:00:00", nil},
		"d":  {"1.5", "1.50", 1.5, "-2.25", "0", "-0.01", "99999999.99", "1.505", "123456789012.345", nil},
		"m":  {"10", 10.0, "9", "x", nil},
	}
	for columnName, columnValues := range values {
		for _, operator := range operators {
			for _, value := range columnValues {
				t.Run(columnName+operator+typeName(value), func(t *testing.T) {
					assertFilterParity(t, "", false, types.FilterCondition{Column: columnName, Operator: operator, Value: value})
				})
			}
		}
	}
}

// typeName names a subtest by its filter value.
func typeName(value any) string {
	switch typedValue := value.(type) {
	case nil:
		return "null"
	case string:
		return "'" + typedValue + "'"
	}
	return fmt.Sprint(value)
}

func TestFilterParityAndOr(t *testing.T) {
	cases := []struct {
		testName        string
		logicalOperator string
		conditions      []types.FilterCondition
	}{
		{"and", "and", []types.FilterCondition{{Column: "i", Operator: ">", Value: 0.0}, {Column: "s", Operator: "=", Value: "apple"}}},
		{"AND upper", "AND", []types.FilterCondition{{Column: "i", Operator: ">=", Value: -3.0}, {Column: "b", Operator: "=", Value: false}}},
		{"default is and", "", []types.FilterCondition{{Column: "f", Operator: "<", Value: 2.0}, {Column: "g", Operator: ">", Value: 0.0}}},
		{"or", "or", []types.FilterCondition{{Column: "i", Operator: ">", Value: 5.0}, {Column: "s", Operator: "=", Value: "apple"}}},
		{"OR upper", "OR", []types.FilterCondition{{Column: "b", Operator: "=", Value: true}, {Column: "f", Operator: "=", Value: "NaN"}}},
		// GetFilter reformats " OR " to "_or_", which is not OR, so the conditions are ANDed.
		{"padded or is and", " OR ", []types.FilterCondition{{Column: "i", Operator: ">", Value: 5.0}, {Column: "s", Operator: "=", Value: "apple"}}},
		{"or with nulls", "or", []types.FilterCondition{{Column: "i", Operator: "=", Value: nil}, {Column: "s", Operator: "!=", Value: nil}}},
		{"and with nulls", "and", []types.FilterCondition{{Column: "i", Operator: "!=", Value: 5.0}, {Column: "d", Operator: "!=", Value: nil}}},
		{"or of null orderings", "or", []types.FilterCondition{{Column: "i", Operator: "<", Value: nil}, {Column: "s", Operator: ">", Value: nil}}},
		{"or same column", "or", []types.FilterCondition{{Column: "i", Operator: "<", Value: 0.0}, {Column: "i", Operator: ">", Value: 5.0}}},
		{"and over NaN", "and", []types.FilterCondition{{Column: "f", Operator: ">=", Value: 1.5}, {Column: "f", Operator: "<=", Value: 1.5}}},
		{"or bools ordered", "or", []types.FilterCondition{{Column: "b", Operator: "<", Value: true}, {Column: "b", Operator: ">", Value: true}}},
		{"unknown operator and", "and", []types.FilterCondition{{Column: "i", Operator: "~", Value: 5.0}, {Column: "s", Operator: "=", Value: "apple"}}},
		{"unknown operator or", "or", []types.FilterCondition{{Column: "i", Operator: "LIKE", Value: 5.0}, {Column: "s", Operator: "=", Value: "apple"}}},
		{"unknown operator against null", "or", []types.FilterCondition{{Column: "i", Operator: "==", Value: nil}}},
		{"three conditions", "or", []types.FilterCondition{
			{Column: "ts", Operator: "<", Value: "2024-01-02"}, {Column: "d", Operator: ">", Value: "100"}, {Column: "m", Operator: "=", Value: "x"},
		}},
	}
	for _, keepDeletes := range []bool{false, true} {
		for _, testCase := range cases {
			t.Run(fmt.Sprintf("%s/keepDeletes=%t", testCase.testName, keepDeletes), func(t *testing.T) {
				assertFilterParity(t, testCase.logicalOperator, keepDeletes, testCase.conditions...)
			})
		}
	}
}

func TestFilterParityKeepDeletesEveryOperator(t *testing.T) {
	for _, operator := range []string{"=", "!=", "<", "<=", ">", ">=", "?"} {
		for _, value := range []any{5.0, nil} {
			t.Run(operator+typeName(value), func(t *testing.T) {
				assertFilterParity(t, "", true, types.FilterCondition{Column: "i", Operator: operator, Value: value})
			})
		}
	}
}

func TestFilterParityErrors(t *testing.T) {
	cases := []struct {
		testName  string
		condition types.FilterCondition
		want      string
	}{
		{"missing column", types.FilterCondition{Column: "nope", Operator: "=", Value: 1.0}, "filter column [nope] missing from schema"},
		{"value that doesn't parse", types.FilterCondition{Column: "i", Operator: "=", Value: "abc"}, "failed to parse filter value for column [i]"},
		{"bool that doesn't parse", types.FilterCondition{Column: "b", Operator: "=", Value: "maybe"}, "failed to parse filter value for column [b]"},
		{"time that doesn't parse", types.FilterCondition{Column: "ts", Operator: ">", Value: "yesterday"}, "failed to parse filter value for column [ts]"},
	}
	for _, testCase := range cases {
		t.Run(testCase.testName, func(t *testing.T) {
			stream := testStream("filtered", filterColumns, withFilter("", testCase.condition))
			rows := filterRows(t)
			_, todayErr := todayFilter(t, stream, rows, false)
			require.Error(t, todayErr)
			_, _, err := v2Filter(t, stream, rows, false)
			require.ErrorContains(t, err, testCase.want)
		})
	}
}

// A batch of deletes alone, kept through the filter, never reads the filter's columns, so a
// filter column the batch lacks is no error.
func TestFilterOnlyDeletesSkipFilterColumns(t *testing.T) {
	stream := testStream("deletes", nil, withFilter("", types.FilterCondition{Column: "nope", Operator: "=", Value: 1.0}))
	rows := []types.RawRecord{testRecord(0, "d", map[string]any{"a": 1}), testRecord(1, "d", map[string]any{"a": 2})}
	want, err := todayFilter(t, stream, rows, true)
	require.NoError(t, err)
	got, filtered, err := v2Filter(t, stream, rows, true)
	require.NoError(t, err)
	assert.Equal(t, want, got)
	assert.Equal(t, []string{"0", "1"}, got)
	assert.Zero(t, filtered)

	// Without keepDeletes the column is read and missing.
	_, _, err = v2Filter(t, stream, rows, false)
	require.ErrorContains(t, err, "filter column [nope] missing from schema")
}

func TestFilterKeepsSourceOrderAcrossParts(t *testing.T) {
	withGOMAXPROCS(t, 4)
	stream := testStream("parts", map[string]types.DataType{"v": types.Int64},
		withFilter("or", types.FilterCondition{Column: "v", Operator: "<", Value: 100.0},
			types.FilterCondition{Column: "v", Operator: ">=", Value: 1900.0}))
	rows := make([]types.RawRecord, 2000)
	for rowIndex := range rows {
		rows[rowIndex] = testRecord(rowIndex, "c", map[string]any{"v": int64(rowIndex)})
	}
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, int64(len(rows)), stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{Filter: destination.FilterOptions{Apply: true}})
	for _, record := range rows {
		require.NoError(t, thread.Push(context.Background(), record, 1))
	}
	require.NoError(t, thread.Close(context.Background(), &types.MetadataState{}))
	table := engine.table(stream.ID())
	assert.Equal(t, append(consecutiveIDs(0, 100), consecutiveIDs(1900, 100)...), olakeIDs(committedRows(table)))
	assert.Equal(t, int64(1800), pool.GetStats().RecordsFiltered.Load())
	writer := table.writerList()[0]
	// Four parts of 500 rows, each filtered on its own: the two middle ones keep no row and are
	// never written.
	assert.Equal(t, 2, writer.writes)
	for _, record := range writer.records { // the filter keeps the table's schema and field IDs
		assert.True(t, record.Schema().Equal(table.Schema()))
	}
}

func TestFilterAllRowsFilteredWritesNothingAndCommits(t *testing.T) {
	stream := testStream("none", map[string]types.DataType{"v": types.Int64},
		withFilter("", types.FilterCondition{Column: "v", Operator: ">", Value: 1000.0}))
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 2, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{Filter: destination.FilterOptions{Apply: true}})
	for rowIndex := range 5 {
		require.NoError(t, thread.Push(context.Background(), testRecord(rowIndex, "c", map[string]any{"v": int64(rowIndex)}), 1))
	}
	state := &types.MetadataState{}
	require.NoError(t, thread.Close(context.Background(), state))
	table := engine.table(stream.ID())
	writer := table.writerList()[0]
	assert.Zero(t, writer.writes)
	require.Len(t, table.commits(), 1)
	assert.Same(t, state, table.commits()[0].state)
	assert.Equal(t, int64(5), pool.GetStats().RecordsFiltered.Load())
	assert.Equal(t, int64(5), pool.GetStats().ReadCount.Load())
}

func TestFilterNotAppliedWithoutOption(t *testing.T) {
	stream := testStream("off", map[string]types.DataType{"v": types.Int64},
		withFilter("", types.FilterCondition{Column: "v", Operator: ">", Value: 1000.0}))
	table := runV2(t, &fakeEngine{}, stream, 10, []types.RawRecord{testRecord(0, "c", map[string]any{"v": int64(1)})})
	assert.Equal(t, []string{"0"}, olakeIDs(committedRows(table)))
}

// The stream resolves its filter's columns to destination names and leaves out what the destination
// never filters: no filter, a legacy one (pushed down to the source) and a raw stream's.
func TestTableSettingsFilter(t *testing.T) {
	condition := types.FilterCondition{Column: "Mixed Case", Operator: "=", Value: 1.0}

	settings, err := testStream("x", nil, withFilter("Or", condition)).TableSettings()
	require.NoError(t, err)
	require.NotNil(t, settings.Filter)
	assert.Equal(t, "or", settings.Filter.LogicalOperator)
	require.Len(t, settings.Filter.Conditions, 1)
	assert.Equal(t, "mixed_case", settings.Filter.Conditions[0].Column, "column resolved to its destination name")

	for name, stream := range map[string]*types.ConfiguredStream{
		"no filter": testStream("x", nil),
		"legacy": func() *types.ConfiguredStream {
			legacyStream := testStream("x", nil)
			legacyStream.StreamMetadata.Filter = `a > 3 and b = "x"`
			return legacyStream
		}(),
		"raw": testStream("x", nil, withRaw(), withFilter("and", condition)),
	} {
		settings, err := stream.TableSettings()
		require.NoError(t, err, name)
		assert.Nil(t, settings.Filter, name)
	}

	// A legacy filter that doesn't parse fails.
	unparsableStream := testStream("x", nil)
	unparsableStream.StreamMetadata.Filter = "a >>> 3"
	_, err = unparsableStream.TableSettings()
	require.ErrorContains(t, err, "stream[db.x]: failed to parse filter")
}

// TestFilterDateColumns filters a date and a date-time column without zone on the values a source
// sends for them.
func TestFilterDateColumns(t *testing.T) {
	day := func(dayOfMonth int) typeutils.Date {
		return typeutils.NewDate(time.Date(2024, 3, dayOfMonth, 0, 0, 0, 0, time.UTC))
	}
	cases := []struct {
		testName   string
		columnType types.DataType
		condition  types.FilterCondition
		rows       []types.RawRecord
		want       []string
	}{
		{
			testName: "date", columnType: types.Date,
			condition: types.FilterCondition{Column: "v", Operator: ">=", Value: "2024-03-10"},
			rows: []types.RawRecord{testRecord(0, "c", map[string]any{"v": day(9)}), testRecord(1, "c", map[string]any{"v": day(10)}),
				testRecord(2, "c", map[string]any{"v": day(11)})},
			want: []string{"1", "2"},
		},
		{
			testName: "timestamp without zone", columnType: types.DateTime,
			condition: types.FilterCondition{Column: "v", Operator: "=", Value: "2024-03-10 10:00:00"},
			rows: []types.RawRecord{
				testRecord(0, "c", map[string]any{"v": typeutils.NewDateTime(time.Date(2024, 3, 10, 9, 59, 59, 0, time.UTC))}),
				testRecord(1, "c", map[string]any{"v": typeutils.NewDateTime(time.Date(2024, 3, 10, 10, 0, 0, 0, time.UTC))}),
			},
			want: []string{"1"},
		},
	}
	for _, testCase := range cases {
		t.Run(testCase.testName, func(t *testing.T) {
			stream := testStream("dates", map[string]types.DataType{"v": testCase.columnType}, withFilter("AND", testCase.condition))
			got, filtered, err := v2Filter(t, stream, testCase.rows, false)
			require.NoError(t, err)
			assert.Equal(t, testCase.want, got)
			assert.Equal(t, int64(len(testCase.rows)-len(testCase.want)), filtered)
		})
	}
}
