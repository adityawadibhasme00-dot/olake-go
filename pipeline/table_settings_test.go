package pipeline

import (
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
)

// tableSettings is what NewPool builds for a stream: its table settings, validated, and the
// schema a new table starts with.
func tableSettings(stream *types.ConfiguredStream) (types.TableSettings, *arrow.Schema, error) {
	settings, err := stream.TableSettings()
	if err == nil {
		err = settings.Validate()
	}
	if err != nil {
		return types.TableSettings{}, nil, err
	}
	return settings, destination.StartingSchema(&settings), nil
}

// fieldList is a schema's fields as name → type text, in order, with nullability.
func fieldList(schema *arrow.Schema) [][3]any {
	result := make([][3]any, 0, schema.NumFields())
	for _, schemaField := range schema.Fields() {
		result = append(result, [3]any{schemaField.Name, schemaField.Type.String(), schemaField.Nullable})
	}
	return result
}

func TestTableSettingsNormalized(t *testing.T) {
	appendMode := true
	updateType := string(types.UpdateTypePosition)
	stream := testStream("orders", map[string]types.DataType{
		"Name":       types.String,
		"age":        types.Int32,
		"Created At": types.TimestampNano,
		"price":      types.DecimalOf(10, 2),
		"uuid":       types.FixedBinaryOf(16),
		"tags":       types.Array,
		"blob":       types.Binary,
	}, withPartition(`/{ "Created At" , day}/{now(), hour}`))
	stream.StreamMetadata.DestinationDatabase = "Sales DB"
	stream.StreamMetadata.DestinationTable = "orders_v2"
	stream.StreamMetadata.AppendMode = &appendMode
	stream.StreamMetadata.UpdateType = &updateType
	stream.StreamMetadata.DedupKeys = []string{"Name"}

	got, schema, err := tableSettings(stream)
	require.NoError(t, err)
	assert.Equal(t, types.TableRef{StreamID: "db.orders", Database: "sales_db", Namespace: "db", DestinationTable: "orders_v2"}, got.Table)
	assert.False(t, got.Raw)
	assert.True(t, got.Append)
	assert.Equal(t, types.UpdateTypePosition, got.UpdateType)
	assert.False(t, got.UnmatchedUpdateAsInsert, "append mode never upserts")
	assert.Equal(t, `/{ "Created At" , day}/{now(), hour}`, got.PartitionRegex)
	assert.Equal(t, []types.PartitionField{
		{Column: "created_at", Source: "Created At", Args: []string{"day"}},
		{Column: constants.OlakeTimestamp, Source: constants.OlakeTimestamp, Args: []string{"hour"}},
	}, got.Partitions)
	assert.Equal(t, [][3]any{
		{constants.CdcTimestamp, "timestamp[us, tz=UTC]", true},
		{constants.OlakeID, "utf8", true},
		{constants.OlakeTimestamp, "timestamp[us, tz=UTC]", true},
		{constants.OpType, "utf8", true},
		{"age", "int32", true},
		{"blob", "binary", true},
		{"created_at", "timestamp[us, tz=UTC]", true},
		{"name", "utf8", true},
		{"price", "decimal(10, 2)", true},
		{"tags", "utf8", true},
		{"uuid", "fixed_size_binary[16]", true},
	}, fieldList(schema))
	for _, schemaField := range schema.Fields() {
		assert.False(t, schemaField.HasMetadata(), "no field IDs before the engine opens the table")
	}
	assert.Equal(t, "created_at", got.ResolveColumn("Created At"))
	assert.Equal(t, constants.OlakeID, got.ResolveColumn(constants.OlakeID))
}

func TestTableSettingsUpsertAndDefaults(t *testing.T) {
	stream := testStream("plain", map[string]types.DataType{"id": types.Int64})
	stream.Stream.DestinationDatabase = "" // discover sets one; a stream without one is possible
	stream.StreamMetadata.DedupKeys = []string{"id"}
	got, _, err := tableSettings(stream)
	require.NoError(t, err)
	assert.Equal(t, types.TableRef{StreamID: "db.plain", Namespace: "db", DestinationTable: "plain"}, got.Table,
		"no database override: the engine picks its default")
	assert.False(t, got.Append)
	assert.True(t, got.UnmatchedUpdateAsInsert)
	assert.Equal(t, types.UpdateTypeEquality, got.UpdateType)
	assert.Empty(t, got.Partitions)
}

func TestTableSettingsSourceColumnNames(t *testing.T) {
	stream := testStream("src", map[string]types.DataType{"Mixed Case": types.Int64})
	stream.StreamMetadata.UseSourceColumnNames = true
	got, schema, err := tableSettings(stream)
	require.NoError(t, err)
	assert.Len(t, schema.FieldIndices("Mixed Case"), 1)
	assert.Equal(t, "Mixed Case", got.ResolveColumn("Mixed Case"))
}

// A column the source adds after discover follows the stream's setting, also when no discovered
// column shows which one it is: id and val are named the same either way.
func TestTableSettingsResolvesColumnAddedAfterDiscover(t *testing.T) {
	for keepSourceNames, want := range map[bool]string{true: "NewCol", false: "newcol"} {
		stream := testStream("added", map[string]types.DataType{"id": types.Int64, "val": types.String})
		stream.StreamMetadata.UseSourceColumnNames = keepSourceNames
		got, _, err := tableSettings(stream)
		require.NoError(t, err)
		assert.Equal(t, want, got.ResolveColumn("NewCol"), "use_source_column_names=%t", keepSourceNames)
	}
}

func TestTableSettingsSelectedColumns(t *testing.T) {
	stream := testStream("sel", map[string]types.DataType{"a": types.Int64, "b": types.String, "c": types.Bool},
		withPartition("/{c, identity}"))
	stream.StreamMetadata.SelectedColumns = &types.SelectedColumns{Columns: []string{"a"}}
	_, schema, err := tableSettings(stream)
	require.NoError(t, err)
	names := []string{}
	for _, schemaField := range schema.Fields() {
		names = append(names, schemaField.Name)
	}
	assert.Equal(t, []string{constants.CdcTimestamp, constants.OlakeID, constants.OlakeTimestamp, constants.OpType, "a"},
		names, "unselected columns are left out; OLake columns are always kept")

	// Raw: a partition column the user didn't select is left out too.
	rawStream := testStream("selraw", map[string]types.DataType{"a": types.Int64, "c": types.Bool},
		withRaw(), withPartition("/{c, identity}/{a, identity}"))
	rawStream.StreamMetadata.SelectedColumns = &types.SelectedColumns{Columns: []string{"a"}}
	_, schema, err = tableSettings(rawStream)
	require.NoError(t, err)
	assert.Equal(t, [][3]any{
		{constants.CdcTimestamp, "timestamp[us, tz=UTC]", true},
		{constants.OlakeID, "utf8", true},
		{constants.OlakeTimestamp, "timestamp[us, tz=UTC]", true},
		{constants.OpType, "utf8", true},
		{"a", "int64", true},
		{constants.StringifiedData, "utf8", true},
	}, fieldList(schema))
}

func TestTableSettingsRaw(t *testing.T) {
	stream := testStream("raw", map[string]types.DataType{
		"Region":  types.String,
		"day":     types.TimestampMilli,
		"payload": types.Object,
		"data":    types.String, // a source column named data: the raw layout's data is the row
	}, withRaw(), withPartition("/{Region, identity}/{day, day}/{now(), day}"))
	got, schema, err := tableSettings(stream)
	require.NoError(t, err)
	assert.True(t, got.Raw)
	assert.Equal(t, [][3]any{
		{constants.CdcTimestamp, "timestamp[us, tz=UTC]", true},
		{constants.OlakeID, "utf8", true},
		{constants.OlakeTimestamp, "timestamp[us, tz=UTC]", true},
		{constants.OpType, "utf8", true},
		{"day", "timestamp[us, tz=UTC]", true},
		{"region", "utf8", true},
		{constants.StringifiedData, "utf8", true},
	}, fieldList(schema))
	assert.Equal(t, []types.PartitionField{
		{Column: "region", Source: "Region", Args: []string{"identity"}},
		{Column: "day", Source: "day", Args: []string{"day"}},
		{Column: constants.OlakeTimestamp, Source: constants.OlakeTimestamp, Args: []string{"day"}},
	}, got.Partitions)
}

// With normalization off, a partition on data or on a column the catalog lacks is refused before
// anything is written: the layout is fixed from the catalog, so the value exists only inside data.
func TestTableSettingsRawPartitionChecks(t *testing.T) {
	columns := map[string]types.DataType{"Region": types.String, "data": types.String}
	for _, testCase := range []struct{ regex, wantErr string }{
		{"/{Status,null_Status,}", `partition column "Status" is not in the catalog`},
		{"/{Region, identity}/{missing, identity}", `partition column "missing" is not in the catalog`},
		{"/{data, identity}", `partition column "data" is the data column`},
		{"/{Data,,}", `partition column "Data" is the data column`},
	} {
		_, _, err := tableSettings(testStream("rawcheck", columns, withRaw(), withPartition(testCase.regex)))
		require.ErrorIs(t, err, constants.ErrNonRetryable, testCase.regex)
		assert.ErrorContains(t, err, testCase.wantErr, testCase.regex)
	}

	unselected := testStream("rawcheck", columns, withRaw(), withPartition("/{Region, identity}"))
	unselected.StreamMetadata.SelectedColumns = &types.SelectedColumns{Columns: []string{"data"}}
	_, _, err := tableSettings(unselected)
	require.NoError(t, err, "a catalog column the user didn't select passes, as today")

	_, _, err = tableSettings(testStream("normalized", columns, withPartition("/{Status,null_Status,}")))
	require.NoError(t, err, "normalization on: a new column is added when it arrives")
}

func TestPartitionFields(t *testing.T) {
	cases := []struct {
		regex string
		want  []types.PartitionField
	}{
		{"", nil},
		{"/plain/path", nil},
		{"/{id, bucket[16]}", []types.PartitionField{{Column: "id", Source: "id", Args: []string{"bucket[16]"}}}},
		// Parquet's grammar: column, default, granularity; quotes and spaces trimmed.
		{`/{"Event Time", 'unknown', day}/year={now(),year}`, []types.PartitionField{
			{Column: "event_time", Source: "Event Time", Args: []string{"unknown", "day"}},
			{Column: constants.OlakeTimestamp, Source: constants.OlakeTimestamp, Args: []string{"year"}},
		}},
		{"/{col}", []types.PartitionField{{Column: "col", Source: "col", Args: []string{}}}},
	}
	for _, testCase := range cases {
		t.Run(testCase.regex, func(t *testing.T) {
			got, err := testStream("p", nil, withPartition(testCase.regex)).TableSettings()
			require.NoError(t, err)
			assert.Equal(t, testCase.want, got.Partitions)
		})
	}
}

func TestDestinationDatabaseOverride(t *testing.T) {
	stream := testStream("db", nil)
	assert.Equal(t, stream.GetDestinationDatabase(nil), stream.TableRef().Database, "discover's database")
	stream.Stream.DestinationDatabase = ""
	assert.Empty(t, stream.TableRef().Database)
	stream.Stream.DestinationDatabase = "From Discover"
	assert.Equal(t, "from_discover", stream.TableRef().Database)
	stream.StreamMetadata.DestinationDatabase = "user:choice"
	assert.Equal(t, "user_choice", stream.TableRef().Database, "the user's setting wins, reformatted")
}

func TestDiscoveredColumnsCollision(t *testing.T) {
	stream := testStream("dup", map[string]types.DataType{"A B": types.Int64, "a_b": types.String, "a-b": types.Bool})
	settings, err := stream.TableSettings()
	require.NoError(t, err)
	var got []types.TableColumn
	for _, column := range settings.Columns {
		if column.Name == "a_b" {
			got = append(got, column)
		}
	}
	require.Len(t, got, 1)
	assert.Equal(t, "A B", got[0].Source, "the source column that sorts first keeps the name")
}

func TestArrowTypeMatchesToday(t *testing.T) {
	allTypes := []types.DataType{
		types.Null, types.Int32, types.Int64, types.Float32, types.Float64, types.String, types.Bool,
		types.Object, types.Array, types.Unknown, types.Timestamp, types.TimestampMilli,
		types.TimestampMicro, types.TimestampNano, types.Date, types.DateTime, types.Binary,
		types.DecimalOf(10, 2), types.DecimalOf(38, 9), types.DecimalOf(1, 0), types.FixedBinaryOf(16), types.FixedBinaryOf(1),
	}
	for _, dataType := range allTypes {
		t.Run(string(dataType), func(t *testing.T) {
			want := todayArrowType(dataType.ToIceberg())
			assert.Truef(t, arrow.TypeEqual(want, destination.ArrowType(dataType)), "today %s, v2 %s", want, destination.ArrowType(dataType))
		})
	}
}

func TestOlakeTypeRoundTrip(t *testing.T) {
	for _, dataType := range []types.DataType{
		types.Bool, types.Int32, types.Int64, types.Float32, types.Float64, types.String, types.Binary,
		types.TimestampMicro, types.Date, types.DateTime, types.DecimalOf(10, 2), types.FixedBinaryOf(16),
	} {
		assert.Equal(t, dataType, destination.OlakeType(destination.ArrowType(dataType)), "%s", dataType)
	}
	for _, dataType := range []types.DataType{types.Timestamp, types.TimestampMilli, types.TimestampNano} {
		assert.Equal(t, types.TimestampMicro, destination.OlakeType(destination.ArrowType(dataType)), "%s reads back as µs", dataType)
	}
	for _, dataType := range []types.DataType{types.Object, types.Array, types.Null, types.Unknown} {
		assert.Equal(t, types.String, destination.OlakeType(destination.ArrowType(dataType)), "%s travels as string", dataType)
	}
	assert.Equal(t, types.Unknown, destination.OlakeType(arrow.BinaryTypes.LargeString))
	assert.Equal(t, types.Date, destination.OlakeType(arrow.FixedWidthTypes.Date32))
	assert.Equal(t, types.DateTime, destination.OlakeType(&arrow.TimestampType{Unit: arrow.Nanosecond}),
		"a timestamp without zone is a date-time")
}
