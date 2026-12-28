package parquet

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/parquet/compress"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
)

// allTypesSchema is a discovered schema with a column of every type the pipeline builds, as the
// pipeline hands it over: _olake_id not nullable, every other column nullable.
func allTypesSchema() *arrow.Schema {
	return arrow.NewSchema([]arrow.Field{
		{Name: constants.CdcTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: constants.OlakeTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OpType, Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "region", Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "b", Type: arrow.FixedWidthTypes.Boolean, Nullable: true},
		{Name: "i32", Type: arrow.PrimitiveTypes.Int32, Nullable: true},
		{Name: "i64", Type: arrow.PrimitiveTypes.Int64, Nullable: true},
		{Name: "f32", Type: arrow.PrimitiveTypes.Float32, Nullable: true},
		{Name: "f64", Type: arrow.PrimitiveTypes.Float64, Nullable: true},
		{Name: "s", Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "bin", Type: arrow.BinaryTypes.Binary, Nullable: true},
		{Name: "fixed", Type: &arrow.FixedSizeBinaryType{ByteWidth: 16}, Nullable: true},
		{Name: "ts", Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: "dec9", Type: &arrow.Decimal128Type{Precision: 9, Scale: 2}, Nullable: true},
		{Name: "dec18", Type: &arrow.Decimal128Type{Precision: 18, Scale: 4}, Nullable: true},
		{Name: "dec20", Type: &arrow.Decimal128Type{Precision: 20, Scale: 2}, Nullable: true},
		{Name: "dec38", Type: &arrow.Decimal128Type{Precision: 38, Scale: 10}, Nullable: true},
	}, nil)
}

// allTypesRows are count rows of allTypesSchema: three regions and a null one, two years of ts, a
// null in every nullable column on every fifth row and each type's edges.
func allTypesRows(count int) []row {
	regions := []any{"us", "eu", "ap", nil}
	rows := make([]row, 0, count)
	for index := range count {
		generatedRow := row{
			constants.OlakeID:        fmt.Sprintf("id-%05d", index),
			constants.OlakeTimestamp: testTime.Add(time.Duration(index) * time.Second),
			constants.OpType:         []string{"r", "c", "u", "d"}[index%4],
			"region":                 regions[index%len(regions)],
		}
		if index%5 != 0 {
			fixed := make([]byte, 16)
			for byteIndex := range fixed {
				fixed[byteIndex] = byte(index + byteIndex)
			}
			generatedRow["b"] = index%2 == 0
			generatedRow["i32"] = int32(index*31 - 1000)
			generatedRow["i64"] = int64(index) * -1_000_003
			generatedRow["f32"] = float32(index) / 3
			generatedRow["f64"] = float64(index) * 1.25
			generatedRow["s"] = fmt.Sprintf("value %d — ünïcödé", index)
			generatedRow["bin"] = []byte{byte(index), 0, 0xff}
			generatedRow["fixed"] = fixed
			generatedRow["ts"] = time.Date(2023+index%2, time.Month(1+index%12), 1+index%28, index%24, 0, 0, index*1000, time.UTC)
			generatedRow["dec9"] = fmt.Sprintf("%d.%02d", index*101-5000, index%100)
			generatedRow["dec18"] = fmt.Sprintf("%d.%04d", index*1_000_007, index%10000)
			generatedRow["dec20"] = fmt.Sprintf("-123456789012345678.%02d", index%100)
			generatedRow["dec38"] = fmt.Sprintf("-1234567890123456789012345678.%010d", index)
			generatedRow[constants.CdcTimestamp] = testTime.Add(-time.Duration(index) * time.Microsecond)
		}
		switch index {
		case 1:
			generatedRow["i32"], generatedRow["i64"] = int32(-2147483648), int64(-9223372036854775808)
			generatedRow["dec9"], generatedRow["dec38"] = "-9999999.99", "-9999999999999999999999999999.9999999999"
		case 2:
			generatedRow["i32"], generatedRow["i64"] = int32(2147483647), int64(9223372036854775807)
			generatedRow["dec9"], generatedRow["dec38"] = "9999999.99", "9999999999999999999999999999.9999999999"
			generatedRow["bin"], generatedRow["s"] = []byte{}, ""
		}
		rows = append(rows, generatedRow)
	}
	return rows
}

// wantRow is a written row as it reads back: decimals in their scale, missing columns null.
func wantRow(schema *arrow.Schema, writtenRow row) row {
	result := row{}
	for _, field := range schema.Fields() {
		value := writtenRow[field.Name]
		if value == nil {
			result[field.Name] = nil
			continue
		}
		switch fieldType := field.Type.(type) {
		case *arrow.Decimal128Type:
			result[field.Name] = canonicalDecimal(value.(string), fieldType.Scale)
		case *arrow.TimestampType:
			result[field.Name] = value.(time.Time).Truncate(time.Microsecond).UTC()
		default:
			result[field.Name] = value
		}
	}
	return result
}

// canonicalDecimal pads a decimal's text to its scale, as typeutils.DecimalText prints it.
func canonicalDecimal(text string, scale int32) string {
	whole, frac, _ := strings.Cut(text, ".")
	for len(frac) < int(scale) {
		frac += "0"
	}
	if scale == 0 {
		return whole
	}
	return whole + "." + frac
}

func TestLocalWriteAllTypes(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	settings := testSettings()
	settings.Columns = columnsOf(allTypesSchema().Fields())
	settings.PartitionRegex = "/{region, none, }/{ts,,YYYY}"
	settings.Partitions = pipelinePartitionFields(settings.PartitionRegex, identity)
	table := openTable(t, newLocalDestination(dir), settings)

	// Every column is nullable: earlier versions wrote every column optional.
	for _, field := range table.Schema().Fields() {
		require.True(t, field.Nullable, "column %s", field.Name)
	}

	writer, state := newWriter(t, table, "local", true)
	require.Nil(t, state, "local mode keeps no state")
	rows := allTypesRows(200)
	write(t, writer, rows[:120]...)
	write(t, writer, rows[120:]...)
	require.Empty(t, writer.tempDir, "local mode writes in place")
	require.NoError(t, writer.Commit(ctx, nil))

	tableDir := filepath.Join(dir, testBasePath)
	files, got := readAll(t, tableDir)

	// Partition folders, as the template says: <region or none>/<year or the default>.
	dirs := map[string]bool{}
	for _, file := range files {
		relativePath, err := filepath.Rel(tableDir, filepath.Dir(file.Path))
		require.NoError(t, err)
		dirs[filepath.ToSlash(relativePath)] = true
		require.Positive(t, file.RowsNum)
		require.True(t, strings.HasSuffix(file.Path, ".parquet"))
	}
	want := map[string]bool{}
	for _, sourceRow := range rows {
		region, year := "none", "default_ts"
		if sourceRow["region"] != nil {
			region = sourceRow["region"].(string)
		}
		if sourceRow["ts"] != nil {
			year = fmt.Sprint(sourceRow["ts"].(time.Time).Year())
		}
		want[region+"/"+year] = true
	}
	require.Equal(t, want, dirs)

	// Values: every row once, as written.
	require.Len(t, got, len(rows))
	for index, sourceRow := range rows {
		require.Equal(t, wantRow(table.Schema(), sourceRow), got[index], "row %d", index)
	}

	// The file layout earlier versions wrote with parquet-go.
	wantColumns := map[string]parquetColumn{
		constants.CdcTimestamp:   {Physical: "INT64", Logical: "Timestamp(utc=true, unit=micros)", Repetition: "optional"},
		constants.OlakeID:        {Physical: "BYTE_ARRAY", Logical: "String", Repetition: "optional"},
		constants.OlakeTimestamp: {Physical: "INT64", Logical: "Timestamp(utc=true, unit=micros)", Repetition: "optional"},
		constants.OpType:         {Physical: "BYTE_ARRAY", Logical: "String", Repetition: "optional"},
		"region":                 {Physical: "BYTE_ARRAY", Logical: "String", Repetition: "optional"},
		"b":                      {Physical: "BOOLEAN", Logical: "None", Repetition: "optional"},
		"i32":                    {Physical: "INT32", Logical: "Int(bitWidth=32, isSigned=true)", Repetition: "optional"},
		"i64":                    {Physical: "INT64", Logical: "Int(bitWidth=64, isSigned=true)", Repetition: "optional"},
		"f32":                    {Physical: "FLOAT", Logical: "None", Repetition: "optional"},
		"f64":                    {Physical: "DOUBLE", Logical: "None", Repetition: "optional"},
		"s":                      {Physical: "BYTE_ARRAY", Logical: "String", Repetition: "optional"},
		"bin":                    {Physical: "BYTE_ARRAY", Logical: "None", Repetition: "optional"},
		"fixed":                  {Physical: "FIXED_LEN_BYTE_ARRAY", Logical: "None", Repetition: "optional", Length: 16},
		"ts":                     {Physical: "INT64", Logical: "Timestamp(utc=true, unit=micros)", Repetition: "optional"},
		"dec9":                   {Physical: "INT32", Logical: "Decimal(precision=9, scale=2)", Repetition: "optional"},
		"dec18":                  {Physical: "INT64", Logical: "Decimal(precision=18, scale=4)", Repetition: "optional"},
		"dec20":                  {Physical: "FIXED_LEN_BYTE_ARRAY", Logical: "Decimal(precision=20, scale=2)", Repetition: "optional", Length: 9},
		"dec38":                  {Physical: "FIXED_LEN_BYTE_ARRAY", Logical: "Decimal(precision=38, scale=10)", Repetition: "optional", Length: 16},
	}
	for _, file := range files {
		require.Equal(t, "table", file.Root)
		require.Equal(t, wantColumns, file.Columns)
		require.True(t, sort.StringsAreSorted(file.Order), "columns sorted by name, as parquet-go: %v", file.Order)
		for _, codec := range file.Codecs {
			require.Equal(t, compress.Codecs.Snappy, codec)
		}
	}
	require.NoFileExists(t, filepath.Join(tableDir, parquet2PCMetadataFile))
	require.NoDirExists(t, filepath.Join(tableDir, parquet2PCDir))
}

// TestDefaultColumnsAdded: every file has the four OLake columns, so a stream without them (Kafka
// has no _cdc_timestamp) still gets them.
func TestDefaultColumnsAdded(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	settings := testSettings()
	settings.Columns = columnsOf([]arrow.Field{
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: constants.OlakeTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OpType, Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "id", Type: arrow.PrimitiveTypes.Int64, Nullable: true},
	})
	table := openTable(t, newLocalDestination(dir), settings)
	cdcField, ok := table.Schema().FieldsByName(constants.CdcTimestamp)
	require.True(t, ok)
	require.True(t, cdcField[0].Nullable)

	writer, _ := newWriter(t, table, "kafka", false)
	write(t, writer, row{constants.OlakeID: "a", constants.OlakeTimestamp: testTime, constants.OpType: "c", "id": int64(1)})
	require.NoError(t, writer.Commit(ctx, nil))
	files, rows := readAll(t, dir)
	require.Len(t, files, 1)
	require.Equal(t, parquetColumn{Physical: "INT64", Logical: "Timestamp(utc=true, unit=micros)", Repetition: "optional"},
		files[0].Columns[constants.CdcTimestamp])
	require.Nil(t, rows[0][constants.CdcTimestamp])

	// A schema with none of them gets all four: three required, _cdc_timestamp optional.
	bare := tableSchema(arrow.NewSchema([]arrow.Field{{Name: "x", Type: arrow.PrimitiveTypes.Int64}}, nil), false)
	for name, nullable := range map[string]bool{
		"x": true, constants.OlakeID: false, constants.OlakeTimestamp: false, constants.OpType: false, constants.CdcTimestamp: true,
	} {
		fields, ok := bare.FieldsByName(name)
		require.True(t, ok, name)
		require.Equal(t, nullable, fields[0].Nullable, name)
	}
	require.Equal(t, 5, bare.NumFields())
}

func TestLocalFileRolling(t *testing.T) {
	ctx := context.Background()
	for _, testCase := range []struct {
		name    string
		maxMB   float64
		batches int
		minimum int // files at least
	}{
		{name: "rolls into several files", maxMB: 0.0625, batches: 6, minimum: 3},
		{name: "default size keeps one file per partition", batches: 3, minimum: 2},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			dir := t.TempDir()
			config := map[string]any{"local_path": dir}
			if testCase.maxMB > 0 {
				config["max_file_size_mb"] = testCase.maxMB
			}
			engine, err := newDestination(config)
			require.NoError(t, err)
			settings := testSettings()
			settings.PartitionRegex = "/{name,,}"
			settings.Partitions = pipelinePartitionFields(settings.PartitionRegex, identity)
			table := openTable(t, engine.(*parquetDestination), settings)
			writer, _ := newWriter(t, table, "rolling", true)
			total := 0
			for batch := range testCase.batches {
				rows := testRows(batch*2000, 2000)
				for index := range rows {
					rows[index]["name"] = []string{"even", "odd"}[index%2]
					rows[index]["id"] = int64(batch*2000 + index)
				}
				write(t, writer, rows...)
				total += len(rows)
			}
			require.NoError(t, writer.Commit(ctx, nil))

			files, got := readAll(t, filepath.Join(dir, testBasePath))
			require.Len(t, got, total)
			perPartition := map[string]int{}
			for _, file := range files {
				perPartition[filepath.Base(filepath.Dir(file.Path))]++
				require.Positive(t, file.RowsNum, "no empty file")
			}
			require.Len(t, perPartition, 2)
			require.GreaterOrEqual(t, len(files), testCase.minimum)
			if testCase.maxMB == 0 {
				require.Equal(t, map[string]int{"even": 1, "odd": 1}, perPartition)
			} else {
				for partition, fileCount := range perPartition {
					require.Greater(t, fileCount, 1, "partition %s rolls", partition)
				}
				for _, file := range files {
					info, err := os.Stat(file.Path)
					require.NoError(t, err)
					// A file rolls after the write that reaches the size: at most one batch over it.
					require.Less(t, info.Size(), int64(2*testCase.maxMB*1024*1024)+64*1024, file.Path)
				}
			}
		})
	}
}

// rawSettings is a normalization-off table as the pipeline describes it: the OLake columns, the
// partition columns under their destination names, and data.
func rawSettings(template string) types.TableSettings {
	settings := testSettings()
	settings.Raw = true
	settings.PartitionRegex = template
	settings.Partitions = pipelinePartitionFields(template, func(name string) string { return strings.ToLower(strings.ReplaceAll(name, " ", "_")) })
	settings.Columns = columnsOf([]arrow.Field{
		{Name: cdcLSN, Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: constants.CdcTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: constants.OlakeTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OpType, Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "region_name", Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: constants.StringifiedData, Type: arrow.BinaryTypes.String, Nullable: true},
	})
	for index := range settings.Columns {
		if settings.Columns[index].Name == "region_name" {
			settings.Columns[index].Source = "Region Name" // the partition block names the source column
		}
	}
	return settings
}

func TestLocalRawMode(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	table := openTable(t, newLocalDestination(dir), rawSettings("/{Region Name,,}/{_op_type,,}"))
	require.Equal(t, destination.StartingSchema(&table.settings).NumFields(), table.Schema().NumFields(), "raw layout: nothing added")

	writer, _ := newWriter(t, table, "raw", false)
	write(t, writer,
		row{constants.OlakeID: "1", constants.OlakeTimestamp: testTime, constants.OpType: "c", cdcLSN: "0/1",
			"region_name": "us", constants.StringifiedData: `{"Region Name":"us","id":1}`},
		row{constants.OlakeID: "2", constants.OlakeTimestamp: testTime, constants.OpType: "u",
			constants.StringifiedData: `{"id":2,"nested":{"a":[1,2]}}`},
	)
	// Raw records carry the table's schema pointer: convert builds every one with it.
	third := row{constants.OlakeID: "3", constants.OpType: "c", "region_name": "us", constants.StringifiedData: `{}`}
	again := arrow.NewSchema(table.Schema().Fields(), nil)
	require.Error(t, writer.Write(ctx, newRecord(t, again, third)), "a raw record of another schema")
	require.NoError(t, writer.Write(ctx, newRecord(t, table.Schema(), third)))
	require.NoError(t, writer.Commit(ctx, nil))

	// Raw mode never evolves.
	_, err := writer.table.evolveSchema([]arrow.Field{{Name: "x", Type: arrow.PrimitiveTypes.Int64}})
	require.ErrorContains(t, err, "normalization off")

	tableDir := filepath.Join(dir, testBasePath)
	files, rows := readAll(t, tableDir)
	var dirs []string
	for _, file := range files {
		relativePath, _ := filepath.Rel(tableDir, filepath.Dir(file.Path))
		dirs = append(dirs, filepath.ToSlash(relativePath))
		require.Equal(t, map[string]parquetColumn{
			cdcLSN:                    {Physical: "BYTE_ARRAY", Logical: "String", Repetition: "optional"},
			constants.CdcTimestamp:    {Physical: "INT64", Logical: "Timestamp(utc=true, unit=micros)", Repetition: "optional"},
			constants.OlakeID:         {Physical: "BYTE_ARRAY", Logical: "String", Repetition: "optional"},
			constants.OlakeTimestamp:  {Physical: "INT64", Logical: "Timestamp(utc=true, unit=micros)", Repetition: "optional"},
			constants.OpType:          {Physical: "BYTE_ARRAY", Logical: "String", Repetition: "optional"},
			constants.StringifiedData: {Physical: "BYTE_ARRAY", Logical: "JSON", Repetition: "required"},
		}, file.Columns, "data and the OLake columns: the partition column is left out")
	}
	sort.Strings(dirs)
	require.Equal(t, []string{"default_Region Name/u", "us/c"}, dirs)
	require.Len(t, rows, 3)
	require.Equal(t, `{"id":2,"nested":{"a":[1,2]}}`, rows[1][constants.StringifiedData])
	require.Equal(t, "0/1", rows[0][cdcLSN])
	require.Nil(t, rows[2][constants.OlakeTimestamp])
}

func TestSchemaEvolution(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	settings := testSettings()
	settings.Columns = columnsOf([]arrow.Field{
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: "n", Type: arrow.PrimitiveTypes.Int32, Nullable: true},
		{Name: "price", Type: &arrow.Decimal128Type{Precision: 10, Scale: 2}, Nullable: true},
		{Name: "f", Type: arrow.PrimitiveTypes.Float32, Nullable: true},
	})
	table := openTable(t, newLocalDestination(dir), settings)
	start := table.Schema()

	writer, _ := newWriter(t, table, "evolve", true)
	write(t, writer, row{constants.OlakeID: "1", constants.OlakeTimestamp: testTime, constants.OpType: "r",
		"n": int32(1), "price": "1.50", "f": float32(0.5)})

	// A new column and wider ones.
	proposed := arrow.NewSchema([]arrow.Field{
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: "n", Type: arrow.PrimitiveTypes.Int64, Nullable: true},
		{Name: "price", Type: &arrow.Decimal128Type{Precision: 10, Scale: 4}, Nullable: true},
		{Name: "f", Type: arrow.PrimitiveTypes.Float64, Nullable: true},
		{Name: "extra", Type: arrow.BinaryTypes.String, Nullable: false},
	}, nil)
	next, err := writer.EvolveSchema(ctx, proposed.Fields())
	require.NoError(t, err)
	require.Same(t, next, table.Schema(), "the evolved schema is published")
	require.NotSame(t, start, next)
	require.Equal(t, start.NumFields()+1, next.NumFields(), "the table's columns all stay, the new one last")
	nFields, _ := next.FieldsByName("n")
	require.Equal(t, arrow.PrimitiveTypes.Int64, nFields[0].Type)
	priceField, _ := next.FieldsByName("price")
	require.Equal(t, &arrow.Decimal128Type{Precision: 12, Scale: 4}, priceField[0].Type, "decimals meet at the one holding both")
	fFields, _ := next.FieldsByName("f")
	require.Equal(t, arrow.PrimitiveTypes.Float64, fFields[0].Type)
	extra, _ := next.FieldsByName("extra")
	require.True(t, extra[0].Nullable, "a new column is nullable")

	// The same proposal again: nothing changes, the same pointer.
	same, err := writer.EvolveSchema(ctx, proposed.Fields())
	require.NoError(t, err)
	require.Same(t, next, same)
	// A narrower proposal (an older batch's types) keeps the wider column.
	narrow, err := writer.EvolveSchema(ctx, start.Fields())
	require.NoError(t, err)
	require.Same(t, next, narrow)

	write(t, writer, row{constants.OlakeID: "2", constants.OlakeTimestamp: testTime, constants.OpType: "r",
		"n": int64(1) << 40, "price": "123.4567", "f": 1e300, "extra": "x"})
	require.NoError(t, writer.Commit(ctx, nil))

	files, rows := readAll(t, filepath.Join(dir, testBasePath))
	require.Len(t, files, 2, "a new schema rolls the file")
	require.Len(t, rows, 2)
	require.Equal(t, int32(1), rows[0]["n"])
	require.Equal(t, "1.50", rows[0]["price"])
	require.Equal(t, int64(1)<<40, rows[1]["n"])
	require.Equal(t, "123.4567", rows[1]["price"])
	require.Equal(t, 1e300, rows[1]["f"])
	require.Equal(t, "x", rows[1]["extra"])
	_, hasExtra := rows[0]["extra"]
	require.False(t, hasExtra, "the first file was written before the column existed")

	// A second Writer proposing from the old schema keeps what the first added.
	secondWriter, _ := newWriter(t, table, "evolve-2", true)
	other := arrow.NewSchema(append(start.Fields(), arrow.Field{Name: "other", Type: arrow.FixedWidthTypes.Boolean}), nil)
	merged, err := secondWriter.EvolveSchema(ctx, other.Fields())
	require.NoError(t, err)
	for _, name := range []string{"extra", "other"} {
		_, ok := merged.FieldsByName(name)
		require.True(t, ok, name)
	}
	nFields, _ = merged.FieldsByName("n")
	require.Equal(t, arrow.PrimitiveTypes.Int64, nFields[0].Type)
	require.NoError(t, secondWriter.Abort(ctx))
}

func TestSchemaConflicts(t *testing.T) {
	ctx := context.Background()
	settings := testSettings()
	settings.Columns = columnsOf([]arrow.Field{
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: "code", Type: &arrow.FixedSizeBinaryType{ByteWidth: 8}, Nullable: true},
		{Name: "s", Type: arrow.BinaryTypes.String, Nullable: true},
	})
	table := openTable(t, newLocalDestination(t.TempDir()), settings)
	writer, _ := newWriter(t, table, "conflict", true)
	before := table.Schema()

	for _, testCase := range []struct {
		name  string
		field arrow.Field
	}{
		{"a new nested column", arrow.Field{Name: "list", Type: arrow.ListOf(arrow.PrimitiveTypes.Int64)}},
		{"a new nanosecond timestamp", arrow.Field{Name: "ns", Type: arrow.FixedWidthTypes.Timestamp_ns}},
		{"two fixed binary widths", arrow.Field{Name: "code", Type: &arrow.FixedSizeBinaryType{ByteWidth: 16}}},
		{"an unknown type for an existing column", arrow.Field{Name: "s", Type: arrow.ListOf(arrow.BinaryTypes.String)}},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			_, err := writer.EvolveSchema(ctx, []arrow.Field{testCase.field})
			require.Error(t, err)
			require.Same(t, before, table.Schema(), "nothing published")
		})
	}

	// A string column takes a number: the common ancestor is string, nothing changes.
	got, err := writer.EvolveSchema(ctx, []arrow.Field{{Name: "s", Type: arrow.PrimitiveTypes.Int64}})
	require.NoError(t, err)
	require.Same(t, before, got)

	got, err = writer.EvolveSchema(ctx, nil)
	require.NoError(t, err)
	require.Same(t, before, got, "no columns: nothing changes")
	require.NoError(t, writer.Abort(ctx))
}

func TestWriterLifecycle(t *testing.T) {
	ctx := context.Background()
	table := openTable(t, newLocalDestination(t.TempDir()), testSettings())

	t.Run("after commit", func(t *testing.T) {
		writer, _ := newWriter(t, table, "a", true)
		write(t, writer, testRows(0, 1)...)
		require.NoError(t, writer.Commit(ctx, nil))
		require.ErrorIs(t, writer.Write(ctx, newRecord(t, table.Schema(), testRows(1, 1)...)), errWriterDone)
		require.ErrorIs(t, writer.Commit(ctx, nil), errWriterDone)
		_, err := writer.EvolveSchema(ctx, table.Schema().Fields())
		require.ErrorIs(t, err, errWriterDone)
		require.NoError(t, writer.Abort(ctx), "Abort after a commit is a no-op")
		require.Len(t, parquetFiles(t, filepath.Join(table.destination.config.Path, testBasePath)), 1, "and keeps the files")
	})

	t.Run("after abort", func(t *testing.T) {
		writer, _ := newWriter(t, table, "b", true)
		require.NoError(t, writer.Abort(ctx))
		require.NoError(t, writer.Abort(ctx), "idempotent")
		require.ErrorIs(t, writer.Write(ctx, newRecord(t, table.Schema(), testRows(1, 1)...)), errWriterDone)
		require.ErrorIs(t, writer.Commit(ctx, nil), errWriterDone)
	})

	t.Run("after a failed commit Abort cleans up", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		s3Table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		writer, _ := newWriter(t, s3Table, "c", false)
		write(t, writer, testRows(0, 1)...)
		require.Error(t, writer.Commit(ctx, nil)) // a CDC unit with rows needs a state
		require.NoError(t, writer.Abort(ctx))
		requireNoTempDirs(t, s3Table.destination.tempRoot)
	})

	t.Run("an empty unit commits nothing", func(t *testing.T) {
		dir := t.TempDir()
		localTable := openTable(t, newLocalDestination(dir), testSettings())
		writer, _ := newWriter(t, localTable, "d", false)
		require.NoError(t, writer.Write(ctx, newRecord(t, localTable.Schema())))
		require.NoError(t, writer.Commit(ctx, nil))
		require.Empty(t, parquetFiles(t, dir))
	})
}

func TestAbort(t *testing.T) {
	ctx := context.Background()

	t.Run("local mode removes the unit's files", func(t *testing.T) {
		dir := t.TempDir()
		engine := newLocalDestination(dir)
		engine.maxFileBytes = 1 // closed files and open ones
		settings := testSettings()
		settings.PartitionRegex = "/{name,,}"
		settings.Partitions = pipelinePartitionFields(settings.PartitionRegex, identity)
		table := openTable(t, engine, settings)

		kept, _ := newWriter(t, table, "kept", true)
		write(t, kept, row{constants.OlakeID: "k", "name": "a"})
		require.NoError(t, kept.Commit(ctx, nil))

		writer, _ := newWriter(t, table, "aborted", true)
		for index := range 3 {
			write(t, writer, row{constants.OlakeID: fmt.Sprint(index), "name": []string{"a", "b"}[index%2]})
		}
		engine.maxFileBytes = 1 << 30
		write(t, writer, row{constants.OlakeID: "open", "name": "c"}) // an open file too
		require.Len(t, parquetFiles(t, dir), 5)
		require.NoError(t, writer.Abort(ctx))

		files, rows := readAll(t, dir)
		require.Len(t, files, 1, "only the committed unit's file is left")
		require.Equal(t, "k", rows[0][constants.OlakeID])
	})

	t.Run("object store removes the temp folder and leaves the store", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		engine := newS3Destination(t, memoryBucket, "")
		table := openTable(t, engine, testSettings())
		writer, _ := newWriter(t, table, "aborted", false)
		write(t, writer, testRows(0, 10)...)
		require.DirExists(t, writer.tempDir)
		require.NoError(t, writer.Abort(ctx))
		requireNoTempDirs(t, engine.tempRoot)
		require.Empty(t, memoryBucket.keys(""))
	})

	t.Run("after a cancel", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		engine := newS3Destination(t, memoryBucket, "")
		table := openTable(t, engine, testSettings())
		writer, _ := newWriter(t, table, "aborted", false)
		write(t, writer, testRows(0, 10)...)
		canceled, cancel := context.WithCancel(ctx)
		cancel()
		require.NoError(t, writer.Abort(canceled))
		requireNoTempDirs(t, engine.tempRoot)
	})

	t.Run("after a failed commit keeps staging for recovery", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		engine := newS3Destination(t, memoryBucket, "")
		table := openTable(t, engine, testSettings())
		writer, _ := newWriter(t, table, "backfill", true)
		write(t, writer, testRows(0, 10)...)
		memoryBucket.failNext(memoryS3Put, table.backfillFinishObjectKey("backfill"))
		require.Error(t, writer.Commit(ctx, nil))
		staged := memoryBucket.keys(table.stagingRootPrefix())
		require.NotEmpty(t, staged, "uploaded files stay")
		require.NoError(t, writer.Abort(ctx))
		require.Equal(t, staged, memoryBucket.keys(table.stagingRootPrefix()), "Abort is local only")
		requireNoTempDirs(t, engine.tempRoot)

		_, state := newWriter(t, table, "next", true)
		require.Nil(t, state)
		require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()), "the next unit discards the unfinished backfill")
	})
}

// TestCDCRetryAfterFailedCommit: a CDC unit's retry reads the committed state in NewWriter, so it
// resumes where the store says. Rows are committed once.
func TestCDCRetryAfterFailedCommit(t *testing.T) {
	ctx := context.Background()
	for _, testCase := range []struct {
		name      string
		fail      func(table *parquetTable, memoryBucket *memoryS3)
		committed bool
	}{
		{name: "upload failed", fail: func(_ *parquetTable, memoryBucket *memoryS3) {
			memoryBucket.failNextMatch(memoryS3Put, func(candidate string) bool { return strings.HasSuffix(candidate, ".parquet") })
		}},
		{name: "promotion failed", committed: true, fail: func(_ *parquetTable, memoryBucket *memoryS3) {
			memoryBucket.failNextMatch(memoryS3Copy, func(string) bool { return true })
		}},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			memoryBucket := newMemoryS3()
			table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
			first := &types.MetadataState{State: `{"lsn":"1/1"}`}
			writer, _ := newWriter(t, table, "cdc-1", false)
			write(t, writer, testRows(0, 5)...)
			require.NoError(t, writer.Commit(ctx, first))

			attempt, previous := newWriter(t, table, "cdc-2", false)
			require.Equal(t, first, previous)
			write(t, attempt, testRows(5, 5)...)
			testCase.fail(table, memoryBucket)
			next := &types.MetadataState{State: `{"lsn":"1/2"}`}
			require.Error(t, attempt.Commit(ctx, next))
			require.NoError(t, attempt.Abort(ctx))

			retry, previous := newWriter(t, table, "cdc-3", false) // a CDC retry gets a new ID
			if testCase.committed {
				require.Equal(t, next, previous, "the failed attempt is finished: the driver resumes after it")
				require.NoError(t, retry.Commit(ctx, previous))
			} else {
				require.Equal(t, first, previous, "the failed attempt is discarded: the driver reads again")
				write(t, retry, testRows(5, 5)...)
				require.NoError(t, retry.Commit(ctx, next))
			}
			rows := finalRows(t, table, memoryBucket)
			require.Len(t, rows, 10)
			for index := 1; index < len(rows); index++ {
				require.NotEqual(t, rows[index-1][constants.OlakeID], rows[index][constants.OlakeID], "each row once")
			}
			state, err := table.readMetadata(ctx)
			require.NoError(t, err)
			require.Equal(t, next, state)
		})
	}
}

func TestWriteFailures(t *testing.T) {
	ctx := context.Background()

	t.Run("a partition folder that can't be made", func(t *testing.T) {
		dir := t.TempDir()
		settings := testSettings()
		table := openTable(t, newLocalDestination(dir), settings)
		require.NoError(t, os.MkdirAll(filepath.Join(dir, "namespace"), 0o750))
		require.NoError(t, os.WriteFile(filepath.Join(dir, testBasePath), []byte("a file"), 0o600))
		writer, _ := newWriter(t, table, "fail", true)
		err := writer.Write(ctx, newRecord(t, table.Schema(), testRows(0, 1)...))
		require.Error(t, err)
		require.True(t, destination.IsWriteFailure(err), "%v", err)
		require.NoError(t, writer.Abort(ctx))
	})

	t.Run("a record the file can't hold", func(t *testing.T) {
		dir := t.TempDir()
		table := openTable(t, newLocalDestination(dir), testSettings())
		writer, _ := newWriter(t, table, "fail", true)
		unsupported := arrow.NewSchema([]arrow.Field{{Name: "l", Type: arrow.ListOf(arrow.PrimitiveTypes.Int64), Nullable: true}}, nil)
		record := newRecordWithNulls(t, unsupported, 1)
		require.Error(t, writer.Write(ctx, record))
		require.NoError(t, writer.Abort(ctx))
		require.Empty(t, parquetFiles(t, dir))
	})
}

// newRecordWithNulls is a record of count null rows.
func newRecordWithNulls(t *testing.T, schema *arrow.Schema, count int) arrow.RecordBatch {
	t.Helper()
	rows := make([]row, count)
	for index := range rows {
		rows[index] = row{}
	}
	return newRecord(t, schema, rows...)
}

// TestConcurrentWriters runs many backfill Writers of one table at once, each writing, evolving
// and committing, in local mode and on an object store.
func TestConcurrentWriters(t *testing.T) {
	ctx := context.Background()
	const writers, perWriter = 8, 300
	for _, mode := range []string{"local", "s3"} {
		t.Run(mode, func(t *testing.T) {
			var engine *parquetDestination
			var memoryBucket *memoryS3
			dir := t.TempDir()
			if mode == "local" {
				engine = newLocalDestination(dir)
			} else {
				memoryBucket = newMemoryS3()
				engine = newS3Destination(t, memoryBucket, "root")
			}
			engine.maxFileBytes = 16 * 1024
			settings := testSettings()
			settings.PartitionRegex = "/{name,,}"
			settings.Partitions = pipelinePartitionFields(settings.PartitionRegex, identity)
			table := openTable(t, engine, settings)

			var wg sync.WaitGroup
			errs := make(chan error, writers)
			for writerIndex := range writers {
				wg.Go(func() {
					if err := concurrentUnit(ctx, table, writerIndex, perWriter); err != nil {
						errs <- fmt.Errorf("writer %d: %w", writerIndex, err)
					}
				})
			}
			wg.Wait()
			close(errs)
			for err := range errs {
				require.NoError(t, err)
			}

			for writerIndex := range writers {
				_, ok := table.Schema().FieldsByName(fmt.Sprintf("extra_%d", writerIndex))
				require.True(t, ok)
			}
			var rows []row
			if mode == "local" {
				_, rows = readAll(t, dir)
			} else {
				rows = finalRows(t, table, memoryBucket)
				state, err := table.readMetadata(ctx)
				require.NoError(t, err)
				require.Len(t, state.FullRefreshCommittedIDs, writers)
				require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
				requireNoTempDirs(t, engine.tempRoot)
			}
			require.Len(t, rows, writers*perWriter)
			for index := 1; index < len(rows); index++ {
				require.NotEqual(t, rows[index-1][constants.OlakeID], rows[index][constants.OlakeID])
			}
		})
	}
}

// concurrentUnit is one Writer's unit: write half, evolve a column of its own, write the rest
// with the evolved schema, commit.
func concurrentUnit(ctx context.Context, table *parquetTable, writerIndex, rows int) error {
	writer, _, err := table.NewWriter(ctx, destination.WriterOptions{ThreadID: fmt.Sprintf("backfill-%d", writerIndex), Backfill: true})
	if err != nil {
		return err
	}
	fail := func(err error) error {
		return errors.Join(err, writer.Abort(ctx))
	}
	batch := func(schema *arrow.Schema, from, count int) error {
		batchRows := testRows(writerIndex*rows+from, count)
		for index := range batchRows {
			batchRows[index]["name"] = []string{"a", "b", "c"}[index%3]
			batchRows[index][fmt.Sprintf("extra_%d", writerIndex)] = "x"
		}
		record, err := buildRecord(schema, batchRows)
		if err != nil {
			return err
		}
		return writer.Write(ctx, record)
	}
	if err := batch(table.Schema(), 0, rows/2); err != nil {
		return fail(err)
	}
	proposed := arrow.NewSchema(append(table.Schema().Fields(),
		arrow.Field{Name: fmt.Sprintf("extra_%d", writerIndex), Type: arrow.BinaryTypes.String, Nullable: true}), nil)
	evolved, err := writer.EvolveSchema(ctx, proposed.Fields())
	if err != nil {
		return fail(err)
	}
	if err := batch(evolved, rows/2, rows-rows/2); err != nil {
		return fail(err)
	}
	if err := writer.Commit(ctx, nil); err != nil {
		return fail(err)
	}
	return nil
}

func TestDropTablesLocal(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	engine := newLocalDestination(dir)
	dotted := types.TableRef{Namespace: "my.db", DestinationTable: "users"}
	for _, tableRef := range []types.TableRef{testSettings().Table, {Namespace: "namespace", DestinationTable: "table_backup"}, dotted} {
		settings := testSettings()
		settings.Table = tableRef
		table := openTable(t, engine, settings)
		writer, _ := newWriter(t, table, "x", true)
		write(t, writer, testRows(0, 1)...)
		require.NoError(t, writer.Commit(ctx, nil))
	}
	require.Len(t, parquetFiles(t, dir), 3)

	require.NoError(t, engine.DropTables(ctx, nil), "no tables: nothing to do")
	require.Len(t, parquetFiles(t, dir), 3)

	require.NoError(t, engine.DropTables(ctx, []types.TableRef{testSettings().Table, dotted,
		{Namespace: "never", DestinationTable: "written"}}))
	require.NoDirExists(t, filepath.Join(dir, testBasePath))
	require.NoDirExists(t, filepath.Join(dir, "my.db", "users"), "the folder its files were written to")
	require.Len(t, parquetFiles(t, filepath.Join(dir, "namespace", "table_backup")), 1, "a sibling stays")

	// A database override names the folder.
	override := types.TableRef{Database: "override", Namespace: "namespace", DestinationTable: "table_backup"}
	require.Equal(t, filepath.Join("override", "table_backup"), basePath(override))

	err := (&parquetDestination{config: &Config{}}).DropTables(ctx, []types.TableRef{testSettings().Table})
	require.ErrorContains(t, err, "invalid configuration found")
}

// cdcLSN is a driver's CDC column (Postgres): an OLake column of the raw layout by its _cdc_ name.
const cdcLSN = "_cdc_lsn"
