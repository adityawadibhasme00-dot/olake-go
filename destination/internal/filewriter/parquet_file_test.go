package filewriter

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/decimal128"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/apache/arrow-go/v18/parquet"
	"github.com/apache/arrow-go/v18/parquet/compress"
	"github.com/apache/arrow-go/v18/parquet/metadata"

	"github.com/datazip-inc/olake/destination"
)

func TestRoundTripIcebergLayout(t *testing.T) {
	schema := allTypes(true)
	records := []arrow.RecordBatch{allTypesRecord(t, schema, 0, 1000), allTypesRecord(t, schema, 1000, 3000)}
	defer records[0].Release()
	defer records[1].Release()

	data := writeFile(t, schema, IcebergFileProperties(), records...)
	assertSameValues(t, concatRecords(t, records...), readTable(t, data))

	// Field IDs travel with every column: Iceberg reads files by ID.
	parquetSchema := parquetReader(t, data).MetaData().Schema
	for fieldIndex, field := range schema.Fields() {
		parquetColumn := parquetSchema.Column(parquetSchema.ColumnIndexByName(field.Name))
		if got := parquetColumn.SchemaNode().FieldID(); int(got) != fieldIndex+1 {
			t.Errorf("column %s: field ID %d, want %d", field.Name, got, fieldIndex+1)
		}
	}
}

func TestRoundTripParquetLayout(t *testing.T) {
	// The Parquet destination's columns are all optional, as earlier versions wrote them.
	base := allTypes(false)
	fields := slices.Clone(base.Fields())
	for fieldIndex := range fields {
		fields[fieldIndex].Nullable = true
	}
	schema := arrow.NewSchema(fields, nil)
	record := allTypesRecord(t, schema, 0, 2500)
	defer record.Release()

	assertSameValues(t, record, readTable(t, writeFile(t, schema, ParquetFileProperties(), record)))
}

func TestRoundTripNaN(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "f32", Type: arrow.PrimitiveTypes.Float32, Nullable: true},
		{Name: "f64", Type: arrow.PrimitiveTypes.Float64, Nullable: true},
	}, nil)
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	builder.Field(0).(*array.Float32Builder).AppendValues([]float32{float32(math.NaN()), 0, float32(math.Copysign(0, -1)), 1}, nil)
	builder.Field(1).(*array.Float64Builder).AppendValues([]float64{math.NaN(), math.Inf(1), math.SmallestNonzeroFloat64, -1}, nil)
	record := builder.NewRecordBatch()
	defer record.Release()

	table := readTable(t, writeFile(t, schema, IcebergFileProperties(), record))
	for fieldIndex, field := range schema.Fields() {
		if got := column(t, table, field.Name); !array.ApproxEqual(record.Column(fieldIndex), got, array.WithNaNsEqual(true)) {
			t.Errorf("column %s: got %v, want %v", field.Name, got, record.Column(fieldIndex))
		}
	}
}

// A file's NaN counts cover every record and row group, skip null slots and keep a zero for a float
// column without NaN. Columns that aren't floats have none.
func TestNaNCounts(t *testing.T) {
	float32s, float64s := arrow.PrimitiveTypes.Float32, arrow.PrimitiveTypes.Float64
	schema := arrow.NewSchema([]arrow.Field{
		idField,
		withID(arrow.Field{Name: "f64", Type: float64s, Nullable: true}, 2),
		withID(arrow.Field{Name: "f32", Type: float32s, Nullable: true}, 3),
		withID(arrow.Field{Name: "nan_under_null", Type: float64s, Nullable: true}, 4),
	}, nil)
	outputs := newStore()
	writer := NewFileWriter(Spec{Kind: Data, NewOutput: outputs.newOutput})
	for start := 1; start <= 100; start += 50 { // two records, a row group each
		builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
		for rowNumber := start; rowNumber < start+50; rowNumber++ {
			value := float64(rowNumber)
			if rowNumber%5 == 0 {
				value = math.NaN()
			}
			builder.Field(0).(*array.StringBuilder).Append(strconv.Itoa(rowNumber))
			builder.Field(1).(*array.Float64Builder).Append(value)
			builder.Field(2).(*array.Float32Builder).Append(float32(value))
			builder.Field(3).(*array.Float64Builder).AppendValues([]float64{value}, []bool{rowNumber%5 != 0})
		}
		record := builder.NewRecordBatch()
		builder.Release()
		// A slice: the counts must follow its offset, not the record's whole buffer.
		for _, part := range []arrow.RecordBatch{record.NewSlice(0, 7), record.NewSlice(7, record.NumRows())} {
			if _, err := writer.WriteTo(context.Background(), Partition{}, part); err != nil {
				t.Fatal(err)
			}
			part.Release()
		}
		record.Release()
		if _, err := writer.flushLargestRowGroup(); err != nil {
			t.Fatal(err)
		}
	}
	files, err := writer.Close(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 1 {
		t.Fatalf("got %d files, want 1", len(files))
	}
	if want := map[int32]int64{2: 20, 3: 20, 4: 0}; !maps.Equal(files[0].NaNs, want) {
		t.Errorf("NaN counts %v, want %v", files[0].NaNs, want)
	}
}

func TestSlicedRecordRoundTrip(t *testing.T) {
	// A slice starts inside its parent'schema buffers: definition levels must read the validity bitmap
	// at the slice'schema offset.
	schema := allTypes(true)
	record := allTypesRecord(t, schema, 0, 500)
	defer record.Release()
	sliced := record.NewSlice(123, 401)
	defer sliced.Release()
	assertSameValues(t, sliced, readTable(t, writeFile(t, schema, IcebergFileProperties(), sliced)))
}

func TestFileLayoutInFooter(t *testing.T) {
	schema := allTypes(true)
	record := allTypesRecord(t, schema, 0, 10)
	defer record.Release()

	t.Run("iceberg", func(t *testing.T) {
		reader := parquetReader(t, writeFile(t, schema, IcebergFileProperties(), record))
		meta := reader.MetaData()
		if got := meta.Schema.Root().Name(); got != "table" {
			t.Errorf("root name %q, want table", got)
		}
		if meta.Version() != parquet.V1_0 {
			t.Errorf("format version %v, want 1.0", meta.Version())
		}
		// Arrow order is kept.
		for columnIndex, field := range schema.Fields() {
			if got := meta.Schema.Column(columnIndex).Name(); got != field.Name {
				t.Errorf("column %d is %s, want %s", columnIndex, got, field.Name)
			}
		}
		chunk, err := meta.RowGroup(0).ColumnChunk(0)
		if err != nil {
			t.Fatal(err)
		}
		if chunk.Compression() != compress.Codecs.Zstd {
			t.Errorf("codec %v, want zstd", chunk.Compression())
		}
	})

	t.Run("parquet", func(t *testing.T) {
		reader := parquetReader(t, writeFile(t, schema, ParquetFileProperties(), record))
		meta := reader.MetaData()
		if got := meta.Schema.Root().Name(); got != "table" {
			t.Errorf("root name %q, want table", got)
		}
		if meta.Version() == parquet.V1_0 {
			t.Errorf("format version %v, want 2", meta.Version())
		}
		names := make([]string, meta.Schema.NumColumns())
		for columnIndex := range names {
			names[columnIndex] = meta.Schema.Column(columnIndex).Name()
		}
		for columnIndex, field := range schema.Fields() { // Arrow order: the engine sorts its schema itself
			if names[columnIndex] != field.Name {
				t.Errorf("column %d is %s, want %s", columnIndex, names[columnIndex], field.Name)
			}
		}
		for columnIndex := range names {
			chunk, err := meta.RowGroup(0).ColumnChunk(columnIndex)
			if err != nil {
				t.Fatal(err)
			}
			if chunk.Compression() != compress.Codecs.Snappy {
				t.Errorf("column %s codec %v, want snappy", names[columnIndex], chunk.Compression())
			}
			if chunk.HasDictionaryPage() {
				t.Errorf("column %s has a dictionary page; parquet-go writes plain", names[columnIndex])
			}
		}
	})
}

func TestKeyValueMetadata(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{withID(arrow.Field{Name: "_olake_id", Type: arrow.BinaryTypes.String}, 1)}, nil)
	builder := array.NewStringBuilder(memory.DefaultAllocator)
	builder.AppendValues([]string{"a", "b"}, nil)
	idColumn := builder.NewArray()
	defer idColumn.Release()
	record := array.NewRecordBatch(schema, []arrow.Array{idColumn}, 2)
	defer record.Release()

	props := IcebergFileProperties()
	props.KeyValue = map[string]string{"iceberg.schema": `{"type":"struct"}`, "delete-type": "equality", "delete-field-ids": "1"}
	keyValues := parquetReader(t, writeFile(t, schema, props, record)).MetaData().KeyValueMetadata()
	if got, want := keyValues.Keys(), []string{"delete-field-ids", "delete-type", "iceberg.schema"}; !slices.Equal(got, want) {
		t.Fatalf("keys %v, want %v (in key order)", got, want)
	}
	for key, value := range props.KeyValue {
		if got := keyValues.FindValue(key); got == nil || *got != value {
			t.Errorf("key %s: got %v, want %q", key, got, value)
		}
	}
}

// KeyValueFor adds the pairs that depend on the file's schema; its keys win over KeyValue's, and
// the Props' own KeyValue map is left as it was.
func TestKeyValueFor(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{withID(arrow.Field{Name: "_olake_id", Type: arrow.BinaryTypes.String}, 1)}, nil)
	builder := array.NewStringBuilder(memory.DefaultAllocator)
	builder.AppendValues([]string{"a"}, nil)
	idColumn := builder.NewArray()
	defer idColumn.Release()
	record := array.NewRecordBatch(schema, []arrow.Array{idColumn}, 1)
	defer record.Release()

	props := IcebergFileProperties()
	props.KeyValue = map[string]string{"iceberg.schema": "stale", "kept": "yes"}
	var got *arrow.Schema
	props.KeyValueFor = func(fileSchema *arrow.Schema) (map[string]string, error) {
		got = fileSchema
		return map[string]string{"iceberg.schema": fileSchema.Field(0).Name}, nil
	}
	keyValues := parquetReader(t, writeFile(t, schema, props, record)).MetaData().KeyValueMetadata()
	if got != schema {
		t.Fatalf("KeyValueFor got schema %v, want the file's", got)
	}
	if value := keyValues.FindValue("iceberg.schema"); value == nil || *value != "_olake_id" {
		t.Errorf("iceberg.schema: got %v, want KeyValueFor's value", value)
	}
	if value := keyValues.FindValue("kept"); value == nil || *value != "yes" {
		t.Errorf("kept: got %v, want yes", value)
	}
	if props.KeyValue["iceberg.schema"] != "stale" {
		t.Errorf("Create changed the Props' KeyValue map")
	}

	props.KeyValueFor = func(*arrow.Schema) (map[string]string, error) { return nil, errors.New("no schema JSON") }
	if _, err := createFile(&memoryOutput{}, schema, props); err == nil || !strings.Contains(err.Error(), "no schema JSON") {
		t.Fatalf("Create with a failing KeyValueFor: got %v", err)
	}
}

// hasDictionaryPage reports whether any row group of column name has a dictionary page.
func hasDictionaryPage(t *testing.T, meta *metadata.FileMetaData, name string) bool {
	t.Helper()
	columnIndex := meta.Schema.ColumnIndexByName(name)
	for rowGroup := range meta.NumRowGroups() {
		chunk, err := meta.RowGroup(rowGroup).ColumnChunk(columnIndex)
		if err != nil {
			t.Fatal(err)
		}
		if chunk.HasDictionaryPage() {
			return true
		}
	}
	return false
}

func TestDictionaryOffForOlakeColumns(t *testing.T) {
	schema := allTypes(true)
	record := allTypesRecord(t, schema, 0, 2000)
	defer record.Release()
	meta := parquetReader(t, writeFile(t, schema, IcebergFileProperties(), record)).MetaData()
	if hasDictionaryPage(t, meta, "_olake_id") {
		t.Error("_olake_id has a dictionary page; the dictionary is off for OLake columns")
	}
	if hasDictionaryPage(t, meta, "b") {
		t.Error("a boolean column has a dictionary page")
	}
	if hasDictionaryPage(t, meta, "i32") {
		t.Error("i32 (every value distinct) kept its dictionary; the fallback should drop it")
	}
}

// TestDictionaryFallback: Iceberg's files keep the dictionary where it pays off and fall back to
// plain encoding for a near-unique column, as parquet-java does; without the fallback the unique
// column keeps its dictionary and the file is larger.
func TestDictionaryFallback(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "unique", Type: arrow.PrimitiveTypes.Int64, Nullable: true},
		{Name: "status", Type: arrow.BinaryTypes.String, Nullable: true},
	}, nil)
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	for row := range 50_000 {
		builder.Field(0).(*array.Int64Builder).Append(int64(row) * 7_919)
		builder.Field(1).(*array.StringBuilder).Append(fmt.Sprintf("status-%d", row%5))
	}
	record := builder.NewRecordBatch()
	defer record.Release()

	withFallback := writeFile(t, schema, IcebergFileProperties(), record)
	meta := parquetReader(t, withFallback).MetaData()
	if hasDictionaryPage(t, meta, "unique") {
		t.Error("the unique column kept its dictionary")
	}
	if !hasDictionaryPage(t, meta, "status") {
		t.Error("the low-cardinality column lost its dictionary")
	}

	props := IcebergFileProperties()
	props.DictionaryFallback = false
	without := writeFile(t, schema, props, record)
	if !hasDictionaryPage(t, parquetReader(t, without).MetaData(), "unique") {
		t.Error("without the fallback the unique column should keep its dictionary")
	}
	if len(withFallback) >= len(without) {
		t.Errorf("file with the fallback is %d bytes, not smaller than %d without", len(withFallback), len(without))
	}
	assertSameValues(t, record, readTable(t, withFallback))
}

func TestRowGroupsCloseBySize(t *testing.T) {
	schema := allTypes(true)
	props := IcebergFileProperties()
	props.RowGroupBytes = 64 << 10
	output := &memoryOutput{}
	dataFile, err := createFile(output, schema, props)
	if err != nil {
		t.Fatal(err)
	}
	var records []arrow.RecordBatch
	for batchIndex := range 20 {
		record := allTypesRecord(t, schema, batchIndex*500, 500)
		t.Cleanup(record.Release)
		records = append(records, record)
		if err := dataFile.Write(context.Background(), record); err != nil {
			t.Fatal(err)
		}
		if dataFile.Buffered() >= props.RowGroupBytes {
			t.Fatalf("write %d: %d bytes buffered, past the %d row-group size", batchIndex, dataFile.Buffered(), props.RowGroupBytes)
		}
	}
	if _, err := dataFile.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	meta := parquetReader(t, output.buffer.Bytes()).MetaData()
	if meta.NumRowGroups() < 3 {
		t.Fatalf("%d row groups for 20 writes over a 64 KiB row-group size", meta.NumRowGroups())
	}
	assertSameValues(t, concatRecords(t, records...), readTable(t, output.buffer.Bytes()))

	// With the default size the same data is one row group.
	data := writeFile(t, schema, IcebergFileProperties(), records...)
	if rowGroups := parquetReader(t, data).MetaData().NumRowGroups(); rowGroups != 1 {
		t.Errorf("%d row groups with the 128 MB default", rowGroups)
	}
}

func TestFlushRowGroup(t *testing.T) {
	schema := allTypes(true)
	output := &memoryOutput{}
	dataFile, err := createFile(output, schema, IcebergFileProperties())
	if err != nil {
		t.Fatal(err)
	}
	record := allTypesRecord(t, schema, 0, 100)
	defer record.Release()
	if err := dataFile.Write(context.Background(), record); err != nil {
		t.Fatal(err)
	}
	if dataFile.Buffered() == 0 {
		t.Fatal("nothing buffered after a write")
	}
	before := dataFile.Size()
	if err := dataFile.FlushRowGroup(); err != nil {
		t.Fatal(err)
	}
	if dataFile.Buffered() != 0 {
		t.Errorf("%d bytes buffered after the flush", dataFile.Buffered())
	}
	if int64(output.buffer.Len()) != dataFile.Size() || dataFile.Size() == 0 {
		t.Errorf("size %d, output %d (before the flush %d)", dataFile.Size(), output.buffer.Len(), before)
	}
	if err := dataFile.FlushRowGroup(); err != nil { // nothing open: a no-op
		t.Fatal(err)
	}
	if err := dataFile.Write(context.Background(), record); err != nil {
		t.Fatal(err)
	}
	if _, err := dataFile.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if rowGroups := parquetReader(t, output.buffer.Bytes()).MetaData().NumRowGroups(); rowGroups != 2 {
		t.Errorf("%d row groups, want 2", rowGroups)
	}
	if dataFile.Rows() != 200 {
		t.Errorf("rows %d, want 200", dataFile.Rows())
	}
}

// wideRecord has columnCount similar string and int64 columns.
func wideRecord(t testing.TB, columnCount, rowCount, seed int) arrow.RecordBatch {
	t.Helper()
	fields := make([]arrow.Field, columnCount)
	for columnIndex := range fields {
		dataType := arrow.DataType(arrow.BinaryTypes.String)
		if columnIndex%2 == 1 {
			dataType = arrow.PrimitiveTypes.Int64
		}
		fields[columnIndex] = withID(arrow.Field{Name: fmt.Sprintf("c%03d", columnIndex), Type: dataType, Nullable: true}, columnIndex+1)
	}
	schema := arrow.NewSchema(fields, nil)
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	for rowIndex := range rowCount {
		value := seed + rowIndex
		for columnIndex := range columnCount {
			switch {
			case (value+columnIndex)%17 == 0:
				builder.Field(columnIndex).AppendNull()
			case columnIndex%2 == 0:
				builder.Field(columnIndex).(*array.StringBuilder).Append(fmt.Sprintf("col %d row %d %s", columnIndex, value%500, strings.Repeat("v", columnIndex%9)))
			default:
				builder.Field(columnIndex).(*array.Int64Builder).Append(int64(value%1000) * int64(columnIndex+1))
			}
		}
	}
	return builder.NewRecordBatch()
}

func TestConcurrentFiles(t *testing.T) {
	// Many files at once: run with -race.
	var wg sync.WaitGroup
	errs := make([]error, 6)
	for fileIndex := range errs {
		wg.Go(func() {
			record := wideRecord(t, 12, 3000, fileIndex*3000)
			defer record.Release()
			output := &memoryOutput{}
			dataFile, err := createFile(output, record.Schema(), IcebergFileProperties())
			if err == nil {
				err = dataFile.Write(context.Background(), record)
			}
			if err == nil {
				_, err = dataFile.Close(context.Background())
			}
			errs[fileIndex] = err
		})
	}
	wg.Wait()
	for fileIndex, err := range errs {
		if err != nil {
			t.Errorf("file %d: %v", fileIndex, err)
		}
	}
}

func TestCreateErrors(t *testing.T) {
	schema := allTypes(true)
	output := &memoryOutput{failAfter: 1}
	if _, err := createFile(output, schema, IcebergFileProperties()); !errors.Is(err, errInjected) {
		t.Errorf("magic bytes failed to write: got %v", err)
	}
	duplicateNames := arrow.NewSchema([]arrow.Field{
		{Name: "a", Type: arrow.PrimitiveTypes.Int32}, {Name: "a", Type: arrow.PrimitiveTypes.Int32},
	}, nil)
	if _, err := createFile(&memoryOutput{}, duplicateNames, IcebergFileProperties()); err == nil {
		t.Error("no error for two columns of one name")
	}
	nested := arrow.NewSchema([]arrow.Field{{Name: "l", Type: arrow.ListOf(arrow.PrimitiveTypes.Int32)}}, nil)
	if _, err := createFile(&memoryOutput{}, nested, IcebergFileProperties()); err == nil {
		t.Error("no error for a nested column")
	}
}

func TestOutputFailures(t *testing.T) {
	schema := allTypes(true)
	record := allTypesRecord(t, schema, 0, 2000)
	defer record.Release()

	t.Run("row group copy", func(t *testing.T) {
		props := IcebergFileProperties()
		props.RowGroupBytes = 16 << 10
		output := &memoryOutput{failAfter: 100}
		dataFile, err := createFile(output, schema, props)
		if err != nil {
			t.Fatal(err)
		}
		if err := dataFile.Write(context.Background(), record); !errors.Is(err, errInjected) {
			t.Fatalf("write closing a row group: got %v", err)
		}
	})

	t.Run("footer", func(t *testing.T) {
		output := &memoryOutput{}
		dataFile, err := createFile(output, schema, IcebergFileProperties())
		if err != nil {
			t.Fatal(err)
		}
		if err := dataFile.Write(context.Background(), record); err != nil {
			t.Fatal(err)
		}
		output.failAfter = output.buffer.Len() + 1
		if _, err := dataFile.Close(context.Background()); !errors.Is(err, errInjected) {
			t.Fatalf("close: got %v", err)
		}
		if !output.aborted {
			t.Error("output not aborted")
		}
	})

	t.Run("output close", func(t *testing.T) {
		output := &memoryOutput{closeErr: errInjected}
		dataFile, err := createFile(output, schema, IcebergFileProperties())
		if err != nil {
			t.Fatal(err)
		}
		if err := dataFile.Write(context.Background(), record); err != nil {
			t.Fatal(err)
		}
		if _, err := dataFile.Close(context.Background()); !errors.Is(err, errInjected) {
			t.Fatalf("close: got %v", err)
		}
		if !output.aborted {
			t.Error("output not aborted after its Close failed")
		}
	})
}

func TestAbort(t *testing.T) {
	schema := allTypes(true)
	record := allTypesRecord(t, schema, 0, 10)
	defer record.Release()

	output := &memoryOutput{}
	dataFile, err := createFile(output, schema, IcebergFileProperties())
	if err != nil {
		t.Fatal(err)
	}
	if err := dataFile.Write(context.Background(), record); err != nil {
		t.Fatal(err)
	}
	dataFile.Abort(context.Background())
	if !output.aborted || output.closed {
		t.Errorf("aborted %v, closed %v", output.aborted, output.closed)
	}

	output = &memoryOutput{}
	dataFile, err = createFile(output, schema, IcebergFileProperties())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := dataFile.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if rowCount := parquetReader(t, output.buffer.Bytes()).NumRows(); rowCount != 0 {
		t.Errorf("empty file holds %d rows", rowCount)
	}
}

func TestWriteValidation(t *testing.T) {
	schema := allTypes(true)
	output := &memoryOutput{}
	dataFile, err := createFile(output, schema, IcebergFileProperties())
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()

	empty := allTypesRecord(t, schema, 0, 0)
	defer empty.Release()
	if err := dataFile.Write(ctx, empty); err != nil || dataFile.Rows() != 0 || dataFile.Buffered() != 0 {
		t.Errorf("empty record: err %v, rows %d, buffered %d", err, dataFile.Rows(), dataFile.Buffered())
	}

	other := wideRecord(t, 2, 3, 0)
	defer other.Release()
	if err := dataFile.Write(ctx, other); err == nil {
		t.Error("a record of another schema was written")
	}

	// A null in a required column: refused before any column is written, the file stays usable.
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	builder.Field(0).AppendNull()
	for columnIndex := 1; columnIndex < schema.NumFields(); columnIndex++ {
		builder.Field(columnIndex).AppendNull()
	}
	nulls := builder.NewRecordBatch()
	defer nulls.Release()
	if err := dataFile.Write(ctx, nulls); !destination.IsWriteFailure(err) {
		t.Errorf("null in a required column: got %v, want a write failure", err)
	}

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	record := allTypesRecord(t, schema, 0, 20)
	defer record.Release()
	if err := dataFile.Write(canceled, record); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled: got %v", err)
	}
	if err := dataFile.Write(ctx, record); err != nil {
		t.Fatalf("the file is unusable after refused writes: %v", err)
	}
	if _, err := dataFile.Close(ctx); err != nil {
		t.Fatal(err)
	}
	assertSameValues(t, record, readTable(t, output.buffer.Bytes()))
}

func TestDecimalOutOfRange(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{{Name: "d", Type: &arrow.Decimal128Type{Precision: 9, Scale: 2}, Nullable: true}}, nil)
	builder := array.NewDecimal128Builder(memory.DefaultAllocator, schema.Field(0).Type.(*arrow.Decimal128Type))
	builder.Append(decimal128.FromI64(1))
	builder.Append(decimal128.FromI64(12_345_678_901)) // 11 digits in a 9-digit column
	decimals := builder.NewArray()
	defer decimals.Release()
	record := array.NewRecordBatch(schema, []arrow.Array{decimals}, 2)
	defer record.Release()

	output := &memoryOutput{}
	dataFile, err := createFile(output, schema, IcebergFileProperties())
	if err != nil {
		t.Fatal(err)
	}
	err = dataFile.Write(context.Background(), record)
	if !destination.IsWriteFailure(err) {
		t.Fatalf("got %v, want a write failure", err)
	}
}

func TestLocalFile(t *testing.T) {
	schema := allTypes(true)
	record := allTypesRecord(t, schema, 0, 50)
	defer record.Release()
	ctx := context.Background()
	tempDir := t.TempDir()

	path := filepath.Join(tempDir, "db", "table", "day=01", "a.parquet")
	localFile, err := CreateLocalFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if localFile.Path() != path {
		t.Errorf("path %s", localFile.Path())
	}
	dataFile, err := createFile(localFile, schema, ParquetFileProperties())
	if err != nil {
		t.Fatal(err)
	}
	if err := dataFile.Write(ctx, record); err != nil {
		t.Fatal(err)
	}
	fileSize, err := dataFile.Close(ctx)
	if err != nil {
		t.Fatal(err)
	}
	localFile.Abort(ctx) // after a successful close: the file stays
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if int64(len(data)) != fileSize {
		t.Errorf("file holds %d bytes, close reported %d", len(data), fileSize)
	}
	assertSameValues(t, record, readTable(t, data))
	if _, err := localFile.Write([]byte("x")); err == nil {
		t.Error("write after close succeeded")
	}

	aborted := filepath.Join(tempDir, "b.parquet")
	localFile, err = CreateLocalFile(aborted)
	if err != nil {
		t.Fatal(err)
	}
	dataFile, err = createFile(localFile, schema, ParquetFileProperties())
	if err != nil {
		t.Fatal(err)
	}
	if err := dataFile.Write(ctx, record); err != nil {
		t.Fatal(err)
	}
	dataFile.Abort(ctx)
	if _, err := os.Stat(aborted); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("aborted file still exists: %v", err)
	}
	localFile.Abort(ctx) // twice: nothing left to do

	if _, err := CreateLocalFile(filepath.Join(path, "under-a-file.parquet")); err == nil {
		t.Error("created a file under a file")
	}
}

func TestDefLevels(t *testing.T) {
	builder := array.NewInt32Builder(memory.DefaultAllocator)
	builder.AppendValues([]int32{1, 2, 3, 4, 5, 6}, []bool{true, false, true, true, false, true})
	values := builder.NewArray()
	defer values.Release()
	slice := array.NewSlice(values, 1, 5)
	defer slice.Release()

	levelBuffer := make([]int16, 0, 1)
	if got := definitionLevelsOf(levelBuffer, slice); !slices.Equal(got, []int16{0, 1, 1, 0}) {
		t.Errorf("sliced: %v", got)
	}
	builder.AppendValues([]int32{1, 2}, nil)
	full := builder.NewArray()
	defer full.Release()
	if got := definitionLevelsOf(levelBuffer, full); !slices.Equal(got, []int16{1, 1}) {
		t.Errorf("no nulls: %v", got)
	}
	builder.AppendNulls(3)
	nulls := builder.NewArray()
	defer nulls.Release()
	if got := definitionLevelsOf([]int16{7, 7, 7, 7}, nulls); !slices.Equal(got, []int16{0, 0, 0}) {
		t.Errorf("all null: %v", got)
	}
}

// TestTimestampValues: every timestamp unit is stored as it is, in Iceberg's V1_0 files too, where
// pqarrow would otherwise turn nanoseconds into microseconds under a NANOS annotation.
func TestTimestampValues(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{
		withID(arrow.Field{Name: "us", Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true}, 1),
		withID(arrow.Field{Name: "us_local", Type: &arrow.TimestampType{Unit: arrow.Microsecond}, Nullable: true}, 2),
		withID(arrow.Field{Name: "ns", Type: &arrow.TimestampType{Unit: arrow.Nanosecond, TimeZone: "UTC"}, Nullable: true}, 3),
		withID(arrow.Field{Name: "ns_local", Type: &arrow.TimestampType{Unit: arrow.Nanosecond}, Nullable: true}, 4),
	}, nil)
	values := []int64{1700000000123456789, -1, 0, math.MaxInt64, math.MinInt64 + 1, 1}
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	for _, value := range values {
		for columnIndex := range schema.NumFields() {
			if value == 1 { // the last row is null in every column
				builder.Field(columnIndex).AppendNull()
				continue
			}
			builder.Field(columnIndex).(*array.TimestampBuilder).Append(arrow.Timestamp(value))
		}
	}
	record := builder.NewRecordBatch()
	defer record.Release()

	for name, props := range map[string]FileProperties{"iceberg": IcebergFileProperties(), "parquet": ParquetFileProperties()} {
		t.Run(name, func(t *testing.T) {
			table := readTable(t, writeFile(t, schema, props, record))
			for columnIndex, field := range schema.Fields() {
				got := column(t, table, field.Name).(*array.Timestamp)
				if unit := got.DataType().(*arrow.TimestampType).Unit; unit != field.Type.(*arrow.TimestampType).Unit {
					t.Fatalf("%s: read back as %s", field.Name, unit)
				}
				want := record.Column(columnIndex).(*array.Timestamp)
				for row := range want.Len() {
					if want.IsNull(row) != got.IsNull(row) || (!want.IsNull(row) && want.Value(row) != got.Value(row)) {
						t.Errorf("%s row %d: wrote %v, read %v", field.Name, row, want.Value(row), got.Value(row))
					}
				}
			}
		})
	}
}
