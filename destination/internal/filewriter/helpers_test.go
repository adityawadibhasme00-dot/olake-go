package filewriter

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/decimal128"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/apache/arrow-go/v18/parquet/file"
	"github.com/apache/arrow-go/v18/parquet/pqarrow"
)

var errInjected = errors.New("injected output failure")

// memoryOutput is one in-memory file.
type memoryOutput struct {
	buffer    bytes.Buffer
	failAfter int // > 0: writes fail past this many bytes
	closeErr  error
	closed    bool
	aborted   bool
}

func (m *memoryOutput) Write(data []byte) (int, error) {
	if m.failAfter > 0 && m.buffer.Len()+len(data) > m.failAfter {
		return 0, errInjected
	}
	return m.buffer.Write(data)
}

func (m *memoryOutput) Close(context.Context) error {
	m.closed = true
	return m.closeErr
}

func (m *memoryOutput) Abort(context.Context) { m.aborted = true }

// store hands out in-memory outputs and keeps them for reading back.
type store struct {
	mu        sync.Mutex
	files     map[string]*memoryOutput
	order     []string
	openErr   error
	failAfter int
	closeErr  error
}

func newStore() *store { return &store{files: map[string]*memoryOutput{}} }

func (s *store) newOutput(_ context.Context, partition Partition, kind Kind) (string, Output, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.openErr != nil {
		return "", nil, s.openErr
	}
	path := fmt.Sprintf("%s/%s-%05d.parquet", partition.Path, kind, len(s.order))
	output := &memoryOutput{failAfter: s.failAfter, closeErr: s.closeErr}
	s.files[path] = output
	s.order = append(s.order, path)
	return path, output, nil
}

func (s *store) output(t testing.TB, path string) *memoryOutput {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	output, ok := s.files[path]
	if !ok {
		t.Fatalf("no file %s", path)
	}
	return output
}

func withID(field arrow.Field, id int) arrow.Field {
	field.Metadata = arrow.NewMetadata([]string{FieldIDKey}, []string{strconv.Itoa(id)})
	return field
}

var (
	idField     = withID(arrow.Field{Name: "_olake_id", Type: arrow.BinaryTypes.String}, 1)
	intColumnA  = withID(arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int32, Nullable: true}, 2)
	longColumnA = withID(arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int64, Nullable: true}, 2)
	textColumnB = withID(arrow.Field{Name: "b", Type: arrow.BinaryTypes.String, Nullable: true}, 3)
	// schemaV1: the table's first schema. v2: b added. v3: b added and a widened to long.
	schemaV1 = arrow.NewSchema([]arrow.Field{idField, intColumnA}, nil)
	schemaV2 = arrow.NewSchema([]arrow.Field{idField, intColumnA, textColumnB}, nil)
	schemaV3 = arrow.NewSchema([]arrow.Field{idField, longColumnA, textColumnB}, nil)

	positionSchema = arrow.NewSchema([]arrow.Field{
		withID(arrow.Field{Name: "file_path", Type: arrow.BinaryTypes.String}, 2147483546),
		withID(arrow.Field{Name: "pos", Type: arrow.PrimitiveTypes.Int64}, 2147483545),
	}, nil)
)

// testRecord builds a record of schema with ids start..start+count-1. a is the row number; b is set when withB.
// a and b are null on every fifth row.
func testRecord(t testing.TB, schema *arrow.Schema, start, count int, withTextColumn bool) arrow.RecordBatch {
	t.Helper()
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	for row := start; row < start+count; row++ {
		builder.Field(0).(*array.StringBuilder).Append(fmt.Sprintf("id-%06d", row))
		for columnIndex := 1; columnIndex < schema.NumFields(); columnIndex++ {
			fieldBuilder := builder.Field(columnIndex)
			if row%5 == 0 {
				fieldBuilder.AppendNull()
				continue
			}
			switch typedBuilder := fieldBuilder.(type) {
			case *array.Int32Builder:
				typedBuilder.Append(int32(row)) //nolint:gosec // row is a row number of a small test record
			case *array.Int64Builder:
				typedBuilder.Append(int64(row))
			case *array.StringBuilder:
				if withTextColumn {
					typedBuilder.Append(fmt.Sprintf("b-%d", row))
				} else {
					typedBuilder.AppendNull()
				}
			default:
				t.Fatalf("no value for %T", typedBuilder)
			}
		}
	}
	return builder.NewRecordBatch()
}

func dataSpec(outputs *store) Spec {
	return Spec{Kind: Data, Props: IcebergFileProperties(), NewOutput: outputs.newOutput}
}

func readTable(t testing.TB, data []byte) arrow.Table {
	t.Helper()
	fileReader, err := file.NewParquetReader(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("open parquet: %v", err)
	}
	arrowReader, err := pqarrow.NewFileReader(fileReader, pqarrow.ArrowReadProperties{}, memory.DefaultAllocator)
	if err != nil {
		t.Fatal(err)
	}
	table, err := arrowReader.ReadTable(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(table.Release)
	return table
}

func readFile(t testing.TB, outputs *store, path string) arrow.Table {
	t.Helper()
	output := outputs.output(t, path)
	if !output.closed || output.aborted {
		t.Fatalf("%s: closed %v, aborted %v", path, output.closed, output.aborted)
	}
	return readTable(t, output.buffer.Bytes())
}

// stringsOf reads a string column of table.
func stringsOf(t testing.TB, table arrow.Table, name string) []string {
	t.Helper()
	indices := table.Schema().FieldIndices(name)
	if len(indices) != 1 {
		t.Fatalf("column %s found %d times in %s", name, len(indices), table.Schema())
	}
	var values []string
	for _, chunk := range table.Column(indices[0]).Data().Chunks() {
		stringColumn := chunk.(*array.String)
		for rowIndex := range stringColumn.Len() {
			values = append(values, stringColumn.Value(rowIndex))
		}
	}
	return values
}

func int64sOf(t testing.TB, table arrow.Table, name string) []int64 {
	t.Helper()
	indices := table.Schema().FieldIndices(name)
	if len(indices) != 1 {
		t.Fatalf("column %s found %d times", name, len(indices))
	}
	var values []int64
	for _, chunk := range table.Column(indices[0]).Data().Chunks() {
		values = append(values, chunk.(*array.Int64).Int64Values()...)
	}
	return values
}

func fieldNames(schema *arrow.Schema) []string {
	var names []string
	for _, field := range schema.Fields() {
		names = append(names, field.Name)
	}
	return names
}

func base(path string) string { return filepath.Base(path) }

// allTypes is one column of every Arrow type OLake writes, plus date; _olake_id is required.
func allTypes(ids bool) *arrow.Schema {
	fields := []arrow.Field{
		{Name: "_olake_id", Type: arrow.BinaryTypes.String},
		{Name: "b", Type: arrow.FixedWidthTypes.Boolean, Nullable: true},
		{Name: "i32", Type: arrow.PrimitiveTypes.Int32, Nullable: true},
		{Name: "i64", Type: arrow.PrimitiveTypes.Int64, Nullable: true},
		{Name: "f32", Type: arrow.PrimitiveTypes.Float32, Nullable: true},
		{Name: "f64", Type: arrow.PrimitiveTypes.Float64, Nullable: true},
		{Name: "s", Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "bin", Type: arrow.BinaryTypes.Binary, Nullable: true},
		{Name: "fixed", Type: &arrow.FixedSizeBinaryType{ByteWidth: 16}, Nullable: true},
		{Name: "ts", Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: "d", Type: arrow.FixedWidthTypes.Date32, Nullable: true},
		{Name: "dec9", Type: &arrow.Decimal128Type{Precision: 9, Scale: 2}, Nullable: true},
		{Name: "dec18", Type: &arrow.Decimal128Type{Precision: 18, Scale: 4}, Nullable: true},
		{Name: "dec25", Type: &arrow.Decimal128Type{Precision: 25, Scale: 0}, Nullable: true},
		{Name: "dec38", Type: &arrow.Decimal128Type{Precision: 38, Scale: 10}, Nullable: true},
	}
	if ids {
		for fieldIndex := range fields {
			fields[fieldIndex] = withID(fields[fieldIndex], fieldIndex+1)
		}
	}
	return arrow.NewSchema(fields, nil)
}

func pow10(exponent int) decimal128.Num {
	value := decimal128.FromI64(1)
	for range exponent {
		value = value.Mul(decimal128.FromI64(10))
	}
	return value
}

// allTypesRecord builds count rows of allTypes: every nullable column is null on rows divisible by 7,
// and the rows include each type's extremes.
func allTypesRecord(t testing.TB, schema *arrow.Schema, start, count int) arrow.RecordBatch {
	t.Helper()
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	baseTime := time.Date(2024, 5, 1, 12, 30, 15, 123456000, time.UTC)
	extremes := []struct {
		int32Value   int32
		int64Value   int64
		float32Value float32
		float64Value float64
		dec9         decimal128.Num
		dec18        decimal128.Num
		dec25        decimal128.Num
		dec38        decimal128.Num
	}{
		{math.MinInt32, math.MinInt64, -math.MaxFloat32, math.Inf(-1),
			pow10(9).Sub(decimal128.FromI64(1)).Negate(), pow10(18).Sub(decimal128.FromI64(1)).Negate(),
			pow10(25).Sub(decimal128.FromI64(1)).Negate(), pow10(38).Sub(decimal128.FromI64(1)).Negate()},
		{math.MaxInt32, math.MaxInt64, math.MaxFloat32, math.Inf(1),
			pow10(9).Sub(decimal128.FromI64(1)), pow10(18).Sub(decimal128.FromI64(1)),
			pow10(25).Sub(decimal128.FromI64(1)), pow10(38).Sub(decimal128.FromI64(1))},
	}
	for row := start; row < start+count; row++ {
		builder.Field(0).(*array.StringBuilder).Append(fmt.Sprintf("id-%08d", row))
		if row%7 == 0 {
			for columnIndex := 1; columnIndex < schema.NumFields(); columnIndex++ {
				builder.Field(columnIndex).AppendNull()
			}
			continue
		}
		int32Value, int64Value := int32(row*31-1000), int64(row)*1_000_003-7 //nolint:gosec // row is a row number of a small test record
		float32Value, float64Value := float32(row)/3, float64(row)*-1.25
		dec9, dec18 := decimal128.FromI64(int64(row)*101-5000), decimal128.FromI64(int64(row)*1_000_000_007)
		dec25, dec38 := pow10(20).Mul(decimal128.FromI64(int64(row))), pow10(30).Mul(decimal128.FromI64(-int64(row)))
		if extremeIndex := row % 50; extremeIndex < len(extremes) {
			extreme := extremes[extremeIndex]
			int32Value, int64Value, float32Value, float64Value, dec9, dec18, dec25, dec38 = extreme.int32Value, extreme.int64Value, extreme.float32Value, extreme.float64Value, extreme.dec9, extreme.dec18, extreme.dec25, extreme.dec38
		}
		builder.Field(1).(*array.BooleanBuilder).Append(row%3 == 0)
		builder.Field(2).(*array.Int32Builder).Append(int32Value)
		builder.Field(3).(*array.Int64Builder).Append(int64Value)
		builder.Field(4).(*array.Float32Builder).Append(float32Value)
		builder.Field(5).(*array.Float64Builder).Append(float64Value)
		builder.Field(6).(*array.StringBuilder).Append(fmt.Sprintf("value %d — ünïcödé %s", row, string(rune('a'+row%26))))
		binaryValue := []byte{byte(row), 0, byte(row >> 8), 0xff} //nolint:gosec // test bytes wrap on purpose
		if row%11 == 0 {
			binaryValue = []byte{}
		}
		builder.Field(7).(*array.BinaryBuilder).Append(binaryValue)
		fixed := make([]byte, 16)
		for byteIndex := range fixed {
			fixed[byteIndex] = byte(row + byteIndex) //nolint:gosec // test bytes wrap on purpose
		}
		builder.Field(8).(*array.FixedSizeBinaryBuilder).Append(fixed)
		timestamp := baseTime.Add(time.Duration(row) * time.Minute)
		if row%13 == 0 {
			timestamp = time.Date(1, 1, 1, 0, 0, 0, 0, time.UTC) // before the epoch
		}
		builder.Field(9).(*array.TimestampBuilder).Append(arrow.Timestamp(timestamp.UnixMicro()))
		builder.Field(10).(*array.Date32Builder).Append(arrow.Date32FromTime(timestamp))
		builder.Field(11).(*array.Decimal128Builder).Append(dec9)
		builder.Field(12).(*array.Decimal128Builder).Append(dec18)
		builder.Field(13).(*array.Decimal128Builder).Append(dec25)
		builder.Field(14).(*array.Decimal128Builder).Append(dec38)
	}
	return builder.NewRecordBatch()
}

func parquetReader(t testing.TB, data []byte) *file.Reader {
	t.Helper()
	reader, err := file.NewParquetReader(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("open parquet: %v", err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	return reader
}

// column returns the named column of table as one array.
func column(t testing.TB, table arrow.Table, name string) arrow.Array {
	t.Helper()
	indices := table.Schema().FieldIndices(name)
	if len(indices) != 1 {
		t.Fatalf("column %s: found %d times", name, len(indices))
	}
	chunks := table.Column(indices[0]).Data().Chunks()
	concatenated, err := array.Concatenate(chunks, memory.DefaultAllocator)
	if err != nil {
		t.Fatalf("concatenate %s: %v", name, err)
	}
	t.Cleanup(concatenated.Release)
	return concatenated
}

// concatRecords joins records of one schema into one, for comparing with what was read back.
func concatRecords(t testing.TB, records ...arrow.RecordBatch) arrow.RecordBatch {
	t.Helper()
	table := array.NewTableFromRecords(records[0].Schema(), records)
	defer table.Release()
	columns := make([]arrow.Array, table.NumCols())
	for columnIndex := range columns {
		concatenated, err := array.Concatenate(table.Column(columnIndex).Data().Chunks(), memory.DefaultAllocator)
		if err != nil {
			t.Fatalf("concatenate: %v", err)
		}
		t.Cleanup(concatenated.Release)
		columns[columnIndex] = concatenated
	}
	record := array.NewRecordBatch(records[0].Schema(), columns, table.NumRows())
	t.Cleanup(record.Release)
	return record
}

// assertSameValues checks every column of want against the column of the same name in got.
func assertSameValues(t testing.TB, want arrow.RecordBatch, got arrow.Table) {
	t.Helper()
	if got.NumRows() != want.NumRows() {
		t.Fatalf("rows: got %d, want %d", got.NumRows(), want.NumRows())
	}
	for columnIndex, field := range want.Schema().Fields() {
		gotColumn := column(t, got, field.Name)
		if !arrow.TypeEqual(gotColumn.DataType(), field.Type) {
			t.Errorf("column %s: read back as %s, written as %s", field.Name, gotColumn.DataType(), field.Type)
			continue
		}
		if !array.Equal(want.Column(columnIndex), gotColumn) {
			t.Errorf("column %s: values differ\nwant %v\ngot  %v", field.Name, want.Column(columnIndex), gotColumn)
		}
	}
}

func writeFile(t testing.TB, schema *arrow.Schema, props FileProperties, records ...arrow.RecordBatch) []byte {
	t.Helper()
	output := &memoryOutput{}
	created, err := createFile(output, schema, props)
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	for _, record := range records {
		if err := created.Write(context.Background(), record); err != nil {
			t.Fatalf("write: %v", err)
		}
	}
	size, err := created.Close(context.Background())
	if err != nil {
		t.Fatalf("close: %v", err)
	}
	if size != int64(output.buffer.Len()) || !output.closed {
		t.Fatalf("close returned %d bytes, output holds %d, closed %v", size, output.buffer.Len(), output.closed)
	}
	return output.buffer.Bytes()
}
