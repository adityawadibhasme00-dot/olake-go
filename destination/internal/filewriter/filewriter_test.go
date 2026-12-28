package filewriter

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/compute"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/apache/arrow-go/v18/parquet/file"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// written is one Write: rows start..start+n-1 went to loc.
type written struct {
	location Location
	start    int
	count    int
}

// checkLocations reads every file back and checks each written row sits where its Location says.
func checkLocations(t *testing.T, outputs *store, writes []written) {
	t.Helper()
	idsByPath := map[string][]string{}
	for _, entry := range writes {
		if _, ok := idsByPath[entry.location.Path]; !ok {
			idsByPath[entry.location.Path] = stringsOf(t, readFile(t, outputs, entry.location.Path), "_olake_id")
		}
		got := idsByPath[entry.location.Path]
		for offset := range entry.count {
			row := entry.location.FirstRow + int64(offset)
			if row >= int64(len(got)) {
				t.Fatalf("%s holds %d rows; row %d of a write at %d is past it", entry.location.Path, len(got), offset, entry.location.FirstRow)
			}
			if want := fmt.Sprintf("id-%06d", entry.start+offset); got[row] != want {
				t.Fatalf("%s row %d: %s, want %s", entry.location.Path, row, got[row], want)
			}
		}
	}
}

func writeRecord(t *testing.T, writer *FileWriter, partition Partition, record arrow.RecordBatch) Location {
	t.Helper()
	location, err := writer.WriteTo(context.Background(), partition, record)
	if err != nil {
		t.Fatalf("write to %s: %v", partition.Key, err)
	}
	return location
}

func closeAll(t *testing.T, writer *FileWriter) []FileInfo {
	t.Helper()
	files, err := writer.Close(context.Background())
	if err != nil {
		t.Fatalf("close: %v", err)
	}
	return files
}

func TestNewDefaults(t *testing.T) {
	for kind, want := range map[Kind]int64{
		Data: 512 << 20, EqualityDelete: 64 << 20, PositionDelete: 64 << 20,
	} {
		writer := NewFileWriter(Spec{Kind: kind})
		if writer.spec.TargetSize != want || writer.spec.Props.RowGroupBytes != defaultRowGroupBytes {
			t.Errorf("%s: target %d, row group %d", kind, writer.spec.TargetSize, writer.spec.Props.RowGroupBytes)
		}
	}
	if got := Kind(7).String(); got != "kind(7)" {
		t.Errorf("unknown kind prints %q", got)
	}
}

func TestLocationsInOneFile(t *testing.T) {
	outputs := newStore()
	writer := NewFileWriter(dataSpec(outputs))
	partition := Partition{Key: "day=2024-05-01", Values: []any{int32(19844)}, Path: "day=2024-05-01"}
	var writes []written
	start := 0
	for _, count := range []int{100, 250, 1, 37} {
		record := testRecord(t, schemaV1, start, count, false)
		writes = append(writes, written{location: writeRecord(t, writer, partition, record), start: start, count: count})
		record.Release()
		start += count
	}
	for writeIndex, want := range []int64{0, 100, 350, 351} {
		if writes[writeIndex].location.FirstRow != want || writes[writeIndex].location.Path != writes[0].location.Path {
			t.Errorf("write %d at %+v, want row %d of %s", writeIndex, writes[writeIndex].location, want, writes[0].location.Path)
		}
	}
	files := closeAll(t, writer)
	if len(files) != 1 {
		t.Fatalf("%d files, want 1", len(files))
	}
	fileInfo := files[0]
	if fileInfo.Path != writes[0].location.Path || fileInfo.Rows != 388 || fileInfo.Kind != Data || fileInfo.Partition.Key != partition.Key ||
		!slices.Equal(fileInfo.Partition.Values, partition.Values) || fileInfo.Bytes != int64(outputs.output(t, fileInfo.Path).buffer.Len()) {
		t.Errorf("file info %+v", fileInfo)
	}
	if !strings.HasPrefix(fileInfo.Path, partition.Path+"/") {
		t.Errorf("path %s is not under the partition path", fileInfo.Path)
	}
	checkLocations(t, outputs, writes)
	if writer.buffered != 0 {
		t.Errorf("%d bytes buffered after close", writer.buffered)
	}
}

func TestRollAtTargetSize(t *testing.T) {
	outputs := newStore()
	spec := dataSpec(outputs)
	spec.TargetSize = 24 << 10
	// Pages scaled to the tiny target, as 1 MB pages are to the 512 MB default: a file's size
	// counts its open pages before compression, so pages as large as the target would close files
	// far below it once the dictionary falls back to plain encoding.
	spec.Props.PageSize = 2 << 10
	writer := NewFileWriter(spec)
	partition := Partition{Key: "p", Path: "p"}
	var writes []written
	for writeIndex := range 30 {
		record := testRecord(t, schemaV2, writeIndex*400, 400, true)
		writes = append(writes, written{location: writeRecord(t, writer, partition, record), start: writeIndex * 400, count: 400})
		record.Release()
	}
	files := closeAll(t, writer)
	if len(files) < 3 {
		t.Fatalf("%d files for 30 writes over a 24 KiB target", len(files))
	}
	var total int64
	for fileIndex, fileInfo := range files {
		total += fileInfo.Rows
		// A file closes on the write that takes it past the target, so only the last may be smaller.
		if fileIndex < len(files)-1 && fileInfo.Bytes < spec.TargetSize/4 {
			t.Errorf("file %d is %d bytes, far below the target", fileIndex, fileInfo.Bytes)
		}
	}
	if total != 30*400 {
		t.Errorf("%d rows in all files, want %d", total, 30*400)
	}
	// Each slice lands in one file; a new file starts at row 0.
	for writeIndex := 1; writeIndex < len(writes); writeIndex++ {
		if writes[writeIndex].location.Path != writes[writeIndex-1].location.Path && writes[writeIndex].location.FirstRow != 0 {
			t.Errorf("write %d starts a file at row %d", writeIndex, writes[writeIndex].location.FirstRow)
		}
	}
	checkLocations(t, outputs, writes)
}

func TestManyPartitionsOpenAtOnce(t *testing.T) {
	outputs := newStore()
	writer := NewFileWriter(dataSpec(outputs))
	const partitionCount = 300
	var writes []written
	start := 0
	for round := range 3 { // interleaved: every partition gets a slice each round
		for partitionIndex := range partitionCount {
			partition := Partition{Key: fmt.Sprintf("k%03d", partitionIndex), Values: []any{partitionIndex}, Path: fmt.Sprintf("part=%03d", partitionIndex)}
			count := 1 + (partitionIndex+round)%7
			record := testRecord(t, schemaV1, start, count, false)
			writes = append(writes, written{location: writeRecord(t, writer, partition, record), start: start, count: count})
			record.Release()
			start += count
		}
	}
	if len(writer.open) != partitionCount || len(outputs.order) != partitionCount {
		t.Fatalf("%d open files, %d outputs; want one per partition (%d)", len(writer.open), len(outputs.order), partitionCount)
	}
	files := closeAll(t, writer)
	if len(files) != partitionCount {
		t.Fatalf("%d files, want %d", len(files), partitionCount)
	}
	for fileIndex, fileInfo := range files {
		if fileInfo.Partition.Key != fmt.Sprintf("k%03d", fileIndex) || fileInfo.Partition.Values[0] != fileIndex {
			t.Errorf("file %d: partition %+v (files close in key order)", fileIndex, fileInfo.Partition)
		}
	}
	checkLocations(t, outputs, writes)
}

func TestBufferCapRowGroups(t *testing.T) {
	outputs := newStore()
	spec := dataSpec(outputs)
	spec.Props.RowGroupBytes = 32 << 10
	limit := bufferRowGroups * spec.Props.RowGroupBytes
	writer := NewFileWriter(spec)
	var writes []written
	start := 0
	for range 3 {
		for partitionIndex := range 40 {
			partition := Partition{Key: fmt.Sprintf("k%02d", partitionIndex), Path: fmt.Sprintf("k=%02d", partitionIndex)}
			record := testRecord(t, schemaV2, start, 300, true)
			writes = append(writes, written{location: writeRecord(t, writer, partition, record), start: start, count: 300})
			record.Release()
			start += 300
			if writer.buffered > limit {
				t.Fatalf("%d bytes buffered, over the %d cap", writer.buffered, limit)
			}
			var openBytes int64
			for _, openedFile := range writer.open {
				openBytes += openedFile.parquet.Buffered()
			}
			if openBytes != writer.buffered {
				t.Fatalf("open files hold %d bytes, the count says %d", openBytes, writer.buffered)
			}
		}
	}
	files := closeAll(t, writer)
	if len(files) != 40 {
		t.Fatalf("%d files; the cap flushes row groups, it never rolls files", len(files))
	}
	var groups int
	for _, fileInfo := range files {
		reader, err := file.NewParquetReader(strings.NewReader(outputs.output(t, fileInfo.Path).buffer.String()))
		if err != nil {
			t.Fatal(err)
		}
		groups += reader.NumRowGroups()
		_ = reader.Close()
	}
	if groups <= len(files) {
		t.Errorf("%d row groups in %d files: the cap flushed nothing early", groups, len(files))
	}
	checkLocations(t, outputs, writes)
}

// allNull builds count rows of schema whose only value is the id.
func allNull(t testing.TB, schema *arrow.Schema, start, count int) arrow.RecordBatch {
	t.Helper()
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	for row := start; row < start+count; row++ {
		builder.Field(0).(*array.StringBuilder).Append(fmt.Sprintf("id-%06d", row))
		for columnIndex := 1; columnIndex < schema.NumFields(); columnIndex++ {
			builder.Field(columnIndex).AppendNull()
		}
	}
	return builder.NewRecordBatch()
}

func TestSchemaRule(t *testing.T) {
	type step struct {
		record func(t testing.TB, start, count int) arrow.RecordBatch
		roll   bool
	}
	v1Equal := arrow.NewSchema([]arrow.Field{idField, intColumnA}, nil)
	for _, testCase := range []struct {
		name        string
		steps       []step
		fileColumns [][]string // each file's columns
	}{
		{"same pointer", []step{
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV1, start, count, false)
			}, false},
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV1, start, count, false)
			}, false},
		}, [][]string{{"_olake_id", "a"}}},
		{"equal schema, other pointer", []step{
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV1, start, count, false)
			}, false},
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, v1Equal, start, count, false)
			}, false},
		}, [][]string{{"_olake_id", "a"}}},
		{"added column all null: projected", []step{
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV1, start, count, false)
			}, false},
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV2, start, count, false)
			}, false},
		}, [][]string{{"_olake_id", "a"}}},
		{"added and widened columns all null: projected", []step{
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV1, start, count, false)
			}, false},
			{func(t testing.TB, start, count int) arrow.RecordBatch { return allNull(t, schemaV3, start, count) }, false},
		}, [][]string{{"_olake_id", "a"}}},
		{"added column with values: rolls", []step{
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV1, start, count, false)
			}, false},
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV2, start, count, true)
			}, true},
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV2, start, count, false)
			}, false},
		}, [][]string{{"_olake_id", "a"}, {"_olake_id", "a", "b"}}},
		{"widened column with values: rolls", []step{
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV2, start, count, true)
			}, false},
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV3, start, count, true)
			}, true},
		}, [][]string{{"_olake_id", "a", "b"}, {"_olake_id", "a", "b"}}},
		{"column missing from the slice: rolls", []step{
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV2, start, count, true)
			}, false},
			{func(t testing.TB, start, count int) arrow.RecordBatch {
				return testRecord(t, schemaV1, start, count, false)
			}, true},
		}, [][]string{{"_olake_id", "a", "b"}, {"_olake_id", "a"}}},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			outputs := newStore()
			writer := NewFileWriter(dataSpec(outputs))
			partition := Partition{Key: "p", Path: "p"}
			var writes []written
			for stepIndex, currentStep := range testCase.steps {
				record := currentStep.record(t, stepIndex*50, 50)
				writes = append(writes, written{location: writeRecord(t, writer, partition, record), start: stepIndex * 50, count: 50})
				record.Release()
				if stepIndex > 0 {
					rolled := writes[stepIndex].location.Path != writes[stepIndex-1].location.Path
					if rolled != currentStep.roll {
						t.Fatalf("step %d: rolled %v, want %v", stepIndex, rolled, currentStep.roll)
					}
				}
			}
			files := closeAll(t, writer)
			if len(files) != len(testCase.fileColumns) {
				t.Fatalf("%d files, want %d", len(files), len(testCase.fileColumns))
			}
			for fileIndex, fileInfo := range files {
				table := readFile(t, outputs, fileInfo.Path)
				if got := fieldNames(table.Schema()); !slices.Equal(got, testCase.fileColumns[fileIndex]) {
					t.Errorf("file %d columns %v, want %v", fileIndex, got, testCase.fileColumns[fileIndex])
				}
			}
			checkLocations(t, outputs, writes)
		})
	}
}

func TestSchemaRuleIsPerFile(t *testing.T) {
	// One partition'outputs slice with values in a new column rolls that partition'outputs file only; another
	// partition'outputs slices with the column all null keep writing into its old file.
	outputs := newStore()
	writer := NewFileWriter(dataSpec(outputs))
	pPartition, qPartition := Partition{Key: "p", Path: "p"}, Partition{Key: "q", Path: "q"}
	var writes []written
	addWrite := func(part Partition, record arrow.RecordBatch, start int) Location {
		location := writeRecord(t, writer, part, record)
		writes = append(writes, written{location: location, start: start, count: int(record.NumRows())})
		record.Release()
		return location
	}
	pFirst := addWrite(pPartition, testRecord(t, schemaV1, 0, 10, false), 0)
	qFirst := addWrite(qPartition, testRecord(t, schemaV1, 10, 10, false), 10)
	pSecond := addWrite(pPartition, testRecord(t, schemaV2, 20, 10, true), 20)
	qSecond := addWrite(qPartition, testRecord(t, schemaV2, 30, 10, false), 30)
	if pSecond.Path == pFirst.Path {
		t.Error("p did not roll for values in a new column")
	}
	if qSecond.Path != qFirst.Path || qSecond.FirstRow != 10 {
		t.Errorf("q rolled for an all-null new column: %+v after %+v", qSecond, qFirst)
	}
	if files := closeAll(t, writer); len(files) != 3 {
		t.Errorf("%d files, want 3", len(files))
	}
	checkLocations(t, outputs, writes)
}

// positions makes count positions over paths in random order.
func positions(random *rand.Rand, paths []string, count int) []Position {
	generated := make([]Position, count)
	for index := range generated {
		generated[index] = Position{Path: paths[random.IntN(len(paths))], Row: random.Int64N(1_000_000)}
	}
	return generated
}

func positionSpec(outputs *store) Spec {
	return Spec{Kind: PositionDelete, Props: IcebergFileProperties(), NewOutput: outputs.newOutput, PositionSchema: positionSchema}
}

// readPositions reads a position-delete file back and checks it is sorted by (file_path, pos).
func readPositions(t *testing.T, outputs *store, path string) []Position {
	t.Helper()
	table := readFile(t, outputs, path)
	paths, offsets := stringsOf(t, table, "file_path"), int64sOf(t, table, "pos")
	deletes := make([]Position, len(paths))
	for index := range deletes {
		deletes[index] = Position{Path: paths[index], Row: offsets[index]}
	}
	if !slices.IsSortedFunc(deletes, comparePosition) {
		t.Fatalf("%s is not sorted by (file_path, pos)", path)
	}
	return deletes
}

func comparePosition(left, right Position) int {
	if byPath := strings.Compare(left.Path, right.Path); byPath != 0 {
		return byPath
	}
	return int(left.Row - right.Row)
}

func TestPositionDeletesSortedPerFile(t *testing.T) {
	// A file is sorted as a whole, not batch by batch: Iceberg requires (file_path, pos) order.
	random := rand.New(rand.NewPCG(1, 2)) //nolint:gosec // deterministic test data
	outputs := newStore()
	writer := NewFileWriter(positionSpec(outputs))
	ctx := context.Background()
	dataFiles := []string{"s3://b/t/data/p=2/f-9.parquet", "s3://b/t/data/p=1/f-3.parquet", "s3://b/t/data/p=1/f-1.parquet"}
	want := map[string][]Position{}
	for _, part := range []Partition{{Key: "p=2", Path: "p=2"}, {Key: "p=1", Path: "p=1"}} {
		for range 5 { // five batches per partition
			batch := positions(random, dataFiles, 2000)
			if err := writer.WritePositions(ctx, part, batch); err != nil {
				t.Fatal(err)
			}
			want[part.Key] = append(want[part.Key], batch...)
		}
	}
	if len(outputs.order) != 0 {
		t.Fatalf("%d files written before Close; positions wait for their whole file", len(outputs.order))
	}
	files := closeAll(t, writer)
	if len(files) != 2 {
		t.Fatalf("%d files, want one per partition", len(files))
	}
	for _, fileInfo := range files {
		got := readPositions(t, outputs, fileInfo.Path)
		expected := slices.Clone(want[fileInfo.Partition.Key])
		slices.SortFunc(expected, comparePosition)
		if !slices.Equal(got, expected) {
			t.Errorf("%s: positions differ from what was written", fileInfo.Path)
		}
		if fileInfo.Kind != PositionDelete || fileInfo.Rows != int64(len(expected)) {
			t.Errorf("file info %+v", fileInfo)
		}
	}
	if files[0].Partition.Key != "p=1" {
		t.Errorf("buffers close in key order: first %s", files[0].Partition.Key)
	}
}

func TestPositionsAtTargetSize(t *testing.T) {
	random := rand.New(rand.NewPCG(3, 4)) //nolint:gosec // deterministic test data
	outputs := newStore()
	spec := positionSpec(outputs)
	spec.TargetSize = 100 * positionBytes // 100 positions, counted in memory
	writer := NewFileWriter(spec)
	ctx := context.Background()
	part := Partition{Key: "p", Path: "p"}
	paths := []string{"a", "b", "c"}
	if err := writer.WritePositions(ctx, part, positions(random, paths, 60)); err != nil {
		t.Fatal(err)
	}
	if len(outputs.order) != 0 {
		t.Fatal("a file was written below the target")
	}
	if err := writer.WritePositions(ctx, part, positions(random, paths, 70)); err != nil {
		t.Fatal(err)
	}
	if len(outputs.order) != 1 || writer.buffered != 0 {
		t.Fatalf("%d files, %d bytes buffered; the buffer reached the target and should be a file", len(outputs.order), writer.buffered)
	}
	if err := writer.WritePositions(ctx, part, positions(random, paths, 10)); err != nil {
		t.Fatal(err)
	}
	files := closeAll(t, writer)
	if len(files) != 2 || files[0].Rows != 130 || files[1].Rows != 10 {
		t.Fatalf("files %+v", files)
	}
	for _, fileInfo := range files {
		readPositions(t, outputs, fileInfo.Path)
	}
}

func TestPositionsBufferCap(t *testing.T) {
	random := rand.New(rand.NewPCG(5, 6)) //nolint:gosec // deterministic test data
	outputs := newStore()
	spec := positionSpec(outputs)
	spec.Props.RowGroupBytes = 25 * positionBytes // cap: 4 × 25 = 100 positions over all partitions
	limit := bufferRowGroups * spec.Props.RowGroupBytes
	writer := NewFileWriter(spec)
	ctx := context.Background()
	total := map[string]int{}
	for round := range 6 {
		for partitionIndex := range 8 {
			part := Partition{Key: fmt.Sprintf("p%d", partitionIndex), Path: fmt.Sprintf("p%d", partitionIndex)}
			count := 5 + (partitionIndex*3+round)%9
			if err := writer.WritePositions(ctx, part, positions(random, []string{"x", "y"}, count)); err != nil {
				t.Fatal(err)
			}
			total[part.Key] += count
			if writer.buffered > limit {
				t.Fatalf("%d bytes buffered, over the %d cap", writer.buffered, limit)
			}
		}
	}
	if len(outputs.order) == 0 {
		t.Fatal("no buffer was written early")
	}
	files := closeAll(t, writer)
	got := map[string]int{}
	for _, fileInfo := range files {
		got[fileInfo.Partition.Key] += len(readPositions(t, outputs, fileInfo.Path))
	}
	for key, writtenCount := range total {
		if got[key] != writtenCount {
			t.Errorf("%s: %d positions in files, %d written", key, got[key], writtenCount)
		}
	}
}

func TestFlush(t *testing.T) {
	outputs := newStore()
	writer := NewFileWriter(dataSpec(outputs))
	pPartition, qPartition := Partition{Key: "p", Path: "p"}, Partition{Key: "q", Path: "q"}
	var writes []written
	addWrite := func(part Partition, start, count int) Location {
		record := testRecord(t, schemaV1, start, count, false)
		defer record.Release()
		location := writeRecord(t, writer, part, record)
		writes = append(writes, written{location: location, start: start, count: count})
		return location
	}
	pFirst := addWrite(pPartition, 0, 20)
	qFirst := addWrite(qPartition, 20, 20)
	if err := writer.Flush(context.Background(), []string{pFirst.Path, "not/an/open/file.parquet"}); err != nil {
		t.Fatal(err)
	}
	if output := outputs.output(t, pFirst.Path); !output.closed {
		t.Fatal("the flushed file is not closed")
	}
	if output := outputs.output(t, qFirst.Path); output.closed {
		t.Fatal("a file that was not named was closed")
	}
	if err := writer.Flush(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	pSecond := addWrite(pPartition, 40, 20)
	if pSecond.Path == pFirst.Path || pSecond.FirstRow != 0 {
		t.Errorf("after the flush p wrote to %+v", pSecond)
	}
	if qSecond := addWrite(qPartition, 60, 5); qSecond.Path != qFirst.Path || qSecond.FirstRow != 20 {
		t.Errorf("q moved to %+v", qSecond)
	}
	files := closeAll(t, writer)
	if len(files) != 3 || files[0].Path != pFirst.Path {
		t.Fatalf("files %+v; the flushed one comes first", files)
	}
	checkLocations(t, outputs, writes)
}

func TestAbortRemovesLocalFiles(t *testing.T) {
	tempDir := t.TempDir()
	spec := Spec{Kind: Data, Props: ParquetFileProperties()}
	spec.NewOutput = func(_ context.Context, partition Partition, _ Kind) (string, Output, error) {
		localFile, err := CreateLocalFile(filepath.Join(tempDir, partition.Path, "f.parquet"))
		if err != nil {
			return "", nil, err
		}
		return localFile.Path(), localFile, nil
	}
	writer := NewFileWriter(spec)
	nullable := arrow.NewSchema([]arrow.Field{{Name: "_olake_id", Type: arrow.BinaryTypes.String, Nullable: true}}, nil)
	var paths []string
	for partitionIndex := range 3 {
		partition := Partition{Key: fmt.Sprint(partitionIndex), Path: fmt.Sprintf("k=%d", partitionIndex)}
		record := testRecord(t, nullable, partitionIndex*10, 10, false)
		paths = append(paths, writeRecord(t, writer, partition, record).Path)
		record.Release()
	}
	if err := writer.Flush(context.Background(), paths[:1]); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // Abort runs after a cancel too
	done := writer.Abort(ctx)
	if len(done) != 1 || done[0].Path != paths[0] {
		t.Fatalf("abort returned %+v, want the flushed file only", done)
	}
	if _, err := os.Stat(paths[0]); err != nil {
		t.Errorf("the closed file was deleted: %v", err)
	}
	for _, path := range paths[1:] {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("open file %s still exists after abort: %v", path, err)
		}
	}
	if again := writer.Abort(context.Background()); len(again) != 1 || writer.buffered != 0 || len(writer.open) != 0 {
		t.Errorf("second abort: %+v, buffered %d, open %d", again, writer.buffered, len(writer.open))
	}
}

func TestAbortDropsPositionBuffers(t *testing.T) {
	outputs := newStore()
	writer := NewFileWriter(positionSpec(outputs))
	if err := writer.WritePositions(context.Background(), Partition{Key: "p"}, []Position{{Path: "a", Row: 1}}); err != nil {
		t.Fatal(err)
	}
	if done := writer.Abort(context.Background()); len(done) != 0 || writer.buffered != 0 {
		t.Errorf("abort: %+v, buffered %d", done, writer.buffered)
	}
	if files := closeAll(t, writer); len(files) != 0 || len(outputs.order) != 0 {
		t.Errorf("close after abort wrote %d files", len(outputs.order))
	}
}

func TestOutputErrors(t *testing.T) {
	ctx := context.Background()
	partition := Partition{Key: "p", Path: "p"}

	t.Run("open", func(t *testing.T) {
		outputs := newStore()
		outputs.openErr = errInjected
		record := testRecord(t, schemaV1, 0, 5, false)
		defer record.Release()
		if _, err := NewFileWriter(dataSpec(outputs)).WriteTo(ctx, partition, record); !errors.Is(err, errInjected) {
			t.Errorf("got %v", err)
		}
		spec := dataSpec(outputs)
		spec.NewOutput = nil
		if _, err := NewFileWriter(spec).WriteTo(ctx, partition, record); err == nil {
			t.Error("no error without NewOutput")
		}
	})

	t.Run("start", func(t *testing.T) {
		outputs := newStore()
		outputs.failAfter = 2 // the magic bytes don't fit
		record := testRecord(t, schemaV1, 0, 5, false)
		defer record.Release()
		writer := NewFileWriter(dataSpec(outputs))
		if _, err := writer.WriteTo(ctx, partition, record); !errors.Is(err, errInjected) {
			t.Fatalf("got %v", err)
		}
		if output := outputs.output(t, outputs.order[0]); !output.aborted {
			t.Error("output not aborted")
		}
		if len(writer.open) != 0 {
			t.Error("a file that failed to start is open")
		}
	})

	t.Run("close", func(t *testing.T) {
		outputs := newStore()
		outputs.failAfter = 64
		writer := NewFileWriter(dataSpec(outputs))
		record := testRecord(t, schemaV1, 0, 50, false)
		defer record.Release()
		writeRecord(t, writer, partition, record)
		writeRecord(t, writer, Partition{Key: "q", Path: "q"}, record)
		if _, err := writer.Close(ctx); !errors.Is(err, errInjected) {
			t.Fatalf("got %v", err)
		}
		// The failed file's rows are lost: no later call may succeed without them.
		if _, err := writer.Close(ctx); !errors.Is(err, errInjected) {
			t.Errorf("second close: got %v", err)
		}
		if _, err := writer.WriteTo(ctx, partition, record); !errors.Is(err, errInjected) {
			t.Errorf("write after the failure: got %v", err)
		}
		if err := writer.Flush(ctx, []string{"x"}); !errors.Is(err, errInjected) {
			t.Errorf("flush after the failure: got %v", err)
		}
		writer.Abort(ctx)
		for _, path := range outputs.order {
			if output := outputs.output(t, path); !output.aborted || output.closed {
				t.Errorf("%s: aborted %v, closed %v", path, output.aborted, output.closed)
			}
		}
	})

	t.Run("output close", func(t *testing.T) {
		outputs := newStore()
		outputs.closeErr = errInjected
		writer := NewFileWriter(dataSpec(outputs))
		record := testRecord(t, schemaV1, 0, 5, false)
		defer record.Release()
		writeRecord(t, writer, partition, record)
		if _, err := writer.Close(ctx); !errors.Is(err, errInjected) {
			t.Errorf("got %v", err)
		}
	})

	t.Run("row group flush under the cap", func(t *testing.T) {
		record := testRecord(t, schemaV2, 0, 400, true)
		defer record.Release()
		// Calibrate: a row-group size twice one slice's buffer, so no file closes a row group on
		// its own and only the cap over ten partitions flushes one.
		probe := NewFileWriter(dataSpec(newStore()))
		writeRecord(t, probe, partition, record)
		slice := probe.buffered
		probe.Abort(ctx)

		outputs := newStore()
		outputs.failAfter = 64
		spec := dataSpec(outputs)
		spec.Props.RowGroupBytes = 2 * slice
		writer := NewFileWriter(spec)
		var err error
		writeCount := 0
		for ; writeCount < 10 && err == nil; writeCount++ {
			_, err = writer.WriteTo(ctx, Partition{Key: fmt.Sprint(writeCount)}, record)
		}
		if !errors.Is(err, errInjected) || writeCount <= bufferRowGroups*2 {
			t.Errorf("write %d: got %v, want the cap's flush to fail once over 4 row groups", writeCount, err)
		}
	})

	t.Run("position file row group", func(t *testing.T) {
		outputs := newStore()
		outputs.failAfter = 64
		spec := positionSpec(outputs)
		spec.Props.RowGroupBytes = 1 << 10 // the cap writes the buffer at once; its first row group fails
		writer := NewFileWriter(spec)
		err := writer.WritePositions(ctx, partition, positions(rand.New(rand.NewPCG(9, 10)), []string{"a", "b"}, 500)) //nolint:gosec // deterministic test data
		if !errors.Is(err, errInjected) {
			t.Fatalf("got %v", err)
		}
		if len(writer.open) != 0 || len(writer.positions) != 0 || writer.buffered != 0 {
			t.Errorf("open %d, buffers %d, buffered %d after the failure", len(writer.open), len(writer.positions), writer.buffered)
		}
		if err := writer.WritePositions(ctx, partition, []Position{{Path: "a"}}); !errors.Is(err, errInjected) {
			t.Errorf("positions after the failure: got %v", err)
		}
		if _, err := writer.Close(ctx); !errors.Is(err, errInjected) {
			t.Errorf("close after the failure: got %v", err)
		}
		if output := outputs.output(t, outputs.order[0]); !output.aborted {
			t.Error("the failed position file's output was not aborted")
		}
	})

	t.Run("position file", func(t *testing.T) {
		outputs := newStore()
		outputs.failAfter = 64
		writer := NewFileWriter(positionSpec(outputs))
		random := rand.New(rand.NewPCG(7, 8)) //nolint:gosec // deterministic test data
		if err := writer.WritePositions(ctx, partition, positions(random, []string{"a"}, 500)); err != nil {
			t.Fatal(err)
		}
		if _, err := writer.Close(ctx); !errors.Is(err, errInjected) {
			t.Errorf("got %v", err)
		}
		if len(writer.open) != 0 {
			t.Error("a failed position file stays open")
		}
	})
}

func TestKindChecks(t *testing.T) {
	outputs := newStore()
	ctx := context.Background()
	record := testRecord(t, schemaV1, 0, 1, false)
	defer record.Release()
	if _, err := NewFileWriter(positionSpec(outputs)).WriteTo(ctx, Partition{}, record); err == nil {
		t.Error("a record was written to a position-delete FileWriter")
	}
	if err := NewFileWriter(dataSpec(outputs)).WritePositions(ctx, Partition{}, []Position{{Path: "a"}}); err == nil {
		t.Error("positions were written to a data FileWriter")
	}
	spec := positionSpec(outputs)
	spec.PositionSchema = schemaV1
	writer := NewFileWriter(spec)
	if err := writer.WritePositions(ctx, Partition{}, []Position{{Path: "a"}}); err != nil {
		t.Fatal(err)
	}
	if _, err := writer.Close(ctx); err == nil {
		t.Error("positions were written with a schema that isn't (file_path, pos)")
	}
	if err := NewFileWriter(positionSpec(outputs)).WritePositions(ctx, Partition{}, nil); err != nil {
		t.Errorf("no positions: %v", err)
	}
}

func TestEmptyWritesAndFiles(t *testing.T) {
	outputs := newStore()
	writer := NewFileWriter(dataSpec(outputs))
	ctx := context.Background()
	partition := Partition{Key: "p", Path: "p"}
	empty := testRecord(t, schemaV1, 0, 0, false)
	defer empty.Release()
	if location, err := writer.WriteTo(ctx, partition, empty); err != nil || location != (Location{}) || len(outputs.order) != 0 {
		t.Fatalf("empty record: %+v, %v, %d outputs", location, err, len(outputs.order))
	}

	// A refused write fails the FileWriter: its file is dropped and Close returns the error.
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schemaV1)
	defer builder.Release()
	builder.Field(0).AppendNull() // _olake_id is required
	builder.Field(1).AppendNull()
	invalid := builder.NewRecordBatch()
	defer invalid.Release()
	_, err := writer.WriteTo(ctx, partition, invalid)
	if err == nil {
		t.Fatal("a null in a required column was written")
	}
	if _, closeErr := writer.Close(ctx); !errors.Is(closeErr, err) {
		t.Errorf("close after the refused write: got %v, want %v", closeErr, err)
	}
	if output := outputs.output(t, outputs.order[0]); !output.aborted || output.closed {
		t.Errorf("dropped file: aborted %v, closed %v", output.aborted, output.closed)
	}
}

func TestEqualityDeleteFiles(t *testing.T) {
	outputs := newStore()
	eqSchema := arrow.NewSchema([]arrow.Field{idField}, nil)
	props := IcebergFileProperties()
	props.KeyValue = map[string]string{"iceberg.schema": "{}", "delete-type": "equality", "delete-field-ids": "1"}
	writer := NewFileWriter(Spec{Kind: EqualityDelete, Props: props, NewOutput: outputs.newOutput})
	partition := Partition{Key: "p", Path: "p"}
	record := testRecord(t, eqSchema, 0, 30, false)
	defer record.Release()
	writeRecord(t, writer, partition, record)
	files := closeAll(t, writer)
	if len(files) != 1 || files[0].Kind != EqualityDelete || files[0].Rows != 30 {
		t.Fatalf("files %+v", files)
	}
	reader, err := file.NewParquetReader(strings.NewReader(outputs.output(t, files[0].Path).buffer.String()))
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	if deleteType := reader.MetaData().KeyValueMetadata().FindValue("delete-type"); deleteType == nil || *deleteType != "equality" {
		t.Errorf("delete-type %v", deleteType)
	}
	if got := stringsOf(t, readFile(t, outputs, files[0].Path), "_olake_id"); len(got) != 30 || got[29] != "id-000029" {
		t.Errorf("ids %v", got)
	}
}

func TestConcurrentFileWriters(t *testing.T) {
	// One FileWriter per goroutine, as each engine Writer has its own; run with -race.
	wide := make([]arrow.Field, 0, 13)
	wide = append(wide, idField)
	for columnIndex := range 12 {
		wide = append(wide, withID(arrow.Field{Name: fmt.Sprintf("c%02d", columnIndex), Type: arrow.PrimitiveTypes.Int64, Nullable: true}, columnIndex+2))
	}
	schema := arrow.NewSchema(wide, nil)
	var wg sync.WaitGroup
	errs := make([]error, 4)
	stores := make([]*store, len(errs))
	for writerIndex := range errs {
		stores[writerIndex] = newStore()
		wg.Go(func() {
			writer := NewFileWriter(dataSpec(stores[writerIndex]))
			for batchIndex := range 6 {
				builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
				for row := range 3000 {
					builder.Field(0).(*array.StringBuilder).Append(fmt.Sprintf("id-%06d", batchIndex*3000+row))
					for columnIndex := 1; columnIndex < schema.NumFields(); columnIndex++ {
						builder.Field(columnIndex).(*array.Int64Builder).Append(int64(row * columnIndex))
					}
				}
				record := builder.NewRecordBatch()
				builder.Release()
				_, err := writer.WriteTo(context.Background(), Partition{Key: fmt.Sprint(batchIndex % 2)}, record)
				record.Release()
				if err != nil {
					errs[writerIndex] = err
					return
				}
			}
			files, err := writer.Close(context.Background())
			if err == nil && len(files) != 2 {
				err = fmt.Errorf("%d files", len(files))
			}
			errs[writerIndex] = err
		})
	}
	wg.Wait()
	for writerIndex, err := range errs {
		if err != nil {
			t.Errorf("writer %d: %v", writerIndex, err)
		}
	}
	for _, outputs := range stores {
		for _, path := range outputs.order {
			if table := readFile(t, outputs, path); table.NumRows() != 9000 {
				t.Errorf("%s holds %d rows", base(path), table.NumRows())
			}
		}
	}
}

func TestProject(t *testing.T) {
	aOtherID := withID(arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int32, Nullable: true}, 9)
	aRequired := withID(arrow.Field{Name: "a", Type: arrow.PrimitiveTypes.Int32}, 2)
	for _, testCase := range []struct {
		name       string
		record     func(t testing.TB) arrow.RecordBatch
		fileSchema *arrow.Schema
		ok         bool
	}{
		{"same fields", func(t testing.TB) arrow.RecordBatch { return testRecord(t, schemaV1, 0, 9, false) }, schemaV1, true},
		{"extra column all null", func(t testing.TB) arrow.RecordBatch { return testRecord(t, schemaV2, 0, 9, false) }, schemaV1, true},
		{"extra column with values", func(t testing.TB) arrow.RecordBatch { return testRecord(t, schemaV2, 0, 9, true) }, schemaV1, false},
		{"wider column all null", func(t testing.TB) arrow.RecordBatch { return allNull(t, schemaV3, 0, 9) }, schemaV2, true},
		{"wider column with values", func(t testing.TB) arrow.RecordBatch { return testRecord(t, schemaV3, 0, 9, false) }, schemaV2, false},
		{"narrower column all null", func(t testing.TB) arrow.RecordBatch { return allNull(t, schemaV2, 0, 9) }, schemaV3, true},
		{"column missing from the slice", func(t testing.TB) arrow.RecordBatch { return testRecord(t, schemaV1, 0, 9, false) }, schemaV2, false},
		{"other field ID with values", func(t testing.TB) arrow.RecordBatch { return testRecord(t, schemaV1, 0, 9, false) },
			arrow.NewSchema([]arrow.Field{idField, aOtherID}, nil), false},
		{"other field ID all null", func(t testing.TB) arrow.RecordBatch { return allNull(t, schemaV1, 0, 9) },
			arrow.NewSchema([]arrow.Field{idField, aOtherID}, nil), true},
		{"required in the file, all null in the slice", func(t testing.TB) arrow.RecordBatch { return allNull(t, schemaV1, 0, 9) },
			arrow.NewSchema([]arrow.Field{idField, aRequired}, nil), false},
		{"duplicate column in the slice", func(t testing.TB) arrow.RecordBatch {
			return testRecord(t, arrow.NewSchema([]arrow.Field{idField, intColumnA, intColumnA}, nil), 0, 9, false)
		}, schemaV1, false},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			record := testCase.record(t)
			defer record.Release()
			projected, ok := fitToFileSchema(record, testCase.fileSchema)
			if ok != testCase.ok {
				t.Fatalf("ok %v, want %v", ok, testCase.ok)
			}
			if !ok {
				return
			}
			defer projected.Release()
			if projected.Schema() != testCase.fileSchema || projected.NumRows() != record.NumRows() {
				t.Fatalf("schema %v, rows %d", projected.Schema(), projected.NumRows())
			}
			for columnIndex, field := range testCase.fileSchema.Fields() {
				projectedColumn := projected.Column(columnIndex)
				inputColumn := record.Column(record.Schema().FieldIndices(field.Name)[0])
				if record.Schema().Field(record.Schema().FieldIndices(field.Name)[0]).Equal(field) {
					if projectedColumn.Data() != inputColumn.Data() {
						t.Errorf("%s was copied; a matching column is taken as it is", field.Name)
					}
					continue
				}
				if projectedColumn.NullN() != projectedColumn.Len() || !arrow.TypeEqual(projectedColumn.DataType(), field.Type) {
					t.Errorf("%s: %s with %d nulls, want all-null %s", field.Name, projectedColumn.DataType(), projectedColumn.NullN(), field.Type)
				}
			}
		})
	}
}

func TestProjectSlice(t *testing.T) {
	// A sliced record: nulls are counted in the slice only.
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schemaV2)
	defer builder.Release()
	for row := range int32(10) {
		builder.Field(0).(*array.StringBuilder).Append("id")
		builder.Field(1).(*array.Int32Builder).Append(row)
		if row < 5 {
			builder.Field(2).(*array.StringBuilder).Append("v")
		} else {
			builder.Field(2).AppendNull()
		}
	}
	record := builder.NewRecordBatch()
	defer record.Release()
	tail := record.NewSlice(5, 10)
	defer tail.Release()
	projected, ok := fitToFileSchema(tail, schemaV1)
	if !ok {
		t.Fatal("the slice's b is all null, yet it was not projected")
	}
	defer projected.Release()
	if projected.Column(1).(*array.Int32).Value(0) != 5 {
		t.Errorf("a starts at %d", projected.Column(1).(*array.Int32).Value(0))
	}
	if _, ok := fitToFileSchema(record, schemaV1); ok {
		t.Error("the whole record has values in b, yet it was projected")
	}
}

// intKeys partitions rows by the int64 column 0; a negative value fails its partition.
type intKeys struct {
	column *array.Int64
	calls  int // Partition calls
}

func (k *intKeys) Key(buffer []byte, row int) ([]byte, bool) {
	if row > 0 && k.column.Value(row) == k.column.Value(row-1) {
		return buffer, true
	}
	return strconv.AppendInt(buffer, k.column.Value(row), 10), false
}

func (k *intKeys) Partition(row int, key string) (Partition, error) {
	k.calls++
	if k.column.Value(row) < 0 {
		return Partition{}, fmt.Errorf("bad partition %s", key)
	}
	return Partition{Key: key, Path: "p=" + key}, nil
}

// splitRecord is a record of p (the partition) and id ("r<row>"), one row per value of partitionValues.
func splitRecord(allocator memory.Allocator, partitionValues []int64) arrow.RecordBatch {
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "p", Type: arrow.PrimitiveTypes.Int64},
		{Name: "id", Type: arrow.BinaryTypes.String},
	}, nil)
	builder := array.NewRecordBuilder(allocator, schema)
	defer builder.Release()
	for row, partitionValue := range partitionValues {
		builder.Field(0).(*array.Int64Builder).Append(partitionValue)
		builder.Field(1).(*array.StringBuilder).Append(fmt.Sprintf("r%d", row))
	}
	return builder.NewRecordBatch()
}

// referenceSplit is the reference split: one row list per partition, partitions in first-seen order.
func referenceSplit(partitionValues []int64) (keys []string, partitionRows [][]int32) {
	index := map[int64]int{}
	for row, partitionValue := range partitionValues {
		group, ok := index[partitionValue]
		if !ok {
			group = len(keys)
			index[partitionValue] = group
			keys = append(keys, strconv.FormatInt(partitionValue, 10))
			partitionRows = append(partitionRows, nil)
		}
		partitionRows[group] = append(partitionRows[group], int32(row))
	}
	return keys, partitionRows
}

// checkSplit checks parts against the reference: partitions, the record row of each slice row,
// and each slice row's values.
func checkSplit(t *testing.T, record arrow.RecordBatch, partitionValues []int64, parts []Slice) {
	t.Helper()
	keys, partitionRows := referenceSplit(partitionValues)
	if len(parts) != len(keys) {
		t.Fatalf("got %d partitions, want %d", len(parts), len(keys))
	}
	ids := record.Column(1).(*array.String)
	for partitionIndex, slice := range parts {
		if slice.Partition.Key != keys[partitionIndex] || slice.Partition.Path != "p="+keys[partitionIndex] {
			t.Fatalf("partition %d is %+v, want key %s", partitionIndex, slice.Partition, keys[partitionIndex])
		}
		if slice.Record.Schema() != record.Schema() {
			t.Fatalf("partition %d has another schema", partitionIndex)
		}
		if int(slice.Record.NumRows()) != len(partitionRows[partitionIndex]) {
			t.Fatalf("partition %d has %d rows, want %d", partitionIndex, slice.Record.NumRows(), len(partitionRows[partitionIndex]))
		}
		gotIDs := slice.Record.Column(1).(*array.String)
		gotPartitionValues := slice.Record.Column(0).(*array.Int64)
		for sliceRow, want := range partitionRows[partitionIndex] {
			if slice.Row(sliceRow) != int(want) {
				t.Fatalf("partition %d row %d maps to %d, want %d", partitionIndex, sliceRow, slice.Row(sliceRow), want)
			}
			if gotIDs.Value(sliceRow) != ids.Value(int(want)) || gotPartitionValues.Value(sliceRow) != partitionValues[want] {
				t.Fatalf("partition %d row %d is %s, want %s", partitionIndex, sliceRow, gotIDs.Value(sliceRow), ids.Value(int(want)))
			}
		}
	}
}

func TestSplit(t *testing.T) {
	cases := []struct {
		name            string
		partitionValues []int64
		whole           bool // one slice: the record itself
		shared          bool // every slice is a zero-copy slice of the record
	}{
		{name: "one row", partitionValues: []int64{4}, whole: true},
		{name: "one partition", partitionValues: []int64{1, 1, 1}, whole: true},
		{name: "contiguous", partitionValues: []int64{1, 1, 2, 2, 3}, shared: true},
		{name: "one row each", partitionValues: []int64{3, 1, 2}, shared: true},
		{name: "interleaved", partitionValues: []int64{1, 2, 1, 3, 2}},
		{name: "back to the first", partitionValues: []int64{5, 5, 7, 5}},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
			defer allocator.AssertSize(t, 0)
			record := splitRecord(allocator, testCase.partitionValues)
			defer record.Release()
			keys := &intKeys{column: record.Column(0).(*array.Int64)}
			parts, err := Split(compute.WithAllocator(context.Background(), allocator), record, keys)
			if err != nil {
				t.Fatal(err)
			}
			defer ReleaseSlices(parts)
			checkSplit(t, record, testCase.partitionValues, parts)
			if keys.calls != len(parts) {
				t.Fatalf("Partition called %d times for %d partitions", keys.calls, len(parts))
			}
			if testCase.whole && (parts[0].Record != record || parts[0].Rows != nil) {
				t.Fatal("one partition: want the record itself, no rows")
			}
			for _, slice := range parts {
				shared := slice.Record.Column(1).Data().Buffers()[2] == record.Column(1).Data().Buffers()[2]
				if shared != (testCase.whole || testCase.shared) {
					t.Fatalf("partition %s shares the record's buffers: %v", slice.Partition.Key, shared)
				}
			}
		})
	}
}

func TestSplitRandom(t *testing.T) {
	random := rand.New(rand.NewPCG(11, 12)) //nolint:gosec // deterministic test data
	for range 50 {
		allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
		partitionValues := make([]int64, 1+random.IntN(500))
		partitionCount := 1 + random.IntN(20)
		for row := range partitionValues {
			if row > 0 && random.IntN(4) > 0 {
				partitionValues[row] = partitionValues[row-1] // runs, as real records have
			} else {
				partitionValues[row] = int64(random.IntN(partitionCount))
			}
		}
		record := splitRecord(allocator, partitionValues)
		parts, err := Split(compute.WithAllocator(context.Background(), allocator), record, &intKeys{column: record.Column(0).(*array.Int64)})
		if err != nil {
			t.Fatal(err)
		}
		checkSplit(t, record, partitionValues, parts)
		ReleaseSlices(parts)
		record.Release()
		allocator.AssertSize(t, 0)
	}
}

func TestSplitEmptyAndErrors(t *testing.T) {
	allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
	defer allocator.AssertSize(t, 0)
	ctx := compute.WithAllocator(context.Background(), allocator)

	empty := splitRecord(allocator, nil)
	defer empty.Release()
	parts, err := Split(ctx, empty, &intKeys{column: empty.Column(0).(*array.Int64)})
	if err != nil || parts != nil {
		t.Fatalf("no rows: got %v, %v; want no slice", parts, err)
	}

	for _, partitionValues := range [][]int64{{-1, 1}, {1, 2, -1}, {1, -1, 1}} {
		record := splitRecord(allocator, partitionValues)
		parts, err := Split(ctx, record, &intKeys{column: record.Column(0).(*array.Int64)})
		if err == nil || parts != nil {
			t.Fatalf("%v: got %v, %v; want the Partition error", partitionValues, parts, err)
		}
		record.Release()
	}
}

// intPartitioner splits a splitRecord by its p column, as an engine's partitioner does.
type intPartitioner struct{}

func (intPartitioner) Split(ctx context.Context, record arrow.RecordBatch) ([]Slice, error) {
	return Split(ctx, record, &intKeys{column: record.Column(0).(*array.Int64)})
}

// Write splits a record with the spec's partitioner, projects each partition's rows and reports
// where every record row went.
func TestWriteSplitsProjectsAndLocates(t *testing.T) {
	ctx := context.Background()
	allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
	defer allocator.AssertSize(t, 0)
	record := splitRecord(allocator, []int64{1, 2, 1, 2, 3})
	defer record.Release()

	idOnly := arrow.NewSchema([]arrow.Field{{Name: "id", Type: arrow.BinaryTypes.String}}, nil)
	projected := 0
	outputs := newStore()
	writer := NewFileWriter(Spec{Kind: Data, Props: ParquetFileProperties(), NewOutput: outputs.newOutput, Partitioner: intPartitioner{},
		Project: func(part arrow.RecordBatch) (arrow.RecordBatch, error) {
			projected++
			return array.NewRecordBatch(idOnly, []arrow.Array{part.Column(1)}, part.NumRows()), nil
		}})
	parts, err := writer.Write(ctx, record)
	require.NoError(t, err)
	require.Len(t, parts, 3, "one entry per partition, in first-seen order")
	assert.Equal(t, 3, projected)

	rowsByPartition := map[string][]int{}
	for _, part := range parts {
		assert.Equal(t, "p="+part.Partition.Key, path.Dir(part.Path))
		assert.Zero(t, part.FirstRow, "a new file per partition")
		for sliceRow := range int(part.Rows) {
			rowsByPartition[part.Partition.Key] = append(rowsByPartition[part.Partition.Key], part.Row(sliceRow))
		}
	}
	assert.Equal(t, map[string][]int{"1": {0, 2}, "2": {1, 3}, "3": {4}}, rowsByPartition, "every record row, by partition")

	files, err := writer.Close(ctx)
	require.NoError(t, err)
	require.Len(t, files, 3)
	for _, file := range files {
		table := readTable(t, outputs.output(t, file.Path).buffer.Bytes())
		assert.Equal(t, []string{"id"}, []string{table.Schema().Field(0).Name}, "the file stores the projected columns")
		assert.Equal(t, int64(1), table.NumCols())
		table.Release()
	}
}

// Without a partitioner, every row goes to the zero Partition, as one part.
func TestWriteWithoutPartitioner(t *testing.T) {
	ctx := context.Background()
	record := splitRecord(memory.DefaultAllocator, []int64{1, 2, 3})
	defer record.Release()
	writer := NewFileWriter(Spec{Kind: Data, Props: ParquetFileProperties(), NewOutput: newStore().newOutput})
	parts, err := writer.Write(ctx, record)
	require.NoError(t, err)
	require.Len(t, parts, 1)
	assert.Equal(t, Partition{}, parts[0].Partition)
	assert.Equal(t, int64(3), parts[0].Rows)
	assert.Equal(t, 2, parts[0].Row(2))
	writer.Abort(ctx)

	empty := splitRecord(memory.DefaultAllocator, nil)
	defer empty.Release()
	parts, err = NewFileWriter(Spec{Kind: Data, Props: ParquetFileProperties(), NewOutput: newStore().newOutput}).Write(ctx, empty)
	require.NoError(t, err)
	assert.Empty(t, parts)
}
