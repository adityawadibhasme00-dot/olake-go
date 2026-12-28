// Package filewriter writes one engine Writer's Parquet files, for both engines:
//
//	files.go         Files: every kind a unit writes (data, equality and position deletes); deletes
//	                 come with their partition and are grouped and built here
//	filewriter.go    one kind: one open file per partition, rolled by size or by a schema change,
//	                 with a cap on the bytes they buffer; position deletes sorted per file; Split, a
//	                 record's rows grouped by partition (each engine supplies only its partition rule)
//	parquet_file.go  one Parquet file, its row groups closed by size
//	schema.go        the file settings (FileProperties) and the Arrow → Parquet schema
//
// Each engine says what to write (file kind, content, partition, settings, where the bytes go);
// Files writes it, manages the files and reports where every row went.
package filewriter

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/compute"
	"github.com/apache/arrow-go/v18/arrow/memory"

	"github.com/datazip-inc/olake/constants"
)

// Kind is what a file holds.
type Kind int

const (
	Data Kind = iota
	EqualityDelete
	PositionDelete
)

func (k Kind) String() string {
	switch k {
	case Data:
		return "data"
	case EqualityDelete:
		return "equality delete"
	case PositionDelete:
		return "position delete"
	}
	return fmt.Sprintf("kind(%d)", int(k))
}

// Default target sizes, used when Spec.TargetSize is not set. The memory tests lower them through
// the *FileSizeTestEnv variables.
var (
	DefaultDataTargetSize   = constants.SizeFromEnv(constants.ArrowDataFileSizeTestEnv, 512<<20)
	DefaultDeleteTargetSize = constants.SizeFromEnv(constants.ArrowDeleteFileSizeTestEnv, 64<<20)
)

// Spec is set once by the engine, per file kind per Writer.
type Spec struct {
	Kind       Kind
	Props      FileProperties // codec, level, row-group size, dictionary policy, key-value metadata
	TargetSize int64          // start a new file past this; 0 = the kind's default
	// NewOutput names and opens a new file. Iceberg: Java names the file and Go sends the whole file
	// to Java at close. Parquet: a local file in the unit's temp folder (or in place, in local mode).
	NewOutput func(ctx context.Context, partition Partition, kind Kind) (path string, output Output, err error)
	// PositionSchema: PositionDelete kind only. Iceberg's file_path (string) and pos (int64) with
	// their reserved field IDs.
	PositionSchema *arrow.Schema
	// FilePerDataFile: PositionDelete kind only, through Files. One delete file per data file it
	// deletes from, instead of one per partition (Iceberg's equality mode: a partition-wide file
	// would fail a compaction of that partition meanwhile).
	FilePerDataFile bool
	// KeySchema: EqualityDelete kind only, through Files. The one string column the keys go in
	// (Iceberg's _olake_id with its field ID).
	KeySchema *arrow.Schema
	// Partitioner groups a record's rows by partition for Write; nil writes every row to the zero
	// Partition.
	Partitioner Partitioner
	// Project turns one partition's rows into what its file stores (Parquet's raw layout drops the
	// columns only the path reads); nil stores them as they are. Its result is released after the
	// write.
	Project func(arrow.RecordBatch) (arrow.RecordBatch, error)
}

// Partitioner is an engine's partition rule: it groups a record's rows by partition, partitions in
// first-seen order and rows in source order (Split with the engine's RowKeys). The caller releases
// every slice.
type Partitioner interface {
	Split(ctx context.Context, record arrow.RecordBatch) ([]Slice, error)
}

// Written is where one partition's rows of a record went: its row partitionRow is record row
// Row(partitionRow), stored at Location.FirstRow + partitionRow.
type Written struct {
	Location
	Partition  Partition
	Rows       int64   // how many rows of the record went to this partition
	recordRows []int32 // the record row of each; nil when they are the whole record
}

// Row is the record row of row partitionRow of this partition.
func (w Written) Row(partitionRow int) int {
	if w.recordRows == nil {
		return partitionRow
	}
	return int(w.recordRows[partitionRow])
}

// Partition is where a file's rows belong.
type Partition struct {
	Key    string // map key of the open file
	Values []any  // Iceberg partition values, for the commit
	Path   string // partition path segment: "day=2024-05-01", or the Parquet template path
}

// Location is where a written slice went.
type Location struct {
	Path     string // the file the rows went into
	FirstRow int64  // row i of the slice sits at FirstRow + i
}

// FileInfo describes one closed file.
type FileInfo struct {
	Path      string
	Kind      Kind
	Partition Partition
	Rows      int64
	Bytes     int64
	// NaNs is the NaN values of each float column, by Iceberg field ID; nil without field IDs.
	NaNs map[int32]int64
}

// Position is one row to delete. PositionDelete kind only.
type Position struct {
	Path string // the data file
	Row  int64  // the row in it
}

// bufferRowGroups bounds the bytes a Writer buffers: row groups across its open files ≤ 4 × the
// row-group size. Open files have no limit: one per partition. A cap would roll files of a backfill
// spread over many partitions again and again: thousands of tiny files.
const bufferRowGroups = 4

// positionBytes is the memory one buffered Position takes: a string header and an int64. The path
// text is shared with the data file's Location.
const positionBytes = 24

// positionRecordRows: a position-delete file is written in records of at most this many rows, so a
// full buffer never becomes one record holding every path's text at once.
const positionRecordRows = 64 << 10

// FileWriter keeps one open Parquet file per partition for one file kind. One per file kind per
// engine Writer; used by that Writer's goroutine only.
type FileWriter struct {
	spec      Spec
	open      map[string]*openFile       // partition key → its open file
	positions map[string]*positionBuffer // PositionDelete kind: partition key → rows not written yet
	done      []FileInfo                 // closed files, returned by Close and Abort
	buffered  int64                      // bytes held (row groups, positions): kept under the cap
	// err is the first failure that lost rows already accepted (a file that failed to close, a
	// position buffer that failed to write). Every later call but Abort returns it, so a unit
	// can't commit without those rows.
	err error
}

type openFile struct {
	parquet  *parquetFile
	schema   *arrow.Schema // the schema this file was opened with
	info     FileInfo
	buffered int64 // file.Buffered() as last counted into FileWriter.buffered
}

// positionBuffer holds one partition's position deletes until they become a file.
type positionBuffer struct {
	partition Partition
	rows      []Position
}

// NewFileWriter returns a FileWriter for spec. A zero TargetSize becomes the kind's default (512 MB data,
// 64 MB deletes), a zero row-group size 128 MB.
func NewFileWriter(spec Spec) *FileWriter {
	if spec.TargetSize <= 0 {
		spec.TargetSize = DefaultDataTargetSize
		if spec.Kind != Data {
			spec.TargetSize = DefaultDeleteTargetSize
		}
	}
	if spec.Props.RowGroupBytes <= 0 {
		spec.Props.RowGroupBytes = defaultRowGroupBytes
	}
	return &FileWriter{spec: spec, open: map[string]*openFile{}, positions: map[string]*positionBuffer{}}
}

// Write groups record's rows by partition (Spec.Partitioner), fits each partition's rows to what
// its file stores (Spec.Project) and appends them to that partition's open file. It reports where
// every partition's rows went, in first-seen order. The caller keeps ownership of record.
func (w *FileWriter) Write(ctx context.Context, record arrow.RecordBatch) ([]Written, error) {
	parts, err := w.split(ctx, record)
	if err != nil {
		return nil, err
	}
	defer ReleaseSlices(parts)
	written := make([]Written, 0, len(parts))
	for _, part := range parts {
		location, err := w.writePart(ctx, part)
		if err != nil {
			return nil, err
		}
		written = append(written, Written{Location: location, Partition: part.Partition, Rows: part.Record.NumRows(), recordRows: part.Rows})
	}
	return written, nil
}

// split groups record's rows by partition, or keeps them whole without a Partitioner.
func (w *FileWriter) split(ctx context.Context, record arrow.RecordBatch) ([]Slice, error) {
	if w.spec.Partitioner != nil {
		return w.spec.Partitioner.Split(ctx, record)
	}
	if record.NumRows() == 0 {
		return nil, nil
	}
	record.Retain()
	return []Slice{{Record: record}}, nil
}

// writePart writes one partition's rows, fitted by Spec.Project.
func (w *FileWriter) writePart(ctx context.Context, part Slice) (Location, error) {
	record := part.Record
	if w.spec.Project != nil {
		projected, err := w.spec.Project(record)
		if err != nil {
			return Location{}, err
		}
		defer projected.Release()
		record = projected
	}
	return w.WriteTo(ctx, part.Partition, record)
}

// WriteTo appends record to the given partition's open file and reports where its first row went: for
// files whose partition the engine decides, such as equality deletes. A record always lands in one
// file: files roll between writes, never inside one. An empty record writes nothing. The caller keeps
// ownership of record.
func (w *FileWriter) WriteTo(ctx context.Context, partition Partition, record arrow.RecordBatch) (Location, error) {
	if w.spec.Kind == PositionDelete {
		return Location{}, errors.New("position deletes are written with WritePositions, sorted per file")
	}
	if w.err != nil {
		return Location{}, w.err
	}
	if record.NumRows() == 0 {
		return Location{}, nil
	}
	partitionFile := w.open[partition.Key]

	// 1. Schema rule, per open file. Same pointer → write. If the only differences are
	//    columns the file lacks or holds narrower, and they are all null in this slice → project
	//    the slice onto the file's schema (no value copied). Anything else → roll the file.
	if partitionFile != nil && record.Schema() != partitionFile.schema {
		if projected, ok := fitToFileSchema(record, partitionFile.schema); ok {
			defer projected.Release()
			record = projected
		} else {
			if err := w.closeFile(ctx, partitionFile); err != nil {
				return Location{}, err
			}
			partitionFile = nil
		}
	}

	// 2. Open a file: one per partition, no limit.
	if partitionFile == nil {
		var err error
		if partitionFile, err = w.newFile(ctx, partition, record.Schema()); err != nil {
			return Location{}, err
		}
	}

	// 3. Write. A failed write leaves the file unusable: it is dropped, with its rows.
	location := Location{Path: partitionFile.info.Path, FirstRow: partitionFile.parquet.Rows()}
	if err := partitionFile.parquet.Write(ctx, record); err != nil {
		w.dropFile(ctx, partitionFile)
		return Location{}, w.recordFailure(fmt.Errorf("failed to write %s file %s: %w", w.spec.Kind, partitionFile.info.Path, err))
	}
	w.recountBuffered(partitionFile)

	// 4. Roll at the target size; keep the buffers under this Writer's cap.
	if partitionFile.parquet.Size() >= w.spec.TargetSize {
		if err := w.closeFile(ctx, partitionFile); err != nil {
			return Location{}, err
		}
	}
	if err := w.keepUnderCap(); err != nil {
		return Location{}, err
	}
	return location, nil
}

// keepUnderCap flushes the largest buffered row groups until this Writer is back under its cap.
// TODO: also bound the open files. An open file keeps its column writers after a flush, and the cap
// counts none of that memory, so many partitions times many columns can run out of memory. Close
// the least recently written files when open files × columns pass a limit.
func (w *FileWriter) keepUnderCap() error {
	limit := bufferRowGroups * w.spec.Props.RowGroupBytes
	for w.buffered > limit {
		flushed, err := w.flushLargestRowGroup()
		if err != nil {
			return err
		}
		if !flushed {
			break
		}
	}
	return nil
}

// WritePositions buffers position deletes for the partition's delete file. Iceberg requires a
// position-delete file sorted by (file_path, pos), so rows are not written as they come: a buffer
// is sorted and written as one whole file. That happens when the buffer reaches the target size
// (counted in memory; the file is much smaller), when this FileWriter holds more than its buffer
// cap over all partitions (the largest buffer goes first), and on Close.
func (w *FileWriter) WritePositions(ctx context.Context, partition Partition, rows []Position) error {
	if w.spec.Kind != PositionDelete {
		return fmt.Errorf("positions can't be written to a %s file", w.spec.Kind)
	}
	if w.err != nil {
		return w.err
	}
	if len(rows) == 0 {
		return nil
	}
	buffer := w.positions[partition.Key]
	if buffer == nil {
		buffer = &positionBuffer{partition: partition}
		w.positions[partition.Key] = buffer
	}
	buffer.rows = append(buffer.rows, rows...)
	w.buffered += int64(len(rows)) * positionBytes
	if int64(len(buffer.rows))*positionBytes >= w.spec.TargetSize {
		if err := w.writeSorted(ctx, buffer); err != nil {
			return err
		}
	}
	for w.buffered > bufferRowGroups*w.spec.Props.RowGroupBytes && len(w.positions) > 0 {
		if err := w.writeSorted(ctx, w.largestPositions()); err != nil {
			return err
		}
	}
	return nil
}

// writeSorted writes one complete position-delete file: the buffer sorted by (Path, Row), written
// with spec.PositionSchema, and the file closed at once. The buffer leaves w.positions and
// w.buffered. A failure loses its positions, so it fails the FileWriter.
func (w *FileWriter) writeSorted(ctx context.Context, buffer *positionBuffer) error {
	delete(w.positions, buffer.partition.Key)
	w.buffered -= int64(len(buffer.rows)) * positionBytes
	rows := buffer.rows
	buffer.rows = nil
	if err := checkPositionSchema(w.spec.PositionSchema); err != nil {
		return w.recordFailure(err)
	}
	slices.SortFunc(rows, func(left, right Position) int {
		if order := strings.Compare(left.Path, right.Path); order != 0 {
			return order
		}
		return cmp.Compare(left.Row, right.Row)
	})

	file, err := w.newFile(ctx, buffer.partition, w.spec.PositionSchema)
	if err != nil {
		return w.recordFailure(err)
	}
	for start := 0; start < len(rows); start += positionRecordRows {
		record := positionRecord(w.spec.PositionSchema, rows[start:min(start+positionRecordRows, len(rows))])
		err := file.parquet.Write(ctx, record)
		record.Release()
		if err != nil {
			w.dropFile(ctx, file)
			return w.recordFailure(fmt.Errorf("failed to write %s file %s: %w", w.spec.Kind, file.info.Path, err))
		}
		w.recountBuffered(file)
		if err := w.keepUnderCap(); err != nil {
			w.dropFile(ctx, file)
			return err // keepUnderCap failed the FileWriter
		}
	}
	return w.closeFile(ctx, file)
}

func checkPositionSchema(positionSchema *arrow.Schema) error {
	if positionSchema == nil || positionSchema.NumFields() != 2 ||
		positionSchema.Field(0).Type.ID() != arrow.STRING || positionSchema.Field(1).Type.ID() != arrow.INT64 {
		return fmt.Errorf("position-delete schema must be (file_path string, pos int64), got %v", positionSchema)
	}
	return nil
}

func positionRecord(positionSchema *arrow.Schema, rows []Position) arrow.RecordBatch {
	builder := array.NewRecordBuilder(memory.DefaultAllocator, positionSchema)
	defer builder.Release()
	pathColumn := builder.Field(0).(*array.StringBuilder)
	posColumn := builder.Field(1).(*array.Int64Builder)
	var pathBytes int
	for _, position := range rows {
		pathBytes += len(position.Path)
	}
	pathColumn.Reserve(len(rows))
	pathColumn.ReserveData(pathBytes)
	posColumn.Reserve(len(rows))
	for _, position := range rows {
		pathColumn.Append(position.Path)
		posColumn.Append(position.Row)
	}
	return builder.NewRecordBatch()
}

// Flush closes and uploads the named open files early, so the TOAST resolver can read rows this
// Writer wrote. Locations already returned and position buffers stay valid.
func (w *FileWriter) Flush(ctx context.Context, paths []string) error {
	if w.err != nil {
		return w.err
	}
	if len(paths) == 0 {
		return nil
	}
	for _, key := range sortedKeys(w.open) {
		if file := w.open[key]; slices.Contains(paths, file.info.Path) {
			if err := w.closeFile(ctx, file); err != nil {
				return err
			}
		}
	}
	return nil
}

// Close writes every position buffer left (writeSorted), closes every open file (footers, uploads)
// and returns all files of this unit. On error the files still open stay for Abort.
func (w *FileWriter) Close(ctx context.Context) ([]FileInfo, error) {
	if w.err != nil {
		return nil, w.err
	}
	for _, key := range sortedKeys(w.positions) {
		if err := w.writeSorted(ctx, w.positions[key]); err != nil {
			return nil, err
		}
	}
	for _, key := range sortedKeys(w.open) {
		if err := w.closeFile(ctx, w.open[key]); err != nil {
			return nil, err
		}
	}
	return slices.Clone(w.done), nil
}

// Abort drops open files (their outputs are aborted) and position buffers. It deletes no closed
// file; it returns them and the engine decides: Iceberg keeps them (uploaded), Parquet deletes them
// (still local). It runs after a cancel too.
func (w *FileWriter) Abort(ctx context.Context) []FileInfo {
	ctx = context.WithoutCancel(ctx)
	for _, key := range sortedKeys(w.open) {
		w.open[key].parquet.Abort(ctx)
	}
	clear(w.open)
	clear(w.positions)
	w.buffered = 0
	return slices.Clone(w.done)
}

// newFile opens the partition's file with fileSchema: spec.NewOutput, then createFile.
func (w *FileWriter) newFile(ctx context.Context, partition Partition, fileSchema *arrow.Schema) (*openFile, error) {
	if w.spec.NewOutput == nil {
		return nil, errors.New("file writer spec has no NewOutput")
	}
	path, output, err := w.spec.NewOutput(ctx, partition, w.spec.Kind)
	if err != nil {
		return nil, fmt.Errorf("failed to open a %s file for partition %q: %w", w.spec.Kind, partition.Key, err)
	}
	created, err := createFile(output, fileSchema, w.spec.Props)
	if err != nil {
		output.Abort(context.WithoutCancel(ctx))
		return nil, fmt.Errorf("failed to start %s file %s: %w", w.spec.Kind, path, err)
	}
	file := &openFile{parquet: created, schema: fileSchema, info: FileInfo{Path: path, Kind: w.spec.Kind, Partition: partition}}
	w.open[partition.Key] = file
	return file, nil
}

// closeFile writes the footer, closes the output and moves the file's info to done. A file with no
// rows is dropped instead: an empty file is neither uploaded nor listed.
func (w *FileWriter) closeFile(ctx context.Context, file *openFile) error {
	w.untrack(file)
	rows := file.parquet.Rows()
	if rows == 0 {
		file.parquet.Abort(context.WithoutCancel(ctx))
		return nil
	}
	size, err := file.parquet.Close(ctx)
	if err != nil { // the file's rows are lost
		return w.recordFailure(fmt.Errorf("failed to close %s file %s: %w", w.spec.Kind, file.info.Path, err))
	}
	file.info.Rows, file.info.Bytes, file.info.NaNs = rows, size, file.parquet.NaNCounts()
	w.done = append(w.done, file.info)
	return nil
}

// dropFile aborts a file that failed half way, so no later call finds it open.
func (w *FileWriter) dropFile(ctx context.Context, file *openFile) {
	w.untrack(file)
	file.parquet.Abort(context.WithoutCancel(ctx))
}

// untrack takes file out of the open files and its bytes out of the count.
func (w *FileWriter) untrack(file *openFile) {
	if w.open[file.info.Partition.Key] == file {
		delete(w.open, file.info.Partition.Key)
	}
	w.buffered -= file.buffered
	file.buffered = 0
}

// recountBuffered brings file's share of w.buffered up to date.
func (w *FileWriter) recountBuffered(file *openFile) {
	buffered := file.parquet.Buffered()
	w.buffered += buffered - file.buffered
	file.buffered = buffered
}

// flushLargestRowGroup closes the largest buffered row group; false when none holds bytes.
func (w *FileWriter) flushLargestRowGroup() (bool, error) {
	var largest *openFile
	for _, key := range sortedKeys(w.open) {
		if file := w.open[key]; file.buffered > 0 && (largest == nil || file.buffered > largest.buffered) {
			largest = file
		}
	}
	if largest == nil {
		return false, nil
	}
	if err := largest.parquet.FlushRowGroup(); err != nil { // the file can't close any more
		return false, w.recordFailure(fmt.Errorf("failed to flush a row group of %s file %s: %w", w.spec.Kind, largest.info.Path, err))
	}
	w.recountBuffered(largest)
	return true, nil
}

// largestPositions is the partition buffer holding the most positions.
func (w *FileWriter) largestPositions() *positionBuffer {
	var largest *positionBuffer
	for _, key := range sortedKeys(w.positions) {
		if buffer := w.positions[key]; largest == nil || len(buffer.rows) > len(largest.rows) {
			largest = buffer
		}
	}
	return largest
}

// recordFailure records the first failure that lost accepted rows and returns err.
func (w *FileWriter) recordFailure(err error) error {
	if w.err == nil {
		w.err = err
	}
	return err
}

// sortedKeys gives map walks a fixed order, so files close and flush the same way on every run.
func sortedKeys[V any](byKey map[string]V) []string {
	return slices.Sorted(maps.Keys(byKey))
}

// Slice is the rows of one partition of a record.
type Slice struct {
	Partition Partition
	Record    arrow.RecordBatch // the partition's rows in source order; shares the record's schema
	Rows      []int32           // the record row of each slice row; nil when Rec is the whole record
}

// Row is the record row of slice row sliceRow.
func (s Slice) Row(sliceRow int) int {
	if s.Rows == nil {
		return sliceRow
	}
	return int(s.Rows[sliceRow])
}

// RowKeys is an engine's partition rule over one record's rows: the only part of a split that
// differs between engines.
type RowKeys interface {
	// Key appends row's partition key to buffer, or reports that row is in the previous row's
	// partition (same; nothing appended), a cheap check before a key is built. Split calls it
	// for rows 0, 1, 2… in order; row 0 is never the same.
	Key(buffer []byte, row int) (key []byte, same bool)
	// Partition describes the partition of row, whose key is key: once per partition.
	Partition(row int, key string) (Partition, error)
}

// Split groups record's rows by partition: partitions in first-seen order, rows in source order.
// One partition → record itself. Every partition one contiguous run → a zero-copy slice of record
// each. Otherwise the rows are copied once, ordered by partition, and each partition is a slice
// of that copy. Slices may share buffers: a FileWriter encodes a slice at once and keeps no
// reference to it. The caller releases every slice (ReleaseSlices). No rows → no slice.
func Split(ctx context.Context, record arrow.RecordBatch, keys RowKeys) ([]Slice, error) {
	rowCount := int(record.NumRows())
	if rowCount == 0 {
		return nil, nil
	}
	var (
		parts            []Partition
		partitionOfRow   []int32 // each row's partition; made when a second partition appears
		index            = map[string]int32{}
		key              []byte
		currentPartition int32
	)
	for row := range rowCount {
		var same bool
		key, same = keys.Key(key[:0], row)
		if !same || len(parts) == 0 {
			partitionIndex, ok := index[string(key)]
			if !ok {
				keyText := string(key)
				part, err := keys.Partition(row, keyText)
				if err != nil {
					return nil, err
				}
				partitionIndex = int32(len(parts)) //nolint:gosec // fewer partitions than rows, and rows < 2^31
				index[keyText] = partitionIndex
				parts = append(parts, part)
				if partitionIndex == 1 {
					partitionOfRow = make([]int32, rowCount) // the rows so far are all in partition 0
				}
			}
			currentPartition = partitionIndex
		}
		if partitionOfRow != nil {
			partitionOfRow[row] = currentPartition
		}
	}
	if partitionOfRow == nil {
		record.Retain()
		return []Slice{{Partition: parts[0], Record: record}}, nil
	}
	return splitRows(ctx, record, parts, partitionOfRow)
}

// splitRows makes one slice per partition from each row's partition: slices of record when every
// partition is one contiguous run, else slices of one copy of record ordered by partition.
func splitRows(ctx context.Context, record arrow.RecordBatch, parts []Partition, partitionOfRow []int32) ([]Slice, error) {
	// A counting sort: rows ordered by partition, source order kept within each.
	start := make([]int, len(parts)+1)
	runs := 1
	for row, partitionIndex := range partitionOfRow {
		start[partitionIndex+1]++
		if row > 0 && partitionIndex != partitionOfRow[row-1] {
			runs++
		}
	}
	for partitionIndex := range parts {
		start[partitionIndex+1] += start[partitionIndex]
	}
	order := make([]int32, len(partitionOfRow))
	next := slices.Clone(start[:len(parts)])
	for row, partitionIndex := range partitionOfRow {
		order[next[partitionIndex]] = int32(row)
		next[partitionIndex]++
	}
	source := record // every partition one run: order is 0, 1, 2…, so record is already in place
	if runs > len(parts) {
		taken, err := takeRows(ctx, record, order)
		if err != nil {
			return nil, err
		}
		defer taken.Release() // each slice holds its own reference
		source = taken
	}
	partitionSlices := make([]Slice, len(parts))
	for partitionIndex, part := range parts {
		firstRow, endRow := start[partitionIndex], start[partitionIndex+1]
		partitionSlices[partitionIndex] = Slice{Partition: part, Record: source.NewSlice(int64(firstRow), int64(endRow)), Rows: order[firstRow:endRow]}
	}
	return partitionSlices, nil
}

// takeRows copies the given rows of record into a new record, one column at a time. Not compute.Take
// on the record: that copies columns on GOMAXPROCS goroutines, and Writers already run in parallel.
func takeRows(ctx context.Context, record arrow.RecordBatch, rows []int32) (arrow.RecordBatch, error) {
	// The indices wrap the Go slice: no copy, and the slice stays valid after the array is gone.
	indices := array.NewInt32Data(array.NewData(arrow.PrimitiveTypes.Int32, len(rows),
		[]*memory.Buffer{nil, memory.NewBufferBytes(arrow.Int32Traits.CastToBytes(rows))}, nil, 0, 0))
	defer indices.Release()
	columns := make([]arrow.Array, record.NumCols())
	defer func() {
		for _, column := range columns { // the record holds its own references
			if column != nil {
				column.Release()
			}
		}
	}()
	for columnIndex := range columns {
		takenColumn, err := compute.TakeArray(ctx, record.Column(columnIndex), indices)
		if err != nil {
			return nil, fmt.Errorf("failed to take the rows of column %q: %w", record.ColumnName(columnIndex), err)
		}
		columns[columnIndex] = takenColumn
	}
	return array.NewRecordBatch(record.Schema(), columns, int64(len(rows))), nil
}

// ReleaseSlices releases the record of every slice.
func ReleaseSlices(parts []Slice) {
	for _, slice := range parts {
		if slice.Record != nil {
			slice.Record.Release()
		}
	}
}

// fitToFileSchema fits a slice onto an open file's schema, when that loses nothing. It is the file's
// schema fit, shared by both engines; records need no fit to the table, because convert builds
// them with a schema the table published.
//
//   - A column the file lacks must be all null in the slice: it is dropped.
//   - A column the file holds as a different field (narrower type, other nullability, other field
//     ID) must be all null in the slice and nullable in the file: it is replaced by a null array of
//     the file's type.
//   - Every other column is taken as it is, no value copied.
//
// ok is false when the slice has values the file can't hold, or lacks a column the file has: the
// caller rolls the file. projected carries the file's schema pointer; the caller releases it.
func fitToFileSchema(record arrow.RecordBatch, file *arrow.Schema) (projected arrow.RecordBatch, ok bool) {
	recordSchema := record.Schema()
	rows := record.NumRows()
	for columnIndex, field := range recordSchema.Fields() {
		if !file.HasField(field.Name) && int64(record.Column(columnIndex).NullN()) != rows {
			return nil, false
		}
	}

	columns := make([]arrow.Array, file.NumFields())
	var nulls []arrow.Array // arrays made here: NewRecordBatch retains them, so they're released after
	defer func() {
		for _, nullArray := range nulls {
			nullArray.Release()
		}
	}()
	for columnIndex, want := range file.Fields() {
		indices := recordSchema.FieldIndices(want.Name)
		if len(indices) != 1 {
			return nil, false
		}
		column := record.Column(indices[0])
		if recordSchema.Field(indices[0]).Equal(want) {
			columns[columnIndex] = column
			continue
		}
		if !want.Nullable || int64(column.NullN()) != rows {
			return nil, false
		}
		null := array.MakeArrayOfNull(memory.DefaultAllocator, want.Type, int(rows))
		nulls = append(nulls, null)
		columns[columnIndex] = null
	}
	return array.NewRecordBatch(file, columns, rows), true
}
