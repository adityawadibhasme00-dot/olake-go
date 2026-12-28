package filewriter

import (
	"context"
	"errors"
	"fmt"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/memory"
)

// DeleteKey deletes every row with Key, in Partition's equality-delete file.
type DeleteKey struct {
	Partition Partition
	Key       string
}

// DeletePosition deletes row Row of data file Path, in Partition's position-delete file.
type DeletePosition struct {
	Partition Partition
	Position
}

// Files is every file of one engine Writer: one FileWriter per file kind the unit writes. The
// engine hands it rows and deletes with their partition; Files groups them by partition, builds
// the delete records and keeps the files. Used by that Writer's goroutine only.
type Files struct {
	data, equality, position *FileWriter // nil: the unit writes no file of that kind
}

// NewFiles returns the files of one unit, one spec per kind it writes. A unit always writes data.
func NewFiles(specs ...Spec) (*Files, error) {
	files := &Files{}
	for _, spec := range specs {
		slot := files.writerOf(spec.Kind)
		if slot == nil {
			return nil, fmt.Errorf("unknown file kind %s", spec.Kind)
		}
		if *slot != nil {
			return nil, fmt.Errorf("two specs for %s files", spec.Kind)
		}
		switch {
		case spec.Kind == EqualityDelete && !isKeySchema(spec.KeySchema):
			return nil, fmt.Errorf("equality-delete key schema must be one string column, got %v", spec.KeySchema)
		case spec.Kind == PositionDelete:
			if err := checkPositionSchema(spec.PositionSchema); err != nil {
				return nil, err
			}
		}
		*slot = NewFileWriter(spec)
	}
	if files.data == nil {
		return nil, errors.New("a unit needs a spec for data files")
	}
	return files, nil
}

// writerOf is the slot of a kind's FileWriter; nil for an unknown kind.
func (f *Files) writerOf(kind Kind) **FileWriter {
	switch kind {
	case Data:
		return &f.data
	case EqualityDelete:
		return &f.equality
	case PositionDelete:
		return &f.position
	}
	return nil
}

// Writes reports whether the unit writes files of kind.
func (f *Files) Writes(kind Kind) bool {
	slot := f.writerOf(kind)
	return slot != nil && *slot != nil
}

// Write writes a record's data rows, split by partition, and reports where every row went. The
// caller keeps ownership of record.
func (f *Files) Write(ctx context.Context, record arrow.RecordBatch) ([]Written, error) {
	return f.data.Write(ctx, record)
}

// WriteEqualityDeletes writes one record per partition, partitions in first-seen order: the keys
// in Spec.KeySchema's column.
func (f *Files) WriteEqualityDeletes(ctx context.Context, deletes []DeleteKey) error {
	if len(deletes) == 0 {
		return nil
	}
	if f.equality == nil {
		return errors.New("equality deletes for a unit that writes none")
	}
	order, keys := groupByPartition(deletes, func(deleteKey DeleteKey) (Partition, string) {
		return deleteKey.Partition, deleteKey.Key
	})
	for _, partition := range order {
		record := keyRecord(f.equality.spec.KeySchema, keys[partition.Key])
		_, err := f.equality.WriteTo(ctx, partition, record)
		record.Release()
		if err != nil {
			return err
		}
	}
	return nil
}

// WritePositionDeletes buffers position deletes per partition, partitions in first-seen order;
// with Spec.FilePerDataFile, per data file instead.
func (f *Files) WritePositionDeletes(ctx context.Context, deletes []DeletePosition) error {
	if len(deletes) == 0 {
		return nil
	}
	if f.position == nil {
		return errors.New("position deletes for a unit that writes none")
	}
	perDataFile := f.position.spec.FilePerDataFile
	order, positions := groupByPartition(deletes, func(positionDelete DeletePosition) (Partition, Position) {
		if perDataFile {
			positionDelete.Partition.Key = positionDelete.Path
		}
		return positionDelete.Partition, positionDelete.Position
	})
	for _, partition := range order {
		if err := f.position.WritePositions(ctx, partition, positions[partition.Key]); err != nil {
			return err
		}
	}
	return nil
}

// Flush closes and uploads the named data files early: see FileWriter.Flush.
func (f *Files) Flush(ctx context.Context, paths []string) error {
	return f.data.Flush(ctx, paths)
}

// Close closes every file, data first, and returns them all. On error the files still open stay
// for Abort.
func (f *Files) Close(ctx context.Context) ([]FileInfo, error) {
	var allFiles []FileInfo
	for _, writer := range f.writers() {
		files, err := writer.Close(ctx)
		if err != nil {
			return nil, err
		}
		allFiles = append(allFiles, files...)
	}
	return allFiles, nil
}

// Abort drops every open file and buffer and returns the files already closed: see
// FileWriter.Abort.
func (f *Files) Abort(ctx context.Context) []FileInfo {
	var closed []FileInfo
	for _, writer := range f.writers() {
		closed = append(closed, writer.Abort(ctx)...)
	}
	return closed
}

// writers is every FileWriter of the unit, data first.
func (f *Files) writers() []*FileWriter {
	writers := make([]*FileWriter, 0, 3)
	for _, writer := range []*FileWriter{f.data, f.equality, f.position} {
		if writer != nil {
			writers = append(writers, writer)
		}
	}
	return writers
}

// groupByPartition groups items by partition key, partitions in first-seen order and items in
// order within each.
func groupByPartition[T, V any](items []T, partitionOf func(T) (Partition, V)) ([]Partition, map[string][]V) {
	var order []Partition
	grouped := map[string][]V{}
	for _, item := range items {
		partition, value := partitionOf(item)
		if _, ok := grouped[partition.Key]; !ok {
			order = append(order, partition)
		}
		grouped[partition.Key] = append(grouped[partition.Key], value)
	}
	return order, grouped
}

func isKeySchema(schema *arrow.Schema) bool {
	return schema != nil && schema.NumFields() == 1 && schema.Field(0).Type.ID() == arrow.STRING
}

// keyRecord is an equality-delete record: keys in schema's one string column.
func keyRecord(schema *arrow.Schema, keys []string) arrow.RecordBatch {
	builder := array.NewStringBuilder(memory.DefaultAllocator)
	defer builder.Release()
	builder.AppendValues(keys, nil)
	column := builder.NewArray()
	defer column.Release()
	return array.NewRecordBatch(schema, []arrow.Array{column}, int64(len(keys)))
}
