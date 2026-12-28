package filewriter

import (
	"context"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var keySchema = arrow.NewSchema([]arrow.Field{idField}, nil)

func equalitySpec(outputs *store) Spec {
	return Spec{Kind: EqualityDelete, Props: IcebergFileProperties(), NewOutput: outputs.newOutput, KeySchema: keySchema}
}

// filesOfKind is the closed files of kind, in close order.
func filesOfKind(files []FileInfo, kind Kind) []FileInfo {
	var matching []FileInfo
	for _, file := range files {
		if file.Kind == kind {
			matching = append(matching, file)
		}
	}
	return matching
}

func TestNewFilesChecksSpecs(t *testing.T) {
	outputs := newStore()
	_, err := NewFiles(equalitySpec(outputs))
	require.ErrorContains(t, err, "spec for data files")
	_, err = NewFiles(dataSpec(outputs), dataSpec(outputs))
	require.ErrorContains(t, err, "two specs")
	_, err = NewFiles(dataSpec(outputs), Spec{Kind: EqualityDelete, NewOutput: outputs.newOutput})
	require.ErrorContains(t, err, "key schema")
	_, err = NewFiles(dataSpec(outputs), Spec{Kind: PositionDelete, NewOutput: outputs.newOutput})
	require.ErrorContains(t, err, "position-delete schema")

	files, err := NewFiles(dataSpec(outputs))
	require.NoError(t, err)
	assert.True(t, files.Writes(Data))
	assert.False(t, files.Writes(EqualityDelete))
	assert.False(t, files.Writes(PositionDelete))
	ctx := context.Background()
	require.NoError(t, files.WriteEqualityDeletes(ctx, nil), "nothing to delete needs no file kind")
	require.ErrorContains(t, files.WriteEqualityDeletes(ctx, []DeleteKey{{Key: "a"}}), "writes none")
	require.ErrorContains(t, files.WritePositionDeletes(ctx, []DeletePosition{{Position: Position{Path: "a"}}}), "writes none")
}

// Equality deletes are grouped by partition, in first-seen order, keys in order within each.
func TestFilesEqualityDeletesPerPartition(t *testing.T) {
	ctx := context.Background()
	outputs := newStore()
	files, err := NewFiles(dataSpec(outputs), equalitySpec(outputs))
	require.NoError(t, err)
	partition1, partition2 := Partition{Key: "p1", Path: "p1"}, Partition{Key: "p2", Path: "p2"}
	require.NoError(t, files.WriteEqualityDeletes(ctx, []DeleteKey{
		{Partition: partition2, Key: "a"}, {Partition: partition1, Key: "b"}, {Partition: partition2, Key: "c"},
	}))
	closed, err := files.Close(ctx)
	require.NoError(t, err)
	deletes := filesOfKind(closed, EqualityDelete)
	require.Len(t, deletes, 2)
	byPartition := map[string][]string{}
	for _, file := range deletes {
		byPartition[file.Partition.Key] = stringsOf(t, readFile(t, outputs, file.Path), "_olake_id")
	}
	assert.Equal(t, map[string][]string{"p1": {"b"}, "p2": {"a", "c"}}, byPartition)
}

// Position deletes get one file per partition, or one per data file with FilePerDataFile; the
// partition values stay those of the delete.
func TestFilesPositionDeletesGrouping(t *testing.T) {
	ctx := context.Background()
	partition := Partition{Key: "p", Path: "p", Values: []any{int32(7)}}
	deletes := []DeletePosition{
		{Partition: partition, Position: Position{Path: "data/f-2", Row: 4}},
		{Partition: partition, Position: Position{Path: "data/f-1", Row: 9}},
		{Partition: partition, Position: Position{Path: "data/f-2", Row: 1}},
	}
	for _, perDataFile := range []bool{false, true} {
		outputs := newStore()
		position := positionSpec(outputs)
		position.FilePerDataFile = perDataFile
		files, err := NewFiles(dataSpec(outputs), position)
		require.NoError(t, err)
		require.NoError(t, files.WritePositionDeletes(ctx, deletes))
		closed, err := files.Close(ctx)
		require.NoError(t, err)
		written := filesOfKind(closed, PositionDelete)
		got := map[string][]Position{}
		for _, file := range written {
			assert.Equal(t, partition.Values, file.Partition.Values)
			got[file.Partition.Key] = readPositions(t, outputs, file.Path)
		}
		if perDataFile {
			assert.Equal(t, map[string][]Position{
				"data/f-1": {{Path: "data/f-1", Row: 9}},
				"data/f-2": {{Path: "data/f-2", Row: 1}, {Path: "data/f-2", Row: 4}},
			}, got)
		} else {
			assert.Equal(t, map[string][]Position{
				"p": {{Path: "data/f-1", Row: 9}, {Path: "data/f-2", Row: 1}, {Path: "data/f-2", Row: 4}},
			}, got)
		}
	}
}

// Close returns every kind's files, data first; Abort drops what is open and lists what closed.
func TestFilesCloseAndAbort(t *testing.T) {
	ctx := context.Background()
	outputs := newStore()
	files, err := NewFiles(dataSpec(outputs), equalitySpec(outputs), positionSpec(outputs))
	require.NoError(t, err)
	record := testRecord(t, schemaV1, 0, 3, false)
	defer record.Release()
	_, err = files.Write(ctx, record)
	require.NoError(t, err)
	require.NoError(t, files.WriteEqualityDeletes(ctx, []DeleteKey{{Key: "a"}}))
	require.NoError(t, files.WritePositionDeletes(ctx, []DeletePosition{{Position: Position{Path: "f", Row: 1}}}))
	closed, err := files.Close(ctx)
	require.NoError(t, err)
	require.Len(t, closed, 3)
	assert.Equal(t, Data, closed[0].Kind)

	failingOutputs := newStore()
	failingOutputs.closeErr = errInjected
	failing, err := NewFiles(dataSpec(failingOutputs))
	require.NoError(t, err)
	_, err = failing.Write(ctx, record)
	require.NoError(t, err)
	_, err = failing.Close(ctx)
	require.ErrorIs(t, err, errInjected)
	assert.Empty(t, failing.Abort(ctx), "the file that failed to close is not listed")
}
