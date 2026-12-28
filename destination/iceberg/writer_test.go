package iceberg

import (
	"context"
	"encoding/json"
	"slices"
	"sync"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	protobuf "google.golang.org/protobuf/proto"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
	"github.com/datazip-inc/olake/types"
)

const (
	closeSession = "CLOSE_SESSION"
	getOrCreate  = "GET_OR_CREATE_TABLE"
	commitCall   = "REGISTER_AND_COMMIT"
	dvCall       = "DELETION_VECTORS"
	filePath     = "FILEPATH"
)

// committedFile is one FileMetadata of a commit, read back from what Java stored.
func committedFile(t *testing.T, java *fakeJava, file *proto.ArrowPayload_FileMetadata) (arrow.Table, map[string]string) {
	t.Helper()
	data, ok := java.stored()[file.GetFilePath()]
	require.True(t, ok, "%s was uploaded", file.GetFilePath())
	return readParquet(t, data)
}

// filesOf lists a commit's files of one type.
func filesOf(commit *proto.ArrowPayload_Metadata, fileType string) []*proto.ArrowPayload_FileMetadata {
	var files []*proto.ArrowPayload_FileMetadata
	for _, file := range commit.GetFileMetadata() {
		if file.GetFileType() == fileType {
			files = append(files, file)
		}
	}
	return files
}

func TestWriterBackfillCommit(t *testing.T) {
	java := newFakeJava()
	java.description.PartitionFields = []*proto.PartitionSpecField{{SourceColumn: "s", SourceId: 5, Transform: "identity", FieldId: 1000, Name: "s"}}
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))

	writer, state := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	assert.Empty(t, state.FullRefreshCommittedIDs)
	ctx := context.Background()
	record := recordOf(t, table.Schema(),
		testRow{constants.OlakeID: "a", constants.OpType: "r", "n": 1, "s": "x"},
		testRow{constants.OlakeID: "b", constants.OpType: "c", "n": 2, "s": "y"},
		testRow{constants.OlakeID: "c", constants.OpType: "r", "n": 3, "s": "x"},
	)
	require.NoError(t, writer.Write(ctx, record))
	require.NoError(t, writer.Commit(ctx, nil))

	// The unit's session opened without upsert (a backfill), committed once, then closed.
	assert.Equal(t, []string{"db-t", "backfill-1"}, java.callsOf(getOrCreate))
	assert.False(t, java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)[1].GetUpsert())
	assert.Equal(t, []string{"db-t", "backfill-1"}, java.callsOf(closeSession))
	commits := java.commits()
	require.Len(t, commits, 1)
	commit := commits[0]
	assert.Equal(t, "backfill-1", commit.GetThreadId())
	assert.Nil(t, commit.BaseSnapshotId, "equality mode commits without a base")
	assert.Empty(t, commit.GetPayload())

	// One data file per partition, each in its partition's directory, with its values.
	data := filesOf(commit, "data")
	require.Len(t, data, 2)
	byPartition := map[string]*proto.ArrowPayload_FileMetadata{}
	for _, file := range data {
		require.Len(t, file.GetPartitionValues(), 1)
		byPartition[file.GetPartitionValues()[0].GetStringValue()] = file
	}
	assert.Equal(t, int64(2), byPartition["x"].GetRecordCount())
	assert.Contains(t, byPartition["x"].GetFilePath(), "/data/s=x/")
	assert.Equal(t, int64(1), byPartition["y"].GetRecordCount())

	rows, keyValues := committedFile(t, java, byPartition["x"])
	assert.Equal(t, []string{"a", "c"}, columnStrings(t, rows, constants.OlakeID))
	assert.Contains(t, keyValues["iceberg.schema"], `"identifier-field-ids":[1]`)
	rows, _ = committedFile(t, java, byPartition["y"])
	assert.Equal(t, []string{"c"}, columnStrings(t, rows, constants.OpType))

	// Every file went up whole, once, on the unit's session.
	uploads := java.uploads()
	require.NotEmpty(t, uploads)
	for _, upload := range uploads {
		assert.Equal(t, "backfill-1", upload.GetMetadata().GetThreadId())
		assert.Contains(t, java.stored(), upload.GetMetadata().GetFileUpload().GetFilePath())
	}
}

// A position-mode table: the backfill's rows reach the row index; a CDC unit's update deletes the
// committed copy with a position delete that names its data file, and commits with the index
// checkpoint as base and the unit's state.
func TestWriterPositionDeletes(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypePosition))
	ctx := context.Background()

	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:r:1", "b:r:2")))
	require.NoError(t, writer.Commit(ctx, nil))
	backfill := java.commits()[0]
	require.NotNil(t, backfill.BaseSnapshotId, "index modes commit with a base")
	assert.Equal(t, int64(0), backfill.GetBaseSnapshotId())
	checkpoint, err := table.index.LastCommittedSnapshot()
	require.NoError(t, err)
	assert.Equal(t, int64(1), checkpoint, "the index moved to the commit's snapshot")
	dataPath := filesOf(backfill, "data")[0].GetFilePath()

	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
	assert.True(t, java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)[2].GetUpsert())
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "b:u:20", "z:d:0")))
	state := cdcState(false, "1")
	require.NoError(t, writer.Commit(ctx, state))

	commit := java.commits()[1]
	require.NotNil(t, commit.BaseSnapshotId)
	assert.Equal(t, int64(1), commit.GetBaseSnapshotId())
	assert.JSONEq(t, stateJSON(t, *state), commit.GetPayload())
	positionDeletes := filesOf(commit, "positionalDelete")
	require.Len(t, positionDeletes, 1)
	assert.Equal(t, int64(1), positionDeletes[0].GetRecordCount())
	rows, keyValues := committedFile(t, java, positionDeletes[0])
	assert.Equal(t, []string{dataPath}, columnStrings(t, rows, "file_path"))
	assert.Equal(t, []string{"1"}, columnStrings(t, rows, "pos"))
	assert.Contains(t, keyValues["iceberg.schema"], `"file_path"`)
	require.Len(t, filesOf(commit, "data"), 1)
	assert.Empty(t, filesOf(commit, "equalityDelete"))

	checkpoint, err = table.index.LastCommittedSnapshot()
	require.NoError(t, err)
	assert.Equal(t, int64(2), checkpoint)
	location, ok, err := table.index.Lookup("b")
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, filesOf(commit, "data")[0].GetFilePath(), location.FilePath, "the index points at the new copy")
}

// Equality mode: a key the table may hold gets an equality delete; a key this unit wrote earlier
// gets a position delete of its own row instead.
func TestWriterEqualityDeletes(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()
	java.state = stateJSON(t, types.MetadataState{DedupInserts: new(false)})

	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:u:1", "b:d:2")))
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:u:10", "c:c:3"))) // a again: this unit's own copy
	require.NoError(t, writer.Commit(ctx, cdcState(false, "9")))

	commit := java.commits()[0]
	assert.Nil(t, commit.BaseSnapshotId)
	data := filesOf(commit, "data")
	require.Len(t, data, 1)
	assert.Equal(t, int64(4), data[0].GetRecordCount())
	equalityDeletes := filesOf(commit, "equalityDelete")
	require.Len(t, equalityDeletes, 1)
	rows, keyValues := committedFile(t, java, equalityDeletes[0])
	assert.Equal(t, []string{"a", "b"}, columnStrings(t, rows, constants.OlakeID), "c is an insert: window closed")
	assert.Equal(t, "equality", keyValues["delete-type"])
	assert.Equal(t, "1", keyValues["delete-field-ids"])
	positionDeletes := filesOf(commit, "positionalDelete")
	require.Len(t, positionDeletes, 1)
	rows, _ = committedFile(t, java, positionDeletes[0])
	assert.Equal(t, []string{"0"}, columnStrings(t, rows, "pos"), "a's first copy, row 0 of this unit's file")
}

// One unit changes two keys twice, with a new data file in between, so its deletes hit two data
// files of one partition: equality mode writes a delete file per data file, position mode one per
// partition, deletion-vector mode a vector per data file.
func TestWriterPositionDeleteGranularity(t *testing.T) {
	for mode, perDataFile := range map[types.UpdateType]bool{
		types.UpdateTypeEquality: true, types.UpdateTypePosition: false, types.UpdateTypeDeletionVector: true,
	} {
		t.Run(string(mode), func(t *testing.T) {
			java := newFakeJava()
			if mode == types.UpdateTypeDeletionVector {
				java.description.FormatVersion = 3
			}
			table := openFake(t, fakeDestination(t, java), fakeSettings(mode))
			ctx := context.Background()
			writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
			require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:u:1")))
			first, _, err := writer.earlier("a", false)
			require.NoError(t, err)
			require.NoError(t, writer.files.Flush(ctx, []string{first.location.FilePath}))
			require.NoError(t, writer.Write(ctx, fakeRows(t, table, "b:u:2")))
			require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:u:10", "b:u:20")))
			require.NoError(t, writer.Commit(ctx, cdcState(false, "9")))

			commit := java.commits()[0]
			var data []string
			for _, file := range filesOf(commit, "data") {
				data = append(data, file.GetFilePath())
			}
			slices.Sort(data)
			require.Len(t, data, 2)
			var deletes [][]string // the data files each delete file, or vector, points at
			for _, file := range filesOf(commit, "positionalDelete") {
				rows, _ := committedFile(t, java, file)
				deletes = append(deletes, columnStrings(t, rows, "file_path"))
			}
			for _, request := range java.arrow {
				for _, entry := range request.GetMetadata().GetDeletionVectors().GetEntries() {
					deletes = append(deletes, []string{entry.GetDataFilePath()})
				}
			}
			want := [][]string{data}
			if perDataFile {
				want = [][]string{{data[0]}, {data[1]}}
			}
			assert.ElementsMatch(t, want, deletes)
		})
	}
}

// The insert window: open, a c of a key the table holds replaces it; an unmatched update is
// stored as an insert when the stream asks for it.
func TestWriterOpPatching(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	settings := fakeSettings(types.UpdateTypePosition)
	settings.UnmatchedUpdateAsInsert = true
	table := openFake(t, engine, settings)
	ctx := context.Background()

	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:r:1")))
	require.NoError(t, writer.Commit(ctx, nil))

	writer, state := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
	assert.Nil(t, state.DedupInserts, "no window state yet: open")
	assert.True(t, writer.rules.insertWindowOpen)
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:c:2", "u:u:3")))
	require.NoError(t, writer.Commit(ctx, cdcState(false, "1")))

	commit := java.commits()[1]
	rows, _ := committedFile(t, java, filesOf(commit, "data")[0])
	assert.Equal(t, []string{"a", "u"}, columnStrings(t, rows, constants.OlakeID))
	assert.Equal(t, []string{"c", "c"}, columnStrings(t, rows, constants.OpType), "the unmatched u is stored as c")
	require.Len(t, filesOf(commit, "positionalDelete"), 1, "a's backfilled copy is deleted")

	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-2"})
	assert.False(t, writer.rules.insertWindowOpen, "the last unit closed the window")
	require.NoError(t, writer.Abort(ctx))
}

func TestWriterDeletionVectors(t *testing.T) {
	java := newFakeJava()
	java.description.FormatVersion = 3
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeDeletionVector))
	ctx := context.Background()

	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:r:1", "b:r:2", "c:r:3")))
	require.NoError(t, writer.Commit(ctx, nil))
	dataPath := filesOf(java.commits()[0], "data")[0].GetFilePath()

	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "c:d:3", "a:u:10")))
	assert.Empty(t, java.callsOf(dvCall), "positions wait for the batch size or the commit")
	require.NoError(t, writer.Commit(ctx, cdcState(false, "1")))

	assert.Equal(t, []string{"cdc-1"}, java.callsOf(dvCall))
	var batch *proto.ArrowPayload_DeletionVectorBatch
	for _, request := range java.arrow {
		if request.GetType() == proto.ArrowPayload_DELETION_VECTORS {
			batch = request.GetMetadata().GetDeletionVectors()
		}
	}
	require.Len(t, batch.GetEntries(), 1)
	assert.Equal(t, dataPath, batch.GetEntries()[0].GetDataFilePath())
	assert.Equal(t, []int64{2, 0}, batch.GetEntries()[0].GetPositions())
	commit := java.commits()[1]
	assert.Empty(t, filesOf(commit, "positionalDelete"))
	assert.Empty(t, filesOf(commit, "equalityDelete"))
	assert.Equal(t, int64(1), commit.GetBaseSnapshotId())

	// A unit whose only change is deletion vectors still commits.
	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-2"})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "b:d:2")))
	require.NoError(t, writer.Commit(ctx, nil))
	require.Len(t, java.commits(), 3)
}

func TestDVPositionsBatches(t *testing.T) {
	fake := newFakeJava()
	java := &serverInstance{clients: fake}
	ctx := context.Background()
	positions := newDVPositions(java, javaSession{id: "w"})
	assert.True(t, positions.empty())
	var nilPositions *dvPositions
	assert.True(t, nilPositions.empty())
	require.NoError(t, nilPositions.flush(ctx))

	firstPartition := filewriter.Partition{Key: "1", Values: []any{"x"}}
	secondPartition := filewriter.Partition{Key: "2", Values: []any{"y"}}
	for row := range deletionVectorBatchSize - 1 {
		path := "s3://b/f2.parquet"
		partition := secondPartition
		if row%2 == 0 {
			path, partition = "s3://b/f1.parquet", firstPartition
		}
		require.NoError(t, positions.add(ctx, rowReference{location: types.RowLocation{FilePath: path, Position: int64(row)}, partition: partition}))
	}
	assert.Empty(t, fake.callsOf(dvCall))
	assert.False(t, positions.empty())
	// The first partition a file's positions came with is the one its entry carries.
	require.NoError(t, positions.add(ctx, rowReference{location: types.RowLocation{FilePath: "s3://b/f1.parquet", Position: 1}, partition: secondPartition}))
	require.Equal(t, []string{"w"}, fake.callsOf(dvCall), "sent at the batch size")
	entries := fake.arrow[0].GetMetadata().GetDeletionVectors().GetEntries()
	require.Len(t, entries, 2)
	assert.Equal(t, "s3://b/f1.parquet", entries[0].GetDataFilePath(), "sorted by path")
	assert.Equal(t, "x", entries[0].GetPartitionValues()[0].GetStringValue())
	assert.Len(t, entries[0].GetPositions(), deletionVectorBatchSize/2+1)
	assert.Equal(t, "y", entries[1].GetPartitionValues()[0].GetStringValue())

	require.NoError(t, positions.flush(ctx))
	assert.Len(t, fake.callsOf(dvCall), 1, "nothing left to send")
	assert.False(t, positions.empty(), "Java holds this unit's positions")

	require.NoError(t, positions.add(ctx, rowReference{location: types.RowLocation{FilePath: "s3://b/f3.parquet"}}))
	fake.fail[dvCall] = status.Error(codes.Unavailable, "down")
	err := positions.flush(ctx)
	require.Error(t, err)
}

// A unit that has nothing to commit makes no commit call; a CDC unit with only state commits the
// state alone.
func TestWriterEmptyUnits(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()

	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table)))
	require.NoError(t, writer.Commit(ctx, cdcState(true, "ignored")))
	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-0"})
	require.NoError(t, writer.Commit(ctx, nil))
	assert.Empty(t, java.commits())
	assert.Empty(t, java.callsOf(filePath))

	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
	state := cdcState(false, "7")
	require.NoError(t, writer.Commit(ctx, state))
	require.Len(t, java.commits(), 1)
	commit := java.commits()[0]
	assert.Empty(t, commit.GetFileMetadata())
	assert.JSONEq(t, stateJSON(t, *state), commit.GetPayload())
	assert.Equal(t, []string{"db-t", "backfill-1", "cdc-0", "cdc-1"}, java.callsOf(closeSession))
}

// A retried backfill unit whose ID olake_2pc holds writes and commits nothing.
func TestWriterCommittedBackfill(t *testing.T) {
	java := newFakeJava()
	java.state = stateJSON(t, types.MetadataState{FullRefreshCommittedIDs: []string{"backfill-1"}, DedupInserts: new(true)})
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypePosition))
	ctx := context.Background()

	writer, state := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	assert.Equal(t, []string{"backfill-1"}, state.FullRefreshCommittedIDs)
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:r:1")))
	require.NoError(t, writer.Commit(ctx, nil))
	assert.Empty(t, java.callsOf(filePath))
	assert.Empty(t, java.commits())

	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-2", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "b:r:1")))
	require.NoError(t, writer.Commit(ctx, nil))
	assert.Len(t, java.commits(), 1, "another backfill unit commits")
}

// A failed commit: the error carries its class; Abort keeps the uploaded files, closes the session
// once, and the row index stays where it was.
func TestWriterCommitFailure(t *testing.T) {
	cases := []struct {
		name string
		err  func(t *testing.T) error
	}{
		{"concurrent commit", func(t *testing.T) error { return javaFailure(t, "CommitFailedException", "") }},
		{"validation against the base", func(t *testing.T) error { return javaFailure(t, "ValidationException", "") }},
		{"JVM unreachable", func(*testing.T) error { return status.Error(codes.Unavailable, "down") }},
		{"lost answer", func(*testing.T) error { return status.Error(codes.DeadlineExceeded, "late") }},
		{"catalog state unknown", func(t *testing.T) error { return javaFailure(t, "CommitStateUnknownException", "") }},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			java := newFakeJava()
			engine := fakeDestination(t, java)
			table := openFake(t, engine, fakeSettings(types.UpdateTypePosition))
			ctx := context.Background()
			writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
			require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:c:1")))
			java.fail[commitCall] = testCase.err(t)

			err := writer.Commit(ctx, cdcState(false, "1"))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "table[db.t]")
			assert.Equal(t, []string{"db-t"}, java.callsOf(closeSession), "the session stays open for Abort")

			require.NoError(t, writer.Abort(ctx))
			require.NoError(t, writer.Abort(ctx))
			assert.Equal(t, []string{"db-t", "cdc-1"}, java.callsOf(closeSession))
			assert.Len(t, java.stored(), 1, "the uploaded file is kept: the commit may have applied")
			checkpoint, err := table.index.LastCommittedSnapshot()
			require.NoError(t, err)
			assert.Zero(t, checkpoint)
			_, found, err := table.index.Lookup("a")
			require.NoError(t, err)
			assert.False(t, found, "the unit's rows never reach the index")
			assert.ErrorIs(t, writer.Commit(ctx, nil), errWriterDone)
			assert.ErrorIs(t, writer.Write(ctx, fakeRows(t, table, "b:c:1")), errWriterDone)
		})
	}
}

// Java answers a commit without a snapshot (nothing committed, or a snapshot whose parent is not
// the base): the row index stays at its checkpoint, so the next unit scans the gap.
func TestWriterCommitWithoutSnapshotLeavesIndex(t *testing.T) {
	java := newFakeJava()
	java.commitSnapshot = func(*proto.ArrowPayload) *int64 { return new(int64(0)) }
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypePosition))
	ctx := context.Background()
	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:r:1")))
	require.NoError(t, writer.Commit(ctx, nil))
	checkpoint, err := table.index.LastCommittedSnapshot()
	require.NoError(t, err)
	assert.Zero(t, checkpoint)
	_, found, err := table.index.Lookup("a")
	require.NoError(t, err)
	assert.False(t, found)
}

// CLOSE_SESSION runs after a commit and after an abort, on a context of its own, so a canceled
// unit still closes; its failure never fails the unit.
func TestWriterClosesSession(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()

	java.fail[closeSession] = status.Error(codes.Unavailable, "down")
	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:r:1")))
	require.NoError(t, writer.Commit(ctx, nil), "a failed CLOSE_SESSION does not fail a committed unit")
	delete(java.fail, closeSession)

	canceled, cancel := context.WithCancel(ctx)
	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:u:2")))
	cancel()
	require.Error(t, writer.Commit(canceled, cdcState(false, "1")))
	require.NoError(t, writer.Abort(canceled))
	assert.Equal(t, []string{"db-t", "backfill-1", "cdc-1"}, java.callsOf(closeSession))
	assert.NotContains(t, java.canceled, closeSession+" cdc-1", "CLOSE_SESSION ignores the cancel")
	assert.Len(t, java.commits(), 1, "a canceled Commit stops before the commit call")
}

func TestWriterKeyColumns(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()
	schema := table.Schema()

	cases := []struct {
		name         string
		record       func() arrow.RecordBatch
		writeFailure bool
	}{
		{"null _olake_id", func() arrow.RecordBatch {
			return recordOf(t, schema, testRow{constants.OlakeID: nil, constants.OpType: "c", "n": 1})
		}, true},
		{"two-byte _op_type", func() arrow.RecordBatch {
			return recordOf(t, schema, testRow{constants.OlakeID: "a", constants.OpType: "cu", "n": 1})
		}, true},
		{"empty _op_type", func() arrow.RecordBatch {
			return recordOf(t, schema, testRow{constants.OlakeID: "a", constants.OpType: "", "n": 1})
		}, true},
		{"columns out of place", func() arrow.RecordBatch {
			fields := slices.Clone(schema.Fields())
			fields[table.idColumn], fields[table.opTypeColumn] = fields[table.opTypeColumn], fields[table.idColumn]
			return recordOf(t, arrow.NewSchema(fields, nil), testRow{constants.OlakeID: "a", constants.OpType: "c"})
		}, false},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-" + testCase.name})
			defer func() { _ = writer.Abort(ctx) }()
			err := writer.Write(ctx, testCase.record())
			require.Error(t, err)
			assert.Equal(t, testCase.writeFailure, destination.IsWriteFailure(err), "%v", err)
		})
	}
	assert.Empty(t, java.callsOf(filePath), "nothing was written")
}

// EvolveSchema sends only the new or wider columns, on the Writer's own session; the answer is
// published; a second Writer asking for the same finds nothing to do; a refused change is a
// SchemaConflict, from Go's own check or from Java.
func TestWriterEvolveSchema(t *testing.T) {
	java := newFakeJava()
	java.evolve = func(request *proto.IcebergPayload) (*proto.IcebergSchema, error) {
		next := protoClone(java.schema)
		next.SchemaId++
		for _, column := range request.GetMetadata().GetSchema() {
			if column.GetKey() == "n" {
				next.Fields[3].Type = column.GetIceType()
				continue
			}
			next.Fields = append(next.Fields, &proto.IcebergField{Id: next.Fields[len(next.Fields)-1].GetId() + 1, Name: column.GetKey(), Type: column.GetIceType()})
		}
		return next, nil
	}
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()
	oldSchema := table.Schema()

	fields := slices.Clone(oldSchema.Fields())
	fields[oldSchema.FieldIndices("n")[0]].Type = arrow.PrimitiveTypes.Int64
	fields = append(fields, arrow.Field{Name: "extra", Type: arrow.PrimitiveTypes.Float64, Nullable: true})
	proposed := arrow.NewSchema(fields, nil)

	const writerCount = 8
	writers := make([]*icebergWriter, writerCount)
	for writerIndex := range writers {
		writers[writerIndex], _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "w" + string(rune('a'+writerIndex))})
	}
	got := make([]*arrow.Schema, writerCount)
	var wg sync.WaitGroup
	for writerIndex, writer := range writers {
		wg.Go(func() {
			schema, err := writer.EvolveSchema(ctx, proposed.Fields())
			assert.NoError(t, err)
			got[writerIndex] = schema
		})
	}
	wg.Wait()
	evolves := java.requests(proto.IcebergPayload_EVOLVE_SCHEMA)
	require.Len(t, evolves, 1, "one Writer evolves; the others find the change made")
	assert.True(t, evolves[0].GetSchemaOnly())
	sent := map[string]string{}
	for _, column := range evolves[0].GetSchema() {
		sent[column.GetKey()] = column.GetIceType()
	}
	assert.Equal(t, map[string]string{"n": "long", "extra": "double"}, sent)
	evolved := table.Schema()
	for _, schema := range got {
		assert.Same(t, evolved, schema)
	}
	id, ok := fieldID(evolved.Field(evolved.FieldIndices("extra")[0]))
	assert.True(t, ok)
	assert.Equal(t, 6, id)
	schemaID, _ := schemaVersion(evolved)
	assert.Equal(t, int32(1), schemaID)

	// A narrower proposal fits the column: nothing to do. An incompatible one Go refuses without
	// asking Java.
	narrower := slices.Clone(evolved.Fields())
	narrower[evolved.FieldIndices("n")[0]].Type = arrow.PrimitiveTypes.Int32
	schema, err := writers[0].EvolveSchema(ctx, narrower)
	require.NoError(t, err)
	assert.Same(t, evolved, schema)
	incompatible := slices.Clone(evolved.Fields())
	incompatible[evolved.FieldIndices("n")[0]].Type = arrow.BinaryTypes.String
	_, err = writers[0].EvolveSchema(ctx, incompatible)
	require.Error(t, err)
	assert.Len(t, java.requests(proto.IcebergPayload_EVOLVE_SCHEMA), 1)

	// Java refuses: still a SchemaConflict, and the published schema stays.
	java.evolve = func(*proto.IcebergPayload) (*proto.IcebergSchema, error) {
		return nil, javaFailure(t, "IllegalArgumentException", "")
	}
	more := append(slices.Clone(evolved.Fields()), newStringField("another"))
	_, err = writers[1].EvolveSchema(ctx, more)
	require.Error(t, err)
	assert.Same(t, evolved, table.Schema())

	// A record of the older schema is still written as it is, next to the new one.
	writer := writers[2]
	require.NoError(t, writer.Write(ctx, recordOf(t, oldSchema, testRow{constants.OlakeID: "a", constants.OpType: "c", "n": 1})))
	require.NoError(t, writer.Write(ctx, recordOf(t, evolved, testRow{constants.OlakeID: "b", constants.OpType: "c", "n": 2})))
	require.NoError(t, writer.Commit(ctx, nil))
	data := filesOf(java.commits()[0], "data")
	require.Len(t, data, 2, "a file per schema")
	for _, file := range data {
		_, keyValues := committedFile(t, java, file)
		assert.Contains(t, keyValues["iceberg.schema"], `"schema-id"`)
	}
	for _, writer := range writers {
		require.NoError(t, writer.Abort(ctx))
	}
	_, err = writers[0].EvolveSchema(ctx, proposed.Fields())
	assert.ErrorIs(t, err, errWriterDone)
}

func TestNewWriterCatchesUpTheIndex(t *testing.T) {
	ctx := context.Background()
	entries := func(keys ...string) []*proto.TableIndexScanBatch_Entry {
		var batchEntries []*proto.TableIndexScanBatch_Entry
		for position, key := range keys {
			batchEntries = append(batchEntries, &proto.TableIndexScanBatch_Entry{OlakeId: key, FilePath: "s3://b/f.parquet", Position: int64(position)})
		}
		return batchEntries
	}
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypePosition))

	// An empty table and an empty index agree: no scan.
	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "u1"})
	require.NoError(t, writer.Abort(ctx))
	assert.Empty(t, java.scans)

	// The table moved and the index has no checkpoint: a full scan into an emptied index.
	java.snapshot, java.scanRows = 5, entries("a", "b", "c")
	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "u2"})
	require.NoError(t, writer.Abort(ctx))
	require.Len(t, java.scans, 1)
	assert.Nil(t, java.scans[0].FromSnapshotId)
	assert.Equal(t, "u2", java.scans[0].GetThreadId(), "on the new Writer's session")
	checkpoint, err := table.index.LastCommittedSnapshot()
	require.NoError(t, err)
	assert.Equal(t, int64(5), checkpoint)
	location, ok, err := table.index.Lookup("c")
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, int64(2), location.Position)

	// Equal: nothing.
	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "u3"})
	require.NoError(t, writer.Abort(ctx))
	assert.Len(t, java.scans, 1)

	// Behind: an incremental scan from the checkpoint.
	java.snapshot, java.scanRows = 7, entries("d")
	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "u4"})
	require.NoError(t, writer.Abort(ctx))
	require.Len(t, java.scans, 2)
	require.NotNil(t, java.scans[1].FromSnapshotId)
	assert.Equal(t, int64(5), java.scans[1].GetFromSnapshotId())
	_, ok, err = table.index.Lookup("a")
	require.NoError(t, err)
	assert.True(t, ok, "an incremental scan keeps what the index had")

	// Equality deletes left by an equality-mode run: migrated into this mode first, then scanned.
	java.hasEqualityDeletes, java.scanRows = true, entries("e")
	writer, _ = newFakeWriter(t, table, destination.WriterOptions{ThreadID: "u5"})
	require.NoError(t, writer.Abort(ctx))
	require.Len(t, java.migrates, 1)
	assert.Equal(t, proto.IcebergPayload_DELETE_MODE_POSITION, java.migrates[0].GetTargetMode())
	require.Len(t, java.scans, 3)

	// A failed scan fails NewWriter and closes the session it opened.
	java.snapshot++
	java.fail[failScan] = status.Error(codes.Unavailable, "down")
	_, _, err = table.NewWriter(ctx, destination.WriterOptions{ThreadID: "u6"})
	require.Error(t, err)
	assert.Contains(t, java.callsOf(closeSession), "u6")
}

func TestNewWriterErrors(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()

	_, _, err := table.NewWriter(ctx, destination.WriterOptions{})
	require.Error(t, err)

	java.fail[getOrCreate] = status.Error(codes.Unavailable, "down")
	_, _, err = table.NewWriter(ctx, destination.WriterOptions{ThreadID: "w"})
	require.Error(t, err)
	assert.Contains(t, java.callsOf(closeSession), "w", "a failed open leaves no session")
	delete(java.fail, getOrCreate)

	java.state = "{not json"
	_, _, err = table.NewWriter(ctx, destination.WriterOptions{ThreadID: "w2"})
	require.Error(t, err)
}

// Abort drops open files and their uploads but keeps files already uploaded.
func TestWriterAbortKeepsUploadedFiles(t *testing.T) {
	java := newFakeJava()
	java.description.WriteProperties.TargetFileSizeBytes = protobuf.Int64(1) // every write rolls
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()
	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "backfill-1", Backfill: true})
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "a:r:1")))
	require.NoError(t, writer.Write(ctx, fakeRows(t, table, "b:r:2")))
	require.Len(t, java.stored(), 2, "both files rolled and uploaded")
	require.NoError(t, writer.Abort(ctx))
	assert.Len(t, java.stored(), 2)
	assert.Empty(t, java.commits())
	assert.Equal(t, []string{"db-t", "backfill-1"}, java.callsOf(closeSession))
}

// FillUnavailable: a Writer without a row index has nothing to fill from.
func TestWriterRecoverWithoutIndex(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
	ctx := context.Background()
	writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
	records := []types.RawRecord{{Data: map[string]any{"s": constants.UnavailableValue}}}
	filled, err := writer.FillUnavailable(ctx, records, 1)
	require.NoError(t, err)
	assert.Equal(t, 1, filled)
	require.NoError(t, writer.Abort(ctx))
	_, err = writer.FillUnavailable(ctx, records, 1)
	assert.ErrorIs(t, err, errWriterDone)
}

// fileMetadata turns the unit's files into REGISTER_AND_COMMIT's FileMetadata.
func TestFileMetadata(t *testing.T) {
	files := []filewriter.FileInfo{
		{Path: "d1", Kind: filewriter.Data, Rows: 3, NaNs: map[int32]int64{4: 2, 5: 0},
			Partition: filewriter.Partition{Values: []any{int32(7), "x", nil}}},
		{Path: "e1", Kind: filewriter.EqualityDelete, Rows: 2},
		{Path: "p1", Kind: filewriter.PositionDelete, Rows: 1},
	}
	metadata, err := fileMetadata(files)
	require.NoError(t, err)
	require.Len(t, metadata, 3)
	assert.Equal(t, []string{"data", "equalityDelete", "positionalDelete"},
		[]string{metadata[0].GetFileType(), metadata[1].GetFileType(), metadata[2].GetFileType()})
	assert.Equal(t, int64(3), metadata[0].GetRecordCount())
	assert.Equal(t, map[int32]int64{4: 2, 5: 0}, metadata[0].GetNanValueCounts(), "a zero count is sent too")
	require.Len(t, metadata[0].GetPartitionValues(), 3)
	assert.Equal(t, int32(7), metadata[0].GetPartitionValues()[0].GetIntValue())
	assert.Nil(t, metadata[0].GetPartitionValues()[2].GetValue(), "a null partition value is unset")
}

func TestRegisterAndCommitRequest(t *testing.T) {
	fake := newFakeJava()
	java := &serverInstance{clients: fake}
	ctx := context.Background()
	base := int64(42)
	state := &types.MetadataState{State: `{"lsn":"1"}`, DedupInserts: new(false)}
	_, err := java.RegisterAndCommit(ctx, javaSession{id: "w"}, commitRequest{state: state, base: &base})
	require.NoError(t, err)
	_, err = java.RegisterAndCommit(ctx, javaSession{id: "w"}, commitRequest{}) // a backfill: no payload
	require.NoError(t, err)
	commits := fake.commits()
	assert.Equal(t, int64(42), commits[0].GetBaseSnapshotId())
	var sent types.MetadataState
	require.NoError(t, json.Unmarshal([]byte(commits[0].GetPayload()), &sent))
	assert.Equal(t, *state, sent)
	assert.Nil(t, commits[1].BaseSnapshotId)
	assert.Empty(t, commits[1].GetPayload())
}
