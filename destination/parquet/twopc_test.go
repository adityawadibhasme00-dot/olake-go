package parquet

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
)

func TestLoad2PCState(t *testing.T) {
	ctx := context.Background()

	// With no staging work, NewWriter returns the checkpoint from metadata.json.
	t.Run("returns durable metadata", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		expected := &types.MetadataState{ID: "incremental-thread", State: `{"cursor":10}`}
		writeMetadataObject(t, table, memoryBucket, expected)

		_, state := newWriter(t, table, "current-thread", false)
		require.Equal(t, expected, state)
	})

	// A long full-refresh ID uses a bounded staging path and is restored during recovery.
	t.Run("recovers finished full refresh staging", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		threadID := "s3.table_min[[" + strings.Repeat("parquet/table/seed.parquet ", 20) + "]]-max[18884]"
		prefix := table.backfillStagingPrefix(threadID)
		stagingDir := strings.TrimSuffix(strings.TrimPrefix(prefix, table.stagingRootPrefix()), "/")
		require.Len(t, stagingDir, sha256.Size*2)
		memoryBucket.put(prefix+"bucket_1/data.parquet", []byte("full-refresh"))
		finishData, err := backfillFinishState(threadID)
		require.NoError(t, err)
		memoryBucket.put(prefix+parquet2PCFinishFile, finishData)

		writer, state := newWriter(t, table, "current-thread", true)
		require.Contains(t, state.FullRefreshCommittedIDs, threadID)
		require.True(t, *state.DedupInserts)
		require.False(t, writer.committed, "another unit's ID does not mark this unit committed")
		require.Equal(t, []byte("full-refresh"), memoryBucket.get(table.store().ObjectKey(table.basePath+"/bucket_1/data.parquet")))
		require.Empty(t, memoryBucket.keys(prefix))
	})

	// A finished shared commit restores its data and CDC/incremental checkpoint.
	t.Run("recovers finished shared staging", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		expected := &types.MetadataState{State: `{"lsn":"1/20"}`}
		finishData, _, err := streamFinishState(expected)
		require.NoError(t, err)
		memoryBucket.put(table.stagingRootPrefix()+"bucket_1/data.parquet", []byte("cdc"))
		memoryBucket.put(table.sharedFinishObjectKey(), finishData)

		_, state := newWriter(t, table, "cdc-thread", false)
		require.Equal(t, expected, state)
		require.Equal(t, []byte("cdc"), memoryBucket.get(table.store().ObjectKey(table.basePath+"/bucket_1/data.parquet")))
		require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
	})

	// Full-refresh staging without finish.json is not committed and is discarded.
	t.Run("deletes unfinished full refresh staging", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		prefix := table.backfillStagingPrefix("failed-thread")
		memoryBucket.put(prefix+"orphan.parquet", []byte("incomplete"))

		_, state := newWriter(t, table, "current-thread", true)
		require.Nil(t, state)
		require.Empty(t, memoryBucket.keys(prefix))
	})

	// Shared staging without finish.json is not committed and is discarded.
	t.Run("deletes unfinished shared staging", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		memoryBucket.put(table.stagingRootPrefix()+"orphan.parquet", []byte("incomplete"))

		_, state := newWriter(t, table, "cdc-thread", false)
		require.Nil(t, state)
		require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
	})

	// Recovery promotes only objects that remain after an interrupted copy.
	t.Run("continues partial promotion", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		expected := &types.MetadataState{ID: "incremental-thread", State: `{"cursor":30}`}
		finishData, _, err := streamFinishState(expected)
		require.NoError(t, err)
		memoryBucket.put(table.store().ObjectKey(table.basePath+"/bucket_1/already-promoted.parquet"), []byte("first"))
		memoryBucket.put(table.stagingRootPrefix()+"bucket_2/remaining.parquet", []byte("second"))
		memoryBucket.put(table.sharedFinishObjectKey(), finishData)

		_, state := newWriter(t, table, "incremental-thread", false)
		require.Equal(t, expected, state)
		require.Equal(t, []byte("first"), memoryBucket.get(table.store().ObjectKey(table.basePath+"/bucket_1/already-promoted.parquet")))
		require.Equal(t, []byte("second"), memoryBucket.get(table.store().ObjectKey(table.basePath+"/bucket_2/remaining.parquet")))
		require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
	})

	// Malformed finish metadata stops recovery instead of discarding staged data. NewWriter marks
	// the failure transient: the next attempt may read it again.
	t.Run("rejects invalid finish state", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		memoryBucket.put(table.sharedFinishObjectKey(), []byte("{"))
		memoryBucket.put(table.stagingRootPrefix()+"staged.parquet", []byte("kept"))

		_, _, err := table.NewWriter(ctx, destination.WriterOptions{ThreadID: "invalid-thread"})
		require.ErrorContains(t, err, "failed to unmarshal parquet 2pc finish state")
		require.Equal(t, []byte("kept"), memoryBucket.get(table.stagingRootPrefix()+"staged.parquet"))
	})

	// A malformed metadata.json is an error, not a fresh table.
	t.Run("rejects invalid metadata", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		memoryBucket.put(table.metadataObjectKey(), []byte("not json"))

		_, _, err := table.NewWriter(ctx, destination.WriterOptions{ThreadID: "thread"})
		require.ErrorContains(t, err, "failed to unmarshal parquet 2pc metadata")
	})

	// A store error while reading metadata.json is not a missing file.
	t.Run("store error reading metadata", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		memoryBucket.failNext(memoryS3Get, table.metadataObjectKey())

		_, _, err := table.NewWriter(ctx, destination.WriterOptions{ThreadID: "thread"})
		require.ErrorContains(t, err, "failed to read parquet 2pc metadata")
	})
}

func TestStagingPaths(t *testing.T) {
	tests := []struct {
		name           string
		backfill       bool
		expectedPrefix string
	}{
		{
			name:           "full refresh",
			backfill:       true,
			expectedPrefix: "root/namespace/table/_olake_2pc/39200d1e8a8dbbb6d7bcea51e02b99f062d32a5f83151e8c5a9fab79576245dd/",
		},
		{
			name:           "cdc and incremental",
			expectedPrefix: "root/namespace/table/_olake_2pc/",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			table := openTable(t, newS3Destination(t, newMemoryS3(), "root"), testSettings())

			require.Equal(t, test.expectedPrefix, table.stagingPrefix(test.backfill, "thread"))
			if test.backfill {
				require.Equal(t, test.expectedPrefix+parquet2PCFinishFile, table.backfillFinishObjectKey("thread"))
			} else {
				require.Equal(t, test.expectedPrefix+parquet2PCFinishFile, table.sharedFinishObjectKey())
			}
			require.Equal(t, "root/namespace/table/metadata.json", table.metadataObjectKey())
		})
	}
}

// TestCommitStagedKeys checks where a unit's files land: <prefix><partition path>/<file name>, then
// <basePath>/<partition path>/<file name>.
func TestCommitStagedKeys(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	settings := testSettings()
	settings.PartitionRegex = "/{name, , }"
	settings.Partitions = pipelinePartitionFields(settings.PartitionRegex, identity)
	table := openTable(t, newS3Destination(t, memoryBucket, "root"), settings)

	writer, _ := newWriter(t, table, "backfill-1", true)
	write(t, writer, row{constants.OlakeID: "a", "name": "x"}, row{constants.OlakeID: "b"})
	finishKey := table.backfillFinishObjectKey("backfill-1")
	var staged []string
	memoryBucket.observe = func(operation, key string) {
		if operation == memoryS3Put && key == finishKey { // the commit point: every file is staged
			staged = memoryBucket.keys(table.backfillStagingPrefix("backfill-1"))
		}
	}
	require.NoError(t, writer.Commit(ctx, nil))

	require.Len(t, staged, 2)
	for _, key := range staged {
		relativePath := strings.TrimPrefix(key, table.backfillStagingPrefix("backfill-1"))
		partitionDir, name := filepath.Split(relativePath)
		require.Contains(t, []string{"x/", "default_name/"}, partitionDir)
		require.True(t, strings.HasSuffix(name, ".parquet"))
		require.NotNil(t, memoryBucket.get("root/namespace/table/"+relativePath), "staged %s is promoted to the same relative path", relativePath)
	}
	require.Equal(t, 2, finalParquetObjects(table, memoryBucket))
}

func TestCommitCommits2PCState(t *testing.T) {
	ctx := context.Background()
	dedupInserts := true
	tests := []struct {
		name          string
		threadID      string
		backfill      bool
		writeRecord   bool
		existingState *types.MetadataState
		metadataState *types.MetadataState
		expectedState *types.MetadataState
		expectedFiles int
		expectedError string
	}{
		// Full refresh commits the thread ID after promoting its data.
		{
			name:        "full refresh",
			threadID:    "full-refresh-thread",
			backfill:    true,
			writeRecord: true,
			expectedState: &types.MetadataState{
				FullRefreshCommittedIDs: []string{"full-refresh-thread"},
				DedupInserts:            &dedupInserts,
			},
			expectedFiles: 1,
		},
		// Full refresh keeps the stream state other units committed.
		{
			name:          "full refresh keeps stream state",
			threadID:      "full-refresh-thread",
			backfill:      true,
			writeRecord:   true,
			existingState: &types.MetadataState{ID: "cdc", State: `{"lsn":"1/1"}`, FullRefreshCommittedIDs: []string{"earlier-backfill"}},
			expectedState: &types.MetadataState{
				ID:                      "cdc",
				State:                   `{"lsn":"1/1"}`,
				FullRefreshCommittedIDs: []string{"earlier-backfill", "full-refresh-thread"},
				DedupInserts:            &dedupInserts,
			},
			expectedFiles: 1,
		},
		// Incremental state is updated without dropping full-refresh progress.
		{
			name:          "incremental",
			threadID:      "incremental-thread",
			writeRecord:   true,
			existingState: &types.MetadataState{FullRefreshCommittedIDs: []string{"full-refresh-thread"}},
			metadataState: &types.MetadataState{ID: "incremental-thread", State: `{"cursor":30}`},
			expectedState: &types.MetadataState{
				ID:                      "incremental-thread",
				State:                   `{"cursor":30}`,
				FullRefreshCommittedIDs: []string{"full-refresh-thread"},
			},
			expectedFiles: 1,
		},
		// Empty full-refresh units still need a durable committed thread ID.
		{
			name:     "empty full refresh",
			threadID: "empty-full-refresh-thread",
			backfill: true,
			expectedState: &types.MetadataState{
				FullRefreshCommittedIDs: []string{"empty-full-refresh-thread"},
				DedupInserts:            &dedupInserts,
			},
		},
		// CDC/incremental positions move without new records, so empty commits still advance the checkpoint.
		{
			name:          "no data",
			threadID:      "cdc-thread",
			existingState: &types.MetadataState{State: `{"lsn":"1/1"}`},
			metadataState: &types.MetadataState{State: `{"lsn":"1/2"}`},
			expectedState: &types.MetadataState{State: `{"lsn":"1/2"}`},
		},
		// A fresh empty CDC/incremental commit creates the first checkpoint.
		{
			name:          "no data without durable metadata",
			threadID:      "new-cdc-thread",
			metadataState: &types.MetadataState{State: `{"lsn":"1/1"}`},
			expectedState: &types.MetadataState{State: `{"lsn":"1/1"}`},
		},
		// An empty commit without metadata state has nothing to persist.
		{
			name:          "no data without metadata",
			threadID:      "no-metadata-thread",
			existingState: &types.MetadataState{State: `{"lsn":"1/1"}`},
			expectedState: &types.MetadataState{State: `{"lsn":"1/1"}`},
		},
		// An empty state carries no checkpoint: it can't commit.
		{
			name:          "no data with empty metadata",
			threadID:      "empty-metadata-thread",
			metadataState: &types.MetadataState{},
			expectedError: "cannot commit parquet CDC or incremental files without metadata state",
		},
		// Data cannot be committed without the matching recovery checkpoint.
		{
			name:          "data without metadata",
			threadID:      "missing-metadata-thread",
			writeRecord:   true,
			expectedError: "cannot commit parquet CDC or incremental files without metadata state",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			memoryBucket := newMemoryS3()
			engine := newS3Destination(t, memoryBucket, "")
			table := openTable(t, engine, testSettings())
			if test.existingState != nil {
				writeMetadataObject(t, table, memoryBucket, test.existingState)
			}
			writer, _ := newWriter(t, table, test.threadID, test.backfill)
			if test.writeRecord {
				write(t, writer, testRows(1, 1)...)
			}

			err := writer.Commit(ctx, test.metadataState)
			if test.expectedError != "" {
				require.ErrorContains(t, err, test.expectedError)
				require.NoError(t, writer.Abort(ctx))
			} else {
				require.NoError(t, err)
			}

			state, readErr := table.readMetadata(ctx)
			require.NoError(t, readErr)
			require.Equal(t, test.expectedState, state)
			require.Equal(t, test.expectedFiles, finalParquetObjects(table, memoryBucket))
			require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
			requireNoTempDirs(t, engine.tempRoot)
		})
	}
}

func TestCommitCommitsRolledFiles(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	engine := newS3Destination(t, memoryBucket, "")
	engine.maxFileBytes = 1 // every write rolls its file
	table := openTable(t, engine, testSettings())
	writer, _ := newWriter(t, table, "incremental-thread", false)

	const writes = 3
	for index := range writes {
		write(t, writer, testRows(index, 1)...)
	}
	require.Len(t, parquetFiles(t, writer.tempDir), writes)

	state := &types.MetadataState{ID: "incremental-thread", State: `{"cursor":30}`}
	require.NoError(t, writer.Commit(ctx, state))

	require.Equal(t, writes, finalParquetObjects(table, memoryBucket))
	require.Len(t, finalRows(t, table, memoryBucket), writes)
	require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
	metadata, err := table.readMetadata(ctx)
	require.NoError(t, err)
	require.Equal(t, state, metadata)
	requireNoTempDirs(t, engine.tempRoot)
}

func TestCommitResolvesSharedStagingBeforeUpload(t *testing.T) {
	ctx := context.Background()

	// Unfinished staging from an earlier writer is discarded before the shared prefix is reused.
	t.Run("discards unfinished staging", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		writer, _ := newWriter(t, table, "next-cdc-thread", false)
		memoryBucket.put(table.stagingRootPrefix()+"orphan.parquet", []byte("incomplete")) // left after NewWriter
		write(t, writer, testRows(1, 1)...)

		state := &types.MetadataState{State: `{"lsn":"1/30"}`}
		require.NoError(t, writer.Commit(ctx, state))
		require.Nil(t, memoryBucket.get(table.store().ObjectKey(table.basePath+"/orphan.parquet")))
		require.Equal(t, 1, finalParquetObjects(table, memoryBucket))
		require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
	})

	// Finished staging is rolled forward before the next parallel checkpoint is committed.
	t.Run("rolls finished staging forward", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		writer, _ := newWriter(t, table, "reader-2", false)
		previous := &types.MetadataState{ID: "reader-1", State: `{"consumer_group_id":"group","partition_0":10}`}
		finishData, _, err := streamFinishState(previous)
		require.NoError(t, err)
		memoryBucket.put(table.stagingRootPrefix()+"reader-1.parquet", []byte("reader-1"))
		memoryBucket.put(table.sharedFinishObjectKey(), finishData)
		write(t, writer, testRows(1, 1)...)

		current := &types.MetadataState{ID: "reader-2", State: `{"consumer_group_id":"group","partition_1":20}`}
		require.NoError(t, writer.Commit(ctx, current))

		state, err := table.readMetadata(ctx)
		require.NoError(t, err)
		require.Equal(t, "reader-2", state.ID)
		require.Equal(t, map[string]any{
			"consumer_group_id": "group",
			"partition_0":       json.Number("10"),
			"partition_1":       json.Number("20"),
		}, metadataStateMap(t, state))
		require.Equal(t, 2, finalParquetObjects(table, memoryBucket))
		require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
	})
}

func TestCommitRecoveryBoundaries(t *testing.T) {
	ctx := context.Background()
	stagedData := func(table *parquetTable) func(string) bool {
		return func(key string) bool {
			return strings.HasPrefix(key, table.stagingRootPrefix()) && strings.HasSuffix(key, "."+constants.ParquetFileExt)
		}
	}
	tests := []struct {
		name            string
		fail            func(table *parquetTable, memoryBucket *memoryS3)
		expectCommitted bool
	}{
		// Upload failures occur before finish.json and remain uncommitted.
		{
			name: "during upload",
			fail: func(table *parquetTable, memoryBucket *memoryS3) {
				memoryBucket.failNextMatch(memoryS3Put, stagedData(table))
			},
		},
		// finish.json is the boundary between discard and roll-forward recovery.
		{
			name: "before finish",
			fail: func(table *parquetTable, memoryBucket *memoryS3) {
				memoryBucket.failNext(memoryS3Put, table.sharedFinishObjectKey())
			},
		},
		// Promotion can resume from the remaining staged objects.
		{
			name: "during promotion",
			fail: func(table *parquetTable, memoryBucket *memoryS3) {
				memoryBucket.failNextMatch(memoryS3Copy, stagedData(table))
			},
			expectCommitted: true,
		},
		// A completed promotion can recreate metadata from finish.json.
		{
			name: "during metadata commit",
			fail: func(table *parquetTable, memoryBucket *memoryS3) {
				memoryBucket.failNext(memoryS3Put, table.metadataObjectKey())
			},
			expectCommitted: true,
		},
		// Cleanup failure leaves finish.json available for an idempotent replay.
		{
			name: "during staging cleanup",
			fail: func(table *parquetTable, memoryBucket *memoryS3) {
				memoryBucket.failNext(memoryS3Delete, table.sharedFinishObjectKey())
			},
			expectCommitted: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			memoryBucket := newMemoryS3()
			engine := newS3Destination(t, memoryBucket, "")
			table := openTable(t, engine, testSettings())
			writer, _ := newWriter(t, table, "incremental-thread", false)
			write(t, writer, testRows(1, 1)...)
			test.fail(table, memoryBucket)

			expected := &types.MetadataState{ID: "incremental-thread", State: `{"cursor":30}`}
			err := writer.Commit(ctx, expected)
			require.Error(t, err)
			require.NoError(t, writer.Abort(ctx)) // the pipeline aborts after a failed Commit
			requireNoTempDirs(t, engine.tempRoot)

			// The next unit (a new table handle, as in the next sync) recovers.
			recovery := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
			_, state := newWriter(t, recovery, "next-thread", false)
			require.Empty(t, memoryBucket.keys(recovery.stagingRootPrefix()))
			if test.expectCommitted {
				require.Equal(t, expected, state)
				require.Equal(t, 1, finalParquetObjects(recovery, memoryBucket))
			} else {
				require.Nil(t, state)
				require.Zero(t, finalParquetObjects(recovery, memoryBucket))
			}
		})
	}
}

// TestBackfillRetryAfterFailedCommit: a backfill unit whose commit failed after finish.json is
// retried with the same ID. Its NewWriter finishes the commit and marks the retry committed; the
// retry's empty Commit changes nothing. A backfill unit that failed before finish.json is written again.
func TestBackfillRetryAfterFailedCommit(t *testing.T) {
	ctx := context.Background()
	dedup := true

	t.Run("after finish.json", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		writer, state := newWriter(t, table, "backfill-1", true)
		require.Nil(t, state)
		require.False(t, writer.committed)
		write(t, writer, testRows(0, 3)...)
		memoryBucket.failNext(memoryS3Put, table.metadataObjectKey())
		require.Error(t, writer.Commit(ctx, nil))
		require.NoError(t, writer.Abort(ctx))

		retry, state := newWriter(t, table, "backfill-1", true)
		require.True(t, retry.committed)
		require.Equal(t, &types.MetadataState{FullRefreshCommittedIDs: []string{"backfill-1"}, DedupInserts: &dedup}, state)
		puts := memoryBucket.callCount(memoryS3Put)
		require.NoError(t, retry.Commit(ctx, nil)) // the driver skipped the read
		require.Equal(t, puts, memoryBucket.callCount(memoryS3Put), "a committed backfill unit's empty retry writes nothing")
		require.Len(t, finalRows(t, table, memoryBucket), 3)
	})

	t.Run("before finish.json", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		writer, _ := newWriter(t, table, "backfill-1", true)
		write(t, writer, testRows(0, 3)...)
		memoryBucket.failNext(memoryS3Put, table.backfillFinishObjectKey("backfill-1"))
		require.Error(t, writer.Commit(ctx, nil))
		require.NoError(t, writer.Abort(ctx))

		retry, state := newWriter(t, table, "backfill-1", true)
		require.False(t, retry.committed)
		require.Nil(t, state)
		require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()), "the unfinished attempt is discarded")
		write(t, retry, testRows(0, 3)...)
		require.NoError(t, retry.Commit(ctx, nil))
		require.Len(t, finalRows(t, table, memoryBucket), 3, "rows committed once")
	})
}

func TestDeleteStagingPreservesFinishOnFailure(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
	prefix := table.stagingPrefix(false, "incremental-thread")
	dataKey := prefix + "partition/data.parquet"
	finishKey := table.sharedFinishObjectKey()
	memoryBucket.put(dataKey, []byte("data"))
	memoryBucket.put(finishKey, []byte(`{"state":"checkpoint"}`))
	memoryBucket.failNext(memoryS3Delete, dataKey)

	// Failed data cleanup must leave the recovery marker intact.
	require.Error(t, table.deleteStagingPrefix(ctx, prefix))
	require.NotNil(t, memoryBucket.get(dataKey))
	require.NotNil(t, memoryBucket.get(finishKey))

	require.NoError(t, table.deleteStagingPrefix(ctx, prefix))
	require.Empty(t, memoryBucket.keys(prefix))
}

func TestS3OperationsUseConfiguredPrefix(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newS3Destination(t, memoryBucket, "allowed/path"), testSettings())
	writer, _ := newWriter(t, table, "incremental-thread", false)
	write(t, writer, testRows(1, 1)...)

	expected := &types.MetadataState{ID: "incremental-thread", State: `{"cursor":30}`}
	memoryBucket.failNextMatch(memoryS3Copy, func(key string) bool { return strings.HasPrefix(key, table.stagingRootPrefix()) })
	require.Error(t, writer.Commit(ctx, expected))
	requireKeysUnder(t, memoryBucket, "allowed/path/")

	recovery := openTable(t, newS3Destination(t, memoryBucket, "allowed/path"), testSettings())
	_, state := newWriter(t, recovery, "next-thread", false)
	require.Equal(t, expected, state)
	require.Equal(t, 1, finalParquetObjects(recovery, memoryBucket))
	requireKeysUnder(t, memoryBucket, "allowed/path/")
}

// TestCommitCancellationDoesNotStageFiles verifies canceled writers remain private to local temp storage.
func TestCommitCancellationDoesNotStageFiles(t *testing.T) {
	memoryBucket := newMemoryS3()
	engine := newS3Destination(t, memoryBucket, "")
	engine.maxFileBytes = 1
	table := openTable(t, engine, testSettings())
	writer, _ := newWriter(t, table, "canceled-thread", false)
	for index := range 3 {
		write(t, writer, testRows(index, 1)...)
	}
	require.Len(t, parquetFiles(t, writer.tempDir), 3)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	require.ErrorIs(t, writer.Commit(ctx, &types.MetadataState{State: `{"lsn":"1/20"}`}), context.Canceled)
	require.NoError(t, writer.Abort(ctx))

	require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
	require.Zero(t, finalParquetObjects(table, memoryBucket))
	requireNoTempDirs(t, engine.tempRoot)
}

func TestCommitMetadataMergesParallelKafkaCheckpoints(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
	first, _ := newWriter(t, table, "reader-1", false)
	second, _ := newWriter(t, table, "reader-2", false)

	write(t, first, testRows(1, 1)...)
	require.NoError(t, first.Commit(ctx, &types.MetadataState{
		State: `{"consumer_group_id":"group","partition_0":10}`,
	}))
	write(t, second, testRows(2, 1)...)
	require.NoError(t, second.Commit(ctx, &types.MetadataState{
		State: `{"consumer_group_id":"group","partition_1":20}`,
	}))

	state, err := table.readMetadata(ctx)
	require.NoError(t, err)
	checkpoint := metadataStateMap(t, state)
	require.Equal(t, "group", checkpoint["consumer_group_id"])
	require.Equal(t, json.Number("10"), checkpoint["partition_0"])
	require.Equal(t, json.Number("20"), checkpoint["partition_1"])
	require.Equal(t, 2, finalParquetObjects(table, memoryBucket))
	require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
}

// TestConcurrentKafkaReaders commits many readers' CDC units at once: the commit step's lock
// serializes them on the shared staging folder, and every reader's offset survives the merge.
func TestConcurrentKafkaReaders(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())

	const readers = 8
	records := make([]arrow.RecordBatch, readers)
	for reader := range readers {
		records[reader] = newRecord(t, table.Schema(), testRows(reader*10, 10)...)
	}
	var wg sync.WaitGroup
	errs := make(chan error, readers)
	for reader := range readers {
		wg.Go(func() {
			writer, _, err := table.NewWriter(ctx, destination.WriterOptions{ThreadID: fmt.Sprintf("reader-%d", reader)})
			if err != nil {
				records[reader].Release()
				errs <- err
				return
			}
			if err := writer.Write(ctx, records[reader]); err != nil {
				errs <- err
				return
			}
			state := &types.MetadataState{State: fmt.Sprintf(`{"consumer_group_id":"group","partition_%d":%d}`, reader, reader)}
			if err := writer.Commit(ctx, state); err != nil {
				_ = writer.Abort(ctx)
				errs <- err
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	state, err := table.readMetadata(ctx)
	require.NoError(t, err)
	checkpoint := metadataStateMap(t, state)
	for reader := range readers {
		require.Equal(t, json.Number(strconv.Itoa(reader)), checkpoint[fmt.Sprintf("partition_%d", reader)])
	}
	require.Len(t, finalRows(t, table, memoryBucket), readers*10)
	require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()))
}

func TestDropTablesRemoves2PCState(t *testing.T) {
	for _, testCase := range []struct {
		name      string
		newEngine func(t *testing.T, memoryBucket *memoryS3) *parquetDestination
	}{
		{"s3", func(t *testing.T, memoryBucket *memoryS3) *parquetDestination {
			return newS3Destination(t, memoryBucket, "root")
		}},
		{"azure", func(t *testing.T, memoryBucket *memoryS3) *parquetDestination {
			return newAzureDestination(t, memoryBucket, "root")
		}},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			memoryBucket := newMemoryS3()
			engine := testCase.newEngine(t, memoryBucket)
			table := openTable(t, engine, testSettings())

			tablePrefix := table.store().ObjectKey(table.basePath) + "/"
			memoryBucket.put(tablePrefix+"data.parquet", []byte("table-data"))
			memoryBucket.put(table.metadataObjectKey(), []byte(`{"state":"checkpoint"}`))
			memoryBucket.put(table.stagingRootPrefix()+"staged.parquet", []byte("staged-data"))
			memoryBucket.put(table.sharedFinishObjectKey(), []byte(`{"state":"checkpoint"}`))

			siblingKey := table.store().ObjectKey(table.basePath + "_backup/data.parquet")
			memoryBucket.put(siblingKey, []byte("sibling-data"))

			require.NoError(t, engine.DropTables(context.Background(), []types.TableRef{testSettings().Table}))
			require.Empty(t, memoryBucket.keys(tablePrefix))
			require.Equal(t, []byte("sibling-data"), memoryBucket.get(siblingKey))
		})
	}
}

func TestAzureStagingPaths(t *testing.T) {
	table := openTable(t, newAzureDestination(t, newMemoryS3(), "root"), testSettings())

	require.Equal(t, "azure", table.store().(*memoryStore).kind)
	require.Equal(t, "root/namespace/table/_olake_2pc/", table.stagingPrefix(false, "thread"))
	require.Equal(t, "root/namespace/table/_olake_2pc/finish.json", table.sharedFinishObjectKey())
	require.Equal(t, "root/namespace/table/metadata.json", table.metadataObjectKey())
}

func TestAzureOperationsUseConfiguredPrefix(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newAzureDestination(t, memoryBucket, "allowed/path"), testSettings())
	writer, _ := newWriter(t, table, "incremental-thread", false)
	write(t, writer, testRows(1, 1)...)

	expected := &types.MetadataState{ID: "incremental-thread", State: `{"cursor":30}`}
	memoryBucket.failNextMatch(memoryS3Copy, func(key string) bool { return strings.HasPrefix(key, table.stagingRootPrefix()) })
	require.Error(t, writer.Commit(ctx, expected))
	requireKeysUnder(t, memoryBucket, "allowed/path/")

	recovery := openTable(t, newAzureDestination(t, memoryBucket, "allowed/path"), testSettings())
	_, state := newWriter(t, recovery, "next-thread", false)
	require.Equal(t, expected, state)
	require.Equal(t, 1, finalParquetObjects(recovery, memoryBucket))
	requireKeysUnder(t, memoryBucket, "allowed/path/")
}

func TestAzureLoad2PCStateMissingMetadata(t *testing.T) {
	table := openTable(t, newAzureDestination(t, newMemoryS3(), ""), testSettings())
	_, state := newWriter(t, table, "incremental-thread", false)
	require.Nil(t, state)
}

func TestLocalCommitKeepsExistingBehavior(t *testing.T) {
	ctx := context.Background()
	localPath := t.TempDir()
	table := openTable(t, newLocalDestination(localPath), testSettings())
	writer, state := newWriter(t, table, "local-thread", false)
	require.Nil(t, state)
	write(t, writer, testRows(1, 1)...)
	require.NoError(t, writer.Commit(ctx, nil))

	require.Len(t, parquetFiles(t, filepath.Join(localPath, table.basePath)), 1)
	require.NoFileExists(t, filepath.Join(localPath, table.basePath, parquet2PCMetadataFile))
	require.NoDirExists(t, filepath.Join(localPath, table.basePath, parquet2PCDir))
	require.Empty(t, writer.tempDir)
}

// TestStagingCornerCasesKeptAsToday pins two known corner cases, both after a crash that leaves
// CDC and backfill staging behind together.
func TestStagingCornerCasesKeptAsToday(t *testing.T) {
	// Backfill recovery reads a partitioned CDC unit's files in _olake_2pc/<partition>/ as an
	// unfinished backfill unit and deletes them.
	t.Run("backfill recovery deletes partitioned CDC staging", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		cdcKey := table.stagingRootPrefix() + "region=eu/cdc.parquet"
		memoryBucket.put(cdcKey, []byte("cdc"))
		finishData, _, err := streamFinishState(&types.MetadataState{State: `{"lsn":"1/1"}`})
		require.NoError(t, err)
		memoryBucket.put(table.sharedFinishObjectKey(), finishData)

		_, _ = newWriter(t, table, "backfill", true)
		require.Nil(t, memoryBucket.get(cdcKey))
		require.NotNil(t, memoryBucket.get(table.sharedFinishObjectKey()), "a root file is no backfill folder: kept")
	})

	// The shared recovery promotes backfill folders too.
	t.Run("shared recovery promotes backfill folders", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
		stagingPrefix := table.backfillStagingPrefix("backfill")
		memoryBucket.put(stagingPrefix+"part/data.parquet", []byte("backfill-data"))
		finishData, _, err := streamFinishState(&types.MetadataState{State: `{"lsn":"1/1"}`})
		require.NoError(t, err)
		memoryBucket.put(table.sharedFinishObjectKey(), finishData)

		_, state := newWriter(t, table, "cdc", false)
		require.Equal(t, `{"lsn":"1/1"}`, state.State)
		require.Equal(t, []byte("backfill-data"),
			memoryBucket.get(table.store().ObjectKey(table.basePath+"/"+hashThreadID("backfill")+"/part/data.parquet")))
	})
}

func metadataStateMap(t *testing.T, state *types.MetadataState) map[string]any {
	t.Helper()
	stateString, ok := state.State.(string)
	require.True(t, ok)

	var checkpoint map[string]any
	decoder := json.NewDecoder(strings.NewReader(stateString))
	decoder.UseNumber()
	require.NoError(t, decoder.Decode(&checkpoint))
	return checkpoint
}

// metadata.json and finish.json must read both ways: earlier versions read both through
// types.MetadataState and write metadata.json back through it, so this writer must write nothing
// that struct doesn't hold, and must read what earlier versions wrote.

// todayMetadata is metadata.json as earlier versions leave it after a backfill unit and a CDC
// run: json.Marshal of types.MetadataState.
const todayMetadata = `{"id":"cdc-thread","state":"{\"lsn\":\"1/9\"}","full_refresh_committed_ids":["backfill-a","backfill-b"],"dedup_inserts":false}`

func TestMetadataReadsTodaysFile(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
	memoryBucket.put(table.metadataObjectKey(), []byte(todayMetadata))

	dedupOff := false
	want := &types.MetadataState{ID: "cdc-thread", State: `{"lsn":"1/9"}`, FullRefreshCommittedIDs: []string{"backfill-a", "backfill-b"}, DedupInserts: &dedupOff}
	writer, state := newWriter(t, table, "backfill-b", true)
	require.Equal(t, want, state)
	require.True(t, writer.committed, "a backfill unit today's writer committed is committed for v2")
	require.NoError(t, writer.Commit(ctx, nil))
	require.Equal(t, []byte(todayMetadata), memoryBucket.get(table.metadataObjectKey()), "an empty retry rewrites nothing")

	// A CDC unit merges its state into that file and keeps the rest.
	cdcWriter, _ := newWriter(t, table, "cdc-2", false)
	write(t, cdcWriter, testRows(0, 1)...)
	require.NoError(t, cdcWriter.Commit(ctx, &types.MetadataState{ID: "cdc-2", State: `{"lsn":"1/10"}`, DedupInserts: &dedupOff}))
	state, err := table.readMetadata(ctx)
	require.NoError(t, err)
	require.Equal(t, &types.MetadataState{ID: "cdc-2", State: `{"lsn":"1/10"}`, FullRefreshCommittedIDs: []string{"backfill-a", "backfill-b"}, DedupInserts: &dedupOff}, state)
}

// TestMetadataUnknownFields: a field neither side knows (a later version's) is no error. It is
// dropped on the next write, as earlier versions drop it.
func TestMetadataUnknownFields(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())
	memoryBucket.put(table.metadataObjectKey(), []byte(`{"state":"s","full_refresh_committed_ids":["x"],"added_later":{"k":[1,2]}}`))

	writer, state := newWriter(t, table, "backfill", true)
	require.Equal(t, &types.MetadataState{State: "s", FullRefreshCommittedIDs: []string{"x"}}, state)
	require.NoError(t, writer.Commit(ctx, nil))
	require.NotContains(t, string(memoryBucket.get(table.metadataObjectKey())), "added_later")
}

// TestV2MetadataReadsInTodaysStruct decodes every file this writer writes (metadata.json, both
// finish.json kinds) strictly into the struct earlier versions use: no field they don't know.
func TestV2MetadataReadsInTodaysStruct(t *testing.T) {
	ctx := context.Background()
	memoryBucket := newMemoryS3()
	table := openTable(t, newS3Destination(t, memoryBucket, ""), testSettings())

	backfill, _ := newWriter(t, table, "backfill", true)
	write(t, backfill, testRows(0, 2)...)
	require.NoError(t, backfill.Commit(ctx, nil))
	cdcWriter, _ := newWriter(t, table, "cdc", false)
	write(t, cdcWriter, testRows(2, 2)...)
	dedupOn := true
	require.NoError(t, cdcWriter.Commit(ctx, &types.MetadataState{ID: "cdc", State: `{"lsn":"1/1"}`, DedupInserts: &dedupOn}))

	strict := func(data []byte, into any) {
		t.Helper()
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.DisallowUnknownFields()
		require.NoError(t, decoder.Decode(into), "%s", data)
	}
	var meta types.MetadataState
	strict(memoryBucket.get(table.metadataObjectKey()), &meta)
	require.Equal(t, []string{"backfill"}, meta.FullRefreshCommittedIDs)
	require.Equal(t, "cdc", meta.ID)

	// finish.json bytes match earlier versions': backfill {"thread_id": ID}, CDC the state's JSON.
	backfillFinish := memoryBucket.lastWritten(table.backfillFinishObjectKey("backfill"))
	require.JSONEq(t, `{"thread_id":"backfill"}`, string(backfillFinish))
	var thread struct {
		ThreadID string `json:"thread_id"` // parquet2PCBackfillFinish's one field
	}
	strict(backfillFinish, &thread)
	require.Equal(t, "backfill", thread.ThreadID)
	streamFinish := memoryBucket.lastWritten(table.sharedFinishObjectKey())
	require.JSONEq(t, `{"id":"cdc","state":"{\"lsn\":\"1/1\"}","dedup_inserts":true}`, string(streamFinish))
	var stream types.MetadataState
	strict(streamFinish, &stream)
	require.Empty(t, memoryBucket.keys(table.stagingRootPrefix()), "both finish.json files were removed after their commit")
}

func TestFinishRecord(t *testing.T) {
	finish, err := newFinishRecord(true, "backfill", nil)
	require.NoError(t, err)
	require.True(t, finish.backfill)
	require.Equal(t, "backfill", finish.threadID)
	require.JSONEq(t, `{"thread_id":"backfill"}`, string(finish.data))

	_, err = newFinishRecord(false, "cdc", nil)
	require.ErrorContains(t, err, "cannot commit parquet CDC or incremental files without metadata state")
	_, err = newFinishRecord(false, "cdc", &types.MetadataState{})
	require.ErrorContains(t, err, "cannot commit parquet CDC or incremental files without metadata state")

	state := &types.MetadataState{State: map[string]any{"lsn": "1/1"}}
	finish, err = newFinishRecord(false, "cdc", state)
	require.NoError(t, err)
	require.False(t, finish.backfill)
	require.Equal(t, map[string]any{"lsn": "1/1"}, finish.state.State)
}

func TestMergeState(t *testing.T) {
	tests := []struct {
		name    string
		current any
		next    any
		want    any
	}{
		{name: "objects merge, next wins", current: `{"a":1,"b":2}`, next: `{"b":3,"c":4}`, want: `{"a":1,"b":3,"c":4}`},
		{name: "big numbers keep their digits", current: `{"a":12345678901234567890}`, next: `{"b":1}`, want: `{"a":12345678901234567890,"b":1}`},
		{name: "not JSON: next replaces", current: `x`, next: `{"b":1}`, want: `{"b":1}`},
		{name: "not a string: next replaces", current: map[string]any{"a": 1}, next: `{"b":1}`, want: `{"b":1}`},
		{name: "a JSON array: next replaces", current: `[1]`, next: `{"b":1}`, want: `{"b":1}`},
		{name: "nothing yet", current: nil, next: `{"b":1}`, want: `{"b":1}`},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := mergeState(test.current, test.next)
			require.NoError(t, err)
			if text, ok := test.want.(string); ok && text != "" && text[0] == '{' {
				require.JSONEq(t, text, got.(string))
				return
			}
			require.Equal(t, test.want, got)
		})
	}
}
