package pipeline

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/errs"
)

var errBoom = errors.New("boom")

// recordSizes is the row count of every record a Writer got, in order.
func recordSizes(writer *fakeWriter) []int64 {
	result := make([]int64, len(writer.records))
	for recordIndex, record := range writer.records {
		result[recordIndex] = record.NumRows()
	}
	return result
}

// pushRows pushes count rows with IDs from..from+count-1, each of sourceBytes bytes.
func pushRows(t *testing.T, thread *Thread, from, count int, sourceBytes int64) {
	t.Helper()
	for rowID := from; rowID < from+count; rowID++ {
		require.NoError(t, thread.Push(context.Background(), testRecord(rowID, "c", map[string]any{"v": int64(rowID)}), sourceBytes))
	}
}

// assertNoStats checks that the pool's counters hold nothing: every unit rolled back.
func assertNoStats(t *testing.T, pool *Pool) {
	t.Helper()
	stats := pool.GetStats()
	assert.Zero(t, stats.ReadCount.Load())
	assert.Zero(t, stats.BytesRead.Load())
	assert.Zero(t, stats.RecordsFiltered.Load())
	assert.Zero(t, stats.ThreadCount.Load())
}

func TestThreadFlushByRows(t *testing.T) {
	stream := testStream("rows", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 3, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{ThreadID: "t1"})
	pushRows(t, thread, 0, 7, 10)

	stats := pool.GetStats() // live while the unit runs
	assert.Equal(t, int64(7), stats.ReadCount.Load())
	assert.Equal(t, int64(70), stats.BytesRead.Load())
	assert.Equal(t, int64(1), stats.ThreadCount.Load())

	require.NoError(t, thread.Close(context.Background(), &types.MetadataState{}))
	table := engine.table(stream.ID())
	writer := table.writerList()[0]
	assert.Equal(t, []int64{3, 3, 1}, recordSizes(writer), "two full batches, then the partial one at Close")
	assert.Equal(t, consecutiveIDs(0, 7), olakeIDs(committedRows(table)))
	assert.Equal(t, int64(7), stats.ReadCount.Load())
	assert.Equal(t, int64(70), stats.BytesRead.Load())
	assert.Zero(t, stats.ThreadCount.Load())
	assert.False(t, writer.overlap.Load())

	metrics := pool.tables[stream.ID()].Metrics()
	assert.Equal(t, int64(3), metrics.Batches.Load())
	assert.Equal(t, int64(7), metrics.Rows.Load())
	assert.Equal(t, int64(3), metrics.Records.Load())
}

func TestThreadFlushByBytes(t *testing.T) {
	stream := testStream("bytes", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 1000, stream)
	require.Equal(t, constants.MaxDestinationBatchBytes, pool.batchBytes)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	half := constants.MaxDestinationBatchBytes / 2
	pushRows(t, thread, 0, 5, half) // two rows reach the byte limit
	require.NoError(t, thread.Close(context.Background(), &types.MetadataState{}))
	table := engine.table(stream.ID())
	assert.Equal(t, []int64{2, 2, 1}, recordSizes(table.writerList()[0]))
	assert.Equal(t, consecutiveIDs(0, 5), olakeIDs(committedRows(table)))
	assert.Equal(t, 5*half, pool.GetStats().BytesRead.Load())
}

func TestThreadBatchSizeBelowOneFlushesEveryRow(t *testing.T) {
	stream := testStream("one", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 0, stream)
	assert.Equal(t, 1, pool.batchRecords)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	pushRows(t, thread, 0, 3, 1)
	require.NoError(t, thread.Close(context.Background(), nil))
	assert.Equal(t, []int64{1, 1, 1}, recordSizes(engine.table(stream.ID()).writerList()[0]))
}

func TestThreadCloseCommitsStateAndNextThreadReadsIt(t *testing.T) {
	stream := testStream("state", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 10, stream)
	thread, previousState, err := pool.NewThread(context.Background(), stream, ThreadOptions{ThreadID: "t1", Backfill: true})
	require.NoError(t, err)
	assert.Nil(t, previousState)
	pushRows(t, thread, 0, 4, 1)
	state := &types.MetadataState{}
	require.NoError(t, thread.Close(context.Background(), state))

	table := engine.table(stream.ID())
	writer := table.writerList()[0]
	assert.Equal(t, destination.WriterOptions{ThreadID: "t1", Backfill: true}, writer.options)
	assert.Equal(t, 1, writer.commits)
	assert.Zero(t, writer.aborts)
	require.Len(t, table.commits(), 1)
	assert.Equal(t, "t1", table.commits()[0].id)
	assert.Same(t, state, table.commits()[0].state)

	secondThread, previousState, err := pool.NewThread(context.Background(), stream, ThreadOptions{ThreadID: "t2"})
	require.NoError(t, err)
	assert.Same(t, state, previousState, "the next unit reads the committed state")
	require.NoError(t, secondThread.Close(context.Background(), nil))
}

func TestThreadEmptyUnitCommits(t *testing.T) {
	stream := testStream("empty", nil)
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 10, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	require.NoError(t, thread.Close(context.Background(), &types.MetadataState{}))
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.writes)
	assert.Equal(t, 1, writer.commits)
}

func TestThreadWriterErrorSurfacesOnPush(t *testing.T) {
	stream := testStream("pusherr", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.failWriteAt, writer.writeErr = 1, errBoom }}
	pool := newTestPool(t, engine, 1, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	require.NoError(t, thread.Push(context.Background(), testRecord(0, "c", map[string]any{"v": int64(0)}), 1))
	// The next batch starts only after the first one failed, so by the third
	// push Push returns the error.
	var err error
	for rowID := 1; rowID <= 2 && err == nil; rowID++ {
		err = thread.Push(context.Background(), testRecord(rowID, "c", map[string]any{"v": int64(rowID)}), 1)
	}
	require.ErrorIs(t, err, errBoom)
	assert.ErrorContains(t, err, "failed to write records: boom")

	err = thread.Close(context.Background(), &types.MetadataState{})
	require.ErrorIs(t, err, errBoom)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
	assert.Equal(t, 1, writer.writes, "no write after the first error")
	assertNoStats(t, pool)
}

func TestThreadWriterErrorSurfacesOnClose(t *testing.T) {
	stream := testStream("closeerr", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.failWriteAt, writer.writeErr = 1, errBoom }}
	pool := newTestPool(t, engine, 100, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	pushRows(t, thread, 0, 3, 5) // stays pending: Close sends it
	err := thread.Close(context.Background(), &types.MetadataState{})
	require.ErrorIs(t, err, errBoom)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
	assert.Empty(t, engine.table(stream.ID()).commits())
	assertNoStats(t, pool)
}

func TestThreadWriteFailureInLaterPartReleasesTheRest(t *testing.T) {
	withGOMAXPROCS(t, 4)
	stream := testStream("parterr", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.failWriteAt, writer.writeErr = 2, errBoom }}
	pool := newTestPool(t, engine, 1024, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	pushRows(t, thread, 0, 1024, 1) // one batch of four parts; the second Write fails
	err := thread.Close(context.Background(), nil)
	require.ErrorIs(t, err, errBoom)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Equal(t, 2, writer.writes)
	assert.Equal(t, 1, writer.aborts)
	// The checked allocator, at cleanup, proves parts 3 and 4 were released.
}

func TestThreadCanceledContextAbortsNotCommits(t *testing.T) {
	stream := testStream("cancel", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 100, stream)
	ctx, cancel := context.WithCancel(context.Background())
	thread, _, err := pool.NewThread(ctx, stream, ThreadOptions{})
	require.NoError(t, err)
	pushRows(t, thread, 0, 3, 1)
	cancel()
	require.ErrorIs(t, thread.Push(ctx, testRecord(3, "c", nil), 1), context.Canceled)

	err = thread.Close(ctx, &types.MetadataState{})
	require.ErrorIs(t, err, context.Canceled)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
	assert.Zero(t, writer.writes, "the pending batch is never sent once ctx is canceled")
	assertNoStats(t, pool)
}

func TestThreadCommitFailureAborts(t *testing.T) {
	commitErr := errors.New("lost the race")
	cases := []struct {
		testName string
		abortErr error
		want     []string
	}{
		{"abort succeeds", nil, []string{"failed to commit: lost the race"}},
		{"abort fails too", errors.New("abort broke"), []string{"failed to commit: lost the race", "failed to abort: abort broke"}},
	}
	for _, testCase := range cases {
		t.Run(testCase.testName, func(t *testing.T) {
			stream := testStream("commit", map[string]types.DataType{"v": types.Int64})
			engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.commitErr, writer.abortErr = commitErr, testCase.abortErr }}
			pool := newTestPool(t, engine, 10, stream)
			thread := newTestThread(t, pool, stream, ThreadOptions{})
			pushRows(t, thread, 0, 3, 1)
			err := thread.Close(context.Background(), &types.MetadataState{})
			require.ErrorIs(t, err, commitErr)
			for _, want := range testCase.want {
				assert.ErrorContains(t, err, want)
			}
			writer := engine.table(stream.ID()).writerList()[0]
			assert.Equal(t, 1, writer.commits)
			assert.Equal(t, 1, writer.aborts)
			assertNoStats(t, pool)
		})
	}
}

func TestThreadStatsRollBackOnlyTheFailedUnit(t *testing.T) {
	stream := testStream("rollback", map[string]types.DataType{"v": types.Int64},
		withFilter("", types.FilterCondition{Column: "v", Operator: ">=", Value: 2.0}))
	var writersMade int
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) {
		writersMade++
		if writersMade == 2 { // the second unit fails at commit
			writer.commitErr = errBoom
		}
	}}
	pool := newTestPool(t, engine, 2, stream)
	committingThread := newTestThread(t, pool, stream, ThreadOptions{Filter: destination.FilterOptions{Apply: true}})
	failingThread := newTestThread(t, pool, stream, ThreadOptions{Filter: destination.FilterOptions{Apply: true}})
	assert.Equal(t, int64(2), pool.GetStats().ThreadCount.Load())
	pushRows(t, committingThread, 0, 5, 3)
	pushRows(t, failingThread, 0, 4, 7)
	stats := pool.GetStats()
	require.NoError(t, committingThread.Close(context.Background(), nil))
	require.ErrorIs(t, failingThread.Close(context.Background(), nil), errBoom)
	assert.Equal(t, int64(5), stats.ReadCount.Load())
	assert.Equal(t, int64(15), stats.BytesRead.Load())
	assert.Equal(t, int64(2), stats.RecordsFiltered.Load(), "rows 0 and 1 of the committed unit")
	assert.Zero(t, stats.ThreadCount.Load())
}

func TestThreadPanicInWriterIsRecovered(t *testing.T) {
	stream := testStream("panic", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.panicWriteAt = 1 }}
	pool := newTestPool(t, engine, 2, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{ThreadID: "p1"})
	pushRows(t, thread, 0, 2, 1) // the batch whose Write panics
	// The next push returns the recovered panic once the batch has failed; until then it is
	// accepted, and Close drops it.
	_ = thread.Push(context.Background(), testRecord(2, "c", map[string]any{"v": int64(2)}), 1)
	err := thread.Close(context.Background(), &types.MetadataState{})
	require.ErrorContains(t, err, "panic in thread[p1]: writer exploded")
	failure := errs.From(err)
	assert.Equal(t, errs.InternalError, failure.Category)
	assert.Equal(t, "destination.panic_recovered", failure.Code)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
	assertNoStats(t, pool)
}

// resolverEngine gives every Writer a TOAST resolver configured by setup.
func resolverEngine(setup func(resolver *resolvingWriter)) (*fakeEngine, *[]*resolvingWriter) {
	var made []*resolvingWriter
	engine := &fakeEngine{resolver: func(writer *fakeWriter) destination.Writer {
		resolver := &resolvingWriter{fakeWriter: writer, values: map[string]any{"big": "filled"}}
		setup(resolver)
		made = append(made, resolver)
		return resolver
	}}
	return engine, &made
}

// toastRow is a row whose "big" column is unavailable.
func toastRow(id int) types.RawRecord {
	record := testRecord(id, "u", map[string]any{"v": int64(id)})
	record.UnavailableColumns = []string{"big"}
	return record
}

func TestThreadValueResolverPartialFills(t *testing.T) {
	stream := testStream("toast", map[string]types.DataType{"v": types.Int64, "big": types.String})
	engine, made := resolverEngine(func(resolver *resolvingWriter) { resolver.prefix = 2 })
	pool := newTestPool(t, engine, 5, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	for rowID := range 5 {
		require.NoError(t, thread.Push(context.Background(), toastRow(rowID), 1))
	}
	require.NoError(t, thread.Close(context.Background(), &types.MetadataState{}))

	resolver := (*made)[0]
	assert.Equal(t, [][]string{{"0", "1", "2", "3", "4"}, {"2", "3", "4"}, {"4"}}, resolver.calls,
		"each call gets the rows the last one didn't fill")
	assert.Equal(t, []int64{2, 2, 1}, recordSizes(resolver.fakeWriter), "each filled prefix is converted and written")
	rows := committedRows(engine.table(stream.ID()))
	require.Len(t, rows, 5)
	for rowIndex, got := range rows {
		assert.Equal(t, "filled", got["big"], "row %d", rowIndex)
		assert.Equal(t, int64(rowIndex), got["v"])
	}
	assert.Positive(t, pool.tables[stream.ID()].Metrics().FillUnavailable.Load())
}

func TestThreadValueResolverWholeBatch(t *testing.T) {
	stream := testStream("toastall", map[string]types.DataType{"v": types.Int64, "big": types.String})
	engine, made := resolverEngine(func(*resolvingWriter) {})
	pool := newTestPool(t, engine, 3, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	pushRows(t, thread, 0, 4, 1) // nothing to fill: the resolver is still called for every batch
	require.NoError(t, thread.Close(context.Background(), nil))
	assert.Len(t, (*made)[0].calls, 2)
	assert.Equal(t, []int64{3, 1}, recordSizes((*made)[0].fakeWriter))
}

func TestThreadValueResolverFailures(t *testing.T) {
	zero, tooMany := 0, 9
	cases := []struct {
		testName string
		setup    func(resolver *resolvingWriter)
		want     string
	}{
		{"error", func(resolver *resolvingWriter) { resolver.err = errBoom }, "failed to recover unavailable values: boom"},
		{"no progress", func(resolver *resolvingWriter) { resolver.count = &zero }, "value resolver filled 0 of 3 records"},
		{"more than asked", func(resolver *resolvingWriter) { resolver.count = &tooMany }, "value resolver filled 9 of 3 records"},
	}
	for _, testCase := range cases {
		t.Run(testCase.testName, func(t *testing.T) {
			stream := testStream("toastfail", map[string]types.DataType{"v": types.Int64, "big": types.String})
			engine, made := resolverEngine(testCase.setup)
			pool := newTestPool(t, engine, 3, stream)
			thread := newTestThread(t, pool, stream, ThreadOptions{})
			for rowID := range 3 {
				_ = thread.Push(context.Background(), toastRow(rowID), 1)
			}
			err := thread.Close(context.Background(), nil)
			require.ErrorContains(t, err, testCase.want)
			resolver := (*made)[0]
			assert.Len(t, resolver.calls, 1, "a failed batch is not retried")
			assert.Zero(t, resolver.writes)
			assert.Equal(t, 1, resolver.aborts)
			assertNoStats(t, pool)
		})
	}
}

// Push waits while one batch is being written and another is waiting: at most two batches per
// Thread.
func TestThreadBackpressure(t *testing.T) {
	stream := testStream("pressure", map[string]types.DataType{"v": types.Int64})
	block, writing := make(chan struct{}), make(chan struct{}, 8)
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.block, writer.writing = block, writing }}
	pool := newTestPool(t, engine, 1, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	pushRows(t, thread, 0, 1, 1) // its Write blocks
	<-writing

	pushed := make(chan error, 1)
	go func() {
		pushed <- thread.Push(context.Background(), testRecord(1, "c", map[string]any{"v": int64(1)}), 1)
	}()
	select {
	case err := <-pushed:
		t.Fatalf("Push returned (%v) while a batch was being written", err)
	case <-time.After(50 * time.Millisecond):
	}
	close(block)
	require.NoError(t, <-pushed)
	require.NoError(t, thread.Close(context.Background(), nil))
	assert.Equal(t, consecutiveIDs(0, 2), olakeIDs(committedRows(engine.table(stream.ID()))))
}

func TestThreadBlockedPushReturnsOnCancel(t *testing.T) {
	stream := testStream("pressurecancel", map[string]types.DataType{"v": types.Int64})
	block, writing := make(chan struct{}), make(chan struct{}, 8)
	defer close(block)
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.block, writer.writing = block, writing }}
	pool := newTestPool(t, engine, 1, stream)
	ctx, cancel := context.WithCancel(context.Background())
	thread, _, err := pool.NewThread(ctx, stream, ThreadOptions{})
	require.NoError(t, err)
	require.NoError(t, thread.Push(ctx, testRecord(0, "c", nil), 1))
	<-writing

	pushed := make(chan error, 1)
	go func() { pushed <- thread.Push(ctx, testRecord(1, "c", nil), 1) }()
	time.Sleep(20 * time.Millisecond) // let Push wait for the batch before
	cancel()
	// The running Write sees the same ctx and gives up, so neither Push nor Close waits on block.
	<-pushed // its batch is never written: the next call returns the error
	require.ErrorIs(t, thread.Push(ctx, testRecord(2, "c", nil), 1), context.Canceled)
	err = thread.Close(ctx, nil)
	require.ErrorIs(t, err, context.Canceled)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
	assertNoStats(t, pool)
}

// A batch that waits while the one before it fails is never written.
func TestThreadWaitingBatchIsNotWrittenAfterAnError(t *testing.T) {
	stream := testStream("waiting", map[string]types.DataType{"v": types.Int64})
	block, writing := make(chan struct{}), make(chan struct{}, 8)
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) {
		writer.block, writer.writing, writer.failWriteAt, writer.writeErr = block, writing, 1, errBoom
	}}
	pool := newTestPool(t, engine, 1, stream)
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	pushRows(t, thread, 0, 1, 1)
	<-writing

	pushed := make(chan error, 1)
	go func() { pushed <- thread.Push(context.Background(), testRecord(1, "c", nil), 1) }()
	time.Sleep(20 * time.Millisecond) // let Push wait for the batch before
	close(block)
	<-pushed
	require.ErrorIs(t, thread.Push(context.Background(), testRecord(2, "c", nil), 1), errBoom)
	require.ErrorIs(t, thread.Close(context.Background(), &types.MetadataState{}), errBoom)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Equal(t, 1, writer.writes, "no write after the first error")
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
	assertNoStats(t, pool)
}

// NewThread's context ended but Close's didn't: the pending rows can't be written, so nothing
// commits.
func TestThreadUnwrittenRowsNeverCommit(t *testing.T) {
	stream := testStream("unwritten", map[string]types.DataType{"v": types.Int64})
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 2, stream)
	ctx, cancel := context.WithCancel(context.Background())
	thread, _, err := pool.NewThread(ctx, stream, ThreadOptions{})
	require.NoError(t, err)
	pushRows(t, thread, 0, 1, 1)
	cancel()
	require.ErrorIs(t, thread.Close(context.Background(), &types.MetadataState{}), context.Canceled)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Zero(t, writer.commits)
	assert.Equal(t, 1, writer.aborts)
	assertNoStats(t, pool)
}

// A Thread canceled because another one failed reports the cancel, not the other's error.
func TestThreadCanceledByAnotherReportsCanceled(t *testing.T) {
	stream := testStream("sibling", map[string]types.DataType{"v": types.Int64})
	writing := make(chan struct{}, 8)
	// The running Write finishes in spite of the cancel, so the batch that waits is the first to see it.
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.writing, writer.writeDelay = writing, 60*time.Millisecond }}
	pool := newTestPool(t, engine, 1, stream)
	ctx, cancel := context.WithCancelCause(context.Background())
	thread, _, err := pool.NewThread(ctx, stream, ThreadOptions{})
	require.NoError(t, err)
	require.NoError(t, thread.Push(ctx, testRecord(0, "c", nil), 1))
	<-writing

	pushed := make(chan error, 1)
	go func() { pushed <- thread.Push(ctx, testRecord(1, "c", nil), 1) }()
	time.Sleep(20 * time.Millisecond) // let Push wait for the batch before
	cancel(errBoom)
	assert.NotErrorIs(t, <-pushed, errBoom)
	err = thread.Push(ctx, testRecord(2, "c", nil), 1)
	require.ErrorIs(t, err, context.Canceled)
	assert.NotErrorIs(t, err, errBoom)
	err = thread.Close(ctx, nil)
	require.ErrorIs(t, err, context.Canceled)
	assert.NotErrorIs(t, err, errBoom)
	writer := engine.table(stream.ID()).writerList()[0]
	assert.Equal(t, 1, writer.writes, "the batch that waited is not written")
	assert.Zero(t, writer.commits)
}

func TestNewThreadErrors(t *testing.T) {
	stream := testStream("known", nil)
	engine := &fakeEngine{}
	pool := newTestPool(t, engine, 10, stream)
	_, _, err := pool.NewThread(context.Background(), testStream("unknown", nil), ThreadOptions{})
	require.ErrorContains(t, err, "stream [db.unknown] is not part of this sync")

	engine.newWriterCheck = func(*fakeTable) error { return errBoom }
	_, _, err = pool.NewThread(context.Background(), stream, ThreadOptions{})
	require.ErrorIs(t, err, errBoom)
	assert.ErrorContains(t, err, "failed to create writer for stream[db.known]")
	assert.Zero(t, pool.GetStats().ThreadCount.Load())
}

// Many Threads of several streams run at once on one Pool, as backfill units and CDC do. Run
// with -race: the race detector and the Writer overlap check prove no Writer is used by two
// goroutines and the shared counters stay exact.
func TestManyThreadsOnOnePool(t *testing.T) {
	const streams, threadsPerStream, rowsPerThread = 3, 6, 120
	var allStreams []types.StreamInterface
	for streamIndex := range streams {
		options := []streamOption{}
		if streamIndex == 0 {
			options = append(options, withFilter("", types.FilterCondition{Column: "v", Operator: "<", Value: 60.0}))
		}
		allStreams = append(allStreams, testStream(fmt.Sprintf("s%d", streamIndex), map[string]types.DataType{"v": types.Int64}, options...))
	}
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) { writer.writeDelay = 100 * time.Microsecond }}
	pool := newTestPool(t, engine, 25, allStreams...)

	var wg sync.WaitGroup
	threadErrors := make(chan error, streams*threadsPerStream)
	for _, stream := range allStreams {
		for threadIndex := range threadsPerStream {
			wg.Go(func() {
				thread, _, err := pool.NewThread(context.Background(), stream, ThreadOptions{
					ThreadID: fmt.Sprintf("%s-%d", stream.ID(), threadIndex), Filter: destination.FilterOptions{Apply: true}})
				if err != nil {
					threadErrors <- err
					return
				}
				for rowID := range rowsPerThread {
					if err := thread.Push(context.Background(), testRecord(rowID, "c", map[string]any{"v": int64(rowID)}), 2); err != nil {
						threadErrors <- err
						break
					}
				}
				if err := thread.Close(context.Background(), &types.MetadataState{}); err != nil {
					threadErrors <- err
				}
			})
		}
	}
	wg.Wait()
	close(threadErrors)
	for err := range threadErrors {
		require.NoError(t, err)
	}

	for streamIndex, stream := range allStreams {
		table := engine.table(stream.ID())
		units := table.commits()
		require.Len(t, units, threadsPerStream)
		perUnit := rowsPerThread
		if streamIndex == 0 {
			perUnit = 60
		}
		for _, unit := range units {
			assert.Equal(t, consecutiveIDs(0, perUnit), olakeIDs(recordRows(unit.records)), "unit %s keeps source order", unit.id)
		}
		for _, writer := range table.writerList() {
			assert.False(t, writer.overlap.Load(), "writer of %s used by two goroutines", stream.ID())
		}
	}
	stats := pool.GetStats()
	assert.Equal(t, int64(streams*threadsPerStream*rowsPerThread), stats.ReadCount.Load())
	assert.Equal(t, int64(2*streams*threadsPerStream*rowsPerThread), stats.BytesRead.Load())
	assert.Equal(t, int64(threadsPerStream*60), stats.RecordsFiltered.Load())
	assert.Zero(t, stats.ThreadCount.Load())
}

// A failed unit is retried as the driver does it: a new Thread on the same table, which reads
// the last committed state and writes the rows again. Only the retry's rows are committed.
func TestThreadRetryAfterFailedUnit(t *testing.T) {
	stream := testStream("retry", map[string]types.DataType{"v": types.Int64})
	var writers int
	engine := &fakeEngine{writerSetup: func(writer *fakeWriter) {
		writers++
		switch writers {
		case 2:
			writer.failWriteAt, writer.writeErr = 1, errBoom
		case 3:
			writer.commitErr = errBoom
		}
	}}
	pool := newTestPool(t, engine, 2, stream)
	first := &types.MetadataState{}
	thread := newTestThread(t, pool, stream, ThreadOptions{})
	pushRows(t, thread, 0, 2, 1)
	require.NoError(t, thread.Close(context.Background(), first))

	for attempt := 2; attempt <= 4; attempt++ {
		thread, previousState, err := pool.NewThread(context.Background(), stream, ThreadOptions{ThreadID: fmt.Sprintf("attempt-%d", attempt)})
		require.NoError(t, err)
		assert.Same(t, first, previousState, "attempt %d reads the last committed state", attempt)
		for rowID := 2; rowID < 5; rowID++ {
			if err := thread.Push(context.Background(), testRecord(rowID, "c", map[string]any{"v": int64(rowID)}), 1); err != nil {
				break
			}
		}
		err = thread.Close(context.Background(), &types.MetadataState{})
		if attempt < 4 {
			require.ErrorIs(t, err, errBoom)
			continue
		}
		require.NoError(t, err)
	}
	table := engine.table(stream.ID())
	units := table.commits()
	require.Len(t, units, 2)
	assert.Equal(t, "attempt-4", units[1].id)
	assert.Equal(t, consecutiveIDs(0, 5), olakeIDs(committedRows(table)))
	assert.Equal(t, int64(5), pool.GetStats().ReadCount.Load(), "failed attempts are rolled back")
	assert.Zero(t, pool.GetStats().ThreadCount.Load())
}
