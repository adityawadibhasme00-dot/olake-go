package pipeline

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/errs"
)

// newPool opens a Pool on engine without the test cleanups: for the tests that expect NewPool to fail.
func newPool(engine *fakeEngine, streams ...types.StreamInterface) (*Pool, error) {
	return NewPool(context.Background(), engine, streams, 10)
}

// A bad filter is a config error: it fails before the engine validates, checks or opens anything.
func TestNewPoolBadFilterFailsFirst(t *testing.T) {
	badFilterStream := testStream("bad", nil)
	badFilterStream.StreamMetadata.Filter = "this is not a filter"
	engine := &fakeEngine{}
	_, err := newPool(engine, testStream("good", nil), badFilterStream)
	require.ErrorContains(t, err, "stream[db.bad]: failed to parse filter")
	failure := errs.From(err)
	assert.Equal(t, errs.ConfigInvalid, failure.Category)
	assert.Equal(t, codeFilterInvalid, failure.Code)
	assert.Equal(t, []string{"validate db.good"}, engine.eventList(), "nothing checked or opened")
}

// Settings no destination can write fail before the engine checks or opens anything.
func TestNewPoolInvalidSettingsFailBeforeCheck(t *testing.T) {
	rawStream := testStream("raw", nil, withRaw(), withPartition("{data,identity}"))
	engine := &fakeEngine{}
	_, err := newPool(engine, rawStream)
	require.ErrorContains(t, err, `partition column "data" is the data column`)
	assert.Empty(t, engine.eventList())
}

func TestNewPoolEngineValidateError(t *testing.T) {
	engine := &fakeEngine{validateErr: errBoom}
	_, err := newPool(engine, testStream("a", nil))
	require.ErrorIs(t, err, errBoom)
	assert.Equal(t, []string{"validate db.a"}, engine.eventList())
}

func TestNewPoolCheckError(t *testing.T) {
	engine := &fakeEngine{checkErr: errBoom}
	_, err := newPool(engine, testStream("a", nil), testStream("b", nil))
	require.ErrorIs(t, err, errBoom)
	assert.ErrorContains(t, err, "failed to test destination")
	assert.Equal(t, []string{"validate db.a", "validate db.b", "check"}, engine.eventList(), "no table opened")
}

func TestNewPoolValidatesEveryStreamOnceAndOpensEveryTable(t *testing.T) {
	parsedStream, rawStream := testStream("a", map[string]types.DataType{"x": types.Int64}), testStream("b", nil, withRaw())
	engine := &fakeEngine{}
	pool, err := newPool(engine, parsedStream, rawStream, parsedStream) // a stream listed twice gets one table
	require.NoError(t, err)
	require.Len(t, engine.validated, 2)
	assert.Len(t, pool.tables, 2)
	for index, stream := range []*types.ConfiguredStream{parsedStream, rawStream} {
		want, err := stream.TableSettings()
		require.NoError(t, err)
		assert.Equal(t, want.Table, engine.validated[index].Table)
		require.Contains(t, pool.tables, stream.ID())
		assert.Equal(t, stream.ID(), pool.tables[stream.ID()].StreamID())
		require.NotNil(t, engine.table(stream.ID()))
		assert.Equal(t, want.Table, engine.table(stream.ID()).settings.Table)
	}
	assert.Equal(t, 10, pool.batchRecords)
	assert.NotContains(t, engine.eventList(), "destination close", "the Pool never closes the engine: its caller does")
}

func TestNewPoolOpenTableError(t *testing.T) {
	streams := []types.StreamInterface{testStream("a", nil), testStream("b", nil), testStream("c", nil)}
	engine := &fakeEngine{openErr: map[string]error{"db.b": errBoom}}
	_, err := newPool(engine, streams...)
	require.ErrorIs(t, err, errBoom)
	assert.ErrorContains(t, err, "failed to open table for stream[db.b]")
}

func TestNewPoolOpenTablePanicIsRecovered(t *testing.T) {
	engine := &fakeEngine{openPanic: "db.p"}
	_, err := newPool(engine, testStream("ok", nil), testStream("p", nil))
	require.ErrorContains(t, err, "panic in open table[db.p]: open table exploded")
	assert.Equal(t, errs.InternalError, errs.From(err).Category)
}

func TestPoolLogMetricsReadsEveryTable(t *testing.T) {
	engine := &fakeEngine{}
	firstStream, secondStream := testStream("one", map[string]types.DataType{"v": types.Int64}), testStream("two", nil)
	pool := newTestPool(t, engine, 10, firstStream, secondStream)
	thread := newTestThread(t, pool, firstStream, ThreadOptions{})
	pushRows(t, thread, 0, 3, 1)
	require.NoError(t, thread.Close(context.Background(), nil))

	pool.LogMetrics()
	assert.Equal(t, int64(1), pool.tables[firstStream.ID()].Metrics().Batches.Load())
	assert.Zero(t, pool.tables[secondStream.ID()].Metrics().Batches.Load())
}

func TestPoolStats(t *testing.T) {
	stream := testStream("stats", nil)
	pool := newTestPool(t, &fakeEngine{}, 10, stream)
	pool.AddRecordsToSyncStats(40)
	pool.AddRecordsToSyncStats(2)
	assert.Equal(t, int64(42), pool.GetStats().TotalRecordsToSync.Load())
	assert.Same(t, pool.GetStats(), pool.GetStats())
}
