package pipeline

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"runtime"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/typeutils"
)

const fieldIDKey = "PARQUET:field_id"

// testPartRows is the destination's part size: a batch of this many rows or more is converted in
// more than one part.
const testPartRows = 256

// prepare converts rows the way the Thread does, with no filter.
func (t *Thread) prepare(ctx context.Context, rows []types.RawRecord) ([]arrow.RecordBatch, error) {
	return t.table.Prepare(ctx, t.writer, rows, destination.FilterOptions{})
}

// widenRule decides whether the fake table may change a column from one type to another.
type widenRule func(from, to arrow.DataType) bool

// anyWiden accepts every change, as Parquet's local merge does.
func anyWiden(_, _ arrow.DataType) bool { return true }

// icebergWiden accepts Iceberg's promotions only: int → long, float → double, decimal precision up.
func icebergWiden(from, to arrow.DataType) bool {
	switch {
	case from.ID() == arrow.INT32 && to.ID() == arrow.INT64, from.ID() == arrow.FLOAT32 && to.ID() == arrow.FLOAT64:
		return true
	case from.ID() == arrow.DECIMAL128 && to.ID() == arrow.DECIMAL128:
		fromDecimal, toDecimal := from.(*arrow.Decimal128Type), to.(*arrow.Decimal128Type)
		return fromDecimal.Scale == toDecimal.Scale && toDecimal.Precision > fromDecimal.Precision
	}
	return false
}

// fakeEngine is an in-memory destination: tables keep every record their Writers wrote and commit
// them with the state. Every knob is set before NewPool and read-only after.
type fakeEngine struct {
	validateErr    error
	checkErr       error
	openErr        map[string]error         // by stream ID
	openPanic      string                   // a stream ID whose OpenTable panics
	initial        map[string]*arrow.Schema // by stream ID: the table exists with this schema
	widen          widenRule                // nil: anyWiden
	ignoreAsk      bool                     // EvolveSchema answers with the current schema, unchanged
	writerSetup    func(writer *fakeWriter) // configures each new Writer
	resolver       func(writer *fakeWriter) destination.Writer
	newWriterCheck func(table *fakeTable) error // NewWriter fails with its error
	closeErr       error

	mu        sync.Mutex
	validated []types.TableSettings
	tables    map[string]*fakeTable
	events    []string
}

func (e *fakeEngine) event(format string, args ...any) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.events = append(e.events, fmt.Sprintf(format, args...))
}

func (e *fakeEngine) ValidateTable(settings types.TableSettings) error {
	e.mu.Lock()
	e.validated = append(e.validated, settings)
	e.mu.Unlock()
	e.event("validate %s", settings.Table.StreamID)
	return e.validateErr
}

func (e *fakeEngine) Check(context.Context) error {
	e.event("check")
	return e.checkErr
}

func (e *fakeEngine) OpenTable(_ context.Context, settings types.TableSettings) (destination.EngineTable, error) {
	streamID := settings.Table.StreamID
	if streamID == e.openPanic {
		panic("open table exploded")
	}
	if err := e.openErr[streamID]; err != nil {
		return nil, err
	}
	start := destination.StartingSchema(&settings)
	if schema, ok := e.initial[streamID]; ok {
		start = schema
	}
	table := &fakeTable{engine: e, settings: settings}
	fields := start.Fields()
	for fieldIndex := range fields {
		fields[fieldIndex] = table.withID(fields[fieldIndex])
	}
	table.schema.Store(arrow.NewSchema(fields, nil))
	e.mu.Lock()
	if e.tables == nil {
		e.tables = map[string]*fakeTable{}
	}
	e.tables[streamID] = table
	e.mu.Unlock()
	e.event("open %s", streamID)
	return table, nil
}

func (e *fakeEngine) DropTables(context.Context, []types.TableRef) error { return nil }

func (e *fakeEngine) Close(context.Context) error {
	e.event("destination close")
	return e.closeErr
}

func (e *fakeEngine) table(streamID string) *fakeTable {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.tables[streamID]
}

func (e *fakeEngine) eventList() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.events)
}

// release frees every record a Writer kept.
func (e *fakeEngine) release() {
	e.mu.Lock()
	tables := slices.Collect(maps.Values(e.tables))
	e.mu.Unlock()
	for _, table := range tables {
		table.mu.Lock()
		for _, writer := range table.writers {
			releaseRecords(writer.records)
			writer.records = nil
		}
		table.mu.Unlock()
	}
}

// committedUnit is one Writer's commit.
type committedUnit struct {
	id      string
	records []arrow.RecordBatch
	state   *types.MetadataState
}

type fakeTable struct {
	engine   *fakeEngine
	settings types.TableSettings
	schema   atomic.Pointer[arrow.Schema]

	mu        sync.Mutex
	nextID    int
	proposals []*arrow.Schema
	committed []committedUnit
	writers   []*fakeWriter
}

func (t *fakeTable) Schema() *arrow.Schema { return t.schema.Load() }

// withID gives a field the table's next field ID.
func (t *fakeTable) withID(schemaField arrow.Field) arrow.Field {
	t.nextID++
	schemaField.Metadata = arrow.MetadataFrom(map[string]string{fieldIDKey: strconv.Itoa(t.nextID)})
	return schemaField
}

func (t *fakeTable) NewWriter(_ context.Context, options destination.WriterOptions,
) (destination.Writer, *types.MetadataState, error) {
	if t.engine.newWriterCheck != nil {
		if err := t.engine.newWriterCheck(t); err != nil {
			return nil, nil, err
		}
	}
	writer := &fakeWriter{table: t, options: options}
	if t.engine.writerSetup != nil {
		t.engine.writerSetup(writer)
	}
	t.mu.Lock()
	t.writers = append(t.writers, writer)
	var state *types.MetadataState
	if count := len(t.committed); count > 0 {
		state = t.committed[count-1].state
	}
	t.mu.Unlock()
	if t.engine.resolver != nil {
		return t.engine.resolver(writer), state, nil
	}
	return writer, state, nil
}

// evolve applies what the table's rule allows, under the table's lock, and publishes a new
// schema pointer when something changed.
func (t *fakeTable) evolve(columns []arrow.Field) (*arrow.Schema, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.proposals = append(t.proposals, arrow.NewSchema(columns, nil))
	current := t.schema.Load()
	if t.engine.ignoreAsk {
		return current, nil
	}
	changes, err := destination.SchemaChanges(current, columns)
	if err != nil || len(changes) == 0 {
		return current, err
	}
	rule := t.engine.widen
	if rule == nil {
		rule = anyWiden
	}
	fields := current.Fields()
	for _, change := range changes {
		indexes := current.FieldIndices(change.Name)
		if len(indexes) == 0 {
			fields = append(fields, t.withID(change))
			continue
		}
		if !rule(fields[indexes[0]].Type, change.Type) {
			return nil, fmt.Errorf("column %s can't change from %s to %s", change.Name, fields[indexes[0]].Type, change.Type)
		}
		fields[indexes[0]].Type = change.Type
	}
	evolved := arrow.NewSchema(fields, nil)
	t.schema.Store(evolved)
	return evolved, nil
}

func (t *fakeTable) commits() []committedUnit {
	t.mu.Lock()
	defer t.mu.Unlock()
	return slices.Clone(t.committed)
}

func (t *fakeTable) proposalList() []*arrow.Schema {
	t.mu.Lock()
	defer t.mu.Unlock()
	return slices.Clone(t.proposals)
}

func (t *fakeTable) writerList() []*fakeWriter {
	t.mu.Lock()
	defer t.mu.Unlock()
	return slices.Clone(t.writers)
}

// fakeWriter keeps every record it is given. Its knobs are set by the engine's writerSetup,
// before the Thread uses it.
type fakeWriter struct {
	destination.NothingUnavailable

	table   *fakeTable
	options destination.WriterOptions

	failWriteAt  int   // 1-based Write call that fails with writeErr; 0 = none
	writeErr     error // returned by that Write
	panicWriteAt int   // 1-based Write call that panics; 0 = none
	commitErr    error
	abortErr     error
	evolveErr    error
	writeDelay   time.Duration
	block        chan struct{} // when set, every Write waits for it to close (or ctx)
	writing      chan struct{} // when set, gets a value each time a Write starts

	writeCtx  context.Context // the last Write's: a Writer may keep it for a file that is still open
	inUse     atomic.Int32
	overlap   atomic.Bool // two methods ran at the same time: a contract break
	records   []arrow.RecordBatch
	writes    int
	evolves   int
	commits   int
	aborts    int
	committed *types.MetadataState
}

// enter marks a method call; two at once break the contract.
func (w *fakeWriter) enter() func() {
	if w.inUse.Add(1) > 1 {
		w.overlap.Store(true)
	}
	return func() { w.inUse.Add(-1) }
}

func (w *fakeWriter) Write(ctx context.Context, record arrow.RecordBatch) error {
	defer w.enter()()
	w.writes++
	w.writeCtx = ctx
	if w.writing != nil {
		w.writing <- struct{}{}
	}
	if w.block != nil {
		select {
		case <-w.block:
		case <-ctx.Done():
			record.Release()
			return ctx.Err()
		}
	}
	if w.writeDelay > 0 {
		time.Sleep(w.writeDelay)
	}
	if w.writes == w.panicWriteAt {
		record.Release()
		panic("writer exploded")
	}
	if w.writes == w.failWriteAt {
		record.Release()
		return w.writeErr
	}
	if !w.publishedSchema(record.Schema()) {
		record.Release()
		return errors.New("record schema is not one the table published")
	}
	w.table.mu.Lock()
	w.records = append(w.records, record) // the Writer owns record
	w.table.mu.Unlock()
	return nil
}

// publishedSchema reports whether schema carries the table's field IDs: the current schema's or an
// earlier one's (every field of schema has an ID).
func (w *fakeWriter) publishedSchema(schema *arrow.Schema) bool {
	for _, schemaField := range schema.Fields() {
		if _, ok := schemaField.Metadata.GetValue(fieldIDKey); !ok {
			return false
		}
	}
	return true
}

func (w *fakeWriter) EvolveSchema(_ context.Context, columns []arrow.Field) (*arrow.Schema, error) {
	defer w.enter()()
	w.evolves++
	if w.evolveErr != nil {
		return nil, w.evolveErr
	}
	return w.table.evolve(columns)
}

func (w *fakeWriter) Commit(ctx context.Context, state *types.MetadataState) error {
	defer w.enter()()
	w.commits++
	if err := ctx.Err(); err != nil {
		return err
	}
	if w.writeCtx != nil && w.writeCtx.Err() != nil {
		return errors.New("Write's context ended before Commit")
	}
	if w.commitErr != nil {
		return w.commitErr
	}
	w.table.mu.Lock()
	defer w.table.mu.Unlock()
	w.committed = state
	w.table.committed = append(w.table.committed, committedUnit{id: w.options.ThreadID, records: w.records, state: state})
	return nil
}

func (w *fakeWriter) Abort(context.Context) error {
	defer w.enter()()
	w.aborts++
	return w.abortErr
}

// resolvingWriter is a fakeWriter with a TOAST resolver: it fills each record's unavailable
// columns from values, prefix records at a time.
type resolvingWriter struct {
	*fakeWriter
	prefix int
	err    error
	count  *int // when set, the answer overrides the count (to test a broken resolver)
	values map[string]any
	calls  [][]string // the _olake_id of each record of each call
}

func (r *resolvingWriter) FillUnavailable(_ context.Context, records []types.RawRecord, maxBytes int64,
) (int, error) {
	defer r.enter()()
	if maxBytes != constants.MaxDestinationBatchBytes {
		return 0, fmt.Errorf("maxBytes %d", maxBytes)
	}
	recordIDs := make([]string, len(records))
	for recordIndex := range records {
		recordIDs[recordIndex], _ = records[recordIndex].OlakeColumns[constants.OlakeID].(string)
	}
	r.calls = append(r.calls, recordIDs)
	if r.err != nil {
		return 0, r.err
	}
	if r.count != nil {
		return *r.count, nil
	}
	count := min(r.prefix, len(records))
	if r.prefix == 0 {
		count = len(records)
	}
	for recordIndex := range records[:count] {
		for _, columnName := range records[recordIndex].UnavailableColumns {
			records[recordIndex].Data[columnName] = r.values[columnName]
		}
		records[recordIndex].UnavailableColumns = nil
	}
	return count, nil
}

// ---- helpers shared by the tests ----

var testTime = time.Date(2024, 5, 6, 7, 8, 9, 123456000, time.UTC)

type streamOption func(*types.ConfiguredStream)

// testStream is a normalized stream "db.<streamName>" with the given columns plus the OLake columns.
func testStream(streamName string, columns map[string]types.DataType, options ...streamOption) *types.ConfiguredStream {
	stream := types.NewStream(streamName, "db", nil)
	for columnName, dataType := range columns {
		stream.UpsertField(columnName, dataType, true, false)
	}
	stream.UpsertField(constants.OlakeID, types.String, false, true)
	stream.UpsertField(constants.OlakeTimestamp, types.TimestampMicro, false, true)
	stream.UpsertField(constants.OpType, types.String, false, true)
	stream.UpsertField(constants.CdcTimestamp, types.TimestampMicro, true, true)
	configured := stream.Wrap(0)
	normalization := true
	configured.StreamMetadata.Normalization = &normalization
	for _, option := range options {
		option(configured)
	}
	return configured
}

func withRaw() streamOption {
	return func(stream *types.ConfiguredStream) {
		normalizationOff := false
		stream.StreamMetadata.Normalization = &normalizationOff
	}
}

func withFilter(operator string, conditions ...types.FilterCondition) streamOption {
	return func(stream *types.ConfiguredStream) {
		stream.StreamMetadata.FilterConfig = &types.FilterConfig{LogicalOperator: operator, Conditions: conditions}
	}
}

func withPartition(regex string) streamOption {
	return func(stream *types.ConfiguredStream) { stream.StreamMetadata.PartitionRegex = regex }
}

// testRecord is one pushed record with OLake columns: id, op and the fixed test time.
func testRecord(id int, operator string, data map[string]any) types.RawRecord {
	return types.CreateRawRecord(data, map[string]any{
		constants.OlakeID:        strconv.Itoa(id),
		constants.OpType:         operator,
		constants.OlakeTimestamp: testTime,
	}, nil)
}

// newTestPool opens a Pool on the fake engine with a checked allocator. At cleanup it releases
// every record the fake kept and checks that no Arrow memory is left.
func newTestPool(t *testing.T, engine *fakeEngine, batch int64, streams ...types.StreamInterface) *Pool {
	t.Helper()
	allocator := memory.NewCheckedAllocator(memory.NewGoAllocator())
	previous := destination.Allocator
	destination.Allocator = allocator
	t.Cleanup(func() { destination.Allocator = previous })
	pool, err := NewPool(context.Background(), engine, streams, batch)
	require.NoError(t, err)
	t.Cleanup(func() { allocator.AssertSize(t, 0) })
	t.Cleanup(engine.release)
	return pool
}

// newTestThread opens a Thread on one stream of pool.
func newTestThread(t *testing.T, pool *Pool, stream types.StreamInterface, options ThreadOptions) *Thread {
	t.Helper()
	thread, _, err := pool.NewThread(context.Background(), stream, options)
	require.NoError(t, err)
	return thread
}

// goValue reads one Arrow value as a comparable Go value: timestamps as µs, decimals as their
// exact text, bytes copied. nil for a null.
func goValue(values arrow.Array, rowIndex int) any {
	if values.IsNull(rowIndex) {
		return nil
	}
	switch typedValues := values.(type) {
	case *array.Boolean:
		return typedValues.Value(rowIndex)
	case *array.Int32:
		return typedValues.Value(rowIndex)
	case *array.Int64:
		return typedValues.Value(rowIndex)
	case *array.Float32:
		return typedValues.Value(rowIndex)
	case *array.Float64:
		return typedValues.Value(rowIndex)
	case *array.String:
		return typedValues.Value(rowIndex)
	case *array.Binary:
		return slices.Clone(typedValues.Value(rowIndex))
	case *array.FixedSizeBinary:
		return slices.Clone(typedValues.Value(rowIndex))
	case *array.Timestamp:
		return int64(typedValues.Value(rowIndex))
	case *array.Date32:
		return typedValues.Value(rowIndex).ToTime()
	case *array.Decimal128:
		return typeutils.DecimalText(typedValues.Value(rowIndex), typedValues.DataType().(*arrow.Decimal128Type).Scale)
	}
	panic(fmt.Sprintf("goValue: %T", values))
}

// recordRows turns records into rows of Go values by column name; nulls are left out.
func recordRows(records []arrow.RecordBatch) []map[string]any {
	var result []map[string]any
	for _, record := range records {
		for rowIndex := range int(record.NumRows()) {
			rowValues := map[string]any{}
			for columnIndex, schemaField := range record.Schema().Fields() {
				if value := goValue(record.Column(columnIndex), rowIndex); value != nil {
					rowValues[schemaField.Name] = value
				}
			}
			result = append(result, rowValues)
		}
	}
	return result
}

// committedRows is every row the table committed, in commit order.
func committedRows(table *fakeTable) []map[string]any {
	var records []arrow.RecordBatch
	for _, unit := range table.commits() {
		records = append(records, unit.records...)
	}
	return recordRows(records)
}

// olakeIDs is the _olake_id of every row, in order.
func olakeIDs(rows []map[string]any) []string {
	result := make([]string, len(rows))
	for rowIndex, rowValues := range rows {
		result[rowIndex], _ = rowValues[constants.OlakeID].(string)
	}
	return result
}

// consecutiveIDs is count consecutive IDs starting at from, as strings.
func consecutiveIDs(from, count int) []string {
	result := make([]string, count)
	for offset := range result {
		result[offset] = strconv.Itoa(from + offset)
	}
	return result
}

// withGOMAXPROCS runs the test body with count Ps, so a batch splits into that many parts.
func withGOMAXPROCS(t *testing.T, count int) {
	t.Helper()
	previous := runtime.GOMAXPROCS(count)
	t.Cleanup(func() { runtime.GOMAXPROCS(previous) })
}
