package iceberg

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/compute"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
	"github.com/datazip-inc/olake/types"
)

var (
	allModes   = []types.UpdateType{types.UpdateTypeEquality, types.UpdateTypePosition, types.UpdateTypeDeletionVector}
	indexModes = []types.UpdateType{types.UpdateTypePosition, types.UpdateTypeDeletionVector}
	equality   = []types.UpdateType{types.UpdateTypeEquality}

	// ownRef is a row this Writer wrote in an earlier record; committedRef a row of an earlier commit.
	ownRef       = rowReference{location: types.RowLocation{FilePath: "own.parquet", Position: 7}, partition: filewriter.Partition{Key: "v1:a"}}
	committedRef = rowReference{location: types.RowLocation{FilePath: "committed.parquet", Position: 3}}
)

// plannerStrings builds a string column; the caller releases it.
func plannerStrings(allocator memory.Allocator, values ...string) *array.String {
	builder := array.NewStringBuilder(allocator)
	defer builder.Release()
	builder.AppendValues(values, nil)
	return builder.NewStringArray()
}

// plannerOps is a record's _op_type bytes, one per row, as Write reads them.
func plannerOps(opTypes string) []byte { return []byte(opTypes) }

// lookupCall is one call of the Writer's earlier().
type lookupCall struct {
	key         string
	pendingOnly bool
}

// fakeLookup stands in for the Writer's earlier(): own holds this Writer's rows (equality mode:
// seen; index modes: its pending index changes), committed the shared row index.
type fakeLookup struct {
	ownRows, committed map[string]rowReference
	err                error
	calls              []lookupCall
}

func (f *fakeLookup) earlier(key string, pendingOnly bool) (rowReference, bool, error) {
	f.calls = append(f.calls, lookupCall{key: key, pendingOnly: pendingOnly})
	if f.err != nil {
		return rowReference{}, false, f.err
	}
	if ownCopy, ok := f.ownRows[key]; ok {
		return ownCopy, true, nil
	}
	if committedCopy, ok := f.committed[key]; ok && !pendingOnly {
		return committedCopy, true, nil
	}
	return rowReference{}, false, nil
}

// where says where an older copy of the key is.
type where int

const (
	nowhere      where = iota
	ownRow             // this Writer's earlier record: seen (equality), pending (index modes)
	committedRow       // an earlier commit, in the row index (index modes only)
)

func (w where) String() string {
	return [...]string{"none", "own", "committed"}[w]
}

func lookupFor(place where) *fakeLookup {
	lookup := &fakeLookup{ownRows: map[string]rowReference{}, committed: map[string]rowReference{}}
	switch place {
	case ownRow:
		lookup.ownRows["K"] = ownRef
	case committedRow:
		lookup.committed["K"] = committedRef
	}
	return lookup
}

var (
	noLookup  []lookupCall
	lookupAll = []lookupCall{{key: "K"}}
	lookupOwn = []lookupCall{{key: "K", pendingOnly: true}}
)

// plannerCell is one cell of deleteRules's rules table, for a key's first row in a record.
type plannerCell struct {
	modes     []types.UpdateType
	opType    byte
	windows   []bool // dedup_inserts values the cell covers
	where     where
	unmatched []bool // UnmatchedUpdateAsInsert values the cell covers
	calls     []lookupCall
	want      rowDeletes
}

func wantEqualityDelete() rowDeletes { return rowDeletes{deleteKey: true, earlierInRecord: -1} }
func wantPositionDelete(earlierCopy rowReference) rowDeletes {
	return rowDeletes{deleteEarlier: true, earlier: earlierCopy, earlierInRecord: -1}
}
func dataOnly() rowDeletes                     { return rowDeletes{earlierInRecord: -1} }
func storedAsC(decision rowDeletes) rowDeletes { decision.storeAsInsert = true; return decision }
func cellName(cell plannerCell, mode types.UpdateType, window, unmatched bool) string {
	return fmt.Sprintf("%s/%c/window=%t/%s/unmatched=%t", mode, cell.opType, window, cell.where, unmatched)
}

// TestPlannerRulesTable checks every cell of the rules table: each op in each mode, with the
// insert window open and closed, for a key seen nowhere, in this Writer's own rows, or only in the
// committed index; and that the Writer's lookup is asked exactly as the table says (none for r,
// own rows only for an index-mode c outside the window).
func TestPlannerRulesTable(t *testing.T) {
	both := []bool{false, true}
	open, closed := []bool{true}, []bool{false}
	cells := []plannerCell{
		// Equality mode: own = seen. The index is never asked beyond seen.
		{modes: equality, opType: 'r', windows: both, where: nowhere, unmatched: both, calls: noLookup, want: dataOnly()},
		{modes: equality, opType: 'r', windows: both, where: ownRow, unmatched: both, calls: noLookup, want: dataOnly()},
		{modes: equality, opType: 'c', windows: open, where: nowhere, unmatched: both, calls: lookupAll, want: wantEqualityDelete()},
		{modes: equality, opType: 'c', windows: open, where: ownRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(ownRef)},
		{modes: equality, opType: 'c', windows: closed, where: nowhere, unmatched: both, calls: lookupAll, want: dataOnly()}, // outside the window a c is a true insert
		{modes: equality, opType: 'c', windows: closed, where: ownRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(ownRef)},
		{modes: equality, opType: 'u', windows: both, where: nowhere, unmatched: both, calls: lookupAll, want: wantEqualityDelete()},
		{modes: equality, opType: 'u', windows: both, where: ownRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(ownRef)},
		{modes: equality, opType: 'd', windows: both, where: nowhere, unmatched: both, calls: lookupAll, want: wantEqualityDelete()},
		{modes: equality, opType: 'd', windows: both, where: ownRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(ownRef)},

		// Position and deletion-vector modes.
		{modes: indexModes, opType: 'r', windows: both, where: nowhere, unmatched: both, calls: noLookup, want: dataOnly()},
		{modes: indexModes, opType: 'r', windows: both, where: ownRow, unmatched: both, calls: noLookup, want: dataOnly()},
		{modes: indexModes, opType: 'r', windows: both, where: committedRow, unmatched: both, calls: noLookup, want: dataOnly()},
		{modes: indexModes, opType: 'c', windows: open, where: nowhere, unmatched: both, calls: lookupAll, want: dataOnly()},
		{modes: indexModes, opType: 'c', windows: open, where: ownRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(ownRef)},
		{modes: indexModes, opType: 'c', windows: open, where: committedRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(committedRef)},
		{modes: indexModes, opType: 'c', windows: closed, where: nowhere, unmatched: both, calls: lookupOwn, want: dataOnly()},
		{modes: indexModes, opType: 'c', windows: closed, where: ownRow, unmatched: both, calls: lookupOwn, want: wantPositionDelete(ownRef)},
		{modes: indexModes, opType: 'c', windows: closed, where: committedRow, unmatched: both, calls: lookupOwn, want: dataOnly()},
		{modes: indexModes, opType: 'u', windows: both, where: nowhere, unmatched: closed, calls: lookupAll, want: dataOnly()},
		{modes: indexModes, opType: 'u', windows: both, where: nowhere, unmatched: open, calls: lookupAll, want: storedAsC(dataOnly())},
		{modes: indexModes, opType: 'u', windows: both, where: ownRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(ownRef)},
		{modes: indexModes, opType: 'u', windows: both, where: committedRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(committedRef)},
		{modes: indexModes, opType: 'd', windows: both, where: nowhere, unmatched: both, calls: lookupAll, want: dataOnly()},
		{modes: indexModes, opType: 'd', windows: both, where: ownRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(ownRef)},
		{modes: indexModes, opType: 'd', windows: both, where: committedRow, unmatched: both, calls: lookupAll, want: wantPositionDelete(committedRef)},
	}

	covered := map[string]bool{}
	for _, cell := range cells {
		for _, mode := range cell.modes {
			for _, window := range cell.windows {
				for _, unmatched := range cell.unmatched {
					name := cellName(cell, mode, window, unmatched)
					require.False(t, covered[name], "cell %s listed twice", name)
					covered[name] = true
					t.Run(name, func(t *testing.T) {
						allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
						defer allocator.AssertSize(t, 0)
						ids := plannerStrings(allocator, "K")
						defer ids.Release()

						lookup := lookupFor(cell.where)
						rules := &deleteRules{mode: mode, upsert: true, insertWindowOpen: window, unmatchedAsInsert: unmatched}
						plan, err := rules.Decide(plannerOps(string(cell.opType)), ids, lookup.earlier)
						require.NoError(t, err)
						require.Len(t, plan, 1)
						assert.Equal(t, cell.want, plan[0])
						assert.Equal(t, cell.calls, lookup.calls)
					})
				}
			}
		}
	}
	// Every op × mode × window × place × flag has exactly one cell (equality has no committed
	// index to find a key in).
	assert.Len(t, covered, 4*2*2*2+2*4*2*3*2)
}

// TestPlannerKeyRepeatedInRecord checks that the later row of a key repeated inside one record
// always deletes the earlier row, whatever either op, without a lookup of its own: the first row
// already found and deleted the older copies.
func TestPlannerKeyRepeatedInRecord(t *testing.T) {
	opTypes := []byte{'r', 'c', 'u', 'd'}
	for _, mode := range allModes {
		for _, window := range []bool{false, true} {
			for _, first := range opTypes {
				for _, second := range opTypes {
					t.Run(fmt.Sprintf("%s/window=%t/%c-then-%c", mode, window, first, second), func(t *testing.T) {
						allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
						defer allocator.AssertSize(t, 0)
						ids := plannerStrings(allocator, "K", "K")
						defer ids.Release()
						rules := &deleteRules{mode: mode, upsert: true, insertWindowOpen: window}

						// The first row decides as it would alone.
						alone := plannerStrings(allocator, "K")
						defer alone.Release()
						single, err := rules.Decide([]byte{first}, alone, lookupFor(committedRow).earlier)
						require.NoError(t, err)

						lookup := lookupFor(committedRow)
						plan, err := rules.Decide([]byte{first, second}, ids, lookup.earlier)
						require.NoError(t, err)
						require.Len(t, plan, 2)
						assert.Equal(t, single[0], plan[0])
						assert.Equal(t, rowDeletes{deleteEarlier: true, earlierInRecord: 0}, plan[1])
						for _, call := range lookup.calls {
							assert.Equal(t, "K", call.key)
						}
						assert.LessOrEqual(t, len(lookup.calls), 1, "only the first row looks the key up")
					})
				}
			}
		}
	}
}

// TestPlannerRepeatChains checks which earlier row a repeat points at: the last row of the key
// in the record, other keys in between leaving it alone.
func TestPlannerRepeatChains(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
			defer allocator.AssertSize(t, 0)
			ids := plannerStrings(allocator, "K", "X", "K", "K", "Y", "X")
			defer ids.Release()
			lookup := &fakeLookup{}
			rules := &deleteRules{mode: mode, upsert: true, insertWindowOpen: true}
			plan, err := rules.Decide(plannerOps("uccdcd"), ids, lookup.earlier)
			require.NoError(t, err)
			prevRows := make([]int, len(plan))
			for row := range plan {
				prevRows[row] = plan[row].earlierInRecord
				assert.Equal(t, plan[row].earlierInRecord >= 0, plan[row].deleteEarlier, "row %d", row)
			}
			assert.Equal(t, []int{-1, -1, 0, 2, -1, 1}, prevRows)
			assert.Equal(t, []lookupCall{{key: "K"}, {key: "X"}, {key: "Y"}}, lookup.calls)
		})
	}
}

// TestPlannerUnmatchedUpdateRepeated checks a Kafka upsert key that is new and updated twice in one
// record: the first row is stored as c, the second stays u and deletes the first.
func TestPlannerUnmatchedUpdateRepeated(t *testing.T) {
	for _, mode := range indexModes {
		allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
		ids := plannerStrings(allocator, "K", "K")
		rules := &deleteRules{mode: mode, upsert: true, unmatchedAsInsert: true}
		plan, err := rules.Decide(plannerOps("uu"), ids, (&fakeLookup{}).earlier)
		require.NoError(t, err)
		assert.Equal(t, []rowDeletes{storedAsC(dataOnly()), {deleteEarlier: true, earlierInRecord: 0}}, plan)
		ids.Release()
		allocator.AssertSize(t, 0)
	}
}

// TestPlannerNoPlan checks that a backfill or append unit gets no plan in any mode: no lookup, no
// map, and no op check.
func TestPlannerNoPlan(t *testing.T) {
	for _, mode := range allModes {
		for _, unit := range []string{"backfill", "append"} {
			t.Run(string(mode)+"/"+unit, func(t *testing.T) {
				allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
				defer allocator.AssertSize(t, 0)
				ids := plannerStrings(allocator, "K", "K", "X", "Y", "Z")
				defer ids.Release()
				lookup := lookupFor(ownRow)
				rules := &deleteRules{mode: mode, upsert: false, insertWindowOpen: true, unmatchedAsInsert: true}
				plan, err := rules.Decide(plannerOps("rcuid"), ids, lookup.earlier)
				require.NoError(t, err)
				assert.Nil(t, plan)
				assert.Empty(t, lookup.calls)
			})
		}
	}
}

func TestPlannerErrors(t *testing.T) {
	allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
	defer allocator.AssertSize(t, 0)
	ids := plannerStrings(allocator, "K", "X")
	defer ids.Release()

	t.Run("lookup failure", func(t *testing.T) {
		boom := errors.New("pebble is closed")
		for _, mode := range allModes {
			rules := &deleteRules{mode: mode, upsert: true}
			_, err := rules.Decide(plannerOps("uu"), ids, (&fakeLookup{err: boom}).earlier)
			require.ErrorIs(t, err, boom)
			assert.Contains(t, err.Error(), "row[K]")
		}
	})
	t.Run("unknown op is a write failure", func(t *testing.T) {
		for _, opType := range []byte{'x', 'U', 0, ' '} {
			rules := &deleteRules{mode: types.UpdateTypePosition, upsert: true}
			_, err := rules.Decide([]byte{'c', opType}, ids, (&fakeLookup{}).earlier)
			require.Error(t, err)
			assert.True(t, destination.IsWriteFailure(err), "op %q", opType)
			assert.Contains(t, err.Error(), "row 1")
		}
	})
	t.Run("op bytes must match the rows", func(t *testing.T) {
		rules := &deleteRules{mode: types.UpdateTypeEquality, upsert: true}
		_, err := rules.Decide(plannerOps("ccc"), ids, (&fakeLookup{}).earlier)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "3 bytes for 2 rows")
	})
}

// simRow is one row pushed into a simulated unit: its key, op and partition column.
type simRow struct {
	key, opType, partition string
}

// simStored is one data row as it sits in the simulated table.
type simStored struct {
	key, opType, partition string
	location               types.RowLocation
	sequence               int  // commit sequence number; 0 until committed
	dead                   bool // removed by a position or equality delete
}

// simTable is an Iceberg table as the rules's decisions leave it: data rows by location, a
// position delete removes one row, an equality delete removes every row of its key in its
// partition with a lower sequence number (Iceberg's rule), and index modes keep a row index.
type simTable struct {
	rows       []*simStored
	byLocation map[types.RowLocation]*simStored
	index      map[string]types.RowLocation
	sequence   int
	latest     map[string]*simStored // the newest row of each key, in push order: what must stay live
}

func newSimTable() *simTable {
	return &simTable{byLocation: map[types.RowLocation]*simStored{}, index: map[string]types.RowLocation{},
		latest: map[string]*simStored{}}
}

// simWriter plays the Iceberg Writer around the real rules and partitioner: Write plans the
// whole record, patches _op_type, splits it, writes slices in slice order, then applies deletes,
// seen and index changes in row order through at.
type simWriter struct {
	t               *testing.T
	ctx             context.Context
	allocator       memory.Allocator
	table           *simTable
	unit            string
	rules           *deleteRules
	partitioner     *partitioner
	seen            map[string]rowReference // equality mode
	pending         map[string]rowReference // index modes: this Writer's index changes
	byLocation      map[types.RowLocation]*simStored
	written         []*simStored
	fileRows        map[string]int64
	positionDeletes []types.RowLocation
	equalityDeletes []equalityDeleteSim
}

type equalityDeleteSim struct {
	key, partition string
}

func (w *simWriter) earlier(key string, pendingOnly bool) (rowReference, bool, error) {
	if w.seen != nil {
		seenRow, ok := w.seen[key]
		return seenRow, ok, nil
	}
	if pendingRow, ok := w.pending[key]; ok {
		return pendingRow, true, nil
	}
	if pendingOnly {
		return rowReference{}, false, nil
	}
	location, ok := w.table.index[key]
	return rowReference{location: location}, ok, nil
}

func (w *simWriter) write(rows []simRow) {
	t := w.t
	record := simRecord(w.allocator, rows)
	defer record.Release()
	opTypes := record.Column(1).(*array.String).ValueBytes()
	ids := record.Column(0).(*array.String)

	plan, err := w.rules.Decide(opTypes, ids, w.earlier)
	require.NoError(t, err)
	for row := range plan {
		if plan[row].storeAsInsert {
			opTypes[row] = 'c'
		}
	}

	parts, err := w.partitioner.Split(w.ctx, record)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(parts)
	locations := make([]rowReference, len(rows))
	stored := make([]*simStored, len(rows))
	for _, slice := range parts {
		file := w.unit + "/" + slice.Partition.Key
		first := w.fileRows[file]
		sliceIDs := slice.Record.Column(0).(*array.String)
		sliceOps := slice.Record.Column(1).(*array.String)
		sliceParts := slice.Record.Column(2).(*array.String)
		for sliceRow := range int(slice.Record.NumRows()) {
			recordRow := slice.Row(sliceRow)
			// The slice holds record row i, with its patched op.
			require.Equal(t, rows[recordRow].key, sliceIDs.Value(sliceRow))
			require.Equal(t, rows[recordRow].partition, sliceParts.Value(sliceRow))
			require.Equal(t, string(opTypes[recordRow]), sliceOps.Value(sliceRow))
			location := types.RowLocation{FilePath: file, Position: first + int64(sliceRow)}
			locations[recordRow] = rowReference{location: location, partition: slice.Partition}
			stored[recordRow] = &simStored{key: rows[recordRow].key, opType: sliceOps.Value(sliceRow), partition: rows[recordRow].partition, location: location}
			stored[recordRow].opType = strings.Clone(stored[recordRow].opType)
			w.byLocation[location] = stored[recordRow]
		}
		w.fileRows[file] += slice.Record.NumRows()
	}
	for row := range rows {
		require.NotNil(t, stored[row], "row %d was in no slice", row)
		w.written = append(w.written, stored[row])
		w.table.latest[rows[row].key] = stored[row]
	}

	if plan == nil {
		if w.pending != nil {
			for row := range locations {
				w.pending[rows[row].key] = locations[row]
			}
		}
		return
	}
	for row, decision := range plan {
		require.False(t, decision.deleteEarlier && decision.deleteKey, "row %d: both delete kinds", row)
		if decision.deleteEarlier {
			target := decision.earlier.location
			if decision.earlierInRecord >= 0 {
				require.Less(t, decision.earlierInRecord, row)
				target = locations[decision.earlierInRecord].location
			}
			w.positionDeletes = append(w.positionDeletes, target)
		}
		if decision.deleteKey {
			w.equalityDeletes = append(w.equalityDeletes, equalityDeleteSim{key: rows[row].key, partition: rows[row].partition})
		}
		if w.seen != nil {
			w.seen[rows[row].key] = locations[row]
		}
		if w.pending != nil {
			w.pending[rows[row].key] = locations[row]
		}
	}
}

func (w *simWriter) commit() {
	t, table := w.t, w.table
	table.sequence++
	for _, storedRow := range w.written {
		storedRow.sequence = table.sequence
		table.rows = append(table.rows, storedRow)
		table.byLocation[storedRow.location] = storedRow
	}
	for _, location := range w.positionDeletes {
		storedRow := table.byLocation[location]
		require.NotNil(t, storedRow, "position delete of a row that doesn't exist: %v", location)
		require.False(t, storedRow.dead, "row %v deleted twice", location)
		storedRow.dead = true
	}
	for _, equalityDelete := range w.equalityDeletes {
		for _, storedRow := range table.rows {
			if storedRow.key == equalityDelete.key && storedRow.partition == equalityDelete.partition && storedRow.sequence < table.sequence {
				storedRow.dead = true
			}
		}
	}
	for key, pendingRow := range w.pending {
		table.index[key] = pendingRow.location
	}
}

// live returns the live rows of every key.
func (tbl *simTable) live() map[string][]*simStored {
	liveRows := map[string][]*simStored{}
	for _, storedRow := range tbl.rows {
		if !storedRow.dead {
			liveRows[storedRow.key] = append(liveRows[storedRow.key], storedRow)
		}
	}
	return liveRows
}

// requireOneLiveRowPerKey checks the upsert promise: each key has one live row, its newest.
func (tbl *simTable) requireOneLiveRowPerKey(t *testing.T) {
	t.Helper()
	live := tbl.live()
	require.Len(t, live, len(tbl.latest))
	for key, want := range tbl.latest {
		got := live[key]
		require.Len(t, got, 1, "key %s: live rows %v", key, describeRows(got))
		require.Same(t, want, got[0], "key %s: an older copy survived", key)
	}
}

func describeRows(rows []*simStored) []string {
	descriptions := make([]string, len(rows))
	for rowIndex, storedRow := range rows {
		descriptions[rowIndex] = fmt.Sprintf("%s@%s:%d(seq %d)", storedRow.opType, storedRow.location.FilePath, storedRow.location.Position, storedRow.sequence)
	}
	return descriptions
}

// simTableSchema is a table with _olake_id, _op_type and an identity-partitioned column p.
var simTableSchema = func() *arrow.Schema {
	schema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "_olake_id", Type: "string", Required: true},
		{Id: 2, Name: "_op_type", Type: "string"},
		{Id: 3, Name: "p", Type: "string"},
	}})
	if err != nil {
		panic(err)
	}
	return schema
}()

func simPartitioner(t *testing.T) *partitioner {
	part, err := newPartitioner([]*proto.PartitionSpecField{
		{SourceId: 3, SourceColumn: "p", Transform: "identity", FieldId: 1000, Name: "p"},
	}, simTableSchema)
	require.NoError(t, err)
	return part
}

func simRecord(allocator memory.Allocator, rows []simRow) arrow.RecordBatch {
	builder := array.NewRecordBuilder(allocator, simTableSchema)
	defer builder.Release()
	for _, row := range rows {
		builder.Field(0).(*array.StringBuilder).Append(row.key)
		builder.Field(1).(*array.StringBuilder).Append(row.opType)
		builder.Field(2).(*array.StringBuilder).Append(row.partition)
	}
	return builder.NewRecordBatch()
}

// simUnit is one unit of work against the simulated table.
type simUnit struct {
	backfill, append bool
	dedup            bool
	unmatched        bool
	records          [][]simRow
}

func runSimUnit(t *testing.T, allocator memory.Allocator, table *simTable, mode types.UpdateType, unitNumber int, unit simUnit) {
	t.Helper()
	rowPartitioner := simPartitioner(t)
	writer := &simWriter{
		t: t, ctx: compute.WithAllocator(context.Background(), allocator), allocator: allocator, table: table,
		unit: fmt.Sprintf("unit%d", unitNumber), partitioner: rowPartitioner,
		rules: &deleteRules{mode: mode, upsert: !unit.append && !unit.backfill, insertWindowOpen: unit.dedup,
			unmatchedAsInsert: unit.unmatched},
		byLocation: map[types.RowLocation]*simStored{}, fileRows: map[string]int64{},
	}
	switch {
	case unit.append:
	case mode == types.UpdateTypeEquality:
		if writer.rules.upsert {
			writer.seen = map[string]rowReference{}
		}
	default:
		writer.pending = map[string]rowReference{}
	}
	for _, rows := range unit.records {
		writer.write(rows)
	}
	writer.commit()
}

// rows parses "op key part" triples: "uK1a dK2b" is u on K1 in partition a, d on K2 in b.
func rows(spec string) []simRow {
	var parsed []simRow
	for _, triple := range strings.Fields(spec) {
		parsed = append(parsed, simRow{opType: triple[:1], key: triple[1 : len(triple)-1], partition: triple[len(triple)-1:]})
	}
	return parsed
}

// TestPlannerUnitScenarios runs whole units through the rules and the partitioner and checks
// which rows stay live in a model of the table.
func TestPlannerUnitScenarios(t *testing.T) {
	type check func(t *testing.T, table *simTable)
	oneLive := func(t *testing.T, table *simTable) { table.requireOneLiveRowPerKey(t) }
	scenarios := []struct {
		name  string
		modes []types.UpdateType
		units []simUnit
		check check
	}{
		{
			// K moved partition inside one record, and its newer copy's partition (a) is written
			// first. Planned per slice, the older copy would delete the newer one.
			name:  "key moves partition inside one record, newer partition first",
			modes: allModes,
			units: []simUnit{{dedup: false, records: [][]simRow{rows("cXa cK1b uK1a")}}},
			check: oneLive,
		},
		{
			name:  "key moves partition between records of one unit",
			modes: allModes,
			units: []simUnit{{records: [][]simRow{rows("cK1a cK2a"), rows("uK1b"), rows("dK1c cK2b")}}},
			check: oneLive,
		},
		{
			// [d K] in one record and [c K] in a later one leave one live row; the c is outside the
			// insert window.
			name:  "c after this Writer's own d in an earlier record",
			modes: allModes,
			units: []simUnit{{dedup: false, records: [][]simRow{rows("cK1a"), rows("dK1a"), rows("cK1a")}}},
			check: oneLive,
		},
		{
			name:  "c after this Writer's own c in an earlier record",
			modes: allModes,
			units: []simUnit{{dedup: false, records: [][]simRow{rows("cK1a cK2a"), rows("cK1a")}}},
			check: oneLive,
		},
		{
			// The insert window: the first CDC run replays rows the backfill holds.
			name:  "backfill then CDC with the insert window open",
			modes: allModes,
			units: []simUnit{
				{backfill: true, records: [][]simRow{rows("rK1a rK2a rK3b")}},
				{dedup: true, records: [][]simRow{rows("cK1a uK2a cK3b cK4b")}},
			},
			check: oneLive,
		},
		{
			// Outside the window a c is a true insert. A key deleted in one unit and inserted again
			// in a later one keeps its soft-deleted d row beside the new c.
			name:  "c outside the window keeps an earlier commit's row",
			modes: allModes,
			units: []simUnit{
				{dedup: true, records: [][]simRow{rows("cK1a")}},
				{dedup: false, records: [][]simRow{rows("dK1a")}},
				{dedup: false, records: [][]simRow{rows("cK1a")}},
			},
			check: func(t *testing.T, table *simTable) {
				live := table.live()["K1"]
				require.Len(t, live, 2)
				assert.Equal(t, []string{"d", "c"}, []string{live[0].opType, live[1].opType})
			},
		},
		{
			// Kafka upsert: every change is u; an unmatched u is stored as c (index modes).
			name:  "unmatched update stored as insert",
			modes: indexModes,
			units: []simUnit{
				{unmatched: true, records: [][]simRow{rows("uK1a uK2a uK1a")}},
				{unmatched: true, records: [][]simRow{rows("uK2a uK3a")}},
			},
			check: func(t *testing.T, table *simTable) {
				table.requireOneLiveRowPerKey(t)
				stored := []string{}
				for _, storedRow := range table.rows {
					stored = append(stored, storedRow.key+storedRow.opType)
				}
				assert.Equal(t, []string{"K1c", "K2c", "K1u", "K2u", "K3c"}, stored)
			},
		},
		{
			// Append mode: data rows only, nothing deleted, every copy stays.
			name:  "append mode",
			modes: allModes,
			units: []simUnit{
				{append: true, records: [][]simRow{rows("cK1a uK1a"), rows("dK1b")}},
				{append: true, records: [][]simRow{rows("uK1a")}},
			},
			check: func(t *testing.T, table *simTable) {
				assert.Len(t, table.live()["K1"], 4)
				assert.Empty(t, table.index, "append mode records no row index")
			},
		},
		{
			// A backfill writes no delete; its rows reach the index (index modes) or are
			// replaced by equality deletes (equality mode) when CDC updates them.
			name:  "backfill rows found by a later update",
			modes: allModes,
			units: []simUnit{
				{backfill: true, records: [][]simRow{rows("rK1a rK2b")}},
				{backfill: true, records: [][]simRow{rows("rK3a")}},
				{dedup: false, records: [][]simRow{rows("uK1a dK2b uK3a")}},
			},
			check: oneLive,
		},
	}
	for _, scenario := range scenarios {
		for _, mode := range scenario.modes {
			t.Run(scenario.name+"/"+string(mode), func(t *testing.T) {
				allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
				defer allocator.AssertSize(t, 0)
				table := newSimTable()
				for unitNumber, unit := range scenario.units {
					if mode == types.UpdateTypeEquality && unit.unmatched {
						continue
					}
					runSimUnit(t, allocator, table, mode, unitNumber, unit)
				}
				scenario.check(t, table)
			})
		}
	}
}

// TestPlannerRandomUnits pushes random CDC traffic through many units in every mode and checks
// after each commit that every key has exactly its newest row live. Keys keep their partition
// across units: equality deletes reach only their own partition, a known limit of equality
// mode. Inside a unit rows move partition freely, except a key's first row of the unit in
// equality mode (its equality delete must reach the home partition). Outside the insert window a
// c is only sent for a key no commit holds, as a source sends it.
func TestPlannerRandomUnits(t *testing.T) {
	keys := []string{"K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K9"}
	partitions := []string{"a", "b", "c"}
	for _, mode := range allModes {
		for seed := uint64(1); seed <= 20; seed++ {
			t.Run(fmt.Sprintf("%s/seed=%d", mode, seed), func(t *testing.T) {
				allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
				defer allocator.AssertSize(t, 0)
				random := rand.New(rand.NewPCG(seed, 99)) // #nosec G404 -- a seeded generator: the test repeats exactly
				home := map[string]string{}
				for _, key := range keys {
					home[key] = partitions[random.IntN(len(partitions))]
				}
				table := newSimTable()

				// A backfill over some keys, in two backfill units.
				backfill := simUnit{backfill: true}
				for _, key := range keys[:6] {
					if len(backfill.records) == 0 || random.IntN(2) == 0 {
						backfill.records = append(backfill.records, nil)
					}
					last := len(backfill.records) - 1
					backfill.records[last] = append(backfill.records[last], simRow{key: key, opType: "r", partition: home[key]})
				}
				runSimUnit(t, allocator, table, mode, 0, backfill)
				table.requireOneLiveRowPerKey(t)

				for unitNumber := 1; unitNumber <= 8; unitNumber++ {
					unit := simUnit{dedup: unitNumber == 1} // the first CDC run has the window open
					committed := map[string]bool{}
					for key := range table.latest {
						committed[key] = true
					}
					inUnit := map[string]bool{}
					for range 1 + random.IntN(4) {
						var record []simRow
						for range 1 + random.IntN(25) {
							key := keys[random.IntN(len(keys))]
							partition := home[key]
							// A key moves inside the unit. In equality mode not on its first row:
							// that row's equality delete must reach the home partition.
							if (inUnit[key] || mode != types.UpdateTypeEquality) && random.IntN(5) == 0 {
								partition = partitions[random.IntN(len(partitions))]
							}
							inUnit[key] = true
							opType := []string{"c", "u", "d"}[random.IntN(3)]
							if opType == "c" && !unit.dedup && committed[key] {
								opType = "u"
							}
							record = append(record, simRow{key: key, opType: opType, partition: partition})
						}
						unit.records = append(unit.records, record)
					}
					// Each key's last row of the unit goes back to its home partition, so the
					// next unit's equality delete reaches it.
					unit.records = append(unit.records, nil)
					for _, key := range keys {
						if row, ok := lastRow(unit.records, key); ok && row.partition != home[key] {
							unit.records[len(unit.records)-1] = append(unit.records[len(unit.records)-1],
								simRow{key: key, opType: "u", partition: home[key]})
						}
					}
					if len(unit.records[len(unit.records)-1]) == 0 {
						unit.records = unit.records[:len(unit.records)-1]
					}
					runSimUnit(t, allocator, table, mode, unitNumber, unit)
					table.requireOneLiveRowPerKey(t)
				}
			})
		}
	}
}

func lastRow(records [][]simRow, key string) (simRow, bool) {
	for recordIndex := len(records) - 1; recordIndex >= 0; recordIndex-- {
		for rowIndex := len(records[recordIndex]) - 1; rowIndex >= 0; rowIndex-- {
			if records[recordIndex][rowIndex].key == key {
				return records[recordIndex][rowIndex], true
			}
		}
	}
	return simRow{}, false
}
