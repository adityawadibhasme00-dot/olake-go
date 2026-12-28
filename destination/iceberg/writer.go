package iceberg

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/logger"
)

// errWriterDone is returned by a call after Commit or Abort.
var errWriterDone = errors.New("iceberg writer is already committed or aborted")

// icebergWriter is the Writer: one per unit of work. Its methods run on one goroutine at a time,
// so it holds no lock; it has no schema of its own (the schema is the Table's).
type icebergWriter struct {
	table           *icebergTable
	options         destination.WriterOptions
	session         javaSession                // this unit's Java session; closed on Commit and on Abort
	files           *filewriter.Files          // data; equality and position deletes as the mode needs
	rules           *deleteRules               // rows in, decisions out
	seen            map[string]rowReference    // _olake_id → last row this Writer wrote; equality mode only
	index           *types.StreamIndexThread   // this Writer's rows over the shared index
	deletionVectors *dvPositions               // deletion-vector positions; dv mode only
	resolver        *unavailableValuesResolver // TOAST; nil without a row index
	committed       bool                       // a retried backfill unit whose ID olake_2pc already holds
	done            bool                       // Commit or Abort already ran
}

// Write writes one record in four steps:
//  1. decide what every row deletes, in row order, before the write (deleteRules.Decide);
//  2. store an unmatched update as an insert;
//  3. write the data rows, split by partition, and note where each row went;
//  4. write the deletes, and record every row for later lookups.
//
// record carries a schema the table published: the current one, or an older one when another Writer
// evolved the table after this batch's convert read it. Both are written as they are: field IDs
// never change, and Iceberg reads an older file by ID (a column it lacks reads as null, an int
// column reads as long). The data files project or roll.
func (w *icebergWriter) Write(ctx context.Context, record arrow.RecordBatch) error {
	defer record.Release()
	if w.done {
		return errWriterDone
	}
	if w.committed || record.NumRows() == 0 {
		return nil // a committed backfill unit writes nothing again
	}
	opTypes, ids, err := w.keyColumns(record)
	if err != nil {
		return err
	}
	deletes, err := w.rules.Decide(opTypes, ids, w.earlier)
	if err != nil {
		return err
	}
	storeUnmatchedAsInserts(opTypes, deletes)
	locations, err := w.writeData(ctx, record, deletes != nil || w.index != nil)
	if err != nil {
		return err
	}
	return w.applyDeletes(ctx, ids, deletes, locations)
}

// storeUnmatchedAsInserts patches _op_type in place before the record is written, so every file
// gets the patched byte. Every value is one byte (c, u, d, r), so u → c overwrites that byte in the
// value buffer; offsets stay, nothing is rebuilt. Safe: the Writer owns the record and its buffers.
func storeUnmatchedAsInserts(opTypes []byte, deletes []rowDeletes) {
	for row := range deletes {
		if deletes[row].storeAsInsert {
			opTypes[row] = 'c'
		}
	}
}

// writeData writes the record's rows, split by partition. When locate is set it returns where each
// record row went, in record order.
func (w *icebergWriter) writeData(ctx context.Context, record arrow.RecordBatch, locate bool) ([]rowReference, error) {
	written, err := w.files.Write(ctx, record)
	if err != nil || !locate {
		return nil, err
	}
	locations := make([]rowReference, record.NumRows())
	for _, piece := range written {
		for offset := range int(piece.Rows) {
			locations[piece.Row(offset)] = rowReference{partition: piece.Partition,
				location: types.RowLocation{FilePath: piece.Path, Position: piece.FirstRow + int64(offset)}}
		}
	}
	return locations, nil
}

// keyColumns returns _op_type as one byte per row and _olake_id, after checking that the record
// has them where the table's schema has them.
func (w *icebergWriter) keyColumns(record arrow.RecordBatch) ([]byte, *array.String, error) {
	rowCount := int(record.NumRows())
	column := func(columnIndex int, name string) (*array.String, error) {
		if columnIndex >= int(record.NumCols()) || record.ColumnName(columnIndex) != name {
			return nil, fmt.Errorf("record has no %s column at position %d", name, columnIndex)
		}
		values, ok := record.Column(columnIndex).(*array.String)
		if !ok {
			return nil, fmt.Errorf("record column %s is %s, not a string", name, record.Column(columnIndex).DataType())
		}
		if values.NullN() > 0 {
			return nil, destination.WriteFailure(fmt.Errorf("record has %d null %s value(s)", values.NullN(), name))
		}
		return values, nil
	}
	ids, err := column(w.table.idColumn, constants.OlakeID)
	if err != nil {
		return nil, nil, err
	}
	opTypeColumn, err := column(w.table.opTypeColumn, constants.OpType)
	if err != nil {
		return nil, nil, err
	}
	for row := range rowCount {
		if opTypeColumn.ValueLen(row) != 1 {
			return nil, nil, destination.WriteFailure(fmt.Errorf("row %d has _op_type %q: one of c, u, d, r was expected",
				row, opTypeColumn.Value(row)))
		}
	}
	return opTypeColumn.ValueBytes(), ids, nil
}

// earlier reports where an older copy of key lives: a row this Writer wrote (any partition) or,
// in index modes and unless pendingOnly, a committed row.
func (w *icebergWriter) earlier(key string, pendingOnly bool) (rowReference, bool, error) {
	if w.seen != nil {
		seenRow, ok := w.seen[key]
		return seenRow, ok, nil
	}
	if w.index == nil {
		return rowReference{}, false, nil
	}
	// A c outside the insert window: finds a key deleted and re-inserted in this unit (c, d, c).
	if pendingOnly {
		location, ok := w.index.Pending(key) // this Writer's changes only: a map read, no pebble read
		return rowReference{location: location}, ok, nil
	}
	location, ok, err := w.index.Lookup(key)         // own changes first, then pebble
	return rowReference{location: location}, ok, err // an index hit has no partition: see apply
}

// applyDeletes runs once the record is written, over its rows in order: row i went to locations[i].
// It writes what every row deletes and records every row for later lookups.
func (w *icebergWriter) applyDeletes(ctx context.Context, ids *array.String, deletes []rowDeletes,
	locations []rowReference) error {
	if deletes == nil { // backfill or append unit: no deletes; index modes still record every row
		for row := range locations { // nil without an index
			w.index.Put(strings.Clone(ids.Value(row)), locations[row].location)
		}
		return nil
	}
	var equalityDeletes []filewriter.DeleteKey      // each in the partition of the row being written
	var positionDeletes []filewriter.DeletePosition // each in the partition of the row it deletes
	for row, decision := range deletes {
		earlierCopy := decision.earlier
		if decision.earlierInRecord >= 0 {
			earlierCopy = locations[decision.earlierInRecord]
		}
		if decision.deleteEarlier && w.seen == nil && decision.earlierInRecord < 0 {
			// An index hit carries no partition (types.RowLocation has none), so the delete goes
			// to the partition being written, as in earlier versions.
			earlierCopy.partition = locations[row].partition
		}
		switch {
		case decision.deleteEarlier && w.deletionVectors != nil:
			if err := w.deletionVectors.add(ctx, earlierCopy); err != nil { // sent to Java every 100,000 positions
				return err
			}
		case decision.deleteEarlier:
			positionDeletes = append(positionDeletes, filewriter.DeletePosition{Partition: earlierCopy.partition,
				Position: filewriter.Position{Path: earlierCopy.location.FilePath, Row: earlierCopy.location.Position}})
		case decision.deleteKey:
			equalityDeletes = append(equalityDeletes, filewriter.DeleteKey{Partition: locations[row].partition,
				Key: ids.Value(row)})
		}
		key := strings.Clone(ids.Value(row)) // the record's buffers are released after Write
		if w.seen != nil {
			w.seen[key] = locations[row]
		}
		if w.index != nil { // index modes record every row
			w.index.Put(key, locations[row].location)
		}
	}
	if err := w.files.WriteEqualityDeletes(ctx, equalityDeletes); err != nil {
		return err
	}
	return w.files.WritePositionDeletes(ctx, positionDeletes)
}

// EvolveSchema is convert's call in a batch that needs new or wider columns: the Table's
// evolveSchema on this Writer's Java session. It returns the table's schema, field IDs included;
// convert builds with it, so Write never fits a record to the table.
func (w *icebergWriter) EvolveSchema(ctx context.Context, columns []arrow.Field) (*arrow.Schema, error) {
	if w.done {
		return nil, errWriterDone
	}
	return w.table.evolveSchema(ctx, w.session, columns)
}

// Commit closes the files (footers, uploads) with no lock held, then commits files and state in
// one snapshot under the Table's lock, then applies the row index.
func (w *icebergWriter) Commit(ctx context.Context, state *types.MetadataState) error {
	if w.done {
		return errWriterDone
	}
	w.closeResolver() // before the uploads
	// 1. Close files: footers and uploads, no lock held. Position-delete files sort here.
	files, err := w.files.Close(ctx)
	if err == nil {
		err = w.deletionVectors.flush(ctx) // the rest of the deletion-vector positions; nil-safe
	}
	if err != nil {
		return err // Thread.Close aborts
	}
	// 2. Units with nothing to commit: no Java call, no snapshot:
	//    - a backfill unit with no files: its ID isn't recorded; a retry reads its rows again
	//      and finds nothing. This covers a retry of a committed backfill unit too;
	//    - a non-backfill unit with no files and no state.
	empty := len(files) == 0 && w.deletionVectors.empty()
	if empty && (w.options.Backfill || state == nil) {
		w.finish(ctx)
		return nil
	}
	// 3. The commit step, under the Table's lock: files + olake_2pc state in one snapshot, then
	//    the index.
	if err := w.table.commit(ctx, w, files, state); err != nil {
		return err // Thread.Close calls Abort, which keeps uploaded files: the commit may have applied
	}
	w.finish(ctx) // the commit applied: nothing after it may fail the unit
	return nil
}

// Abort drops what this unit holds: open files and their uploads, position buffers, index
// changes, the resolver and the Java session. It deletes no uploaded file: after a failed commit
// Go can't tell whether it applied, and a snapshot may point at those files. Files of a unit that
// never committed stay as orphans; Iceberg's orphan-file cleanup (remove_orphan_files) removes
// them. Idempotent; safe after a failed Commit.
func (w *icebergWriter) Abort(ctx context.Context) error {
	if w.done {
		return nil
	}
	w.closeResolver()
	w.files.Abort(ctx) // open files dropped, their uploads canceled
	w.index = nil      // this unit's index changes are never applied
	w.seen = nil
	w.finish(ctx)
	return nil
}

// finish closes the unit's Java session, on success and on failure. A CLOSE_SESSION error is
// logged, never returned: after a commit it must not turn a committed unit into a failed one. It
// runs after a cancel too, on its own context.
func (w *icebergWriter) finish(ctx context.Context) {
	w.done = true
	if err := w.table.destination.java.CloseSession(ctx, w.session); err != nil {
		logger.Warnf("Thread[%s]: %s", w.options.ThreadID, err)
	}
}

// closeResolver frees the cached TOAST values and gives this Writer's share of the resolver's
// cache budget back. It runs once.
func (w *icebergWriter) closeResolver() {
	if w.resolver != nil {
		w.resolver.Close()
		w.resolver = nil
	}
}

// FillUnavailable implements destination.ValueResolver (Postgres unchanged TOAST). The
// resolver may need a row this Writer wrote into a file that is still open: it calls
// w.files.Flush(paths), which closes and uploads those files early; positions, seen and deletes
// stay valid.
func (w *icebergWriter) FillUnavailable(ctx context.Context, records []types.RawRecord,
	maxBytes int64) (int, error) {
	if w.done {
		return 0, errWriterDone
	}
	if w.resolver == nil {
		return len(records), nil
	}
	return w.resolver.FillUnavailable(ctx, records, maxBytes)
}
