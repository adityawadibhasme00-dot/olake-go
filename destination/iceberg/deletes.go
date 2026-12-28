package iceberg

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/apache/arrow-go/v18/arrow/array"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
	"github.com/datazip-inc/olake/types"
)

// rowReference is where a row sits, with the partition of its file: a position delete must go into the
// delete file of the deleted row's partition.
type rowReference struct {
	location  types.RowLocation
	partition filewriter.Partition
}

// deleteRules decides, for every row a Writer writes, which earlier copy of its key it deletes and
// how. It does no I/O: the Writer passes its lookup as a callback.
//
// The rules apply when the Writer is in upsert mode: not append mode and not a backfill Writer.
// Otherwise every row is a data row and Decide returns nothing. seen = this Writer already wrote a
// row with this _olake_id (any partition). found = the lookup has a location for the key (this
// Writer's rows first, then committed rows).
//
//	_op_type             Equality, key not seen    Equality, key seen          Position / deletion vector
//	r                    data row                  data row                    data row; no lookup
//	c, window open       equality delete           position delete of the      lookup: found → position delete
//	                                               earlier copy
//	c, window closed     data row                  position delete of the      this Writer's rows only (no pebble
//	                                               earlier copy                read): found → position delete
//	u                    equality delete           position delete of the      lookup: found → position delete;
//	                                               earlier copy                not found and unmatchedAsInsert →
//	                                                                           stored as c
//	d                    equality delete           position delete of the      lookup: found → position delete
//	                                               earlier copy
//
// Every row is written as a data row, a d row included (soft delete). A key repeated inside one
// record: the later row always deletes the earlier row by position, whatever its op; the cells above
// apply to the first row of a key in the record.
type deleteRules struct {
	mode              types.UpdateType
	upsert            bool // not append mode and not a backfill Writer
	insertWindowOpen  bool // right after a backfill: a c may replace a row the backfill wrote, so it acts like u
	unmatchedAsInsert bool // Kafka upsert: a u that finds no earlier copy is stored as c
}

// rowDeletes is what one row of a record deletes. The earlier copy is in one of two places:
//   - earlier: a row of an earlier record or an earlier commit, found by the lookup before the write;
//   - earlierInRecord: a row of this same record, whose location is known only once the record is
//     written.
type rowDeletes struct {
	deleteKey       bool         // write an equality delete on _olake_id: reaches every earlier commit
	deleteEarlier   bool         // delete the earlier copy by position (or deletion-vector position)
	earlier         rowReference // the earlier copy, when earlierInRecord is −1
	earlierInRecord int          // ≥ 0: the earlier copy is that row of this record; −1 otherwise
	storeAsInsert   bool         // an unmatched u: its _op_type is stored as c
}

// Decide decides for every row of one whole record, in row order, before the record is written:
// the record's rows are split by partition when written, and a key that moved partition inside the
// record must still delete its older copy, never the newer one. earlier is the Writer's lookup,
// which holds rows of earlier records only; this record's rows are tracked here. pendingOnly asks
// the lookup for this Writer's own rows only, without a pebble read. opTypes holds one byte per row. A
// backfill or append unit gets nil: its rows delete nothing.
//
// An _op_type other than c, u, d, r fails the record as a write failure.
func (rules *deleteRules) Decide(opTypes []byte, ids *array.String,
	earlier func(key string, pendingOnly bool) (rowReference, bool, error)) ([]rowDeletes, error) {
	if !rules.upsert {
		return nil, nil // backfill or append unit: no deletes
	}
	if len(opTypes) != ids.Len() {
		return nil, fmt.Errorf("%s holds %d bytes for %d rows: every value must be one byte",
			constants.OpType, len(opTypes), ids.Len())
	}
	equality := rules.mode == types.UpdateTypeEquality
	decisions := make([]rowDeletes, len(opTypes))
	lastRowOf := make(map[string]int, len(opTypes)) // key → last row of this record that has it
	for row, opType := range opTypes {
		key := ids.Value(row) // key points into the record: it must not outlive Decide
		decision := &decisions[row]
		decision.earlierInRecord = -1
		switch opType {
		case 'c', 'u', 'd', 'r':
		default:
			return nil, destination.WriteFailure(fmt.Errorf("row %d: unknown %s %q", row, constants.OpType, opType))
		}
		replaces := opType == 'u' || opType == 'd' || (opType == 'c' && rules.insertWindowOpen)
		if earlierRow, repeated := lastRowOf[key]; repeated {
			// An earlier row of this record has the key: this row replaces it, whatever the op.
			// That earlier row already did the lookup and the delete of older copies.
			decision.deleteEarlier, decision.earlierInRecord = true, earlierRow
		} else if opType != 'r' {
			// An index-mode c outside the window checks only this Writer's own rows: its earlier row
			// of the key may sit in an earlier record. A pebble read per insert would cost too much.
			pendingOnly := !equality && !replaces
			earlierCopy, found, err := earlier(key, pendingOnly)
			switch {
			case err != nil:
				return nil, fmt.Errorf("failed to look up row[%s]: %w", key, err)
			case found:
				decision.deleteEarlier, decision.earlier = true, earlierCopy
			case equality:
				decision.deleteKey = replaces // key not seen: the delete must reach earlier commits
			case opType == 'u' && rules.unmatchedAsInsert:
				decision.storeAsInsert = true
			}
		}
		lastRowOf[key] = row
	}
	return decisions, nil
}

// deletionVectorBatchSize is how many positions a Writer buffers before it hands them to Java.
const deletionVectorBatchSize = 100_000

// dvPositions buffers a deletion-vector Writer's deleted rows and sends them to Java every
// deletionVectorBatchSize positions (DELETION_VECTORS). Java folds them into the vectors it
// publishes in the unit's commit. A data file's partition is the one its first position came
// with. A nil *dvPositions is a Writer with no deletion vectors.
type dvPositions struct {
	java    *serverInstance
	session javaSession
	pending map[string]*pendingVector // data file → positions not sent yet
	count   int                       // positions in pending
	sent    int                       // positions Java holds for this unit
}

// pendingVector is one data file's positions not sent yet.
type pendingVector struct {
	values    []any // the partition values the file's entry carries
	positions []int64
}

func newDVPositions(java *serverInstance, session javaSession) *dvPositions {
	return &dvPositions{java: java, session: session, pending: map[string]*pendingVector{}}
}

// add buffers one deleted row and sends the buffer once it holds deletionVectorBatchSize.
func (d *dvPositions) add(ctx context.Context, row rowReference) error {
	vector := d.pending[row.location.FilePath]
	if vector == nil {
		vector = &pendingVector{values: row.partition.Values}
		d.pending[row.location.FilePath] = vector
	}
	vector.positions = append(vector.positions, row.location.Position)
	d.count++
	if d.count < deletionVectorBatchSize {
		return nil
	}
	return d.flush(ctx)
}

// flush sends every buffered position to Java. Nil-safe.
func (d *dvPositions) flush(ctx context.Context) error {
	if d == nil || d.count == 0 {
		return nil
	}
	entries := make([]*proto.ArrowPayload_DeletionVectorBatch_Entry, 0, len(d.pending))
	for _, path := range slices.Sorted(maps.Keys(d.pending)) { // one order on every run
		vector := d.pending[path]
		values, err := toProtoPartitionValues(vector.values)
		if err != nil {
			return err
		}
		entries = append(entries, &proto.ArrowPayload_DeletionVectorBatch_Entry{
			DataFilePath:    path,
			Positions:       vector.positions,
			PartitionValues: values,
		})
	}
	if err := d.java.SendDeletionVectors(ctx, d.session, entries); err != nil {
		return err
	}
	d.sent += d.count
	d.count = 0
	clear(d.pending)
	return nil
}

// empty reports that the unit deletes nothing through deletion vectors. Nil-safe.
func (d *dvPositions) empty() bool {
	return d == nil || d.count+d.sent == 0
}
