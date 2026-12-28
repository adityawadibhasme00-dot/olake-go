package pipeline

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/apache/arrow-go/v18/arrow"

	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
	"github.com/datazip-inc/olake/utils/logger"
)

// ThreadOptions describe one unit of work.
type ThreadOptions struct {
	ThreadID string // stable across retries for backfill, cursor max values for incremental, per run for CDC
	Backfill bool   // an insert-only unit
	Filter   destination.FilterOptions
}

// Thread is one unit of work: a backfill, a CDC run of one stream, an incremental run. It
// batches the rows the driver pushes, has each full batch written in the background, one at a time
// and in source order, and ends the unit with a commit or an abort. The driver's goroutine calls
// Push and Close, never at the same time; a batch changes owner when it is sent, so nothing holds a
// lock. Every Thread must be closed.
type Thread struct {
	pool    *Pool
	table   *destination.Table
	writer  destination.Writer
	options ThreadOptions

	pendingRows  []types.RawRecord // filled by Push on the driver's goroutine
	pendingBytes int64             // source bytes in pendingRows

	ctx   context.Context // NewThread's: batches and the commit run under it
	group *utils.CxGroup  // writes the batches one at a time and keeps the first error

	rowsPushed, rowsFiltered, bytesPushed atomic.Int64 // this unit's share of the stats, for the rollback
}

// NewThread starts one unit of work on the stream's table and returns the committed state, read
// fresh: the engine reads olake_2pc (dedup_inserts included) under the table's lock.
func (p *Pool) NewThread(ctx context.Context, stream types.StreamInterface, options ThreadOptions,
) (*Thread, *types.MetadataState, error) {
	table, ok := p.tables[stream.ID()]
	if !ok {
		return nil, nil, fmt.Errorf("stream [%s] is not part of this sync", stream.ID())
	}
	writer, state, err := table.NewWriter(ctx,
		destination.WriterOptions{ThreadID: options.ThreadID, Backfill: options.Backfill})
	if err != nil {
		return nil, nil, err
	}
	thread := &Thread{
		pool: p, table: table, writer: writer, options: options, ctx: ctx,
		pendingRows: make([]types.RawRecord, 0, p.batchRecords),
		group:       utils.NewCGroupWithLimit(ctx, 1), // one batch at a time: see sendBatch
	}
	p.stats.ThreadCount.Add(1)
	return thread, state, nil
}

// Push adds one row to the batch and sends the batch once it holds batchRecords rows or batchBytes
// source bytes. Counters are live and roll back if the unit fails.
func (t *Thread) Push(ctx context.Context, record types.RawRecord, sourceBytes int64) error {
	// The group's context ends with NewThread's and with the first failed batch.
	if err := cmp.Or(ctx.Err(), context.Cause(t.group.Ctx())); err != nil {
		return err
	}
	t.pool.stats.ReadCount.Add(1)
	t.pool.stats.BytesRead.Add(sourceBytes)
	t.rowsPushed.Add(1)
	t.bytesPushed.Add(sourceBytes)

	t.pendingRows = append(t.pendingRows, record)
	t.pendingBytes += sourceBytes
	if len(t.pendingRows) >= t.pool.batchRecords || t.pendingBytes >= t.pool.batchBytes {
		t.sendBatch()
	}
	return nil
}

// sendBatch hands the pending rows to the group and waits until the batch before them is written.
// The group runs one batch at a time, so rows reach the writer in source order and a Thread holds
// at most two batches. That wait is the only backpressure on the reader.
func (t *Thread) sendBatch() {
	defer t.table.Metrics().AddElapsed(&t.table.Metrics().PushWait, time.Now())
	rows := t.pendingRows
	t.group.Add(func(groupCtx context.Context) error {
		if err := groupCtx.Err(); err != nil {
			return err // canceled, or an earlier batch failed and the group keeps its error
		}
		// t.ctx, not groupCtx: that one ends once Close has waited for the group, and the commit
		// still works on what the writer opened here.
		return t.writeBatch(t.ctx, rows)
	})
	t.pendingRows = make([]types.RawRecord, 0, t.pool.batchRecords) // never touch the sent slice again
	t.pendingBytes = 0
}

// writeBatch writes one batch: the rows ready to write (TOAST values filled), prepared by the table,
// then handed to the writer, until every row is written.
func (t *Thread) writeBatch(ctx context.Context, rows []types.RawRecord) (err error) {
	defer destination.RecoverPanic("thread["+t.options.ThreadID+"]", &err)
	t.table.Metrics().Batches.Add(1)
	written := 0
	for len(rows) > 0 {
		ready, err := t.fillUnavailable(ctx, rows)
		if err != nil {
			return err
		}
		records, err := t.table.Prepare(ctx, t.writer, rows[:ready], t.options.Filter)
		if err != nil {
			return err
		}
		kept, err := t.write(ctx, records)
		if err != nil {
			return err
		}
		t.countFiltered(int64(ready - kept))
		written += kept
		rows = rows[ready:]
	}
	logger.Infof("Thread[%s]: successfully wrote %d records", t.options.ThreadID, written)
	return nil
}

// fillUnavailable has the writer fill the values the source left out of the first rows and returns
// how many rows are ready. It is called for every batch: a writer that caches values must see every
// row, or a later fill gets a stale value.
func (t *Thread) fillUnavailable(ctx context.Context, rows []types.RawRecord) (int, error) {
	defer t.table.Metrics().AddElapsed(&t.table.Metrics().FillUnavailable, time.Now())
	ready, err := t.writer.FillUnavailable(ctx, rows, t.pool.batchBytes)
	if err != nil {
		return 0, fmt.Errorf("failed to recover unavailable values: %w", err)
	}
	if ready < 1 || ready > len(rows) { // the contract is "at least 1": never loop on 0
		return 0, fmt.Errorf("value resolver filled %d of %d records", ready, len(rows))
	}
	return ready, nil
}

// write hands every record to the writer, which owns each from then on, and returns the rows
// written. On error the records not handed over are released.
func (t *Thread) write(ctx context.Context, records []arrow.RecordBatch) (int, error) {
	metrics := t.table.Metrics()
	defer metrics.AddElapsed(&metrics.Write, time.Now())
	rows := 0
	for index, record := range records {
		rows += int(record.NumRows())
		metrics.Records.Add(1)
		if err := t.writer.Write(ctx, record); err != nil {
			releaseRecords(records[index+1:])
			return 0, fmt.Errorf("failed to write records: %w", err)
		}
	}
	return rows, nil
}

// countFiltered adds the rows the filter dropped to the stats.
func (t *Thread) countFiltered(rows int64) {
	t.pool.stats.RecordsFiltered.Add(rows)
	t.rowsFiltered.Add(rows)
}

// Close ends the unit: commit when every pushed row is written and the driver's context is alive;
// abort otherwise. Call it once.
func (t *Thread) Close(ctx context.Context, state *types.MetadataState) (err error) {
	defer t.pool.stats.ThreadCount.Add(-1)
	defer func() {
		if err != nil {
			t.rollbackStats() // the counters count committed units only
		}
	}()
	if len(t.pendingRows) > 0 && ctx.Err() == nil {
		t.sendBatch() // the last, partial batch
	}
	writeErr := t.group.Block()              // nil: every batch sent was written
	cleanupCtx := context.WithoutCancel(ctx) // Abort only frees what the unit holds: a cancel can't skip it
	if err := errors.Join(writeErr, ctx.Err()); err != nil {
		return errors.Join(err, t.abort(cleanupCtx)) // canceled or failed: never commit
	}
	// Footers, uploads, then the commit under the table's lock. Under ctx: a stop cancels all of it.
	metrics := t.table.Metrics()
	start := time.Now()
	err = t.writer.Commit(ctx, state)
	metrics.AddElapsed(&metrics.Commit, start)
	if err != nil {
		// The commit may have applied and only its answer got lost, or a cancel cut it. Abort is
		// still safe: it deletes no uploaded file, and the retry's NewWriter reads the committed state.
		return errors.Join(fmt.Errorf("failed to commit: %w", err), t.abort(cleanupCtx))
	}
	return nil
}

// abort ends the writer without a commit.
func (t *Thread) abort(ctx context.Context) error {
	if err := t.writer.Abort(ctx); err != nil {
		return fmt.Errorf("failed to abort: %w", err)
	}
	return nil
}

// rollbackStats takes this unit's rows, filtered rows and bytes back out of the pool's counters.
func (t *Thread) rollbackStats() {
	t.pool.stats.ReadCount.Add(-t.rowsPushed.Swap(0))
	t.pool.stats.RecordsFiltered.Add(-t.rowsFiltered.Swap(0))
	t.pool.stats.BytesRead.Add(-t.bytesPushed.Swap(0))
}

// releaseRecords releases every non-nil record.
func releaseRecords(records []arrow.RecordBatch) {
	for _, record := range records {
		if record != nil {
			record.Release()
		}
	}
}
