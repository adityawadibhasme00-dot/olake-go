package destination

import (
	"fmt"
	"sync/atomic"
	"time"
)

// Metrics holds one table's per-stage timers and counters for a sync. They show which stage is the
// bottleneck (waiting on the writer, TOAST, convert, filter, write or commit), so we know what to
// speed up next. Every unit of the table adds to them directly: atomic adds, no locks.
//
// Flatten runs inside build and detect, row by row, so it has no timer of its own: two clock reads
// per row would cost more than the flatten. Files, row groups, footers, uploads and the commit's
// lock wait happen inside the engine; Commit is the whole Writer.Commit call.
type Metrics struct {
	table string // the stream ID: names the table in the log line

	PushWait        atomic.Int64 // ns the reader waited for the batch before it to be written
	FillUnavailable atomic.Int64 // ns in Writer.FillUnavailable
	Build, Detect   atomic.Int64 // ns converting rows; detecting the columns a batch adds
	Evolve          atomic.Int64 // ns in Writer.EvolveSchema
	Filter          atomic.Int64 // ns in the stream filter
	Write, Commit   atomic.Int64 // ns in Writer.Write, Writer.Commit

	Batches, Rows, Records atomic.Int64 // batches and rows converted; records handed to Writer.Write
	Evolutions             atomic.Int64 // Writer.EvolveSchema calls
}

// AddElapsed adds the time from start to now to timer.
func (m *Metrics) AddElapsed(timer *atomic.Int64, start time.Time) {
	timer.Add(int64(time.Since(start)))
}

// String is one log line: the counters, then each stage's time.
func (m *Metrics) String() string {
	rounded := func(timer *atomic.Int64) time.Duration {
		return time.Duration(timer.Load()).Round(time.Millisecond)
	}
	return fmt.Sprintf("stream[%s]: batches=%d rows=%d records=%d evolutions=%d | push_wait=%s toast=%s "+
		"build=%s detect=%s evolve=%s filter=%s write=%s commit=%s",
		m.table, m.Batches.Load(), m.Rows.Load(), m.Records.Load(), m.Evolutions.Load(),
		rounded(&m.PushWait), rounded(&m.FillUnavailable), rounded(&m.Build), rounded(&m.Detect),
		rounded(&m.Evolve), rounded(&m.Filter), rounded(&m.Write), rounded(&m.Commit))
}
