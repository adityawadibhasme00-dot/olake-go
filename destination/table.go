package destination

import (
	"context"
	"fmt"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/memory"

	"github.com/datazip-inc/olake/types"
)

// Table is one stream's destination table for a sync: the one place that holds the stream's
// settings. It turns the stream's rows into the Arrow records its engine writes (convert, evolve,
// filter) the same way for every engine, and starts the engine's units of work. Safe for
// concurrent use: everything it holds is read-only after OpenTable, and the engine table locks
// itself.
type Table struct {
	settings  types.TableSettings
	engine    EngineTable
	converter *converter
	filter    *rowFilter // nil: nothing to filter
	metrics   *Metrics
}

// Allocator allocates every record and mask the destination builds. Tests swap in a checked one to
// prove no Arrow memory is left behind.
var Allocator memory.Allocator = memory.DefaultAllocator

// OpenTable opens the stream's table on engine: created if missing, its schema loaded.
func OpenTable(ctx context.Context, engine Engine, settings types.TableSettings) (*Table, error) {
	engineTable, err := engine.OpenTable(ctx, settings)
	if err != nil {
		return nil, fmt.Errorf("failed to open table for stream[%s]: %w", settings.Table.StreamID, err)
	}
	table := &Table{
		settings: settings,
		engine:   engineTable,
		metrics:  &Metrics{table: settings.Table.StreamID},
	}
	table.converter = &converter{settings: &table.settings, allocator: Allocator, metrics: table.metrics}
	table.filter = newRowFilter(&table.settings, Allocator, table.metrics)
	return table, nil
}

// StreamID is the ID of the stream the table belongs to.
func (t *Table) StreamID() string { return t.settings.Table.StreamID }

// Metrics are the table's per-stage timers and counters for this sync.
func (t *Table) Metrics() *Metrics { return t.metrics }

// NewWriter starts one unit of work and returns the committed state, read fresh.
func (t *Table) NewWriter(ctx context.Context, options WriterOptions) (Writer, *types.MetadataState, error) {
	writer, state, err := t.engine.NewWriter(ctx, options)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to create writer for stream[%s]: %w", t.StreamID(), err)
	}
	return writer, state, nil
}

// Prepare turns rows into the records writer writes: converted with the table's latest schema
// (evolved through writer when the rows need new or wider columns), then filtered. Records come in
// row order; the caller owns them.
func (t *Table) Prepare(ctx context.Context, writer Writer, rows []types.RawRecord, filter FilterOptions,
) ([]arrow.RecordBatch, error) {
	records, err := t.converter.convert(ctx, t.engine.Schema(), writer, rows)
	if err != nil {
		return nil, err
	}
	t.metrics.Rows.Add(int64(len(rows)))
	return t.filter.apply(ctx, records, filter)
}
