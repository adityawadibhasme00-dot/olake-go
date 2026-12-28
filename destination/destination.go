// Package destination writes a stream's rows into its destination table.
//
// Three roles, one job each:
//   - Engine (Iceberg, Parquet): the storage. It opens tables, starts a Writer per unit of work and
//     commits files with their state. It never sees a stream or a row, only Arrow records.
//   - Table: one stream's table. It holds the stream's settings and turns rows into the Arrow
//     records its engine writes: convert, evolve, filter. The same for every engine.
//   - Writer: one unit of work on one table: write records, then commit or abort.
package destination

import (
	"context"
	"fmt"

	"github.com/apache/arrow-go/v18/arrow"

	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/errs"
)

// codeDestinationTypeInvalid names a destination type the config asked for and no engine serves.
const codeDestinationTypeInvalid = "destination.type_invalid"

// NewEngineFunc parses an engine's config and starts its process resources (Iceberg: the Java sidecar).
type NewEngineFunc func(config any) (Engine, error)

// Registered maps a destination type to its engine. Engines add themselves in init(); read-only after.
var Registered = map[types.DestinationType]NewEngineFunc{}

// NewEngine starts the engine the config names. The caller closes it.
func NewEngine(config *types.WriterConfig) (Engine, error) {
	newEngine, ok := Registered[config.Type]
	if !ok {
		return nil, errs.Precondition(errs.ConfigInvalid, codeDestinationTypeInvalid,
			fmt.Errorf("invalid destination type [%s]", config.Type))
	}
	engine, err := newEngine(config.WriterConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize destination: %w", err)
	}
	return engine, nil
}

// Engine is one per process: connections, the Java sidecar and every table it opened. Safe for
// concurrent use.
type Engine interface {
	// ValidateTable refuses settings this engine can't write. No I/O: every table is validated
	// before any is created.
	ValidateTable(settings types.TableSettings) error
	// Check proves the engine can reach its storage and create a table there.
	Check(ctx context.Context) error
	// OpenTable creates the table if missing and loads its schema. Once per stream per sync.
	OpenTable(ctx context.Context, settings types.TableSettings) (EngineTable, error)
	// DropTables removes tables and their row indexes without opening them: opening creates.
	DropTables(ctx context.Context, tables []types.TableRef) error
	// Close closes every table the engine opened, then its process resources. Call it after every
	// Writer has ended.
	Close(ctx context.Context) error
}

// EngineTable is the engine's side of one table: its schema and its units of work. Safe for
// concurrent use: NewWriter, schema changes and commits run one at a time under the table's lock;
// Schema never blocks.
type EngineTable interface {
	// Schema is the latest committed schema with field IDs: an atomic load, no catalog call.
	Schema() *arrow.Schema
	// NewWriter starts one unit of work and returns the committed state, read fresh (olake_2pc).
	NewWriter(ctx context.Context, options WriterOptions) (Writer, *types.MetadataState, error)
}

// Writer is one unit of work, used by one goroutine at a time.
type Writer interface {
	// FillUnavailable fills the values the source left out (Postgres unchanged TOAST) of the first
	// rows, in order, up to maxBytes, and returns how many rows are ready: at least 1. A Writer
	// with nothing to fill returns len(rows).
	FillUnavailable(ctx context.Context, rows []types.RawRecord, maxBytes int64) (int, error)
	// EvolveSchema has the table take columns a batch needs (new names, or values a column can't
	// hold), merged into its latest schema by SchemaChanges, and returns the table's schema with
	// field IDs. It fails when the table can't take a change.
	EvolveSchema(ctx context.Context, columns []arrow.Field) (*arrow.Schema, error)
	// Write takes ownership of record and writes it as it is; it may roll files.
	Write(ctx context.Context, record arrow.RecordBatch) error
	// Commit closes the files with no lock held, then commits files and state together under the
	// table's lock. Called once.
	Commit(ctx context.Context, state *types.MetadataState) error
	// Abort deletes local files only. Idempotent, and safe after a failed Commit.
	Abort(ctx context.Context) error
}

// NothingUnavailable is FillUnavailable for a Writer whose engine stores every value as it comes.
type NothingUnavailable struct{}

// FillUnavailable has nothing to fill: every row is ready.
func (NothingUnavailable) FillUnavailable(_ context.Context, rows []types.RawRecord, _ int64) (int, error) {
	return len(rows), nil
}

// WriterOptions describe one unit of work.
type WriterOptions struct {
	// ThreadID is the thread ThreadID: stable across retries for backfill, cursor max values for
	// incremental, a new ULID per attempt for CDC.
	ThreadID string
	// Backfill marks an insert-only unit: no deletes, and many may run at once on one table.
	Backfill bool
}
