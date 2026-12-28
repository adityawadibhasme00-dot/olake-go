// Package pipeline moves a sync's rows from the driver to the destination: one Pool per sync, one
// Thread per unit of work. It batches rows, keeps them in source order, applies backpressure and
// ends each unit with a commit or an abort. What a row becomes, and where it is stored, is the
// destination's.
package pipeline

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"sync/atomic"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
	"github.com/datazip-inc/olake/utils/errs"
	"github.com/datazip-inc/olake/utils/logger"
)

// codeFilterInvalid names a stream filter that can't be parsed.
const codeFilterInvalid = "destination.filter_invalid"

// openTablesAtOnce is how many tables NewPool opens at the same time.
const openTablesAtOnce = 8

// Pool is one sync's tables, one per stream, and the sync's counters. The engine belongs to the
// caller: it starts it before the Pool and closes it after the last Thread.
type Pool struct {
	tables       map[string]*destination.Table // stream ID → its table; read-only after NewPool
	batchRecords int                           // rows per batch: the --destination-buffer-size flag
	batchBytes   int64                         // source bytes per batch
	stats        *Stats
}

// NewPool validates every stream's table settings, checks that the engine can reach its storage
// and opens one table per stream. Every config error fails here, before any table is created or
// any row read.
func NewPool(ctx context.Context, engine destination.Engine, streams []types.StreamInterface,
	batchSize int64) (*Pool, error) {
	settings, err := validatedSettings(engine, streams)
	if err != nil {
		return nil, err
	}
	stopCheck := logger.TrackTiming("destination", "check")
	err = engine.Check(ctx)
	stopCheck()
	if err != nil {
		return nil, fmt.Errorf("failed to test destination: %w", err)
	}
	tables, err := openTables(ctx, engine, settings)
	if err != nil {
		return nil, err
	}
	return &Pool{
		tables: tables,
		// a batch below one row means one row per batch, as earlier versions read it
		batchRecords: int(max(batchSize, 1)),
		batchBytes:   constants.MaxDestinationBatchBytes,
		stats:        &Stats{},
	}, nil
}

// validatedSettings builds each stream's table settings once and has the engine validate them.
func validatedSettings(engine destination.Engine, streams []types.StreamInterface) ([]types.TableSettings, error) {
	seen := make(map[string]bool, len(streams))
	validated := make([]types.TableSettings, 0, len(streams))
	for _, stream := range streams {
		if seen[stream.ID()] {
			continue
		}
		seen[stream.ID()] = true
		settings, err := stream.TableSettings()
		if err != nil {
			return nil, errs.Precondition(errs.ConfigInvalid, codeFilterInvalid, err)
		}
		if err := settings.Validate(); err != nil {
			return nil, err
		}
		if err := engine.ValidateTable(settings); err != nil {
			return nil, err
		}
		validated = append(validated, settings)
	}
	return validated, nil
}

// openTables opens every table, a few at a time.
func openTables(ctx context.Context, engine destination.Engine, settings []types.TableSettings,
) (map[string]*destination.Table, error) {
	opened := make([]*destination.Table, len(settings))
	err := utils.Concurrent(ctx, settings, openTablesAtOnce, func(ctx context.Context,
		tableSettings types.TableSettings, index int) (err error) {
		defer destination.RecoverPanic("open table["+tableSettings.Table.StreamID+"]", &err)
		opened[index], err = destination.OpenTable(ctx, engine, tableSettings)
		return err
	})
	if err != nil {
		return nil, err
	}
	tables := make(map[string]*destination.Table, len(opened))
	for _, table := range opened {
		tables[table.StreamID()] = table
	}
	return tables, nil
}

// GetStats returns the sync's counters.
func (p *Pool) GetStats() *Stats { return p.stats }

// AddRecordsToSyncStats adds count to the rows the sync expects to read.
func (p *Pool) AddRecordsToSyncStats(count int64) { p.stats.TotalRecordsToSync.Add(count) }

// LogMetrics logs one line per table that wrote anything: its per-stage times for the sync.
func (p *Pool) LogMetrics() {
	for _, streamID := range slices.Sorted(maps.Keys(p.tables)) {
		if metrics := p.tables[streamID].Metrics(); metrics.Batches.Load() > 0 {
			logger.Infof("destination stages %s", metrics)
		}
	}
}

// Stats counts a sync's rows and bytes. Threads add to it live and roll their part back when a
// unit fails; protocol reads it for the sync's progress and final counts.
type Stats struct {
	TotalRecordsToSync atomic.Int64 // total records that are required to sync
	ReadCount          atomic.Int64 // records that got read
	RecordsFiltered    atomic.Int64 // records that got filtered
	ThreadCount        atomic.Int64 // total number of writer threads
	BytesRead          atomic.Int64 // source bytes read (added live per record via Push, rolled back on unit failure)
}
