package iceberg

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/spf13/viper"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/pkg/indexdb"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
	"github.com/datazip-inc/olake/utils/errs"
	"github.com/datazip-inc/olake/utils/logger"
)

// icebergDestination is the Engine: one per process. It owns the Java sidecar and every table it
// opened.
type icebergDestination struct {
	config *Config         // catalog, storage, credentials
	java   *serverInstance // Java sidecar: process and gRPC clients

	mu     sync.Mutex      // tables
	tables []*icebergTable // every table OpenTable returned; Close closes them
}

func init() { destination.Registered[types.Iceberg] = newDestination }

// newDestination parses the Iceberg config and starts the Java sidecar.
func newDestination(rawConfig any) (destination.Engine, error) {
	config := &Config{}
	if err := utils.Unmarshal(rawConfig, config); err != nil {
		return nil, fmt.Errorf("failed to unmarshal iceberg config: %w", err)
	}
	java, err := startServer(config)
	if err != nil {
		return nil, fmt.Errorf("failed to start iceberg server: %w", err)
	}
	return &icebergDestination{config: config, java: java}, nil
}

// database is the table's Iceberg namespace: the stream's override, else the destination's default
// database, else the source namespace.
func (d *icebergDestination) database(tableRef types.TableRef) string {
	switch {
	case tableRef.Database != "":
		return tableRef.Database
	case d.config.IcebergDatabase != "":
		return d.config.IcebergDatabase
	}
	return tableRef.Namespace
}

// identifier is the Iceberg identifier "<database>.<table>".
func (d *icebergDestination) identifier(tableRef types.TableRef) string {
	return d.database(tableRef) + "." + tableRef.DestinationTable
}

// indexDatabase names the row-index directory: the stream's own database, else the source
// namespace, never the destination's default database. This matches the directory earlier versions
// wrote.
func indexDatabase(tableRef types.TableRef) string {
	if tableRef.Database != "" {
		return tableRef.Database
	}
	return tableRef.Namespace
}

// icebergPartitionRegex is the partition regex grammar: {column, transform} blocks.
var icebergPartitionRegex = regexp.MustCompile(constants.PartitionRegexIceberg)

// ValidateTable refuses an update type Iceberg doesn't know and a partition regex with no
// {column, transform} block. Java lower-cases a transform, turns an unknown one into identity with
// a warning, and an existing table keeps its spec.
func (d *icebergDestination) ValidateTable(settings types.TableSettings) error {
	if err := settings.UpdateType.Validate(); err != nil {
		return errs.Precondition(errs.ConfigInvalid, codeUpdateTypeInvalid,
			fmt.Errorf("stream %s: %w", settings.Table.StreamID, err))
	}
	if settings.PartitionRegex != "" && len(icebergPartitionRegex.FindAllStringSubmatch(settings.PartitionRegex, -1)) == 0 {
		return errs.Precondition(errs.ConfigInvalid, codePartitionRegexNoMatch,
			fmt.Errorf("no matches found for partition regex: %s", settings.PartitionRegex))
	}
	return nil
}

// Check creates or loads the test table test_olake.test_olake (DESTINATION_DATABASE_PREFIX prefixed
// when set) to prove the catalog accepts the config and can create a table. No row is written or
// committed.
func (d *icebergDestination) Check(ctx context.Context) error {
	database := "test_olake"
	if prefix := viper.GetString(constants.DestinationDatabasePrefix); prefix != "" {
		database = fmt.Sprintf("%s_%s", utils.Reformat(prefix), database)
	}
	ctx, cancel := context.WithTimeout(ctx, 300*time.Second)
	defer cancel()
	// The raw layout. Never updated, so no delete mode matters: equality constrains the table least
	// (format version 2, no row index).
	table, err := d.openTable(ctx, types.TableSettings{
		Table: types.TableRef{StreamID: database, Database: database, Namespace: database, DestinationTable: database},
		Columns: []types.TableColumn{
			{Name: constants.CdcTimestamp, Type: types.TimestampMicro, Olake: true},
			{Name: constants.OlakeID, Type: types.String, Olake: true},
			{Name: constants.OlakeTimestamp, Type: types.TimestampMicro, Olake: true},
			{Name: constants.OpType, Type: types.String, Olake: true},
		},
		Raw:        true,
		Append:     true,
		UpdateType: types.UpdateTypeEquality,
	})
	if err != nil {
		return fmt.Errorf("failed to create or get table: %w", err)
	}
	logger.Infof("Check: created or loaded table %s.%s", database, database)
	return table.close()
}

// OpenTable loads or creates the table (GET_OR_CREATE_TABLE) with the starting schema, the
// partition fields and the identifier field _olake_id, declared in every mode unless the config
// sets no_identifier_fields. It uses a short Java session, closed before OpenTable returns: every
// later Java call runs on the session of the Writer doing the work. Java answers with the schema
// and its field IDs, the partition spec, the write properties and whether the table has
// identifier fields, so the partitioner and the file settings follow the table, not the stream's
// regex. Java sets the format version: a new table is created at the mode's minimum (deletion
// vectors: v3); an existing table under deletion vectors is upgraded to v3; equality or position
// mode on a v3 table fails.
func (d *icebergDestination) OpenTable(ctx context.Context, settings types.TableSettings,
) (destination.EngineTable, error) {
	table, err := d.openTable(ctx, settings)
	if err != nil {
		return nil, err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.tables = append(d.tables, table)
	return table, nil
}

// openTable opens the table without keeping it: the caller closes it.
func (d *icebergDestination) openTable(ctx context.Context, settings types.TableSettings) (*icebergTable, error) {
	request, err := d.createTableRequest(settings)
	if err != nil {
		return nil, err
	}
	table := &icebergTable{destination: d, settings: settings, identifier: d.identifier(settings.Table), request: request}
	// ID: the stream ID. Unique per sync, and never a thread ID, which adds a suffix to it. Java
	// keys sessions by ID alone.
	session, tableMetadata, err := d.java.OpenSession(ctx, settings.Table.StreamID, request, !settings.Append)
	if err != nil {
		return nil, err
	}
	d.java.closeQuietly(ctx, session) // nothing else uses it

	description := tableMetadata.description
	if table.settings.UpdateType == types.UpdateTypeEquality && !table.settings.Append && !description.GetHasIdentifierFields() {
		// Equality deletes need the table's identifier fields; without them the stream is written
		// in append mode.
		logger.Infof("Table[%s]: no identifier fields, upsert is not possible: falling back to append", table.identifier)
		table.settings.Append = true
	}
	schema, err := publishedSchema(tableMetadata.schema) // Iceberg → Arrow; "PARQUET:field_id" metadata
	if err != nil {
		return nil, errs.Precondition(errs.SchemaUnsupported, codeTableSchemaInvalid, fmt.Errorf("table[%s]: %w", table.identifier, err))
	}
	// Write reads every row's key (_olake_id) and operation (_op_type): find their columns once.
	table.idColumn = stringColumn(schema, constants.OlakeID)
	table.opTypeColumn = stringColumn(schema, constants.OpType)
	if table.idColumn < 0 || table.opTypeColumn < 0 {
		return nil, errs.Precondition(errs.SchemaUnsupported, codeTableSchemaInvalid,
			fmt.Errorf("table[%s] needs string columns %s and %s", table.identifier, constants.OlakeID, constants.OpType))
	}
	table.schema.Store(schema)
	if table.partitioner, err = newPartitioner(description.GetPartitionFields(), schema); err != nil { // the table's spec
		return nil, fmt.Errorf("table[%s]: %w", table.identifier, err)
	}
	if table.properties, err = newTableProperties(table.identifier, description.GetWriteProperties(), schema); err != nil {
		return nil, fmt.Errorf("table[%s]: %w", table.identifier, err)
	}
	// Position and deletion-vector modes only; append mode has no row index.
	if !table.settings.Append && table.settings.UpdateType.NeedsTableIndex(types.Iceberg) {
		// <base>/<override or namespace>/<key>-<sha256(key)[:6]>, the layout earlier versions
		// wrote, so an upgrade reuses the index instead of rebuilding it from a full table scan.
		if table.index, err = indexdb.OpenKey(indexDatabase(settings.Table), settings.Table.StreamID); err != nil {
			return nil, fmt.Errorf("failed to open the row index of stream %s: %w", settings.Table.StreamID, err)
		}
	}
	return table, nil
}

// stringColumn returns the position of the string column name in schema, or -1 when there is none.
func stringColumn(schema *arrow.Schema, name string) int {
	indices := schema.FieldIndices(name)
	if len(indices) == 0 || schema.Field(indices[0]).Type.ID() != arrow.STRING {
		return -1
	}
	return indices[0]
}

// createTableRequest builds the table part of GET_OR_CREATE_TABLE from the table's settings. It
// sends nothing.
func (d *icebergDestination) createTableRequest(settings types.TableSettings) (tableRequest, error) {
	starting := destination.StartingSchema(&settings)
	schema := make([]*proto.IcebergPayload_SchemaField, 0, starting.NumFields())
	for _, field := range starting.Fields() {
		iceType, err := icebergTypeOf(field.Type)
		if err != nil {
			return tableRequest{}, fmt.Errorf("stream %s, column %q: %w", settings.Table.StreamID, field.Name, err)
		}
		schema = append(schema, &proto.IcebergPayload_SchemaField{Key: field.Name, IceType: iceType})
	}
	return tableRequest{
		namespace:         d.database(settings.Table),
		name:              settings.Table.DestinationTable,
		schema:            schema,
		partition:         partitionRequest(settings.Partitions),
		deleteMode:        protoDeleteMode(settings.UpdateType),
		declareIdentifier: !d.config.NoIdentifierFields,
	}, nil
}

// partitionRequest is the partition fields of a new table: one per {column, transform} block,
// in order. A block without a transform is skipped, as the partition regex skips it.
func partitionRequest(fields []types.PartitionField) []*proto.IcebergPayload_PartitionField {
	partitionFields := make([]*proto.IcebergPayload_PartitionField, 0, len(fields))
	for _, field := range fields {
		if len(field.Args) == 0 {
			continue
		}
		partitionFields = append(partitionFields, &proto.IcebergPayload_PartitionField{Field: field.Column, Transform: strings.Join(field.Args, ", ")})
	}
	return partitionFields
}

// DropTables drops each row index (always; a missing index is a no-op), then each table
// with one Java DROP_TABLE. It never opens a table.
func (d *icebergDestination) DropTables(ctx context.Context, refs []types.TableRef) error {
	if len(refs) == 0 {
		logger.Info("No streams selected for clearing Iceberg destination, skipping operation")
		return nil
	}
	logger.Infof("Starting Clear Iceberg destination for %d selected tables", len(refs))
	for _, tableRef := range refs {
		if err := indexdb.DropKey(indexDatabase(tableRef), tableRef.StreamID); err != nil {
			return err
		}
	}
	for _, tableRef := range refs {
		identifier := d.identifier(tableRef)
		logger.Infof("Dropping Iceberg table: %s", identifier)
		if err := d.java.DropTable(ctx, identifier); err != nil {
			return err
		}
	}
	logger.Info("Successfully cleared Iceberg destination for selected streams")
	return nil
}

// Close closes every table it opened (their row indexes), then stops the Java sidecar. Called after
// every Writer has ended.
func (d *icebergDestination) Close(ctx context.Context) error {
	if d.java == nil {
		return errors.New("iceberg destination is not started")
	}
	d.mu.Lock()
	tables := d.tables
	d.tables = nil
	d.mu.Unlock()
	var closeErrors []error
	for _, table := range tables {
		closeErrors = append(closeErrors, table.close())
	}
	d.java.Shutdown(ctx)
	return errors.Join(closeErrors...)
}
