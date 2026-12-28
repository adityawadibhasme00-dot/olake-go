package iceberg

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/apache/arrow-go/v18/parquet/compress"
	"github.com/apache/arrow-go/v18/parquet/file"
	"github.com/apache/arrow-go/v18/parquet/pqarrow"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/genproto/googleapis/rpc/errdetails"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	protobuf "google.golang.org/protobuf/proto"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/destinationtest"
	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
	"github.com/datazip-inc/olake/utils/errs"
	"github.com/datazip-inc/olake/utils/testutils/testhandler"
)

func TestOpenTableRequest(t *testing.T) {
	java := newFakeJava()
	java.description.PartitionFields = []*proto.PartitionSpecField{
		{SourceColumn: "s", SourceId: 5, Transform: "bucket[4]", FieldId: 1000, Name: "s_bucket"},
		{SourceColumn: constants.OlakeTimestamp, SourceId: 2, Transform: "day", FieldId: 1001, Name: "ts_day"},
	}
	engine := fakeDestination(t, java)
	settings := fakeSettings(types.UpdateTypeEquality)
	settings.Partitions = []types.PartitionField{
		{Column: "s", Source: "s", Args: []string{"bucket[4]"}},
		{Column: constants.OlakeTimestamp, Source: constants.OlakeTimestamp, Args: []string{"day"}},
		{Column: "n", Source: "n"}, // no transform: not a partition field
	}
	table := openFake(t, engine, settings)

	opens := java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)
	require.Len(t, opens, 1)
	request := opens[0]
	assert.Equal(t, "db-t", request.GetThreadId(), "OpenTable's session is the stream's key")
	assert.Equal(t, "db", request.GetNamespace())
	assert.Equal(t, "t", request.GetDestTableName())
	assert.Equal(t, constants.OlakeID, request.GetIdentifierField())
	assert.True(t, request.GetDeclareIdentifierFields())
	assert.True(t, request.GetUpsert())
	assert.True(t, request.GetDescribeTable())
	assert.Equal(t, proto.IcebergPayload_DELETE_MODE_EQUALITY, request.GetDeleteMode())
	types := map[string]string{}
	for _, column := range request.GetSchema() {
		types[column.GetKey()] = column.GetIceType()
	}
	assert.Equal(t, map[string]string{constants.CdcTimestamp: "timestamptz", constants.OlakeID: "string",
		constants.OlakeTimestamp: "timestamptz", constants.OpType: "string", "n": "int", "s": "string"}, types)
	require.Len(t, request.GetPartitionFields(), 2)
	assert.Equal(t, "s", request.GetPartitionFields()[0].GetField())
	assert.Equal(t, "bucket[4]", request.GetPartitionFields()[0].GetTransform())
	assert.Equal(t, []string{"db-t"}, java.callsOf(closeSession), "the short session is closed at once")

	// The table'schema schema, with its field IDs and version.
	schema := table.Schema()
	require.Equal(t, 5, schema.NumFields())
	for fieldIndex, field := range schema.Fields() {
		id, ok := fieldID(field)
		require.True(t, ok)
		assert.Equal(t, fieldIndex+1, id)
	}
	assert.False(t, schema.Field(0).Nullable, "_olake_id is required")
	schemaID, ids := schemaVersion(schema)
	assert.Zero(t, schemaID)
	assert.Equal(t, []int32{1}, ids)
	assert.Equal(t, 0, table.idColumn)
	assert.Equal(t, 2, table.opTypeColumn)
	assert.Nil(t, table.index, "equality mode keeps no row index")
	assert.Len(t, table.partitioner.fields, 2, "the table's spec")
}

func TestOpenTableSettings(t *testing.T) {
	t.Run("append", func(t *testing.T) {
		java := newFakeJava()
		engine := fakeDestination(t, java)
		settings := fakeSettings(types.UpdateTypePosition)
		settings.Append = true
		table := openFake(t, engine, settings)
		assert.False(t, java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)[0].GetUpsert())
		assert.Nil(t, table.index, "append mode keeps no row index")
	})
	t.Run("no identifier fields in the config", func(t *testing.T) {
		java := newFakeJava()
		engine := fakeDestination(t, java)
		engine.config.NoIdentifierFields = true
		openFake(t, engine, fakeSettings(types.UpdateTypePosition))
		assert.False(t, java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)[0].GetDeclareIdentifierFields())
	})
	t.Run("equality without identifier fields falls back to append", func(t *testing.T) {
		java := newFakeJava()
		java.description.HasIdentifierFields = false
		engine := fakeDestination(t, java)
		table := openFake(t, engine, fakeSettings(types.UpdateTypeEquality))
		assert.True(t, table.settings.Append)
		writer, _ := newFakeWriter(t, table, destination.WriterOptions{ThreadID: "cdc-1"})
		assert.False(t, java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)[1].GetUpsert())
		assert.False(t, writer.files.Writes(filewriter.EqualityDelete))
		assert.False(t, writer.files.Writes(filewriter.PositionDelete))
		require.NoError(t, writer.Abort(context.Background()))
	})
	t.Run("deletion vectors open the row index", func(t *testing.T) {
		java := newFakeJava()
		java.description.FormatVersion = 3 // Java creates or upgrades the table to v3 for this mode
		engine := fakeDestination(t, java)
		table := openFake(t, engine, fakeSettings(types.UpdateTypeDeletionVector))
		assert.NotNil(t, table.index)
	})
	t.Run("database", func(t *testing.T) {
		java := newFakeJava()
		engine := fakeDestination(t, java)
		engine.config.IcebergDatabase = "lake"
		settings := fakeSettings(types.UpdateTypePosition)
		settings.Table.Database = ""
		table := openFake(t, engine, settings)
		assert.Equal(t, "lake", java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)[0].GetNamespace(),
			"the destination's database when the stream sets none")
		assert.Equal(t, "lake.t", table.identifier)
		// The row index directory is under the stream's own database, else the source namespace.
		entries, err := os.ReadDir(filepath.Join(os.Getenv(constants.IndexDBDir), "db"))
		require.NoError(t, err)
		assert.Len(t, entries, 1)
	})
}

func TestOpenTableErrors(t *testing.T) {
	ctx := context.Background()
	t.Run("Java unreachable", func(t *testing.T) {
		java := newFakeJava()
		java.fail[getOrCreate] = status.Error(codes.Unavailable, "down")
		engine := fakeDestination(t, java)
		_, err := engine.OpenTable(ctx, fakeSettings(types.UpdateTypeEquality))
		require.ErrorContains(t, err, "down")
		assert.Equal(t, []string{"db-t"}, java.callsOf(closeSession))
	})
	t.Run("no description from an old jar", func(t *testing.T) {
		java := newFakeJava()
		java.description = nil
		engine := fakeDestination(t, java)
		_, err := engine.OpenTable(ctx, fakeSettings(types.UpdateTypeEquality))
		assert.ErrorContains(t, err, "the jar is older than this release")
	})
	for name, mutate := range map[string]func(schema *proto.IcebergSchema){
		"no _op_type":            func(schema *proto.IcebergSchema) { schema.Fields = append(schema.Fields[:2], schema.Fields[3:]...) },
		"_olake_id not a string": func(schema *proto.IcebergSchema) { schema.Fields[0].Type = "long" },
		"nested column": func(schema *proto.IcebergSchema) {
			schema.Fields[4].Type, schema.Fields[4].Fields = "struct", []*proto.IcebergField{{Id: 9, Name: "x", Type: "int"}}
		},
	} {
		t.Run(name, func(t *testing.T) {
			java := newFakeJava()
			mutate(java.schema)
			engine := fakeDestination(t, java)
			_, err := engine.OpenTable(ctx, fakeSettings(types.UpdateTypeEquality))
			require.Error(t, err)
			failure := errs.From(err)
			assert.Equal(t, errs.SchemaUnsupported, failure.Category)
			assert.Equal(t, codeTableSchemaInvalid, failure.Code)
		})
	}
	t.Run("partition source missing from the table", func(t *testing.T) {
		java := newFakeJava()
		java.description.PartitionFields = []*proto.PartitionSpecField{{SourceColumn: "gone", SourceId: 99, Transform: "identity", FieldId: 1000}}
		engine := fakeDestination(t, java)
		_, err := engine.OpenTable(ctx, fakeSettings(types.UpdateTypeEquality))
		require.Error(t, err)
	})
}

// ValidateTable refuses an unknown update type and a regex without blocks, before any Java call.
func TestValidateTable(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	validSettings := fakeSettings(types.UpdateTypeEquality)
	validSettings.PartitionRegex = "/{s, identity}"
	require.NoError(t, engine.ValidateTable(validSettings))

	cases := map[string]struct {
		settings func() types.TableSettings
		code     string
	}{
		"unknown update type": {func() types.TableSettings { return fakeSettings("upsert") }, codeUpdateTypeInvalid},
		"regex without blocks": {func() types.TableSettings {
			settings := fakeSettings(types.UpdateTypeEquality)
			settings.PartitionRegex = "s/identity"
			return settings
		}, codePartitionRegexNoMatch},
	}
	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			err := engine.ValidateTable(testCase.settings())
			require.Error(t, err)
			failure := errs.From(err)
			assert.Equal(t, errs.ConfigInvalid, failure.Category)
			assert.Equal(t, testCase.code, failure.Code)
		})
	}
	assert.Empty(t, java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE), "validation makes no Java call")
}

// Check creates or loads the test table. Nothing is written or committed.
func TestCheck(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	ctx := context.Background()
	require.NoError(t, engine.Check(ctx))
	open := java.requests(proto.IcebergPayload_GET_OR_CREATE_TABLE)
	require.Len(t, open, 1)
	assert.Equal(t, "test_olake", open[0].GetNamespace())
	assert.Equal(t, "test_olake", open[0].GetDestTableName())
	assert.False(t, open[0].GetUpsert())
	assert.Empty(t, java.commits(), "no test row is committed")
	assert.Empty(t, java.uploads(), "no test file is uploaded")

	java.fail[getOrCreate] = status.Error(codes.PermissionDenied, "no")
	err := engine.Check(ctx)
	assert.ErrorContains(t, err, "failed to create or get table")
}

func TestDropTables(t *testing.T) {
	java := newFakeJava()
	engine := fakeDestination(t, java)
	ctx := context.Background()
	settings := fakeSettings(types.UpdateTypePosition)
	table := openFake(t, engine, settings)
	require.NoError(t, table.close())
	indexDirectory := filepath.Join(os.Getenv(constants.IndexDBDir), "db")
	entries, err := os.ReadDir(indexDirectory)
	require.NoError(t, err)
	require.Len(t, entries, 1)

	other := settings.Table
	other.StreamID, other.DestinationTable, other.Database = "src-u", "u", ""
	other.Namespace = "src"
	require.NoError(t, engine.DropTables(ctx, []types.TableRef{settings.Table, other}))
	assert.NoDirExists(t, filepath.Join(indexDirectory, entries[0].Name()))
	drops := java.requests(proto.IcebergPayload_DROP_TABLE)
	require.Len(t, drops, 2)
	assert.Equal(t, "db.t", drops[0].GetDestTableName())
	assert.Equal(t, "src.u", drops[1].GetDestTableName(), "no database: the source namespace")
	assert.Equal(t, dropSessionID, drops[0].GetThreadId())

	require.NoError(t, engine.DropTables(ctx, nil))
	assert.Len(t, java.requests(proto.IcebergPayload_DROP_TABLE), 2)

	java.fail["DROP_TABLE"] = javaFailure(t, "ForbiddenException", "")
	assert.Error(t, engine.DropTables(ctx, []types.TableRef{settings.Table}))
}

func TestTableProps(t *testing.T) {
	schema, err := publishedSchema(newFakeJava().schema)
	require.NoError(t, err)

	properties, err := newTableProperties("db.t", nil, schema)
	require.NoError(t, err)
	assert.Zero(t, properties.dataTargetSize, "the FileWriter's default")
	assert.Equal(t, compress.Codecs.Zstd, properties.data.Codec)
	assert.Equal(t, properties.data.Codec, properties.deletes.Codec)
	assert.Equal(t, "equality", properties.equalityKeyValue["delete-type"])
	assert.Equal(t, "1", properties.equalityKeyValue["delete-field-ids"])
	assert.Contains(t, properties.positionKeyValue["iceberg.schema"], `"pos"`)

	properties, err = newTableProperties("db.t", &proto.TableWriteProperties{
		TargetFileSizeBytes:           protobuf.Int64(1 << 20),
		DeleteTargetFileSizeBytes:     protobuf.Int64(1 << 10),
		ParquetCompressionCodec:       protobuf.String("snappy"),
		DeleteParquetCompressionCodec: protobuf.String("gzip"),
		DeleteParquetCompressionLevel: protobuf.Int32(5),
		ParquetRowGroupSizeBytes:      protobuf.Int64(8 << 20),
		ParquetPageSizeBytes:          protobuf.Int64(64 << 10),
		ParquetPageRowLimit:           protobuf.Int32(1000),
		ParquetDictSizeBytes:          protobuf.Int64(1 << 20),
	}, schema)
	require.NoError(t, err)
	assert.Equal(t, int64(1<<20), properties.dataTargetSize)
	assert.Equal(t, int64(1<<10), properties.deleteTargetSize)
	assert.Equal(t, compress.Codecs.Snappy, properties.data.Codec)
	assert.Zero(t, properties.data.Level, "a codec without a level gets the codec's default")
	assert.Equal(t, compress.Codecs.Gzip, properties.deletes.Codec)
	assert.Equal(t, 5, properties.deletes.Level)
	assert.Equal(t, int64(8<<20), properties.data.RowGroupBytes)
	assert.Equal(t, int64(8<<20), properties.deletes.RowGroupBytes, "a delete file's row group defaults to the data file's")
	assert.Equal(t, int64(64<<10), properties.data.PageSize)
	assert.Len(t, properties.data.Base, len(properties.deletes.Base))

	for name, want := range map[string]compress.Compression{
		"ZSTD": compress.Codecs.Zstd, "snappy": compress.Codecs.Snappy, "gzip": compress.Codecs.Gzip,
		"brotli": compress.Codecs.Brotli, "lz4_raw": compress.Codecs.Lz4Raw, "uncompressed": compress.Codecs.Uncompressed,
		"none": compress.Codecs.Uncompressed, "lz4": compress.Codecs.Zstd, "lzo": compress.Codecs.Zstd,
	} {
		assert.Equal(t, want, codecOf("db.t", name), name)
	}
}

func TestPartitionRequest(t *testing.T) {
	got := partitionRequest([]types.PartitionField{
		{Column: "a", Args: []string{"identity"}},
		{Column: "b"},
		{Column: "c", Args: []string{"truncate", "4"}},
	})
	require.Len(t, got, 2)
	assert.Equal(t, "identity", got[0].GetTransform())
	assert.Equal(t, "c", got[1].GetField())
	assert.Equal(t, "truncate, 4", got[1].GetTransform())
}

func TestPartitionFilePath(t *testing.T) {
	assert.Equal(t, "s3://b/t/data/f.parquet", partitionFilePath("s3://b/t/data/f.parquet", ""))
	assert.Equal(t, "s3://b/t/data/day=2026-01-02/f.parquet", partitionFilePath("s3://b/t/data/f.parquet", "day=2026-01-02"))
}

func TestDestinationIdent(t *testing.T) {
	engine := &icebergDestination{config: &Config{}}
	tableRef := types.TableRef{StreamID: "k", Namespace: "src", DestinationTable: "t"}
	assert.Equal(t, "src.t", engine.identifier(tableRef))
	assert.Equal(t, "src", indexDatabase(tableRef))
	engine.config.IcebergDatabase = "lake"
	assert.Equal(t, "lake.t", engine.identifier(tableRef))
	assert.Equal(t, "src", indexDatabase(tableRef), "the index never uses the destination's database")
	tableRef.Database = "own"
	assert.Equal(t, "own.t", engine.identifier(tableRef))
	assert.Equal(t, "own", indexDatabase(tableRef))
}

func TestDestinationRegistered(t *testing.T) {
	assert.NotNil(t, destination.Registered[types.Iceberg])
	engine := &icebergDestination{}
	assert.Error(t, engine.Close(context.Background()))
}

// fakeJava stands in for the Java sidecar's three gRPC services: it answers from one table it
// keeps, records every call, and fails a call kind on demand. Safe for concurrent use.
type fakeJava struct {
	mu sync.Mutex

	// The table, as GET_OR_CREATE_TABLE describes it.
	schema             *proto.IcebergSchema
	description        *proto.TableDescription
	state              string // olake_2pc
	snapshot           int64  // the tip; 0 when the table has none
	hasEqualityDeletes bool

	calls    []string // "<kind> <session>", in order
	records  []*proto.IcebergPayload
	arrow    []*proto.ArrowPayload
	files    map[string][]byte // UPLOAD_FILE: path → bytes stored
	scans    []*proto.TableIndexScanRequest
	migrates []*proto.MigrateEqualityDeletesRequest
	paths    int

	fail           map[string]error // call kind → error to answer with
	evolve         func(*proto.IcebergPayload) (*proto.IcebergSchema, error)
	commitSnapshot func(*proto.ArrowPayload) *int64 // REGISTER_AND_COMMIT's answer; default: a new snapshot when files
	scanRows       []*proto.TableIndexScanBatch_Entry
	canceled       []string // calls that arrived with a canceled context
}

// Call kinds for fakeJava.fail beyond the payload type names.
const (
	failUpload  = "UPLOAD_FILE" // the payload type: UPLOAD_FILE answers with the error
	failScan    = "SCAN"
	failMigrate = "MIGRATE"
)

func newFakeJava() *fakeJava {
	return &fakeJava{
		schema: &proto.IcebergSchema{
			SchemaId: 0,
			Fields: []*proto.IcebergField{
				{Id: 1, Name: constants.OlakeID, Type: "string", Required: true},
				{Id: 2, Name: constants.OlakeTimestamp, Type: "timestamptz"},
				{Id: 3, Name: constants.OpType, Type: "string"},
				{Id: 4, Name: "n", Type: "int"},
				{Id: 5, Name: "s", Type: "string"},
			},
			IdentifierFieldIds: []int32{1},
		},
		description: &proto.TableDescription{FormatVersion: 2, HasIdentifierFields: true,
			WriteProperties: &proto.TableWriteProperties{}},
		fail: map[string]error{},
	}
}

func (f *fakeJava) record(ctx context.Context, kind, session string) error {
	f.calls = append(f.calls, kind+" "+session)
	if ctx.Err() != nil {
		f.canceled = append(f.canceled, kind+" "+session)
		return status.FromContextError(ctx.Err()).Err()
	}
	return f.fail[kind]
}

func (f *fakeJava) SendRecords(ctx context.Context, request *proto.IcebergPayload, _ ...grpc.CallOption,
) (*proto.RecordIngestResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.records = append(f.records, request)
	if err := f.record(ctx, request.GetType().String(), request.GetMetadata().GetThreadId()); err != nil {
		return nil, err
	}
	switch request.GetType() {
	case proto.IcebergPayload_GET_OR_CREATE_TABLE:
		response := &proto.RecordIngestResponse{Olake_2PcState: f.state, SnapshotId: f.snapshot,
			HasEqualityDeletes: f.hasEqualityDeletes}
		if request.GetMetadata().GetDescribeTable() {
			response.TableSchema, response.TableDescription = f.schema, f.description
		}
		return response, nil
	case proto.IcebergPayload_EVOLVE_SCHEMA:
		if f.evolve == nil {
			return nil, status.Error(codes.Unimplemented, "no schema change expected")
		}
		schema, err := f.evolve(request)
		if err != nil {
			return nil, err
		}
		f.schema = schema
		return &proto.RecordIngestResponse{TableSchema: schema}, nil
	}
	return &proto.RecordIngestResponse{}, nil
}

func (f *fakeJava) IcebergAPI(ctx context.Context, request *proto.ArrowPayload, _ ...grpc.CallOption,
) (*proto.ArrowIngestResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.arrow = append(f.arrow, request)
	if err := f.record(ctx, request.GetType().String(), request.GetMetadata().GetThreadId()); err != nil {
		return nil, err
	}
	switch request.GetType() {
	case proto.ArrowPayload_UPLOAD_FILE:
		upload := request.GetMetadata().GetFileUpload()
		if upload.GetFilePath() == "" {
			return nil, status.Error(codes.InvalidArgument, "the upload names no file")
		}
		if f.files == nil {
			f.files = map[string][]byte{}
		}
		f.files[upload.GetFilePath()] = bytes.Clone(upload.GetFileData())
		return &proto.ArrowIngestResponse{Result: upload.GetFilePath()}, nil
	case proto.ArrowPayload_FILEPATH:
		f.paths++
		return &proto.ArrowIngestResponse{Result: fmt.Sprintf("s3://warehouse/db/t/data/%05d.parquet", f.paths)}, nil
	case proto.ArrowPayload_REGISTER_AND_COMMIT:
		var snapshotID *int64
		if f.commitSnapshot != nil {
			snapshotID = f.commitSnapshot(request)
		} else if len(request.GetMetadata().GetFileMetadata()) > 0 || f.hasDeletionVectors(request.GetMetadata().GetThreadId()) {
			next := f.snapshot + 1
			snapshotID = &next
		}
		if snapshotID != nil && *snapshotID != 0 {
			f.snapshot = *snapshotID
		}
		if payload := request.GetMetadata().GetPayload(); payload != "" {
			f.state = payload
		}
		return &proto.ArrowIngestResponse{SnapshotId: snapshotID}, nil
	}
	return &proto.ArrowIngestResponse{}, nil
}

// hasDeletionVectors reports whether the session sent deletion vectors. Called under mu.
func (f *fakeJava) hasDeletionVectors(session string) bool {
	return slices.Contains(f.calls, proto.ArrowPayload_DELETION_VECTORS.String()+" "+session)
}

func (f *fakeJava) ScanTableForIndexing(ctx context.Context, request *proto.TableIndexScanRequest, _ ...grpc.CallOption,
) (grpc.ServerStreamingClient[proto.TableIndexScanBatch], error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.scans = append(f.scans, request)
	if err := f.record(ctx, failScan, request.GetThreadId()); err != nil {
		return nil, err
	}
	var batches []*proto.TableIndexScanBatch
	for chunk := range slices.Chunk(f.scanRows, 2) {
		batches = append(batches, &proto.TableIndexScanBatch{Entries: chunk, SnapshotId: f.snapshot})
	}
	return &fakeScan{batches: batches}, nil
}

func (f *fakeJava) MigrateEqualityDeletes(ctx context.Context, request *proto.MigrateEqualityDeletesRequest,
	_ ...grpc.CallOption) (*proto.MigrateEqualityDeletesResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.migrates = append(f.migrates, request)
	if err := f.record(ctx, failMigrate, request.GetThreadId()); err != nil {
		return nil, err
	}
	f.hasEqualityDeletes = false
	f.snapshot++
	return &proto.MigrateEqualityDeletesResponse{SnapshotId: f.snapshot, RewrittenDeleteFiles: 1}, nil
}

func (f *fakeJava) ReadRows(context.Context, *proto.ReadRowsRequest, ...grpc.CallOption,
) (grpc.ServerStreamingClient[proto.ReadRowsBatch], error) {
	return nil, status.Error(codes.Unimplemented, "the fake reads no rows")
}

// callsOf lists the recorded calls of one kind, by session.
func (f *fakeJava) callsOf(kind string) []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	var sessions []string
	for _, call := range f.calls {
		if callKind, session, _ := strings.Cut(call, " "); callKind == kind {
			sessions = append(sessions, session)
		}
	}
	return sessions
}

// commits lists the REGISTER_AND_COMMIT requests.
func (f *fakeJava) commits() []*proto.ArrowPayload_Metadata {
	f.mu.Lock()
	defer f.mu.Unlock()
	var metadata []*proto.ArrowPayload_Metadata
	for _, request := range f.arrow {
		if request.GetType() == proto.ArrowPayload_REGISTER_AND_COMMIT {
			metadata = append(metadata, request.GetMetadata())
		}
	}
	return metadata
}

// requests lists the SendRecords requests of one type.
func (f *fakeJava) requests(kind proto.IcebergPayload_PayloadType) []*proto.IcebergPayload_Metadata {
	f.mu.Lock()
	defer f.mu.Unlock()
	var metadata []*proto.IcebergPayload_Metadata
	for _, request := range f.records {
		if request.GetType() == kind {
			metadata = append(metadata, request.GetMetadata())
		}
	}
	return metadata
}

// stored is every file Java stored: path → bytes.
func (f *fakeJava) stored() map[string][]byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	files := make(map[string][]byte, len(f.files))
	for path, data := range f.files {
		files[path] = data
	}
	return files
}

// uploads is every UPLOAD_FILE request, in order.
func (f *fakeJava) uploads() []*proto.ArrowPayload {
	f.mu.Lock()
	defer f.mu.Unlock()
	var uploads []*proto.ArrowPayload
	for _, request := range f.arrow {
		if request.GetType() == proto.ArrowPayload_UPLOAD_FILE {
			uploads = append(uploads, request)
		}
	}
	return uploads
}

// fakeScan is a ScanTableForIndexing stream of canned batches.
type fakeScan struct {
	grpc.ClientStream
	batches []*proto.TableIndexScanBatch
}

func (s *fakeScan) Recv() (*proto.TableIndexScanBatch, error) {
	if len(s.batches) == 0 {
		return nil, io.EOF
	}
	batch := s.batches[0]
	s.batches = s.batches[1:]
	return batch, nil
}

// javaFailure is a failed Java call as the sidecar reports one: INTERNAL with the exception's
// class in an ErrorInfo of the writer's domain.
func javaFailure(t testing.TB, exception, code string) error {
	t.Helper()
	info := &errdetails.ErrorInfo{Domain: javaErrorDomain, Reason: "org.apache.iceberg.exceptions." + exception}
	if code != "" {
		info.Metadata = map[string]string{javaMetadataCode: code}
	}
	grpcStatus, err := status.New(codes.Internal, exception+": refused").WithDetails(info)
	require.NoError(t, err)
	return grpcStatus.Err()
}

// fakeDestination is an icebergDestination whose Java is java, with the row index under a temporary
// directory.
func fakeDestination(t *testing.T, java *fakeJava) *icebergDestination {
	t.Helper()
	t.Setenv(constants.IndexDBDir, t.TempDir())
	return &icebergDestination{config: &Config{}, java: &serverInstance{clients: java}}
}

// fakeSettings is a table's settings over fakeJava's default schema.
func fakeSettings(mode types.UpdateType) types.TableSettings {
	return testSettings("db", "t", mode, newIntField("n"), newStringField("s"))
}

// openFake opens the table, closing it at the end of the test.
func openFake(t *testing.T, engine *icebergDestination, settings types.TableSettings) *icebergTable {
	t.Helper()
	table, err := engine.OpenTable(context.Background(), settings)
	require.NoError(t, err)
	t.Cleanup(func() { _ = table.(*icebergTable).close() })
	return table.(*icebergTable)
}

// newFakeWriter starts a unit on the table.
func newFakeWriter(t *testing.T, table *icebergTable, options destination.WriterOptions) (*icebergWriter, *types.MetadataState) {
	t.Helper()
	writer, state, err := table.NewWriter(context.Background(), options)
	require.NoError(t, err)
	return writer.(*icebergWriter), state
}

// fakeRows is rows "id:op:n" written to the table's schema.
func fakeRows(t *testing.T, table *icebergTable, rows ...string) arrow.RecordBatch {
	t.Helper()
	testRows := make([]testRow, 0, len(rows))
	for _, rowSpec := range rows {
		parts := strings.Split(rowSpec, ":")
		require.Len(t, parts, 3, rowSpec)
		var number int
		_, err := fmt.Sscan(parts[2], &number)
		require.NoError(t, err)
		testRows = append(testRows, testRow{constants.OlakeID: parts[0], constants.OpType: parts[1], "n": number, "s": "p" + parts[2]})
	}
	return recordOf(t, table.Schema(), testRows...)
}

// readParquet reads a stored file back: its rows and key-value metadata.
func readParquet(t *testing.T, data []byte) (arrow.Table, map[string]string) {
	t.Helper()
	reader, err := file.NewParquetReader(bytes.NewReader(data))
	require.NoError(t, err)
	defer reader.Close()
	keyValues := map[string]string{}
	for _, entry := range reader.MetaData().KeyValueMetadata() {
		if entry.Value != nil {
			keyValues[entry.Key] = *entry.Value
		}
	}
	fileReader, err := pqarrow.NewFileReader(reader, pqarrow.ArrowReadProperties{}, memory.DefaultAllocator)
	require.NoError(t, err)
	table, err := fileReader.ReadTable(context.Background())
	require.NoError(t, err)
	t.Cleanup(table.Release)
	return table, keyValues
}

// columnStrings is one column of a read-back table as text, row by row.
func columnStrings(t *testing.T, table arrow.Table, name string) []string {
	t.Helper()
	indices := table.Schema().FieldIndices(name)
	require.Len(t, indices, 1, name)
	var values []string
	for _, chunk := range table.Column(indices[0]).Data().Chunks() {
		for row := range chunk.Len() {
			values = append(values, chunk.ValueStr(row))
		}
	}
	return values
}

// stateJSON is olake_2pc as Java stores it.
func stateJSON(t *testing.T, state types.MetadataState) string {
	t.Helper()
	encoded, err := json.Marshal(state)
	require.NoError(t, err)
	return string(encoded)
}

var _ javaClients = (*fakeJava)(nil)

// protoClone deep-copies a message the fake keeps, so a test can change its copy.
func protoClone[M protobuf.Message](message M) M { return protobuf.Clone(message).(M) }

// Builders shared by the unit and live tests.

// testRow is one row to write: column → value. _op_type defaults to "r", _olake_timestamp to now.
type testRow map[string]any

// recordOf builds a record with the table's schema from rows; a column a row lacks is null.
func recordOf(t *testing.T, schema *arrow.Schema, rows ...testRow) arrow.RecordBatch {
	t.Helper()
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	now := time.Now().UTC()
	for _, row := range rows {
		for fieldIndex, field := range schema.Fields() {
			value, ok := row[field.Name]
			if !ok {
				switch field.Name {
				case constants.OpType:
					value, ok = "r", true
				case constants.OlakeTimestamp:
					value, ok = now, true
				}
			}
			fieldBuilder := builder.Field(fieldIndex)
			if !ok || value == nil {
				fieldBuilder.AppendNull()
				continue
			}
			switch typedBuilder := fieldBuilder.(type) {
			case *array.StringBuilder:
				typedBuilder.Append(value.(string))
			case *array.Int32Builder:
				typedBuilder.Append(int32(value.(int))) // #nosec G115 -- test values fit in int32
			case *array.Int64Builder:
				typedBuilder.Append(int64(value.(int)))
			case *array.Float64Builder:
				typedBuilder.Append(value.(float64))
			case *array.BooleanBuilder:
				typedBuilder.Append(value.(bool))
			case *array.TimestampBuilder:
				timestamp, err := arrow.TimestampFromTime(value.(time.Time), field.Type.(*arrow.TimestampType).Unit)
				require.NoError(t, err)
				typedBuilder.Append(timestamp)
			default:
				t.Fatalf("recordOf: no builder for column %s (%s)", field.Name, field.Type)
			}
		}
	}
	return builder.NewRecordBatch()
}

// testSettings is a normalized stream's settings: _olake_id, _op_type, _olake_timestamp,
// _cdc_timestamp and the given columns.
func testSettings(namespace, name string, mode types.UpdateType, columns ...arrow.Field) types.TableSettings {
	fields := []arrow.Field{
		{Name: constants.CdcTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: constants.OlakeTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OpType, Type: arrow.BinaryTypes.String, Nullable: true},
	}
	fields = append(fields, columns...)
	return types.TableSettings{
		Table:         types.TableRef{StreamID: namespace + "-" + name, Database: namespace, Namespace: namespace, DestinationTable: name},
		Columns:       columnsOf(fields),
		ResolveColumn: utils.Reformat,
		UpdateType:    mode,
	}
}

// columnsOf is the stream columns a table starts with these fields: every one selected, OLake
// columns marked.
func columnsOf(fields []arrow.Field) []types.TableColumn {
	columns := make([]types.TableColumn, 0, len(fields))
	for _, field := range fields {
		columns = append(columns, types.TableColumn{Name: field.Name, Source: field.Name,
			Type: destination.OlakeType(field.Type), Olake: strings.HasPrefix(field.Name, "_"), Selected: true})
	}
	return columns
}

// cdcState is a CDC unit's final state with the insert window as given.
func cdcState(dedup bool, position string) *types.MetadataState {
	return &types.MetadataState{State: fmt.Sprintf(`{"lsn":%q}`, position), DedupInserts: &dedup}
}

func newIntField(name string) arrow.Field {
	return arrow.Field{Name: name, Type: arrow.PrimitiveTypes.Int32, Nullable: true}
}

func newStringField(name string) arrow.Field {
	return arrow.Field{Name: name, Type: arrow.BinaryTypes.String, Nullable: true}
}

// sharedJVM connects a test to the writer JVM every unit test shares. Get the JVM ready first with testhandler's
// Destination(destinationtest.IcebergJVM), which also gives the test a namespace.
func sharedJVM(t *testing.T) *serverInstance {
	connection := destinationtest.IcebergJVMConnection(t)
	return &serverInstance{
		connection: connection,
		clients: grpcClients{
			RecordIngestServiceClient: proto.NewRecordIngestServiceClient(connection),
			ArrowIngestServiceClient:  proto.NewArrowIngestServiceClient(connection),
			TableIndexServiceClient:   proto.NewTableIndexServiceClient(connection),
		},
	}
}

// TestIcebergOpenTable opens a new table through the shared writer JVM and reads back the schema
// the catalog created, in raw mode and with normalization on.
func TestIcebergOpenTable(t *testing.T) {
	testCases := []struct {
		name    string
		columns []arrow.Field
		// want is the table's schema besides the olake columns, as the writer reports it back.
		want map[string]arrow.DataType
	}{
		{
			name:    "creates a table that keeps each record in one data column",
			columns: []arrow.Field{newStringField(constants.StringifiedData)},
			want:    map[string]arrow.DataType{constants.StringifiedData: arrow.BinaryTypes.String},
		},
		{
			name:    "creates a column for each field when normalization is on",
			columns: []arrow.Field{{Name: "id", Type: arrow.PrimitiveTypes.Int64}, newStringField("name")},
			want:    map[string]arrow.DataType{"id": arrow.PrimitiveTypes.Int64, "name": arrow.BinaryTypes.String},
		},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			// The cases share one writer JVM, each in a namespace of its own.
			t.Parallel()
			dest := testhandler.New(t).Destination(destinationtest.IcebergJVM)
			engine := &icebergDestination{config: &Config{}, java: sharedJVM(t)}
			table, err := engine.OpenTable(t.Context(), testSettings(dest.Database, "users", types.UpdateTypeEquality, testCase.columns...))
			require.NoError(t, err)
			defer table.(*icebergTable).close()

			want := map[string]arrow.DataType{
				constants.OlakeID:        arrow.BinaryTypes.String,
				constants.OpType:         arrow.BinaryTypes.String,
				constants.OlakeTimestamp: arrow.FixedWidthTypes.Timestamp_us,
				constants.CdcTimestamp:   arrow.FixedWidthTypes.Timestamp_us,
			}
			maps.Copy(want, testCase.want)
			got := map[string]arrow.DataType{}
			for _, field := range table.Schema().Fields() {
				got[field.Name] = field.Type
			}
			require.Len(t, got, len(want))
			for name, dataType := range want {
				require.Contains(t, got, name)
				require.Equal(t, dataType.ID(), got[name].ID(), "column %s is %s, want %s", name, got[name], dataType)
			}
		})
	}
}
