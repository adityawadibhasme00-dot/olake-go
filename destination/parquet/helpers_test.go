package parquet

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/decimal128"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/apache/arrow-go/v18/parquet"
	"github.com/apache/arrow-go/v18/parquet/compress"
	"github.com/apache/arrow-go/v18/parquet/file"
	"github.com/apache/arrow-go/v18/parquet/pqarrow"
	"github.com/apache/arrow-go/v18/parquet/schema"
	"github.com/aws/aws-sdk-go/aws"
	"github.com/aws/aws-sdk-go/aws/awserr"
	"github.com/aws/aws-sdk-go/aws/client/metadata"
	"github.com/aws/aws-sdk-go/aws/request"
	"github.com/aws/aws-sdk-go/service/s3"
	"github.com/aws/aws-sdk-go/service/s3/s3iface"
	"github.com/aws/aws-sdk-go/service/s3/s3manager"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	s3store "github.com/datazip-inc/olake/destination/parquet/s3"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/typeutils"
)

// ---- in-memory object stores -------------------------------------------------------------------

// memoryS3 is an in-memory S3 bucket behind the AWS SDK interface, so the real s3.Store runs on it.
// Failures are injected per operation and key: the next matching call fails once.
type memoryS3 struct {
	s3iface.S3API
	mu       sync.Mutex
	objects  map[string][]byte
	failures []injectedFailure
	calls    map[string]int // operation → calls, for tests that count store work
	// observe, when set, sees every failable operation before it runs. Set it before the store is
	// used concurrently.
	observe func(operation, key string)
	written map[string][]byte // every key ever put, with its last content: deleted objects too
}

type injectedFailure struct {
	operation string
	match     func(key string) bool
	err       error
}

const (
	memoryS3Put    = "put"
	memoryS3Copy   = "copy"
	memoryS3Delete = "delete"
	memoryS3Get    = "get"
	memoryS3List   = "list"
)

func newMemoryS3() *memoryS3 {
	return &memoryS3{objects: make(map[string][]byte), calls: make(map[string]int), written: make(map[string][]byte)}
}

// failNext makes the next operation on key fail once.
func (m *memoryS3) failNext(operation, key string) {
	m.failNextMatch(operation, func(candidate string) bool { return candidate == key })
}

// failNextMatch makes the next operation on a key that match accepts fail once.
func (m *memoryS3) failNextMatch(operation string, match func(key string) bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.failures = append(m.failures, injectedFailure{
		operation: operation,
		match:     match,
		err:       awserr.New("TestFailure", "injected s3 failure", nil),
	})
}

func (m *memoryS3) failure(operation, key string) error {
	if m.observe != nil {
		m.observe(operation, key)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls[operation]++
	for failureIndex, injected := range m.failures {
		if injected.operation == operation && injected.match(key) {
			m.failures = slices.Delete(m.failures, failureIndex, failureIndex+1)
			return injected.err
		}
	}
	return nil
}

func (m *memoryS3) callCount(operation string) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls[operation]
}

func (m *memoryS3) put(key string, data []byte) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.objects[key] = append([]byte(nil), data...)
	m.written[key] = append([]byte(nil), data...)
}

// lastWritten is the last content put at key, whether or not it was deleted since.
func (m *memoryS3) lastWritten(key string) []byte {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]byte(nil), m.written[key]...)
}

func (m *memoryS3) get(key string) []byte {
	m.mu.Lock()
	defer m.mu.Unlock()
	data, exists := m.objects[key]
	if !exists {
		return nil
	}
	return append([]byte(nil), data...)
}

func (m *memoryS3) remove(key string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.objects, key)
}

func (m *memoryS3) keys(prefix string) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	var keys []string
	for key := range m.objects {
		if strings.HasPrefix(key, prefix) {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)
	return keys
}

func (m *memoryS3) listOutput(prefix string) *s3.ListObjectsOutput {
	keys := m.keys(prefix)
	objects := make([]*s3.Object, 0, len(keys))
	for _, key := range keys {
		objects = append(objects, &s3.Object{Key: aws.String(key)})
	}
	return &s3.ListObjectsOutput{Contents: objects, IsTruncated: aws.Bool(false)}
}

func (m *memoryS3) ListObjectsWithContext(_ aws.Context, input *s3.ListObjectsInput, _ ...request.Option) (*s3.ListObjectsOutput, error) {
	return m.listOutput(aws.StringValue(input.Prefix)), nil
}

func (m *memoryS3) ListObjectsRequest(input *s3.ListObjectsInput) (*request.Request, *s3.ListObjectsOutput) {
	output := m.listOutput(aws.StringValue(input.Prefix))
	operation := &request.Operation{Name: "ListObjects", HTTPMethod: "GET", HTTPPath: "/"}
	listRequest := request.New(aws.Config{}, metadata.ClientInfo{}, request.Handlers{}, nil, operation, input, output)
	listRequest.Handlers.Send.Clear()
	listRequest.Handlers.Unmarshal.Clear()
	listRequest.Handlers.UnmarshalMeta.Clear()
	listRequest.Handlers.Validate.Clear()
	listRequest.Handlers.Send.PushBack(func(sentRequest *request.Request) {
		listed := m.listOutput(aws.StringValue(input.Prefix))
		*output = *listed
		sentRequest.HTTPResponse = &http.Response{StatusCode: 200, Body: http.NoBody}
	})
	return listRequest, output
}

func (m *memoryS3) ListObjectsPagesWithContext(_ aws.Context, input *s3.ListObjectsInput, visitPage func(*s3.ListObjectsOutput, bool) bool, _ ...request.Option) error {
	prefix := aws.StringValue(input.Prefix)
	if err := m.failure(memoryS3List, prefix); err != nil {
		return err
	}
	visitPage(m.listOutput(prefix), true)
	return nil
}

func (m *memoryS3) DeleteObjectsWithContext(_ aws.Context, input *s3.DeleteObjectsInput, _ ...request.Option) (*s3.DeleteObjectsOutput, error) {
	if input.Delete == nil {
		return &s3.DeleteObjectsOutput{}, nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, object := range input.Delete.Objects {
		delete(m.objects, aws.StringValue(object.Key))
	}
	return &s3.DeleteObjectsOutput{}, nil
}

func (m *memoryS3) PutObjectWithContext(_ aws.Context, input *s3.PutObjectInput, _ ...request.Option) (*s3.PutObjectOutput, error) {
	key := aws.StringValue(input.Key)
	if err := m.failure(memoryS3Put, key); err != nil {
		return nil, err
	}
	data, err := io.ReadAll(input.Body)
	if err != nil {
		return nil, err
	}
	m.put(key, data)
	return &s3.PutObjectOutput{}, nil
}

func (m *memoryS3) GetObjectWithContext(_ aws.Context, input *s3.GetObjectInput, _ ...request.Option) (*s3.GetObjectOutput, error) {
	key := aws.StringValue(input.Key)
	if err := m.failure(memoryS3Get, key); err != nil {
		return nil, err
	}
	data := m.get(key)
	if data == nil {
		return nil, awserr.New(s3.ErrCodeNoSuchKey, "object not found", nil)
	}
	return &s3.GetObjectOutput{Body: io.NopCloser(strings.NewReader(string(data)))}, nil
}

func (m *memoryS3) CopyObjectWithContext(_ aws.Context, input *s3.CopyObjectInput, _ ...request.Option) (*s3.CopyObjectOutput, error) {
	source := strings.TrimPrefix(aws.StringValue(input.CopySource), aws.StringValue(input.Bucket)+"/")
	source, err := url.PathUnescape(source)
	if err != nil {
		return nil, err
	}
	if err := m.failure(memoryS3Copy, source); err != nil {
		return nil, err
	}
	data := m.get(source)
	if data == nil {
		return nil, awserr.New(s3.ErrCodeNoSuchKey, "copy source not found", nil)
	}
	m.put(aws.StringValue(input.Key), data)
	return &s3.CopyObjectOutput{}, nil
}

func (m *memoryS3) DeleteObjectWithContext(_ aws.Context, input *s3.DeleteObjectInput, _ ...request.Option) (*s3.DeleteObjectOutput, error) {
	key := aws.StringValue(input.Key)
	if err := m.failure(memoryS3Delete, key); err != nil {
		return nil, err
	}
	m.remove(key)
	return &s3.DeleteObjectOutput{}, nil
}

type memoryUploader struct {
	store *memoryS3
}

func (u *memoryUploader) Upload(input *s3manager.UploadInput, _ ...func(*s3manager.Uploader)) (*s3manager.UploadOutput, error) {
	return u.UploadWithContext(context.Background(), input)
}

func (u *memoryUploader) UploadWithContext(_ aws.Context, input *s3manager.UploadInput, _ ...func(*s3manager.Uploader)) (*s3manager.UploadOutput, error) {
	key := aws.StringValue(input.Key)
	if err := u.store.failure(memoryS3Put, key); err != nil {
		return nil, err
	}
	data, err := io.ReadAll(input.Body)
	if err != nil {
		return nil, err
	}
	u.store.put(key, data)
	return &s3manager.UploadOutput{}, nil
}

// memoryStore is an objectStore of another kind (the tests use it for Azure): its missing objects
// are errObjectNotFound.
type memoryStore struct {
	kind   string
	prefix string
	inner  *memoryS3
}

func (m *memoryStore) ObjectKey(relativePath string) string {
	if m.prefix == "" {
		return relativePath
	}
	return path.Join(m.prefix, relativePath)
}

func (m *memoryStore) Put(_ context.Context, key string, data []byte) error {
	if err := m.inner.failure(memoryS3Put, key); err != nil {
		return err
	}
	m.inner.put(key, data)
	return nil
}

func (m *memoryStore) UploadFile(_ context.Context, key string, file *os.File) error {
	if err := m.inner.failure(memoryS3Put, key); err != nil {
		return err
	}
	data, err := io.ReadAll(file)
	if err != nil {
		return err
	}
	m.inner.put(key, data)
	return nil
}

func (m *memoryStore) Get(_ context.Context, key string) ([]byte, error) {
	if err := m.inner.failure(memoryS3Get, key); err != nil {
		return nil, err
	}
	data := m.inner.get(key)
	if data == nil {
		return nil, errObjectNotFound
	}
	return data, nil
}

func (m *memoryStore) List(_ context.Context, prefix string) ([]string, error) {
	if err := m.inner.failure(memoryS3List, prefix); err != nil {
		return nil, err
	}
	return m.inner.keys(prefix), nil
}

func (m *memoryStore) Copy(_ context.Context, sourceKey, destinationKey string) error {
	if err := m.inner.failure(memoryS3Copy, sourceKey); err != nil {
		return err
	}
	data := m.inner.get(sourceKey)
	if data == nil {
		return errObjectNotFound
	}
	m.inner.put(destinationKey, data)
	return nil
}

func (m *memoryStore) Delete(_ context.Context, key string) error {
	if err := m.inner.failure(memoryS3Delete, key); err != nil {
		return err
	}
	m.inner.remove(key)
	return nil
}

func (m *memoryStore) DeletePrefix(ctx context.Context, prefix string) error {
	for _, key := range m.inner.keys(prefix) {
		if err := m.Delete(ctx, key); err != nil {
			return err
		}
	}
	return nil
}

// ---- destinations, tables and writers ----------------------------------------------------------

// testBasePath is the table path of testSettings.
var testBasePath = filepath.Join("namespace", "table")

// testSchema is a stream's discovered schema as the pipeline builds it: id, name and the OLake
// columns discover adds, _olake_id not nullable.
func testSchema() *arrow.Schema {
	return arrow.NewSchema([]arrow.Field{
		{Name: constants.CdcTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OlakeID, Type: arrow.BinaryTypes.String},
		{Name: constants.OlakeTimestamp, Type: arrow.FixedWidthTypes.Timestamp_us, Nullable: true},
		{Name: constants.OpType, Type: arrow.BinaryTypes.String, Nullable: true},
		{Name: "id", Type: arrow.PrimitiveTypes.Int64, Nullable: true},
		{Name: "name", Type: arrow.BinaryTypes.String, Nullable: true},
	}, nil)
}

// testSettings is the settings of the table at namespace/table with testSchema.
func testSettings() types.TableSettings {
	return types.TableSettings{
		Table:   types.TableRef{StreamID: "namespace.table", Namespace: "namespace", DestinationTable: "table"},
		Columns: columnsOf(testSchema().Fields()),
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

// newS3Destination is an S3 destination on memoryBucket, with prefix, its temp folders under a test folder.
func newS3Destination(t *testing.T, memoryBucket *memoryS3, prefix string) *parquetDestination {
	t.Helper()
	config := &Config{Bucket: "bucket", Region: "us-east-1", Prefix: prefix}
	return &parquetDestination{
		config:       config,
		store:        s3store.NewWithClient(memoryBucket, &memoryUploader{store: memoryBucket}, "bucket", prefix),
		tempRoot:     filepath.Join(t.TempDir(), "cache"),
		maxFileBytes: config.maxFileBytes(),
	}
}

// newAzureDestination is an Azure-like destination on memoryBucket: a store whose not-found error is
// errObjectNotFound.
func newAzureDestination(t *testing.T, memoryBucket *memoryS3, prefix string) *parquetDestination {
	t.Helper()
	config := &Config{AzureStorageAccountName: "account", AzureStorageAccountKey: "key", AzureContainerName: "container", AzurePath: prefix}
	return &parquetDestination{
		config:       config,
		store:        &memoryStore{kind: "azure", prefix: strings.Trim(prefix, "/"), inner: memoryBucket},
		tempRoot:     filepath.Join(t.TempDir(), "cache"),
		maxFileBytes: config.maxFileBytes(),
	}
}

// newLocalDestination writes in place under dir.
func newLocalDestination(dir string) *parquetDestination {
	config := &Config{Path: dir}
	return &parquetDestination{config: config, maxFileBytes: config.maxFileBytes()}
}

func openTable(t *testing.T, engine *parquetDestination, settings types.TableSettings) *parquetTable {
	t.Helper()
	table, err := engine.OpenTable(context.Background(), settings)
	require.NoError(t, err)
	return table.(*parquetTable)
}

func newWriter(t *testing.T, table *parquetTable, id string, backfill bool) (*parquetWriter, *types.MetadataState) {
	t.Helper()
	writer, state, err := table.NewWriter(context.Background(), destination.WriterOptions{ThreadID: id, Backfill: backfill})
	require.NoError(t, err)
	return writer.(*parquetWriter), state
}

// ---- Arrow records -----------------------------------------------------------------------------

// row is one record row: column → value, a missing column or nil is null. Values are Go values:
// time.Time for timestamps and dates, a decimal's text (string) or typeutils.Decimal for decimals.
type row map[string]any

// newRecord builds a record of schema from rows.
func newRecord(t testing.TB, schema *arrow.Schema, rows ...row) arrow.RecordBatch {
	t.Helper()
	record, err := buildRecord(schema, rows)
	require.NoError(t, err)
	return record
}

// buildRecord builds a record of schema from rows; it needs no testing.T, so goroutines use it.
func buildRecord(schema *arrow.Schema, rows []row) (arrow.RecordBatch, error) {
	builder := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer builder.Release()
	for _, sourceRow := range rows {
		for fieldIndex, field := range schema.Fields() {
			if err := appendValue(builder.Field(fieldIndex), field, sourceRow[field.Name]); err != nil {
				return nil, err
			}
		}
	}
	return builder.NewRecordBatch(), nil
}

func appendValue(builder array.Builder, field arrow.Field, value any) error {
	if value == nil {
		builder.AppendNull()
		return nil
	}
	switch typedBuilder := builder.(type) {
	case *array.BooleanBuilder:
		typedBuilder.Append(value.(bool))
	case *array.Int32Builder:
		typedBuilder.Append(value.(int32))
	case *array.Int64Builder:
		typedBuilder.Append(value.(int64))
	case *array.Float32Builder:
		typedBuilder.Append(value.(float32))
	case *array.Float64Builder:
		typedBuilder.Append(value.(float64))
	case *array.StringBuilder:
		typedBuilder.Append(value.(string))
	case *array.BinaryBuilder:
		typedBuilder.Append(value.([]byte))
	case *array.FixedSizeBinaryBuilder:
		typedBuilder.Append(value.([]byte))
	case *array.TimestampBuilder:
		typedBuilder.Append(arrow.Timestamp(value.(time.Time).UnixMicro()))
	case *array.Date32Builder:
		typedBuilder.Append(arrow.Date32FromTime(value.(time.Time)))
	case *array.Decimal128Builder:
		decimalType := field.Type.(*arrow.Decimal128Type)
		decimalValue, err := decimal128.FromString(fmt.Sprint(value), decimalType.Precision, decimalType.Scale)
		if err != nil {
			return fmt.Errorf("column %s: %w", field.Name, err)
		}
		typedBuilder.Append(decimalValue)
	default:
		return fmt.Errorf("no builder for column %s of type %s", field.Name, field.Type)
	}
	return nil
}

// testTime is the _olake_timestamp of the test rows.
var testTime = time.Date(2024, 1, 2, 3, 4, 5, 123456000, time.UTC)

// testRows are count rows of testSchema, ids from start.
func testRows(start, count int) []row {
	rows := make([]row, 0, count)
	for index := start; index < start+count; index++ {
		rows = append(rows, row{
			constants.OlakeID:        fmt.Sprintf("oid-%d", index),
			constants.OlakeTimestamp: testTime,
			constants.OpType:         "c",
			"id":                     int64(index),
			"name":                   fmt.Sprintf("name-%d-padding-payload-to-grow-rows", index),
		})
	}
	return rows
}

// write writes rows with the table's schema through writer.
func write(t *testing.T, writer *parquetWriter, rows ...row) {
	t.Helper()
	require.NoError(t, writer.Write(context.Background(), newRecord(t, writer.table.Schema(), rows...)))
}

// ---- reading Parquet files back ----------------------------------------------------------------

// parquetColumn is one leaf column as the file declares it.
type parquetColumn struct {
	Physical   string
	Logical    string
	Repetition string
	Length     int
}

// readFile is a Parquet file read back with pqarrow.
type readFile struct {
	Path    string
	Root    string
	Columns map[string]parquetColumn
	Order   []string // column names in file order
	Codecs  []compress.Compression
	Rows    []row
	RowsNum int64
	Groups  int
}

func readParquet(t testing.TB, filePath string) readFile {
	t.Helper()
	reader, err := file.OpenParquetFile(filePath, false)
	require.NoError(t, err)
	defer reader.Close()

	meta := reader.MetaData()
	fileSchema := meta.Schema
	result := readFile{Path: filePath, Root: fileSchema.Root().Name(), Columns: map[string]parquetColumn{}, RowsNum: meta.NumRows, Groups: reader.NumRowGroups()}
	for columnIndex := range fileSchema.NumColumns() {
		column := fileSchema.Column(columnIndex)
		declared := parquetColumn{
			Physical:   column.PhysicalType().String(),
			Logical:    logicalText(column.LogicalType()),
			Repetition: column.SchemaNode().RepetitionType().String(),
		}
		if column.PhysicalType() == parquet.Types.FixedLenByteArray {
			declared.Length = column.TypeLength() // other columns' type_length means nothing (parquet-go sets 64 on INT64)
		}
		result.Columns[column.Name()] = declared
		result.Order = append(result.Order, column.Name())
	}
	for rowGroup := range reader.NumRowGroups() {
		for columnIndex := range fileSchema.NumColumns() {
			chunk, err := reader.MetaData().RowGroup(rowGroup).ColumnChunk(columnIndex)
			require.NoError(t, err)
			result.Codecs = append(result.Codecs, chunk.Compression())
		}
	}

	arrowReader, err := pqarrow.NewFileReader(reader, pqarrow.ArrowReadProperties{}, memory.DefaultAllocator)
	require.NoError(t, err)
	table, err := arrowReader.ReadTable(context.Background())
	require.NoError(t, err)
	defer table.Release()
	result.Rows = make([]row, table.NumRows())
	for rowIndex := range result.Rows {
		result.Rows[rowIndex] = row{}
	}
	for columnIndex := range int(table.NumCols()) {
		column := table.Column(columnIndex)
		text := result.Columns[column.Name()].Logical == "JSON" // pqarrow reads JSON as binary
		rowIndex := 0
		for _, chunk := range column.Data().Chunks() {
			for chunkRow := range chunk.Len() {
				value := cellValue(chunk, chunkRow)
				if rawBytes, ok := value.([]byte); ok && text {
					value = string(rawBytes)
				}
				result.Rows[rowIndex][column.Name()] = value
				rowIndex++
			}
		}
	}
	return result
}

// logicalText names a logical type without the flags writers set differently: a timestamp is
// its UTC flag and unit only (parquet-go also sets the converted type).
func logicalText(logicalType schema.LogicalType) string {
	type timestamp interface {
		IsAdjustedToUTC() bool
		TimeUnit() schema.TimeUnitType
	}
	if timestampType, ok := logicalType.(timestamp); ok && strings.HasPrefix(logicalType.String(), "Timestamp(") {
		unit := map[schema.TimeUnitType]string{schema.TimeUnitMillis: "millis", schema.TimeUnitMicros: "micros", schema.TimeUnitNanos: "nanos"}[timestampType.TimeUnit()]
		return fmt.Sprintf("Timestamp(utc=%t, unit=%s)", timestampType.IsAdjustedToUTC(), unit)
	}
	return logicalType.String()
}

// cellValue is a read value as a comparable Go value: nil for null, a decimal as its text, a
// timestamp as a UTC time.
func cellValue(column arrow.Array, row int) any {
	if column.IsNull(row) {
		return nil
	}
	switch typedColumn := column.(type) {
	case array.ExtensionArray:
		return cellValue(typedColumn.Storage(), row)
	case *array.Boolean:
		return typedColumn.Value(row)
	case *array.Int32:
		return typedColumn.Value(row)
	case *array.Int64:
		return typedColumn.Value(row)
	case *array.Float32:
		return typedColumn.Value(row)
	case *array.Float64:
		return typedColumn.Value(row)
	case *array.String:
		return typedColumn.Value(row)
	case *array.LargeString:
		return typedColumn.Value(row)
	case *array.Binary:
		return slices.Clone(typedColumn.Value(row))
	case *array.FixedSizeBinary:
		return slices.Clone(typedColumn.Value(row))
	case *array.Timestamp:
		return typedColumn.Value(row).ToTime(typedColumn.DataType().(*arrow.TimestampType).Unit).UTC()
	case *array.Date32:
		return typedColumn.Value(row).ToTime()
	case *array.Decimal128:
		return typeutils.DecimalText(typedColumn.Value(row), typedColumn.DataType().(*arrow.Decimal128Type).Scale)
	}
	return column.ValueStr(row)
}

// parquetFiles lists the .parquet files under dir, sorted.
func parquetFiles(t testing.TB, dir string) []string {
	t.Helper()
	var files []string
	err := filepath.WalkDir(dir, func(filePath string, entry os.DirEntry, err error) error {
		if err != nil {
			if os.IsNotExist(err) {
				return filepath.SkipDir
			}
			return err
		}
		if !entry.IsDir() && filepath.Ext(filePath) == "."+constants.ParquetFileExt {
			files = append(files, filePath)
		}
		return nil
	})
	require.NoError(t, err)
	sort.Strings(files)
	return files
}

// readAll reads every file under dir; rows sorted by _olake_id.
func readAll(t testing.TB, dir string) ([]readFile, []row) {
	t.Helper()
	var files []readFile
	var rows []row
	for _, filePath := range parquetFiles(t, dir) {
		file := readParquet(t, filePath)
		files = append(files, file)
		rows = append(rows, file.Rows...)
	}
	sortRows(rows)
	return files, rows
}

func sortRows(rows []row) {
	sort.SliceStable(rows, func(left, right int) bool {
		return fmt.Sprint(rows[left][constants.OlakeID]) < fmt.Sprint(rows[right][constants.OlakeID])
	})
}

// ---- object store views ------------------------------------------------------------------------

// finalParquetObjects counts the table's committed .parquet objects (staging left out).
func finalParquetObjects(table *parquetTable, memoryBucket *memoryS3) int {
	prefix := table.store().ObjectKey(table.basePath) + "/"
	var count int
	for _, key := range memoryBucket.keys(prefix) {
		if strings.Contains(key, "/"+parquet2PCDir+"/") {
			continue
		}
		if path.Ext(key) == "."+constants.ParquetFileExt {
			count++
		}
	}
	return count
}

// readObjectFile reads a stored Parquet object through a local copy.
func readObjectFile(t testing.TB, data []byte) readFile {
	t.Helper()
	filePath := filepath.Join(t.TempDir(), "object.parquet")
	require.NoError(t, os.WriteFile(filePath, data, 0o600))
	return readParquet(t, filePath)
}

// finalRows reads every committed .parquet object of the table; rows sorted by _olake_id.
func finalRows(t testing.TB, table *parquetTable, memoryBucket *memoryS3) []row {
	t.Helper()
	prefix := table.store().ObjectKey(table.basePath) + "/"
	var rows []row
	for _, key := range memoryBucket.keys(prefix) {
		if strings.Contains(key, "/"+parquet2PCDir+"/") || path.Ext(key) != "."+constants.ParquetFileExt {
			continue
		}
		rows = append(rows, readObjectFile(t, memoryBucket.get(key)).Rows...)
	}
	sortRows(rows)
	return rows
}

func writeMetadataObject(t testing.TB, table *parquetTable, memoryBucket *memoryS3, state *types.MetadataState) {
	t.Helper()
	data, err := json.Marshal(state)
	require.NoError(t, err)
	memoryBucket.put(table.metadataObjectKey(), data)
}

func requireKeysUnder(t testing.TB, memoryBucket *memoryS3, prefix string) {
	t.Helper()
	keys := memoryBucket.keys("")
	require.NotEmpty(t, keys)
	for _, key := range keys {
		require.Truef(t, strings.HasPrefix(key, prefix), "key %q is outside configured prefix %q", key, prefix)
	}
}

// requireNoTempDirs checks that no unit's temp folder is left under root.
func requireNoTempDirs(t testing.TB, root string) {
	t.Helper()
	entries, err := os.ReadDir(root)
	if os.IsNotExist(err) {
		return
	}
	require.NoError(t, err)
	for _, entry := range entries {
		require.Falsef(t, strings.HasPrefix(entry.Name(), "olake-parquet-"), "temp folder %s left behind", entry.Name())
	}
}
