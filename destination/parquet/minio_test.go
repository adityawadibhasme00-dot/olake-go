package parquet

// Feature tests against the MinIO of the local Docker stack (destination/iceberg/local-test/
// docker-compose.yml: localhost:9000, admin/password). Each test gets its own bucket, removed at
// the end. Skipped, with a message, when MinIO is unreachable.

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go/aws"
	"github.com/aws/aws-sdk-go/aws/credentials"
	"github.com/aws/aws-sdk-go/aws/session"
	awss3 "github.com/aws/aws-sdk-go/service/s3"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	s3store "github.com/datazip-inc/olake/destination/parquet/s3"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
)

const (
	minioEndpoint = "http://localhost:9000"
	minioUser     = "admin"
	minioPassword = "password"
	minioRegion   = "us-east-1"
)

var bucketSeq atomic.Int64

// fileNamePattern is the Parquet file name: <UTC timestamp>_<ULID>.parquet.
var fileNamePattern = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9A-Z]{26}\.parquet$`)

// minioBucket creates a bucket of its own for the test and removes it, with everything in it, at
// the end. It skips the test when MinIO doesn't answer.
func minioBucket(t *testing.T) (string, *awss3.S3) {
	t.Helper()
	if testing.Short() {
		t.Skip("MinIO tests are skipped in -short mode")
	}
	httpClient := &http.Client{Timeout: 2 * time.Second}
	response, err := httpClient.Get(minioEndpoint + "/minio/health/live")
	if err != nil {
		t.Skipf("MinIO is unreachable at %s (start destination/iceberg/local-test/docker-compose.yml): %v", minioEndpoint, err)
	}
	_ = response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Skipf("MinIO at %s is not healthy: HTTP %d", minioEndpoint, response.StatusCode)
	}

	awsSession, err := session.NewSession(&aws.Config{
		Region:           aws.String(minioRegion),
		Endpoint:         aws.String(minioEndpoint),
		S3ForcePathStyle: aws.Bool(true),
		Credentials:      credentials.NewStaticCredentials(minioUser, minioPassword, ""),
	})
	require.NoError(t, err)
	client := awss3.New(awsSession)
	bucket := fmt.Sprintf("olake-v2pq-%d-%d", time.Now().UnixNano(), bucketSeq.Add(1))
	_, err = client.CreateBucket(&awss3.CreateBucketInput{Bucket: aws.String(bucket)})
	require.NoError(t, err)
	t.Cleanup(func() {
		var keys []*awss3.ObjectIdentifier
		err := client.ListObjectsV2Pages(&awss3.ListObjectsV2Input{Bucket: aws.String(bucket)},
			func(page *awss3.ListObjectsV2Output, _ bool) bool {
				for _, object := range page.Contents {
					keys = append(keys, &awss3.ObjectIdentifier{Key: object.Key})
				}
				return true
			})
		if err != nil {
			t.Logf("failed to list bucket %s for cleanup: %v", bucket, err)
			return
		}
		for start := 0; start < len(keys); start += 1000 {
			end := min(start+1000, len(keys))
			if _, err := client.DeleteObjects(&awss3.DeleteObjectsInput{Bucket: aws.String(bucket),
				Delete: &awss3.Delete{Objects: keys[start:end]}}); err != nil {
				t.Logf("failed to delete objects of bucket %s: %v", bucket, err)
			}
		}
		if _, err := client.DeleteBucket(&awss3.DeleteBucketInput{Bucket: aws.String(bucket)}); err != nil {
			t.Logf("failed to delete bucket %s: %v", bucket, err)
		}
	})
	return bucket, client
}

func minioConfig(bucket, prefix string) map[string]any {
	return map[string]any{
		"s3_bucket": bucket, "s3_region": minioRegion, "s3_path": prefix,
		"s3_access_key": minioUser, "s3_secret_key": minioPassword, "s3_endpoint": minioEndpoint,
	}
}

// minioDestination is the destination on the bucket, built from the config as the pipeline
// builds it, with the temp root moved into the test's folder so leftovers are seen.
func minioDestination(t *testing.T, bucket, prefix string) *parquetDestination {
	t.Helper()
	engine, err := newDestination(minioConfig(bucket, prefix))
	require.NoError(t, err)
	parquetEngine := engine.(*parquetDestination)
	require.Equal(t, "s3", storeKind(parquetEngine.store))
	parquetEngine.tempRoot = t.TempDir()
	require.NoError(t, parquetEngine.Check(context.Background()))
	return parquetEngine
}

// objects lists the bucket's keys under prefix.
func objects(t *testing.T, engine *parquetDestination, prefix string) []string {
	t.Helper()
	keys, err := engine.store.List(context.Background(), prefix)
	require.NoError(t, err)
	return keys
}

// storedRows reads every committed .parquet object of the table.
func storedRows(t *testing.T, table *parquetTable) ([]row, []string) {
	t.Helper()
	prefix := table.store().ObjectKey(table.basePath) + "/"
	var rows []row
	var files []string
	for _, key := range objects(t, table.destination, prefix) {
		if strings.Contains(key, "/"+parquet2PCDir+"/") || path.Ext(key) != "."+constants.ParquetFileExt {
			continue
		}
		data, err := table.store().Get(context.Background(), key)
		require.NoError(t, err)
		rows = append(rows, readObjectFile(t, data).Rows...)
		files = append(files, strings.TrimPrefix(key, prefix))
	}
	sortRows(rows)
	return rows, files
}

// faultStore wraps the real store and fails chosen calls once, to stop a commit at a chosen
// step: a crash at that point, as the store sees it. Its missing objects are errObjectNotFound,
// since the 2PC code reads the concrete store's not-found only for S3 and Azure.
type faultStore struct {
	objectStore
	mu        sync.Mutex
	failures  []injectedFailure
	beforePut func(key string)
}

var errInjectedStore = errors.New("injected store failure")

func (f *faultStore) failOnce(operation string, match func(key string) bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.failures = append(f.failures, injectedFailure{operation: operation, match: match, err: errInjectedStore})
}

func (f *faultStore) failure(operation, key string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	for failureIndex, injected := range f.failures {
		if injected.operation == operation && injected.match(key) {
			f.failures = append(f.failures[:failureIndex], f.failures[failureIndex+1:]...)
			return injected.err
		}
	}
	return nil
}

func (f *faultStore) Put(ctx context.Context, key string, data []byte) error {
	if f.beforePut != nil {
		f.beforePut(key)
	}
	if err := f.failure(memoryS3Put, key); err != nil {
		return err
	}
	return f.objectStore.Put(ctx, key, data)
}

func (f *faultStore) UploadFile(ctx context.Context, key string, file *os.File) error {
	if err := f.failure(memoryS3Put, key); err != nil {
		return err
	}
	return f.objectStore.UploadFile(ctx, key, file)
}

func (f *faultStore) Get(ctx context.Context, key string) ([]byte, error) {
	data, err := f.objectStore.Get(ctx, key)
	if err != nil && f.objectStore.(*s3store.Store).IsNotFound(err) {
		return nil, errObjectNotFound
	}
	return data, err
}

func (f *faultStore) Copy(ctx context.Context, sourceKey, destinationKey string) error {
	if err := f.failure(memoryS3Copy, sourceKey); err != nil {
		return err
	}
	return f.objectStore.Copy(ctx, sourceKey, destinationKey)
}

func (f *faultStore) Delete(ctx context.Context, key string) error {
	if err := f.failure(memoryS3Delete, key); err != nil {
		return err
	}
	return f.objectStore.Delete(ctx, key)
}

// withFaults puts a faultStore in front of engine's store; engine's other fields are shared.
func withFaults(engine *parquetDestination) (*parquetDestination, *faultStore) {
	faults := &faultStore{objectStore: engine.store}
	faulty := *engine
	faulty.store = faults
	return &faulty, faults
}

func partitionedSettings() types.TableSettings {
	settings := testSettings()
	settings.PartitionRegex = "/{name, none, }/{now(),,YYYY}"
	settings.Partitions = pipelinePartitionFields(settings.PartitionRegex, utils.Reformat)
	return settings
}

func partitionedRows(start, count int) []row {
	rows := testRows(start, count)
	for index := range rows {
		rows[index]["name"] = []any{"a", "b", nil}[(start+index)%3]
	}
	return rows
}

func TestMinIOStagedCommit(t *testing.T) {
	ctx := context.Background()
	bucket, _ := minioBucket(t)
	engine := minioDestination(t, bucket, "/root/path")
	faulty, faults := withFaults(engine)
	table := openTable(t, faulty, partitionedSettings())

	writer, state := newWriter(t, table, "backfill-1", true)
	require.Nil(t, state)
	write(t, writer, partitionedRows(0, 30)...)
	write(t, writer, partitionedRows(30, 30)...)

	// At the commit point every file is staged under the backfill unit's own folder, nothing is visible.
	finishKey := table.backfillFinishObjectKey("backfill-1")
	var staged, visible []string
	faults.beforePut = func(key string) {
		if key == finishKey {
			staged = objects(t, engine, table.backfillStagingPrefix("backfill-1"))
			_, visible = storedRows(t, table)
		}
	}
	require.NoError(t, writer.Commit(ctx, nil))
	require.Len(t, staged, 3)
	require.Empty(t, visible)

	rows, files := storedRows(t, table)
	require.Len(t, rows, 60)
	var dirs []string
	for _, file := range files {
		dirs = append(dirs, path.Dir(file))
		require.Regexp(t, fileNamePattern, path.Base(file))
	}
	require.ElementsMatch(t, []string{"a/2024", "b/2024", "none/2024"}, dirs)
	require.Empty(t, objects(t, engine, table.stagingRootPrefix()))
	requireNoTempDirs(t, engine.tempRoot)
	for _, key := range objects(t, engine, "") {
		if !strings.HasPrefix(key, "root/path/olake_writer_test/") { // Check's test object
			require.True(t, strings.HasPrefix(key, "root/path/namespace/table/"), key)
		}
	}

	state, err := table.readMetadata(ctx)
	require.NoError(t, err)
	dedupOn := true
	require.Equal(t, &types.MetadataState{FullRefreshCommittedIDs: []string{"backfill-1"}, DedupInserts: &dedupOn}, state)
}

// TestMinIOCrashRecovery stops a commit at each step, as a crash would, then starts over with a
// new destination (the next process) and checks what its first NewWriter leaves.
func TestMinIOCrashRecovery(t *testing.T) {
	ctx := context.Background()
	isData := func(key string) bool { return strings.HasSuffix(key, "."+constants.ParquetFileExt) }
	for _, testCase := range []struct {
		name      string
		backfill  bool
		fail      func(table *parquetTable, faults *faultStore)
		committed bool
	}{
		{name: "backfill: upload fails", backfill: true,
			fail: func(_ *parquetTable, faults *faultStore) { faults.failOnce(memoryS3Put, isData) }},
		{name: "backfill: finish.json fails", backfill: true,
			fail: func(table *parquetTable, faults *faultStore) {
				faults.failOnce(memoryS3Put, func(candidate string) bool { return candidate == table.backfillFinishObjectKey("backfill") })
			}},
		{name: "backfill: crash after finish.json, before promote", backfill: true, committed: true,
			fail: func(_ *parquetTable, faults *faultStore) { faults.failOnce(memoryS3Copy, isData) }},
		{name: "backfill: crash before metadata.json", backfill: true, committed: true,
			fail: func(table *parquetTable, faults *faultStore) {
				faults.failOnce(memoryS3Put, func(candidate string) bool { return candidate == table.metadataObjectKey() })
			}},
		{name: "cdc: crash after finish.json, before promote", committed: true,
			fail: func(_ *parquetTable, faults *faultStore) { faults.failOnce(memoryS3Copy, isData) }},
		{name: "cdc: crash during cleanup", committed: true,
			fail: func(table *parquetTable, faults *faultStore) {
				faults.failOnce(memoryS3Delete, func(candidate string) bool { return candidate == table.sharedFinishObjectKey() })
			}},
		{name: "cdc: finish.json fails",
			fail: func(table *parquetTable, faults *faultStore) {
				faults.failOnce(memoryS3Put, func(candidate string) bool { return candidate == table.sharedFinishObjectKey() })
			}},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			bucket, _ := minioBucket(t)
			engine := minioDestination(t, bucket, "prefix")
			faulty, faults := withFaults(engine)
			table := openTable(t, faulty, partitionedSettings())
			writer, _ := newWriter(t, table, "backfill", testCase.backfill)
			write(t, writer, partitionedRows(0, 12)...)
			testCase.fail(table, faults)
			var state *types.MetadataState
			if !testCase.backfill {
				state = &types.MetadataState{ID: "backfill", State: `{"lsn":"2/0"}`}
			}
			err := writer.Commit(ctx, state)
			require.ErrorIs(t, err, errInjectedStore)
			require.NoError(t, writer.Abort(ctx))
			requireNoTempDirs(t, engine.tempRoot)

			// The next process: a new destination on the same bucket.
			next := minioDestination(t, bucket, "prefix")
			recovered := openTable(t, next, partitionedSettings())
			retry, got := newWriter(t, recovered, "backfill", testCase.backfill)
			require.Empty(t, objects(t, next, recovered.stagingRootPrefix()), "recovery leaves no staging")
			rows, _ := storedRows(t, recovered)
			if !testCase.committed {
				require.Nil(t, got)
				require.Empty(t, rows)
				require.False(t, retry.committed)
				require.NoError(t, retry.Abort(ctx))
				return
			}
			require.Len(t, rows, 12)
			if testCase.backfill {
				require.Equal(t, []string{"backfill"}, got.FullRefreshCommittedIDs)
				require.True(t, retry.committed)
				require.NoError(t, retry.Commit(ctx, nil))
				rows, _ = storedRows(t, recovered)
				require.Len(t, rows, 12, "the retried backfill unit adds nothing")
			} else {
				require.Equal(t, `{"lsn":"2/0"}`, got.State)
				require.NoError(t, retry.Abort(ctx))
			}
		})
	}
}

func TestMinIOConcurrentBackfill(t *testing.T) {
	ctx := context.Background()
	bucket, _ := minioBucket(t)
	engine := minioDestination(t, bucket, "")
	engine.maxFileBytes = 8 * 1024
	table := openTable(t, engine, partitionedSettings())

	const backfills, perBackfill = 6, 400
	backfillRows := make([][]row, backfills)
	for backfill := range backfills {
		backfillRows[backfill] = partitionedRows(backfill*perBackfill, perBackfill)
	}
	var wg sync.WaitGroup
	errs := make(chan error, backfills)
	for backfill := range backfills {
		wg.Go(func() {
			writer, _, err := table.NewWriter(ctx, destination.WriterOptions{ThreadID: fmt.Sprintf("backfill-%d", backfill), Backfill: true})
			if err != nil {
				errs <- err
				return
			}
			for start := 0; start < perBackfill; start += 100 {
				record, err := buildRecord(table.Schema(), backfillRows[backfill][start:start+100])
				if err == nil {
					err = writer.Write(ctx, record)
				}
				if err != nil {
					errs <- errors.Join(err, writer.Abort(ctx))
					return
				}
			}
			if err := writer.Commit(ctx, nil); err != nil {
				errs <- errors.Join(err, writer.Abort(ctx))
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	rows, files := storedRows(t, table)
	require.Len(t, rows, backfills*perBackfill)
	for index := 1; index < len(rows); index++ {
		require.NotEqual(t, rows[index-1][constants.OlakeID], rows[index][constants.OlakeID], "each row once")
	}
	require.Greater(t, len(files), backfills, "files rolled")
	state, err := table.readMetadata(ctx)
	require.NoError(t, err)
	require.Len(t, state.FullRefreshCommittedIDs, backfills)
	require.Empty(t, objects(t, engine, table.stagingRootPrefix()))
	requireNoTempDirs(t, engine.tempRoot)
}

func TestMinIOCDCAfterBackfill(t *testing.T) {
	ctx := context.Background()
	bucket, _ := minioBucket(t)
	engine := minioDestination(t, bucket, "cdc")
	table := openTable(t, engine, partitionedSettings())

	backfill, _ := newWriter(t, table, "backfill-1", true)
	write(t, backfill, partitionedRows(0, 20)...)
	require.NoError(t, backfill.Commit(ctx, nil))

	cdcWriter, state := newWriter(t, table, "cdc-run-1", false)
	dedupOn, dedupOff := true, false
	require.Equal(t, &types.MetadataState{FullRefreshCommittedIDs: []string{"backfill-1"}, DedupInserts: &dedupOn}, state,
		"the insert window is open after a backfill")
	write(t, cdcWriter, partitionedRows(20, 5)...)
	require.NoError(t, cdcWriter.Commit(ctx, &types.MetadataState{ID: "cdc-run-1", State: `{"lsn":"0/10"}`, DedupInserts: &dedupOff}))

	// The next CDC run sees both: the backfill unit and the CDC position, window closed.
	next, state := newWriter(t, table, "cdc-run-2", false)
	require.Equal(t, &types.MetadataState{ID: "cdc-run-1", State: `{"lsn":"0/10"}`, FullRefreshCommittedIDs: []string{"backfill-1"}, DedupInserts: &dedupOff}, state)
	// An empty CDC unit still moves the position.
	require.NoError(t, next.Commit(ctx, &types.MetadataState{ID: "cdc-run-2", State: `{"lsn":"0/11"}`}))
	state, err := table.readMetadata(ctx)
	require.NoError(t, err)
	require.Equal(t, `{"lsn":"0/11"}`, state.State)
	require.Equal(t, &dedupOff, state.DedupInserts, "a state without the flag leaves it")

	rows, _ := storedRows(t, table)
	require.Len(t, rows, 25)
	require.Empty(t, objects(t, engine, table.stagingRootPrefix()))
}

func TestMinIODropTables(t *testing.T) {
	ctx := context.Background()
	bucket, _ := minioBucket(t)
	engine := minioDestination(t, bucket, "drop")

	sibling := testSettings()
	sibling.Table = types.TableRef{Namespace: "namespace", DestinationTable: "table_backup"}
	for _, settings := range []types.TableSettings{partitionedSettings(), sibling} {
		table := openTable(t, engine, settings)
		writer, _ := newWriter(t, table, "backfill", true)
		write(t, writer, partitionedRows(0, 6)...)
		require.NoError(t, writer.Commit(ctx, nil))
	}
	// Staging a crashed unit left behind goes too.
	require.NoError(t, engine.store.Put(ctx, "drop/namespace/table/_olake_2pc/orphan.parquet", []byte("x")))
	require.NotEmpty(t, objects(t, engine, "drop/namespace/table/"))

	require.NoError(t, engine.DropTables(ctx, []types.TableRef{testSettings().Table}))
	require.Empty(t, objects(t, engine, "drop/namespace/table/"))
	require.NotEmpty(t, objects(t, engine, "drop/namespace/table_backup/"), "a sibling stays")
	require.Contains(t, objects(t, engine, "drop/namespace/table_backup/"), "drop/namespace/table_backup/metadata.json")

	// A dropped table starts over: no state.
	table := openTable(t, engine, partitionedSettings())
	_, state := newWriter(t, table, "backfill", true)
	require.Nil(t, state)
}
