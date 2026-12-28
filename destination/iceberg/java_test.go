package iceberg

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// parquetLike is bytes that end as a Parquet file does: a footer of footer bytes, its length, PAR1.
func parquetLike(body int, footer uint32) []byte {
	data := bytes.Repeat([]byte{'x'}, body+int(footer))
	copy(data, "PAR1")
	data = binary.LittleEndian.AppendUint32(data, footer)
	return append(data, "PAR1"...)
}

func newTestUpload(java *fakeJava) *uploadOutput {
	return &uploadOutput{java: &serverInstance{clients: java}, session: javaSession{id: "w"},
		path: "s3://b/t/data/f.parquet", fileType: "data"}
}

func TestUploadOutputSendsWholeFile(t *testing.T) {
	for _, size := range []int{100, 4 << 20, 9<<20 + 1234} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			java := newFakeJava()
			upload := newTestUpload(java)
			file := parquetLike(size-8-64, 64)
			require.Len(t, file, size)
			for piece := range slices.Chunk(file, 999_983) { // writes of any size
				written, err := upload.Write(piece)
				require.NoError(t, err)
				require.Equal(t, len(piece), written)
			}
			assert.Empty(t, java.uploads(), "nothing is sent before Close")
			require.NoError(t, upload.Close(context.Background()))

			uploads := java.uploads()
			require.Len(t, uploads, 1, "one UPLOAD_FILE per file")
			assert.Equal(t, "w", uploads[0].GetMetadata().GetThreadId())
			assert.Equal(t, "s3://b/t/data/f.parquet", uploads[0].GetMetadata().GetFileUpload().GetFilePath())
			assert.Equal(t, file, java.stored()["s3://b/t/data/f.parquet"])
			assert.Zero(t, upload.buffer.Cap(), "the file's bytes are freed once sent")

			_, err := upload.Write([]byte("x"))
			assert.ErrorIs(t, err, errUploadClosed)
			assert.ErrorIs(t, upload.Close(context.Background()), errUploadClosed)
		})
	}
}

func TestUploadOutputFailures(t *testing.T) {
	ctx := context.Background()
	t.Run("Java refuses the file", func(t *testing.T) {
		java := newFakeJava()
		java.fail[failUpload] = javaFailure(t, "AlreadyExistsException", "")
		upload := newTestUpload(java)
		_, err := upload.Write(parquetLike(100, 10))
		require.NoError(t, err)
		err = upload.Close(ctx)
		require.ErrorContains(t, err, "failed to upload data file s3://b/t/data/f.parquet")
		require.Error(t, err)
		assert.Empty(t, java.stored())
		assert.ErrorIs(t, upload.Close(ctx), errUploadClosed)
	})
	t.Run("Java unreachable", func(t *testing.T) {
		java := newFakeJava()
		java.fail[failUpload] = status.Error(codes.Unavailable, "gone")
		upload := newTestUpload(java)
		_, err := upload.Write(parquetLike(100, 10))
		require.NoError(t, err)
		err = upload.Close(ctx)
		require.Error(t, err)
	})
	t.Run("abort sends nothing", func(t *testing.T) {
		java := newFakeJava()
		upload := newTestUpload(java)
		_, err := upload.Write(parquetLike(100, 10))
		require.NoError(t, err)
		upload.Abort(ctx)
		upload.Abort(ctx) // twice is fine
		assert.Empty(t, java.uploads())
		assert.Zero(t, upload.buffer.Cap(), "the bytes are dropped")
		_, err = upload.Write([]byte("x"))
		assert.ErrorIs(t, err, errUploadClosed)
		assert.ErrorIs(t, upload.Close(ctx), errUploadClosed)
	})
	t.Run("abort after close", func(t *testing.T) {
		java := newFakeJava()
		upload := newTestUpload(java)
		_, err := upload.Write(parquetLike(100, 10))
		require.NoError(t, err)
		require.NoError(t, upload.Close(ctx))
		upload.Abort(ctx)
		assert.Len(t, java.stored(), 1, "an uploaded file stays: the commit may still reference it")
	})
	t.Run("a canceled close stores nothing", func(t *testing.T) {
		java := newFakeJava()
		upload := newTestUpload(java)
		_, err := upload.Write(parquetLike(100, 10))
		require.NoError(t, err)
		canceled, cancel := context.WithCancel(ctx)
		cancel()
		require.Error(t, upload.Close(canceled))
		assert.Empty(t, java.stored())
	})
}

func TestJavaCommand(t *testing.T) {
	t.Setenv("OLAKE_DEBUG_MODE", "")
	command := javaCommand("/x/writer.jar", []byte(`{"port":"50051"}`))
	assert.Equal(t, []string{"java", "-XX:+UseG1GC", "-XX:MaxRAMPercentage=75.0", "-XX:+ExitOnOutOfMemoryError",
		"-jar", "/x/writer.jar", `{"port":"50051"}`}, command.Args)
}

func TestNewFilePath(t *testing.T) {
	fake := newFakeJava()
	java := &serverInstance{clients: fake}
	ctx := context.Background()
	path, err := java.NewFilePath(ctx, javaSession{id: "w"})
	require.NoError(t, err)
	assert.Equal(t, "s3://warehouse/db/t/data/00001.parquet", path)
	fake.fail[filePath] = status.Error(codes.Unavailable, "down")
	_, err = java.NewFilePath(ctx, javaSession{id: "w"})
	require.Error(t, err)
}
