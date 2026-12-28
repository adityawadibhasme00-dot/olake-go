package destination

import (
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWriteFailure(t *testing.T) {
	encodeErr := errors.New("cannot encode decimal(38,9)")
	testCases := []struct {
		name    string
		err     error
		wantNil bool
	}{
		{
			name: "marks the error and keeps its message and cause",
			err:  encodeErr,
		},
		{
			name:    "nil stays nil",
			err:     nil,
			wantNil: true,
		},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			marked := WriteFailure(testCase.err)

			if testCase.wantNil {
				assert.NoError(t, marked)
				return
			}
			require.Error(t, marked)
			assert.Equal(t, testCase.err.Error(), marked.Error())
			assert.ErrorIs(t, marked, testCase.err)
			assert.True(t, IsWriteFailure(marked))
		})
	}
}

func TestIsWriteFailure(t *testing.T) {
	encodeErr := errors.New("cannot encode decimal(38,9)")
	testCases := []struct {
		name string
		err  error
		want bool
	}{
		{
			name: "a marked error",
			err:  WriteFailure(encodeErr),
			want: true,
		},
		{
			name: "a marked error its caller wrapped",
			err:  fmt.Errorf("failed to flush batch: %w", WriteFailure(encodeErr)),
			want: true,
		},
		{
			name: "an unmarked error",
			err:  encodeErr,
			want: false,
		},
		{
			name: "nil",
			err:  nil,
			want: false,
		},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			assert.Equal(t, testCase.want, IsWriteFailure(testCase.err))
		})
	}
}

var errTest = errors.New("boom")

func TestRecoverPanicPassesErrorsThrough(t *testing.T) {
	runRecovered := func(work func() error) (err error) {
		defer RecoverPanic("helper", &err)
		return work()
	}
	require.NoError(t, runRecovered(func() error { return nil }))
	require.ErrorIs(t, runRecovered(func() error { return errTest }), errTest)
	err := runRecovered(func() error { panic(fmt.Errorf("wrapped %w", errTest)) })
	require.ErrorContains(t, err, "panic in helper: wrapped boom")
	assert.Contains(t, err.Error(), "goroutine", "the stack is kept")
}
