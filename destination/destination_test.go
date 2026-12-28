package destination

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils/errs"
)

type stubDestination struct{ Destination }

func (stubDestination) Close(context.Context) error { return nil }

func TestNew(t *testing.T) {
	const stubType types.DestinationType = "DESTINATION_TEST_STUB"
	badConfig := errors.New("bucket is required")
	Registered[stubType] = func(config any) (Destination, error) {
		if config == nil {
			return nil, badConfig
		}
		return stubDestination{}, nil
	}
	t.Cleanup(func() { delete(Registered, stubType) })

	dest, err := New(&types.WriterConfig{Type: stubType, WriterConfig: map[string]any{}})
	require.NoError(t, err)
	assert.Equal(t, stubDestination{}, dest)

	_, err = New(&types.WriterConfig{Type: stubType})
	require.ErrorIs(t, err, badConfig)
	assert.ErrorContains(t, err, "failed to initialize destination")

	_, err = New(&types.WriterConfig{Type: "NOPE"})
	require.ErrorContains(t, err, "invalid destination type [NOPE]")
	failure := errs.From(err)
	assert.Equal(t, errs.ConfigInvalid, failure.Category)
	assert.Equal(t, codeDestinationTypeInvalid, failure.Code)
}
