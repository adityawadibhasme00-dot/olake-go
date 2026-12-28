package protocol

import (
	"context"
	"fmt"

	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
	"github.com/datazip-inc/olake/utils/errs"
	"github.com/datazip-inc/olake/utils/logger"
	"github.com/spf13/cobra"
)

var clearCmd = &cobra.Command{
	Use:   "clear-destination",
	Short: "Olake clear command to clear destination data and state for selected streams",
	PersistentPreRunE: func(_ *cobra.Command, _ []string) (err error) {
		if !destinationPassed() {
			return errs.Precondition(errs.ConfigInvalid, codeFlagMissing, fmt.Errorf("--destination not passed"))
		}
		if err := loadDestinationConfig(); err != nil {
			return err
		}
		if err := validateCatalogFlags(true); err != nil {
			return err
		}

		catalog, err = types.ResolveCatalog(streamsPath, availableStreamsPath, selectedStreamsPath)
		if err != nil {
			return err
		}

		state = &types.State{
			Type: types.StreamType,
		}
		if statePath != "" {
			if err = utils.UnmarshalFile(statePath, state, false); err != nil {
				return err
			}
		}
		return nil
	},
	RunE: func(cmd *cobra.Command, _ []string) error {
		selectedStreamsMetadata, err := classifyStreams(catalog, nil, state, destinationConfig.Type)
		if err != nil {
			return fmt.Errorf("failed to get selected streams for clearing: %w", err)
		}

		dropStreams := []types.StreamInterface{}
		dropStreams = append(dropStreams, append(append(selectedStreamsMetadata.IncrementalStreams, selectedStreamsMetadata.FullLoadStreams...), selectedStreamsMetadata.CDCStreams...)...)
		if len(dropStreams) == 0 {
			logger.Infof("No streams selected for clearing")
			return nil
		}

		connector.SetupState(state)
		// clear state for selected streams
		newState, err := connector.ClearState(dropStreams)
		if err != nil {
			return fmt.Errorf("error clearing state: %w", err)
		}
		logger.Infof("State for selected streams cleared successfully.")
		// Setup new state after clear for connector
		connector.SetupState(newState)

		if cerr := clearDestination(cmd.Context(), destinationConfig, dropStreams); cerr != nil {
			return fmt.Errorf("failed to clear destination: %w", cerr)
		}
		logger.Infof("Successfully cleared destination data for selected streams.")
		// save new state in state file
		newState.LogState()
		stateBytes, _ := newState.MarshalJSON()
		logger.Infof("New saved state: %s", stateBytes)
		return nil
	},
}

// clearDestination starts the destination's engine, drops the streams' tables and stops it.
func clearDestination(ctx context.Context, config *types.WriterConfig, streams []types.StreamInterface) error {
	engine, err := destination.NewEngine(config)
	if err != nil {
		return err
	}
	defer closeEngine(engine) // shutting the engine down never fails the drop
	return dropTables(ctx, engine, streams)
}

// dropTables drops the streams' tables and their row indexes.
func dropTables(ctx context.Context, engine destination.Engine, streams []types.StreamInterface) error {
	refs := make([]types.TableRef, len(streams))
	for index, stream := range streams {
		refs[index] = stream.TableRef()
	}
	if err := engine.DropTables(ctx, refs); err != nil {
		return fmt.Errorf("failed to drop streams: %w", err)
	}
	return nil
}

// closeEngine stops the engine once every unit has ended. A failed shutdown is logged, not returned:
// by then every unit has committed or aborted.
func closeEngine(engine destination.Engine) {
	if err := engine.Close(context.Background()); err != nil {
		logger.Errorf("failed to close destination: %s", err)
	}
}
