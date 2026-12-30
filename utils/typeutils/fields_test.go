package typeutils

import (
	"testing"

	"github.com/datazip-inc/olake/types"
	"github.com/stretchr/testify/assert"
)

// The Parquet schema of a stream takes its columns from FromSchema: an unselected column stays out, and so does its
// type when a selected column shares its output name. FromSchema keeps OLake columns, and ToParquet then drops an
// unselected one.
func TestFieldsFromSchemaSharedColumnName(t *testing.T) {
	stream := types.NewStream("orders", "dbo", nil)
	stream.UpsertField("Order ID", types.Int32, true, false)
	stream.UpsertField("ORDER_ID", types.String, true, false)
	stream.UpsertField("other", types.String, true, false)
	stream.UpsertField("_cdc_lsn", types.String, true, true)
	configured := stream.Wrap(0)

	for _, syncNewColumns := range []bool{false, true} {
		configured.StreamMetadata.SelectedColumns = &types.SelectedColumns{Columns: []string{"Order ID"}, SyncNewColumns: syncNewColumns}
		fields := Fields{}
		fields.FromSchema(stream.Schema, configured.IsSelectedColumn(), configured.ResolveColumnName)
		assert.Equal(t, []string{"_cdc_lsn", "order_id"}, fields.Header())
		assert.Equal(t, types.Int32, fields["order_id"].Type())

		schema := fields.ToTypeSchema().ToParquet(false, configured)
		_, written := schema.Lookup("order_id")
		assert.True(t, written)
		_, written = schema.Lookup("_cdc_lsn")
		assert.False(t, written, "an unselected OLake column")
	}
}
