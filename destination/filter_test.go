package destination

import (
	"context"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/compute"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/types"
)

// The table's filter: nothing to do for a raw table or a table without conditions; OR between the
// conditions only when the stream says so.
func TestNewRowFilter(t *testing.T) {
	condition := types.FilterCondition{Column: "a", Operator: "=", Value: 1.0}
	settings := &types.TableSettings{Filter: &types.FilterConfig{LogicalOperator: "or", Conditions: []types.FilterCondition{condition}}}
	filter := newRowFilter(settings, memory.DefaultAllocator, &Metrics{})
	require.NotNil(t, filter)
	assert.True(t, filter.joinWithOr)
	assert.Equal(t, []types.FilterCondition{condition}, filter.conditions)

	settings.Filter.LogicalOperator = "and"
	assert.False(t, newRowFilter(settings, memory.DefaultAllocator, &Metrics{}).joinWithOr)

	settings.Raw = true
	assert.Nil(t, newRowFilter(settings, memory.DefaultAllocator, &Metrics{}), "a raw table is never filtered")
	assert.Nil(t, newRowFilter(&types.TableSettings{}, memory.DefaultAllocator, &Metrics{}))
	assert.Nil(t, newRowFilter(&types.TableSettings{Filter: &types.FilterConfig{}}, memory.DefaultAllocator, &Metrics{}))

	// A nil filter returns the records as they are.
	var nilFilter *rowFilter
	records, err := nilFilter.apply(context.Background(), nil, FilterOptions{Apply: true})
	require.NoError(t, err)
	assert.Nil(t, records)
}

// maskValue reads one value of a boolean mask: nil for a null.
func maskValue(mask arrow.Array, rowIndex int) any {
	if mask.IsNull(rowIndex) {
		return nil
	}
	return mask.(*array.Boolean).Value(rowIndex)
}

// keepMask on a hand-built record: Kleene logic never turns a null into a keep.
func TestKeepMaskNullsDrop(t *testing.T) {
	allocator := memory.NewCheckedAllocator(memory.NewGoAllocator())
	defer allocator.AssertSize(t, 0)
	ctx := compute.WithAllocator(compute.SetExecCtx(context.Background(), serialExec), allocator)

	schema := arrow.NewSchema([]arrow.Field{
		{Name: "a", Type: arrow.PrimitiveTypes.Int64, Nullable: true},
		{Name: constants.OpType, Type: arrow.BinaryTypes.String, Nullable: true},
	}, nil)
	recordBuilder := array.NewRecordBuilder(allocator, schema)
	defer recordBuilder.Release()
	recordBuilder.Field(0).(*array.Int64Builder).AppendValues([]int64{1, 0, 3, 0}, []bool{true, false, true, false})
	recordBuilder.Field(1).(*array.StringBuilder).AppendValues([]string{"c", "d", "d", ""}, []bool{true, true, true, false})
	record := recordBuilder.NewRecordBatch()
	defer record.Release()

	keepMaskValues := func(filter *rowFilter, keepDeletes bool) []any {
		t.Helper()
		mask, err := filter.keepMask(ctx, record, keepDeletes)
		require.NoError(t, err)
		defer mask.Release()
		result := make([]any, mask.Len())
		for rowIndex := range result {
			result[rowIndex] = maskValue(mask, rowIndex)
		}
		return result
	}
	greaterThanTwo := types.FilterCondition{Column: "a", Operator: ">", Value: 2.0}
	notNull := types.FilterCondition{Column: "a", Operator: "!=", Value: nil}
	assert.Equal(t, []any{false, nil, true, nil}, keepMaskValues(&rowFilter{conditions: []types.FilterCondition{greaterThanTwo}}, false))
	assert.Equal(t, []any{false, true, true, nil}, keepMaskValues(&rowFilter{conditions: []types.FilterCondition{greaterThanTwo}}, true),
		"a delete passes; a null _op_type is no delete")
	assert.Equal(t, []any{false, false, true, false},
		keepMaskValues(&rowFilter{conditions: []types.FilterCondition{greaterThanTwo, notNull}}, false), "null AND false is false")
	assert.Equal(t, []any{true, nil, true, nil},
		keepMaskValues(&rowFilter{conditions: []types.FilterCondition{greaterThanTwo, notNull}, joinWithOr: true}, false), "null OR false stays null")
}

func TestFilterScalarTypes(t *testing.T) {
	cases := []struct {
		testName  string
		arrowType arrow.DataType
		value     any
		want      arrow.DataType
		null      bool
	}{
		{"int into long", arrow.PrimitiveTypes.Int64, 5.0, arrow.PrimitiveTypes.Int64, false},
		{"text into int", arrow.PrimitiveTypes.Int32, "7", arrow.PrimitiveTypes.Int32, false},
		{"null value", arrow.PrimitiveTypes.Int64, nil, arrow.PrimitiveTypes.Int64, true},
		{"time in a zoned column", &arrow.TimestampType{Unit: arrow.Microsecond, TimeZone: "UTC"}, "2024-01-01", &arrow.TimestampType{Unit: arrow.Microsecond, TimeZone: "UTC"}, false},
		{"day in a date column", arrow.FixedWidthTypes.Date32, "2024-03-10", arrow.FixedWidthTypes.Date32, false},
		{"wall clock in a column without zone", &arrow.TimestampType{Unit: arrow.Microsecond}, "2024-03-10 10:00:00", &arrow.TimestampType{Unit: arrow.Microsecond}, false},
		{"decimal that fits", &arrow.Decimal128Type{Precision: 10, Scale: 2}, "1.5", &arrow.Decimal128Type{Precision: 10, Scale: 2}, false},
		{"decimal with more digits", &arrow.Decimal128Type{Precision: 10, Scale: 2}, "1.505", &arrow.Decimal256Type{Precision: 4, Scale: 3}, false},
		{"bytes of the fixed width", &arrow.FixedSizeBinaryType{ByteWidth: 2}, "abcd", &arrow.FixedSizeBinaryType{ByteWidth: 2}, false},
		{"bytes of another width", &arrow.FixedSizeBinaryType{ByteWidth: 2}, "abcdef", arrow.BinaryTypes.Binary, false},
	}
	for _, testCase := range cases {
		t.Run(testCase.testName, func(t *testing.T) {
			scalarValue, err := filterScalar(testCase.arrowType, testCase.value)
			require.NoError(t, err)
			assert.Truef(t, arrow.TypeEqual(testCase.want, scalarValue.DataType()), "type %s", scalarValue.DataType())
			assert.Equal(t, !testCase.null, scalarValue.IsValid())
		})
	}
	_, err := filterScalar(arrow.PrimitiveTypes.Int64, "x")
	require.Error(t, err)
}
