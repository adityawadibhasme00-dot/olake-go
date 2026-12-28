package parquet

import (
	"fmt"
	"slices"
	"strings"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
)

// The Parquet table's schema: in memory only, seeded from the stream's settings in OpenTable and
// widened by evolveSchema under the Table's lock. Nothing is persisted.

// defaultColumn is one of the OLake columns every Parquet file has, whether or not the stream's
// schema declares it.
type defaultColumn struct {
	name     string
	dataType arrow.DataType
	nullable bool // the others are required unless the stream declares them
}

// defaultColumns, as earlier versions wrote them: _olake_id, _olake_timestamp and _op_type
// required, _cdc_timestamp optional. A stream that declares one (discover adds all four but
// _cdc_timestamp for sources without it, drivers/abstract) gets it optional, as every declared
// column is. So a Kafka or full-refresh-only stream's files still have an all-null _cdc_timestamp
// column.
var defaultColumns = []defaultColumn{
	{name: constants.OlakeID, dataType: arrow.BinaryTypes.String},
	{name: constants.OlakeTimestamp, dataType: arrow.FixedWidthTypes.Timestamp_us},
	{name: constants.OpType, dataType: arrow.BinaryTypes.String},
	{name: constants.CdcTimestamp, dataType: arrow.FixedWidthTypes.Timestamp_us, nullable: true},
}

// tableSchema is the schema convert builds records with: the stream's columns, every one nullable
// (earlier versions wrote every declared column optional), then the default columns the stream
// lacks. Raw mode: the raw layout from the pipeline, the same way; the file keeps only data and the
// OLake columns (rawLayout).
func tableSchema(settings *arrow.Schema, rawMode bool) *arrow.Schema {
	var fields []arrow.Field
	if settings != nil {
		fields = make([]arrow.Field, 0, settings.NumFields()+len(defaultColumns)+1)
		for _, field := range settings.Fields() {
			field.Nullable = true
			fields = append(fields, field)
		}
	}
	hasField := func(name string) bool {
		return slices.ContainsFunc(fields, func(field arrow.Field) bool { return field.Name == name })
	}
	for _, column := range defaultColumns {
		if !hasField(column.name) {
			fields = append(fields, arrow.Field{Name: column.name, Type: column.dataType, Nullable: column.nullable})
		}
	}
	if rawMode && !hasField(constants.StringifiedData) {
		fields = append(fields, arrow.Field{Name: constants.StringifiedData, Type: arrow.BinaryTypes.String, Nullable: true})
	}
	return sortedSchema(fields)
}

// sortedSchema is fields sorted by name, bytewise: the column order of earlier versions' files
// (parquet-go sorted a group's fields), which filewriter.ParquetSchema keeps.
func sortedSchema(fields []arrow.Field) *arrow.Schema {
	fields = slices.Clone(fields)
	slices.SortStableFunc(fields, func(left, right arrow.Field) int { return strings.Compare(left.Name, right.Name) })
	return arrow.NewSchema(fields, nil)
}

// rawLayout is the file schema of a table with normalization off, as earlier versions' raw files:
// data (JSON text, required) and the OLake columns. The record convert builds also holds the
// partition columns, which only the path needs. A raw table's schema never changes, so this is
// built once.
type rawLayout struct {
	table *arrow.Schema // what convert builds every raw record with
	file  *arrow.Schema // the file's schema; one pointer, so files never roll on a schema change
	keep  []int         // file column j is record column keep[j]
}

func newRawLayout(table *arrow.Schema, partition []string) *rawLayout {
	layout := &rawLayout{table: table}
	var fields []arrow.Field
	for recordColumn, field := range table.Fields() {
		if slices.Contains(partition, field.Name) && !isOlakeColumn(field.Name) {
			continue // a partition column: in the record for the path only
		}
		if field.Name == constants.StringifiedData {
			field.Nullable = false // a required column annotated JSON, as earlier versions wrote it
			field.Metadata = arrow.NewMetadata([]string{filewriter.JSONKey}, []string{"true"})
		}
		fields = append(fields, field)
		layout.keep = append(layout.keep, recordColumn)
	}
	layout.file = arrow.NewSchema(fields, nil)
	return layout
}

// isOlakeColumn tells an OLake column from a source column by name, for a partition column in raw
// mode: the raw record holds both kinds and doesn't say which is which. OLake's columns are the
// default columns and the drivers' CDC columns, every one named _cdc_... (_cdc_lsn,
// _cdc_resume_token, _cdc_binlog_file_name, _cdc_binlog_file_pos, _cdc_start_lsn, _cdc_seqval).
func isOlakeColumn(name string) bool {
	return slices.ContainsFunc(defaultColumns, func(column defaultColumn) bool { return column.name == name }) ||
		strings.HasPrefix(name, "_cdc_")
}

// project drops the partition columns from a raw record, no value copied. The caller releases the
// result.
func (l *rawLayout) project(record arrow.RecordBatch) (arrow.RecordBatch, error) {
	if record.Schema() != l.table {
		return nil, fmt.Errorf("raw record schema %s is not the table's", record.Schema())
	}
	columns := make([]arrow.Array, len(l.keep))
	for fileColumn, recordColumn := range l.keep {
		columns[fileColumn] = record.Column(recordColumn)
	}
	return array.NewRecordBatch(l.file, columns, record.NumRows()), nil
}
