package types

import (
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strings"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/utils"
)

// TableSettings is everything a stream asks of its destination table. The stream builds it once per
// sync (ConfiguredStream.TableSettings) and the destination keeps it: the one place a destination
// reads the user's settings from. It is read-only after it is built.
type TableSettings struct {
	Table                   TableRef
	Columns                 []TableColumn              // every discovered column, sorted by destination name
	ResolveColumn           func(source string) string // source column → destination column
	Raw                     bool                       // normalization off: fixed layout, no flatten, evolve or filter
	Append                  bool                       // append mode: data rows only, never a delete
	UpdateType              UpdateType                 // "eq", "pos" or "dv"
	UnmatchedUpdateAsInsert bool                       // an update that finds no earlier row is stored as an insert
	PartitionRegex          string                     // as the user wrote it
	Partitions              []PartitionField           // one per {...} block of PartitionRegex, in order
	Filter                  *FilterConfig              // filter applied after the read, columns resolved; nil = none
}

// TableRef names a destination table.
type TableRef struct {
	StreamID         string // stable across syncs: names the row index and the logs
	Database         string // the stream's destination_database, reformatted; "" = not set
	Namespace        string // the source namespace: the database when neither the stream nor the engine sets one
	DestinationTable string // the stream's destination_table, else the stream name
}

// TableColumn is one discovered column under its destination name.
type TableColumn struct {
	Name     string   // destination name
	Source   string   // source name
	Type     DataType // discovered type
	Olake    bool     // an OLake column: always written
	Selected bool     // the user selected it
}

// PartitionField is one {...} block of the partition regex. Both engines' grammars name the column
// first; each engine reads its own arguments.
type PartitionField struct {
	Column string   // destination name; now() becomes _olake_timestamp
	Source string   // the column as the regex writes it
	Args   []string // the rest of the block. Iceberg: [transform]; Parquet: [default, granularity]
}

// partitionBlock finds the {...} blocks of a partition regex, in both engines' grammars.
var partitionBlock = regexp.MustCompile(constants.PartitionRegexParquet)

// TableSettings builds the stream's table settings. It fails only on a filter that doesn't parse.
func (s *ConfiguredStream) TableSettings() (TableSettings, error) {
	filter, err := s.postReadFilter()
	if err != nil {
		return TableSettings{}, fmt.Errorf("stream[%s]: failed to parse filter: %w", s.ID(), err)
	}
	return TableSettings{
		Table:                   s.tableRef(),
		Columns:                 discoveredColumns(s.Schema(), s.ResolveColumnName, s.IsSelectedColumn()),
		ResolveColumn:           s.ResolveColumnName,
		Raw:                     !s.NormalizationEnabled(),
		Append:                  s.AppendModeEnabled(),
		UpdateType:              s.GetUpdateType(),
		UnmatchedUpdateAsInsert: s.ResolveUpsertOp(),
		PartitionRegex:          s.GetPartitionRegex(),
		Partitions:              partitionFields(s.GetPartitionRegex(), s.ResolveColumnName),
		Filter:                  filter,
	}, nil
}

// TableRef names the stream's destination table without building the rest of its settings.
func (s *ConfiguredStream) TableRef() TableRef { return s.tableRef() }

func (s *ConfiguredStream) tableRef() TableRef {
	database := resolveConfigurableField(s.StreamMetadata.DestinationDatabase, s.Stream.DestinationDatabase)
	if database != "" {
		database = utils.Reformat(database)
	}
	return TableRef{
		StreamID:         s.ID(),
		Database:         database,
		Namespace:        s.Namespace(),
		DestinationTable: s.GetDestinationTable(),
	}
}

// postReadFilter is the filter the destination applies to the rows read, with destination column
// names. nil when there is none, or when the filter is a legacy one: the source pushes that one
// down to its own query.
func (s *ConfiguredStream) postReadFilter() (*FilterConfig, error) {
	filter, legacy, err := s.GetFilter()
	if err != nil {
		return nil, err
	}
	if legacy || len(filter.Conditions) == 0 {
		return nil, nil //nolint:nilnil // nil is "no filter", not a missing value
	}
	resolved := FilterConfig{LogicalOperator: filter.LogicalOperator}
	for _, condition := range filter.Conditions {
		condition.Column = s.ResolveColumnName(condition.Column)
		resolved.Conditions = append(resolved.Conditions, condition)
	}
	return &resolved, nil
}

// Validate refuses settings no destination can write: a table with normalization off that is
// partitioned on data or on a column the catalog lacks. Its layout is fixed from the catalog, so such
// a value exists only inside data and no partition can read it. The user fixes it once; a retry
// can't. Each engine checks its own settings (destination.Engine.ValidateTable).
func (t TableSettings) Validate() error {
	if !t.Raw {
		return nil
	}
	known := map[string]bool{constants.OlakeID: true, constants.OlakeTimestamp: true,
		constants.OpType: true, constants.CdcTimestamp: true}
	for _, column := range t.Columns {
		known[column.Name] = true
	}
	for _, partition := range t.Partitions {
		switch {
		case partition.Column == constants.StringifiedData:
			return fmt.Errorf("%w: stream %s: partition column %q is the data column, which holds the whole row "+
				"with normalization off; partition on another column or turn on normalization",
				constants.ErrNonRetryable, t.Table.StreamID, partition.Source)
		case partition.Column != "" && !known[partition.Column]:
			return fmt.Errorf("%w: stream %s: partition column %q is not in the catalog, and with normalization off "+
				"its value exists only inside data; re-run discover, partition on a discovered column or turn on "+
				"normalization", constants.ErrNonRetryable, t.Table.StreamID, partition.Source)
		}
	}
	return nil
}

// WrittenColumns are the columns the table starts with: the OLake columns and the selected ones.
// With normalization off, only the selected partition source columns: the rest of the row is data.
func (t TableSettings) WrittenColumns() []TableColumn {
	partitionSources := make(map[string]bool, len(t.Partitions))
	for _, partition := range t.Partitions {
		partitionSources[partition.Source] = true
	}
	var written []TableColumn
	for _, column := range t.Columns {
		switch {
		case t.Raw && column.Name == constants.StringifiedData:
			// data is the raw row itself
		case column.Olake:
			written = append(written, column)
		case column.Selected && (!t.Raw || partitionSources[column.Source]):
			written = append(written, column)
		}
	}
	return written
}

// discoveredColumns lists the schema's columns sorted by destination name. When two source columns
// resolve to one name, the source column that sorts first keeps it, as flatten does.
func discoveredColumns(schema *TypeSchema, resolve func(string) string, selected func(string) bool) []TableColumn {
	if schema == nil {
		return nil
	}
	byName := map[string]TableColumn{}
	for _, source := range schema.ColumnNames() { // sorted
		_, property := schema.GetProperty(source)
		name := resolve(source)
		if _, taken := byName[name]; taken || property == nil {
			continue
		}
		byName[name] = TableColumn{Name: name, Source: source, Type: property.DataType(),
			Olake: property.OlakeColumn, Selected: selected(name)}
	}
	return slices.SortedFunc(maps.Values(byName), func(left, right TableColumn) int {
		return strings.Compare(left.Name, right.Name)
	})
}

// partitionFields splits the regex into its {...} blocks without knowing the engine's grammar.
// Iceberg writes {column, transform}; Parquet writes {column, default, granularity} inside a path
// template. Both name the column first. Each engine checks its own arguments.
func partitionFields(regex string, resolve func(string) string) []PartitionField {
	var fields []PartitionField
	for _, block := range partitionBlock.FindAllStringSubmatch(regex, -1) {
		parts := strings.Split(block[1], ",")
		for index := range parts {
			parts[index] = strings.TrimSpace(strings.Trim(strings.TrimSpace(parts[index]), `'"`))
		}
		source := strings.Replace(parts[0], "now()", constants.OlakeTimestamp, 1)
		fields = append(fields, PartitionField{Column: resolve(source), Source: source, Args: parts[1:]})
	}
	return fields
}
