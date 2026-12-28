package iceberg

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/extensions"

	"github.com/datazip-inc/olake/constants"
	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
	"github.com/datazip-inc/olake/types"
)

// Reserved field IDs of a position-delete file's columns (Iceberg MetadataColumns
// DELETE_FILE_PATH and DELETE_FILE_POS).
const (
	positionDeleteFilePathFieldID = math.MaxInt32 - 101
	positionDeletePositionFieldID = math.MaxInt32 - 102
)

// Schema-level metadata of a published schema: the Iceberg schema ID it came with and the table's
// identifier field IDs, which a data file's iceberg.schema key records. A record built with a
// published schema keeps the pointer, so each file knows the version it is written with.
const (
	schemaIDKey      = "iceberg.schema-id"
	identifierIDsKey = "iceberg.identifier-field-ids"
)

// publishedSchema turns a table's Iceberg schema, as Java sends it (GET_OR_CREATE_TABLE with
// describe_table, EVOLVE_SCHEMA with schema_only), into the Arrow schema convert builds with: the
// table's column order (evolve appends, so a column keeps its position), a required column
// non-nullable, each field's ID in its metadata under filewriter.FieldIDKey, and the schema's
// version in the schema metadata (schemaVersion reads it back).
//
// The Iceberg → Arrow types cover every type OLake creates plus the other primitives Iceberg has,
// so a column added to the table outside OLake is written as nulls of its own type, which Iceberg
// can read. Nested types and the v3 types variant, unknown, geometry and geography are refused:
// the Parquet files OLake writes are flat.
func publishedSchema(icebergSchema *proto.IcebergSchema) (*arrow.Schema, error) {
	if icebergSchema == nil {
		return nil, errors.New("no iceberg schema")
	}
	fields := make([]arrow.Field, 0, len(icebergSchema.GetFields()))
	for _, field := range icebergSchema.GetFields() {
		if field.GetId() <= 0 {
			return nil, fmt.Errorf("column %q has no field ID in the table schema", field.GetName())
		}
		if len(field.GetFields()) > 0 {
			return nil, fmt.Errorf("column %q: nested type %q is not supported", field.GetName(), field.GetType())
		}
		arrowType, err := arrowTypeOf(field.GetType())
		if err != nil {
			return nil, fmt.Errorf("column %q: %w", field.GetName(), err)
		}
		fields = append(fields, fieldWithID(field.GetName(), arrowType, !field.GetRequired(), int(field.GetId())))
	}
	ids := make([]string, 0, len(icebergSchema.GetIdentifierFieldIds()))
	for _, id := range icebergSchema.GetIdentifierFieldIds() {
		ids = append(ids, strconv.Itoa(int(id)))
	}
	metadata := arrow.NewMetadata([]string{schemaIDKey, identifierIDsKey},
		[]string{strconv.Itoa(int(icebergSchema.GetSchemaId())), strings.Join(ids, ",")})
	return arrow.NewSchema(fields, &metadata), nil
}

// arrowTypeOf maps an Iceberg primitive type to the Arrow type it is built and written with.
func arrowTypeOf(iceType string) (arrow.DataType, error) {
	switch iceType {
	case "boolean":
		return arrow.FixedWidthTypes.Boolean, nil
	case "int":
		return arrow.PrimitiveTypes.Int32, nil
	case "long":
		return arrow.PrimitiveTypes.Int64, nil
	case "float":
		return arrow.PrimitiveTypes.Float32, nil
	case "double":
		return arrow.PrimitiveTypes.Float64, nil
	case "string":
		return arrow.BinaryTypes.String, nil
	case "binary":
		return arrow.BinaryTypes.Binary, nil
	case "timestamptz":
		return arrow.FixedWidthTypes.Timestamp_us, nil // µs, UTC: as convert builds every timestamp
	case "timestamp":
		return &arrow.TimestampType{Unit: arrow.Microsecond}, nil
	case "timestamptz_ns":
		return &arrow.TimestampType{Unit: arrow.Nanosecond, TimeZone: "UTC"}, nil
	case "timestamp_ns":
		return &arrow.TimestampType{Unit: arrow.Nanosecond}, nil
	case "date":
		return arrow.FixedWidthTypes.Date32, nil
	case "time":
		return arrow.FixedWidthTypes.Time64us, nil
	case "uuid":
		return extensions.NewUUIDType(), nil
	}
	if width, ok := types.IcebergFixedWidth(iceType); ok {
		return &arrow.FixedSizeBinaryType{ByteWidth: width}, nil
	}
	if precision, scale, ok := types.IcebergDecimalParams(iceType); ok {
		return &arrow.Decimal128Type{Precision: precision, Scale: scale}, nil
	}
	return nil, fmt.Errorf("iceberg type %q is not supported", iceType)
}

// icebergTypeOf is the reverse of arrowTypeOf: the Iceberg type name of an Arrow type, as Java's
// SchemaConvertor.icebergPrimitiveField reads it in EVOLVE_SCHEMA and as the schema JSON writes it.
func icebergTypeOf(dataType arrow.DataType) (string, error) {
	switch typed := dataType.(type) {
	case *arrow.BooleanType:
		return "boolean", nil
	case *arrow.Int32Type:
		return "int", nil
	case *arrow.Int64Type:
		return "long", nil
	case *arrow.Float32Type:
		return "float", nil
	case *arrow.Float64Type:
		return "double", nil
	case *arrow.StringType:
		return "string", nil
	case *arrow.BinaryType:
		return "binary", nil
	case *arrow.FixedSizeBinaryType:
		return fmt.Sprintf("fixed[%d]", typed.ByteWidth), nil
	case *arrow.Decimal128Type:
		// The space is Iceberg's own spelling, as types.DataType.ToIceberg writes it.
		return fmt.Sprintf("decimal(%d, %d)", typed.Precision, typed.Scale), nil
	case *arrow.Date32Type:
		return "date", nil
	case *arrow.Time64Type:
		if typed.Unit == arrow.Microsecond {
			return "time", nil
		}
	case *arrow.TimestampType:
		switch {
		case typed.Unit == arrow.Microsecond && typed.TimeZone != "":
			return "timestamptz", nil
		case typed.Unit == arrow.Microsecond:
			return "timestamp", nil
		case typed.Unit == arrow.Nanosecond && typed.TimeZone != "":
			return "timestamptz_ns", nil
		case typed.Unit == arrow.Nanosecond:
			return "timestamp_ns", nil
		}
	case *extensions.UUIDType:
		return "uuid", nil
	}
	return "", fmt.Errorf("arrow type %s has no iceberg type", dataType)
}

// schemaJSON and fieldJSON are an Iceberg schema in the JSON form Java's SchemaParser.toJson
// writes (Iceberg spec, appendix C), for the iceberg.schema key of a file's metadata.
type schemaJSON struct {
	Type               string      `json:"type"`
	SchemaID           int32       `json:"schema-id"`
	IdentifierFieldIDs []int32     `json:"identifier-field-ids,omitempty"`
	Fields             []fieldJSON `json:"fields"`
}

type fieldJSON struct {
	ID       int    `json:"id"`
	Name     string `json:"name"`
	Required bool   `json:"required"`
	Type     string `json:"type"`
}

// icebergSchemaJSON is the reverse of publishedSchema: the Iceberg schema JSON of an Arrow
// schema whose fields all carry IDs, with the table's identifier field IDs that schema holds.
func icebergSchemaJSON(schema *arrow.Schema, schemaID int32, identifierIDs []int32) (string, error) {
	encoded := schemaJSON{Type: "struct", SchemaID: schemaID, Fields: make([]fieldJSON, 0, schema.NumFields())}
	ids := make(map[int32]bool, schema.NumFields())
	for _, field := range schema.Fields() {
		id, ok := fieldID(field)
		if !ok {
			return "", fmt.Errorf("column %q has no field ID", field.Name)
		}
		icebergType, err := icebergTypeOf(field.Type)
		if err != nil {
			return "", fmt.Errorf("column %q: %w", field.Name, err)
		}
		ids[int32(id)] = true // #nosec G115 -- fieldID parses the ID as a 32-bit number
		encoded.Fields = append(encoded.Fields, fieldJSON{ID: id, Name: field.Name, Required: !field.Nullable, Type: icebergType})
	}
	for _, id := range identifierIDs {
		if ids[id] {
			encoded.IdentifierFieldIDs = append(encoded.IdentifierFieldIDs, id)
		}
	}
	schemaText, err := json.Marshal(encoded)
	if err != nil {
		return "", fmt.Errorf("failed to write iceberg schema JSON: %w", err)
	}
	return string(schemaText), nil
}

// schemaVersion reads publishedSchema's metadata back; a schema without it is version 0 with no
// identifier fields.
func schemaVersion(schema *arrow.Schema) (schemaID int32, identifierIDs []int32) {
	metadata := schema.Metadata()
	if value, ok := metadata.GetValue(schemaIDKey); ok {
		if id, err := strconv.ParseInt(value, 10, 32); err == nil {
			schemaID = int32(id)
		}
	}
	if value, ok := metadata.GetValue(identifierIDsKey); ok && value != "" {
		for _, idText := range strings.Split(value, ",") {
			if id, err := strconv.ParseInt(idText, 10, 32); err == nil {
				identifierIDs = append(identifierIDs, int32(id))
			}
		}
	}
	return schemaID, identifierIDs
}

// dataKeyValue is a data file's key-value metadata: iceberg.schema, the schema the file is written
// with.
func dataKeyValue(schema *arrow.Schema) (map[string]string, error) {
	schemaID, identifierIDs := schemaVersion(schema)
	schemaText, err := icebergSchemaJSON(schema, schemaID, identifierIDs)
	if err != nil {
		return nil, err
	}
	return map[string]string{"iceberg.schema": schemaText}, nil
}

// fieldID reads a field's Iceberg field ID from its metadata.
func fieldID(field arrow.Field) (int, bool) {
	idText, ok := field.Metadata.GetValue(filewriter.FieldIDKey)
	if !ok {
		return 0, false
	}
	id, err := strconv.ParseInt(idText, 10, 32)
	if err != nil || id <= 0 {
		return 0, false
	}
	return int(id), true
}

// fieldWithID builds a field that carries its Iceberg field ID.
func fieldWithID(name string, dataType arrow.DataType, nullable bool, id int) arrow.Field {
	return arrow.Field{
		Name:     name,
		Type:     dataType,
		Nullable: nullable,
		Metadata: arrow.NewMetadata([]string{filewriter.FieldIDKey}, []string{strconv.Itoa(id)}),
	}
}

// icebergSchemaChanges is what the table needs to take a batch's columns: destination.SchemaChanges, the type
// rule every engine shares, then Iceberg's own check that it may widen each column: int → long,
// float → double, decimal(P,S) → decimal(P',S) with P' > P (the spec's promotions). Rechecked by
// evolveSchema under the Table's lock.
func icebergSchemaChanges(current *arrow.Schema, columns []arrow.Field) ([]arrow.Field, error) {
	for _, column := range columns {
		// A source key "" becomes an empty name (utils.Reformat), which no column may have.
		if column.Name == "" {
			return nil, errors.New("a source column has no name, which Iceberg can't store: name it in the source")
		}
	}
	columnChanges, err := destination.SchemaChanges(current, columns)
	if err != nil {
		return nil, err
	}
	for _, change := range columnChanges {
		if indexes := current.FieldIndices(change.Name); len(indexes) > 0 && !promotes(current.Field(indexes[0]).Type, change.Type) {
			return nil, fmt.Errorf("column %q: table type %s can't take %s", change.Name, current.Field(indexes[0]).Type, change.Type)
		}
	}
	return columnChanges, nil
}

// promotes reports whether Iceberg widens a column of type fromType to type toType.
func promotes(fromType, toType arrow.DataType) bool {
	switch typedFrom := fromType.(type) {
	case *arrow.Int32Type:
		return toType.ID() == arrow.INT64
	case *arrow.Float32Type:
		return toType.ID() == arrow.FLOAT64
	case *arrow.Decimal128Type:
		toDecimal, ok := toType.(*arrow.Decimal128Type)
		return ok && toDecimal.Scale == typedFrom.Scale && toDecimal.Precision > typedFrom.Precision
	}
	return false
}

// positionDeleteSchema is the schema of a position-delete file: Iceberg's file_path and pos with
// their reserved field IDs.
var positionDeleteSchema = arrow.NewSchema([]arrow.Field{
	fieldWithID("file_path", arrow.BinaryTypes.String, false, positionDeleteFilePathFieldID),
	fieldWithID("pos", arrow.PrimitiveTypes.Int64, false, positionDeletePositionFieldID),
}, nil)

// equalityDeleteSchema is the schema of an equality-delete file: _olake_id alone, with the table's
// field ID for it.
func equalityDeleteSchema(table *arrow.Schema) (*arrow.Schema, error) {
	indices := table.FieldIndices(constants.OlakeID)
	if len(indices) == 0 {
		return nil, fmt.Errorf("%s not found in the table schema", constants.OlakeID)
	}
	id, ok := fieldID(table.Field(indices[0]))
	if !ok {
		return nil, fmt.Errorf("%s has no field ID in the table schema", constants.OlakeID)
	}
	return arrow.NewSchema([]arrow.Field{fieldWithID(constants.OlakeID, arrow.BinaryTypes.String, false, id)}, nil), nil
}
