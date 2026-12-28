package iceberg

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/big"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/compute"
	"github.com/apache/arrow-go/v18/arrow/decimal128"
	"github.com/apache/arrow-go/v18/arrow/extensions"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/destination/iceberg/proto"
	"github.com/datazip-inc/olake/destination/internal/filewriter"
)

// newCheckedAllocator is an allocator that fails the test if anything taken from it is still held when the
// test ends.
func newCheckedAllocator(t *testing.T) *memory.CheckedAllocator {
	t.Helper()
	allocator := memory.NewCheckedAllocator(memory.DefaultAllocator)
	t.Cleanup(func() { allocator.AssertSize(t, 0) })
	return allocator
}

// iceType is the Arrow type the engine uses for an Iceberg type.
func iceType(t testing.TB, name string) arrow.DataType {
	t.Helper()
	dataType, err := arrowTypeOf(name)
	require.NoError(t, err)
	return dataType
}

// buildColumn builds an array of type dataType; nil appends a null. A timestamp or date takes a
// time.Time (or its raw arrow.Timestamp / arrow.Date32), a time a time.Duration since midnight, a
// decimal and a uuid their text.
func buildColumn(t testing.TB, allocator memory.Allocator, dataType arrow.DataType, values ...any) arrow.Array {
	t.Helper()
	builder := array.NewBuilder(allocator, dataType)
	defer builder.Release()
	for _, value := range values {
		if value == nil {
			builder.AppendNull()
			continue
		}
		switch typedBuilder := builder.(type) {
		case *array.BooleanBuilder:
			typedBuilder.Append(value.(bool))
		case *array.Int32Builder:
			typedBuilder.Append(value.(int32))
		case *array.Int64Builder:
			typedBuilder.Append(value.(int64))
		case *array.Float32Builder:
			typedBuilder.Append(value.(float32))
		case *array.Float64Builder:
			typedBuilder.Append(value.(float64))
		case *array.StringBuilder:
			typedBuilder.Append(value.(string))
		case *array.BinaryBuilder:
			typedBuilder.Append(value.([]byte))
		case *array.FixedSizeBinaryBuilder:
			typedBuilder.Append(value.([]byte))
		case *array.Decimal128Builder:
			decimalType := dataType.(*arrow.Decimal128Type)
			decimalValue, err := decimal128.FromString(value.(string), decimalType.Precision, decimalType.Scale)
			require.NoError(t, err)
			typedBuilder.Append(decimalValue)
		case *array.Date32Builder:
			if raw, ok := value.(arrow.Date32); ok {
				typedBuilder.Append(raw)
				continue
			}
			typedBuilder.Append(arrow.Date32FromTime(value.(time.Time)))
		case *array.Time64Builder:
			typedBuilder.Append(arrow.Time64(value.(time.Duration).Microseconds()))
		case *array.TimestampBuilder:
			if raw, ok := value.(arrow.Timestamp); ok {
				typedBuilder.Append(raw)
				continue
			}
			timestamp, err := arrow.TimestampFromTime(value.(time.Time), dataType.(*arrow.TimestampType).Unit)
			require.NoError(t, err)
			typedBuilder.Append(timestamp)
		case *extensions.UUIDBuilder:
			require.NoError(t, typedBuilder.AppendValueFromString(value.(string)))
		default:
			t.Fatalf("no test builder for %s", dataType)
		}
	}
	return builder.NewArray()
}

// transformed is one row of a transform's result: the partition value the commit sends and the
// path text before escaping.
type transformed struct {
	value any
	human string
}

func (r transformed) String() string { return fmt.Sprintf("%#v %q", r.value, r.human) }

// runTransform applies a transform to a column built from values and reads back every row.
func runTransform(t *testing.T, transform string, dataType arrow.DataType, values ...any) ([]transformed, error) {
	t.Helper()
	allocator := newCheckedAllocator(t)
	column := buildColumn(t, allocator, dataType, values...)
	defer column.Release()
	kind, argument, err := parseTransform(transform)
	require.NoError(t, err)
	field := partitionField{column: "c", kind: kind, argument: argument}
	result, err := field.apply(allocator, column)
	if err != nil {
		return nil, err
	}
	defer result.Release()
	require.Equal(t, column.Len(), result.Len())
	rows := make([]transformed, result.Len())
	for row := range rows {
		rows[row] = transformed{value: partitionValue(result, row), human: humanValue(&field, result, row)}
	}
	return rows, nil
}

func mustTransform(t *testing.T, transform string, dataType arrow.DataType, values ...any) []transformed {
	t.Helper()
	rows, err := runTransform(t, transform, dataType, values...)
	require.NoError(t, err)
	return rows
}

var nullRow = transformed{value: nil, human: nullPath}

func TestParseTransform(t *testing.T) {
	valid := []struct {
		input    string
		kind     transformKind
		argument int
	}{
		{"identity", transformIdentity, 0},
		{"IDENTITY", transformIdentity, 0},
		{" day ", transformDay, 0},
		{"year", transformYear, 0},
		{"Month", transformMonth, 0},
		{"hour", transformHour, 0},
		{"void", transformVoid, 0},
		{"bucket[16]", transformBucket, 16},
		{"Bucket[1]", transformBucket, 1},
		{"bucket[2147483647]", transformBucket, math.MaxInt32},
		{"truncate[10]", transformTruncate, 10},
	}
	for _, testCase := range valid {
		kind, argument, err := parseTransform(testCase.input)
		require.NoError(t, err, testCase.input)
		assert.Equal(t, testCase.kind, kind, testCase.input)
		assert.Equal(t, testCase.argument, argument, testCase.input)
	}
	invalid := []string{
		"", "foo", "bucket", "bucket[]", "bucket[x]", "bucket[0]", "bucket[-1]", "bucket[16",
		"bucket[2147483648]", "bucket[99999999999999999999]", "truncate", "truncate[0]", "day[3]",
		"identity[1]", "void[2]", "bucket[16][2]", "bucket(16)",
	}
	for _, input := range invalid {
		_, _, err := parseTransform(input)
		assert.Error(t, err, "%q", input)
	}
}

// partitionSourceTypes are the Iceberg types the engine reads, with a sample value each.
var partitionSourceTypes = []struct {
	name   string
	sample any
}{
	{"boolean", true},
	{"int", int32(-7)},
	{"long", int64(-7)},
	{"float", float32(1.5)},
	{"double", 2.5},
	{"string", "iceberg"},
	{"binary", []byte{0, 1, 2, 3}},
	{"fixed[4]", []byte{0, 1, 2, 3}},
	{"decimal(10, 2)", "-14.20"},
	{"date", time.Date(1969, 12, 31, 0, 0, 0, 0, time.UTC)},
	{"time", 22*time.Hour + 31*time.Minute + 8*time.Second},
	{"timestamp", time.Date(1969, 12, 31, 23, 0, 0, 1000, time.UTC)},
	{"timestamptz", time.Date(1969, 12, 31, 23, 0, 0, 1000, time.UTC)},
	{"timestamp_ns", time.Date(1969, 12, 31, 23, 0, 0, 1, time.UTC)},
	{"timestamptz_ns", time.Date(1969, 12, 31, 23, 0, 0, 1, time.UTC)},
	{"uuid", "f79c3e09-677c-4bbd-a479-3f349cb785e7"},
}

// TestCheckSource checks which source types each transform takes, per the Iceberg spec's
// "Partition Transforms" table (identity on uuid refused: the commit carries no uuid value), and
// that every pair it allows runs.
func TestCheckSource(t *testing.T) {
	timestamps := []string{"timestamp", "timestamptz", "timestamp_ns", "timestamptz_ns"}
	var all, notUUID []string
	for _, sourceType := range partitionSourceTypes {
		all = append(all, sourceType.name)
		if sourceType.name != "uuid" {
			notUUID = append(notUUID, sourceType.name)
		}
	}
	allows := map[string][]string{
		"identity":    notUUID,
		"year":        append(slices.Clone(timestamps), "date"),
		"month":       append(slices.Clone(timestamps), "date"),
		"day":         append(slices.Clone(timestamps), "date"),
		"hour":        timestamps,
		"bucket[16]":  append(slices.Clone(timestamps), "int", "long", "decimal(10, 2)", "date", "time", "string", "uuid", "fixed[4]", "binary"),
		"truncate[4]": {"int", "long", "decimal(10, 2)", "string", "binary"},
		"void":        all,
	}
	for transform, allowed := range allows {
		kind, _, err := parseTransform(transform)
		require.NoError(t, err)
		for _, source := range partitionSourceTypes {
			t.Run(transform+"/"+source.name, func(t *testing.T) {
				want := slices.Contains(allowed, source.name)
				err := checkSource(kind, iceType(t, source.name))
				if !want {
					assert.Error(t, err)
					return
				}
				require.NoError(t, err)
				if kind == transformVoid {
					return
				}
				rows, err := runTransform(t, transform, iceType(t, source.name), source.sample, nil)
				require.NoError(t, err)
				assert.NotNil(t, rows[0].value)
				assert.Equal(t, nullRow, rows[1])
			})
		}
	}
	// Arrow types Iceberg doesn't have take no transform but void.
	for _, dataType := range []arrow.DataType{
		arrow.PrimitiveTypes.Int8, arrow.BinaryTypes.LargeString, arrow.FixedWidthTypes.Time64ns,
		arrow.FixedWidthTypes.Timestamp_s, arrow.FixedWidthTypes.Timestamp_ms, arrow.FixedWidthTypes.Date64,
	} {
		for kind := transformIdentity; kind < transformVoid; kind++ {
			assert.Error(t, checkSource(kind, dataType), "transform %d on %s", kind, dataType)
		}
		assert.NoError(t, checkSource(transformVoid, dataType))
	}
}

// TestBucketSpecHashes checks the hash of every type against the Iceberg spec's appendix B test
// values, and that bucket[2147483647] keeps the hash with its sign bit dropped.
func TestBucketSpecHashes(t *testing.T) {
	pacific := time.FixedZone("-08:00", -8*3600)
	instant := time.Date(2017, 11, 16, 22, 31, 8, 0, time.UTC)
	vectors := []struct {
		typeName string
		value    any
		hash     int32
	}{
		{"int", int32(34), 2017239379},
		{"long", int64(34), 2017239379},
		{"decimal(9, 2)", "14.20", -500754589},
		{"date", time.Date(2017, 11, 16, 0, 0, 0, 0, time.UTC), -653330422},
		{"time", 22*time.Hour + 31*time.Minute + 8*time.Second, -662762989},
		{"timestamp", instant, -2047944441},
		{"timestamp", instant.Add(time.Microsecond), -1207196810},
		{"timestamptz", time.Date(2017, 11, 16, 14, 31, 8, 0, pacific), -2047944441},
		{"timestamptz", time.Date(2017, 11, 16, 14, 31, 8, 1000, pacific), -1207196810},
		{"timestamp_ns", instant, -2047944441},
		{"timestamp_ns", instant.Add(1001 * time.Nanosecond), -1207196810},
		{"timestamptz_ns", time.Date(2017, 11, 16, 14, 31, 8, 0, pacific), -2047944441},
		{"timestamptz_ns", time.Date(2017, 11, 16, 14, 31, 8, 1001, pacific), -1207196810},
		{"string", "iceberg", 1210000089},
		{"uuid", "f79c3e09-677c-4bbd-a479-3f349cb785e7", 1488055340},
		{"fixed[4]", []byte{0, 1, 2, 3}, -188683207},
		{"binary", []byte{0, 1, 2, 3}, -188683207},
	}
	for _, vector := range vectors {
		t.Run(fmt.Sprintf("%s/%v", vector.typeName, vector.value), func(t *testing.T) {
			allocator := newCheckedAllocator(t)
			column := buildColumn(t, allocator, iceType(t, vector.typeName), vector.value)
			defer column.Release()
			hash, err := bucketHasher(column)
			require.NoError(t, err)
			assert.Equal(t, vector.hash, int32(hash(0))) // #nosec G115 -- the spec prints the hash as a signed int

			rows := mustTransform(t, "bucket[2147483647]", iceType(t, vector.typeName), vector.value, nil)
			masked := int32(uint32(vector.hash) & math.MaxInt32) // #nosec G115 -- below 2^31
			assert.Equal(t, []transformed{{masked, fmt.Sprint(masked)}, nullRow}, rows)
		})
	}
}

// TestBucketTransform checks bucket values (every want matches iceberg-go v0.7.0) and the spec's
// rules that hold across types.
func TestBucketTransform(t *testing.T) {
	cases := []struct {
		name     string
		typeName string
		value    any
		buckets  int
		want     int32
	}{
		{"binary hashes the spec test vector", "binary", []byte{0, 1, 2, 3}, 16, 9},
		{"fixed hashes the same bytes as binary", "fixed[4]", []byte{0, 1, 2, 3}, 16, 9},
		{"fixed[16] value of the mysql fixture", "fixed[16]",
			[]byte{0x12, 0x3e, 0x45, 0x67, 0xe8, 0x9b, 0x12, 0xd3, 0xa4, 0x56, 0x42, 0x66, 0x14, 0x17, 0x40, 0x00}, 4, 2},
		{"variable-length binary", "binary", []byte{0x00, 0xff, 0x10, 0xfe}, 7, 4},
		{"empty binary", "binary", []byte{}, 16, 0},
		{"text bytes", "binary", []byte("olake"), 100, 92},
		{"largest bucket count", "fixed[16]", bytes.Repeat([]byte{0xff}, 16), math.MaxInt32, 1696150638},
		{"bucket takes the hash modulo the bucket count", "int", int32(34), 16, 3},
		{"bucket timestamptz hashes as spec", "timestamptz", time.Date(2017, 11, 16, 22, 31, 8, 0, time.UTC), math.MaxInt32, 99539207},
		{"bucket binary hashes as spec", "binary", []byte{0, 1, 2, 3}, math.MaxInt32, 1958800441},
		{"bucket decimal hashes the unscaled bytes as spec", "decimal(9, 2)", "14.20", math.MaxInt32, 1646729059},
		{"one bucket", "string", "anything", 1, 0},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			rows := mustTransform(t, fmt.Sprintf("bucket[%d]", testCase.buckets), iceType(t, testCase.typeName), testCase.value)
			assert.Equal(t, []transformed{{testCase.want, fmt.Sprint(testCase.want)}}, rows)
		})
	}

	sameBucket := func(t *testing.T, first, second []transformed) {
		t.Helper()
		require.Equal(t, len(first), len(second))
		assert.Equal(t, first, second)
	}
	t.Run("an int hashes as the long it widens to", func(t *testing.T) {
		ints := []any{int32(0), int32(1), int32(-1), int32(34), int32(math.MinInt32), int32(math.MaxInt32)}
		longs := []any{int64(0), int64(1), int64(-1), int64(34), int64(math.MinInt32), int64(math.MaxInt32)}
		sameBucket(t, mustTransform(t, "bucket[1000]", iceType(t, "int"), ints...),
			mustTransform(t, "bucket[1000]", iceType(t, "long"), longs...))
	})
	t.Run("a decimal hashes its unscaled value, not its scale", func(t *testing.T) {
		sameBucket(t, mustTransform(t, "bucket[1000]", iceType(t, "decimal(9, 2)"), "14.20", "-0.01", "0.00"),
			mustTransform(t, "bucket[1000]", iceType(t, "decimal(38, 0)"), "1420", "-1", "0"))
	})
	t.Run("a nanosecond timestamp hashes as its floor microsecond", func(t *testing.T) {
		nanos := []any{arrow.Timestamp(-1), arrow.Timestamp(-1000), arrow.Timestamp(-1001), arrow.Timestamp(999), arrow.Timestamp(math.MinInt64)}
		micros := []any{arrow.Timestamp(-1), arrow.Timestamp(-1), arrow.Timestamp(-2), arrow.Timestamp(0), arrow.Timestamp(floorDiv(math.MinInt64, 1000))}
		sameBucket(t, mustTransform(t, "bucket[1000]", iceType(t, "timestamptz_ns"), nanos...),
			mustTransform(t, "bucket[1000]", iceType(t, "timestamptz"), micros...))
		sameBucket(t, mustTransform(t, "bucket[1000]", iceType(t, "timestamp_ns"), nanos...),
			mustTransform(t, "bucket[1000]", iceType(t, "timestamp"), micros...))
	})
	t.Run("a date hashes as the long of its day", func(t *testing.T) {
		sameBucket(t, mustTransform(t, "bucket[1000]", iceType(t, "date"), arrow.Date32(-1), arrow.Date32(17486)),
			mustTransform(t, "bucket[1000]", iceType(t, "long"), int64(-1), int64(17486)))
	})
	t.Run("null stays null", func(t *testing.T) {
		for _, source := range partitionSourceTypes {
			if checkSource(transformBucket, iceType(t, source.name)) != nil {
				continue
			}
			assert.Equal(t, []transformed{nullRow, nullRow}, mustTransform(t, "bucket[8]", iceType(t, source.name), nil, nil), source.name)
		}
	})
	t.Run("a type with no hash", func(t *testing.T) {
		for _, typeName := range []string{"boolean", "float", "double"} {
			_, err := runTransform(t, "bucket[8]", iceType(t, typeName), nil)
			assert.Error(t, err, typeName)
		}
	})
}

// TestMinBigEndian checks the bytes a decimal bucket hashes against java's BigInteger.toByteArray.
func TestMinBigEndian(t *testing.T) {
	cases := []struct {
		value string
		want  []byte
	}{
		{"0", []byte{0x00}},
		{"1", []byte{0x01}},
		{"127", []byte{0x7f}},
		{"128", []byte{0x00, 0x80}},
		{"255", []byte{0x00, 0xff}},
		{"256", []byte{0x01, 0x00}},
		{"1420", []byte{0x05, 0x8c}},
		{"-1", []byte{0xff}},
		{"-128", []byte{0x80}},
		{"-129", []byte{0xff, 0x7f}},
		{"-256", []byte{0xff, 0x00}},
		{"-32768", []byte{0x80, 0x00}},
		{"-32769", []byte{0xff, 0x7f, 0xff}},
		{"18446744073709551615", []byte{0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}},
		{"-18446744073709551616", []byte{0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
	}
	for _, testCase := range cases {
		number, err := decimal128.FromString(testCase.value, 38, 0)
		require.NoError(t, err)
		assert.Equal(t, testCase.want, minBigEndian(number), testCase.value)
	}
	// Against math/big for values across the whole decimal128 range.
	random := rand.New(rand.NewPCG(7, 7)) // #nosec G404 -- a seeded generator: the test repeats exactly
	for range 2000 {
		number := decimal128.New(int64(random.Uint64()), random.Uint64()) // #nosec G115 -- random bits
		assert.Equal(t, javaToByteArray(number.BigInt()), minBigEndian(number), number.BigInt().String())
	}
}

// javaToByteArray is BigInteger.toByteArray: the fewest two's complement big endian bytes.
func javaToByteArray(value *big.Int) []byte {
	byteCount := value.BitLen()/8 + 1
	if value.Sign() < 0 {
		// Two's complement of a negative value in byteCount bytes: 2^(8*byteCount) + value, trimmed while the sign holds.
		byteCount = new(big.Int).Not(value).BitLen()/8 + 1
		modulus := new(big.Int).Lsh(big.NewInt(1), uint(8*byteCount)) // #nosec G115 -- byteCount is at most 17
		magnitude := new(big.Int).Add(modulus, value).Bytes()
		return append(bytes.Repeat([]byte{0xff}, byteCount-len(magnitude)), magnitude...)
	}
	magnitude := value.Bytes()
	return append(make([]byte, byteCount-len(magnitude)), magnitude...)
}

func TestTruncateTransform(t *testing.T) {
	cases := []struct {
		name      string
		typeName  string
		transform string
		value     any
		want      transformed
	}{
		{"int", "int", "truncate[10]", int32(1), transformed{int32(0), "0"}},
		{"int floors a negative value", "int", "truncate[10]", int32(-1), transformed{int32(-10), "-10"}},
		{"int at a multiple", "int", "truncate[10]", int32(-10), transformed{int32(-10), "-10"}},
		{"int zero", "int", "truncate[10]", int32(0), transformed{int32(0), "0"}},
		{"int -15", "int", "truncate[10]", int32(-15), transformed{int32(-20), "-20"}},
		{"int largest", "int", "truncate[10]", int32(math.MaxInt32), transformed{int32(2147483640), "2147483640"}},
		{"int width one", "int", "truncate[1]", int32(-7), transformed{int32(-7), "-7"}},
		{"long", "long", "truncate[10]", int64(15), transformed{int64(10), "10"}},
		{"long floors a negative value", "long", "truncate[10]", int64(-1), transformed{int64(-10), "-10"}},
		{"long largest", "long", "truncate[10]", int64(math.MaxInt64), transformed{int64(9223372036854775800), "9223372036854775800"}},
		{"decimal floors the unscaled value", "decimal(9, 2)", "truncate[50]", "10.65", transformed{decimalText("10.50"), "10.50"}},
		{"decimal floors a negative value", "decimal(9, 2)", "truncate[50]", "-0.05", transformed{decimalText("-0.50"), "-0.50"}},
		{"decimal zero", "decimal(9, 2)", "truncate[50]", "0", transformed{decimalText("0.00"), "0.00"}},
		{"decimal at a multiple", "decimal(9, 2)", "truncate[10]", "-12.30", transformed{decimalText("-12.30"), "-12.30"}},
		{"decimal negative", "decimal(9, 2)", "truncate[10]", "-12.34", transformed{decimalText("-12.40"), "-12.40"}},
		{"decimal grows a digit", "decimal(3, 0)", "truncate[10]", "-999", transformed{decimalText("-1000"), "-1000"}},
		{"decimal widest", "decimal(38, 10)", "truncate[3]", "9999999999999999999999999999.9999999999",
			transformed{decimalText("9999999999999999999999999999.9999999999"), "9999999999999999999999999999.9999999999"}},
		{"string keeps the first code points", "string", "truncate[3]", "iceberg", transformed{"ice", "ice"}},
		{"string shorter than the width", "string", "truncate[3]", "ic", transformed{"ic", "ic"}},
		{"empty string", "string", "truncate[3]", "", transformed{"", ""}},
		{"two-byte code points", "string", "truncate[2]", "héllo", transformed{"hé", "hé"}},
		{"three-byte code points", "string", "truncate[3]", "日本語テキスト", transformed{"日本語", "日本語"}},
		{"four-byte code points", "string", "truncate[2]", "😀😃😄😁", transformed{"😀😃", "😀😃"}},
		{"combining marks are code points of their own", "string", "truncate[2]", "é́x", transformed{"é", "é"}},
		{"invalid utf-8 counts a byte as a code point", "string", "truncate[3]", "\xff\xfeabc", transformed{"\xff\xfea", "\xff\xfea"}},
		{"binary longer than the width keeps its first bytes", "binary", "truncate[3]", []byte{0, 1, 2, 3, 4}, transformed{[]byte{0, 1, 2}, "AAEC"}},
		{"binary shorter than the width stays whole", "binary", "truncate[4]", []byte{0xde, 0xad}, transformed{[]byte{0xde, 0xad}, "3q0="}},
		{"binary as long as the width stays whole", "binary", "truncate[4]", []byte{0x00, 0xff, 0x10, 0xfe}, transformed{[]byte{0x00, 0xff, 0x10, 0xfe}, "AP8Q/g=="}},
		{"bytes that are not utf-8 are cut by byte, not by rune", "binary", "truncate[2]", []byte{0xff, 0xfe, 0xfd}, transformed{[]byte{0xff, 0xfe}, "//4="}},
		{"multi-byte text in binary is cut by byte", "binary", "truncate[2]", []byte("日本"), transformed{[]byte{0xe6, 0x97}, "5pc="}},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			rows := mustTransform(t, testCase.transform, iceType(t, testCase.typeName), testCase.value, nil)
			assert.Equal(t, []transformed{testCase.want, nullRow}, rows)
		})
	}
	t.Run("a truncated decimal keeps its scale", func(t *testing.T) {
		allocator := newCheckedAllocator(t)
		column := buildColumn(t, allocator, iceType(t, "decimal(3, 1)"), "-99.9")
		defer column.Release()
		result, err := truncateTransform(allocator, column, 10)
		require.NoError(t, err)
		defer result.Release()
		assert.Equal(t, &arrow.Decimal128Type{Precision: 38, Scale: 1}, result.DataType())
		assert.Equal(t, "-100.0", humanValue(&partitionField{kind: transformTruncate}, result, 0))
	})
	t.Run("a type with no truncate", func(t *testing.T) {
		for _, typeName := range []string{"boolean", "float", "double", "fixed[4]", "date", "timestamptz", "uuid"} {
			_, err := runTransform(t, "truncate[2]", iceType(t, typeName), nil)
			assert.Error(t, err, typeName)
		}
	})
}

// TestTruncateDecimalMatchesBigInt checks decimal truncate against the spec's formula in math/big
// over random unscaled values of every size.
func TestTruncateDecimalMatchesBigInt(t *testing.T) {
	allocator := newCheckedAllocator(t)
	random := rand.New(rand.NewPCG(11, 3)) // #nosec G404 -- a seeded generator: the test repeats exactly
	dataType := &arrow.Decimal128Type{Precision: 38, Scale: 4}
	builder := array.NewDecimal128Builder(allocator, dataType)
	defer builder.Release()
	limit := new(big.Int).Exp(big.NewInt(10), big.NewInt(37), nil) // leaves room for the result's extra digit
	var values []*big.Int
	for range 3000 {
		value := new(big.Int).Lsh(new(big.Int).SetUint64(random.Uint64()), 64)
		value.Or(value, new(big.Int).SetUint64(random.Uint64())).Mod(value, limit)
		value.Rsh(value, uint(random.IntN(120))) // #nosec G115 -- a shift below 120
		if random.IntN(2) == 0 {
			value.Neg(value)
		}
		values = append(values, value)
		builder.Append(decimal128.FromBigInt(value))
	}
	column := builder.NewArray()
	defer column.Release()
	for _, width := range []int{1, 2, 3, 7, 10, 50, 1000, 999983, math.MaxInt32} {
		result, err := truncateTransform(allocator, column, width)
		require.NoError(t, err)
		got := result.(*array.Decimal128)
		bigWidth := big.NewInt(int64(width))
		for row, value := range values {
			// value - (((value % width) + width) % width), with Java's remainder (sign of the dividend)
			remainder := new(big.Int).Rem(value, bigWidth)
			remainder.Add(remainder, bigWidth).Rem(remainder, bigWidth)
			want := new(big.Int).Sub(value, remainder)
			require.Equal(t, want.String(), got.Value(row).BigInt().String(), "%s truncate[%d]", value, width)
		}
		result.Release()
	}
}

func TestTruncateString(t *testing.T) {
	for _, testCase := range []struct {
		input string
		width int
		want  string
	}{
		{"", 1, ""}, {"a", 1, "a"}, {"ab", 1, "a"}, {"日本", 1, "日"}, {"日本", 5, "日本"},
		{"ab\xe6\x97", 3, "ab\xe6"}, {"\xe6\x97\xa5x", 1, "日"}, {"😀x", 1, "😀"},
	} {
		assert.Equal(t, testCase.want, truncateString(testCase.input, testCase.width), "%q[%d]", testCase.input, testCase.width)
	}
}

// timeCase is an instant with its expected year, month, day and hour ordinals and path texts.
type timeCase struct {
	instant  time.Time
	ordinals [4]int32  // year, month, day, hour
	paths    [4]string // year, month, day, hour
}

var timeTransformNames = [4]string{"year", "month", "day", "hour"}

// timeCases are worked out with Python's datetime, independently of the code under test. Before
// 1970 every ordinal is a floor division, as Iceberg Java's DateTimeUtil computes it.
var timeCases = []timeCase{
	{time.Date(2017, 11, 16, 22, 31, 8, 0, time.UTC), [4]int32{47, 574, 17486, 419686},
		[4]string{"2017", "2017-11", "2017-11-16", "2017-11-16-22"}},
	{time.Date(1970, 1, 1, 0, 0, 0, 0, time.UTC), [4]int32{0, 0, 0, 0},
		[4]string{"1970", "1970-01", "1970-01-01", "1970-01-01-00"}},
	{time.Date(1969, 12, 31, 23, 59, 59, 999999000, time.UTC), [4]int32{-1, -1, -1, -1},
		[4]string{"1969", "1969-12", "1969-12-31", "1969-12-31-23"}},
	{time.Date(1969, 12, 31, 12, 0, 0, 0, time.UTC), [4]int32{-1, -1, -1, -12},
		[4]string{"1969", "1969-12", "1969-12-31", "1969-12-31-12"}},
	{time.Date(1969, 1, 1, 0, 0, 0, 0, time.UTC), [4]int32{-1, -12, -365, -8760},
		[4]string{"1969", "1969-01", "1969-01-01", "1969-01-01-00"}},
	{time.Date(1968, 12, 31, 23, 59, 59, 999999000, time.UTC), [4]int32{-2, -13, -366, -8761},
		[4]string{"1968", "1968-12", "1968-12-31", "1968-12-31-23"}},
	{time.Date(1900, 3, 1, 5, 0, 0, 0, time.UTC), [4]int32{-70, -838, -25508, -612187},
		[4]string{"1900", "1900-03", "1900-03-01", "1900-03-01-05"}},
	{time.Date(2000, 2, 29, 23, 0, 0, 0, time.UTC), [4]int32{30, 361, 11016, 264407},
		[4]string{"2000", "2000-02", "2000-02-29", "2000-02-29-23"}},
	// The zero time.Time: the stored value is 0001-01-01, and so is its partition (not null).
	{time.Time{}, [4]int32{-1969, -23628, -719162, -17259888},
		[4]string{"1", "0001-01", "0001-01-01", "0001-01-01-00"}},
	{time.Date(9999, 12, 31, 23, 59, 59, 999999000, time.UTC), [4]int32{8029, 96359, 2932896, 70389527},
		[4]string{"9999", "9999-12", "9999-12-31", "9999-12-31-23"}},
	// The nanosecond range ends.
	{time.Unix(0, math.MinInt64).UTC(), [4]int32{-293, -3508, -106752, -2562048},
		[4]string{"1677", "1677-09", "1677-09-21", "1677-09-21-00"}},
	{time.Unix(0, math.MaxInt64).UTC(), [4]int32{292, 3507, 106751, 2562047},
		[4]string{"2262", "2262-04", "2262-04-11", "2262-04-11-23"}},
}

func TestTimeTransforms(t *testing.T) {
	for _, testCase := range timeCases {
		for transformIndex, name := range timeTransformNames {
			want := transformed{testCase.ordinals[transformIndex], testCase.paths[transformIndex]}
			for _, typeName := range []string{"timestamptz", "timestamp", "timestamptz_ns", "timestamp_ns", "date"} {
				if typeName == "date" && name == "hour" {
					continue
				}
				if strings.HasSuffix(typeName, "_ns") {
					if _, err := arrow.TimestampFromTime(testCase.instant, arrow.Nanosecond); err != nil {
						continue // outside the nanosecond range
					}
				}
				t.Run(fmt.Sprintf("%s/%s/%s", testCase.instant.Format(time.RFC3339Nano), name, typeName), func(t *testing.T) {
					rows := mustTransform(t, name, iceType(t, typeName), testCase.instant, nil, testCase.instant)
					assert.Equal(t, []transformed{want, nullRow, want}, rows)
				})
			}
		}
	}
}

// TestTimeTransformsNanoseconds checks the floor at a nanosecond before 1970.
func TestTimeTransformsNanoseconds(t *testing.T) {
	for _, typeName := range []string{"timestamptz_ns", "timestamp_ns"} {
		for transformIndex, name := range timeTransformNames {
			rows := mustTransform(t, name, iceType(t, typeName), arrow.Timestamp(-1), arrow.Timestamp(0), arrow.Timestamp(1))
			assert.Equal(t, []any{int32(-1), int32(0), int32(0)}, []any{rows[0].value, rows[1].value, rows[2].value}, "%s %s", typeName, timeTransformNames[transformIndex])
		}
	}
}

// TestTimeTransformsExtremes checks the ends of the int64 microsecond and the int32 day ranges: a
// year, month or day always fits Iceberg's int; an hour past it fails.
func TestTimeTransformsExtremes(t *testing.T) {
	for _, micros := range []int64{math.MinInt64, math.MaxInt64} {
		instant := time.UnixMicro(micros).UTC()
		years := int32(instant.Year() - 1970)           // #nosec G115 -- about ±292,000 years
		months := years*12 + int32(instant.Month()) - 1 // #nosec G115 -- a month is 1 to 12
		days := int32(floorDiv(micros, 86_400_000_000)) // #nosec G115 -- about ±10^8 days
		for _, typeName := range []string{"timestamptz", "timestamp"} {
			rows := mustTransform(t, "year", iceType(t, typeName), arrow.Timestamp(micros))
			assert.Equal(t, years, rows[0].value)
			rows = mustTransform(t, "month", iceType(t, typeName), arrow.Timestamp(micros))
			assert.Equal(t, months, rows[0].value)
			rows = mustTransform(t, "day", iceType(t, typeName), arrow.Timestamp(micros))
			assert.Equal(t, days, rows[0].value)
			_, err := runTransform(t, "hour", iceType(t, typeName), arrow.Timestamp(micros))
			assert.ErrorContains(t, err, "out of the int range")
		}
	}
	for _, days := range []int32{math.MinInt32, math.MaxInt32} {
		instant := time.Unix(int64(days)*86400, 0).UTC()
		years := int32(instant.Year() - 1970) // #nosec G115 -- about ±5.9 million years
		rows := mustTransform(t, "year", iceType(t, "date"), arrow.Date32(days))
		assert.Equal(t, years, rows[0].value)
		rows = mustTransform(t, "month", iceType(t, "date"), arrow.Date32(days))
		assert.Equal(t, years*12+int32(instant.Month())-1, rows[0].value) // #nosec G115 -- a month is 1 to 12
		rows = mustTransform(t, "day", iceType(t, "date"), arrow.Date32(days))
		assert.Equal(t, days, rows[0].value)
	}
	_, err := runTransform(t, "hour", iceType(t, "date"), arrow.Date32(0))
	assert.Error(t, err)
	_, err = runTransform(t, "day", iceType(t, "long"), int64(0))
	assert.Error(t, err)
}

// TestCivilFromDaysMatchesTimePackage checks the calendar arithmetic against Go's time package:
// every day from year -800 to 10,000, then a stride over ±10^8 days.
func TestCivilFromDaysMatchesTimePackage(t *testing.T) {
	check := func(days int64) {
		wantYear, wantMonth, _ := time.Unix(days*86400, 0).UTC().Date()
		year, month := civilFromDays(days)
		if year != int64(wantYear) || month != int64(wantMonth) {
			t.Fatalf("day %d: got %d-%02d, want %d-%02d", days, year, month, wantYear, wantMonth)
		}
	}
	for days := int64(-1_011_000); days <= 2_933_000; days++ {
		check(days)
	}
	for days := int64(-100_000_000); days <= 100_000_000; days += 997 {
		check(days)
	}
	check(math.MinInt32)
	check(math.MaxInt32)
}

func TestFloorDivMod(t *testing.T) {
	for _, testCase := range []struct{ dividend, divisor, quotient, modulus int64 }{
		{0, 3, 0, 0}, {7, 3, 2, 1}, {-7, 3, -3, 2}, {-6, 3, -2, 0}, {-1, 86400, -1, 86399},
		{math.MinInt64, 1000, -9223372036854776, 192}, {math.MaxInt64, 1000, 9223372036854775, 807},
	} {
		assert.Equal(t, testCase.quotient, floorDiv(testCase.dividend, testCase.divisor), "%d / %d", testCase.dividend, testCase.divisor)
		assert.Equal(t, testCase.modulus, floorMod(testCase.dividend, testCase.divisor), "%d mod %d", testCase.dividend, testCase.divisor)
	}
}

// TestIdentityValues checks the identity partition value and path text of every type.
func TestIdentityValues(t *testing.T) {
	instant := time.Date(2017, 11, 16, 22, 31, 8, 0, time.UTC)
	cases := []struct {
		typeName string
		value    any
		want     transformed
	}{
		{"boolean", true, transformed{true, "true"}},
		{"boolean", false, transformed{false, "false"}},
		{"int", int32(7), transformed{int32(7), "7"}},
		{"int", int32(-7), transformed{int32(-7), "-7"}},
		{"long", int64(42), transformed{int64(42), "42"}},
		{"float", float32(1.5), transformed{float32(1.5), "1.5"}},
		{"float", float32(0.1), transformed{float32(0.1), "0.1"}},
		{"double", 2.5, transformed{2.5, "2.5"}},
		{"double", 1e21, transformed{1e21, "1e+21"}},
		{"double", math.Inf(-1), transformed{math.Inf(-1), "-Inf"}},
		{"string", "abc", transformed{"abc", "abc"}},
		{"string", "", transformed{"", ""}},
		{"string", "null", transformed{"null", "null"}},
		{"binary", []byte{0, 1, 2, 3}, transformed{[]byte{0, 1, 2, 3}, "AAECAw=="}},
		{"fixed[4]", []byte{0, 1, 2, 3}, transformed{[]byte{0, 1, 2, 3}, "AAECAw=="}},
		{"decimal(10, 2)", "7", transformed{decimalText("7.00"), "7.00"}},
		{"decimal(11, 3)", "-1.5", transformed{decimalText("-1.500"), "-1.500"}},
		{"date", instant, transformed{int32(17486), "2017-11-16"}},
		{"date", time.Time{}, transformed{int32(-719162), "0001-01-01"}},
		{"time", 22*time.Hour + 31*time.Minute + 8*time.Second, transformed{int64(81068000000), "22:31:08"}},
		{"time", 22*time.Hour + 31*time.Minute + 8*time.Second + 123*time.Microsecond, transformed{int64(81068000123), "22:31:08.000123"}},
		{"timestamptz", instant, transformed{instant.UnixMicro(), "2017-11-16T22:31:08+00:00"}},
		{"timestamptz", instant.In(time.FixedZone("", -8*3600)), transformed{instant.UnixMicro(), "2017-11-16T22:31:08+00:00"}},
		{"timestamp", instant, transformed{instant.UnixMicro(), "2017-11-16T22:31:08"}},
		{"timestamptz_ns", instant.Add(1), transformed{instant.UnixNano() + 1, "2017-11-16T22:31:08+00:00"}},
		{"timestamp_ns", instant.Add(1), transformed{instant.UnixNano() + 1, "2017-11-16T22:31:08"}},
		// A zero time.Time is stored as 0001-01-01 and partitions as that value, not as null.
		{"timestamptz", time.Time{}, transformed{int64(-62135596800000000), "0001-01-01T00:00:00+00:00"}},
		{"timestamptz", time.Date(1969, 12, 31, 23, 59, 59, 999999000, time.UTC), transformed{int64(-1), "1969-12-31T23:59:59+00:00"}},
	}
	for _, testCase := range cases {
		t.Run(fmt.Sprintf("%s/%v", testCase.typeName, testCase.value), func(t *testing.T) {
			rows := mustTransform(t, "identity", iceType(t, testCase.typeName), testCase.value, nil)
			assert.Equal(t, []transformed{testCase.want, nullRow}, rows)
		})
	}
	t.Run("NaN", func(t *testing.T) {
		rows := mustTransform(t, "identity", iceType(t, "double"), math.NaN())
		assert.True(t, math.IsNaN(rows[0].value.(float64)))
		assert.Equal(t, "NaN", rows[0].human)
	})
}

func TestPathSegment(t *testing.T) {
	cases := []struct {
		value, column string
		kind          transformKind
		want          string
	}{
		{"v", "c", transformIdentity, "c=v"},
		{"3", "c", transformBucket, "c_bucket=3"},
		{"ab", "c", transformTruncate, "c_trunc=ab"},
		{"2017", "c", transformYear, "c_year=2017"},
		{"2017-11", "c", transformMonth, "c_month=2017-11"},
		{"2017-11-16", "c", transformDay, "c_day=2017-11-16"},
		{"2017-11-16-22", "c", transformHour, "c_hour=2017-11-16-22"},
		{nullPath, "c", transformVoid, "c_void=null"},
		{"a b&c=d/e", "my col/x", transformIdentity, "my+col%2Fx=a+b%26c%3Dd%2Fe"},
		{"2017-11-16T22:31:08+00:00", "ts", transformIdentity, "ts=2017-11-16T22%3A31%3A08%2B00%3A00"},
		{"AP8Q/g==", "b", transformTruncate, "b_trunc=AP8Q%2Fg%3D%3D"},
		{"日本語", "s", transformTruncate, "s_trunc=%E6%97%A5%E6%9C%AC%E8%AA%9E"},
	}
	for _, testCase := range cases {
		assert.Equal(t, testCase.want, pathSegment(testCase.value, testCase.column, testCase.kind))
	}
}

// splitSchema is a table for the Split tests.
func splitSchema(t testing.TB) *arrow.Schema {
	t.Helper()
	schema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "id", Type: "long", Required: true},
		{Id: 2, Name: "p", Type: "string"},
		{Id: 3, Name: "ts", Type: "timestamptz"},
		{Id: 4, Name: "amount", Type: "decimal(10, 2)"},
		{Id: 5, Name: "payload", Type: "binary"},
		{Id: 6, Name: "n", Type: "int"},
		{Id: 7, Name: "f", Type: "float"},
	}})
	require.NoError(t, err)
	return schema
}

func buildRecord(t testing.TB, allocator memory.Allocator, schema *arrow.Schema, columns ...[]any) arrow.RecordBatch {
	t.Helper()
	require.Len(t, columns, schema.NumFields())
	arrays := make([]arrow.Array, len(columns))
	defer releaseArrays(arrays)
	for columnIndex, values := range columns {
		arrays[columnIndex] = buildColumn(t, allocator, schema.Field(columnIndex).Type, values...)
	}
	return array.NewRecordBatch(schema, arrays, int64(arrays[0].Len()))
}

func mustPartitioner(t testing.TB, schema *arrow.Schema, spec ...*proto.PartitionSpecField) *partitioner {
	t.Helper()
	result, err := newPartitioner(spec, schema)
	require.NoError(t, err)
	return result
}

func newSpecField(sourceID int32, transform string) *proto.PartitionSpecField {
	return &proto.PartitionSpecField{SourceId: sourceID, Transform: transform, Name: fmt.Sprintf("f%d_%s", sourceID, transform)}
}

// requireSliceRows checks that every row of every slice is its record row, value for value, and
// that the slices cover each record row once.
func requireSliceRows(t *testing.T, record arrow.RecordBatch, parts []filewriter.Slice) {
	t.Helper()
	covered := make([]bool, record.NumRows())
	for _, slice := range parts {
		require.Same(t, record.Schema(), slice.Record.Schema())
		require.Equal(t, record.NumCols(), slice.Record.NumCols())
		if slice.Rows != nil {
			require.Len(t, slice.Rows, int(slice.Record.NumRows()))
			require.True(t, slices.IsSorted(slice.Rows), "rows keep source order")
		}
		for sliceRow := range int(slice.Record.NumRows()) {
			recordRow := slice.Row(sliceRow)
			require.False(t, covered[recordRow], "row %d in two slices", recordRow)
			covered[recordRow] = true
			for columnIndex := range int(record.NumCols()) {
				want := array.NewSlice(record.Column(columnIndex), int64(recordRow), int64(recordRow+1))
				got := array.NewSlice(slice.Record.Column(columnIndex), int64(sliceRow), int64(sliceRow+1))
				ok := sameCell(want, got)
				want.Release()
				got.Release()
				require.True(t, ok, "column %s: slice row %d is not record row %d", record.ColumnName(columnIndex), sliceRow, recordRow)
			}
		}
	}
	for row, ok := range covered {
		require.True(t, ok, "row %d in no slice", row)
	}
}

// sameCell compares two one-row arrays; floats compare by their bits, so NaN equals itself and
// -0 differs from 0.
func sameCell(left, right arrow.Array) bool {
	if left.IsNull(0) || right.IsNull(0) {
		return left.IsNull(0) == right.IsNull(0) && arrow.TypeEqual(left.DataType(), right.DataType())
	}
	switch leftValues := left.(type) {
	case *array.Float32:
		rightValues, ok := right.(*array.Float32)
		return ok && math.Float32bits(leftValues.Value(0)) == math.Float32bits(rightValues.Value(0))
	case *array.Float64:
		rightValues, ok := right.(*array.Float64)
		return ok && math.Float64bits(leftValues.Value(0)) == math.Float64bits(rightValues.Value(0))
	}
	return array.Equal(left, right)
}

func allocatorContext(allocator memory.Allocator) context.Context {
	return compute.WithAllocator(context.Background(), allocator)
}

// fiveRows is a record of five rows whose p column is a b a c b.
func fiveRows(t *testing.T, allocator memory.Allocator, schema *arrow.Schema) arrow.RecordBatch {
	instant := time.Date(2017, 11, 16, 22, 31, 8, 0, time.UTC)
	return buildRecord(t, allocator, schema,
		[]any{int64(1), int64(2), int64(3), int64(4), int64(5)},
		[]any{"a", "b", "a", "c", "b"},
		[]any{instant, nil, instant.Add(-48 * time.Hour), instant, time.Time{}},
		[]any{"1.10", "-2.20", nil, "3.30", "0"},
		[]any{[]byte{1}, nil, []byte{}, []byte{2, 3}, []byte{4}},
		[]any{int32(1), int32(2), int32(3), nil, int32(5)},
		[]any{float32(1.5), nil, float32(-0.5), float32(0), float32(2)},
	)
}

func TestSplitUnpartitioned(t *testing.T) {
	allocator := newCheckedAllocator(t)
	schema := splitSchema(t)
	record := fiveRows(t, allocator, schema)
	tablePartitioner := mustPartitioner(t, schema)
	parts, err := tablePartitioner.Split(allocatorContext(allocator), record)
	require.NoError(t, err)
	require.Len(t, parts, 1)
	assert.Same(t, record, parts[0].Record, "no copy")
	assert.Nil(t, parts[0].Rows)
	assert.Zero(t, parts[0].Partition.Key)
	assert.Empty(t, parts[0].Partition.Values)
	assert.Empty(t, parts[0].Partition.Path)
	record.Release() // the slice holds its own reference
	assert.Equal(t, int64(5), parts[0].Record.NumRows())
	filewriter.ReleaseSlices(parts)
}

func TestSplitOnePartition(t *testing.T) {
	allocator := newCheckedAllocator(t)
	schema := splitSchema(t)
	record := fiveRows(t, allocator, schema)
	defer record.Release()
	// Every row has a ts in 2017, and the void field adds nothing to tell them apart.
	tablePartitioner := mustPartitioner(t, schema, newSpecField(3, "year"), newSpecField(5, "void"))
	parts, err := tablePartitioner.Split(allocatorContext(allocator), record)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(parts)
	require.Len(t, parts, 3, "the null and zero-time rows are in partitions of their own")
	assert.Equal(t, [][]int32{{0, 2, 3}, {1}, {4}}, [][]int32{parts[0].Rows, parts[1].Rows, parts[2].Rows})
	assert.Equal(t, []string{"ts_year=2017/payload_void=null", "ts_year=null/payload_void=null",
		"ts_year=1/payload_void=null"}, []string{parts[0].Partition.Path, parts[1].Partition.Path, parts[2].Partition.Path})

	only := buildRecord(t, allocator, schema,
		[]any{int64(1), int64(2)}, []any{"a", "b"},
		[]any{time.Date(2017, 1, 1, 0, 0, 0, 0, time.UTC), time.Date(2017, 12, 31, 23, 59, 59, 0, time.UTC)},
		[]any{nil, nil}, []any{nil, nil}, []any{nil, nil}, []any{nil, nil})
	defer only.Release()
	onePartition, err := tablePartitioner.Split(allocatorContext(allocator), only)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(onePartition)
	require.Len(t, onePartition, 1)
	assert.Same(t, only, onePartition[0].Record, "no copy")
	assert.Nil(t, onePartition[0].Rows)
	assert.Equal(t, []any{int32(47), nil}, onePartition[0].Partition.Values)
	assert.Equal(t, "ts_year=2017/payload_void=null", onePartition[0].Partition.Path)
	assert.NotEmpty(t, onePartition[0].Partition.Key)
}

// TestSplitOrderAndContents checks first-seen order, the rows of each slice, and their values.
func TestSplitOrderAndContents(t *testing.T) {
	allocator := newCheckedAllocator(t)
	schema := splitSchema(t)
	record := fiveRows(t, allocator, schema)
	tablePartitioner := mustPartitioner(t, schema, newSpecField(2, "identity"))
	parts, err := tablePartitioner.Split(allocatorContext(allocator), record)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(parts)

	require.Len(t, parts, 3)
	var got [][]int32
	var paths []string
	var values [][]any
	for _, slice := range parts {
		got = append(got, slice.Rows)
		paths = append(paths, slice.Partition.Path)
		values = append(values, slice.Partition.Values)
	}
	assert.Equal(t, [][]int32{{0, 2}, {1, 4}, {3}}, got)
	assert.Equal(t, []string{"p=a", "p=b", "p=c"}, paths)
	assert.Equal(t, [][]any{{"a"}, {"b"}, {"c"}}, values)
	requireSliceRows(t, record, parts)

	// The slices are copies: they outlive the record.
	record.Release()
	kept := parts[0].Record.Column(1).(*array.String)
	assert.Equal(t, []string{"a", "a"}, []string{kept.Value(0), kept.Value(1)})
}

// TestSplitRunBeforeSecondPartition checks the rows of the first partition when a second one
// appears only after a run: the first partition's rows so far are listed then.
func TestSplitRunBeforeSecondPartition(t *testing.T) {
	allocator := newCheckedAllocator(t)
	schema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "id", Type: "int"}, {Id: 2, Name: "p", Type: "string"},
	}})
	require.NoError(t, err)
	record := buildRecord(t, allocator, schema,
		[]any{int32(0), int32(1), int32(2), int32(3), int32(4), int32(5), int32(6)},
		[]any{"a", "a", "a", "b", "a", "c", "c"})
	defer record.Release()
	parts, err := mustPartitioner(t, schema, newSpecField(2, "identity")).Split(allocatorContext(allocator), record)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(parts)
	require.Len(t, parts, 3)
	assert.Equal(t, [][]int32{{0, 1, 2, 4}, {3}, {5, 6}}, [][]int32{parts[0].Rows, parts[1].Rows, parts[2].Rows})
	requireSliceRows(t, record, parts)
}

// TestSplitManyFields checks a spec of several transforms, including a void field whose column is
// gone, against partitions worked out by hand.
func TestSplitManyFields(t *testing.T) {
	allocator := newCheckedAllocator(t)
	schema := splitSchema(t)
	record := fiveRows(t, allocator, schema)
	defer record.Release()
	tablePartitioner := mustPartitioner(t, schema,
		newSpecField(2, "identity"),
		newSpecField(3, "day"),
		newSpecField(1, "bucket[2]"),
		newSpecField(4, "truncate[100]"),
		&proto.PartitionSpecField{SourceId: 99, SourceColumn: "dropped", Transform: "void", Name: "dropped_void"},
	)
	parts, err := tablePartitioner.Split(allocatorContext(allocator), record)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(parts)
	requireSliceRows(t, record, parts)

	// bucket[2] of ids 1..5 by the spec's long hash.
	bucketOf := func(id int64) int32 { return int32(int64(hashLong(id)&math.MaxInt32) % 2) } // #nosec G115 -- 0 or 1
	require.Len(t, parts, 5)
	want := []struct {
		values []any
		path   string
	}{
		{[]any{"a", int32(17486), bucketOf(1), decimalText("1.00"), nil}, fmt.Sprintf("p=a/ts_day=2017-11-16/id_bucket=%d/amount_trunc=1.00/dropped_void=null", bucketOf(1))},
		{[]any{"b", nil, bucketOf(2), decimalText("-3.00"), nil}, fmt.Sprintf("p=b/ts_day=null/id_bucket=%d/amount_trunc=-3.00/dropped_void=null", bucketOf(2))},
		{[]any{"a", int32(17484), bucketOf(3), nil, nil}, fmt.Sprintf("p=a/ts_day=2017-11-14/id_bucket=%d/amount_trunc=null/dropped_void=null", bucketOf(3))},
		{[]any{"c", int32(17486), bucketOf(4), decimalText("3.00"), nil}, fmt.Sprintf("p=c/ts_day=2017-11-16/id_bucket=%d/amount_trunc=3.00/dropped_void=null", bucketOf(4))},
		{[]any{"b", int32(-719162), bucketOf(5), decimalText("0.00"), nil}, fmt.Sprintf("p=b/ts_day=0001-01-01/id_bucket=%d/amount_trunc=0.00/dropped_void=null", bucketOf(5))},
	}
	for index, wantPartition := range want {
		assert.Equal(t, wantPartition.values, parts[index].Partition.Values, "partition %d", index)
		assert.Equal(t, wantPartition.path, parts[index].Partition.Path, "partition %d", index)
		assert.Equal(t, []int32{int32(index)}, parts[index].Rows) // #nosec G115 -- below 5
	}
}

// TestSplitKeys checks that a partition key names exactly one tuple of values: values whose texts
// or paths look alike still get keys of their own, and equal values share one key.
func TestSplitKeys(t *testing.T) {
	keysOf := func(t *testing.T, schema *arrow.Schema, spec []*proto.PartitionSpecField, columns ...[]any) ([]string, []string) {
		t.Helper()
		allocator := newCheckedAllocator(t)
		record := buildRecord(t, allocator, schema, columns...)
		defer record.Release()
		parts, err := mustPartitioner(t, schema, spec...).Split(allocatorContext(allocator), record)
		require.NoError(t, err)
		defer filewriter.ReleaseSlices(parts)
		requireSliceRows(t, record, parts)
		var keys, paths []string
		for _, part := range parts {
			keys = append(keys, part.Partition.Key)
			paths = append(paths, part.Partition.Path)
		}
		return keys, paths
	}
	twoColumnSchema := func(name, typeName string) *arrow.Schema {
		schema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
			{Id: 1, Name: "a", Type: typeName}, {Id: 2, Name: "b", Type: typeName},
		}})
		require.NoError(t, err, name)
		return schema
	}

	t.Run("null and the string null", func(t *testing.T) {
		schema := twoColumnSchema("strings", "string")
		keys, paths := keysOf(t, schema, []*proto.PartitionSpecField{newSpecField(1, "identity")},
			[]any{nil, "null", nil}, []any{"x", "x", "x"})
		require.Len(t, keys, 2)
		assert.NotEqual(t, keys[0], keys[1])
		assert.Equal(t, []string{"a=null", "a=null"}, paths, "the paths match, as today's do")
	})
	t.Run("values shifted between fields", func(t *testing.T) {
		schema := twoColumnSchema("strings", "string")
		keys, _ := keysOf(t, schema, []*proto.PartitionSpecField{newSpecField(1, "identity"), newSpecField(2, "identity")},
			[]any{"ab", "a", "v1:a", "", nil}, []any{"c", "bc", "", "v1:a", ""})
		require.Len(t, keys, 5)
		assert.Len(t, sortedUnique(keys), 5)
	})
	t.Run("timestamps a microsecond apart share a path, not a key", func(t *testing.T) {
		schema := twoColumnSchema("timestamps", "timestamptz")
		instant := time.Date(2017, 11, 16, 22, 31, 8, 0, time.UTC)
		keys, paths := keysOf(t, schema, []*proto.PartitionSpecField{newSpecField(1, "identity")},
			[]any{instant, instant.Add(time.Microsecond), instant}, []any{nil, nil, nil})
		require.Len(t, keys, 2)
		assert.Equal(t, paths[0], paths[1])
	})
	t.Run("signed zeros and NaN", func(t *testing.T) {
		schema := twoColumnSchema("doubles", "double")
		otherNaN := math.Float64frombits(math.Float64bits(math.NaN()) ^ 1)
		keys, paths := keysOf(t, schema, []*proto.PartitionSpecField{newSpecField(1, "identity")},
			[]any{0.0, math.Copysign(0, -1), math.NaN(), otherNaN, 0.0}, []any{nil, nil, nil, nil, nil})
		// 0 and -0 are different values, as Java's Double.equals sees them; every NaN is one value.
		require.Len(t, keys, 3)
		assert.Equal(t, []string{"a=0", "a=-0", "a=NaN"}, paths)
	})
	t.Run("binary values", func(t *testing.T) {
		schema := twoColumnSchema("binary", "binary")
		keys, paths := keysOf(t, schema, []*proto.PartitionSpecField{newSpecField(1, "identity")},
			[]any{[]byte{}, nil, []byte{0}, []byte{0, 0}, []byte{}}, []any{nil, nil, nil, nil, nil})
		require.Len(t, keys, 4)
		assert.Equal(t, []string{"a=", "a=null", "a=AA%3D%3D", "a=AAA%3D"}, paths)
	})
}

func sortedUnique(values []string) []string {
	unique := slices.Clone(values)
	slices.Sort(unique)
	return slices.Compact(unique)
}

// TestSplitWidenedColumn checks a partitioner built before a column widened: the record's wider
// column partitions as before, and the key of a value doesn't change with its width.
func TestSplitWidenedColumn(t *testing.T) {
	ints, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "n", Type: "int"}, {Id: 2, Name: "f", Type: "float"}, {Id: 3, Name: "d", Type: "decimal(9, 2)"},
	}})
	require.NoError(t, err)
	wide, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "n", Type: "long"}, {Id: 2, Name: "f", Type: "double"}, {Id: 3, Name: "d", Type: "decimal(18, 2)"},
	}})
	require.NoError(t, err)
	tablePartitioner := mustPartitioner(t, ints, newSpecField(1, "identity"), newSpecField(2, "identity"), newSpecField(3, "identity"))

	allocator := newCheckedAllocator(t)
	narrowRecord := buildRecord(t, allocator, ints, []any{int32(5), int32(-1)}, []any{float32(1.5), float32(0.1)}, []any{"1.25", "-7"})
	defer narrowRecord.Release()
	wideRecord := buildRecord(t, allocator, wide, []any{int64(5), int64(-1)}, []any{1.5, float64(float32(0.1))}, []any{"1.25", "-7"})
	defer wideRecord.Release()

	before, err := tablePartitioner.Split(allocatorContext(allocator), narrowRecord)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(before)
	after, err := tablePartitioner.Split(allocatorContext(allocator), wideRecord)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(after)
	requireSliceRows(t, wideRecord, after)

	require.Len(t, before, 2)
	require.Len(t, after, 2)
	for index := range before {
		assert.Equal(t, before[index].Partition.Key, after[index].Partition.Key)
	}
	assert.Equal(t, "n=5/f=1.5/d=1.25", before[0].Partition.Path)
	assert.Equal(t, before[0].Partition.Path, after[0].Partition.Path)
	// The values take the record's type: the commit sends what the table's column now is.
	assert.Equal(t, []any{int64(5), 1.5, decimalText("1.25")}, after[0].Partition.Values)
	assert.Equal(t, []any{int32(5), float32(1.5), decimalText("1.25")}, before[0].Partition.Values)
	// A float that isn't exact in binary is the double it widens to, not the decimal text.
	assert.Equal(t, "n=-1/f=0.1/d=-7.00", before[1].Partition.Path)
	assert.Equal(t, "n=-1/f=0.10000000149011612/d=-7.00", after[1].Partition.Path)
}

// TestSplitLargeRecord checks a large interleaved record against groups worked out directly.
func TestSplitLargeRecord(t *testing.T) {
	allocator := newCheckedAllocator(t)
	schema := splitSchema(t)
	random := rand.New(rand.NewPCG(5, 8)) // #nosec G404 -- a seeded generator: the test repeats exactly
	const rowCount = 20_000
	columns := make([][]any, schema.NumFields())
	for columnIndex := range columns {
		columns[columnIndex] = make([]any, rowCount)
	}
	var order []any
	groups := map[any][]int32{}
	for row := range rowCount {
		var partitionName any
		if draw := random.IntN(40); draw > 0 {
			partitionName = fmt.Sprintf("p%02d", draw)
		}
		if random.IntN(3) == 0 && row > 0 {
			partitionName = columns[1][row-1] // runs of one partition, as a source sends them
		}
		if _, ok := groups[partitionName]; !ok {
			order = append(order, partitionName)
		}
		groups[partitionName] = append(groups[partitionName], int32(row)) // #nosec G115 -- below rowCount
		columns[0][row] = int64(row)
		columns[1][row] = partitionName
		columns[2][row] = time.UnixMicro(random.Int64N(1 << 50)).UTC()
		columns[3][row] = fmt.Sprintf("%d.%02d", random.IntN(1000), random.IntN(100))
		if random.IntN(4) > 0 {
			columns[4][row] = []byte(fmt.Sprint(row))
		}
		columns[5][row] = int32(random.IntN(100)) // #nosec G115 -- below 100
		columns[6][row] = random.Float32()
	}
	record := buildRecord(t, allocator, schema, columns...)
	defer record.Release()
	parts, err := mustPartitioner(t, schema, newSpecField(2, "identity")).Split(allocatorContext(allocator), record)
	require.NoError(t, err)
	defer filewriter.ReleaseSlices(parts)

	require.Len(t, parts, len(order))
	for partitionIndex, partitionName := range order {
		want := []any{partitionName}
		assert.Equal(t, want, parts[partitionIndex].Partition.Values, "partition %d", partitionIndex)
		assert.Equal(t, groups[partitionName], parts[partitionIndex].Rows, "partition %v", partitionName)
	}
	requireSliceRows(t, record, parts)
}

func TestSplitErrors(t *testing.T) {
	schema := splitSchema(t)
	t.Run("empty record has no slice", func(t *testing.T) {
		allocator := newCheckedAllocator(t)
		record := buildRecord(t, allocator, schema, nil, nil, nil, nil, nil, nil, nil)
		defer record.Release()
		for _, tablePartitioner := range []*partitioner{mustPartitioner(t, schema), mustPartitioner(t, schema, newSpecField(2, "identity"))} {
			parts, err := tablePartitioner.Split(allocatorContext(allocator), record)
			require.NoError(t, err)
			assert.Empty(t, parts)
		}
	})
	t.Run("source column not at its position", func(t *testing.T) {
		allocator := newCheckedAllocator(t)
		other, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
			{Id: 1, Name: "id", Type: "long"}, {Id: 9, Name: "q", Type: "string"},
		}})
		require.NoError(t, err)
		record := buildRecord(t, allocator, other, []any{int64(1)}, []any{"x"})
		defer record.Release()
		_, err = mustPartitioner(t, schema, newSpecField(1, "bucket[4]"), newSpecField(2, "identity")).Split(allocatorContext(allocator), record)
		assert.ErrorContains(t, err, `"p" is not at position 1`)
		_, err = mustPartitioner(t, schema, newSpecField(7, "identity")).Split(allocatorContext(allocator), record)
		assert.ErrorContains(t, err, `"f" is not at position 6`)
	})
	t.Run("a transform fails on one row", func(t *testing.T) {
		allocator := newCheckedAllocator(t)
		hourSchema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
			{Id: 1, Name: "p", Type: "string"}, {Id: 2, Name: "ts", Type: "timestamptz"},
		}})
		require.NoError(t, err)
		record := buildRecord(t, allocator, hourSchema, []any{"a", "b"}, []any{arrow.Timestamp(0), arrow.Timestamp(math.MaxInt64)})
		defer record.Release()
		_, err = mustPartitioner(t, hourSchema, newSpecField(1, "identity"), newSpecField(2, "hour")).Split(allocatorContext(allocator), record)
		assert.ErrorContains(t, err, `failed to partition column "ts"`)
	})
}

// TestSplitValuesOutliveRecord checks that partition values don't share the record's buffers.
func TestSplitValuesOutliveRecord(t *testing.T) {
	allocator := newCheckedAllocator(t)
	schema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{
		{Id: 1, Name: "s", Type: "string"}, {Id: 2, Name: "b", Type: "binary"},
	}})
	require.NoError(t, err)
	record := buildRecord(t, allocator, schema, []any{"abc", "abd"}, []any{[]byte{1, 2}, []byte{1, 2}})
	parts, err := mustPartitioner(t, schema, newSpecField(1, "identity"), newSpecField(2, "identity")).Split(allocatorContext(allocator), record)
	require.NoError(t, err)
	values := parts[0].Partition.Values
	values[1].([]byte)[0] = 9
	assert.Equal(t, []byte{1, 2}, record.Column(1).(*array.Binary).Value(0), "the record is untouched")
	filewriter.ReleaseSlices(parts)
	record.Release()
	assert.Equal(t, []any{"abc", []byte{9, 2}}, values)
}

func TestNewPartitioner(t *testing.T) {
	schema := splitSchema(t)
	t.Run("resolves by field ID, named by the current column", func(t *testing.T) {
		tablePartitioner := mustPartitioner(t, schema, &proto.PartitionSpecField{SourceId: 2, SourceColumn: "old_name", Transform: "Identity", Name: "old_name"},
			&proto.PartitionSpecField{SourceId: 3, Transform: " DAY ", Name: "ts_day"})
		assert.Equal(t, []partitionField{
			{columnIndex: 1, column: "p", kind: transformIdentity},
			{columnIndex: 2, column: "ts", kind: transformDay},
		}, tablePartitioner.fields)
	})
	t.Run("a void field may outlive its column", func(t *testing.T) {
		tablePartitioner := mustPartitioner(t, schema,
			&proto.PartitionSpecField{SourceId: 99, SourceColumn: "gone", Transform: "void", Name: "gone_void"},
			&proto.PartitionSpecField{SourceId: 98, Transform: "void", Name: "other"},
			&proto.PartitionSpecField{SourceId: 4, Transform: "void", Name: "amount_void"})
		assert.Equal(t, []partitionField{
			{columnIndex: -1, column: "gone", kind: transformVoid},
			{columnIndex: -1, column: "other", kind: transformVoid},
			{columnIndex: 3, column: "amount", kind: transformVoid},
		}, tablePartitioner.fields)
	})
	t.Run("empty spec", func(t *testing.T) {
		assert.Empty(t, mustPartitioner(t, schema).fields)
	})
	for _, testCase := range []struct {
		name string
		spec *proto.PartitionSpecField
		err  string
	}{
		{"unknown column", newSpecField(99, "identity"), "source column ID 99"},
		{"bad transform", newSpecField(2, "bucket[x]"), "invalid partition transform"},
		{"unknown transform", newSpecField(2, "zorder"), "unknown partition transform"},
		{"missing argument", newSpecField(2, "truncate"), "needs an argument"},
		{"year of a string", newSpecField(2, "year"), "does not apply"},
		{"hour of a decimal", newSpecField(4, "hour"), "does not apply"},
		{"truncate of a timestamp", newSpecField(3, "truncate[4]"), "does not apply"},
		{"bucket of a float", newSpecField(7, "bucket[4]"), "does not apply"},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			_, err := newPartitioner([]*proto.PartitionSpecField{testCase.spec}, schema)
			assert.ErrorContains(t, err, testCase.err)
		})
	}
	t.Run("identity of a uuid", func(t *testing.T) {
		uuidSchema, err := publishedSchema(&proto.IcebergSchema{Fields: []*proto.IcebergField{{Id: 1, Name: "u", Type: "uuid"}}})
		require.NoError(t, err)
		_, err = newPartitioner([]*proto.PartitionSpecField{newSpecField(1, "identity")}, uuidSchema)
		assert.ErrorContains(t, err, "does not apply")
		_, err = newPartitioner([]*proto.PartitionSpecField{newSpecField(1, "bucket[4]")}, uuidSchema)
		assert.NoError(t, err)
	})
}

func TestToProtoPartitionValues(t *testing.T) {
	got, err := toProtoPartitionValues([]any{
		nil, int32(-1), int64(2), float32(1.5), 2.5, "s", true, []byte{1}, decimalText("-1.50"),
	})
	require.NoError(t, err)
	want := []*proto.ArrowPayload_FileMetadata_PartitionValue{
		{},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_IntValue{IntValue: -1}},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_LongValue{LongValue: 2}},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_FloatValue{FloatValue: 1.5}},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_DoubleValue{DoubleValue: 2.5}},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_StringValue{StringValue: "s"}},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_BoolValue{BoolValue: true}},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_BytesValue{BytesValue: []byte{1}}},
		{Value: &proto.ArrowPayload_FileMetadata_PartitionValue_DecimalValue{DecimalValue: "-1.50"}},
	}
	require.Len(t, got, len(want))
	for index := range want {
		assert.Equal(t, want[index].GetValue(), got[index].GetValue(), "value %d", index)
	}

	_, err = toProtoPartitionValues([]any{uint8(1)})
	assert.ErrorContains(t, err, "unsupported partition value type: uint8")

	// Every value partitionValue can return converts.
	allocator := newCheckedAllocator(t)
	for _, source := range partitionSourceTypes {
		if source.name == "uuid" {
			continue // only bucket applies, and a bucket is an int
		}
		column := buildColumn(t, allocator, iceType(t, source.name), source.sample, nil)
		_, err := toProtoPartitionValues([]any{partitionValue(column, 0), partitionValue(column, 1)})
		column.Release()
		assert.NoError(t, err, source.name)
	}
}
