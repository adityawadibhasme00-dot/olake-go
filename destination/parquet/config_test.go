package parquet

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/datazip-inc/olake/destination"
	"github.com/datazip-inc/olake/destination/parquet/azure"
	"github.com/datazip-inc/olake/types"
	"github.com/datazip-inc/olake/utils"
	"github.com/datazip-inc/olake/utils/errs"
)

func TestConfigValidateMaxFileSizeMB(t *testing.T) {
	tests := []struct {
		name    string
		size    float64
		wantErr bool
	}{
		{
			name:    "zero is allowed (treated as unset, falls back to default)",
			size:    0,
			wantErr: false,
		},
		{
			name:    "positive value is allowed",
			size:    512,
			wantErr: false,
		},
		{
			name:    "fractional positive value is allowed",
			size:    0.125,
			wantErr: false,
		},
		{
			name:    "negative value is rejected",
			size:    -1,
			wantErr: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := &Config{MaxFileSizeMB: test.size}
			err := config.Validate()

			if test.wantErr {
				assert.Error(t, err)
				assert.Contains(t, err.Error(), "max_file_size_mb")
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestConfigValidateStore(t *testing.T) {
	azureConfig := Config{
		StorageType:             storageTypeAzure,
		AzureStorageAccountName: "myaccount",
		AzureContainerName:      "mycontainer",
	}

	tests := []struct {
		name    string
		config  *Config
		wantErr string
	}{
		{
			name: "omitted storage_type is valid",
			config: &Config{
				Bucket: "my-bucket",
				Region: "us-east-1",
			},
		},
		{
			name: "storage_type s3 is valid",
			config: &Config{
				StorageType: storageTypeS3,
				Bucket:      "my-bucket",
				Region:      "us-east-1",
			},
		},
		{
			name: "storage_type s3 is case-insensitive",
			config: &Config{
				StorageType: "s3",
				Bucket:      "my-bucket",
				Region:      "us-east-1",
			},
		},
		{
			name: "storage_type azure is case-insensitive",
			config: func() *Config {
				config := azureConfig
				config.StorageType = "azure"
				config.AzureAuthType = azure.AuthSharedKey
				config.AzureStorageAccountKey = "mykey"
				return &config
			}(),
		},
		{
			name: "azure fields without storage_type skip azure validate",
			config: &Config{
				AzureStorageAccountName: "myaccount",
				AzureContainerName:      "mycontainer",
			},
		},
		{
			name: "invalid storage_type",
			config: &Config{
				StorageType: "GCS",
			},
			wantErr: "storage_type must be",
		},
		{
			name: "azure shared key",
			config: func() *Config {
				config := azureConfig
				config.AzureAuthType = azure.AuthSharedKey
				config.AzureStorageAccountKey = "mykey"
				return &config
			}(),
		},
		{
			name: "azure sas token",
			config: func() *Config {
				config := azureConfig
				config.AzureAuthType = azure.AuthSASToken
				config.AzureSASToken = "sv=2023-11-03&sig=fake"
				return &config
			}(),
		},
		{
			name: "azure connection string",
			config: func() *Config {
				config := azureConfig
				config.AzureAuthType = azure.AuthConnectionString
				config.AzureConnectionString = "AccountName=myaccount;AccountKey=key"
				return &config
			}(),
		},
		{
			name: "azure managed identity does not require dest JSON ids",
			config: func() *Config {
				config := azureConfig
				config.AzureAuthType = azure.AuthIdentity
				return &config
			}(),
		},
		{
			name: "azure requires container",
			config: &Config{
				StorageType:   storageTypeAzure,
				AzureAuthType: azure.AuthSharedKey,
			},
			wantErr: "azure_container_name is required",
		},
		{
			name: "azure shared key requires account name and key",
			config: func() *Config {
				config := azureConfig
				config.AzureAuthType = azure.AuthSharedKey
				return &config
			}(),
			wantErr: "azure_storage_account_key and azure_storage_account_name are required for shared-key",
		},
		{
			name: "azure sas requires token and account name",
			config: func() *Config {
				config := azureConfig
				config.AzureAuthType = azure.AuthSASToken
				return &config
			}(),
			wantErr: "azure_sas_token and azure_storage_account_name are required for sas-token",
		},
		{
			name: "azure token auth requires account name",
			config: &Config{
				StorageType:        storageTypeAzure,
				AzureAuthType:      azure.AuthIdentity,
				AzureContainerName: "mycontainer",
			},
			wantErr: "azure_storage_account_name is required",
		},
		{
			name: "azure connection string does not require account name",
			config: &Config{
				StorageType:           storageTypeAzure,
				AzureAuthType:         azure.AuthConnectionString,
				AzureContainerName:    "mycontainer",
				AzureConnectionString: "AccountName=myaccount;AccountKey=key",
			},
		},
		{
			name: "azure connection string ignores account name and endpoint",
			config: &Config{
				StorageType:             storageTypeAzure,
				AzureAuthType:           azure.AuthConnectionString,
				AzureContainerName:      "mycontainer",
				AzureStorageAccountName: "otheraccount",
				AzureEndpoint:           "http://127.0.0.1:10000/devstoreaccount1",
				AzureConnectionString:   "AccountName=myaccount;AccountKey=key",
			},
		},
		{
			name: "azure connection string accepts a SAS and blob endpoint",
			config: &Config{
				StorageType:           storageTypeAzure,
				AzureAuthType:         azure.AuthConnectionString,
				AzureContainerName:    "mycontainer",
				AzureConnectionString: "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;SharedAccessSignature=sv=2023-11-03&sig=fake",
			},
		},
		{
			name: "azure connection string rejects UseDevelopmentStorage alone",
			config: &Config{
				StorageType:           storageTypeAzure,
				AzureAuthType:         azure.AuthConnectionString,
				AzureContainerName:    "mycontainer",
				AzureConnectionString: "UseDevelopmentStorage=true",
			},
			wantErr: "UseDevelopmentStorage=true is not supported; set AccountName, AccountKey, and BlobEndpoint",
		},
		{
			name: "azure connection string needs an account or blob endpoint",
			config: &Config{
				StorageType:           storageTypeAzure,
				AzureAuthType:         azure.AuthConnectionString,
				AzureContainerName:    "mycontainer",
				AzureConnectionString: "AccountKey=key",
			},
			wantErr: "azure_connection_string needs AccountName or BlobEndpoint",
		},
		{
			name: "azure connection string needs a key or SAS",
			config: &Config{
				StorageType:           storageTypeAzure,
				AzureAuthType:         azure.AuthConnectionString,
				AzureContainerName:    "mycontainer",
				AzureConnectionString: "AccountName=myaccount",
			},
			wantErr: "azure_connection_string needs AccountKey or SharedAccessSignature",
		},
		{
			name: "azure connection string requires connection string",
			config: func() *Config {
				config := azureConfig
				config.AzureAuthType = azure.AuthConnectionString
				return &config
			}(),
			wantErr: "azure_connection_string is required for connection-string",
		},
		{
			name: "azure requires auth type",
			config: func() *Config {
				config := azureConfig
				return &config
			}(),
			wantErr: "azure_auth_type must be",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := test.config.Validate()
			if test.wantErr != "" {
				assert.ErrorContains(t, err, test.wantErr)
				return
			}
			assert.NoError(t, err)
		})
	}
}

func TestConfigUsingObjectStore(t *testing.T) {
	tests := []struct {
		name      string
		config    *Config
		wantAzure bool
		wantS3    bool
		wantKind  string
	}{
		{
			name: "bucket and region use s3",
			config: &Config{
				Bucket: "my-bucket",
				Region: "us-east-1",
			},
			wantS3:   true,
			wantKind: storageTypeS3,
		},
		{
			name: "bucket without region does not use s3",
			config: &Config{
				Bucket: "my-bucket",
			},
			wantKind: storageTypeS3,
		},
		{
			name: "azure fields without storage_type do not use azure",
			config: &Config{
				AzureStorageAccountName: "myaccount",
				AzureContainerName:      "mycontainer",
			},
			wantKind: storageTypeS3,
		},
		{
			name: "storage_type azure uses azure even with s3 fields",
			config: &Config{
				StorageType:             storageTypeAzure,
				AzureStorageAccountName: "myaccount",
				AzureContainerName:      "mycontainer",
				Bucket:                  "my-bucket",
				Region:                  "us-east-1",
			},
			wantAzure: true,
			wantKind:  storageTypeAzure,
		},
		{
			name: "storage_type azure is case-insensitive",
			config: &Config{
				StorageType:             "AZURE",
				AzureStorageAccountName: "myaccount",
				AzureContainerName:      "mycontainer",
			},
			wantAzure: true,
			wantKind:  storageTypeAzure,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.Equal(t, test.wantKind, test.config.storageKind())
			require.Equal(t, test.wantAzure, test.config.usingAzure())
			require.Equal(t, test.wantS3, test.config.usingS3())
		})
	}
}

// specProperties collects every writer property of spec.json with its JSON type.
func specProperties(t *testing.T) map[string]string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("resources", "spec.json"))
	require.NoError(t, err)
	var spec map[string]any
	require.NoError(t, json.Unmarshal(data, &spec))
	properties := map[string]string{}
	var walk func(node any)
	walk = func(node any) {
		switch typedNode := node.(type) {
		case map[string]any:
			if nodeProperties, ok := typedNode["properties"].(map[string]any); ok {
				for name, definition := range nodeProperties {
					if property, ok := definition.(map[string]any); ok {
						if jsonType, ok := property["type"].(string); ok && jsonType != "object" {
							properties[name] = jsonType
						}
					}
				}
			}
			for _, child := range typedNode {
				walk(child)
			}
		case []any:
			for _, child := range typedNode {
				walk(child)
			}
		}
	}
	walk(spec["properties"].(map[string]any)["writer"])
	return properties
}

// TestConfigParsesEverySpecProperty parses one writer config holding every property of spec.json
// (and local_path, which the spec leaves to the CLI) and checks each reaches a Config field.
func TestConfigParsesEverySpecProperty(t *testing.T) {
	properties := specProperties(t)
	require.Contains(t, properties, "s3_bucket")
	require.Contains(t, properties, "azure_container_name")
	require.Contains(t, properties, "max_file_size_mb")

	writer := map[string]any{"local_path": "/tmp/olake-local"}
	for name, jsonType := range properties {
		switch jsonType {
		case "number", "integer":
			writer[name] = 0.25
		case "boolean":
			writer[name] = true
		default:
			writer[name] = "value-of-" + name
		}
	}

	parsed := &Config{}
	require.NoError(t, utils.Unmarshal(writer, parsed))
	parsedValue := reflect.ValueOf(parsed).Elem()

	// Every spec property reaches a field of the config, but the destination type itself.
	tags := map[string]bool{}
	for fieldIndex := range parsedValue.NumField() {
		tags[strings.Split(parsedValue.Type().Field(fieldIndex).Tag.Get("json"), ",")[0]] = true
	}
	var missing []string
	for name := range properties {
		if !tags[name] && name != "type" {
			missing = append(missing, name)
		}
	}
	sort.Strings(missing)
	require.Empty(t, missing)
}

// TestConfigValidatesLikeToday pins Validate's result for each config, so a config earlier
// versions accepted or refused still is.
func TestConfigValidatesLikeToday(t *testing.T) {
	const authTypes = `azure_auth_type must be "shared-key", "sas-token", "connection-string", or ` +
		`"managed-or-workload-identity"`
	for _, testCase := range []struct {
		writer map[string]any
		err    string
	}{
		{writer: map[string]any{"local_path": "/tmp/x"}},
		{writer: map[string]any{"s3_bucket": "b", "s3_region": "r", "s3_path": "/p"}},
		{writer: map[string]any{"storage_type": "gcs"}, err: `storage_type must be "S3" or "Azure"`},
		{writer: map[string]any{"max_file_size_mb": -1}, err: "max_file_size_mb must be 0 or greater"},
		{
			writer: map[string]any{"storage_type": "Azure", "azure_storage_account_name": "a", "azure_container_name": "c"},
			err:    authTypes,
		},
		{
			writer: map[string]any{"storage_type": "Azure", "azure_storage_account_name": "a", "azure_container_name": "c",
				"azure_auth_type": "shared_key"},
			err: authTypes,
		},
		{
			writer: map[string]any{"storage_type": "Azure", "azure_auth_type": "connection_string",
				"azure_connection_string": "UseDevelopmentStorage=true"},
			err: "azure_container_name is required",
		},
	} {
		config := &Config{}
		require.NoError(t, utils.Unmarshal(testCase.writer, config))
		if testCase.err == "" {
			require.NoError(t, config.Validate(), "%v", testCase.writer)
			continue
		}
		require.EqualError(t, config.Validate(), testCase.err, "%v", testCase.writer)
	}
}

func TestMaxFileBytes(t *testing.T) {
	require.Equal(t, int64(512*1024*1024), (&Config{}).maxFileBytes())
	require.Equal(t, int64(512*1024*1024), (&Config{MaxFileSizeMB: -3}).maxFileBytes())
	require.Equal(t, int64(128*1024), (&Config{MaxFileSizeMB: 0.125}).maxFileBytes())
	require.Equal(t, int64(64*1024*1024), (&Config{MaxFileSizeMB: 64}).maxFileBytes())
}

func TestNewDestination(t *testing.T) {
	t.Run("registered for parquet", func(t *testing.T) {
		newFunc, ok := destination.Registered[types.Parquet]
		require.True(t, ok)
		engine, err := newFunc(map[string]any{"local_path": t.TempDir()})
		require.NoError(t, err)
		require.IsType(t, &parquetDestination{}, engine)
		require.NoError(t, engine.Close(context.Background()))
	})

	t.Run("local mode has no store", func(t *testing.T) {
		engine, err := newDestination(map[string]any{"local_path": "/tmp/x", "max_file_size_mb": 0.5})
		require.NoError(t, err)
		parquetEngine := engine.(*parquetDestination)
		require.Nil(t, parquetEngine.store)
		require.Empty(t, parquetEngine.tempRoot)
		require.Equal(t, int64(512*1024), parquetEngine.maxFileBytes)
	})

	t.Run("s3 builds the store and uses the system temp folder", func(t *testing.T) {
		engine, err := newDestination(map[string]any{
			"s3_bucket": "b", "s3_region": "us-east-1", "s3_path": "/p", "local_path": "/ignored",
		})
		require.NoError(t, err)
		parquetEngine := engine.(*parquetDestination)
		require.NotNil(t, parquetEngine.store)
		require.Equal(t, "s3", storeKind(parquetEngine.store))
		require.Equal(t, "p/x", parquetEngine.store.ObjectKey("x"))
		require.Equal(t, os.TempDir(), parquetEngine.tempRoot)
	})

	t.Run("invalid config", func(t *testing.T) {
		_, err := newDestination(map[string]any{"max_file_size_mb": -1})
		require.ErrorContains(t, err, "max_file_size_mb")
		_, err = newDestination("not a config")
		require.Error(t, err)
	})
}

func TestCheck(t *testing.T) {
	ctx := context.Background()

	t.Run("local path is created and writable", func(t *testing.T) {
		directory := filepath.Join(t.TempDir(), "nested", "out")
		require.NoError(t, newLocalDestination(directory).Check(ctx))
		require.DirExists(t, directory)
		entries, err := os.ReadDir(directory)
		require.NoError(t, err)
		require.Empty(t, entries, "the probe file is removed")
	})

	t.Run("local path that is a file", func(t *testing.T) {
		file := filepath.Join(t.TempDir(), "file")
		require.NoError(t, os.WriteFile(file, nil, 0o600))
		require.ErrorContains(t, newLocalDestination(file).Check(ctx), "failed to create path")
	})

	t.Run("no destination", func(t *testing.T) {
		err := (&parquetDestination{config: &Config{}}).Check(ctx)
		require.ErrorContains(t, err, "invalid configuration found")
		require.Equal(t, codeNoDestinationConfigured, errs.From(err).Code)
		require.Equal(t, errs.ConfigInvalid, errs.From(err).Category)
	})

	t.Run("object store writes a test object", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		engine := newS3Destination(t, memoryBucket, "root")
		require.NoError(t, engine.Check(ctx))
		keys := memoryBucket.keys("root/olake_writer_test/")
		require.Len(t, keys, 1)
		require.Equal(t, []byte("write test"), memoryBucket.get(keys[0]))
		require.DirExists(t, engine.tempRoot)
	})

	t.Run("object store write failure", func(t *testing.T) {
		memoryBucket := newMemoryS3()
		engine := newS3Destination(t, memoryBucket, "root")
		memoryBucket.failNextMatch(memoryS3Put, func(string) bool { return true })
		require.ErrorContains(t, engine.Check(ctx), "failed to write test file to s3")
	})
}
