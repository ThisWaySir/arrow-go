// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package parquet_test

import (
    "os"
    "path/filepath"
    "testing"

    "github.com/apache/arrow-go/v18/arrow/memory"
    "github.com/apache/arrow-go/v18/parquet"
    "github.com/apache/arrow-go/v18/parquet/file"
    "github.com/apache/arrow-go/v18/parquet/schema"
    "github.com/stretchr/testify/require"
)

// Minimal round-trip tests for SM4 GCM/CTR modes.

func buildSimpleSchema(t *testing.T) *schema.GroupNode {
    t.Helper()
    fields := make(schema.FieldList, 0)
    fields = append(fields,
        schema.NewInt32Node("int32_field", parquet.Repetitions.Required, -1),
        schema.NewFloat64Node("double_field", parquet.Repetitions.Required, -1),
    )
    grp, err := schema.NewGroupNode("schema", parquet.Repetitions.Required, fields, -1)
    require.NoError(t, err)
    return grp
}

func writeSimpleFile(t *testing.T, path string, sc *schema.GroupNode, wp *parquet.WriterProperties) {
    f, err := os.Create(path)
    require.NoError(t, err)
    defer f.Close()

    w := file.NewParquetWriter(f, sc, file.WithWriterProps(wp))
    defer w.Close()

    rg := w.AppendRowGroup()
    // Column 0: int32
    c0, err := rg.(file.SerialRowGroupWriter).NextColumn()
    require.NoError(t, err)
    iw := c0.(*file.Int32ColumnChunkWriter)
    _, err = iw.WriteBatch([]int32{1, 2, 3}, nil, nil)
    require.NoError(t, err)

    // Column 1: double
    c1, err := rg.(file.SerialRowGroupWriter).NextColumn()
    require.NoError(t, err)
    dw := c1.(*file.Float64ColumnChunkWriter)
    _, err = dw.WriteBatch([]float64{1.5, 2.5, 3.5}, nil, nil)
    require.NoError(t, err)

    require.NoError(t, rg.Close())
}

func readAndAssertSimple(t *testing.T, path string, rp *parquet.ReaderProperties) {
    r, err := file.OpenParquetFile(path, false, file.WithReadProps(rp))
    require.NoError(t, err)
    defer r.Close()

    md := r.MetaData()
    require.EqualValues(t, 1, len(md.RowGroups))
    rg := r.RowGroup(0)

    // int32 column
    c0, err := rg.Column(0)
    require.NoError(t, err)
    ir := c0.(*file.Int32ColumnChunkReader)
    var i32 [3]int32
    rows, vals, err := ir.ReadBatch(3, i32[:], nil, nil)
    require.NoError(t, err)
    require.EqualValues(t, 3, rows)
    require.EqualValues(t, 3, vals)
    require.EqualValues(t, []int32{1, 2, 3}, i32[:])

    // double column
    c1, err := rg.Column(1)
    require.NoError(t, err)
    dr := c1.(*file.Float64ColumnChunkReader)
    var f64 [3]float64
    rows, vals, err = dr.ReadBatch(3, f64[:], nil, nil)
    require.NoError(t, err)
    require.EqualValues(t, 3, rows)
    require.EqualValues(t, 3, vals)
    require.Equal(t, []float64{1.5, 2.5, 3.5}, f64[:])
}

func TestSM4_GCM_UniformEncryptionRoundTrip(t *testing.T) {
    sc := buildSimpleSchema(t)

    // Encrypt all with footer key using SM4-GCM
    encProps := parquet.NewFileEncryptionProperties(FooterEncryptionKey,
        parquet.WithFooterKeyMetadata("kf"),
        parquet.WithAlg(parquet.Sm4Gcm),
    )

    wp := parquet.NewWriterProperties(parquet.WithEncryptionProperties(encProps))

    dir := t.TempDir()
    filePath := filepath.Join(dir, "sm4_gcm_uniform.parquet.encrypted")
    writeSimpleFile(t, filePath, sc, wp)

    // Decrypt with explicit footer key and SM4 override
    rp := parquet.NewReaderProperties(memory.DefaultAllocator)
    rp.FileDecryptProps = parquet.NewFileDecryptionProperties(
        parquet.WithFooterKey(FooterEncryptionKey),
        parquet.WithSm4Decryption(),
    )

    readAndAssertSimple(t, filePath, rp)
}

func TestSM4_CTR_ColumnsAndFooterRoundTrip(t *testing.T) {
    sc := buildSimpleSchema(t)

    // Encrypt columns with their own keys and footer using SM4-CTR
    encryptCols := make(parquet.ColumnPathToEncryptionPropsMap)
    encryptCols["double_field"] = parquet.NewColumnEncryptionProperties("double_field",
        parquet.WithKey(ColumnEncryptionKey1), parquet.WithKeyID("kc1"))
    encryptCols["int32_field"] = parquet.NewColumnEncryptionProperties("int32_field",
        parquet.WithKey(ColumnEncryptionKey2), parquet.WithKeyID("kc2"))

    encProps := parquet.NewFileEncryptionProperties(FooterEncryptionKey,
        parquet.WithFooterKeyMetadata("kf"),
        parquet.WithEncryptedColumns(encryptCols),
        parquet.WithAlg(parquet.Sm4Ctr),
    )

    wp := parquet.NewWriterProperties(parquet.WithEncryptionProperties(encProps))

    dir := t.TempDir()
    filePath := filepath.Join(dir, "sm4_ctr_columns_footer.parquet.encrypted")
    writeSimpleFile(t, filePath, sc, wp)

    // Decrypt with footer key and explicit column keys, using SM4 override
    decCols := parquet.ColumnPathToDecryptionPropsMap{
        "double_field": parquet.NewColumnDecryptionProperties("double_field", parquet.WithDecryptKey(ColumnEncryptionKey1)),
        "int32_field":  parquet.NewColumnDecryptionProperties("int32_field", parquet.WithDecryptKey(ColumnEncryptionKey2)),
    }
    rp := parquet.NewReaderProperties(memory.DefaultAllocator)
    rp.FileDecryptProps = parquet.NewFileDecryptionProperties(
        parquet.WithFooterKey(FooterEncryptionKey),
        parquet.WithColumnKeys(decCols),
        parquet.WithSm4Decryption(),
    )

    readAndAssertSimple(t, filePath, rp)
}
