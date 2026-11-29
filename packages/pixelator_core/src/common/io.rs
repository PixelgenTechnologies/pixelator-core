use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::StringArray;
use arrow::array::{Array, BooleanArray, PrimitiveArray, RecordBatch, UInt64Array};
use arrow::compute;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt64Type};
use itertools::Itertools;
use log::info;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use parquet::file::properties::WriterProperties;

use crate::common::graph::Graph;
use crate::common::node_indexing::UmiToNodeIndexMapping;
use crate::common::node_partitioning::NodePartitioning;
use crate::common::types::{EdgeWeight, NodeIdx, UMI, UMIPair};

pub type IoError = Box<dyn std::error::Error + Send + Sync>;

fn footer_row_count(builder: &ParquetRecordBatchReaderBuilder<File>) -> Result<usize, IoError> {
    let num_rows = builder.metadata().file_metadata().num_rows();
    usize::try_from(num_rows)
        .map_err(|_| format!("Parquet footer reports an invalid row count: {num_rows}").into())
}

fn check_row_count(rows_read: usize, expected_rows: usize) -> Result<(), IoError> {
    if rows_read != expected_rows {
        return Err(format!(
            "Parquet file was only partially read: decoded {rows_read} rows, \
             but the footer reports {expected_rows}"
        )
        .into());
    }
    Ok(())
}

fn umi_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<&'a PrimitiveArray<UInt64Type>, IoError> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| format!("Could not find {name} column in data"))?
        .as_any()
        .downcast_ref::<PrimitiveArray<UInt64Type>>()
        .ok_or_else(|| format!("Column {name} is not UInt64"))?;
    if column.null_count() > 0 {
        return Err(format!("Column {name} contains null values").into());
    }
    Ok(column)
}

/// An iterator that yields UMI pairs from a parquet file one by one.
/// These can be mapped to node indices and used to construct a graph.
///
/// A batch that fails to decode, or a total number of decoded rows that differs
/// from the row count in the parquet footer, is yielded as an `Err`, after which
/// the iterator ends.
pub struct ParquetUMIPairIter {
    reader: ParquetRecordBatchReader,

    expected_rows: usize,
    rows_read: usize,
    finished: bool,

    // Buffers for the currently loaded batch
    // We hold the specific typed arrays to avoid downcasting on every row
    col_src: Option<PrimitiveArray<UInt64Type>>,
    col_dst: Option<PrimitiveArray<UInt64Type>>,

    // Pointers for iteration logic
    current_idx: usize,
    batch_len: usize,
}

impl ParquetUMIPairIter {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self, IoError> {
        let file = File::open(path)?;

        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let expected_rows = footer_row_count(&builder)?;
        let reader = builder.with_batch_size(8192).build()?;

        Ok(Self {
            reader,
            expected_rows,
            rows_read: 0,
            finished: false,
            col_src: None,
            col_dst: None,
            current_idx: 0,
            batch_len: 0,
        })
    }

    /// Number of rows reported by the parquet footer.
    pub fn expected_rows(&self) -> usize {
        self.expected_rows
    }

    /// Returns `Ok(false)` once every row reported by the footer has been read.
    fn load_next_batch(&mut self) -> Result<bool, IoError> {
        let batch = match self.reader.next() {
            Some(batch) => batch?,
            None => {
                check_row_count(self.rows_read, self.expected_rows)?;
                return Ok(false);
            }
        };

        self.col_src = Some(umi_column(&batch, "umi1")?.clone());
        self.col_dst = Some(umi_column(&batch, "umi2")?.clone());

        self.batch_len = batch.num_rows();
        self.rows_read += self.batch_len;
        self.current_idx = 0;
        Ok(true)
    }
}

impl Iterator for ParquetUMIPairIter {
    type Item = Result<UMIPair, IoError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }

        while self.current_idx >= self.batch_len {
            match self.load_next_batch() {
                Ok(true) => {}
                Ok(false) => {
                    self.finished = true;
                    return None;
                }
                Err(err) => {
                    self.finished = true;
                    return Some(Err(err));
                }
            }
        }

        let src = self.col_src.as_ref()?.value(self.current_idx);
        let dst = self.col_dst.as_ref()?.value(self.current_idx);

        self.current_idx += 1;

        Some(Ok((src as UMI, dst as UMI)))
    }
}

/// Write an iterator of record batches to a parquet file at the given path.
///
/// The `properties` argument configures the underlying parquet writer (e.g.
/// compression); pass `None` to use the writer's defaults.
pub fn write_record_batches_to_path<P: AsRef<Path>, I>(
    path: P,
    schema: SchemaRef,
    record_batches: I,
    properties: Option<WriterProperties>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    I: Iterator<Item = RecordBatch>,
{
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, properties)?;

    for batch in record_batches {
        writer.write(&batch)?;
    }

    writer.close()?;
    Ok(())
}

/// Remove crossing edges from the provided edge list and write the result to
/// a new parquet file.
///
/// # Arguments
/// * `input_edgelist_path`: path to the edge list to filtler
/// * `output_path`: path where the resulting filtered edgelist will be written
/// * `node_partitioning`: partitioning to be used for detecting crossing edges
/// * `mapping`: mapping between umis and node indices
///
/// The whole input is decoded and checked against the row count in its parquet
/// footer before `output_path` is created, so an input that cannot be read in
/// full leaves no output behind.
pub fn filter_out_crossing_edges_from_edge_list<PIn: AsRef<Path>, POut: AsRef<Path>, T>(
    input_edgelist_path: &PIn,
    output_path: &POut,
    node_partitioning: &T,
    mapping: &UmiToNodeIndexMapping,
) -> Result<(), IoError>
where
    T: NodePartitioning,
{
    let file = File::open(input_edgelist_path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let expected_rows = footer_row_count(&builder)?;
    let mut fields = builder
        .schema()
        .fields()
        .iter()
        .cloned()
        .collect::<Vec<Arc<Field>>>();
    let reader = builder.with_batch_size(8192).build()?;

    fields.push(Arc::new(Field::new("component", DataType::Utf8, true)));
    let new_schema = Arc::new(Schema::new(fields));
    let mut writer = ArrowWriter::try_new(Vec::new(), new_schema.clone(), None)?;
    let mut rows_read = 0usize;

    for batch in reader {
        let batch = batch?;
        rows_read += batch.num_rows();

        let component1_iter = umi_column(&batch, "umi1")?.values().iter().map(|&umi| {
            node_partitioning
                .get_node_to_partition_map()
                .get(mapping.map_umi_to_node_index(umi as UMI))
                .unwrap_or_else(|| panic!("umi {} not found in umi mapping", umi))
        });

        let component2_iter = umi_column(&batch, "umi2")?.values().iter().map(|&umi| {
            node_partitioning
                .get_node_to_partition_map()
                .get(mapping.map_umi_to_node_index(umi as UMI))
                .unwrap_or_else(|| panic!("umi {} not found in umi mapping", umi))
        });

        let component_col = StringArray::from(
            component1_iter
                .zip(component2_iter)
                .map(|(c1, c2)| if c1 == c2 { Some(c1.to_string()) } else { None })
                .collect::<Vec<Option<String>>>(),
        );

        let mask: BooleanArray = component_col.iter().map(|c| c.is_some()).collect();
        let mut columns = batch.columns().to_vec();
        columns.push(Arc::new(component_col));
        let new_batch = RecordBatch::try_new(new_schema.clone(), columns)?;

        let filtered_batch = compute::filter_record_batch(&new_batch, &mask)?;

        if filtered_batch.num_rows() > 0 {
            writer.write(&filtered_batch)?;
        }
    }

    check_row_count(rows_read, expected_rows)?;

    let encoded = writer.into_inner()?;
    std::fs::write(output_path, encoded)?;

    Ok(())
}

pub fn write_node_partitions_to_parquet<P: AsRef<Path>, T>(
    path: P,
    node_partitioning: &T,
    mapping: &UmiToNodeIndexMapping,
    batch_size: Option<usize>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    T: NodePartitioning,
{
    let schema = Arc::new(Schema::new(vec![
        Field::new("umi", DataType::UInt64, false),
        Field::new("partition_id", DataType::UInt64, false),
    ]));

    let mapping_node_to_partition = node_partitioning
        .get_node_to_partition_map()
        .iter()
        .enumerate()
        .map(|(node_idx, partition_idx)| (mapping.map_node_index_to_umi(node_idx), partition_idx));

    let chunk_size = batch_size.unwrap_or(4096);
    let chunks = mapping_node_to_partition.chunks(chunk_size);

    let record_batches = chunks.into_iter().map(|chunk| {
        let mut umis: Vec<u64> = Vec::with_capacity(chunk_size);
        let mut partitions: Vec<u64> = Vec::with_capacity(chunk_size);

        for (umi, partition) in chunk {
            umis.push(umi as u64);
            partitions.push(*partition as u64);
        }

        let umi_array = Arc::new(UInt64Array::from(umis));
        let partition_array = Arc::new(UInt64Array::from(partitions));

        RecordBatch::try_new(schema.clone(), vec![umi_array, partition_array])
            .expect("Failed to build record batch")
    });

    write_record_batches_to_path(path, schema.clone(), record_batches, None)
}

/// Build a graph and UMI mapping from a parquet edge list.
///
/// # Panics
/// If the edge list cannot be read in full; see
/// [`try_create_graph_and_umi_mapping_from_parquet_file`].
pub fn create_graph_and_umi_mapping_from_parquet_file<T>(
    parquet_file: &str,
) -> (UmiToNodeIndexMapping, Graph<T>)
where
    T: EdgeWeight,
{
    try_create_graph_and_umi_mapping_from_parquet_file(parquet_file)
        .unwrap_or_else(|err| panic!("Failed to read edge list {parquet_file}: {err}"))
}

/// Build a graph and UMI mapping from a parquet edge list.
///
/// Returns an error if any record batch fails to decode or if the number of
/// decoded edges differs from the row count in the parquet footer.
pub fn try_create_graph_and_umi_mapping_from_parquet_file<T>(
    parquet_file: &str,
) -> Result<(UmiToNodeIndexMapping, Graph<T>), IoError>
where
    T: EdgeWeight,
{
    info!("Creating UMI mapping and graph edges...");
    let pairs = ParquetUMIPairIter::new(parquet_file)?;
    // Mean degree about 3, so the node count is near 2E/3.
    let num_pairs = pairs.expected_rows();
    let mut umi_mapping = UmiToNodeIndexMapping::with_capacity(num_pairs.saturating_mul(2) / 3);
    let mut triplets: Vec<(NodeIdx, NodeIdx, T)> = Vec::with_capacity(num_pairs);
    for pair in pairs {
        let (src, dest) = pair?;
        let (src, dest) = (
            umi_mapping.get_or_insert(src),
            umi_mapping.get_or_insert(dest),
        );
        triplets.push((src.min(dest), src.max(dest), T::one()));
    }

    let num_nodes = umi_mapping.get_num_of_nodes();
    info!("Creating graph...");
    let graph = Graph::<T>::from_undirected_triplets(triplets, num_nodes);
    info!(
        "Graph created with {} nodes, {} edge entries, total edge weight {}",
        graph.get_num_nodes(),
        graph.get_edge_entry_count(),
        graph.get_total_edge_weight()
    );
    Ok((umi_mapping, graph))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::common::node_partitioning::FastNodePartitioning;
    use crate::common::types::PartitionId;
    use itertools::izip;
    use parquet::basic::Compression;
    use tempfile::NamedTempFile;

    #[test]
    fn test_filter_edge_list() {
        let test_data = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("test_data/mix_40cells_1pc_1000rows.parquet");
        let (umi_mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<u8>(
            test_data
                .to_str()
                .expect("File name is not a valid UTF-8 string"),
        );
        // Make up partitions based on the mod 4 parity of umis
        let partitioning = FastNodePartitioning::initialize_from_partitions(
            (0..graph.get_num_nodes())
                .map(|node_id| umi_mapping.map_node_index_to_umi(node_id) % 4)
                .collect::<Vec<PartitionId>>(),
        );

        let output_file = NamedTempFile::new().expect("Failed to create tmp file");
        let temp_file = std::fs::File::open(output_file.path()).unwrap();

        let _ = filter_out_crossing_edges_from_edge_list(
            &test_data,
            &output_file,
            &partitioning,
            &umi_mapping,
        );

        let reader_builder = ParquetRecordBatchReaderBuilder::try_new(temp_file).unwrap();
        let reader = reader_builder.build().unwrap();
        assert!(
            reader
                .flat_map(|batch| {
                    let batch = batch.unwrap();
                    let umi1 = batch
                        .column_by_name("umi1")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<PrimitiveArray<UInt64Type>>()
                        .unwrap()
                        .clone();
                    let umi2 = batch
                        .column_by_name("umi2")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<PrimitiveArray<UInt64Type>>()
                        .unwrap()
                        .clone();
                    let component = batch
                        .column_by_name("component")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap()
                        .into_iter()
                        .map(|s| s.unwrap().to_string())
                        .collect::<Vec<String>>();

                    izip!(umi1.into_iter(), umi2.into_iter(), component.into_iter()).collect::<Vec<(
                        Option<u64>,
                        Option<u64>,
                        String,
                    )>>(
                    )
                })
                .map(|(umi1, umi2, component)| (umi1.unwrap(), umi2.unwrap(), component))
                .all(
                    |(umi1, umi2, component)| (umi1 % 4).to_string() == component
                        && (umi2 % 4).to_string() == component
                )
        );
    }

    #[test]
    fn test_write_record_batches_to_path() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::UInt64,
            false,
        )]));

        let batches = vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(UInt64Array::from(vec![1, 2, 3]))],
            )
            .unwrap(),
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(UInt64Array::from(vec![4, 5]))],
            )
            .unwrap(),
        ];

        let output_file = NamedTempFile::new().expect("Failed to create tmp file");

        write_record_batches_to_path(
            output_file.path(),
            schema.clone(),
            batches.into_iter(),
            None,
        )
        .expect("Failed to write record batches");

        let temp_file = std::fs::File::open(output_file.path()).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(temp_file)
            .unwrap()
            .build()
            .unwrap();

        let values = reader
            .flat_map(|batch| {
                batch
                    .unwrap()
                    .column_by_name("value")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .iter()
                    .map(|v| v.unwrap())
                    .collect::<Vec<u64>>()
            })
            .collect::<Vec<u64>>();

        assert_eq!(values, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_write_record_batches_to_path_uses_properties() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::UInt64,
            false,
        )]));

        let batches = vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(UInt64Array::from(vec![1, 2, 3]))],
            )
            .unwrap(),
        ];

        let properties = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();

        let output_file = NamedTempFile::new().expect("Failed to create tmp file");

        write_record_batches_to_path(
            output_file.path(),
            schema.clone(),
            batches.into_iter(),
            Some(properties),
        )
        .expect("Failed to write record batches");

        let temp_file = std::fs::File::open(output_file.path()).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(temp_file).unwrap();

        assert_eq!(
            builder.metadata().row_group(0).column(0).compression(),
            Compression::SNAPPY,
        );
    }
}
