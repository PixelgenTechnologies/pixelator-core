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
use rayon::prelude::*;

use crate::common::cancellation::checkpoint;
use crate::common::graph::Graph;
use crate::common::node_indexing::UmiToNodeIndexMapping;
use crate::common::node_partitioning::NodePartitioning;
use crate::common::types::{EdgeWeight, NodeIdx, UMI, UMIPair};

/// An iterator that yields UMI pairs from a parquet file one by one.
/// These can be mapped to node indices and used to construct a graph.
pub struct ParquetUMIPairIter {
    reader: ParquetRecordBatchReader,

    expected_size: i64,

    // Buffers for the currently loaded batch
    // We hold the specific typed arrays to avoid downcasting on every row
    col_src: Option<PrimitiveArray<UInt64Type>>,
    col_dst: Option<PrimitiveArray<UInt64Type>>,

    // Pointers for iteration logic
    current_idx: usize,
    batch_len: usize,
}

impl ParquetUMIPairIter {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let file = File::open(path)?;

        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let num_rows = builder.metadata().file_metadata().num_rows();
        let reader = builder.with_batch_size(8192).build()?;

        Ok(Self {
            reader,
            expected_size: num_rows,
            col_src: None,
            col_dst: None,
            current_idx: 0,
            batch_len: 0,
        })
    }

    fn load_next_batch(&mut self) -> bool {
        match self.reader.next() {
            Some(Ok(batch)) => {
                let src_array = batch
                    .column_by_name("umi1")
                    .expect("Could not find umi1 column in data")
                    .as_any()
                    .downcast_ref::<PrimitiveArray<UInt64Type>>()
                    .expect("Column umi1 is not UInt64");

                let dst_array = batch
                    .column_by_name("umi2")
                    .expect("Could not find umi2 column in data")
                    .as_any()
                    .downcast_ref::<PrimitiveArray<UInt64Type>>()
                    .expect("Column umi2 is not UInt64");

                // `PrimitiveArray::value` ignores the validity bitmap and returns the
                // (typically zero) slot of a null, which would silently merge unrelated
                // nodes into a fake UMI 0.
                assert_eq!(
                    src_array.null_count(),
                    0,
                    "umi1 column contains null values"
                );
                assert_eq!(
                    dst_array.null_count(),
                    0,
                    "umi2 column contains null values"
                );

                self.col_src = Some(src_array.clone());
                self.col_dst = Some(dst_array.clone());

                self.batch_len = batch.num_rows();
                self.current_idx = 0;
                true
            }
            // A batch that cannot be decoded must not look like the end of the file, or the
            // graph would silently be built from the rows read so far.
            Some(Err(e)) => panic!("failed to read edgelist batch: {e}"),
            None => false,
        }
    }
}

impl Iterator for ParquetUMIPairIter {
    type Item = UMIPair;

    fn next(&mut self) -> Option<Self::Item> {
        // If we are at the end of the current batch, load the next one
        if self.current_idx >= self.batch_len && !self.load_next_batch() {
            return None; // No more batches
        }

        let src = self.col_src.as_ref()?.value(self.current_idx);
        let dst = self.col_dst.as_ref()?.value(self.current_idx);

        self.current_idx += 1;

        Some((src as UMI, dst as UMI))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.expected_size as usize;
        (len, Some(len))
    }
}

impl ExactSizeIterator for ParquetUMIPairIter {}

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
pub fn filter_out_crossing_edges_from_edge_list<PIn: AsRef<Path>, POut: AsRef<Path>, T>(
    input_edgelist_path: &PIn,
    output_path: &POut,
    node_partitioning: &T,
    mapping: &UmiToNodeIndexMapping,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    T: NodePartitioning,
{
    let file = File::open(input_edgelist_path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let mut fields = builder
        .schema()
        .fields()
        .iter()
        .cloned()
        .collect::<Vec<Arc<Field>>>();
    let reader = builder.with_batch_size(8192).build()?;

    let output_file = File::create(output_path)?;
    fields.push(Arc::new(Field::new("component", DataType::Utf8, true)));
    let new_schema = Arc::new(Schema::new(fields));
    let mut writer = ArrowWriter::try_new(output_file, new_schema.clone(), None)?;

    for batch in reader {
        let batch = batch.expect("failed to read edgelist batch");
        let component1_iter = batch
            .column_by_name("umi1")
            .expect("Could not find umi1 column in data")
            .as_any()
            .downcast_ref::<PrimitiveArray<UInt64Type>>()
            .expect("Column umi1 is not UInt64")
            .iter()
            .map(|umi| {
                let umi = umi.expect("umi1 column contains null values");
                node_partitioning
                    .get_node_to_partition_map()
                    .get(mapping.map_umi_to_node_index(umi as UMI))
                    .unwrap_or_else(|| panic!("umi {} not found in umi mapping", umi))
            });

        let component2_iter = batch
            .column_by_name("umi2")
            .expect("Could not find umi2 column in data")
            .as_any()
            .downcast_ref::<PrimitiveArray<UInt64Type>>()
            .expect("Column umi2 is not UInt64")
            .iter()
            .map(|umi| {
                let umi = umi.expect("umi2 column contains null values");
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

    writer.close()?;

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

pub fn create_graph_and_umi_mapping_from_parquet_file<T>(
    parquet_file: &str,
) -> (UmiToNodeIndexMapping, Graph<T>)
where
    T: EdgeWeight,
{
    info!("Creating UMI mapping and graph edges...");
    let pairs = ParquetUMIPairIter::new(parquet_file).expect("Failed to create ParquetUMIPairIter");
    // Mean degree about 3, so the node count is near 2E/3.
    let num_pairs = pairs.size_hint().0;
    let mut umi_mapping = UmiToNodeIndexMapping::with_capacity(num_pairs.saturating_mul(2) / 3);
    let triplets: Vec<(NodeIdx, NodeIdx, T)> = pairs
        .map(|(src, dest)| {
            let (src, dest) = (
                umi_mapping.get_or_insert(src),
                umi_mapping.get_or_insert(dest),
            );
            (src.min(dest), src.max(dest), T::one())
        })
        .collect();

    let num_nodes = umi_mapping.get_num_of_nodes();
    info!("Creating graph...");
    let graph = Graph::<T>::from_undirected_triplets(triplets, num_nodes);
    info!(
        "Graph created with {} nodes, {} edge entries, total edge weight {}",
        graph.get_num_nodes(),
        graph.get_edge_entry_count(),
        graph.get_total_edge_weight()
    );
    (umi_mapping, graph)
}

/// Builds a graph and its UMI mapping from an in-memory list of UMI pairs.
///
/// Each pair is one undirected edge, and repeated pairs add up to a higher edge weight, as with
/// [`create_graph_and_umi_mapping_from_parquet_file`]. Node indices depend only on the set of
/// edges, not on the order of the pairs or on which UMI of a pair comes first, so the same edges
/// always give the same graph and mapping.
///
/// Peak memory is higher than with the Parquet-based constructor, since `umi_pairs` is still held
/// while the graph's edge buffer is built. Prefer the Parquet-based one for full-size edge lists.
pub fn create_graph_and_umi_mapping_from_umi_pairs<T>(
    mut umi_pairs: Vec<UMIPair>,
) -> (UmiToNodeIndexMapping, Graph<T>)
where
    T: EdgeWeight,
{
    // Node indices are assigned in order of first appearance, so canonicalize the orientation
    // and sort the pairs to make the indexing independent of the input order.
    umi_pairs
        .par_iter_mut()
        .for_each(|pair| *pair = (pair.0.min(pair.1), pair.0.max(pair.1)));
    umi_pairs.par_sort_unstable();
    checkpoint();

    // Mean degree about 3, so the node count is near 2E/3.
    let mut umi_mapping = UmiToNodeIndexMapping::with_capacity(umi_pairs.len() * 2 / 3);
    let triplets: Vec<(NodeIdx, NodeIdx, T)> = umi_pairs
        .into_iter()
        .map(|(src, dest)| {
            let (src, dest) = (
                umi_mapping.get_or_insert(src),
                umi_mapping.get_or_insert(dest),
            );
            (src.min(dest), src.max(dest), T::one())
        })
        .collect();

    let num_nodes = umi_mapping.get_num_of_nodes();
    let graph = Graph::<T>::from_undirected_triplets(triplets, num_nodes);
    checkpoint();
    (umi_mapping, graph)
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

    /// Writes a nullable two-row edgelist to a temporary file.
    fn write_edgelist(umi1: Vec<Option<u64>>, umi2: Vec<Option<u64>>) -> NamedTempFile {
        let schema = Arc::new(Schema::new(vec![
            Field::new("umi1", DataType::UInt64, true),
            Field::new("umi2", DataType::UInt64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(umi1)),
                Arc::new(UInt64Array::from(umi2)),
            ],
        )
        .unwrap();
        let file = NamedTempFile::new().expect("Failed to create tmp file");
        write_record_batches_to_path(file.path(), schema, std::iter::once(batch), None)
            .expect("Failed to write edgelist");
        file
    }

    #[test]
    fn test_graph_from_edgelist_without_nulls() {
        let file = write_edgelist(vec![Some(1), Some(2)], vec![Some(2), Some(3)]);
        let (_, graph) =
            create_graph_and_umi_mapping_from_parquet_file::<u8>(file.path().to_str().unwrap());
        assert_eq!(graph.get_num_nodes(), 3);
    }

    #[test]
    #[should_panic(expected = "umi1 column contains null values")]
    fn test_graph_from_edgelist_panics_on_null_umi1() {
        let file = write_edgelist(vec![Some(1), None], vec![Some(2), Some(3)]);
        create_graph_and_umi_mapping_from_parquet_file::<u8>(file.path().to_str().unwrap());
    }

    #[test]
    #[should_panic(expected = "umi2 column contains null values")]
    fn test_graph_from_edgelist_panics_on_null_umi2() {
        let file = write_edgelist(vec![Some(1), Some(2)], vec![Some(2), None]);
        create_graph_and_umi_mapping_from_parquet_file::<u8>(file.path().to_str().unwrap());
    }

    /// Writes a four-row edgelist in two row groups, then overwrites the `umi1` column
    /// chunk of the second one. The footer stays readable, but that row group cannot be
    /// decoded.
    fn write_edgelist_with_damaged_row_group() -> NamedTempFile {
        let schema = Arc::new(Schema::new(vec![
            Field::new("umi1", DataType::UInt64, false),
            Field::new("umi2", DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![1, 2, 3, 4])),
                Arc::new(UInt64Array::from(vec![2, 3, 4, 5])),
            ],
        )
        .unwrap();
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .build();
        let file = NamedTempFile::new().expect("Failed to create tmp file");
        write_record_batches_to_path(
            file.path(),
            schema,
            std::iter::once(batch),
            Some(properties),
        )
        .expect("Failed to write edgelist");

        let metadata = ParquetRecordBatchReaderBuilder::try_new(File::open(file.path()).unwrap())
            .unwrap()
            .metadata()
            .clone();
        assert_eq!(metadata.num_row_groups(), 2);
        let (start, len) = metadata.row_group(1).column(0).byte_range();

        let mut bytes = std::fs::read(file.path()).unwrap();
        bytes[start as usize..(start + len) as usize].fill(0xFF);
        std::fs::write(file.path(), bytes).unwrap();
        file
    }

    #[test]
    #[should_panic(expected = "failed to read edgelist batch")]
    fn test_graph_from_edgelist_panics_on_unreadable_batch() {
        let file = write_edgelist_with_damaged_row_group();
        create_graph_and_umi_mapping_from_parquet_file::<u8>(file.path().to_str().unwrap());
    }

    #[test]
    #[should_panic(expected = "failed to read edgelist batch")]
    fn test_filter_edge_list_panics_on_unreadable_batch() {
        // The mapping comes from an intact copy of the same UMIs, as the export is
        // normally run after the graph has been built.
        let intact = write_edgelist(
            vec![Some(1), Some(2), Some(3), Some(4)],
            vec![Some(2), Some(3), Some(4), Some(5)],
        );
        let (umi_mapping, graph) =
            create_graph_and_umi_mapping_from_parquet_file::<u8>(intact.path().to_str().unwrap());
        let partitioning =
            FastNodePartitioning::initialize_with_singlet_partitions(graph.get_num_nodes());

        let damaged = write_edgelist_with_damaged_row_group();
        let output = NamedTempFile::new().expect("Failed to create tmp file");
        let _ = filter_out_crossing_edges_from_edge_list(
            &damaged.path(),
            &output.path(),
            &partitioning,
            &umi_mapping,
        );
    }

    #[test]
    fn test_create_graph_from_umi_pairs_ignores_order_and_orientation() {
        let pairs = vec![(30, 10), (10, 20), (10, 30), (20, 40)];
        let shuffled = vec![(40, 20), (10, 30), (20, 10), (10, 30)];

        let (mapping, graph) = create_graph_and_umi_mapping_from_umi_pairs::<usize>(pairs);
        let (other_mapping, other_graph) =
            create_graph_and_umi_mapping_from_umi_pairs::<usize>(shuffled);

        let umis = |m: &UmiToNodeIndexMapping| {
            (0..m.get_num_of_nodes())
                .map(|i| m.map_node_index_to_umi(i))
                .collect::<Vec<_>>()
        };
        assert_eq!(umis(&mapping), vec![10, 20, 30, 40]);
        assert_eq!(umis(&mapping), umis(&other_mapping));
        assert_eq!(graph.get_total_edge_weight(), 4);
        for (a, b) in [(10, 30), (10, 20), (20, 40)] {
            let (a, b) = (
                mapping.map_umi_to_node_index(a),
                mapping.map_umi_to_node_index(b),
            );
            assert_eq!(
                graph.get_edge_weight(a, b),
                other_graph.get_edge_weight(a, b)
            );
        }
        let (n10, n30) = (
            mapping.map_umi_to_node_index(10),
            mapping.map_umi_to_node_index(30),
        );
        assert_eq!(graph.get_edge_weight(n10, n30), Some(2));
    }

    #[test]
    fn test_create_graph_from_umi_pairs_empty() {
        let (mapping, graph) = create_graph_and_umi_mapping_from_umi_pairs::<usize>(Vec::new());
        assert_eq!(mapping.get_num_of_nodes(), 0);
        assert_eq!(graph.get_num_nodes(), 0);
    }
}
