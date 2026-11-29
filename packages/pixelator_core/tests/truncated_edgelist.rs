//! A parquet edgelist whose footer is intact and whose later row group cannot
//! be decoded must not be loaded or rewritten as a successful partial graph.
//!
//! The reader in `ParquetUMIPairIter` asks for 8192 rows at a time
//! (`packages/pixelator_core/src/common/io.rs`). The fixture's first row group
//! is exactly that long, so one batch decodes, and the next batch is the
//! damaged row group.

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::ffi::OsStrExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::UInt64Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use pixelator_core::common::graph::GraphProperties;
use pixelator_core::common::io::{
    create_graph_and_umi_mapping_from_parquet_file, filter_out_crossing_edges_from_edge_list,
    write_node_partitions_to_parquet,
};
use pixelator_core::common::node_indexing::UmiToNodeIndexMapping;
use pixelator_core::common::node_partitioning::{
    FastNodePartitioning, LeidenNodePartitioning, NodePartitioning,
};
use pixelator_core::fast_label_propagation::algorithm::fast_label_propagation;
use pixelator_core::fast_label_propagation::strategies::{
    AssignmentStrategy, DefaultAssignmentStrategy,
};
use pixelator_core::hybrid_community_detection::algorithm::hybrid_community_detection;
use pixelator_core::leiden::algorithm::leiden;
use pixelator_core::leiden::quality::modularity::Modularity;
use pixelator_core::leiden::weighted_partitioned_graph::WeightedPartitionedGraph;
use tempfile::TempDir;

/// Matches `ParquetRecordBatchReaderBuilder::with_batch_size` in `ParquetUMIPairIter::new`.
const READER_BATCH_ROWS: usize = 8192;
const DAMAGED_ROWS: usize = 64;

struct TruncatedEdgelist {
    _dir: TempDir,
    path: PathBuf,
    footer_rows: i64,
    first_batch_rows: usize,
}

fn write_edgelist(path: &Path, good_rows: usize, damaged_rows: usize) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("umi1", DataType::UInt64, false),
        Field::new("umi2", DataType::UInt64, false),
    ]));
    let properties = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_max_row_group_row_count(Some(good_rows))
        .build();
    let file = File::create(path).expect("create edgelist");
    let mut writer =
        ArrowWriter::try_new(file, schema.clone(), Some(properties)).expect("parquet writer");

    for (start, len) in [(0, good_rows), (good_rows, damaged_rows)] {
        let umi1: Vec<u64> = (start..start + len).map(|i| i as u64).collect();
        let umi2: Vec<u64> = (start..start + len).map(|i| (i + 1) as u64).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(umi1)),
                Arc::new(UInt64Array::from(umi2)),
            ],
        )
        .expect("record batch");
        writer.write(&batch).expect("write row group");
    }
    writer.close().expect("close parquet writer");
}

/// Overwrite every column chunk of `row_group` with non-page bytes. The footer
/// and the earlier row groups stay as they were written.
fn damage_row_group(path: &Path, row_group: usize) {
    let ranges = {
        let file = File::open(path).expect("open edgelist");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("read footer");
        let metadata = builder.metadata();
        let group = metadata.row_group(row_group);
        (0..group.num_columns())
            .map(|col| group.column(col).byte_range())
            .collect::<Vec<_>>()
    };
    let file_len = std::fs::metadata(path).expect("metadata").len();
    let mut file = OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open edgelist for write");
    for (start, len) in ranges {
        assert!(
            start + len < file_len.saturating_sub(8),
            "column chunk overlaps the footer"
        );
        file.seek(SeekFrom::Start(start)).expect("seek");
        file.write_all(&vec![0xff; len as usize])
            .expect("overwrite column chunk");
    }
    file.flush().expect("flush");
}

fn truncated_edgelist() -> TruncatedEdgelist {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("edgelist.parquet");
    write_edgelist(&path, READER_BATCH_ROWS, DAMAGED_ROWS);
    damage_row_group(&path, 1);

    let file = File::open(&path).expect("reopen edgelist");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("footer stays readable");
    let footer_rows = builder.metadata().file_metadata().num_rows();
    assert_eq!(builder.metadata().num_row_groups(), 2);
    assert_eq!(footer_rows, (READER_BATCH_ROWS + DAMAGED_ROWS) as i64);
    let mut reader = builder
        .with_batch_size(READER_BATCH_ROWS)
        .build()
        .expect("reader");

    let first = reader
        .next()
        .expect("a later decode error must not erase the first batch")
        .expect("first row group decodes");
    let first_batch_rows = first.num_rows();
    assert_eq!(first_batch_rows, READER_BATCH_ROWS);
    let later = reader
        .next()
        .expect("damaged row group is a failed batch, not the end of the file");
    assert!(
        later.is_err(),
        "later row group decoded: {later:?}; footer rows {footer_rows}"
    );

    TruncatedEdgelist {
        _dir: dir,
        path,
        footer_rows,
        first_batch_rows,
    }
}

/// Records creates, deletes, renames, and writes under `dir` so a refusal that
/// already published or removed a file still fails.
struct DirWatch {
    fd: i32,
}

impl DirWatch {
    fn new(dir: &Path) -> Self {
        const IN_NONBLOCK: i32 = 0o4000;
        const IN_CLOEXEC: i32 = 0o2000000;
        const IN_MODIFY: u32 = 0x2;
        const IN_ATTRIB: u32 = 0x4;
        const IN_CLOSE_WRITE: u32 = 0x8;
        const IN_MOVED_FROM: u32 = 0x40;
        const IN_MOVED_TO: u32 = 0x80;
        const IN_CREATE: u32 = 0x100;
        const IN_DELETE: u32 = 0x200;
        let fd = unsafe { inotify_init1(IN_CLOEXEC | IN_NONBLOCK) };
        assert!(
            fd >= 0,
            "inotify_init1: {}",
            std::io::Error::last_os_error()
        );
        let mut bytes = dir.as_os_str().as_bytes().to_vec();
        bytes.push(0);
        let wd = unsafe {
            inotify_add_watch(
                fd,
                bytes.as_ptr().cast(),
                IN_MODIFY
                    | IN_ATTRIB
                    | IN_CLOSE_WRITE
                    | IN_MOVED_FROM
                    | IN_MOVED_TO
                    | IN_CREATE
                    | IN_DELETE,
            )
        };
        assert!(
            wd >= 0,
            "inotify_add_watch: {}",
            std::io::Error::last_os_error()
        );
        Self { fd }
    }

    fn events(&self) -> Vec<String> {
        let mut buf = [0u8; 4096];
        let mut events = Vec::new();
        loop {
            let n = unsafe { read(self.fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::WouldBlock {
                    break;
                }
                panic!("inotify read: {err}");
            }
            if n == 0 {
                break;
            }
            let mut off = 0usize;
            let n = n as usize;
            while off + 16 <= n {
                let mask = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap());
                let len = u32::from_ne_bytes(buf[off + 12..off + 16].try_into().unwrap()) as usize;
                let end = off + 16 + len;
                assert!(end <= n, "truncated inotify event");
                let name = String::from_utf8_lossy(&buf[off + 16..end])
                    .trim_end_matches('\0')
                    .to_string();
                // The kernel reports this when the watch itself is removed.
                if mask & 0x8000 == 0 {
                    events.push(format!("mask={mask:#x} name={name}"));
                }
                off = end;
            }
        }
        events
    }
}

impl Drop for DirWatch {
    fn drop(&mut self) {
        unsafe { close(self.fd) };
    }
}

unsafe extern "C" {
    fn inotify_init1(flags: i32) -> i32;
    fn inotify_add_watch(fd: i32, pathname: *const u8, mask: u32) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
}

#[test]
fn filter_out_crossing_edges_refuses_truncated_edgelist_without_writing() {
    let fixture = truncated_edgelist();
    let mut mapping = UmiToNodeIndexMapping::with_capacity(READER_BATCH_ROWS + DAMAGED_ROWS);
    let total_rows = READER_BATCH_ROWS + DAMAGED_ROWS;
    for umi in 0..=total_rows {
        mapping.get_or_insert(umi);
    }
    let partitioning =
        FastNodePartitioning::initialize_with_null_partition(mapping.get_num_of_nodes());

    let out_dir = tempfile::tempdir().expect("output dir");
    let output = out_dir.path().join("filtered.parquet");
    let watch = DirWatch::new(out_dir.path());
    let result =
        filter_out_crossing_edges_from_edge_list(&fixture.path, &output, &partitioning, &mapping);
    let events = watch.events();

    assert!(
        result.is_err() && events.is_empty() && !output.exists(),
        "filter_out_crossing_edges_from_edge_list kept a prefix of a truncated edgelist \
         (footer rows {}, first decoded batch {}). result={result:?}, output_exists={}, \
         directory events={events:?}",
        fixture.footer_rows,
        fixture.first_batch_rows,
        output.exists(),
    );
}

fn refuse_without_publishing(fixture: &TruncatedEdgelist, body: impl FnOnce(&Path)) {
    let out_dir = tempfile::tempdir().expect("output dir");
    let output = out_dir.path().join("partitions.parquet");
    let watch = DirWatch::new(out_dir.path());
    let outcome = catch_unwind(AssertUnwindSafe(|| body(&output)));
    let events = watch.events();
    assert!(
        outcome.is_err() && events.is_empty() && !output.exists(),
        "entry point accepted a truncated edgelist (footer rows {}, first decoded batch {}). \
         refused={}, output_exists={}, directory events={events:?}",
        fixture.footer_rows,
        fixture.first_batch_rows,
        outcome.is_err(),
        output.exists(),
    );
}

#[test]
fn graph_statistics_refuses_truncated_edgelist() {
    let fixture = truncated_edgelist();
    let path = fixture.path.to_str().expect("utf8 path").to_owned();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let (_, graph) = create_graph_and_umi_mapping_from_parquet_file::<u8>(&path);
        GraphProperties::new(&graph)
    }));
    if let Ok(properties) = outcome {
        panic!(
            "graph statistics were returned for a truncated edgelist: \
             nodes={} edge_weight_sum={} components={}; footer rows {}, first decoded batch {}",
            properties.node_count,
            properties.edge_weight_sum,
            properties.n_connected_components,
            fixture.footer_rows,
            fixture.first_batch_rows,
        );
    }
}

#[test]
fn connected_components_refuses_truncated_edgelist_without_writing() {
    let fixture = truncated_edgelist();
    let path = fixture.path.to_str().expect("utf8 path").to_owned();
    refuse_without_publishing(&fixture, |output| {
        let (mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<u8>(&path);
        let partitioning =
            FastNodePartitioning::initialize_from_partitions(graph.connected_components());
        write_node_partitions_to_parquet(output, &partitioning, &mapping, None)
            .expect("write partitions");
    });
}

#[test]
fn label_propagation_refuses_truncated_edgelist_without_writing() {
    let fixture = truncated_edgelist();
    let path = fixture.path.to_str().expect("utf8 path").to_owned();
    refuse_without_publishing(&fixture, |output| {
        let (mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<u8>(&path);
        let partitioning =
            FastNodePartitioning::initialize_with_singlet_partitions(graph.get_num_nodes());
        let strategy: &dyn AssignmentStrategy<FastNodePartitioning> = &DefaultAssignmentStrategy;
        let partitioning = fast_label_propagation(&graph, 1, strategy, partitioning);
        write_node_partitions_to_parquet(output, &partitioning, &mapping, None)
            .expect("write partitions");
    });
}

#[test]
fn leiden_refuses_truncated_edgelist_without_writing() {
    let fixture = truncated_edgelist();
    let path = fixture.path.to_str().expect("utf8 path").to_owned();
    refuse_without_publishing(&fixture, |output| {
        let (mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<usize>(&path);
        let partitioning =
            LeidenNodePartitioning::initialize_with_singlet_partitions(graph.get_num_nodes());
        let quality = Modularity::new(1.0, graph.get_total_edge_weight());
        let mut partitioned =
            WeightedPartitionedGraph::new(graph, partitioning, quality, None, Some(0));
        leiden(&mut partitioned, 0.1, Some(1), None);
        let partitioning = FastNodePartitioning::initialize_from_partitions(
            partitioned.get_ancestor_to_partition_map(),
        );
        write_node_partitions_to_parquet(output, &partitioning, &mapping, None)
            .expect("write partitions");
    });
}

#[test]
fn hybrid_community_detection_refuses_truncated_edgelist_without_writing() {
    let fixture = truncated_edgelist();
    let path = fixture.path.to_str().expect("utf8 path").to_owned();
    refuse_without_publishing(&fixture, |output| {
        let (mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<u8>(&path);
        let quality = Modularity::new(1.0, graph.get_total_edge_weight());
        let (partitioning, _, _) =
            hybrid_community_detection(graph, quality, 0.1, Some(0), Some(1), 1, false, false);
        filter_out_crossing_edges_from_edge_list(&path, &output, &partitioning, &mapping)
            .expect("write filtered edgelist");
    });
}
