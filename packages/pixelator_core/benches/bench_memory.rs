use divan::Bencher;
use pixelator_core::common::io::create_graph_and_umi_mapping_from_parquet_file;
use pixelator_core::fast_label_propagation::strategies::{
    AssignmentStrategy, DefaultAssignmentStrategy,
};
use std::path::PathBuf;

use pixelator_core::common::node_partitioning::{FastNodePartitioning, NodePartitioning};
use pixelator_core::fast_label_propagation::algorithm::fast_label_propagation;
use pixelator_core::leiden::algorithm::{LeidenOptions, leiden_community_detection};

fn parquet_path(file_name: &str) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("test_data");
    path.push(file_name);
    path
}

/// Peak live heap while building a graph from parquet.
#[divan::bench(sample_count = 1, sample_size = 1)]
fn mem_graph_construction() {
    let path = parquet_path("mix_40cells_0pc.parquet");
    let _ = create_graph_and_umi_mapping_from_parquet_file::<usize>(
        path.to_str().expect("Failed to convert PathBuf to &str"),
    );
}

/// Peak extra heap during FLP; graph load is not counted.
#[divan::bench(sample_count = 1, sample_size = 1)]
fn mem_fast_label_propagation(bencher: Bencher) {
    let path = parquet_path("mix_40cells_0pc.parquet");
    let (_umi_mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<usize>(
        path.to_str().expect("Failed to convert PathBuf to &str"),
    );
    drop(_umi_mapping);
    let partitioning =
        FastNodePartitioning::initialize_with_singlet_partitions(graph.get_num_nodes());
    let assignment_strategy: &dyn AssignmentStrategy<FastNodePartitioning> =
        &DefaultAssignmentStrategy;

    bencher
        .with_inputs(|| partitioning.clone())
        .bench_local_values(|partitioning| {
            fast_label_propagation(&graph, 1, assignment_strategy, partitioning);
        });
}

/// Peak extra heap during Leiden; graph load is not counted.
#[divan::bench(sample_count = 1, sample_size = 1)]
fn mem_leiden_modularity(bencher: Bencher) {
    let path = parquet_path("mix_40cells_1pc.parquet");
    let (_umi_mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<usize>(
        path.to_str().expect("Failed to convert PathBuf to &str"),
    );
    drop(_umi_mapping);
    let options = LeidenOptions {
        resolution: 0.1,
        randomness: 1.0,
        max_iteration: None,
        seed: None,
        merge_threshold: None,
    };

    bencher
        .with_inputs(|| graph.clone())
        .bench_local_values(|graph| leiden_community_detection(graph, None, options));
}
