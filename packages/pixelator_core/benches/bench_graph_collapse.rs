use std::sync::OnceLock;

use divan::Bencher;
use divan::counter::ItemsCount;
use pixelator_core::common::graph::Graph;
use pixelator_core::common::io::create_graph_and_umi_mapping_from_parquet_file;
use pixelator_core::common::node_indexing::UmiToNodeIndexMapping;
use pixelator_core::common::types::NodeIdx;
use pixelator_core::graph_collapse::{
    DistanceMetric, bounded_even_breadth_first_search_iter, find_collapse_target, graph_collapse,
};
use rayon::ThreadPoolBuilder;

/// 40-cell edgelist with no crossing edges, bundled under `test_data`.
const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/test_data/mix_40cells_0pc.parquet"
);
const BOUNDS: [usize; 3] = [2, 4, 6];
const THREADS: usize = 8;
/// The Python collapse's default distance check.
const DEFAULT_METRIC: DistanceMetric = DistanceMetric::Levenshtein(2);
/// Nodes above this degree are not searched, as in the default collapse.
const MAX_DEGREE: usize = 1;

struct Dataset {
    graph: Graph<usize>,
    mapping: UmiToNodeIndexMapping,
}

fn dataset() -> &'static Dataset {
    static DATASET: OnceLock<Dataset> = OnceLock::new();
    DATASET.get_or_init(|| {
        let (mapping, graph) = create_graph_and_umi_mapping_from_parquet_file::<usize>(PATH);
        Dataset { graph, mapping }
    })
}

/// Nodes of degree at most `MAX_DEGREE`, the starts `find_collapse_target`
/// searches from.
fn start_nodes() -> &'static [NodeIdx] {
    static START_NODES: OnceLock<Vec<NodeIdx>> = OnceLock::new();
    START_NODES.get_or_init(|| {
        dataset()
            .graph
            .get_degrees()
            .iter()
            .enumerate()
            .filter_map(|(node_id, &degree)| (degree <= MAX_DEGREE).then_some(node_id))
            .collect()
    })
}

/// `graph_collapse` parallelizes over start nodes on the current Rayon pool.
/// A local pool keeps that at `THREADS` instead of the CPU count or
/// `RAYON_NUM_THREADS`.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .num_threads(THREADS)
            .build()
            .expect("rayon thread pool")
    })
}

/// Exhaust the even-distance BFS from every start node. The parquet load and
/// the start node list are built once, outside the timed closure.
#[divan::bench(args = BOUNDS, sample_count = 3)]
fn bench_bounded_even_breadth_first_search(bencher: Bencher, bound: usize) {
    let graph = &dataset().graph;
    let start_nodes = start_nodes();

    bencher
        .counter(ItemsCount::new(start_nodes.len()))
        .bench_local(|| {
            let mut scratch = Default::default();
            let found: usize = start_nodes
                .iter()
                .map(|&node| {
                    bounded_even_breadth_first_search_iter(graph, node, Some(bound), &mut scratch)
                        .count()
                })
                .sum();
            divan::black_box(found)
        });
}

/// First match within two edits and the bound, for every start node. Stops at that
/// match, unlike `bounded_even_breadth_first_search`, which exhausts the bound.
#[divan::bench(args = BOUNDS, sample_count = 3)]
fn bench_find_collapse_target(bencher: Bencher, bound: usize) {
    let dataset = dataset();
    let start_nodes = start_nodes();

    bencher
        .counter(ItemsCount::new(start_nodes.len()))
        .bench_local(|| {
            let mut scratch = Default::default();
            let found: usize = start_nodes
                .iter()
                .filter(|&&node| {
                    find_collapse_target(
                        &dataset.graph,
                        &dataset.mapping,
                        node,
                        bound,
                        DEFAULT_METRIC,
                        &mut scratch,
                    )
                    .is_some()
                })
                .count();
            divan::black_box(found)
        });
}

/// Full collapse: the target search plus chain flattening and loop breaking.
#[divan::bench(args = BOUNDS, sample_count = 3)]
fn bench_graph_collapse(bencher: Bencher, bound: usize) {
    collapse_with(bencher, bound, DEFAULT_METRIC);
}

/// Full collapse with the Hamming ≤ 2 check, to compare with
/// `bench_graph_collapse`.
#[divan::bench(args = BOUNDS, sample_count = 3)]
fn bench_graph_collapse_hamming(bencher: Bencher, bound: usize) {
    collapse_with(bencher, bound, DistanceMetric::Hamming(2));
}

fn collapse_with(bencher: Bencher, bound: usize, metric: DistanceMetric) {
    let dataset = dataset();
    let start_nodes = start_nodes();
    let pool = pool();

    bencher
        .counter(ItemsCount::new(start_nodes.len()))
        .bench_local(|| {
            pool.install(|| {
                let (targets, _stats) =
                    graph_collapse(&dataset.graph, &dataset.mapping, bound, metric, MAX_DEGREE);
                divan::black_box(targets.len())
            })
        });
}
