//! Bindings for graph statistics, connected components, and community detection.
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use pixelator_core::common::cancellation::{checkpoint, run_with, CancellationToken};
use pixelator_core::common::io::{
    create_graph_and_umi_mapping_from_parquet_file, filter_out_crossing_edges_from_edge_list,
    write_node_partitions_to_parquet,
};

use pixelator_core::common::graph::{Graph, GraphProperties};
use pixelator_core::common::node_indexing::UmiToNodeIndexMapping;
use pixelator_core::common::node_partitioning::{
    FastNodePartitioning, LeidenNodePartitioning, NodePartitioning,
};
use pixelator_core::fast_label_propagation::algorithm::fast_label_propagation;
use pixelator_core::fast_label_propagation::strategies::{
    AssignmentStrategy, DefaultAssignmentStrategy,
};
use pixelator_core::hybrid_community_detection::algorithm::hybrid_community_detection;
use pixelator_core::leiden::algorithm::{leiden, ThresholdOptions};
use pixelator_core::leiden::quality::modularity::Modularity;
use pixelator_core::leiden::weighted_partitioned_graph::WeightedPartitionedGraph;

use log::debug;

use rustc_hash::FxHashMap as HashMap;

use paste::paste;

/// How often the calling thread wakes up to let Python handle signals such as Ctrl+C.
const SIGNAL_CHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Guard that marks the worker finished and wakes the waiting thread on drop,
/// including if the worker unwinds.
struct NotifyOnDrop<'a> {
    done: &'a (Mutex<bool>, Condvar),
}

impl Drop for NotifyOnDrop<'_> {
    fn drop(&mut self) {
        let (lock, cvar) = self.done;
        let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
        *finished = true;
        cvar.notify_one();
    }
}

/// Runs `job` on a worker thread with the GIL released, and returns what it produced.
///
/// Meanwhile the calling thread wakes up every [`SIGNAL_CHECK_INTERVAL`] (or immediately when
/// the worker finishes) to run Python's signal handlers. If one raises, e.g. `KeyboardInterrupt`
/// on Ctrl+C, the worker's [`CancellationToken`] is cancelled, the worker is waited for, and the
/// handler's exception is returned. The algorithms stop at their next
/// [`checkpoint`](pixelator_core::common::cancellation::checkpoint).
fn detach_io<T: Send>(
    py: Python<'_>,
    job: impl FnOnce() -> Result<T, Box<dyn std::error::Error + Send + Sync>> + Send,
) -> PyResult<T> {
    let cancel = CancellationToken::new();
    let done = (Mutex::new(false), Condvar::new());

    std::thread::scope(|scope| {
        let worker = {
            let cancel = cancel.clone();
            let done = &done;
            scope.spawn(move || {
                let _notify = NotifyOnDrop { done };
                debug!("Entering detached Rust execution");
                let res = run_with(cancel, job).unwrap_or_else(|cancelled| Err(cancelled.into()));
                debug!("Exiting detached Rust execution");
                res
            })
        };

        loop {
            let finished = py.detach(|| {
                let (lock, cvar) = &done;
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                if *guard {
                    return true;
                }
                let (guard, _) = cvar
                    .wait_timeout(guard, SIGNAL_CHECK_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner());
                *guard
            });

            if finished {
                break;
            }

            if let Err(err) = py.check_signals() {
                cancel.cancel();
                let _ = py.detach(|| worker.join());
                return Err(err);
            }
        }

        match py.detach(|| worker.join()) {
            Ok(res) => {
                res.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{:?}", e)))
            }
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

fn parse_merge_threshold(
    merge_edge_threshold: Option<usize>,
    merge_edge_threshold_relative: Option<f64>,
) -> PyResult<Option<ThresholdOptions>> {
    match (merge_edge_threshold, merge_edge_threshold_relative) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "`merge_edge_threshold` and `merge_edge_threshold_relative` cannot both be used at the same time",
        )),
        (Some(v), None) => Ok(Some(ThresholdOptions::Absolute(v))),
        (None, Some(v)) => Ok(Some(ThresholdOptions::Relative(v))),
        (None, None) => Ok(None),
    }
}

///
/// Finds graph statistics from an edge list stored in a Parquet file.
///
/// # Arguments
/// * `parquet_file` - Path to the Parquet file containing the edge list.
///
/// # Returns
/// A tuple containing:
/// * Number of nodes
/// * Number of edges
/// * Number of connected components
/// * Fraction of nodes in the largest connected component
///
#[pyfunction]
pub fn find_graph_statistics(
    py: Python<'_>,
    parquet_file: &str,
) -> PyResult<(usize, usize, usize, f64)> {
    detach_io(py, || {
        let (_, graph) = create_graph_and_umi_mapping_from_parquet_file::<usize>(parquet_file);
        let graph_properties = GraphProperties::new(&graph);

        Ok((
            graph_properties.node_count,
            graph_properties.edge_weight_sum,
            graph_properties.n_connected_components,
            graph_properties.fraction_in_largest_component,
        ))
    })
}

/// Generate a Python equivalent of a Rust dataclass, including a `from` method to convert between
/// the two
///
/// NB: unfortunately you need to input all the fields and their type, since macros cannot fetch
/// data other than what is provided to them. This macro prevents you from having to write the
/// fields again in the from function.
macro_rules! py_dataclass {
    ($name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        paste! {
            #[pyo3::pyclass(get_all)]
            pub struct [<Py $name>] {
                $(
                    pub $field: $ty
                ),*
            }

            impl From<$name> for [<Py $name>] {
                fn from($name { $($field),* }: $name) -> Self {
                    Self { $($field),* }
                }
            }
        }
    };
}

py_dataclass!(GraphProperties {
    edge_weight_sum: usize,
    node_count: usize,
    n_connected_components: usize,
    fraction_in_largest_component: f64,
    stranded_nodes: usize,
    component_size_distribution: HashMap<usize, usize>,
});

/// Finds community partitioning by combining Fast Label Propagation (FLP), graph aggregation,
/// and optionally the Leiden algorithm for multiplet recovery.
///
/// # Arguments
/// * `parquet_file` - Path to the Parquet file containing the edge list.
/// * `resolution` - Resolution parameter for the modularity quality function used in the Leiden
/// algorithm. Larger values tend to yield smaller communities.
/// * `output` - Path to the filtered edge-list Parquet file to write. Default is
///   `filtered_edge_list.parquet`.
/// * `flp_epochs` - Number of full passes of FLP on the original graph before aggregation.
///   Default is 1.
/// * `randomness` - Randomness of Leiden node moves when `multiplet_recovery` is true. Low values
///   favor moves that improve quality; higher values allow suboptimal moves and can help escape
///   local minima at the cost of convergence speed. Default is 0.1.
/// * `seed` - Seed for the random number generator in the weighted partitioned graph (aggregation
///   and Leiden). If `None`, the implementation uses a default seed of 0.
/// * `max_iteration` - Maximum number of Leiden iterations when `multiplet_recovery` is true.
///   In most cases the algorithm stops earlier once converged.
/// * `multiplet_recovery` - If true, runs Leiden on the aggregated graph after FLP. If false,
///   the pipeline stops after aggregation and the last statistics tuple matches the aggregated
///   state without a Leiden refinement pass.
///
/// # Returns
/// A tuple containing:
/// * The path to the written Parquet file (same as `output`, or the default path).
/// * Graph statistics on the input graph before multiplet recovery (pre-FLP).
/// * Graph statistics after FLP and aggregation.
/// * Graph statistics after Leiden when `multiplet_recovery` is true, otherwise graph
///   statistics after aggregation.
///
/// The node partitioning is written in a Parquet file as specified by the `output` parameter.
#[pyfunction(signature = (
    parquet_file,
    resolution,
    multiplet_recovery,
    output="filtered_edge_list.parquet",
    flp_epochs=1,
    randomness=0.1,
    seed=None,
    max_iteration=None
))]
#[allow(clippy::too_many_arguments)]
pub fn run_hybrid_community_detection(
    py: Python<'_>,
    parquet_file: &str,
    resolution: f64,
    multiplet_recovery: bool,
    output: &str,
    flp_epochs: u64,
    randomness: f64,
    seed: Option<u64>,
    max_iteration: Option<usize>,
) -> PyResult<(
    String,
    PyGraphProperties,
    PyGraphProperties,
    PyGraphProperties,
)> {
    detach_io(py, || {
        let (umi_mapping, graph) =
            create_graph_and_umi_mapping_from_parquet_file::<usize>(parquet_file);
        checkpoint();
        let quality_function = Modularity::new(resolution, graph.get_total_edge_weight());

        let pre_recovery_properties = GraphProperties::new(&graph);

        let (node_partition, post_flp_statistics, post_leiden_statistics) =
            hybrid_community_detection(
                graph,
                quality_function,
                randomness,
                seed,
                max_iteration,
                flp_epochs,
                false,
                multiplet_recovery,
            );

        // NB: technically, crossing edges are not removed from the graph until the edge list is saved
        // to parquet. The statistics below are adjusted to exclude such crossing edges.
        let post_flp_properties = GraphProperties::from(post_flp_statistics);
        let post_recovery_properties = GraphProperties::from(post_leiden_statistics);

        debug!("Writing data to parquet {}", output);
        filter_out_crossing_edges_from_edge_list(
            &parquet_file,
            &output,
            &node_partition,
            &umi_mapping,
        )?;

        Ok((
            output.to_string(),
            PyGraphProperties::from(pre_recovery_properties),
            PyGraphProperties::from(post_flp_properties),
            PyGraphProperties::from(post_recovery_properties),
        ))
    })
}

/// Finds the connected components of a graph given as an edge list.
///
/// # Arguments
/// * `umi1` - 1-D uint64 numpy array with the 2-bit-encoded `umi1` of each edge.
/// * `umi2` - 1-D uint64 numpy array with the 2-bit-encoded `umi2` of each edge. Must have the
///   same length as `umi1`.
///
/// # Returns
/// A dict of two equally long 1-D uint64 numpy arrays, with one entry per distinct UMI:
/// * `umis` - The UMIs.
/// * `components` - The id of the connected component of each UMI. Ids are `0..n_components`
///   and carry no meaning beyond telling components apart.
///
/// The entries are in a deterministic order that does not depend on the order of the input
/// edges, but they are not sorted by UMI.
///
/// # Raises
/// * `ValueError` - If `umi1` and `umi2` have different lengths.
#[pyfunction(signature = (umi1, umi2))]
pub fn run_connected_components<'py>(
    py: Python<'py>,
    umi1: PyReadonlyArray1<'py, u64>,
    umi2: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (umi1, umi2) = (umi1.as_array(), umi2.as_array());
    if umi1.len() != umi2.len() {
        return Err(PyValueError::new_err(format!(
            "umi1 and umi2 must have the same length, got {} and {}",
            umi1.len(),
            umi2.len(),
        )));
    }
    let mut umi_pairs: Vec<(usize, usize)> = umi1
        .iter()
        .zip(umi2.iter())
        .map(|(&umi1, &umi2)| (umi1 as usize, umi2 as usize))
        .collect();
    let (umis, components) = detach_io(py, || {
        umi_pairs.par_sort_unstable(); // Makes result deterministic

        let umi_mapping = UmiToNodeIndexMapping::from_umi_pairs(umi_pairs.iter().copied());
        let num_nodes = umi_mapping.get_num_of_nodes();
        let edges = umi_mapping.map_umi_pair_iterator_to_edge(umi_pairs);
        let graph = Graph::<usize>::from_edges(edges, num_nodes);

        let umis: Vec<u64> = (0..num_nodes)
            .map(|node_id| umi_mapping.map_node_index_to_umi(node_id) as u64)
            .collect();
        let components: Vec<usize> = graph.connected_components();
        Ok((umis, components))
    })?;

    let out = PyDict::new(py);
    out.set_item("umis", umis.into_pyarray(py))?;
    out.set_item("components", components.into_pyarray(py))?;

    Ok(out)
}

/// Finds community partitioning using the Fast Label Propagation (FLP) algorithm.
///
/// # Arguments
/// * `parquet_file` - Path to the Parquet file containing the edge list.
/// * `epochs` - Number of times FLP is run. Default is once.
/// * `output` - Path to the output parquet file. Default is `node_partitions.parquet`.
///
/// # Returns
/// * The number of partitions
///
/// The node partitioning is written in a Parquet file as specified by the `output` parameter.
#[pyfunction(signature = (
    parquet_file,
    epochs=1,
    output="node_partitions.parquet"
))]
pub fn run_label_propagation(
    py: Python<'_>,
    parquet_file: &str,
    epochs: u64,
    output: &str,
) -> PyResult<usize> {
    detach_io(py, || {
        let (umi_mapping, graph) =
            create_graph_and_umi_mapping_from_parquet_file::<usize>(parquet_file);
        checkpoint();

        let node_partition =
            FastNodePartitioning::initialize_with_singlet_partitions(graph.get_num_nodes());
        let assignment_strategy: &dyn AssignmentStrategy<_> = &DefaultAssignmentStrategy;

        let node_partition =
            fast_label_propagation(&graph, epochs, assignment_strategy, node_partition);

        write_node_partitions_to_parquet(output, &node_partition, &umi_mapping, None)?;

        Ok(node_partition.num_partitions())
    })
}

/// Finds community partitioning using the Leiden algorithm
///
/// # Arguments
/// * `parquet_file` - Path to the Parquet file containing the edge list.
/// * `max_iteration` - maximum number of iterations to perform. NB: in most cases the algorithm
/// should converge and stop by itself.
/// * `partition` - initial node partitioning to use. If not provided, singlet partitions will be
/// used. Supplied ids are renumbered to `0..k-1` in sorted label order before Leiden runs;
/// nodes that shared a label still share one.
/// * `resolution` - resolution to use in the quality function. The larger the resolution, the
/// smaller the resulting communities will be.
/// * `output` - Path to the output parquet file. Default is `node_partitions.parquet`.
/// * `randomness` - Randomness of node transitions. Low values will favor moves maximizing the
/// quality, while higher values will allow suboptimal moves, making it easier to avoid local
/// minima at the cost of convergence speed. Default value is 0.1
/// * `seed` - seed to use in the random generator
/// * `merge_edge_threshold` - Merge communities when their connecting edge count exceeds this
///   absolute threshold. Cannot be used together with `merge_edge_threshold_relative`.
/// * `merge_edge_threshold_relative` - Merge communities when their connecting edge relative to the
/// number of nodes in the smallest community exceeds this threshold. Cannot be used together with
/// `merge_edge_threshold`.
///
/// Merging is only applied when the algorithm converges, not when it is stopped by `max_iteration`.
///
/// # Returns
/// A tuple containing:
/// * The number of partitions
/// * The overall quality of the partitioning
///
/// The node partitioning is written in a Parquet file as specified by the `output` parameter.
#[pyfunction(signature = (
    parquet_file,
    resolution,
    max_iteration=None,
    partition=None,
    output="node_partitions.parquet",
    randomness=0.1,
    seed=None,
    merge_edge_threshold=None,
    merge_edge_threshold_relative=None
))]
#[allow(clippy::too_many_arguments)]
pub fn run_leiden(
    py: Python<'_>,
    parquet_file: &str,
    resolution: f64,
    max_iteration: Option<usize>,
    partition: Option<Vec<usize>>,
    output: &str,
    randomness: f64,
    seed: Option<u64>,
    merge_edge_threshold: Option<usize>,
    merge_edge_threshold_relative: Option<f64>,
) -> PyResult<(usize, f64)> {
    let merge_threshold =
        parse_merge_threshold(merge_edge_threshold, merge_edge_threshold_relative)?;

    detach_io(py, || {
        let (umi_mapping, graph) =
            create_graph_and_umi_mapping_from_parquet_file::<usize>(parquet_file);
        checkpoint();

        let partition = if let Some(node_partition_map) = partition {
            LeidenNodePartitioning::initialize_from_partitions(node_partition_map)
        } else {
            LeidenNodePartitioning::initialize_with_singlet_partitions(graph.get_num_nodes())
        };
        let quality_function = Modularity::new(resolution, graph.get_total_edge_weight());

        let mut wp_graph =
            WeightedPartitionedGraph::new(graph, partition, quality_function, None, seed);

        leiden(&mut wp_graph, randomness, max_iteration, merge_threshold);

        let node_partition = FastNodePartitioning::initialize_from_partitions(
            wp_graph.get_ancestor_to_partition_map(),
        );
        write_node_partitions_to_parquet(output, &node_partition, &umi_mapping, None)?;

        Ok((node_partition.num_partitions(), wp_graph.quality()))
    })
}

/// Finds community partitioning using the Leiden algorithm on an in-memory edge list.
///
/// # Arguments
/// * `umi1` - 1-D uint64 numpy array with the 2-bit-encoded `umi1` of each edge.
/// * `umi2` - 1-D uint64 numpy array with the 2-bit-encoded `umi2` of each edge. Must have the
///   same length as `umi1`.
/// * `resolution` - Resolution to use in the modularity quality function. Larger values tend to
///   yield smaller communities.
/// * `max_iteration` - Maximum number of iterations to perform. In most cases the algorithm
///   converges and stops by itself.
/// * `randomness` - Randomness of node transitions. Low values favor moves maximizing the
///   quality, while higher values allow suboptimal moves, making it easier to avoid local
///   minima at the cost of convergence speed. Default value is 0.1.
/// * `seed` - Seed to use in the random generator.
/// * `merge_edge_threshold` - Merge communities when their connecting edge count exceeds this
///   absolute threshold. Cannot be used together with `merge_edge_threshold_relative`.
/// * `merge_edge_threshold_relative` - Merge communities when their connecting edge count relative
///   to the number of nodes in the smallest community exceeds this threshold. Cannot be used
///   together with `merge_edge_threshold`.
///
/// Merging is only applied when the algorithm converges, not when it is stopped by `max_iteration`.
///
/// # Returns
/// A dict of two equally long 1-D uint64 numpy arrays, with one entry per distinct UMI:
/// * `umis` - The UMIs.
/// * `partitions` - The id of the community partition of each UMI.
///
/// The entries are in a deterministic order that does not depend on the order or orientation of
/// the input edges, but they are not sorted by UMI.
///
/// # Raises
/// * `ValueError` - If `umi1` and `umi2` have different lengths, or if both
///   `merge_edge_threshold` and `merge_edge_threshold_relative` are provided.
#[pyfunction(signature = (
    umi1,
    umi2,
    resolution,
    max_iteration=None,
    randomness=0.1,
    seed=None,
    merge_edge_threshold=None,
    merge_edge_threshold_relative=None
))]
#[allow(clippy::too_many_arguments)]
pub fn run_leiden_from_edges<'py>(
    py: Python<'py>,
    umi1: PyReadonlyArray1<'py, u64>,
    umi2: PyReadonlyArray1<'py, u64>,
    resolution: f64,
    max_iteration: Option<usize>,
    randomness: f64,
    seed: Option<u64>,
    merge_edge_threshold: Option<usize>,
    merge_edge_threshold_relative: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let merge_threshold =
        parse_merge_threshold(merge_edge_threshold, merge_edge_threshold_relative)?;

    let (umi1, umi2) = (umi1.as_array(), umi2.as_array());
    if umi1.len() != umi2.len() {
        return Err(PyValueError::new_err(format!(
            "umi1 and umi2 must have the same length, got {} and {}",
            umi1.len(),
            umi2.len(),
        )));
    }
    // Canonicalize endpoint orientation while copying under the GIL so the graph
    // construction below is independent of both row order and edge direction.
    let mut umi_pairs: Vec<(usize, usize)> = umi1
        .iter()
        .zip(umi2.iter())
        .map(|(&a, &b)| {
            let (a, b) = (a as usize, b as usize);
            (a.min(b), a.max(b))
        })
        .collect();

    let (umis, partitions) = detach_io(py, || {
        if umi_pairs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        umi_pairs.par_sort_unstable();
        checkpoint();

        let umi_mapping = UmiToNodeIndexMapping::from_umi_pairs(umi_pairs.iter().copied());
        let num_nodes = umi_mapping.get_num_of_nodes();
        let edges = umi_mapping.map_umi_pair_iterator_to_edge(umi_pairs);
        let graph = Graph::<usize>::from_edges(edges, num_nodes);
        checkpoint();

        let partition = LeidenNodePartitioning::initialize_with_singlet_partitions(num_nodes);
        let quality_function = Modularity::new(resolution, graph.get_total_edge_weight());
        let mut wp_graph =
            WeightedPartitionedGraph::new(graph, partition, quality_function, None, seed);

        leiden(&mut wp_graph, randomness, max_iteration, merge_threshold);

        let node_partition = FastNodePartitioning::initialize_from_partitions(
            wp_graph.get_ancestor_to_partition_map(),
        );
        let umis: Vec<u64> = (0..num_nodes)
            .map(|node_id| umi_mapping.map_node_index_to_umi(node_id) as u64)
            .collect();
        let partitions: Vec<u64> = node_partition
            .get_node_to_partition_map()
            .iter()
            .map(|&p| p as u64)
            .collect();

        Ok((umis, partitions))
    })?;

    let out = PyDict::new(py);
    out.set_item("umis", umis.into_pyarray(py))?;
    out.set_item("partitions", partitions.into_pyarray(py))?;

    Ok(out)
}
