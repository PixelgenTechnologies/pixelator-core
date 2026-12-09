mod stats;

use rayon::prelude::*;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::collections::VecDeque;
use std::iter;

use crate::common::graph::Graph;
use crate::common::node_indexing::UmiToNodeIndexMapping;
use crate::common::types::{EdgeWeight, NodeIdx, UMI};

use crate::common::distances::{hamming_distance_within, levenshtein_distance_within};
pub use stats::CollapseStats;

/// How close a candidate's UMI must be to the investigated node's UMI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistanceMetric {
    /// At most this many substitutions.
    Hamming(u8),
    /// At most this many edits: substitutions, insertions and deletions.
    ///
    /// A UMI read with an indel inside its fixed-length window has the bases
    /// after the indel shifted by one, so it is many substitutions from the
    /// true UMI but two edits away. UMIs compared must have the same length.
    ///
    /// For UMIs of the same length, one edit can only be a substitution, so
    /// [`levenshtein_distance_within`] checks a bound of 0 or 1 as Hamming
    /// distance, with the same result.
    Levenshtein(u8),
}

impl DistanceMetric {
    /// The distance between `a` and `b` when it is within the metric's bound,
    /// or `None` when it is not.
    pub fn distance_within(self, a: u64, b: u64) -> Option<usize> {
        let distance = match self {
            DistanceMetric::Hamming(threshold) => hamming_distance_within(a, b, threshold),
            DistanceMetric::Levenshtein(threshold) => levenshtein_distance_within(a, b, threshold),
        };
        distance.map(usize::from)
    }
}

/// Finds low-degree nodes that look like sequencing errors of a nearby UMI,
/// and the UMI each should be corrected to.
///
/// A sequencing error in a UMI creates a new node with few edges. A node is
/// investigated when its degree is at most `max_degree`. It is treated as an
/// error when some node at a positive even distance of at most `bfs_threshold`
/// hops has a UMI within `metric` of its own. Even distance keeps the
/// candidate on the investigated node's side of the bipartite graph.
/// `max_degree` of 1 investigates only leaves.
///
/// The first element of the result maps each collapsed UMI to its corrected
/// UMI. It is flat: a chain `A -> B -> H` is stored as `A -> H` and `B -> H`,
/// and a match that would close a loop is dropped.
///
/// The second element counts what the search did, for this graph only:
/// - `nodes_considered` is the number of nodes with degree at most `max_degree`.
/// - `targets_found` and both distance distributions describe the matches that
///   were kept, one entry per kept match. A match dropped because it would
///   close a loop is not counted.
/// - Each distance is that of the match as found, so `A -> B -> H` records the
///   distances of `A -> B` and `B -> H`, not of the flattened `A -> H`.
/// - The UMI distance is measured with `metric`, so it is an edit distance
///   for [`DistanceMetric::Levenshtein`]. For a match made of substitutions
///   only, it equals the Hamming distance.
///
/// `total_components` is left at 0. The graph is not known to be one
/// component, so the caller counts components and adds them with
/// [`CollapseStats::add_components`].
pub fn graph_collapse<T>(
    graph: &Graph<T>,
    umi_mapping: &UmiToNodeIndexMapping,
    bfs_threshold: usize,
    metric: DistanceMetric,
    max_degree: usize,
) -> (HashMap<UMI, UMI>, CollapseStats)
where
    T: EdgeWeight + Sync,
{
    let mut stats = CollapseStats::default();

    let mut matches: Vec<(UMI, UMI, (usize, usize))> = graph
        .get_degrees()
        .par_iter()
        .enumerate()
        .filter_map(|(node_id, &degree)| (degree <= max_degree).then_some(node_id))
        // One queue and visited set per Rayon job, reused across its nodes,
        // instead of a fresh pair for every search.
        .map_init(
            || (VecDeque::new(), HashSet::default()),
            |scratch, node| {
                find_collapse_target(graph, umi_mapping, node, bfs_threshold, metric, scratch).map(
                    |(umi, depth, umi_dist)| {
                        (
                            umi_mapping.map_node_index_to_umi(node),
                            umi,
                            (depth, umi_dist),
                        )
                    },
                )
            },
        )
        .flatten()
        .collect();
    // Sort matches to make the output deterministic
    matches.sort_unstable_by_key(|(original, _, _)| *original);

    stats.add_considered_nodes(
        graph
            .get_degrees()
            .par_iter()
            .filter(|&&degree| degree <= max_degree)
            .count(),
    );

    let mut targets: HashMap<UMI, UMI> = HashMap::default();
    for (original, target, (bfs_dist, umi_dist)) in matches {
        // Skip the match if adding `original -> target` would create a loop.
        if end_of_chain(&mut targets, target) != original {
            targets.insert(original, target);
            stats.add_target_stats(bfs_dist, umi_dist);
        }
    }

    let nodes: Vec<UMI> = targets.keys().copied().collect();
    for node in nodes {
        end_of_chain(&mut targets, node);
    }
    (targets, stats)
}

/// Follows arrows from `umi` to the node that has none, and points every node
/// visited along the way at that end.
fn end_of_chain(targets: &mut HashMap<UMI, UMI>, start: UMI) -> UMI {
    let mut path = Vec::new();
    let mut umi = start;
    while let Some(&next) = targets.get(&umi) {
        path.push(umi);
        umi = next;
    }
    for node in path {
        targets.insert(node, umi);
    }
    umi
}

/// Finds the nearest UMI that `node` could be a misread of, or `None` when the
/// bounded search finds none.
///
/// On a match, returns `(umi, hops, distance)`: the UMI, the number of graph
/// hops from `node` to it, and the distance between the two UMIs under `metric`.
pub fn find_collapse_target<T>(
    graph: &Graph<T>,
    umi_mapping: &UmiToNodeIndexMapping,
    node: NodeIdx,
    bfs_threshold: usize,
    metric: DistanceMetric,
    scratch: &mut (VecDeque<(NodeIdx, usize)>, HashSet<NodeIdx>),
) -> Option<(UMI, usize, usize)>
where
    T: EdgeWeight,
{
    let node_umi = umi_mapping.map_node_index_to_umi(node) as u64;
    bounded_even_breadth_first_search_iter(graph, node, Some(bfs_threshold), scratch).find_map(
        |(node_id, depth)| {
            let umi = umi_mapping.map_node_index_to_umi(node_id);
            metric
                .distance_within(node_umi, umi as u64)
                .map(|distance| (umi, depth, distance))
        },
    )
}

/// Yields each node at a positive even distance from `start_node` as
/// `(node, hops)`, nearest first.
///
/// `scratch` holds the queue and visited set, so callers can reuse their
/// allocations across searches. It is cleared on entry.
pub fn bounded_even_breadth_first_search_iter<'a, T: EdgeWeight>(
    graph: &'a Graph<T>,
    start_node: NodeIdx,
    bound: Option<usize>,
    scratch: &'a mut (VecDeque<(NodeIdx, usize)>, HashSet<NodeIdx>),
) -> impl Iterator<Item = (NodeIdx, usize)> + 'a {
    let (node_queue, visited) = scratch;
    node_queue.clear();
    visited.clear();
    node_queue.push_back((start_node, 0));

    iter::from_fn(move || {
        while let Some((node, d)) = node_queue.pop_front() {
            if visited.contains(&node) {
                continue;
            }
            visited.insert(node);

            if bound.is_none_or(|bound| d < bound) {
                for neighbor in graph.neighbors_iter(node) {
                    if visited.contains(&neighbor) {
                        continue;
                    }
                    node_queue.push_back((neighbor, d + 1));
                }
            }

            if d > 0 && d % 2 == 0 {
                return Some((node, d));
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use crate::common::node_indexing::UmiToNodeIndexMapping;
    use crate::common::types::edges_from_tuples;

    use super::*;
    use crate::encoding::encode_dna_2bit;

    /// The default metric.
    const LEVENSHTEIN_2: DistanceMetric = DistanceMetric::Levenshtein(2);

    fn graph_from(edges: &[(NodeIdx, NodeIdx)], num_nodes: usize) -> Graph<u8> {
        Graph::<u8>::from_edges(edges_from_tuples(edges.iter().copied()), num_nodes)
    }

    fn umi(seq: &[u8]) -> UMI {
        encode_dna_2bit(seq) as UMI
    }

    fn mapped_graph(umi_edges: &[(UMI, UMI)]) -> (Graph<u8>, UmiToNodeIndexMapping) {
        let mapping = UmiToNodeIndexMapping::from_umi_pairs(umi_edges.iter().copied());
        let graph = Graph::<u8>::from_edges(
            mapping.map_umi_pair_iterator_to_edge(umi_edges.iter().copied()),
            mapping.get_num_of_nodes(),
        );
        (graph, mapping)
    }

    #[test]
    fn returns_positive_even_distances_in_bfs_order() {
        // 0-1-2-3-4-5    6 (other component)
        let graph = graph_from(&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 7);

        let found: Vec<_> =
            bounded_even_breadth_first_search_iter(&graph, 0, None, &mut Default::default())
                .collect();

        // 2 and 4 are two and four hops away. The start, the odd-distance nodes,
        // and the other component stay out of the result.
        assert_eq!(found, vec![(2, 2), (4, 4)]);
    }

    #[test]
    fn uses_shortest_path_when_a_node_also_has_a_longer_walk() {
        // 3 is one hop from 0, and also three hops along 0-1-2-3.
        // 0-1-2-3
        // |     |
        // +-----+
        let graph = graph_from(&[(0, 1), (1, 2), (2, 3), (0, 3)], 4);

        let found: Vec<_> =
            bounded_even_breadth_first_search_iter(&graph, 0, None, &mut Default::default())
                .collect();

        assert_eq!(found, vec![(2, 2)]);
    }

    #[test]
    fn bound_keeps_nodes_at_that_depth_and_stops() {
        // 0-1-2-3-4-5
        let graph = graph_from(&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6);

        assert_eq!(
            bounded_even_breadth_first_search_iter(&graph, 0, Some(0), &mut Default::default())
                .collect::<Vec<_>>(),
            Vec::<(NodeIdx, usize)>::new()
        );

        assert_eq!(
            bounded_even_breadth_first_search_iter(&graph, 0, Some(2), &mut Default::default())
                .collect::<Vec<_>>(),
            vec![(2, 2)]
        );

        assert_eq!(
            bounded_even_breadth_first_search_iter(&graph, 0, Some(4), &mut Default::default())
                .collect::<Vec<_>>(),
            vec![(2, 2), (4, 4)]
        );
    }

    #[test]
    fn reused_scratch_does_not_leak_into_the_next_search() {
        // 0-1-2-3-4-5
        let graph = graph_from(&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6);
        let mut scratch = Default::default();

        // Stop after the first node, leaving 0, 1 and 2 visited and 3 queued.
        let first = bounded_even_breadth_first_search_iter(&graph, 0, None, &mut scratch).next();
        assert_eq!(first, Some((2, 2)));

        let found: Vec<_> =
            bounded_even_breadth_first_search_iter(&graph, 5, None, &mut scratch).collect();
        assert_eq!(found, vec![(3, 2), (1, 4)]);
    }

    /// Following `original -> target` must reach a node that is not itself collapsed.
    fn collapse_pairs_have_a_cycle(targets: &HashMap<UMI, UMI>) -> bool {
        for &start in targets.keys() {
            let mut seen = HashSet::default();
            let mut node = start;
            while let Some(&target) = targets.get(&node) {
                if !seen.insert(node) {
                    return true;
                }
                node = target;
            }
        }
        false
    }

    #[test]
    fn star_leaves_do_not_collapse_into_a_cycle() {
        //        1
        //        |
        //    2---0---3
        let umi_edges = [(0, 1), (0, 2), (0, 3)];
        let mapping = UmiToNodeIndexMapping::from_umi_pairs(umi_edges);
        let graph = graph_from(&umi_edges, mapping.get_num_of_nodes());

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 1);

        assert!(
            !collapse_pairs_have_a_cycle(&targets),
            "leaves collapsed into a loop: {targets:?}"
        );
        // Every leaf finds a match one symbol and two hops away, but the three
        // matches form a loop. Dropping the one that closes it leaves two, and
        // only those are counted.
        assert_eq!(stats.nodes_considered, 3);
        assert_eq!(stats.targets_found, 2);
        assert_eq!(stats.bfs_distance_counts(), [(2, 2)]);
        assert_eq!(stats.umi_distance_counts(), [(1, 2)]);
    }

    /// UMIs for the chain tests. Each is two substitutions from the next, and
    /// at least four edits from any later one: every edit changes the count
    /// of `C` by at most one.
    const CHAIN: [&[u8]; 4] = [b"AAAAAAAA", b"CCAAAAAA", b"CCCCAAAA", b"CCCCCCAA"];
    const HUB: &[u8] = b"GGGGGGGG";
    const TAIL: &[u8] = b"TTTTTTTT";

    #[test]
    fn chain_collapses_onto_its_final_node() {
        // A -- M -- H -- N
        //      |
        //      B
        //
        // A is two edits from B and four from H, so it matches B and skips H.
        // B is two edits from H and matches H. The chain A -> B -> H must come
        // out already flattened, with both leaves naming H.
        let [umi_h, umi_b, umi_a, _] = CHAIN.map(umi);
        let umi_m = umi(HUB);
        let umi_edges = [
            (umi_m, umi_h),
            (umi_m, umi_a),
            (umi_m, umi_b),
            (umi_h, umi(TAIL)),
        ];
        let mapping = UmiToNodeIndexMapping::from_umi_pairs(umi_edges);
        let graph = Graph::<u8>::from_edges(
            mapping.map_umi_pair_iterator_to_edge(umi_edges),
            mapping.get_num_of_nodes(),
        );

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 1);

        assert_eq!(
            targets,
            HashMap::from_iter([(umi_a, umi_h), (umi_b, umi_h)])
        );
        // The leaves are A, B and N. N has no match. The recorded matches are
        // `A -> B` and `B -> H`, both two hops and two edits apart. The
        // flattened `A -> H` is four edits apart and is not what is counted.
        assert_eq!(stats.nodes_considered, 3);
        assert_eq!(stats.targets_found, 2);
        assert_eq!(stats.bfs_distance_counts(), [(2, 2)]);
        assert_eq!(stats.umi_distance_counts(), [(2, 2)]);
    }

    /// The star of [`CHAIN`] UMIs around [`HUB`], with H also linked to [`TAIL`].
    ///
    /// ```text
    ///      A
    ///      |
    /// B -- M -- C
    ///      |
    ///      H -- N
    /// ```
    fn chain_of_three_graph() -> (Graph<u8>, UmiToNodeIndexMapping, [UMI; 4]) {
        let umis @ [umi_h, umi_c, umi_b, umi_a] = CHAIN.map(umi);
        let umi_m = umi(HUB);
        let (graph, mapping) = mapped_graph(&[
            (umi_m, umi_h),
            (umi_m, umi_c),
            (umi_m, umi_a),
            (umi_m, umi_b),
            (umi_h, umi(TAIL)),
        ]);
        (graph, mapping, umis)
    }

    #[test]
    fn chain_of_three_leaves_collapses_onto_the_final_node() {
        // The raw matches are A -> B -> C -> H: each leaf is two edits from the
        // next node and at least four from the ones after. H is not a leaf.
        let (graph, mapping, [umi_h, umi_c, umi_b, umi_a]) = chain_of_three_graph();

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 1);

        assert_eq!(
            targets,
            HashMap::from_iter([(umi_a, umi_h), (umi_b, umi_h), (umi_c, umi_h)])
        );
        // The leaves are A, B, C and N. A, B and C each match the next node.
        assert_eq!(stats.nodes_considered, 4);
        assert_eq!(stats.targets_found, 3);
        assert_eq!(stats.bfs_distance_counts(), [(2, 3)]);
        assert_eq!(stats.umi_distance_counts(), [(2, 3)]);
    }

    #[test]
    fn degree_above_max_degree_is_not_investigated() {
        // D has degree 2 and S has degree 3. They share the neighbor GGGGGGGG,
        // so S is two hops from D, and their UMIs are two edits apart. No other
        // pair of nodes on the same side within two hops is within two edits.
        //
        // With max_degree 1, D is not searched and nothing collapses. With
        // max_degree 2, D is searched and collapses onto S. S has degree 3, so it
        // is never searched itself.
        let umi_d = umi(b"AAAAAAAA");
        let umi_s = umi(b"CCAAAAAA");
        let (graph, mapping) = mapped_graph(&[
            (umi_d, umi(b"GGGGGGGG")),
            (umi_d, umi(b"TTTTTTTT")),
            (umi_s, umi(b"GGGGGGGG")),
            (umi_s, umi(b"CCCCCCCC")),
            (umi_s, umi(b"ATATATAT")),
        ]);

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 1);
        assert!(targets.is_empty());
        // Only the three leaves are investigated, and none finds a match.
        assert_eq!(stats.nodes_considered, 3);
        assert_eq!(stats.targets_found, 0);

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 2);
        assert_eq!(targets, HashMap::from_iter([(umi_d, umi_s)]));
        // D and GGGGGGGG join the three leaves. D alone finds a match.
        assert_eq!(stats.nodes_considered, 5);
        assert_eq!(stats.targets_found, 1);
    }

    #[test]
    fn raising_max_degree_can_flip_the_end_of_a_chain() {
        // Same graph as `chain_of_three_leaves_collapses_onto_the_final_node`.
        //
        // With max_degree 1, only the leaves are searched. H has degree 2, so it
        // is not, and the chain ends at H.
        //
        // With max_degree 2, H is searched too. Its closest match is C, so the
        // raw matches contain both H -> C and C -> H. Matches are applied in
        // UMI order and H comes first, so H -> C is kept and C -> H is dropped
        // because it would close a loop. The chain now ends at C.
        let (graph, mapping, [umi_h, umi_c, umi_b, umi_a]) = chain_of_three_graph();

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 2);

        assert_eq!(
            targets,
            HashMap::from_iter([(umi_a, umi_c), (umi_b, umi_c), (umi_h, umi_c)])
        );
        assert!(!collapse_pairs_have_a_cycle(&targets));
        // A, B, C, N and H are investigated. The search finds four matches, but
        // `C -> H` closes a loop with `H -> C` and is not counted.
        assert_eq!(stats.nodes_considered, 5);
        assert_eq!(stats.targets_found, 3);
    }

    #[test]
    fn distances_report_the_match_not_the_bound() {
        // X -- P -- Y -- Q -- Z -- R
        //
        // X and Z are four hops and two edits apart. Y is two hops from X but
        // far from it in sequence, so the search has to go on to Z. R is the
        // other leaf and has no near UMI on its own side.
        let umi_x = umi(b"AAAAAAAA");
        let umi_z = umi(b"CCAAAAAA");
        let (graph, mapping) = mapped_graph(&[
            (umi_x, umi(b"TTTTTTTT")),
            (umi(b"GGGGGGGG"), umi(b"TTTTTTTT")),
            (umi(b"GGGGGGGG"), umi(b"CGCGCGCG")),
            (umi_z, umi(b"CGCGCGCG")),
            (umi_z, umi(b"GAGAGAGA")),
        ]);

        let (targets, stats) = graph_collapse(&graph, &mapping, 4, LEVENSHTEIN_2, 1);

        assert_eq!(targets, HashMap::from_iter([(umi_x, umi_z)]));
        assert_eq!(stats.nodes_considered, 2);
        assert_eq!(stats.targets_found, 1);
        // The bound is 4 and the match is found at 4. Nothing is recorded at 2.
        assert_eq!(stats.bfs_distance_counts(), [(4, 1)]);
        assert_eq!(stats.umi_distance_counts(), [(2, 1)]);

        // With a bound of 2, Z is out of reach and nothing is found.
        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 1);
        assert!(targets.is_empty());
        assert_eq!(stats.nodes_considered, 2);
        assert_eq!(stats.targets_found, 0);
        assert!(stats.bfs_distance_counts().is_empty());
        assert!(stats.umi_distance_counts().is_empty());
    }

    #[test]
    fn two_substitutions_are_recorded_as_distance_two() {
        // M -- H and M -- A, where A and H are two symbols apart and both are
        // leaves. Each matches the other at two hops.
        let umi_m = umi(b"GGGG");
        let umi_h = umi(b"CCAA");
        let umi_a = umi(b"AAAA");
        let (graph, mapping) = mapped_graph(&[(umi_m, umi_h), (umi_m, umi_a)]);

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 1);

        // A comes first in UMI order, so `A -> H` is kept and `H -> A` closes a
        // loop and is dropped.
        assert_eq!(targets, HashMap::from_iter([(umi_a, umi_h)]));
        assert_eq!(stats.nodes_considered, 2);
        assert_eq!(stats.targets_found, 1);
        assert_eq!(stats.umi_distance_counts(), [(2, 1)]);
    }

    #[test]
    fn end_of_chain_returns_a_node_that_has_no_arrow() {
        let mut targets = HashMap::default();

        assert_eq!(end_of_chain(&mut targets, 7), 7);
        assert!(targets.is_empty());
    }

    #[test]
    fn end_of_chain_points_every_visited_node_at_the_end() {
        let mut targets = HashMap::from_iter([(1, 2), (2, 3), (3, 4)]);

        assert_eq!(end_of_chain(&mut targets, 1), 4);
        assert_eq!(targets, HashMap::from_iter([(1, 4), (2, 4), (3, 4)]));
        // A later walk stops after one hop.
        assert_eq!(end_of_chain(&mut targets, 2), 4);
    }

    #[test]
    fn find_collapse_target_skips_even_nodes_beyond_two_edits() {
        // From the three-leaf chain: A's even nodes are H, then C, then B.
        // Only B is within two edits.
        let (graph, mapping, [umi_h, umi_c, umi_b, umi_a]) = chain_of_three_graph();
        let find = |umi: UMI| {
            find_collapse_target(
                &graph,
                &mapping,
                mapping.map_umi_to_node_index(umi),
                2,
                LEVENSHTEIN_2,
                &mut Default::default(),
            )
        };

        assert_eq!(find(umi_a), Some((umi_b, 2, 2)));
        assert_eq!(find(umi_b), Some((umi_c, 2, 2)));
        assert_eq!(find(umi_c), Some((umi_h, 2, 2)));
        assert_eq!(find(umi(TAIL)), None);
    }

    #[test]
    fn find_collapse_target_returns_none_when_the_bound_stops_before_a_match() {
        let (graph, mapping, [_, _, _, umi_a]) = chain_of_three_graph();
        let node = mapping.map_umi_to_node_index(umi_a);

        // The match is two hops away, so bounds 0 and 1 never reach it.
        for bound in [0, 1] {
            assert_eq!(
                find_collapse_target(
                    &graph,
                    &mapping,
                    node,
                    bound,
                    LEVENSHTEIN_2,
                    &mut Default::default()
                ),
                None
            );
        }
    }

    /// A true UMI H with two edges, and a leaf L that shares one of H's
    /// neighbors and is H read with an extra T after the fourth base: the
    /// bases after it shift by one and H's last base leaves the window.
    fn indel_leaf_graph() -> (Graph<u8>, UmiToNodeIndexMapping, UMI, UMI) {
        let umi_h = umi(b"ACGTACGTACGTACGTACGTACGTACGT");
        let umi_l = umi(b"ACGTTACGTACGTACGTACGTACGTACG");
        let umi_g = umi(b"GGGGGGGGGGGGGGGGGGGGGGGGGGGG");
        let (graph, mapping) = mapped_graph(&[
            (umi_h, umi_g),
            (umi_h, umi(b"TTTTTTTTTTTTTTTTTTTTTTTTTTTT")),
            (umi_l, umi_g),
        ]);
        (graph, mapping, umi_h, umi_l)
    }

    #[test]
    fn indel_leaf_collapses_under_levenshtein_but_not_hamming() {
        let (graph, mapping, umi_h, umi_l) = indel_leaf_graph();

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, DistanceMetric::Hamming(2), 1);
        assert!(targets.is_empty());
        assert_eq!(stats.targets_found, 0);

        let (targets, stats) = graph_collapse(&graph, &mapping, 2, LEVENSHTEIN_2, 1);

        assert_eq!(targets, HashMap::from_iter([(umi_l, umi_h)]));
        // The leaves are L and the TTTT node. The match is two hops and two
        // edits away.
        assert_eq!(stats.nodes_considered, 2);
        assert_eq!(stats.targets_found, 1);
        assert_eq!(stats.bfs_distance_counts(), [(2, 1)]);
        assert_eq!(stats.umi_distance_counts(), [(2, 1)]);
    }

    #[test]
    fn find_collapse_target_reports_the_edit_distance() {
        let (graph, mapping, umi_h, umi_l) = indel_leaf_graph();
        let node = mapping.map_umi_to_node_index(umi_l);

        assert_eq!(
            find_collapse_target(
                &graph,
                &mapping,
                node,
                2,
                LEVENSHTEIN_2,
                &mut Default::default()
            ),
            Some((umi_h, 2, 2))
        );
        assert_eq!(
            find_collapse_target(
                &graph,
                &mapping,
                node,
                2,
                DistanceMetric::Hamming(2),
                &mut Default::default()
            ),
            None
        );
    }

    /// Edit distance ≤ 2 accepts every pair that Hamming distance ≤ 2 accepts,
    /// so every node that a Hamming ≤ 2 search collapses also finds a target
    /// with Levenshtein ≤ 2, at most as many hops away.
    #[test]
    fn levenshtein_finds_a_target_wherever_hamming_two_does() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Short UMIs, so that many leaves have a near UMI on their side.
        let umi_edges: Vec<(UMI, UMI)> = (0..3000)
            .map(|_| ((next() & 0xFFF) as UMI, ((next() & 0xFFF) | 0x1000) as UMI))
            .collect();
        let (graph, mapping) = mapped_graph(&umi_edges);

        let mut scratch = Default::default();
        let mut hamming_found = 0;
        for (node, &degree) in graph.get_degrees().iter().enumerate() {
            if degree > 1 {
                continue;
            }
            let hamming = find_collapse_target(
                &graph,
                &mapping,
                node,
                6,
                DistanceMetric::Hamming(2),
                &mut scratch,
            );
            let levenshtein =
                find_collapse_target(&graph, &mapping, node, 6, LEVENSHTEIN_2, &mut scratch);
            if let Some((_, hamming_hops, _)) = hamming {
                hamming_found += 1;
                let (_, hops, _) = levenshtein.expect("missed a Hamming ≤ 2 match");
                assert!(hops <= hamming_hops);
            }
        }
        assert!(hamming_found > 0);
    }

    #[test]
    fn levenshtein_up_to_one_is_hamming() {
        // Equal-length UMIs are one edit apart only by a substitution.
        let a = umi(b"ACGTACGTACGT") as u64;
        for b in [
            b"ACGTACGTACGT",
            b"ACGTACCTACGT",
            b"ACGTTACGTACG",
            b"TTTTACGTACGT",
        ] {
            let b = umi(b) as u64;
            for threshold in [0, 1] {
                assert_eq!(
                    DistanceMetric::Levenshtein(threshold).distance_within(a, b),
                    DistanceMetric::Hamming(threshold).distance_within(a, b)
                );
            }
        }
    }

    #[test]
    fn levenshtein_above_two_counts_every_edit() {
        // Two bases inserted after the fourth and the last two dropped: four
        // edits, and far more substitutions.
        let a = umi(b"ACGTACGTACGTACGTACGTACGTACGT") as u64;
        let b = umi(b"ACGTTTACGTACGTACGTACGTACGTAC") as u64;

        assert_eq!(DistanceMetric::Levenshtein(2).distance_within(a, b), None);
        assert_eq!(DistanceMetric::Levenshtein(3).distance_within(a, b), None);
        assert_eq!(
            DistanceMetric::Levenshtein(4).distance_within(a, b),
            Some(4)
        );
        assert_eq!(DistanceMetric::Hamming(4).distance_within(a, b), None);
    }
}
