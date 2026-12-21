"""Tests for the Leiden, label propagation and hybrid community detection bindings."""

from __future__ import annotations

from pathlib import Path

import _graph_inputs as inputs
import numpy as np
import pixelator_core
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _partition_groups(umis: np.ndarray, partitions: np.ndarray) -> set[frozenset[int]]:
    """Group UMIs by partition id, ignoring arbitrary partition numbering."""
    by_partition: dict[int, set[int]] = {}
    for umi, partition in zip(umis.tolist(), partitions.tolist()):
        by_partition.setdefault(partition, set()).add(umi)
    return {frozenset(members) for members in by_partition.values()}


def test_run_leiden(small_parquet_path: str, tmp_path: Path) -> None:
    n_nodes, *_ = pixelator_core.find_graph_statistics(small_parquet_path)
    out = tmp_path / "leiden_partitions.parquet"
    n_partitions, quality = pixelator_core.run_leiden(
        small_parquet_path,
        max_iteration=None,
        partition=None,
        resolution=1.0,
        output=str(out),
        randomness=0.1,
        seed=42,
    )
    assert out.is_file()
    assert isinstance(n_partitions, int) and n_partitions >= 1
    assert isinstance(quality, float)
    assert pq.read_metadata(out).num_rows == n_nodes


def test_run_leiden_from_parquet(small_parquet_path: str, tmp_path: Path) -> None:
    out_leiden = tmp_path / "leiden.parquet"
    out_parquet = tmp_path / "leiden_from_parquet.parquet"
    expected = pixelator_core.run_leiden(
        small_parquet_path,
        resolution=1.0,
        output=str(out_leiden),
        randomness=0.1,
        seed=42,
    )
    actual = pixelator_core.run_leiden_from_parquet(
        small_parquet_path,
        resolution=1.0,
        output=str(out_parquet),
        randomness=0.1,
        seed=42,
    )
    assert actual == expected
    assert pq.read_table(out_parquet).equals(pq.read_table(out_leiden))


def test_run_leiden_with_absolute_merge_threshold(
    small_parquet_path: str, tmp_path: Path
) -> None:
    n_nodes, *_ = pixelator_core.find_graph_statistics(small_parquet_path)
    out = tmp_path / "leiden_partitions_absolute_threshold.parquet"
    n_partitions, quality = pixelator_core.run_leiden(
        small_parquet_path,
        max_iteration=None,
        partition=None,
        resolution=1.0,
        output=str(out),
        randomness=0.1,
        seed=42,
        merge_edge_threshold=10,
    )
    assert out.is_file()
    assert isinstance(n_partitions, int) and n_partitions >= 1
    assert isinstance(quality, float)
    assert pq.read_metadata(out).num_rows == n_nodes


def test_run_leiden_with_relative_merge_threshold(
    small_parquet_path: str, tmp_path: Path
) -> None:
    n_nodes, *_ = pixelator_core.find_graph_statistics(small_parquet_path)
    out = tmp_path / "leiden_partitions_relative_threshold.parquet"
    n_partitions, quality = pixelator_core.run_leiden(
        small_parquet_path,
        max_iteration=None,
        partition=None,
        resolution=1.0,
        output=str(out),
        randomness=0.1,
        seed=42,
        merge_edge_threshold_relative=0.1,
    )
    assert out.is_file()
    assert isinstance(n_partitions, int) and n_partitions >= 1
    assert isinstance(quality, float)
    assert pq.read_metadata(out).num_rows == n_nodes


def test_run_leiden_with_both_merge_thresholds_raises(
    small_parquet_path: str, tmp_path: Path
) -> None:
    out = tmp_path / "leiden_partitions_invalid_thresholds.parquet"
    with pytest.raises(
        ValueError,
        match="`merge_edge_threshold` and `merge_edge_threshold_relative` cannot both be used at the same time",
    ):
        pixelator_core.run_leiden(
            small_parquet_path,
            max_iteration=None,
            partition=None,
            resolution=1.0,
            output=str(out),
            randomness=0.1,
            seed=42,
            merge_edge_threshold=10,
            merge_edge_threshold_relative=0.1,
        )


def test_run_leiden_from_edges(small_parquet_path: str) -> None:
    n_nodes, *_ = pixelator_core.find_graph_statistics(small_parquet_path)
    umi1, umi2 = inputs.edge_arrays(small_parquet_path)

    result = pixelator_core.run_leiden_from_edges(
        umi1,
        umi2,
        resolution=1.0,
        seed=42,
    )

    assert set(result) == {"umis", "partitions"}
    for column in result.values():
        assert isinstance(column, np.ndarray)
        assert column.dtype == np.uint64
        assert column.shape == (n_nodes,)
    assert len(np.unique(result["umis"])) == n_nodes
    assert set(result["umis"].tolist()) == set(umi1.tolist()) | set(umi2.tolist())
    assert len(np.unique(result["partitions"])) >= 1


def test_run_leiden_from_edges_deterministic_and_order_invariant(
    small_parquet_path: str,
) -> None:
    umi1, umi2 = inputs.edge_arrays(small_parquet_path)
    expected = pixelator_core.run_leiden_from_edges(umi1, umi2, resolution=1.0, seed=42)
    repeated = pixelator_core.run_leiden_from_edges(umi1, umi2, resolution=1.0, seed=42)
    for key in ("umis", "partitions"):
        np.testing.assert_array_equal(repeated[key], expected[key])

    rng = np.random.default_rng(0)
    order = rng.permutation(len(umi1))
    swap = rng.random(len(umi1)) < 0.5
    permuted_umi1 = np.where(swap, umi2[order], umi1[order])
    permuted_umi2 = np.where(swap, umi1[order], umi2[order])

    permuted = pixelator_core.run_leiden_from_edges(
        permuted_umi1, permuted_umi2, resolution=1.0, seed=42
    )
    for key in ("umis", "partitions"):
        np.testing.assert_array_equal(permuted[key], expected[key])


def test_run_leiden_from_edges_empty_edgelist() -> None:
    empty = np.array([], dtype=np.uint64)
    result = pixelator_core.run_leiden_from_edges(empty, empty, resolution=1.0)
    assert set(result) == {"umis", "partitions"}
    for key in ("umis", "partitions"):
        assert result[key].dtype == np.uint64
        assert result[key].shape == (0,)


def test_run_leiden_from_edges_rejects_length_mismatch() -> None:
    umi1 = np.array([1, 2, 3], dtype=np.uint64)
    umi2 = np.array([2, 3], dtype=np.uint64)
    with pytest.raises(ValueError, match="same length"):
        pixelator_core.run_leiden_from_edges(umi1, umi2, resolution=1.0)


def test_run_leiden_from_edges_rejects_wrong_dtype() -> None:
    umi = np.array([1, 2, 3], dtype=np.int64)
    with pytest.raises(TypeError):
        pixelator_core.run_leiden_from_edges(umi, umi, resolution=1.0)


def test_run_leiden_from_edges_with_both_merge_thresholds_raises() -> None:
    umi1 = np.array([1, 2], dtype=np.uint64)
    umi2 = np.array([2, 3], dtype=np.uint64)
    with pytest.raises(
        ValueError,
        match="`merge_edge_threshold` and `merge_edge_threshold_relative` cannot both be used at the same time",
    ):
        pixelator_core.run_leiden_from_edges(
            umi1,
            umi2,
            resolution=1.0,
            merge_edge_threshold=10,
            merge_edge_threshold_relative=0.1,
        )


def test_run_leiden_from_edges_merge_thresholds() -> None:
    # Two 5-node cliques ({0..4} and {5..9}) connected by 2 cross-edges.
    edges = [
        (i, j)
        for offset in (0, 5)
        for i in range(offset, offset + 5)
        for j in range(i + 1, offset + 5)
    ] + [(0, 5), (1, 6)]
    umi1 = np.array([u for u, _ in edges], dtype=np.uint64)
    umi2 = np.array([v for _, v in edges], dtype=np.uint64)

    unmerged = pixelator_core.run_leiden_from_edges(umi1, umi2, resolution=1.0, seed=42)
    assert _partition_groups(unmerged["umis"], unmerged["partitions"]) == {
        frozenset(range(5)),
        frozenset(range(5, 10)),
    }

    # 2 cross-edges > absolute threshold 1 -> merged into a single community.
    merged_abs = pixelator_core.run_leiden_from_edges(
        umi1, umi2, resolution=1.0, seed=42, merge_edge_threshold=1
    )
    assert _partition_groups(merged_abs["umis"], merged_abs["partitions"]) == {
        frozenset(range(10))
    }

    # Relative threshold compares cross-edges against min(community node weight).
    # Each 5-clique has node weight 22 (20 internal + 2 cross), so 2 / 22 ≈ 0.091:
    # threshold 0.05 merges the two cliques, while threshold 0.5 keeps them split.
    merged_rel = pixelator_core.run_leiden_from_edges(
        umi1, umi2, resolution=1.0, seed=42, merge_edge_threshold_relative=0.05
    )
    assert _partition_groups(merged_rel["umis"], merged_rel["partitions"]) == {
        frozenset(range(10))
    }
    unmerged_rel = pixelator_core.run_leiden_from_edges(
        umi1, umi2, resolution=1.0, seed=42, merge_edge_threshold_relative=0.5
    )
    assert _partition_groups(unmerged_rel["umis"], unmerged_rel["partitions"]) == {
        frozenset(range(5)),
        frozenset(range(5, 10)),
    }


def test_run_leiden_from_edges_matches_parquet_run_leiden(
    small_parquet_path: str, tmp_path: Path
) -> None:
    # Sort canonicalized edges so both entry points assign identical node indices.
    umi1, umi2 = inputs.edge_arrays(small_parquet_path)
    pairs = sorted(
        zip(np.minimum(umi1, umi2).tolist(), np.maximum(umi1, umi2).tolist())
    )
    sorted_umi1 = np.array([a for a, _ in pairs], dtype=np.uint64)
    sorted_umi2 = np.array([b for _, b in pairs], dtype=np.uint64)

    sorted_parquet = tmp_path / "sorted_edges.parquet"
    pq.write_table(
        pa.table(
            {
                "umi1": pa.array(sorted_umi1, type=pa.uint64()),
                "umi2": pa.array(sorted_umi2, type=pa.uint64()),
            }
        ),
        sorted_parquet,
    )

    out_parquet = tmp_path / "leiden_partitions.parquet"
    n_partitions, _ = pixelator_core.run_leiden(
        str(sorted_parquet),
        resolution=1.0,
        output=str(out_parquet),
        randomness=0.1,
        seed=42,
    )
    parquet_table = pq.read_table(out_parquet)
    in_memory = pixelator_core.run_leiden_from_edges(
        sorted_umi1,
        sorted_umi2,
        resolution=1.0,
        randomness=0.1,
        seed=42,
    )

    assert len(np.unique(in_memory["partitions"])) == n_partitions
    assert _partition_groups(
        in_memory["umis"], in_memory["partitions"]
    ) == _partition_groups(
        parquet_table["umi"].to_numpy(), parquet_table["partition_id"].to_numpy()
    )


def test_run_label_propagation(small_parquet_path: str, tmp_path: Path) -> None:
    out = tmp_path / "flp_partitions.parquet"
    n_partitions = pixelator_core.run_label_propagation(
        small_parquet_path,
        epochs=1,
        output=str(out),
    )
    assert out.is_file()
    assert isinstance(n_partitions, int) and n_partitions >= 1


def test_run_hybrid_community_detection(
    small_parquet_path: str, tmp_path: Path
) -> None:
    out = tmp_path / "hybrid_edges.parquet"
    path_returned, pre_stats, post_flp, post_recovery = (
        pixelator_core.run_hybrid_community_detection(
            small_parquet_path,
            resolution=1.0,
            output=str(out),
            flp_epochs=1,
            randomness=0.1,
            seed=42,
            max_iteration=None,
            multiplet_recovery=False,
        )
    )
    assert path_returned == str(out)
    assert out.is_file()
    for stats in (pre_stats, post_flp, post_recovery):
        assert stats.node_count > 0
        assert stats.edge_weight_sum > 0
        assert stats.n_connected_components >= 1
        assert 0.0 < stats.fraction_in_largest_component <= 1.0
