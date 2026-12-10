"""Tests for the `run_connected_components` binding."""

from __future__ import annotations

import _graph_inputs as inputs
import numpy as np
import pixelator_core
import pytest


def _groups(result: dict[str, np.ndarray]) -> set[frozenset[int]]:
    """The UMIs of each component, as a set of sets."""
    by_component: dict[int, set[int]] = {}
    for umi, component in zip(result["umis"].tolist(), result["components"].tolist()):
        by_component.setdefault(component, set()).add(umi)
    return {frozenset(umis) for umis in by_component.values()}


def _union_find_groups(umi1: np.ndarray, umi2: np.ndarray) -> set[frozenset[int]]:
    """Reference implementation of connected components."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(umi1.tolist(), umi2.tolist()):
        parent[find(a)] = find(b)
    by_root: dict[int, set[int]] = {}
    for umi in list(parent):
        by_root.setdefault(find(umi), set()).add(umi)
    return {frozenset(umis) for umis in by_root.values()}


def test_run_connected_components(small_parquet_path: str) -> None:
    n_nodes, _, n_components, _ = pixelator_core.find_graph_statistics(
        small_parquet_path
    )
    umi1, umi2 = inputs.edge_arrays(small_parquet_path)

    result = pixelator_core.run_connected_components(umi1, umi2)

    assert set(result) == {"umis", "components"}
    for column in result.values():
        assert isinstance(column, np.ndarray)
        assert column.dtype == np.uint64
        assert column.shape == (n_nodes,)
    assert len(np.unique(result["umis"])) == n_nodes
    assert set(result["umis"].tolist()) == set(umi1.tolist()) | set(umi2.tolist())
    assert set(result["components"].tolist()) == set(range(n_components))
    assert _groups(result) == _union_find_groups(umi1, umi2)


def test_run_connected_components_small_graph() -> None:
    # Two paths and a self-loop, with the edges in no particular order.
    umi1 = np.array([10, 2, 30, 1, 11, 5], dtype=np.uint64)
    umi2 = np.array([11, 3, 31, 2, 12, 5], dtype=np.uint64)

    result = pixelator_core.run_connected_components(umi1, umi2)

    assert _groups(result) == {
        frozenset({1, 2, 3}),
        frozenset({10, 11, 12}),
        frozenset({30, 31}),
        frozenset({5}),
    }
    assert sorted(result["umis"].tolist()) == [1, 2, 3, 5, 10, 11, 12, 30, 31]


def test_run_connected_components_empty_edgelist() -> None:
    empty = np.array([], dtype=np.uint64)
    result = pixelator_core.run_connected_components(empty, empty)
    assert result["umis"].shape == (0,)
    assert result["components"].shape == (0,)


def test_run_connected_components_ignores_edge_order(small_parquet_path: str) -> None:
    umi1, umi2 = inputs.edge_arrays(small_parquet_path)
    expected = pixelator_core.run_connected_components(umi1, umi2)

    order = np.random.default_rng(0).permutation(len(umi1))
    shuffled = pixelator_core.run_connected_components(umi1[order], umi2[order])

    for key in ("umis", "components"):
        np.testing.assert_array_equal(shuffled[key], expected[key])


def test_run_connected_components_rejects_length_mismatch() -> None:
    umi1 = np.array([1, 2, 3], dtype=np.uint64)
    umi2 = np.array([2, 3], dtype=np.uint64)
    with pytest.raises(ValueError, match="same length"):
        pixelator_core.run_connected_components(umi1, umi2)


def test_run_connected_components_rejects_wrong_dtype() -> None:
    umi = np.array([1, 2, 3], dtype=np.int64)
    with pytest.raises(TypeError):
        pixelator_core.run_connected_components(umi, umi)
