"""Tests for the `find_graph_statistics` binding."""

import pixelator_core


def test_find_graph_statistics(small_parquet_path: str) -> None:
    n_nodes, n_edges, n_components, frac_largest = pixelator_core.find_graph_statistics(
        small_parquet_path
    )
    assert isinstance(n_nodes, int) and n_nodes > 0
    assert isinstance(n_edges, int) and n_edges > 0
    assert isinstance(n_components, int) and n_components >= 1
    assert isinstance(frac_largest, float)
    assert 0.0 < frac_largest <= 1.0
