"""Non-finite Leiden inputs must come back as ValueError and write nothing.

The community-detection entry points currently feed a caller-supplied
randomness value into refinement. Refinement raises positive move scores to
that power and unwraps the weighted-index constructor, which panics on a
non-finite weight. These tests fail while that panic is reachable, and while
resolution or a relative merge threshold is accepted when it is not finite.
They pass once those values are rejected before Leiden runs and before any
output file is created.
"""

from __future__ import annotations

import math
from pathlib import Path

import pixelator_core
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

# The bundled example graph. Local moving merges at least one node, so
# refinement runs and a non-finite randomness value reaches the weighted index.
EXAMPLE_EDGES = [
    (3, 4),
    (3, 7),
    (0, 2),
    (2, 4),
    (4, 7),
    (2, 8),
    (4, 8),
    (5, 4),
    (5, 7),
    (8, 5),
    (5, 6),
    (1, 8),
]

# Three triangles joined by bridges. With one label-propagation epoch and a low
# resolution, multiplet recovery sometimes refines a community that has more
# than one positive move. Visit order is unseeded, so a vulnerable build either
# panics or returns a clustering; both fail the ValueError assertion below.
THREE_CLIQUES = [
    (0, 1),
    (1, 2),
    (2, 0),
    (3, 4),
    (4, 5),
    (5, 3),
    (6, 7),
    (7, 8),
    (8, 6),
    (2, 3),
    (5, 6),
]

NON_FINITE = [math.nan, math.inf, -math.inf]


def _write_edges(path: Path, edges: list[tuple[int, int]]) -> str:
    pq.write_table(
        pa.table(
            {
                "umi1": pa.array([src for src, _ in edges], type=pa.uint64()),
                "umi2": pa.array([dest for _, dest in edges], type=pa.uint64()),
            }
        ),
        path,
    )
    return str(path)


@pytest.fixture
def example_parquet(tmp_path: Path) -> str:
    return _write_edges(tmp_path / "example_edges.parquet", EXAMPLE_EDGES)


@pytest.fixture
def three_clique_parquet(tmp_path: Path) -> str:
    return _write_edges(tmp_path / "three_cliques.parquet", THREE_CLIQUES)


def _assert_rejected(output: Path, call) -> None:
    with pytest.raises(ValueError):
        call()
    assert not output.exists()
    assert not output.with_suffix(output.suffix + ".tmp").exists()


@pytest.mark.parametrize("randomness", NON_FINITE)
def test_run_leiden_rejects_non_finite_randomness(
    example_parquet: str, randomness: float, tmp_path: Path
) -> None:
    output = tmp_path / "leiden_partitions.parquet"
    _assert_rejected(
        output,
        lambda: pixelator_core.run_leiden(
            example_parquet,
            resolution=1.0,
            randomness=randomness,
            seed=1,
            output=str(output),
        ),
    )


@pytest.mark.parametrize("resolution", NON_FINITE)
def test_run_leiden_rejects_non_finite_resolution(
    example_parquet: str, resolution: float, tmp_path: Path
) -> None:
    output = tmp_path / "leiden_partitions.parquet"
    _assert_rejected(
        output,
        lambda: pixelator_core.run_leiden(
            example_parquet,
            resolution=resolution,
            randomness=0.1,
            seed=1,
            output=str(output),
        ),
    )


@pytest.mark.parametrize("threshold", NON_FINITE)
def test_run_leiden_rejects_non_finite_relative_merge_threshold(
    example_parquet: str, threshold: float, tmp_path: Path
) -> None:
    output = tmp_path / "leiden_partitions.parquet"
    _assert_rejected(
        output,
        lambda: pixelator_core.run_leiden(
            example_parquet,
            resolution=1.0,
            randomness=0.1,
            seed=1,
            merge_edge_threshold_relative=threshold,
            output=str(output),
        ),
    )


@pytest.mark.parametrize("randomness", NON_FINITE)
def test_run_hybrid_rejects_non_finite_randomness_with_multiplet_recovery(
    example_parquet: str, randomness: float, tmp_path: Path
) -> None:
    """Zero label-propagation epochs leave the edgelist unchanged, so Leiden refinement runs."""
    output = tmp_path / "filtered_edges.parquet"
    _assert_rejected(
        output,
        lambda: pixelator_core.run_hybrid_community_detection(
            example_parquet,
            resolution=1.0,
            multiplet_recovery=True,
            output=str(output),
            flp_epochs=0,
            randomness=randomness,
            seed=1,
        ),
    )


@pytest.mark.parametrize("randomness", NON_FINITE)
def test_run_hybrid_rejects_non_finite_randomness_after_one_flp_epoch(
    three_clique_parquet: str, randomness: float, tmp_path: Path
) -> None:
    output = tmp_path / "filtered_edges.parquet"
    _assert_rejected(
        output,
        lambda: pixelator_core.run_hybrid_community_detection(
            three_clique_parquet,
            resolution=0.01,
            multiplet_recovery=True,
            output=str(output),
            flp_epochs=1,
            randomness=randomness,
            seed=1,
        ),
    )


@pytest.mark.parametrize("resolution", NON_FINITE)
def test_run_hybrid_rejects_non_finite_resolution(
    example_parquet: str, resolution: float, tmp_path: Path
) -> None:
    output = tmp_path / "filtered_edges.parquet"
    _assert_rejected(
        output,
        lambda: pixelator_core.run_hybrid_community_detection(
            example_parquet,
            resolution=resolution,
            multiplet_recovery=True,
            output=str(output),
            flp_epochs=0,
            randomness=0.1,
            seed=1,
        ),
    )
