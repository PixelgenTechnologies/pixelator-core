"""Fixtures shared by the Python binding tests."""

from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

# Repo layout: packages/python_bindings/tests/ -> packages/pixelator_core/test_data/
_TEST_DATA = Path(__file__).resolve().parents[2] / "pixelator_core" / "test_data"
SMALL_PARQUET = _TEST_DATA / "mix_40cells_1pc_1000rows.parquet"


@pytest.fixture(scope="module")
def small_parquet_path() -> str:
    assert SMALL_PARQUET.is_file(), f"missing test fixture: {SMALL_PARQUET}"
    return str(SMALL_PARQUET)


@pytest.fixture(scope="module")
def gil_check_parquet_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Synthesize a medium-sized parquet file once per module for GIL release tests."""
    n_rows = 200_000
    synthetic_parquet = tmp_path_factory.mktemp("gil_check") / "synthetic_edges.parquet"
    pq.write_table(
        pa.table(
            {
                "umi1": pa.array(range(n_rows), type=pa.uint64()),
                "umi2": pa.array(range(1, n_rows + 1), type=pa.uint64()),
            }
        ),
        synthetic_parquet,
    )
    return str(synthetic_parquet)


@pytest.fixture(scope="module")
def interrupt_parquet_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Synthesize a graph that takes Leiden and FLP at least a second to process."""
    n_nodes = 1_000_000
    umi1 = pa.array(range(n_nodes), type=pa.uint64())
    neighbors = [pc.add(umi1, pa.scalar(k, pa.uint64())) for k in (1, 7, 101)]
    synthetic_parquet = tmp_path_factory.mktemp("interrupt") / "synthetic_edges.parquet"
    pq.write_table(
        pa.table(
            {
                "umi1": pa.concat_arrays([umi1] * len(neighbors)),
                "umi2": pa.concat_arrays(neighbors),
            }
        ),
        synthetic_parquet,
    )
    return str(synthetic_parquet)
