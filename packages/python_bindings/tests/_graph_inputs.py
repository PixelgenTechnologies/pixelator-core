"""Helpers that turn test graphs into the arrays the bindings take."""

import numpy as np
import pyarrow.parquet as pq


def edge_arrays(parquet_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the `umi1` and `umi2` columns of an edge-list parquet as numpy arrays."""
    table = pq.read_table(parquet_path, columns=["umi1", "umi2"])
    return (
        table["umi1"].to_numpy().astype(np.uint64),
        table["umi2"].to_numpy().astype(np.uint64),
    )
