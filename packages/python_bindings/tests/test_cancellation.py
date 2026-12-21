"""Tests that the bindings release the GIL and react to Ctrl-C while Rust runs."""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable
from pathlib import Path

import _graph_inputs as inputs
import pixelator_core
import pytest


class _GilCheckHandler(logging.Handler):
    """Logging handler invoked by pyo3-log from inside the Rust extension."""

    def __init__(self, on_emit: Callable[[logging.LogRecord], None]) -> None:
        super().__init__(level=logging.DEBUG)
        self._on_emit = on_emit

    def emit(self, record: logging.LogRecord) -> None:
        self._on_emit(record)


@pytest.mark.parametrize(
    ("name", "invoke"),
    [
        (
            "find_graph_statistics",
            lambda parquet_file, _tmp_path: pixelator_core.find_graph_statistics(
                parquet_file
            ),
        ),
        (
            "run_connected_components",
            lambda parquet_file, _tmp_path: pixelator_core.run_connected_components(
                *inputs.edge_arrays(parquet_file)
            ),
        ),
        (
            "run_label_propagation",
            lambda parquet_file, tmp_path: pixelator_core.run_label_propagation(
                parquet_file,
                epochs=1,
                output=str(tmp_path / "flp.parquet"),
            ),
        ),
        (
            "run_leiden",
            lambda parquet_file, tmp_path: pixelator_core.run_leiden(
                parquet_file,
                resolution=1.0,
                output=str(tmp_path / "leiden.parquet"),
                seed=42,
            ),
        ),
        (
            "run_leiden_from_edges",
            lambda parquet_file, _tmp_path: pixelator_core.run_leiden_from_edges(
                *inputs.edge_arrays(parquet_file),
                resolution=1.0,
                seed=42,
            ),
        ),
        (
            "run_hybrid_community_detection",
            lambda parquet_file, tmp_path: (
                pixelator_core.run_hybrid_community_detection(
                    parquet_file,
                    resolution=1.0,
                    multiplet_recovery=True,
                    output=str(tmp_path / "hybrid.parquet"),
                    flp_epochs=1,
                    randomness=0.1,
                    seed=42,
                )
            ),
        ),
    ],
)
def test_pyfunctions_release_gil_during_rust_execution(
    name: str,
    invoke: Callable[[str, Path], object],
    gil_check_parquet_path: str,
    tmp_path: Path,
) -> None:
    """Verify each binding detaches from the GIL while executing pure-Rust steps.

    Inside `detach_io`, `py.detach(...)` emits `"Entering detached Rust execution"`
    before running the pure-Rust closure and `"Exiting detached Rust execution"`
    before returning. `pyo3-log` temporarily re-acquires the GIL to forward each
    `debug!` record to Python's `logging` module and releases the GIL again as
    soon as `Handler.emit` returns.

    On `"Entering detached Rust execution"`, we signal a pre-started background
    Python thread so it contends for the GIL while the main thread is executing
    pure-Rust code, and on `"Exiting detached Rust execution"`, we assert that
    the background thread has already run.
    """
    worker_ran_between_logs = threading.Event()
    worker_ready = threading.Event()
    first_emit_returned = threading.Event()
    worker_ran_before_exit_log = False
    saw_enter_log = False
    saw_exit_log = False

    def background_worker() -> None:
        worker_ready.set()
        # Wait until the entering-detach logging handler call is about to return
        # so that we contend for the GIL while the main thread is inside pure-Rust
        # code between the entering and exiting `detach_io` debug logs.
        first_emit_returned.wait(timeout=5.0)
        worker_ran_between_logs.set()

    worker = threading.Thread(target=background_worker, daemon=True)
    worker.start()
    worker_ready.wait(timeout=5.0)

    def on_rust_log(record: logging.LogRecord) -> None:
        nonlocal saw_enter_log, saw_exit_log, worker_ran_before_exit_log
        msg = record.getMessage()
        if msg == "Entering detached Rust execution":
            saw_enter_log = True
            first_emit_returned.set()
        elif msg == "Exiting detached Rust execution":
            saw_exit_log = True
            # Inside `on_rust_log` the main thread holds the GIL (acquired by
            # `pyo3-log` for the exit log). If `detach_io` did not release the
            # GIL via `py.detach(...)`, the GIL was never released when the
            # enter log returned, so `worker_ran_between_logs` could never be
            # set before the exit log arrives.
            worker_ran_before_exit_log = worker_ran_between_logs.is_set()

    logger = logging.getLogger("pixelator_core_py")
    prev_level = logger.level
    handler = _GilCheckHandler(on_rust_log)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        invoke(gil_check_parquet_path, tmp_path)
    finally:
        first_emit_returned.set()
        worker.join(timeout=5.0)
        logger.removeHandler(handler)
        logger.setLevel(prev_level)

    assert saw_enter_log and saw_exit_log, (
        f"{name} did not emit detach_io boundary log records"
    )
    assert worker_ran_before_exit_log, (
        f"background Python thread was starved of the GIL during {name}"
    )


_INTERRUPT_SCRIPT = textwrap.dedent(
    """
    import logging
    import os
    import signal
    import sys

    import pixelator_core

    parquet_file, output = sys.argv[1], sys.argv[2]


    class SendSigintOnEnter(logging.Handler):
        def emit(self, record):
            if record.getMessage() == "Entering detached Rust execution":
                os.kill(os.getpid(), signal.SIGINT)


    logger = logging.getLogger("pixelator_core_py")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(SendSigintOnEnter())

    {call}
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT is POSIX-only")
@pytest.mark.parametrize(
    "call",
    [
        "pixelator_core.run_label_propagation(parquet_file, output=output)",
        "pixelator_core.run_leiden(parquet_file, resolution=1.0, output=output)",
        (
            "import numpy as np, pyarrow.parquet as pq; "
            "t = pq.read_table(parquet_file, columns=['umi1', 'umi2']); "
            "pixelator_core.run_leiden_from_edges("
            "t['umi1'].to_numpy().astype(np.uint64), "
            "t['umi2'].to_numpy().astype(np.uint64), "
            "resolution=1.0); "
            "open(output, 'w').close()"
        ),
        (
            "pixelator_core.run_hybrid_community_detection("
            "parquet_file, resolution=1.0, multiplet_recovery=True, output=output)"
        ),
    ],
)
def test_ctrl_c_interrupts_rust_execution(
    call: str, interrupt_parquet_path: str, tmp_path: Path
) -> None:
    """Verify SIGINT raises `KeyboardInterrupt` and stops the Rust work early.

    The child process sends itself SIGINT as soon as the Rust work starts. The
    output parquet is written only after the algorithm finishes, so its absence
    shows the algorithm was cancelled rather than run to completion.
    """
    output = tmp_path / "out.parquet"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _INTERRUPT_SCRIPT.format(call=call),
            interrupt_parquet_path,
            str(output),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "KeyboardInterrupt" in result.stderr
    assert not output.exists()
