"""Graph entry points must refuse an edgelist whose later row group fails to decode.

The Rust reader pulls 8192 rows per batch. This file's first row group is that
long and decodes; the second row group's column chunks are overwritten after
the footer is written. Success, or any file created under the output directory,
means a partial graph was treated as a finished sample.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pixelator_core

READER_BATCH_ROWS = 8192
DAMAGED_ROWS = 64

_LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_IN_NONBLOCK = 0o4000
_IN_CLOEXEC = 0o2000000
_WATCH = 0x2 | 0x4 | 0x8 | 0x40 | 0x80 | 0x100 | 0x200
_LIBC.inotify_init1.argtypes = [ctypes.c_int]
_LIBC.inotify_init1.restype = ctypes.c_int
_LIBC.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
_LIBC.inotify_add_watch.restype = ctypes.c_int
_LIBC.read.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
_LIBC.read.restype = ctypes.c_ssize_t
_LIBC.close.argtypes = [ctypes.c_int]
_LIBC.close.restype = ctypes.c_int


class _InotifyEvent(ctypes.Structure):
    _fields_ = [
        ("wd", ctypes.c_int),
        ("mask", ctypes.c_uint32),
        ("cookie", ctypes.c_uint32),
        ("length", ctypes.c_uint32),
    ]


class _DirWatch:
    def __init__(self, directory: Path) -> None:
        self._fd = _LIBC.inotify_init1(_IN_CLOEXEC | _IN_NONBLOCK)
        if self._fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), "inotify_init1")
        wd = _LIBC.inotify_add_watch(self._fd, os.fsencode(directory), _WATCH)
        if wd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), "inotify_add_watch")

    def events(self) -> list[str]:
        found: list[str] = []
        buf = ctypes.create_string_buffer(4096)
        while True:
            n = _LIBC.read(self._fd, buf, len(buf))
            if n < 0:
                err = ctypes.get_errno()
                if err == 11:  # EAGAIN
                    break
                raise OSError(err, os.strerror(err), "read")
            if n == 0:
                break
            offset = 0
            header = ctypes.sizeof(_InotifyEvent)
            while offset + header <= n:
                event = _InotifyEvent.from_buffer_copy(buf.raw[offset : offset + header])
                name = buf.raw[offset + header : offset + header + event.length]
                offset += header + event.length
                if event.mask & 0x8000:
                    continue
                found.append(
                    f"mask={event.mask:#x} name={name.split(b'\x00', 1)[0].decode()}"
                )
        return found

    def close(self) -> None:
        if self._fd >= 0:
            _LIBC.close(self._fd)
            self._fd = -1


def _damage_row_group(path: Path, row_group: int) -> None:
    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata
    assert metadata is not None
    group = metadata.row_group(row_group)
    ranges: list[tuple[int, int]] = []
    for column_index in range(group.num_columns):
        column = group.column(column_index)
        start = (
            column.dictionary_page_offset
            if column.dictionary_page_offset is not None
            else column.data_page_offset
        )
        ranges.append((start, column.total_compressed_size))
    parquet.close()
    file_len = path.stat().st_size
    with path.open("r+b") as handle:
        for start, length in ranges:
            assert start + length < file_len - 8
            handle.seek(start)
            handle.write(b"\xff" * length)


def _truncated_edgelist(directory: Path) -> tuple[Path, int, int]:
    total = READER_BATCH_ROWS + DAMAGED_ROWS
    table = pa.table(
        {
            "umi1": pa.array(range(total), type=pa.uint64()),
            "umi2": pa.array(range(1, total + 1), type=pa.uint64()),
        }
    )
    path = directory / "edgelist.parquet"
    pq.write_table(
        table,
        path,
        row_group_size=READER_BATCH_ROWS,
        compression="NONE",
        use_dictionary=False,
    )
    _damage_row_group(path, 1)

    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata
    assert metadata is not None
    assert metadata.num_row_groups == 2
    footer_rows = metadata.num_rows
    assert footer_rows == total
    batches = parquet.iter_batches(batch_size=READER_BATCH_ROWS)
    first = next(batches)
    first_rows = first.num_rows
    assert first_rows == READER_BATCH_ROWS
    try:
        later = next(batches)
    except StopIteration as exc:
        raise AssertionError(
            "pyarrow treated the damaged row group as the end of the file"
        ) from exc
    except Exception:
        later = None
    else:
        raise AssertionError(
            f"later row group decoded ({later.num_rows} rows); "
            "the fixture does not exercise a failed batch"
        )
    assert later is None
    parquet.close()
    return path, footer_rows, first_rows


def _assert_refuses(directory: Path, call) -> None:
    path, footer_rows, first_rows = _truncated_edgelist(directory)
    out_dir = directory / "out"
    out_dir.mkdir()
    output = out_dir / "result.parquet"
    watch = _DirWatch(out_dir)
    try:
        with pytest.raises(RuntimeError):
            call(path, output)
    finally:
        events = watch.events()
        watch.close()
    assert events == [] and not output.exists(), (
        f"entry point published a partial graph for a truncated edgelist "
        f"(footer rows {footer_rows}, first decoded batch {first_rows}); "
        f"output_exists={output.exists()} directory events={events}"
    )


def test_find_graph_statistics_refuses_truncated_edgelist(tmp_path: Path) -> None:
    def call(path: Path, _output: Path) -> None:
        pixelator_core.find_graph_statistics(str(path))

    _assert_refuses(tmp_path, call)


def test_connected_components_refuses_truncated_edgelist(tmp_path: Path) -> None:
    def call(path: Path, output: Path) -> None:
        pixelator_core.run_connected_components(str(path), output=str(output))

    _assert_refuses(tmp_path, call)


def test_label_propagation_refuses_truncated_edgelist(tmp_path: Path) -> None:
    def call(path: Path, output: Path) -> None:
        pixelator_core.run_label_propagation(str(path), epochs=1, output=str(output))

    _assert_refuses(tmp_path, call)


def test_leiden_refuses_truncated_edgelist(tmp_path: Path) -> None:
    def call(path: Path, output: Path) -> None:
        pixelator_core.run_leiden(
            str(path),
            resolution=1.0,
            max_iteration=1,
            output=str(output),
            randomness=0.1,
            seed=0,
        )

    _assert_refuses(tmp_path, call)


def test_hybrid_community_detection_refuses_truncated_edgelist(tmp_path: Path) -> None:
    def call(path: Path, output: Path) -> None:
        pixelator_core.run_hybrid_community_detection(
            str(path),
            resolution=1.0,
            multiplet_recovery=False,
            output=str(output),
            flp_epochs=1,
            randomness=0.1,
            seed=0,
        )

    _assert_refuses(tmp_path, call)
