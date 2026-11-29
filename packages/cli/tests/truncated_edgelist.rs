//! Community-detection entry points must refuse an edgelist whose footer is
//! readable and whose later row group is not, and must not publish a partial
//! clustering for it.
//!
//! `ParquetUMIPairIter` reads 8192 rows per batch. The fixture's first row
//! group is that long and decodes; the second row group's column chunks are
//! overwritten after the footer has been written.

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use arrow::array::UInt64Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;

const READER_BATCH_ROWS: usize = 8192;
const DAMAGED_ROWS: usize = 64;

struct Fixture {
    _dir: TempDir,
    path: PathBuf,
    footer_rows: i64,
    first_batch_rows: usize,
}

fn write_edgelist(path: &Path, good_rows: usize, damaged_rows: usize) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("umi1", DataType::UInt64, false),
        Field::new("umi2", DataType::UInt64, false),
    ]));
    let properties = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_max_row_group_row_count(Some(good_rows))
        .build();
    let file = File::create(path).expect("create edgelist");
    let mut writer =
        ArrowWriter::try_new(file, schema.clone(), Some(properties)).expect("parquet writer");
    for (start, len) in [(0, good_rows), (good_rows, damaged_rows)] {
        let umi1: Vec<u64> = (start..start + len).map(|i| i as u64).collect();
        let umi2: Vec<u64> = (start..start + len).map(|i| (i + 1) as u64).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(umi1)),
                Arc::new(UInt64Array::from(umi2)),
            ],
        )
        .expect("record batch");
        writer.write(&batch).expect("write row group");
    }
    writer.close().expect("close parquet writer");
}

fn damage_row_group(path: &Path, row_group: usize) {
    let ranges = {
        let file = File::open(path).expect("open edgelist");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("read footer");
        let group = builder.metadata().row_group(row_group);
        (0..group.num_columns())
            .map(|col| group.column(col).byte_range())
            .collect::<Vec<_>>()
    };
    let file_len = std::fs::metadata(path).expect("metadata").len();
    let mut file = OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open for write");
    for (start, len) in ranges {
        assert!(start + len < file_len.saturating_sub(8));
        file.seek(SeekFrom::Start(start)).expect("seek");
        file.write_all(&vec![0xff; len as usize])
            .expect("overwrite");
    }
    file.flush().expect("flush");
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("edgelist.parquet");
    write_edgelist(&path, READER_BATCH_ROWS, DAMAGED_ROWS);
    damage_row_group(&path, 1);

    let file = File::open(&path).expect("reopen");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("footer stays readable");
    let footer_rows = builder.metadata().file_metadata().num_rows();
    assert_eq!(builder.metadata().num_row_groups(), 2);
    assert_eq!(footer_rows, (READER_BATCH_ROWS + DAMAGED_ROWS) as i64);
    let mut reader = builder
        .with_batch_size(READER_BATCH_ROWS)
        .build()
        .expect("reader");
    let first = reader
        .next()
        .expect("first batch")
        .expect("first row group decodes");
    let first_batch_rows = first.num_rows();
    assert_eq!(first_batch_rows, READER_BATCH_ROWS);
    assert!(
        reader.next().expect("second batch").is_err(),
        "later row group must fail to decode"
    );
    Fixture {
        _dir: dir,
        path,
        footer_rows,
        first_batch_rows,
    }
}

struct DirWatch {
    fd: i32,
}

impl DirWatch {
    fn new(dir: &Path) -> Self {
        const IN_NONBLOCK: i32 = 0o4000;
        const IN_CLOEXEC: i32 = 0o2000000;
        const WATCH: u32 = 0x2 | 0x4 | 0x8 | 0x40 | 0x80 | 0x100 | 0x200;
        let fd = unsafe { inotify_init1(IN_CLOEXEC | IN_NONBLOCK) };
        assert!(
            fd >= 0,
            "inotify_init1: {}",
            std::io::Error::last_os_error()
        );
        let mut bytes = dir.as_os_str().as_bytes().to_vec();
        bytes.push(0);
        let wd = unsafe { inotify_add_watch(fd, bytes.as_ptr().cast(), WATCH) };
        assert!(
            wd >= 0,
            "inotify_add_watch: {}",
            std::io::Error::last_os_error()
        );
        Self { fd }
    }

    fn events(&self) -> Vec<String> {
        let mut buf = [0u8; 4096];
        let mut events = Vec::new();
        loop {
            let n = unsafe { read(self.fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::WouldBlock {
                    break;
                }
                panic!("inotify read: {err}");
            }
            if n == 0 {
                break;
            }
            let mut off = 0usize;
            let n = n as usize;
            while off + 16 <= n {
                let mask = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap());
                let len = u32::from_ne_bytes(buf[off + 12..off + 16].try_into().unwrap()) as usize;
                let end = off + 16 + len;
                let name = String::from_utf8_lossy(&buf[off + 16..end])
                    .trim_end_matches('\0')
                    .to_string();
                if mask & 0x8000 == 0 {
                    events.push(format!("mask={mask:#x} name={name}"));
                }
                off = end;
            }
        }
        events
    }
}

impl Drop for DirWatch {
    fn drop(&mut self) {
        unsafe { close(self.fd) };
    }
}

unsafe extern "C" {
    fn inotify_init1(flags: i32) -> i32;
    fn inotify_add_watch(fd: i32, pathname: *const u8, mask: u32) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
}

fn community_detection_bin() -> PathBuf {
    let exe = std::env::current_exe().expect("test executable");
    let mut dir = exe.as_path();
    for _ in 0..8 {
        if let Some(parent) = dir.parent() {
            dir = parent;
        }
        let candidate = dir.join("community-detection");
        if candidate.is_file() {
            return candidate;
        }
    }
    panic!(
        "community-detection binary not found starting from {}",
        exe.display()
    );
}

fn assert_refuses(command: &mut Command, scratch: &Path, fixture: &Fixture) {
    let watch = DirWatch::new(scratch);
    let output = Command::output(command).expect("spawn community-detection");
    let events = watch.events();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && events.is_empty(),
        "community-detection accepted a truncated edgelist (footer rows {}, first decoded \
         batch {}). status={}, directory events={events:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        fixture.footer_rows,
        fixture.first_batch_rows,
        output.status,
    );
}

#[test]
fn stats_refuses_truncated_edgelist() {
    let fixture = fixture();
    let scratch = tempfile::tempdir().expect("scratch");
    let mut command = Command::new(community_detection_bin());
    command
        .current_dir(scratch.path())
        .arg("stats")
        .arg(&fixture.path);
    assert_refuses(&mut command, scratch.path(), &fixture);
}

#[test]
fn leiden_refuses_truncated_edgelist_without_writing() {
    let fixture = fixture();
    let scratch = tempfile::tempdir().expect("scratch");
    let output = scratch.path().join("leiden.parquet");
    let mut command = Command::new(community_detection_bin());
    command
        .current_dir(scratch.path())
        .arg("leiden")
        .arg(&fixture.path)
        .arg("--output")
        .arg(&output)
        .arg("--resolution")
        .arg("1.0");
    assert_refuses(&mut command, scratch.path(), &fixture);
    assert!(!output.exists(), "leiden left {}", output.display());
}

#[test]
fn label_propagation_refuses_truncated_edgelist_without_writing() {
    let fixture = fixture();
    let scratch = tempfile::tempdir().expect("scratch");
    let output = scratch.path().join("flp.parquet");
    let mut command = Command::new(community_detection_bin());
    command
        .current_dir(scratch.path())
        .arg("flp")
        .arg(&fixture.path)
        .arg("--output")
        .arg(&output)
        .arg("--epochs")
        .arg("1");
    assert_refuses(&mut command, scratch.path(), &fixture);
    assert!(!output.exists(), "flp left {}", output.display());
}
