# AGENTS.md

Guidance for AI coding agents working in `pixelator-core`. See `README.md` and `CONTRIBUTING.md` for the full human-facing docs.

## Project overview

Rust implementation of the compute-heavy steps of [`pixelator`](https://github.com/PixelgenTechnologies/pixelator), exposed as a library (`packages/pixelator_core`), a CLI (`packages/cli`) and Python bindings (`packages/python_bindings`).

Put logic in the library. The CLI and bindings should only convert arguments and results.

## Runtime context (important)

Pipeline steps normally run **inside an orchestrated environment** (AWS Batch, Slurm, etc.), not on an interactive machine.

- **A step crashing (e.g. OOM-killed) is acceptable.** The orchestrator detects the failure (non-zero exit) and can retry the step with more resources.
- Memory use and throughput still matter, since they drive the resources requested from the orchestrator. Avoid needless allocations and copies on hot paths, and keep the peak-memory benches (`mem_*`) from regressing.

## Error handling philosophy

Steps are batch jobs supervised by an orchestrator, which already handles failure. Recovery code only adds value if some caller can act on it.

- For unrecoverable conditions (corrupt input, broken invariants, resource exhaustion), fail fast with a clear message. Do not add error types, fallbacks, degraded modes or retry paths for them.
- Introduce a typed error only when a caller needs to distinguish outcomes and respond to each differently (e.g. `Cancelled` in `common/cancellation.rs`).
- A wrong result with exit code 0 is worse than a crash.

## Commands

```bash
cargo build --release                 # Build all packages
cargo test                            # Rust tests (Git LFS test data required)
cargo fmt --check                     # Formatting (CI)
cargo clippy -- -D warnings           # Lints (CI, warnings are errors)
cargo bench                           # Divan benchmarks
bash scripts/test-python-bindings.sh  # Build the extension and run pytest (needs uv)
```

Run `cargo fmt`, `cargo clippy -- -D warnings` and `cargo test` before considering a Rust change done. Run the Python script when touching `packages/python_bindings` or any API it exposes.

## Conventions and gotchas

- **Cancellation:** long-running loops should call `checkpoint()` (`common/cancellation.rs`). Checkpoints are no-ops on threads other than the one running `run_with` (e.g. rayon workers).
- **Allocator:** `mimalloc` is the global allocator in the CLI and the bindings (not on macOS for the bindings, see `python_bindings/src/lib.rs`). Do not change this casually.
- **Graphs are `Graph<usize>`** so duplicate edge counts cannot wrap. Do not narrow these types for memory savings without discussing it.
- **Rust edition 2024.** Workspace-shared dependencies are declared in the root `Cargo.toml` (`dep.workspace = true`).
- **Test data** (`*.parquet`, `*.arrow`, `*.pxl`, `*.fq.gz`, `*.fq.zst`) is stored with **Git LFS**. Do not commit large data files that are not covered by `.gitattributes`.
- **Python:** supported versions are defined by `requires-python` in `packages/python_bindings/pyproject.toml`, and the tested/built versions by `.github/workflows/test.yml` and `wheels.yml`. Do not hardcode version numbers elsewhere. The bindings' public names are registered in `python_bindings/src/lib.rs`.
- New benchmarks are registered in `packages/pixelator_core/benches/main.rs`.

## Doc comments vs. comments

Rustdoc (`///`, `//!`) is the contract, read by callers. Plain `//` comments explain how the code works, read by whoever edits it.

- **Put in rustdoc:** what the item does or returns, when to use it instead of a sibling, preconditions and panics, and anything a caller can observe (input encoding, length limits, padding behaviour, cost that grows with an argument).
- **Put in `//` comments, next to the code they explain:** the algorithm and why it is correct, invariants and masking tricks, early-exit reasoning, shortcuts for special cases, references and variable name maps.
- Do not mention private types, internal enums or variable names in the rustdoc of a public item. Describe the behaviour, not the mechanism.
- Module docs (`//!`) say what the module offers and which entry point to use. They are not the place for derivations or citations.
- When moving or merging code, move the comments with the code they describe. Do not gather explanations into a header just because they fit there.

## Git, PRs and releases

- Open PRs against **`dev`**. They are squash-merged and the **PR title becomes the commit message**, so it must follow [Conventional Commits](https://www.conventionalcommits.org/) (`fix(graph): handle empty components`).
- Keep PRs small and focused so they are easy to review.
