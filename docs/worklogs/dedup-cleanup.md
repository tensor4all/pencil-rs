# Workspace deduplication and cleanup (`refactor/dedup-cleanup`)

## Scope

This record covers the 47-cycle iterative deduplication and cleanup across `pencil-array`, `pencil-fft`, and `pencil-io` (stopping early after two consecutive whole-crate convergence audits at Cycles 46 and 47) plus two independent cross-model review passes (`openai-codex/gpt-6.2-sol`) on branch `refactor/dedup-cleanup` over `origin/dev` `a8894e1`.

Across the 45 code commits (`b0b2362`..`ed04c15`), 84 files changed with 4,299 insertions and 7,662 deletions (net `-3,363` lines): `crates/pencil-array` (`-1,122`), `crates/pencil-fft` (`-602`), and `crates/pencil-io` (`-1,639`). `crates/pencil-fftw`, `Cargo.toml`, `Cargo.lock`, `spec/`, and all `crates/*/tests/*_refactor_contracts.rs` files have zero diff against `origin/dev`.

## Public API, compatibility, and contracts

- **Public API**: One additive impl (`impl<const N: usize, const M: usize> From<&Pencil<N, M>> for PencilConfig<N, M>` in `crates/pencil-array/src/pencil.rs`). No public signature, error variant, numerical tolerance, steady-state allocation bound, or feature-gate behavior changed.
- **Contract immutability**: `git diff origin/dev..HEAD -- spec/ crates/*/tests/*_refactor_contracts.rs` is empty.
- **Attribute creation order (`serial_hdf5`)**: `crates/pencil-io/src/serial_hdf5.rs` now iterates `Attribute::ALL`, so `ExtraShape` is no longer written last. Name-based HDF5 readers are unaffected, though raw `H5Aiterate` order reflects `Attribute::ALL`.
- **Formal spec correspondence**: A static audit of all 14 Lean 4 modules and both TLA+ models (`CollectiveProtocol.tla`, `P2pOverlapProtocol.tla`) against `origin/dev..HEAD` found zero semantic or collective-order bugs. One prose-only doc-comment reference in `spec/PencilSpec/TransposeExchange.lean` (`unpack_destination_except_self`, folded into `unpack_destination(..., skip_peer_coordinate)` in `718d07a`) was left untouched because contract-layer edits were out of scope.

## Design choices

- **`pencil-array`**: Consolidated scalar impls, layout wrappers, and `agree_preflight` calls in `collectives.rs`; merged `unpack_destination_except_self` into `unpack_destination` with `Option<usize>`; simplified count/agreement/layout helpers in `spatial_remap.rs`; deduplicated integration and unit test scaffolding across `alltoallv_transpose`, `local_transpose`, `timing_overlap`, `many`, `multi_input`, `column_major_layout`, and `src/tests/transpose.rs`.
- **`pencil-fft`**: Unified distributed preflight (`begin_run`, `agree_plan_header`), shared real/complex stage warming, removed dead endpoint checks in `spectrum.rs`, extracted the identical counting allocator into `crates/pencil-fft/tests/support/counting_alloc.rs`, and simplified `fftw_reference`, `distributed_unified_c2c`, and `distributed/unified/tests.rs` without altering allocation measurement windows or tolerances.
- **`pencil-io`**: Shrunk `descriptor_agreement` to take `&Pencil<N, M>`, centralized `path_cstring`, `post_marker_cleanup`/`post_read_cleanup`, `write_payload_error`, and `DatasetInfo` v1 catalog decoding, and deduplicated test scaffolding across `collections`, `mpi_io`, `hdf5_io`, `mpi_session`, `named_mpi`, `named_hdf5`, `chunked`, and `staging_memory`.
- **Independent review fixes**: `d51301c` fixed stale doc comments, test diagnostics, and checked-arithmetic guards surfaced after Cycle 30; `ed04c15` restored a non-zero sentinel fill (`make_value(9, 9)`) in `crates/pencil-io/tests/support/mod.rs::run_scalar_case`, iterated `expected.local_shape_logical()` with an explicit `assert_active_layout` check in `crates/pencil-array/tests/local_transpose.rs`, and reused `issue38-default-read.{pio,h5}` directly in `named_mpi.rs` and `named_hdf5.rs`.

## Verification

Environment: `rustc 1.100.1 (20ddd0171 2026-11-25)`, MSRV `rustc 1.96.0 (ac68faa20 2026-05-25)`, Open MPI `5.0.10`, `libhdf5-dev` and `libhdf5-openmpi-dev` `1.14.6+repack-2`, `libfftw3-double3` and `libfftw3-single3` `3.3.10-2fakesync1build3`, `Lean 4.37.0-rc2`, OpenJDK `25.0.5.1` (`tla2tools.jar`). All Cargo runs used `--locked --offline`.

- **Formatting and Clippy (`b1ccc9f` and `ed04c15`)**: `cargo fmt --all -- --check`; `cargo clippy --workspace --features system --all-targets -- -D warnings`, `-p pencil-fft --features system,fftw`, `-p pencil-io --features system,hdf5,parallel-hdf5`, and `-p pencil-io --no-default-features --features hdf5` all passed.
- **Non-MPI tests and docs (`b1ccc9f`)**: `--no-default-features`, serial `hdf5` (`serial_hdf5`, `io_refactor_contracts` 35 passed, `--doc`), `--workspace --features system --lib` and `--doc`, `pencil-fft --features system,fftw --test fftw_local -- --ignored`, and `RUSTDOCFLAGS="-D warnings" cargo doc` (`system` and `system,hdf5,parallel-hdf5`) all passed.
- **MSRV `1.96.0`**: `cargo +1.96.0 check --all-targets` passed across all four feature matrices at `b1ccc9f`, and re-passed on `pencil-array` (`system`) and `pencil-io` (`system,hdf5,parallel-hdf5`) at `ed04c15`.
- **MPI suites (`mpiexec --oversubscribe -n 4 ... --test-threads=1`, `-n 1` for `staging_memory`)**:
  - `pencil-array` (all 16 MPI test binaries at `b1ccc9f`, plus `local_transpose` re-verified at `ed04c15`): passed.
  - `pencil-fft` (all 7 MPI test binaries plus ignored lib test `collective_agreement_rank_asymmetry_and_in_place_poison` at `b1ccc9f`): passed.
  - `pencil-io` under `system,hdf5,parallel-hdf5` (all 14 MPI binaries at `ed04c15`: `collections`, `external_views_io`, `hdf5_filters`, `named_collections`, `named_hdf5`, `named_mpi`, `new_options`, `staging_memory`, `hdf5_io`, `hdf5_session`, `mpi_io`, `mpi_session`, `chunked`, `catalog`): passed.
- **Formal verification (`ed04c15`)**:
  - `./spec/verify_lean.sh`: `Verified 1621 declarations across 14 modules; only propext, Classical.choice and Quot.sound.`
  - `./spec/tla/verify_tla.sh /home/nogaki/.local/share/tlaplus/tla2tools.jar`: `Verified 8 TLC configurations with zero errors.`

Not run locally: `tools/fftw-reference/check.sh` (requires Julia reference generation; no transform kernel or tolerance changed), `tools/downstream-check` (no communicator trait bound changed), `pencil-io::mpi_session::mpi_file_session_active_drop_is_failstop` (`#[ignore]` standalone subprocess harness), and `crates/pencil-array/tests/column_major_test_boundaries.rs` (pre-existing failure on `origin/dev` referencing removed `crates/pencil-fft/src/distributed/tests/layout_tests.rs`, untouched on this branch and excluded from CI).
