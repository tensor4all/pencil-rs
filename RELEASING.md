# Releasing the Cargo packages

The publishable components are `pencil-array`, `pencil-fft`, and `pencil-io`,
initially version 0.1.0; the `pencil-fftw` crate was retired in #237. Package
preparation is not publication. Crates.io API name lookups returning 404 do not
reserve names or guarantee future availability. No Julia/GPU helper packages are
part of this release.

## Prerequisites

- Review a clean, committed tree and each crate's metadata, `README.md`,
  `LICENSE-MIT`, `LICENSE-APACHE`, and `NOTICE.md`. Keep each crate's copies of
  those three license files byte-identical to the workspace root.
- Preserve Rust 1.96.0 support (edition 2024) and test on both exact `1.96.0`
  and `stable`. Workspace `--workspace` packaging and publish dry-runs need a
  recent stable Cargo (tested with 1.98.1) because Cargo 1.85 cannot stage
  unpublished intercrate dependencies offline. Run staging with stable Cargo and
  point `RUSTC` and `RUSTDOC` at the `1.96.0` binaries without substituting
  workspace path dependencies.
- Install the native MPI, serial and parallel HDF5 (>= 1.12.1), and `f32`/`f64`
  FFTW (>= 3.3.9 with threads for multi-thread plans) prerequisites documented
  in [README.md](README.md#prerequisites), [`pencil-fft`](crates/pencil-fft/README.md),
  and [`pencil-io`](crates/pencil-io/README.md).
- For prerequisite A4, replace `pencil-fft`'s unpublishable `tenferro-fft`,
  `tenferro-cpu`, and `tenferro-tensor` git pin (`094f1b9`) with a published
  tenferro release that includes the same entry points, native `fftw` R2R/DHT,
  and [the length-one scratch reuse fix](https://github.com/tensor4all/tenferro-rs/pull/3122)
  missing from `0.14.0` (never `0.13.x` or path dependencies). Run
  `distributed_unified_no_alloc` and `distributed_unified_fftw` against that
  release and update `Cargo.toml`, `Cargo.lock`, and these docs together.
- Use a clean checkout, separate target directories per compiler, and optional
  private Cargo home isolation; never include credentials or environment dumps
  in logs or `.crate` archives.

## Preparation and verification

From the workspace root, with the required native development tools available:

```sh
cargo fmt --all -- --check
cargo metadata --no-deps --format-version 1 --locked
cargo package --workspace --features system,fftw,hdf5,parallel-hdf5 --locked
cargo publish --dry-run --workspace --features system,fftw,hdf5,parallel-hdf5 --locked
```

Verify package builds with the installed exact MSRV compiler as well:

```sh
RUSTC="$(rustup which --toolchain 1.96.0 rustc)" \
RUSTDOC="$(rustup which --toolchain 1.96.0 rustdoc)" \
CARGO_TARGET_DIR=target/package-msrv \
  cargo +stable package --workspace --features system,fftw,hdf5,parallel-hdf5 --locked
```

This uses stable Cargo's workspace staging while compiling with Rust 1.96.0;
it is not a claim that Cargo 1.85 provides the same staging feature.

During uncommitted preparation only, append `--allow-dirty` to package and
publish dry-run commands. Repeat without it after committing the final tree.
Use Cargo's built-in workspace staging, not a custom local registry. Packaging
can use `--offline` when dependencies are cached; a publish dry-run may still
need the registry API and must not be described as successful if network access
fails. Refreshing registry data requires permitted network access.

Inspect every `.crate` archive in each configured `$CARGO_TARGET_DIR/package`
(default `target/package`; the MSRV example uses `target/package-msrv/package`):
normalized/original Cargo manifests, generated Cargo metadata/lockfile, README,
LICENSE-MIT, LICENSE-APACHE, NOTICE.md, Rust source/tests/examples, and the FFT
collection panic test script only. Confirm `pencil-io/tests/support/mod.rs` (included by a unit test)
and the source files that contract tests read with `include_str!` are present.
No environment files, credentials, targets, logs, audit/planning material,
Julia/GPU helpers, or temporary files may ship. Cargo may generate
`.cargo_vcs_info.json`; this is package provenance metadata, not a user dotfile.

Compile all targets and run library/doctest checks on both toolchains:

```sh
for toolchain in stable 1.96.0; do
  export CARGO_TARGET_DIR="target/release-check-$toolchain"
  cargo +"$toolchain" check --workspace --features system,fftw,hdf5,parallel-hdf5 --all-targets --locked
  cargo +"$toolchain" test --workspace --features system,fftw,hdf5,parallel-hdf5 --all-targets --no-run --locked
  cargo +"$toolchain" test --workspace --features system,fftw,hdf5,parallel-hdf5 --lib --locked -- --test-threads=1
  cargo +"$toolchain" test --workspace --features system,fftw,hdf5,parallel-hdf5 --doc --locked
done
unset CARGO_TARGET_DIR
cargo +stable test -p pencil-fft --no-default-features --locked
cargo +stable test -p pencil-fft --features system,fftw --test fftw_local --locked -- --ignored --test-threads=1
```

Run the full `1/4` and `1/4/6` runtime matrices in
[README.md](README.md#verification), the `1/2/4/6` native I/O matrices in
[README.md](README.md#persistent-parallel-file-sessions), and
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) with `+stable` (closing
persistent I/O sessions collectively before `MPI_Finalize`; missing native
prerequisites mean a check was not run, never that it passed).

For each release candidate SHA, record a CI run where all six required checks
(`local-fft`, `rust`, `msrv`, `serial-hdf5`, `downstream-communicator`, and
`mpi-io-openmpi4`) passed, including the run URL and the OS, Rust, MPI, and
HDF5 versions from each job's "Record toolchain versions" step (Ubuntu 26.04
currently uses Open MPI 5.0.10, while Ubuntu 24.04 `mpi-io-openmpi4` uses Open
MPI 4.1.6 with [the workaround](README.md#open-mpi-416-collective-write-data-loss);
record 4.1.7+ or 5.0.6+ when verified there).

## Publication gate and order

**Stop for explicit user confirmation before any actual `cargo publish`.**
Dry-runs do not upload and need no login or token request. No automatic upload,
CI credential setup, or credential inspection is part of this procedure.

Actual publication requires access to the registry's upload API, authorization
for the chosen crate names, acceptance of registry policy/metadata requirements,
and an unused version. Authentication is a separate user-controlled operation;
never request tokens in reports or logs. API/index availability must be checked
again at release time; dry-run success is not registry acceptance.

Publish `pencil-array` first. Wait until it is available in the registry index
before publishing `pencil-fft`; `pencil-io` depends only on `pencil-array` and
can follow it. `pencil-fft`'s first published release must build without the
unpublishable git pin, so it ships only after the A4 re-check above replaces
that pin with a published tenferro release. Workspace dry-runs stage
dependencies locally; this does not prove those versions have propagated in the
real registry.

All intercrate path dependencies also specify `version = "0.1.0"`, Cargo's
compatible `^0.1.0` range (`>=0.1.0, <0.2.0`). Packaged manifests use registry
versions rather than local paths. Keep these requirements compatible when
changing package versions, regenerate/review Cargo.lock, and repeat verification.
Do not bump 0.1.0 merely for preparation; confirmed name/version conflicts need
a separate decision. Registry releases are immutable.
