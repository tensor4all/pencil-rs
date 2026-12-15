# Releasing the Cargo packages

The publishable components are `pencil-array`, `pencil-fft`, and `pencil-io`,
initially version 0.1.0; the `pencil-fftw` crate was retired in #237. Package
preparation is not publication. Crates.io API name lookups returning 404 do not
reserve names or guarantee future availability. No Julia/GPU helper packages are
part of this release.

## Prerequisites

- Review a clean, committed tree and each package's metadata, README,
  LICENSE-MIT, LICENSE-APACHE, and NOTICE.md. Keep each crate's copies of these
  three files byte-identical to the root.
- Preserve Rust 1.96 support (edition 2024). Check with exactly Rust 1.96.0 as well
  as stable. Workspace staging commands below require a recent stable Cargo
  supporting native `--workspace` packaging/publish dry-runs (tested with 1.98.1).
  Cargo 1.85 accepts `package --workspace` but cannot stage these unpublished
  intercrate dependencies offline. Use recent stable Cargo for staging and set
  `RUSTC`/`RUSTDOC` to the installed 1.96.0 binaries to verify the archives with
  the MSRV compiler; do not substitute workspace paths for packaged dependencies.
- Native MPI checks need MPI headers, `mpicc`, and libclang. HDF5 checks require
  native HDF5 1.12.1 or newer: serial tests select the serial variant, and parallel
  tests select parallel HDF5 built with the same MPI. Use the same MPI at runtime.
  FFTW checks need separately installed `f32`/`f64` base runtimes, and FFTW
  3.3.9 or later with its thread runtime for plans above one thread. Every
  transform kernel comes from `tenferro-fft`: local transforms are its APIs used
  directly, and native FFTW remains explicit opt-in through `system,fftw`
  (`fftw` alone is a weak feature). Julia is not required.
- `pencil-fft` with `distributed` is pinned to the `tenferro-fft`,
  `tenferro-cpu`, and `tenferro-tensor` git revision `094f1b9`, which is
  unpublishable. For prerequisite A4, verify that a published tenferro release
  provides the same entry points, native `fftw` R2R/DHT, and length-one scratch
  reuse. Version 0.14.0 on crates.io lacks [the scratch fix](https://github.com/tensor4all/tenferro-rs/pull/3122).
  Run `distributed_unified_no_alloc` and `distributed_unified_fftw` with the
  candidate release. Update the dependencies, `Cargo.lock`, and these documents
  together. Do not substitute a 0.13.x release or a path dependency.
- Use a clean checkout and separate target directories for each compiler.
  A private Cargo home can isolate registry/build settings. Do not include
  credentials or environment dumps in verification logs or package archives.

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

Run the supported MPI matrices in [README.md](README.md#verification) and
[the workflow](.github/workflows/ci.yml). The core array geometry suites support
ranks 1/4; distributed transpose/FFT/I/O suites support 1/4/6. For example:

```sh
for n in 1 4 6; do
  timeout --kill-after=5s 240s mpiexec --oversubscribe -n "$n" \
    cargo +stable test -p pencil-array --test alltoallv_transpose --locked -- --test-threads=1 || exit $?
  for suite in distributed_unified_c2c distributed_unified_real \
      distributed_unified_no_alloc distributed_r2r collections; do
    timeout --kill-after=5s 240s mpiexec --oversubscribe -n "$n" \
      cargo +stable test -p pencil-fft --features system --test "$suite" --locked \
        -- --test-threads=1 || exit $?
  done
  timeout --kill-after=5s 240s mpiexec --oversubscribe -n "$n" \
    cargo +stable test -p pencil-io --features system,parallel-hdf5 --test hdf5_io --locked -- --test-threads=1 || exit $?
done
```

For each SHA you intend to publish, record a CI run in which all six required
checks passed: `local-fft`, `rust`, `msrv`, `serial-hdf5`, `downstream-communicator`, and
`mpi-io-openmpi4`. Record the run URL plus the OS, Rust, MPI, and HDF5 versions
that each job reports from its "Record toolchain versions" step.

The five jobs other than `mpi-io-openmpi4` run on Ubuntu 26.04, and the MPI jobs
among them (`rust`, `msrv`, `downstream-communicator`) currently use Open MPI
5.0.10. The `mpi-io-openmpi4` job runs on Ubuntu 24.04 and requires Open MPI
4.1.x; the current package is 4.1.6. Record the version that job reports and
whether it applied the workaround from
[README.md](README.md#open-mpi-416-collective-write-data-loss). A release
verified on Open MPI 4.1.7 or later, or on 5.0.6 or later, records that version
instead.

Native FFTW's ignored tests require both precisions. MPI collectives require all
ranks to participate in order, and persistent I/O sessions must be closed
collectively before MPI finalization. Package build verification alone does not
execute these runtime checks; an unavailable prerequisite is not a passing test.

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
