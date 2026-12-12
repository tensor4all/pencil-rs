# Local Julia/FFTW reference validation

This checker compares `MpiFftPlan::fftn` and `MpiFftPlan::rfftn` with Julia's
FFTW reference values. It also checks `MpiFftPlan::r2rn_with_engine` and
`MpiFftPlan::dhtn_with_engine`. The Fourier cases use `FftNorm::Backward` for
forward and normalized inverse values. To check raw `backward_expected`
values, they run the inverse with `FftNorm::Forward`. The fixture's minimum
selected real axis goes last in the `rfftn` axis list. The real transform runs
out of place.

## Run

The pinned environment is Julia 1.12.6 with FFTW.jl 1.10.0. The native FFTW
version is recorded separately in each fixture. A C MPI launcher and GNU
`timeout` are required; each MPI run has a 120-second process-group timeout
with forced termination after a further 5 seconds. HUP/INT/TERM exit nonzero
before temporary-file cleanup. Julia and the launcher are executable names
or absolute paths:

```bash
PATH="$HOME/.cargo/bin:$PATH" \
JULIA_DEPOT_PATH="/tmp/pencil-rs-julia-depot" \
JULIA_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 \
JULIA=julia MPIEXEC=mpiexec \
./tools/fftw-reference/check.sh
```

The default/unset `PENCIL_FFT_BACKEND` (or explicit `rustfft`) builds
`--features system`. Set `PENCIL_FFT_BACKEND=fftw` to build
`--features system,fftw`. The checker launches Fourier and R2R/DHT tests
in separate MPI processes. Every family builds on one shared serial
`fourier_engine()`: `Fftw` is installed on a serial `CpuEngine` when
`PENCIL_FFT_BACKEND=fftw`, so the R2R/DHT plans reach native FFTW through the
unified engine rather than a backend of their own. Both use `Estimate`
and require the native libraries for both precisions. A load failure fails
the run, with no RustFFT fallback.

`PENCIL_FFT_THREADS` defaults to `1`. Use a positive decimal integer through
`2147483647` without signs, whitespace, or leading zeros. RustFFT accepts only
`1`. The Julia oracle always uses one FFTW thread. The runner rejects the
obsolete `PENCIL_FFT_DIRECTION_ORDER` selector.

```bash
PENCIL_FFT_BACKEND=fftw PENCIL_FFT_THREADS=2 ./tools/fftw-reference/check.sh
cargo test -p pencil-fft --features system --test fftw_reference --locked
```

Set `JULIA` or `MPIEXEC` explicitly when they are not on `PATH`. The script
checks Julia 1.12.6 before package setup, copies `Project.toml` and
`Manifest.toml` (including the provider preference in the project) to a
private temporary project, instantiates there, and compares the resulting
manifest with the checked-in one. Before instantiate, `verify_sources.jl` uses
only Julia stdlibs and `Pkg.Operations.find_installed` to check the actual
hash-selected roots, independently of entrypoint discovery. Existing roots must
pass; only this preflight allows absent trees to be downloaded. This precedes
Pkg's artifact-selection hooks, which can run even with package builds and
automatic precompilation disabled. Strict verification runs after instantiate
and before every FFTW import or numerical generator. Each selected root must
contain `src/Name.jl` and match `Pkg.GitTools.tree_hash` against its manifest pin.
All nine pinned trees are required; non-stdlib entries without tree hashes and
manifest path/repository/custom-entryfile overrides are rejected.
Missing sources, modified/extra files, executable-mode changes, symlinks,
special files, and `.git` entries fail closed; mismatch diagnostics include
package, path, expected hash, and observed hash. No cache is repaired and no pin
is updated. Use a fresh private depot to recover mismatched inputs; a mismatch
alone does not establish its cause. Git trees do not encode empty directories.
Verification, instantiation, and reference-generation processes use
`--compiled-modules=no`: source hashes do not authenticate cached `.ji` files.
This is a source-input check, not package authentication, a sandbox against
concurrent depot writers, or native-artifact verification. Downloaded inputs
still rely on Pkg's download integrity checks; cached artifact bytes are not
rehashed by this guard. Keep the depot private during verification and execution.
Native version/path metadata describes the actual loaded runtime independently
of source-tree pins.

Run the small guard regression (Julia stdlibs plus Git and `mkfifo`, no downloads):

```bash
julia --compiled-modules=no --startup-file=no --history-file=no tools/fftw-reference/check_sources.jl
```

The runner never runs `Pkg` against this tracked directory. An unset `JULIA_DEPOT_PATH` gets a private temporary depot; an
explicit depot is reused and never deleted by the runner. Package setup may
populate its first entry. Startup files are disabled and
`JULIA_LOAD_PATH` contains only the temporary project and standard libraries;
user preferences are never edited. Open MPI/OpenRTE gets `--oversubscribe` unless
`PENCIL_FFTW_NO_OVERSUBSCRIBE=1` is set.

## Matrix and negative checks

The runner generates and parses 96 format-8 fixtures. Each MPI size (1, 4,
and 6 ranks) runs two tests separately. A layout is a fixture paired with a
valid process grid. Each layout runs with `permute_dims` both on and off and
with both Alltoallv and point-to-point communication.

| Test | Fixtures | Layouts | Transport runs |
| --- | ---: | ---: | ---: |
| `fftw_fourier_reference_matrix` | 8 C2C and 24 R2C | 58 | 232 |
| `fftw_reference_matrix` | 20 R2R and 12 DHT | 44 | 176 |

The other 32 fixtures are parser inputs only. They cover 22 mixed transforms,
two C2C identities with an empty selection, and the four R2R plus four DHT
identity files with an empty selection. `fftn`, `r2rn`, and `dhtn` transform
all axes for an empty axis list, so those identity fixtures have no plan and
their execution is retired; the parser still validates them. Mixed plans and
per-axis signs have no replacement.

The separate five format-2 signed-axis files also exercise only the parser,
not MPI execution. The driver checks missing and duplicate files, invalid
signs, and non-real inputs in the historical real fixture.

For each executable family, the runner corrupts one forward and one raw
backward expected value on separate copies. Each rejection must identify
the test, operation, and numerical mismatch. Each positive MPI run must
emit one completion marker per rank with the exact counts above.

Direction format 2 starts with `PENCIL_FFTW_DIRECTION_REFERENCE 2`, the pinned
runtime line, then `case`, `shape`, `transforms`, and `directions` (one
`forward`/`backward` per logical axis). The same five counted sections follow,
all serialized as complex pairs (real sections have zero imaginary parts).
The single RFFT axis determines reduced section lengths; non-FFT axes require
`forward`. `backward` configures an unscaled positive forward exponent, with
opposite signs for the paired inverse/raw-backward operations.

For a standalone example of the unified Fourier API:

```bash
cargo build -p pencil-fft --features system --example mpi_directions
for ranks in 1 4 6; do
    timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$ranks" target/debug/examples/mpi_directions
done
```

Each successful run emits exactly one `mpi_directions: PASSED` marker.

## Isolated MSRV check

Run these commands from the repository root to check exactly Rust 1.96.0
without changing the global Rustup configuration. Setup may download the
toolchain and Cargo dependencies; MPI development tools are still required.

```bash
(
  set -euo pipefail
  WORK=$(mktemp -d)
  trap 'rm -rf -- "$WORK"' EXIT
  export RUSTUP_HOME="$WORK/rustup" CARGO_HOME="$WORK/cargo"
  export CARGO_TARGET_DIR="$WORK/target"
  rustup toolchain install 1.96.0 --profile minimal --no-self-update
  cargo +1.96.0 check --workspace --all-targets --locked
  cargo +1.96.0 check --workspace --features system,fftw,hdf5,parallel-hdf5 --all-targets --locked
)
```

Formatting, Clippy, and numerical tests use the normal project toolchain;
MSRV checks use the isolated 1.96.0 installation. Reference provenance is
printed by every generation run and recorded in every fixture.

## Fixture contract

Every file has this fixed order (format version 8):

```text
PENCIL_FFTW_REFERENCE 8
runtime julia=1.12.6 fftw_jl=1.10.0 native=... provider=fftw
case CASE_ID
kind c2c|r2c|r2r|dht|mixed_c2c|mixed_r2c
element_kind real|complex
precision f32|f64
original_shape N0 N1 ...
extra_shape [optional positive extents]
axis_kinds none|fft|rfft|dcti|dctii|dctiii|dctiv|dsti|dstii|dstiii|dstiv|dht [one per Rust axis]
selected_axes [canonical ascending Rust zero-based axes]
original_n N (mixed_r2c only, the original RFFT extent)
section input real|complex COUNT
... COUNT values ...
end
section inverse_input real|complex COUNT
... COUNT values ...
end
section forward_expected real|complex COUNT
... COUNT values ...
end
section inverse_expected real|complex COUNT
... COUNT values ...
end
section backward_expected real|complex COUNT
... COUNT values ...
end
```

Every fixture has five counted sections in this order. Section typing is fixed
by transform kind: C2C and mixed C2C are complex throughout; R2C and mixed R2C
are half-complex, with real `input`, `inverse_expected`, and
`backward_expected` plus complex `inverse_input` and `forward_expected`; R2R
and DHT use real or complex for all five sections according to
`element_kind`. DHT is the self-paired
separable Hartley transform; its normalized inverse divides by selected-axis
lengths and its backward result is raw. C2C `backward_expected` is generated by
FFTW's unnormalized
`bfft(copy(inverse_input), spatial_dims)`. R2C `backward_expected` is generated
by direct unnormalized `brfft(copy(inverse_input), original_real_n, spatial_dims)`.
R2R uses raw `plan_r2r` plans for the forward kind and its independently planned
paired kind; normalized inverse values are the raw paired result divided by the
logical FFTW factor (`2*(n-1)` for DCT-I, `2*(n+1)` for DST-I, otherwise `2*n`)
for each transformed axis. The Rust replay builds one `R2rNorm::None` plan for
the raw forward and the raw backward and one `R2rNorm::Inverse` plan for the
normalized inverse, both through `r2rn_with_engine`. A `dhtn_with_engine` plan
is self-paired, so its raw backward is the same unscaled transform as its
forward. R2C comparison uses its raw result directly. Real
values are one finite number and are represented internally as a zero-imaginary
complex value; complex values are two finite numbers. Rust derives the reduced
output shape and topology grids and uses fixed precision-specific comparison
bounds. The generator fixes `ESTIMATE` and one FFTW thread; the Rust checker
runs both methods. These constants are not serialized repeatedly.
The parser rejects unknown, duplicate, reordered, trailing, malformed, empty,
non-finite, or incomplete data, zero dimensions, invalid ranks, overflowed
products, and counts before reserving section storage. Format 7 is rejected; format 8 is required.

The serialized order is global logical Rust column-major `[spatial..., extra...]`
with the first axis fastest. `selected_axes` is canonical Rust zero-based
metadata; Julia maps Rust axis `a` to Julia dimension `a + 1`. `axis_kinds` is
always present in canonical logical
axis order; legacy non-R2R/DHT fixtures use `none` on every axis. Mixed fixtures
use `none`, `fft`, `rfft`, DCT/DST, and `dht` directly and require the selected
axes to match the non-identity transforms. Julia allocates the direct logical
shape `[spatial..., extra...]`. C2C and mixed C2C apply the nonidentity axes in
ascending logical route order, and reverse execution traverses that route
backwards. Legacy R2C uses the minimum selected
Rust axis as its real FFT boundary and then applies the other selected axes as
complex stages in ascending logical order; mixed R2C uses its single `rfft` axis
first and then every other nonidentity axis in ascending logical order, so R2R/DHT
and FFT stages may appear on either side of the boundary. Reverse R2C execution
undoes all complex stages in descending order and runs C2R last; `original_n` must
match that axis. Only that
extent is reduced. C2C/R2R use independent forward and inverse inputs; R2C and
mixed R2C create the independent inverse spectrum from a real input, snapshot it
before planning, and execute both C2R and raw `brfft` on private copies. FFTW
`ESTIMATE`, one thread, the `fftw` provider, and native-version metadata remain
explicit.

There are eight full-axis base cases and nine partial-axis cases. Both
precisions therefore produce 34 C2C/R2C files. R2R adds six bounded cases
for each of four element/precision combinations, for 24 more files; DHT adds
four bounded cases (including the independent empty selection case) for the
same four combinations; mixed C2C/R2C adds eleven cases at two precisions, for
96 total:

- Full-axis C2C: `[3,4]`, `[3,2,5]` with extras `[2,3]`, `[2,1,3,4]`
  with extra `[2]`.
- Full-axis R2C/C2R: `[3,1]`, `[3,2]`, `[3,1,4]` and `[3,1,5]` with
  extras `[2,3]`, and `[2,1,3,3]` with extra `[2]`.
- Partial-axis C2C: `[2,3,2,3]` with selections `[]` and `[0,3]`.
- Partial-axis R2C/C2R: `[2,3,2,3]` with `[0]`, `[0,2]`, and `[0,3]`, plus
  `[2,3,4]` with extra `[2]` and `[0,2]`, `[2,3,4]` with extra `[2,3]` and
  `[1,2]` or `[2]`, and `[2,3,1]` with extra `[2,3]` and `[2]`.
- DHT: `[3,4]` full, `[3,2,4]` partial with extra `[2,3]`, and
  `[2,3,2,3]` partial with `[0,3]` plus an independent empty selection.
- Mixed: C2C `[3,2,4]` with `fft-dctii-dht`, `[2,3,2,3]` with
  `none-fft-dctiv-dht`, and two `[2,3,2,3]` cases covering all DCT/DST kinds;
  R2C `[4,3,5]` with `rfft-dctii-dht`, `[3,4,5]` with extra `[2]` and
  `fft-rfft-dht`, `[3,4]` with `rfft-dht`, `[3,2,4]` with extra `[2,3]` and
  `fft-dht-rfft`, `[4,3,5]` with extra `[2,3]` and `rfft-none-fft`,
  `[2,3,4,5]` with extra `[2,3]` and `rfft-none-dht-none`, and `[2,3,5,4]`
  with extra `[2,3]` and `none-fft-rfft-none`.

The checker runs `M=1` for `N=2,3,4` and `M=2` for `N=3,4` on the executable
fixtures. No topology is serialized. Small leading axes deliberately create
empty local ranges.

The checker derives raw physical-local to global-logical offsets from each
returned pencil's actual permutation and local ranges, and fills/compares raw
slices without `get_local`. Inputs are checked for identity permutation and the
standard trailing-`M` decomposition. It checks the output permutation derived
from the selection (identity when `permute_dims=false`). It also checks the
local ranges against the declared decomposition, process grid, and Cartesian
coordinate. A Cartesian integer all-reduce verifies that each fixture element
is owned exactly once. The tests check source preservation and componentwise
error bounds, including in-place execution for C2C, R2R, and DHT. The DHT
oracle uses the direct Hartley definition.
