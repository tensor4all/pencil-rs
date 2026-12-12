# pencil-fft

Local DCT, DST, and Hartley transforms, with optional MPI-distributed Fourier
and real-to-real transforms. Requires Rust 1.96 or newer.

- Default features: `LocalR2rPlan` and `LocalDhtPlan` use RustFFT without MPI,
  native FFTW, or Julia.
- `system`: selects rsmpi-rt 0.9.0's system backend and implies `distributed`
  (adds MPI and `pencil-array`). Requires native MPI headers, `mpicc`, and
  libclang; use the same MPI implementation to build and run. See
  [Choosing the MPI backend](https://github.com/tensor4all/pencil-rs#choosing-the-mpi-backend); there is no `runtime` backend yet.
- `distributed`: the MPI API itself; it does not select a backend, so use `system`.
  It also adds the optional `tenferro-fft`, `tenferro-cpu` and `tenferro-tensor`
  git dependencies pinned at revision `71a5317`. The published `tenferro-fft`
  0.13.0 lacks the in-place C2C entry points and the borrowed-view 1-axis
  executor this crate uses, so `distributed` cannot be published until tenferro
  0.14 is released; a git revision is unpublishable on crates.io.
- `fftw`: exposes explicit native FFTW constructors through `pencil-fftw`.
  Enabling it does not switch the default provider, and it enables
  `tenferro-fft/fftw` only when `distributed` is already on, which also
  re-exports the pinned backend's `Fftw` and `FftwPlanning` for the unified
  plan's `*_with_engine` constructors. Explicit FFTW construction
  requires the separately installed Linux `libfftw3.so.3` (f64) or
  `libfftw3f.so.3` (f32); threaded plans also require the matching thread runtime.
  Loading/planning failures are errors, not silent RustFFT fallback.

## Distributed transforms

Build `MpiFftPlan<Tin, Tout, N, M>` once from a canonical input pencil, an
`ExtraShape`, the backend's n-axis options, and a `DistributedLayout`.
`fftn`, `rfftn`, and `irfftn` take `FftnOptions`. `r2rn` and `dhtn` take
`R2rnOptions` and `DhtnOptions` respectively. The options and their norms are
re-exported behind `distributed`. Run `forward_into` or `inverse_into` with
an `MpiFftWorkspace` and `MpiFftRunOptions`.
`FftnOptions::axes` indexes the logical spatial axes (`0..N`, negative from `N`,
empty for all of them, extra axes never selected) and `FftnOptions::norm`
normalizes each stage in its mathematical direction. With `FftNorm::Forward`,
the positive-sign transform is unnormalized. Use `inverse_into` for `fftn` or
`rfftn`, and `forward_into` for `irfftn`. Plans whose input and output element types agree also
provide `forward_in_place` and `inverse_in_place` over an
`MpiFftInPlaceArray` carrier. An in-place run never reads the out-of-place
intermediate, so `allocate_in_place_workspace` leaves it out;
`allocate_workspace` keeps it, and the in-place methods accept either. In a
real plan the last listed axis is the real axis. `rfftn` requires `shape = None`.
`irfftn` requires `shape` to list the output lengths, with the real length `n`
last. After the transverse inverse stages, the complex-to-real direction
checks each extra batch's DC plane and even-length Nyquist plane across all
ranks. It requires finite components and either the absolute imaginary bound
or the relative L2 bound. A failure returns `MpiFftError::InvalidSpectrum`
without changing the real output. An odd length greater than one has no
constrained final bin. Real plans run out of place only, with
`MpiFftWorkspace<Complex<R>, N, M, R>`.
`r2rn` and `dhtn` support real and complex `f32`/`f64` on the CPU. They accept
no `shape` and do not mix transform families. `r2rn` takes one DCT/DST kind
for every selected axis, or one per listed axis in that order. For an explicit
kind, use `tenferro_fft::R2rKind` from the same pin, rather than the legacy
`pencil_fft::R2rKind`. Inverse selects paired kinds. DHT is self-paired.
`R2rNorm::None` leaves both directions unscaled. `R2rNorm::Inverse` scales both
by the reciprocal of the product of their logical transform lengths.

`fftn_with_engine`, `rfftn_with_engine`, and `irfftn_with_engine` take a
`Result<CpuEngine, MpiFftError>`. Install `Fftw` on a serial `CpuEngine` to run
on native FFTW, and pass a load failure as `Err` rather than exiting before
peers enter construction. All ranks agree the provider kind, planning mode,
and requested FFTW thread count. Native `Fftw` needs both precisions, and
multiple threads need FFTW 3.3.9 or later with its thread runtime. Do not mix
native planning through `Fftw` and `pencil-fftw` in one process.
`r2rn_with_engine` and `dhtn_with_engine` collectively reject FFTW with
`MpiFftError::Unsupported` at construction. For native DCT, DST, and Hartley
transforms, use `R2rPlan` and `DhtPlan` with `pencil-fftw` instead.
`MpiFftRunOptions::timing` fills `MpiFftRunReport::timing` with one slot per
route stage, in forward route order and in both directions, plus the run total;
a run without it reads no clock. `MpiFftRunOptions::overlap` runs the next local
stage inside each point-to-point transition, and an overlapped slot reports that
stage in `fft` and the rest of the transition in `transpose`. In-place runs and
plans whose transitions are not point-to-point reject the option with
`MpiFftError::Unsupported`.

`forward_many_into` and `inverse_many_into` run one checked call per member over
standard slices of separate arrays with one reusable workspace. Plans whose
input and output types agree add `forward_many_in_place` and
`inverse_many_in_place` over `MpiFftInPlaceArray` carriers. A collection agrees
its own operation word, family, count, complete plan descriptor and both run
options first, so a collection and a single call never agree on one
communicator, then checks every member's layouts and the shared workspace on
every rank before the first write. Failures are reported as
`CollectionError<MpiFftError>` with the zero-based member index, a preflight
rejection changes no array or workspace, and a later failure keeps the earlier
members' results without rollback. With `MpiFftRunOptions::timing`, the report's
slots are the sums over the successful members and its total is the collection's
own wall clock, including its agreement and preflights. `overlap` keeps the
single call's point-to-point and out-of-place limits for every member. An
arbitrary member panic is fail-stop through MPI abort, not recovery.

**Column-major contract:** All distributed plans use the same column-major
layout as `pencil-array`. The format-8 Julia reference fixtures and `pencil-io`'s v4
single-dataset and named payloads use the same logical `[spatial..., extra...]`
contract; the rank-contiguous v4 format stores physical-order blocks. There is
no row-major mode or persisted-data backward-compatibility promise.

FFTW-backed DCT/DST-I-IV and DHT use dedicated native real-to-real kernels,
including componentwise complex transforms, rather than complex FFT embeddings.
The portable RustFFT algorithms remain unchanged.

Local forward and backward transforms are unnormalized; inverse methods apply
normalization.

Distributed plan construction and execution are collective: all communicator
ranks must enter compatible calls in the same order. Coordinate local allocation
failures before the next collective, and drop MPI-owned objects before MPI
finalization. The `mpi_directions` example requires `system`.

## Compatibility notes

Use `tenferro-fft` directly for local C2C, R2C, or C2R. This crate no longer
exports `LocalC2cNdPlan` (#234), `LocalC2cPlan`, or `LocalR2cPlan` (#236).

For distributed `C2cPlan`, `R2cPlan`, and `C2rPlan` callers, use `MpiFftPlan`
with `fftn`, `rfftn`, and `irfftn`, respectively. List the real axis last,
not first. Use `FftNorm::Backward` for an unscaled negative-sign transform
and a normalized positive-sign transform. Use `FftNorm::Forward` for the
opposite scaling. The packed real in-place API, per-axis Fourier signs, and
mixed-family plans have no replacement. Use separate real and complex arrays
for real transforms. `R2rState` is now the state enum for `R2rPlan` and
`DhtPlan`. A partial strided batch reports `LocalR2rError::NonIntegralBatch`
through the enclosing plan error.

No HDF5, GPU, or Julia helper package is required. Source license: MIT; see
LICENSE and NOTICE.md. FFTW itself is GPL v2 or later (or separately commercially
licensed); dynamic loading is not a GPL exemption. Evaluate the runtime's terms
before distributing FFTW-backed software.
