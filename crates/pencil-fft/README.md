# pencil-fft

Distributed Fourier, DCT/DST, and Hartley transforms over MPI for real and
complex `f32`/`f64`, built on `pencil-array`. Requires Rust 1.96 or newer.

Every transform kernel comes from `tenferro-fft`. For local, MPI-free
transforms use `tenferro-fft` directly: this crate keeps the shared scalar types
(`FftReal`, `R2rScalar`) and the optional MPI layer, and holds neither a local
transform kernel nor a native FFTW binding of its own.

- Default features: no MPI. The build exposes the scalar types; the local C2C,
  R2C, C2R, DCT/DST-I-IV, and DHT APIs are `tenferro-fft`'s.
- `system`: selects rsmpi-rt 0.9.0's system backend and implies `distributed`
  (adds MPI, `pencil-array`, and the optional `tenferro-fft`, `tenferro-cpu` and
  `tenferro-tensor` git dependencies pinned at revision `71a5317`). Requires
  native MPI headers, `mpicc`, and libclang; use the same MPI implementation to
  build and run. See
  [Choosing the MPI backend](https://github.com/tensor4all/pencil-rs#choosing-the-mpi-backend);
  there is no `runtime` backend yet.
- `distributed`: the MPI API itself; it does not select a backend, so use
  `system`.
- `fftw`: weak. Alone it enables no FFTW provider, no `tenferro-*` package, and
  no MPI. With `system` it turns on `tenferro-fft`'s native `fftw` backend for
  every family, R2R/DHT included, and re-exports that backend's `Fftw` and
  `FftwPlanning`. Explicit FFTW construction requires the separately installed
  Linux `libfftw3.so.3` (f64) and `libfftw3f.so.3` (f32); a plan that asks for
  more than one thread also needs FFTW 3.3.9 or later with its thread runtime.
  `Fftw::load` loads both precisions up front, and a load or planning failure is
  an error, not a silent CPU fallback.

The published `tenferro-fft` 0.13.0 lacks the in-place C2C entry points, the
borrowed-view 1-axis executor, and native `fftw` R2R/DHT that this crate needs,
so `distributed` cannot be published until tenferro 0.14 is available; a git
revision is unpublishable on crates.io. Re-check that prerequisite (A4) before
the first publication.

## Distributed transforms

Build `MpiFftPlan<Tin, Tout, N, M>` once from a canonical input pencil, an
`ExtraShape`, the backend's n-axis options, and a `DistributedLayout`.
`fftn`, `rfftn`, and `irfftn` take `FftnOptions`. `r2rn` and `dhtn` take
`R2rnOptions` and `DhtnOptions` respectively. The options, their norms, and
`R2rKind` are re-exported behind `distributed`. Run `forward_into` or
`inverse_into` with an `MpiFftWorkspace` and `MpiFftRunOptions`.
`FftnOptions::axes` indexes the logical spatial axes (`0..N`, negative from `N`,
empty for all of them, extra axes never selected) and `FftnOptions::norm`
normalizes each stage in its mathematical direction. With `FftNorm::Forward`,
the positive-sign transform is unnormalized. Use `inverse_into` for `fftn` or
`rfftn`, and `forward_into` for `irfftn`. Plans whose input and output element
types agree also provide `forward_in_place` and `inverse_in_place` over an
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
`r2rn` and `dhtn` support real and complex `f32`/`f64` on the CPU and, with
`system,fftw`, on native FFTW. They accept no `shape` and do not mix transform
families. `r2rn` takes one DCT/DST kind for every selected axis, or one per
listed axis in that order; the kinds are `tenferro_fft::R2rKind`, re-exported
here behind `distributed`. Inverse selects paired kinds, so DCT-II inverts as
DCT-III. DHT is self-paired. `R2rNorm::None` leaves both directions unscaled.
`R2rNorm::Inverse` scales both by the reciprocal of the product of their logical
transform lengths. DCT-I rejects an axis of length one with `MpiFftError::InvalidShape`.

`fftn_with_engine`, `rfftn_with_engine`, `irfftn_with_engine`,
`r2rn_with_engine`, and `dhtn_with_engine` take a `Result<CpuEngine,
MpiFftError>`. Install `Fftw` on a serial `CpuEngine` to run on native FFTW, and
pass a load failure as `Err` rather than exiting before peers enter
construction. All ranks agree the provider kind, planning mode, and requested
FFTW thread count. Native `Fftw` needs both precisions, and multiple threads
need FFTW 3.3.9 or later with its thread runtime. Use `Estimate` or `Measure`
and a thread count. There is no replacement for `Patient`, `Exhaustive`,
wisdom management, `wisdom_only`, `time_limit`, `conserve_memory`, or
`runtime_version`.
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

FFTW-backed DCT/DST-I-IV and DHT use FFTW's dedicated native real-to-real
kernels, including componentwise complex transforms, rather than complex FFT
embeddings. Normalization comes only from the n-axis options' norm; no stage
applies an implicit global scaling.

Distributed plan construction and execution are collective: all communicator
ranks must enter compatible calls in the same order. Coordinate local allocation
failures before the next collective, and drop MPI-owned objects before MPI
finalization. The `mpi_directions` example requires `system`.

## Compatibility notes

Use `tenferro-fft` directly for local C2C, R2C, C2R, DCT/DST-I-IV, and DHT.
This crate no longer exports `LocalC2cNdPlan` (#234), `LocalC2cPlan`,
`LocalR2cPlan` (#236), or `LocalR2rPlan`, `LocalDhtPlan`, `R2rPlan`, `DhtPlan`,
and their `AxisSelection`, `R2rState`, and `FftOverlapError` types (#237).
Use `MpiFftRunOptions` for timing and overlap. `TransformTiming` and its stage
records remain available through `MpiFftRunReport`. The
separate `pencil-fftw` crate was removed in #237; `tenferro-fft`'s `fftw`
backend replaces it, including native R2R/DHT.

For distributed `C2cPlan`, `R2cPlan`, and `C2rPlan` callers, use `MpiFftPlan`
with `fftn`, `rfftn`, and `irfftn`, respectively. List the real axis last,
not first. Use `FftNorm::Backward` for an unscaled negative-sign transform
and a normalized positive-sign transform. Use `FftNorm::Forward` for the
opposite scaling. Per-axis Fourier signs and mixed-family plans have no
replacement. Use separate real and complex arrays for real transforms. For
R2R/DHT callers, use `r2rn` and `dhtn`; there are no legacy alias names and no
per-axis `None` identity stages, so list exactly the axes to transform.

No HDF5, GPU, or Julia helper package is required. Source license: MIT OR
Apache-2.0; see LICENSE-MIT, LICENSE-APACHE, and NOTICE.md. FFTW itself is GPL
v2 or later (or separately commercially licensed); dynamic loading is not a GPL
exemption. Evaluate the runtime's terms before distributing FFTW-backed
software.
