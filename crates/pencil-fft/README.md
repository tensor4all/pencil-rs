# pencil-fft

Local complex, real, and real-to-real transforms, with optional MPI-distributed
pencil transforms. Requires Rust 1.96 or newer. The default RustFFT/RealFFT CPU
backend is MPI-free and needs neither native FFTW nor Julia.

- Default features: local transforms using RustFFT/RealFFT.
- `system`: selects rsmpi-rt 0.9.0's system backend and implies `distributed`
  (adds MPI and `pencil-array`). Requires native MPI headers, `mpicc`, and
  libclang; use the same MPI implementation to build and run. See
  [Choosing the MPI backend](https://github.com/tensor4all/pencil-rs#choosing-the-mpi-backend); there is no `runtime` backend yet.
- `distributed`: the MPI API itself; it does not select a backend, so use `system`.
- `fftw`: exposes explicit native FFTW constructors through `pencil-fftw`.
  Enabling it does not switch the default provider. Explicit FFTW construction
  requires the separately installed Linux `libfftw3.so.3` (f64) or
  `libfftw3f.so.3` (f32); threaded plans also require the matching thread runtime.
  Loading/planning failures are errors, not silent RustFFT fallback.

With `system` (which implies `distributed`), `C2rPlan` independently accepts canonical complex input
and an explicit real length: forward is raw positive-sign C2R, backward is raw
negative-sign R2C, and inverse is normalized R2C. It supports selected axes,
batches, both transports and FFTW, but currently only out-of-place execution
(no timing, collections or overlap variants).

**Column-major contract:** `pencil-array`, the distributed C2C selected-axis
route, the four distributed real families, and the mixed-axis plans use the
column-major route. The format-8 Julia reference fixtures and `pencil-io`'s v4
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

`LocalR2cError::StorageLayoutMismatch` was removed (#204). The sealed `FftReal`
bound and `Complex<R>` guarantee the in-place real view, so the variant was
unreachable; `StorageLengthMismatch` and `LengthOverflow` keep their checks and
order. Callers matching the old variant should remove that arm.

`LocalC2cNdPlan` and `LocalC2cNdError` were removed (#234) without a
replacement in this crate. Local multidimensional in-place C2C belongs to
`tenferro-fft`
([tensor4all/tenferro-rs#2985](https://github.com/tensor4all/tenferro-rs/issues/2985)).
The one-dimensional local plans are unchanged.

`LocalC2cPlan`'s four execution methods share private validation/execution
helpers (#202); their public signatures and `LocalC2cError` variants are
unchanged. The per-precision FFTW state refactor (#203) is internal to
`pencil-fftw`.

No HDF5, GPU, or Julia helper package is required. Source license: MIT; see
LICENSE and NOTICE.md. FFTW itself is GPL v2 or later (or separately commercially
licensed); dynamic loading is not a GPL exemption. Evaluate the runtime's terms
before distributing FFTW-backed software.
