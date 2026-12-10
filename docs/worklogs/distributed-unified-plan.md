# Unified distributed FFT plan (E0, issue #235), first slice

Date: 2026-12-10. Branch `e0-235`. Scope: the skeleton plus complex-to-complex
transforms on the CPU backend. R2C/C2R, R2R/DHT, the native backend,
collections, timing, overlap and the benchmark switch are later slices.

## What this slice adds

`MpiFftPlan<Tin, Tout, N, M>` in a private `distributed/unified.rs` module,
re-exported at the crate root behind `distributed`, together with the backend's
`FftNorm` and `FftnOptions`. One collective constructor takes the canonical
input pencil, the exact `ExtraShape`, the backend's n-axis options and the
`DistributedLayout` policy. Execution is `forward_into` / `inverse_into` over an
`MpiFftWorkspace`, or `forward_in_place` / `inverse_in_place` over an
`MpiFftInPlaceArray` carrier for the same-type pair. The legacy plan families are
untouched.

The backend options carry the whole numeric specification. Their `axes` index the
logical spatial axes `0..N` (negative counts from `N`, empty means every spatial
axis, extra axes never transformed); a repeated or out-of-range axis is an
error, and `shape` must be `None` because no padding or cropping is supported.
Their `norm` is applied per stage axis, so the product of the per-axis factors is
the whole transform: `Backward` (default) leaves forward unnormalized and divides
inverse, `Forward` divides forward and leaves inverse unnormalized, and `Ortho`
applies the reciprocal square root to both. There is no `backward` method.

## Decisions

- **Dependency.** `tenferro-fft`, `tenferro-cpu` and `tenferro-tensor` are
  optional git dependencies pinned at `7dda5ce75f6db16535470b4d9257fa7ee669485b`
  and activated only by `distributed`. The published `tenferro-fft` 0.13.0 has
  neither `fftn_in_place` nor the borrowed-view 1-axis executor, and a git
  revision is unpublishable on crates.io, so `distributed` cannot be published
  until tenferro 0.14 is released. `fftw = ["dep:pencil-fftw",
  "tenferro-fft?/fftw"]` keeps `--features fftw` free of every `tenferro-*`
  package.
- **Dependency gate.** The `local-fft` job rejects `tenferro(-[a-z0-9_-]+)?`
  on `--no-default-features` and on `--features fftw`, and requires
  `tenferro-fft [.. fftw ..]` on `--features system,fftw`.
- **Local stage.** Each stage folds its local buffer into a compact
  column-major `[leading, line, trailing]` view with strides
  `[1, leading, leading * line]`, where `leading` and `trailing` come from
  `Pencil::permutation().inverse_position(axis)`, `local_shape_memory()` and
  `ExtraShape::element_count()`. The fold is checked-arithmetic only and never
  allocates; it replaces the legacy linear scan in `memory_stride`. `leading`
  and `trailing` may be zero on an empty rank, and an empty fold skips the
  backend call.
- **Direction mapping.** Forward is `fft_*` and inverse is `ifft_*`, both with
  the plan's `FftNorm`, so the backend alone decides each stage's scale and the
  sign stays the crate's negative-forward/positive-inverse convention.
- **Interior mutability.** The backend executor and engine need `&mut self`
  while the execution methods take `&self`, so both live behind one `Mutex` and
  a poisoned mutex is recovered instead of panicking. The plan stays neither
  `Send` nor `Sync` for the same reason the legacy plans are: it holds MPI
  communicator handles through its pencils.
- **Two-phase agreement.** Phase one agrees the header and the full descriptor
  (global shape, process grid, extra shape, the resolved axis mask, both value
  kinds, scalar width, the norm, transport, `permute_dims`, one constant backend
  word and the first 16 hex digits of the pinned revision) under operation word
  138. The axis mask is agreed *after* a `collective_valid` gate on the caller's
  axis list, so an invalid list keeps its local error on the rejecting rank and
  its peers see the shared precondition failure.
  Phase two agrees the local preparation — the fold check and the stage warm-up
  — under word 139, so a rank-local rejection returns its own error there and
  `CollectivePreconditionFailed` on the peers. Execution words are 140-145
  (out-of-place and in-place per direction) and every execution re-agrees the
  descriptor plus the two run-option words before the first write.
- **Warm-up.** Construction runs every selected stage once per direction on
  plan-owned zero buffers, both in place and through the single `_into` call the
  execution makes; caller data is never touched. The backend keys plans and
  schedules by operation, dtype, shape and options, never by pointer or stride.

## Measurements

Environment: this worktree, `cargo 1.100.1` / `rustc 1.100.1` (MSRV check with
1.96.0), OpenMPI with `mpiexec --oversubscribe`, `--test-threads=1`.

- Allocation counts (`tests/distributed_unified_no_alloc.rs`, counting
  `#[global_allocator]`, one tracked `forward_into` call): the first caller
  execution allocates exactly like the steady state everywhere. With the
  Alltoallv transport the count is 10 for `32^3`, `64^3` and logical rank 9
  (3 spatial + 6 extra axes) at 1, 4 and 6 ranks, so it does not scale with the
  transformed shape or the logical rank. A point-to-point plan counts 10 on a
  rank with peers and 8 on a rank whose decomposed extent is empty, because the
  transport reserves request metadata per peer; both stay first-equals-steady.
  The count is the per-call descriptor and agreement `Vec`s plus that transport
  metadata; the local stages contribute nothing.
- Numerics (`tests/distributed_unified_c2c.rs`): against the legacy `C2cPlan`
  on the same inputs, the largest observed element difference stays inside
  `1e-11` relative to the largest legacy magnitude for `f64` and `2e-4` for
  `f32`, across both transports, both memory layouts, axis lists with and
  without a decomposed axis, an empty list, negative indices, odd and even
  extents, an extent of one, extra shapes `[]` and `[2, 3]`, and a logical
  rank-9 case at 1, 4 and 6 ranks. `forward_into` at the default norm equals the
  legacy forward, `inverse_into` with `Backward` equals the legacy inverse, and
  `inverse_into` with `Forward` equals the legacy backward; `Forward` and
  `Ortho` agree with the legacy result divided by the selected-length product
  and its square root. The forward/inverse round trip stays inside `1e-10`
  (`f64`) and `2e-3` (`f32`) at all three norms.

## Review fixes

The cross-provider review of the first slice asked for collective safety and
three smaller corrections. The decisions it forced:

- **Continue then agree.** An execution whose local stage fails does not return
  early any more. It records the first error, skips its remaining local stages,
  still runs every transition, and makes one agreement after the last one: the
  failing rank keeps its error, the peers return
  `FftError::CollectivePreconditionFailed`, and the in-place carrier commits
  only after that agreement, so a failed run leaves it poisoned on every rank.
  The injected failure now lands on rank 0 only, which is what proves the
  agreement; the earlier all-rank injection could not.
- **Allocation between collectives.** The rank-local reservations in `fftn`,
  `agree_run` and the descriptor build are gone. A failed reservation is not an
  error in this crate, and converting one into `Err` left the peers inside the
  next collective.
- **Useful pool.** `CpuEngine::serial()` keeps 100 MiB of recycled buffers, so a
  stage whose pooled scratch is larger was dropped on release and allocated
  again on every call. Construction raises the cap to twice the plan's largest
  fold before the warm-up and then to the retained bytes the backend reports.
- **In-place workspace.** `allocate_in_place_workspace` omits the out-of-place
  intermediate, which an in-place run never reads.
- **Backend cause.** `MpiFftError::Backend` keeps the backend error as its
  source; `tenferro_tensor::Error` is `Send + Sync + 'static`, so it boxes
  without naming a tenferro type in the public error.
- **Gates and comparison.** The `local-fft` dependency gates match package and
  feature names as whole tokens, the `fftw` tree rejects `mpi`, `rsmpi-rt` and
  `pencil-array` too, and the numerics comparison checks both parts so a NaN in
  one cannot hide behind the other.

### Retention measurement

`tests/distributed_unified_no_alloc.rs` at one rank counts 10 allocations per
`forward_into` regardless of shape. With the engine's cap forced to 1 KiB,
`64^3` counts 16 and the shape-independence assertion fails; with the cap raised
from the fold (`2 * 262144 * 16 B` on that shape) it is 10 again, so the pooled
scratch is what the raise protects. `buffer_pool_cache_stats().retained_bytes`
after the warm-up is 512 B at `32^3` and 2048 B at `64^3`, which is one and two
64-element `Complex<f64>` lines: the line plus its in-place plan's scratch. The
cap is therefore sized from two folds rather than one.
