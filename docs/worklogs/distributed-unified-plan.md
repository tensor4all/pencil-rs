# Unified distributed FFT plan (E0, issue #235), first slice

Date: 2026-12-10. Branch `e0-235`. Scope: the skeleton plus complex-to-complex
transforms on the CPU backend. R2C/C2R, R2R/DHT, the native backend,
collections, timing, overlap and the benchmark switch are later slices.

## What this slice adds

`MpiFftPlan<Tin, Tout, N, M>` in a private `distributed/unified.rs` module,
re-exported at the crate root behind `distributed`. One collective constructor
takes the canonical input pencil, the exact `ExtraShape` and
`MpiFftOptions<N>`: one `AxisTransform` per logical spatial axis (all `Fft` by
default), the `DistributedLayout` policy, and the optional real output length
`n` (accepted only by a later standalone C2R slice).
Execution is `forward_into` / `backward_into` / `inverse_into` over an
`MpiFftWorkspace`, or `forward_in_place` / `backward_in_place` /
`inverse_in_place` over an `MpiFftInPlaceArray` carrier for the same-type pair.
The legacy plan families are untouched.

Only `AxisTransform::None` and `AxisTransform::Fft` are accepted; a `Rfft` or
`R2r` axis, and `n = Some(_)`, return `MpiFftError::Unsupported` on every rank
after the descriptor agreement and before any preparation. Non-default
`MpiFftRunOptions` return `Unsupported` for the same reason, after the run
options are agreed.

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
- **Direction mapping.** Forward is `fft_*` with the backend's `Backward` norm,
  backward is `ifft_*` with `Forward`, and inverse is `ifft_*` with `Backward`,
  which is the crate's unnormalized/positive-sign/1-by-line-length contract.
- **Interior mutability.** The backend executor and engine need `&mut self`
  while the execution methods take `&self`, so both live behind one `Mutex` and
  a poisoned mutex is recovered instead of panicking. The plan stays neither
  `Send` nor `Sync` for the same reason the legacy plans are: it holds MPI
  communicator handles through its pencils.
- **Two-phase agreement.** Phase one agrees the header and the full descriptor
  (global shape, process grid, extra shape, per-axis transforms, both value
  kinds, scalar width, transport, `permute_dims`, the real output length, one
  constant backend word and the first 16 hex digits of the pinned revision)
  under operation word 138.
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
  `f32`, across both transports, both memory layouts, selections with and
  without a decomposed axis, an empty selection, odd and even extents, an
  extent of one, extra shapes `[]` and `[2, 3]`, and a logical rank-9 case at 1,
  4 and 6 ranks. The inverse round trip stays inside `1e-10` (`f64`) and `2e-3`
  (`f32`) relative to the input magnitude.
