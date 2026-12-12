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
  again on every call. Construction now sets the plan engine's retention limit
  to `usize::MAX` instead of estimating a scratch size. The engine is private
  and serial and only ever sees this plan's shapes, so what it retains is
  bounded by the plan.
- **In-place workspace.** `allocate_in_place_workspace` omits the out-of-place
  intermediate, which an in-place run never reads.
- **Backend cause.** `MpiFftError::Backend` keeps the backend error as its
  source; `tenferro_tensor::Error` is `Send + Sync + 'static`, so it boxes
  without naming a tenferro type in the public error.
- **Gates and comparison.** The `local-fft` dependency gates match package and
  feature names as whole tokens, the `fftw` tree rejects `mpi`, `rsmpi-rt` and
  `pencil-array` too, and the numerics comparison checks both parts so a NaN in
  one cannot hide behind the other.

### Second review round

- **Layout in step, error afterwards.** The inverse's first stage runs inside the
  layout-changing write, and its error used to leave the intermediate poisoned.
  The next local transition then required the peers' layout and failed on that
  rank alone while they waited. The writer now reports success and the stage
  error is recorded beside it, so the intermediate commits the stage's output
  layout exactly as on every peer, and the agreement after the last transition
  reports the failure. The injection hook moved into the stage itself, so the
  out-of-place and in-place inverse paths are covered at 1, 4 and 6 ranks.
- **Stop on an agreed transition error.** Every `Err` a transition returns is
  already agreed inside the transport (`agree_execute_descriptor`,
  `agree_preflight`, and the point-to-point preflight/reservation reduction), so
  an execution returns it at once on every rank instead of running the next
  transition from a layout that rank does not have. An in-place carrier stays
  poisoned on that path; local stage failures keep the continue-then-agree path
  above.

### Retention measurement

`tests/distributed_unified_no_alloc.rs` at one rank counts 10 allocations per
`forward_into` regardless of shape, 8 on the empty point-to-point rank; that
count is unchanged by the unlimited cap.

A single undecomposed axis of length `6_700_417` of `Complex<f64>` (102 MiB of
line) shows why no estimate works. A throwaway ignored unit test in
`crates/pencil-fft/src/distributed/unified/tests.rs`, run as
`mpiexec --oversubscribe -n 1 cargo test -p pencil-fft --features system --lib
--locked -- --exact --ignored --nocapture`, built one 1-rank plan per cap, ran
three `forward_into` calls and read `buffer_pool_cache_stats().retained_bytes`:

| engine cap | retained |
| --- | --- |
| unlimited (what construction sets) | 537,188,368 B (512 MiB) |
| `2 * line` (the retired estimate, 204 MiB) | 0 B |
| the backend default, 100 MiB | 0 B |

The backend keeps five lines' worth of pooled scratch for one stage, so any
multiple of the fold is a guess that can only be too small, and a cap below the
requirement drops the slab on every release. The unlimited cap is the only size
that does not depend on the backend's internal scratch choices.

## Second slice: R2C and standalone C2R (E0 PR 2)

Date: 2026-12-10. Branch `e0-real-235` from `dev` at `26feba7`. Scope: the
CPU real-to-complex plan `MpiFftPlan::<R, Complex<R>, N, M>::rfftn` and the
standalone complex-to-real plan `MpiFftPlan::<Complex<R>, R, N, M>::irfftn`,
both out of place. FFTW, R2R/DHT, collections, timing, overlap and the
benchmark switch stay in later slices.

### Route

- **One route shape.** The core keeps the complex plan's route in construction
  order (canonical input, initial transition, one stage per axis, a transition
  between stages) and adds a private `Option<RealBoundary>`. The boundary is the
  one stage that changes the element type: stage 0 of an R2C plan and the last
  stage of a C2R plan. Every stage's layout and fold describe its complex side,
  so every transition between stages is complex and the complex plan's
  transitions, workspace and agreement code run unchanged. No second pair of
  R2C/C2R engines exists; the four executions are the complex walks with the
  boundary at one end.
- **Route construction.** Both families call `build_c2c_route_ordered`. R2C
  lists the real axis first and the other axes in ascending order, builds that
  route on the real shape to localize the real axis, then builds the same route
  on the complex shape and replaces stage 0's source with the real input. C2R
  lists the transverse axes in descending order and the real axis last on the
  canonical complex input, and the real side keeps the last layout's
  decomposition and permutation on the real shape (`Pencil::new_permuted`). The
  preparation checks both sides of the boundary: equal decomposition and
  permutation, the real axis local, and folds `[leading, n, trailing]` and
  `[leading, n / 2 + 1, trailing]`. The tests compare both output layouts with
  the legacy `R2cPlan` and `C2rPlan` built with the same reduction axis.
- **Real staging.** An R2C plan stages real data only when its initial
  transition changes the layout. A local permutation can require staging even
  when the real axis is not distributed. Without staging, the boundary reads
  the caller's real input in the forward direction and writes the caller's
  real output in reverse. A forward run writes the complex output directly
  only when it has no transverse stages. A standalone C2R plan never stages
  the real side.
- **Workspace.** `MpiFftWorkspace<T, N, M, R = T>` gained a defaulted real type,
  so `MpiFftWorkspace<Complex<R>, N, M>` still names the complex workspace and
  the real plans return `MpiFftWorkspace<Complex<R>, N, M, R>`. It also holds the
  `EndpointStatistics` chunk buffers of the spectrum check, reset at every call,
  so a check allocates nothing per call.
- **Shared code.** `fftn`, `rfftn` and `irfftn` share `build_core`, which
  resolves the options, agrees the descriptor, builds the route, prepares and
  warms the stages through a family-specific warm-up function, and builds the
  transitions. The out-of-place preflight and the copy and staged-write helpers
  became free functions used by the complex and the real executions.

### Options, norms and agreement

- The last listed axis is the real axis, `N - 1` for an empty list. `rfftn`
  rejects any `shape`. `irfftn` requires one output length per listed axis in
  the listed order, each transverse length equal to its input extent and the
  real length `n` last with `n / 2 + 1` equal to the input extent; a missing,
  short or zero-length `shape` is the new `MpiFftError::InvalidShape`, padding
  or cropping is `Unsupported`.
- The norm follows the mathematical direction: real to complex runs `rfft` on
  the boundary and `fft` on the complex stages, complex to real runs `ifft` and
  `irfft` with `FftOptions::n(Some(n))`, all with the plan's `FftNorm`. So
  `Backward` normalizes R2C `inverse_into` and C2R `forward_into` by the product
  of the selected real lengths.
- The descriptor now also carries the two value kinds per family, the real axis
  and the real length, so the two real lengths of one half-spectrum extent, a
  different real axis or a different family are descriptor mismatches. The
  complex plan writes zero for both real words. The operation words are the
  complex plan's; the value-kind words keep the families apart.
- Option resolution is agreed by one `collective_valid` before the descriptor,
  the route by `agree_result`, the preparation under word 139.

### Spectrum check

Both complex-to-real runs agree the stage outcome first, so no rank inspects
values a failed local stage left behind while its peers wait in a reduction,
then reuse `EndpointStatistics::reduce_chunks` and
`for_each_boundary_endpoint_ref` on the complex side of the boundary: DC on
every line and Nyquist for an even `n`. The final bin is unconstrained for
odd lengths greater than one. The check requires finite components and either
the absolute imaginary bound or the relative L2 bound for each extra batch
and plane across ranks. The bounds come from the legacy formulas
through the new `r2c::endpoint_tolerances`, which the legacy check now also
calls. The absolute bound follows the transverse inverse's normalization: the
legacy normalized bound for `Backward`, times the transverse length product for
`Forward`, times its square root for `Ortho`. A rejection returns
`InvalidSpectrum` on every rank before anything writes the real side, so `dst`
keeps its values and `src` is never written.

### Allocation

The pinned backend's pool drops a released buffer of capacity one, which is the
per-line real slab of a real length of one (A4 recorded this in
`docs/worklogs/tenferro-fft-acceptance.md`). The warm-up therefore runs a
length-4 `rfft_into` and `irfft_into` on the same engine before warming the
length-one boundary, and the best-fit checkout then lends the larger, retained
slabs to the length-one lines.

`tests/distributed_unified_no_alloc.rs` compares fresh `f64` plans using the
default layout and transport with zero-extent controls of the same extra rank.
The controls preserve the descriptor size and transport but skip local FFTs
and per-batch spectrum reductions. Counts are `[first, second, third]` Rust
allocator calls on the calling thread for the entire API call. They do not
measure allocation bytes, MPI's internal allocations, or the FFT stage in
isolation:

| case | direction | rank-9 extra | zero-extent control |
| --- | --- | --- | --- |
| `[1, 4, 2r]`, axes `[0]`, `n = 1` | each of the four | `[3, 3, 3]` | `[3, 3, 3]` |
| `[3, 4, 6r]`, axes `[0, 1, 2]`, `n = 6r` | R2C forward, inverse | `[17, 17, 17]` | `[17, 17, 17]` |
| `[3, 4, 6r]`, axes `[0, 1, 2]`, `n = 6r` | C2R forward, inverse | `[10, 10, 10]` | `[10, 10, 10]` |

`r` is the rank count. Every rank printed these counts at 1, 4 and 6 ranks. With the seed removed, the length-one R2C
forward counts `[4, 4, 4]` against the control's `[3, 3, 3]`: it allocates on
every call, and only the control shows it because first equals steady. The T0
live-bytes and runtime gates belong to E0 PR 4 and were not measured here.

Environment: this worktree, `cargo 1.100.1` / `rustc 1.100.1`, Open MPI 5.0.10
with `mpiexec --oversubscribe`, `--test-threads=1`, debug profile.

### Verification

- `tests/distributed_unified_real.rs` checks both families against a direct
  negative-sign DFT of an analytic signal through logical global indices at the
  three norms, for both transports and memory layouts: the default real axis,
  a negative local real axis, a real axis that is neither the smallest nor the
  largest selected, only the real axis (local or decomposed), two decomposed
  axes with `n` of 1, 2, 5 and 6, a zero extra count, ranks without data, and
  four spatial axes. It also checks the spectrum contract of both
  constructions: accepted relative noise, one rank's out-of-tolerance and NaN
  bin rejected on every rank with the output sentinel kept, a clean rerun on the
  same workspace, the unchecked odd final bin, and the absolute bound in input
  units at every norm. It ends with the option and descriptor agreements.
- `distributed::unified::tests::collective_agreement_rank_asymmetry_and_in_place_poison`
  now also injects one rank's preparation failure into both constructors and
  one rank's stage failure into each of the four executions, including a stage
  before the spectrum check whose stale NaN would otherwise surface as
  `InvalidSpectrum`.
- A mutation script, `target/audit/e0-real-235/mutate.py` (local, not
  committed), confirmed that the suites fail when the check is skipped, its
  verdict is not reset, the C2R stage direction or the C2R norm is wrong, any of
  the three absolute-bound factors is wrong, or the agreement before the check
  is removed.

Formal reference: `spec/PencilSpec/R2cNd.lean` states the R2C/C2R guarantees of
the model. It is not a proof of this Rust implementation.

## Third slice: FFTW selection and same-type real transforms

Pin `71a5317` includes tenferro-rs #3046's installed-provider query. Keep the
four-argument FFT constructors and add explicit engine-taking variants. The
`Result<CpuEngine, MpiFftError>` argument lets a rank enter the collective with
its typed load error instead of returning early while its peers plan. The
plan agrees the provider kind, planning mode, and requested thread count
before preparation. Warm-up and execution use the same engine. Keep legacy
native planning in separate processes because both wrappers use FFTW's
process-wide planner thread setting.

The same-type route walk serves C2C, R2R, and DHT. It keeps one transition
and error-agreement implementation. The local C2C stage calls tenferro-fft.
The R2R and DHT stages reuse the existing CPU line kernels with shared
scratch sized to the largest stage. A rank with strided storage gathers one
line at a time. There is no extra full-array buffer. Leave native R2R and DHT
to E2, so the explicit engine variants reject an FFTW provider during
construction. No mixed transform family is added.

The resolved descriptor includes each axis's operation, so spelling an axis
with a negative index does not alter agreement. For R2R, kinds follow the
caller's axis list before the route sorts by logical axis. The inverse method
uses paired kinds. `R2rNorm` has tenferro's scale-only meaning and affects
both directions. R2R and DHT share the same-type carrier's commit after the
final stage agreement.

The short local checks use the existing direct cosine, sine, and Hartley
oracles. The native suite runs its engine path in a separate MPI binary from
the legacy native wrappers. Allocation checks compare first and later calls
with zero-extent controls; they measure caller-thread Rust allocations, not
MPI's or FFTW's internal allocations. The T0 runtime and live-byte gates are
still part of the fourth slice. The Lean and TLC models do not prove these
Rust execution paths.

## Collections over the unified plan (E0 PR 4, collections unit)

Date: 2026-12-12. Branch `e0-final-235` from `dev` at `5671f70`. Scope: the
collections unit only. T0 gates, benchmarks and the timing/overlap slices stay
with their own units.

### Shape

`forward_many_into` and `inverse_many_into` exist for all five families, and the
same-type plan adds `forward_many_in_place` and `inverse_many_in_place`. The
arguments are the existing single call's `PencilArray` or `MpiFftInPlaceArray`
slices, one workspace, and `&MpiFftRunOptions`; the result is
`Result<MpiFftRunReport<N>, CollectionError<MpiFftError>>`. No collection owner,
no per-family error type and no backward variant is added, because the unified
surface has no backward call.

### Agreement

The legacy helpers in `distributed/collections.rs` carry the contract:
`begin` agrees the five-word header and the execution descriptor, `member_result`
agrees one member's preflight and picks the indexed error, and `execute_member`
keeps the single call's own closing agreement and turns a member panic into MPI
fail-stop after unwinding owned guards. Only their visibility and payload
genericity changed: `member_result` and `execute_member` now return the member's
payload, so a collection keeps each member's report instead of discarding it.

The collection agrees its own operation word, `146..=149`, one per direction and
mode, and a per-impl family word. Every single-call word is lower, so a
collection and a single call on one communicator fail the header on both sides
instead of half executing, and a collection of one family cannot meet a
collection of another. The operation word carries `timing` and `overlap` in bits
32 and 33, so the header agrees the options without copying the descriptor.
Callers must pass their members in the same order on every rank.

### Preflight and indexed errors

Each member is preflighted with the same checked function its single call uses,
and every rank agrees the outcome before the loop moves on, so a rejecting
member reports its index and no array is written. A run option that every rank
rejects is reported as the first member's error, which keeps the single API's
wording. An option only some ranks reject is a descriptor mismatch and reports
`HeaderMismatch`. Execution then runs the single call per member, so a
mid-collection failure carries its index, keeps the earlier members' outputs,
and leaves a failed carrier poisoned. Ranks whose single call returned an error
report `Member`. A rank whose call succeeded reports `PeerExecution` if a peer
failed.

### Report

`timing = false` reports `None` and reads no clock. With `timing = true`, each
slot's counts and durations are the sums over the successful members, taken from
the member reports the collection now keeps, and `total` is the collection's own
wall clock, which includes its agreement and every member preflight. No report
array or `Vec` is built per member.

### Verification

`crates/pencil-fft/tests/collections.rs` runs the unified collections in the same
MPI process as the legacy families, at one, four and six ranks. Values come from
the matching single call, so the check is against the plan the collection wraps.
`collections_unified` also covers the timing sums, the overlap option on both
transport kinds, an empty and an asymmetric collection, a rejected member at a
later index, a foreign workspace and a rejected spectrum at index one.

`distributed::unified::tests::collective_agreement_rank_asymmetry_and_in_place_poison`
covers the mixed single/collection header, a member only one rank rejects, and an
injected mid-run failure at the second member: the first carrier is committed,
the second stays poisoned and the third is untouched. The panic entry keeps one
test and gains a `unified` mode of `PENCIL_COLLECTION_PANIC_SUBPROCESS`, which
arms the private `PANIC_MEMBER` hook inside the unified single call's poison
transaction. `collections_panic.sh` runs both modes at one, four and six ranks
and checks the same three markers and status 86 in six fresh process groups.
