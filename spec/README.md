# PencilSpec (Lean 4 + Mathlib & TLA+)

Standalone formal specifications, algebraic proofs, and finite-state protocol
models, decoupled from the Rust Cargo workspace.

Both the Lean 4 project (`spec/lean/`) and the TLA+ protocol models (`spec/tla/`)
are organized into three dependency-ordered layers:

```text
Spec  <  Algorithm  <  Impl
```

- **`Spec/`**: First-principles mathematical and public API contracts,
  independent of concrete algorithms or Rust/MPI data representations.
- **`Algorithm/`**: Concrete algorithmic models and proofs refining `Spec/`
  contracts (floor-rule partitioning, column-major offsets, complemented-MAX
  preflight, binary-search ownership, chunked/packed exchanges, R2R/DHT
  reductions to C2C).
- **`Impl/`**: Concrete protocol state machines (`spec/tla/Impl/`) refining
  `Spec/` safety contracts, and Aeneas-extracted Rust kernels plus end-to-end
  refinement proofs (`spec/lean/PencilSpec/Impl/`).

Layer direction (`Spec < Algorithm < Impl`) is enforced mechanically in both
Lean (`audit_layers.py`, `verify_lean.sh` `moduleData.imports` check, and
`test_layer_audit.sh`) and TLA+ (`audit_tla_layers.py`).

## Lean 4 Modules (`spec/lean/`)

### `PencilSpec.Spec.*` (first-principles contracts)

| Path | Covers |
|---|---|
| [`lean/PencilSpec/Spec/Fft.lean`](lean/PencilSpec/Spec/Fft.lean) | Unnormalized DFT, DHT, and 8 R2R (DCT/DST-I..IV) definitions and inversion theorems |
| [`lean/PencilSpec/Spec/R2cNd.lean`](lean/PencilSpec/Spec/R2cNd.lean) | Exact Hermitian symmetry, R2C/C2R inversion, N-D axis-separable DFT |
| [`lean/PencilSpec/Spec/Distribution.lean`](lean/PencilSpec/Spec/Distribution.lean) | Abstract `Partition1D` (bounds + unique owner, derived `sum_lengths`, optional `Balanced`), `PencilDist`, `LocalStorageLayout`, kept distinct from concrete `PublicFloorRule` and `PublicColMajorContract` |
| [`lean/PencilSpec/Spec/Remap.lean`](lean/PencilSpec/Spec/Remap.lean) | Periodic affine `destination -> source` bijection, value preservation, and `SameAffineMap` vs `RawOffsetAgreement` |
| [`lean/PencilSpec/Spec/Transpose.lean`](lean/PencilSpec/Spec/Transpose.lean) | Local/distributed transpose value preservation, `UniqueValueOrigin`, and API state-preservation / pre-callback boundaries |
| [`lean/PencilSpec/Spec/Collectives.lean`](lean/PencilSpec/Spec/Collectives.lean) | `CollectiveAgree` vs `CollectiveAllValid`, exact associative-commutative monoid partition invariance, `CheckedSumExactOnSuccess`, and `GatherPreservesValues` |
| [`lean/PencilSpec/Spec/FftApi.lean`](lean/PencilSpec/Spec/FftApi.lean) | `pencil-fft` public API contracts: axis resolution, real-axis-last / half-spectrum parity ambiguity, `FftNorm`/`R2rNorm`, DCT-I length-1 rejection, and tolerance-bounded endpoint acceptance separated from exact Hermitian symmetry |

### `PencilSpec.Algorithm.*` (concrete algorithms refining `Spec`)

| Path | Covers |
|---|---|
| [`lean/PencilSpec/Algorithm/ArrayLayout.lean`](lean/PencilSpec/Algorithm/ArrayLayout.lean) | Floor-rule partitioning (`floorPartition1D`, `Balanced`, `PublicFloorRule`), column-major offsets (`PublicColMajorContract`), route conservation |
| [`lean/PencilSpec/Algorithm/SpatialRemap.lean`](lean/PencilSpec/Algorithm/SpatialRemap.lean) | Affine remap (`i128` bounds, residue reduction), binary-search ownership, checked peer slots, and value preservation refining `Spec.Remap` |
| [`lean/PencilSpec/Algorithm/Transpose.lean`](lean/PencilSpec/Algorithm/Transpose.lean) | Local transpose value-level correctness (`LocalTransposePlan::execute_views`) refining `Spec.Transpose` |
| [`lean/PencilSpec/Algorithm/TransposeBuffer.lean`](lean/PencilSpec/Algorithm/TransposeBuffer.lean) | Packed peer buffer slot bijection and disjoint segments |
| [`lean/PencilSpec/Algorithm/TransposeDistributed.lean`](lean/PencilSpec/Algorithm/TransposeDistributed.lean) | Distributed transpose region agreement, `Pencil.toPencilDist`, and unique destination writers |
| [`lean/PencilSpec/Algorithm/TransposeExchange.lean`](lean/PencilSpec/Algorithm/TransposeExchange.lean) | Flat send/exchange/unpack and `skip_self` value preservation refining `Spec.Transpose` |
| [`lean/PencilSpec/Algorithm/RegionWalk.lean`](lean/PencilSpec/Algorithm/RegionWalk.lean) | Contiguous/strided loop cursor and lane-to-storage correspondence |
| [`lean/PencilSpec/Algorithm/Reductions/DhtViaC2c.lean`](lean/PencilSpec/Algorithm/Reductions/DhtViaC2c.lean) | DHT via complex forward DFT + mirror extraction |
| [`lean/PencilSpec/Algorithm/Reductions/R2rViaC2c.lean`](lean/PencilSpec/Algorithm/Reductions/R2rViaC2c.lean) | All 8 R2R transforms via symmetric/antisymmetric embedding + complex forward DFT |
| [`lean/PencilSpec/Algorithm/Preflight.lean`](lean/PencilSpec/Algorithm/Preflight.lean) | Complemented MAX, fixed header and chunked descriptor agreement, and preflight flags refining `Spec.Collectives` |
| [`lean/PencilSpec/Algorithm/Collectives.lean`](lean/PencilSpec/Algorithm/Collectives.lean) | `gather` metadata and unpack, checked signed sums (with grouping-sensitive overflow counterexample), and ordered extrema / Boolean reductions refining `Spec.Collectives` |

### Protocol proofs

[`Spec/Protocol.lean`](lean/PencilSpec/Spec/Protocol.lean) defines stuttering,
trace refinement and weak fairness for the union of state-changing steps.
[`Algorithm/P2pOverlap/`](lean/PencilSpec/Algorithm/P2pOverlap/) models any
positive rank count and directed peer graph. It checks receive and send order,
callback results, synchronous send completion and the final status reduction.
The proofs assume that callbacks terminate and transport is faithful.

[`ProtocolClaims.lean`](lean/PencilSpec/Algorithm/ProtocolClaims.lean) checks the
required theorem statements independently of their proofs. Both families retain
concrete witnesses and contract-breaking executions. For the finite translation
check, see the [migration procedure](../docs/worklogs/protocol-migration.md).

[`Algorithm/CollectiveProtocol/`](lean/PencilSpec/Algorithm/CollectiveProtocol/) models
blocking collectives as joint actions. It preserves the common header and chunk
order in `preflight.rs`, the request and reply counts in `spatial_remap.rs`, and
the seed, rank-ordered blocks and successful integer-sum retry in `collectives.rs`.
It computes the first failing agreement before execution because the input fixes
the fault. Every call up to that agreement remains a separate transition.

The proofs cover nonempty finite rank sets in the modeled scenarios. They assume
faithful synchronous transfer, representative descriptor lengths and identical
gather block counts on the two sides. They do not cover independent arrival times,
all Rust sum failure paths (including the extra overflow reduction), or extraction
of MPI code. The progress theorem assumes weak fairness of state-changing steps
and includes the second call after a mixed header rejection.

### `PencilSpec.Impl.*` (Aeneas-extracted Rust kernels and refinement proofs)

| Path | Covers |
|---|---|
| [`lean/PencilSpec/Impl/ScalarKernel.lean`](lean/PencilSpec/Impl/ScalarKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-array/src/scalar_kernel.rs`](../crates/pencil-array/src/scalar_kernel.rs) (`partition_range_bounds`, `rem_euclid_pos`, `affine_coordinate_axis`, `partition_owner`) with zero custom axioms; guarded against drift by [`ScalarKernel.sha256`](lean/PencilSpec/Impl/ScalarKernel.sha256) |
| [`lean/PencilSpec/Impl/ScalarKernelRefinement.lean`](lean/PencilSpec/Impl/ScalarKernelRefinement.lean) | Panic-freedom, overflow-freedom, error completeness, and exact refinement of all four extracted Rust scalar kernels into `Algorithm.ArrayLayout`, `Algorithm.SpatialRemap`, `Spec.Distribution`, and `Spec.Remap` |

## TLA+ Protocol Models (`spec/tla/`)

See [`tla/README.md`](tla/README.md) for details.

| Path | Layer | Covers |
|---|---|---|
| [`tla/Spec/CollectiveOperationContract.tla`](tla/Spec/CollectiveOperationContract.tla) | `Spec` | Safety-only abstract lifecycle for collective admission, payload activation/writes, outcome agreement, and retry after rejection |
| [`tla/Spec/P2pTransposeContract.tla`](tla/Spec/P2pTransposeContract.tla) | `Spec` | Safety-only abstract contract for preflight/reserve gating, recv-before-callback, send-drain before return, and outcome precedence |
| [`tla/Impl/CollectiveProtocol.tla`](tla/Impl/CollectiveProtocol.tla) | `Impl` | Blocking collective phase agreement, remap exchanges, gather rendezvous, retry recovery, liveness, and `AbstractSpec` refinement |
| [`tla/Impl/P2pOverlapProtocol.tla`](tla/Impl/P2pOverlapProtocol.tla) | `Impl` | `pencil-array` preflight/reservation and P2P callback-overlap protocol, liveness, and `AbstractSpec` refinement |

## Trust Boundaries and Unverified Assumptions

The formal proofs verify mathematical contracts, protocol models, and the
Aeneas-extracted scalar kernels in `crates/pencil-array/src/scalar_kernel.rs`.
The following remain outside the formal proof boundary:

- **Rust-to-Lean correspondence**: `crates/pencil-array/src/scalar_kernel.rs`
  (`partition_range_bounds`, `rem_euclid_pos`, `affine_coordinate_axis`,
  `partition_owner`) is mechanically extracted by Charon and Aeneas into
  `PencilSpec.Impl.ScalarKernel` and proven equivalent to `Algorithm/` and
  `Spec/` in `PencilSpec.Impl.ScalarKernelRefinement` (drift is caught by
  `ScalarKernel.sha256` in `verify_lean.sh`). Remaining Rust modules in
  `crates/pencil-array` and `crates/pencil-fft` (wrapper error mapping,
  packed exchanges, preflight/collectives, and FFT orchestration) remain
  hand-modeled in `Algorithm/` and verified by review and tests.
- **Charon and Aeneas translation soundness**: `Impl/` proofs trust Charon's
  Rust MIR extraction and Aeneas's Lean 4 semantics (`Aeneas.Std`).
- **MPI runtime & transport**: TLA+ models assume exact collective reductions,
  ordered point-to-point transport without message corruption or MPI error
  returns, and do not model asynchronous MPI progress or arbitrary rank crash.
  In `CollectiveProtocol.tla`, gather send and receive use the same `Count(r)`
  (block-count agreement is checked in Lean, not modeled independently in TLC).
- **Floating-point arithmetic**: Lean FFT/R2R/DHT proofs are over exact `ℝ`/`ℂ`;
  IEEE-754 rounding, NaN, signed-zero bit patterns, and finite-precision
  tolerance calibration are tested in Rust/FFTW reference suites.
- **OS, memory allocator, and panic unwinding**: Rust allocator failures beyond
  modeled `try_reserve` gates, FFI safety, and arbitrary panic rollback after a
  user callback has mutated destination buffers are outside these models.

## Verification

Lean 4 (uses `leanprover/lean4:v4.36.0`, `mathlib v4.36.0`, and pinned
`AeneasVerif/aeneas` Lean runtime without needing Charon or Aeneas binaries in
CI; checks the canonical two-file `ScalarKernel.sha256` manifest, runs
comment-aware `audit_layers.py`, builds `PencilSpec` failing on any `sorry`
warning, runs isolated layer, namespace, discriminant-instance, manifest,
protocol and `sorry` audit cases in `test_layer_audit.sh`, runs 18 two-sided `Spec`-only
witnesses and counterexamples in `test_spec_soundness.sh`, and audits every
declaration namespace, source-range provenance, `moduleData` import edge, and
axiom against `{propext, Classical.choice, Quot.sound}`):

```sh
cd spec/lean
lake exe cache get
./verify_lean.sh
```

Local regeneration and drift check after editing
`crates/pencil-array/src/scalar_kernel.rs` (requires Charon and Aeneas binaries
from the pinned `AeneasVerif/aeneas` release):

```sh
./spec/lean/extract_aeneas.sh --aeneas-dir /path/to/aeneas
./spec/lean/extract_aeneas.sh --check --aeneas-dir /path/to/aeneas
```

TLA+ (requires Java and pinned `tla2tools.jar` v1.7.4; verifies jar SHA-256,
runs `audit_tla_layers.py` 20 negative/edge self-tests and SANY-AST-backed
layer/config audit, checks all 8 positive `Impl/` configs with `AbstractSpec`
refinement and nonzero initial states, 4 reachability witnesses expecting exit
code 12, and 11 `AbstractSpec`-breaking mutations expecting exit code 13):

```sh
./spec/tla/verify_tla.sh /path/to/tla2tools.jar
```

CI runs both in [`.github/workflows/formal-spec.yml`](../.github/workflows/formal-spec.yml)
on changes to `spec/**`, `crates/pencil-array/src/scalar_kernel.rs`, or the
workflow file itself, plus manual dispatch.
