# Standalone Lean 4 and TLA+ Formal Specifications (`spec/`)

## Chosen Approach and Rationale

- **Standalone tree decoupled from Cargo**: All formal artifacts live under
  `spec/` (`spec/PencilSpec/` for Lean 4 + Mathlib, `spec/tla/` for TLA+
  protocol models) rather than inside `crates/`. This keeps `cargo test`,
  `cargo doc`, MSRV checks, and downstream crates free of Lean, Mathlib, or
  Java prerequisites.
- **Two-layer Lean 4 structure**:
  - Implementation-independent mathematical contracts:
    `spec/PencilSpec/Spec.lean` (FFTW conventions for 1-D DFT, DHT, and all
    eight R2R kinds DCT-I..IV / DST-I..IV, valid lengths, paired backward
    kinds, normalization factors, real/imaginary independence, and inversion),
    `spec/PencilSpec/R2cNd.lean` (Hermitian half-spectrum symmetry, exact
    R2C/C2R inversion for even and odd lengths, and N-D axis separability), and
    `spec/PencilSpec/ArrayLayout.lean` (floor-rule partitioning, column-major
    offset/decode bijection, and transpose interval-intersection routing and
    conservation).
  - Algorithm-specific conformance proofs under `spec/PencilSpec/Reductions/`:
    `DhtViaC2c.lean` (single complex DFT + mirror extraction) and
    `R2rViaC2c.lean` (symmetric/antisymmetric embedding into a complex DFT,
    plus pairwise-disjoint in-bounds writes and in-bounds output reads).
  - Separating the mathematical specification from specific reductions lets
    Rust backends or reductions change without invalidating the specification
    layer.
- **TLA+ protocol model under synchronous MPI progress**:
  `spec/tla/P2pOverlapProtocol.tla` models
  `agree_preflight_and_reservation`, `execute_point_to_point_exchange_core`,
  and `execute_point_to_point_exchange_callback` in
  `crates/pencil-array/src/point_to_point_transpose.rs`. `WaitNextSend`
  requires the peer receiver to have completed its matching receive
  (`r \in completedRecv[d]`), modeling strict synchronous/rendezvous MPI send
  completion. Proving deadlock freedom under synchronous sends implies
  deadlock freedom under eager and buffered MPI implementations as well.
- **Pinned, non-required CI workflow**: `.github/workflows/formal-spec.yml`
  runs `lean-proofs` (Lean `v4.37.0-rc2` via `spec/lean-toolchain` and pinned
  Mathlib in `spec/lake-manifest.json`) and `tla-models` (`tla2tools.jar`
  `v1.8.0` verified by SHA-256) only when `spec/**` or that workflow changes
  (plus `workflow_dispatch`). `.github/workflows/ci.yml` and the `main`
  ruleset remain unchanged so ordinary Rust PRs pay zero formal-verification
  CI overhead.

## Alternatives Considered

- **Running Lean/TLA+ inside `.github/workflows/ci.yml` or adding them to the
  `main` ruleset**: Rejected to avoid slowing unrelated Rust PRs and to keep
  the repository ruleset stable until formal specs are a hard release gate.
- **Modeling eager/buffered MPI sends in TLA+**: Rejected because eager
  buffering can mask send/receive ordering deadlocks that surface on large
  messages or synchronous transports.
- **Binding Rust code directly to Lean via FFI or automated extraction**:
  Rejected as out of scope; the Rust crates depend on MPI, `unsafe` FFI, and
  floating-point arithmetic that do not extract cleanly without heavy
  machinery.

## Verification Conclusions

- **Lean 4** (`./spec/verify_lean.sh`, Lean `v4.37.0-rc2` with Mathlib
  `v4.37.0-rc2`, run locally on `702a6fc` and in hosted `lean-proofs` CI):
  - `lake build` succeeded (4,261 jobs, exit 0).
  - Zero `sorry`, `implemented_by`, `native_decide`, or custom `axiom`
    declarations under `spec/PencilSpec/`.
  - All 29 public `theorem` declarations audited via `#print axioms` depend
    only on standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
- **TLA+** (`./spec/tla/verify_tla.sh`, TLC2 `v1.8.0` on OpenJDK 25 locally
  and Temurin 21 in hosted `tla-models` CI):
  - All four 3-rank configurations (`P2pOverlap3Ranks.cfg`,
    `P2pOverlap3RanksSkipSelf.cfg`, `P2pOverlap3RanksSparse.cfg`,
    `P2pOverlap3RanksIdleRank.cfg`) passed with zero errors (7,946 / 3,995 /
    4,464 / 3,160 distinct states), verifying all 8 safety invariants, deadlock
    freedom, and `EventuallyAllDone` under `WF_vars(Next)`.
  - Negative checks confirmed that skipping `WaitSends` on callback panic
    violates `SendsDrainedBeforeFinalBarrier` in TLC (exit 12) and that a
    missing `tla2tools.jar` exits non-zero.

## Remaining Constraints and Unverified Areas

- **Exact real/complex arithmetic**: Lean proofs operate over exact `ℝ` and
  `ℂ`; IEEE-754 floating-point rounding, overflow, and backend accuracy remain
  covered by Rust unit/integration tests and the FFTW reference oracle.
- **No mechanical Rust-to-spec link**: Correspondence between the Lean/TLA+
  definitions and Rust code (`crates/pencil-array`, `crates/pencil-fft`) is
  maintained by review and tests, not by code extraction or refinement proofs.
- **Finite-state TLA+ scope**: TLC checks 3-rank configurations covering full,
  skip-self, asymmetric sparse, and idle-rank graphs; arbitrary rank counts
  and MPI process loss / communicator corruption are outside the model.
- **Axiom audit selector**: `spec/verify_lean.sh` extracts `^theorem`
  declarations for `#print axioms` (public helper `lemma` declarations in
  `Spec.lean` are checked only by `lake build` and the forbidden-escape grep).
- **Non-required CI**: `.github/workflows/formal-spec.yml` does not trigger
  on Rust-only PRs and is not a required check in the `main` ruleset.
