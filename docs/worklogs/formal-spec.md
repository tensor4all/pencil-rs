# Standalone Lean 4 formal specifications (`spec/`)

## Protocol migration (#297, #306)

Lean now checks both communication protocols. The independent contract proofs,
weak-fair termination theorems, four execution witnesses and eleven mutation
counterexamples replace the finite TLC checks. See the [current verification
instructions](../../spec/README.md#verification) and the [migration evidence](protocol-migration.md).
The historical phases below refer to the [pre-removal tree](https://github.com/tensor4all/pencil-rs/tree/9a363107ec586358e10495ffcc93349e60b857a1/spec/tla)
or earlier versions. Their TLC commands are not current build requirements.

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
    conservation), and `spec/PencilSpec/Transpose.lean`,
    `spec/PencilSpec/TransposeBuffer.lean`,
    `spec/PencilSpec/TransposeDistributed.lean` plus
    `spec/PencilSpec/TransposeExchange.lean` (value-level correctness of the
    local and the distributed transpose: the layout offset bijection, the
    permutation loop of `execute_views`, the flat peer buffers of the packed
    exchange, the send/receive region agreement, the disjointness and
    exactly-once write claims, and the end-to-end value preservation across
    ranks through the real send and receive buffers, including the `skip_self`
    direct copy), and `spec/PencilSpec/RegionWalk.lean` (the modeled region
    walk's read and write indices agree with those specifications), and
    `spec/PencilSpec/SpatialRemap.lean` (the `SpatialRemapPlan` affine
    destination-to-source map over raw `i128` offsets, its per-axis and
    product bijection on the bounded coordinate box, and the binary-search
    `partition_owner`), and
    `spec/PencilSpec/Collectives.lean` (the `gather_layout` process-grid walk,
    the Cartesian rank map, the block table, exactly-once unpack, and
    reductions over rank-local blocks).
  - Algorithm-specific conformance proofs under `spec/PencilSpec/Reductions/`:
    `DhtViaC2c.lean` (single complex DFT + mirror extraction) and
    `R2rViaC2c.lean` (symmetric/antisymmetric embedding into a complex DFT,
    plus pairwise-disjoint in-bounds checks over the enumerated write-slot list
    and in-bounds output reads).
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
- **Pinned, non-required CI workflow (initial Wave 1 baseline; see Phase 1
  and Phase 2 sections below for the relocated `spec/lean/` layout, `v4.36.0`
  toolchain alignment, and added `scalar_kernel.rs` trigger)**:
  `.github/workflows/formal-spec.yml` pins all GitHub Actions by commit SHA,
  installs `elan` `v4.5.0` from a SHA-256-verified release archive (originally
  Lean `v4.37.0-rc2` via `spec/lean-toolchain` and pinned Mathlib in
  `spec/lake-manifest.json`), and verifies `tla2tools.jar` `v1.7.4` by SHA-256.
  The `v1.8.0` prerelease replaced the asset pinned in #270, breaking
  verification before TLC ran. The stable release's jar matches its published
  checksum and tag revision `5a47802`. Its four P2P runs reached the same
  distinct state counts as the previous pin. The workflow leaves
  `.github/workflows/ci.yml` and the `main` ruleset unchanged so ordinary Rust
  PRs outside the extracted scalar kernel pay zero formal-verification CI
  overhead.

## Alternatives Considered

- **Running Lean/TLA+ inside `.github/workflows/ci.yml` or adding them to the
  `main` ruleset**: Rejected to avoid slowing unrelated Rust PRs and to keep
  the repository ruleset stable until formal specs are a hard release gate.
- **Modeling eager/buffered MPI sends in TLA+**: Rejected because eager
  buffering can mask send/receive ordering deadlocks that surface on large
  messages or synchronous transports.
- **The region walk over lists** (issue #260): walking lists of paired
  extents, strides and counters was rejected in favour of a recursion over
  `Fin (n + 1)` that splits off axis `0` and reaches the outer axes through
  `Fin.succ` and `Fin.cons`. The types keep the counters and the extents the
  same length, and the existing `finColOff` and `finColDecode` apply
  unchanged.
- **Binding Rust code directly to Lean via FFI or automated extraction**:
  Rejected as out of scope; the Rust crates depend on MPI, `unsafe` FFI, and
  floating-point arithmetic that do not extract cleanly without heavy
  machinery.

## Verification Conclusions

- **Lean 4** (`./spec/verify_lean.sh`, Lean `v4.37.0-rc2` with Mathlib
  `v4.37.0-rc2`):
  - `lake build` succeeded with no `declaration uses 'sorry'` warnings.
  - The Wave 1 integration audit checked 1,493 declarations across 13
    `PencilSpec` modules. They depend only on `propext`, `Classical.choice`,
    and `Quot.sound`, so none uses
    `sorry` (`sorryAx`), `native_decide` (which adds an axiom of its own) or a
    custom axiom. `@[implemented_by]` and `@[extern]` are not checked: they
    change compiled code only, and reach a proof only through native
    evaluation, which needs such an axiom.
  - Spatial remap arithmetic (issue #266, Wave 1 Step B-1).
    [`SpatialRemap.lean`](https://github.com/tensor4all/pencil-rs/blob/a8894e1dbfe136d98d6a45c628c213f865fbae5b/spec/PencilSpec/SpatialRemap.lean) proves
    that reducing the raw offset before adding it does not change the final
    residue. The descriptor still compares raw offsets. If the extent fits
    `u64`, the normalized sum fits `i128` for any raw `i128` offset. The
    per-axis inverse yields the destination-to-source product bijection
    `affineCoordSetEquiv`. The modeled `partition_owner` shrinks `high - low`
    at each step and returns the unique `ArrayLayout` owner, even across
    empty ranges. The in-tree examples cover an extent-one reflection,
    an empty local box, one rank, and loss of injectivity when `sign = 0`.
    In an isolated copy, making the end of the search interval inclusive
    broke `partitionOwnerAux_sound`.
  - Spatial remap exchange (issue #266, Wave 1 Step B-2).
    `ValidPartition.flat` connects checked prefix displacements to the
    existing `PeerSlot` bijection and bounds every logical access. The
    source and destination use the same Cartesian rank enumeration.
    `Routes.ofPermutation` retains the order within each owner segment.
    `received_request_total` equates incoming request counts with the
    source length. `received_request_offset` decodes the source coordinate,
    proves that the incoming request belongs to the receiving rank, and
    gives its physical reply offset. `unpack_once` and `unpack_pencil_value`
    prove exactly one write of the intended affine source value at each
    destination offset and extra index. Zero extra elements omit payload
    slots, not spatial requests. Forcing every reply to use ordinal zero
    broke `unpack_value` in an isolated copy. The in-tree two-slot example
    shows that reversing a segment can change the destination value.
  - Value-level transpose correctness (issue #257). The local transpose proves
    the storage offset is a bijection from the local box onto
    `0 ..< local_len` (`off_bijOn`), that `logical_offsets`'s destination map is
    a bijection on the written range so every destination slot is written
    exactly once (`localIndex_bijective`), and that every in-box coordinate's
    destination slot receives its own source value (`localTranspose_value`). The
    distributed transpose proves the send and receive regions of one peer are
    the same rectangle (`sendRegion_eq_recvRegion`), that the receive regions
    partition the destination box and every destination storage slot has a
    unique writer (`recvRegion_existsUnique`, `unpack_write_unique`), and that
    the peer segments of both directions are disjoint and inside the workspace
    (`sendSeg_disjoint`, `sendSeg_lt_sendLen`, `recvSeg_disjoint`,
    `recvSeg_lt_recvLen`). The value theorem runs through the two real flat
    buffers: the pack fills the send buffer at
    `displacement * extra + e * spatial_len + payload` (`sendBuffer`), the
    exchange copies the sender's slice for `c t` into the receiver's slice for
    that sender (`exchangedBuffer_index`, with equal slice lengths from
    `recvSend_size`), and the unpack reads the receive buffer at that same
    index, spelled on `receive_spatial_displacement` (`unpackIndex`,
    `unpackIndex_eq`). `unpackSlot_value` chains the three, and
    `distributedTranspose_slot_value` states that the destination slot
    `e * localLen + off layoutD g` of the destination owner is written from the
    peer that holds `g` (`unpackSlot_writer`) with the source value at
    `e * localLen + off layoutS g` of the source owner
    (`distributedTranspose_owner_value`), for every in-bounds global coordinate
    and trailing index. The `skip_self` path is modelled separately
    (`skipSelfAt`): the direct copy for this rank's own peer without reading a
    buffer (`skipSelfAt_self`) and the unpack for every other peer
    (`skipSelfAt_peer`), with `skipSelf_slot_value` for the value and
    `skipSelf_written` plus `selfCopySlot_not_unpacked` and `dstSlot_inj` for
    the exactly-once writes. Both paths and both exchange directions are
    therefore covered: what the value theorems do not cover is listed below.
  - The region walk (issue #260). `advanceOuter` models `advance_region`:
    count up and add the stride, or subtract `counter * stride` before
    resetting the digit and carrying. `Walk.cursorAt p` applies the step `p`
    times from zero counters and `start = off r.lo`. Coordinate decoding is
    used to prove the model correct, not to construct the cursor.
    `advanceOuter_spec` preserves the bounds and offset invariant when the
    cursor has a next run, and `cursorAt_off` gives
    `offset + i * runStride = off (payloadCoord (p * runLen + i))`.
    `payloadCopy_pack`, `payloadCopy_unpack`, and `betweenCopy_eq` use that
    identity for contiguous and strided lanes. `slot_run`, `slot_inj`, and
    `storage_inj` show that each payload slot is one lane and that distinct
    lanes of the same region have distinct storage offsets. `pack_loop`,
    `unpack_loop`, and `self_loop` connect the modeled indices and values to
    the existing exchange specification. Removing the carry subtraction or
    reset breaks `advanceOuter_spec`; ignoring the stride in the strided
    branch breaks `runIndex_eq`.
  - Collective gather (issue #266, Wave 2 Step D part 1).
    [`Collectives.lean`](https://github.com/tensor4all/pencil-rs/blob/a8894e1dbfe136d98d6a45c628c213f865fbae5b/spec/PencilSpec/Collectives.lean) reuses
    `RegionWalk.advanceOuter` with reversed axes for `advance_coordinates`.
    `walk` visits each grid point once. `visitRank` applies the shared
    Cartesian bijection, so the loop need not visit blocks in rank order.
    `table_unique` proves that all observers fill the same count table.
    Given only the per-rank check of its own block against its view,
    `reductions_match` rules out divergence of the scalar MAX and MIN.
    `table_total` checks the sum of block sizes. `unpack_index` connects
    each physical offset to the column-major global destination, including
    the extra index. `unpack_once`, `gather_root_value`, and
    `unpack_seed_independent` derive coverage, values, and seed independence
    from this map. `unpack_empty` covers zero extra batches. The in-tree
    counterexample shows aliasing if the batch term is omitted. In a
    scratch copy, substituting zero for `w.2.val / L.localLen * globalLen p`
    made `lake env lean` fail at `unpack_index`. With Lean 4.37.0-rc2,
    `./spec/verify_lean.sh` audited 1,569 declarations across 14 modules
    using only the three allowed axioms.
  - Reductions (issue #266, Wave 3 Step D part 2). `Collectives.lean`
    models a rank's physical input order and the rank order of partials
    separately. `twoStage_sound` proves that success gives the exact sum
    of all input integers. `partials_fail_iff` accounts for local overflow
    before the exchange. `ranks_agree` derives the same arithmetic outcome
    at each receiver from the per-sender `all_gather_into` contract.
    `partition_counterexample` proves that `[MAX, 1, -1]` overflows within
    one block or across three singleton blocks, but succeeds when the last
    two values share a block. The examples instantiate `i32` and `i64`.
    In scratch copies, dropping the first partial broke `twoStage_sound`
    and reversing the received list broke `rankResult_eq`.
    `globalMin_perm`, `globalMax_perm`, `globalAny_perm`, and `globalAll_perm`
    permit a different number of ranks, empty ranks, and arbitrary changes
    in element order while preserving multiplicity. For globally empty
    inputs, extrema return `none`, `any` returns false, and `all` returns
    true. Checking only whether the outer list is empty broke `extreme_eq`.
    `./spec/verify_lean.sh` on Lean 4.37.0-rc2 audited 1,621 declarations
    across 14 modules using only the three allowed axioms.
  - Collective preflight agreement (issue #266 Wave 1 Step A).
    [`Preflight.lean`](https://github.com/tensor4all/pencil-rs/blob/a8894e1dbfe136d98d6a45c628c213f865fbae5b/spec/PencilSpec/Preflight.lean) proves that
    bitwise complement reverses the order and recovers the minimum from the
    second half of the header MAX. It proves that header and descriptor
    agreement detect every mismatched word. Equal-length descriptor slices
    with the same positive chunk width execute all chunks even after a
    mismatch. An empty slice performs no reduction. One `false` flag makes
    `collective_valid` return `false`; readiness alone does not fix lengths.
    The agreement sites use these count guarantees:

    | site | reduction | length fixed by |
    |---|---|---|
    | `preflight.rs` `agree_header` | one MAX over `2 * HEADER_WORDS = 10` `u64` words, `[header, !header]` | `HEADER_WORDS`, a crate constant |
    | `preflight.rs` `agree_words::<CHUNK>` | one MIN and one MAX per `CHUNK`-word chunk | a prior header, or a const generic every rank instantiates identically |
    | `preflight.rs` `agree_preflight`, `transpose.rs` `collective_valid` | one MIN over one `i32` | constant |
    | `spatial_remap.rs` `prepare` (8 `agree_stage` sites), `apply_views` | one MIN over one `i32` each | constant, ordered after the header and descriptor |
    | `spatial_remap.rs` `agree_signs` | MIN/MAX per `WORD_CHUNK` chunk over `N` sign words | `N`, which 1-based header word 3 also carries |
    | `spatial_remap.rs` `agree_pencil_metadata` | MIN/MAX over the `M`-word process grid and the `N`-word global shape, plus one size word | `M` and `N`, which 1-based header words 4 and 3 also carry |
    | `spatial_remap.rs` `agree_plan_descriptor` / `apply_views` descriptor | chunked MIN/MAX | the scalar length agreement for `prepare`, or the length in the `apply_views` header |
    | `collectives.rs` `prepare_map_reduce_many` | MAX over 4 `u64` words, followed by `collective_descriptor` | the fixed MAX agrees readiness and the descriptor length after the header agrees the input count |
    | `spatial_remap.rs` zero-sized `T` local return | no reduction; every rank returns a local `Err` | the agreed descriptor, which encodes `size_of::<T>()` and `type_name::<T>()` |
    | `collectives.rs` `prepare_layout` via `collective_descriptor` | readiness MIN, then MIN and MAX over `u32` words | the header's expected descriptor length |
    | `transpose.rs` `collective_descriptor` | `collective_valid` on readiness, then one MAX over `2 * len` | the header's descriptor length word |
    | `point_to_point_transpose.rs` `agree_preflight_and_reservation` | one MIN over two `i32` flags | constant |

    `topology.rs`'s constructor MIN/MAX and `pencil-fft`'s private duplicate of
    `agree_header` are outside the model. In-tree examples show that plain MAX
    misses a `[1, 2]` mismatch and that complementing twice need not recover a
    value outside the word width. In isolated copies, omitting `- 1` from the
    complement or using floor instead of ceiling division for the chunk count
    broke a proof.
- **TLA+** (`./spec/tla/verify_tla.sh`, OpenJDK 25 locally and Temurin 21
  in hosted `tla-models` CI):
  - All four 3-rank configurations (`P2pOverlap3Ranks.cfg`,
    `P2pOverlap3RanksSkipSelf.cfg`, `P2pOverlap3RanksSparse.cfg`,
    `P2pOverlap3RanksIdleRank.cfg`) passed with zero errors (7,946 / 3,995 /
    4,464 / 3,160 distinct states), verifying all 9 safety invariants (including
    `CallbackRanBeforeSendWait`), deadlock freedom, and `EventuallyAllDone`
    under `WF_vars(Next)`.
  - Negative checks confirmed that skipping `WaitSends` on callback panic
    violates `SendsDrainedBeforeFinalBarrier` (exit 12), skipping `RunCallback`
    violates `CallbackRanBeforeSendWait` (exit 12), and a missing
    `tla2tools.jar` exits non-zero.
  - The runner now registers each config with its model and gives each run a
    fresh TLC metadata directory. The old and new runners reached identical
    state counts on the four P2P configs. On OpenJDK 25.0.5.1 and TLC 1.8.0,
    `./spec/tla/verify_tla.sh /tmp/tla2tools-v1.8.0.jar` completed in 7.02 s
    in one local run. In a temporary copy, adding `Orphan.cfg` or `Orphan.tla`
    separately made the runner exit 1 before invoking TLC.
  - Collective protocol (issue #266, Wave 2 Step C-1). With the stable
    TLC v1.7.4 jar (revision `5a47802`), OpenJDK 25.0.5.1, and two workers,
    `./spec/tla/verify_tla.sh "$jar"` passed all eight configurations in
    239.51 seconds in one local run. The previous v1.8.0 prerelease
    (revision `308bdb6`) reached identical state counts. The new configurations reached 660 distinct states for mixed
    APIs, 158 for single-rank gather, 10,022 for three-rank gather, and
    6,304 for remap. In scratch copies, negated reachability checks produced
    witnesses for all-empty gather, root allocation failure alongside a
    peer metadata discrepancy, failure after requests, successful apply,
    and a successful retry after header mismatch.
  - Negative checks used `java -cp "$jar" tlc2.TLC -cleanup -workers auto
    -config <cfg> CollectiveProtocol.tla` on temporary model copies.
    Requiring `nonempty # {}` for non-root sends deadlocked all-empty
    gather (exit 11). Advancing only rank zero on a rejected header or
    giving one rank an unrelated phase at the allocation MIN violated
    `CollectiveShapeAndPhaseAgreement`. Replacing the count transpose with
    zeros violated `AlltoallvCountAgreement` (all three exit 12).

## Remaining Constraints and Unverified Areas

- **Collective agreement is modeled, not executed**: `Preflight.lean` proves
  facts about the reductions' arithmetic and their call counts. It does not
  model an MPI communicator, rank arrival, or mismatched collective call
  order. The chunk trace models `chunks(CHUNK)`'s count and coverage, not its
  slice internals. In `agree_words` every rank has the same slice length and
  chunk width. The call-site table states how the Rust paths arrange that.
- **Reduction proof boundary**: The arithmetic model starts after successful
  preparation and treats `none` in a checked sum as `IntegerOverflow` only.
  It assumes faithful MPI transfer. It does not prove agreement of local
  allocation errors. Ordered extrema use a total order with identity bounds,
  not IEEE NaNs or bitwise signed-zero behavior. Boolean inputs are the
  truth values after mapping. Stateful callback effects are outside the model.
- **Gather proof boundary**: `Collectives.lean` assumes a common validated
  pencil and Cartesian rank map, exact scalar reductions, and unchanged
  transfer of each block. It checks the indices and values of the unpack,
  not sequential writes, MPI execution, or machine integer conversions.
- **Exact real/complex arithmetic**: Lean proofs operate over exact `ℝ` and
  `ℂ`; IEEE-754 floating-point rounding, overflow, and backend accuracy remain
  covered by Rust unit/integration tests and the FFTW reference oracle.
- **The region walk is modeled lane by lane**: `RegionWalk.lean` proves natural
  number index equalities, not sequential memory updates. The specification
  already has bounds such as `PeerSlot.index_lt_len`, `unpackIndex.isLt`,
  `Layout.off_lt_localLen`, and `dstSlot_lt`. The correspondence to actual Rust
  slice lengths, `copy_from_slice` checks, `max_offset`, `debug_assert`s, and
  the separation of source and destination slices are outside the model.
  Rust skips empty regions and zero extra counts, and breaks after copying
  the last run without calling `advance_region`. The step theorem assumes a
  next run exists. The pack and unpack results use in-range extra indices;
  the self-copy result uses the extra index supplied by the caller.
- **Peer order**: the Rust side indexes every peer structure by subcommunicator
  rank. `build_peer_metadata` walks `peer_index` over `0..size`, records that
  index as `peer_rank`, and looks up that rank's single-axis coordinate
  (`rank_to_coordinates_into`) only to build the peer's regions, so the peer
  vector, the Alltoallv counts and displacements and the point-to-point peers
  are all in rank order. The model indexes peers by coordinate instead
  (`PeerSlot`, `sendRegion`, `recvRegion`), which identifies the rank order with
  the coordinate order. That holds for an `MPI_Cart_sub` subgroup of a
  cartesian communicator, whose ranks keep their parent coordinate order, but it
  is not proved in Lean. Only the displacement numbers depend on the
  identification, since the prefix sums follow the peer order; which value
  reaches which slot does not, because every count, displacement and peer index
  is taken in that same order.
- **Same topology on every rank, normal completion**: the model fixes one
  `Pencil` per side, that is the same global shape, process grid, decomposition
  and permutation on every rank, and assumes the exchange completes. A rank
  with a different topology, an MPI failure, a panic or a lost process is
  outside the model and remains covered by the Rust tests.
- **Spatial remap assumptions**: The arithmetic proof assumes a `u64`
  extent bound for the normalized `i128` sum. Request and reply proofs
  use validated layouts and counts, a Cartesian rank/coordinate bijection,
  an owner-monotone route permutation, and order-preserving MPI copies.
  They do not verify descriptor agreement, allocation, `usize` or MPI
  `Count` conversions, runtime datatypes, or MPI implementation behavior.
- **No mechanical Rust-to-spec link**: Correspondence between the Lean/TLA+
  definitions and Rust code (`crates/pencil-array`, `crates/pencil-fft`) is
  maintained by review and tests, not by code extraction or refinement proofs.
  In particular `Clone` is treated as a value-preserving copy, and the `usize`
  and MPI `Count` limits are outside the `ℕ` model: an offset that would
  overflow `usize` is not modelled, and the Rust preflight (`checked_mul`,
  `checked_add`) is what rejects it. Only the counts, and the Alltoallv
  displacements, have to fit MPI `Count` (`Count::try_from` on every count and
  on an Alltoallv displacement); the point-to-point displacements stay `usize`,
  since `transfer_region_regions` slices the payload buffer with them and they
  never become a `Count`, so a point-to-point exchange may exceed the `Count`
  range.
- **Separately enumerated R2R write slots**: `writtenIndices` in
  `spec/PencilSpec/Reductions/R2rViaC2c.lean` mirrors `buildEmbedding`'s write
  positions as an explicit list rather than being derived mechanically from
  `buildEmbedding`.
- **Finite-state TLA+ scope**: The P2P transpose uses three ranks. The
  collective protocol uses one or three ranks with representative message
  lengths, opaque payloads, and synchronous rendezvous. The model treats
  each blocking collective as a joint action. It does not verify arbitrary
  rank counts, MPI progress, process loss, or communicator corruption.
- **Non-required CI**: `.github/workflows/formal-spec.yml` triggers on
  `spec/**`, `crates/pencil-array/src/scalar_kernel.rs`, and the workflow file
  itself (plus `workflow_dispatch`), and is not a required check in the `main`
  ruleset.

## Phase 1: Three-Layer `Spec < Algorithm < Impl` Reorganization (#292, PR #293)

- **Relocation and three-layer split**: Relocated the Lean 4 project from
  `spec/` root to `spec/lean/` alongside `spec/tla/`. Reorganized both Lean 4
  and TLA+ into three dependency-ordered layers (`Spec < Algorithm < Impl`),
  enforced mechanically on actual import and `EXTENDS`/`INSTANCE` graphs.
- **First-principles `Spec/` contracts (Lean 4)**: Kept pure transform math in
  `Spec/Fft.lean` and `Spec/R2cNd.lean`, and added implementation-independent
  contracts in `Spec/Distribution.lean`, `Spec/Remap.lean`,
  `Spec/Transpose.lean`, `Spec/Collectives.lean`, and `Spec/FftApi.lean`.
  Relocated all 11 existing implementation-shaped modules into `Algorithm/`
  with zero theorem loss and added refinement theorems into `Spec/`.
- **Lean auditors and two-sided soundness checks**: Added comment-aware
  `spec/lean/audit_layers.py`, `CoreM` module-import, namespace, source-range,
  and standard-axiom (`{propext, Classical.choice, Quot.sound}`) auditing in
  `spec/lean/verify_lean.sh`, isolated layer/namespace/`sorry` mutation suites
  in `spec/lean/test_layer_audit.sh`, and 13 two-sided `Spec` witness and
  counterexample checks in `spec/lean/test_spec_soundness.sh`.
- **TLA+ three-layer split and SANY-backed audit**: Split `spec/tla/` into
  `Spec/` safety-only contracts (`CollectiveOperationContract.tla` and
  `P2pTransposeContract.tla`), reserved `Algorithm/`, and `Impl/` models
  (`CollectiveProtocol.tla` and `P2pOverlapProtocol.tla`) refining `Spec/` via
  `PROPERTIES AbstractSpec`. Added SANY-backed `spec/tla/audit_tla_layers.py`
  (20 self-tests), 4 reachability witnesses (TLC exit 12), and 11
  `AbstractSpec`-breaking mutations (TLC exit 13) in `spec/tla/verify_tla.sh`
  using pinned `tla2tools.jar` `v1.7.4`.
- **Phase 1 verification (`bc38ce3`, merged to `dev` in `1e8f11b`)**:
  `verify_lean.sh` verified 1,903 declarations across 19 modules (22 layer
  audit cases, 13 soundness checks, standard axioms only); `verify_tla.sh`
  passed all 8 positive configs, 4 reachability witnesses, and 11 mutations.

## Phase 2: Aeneas Rust-to-Lean Extraction and Refinement (#294)

- **Zero-dependency Rust scalar kernel (`crates/pencil-array/src/scalar_kernel.rs`)**:
  Extracted `partition_range_bounds`, `rem_euclid_pos`,
  `affine_coordinate_axis`, and `partition_owner` into a private standalone
  module with no external crate imports and no `#[cfg]` divergence. Wired
  `geometry::partition_range`, `spatial_remap::affine_coordinate`, and
  `spatial_remap::partition_owner` to call `scalar_kernel` directly so the
  compiled Rust kernels and extracted Lean definitions are identical. Making
  `rem_euclid_pos` return `Result<i128, AffineKernelError>` (rejecting
  `modulus <= 0` before `%`) makes all four kernels total and panic-free
  across their entire machine integer domains (including `(i128::MIN, -1)`),
  while primitive `%` and `+` plus lossless `usize` to `i128` casts eliminate
  unmodeled stdlib axioms (`TryFrom` and `i128::rem_euclid`) from the Aeneas
  output.
- **Toolchain alignment and single Lake project**: Aligned
  `spec/lean/lean-toolchain` and `mathlib` from `v4.37.0-rc2` to stable
  `v4.36.0` (updating two `Complex.exp_natCast_mul` references to
  `Complex.exp_nat_mul` in `Spec/Fft.lean` and `Spec/R2cNd.lean`) to match the
  pinned `AeneasVerif/aeneas` Lean runtime
  (`b89ab1eb38812ae8d668fae9974bbb92ca3eb37f`, `subDir = "backends/lean"`,
  prebuilt release oleans).
- **Local-only extraction with CI anti-drift enforcement**: Added
  `spec/lean/extract_aeneas.sh` (snapshotting `scalar_kernel.rs` before running
  pinned `charon` and `aeneas`, normalizing paths, rejecting mid-run working
  tree edits, and offering `--check` mode) to generate
  `PencilSpec/Impl/ScalarKernel.lean` and the canonical two-file manifest
  `PencilSpec/Impl/ScalarKernel.sha256`. CI never installs Charon or Aeneas
  binaries; instead `verify_lean.sh` compares `ScalarKernel.sha256` against a
  freshly computed two-file `sha256sum` of `crates/pencil-array/src/scalar_kernel.rs`
  and `ScalarKernel.lean`, and `.github/workflows/formal-spec.yml` triggers on
  `crates/pencil-array/src/scalar_kernel.rs`. Updated `verify_lean.sh` and
  `test_layer_audit.sh` (29 cases) to accept Aeneas's root-level simple
  `instDiscriminant<Enum><Int>` instances strictly in SHA-256-pinned
  Aeneas-extracted `Impl/` modules (`PencilSpec.Impl.ScalarKernel`) for
  inductive types defined in the same module whose declaration range encloses
  the instance's attribute range, rejecting handwritten local, sibling,
  child-module, and macro-emitted instances as well as truncated manifests.
- **End-to-end refinement proofs (`PencilSpec/Impl/ScalarKernelRefinement.lean`)**:
  Proved panic-freedom, overflow-freedom across all supported `usize` widths
  (`<= 64` bits) and all `i128` offsets, error completeness, and exact
  equivalence of all four extracted Rust functions with
  `Algorithm.ArrayLayout` and `Algorithm.SpatialRemap`, refining
  `Spec.Distribution` (`Partition1D`, `PublicFloorRule`, `Balanced`, unique
  owner) and `Spec.Remap` (`affineAxis`).
- **Narrowed trust boundary**: The four scalar/index kernels in
  `crates/pencil-array/src/scalar_kernel.rs` are now mechanically linked from
  Rust to `Spec/` (trusting Charon/Aeneas translation semantics and the
  `ScalarKernel.sha256` check). Higher-level Rust orchestration, error mapping,
  MPI runtime behavior, and floating-point arithmetic remain outside the formal
  proof boundary as documented in [`spec/README.md`](../../spec/README.md).
