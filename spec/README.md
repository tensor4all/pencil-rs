# PencilSpec (Lean 4 and Mathlib)

The standalone Lean project in `spec/` verifies mathematical contracts,
communication protocols and extracted Rust scalar kernels. It has three layers:

```text
Spec  <  Algorithm  <  Impl
```

- **`Spec/`**: First-principles mathematical and public API contracts,
  independent of concrete algorithms or Rust/MPI data representations.
- **`Algorithm/`**: Concrete algorithmic models and proofs refining `Spec/`
  contracts (floor-rule partitioning, column-major offsets, complemented-MAX
  preflight, binary-search ownership, P2P and collective protocols, packed
  exchanges, and R2R/DHT reductions to C2C).
- **`Impl/`**: Aeneas-extracted Rust kernels and end-to-end refinement proofs.

`verify_lean.sh` enforces the layer order on the compiled imports, and
`test_layer_audit.sh` checks that it rejects violations.

## Lean 4 Modules (`spec/`)

### `PencilSpec.Spec.*` (first-principles contracts)

| Path | Covers |
|---|---|
| [`PencilSpec/Spec/Fft/Dft.lean`](PencilSpec/Spec/Fft/Dft.lean) | Unnormalized DFT, DHT, and 8 R2R (DCT/DST-I..IV) definitions and inversion theorems |
| [`PencilSpec/Spec/Fft/R2cNd.lean`](PencilSpec/Spec/Fft/R2cNd.lean) | Exact Hermitian symmetry, R2C/C2R inversion, N-D axis-separable DFT |
| [`PencilSpec/Spec/Fft/TransformLaws/`](PencilSpec/Spec/Fft/TransformLaws/) | Laws of `globalTransform`. `Kernels`: axis lists and one-dimensional orthogonality. `Inversion`: linearity, locality and round trips. `Parseval`: energy with endpoint weights. `Convolution`: circular convolution (see [Transform laws](#transform-laws)) |
| [`PencilSpec/Spec/Array/Distribution.lean`](PencilSpec/Spec/Array/Distribution.lean) | Abstract `Partition1D` (bounds + unique owner, derived `sum_lengths`, optional `Balanced`), `PencilDist`, `LocalStorageLayout`, kept distinct from concrete `PublicFloorRule` and `PublicColMajorContract` |
| [`PencilSpec/Spec/Array/Remap.lean`](PencilSpec/Spec/Array/Remap.lean) | Periodic affine `destination -> source` bijection, value preservation, and `SameAffineMap` vs `RawOffsetAgreement` |
| [`PencilSpec/Spec/Array/Transpose.lean`](PencilSpec/Spec/Array/Transpose.lean) | Local/distributed value preservation, `UniqueValueOrigin`, API state and pre-callback boundaries, transport-specific MPI count and displacement limits, conditional `WellFormedPlanPeers` post-count discharge, initialized workspace requirements, execution preflight, and timing observations with inactive-field constraints |
| [`PencilSpec/Spec/Array/Collectives.lean`](PencilSpec/Spec/Array/Collectives.lean) | `CollectiveAgree` vs `CollectiveAllValid`, four-stage collective and five-stage P2P preflight contracts, asymmetric local errors, exact monoid partition invariance, `CheckedSumExactOnSuccess`, and `GatherPreservesValues` |
| [`PencilSpec/Spec/Array/ArrayOps.lean`](PencilSpec/Spec/Array/ArrayOps.lean) | Local array access, pointwise validation, uniform and asymmetric collective norm and map-reduce contracts |
| [`PencilSpec/Spec/Array/ArrayConstruction.lean`](PencilSpec/Spec/Array/ArrayConstruction.lean) | Axis and decomposition validation, computable permutations, zero-first extra shapes, six-stage topology construction preflight, topology queries, pencil construction order, and arbitrary-coordinate floor ranges |
| [`PencilSpec/Spec/Fft/FftApi.lean`](PencilSpec/Spec/Fft/FftApi.lean) | `pencil-fft` public API contracts: axis resolution, real-axis-last / half-spectrum parity ambiguity, `FftNorm`/`R2rNorm`, and DCT-I length-1 rejection |

### Public API coverage

These specifications describe observable behavior. A row does not imply that
Lean extracted the Rust implementation or proved that it satisfies the contract.

| `pencil-array` API | Spec module and contract |
|---|---|
| `SpatialAxis`, `AxisPermutation`, `Decomposition`, `ExtraShape`, `MpiTopology`, and `Pencil` constructors | [`ArrayConstruction`](PencilSpec/Spec/Array/ArrayConstruction.lean) specifies validation and error precedence, a computable permutation inverse, topology preflight and queries, including the raw rank-coordinate kernel's output-buffer length check, default decomposition, reconfiguration, and ranges at arbitrary coordinates. Native MPI calls remain outside `Spec`. |
| `Pencil`, `partition_range`, local storage | `Distribution` defines unique ownership and the public floor and column-major rules. [`ArrayOps`](PencilSpec/Spec/Array/ArrayOps.lean) maps `ValidExtra` indices bijectively to flat slots, first axis fastest. |
| `get_global`, `local_grid`, external views | `ArrayOps.PublicLocalAccess` ties lookup and grid iteration to one spatial order, independent of empty extra axes. `mutableView_readback` proves lookup sees a write to the corresponding backing slot. |
| `ManyPencilArray` | `ArrayOps.ManyStep` distinguishes valid, writing and poisoned storage. A complete overwrite can recover a poisoned buffer. Successful writes preserve the inactive tail. |
| `pointwise2`, `pointwise3`, `pointwise_many`, including views and in-place forms | `ArrayOps` specifies validation order, input indices, atomic validation failure and pure callback results. Only RHS operands may broadcast in place. |
| Local and distributed transposes, spatial remap | `Transpose`, `P2pTransposeContract`, `Protocol` and `Remap` specify value preservation, communication safety and affine indexing. `Transpose` also models transport-specific count and displacement bounds, initialized workspace lengths rather than capacity, out-of-place and in-place preflight, conditional peer-plan checks and timing-call agreement. |
| Agreement, gather and reductions | `Collectives` and `CollectiveOperationContract` cover staged preflight, asymmetric local failures, partition invariance and gather. `ArrayOps` separates the scaled MAX/SUM norm used by `l2_norm` and `norm_by` from the rank-ordered fold of mapped partials in `map_reduce*`. |

`ArrayOps` value contracts assume representable sizes and successful allocation
while `Collectives` and `ArrayOps` specify staged preflight and rank-asymmetric
local failures. Norm edge precedence stays separate from exact finite norms (NaN
beats infinite magnitude, including complex `hypot`; IEEE rounding, `f64::MAX`
square overflow, and `f32` conversion overflow yielding `+Inf` are outside the
exact model). Heap allocation counts, performance, timing magnitudes, wire magic
bytes, FFI behavior, and licensing are unspecified, whereas
`TransposeTimingContract` specifies operation-word agreement, timing presence,
preflight state preservation, and zeroed inactive transport fields.

### `pencil-io` persistence

[`IoPersistence`](PencilSpec/Spec/Io/IoPersistence.lean) specifies single
operations (assuming prior checks passed without promising later transfer or
close success):

| Public behavior | `IoPersistence` contract |
|---|---|
| Scalar codes and widths | `PublicScalarDecoder` covers dataset reads; `CatalogScalarContract` covers all 6 catalog entry points and unknown-code errors; `NamedCatalogRecordContract` requires valid framing, names, metadata, `checkedPrefixProduct`, payload length, and commit; `NamedScanContract` keeps the committed prefix readable. |
| Element counts and HDF5 axes | `ZeroFirstCheckedProductSpec` covers `format::element_count`, `ExtraShape::new`, and `region_spatial_len`; `checkedPrefixProduct` models left-to-right named/collection prefix checks (overflow before zero rejects); `hdf5_axis_reversal` proves extent+coordinate reversal preserves flat offsets. |
| Single-dataset MPI/HDF5 and named datasets | `LogicalPersistenceRoundTrip` preserves logical values across grids/decompositions with equal global and extra shapes; `serialDist` models 1 participant (not 0D MPI); `Hdf5FilterInvariance` covers accepted chunk/shuffle/deflate settings. |
| Chunked MPI and raw input | `ChunkedPersistenceContract` requires matching grid, rank map, decomposition, and permutation; `RawReadContract` uses caller offset, component decoder, and byte order (trailing data allowed, no format detection). |
| Commit, corruption, and publication | `CommitContract` separates incomplete files, malformed catalog headers, and invalid named tails; `PublicChunkedFile` separates short 96-byte prefixes from invalid files; `ReadErrorPreservesDestination` and `ExclusiveCreateContract` (no overwrite, no failed-write rollback) govern outputs. |
| Collective preflight and MPI byte cap | `DescriptorAgreement`, `FullDescriptorAgreementContract` (header, 64 MiB gather, reservation, payload), `OptionsControlAgreementContract`, `CatalogPathAgreementContract` (512-byte chunks, no total cap), `KeyAgreement`, `MixedHdf5MetadataContract` (local errors kept only on unanimous failure), and `PayloadByteLimitContract` (`2^31 - 1` bytes per local payload, combined for collections, per record for sessions; HDF5 and catalogs exempt). |

`PublicHeaderDecision` orders scalar vs commit checks after format/version
detection: MPI v1 checks the commit marker first (short fixed prefix is invalid,
incomplete marker beats later truncation), whereas chunked MPI and v4 HDF5 check
retired scalar codes first. For unknown codes in `CatalogScalarContract`, MPI v1
reports malformed type, named MPI invalid tail, parallel HDF5 collective
precondition failure, and chunked MPI invalid file. `ChunkedReadContract`
separates `InvalidFile` header reconstruction errors (bad grid or rank map) from
`CollectivePrecondition` writer-layout mismatches. Key agreement runs after
descriptor agreement for flat named MPI/HDF5 calls, before view descriptors for
MPI sessions, and between collection headers and combined descriptors for named
collections (assuming equal local member lengths, valid distributions/layouts/codecs,
and no wire-magic parsing, crash simulation, native FFI proofs, or session
handle lifetimes).

### `pencil-io` sessions, catalogs and collections

[`IoSession`](PencilSpec/Spec/Io/IoSession.lean) models MPI and HDF5 stores
with labelled operations (`Step` covers close, drop, and fail-stop cleanup;
`Protocol.System` erases labels; `aborted` is terminal; a poisoned handle
permits only close or drop; and the committed prefix survives every non-aborted
path):

| Public behavior | `IoSession` contract |
|---|---|
| MPI `read_named`, `write_named`, `flush` | `MpiSessionStep` separates retryable errors from byte-view reset failures or uncertain writes; reads publish on success; failed appends leave no change, an incomplete tail, or the new record. |
| MPI open and catalog | `scanError` caps session scans and path catalogs at 65,536 records (remaining bytes beat broken tails; single-call reads/appends are unbounded; reads accept committed prefixes, append/catalog require clean tails, and only path catalogs reject empty logs). |
| HDF5 `create_group`, `write`, `read` | `Hdf5SessionStep` requires normalized relative paths and existing parents; uncertain insertions touch only the target path and failed dataset creates may leave incomplete leaves. |
| HDF5 `catalog`, `open_append` | `InspectTree` rejects aliases/cycles, unknown objects, and incomplete leaves within 65,536 objects (root included) and 16 MiB (paths, shape words, provenance); single reads follow object identity (including aliases), and `open_read`/writes skip the recursive walk. |
| Options, identity, and collections | `MpiOptions` fixes open-time mode/hints while `Hdf5Options` allows per-call mode and empty/matching hints; `IdentityCheck` separates both ID-exhaustion errors; `CollectionCheck`/`CollectionRead`/`NamedCollection` reject empty slices, pick the first incompatible index, append count as the last extra axis, preserve destinations on error, and forbid key replacement. |

Starts after file-identity, root, and common descriptor checks assuming external
serialization and abstract payloads (tracking metadata sizes rather than native
addresses, traversal order, process crashes, native handle ownership, or
collective progress; fail-stop is terminal).

### `pencil-fft` distributed transforms

[`DistributedFft`](PencilSpec/Spec/Fft/DistributedFft.lean) specifies exact
transforms, routes and planning errors.
[`DistributedFftExecution`](PencilSpec/Spec/Fft/DistributedFftExecution.lean)
specifies the resource state of calls (standalone `irfftn` runs backward C2R in
`forward_into` and forward R2C in `inverse_into`):

| Public behavior | Spec contract |
|---|---|
| `fftn`, `rfftn`, `irfftn`, `r2rn`, `dhtn` | `ValidPlan` (positive extents, canonical input, resolved spatial axes), `ValidRequest` (real axis, C2R lengths, R2R kinds), and `ValidRoute` (local stage axes). |
| `forward_into`, `inverse_into`, engines, timing | `DistributedFftPreservesGlobal` (R2C real-first, C2R transverse-first, `scale_by_axis` logical-length factors), `EngineAgreement` (healthy engines with rank-local CPU widths, matching providers and FFTW settings, and no nested thread pools), out-of-place P2P `overlap`, and rank-local `TimingContract` on success. |
| Workspaces, carriers | `ExecutionFor` classifies same-type, R2C and C2R calls; `RunContract` and `CheckedStandaloneRun` preserve resources on preflight rejection, poison same-type carriers on mid-run failure across all ranks, and retire workspaces on overlap panic. |
| Collections | `entryError` checks header, counts, descriptor, overlap, engine compatibility, then emptiness before `FirstRejected`; `FailureAt` preserves completed prefixes and untouched suffixes, while `PreTransactionFailure` (`otherPreflight` in `Prepared` batches via `prepared_member_preflightErr`) fails uniformly across ranks before transaction entry and panics reach terminal `aborted`. |

`executionEngineError` checks each borrowed engine against the plan. The CPU
width must be positive and may differ across ranks, but native FFTW thread
counts above one require CPU width one. Standalone calls include engine errors
in the final preflight reduction after resource checks. Collections agree engine
errors before checking any member and report them at index zero, even for an
empty collection. FFT header schema 6 rejects older ranks that would skip this
agreement. The header still has five words.

Routes specify legal layouts rather than exact planner choices. Resource
checks (`RunContract`, `CheckedStandaloneRun`, `CheckedStandaloneCall`) treat
payloads as opaque values and take expected outputs as inputs, whereas
`SingleRun` and `CollectionValues` require a valid request and bind outputs to
`globalTransform` (reusing an unusable workspace after an overlap panic is
outside the caller contract). Out-of-place preflight checks owner identity,
then layouts and extra shapes, then in-place-only workspace rejection (matching
`Job.pre` and collections; infallible internal workspace/carrier buffer checks
on usable same-plan objects are omitted). Per-rank `RunContract` keeps
`descriptorReady = false`, while `CheckedStandaloneRun` and
`CheckedStandaloneCall` add multi-rank `otherPreflight` mapping, uniform
unready-descriptor rejection past the static in-place gate, and injective
header agreement (`Spec.Fft.DistributedFft.Error` documents the Rust mapping;
timing magnitudes, IEEE rounding, allocations, MPI progress, and non-returning
local in-place panics are unmodeled).

### `PencilSpec.Algorithm.*` (concrete algorithms refining `Spec`)

| Path | Covers |
|---|---|
| [`PencilSpec/Algorithm/Array/ArrayLayout.lean`](PencilSpec/Algorithm/Array/ArrayLayout.lean) | Floor-rule partitioning (`floorPartition1D`, `Balanced`, `PublicFloorRule`), column-major offsets (`PublicColMajorContract`), route conservation |
| [`PencilSpec/Algorithm/Array/ArrayOps/`](PencilSpec/Algorithm/Array/ArrayOps/) | `Pointwise`: strides and validation. `PointwiseFixed`: the two- and three-input operations with inputs of different types. `GridAndGuards`: the local grid odometer and `ManyPencilArray` write guards. `Norms`: scaled and streaming norms |
| [`PencilSpec/Algorithm/Io/IoFormat.lean`](PencilSpec/Algorithm/Io/IoFormat.lean) | Logical packing, physical decoding, MPI byte placement, `checkedPrefixProduct`, scalar classification into `CatalogScalarContract`, HDF5 metadata agreement and collection preflight |
| [`PencilSpec/Algorithm/Io/IoChunkedRaw.lean`](PencilSpec/Algorithm/Io/IoChunkedRaw.lean) | Chunked MPI (`PNCHUNK4`) header size, rank counts and offsets, the scan and read model refining `ChunkedFileContract` and `ChunkedReadContract`, and raw MPI bounds, big-endian component reversal and decoding refining `RawReadContract` |
| [`PencilSpec/Algorithm/Io/IoControls.lean`](PencilSpec/Algorithm/Io/IoControls.lean) | Serial HDF5 layout error order, HDF5 chunk/filter acceptance (`hdf5ControlsValid`) and its injective control words, HDF5 session paths on bytes refining `Hdf5TreeWalk.validPathImpl` on UTF-8, MPI-IO descriptor size mapped into `OptionsControlInput`, strictly ordered hints, named catalog lengths against `NamedScan.encodeCatalog`, and named failure status decoding with its projection to `NamedScan.ScanStatus` |
| [`PencilSpec/Algorithm/Io/Agreement.lean`](PencilSpec/Algorithm/Io/Agreement.lean), [`AgreementEntry.lean`](PencilSpec/Algorithm/Io/AgreementEntry.lean), [`AgreementWitness.lean`](PencilSpec/Algorithm/Io/AgreementWitness.lean) | `descriptor_agreement`, `agree_controls`, `agree_path`, `agree_name` and `agree_session_descriptor` with their serialized bytes, reductions and gathers; `write_mpi` and `read_mpi` up to the open; named calls that succeed or are rejected |
| [`PencilSpec/Algorithm/Io/HeaderDecisions.lean`](PencilSpec/Algorithm/Io/HeaderDecisions.lean), [`HeaderWitness.lean`](PencilSpec/Algorithm/Io/HeaderWitness.lean) | The order of the marker, type and other header checks in the MPI v1 reader and catalog, the chunked reader, and the serial and parallel HDF5 readers; named files, records and sessions that are accepted or rejected |
| [`PencilSpec/Algorithm/Io/Collections.lean`](PencilSpec/Algorithm/Io/Collections.lean), [`NamedCollections.lean`](PencilSpec/Algorithm/Io/NamedCollections.lean), [`CollectionWitness.lean`](PencilSpec/Algorithm/Io/CollectionWitness.lean) | The compatibility scan and combined shape of `prepare_metadata`, and a collection read; one-shot named collections on both backends as programs over the file, and exclusive creation; named calls that succeed or are rejected |
| [`PencilSpec/Algorithm/Io/SerialPersistence.lean`](PencilSpec/Algorithm/Io/SerialPersistence.lean) | The serial HDF5 payload as the file image of `serialDist` |
| [`PencilSpec/Algorithm/Io/IoSession/NamedScan.lean`](PencilSpec/Algorithm/Io/IoSession/NamedScan.lean) | Named MPI record acceptance, the `Decision.toCatalogScalarOutcome` projection, bounded container scan, catalog encoding and the broadcast scan trace. `inspect_refines_namedCatalogRecordContract` maps decisions after successful header, body and marker reads to `NamedCatalogRecordContract`. |
| [`PencilSpec/Algorithm/Io/IoSession/Hdf5TreeWalk.lean`](PencilSpec/Algorithm/Io/IoSession/Hdf5TreeWalk.lean) | HDF5 path checks, leaf metadata reads, and the depth-first tree walk with its identity set and limits |
| [`PencilSpec/Algorithm/Io/IoSession/Protocol.lean`](PencilSpec/Algorithm/Io/IoSession/Protocol.lean) | Session opening, entry gates, operation exits and the in-flight call machine refining `Spec.Io.IoSession` |
| [`PencilSpec/Algorithm/Io/IoSession/ScanContracts.lean`](PencilSpec/Algorithm/Io/IoSession/ScanContracts.lean) | One step of the record scan, the check before an append with its error text, and the identity and options of a session |
| [`PencilSpec/Algorithm/Io/IoSession/Mutations.lean`](PencilSpec/Algorithm/Io/IoSession/Mutations.lean) | Five session mutations and three positive witnesses |
| [`PencilSpec/Algorithm/Array/SpatialRemap/`](PencilSpec/Algorithm/Array/SpatialRemap/) | `AffineAndOwner`: affine remap (`i128` bounds, residue reduction) and binary-search ownership. `Routing`: checked peer slots and value preservation refining `Spec.Array.Remap`. `Agreement`: the plan descriptor and its raw offsets |
| [`PencilSpec/Algorithm/Array/Transpose/`](PencilSpec/Algorithm/Array/Transpose/) | `LayoutAndLocal`: local transpose value-level correctness (`LocalTransposePlan::execute_views`) refining `Spec.Array.Transpose`. `FusedPlan`: the axis-fused plan (`fuseAxes`, `fuseAxes_offsetPairs_eq`, `fuseAxes_offsetPairs_getElem`, `fuseAxes_head_dstStride_one`, `fuseAxes_exists_srcStride_one`, `fusedSrcUnitAxis_isSome`) |
| [`PencilSpec/Algorithm/Array/TransposeBuffer.lean`](PencilSpec/Algorithm/Array/TransposeBuffer.lean) | Packed peer buffer slot bijection and disjoint segments |
| [`PencilSpec/Algorithm/Array/TransposeDistributed.lean`](PencilSpec/Algorithm/Array/TransposeDistributed.lean) | Distributed transpose region agreement, `Pencil.toPencilDist`, and unique destination writers |
| [`PencilSpec/Algorithm/Array/TransposeExchange.lean`](PencilSpec/Algorithm/Array/TransposeExchange.lean) | Flat send/exchange/unpack and `skip_self` value preservation (covering both out-of-place `AllToAllvTransposePlan` with zeroed self MPI counts and `PointToPointTransposePlan`) refining `Spec.Array.Transpose` |
| [`PencilSpec/Algorithm/Array/RegionWalk/`](PencilSpec/Algorithm/Array/RegionWalk/) | `Core`: contiguous/strided loop cursor and lane-to-storage correspondence. `Oblivious`: cache-oblivious 2D divide-and-conquer (`copy_2d_oblivious_with`) recursive `List.Perm` visitation completeness (`obliviousVisit_perm`, `obliviousVisit_nodup`, `obliviousVisit_mem_iff`) and all six 3D `copy_region_between` `Strided2d` paths (`oblivious_between_3d_strided2d_offsets`). `Distributed`: send, receive and self loops, and wire-axis permutation invariance (`permuteLayout_off`, `permuteLayout_self_stride_zero`, `permuteRegion_size`, `permuted_pack_unpack_roundtrip`, `permuted_pack_unpack_exchange_loop`, `permuted_packed_self_loop`) |
| [`PencilSpec/Algorithm/Fft/Reductions/DhtViaC2c.lean`](PencilSpec/Algorithm/Fft/Reductions/DhtViaC2c.lean) | DHT via complex forward DFT + mirror extraction |
| [`PencilSpec/Algorithm/Fft/Reductions/R2rViaC2c.lean`](PencilSpec/Algorithm/Fft/Reductions/R2rViaC2c.lean) | All 8 R2R transforms via symmetric/antisymmetric embedding + complex forward DFT |
| [`PencilSpec/Algorithm/Array/Preflight.lean`](PencilSpec/Algorithm/Array/Preflight.lean) | Complemented MAX, fixed header and chunked descriptor agreement, and preflight flags refining `Spec.Array.Collectives` |
| [`PencilSpec/Algorithm/Array/LayoutPreflight.lean`](PencilSpec/Algorithm/Array/LayoutPreflight.lean), [`Reductions.lean`](PencilSpec/Algorithm/Array/Reductions.lean), [`MapReduce.lean`](PencilSpec/Algorithm/Array/MapReduce.lean) | `prepare_layout`, the norms that use it, and `map_reduce2`, `map_reduce3` and `map_reduce_many` with their preparation (including the `lengths` reservation before the descriptor-length overflow check), broadcast walk and rank-ordered fold |
| [`PencilSpec/Algorithm/Array/TransposePreflight.lean`](PencilSpec/Algorithm/Array/TransposePreflight.lean), [`TransposeExecution.lean`](PencilSpec/Algorithm/Array/TransposeExecution.lean) | The fused descriptor and failure-bit reduction of both transports, the local checks with their cached path, and a call after its preflight: state, timing, active slots and tail, the self workspace segments, and the values that an overlap callback sees |
| [`PencilSpec/Algorithm/Array/PreflightWitness.lean`](PencilSpec/Algorithm/Array/PreflightWitness.lean) | Named calls of these models that succeed or are rejected |
| [`PencilSpec/Algorithm/Array/LocalAccess.lean`](PencilSpec/Algorithm/Array/LocalAccess.lean), [`Construction.lean`](PencilSpec/Algorithm/Array/Construction.lean), [`AccessWitness.lean`](PencilSpec/Algorithm/Array/AccessWitness.lean) | The storage check and checked lookups of `view.rs`; the axis, decomposition, topology and pencil constructors with their loops and error order; named calls that succeed or are rejected |
| [`PencilSpec/Algorithm/Array/Collectives.lean`](PencilSpec/Algorithm/Array/Collectives.lean) | `gather` metadata and unpack, checked signed sums (with grouping-sensitive overflow counterexample), and ordered extrema / Boolean reductions refining `Spec.Array.Collectives` |
| [`PencilSpec/Algorithm/Array/FloatCollectives.lean`](PencilSpec/Algorithm/Array/FloatCollectives.lean) | Floating-point `sum` non-finite resolution (`sumComponentResolve` precedence, partition-invariant flags and forced `re`/`im` outcomes over `ArrayOps.reduceFlags`) and `min`/`max` empty and NaN resolution with partition-invariant exact extrema; algorithmic only, since `Spec.Array.Collectives` excludes float sums |
| [`PencilSpec/Algorithm/Fft/DistributedFftRoute/`](PencilSpec/Algorithm/Fft/DistributedFftRoute/) | `StageRoute`: route planner (`moveToFrontPerm`, `buildRouteOrdered`). `StageTransitions`: identity/local/distributed transitions. `UnifiedBuildRoute`: the R2C and C2R real-boundary split. `StageFold`: the folded local view. `RouteExecution` and `RouteRefinement`: route execution refining `Spec.Fft.DistributedFft.globalTransform`. `StorageRun` and `StorageRoute`: the same route on rank-local buffers, refining `DistributedFftPreservesGlobal` |
| [`PencilSpec/Algorithm/Fft/R2rRequest.lean`](PencilSpec/Algorithm/Fft/R2rRequest.lean) | R2R/DHT request validation, kind binding, and the `R2rStages::prepare` length loop refining `r2rErrorBounded`, including the precedence of an earlier `Fold::len` failure over a later invalid logical length |
| [`PencilSpec/Algorithm/Fft/PlanRequest.lean`](PencilSpec/Algorithm/Fft/PlanRequest.lean), [`PlanBuild.lean`](PencilSpec/Algorithm/Fft/PlanBuild.lean), [`PlanWitness.lean`](PencilSpec/Algorithm/Fft/PlanWitness.lean) | The plan constructors: `resolve_request` and the geometry checks of `build_route_ordered`; the collective `build_core` with its pre/post-validation preparation faults, `OPERATION_PREPARE` header, layout-column, transition-vector and per-gate transition agreements in order, returning the stored descriptor and provider; named calls that succeed or are rejected, including F14 preparation-fault precedence and a failure at the reverse workspace-requirements gate |
| [`PencilSpec/Algorithm/Fft/FftCollectionProtocol/`](PencilSpec/Algorithm/Fft/FftCollectionProtocol/) | `WireEntry`: header and descriptor words, chunked complemented-MAX (`Preflight.pairedChunks_eq`) and fused tail+preflight agreement (`fusedDescriptorAndPreflight_spec`, bridged directly to `Job.withEntry.invoke` via `fusedDescriptorAndPreflight_eq_withEntry_invoke`), the standalone wire-header bridge to `CheckedStandaloneCall`. `RouteWalk` and `SingleRun`: single-run transactions refining `CheckedStandaloneRun`. `Collection`, `Safety` and `Mutations`: the collection protocol, progress, nine mutations and two witnesses. `Values`: runs whose results come from `StorageRoute`, refining `SingleRun` and `CollectionValues`. `RunOptions`: engine agreement after an accepted entry, and runs with the timing of `StageOutcome` |

### Array operation refinements

`Algorithm.Array.ArrayOps` proves that stride-based broadcast indexing matches logical
column-major broadcast slots (including singleton axes; zero extra extents skip
stride construction, and zero spatial length returns after planning), and uses
`advanceOuter` with the inverse permutation to tie `local_grid` steps to the
owning pencil (including the counter-preserving final step).

`ProtocolClaims.ManyGuard` verifies constructor length and storage preservation,
guard invariants, labelled transitions, and state simulation (guard targets and
snapshots are proof ghost state, assuming target-prefix writes, in-range
commits, and promised writer values; `activateOnStageError` activates the FFT
layout without promising valid prefix data). `exactL2Norm_eq_finiteNorm` matches
`Spec.Array.ArrayOps.finiteNorm` using 1, 2, or 3 reduction-body collectives for NaN,
infinity/zero, or finite positive results (`+5` for single-view preflight, `+8`
for `zip_norm_by` totals of 9, 10, or 11; `norm_many_by`'s variable-arity
preflight is separate, and IEEE rounding or `f64::MAX` square overflow are
unmodeled). Includes 4 positive witnesses (three-cycle with duplicate
coordinates, invalid commit and recovery, mixed infinity and NaN, and infinite
`hypot` with finite components), 1 reachable tail-mutation counterexample
showing why unrestricted writes break refinement, and 1 witness separating
stage-error activation from complete overwrite. The separate Spec-only suite has
186 checks.

### I/O format refinements

`Algorithm.Io.IoFormat` assumes a fixed-width invertible scalar byte codec
(modeling IEEE bit patterns including NaN payloads rather than native float
conversions). `packView_at_logical_coord` and `decodeInto_inverts_packView`
prove byte and logical-value round trips across independent memory permutations
(with collection members in consecutive trailing-extra-axis blocks).
`mpi_write_placement` and `mpiIo_roundTrip_refines_spec` prove cross-distribution
logical value preservation assuming faithful transfer, while
`mpiLayout_validated` checks execution integer bounds from the `localElements`
argument (including empty ranks), `canonicalDimsWith` rejects rank 0 and rank
above 1024, and `firstBad` uses the `u64::MAX` incompatibility sentinel.
The collection model computes the first incompatible rank index and combined MPI
byte limit before staging, separates named from anonymous control checks, uses
`agree_prepared` on the MPI preflight path and `agree_local` on the HDF5 path,
publishes reads only after validation and cleanup, and models HDF5 metadata
agreement via MIN/MAX of rank success flags. Includes 13 concrete checks (64-bit
prefix overflow, permutation round-trip, empty-rank bounds, permutation limits,
scalar lookups, v4 retirement, named retired widths, collection ordering, limit
scope, below-limit acceptance, the local-element byte bound, canonical rank
rejection, and the u64 incompatibility sentinel), an empty-before-key rejection
theorem, and 0 Spec-only checks.

`Algorithm.Io.IoChunkedRaw` models `chunked.rs` and `raw.rs`:
`chunked_offsets_disjoint_and_cover` proves rank intervals over a bijective
Cartesian rank map start after the header, stay pairwise disjoint, hold
`global.prod * extra.prod` elements, and end at payload end;
`chunkedLayoutWords_inj` and `chunked_scan_and_read_refines_spec` derive
`ChunkedFileContract` and `ChunkedReadContract` from `scan`/`read_inner` byte
equality (taking framing/geometry/partition/rank-step/end checks and stored
layout as inputs for a matching supported scalar); and `rawRead_refines_spec`
proves whole-payload logical decoding and big-endian component reversal under
faithful MPI subarray transfer.

### I/O session refinements

- `Algorithm.Io.IoSession.NamedScan` separates native read failures from malformed
  metadata, checks the 65,536-record bound before the tail and the commit marker
  before scalar support (treating uncommitted retired records as tail bytes),
  inverts `encodeCatalog` via `decodeCatalog`, and proves `7 + 2 * chunks`
  collectives on every rank in `scanFileBounded_collective_count`.
- `Algorithm.Io.IoSession.Hdf5TreeWalk` runs depth-first over rank-local object
  identities, returning ok, an ordinary error, or fail-stop (failed ancestor or
  leaf close is fail-stop). `inspectTree_refines_spec` projects valid walks to
  `Spec.Io.IoSession`, rejecting aliases while `Directory` assumes unique paths
  separately and native enumeration lists each child after its parent group.
- `Algorithm.Io.IoSession.Protocol` takes per-call native faults as inputs, fixes
  fail-stop vs unanimous-open error rules, feeds UTF-8-checked `Index` scan
  results into the MPI store, and simulates `mpiSystem` and `hdf5System` with
  primary-before-cleanup error priority, lock-step rank phases (only native
  error codes vary by rank), and termination under weak fairness of the active
  call. MPI sessions fix the abstract store at open and take `Catalog`,
  `CanAppend`, and `Readable` as preconditions (assuming runtime file rescans
  for catalog, duplicate-write, and read lookup match that store), whereas HDF5
  catalogs derive from `inspectTree`.
- `ProtocolClaims.IoSession` restates opening, fail-stop, error-priority,
  simulation, labelled-step, entry-gate, poison, monotonicity, and progress
  theorems, plus 5 mutations (4 single-line model edits from reachable states:
  read exit skipping reset-failure poison, HDF5 group exit clearing failed-flush
  poison, tree walk omitting the identity set, and scan accepting a tail past
  the record limit; 5th treating drop as close at the Spec level) and 3 positive
  witnesses (retryable scan reset, poisoning `finish_operation` reset failure,
  and retryable `NotFound` read).

### Distributed FFT refinements

`Algorithm.Fft.DistributedFftRoute` models `build_route_ordered`: each stage
swaps its axis's decomposition slot with the previous axis and optionally moves
it to memory slot 0, using identity, local-box, or single-slot `DecompChange`
transitions. `planRoute_exact`, `stageFold_line_exact`, and
`executeRoute_refines_distributedFft` fix axis orders (ascending same-type,
real-first then ascending R2C with real redistribution only at transition 0,
descending transverse then real-last C2R copying the final complex layout) and
prove 1D-per-axis route execution equals `globalTransform`, so the two API
directions of a planned route invert each other (`executeRoute_round_trip`).

`StorageRoute` runs the route on flat rank-local buffers. A stage reads and
writes slots of the `[leading, line, trailing]` fold, and a transition keeps
the buffers, reorders one rank's box, or packs, exchanges and unpacks.
`forwardInto` and `inverseInto` list these steps as `run_forward_tail`,
`run_reverse_out_of_place`, `run_r2c` and `run_c2r` run them.
`storageRoute_represents` proves for every valid request that `build_route`
succeeds with a `ValidRoute` and that both directions take buffers that
represent `x` to buffers that represent `globalTransform` of `x`.
`storageRoute_refines_distributedFft` restates this as
`DistributedFftPreservesGlobal`, and `storageRoute_witness` runs a real plan on
two ranks through two redistributions per direction and restores its input.
`ProtocolClaims.FftStorage` restates the first two.

Limits: buffers hold exact complex values, so real arrays are complex buffers
and rounding is not covered. The staging copies, the choice of writing the last
step directly into `dst`, `skip_self` and overlap do not change values and are
not separate steps. The theorems assume what Rust checks before a run: a valid
request, positive extents, `0 < M < N`, and a canonical input pencil
(`build_route_ordered`) with the forward shape of the plan. Rejected requests
are not modelled here, per-stage scaling follows the `stage_options`
specification rather than `tenferro` source, and free-axis selection is pinned
only by a concrete witness.

`Algorithm.Fft.FftCollectionProtocol` links the 5-word header to
`Preflight.agreeHeader_complement_iff`, bridges `RankCall.standaloneHeader`,
chunked descriptors, and `fusedDescriptorAndPreflight` over `RankCall.desc.words`
to `(Job.withEntry j calls).invoke` (`fusedDescriptorAndPreflight_eq_withEntry_invoke`)
and `CheckedStandaloneCall` (`standaloneEntryAt_fixes_run` and
`invoke_withEntry_checkedStandaloneCall` under single-call well-formedness,
`u64` length bounds, allowed structural inputs, and usable workspaces), and
proves `RunContract` per rank (stage errors still commit stage layouts, stage
faults never succeed, deferred local errors are reported before the C2R
boundary writes `dst`, agreed transition errors beat deferred stage errors,
in-flight carriers stay hidden until single final publication, and
`collectionSystem` completes or aborts under weak fairness with exact per-rank
error labels).

Protocol model limits:
- Lock-step collectives with pre-fixed call faults prove model non-blocking, not
  MPI delivery.
- Routes model a committing stage, transition/stage pairs, C2R check, and final
  write (folding staged R2C `copy_into`/second commit and post-check C2R real
  tails; layouts are gate indices). For same-type/R2C runs with
  `transitions > 0`, route-level `Job.directFinal` selects `Gate.transition true`
  (`run_transition_into` for any non-overlapped-P2P final transition or non-`Identity`
  `initial_transition.backward`), which sets `dst` written on success even after
  earlier deferred stage errors (`directFinalTransition_writes_dst_after_stage_fault`)
  while pre-write transition failures preserve `a.written`
  (`directFinalTransition_failure_preserves_written`; mid-transfer partial
  writes are unmodeled); C2R transitions before `Gate.check` use
  `Gate.transition false` so a deferred stage error is reported before `dst` is
  written.
- Failed descriptor agreement (`Job.descriptorAgreed = false`) precedes local
  preflight checks as in `begin_run` (#371), bridging word-list `DescriptorAgrees`
  to 64-word `agree_words` chunks (`descriptorAgrees_iff_pairedChunks`) and
  stack-allocated zero-heap `agree_execution_descriptor_ref` /
  `agree_execution_descriptor_and_preflight` (`fusedDescriptorAndPreflight_spec`,
  making `PreparationFailed` allocation errors unreachable at execution and
  proving collection inner `begin_run` infallibility via `executing_descriptorAgreed`
  and `executing_invoke_not_rejected`); C2R agrees the run at `Gate.check`
  before writing `dst`.
- Per-rank `RunContract` keeps its `descriptorReady = false` over-approximation,
  while `CheckedStandaloneRun` and `CheckedStandaloneCall` pin multi-rank local
  vs `otherPreflight` errors and injective `u64`-bounded single-call headers
  (static in-place type gates still win; `Job.invoke` assumes rank agreement,
  and `Job.withEntry` proves rank-wise agreement only when
  `standaloneEntryAt calls = none`).
- Out-of-place non-overlapped local panics, poisoned in-place workspace reuse
  (caller obligation `Obliged`), timing reports, and post-`abort(86)` peer
  behavior are unmodeled.

`ProtocolClaims.Fft` restates word, single-run, ordering, collection-refinement,
safety/progress, and rejection theorems (`invoke_descriptor_mismatch`,
`invoke_descriptor_mismatch_contract`, `invoke_agreed_rejection`,
`executing_invoke_not_rejected`), 9 reachable rejected mutations (pre-preflight
execution, skipped inner agreement in single/collection runs, unagreed member
callback, post-panic recovery, wrong descriptor-mismatch variant, early carrier
commit, unusable workspace reuse, failure mutating later members, and
`m_fused_without_descriptor_check`), and 2 witnesses
(`w_collection_member_descriptor_infallible` and
`w_standalone_descriptor_preempts_resource`).

### Contracts proved for algorithm models

A contract in `Spec` is only a definition until a theorem concludes it for a model of the Rust
control flow. These theorems do, and `ProtocolClaims` restates them:

| Contract | Theorem |
|---|---|
| `DistributedFftPreservesGlobal` | `StorageRoute.storageRoute_refines_distributedFft` |
| `Represents`, `ValidRoute` | `StorageRoute.storageRoute_represents` |
| `ExecutionFor` | `Values.kind_executionFor` |
| `SingleRun` | `Values.invoke_singleRun`, `Values.invoke_unwound_singleRun`, `Values.member_singleRun` |
| `CollectionValues` | `Values.collection_values` |
| `OwnershipContract` | part of `SingleRun` |
| `ValidPlan`, `ValidTransform`, `ValidRequest`, `Canonical` | `PlanBuild.buildCore_valid`; the converse is `PlanBuild.buildCore_succeeds` |
| `RfftnRequestValid`, `IrfftnRequestValid` | the R2C and C2R cases of `ValidRequest` |
| `inputError` | `PlanRequest.geometryError_eq_inputError`, `PlanBuild.buildCore_input_error` |
| `c2rShapeError` | `PlanRequest.resolveRequest_c2rShapeError` |
| `EngineAgreement` | `RunOptions.entryAt_engineAgreement` |
| `OverlapContract` | `RankCall.validateErr_overlapContract` |
| `TimingContract` | `RunOptions.timedInvoke_timingContract` |
| `CollectivePreflightContract` | `LayoutPreflight.prepareLayout_contract` |
| `AsymmetricNormContract`, `AsymmetricCollectiveResult` | `Reductions.norm_contract` |
| `NormContract`, `CollectiveResult` | `Reductions.norm_contract_uniform`; all ranks leave `prepare_layout` alike (`prepareLayout_same`) |
| `AsymmetricMapReduceContract` | `MapReduce.mapReduce_contract` with `prepareFixed_sound` or `prepareMany_sound` |
| `MapReduceContract` | `MapReduce.mapReduce_contract_uniform`, when all ranks leave the preparation alike |
| `AllToAllvExecutionPreflightContract` | `TransposePreflight.allToAllPreflight_contract` |
| `PointToPointExecutionPreflightContract`, `p2pStage4Result`, `p2pExecutionPreflightResult` | `TransposePreflight.pointToPointPreflight_contract`, `pointToPointPreflight_result` |
| `p2pOutcomeToError` | `TransposePreflight.pointToPointPreflight_failure` |
| `workspaceRequirementsSpec`, `workspaceRequirementsStep`, `WorkspaceSufficient` | `TransposePreflight.requirements_eq_spec`, `prepareCommon_eq_spec` |
| `transposeViewsLocalPreflight`, `transposeInPlaceLocalPreflight` | `TransposePreflight.prepareViews_eq_spec`, `prepareInPlace_eq_spec` |
| `PreflightPreservesStateOnError` | `TransposeExecution.Setting.run_preserves_on_error` |
| `TransposeTimingContract`, `TransposeTimingObs.validForMode` | `TransposeExecution.observe_timingContract` |
| `InPlaceSuccessPreservesTail` | `TransposeExecution.Setting.run_values` |
| `PreCallbackValueBoundary` | `TransposeExecution.callback_boundary` |
| `RawOffsetAgreement` | `SpatialRemap.Agreement.agreePlan_offsets` |
| `PublicLocalAccess`, `StorageFactorization`, `LocalLookupContract`, `extraColMajor`, `Point` | `LocalAccess.view_publicLocalAccess` |
| `ExternalViewLenContract` | `LocalAccess.fromSlice_contract` |
| `MutableViewWrite` | `LocalAccess.view_write` |
| `PointwiseContract` for `.two` | `PointwiseFixed.pointwise2_contract`, `pointwise2_inPlace_contract` |
| `PointwiseContract` for `.three` | `PointwiseFixed.pointwise3_contract`, `pointwise3_inPlace_contract` |
| `validateSpatialAxis`, `validateDecomposition` | `Construction.spatialAxisNew_eq`, `decompositionNew_eq` |
| `inversePosition`, `permute`, `unpermute` | `Construction.logicalToMemory_eq`, `LocalAccess.memoryOrder_eq`, `Construction.unpermute_eq` |
| `completeProcessGrid` | `Construction.completeProcessGrid_eq` |
| `topologyNewOutcome`, `TopologyNewError.toPublic` | `Construction.topologyNew_eq` |
| `rankAtOutcome` | `Construction.rankAt_eq` |
| `pencilRangesAtOutcome` | `Construction.rangesAt_eq` |
| `pencilNewPermutedOutcome`, `validatePencilNew` | `Construction.pencilNew_eq` |
| `pencilNewOutcome`, `pencilReconfiguredOutcome` | `Construction.pencilNew_eq_new` |
| `pencilNewDefaultOutcome`, `defaultDecomposition` | `Construction.pencilNewDefault_eq` |
| `FullDescriptorAgreementContract`, `fullDescriptorGate`, `Access.boundary` | `Agreement.descriptorAgreement_contract`; when it succeeds: `AgreementEntry.descriptorAgreement_ok` |
| `DescriptorAgreement`, `Gate.toPreAgreement` | `AgreementEntry.descriptorAgreement_prepared` |
| `OptionsControlAgreementContract`, `optionsControlGate` | `Agreement.agreeControls_contract`, `Controls.hintsOk_iff`; when it succeeds: `AgreementEntry.agreeControls_ok` |
| `ChunkedByteAgreement` | `Agreement.agreeBytes_eq` |
| `CatalogPathAgreementContract`, `catalogPathGate`, `CatalogPathInput.valid`, `catalogPathValues` | `Agreement.agreePath_contract` |
| `KeyAgreement` | `Agreement.agreeName_contract`, `agreeSessionKey_contract` |
| `CollectionCheck`, `Compatible` | `Collections.prepare_collectionCheck` |
| `CollectionRead` | `Collections.readCollection_contract`; the published values: `readCollection_values` |
| `NamedCollection` | `NamedCollections.mpiWrite_contract`, `mpiRead_contract`, `hdf5Write_contract`, `hdf5Read_contract` |
| `ExclusiveCreateContract` | `NamedCollections.exclusiveCreate_contract` |
| `NamedScanContract` | `ScanContracts.scanStep_contract`, with `scanLoop_eq_scan` |
| `PublicScalarDecoder`, `ScalarDecoderContract` | `ScanContracts.scanStep_contract` for named records; part of `PublicHeaderDecision` for the other formats |
| `PublicHeaderDecision` | `HeaderDecisions.V1File.read_headerDecision`, `ChunkedHeader.read_headerDecision`, `Attributes.readSerial_headerDecision`, `Attributes.readParallel_headerDecision`, `ScanContracts.scanStep_headerDecision` |
| `CommitContract` | `HeaderDecisions.V1File.commitContract`, `Attributes.read_commitContract`, `ScanContracts.append_commitContract` |
| `MpiFileContract`, `FileDefect` | `HeaderDecisions.V1File.read_fileContract` |
| `IdentityCheck` | `ScanContracts.open_identityCheck` |
| `MpiOptions` | `ScanContracts.mpiSession_options` |
| `ScanError.sizeLimitTag` | `ScanContracts.checkAppendTarget_reported` |
| `serialDist` | `SerialPersistence.serial_write_roundTrip`, `serial_read_roundTrip` |

In `Values`, the execution class and the expected slices are computed by the storage run on the
members' own inputs, not given as arguments. A call that finishes, fails after its preflight or
panics is a `SingleRun` on logical fields that its buffers store. `collection_values` covers a
collection in which every member succeeded; the other members keep the collection contract of
`Safety`. Preflight rejections of a run stay with `CheckedStandaloneCall`, because `SingleRun` fixes the
serial CPU engine: `singleRun_false_on_engine_rejection` shows that it is false when an engine is
rejected as `.unsupported`.

`PlanBuild.buildCore` is `build_core` on all ranks. It succeeds on one rank exactly when the
headers and descriptors agree, every rank's own steps succeed and every active transition
gate is fault-free (`buildCore_ok_iff`); the result carries the request, route, descriptor and
provider the build stores. For each step that can fail, a theorem states what every rank
reports, assuming only that the steps before it in program order passed: a transition error is
stated at the first failing active gate (`Before`, `GateClear`), so later or inactive gates may
carry faults. The `OPERATION_PREPARE` header differs from the first header only in its operation
word, so within one API call it cannot fail after `HeaderAgrees` and has no error theorem of its
own. The model takes these as inputs: whether a rank can build its descriptor; a route
fault; one pre-validation fault for `prepare_stages`, `Fold::new` (whose overflow reports
`.invalidAxes`) and `real::prepare_boundary` and one post-validation warm-up fault around
`r2rPrepareValidate`; layout-column and transition-vector faults; and one fault per transition
gate (`TransitionGate`: none for an identity transition, one for local, and four for distributed:
forward and backward plan and workspace requirements). The `OPERATION_PREPARE` header and every
agreement of the FFT wrapper (`build_core`, `build_transitions`) are separate events in program
order. A distributed plan gate takes the result of the collective `TransposePlanCore::new`
(`crates/pencil-array/src/transpose.rs`), not of a rank-local plan build; the header, descriptor
and preflight agreements inside that constructor are not modeled here. The error of such a step,
and of a failed engine setup, is arbitrary. An FFT provider that the build cannot identify is not modeled,
because `Provider` has only the CPU and FFTW. The descriptor carries the set of transformed axes,
so ranks that list the same axes in different orders agree. `RunOptions.timedInvoke` adds the clock reads of
`StageOutcome` to `Job.invoke`: the reply does not depend on them, and only the total time is
reported because clock values are free.

`TransposeExecution.Setting.run` is a transpose call as a program over the state of a rank: source,
storage, active layout, send and receive buffer, and the key that the plan caches. The headers agree
first. The local preflight then reads this state and may change the key, the ranks agree, and only
after that the program packs, exchanges, unpacks and commits. The peer table comes from the two
pencils, the coordinates of the rank and the coordinate that `rank_to_coordinates_into` returns for
each sub-communicator rank (`planPeers_wellFormed`, under `RankIsCoord`). `observe` reads the result, the
data and the clocks of that program, and which ranks passed their own checks.

`AgreementEntry.entry` is `write_mpi_inner` or `read_mpi_inner` as a program over the state of the
file and the caller's array: the descriptor, the local preparation, the options, the decomposition,
`MPI_Info`, packing or staging, and then `later`, which is arbitrary. A call that an agreement
rejects returns its error with the state unchanged (`entry_run`, `entry_rejected`), and if one rank
passes the agreements, all ranks do (`gates_uniform`). The operation word tells calls with options from calls
without, so all ranks run the same agreements. The other entry points use the same agreements in
other orders, which are not modeled.

The I/O models take these as inputs: whether the path can be read as bytes, whether the options
descriptor and each gather buffer can be allocated, the MPI limits on hints, and the outcome of the
local preparation, of `MPI_Info` creation and of packing or staging. The payload and its length are
computed from the arguments. `agreeName_contract` assumes valid names, because `KeyAgreement` has no
case for an invalid one, and at most 65536 ranks, because a larger communicator can exceed the
64 MiB limit first. `agreeSessionKey_contract` assumes at most 64 KiB per descriptor. Hints and
names are UTF-8 strings in Rust and bytes here.

A reader in `HeaderDecisions` takes the words of a file as they are stored. These results are inputs:
whether the magic is right; for MPI v1 whether the reserved word is zero; for the chunked format
whether the length and rank words are valid and whether the other bytes equal the table that the
reader rebuilds; and for HDF5 whether the shape attributes can be read, with the right type and
lengths, and pass `metadata_acceptance`. The parallel HDF5 reader has already agreed the attributes, so they are equal
on all ranks. The arrays of a stored MPI v1 file have the lengths that its rank words state;
`V1File` does not enforce this, so the theorems also cover files that cannot exist. The decision
theorems are for a file that is right except for its marker and type, because the specification fixes
no other order. For the MPI v1 catalog, `V1File.catalog` models the public `CatalogError` outcomes
over the domain where native reads and allocations succeed: the conversions of the file size and of
the declared header length to `usize` (`usizeMax`, 32- or 64-bit), and `Malformed`
reasons `size`, `header`, `header bounds`, `type`, `tail`, `grid`, `shape` and
`shape/grid/permutation`, plus `UnsupportedScalar` with the original code, in Rust order. Native
read failures and heap-allocation failures are separate pending domain rows. `Impl` proves that the
extracted kernels compute the marker (`commit_state_refines_commitState`) and the MPI v1 prefix checks
(`v1_kernels_refine_v1File`).

`prepare_collectionCheck` covers the first incompatible index (a `usize` count below `2^64`), the
empty collection, and the combined shape. The combined shape is the same on all ranks only because
the descriptor agreement compares it, so an error of that agreement is not a result of
`CollectionCheck`. The five header words, with the operation and the member count, already agree, as
in the specification; a mismatch there is not modeled. Every descriptor word is a `u64`.

A named collection is a program over the file: its committed records, and for MPI whether bytes
follow them. The five-word header agreement comes first (a mismatch is `collectiveDescriptorMismatch`),
then a zero member count is `Empty`, then `checkName`; the prepared steps between the name and the
open, whether the native open works, the transfer with what a failed one leaves behind, and the
cleanup are inputs. `nativeOpen` states what is assumed
about `MPI_File_open` and `H5Fcreate`: with the exclusive flag, an existing file is refused and not
changed. An HDF5 append opens the file twice, and one input decides both opens. In an HDF5 read,
the model reports a mismatch of the scalar attributes (version, ranks, type and width) after the
marker, and Rust before it. Both compare the shapes after the marker, and a successful read passes all
of these checks. The flags of a creating open are copied from `ffi.rs` and `serial_hdf5.rs`
(`mpiFlags`, `hdf5CreateFlags`). `hdf5Write_contract` assumes that every link is the hexadecimal
form of its name, which every write keeps.

`mpiSession_options` models the methods of `MpiFileSession` as calls that assign no option field.

The array models take these as inputs: whether an allocation succeeds and with which error,
whether MPI finds the communicators of several inputs congruent, the clocks, and the numbers that
stand for the layouts compared by `same_layout`. The remaining hypotheses are these:

- Every descriptor word fits in a `u64`. Remap offsets are `i128` values.
- `norm_contract`: the shards partition the global array, and flags and magnitudes of a scalar are
  consistent (`NormScalar.Valid`). Values are exact, not rounded.
- `mapReduce_contract`: `append_le_bits` is injective and has one width per type, which is why
  agreed descriptors give one neutral value. All ranks pass the same `map` and `reduce`.
- `norm_contract_uniform`: a permutation has one entry per spatial axis.
- `prepareCommon_eq_spec`: the plan is a constructed one (`WellFormedPlanPeers`), and a cached key
  was stored by a call that passed; every call keeps this (`cached_ok`). A cached call allocates
  nothing. Two checks are not modeled: the products of `prepare_in_place` for the two storage
  lengths, and the position of the rank itself among the peers. The peer table of `Setting` marks
  every region as in bounds, because each is an intersection with the local box.
- `agreePlan_offsets`: signs are `i8` values. An overflow of the descriptor length is not modeled.
- `planPeers_wellFormed`, `common_wellFormed`, `callback_boundary`: a rank of a 1-D
  sub-communicator is its one coordinate (`RankIsCoord`), and `callback_boundary` also needs the
  embedding of that sub-communicator into the Cartesian communicator (`embeds`). MPI guarantees
  both (MPI 4.1 §9.2, §9.5.7).
- `callback_boundary`: a completed receive has delivered its segment. MPI guarantees this.
- `fromSlice_contract`, `view_publicLocalAccess`, `view_write`: a slice has at most `usize::MAX`
  elements.
- `checkedProduct_eq`, `gridError_eq`, `topologyNew_eq`, `pencilNew_eq`, `pencilNew_eq_new`, `pencilNewDefault_eq`:
  `usize::MAX` is positive.
- The pointwise contracts exclude allocation failures and callback panics, as the specification does.
  They hold for every spatial offset that maps owned points below the local length.
- `topologyNew_eq` ends before `MPI_Cart_create`. That call, the coordinates of a rank and the map
  from coordinates to a rank are native. `auto` and `from_cartesian` are not modeled.

### Transform laws

`Spec.Fft.TransformLaws` proves laws of `globalTransform p d` for a
`ValidTransform` plan, one batch at a time. `L` is the product of `Plan.factor`
over the transformed axes and `s` is `Plan.scale d`. `ProtocolClaims.FftLaws`
restates each theorem:

| Law | Statement | Theorems |
|---|---|---|
| Linearity | Real scalars for every transform; complex scalars only for C2C, R2R and DHT | `globalTransform_linear`, `globalTransform_linear_complex` |
| Round trip | The opposite call returns the input times 1 for C2C, R2C and C2R, and times `L` (`R2rNorm.none`) or `1/L` (`.inverse`) for R2R and DHT | `globalTransform_round_trip`, `recoverable_globalTransform`, `executeRoute_round_trip` |
| Locality | Only values in the stored box matter | `globalTransform_congr`, `recoverable_congr`, `circConv_congr` |
| Parseval | Output energy is `s^2 * L` times input energy, with weight 2 on interior half-spectrum bins and 1/2 on the R2R endpoint terms that FFTW does not double | `c2c_parseval`, `dht_parseval`, `r2r_parseval`, `r2c_parseval`, `c2r_parseval` |
| Convolution | For C2C and real input, `s` times the transform of a circular convolution is the product of the transforms, and the opposite call on that product returns `s` times the convolution | `c2c_convolution`, `r2c_convolution`, `c2c_convolution_by_spectrum`, `r2c_convolution_by_spectrum` |

The round trip, R2C/C2R Parseval and R2C convolution assume `Recoverable`: real
input for a real-to-half call, and a real DC plane (and Nyquist plane for even
length) after the transverse inverse for a half-to-real call. A C2R call accepts
other spectra but discards those imaginary parts, so it cannot be inverted
(`round_trip_needs_recoverable`). Every output is `Recoverable` for the opposite
call. The laws use exact reals. They do not cover rounding, convolution for DHT
and R2R, or the dual law for half-to-real calls.

### Protocol proofs

[`Spec/Protocol.lean`](PencilSpec/Spec/Protocol.lean) proves termination
under weak fairness with finite delays, and the
[P2P](PencilSpec/Spec/Array/P2pTransposeContract.lean) and
[collective](PencilSpec/Spec/Array/CollectiveOperationContract.lean) safety
contracts stay scheduler-, peer-order-, and wire-agnostic.
[`Algorithm/Array/P2pOverlap/`](PencilSpec/Algorithm/Array/P2pOverlap/) covers arbitrary
positive rank counts and directed peer graphs (receive/send order, callbacks,
standard-mode send completion, and final status reduction assuming terminating
callbacks and faithful transport). The agreements run on the Cartesian
communicator and the posts on each rank's 1-D sub-communicator (`Fibres`).
Safety holds for every buffering predicate `sendReady`, progress under
rendezvous, and an eager completion never leaves a state without a move that
rendezvous allows (`eager_progress`).
[`Impl/Array/Transpose/P2pOverlapProtocol.lean`](PencilSpec/Impl/Array/Transpose/P2pOverlapProtocol.lean)
relates the Rust request lists and FIFO drains to this machine. A descriptor mismatch
rejects before the machine starts. The callback status proof separates the outcome chosen
by the protocol from the exit of the Rust API. Dropping an unused callback capture or a
discarded local error can unwind after the last collective returns on that rank.
[`Algorithm/Array/CollectiveProtocol/`](PencilSpec/Algorithm/Array/CollectiveProtocol/)
models blocking collectives as joint actions across nonempty finite rank sets
(`preflight.rs` header/chunks, `spatial_remap.rs` request/reply counts, and
`collectives.rs` seed, rank-ordered gather blocks, integer-sum retry, and integer,
float and complex sums with the integer failure-path `MAX`, over the actual
descriptor word counts, chunk size and scalar path, assuming faithful synchronous
transfer and rank-local gather block counts (carried by `Inputs.counts`, defaulting
to the nonempty rank weights) while omitting independent arrival times, sum values,
the norm path's reductions, and MPI FFI extraction; `Observation.snapshot` at
`.summed` reports `ok` by construction, whereas terminal post-gather integer
overflow belongs to the separate checked-result model
(`Collectives.Reduction.{rankResult, twoStage}`); progress covers follow-up calls
after mixed header rejections).
[`ProtocolClaims.lean`](PencilSpec/Algorithm/ProtocolClaims.lean) verifies
theorem statements independently and retains 6 execution witnesses and 11
contract-breaking traces across both families (Lean does not search finite
graphs automatically like TLC; see the
[migration record](https://github.com/tensor4all/pencil-rs/blob/c63c5ac7eb864625d3f65a15e16e75f5bf0b1308/docs/worklogs/protocol-migration.md)
for the 8 compared finite graphs).

### `PencilSpec.Impl.*` (Aeneas-extracted Rust kernels and refinement proofs)

Every extracted `*Kernel.lean` module has zero custom axioms and a `.sha256`
manifest checked by `aeneas_kernels.py check`. Its refinement modules share
[`RefinementCommon.lean`](PencilSpec/Impl/RefinementCommon.lean) and, for I/O,
[`IoCommon.lean`](PencilSpec/Impl/Io/IoCommon.lean). They prove 32- and 64-bit
`usize` panic/overflow freedom,
exact `Ok`/`Err` and slice post-states, and refinement into `Algorithm/` and `Spec/`:

| Extracted kernel & manifest | Rust source | Refinement module & scope |
|---|---|---|
| [`ScalarKernel.lean`](PencilSpec/Impl/ScalarKernel.lean) ([`.sha256`](PencilSpec/Impl/ScalarKernel.sha256)) | [`scalar_kernel.rs`](../crates/pencil-array/src/scalar_kernel.rs) | [`ScalarKernelRefinement.lean`](PencilSpec/Impl/Array/ScalarKernelRefinement.lean): `partition_range_bounds`, `rem_euclid_pos`, `affine_coordinate_axis`, `partition_owner` -> `Algorithm.Array.ArrayLayout`, `Algorithm.Array.SpatialRemap`, `Spec.Array.Distribution`, `Spec.Array.Remap`; [`CheckedSumRefinement.lean`](PencilSpec/Impl/Array/CheckedSumRefinement.lean): `checked_add_*`, `checked_sum_*` -> `Algorithm.Array.Collectives.Reduction`; [`SpatialRemap/AffineCoordinate.lean`](PencilSpec/Impl/Array/SpatialRemap/AffineCoordinate.lean): `affine_coordinate` -> `affineCoordEquiv`; [`Construction/Ranges.lean`](PencilSpec/Impl/Array/Construction/Ranges.lean): `local_ranges` -> `Construction.rangesFor` and the box `TransposeDistributed.Pencil.box`, `default_axes`; [`Construction/PencilNew.lean`](PencilSpec/Impl/Array/Construction/PencilNew.lean): the constructors with the kernels they call -> `Construction.{spatialAxisNew, decompositionNew, rankAt, rangesAt, pencilNew, pencilNewDefault}`, `Pencil.box`, and the `control_error` transcription (`controlError`, `glue:error-mapping`) |
| [`PreflightKernel.lean`](PencilSpec/Impl/PreflightKernel.lean) ([`.sha256`](PencilSpec/Impl/PreflightKernel.sha256)) | [`preflight_kernel.rs`](../crates/pencil-array/src/preflight_kernel.rs) | [`PreflightKernelRefinement.lean`](PencilSpec/Impl/Array/PreflightKernelRefinement.lean): `expand_for_max`, `split_min_max`, `agree_header` path -> `Algorithm.Array.Preflight`, `Spec.Array.Collectives.CollectiveAgree`; [`ExecutionPreflightRefinement.lean`](PencilSpec/Impl/Array/ExecutionPreflightRefinement.lean): `preflight_outcome` -> `Algorithm.Array.TransposePreflight` (`allToAllPreflight`, `pointToPointPreflight`; header result first, descriptor and bit buffers only after the headers agree), `agreePreflightAndReservation_spec` (support for `Algorithm.Array.Preflight.p2pFlagPassOutcome`); [`Layout/Descriptor.lean`](PencilSpec/Impl/Array/Layout/Descriptor.lean): `word_halves`, `fill_layout_descriptor`, `layout_descriptor_len`, `descriptor_header`, `descriptor_ready`, `global_count` -> `Algorithm.Array.LayoutPreflight` (`halves`, `descriptorReady`, `Call.{words, payload, expected, header, count}`), and with `descriptor_total` -> `Algorithm.Array.MapReduce` (`Rank.{words, expected}`, `manyLocal` with `manyLocal_stages`); [`HeaderGateRefinement.lean`](PencilSpec/Impl/Array/HeaderGateRefinement.lean): `gate_word`, `gate_outcome` and the header kernels composed with the MPI reduction under `Algorithm.MpiSemantics` -> `Preflight.{headerAgrees, collectiveValid, agreePreflight}`, `LayoutPreflight.{headersEqual, agree}` (with the `agree_preflight` match, `error-mapping`); [`CollectiveProtocol/Lockstep.lean`](PencilSpec/Impl/Array/CollectiveProtocol/Lockstep.lean): the global trace of the agreement phase (rank steps and MPI events) simulates `CollectiveProtocol.Model.protocol` and, on a fair Rust trace, reaches `afterChecks`; the header and the gates are faithful steps; [`SpatialRemapProtocolRefinement.lean`](PencilSpec/Impl/Array/SpatialRemapProtocolRefinement.lean): `word_chunk_count`, `word_chunk_bounds`, `words_equal` composed under `Algorithm.MpiSemantics` -> `Preflight.agreeWords` (`foldChunkEqual`), `SpatialRemap.Agreement.agreePlan`, `CollectiveProtocol.Plan.{chunked, descriptor}`, and a stateful phase-indexed `protoSystem` (received `MIN`/`MAX` chunk folding, local ZST exit, same-API header rejection, separate native collective ops, and `apply_views` `.packing` -> `.applied` transitions) -> `CollectiveProtocol.Model.{protocol, afterChecks, successors}` |
| [`ScalarCodeKernel.lean`](PencilSpec/Impl/ScalarCodeKernel.lean) ([`.sha256`](PencilSpec/Impl/ScalarCodeKernel.sha256)), [`FormatKernel.lean`](PencilSpec/Impl/FormatKernel.lean) ([`.sha256`](PencilSpec/Impl/FormatKernel.sha256)), [`IndexDecodeKernel.lean`](PencilSpec/Impl/IndexDecodeKernel.lean) ([`.sha256`](PencilSpec/Impl/IndexDecodeKernel.sha256)) | [`scalar_code_kernel.rs`](../crates/pencil-io/src/scalar_code_kernel.rs), [`format_kernel.rs`](../crates/pencil-io/src/format_kernel.rs), [`index_decode_kernel.rs`](../crates/pencil-io/src/index_decode_kernel.rs) | [`FormatKernelRefinement.lean`](PencilSpec/Impl/Io/FormatKernelRefinement.lean): `scalar_width`, `element_count`, `element_count_u64_two`, `valid_shape`, `is_permutation`, `retired_scalar_width`, `set_indices_column_major` -> `Algorithm.Io.IoFormat`, `Algorithm.Array.ArrayLayout`, `Spec.Io.IoPersistence` (`scalar_tables_refine_catalog_contract`); [`IntegerCodecRefinement.lean`](PencilSpec/Impl/Io/IntegerCodecRefinement.lean): `encode_i32_le`, `encode_i64_le`, `decode_i32_le`, `decode_i64_le` (the `i32`/`i64` `IoElement` codecs) -> little-endian two's complement, `CodecValid`; [`IndexDecodeRefinement.lean`](PencilSpec/Impl/Io/IndexDecodeRefinement.lean) (`decode_at`, `decode_run`, `decode_members` -> `PhysicalDecodePlan.{decodeAt, decodeInto, decodeIntoMembers}`, `Collections.commitMembers`) and [`IndexPackRefinement.lean`](PencilSpec/Impl/Io/IndexPackRefinement.lean) (`format::pack_view` through `checked_pack_bytes` and `pack_logical` -> `packView`, `concat_members` -> `collectionPack`); [`CollectionReadRefinement.lean`](PencilSpec/Impl/Io/CollectionReadRefinement.lean) (the collection reads' gates then `decode_members` -> `Collections.readCollection`); a floating-point `IoElement` codec is the `codec` hypothesis and the member slices a `callback` |
| [`LayoutKernel.lean`](PencilSpec/Impl/LayoutKernel.lean) ([`.sha256`](PencilSpec/Impl/LayoutKernel.sha256)) | [`layout_kernel.rs`](../crates/pencil-array/src/layout_kernel.rs) | [`Layout/`](PencilSpec/Impl/Array/Layout/). `Arithmetic`: `checked_product`, `column_major_offset`, `write_strides`. `IndexWalk`: `advance_memory_indices`, `validate_extents`, `broadcast_linear_index`, `grid_step` with `advance_memory_indices` (`LocalGridIter::next` -> `GridAndGuards.iterStep`, `GridAndGuards.advanceMemoryIndices`). `GatherAndGrid`: `advance_last_axis_first`, `block_count`, `first_length_mismatch`. `GatherUnpack`: `unpack_block` with `next_run`, `copy_coords`, `stride_before`, `copy_run` (the root's copy of each gather block in runs along the first memory axis -> `Collectives.Gather.unpack`, `unpackIndex`, `unpackCoord`). `LocalGrid`: `grid_spec` (support for `LocalAccess.grid`). `ViewAccess`: `permute_values`, `local_offset`, `local_indices` and the view entries -> `LocalAccess.{memoryOrder, View.localOffset, View.globalOffset, View.getGlobal, View.setGlobal, fromSlice, grid}`. `Pointwise`: `input_error`, `two_input_error` and the plan, reads and write loops of `pointwise.rs` with `broadcast_linear_index` -> `Algorithm.Array.ArrayOps.Pointwise`, `PointwiseFixed`. `MapReduce`: `broadcast_shape_into`, `plan_counts`, `all_aligned`, `block_bases` (map-reduce block bases, one coordinate per axis for all inputs) -> `Algorithm.Array.MapReduce`; the pointwise write loops and the visit loop take the callback (and the `BroadcastInputs`/`InputAlignment` answers) as `callback` hypotheses -> `Algorithm.Array.Collectives.Gather`, `GridAndGuards.validateAxisLengths`, `Algorithm.Array.ArrayLayout`, `Algorithm.Array.ArrayOps`, `Algorithm.Array.RegionWalk`, `Spec.Array.ArrayConstruction.validateExtraShape` |
| [`FftRouteKernel.lean`](PencilSpec/Impl/FftRouteKernel.lean) ([`.sha256`](PencilSpec/Impl/FftRouteKernel.sha256)) | [`route_kernel.rs`](../crates/pencil-fft/src/route_kernel.rs) | [`FftRoute/`](PencilSpec/Impl/Fft/FftRoute/). `Axis`: axis resolution, `half_spectrum_len`, `operation_word`. `Step`: `move_to_front_perm`, `route_step_decomp`. `Fold`: `fold_*`. `R2rAndDht`: R2R/DHT axis assignment. `Words`: header, count, operation, run-option, method and backend words, engine classification. `Route`: `transition_kind`, `route_axes`. `Descriptor`: `fill_descriptor` and the `norm_word` transcription -> `Spec.Fft.FftApi`, `Algorithm.Fft.DistributedFftRoute`, `Algorithm.Fft.R2rRequest`, `Algorithm.Array.Preflight`, `Algorithm.Fft.FftCollectionProtocol`, `Algorithm.Fft.PlanBuild` |
| [`SchemaKernel.lean`](PencilSpec/Impl/SchemaKernel.lean) ([`.sha256`](PencilSpec/Impl/SchemaKernel.sha256)) | [`schema_kernel.rs`](../crates/pencil-io/src/schema_kernel.rs) | [`SchemaKernelRefinement.lean`](PencilSpec/Impl/Io/SchemaKernelRefinement.lean): `commit_state`, `rank_in_range`, `combined_rank_in_range`, `same_extents`, `check_writer_grid`, and `SerialLayoutKernel.native_axis_slot` (the HDF5 native axis order) -> `Spec.Io.IoPersistence`, `Algorithm.Io.IoFormat` |
| [`TransposeKernel.lean`](PencilSpec/Impl/TransposeKernel.lean) ([`.sha256`](PencilSpec/Impl/TransposeKernel.sha256)) | [`transpose_kernel.rs`](../crates/pencil-array/src/transpose_kernel.rs) | [`Transpose/`](PencilSpec/Impl/Array/Transpose/). `Axes`: axis/permutation/decomp checks. `Regions`: `intersect_ranges`, `region_spatial_len`, `peer_scaled`, MPI counts, descriptor len. `PreflightCounts`: `requirements_step`, `workspace_requirements`, `ensure_workspace`, `exchange_requirements`, `peer_counts`, `fill_exchange_counts` -> `Algorithm.Array.TransposePreflight` (`requirementsStep`, `requirements`, `peerChecks`, `ensureWorkspace`). `PreflightCommon`: `check_peer_regions`, `views_gate`, `in_place_gate` with `cache_hit`, `ensure_workspace` and `exchange_requirements` composed as `prepare_full`, `prepare_common`, `prepare_execution` and `prepare_in_place` -> `prepareFull`, `prepareCommon`, `cacheAfter`, `prepareViews`, `prepareInPlace`; `intersect_ranges` -> `TransposeDistributed.Region.inter`. `ExecDescriptor`: `execute_descriptor_len`, `execute_descriptor_word`, `execute_header` -> `ExecCall.{words, header}`. `RegionWalk`: region walks. `LocalCopy`, `LocalOdometer`, `LocalTranspose`: `fused_copy` (runs, `obliviousVisit` tiles on an explicit stack, the fused two-offset odometer) refines `localTransposeAt`. `RegionBounds`: `validate_region_offsets`. `FusedPlan`: `build_fused_transpose_plan`. `Shared`: common loops and predicates -> `Algorithm.Array.TransposeDistributed`, `Algorithm.Array.RegionWalk`, `Algorithm.Array.Transpose`, `Spec.Io.IoPersistence`, `Spec.Array.Transpose`, `Spec.Array.ArrayConstruction` (`build_peer_metadata` itself is unproved) |
| [`SpatialRemapKernel.lean`](PencilSpec/Impl/SpatialRemapKernel.lean) ([`.sha256`](PencilSpec/Impl/SpatialRemapKernel.sha256)) | [`spatial_remap_kernel.rs`](../crates/pencil-array/src/spatial_remap_kernel.rs) | [`SpatialRemap/`](PencilSpec/Impl/Array/SpatialRemap/). `Coords`: `sign_word`, local/global coordinate decode, `local_source_offset`. `Partition`: `prefix_displacements`, partition layout checks. `PayloadLayout`: payload layout checks. `RequestBuffer`: `fill_request_buffers` (`Routing.Routes.requestBuffer`) -> `Algorithm.Array.ArrayLayout`, `Algorithm.Array.Transpose`, `Algorithm.Array.SpatialRemap` |
| [`MpiProtocolKernel.lean`](PencilSpec/Impl/MpiProtocolKernel.lean) ([`.sha256`](PencilSpec/Impl/MpiProtocolKernel.sha256)) | [`mpi_protocol_kernel.rs`](../crates/pencil-io/src/mpi_protocol_kernel.rs) | [`MpiProtocolKernelRefinement.lean`](PencilSpec/Impl/Io/MpiProtocolKernelRefinement.lean) (`u64`/report/container headers, MPI v1 & named records on 32/64-bit `usize`, subarray & collection limits), [`ChunkedRefinement.lean`](PencilSpec/Impl/Io/ChunkedRefinement.lean) (`PNCHUNK4` header/offsets) and [`RawMpiRefinement.lean`](PencilSpec/Impl/Io/RawMpiRefinement.lean) (raw bounds/file-size/width/BE swap), both -> `Algorithm.Io.IoChunkedRaw`, `Spec.Io.IoPersistence`; [`ChunkedHeaderWords.lean`](PencilSpec/Impl/Io/ChunkedHeaderWords.lean) and [`ChunkedHeaderRefinement.lean`](PencilSpec/Impl/Io/ChunkedHeaderRefinement.lean) (`chunked_header_table`, the header words `chunked.rs::header` writes -> `chunkedAxisLen`, `chunkedRankCount`, `chunkedRankOffsets`, `chunkedFinalOffset`, `chunkedLayoutWords`); [`RawReadRefinement.lean`](PencilSpec/Impl/Io/RawReadRefinement.lean) (`raw.rs::read_raw_inner`'s destination from the raw kernels, the native staging read and `decode_run` -> `rawRead`); [`MpiSubarrayRefinement.lean`](PencilSpec/Impl/Io/MpiSubarrayRefinement.lean) (`mpi_subarray_words`, `subarray_empty` -> `mpiSubarray{Dims, Local, Starts}`, `buildMpiLayout`); [`MpiOptionsAndCatalogRefinement.lean`](PencilSpec/Impl/Io/MpiOptionsAndCatalogRefinement.lean) (options descriptor size, ordered hints, named key/catalog length/status codecs -> `Algorithm.Io.IoControls`, `Spec.Io.IoSession`); [`NamedRecordRefinement.lean`](PencilSpec/Impl/Io/NamedRecordRefinement.lean) (the UTF-8 validator `valid_utf8` against Lean core's `ByteArray.validateUTF8`, `valid_name_bytes`, `check_record`/`accept_record` with the scalar-status kernels, the unsupported-scalar status word -> `Algorithm.Io.IoSession.NamedScan`, `Algorithm.Io.IoControls`); [`IoDecisionsRefinement.lean`](PencilSpec/Impl/Io/IoDecisionsRefinement.lean) (with `IndexDecodeKernel`, `SerialLayoutKernel` and `SchemaKernel`: commit and retired-scalar checks, canonical and logical dims, collection compatibility, named chunk count and writer product, session id, entry, finish and append checks, raw staging -> `Algorithm.Io.HeaderDecisions`, `Algorithm.Io.IoFormat`, `Algorithm.Io.IoChunkedRaw`, `Algorithm.Io.IoSession`, `Algorithm.Io.NamedCollections`; the collection and record-name loops take the wrapper's comparison of one member or name as a `callback` hypothesis); [`V1HeaderRefinement.lean`](PencilSpec/Impl/Io/V1HeaderRefinement.lean) (with `SchemaKernel`, `FormatKernel` and `ScalarCodeKernel`: the MPI v1 prefix, array and view decision kernels and the local stages of `read_mpi_inner` and `read_mpi_catalog` -> `Algorithm.Io.HeaderDecisions.V1File`); [`AgreementLocalRefinement.lean`](PencilSpec/Impl/Io/AgreementLocalRefinement.lean) (`allgather_total`, `gathered_chunks_equal`, `primary_path_has_nul`, `primary_descriptor_push`, `write_primary_descriptor`, `mpi_call_operation`, `member_compatible` -> `Algorithm.Io.Agreement.{withinLimit, chunksExact, Primary}`, `AgreementEntry.Call.operation`, `Collections.Call.compatible`); [`AgreementProtocolRefinement.lean`](PencilSpec/Impl/Io/AgreementProtocolRefinement.lean) (`values_equal_u64`, `phase_word`, `phase_passed`, `agreement_chunk_count`, `agreement_chunk_bounds`, `bytes_equal_u8`, `primary_fixed_header`, `catalog_fixed_header`, `valid_catalog_path` composed with `MpiSemantics` MIN/MAX `Allreduce` and `Allgather` -> `Algorithm.Io.Agreement.{valuesEqual, phase, gatherAgreed, descriptorAgreement, agreeControls, contentEqual, agreeBytes, agreePath}`); [`AgreementEntryRefinement.lean`](PencilSpec/Impl/Io/AgreementEntryRefinement.lean) (`preparation_state_word`, `preparation_outcome`, `Hdf5ControlKernel.session_descriptor_within_bound` and the 11d agreement kernels composed under `MpiSemantics` -> `Algorithm.Io.Agreement.{agreeName, agreeSessionKey}`, `AgreementEntry.{agreeLocal, agreePrepared, prepareOptions, gates, entry}`); [`CollectionsProtocolRefinement.lean`](PencilSpec/Impl/Io/CollectionsProtocolRefinement.lean) (`collection_fixed_header`, `collection_is_empty`, `incompatible_index`, `first_incompatible`, `member_compatible` and the agreement kernels composed under `MpiSemantics` -> `Algorithm.Io.IoFormat.firstIncompatible`, `Collections.{prepareMembers, prepare}`) |
| [`ArrayControlKernel.lean`](PencilSpec/Impl/ArrayControlKernel.lean) ([`.sha256`](PencilSpec/Impl/ArrayControlKernel.sha256)) | [`array_control_kernel.rs`](../crates/pencil-array/src/array_control_kernel.rs) | [`ArrayControlKernelRefinement.lean`](PencilSpec/Impl/Array/ArrayControlKernelRefinement.lean): `validate_grid` + `checked_product`, `validate_rank_coords`, `validate_subcomm_axis`, non-finite flag merge and sum resolution -> `Spec.Array.ArrayConstruction`, `Algorithm.Array.ArrayOps`, `Algorithm.Array.FloatCollectives`; [`CollectiveDecisionRefinement.lean`](PencilSpec/Impl/Array/CollectiveDecisionRefinement.lean): `extreme_outcome`, `local_first`, `norm_edge`, `norm_is_nan` with `norm_edge` -> `FloatCollectives.finishExtreme`, `Collectives.Gather.localFirst`, `ArrayOps.Norms.normEdge`, `ArrayOps.Norms.finish` (edge, reduction count and value; the scaled value is IEEE); [`CollectivesProtocolRefinement.lean`](PencilSpec/Impl/Array/CollectivesProtocolRefinement.lean): `truth_word`/`truth_from_word`, `merge_nonfinite_flags`, `extreme_outcome`, `resolve_sum_nonfinite`, `checked_sum_*` and gates composed under `MpiSemantics` -> `Collectives.Reduction.{globalAny, globalAll, extreme, globalMin, globalMax, rankResult, twoStage}` (including terminal post-gather integer overflow via checked fold) and `FloatCollectives.{complexSumResolve, hasNan}`; [`GatherProtocolRefinement.lean`](PencilSpec/Impl/Array/GatherProtocolRefinement.lean): `local_first`, `gather_first_rank`, `gather_need_seed`, `gather_send_message`, `gather_receive_message`, gates and `unpack_block` composed under `MpiSemantics` -> `Collectives.Gather.{first, result}`, `CollectiveProtocol.Model.needSeed`, `CollectiveProtocol.Observation.{first, send, receive}`; [`ManyStateRefinement.lean`](PencilSpec/Impl/Array/ManyStateRefinement.lean): `begin_write`, `commit_layout` -> both layout-state models, `GridAndGuards.rustMany` and `TransposeExecution.Setting.commit`; [`ManyRegistryRefinement.lean`](PencilSpec/Impl/Array/ManyRegistryRefinement.lean): `registry_storage_len` (reads the registry in place; the `RegistryRows` answers are `callback` hypotheses), `check_storage_len` -> `GridAndGuards.validateRegistryRust`, `fromVecPreserving` |
| [`SerialLayoutKernel.lean`](PencilSpec/Impl/SerialLayoutKernel.lean) ([`.sha256`](PencilSpec/Impl/SerialLayoutKernel.sha256)), [`Hdf5ControlKernel.lean`](PencilSpec/Impl/Hdf5ControlKernel.lean) ([`.sha256`](PencilSpec/Impl/Hdf5ControlKernel.sha256)) | [`serial_layout_kernel.rs`](../crates/pencil-io/src/serial_layout_kernel.rs), [`hdf5_control_kernel.rs`](../crates/pencil-io/src/hdf5_control_kernel.rs) | [`Hdf5ControlsRefinement.lean`](PencilSpec/Impl/Io/Hdf5ControlsRefinement.lean): serial HDF5 layout kernels + `element_count`, `hdf5ControlsValid` + control words, HDF5 session UTF-8 paths and their components -> `Algorithm.Io.IoControls`, `Spec.Io.IoSession`; [`SerialHdf5Refinement.lean`](PencilSpec/Impl/Io/SerialHdf5Refinement.lean): `serial_hdf5.rs::layout` (F10), the `serial_pack`/`serial_unpack` payload loops (`SerialPersistence`, floating-point codecs as the `codec` hypothesis), `scalar_matches` and `validate_metadata` (`HeaderDecisions.Attributes.{matchesView, readSerial}`), `shape_bytes_fit` and the catalog byte rule of `metadata_acceptance` (`Hdf5TreeWalk.ValidLeafMetadata`); [`Hdf5NamedRefinement.lean`](PencilSpec/Impl/Io/Hdf5NamedRefinement.lean): `push_hex_link`, `hex_digit` -> `NamedCollections.{hexLink, hexDigit}` |

## Trust Boundaries and Unverified Assumptions

Formal proofs cover `Spec/`, `Algorithm/`, and the kernels in
`spec/aeneas_kernels.tsv`. Outside the proof boundary:

- **`pencil-array` wrappers and orchestration**: `scalar_kernel.rs`,
  `layout_kernel.rs`, `transpose_kernel.rs`, `spatial_remap_kernel.rs`,
  `preflight_kernel.rs`, and `array_control_kernel.rs` are extracted and refined
  in `Impl/`. Error-mapping, slice-building, allocation, and loop wrappers in
  `checked.rs`, `geometry.rs`, `pointwise.rs`, `grid.rs`, `collectives.rs`,
  `axis.rs`, `decomposition.rs`, `transpose.rs`, `local_transpose.rs`
  (the threaded slab split of `FusedPlan::copy_with_exec`; the element copies
  run in the extracted `fused_copy`), and `spatial_remap.rs`, plus `agree_header`'s MPI
  all-reduce, `MPI_Dims_create`, `MPI_Comm_dup`, `MPI_Cart_create`, post-FFI
  checks, and packed exchanges/collectives, are reviewed and tested rather than
  extracted. CI checks `.sha256` manifests and Aeneas banners
  without re-running Charon or Aeneas, so extraction authenticity relies on
  reviewing `aeneas_kernels.tsv` and running `spec/scripts/aeneas_kernels.py extract --check`
  locally.
- **`pencil-io` wrappers and FFI**: `scalar_code_kernel.rs`, `format_kernel.rs`,
  `index_decode_kernel.rs`, `schema_kernel.rs`, `mpi_protocol_kernel.rs`,
  `serial_layout_kernel.rs`, and `hdf5_control_kernel.rs` are extracted and
  refined in `Impl/`. Wrapper logic (`serial_hdf5.rs::layout`'s `element_count`
  calls and zero short-circuit, options and catalog loops, `chunked.rs`'s rank loop, Cartesian layout check, and
  `partition_range` calls, `IoError` mapping, the floating-point `IoElement` byte
  codecs that the pack and decode kernels take as the `codec` hypothesis, and
  native MPI/HDF5 FFI calls) is hand-transcribed or verified by review and tests.
- **`pencil-fft` wrappers and `tenferro`**: `route_kernel.rs` is extracted and
  refined in `Impl/`, while `distributed.rs` and `distributed/unified*.rs`
  error mapping, `Pencil` reconfiguration, `agree_words`, `norm_word` (transcribed,
  `glue:foreign-enum`), the `R2rKind` discriminants behind `kind as u64`
  (`trusted:tenferro`, pinned by a unit test), FFT orchestration,
  and hand-restated `Algorithm.Fft.R2rRequest.checkedLogicalDftLen` (from
  `tenferro-fft@094f1b9b`'s `checked_logical_dft_len`) are reviewed and tested.
- **Translation, MPI, IEEE-754, and runtime**: `Impl/` trusts Charon MIR
  extraction and Aeneas Lean 4 semantics (`Aeneas.Std`). Protocol models assume
  exact collectives, faithful ordered transport, and shared gather block counts
  (`Algorithm.Array.Collectives` checks layout counts separately; MPI error codes,
  async progress, and rank crashes are unmodeled). Composed protocol refinements take
  MPI's results as hypotheses (`Algorithm.MpiSemantics`: matched `MPI_Allreduce` MIN and
  MAX return the lane-wise extremes, and matched `MPI_Allgather` returns the rank-ordered
  concatenation); the operator, type, count and communicator of each
  call are the wrapper's program order (`trusted:program-order`, pinned by recording
  tests), and progress theorems assume fairness of the Rust trace, not of its projection. FFT/R2R/DHT proofs use exact
  `ℝ`/`ℂ` rather than IEEE-754 rounding, NaNs, or signed zeros (covered by Rust
  direct-sum and FFTW test tolerances). Allocator failures beyond modeled
  `try_reserve` gates, FFI memory safety, and panic rollback after destination
  mutation are outside these models.
- **HDF5 filters and exclusive creation**: `Hdf5FilterInvariance` is an assumption
  about HDF5: a chunked, shuffled or deflated dataset reads back the values that were
  written. That `MPI_MODE_EXCL` and `H5F_ACC_EXCL` never change an existing file is an
  assumption about the native libraries (`NamedCollections.nativeOpen`). Only the flags
  that the crate passes are checked.

## Verification

Run the verifier with Lean 4.36.0, Mathlib 4.36.0 and the pinned Aeneas runtime:

```sh
cd spec
lake exe cache get
scripts/verify_lean.sh
```

`verify_lean.sh` checks the Aeneas manifests, scans the sources for forbidden
tokens and the root files for anything but plain `import` lines, builds both Lake libraries, rejects `sorry` warnings and runs
`test_layer_audit.sh`.
It then audits each import-only root in a separate Lean process:

- [`PencilSpec`](PencilSpec.lean) must not import the tests. Its imports must
  respect the `Spec`, `Algorithm`, `Impl` layer order.
- [`PencilSpecTests`](PencilSpecTests.lean) may depend on `PencilSpec` only
  through `PencilSpec.Spec.*`. The audit counts exactly 195 source-ranged
  theorems, including private ones, and checks the three alternative witnesses
  in [`Fixtures`](PencilSpecTests/Fixtures.lean). Use named theorems instead of
  `example` so the audit can inspect each proof.

Both audits check module coverage, declaration ownership and source ranges.
Every declaration, including generated lemmas, may use only `propext`,
`Classical.choice` and `Quot.sound` as axioms. A declaration without a source
range may lie outside its module's namespace, because Lean generates such
lemmas; the axiom check still covers it. The token scan rejects `sorry`, native
decision procedures, declaration-adding metaprograms and `#eval` anywhere in
both libraries, and `example` in the tests, comments and strings included.

### Aeneas kernel registry

[`aeneas_kernels.tsv`](aeneas_kernels.tsv) maps `crate_name<TAB>rust_rel`, where
`rust_rel` is `crates/<crate>/src/<name>_kernel.rs`. Aeneas CamelCase turns
`scalar_kernel` into the module `PencilSpec.Impl.ScalarKernel` and its manifest
`PencilSpec/Impl/ScalarKernel.sha256`. [`aeneas_kernels.py`](scripts/aeneas_kernels.py)
is the sole parser and rejects malformed or duplicate lines.

`aeneas_kernels.py check` (Lean-free; run by the required `rust`
CI job and `verify_lean.sh`) checks the registry, the SHA-256 manifest of each
Rust/Lean pair, the Aeneas banners, and that every generated file and manifest
under `PencilSpec/` is registered. `verify_lean.sh` restricts the
`@[discriminant]` instance exception to registered modules and requires
`PencilSpec.lean` to import every one. `SKIP_RUST_HASH_CHECK=1` skips
this check inside `verify_lean.sh`; the `rust` CI job always
runs it.

To add a kernel, append its row, import the module in `PencilSpec.lean`, and
extract with pinned Charon `f981ec14` and Aeneas `b89ab1eb` (`--target` selects
one `crate_name`):

```sh
python3 -B spec/scripts/aeneas_kernels.py extract --aeneas-dir /path/to/aeneas
python3 -B spec/scripts/aeneas_kernels.py extract --check --aeneas-dir /path/to/aeneas
python3 -B spec/scripts/aeneas_kernels.py extract --check --target scalar_kernel --aeneas-dir /path/to/aeneas
```

[`.github/workflows/formal-spec.yml`](../.github/workflows/formal-spec.yml) runs
`lean-proofs` (build, axiom/soundness audits, and coverage ledger audit) followed
by `lean-layer-mutations` (`test_layer_audit.sh`) on `spec/**`, `crates/*/src/*_kernel.rs`, workflow edits, and
manual dispatch. `lean-proofs-macos` checks the scripts with macOS system bash
3.2 and BSD tools. It runs daily on `dev`, not on
pushes or pull requests, because tensor4all shares five concurrent macOS jobs.
A failing scheduled run files a `ci-nightly` issue. The schedule is active only
once the workflow is on `main`. After changing a script in `spec/scripts/`, check the
branch by hand:

```sh
gh workflow run formal-spec.yml --ref <branch>
```

### Coverage ledger (#445)

[`impl_coverage.tsv`](impl_coverage.tsv) has one row per obligation: an
`Algorithm` definition, the production Rust entry point that implements it, the
compared observation and its domain. Each row is `refined`, `glue:<kind>`,
`trusted:<reason>`, `pending` (with the PR of #445 that closes it) or, for
proof vocabulary, `vocab`. PR 0 seeds every `rust`, `proto` and `native` row as
`pending`, including rows whose kernels are refined today: a row becomes
`refined` only with one `final` `Impl` theorem that mentions the definition and
every listed kernel, and a test that calls the entry and kills a kernel mutant.

- [`impl_coverage_audit.sh`](scripts/impl_coverage_audit.sh) (run by `verify_lean.sh`)
  checks that the ledger lists exactly the qualifying `Algorithm` declarations
  of the compiled environment, that no `Algorithm`
  definition is `private`, the closed lists of statuses, reasons, glue kinds and
  targets, the cited theorems and kernels, the `local`/`composed` pairs of
  [`impl_coverage_pairs.tsv`](impl_coverage_pairs.tsv), and the statement
  snapshot [`impl_coverage_finals.tsv`](impl_coverage_finals.tsv)
  (`--update-finals` regenerates it). The fixtures of
  [`impl_coverage_fixtures.py`](scripts/impl_coverage_fixtures.py) run in the same Lean
  process. `SKIP_IMPL_COVERAGE=1` skips the ledger audit.
- [`impl_coverage.py citations`](scripts/impl_coverage.py) (run by the `rust` CI job) checks by text search that the cited entries,
  chain hops, kernels and tests exist, and that no lint attribute or `pub`
  re-export hides a kernel from `dead_code`, so clippy rejects a kernel that
  only tests call. It does not resolve
  calls: that a chain is the real call path, that the test reaches the entry and
  that it does so under the recorded features rest on mutation runs and review.
- [`impl_coverage.py ratchet`](scripts/impl_coverage.py) (run by the `rust` CI job) compares
  the ledger with its base revision. Removing or narrowing an obligation,
  downgrading a row, changing its entry or test, or changing a `final`
  statement needs a line in
  [`impl_coverage_changes.tsv`](impl_coverage_changes.tsv) added by the same
  change and maintainer approval. `--touched` lists rows whose dependencies
  changed, for which the PR reruns the row's mutation check or entry test.

These checks are bookkeeping: review still decides whether a `final` theorem is
a refinement.
