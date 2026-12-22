# PencilSpec (Lean 4 and Mathlib)

The standalone Lean project in `spec/lean/` verifies mathematical contracts,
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

`audit_layers.py`, `verify_lean.sh` and `test_layer_audit.sh` enforce the layer
order through source checks, compiled imports and negative tests.

## Lean 4 Modules (`spec/lean/`)

### `PencilSpec.Spec.*` (first-principles contracts)

| Path | Covers |
|---|---|
| [`lean/PencilSpec/Spec/Fft.lean`](lean/PencilSpec/Spec/Fft.lean) | Unnormalized DFT, DHT, and 8 R2R (DCT/DST-I..IV) definitions and inversion theorems |
| [`lean/PencilSpec/Spec/R2cNd.lean`](lean/PencilSpec/Spec/R2cNd.lean) | Exact Hermitian symmetry, R2C/C2R inversion, N-D axis-separable DFT |
| [`lean/PencilSpec/Spec/Distribution.lean`](lean/PencilSpec/Spec/Distribution.lean) | Abstract `Partition1D` (bounds + unique owner, derived `sum_lengths`, optional `Balanced`), `PencilDist`, `LocalStorageLayout`, kept distinct from concrete `PublicFloorRule` and `PublicColMajorContract` |
| [`lean/PencilSpec/Spec/Remap.lean`](lean/PencilSpec/Spec/Remap.lean) | Periodic affine `destination -> source` bijection, value preservation, and `SameAffineMap` vs `RawOffsetAgreement` |
| [`lean/PencilSpec/Spec/Transpose.lean`](lean/PencilSpec/Spec/Transpose.lean) | Local/distributed value preservation, `UniqueValueOrigin`, API state and pre-callback boundaries, transport-specific MPI count and displacement limits, conditional `WellFormedPlanPeers` post-count discharge, initialized workspace requirements, execution preflight, and timing observations with inactive-field constraints |
| [`lean/PencilSpec/Spec/Collectives.lean`](lean/PencilSpec/Spec/Collectives.lean) | `CollectiveAgree` vs `CollectiveAllValid`, four-stage collective and five-stage P2P preflight contracts, asymmetric local errors, exact monoid partition invariance, `CheckedSumExactOnSuccess`, and `GatherPreservesValues` |
| [`lean/PencilSpec/Spec/ArrayOps.lean`](lean/PencilSpec/Spec/ArrayOps.lean) | Local array access, pointwise validation, uniform and asymmetric collective norm and map-reduce contracts |
| [`lean/PencilSpec/Spec/ArrayConstruction.lean`](lean/PencilSpec/Spec/ArrayConstruction.lean) | Axis and decomposition validation, computable permutations, zero-first extra shapes, six-stage topology construction preflight, topology queries, pencil construction order, and arbitrary-coordinate floor ranges |
| [`lean/PencilSpec/Spec/FftApi.lean`](lean/PencilSpec/Spec/FftApi.lean) | `pencil-fft` public API contracts: axis resolution, real-axis-last / half-spectrum parity ambiguity, `FftNorm`/`R2rNorm`, DCT-I length-1 rejection, and tolerance-bounded endpoint acceptance separated from exact Hermitian symmetry |

### Public API coverage

These specifications describe observable behavior. A row does not imply that
Lean extracted the Rust implementation or proved that it satisfies the contract.

| `pencil-array` API | Spec module and contract |
|---|---|
| `SpatialAxis`, `AxisPermutation`, `Decomposition`, `ExtraShape`, `MpiTopology`, and `Pencil` constructors | [`ArrayConstruction`](lean/PencilSpec/Spec/ArrayConstruction.lean) specifies validation and error precedence, a computable permutation inverse, topology preflight and queries, including the raw rank-coordinate kernel's output-buffer length check, default decomposition, reconfiguration, and ranges at arbitrary coordinates. Native MPI calls remain outside `Spec`. |
| `Pencil`, `partition_range`, local storage | `Distribution` defines unique ownership and the public floor and column-major rules. [`ArrayOps`](lean/PencilSpec/Spec/ArrayOps.lean) maps `ValidExtra` indices bijectively to flat slots, first axis fastest. |
| `get_global`, `local_grid`, external views | `ArrayOps.PublicLocalAccess` ties lookup and grid iteration to one spatial order, independent of empty extra axes. `mutableView_readback` proves lookup sees a write to the corresponding backing slot. |
| `ManyPencilArray` | `ArrayOps.ManyStep` distinguishes valid, writing and poisoned storage. A complete overwrite can recover a poisoned buffer. Successful writes preserve the inactive tail. |
| `pointwise2`, `pointwise3`, `pointwise_many`, including views and in-place forms | `ArrayOps` specifies validation order, input indices, atomic validation failure and pure callback results. Only RHS operands may broadcast in place. |
| Local and distributed transposes, spatial remap | `Transpose`, `P2pTransposeContract`, `Protocol` and `Remap` specify value preservation, communication safety and affine indexing. `Transpose` also models transport-specific count and displacement bounds, initialized workspace lengths rather than capacity, out-of-place and in-place preflight, conditional peer-plan checks and timing-call agreement. |
| Agreement, gather and reductions | `Collectives` and `CollectiveOperationContract` cover staged preflight, asymmetric local failures, partition invariance and gather. `ArrayOps` separates the scaled MAX/SUM norm used by `l2_norm` and `norm_by` from the rank-ordered fold of mapped partials in `map_reduce*`. |

`ArrayOps` value contracts assume representable sizes and successful allocation.
The existing uniform contracts remain unchanged. `Collectives` and `ArrayOps`
now also specify staged preflight and rank-asymmetric local failures. Norm edge
precedence remains separate from the exact finite norm. A NaN component
wins over an infinite magnitude, including infinity from complex `hypot`.
Rounding, overflow in the final multiplication (for example, two `f64::MAX`
values), and overflow when converting the result to `f32` are outside the
exact model. Either overflow can produce positive infinity. These contracts
do not specify heap allocation counts, performance, timing magnitudes, wire
magic bytes, FFI behavior or licensing obligations. `TransposeTimingContract`
does specify operation-word agreement, timing presence, preflight state
preservation, and zeroed fields inactive for the selected transport.

### `pencil-io` persistence

[`IoPersistence`](lean/PencilSpec/Spec/IoPersistence.lean) describes one operation
at a time. Each check assumes earlier checks succeeded. Passing a check does
not guarantee that a later transfer or close succeeds.

| Public behavior | `IoPersistence` contract |
|---|---|
| Scalar codes and widths | `PublicScalarDecoder` covers dataset reads. `CatalogScalarContract` models all six catalog entry points and their catalog-specific unknown-code errors. `NamedCatalogRecordContract` requires valid framing, names, metadata, a checked prefix product, matching payload length and a commit. `NamedScanContract` keeps the committed prefix readable when scanning stops. |
| Element counts and HDF5 axes | `ZeroFirstCheckedProductSpec` applies to `format::element_count`, `ExtraShape::new` and `region_spatial_len`. `checkedPrefixProduct` models the left-to-right checks used by named records and collections, where overflow before a zero extent rejects. `hdf5_axis_reversal` proves that reversing both extents and coordinates preserves the flat offset. |
| Single-dataset MPI and HDF5, named datasets | `LogicalPersistenceRoundTrip` preserves logical values across grids and decompositions, with equal global and extra shapes. `serialDist` models one participant, not a zero-dimensional MPI constructor. `Hdf5FilterInvariance` covers accepted chunk, shuffle and deflate settings. |
| Chunked MPI and raw input | `ChunkedPersistenceContract` requires the same grid, rank mapping, decomposition and permutation and preserves each physical slice. `RawReadContract` uses the caller's offset, component decoder and byte order. It accepts trailing data without format detection. |
| Commit and corruption errors | `CommitContract` distinguishes incomplete files, malformed catalog headers and invalid named tails. `PublicChunkedFile` separates a short 96-byte prefix read from an invalid file. |
| Destination and file publication | `ReadErrorPreservesDestination` covers returned errors. `ExclusiveCreateContract` forbids overwriting an existing file but makes no rollback promise for a failed new write. |
| Collective preflight | `DescriptorAgreement` assumes successful descriptor construction, size checks and allocation. `FullDescriptorAgreementContract` specifies the fixed-header, 64 MiB gather, reservation and payload gates. `OptionsControlAgreementContract` specifies the options-local error order, byte-length agreement and gather. `CatalogPathAgreementContract` derives path validity from optional bytes and models 512-byte chunk agreement without a total-size cap. `KeyAgreement` separates named key byte length from content and HDF5 session group paths. `MixedHdf5MetadataContract` preserves local errors only when all ranks fail. |
| MPI payload size | `PayloadByteLimitContract` checks every rank before packing or staging. The limit is `2^31 - 1` bytes per local payload, combined for collections and per record for sessions. It excludes HDF5 and metadata-only catalogs. |

`PublicHeaderDecision` compares scalar and commit errors after identifying
the format and version. MPI v1 checks the commit marker first. A short fixed
prefix is invalid, but an incomplete marker in a complete prefix takes priority
over later truncation. Chunked MPI and v4 HDF5 check retired scalar codes
first. `PublicScalarDecoder` describes dataset reads, not catalog inspection.
`CatalogScalarContract` keeps the distinct catalog results for unknown codes.
MPI v1 reports a malformed type, named MPI reports an invalid tail, and
parallel HDF5 reports a collective precondition failure. Chunked MPI reports an
invalid file.

`ChunkedReadContract` separates header reconstruction errors, including a
wrong grid or rank map, from a later writer-layout disagreement. The former
return `InvalidFile`, the latter `CollectivePrecondition`. For flat named MPI
and HDF5 single-dataset calls, descriptor agreement precedes key agreement.
MPI session calls validate the key before the view descriptor. Named collection
wrappers check the key after the collection header and before the combined
descriptor. The MPI collection byte check uses equal local member lengths.

The model does not parse wire magic bytes, simulate filesystem crashes or prove
native library behavior. It assumes valid distributions, file layouts and
scalar codecs. Persistent handle lifetimes are separate from these checks.

### `pencil-io` sessions, catalogs and collections

[`IoSession`](lean/PencilSpec/Spec/IoSession.lean) models MPI and HDF5 calls
with separate stores and labelled data operations. The shared `Step` relation
specifies close, drop and unrecoverable cleanup. Labels distinguish a repeated
close or benign drop from an idle step. The `Protocol.System` projection
forgets labels. `aborted` has no outgoing operation. A poisoned handle permits
only close or drop. The committed prefix survives every non-aborted path.

| Public behavior | `IoSession` contract |
|---|---|
| MPI `read_named`, `write_named`, `flush` | `MpiSessionStep` distinguishes retryable errors from failed byte-view reset or uncertain writes. A read publishes only on success. A failed append can leave no change, an incomplete tail or the attempted record. |
| MPI open and catalog | `scanError` bounds session scans and path catalogs at 65,536 records. Any remaining byte there takes priority over a broken tail. Single-call reads and appends do not use that bound. Reads can use a committed prefix. Append and catalog require a clean tail. Only the path catalog rejects an empty log. |
| HDF5 `create_group`, `write`, `read` | `Hdf5SessionStep` requires a normalized relative path and an existing parent. An uncertain insertion can affect only the attempted path. A failed dataset creation may leave an incomplete leaf. |
| HDF5 `catalog`, `open_append` | `InspectTree` rejects repeated identities (aliases and cycles), unknown objects and incomplete leaves. Individual reads follow the requested path by object identity, including aliases. The 65,536-object limit includes the root. The 16 MiB budget counts full paths, shape words and provenance. Neither `open_read` nor an individual write performs this recursive check. |
| Options and identity | `MpiOptions` fixes the opening transfer mode and hints. `Hdf5Options` permits a different transfer mode and empty or matching hints. `IdentityCheck` distinguishes the two exhaustion errors. |
| MPI and HDF5 collections | `CollectionCheck` rejects zero members, selects the first incompatible index across ranks and appends the count as the last extra axis. `CollectionRead` preserves every destination on error. `NamedCollection` uses flat keys and forbids replacement. |

The model starts after file identity, root and common descriptor checks.
It assumes external serialization and uses abstract values for payloads.
It tracks metadata sizes, not native object addresses or an exact traversal
order. It does not model process crashes, native resource ownership or
progress of a collective. Fail-stop is a terminal observation, not recovery.

### `pencil-fft` distributed transforms

[`DistributedFft`](lean/PencilSpec/Spec/DistributedFft.lean) separates the exact
mathematical transform from execution and resource state. A standalone
`irfftn` plan runs the backward transform in `forward_into`. Its `inverse_into`
runs the forward real transform.

| Public behavior | Spec contract |
|---|---|
| `fftn`, `rfftn`, `irfftn`, `r2rn`, `dhtn` | `ValidPlan` requires positive extents, canonical input and resolved spatial axes. `ValidRequest` binds the real axis, explicit C2R lengths and R2R kinds to the request. `ValidRoute` requires each stage axis to be local. |
| `forward_into`, `inverse_into` | `DistributedFftPreservesGlobal` relates owned values through abstract storage bijections to `globalTransform` for each extra index. R2C transforms the real axis first. C2R applies transverse inverses first. `scale_by_axis` factors normalization using logical lengths, including the DCT/DST composition factors. |
| `*_with_engine`, overlap and timing | `EngineAgreement` requires serial CPU engines with equal providers, FFTW planning modes and thread counts. Overlap requires out-of-place point-to-point execution. `TimingContract` uses each rank's own measurements only on success. |
| Endpoint checks | `ExecutionFor` checks DC and even-length Nyquist planes separately per batch after the normalized transverse inverse. Runtime finiteness and tolerance inputs are explicit. `InvalidSpectrum` preserves the destination and permits scratch reuse. |
| Workspaces and in-place carriers | `RunContract` preserves every resource on preflight rejection. `CheckedStandaloneRun` pins rank-asymmetric preflight errors, agreed descriptor failures, and origin-only unwinds without changing `RunContract`. An ordinary out-of-place stage error may change the destination. An overlap panic invalidates the workspace. Only same-type plans support in-place runs. Failure during execution poisons the carrier on every rank. |
| Collections | `entryError` checks header, independent counts, emptiness, descriptor and overlap before `FirstRejected` selects a member. `FailureAt` keeps the completed prefix, applies the single-member contract at the failing index and preserves the untouched suffix. A member can also fail before its transaction starts (`PreTransactionFailure`), in place or out of place, with its carrier, destination and workspace unchanged; in a `Prepared` batch its error is `otherPreflight` (`prepared_member_preflightErr`). The failing member fails the same way on every rank: either every rank fails before its transaction or every rank takes a `FailedMember` outcome, so an in-place failure never leaves one rank poisoned and another active. A member panic reaches terminal `aborted`. |

The route specifies legal layouts, not the planner's exact choice. Resource
checks treat payloads as opaque values and take expected results as inputs.
`SingleRun` and `CollectionValues` require a valid transform request and
compute the expected result for each input. An unusable workspace is outside the caller contract.
Rust does not promise to detect its reuse. For out-of-place preflight, owner
identity precedes layout and extra-shape checks, which precede the check for
an in-place-only workspace. Collections and `Job.pre` pin this order through
their structural input. `RunContract` remains per rank and retains its original
`descriptorReady = false` disjunct. On its own, it cannot distinguish a rank's
local structural error from an agreed descriptor rejection.
`CheckedStandaloneRun` adds the multi-rank contract. It reports each rank's
local error and maps peers with no local error to `otherPreflight`. An agreed
unready descriptor rejects all ranks uniformly when the static in-place gate
passes. Structural errors are restricted to `none` or `otherPreflight`.
`CheckedStandaloneCall` adds the single-call header contract. It requires an
injective operation encoding and pins direction, in-place mode and overlap to
the agreed header. The algorithm model bridges the wire header and descriptor
agreement gates to these Spec contracts. Rust's later workspace checks (intermediate and
staging extra shape, transpose lengths, active layouts, spectrum buffers) and
the in-place carrier extra-shape and layout checks cannot fail for a usable
workspace and carrier allocated from the same plan, so they are not modeled. After
an overlap panic the intermediate is poisoned and its check returns an array
error (`otherPreflight`), but that workspace is outside the contract. The Rust to
Spec error mapping is documented on `Spec.DistributedFft.Error`. No timing
magnitudes, IEEE rounding, allocation counts or MPI progress are proved.
A single in-place panic describes local poisoning only. It need not return.

### `PencilSpec.Algorithm.*` (concrete algorithms refining `Spec`)

| Path | Covers |
|---|---|
| [`lean/PencilSpec/Algorithm/ArrayLayout.lean`](lean/PencilSpec/Algorithm/ArrayLayout.lean) | Floor-rule partitioning (`floorPartition1D`, `Balanced`, `PublicFloorRule`), column-major offsets (`PublicColMajorContract`), route conservation |
| [`lean/PencilSpec/Algorithm/ArrayOps.lean`](lean/PencilSpec/Algorithm/ArrayOps.lean) | Pointwise strides and validation, the local grid odometer, `ManyPencilArray` write guards, and scaled and streaming norms |
| [`lean/PencilSpec/Algorithm/IoFormat.lean`](lean/PencilSpec/Algorithm/IoFormat.lean) | Logical packing, physical decoding, MPI byte placement, `checkedPrefix` to `checkedPrefixProduct`, scalar classification into `CatalogScalarContract`, HDF5 metadata agreement and collection preflight |
| [`lean/PencilSpec/Algorithm/IoChunkedRaw.lean`](lean/PencilSpec/Algorithm/IoChunkedRaw.lean) | Chunked MPI (`PNCHUNK4`) header size, rank counts and offsets, the scan and read model refining `ChunkedFileContract` and `ChunkedReadContract`, and raw MPI bounds, big-endian component reversal and decoding refining `RawReadContract` |
| [`lean/PencilSpec/Algorithm/IoControls.lean`](lean/PencilSpec/Algorithm/IoControls.lean) | Serial HDF5 layout error order, HDF5 chunk/filter acceptance (`hdf5ControlsValid`) and its injective control words, HDF5 session paths on bytes refining `Hdf5TreeWalk.validPathImpl` on UTF-8, MPI-IO descriptor size mapped into `OptionsControlInput`, strictly ordered hints, named catalog lengths against `NamedScan.encodeCatalog`, and named failure status decoding with its projection to `NamedScan.ScanStatus` |
| [`lean/PencilSpec/Algorithm/IoSession/NamedScan.lean`](lean/PencilSpec/Algorithm/IoSession/NamedScan.lean) | Named MPI record acceptance, the `Decision.toCatalogScalarOutcome` projection, bounded container scan, catalog encoding and the broadcast scan trace. `inspect_refines_namedCatalogRecordContract` maps decisions after successful header, body and marker reads to `NamedCatalogRecordContract`. |
| [`lean/PencilSpec/Algorithm/IoSession/Hdf5TreeWalk.lean`](lean/PencilSpec/Algorithm/IoSession/Hdf5TreeWalk.lean) | HDF5 path checks, leaf metadata reads, and the depth-first tree walk with its identity set and limits |
| [`lean/PencilSpec/Algorithm/IoSession/Protocol.lean`](lean/PencilSpec/Algorithm/IoSession/Protocol.lean) | Session opening, entry gates, operation exits and the in-flight call machine refining `Spec.IoSession` |
| [`lean/PencilSpec/Algorithm/IoSession/Mutations.lean`](lean/PencilSpec/Algorithm/IoSession/Mutations.lean) | Five session mutations and three positive witnesses |
| [`lean/PencilSpec/Algorithm/SpatialRemap.lean`](lean/PencilSpec/Algorithm/SpatialRemap.lean) | Affine remap (`i128` bounds, residue reduction), binary-search ownership, checked peer slots, and value preservation refining `Spec.Remap` |
| [`lean/PencilSpec/Algorithm/Transpose.lean`](lean/PencilSpec/Algorithm/Transpose.lean) | Local transpose value-level correctness (`LocalTransposePlan::execute_views`) and axis-fused plan (`FusedPlan`: `fuseAxes`, `fuseAxes_offsetPairs_eq`, `fuseAxes_offsetPairs_getElem`, `fuseAxes_head_dstStride_one`, `fuseAxes_exists_srcStride_one`, `fusedSrcUnitAxis_isSome`) refining `Spec.Transpose` |
| [`lean/PencilSpec/Algorithm/TransposeBuffer.lean`](lean/PencilSpec/Algorithm/TransposeBuffer.lean) | Packed peer buffer slot bijection and disjoint segments |
| [`lean/PencilSpec/Algorithm/TransposeDistributed.lean`](lean/PencilSpec/Algorithm/TransposeDistributed.lean) | Distributed transpose region agreement, `Pencil.toPencilDist`, and unique destination writers |
| [`lean/PencilSpec/Algorithm/TransposeExchange.lean`](lean/PencilSpec/Algorithm/TransposeExchange.lean) | Flat send/exchange/unpack and `skip_self` value preservation (covering both out-of-place `AllToAllvTransposePlan` with zeroed self MPI counts and `PointToPointTransposePlan`) refining `Spec.Transpose` |
| [`lean/PencilSpec/Algorithm/RegionWalk.lean`](lean/PencilSpec/Algorithm/RegionWalk.lean) | Contiguous/strided loop cursor, lane-to-storage correspondence, cache-oblivious 2D divide-and-conquer (`copy_2d_oblivious_with`) recursive `List.Perm` visitation completeness (`obliviousVisit_perm`, `obliviousVisit_nodup`, `obliviousVisit_mem_iff`), all six 3D `copy_region_between` `Strided2d` paths (`oblivious_between_3d_strided2d_offsets`), and wire-axis permutation invariance (`permuteLayout_off`, `permuteLayout_self_stride_zero`, `permuteRegion_size`, `permuted_pack_unpack_roundtrip`, `permuted_pack_unpack_exchange_loop`, `permuted_packed_self_loop`) |
| [`lean/PencilSpec/Algorithm/Reductions/DhtViaC2c.lean`](lean/PencilSpec/Algorithm/Reductions/DhtViaC2c.lean) | DHT via complex forward DFT + mirror extraction |
| [`lean/PencilSpec/Algorithm/Reductions/R2rViaC2c.lean`](lean/PencilSpec/Algorithm/Reductions/R2rViaC2c.lean) | All 8 R2R transforms via symmetric/antisymmetric embedding + complex forward DFT |
| [`lean/PencilSpec/Algorithm/Preflight.lean`](lean/PencilSpec/Algorithm/Preflight.lean) | Complemented MAX, fixed header and chunked descriptor agreement, and preflight flags refining `Spec.Collectives` |
| [`lean/PencilSpec/Algorithm/Collectives.lean`](lean/PencilSpec/Algorithm/Collectives.lean) | `gather` metadata and unpack, checked signed sums (with grouping-sensitive overflow counterexample), and ordered extrema / Boolean reductions refining `Spec.Collectives` |
| [`lean/PencilSpec/Algorithm/FloatCollectives.lean`](lean/PencilSpec/Algorithm/FloatCollectives.lean) | Floating-point `sum` non-finite resolution (`sumComponentResolve` precedence, partition-invariant flags and forced `re`/`im` outcomes over `ArrayOps.reduceFlags`) and `min`/`max` empty and NaN resolution with partition-invariant exact extrema; algorithmic only, since `Spec.Collectives` excludes float sums |
| [`lean/PencilSpec/Algorithm/DistributedFftRoute.lean`](lean/PencilSpec/Algorithm/DistributedFftRoute.lean) | Route planner (`moveToFrontPerm`, `buildRouteOrdered`), identity/local/distributed transitions, the R2C and C2R real-boundary split, the folded local view, and route execution refining `Spec.DistributedFft.globalTransform` |
| [`lean/PencilSpec/Algorithm/SpectrumValidation.lean`](lean/PencilSpec/Algorithm/SpectrumValidation.lean) | C2R endpoint layout and walk, the chunked two-pass MAX/SUM reduction and its collective trace, and acceptance refining `Spec.DistributedFft.SpectrumAccepted` |
| [`lean/PencilSpec/Algorithm/R2rRequest.lean`](lean/PencilSpec/Algorithm/R2rRequest.lean) | R2R/DHT request validation, kind binding, and the `R2rStages::prepare` length loop refining `r2rErrorBounded`, including the precedence of an earlier `Fold::len` failure over a later invalid logical length |
| [`lean/PencilSpec/Algorithm/FftCollectionProtocol/`](lean/PencilSpec/Algorithm/FftCollectionProtocol/) | Header and descriptor words, chunked complemented-MAX (`Preflight.pairedChunks_eq`) and fused tail+preflight agreement (`fusedDescriptorAndPreflight_spec`, bridged directly to `Job.withEntry.invoke` via `fusedDescriptorAndPreflight_eq_withEntry_invoke`), the standalone wire-header bridge to `CheckedStandaloneCall`, single-run transactions refining `CheckedStandaloneRun`, the collection protocol, progress, ten mutations and two witnesses |

### Array operation refinements

`Algorithm.ArrayOps` proves that the stride-based broadcast loop reads the
same column-major slot as the logical broadcast, including singleton axes.
Zero extra extents skip stride construction. Zero spatial length returns only
after planning. The grid proof uses `advanceOuter` and the inverse permutation
to relate each iterator step to the owning pencil, including the final step
that leaves its counters unchanged.

`ProtocolClaims.ManyGuard` checks constructor length and storage preservation,
guard invariants, labelled transitions and state simulation. The guard target
and snapshot are proof data, not Rust fields. The proof assumes callers write
only the target prefix and commit its index when in range. A successful writer
must supply the promised values. The distinct `activateOnStageError` event
activates the FFT layout without promising correct prefix values. The
counterexample changes one tail slot on a reachable guard and shows why
unrestricted writes do not refine the public contract.

`exactL2Norm_eq_finiteNorm` connects the exact nonnegative real result to
`Spec.ArrayOps.finiteNorm`. NaN, infinity or zero, and finite
positive results take 1, 2 and 3 reduction-body collectives respectively.
The single-view preflight adds 5. `zip_norm_by` adds 8 for totals of 9, 10 or
11. The variable-arity preflight of `norm_many_by` is separate. IEEE rounding
and final multiplication overflow, such as for two `f64::MAX` values, are not
modeled. This module adds four positive witnesses (a three-cycle with duplicate
coordinates, invalid commit and recovery, mixed infinity and NaN, and infinite
`hypot` with finite components), one reachable tail counterexample and a
witness distinguishing stage-error activation from a complete overwrite.
The separate Spec-only suite has 138 checks.

### I/O format refinements

`Algorithm.IoFormat` models a scalar as a value with a fixed-width, invertible
byte codec. For IEEE data the value represents the bit pattern, including
NaN payloads. The proofs assume this codec law rather than proving native
floating-point conversions. `packView_at_logical_coord` and
`decodeInto_inverts_packView` track each byte and logical value through
independent memory permutations. Collection members occupy consecutive
physical blocks along the last extra axis.

`mpi_write_placement` connects local packing to the global byte image.
`mpiIo_roundTrip_refines_spec` reads that image with a different distribution
and proves logical value preservation. It assumes faithful transfer, not a
particular process grid or MPI size limit. `mpiLayout_validated` separately
checks the integer bounds required for execution, even on empty ranks.

The collection model takes local compatibility results and individual gate
outcomes as inputs. It computes the first bad index across ranks and the
combined MPI byte limit before staging. It distinguishes named and anonymous
control checks and publishes read results only after validation and cleanup.
The HDF5 metadata proof uses MIN and MAX of rank-local success indicators.

Ten concrete checks cover a 64-bit prefix overflow, a permutation round-trip,
empty-rank bounds, permutation limits, scalar table lookups, v4 retirement,
named retired widths, collection ordering, limit scope and below-limit
acceptance. A separate theorem rejects empty collections before key checks.
This module adds no Spec-only checks.

`Algorithm.IoChunkedRaw` models `chunked.rs` and `raw.rs`.
`chunked_offsets_disjoint_and_cover` shows that, over a bijective rank map onto
the Cartesian grid, the rank intervals start after the header, are pairwise
disjoint, hold `global.prod * extra.prod` elements and end at the payload end.
`chunkedLayoutWords_inj` shows that equal header words mean an equal layout and
commit word, so `chunked_scan_and_read_refines_spec` can derive the chunked file
and read contracts from the byte comparisons in `scan` and `read_inner`. The scan
model takes the framing checks (the prefix, scalar and rank words, and the stored
layout's geometry, partition, rank-step and end checks) and the stored layout as
inputs, and assumes a supported scalar type equal to the reader's. `rawRead_refines_spec` decodes each
logical element from the file bytes, reversing each component of a big-endian
file. It reads the whole logical payload and assumes a faithful MPI subarray
transfer of each rank's part.

### I/O session refinements

`Algorithm.IoSession.NamedScan` models the named MPI container by the fields
that native reads return. A failed read differs from a successful read of
malformed metadata. `scanRoot` checks the record limit before the tail, and
the commit marker before scalar support, so an uncommitted retired record is
a tail. It returns the exact tail offset. After a successful scan,
`decodeCatalog` inverts `encodeCatalog` whenever encoding succeeds.
`scanFileBounded_collective_count` gives the same collective trace of
`7 + 2 * chunks` calls on every rank.

`Algorithm.IoSession.Hdf5TreeWalk` walks the agreed tree depth-first. Object
identities are local to each rank. The walk returns ok, a returning error or
fail-stop. A rejection is an error unless closing an open ancestor fails. A
failed leaf cleanup is always fail-stop. `inspectTree_refines_spec` projects
a successful walk to the `Spec.IoSession` store. It assumes that native
enumeration lists each path once, together with its parent group. The walk's
own parent check implies the second half, but this is not proved here.
Aliases remain possible inputs, and the walk rejects them.

`Algorithm.IoSession.Protocol` takes native faults as inputs. A fault is
supplied only for a call that runs. Opening returns an error, fail-stop, or a
session that satisfies the opening predicate for its mode. Separate theorems
fix which failures are fail-stop and when a unanimous open error stays an
error. A scan result enters the MPI store through `Index`, which takes the
record names as decoded strings and the payload abstraction as given. The
scanner already rejects names that are not UTF-8.

Each data call ends in one exit class, which the call relation fixes before
the machine publishes it. A primary error is reported before a cleanup error.
The intermediate milestones mark the sequence of agreement gates. They do
not count native calls. The model gives every rank the same phase and either
all ranks succeed or none does. Only the native error codes differ by rank.
The refinement is a state simulation of `mpiSystem` and `hdf5System`. Weak
fairness for the active call alone is enough for it to return.

During an MPI session the store is the abstract one fixed at opening. The
Rust code rescans the file for the session catalog, the write duplicate
check and the read lookup. The model assumes those rescans agree with the
store. It takes `Catalog`, `CanAppend` and `Readable` as preconditions, so a
regression inside those rescans is not caught here. The HDF5 catalog is
derived from `inspectTree`.

`ProtocolClaims.IoSession` restates the opening, fail-stop, error priority,
simulation, labelled step, entry gate, poison, monotonicity and progress
theorems. Four of the five mutations change one line of a model function:
the read exit skips the poison bit on a reset failure, the HDF5 group exit
clears the poison bit after a failed flush, the tree walk omits the identity
set, and the scan accepts a tail after the record limit. Each runs from a
reachable state and the specification rejects the result. The fifth, drop
treated as close, is a fact about the specification alone. The three
positive witnesses cover a scan reset that allows a retry, a reset failure in
`finish_operation` that poisons, and a `NotFound` read that allows a retry.
### Distributed FFT refinements

`Algorithm.DistributedFftRoute` follows `build_route_ordered`. Each stage
replaces the decomposed slot of its axis with the previous axis, and moves the
axis to the front of the permutation when requested. A transition is the
identity, a local transpose on the same box or an exact `DecompChange`, and
the last two reuse the existing transpose refinements. `planRoute_exact` fixes
the axis order: same-type axes ascend, R2C runs the real axis first and then
the ascending transverse axes, and C2R runs the descending transverse axes and
then the real axis. For R2C the only real-data redistribution is the first
transition. For C2R the real output copies the last complex layout.
`stageFold_line_exact` ties the folded line to the stage axis's memory
position. `executeRoute_refines_distributedFft` shows that running one 1-D
transform per route axis, in reverse for the inverse, equals
`globalTransform` for every transform family.

Limits: values are logical fields, and no kernel runs over the fold. Each
stage uses the Spec 1-D operator with its own scale, which follows the
`stage_options` comment rather than the tenferro source. `ValidRoute` is
covered only through `StageOrder` and per-stage locality, and the storage form
of `DistributedFftPreservesGlobal` is not proved. The choice of the free axis
is pinned only by a concrete witness.

`Algorithm.SpectrumValidation` counts each owned constrained endpoint once
per transverse coordinate and batch in each of the MAX and SUM passes, at its
exact offset. The reduction runs `2 * ceil(B / 1024) + 1` collectives on every
rank, including a rank with an empty shard. Acceptance matches
`SpectrumAccepted` for the reduced plane statistics, and a non-finite
tolerance rejects whenever a batch exists. `rankWalks_cover_plane` shows that
the reduced statistics are those of the whole endpoint plane when the ranks'
owned points partition it, and `rankWalks_boundaryStatistics` connects them to
`BoundaryStatistics`. The partition and the placement of values in each rank's
buffer are hypotheses; the partition is derived only for a split of the
reduced axis. Values are exact reals with explicit finite flags, so IEEE
rounding, overflow of scaled sums and Rust's zero-scale guard are not modeled.
Per-rank error variants of `check_spectrum` are not modeled.

`Algorithm.FftCollectionProtocol` connects the five-word header to
`Preflight.agreeHeader_complement_iff` and proves that the packed operation
word, collection counts and descriptor fix what the ranks compare. Its
standalone bridge maps `RankCall.standaloneHeader` and the wire operation word
to `StandaloneHeader`, then maps header and chunked descriptor failures to
`standaloneEntryError` (and connects `fusedDescriptorAndPreflight` over actual
`RankCall.desc.words` to `(Job.withEntry j calls).invoke` in
`fusedDescriptorAndPreflight_eq_withEntry_invoke`). `standaloneEntryAt_fixes_run` proves that agreed
single-call words pin every rank's run when the encoded lengths fit in `u64`.
`Job.withEntry`, `Reply.toStandalone` and `Reply.postStates` connect entry
acceptance and rejection to `CheckedStandaloneCall`. Under its single-call,
well-formedness and `u64` length-bound hypotheses,
`invoke_withEntry_checkedStandaloneCall` establishes that contract whether or
not entry succeeds, assuming allowed structural inputs and usable workspaces. A single run satisfies `RunContract` on every rank with
one shared outcome. A stage error still commits that stage's layout
on every rank, a stage fault never yields success, a deferred local error is
reported before the C2R verdict, and an agreed transition error takes priority
over a deferred one. While a call is in flight the caller sees the old carrier,
and the final state is published once. The collection machine refines
`collectionSystem` with the exact per-rank error labels. Under weak fairness it
completes or aborts.

Limits of the protocol model:
- Collectives run in lock step, and each call's faults are inputs fixed when
  the call begins. Progress therefore shows that no gate blocks in the model,
  not that MPI delivers.
- The route is one committing stage, then transition and stage pairs, then
  the C2R check and the final write. For same-type and R2C runs with
  `transitions > 0`, `Job.directFinal` is a route-level property of the
  concrete plan (not inferred from `Run.method` alone): when `true`, the final
  transition is `Gate.transition true` (`run_transition_into`, covering any
  non-overlapped-P2P final transition—`Identity`, `Local`, `AllToAllv`, or
  non-overlapped `PointToPoint`—and reverse non-`Identity`
  `initial_transition.backward`). A succeeding `Gate.transition true` writes
  `dst` on every rank even when an earlier stage recorded a deferred error
  (`directFinalTransition_writes_dst_after_stage_fault`), whereas a pre-write
  transition failure (`f.transition p = some codes`, such as descriptor,
  preflight, or P2P reservation failure) preserves `a.written`
  (`directFinalTransition_failure_preserves_written`). For C2R runs, every
  transition before `Gate.check` is `Gate.transition false`, so
  `InvalidSpectrum` preserves `dst`; any staged C2R real tail after
  `check_spectrum` agrees is folded into the final post-check write. The staged
  R2C path's second committing stage and `copy_into` are folded in. Layouts are
  gate indices.
- The local preflight follows Rust's order for every check a public call can
  fail, and a failed descriptor agreement (`Job.descriptorAgreed = false`) is
  reported before them, as in `begin_run` (#371). `DescriptorAgrees` is
  word-list equality, bridged to `agree_descriptor_chunks`'s 64-word
  complemented-MAX chunks (`descriptorAgrees_iff_pairedChunks`) and
  `agree_execution_descriptor_and_preflight`'s fused tail+preflight MAX
  (`fusedDescriptorAndPreflight_spec` via `Preflight.tail_shape` and
  `fusedDescriptorAndPreflight_eq_withEntry_invoke` on `RankCall.desc.words`,
  which covers standalone calls with `collection = false`, `static = false`,
  and a non-empty descriptor, deriving `validateAgreed` from agreed `planWords`
  and descriptor words). The C2R verdict is an agreed input that
  `SpectrumValidation` justifies separately.
- `RunContract` remains per rank and retains its original
  `descriptorReady = false` over-approximation. `CheckedStandaloneRun` adds the
  standalone multi-rank contract. It pins each local preflight error, reports
  `otherPreflight` on peers without a local error, and rejects structural inputs
  outside `none` and `otherPreflight`. `CheckedStandaloneCall` requires an
  injective operation encoding and, when entry succeeds, consistent single-call
  headers. The protocol
  bridge proves these conditions for well-formed single calls with `u64`-bounded
  encoded lengths. Plain `Job.invoke` carries one run, so it assumes rank
  agreement. `Job.withEntry` uses rank 0's run even when entry fails; its
  rank-wise agreement is proved only when `standaloneEntryAt calls = none`.
  The static in-place type gate still takes precedence.
- Execution-path descriptor agreement (`agree_execution_descriptor_ref` and
  `agree_execution_descriptor_and_preflight`) uses stack-allocated 64-word
  complemented-MAX chunks with zero heap allocation, so `PreparationFailed`
  allocation failure is unreachable during execution.
- Because collection entry already agreed the plan header and descriptor chunks
  and `begin_run` performs no heap allocation, `Setup.job` derives
  `descriptorAgreed` from `specDescriptor s.calls = .agreed` (proved `true` from
  `entryError = none` in `executing_descriptorAgreed`), so a collection member's
  inner `begin_run` never rejects (`executing_invoke_not_rejected`).
- An out-of-place local panic outside an overlapped transition is not a panic
  source. The Spec leaves `dst` unconstrained after an out-of-place stage error.
  `Model.walk` models pre-write transition failures as preserving `written` and
  succeeding `Gate.transition true` (`run_transition_into`) steps as setting
  `written = true` on every rank (mid-transfer transport errors after partial
  destination writes are not separately modeled).
- Reusing a poisoned workspace in place is the caller obligation `Obliged`.
  Timing reports and peer behaviour after `abort(86)` are not modeled.

`ProtocolClaims.Fft` restates the word lemmas, the single-run contract and
ordering theorems, the collection refinement, the safety and progress bundle,
and the ten mutations: execution before every preflight, skipped inner
agreement (single run and collection), a generic member callback without
agreement, recovery after a panic, the wrong variant for a descriptor
mismatch, an early carrier commit, an invalid spectrum that publishes the
destination, reuse of an unusable workspace, a failure that changes later
members, and omitting the descriptor-word check in the fused standalone
tail+preflight MAX (`m_fused_without_descriptor_check`). Each runs from
a reachable state and the specification rejects the result. The witness
`w_collection_member_descriptor_infallible` reaches member 1 after member 0
completes and proves that its allocation-free inner `begin_run` never rejects
and completes cleanly. `w_standalone_descriptor_preempts_resource` runs a
standalone call through `Job.withEntry` whose overlap, workspace owner and
carrier state all fail: with mismatched descriptors, it returns
`otherPreflight` under `RunContract`; with matching descriptors, it keeps
`unsupported`, `workspaceMismatch`, `invalidCarrierState`.
`invoke_descriptor_mismatch`, `invoke_descriptor_mismatch_contract` and
`invoke_agreed_rejection` fix the single call's rejection, and
`executing_invoke_not_rejected` pins the infallibility of a collection member's
inner descriptor check.

### Protocol proofs

[`Spec/Protocol.lean`](lean/PencilSpec/Spec/Protocol.lean) permits finite delays
and proves termination under weak fairness. If some state-changing step stays
available, the system must eventually take a state-changing step. The
[P2P](lean/PencilSpec/Spec/P2pTransposeContract.lean) and
[collective](lean/PencilSpec/Spec/CollectiveOperationContract.lean) safety contracts
do not assume a particular scheduler, peer order or MPI wire format.
[`Algorithm/P2pOverlap/`](lean/PencilSpec/Algorithm/P2pOverlap/) models any
positive rank count and directed peer graph. It checks receive and send order,
callback results, synchronous send completion and the final status reduction.
The proofs assume that callbacks terminate and transport is faithful.

[`ProtocolClaims.lean`](lean/PencilSpec/Algorithm/ProtocolClaims.lean) checks the
required theorem statements independently of their proofs. Both families retain
four execution witnesses and eleven contract-breaking traces in total. Lean
does not automatically search for new counterexamples as TLC did. The
[migration record](https://github.com/tensor4all/pencil-rs/blob/c63c5ac7eb864625d3f65a15e16e75f5bf0b1308/docs/worklogs/protocol-migration.md)
links to the last revision that compared the eight finite graphs.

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
| [`lean/PencilSpec/Impl/PreflightKernel.lean`](lean/PencilSpec/Impl/PreflightKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-array/src/preflight_kernel.rs`](../crates/pencil-array/src/preflight_kernel.rs) (`expand_for_max`, `split_min_max`), guarded by [`PreflightKernel.sha256`](lean/PencilSpec/Impl/PreflightKernel.sha256) |
| [`lean/PencilSpec/Impl/PreflightKernelRefinement.lean`](lean/PencilSpec/Impl/PreflightKernelRefinement.lean) | Exact `Ok` contents and unchanged-buffer `LengthMismatch` for both kernels, and `agree_header`'s expand, MAX, split path refining `Algorithm.Preflight` and `Spec.Collectives.CollectiveAgree` |
| [`lean/PencilSpec/Impl/ScalarCodeKernel.lean`](lean/PencilSpec/Impl/ScalarCodeKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-io/src/scalar_code_kernel.rs`](../crates/pencil-io/src/scalar_code_kernel.rs) (`scalar_width`); guarded by [`ScalarCodeKernel.sha256`](lean/PencilSpec/Impl/ScalarCodeKernel.sha256) |
| [`lean/PencilSpec/Impl/FormatKernel.lean`](lean/PencilSpec/Impl/FormatKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-io/src/format_kernel.rs`](../crates/pencil-io/src/format_kernel.rs) (`element_count`, `element_count_u64_two`, `valid_shape`, `is_permutation`, `retired_scalar_width`); guarded by [`FormatKernel.sha256`](lean/PencilSpec/Impl/FormatKernel.sha256) |
| [`lean/PencilSpec/Impl/IndexDecodeKernel.lean`](lean/PencilSpec/Impl/IndexDecodeKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-io/src/index_decode_kernel.rs`](../crates/pencil-io/src/index_decode_kernel.rs) (`set_indices_column_major`); guarded by [`IndexDecodeKernel.sha256`](lean/PencilSpec/Impl/IndexDecodeKernel.sha256) |
| [`lean/PencilSpec/Impl/FormatKernelRefinement.lean`](lean/PencilSpec/Impl/FormatKernelRefinement.lean) | Panic-freedom on 32- and 64-bit `usize`, exact `Ok`/`Err` results and slice post-states, and refinement of the three `pencil-io` kernels into `Algorithm.IoFormat` (`elementCountImpl`, `isPermutationImpl`, `supported`/`retired`), `Algorithm.ArrayLayout.colMajorDecode`, and `Spec.IoPersistence` (`ZeroFirstCheckedProductSpec`, `PublicScalarCodes`); `scalar_tables_refine_catalog_contract` computes catalog outcomes from the extracted `scalar_width` and `retired_scalar_width` results |
| [`lean/PencilSpec/Impl/LayoutKernel.lean`](lean/PencilSpec/Impl/LayoutKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-array/src/layout_kernel.rs`](../crates/pencil-array/src/layout_kernel.rs) (`checked_product`, `column_major_offset`, `write_strides`, `validate_extents`, `broadcast_linear_index`, `advance_memory_indices`); guarded against drift by [`LayoutKernel.sha256`](lean/PencilSpec/Impl/LayoutKernel.sha256) |
| [`lean/PencilSpec/Impl/LayoutKernelRefinement.lean`](lean/PencilSpec/Impl/LayoutKernelRefinement.lean) | Panic-freedom, exact `Ok` values and `Err` variants, and mutable-slice post-states of the six layout kernels, refined into `Algorithm.ArrayLayout.colMajorOffset`, `Algorithm.ArrayOps` (`extraStrides`, `validateExtents`, `broadcastLinearRust`, `advanceMemoryIndices`) and the zero-stride `Algorithm.RegionWalk.advanceOuter`; `checked_product_refines_array_construction` connects zero-first products to `Spec.ArrayConstruction.validateExtraShape` |
| [`lean/PencilSpec/Impl/FftRouteKernel.lean`](lean/PencilSpec/Impl/FftRouteKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-fft/src/route_kernel.rs`](../crates/pencil-fft/src/route_kernel.rs) (axis resolution, `half_spectrum_len`, `operation_word`, `move_to_front_perm`, `route_step_decomp`, `fold_dims`/`fold_strides`/`fold_len`, endpoint chunks, `parse_boundary_endpoint_layout`, `assign_r2r_kind_indices`, `assign_dht_axes`); guarded by [`FftRouteKernel.sha256`](lean/PencilSpec/Impl/FftRouteKernel.sha256) |
| [`lean/PencilSpec/Impl/FftRouteKernelRefinement.lean`](lean/PencilSpec/Impl/FftRouteKernelRefinement.lean) | Panic-freedom on 32- and 64-bit `usize`, exact `Ok`/`Err` results and slice post-states, and refinement into `Spec.FftApi` (`resolveAxis`, `resolveAxes`, `halfSpectrumLen`), `Algorithm.DistributedFftRoute` (`moveToFrontPerm`, `routeStep`, `foldDims`), `Algorithm.SpectrumValidation` (`parseBoundaryEndpointLayout`, `chunkBatches`), `Algorithm.R2rRequest` (`r2rRequestValidate`, `dhtRequestValidate`, `checkedFoldLen`), `Algorithm.Preflight.chunkCount` and `Algorithm.FftCollectionProtocol.Model.operationWord` |
| [`lean/PencilSpec/Impl/SchemaKernel.lean`](lean/PencilSpec/Impl/SchemaKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-io/src/schema_kernel.rs`](../crates/pencil-io/src/schema_kernel.rs) (`commit_state`, `rank_in_range`, `combined_rank_in_range`, `same_extents`, `check_writer_grid`, `native_axis_slot`); guarded by [`SchemaKernel.sha256`](lean/PencilSpec/Impl/SchemaKernel.sha256) |
| [`lean/PencilSpec/Impl/SchemaKernelRefinement.lean`](lean/PencilSpec/Impl/SchemaKernelRefinement.lean) | Panic-freedom on 32- and 64-bit `usize` and exact results of the six schema kernels: the commit-marker partition against `Spec.IoPersistence.CommitContract`, the combined rank bound, extent equality, the MPI v1 `Overflow`/`Invalid` and HDF5 writer-grid rules (`Algorithm.IoFormat.checkedPrefix`, `Spec.IoPersistence.ZeroFirstCheckedProductSpec`), and the reversed logical-axis bijection behind `Algorithm.IoFormat.mpiSubarrayDims` and HDF5 dataspaces |
| [`lean/PencilSpec/Impl/TransposeKernel.lean`](lean/PencilSpec/Impl/TransposeKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-array/src/transpose_kernel.rs`](../crates/pencil-array/src/transpose_kernel.rs) (`validate_axes`, `invert_permutation`, `validate_decomposition_rank`, `complete_axes`, `single_changed_axis`, `intersect_ranges`, `region_spatial_len`, `peer_scaled`, `checked_mpi_count`, `checked_partition_count`, `plan_descriptor_len`, `validate_region_offsets`, `build_region_walk`, `advance_region_outer`, `local_transpose_offsets`, `build_fused_transpose_plan`); guarded against drift by [`TransposeKernel.sha256`](lean/PencilSpec/Impl/TransposeKernel.sha256) |
| [`lean/PencilSpec/Impl/TransposeKernelRefinement.lean`](lean/PencilSpec/Impl/TransposeKernelRefinement.lean) | Panic-freedom, exact `Ok` values and `Err` variants, and mutable-slice post-states of the transpose kernels, refined into permutation bijectivity, `Algorithm.TransposeDistributed.Region` (`inter`, `size`), `Spec.IoPersistence.ZeroFirstCheckedProductSpec`, `Algorithm.RegionWalk` (`regionWalk`, `advanceOuter`, `Preflight`) and `Algorithm.Transpose` (`Layout.off`, `localIndex`, and `build_fused_transpose_plan` into `fuseAxes`, `fusedSrcUnitAxis`, `dst_strides[0] = 1`, `src_unit_axis.isSome`, and `fusedOffsetPairs`); count and partition checks bridge to `Spec.Transpose.scaledSegmentValid` and `prefixConsistent_implies_partition_bounds`. `regionLenMatches` and `regionOffsetsValid` use `Aeneas.Std.Result.match`. Constructed-peer checks assume rank, coordinate and prefix metadata plus successful per-region length and offset checks. They derive workspace totals from initialized storage lengths and link each segment's count and displacement fields to `peer_scaled` at the shared batch. They do not prove `build_peer_metadata` or that its regions came from the high-level `intersect_ranges` calls. Other bridges cover stored-length mismatch, batch-zero out-of-box behavior, permutation inversion, decomposition rank and axis completion, and the exact first axis error from `Spec.ArrayConstruction.firstAxisError` |
| [`lean/PencilSpec/Impl/SpatialRemapKernel.lean`](lean/PencilSpec/Impl/SpatialRemapKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-array/src/spatial_remap_kernel.rs`](../crates/pencil-array/src/spatial_remap_kernel.rs) (`sign_word`, `decode_local_logical`, `decode_global_coordinate`, `local_source_offset`, `prefix_displacements`, `validate_partition_layout`, `validate_payload_layout`, `fill_scaled_payload_layout`); guarded against drift by [`SpatialRemapKernel.sha256`](lean/PencilSpec/Impl/SpatialRemapKernel.sha256) |
| [`lean/PencilSpec/Impl/SpatialRemapKernelRefinement.lean`](lean/PencilSpec/Impl/SpatialRemapKernelRefinement.lean) | Panic-freedom on 32- and 64-bit `usize`, exact `Ok` values, `Err` variants and mutable-slice post-states of the spatial remap kernels, refined into `Algorithm.ArrayLayout` (`colMajorDecode`, `colMajorOffset`), `Algorithm.Transpose.Layout.off` and `Algorithm.SpatialRemap.SpatialRemapRouting.ValidPartition` for the request and scaled payload partitions |
| [`lean/PencilSpec/Impl/MpiProtocolKernel.lean`](lean/PencilSpec/Impl/MpiProtocolKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-io/src/mpi_protocol_kernel.rs`](../crates/pencil-io/src/mpi_protocol_kernel.rs) (little-endian `u64` codecs, named MPI report and container headers, MPI v1 prefix, length, tail and subarray-limit checks, named record layout, header parse and acceptance, collection global payload limits, chunked MPI prefix, header and rank words, header geometry and rank step, raw MPI payload bounds, file size, component width and big-endian swap, MPI-IO options descriptor size and hint rules, named key structure, catalog entry lengths and failure status decoding); guarded by [`MpiProtocolKernel.sha256`](lean/PencilSpec/Impl/MpiProtocolKernel.sha256) |
| [`lean/PencilSpec/Impl/MpiProtocolKernelRefinement.lean`](lean/PencilSpec/Impl/MpiProtocolKernelRefinement.lean) | Panic-freedom on 32- and 64-bit `usize` and exact results of the MPI protocol kernel: `u64` and report round trips, the named container header, the MPI v1 header checks against `Spec.IoPersistence.MpiFileContract`, the subarray limits as the guards of `Algorithm.IoFormat.buildMpiLayout`, the named record rules against `Algorithm.IoSession.NamedScan` (`recordLayout`, `validHeader`, the `scanRoot_terminates` progress bound, and `checkRecord`/`acceptRecord` on 64-bit `usize`; the exact 32-bit behaviour is in `check_named_record_spec`) with the scalar bridge to `FormatKernelRefinement.scalar_tables_refines_public`, and the collection payload limits over `Algorithm.IoFormat.checkedPrefix` |
| [`lean/PencilSpec/Impl/ArrayControlKernel.lean`](lean/PencilSpec/Impl/ArrayControlKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-array/src/array_control_kernel.rs`](../crates/pencil-array/src/array_control_kernel.rs) (topology grid, coordinate and axis validation, non-finite flag merge and sum resolution); guarded by [`ArrayControlKernel.sha256`](lean/PencilSpec/Impl/ArrayControlKernel.sha256) |
| [`lean/PencilSpec/Impl/ArrayControlKernelRefinement.lean`](lean/PencilSpec/Impl/ArrayControlKernelRefinement.lean) | Panic-freedom on 32- and 64-bit `usize`, exact results and unchanged output slices on every error, `validate_grid`'s exact error projection and precedence composed with `LayoutKernel.checked_product`, and `validate_rank_coords`' exact length, coordinate and count errors in per-axis order; `validate_subcomm_axis` is exact for errors and success at every signed subcommunicator size. The flag merge refines `ArrayOps.NonFiniteFlags`/`reduceFlags`, and the sum outcome refines `Algorithm.FloatCollectives.sumComponentResolve` |
| [`lean/PencilSpec/Impl/ChunkedRawRefinement.lean`](lean/PencilSpec/Impl/ChunkedRawRefinement.lean) | Panic-freedom on 32- and 64-bit `usize` and exact results of the chunked and raw MPI functions of the MPI protocol kernel: the `PNCHUNK4` prefix, header and rank words with the retired-scalar precedence of `chunked.rs::parse`, the header geometry against `Algorithm.IoChunkedRaw.chunkedHeaderBytes` and `chunked_offsets_disjoint_and_cover`, the rank step, the raw payload bounds with their exact error priority, the file size and component width checks composed into `Spec.IoPersistence.RawReadContract`, and the big-endian swap against `Algorithm.IoChunkedRaw.reverseChunks` (errors leave the bytes unchanged) |
| [`lean/PencilSpec/Impl/SerialLayoutKernel.lean`](lean/PencilSpec/Impl/SerialLayoutKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-io/src/serial_layout_kernel.rs`](../crates/pencil-io/src/serial_layout_kernel.rs) (serial HDF5 rank bounds, combined element count, slice length and payload bytes); guarded by [`SerialLayoutKernel.sha256`](lean/PencilSpec/Impl/SerialLayoutKernel.sha256) |
| [`lean/PencilSpec/Impl/Hdf5ControlKernel.lean`](lean/PencilSpec/Impl/Hdf5ControlKernel.lean) | Verbatim Aeneas extraction of [`crates/pencil-io/src/hdf5_control_kernel.rs`](../crates/pencil-io/src/hdf5_control_kernel.rs) (HDF5 chunk and filter acceptance, control words, session path bytes); guarded by [`Hdf5ControlKernel.sha256`](lean/PencilSpec/Impl/Hdf5ControlKernel.sha256) |
| [`lean/PencilSpec/Impl/IoControlsRefinement.lean`](lean/PencilSpec/Impl/IoControlsRefinement.lean) | Panic-freedom on 32- and 64-bit `usize` and exact results of the serial layout and HDF5 control kernels and the options, key, catalog and status functions of the MPI protocol kernel: `serial_hdf5.rs::layout`'s checks composed with `FormatKernel.element_count` into `Algorithm.IoControls.serialHdf5Layout`, `hdf5ControlsValid` and its control words (unchanged output on `OutputTooSmall`, injective at positive rank), session paths against `Spec.IoSession.ValidPath` on UTF-8, the descriptor size fold into the options pre-agreement size gate, strictly ordered hints, the named key wrapper against `NamedScan.validName`, the catalog length fold against `NamedScan.encodeCatalog` with the separate `usize` host bound, and status decoding against `decodeNamedStatus`, with the exported status words as `encodeNamedStatus` of their tags |

## Trust Boundaries and Unverified Assumptions

The formal proofs verify mathematical contracts, protocol models, and the
Aeneas-extracted kernels registered in `spec/lean/aeneas_kernels.tsv`.
The following remain outside the formal proof boundary:

- **Rust-to-Lean correspondence**: `crates/pencil-array/src/scalar_kernel.rs`
  (`partition_range_bounds`, `rem_euclid_pos`, `affine_coordinate_axis`,
  `partition_owner`) is mechanically extracted by Charon and Aeneas into
  `PencilSpec.Impl.ScalarKernel` and proven equivalent to `Algorithm/` and
  `Spec/` in `PencilSpec.Impl.ScalarKernelRefinement` (drift is caught by
  `ScalarKernel.sha256` in `check_aeneas_manifests.sh`).
  `crates/pencil-array/src/layout_kernel.rs` is extracted the same way into
  `PencilSpec.Impl.LayoutKernel` and refined in
  `PencilSpec.Impl.LayoutKernelRefinement` (`LayoutKernel.sha256`); the
  wrappers in `checked.rs`, `geometry.rs`, `pointwise.rs`, `grid.rs` and
  `collectives.rs` that map its errors are reviewed, not proven.
  `crates/pencil-array/src/transpose_kernel.rs` is extracted into
  `PencilSpec.Impl.TransposeKernel` and refined in
  `PencilSpec.Impl.TransposeKernelRefinement` (`TransposeKernel.sha256`); the
  wrappers in `axis.rs`, `decomposition.rs`, `transpose.rs` and
  `local_transpose.rs` that convert ranges, map kernel errors, and execute the
  copy loops (`FusedPlan::copy`, `copy_leading_contiguous`,
  `copy_tiled_general`, `copy_2d_oblivious_clone`) are reviewed, not proven. `crates/pencil-array/src/spatial_remap_kernel.rs` is extracted
  into `PencilSpec.Impl.SpatialRemapKernel` and refined in
  `PencilSpec.Impl.SpatialRemapKernelRefinement` (`SpatialRemapKernel.sha256`);
  the `spatial_remap.rs` wrappers that build its slices from `Pencil`, map its
  errors and allocate the count buffers are reviewed, not proven. CI checks manifests,
  Aeneas banners and workflow paths; it does not re-run Charon or Aeneas, so
  extraction authenticity rests on review of `aeneas_kernels.tsv` and a local
  `./spec/lean/extract_aeneas.sh --check` with the pinned toolchain.
  `crates/pencil-array/src/preflight_kernel.rs` (`expand_for_max`,
  `split_min_max`) is extracted the same way into `PencilSpec.Impl.PreflightKernel`
  and refined in `PencilSpec.Impl.PreflightKernelRefinement`; `agree_header`'s
  MPI all-reduce stays outside, modeled as an elementwise MAX. `Spec.ArrayConstruction`
  covers constructor and query validation order, while its Impl bridges prove selected
  kernel behaviors, including error paths and projections. Rust wrappers and native MPI calls remain
  reviewed, not fully refined. Remaining Rust modules in `crates/pencil-array` and
  `crates/pencil-fft` (packed exchanges, preflight/collectives, and FFT orchestration)
  remain hand-modeled in `Algorithm/` and verified by review and tests.
- **`pencil-io` format kernels**: `scalar_code_kernel.rs`, `format_kernel.rs` and
  `index_decode_kernel.rs` are extracted the same way and refined in
  `PencilSpec.Impl.FormatKernelRefinement`; `schema_kernel.rs` (commit marker,
  rank bounds, extents, writer grid, reversed axes) is refined in
  `PencilSpec.Impl.SchemaKernelRefinement`; `mpi_protocol_kernel.rs` (wire words,
  MPI v1 and named MPI headers, named record acceptance, MPI subarray and
  collection limits) is refined in `PencilSpec.Impl.MpiProtocolKernelRefinement`,
  and its chunked and raw MPI checks in `PencilSpec.Impl.ChunkedRawRefinement`.
  `serial_layout_kernel.rs`, `hdf5_control_kernel.rs` and the options, key,
  catalog and status functions of `mpi_protocol_kernel.rs` are refined in
  `PencilSpec.Impl.IoControlsRefinement`. The `element_count` calls and the zero
  short-circuit of `serial_hdf5.rs::layout`, the options and catalog loops, and
  the UTF-8 check of `valid_name_bytes` stay in the wrappers and are transcribed
  in that module.
  The chunked rank loop, the communicator's Cartesian layout comparison and the
  `partition_range` calls stay in `chunked.rs`.
  The `pencil-io` wrappers that map
  kernel errors to `IoError`, and the MPI and HDF5 calls around them, remain
  covered by review and tests.
- **`pencil-array` control kernel**: `array_control_kernel.rs` is extracted the
  same way and refined in `PencilSpec.Impl.ArrayControlKernelRefinement`. The
  topology-grid, rank-coordinate and subcommunicator-axis behavior, including
  errors and precedence, now has bridges to `Spec.ArrayConstruction`. `MpiTopology::new`'s collective checks are
  modeled through the pre-FFI process-grid agreement. `MPI_Dims_create`,
  `MPI_Comm_dup`, `MPI_Cart_create`, post-FFI sanity checks, and the MPI reductions
  themselves remain outside the proofs.
- **`pencil-fft` route kernel**: `route_kernel.rs` is extracted the same way and
  refined in `PencilSpec.Impl.FftRouteKernelRefinement`. The wrappers in
  `distributed.rs` and `distributed/unified*.rs` that map kernel errors, the
  route's `Pencil` reconfiguration, and `agree_header` remain covered by review
  and tests.
  `Algorithm.R2rRequest.checkedLogicalDftLen` restates `tenferro-fft@094f1b9b`'s
  `checked_logical_dft_len` by hand; it is not extracted.
- **Charon and Aeneas translation soundness**: `Impl/` proofs trust Charon's
  Rust MIR extraction and Aeneas's Lean 4 semantics (`Aeneas.Std`).
- **MPI runtime and transport**: The protocol proofs assume exact collective
  reductions and ordered, uncorrupted transfers. They do not cover MPI error
  returns, asynchronous runtime progress or rank crashes. The gather protocol
  uses a shared block count. `Algorithm.Collectives` checks layout counts separately.
- **Floating-point arithmetic**: Lean FFT/R2R/DHT proofs are over exact `ℝ`/`ℂ`;
  they do not cover IEEE-754 rounding, NaNs, or signed zeros. The Rust direct-sum
  and native FFTW test suites check numerical results within finite-precision
  tolerances.
- **OS, memory allocator, and panic unwinding**: Rust allocator failures beyond
  modeled `try_reserve` gates, FFI safety, and arbitrary panic rollback after a
  user callback has mutated destination buffers are outside these models.

## Verification

Lean 4 (uses `leanprover/lean4:v4.36.0`, `mathlib v4.36.0`, and pinned
`AeneasVerif/aeneas` Lean runtime without needing Charon or Aeneas binaries in
CI; validates the Aeneas kernel registry `aeneas_kernels.tsv`, runs
`check_aeneas_manifests.sh` (see below), runs
comment-aware `audit_layers.py`, builds `PencilSpec` failing on any `sorry`
warning, runs isolated layer, namespace, discriminant-instance, manifest,
protocol and `sorry` audit cases in `test_layer_audit.sh`, runs two-sided `Spec`-only
witnesses and counterexamples in `test_spec_soundness.sh`, and audits every
declaration namespace, source-range provenance, `moduleData` import edge, and
axiom against `{propext, Classical.choice, Quot.sound}`):

```sh
cd spec/lean
lake exe cache get
./verify_lean.sh
```

### Aeneas kernel registry

[`lean/aeneas_kernels.tsv`](lean/aeneas_kernels.tsv) lists every extracted
kernel, one `crate_name<TAB>rust_rel` line each, for example
`scalar_kernel<TAB>crates/pencil-array/src/scalar_kernel.rs`. `crate_name`
matches `^[a-z][a-z0-9_]*$` and `rust_rel` is a `crates/.../*.rs` path. The
Lean names follow Aeneas's file-name rule: drop each `_` and uppercase the
first character and each character after a `_` run, so `scalar_kernel` gives
`lean_module` `ScalarKernel`, `PencilSpec/Impl/ScalarKernel.lean`, namespace
`PencilSpec.Impl.ScalarKernel` and manifest `PencilSpec/Impl/ScalarKernel.sha256`.
[`lean/aeneas_registry.py`](lean/aeneas_registry.py) is the one parser for the
registry. It rejects duplicate `crate_name`, `rust_rel` or `lean_module`,
blank lines, CR characters and non-UTF-8 input.

`./spec/lean/check_aeneas_manifests.sh` needs no Lean toolchain and runs in the
required `rust` CI job and in `verify_lean.sh`. It checks, in order, the
registry schema; that each manifest equals `sha256sum <rust_rel> <lean_rel>`;
that each registered `.lean` starts with the Aeneas banner and that every
bannered `.lean` and every `.sha256` under `PencilSpec/` is registered; and
that both `paths:` lists of `formal-spec.yml` contain each `rust_rel`.
`verify_lean.sh` gives the `@[discriminant]` instance exception only to the
registered modules and requires each one to be imported by `PencilSpec.lean`.
`SKIP_RUST_HASH_CHECK=1` skips the checker inside `verify_lean.sh` only. The
registry schema is still validated, and the `rust` CI job always runs the
checker.

To add a kernel, add its row, extend both `paths:` lists in
`formal-spec.yml`, import the module from `PencilSpec.lean`, and extract it.
Local regeneration and drift check (requires Charon `f981ec14` and Aeneas
`b89ab1eb` binaries from the pinned `AeneasVerif/aeneas` release; `--target`
limits the run to one registered `crate_name`):

```sh
./spec/lean/extract_aeneas.sh --aeneas-dir /path/to/aeneas
./spec/lean/extract_aeneas.sh --check --aeneas-dir /path/to/aeneas
./spec/lean/extract_aeneas.sh --check --target scalar_kernel --aeneas-dir /path/to/aeneas
```

CI runs `lean-proofs` in [`.github/workflows/formal-spec.yml`](../.github/workflows/formal-spec.yml)
on changes to `spec/**`, any registered `rust_rel`, or the workflow file
itself, plus manual dispatch. `lean-proofs-macos` runs `verify_lean.sh` on
macOS with the system bash 3.2 and BSD tools, so the scripts need neither GNU
userland nor bash 4. Where `sha256sum` is missing they use `shasum -a 256`.
