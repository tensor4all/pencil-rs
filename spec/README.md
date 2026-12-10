# PencilSpec (Lean 4 + Mathlib & TLA+)

Standalone formal specifications, algebraic proofs, and finite-state protocol
models, independent of the Rust Cargo workspace.

## Structure

### Lean 4 (`PencilSpec/`)

- `PencilSpec/Spec.lean`: implementation-independent mathematical specification
  (FFTW conventions for DFT, DHT, and the 8 R2R transforms DCT-I..IV / DST-I..IV,
  valid lengths, paired backward kinds, normalization factors, real/imaginary
  component independence, DHT self-inversion `dht_involutive`, and R2R paired
  inversion `r2rReal_backward_forward` / `r2r_backward_forward`).
- `PencilSpec/R2cNd.lean`: real-input Hermitian half-spectrum symmetry
  (`dft_real_hermitian`, `dft_real_dc_im_zero`, `dft_real_nyquist_im_zero`),
  exact R2C/C2R round-trip inversion (`c2r_r2c`), and N-D axis-separable DFT
  theorems (`applyAxis_eq_tensor_2d`, `applyAxis_comm`,
  `applyAxis_backward_forward`, `applyAxis_list_backward_forward`).
- `PencilSpec/ArrayLayout.lean`: `pencil-array` floor-rule partitioning
  (`partition_unique_owner`, `partition_sum_lengths`), column-major offset
  bijection (`colMajorDecode_offset`, `colMajorOffset_decode`), and transpose
  interval-intersection routing and conservation (`transpose_unique_route`,
  `transpose_send_sum`, `transpose_recv_sum`, `transpose_total_conservation`).
- `PencilSpec/Transpose.lean`: value-level correctness of the local transpose.
  A `Layout` is a box plus the axis permutation `AxisPermutation` builds, with
  `region_walk`'s stride, `logical_offsets`'s column-major offset, and
  `local_len`; the offset is a bijection from the in-box coordinates onto
  `0 ..< localLen` (`off_bijOn`). `LocalTransposePlan::execute_views` is modeled
  as its loop, whose destination map is a bijection on the written range
  (`localIndex_bijective`, every destination slot written exactly once) and
  whose value theorem is `localTranspose_value`.
- `PencilSpec/TransposeBuffer.lean`: the flat peer buffer of a packed exchange.
  `PeerSlot` is the triple a flat index encodes and `PeerSlot.index` is
  `displacement * extra + e * spatial_len + slot`, the `payload_offset` that
  `transfer_region_regions` reads and writes; the slots and the indices
  `0 ..< disp parts * extra` correspond exactly (`index_inj`,
  `index_bijective`), and a peer's block ends before the next one starts
  (`start_add_size_le_start`).
- `PencilSpec/TransposeDistributed.lean`: value-level correctness of the
  distributed transpose. `Pencil` is a rank distribution (global shape, process
  grid, injective spatial-axis decomposition, local permutation) with
  `local_ranges_for`'s `box` and the unique owner of a global coordinate
  (`owns_existsUnique`). Send and receive regions agree as identical rectangles
  (`sendRegion_eq_recvRegion`, theorem 2); the receive regions partition the
  destination box (`recvRegion_existsUnique`) and every destination storage slot
  has unique writer (`unpack_write_unique`), the peer segments are disjoint and
  inside the workspace on both sides (`sendSeg_disjoint`,
  `sendSeg_lt_sendLen`, `recvSeg_disjoint`, `recvSeg_lt_recvLen`) (theorem 3).
- `PencilSpec/TransposeExchange.lean`: theorem 4, through the real buffers. The
  pack is a flat send buffer (`sendBuffer`), the exchange copies the sender's
  slice for `c t` into the receiver's slice for that sender
  (`exchangedBuffer`, `exchangedBuffer_index`, with equal slice lengths from
  `recvSend_size`), and the unpack reads
  `receive displacement * extra + e * spatial_len + payload` (`unpackIndex`,
  which is `recvSegStart` on `recvDisp`; `unpackIndex_eq` says that index is the
  one the exchange wrote).
  `unpackSlot_value` chains the three, and `distributedTranspose_slot_value`
  states that each destination slot `e * localLen + off layoutD g` is written
  from the peer that holds `g` (`unpackSlot_writer`) with the source value at
  `e * localLen + off layoutS g` (`distributedTranspose_owner_value`). The
  `skip_self` path has its own model (`skipSelfAt`): the direct copy for this
  rank's own peer (`skipSelfAt_self`) and the unpack for the rest
  (`skipSelfAt_peer`), with `skipSelf_slot_value`, `skipSelf_written` and
  `selfCopySlot_not_unpacked` giving value preservation and exactly-once
  writes.
- `PencilSpec/RegionWalk.lean`: the loops behind theorem 4. `advanceOuter` is
  `advance_region` as a recursion over the outer axes and `Walk.cursorAt p` is
  the cursor of run `p`. One advance keeps the counters in range, steps their
  mixed-radix number by one and keeps `offset = start + Σ counter * stride`
  (`advanceOuter_spec`), so lane `i` of run `p` sits at
  `Layout.off (payloadCoord (p * runLen + i))` (`cursorAt_off`,
  `cursorAt_coord`). `copy_region_payload` in both directions
  (`payloadCopy_pack`, `payloadCopy_unpack`, `payloadCopy_unpack_swap`) and
  `copy_region_between` (`betweenCopy_eq`) read and write those positions in
  the contiguous and the strided form; each payload slot is one lane and
  distinct lanes write distinct storage (`slot_run`, `slot_inj`,
  `storage_inj`). With the trailing block and the segment starts of
  `transfer_region_regions`, the pack writes `PeerSlot.index` with `packValue`
  (`pack_loop`), the unpack reads `unpackIndex` and writes `dstSlot`
  (`unpack_loop`), and `copy_self_region_regions` reads `selfCopyValue`'s index
  and writes `dstSlot` (`self_loop`).
- `PencilSpec/Reductions/DhtViaC2c.lean`: proves single-FFT even/odd mirror
  extraction matches `PencilSpec.dht`.
- `PencilSpec/Reductions/R2rViaC2c.lean`: proves symmetric/antisymmetric
  embedding + forward DFT matches `PencilSpec.r2r` for all 8 kinds, with
  pairwise-disjoint in-bounds checks over the enumerated write-slot list
  (`writtenIndices`) and in-bounds output reads (`outputBin`).

### TLA+ (`tla/`)

- `tla/P2pOverlapProtocol.tla` and `tla/P2pOverlap3Ranks*.cfg`: finite-state
  model of `pencil-array`'s `agree_preflight_and_reservation`,
  `execute_point_to_point_exchange_core`, and
  `execute_point_to_point_exchange_callback` (collective preflight/reservation
  agreement, nonblocking P2P exchange with callback/send-wait overlap,
  synchronous rendezvous deadlock freedom, collective outcome agreement, and
  status precedence). See [`tla/README.md`](tla/README.md).

## Verification

Lean 4 (builds `PencilSpec`, checks that every `.lean` source file is imported,
and checks that every declaration in every `PencilSpec` module uses only
`propext`, `Classical.choice` and `Quot.sound`, which rejects `sorry`,
`native_decide` and custom axioms):

```sh
lake exe cache get
./verify_lean.sh
```

TLA+ (requires Java and `tla2tools.jar`):

```sh
./tla/verify_tla.sh /path/to/tla2tools.jar
```

CI runs both checks in `.github/workflows/formal-spec.yml` (`lean-proofs` and
`tla-models`) on changes to `spec/**` or the workflow file and on manual
dispatch.
