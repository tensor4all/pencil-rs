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
