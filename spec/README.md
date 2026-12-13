# PencilSpec (Lean 4 + Mathlib & TLA+)

Standalone formal specifications, algebraic proofs, and finite-state protocol
models, decoupled from the Rust Cargo workspace.

## Modules

| Path | Covers |
|---|---|
| `PencilSpec/Spec.lean` | DFT, DHT, and 8 R2R (DCT/DST-I..IV) specs and inversion theorems |
| `PencilSpec/R2cNd.lean` | Hermitian symmetry, R2C/C2R inversion, N-D axis-separable DFT |
| `PencilSpec/ArrayLayout.lean` | `pencil-array` floor-rule partitioning, column-major offsets, route conservation |
| `PencilSpec/SpatialRemap.lean` | Affine remap, binary-search ownership, checked peer slots, and value preservation through both exchanges |
| `PencilSpec/Transpose.lean` | Local transpose value-level correctness (`LocalTransposePlan::execute_views`) |
| `PencilSpec/TransposeBuffer.lean` | Packed peer buffer slot bijection and disjoint segments |
| `PencilSpec/TransposeDistributed.lean` | Distributed transpose region agreement and unique destination writers |
| `PencilSpec/TransposeExchange.lean` | Flat send/exchange/unpack and `skip_self` value preservation |
| `PencilSpec/RegionWalk.lean` | Contiguous/strided loop cursor and lane-to-storage correspondence |
| `PencilSpec/Reductions/{Dht,R2r}ViaC2c.lean` | DHT and R2R reductions to C2C FFT |
| `PencilSpec/Preflight.lean` | Complemented MAX, fixed header and chunked descriptor agreement, and preflight flags |
| `PencilSpec/Collectives.lean` | `gather` metadata and unpack, checked signed sums, and partition invariance of ordered extrema and Boolean reductions |
| `tla/P2pOverlapProtocol.tla` | `pencil-array` preflight/reservation and P2P callback-overlap protocol (see [tla/README.md](tla/README.md)) |
| `tla/CollectiveProtocol.tla` | Collective phase agreement, remap exchanges, gather rendezvous, and recovery from mismatched API headers |

## Verification

Lean 4 (builds `PencilSpec`, checks all `.lean` files are imported, and audits
axioms against `{propext, Classical.choice, Quot.sound}`):

```sh
lake exe cache get
./verify_lean.sh
```

TLA+ (requires Java and `tla2tools.jar`):

```sh
./tla/verify_tla.sh /path/to/tla2tools.jar
```

CI runs both in [`.github/workflows/formal-spec.yml`](../.github/workflows/formal-spec.yml)
on changes to `spec/**` or manual dispatch.
