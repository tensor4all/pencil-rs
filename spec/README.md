# PencilSpec (Lean 4 + Mathlib)

Standalone formal specification and algebraic conformance proofs, independent
of the Rust Cargo workspace.

## Structure

- `PencilSpec/Spec.lean`: implementation-independent mathematical specification
  (FFTW conventions for DFT, DHT, and the 8 R2R transforms DCT-I..IV / DST-I..IV,
  valid lengths, paired backward kinds, normalization factors, real/imaginary
  component independence, DHT self-inversion `dht_involutive`, and R2R paired
  inversion `r2rReal_backward_forward` / `r2r_backward_forward`).
- `PencilSpec/Reductions/DhtViaC2c.lean`: proves single-FFT even/odd mirror
  extraction matches `PencilSpec.dht`.
- `PencilSpec/Reductions/R2rViaC2c.lean`: proves symmetric/antisymmetric
  embedding + forward DFT matches `PencilSpec.r2r` for all 8 kinds, with
  pairwise-disjoint in-bounds writes and in-bounds output reads.

## Verification

```sh
lake exe cache get
lake build
```
