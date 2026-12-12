# Retire the old Fourier plans (E1, #236)

`MpiFftPlan` now owns distributed Fourier execution. Local Fourier callers use
`tenferro-fft` directly. The old packed real buffers, mixed transforms, and
per-axis Fourier signs have no compatibility layer. See the
[migration notes](../../crates/pencil-fft/README.md#compatibility-notes).

`R2rPlan` and `DhtPlan` still need local kernels, checked routes, transpose
workspaces, and the native `pencil-fftw` provider. They retain their state
transitions, operation words, and collection protocol. A partial strided batch
now reaches the plan through `LocalR2rError::NonIntegralBatch`, not an error
from a deleted complex plan. Native R2R and DHT on the unified plan remain
unsupported until E2.

The real boundary check moved to `distributed/unified/spectrum.rs`. It keeps
three bounded workspace buffers and reduces every chunk before rejecting an
invalid spectrum. The removal adds no full-array staging copy. Direct DFTs and
explicit route checks now replace comparisons against old plans. The Julia
checker runs the two FFTW wrappers in separate MPI processes. It parses the
historical mixed, identity C2C, and signed-axis fixtures but does not count
them as executions.

## Verification

On Linux x86-64 with Rust 1.100.1, Open MPI 5.0.10, and FFTW 3.3.10, the
[FFT verification matrix](../../README.md#verification) passed at 1, 4, and 6
ranks, including the no-allocation checks. Both collection panic cases exited
through MPI abort with status 86 and the expected markers at all three sizes.
`PENCIL_FFT_BACKEND=fftw tools/fftw-reference/check.sh` passed with Julia
1.12.6 and FFTW.jl 1.10.0. It checked 72 fixtures in 472 transport runs per
rank count and rejected the eight corrupted numerical inputs. The Rust 1.96.0
all-target checks passed. No timing or peak-memory comparison was rerun.

## Benchmark handoff

The [E0 non-timing comparison](https://github.com/tensor4all/pencil-benchmark/pull/8#issuecomment-7622680960)
applies to the E0 tree, not to a new benchmark run. [#276](https://github.com/tensor4all/pencil-rs/issues/276)
keeps the local `INCONCLUSIVE` and distributed `FAIL` verdicts. The
`pencil-benchmark` driver at `6c94014` still imports the removed local and mixed
plans. Its local Fourier cases need a direct tenferro path before a new pair.
Keep the T0 build on the historical API and revalidate the revision-bound
memory calibration for the new candidate.

For an E1 candidate, the additional `gate_waivers.yaml` entry below covers
only the [six retired mixed families](https://github.com/tensor4all/pencil-rs/issues/236#issuecomment-7582116529).
It matches 144 of the 624 declared distributed cells and no other cells. It
does not change any recorded run or the separate E2 native R2R/DHT exclusions.

```yaml
allow_newly_skipped:
  - '^dist-3d/dist_mixed_(c2c_r2r(_inplace)?|r2c_r2r)_(a2a|p2p)/(f32|f64)//(32/32/32|64/64/64)/1/(rustfft|fftw)/(1|4|6)$'
```
