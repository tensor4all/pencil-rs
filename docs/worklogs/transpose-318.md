# Transpose experiment #318

**ADOPT**. The primary and all controls met the gates. 0 of 84 arm observations exceeded the host limits. All timed cells passed the per-rank correctness checks.

For a 256³ complex-double array on a 4×4 grid, the changed-axis group has four peers. Each rank previously sent 4 MiB to itself per transpose. The new path still packs that data, but issues neither local request and reads it at the original send displacement. The total request-vector capacity and allocation count are unchanged. A two-rank `[3,5]` regression checks send offset 4 and receive offset 3 on rank 1, plus a three-batch case. It poisons the receive hole with a sentinel, counts actual posts, injects a reservation failure and verifies a successful retry.

The primary in-place case was faster in all seven pairs. The paired median reduction was 5.31%. The rank-0 unpack phase stayed near 15.3 ms and receive waits near 7.4 ms. The existing public timing fields do not isolate self posting, so the phase data cannot attribute every saved cycle to a specific MPI call. The separate view control had a paired ratio of 0.999. The 256³ FFTW control had overlapping ranges and five wins, so it does not independently establish an FFT speedup. Neither deferred predecessor was included.

## Paired results

Times are median [min, max] in microseconds per operation over seven rounds. The ratio is the median of paired candidate/baseline times. The primary case is row 0. A win requires paired time ratio median <= 0.97, >=6/7 wins; secondary medians <=1.05; no correctness, allocation or host gate failures. No performance conclusion overrides a failed correctness or noise check.

| ID | Kind | N | Grid | Perm | Loops | Ranks | Transport | Baseline | Candidate | Ratio | Wins |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| 0 | ip | 256 | 2 | 1 | 5 | 16 | sm | 40771.30 [40062.34, 41184.88] | 38243.11 [37629.49, 38888.12] | 0.9469 | 7/7 |
| 1 | ip | 128 | 2 | 1 | 40 | 16 | sm | 4625.20 [4614.83, 4957.20] | 4280.03 [4244.06, 4581.83] | 0.9243 | 7/7 |
| 2 | ip | 64 | 1 | 1 | 120 | 16 | tcp | 542.01 [539.53, 544.44] | 538.78 [535.20, 542.71] | 0.9945 | 7/7 |
| 3 | view | 128 | 2 | 1 | 50 | 16 | sm | 4613.95 [4577.05, 5066.71] | 4610.07 [4577.09, 5048.18] | 0.9992 | 4/7 |
| 4 | fftw | 128 | 2 | 1 | 8 | 16 | sm | 23747.08 [23664.03, 24776.21] | 23262.91 [22772.94, 24702.23] | 0.9739 | 7/7 |
| 5 | fftw | 256 | 2 | 1 | 2 | 16 | sm | 209643.36 [208139.04, 212368.95] | 207422.63 [204899.49, 209807.92] | 0.9781 | 5/7 |

[All samples](transpose-318.csv) include the maximum-rank duration of the fixed loop divided by its call count, host utilization fractions and a separate rank-0 phase sample after each loop. Phase samples are not additive across ranks. `ip` times a forward/backward cycle and divides by two. `view` is P2P, `all` is Alltoallv. FFT controls use serial RustFFT except `fftw`, which uses FFTW Estimate with one thread. `overlap` enables the out-of-place callback. Inputs are scalar-extra complex doubles on cubic grids. Grid 1 uses `[P]`, `[2]` to `[0]`, identity or `[2,0,1]` destination. Grid 2 uses `[4,4]`, `[1,2]` to `[0,2]`, destination `[1,2,0]`. FFT uses the planner's routes. Each rank checks transpose results against Alltoallv and FFT errors below 1e-10. The allocation suite observed two Rust request-vector allocations per P2P call and zero for Alltoallv.

## Reproduction

- Base `832ea6d737ca612e69a11076fd9472e33be3609c`, candidate `b4366a420faa477011cae78f66b13029b89116b3`. Release binaries (SHA-256) `8595a030c23bd86ed5e3a667882c64a2cf59bf6c1c106f192d8450f962dd4b64` and `d02d04002081a96ea1cf73b0702502fd184b9603309a7866c38a45c0109c6ae9`.
- Host shimanto, Intel Xeon Gold 6226R, Linux x86-64, Rust 1.100.1, Open MPI 5.0.10. Single node only. One rank per core on CPUs 16–31, observer on CPUs 0–15. OB1 with self and shared memory or TCP over `lo`. All thread budgets one. No evidence for a multi-node fabric.
- `cargo build --release --locked -p pencil-fft --features system,fftw --example transpose_probe` in separate source snapshots with the same external probe. The driver uses a collective exit decision after at least 200 ms of warmup. The first arm alternates by round and case. Start/end CPU windows are one second each over CPUs 16–31. Any maximum above 10% or mean above 4% invalidates the whole experiment.
- Local evidence directory on shimanto: `/media/shared/kosuke/irflex-build/pencil-256/`. `results/318-manifest.json` records settings and source hashes. `results/318/samples.jsonl` preserves all raw observations. Run `python3 -B "$D/experiment.py" 318 base self` in a fresh evidence directory after staging both binaries with `build.py`. Probe SHA-256 `1903c2f9c36897c98b070dbd35bb464ba7161f00dc5808fad1291ecdee6d4bb6`. No diagnostic overlay is linked into the measured binaries.
