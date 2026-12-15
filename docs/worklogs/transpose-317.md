# Transpose experiment #317

## Complete repeat after #324

**ADOPT**. 0 of 112 host observations failed. The strided P2P view case won all seven pairs. The separate 256³ FFT control also won all seven pairs. The contiguous controls stayed within the predeclared limit. These results do not isolate cache alignment or establish a multi-node effect.

We repeated every case, including both arms in each of seven rounds, without pooling any samples from the first experiment. The primary metric, gates, order, driver, hardware, CPU placement and warmup were unchanged. The original experiment below remains inconclusive. The runner required ten consecutive quiet seconds before starting each suite. The maximum observed pre/post CPU load was 2.97%. All ranks passed the correctness checks.

| Case ID below | Baseline µs, median [min, max] | Candidate µs, median [min, max] | Paired median ratio | Wins |
|---|---:|---:|---:|---:|
| 0 | 106358.35 [105640.04, 108763.61] | 71706.49 [69930.40, 73520.17] | 0.67716 | 7/7 |
| 1 | 51416.16 [51084.76, 51633.56] | 46517.37 [46391.07, 46571.26] | 0.90432 | 7/7 |
| 2 | 121631.70 [119714.38, 124634.99] | 84534.60 [83354.71, 87203.22] | 0.69628 | 7/7 |
| 3 | 49652.41 [49504.04, 49830.78] | 48148.59 [48095.69, 48326.39] | 0.97036 | 7/7 |
| 4 | 4978.62 [4950.71, 5001.37] | 4972.91 [4929.98, 4987.16] | 0.99976 | 4/7 |
| 5 | 5496.43 [5479.75, 5504.28] | 5498.74 [5487.53, 5500.38] | 1.00040 | 2/7 |
| 6 | 104808.98 [100530.36, 106824.84] | 75179.46 [73579.81, 76457.88] | 0.71730 | 7/7 |
| 7 | 272757.29 [268843.07, 283917.27] | 237226.31 [236004.58, 239617.16] | 0.86671 | 7/7 |

[All repeat samples](transpose-317-repeat.csv) use the original case IDs and timing units. The local repeat directory on shimanto is `/media/shared/kosuke/irflex-build/pencil-256/rerun1/`. The command was `taskset -c 0-15 python3 -B "$D/experiment.py" 317 base strip` with `D` set to that directory. `results/317-manifest.json` records both pins and hashes. We rejected a shared-target staging attempt before timing because it produced identical binaries. The repeat used separate Cargo target directories, removed both workspace crates' cached artifacts, and verified recompilation. The measured binaries had no phase instrumentation.

- Base `8cc2fe31cae1633e7cccf74109fdd4de49a3c56c`, SHA-256 `d02d04002081a96ea1cf73b0702502fd184b9603309a7866c38a45c0109c6ae9`.
- Candidate `1f54496df293744af32c63b61f69e5666cc7dccd`, SHA-256 `bdb304cf14333ce9e0582bc1a2ba839c6bbb3e5f227b88bdf17328aba0d07b97`.

## Original experiment (retained, not used for adoption)

**INCONCLUSIVE**. The host-load gate failed. No sample was discarded or retried. These times do not establish a speedup. 43 of 112 arm observations exceeded the host limits. All timed cells passed the per-rank correctness checks.

The candidate groups four adjacent z planes at a time on 3D layouts with strided x and contiguous z. One strip spans 64 bytes for complex doubles. It preserves the existing contiguous and generic paths and the independent local self-copy walk. At N=256 each x lane advances by 4,096 bytes in storage, versus 3,840 at N=240. The volume ratio is 1.21. Compare each size against its own baseline rather than treating the difference between sizes as a speedup. Allocator alignment was not controlled across launches, so this does not isolate the effect of cache set conflicts alone.

A separate diagnostic build timed `copy_self_region` and remote `unpack_destination` individually around the two calls in `copy_self_and_unpack`. `python3 -B "$D/diag317/diagnose.py" 317 ARM INDEX` used `base` and `strip` at indices 0 and 1. At N=256, one diagnostic run per arm including priming gave 10.75 and 10.39 ms mean per-rank self-copy times and 65.97 and 33.50 ms remote unpack times. At N=240 the respective readings were 3.98 and 3.93 ms, and 25.22 and 19.99 ms. These phase observations are not adoption evidence. Despite lower paired times on the strided cases, the noise limit was exceeded. Do not carry this change into the next comparison.

### Original paired results

Times are median [min, max] in microseconds per operation over seven rounds. The ratio is the median of paired candidate/baseline times. The primary case is row 0. A win requires paired time ratio median <= 0.95, >=6/7 wins; secondary medians <=1.05; no correctness, allocation or host gate failures. No performance conclusion overrides a failed correctness or noise check.

| ID | Kind | N | Grid | Perm | Loops | Ranks | Transport | Baseline | Candidate | Ratio | Wins |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| 0 | view | 256 | 1 | 1 | 4 | 8 | sm | 111270.31 [103252.44, 113337.50] | 69816.45 [66138.71, 72662.58] | 0.6437 | 7/7 |
| 1 | view | 240 | 1 | 1 | 5 | 8 | sm | 50185.21 [50001.75, 53011.67] | 44952.33 [44901.57, 45455.68] | 0.8950 | 7/7 |
| 2 | all | 256 | 1 | 1 | 4 | 8 | sm | 126412.25 [120799.78, 131464.00] | 86131.52 [75269.02, 87649.64] | 0.6667 | 7/7 |
| 3 | view | 250 | 1 | 1 | 5 | 8 | sm | 48076.44 [47510.86, 49503.42] | 45999.46 [45856.63, 48367.54] | 0.9573 | 7/7 |
| 4 | view | 128 | 1 | 0 | 50 | 8 | sm | 4919.46 [4852.25, 5272.30] | 4930.65 [4847.14, 5073.36] | 0.9989 | 5/7 |
| 5 | all | 128 | 1 | 0 | 50 | 8 | sm | 5425.99 [5346.41, 5666.50] | 5436.65 [5327.25, 5637.14] | 0.9978 | 5/7 |
| 6 | ip | 256 | 1 | 1 | 3 | 8 | sm | 107526.10 [103913.15, 113483.28] | 76361.62 [72330.88, 77667.59] | 0.7101 | 7/7 |
| 7 | fft | 256 | 1 | 1 | 2 | 8 | sm | 285329.45 [264741.60, 301761.88] | 243765.65 [237164.90, 251013.15] | 0.8749 | 7/7 |

[All samples](transpose-317.csv) include the maximum-rank duration of the fixed loop divided by its call count, host utilization fractions and a separate rank-0 phase sample after each loop. Phase samples are not additive across ranks. `ip` times a forward/backward cycle and divides by two. `view` is P2P, `all` is Alltoallv. FFT controls use serial RustFFT except `fftw`, which uses FFTW Estimate with one thread. `overlap` enables the out-of-place callback. Inputs are scalar-extra complex doubles on cubic grids. Grid 1 uses `[P]`, `[2]` to `[0]`, identity or `[2,0,1]` destination. Grid 2 uses `[4,4]`, `[1,2]` to `[0,2]`, destination `[1,2,0]`. FFT uses the planner's routes. Each rank checks transpose results against Alltoallv and FFT errors below 1e-10. The allocation suite observed two Rust request-vector allocations per P2P call and zero for Alltoallv.

### Original reproduction

- Base `832ea6d737ca612e69a11076fd9472e33be3609c`, candidate `c56b53a768a447384ebfdc0b51464955d6649dc6`. Release binaries (SHA-256) `8595a030c23bd86ed5e3a667882c64a2cf59bf6c1c106f192d8450f962dd4b64` and `ff36abb07836b473e8952364dd4713b80ac425bb6185f58a0b48e334a578587f`.
- Host shimanto, Intel Xeon Gold 6226R, Linux x86-64, Rust 1.100.1, Open MPI 5.0.10. Single node only. One rank per core on CPUs 16–31, observer on CPUs 0–15. OB1 with self and shared memory or TCP over `lo`. All thread budgets one. No evidence for a multi-node fabric.
- `cargo build --release --locked -p pencil-fft --features system,fftw --example transpose_probe` in separate source snapshots with the same external probe. The driver uses a collective exit decision after at least 200 ms of warmup. The first arm alternates by round and case. Start/end CPU windows are one second each over CPUs 16–31. Any maximum above 10% or mean above 4% invalidates the whole experiment.
- Local evidence directory on shimanto: `/media/shared/kosuke/irflex-build/pencil-256/`. `results/317-manifest.json` records settings and source hashes. `results/317/samples.jsonl` preserves all raw observations. Run `python3 -B "$D/experiment.py" 317 base strip` in a fresh evidence directory after staging both binaries with `build.py`. Probe SHA-256 `1903c2f9c36897c98b070dbd35bb464ba7161f00dc5808fad1291ecdee6d4bb6`. No diagnostic overlay is linked into the measured binaries.
