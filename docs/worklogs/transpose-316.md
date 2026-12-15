# Transpose experiment #316

## Integrated baseline after #323 and #325

**INCONCLUSIVE.** Keep the draft on hold. Seven of 84 arm observations failed the CPU guard, including both arms of the primary case in round 6. Peak utilization in a guard window reached 96.97% on one measured CPU. Independently of that failure, rotation won only five of seven primary pairs. The rule requires at least six wins and a median paired ratio at most 0.99. The two losses were not in the flagged primary pair. These observations do not establish a speedup.

The new baseline includes packed self transfers, striped packing and fused preflight. We ran one complete comparison after waiting for 60 consecutive quiet seconds. We reused the previous six cases, ordering, driver, affinity, and predeclared gates. We did not omit any pair or combine results across baselines. All rank-local correctness checks passed. Case IDs refer to the original table below.

| ID | Baseline µs, median [min, max] | Candidate µs, median [min, max] | Paired median ratio | Wins |
|---|---:|---:|---:|---:|
| 0 | 514.61 [512.04, 521.79] | 506.94 [500.82, 527.80] | 0.98492 | 5/7 |
| 1 | 492.89 [491.10, 504.21] | 483.39 [480.53, 485.15] | 0.97848 | 7/7 |
| 2 | 199.10 [193.72, 202.21] | 195.90 [193.04, 198.26] | 0.97628 | 5/7 |
| 3 | 182.61 [181.16, 185.86] | 181.15 [176.07, 183.63] | 0.98308 | 6/7 |
| 4 | 239.42 [235.90, 240.50] | 239.32 [238.22, 240.32] | 1.00304 | 3/7 |
| 5 | 1842.05 [1824.59, 1886.22] | 1820.81 [1818.55, 1827.27] | 0.98927 | 7/7 |

[All 84 samples](transpose-316-ec8df70.csv) include the idle checks before and after each arm. On shimanto, set `D=/media/shared/kosuke/irflex-build/pencil-256/dev-ec8df70` and use `taskset -c 0-15 python3 -B "$D/experiment.py" 316 base shift` in a fresh copy of the evidence directory. `results/316-manifest.json` pins the driver and settings. Both crates were rebuilt in isolated targets. The primary loopback case also had a separate diagnostic run per arm with only the posting loop instrumented (`python3 -B "$D/diagnostic/diagnose.py" 316 ARM 0`). Mean posting time over 962 calls per rank including priming was 154.34 µs for `base` and 146.52 µs for `shift`. These diagnostics do not override the paired result.

- Base `ec8df70dadad3454cec80237f3f21b96536beb4f`, SHA-256 `4d98f471130d39734c63435ebf0fd0559b42600712cb76a8f03b2f18d86b2956`.
- Candidate `cf8219a9a2ba7e5e4d58822db8d5a0cbd41b5488`, SHA-256 `fdecab984a16fb6203a86da8ed23828668b222a1cc9ab08cac21147c8e590827`.

## Complete repeat after #324

**INCONCLUSIVE**. 7 of 84 host observations failed. The shared-memory view, in-place and FFT controls encountered host interference. The primary TCP pairs favored rotation, but the whole comparison remains inconclusive. Keep the draft unmerged. Both paths now skip MPI self requests after #324.

We repeated every case, including both arms in each of seven rounds, without pooling any samples from the first experiment. The primary metric, gates, order, driver, hardware, CPU placement and warmup were unchanged. The original experiment below remains inconclusive. The runner required ten consecutive quiet seconds before starting each suite. The maximum observed pre/post CPU load was 65.31%. All ranks passed the correctness checks.

| Case ID below | Baseline µs, median [min, max] | Candidate µs, median [min, max] | Paired median ratio | Wins |
|---|---:|---:|---:|---:|
| 0 | 591.82 [590.29, 594.51] | 580.47 [579.39, 583.58] | 0.97993 | 7/7 |
| 1 | 549.75 [547.69, 552.53] | 537.60 [535.62, 547.34] | 0.97919 | 7/7 |
| 2 | 233.09 [230.01, 238.34] | 230.69 [227.62, 334.03] | 0.99246 | 5/7 |
| 3 | 184.28 [183.01, 188.06] | 183.08 [178.81, 186.32] | 0.99266 | 5/7 |
| 4 | 269.81 [266.44, 274.32] | 269.35 [267.44, 271.58] | 0.99427 | 5/7 |
| 5 | 1887.08 [1878.99, 1903.18] | 1873.77 [1868.33, 6290.77] | 0.99295 | 6/7 |

[All repeat samples](transpose-316-repeat.csv) use the original case IDs and timing units. The local repeat directory on shimanto is `/media/shared/kosuke/irflex-build/pencil-256/rerun1/`. The command was `taskset -c 0-15 python3 -B "$D/experiment.py" 316 base shift` with `D` set to that directory. `results/316-manifest.json` records both pins and hashes. We rejected a shared-target staging attempt before timing because it produced identical binaries. The repeat used separate Cargo target directories, removed both workspace crates' cached artifacts, and verified recompilation. The measured binaries had no phase instrumentation.

- Base `8cc2fe31cae1633e7cccf74109fdd4de49a3c56c`, SHA-256 `d02d04002081a96ea1cf73b0702502fd184b9603309a7866c38a45c0109c6ae9`.
- Candidate `1faf007827bfa88f5f413cf473383fbb3fcc0190`, SHA-256 `259914ddae8ee474ebef5bba20e4578152b98b6a9e35c36cdce99f1eaf9601a9`.

## Original experiment (retained, not used for adoption)

**INCONCLUSIVE**. The host-load gate failed. No sample was discarded or retried. These times do not establish a speedup. 24 of 84 arm observations exceeded the host limits. All timed cells passed the per-rank correctness checks.

The sender walks the suffix starting at its subcommunicator rank, then the prefix. It uses the original scaled displacements, not a cursor over the rotated order. Receive order and the individual MPI waits are unchanged. The Lean model chooses the minimum remaining cyclic distance for both send stages. The previous #256 Waitall probe is not a measurement of this change.

A separate instrumented run of `python3 -B "$D/diagnose.py" 316 ARM 0` timed the send-post loop only, from the end of receive posting through the last send post. Mean per-rank posting time was 156.9 µs for `base-phases` and 148.4 µs for `shift-phases`. These are single diagnostic runs including priming, not adoption evidence. The paired loopback view case favored rotation in all seven rounds, but unrelated CPU activity reached 98% in one observation. Leave this candidate unmerged pending a new complete controlled comparison.

### Original paired results

Times are median [min, max] in microseconds per operation over seven rounds. The ratio is the median of paired candidate/baseline times. The primary case is row 0. A win requires paired time ratio median <= 0.99, >=6/7 wins; secondary medians <=1.05; no correctness, allocation or host gate failures. No performance conclusion overrides a failed correctness or noise check.

| ID | Kind | N | Grid | Perm | Loops | Ranks | Transport | Baseline | Candidate | Ratio | Wins |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| 0 | view | 64 | 1 | 1 | 320 | 16 | tcp | 591.64 [584.55, 602.86] | 578.03 [574.85, 593.33] | 0.9821 | 7/7 |
| 1 | view | 64 | 1 | 0 | 320 | 16 | tcp | 547.16 [544.81, 560.33] | 533.11 [530.67, 546.80] | 0.9757 | 7/7 |
| 2 | view | 64 | 1 | 1 | 600 | 16 | sm | 233.01 [228.16, 274.58] | 229.87 [226.49, 239.58] | 0.9873 | 5/7 |
| 3 | view | 64 | 1 | 0 | 600 | 16 | sm | 185.54 [181.97, 188.16] | 182.78 [179.49, 185.60] | 0.9853 | 5/7 |
| 4 | ip | 64 | 1 | 1 | 100 | 8 | sm | 272.13 [268.84, 274.19] | 271.53 [271.03, 277.08] | 0.9988 | 4/7 |
| 5 | overlap | 64 | 1 | 1 | 80 | 16 | tcp | 1889.08 [1873.96, 4001.80] | 1871.68 [1859.77, 1934.77] | 0.9883 | 7/7 |

[All samples](transpose-316.csv) include the maximum-rank duration of the fixed loop divided by its call count, host utilization fractions and a separate rank-0 phase sample after each loop. Phase samples are not additive across ranks. `ip` times a forward/backward cycle and divides by two. `view` is P2P, `all` is Alltoallv. FFT controls use serial RustFFT except `fftw`, which uses FFTW Estimate with one thread. `overlap` enables the out-of-place callback. Inputs are scalar-extra complex doubles on cubic grids. Grid 1 uses `[P]`, `[2]` to `[0]`, identity or `[2,0,1]` destination. Grid 2 uses `[4,4]`, `[1,2]` to `[0,2]`, destination `[1,2,0]`. FFT uses the planner's routes. Each rank checks transpose results against Alltoallv and FFT errors below 1e-10. The allocation suite observed two Rust request-vector allocations per P2P call and zero for Alltoallv.

### Original reproduction

- Base `832ea6d737ca612e69a11076fd9472e33be3609c`, candidate `1b3d3753245d03d173683c29050d45ed20172ef6`. Release binaries (SHA-256) `8595a030c23bd86ed5e3a667882c64a2cf59bf6c1c106f192d8450f962dd4b64` and `baced4fc471f67096f01e7f519977ecaa8fa00d75c56840de1d074f09124eaed`.
- Host shimanto, Intel Xeon Gold 6226R, Linux x86-64, Rust 1.100.1, Open MPI 5.0.10. Single node only. One rank per core on CPUs 16–31, observer on CPUs 0–15. OB1 with self and shared memory or TCP over `lo`. All thread budgets one. No evidence for a multi-node fabric.
- `cargo build --release --locked -p pencil-fft --features system,fftw --example transpose_probe` in separate source snapshots with the same external probe. The driver uses a collective exit decision after at least 200 ms of warmup. The first arm alternates by round and case. Start/end CPU windows are one second each over CPUs 16–31. Any maximum above 10% or mean above 4% invalidates the whole experiment.
- Local evidence directory on shimanto: `/media/shared/kosuke/irflex-build/pencil-256/`. `results/316-manifest.json` records settings and source hashes. `results/316/samples.jsonl` preserves all raw observations. Run `python3 -B "$D/experiment.py" 316 base shift` in a fresh evidence directory after staging both binaries with `build.py`. Probe SHA-256 `1903c2f9c36897c98b070dbd35bb464ba7161f00dc5808fad1291ecdee6d4bb6`. No diagnostic overlay is linked into the measured binaries.
