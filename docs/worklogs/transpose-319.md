# Transpose experiment #319

## Complete repeat after #324

**ADOPT**. 0 of 98 host observations failed. The TCP view case won all seven pairs. The out-of-place FFT controls with and without overlap also won all seven pairs. This comparison isolates fusion on top of #324, not the combined effect with #317.

We repeated every case, including both arms in each of seven rounds, without pooling any samples from the first experiment. The primary metric, gates, order, driver, hardware, CPU placement and warmup were unchanged. The original experiment below remains inconclusive. The runner required ten consecutive quiet seconds before starting each suite. The maximum observed pre/post CPU load was 2.00%. All ranks passed the correctness checks.

| Case ID below | Baseline µs, median [min, max] | Candidate µs, median [min, max] | Paired median ratio | Wins |
|---|---:|---:|---:|---:|
| 0 | 398.81 [395.87, 400.03] | 336.23 [334.98, 337.78] | 0.84309 | 7/7 |
| 1 | 398.42 [395.21, 400.71] | 337.17 [335.08, 337.84] | 0.84725 | 7/7 |
| 2 | 40.45 [40.33, 40.87] | 38.01 [37.79, 38.46] | 0.94009 | 7/7 |
| 3 | 40.62 [40.35, 41.74] | 38.51 [37.76, 39.12] | 0.95129 | 7/7 |
| 4 | 905.05 [901.31, 905.95] | 846.64 [844.94, 850.41] | 0.93595 | 7/7 |
| 5 | 849.92 [845.99, 852.23] | 792.10 [785.80, 797.84] | 0.93303 | 7/7 |
| 6 | 270.12 [269.13, 272.07] | 268.56 [267.10, 269.65] | 0.99220 | 7/7 |

[All repeat samples](transpose-319-repeat.csv) use the original case IDs and timing units. The local repeat directory on shimanto is `/media/shared/kosuke/irflex-build/pencil-256/rerun1/`. The command was `taskset -c 0-15 python3 -B "$D/experiment.py" 319 base fused` with `D` set to that directory. `results/319-manifest.json` records both pins and hashes. We rejected a shared-target staging attempt before timing because it produced identical binaries. The repeat used separate Cargo target directories, removed both workspace crates' cached artifacts, and verified recompilation. The measured binaries had no phase instrumentation.

- Base `8cc2fe31cae1633e7cccf74109fdd4de49a3c56c`, SHA-256 `d02d04002081a96ea1cf73b0702502fd184b9603309a7866c38a45c0109c6ae9`.
- Candidate `f7432a6ca62195c7d7ca3b0a0a226b6585480735`, SHA-256 `8731bdf8069dab26e1c8a1b01cc4021e16033718b266cfb8c280d2d37c57ac66`.

## Original experiment (retained, not used for adoption)

**INCONCLUSIVE**. The host-load gate failed. No sample was discarded or retried. These times do not establish a speedup. 11 of 98 arm observations exceeded the host limits. All timed cells passed the per-rank correctness checks.

The baseline includes the accepted packed-self implementation (#318, PR #324), not either deferred optimization. Keep the first ten-word MAX unchanged. For the measured one-chunk descriptors the previous sequence was header MAX, complemented descriptor MAX, validation/reservation MIN. The candidate replaces the last two calls with one MAX carrying the descriptor pairs and two failure bits. Both arms still close each callback exchange with a separate status MAX. A multi-chunk descriptor keeps all earlier chunk calls and still executes the last MAX on a prefix mismatch.

The following instrumented means are diagnostics in microseconds per rank per view call, not adoption results. A separate source overlay timed MPI calls inside the fixed loop, excluding setup and priming. It measured validation inside `prepare_common`, reservation around both vector reservations, and the CPU work of producing the descriptor header and filling chunk buffers. MPI times include time waiting for peers.

| Transport and arm | Header MAX | Descriptor MAX | Flag MIN | Fused MAX | Local validation | Reservation | CPU descriptor setup and chunk fill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Loopback TCP base | 59.81 | 58.45 | 58.46 | n/a | 1.93 | 0.13 | 0.55 |
| Loopback TCP candidate | 59.17 | n/a | n/a | 57.69 | 1.94 | 0.12 | 0.48 |
| Shared memory base | 3.18 | 4.44 | 2.22 | n/a | 1.81 | 0.08 | 0.38 |
| Shared memory candidate | 3.07 | n/a | n/a | 4.65 | 1.86 | 0.08 | 0.35 |

`python3 -B "$D/diag319/diagnose.py" 319 ARM INDEX` used `prev` and `fused`, indices 0, 2, 4 and 5. With overlap enabled the FFT diagnostic observed 150 closing reductions for 150 forwards in each arm (60.44 and 62.87 µs per call on loopback). Without overlap there were none. The main loopback case favored fusion in all seven pairs, but 11 of the 98 arm observations failed the predeclared noise gate. No subset qualifies for adoption.

### Original paired results

Times are median [min, max] in microseconds per operation over seven rounds. The ratio is the median of paired candidate/baseline times. The primary case is row 0. A win requires paired time ratio median <= 0.97, >=6/7 wins; secondary medians <=1.05; no correctness, allocation or host gate failures. No performance conclusion overrides a failed correctness or noise check.

| ID | Kind | N | Grid | Perm | Loops | Ranks | Transport | Baseline | Candidate | Ratio | Wins |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| 0 | view | 32 | 1 | 1 | 500 | 16 | tcp | 399.16 [396.06, 401.86] | 336.91 [335.29, 340.71] | 0.8457 | 7/7 |
| 1 | view | 32 | 1 | 0 | 500 | 16 | tcp | 399.18 [395.03, 399.60] | 338.04 [336.83, 348.33] | 0.8470 | 7/7 |
| 2 | view | 32 | 1 | 1 | 1600 | 16 | sm | 40.74 [40.22, 52.45] | 38.62 [38.42, 94.94] | 0.9471 | 6/7 |
| 3 | view | 32 | 1 | 0 | 1600 | 16 | sm | 40.75 [40.33, 41.46] | 38.65 [38.29, 77.76] | 0.9555 | 6/7 |
| 4 | overlap | 32 | 1 | 1 | 150 | 16 | tcp | 908.61 [906.38, 1138.76] | 849.34 [847.46, 855.46] | 0.9327 | 7/7 |
| 5 | fft | 32 | 1 | 1 | 150 | 16 | tcp | 850.40 [848.27, 856.14] | 791.67 [787.23, 794.85] | 0.9308 | 7/7 |
| 6 | ip | 64 | 1 | 1 | 150 | 8 | sm | 269.43 [267.55, 270.20] | 268.14 [266.40, 271.46] | 0.9957 | 4/7 |

[All samples](transpose-319.csv) include the maximum-rank duration of the fixed loop divided by its call count, host utilization fractions and a separate rank-0 phase sample after each loop. Phase samples are not additive across ranks. `ip` times a forward/backward cycle and divides by two. `view` is P2P, `all` is Alltoallv. FFT controls use serial RustFFT except `fftw`, which uses FFTW Estimate with one thread. `overlap` enables the out-of-place callback. Inputs are scalar-extra complex doubles on cubic grids. Grid 1 uses `[P]`, `[2]` to `[0]`, identity or `[2,0,1]` destination. Grid 2 uses `[4,4]`, `[1,2]` to `[0,2]`, destination `[1,2,0]`. FFT uses the planner's routes. Each rank checks transpose results against Alltoallv and FFT errors below 1e-10. The allocation suite observed two Rust request-vector allocations per P2P call and zero for Alltoallv.

### Original reproduction

- Base `b4366a420faa477011cae78f66b13029b89116b3`, candidate `e34c7b5619a1a50d7c988663d6b3c05f0ccec356`. Release binaries (SHA-256) `d02d04002081a96ea1cf73b0702502fd184b9603309a7866c38a45c0109c6ae9` and `8731bdf8069dab26e1c8a1b01cc4021e16033718b266cfb8c280d2d37c57ac66`.
- Host shimanto, Intel Xeon Gold 6226R, Linux x86-64, Rust 1.100.1, Open MPI 5.0.10. Single node only. One rank per core on CPUs 16–31, observer on CPUs 0–15. OB1 with self and shared memory or TCP over `lo`. All thread budgets one. No evidence for a multi-node fabric.
- `cargo build --release --locked -p pencil-fft --features system,fftw --example transpose_probe` in separate source snapshots with the same external probe. The driver uses a collective exit decision after at least 200 ms of warmup. The first arm alternates by round and case. Start/end CPU windows are one second each over CPUs 16–31. Any maximum above 10% or mean above 4% invalidates the whole experiment.
- Local evidence directory on shimanto: `/media/shared/kosuke/irflex-build/pencil-256/`. `results/319-manifest.json` records settings and source hashes. `results/319/samples.jsonl` preserves all raw observations. Run `python3 -B "$D/experiment.py" 319 self fused` in a fresh evidence directory after staging both binaries with `build.py`. Probe SHA-256 `1903c2f9c36897c98b070dbd35bb464ba7161f00dc5808fad1291ecdee6d4bb6`. No diagnostic overlay is linked into the measured binaries.
