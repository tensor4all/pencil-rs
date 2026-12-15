# Transpose experiment #319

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

## Paired results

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

## Reproduction

- Base `b4366a420faa477011cae78f66b13029b89116b3`, candidate `e34c7b5619a1a50d7c988663d6b3c05f0ccec356`. Release binaries (SHA-256) `d02d04002081a96ea1cf73b0702502fd184b9603309a7866c38a45c0109c6ae9` and `8731bdf8069dab26e1c8a1b01cc4021e16033718b266cfb8c280d2d37c57ac66`.
- Host shimanto, Intel Xeon Gold 6226R, Linux x86-64, Rust 1.100.1, Open MPI 5.0.10. Single node only. One rank per core on CPUs 16–31, observer on CPUs 0–15. OB1 with self and shared memory or TCP over `lo`. All thread budgets one. No evidence for a multi-node fabric.
- `cargo build --release --locked -p pencil-fft --features system,fftw --example transpose_probe` in separate source snapshots with the same external probe. The driver uses a collective exit decision after at least 200 ms of warmup. The first arm alternates by round and case. Start/end CPU windows are one second each over CPUs 16–31. Any maximum above 10% or mean above 4% invalidates the whole experiment.
- Local evidence directory on shimanto: `/media/shared/kosuke/irflex-build/pencil-256/`. `results/319-manifest.json` records settings and source hashes. `results/319/samples.jsonl` preserves all raw observations. Run `python3 -B "$D/experiment.py" 319 self fused` in a fresh evidence directory after staging both binaries with `build.py`. Probe SHA-256 `1903c2f9c36897c98b070dbd35bb464ba7161f00dc5808fad1291ecdee6d4bb6`. No diagnostic overlay is linked into the measured binaries.
