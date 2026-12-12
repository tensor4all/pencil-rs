# Distributed real-to-real transforms on tenferro (E2, #237)

The unified MPI plans use the same serial `CpuEngine` and `FftExecutor` for
Fourier, cosine, sine, and Hartley stages. The existing pin `71a5317` includes
native FFTW support for the latter three. It is sufficient for development,
not for crates.io publication. The A4 release check still applies before
switching to registry dependencies. See the [migration notes](../../crates/pencil-fft/README.md#compatibility-notes).

## Execution

`r2r_into` and `dht_into` require disjoint input and output. Contiguous
out-of-place stages borrow slices directly. Other stages pack and scatter up
to eight lines at a time. Two plan-owned buffers, each at most eight times the
longest local line, serve every stage. Their sizes do not grow with the total
batch count. Construction warms the actual full and remainder widths in both
directions. Inverse uses `R2rKind::inverse_kind()` and the caller's norm. DCT-I
rejects length one even on ranks with no local elements.

FFTW needs a one-element scratch buffer for length-one real DCT and DST
lines. The pinned pool does not retain capacity one. Warming a length-two
line first gives the same engine a reusable buffer. Without it, the first and
repeated allocation checks both exceeded the empty control. DHT of length one
needs no such preparation.

## Verification and limits

On Linux x86-64, Rust 1.100.1, Open MPI 5.0.10, and FFTW 3.3.10, the
[verification matrix](../../README.md#verification) covered both precisions,
real and complex input, direct-sum oracles, overlap, rank-local errors, and
forward-first and inverse-first allocation checks. `collections_panic.sh`
verified exit 86 and the three abort markers at 1, 4, and 6 ranks for C2C,
R2R, and DHT. The Rust 1.96.0 all-target checks passed.

`PENCIL_FFT_BACKEND=rustfft tools/fftw-reference/check.sh` and the same command
with `PENCIL_FFT_BACKEND=fftw` passed with Julia 1.12.6 and FFTW.jl 1.10.0.
Each rank count ran 232 Fourier and 176 real-to-real transport cases. The
[fixture inventory](../../tools/fftw-reference/README.md#matrix-and-negative-checks)
separates historical parser inputs from numerical tests. An untimed native
call trace observed both `fftw_execute_r2r` and `fftwf_execute_r2r` on each
rank during real-to-real replay, and neither on the CPU control.

These are correctness and allocation checks, not a T0 timing or peak-memory
verdict. At `pencil-benchmark` revision `6c94014`, the driver still imports
removed local plans and the previous memory calibration names only E0.
An E2 pair needs an updated driver and a valid paired baseline. Do not
reuse the E0 candidate's calibration or carry forward the E0-only native
R2R/DHT skips. The six retired mixed families have no replacement.
