//! Process-wide Rust heap requests in a single-threaded standalone probe. No native malloc counts.
use num_complex::Complex64;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, FftExecutor, FftOptions, FftnOptions, R2rOptions};
use tenferro_tensor::{Dest, Tensor, TensorWrite, TypedTensorViewMut};

struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static MAX: AtomicUsize = AtomicUsize::new(0);
fn record(bytes: usize) {
    CALLS.fetch_add(1, Relaxed);
    MAX.fetch_max(bytes, Relaxed);
}
// SAFETY: all pointers, layouts and sizes are forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        record(l.size());
        // SAFETY: same layout as the caller's allocation request.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        record(l.size());
        // SAFETY: same layout and zero-initialization requirement.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        record(n);
        // SAFETY: p was allocated by System with layout l; n is the caller's new size.
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: p and its original layout are passed back to the allocating System.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Counter = Counter;
fn sample(f: impl FnOnce()) -> (usize, usize) {
    MAX.store(0, Relaxed);
    let start = CALLS.load(Relaxed);
    f();
    (CALLS.load(Relaxed) - start, MAX.load(Relaxed))
}
fn pair(label: &str, mut f: impl FnMut()) -> ((usize, usize), (usize, usize)) {
    let first = sample(&mut f);
    let repeat = sample(f);
    println!("{label}: first={first:?} repeat={repeat:?}");
    (first, repeat)
}

fn real(n: usize, inverse: bool, seed: bool) {
    let mut engine = CpuEngine::serial();
    let mut fft = FftExecutor::default();
    let mut run = |size, probe| {
        let mut x = Tensor::from_vec_col_major([size], vec![1f64; size]).unwrap();
        let half = size / 2 + 1;
        let mut y = Tensor::from_vec_col_major([half], vec![Complex64::new(1., 0.); half]).unwrap();
        let opts = FftOptions::default().n(Some(size));
        let mut call = || {
            if inverse {
                fft.irfft_into(&y, &opts, &mut engine, Dest::overwrite(&mut x))
                    .unwrap()
            } else {
                fft.rfft_into(&x, &opts, &mut engine, Dest::overwrite(&mut y))
                    .unwrap()
            }
        };
        if probe {
            let label = format!(
                "{} n={size} seed={seed}",
                if inverse { "irfft_into" } else { "rfft_into" }
            );
            let (first, repeat) = pair(&label, call);
            if seed {
                assert_eq!(first.0, 0, "first call with caller-owned buffers: {label}");
            }
            if seed || size > 1 {
                assert_eq!(repeat.0, 0, "{label}");
            }
            println!("pool {:?}", engine.buffer_pool_stats());
        } else {
            call()
        }
    };
    if seed {
        run(4, false);
        run(n, false);
    }
    run(n, true);
}
fn main() {
    println!("(allocation requests, largest request in bytes)");
    for inverse in [false, true] {
        real(1, inverse, false);
        real(1, inverse, true);
        real(32, inverse, false);
    }
    let logical = [2usize; 9];
    let spatial_axis = 1;
    let mut raw = vec![Complex64::default(); logical.iter().product()];
    let folded = sample(|| {
        let logical = std::hint::black_box(logical);
        let leading = logical[..spatial_axis].iter().product();
        let trailing = logical[spatial_axis + 1..].iter().product();
        let shape = [leading, logical[spatial_axis], trailing];
        let strides = [1, leading, leading * shape[1]].map(|s| s as isize);
        std::hint::black_box(TypedTensorViewMut::from_slice(shape, strides, 0, &mut raw).unwrap());
    });
    assert_eq!(folded, (0, 0));
    println!("folded view {folded:?}");
    for n in [32, 64] {
        grid_allocations(n);
    }
}

fn grid_allocations(n: usize) {
    println!("c64 grid {n}^3");
    let shape = [n; 3];
    let count = shape.iter().product();
    let grid = count * size_of::<Complex64>();
    let x = Tensor::from_vec_col_major(shape, vec![Complex64::new(1., 0.); count]).unwrap();
    for op in [
        "fft_into",
        "fftn_into",
        "fftn_in_place",
        "ifftn_in_place",
        "r2r_into",
        "dht_into",
    ] {
        let mut y = x.duplicate().unwrap();
        let mut engine = CpuEngine::serial();
        let mut fft = FftExecutor::default();
        let opts = FftOptions::default().axis(1);
        let nd = FftnOptions::default();
        let r2r = R2rOptions::default();
        let dht = DhtOptions::default();
        let (cold, warm) = pair(op, || {
            match op {
                "fft_into" => fft.fft_into(&x, &opts, &mut engine, Dest::overwrite(&mut y)),
                "fftn_into" => fft.fftn_into(&x, &nd, &mut engine, Dest::overwrite(&mut y)),
                "fftn_in_place" => {
                    fft.fftn_in_place(TensorWrite::from_tensor(&mut y), &nd, &mut engine)
                }
                "ifftn_in_place" => {
                    fft.ifftn_in_place(TensorWrite::from_tensor(&mut y), &nd, &mut engine)
                }
                "r2r_into" => fft.r2r_into(&x, &r2r, &mut engine, Dest::overwrite(&mut y)),
                "dht_into" => fft.dht_into(&x, &dht, &mut engine, Dest::overwrite(&mut y)),
                _ => unreachable!(),
            }
            .unwrap()
        });
        println!(
            "executor retained {} bytes",
            fft.cache_stats().retained_bytes
        );
        assert_eq!(warm.0, 0, "{op}");
        if op == "fftn_into" {
            assert!(cold.1 >= grid)
        }
        if op.ends_with("_in_place") {
            assert!(cold.1 < grid)
        }
    }
}
