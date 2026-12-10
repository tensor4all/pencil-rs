//! Independent A4 diagnostic. Inputs, Fourier mode and timing windows follow
//! tensor4all/pencil-benchmark at d82ec20, pbench/src/{main,local}.rs (MIT).
use num_complex::Complex;
use pencil_fft::LocalC2cNdPlan;
use std::time::{Duration, Instant};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftnOptions};
use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};

macro_rules! compare_cell {
    ($name:ident, $real:ty, $mode_tol:expr, $tol:expr) => {
        fn $name(n: usize, backend: &str) {
            let volume = n.pow(3);
            let shape = [n, n, n, 1];
            let input: Vec<_> = (1..=volume)
                .map(|j| {
                    let t = j as f64;
                    Complex::<$real>::new(
                        ((t * 0.71).sin() + 0.25 * (t * 0.19).cos()) as $real,
                        ((t * 0.37).cos() - 0.15 * (t * 0.53).sin()) as $real,
                    )
                })
                .collect();
            let mut buf = input.clone();
            let mut t0 = (backend == "T0")
                .then(|| LocalC2cNdPlan::<$real>::new_col_major(&shape, &[0, 1, 2]).unwrap());
            let mut engine = CpuEngine::serial();
            let mut fft = FftExecutor::default();
            let opts = FftnOptions::default().axes(vec![0, 1, 2]);
            let mut transform = |data: &mut [Complex<$real>], inverse: bool| {
                if let Some(plan) = t0.as_mut() {
                    if inverse {
                        plan.inverse(data)
                    } else {
                        plan.forward(data)
                    }
                    .unwrap();
                } else {
                    let view = TypedTensorViewMut::from_slice(
                        shape,
                        [1, n as isize, (n * n) as isize, volume as isize],
                        0,
                        data,
                    )
                    .unwrap();
                    let data = TypedTensorWrite::from_view(view).into_tensor_write();
                    if inverse {
                        fft.ifftn_in_place(data, &opts, &mut engine)
                    } else {
                        fft.fftn_in_place(data, &opts, &mut engine)
                    }
                    .unwrap();
                }
            };
            let expected: Complex<f64> = input
                .iter()
                .enumerate()
                .map(|(j, v)| {
                    let k = j % n + 2 * (j / n % n) + 3 * (j / (n * n));
                    Complex::new(v.re as f64, v.im as f64)
                        * Complex::from_polar(1., -std::f64::consts::TAU * (k as f64) / (n as f64))
                })
                .sum();
            transform(&mut buf, false);
            let actual = buf[1 + n * (2 + 3 * n)];
            let mode_bound = $mode_tol
                * (1. + volume as f64).sqrt()
                * (1. + expected.re.abs() + expected.im.abs());
            assert!(
                (actual.re as f64 - expected.re).abs() <= mode_bound
                    && (actual.im as f64 - expected.im).abs() <= mode_bound
            );
            transform(&mut buf, true);
            let max_ref = input
                .iter()
                .map(|v| v.re.abs().max(v.im.abs()) as f64)
                .fold(0., f64::max);
            let bound = $tol * (1. + volume as f64).sqrt() * (1. + max_ref);
            assert!(
                buf.iter()
                    .zip(&input)
                    .all(|(a, b)| (a.re as f64 - b.re as f64).abs() <= bound
                        && (a.im as f64 - b.im as f64).abs() <= bound)
            );
            buf.copy_from_slice(&input);
            let mut pair = || {
                transform(&mut buf, false);
                transform(&mut buf, true);
            };
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(250) {
                pair();
            }
            let samples: [u128; 7] = std::array::from_fn(|_| {
                let t = Instant::now();
                pair();
                t.elapsed().as_nanos()
            });
            std::hint::black_box(&buf);
            for (i, ns) in samples.iter().enumerate() {
                println!("{backend},{n},{},{i},{ns}", stringify!($real));
            }
        }
    };
}
compare_cell!(c32, f32, 2e-6, 2e-4);
compare_cell!(c64, f64, 2e-13, 2e-11);
fn main() {
    let backend = std::env::args().nth(1).expect("expected T0 or tenferro");
    assert!(matches!(backend.as_str(), "T0" | "tenferro"));
    if let Some(path) = std::env::var_os("A4_AFFINITY_FILE") {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let allowed = status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .unwrap()
            .trim();
        std::fs::write(path, format!("{allowed}\n")).unwrap();
        assert_eq!(allowed, "16", "unexpected measured CPU set");
    }
    println!("backend,n,precision,sample,ns");
    for n in [32, 64] {
        c32(n, &backend);
        c64(n, &backend);
    }
}
