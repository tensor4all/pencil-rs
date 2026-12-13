#![cfg(all(feature = "system", feature = "fftw"))]

//! Local R2R/DHT lanes on a typed FFTW provider, without MPI.
//!
//! Each case installs `tenferro-fft`'s FFTW provider in a serial CPU engine and
//! runs `[N, B]` column-major slabs with separate borrowed input and output
//! buffers, the layout the distributed engine gathers its lines into. The host
//! must provide both FFTW precisions, so a missing provider fails the test
//! rather than skipping it.

use std::f64::consts::{PI, TAU};
use std::num::NonZeroUsize;

use pencil_fft::{CpuEngine, Fftw, FftwPlanning};
use tenferro_fft::{DhtOptions, FftExecutor, R2rKind, R2rNorm, R2rOptions};
use tenferro_tensor::{Dest, Tensor, TensorScalar};

const N: usize = 4;
const B: usize = 3;

/// One real slab scalar with the tolerance its precision supports.
trait Slab: TensorScalar + Copy {
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    const TOLERANCE: f64;
}

impl Slab for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }

    const TOLERANCE: f64 = 2e-10;
}

impl Slab for f32 {
    fn from_f64(value: f64) -> Self {
        value as Self
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    const TOLERANCE: f64 = 3e-4;
}

fn close<T: Slab>(actual: T, expected: f64, label: &str) {
    let actual = actual.to_f64();
    assert!(
        (actual - expected).abs() <= T::TOLERANCE * (1.0 + expected.abs()),
        "{label}: {actual} is not {expected}"
    );
}

fn fftw_engine(planning: FftwPlanning, threads: NonZeroUsize) -> CpuEngine {
    let fftw = Fftw::load(planning, threads)
        .expect("the host must provide both FFTW precisions and their thread runtime");
    let mut engine = CpuEngine::serial();
    fftw.install(&mut engine);
    let installed =
        Fftw::installed(&engine).expect("a provider installed by Fftw must read back as Fftw");
    assert_eq!(installed.planning(), planning, "planning mode round trip");
    assert_eq!(installed.threads(), threads, "thread count round trip");
    engine
}

/// Unnormalized DCT-II, FFTW's `REDFT10`.
fn dct_ii(line: &[f64]) -> Vec<f64> {
    let n = line.len();
    (0..n)
        .map(|k| {
            2.0 * line
                .iter()
                .enumerate()
                .map(|(j, &x)| x * (PI * (j as f64 + 0.5) * k as f64 / n as f64).cos())
                .sum::<f64>()
        })
        .collect()
}

/// Unnormalized DCT-III, FFTW's `REDFT01`.
fn dct_iii(line: &[f64]) -> Vec<f64> {
    let n = line.len();
    (0..n)
        .map(|k| {
            line[0]
                + 2.0
                    * (1..n)
                        .map(|j| line[j] * (PI * j as f64 * (k as f64 + 0.5) / n as f64).cos())
                        .sum::<f64>()
        })
        .collect()
}

/// Discrete Hartley transform, FFTW's `DHT`.
fn dht(line: &[f64]) -> Vec<f64> {
    let n = line.len();
    (0..n)
        .map(|k| {
            line.iter()
                .enumerate()
                .map(|(j, &x)| {
                    let angle = TAU * (j * k) as f64 / n as f64;
                    x * (angle.cos() + angle.sin())
                })
                .sum::<f64>()
        })
        .collect()
}

fn slab<T: Slab>(values: impl Iterator<Item = f64>) -> Tensor {
    let data: Vec<T> = values.map(T::from_f64).collect();
    assert_eq!(data.len(), N * B, "slab element count");
    Tensor::from_vec_col_major([N, B], data).expect("column-major slab")
}

fn zero_slab<T: Slab>() -> Tensor {
    slab::<T>(std::iter::repeat_n(0.0, N * B))
}

fn line(source: &[f64], batch: usize) -> &[f64] {
    &source[batch * N..(batch + 1) * N]
}

/// Runs the DCT-II/III pair and the DHT on column-major `[N, B]` slabs.
fn slab_transforms<T: Slab>(engine: &mut CpuEngine, label: &str) {
    let source: Vec<f64> = (0..N * B)
        .map(|index| (index as f64 * 0.37).sin() + index as f64 * 0.05)
        .collect();
    let input = slab::<T>(source.iter().copied());
    let mut executor = FftExecutor::default();

    let mut transformed = zero_slab::<T>();
    executor
        .r2r_into(
            &input,
            &R2rOptions::default().axis(0).kind(R2rKind::DctII),
            engine,
            Dest::overwrite(&mut transformed),
        )
        .expect("DCT-II slab through FFTW");
    let actual = transformed.as_slice::<T>().expect("DCT-II slab dtype");
    for batch in 0..B {
        for (k, expected) in dct_ii(line(&source, batch)).into_iter().enumerate() {
            close(
                actual[batch * N + k],
                expected,
                &format!("{label}: DCT-II line {batch} wave {k}"),
            );
        }
    }

    // DCT-III is DCT-II's unnormalized pair: the composition scales by two
    // times the transform length.
    let mut restored = zero_slab::<T>();
    executor
        .r2r_into(
            &transformed,
            &R2rOptions::default().axis(0).kind(R2rKind::DctIII),
            engine,
            Dest::overwrite(&mut restored),
        )
        .expect("DCT-III slab through FFTW");
    let actual = restored.as_slice::<T>().expect("DCT-III slab dtype");
    for batch in 0..B {
        let expected = dct_iii(&dct_ii(line(&source, batch)));
        for (k, expected) in expected.into_iter().enumerate() {
            close(
                actual[batch * N + k],
                expected,
                &format!("{label}: DCT-II then DCT-III line {batch} wave {k}"),
            );
            close(
                actual[batch * N + k],
                2.0 * N as f64 * source[batch * N + k],
                &format!("{label}: DCT-II/III pair gain at {batch}/{k}"),
            );
        }
    }

    let mut hartley = zero_slab::<T>();
    executor
        .dht_into(
            &input,
            &DhtOptions::default().axis(0),
            engine,
            Dest::overwrite(&mut hartley),
        )
        .expect("DHT slab through FFTW");
    let actual = hartley.as_slice::<T>().expect("DHT slab dtype");
    for batch in 0..B {
        for (k, expected) in dht(line(&source, batch)).into_iter().enumerate() {
            close(
                actual[batch * N + k],
                expected,
                &format!("{label}: DHT line {batch} wave {k}"),
            );
        }
    }

    // The DHT is self-paired; its inverse norm divides by the length.
    let mut back = zero_slab::<T>();
    executor
        .dht_into(
            &hartley,
            &DhtOptions::default().axis(0).norm(R2rNorm::Inverse),
            engine,
            Dest::overwrite(&mut back),
        )
        .expect("normalized DHT slab through FFTW");
    let actual = back.as_slice::<T>().expect("normalized DHT slab dtype");
    for (index, value) in actual.iter().enumerate() {
        close(
            *value,
            source[index],
            &format!("{label}: DHT round trip at {index}"),
        );
    }

    let ones = slab::<T>(std::iter::repeat_n(1.0, N * B));
    let mut constant = zero_slab::<T>();
    executor
        .r2r_into(
            &ones,
            &R2rOptions::default()
                .axis(0)
                .kind(R2rKind::DctII)
                .norm(R2rNorm::Inverse),
            engine,
            Dest::overwrite(&mut constant),
        )
        .expect("normalized DCT-II slab through FFTW");
    let actual = constant.as_slice::<T>().expect("constant slab dtype");
    for (index, value) in actual.iter().enumerate() {
        let expected = if index % N == 0 { 1.0 } else { 0.0 };
        close(
            *value,
            expected,
            &format!("{label}: normalized DCT-II of a constant at {index}"),
        );
    }
}

#[test]
#[ignore = "requires the system FFTW runtime in both precisions"]
fn fftw_provider_load_is_typed_and_reports_planning_and_threads() {
    let mut engine = CpuEngine::serial();
    assert!(
        Fftw::installed(&engine).is_none(),
        "a serial engine starts without a provider"
    );
    let single = fftw_engine(FftwPlanning::Estimate, NonZeroUsize::MIN);
    assert_eq!(
        Fftw::installed(&single)
            .expect("estimate provider")
            .planning(),
        FftwPlanning::Estimate
    );
    let measured = fftw_engine(FftwPlanning::Measure, NonZeroUsize::new(2).unwrap());
    assert_eq!(
        Fftw::installed(&measured)
            .expect("measure provider")
            .threads()
            .get(),
        2
    );

    engine.set_fft_provider(std::sync::Arc::new(7_u32));
    assert!(
        Fftw::installed(&engine).is_none(),
        "an unrelated provider is not reported as FFTW"
    );
}

#[test]
#[ignore = "requires the system FFTW runtime in both precisions"]
fn fftw_dct_ii_iii_pair_and_dht_column_major_slabs_f64() {
    let mut engine = fftw_engine(FftwPlanning::Estimate, NonZeroUsize::MIN);
    slab_transforms::<f64>(&mut engine, "f64 estimate");
}

#[test]
#[ignore = "requires the system FFTW runtime in both precisions"]
fn fftw_dct_ii_iii_pair_and_dht_column_major_slabs_f32() {
    let mut engine = fftw_engine(FftwPlanning::Measure, NonZeroUsize::new(2).unwrap());
    slab_transforms::<f32>(&mut engine, "f32 measure 2 threads");
}
