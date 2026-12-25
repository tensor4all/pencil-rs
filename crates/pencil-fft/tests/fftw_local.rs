#![cfg(all(feature = "system", feature = "fftw"))]

//! Local R2R/DHT lanes on a typed FFTW provider, without MPI.
//!
//! Each case installs `tenferro-fft`'s FFTW provider in a serial CPU engine and
//! runs `[N, B]` column-major slabs with separate borrowed input and output
//! buffers, the layout the distributed engine gathers its lines into. The host
//! must provide both FFTW precisions, so a missing provider fails the test
//! rather than skipping it.

#[path = "support/fftw.rs"]
mod fftw;
#[path = "support/r2r_oracle.rs"]
mod r2r_oracle;

use fftw::fftw_engine;
use pencil_fft::{Complex, CpuEngine, Fftw, FftwPlanning};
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

fn slab<T: Slab>(values: impl Iterator<Item = f64>) -> Tensor {
    let data: Vec<T> = values.map(T::from_f64).collect();
    assert_eq!(data.len(), N * B, "slab element count");
    Tensor::from_vec_col_major([N, B], data).expect("column-major slab")
}

fn run_slab<T: Slab, R, E: std::fmt::Debug>(
    msg: &str,
    op: impl FnOnce(Dest<tenferro_tensor::TensorWrite<'_>>) -> Result<R, E>,
) -> Tensor {
    let mut out = slab::<T>(std::iter::repeat_n(0.0, N * B));
    op(Dest::overwrite(&mut out)).expect(msg);
    out
}

/// Runs the DCT-II/III pair and the DHT on column-major `[N, B]` slabs.
fn slab_transforms<T: Slab>(engine: &mut CpuEngine, label: &str) {
    let source: Vec<f64> = (0..N * B)
        .map(|index| (index as f64 * 0.37).sin() + index as f64 * 0.05)
        .collect();
    let complex_src: Vec<Complex<f64>> = source.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let input = slab::<T>(source.iter().copied());
    let mut executor = FftExecutor::default();

    let check_lines = |out: &Tensor, tag: &str, expected: &[Complex<f64>]| {
        let actual = out.as_slice::<T>().expect(tag);
        assert_eq!(
            (actual.len(), expected.len()),
            (N * B, N * B),
            "{label}: {tag} length"
        );
        for (index, (&value, expected)) in actual.iter().zip(expected).enumerate() {
            close(
                value,
                expected.re,
                &format!("{label}: {tag} line {} wave {}", index / N, index % N),
            );
        }
    };

    let transformed = run_slab::<T, _, _>("DCT-II slab through FFTW", |d| {
        executor.r2r_into(
            &input,
            &R2rOptions::default().axis(0).kind(R2rKind::DctII),
            engine,
            d,
        )
    });
    let dct2 = r2r_oracle::tensor_oracle(
        &complex_src,
        [N],
        &[B],
        [Some(R2rKind::DctII)],
        false,
        false,
    );
    check_lines(&transformed, "DCT-II", &dct2);

    let restored = run_slab::<T, _, _>("DCT-III slab through FFTW", |d| {
        executor.r2r_into(
            &transformed,
            &R2rOptions::default().axis(0).kind(R2rKind::DctIII),
            engine,
            d,
        )
    });
    let dct23 = r2r_oracle::tensor_oracle(&dct2, [N], &[B], [Some(R2rKind::DctII)], true, false);
    check_lines(&restored, "DCT-II then DCT-III", &dct23);
    let gain: Vec<Complex<f64>> = source
        .iter()
        .map(|&x| Complex::new(2.0 * N as f64 * x, 0.0))
        .collect();
    check_lines(&restored, "DCT-II/III pair gain", &gain);

    let hartley = run_slab::<T, _, _>("DHT slab through FFTW", |d| {
        executor.dht_into(&input, &DhtOptions::default().axis(0), engine, d)
    });
    let dht_ref = r2r_oracle::dht_oracle(&complex_src, [N], &[B], [true], false);
    check_lines(&hartley, "DHT", &dht_ref);

    let back = run_slab::<T, _, _>("normalized DHT slab through FFTW", |d| {
        executor.dht_into(
            &hartley,
            &DhtOptions::default().axis(0).norm(R2rNorm::Inverse),
            engine,
            d,
        )
    });
    for (index, &value) in back
        .as_slice::<T>()
        .expect("normalized DHT slab dtype")
        .iter()
        .enumerate()
    {
        close(
            value,
            source[index],
            &format!("{label}: DHT round trip at {index}"),
        );
    }

    let ones = slab::<T>(std::iter::repeat_n(1.0, N * B));
    let constant = run_slab::<T, _, _>("normalized DCT-II slab through FFTW", |d| {
        executor.r2r_into(
            &ones,
            &R2rOptions::default()
                .axis(0)
                .kind(R2rKind::DctII)
                .norm(R2rNorm::Inverse),
            engine,
            d,
        )
    });
    for (index, &value) in constant
        .as_slice::<T>()
        .expect("constant slab dtype")
        .iter()
        .enumerate()
    {
        let expected = if index % N == 0 { 1.0 } else { 0.0 };
        close(
            value,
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
    let single = fftw_engine(FftwPlanning::Estimate, 1);
    assert_eq!(
        Fftw::installed(&single)
            .expect("estimate provider")
            .planning(),
        FftwPlanning::Estimate
    );
    let measured = fftw_engine(FftwPlanning::Measure, 2);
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
    let mut engine = fftw_engine(FftwPlanning::Estimate, 1);
    slab_transforms::<f64>(&mut engine, "f64 estimate");
}

#[test]
#[ignore = "requires the system FFTW runtime in both precisions"]
fn fftw_dct_ii_iii_pair_and_dht_column_major_slabs_f32() {
    let mut engine = fftw_engine(FftwPlanning::Measure, 2);
    slab_transforms::<f32>(&mut engine, "f32 measure 2 threads");
}
