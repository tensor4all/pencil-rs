use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions};
use tenferro_tensor::{Dest, Tensor};

#[test]
fn raw_irfft_discards_imaginary_endpoints_but_not_the_last_odd_bin() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    for n in [1, 3, 4] {
        for k in [0, n / 2] {
            let mut half = vec![Complex64::default(); n / 2 + 1];
            half[k].im = 1.;
            let input = Tensor::from_vec_col_major([half.len()], half).unwrap();
            let mut dest = Tensor::from_vec_col_major([n], vec![f64::NAN; n]).unwrap();
            executor
                .irfft_into(
                    &input,
                    &FftOptions::default().n(Some(n)).norm(FftNorm::Forward),
                    &mut engine,
                    Dest::overwrite(&mut dest),
                )
                .unwrap();
            for (j, &v) in dest.as_slice::<f64>().unwrap().iter().enumerate() {
                let expected = if k == 0 || (n % 2 == 0 && k == n / 2) {
                    0.
                } else {
                    -2. * (std::f64::consts::TAU * (j * k) as f64 / n as f64).sin()
                };
                assert!(
                    (v - expected).abs() < 1e-12,
                    "n={n}, k={k}, j={j}: {v} != {expected}"
                );
            }
        }
    }
}
