//! Downstream acceptance model, not an MPI adapter. Each batch holds the complete endpoint
//! planes that pencil-fft's distributed/r2c.rs::validate_boundary reduces across ranks.
use num_complex::Complex64 as C;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions};
use tenferro_tensor::{Dest, Tensor};

#[derive(Debug, PartialEq)]
struct InvalidEndpoint {
    batch: usize,
    bin: usize,
}

// The fixture uses one transverse axis of length four, so D = 1 + ceil(log2(4)) = 3.
fn plane_ok(plane: [C; 4], raw: bool) -> bool {
    if !plane.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return false;
    }
    let imag_max = plane.iter().map(|z| z.im.abs()).fold(0., f64::max);
    let abs = 128. * f64::from_bits(1) * 3. * if raw { 4. } else { 1. };
    if imag_max <= abs {
        return true;
    }
    let scale = plane.iter().map(|z| z.re.abs()).fold(imag_max, f64::max);
    let re_sq: f64 = plane.iter().map(|z| (z.re / scale).powi(2)).sum();
    let im_sq: f64 = plane.iter().map(|z| (z.im / scale).powi(2)).sum();
    im_sq.sqrt() <= 128. * f64::EPSILON * 3. * re_sq.sqrt()
}

// Column-major [half, transverse, batch]. transverse=1 models local lines, 4 a full plane.
fn checked_c2r(
    n: usize,
    transverse: usize,
    input: &Tensor,
    dst: &mut Tensor,
    raw: bool,
) -> Result<(), InvalidEndpoint> {
    let half = n / 2 + 1;
    let shape = input.shape();
    assert_eq!(&shape[..2], &[half, transverse]);
    let mut engine = CpuEngine::serial();
    let mut fft = FftExecutor::default();
    let norm = if raw {
        FftNorm::Forward
    } else {
        FftNorm::Backward
    };
    let mut scratch = input.duplicate().unwrap();
    if transverse == 4 {
        fft.ifft_into(
            input,
            &FftOptions::default().axis(1).norm(norm),
            &mut engine,
            Dest::overwrite(&mut scratch),
        )
        .unwrap();
    } else {
        assert_eq!(transverse, 1);
    }
    scratch
        .as_typed_mut::<C>()
        .unwrap()
        .with_host_write(|values| {
            for (batch, slab) in values.chunks_exact_mut(half * transverse).enumerate() {
                for bin in std::iter::once(0).chain(n.is_multiple_of(2).then_some(n / 2)) {
                    let valid = if transverse == 1 {
                        slab[bin].im == 0.
                    } else {
                        plane_ok(std::array::from_fn(|row| slab[bin + row * half]), raw)
                    };
                    if !valid {
                        return Err(InvalidEndpoint { batch, bin });
                    }
                    for line in slab.chunks_exact_mut(half) {
                        line[bin].im = 0.;
                    }
                }
            }
            Ok(())
        })
        .unwrap()?;
    fft.irfft_into(
        &scratch,
        &FftOptions::default().axis(0).n(Some(n)).norm(norm),
        &mut engine,
        Dest::overwrite(dst),
    )
    .unwrap();
    Ok(())
}

fn tensor(shape: [usize; 3], values: Vec<C>) -> Tensor {
    Tensor::from_vec_col_major(shape, values).unwrap()
}
fn sentinel(n: usize, t: usize) -> Tensor {
    Tensor::from_vec_col_major([n, t, 2], vec![-37f64; n * t * 2]).unwrap()
}
fn unchanged(input: &Tensor, original: &[C]) {
    assert!(
        input
            .as_slice::<C>()
            .unwrap()
            .iter()
            .zip(original)
            .all(|(a, b)| (a.re.to_bits(), a.im.to_bits()) == (b.re.to_bits(), b.im.to_bits()))
    );
}

#[test]
fn strict_local_checks_all_batches_before_output() {
    for n in [1, 3, 4] {
        let half = n / 2 + 1;
        for bin in 0..half {
            let mut values = vec![C::default(); half * 2];
            values[half + bin] = C::new(1., 1e-16);
            let src = tensor([half, 1, 2], values.clone());
            let mut dst = sentinel(n, 1);
            let result = checked_c2r(n, 1, &src, &mut dst, false);
            #[cfg(feature = "t0-comparison")]
            {
                let plan = pencil_fft::LocalR2cPlan::new(n).unwrap();
                let mut reference = vec![-37.; n * 2];
                let status = plan.inverse(
                    &values,
                    &mut reference,
                    &mut vec![C::default(); half],
                    &mut vec![C::default(); plan.scratch_len()],
                );
                match status {
                    Ok(()) => assert!(result.is_ok()),
                    Err(pencil_fft::LocalR2cError::InvalidSpectrumEndpoint { batch, index }) => {
                        assert_eq!(result, Err(InvalidEndpoint { batch, bin: index }))
                    }
                    Err(error) => panic!("unexpected T0 error: {error}"),
                }
                assert!(
                    dst.as_slice::<f64>()
                        .unwrap()
                        .iter()
                        .zip(reference)
                        .all(|(&a, b)| (a - b).abs() < 1e-14)
                );
            }
            if bin == 0 || (n % 2 == 0 && bin == n / 2) {
                assert_eq!(result, Err(InvalidEndpoint { batch: 1, bin }));
                assert_eq!(dst.as_slice::<f64>().unwrap(), vec![-37.; 2 * n]);
            } else {
                result.unwrap();
                assert!((dst.as_slice::<f64>().unwrap()[n] - 2. / n as f64).abs() < 1e-14);
            }
            unchanged(&src, &values);
        }
    }
}

#[test]
fn distributed_policy_checks_in_transverse_position_space() {
    // q=1 and q=3 form a Hermitian pair on DC/Nyquist; their imaginary parts are not errors.
    for n in [1, 3, 4] {
        for raw in [false, true] {
            let half = n / 2 + 1;
            for bin in std::iter::once(0).chain((n % 2 == 0).then_some(n / 2)) {
                let mut values = vec![C::default(); 8 * half];
                for batch in 0..2 {
                    let off = batch * 4 * half + bin;
                    values[off] = C::new(1., 1e-16);
                    values[off + half].im = 1.;
                    values[off + 3 * half].im = -1.;
                }
                let src = tensor([half, 4, 2], values.clone());
                let mut dst = sentinel(n, 4);
                checked_c2r(n, 4, &src, &mut dst, raw).unwrap();
                let divisor = if raw { 1. } else { (4 * n) as f64 };
                for (i, &v) in dst.as_slice::<f64>().unwrap().iter().enumerate() {
                    let phase = if bin != 0 && (i % n) % 2 == 1 {
                        -1.
                    } else {
                        1.
                    };
                    let expected = phase * [1., -1., 1., 3.][i / n % 4] / divisor;
                    assert!(
                        (v - expected).abs() < 1e-14,
                        "n={n} bin={bin} i={i}: {v} != {expected}"
                    );
                }
                unchanged(&src, &values);
            }
        }
    }
}

#[test]
fn absolute_plane_bound_with_zero_real_norm() {
    for raw in [false, true] {
        for units in [1024, 2048] {
            let mut values = vec![C::default(); 8];
            values[4].im = f64::from_bits(units);
            let src = tensor([1, 4, 2], values.clone());
            let mut dst = sentinel(1, 4);
            let result = checked_c2r(1, 4, &src, &mut dst, raw);
            if units == 1024 {
                result.unwrap();
                assert_eq!(dst.as_slice::<f64>().unwrap(), &[0.; 8]);
            } else {
                assert_eq!(result, Err(InvalidEndpoint { batch: 1, bin: 0 }));
                assert_eq!(dst.as_slice::<f64>().unwrap(), &[-37.; 8]);
            }
            unchanged(&src, &values);
        }
    }
}

#[test]
fn odd_final_bin_is_not_a_distributed_endpoint() {
    let mut values = vec![C::default(); 16];
    values[1].im = 1.;
    let src = tensor([2, 4, 2], values.clone());
    let mut dst = sentinel(3, 4);
    checked_c2r(3, 4, &src, &mut dst, true).unwrap();
    for (i, &v) in dst.as_slice::<f64>().unwrap().iter().enumerate() {
        let expected = if i < 12 {
            [0., -3f64.sqrt(), 3f64.sqrt()][i % 3]
        } else {
            0.
        };
        assert!((v - expected).abs() < 1e-14);
    }
    unchanged(&src, &values);
}

#[test]
fn a_bad_plane_in_a_later_batch_rejects_without_a_partial_write() {
    let (n, half) = (4, 3);
    for bin in [0, 2] {
        for bad in [
            C::new(1., 1e-6),
            C::new(f64::INFINITY, 0.),
            C::new(f64::NAN, 0.),
        ] {
            let mut values = vec![C::default(); 8 * half];
            values[bin].re = 1e15; // A reduction across batches would mask the second batch's error.
            values[4 * half + 2 - bin].re = 1e15; // A reduction across the two endpoint planes would too.
            values[4 * half + bin] = bad;
            let src = tensor([half, 4, 2], values.clone());
            let mut dst = sentinel(n, 4);
            assert_eq!(
                checked_c2r(n, 4, &src, &mut dst, false),
                Err(InvalidEndpoint { batch: 1, bin })
            );
            assert_eq!(dst.as_slice::<f64>().unwrap(), &[-37.; 32]);
            unchanged(&src, &values);
        }
    }
}
