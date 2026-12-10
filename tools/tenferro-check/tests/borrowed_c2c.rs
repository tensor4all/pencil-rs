//! Borrowed-view API usage follows crates/tenferro-fft/tests/fft_in_place.rs at the pinned revision.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions};
use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};

macro_rules! check_impulse {
    ($name:ident, $complex:ty, $tol:expr) => {
        #[test]
        fn $name() {
            let mut fft = FftExecutor::default();
            let mut cpu = CpuEngine::serial();
            let z = <$complex>::new;
            let sentinel = z(-7., 13.);
            for (route, positive, norm, scale) in [
                ("forward", false, FftNorm::Backward, 1.),
                ("backward", true, FftNorm::Forward, 1.),
                ("inverse", true, FftNorm::Backward, 0.25),
            ] {
                let mut buf = [z(0., 0.); 10];
                buf[0] = sentinel;
                buf[9] = sentinel;
                buf[3] = z(1., 0.);
                buf[4] = z(0., 2.);
                let view = TypedTensorViewMut::from_slice([2, 4], [1, 2], 1, &mut buf).unwrap();
                let data = TypedTensorWrite::from_view(view).into_tensor_write();
                let opts = FftOptions::default().axis(1).norm(norm);
                if positive {
                    fft.ifft_in_place(data, &opts, &mut cpu).unwrap();
                } else {
                    fft.fft_in_place(data, &opts, &mut cpu).unwrap();
                }
                let sign = if positive { 1. } else { -1. };
                for (pair, phase) in buf[1..9].chunks_exact(2).zip([
                    z(1., 0.),
                    z(0., sign),
                    z(-1., 0.),
                    z(0., -sign),
                ]) {
                    for (&actual, amplitude) in pair.iter().zip([z(1., 0.), z(0., 2.)]) {
                        let expected = amplitude * phase * scale;
                        assert!(
                            (actual - expected).norm() <= $tol,
                            "{route}: {actual} != {expected}"
                        );
                    }
                }
                assert_eq!((buf[0], buf[9]), (sentinel, sentinel));
            }
        }
    };
}

check_impulse!(c32_nonleading_axis, Complex32, 8. * f32::EPSILON);
check_impulse!(c64_nonleading_axis, Complex64, 8. * f64::EPSILON);
