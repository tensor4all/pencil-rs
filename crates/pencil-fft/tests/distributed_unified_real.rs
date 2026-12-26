//! Numerics and collective contracts of unified distributed R2C and standalone
//! C2R plans against a direct global-coordinate DFT (`f64` rel bound `1e-10`, `f32` `1e-4`, floor `1`).

#[path = "support/array.rs"]
mod array;
#[path = "support/axes.rs"]
mod axes;
#[path = "support/mismatch.rs"]
mod mismatch;
#[path = "support/timing.rs"]
mod timing;

use std::sync::Arc;

use array::elem_array;
use mpi::{collective::SystemOperation, datatype::Equivalence, traits::*};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    Complex, CpuEngine, DistributedLayout, FftError, FftNorm, FftReal, FftnOptions, MpiFftError,
    MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace, TransposeMethod,
};
use tenferro_tensor::TensorScalar;

trait Real: FftReal + TensorScalar + Into<f64> + std::fmt::Debug {
    const TOL: f64;
}
impl Real for f32 {
    const TOL: f64 = 1e-4;
}
impl Real for f64 {
    const TOL: f64 = 1e-10;
}

fn real<R: Real>(value: f64) -> R {
    R::from_f64(value).unwrap()
}

fn complex<R: Real>(value: Complex<f64>) -> Complex<R> {
    Complex::new(real(value.re), real(value.im))
}

/// Visits logical global indices without assuming the memory permutation.
fn visit<T, const N: usize, const M: usize>(
    array: &mut PencilArray<T, N, M>,
    mut f: impl FnMut(usize, [usize; N], &mut T),
) {
    let pencil = Arc::clone(array.pencil());
    let data = array.as_mut_slice();
    unified_layout::visit_indices(&pencil, data.len(), |offset, batch, global| {
        f(batch, global, &mut data[offset]);
    });
}

fn signal<const N: usize>(batch: usize, x: [usize; N]) -> f64 {
    let q = x
        .iter()
        .enumerate()
        .map(|(a, &x)| (a + 2) * (x + 1))
        .sum::<usize>() as f64;
    0.17 + 0.031 * batch as f64 + 0.071 * q + (0.3 * q).sin()
}

/// The unnormalized negative-sign DFT of `signal` over the selected axes.
fn spectrum<const N: usize>(
    batch: usize,
    k: [usize; N],
    shape: [usize; N],
    mask: [bool; N],
) -> Complex<f64> {
    unified_layout::direct_dft(batch, k, shape, mask, |b, x| {
        Complex::new(signal(b, x), 0.0)
    })
}

/// Checks every local element against `expected(batch, index)` under a bound
/// relative to the largest local expected magnitude.
fn check<T: Copy, R: Real, const N: usize, const M: usize>(
    case: &str,
    array: &mut PencilArray<T, N, M>,
    parts: impl Fn(T) -> [R; 2],
    expected: impl Fn(usize, [usize; N]) -> Complex<f64>,
) {
    let mut values = Vec::new();
    visit(array, |batch, index, value| {
        values.push((index, parts(*value), expected(batch, index)));
    });
    let scale = values.iter().fold(1.0f64, |scale, (_, _, e)| {
        scale.max(e.re.abs()).max(e.im.abs())
    });
    for (index, [re, im], expected) in values {
        let (re, im): (f64, f64) = (re.into(), im.into());
        assert!(
            (re - expected.re).abs() <= R::TOL * scale
                && (im - expected.im).abs() <= R::TOL * scale,
            "{case}: {index:?} is ({re}, {im}), expected {expected} (scale {scale})"
        );
    }
}

fn check_real<R: Real, const N: usize, const M: usize>(
    case: &str,
    array: &mut PencilArray<R, N, M>,
    expected: impl Fn(usize, [usize; N]) -> f64,
) {
    check(
        case,
        array,
        |value: R| [value, R::zero()],
        |batch, index| Complex::new(expected(batch, index), 0.0),
    );
}

fn check_complex<R: Real, const N: usize, const M: usize>(
    case: &str,
    array: &mut PencilArray<Complex<R>, N, M>,
    expected: impl Fn(usize, [usize; N]) -> Complex<f64>,
) {
    check(
        case,
        array,
        |value: Complex<R>| [value.re, value.im],
        expected,
    );
}

/// The scale of the real-to-complex and the complex-to-real direction under
/// `norm`, for the product `lengths` of the selected real lengths.
fn scales(norm: FftNorm, lengths: f64) -> (f64, f64) {
    match norm {
        FftNorm::Backward => (1.0, 1.0 / lengths),
        FftNorm::Forward => (1.0 / lengths, 1.0),
        FftNorm::Ortho => (1.0 / lengths.sqrt(), 1.0 / lengths.sqrt()),
    }
}

mod unified_layout;

/// Asserts the timing structure of one real run: one FFT phase per route
/// stage, the transition between stages `i` and `i + 1` in slot `i`, and the
/// input and output redistributions left out of the slots.
fn assert_timing<const N: usize>(report: &MpiFftRunReport<N>, stages: usize, case: &str) {
    timing::assert_timing(report, stages, Some(false), case);
}

/// Overlapped run options for a point-to-point route, derived from the timed run.
fn overlap_run(
    layout: DistributedLayout,
    mut timed_run: MpiFftRunOptions,
) -> Option<MpiFftRunOptions> {
    (layout.transpose_method == TransposeMethod::PointToPoint).then(|| {
        timed_run.overlap = true;
        timed_run
    })
}

fn filled_array<T: Clone, const N: usize, const M: usize>(
    pencil: &Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    init: T,
    fill: impl Fn(usize, [usize; N]) -> T,
) -> PencilArray<T, N, M> {
    let mut arr = elem_array(pencil, extra, init, "fixture");
    visit(&mut arr, |b, i, v| *v = fill(b, i));
    arr
}

#[allow(clippy::too_many_arguments)]
fn run_dir<S, D, const N: usize, const M: usize>(
    src: &PencilArray<S, N, M>,
    dst_pencil: &Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    dst_zero: D,
    stages: usize,
    layout: DistributedLayout,
    check_untimed_none: bool,
    label: &str,
    engine: &mut CpuEngine,
    mut exec: impl FnMut(
        &PencilArray<S, N, M>,
        &mut PencilArray<D, N, M>,
        &MpiFftRunOptions,
        &mut CpuEngine,
    ) -> MpiFftRunReport<N>,
) -> PencilArray<D, N, M>
where
    S: Copy + PartialEq + std::fmt::Debug,
    D: Copy + PartialEq + std::fmt::Debug,
{
    let before = src.as_slice().to_vec();
    let mut out = elem_array(dst_pencil, extra, dst_zero, label);
    let report = exec(src, &mut out, &MpiFftRunOptions::default(), engine);
    if check_untimed_none {
        assert_eq!(report.timing, None, "{label}: untimed reports none");
    }
    assert_eq!(src.as_slice(), before, "{label}: kept its source");
    let mut timed = MpiFftRunOptions::default();
    timed.timing = true;
    for (tag, opts) in [("", Some(timed)), ("overlap ", overlap_run(layout, timed))] {
        if let Some(opts) = opts {
            let mut timed_out = elem_array(dst_pencil, extra, dst_zero, label);
            let r = exec(src, &mut timed_out, &opts, engine);
            assert_eq!(src.as_slice(), before, "{label}: modified source");
            assert_eq!(
                timed_out.as_slice(),
                out.as_slice(),
                "{tag}{label}: numerics changed"
            );
            assert_timing(&r, stages, &format!("{tag}{label}"));
        }
    }
    out
}

/// Runs both real families on one geometry at every normalization.
fn real_case<R: Real, const N: usize, const M: usize>(
    topology: &Arc<MpiTopology<M>>,
    real_shape: [usize; N],
    axes: &[isize],
    extra: &ExtraShape,
    layout: DistributedLayout,
    engine: &mut CpuEngine,
) where
    Complex<R>: Equivalence + TensorScalar,
{
    let (listed, mask) = axes::resolve_axes::<N>(axes);
    let real_axis = *listed.last().unwrap();
    let order = std::iter::once(real_axis).chain((0..N).filter(|&a| mask[a] && a != real_axis));
    let mut complex_shape = real_shape;
    complex_shape[real_axis] = real_shape[real_axis] / 2 + 1;
    let lengths = listed
        .iter()
        .map(|&a| real_shape[a] as f64)
        .product::<f64>();
    let output_lengths: Vec<usize> = listed.iter().map(|&a| real_shape[a]).collect();
    let case = format!(
        "{} N={N} M={M} shape={real_shape:?} axes={axes:?} extra={:?} {layout:?}",
        std::any::type_name::<R>(),
        extra.dimensions()
    );
    let run = MpiFftRunOptions::default();
    let zero = Complex::new(R::zero(), R::zero());
    let signal_at = |batch: usize, x: [usize; N]| signal(batch, x);
    let spectrum_at = |batch: usize, k: [usize; N]| spectrum(batch, k, real_shape, mask);
    let stages = listed.len();

    for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
        let (rfft_scale, irfft_scale) = scales(norm, lengths);
        let options = FftnOptions::default().axes(axes.to_vec()).norm(norm);

        // Real to complex: the canonical input is real.
        let plan = MpiFftPlan::<R, Complex<R>, N, M>::rfftn(
            Pencil::new_default(Arc::clone(topology), real_shape).unwrap(),
            extra.clone(),
            &options,
            layout,
            Ok(engine),
        )
        .unwrap();
        assert_eq!(
            plan.output_pencil().global_shape(),
            &complex_shape,
            "{case}"
        );
        let source = filled_array(plan.input_pencil(), extra, R::zero(), |b, x| {
            real(signal(b, x))
        });
        let mut workspace: MpiFftWorkspace<Complex<R>, N, M, R> =
            plan.allocate_workspace().unwrap();
        let fwd_label = format!("{case} r2c forward {norm:?}");
        let mut spectrum_out = run_dir(
            &source,
            plan.output_pencil(),
            extra,
            zero,
            stages,
            layout,
            true,
            &fwd_label,
            engine,
            |s, out, opts, engine| {
                plan.forward_into(s, out, &mut workspace, opts, engine)
                    .unwrap()
            },
        );
        check_complex(&fwd_label, &mut spectrum_out, |b, k| {
            spectrum_at(b, k) * rfft_scale
        });

        let mut restored = elem_array(plan.input_pencil(), extra, R::zero(), "restored");
        let spectrum_before = spectrum_out.as_slice().to_vec();
        plan.inverse_into(&spectrum_out, &mut restored, &mut workspace, &run, engine)
            .unwrap();
        assert_eq!(
            spectrum_out.as_slice(),
            spectrum_before,
            "{case}: inverse kept its source"
        );
        check_real(
            &format!("{case} r2c round trip {norm:?}"),
            &mut restored,
            signal_at,
        );

        let exact = filled_array(plan.output_pencil(), extra, zero, |b, k| {
            complex(spectrum_at(b, k))
        });
        let inv_label = format!("{case} r2c inverse {norm:?}");
        let mut restored = run_dir(
            &exact,
            plan.input_pencil(),
            extra,
            real(-3.5),
            stages,
            layout,
            false,
            &inv_label,
            engine,
            |s, out, opts, engine| {
                plan.inverse_into(s, out, &mut workspace, opts, engine)
                    .unwrap()
            },
        );
        check_real(&inv_label, &mut restored, |b, x| {
            signal_at(b, x) * irfft_scale * lengths
        });
        unified_layout::assert_route(
            plan.output_pencil(),
            topology,
            complex_shape,
            order.clone(),
            layout.permute_dims,
        );

        // Standalone complex to real: the canonical input is complex.
        let options = options.shape(Some(output_lengths.clone()));
        let plan = MpiFftPlan::<Complex<R>, R, N, M>::irfftn(
            Pencil::new_default(Arc::clone(topology), complex_shape).unwrap(),
            extra.clone(),
            &options,
            layout,
            Ok(engine),
        )
        .unwrap();
        assert_eq!(plan.output_pencil().global_shape(), &real_shape, "{case}");
        let half = filled_array(plan.input_pencil(), extra, zero, |b, k| {
            complex(spectrum_at(b, k))
        });
        let mut workspace = plan.allocate_workspace().unwrap();
        let c2r_fwd = format!("{case} c2r forward {norm:?}");
        let mut output = run_dir(
            &half,
            plan.output_pencil(),
            extra,
            R::zero(),
            stages,
            layout,
            false,
            &c2r_fwd,
            engine,
            |s, out, opts, engine| {
                plan.forward_into(s, out, &mut workspace, opts, engine)
                    .unwrap()
            },
        );
        check_real(&c2r_fwd, &mut output, |b, x| {
            signal_at(b, x) * irfft_scale * lengths
        });

        visit(&mut output, |b, x, v| *v = real(signal(b, x)));
        let c2r_inv = format!("{case} c2r inverse {norm:?}");
        let mut recovered = run_dir(
            &output,
            plan.input_pencil(),
            extra,
            zero,
            stages,
            layout,
            false,
            &c2r_inv,
            engine,
            |s, out, opts, engine| {
                plan.inverse_into(s, out, &mut workspace, opts, engine)
                    .unwrap()
            },
        );
        check_complex(&c2r_inv, &mut recovered, |b, k| {
            spectrum_at(b, k) * rfft_scale
        });
        plan.forward_into(&recovered, &mut output, &mut workspace, &run, engine)
            .unwrap();
        check_real(
            &format!("{case} c2r round trip {norm:?}"),
            &mut output,
            signal_at,
        );
        unified_layout::assert_route(
            plan.output_pencil(),
            topology,
            real_shape,
            order.clone().rev(),
            layout.permute_dims,
        );
    }
}

fn assert_rejected_sentinel<R: Real>(
    res: &Result<(), MpiFftError>,
    out: &[R],
    sentinel: R,
    name: &str,
) {
    if matches!(res, Err(MpiFftError::InvalidSpectrum)) {
        assert!(
            out.iter().all(|&value| value == sentinel),
            "{name}: a rejected run left the output unchanged"
        );
    }
}

fn overlap_spectrum_sentinel<R: Real>(two: &Arc<MpiTopology<2>>, engine: &mut CpuEngine)
where
    Complex<R>: Equivalence + TensorScalar,
{
    let extra = ExtraShape::new(vec![2]).unwrap();
    let layout = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: true,
    };
    let mut run = MpiFftRunOptions::default();
    run.overlap = true;
    let (real_shape, complex_shape) = ([3, 4, 4], [3, 4, 3]);

    fn check_dir<R: Real>(
        src_p: &Arc<Pencil<3, 2>>,
        dst_p: &Arc<Pencil<3, 2>>,
        extra: &ExtraShape,
        label: &str,
        engine: &mut CpuEngine,
        mut exec: impl FnMut(
            &PencilArray<Complex<R>, 3, 2>,
            &mut PencilArray<R, 3, 2>,
            &mut CpuEngine,
        ) -> Result<MpiFftRunReport<3>, MpiFftError>,
    ) {
        let sentinel = real::<R>(-7.25);
        let bad = elem_array(
            src_p,
            extra,
            Complex::new(real::<R>(f64::NAN), R::zero()),
            label,
        );
        let mut dst = elem_array(dst_p, extra, sentinel, label);
        let res = exec(&bad, &mut dst, engine).map(|_| ());
        assert!(
            matches!(res, Err(MpiFftError::InvalidSpectrum)),
            "{label}: accepted a NaN DC plane"
        );
        assert_rejected_sentinel(&res, dst.as_slice(), sentinel, label);
        let good = elem_array(src_p, extra, Complex::new(R::zero(), R::zero()), label);
        exec(&good, &mut dst, engine).expect("the accepted overlapped run failed");
    }

    let r2c = MpiFftPlan::<R, Complex<R>, 3, 2>::rfftn(
        Pencil::new_default(Arc::clone(two), real_shape).unwrap(),
        extra.clone(),
        &FftnOptions::default(),
        layout,
        Ok(engine),
    )
    .unwrap();
    let mut r2c_ws = r2c.allocate_workspace().unwrap();
    check_dir(
        r2c.output_pencil(),
        r2c.input_pencil(),
        &extra,
        "overlapped r2c inverse",
        engine,
        |s, d, engine| r2c.inverse_into(s, d, &mut r2c_ws, &run, engine),
    );

    let c2r = MpiFftPlan::<Complex<R>, R, 3, 2>::irfftn(
        Pencil::new_default(Arc::clone(two), complex_shape).unwrap(),
        extra.clone(),
        &FftnOptions::default().shape(Some(real_shape.to_vec())),
        layout,
        Ok(engine),
    )
    .unwrap();
    let mut c2r_ws = c2r.allocate_workspace().unwrap();
    check_dir(
        c2r.input_pencil(),
        c2r.output_pencil(),
        &extra,
        "overlapped c2r forward",
        engine,
        |s, d, engine| c2r.forward_into(s, d, &mut c2r_ws, &run, engine),
    );
}

fn matrix<R: Real>(
    one: &Arc<MpiTopology<1>>,
    two: &Arc<MpiTopology<2>>,
    ranks: usize,
    engine: &mut CpuEngine,
) where
    Complex<R>: Equivalence + TensorScalar,
{
    let scalar = ExtraShape::scalar();
    let batches = ExtraShape::new(vec![2, 3]).unwrap();
    let two_extra = ExtraShape::new(vec![2]).unwrap();
    let empty = ExtraShape::new(vec![0]).unwrap();
    let full = 2 * ranks;
    for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        for permute_dims in [true, false] {
            let layout = DistributedLayout {
                transpose_method,
                permute_dims,
            };
            for (shape, axes, extra) in [
                ([3, 4, full], &[][..], &batches),
                ([5, 2, full], &[2isize, -3], &scalar),
                ([2, 5, 3], &[0, 2, 1], &two_extra),
                ([1, 3, 2], &[0], &batches),
                ([2, 3, 6], &[-1], &scalar),
            ] {
                real_case::<R, 3, 1>(one, shape, axes, extra, layout, engine);
            }
            for n in [1, 2, 5, 6] {
                real_case::<R, 3, 2>(two, [2, 3, n], &[], &batches, layout, engine);
                real_case::<R, 3, 2>(two, [n, 2, 3], &[1, 2, 0], &scalar, layout, engine);
            }
            real_case::<R, 3, 2>(two, [1, 2, 3], &[], &empty, layout, engine);
            real_case::<R, 4, 1>(one, [2, 5, 2, 3], &[3, 1], &scalar, layout, engine);
        }
    }
}

/// Changes one element of the exact half spectrum, given its batch and
/// logical global index.
type Edit<'a, R> = &'a dyn Fn(usize, [usize; 3], &mut Complex<R>);

/// The lowest rank whose local data in `pencil` holds the real-axis DC bins.
fn lowest_owner(topology: &Arc<MpiTopology<2>>, rank: i32, pencil: &Pencil<3, 2>) -> i32 {
    let owns = pencil.local_len() > 0 && pencil.local_ranges()[2].start == 0;
    let mine = if owns { rank } else { i32::MAX };
    let mut lowest = i32::MAX;
    topology
        .communicator()
        .all_reduce_into(&mine, &mut lowest, SystemOperation::min());
    assert_ne!(lowest, i32::MAX, "some rank owns a DC bin");
    lowest
}

fn unchanged<R: Real>(actual: &[Complex<R>], expected: &[Complex<R>]) -> bool {
    let same = |a: R, b: R| a == b || (a.into().is_nan() && b.into().is_nan());
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| same(a.re, e.re) && same(a.im, e.im))
}

/// The `InvalidSpectrum` contract of both constructions: accepted noise,
/// a rejection decided on the lowest DC owner's data alone, the sentinel
/// output, workspace reuse, the unchecked final bin of an odd length, and the
/// absolute tolerance in input units at every normalization.
fn spectrum_checks<R: Real>(two: &Arc<MpiTopology<2>>, rank: i32, engine: &mut CpuEngine)
where
    Complex<R>: Equivalence + TensorScalar,
{
    let run = MpiFftRunOptions::default();
    let extra = ExtraShape::new(vec![2]).unwrap();
    let zero = Complex::new(R::zero(), R::zero());
    let sentinel: R = real(-7.25);
    // `[transverse, transverse, real]`; the real axis is the last spatial axis
    // and transverse axes run before the boundary in both constructions.
    for n in [1usize, 4, 5] {
        let real_shape = [3, 4, n];
        let complex_shape = [3, 4, n / 2 + 1];
        let mask = [true; 3];
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let options = FftnOptions::default().norm(norm);
            let r2c = MpiFftPlan::<R, Complex<R>, 3, 2>::rfftn(
                Pencil::new_default(Arc::clone(two), real_shape).unwrap(),
                extra.clone(),
                &options,
                DistributedLayout::default(),
                Ok(engine),
            )
            .unwrap();
            let c2r = MpiFftPlan::<Complex<R>, R, 3, 2>::irfftn(
                Pencil::new_default(Arc::clone(two), complex_shape).unwrap(),
                extra.clone(),
                &options.clone().shape(Some(real_shape.to_vec())),
                DistributedLayout::default(),
                Ok(engine),
            )
            .unwrap();
            let mut r2c_ws = r2c.allocate_workspace().unwrap();
            let mut c2r_ws = c2r.allocate_workspace().unwrap();
            let case = format!("{} n={n} {norm:?}", std::any::type_name::<R>());
            let mut run_both = |accept: bool,
                                name: &str,
                                r2c_src: &PencilArray<Complex<R>, 3, 2>,
                                c2r_src: &PencilArray<Complex<R>, 3, 2>,
                                engine: &mut CpuEngine| {
                let mut r2c_out = elem_array(r2c.input_pencil(), &extra, sentinel, name);
                let mut c2r_out = elem_array(c2r.output_pencil(), &extra, sentinel, name);
                let (r2c_before, c2r_before) =
                    (r2c_src.as_slice().to_vec(), c2r_src.as_slice().to_vec());
                let results = [
                    r2c.inverse_into(r2c_src, &mut r2c_out, &mut r2c_ws, &run, engine)
                        .map(|_| ()),
                    c2r.forward_into(c2r_src, &mut c2r_out, &mut c2r_ws, &run, engine)
                        .map(|_| ()),
                ];
                assert!(
                    unchanged(r2c_src.as_slice(), &r2c_before)
                        && unchanged(c2r_src.as_slice(), &c2r_before),
                    "{name}: source kept"
                );
                for (result, output) in results.iter().zip([r2c_out.as_slice(), c2r_out.as_slice()])
                {
                    assert_rejected_sentinel(result, output, sentinel, name);
                    if accept {
                        assert!(result.is_ok(), "{case} {name}: {result:?}");
                    } else {
                        assert!(
                            matches!(result, Err(MpiFftError::InvalidSpectrum)),
                            "{case} {name}: {result:?}"
                        );
                    }
                }
            };
            let fill = |plan_pencil: &Arc<Pencil<3, 2>>, edit: Edit<'_, R>| {
                filled_array(plan_pencil, &extra, zero, |batch, k| {
                    let mut value = complex(spectrum(batch, k, real_shape, mask));
                    edit(batch, k, &mut value);
                    value
                })
            };

            let eps = 16.0
                * if size_of::<R>() == 4 {
                    f32::EPSILON as f64
                } else {
                    f64::EPSILON
                };
            let noisy = |_: usize, k: [usize; 3], value: &mut Complex<R>| {
                if k[2] == 0 {
                    let magnitude: f64 = value.re.into();
                    value.im = value.im + real::<R>(eps * magnitude.abs().max(1.0));
                }
            };
            run_both(
                true,
                "accepted noise",
                &fill(r2c.output_pencil(), &noisy),
                &fill(c2r.input_pencil(), &noisy),
                engine,
            );

            for (name, bad) in [
                ("imaginary", Complex::new(0.0, 1e3)),
                ("non-finite", Complex::new(f64::NAN, 0.0)),
            ] {
                let corrupted = |pencil: &Arc<Pencil<3, 2>>| {
                    let owner = lowest_owner(two, rank, pencil);
                    let done = std::cell::Cell::new(false);
                    let corrupt = |batch: usize, k: [usize; 3], value: &mut Complex<R>| {
                        if rank == owner && batch == 1 && k[2] == 0 && !done.replace(true) {
                            *value = *value + complex(bad);
                        }
                    };
                    let array = fill(pencil, &corrupt);
                    assert_eq!(
                        done.get(),
                        rank == owner,
                        "{case}: one rank corrupted one bin"
                    );
                    array
                };
                run_both(
                    false,
                    name,
                    &corrupted(r2c.output_pencil()),
                    &corrupted(c2r.input_pencil()),
                    engine,
                );
                let clean = |_: usize, _: [usize; 3], _: &mut Complex<R>| {};
                run_both(
                    true,
                    "rerun after a rejection",
                    &fill(r2c.output_pencil(), &clean),
                    &fill(c2r.input_pencil(), &clean),
                    engine,
                );
            }

            if n % 2 == 1 && n > 1 {
                let last = n / 2;
                let odd = |_: usize, k: [usize; 3], value: &mut Complex<R>| {
                    if k[2] == last {
                        value.im = value.im + real::<R>(1e3);
                    }
                };
                run_both(
                    true,
                    "odd final bin",
                    &fill(r2c.output_pencil(), &odd),
                    &fill(c2r.input_pencil(), &odd),
                    engine,
                );
            }

            let depth = 1.0 + 2.0 + 2.0; // 1 + ceil(log2(3)) + ceil(log2(4))
            let transverse = 3.0 * 4.0;
            let tiny = if size_of::<R>() == 4 {
                f64::from(f32::from_bits(1))
            } else {
                f64::from_bits(1)
            };
            let absolute = 128.0 * tiny * depth * transverse;
            for (factor, accept) in [(0.5, true), (2.0, false)] {
                let value = factor * absolute;
                let edit = |batch: usize, k: [usize; 3], slot: &mut Complex<R>| {
                    *slot = if batch == 0 && k == [0, 1, 0] {
                        Complex::new(R::zero(), real(value))
                    } else {
                        zero
                    };
                };
                run_both(
                    accept,
                    &format!("absolute tolerance x{factor}"),
                    &fill(r2c.output_pencil(), &edit),
                    &fill(c2r.input_pencil(), &edit),
                    engine,
                );
            }
        }
    }
}

/// Rank-local option errors and descriptor mismatches fail on every rank.
fn agreement_checks(one: &Arc<MpiTopology<1>>, rank: i32, ranks: usize, engine: &mut CpuEngine) {
    let extra = ExtraShape::scalar();
    let complex_shape = [4, 3, ranks];
    let new_c2r = |options: &FftnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<Complex<f64>, f64, 3, 1>::irfftn(
            Pencil::new_default(Arc::clone(one), complex_shape).unwrap(),
            extra.clone(),
            options,
            DistributedLayout::default(),
            Ok(engine),
        )
    };
    let new_r2c = |options: &FftnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
            Pencil::new_default(Arc::clone(one), [4, 3, ranks]).unwrap(),
            extra.clone(),
            options,
            DistributedLayout::default(),
            Ok(engine),
        )
    };
    let c2r = |shape: Vec<usize>| FftnOptions::default().axes(vec![2, 0]).shape(Some(shape));

    for bad_shape in [FftnOptions::default(), c2r(vec![4]), c2r(vec![ranks, 0])] {
        assert!(matches!(
            new_c2r(&bad_shape, engine),
            Err(MpiFftError::InvalidShape)
        ));
    }
    for padded in [c2r(vec![ranks, 8]), c2r(vec![ranks + 1, 6])] {
        assert!(matches!(
            new_c2r(&padded, engine),
            Err(MpiFftError::Unsupported("a padded or cropped transform"))
        ));
    }
    assert!(matches!(
        new_c2r(&c2r(vec![ranks, 6]).axes(vec![2, 2]), engine),
        Err(MpiFftError::DuplicateAxes { axis: 2 })
    ));
    assert!(matches!(
        new_r2c(
            &FftnOptions::default().shape(Some(vec![4, 3, ranks])),
            engine
        ),
        Err(MpiFftError::Unsupported("a padded or cropped transform"))
    ));
    assert!(matches!(
        new_r2c(&FftnOptions::default().axes(vec![3]), engine),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    let even = c2r(vec![ranks, 6]);
    let odd = c2r(vec![ranks, 7]);
    assert_eq!(
        new_c2r(&even, engine)
            .unwrap()
            .output_pencil()
            .global_shape(),
        &[6, 3, ranks]
    );
    assert_eq!(
        new_c2r(&odd, engine)
            .unwrap()
            .output_pencil()
            .global_shape(),
        &[7, 3, ranks]
    );

    let local = if rank == 0 {
        FftnOptions::default().axes(vec![2, 0])
    } else {
        even.clone()
    };
    match new_c2r(&local, engine) {
        Err(MpiFftError::InvalidShape) => assert_eq!(rank, 0),
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => assert_ne!(rank, 0),
        other => panic!("unexpected one-rank shape result: {:?}", other.err()),
    }
    if ranks > 1 {
        mismatch::assert_descriptor_mismatch(
            new_c2r(if rank == 0 { &even } else { &odd }, engine),
            "real length parity",
        );
        mismatch::assert_descriptor_mismatch(
            new_c2r(
                &if rank == 0 {
                    even.clone()
                } else {
                    even.clone().norm(FftNorm::Ortho)
                },
                engine,
            ),
            "norm",
        );
        let real_axis = if rank == 0 {
            FftnOptions::default().axes(vec![1, 2])
        } else {
            FftnOptions::default().axes(vec![2, 1])
        };
        mismatch::assert_descriptor_mismatch(new_r2c(&real_axis, engine), "real axis");
        let family = if rank == 0 {
            new_r2c(&FftnOptions::default(), engine).map(|_| ())
        } else {
            MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Pencil::new_default(Arc::clone(one), [4, 3, ranks]).unwrap(),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(engine),
            )
            .map(|_| ())
        };
        mismatch::assert_descriptor_mismatch(family, "family");
    }

    let plan = new_c2r(&even, engine).unwrap();
    let other = new_c2r(&even, engine).unwrap();
    let source = elem_array(
        plan.input_pencil(),
        &extra,
        Complex::new(1.0, 0.0),
        "source",
    );
    let mut output = elem_array(plan.output_pencil(), &extra, 0.0, "output");
    let mut foreign = other.allocate_workspace().unwrap();
    assert!(matches!(
        plan.forward_into(
            &source,
            &mut output,
            &mut foreign,
            &MpiFftRunOptions::default(),
            engine,
        ),
        Err(MpiFftError::Fft(FftError::WorkspaceMismatch))
    ));
    let mut workspace = plan.allocate_workspace().unwrap();
    let mut timing = MpiFftRunOptions::default();
    timing.timing = true;
    let mut untimed = elem_array(plan.output_pencil(), &extra, 0.0, "untimed");
    plan.forward_into(
        &source,
        &mut untimed,
        &mut workspace,
        &MpiFftRunOptions::default(),
        engine,
    )
    .unwrap();
    let report = plan
        .forward_into(&source, &mut output, &mut workspace, &timing, engine)
        .unwrap();
    assert_eq!(
        output.as_slice(),
        untimed.as_slice(),
        "timing changed the complex-to-real numerics"
    );
    assert_timing(&report, 2, "complex-to-real timing");
}

/// Runs the real-plan matrix, one MPI binary per invocation.
#[test]
fn distributed_unified_real_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let ranks = usize::try_from(world.size()).unwrap();
        let rank = world.rank();
        let one = MpiTopology::<1>::new(&world, [ranks]).unwrap();
        let two = MpiTopology::<2>::new(
            &world,
            match ranks {
                1 => [1, 1],
                4 => [2, 2],
                6 => [2, 3],
                _ => panic!("run with 1, 4 or 6 MPI ranks"),
            },
        )
        .unwrap();
        let mut engine = CpuEngine::serial();
        agreement_checks(&one, rank, ranks, &mut engine);
        spectrum_checks::<f64>(&two, rank, &mut engine);
        spectrum_checks::<f32>(&two, rank, &mut engine);
        overlap_spectrum_sentinel::<f64>(&two, &mut engine);
        overlap_spectrum_sentinel::<f32>(&two, &mut engine);
        matrix::<f64>(&one, &two, ranks, &mut engine);
        matrix::<f32>(&one, &two, ranks, &mut engine);
    }
    drop(universe);
}
