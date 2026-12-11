//! Numerics and collective contracts of the unified distributed R2C and
//! standalone C2R plans.
//!
//! One MPI binary per invocation: the single test initializes MPI once and
//! drops every topology and array before the universe is released. Run it with
//! `mpiexec --oversubscribe -n {1,4,6} ... --test-threads=1`.
//!
//! Values are compared through their logical global indices, never by buffer
//! order: the expected spectrum is a direct negative-sign DFT of an analytic
//! real signal, not another FFT plan. Each comparison is relative to the
//! largest local expected magnitude, with a floor of one: `1e-10` for `f64`
//! and `1e-4` for `f32`.

use std::{f64::consts::TAU, sync::Arc, time::Duration};

use mpi::{collective::SystemOperation, datatype::Equivalence, traits::*};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    AxisSelection, C2rPlan, Complex, DistributedLayout, FftError, FftNorm, FftReal, FftnOptions,
    MpiFftError, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace, R2cPlan,
    TransposeMethod,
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
    for (offset, value) in array.as_mut_slice().iter_mut().enumerate() {
        let mut linear = offset % pencil.local_len();
        let mut global = [0; N];
        for axis in pencil.permutation().axes() {
            let a = axis.index();
            let length = pencil.local_shape_logical()[a];
            global[a] = pencil.local_ranges()[a].start + linear % length;
            linear /= length;
        }
        f(offset / pencil.local_len(), global, value);
    }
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
    let mut sum = Complex::new(0.0, 0.0);
    for mut linear in 0..shape.iter().product() {
        let mut x = k;
        for a in 0..N {
            x[a] = linear % shape[a];
            linear /= shape[a];
        }
        if (0..N).any(|a| !mask[a] && x[a] != k[a]) {
            continue;
        }
        let phase = -TAU
            * (0..N)
                .filter(|&a| mask[a])
                .map(|a| (k[a] * x[a]) as f64 / shape[a] as f64)
                .sum::<f64>();
        sum += signal(batch, x) * Complex::new(phase.cos(), phase.sin());
    }
    sum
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

/// Resolves `axes` like the plan: negative from `N`, empty for every axis, and
/// the last listed axis is the real axis.
fn resolve<const N: usize>(axes: &[isize]) -> (Vec<usize>, [bool; N]) {
    let listed: Vec<usize> = if axes.is_empty() {
        (0..N).collect()
    } else {
        axes.iter()
            .map(|&axis| usize::try_from(if axis < 0 { axis + N as isize } else { axis }).unwrap())
            .collect()
    };
    let mut mask = [false; N];
    for &axis in &listed {
        mask[axis] = true;
    }
    (listed, mask)
}

/// Asserts the timing structure of one real run: one FFT phase per route
/// stage, the transition between stages `i` and `i + 1` in slot `i`, and the
/// input and output redistributions left out of the slots.
fn assert_timing<const N: usize>(report: &MpiFftRunReport<N>, stages: usize, case: &str) {
    let timing = report
        .timing
        .as_ref()
        .unwrap_or_else(|| panic!("{case}: the run reported no timing"));
    assert_eq!(timing.stages.len(), stages, "{case}: active slot count");
    let mut slots = Duration::ZERO;
    for (index, slot) in timing.stages.iter().enumerate() {
        assert_eq!(
            slot.fft_calls, 1,
            "{case}: slot {index} holds one FFT phase"
        );
        assert_eq!(
            slot.transition_calls,
            u64::from(index + 1 < stages),
            "{case}: slot {index} holds only the transition before its stage"
        );
        slots += slot.total;
    }
    assert!(
        slots <= timing.total,
        "{case}: the slots exceed the run total"
    );
}

/// Overlapped runs of both real families on a point-to-point route.
///
/// Only a point-to-point route accepts the option, so the caller guards this.
fn overlap_runs(layout: DistributedLayout) -> bool {
    layout.transpose_method == TransposeMethod::PointToPoint
}

/// Runs both real families on one geometry at every normalization.
fn real_case<R: Real, const N: usize, const M: usize>(
    topology: &Arc<MpiTopology<M>>,
    real_shape: [usize; N],
    axes: &[isize],
    extra: &ExtraShape,
    layout: DistributedLayout,
) where
    Complex<R>: Equivalence + TensorScalar,
{
    let (listed, mask) = resolve::<N>(axes);
    let real_axis = *listed.last().unwrap();
    let n = real_shape[real_axis];
    let mut complex_shape = real_shape;
    complex_shape[real_axis] = n / 2 + 1;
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
    let signal_at = |batch: usize, x: [usize; N]| signal(batch, x);
    let spectrum_at = |batch: usize, k: [usize; N]| spectrum(batch, k, real_shape, mask);

    for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
        let (rfft_scale, irfft_scale) = scales(norm, lengths);
        let options = FftnOptions::default().axes(axes.to_vec()).norm(norm);

        // Real to complex: the canonical input is real.
        let plan = MpiFftPlan::<R, Complex<R>, N, M>::rfftn(
            Pencil::new_default(Arc::clone(topology), real_shape).unwrap(),
            extra.clone(),
            &options,
            layout,
        )
        .unwrap();
        assert_eq!(
            plan.output_pencil().global_shape(),
            &complex_shape,
            "{case}"
        );
        let mut source =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), R::zero()).unwrap();
        visit(&mut source, |batch, x, value| {
            *value = real(signal(batch, x))
        });
        let before = source.as_slice().to_vec();
        let zero = Complex::new(R::zero(), R::zero());
        let mut spectrum_out =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
        let mut workspace: MpiFftWorkspace<Complex<R>, N, M, R> =
            plan.allocate_workspace().unwrap();
        let report = plan
            .forward_into(&source, &mut spectrum_out, &mut workspace, &run)
            .unwrap();
        assert_eq!(
            report.timing, None,
            "{case}: a run without timing reports none"
        );
        assert_eq!(source.as_slice(), before, "{case}: forward kept its source");
        check_complex(
            &format!("{case} r2c forward {norm:?}"),
            &mut spectrum_out,
            |b, k| spectrum_at(b, k) * rfft_scale,
        );
        // Timing: one slot per route stage, the same numerics, and the run total
        // covering the call.
        let mut timed_run = MpiFftRunOptions::default();
        timed_run.timing = true;
        let mut timed_out =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
        let report = plan
            .forward_into(&source, &mut timed_out, &mut workspace, &timed_run)
            .unwrap();
        assert_eq!(
            timed_out.as_slice(),
            spectrum_out.as_slice(),
            "{case}: timing changed the R2C forward numerics"
        );
        assert_timing(
            &report,
            listed.len(),
            &format!("{case} r2c forward {norm:?}"),
        );
        // The same run with the boundary inside the initial point-to-point
        // transition: the stage runs while the real payload's sends are still
        // in flight, and the spectrum does not change.
        if overlap_runs(layout) {
            let mut overlap_run = timed_run;
            overlap_run.overlap = true;
            let mut overlapped_out =
                PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
            let report = plan
                .forward_into(&source, &mut overlapped_out, &mut workspace, &overlap_run)
                .unwrap();
            assert_eq!(
                overlapped_out.as_slice(),
                spectrum_out.as_slice(),
                "{case}: overlap changed the R2C forward numerics"
            );
            assert_eq!(
                source.as_slice(),
                before.as_slice(),
                "{case}: the overlapped R2C forward modified its source"
            );
            assert_timing(
                &report,
                listed.len(),
                &format!("{case} overlap r2c forward {norm:?}"),
            );
        }
        let mut restored =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), R::zero()).unwrap();
        let spectrum_before = spectrum_out.as_slice().to_vec();
        plan.inverse_into(&spectrum_out, &mut restored, &mut workspace, &run)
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
        // The inverse alone, on the exact half spectrum.
        let mut exact =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
        visit(&mut exact, |batch, k, value| {
            *value = complex(spectrum_at(batch, k))
        });
        plan.inverse_into(&exact, &mut restored, &mut workspace, &run)
            .unwrap();
        check_real(
            &format!("{case} r2c inverse {norm:?}"),
            &mut restored,
            |b, x| signal_at(b, x) * irfft_scale * lengths,
        );
        // The inverse passes the spectrum agreement before the boundary, and
        // that must not drop the timing of the stages before it.
        let mut timed_restored =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), R::zero()).unwrap();
        let report = plan
            .inverse_into(&exact, &mut timed_restored, &mut workspace, &timed_run)
            .unwrap();
        assert_eq!(
            timed_restored.as_slice(),
            restored.as_slice(),
            "{case}: timing changed the R2C inverse numerics"
        );
        assert_timing(
            &report,
            listed.len(),
            &format!("{case} r2c inverse {norm:?}"),
        );
        // The inverse overlaps its transverse complex stages only: the
        // spectrum check and the real boundary stay after the transport.
        if overlap_runs(layout) {
            let mut overlap_run = timed_run;
            overlap_run.overlap = true;
            let mut overlapped_restored =
                PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), R::zero())
                    .unwrap();
            let report = plan
                .inverse_into(
                    &exact,
                    &mut overlapped_restored,
                    &mut workspace,
                    &overlap_run,
                )
                .unwrap();
            assert_eq!(
                overlapped_restored.as_slice(),
                restored.as_slice(),
                "{case}: overlap changed the R2C inverse numerics"
            );
            assert_timing(
                &report,
                listed.len(),
                &format!("{case} overlap r2c inverse {norm:?}"),
            );
        }
        if norm == FftNorm::Backward && layout == DistributedLayout::default() {
            let legacy = R2cPlan::<R, N, M>::from_pencil_with_reduction_axis(
                Pencil::new_default(Arc::clone(topology), real_shape).unwrap(),
                extra.clone(),
                AxisSelection::from_indices(listed.iter().copied()).unwrap(),
                real_axis,
            )
            .unwrap();
            assert!(
                plan.output_pencil().same_layout(legacy.output_pencil()),
                "{case}: the R2C route matches the legacy route"
            );
        }

        // Standalone complex to real: the canonical input is complex.
        let options = options.shape(Some(output_lengths.clone()));
        let plan = MpiFftPlan::<Complex<R>, R, N, M>::irfftn(
            Pencil::new_default(Arc::clone(topology), complex_shape).unwrap(),
            extra.clone(),
            &options,
            layout,
        )
        .unwrap();
        assert_eq!(plan.output_pencil().global_shape(), &real_shape, "{case}");
        let mut half =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
        visit(&mut half, |batch, k, value| {
            *value = complex(spectrum_at(batch, k))
        });
        let before = half.as_slice().to_vec();
        let mut output =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), R::zero()).unwrap();
        let mut workspace = plan.allocate_workspace().unwrap();
        plan.forward_into(&half, &mut output, &mut workspace, &run)
            .unwrap();
        assert_eq!(
            half.as_slice(),
            before,
            "{case}: C2R forward kept its source"
        );
        check_real(
            &format!("{case} c2r forward {norm:?}"),
            &mut output,
            |b, x| signal_at(b, x) * irfft_scale * lengths,
        );
        // The complex-to-real direction agrees the run before the spectrum
        // check and only then writes the real side.
        let mut timed_output =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), R::zero()).unwrap();
        let report = plan
            .forward_into(&half, &mut timed_output, &mut workspace, &timed_run)
            .unwrap();
        assert_eq!(
            timed_output.as_slice(),
            output.as_slice(),
            "{case}: timing changed the C2R forward numerics"
        );
        assert_timing(
            &report,
            listed.len(),
            &format!("{case} c2r forward {norm:?}"),
        );
        // The complex-to-real direction overlaps its transverse stages and
        // keeps the spectrum check and the real boundary after the transport.
        if overlap_runs(layout) {
            let mut overlap_run = timed_run;
            overlap_run.overlap = true;
            let mut overlapped_output =
                PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), R::zero())
                    .unwrap();
            let report = plan
                .forward_into(&half, &mut overlapped_output, &mut workspace, &overlap_run)
                .unwrap();
            assert_eq!(
                overlapped_output.as_slice(),
                output.as_slice(),
                "{case}: overlap changed the C2R forward numerics"
            );
            assert_eq!(
                half.as_slice(),
                before.as_slice(),
                "{case}: the overlapped C2R forward modified its source"
            );
            assert_timing(
                &report,
                listed.len(),
                &format!("{case} overlap c2r forward {norm:?}"),
            );
        }
        visit(&mut output, |batch, x, value| {
            *value = real(signal(batch, x))
        });
        let mut recovered =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
        let report = plan
            .inverse_into(&output, &mut recovered, &mut workspace, &timed_run)
            .unwrap();
        assert_timing(
            &report,
            listed.len(),
            &format!("{case} c2r inverse {norm:?}"),
        );
        // The boundary of this direction reads the caller's real input, so it
        // runs before any transport; the transverse stages after it overlap.
        if overlap_runs(layout) {
            let mut overlap_run = timed_run;
            overlap_run.overlap = true;
            let mut overlapped_recovered =
                PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
            let report = plan
                .inverse_into(
                    &output,
                    &mut overlapped_recovered,
                    &mut workspace,
                    &overlap_run,
                )
                .unwrap();
            assert_eq!(
                overlapped_recovered.as_slice(),
                recovered.as_slice(),
                "{case}: overlap changed the C2R inverse numerics"
            );
            assert_timing(
                &report,
                listed.len(),
                &format!("{case} overlap c2r inverse {norm:?}"),
            );
        }
        check_complex(
            &format!("{case} c2r inverse {norm:?}"),
            &mut recovered,
            |b, k| spectrum_at(b, k) * rfft_scale,
        );
        plan.forward_into(&recovered, &mut output, &mut workspace, &run)
            .unwrap();
        check_real(
            &format!("{case} c2r round trip {norm:?}"),
            &mut output,
            signal_at,
        );
        if norm == FftNorm::Backward && layout == DistributedLayout::default() {
            let legacy = C2rPlan::<R, N, M>::from_pencil_with_reduction_axis(
                Pencil::new_default(Arc::clone(topology), complex_shape).unwrap(),
                n,
                extra.clone(),
                AxisSelection::from_indices(listed.iter().copied()).unwrap(),
                real_axis,
            )
            .unwrap();
            assert!(
                plan.output_pencil().same_layout(legacy.output_pencil()),
                "{case}: the C2R route matches the legacy route"
            );
        }
    }
}

/// Both real constructions under overlap keep the rejected-spectrum
/// contract: a rejected DC or Nyquist plane leaves the real output exactly as
/// the caller left it, in the complex-to-real direction of either plan.
fn overlap_spectrum_sentinel<R: Real>(two: &Arc<MpiTopology<2>>)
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
    let real_shape = [3, 4, 4];
    let complex_shape = [3, 4, 3];
    let sentinel = real::<R>(-7.25);
    let nan = Complex::new(real::<R>(f64::NAN), R::zero());

    let r2c = MpiFftPlan::<R, Complex<R>, 3, 2>::rfftn(
        Pencil::new_default(Arc::clone(two), real_shape).unwrap(),
        extra.clone(),
        &FftnOptions::default(),
        layout,
    )
    .unwrap();
    let c2r = MpiFftPlan::<Complex<R>, R, 3, 2>::irfftn(
        Pencil::new_default(Arc::clone(two), complex_shape).unwrap(),
        extra.clone(),
        &FftnOptions::default().shape(Some(real_shape.to_vec())),
        layout,
    )
    .unwrap();

    // The complex-to-real direction of the real-to-complex plan.
    let mut ws = r2c.allocate_workspace().unwrap();
    let bad = PencilArray::from_elem(r2c.output_pencil().clone(), extra.clone(), nan).unwrap();
    let mut dst =
        PencilArray::from_elem(r2c.input_pencil().clone(), extra.clone(), sentinel).unwrap();
    let before = dst.as_slice().to_vec();
    assert!(
        matches!(
            r2c.inverse_into(&bad, &mut dst, &mut ws, &run),
            Err(MpiFftError::InvalidSpectrum)
        ),
        "the overlapped real-to-complex inverse accepted a NaN DC plane"
    );
    assert!(
        unchanged(dst.as_slice(), &before),
        "the rejected overlapped real-to-complex inverse rewrote its real output"
    );
    // The workspace still runs the accepted case after the rejection.
    let zero = Complex::new(R::zero(), R::zero());
    let good = PencilArray::from_elem(r2c.output_pencil().clone(), extra.clone(), zero).unwrap();
    plan_expect_ok(r2c.inverse_into(&good, &mut dst, &mut ws, &run));

    // The same direction of the standalone complex-to-real plan.
    let mut ws = c2r.allocate_workspace().unwrap();
    let bad = PencilArray::from_elem(c2r.input_pencil().clone(), extra.clone(), nan).unwrap();
    let mut dst =
        PencilArray::from_elem(c2r.output_pencil().clone(), extra.clone(), sentinel).unwrap();
    let before = dst.as_slice().to_vec();
    assert!(
        matches!(
            c2r.forward_into(&bad, &mut dst, &mut ws, &run),
            Err(MpiFftError::InvalidSpectrum)
        ),
        "the overlapped complex-to-real forward accepted a NaN DC plane"
    );
    assert!(
        unchanged(dst.as_slice(), &before),
        "the rejected overlapped complex-to-real forward rewrote its real output"
    );
    let good = PencilArray::from_elem(c2r.input_pencil().clone(), extra.clone(), zero).unwrap();
    plan_expect_ok(c2r.forward_into(&good, &mut dst, &mut ws, &run));
}

/// Asserts a run succeeded, printing the report only on failure.
fn plan_expect_ok<const N: usize>(result: Result<MpiFftRunReport<N>, MpiFftError>) {
    if let Err(error) = result {
        panic!("the accepted overlapped run failed: {error}");
    }
}

fn matrix<R: Real>(one: &Arc<MpiTopology<1>>, two: &Arc<MpiTopology<2>>, ranks: usize)
where
    Complex<R>: Equivalence + TensorScalar,
{
    let scalar = ExtraShape::scalar();
    let batches = ExtraShape::new(vec![2, 3]).unwrap();
    let empty = ExtraShape::new(vec![0]).unwrap();
    // A decomposed extent of `2 * ranks` gives every rank data in both the
    // real and the half-spectrum layout, so this case compares every rank.
    let full = 2 * ranks;
    for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        for permute_dims in [true, false] {
            let layout = DistributedLayout {
                transpose_method,
                permute_dims,
            };
            // The default axes: the real axis is the decomposed last axis, so
            // the real data moves over MPI before the boundary.
            real_case::<R, 3, 1>(one, [3, 4, full], &[], &batches, layout);
            // A negative real axis that is already local: no real staging.
            real_case::<R, 3, 1>(one, [5, 2, full], &[2, -3], &scalar, layout);
            // A real axis that is neither the smallest nor the largest selected
            // axis, with an odd length.
            real_case::<R, 3, 1>(
                one,
                [2, 5, 3],
                &[0, 2, 1],
                &ExtraShape::new(vec![2]).unwrap(),
                layout,
            );
            // Only the real axis, local and of length one.
            real_case::<R, 3, 1>(one, [1, 3, 2], &[0], &batches, layout);
            // Only the decomposed real axis: a single stage after a moving
            // initial transition.
            real_case::<R, 3, 1>(one, [2, 3, 6], &[-1], &scalar, layout);
            // Two decomposed axes, every length one, odd and even real
            // length, a zero extra count and ranks without data.
            for n in [1, 2, 5, 6] {
                real_case::<R, 3, 2>(two, [2, 3, n], &[], &batches, layout);
                real_case::<R, 3, 2>(two, [n, 2, 3], &[1, 2, 0], &scalar, layout);
            }
            real_case::<R, 3, 2>(two, [1, 2, 3], &[], &empty, layout);
            // Four spatial axes with a partial selection.
            real_case::<R, 4, 1>(one, [2, 5, 2, 3], &[3, 1], &scalar, layout);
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

/// Element-wise equality that also matches a NaN with a NaN.
#[allow(clippy::eq_op)]
fn unchanged<T: PartialEq>(actual: &[T], expected: &[T]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| a == e || (a != a && e != e))
}

/// The `InvalidSpectrum` contract of both constructions: accepted noise,
/// a rejection decided on rank 0's data alone, the sentinel output, the reuse
/// of the workspace, the unchecked final bin of an odd length, and the
/// absolute tolerance in input units at every normalization.
fn spectrum_checks<R: Real>(two: &Arc<MpiTopology<2>>, rank: i32)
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
            )
            .unwrap();
            let c2r = MpiFftPlan::<Complex<R>, R, 3, 2>::irfftn(
                Pencil::new_default(Arc::clone(two), complex_shape).unwrap(),
                extra.clone(),
                &options.clone().shape(Some(real_shape.to_vec())),
                DistributedLayout::default(),
            )
            .unwrap();
            let mut r2c_ws = r2c.allocate_workspace().unwrap();
            let mut c2r_ws = c2r.allocate_workspace().unwrap();
            // Both constructions run the same C2R direction, so a spectrum is
            // accepted or rejected by both alike.
            let mut both = |name: &str,
                            r2c_src: &PencilArray<Complex<R>, 3, 2>,
                            c2r_src: &PencilArray<Complex<R>, 3, 2>|
             -> [Result<(), MpiFftError>; 2] {
                let mut r2c_out =
                    PencilArray::from_elem(r2c.input_pencil().clone(), extra.clone(), sentinel)
                        .unwrap();
                let mut c2r_out =
                    PencilArray::from_elem(c2r.output_pencil().clone(), extra.clone(), sentinel)
                        .unwrap();
                let r2c_before = r2c_src.as_slice().to_vec();
                let c2r_before = c2r_src.as_slice().to_vec();
                let results = [
                    r2c.inverse_into(r2c_src, &mut r2c_out, &mut r2c_ws, &run)
                        .map(|_| ()),
                    c2r.forward_into(c2r_src, &mut c2r_out, &mut c2r_ws, &run)
                        .map(|_| ()),
                ];
                assert!(
                    unchanged(r2c_src.as_slice(), &r2c_before),
                    "{name}: source kept"
                );
                assert!(
                    unchanged(c2r_src.as_slice(), &c2r_before),
                    "{name}: source kept"
                );
                for (result, output) in results.iter().zip([r2c_out.as_slice(), c2r_out.as_slice()])
                {
                    if matches!(result, Err(MpiFftError::InvalidSpectrum)) {
                        assert!(
                            output.iter().all(|&value| value == sentinel),
                            "{name}: a rejected run left the output unchanged"
                        );
                    }
                }
                results
            };
            let fill = |plan_pencil: &Arc<Pencil<3, 2>>, edit: Edit<'_, R>| {
                let mut array =
                    PencilArray::from_elem(Arc::clone(plan_pencil), extra.clone(), zero).unwrap();
                visit(&mut array, |batch, k, value| {
                    *value = complex(spectrum(batch, k, real_shape, mask));
                    edit(batch, k, value);
                });
                array
            };
            let case = format!("{} n={n} {norm:?}", std::any::type_name::<R>());
            let accepted = |results: [Result<(), MpiFftError>; 2], name: &str| {
                for result in results {
                    assert!(result.is_ok(), "{case} {name}: {result:?}");
                }
            };
            let rejected = |results: [Result<(), MpiFftError>; 2], name: &str| {
                for result in results {
                    assert!(
                        matches!(result, Err(MpiFftError::InvalidSpectrum)),
                        "{case} {name}: {result:?}"
                    );
                }
            };

            // A small imaginary part on every DC bin, relative to its value,
            // is accepted after the transverse inverse spreads it.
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
            accepted(
                both(
                    "accepted noise",
                    &fill(r2c.output_pencil(), &noisy),
                    &fill(c2r.input_pencil(), &noisy),
                ),
                "accepted noise",
            );

            // One rank alone corrupts its first DC bin of batch 1: every rank
            // rejects, and the same workspace then accepts the clean spectrum.
            // Under the floor partition rank 0 can own no data, so the
            // corrupting rank is the lowest one that owns a DC bin.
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
                let r2c_src = corrupted(r2c.output_pencil());
                let c2r_src = corrupted(c2r.input_pencil());
                rejected(both(name, &r2c_src, &c2r_src), name);
                let clean = |_: usize, _: [usize; 3], _: &mut Complex<R>| {};
                accepted(
                    both(
                        "rerun",
                        &fill(r2c.output_pencil(), &clean),
                        &fill(c2r.input_pencil(), &clean),
                    ),
                    "rerun after a rejection",
                );
            }

            // The final bin of an odd length is not constrained.
            if n % 2 == 1 && n > 1 {
                let last = n / 2;
                let odd = |_: usize, k: [usize; 3], value: &mut Complex<R>| {
                    if k[2] == last {
                        value.im = value.im + real::<R>(1e3);
                    }
                };
                accepted(
                    both(
                        "odd final bin",
                        &fill(r2c.output_pencil(), &odd),
                        &fill(c2r.input_pencil(), &odd),
                    ),
                    "odd final bin",
                );
            }

            // One imaginary input bin and zeros elsewhere: after the
            // transverse inverse the DC plane has equal real and imaginary
            // norms, so only the absolute tolerance can accept it. The legacy
            // tolerance `128 * min_subnormal * depth` holds for a normalized
            // transverse inverse, which scales the input by `1 / T`, so in
            // input units the bound is `T` times that at every normalization:
            // half of it is accepted and twice it rejected.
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
                let results = both(
                    "absolute tolerance",
                    &fill(r2c.output_pencil(), &edit),
                    &fill(c2r.input_pencil(), &edit),
                );
                if accept {
                    accepted(results, &format!("absolute tolerance x{factor}"));
                } else {
                    rejected(results, &format!("absolute tolerance x{factor}"));
                }
            }
        }
    }
}

fn expect_mismatch<T>(result: Result<T, MpiFftError>, case: &str) {
    assert!(
        matches!(
            result,
            Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
        ),
        "{case}: {:?}",
        result.err()
    );
}

/// Rank-local option errors and descriptor mismatches fail on every rank.
fn agreement_checks(one: &Arc<MpiTopology<1>>, rank: i32, ranks: usize) {
    let extra = ExtraShape::scalar();
    let complex_shape = [4, 3, ranks];
    let new_c2r = |options: &FftnOptions| {
        MpiFftPlan::<Complex<f64>, f64, 3, 1>::irfftn(
            Pencil::new_default(Arc::clone(one), complex_shape).unwrap(),
            extra.clone(),
            options,
            DistributedLayout::default(),
        )
    };
    let new_r2c = |options: &FftnOptions| {
        MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
            Pencil::new_default(Arc::clone(one), [4, 3, ranks]).unwrap(),
            extra.clone(),
            options,
            DistributedLayout::default(),
        )
    };
    let c2r = |shape: Vec<usize>| FftnOptions::default().axes(vec![2, 0]).shape(Some(shape));

    // Rejections that every rank sees alike.
    assert!(matches!(
        new_c2r(&FftnOptions::default()),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(matches!(
        new_c2r(&c2r(vec![4])),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(matches!(
        new_c2r(&c2r(vec![ranks, 0])),
        Err(MpiFftError::InvalidShape)
    ));
    // The real axis 0 has extent 4, which is `n / 2 + 1` only for n = 6 or 7.
    assert!(matches!(
        new_c2r(&c2r(vec![ranks, 8])),
        Err(MpiFftError::Unsupported("a padded or cropped transform"))
    ));
    assert!(matches!(
        new_c2r(&c2r(vec![ranks + 1, 6])),
        Err(MpiFftError::Unsupported("a padded or cropped transform"))
    ));
    assert!(matches!(
        new_c2r(&c2r(vec![ranks, 6]).axes(vec![2, 2])),
        Err(MpiFftError::DuplicateAxes { axis: 2 })
    ));
    assert!(matches!(
        new_r2c(&FftnOptions::default().shape(Some(vec![4, 3, ranks]))),
        Err(MpiFftError::Unsupported("a padded or cropped transform"))
    ));
    assert!(matches!(
        new_r2c(&FftnOptions::default().axes(vec![3])),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    // Both real lengths of one half-spectrum extent are accepted.
    let even = c2r(vec![ranks, 6]);
    let odd = c2r(vec![ranks, 7]);
    assert_eq!(
        new_c2r(&even).unwrap().output_pencil().global_shape(),
        &[6, 3, ranks]
    );
    assert_eq!(
        new_c2r(&odd).unwrap().output_pencil().global_shape(),
        &[7, 3, ranks]
    );

    // One rank's invalid shape is that rank's error and the peers' shared
    // precondition failure.
    let local = if rank == 0 {
        FftnOptions::default().axes(vec![2, 0])
    } else {
        even.clone()
    };
    match new_c2r(&local) {
        Err(MpiFftError::InvalidShape) => assert_eq!(rank, 0),
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => assert_ne!(rank, 0),
        other => panic!("unexpected one-rank shape result: {:?}", other.err()),
    }
    if ranks > 1 {
        // The two real lengths of one half-spectrum extent, the norm, the
        // real axis and the family are part of the descriptor.
        expect_mismatch(
            new_c2r(if rank == 0 { &even } else { &odd }),
            "real length parity",
        );
        expect_mismatch(
            new_c2r(&if rank == 0 {
                even.clone()
            } else {
                even.clone().norm(FftNorm::Ortho)
            }),
            "norm",
        );
        let real_axis = if rank == 0 {
            FftnOptions::default().axes(vec![1, 2])
        } else {
            FftnOptions::default().axes(vec![2, 1])
        };
        expect_mismatch(new_r2c(&real_axis), "real axis");
        let family = if rank == 0 {
            MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                Pencil::new_default(Arc::clone(one), [4, 3, ranks]).unwrap(),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
            )
            .map(|_| ())
        } else {
            MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Pencil::new_default(Arc::clone(one), [4, 3, ranks]).unwrap(),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
            )
            .map(|_| ())
        };
        expect_mismatch(family, "family");
    }

    // A workspace belongs to its plan, and the endpoints keep their layouts.
    let plan = new_c2r(&even).unwrap();
    let other = new_c2r(&even).unwrap();
    let source = PencilArray::from_elem(
        plan.input_pencil().clone(),
        extra.clone(),
        Complex::new(1.0, 0.0),
    )
    .unwrap();
    let mut output =
        PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 0.0).unwrap();
    let mut foreign = other.allocate_workspace().unwrap();
    assert!(matches!(
        plan.forward_into(
            &source,
            &mut output,
            &mut foreign,
            &MpiFftRunOptions::default()
        ),
        Err(MpiFftError::Fft(FftError::WorkspaceMismatch))
    ));
    let mut workspace = plan.allocate_workspace().unwrap();
    // Timing is reported for the same run, one slot per route stage, and it
    // leaves the numerics alone. These axes select two stages.
    let mut timing = MpiFftRunOptions::default();
    timing.timing = true;
    let mut untimed =
        PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 0.0).unwrap();
    plan.forward_into(
        &source,
        &mut untimed,
        &mut workspace,
        &MpiFftRunOptions::default(),
    )
    .unwrap();
    let report = plan
        .forward_into(&source, &mut output, &mut workspace, &timing)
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
        agreement_checks(&one, rank, ranks);
        spectrum_checks::<f64>(&two, rank);
        spectrum_checks::<f32>(&two, rank);
        overlap_spectrum_sentinel::<f64>(&two);
        overlap_spectrum_sentinel::<f32>(&two);
        matrix::<f64>(&one, &two, ranks);
        matrix::<f32>(&one, &two, ranks);
    }
    drop(universe);
}
