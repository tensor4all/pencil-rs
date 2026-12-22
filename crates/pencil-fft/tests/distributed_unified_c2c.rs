//! Numerics of the unified distributed complex plan against a direct DFT.
//!
//! One MPI binary per invocation: the single test initializes MPI once and
//! drops every topology and array before the universe is released. Run it with
//! `mpiexec --oversubscribe -n {1,4,6} ... --test-threads=1`.
//!
//! The reference is a direct separable sum over the whole global grid of an
//! analytic complex field, never another FFT plan and never a buffer order: the
//! input is filled and the output is read through the logical global index of
//! each local element. The bound is relative to the largest expected magnitude
//! of the compared array, with a floor of one: `1e-11` for `f64` and `2e-4` for
//! `f32`. The normalization cases divide that same reference by the product of
//! the selected transform lengths (or its square root), and a round trip
//! against the original input uses its own relative bound.

use std::sync::Arc;

use mpi::{datatype::Equivalence, traits::*};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    Complex, DistributedLayout, FftNorm, FftReal, FftnOptions, MpiFftError, MpiFftPlan,
    MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace, TransposeMethod,
};
use tenferro_tensor::TensorScalar;

trait TestReal: FftReal + std::fmt::Debug {
    fn from_value(value: f64) -> Self;
    fn to_value(value: Self) -> f64;
    /// Relative bound for the direct-DFT comparison.
    fn transform_bound() -> f64;
    /// Relative bound for the inverse round trip against the input.
    fn round_trip_bound() -> f64;
}

impl TestReal for f32 {
    fn from_value(value: f64) -> Self {
        value as f32
    }

    fn to_value(value: Self) -> f64 {
        f64::from(value)
    }

    fn transform_bound() -> f64 {
        2e-4
    }

    fn round_trip_bound() -> f64 {
        2e-3
    }
}

impl TestReal for f64 {
    fn from_value(value: f64) -> Self {
        value
    }

    fn to_value(value: Self) -> f64 {
        value
    }

    fn transform_bound() -> f64 {
        1e-11
    }

    fn round_trip_bound() -> f64 {
        1e-10
    }
}

/// The analytic complex field the whole comparison is built on: a deterministic
/// function of the batch index and the logical global index, so every rank
/// knows the global input without communicating it.
fn field<const N: usize>(batch: usize, x: [usize; N]) -> Complex<f64> {
    let q = x
        .iter()
        .enumerate()
        .map(|(axis, &x)| (axis + 3) * (x + 1))
        .sum::<usize>() as f64;
    let re = 0.23 - 0.019 * batch as f64 + 0.061 * q + (0.7 * q).sin();
    let im = -0.11 + 0.027 * batch as f64 + 0.043 * q - (0.5 * q).cos();
    Complex::new(re, im)
}

/// The unnormalized negative-sign DFT of `field` over the selected axes.
///
/// An unselected axis is left alone, so the sum keeps only the terms whose
/// index matches the output index on that axis.
fn spectrum<const N: usize>(
    batch: usize,
    k: [usize; N],
    shape: [usize; N],
    mask: [bool; N],
) -> Complex<f64> {
    unified_layout::direct_dft(batch, k, shape, mask, field)
}

/// The batch index and logical global index of every local buffer element,
/// without assuming the memory permutation.
fn local_indices<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    len: usize,
) -> Vec<(usize, [usize; N])> {
    let mut indices = Vec::with_capacity(len);
    unified_layout::visit_indices(pencil, len, |_, batch, global| {
        indices.push((batch, global));
    });
    indices
}

/// Fills every local element from `value`.
fn fill<S: TestReal, const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    data: &mut [Complex<S>],
    value: impl Fn(usize, [usize; N]) -> Complex<f64>,
) {
    for ((batch, index), slot) in local_indices(pencil, data.len()).into_iter().zip(data) {
        let expected = value(batch, index);
        *slot = Complex::new(S::from_value(expected.re), S::from_value(expected.im));
    }
}

/// Checks every local element against `expected` under a bound relative to the
/// largest local expected magnitude.
fn check<S: TestReal, const N: usize, const M: usize>(
    case: &str,
    pencil: &Pencil<N, M>,
    data: &[Complex<S>],
    bound: f64,
    expected: impl Fn(usize, [usize; N]) -> Complex<f64>,
) {
    let values: Vec<_> = local_indices(pencil, data.len())
        .into_iter()
        .zip(data)
        .map(|((batch, index), value)| (index, batch, value.re, value.im, expected(batch, index)))
        .collect();
    let scale = values.iter().fold(1.0f64, |scale, (_, _, _, _, expected)| {
        scale.max(expected.re.abs()).max(expected.im.abs())
    });
    let tolerance = bound * scale;
    for (index, batch, re, im, expected) in values {
        let (re, im) = (S::to_value(re), S::to_value(im));
        // Each part is compared alone, so a NaN in one does not hide behind the
        // other's error.
        let (difference_re, difference_im) = ((re - expected.re).abs(), (im - expected.im).abs());
        assert!(
            difference_re <= tolerance && difference_im <= tolerance,
            "{case}: {index:?} of batch {batch} is ({re}, {im}), expected {expected} (tolerance {tolerance:e})"
        );
    }
}

/// The product of the selected transform lengths; the normalization factor of
/// one whole transform at `Forward` (or `Ortho` under a square root).
fn selected_lengths<const N: usize>(shape: [usize; N], selection: &[usize]) -> f64 {
    selection
        .iter()
        .map(|&axis| shape[axis] as f64)
        .product::<f64>()
        .max(1.0)
}

mod unified_layout;

/// Asserts the timing structure of one complex-plan run: one FFT phase per
/// route stage, the transition between stages `i` and `i + 1` in slot `i`, and
/// the initial transition, when the route has one, in slot 0.
fn assert_timing<const N: usize>(report: &MpiFftRunReport<N>, stages: usize, case: &str) {
    unified_layout::assert_timing(report, stages, true, case);
}

/// Asserts that an overlapped run reports the same per-slot work as the plain
/// run of the same route, so the transition of every slot keeps its slot and
/// the stage of every slot keeps its own.
fn assert_same_slots<const N: usize>(
    report: &MpiFftRunReport<N>,
    plain: &MpiFftRunReport<N>,
    case: &str,
) {
    let timing = report
        .timing
        .as_ref()
        .unwrap_or_else(|| panic!("{case}: the run reported no timing"));
    let plain = plain
        .timing
        .as_ref()
        .expect("the plain reference run is timed");
    assert_eq!(
        timing.stages.len(),
        plain.stages.len(),
        "{case}: slot count"
    );
    for (index, (slot, plain)) in timing.stages.iter().zip(plain.stages.iter()).enumerate() {
        assert_eq!(
            slot.fft_calls, plain.fft_calls,
            "{case}: slot {index} local phases"
        );
        assert_eq!(
            slot.transition_calls, plain.transition_calls,
            "{case}: slot {index} transitions"
        );
    }
}

/// Compares the unified plan against the direct DFT for one configuration.
fn check_case<S: TestReal, const N: usize, const M: usize>(
    topology: &Arc<MpiTopology<M>>,
    shape: [usize; N],
    extra: &ExtraShape,
    axes: &[isize],
    selection: &[usize],
    method: TransposeMethod,
    permute_dims: bool,
) where
    Complex<S>: Equivalence + TensorScalar,
{
    let case = format!(
        "N={N} M={M} shape={shape:?} extra={:?} axes={axes:?} selection={selection:?} method={method:?} permute={permute_dims}",
        extra.dimensions()
    );
    let layout = DistributedLayout {
        transpose_method: method,
        permute_dims,
    };
    let mut mask = [false; N];
    for &axis in selection {
        mask[axis] = true;
    }
    let lengths = selected_lengths(shape, selection);
    let spectrum_at = |batch: usize, k: [usize; N]| spectrum(batch, k, shape, mask);

    let input = Pencil::new_default(Arc::clone(topology), shape).expect("input pencil");
    let unnormalized = FftnOptions::default().axes(axes.to_vec());
    let plan = MpiFftPlan::<Complex<S>, Complex<S>, N, M>::fftn(
        input,
        extra.clone(),
        &unnormalized,
        layout,
    )
    .expect("unified plan");
    unified_layout::assert_route(plan.input_pencil(), topology, shape, [], false);
    unified_layout::assert_route(
        plan.output_pencil(),
        topology,
        shape,
        selection.iter().copied(),
        permute_dims,
    );

    let zeros = |pencil: &Arc<Pencil<N, M>>, context: &str| {
        PencilArray::from_elem(
            Arc::clone(pencil),
            extra.clone(),
            Complex::new(S::from_value(0.0), S::from_value(0.0)),
        )
        .expect(context)
    };
    let mut source = zeros(plan.input_pencil(), "local source allocation");
    fill(plan.input_pencil(), source.as_mut_slice(), field::<N>);
    let source_copy = source.as_slice().to_vec();

    let mut workspace: MpiFftWorkspace<Complex<S>, N, M> =
        plan.allocate_workspace().expect("unified workspace");
    let run = MpiFftRunOptions::default();
    let mut transformed = zeros(plan.output_pencil(), "local output allocation");
    let report = plan
        .forward_into(&source, &mut transformed, &mut workspace, &run)
        .expect("unified forward");
    assert_eq!(
        report.timing, None,
        "{case}: a run without timing reports none"
    );
    check(
        &format!("{case} forward default-norm"),
        plan.output_pencil(),
        transformed.as_slice(),
        S::transform_bound(),
        spectrum_at,
    );
    assert_eq!(
        source.as_slice(),
        source_copy.as_slice(),
        "{case}: the forward run modified its source"
    );

    let mut back = zeros(plan.input_pencil(), "local input allocation");
    plan.inverse_into(&transformed, &mut back, &mut workspace, &run)
        .expect("unified inverse");
    // The inverse of the exact unnormalized spectrum is the input again at
    // `Backward`, so the round trip and the inverse oracle agree here.
    check(
        &format!("{case} out-of-place round trip"),
        plan.input_pencil(),
        back.as_slice(),
        S::round_trip_bound(),
        field::<N>,
    );

    // The normalization matrix. One norm applies per stage axis, so the whole
    // transform scales by the product of the selected lengths, and the inverse
    // reads the exact unnormalized spectrum instead of the plan's own output.
    for (norm, forward_divisor, inverse_divisor) in [
        (FftNorm::Backward, 1.0, lengths),
        (FftNorm::Forward, lengths, 1.0),
        (FftNorm::Ortho, lengths.sqrt(), lengths.sqrt()),
    ] {
        let options = FftnOptions::default().axes(axes.to_vec()).norm(norm);
        let plan = MpiFftPlan::<Complex<S>, Complex<S>, N, M>::fftn(
            Pencil::new_default(Arc::clone(topology), shape).expect("input pencil"),
            extra.clone(),
            &options,
            layout,
        )
        .expect("unified plan");
        let mut workspace = plan.allocate_workspace().expect("unified workspace");
        let mut destination = zeros(plan.output_pencil(), "local output allocation");
        plan.forward_into(&source, &mut destination, &mut workspace, &run)
            .expect("unified forward");
        check(
            &format!("{case} forward {norm:?}"),
            plan.output_pencil(),
            destination.as_slice(),
            S::transform_bound(),
            |batch, k| {
                let value = spectrum_at(batch, k);
                Complex::new(value.re / forward_divisor, value.im / forward_divisor)
            },
        );
        // The inverse reads the spectrum in the plan's output layout.
        let mut exact = zeros(plan.output_pencil(), "local spectrum allocation");
        fill(plan.output_pencil(), exact.as_mut_slice(), spectrum_at);
        let mut restored = zeros(plan.input_pencil(), "local input allocation");
        plan.inverse_into(&exact, &mut restored, &mut workspace, &run)
            .expect("unified inverse");
        // The exact spectrum at the inverse of this norm returns the input
        // times the reciprocal of its forward scale.
        check(
            &format!("{case} inverse {norm:?}"),
            plan.input_pencil(),
            restored.as_slice(),
            S::transform_bound(),
            |batch, x| {
                let value = field::<N>(batch, x);
                let scale = lengths / inverse_divisor;
                Complex::new(value.re * scale, value.im * scale)
            },
        );
        // Forward and inverse of one plan cancel at every normalization.
        plan.inverse_into(&destination, &mut restored, &mut workspace, &run)
            .expect("unified inverse round trip");
        check(
            &format!("{case} round trip {norm:?}"),
            plan.input_pencil(),
            restored.as_slice(),
            S::round_trip_bound(),
            field::<N>,
        );
    }

    // In place: the same route and the same numbers as the out-of-place path.
    let mut carrier = plan.allocate_in_place().expect("unified carrier");
    {
        let mut view = carrier.view_mut().expect("carrier input view");
        view.as_mut_slice().copy_from_slice(source.as_slice());
    }
    let mut in_place_workspace = plan
        .allocate_in_place_workspace()
        .expect("unified in-place workspace");
    plan.forward_in_place(&mut carrier, &mut in_place_workspace, &run)
        .expect("unified forward in place");
    {
        let view = carrier.view().expect("output view");
        let pencil = view.pencil();
        check(
            &format!("{case} forward in place"),
            pencil,
            view.as_slice(),
            S::transform_bound(),
            spectrum_at,
        );
    }
    plan.inverse_in_place(&mut carrier, &mut in_place_workspace, &run)
        .expect("unified inverse in place");
    {
        let view = carrier.view().expect("input view");
        let pencil = view.pencil();
        check(
            &format!("{case} in place round trip"),
            pencil,
            view.as_slice(),
            S::round_trip_bound(),
            field::<N>,
        );
    }

    // Timing: the same run reports one FFT phase per route stage and leaves
    // the numerics alone, out of place and in place.
    let mut timed_run = MpiFftRunOptions::default();
    timed_run.timing = true;
    let mut timed = zeros(plan.output_pencil(), "local output allocation");
    let report = plan
        .forward_into(&source, &mut timed, &mut workspace, &timed_run)
        .expect("unified timed forward");
    assert_eq!(
        timed.as_slice(),
        transformed.as_slice(),
        "{case}: timing changed the forward numerics"
    );
    assert_timing(&report, selection.len(), &format!("{case} forward"));
    let forward_timing = report.clone();
    let mut timed_back = zeros(plan.input_pencil(), "local input allocation");
    let report = plan
        .inverse_into(&timed, &mut timed_back, &mut workspace, &timed_run)
        .expect("unified timed inverse");
    assert_eq!(
        timed_back.as_slice(),
        back.as_slice(),
        "{case}: timing changed the inverse numerics"
    );
    assert_timing(&report, selection.len(), &format!("{case} inverse"));
    let inverse_timing = report.clone();
    let report = plan
        .forward_in_place(&mut carrier, &mut in_place_workspace, &timed_run)
        .expect("unified timed forward in place");
    assert_timing(
        &report,
        selection.len(),
        &format!("{case} forward in place"),
    );
    {
        let view = carrier.view().expect("output view");
        check(
            &format!("{case} timed forward in place"),
            view.pencil(),
            view.as_slice(),
            S::transform_bound(),
            spectrum_at,
        );
    }
    let report = plan
        .inverse_in_place(&mut carrier, &mut in_place_workspace, &timed_run)
        .expect("unified timed inverse in place");
    assert_timing(
        &report,
        selection.len(),
        &format!("{case} inverse in place"),
    );
    {
        let view = carrier.view().expect("input view");
        let pencil = view.pencil();
        check(
            &format!("{case} timed in place round trip"),
            pencil,
            view.as_slice(),
            S::round_trip_bound(),
            field::<N>,
        );
    }

    // Overlap: a point-to-point route computes the same runs with each local
    // stage inside the transition that precedes it, in both directions and
    // with the same per-slot structure. A collective route rejects the option
    // on every rank before it writes anything.
    let mut overlap_run = MpiFftRunOptions::default();
    overlap_run.overlap = true;
    if method == TransposeMethod::PointToPoint {
        let mut overlapped = zeros(plan.output_pencil(), "local output allocation");
        let report = plan
            .forward_into(&source, &mut overlapped, &mut workspace, &overlap_run)
            .expect("overlapped unified forward");
        assert_eq!(
            report.timing, None,
            "{case}: an untimed overlapped run reports none"
        );
        assert_eq!(
            overlapped.as_slice(),
            transformed.as_slice(),
            "{case}: overlap changed the forward numerics"
        );
        assert_eq!(
            source.as_slice(),
            source_copy.as_slice(),
            "{case}: an overlapped run modified its source"
        );
        let mut overlapped_back = zeros(plan.input_pencil(), "local input allocation");
        plan.inverse_into(
            &overlapped,
            &mut overlapped_back,
            &mut workspace,
            &overlap_run,
        )
        .expect("overlapped unified inverse");
        assert_eq!(
            overlapped_back.as_slice(),
            back.as_slice(),
            "{case}: overlap changed the inverse numerics"
        );
        // The plain timed runs of this plan are the per-slot reference; the
        // forward and inverse reports above are the last of each direction.
        let plain_forward = forward_timing.clone();
        let plain_inverse = inverse_timing.clone();
        let mut timed_overlap = overlap_run;
        timed_overlap.timing = true;
        let report = plan
            .forward_into(&source, &mut overlapped, &mut workspace, &timed_overlap)
            .expect("timed overlapped unified forward");
        assert_timing(
            &report,
            selection.len(),
            &format!("{case} overlapped forward"),
        );
        assert_same_slots(
            &report,
            &plain_forward,
            &format!("{case} overlapped forward"),
        );
        let report = plan
            .inverse_into(
                &overlapped,
                &mut overlapped_back,
                &mut workspace,
                &timed_overlap,
            )
            .expect("timed overlapped unified inverse");
        assert_timing(
            &report,
            selection.len(),
            &format!("{case} overlapped inverse"),
        );
        assert_same_slots(
            &report,
            &plain_inverse,
            &format!("{case} overlapped inverse"),
        );
        assert_eq!(
            overlapped_back.as_slice(),
            back.as_slice(),
            "{case}: timing the overlapped runs changed the inverse numerics"
        );
        assert_eq!(
            source.as_slice(),
            source_copy.as_slice(),
            "{case}: a timed overlapped run modified its source"
        );
        // An overlapped in-place run is rejected before the carrier changes.
        {
            let mut view = carrier.view_mut().expect("carrier input view");
            view.as_mut_slice().copy_from_slice(source.as_slice());
        }
        let mut before = Vec::new();
        {
            let view = carrier.view().expect("input view");
            before.extend_from_slice(view.as_slice());
        }
        match plan.forward_in_place(&mut carrier, &mut in_place_workspace, &overlap_run) {
            Err(MpiFftError::Unsupported(reason)) => assert_eq!(
                reason, "MpiFftRunOptions::overlap with an in-place run",
                "{case}"
            ),
            other => panic!("{case}: overlap was accepted for an in-place run: {other:?}"),
        }
        let after = carrier.view().expect("input view");
        assert_eq!(
            after.as_slice(),
            before.as_slice(),
            "{case}: the rejected in-place run wrote its carrier"
        );
    } else {
        let mut rejected = zeros(plan.output_pencil(), "local output allocation");
        let untouched = rejected.as_slice().to_vec();
        match plan.forward_into(&source, &mut rejected, &mut workspace, &overlap_run) {
            Err(MpiFftError::Unsupported(reason)) => assert_eq!(
                reason, "MpiFftRunOptions::overlap without point-to-point transitions",
                "{case}"
            ),
            other => {
                panic!("{case}: overlap was accepted without point-to-point transitions: {other:?}")
            }
        }
        assert_eq!(
            rejected.as_slice(),
            untouched.as_slice(),
            "{case}: the rejected run wrote its destination"
        );
    }
}

/// A decomposed extent that is a multiple of the rank count.
fn even_extent(ranks: usize) -> usize {
    ranks.max(2)
}

/// A decomposed extent that is odd and not a multiple of the rank count.
fn odd_extent(ranks: usize) -> usize {
    if ranks % 2 == 1 { ranks } else { ranks + 1 }
}

fn cases<S: TestReal>(world: &mpi::topology::SimpleCommunicator)
where
    Complex<S>: Equivalence + TensorScalar,
{
    let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
    let scalar = ExtraShape::scalar();
    let batches = ExtraShape::new(vec![2, 3]).expect("extra shape");
    let rank_nine = ExtraShape::new(vec![2, 2, 2, 2, 2, 2]).expect("rank-nine extra shape");
    let even = even_extent(ranks);
    let odd = odd_extent(ranks);

    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        let topology = MpiTopology::<1>::new(world, [ranks]).expect("one-dimensional grid");
        // Every axis, named; and the same set written backwards with a negative
        // index, which resolves to the same mask.
        check_case::<S, 2, 1>(
            &topology,
            [4, even],
            &scalar,
            &[0, 1],
            &[0, 1],
            method,
            true,
        );
        check_case::<S, 2, 1>(
            &topology,
            [4, odd],
            &scalar,
            &[-1, 0],
            &[0, 1],
            method,
            false,
        );
        // Axis 1 is decomposed; selecting only axis 0 leaves no distributed
        // transition in the route.
        check_case::<S, 2, 1>(&topology, [5, even], &batches, &[0], &[0], method, false);
        check_case::<S, 2, 1>(&topology, [6, odd], &batches, &[0], &[0], method, true);
        // An empty axis list means every spatial axis, and an extent of one is
        // still transformed.
        check_case::<S, 2, 1>(&topology, [1, even], &batches, &[], &[0, 1], method, true);

        // Three spatial axes with one distributed transition.
        check_case::<S, 3, 1>(
            &topology,
            [3, 4, even],
            &scalar,
            &[0, 1, 2],
            &[0, 1, 2],
            method,
            true,
        );
        // Logical rank nine: three spatial axes and six extra axes.
        check_case::<S, 3, 1>(
            &topology,
            [2, 3, odd],
            &rank_nine,
            &[-2, -1, 0],
            &[0, 1, 2],
            method,
            false,
        );
    }

    // Two decomposed axes in a one-dimensional topology pair.
    let topology = MpiTopology::<2>::new(world, [ranks, 1]).expect("two-dimensional grid");
    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        check_case::<S, 4, 2>(
            &topology,
            [2, 3, even, 3],
            &scalar,
            &[0, 1, 2, 3],
            &[0, 1, 2, 3],
            method,
            true,
        );
        check_case::<S, 4, 2>(
            &topology,
            [3, 2, even, 2],
            &batches,
            &[0, -2, -1],
            &[0, 2, 3],
            method,
            false,
        );
    }
}

/// Tests 64-word chunk-boundary descriptor lengths (`63, 64, 65, 128, 129`)
/// through public C2C plans with norm-word and extra-extent mismatches,
/// descriptor-over-resource and descriptor-over-overlap precedence, collection
/// start mismatch, and clean recovery. Direct flips at word `0` and `len - 1`
/// are covered separately by `distributed::agreement_tests::fft_fused_descriptor_chunk_boundaries_and_precedence`.
fn chunk_boundary_descriptor_cases(world: &mpi::topology::SimpleCommunicator) {
    let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
    if ranks < 2 {
        return;
    }
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(world, [ranks]).expect("one-dimensional grid");
    let shape = [2, ranks];
    let layout = DistributedLayout::default();
    let zero = Complex::new(0.0_f64, 0.0);

    // For N=2, M=1, descriptor length is 2*2 + 1 + extra_rank + 13 = extra_rank + 18.
    // extra_rank in {45, 46, 47, 110, 111} hits descriptor lengths {63, 64, 65, 128, 129}.
    for extra_rank in [45usize, 46, 47, 110, 111] {
        let extra = ExtraShape::new(vec![1usize; extra_rank]).expect("ones extra shape");
        let plan_a = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            Pencil::new_default(Arc::clone(&topology), shape).expect("input"),
            extra.clone(),
            &FftnOptions::default().norm(FftNorm::Backward),
            layout,
        )
        .expect("plan A");
        let plan_b = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            Pencil::new_default(Arc::clone(&topology), shape).expect("input"),
            extra.clone(),
            &FftnOptions::default().norm(FftNorm::Forward),
            layout,
        )
        .expect("plan B");
        let mut last_diff_dims = vec![1usize; extra_rank];
        last_diff_dims[extra_rank - 1] = 2;
        let extra_last_diff = ExtraShape::new(last_diff_dims).expect("last-dim extra shape");
        let plan_tail_diff = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            Pencil::new_default(Arc::clone(&topology), shape).expect("input"),
            extra_last_diff.clone(),
            &FftnOptions::default().norm(FftNorm::Backward),
            layout,
        )
        .expect("plan tail diff");

        let src_a = PencilArray::from_elem(plan_a.input_pencil().clone(), extra.clone(), zero)
            .expect("src_a");
        let mut dst_a = PencilArray::from_elem(plan_a.output_pencil().clone(), extra.clone(), zero)
            .expect("dst_a");
        let mut ws_a = plan_a.allocate_workspace().expect("ws_a");
        let mut ws_b = plan_b.allocate_workspace().expect("ws_b");
        let src_tail = PencilArray::from_elem(
            plan_tail_diff.input_pencil().clone(),
            extra_last_diff.clone(),
            zero,
        )
        .expect("src_tail");
        let mut dst_tail = PencilArray::from_elem(
            plan_tail_diff.output_pencil().clone(),
            extra_last_diff.clone(),
            zero,
        )
        .expect("dst_tail");
        let mut ws_tail = plan_tail_diff.allocate_workspace().expect("ws_tail");

        let run = MpiFftRunOptions::default();

        // 1. Norm-word mismatch (same descriptor length, different FftNorm word at index e+11).
        let norm_err = if rank == 0 {
            plan_b.forward_into(&src_a, &mut dst_a, &mut ws_b, &run)
        } else {
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &run)
        };
        assert!(
            matches!(
                norm_err,
                Err(pencil_fft::MpiFftError::Fft(
                    pencil_fft::FftError::CollectiveDescriptorMismatch
                ))
            ),
            "extra_rank={extra_rank}: norm-word mismatch returned {norm_err:?}"
        );

        // 2. Extra-extent mismatch (same descriptor length, final extra extent word at index e+3 differs).
        let extra_err = if rank == 0 {
            plan_tail_diff.forward_into(&src_tail, &mut dst_tail, &mut ws_tail, &run)
        } else {
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &run)
        };
        assert!(
            matches!(
                extra_err,
                Err(pencil_fft::MpiFftError::Fft(
                    pencil_fft::FftError::CollectiveDescriptorMismatch
                ))
            ),
            "extra_rank={extra_rank}: extra-extent mismatch returned {extra_err:?}"
        );

        // 3. Descriptor mismatch + local workspace mismatch: descriptor mismatch wins.
        let ws_conflict = if rank == 0 {
            plan_b.forward_into(&src_a, &mut dst_a, &mut ws_a, &run)
        } else {
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &run)
        };
        assert!(
            matches!(
                ws_conflict,
                Err(pencil_fft::MpiFftError::Fft(
                    pencil_fft::FftError::CollectiveDescriptorMismatch
                ))
            ),
            "extra_rank={extra_rank}: descriptor+workspace conflict returned {ws_conflict:?}"
        );

        // 4. Descriptor mismatch + unsupported overlap (AllToAllv): descriptor mismatch wins.
        let mut overlap_run = MpiFftRunOptions::default();
        overlap_run.overlap = true;
        let overlap_conflict = if rank == 0 {
            plan_b.forward_into(&src_a, &mut dst_a, &mut ws_b, &overlap_run)
        } else {
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &overlap_run)
        };
        assert!(
            matches!(
                overlap_conflict,
                Err(pencil_fft::MpiFftError::Fft(
                    pencil_fft::FftError::CollectiveDescriptorMismatch
                ))
            ),
            "extra_rank={extra_rank}: descriptor+overlap conflict returned {overlap_conflict:?}"
        );

        // 5. Collection start mismatch on extra-extent word -> CollectionError::HeaderMismatch.
        let coll_err = if rank == 0 {
            plan_tail_diff.forward_many_into(
                std::slice::from_ref(&src_tail),
                std::slice::from_mut(&mut dst_tail),
                &mut ws_tail,
                &run,
            )
        } else {
            plan_a.forward_many_into(
                std::slice::from_ref(&src_a),
                std::slice::from_mut(&mut dst_a),
                &mut ws_a,
                &run,
            )
        };
        assert!(
            matches!(coll_err, Err(pencil_fft::CollectionError::HeaderMismatch)),
            "extra_rank={extra_rank}: collection mismatch returned {coll_err:?}"
        );

        // 6. Clean recovery: same plan and workspace succeed immediately afterwards.
        plan_a
            .forward_into(&src_a, &mut dst_a, &mut ws_a, &run)
            .expect("plan A recovers cleanly after descriptor rejections");
    }
}

/// Runs the direct-DFT matrix, one MPI binary per invocation.
#[test]
fn distributed_unified_c2c_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        cases::<f64>(&world);
        cases::<f32>(&world);
        chunk_boundary_descriptor_cases(&world);
    }
    drop(universe);
}
