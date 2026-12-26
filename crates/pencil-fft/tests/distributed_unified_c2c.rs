//! Numerics of the unified distributed complex plan against a direct global-coordinate DFT
//! (`f64` rel bound `1e-11`, `f32` `2e-4`, floor `1`; norms scale by selected length product or its sqrt).

#[path = "support/array.rs"]
mod array;
#[path = "support/axes.rs"]
mod axes;
#[path = "support/mismatch.rs"]
mod mismatch;
#[path = "support/overlap.rs"]
mod overlap;
#[path = "support/timing.rs"]
mod timing;

use std::sync::Arc;

use array::elem_array;
use mpi::{datatype::Equivalence, traits::*};
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil};
use pencil_fft::{
    Complex, CpuEngine, DistributedLayout, FftError, FftNorm, FftReal, FftnOptions, MpiFftError,
    MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace, TransposeMethod,
};
use tenferro_tensor::TensorScalar;

trait TestReal: FftReal + Into<f64> + std::fmt::Debug {
    /// Relative bound for the direct-DFT comparison.
    const TRANSFORM_BOUND: f64;
    /// Relative bound for the inverse round trip against the input.
    const ROUND_TRIP_BOUND: f64;
}

impl TestReal for f32 {
    const TRANSFORM_BOUND: f64 = 2e-4;
    const ROUND_TRIP_BOUND: f64 = 2e-3;
}

impl TestReal for f64 {
    const TRANSFORM_BOUND: f64 = 1e-11;
    const ROUND_TRIP_BOUND: f64 = 1e-10;
}

fn from_f64<S: TestReal>(value: f64) -> S {
    S::from_f64(value).unwrap()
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
        *slot = Complex::new(from_f64(expected.re), from_f64(expected.im));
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
        let (re, im): (f64, f64) = (re.into(), im.into());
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
    timing::assert_timing(report, stages, None, case);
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
    method: TransposeMethod,
    permute_dims: bool,
    engine: &mut CpuEngine,
) where
    Complex<S>: Equivalence + TensorScalar,
{
    let (_, mask) = axes::resolve_axes::<N>(axes);
    let selection: Vec<usize> = (0..N).filter(|&a| mask[a]).collect();
    let case = format!(
        "N={N} M={M} shape={shape:?} extra={:?} axes={axes:?} selection={selection:?} method={method:?} permute={permute_dims}",
        extra.dimensions()
    );
    let layout = DistributedLayout {
        transpose_method: method,
        permute_dims,
    };
    let lengths = selected_lengths(shape, &selection);
    let spectrum_at = |batch: usize, k: [usize; N]| spectrum(batch, k, shape, mask);

    let input = Pencil::new_default(Arc::clone(topology), shape).expect("input pencil");
    let unnormalized = FftnOptions::default().axes(axes.to_vec());
    let plan = MpiFftPlan::<Complex<S>, Complex<S>, N, M>::fftn(
        input,
        extra.clone(),
        &unnormalized,
        layout,
        Ok(engine),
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

    let zero = Complex::new(from_f64::<S>(0.0), from_f64::<S>(0.0));
    let zeros =
        |pencil: &Arc<Pencil<N, M>>, context: &str| elem_array(pencil, extra, zero, context);
    let mut source = zeros(plan.input_pencil(), "local source allocation");
    fill(plan.input_pencil(), source.as_mut_slice(), field::<N>);
    let source_copy = source.as_slice().to_vec();

    let mut workspace: MpiFftWorkspace<Complex<S>, N, M> =
        plan.allocate_workspace().expect("unified workspace");
    let run = MpiFftRunOptions::default();
    let mut transformed = zeros(plan.output_pencil(), "local output allocation");
    let report = plan
        .forward_into(&source, &mut transformed, &mut workspace, &run, engine)
        .expect("unified forward");
    assert_eq!(report.timing, None, "{case}: untimed reports none");
    check(
        &format!("{case} forward default-norm"),
        plan.output_pencil(),
        transformed.as_slice(),
        S::TRANSFORM_BOUND,
        spectrum_at,
    );
    assert_eq!(
        source.as_slice(),
        source_copy.as_slice(),
        "{case}: forward modified source"
    );

    let mut back = zeros(plan.input_pencil(), "local input allocation");
    plan.inverse_into(&transformed, &mut back, &mut workspace, &run, engine)
        .expect("unified inverse");
    check(
        &format!("{case} out-of-place round trip"),
        plan.input_pencil(),
        back.as_slice(),
        S::ROUND_TRIP_BOUND,
        field::<N>,
    );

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
            Ok(engine),
        )
        .expect("unified plan");
        let mut workspace = plan.allocate_workspace().expect("unified workspace");
        let mut destination = zeros(plan.output_pencil(), "local output allocation");
        plan.forward_into(&source, &mut destination, &mut workspace, &run, engine)
            .expect("unified forward");
        check(
            &format!("{case} forward {norm:?}"),
            plan.output_pencil(),
            destination.as_slice(),
            S::TRANSFORM_BOUND,
            |batch, k| spectrum_at(batch, k) / forward_divisor,
        );
        let mut exact = zeros(plan.output_pencil(), "local spectrum allocation");
        fill(plan.output_pencil(), exact.as_mut_slice(), spectrum_at);
        let mut restored = zeros(plan.input_pencil(), "local input allocation");
        plan.inverse_into(&exact, &mut restored, &mut workspace, &run, engine)
            .expect("unified inverse");
        check(
            &format!("{case} inverse {norm:?}"),
            plan.input_pencil(),
            restored.as_slice(),
            S::TRANSFORM_BOUND,
            |batch, x| field::<N>(batch, x) * (lengths / inverse_divisor),
        );
        plan.inverse_into(&destination, &mut restored, &mut workspace, &run, engine)
            .expect("unified inverse round trip");
        check(
            &format!("{case} round trip {norm:?}"),
            plan.input_pencil(),
            restored.as_slice(),
            S::ROUND_TRIP_BOUND,
            field::<N>,
        );
    }

    // In place: untimed and timed round trips.
    let mut carrier = plan.allocate_in_place().expect("unified carrier");
    carrier
        .view_mut()
        .expect("carrier input view")
        .as_mut_slice()
        .copy_from_slice(source.as_slice());
    let mut in_place_workspace = plan
        .allocate_in_place_workspace()
        .expect("unified in-place workspace");
    let mut timed_run = MpiFftRunOptions::default();
    timed_run.timing = true;
    for (tag, opts) in [("", run), ("timed ", timed_run)] {
        let report = plan
            .forward_in_place(&mut carrier, &mut in_place_workspace, &opts, engine)
            .expect("unified forward in place");
        if opts.timing {
            assert_timing(
                &report,
                selection.len(),
                &format!("{case} forward in place"),
            );
        }
        let view = carrier.view().expect("output view");
        check(
            &format!("{case} {tag}forward in place"),
            view.pencil(),
            view.as_slice(),
            S::TRANSFORM_BOUND,
            spectrum_at,
        );
        let report = plan
            .inverse_in_place(&mut carrier, &mut in_place_workspace, &opts, engine)
            .expect("unified inverse in place");
        if opts.timing {
            assert_timing(
                &report,
                selection.len(),
                &format!("{case} inverse in place"),
            );
        }
        let view = carrier.view().expect("input view");
        check(
            &format!("{case} {tag}in place round trip"),
            view.pencil(),
            view.as_slice(),
            S::ROUND_TRIP_BOUND,
            field::<N>,
        );
    }

    // Timing out of place.
    let mut timed = zeros(plan.output_pencil(), "local output allocation");
    let forward_timing = plan
        .forward_into(&source, &mut timed, &mut workspace, &timed_run, engine)
        .expect("unified timed forward");
    assert_eq!(
        timed.as_slice(),
        transformed.as_slice(),
        "{case}: timing changed forward"
    );
    assert_timing(&forward_timing, selection.len(), &format!("{case} forward"));
    let mut timed_back = zeros(plan.input_pencil(), "local input allocation");
    let inverse_timing = plan
        .inverse_into(&timed, &mut timed_back, &mut workspace, &timed_run, engine)
        .expect("unified timed inverse");
    assert_eq!(
        timed_back.as_slice(),
        back.as_slice(),
        "{case}: timing changed inverse"
    );
    assert_timing(&inverse_timing, selection.len(), &format!("{case} inverse"));

    // Overlap: point-to-point routes overlap out of place and reject in place;
    // collective routes reject overlap before writing.
    let mut overlap_run = MpiFftRunOptions::default();
    overlap_run.overlap = true;
    if method == TransposeMethod::PointToPoint {
        let mut overlapped = zeros(plan.output_pencil(), "local output allocation");
        let mut overlapped_back = zeros(plan.input_pencil(), "local input allocation");
        let mut timed_overlap = overlap_run;
        timed_overlap.timing = true;
        for opts in [overlap_run, timed_overlap] {
            let fwd = plan
                .forward_into(&source, &mut overlapped, &mut workspace, &opts, engine)
                .expect("overlapped unified forward");
            assert_eq!(
                overlapped.as_slice(),
                transformed.as_slice(),
                "{case}: overlap forward"
            );
            assert_eq!(
                source.as_slice(),
                source_copy.as_slice(),
                "{case}: overlap modified source"
            );
            let inv = plan
                .inverse_into(
                    &overlapped,
                    &mut overlapped_back,
                    &mut workspace,
                    &opts,
                    engine,
                )
                .expect("overlapped unified inverse");
            assert_eq!(
                overlapped_back.as_slice(),
                back.as_slice(),
                "{case}: overlap inverse"
            );
            if opts.timing {
                assert_timing(&fwd, selection.len(), &format!("{case} overlapped forward"));
                assert_same_slots(&fwd, &forward_timing, &format!("{case} overlapped forward"));
                assert_timing(&inv, selection.len(), &format!("{case} overlapped inverse"));
                assert_same_slots(&inv, &inverse_timing, &format!("{case} overlapped inverse"));
            } else {
                assert_eq!(fwd.timing, None, "{case}: untimed overlapped reports none");
            }
        }
        carrier
            .view_mut()
            .expect("carrier input view")
            .as_mut_slice()
            .copy_from_slice(source.as_slice());
        overlap::assert_in_place_overlap_rejected(
            &plan,
            &mut carrier,
            &mut in_place_workspace,
            &case,
            engine,
        );
    } else {
        let mut rejected = zeros(plan.output_pencil(), "local output allocation");
        overlap::assert_non_p2p_overlap_rejected(
            &plan,
            &source,
            &mut rejected,
            &mut workspace,
            &case,
            engine,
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

fn cases<S: TestReal>(world: &mpi::topology::SimpleCommunicator, engine: &mut CpuEngine)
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
        for (shape, extra, axes, permute) in [
            ([4, even], &scalar, &[0isize, 1][..], true),
            ([4, odd], &scalar, &[-1, 0], false),
            ([5, even], &batches, &[0], false),
            ([6, odd], &batches, &[0], true),
            ([1, even], &batches, &[], true),
        ] {
            check_case::<S, 2, 1>(&topology, shape, extra, axes, method, permute, engine);
        }
        for (shape, extra, axes, permute) in [
            ([3, 4, even], &scalar, &[0isize, 1, 2][..], true),
            ([2, 3, odd], &rank_nine, &[-2, -1, 0], false),
        ] {
            check_case::<S, 3, 1>(&topology, shape, extra, axes, method, permute, engine);
        }
    }

    let topology = MpiTopology::<2>::new(world, [ranks, 1]).expect("two-dimensional grid");
    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        for (shape, extra, axes, permute) in [
            ([2, 3, even, 3], &scalar, &[0isize, 1, 2, 3][..], true),
            ([3, 2, even, 2], &batches, &[0, -2, -1], false),
        ] {
            check_case::<S, 4, 2>(&topology, shape, extra, axes, method, permute, engine);
        }
    }
}

/// The canonical input layout is required at construction and execution:
/// non-canonical pencils fail with `InvalidInputLayout`, arrays on another
/// pencil fail with `InputLayoutMismatch`/`OutputLayoutMismatch`, and a
/// mismatch on one rank fails every rank.
fn layout_errors(world: &mpi::topology::SimpleCommunicator, engine: &mut CpuEngine) {
    let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(world, [ranks]).expect("one-dimensional grid");
    let shape = [2, 2 * ranks];
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout::default();
    let options = FftnOptions::default();
    let canonical = Pencil::new_default(Arc::clone(&topology), shape).expect("canonical pencil");
    let noncanonical =
        Pencil::<2, 1>::new(Arc::clone(&topology), shape, [0]).expect("swapped decomposition");
    let permuted = canonical
        .with_permutation(AxisPermutation::new([1, 0]).expect("permutation"))
        .expect("permuted pencil");
    let make = |pencil: Arc<Pencil<2, 1>>, engine: &mut CpuEngine| {
        MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            pencil,
            extra.clone(),
            &options,
            layout,
            Ok(engine),
        )
    };

    // Non-canonical decomposition and permutation are rejected on every rank.
    for (label, pencil) in [
        ("non-canonical decomposition", Arc::clone(&noncanonical)),
        ("non-canonical permutation", permuted),
    ] {
        match make(pencil, engine).map(|_| ()) {
            Err(MpiFftError::Fft(FftError::InvalidInputLayout)) => {}
            other => panic!("{label}: expected InvalidInputLayout, got {other:?}"),
        }
    }
    // If only one rank passes a non-canonical pencil, every rank still errors.
    let mixed = if rank == 0 {
        Arc::clone(&noncanonical)
    } else {
        Arc::clone(&canonical)
    };
    match make(mixed, engine).map(|_| ()) {
        Err(MpiFftError::Fft(FftError::InvalidInputLayout)) => assert_eq!(rank, 0),
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => assert_ne!(rank, 0),
        other => panic!("asymmetric non-canonical construction: got {other:?}"),
    }

    let plan = make(Arc::clone(&canonical), engine).expect("canonical plan");
    let zero = Complex::new(0.0, 0.0);
    let mut workspace = plan.allocate_workspace().expect("workspace");
    let run = MpiFftRunOptions::default();
    let wrong_input = canonical
        .with_decomposition([0])
        .expect("wrong input pencil");
    let output_decomposition = if plan.output_pencil().decomposition()[0].index() == 0 {
        [1]
    } else {
        [0]
    };
    let wrong_output = plan
        .output_pencil()
        .with_decomposition(output_decomposition)
        .expect("wrong output pencil");

    let good_src = elem_array(plan.input_pencil(), &extra, zero, "src");
    let mut good_dst = elem_array(plan.output_pencil(), &extra, zero, "dst");
    let wrong_src = elem_array(&wrong_input, &extra, zero, "wrong src");
    let mut wrong_dst = elem_array(&wrong_output, &extra, zero, "wrong dst");

    // All ranks wrong: every rank gets the specific layout error.
    match plan.forward_into(&wrong_src, &mut good_dst, &mut workspace, &run, engine) {
        Err(MpiFftError::Fft(FftError::InputLayoutMismatch)) => {}
        other => panic!("all-ranks wrong input: got {other:?}"),
    }
    match plan.forward_into(&good_src, &mut wrong_dst, &mut workspace, &run, engine) {
        Err(MpiFftError::Fft(FftError::OutputLayoutMismatch)) => {}
        other => panic!("all-ranks wrong output: got {other:?}"),
    }

    // Only rank 0 wrong: every rank returns an error, the failing rank keeps
    // its specific error and peers see the shared precondition failure.
    let mixed_src = if rank == 0 { &wrong_src } else { &good_src };
    let mut dst = elem_array(plan.output_pencil(), &extra, zero, "mixed dst");
    match plan.forward_into(mixed_src, &mut dst, &mut workspace, &run, engine) {
        Err(MpiFftError::Fft(FftError::InputLayoutMismatch)) => assert_eq!(rank, 0),
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => assert_ne!(rank, 0),
        other => panic!("asymmetric wrong input: got {other:?}"),
    }
    let mut mixed_dst = if rank == 0 {
        elem_array(&wrong_output, &extra, zero, "mixed wrong dst")
    } else {
        elem_array(plan.output_pencil(), &extra, zero, "mixed dst")
    };
    match plan.forward_into(&good_src, &mut mixed_dst, &mut workspace, &run, engine) {
        Err(MpiFftError::Fft(FftError::OutputLayoutMismatch)) => assert_eq!(rank, 0),
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => assert_ne!(rank, 0),
        other => panic!("asymmetric wrong output: got {other:?}"),
    }

    // The plan and workspace still run after those rejections.
    plan.forward_into(&good_src, &mut good_dst, &mut workspace, &run, engine)
        .expect("canonical run after layout rejections");
}

/// Tests 64-word chunk-boundary descriptor lengths (`63, 64, 65, 128, 129`)
/// through public C2C plans with norm-word and extra-extent mismatches,
/// descriptor-over-resource and descriptor-over-overlap precedence, collection
/// start mismatch, and clean recovery. Direct flips at word `0` and `len - 1`
/// are covered separately by `distributed::agreement_tests::fft_fused_descriptor_chunk_boundaries_and_precedence`.
fn chunk_boundary_descriptor_cases(
    world: &mpi::topology::SimpleCommunicator,
    engine: &mut CpuEngine,
) {
    let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
    if ranks < 2 {
        return;
    }
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(world, [ranks]).expect("one-dimensional grid");
    let shape = [2, ranks];
    let layout = DistributedLayout::default();
    let zero = Complex::new(0.0_f64, 0.0);
    let make_plan = |ext: &ExtraShape, norm: FftNorm, engine: &mut CpuEngine| {
        MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            Pencil::new_default(Arc::clone(&topology), shape).expect("input"),
            ext.clone(),
            &FftnOptions::default().norm(norm),
            layout,
            Ok(engine),
        )
        .expect("plan")
    };
    let make_io = |plan: &MpiFftPlan<Complex<f64>, Complex<f64>, 2, 1>, ext: &ExtraShape| {
        (
            elem_array(plan.input_pencil(), ext, zero, "src"),
            elem_array(plan.output_pencil(), ext, zero, "dst"),
            plan.allocate_workspace().expect("ws"),
        )
    };

    // For N=2, M=1, descriptor length is 2*2 + 1 + extra_rank + 13 = extra_rank + 18.
    // extra_rank in {45, 46, 47, 110, 111} hits descriptor lengths {63, 64, 65, 128, 129}.
    for extra_rank in [45usize, 46, 47, 110, 111] {
        let extra = ExtraShape::new(vec![1usize; extra_rank]).expect("ones extra shape");
        let plan_a = make_plan(&extra, FftNorm::Backward, engine);
        let plan_b = make_plan(&extra, FftNorm::Forward, engine);
        let mut last_diff_dims = vec![1usize; extra_rank];
        last_diff_dims[extra_rank - 1] = 2;
        let extra_last_diff = ExtraShape::new(last_diff_dims).expect("last-dim extra shape");
        let plan_tail_diff = make_plan(&extra_last_diff, FftNorm::Backward, engine);

        let (src_a, mut dst_a, mut ws_a) = make_io(&plan_a, &extra);
        let mut ws_b = plan_b.allocate_workspace().expect("ws_b");
        let (src_tail, mut dst_tail, mut ws_tail) = make_io(&plan_tail_diff, &extra_last_diff);

        let run = MpiFftRunOptions::default();
        let mut overlap_run = MpiFftRunOptions::default();
        overlap_run.overlap = true;
        macro_rules! check_mm {
            ($what:expr, $r0:expr, $peer:expr) => {
                mismatch::assert_descriptor_mismatch(
                    if rank == 0 { $r0 } else { $peer },
                    &format!("extra_rank={extra_rank}: {}", $what),
                );
            };
        }

        check_mm!(
            "norm-word mismatch",
            plan_b.forward_into(&src_a, &mut dst_a, &mut ws_b, &run, engine),
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &run, engine)
        );
        check_mm!(
            "extra-extent mismatch",
            plan_tail_diff.forward_into(&src_tail, &mut dst_tail, &mut ws_tail, &run, engine),
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &run, engine)
        );
        check_mm!(
            "descriptor+workspace conflict",
            plan_b.forward_into(&src_a, &mut dst_a, &mut ws_a, &run, engine),
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &run, engine)
        );
        check_mm!(
            "descriptor+overlap conflict",
            plan_b.forward_into(&src_a, &mut dst_a, &mut ws_b, &overlap_run, engine),
            plan_a.forward_into(&src_a, &mut dst_a, &mut ws_a, &overlap_run, engine)
        );

        let coll_err = if rank == 0 {
            plan_tail_diff.forward_many_into(
                std::slice::from_ref(&src_tail),
                std::slice::from_mut(&mut dst_tail),
                &mut ws_tail,
                &run,
                engine,
            )
        } else {
            plan_a.forward_many_into(
                std::slice::from_ref(&src_a),
                std::slice::from_mut(&mut dst_a),
                &mut ws_a,
                &run,
                engine,
            )
        };
        assert!(
            matches!(coll_err, Err(pencil_fft::CollectionError::HeaderMismatch)),
            "extra_rank={extra_rank}: collection mismatch returned {coll_err:?}"
        );

        plan_a
            .forward_into(&src_a, &mut dst_a, &mut ws_a, &run, engine)
            .expect("plan A recovers cleanly after descriptor rejections");
    }
}

/// Runs the direct-DFT matrix, one MPI binary per invocation.
#[test]
fn distributed_unified_c2c_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let mut engine = CpuEngine::serial();
        cases::<f64>(&world, &mut engine);
        cases::<f32>(&world, &mut engine);
        layout_errors(&world, &mut engine);
        chunk_boundary_descriptor_cases(&world, &mut engine);
    }
    drop(universe);
}
