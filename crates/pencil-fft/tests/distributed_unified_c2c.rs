//! Numerics of the unified distributed complex plan against the legacy C2C plan.
//!
//! One MPI binary per invocation: the single test initializes MPI once and
//! drops every topology and array before the universe is released. Run it with
//! `mpiexec --oversubscribe -n {1,4,6} ... --test-threads=1`.
//!
//! Both plans compute the same route with the same local FFT library, so only
//! the accumulation order and the local plan internals can differ. The bound is
//! relative to the largest expected magnitude of the compared pair, with a floor
//! of one: `1e-11` for `f64` and `2e-4` for `f32`. The normalization cases
//! scale the legacy result by the product of the selected transform lengths and
//! use the same bound. A round trip against the original input uses its own
//! relative bound.

use std::{sync::Arc, time::Duration};

use mpi::{datatype::Equivalence, topology::Communicator};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    AxisSelection, C2cPlan, Complex, DistributedLayout, FftNorm, FftReal, FftnOptions, MpiFftError,
    MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace, TransposeMethod,
};
use tenferro_tensor::TensorScalar;

trait TestReal: FftReal + std::fmt::Debug {
    fn from_value(value: f64) -> Self;
    fn to_value(value: Self) -> f64;
    /// Relative bound for the unified-versus-legacy comparison.
    fn legacy_bound() -> f64;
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

    fn legacy_bound() -> f64 {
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

    fn legacy_bound() -> f64 {
        1e-11
    }

    fn round_trip_bound() -> f64 {
        1e-10
    }
}

fn maximum<S: TestReal>(values: &[Complex<S>]) -> f64 {
    values.iter().fold(0.0f64, |maximum, value| {
        maximum.max(S::to_value(value.re).abs().max(S::to_value(value.im).abs()))
    })
}

/// Compares `actual` with `expected / divisor` under a relative bound.
fn compare<S: TestReal>(
    case: &str,
    actual: &[Complex<S>],
    expected: &[Complex<S>],
    divisor: f64,
    bound: f64,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{case}: local length mismatch"
    );
    let scale = (maximum(expected) / divisor).max(1.0);
    let tolerance = bound * scale;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let expected_re = S::to_value(expected.re) / divisor;
        let expected_im = S::to_value(expected.im) / divisor;
        // Each part is compared alone, so a NaN in one does not hide behind the
        // other's error.
        let difference_re = (S::to_value(actual.re) - expected_re).abs();
        let difference_im = (S::to_value(actual.im) - expected_im).abs();
        assert!(
            difference_re <= tolerance && difference_im <= tolerance,
            "{case}: element {index} differs by ({difference_re:e}, {difference_im:e}) (tolerance {tolerance:e})"
        );
    }
}

/// A deterministic local dataset that is not symmetric under the route.
fn source_array<S: TestReal, const N: usize, const M: usize>(
    pencil: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
) -> PencilArray<Complex<S>, N, M> {
    let mut counter = 0u64;
    PencilArray::from_fn(pencil, extra.clone(), || {
        let index = counter;
        counter += 1;
        let re = ((index * 7 % 13) as f64) - 6.0;
        let im = ((index * 5 % 11) as f64) - 5.0;
        Complex::new(S::from_value(re), S::from_value(im))
    })
    .expect("local source allocation")
}

fn zero_array<S: TestReal, const N: usize, const M: usize>(
    pencil: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
) -> PencilArray<Complex<S>, N, M> {
    PencilArray::from_elem(
        pencil,
        extra.clone(),
        Complex::new(S::from_value(0.0), S::from_value(0.0)),
    )
    .expect("local array allocation")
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

/// Asserts the timing structure of one complex-plan run: one FFT phase per
/// route stage, the transition between stages `i` and `i + 1` in slot `i`, and
/// the initial transition, when the route has one, in slot 0.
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
        // Every pair of consecutive stages is a scheduled step, so every slot
        // but the last holds one transition; slot 0 may also hold the initial
        // transition of the complex route.
        let between = u64::from(index + 1 < stages);
        assert!(
            slot.transition_calls >= between
                && slot.transition_calls <= between + u64::from(index == 0),
            "{case}: slot {index} holds {} transitions, expected {between} plus at most one initial",
            slot.transition_calls
        );
        slots += slot.total;
    }
    assert!(
        slots <= timing.total,
        "{case}: the slots exceed the run total"
    );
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

/// Compares the unified plan against the legacy C2C plan for one configuration.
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

    let legacy = C2cPlan::<S, N, M>::from_shape_with_selection_and_layout(
        Arc::clone(topology),
        shape,
        extra.clone(),
        AxisSelection::from_indices(selection).expect("valid selection"),
        layout,
    )
    .expect("legacy plan");

    let input = Pencil::new_default(Arc::clone(topology), shape).expect("input pencil");
    let unnormalized = FftnOptions::default().axes(axes.to_vec());
    let plan = MpiFftPlan::<Complex<S>, Complex<S>, N, M>::fftn(
        input,
        extra.clone(),
        &unnormalized,
        layout,
    )
    .expect("unified plan");
    assert_eq!(plan.input_pencil().global_shape(), &shape);
    assert_eq!(
        plan.output_pencil().global_shape(),
        legacy.output_pencil().global_shape()
    );

    let source = source_array::<S, N, M>(plan.input_pencil().clone(), extra);
    let legacy_source = source_array::<S, N, M>(legacy.input_pencil().clone(), extra);
    assert_eq!(
        source.as_slice(),
        legacy_source.as_slice(),
        "{case}: the two plans must see the same local input"
    );
    let source_copy = source.as_slice().to_vec();

    let mut workspace: MpiFftWorkspace<Complex<S>, N, M> =
        plan.allocate_workspace().expect("unified workspace");
    let mut legacy_workspace = legacy
        .allocate_out_of_place_workspace()
        .expect("legacy workspace");
    let run = MpiFftRunOptions::default();

    let mut transformed = zero_array::<S, N, M>(plan.output_pencil().clone(), extra);
    let mut legacy_transformed = zero_array::<S, N, M>(legacy.output_pencil().clone(), extra);
    let report = plan
        .forward_into(&source, &mut transformed, &mut workspace, &run)
        .expect("unified forward");
    assert_eq!(
        report.timing, None,
        "{case}: a run without timing reports none"
    );
    legacy
        .forward(
            &legacy_source,
            &mut legacy_transformed,
            &mut legacy_workspace,
        )
        .expect("legacy forward");
    compare::<S>(
        &format!("{case} forward default-norm"),
        transformed.as_slice(),
        legacy_transformed.as_slice(),
        1.0,
        S::legacy_bound(),
    );

    let mut back = zero_array::<S, N, M>(plan.input_pencil().clone(), extra);
    let mut legacy_back = zero_array::<S, N, M>(legacy.input_pencil().clone(), extra);
    plan.inverse_into(&transformed, &mut back, &mut workspace, &run)
        .expect("unified inverse");
    legacy
        .inverse(&legacy_transformed, &mut legacy_back, &mut legacy_workspace)
        .expect("legacy inverse");
    compare::<S>(
        &format!("{case} inverse default-norm"),
        back.as_slice(),
        legacy_back.as_slice(),
        1.0,
        S::legacy_bound(),
    );
    compare::<S>(
        &format!("{case} in place round trip"),
        back.as_slice(),
        source.as_slice(),
        1.0,
        S::round_trip_bound(),
    );

    // The normalization matrix. `legacy_forward` is the unnormalized spectrum,
    // `legacy_transformed` the same spectrum in the output layout, and
    // `legacy_backward` the unnormalized positive-sign transform of it. One
    // norm applies per stage axis, so the whole-transform factor is the product
    // of the selected lengths.
    let lengths = selected_lengths(shape, selection);
    let mut legacy_forward = zero_array::<S, N, M>(legacy.output_pencil().clone(), extra);
    legacy
        .forward(&legacy_source, &mut legacy_forward, &mut legacy_workspace)
        .expect("legacy forward");
    let mut legacy_backward = zero_array::<S, N, M>(legacy.input_pencil().clone(), extra);
    legacy
        .backward(
            &legacy_transformed,
            &mut legacy_backward,
            &mut legacy_workspace,
        )
        .expect("legacy backward");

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
        let mut destination = zero_array::<S, N, M>(plan.output_pencil().clone(), extra);
        plan.forward_into(&source, &mut destination, &mut workspace, &run)
            .expect("unified forward");
        compare::<S>(
            &format!("{case} forward {norm:?}"),
            destination.as_slice(),
            legacy_forward.as_slice(),
            forward_divisor,
            S::legacy_bound(),
        );
        let mut restored = zero_array::<S, N, M>(plan.input_pencil().clone(), extra);
        plan.inverse_into(&legacy_transformed, &mut restored, &mut workspace, &run)
            .expect("unified inverse");
        compare::<S>(
            &format!("{case} inverse {norm:?}"),
            restored.as_slice(),
            legacy_backward.as_slice(),
            inverse_divisor,
            S::legacy_bound(),
        );
        // Forward and inverse of one plan cancel at every normalization.
        plan.inverse_into(&destination, &mut restored, &mut workspace, &run)
            .expect("unified inverse round trip");
        compare::<S>(
            &format!("{case} round trip {norm:?}"),
            restored.as_slice(),
            source.as_slice(),
            1.0,
            S::round_trip_bound(),
        );
    }

    // In place: the default normalization matches the legacy in-place methods.
    let mut carrier = plan.allocate_in_place().expect("unified carrier");
    let mut legacy_carrier = legacy.allocate_in_place().expect("legacy carrier");
    carrier
        .view_mut()
        .expect("carrier input view")
        .as_mut_slice()
        .copy_from_slice(source.as_slice());
    legacy_carrier
        .view_mut()
        .expect("legacy carrier input view")
        .as_mut_slice()
        .copy_from_slice(source.as_slice());
    let mut in_place_workspace = plan
        .allocate_in_place_workspace()
        .expect("unified in-place workspace");
    let mut legacy_in_place_workspace = legacy
        .allocate_in_place_workspace()
        .expect("legacy in-place workspace");
    plan.forward_in_place(&mut carrier, &mut in_place_workspace, &run)
        .expect("unified forward in place");
    legacy
        .forward_in_place(&mut legacy_carrier, &mut legacy_in_place_workspace)
        .expect("legacy forward in place");
    compare::<S>(
        &format!("{case} forward in place"),
        carrier.view().expect("output view").as_slice(),
        legacy_carrier
            .view()
            .expect("legacy output view")
            .as_slice(),
        1.0,
        S::legacy_bound(),
    );
    plan.inverse_in_place(&mut carrier, &mut in_place_workspace, &run)
        .expect("unified inverse in place");
    legacy
        .inverse_in_place(&mut legacy_carrier, &mut legacy_in_place_workspace)
        .expect("legacy inverse in place");
    compare::<S>(
        &format!("{case} inverse in place"),
        carrier.view().expect("input view").as_slice(),
        legacy_carrier.view().expect("legacy input view").as_slice(),
        1.0,
        S::legacy_bound(),
    );
    compare::<S>(
        &format!("{case} in place round trip"),
        carrier.view().expect("input view").as_slice(),
        source.as_slice(),
        1.0,
        S::round_trip_bound(),
    );

    // Timing: the same run reports one FFT phase per route stage and leaves
    // the numerics alone, out of place and in place.
    let mut timed_run = MpiFftRunOptions::default();
    timed_run.timing = true;
    let mut timed = zero_array::<S, N, M>(plan.output_pencil().clone(), extra);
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
    let mut timed_back = zero_array::<S, N, M>(plan.input_pencil().clone(), extra);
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
    compare::<S>(
        &format!("{case} timed forward in place"),
        carrier.view().expect("output view").as_slice(),
        transformed.as_slice(),
        1.0,
        S::legacy_bound(),
    );
    let report = plan
        .inverse_in_place(&mut carrier, &mut in_place_workspace, &timed_run)
        .expect("unified timed inverse in place");
    assert_timing(
        &report,
        selection.len(),
        &format!("{case} inverse in place"),
    );
    compare::<S>(
        &format!("{case} timed in place round trip"),
        carrier.view().expect("input view").as_slice(),
        source.as_slice(),
        1.0,
        S::round_trip_bound(),
    );

    // Overlap: a point-to-point route computes the same runs with each local
    // stage inside the transition that precedes it, in both directions and
    // with the same per-slot structure. A collective route rejects the option
    // on every rank before it writes anything.
    let mut overlap_run = MpiFftRunOptions::default();
    overlap_run.overlap = true;
    if method == TransposeMethod::PointToPoint {
        let mut overlapped = zero_array::<S, N, M>(plan.output_pencil().clone(), extra);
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
        let mut overlapped_back = zero_array::<S, N, M>(plan.input_pencil().clone(), extra);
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
        carrier
            .view_mut()
            .expect("carrier input view")
            .as_mut_slice()
            .copy_from_slice(source.as_slice());
        let before = carrier.view().expect("input view").as_slice().to_vec();
        match plan.forward_in_place(&mut carrier, &mut in_place_workspace, &overlap_run) {
            Err(MpiFftError::Unsupported(reason)) => assert_eq!(
                reason, "MpiFftRunOptions::overlap with an in-place run",
                "{case}"
            ),
            other => panic!("{case}: overlap was accepted for an in-place run: {other:?}"),
        }
        assert_eq!(
            carrier.view().expect("input view").as_slice(),
            before.as_slice(),
            "{case}: the rejected in-place run wrote its carrier"
        );
    } else {
        let mut rejected = zero_array::<S, N, M>(plan.output_pencil().clone(), extra);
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

/// Runs the unified-versus-legacy matrix, one MPI binary per invocation.
#[test]
fn distributed_unified_c2c_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        cases::<f64>(&world);
        cases::<f32>(&world);
    }
    drop(universe);
}
