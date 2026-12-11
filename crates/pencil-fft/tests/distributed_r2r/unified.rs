use super::{
    AxisSelection, Complex, DistributedLayout, FftError, MpiTopology, Pencil, PencilArray, R2rKind,
    TestValue, TransposeMethod, check_slice, dht_oracle, fill_slice, fill_view, logical_scale,
    tensor_oracle, value_tensor,
};
use mpi::traits::*;
use pencil_array::ExtraShape;
use pencil_fft::{
    DhtnOptions, MpiFftError, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, R2rNorm, R2rnOptions,
};
use std::{sync::Arc, time::Duration};
use tenferro_fft::R2rKind as BackendKind;

type Plan<T> = MpiFftPlan<T, T, 3, 1>;
const SHAPE: [usize; 3] = [3, 2, 5];
/// Both families select these axes, so a route always has `AXES.len()` stages.
const AXES: [isize; 2] = [-1, 0];
const KINDS: [(R2rKind, BackendKind); 8] = [
    (R2rKind::DctI, BackendKind::DctI),
    (R2rKind::DctII, BackendKind::DctII),
    (R2rKind::DctIII, BackendKind::DctIII),
    (R2rKind::DctIV, BackendKind::DctIV),
    (R2rKind::DstI, BackendKind::DstI),
    (R2rKind::DstII, BackendKind::DstII),
    (R2rKind::DstIII, BackendKind::DstIII),
    (R2rKind::DstIV, BackendKind::DstIV),
];

/// Whether the layout accepts the overlap run option: only a point-to-point
/// route does.
fn overlaps(layout: DistributedLayout) -> bool {
    layout.transpose_method == TransposeMethod::PointToPoint
}

/// Asserts the timing structure of one real-to-real run: one FFT phase per
/// route stage, the transition between stages `i` and `i + 1` in slot `i`, and
/// the input and output redistributions left out of the slots.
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

fn exercise<T: TestValue>(
    plan: &Plan<T>,
    input: &[Complex<f64>],
    reverse_input: &[Complex<f64>],
    oracle: impl Fn(&[Complex<f64>], bool) -> Vec<Complex<f64>>,
    round_trip_scale: f64,
    layout: DistributedLayout,
    case: &str,
) {
    let stages = AXES.len();
    let extra = plan.extra_shape().clone();
    let zero = T::from_parts(0.0, 0.0);
    let mut src = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
    let mut dst =
        PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
    let mut restored =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    fill_slice(src.as_mut_slice(), plan.input_pencil(), &extra, input);
    let snapshot = src.as_slice().to_vec();
    let forward = oracle(input, false);
    let report = plan.forward_into(&src, &mut dst, &mut ws, &run).unwrap();
    assert_eq!(
        report.timing, None,
        "{case}: a run without timing reports none"
    );
    check_slice(dst.as_slice(), dst.pencil(), &extra, &forward, case);
    assert_eq!(src.as_slice(), snapshot);

    fill_slice(
        dst.as_mut_slice(),
        plan.output_pencil(),
        &extra,
        reverse_input,
    );
    let snapshot = dst.as_slice().to_vec();
    let inverse = oracle(reverse_input, true);
    plan.inverse_into(&dst, &mut restored, &mut ws, &run)
        .unwrap();
    check_slice(
        restored.as_slice(),
        restored.pencil(),
        &extra,
        &inverse,
        case,
    );
    assert_eq!(dst.as_slice(), snapshot);

    let mut carrier = plan.allocate_in_place().unwrap();
    let mut in_place = plan.allocate_in_place_workspace().unwrap();
    fill_view(&mut carrier.view_mut().unwrap(), input);
    plan.forward_in_place(&mut carrier, &mut in_place, &run)
        .unwrap();
    let actual = carrier.view().unwrap();
    assert!(actual.pencil().same_layout(plan.output_pencil()));
    check_slice(actual.as_slice(), actual.pencil(), &extra, &forward, case);
    plan.inverse_in_place(&mut carrier, &mut in_place, &run)
        .unwrap();
    let actual = carrier.view().unwrap();
    assert!(actual.pencil().same_layout(plan.input_pencil()));
    let expected: Vec<_> = input
        .iter()
        .map(|value| *value * round_trip_scale)
        .collect();
    check_slice(actual.as_slice(), actual.pencil(), &extra, &expected, case);

    // Timing: the same walk reports one FFT phase per route stage and leaves
    // the numerics alone, out of place and in place.
    let mut timed_run = MpiFftRunOptions::default();
    timed_run.timing = true;
    let mut timed_dst =
        PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
    let report = plan
        .forward_into(&src, &mut timed_dst, &mut ws, &timed_run)
        .unwrap();
    check_slice(
        timed_dst.as_slice(),
        timed_dst.pencil(),
        &extra,
        &forward,
        case,
    );
    assert_timing(&report, stages, &format!("{case} forward"));
    let mut timed_restored =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
    let report = plan
        .inverse_into(&timed_dst, &mut timed_restored, &mut ws, &timed_run)
        .unwrap();
    assert_timing(&report, stages, &format!("{case} inverse"));
    fill_view(&mut carrier.view_mut().unwrap(), input);
    let report = plan
        .forward_in_place(&mut carrier, &mut in_place, &timed_run)
        .unwrap();
    assert_timing(&report, stages, &format!("{case} forward in place"));
    let actual = carrier.view().unwrap();
    check_slice(actual.as_slice(), actual.pencil(), &extra, &forward, case);
    let report = plan
        .inverse_in_place(&mut carrier, &mut in_place, &timed_run)
        .unwrap();
    assert_timing(&report, stages, &format!("{case} inverse in place"));
    let actual = carrier.view().unwrap();
    check_slice(actual.as_slice(), actual.pencil(), &extra, &expected, case);

    // Overlap: a point-to-point route computes the same result with each local
    // stage inside the transition that precedes it, in both directions.
    if overlaps(layout) {
        let mut overlap_run = MpiFftRunOptions::default();
        overlap_run.timing = true;
        overlap_run.overlap = true;
        let mut overlapped =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
        let report = plan
            .forward_into(&src, &mut overlapped, &mut ws, &overlap_run)
            .unwrap();
        assert_eq!(
            overlapped.as_slice(),
            timed_dst.as_slice(),
            "{case}: overlap changed the forward numerics"
        );
        assert_timing(&report, stages, &format!("{case} overlapped forward"));
        let mut overlapped_back =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
        let report = plan
            .inverse_into(&overlapped, &mut overlapped_back, &mut ws, &overlap_run)
            .unwrap();
        assert_eq!(
            overlapped_back.as_slice(),
            timed_restored.as_slice(),
            "{case}: overlap changed the inverse numerics"
        );
        assert_timing(&report, stages, &format!("{case} overlapped inverse"));
        // An overlapped in-place run is rejected before the carrier changes.
        let mut in_place_run = MpiFftRunOptions::default();
        in_place_run.overlap = true;
        fill_view(&mut carrier.view_mut().unwrap(), input);
        let before = carrier.view().unwrap().as_slice().to_vec();
        match plan.forward_in_place(&mut carrier, &mut in_place, &in_place_run) {
            Err(MpiFftError::Unsupported(reason)) => assert_eq!(
                reason, "MpiFftRunOptions::overlap with an in-place run",
                "{case}"
            ),
            other => panic!("{case}: overlap was accepted for an in-place run: {other:?}"),
        }
        assert_eq!(
            carrier.view().unwrap().as_slice(),
            before.as_slice(),
            "{case}: the rejected in-place run wrote its carrier"
        );
    }
}

fn r2r<T: TestValue>(
    input: Arc<Pencil<3, 1>>,
    extra: &ExtraShape,
    layout: DistributedLayout,
    kinds: &[(R2rKind, BackendKind)],
    norm: R2rNorm,
) {
    let options = R2rnOptions::default()
        .axes(AXES.to_vec())
        .kinds(kinds.iter().map(|&(_, kind)| kind).collect())
        .norm(norm);
    let plan = Plan::<T>::r2rn(input, extra.clone(), &options, layout).unwrap();
    let a0 = kinds.last().unwrap().0;
    let a2 = kinds[0].0;
    let normalized = norm == R2rNorm::Inverse;
    let factor = logical_scale(a0, SHAPE[0]) * logical_scale(a2, SHAPE[2]);
    let round_trip_scale = if normalized { factor.recip() } else { factor };
    exercise(
        &plan,
        &value_tensor::<T, _>(SHAPE, extra.dimensions(), 2.0),
        &value_tensor::<T, _>(SHAPE, extra.dimensions(), -3.0),
        |values, inverse| {
            tensor_oracle(
                values,
                SHAPE,
                extra.dimensions(),
                [Some(a0), None, Some(a2)],
                inverse,
                normalized,
            )
        },
        round_trip_scale,
        layout,
        &format!("unified R2R {:?}/{:?} {norm:?} {layout:?}", a0, a2),
    );
}

fn dht<T: TestValue>(
    input: Arc<Pencil<3, 1>>,
    extra: &ExtraShape,
    layout: DistributedLayout,
    norm: R2rNorm,
) {
    let options = DhtnOptions::default().axes(AXES.to_vec()).norm(norm);
    let plan = Plan::<T>::dhtn(input, extra.clone(), &options, layout).unwrap();
    let selected = AxisSelection::from_indices([0, 2]).unwrap();
    let normalized = norm == R2rNorm::Inverse;
    let factor = (SHAPE[0] * SHAPE[2]) as f64;
    let round_trip_scale = if normalized { factor.recip() } else { factor };
    exercise(
        &plan,
        &value_tensor::<T, _>(SHAPE, extra.dimensions(), 2.0),
        &value_tensor::<T, _>(SHAPE, extra.dimensions(), -3.0),
        |values, _| dht_oracle(values, SHAPE, extra.dimensions(), selected, normalized),
        round_trip_scale,
        layout,
        &format!("unified DHT {norm:?} {layout:?}"),
    );
}

pub(super) fn check(topology: &Arc<MpiTopology<1>>) {
    let input = Pencil::new_default(topology.clone(), SHAPE).unwrap();
    let extra = ExtraShape::new(vec![1, 2, 1, 1, 3, 1]).unwrap();
    for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        for permute_dims in [true, false] {
            let layout = DistributedLayout {
                transpose_method,
                permute_dims,
            };
            let kinds = [KINDS[4], KINDS[1]];
            for norm in [R2rNorm::None, R2rNorm::Inverse] {
                r2r::<f32>(input.clone(), &extra, layout, &kinds, norm);
                r2r::<Complex<f64>>(input.clone(), &extra, layout, &kinds, norm);
                dht::<f64>(input.clone(), &extra, layout, norm);
                dht::<Complex<f32>>(input.clone(), &extra, layout, norm);
            }
        }
    }
    for kind in KINDS {
        r2r::<f64>(
            input.clone(),
            &extra,
            DistributedLayout::default(),
            &[kind],
            R2rNorm::None,
        );
    }
    errors(topology, &input);
}

fn errors(topology: &Arc<MpiTopology<1>>, input: &Arc<Pencil<3, 1>>) {
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout::default();
    let rank = topology.communicator().rank();
    let r2r =
        |options: &R2rnOptions| Plan::<f64>::r2rn(input.clone(), extra.clone(), options, layout);
    let dht =
        |options: &DhtnOptions| Plan::<f64>::dhtn(input.clone(), extra.clone(), options, layout);
    let options = R2rnOptions::default().axes(vec![-1, 0]);
    assert!(matches!(
        r2r(&options.clone().axes(vec![-1, 2])),
        Err(MpiFftError::DuplicateAxes { axis: 2 })
    ));
    assert!(matches!(
        dht(&DhtnOptions::default().axes(vec![3])),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    assert!(matches!(
        r2r(&options.clone().shape(Some(vec![5, 3]))),
        Err(MpiFftError::Unsupported(_))
    ));
    for actual in [0, 3] {
        assert!(matches!(
            r2r(&options.clone().kinds(vec![BackendKind::DctII; actual])),
            Err(MpiFftError::InvalidKinds { axes: 2, actual: got }) if got == actual
        ));
    }

    let single = Pencil::new_default(topology.clone(), [1, 2, 5]).unwrap();
    let dct1 = R2rnOptions::default()
        .axes(vec![0])
        .kinds(vec![BackendKind::DctI]);
    assert!(matches!(
        Plan::<f64>::r2rn(single, extra.clone(), &dct1, layout),
        Err(MpiFftError::LocalR2r(
            pencil_fft::LocalR2rError::InvalidLength
        ))
    ));

    if topology.communicator().size() > 1 {
        let mismatch = |result| {
            assert!(matches!(
                result,
                Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
            ))
        };
        let norm = if rank == 0 {
            R2rNorm::None
        } else {
            R2rNorm::Inverse
        };
        let unequal_kind = if rank == 0 {
            BackendKind::DctII
        } else {
            BackendKind::DstI
        };
        mismatch(r2r(&options.clone().norm(norm)));
        mismatch(r2r(&options.kinds(vec![unequal_kind])));
        mismatch(if rank == 0 {
            r2r(&R2rnOptions::default())
        } else {
            dht(&DhtnOptions::default())
        });

        let equivalent = if rank == 0 {
            R2rnOptions::default()
                .axes(vec![-1, 0])
                .kinds(vec![BackendKind::DstI, BackendKind::DctII])
        } else {
            R2rnOptions::default()
                .axes(vec![0, 2])
                .kinds(vec![BackendKind::DctII, BackendKind::DstI])
        };
        assert!(r2r(&equivalent).is_ok());
    }
}
