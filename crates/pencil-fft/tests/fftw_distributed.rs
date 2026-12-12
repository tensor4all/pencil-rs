#![cfg(all(feature = "distributed", feature = "fftw"))]

//! Native FFTW coverage for distributed R2R and DHT plans.

use std::{sync::Arc, time::Duration};

use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology};
use rustfft::num_traits::{FromPrimitive, ToPrimitive};

use pencil_fft::{
    BackendKind, Complex, DhtPlan, DistributedLayout, PlanOptions, PlanningRigor, R2rKind, R2rPlan,
    TransposeMethod, export_wisdom, forget_wisdom, import_wisdom,
};

const KINDS: [Option<R2rKind>; 2] = [Some(R2rKind::DctII), Some(R2rKind::DstIII)];

fn options() -> PlanOptions {
    PlanOptions::new(PlanningRigor::Estimate, Some(Duration::from_millis(1)))
        .unwrap()
        .with_threads(2)
        .unwrap()
        .with_conserve_memory(true)
}

fn assert_options(actual: PlanOptions, expected: PlanOptions) {
    assert_eq!(actual.requested_threads(), expected.requested_threads());
    assert_eq!(actual.rigor(), expected.rigor());
    assert_eq!(actual.time_limit(), expected.time_limit());
    assert_eq!(actual.wisdom_only(), expected.wisdom_only());
    assert_eq!(actual.conserve_memory(), expected.conserve_memory());
}

fn assert_real_close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= tol * (1.0 + e.abs()), "{a} != {e}");
    }
}

fn assert_values_close<T: Copy + Into<Complex<f64>>>(actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        let actual = actual.into();
        let expected = expected.into();
        assert!(
            (actual - expected).norm() <= 3e-9 * (1.0 + expected.norm()),
            "{actual} != {expected}"
        );
    }
}

fn fill_r2r<T: FromPrimitive>(array: &mut [T], rank: usize, step: f64, offset: f64) {
    array.iter_mut().enumerate().for_each(|(i, value)| {
        *value = T::from_f64((rank * 12 + i) as f64 * step + offset).unwrap();
    });
}

/// Train, export, forget and reimport one wisdom set, then rebuild both
/// surviving native families from wisdom only and check their numerics.
fn run_r2r_dht_wisdom<R>(topology: &Arc<MpiTopology<1>>, shape: [usize; 2], tol: f64)
where
    R: pencil_fft::FftReal + rustfft::num_traits::FromPrimitive + ToPrimitive,
{
    let rank = usize::try_from(topology.rank()).unwrap();
    let trained = PlanOptions::new(PlanningRigor::Measure, None)
        .unwrap()
        .with_threads(2)
        .unwrap()
        .with_conserve_memory(true);
    let only = trained.with_wisdom_only(true);

    forget_wisdom::<R>().unwrap();
    assert!(
        R2rPlan::<R, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            ExtraShape::scalar(),
            KINDS,
            only
        )
        .is_err()
    );
    assert!(
        DhtPlan::<R, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            ExtraShape::scalar(),
            only
        )
        .is_err()
    );

    let trained_r2r = R2rPlan::<R, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        ExtraShape::scalar(),
        KINDS,
        trained,
    )
    .unwrap();
    let trained_dht = DhtPlan::<R, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        ExtraShape::scalar(),
        trained,
    )
    .unwrap();
    assert_options(trained_r2r.options().unwrap(), trained);
    assert_options(trained_dht.options().unwrap(), trained);
    let wisdom = export_wisdom::<R>().unwrap();
    drop((trained_r2r, trained_dht));
    forget_wisdom::<R>().unwrap();
    import_wisdom::<R>(&wisdom).unwrap();

    let rust_r2r =
        R2rPlan::<R, 2, 1>::from_shape(Arc::clone(topology), shape, ExtraShape::scalar(), KINDS)
            .unwrap();
    let rust_dht =
        DhtPlan::<R, 2, 1>::from_shape(Arc::clone(topology), shape, ExtraShape::scalar()).unwrap();

    let r2r = R2rPlan::<R, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        ExtraShape::scalar(),
        KINDS,
        only,
    )
    .unwrap();
    let dht = DhtPlan::<R, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        ExtraShape::scalar(),
        only,
    )
    .unwrap();
    assert_eq!(r2r.backend_kind(), BackendKind::Fftw);
    assert_eq!(dht.backend_kind(), BackendKind::Fftw);
    assert_options(r2r.options().unwrap(), only);
    assert_options(dht.options().unwrap(), only);

    let mut native_input = r2r.allocate_input().unwrap();
    fill_r2r(native_input.as_mut_slice(), rank, 0.11, 0.2);
    let r2r_expected = native_input.as_slice().to_vec();
    let mut native_output = r2r.allocate_output().unwrap();
    let mut workspace = r2r.allocate_workspace().unwrap();
    r2r.forward(&native_input, &mut native_output, &mut workspace)
        .unwrap();
    let mut rust_input = rust_r2r.allocate_input().unwrap();
    rust_input
        .as_mut_slice()
        .copy_from_slice(native_input.as_slice());
    let mut rust_output = rust_r2r.allocate_output().unwrap();
    let mut rust_workspace = rust_r2r.allocate_workspace().unwrap();
    rust_r2r
        .forward(&rust_input, &mut rust_output, &mut rust_workspace)
        .unwrap();
    assert_close(native_output.as_slice(), rust_output.as_slice(), tol);
    let mut recovered = r2r.allocate_input().unwrap();
    r2r.inverse(&native_output, &mut recovered, &mut workspace)
        .unwrap();
    assert_close(recovered.as_slice(), &r2r_expected, tol);

    let mut collection_output = r2r.allocate_output().unwrap();
    collection_output
        .as_mut_slice()
        .fill(R::from_f64(f64::NAN).unwrap());
    r2r.forward_many(
        std::slice::from_ref(&native_input),
        std::slice::from_mut(&mut collection_output),
        &mut workspace,
    )
    .unwrap();
    assert_close(collection_output.as_slice(), native_output.as_slice(), tol);

    let mut dht_input = dht.allocate_input().unwrap();
    fill_r2r(dht_input.as_mut_slice(), rank, 0.07, 0.4);
    let dht_expected = dht_input.as_slice().to_vec();
    let mut dht_output = dht.allocate_output().unwrap();
    let mut dht_workspace = dht.allocate_workspace().unwrap();
    dht.forward(&dht_input, &mut dht_output, &mut dht_workspace)
        .unwrap();
    let mut rust_dht_input = rust_dht.allocate_input().unwrap();
    rust_dht_input
        .as_mut_slice()
        .copy_from_slice(dht_input.as_slice());
    let mut rust_dht_output = rust_dht.allocate_output().unwrap();
    let mut rust_dht_workspace = rust_dht.allocate_workspace().unwrap();
    rust_dht
        .forward(
            &rust_dht_input,
            &mut rust_dht_output,
            &mut rust_dht_workspace,
        )
        .unwrap();
    assert_close(dht_output.as_slice(), rust_dht_output.as_slice(), tol);
    let mut dht_recovered = dht.allocate_input().unwrap();
    dht.inverse(&dht_output, &mut dht_recovered, &mut dht_workspace)
        .unwrap();
    assert_close(dht_recovered.as_slice(), &dht_expected, tol);
    let mut dht_collection = dht.allocate_output().unwrap();
    dht_collection
        .as_mut_slice()
        .fill(R::from_f64(f64::NAN).unwrap());
    dht.forward_many(
        std::slice::from_ref(&dht_input),
        std::slice::from_mut(&mut dht_collection),
        &mut dht_workspace,
    )
    .unwrap();
    assert_close(dht_collection.as_slice(), dht_output.as_slice(), tol);
}

fn assert_close<T: rustfft::num_traits::ToPrimitive>(actual: &[T], expected: &[T], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        let actual = actual.to_f64().unwrap();
        let expected = expected.to_f64().unwrap();
        assert!(
            (actual - expected).abs() <= tol * (1.0 + expected.abs()),
            "{actual} != {expected}"
        );
    }
}

/// Rank-asymmetric descriptors and factory preflight for the surviving
/// families: both must fail before any native planning.
fn run_r2r_dht_factory_mismatches(
    topology: &Arc<MpiTopology<1>>,
    shape: [usize; 2],
    options: PlanOptions,
    size: usize,
    rank: i32,
) {
    if size == 1 {
        return;
    }
    let extra = ExtraShape::scalar();
    let thread_options = options.with_threads(if rank == 0 { 1 } else { 2 }).unwrap();

    macro_rules! assert_typed_case {
        ($case:literal, $result:expr, $expected:pat) => {{
            let result = $result;
            assert!(matches!(result, $expected), "{}: {result:?}", $case);
            println!("CM_FFT_REAL_CASE={} rank={} size={}", $case, rank, size);
        }};
    }

    let result = R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        extra.clone(),
        KINDS,
        thread_options,
    )
    .map(|_| ());
    assert_typed_case!(
        "fftw_r2r_thread_mismatch",
        result,
        Err(pencil_fft::BackendInitError::Local(
            pencil_fft::R2rError::Fft(pencil_fft::FftError::CollectiveDescriptorMismatch)
        ))
    );
    let result = DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        extra.clone(),
        thread_options,
    )
    .map(|_| ());
    assert_typed_case!(
        "fftw_dht_thread_mismatch",
        result,
        Err(pencil_fft::BackendInitError::Local(
            pencil_fft::R2rError::Fft(pencil_fft::FftError::CollectiveDescriptorMismatch)
        ))
    );

    let result = if rank == 0 {
        R2rPlan::<f32, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            extra.clone(),
            KINDS,
            options,
        )
        .map(|_| ())
    } else {
        R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            extra.clone(),
            KINDS,
            options,
        )
        .map(|_| ())
    };
    assert_typed_case!(
        "fftw_r2r_precision_rank_mismatch",
        result,
        Err(pencil_fft::BackendInitError::Local(
            pencil_fft::R2rError::Fft(pencil_fft::FftError::CollectiveDescriptorMismatch)
        ))
    );
    let result = if rank == 0 {
        DhtPlan::<f32, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            extra.clone(),
            options,
        )
        .map(|_| ())
    } else {
        DhtPlan::<f64, 2, 1>::from_shape_with_fftw(Arc::clone(topology), shape, extra, options)
            .map(|_| ())
    };
    assert_typed_case!(
        "fftw_dht_precision_rank_mismatch",
        result,
        Err(pencil_fft::BackendInitError::Local(
            pencil_fft::R2rError::Fft(pencil_fft::FftError::CollectiveDescriptorMismatch)
        ))
    );
}

/// Descriptor disagreement, a matching rebuild, and workspace reuse after a
/// rejected preflight.
fn run_r2r_dht_descriptor_retry(
    topology: &Arc<MpiTopology<1>>,
    shape: [usize; 2],
    options: PlanOptions,
    size: usize,
    rank: i32,
) {
    if size == 1 {
        return;
    }
    let extra = ExtraShape::scalar();
    let mismatched_rigor = PlanOptions::new(
        if rank == 0 {
            PlanningRigor::Measure
        } else {
            PlanningRigor::Estimate
        },
        None,
    )
    .unwrap();
    assert!(
        R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            extra.clone(),
            KINDS,
            mismatched_rigor
        )
        .is_err()
    );
    let mismatched_time = PlanOptions::new(
        PlanningRigor::Estimate,
        Some(Duration::from_millis(if rank == 0 { 1 } else { 2 })),
    )
    .unwrap();
    assert!(
        DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            extra.clone(),
            mismatched_time
        )
        .is_err()
    );
    let mismatched_none_some = PlanOptions::new(
        PlanningRigor::Estimate,
        if rank == 0 {
            None
        } else {
            Some(Duration::from_nanos(1))
        },
    )
    .unwrap();
    assert!(
        DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(topology),
            shape,
            extra.clone(),
            mismatched_none_some
        )
        .is_err()
    );

    for bad_rank in [1, 2] {
        if bad_rank < size {
            let rank_opts =
                PlanOptions::new(PlanningRigor::Estimate, Some(Duration::from_millis(1)))
                    .unwrap()
                    .with_threads(if rank == bad_rank as i32 { 1 } else { 2 })
                    .unwrap();
            assert!(
                R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
                    Arc::clone(topology),
                    shape,
                    extra.clone(),
                    KINDS,
                    rank_opts
                )
                .is_err()
            );
            assert!(
                DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
                    Arc::clone(topology),
                    shape,
                    extra.clone(),
                    rank_opts
                )
                .is_err()
            );
        }
    }
    let retry = R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        extra.clone(),
        KINDS,
        options,
    )
    .unwrap();
    let mut input = retry.allocate_input().unwrap();
    fill_r2r(
        input.as_mut_slice(),
        usize::try_from(rank).unwrap(),
        0.11,
        0.2,
    );
    let mut output = retry.allocate_output().unwrap();
    let mut workspace = retry.allocate_workspace().unwrap();
    retry.forward(&input, &mut output, &mut workspace).unwrap();
    retry.forward(&input, &mut output, &mut workspace).unwrap();
    let dht_retry =
        DhtPlan::<f64, 2, 1>::from_shape_with_fftw(Arc::clone(topology), shape, extra, options)
            .unwrap();
    let mut dht_input = dht_retry.allocate_input().unwrap();
    fill_r2r(
        dht_input.as_mut_slice(),
        usize::try_from(rank).unwrap(),
        0.07,
        0.4,
    );
    let mut dht_output = dht_retry.allocate_output().unwrap();
    let mut dht_workspace = dht_retry.allocate_workspace().unwrap();
    dht_retry
        .forward(&dht_input, &mut dht_output, &mut dht_workspace)
        .unwrap();
    dht_retry
        .forward(&dht_input, &mut dht_output, &mut dht_workspace)
        .unwrap();
}

/// Layout, timing, overlap, in-place and collection contracts for one
/// native plan against its RustFft twin.
fn run_r2r_dht_layout_matrix(
    topology: &Arc<MpiTopology<1>>,
    opts: PlanOptions,
    shape: [usize; 2],
    size: usize,
    rank: i32,
) {
    macro_rules! aux {
        ($plan:ident, $rust:ident, $input:ident, $output:ident, $workspace:ident, $rust_input:ident, $rust_output:ident, $rust_workspace:ident) => {{
            let native_options = $plan.options().unwrap();
            assert_eq!(native_options.rigor(), opts.rigor());
            assert_eq!(native_options.time_limit(), opts.time_limit());
            assert_eq!(native_options.requested_threads(), opts.requested_threads());
            let mut inverse_expected = $plan.allocate_input().unwrap();
            let mut backward_expected = $plan.allocate_input().unwrap();
            $plan
                .inverse(&$output, &mut inverse_expected, &mut $workspace)
                .unwrap();
            $plan
                .backward(&$output, &mut backward_expected, &mut $workspace)
                .unwrap();
            let mut timed_output = $plan.allocate_output().unwrap();
            let timing = $plan
                .forward_with_timing(&$input, &mut timed_output, &mut $workspace)
                .unwrap();
            assert_eq!(timing.stages.len(), 2);
            assert_values_close(timed_output.as_slice(), $output.as_slice());
            let mut inverse = $plan.allocate_input().unwrap();
            let timing = $plan
                .inverse_with_timing(&$output, &mut inverse, &mut $workspace)
                .unwrap();
            assert_eq!(timing.stages.len(), 2);
            assert_values_close(inverse.as_slice(), inverse_expected.as_slice());
            let mut backward = $plan.allocate_input().unwrap();
            let timing = $plan
                .backward_with_timing(&$output, &mut backward, &mut $workspace)
                .unwrap();
            assert_eq!(timing.stages.len(), 2);
            assert_values_close(backward.as_slice(), backward_expected.as_slice());
            let before = timed_output.as_slice().to_vec();
            let forward = $plan.forward_with_overlap(&$input, &mut timed_output, &mut $workspace);
            let reverse = $plan.inverse_with_overlap(&$output, &mut inverse, &mut $workspace);
            let raw = $plan.backward_with_overlap(&$output, &mut backward, &mut $workspace);
            if $plan.layout().transpose_method == TransposeMethod::PointToPoint {
                forward.unwrap();
                reverse.unwrap();
                raw.unwrap();
            } else {
                assert!(forward.is_err() && reverse.is_err() && raw.is_err());
                assert_eq!(timed_output.as_slice(), before.as_slice());
            }
            assert_values_close(timed_output.as_slice(), before.as_slice());
            assert_values_close(inverse.as_slice(), inverse_expected.as_slice());
            assert_values_close(backward.as_slice(), backward_expected.as_slice());

            let before = timed_output.as_slice().to_vec();
            assert!(
                $plan
                    .forward(&$rust_input, &mut timed_output, &mut $workspace)
                    .is_err()
            );
            assert!(
                $plan
                    .forward(&$input, &mut $rust_output, &mut $workspace)
                    .is_err()
            );
            assert!(
                $plan
                    .forward(&$input, &mut timed_output, &mut $rust_workspace)
                    .is_err()
            );
            assert_eq!(timed_output.as_slice(), before.as_slice());

            let mut ip = $plan.allocate_in_place().unwrap();
            ip.view_mut()
                .unwrap()
                .as_mut_slice()
                .copy_from_slice($input.as_slice());
            let mut ip_workspace = $plan.allocate_in_place_workspace().unwrap();
            $plan
                .forward_in_place_with_timing(&mut ip, &mut ip_workspace)
                .unwrap();
            assert_values_close(ip.view().unwrap().as_slice(), $output.as_slice());
            $plan
                .inverse_in_place_with_timing(&mut ip, &mut ip_workspace)
                .unwrap();
            assert_values_close(ip.view().unwrap().as_slice(), inverse_expected.as_slice());
            ip.view_mut()
                .unwrap()
                .as_mut_slice()
                .copy_from_slice($input.as_slice());
            $plan.forward_in_place(&mut ip, &mut ip_workspace).unwrap();
            $plan
                .backward_in_place_with_timing(&mut ip, &mut ip_workspace)
                .unwrap();
            assert_values_close(ip.view().unwrap().as_slice(), backward_expected.as_slice());
            let mut ip_many = vec![
                $plan.allocate_in_place().unwrap(),
                $plan.allocate_in_place().unwrap(),
            ];
            for member in &mut ip_many {
                member
                    .view_mut()
                    .unwrap()
                    .as_mut_slice()
                    .copy_from_slice($input.as_slice());
            }
            $plan
                .forward_many_in_place(&mut ip_many, &mut ip_workspace)
                .unwrap();
            for member in &ip_many {
                assert_values_close(member.view().unwrap().as_slice(), $output.as_slice());
            }
            $plan
                .inverse_many_in_place(&mut ip_many, &mut ip_workspace)
                .unwrap();
            for member in &ip_many {
                assert_values_close(
                    member.view().unwrap().as_slice(),
                    inverse_expected.as_slice(),
                );
            }
            for member in &mut ip_many {
                member
                    .view_mut()
                    .unwrap()
                    .as_mut_slice()
                    .copy_from_slice($input.as_slice());
            }
            $plan
                .forward_many_in_place(&mut ip_many, &mut ip_workspace)
                .unwrap();
            $plan
                .backward_many_in_place(&mut ip_many, &mut ip_workspace)
                .unwrap();
            for member in &ip_many {
                assert_values_close(
                    member.view().unwrap().as_slice(),
                    backward_expected.as_slice(),
                );
            }

            let mut second = $plan.allocate_input().unwrap();
            second.as_mut_slice().copy_from_slice($input.as_slice());
            let many_sources = vec![$input, second];
            let mut many_destinations = vec![
                $plan.allocate_output().unwrap(),
                $plan.allocate_output().unwrap(),
            ];
            $plan
                .forward_many(&many_sources, &mut many_destinations, &mut $workspace)
                .unwrap();
            for destination in &many_destinations {
                assert_values_close(destination.as_slice(), $output.as_slice());
            }
            let mut many_inverse = vec![
                $plan.allocate_input().unwrap(),
                $plan.allocate_input().unwrap(),
            ];
            $plan
                .inverse_many(&many_destinations, &mut many_inverse, &mut $workspace)
                .unwrap();
            for destination in &many_inverse {
                assert_values_close(destination.as_slice(), inverse_expected.as_slice());
            }
            $plan
                .backward_many(&many_destinations, &mut many_inverse, &mut $workspace)
                .unwrap();
            for destination in &many_inverse {
                assert_values_close(destination.as_slice(), backward_expected.as_slice());
            }

            let foreign = if rank == 0 {
                $rust.allocate_input().unwrap()
            } else {
                $plan.allocate_input().unwrap()
            };
            let mut first = $plan.allocate_input().unwrap();
            first
                .as_mut_slice()
                .copy_from_slice(many_sources[0].as_slice());
            let foreign_sources = vec![first, foreign];
            let guarded_before: Vec<Vec<_>> = many_destinations
                .iter()
                .map(|x| x.as_slice().to_vec())
                .collect();
            assert!(
                $plan
                    .forward_many(&foreign_sources, &mut many_destinations, &mut $workspace)
                    .is_err()
            );
            for (got, expected) in many_destinations.iter().zip(&guarded_before) {
                assert_eq!(got.as_slice(), expected.as_slice());
            }

            if size > 1 {
                let other = $plan
                    .with_fftw(
                        PlanOptions::new(PlanningRigor::Patient, Some(Duration::from_millis(2)))
                            .unwrap(),
                    )
                    .unwrap();
                let selected = if rank == 0 { &other } else { &$plan };
                let sources = vec![selected.allocate_input().unwrap()];
                let mut destinations = vec![selected.allocate_output().unwrap()];
                let before = destinations[0].as_slice().to_vec();
                assert!(matches!(
                    selected.forward_many(&sources, &mut destinations, &mut $workspace),
                    Err(pencil_fft::CollectionError::HeaderMismatch)
                ));
                assert_eq!(destinations[0].as_slice(), before.as_slice());
            }
            $plan
                .forward_many(&many_sources, &mut many_destinations, &mut $workspace)
                .unwrap();
        }};
    }

    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        for permute_dims in [false, true] {
            let layout = DistributedLayout {
                transpose_method: method,
                permute_dims,
            };
            let rust_r2r = R2rPlan::<f64, 2, 1>::from_shape_with_layout(
                Arc::clone(topology),
                shape,
                ExtraShape::scalar(),
                KINDS,
                layout,
            )
            .unwrap();
            let r2r = rust_r2r.with_fftw(opts).unwrap();
            assert_eq!(r2r.layout(), layout);
            assert_eq!(r2r.backend_kind(), BackendKind::Fftw);
            let mut a = r2r.allocate_input().unwrap();
            fill_r2r(a.as_mut_slice(), usize::try_from(rank).unwrap(), 0.11, 0.2);
            let original = a.as_slice().to_vec();
            let mut b = r2r.allocate_output().unwrap();
            let mut w = r2r.allocate_workspace().unwrap();
            r2r.forward(&a, &mut b, &mut w).unwrap();
            let mut ra = rust_r2r.allocate_input().unwrap();
            ra.as_mut_slice().copy_from_slice(&original);
            let mut rb = rust_r2r.allocate_output().unwrap();
            let mut rw = rust_r2r.allocate_workspace().unwrap();
            rust_r2r.forward(&ra, &mut rb, &mut rw).unwrap();
            assert_real_close(b.as_slice(), rb.as_slice(), 3e-8);
            assert_eq!(a.as_slice(), original.as_slice());
            aux!(r2r, rust_r2r, a, b, w, ra, rb, rw);

            let rust_dht = DhtPlan::<f64, 2, 1>::from_shape_with_layout(
                Arc::clone(topology),
                shape,
                ExtraShape::scalar(),
                layout,
            )
            .unwrap();
            let dht = rust_dht.with_fftw(opts).unwrap();
            assert_eq!(dht.layout(), layout);
            assert_eq!(dht.backend_kind(), BackendKind::Fftw);
            let mut da = dht.allocate_input().unwrap();
            fill_r2r(da.as_mut_slice(), usize::try_from(rank).unwrap(), 0.07, 0.4);
            let dht_original = da.as_slice().to_vec();
            let mut db = dht.allocate_output().unwrap();
            let mut dw = dht.allocate_workspace().unwrap();
            dht.forward(&da, &mut db, &mut dw).unwrap();
            let mut rda = rust_dht.allocate_input().unwrap();
            rda.as_mut_slice().copy_from_slice(&dht_original);
            let mut rdb = rust_dht.allocate_output().unwrap();
            let mut rdw = rust_dht.allocate_workspace().unwrap();
            rust_dht.forward(&rda, &mut rdb, &mut rdw).unwrap();
            assert_real_close(db.as_slice(), rdb.as_slice(), 3e-8);
            assert_eq!(da.as_slice(), dht_original.as_slice());
            aux!(dht, rust_dht, da, db, dw, rda, rdb, rdw);
        }
    }
}

/// Collection headers carry the descriptor, so a rank-local rebuild with
/// different options is rejected before any member executes.
fn run_r2r_dht_collection_headers(
    topology: &Arc<MpiTopology<1>>,
    shape: [usize; 2],
    options: PlanOptions,
    size: usize,
    rank: i32,
) {
    if size == 1 {
        return;
    }
    let alternate_options = options.with_threads(1).unwrap();
    macro_rules! assert_header_rejected {
        ($base:expr, $alternate:expr, $case:literal) => {{
            let base = $base;
            let alternate = $alternate;
            let selected = if rank == 0 { &alternate } else { &base };
            let mut source = selected.allocate_input().unwrap();
            source.as_mut_slice().fill(0.25);
            let source_before = source.as_slice().to_vec();
            let mut destination = selected.allocate_output().unwrap();
            let destination_before = destination.as_slice().to_vec();
            let mut workspace = selected.allocate_workspace().unwrap();
            let result = selected.forward_many(
                std::slice::from_ref(&source),
                std::slice::from_mut(&mut destination),
                &mut workspace,
            );
            assert!(
                matches!(result, Err(pencil_fft::CollectionError::HeaderMismatch)),
                "fftw collection header mismatch {}: {result:?}",
                $case
            );
            assert_eq!(source.as_slice(), source_before.as_slice(), "{}", $case);
            assert_eq!(
                destination.as_slice(),
                destination_before.as_slice(),
                "{}",
                $case
            );
            println!("CM_FFT_REAL_CASE={} rank={} size={}", $case, rank, size);
        }};
    }
    let r2r = R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        ExtraShape::scalar(),
        KINDS,
        options,
    )
    .unwrap();
    let alternate = r2r.with_fftw(alternate_options).unwrap();
    assert_header_rejected!(r2r, alternate, "fftw_r2r_collection_header");
    let dht = DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
        Arc::clone(topology),
        shape,
        ExtraShape::scalar(),
        options,
    )
    .unwrap();
    let alternate = dht.with_fftw(alternate_options).unwrap();
    assert_header_rejected!(dht, alternate, "fftw_dht_collection_header");
}

#[test]
#[ignore = "MPI must be launched explicitly by the parent test runner"]
fn fftw_distributed_r2r_dht_families_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert!(matches!(size, 1 | 4 | 6));
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let shape = [4 * size, 3];
    let opts = options();
    run_r2r_dht_factory_mismatches(&topology, shape, opts, size, world.rank());
    run_r2r_dht_descriptor_retry(&topology, shape, opts, size, world.rank());
    run_r2r_dht_collection_headers(&topology, shape, opts, size, world.rank());
    run_r2r_dht_layout_matrix(&topology, opts, shape, size, world.rank());
    if world.rank() == 0 {
        eprintln!(
            "FFTW native f32: {}",
            pencil_fft::runtime_version::<f32>().unwrap()
        );
        eprintln!(
            "FFTW native f64: {}",
            pencil_fft::runtime_version::<f64>().unwrap()
        );
        println!(
            "PASSED fftw_distributed_r2r_dht_families_one_mpi_binary rank={} size={}",
            world.rank(),
            size
        );
    }
    world.barrier();
}

#[test]
#[ignore = "MPI must be launched explicitly by the parent test runner"]
fn fftw_distributed_wisdom_only_r2r_dht() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert!(matches!(size, 1 | 4 | 6));
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let shape = [4 * size, 3];
    run_r2r_dht_wisdom::<f64>(&topology, shape, 3e-9);
    run_r2r_dht_wisdom::<f32>(&topology, shape, 3e-5);
    if world.rank() == 0 {
        println!("PASSED fftw_distributed_wisdom_only_r2r_dht size={size}");
    }
    world.barrier();
}

#[test]
#[ignore = "MPI must be launched explicitly by the parent test runner"]
fn fftw_distributed_native_r2r_dht_matrix() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert!(matches!(size, 1 | 4 | 6), "run with 1, 4, or 6 ranks");
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let opts = options();
    let shape = [4 * size, 3];

    for elements in 0..2 {
        if elements == 0 {
            let rust = R2rPlan::<f32, 2, 1>::from_shape(
                Arc::clone(&topology),
                shape,
                ExtraShape::scalar(),
                KINDS,
            )
            .unwrap();
            let native = R2rPlan::<f32, 2, 1>::from_shape_with_fftw(
                Arc::clone(&topology),
                shape,
                ExtraShape::scalar(),
                KINDS,
                opts,
            )
            .unwrap();
            assert_eq!(native.backend_kind(), BackendKind::Fftw);
            let mut input = native.allocate_input().unwrap();
            fill_r2r(
                input.as_mut_slice(),
                usize::try_from(world.rank()).unwrap(),
                0.03,
                -0.2,
            );
            let mut output = native.allocate_output().unwrap();
            let mut workspace = native.allocate_workspace().unwrap();
            native.forward(&input, &mut output, &mut workspace).unwrap();
            let mut expected_output = rust.allocate_output().unwrap();
            let mut rust_workspace = rust.allocate_workspace().unwrap();
            rust.forward(&input, &mut expected_output, &mut rust_workspace)
                .unwrap();
            for (actual, expected) in output.as_slice().iter().zip(expected_output.as_slice()) {
                assert!(
                    (f64::from(*actual) - f64::from(*expected)).abs() < 3e-5,
                    "{actual} != {expected}"
                );
            }
        } else {
            let rust = DhtPlan::<f32, 2, 1>::from_shape(
                Arc::clone(&topology),
                shape,
                ExtraShape::scalar(),
            )
            .unwrap();
            let native = DhtPlan::<f32, 2, 1>::from_shape_with_fftw(
                Arc::clone(&topology),
                shape,
                ExtraShape::scalar(),
                opts,
            )
            .unwrap();
            assert_eq!(native.backend_kind(), BackendKind::Fftw);
            let mut input = native.allocate_input().unwrap();
            fill_r2r(
                input.as_mut_slice(),
                usize::try_from(world.rank()).unwrap(),
                0.02,
                -0.1,
            );
            let mut output = native.allocate_output().unwrap();
            let mut workspace = native.allocate_workspace().unwrap();
            native.forward(&input, &mut output, &mut workspace).unwrap();
            let mut expected_output = rust.allocate_output().unwrap();
            let mut rust_workspace = rust.allocate_workspace().unwrap();
            rust.forward(&input, &mut expected_output, &mut rust_workspace)
                .unwrap();
            for (actual, expected) in output.as_slice().iter().zip(expected_output.as_slice()) {
                assert!(
                    (f64::from(*actual) - f64::from(*expected)).abs() < 3e-5,
                    "{actual} != {expected}"
                );
            }
        }
    }

    run_r2r_dht_layout_matrix(&topology, opts, shape, size, world.rank());
    if world.rank() == 0 {
        println!(
            "PASSED fftw_distributed_native_r2r_dht_matrix rank={} size={}",
            world.rank(),
            size
        );
    }
    world.barrier();
}
