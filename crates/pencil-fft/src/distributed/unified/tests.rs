use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};

use super::*;
use crate::distributed::{FftError, MPI_TEST_LOCK};
use crate::{Complex, DistributedLayout, FftNorm, FftnOptions};

/// The descriptor tag and the manifest pin must move together.
#[test]
fn pinned_backend_revision_matches_the_manifest() {
    let manifest = include_str!("../../../Cargo.toml");
    let pin = format!("rev = \"{TENFERRO_REVISION_TAG:016x}");
    assert!(
        manifest.contains(&pin),
        "the tenferro pin in Cargo.toml does not start with the descriptor tag {TENFERRO_REVISION_TAG:016x}"
    );
}

/// The backend error stays reachable through the public error's source, so a
/// caller can inspect the structured cause instead of the message alone.
#[test]
fn backend_error_keeps_its_source() {
    use std::error::Error as _;

    let backend = tenferro_tensor::Error::shape_mismatch("add", [2], [3]);
    let message = backend.to_string();
    let error = map_backend(backend);
    let source = error.source().expect("the backend error is the source");
    assert_eq!(source.to_string(), message);
}

/// The plan-owned engine retains without a cap, so a stage larger than the
/// backend's 100 MiB default keeps its pooled scratch instead of allocating it
/// again on every execution. This holds for the caller's adopted engine too.
#[test]
fn plan_engine_retains_every_pooled_buffer() {
    let exec = LocalExec::adopt(tenferro_cpu::CpuEngine::serial());
    assert_eq!(
        exec.with(|_, engine| engine.buffer_pool_limit_bytes()),
        usize::MAX
    );
}

/// Runs at one, four and six ranks with `--ignored --exact`, one test per MPI
/// process: MPI can be initialized only once per unit-test process, so this
/// ignored entry is what CI drives instead of the shared library run.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn collective_agreement_rank_asymmetry_and_in_place_poison() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let rank = world.rank();
        let topology = MpiTopology::<1>::new(&world, [ranks]).expect("one-dimensional grid");
        // The trailing axis is decomposed and has one element per rank, so
        // every rank owns data before the route moves the grid slot.
        let shape = [2 * ranks, ranks.max(2)];
        let extra = ExtraShape::scalar();
        let options = FftnOptions::default();
        let new_plan = |topology: &Arc<MpiTopology<1>>, options: &FftnOptions| {
            MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
                extra.clone(),
                options,
                DistributedLayout::default(),
            )
        };

        // A preparation failure on one rank is reported on every rank: the
        // failing rank keeps its local error and the peers see the shared
        // precondition failure.
        if rank == 0 {
            inject_prepare_failure();
        }
        match new_plan(&topology, &options) {
            Ok(_) => panic!("the injected preparation failure was not reported"),
            Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
                assert_eq!(rank, 0, "only the injected rank keeps the local error");
            }
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            Err(error) => panic!("unexpected preparation error: {error}"),
        }

        // A non-serial engine is rejected as an unsupported backend on the rank
        // that passes it, and agreed as the shared precondition failure on its
        // peers. Only that rank builds the pool, and only two workers.
        let engine: Result<tenferro_cpu::CpuEngine, MpiFftError> = if rank == 0 {
            let pool = tenferro_cpu::Pool::builder()
                .threads(2)
                .build()
                .expect("two-worker pool");
            Ok(tenferro_cpu::CpuEngine::new(pool))
        } else {
            Ok(tenferro_cpu::CpuEngine::serial())
        };
        match MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn_with_engine(
            Pencil::new_default(Arc::clone(&topology), shape).expect("pencil"),
            extra.clone(),
            &options,
            DistributedLayout::default(),
            engine,
        ) {
            Ok(_) => panic!("a non-serial engine was accepted"),
            Err(MpiFftError::Unsupported(message)) => {
                assert_eq!(rank, 0, "only the pool rank keeps the local rejection");
                assert_eq!(message, "a multi-threaded CpuEngine");
            }
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            Err(error) => panic!("unexpected engine rejection: {error}"),
        }

        // A repeated axis, an out-of-range axis and a cropped transform are
        // rejected identically on every rank.
        assert!(matches!(
            new_plan(&topology, &options.clone().axes(vec![0, 0])),
            Err(MpiFftError::DuplicateAxes { axis: 0 })
        ));
        assert!(matches!(
            new_plan(&topology, &options.clone().axes(vec![2])),
            Err(MpiFftError::InvalidAxes { axis: 2 })
        ));
        assert!(matches!(
            new_plan(&topology, &options.clone().axes(vec![-3])),
            Err(MpiFftError::InvalidAxes { axis: -3 })
        ));
        assert!(matches!(
            new_plan(&topology, &options.clone().shape(Some(vec![2, 2]))),
            Err(MpiFftError::Unsupported("a padded or cropped transform"))
        ));

        // Two ranks may describe the same axes differently: the descriptor
        // carries the resolved mask, so `[0, -1]` and `[0, 1]` agree.
        let spelled = if rank == 0 {
            options.clone().axes(vec![0, -1])
        } else {
            options.clone().axes(vec![0, 1])
        };
        let plan = new_plan(&topology, &spelled).expect("resolved axes agree across ranks");

        // A rank-local norm difference is a descriptor mismatch, not a hang. A
        // single rank cannot disagree with itself, so this needs two ranks.
        if ranks > 1 {
            let differing_norm = if rank == 0 {
                options.clone()
            } else {
                options.clone().norm(FftNorm::Ortho)
            };
            assert!(matches!(
                new_plan(&topology, &differing_norm),
                Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
            ));
        }
        // The plan's private engine retains without a cap, so pooled scratch
        // above the backend's 100 MiB default is never dropped on release.
        assert_eq!(
            plan.core
                .fft()
                .exec
                .with(|_, engine| engine.buffer_pool_limit_bytes()),
            usize::MAX,
            "the plan engine's retention cap stays unlimited"
        );

        let source = PencilArray::from_elem(
            plan.input_pencil().clone(),
            extra.clone(),
            Complex::new(1.0, 0.0),
        )
        .expect("source");
        let mut destination = PencilArray::from_elem(
            plan.output_pencil().clone(),
            extra.clone(),
            Complex::new(0.0, 0.0),
        )
        .expect("destination");
        let mut workspace = plan.allocate_workspace().expect("workspace");

        // Mismatched run options are agreed before any payload, so the call
        // fails on every rank instead of leaving the peers in a transition. A
        // single rank cannot disagree with itself, so this needs two ranks.
        if ranks > 1 {
            let mut differing = MpiFftRunOptions::default();
            if rank != 0 {
                differing.timing = true;
            }
            match plan.forward_into(&source, &mut destination, &mut workspace, &differing) {
                Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch)) => {}
                other => panic!("unexpected mismatched-run-option result: {other:?}"),
            }
        }

        // A stage failure that only rank 0 hits is agreed before the call
        // returns: rank 0 keeps its own error, the peers report the shared
        // precondition failure, and the carrier ends poisoned on every rank
        // because the commit follows the agreement.
        let mut carrier = plan.allocate_in_place().expect("carrier");
        if rank == 0 {
            inject_stage_failure();
        }
        match plan.forward_in_place(&mut carrier, &mut workspace, &MpiFftRunOptions::default()) {
            Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
                assert_eq!(rank, 0, "only the injected rank keeps the local error");
            }
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            other => panic!("unexpected injected in-place result: {other:?}"),
        }
        assert!(
            carrier.view().is_err(),
            "the carrier is poisoned on every rank"
        );
        match plan.forward_in_place(&mut carrier, &mut workspace, &MpiFftRunOptions::default()) {
            Err(MpiFftError::InvalidCarrierState) => {}
            other => panic!("a poisoned carrier was not rejected: {other:?}"),
        }

        // The same single-rank failure out of place is agreed too, and the
        // workspace and plan stay usable on every rank afterwards; `dst` is
        // unspecified on the rank that failed.
        if rank == 0 {
            inject_stage_failure();
        }
        match plan.forward_into(
            &source,
            &mut destination,
            &mut workspace,
            &MpiFftRunOptions::default(),
        ) {
            Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
                assert_eq!(rank, 0, "only the injected rank keeps the local error");
            }
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            other => panic!("unexpected injected out-of-place result: {other:?}"),
        }
        plan.forward_into(
            &source,
            &mut destination,
            &mut workspace,
            &MpiFftRunOptions::default(),
        )
        .expect("a failed run leaves the plan and workspace usable");

        // The out-of-place inverse's first stage runs inside the layout-changing
        // write, so a rank-local failure there must still commit the stage's
        // output layout like its peers. A poisoned intermediate would fail this
        // rank's next transition, an Alltoallv on this route, on this rank alone
        // while the peers wait.
        let mut restored = PencilArray::from_elem(
            plan.input_pencil().clone(),
            extra.clone(),
            Complex::new(0.0, 0.0),
        )
        .expect("restored");
        if rank == 0 {
            inject_stage_failure();
        }
        match plan.inverse_into(
            &destination,
            &mut restored,
            &mut workspace,
            &MpiFftRunOptions::default(),
        ) {
            Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
                assert_eq!(rank, 0, "only the injected rank keeps the local error");
            }
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            other => panic!("unexpected injected out-of-place inverse result: {other:?}"),
        }
        plan.inverse_into(
            &destination,
            &mut restored,
            &mut workspace,
            &MpiFftRunOptions::default(),
        )
        .expect("a failed inverse leaves the plan and workspace usable");

        // The same failure on the in-place inverse keeps the layout progression
        // and leaves the carrier poisoned on every rank.
        let mut reversed = plan.allocate_in_place().expect("carrier");
        plan.forward_in_place(&mut reversed, &mut workspace, &MpiFftRunOptions::default())
            .expect("forward in place before the injected inverse");
        if rank == 0 {
            inject_stage_failure();
        }
        match plan.inverse_in_place(&mut reversed, &mut workspace, &MpiFftRunOptions::default()) {
            Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
                assert_eq!(rank, 0, "only the injected rank keeps the local error");
            }
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            other => panic!("unexpected injected in-place inverse result: {other:?}"),
        }
        assert!(
            reversed.view().is_err(),
            "the carrier is poisoned on every rank"
        );

        // An in-place workspace has no intermediate, so an out-of-place call is
        // rejected on every rank before any payload moves.
        let mut in_place_only = plan
            .allocate_in_place_workspace()
            .expect("in-place workspace");
        match plan.forward_into(
            &source,
            &mut destination,
            &mut in_place_only,
            &MpiFftRunOptions::default(),
        ) {
            Err(MpiFftError::Fft(FftError::WorkspaceMismatch)) => {}
            other => panic!("an intermediate-free workspace was not rejected: {other:?}"),
        }

        // A fresh carrier still round-trips, so poisoning is per carrier.
        let mut fresh = plan.allocate_in_place().expect("carrier");
        {
            let mut view = fresh.view_mut().expect("input view");
            for (index, value) in view.as_mut_slice().iter_mut().enumerate() {
                *value = Complex::new(index as f64 + 1.0, -(index as f64));
            }
        }
        let original = fresh.view().expect("input view").as_slice().to_vec();
        plan.forward_in_place(&mut fresh, &mut in_place_only, &MpiFftRunOptions::default())
            .expect("forward in place");
        plan.inverse_in_place(&mut fresh, &mut in_place_only, &MpiFftRunOptions::default())
            .expect("inverse in place");
        for (actual, expected) in fresh
            .view()
            .expect("input view")
            .as_slice()
            .iter()
            .zip(&original)
        {
            assert!((actual.re - expected.re).abs() < 1e-10);
            assert!((actual.im - expected.im).abs() < 1e-10);
        }

        real_local_failures_are_agreed(&topology, rank);
    }
}

/// Asserts the agreed outcome of a failure injected on rank 0 alone.
fn expect_rank_zero_failure<T: std::fmt::Debug>(
    result: Result<T, MpiFftError>,
    rank: i32,
    case: &str,
) {
    match result {
        Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
            assert_eq!(
                rank, 0,
                "{case}: only the injected rank keeps the local error"
            );
        }
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
            assert_ne!(
                rank, 0,
                "{case}: peers see the collective precondition failure"
            );
        }
        other => panic!("{case}: unexpected result {other:?}"),
    }
}

/// The real plans keep the two-phase agreement: one rank's preparation
/// failure, and one rank's local stage failure on either side of the type
/// change or of the spectrum check, fail every rank with the same split of
/// errors, and the plan and workspace stay usable.
fn real_local_failures_are_agreed(topology: &Arc<MpiTopology<1>>, rank: i32) {
    let ranks = topology.process_grid()[0];
    let extra = ExtraShape::scalar();
    let run = MpiFftRunOptions::default();
    // The real axis is the decomposed last axis, so the R2C real data moves
    // before the boundary and every route has transverse stages.
    let real_shape = [4, 3, 2 * ranks];
    let complex_shape = [4, 3, ranks + 1];
    let r2c = |options: &FftnOptions| {
        MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
            Pencil::new_default(Arc::clone(topology), real_shape).expect("pencil"),
            extra.clone(),
            options,
            DistributedLayout::default(),
        )
    };
    let c2r = |options: &FftnOptions| {
        MpiFftPlan::<Complex<f64>, f64, 3, 1>::irfftn(
            Pencil::new_default(Arc::clone(topology), complex_shape).expect("pencil"),
            extra.clone(),
            options,
            DistributedLayout::default(),
        )
    };
    let full = FftnOptions::default().shape(Some(real_shape.to_vec()));
    // Only the real axis: the boundary is the only local call, after the
    // spectrum check of the C2R direction.
    let only_real = FftnOptions::default()
        .axes(vec![2])
        .shape(Some(vec![2 * ranks]));

    for options in [FftnOptions::default(), full.clone()] {
        if rank == 0 {
            inject_prepare_failure();
        }
        if options.shape.is_none() {
            expect_rank_zero_failure(r2c(&options).map(|_| ()), rank, "R2C preparation");
        } else {
            expect_rank_zero_failure(c2r(&options).map(|_| ()), rank, "C2R preparation");
        }
    }

    let plan = r2c(&FftnOptions::default()).expect("R2C plan");
    let mut workspace = plan.allocate_workspace().expect("workspace");
    let source =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 1.0).expect("source");
    let mut spectrum = PencilArray::from_elem(
        plan.output_pencil().clone(),
        extra.clone(),
        Complex::new(0.0, 0.0),
    )
    .expect("spectrum");
    let mut restored =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 0.0).expect("restored");
    for _ in 0..2 {
        // The first local call is the boundary inside the layout-changing
        // write, so the failing rank still commits the complex layout that
        // the next transition expects.
        if rank == 0 {
            inject_stage_failure();
        }
        expect_rank_zero_failure(
            plan.forward_into(&source, &mut spectrum, &mut workspace, &run),
            rank,
            "R2C forward",
        );
        plan.forward_into(&source, &mut spectrum, &mut workspace, &run)
            .expect("a failed R2C forward leaves the plan usable");
        // A rejected spectrum leaves NaN in the workspace. The first local
        // call is then the last complex stage, and a failure there keeps this
        // rank's stale NaN, which the transitions spread to the boundary. The
        // run agrees the stage failure before the spectrum check, so it is
        // reported instead of a spectrum the caller never passed.
        let nan = PencilArray::from_elem(
            plan.output_pencil().clone(),
            extra.clone(),
            Complex::new(f64::NAN, 0.0),
        )
        .expect("NaN spectrum");
        assert!(matches!(
            plan.inverse_into(&nan, &mut restored, &mut workspace, &run),
            Err(MpiFftError::InvalidSpectrum)
        ));
        if rank == 0 {
            inject_stage_failure();
        }
        expect_rank_zero_failure(
            plan.inverse_into(&spectrum, &mut restored, &mut workspace, &run),
            rank,
            "R2C inverse",
        );
        plan.inverse_into(&spectrum, &mut restored, &mut workspace, &run)
            .expect("a failed R2C inverse leaves the plan usable");
        for value in restored.as_slice() {
            assert!((value - 1.0).abs() < 1e-12);
        }
    }

    for options in [full, only_real] {
        let plan = c2r(&options).expect("C2R plan");
        let mut workspace = plan.allocate_workspace().expect("workspace");
        let mut real =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 1.0).expect("real");
        let mut half = PencilArray::from_elem(
            plan.input_pencil().clone(),
            extra.clone(),
            Complex::new(0.0, 0.0),
        )
        .expect("half spectrum");
        plan.inverse_into(&real, &mut half, &mut workspace, &run)
            .expect("R2C direction of the C2R plan");
        // The first local call is a transverse stage before the spectrum
        // check, or the boundary after it when only the real axis runs.
        if rank == 0 {
            inject_stage_failure();
        }
        expect_rank_zero_failure(
            plan.forward_into(&half, &mut real, &mut workspace, &run),
            rank,
            "C2R forward",
        );
        plan.forward_into(&half, &mut real, &mut workspace, &run)
            .expect("a failed C2R forward leaves the plan usable");
        for value in real.as_slice() {
            assert!((value - 1.0).abs() < 1e-12);
        }
        // The first local call is the boundary inside the layout-changing
        // write.
        if rank == 0 {
            inject_stage_failure();
        }
        expect_rank_zero_failure(
            plan.inverse_into(&real, &mut half, &mut workspace, &run),
            rank,
            "C2R inverse",
        );
        plan.inverse_into(&real, &mut half, &mut workspace, &run)
            .expect("a failed C2R inverse leaves the plan usable");
    }
}
