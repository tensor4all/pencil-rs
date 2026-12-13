use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};

use super::*;
use crate::distributed::{CollectionError, FftError, MPI_TEST_LOCK, TransposeMethod};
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
            let original = destination.as_slice().to_vec();
            for (timing, overlap) in [(true, false), (false, true), (true, true)] {
                let differing = if rank == 0 {
                    MpiFftRunOptions::default()
                } else {
                    MpiFftRunOptions { timing, overlap }
                };
                match plan.forward_into(&source, &mut destination, &mut workspace, &differing) {
                    Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch)) => {}
                    other => panic!("unexpected mismatched-run-option result: {other:?}"),
                }
                assert_eq!(destination.as_slice(), original);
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
        real_same_failures_are_agreed(&topology, rank);
        collections_are_indexed(&topology, rank, ranks);
        overlap_runs_the_next_stage_inside_the_transport(&topology, rank, ranks);
    }
}

/// The overlap path, in a subsection of its own: the run options it rejects,
/// the local stage failure that must still commit the transition's layout on
/// every rank, and the panic that proves the stage really ran inside the
/// transport callback.
fn overlap_runs_the_next_stage_inside_the_transport(
    topology: &Arc<MpiTopology<1>>,
    rank: i32,
    ranks: usize,
) {
    let extra = ExtraShape::scalar();
    let point_to_point = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: true,
    };
    let run = MpiFftRunOptions {
        overlap: true,
        ..MpiFftRunOptions::default()
    };
    // The trailing axis is decomposed and every rank owns data in both layouts,
    // so a two-axis route has a real point-to-point transition, and a plan that
    // selects the decomposed axis alone runs its only stage in the initial
    // transition's callback.
    let two_axis = [2 * ranks, ranks.max(2)];
    let one_axis = [ranks.max(2), 2 * ranks];
    let plan_of = |shape: [usize; 2], axes: Vec<isize>, layout: DistributedLayout| {
        let options = FftnOptions::default().axes(axes);
        MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
            extra.clone(),
            &options,
            layout,
        )
    };

    // Overlap is rejected before any write on a plan whose transitions are not
    // point-to-point, and on an in-place run whose carrier the transport itself
    // would be writing.
    let alltoallv =
        plan_of(two_axis, Vec::new(), DistributedLayout::default()).expect("collective plan");
    let source = PencilArray::from_elem(
        alltoallv.input_pencil().clone(),
        extra.clone(),
        Complex::new(1.5, -2.5),
    )
    .expect("source");
    let mut destination = PencilArray::from_elem(
        alltoallv.output_pencil().clone(),
        extra.clone(),
        Complex::new(9.0, 9.0),
    )
    .expect("destination");
    let untouched = destination.as_slice().to_vec();
    let mut workspace = alltoallv.allocate_workspace().expect("workspace");
    match alltoallv.forward_into(&source, &mut destination, &mut workspace, &run) {
        Err(MpiFftError::Unsupported(reason)) => {
            assert_eq!(
                reason,
                "MpiFftRunOptions::overlap without point-to-point transitions"
            )
        }
        other => panic!("overlap was accepted without point-to-point transitions: {other:?}"),
    }
    assert_eq!(
        destination.as_slice(),
        untouched.as_slice(),
        "the rejected run wrote its destination"
    );
    let mut carrier = alltoallv.allocate_in_place().expect("carrier");
    let mut in_place_workspace = alltoallv
        .allocate_in_place_workspace()
        .expect("in-place workspace");
    match alltoallv.forward_in_place(&mut carrier, &mut in_place_workspace, &run) {
        Err(MpiFftError::Unsupported(reason)) => {
            assert_eq!(reason, "MpiFftRunOptions::overlap with an in-place run")
        }
        other => panic!("overlap was accepted for an in-place run: {other:?}"),
    }
    assert!(
        carrier.view().is_ok(),
        "the rejected in-place run poisoned its carrier"
    );

    // A local stage failure inside an overlapped transition is agreed like any
    // other: the rejecting rank keeps its own error, the peers report the shared
    // failure, and the transition still commits its layout on every rank, so the
    // next overlapped run works instead of failing the transport preflight.
    let one = plan_of(one_axis, vec![1], point_to_point).expect("point-to-point plan");
    let source = PencilArray::from_elem(
        one.input_pencil().clone(),
        extra.clone(),
        Complex::new(0.5, 1.5),
    )
    .expect("source");
    let original = source.as_slice().to_vec();
    let zero = Complex::new(0.0, 0.0);
    let mut expected =
        PencilArray::from_elem(one.output_pencil().clone(), extra.clone(), zero).expect("expected");
    let mut workspace = one.allocate_workspace().expect("workspace");
    let plain = MpiFftRunOptions {
        timing: true,
        ..MpiFftRunOptions::default()
    };
    let timed_overlap = MpiFftRunOptions {
        overlap: true,
        ..plain
    };
    let report = one
        .forward_into(&source, &mut expected, &mut workspace, &plain)
        .expect("the plan runs without overlap");
    let plain_timing = report.timing.expect("the plain run is timed");
    if rank == 0 {
        inject_stage_failure();
    }
    let mut failed =
        PencilArray::from_elem(one.output_pencil().clone(), extra.clone(), zero).expect("failed");
    expect_rank_zero_failure(
        one.forward_into(&source, &mut failed, &mut workspace, &timed_overlap),
        rank,
        "overlapped stage failure",
    );
    let mut overlapped = PencilArray::from_elem(one.output_pencil().clone(), extra.clone(), zero)
        .expect("overlapped");
    let report = one
        .forward_into(&source, &mut overlapped, &mut workspace, &timed_overlap)
        .expect("a failed overlapped run leaves the plan and workspace usable");
    assert_eq!(
        overlapped.as_slice(),
        expected.as_slice(),
        "overlap changed the forward numerics"
    );
    assert_eq!(
        source.as_slice(),
        original.as_slice(),
        "an out-of-place overlapped run modified its source"
    );
    let overlapped_timing = report.timing.expect("the overlapped run is timed");
    assert_eq!(overlapped_timing.stages.len(), 1, "one route stage");
    assert_eq!(overlapped_timing.stages[0].fft_calls, 1, "one FFT phase");
    assert_eq!(
        overlapped_timing.stages[0].transition_calls, plain_timing.stages[0].transition_calls,
        "the overlapped run reports the same transition slot as the plain run"
    );
    if overlapped_timing.stages[0].transition_calls > 0 {
        // The transport's callback API reports no per-phase communication
        // timings, so an overlapped transition adds nothing here, while its
        // wall time still lands in the slot.
        assert_eq!(
            overlapped_timing.stages[0].communication,
            pencil_array::TransposeTiming::default(),
            "an overlapped transition reports no phase timings"
        );
        let slot = overlapped_timing.stages[0];
        assert_eq!(slot.total, slot.fft + slot.transpose);
        assert!(slot.total <= overlapped_timing.total);
    }

    // The injected panic fires only in a stage that runs inside a transport
    // callback, so a run that returns normally here never reached one. The
    // panicking rank resumes unwinding after its sends were drained and every
    // peer returns the typed peer error instead of entering the next collective.
    if ranks > 1 {
        let mut workspace = one.allocate_workspace().expect("workspace");
        let mut panicking =
            PencilArray::from_elem(one.output_pencil().clone(), extra.clone(), zero)
                .expect("panicking destination");
        if rank == 0 {
            inject_overlap_panic();
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            one.forward_into(&source, &mut panicking, &mut workspace, &run)
        }));
        match (rank, outcome) {
            (0, Err(_)) => {}
            (0, Ok(result)) => {
                panic!("the overlapped callback never ran on the panicking rank: {result:?}")
            }
            (_, Err(payload)) => std::panic::resume_unwind(payload),
            (_, Ok(Err(MpiFftError::PeerPanicked))) => {}
            (_, Ok(other)) => panic!("a peer of the panicking rank returned {other:?}"),
        }
        // A fresh plan and workspace run afterwards, so the panicking
        // transition left no unfinished request behind.
        let fresh = plan_of(one_axis, vec![1], point_to_point).expect("fresh plan");
        let mut workspace = fresh.allocate_workspace().expect("fresh workspace");
        let mut again = PencilArray::from_elem(fresh.output_pencil().clone(), extra.clone(), zero)
            .expect("fresh destination");
        fresh
            .forward_into(&source, &mut again, &mut workspace, &run)
            .expect("a fresh overlapped plan runs after the panic");
        assert_eq!(
            again.as_slice(),
            expected.as_slice(),
            "the run after the panic computed a different spectrum"
        );
    }
}

/// Collections over the unified plan: the header that rejects a mixed single
/// and collection call, a member only one rank rejects, and an injected mid-run
/// failure at the second member with the carrier states that follow.
fn collections_are_indexed(topology: &Arc<MpiTopology<1>>, rank: i32, ranks: usize) {
    const MEMBERS: usize = 3;
    let extra = ExtraShape::scalar();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Pencil::new_default(Arc::clone(topology), [2 * ranks.max(2), 4]).expect("pencil"),
        extra.clone(),
        &FftnOptions::default(),
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: false,
        },
    )
    .expect("point-to-point plan");
    let run = MpiFftRunOptions::default();
    let mut workspace = plan.allocate_workspace().expect("workspace");
    let sources = (0..MEMBERS)
        .map(|member| {
            PencilArray::from_elem(
                plan.input_pencil().clone(),
                extra.clone(),
                Complex::new(member as f64 + 1.0, 0.0),
            )
            .expect("source")
        })
        .collect::<Vec<_>>();
    let mut destinations = (0..MEMBERS)
        .map(|_| {
            PencilArray::from_elem(
                plan.output_pencil().clone(),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("destination")
        })
        .collect::<Vec<_>>();

    // Rank 0 enters the single call while its peers enter the collection. The
    // distinct operation word rejects the mixed call instead of half running it.
    if ranks > 1 {
        if rank == 0 {
            assert!(matches!(
                plan.forward_into(&sources[0], &mut destinations[0], &mut workspace, &run),
                Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
            ));
        } else {
            assert!(matches!(
                plan.forward_many_into(&sources, &mut destinations, &mut workspace, &run),
                Err(CollectionError::HeaderMismatch)
            ));
        }
        for destination in &destinations {
            assert!(
                destination
                    .as_slice()
                    .iter()
                    .all(|value| value == &Complex::new(0.0, 0.0)),
                "a rejected mixed call writes nothing"
            );
        }
    }

    // Only rank 0 rejects the second member's extra shape. Both sides report
    // the same index, and the arrays stay untouched.
    let rejected = PencilArray::from_elem(
        plan.output_pencil().clone(),
        ExtraShape::new(vec![3]).expect("extra"),
        Complex::new(7.0, 0.0),
    )
    .expect("rejected member");
    let member = PencilArray::from_elem(
        plan.output_pencil().clone(),
        extra.clone(),
        Complex::new(0.0, 0.0),
    )
    .expect("member");
    let good = if rank == 0 {
        std::mem::replace(&mut destinations[1], rejected)
    } else {
        std::mem::replace(&mut destinations[1], member)
    };
    match plan.forward_many_into(&sources, &mut destinations, &mut workspace, &run) {
        Err(CollectionError::Member { index: 1, error }) => {
            assert_eq!(rank, 0, "only the rejecting rank keeps its own error");
            assert!(matches!(
                error,
                MpiFftError::Fft(FftError::ExtraShapeMismatch)
            ));
        }
        Err(CollectionError::PeerPreflight { index: 1 }) => {
            assert_ne!(rank, 0, "peers report the peer preflight");
        }
        other => panic!("unexpected asymmetric preflight result: {other:?}"),
    }
    destinations[1] = good;

    // The in-place collection commits the members before the injected failure,
    // poisons the failing one, and leaves the later one untouched.
    let mut carriers = (0..MEMBERS)
        .map(|_| plan.allocate_in_place().expect("carrier"))
        .collect::<Vec<_>>();
    for (member, carrier) in carriers.iter_mut().enumerate() {
        let mut view = carrier.view_mut().expect("input view");
        for value in view.as_mut_slice().iter_mut() {
            *value = Complex::new(member as f64 + 1.0, 0.0);
        }
    }
    let mut reference = plan.allocate_in_place().expect("carrier");
    {
        let mut view = reference.view_mut().expect("input view");
        for value in view.as_mut_slice().iter_mut() {
            *value = Complex::new(1.0, 0.0);
        }
    }
    let mut in_place_workspace = plan.allocate_in_place_workspace().expect("workspace");
    plan.forward_in_place(&mut reference, &mut in_place_workspace, &run)
        .expect("single reference run");
    let last_before = carriers[2].view().expect("input view").as_slice().to_vec();
    if rank == 0 {
        super::collections::inject_member_failure(1);
    }
    match plan.forward_many_in_place(&mut carriers, &mut in_place_workspace, &run) {
        Err(CollectionError::Member { index: 1, error }) => {
            expect_rank_zero_failure::<()>(Err(error), rank, "injected collection member");
        }
        other => panic!("unexpected injected collection failure: {other:?}"),
    }
    assert_eq!(
        carriers[0].view().expect("committed view").as_slice(),
        reference.view().expect("reference view").as_slice(),
        "the member before the failure is committed"
    );
    assert!(
        carriers[1].view().is_err(),
        "the failing member stays poisoned on every rank"
    );
    assert_eq!(
        carriers[2].view().expect("untouched view").as_slice(),
        last_before.as_slice(),
        "the member after the failure is untouched"
    );

    // The poisoned carrier is rejected by the collection's own preflight, which
    // keeps the single API's poison contract.
    assert!(matches!(
        plan.forward_many_in_place(&mut carriers[1..], &mut in_place_workspace, &run),
        Err(CollectionError::Member {
            index: 0,
            error: MpiFftError::InvalidCarrierState
        })
    ));
    assert_eq!(
        carriers[2].view().expect("untouched view").as_slice(),
        last_before.as_slice(),
        "a rejected collection writes nothing"
    );
}

fn real_same_failures_are_agreed(topology: &Arc<MpiTopology<1>>, rank: i32) {
    use crate::{DhtnOptions, R2rnOptions};

    let input =
        Pencil::new_default(Arc::clone(topology), [4, 3 * topology.process_grid()[0]]).unwrap();
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: false,
    };
    type Plan = MpiFftPlan<f64, f64, 2, 1>;
    let run = MpiFftRunOptions::default();
    for plan in [
        Plan::r2rn(
            Arc::clone(&input),
            extra.clone(),
            &R2rnOptions::default(),
            layout,
        )
        .unwrap(),
        Plan::dhtn(input, extra, &DhtnOptions::default(), layout).unwrap(),
    ] {
        let mut ws = plan.allocate_in_place_workspace().unwrap();
        let mut carrier = plan.allocate_in_place().unwrap();
        if rank == 0 {
            inject_stage_failure();
        }
        expect_rank_zero_failure(
            plan.forward_in_place(&mut carrier, &mut ws, &run),
            rank,
            "real-same stage",
        );
        assert!(matches!(
            carrier.view(),
            Err(MpiFftError::InvalidCarrierState)
        ));
        let mut fresh = plan.allocate_in_place().unwrap();
        plan.forward_in_place(&mut fresh, &mut ws, &run).unwrap();
        if rank == 0 {
            inject_stage_failure();
        }
        expect_rank_zero_failure(
            plan.inverse_in_place(&mut fresh, &mut ws, &run),
            rank,
            "real-same inverse",
        );
        assert!(matches!(
            fresh.view(),
            Err(MpiFftError::InvalidCarrierState)
        ));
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
