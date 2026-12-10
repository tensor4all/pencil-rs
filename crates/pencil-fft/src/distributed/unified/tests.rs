use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};

use super::*;
use crate::distributed::{FftError, MPI_TEST_LOCK};
use crate::{AxisTransform, Complex};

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
        let options = MpiFftOptions::default();
        let new_plan = |topology: &Arc<MpiTopology<1>>| {
            MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::new(
                Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
                extra.clone(),
                &options,
            )
        };

        // A preparation failure on one rank is reported on every rank: the
        // failing rank keeps its local error and the peers see the shared
        // precondition failure.
        if rank == 0 {
            inject_prepare_failure();
        }
        match new_plan(&topology) {
            Ok(_) => panic!("the injected preparation failure was not reported"),
            Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
                assert_eq!(rank, 0, "only the injected rank keeps the local error");
            }
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            Err(error) => panic!("unexpected preparation error: {error}"),
        }

        // An unsupported axis is rejected identically on every rank.
        let unsupported = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::new(
            Pencil::new_default(Arc::clone(&topology), shape).expect("pencil"),
            extra.clone(),
            &options.axes([AxisTransform::Rfft, AxisTransform::None]),
        );
        assert!(matches!(
            unsupported,
            Err(MpiFftError::Unsupported("a real-to-complex axis"))
        ));
        // A real output length belongs to a standalone C2R plan, not this slice.
        let with_n = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::new(
            Pencil::new_default(Arc::clone(&topology), shape).expect("pencil"),
            extra.clone(),
            &options.n(Some(shape[1])),
        );
        assert!(matches!(
            with_n,
            Err(MpiFftError::Unsupported("a real output length"))
        ));

        let plan = new_plan(&topology).expect("plan");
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

        // A mid-stage failure poisons the carrier on every rank, and the next
        // call is rejected from the carrier state without touching payload.
        let mut carrier = plan.allocate_in_place().expect("carrier");
        inject_in_place_failure();
        match plan.forward_in_place(&mut carrier, &mut workspace, &MpiFftRunOptions::default()) {
            Err(MpiFftError::Fft(FftError::PreparationFailed)) => {}
            other => panic!("unexpected injected in-place result: {other:?}"),
        }
        assert!(
            carrier.view().is_err(),
            "a poisoned carrier is not viewable"
        );
        match plan.forward_in_place(&mut carrier, &mut workspace, &MpiFftRunOptions::default()) {
            Err(MpiFftError::InvalidCarrierState) => {}
            other => panic!("a poisoned carrier was not rejected: {other:?}"),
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
        plan.forward_in_place(&mut fresh, &mut workspace, &MpiFftRunOptions::default())
            .expect("forward in place");
        plan.inverse_in_place(&mut fresh, &mut workspace, &MpiFftRunOptions::default())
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
    }
}
