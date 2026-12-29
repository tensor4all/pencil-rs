use super::*;
use crate::preflight::{WORD_CHUNK, agree_descriptor_and_preflight};

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn fused_descriptor_and_failure_precedence() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    assert!(world.size() >= 2);
    let root = world.rank() == 0;
    for len in [
        1,
        WORD_CHUNK - 1,
        WORD_CHUNK,
        WORD_CHUNK + 1,
        2 * WORD_CHUNK,
        2 * WORD_CHUNK + 1,
    ] {
        let begin = |bad_word: Option<usize>| {
            let words = (0..len).map(|i| {
                if root && Some(i) == bad_word {
                    0
                } else {
                    u64::MAX
                }
            });
            let agreement = DescriptorAgreement::begin(&world, len, words);
            assert_eq!(agreement.tail().len(), (len - 1) % WORD_CHUNK + 1);
            agreement
        };
        let local_status = |invalid: bool| {
            if invalid {
                Err(TransposeError::SourceLayoutMismatch)
            } else {
                Ok(())
            }
        };
        let check_p2p = |bad_word: Option<usize>, invalid: bool, reserved: bool| {
            agree_preflight_and_reservation(
                &world,
                &begin(bad_word),
                local_status(invalid),
                reserved,
                TransposeError::CollectivePreconditionFailed,
                TransposeError::PreparationFailed,
            )
        };
        let check_a2a = |bad_word: Option<usize>, invalid: bool| {
            agree_descriptor_and_preflight(
                &world,
                &begin(bad_word),
                local_status(invalid),
                TransposeError::CollectiveDescriptorMismatch,
                TransposeError::CollectivePreconditionFailed,
            )
        };
        for i in [0, len - 1] {
            assert_eq!(
                check_p2p(Some(i), false, true),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
            assert_eq!(
                check_p2p(Some(i), root, root),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
            assert_eq!(
                check_a2a(Some(i), false),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
            assert_eq!(
                check_a2a(Some(i), root),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
        }
        assert_eq!(
            check_p2p(None, root, root),
            Err(if root {
                TransposeError::SourceLayoutMismatch
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(
            check_p2p(None, false, !root),
            Err(if root {
                TransposeError::PreparationFailed
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(check_p2p(None, false, true), Ok(()));
        assert_eq!(
            check_a2a(None, root),
            Err(if root {
                TransposeError::SourceLayoutMismatch
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(check_a2a(None, false), Ok(()));
    }
}

/// Plans built from matching inputs on every rank, so plan setup never sees a mismatch.
struct EntrySetup {
    source: Arc<Pencil<2, 1>>,
    destination: Arc<Pencil<2, 1>>,
    extra: ExtraShape,
    all_to_allv: crate::AllToAllvTransposePlan<2, 1>,
    point_to_point: PointToPointTransposePlan<2, 1>,
}

impl EntrySetup {
    /// Runs one execution entry, or its timed variant (another operation word), and checks that
    /// the destination is written exactly when the result is `Ok`.
    fn run<T: Equivalence + Copy + PartialEq>(
        &self,
        (p2p, views): (bool, bool),
        timed: bool,
        [value, fill]: [T; 2],
        full_workspace: bool,
    ) -> Result<(), TransposeError> {
        let plan = if p2p {
            self.point_to_point.workspace_requirements(&self.extra)
        } else {
            self.all_to_allv.workspace_requirements(&self.extra)
        };
        let req = plan.unwrap();
        let len = |n| if full_workspace { n } else { 0 };
        let mut ws = TransposeWorkspace::from_vecs(
            vec![fill; len(req.send_len)],
            vec![fill; len(req.receive_len)],
        );
        let pencils = vec![Arc::clone(&self.source), Arc::clone(&self.destination)];
        let mut array = ManyPencilArray::from_elem(pencils, 0, self.extra.clone(), value).unwrap();
        let (a2a, p2p_plan) = (&self.all_to_allv, &self.point_to_point);
        if !views {
            let result = match (p2p, timed) {
                (false, false) => a2a.execute_in_place(&mut array, &mut ws),
                (false, true) => a2a
                    .execute_in_place_with_timing(&mut array, &mut ws)
                    .map(drop),
                (true, false) => p2p_plan.execute_in_place(&mut array, &mut ws),
                (true, true) => p2p_plan
                    .execute_in_place_with_timing(&mut array, &mut ws)
                    .map(drop),
            };
            assert_eq!(array.active_index().unwrap(), usize::from(result.is_ok()));
            return result;
        }
        let mut out =
            crate::PencilArray::from_elem(Arc::clone(&self.destination), self.extra.clone(), fill)
                .unwrap();
        let (source, destination) = (array.active_view().unwrap(), out.view_mut());
        let result = match (p2p, timed) {
            (false, false) => a2a.execute_views(source, destination, &mut ws),
            (false, true) => a2a
                .execute_views_with_timing(source, destination, &mut ws)
                .map(drop),
            (true, false) => p2p_plan.execute_views(source, destination, &mut ws),
            (true, true) => p2p_plan
                .execute_views_with_timing(source, destination, &mut ws)
                .map(drop),
        };
        let expected = if result.is_ok() { value } else { fill };
        assert!(out.as_slice().iter().all(|&x| x == expected));
        result
    }
}

/// One execution entry per test process, so the first failing assertion is that entry's
/// agreement result: matching calls, a header mismatch, a descriptor mismatch, rank 0's local
/// preflight failure and (point-to-point) rank 0's reservation failure.
fn check_execution_agreement(entry: (bool, bool)) {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    assert!(world.size() >= 2);
    let root = world.rank() == 0;
    let topology = crate::MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
    let source = Pencil::new(Arc::clone(&topology), [6, 8], [0]).unwrap();
    let destination = Pencil::new(Arc::clone(&topology), [6, 8], [1]).unwrap();
    let setup = EntrySetup {
        all_to_allv: crate::AllToAllvTransposePlan::new(
            Arc::clone(&source),
            Arc::clone(&destination),
        )
        .unwrap(),
        point_to_point: PointToPointTransposePlan::new(
            Arc::clone(&source),
            Arc::clone(&destination),
        )
        .unwrap(),
        source,
        destination,
        extra: ExtraShape::new([2]).unwrap(),
    };
    let run = |timed, full_workspace| setup.run(entry, timed, [7_u64, 0], full_workspace);
    let mismatch = Err(TransposeError::CollectiveDescriptorMismatch);
    let peer = Err(TransposeError::CollectivePreconditionFailed);

    assert_eq!(run(false, true), Ok(()), "matching calls");
    // Rank 0 runs the timed variant: only the operation word differs.
    assert_eq!(run(root, true), mismatch, "header mismatch");
    // `i64` and `u64` have one descriptor length: the header agrees, the element words do not.
    let typed = if root {
        setup.run(entry, false, [7_i64, 0], true)
    } else {
        run(false, true)
    };
    assert_eq!(typed, mismatch, "descriptor mismatch");
    let result = run(false, !root);
    if root {
        assert!(
            matches!(result, Err(TransposeError::WorkspaceTooSmall { .. })),
            "local preflight failure: {result:?}"
        );
    } else {
        assert_eq!(result, peer, "peer preflight failure");
    }
    if entry.0 {
        FAIL_RESERVATION.set(root);
        let expected = if root {
            Err(TransposeError::PreparationFailed)
        } else {
            peer
        };
        assert_eq!(run(false, true), expected, "reservation failure");
    }
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn alltoallv_execute_views_agreement() {
    check_execution_agreement((false, true));
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn alltoallv_execute_in_place_agreement() {
    check_execution_agreement((false, false));
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn point_to_point_execute_views_agreement() {
    check_execution_agreement((true, true));
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn point_to_point_execute_in_place_agreement() {
    check_execution_agreement((true, false));
}
