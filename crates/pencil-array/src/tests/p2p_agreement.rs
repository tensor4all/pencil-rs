use super::*;

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn fused_descriptor_and_failure_precedence() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    assert!(world.size() >= 2);
    let root = world.rank() == 0;
    for len in [
        1,
        WORD_CHUNK,
        WORD_CHUNK + 1,
        2 * WORD_CHUNK,
        2 * WORD_CHUNK + 1,
    ] {
        let check = |bad_word: Option<usize>, invalid: bool, reserved: bool| {
            let words = (0..len).map(|i| {
                if root && Some(i) == bad_word {
                    0
                } else {
                    u64::MAX
                }
            });
            let agreement = Agreement::begin(&world, 1, len, words);
            assert_eq!(agreement.len, (len - 1) % WORD_CHUNK + 1);
            agree_preflight_and_reservation(
                &world,
                &agreement,
                if invalid {
                    Err(TransposeError::SourceLayoutMismatch)
                } else {
                    Ok(())
                },
                reserved,
                TransposeError::CollectivePreconditionFailed,
                TransposeError::PreparationFailed,
            )
        };
        for i in [0, len - 1] {
            assert_eq!(
                check(Some(i), false, true),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
            assert_eq!(
                check(Some(i), root, root),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
        }
        assert_eq!(
            check(None, root, root),
            Err(if root {
                TransposeError::SourceLayoutMismatch
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(
            check(None, false, !root),
            Err(if root {
                TransposeError::PreparationFailed
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(check(None, false, true), Ok(()));
    }
}
