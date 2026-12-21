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
        let check_p2p = |bad_word: Option<usize>, invalid: bool, reserved: bool| {
            let words = (0..len).map(|i| {
                if root && Some(i) == bad_word {
                    0
                } else {
                    u64::MAX
                }
            });
            let agreement = DescriptorAgreement::begin(&world, len, words);
            assert_eq!(agreement.tail().len(), (len - 1) % WORD_CHUNK + 1);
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
        let check_a2a = |bad_word: Option<usize>, invalid: bool| {
            let words = (0..len).map(|i| {
                if root && Some(i) == bad_word {
                    0
                } else {
                    u64::MAX
                }
            });
            let agreement = DescriptorAgreement::begin(&world, len, words);
            assert_eq!(agreement.tail().len(), (len - 1) % WORD_CHUNK + 1);
            agree_descriptor_and_preflight(
                &world,
                &agreement,
                if invalid {
                    Err(TransposeError::SourceLayoutMismatch)
                } else {
                    Ok(())
                },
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
