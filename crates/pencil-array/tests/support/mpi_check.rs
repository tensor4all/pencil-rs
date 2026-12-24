use mpi::collective::{CommunicatorCollectives, SystemOperation};

pub fn check_all<C: CommunicatorCollectives>(communicator: &C, local: bool) {
    let local_word = i32::from(local);
    let mut all_valid = 0i32;
    communicator.all_reduce_into(&local_word, &mut all_valid, SystemOperation::min());
    assert_eq!(all_valid, 1, "a rank failed the collective test check");
}
