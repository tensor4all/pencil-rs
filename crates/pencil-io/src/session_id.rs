//! Process-wide session identifier allocation shared by both session types.
use mpi::collective::Root;

pub(crate) use std::sync::atomic::Ordering;

use mpi::collective::CommunicatorCollectives;
use std::sync::atomic::AtomicU64;

pub(crate) static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates one session identifier on root and broadcasts it. Zero is the
/// agreed exhaustion signal, so neither session opens a native file for it.
pub(crate) fn next_session_id<C: CommunicatorCollectives>(comm: &C) -> Option<u64> {
    let mut id = 0;
    if comm.rank() == 0 {
        let previous = NEXT_ID.try_update(Ordering::Relaxed, Ordering::Relaxed, |counter| {
            crate::mpi_protocol_kernel::next_session_counter(counter)
        });
        id = previous.unwrap_or(0);
    }
    comm.process_at_rank(0).broadcast_into(&mut id);
    crate::mpi_protocol_kernel::agreed_session_id(id)
}
