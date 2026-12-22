//! Sequential array collections with one reusable workspace.
//!
//! All ranks first agree one MAX all-reduce over 10 words, the five-word header
//! extended to `[header, !header]` so the complemented half yields the minimum.
//! Then the complete existing plan descriptor (including backend and kind
//! choices) is agreed. The descriptor plus member count specifies the expected
//! metadata of every member; each member is checked against that plan on every
//! rank before any execution. Rank-local extents are validated locally, not
//! compared across uneven ranks. Empty collections are collectively rejected.
//! Preflight errors change neither arrays nor workspace. Execution errors carry a
//! member index: earlier outputs may already be changed and there is no
//! collection-wide rollback. Out-of-place sources remain unchanged. Existing
//! ownership and poison contracts apply: poisoned opaque arrays/workspaces must
//! be reallocated, not retried. An arbitrary member-execution panic is fail-stop:
//! after Rust unwinds owned guards, the collection aborts its MPI communicator. No
//! recovery collective is safe at an unknown single-member MPI phase; global panic
//! recovery is not promised.

use super::*;
use mpi::topology::Communicator;

/// Collection agreement, validation, or indexed execution failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CollectionError<E> {
    /// Ranks disagree on operation, family, counts, or complete plan descriptor.
    #[error("collection headers or plan descriptors differ across ranks")]
    HeaderMismatch,
    /// A non-mismatch descriptor agreement error (retained for compatibility;
    /// execution descriptor agreement is allocation-free and reports
    /// [`Self::HeaderMismatch`] on disagreement).
    #[error("collection descriptor agreement failed: {error}")]
    Descriptor {
        /// The existing descriptor agreement error.
        #[source]
        error: FftError,
    },
    /// Empty collections are not executable.
    #[error("empty FFT collection")]
    Empty,
    /// Source and destination counts differ.
    #[error("collection counts differ: {sources} sources, {destinations} destinations")]
    CountMismatch {
        /// Number of sources.
        sources: usize,
        /// Number of destinations.
        destinations: usize,
    },
    /// This rank rejected or failed the indexed member.
    #[error("collection member {index}: {error}")]
    Member {
        /// Zero-based member index.
        index: usize,
        /// Existing single-array error, unchanged.
        #[source]
        error: E,
    },
    /// Another rank rejected the indexed member before execution began.
    #[error("collection member {index} failed preflight on a peer")]
    PeerPreflight {
        /// Zero-based member index.
        index: usize,
    },
    /// Another rank failed while executing this member.
    #[error("collection member {index} failed execution on a peer")]
    PeerExecution {
        /// Zero-based member index.
        index: usize,
    },
}

pub(crate) fn begin<E, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    operation: u64,
    family: u64,
    sources: usize,
    destinations: usize,
    descriptor: &[u64],
) -> Result<(), CollectionError<E>> {
    if !agree_header(
        comm,
        [
            DESCRIPTOR_SCHEMA,
            operation,
            u64::try_from(sources).unwrap_or(INVALID_WORD),
            u64::try_from(destinations).unwrap_or(INVALID_WORD),
            family,
        ],
    ) {
        return Err(CollectionError::HeaderMismatch);
    }
    if sources != destinations {
        return Err(CollectionError::CountMismatch {
            sources,
            destinations,
        });
    }
    if sources == 0 {
        return Err(CollectionError::Empty);
    }
    agree_execution_descriptor_ref::<N, M>(comm, operation, descriptor).map_err(|error| {
        if matches!(error, FftError::CollectiveDescriptorMismatch) {
            CollectionError::HeaderMismatch
        } else {
            CollectionError::Descriptor { error }
        }
    })
}

pub(crate) fn member_result<E, T>(
    comm: &mpi::topology::CartesianCommunicator,
    index: usize,
    result: Result<T, E>,
    preflight: bool,
) -> Result<T, CollectionError<E>> {
    if collective_valid(comm, result.is_ok()) {
        return result.map_err(|error| CollectionError::Member { index, error });
    }
    Err(match result {
        Err(error) => CollectionError::Member { index, error },
        Ok(_) if preflight => CollectionError::PeerPreflight { index },
        Ok(_) => CollectionError::PeerExecution { index },
    })
}

// Single execution can return local errors (including transaction failures), so
// retain result agreement. A panic cannot safely join that agreement: peers may
// still be inside the single operation. Unwind its guards, then use MPI fail-stop.
pub(crate) fn execute_member<E, T>(
    comm: &mpi::topology::CartesianCommunicator,
    index: usize,
    execute: impl FnOnce() -> Result<T, E>,
) -> Result<T, CollectionError<E>> {
    let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(execute)) {
        Ok(result) => result,
        Err(_) => {
            use std::io::Write;
            // Unbuffered stderr writes each `writeln!` piece separately, and
            // mpiexec can print its MPI_ABORT notice between them (#253). One
            // write keeps the line whole; a stack buffer keeps an allocation
            // failure from bypassing MPI_Abort. A closed stderr must not
            // prevent communicator termination.
            let mut line = [0u8; 64];
            let mut cursor = std::io::Cursor::new(&mut line[..]);
            let _ = writeln!(cursor, "COLLECTION_MEMBER_PANIC_ABORT index={index}");
            let len = cursor.position() as usize;
            let _ = std::io::stderr().write_all(&line[..len]);
            comm.abort(86)
        }
    };
    member_result(comm, index, result, false)
}

#[cfg(test)]
std::thread_local! {
    static PANIC_MEMBER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Arms the asymmetric-panic hook for the next single in-place call that
/// reaches its poison transaction, on the calling rank only.
#[cfg(test)]
pub(crate) fn arm_in_place_panic(armed: bool) {
    PANIC_MEMBER.with(|slot| slot.set(armed));
}

#[cfg(test)]
pub(crate) fn consume_in_place_panic() {
    PANIC_MEMBER.with(|slot| {
        assert!(!slot.replace(false), "COLLECTION_RANK_ASYMMETRIC_PANIC");
    });
}
