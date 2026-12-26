//! Sequential collections over the unified plan.
//!
//! Ranks agree the five-word header (`[header, !header]` MAX), counts, full
//! plan descriptor, and run options, then preflight all members before the
//! first write (preserving arrays/workspace on rejection). Execution errors
//! carry the zero-based member index without rolling back earlier members or
//! unpoisoning carriers; member panics abort the communicator.

use std::sync::Arc;
use std::time::Instant;

use mpi::topology::Communicator;

use super::{
    MpiFftError, MpiFftRunOptions, MpiFftRunReport, RunDirection, UnifiedCore,
    check_execution_engine,
};
#[cfg(test)]
use crate::Complex;
use crate::distributed::{
    DESCRIPTOR_SCHEMA, FftError, INVALID_WORD, TransformTiming, agree_execution_descriptor_ref,
    agree_result, agree_words, collective_valid,
};
#[cfg(test)]
use crate::distributed::{DistributedLayout, FftnOptions, MpiFftPlan};
#[cfg(test)]
use pencil_array::{ExtraShape, MpiTopology, Pencil};
use tenferro_cpu::CpuEngine;

pub(super) const FAMILY_SAME_TYPE: u64 = 1;
pub(super) const FAMILY_R2C: u64 = 2;
pub(super) const FAMILY_C2R: u64 = 3;

/// Collection agreement, validation, or indexed execution failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CollectionError<E> {
    /// Ranks disagree on operation, family, counts, or complete plan descriptor.
    #[error("collection headers or plan descriptors differ across ranks")]
    HeaderMismatch,
    /// Compatibility variant for non-mismatch descriptor agreement errors
    /// (allocation-free agreement reports [`Self::HeaderMismatch`] on mismatch).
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

fn member_result<E, T>(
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

pub(super) fn run_members<S, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    family: u64,
    direction: RunDirection,
    in_place: bool,
    sources_len: usize,
    destinations_len: usize,
    run: MpiFftRunOptions,
    engine: &mut CpuEngine,
    state: &mut S,
    mut preflight: impl FnMut(usize, &S) -> Result<(), MpiFftError>,
    mut execute: impl FnMut(usize, &mut S, &mut CpuEngine) -> Result<MpiFftRunReport<N>, MpiFftError>,
) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
    let communicator = core.input_pencil().topology().communicator();
    let start = run.timing.then(Instant::now);
    let operation = run.operation_word(direction.collection_operation(in_place));
    if !agree_words(
        communicator,
        &[
            DESCRIPTOR_SCHEMA,
            operation,
            u64::try_from(sources_len).unwrap_or(INVALID_WORD),
            u64::try_from(destinations_len).unwrap_or(INVALID_WORD),
            family,
        ],
    ) {
        return Err(CollectionError::HeaderMismatch);
    }
    if sources_len != destinations_len {
        return Err(CollectionError::CountMismatch {
            sources: sources_len,
            destinations: destinations_len,
        });
    }
    agree_execution_descriptor_ref::<N, M>(communicator, operation, &core.descriptor)
        .map_err(|_| CollectionError::HeaderMismatch)?;
    run.validate(in_place, core.layout.transpose_method)
        .map_err(|error| CollectionError::Member { index: 0, error })?;
    agree_result(communicator, check_execution_engine(engine, core.backend))
        .map_err(|error| CollectionError::Member { index: 0, error })?;
    if sources_len == 0 {
        return Err(CollectionError::Empty);
    }
    for index in 0..sources_len {
        member_result(communicator, index, preflight(index, state), true)?;
    }
    let mut report = MpiFftRunReport {
        timing: run.timing.then(TransformTiming::default),
    };
    for index in 0..sources_len {
        #[cfg(test)]
        if in_place {
            arm_member_failure(index);
        }
        // Single execution retains its own result agreement; an arbitrary panic
        // unwinds owned guards and aborts via a single stack-buffered write (#253).
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            execute(index, state, engine)
        })) {
            Ok(result) => result,
            Err(_) => {
                use std::io::Write;
                let mut line = [0u8; 64];
                let mut cursor = std::io::Cursor::new(&mut line[..]);
                let _ = writeln!(cursor, "COLLECTION_MEMBER_PANIC_ABORT index={index}");
                let len = cursor.position() as usize;
                let _ = std::io::stderr().write_all(&line[..len]);
                communicator.abort(86)
            }
        };
        let member = member_result(communicator, index, result, false)?;
        if let (Some(total), Some(member)) = (report.timing.as_mut(), member.timing) {
            total.stages.set_active_len(member.stages.len());
            for (slot, next) in total.stages.iter_mut().zip(member.stages.iter()) {
                slot.fft += next.fft;
                slot.transpose += next.transpose;
                slot.fft_calls += next.fft_calls;
                slot.transition_calls += next.transition_calls;
                let comm = &mut slot.communication;
                comm.pack += next.communication.pack;
                comm.post_receive += next.communication.post_receive;
                comm.receive_wait += next.communication.receive_wait;
                comm.collective_wait += next.communication.collective_wait;
                comm.unpack += next.communication.unpack;
                comm.send_wait += next.communication.send_wait;
                comm.total += next.communication.total;
                slot.total += next.total;
            }
        }
    }
    if let (Some(start), Some(timing)) = (start, report.timing.as_mut()) {
        timing.total = start.elapsed();
    }
    Ok(report)
}

#[cfg(test)]
std::thread_local! {
    static FAIL_MEMBER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static PANIC_MEMBER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes the local stage of one member fail on this rank.
#[cfg(test)]
pub(super) fn inject_member_failure(index: usize) {
    FAIL_MEMBER.with(|slot| slot.set(Some(index)));
}

#[cfg(test)]
fn arm_member_failure(index: usize) {
    FAIL_MEMBER.with(|slot| {
        if slot.get() == Some(index) {
            slot.set(None);
            super::inject_stage_failure();
        }
    });
}

#[cfg(test)]
pub(super) fn consume_in_place_panic() {
    PANIC_MEMBER.with(|slot| {
        assert!(!slot.replace(false), "COLLECTION_RANK_ASYMMETRIC_PANIC");
    });
}

#[test]
#[ignore = "collections_panic.sh launches a fresh MPI process group for each abort"]
fn panic_regression() {
    use crate::{DhtnOptions, R2rnOptions};
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let topology = MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
    let communicator = topology.communicator();
    let pencil =
        Pencil::new_default(Arc::clone(&topology), [world.size() as usize * 4, 3]).unwrap();
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout::default();
    type Plan = MpiFftPlan<Complex<f64>, Complex<f64>, 2, 1>;
    let mut engine = CpuEngine::serial();
    let plan = match std::env::var("PENCIL_COLLECTION_PANIC_SUBPROCESS").as_deref() {
        Ok("c2c") => Plan::fftn(
            pencil,
            extra,
            &FftnOptions::default(),
            layout,
            Ok(&mut engine),
        ),
        Ok("r2r") => Plan::r2rn(
            pencil,
            extra,
            &R2rnOptions::default(),
            layout,
            Ok(&mut engine),
        ),
        Ok("dht") => Plan::dhtn(
            pencil,
            extra,
            &DhtnOptions::default(),
            layout,
            Ok(&mut engine),
        ),
        _ => panic!("run via collections_panic.sh"),
    }
    .unwrap();
    let mut arrays = (0..2)
        .map(|_| plan.allocate_in_place().unwrap())
        .collect::<Vec<_>>();
    let mut workspace = plan.allocate_in_place_workspace().unwrap();
    PANIC_MEMBER.with(|slot| slot.set(communicator.rank() == 0));
    let _ = plan.forward_many_in_place(
        &mut arrays,
        &mut workspace,
        &MpiFftRunOptions::default(),
        &mut engine,
    );
    panic!("collection unexpectedly survived member panic");
}
