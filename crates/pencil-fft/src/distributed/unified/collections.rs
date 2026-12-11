//! Sequential collections over the unified plan.
//!
//! One collection call walks the same checked single call once per member with
//! one shared workspace. The existing legacy helpers supply the agreement and
//! the indexed result: [`begin`] agrees the header, the plan descriptor and the
//! run options, [`member_result`] agrees one member's preflight, and
//! [`execute_member`] keeps the single call's own agreement and turns an
//! arbitrary member panic into MPI fail-stop.
//!
//! A collection word above every single-call word keeps a mixed single and
//! collection call from agreeing: such a mix fails the five-word header on every
//! rank. Every member is preflighted on every rank before the first write, so a
//! rejecting member reports its index and leaves all arrays untouched. A member
//! failure after execution starts reports the same index, keeps the earlier
//! members' results, and leaves poisoned carriers poisoned.

use std::sync::Arc;
use std::time::Instant;

use pencil_array::PencilArray;

use super::{
    MpiFftError, MpiFftInPlaceArray, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace,
    RunDirection, UnifiedCore,
};
#[cfg(test)]
use crate::Complex;
use crate::distributed::collections::{CollectionError, begin, execute_member, member_result};
#[cfg(test)]
use crate::distributed::{DistributedLayout, FftnOptions, MpiFftPlan};
use crate::distributed::{StageTiming, TransformTiming};
#[cfg(test)]
use mpi::topology::Communicator;
#[cfg(test)]
use pencil_array::{ExtraShape, MpiTopology, Pencil};

/// Collection family word of the same-type impl. `fftn`, `r2rn` and `dhtn` share
/// this impl, and their agreed descriptors tell them apart.
pub(super) const FAMILY_SAME_TYPE: u64 = 1;
/// Collection family word of the real-to-complex plan.
pub(super) const FAMILY_R2C: u64 = 2;
/// Collection family word of the standalone complex-to-real plan.
pub(super) const FAMILY_C2R: u64 = 3;

/// Agrees the operation, family, counts, plan descriptor and run options, then
/// rejects an empty, non-symmetric or rank-different collection.
fn begin_collection<const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    operation: u64,
    family: u64,
    sources: usize,
    destinations: usize,
    run: MpiFftRunOptions,
) -> Result<(), CollectionError<MpiFftError>> {
    let communicator = core.input_pencil().topology().communicator();
    let mut descriptor = Vec::with_capacity(core.descriptor.len() + 2);
    descriptor.extend_from_slice(&core.descriptor);
    descriptor.extend(run.descriptor_words());
    begin::<MpiFftError, N, M>(
        communicator,
        operation,
        family,
        sources,
        destinations,
        &descriptor,
    )
}

/// Adds one successful member's per-slot counts and durations to the report.
fn accumulate<const N: usize>(report: &mut MpiFftRunReport<N>, member: MpiFftRunReport<N>) {
    let (Some(total), Some(member)) = (report.timing.as_mut(), member.timing) else {
        return;
    };
    total.stages.set_active_len(member.stages.len());
    for (slot, next) in total.stages.iter_mut().zip(member.stages.iter()) {
        add_slot(slot, next);
    }
}

fn add_slot(slot: &mut StageTiming, next: &StageTiming) {
    slot.fft += next.fft;
    slot.transpose += next.transpose;
    slot.fft_calls += next.fft_calls;
    slot.transition_calls += next.transition_calls;
    let communication = &mut slot.communication;
    communication.pack += next.communication.pack;
    communication.post_receive += next.communication.post_receive;
    communication.receive_wait += next.communication.receive_wait;
    communication.collective_wait += next.communication.collective_wait;
    communication.unpack += next.communication.unpack;
    communication.send_wait += next.communication.send_wait;
    communication.total += next.communication.total;
    slot.total += next.total;
}

/// Runs one out-of-place collection: the shared agreement, one agreed preflight
/// per member, then the single call per member.
pub(super) fn run_into<A, B, W, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    family: u64,
    direction: RunDirection,
    sources: &[PencilArray<A, N, M>],
    destinations: &mut [PencilArray<B, N, M>],
    workspace: &mut W,
    run: &MpiFftRunOptions,
    preflight: impl Fn(&PencilArray<A, N, M>, &PencilArray<B, N, M>, &W) -> Result<(), MpiFftError>,
    execute: impl Fn(
        &PencilArray<A, N, M>,
        &mut PencilArray<B, N, M>,
        &mut W,
    ) -> Result<MpiFftRunReport<N>, MpiFftError>,
) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
    let communicator = core.input_pencil().topology().communicator();
    let start = run.timing.then(Instant::now);
    begin_collection(
        core,
        direction.collection_operation(false),
        family,
        sources.len(),
        destinations.len(),
        *run,
    )?;
    validate_run(core, *run, false)?;
    for (index, (source, destination)) in sources.iter().zip(destinations.iter()).enumerate() {
        member_result(
            communicator,
            index,
            preflight(source, destination, workspace),
            true,
        )?;
    }
    let mut report = MpiFftRunReport {
        timing: run.timing.then(TransformTiming::default),
    };
    for (index, (source, destination)) in sources.iter().zip(destinations.iter_mut()).enumerate() {
        let member = execute_member(communicator, index, || {
            execute(source, destination, workspace)
        })?;
        accumulate(&mut report, member);
    }
    Ok(tag_total(report, start))
}

/// Runs one in-place collection over same-type carriers.
pub(super) fn run_in_place<T, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    direction: RunDirection,
    arrays: &mut [MpiFftInPlaceArray<T, N, M>],
    workspace: &mut MpiFftWorkspace<T, N, M>,
    run: &MpiFftRunOptions,
    preflight: impl Fn(
        &MpiFftInPlaceArray<T, N, M>,
        &MpiFftWorkspace<T, N, M>,
    ) -> Result<(), MpiFftError>,
    execute: impl Fn(
        &mut MpiFftInPlaceArray<T, N, M>,
        &mut MpiFftWorkspace<T, N, M>,
    ) -> Result<MpiFftRunReport<N>, MpiFftError>,
) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
    let communicator = core.input_pencil().topology().communicator();
    let start = run.timing.then(Instant::now);
    begin_collection(
        core,
        direction.collection_operation(true),
        FAMILY_SAME_TYPE,
        arrays.len(),
        arrays.len(),
        *run,
    )?;
    validate_run(core, *run, true)?;
    for (index, array) in arrays.iter().enumerate() {
        member_result(communicator, index, preflight(array, workspace), true)?;
    }
    let mut report = MpiFftRunReport {
        timing: run.timing.then(TransformTiming::default),
    };
    for (index, array) in arrays.iter_mut().enumerate() {
        #[cfg(test)]
        arm_member_failure(index);
        let member = execute_member(communicator, index, || execute(array, workspace))?;
        accumulate(&mut report, member);
    }
    Ok(tag_total(report, start))
}

/// Rejects the run options this collection cannot honour.
///
/// The options are part of the agreed collection descriptor, so every rank
/// rejects them together. They are checked before the first member preflight, so
/// a collection-wide invalid option keeps the first member's index.
fn validate_run<const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    run: MpiFftRunOptions,
    in_place: bool,
) -> Result<(), CollectionError<MpiFftError>> {
    run.validate(in_place, core.layout.transpose_method)
        .map_err(|error| CollectionError::Member { index: 0, error })
}

/// Stamps the collection's own wall-clock total, which includes the collection
/// agreement and every member preflight.
fn tag_total<const N: usize>(
    mut report: MpiFftRunReport<N>,
    start: Option<Instant>,
) -> MpiFftRunReport<N> {
    if let (Some(start), Some(timing)) = (start, report.timing.as_mut()) {
        timing.total = start.elapsed();
    }
    report
}

#[cfg(test)]
std::thread_local! {
    static FAIL_MEMBER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Makes the local stage of one member fail on this rank. The hook arms the
/// existing stage-failure flag just before that member runs, so the member fails
/// inside its own single call while its peers keep the agreed outcome.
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

/// Invoked only in a fresh fault subprocess, in the `unified` mode of the
/// existing panic entry: rank 0 alone panics inside the poison transaction of
/// the first member's single in-place call, while its peers can still be inside
/// that member's collective.
#[cfg(test)]
pub(crate) fn panic_regression(topology: &Arc<MpiTopology<1>>) {
    let communicator = topology.communicator();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Pencil::new_default(Arc::clone(topology), [communicator.size() as usize * 4, 3]).unwrap(),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout::default(),
    )
    .unwrap();
    let mut arrays = (0..2)
        .map(|_| plan.allocate_in_place().unwrap())
        .collect::<Vec<_>>();
    let mut workspace = plan.allocate_in_place_workspace().unwrap();
    crate::distributed::collections::arm_in_place_panic(communicator.rank() == 0);
    let _ = plan.forward_many_in_place(&mut arrays, &mut workspace, &MpiFftRunOptions::default());
    panic!("collection unexpectedly survived member panic");
}
