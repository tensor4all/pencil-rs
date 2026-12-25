//! Sequential collections over the unified plan.
//!
//! One collection call walks the same checked single call once per member with
//! one shared workspace. The collection helpers supply the agreement and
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

use super::{MpiFftError, MpiFftRunOptions, MpiFftRunReport, RunDirection, UnifiedCore};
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

pub(super) const FAMILY_SAME_TYPE: u64 = 1;
pub(super) const FAMILY_R2C: u64 = 2;
pub(super) const FAMILY_C2R: u64 = 3;

/// Agrees the collection header, descriptor, and run options, then rejects any
/// run option the collection cannot honour before the first member preflight.
fn begin_collection<const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    operation: u32,
    family: u64,
    sources: usize,
    destinations: usize,
    run: MpiFftRunOptions,
    in_place: bool,
) -> Result<(), CollectionError<MpiFftError>> {
    begin::<MpiFftError, N, M>(
        core.input_pencil().topology().communicator(),
        run.operation_word(operation),
        family,
        sources,
        destinations,
        &core.descriptor,
    )?;
    run.validate(in_place, core.layout.transpose_method)
        .map_err(|error| CollectionError::Member { index: 0, error })
}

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

pub(super) fn run_members<S, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    family: u64,
    direction: RunDirection,
    in_place: bool,
    sources_len: usize,
    destinations_len: usize,
    run: MpiFftRunOptions,
    state: &mut S,
    mut preflight: impl FnMut(usize, &S) -> Result<(), MpiFftError>,
    mut execute: impl FnMut(usize, &mut S) -> Result<MpiFftRunReport<N>, MpiFftError>,
) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
    let communicator = core.input_pencil().topology().communicator();
    let start = run.timing.then(Instant::now);
    begin_collection(
        core,
        direction.collection_operation(in_place),
        family,
        sources_len,
        destinations_len,
        run,
        in_place,
    )?;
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
        let member = execute_member(communicator, index, || execute(index, state))?;
        accumulate(&mut report, member);
    }
    if let (Some(start), Some(timing)) = (start, report.timing.as_mut()) {
        timing.total = start.elapsed();
    }
    Ok(report)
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
    let plan = match std::env::var("PENCIL_COLLECTION_PANIC_SUBPROCESS").as_deref() {
        Ok("c2c") => Plan::fftn(pencil, extra, &FftnOptions::default(), layout),
        Ok("r2r") => Plan::r2rn(pencil, extra, &R2rnOptions::default(), layout),
        Ok("dht") => Plan::dhtn(pencil, extra, &DhtnOptions::default(), layout),
        _ => panic!("run via collections_panic.sh"),
    }
    .unwrap();
    let mut arrays = (0..2)
        .map(|_| plan.allocate_in_place().unwrap())
        .collect::<Vec<_>>();
    let mut workspace = plan.allocate_in_place_workspace().unwrap();
    crate::distributed::collections::arm_in_place_panic(communicator.rank() == 0);
    let _ = plan.forward_many_in_place(&mut arrays, &mut workspace, &MpiFftRunOptions::default());
    panic!("collection unexpectedly survived member panic");
}
