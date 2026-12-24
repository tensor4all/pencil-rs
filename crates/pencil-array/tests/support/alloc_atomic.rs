use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::alloc::AllocHook;

static TRACK_ALLOCATIONS: AtomicBool = AtomicBool::new(false);
static CALLS: [AtomicUsize; 3] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static ALLOCATION_ORDINAL: AtomicUsize = AtomicUsize::new(0);
static FAIL_AT_ORDINAL: AtomicUsize = AtomicUsize::new(0);
static ALLOCATION_FAILURE_HIT: AtomicBool = AtomicBool::new(false);

pub struct AtomicOrdinal;

// SAFETY: uses only static atomics and wrapping arithmetic; never unwinds or allocates.
unsafe impl AllocHook for AtomicOrdinal {
    fn on_alloc(kind: usize, _size: usize, _align: usize) -> bool {
        if !TRACK_ALLOCATIONS.load(Ordering::SeqCst) {
            return false;
        }
        CALLS[kind].fetch_add(1, Ordering::SeqCst);
        let ordinal = ALLOCATION_ORDINAL.fetch_add(1, Ordering::SeqCst) + 1;
        if FAIL_AT_ORDINAL
            .compare_exchange(ordinal, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            ALLOCATION_FAILURE_HIT.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }
}

struct Reset;

impl Drop for Reset {
    fn drop(&mut self) {
        TRACK_ALLOCATIONS.store(false, Ordering::SeqCst);
        FAIL_AT_ORDINAL.store(0, Ordering::SeqCst);
    }
}

fn run_tracked<T>(fail_ordinal: usize, operation: impl FnOnce() -> T) -> T {
    for counter in &CALLS {
        counter.store(0, Ordering::SeqCst);
    }
    ALLOCATION_ORDINAL.store(0, Ordering::SeqCst);
    FAIL_AT_ORDINAL.store(fail_ordinal, Ordering::SeqCst);
    ALLOCATION_FAILURE_HIT.store(false, Ordering::SeqCst);
    TRACK_ALLOCATIONS.store(true, Ordering::SeqCst);
    let _reset = Reset;
    operation()
}

pub fn measured<T>(operation: impl FnOnce() -> T) -> (T, [usize; 3]) {
    let result = run_tracked(0, operation);
    (result, CALLS.each_ref().map(|c| c.load(Ordering::SeqCst)))
}

pub fn fail_nth_allocation<T>(
    ordinal: usize,
    fail_here: bool,
    operation: impl FnOnce() -> T,
) -> (T, usize, bool) {
    let result = run_tracked(if fail_here { ordinal } else { 0 }, operation);
    (
        result,
        ALLOCATION_ORDINAL.load(Ordering::SeqCst),
        ALLOCATION_FAILURE_HIT.load(Ordering::SeqCst),
    )
}
