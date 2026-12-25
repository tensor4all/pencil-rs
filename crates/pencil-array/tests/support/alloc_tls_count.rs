use std::cell::Cell;

use super::alloc::AllocHook;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

pub struct TlsCount;

// SAFETY: accesses only const-initialized Cell thread-locals; never unwinds or allocates.
unsafe impl AllocHook for TlsCount {
    fn on_alloc(_kind: usize, _size: usize, _align: usize) -> bool {
        if TRACKING.with(Cell::get) {
            ALLOCATIONS.with(|count| count.set(count.get() + 1));
        }
        false
    }
}

pub fn allocations(operation: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    operation();
    TRACKING.with(|tracking| tracking.set(false));
    ALLOCATIONS.with(Cell::get)
}
