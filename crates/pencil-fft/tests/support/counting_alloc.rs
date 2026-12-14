//! Rust-allocator counting for the distributed allocation suites.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

pub(crate) struct CountingAllocator;

fn record() {
    TRACKING.with(|tracking| {
        if tracking.get() {
            COUNT.with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: every method delegates to `System` with the same arguments, and the
// tracked state is thread-local, so other test threads are unaffected.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout, size and pointer contract to `System`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

pub(crate) fn measure(run: impl FnOnce()) -> usize {
    COUNT.with(|slot| slot.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    run();
    TRACKING.with(|tracking| tracking.set(false));
    COUNT.with(Cell::get)
}
