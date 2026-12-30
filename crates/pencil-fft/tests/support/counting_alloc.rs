//! Process-wide Rust allocation counting for distributed allocation suites.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static TRACKING: AtomicBool = AtomicBool::new(false);
static COUNT: AtomicUsize = AtomicUsize::new(0);
static MIN_SIZE: AtomicUsize = AtomicUsize::new(0);

pub(crate) struct CountingAllocator;

fn record(size: usize) {
    if TRACKING.load(Ordering::Relaxed) && size >= MIN_SIZE.load(Ordering::Relaxed) {
        COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: every method delegates to `System` with the same arguments. The
// process-wide atomics let allocations from worker threads be observed.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwards the caller's pointer and layout contract to `System`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: forwards the caller's pointer, layout, and size contract to `System`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

pub(crate) fn measure(run: impl FnOnce()) -> usize {
    COUNT.store(0, Ordering::Relaxed);
    TRACKING.store(true, Ordering::SeqCst);
    run();
    TRACKING.store(false, Ordering::SeqCst);
    COUNT.load(Ordering::Relaxed)
}

/// Counts only the allocations of at least `bytes` bytes.
#[allow(dead_code)] // distributed_unified_fftw does not use it
pub(crate) fn measure_at_least(bytes: usize, run: impl FnOnce()) -> usize {
    MIN_SIZE.store(bytes, Ordering::Relaxed);
    let count = measure(run);
    MIN_SIZE.store(0, Ordering::Relaxed);
    count
}
