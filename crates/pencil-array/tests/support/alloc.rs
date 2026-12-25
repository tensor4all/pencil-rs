use std::alloc::{GlobalAlloc, Layout, System};
use std::marker::PhantomData;

/// # Safety
/// `on_alloc` must not unwind or re-enter the global allocator.
pub unsafe trait AllocHook {
    fn on_alloc(kind: usize, size: usize, align: usize) -> bool;
}

pub struct CountingAllocator<H>(pub PhantomData<H>);

// SAFETY: H upholds AllocHook (no unwinding or reentrant global allocation) and every non-injected
// call forwards the caller's pointer, layout, and size arguments unchanged to System.
unsafe impl<H: AllocHook> GlobalAlloc for CountingAllocator<H> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if H::on_alloc(0, layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        // SAFETY: caller upholds GlobalAlloc::alloc preconditions for layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if H::on_alloc(1, layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        // SAFETY: caller upholds GlobalAlloc::alloc_zeroed preconditions for layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: caller upholds GlobalAlloc::dealloc preconditions for pointer and layout.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if H::on_alloc(2, new_size, layout.align()) {
            return std::ptr::null_mut();
        }
        // SAFETY: caller upholds GlobalAlloc::realloc preconditions for pointer, layout, and new_size.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}
