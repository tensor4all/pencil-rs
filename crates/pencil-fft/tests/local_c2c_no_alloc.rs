use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use pencil_fft::{Complex, FftReal, LocalC2cError, LocalC2cPlan};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn record() {
    TRACKING.with(|tracking| {
        if tracking.get() {
            COUNT.with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: every method delegates to `System` with the same arguments. Each test
// measures synchronously on its own thread, and the TLS cells are initialized
// before tracking is enabled.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout and pointer contract unchanged to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout and pointer contract unchanged to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwards the caller's layout and pointer contract unchanged to `System`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout and pointer contract unchanged to `System`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

fn count_allocations<T>(operation: impl FnOnce() -> T) -> (usize, T) {
    COUNT.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    let result = operation();
    TRACKING.with(|tracking| tracking.set(false));
    (COUNT.with(Cell::get), result)
}

fn assert_no_allocations(operation: impl FnOnce() -> Result<(), LocalC2cError>) {
    assert_eq!(count_allocations(operation), (0, Ok(())));
}

fn positive_control() {
    let (count, values) = count_allocations(|| black_box(vec![0_u8; 16]));
    assert_eq!(count, 1);
    drop(values);
}

fn data<R: FftReal>(length: usize, convert: fn(f64) -> R) -> Vec<Complex<R>> {
    (0..length)
        .map(|index| {
            Complex::new(
                convert((index as f64 + 1.0) / 7.0),
                convert((index as f64 - 2.0) / 11.0),
            )
        })
        .collect()
}

fn check_plan<R: FftReal>(line_len: usize, convert: fn(f64) -> R, inverse: bool) {
    let plan = LocalC2cPlan::<R>::new(line_len).unwrap();
    let in_place_plan = LocalC2cPlan::<R>::new(line_len).unwrap();
    let batch = 3 * line_len;
    let src = data(batch, convert);
    let mut dst = vec![Complex::new(convert(0.0), convert(0.0)); batch];
    let mut in_place = src.clone();
    let mut scratch = vec![Complex::new(convert(0.0), convert(0.0)); plan.scratch_len()];

    let out_of_place = |dst: &mut [Complex<R>], scratch: &mut [Complex<R>]| {
        if inverse {
            plan.inverse(&src, dst, scratch)
        } else {
            plan.forward(&src, dst, scratch)
        }
    };
    assert_no_allocations(|| out_of_place(&mut dst, &mut scratch));
    let first = dst.clone();
    assert_no_allocations(|| {
        for _ in 0..8 {
            out_of_place(&mut dst, &mut scratch)?;
        }
        Ok(())
    });
    assert_eq!(dst, first);

    let run_in_place = |data: &mut [Complex<R>], scratch: &mut [Complex<R>]| {
        if inverse {
            in_place_plan.inverse_in_place(data, scratch)
        } else {
            in_place_plan.forward_in_place(data, scratch)
        }
    };
    assert_no_allocations(|| run_in_place(&mut in_place, &mut scratch));
    assert_no_allocations(|| {
        for _ in 0..8 {
            run_in_place(&mut in_place, &mut scratch)?;
        }
        Ok(())
    });
}

fn check<R: FftReal>(convert: fn(f64) -> R, inverse: bool) {
    positive_control();
    let scratch_line = (2..=1024)
        .find(|&length| LocalC2cPlan::<R>::new(length).unwrap().scratch_len() > 0)
        .expect("no candidate length has positive scratch");
    check_plan(scratch_line, convert, inverse);
    check_plan(1, convert, inverse);
}

#[test]
fn f32_forward_first_and_repeated_allocate_nothing() {
    check::<f32>(|value| value as f32, false);
}

#[test]
fn f32_inverse_first_and_repeated_allocate_nothing() {
    check::<f32>(|value| value as f32, true);
}

#[test]
fn f64_forward_first_and_repeated_allocate_nothing() {
    check::<f64>(|value| value, false);
}

#[test]
fn f64_inverse_first_and_repeated_allocate_nothing() {
    check::<f64>(|value| value, true);
}
