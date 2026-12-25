//! Runtime behaviour contracts for the array refactors (#115, #116, #118, #266).
//!
//! Pins singleton gather (#266), zero-allocation local/global view lookups (#118),
//! exact storage length mismatch and overflow-before-mismatch precedence across
//! view/owned/many constructors (#115), and the zero-input `map_reduce_many`
//! precondition (#116).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Arc;

use mpi::traits::*;
use pencil_array::{
    ArrayError, AxisPermutation, CollectiveError, ExtraShape, GeometryError, ManyPencilArray,
    MpiTopology, Pencil, PencilArray, PencilArrayView, map_reduce_many,
};

// ---------------------------------------------------------------------------
// Allocation counting (same TLS pattern as tests/mapped_reduction_alloc.rs).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stats {
    alloc: usize,
    alloc_zeroed: usize,
    realloc: usize,
    total_bytes: usize,
    max_request_bytes: usize,
}

impl Stats {
    const ZERO: Self = Self {
        alloc: 0,
        alloc_zeroed: 0,
        realloc: 0,
        total_bytes: 0,
        max_request_bytes: 0,
    };
}

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static STATS: Cell<Stats> = const { Cell::new(Stats::ZERO) };
}

fn record(alloc: bool, alloc_zeroed: bool, realloc: bool, size: usize) {
    TRACKING.with(|tracking| {
        if !tracking.get() {
            return;
        }
        STATS.with(|stats| {
            let mut current = stats.get();
            if alloc {
                current.alloc += 1;
            }
            if alloc_zeroed {
                current.alloc_zeroed += 1;
            }
            if realloc {
                current.realloc += 1;
            }
            current.total_bytes += size;
            current.max_request_bytes = current.max_request_bytes.max(size);
            stats.set(current);
        });
    });
}

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(true, false, false, layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(false, true, false, layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(false, false, true, new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

fn measure<R>(operation: impl FnOnce() -> R) -> (R, Stats) {
    TRACKING.with(|tracking| tracking.set(false));
    STATS.with(|stats| stats.set(Stats::ZERO));
    TRACKING.with(|tracking| tracking.set(true));
    let result = operation();
    TRACKING.with(|tracking| tracking.set(false));
    (result, STATS.with(Cell::get))
}

fn allocation_tracking_works() -> bool {
    let ((), stats) = measure(|| {
        let buffer = Vec::<u8>::with_capacity(64);
        black_box(&buffer);
    });
    stats.alloc > 0 && stats.total_bytes >= 64
}

// ---------------------------------------------------------------------------
// Contract test.
// ---------------------------------------------------------------------------

#[test]
fn array_refactor_contracts() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).expect("world size fits");
    let topology = MpiTopology::<1>::new(&world, [size]).expect("topology");
    let mut failures: Vec<String> = Vec::new();

    // With more than one rank, floor partitioning puts the only point on the last rank.
    let singleton = Pencil::<2, 1>::new(Arc::clone(&topology), [1, 1], [0]).unwrap();
    let sparse = PencilArray::from_elem(singleton, ExtraShape::scalar(), 17_i32).unwrap();
    let gathered = sparse.gather(0);
    if sparse.is_empty() != (world.rank() != world.size() - 1)
        || gathered != Ok((world.rank() == 0).then(|| vec![17]))
    {
        failures.push(format!(
            "#266: gathering a singleton to rank zero: {gathered:?}"
        ));
    }

    let pencil = Pencil::<2, 1>::new_permuted(
        Arc::clone(&topology),
        [2 * size, 3],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let extra = ExtraShape::new([2]).unwrap();
    let local_x = pencil.local_ranges()[0].clone();
    // The local spatial length is always 2 * 3, so the tested buffers are
    // rank-size independent.
    assert_eq!(pencil.local_len(), 6);

    // #118: valid view access must not allocate, and lookup semantics remain.
    if !allocation_tracking_works() {
        failures.push("#118: allocation counting positive control failed".to_string());
    }
    let mut storage = [0i64; 12];
    for e in 0..2usize {
        for x in 0..2usize {
            for y in 0..3usize {
                storage[e * 6 + y + 3 * x] = (100 * e + 10 * (local_x.start + x) + y) as i64;
            }
        }
    }
    let view = PencilArrayView::from_slice(&pencil, &extra, &storage).unwrap();
    let mut lookups_ok = true;
    for e in 0..2usize {
        for x in 0..2usize {
            for y in 0..3usize {
                let expected = (100 * e + 10 * (local_x.start + x) + y) as i64;
                lookups_ok &= view.get_local(&[e], [x, y]) == Some(&expected);
                lookups_ok &= view.get_global(&[e], [local_x.start + x, y]) == Some(&expected);
            }
        }
    }
    lookups_ok &= view.get_local(&[], [0, 0]).is_none();
    lookups_ok &= view.get_local(&[0, 0], [0, 0]).is_none();
    lookups_ok &= view.get_local(&[2], [0, 0]).is_none();
    lookups_ok &= view.get_local(&[0], [2, 0]).is_none();
    lookups_ok &= view.get_local(&[0], [0, 3]).is_none();
    lookups_ok &= view.get_global(&[0], [2 * size, 0]).is_none();
    if local_x.start > 0 {
        lookups_ok &= view.get_global(&[0], [local_x.start - 1, 0]).is_none();
    }
    let ((), access_stats) = measure(|| {
        for e in 0..2usize {
            for x in 0..2usize {
                for y in 0..3usize {
                    black_box(view.get_local(&[e], [x, y]));
                    black_box(view.get_global(&[e], [local_x.start + x, y]));
                }
            }
        }
    });
    if access_stats.alloc != 0 || access_stats.alloc_zeroed != 0 || access_stats.realloc != 0 {
        failures.push(format!(
            "#118: valid get_local/get_global performed {} alloc / {} alloc_zeroed / {} realloc (expected 0)",
            access_stats.alloc, access_stats.alloc_zeroed, access_stats.realloc
        ));
    }
    if !lookups_ok {
        failures.push("#118: local/global bounds and value lookups changed".to_string());
    }

    // #115: exact storage length checks keep their variant, fields and error
    // precedence (checked overflow before the mismatch).
    let short = [0i64; 11];
    let short_error = ArrayError::StorageLengthMismatch {
        required: 12,
        actual: 11,
    };
    if PencilArrayView::from_slice(&pencil, &extra, &short).unwrap_err() != short_error {
        failures.push("#115: view storage mismatch changed".to_string());
    }
    if PencilArray::<i64, 2, 1>::from_vec(Arc::clone(&pencil), extra.clone(), vec![0i64; 11])
        .unwrap_err()
        != short_error
    {
        failures.push("#115: owned array storage mismatch changed".to_string());
    }
    let permuted = pencil
        .with_permutation(AxisPermutation::new([0, 1]).unwrap())
        .unwrap();
    if ManyPencilArray::<i64, 2, 1>::from_vec(
        vec![Arc::clone(&pencil), Arc::clone(&permuted)],
        0,
        extra.clone(),
        vec![0i64; 11],
    )
    .unwrap_err()
        != short_error
    {
        failures.push("#115: many-array storage mismatch changed".to_string());
    }
    let huge = ExtraShape::new([usize::MAX / 2 + 1]).unwrap();
    let overflow = ArrayError::Geometry(GeometryError::SizeOverflow);
    let empty: [i64; 0] = [];
    if PencilArrayView::from_slice(&pencil, &huge, &empty).unwrap_err() != overflow {
        failures.push("#115: view length overflow changed".to_string());
    }
    if PencilArray::<i64, 2, 1>::from_vec(Arc::clone(&pencil), huge.clone(), Vec::new())
        .unwrap_err()
        != overflow
    {
        failures.push("#115: owned array length overflow changed".to_string());
    }
    if ManyPencilArray::<i64, 2, 1>::from_vec(
        vec![Arc::clone(&pencil), Arc::clone(&permuted)],
        0,
        huge.clone(),
        Vec::new(),
    )
    .unwrap_err()
        != overflow
    {
        failures.push("#115: many-array length overflow changed".to_string());
    }

    // #116: zero-input map_reduce_many reports the collective precondition.
    let no_inputs: [PencilArrayView<'_, i64, 2, 1>; 0] = [];
    let empty_result = map_reduce_many(
        topology.communicator(),
        &no_inputs,
        0i64,
        |_values: &[&i64]| 0i64,
        |left: i64, right: i64| left + right,
    );
    if empty_result != Err(CollectiveError::CollectivePreconditionFailed) {
        failures.push(format!(
            "#116: empty many-input precondition changed: {empty_result:?}"
        ));
    }

    assert!(
        failures.is_empty(),
        "array refactor contract failures:\n{}",
        failures.join("\n")
    );
}
