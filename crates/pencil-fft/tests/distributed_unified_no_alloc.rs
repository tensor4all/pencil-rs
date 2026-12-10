//! Local-stage allocation behaviour of the unified distributed complex plan.
//!
//! A counting global allocator records the allocations made on this thread
//! while tracking is enabled. Every count below includes the per-call
//! descriptor `Vec`s, the agreement min/max buffers and the transport request
//! metadata; those are shape-independent, so the counts must match between the
//! first caller execution and the steady state, and between two shapes of
//! different size. The local stages are warmed on plan-owned buffers during
//! construction, which is what the first-equals-steady check demonstrates.
//!
//! One MPI binary per invocation: run with `mpiexec --oversubscribe -n {1,4,6}
//! ... --test-threads=1`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    Complex, DistributedLayout, MpiFftOptions, MpiFftPlan, MpiFftRunOptions, MpiFftWorkspace,
    TransposeMethod,
};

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

fn measure(run: impl FnOnce()) -> usize {
    COUNT.with(|slot| slot.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    run();
    TRACKING.with(|tracking| tracking.set(false));
    COUNT.with(Cell::get)
}

/// Counts the allocations of the first, second and third execution of one shape.
fn counts<const N: usize, const M: usize>(
    world: &mpi::topology::SimpleCommunicator,
    label: &str,
    grid: [usize; M],
    shape: [usize; N],
    extra: ExtraShape,
    layout: DistributedLayout,
) -> (usize, usize, usize) {
    let topology = MpiTopology::<M>::new(world, grid).expect("process grid");
    let input = Pencil::new_default(Arc::clone(&topology), shape).expect("input pencil");
    let options = MpiFftOptions::default().layout(layout);
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, N, M>::new(input, extra.clone(), &options)
        .expect("unified plan");
    let zero = Complex::new(0.0, 0.0);
    let source =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).expect("source");
    let mut destination = PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero)
        .expect("destination");
    let mut workspace: MpiFftWorkspace<Complex<f64>, N, M> =
        plan.allocate_workspace().expect("workspace");
    let run = MpiFftRunOptions::default();

    let call = |destination: &mut PencilArray<Complex<f64>, N, M>,
                workspace: &mut MpiFftWorkspace<Complex<f64>, N, M>| {
        plan.forward_into(&source, destination, workspace, &run)
            .expect("forward");
    };
    let first = measure(|| call(&mut destination, &mut workspace));
    let second = measure(|| call(&mut destination, &mut workspace));
    let third = measure(|| call(&mut destination, &mut workspace));
    println!("unified alloc: {label} first={first} second={second} third={third}");
    (first, second, third)
}

#[test]
fn distributed_unified_no_alloc_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let grid = [ranks];
        let scalar = ExtraShape::scalar();
        let rank_nine = ExtraShape::new(vec![2, 2, 2, 2, 2, 2]).expect("rank-nine extra shape");

        let (first_32, _, steady_32) = counts(
            &world,
            "32^3",
            grid,
            [32, 32, 32],
            scalar.clone(),
            DistributedLayout::default(),
        );
        let (first_64, _, steady_64) = counts(
            &world,
            "64^3",
            grid,
            [64, 64, 64],
            scalar,
            DistributedLayout::default(),
        );
        // Logical rank 9 on the same transport as the shapes above, so the two
        // counts are comparable: the transport metadata is not shape-dependent,
        // but a point-to-point plan is, so its own pair is measured separately.
        let (first_rank_nine, _, steady_rank_nine) = counts(
            &world,
            "rank 9",
            grid,
            [4, 4, 4],
            rank_nine.clone(),
            DistributedLayout::default(),
        );
        let (first_point_to_point, _, steady_point_to_point) = counts(
            &world,
            "rank 9 point-to-point",
            grid,
            [4, 4, 4],
            rank_nine.clone(),
            DistributedLayout {
                transpose_method: TransposeMethod::PointToPoint,
                permute_dims: false,
            },
        );

        // The caller's first execution allocates exactly like the steady state.
        assert_eq!(first_32, steady_32, "32^3 first and steady counts differ");
        assert_eq!(first_64, steady_64, "64^3 first and steady counts differ");
        assert_eq!(
            first_rank_nine, steady_rank_nine,
            "rank-nine first and steady counts differ"
        );
        assert_eq!(
            first_point_to_point, steady_point_to_point,
            "point-to-point first and steady counts differ"
        );
        // Nothing scales with the transformed shape or with the logical rank.
        assert_eq!(
            steady_32, steady_64,
            "the steady-state count depends on the transformed shape"
        );
        assert_eq!(
            steady_64, steady_rank_nine,
            "the steady-state count depends on the logical rank"
        );
    }
    drop(universe);
}
