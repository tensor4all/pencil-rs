//! Local-stage allocation behaviour of the unified distributed plans.
//!
//! The counter records Rust allocator calls on the calling thread, including
//! descriptor, agreement and transport metadata. The complex cases compare
//! cold caller and steady-state calls across shapes. The real cases also run
//! a zero-extent control to detect allocations that recur on every FFT call.
//!
//! One MPI binary per invocation: run with `mpiexec --oversubscribe -n {1,4,6}
//! ... --test-threads=1`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    Complex, DhtnOptions, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions,
    MpiFftWorkspace, R2rnOptions, TransposeMethod,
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
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, N, M>::fftn(
        input,
        extra.clone(),
        &FftnOptions::default(),
        layout,
    )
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

/// One real direction: which family, and whether it runs `inverse_into`.
#[derive(Clone, Copy, Debug)]
enum RealRun {
    R2cForward,
    R2cInverse,
    C2rForward,
    C2rInverse,
}

/// Counts the first, second and third execution of one real direction on a
/// fresh plan.
///
/// `real_shape` and `axes` fix the route. The zero-extent control keeps the
/// descriptor size and transport but skips local FFTs and per-batch spectrum
/// reductions. Compare tracked allocations of the whole call.
fn real_counts(
    world: &mpi::topology::SimpleCommunicator,
    run: RealRun,
    real_shape: [usize; 3],
    axes: &[isize],
    extra: ExtraShape,
) -> [usize; 3] {
    let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
    let topology = MpiTopology::<1>::new(world, [ranks]).expect("process grid");
    let options = FftnOptions::default().axes(axes.to_vec());
    let zero = Complex::new(0.0, 0.0);
    let run_options = MpiFftRunOptions::default();
    let mut counts = [0; 3];
    match run {
        RealRun::R2cForward | RealRun::R2cInverse => {
            let input = Pencil::new_default(Arc::clone(&topology), real_shape).expect("input");
            let plan = MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                input,
                extra.clone(),
                &options,
                DistributedLayout::default(),
            )
            .expect("R2C plan");
            let mut real = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 0.0)
                .expect("real");
            let mut half =
                PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero)
                    .expect("half");
            let mut workspace = plan.allocate_workspace().expect("workspace");
            for count in &mut counts {
                *count = measure(|| {
                    if matches!(run, RealRun::R2cForward) {
                        plan.forward_into(&real, &mut half, &mut workspace, &run_options)
                    } else {
                        plan.inverse_into(&half, &mut real, &mut workspace, &run_options)
                    }
                    .expect("R2C run");
                });
            }
        }
        RealRun::C2rForward | RealRun::C2rInverse => {
            let real_axis = usize::try_from(axes[axes.len() - 1]).expect("non-negative real axis");
            let mut complex_shape = real_shape;
            complex_shape[real_axis] = real_shape[real_axis] / 2 + 1;
            let lengths = axes
                .iter()
                .map(|&axis| real_shape[usize::try_from(axis).expect("non-negative axis")])
                .collect();
            let input = Pencil::new_default(Arc::clone(&topology), complex_shape).expect("input");
            let plan = MpiFftPlan::<Complex<f64>, f64, 3, 1>::irfftn(
                input,
                extra.clone(),
                &options.shape(Some(lengths)),
                DistributedLayout::default(),
            )
            .expect("C2R plan");
            let mut half = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero)
                .expect("half");
            let mut real = PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 0.0)
                .expect("real");
            let mut workspace = plan.allocate_workspace().expect("workspace");
            for count in &mut counts {
                *count = measure(|| {
                    if matches!(run, RealRun::C2rForward) {
                        plan.forward_into(&half, &mut real, &mut workspace, &run_options)
                    } else {
                        plan.inverse_into(&real, &mut half, &mut workspace, &run_options)
                    }
                    .expect("C2R run");
                });
            }
        }
    }
    counts
}

/// Compare real calls with the zero-extent control at logical rank nine.
/// The pinned backend drops released buffers of capacity one. Without seeding,
/// a length-one call can allocate again every time and still match steady state.
fn real_cases(world: &mpi::topology::SimpleCommunicator) {
    let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
    let rank_nine = ExtraShape::new(vec![2, 2, 2, 2, 2, 2]).expect("rank-nine extra shape");
    let control = ExtraShape::new(vec![2, 2, 2, 2, 2, 0]).expect("zero-count extra shape");
    for (label, real_shape, axes) in [
        // Only the local real axis of length one: no transition at all.
        ("n=1 local", [1, 4, 2 * ranks], &[0isize][..]),
        // The decomposed real axis moves before the boundary, and the
        // transverse stages run around it.
        ("n=6r decomposed", [3, 4, 6 * ranks], &[0, 1, 2][..]),
    ] {
        for run in [
            RealRun::R2cForward,
            RealRun::R2cInverse,
            RealRun::C2rForward,
            RealRun::C2rInverse,
        ] {
            let counts = real_counts(world, run, real_shape, axes, rank_nine.clone());
            let empty = real_counts(world, run, real_shape, axes, control.clone());
            println!("unified real alloc: {label} {run:?} rank-9 {counts:?} control {empty:?}");
            assert_eq!(
                counts, empty,
                "{label} {run:?}: the local stages allocate on some call"
            );
            assert_eq!(
                counts[0], counts[2],
                "{label} {run:?}: first and steady counts differ"
            );
        }
    }
}

fn real_same_counts(
    world: &mpi::topology::SimpleCommunicator,
    dht: bool,
    n: usize,
    batches: usize,
    inverse_first: bool,
    permute_dims: bool,
) -> [[usize; 4]; 2] {
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(world, [ranks]).unwrap();
    let input = Pencil::new_default(topology, [3, n, 2 * ranks]).unwrap();
    let extra = ExtraShape::new(vec![1, 1, 1, 1, 1, batches]).unwrap();
    let layout = DistributedLayout {
        permute_dims,
        ..DistributedLayout::default()
    };
    let plan = if dht {
        MpiFftPlan::<f64, f64, 3, 1>::dhtn(
            input,
            extra.clone(),
            &DhtnOptions::default().axes(vec![1]),
            layout,
        )
    } else {
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(
            input,
            extra.clone(),
            &R2rnOptions::default().axes(vec![1]),
            layout,
        )
    }
    .unwrap();
    let src = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 1.0).unwrap();
    let mut dst = PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 0.0).unwrap();
    let mut back = PencilArray::from_elem(plan.input_pencil().clone(), extra, 0.0).unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let mut carrier = plan.allocate_in_place().unwrap();
    carrier
        .view_mut()
        .unwrap()
        .as_mut_slice()
        .copy_from_slice(src.as_slice());
    let run = MpiFftRunOptions::default();
    dst.as_mut_slice().fill(1.0);
    std::array::from_fn(|_| {
        let first = measure(|| {
            if inverse_first {
                plan.inverse_into(&dst, &mut back, &mut ws, &run).unwrap();
            } else {
                plan.forward_into(&src, &mut dst, &mut ws, &run).unwrap();
            }
        });
        let second = measure(|| {
            if inverse_first {
                plan.forward_into(&back, &mut dst, &mut ws, &run).unwrap();
            } else {
                plan.inverse_into(&dst, &mut back, &mut ws, &run).unwrap();
            }
        });
        [
            first,
            second,
            measure(|| {
                plan.forward_in_place(&mut carrier, &mut ws, &run).unwrap();
            }),
            measure(|| {
                plan.inverse_in_place(&mut carrier, &mut ws, &run).unwrap();
            }),
        ]
    })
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
        real_cases(&world);
        for dht in [false, true] {
            for n in [1, 4] {
                for inverse_first in [false, true] {
                    for permute_dims in [false, true] {
                        let counts =
                            |b| real_same_counts(&world, dht, n, b, inverse_first, permute_dims);
                        assert_eq!(
                            counts(2),
                            counts(0),
                            "R2R/DHT allocation: dht={dht}, n={n}, inverse_first={inverse_first}, permute_dims={permute_dims}"
                        );
                    }
                }
            }
        }
    }
    drop(universe);
}
