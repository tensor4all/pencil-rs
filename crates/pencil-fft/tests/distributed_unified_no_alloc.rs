//! Thread-local Rust allocation checks on unified distributed plans (cold vs
//! steady-state complex calls across shapes, plus zero-extent real controls).

#[path = "support/alloc_harness.rs"]
mod alloc_harness;
#[path = "support/array.rs"]
mod array;
#[path = "support/counting_alloc.rs"]
mod counting_alloc;

use std::sync::Arc;

use array::elem_array;
use counting_alloc::{measure, measure_at_least};
use mpi::topology::Communicator;
use pencil_array::{ExtraShape, MpiTopology, Pencil};
use pencil_fft::{
    Complex, CpuEngine, DhtnOptions, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions,
    MpiFftRunReport, R2rnOptions, TransposeMethod,
};

#[global_allocator]
static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;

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
    let mut engine = CpuEngine::serial();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, N, M>::fftn(
        input,
        extra,
        &FftnOptions::default(),
        layout,
        Ok(&mut engine),
    )
    .expect("unified plan");
    let [first, second, third] = alloc_harness::measure_forwards::<_, 3, N, M>(&plan, &mut engine);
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

fn measure_three<E: std::fmt::Debug>(
    label: &str,
    mut op: impl FnMut() -> Result<MpiFftRunReport<3>, E>,
) -> [usize; 3] {
    std::array::from_fn(|_| {
        measure(|| {
            op().expect(label);
        })
    })
}

/// Counts the first, second and third execution of one real direction on a
/// fresh plan.
///
/// `real_shape` and `axes` fix the route. The zero-extent control keeps the
/// descriptor size and transport but skips local FFTs. Compare tracked
/// allocations of the whole call.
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
    match run {
        RealRun::R2cForward | RealRun::R2cInverse => {
            let input = Pencil::new_default(Arc::clone(&topology), real_shape).expect("input");
            let mut engine = CpuEngine::serial();
            let plan = MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                input,
                extra.clone(),
                &options,
                DistributedLayout::default(),
                Ok(&mut engine),
            )
            .expect("R2C plan");
            let mut real = elem_array(plan.input_pencil(), &extra, 0.0, "real");
            let mut half = elem_array(plan.output_pencil(), &extra, zero, "half");
            let mut workspace = plan.allocate_workspace().expect("workspace");
            measure_three("R2C run", || {
                if matches!(run, RealRun::R2cForward) {
                    plan.forward_into(&real, &mut half, &mut workspace, &run_options, &mut engine)
                } else {
                    plan.inverse_into(&half, &mut real, &mut workspace, &run_options, &mut engine)
                }
            })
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
            let mut engine = CpuEngine::serial();
            let plan = MpiFftPlan::<Complex<f64>, f64, 3, 1>::irfftn(
                input,
                extra.clone(),
                &options.shape(Some(lengths)),
                DistributedLayout::default(),
                Ok(&mut engine),
            )
            .expect("C2R plan");
            let mut half = elem_array(plan.input_pencil(), &extra, zero, "half");
            let mut real = elem_array(plan.output_pencil(), &extra, 0.0, "real");
            let mut workspace = plan.allocate_workspace().expect("workspace");
            measure_three("C2R run", || {
                if matches!(run, RealRun::C2rForward) {
                    plan.forward_into(&half, &mut real, &mut workspace, &run_options, &mut engine)
                } else {
                    plan.inverse_into(&real, &mut half, &mut workspace, &run_options, &mut engine)
                }
            })
        }
    }
}

/// Compare real calls with the zero-extent control at logical rank nine.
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

fn hybrid_counts(world: &mpi::topology::SimpleCommunicator) {
    if world.size() != 2 {
        return;
    }
    let width = 2;
    let pool = tenferro_cpu::Pool::builder()
        .threads(width)
        .build()
        .expect("thread pool");
    let mut engine = CpuEngine::try_new(pool).expect("reserve workers");
    assert!(engine.has_team(), "hybrid test requires a reserved team");
    assert_eq!(engine.num_threads(), width);
    let topology = MpiTopology::<1>::new(world, [2]).expect("two-rank grid");
    let input = Pencil::new_default(Arc::clone(&topology), [256, 256]).expect("input pencil");
    let extra = ExtraShape::scalar();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        input,
        extra,
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
        Ok(&mut engine),
    )
    .expect("hybrid plan");
    let [first, steady] = alloc_harness::measure_forwards::<_, 2, 2, 1>(&plan, &mut engine);
    assert_eq!([first, steady], [0, 0], "warmed hybrid FFT allocations");
    for extra in [ExtraShape::scalar(), ExtraShape::new([3]).unwrap()] {
        let input = Pencil::new_default(Arc::clone(&topology), [64; 3]).unwrap();
        let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
            input,
            extra,
            &FftnOptions::default(),
            DistributedLayout::default(),
            Ok(&mut engine),
        )
        .unwrap();
        let counts = alloc_harness::measure_forwards::<_, 2, 3, 1>(&plan, &mut engine);
        assert_eq!(counts, [0, 0], "warmed 3D hybrid FFT allocations");
    }
    let leader = std::thread::current().id();
    let exec = engine.exec().unwrap().into_token();
    let allocations = measure(|| {
        exec.fork(2, |_, _| {
            if std::thread::current().id() != leader {
                std::hint::black_box(Box::new(42));
            }
        });
    });
    assert_eq!(allocations, 1, "the counter must see the worker allocation");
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
    let mut engine = CpuEngine::serial();
    let plan = if dht {
        MpiFftPlan::<f64, f64, 3, 1>::dhtn(
            input,
            extra,
            &DhtnOptions::default().axes(vec![1]),
            layout,
            Ok(&mut engine),
        )
    } else {
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(
            input,
            extra,
            &R2rnOptions::default().axes(vec![1]),
            layout,
            Ok(&mut engine),
        )
    }
    .unwrap();
    alloc_harness::measure_real_same_rounds(&plan, &mut engine, inverse_first, false, |_| 1.0)
}

/// A plan that refuses `shape` does so before it sizes a buffer for the listed axes.
fn shape_rejection_reserves_no_axis_buffer(world: &mpi::topology::SimpleCommunicator) {
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(world, [ranks]).unwrap();
    let axes = vec![0; 4093];
    let listed_bytes = axes.len() * std::mem::size_of::<usize>();
    let options = FftnOptions::default().shape(Some(vec![4])).axes(axes);
    let mut engine = CpuEngine::serial();
    let input = Pencil::new_default(topology, [4, 4, 4]).unwrap();
    let allocations = measure_at_least(listed_bytes, || {
        let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
            input,
            ExtraShape::scalar(),
            &options,
            DistributedLayout::default(),
            Ok(&mut engine),
        );
        assert!(matches!(plan, Err(pencil_fft::MpiFftError::Unsupported(_))));
    });
    assert_eq!(
        allocations, 0,
        "allocations of {listed_bytes} bytes or more"
    );
}

#[test]
fn distributed_unified_no_alloc_one_mpi_binary() {
    let (universe, provided) = mpi::initialize_with_threading(mpi::Threading::Funneled)
        .expect("MPI initialization failed");
    assert!(
        provided >= mpi::Threading::Funneled,
        "MPI must provide FUNNELED"
    );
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
            rank_nine,
            DistributedLayout {
                transpose_method: TransposeMethod::PointToPoint,
                permute_dims: false,
            },
        );

        for (label, first, steady) in [
            ("32^3", first_32, steady_32),
            ("64^3", first_64, steady_64),
            ("rank-nine", first_rank_nine, steady_rank_nine),
            (
                "point-to-point",
                first_point_to_point,
                steady_point_to_point,
            ),
        ] {
            assert_eq!(first, steady, "{label} first and steady counts differ");
        }
        assert_eq!(steady_32, steady_64, "steady-state count depends on shape");
        assert_eq!(
            steady_64, steady_rank_nine,
            "steady-state count depends on rank"
        );
        real_cases(&world);
        hybrid_counts(&world);
        shape_rejection_reserves_no_axis_buffer(&world);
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
