//! Numerics of the unified distributed complex plan against the legacy C2C plan.
//!
//! One MPI binary per invocation: the single test initializes MPI once and
//! drops every topology and array before the universe is released. Run it with
//! `mpiexec --oversubscribe -n {1,4,6} ... --test-threads=1`.
//!
//! Both plans compute the same route with the same local FFT library, so only
//! the accumulation order and the local plan internals can differ. The bound is
//! relative to the largest legacy magnitude of the compared pair, with a floor
//! of one: `1e-11` for `f64` and `2e-4` for `f32`. A round trip against the
//! original input uses the same bound relative to the input magnitude.

use std::sync::Arc;

use mpi::{datatype::Equivalence, topology::Communicator};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    AxisSelection, AxisTransform, C2cPlan, Complex, DistributedLayout, FftReal, MpiFftOptions,
    MpiFftPlan, MpiFftRunOptions, MpiFftWorkspace, TransposeMethod,
};
use tenferro_tensor::TensorScalar;

trait TestReal: FftReal + std::fmt::Debug {
    fn from_value(value: f64) -> Self;
    fn to_value(value: Self) -> f64;
    /// Relative bound for the unified-versus-legacy comparison.
    fn legacy_bound() -> f64;
    /// Relative bound for the inverse round trip against the input.
    fn round_trip_bound() -> f64;
}

impl TestReal for f32 {
    fn from_value(value: f64) -> Self {
        value as f32
    }

    fn to_value(value: Self) -> f64 {
        f64::from(value)
    }

    fn legacy_bound() -> f64 {
        2e-4
    }

    fn round_trip_bound() -> f64 {
        2e-3
    }
}

impl TestReal for f64 {
    fn from_value(value: f64) -> Self {
        value
    }

    fn to_value(value: Self) -> f64 {
        value
    }

    fn legacy_bound() -> f64 {
        1e-11
    }

    fn round_trip_bound() -> f64 {
        1e-10
    }
}

fn maximum<S: TestReal>(values: &[Complex<S>]) -> f64 {
    values.iter().fold(0.0f64, |maximum, value| {
        maximum.max(S::to_value(value.re).abs().max(S::to_value(value.im).abs()))
    })
}

/// Compares `actual` with `expected` under `bound * max(1, max|expected|)`.
fn compare<S: TestReal>(case: &str, actual: &[Complex<S>], expected: &[Complex<S>], bound: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{case}: local length mismatch"
    );
    let scale = maximum(expected).max(1.0);
    let tolerance = bound * scale;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let difference = (S::to_value(actual.re) - S::to_value(expected.re))
            .abs()
            .max((S::to_value(actual.im) - S::to_value(expected.im)).abs());
        assert!(
            difference <= tolerance,
            "{case}: element {index} differs by {difference:e} (tolerance {tolerance:e})"
        );
    }
}

/// A deterministic local dataset that is not symmetric under the route.
fn source_array<S: TestReal, const N: usize, const M: usize>(
    pencil: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
) -> PencilArray<Complex<S>, N, M> {
    let mut counter = 0u64;
    PencilArray::from_fn(pencil, extra.clone(), || {
        let index = counter;
        counter += 1;
        let re = ((index * 7 % 13) as f64) - 6.0;
        let im = ((index * 5 % 11) as f64) - 5.0;
        Complex::new(S::from_value(re), S::from_value(im))
    })
    .expect("local source allocation")
}

fn zero_array<S: TestReal, const N: usize, const M: usize>(
    pencil: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
) -> PencilArray<Complex<S>, N, M> {
    PencilArray::from_elem(
        pencil,
        extra.clone(),
        Complex::new(S::from_value(0.0), S::from_value(0.0)),
    )
    .expect("local array allocation")
}

/// Compares the unified plan against the legacy C2C plan for one configuration.
fn check_case<S: TestReal, const N: usize, const M: usize>(
    topology: &Arc<MpiTopology<M>>,
    shape: [usize; N],
    extra: &ExtraShape,
    selection: &[usize],
    method: TransposeMethod,
    permute_dims: bool,
) where
    Complex<S>: Equivalence + TensorScalar,
{
    let case = format!(
        "N={N} M={M} shape={shape:?} extra={:?} selection={selection:?} method={method:?} permute={permute_dims}",
        extra.dimensions()
    );
    let layout = DistributedLayout {
        transpose_method: method,
        permute_dims,
    };

    let legacy = C2cPlan::<S, N, M>::from_shape_with_selection_and_layout(
        Arc::clone(topology),
        shape,
        extra.clone(),
        AxisSelection::from_indices(selection).expect("valid selection"),
        layout,
    )
    .expect("legacy plan");

    let mut axes = [AxisTransform::None; N];
    for &axis in selection {
        axes[axis] = AxisTransform::Fft;
    }
    let input = Pencil::new_default(Arc::clone(topology), shape).expect("input pencil");
    let mut options = MpiFftOptions::default();
    options.layout = layout;
    let plan =
        MpiFftPlan::<Complex<S>, Complex<S>, N, M>::new(input, extra.clone(), axes, &options)
            .expect("unified plan");
    assert_eq!(plan.input_pencil().global_shape(), &shape);
    assert_eq!(
        plan.output_pencil().global_shape(),
        legacy.output_pencil().global_shape()
    );
    assert_eq!(plan.axes(), axes);

    let source = source_array::<S, N, M>(plan.input_pencil().clone(), extra);
    let legacy_source = source_array::<S, N, M>(legacy.input_pencil().clone(), extra);
    assert_eq!(
        source.as_slice(),
        legacy_source.as_slice(),
        "{case}: the two plans must see the same local input"
    );

    let mut workspace: MpiFftWorkspace<Complex<S>, N, M> =
        plan.allocate_workspace().expect("unified workspace");
    let mut legacy_workspace = legacy
        .allocate_out_of_place_workspace()
        .expect("legacy workspace");
    let run = MpiFftRunOptions::default();

    let mut transformed = zero_array::<S, N, M>(plan.output_pencil().clone(), extra);
    let mut legacy_transformed = zero_array::<S, N, M>(legacy.output_pencil().clone(), extra);
    plan.forward_into(&source, &mut transformed, &mut workspace, &run)
        .expect("unified forward");
    legacy
        .forward(
            &legacy_source,
            &mut legacy_transformed,
            &mut legacy_workspace,
        )
        .expect("legacy forward");
    compare::<S>(
        &format!("{case} forward"),
        transformed.as_slice(),
        legacy_transformed.as_slice(),
        S::legacy_bound(),
    );

    let mut restored = zero_array::<S, N, M>(plan.input_pencil().clone(), extra);
    let mut legacy_restored = zero_array::<S, N, M>(legacy.input_pencil().clone(), extra);
    plan.inverse_into(&transformed, &mut restored, &mut workspace, &run)
        .expect("unified inverse");
    legacy
        .inverse(
            &legacy_transformed,
            &mut legacy_restored,
            &mut legacy_workspace,
        )
        .expect("legacy inverse");
    compare::<S>(
        &format!("{case} inverse"),
        restored.as_slice(),
        legacy_restored.as_slice(),
        S::legacy_bound(),
    );
    compare::<S>(
        &format!("{case} inverse round trip"),
        restored.as_slice(),
        source.as_slice(),
        S::round_trip_bound(),
    );

    let mut back = zero_array::<S, N, M>(plan.input_pencil().clone(), extra);
    let mut legacy_back = zero_array::<S, N, M>(legacy.input_pencil().clone(), extra);
    plan.backward_into(&transformed, &mut back, &mut workspace, &run)
        .expect("unified backward");
    legacy
        .backward(&legacy_transformed, &mut legacy_back, &mut legacy_workspace)
        .expect("legacy backward");
    compare::<S>(
        &format!("{case} backward"),
        back.as_slice(),
        legacy_back.as_slice(),
        S::legacy_bound(),
    );

    // In place: the same forward and inverse inside the carriers.
    let mut carrier = plan.allocate_in_place().expect("unified carrier");
    let mut legacy_carrier = legacy.allocate_in_place().expect("legacy carrier");
    carrier
        .view_mut()
        .expect("carrier input view")
        .as_mut_slice()
        .copy_from_slice(source.as_slice());
    legacy_carrier
        .view_mut()
        .expect("legacy carrier input view")
        .as_mut_slice()
        .copy_from_slice(source.as_slice());
    let mut in_place_workspace = plan.allocate_workspace().expect("unified workspace");
    let mut legacy_in_place_workspace = legacy
        .allocate_in_place_workspace()
        .expect("legacy in-place workspace");
    plan.forward_in_place(&mut carrier, &mut in_place_workspace, &run)
        .expect("unified forward in place");
    legacy
        .forward_in_place(&mut legacy_carrier, &mut legacy_in_place_workspace)
        .expect("legacy forward in place");
    compare::<S>(
        &format!("{case} forward in place"),
        carrier.view().expect("output view").as_slice(),
        legacy_carrier
            .view()
            .expect("legacy output view")
            .as_slice(),
        S::legacy_bound(),
    );
    plan.inverse_in_place(&mut carrier, &mut in_place_workspace, &run)
        .expect("unified inverse in place");
    legacy
        .inverse_in_place(&mut legacy_carrier, &mut legacy_in_place_workspace)
        .expect("legacy inverse in place");
    compare::<S>(
        &format!("{case} inverse in place"),
        carrier.view().expect("input view").as_slice(),
        legacy_carrier.view().expect("legacy input view").as_slice(),
        S::legacy_bound(),
    );
    compare::<S>(
        &format!("{case} in place round trip"),
        carrier.view().expect("input view").as_slice(),
        source.as_slice(),
        S::round_trip_bound(),
    );
}

/// A decomposed extent that is a multiple of the rank count.
fn even_extent(ranks: usize) -> usize {
    ranks.max(2)
}

/// A decomposed extent that is odd and not a multiple of the rank count.
fn odd_extent(ranks: usize) -> usize {
    if ranks % 2 == 1 { ranks } else { ranks + 1 }
}

fn cases<S: TestReal>(world: &mpi::topology::SimpleCommunicator)
where
    Complex<S>: Equivalence + TensorScalar,
{
    let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
    let scalar = ExtraShape::scalar();
    let batches = ExtraShape::new(vec![2, 3]).expect("extra shape");
    let rank_nine = ExtraShape::new(vec![2, 2, 2, 2, 2, 2]).expect("rank-nine extra shape");
    let even = even_extent(ranks);
    let odd = odd_extent(ranks);

    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        let topology = MpiTopology::<1>::new(world, [ranks]).expect("one-dimensional grid");
        // Both selections, both memory layouts, even and odd extents, an
        // extent of one, and one- and two-dimensional extra shapes.
        check_case::<S, 2, 1>(&topology, [4, even], &scalar, &[0, 1], method, true);
        check_case::<S, 2, 1>(&topology, [4, odd], &scalar, &[0, 1], method, false);
        // Axis 1 is decomposed; selecting only axis 0 leaves no distributed
        // transition in the route.
        check_case::<S, 2, 1>(&topology, [5, even], &batches, &[0], method, false);
        check_case::<S, 2, 1>(&topology, [6, odd], &batches, &[0], method, true);
        // An extent of one on a transformed axis.
        check_case::<S, 2, 1>(&topology, [1, even], &batches, &[0, 1], method, true);
        // An empty selection is a validated no-op copy.
        check_case::<S, 2, 1>(&topology, [4, even], &scalar, &[], method, true);

        // Three spatial axes with one distributed transition.
        check_case::<S, 3, 1>(&topology, [3, 4, even], &scalar, &[0, 1, 2], method, true);
        // Logical rank nine: three spatial axes and six extra axes.
        check_case::<S, 3, 1>(
            &topology,
            [2, 3, odd],
            &rank_nine,
            &[0, 1, 2],
            method,
            false,
        );
    }

    // Two decomposed axes in a one-dimensional topology pair.
    let topology = MpiTopology::<2>::new(world, [ranks, 1]).expect("two-dimensional grid");
    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        check_case::<S, 4, 2>(
            &topology,
            [2, 3, even, 3],
            &scalar,
            &[0, 1, 2, 3],
            method,
            true,
        );
        check_case::<S, 4, 2>(
            &topology,
            [3, 2, even, 2],
            &batches,
            &[0, 2, 3],
            method,
            false,
        );
    }
}

/// Runs the unified-versus-legacy matrix, one MPI binary per invocation.
#[test]
fn distributed_unified_c2c_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        cases::<f64>(&world);
        cases::<f32>(&world);
    }
    drop(world);
    drop(universe);
}
