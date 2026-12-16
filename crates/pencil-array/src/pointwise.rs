use crate::{
    ArrayError, PencilArray, PencilArrayView, PencilArrayViewMut,
    checked::checked_product,
    layout_kernel::{self, LayoutKernelError},
};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
/// Validation errors for checked column-major pointwise operations.
pub enum PointwiseError {
    /// Spatial layouts differ.
    #[error("pointwise arrays must have identical spatial layouts")]
    IncompatiblePencils,
    /// Extra ranks differ.
    #[error("pointwise extra rank mismatch: expected {expected}, got {actual}")]
    ExtraRankMismatch {
        /// Expected rank.
        expected: usize,
        /// Actual rank.
        actual: usize,
    },
    /// An input extent is neither output extent nor singleton.
    #[error("pointwise extra extent mismatch at axis {axis}: output {output}, input {input}")]
    ExtraExtentMismatch {
        /// Axis.
        axis: usize,
        /// Output extent.
        output: usize,
        /// Input extent.
        input: usize,
    },
    /// A checked storage calculation failed.
    #[error(transparent)]
    Array(#[from] ArrayError),
}

/// Applies `f` to two views with identical spatial layouts and equal extra rank.
/// Extra dimensions broadcast from extent one (including one to zero).
/// Scalar operands can be captured by `f`. Uses O(extra rank) metadata, no input
/// clones or full-sized temporary. Visits extra indices then spatial memory order.
/// Validation errors leave output unchanged; callback panics may partially write.
pub fn pointwise2_views<A, B, U, F, const N: usize, const M: usize>(
    left: PencilArrayView<'_, A, N, M>,
    right: PencilArrayView<'_, B, N, M>,
    mut output: PencilArrayViewMut<'_, U, N, M>,
    mut f: F,
) -> Result<(), PointwiseError>
where
    F: FnMut(&A, &B) -> U,
{
    validate_two_inputs(
        &left,
        &right,
        output.pencil(),
        output.extra_shape().dimensions(),
    )?;
    let (plan, left_strides) =
        OutputPlan::new(&left, output.pencil(), output.extra_shape().dimensions())?;
    let right_strides = plan.input(output.pencil(), &right)?;
    if plan.spatial == 0 {
        return Ok(());
    }
    let ls = left.as_slice();
    let rs = right.as_slice();
    let os = output.as_mut_slice();
    for_each_output_point(
        &plan,
        &[left_strides, right_strides],
        &mut [0; 2],
        |i, k, bases| os[i] = f(&ls[bases[0] + k], &rs[bases[1] + k]),
    );
    Ok(())
}

/// Applies `f` to two arrays, writing the output array.
pub fn pointwise2<A, B, U, F, const N: usize, const M: usize>(
    left: &PencilArray<A, N, M>,
    right: &PencilArray<B, N, M>,
    output: &mut PencilArray<U, N, M>,
    f: F,
) -> Result<(), PointwiseError>
where
    F: FnMut(&A, &B) -> U,
{
    pointwise2_views(left.view(), right.view(), output.view_mut(), f)
}

/// Applies `f` in place without cloning the left input.
pub fn pointwise2_in_place<A, B, F, const N: usize, const M: usize>(
    left: &mut PencilArray<A, N, M>,
    right: &PencilArray<B, N, M>,
    f: F,
) -> Result<(), PointwiseError>
where
    F: FnMut(&A, &B) -> A,
{
    pointwise2_in_place_views(left.view_mut(), right.view(), f)
}

/// In-place borrowed-view counterpart of [`pointwise2_in_place`].
/// Only the right extras may expand; validation completes before any callback.
pub fn pointwise2_in_place_views<A, B, F, const N: usize, const M: usize>(
    mut left: PencilArrayViewMut<'_, A, N, M>,
    right: PencilArrayView<'_, B, N, M>,
    mut f: F,
) -> Result<(), PointwiseError>
where
    F: FnMut(&A, &B) -> A,
{
    let left_view = left.as_view();
    validate_two_inputs(
        &left_view,
        &right,
        left.pencil(),
        left.extra_shape().dimensions(),
    )?;
    let (plan, _) = OutputPlan::new(&left_view, left.pencil(), left.extra_shape().dimensions())?;
    let right_strides = plan.input(left.pencil(), &right)?;
    if plan.spatial == 0 {
        return Ok(());
    }
    let rs = right.as_slice();
    let os = left.as_mut_slice();
    for_each_output_point(&plan, &[right_strides], &mut [0], |i, k, bases| {
        os[i] = f(&os[i], &rs[bases[0] + k]);
    });
    Ok(())
}
fn try_vec<T>(len: usize) -> Result<Vec<T>, ArrayError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| ArrayError::AllocationFailed { required: len })?;
    Ok(out)
}

fn strides(dims: &[usize]) -> Result<Vec<usize>, PointwiseError> {
    let mut out = try_vec(dims.len())?;
    out.resize(dims.len(), 0);
    match layout_kernel::write_strides(dims, &mut out) {
        Ok(()) => Ok(out),
        Err(LayoutKernelError::SizeOverflow) => Err(ArrayError::AllocationFailed {
            required: usize::MAX,
        }
        .into()),
        Err(_) => unreachable!("out was resized to dims.len()"),
    }
}

/// Repeats the two-input checks in their historical order so shape errors keep
/// priority over the plan's allocations. `OutputPlan` then reuses the same
/// validation helpers while preparing the broadcast metadata.
fn validate_two_inputs<A, B, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    output_pencil: &crate::Pencil<N, M>,
    output_dimensions: &[usize],
) -> Result<(), PointwiseError> {
    if !left.pencil().same_layout(right.pencil()) || !left.pencil().same_layout(output_pencil) {
        return Err(PointwiseError::IncompatiblePencils);
    }
    for dimensions in [
        left.extra_shape().dimensions(),
        right.extra_shape().dimensions(),
    ] {
        validate_extents(dimensions, output_dimensions)?;
    }
    Ok(())
}

/// Validates one input's extra dimensions against the output dimensions.
fn validate_extents(input: &[usize], output: &[usize]) -> Result<(), PointwiseError> {
    match layout_kernel::validate_extents(input, output) {
        Ok(()) => Ok(()),
        Err(LayoutKernelError::RankMismatch { expected, actual }) => {
            Err(PointwiseError::ExtraRankMismatch { expected, actual })
        }
        Err(LayoutKernelError::ExtentMismatch {
            axis,
            output,
            input,
        }) => Err(PointwiseError::ExtraExtentMismatch {
            axis,
            output,
            input,
        }),
        Err(_) => unreachable!("validate_extents reports only rank and extent errors"),
    }
}

fn broadcast_linear(
    out: usize,
    output_dims: &[usize],
    dims: &[usize],
    strides: &[usize],
    output_strides: &[usize],
) -> usize {
    let Ok(index) =
        layout_kernel::broadcast_linear_index(out, output_dims, dims, strides, output_strides)
    else {
        unreachable!(
            "validated broadcast plans have matching ranks, positive extents and in-range indices"
        )
    };
    index
}

fn for_each_output_point(
    plan: &OutputPlan,
    inputs: &[InputStrides],
    bases: &mut [usize],
    mut visit: impl FnMut(usize, usize, &[usize]),
) {
    assert_eq!(bases.len(), inputs.len());
    for n in 0..plan.extra_count {
        for ((dims, strides), base) in inputs.iter().zip(bases.iter_mut()) {
            *base = broadcast_linear(n, &plan.dims, dims, strides, &plan.strides) * plan.spatial;
        }
        for k in 0..plan.spatial {
            visit(n * plan.spatial + k, k, bases);
        }
    }
}

/// Validation errors for three-input and runtime-sized pointwise operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MultiInputError {
    /// A many-input operation needs at least one input.
    #[error("pointwise many operations require at least one input")]
    EmptyInputs,
    /// One input failed the ordinary pointwise shape checks.
    #[error("pointwise input {index}: {source}")]
    Input {
        /// Zero-based input position.
        index: usize,
        /// The input's validation failure.
        source: PointwiseError,
    },
    /// A checked temporary allocation failed.
    #[error(transparent)]
    Array(#[from] ArrayError),
}

fn copy_dims(dims: &[usize]) -> Result<Vec<usize>, ArrayError> {
    let mut out = try_vec(dims.len())?;
    out.extend_from_slice(dims);
    Ok(out)
}

type InputStrides = (Vec<usize>, Vec<usize>);

/// The output side of a broadcast pointwise operation.
///
/// Every input shares the output dimensions and strides, so multi-input
/// operations prepare them once; [`Self::input`] then only validates one input
/// and returns its broadcast mapping.
#[derive(Debug)]
struct OutputPlan {
    dims: Vec<usize>,
    strides: Vec<usize>,
    spatial: usize,
    extra_count: usize,
}

impl OutputPlan {
    /// Validates `first` before allocating the shared output metadata, so its
    /// validation error keeps priority over an allocation failure. Returns the
    /// prepared output side together with the first input's broadcast mapping.
    fn new<A, const N: usize, const M: usize>(
        first: &PencilArrayView<'_, A, N, M>,
        output_pencil: &crate::Pencil<N, M>,
        output_dimensions: &[usize],
    ) -> Result<(Self, InputStrides), PointwiseError> {
        if !first.pencil().same_layout(output_pencil) {
            return Err(PointwiseError::IncompatiblePencils);
        }
        validate_extents(first.extra_shape().dimensions(), output_dimensions)?;
        let dims = copy_dims(output_dimensions)?;
        let first_dims = copy_dims(first.extra_shape().dimensions())?;
        let spatial = output_pencil.local_len();
        let extra_count = checked_product(&dims).map_err(ArrayError::from)?;
        spatial
            .checked_mul(extra_count)
            .ok_or(ArrayError::AllocationFailed {
                required: usize::MAX,
            })?;
        // No element is visited for an empty extra shape, so the stride
        // products may overflow without affecting the operation.
        let (strides, first_strides) = if extra_count == 0 {
            (Vec::new(), Vec::new())
        } else {
            (strides(&dims)?, strides(&first_dims)?)
        };
        Ok((
            Self {
                dims,
                strides,
                spatial,
                extra_count,
            },
            (first_dims, first_strides),
        ))
    }

    /// Validates one input against the prepared output side and returns its
    /// broadcast dimensions and strides.
    fn input<A, const N: usize, const M: usize>(
        &self,
        output_pencil: &crate::Pencil<N, M>,
        input: &PencilArrayView<'_, A, N, M>,
    ) -> Result<InputStrides, PointwiseError> {
        if !input.pencil().same_layout(output_pencil) {
            return Err(PointwiseError::IncompatiblePencils);
        }
        let dimensions = input.extra_shape().dimensions();
        validate_extents(dimensions, &self.dims)?;
        let dims = copy_dims(dimensions)?;
        let strides = if self.extra_count == 0 {
            Vec::new()
        } else {
            strides(&dims)?
        };
        Ok((dims, strides))
    }
}

fn many_plan<A, U, const N: usize, const M: usize>(
    inputs: &[PencilArrayView<'_, A, N, M>],
    output: &PencilArrayViewMut<'_, U, N, M>,
) -> Result<(OutputPlan, Vec<InputStrides>), MultiInputError> {
    if inputs.is_empty() {
        return Err(MultiInputError::EmptyInputs);
    }
    let (plan, first_strides) = OutputPlan::new(
        &inputs[0],
        output.pencil(),
        output.extra_shape().dimensions(),
    )
    .map_err(|source| MultiInputError::Input { index: 0, source })?;
    let mut strides = try_vec(inputs.len())?;
    strides.push(first_strides);
    for (index, input) in inputs.iter().enumerate().skip(1) {
        strides.push(
            plan.input(output.pencil(), input)
                .map_err(|source| MultiInputError::Input { index, source })?,
        );
    }
    Ok((plan, strides))
}

fn owned_views<'a, A, const N: usize, const M: usize>(
    inputs: &'a [&'a PencilArray<A, N, M>],
) -> Result<Vec<PencilArrayView<'a, A, N, M>>, MultiInputError> {
    let mut views = try_vec(inputs.len())?;
    views.extend(inputs.iter().map(|input| input.view()));
    Ok(views)
}

fn many_scratch<'a, A, const N: usize, const M: usize>(
    inputs: &'a [PencilArrayView<'_, A, N, M>],
) -> Result<(Vec<&'a A>, Vec<usize>), MultiInputError> {
    let refs = try_vec(inputs.len())?;
    let mut base_offsets = try_vec(inputs.len())?;
    base_offsets.resize(inputs.len(), 0);
    Ok((refs, base_offsets))
}

fn fill_refs<'a, A, const N: usize, const M: usize>(
    refs: &mut Vec<&'a A>,
    inputs: &'a [PencilArrayView<'_, A, N, M>],
    bases: &[usize],
    k: usize,
) {
    refs.clear();
    for (input, offset) in inputs.iter().zip(bases) {
        refs.push(&input.as_slice()[offset + k]);
    }
}

/// Applies a closure to each point of a non-empty homogeneous input slice.
/// Inputs may broadcast singleton extra dimensions; the output is caller-provided.
/// All validation completes before callbacks run, so validation errors leave
/// output unchanged. Callback panics may leave partial writes in physical
/// storage order: extra indices first, then spatial memory order.
pub fn pointwise_many_views<A, U, F, const N: usize, const M: usize>(
    inputs: &[PencilArrayView<'_, A, N, M>],
    mut output: PencilArrayViewMut<'_, U, N, M>,
    mut f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&[&A]) -> U,
{
    let (plan, input_strides) = many_plan(inputs, &output)?;
    if plan.spatial == 0 {
        return Ok(());
    }
    let (mut refs, mut base_offsets) = many_scratch(inputs)?;
    let os = output.as_mut_slice();
    for_each_output_point(&plan, &input_strides, &mut base_offsets, |i, k, bases| {
        fill_refs(&mut refs, inputs, bases, k);
        os[i] = f(&refs);
    });
    Ok(())
}

/// Owned-array convenience wrapper for [`pointwise_many_views`].
/// Validation is atomic; callback panics may leave partial writes in physical
/// storage order.
pub fn pointwise_many<A, U, F, const N: usize, const M: usize>(
    inputs: &[&PencilArray<A, N, M>],
    output: &mut PencilArray<U, N, M>,
    f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&[&A]) -> U,
{
    let views = owned_views(inputs)?;
    pointwise_many_views(&views, output.view_mut(), f)
}

/// In-place many-input pointwise operation. The first input is the destination.
/// All validation completes before callbacks run. Callback panics may leave
/// partial writes in physical storage order: extra indices first, then spatial
/// memory order.
pub fn pointwise_many_in_place_views<A, F, const N: usize, const M: usize>(
    mut left: PencilArrayViewMut<'_, A, N, M>,
    inputs: &[PencilArrayView<'_, A, N, M>],
    mut f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&A, &[&A]) -> A,
{
    let (plan, input_strides) = many_plan(inputs, &left)?;
    if plan.spatial == 0 {
        return Ok(());
    }
    let (mut refs, mut base_offsets) = many_scratch(inputs)?;
    let os = left.as_mut_slice();
    for_each_output_point(&plan, &input_strides, &mut base_offsets, |i, k, bases| {
        fill_refs(&mut refs, inputs, bases, k);
        os[i] = f(&os[i], &refs);
    });
    Ok(())
}

/// Owned-array convenience wrapper for [`pointwise_many_in_place_views`].
/// Validation is atomic; callback panics may leave partial writes in physical
/// storage order.
pub fn pointwise_many_in_place<A, F, const N: usize, const M: usize>(
    left: &mut PencilArray<A, N, M>,
    inputs: &[&PencilArray<A, N, M>],
    f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&A, &[&A]) -> A,
{
    let views = owned_views(inputs)?;
    pointwise_many_in_place_views(left.view_mut(), &views, f)
}

/// Three-input heterogeneous pointwise operation writing a supplied output.
pub fn pointwise3_views<A, B, C, U, F, const N: usize, const M: usize>(
    a: PencilArrayView<'_, A, N, M>,
    b: PencilArrayView<'_, B, N, M>,
    c: PencilArrayView<'_, C, N, M>,
    mut output: PencilArrayViewMut<'_, U, N, M>,
    mut f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&A, &B, &C) -> U,
{
    let (plan, a_strides) = OutputPlan::new(&a, output.pencil(), output.extra_shape().dimensions())
        .map_err(|source| MultiInputError::Input { index: 0, source })?;
    let b_strides = plan
        .input(output.pencil(), &b)
        .map_err(|source| MultiInputError::Input { index: 1, source })?;
    let c_strides = plan
        .input(output.pencil(), &c)
        .map_err(|source| MultiInputError::Input { index: 2, source })?;
    if plan.spatial == 0 {
        return Ok(());
    }
    let (as_, bs_, cs_, os) = (
        a.as_slice(),
        b.as_slice(),
        c.as_slice(),
        output.as_mut_slice(),
    );
    for_each_output_point(
        &plan,
        &[a_strides, b_strides, c_strides],
        &mut [0; 3],
        |i, k, bases| os[i] = f(&as_[bases[0] + k], &bs_[bases[1] + k], &cs_[bases[2] + k]),
    );
    Ok(())
}

/// Owned-array convenience wrapper for [`pointwise3_views`].
pub fn pointwise3<A, B, C, U, F, const N: usize, const M: usize>(
    a: &PencilArray<A, N, M>,
    b: &PencilArray<B, N, M>,
    c: &PencilArray<C, N, M>,
    out: &mut PencilArray<U, N, M>,
    f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&A, &B, &C) -> U,
{
    pointwise3_views(a.view(), b.view(), c.view(), out.view_mut(), f)
}

/// Three-input in-place operation; `left` is also the first callback argument.
pub fn pointwise3_in_place_views<A, B, C, F, const N: usize, const M: usize>(
    mut left: PencilArrayViewMut<'_, A, N, M>,
    b: PencilArrayView<'_, B, N, M>,
    c: PencilArrayView<'_, C, N, M>,
    mut f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&A, &B, &C) -> A,
{
    let (plan, b_strides) = OutputPlan::new(&b, left.pencil(), left.extra_shape().dimensions())
        .map_err(|source| MultiInputError::Input { index: 1, source })?;
    let c_strides = plan
        .input(left.pencil(), &c)
        .map_err(|source| MultiInputError::Input { index: 2, source })?;
    if plan.spatial == 0 {
        return Ok(());
    }
    let bs = b.as_slice();
    let cs = c.as_slice();
    let os = left.as_mut_slice();
    for_each_output_point(
        &plan,
        &[b_strides, c_strides],
        &mut [0; 2],
        |i, k, bases| {
            os[i] = f(&os[i], &bs[bases[0] + k], &cs[bases[1] + k]);
        },
    );
    Ok(())
}

/// Owned-array convenience wrapper for [`pointwise3_in_place_views`].
pub fn pointwise3_in_place<A, B, C, F, const N: usize, const M: usize>(
    a: &mut PencilArray<A, N, M>,
    b: &PencilArray<B, N, M>,
    c: &PencilArray<C, N, M>,
    f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&A, &B, &C) -> A,
{
    pointwise3_in_place_views(a.view_mut(), b.view(), c.view(), f)
}
