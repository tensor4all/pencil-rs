use crate::{
    ArrayError, PencilArray, PencilArrayView, PencilArrayViewMut,
    checked::{checked_product, try_array_vec},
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

/// Applies `f` to two views with identical spatial layouts and equal extra rank
/// (singleton extra dims broadcast, including `1 -> 0`). Visits extra indices
/// then spatial memory order using O(extra rank) metadata; validation errors
/// leave `output` unchanged, whereas callback panics may leave partial writes.
pub fn pointwise2_views<A, B, U, F, const N: usize, const M: usize>(
    left: PencilArrayView<'_, A, N, M>,
    right: PencilArrayView<'_, B, N, M>,
    mut output: PencilArrayViewMut<'_, U, N, M>,
    mut f: F,
) -> Result<(), PointwiseError>
where
    F: FnMut(&A, &B) -> U,
{
    let (out_pencil, out_dims) = (output.pencil(), output.extra_shape().dimensions());
    validate_two_inputs(&left, &right, out_pencil, out_dims)?;
    let (plan, ls) = OutputPlan::new(&left, out_pencil, out_dims)?;
    let rs = plan.input(out_pencil, &right)?;
    let (l, r, spatial) = (left.as_slice(), right.as_slice(), plan.spatial);
    run_fixed(
        &plan,
        [ls, rs],
        output.as_mut_slice(),
        |b| (&l[b[0]..b[0] + spatial], &r[b[1]..b[1] + spatial]),
        |out, &(l, r), k| *out = f(&l[k], &r[k]),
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
    let (out_pencil, out_dims) = (left_view.pencil(), left_view.extra_shape().dimensions());
    validate_two_inputs(&left_view, &right, out_pencil, out_dims)?;
    let (plan, _) = OutputPlan::new(&left_view, out_pencil, out_dims)?;
    let rs = plan.input(out_pencil, &right)?;
    let (r, spatial) = (right.as_slice(), plan.spatial);
    run_fixed(
        &plan,
        [rs],
        left.as_mut_slice(),
        |b| &r[b[0]..b[0] + spatial],
        |out, r, k| *out = f(out, &r[k]),
    );
    Ok(())
}

const INLINE_DIMS: usize = 8;
const INLINE_INPUTS: usize = 4;

#[derive(Debug)]
enum SmallVec<T, const N: usize> {
    Inline { data: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Default, const N: usize> Default for SmallVec<T, N> {
    fn default() -> Self {
        Self::Inline {
            data: std::array::from_fn(|_| T::default()),
            len: 0,
        }
    }
}

impl<T: Default, const N: usize> SmallVec<T, N> {
    fn with_capacity(capacity: usize) -> Result<Self, ArrayError> {
        if capacity <= N {
            Ok(Self::default())
        } else {
            Ok(Self::Heap(try_array_vec(capacity)?))
        }
    }

    fn zeroed(len: usize) -> Result<Self, ArrayError> {
        if len <= N {
            Ok(Self::Inline {
                data: std::array::from_fn(|_| T::default()),
                len,
            })
        } else {
            let mut out = try_array_vec(len)?;
            out.resize_with(len, T::default);
            Ok(Self::Heap(out))
        }
    }

    fn push(&mut self, value: T) {
        match self {
            Self::Inline { data, len } => {
                data[*len] = value;
                *len += 1;
            }
            Self::Heap(values) => values.push(value),
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(values) => values.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { data, len } => &mut data[..*len],
            Self::Heap(values) => values.as_mut_slice(),
        }
    }
}

type SmallDims = SmallVec<usize, INLINE_DIMS>;
type InputStrides = (SmallDims, SmallDims);
type SmallInputs = SmallVec<InputStrides, INLINE_INPUTS>;

fn strides(dims: &[usize]) -> Result<SmallDims, PointwiseError> {
    let mut out = SmallDims::zeroed(dims.len())?;
    match layout_kernel::write_strides(dims, out.as_mut_slice()) {
        Ok(()) => Ok(out),
        Err(LayoutKernelError::SizeOverflow) => Err(ArrayError::AllocationFailed {
            required: usize::MAX,
        }
        .into()),
        Err(_) => unreachable!("output slice matches dims.len()"),
    }
}

/// Validates both inputs before allocating plan metadata so shape errors win.
fn validate_two_inputs<A, B, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    output_pencil: &crate::Pencil<N, M>,
    output_dimensions: &[usize],
) -> Result<(), PointwiseError> {
    layout_kernel::two_input_error(
        left.pencil().same_layout(right.pencil()),
        left.pencil().same_layout(output_pencil),
        left.extra_shape().dimensions(),
        right.extra_shape().dimensions(),
        output_dimensions,
    )
    .map_err(pointwise_error)
}

/// Validates one input's layout and extra dimensions against the output's.
fn validate_input<A, const N: usize, const M: usize>(
    input: &PencilArrayView<'_, A, N, M>,
    output_pencil: &crate::Pencil<N, M>,
    output_dimensions: &[usize],
) -> Result<(), PointwiseError> {
    layout_kernel::input_error(
        input.pencil().same_layout(output_pencil),
        input.extra_shape().dimensions(),
        output_dimensions,
    )
    .map_err(pointwise_error)
}

fn pointwise_error(error: LayoutKernelError) -> PointwiseError {
    match error {
        LayoutKernelError::LayoutMismatch => PointwiseError::IncompatiblePencils,
        LayoutKernelError::RankMismatch { expected, actual } => {
            PointwiseError::ExtraRankMismatch { expected, actual }
        }
        LayoutKernelError::ExtentMismatch {
            axis,
            output,
            input,
        } => PointwiseError::ExtraExtentMismatch {
            axis,
            output,
            input,
        },
        _ => unreachable!("pointwise validation reports only layout, rank and extent errors"),
    }
}

#[inline]
fn broadcast_linear(
    out: usize,
    output_dims: &[usize],
    dims: &[usize],
    strides: &[usize],
    output_strides: &[usize],
) -> usize {
    layout_kernel::broadcast_linear_index(out, output_dims, dims, strides, output_strides)
        .unwrap_or_else(|_| {
            unreachable!(
                "validated broadcast plans have matching ranks, positive extents and in-range indices"
            )
        })
}

#[inline]
fn for_each_output_point<U, S, B>(
    plan: &OutputPlan,
    inputs: &[InputStrides],
    bases: &mut [usize],
    output: &mut [U],
    state: &mut S,
    mut prepare_block: impl FnMut(&mut S, &[usize]) -> B,
    mut visit: impl FnMut(&mut S, &mut U, &B, usize),
) {
    assert_eq!(bases.len(), inputs.len());
    assert_eq!(output.len(), plan.spatial * plan.extra_count);
    for (n, out_block) in output.chunks_exact_mut(plan.spatial).enumerate() {
        for ((dims, strides), base) in inputs.iter().zip(bases.iter_mut()) {
            *base = broadcast_linear(
                n,
                plan.dims.as_slice(),
                dims.as_slice(),
                strides.as_slice(),
                plan.strides.as_slice(),
            ) * plan.spatial;
        }
        let block = prepare_block(state, bases);
        for (k, slot) in out_block.iter_mut().enumerate() {
            visit(state, slot, &block, k);
        }
    }
}

/// Runs a validated fixed-arity plan: nothing on an empty spatial rank, otherwise every output
/// slot in storage order with the block `block` slices from the inputs at the block bases.
fn run_fixed<const K: usize, U, B>(
    plan: &OutputPlan,
    strides: [InputStrides; K],
    output: &mut [U],
    mut block: impl FnMut(&[usize]) -> B,
    mut visit: impl FnMut(&mut U, &B, usize),
) {
    if plan.spatial == 0 {
        return;
    }
    let mut bases = [0usize; K];
    for_each_output_point(
        plan,
        &strides,
        &mut bases,
        output,
        &mut (),
        |(), b| block(b),
        |(), out, b, k| visit(out, b, k),
    );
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

fn copy_dims(dims: &[usize]) -> Result<SmallDims, ArrayError> {
    let mut out = SmallDims::zeroed(dims.len())?;
    out.as_mut_slice().copy_from_slice(dims);
    Ok(out)
}

fn tag_input<T>(index: usize, res: Result<T, PointwiseError>) -> Result<T, MultiInputError> {
    res.map_err(|source| MultiInputError::Input { index, source })
}

/// Shared output dimensions and strides for a broadcast pointwise operation.
#[derive(Debug)]
struct OutputPlan {
    dims: SmallDims,
    strides: SmallDims,
    spatial: usize,
    extra_count: usize,
}

impl OutputPlan {
    /// Validates `first` before allocating output metadata so shape errors win.
    fn new<A, const N: usize, const M: usize>(
        first: &PencilArrayView<'_, A, N, M>,
        output_pencil: &crate::Pencil<N, M>,
        output_dimensions: &[usize],
    ) -> Result<(Self, InputStrides), PointwiseError> {
        validate_input(first, output_pencil, output_dimensions)?;
        let dims = copy_dims(output_dimensions)?;
        let first_dims = copy_dims(first.extra_shape().dimensions())?;
        let spatial = output_pencil.local_len();
        let extra_count = checked_product(dims.as_slice()).map_err(ArrayError::from)?;
        spatial
            .checked_mul(extra_count)
            .ok_or(ArrayError::AllocationFailed {
                required: usize::MAX,
            })?;
        // No element is visited for an empty extra shape, so the stride
        // products may overflow without affecting the operation.
        let (strides, first_strides) = if extra_count == 0 {
            (SmallDims::default(), SmallDims::default())
        } else {
            (strides(dims.as_slice())?, strides(first_dims.as_slice())?)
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

    /// Validates `input` against `self` and returns its broadcast strides.
    fn input<A, const N: usize, const M: usize>(
        &self,
        output_pencil: &crate::Pencil<N, M>,
        input: &PencilArrayView<'_, A, N, M>,
    ) -> Result<InputStrides, PointwiseError> {
        validate_input(input, output_pencil, self.dims.as_slice())?;
        let dims = copy_dims(input.extra_shape().dimensions())?;
        let strides = if self.extra_count == 0 {
            SmallDims::default()
        } else {
            strides(dims.as_slice())?
        };
        Ok((dims, strides))
    }
}

fn many_plan<A, U, const N: usize, const M: usize>(
    inputs: &[PencilArrayView<'_, A, N, M>],
    output: &PencilArrayViewMut<'_, U, N, M>,
) -> Result<(OutputPlan, SmallInputs), MultiInputError> {
    if inputs.is_empty() {
        return Err(MultiInputError::EmptyInputs);
    }
    let (plan, first_strides) = tag_input(
        0,
        OutputPlan::new(
            &inputs[0],
            output.pencil(),
            output.extra_shape().dimensions(),
        ),
    )?;
    let mut strides = SmallInputs::with_capacity(inputs.len())?;
    strides.push(first_strides);
    for (index, input) in inputs.iter().enumerate().skip(1) {
        strides.push(tag_input(index, plan.input(output.pencil(), input))?);
    }
    Ok((plan, strides))
}

fn owned_views<'a, A, const N: usize, const M: usize>(
    inputs: &'a [&'a PencilArray<A, N, M>],
) -> Result<Vec<PencilArrayView<'a, A, N, M>>, MultiInputError> {
    let mut views = try_array_vec(inputs.len())?;
    views.extend(inputs.iter().map(|input| input.view()));
    Ok(views)
}

fn for_each_many_fixed<const K: usize, A, U, const N: usize, const M: usize>(
    plan: &OutputPlan,
    strides: &[InputStrides],
    inputs: &[PencilArrayView<'_, A, N, M>; K],
    output: &mut [U],
    mut visit_point: impl FnMut(&mut U, &[&A; K]),
) {
    let spatial = plan.spatial;
    let slices: [&[A]; K] = std::array::from_fn(|i| inputs[i].as_slice());
    let mut bases = [0usize; K];
    for_each_output_point(
        plan,
        strides,
        &mut bases,
        output,
        &mut (),
        |(), b| std::array::from_fn::<&[A], K, _>(|i| &slices[i][b[i]..b[i] + spatial]),
        |(), out, blocks, k| {
            let refs: [&A; K] = std::array::from_fn(|i| &blocks[i][k]);
            visit_point(out, &refs);
        },
    );
}

fn apply_many_views<A, U, const N: usize, const M: usize>(
    inputs: &[PencilArrayView<'_, A, N, M>],
    mut output: PencilArrayViewMut<'_, U, N, M>,
    mut visit: impl FnMut(&mut U, &[&A]),
) -> Result<(), MultiInputError> {
    let (plan, input_strides) = many_plan(inputs, &output)?;
    if plan.spatial == 0 {
        return Ok(());
    }
    let (spatial, strides, os) = (
        plan.spatial,
        input_strides.as_slice(),
        output.as_mut_slice(),
    );
    macro_rules! try_fixed {
        ($($k:literal),+) => {
            $(if let Ok(arr) = <&[PencilArrayView<'_, A, N, M>; $k]>::try_from(inputs) {
                for_each_many_fixed(&plan, strides, arr, os, |out, refs| visit(out, refs));
                return Ok(());
            })+
        };
    }
    try_fixed!(1, 2, 3, 4);
    let blocks = try_array_vec(inputs.len())?;
    let refs = try_array_vec(inputs.len())?;
    let mut base_offsets = try_array_vec(inputs.len())?;
    base_offsets.resize(inputs.len(), 0);
    let mut state = (blocks, refs);
    for_each_output_point(
        &plan,
        strides,
        &mut base_offsets,
        os,
        &mut state,
        |(blocks, refs), bases| {
            blocks.clear();
            refs.clear();
            for (input, &base) in inputs.iter().zip(bases) {
                let slice = &input.as_slice()[base..base + spatial];
                blocks.push(slice);
                refs.push(&slice[0]);
            }
        },
        |(blocks, refs), out, &(), k| {
            for (slot, slice) in refs.iter_mut().zip(blocks.iter()) {
                *slot = &slice[k];
            }
            visit(out, refs);
        },
    );
    Ok(())
}

/// Applies `f` across a non-empty homogeneous view slice (singleton extra dims
/// broadcast). Validation completes before callbacks run; panics may leave
/// partial writes in storage order (extra indices, then spatial memory order).
pub fn pointwise_many_views<A, U, F, const N: usize, const M: usize>(
    inputs: &[PencilArrayView<'_, A, N, M>],
    output: PencilArrayViewMut<'_, U, N, M>,
    mut f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&[&A]) -> U,
{
    apply_many_views(inputs, output, |out, refs| *out = f(refs))
}

/// Owned-array wrapper for [`pointwise_many_views`].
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

/// In-place counterpart of [`pointwise_many_views`] updating `left` in storage order.
pub fn pointwise_many_in_place_views<A, F, const N: usize, const M: usize>(
    left: PencilArrayViewMut<'_, A, N, M>,
    inputs: &[PencilArrayView<'_, A, N, M>],
    mut f: F,
) -> Result<(), MultiInputError>
where
    F: FnMut(&A, &[&A]) -> A,
{
    apply_many_views(inputs, left, |out, refs| *out = f(out, refs))
}

/// Owned-array wrapper for [`pointwise_many_in_place_views`].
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
    let (out_pencil, out_dims) = (output.pencil(), output.extra_shape().dimensions());
    let (plan, sa) = tag_input(0, OutputPlan::new(&a, out_pencil, out_dims))?;
    let sb = tag_input(1, plan.input(out_pencil, &b))?;
    let sc = tag_input(2, plan.input(out_pencil, &c))?;
    let (x, y, z, spatial) = (a.as_slice(), b.as_slice(), c.as_slice(), plan.spatial);
    run_fixed(
        &plan,
        [sa, sb, sc],
        output.as_mut_slice(),
        |o| {
            (
                &x[o[0]..o[0] + spatial],
                &y[o[1]..o[1] + spatial],
                &z[o[2]..o[2] + spatial],
            )
        },
        |out, &(x, y, z), k| *out = f(&x[k], &y[k], &z[k]),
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
    let (plan, sb) = tag_input(
        1,
        OutputPlan::new(&b, left.pencil(), left.extra_shape().dimensions()),
    )?;
    let sc = tag_input(2, plan.input(left.pencil(), &c))?;
    let (y, z, spatial) = (b.as_slice(), c.as_slice(), plan.spatial);
    run_fixed(
        &plan,
        [sb, sc],
        left.as_mut_slice(),
        |o| (&y[o[0]..o[0] + spatial], &z[o[1]..o[1] + spatial]),
        |out, &(y, z), k| *out = f(out, &y[k], &z[k]),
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

#[cfg(test)]
#[path = "tests/pointwise.rs"]
mod tests;
