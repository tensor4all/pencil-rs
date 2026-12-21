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
    let spatial = plan.spatial;
    let ls = left.as_slice();
    let rs = right.as_slice();
    let os = output.as_mut_slice();
    for_each_output_point(
        &plan,
        &[left_strides, right_strides],
        &mut [0; 2],
        os,
        &mut (),
        |(), bases| {
            (
                &ls[bases[0]..bases[0] + spatial],
                &rs[bases[1]..bases[1] + spatial],
            )
        },
        |(), out, &(l, r), k| *out = f(&l[k], &r[k]),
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
    let spatial = plan.spatial;
    let rs = right.as_slice();
    let os = left.as_mut_slice();
    for_each_output_point(
        &plan,
        &[right_strides],
        &mut [0],
        os,
        &mut (),
        |(), bases| &rs[bases[0]..bases[0] + spatial],
        |(), out, r, k| *out = f(out, &r[k]),
    );
    Ok(())
}

const INLINE_DIMS: usize = 8;

/// Extra dimensions or strides stored inline for common ranks and spilled to
/// the heap for higher ranks, avoiding per-call allocations on the hot path.
#[derive(Debug)]
enum SmallDims {
    Inline {
        data: [usize; INLINE_DIMS],
        len: usize,
    },
    Heap(Vec<usize>),
}

impl SmallDims {
    fn empty() -> Self {
        Self::Inline {
            data: [0; INLINE_DIMS],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(values) => values.as_slice(),
        }
    }
}

fn try_vec<T>(len: usize) -> Result<Vec<T>, ArrayError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| ArrayError::AllocationFailed { required: len })?;
    Ok(out)
}

fn strides(dims: &[usize]) -> Result<SmallDims, PointwiseError> {
    let map_err = |error| match error {
        LayoutKernelError::SizeOverflow => PointwiseError::from(ArrayError::AllocationFailed {
            required: usize::MAX,
        }),
        _ => unreachable!("output slice matches dims.len()"),
    };
    if dims.len() <= INLINE_DIMS {
        let mut data = [0usize; INLINE_DIMS];
        layout_kernel::write_strides(dims, &mut data[..dims.len()]).map_err(map_err)?;
        return Ok(SmallDims::Inline {
            data,
            len: dims.len(),
        });
    }
    let mut out = try_vec(dims.len())?;
    out.resize(dims.len(), 0);
    layout_kernel::write_strides(dims, &mut out).map_err(map_err)?;
    Ok(SmallDims::Heap(out))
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
        // Keep the explicit spatial range loop pinned by array_refactor_contracts.
        #[allow(clippy::needless_range_loop)]
        for k in 0..plan.spatial {
            visit(state, &mut out_block[k], &block, k);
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

fn copy_dims(dims: &[usize]) -> Result<SmallDims, ArrayError> {
    if dims.len() <= INLINE_DIMS {
        let mut data = [0usize; INLINE_DIMS];
        data[..dims.len()].copy_from_slice(dims);
        return Ok(SmallDims::Inline {
            data,
            len: dims.len(),
        });
    }
    let mut out = try_vec(dims.len())?;
    out.extend_from_slice(dims);
    Ok(SmallDims::Heap(out))
}

type InputStrides = (SmallDims, SmallDims);

const INLINE_INPUTS: usize = 4;

/// Small inline list for common `pointwise_many` input counts, falling back to
/// `Vec` for larger input slices. Transient stack-only value, never stored in
/// collections.
#[allow(clippy::large_enum_variant)]
enum SmallInputs {
    Inline {
        data: [InputStrides; INLINE_INPUTS],
        len: usize,
    },
    Heap(Vec<InputStrides>),
}

impl SmallInputs {
    fn new(capacity: usize) -> Result<Self, ArrayError> {
        if capacity <= INLINE_INPUTS {
            Ok(Self::Inline {
                data: std::array::from_fn(|_| (SmallDims::empty(), SmallDims::empty())),
                len: 0,
            })
        } else {
            Ok(Self::Heap(try_vec(capacity)?))
        }
    }

    fn push(&mut self, value: InputStrides) {
        match self {
            Self::Inline { data, len } => {
                data[*len] = value;
                *len += 1;
            }
            Self::Heap(values) => values.push(value),
        }
    }

    fn as_slice(&self) -> &[InputStrides] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(values) => values.as_slice(),
        }
    }
}

/// The output side of a broadcast pointwise operation.
///
/// Every input shares the output dimensions and strides, so multi-input
/// operations prepare them once; [`Self::input`] then only validates one input
/// and returns its broadcast mapping.
#[derive(Debug)]
struct OutputPlan {
    dims: SmallDims,
    strides: SmallDims,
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
        let extra_count = checked_product(dims.as_slice()).map_err(ArrayError::from)?;
        spatial
            .checked_mul(extra_count)
            .ok_or(ArrayError::AllocationFailed {
                required: usize::MAX,
            })?;
        // No element is visited for an empty extra shape, so the stride
        // products may overflow without affecting the operation.
        let (strides, first_strides) = if extra_count == 0 {
            (SmallDims::empty(), SmallDims::empty())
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
        validate_extents(dimensions, self.dims.as_slice())?;
        let dims = copy_dims(dimensions)?;
        let strides = if self.extra_count == 0 {
            SmallDims::empty()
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
    let (plan, first_strides) = OutputPlan::new(
        &inputs[0],
        output.pencil(),
        output.extra_shape().dimensions(),
    )
    .map_err(|source| MultiInputError::Input { index: 0, source })?;
    let mut strides = SmallInputs::new(inputs.len())?;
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

struct ManyScratch<'a, A> {
    blocks: Vec<&'a [A]>,
    refs: Vec<&'a A>,
    base_offsets: Vec<usize>,
}

fn many_scratch<'a, A, const N: usize, const M: usize>(
    inputs: &'a [PencilArrayView<'_, A, N, M>],
) -> Result<ManyScratch<'a, A>, MultiInputError> {
    let blocks = try_vec(inputs.len())?;
    let refs = try_vec(inputs.len())?;
    let mut base_offsets = try_vec(inputs.len())?;
    base_offsets.resize(inputs.len(), 0);
    Ok(ManyScratch {
        blocks,
        refs,
        base_offsets,
    })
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
    let spatial = plan.spatial;
    let strides = input_strides.as_slice();
    let os = output.as_mut_slice();
    match inputs {
        [i0] => {
            let s0 = i0.as_slice();
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 1],
                os,
                &mut (),
                |(), b| &s0[b[0]..b[0] + spatial],
                |(), out, b0, k| *out = f(&[&b0[k]]),
            );
        }
        [i0, i1] => {
            let (s0, s1) = (i0.as_slice(), i1.as_slice());
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 2],
                os,
                &mut (),
                |(), b| (&s0[b[0]..b[0] + spatial], &s1[b[1]..b[1] + spatial]),
                |(), out, &(b0, b1), k| *out = f(&[&b0[k], &b1[k]]),
            );
        }
        [i0, i1, i2] => {
            let (s0, s1, s2) = (i0.as_slice(), i1.as_slice(), i2.as_slice());
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 3],
                os,
                &mut (),
                |(), b| {
                    (
                        &s0[b[0]..b[0] + spatial],
                        &s1[b[1]..b[1] + spatial],
                        &s2[b[2]..b[2] + spatial],
                    )
                },
                |(), out, &(b0, b1, b2), k| *out = f(&[&b0[k], &b1[k], &b2[k]]),
            );
        }
        [i0, i1, i2, i3] => {
            let (s0, s1, s2, s3) = (i0.as_slice(), i1.as_slice(), i2.as_slice(), i3.as_slice());
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 4],
                os,
                &mut (),
                |(), b| {
                    (
                        &s0[b[0]..b[0] + spatial],
                        &s1[b[1]..b[1] + spatial],
                        &s2[b[2]..b[2] + spatial],
                        &s3[b[3]..b[3] + spatial],
                    )
                },
                |(), out, &(b0, b1, b2, b3), k| *out = f(&[&b0[k], &b1[k], &b2[k], &b3[k]]),
            );
        }
        _ => {
            let mut scratch = many_scratch(inputs)?;
            let mut state = (scratch.blocks, scratch.refs);
            for_each_output_point(
                &plan,
                strides,
                &mut scratch.base_offsets,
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
                    *out = f(refs);
                },
            );
        }
    }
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
    let spatial = plan.spatial;
    let strides = input_strides.as_slice();
    let os = left.as_mut_slice();
    match inputs {
        [i0] => {
            let s0 = i0.as_slice();
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 1],
                os,
                &mut (),
                |(), b| &s0[b[0]..b[0] + spatial],
                |(), out, b0, k| *out = f(out, &[&b0[k]]),
            );
        }
        [i0, i1] => {
            let (s0, s1) = (i0.as_slice(), i1.as_slice());
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 2],
                os,
                &mut (),
                |(), b| (&s0[b[0]..b[0] + spatial], &s1[b[1]..b[1] + spatial]),
                |(), out, &(b0, b1), k| *out = f(out, &[&b0[k], &b1[k]]),
            );
        }
        [i0, i1, i2] => {
            let (s0, s1, s2) = (i0.as_slice(), i1.as_slice(), i2.as_slice());
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 3],
                os,
                &mut (),
                |(), b| {
                    (
                        &s0[b[0]..b[0] + spatial],
                        &s1[b[1]..b[1] + spatial],
                        &s2[b[2]..b[2] + spatial],
                    )
                },
                |(), out, &(b0, b1, b2), k| *out = f(out, &[&b0[k], &b1[k], &b2[k]]),
            );
        }
        [i0, i1, i2, i3] => {
            let (s0, s1, s2, s3) = (i0.as_slice(), i1.as_slice(), i2.as_slice(), i3.as_slice());
            for_each_output_point(
                &plan,
                strides,
                &mut [0; 4],
                os,
                &mut (),
                |(), b| {
                    (
                        &s0[b[0]..b[0] + spatial],
                        &s1[b[1]..b[1] + spatial],
                        &s2[b[2]..b[2] + spatial],
                        &s3[b[3]..b[3] + spatial],
                    )
                },
                |(), out, &(b0, b1, b2, b3), k| *out = f(out, &[&b0[k], &b1[k], &b2[k], &b3[k]]),
            );
        }
        _ => {
            let mut scratch = many_scratch(inputs)?;
            let mut state = (scratch.blocks, scratch.refs);
            for_each_output_point(
                &plan,
                strides,
                &mut scratch.base_offsets,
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
                    *out = f(out, refs);
                },
            );
        }
    }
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
    let spatial = plan.spatial;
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
        os,
        &mut (),
        |(), b| {
            (
                &as_[b[0]..b[0] + spatial],
                &bs_[b[1]..b[1] + spatial],
                &cs_[b[2]..b[2] + spatial],
            )
        },
        |(), out, &(a, b, c), k| *out = f(&a[k], &b[k], &c[k]),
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
    let spatial = plan.spatial;
    let bs = b.as_slice();
    let cs = c.as_slice();
    let os = left.as_mut_slice();
    for_each_output_point(
        &plan,
        &[b_strides, c_strides],
        &mut [0; 2],
        os,
        &mut (),
        |(), b| (&bs[b[0]..b[0] + spatial], &cs[b[1]..b[1] + spatial]),
        |(), out, &(b, c), k| *out = f(out, &b[k], &c[k]),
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
