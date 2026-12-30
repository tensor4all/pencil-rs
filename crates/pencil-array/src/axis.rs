use crate::{
    AxisError,
    array_control_kernel::{self, ArrayControlKernelError},
    layout_kernel,
    transpose_kernel::{self, TransposeKernelError},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
/// Validated zero-based spatial-axis index (`N` is not in the type, so consumers with another dimension re-validate).
pub struct SpatialAxis(usize);

impl SpatialAxis {
    /// Validates `index` against the half-open range `0..N`.
    pub fn new<const N: usize>(index: usize) -> Result<Self, AxisError> {
        match array_control_kernel::validate_subcomm_axis(index, N) {
            Ok(()) => Ok(Self(index)),
            Err(ArrayControlKernelError::AxisOutOfBounds { axis, dimensions }) => {
                Err(AxisError::OutOfBounds { axis, dimensions })
            }
            Err(_) => unreachable!("the axis check reports only an out-of-bounds axis"),
        }
    }

    /// Returns the zero-based logical-axis index.
    pub const fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// A bijection from physical memory positions to logical spatial axes.
pub struct AxisPermutation<const N: usize> {
    axes_in_memory_order: [SpatialAxis; N],
    logical_to_memory: [usize; N],
}

pub(crate) fn validated_axes<const N: usize, const K: usize>(
    axes: [usize; K],
) -> Result<[SpatialAxis; K], AxisError> {
    let mut seen = [false; N];
    transpose_kernel::validate_axes(N, &axes, &mut seen).map_err(axis_error::<N>)?;
    Ok(std::array::from_fn(|position| SpatialAxis(axes[position])))
}

fn axis_error<const N: usize>(error: TransposeKernelError) -> AxisError {
    match error {
        TransposeKernelError::OutOfBounds { axis } => AxisError::OutOfBounds {
            axis,
            dimensions: N,
        },
        TransposeKernelError::Duplicate { axis } => AxisError::Duplicate { axis },
        TransposeKernelError::InvalidDecompositionRank
        | TransposeKernelError::CountOverflow
        | TransposeKernelError::PreparationFailed
        | TransposeKernelError::LengthMismatch
        | TransposeKernelError::SourceLayoutMismatch
        | TransposeKernelError::DestinationLayoutMismatch
        | TransposeKernelError::ExtraShapeMismatch
        | TransposeKernelError::WorkspaceTooSmall { .. } => {
            unreachable!("axis validation reports only out-of-bounds and duplicate axes")
        }
    }
}

impl<const N: usize> AxisPermutation<N> {
    /// Creates a permutation from logical-axis indices in memory order (rejects duplicates and indices `>= N`).
    pub fn new(axes: [usize; N]) -> Result<Self, AxisError> {
        let mut seen = [false; N];
        let mut logical_to_memory = [0; N];
        transpose_kernel::invert_permutation(&axes, &mut seen, &mut logical_to_memory)
            .map_err(axis_error::<N>)?;

        Ok(Self {
            axes_in_memory_order: std::array::from_fn(|position| SpatialAxis(axes[position])),
            logical_to_memory,
        })
    }

    /// Returns the identity permutation.
    pub fn identity() -> Self {
        Self {
            axes_in_memory_order: std::array::from_fn(SpatialAxis),
            logical_to_memory: std::array::from_fn(|index| index),
        }
    }

    /// Returns the logical spatial axes in memory order.
    pub fn axes(&self) -> &[SpatialAxis; N] {
        &self.axes_in_memory_order
    }

    pub(crate) fn logical_to_memory(&self) -> &[usize; N] {
        &self.logical_to_memory
    }

    /// Returns the memory position of `axis` (or [`AxisError::OutOfBounds`] if `axis.index() >= N`).
    pub fn inverse_position(&self, axis: SpatialAxis) -> Result<usize, AxisError> {
        self.logical_to_memory
            .get(axis.index())
            .copied()
            .ok_or(AxisError::OutOfBounds {
                axis: axis.index(),
                dimensions: N,
            })
    }

    /// Reorders logical-axis values into memory-axis order.
    pub fn permute<T: Copy>(&self, logical: [T; N]) -> [T; N] {
        let mut memory = logical;
        layout_kernel::permute_values(
            &self.axes_in_memory_order.map(SpatialAxis::index),
            &logical,
            &mut memory,
        );
        memory
    }

    /// Reorders memory-axis values back into logical-axis order.
    pub fn unpermute<T: Copy>(&self, memory: [T; N]) -> [T; N] {
        std::array::from_fn(|logical_axis| memory[self.logical_to_memory[logical_axis]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn spatial_axis_rejects_out_of_bounds_index() {
        assert_eq!(
            SpatialAxis::new::<3>(3),
            Err(AxisError::OutOfBounds {
                axis: 3,
                dimensions: 3,
            }),
        );
    }

    #[test]
    fn spatial_axis_exposes_valid_index() {
        assert_eq!(SpatialAxis::new::<3>(2).unwrap().index(), 2);
    }

    #[test]
    fn permutation_rejects_duplicate_axes() {
        assert_eq!(
            AxisPermutation::<3>::new([0, 1, 1]),
            Err(AxisError::Duplicate { axis: 1 }),
        );
    }

    #[test]
    fn permutation_rejects_out_of_bounds_axis() {
        assert_eq!(
            AxisPermutation::<3>::new([0, 1, 3]),
            Err(AxisError::OutOfBounds {
                axis: 3,
                dimensions: 3,
            }),
        );
    }

    #[test]
    fn identity_exposes_logical_axes_in_memory_order() {
        let permutation = AxisPermutation::<3>::identity();
        assert_eq!(permutation.axes().map(SpatialAxis::index), [0, 1, 2],);
    }

    #[test]
    fn inverse_lookup_rejects_axis_from_larger_dimension() {
        let permutation = AxisPermutation::<3>::identity();
        let axis = SpatialAxis::new::<4>(3).unwrap();
        let expected = Err(AxisError::OutOfBounds {
            axis: 3,
            dimensions: 3,
        });

        assert_eq!(permutation.inverse_position(axis), expected);
    }

    #[test]
    fn inverse_lookup_rejects_axis_for_zero_dimensions() {
        let permutation = AxisPermutation::<0>::identity();
        let axis = SpatialAxis::new::<1>(0).unwrap();
        let expected = Err(AxisError::OutOfBounds {
            axis: 0,
            dimensions: 0,
        });

        assert_eq!(permutation.inverse_position(axis), expected);
    }

    #[test]
    fn inverse_position_returns_memory_position() {
        let permutation = AxisPermutation::<3>::new([2, 0, 1]).unwrap();

        for (logical_axis, memory_position) in [(0, 1), (1, 2), (2, 0)] {
            assert_eq!(
                permutation.inverse_position(SpatialAxis::new::<4>(logical_axis).unwrap()),
                Ok(memory_position),
            );
        }
    }

    #[test]
    fn permutation_maps_logical_values_to_memory_order() {
        let permutation = AxisPermutation::<3>::new([0, 2, 1]).unwrap();
        assert_eq!(permutation.permute([10, 20, 30]), [10, 30, 20]);
        assert_eq!(permutation.unpermute([10, 30, 20]), [10, 20, 30]);
    }

    proptest! {
        #[test]
        fn permute_then_unpermute_is_identity(values in proptest::array::uniform3(any::<u16>())) {
            for axes in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let permutation = AxisPermutation::<3>::new(axes).unwrap();
                prop_assert_eq!(
                    permutation.unpermute(permutation.permute(values)),
                    values,
                );
            }
        }
    }
}
