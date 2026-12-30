use crate::{
    AxisError, SpatialAxis,
    axis::validated_axes,
    transpose_kernel::{self, TransposeKernelError},
};

#[derive(Clone, Debug, PartialEq, Eq)]
/// An ordered mapping from topology axes to distributed spatial axes.
pub struct Decomposition<const N: usize, const M: usize> {
    axes: [SpatialAxis; M],
}

impl<const N: usize, const M: usize> Decomposition<N, M> {
    /// Validates an ordered set of `M` distinct spatial axes in `0..N`.
    pub fn new(axes: [usize; M]) -> Result<Self, AxisError> {
        match transpose_kernel::validate_decomposition_rank(N, M) {
            Ok(()) => {}
            Err(TransposeKernelError::InvalidDecompositionRank) => {
                return Err(AxisError::InvalidDecompositionRank {
                    spatial_dimensions: N,
                    topology_dimensions: M,
                });
            }
            Err(_) => unreachable!("the rank check reports only an invalid rank"),
        }
        Ok(Self {
            axes: validated_axes::<N, M>(axes)?,
        })
    }

    /// Returns the distributed spatial axes in topology-axis order.
    pub fn axes(&self) -> &[SpatialAxis; M] {
        &self.axes
    }

    /// Embeds topology-grid extents into all spatial dimensions (undistributed axes get `1`).
    pub fn complete_process_grid(&self, process_grid: [usize; M]) -> [usize; N] {
        complete_axes(self.axes.map(SpatialAxis::index), process_grid, 1)
    }

    /// Embeds topology coordinates into all spatial dimensions (undistributed axes get `0`).
    pub fn complete_process_coords(&self, process_coords: [usize; M]) -> [usize; N] {
        complete_axes(self.axes.map(SpatialAxis::index), process_coords, 0)
    }
}

fn complete_axes<const N: usize, const M: usize>(
    axes: [usize; M],
    values: [usize; M],
    default: usize,
) -> [usize; N] {
    let mut completed = [default; N];
    let Ok(()) = transpose_kernel::complete_axes(&axes, &values, default, &mut completed) else {
        unreachable!("decomposition axes are validated below N")
    };
    completed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_dims_respects_topology_axis_order() {
        assert_eq!(
            complete_axes::<5, 2>([2, 1], [42, 12], 1),
            [1, 12, 42, 1, 1]
        );
    }

    #[test]
    fn decomposition_rejects_invalid_dimension_count() {
        assert_eq!(
            Decomposition::<2, 3>::new([0, 1, 0]),
            Err(AxisError::InvalidDecompositionRank {
                spatial_dimensions: 2,
                topology_dimensions: 3,
            }),
        );
        assert_eq!(
            Decomposition::<3, 0>::new([]),
            Err(AxisError::InvalidDecompositionRank {
                spatial_dimensions: 3,
                topology_dimensions: 0,
            }),
        );
    }

    #[test]
    fn decomposition_checks_rank_then_axes() {
        assert_eq!(
            Decomposition::<2, 3>::new([0, 1, 0]),
            Err(AxisError::InvalidDecompositionRank {
                spatial_dimensions: 2,
                topology_dimensions: 3,
            }),
        );
        assert_eq!(
            Decomposition::<2, 2>::new([1, 0]).unwrap().axes()[0].index(),
            1
        );
        assert_eq!(
            Decomposition::<3, 2>::new([2, 0]).unwrap().axes()[0].index(),
            2
        );
        assert_eq!(
            Decomposition::<3, 2>::new([0, 3]),
            Err(AxisError::OutOfBounds {
                axis: 3,
                dimensions: 3,
            }),
        );
        assert_eq!(
            Decomposition::<3, 2>::new([2, 2]),
            Err(AxisError::Duplicate { axis: 2 }),
        );
    }

    #[test]
    fn decomposition_completes_grid_and_coordinates() {
        let decomposition = Decomposition::<3, 2>::new([0, 2]).unwrap();
        assert_eq!(decomposition.axes().map(SpatialAxis::index), [0, 2]);
        assert_eq!(decomposition.complete_process_grid([2, 4]), [2, 1, 4]);
        assert_eq!(decomposition.complete_process_coords([1, 3]), [1, 0, 3]);
    }
}
