use std::{fmt, slice, sync::Arc};

use mpi::collective::SystemOperation;
use mpi::topology::{CartesianCommunicator, Communicator, IntoTopology};

use crate::{
    GeometryError, TopologyError,
    array_control_kernel::{self, ArrayControlKernelError, DimensionCountOutcome},
    checked::checked_product,
    preflight::{agree_preflight, all_reduce},
    preflight_kernel,
};

/// Owned Cartesian MPI topology and 1D axis subcommunicators (collective on
/// intracommunicators only; drop `self` and all shared users before `MPI_Finalize`).
pub struct MpiTopology<const M: usize> {
    cartesian: CartesianCommunicator,
    subcommunicators: Box<[CartesianCommunicator]>,
    process_grid: [usize; M],
    local_coords: [usize; M],
}

impl<const M: usize> MpiTopology<M> {
    /// Collectively creates a non-periodic Cartesian topology on intracommunicator
    /// `comm` (same call order required; rejects invalid/mismatched grids on all ranks).
    pub fn new<C: Communicator>(
        comm: &C,
        process_grid: [usize; M],
    ) -> Result<Arc<Self>, TopologyError> {
        Self::validate_dimension_count(comm)?;
        let dims = Self::collective_result(comm, Self::validate_grid(comm, process_grid))?;
        let mut minimum = [0i32; M];
        let mut maximum = [0i32; M];
        all_reduce(comm, &dims[..], &mut minimum[..], SystemOperation::min());
        all_reduce(comm, &dims[..], &mut maximum[..], SystemOperation::max());
        if !preflight_kernel::slices_equal_i32(&minimum, &maximum) {
            return Err(TopologyError::InconsistentProcessGrid);
        }
        let periods = [false; M];
        let cartesian = Self::collective_result(
            comm,
            comm.create_cartesian_communicator(&dims, &periods, false)
                .ok_or(TopologyError::CartesianCreationFailed),
        )?;

        Self::from_owned_cartesian(cartesian)
    }

    fn validate_grid<C: Communicator>(
        comm: &C,
        process_grid: [usize; M],
    ) -> Result<[i32; M], TopologyError> {
        if let Err(error) = array_control_kernel::validate_grid_nonzero(&process_grid) {
            return Err(control_error(error));
        }
        let grid_size = checked_product(&process_grid)?;
        let mut dims = [0i32; M];
        if let Err(error) = array_control_kernel::validate_grid_dims_against_comm(
            &process_grid,
            grid_size,
            comm.size(),
            &mut dims,
        ) {
            return Err(control_error(error));
        }
        Ok(dims)
    }

    /// Collectively creates a balanced non-periodic Cartesian topology via `MPI_Dims_create`.
    pub fn auto<C: Communicator>(comm: &C) -> Result<Arc<Self>, TopologyError> {
        Self::validate_dimension_count(comm)?;

        let dimensions = i32::try_from(M).map_err(|_| GeometryError::CountOverflow)?;
        let mut dims = [0i32; M];
        // SAFETY: `dims` contains exactly `dimensions` writable MPI Count values,
        // and `comm.size()` is a valid positive communicator size.
        let status =
            unsafe { mpi::ffi::MPI_Dims_create(comm.size(), dimensions, dims.as_mut_ptr()) };
        Self::collective_result(
            comm,
            if status != 0 {
                Err(TopologyError::Mpi {
                    operation: "MPI_Dims_create",
                    code: status,
                })
            } else {
                Ok(())
            },
        )?;

        let process_grid =
            Self::collective_result(comm, mpi_extents::<M>(&dims).map_err(TopologyError::from))?;

        Self::new(comm, process_grid)
    }

    /// Collectively duplicates Cartesian intracommunicator `comm` and owns the duplicate.
    pub fn from_cartesian(comm: &CartesianCommunicator) -> Result<Arc<Self>, TopologyError> {
        Self::validate_dimension_count(comm)?;
        let duplicated = Self::collective_result(
            comm,
            match comm.duplicate().into_topology() {
                IntoTopology::Cartesian(cartesian) => Ok(cartesian),
                _ => Err(TopologyError::CartesianCreationFailed),
            },
        )?;
        Self::from_owned_cartesian(duplicated)
    }

    /// Returns the Cartesian process-grid extents.
    pub fn process_grid(&self) -> &[usize; M] {
        &self.process_grid
    }

    /// Returns the calling rank's Cartesian coordinates.
    pub fn local_coords(&self) -> &[usize; M] {
        &self.local_coords
    }

    /// Borrows the owned native Cartesian communicator (valid until drop or
    /// `MPI_Finalize`; collectives require matching call order and counts across ranks).
    pub fn communicator(&self) -> &CartesianCommunicator {
        &self.cartesian
    }

    /// Returns the calling process's rank in the Cartesian communicator.
    pub fn rank(&self) -> i32 {
        self.cartesian().rank()
    }

    /// Returns the number of processes in the Cartesian communicator.
    pub fn size(&self) -> usize {
        usize::try_from(self.cartesian().size()).expect("MPI communicator size is non-negative")
    }

    /// Maps valid zero-based Cartesian coordinates to a communicator rank.
    pub fn rank_at(&self, coords: [usize; M]) -> Result<i32, TopologyError> {
        let mut mpi_coords = [0i32; M];
        array_control_kernel::validate_rank_coords(&self.process_grid, &coords, &mut mpi_coords)
            .map_err(control_error)?;

        // SAFETY: `mpi_coords` has exactly M entries, matching the communicator
        // dimensionality, and every coordinate was checked against its extent.
        Ok(unsafe { self.cartesian.coordinates_to_rank_unchecked(&mpi_coords) })
    }

    /// Returns the number of processes in the one-dimensional communicator for an axis.
    pub fn subcommunicator_size(&self, topology_axis: usize) -> Result<usize, TopologyError> {
        array_control_kernel::validate_subcomm_axis(topology_axis, M).map_err(control_error)?;
        let communicator = self.subcommunicator(topology_axis);
        usize::try_from(communicator.size()).map_err(|_| GeometryError::CountOverflow.into())
    }

    pub(crate) fn cartesian(&self) -> &CartesianCommunicator {
        &self.cartesian
    }

    pub(crate) fn subcommunicator(&self, topology_axis: usize) -> &CartesianCommunicator {
        &self.subcommunicators[topology_axis]
    }

    fn validate_dimension_count<C: Communicator>(comm: &C) -> Result<(), TopologyError> {
        // Intercommunicator reductions aggregate the remote group, so they
        // cannot establish the intracommunicator agreement used below.
        // Communicator kind is shared by all ranks, making this return uniform.
        if comm.test_inter() {
            return Err(TopologyError::InterCommunicatorUnsupported);
        }
        // Scalar reductions come before any M-element collective or local return:
        // different const-generic instantiations must agree on collective counts.
        let dimensions = M as u64;
        let mut minimum = 0u64;
        let mut maximum = 0u64;
        all_reduce(
            comm,
            slice::from_ref(&dimensions),
            slice::from_mut(&mut minimum),
            SystemOperation::min(),
        );
        all_reduce(
            comm,
            slice::from_ref(&dimensions),
            slice::from_mut(&mut maximum),
            SystemOperation::max(),
        );
        match array_control_kernel::validate_dimension_count(M, minimum, maximum) {
            DimensionCountOutcome::Ok => Ok(()),
            DimensionCountOutcome::InconsistentDimensions => {
                Err(TopologyError::InconsistentDimensions)
            }
            DimensionCountOutcome::ZeroDimensions => Err(TopologyError::ZeroDimensions),
            DimensionCountOutcome::CountOverflow => Err(GeometryError::CountOverflow.into()),
        }
    }

    fn collective_result<C: Communicator, T>(
        comm: &C,
        local: Result<T, TopologyError>,
    ) -> Result<T, TopologyError> {
        agree_preflight(comm, local, TopologyError::CollectivePreconditionFailed)
    }

    fn from_owned_cartesian(cartesian: CartesianCommunicator) -> Result<Arc<Self>, TopologyError> {
        let (process_grid, local_coords) = Self::collective_result(
            &cartesian,
            (|| {
                let layout = cartesian.get_layout();
                if layout.dims.len() != M || layout.coords.len() != M {
                    return Err(TopologyError::DimensionMismatch {
                        expected: M,
                        actual: layout.dims.len(),
                    });
                }

                let process_grid = mpi_extents::<M>(&layout.dims)?;
                let local_coords = mpi_extents::<M>(&layout.coords)?;
                Ok((process_grid, local_coords))
            })(),
        )?;

        let mut subcommunicators = Vec::with_capacity(M);
        for axis in 0..M {
            let mut retained_axes = vec![false; M];
            retained_axes[axis] = true;
            let subcommunicator = cartesian.subgroup(&retained_axes);
            let actual = Self::collective_result(
                &cartesian,
                usize::try_from(subcommunicator.size())
                    .map_err(|_| GeometryError::CountOverflow.into()),
            )?;
            let expected = process_grid[axis];
            Self::collective_result(
                &cartesian,
                if actual != expected {
                    Err(TopologyError::SubcommunicatorSizeMismatch {
                        axis,
                        expected,
                        actual,
                    })
                } else {
                    Ok(())
                },
            )?;
            subcommunicators.push(subcommunicator);
        }

        Ok(Self {
            cartesian,
            subcommunicators: subcommunicators.into_boxed_slice(),
            process_grid,
            local_coords,
        }
        .into_shared())
    }

    #[allow(clippy::arc_with_non_send_sync)]
    fn into_shared(self) -> Arc<Self> {
        // rsmpi communicators are intentionally !Send and !Sync unless an MPI
        // threading contract is established. Arc is used here only for shared
        // ownership across arrays and plans; it does not make this value
        // transferable between threads.
        Arc::new(self)
    }
}

impl<const M: usize> fmt::Debug for MpiTopology<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MpiTopology")
            .field("process_grid", &self.process_grid)
            .field("local_coords", &self.local_coords)
            .field("rank", &self.rank())
            .field("size", &self.size())
            .finish_non_exhaustive()
    }
}

fn control_error(error: ArrayControlKernelError) -> TopologyError {
    match error {
        ArrayControlKernelError::ZeroExtent { axis } => TopologyError::ZeroExtent { axis },
        ArrayControlKernelError::CountOverflow => GeometryError::CountOverflow.into(),
        ArrayControlKernelError::CommunicatorSizeMismatch {
            grid_size,
            communicator_size,
        } => TopologyError::CommunicatorSizeMismatch {
            grid_size,
            communicator_size,
        },
        ArrayControlKernelError::CoordinateOutOfBounds {
            axis,
            coordinate,
            extent,
        } => TopologyError::CoordinateOutOfBounds {
            axis,
            coordinate,
            extent,
        },
        ArrayControlKernelError::AxisOutOfBounds { axis, dimensions } => {
            TopologyError::AxisOutOfBounds { axis, dimensions }
        }
        ArrayControlKernelError::LengthMismatch => {
            unreachable!("topology passes [_; M] slices of equal length")
        }
    }
}

fn mpi_extents<const M: usize>(values: &[i32]) -> Result<[usize; M], GeometryError> {
    let mut out = [0usize; M];
    for (slot, &value) in out.iter_mut().zip(values) {
        *slot = usize::try_from(value).map_err(|_| GeometryError::CountOverflow)?;
    }
    Ok(out)
}
