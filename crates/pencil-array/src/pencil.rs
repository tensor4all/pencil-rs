use std::{ops::Range, sync::Arc};

use crate::{
    AxisPermutation, Decomposition, GeometryError, LocalGrid, LocalGridError, MpiTopology,
    PencilError, SpatialAxis,
    array_control_kernel::{self, ArrayControlKernelError},
    checked::checked_product,
    scalar_kernel, transpose_kernel,
};

/// Configuration values used to derive a new [`Pencil`] from an existing one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PencilConfig<const N: usize, const M: usize> {
    /// The global spatial shape in logical-axis order.
    pub global_shape: [usize; N],
    /// The distributed spatial axes in topology-axis order.
    pub decomposition: [usize; M],
    /// The logical spatial axes in physical memory order, fastest first.
    pub permutation: AxisPermutation<N>,
}

impl<const N: usize, const M: usize> From<&Pencil<N, M>> for PencilConfig<N, M> {
    fn from(pencil: &Pencil<N, M>) -> Self {
        Self {
            global_shape: pencil.global_shape,
            decomposition: std::array::from_fn(|axis| pencil.decomposition[axis].index()),
            permutation: pencil.permutation.clone(),
        }
    }
}

/// An immutable MPI distribution and column-major memory layout for an N-dimensional array.
#[derive(Debug)]
pub struct Pencil<const N: usize, const M: usize> {
    topology: Arc<MpiTopology<M>>,
    global_shape: [usize; N],
    decomposition: [SpatialAxis; M],
    permutation: AxisPermutation<N>,
    local_ranges: [Range<usize>; N],
    local_shape_logical: [usize; N],
    local_shape_memory: [usize; N],
    local_len: usize,
    global_len: usize,
}

impl<const N: usize, const M: usize> Pencil<N, M> {
    /// Creates an unpermuted pencil with an explicit ordered decomposition.
    pub fn new(
        topology: Arc<MpiTopology<M>>,
        global_shape: [usize; N],
        decomposition: [usize; M],
    ) -> Result<Arc<Self>, PencilError> {
        Self::new_permuted(
            topology,
            global_shape,
            decomposition,
            AxisPermutation::identity(),
        )
    }

    /// Creates an unpermuted pencil decomposed over the trailing M spatial axes.
    pub fn new_default(
        topology: Arc<MpiTopology<M>>,
        global_shape: [usize; N],
    ) -> Result<Arc<Self>, PencilError> {
        let mut decomposition = [0; M];
        scalar_kernel::default_axes(N, &mut decomposition);
        Self::new(topology, global_shape, decomposition)
    }

    /// Creates a pencil with explicit distribution and memory-axis permutation.
    pub fn new_permuted(
        topology: Arc<MpiTopology<M>>,
        global_shape: [usize; N],
        decomposition: [usize; M],
        permutation: AxisPermutation<N>,
    ) -> Result<Arc<Self>, PencilError> {
        if transpose_kernel::validate_decomposition_rank(N, M).is_err() {
            return Err(PencilError::InvalidDimensionRelation {
                spatial: N,
                topology: M,
            });
        }
        match array_control_kernel::validate_grid_nonzero(&global_shape) {
            Ok(()) => {}
            Err(ArrayControlKernelError::ZeroExtent { axis }) => {
                return Err(PencilError::ZeroGlobalExtent { axis });
            }
            Err(_) => unreachable!("the zero-extent check reports only a zero extent"),
        }

        let global_len = checked_product(&global_shape).map_err(map_geometry_error)?;
        let decomposition =
            Decomposition::<N, M>::new(decomposition).map_err(PencilError::InvalidDecomposition)?;
        let (local_ranges, local_shape_logical) = ranges_at_stored(
            &topology,
            global_shape,
            *decomposition.axes(),
            *topology.local_coords(),
        )?;

        let local_shape_memory = permutation.permute(local_shape_logical);
        let local_len = checked_product(&local_shape_logical).map_err(map_geometry_error)?;

        Ok(Self {
            topology,
            global_shape,
            decomposition: *decomposition.axes(),
            permutation,
            local_ranges,
            local_shape_logical,
            local_shape_memory,
            local_len,
            global_len,
        }
        .into_shared())
    }

    /// Returns the shared Cartesian topology.
    pub fn topology(&self) -> &Arc<MpiTopology<M>> {
        &self.topology
    }

    /// Returns the global spatial shape in logical-axis order.
    pub fn global_shape(&self) -> &[usize; N] {
        &self.global_shape
    }

    /// Returns the ordered spatial axes associated with topology axes.
    pub fn decomposition(&self) -> &[SpatialAxis; M] {
        &self.decomposition
    }

    /// Returns the logical-to-memory spatial-axis permutation.
    pub fn permutation(&self) -> &AxisPermutation<N> {
        &self.permutation
    }

    /// Returns the calling rank's zero-based half-open logical ranges.
    pub fn local_ranges(&self) -> &[Range<usize>; N] {
        &self.local_ranges
    }

    /// Collectively checks that every rank's [`Self::local_ranges`] equals the
    /// caller's expected ranges.
    ///
    /// This is the check for a caller that already has its own grid partition:
    /// compare this rank's expected block with the pencil before filling a
    /// canonical input array. It returns [`PencilError::LocalRangesMismatch`]
    /// on every rank when any rank differs, including a partition whose block
    /// lengths agree but whose rank order does not match the topology's
    /// Cartesian numbering. All ranks must call it in the same order on the
    /// topology's Cartesian communicator; it performs one collective reduction.
    pub fn check_local_ranges(&self, expected: [Range<usize>; N]) -> Result<(), PencilError> {
        if crate::preflight::all_ranks_succeeded(&self.topology, self.local_ranges == expected) {
            Ok(())
        } else {
            Err(PencilError::LocalRangesMismatch)
        }
    }

    /// Returns the calling rank's local spatial shape in logical-axis order.
    pub fn local_shape_logical(&self) -> [usize; N] {
        self.local_shape_logical
    }

    /// Returns the calling rank's local spatial shape in memory-axis order.
    pub fn local_shape_memory(&self) -> [usize; N] {
        self.local_shape_memory
    }

    /// Returns the number of local spatial elements.
    pub fn local_len(&self) -> usize {
        self.local_len
    }

    /// Returns the number of global spatial elements.
    pub fn global_len(&self) -> usize {
        self.global_len
    }

    /// Borrows global coordinate slices (each matching [`Self::global_shape`])
    /// into a standalone local grid retaining no reference to `self` or MPI.
    pub fn local_grid<'a, C>(
        &self,
        coordinates: [&'a [C]; N],
    ) -> Result<LocalGrid<'a, C, N>, LocalGridError> {
        LocalGrid::from_pencil(self, coordinates)
    }

    /// Computes logical ranges for arbitrary valid Cartesian process coordinates.
    pub fn ranges_at(&self, process_coords: [usize; M]) -> Result<[Range<usize>; N], PencilError> {
        let (ranges, _) = ranges_at_stored(
            &self.topology,
            self.global_shape,
            self.decomposition,
            process_coords,
        )?;
        Ok(ranges)
    }

    fn map_config(
        &self,
        f: impl FnOnce(&mut PencilConfig<N, M>),
    ) -> Result<Arc<Self>, PencilError> {
        let mut config = PencilConfig::from(self);
        f(&mut config);
        self.reconfigured(config)
    }

    /// Derives a pencil with a different ordered decomposition.
    pub fn with_decomposition(&self, decomposition: [usize; M]) -> Result<Arc<Self>, PencilError> {
        self.map_config(|c| c.decomposition = decomposition)
    }

    /// Derives a pencil with a different memory-axis permutation.
    pub fn with_permutation(
        &self,
        permutation: AxisPermutation<N>,
    ) -> Result<Arc<Self>, PencilError> {
        self.map_config(|c| c.permutation = permutation)
    }

    /// Derives a pencil with a different global spatial shape.
    pub fn with_global_shape(&self, global_shape: [usize; N]) -> Result<Arc<Self>, PencilError> {
        self.map_config(|c| c.global_shape = global_shape)
    }

    /// Derives a pencil by replacing all configurable layout values at once.
    pub fn reconfigured(&self, config: PencilConfig<N, M>) -> Result<Arc<Self>, PencilError> {
        Self::new_permuted(
            Arc::clone(&self.topology),
            config.global_shape,
            config.decomposition,
            config.permutation,
        )
    }

    /// Returns true when both pencils share the identical topology object.
    pub fn same_topology(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.topology, &other.topology)
    }

    /// Returns true when topology, global shape, and ordered decomposition match.
    pub fn same_distribution(&self, other: &Self) -> bool {
        self.same_topology(other)
            && self.global_shape == other.global_shape
            && self.decomposition == other.decomposition
    }

    /// Returns true when topology object, global shape, decomposition, and
    /// permutation match (ignores [`crate::ExtraShape`] and data).
    pub fn same_layout(&self, other: &Self) -> bool {
        self.same_distribution(other) && self.permutation == other.permutation
    }

    #[allow(clippy::arc_with_non_send_sync)]
    fn into_shared(self) -> Arc<Self> {
        // Pencil shares an rsmpi-backed topology. Arc provides ownership
        // sharing only and does not make the value Send or Sync.
        Arc::new(self)
    }
}

/// Computes ranges and their lengths for an already validated ordered spatial decomposition.
fn ranges_at_stored<const N: usize, const M: usize>(
    topology: &MpiTopology<M>,
    global_shape: [usize; N],
    decomposition: [SpatialAxis; M],
    process_coords: [usize; M],
) -> Result<([Range<usize>; N], [usize; N]), PencilError> {
    topology.rank_at(process_coords)?;
    let mut ranges = [const { 0..0 }; N];
    let mut shape = [0; N];
    let Ok(()) = scalar_kernel::local_ranges(
        &global_shape,
        topology.process_grid(),
        &process_coords,
        &decomposition.map(SpatialAxis::index),
        &mut ranges,
        &mut shape,
    ) else {
        unreachable!("rank_at accepted every coordinate below its positive extent")
    };
    Ok((ranges, shape))
}

fn map_geometry_error(error: GeometryError) -> PencilError {
    match error {
        GeometryError::SizeOverflow | GeometryError::CountOverflow => PencilError::SizeOverflow,
        other => unreachable!("validated pencil geometry produced {other}"),
    }
}

#[cfg(test)]
#[path = "tests/pencil.rs"]
mod tests;
