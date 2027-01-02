//! Standalone topology validation, non-finite flag, collective decision and `ManyPencilArray`
//! registry and layout-state kernels (`PencilSpec.Impl.ArrayControlKernel`).

pub enum ArrayControlKernelError {
    ZeroExtent {
        axis: usize,
    },
    CountOverflow,
    CommunicatorSizeMismatch {
        grid_size: usize,
        communicator_size: usize,
    },
    CoordinateOutOfBounds {
        axis: usize,
        coordinate: usize,
        extent: usize,
    },
    AxisOutOfBounds {
        axis: usize,
        dimensions: usize,
    },
    LengthMismatch,
}

/// How a floating-point sum component resolves its global non-finite flags.
pub enum SumNonFiniteOutcome {
    UseReduced,
    PosInf,
    NegInf,
    Nan,
}

/// How `ExtremeState::finish` resolves a reduced minimum or maximum.
pub enum ExtremeOutcome {
    Empty,
    Nan,
    UseReduced,
}

/// Rejects the first zero process-grid extent.
pub fn validate_grid_nonzero(process_grid: &[usize]) -> Result<(), ArrayControlKernelError> {
    let mut axis = 0;
    while axis < process_grid.len() {
        if process_grid[axis] == 0 {
            return Err(ArrayControlKernelError::ZeroExtent { axis });
        }
        axis += 1;
    }
    Ok(())
}

fn check_grid_extents_i32(process_grid: &[usize]) -> Result<(), ArrayControlKernelError> {
    let mut axis = 0;
    while axis < process_grid.len() {
        if process_grid[axis] > i32::MAX as usize {
            return Err(ArrayControlKernelError::CountOverflow);
        }
        axis += 1;
    }
    Ok(())
}

/// Checks `grid_size` (the process-grid product) against the communicator size and writes the
/// MPI extents. `out_dims` is unchanged on every error.
pub fn validate_grid_dims_against_comm(
    process_grid: &[usize],
    grid_size: usize,
    communicator_size: i32,
    out_dims: &mut [i32],
) -> Result<(), ArrayControlKernelError> {
    if process_grid.len() != out_dims.len() {
        return Err(ArrayControlKernelError::LengthMismatch);
    }
    if communicator_size < 0 {
        return Err(ArrayControlKernelError::CountOverflow);
    }
    let communicator_size = communicator_size as usize;
    if grid_size != communicator_size {
        return Err(ArrayControlKernelError::CommunicatorSizeMismatch {
            grid_size,
            communicator_size,
        });
    }
    check_grid_extents_i32(process_grid)?;
    let mut axis = 0;
    while axis < process_grid.len() {
        out_dims[axis] = process_grid[axis] as i32;
        axis += 1;
    }
    Ok(())
}

fn check_rank_coords_valid(
    process_grid: &[usize],
    coords: &[usize],
) -> Result<(), ArrayControlKernelError> {
    let mut axis = 0;
    while axis < coords.len() && axis < process_grid.len() {
        let coordinate = coords[axis];
        let extent = process_grid[axis];
        if coordinate >= extent {
            return Err(ArrayControlKernelError::CoordinateOutOfBounds {
                axis,
                coordinate,
                extent,
            });
        }
        if coordinate > i32::MAX as usize {
            return Err(ArrayControlKernelError::CountOverflow);
        }
        axis += 1;
    }
    Ok(())
}

/// Checks Cartesian coordinates against the process grid and writes their MPI form.
/// `out_mpi_coords` is unchanged on every error.
pub fn validate_rank_coords(
    process_grid: &[usize],
    coords: &[usize],
    out_mpi_coords: &mut [i32],
) -> Result<(), ArrayControlKernelError> {
    if coords.len() != process_grid.len() || out_mpi_coords.len() != coords.len() {
        return Err(ArrayControlKernelError::LengthMismatch);
    }
    check_rank_coords_valid(process_grid, coords)?;
    let mut axis = 0;
    while axis < coords.len() {
        out_mpi_coords[axis] = coords[axis] as i32;
        axis += 1;
    }
    Ok(())
}

/// Rejects a topology axis outside `0..dimensions`.
pub fn validate_subcomm_axis(
    topology_axis: usize,
    dimensions: usize,
) -> Result<(), ArrayControlKernelError> {
    if topology_axis >= dimensions {
        return Err(ArrayControlKernelError::AxisOutOfBounds {
            axis: topology_axis,
            dimensions,
        });
    }
    Ok(())
}

/// The layout state of a `ManyPencilArray`: its active registered layout, or poisoned by an
/// incomplete write.
#[derive(Debug, Clone, Copy)]
pub enum LayoutState {
    Valid(usize),
    Poisoned,
}

pub enum ManyKernelError {
    IncompatiblePencils,
    InvalidActiveLayout { index: usize, layout_count: usize },
    Poisoned,
    SizeOverflow,
    StorageLengthMismatch { required: usize, actual: usize },
}

/// Accepts `index` when it names one of `layout_count` registered layouts.
#[inline]
pub fn check_layout_index(index: usize, layout_count: usize) -> Result<usize, ManyKernelError> {
    if index < layout_count {
        Ok(index)
    } else {
        Err(ManyKernelError::InvalidActiveLayout {
            index,
            layout_count,
        })
    }
}

/// The active layout of a non-poisoned array.
#[inline]
pub fn active_layout(state: LayoutState, layout_count: usize) -> Result<usize, ManyKernelError> {
    match state {
        LayoutState::Valid(index) => check_layout_index(index, layout_count),
        LayoutState::Poisoned => Err(ManyKernelError::Poisoned),
    }
}

/// The state during an in-place write: poisoned, entered only from a valid active layout.
#[inline]
pub fn begin_write(
    state: LayoutState,
    layout_count: usize,
) -> Result<LayoutState, ManyKernelError> {
    active_layout(state, layout_count)?;
    Ok(LayoutState::Poisoned)
}

/// The state that a completed write publishes: the registered layout `index` becomes active.
#[inline]
pub fn commit_layout(index: usize, layout_count: usize) -> Result<LayoutState, ManyKernelError> {
    let index = check_layout_index(index, layout_count)?;
    Ok(LayoutState::Valid(index))
}

/// Accepts a storage of exactly `required` elements.
#[inline]
pub fn check_storage_len(required: usize, actual: usize) -> Result<(), ManyKernelError> {
    if actual == required {
        Ok(())
    } else {
        Err(ManyKernelError::StorageLengthMismatch { required, actual })
    }
}

/// A `ManyPencilArray` registry read in place: row `row` is pencil `row`. Its columns are the
/// topology identity and global shape (the shared columns), then the decomposition and
/// `logical_to_memory` (the layout columns).
pub trait RegistryRows {
    fn word(&self, row: usize, column: usize) -> usize;
    fn local_len(&self, row: usize) -> usize;
}

// Each early-returning loop below is its own function (pinned Aeneas).
fn rows_equal<R: RegistryRows>(
    rows: &R,
    first: usize,
    second: usize,
    start: usize,
    end: usize,
) -> bool {
    let mut column = start;
    while column < end {
        if rows.word(first, column) != rows.word(second, column) {
            return false;
        }
        column += 1;
    }
    true
}

fn rows_match_first<R: RegistryRows>(rows: &R, count: usize, end: usize) -> bool {
    let mut row = 1;
    while row < count {
        if !rows_equal(rows, row, 0, 0, end) {
            return false;
        }
        row += 1;
    }
    true
}

fn matches_earlier_row<R: RegistryRows>(rows: &R, row: usize, start: usize, end: usize) -> bool {
    let mut earlier = 0;
    while earlier < row {
        if rows_equal(rows, earlier, row, start, end) {
            return true;
        }
        earlier += 1;
    }
    false
}

fn has_equal_rows<R: RegistryRows>(rows: &R, count: usize, start: usize, end: usize) -> bool {
    let mut row = 0;
    while row < count {
        if matches_earlier_row(rows, row, start, end) {
            return true;
        }
        row += 1;
    }
    false
}

fn max_local_len<R: RegistryRows>(rows: &R, count: usize) -> usize {
    let mut max = 0;
    let mut row = 0;
    while row < count {
        let len = rows.local_len(row);
        if len > max {
            max = len;
        }
        row += 1;
    }
    max
}

/// Checks a registry of `count` pencils and returns the storage length of its largest layout.
/// Every row must equal the first on columns `0..shared_end`, and no two rows may be equal on
/// columns `shared_end..row_end`. Order: no pencil, `active` out of range, a shared mismatch, two
/// equal layouts, storage-length overflow. Nothing is copied.
#[inline]
pub fn registry_storage_len<R: RegistryRows>(
    rows: &R,
    count: usize,
    active: usize,
    shared_end: usize,
    row_end: usize,
    extra_count: usize,
) -> Result<usize, ManyKernelError> {
    if count == 0 {
        return Err(ManyKernelError::IncompatiblePencils);
    }
    check_layout_index(active, count)?;
    if !rows_match_first(rows, count, shared_end)
        || has_equal_rows(rows, count, shared_end, row_end)
    {
        return Err(ManyKernelError::IncompatiblePencils);
    }
    match max_local_len(rows, count).checked_mul(extra_count) {
        Some(len) => Ok(len),
        None => Err(ManyKernelError::SizeOverflow),
    }
}

/// Elementwise maximum of two non-finite flag sets.
#[inline]
pub fn merge_nonfinite_flags(mut left: [u32; 6], right: [u32; 6]) -> [u32; 6] {
    let mut index = 0;
    while index < 6 {
        left[index] = if left[index] >= right[index] {
            left[index]
        } else {
            right[index]
        };
        index += 1;
    }
    left
}

/// Resolves one sum component from its global NaN, `+Inf` and `-Inf` flags.
#[inline]
pub fn resolve_sum_nonfinite(nan: u32, positive: u32, negative: u32) -> SumNonFiniteOutcome {
    if nan != 0 || (positive != 0 && negative != 0) {
        SumNonFiniteOutcome::Nan
    } else if positive != 0 {
        SumNonFiniteOutcome::PosInf
    } else if negative != 0 {
        SumNonFiniteOutcome::NegInf
    } else {
        SumNonFiniteOutcome::UseReduced
    }
}

/// Resolves a reduced minimum or maximum: no global element gives no result, then a global NaN
/// flag gives NaN, else the reduced value.
#[inline]
pub fn extreme_outcome(global_count: usize, nan: u32) -> ExtremeOutcome {
    if global_count == 0 {
        ExtremeOutcome::Empty
    } else if nan != 0 {
        ExtremeOutcome::Nan
    } else {
        ExtremeOutcome::UseReduced
    }
}

/// This rank's candidate for the first nonempty gather block: its rank, or `size` when its block
/// is empty, so the MIN over all ranks is `size` only when every block is empty.
#[inline]
pub fn local_first(count: usize, rank: usize, size: usize) -> usize {
    if count == 0 { size } else { rank }
}

/// Whether a norm is NaN: the global NaN flag of the real (word 0) or imaginary (word 3) component
/// is set. `finish_scaled_norm` returns NaN on it before reducing the scale.
#[inline]
pub fn norm_is_nan(flags: [u32; 6]) -> bool {
    flags[0] != 0 || flags[3] != 0
}

/// How `finish_scaled_norm` resolves a norm without a NaN flag.
pub enum NormEdgeOutcome {
    PosInf,
    Zero,
    Scaled,
}

/// The edge of a norm without a NaN flag, from the global non-finite flags, whether the reduced
/// scale is infinite or zero, and the global element count: an infinity flag or an infinite scale
/// gives `+Inf`, then a zero scale or no element gives zero, else the scaled sum decides.
#[inline]
pub fn norm_edge(
    flags: [u32; 6],
    scale_is_infinite: bool,
    scale_is_zero: bool,
    global_count: usize,
) -> NormEdgeOutcome {
    if flags[1] != 0 || flags[2] != 0 || flags[4] != 0 || flags[5] != 0 || scale_is_infinite {
        NormEdgeOutcome::PosInf
    } else if scale_is_zero || global_count == 0 {
        NormEdgeOutcome::Zero
    } else {
        NormEdgeOutcome::Scaled
    }
}

/// How `MpiTopology::validate_dimension_count` resolves the reduced dimension count `M`.
pub enum DimensionCountOutcome {
    Ok,
    InconsistentDimensions,
    ZeroDimensions,
    CountOverflow,
}

/// Checks the reduced dimension count `M` after its MIN and MAX all-reduces:
/// a mismatch across ranks wins, then zero dimensions, then `M > i32::MAX`.
#[inline]
pub fn validate_dimension_count(
    dimensions: usize,
    minimum: u64,
    maximum: u64,
) -> DimensionCountOutcome {
    if minimum != maximum {
        DimensionCountOutcome::InconsistentDimensions
    } else if dimensions == 0 {
        DimensionCountOutcome::ZeroDimensions
    } else if dimensions > i32::MAX as usize {
        DimensionCountOutcome::CountOverflow
    } else {
        DimensionCountOutcome::Ok
    }
}

/// Converts a local truth value to the `i32` lane reduced by `any` and `all`.
#[inline]
pub fn truth_word(local: bool) -> i32 {
    if local { 1 } else { 0 }
}

/// Decodes the reduced `i32` lane of `any` and `all` to a Boolean.
#[inline]
pub fn truth_from_word(reduced: i32) -> bool {
    reduced != 0
}

/// First nonempty rank for gather seed selection, defaulting to `root` when every block is empty
/// (`first_nonempty >= size`).
#[inline]
pub fn gather_first_rank(first_nonempty: usize, size: usize, root: usize) -> usize {
    if first_nonempty < size {
        first_nonempty
    } else {
        root
    }
}

/// Whether gather must transfer a seed element before payload exchange: some block is nonempty
/// and the first nonempty rank differs from `root`.
#[inline]
pub fn gather_need_seed(first_rank: usize, root: usize) -> bool {
    first_rank != root
}

/// One blocking point-to-point message in `gather_layout`'s duplicated-communicator exchange.
pub enum GatherMessage {
    Seed {
        sender: usize,
        root: usize,
    },
    Payload {
        sender: usize,
        root: usize,
        count: usize,
    },
}

/// Next message sent by `rank` in `gather_layout`: the seed when `rank` is the first nonempty
/// rank, a seed is needed and it has not yet been sent; otherwise `rank`'s payload.
#[inline]
pub fn gather_send_message(
    rank: usize,
    first_rank: usize,
    root: usize,
    need_seed: bool,
    seed_sent: bool,
    count: usize,
) -> GatherMessage {
    if rank == first_rank && need_seed && !seed_sent {
        GatherMessage::Seed { sender: rank, root }
    } else {
        GatherMessage::Payload {
            sender: rank,
            root,
            count,
        }
    }
}

/// Next message received by `root` in `gather_layout` for cursor `source_rank`: the seed from
/// `first_rank` when a seed is needed and has not yet been received; otherwise `source_rank`'s
/// payload.
#[inline]
pub fn gather_receive_message(
    source_rank: usize,
    first_rank: usize,
    root: usize,
    need_seed: bool,
    seed_sent: bool,
    count: usize,
) -> GatherMessage {
    if need_seed && !seed_sent {
        GatherMessage::Seed {
            sender: first_rank,
            root,
        }
    } else {
        GatherMessage::Payload {
            sender: source_rank,
            root,
            count,
        }
    }
}
