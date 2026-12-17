//! Axis resolution, route steps, stage folds and C2R endpoint layout of the
//! distributed `pencil-fft` plans.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/FftRouteKernel.lean`.

/// Extra-shape batches fused into one endpoint statistics reduction.
///
/// Each statistics buffer holds at most this many batches per rank, and
/// endpoint validation runs one MAX and one SUM reduction per chunk. For `B`
/// batches that is `2 * B.div_ceil(ENDPOINT_BATCH_CHUNK)` all-reduces instead
/// of two per batch.
pub const ENDPOINT_BATCH_CHUNK: usize = 1024;

/// Failure modes of the route kernels.
#[derive(Clone, Copy)]
pub enum RouteKernelError {
    /// A listed axis is outside `[-rank, rank)`.
    InvalidAxis { axis: isize },
    /// A listed axis resolves to an axis listed before it.
    DuplicateAxis { axis: usize },
    /// A route, fold or endpoint layout precondition fails.
    PreparationFailed,
    /// A caller buffer has the wrong length.
    LengthMismatch,
    /// `actual` R2R kinds are neither one nor one per listed axis.
    InvalidKinds { axes: usize, actual: usize },
    /// A resolved axis is outside the caller's per-axis buffer.
    InvalidAxisIndex,
}

/// The fields of a valid C2R boundary endpoint layout.
#[derive(Clone, Copy)]
pub struct BoundaryEndpointLayoutKernel {
    pub complex_len: usize,
    pub axis_end: usize,
    pub line_block: usize,
    pub outer_count: usize,
    pub batch_count: usize,
    pub plane_count: usize,
}

/// Resolves one signed axis against `rank` axes; negative axes count from `rank`.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
pub fn resolve_axis(rank: usize, axis: isize) -> Option<usize> {
    if axis < 0 {
        if rank > isize::MAX as usize {
            return None;
        }
        let resolved = match (rank as isize).checked_add(axis) {
            Some(resolved) => resolved,
            None => return None,
        };
        if resolved < 0 || resolved as usize >= rank {
            return None;
        }
        Some(resolved as usize)
    } else if (axis as usize) < rank {
        Some(axis as usize)
    } else {
        None
    }
}

fn clear_flags(flags: &mut [bool]) {
    let mut index = 0;
    while index < flags.len() {
        flags[index] = false;
        index += 1;
    }
}

fn clear_option_usize(out: &mut [Option<usize>]) {
    let mut index = 0;
    while index < out.len() {
        // Pinned Aeneas extracts `out[index] = None` as a `()` write.
        out[index].take();
        index += 1;
    }
}

// Requires every listed axis to be below `out.len()`.
fn bind_kind_indices(listed_axes: &[usize], single: bool, out: &mut [Option<usize>]) {
    let mut index = 0;
    while index < listed_axes.len() {
        out[listed_axes[index]] = Some(if single { 0 } else { index });
        index += 1;
    }
}

// Requires every listed axis to be below `out.len()`.
fn set_listed_flags(listed_axes: &[usize], out: &mut [bool]) {
    let mut index = 0;
    while index < listed_axes.len() {
        out[listed_axes[index]] = true;
        index += 1;
    }
}

/// Writes, for each axis, the index into the R2R kind list that applies to
/// it: `0` for one shared kind, the listed position otherwise, `None` for an
/// axis that is not listed.
///
/// `out_kind_index` is unchanged on `Err`.
pub fn assign_r2r_kind_indices(
    listed_axes: &[usize],
    kinds_len: usize,
    out_kind_index: &mut [Option<usize>],
) -> Result<(), RouteKernelError> {
    if kinds_len != 1 && kinds_len != listed_axes.len() {
        return Err(RouteKernelError::InvalidKinds {
            axes: listed_axes.len(),
            actual: kinds_len,
        });
    }
    if !all_below(listed_axes, out_kind_index.len()) {
        return Err(RouteKernelError::InvalidAxisIndex);
    }
    clear_option_usize(out_kind_index);
    bind_kind_indices(listed_axes, kinds_len == 1, out_kind_index);
    Ok(())
}

/// Flags exactly the listed axes of a DHT request.
///
/// `out_selected` is unchanged on `Err`.
pub fn assign_dht_axes(
    listed_axes: &[usize],
    out_selected: &mut [bool],
) -> Result<(), RouteKernelError> {
    if !all_below(listed_axes, out_selected.len()) {
        return Err(RouteKernelError::InvalidAxisIndex);
    }
    clear_flags(out_selected);
    set_listed_flags(listed_axes, out_selected);
    Ok(())
}

fn fill_identity(out: &mut [usize]) {
    let mut index = 0;
    while index < out.len() {
        out[index] = index;
        index += 1;
    }
}

// Requires `out.len() == axes.len()` and `seen.len() == rank`, all `false`.
fn resolve_listed(
    rank: usize,
    axes: &[isize],
    seen: &mut [bool],
    out: &mut [usize],
) -> Result<usize, RouteKernelError> {
    let mut index = 0;
    while index < axes.len() {
        let resolved = match resolve_axis(rank, axes[index]) {
            Some(resolved) => resolved,
            None => return Err(RouteKernelError::InvalidAxis { axis: axes[index] }),
        };
        if seen[resolved] {
            return Err(RouteKernelError::DuplicateAxis { axis: resolved });
        }
        seen[resolved] = true;
        out[index] = resolved;
        index += 1;
    }
    Ok(axes.len())
}

/// Writes the resolved `axes` to `out` in listed order, or `0..rank` when
/// `axes` is empty, and returns how many it wrote.
///
/// `seen` must hold `rank` flags and `out` exactly the resolved length. On
/// `InvalidAxis` or `DuplicateAxis` the axes before the failing one are written.
pub fn resolve_axes_into(
    rank: usize,
    axes: &[isize],
    seen: &mut [bool],
    out: &mut [usize],
) -> Result<usize, RouteKernelError> {
    let expected = if axes.is_empty() { rank } else { axes.len() };
    if seen.len() != rank || out.len() != expected {
        return Err(RouteKernelError::LengthMismatch);
    }
    clear_flags(seen);
    if axes.is_empty() {
        fill_identity(out);
        return Ok(rank);
    }
    resolve_listed(rank, axes, seen, out)
}

/// Half-spectrum extent `n / 2 + 1` of a real axis of length `n`.
pub fn half_spectrum_len(n: usize) -> usize {
    n / 2 + 1
}

/// The agreed operation word: `operation` in the low 32 bits, then the
/// timing and overlap flags.
pub fn operation_word(operation: u32, timing: bool, overlap: bool) -> u64 {
    (operation as u64)
        | (if timing { 1u64 << 32 } else { 0 })
        | (if overlap { 1u64 << 33 } else { 0 })
}

fn count_occurrences(values: &[usize], value: usize) -> usize {
    let mut count = 0;
    let mut index = 0;
    while index < values.len() {
        if values[index] == value {
            count += 1;
        }
        index += 1;
    }
    count
}

// Requires `axis` to occur exactly once in `prev` and `out.len() == prev.len()`.
fn copy_others(prev: &[usize], axis: usize, out: &mut [usize]) {
    let mut position = 1;
    let mut index = 0;
    while index < prev.len() {
        if prev[index] != axis {
            out[position] = prev[index];
            position += 1;
        }
        index += 1;
    }
}

/// Writes `axis`, then every other entry of `prev` in order, to `out`.
///
/// `axis` must occur exactly once in `prev`; `out` is unchanged on `Err`.
pub fn move_to_front_perm(
    prev: &[usize],
    axis: usize,
    out: &mut [usize],
) -> Result<(), RouteKernelError> {
    if prev.len() != out.len() {
        return Err(RouteKernelError::LengthMismatch);
    }
    if count_occurrences(prev, axis) != 1 {
        return Err(RouteKernelError::PreparationFailed);
    }
    out[0] = axis;
    copy_others(prev, axis, out);
    Ok(())
}

fn all_below(values: &[usize], bound: usize) -> bool {
    let mut index = 0;
    while index < values.len() {
        if values[index] >= bound {
            return false;
        }
        index += 1;
    }
    true
}

fn find_slot(values: &[usize], value: usize) -> Option<usize> {
    let mut index = 0;
    while index < values.len() {
        if values[index] == value {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn first_free_axis(rank: usize, decomp: &[usize]) -> Option<usize> {
    let mut candidate = 0;
    while candidate < rank {
        if find_slot(decomp, candidate).is_none() {
            return Some(candidate);
        }
        candidate += 1;
    }
    None
}

/// Makes `axis` local in one route stage and returns whether the stage
/// redistributes.
///
/// When `axis` is decomposed, its slot takes the smallest free axis at stage
/// `0` and the previous stage's axis afterwards. `decomp` is unchanged on `Err`.
pub fn route_step_decomp(
    rank: usize,
    stage_index: usize,
    axis: usize,
    prev_axis: usize,
    decomp: &mut [usize],
) -> Result<bool, RouteKernelError> {
    if axis >= rank || !all_below(decomp, rank) {
        return Err(RouteKernelError::PreparationFailed);
    }
    let slot = match find_slot(decomp, axis) {
        Some(slot) => slot,
        None => return Ok(false),
    };
    let replacement = if stage_index == 0 {
        match first_free_axis(rank, decomp) {
            Some(candidate) => candidate,
            None => return Err(RouteKernelError::PreparationFailed),
        }
    } else {
        if prev_axis >= rank || find_slot(decomp, prev_axis).is_some() {
            return Err(RouteKernelError::PreparationFailed);
        }
        prev_axis
    };
    decomp[slot] = replacement;
    Ok(true)
}

// Requires `end <= values.len()`. Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn checked_product(values: &[usize], start: usize, end: usize) -> Option<usize> {
    let mut product = 1usize;
    let mut index = start;
    while index < end {
        product = match product.checked_mul(values[index]) {
            Some(next) => next,
            None => return None,
        };
        index += 1;
    }
    Some(product)
}

/// The `[leading, line, trailing]` fold of memory slot `position`, with the
/// extra batches in `trailing`; each product is checked left to right.
pub fn fold_dims(
    memory_shape: &[usize],
    position: usize,
    extra_count: usize,
) -> Result<[usize; 3], RouteKernelError> {
    if position >= memory_shape.len() {
        return Err(RouteKernelError::PreparationFailed);
    }
    let leading = match checked_product(memory_shape, 0, position) {
        Some(leading) => leading,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    let trailing = match checked_product(memory_shape, position + 1, memory_shape.len()) {
        Some(trailing) => trailing,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    let trailing = match trailing.checked_mul(extra_count) {
        Some(trailing) => trailing,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    Ok([leading, memory_shape[position], trailing])
}

/// The compact strides `[1, leading, leading * line]` of a fold.
pub fn fold_strides(dims: [usize; 3]) -> Result<[isize; 3], RouteKernelError> {
    if dims[0] > isize::MAX as usize || dims[1] > isize::MAX as usize {
        return Err(RouteKernelError::PreparationFailed);
    }
    let leading = dims[0] as isize;
    match leading.checked_mul(dims[1] as isize) {
        Some(block) => Ok([1, leading, block]),
        None => Err(RouteKernelError::PreparationFailed),
    }
}

/// The element count of a fold, checked left to right.
pub fn fold_len(dims: [usize; 3]) -> Result<usize, RouteKernelError> {
    let partial = match dims[0].checked_mul(dims[1]) {
        Some(partial) => partial,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    match partial.checked_mul(dims[2]) {
        Some(len) => Ok(len),
        None => Err(RouteKernelError::PreparationFailed),
    }
}

/// Number of endpoint statistics chunks for `batch_count` batches.
pub fn endpoint_chunk_count(batch_count: usize) -> usize {
    batch_count.div_ceil(ENDPOINT_BATCH_CHUNK)
}

/// Batches in the chunk that starts at batch `chunk_start`.
pub fn endpoint_chunk_len(
    batch_count: usize,
    chunk_start: usize,
) -> Result<usize, RouteKernelError> {
    if chunk_start > batch_count {
        return Err(RouteKernelError::PreparationFailed);
    }
    Ok((batch_count - chunk_start).min(ENDPOINT_BATCH_CHUNK))
}

/// The endpoint walk layout of a C2R boundary buffer, `None` when it is empty.
pub fn parse_boundary_endpoint_layout(
    values_len: usize,
    local_len: usize,
    local_axis_len: usize,
    global_axis_start: usize,
    stride: usize,
    real_len: usize,
) -> Result<Option<BoundaryEndpointLayoutKernel>, RouteKernelError> {
    if values_len == 0 {
        return Ok(None);
    }
    if local_len == 0
        || local_axis_len == 0
        || stride == 0
        || real_len == 0
        || !values_len.is_multiple_of(local_len)
    {
        return Err(RouteKernelError::PreparationFailed);
    }
    let complex_len = half_spectrum_len(real_len);
    let axis_end = match global_axis_start.checked_add(local_axis_len) {
        Some(axis_end) => axis_end,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    let line_block = match local_axis_len.checked_mul(stride) {
        Some(line_block) => line_block,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    if axis_end > complex_len || line_block == 0 || !local_len.is_multiple_of(line_block) {
        return Err(RouteKernelError::PreparationFailed);
    }
    Ok(Some(BoundaryEndpointLayoutKernel {
        complex_len,
        axis_end,
        line_block,
        outer_count: local_len / line_block,
        batch_count: values_len / local_len,
        plane_count: if real_len.is_multiple_of(2) { 2 } else { 1 },
    }))
}
