//! Standalone transpose and region-walk kernels (`PencilSpec.Impl.TransposeKernel`).

/// A half-open `start..end` range on one axis.
#[derive(Clone, Copy)]
pub struct AxisRange {
    pub start: usize,
    pub end: usize,
}

/// The scalar part of a region walk; strides and extents go to output slices.
pub struct RegionWalkSummary {
    pub start: usize,
    pub outer_len: usize,
    pub run_len: usize,
    pub run_stride: usize,
    pub max_offset: usize,
}

/// Summary of an axis-fused local transpose plan; fused extents and strides go to the caller's
/// output slices.
pub struct FusedPlanSummary {
    pub rank: usize,
    pub src_unit_axis: Option<usize>,
}

pub enum TransposeKernelError {
    OutOfBounds {
        axis: usize,
    },
    Duplicate {
        axis: usize,
    },
    InvalidDecompositionRank,
    CountOverflow,
    PreparationFailed,
    LengthMismatch,
    SourceLayoutMismatch,
    DestinationLayoutMismatch,
    ExtraShapeMismatch,
    WorkspaceTooSmall {
        send_required: usize,
        send_len: usize,
        receive_required: usize,
        receive_len: usize,
    },
}

/// One peer of a distributed transpose plan: its rank in the subcommunicator along the changed
/// axis, its coordinate there, and the spatial lengths and displacements of its send and receive
/// segments.
#[derive(Clone, Copy)]
pub struct PeerSegment {
    pub rank: usize,
    pub coordinate: usize,
    pub send_len: usize,
    pub receive_len: usize,
    pub send_displacement: usize,
    pub receive_displacement: usize,
}

/// The extra count and the two storage lengths of an exchange whose preparation passed.
#[derive(Clone, Copy)]
pub struct ExchangeKey {
    pub extra_count: usize,
    pub source_len: usize,
    pub destination_len: usize,
}

/// The workspace lengths of an exchange.
pub struct ExchangeRequirements {
    pub send_len: usize,
    pub receive_len: usize,
}

/// The schema word of the transpose plan and execution descriptors and headers.
pub const DESCRIPTOR_SCHEMA: u64 = 2;

/// Checks that `axes` are distinct and below `dimensions`, using `seen` as scratch. Reports the
/// first offending axis in scan order.
pub fn validate_axes(
    dimensions: usize,
    axes: &[usize],
    seen: &mut [bool],
) -> Result<(), TransposeKernelError> {
    if seen.len() != dimensions {
        return Err(TransposeKernelError::LengthMismatch);
    }
    clear_flags(seen);
    mark_axes(axes, seen)
}

fn clear_flags(seen: &mut [bool]) {
    let mut i = 0usize;
    while i < seen.len() {
        seen[i] = false;
        i += 1;
    }
}

fn mark_axes(axes: &[usize], seen: &mut [bool]) -> Result<(), TransposeKernelError> {
    let mut i = 0usize;
    while i < axes.len() {
        let axis = axes[i];
        if axis >= seen.len() {
            return Err(TransposeKernelError::OutOfBounds { axis });
        }
        if seen[axis] {
            return Err(TransposeKernelError::Duplicate { axis });
        }
        seen[axis] = true;
        i += 1;
    }
    Ok(())
}

/// Validates `axes` as a permutation of `0..axes.len()` and writes its inverse
/// (`inverse[axes[pos]] = pos`).
pub fn invert_permutation(
    axes: &[usize],
    seen: &mut [bool],
    inverse: &mut [usize],
) -> Result<(), TransposeKernelError> {
    if seen.len() != axes.len() || inverse.len() != axes.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    validate_axes(axes.len(), axes, seen)?;
    write_inverse(axes, inverse);
    Ok(())
}

fn write_inverse(axes: &[usize], inverse: &mut [usize]) {
    let mut pos = 0usize;
    while pos < axes.len() {
        inverse[axes[pos]] = pos;
        pos += 1;
    }
}

/// A decomposition distributes between one and `spatial_dimensions` axes.
pub fn validate_decomposition_rank(
    spatial_dimensions: usize,
    topology_dimensions: usize,
) -> Result<(), TransposeKernelError> {
    if topology_dimensions == 0 || topology_dimensions > spatial_dimensions {
        return Err(TransposeKernelError::InvalidDecompositionRank);
    }
    Ok(())
}

/// Fills `out` with `default`, then writes `out[axes[i]] = values[i]`. Every check runs before
/// `out` is touched.
pub fn complete_axes(
    axes: &[usize],
    values: &[usize],
    default: usize,
    out: &mut [usize],
) -> Result<(), TransposeKernelError> {
    if axes.len() != values.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    axes_below(axes, out.len())?;
    fill(out, default);
    scatter(axes, values, out);
    Ok(())
}

fn axes_below(axes: &[usize], bound: usize) -> Result<(), TransposeKernelError> {
    let mut i = 0usize;
    while i < axes.len() {
        let axis = axes[i];
        if axis >= bound {
            return Err(TransposeKernelError::OutOfBounds { axis });
        }
        i += 1;
    }
    Ok(())
}

fn fill(out: &mut [usize], value: usize) {
    let mut i = 0usize;
    while i < out.len() {
        out[i] = value;
        i += 1;
    }
}

fn scatter(axes: &[usize], values: &[usize], out: &mut [usize]) {
    let mut i = 0usize;
    while i < axes.len() {
        out[axes[i]] = values[i];
        i += 1;
    }
}

/// The single index where the decompositions differ, or `None` when none or several do.
pub fn single_changed_axis(
    source_decomp: &[usize],
    dest_decomp: &[usize],
) -> Result<Option<usize>, TransposeKernelError> {
    if source_decomp.len() != dest_decomp.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    Ok(find_single_change(source_decomp, dest_decomp))
}

fn find_single_change(source: &[usize], dest: &[usize]) -> Option<usize> {
    let mut changed: Option<usize> = None;
    let mut axis = 0usize;
    while axis < source.len() {
        if source[axis] != dest[axis] {
            if changed.is_some() {
                return None;
            }
            changed = Some(axis);
        }
        axis += 1;
    }
    changed
}

/// Per-axis intersection; an empty intersection becomes `start..start`.
pub fn intersect_ranges(
    left: &[AxisRange],
    right: &[AxisRange],
    out: &mut [AxisRange],
) -> Result<(), TransposeKernelError> {
    if left.len() != right.len() || out.len() != left.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    write_intersections(left, right, out);
    Ok(())
}

fn write_intersections(left: &[AxisRange], right: &[AxisRange], out: &mut [AxisRange]) {
    let mut axis = 0usize;
    while axis < left.len() {
        let start = left[axis].start.max(right[axis].start);
        let end = left[axis].end.min(right[axis].end);
        out[axis] = if start < end {
            AxisRange { start, end }
        } else {
            AxisRange { start, end: start }
        };
        axis += 1;
    }
}

/// Number of coordinates in `region`. An inverted range fails even after a zero-length axis; a
/// zero-length axis then wins over product overflow.
pub fn region_spatial_len(region: &[AxisRange]) -> Result<usize, TransposeKernelError> {
    match region_has_zero(region) {
        Ok(true) => return Ok(0),
        Ok(false) => {}
        Err(err) => return Err(err),
    }
    region_product(region)
}

fn region_has_zero(region: &[AxisRange]) -> Result<bool, TransposeKernelError> {
    let mut has_zero = false;
    let mut axis = 0usize;
    while axis < region.len() {
        let range = region[axis];
        if range.end < range.start {
            return Err(TransposeKernelError::PreparationFailed);
        }
        if range.end == range.start {
            has_zero = true;
        }
        axis += 1;
    }
    Ok(has_zero)
}

fn region_product(region: &[AxisRange]) -> Result<usize, TransposeKernelError> {
    let mut product = 1usize;
    let mut axis = 0usize;
    while axis < region.len() {
        let range = region[axis];
        product = match product.checked_mul(range.end - range.start) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        axis += 1;
    }
    Ok(product)
}

/// Fills the peer table of a plan: peer `i` gets rank `i`, the spatial lengths of its send region
/// `send_regions[i * n..(i + 1) * n]` and receive region (the same slice of `receive_regions`),
/// and the running sums of the earlier peers' lengths as displacements. Its coordinate is kept.
pub fn fill_peer_segments(
    send_regions: &[AxisRange],
    receive_regions: &[AxisRange],
    n: usize,
    segments: &mut [PeerSegment],
) -> Result<(), TransposeKernelError> {
    let axes = match segments.len().checked_mul(n) {
        Some(axes) => axes,
        None => return Err(TransposeKernelError::LengthMismatch),
    };
    if send_regions.len() != axes || receive_regions.len() != axes {
        return Err(TransposeKernelError::LengthMismatch);
    }
    let mut send_displacement = 0usize;
    let mut receive_displacement = 0usize;
    let mut at = 0usize;
    let mut i = 0usize;
    while i < segments.len() {
        let next = at + n;
        let (segment, next_send, next_receive) = peer_segment(
            &send_regions[at..next],
            &receive_regions[at..next],
            i,
            segments[i].coordinate,
            send_displacement,
            receive_displacement,
        )?;
        segments[i] = segment;
        send_displacement = next_send;
        receive_displacement = next_receive;
        at = next;
        i += 1;
    }
    Ok(())
}

/// One peer of [`fill_peer_segments`]: its segment and the displacements after it.
fn peer_segment(
    send_region: &[AxisRange],
    receive_region: &[AxisRange],
    rank: usize,
    coordinate: usize,
    send_displacement: usize,
    receive_displacement: usize,
) -> Result<(PeerSegment, usize, usize), TransposeKernelError> {
    let send_len = region_spatial_len(send_region)?;
    let receive_len = region_spatial_len(receive_region)?;
    let next_send = match send_displacement.checked_add(send_len) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    let next_receive = match receive_displacement.checked_add(receive_len) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    let segment = PeerSegment {
        rank,
        coordinate,
        send_len,
        receive_len,
        send_displacement,
        receive_displacement,
    };
    Ok((segment, next_send, next_receive))
}

/// Scales a peer's spatial lengths and displacements by the batch size.
pub fn peer_scaled(
    send_spatial_len: usize,
    receive_spatial_len: usize,
    send_spatial_displacement: usize,
    receive_spatial_displacement: usize,
    batch: usize,
) -> Result<(usize, usize, usize, usize), TransposeKernelError> {
    let send_count = match send_spatial_len.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let receive_count = match receive_spatial_len.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let send_displacement = match send_spatial_displacement.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let receive_displacement = match receive_spatial_displacement.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    Ok((
        send_count,
        receive_count,
        send_displacement,
        receive_displacement,
    ))
}

/// Checks that `count` (and the displacement, when MPI receives it) fits the MPI count type
/// whose maximum is `count_max`, and that their sum fits `usize`.
pub fn checked_mpi_count(
    count: usize,
    displacement: usize,
    check_displacement: bool,
    count_max: usize,
) -> Result<usize, TransposeKernelError> {
    if count > count_max {
        return Err(TransposeKernelError::CountOverflow);
    }
    if check_displacement && displacement > count_max {
        return Err(TransposeKernelError::CountOverflow);
    }
    match count.checked_add(displacement) {
        Some(_) => Ok(count),
        None => Err(TransposeKernelError::CountOverflow),
    }
}

/// One peer's turn of [`workspace_requirements`]: scales the peer's lengths and displacements by
/// `batch`, checks both directions against the MPI count limits, and adds the scaled lengths to
/// the running totals. Every failure is `CountOverflow`.
pub fn requirements_step(
    send_total: usize,
    receive_total: usize,
    segment: PeerSegment,
    batch: usize,
    check_displacement: bool,
    count_max: usize,
) -> Result<(usize, usize), TransposeKernelError> {
    let (send_count, receive_count, send_displacement, receive_displacement) = peer_scaled(
        segment.send_len,
        segment.receive_len,
        segment.send_displacement,
        segment.receive_displacement,
        batch,
    )?;
    checked_mpi_count(send_count, send_displacement, check_displacement, count_max)?;
    checked_mpi_count(
        receive_count,
        receive_displacement,
        check_displacement,
        count_max,
    )?;
    let send = match send_total.checked_add(send_count) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    match receive_total.checked_add(receive_count) {
        Some(receive) => Ok((send, receive)),
        None => Err(TransposeKernelError::CountOverflow),
    }
}

/// The initialized send and receive lengths an exchange of `segments` needs for `batch` extra
/// elements: the sums of the scaled spatial lengths, after the count checks of every peer.
pub fn workspace_requirements(
    segments: &[PeerSegment],
    batch: usize,
    check_displacement: bool,
    count_max: usize,
) -> Result<(usize, usize), TransposeKernelError> {
    let mut send = 0usize;
    let mut receive = 0usize;
    let mut i = 0usize;
    while i < segments.len() {
        let (next_send, next_receive) = requirements_step(
            send,
            receive,
            segments[i],
            batch,
            check_displacement,
            count_max,
        )?;
        send = next_send;
        receive = next_receive;
        i += 1;
    }
    Ok((send, receive))
}

/// The workspace check: the initialized lengths, not the capacities, must reach the requirements.
#[inline]
pub fn ensure_workspace(
    send_required: usize,
    send_len: usize,
    receive_required: usize,
    receive_len: usize,
) -> Result<(), TransposeKernelError> {
    if send_len < send_required || receive_len < receive_required {
        return Err(TransposeKernelError::WorkspaceTooSmall {
            send_required,
            send_len,
            receive_required,
            receive_len,
        });
    }
    Ok(())
}

/// Whether `cached` holds `key`.
#[inline]
pub fn cache_hit(cached: Option<ExchangeKey>, key: ExchangeKey) -> bool {
    match cached {
        Some(old) => {
            old.extra_count == key.extra_count
                && old.source_len == key.source_len
                && old.destination_len == key.destination_len
        }
        None => false,
    }
}

/// The requirements of an exchange with `key`, computed for the key's extra count, and their
/// workspace check.
#[inline]
pub fn exchange_requirements(
    key: ExchangeKey,
    segments: &[PeerSegment],
    check_displacement: bool,
    count_max: usize,
    workspace_send_len: usize,
    workspace_receive_len: usize,
) -> Result<ExchangeRequirements, TransposeKernelError> {
    let (send_len, receive_len) =
        workspace_requirements(segments, key.extra_count, check_displacement, count_max)?;
    ensure_workspace(
        send_len,
        workspace_send_len,
        receive_len,
        workspace_receive_len,
    )?;
    Ok(ExchangeRequirements {
        send_len,
        receive_len,
    })
}

/// Checks one peer of a prepared exchange and returns its scaled send count, receive count, send
/// displacement and receive displacement: the rank and coordinate bounds, the scaling and the MPI
/// count limits of both directions, then the ends of both partitions against the requirements.
#[allow(clippy::too_many_arguments)]
pub fn peer_counts(
    segment: PeerSegment,
    batch: usize,
    peer_count: usize,
    coordinate_extent: usize,
    check_displacement: bool,
    count_max: usize,
    send_required: usize,
    receive_required: usize,
) -> Result<(usize, usize, usize, usize), TransposeKernelError> {
    if segment.rank >= peer_count || segment.coordinate >= coordinate_extent {
        return Err(TransposeKernelError::PreparationFailed);
    }
    let (send_count, receive_count, send_displacement, receive_displacement) = peer_scaled(
        segment.send_len,
        segment.receive_len,
        segment.send_displacement,
        segment.receive_displacement,
        batch,
    )?;
    checked_mpi_count(send_count, send_displacement, check_displacement, count_max)?;
    checked_mpi_count(
        receive_count,
        receive_displacement,
        check_displacement,
        count_max,
    )?;
    if send_count + send_displacement > send_required
        || receive_count + receive_displacement > receive_required
    {
        return Err(TransposeKernelError::PreparationFailed);
    }
    Ok((
        send_count,
        receive_count,
        send_displacement,
        receive_displacement,
    ))
}

/// Writes every peer's counts at its rank, and its displacements too when `check_displacement`
/// (Alltoallv), after checking it with [`peer_counts`]. The first failing peer's error wins.
#[allow(clippy::too_many_arguments)]
fn write_peer_counts(
    segments: &[PeerSegment],
    batch: usize,
    coordinate_extent: usize,
    check_displacement: bool,
    count_max: usize,
    send_required: usize,
    receive_required: usize,
    send_counts: &mut [i32],
    send_displacements: &mut [i32],
    receive_counts: &mut [i32],
    receive_displacements: &mut [i32],
) -> Result<(), TransposeKernelError> {
    let mut i = 0usize;
    while i < segments.len() {
        let segment = segments[i];
        let (send_count, receive_count, send_displacement, receive_displacement) = peer_counts(
            segment,
            batch,
            segments.len(),
            coordinate_extent,
            check_displacement,
            count_max,
            send_required,
            receive_required,
        )?;
        send_counts[segment.rank] = send_count as i32;
        receive_counts[segment.rank] = receive_count as i32;
        if check_displacement {
            send_displacements[segment.rank] = send_displacement as i32;
            receive_displacements[segment.rank] = receive_displacement as i32;
        }
        i += 1;
    }
    Ok(())
}

/// The sum of nonnegative `counts`, or `None` when one is negative or the sum overflows `usize`.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn counts_total(counts: &[i32]) -> Option<usize> {
    let mut total = 0usize;
    let mut i = 0usize;
    while i < counts.len() {
        let count = counts[i];
        if count < 0 {
            return None;
        }
        total = match total.checked_add(count as usize) {
            Some(value) => value,
            None => return None,
        };
        i += 1;
    }
    Some(total)
}

/// Fills the per-rank counts of an exchange with [`write_peer_counts`], then requires the
/// requirements to be the storage lengths of `key` and the counts to sum to them. With
/// `check_displacement` (Alltoallv), the self peer's counts are then zeroed: its data moves by the
/// direct copy. The four count vectors hold one entry per peer (the displacements none without
/// `check_displacement`).
#[allow(clippy::too_many_arguments)]
pub fn fill_exchange_counts(
    segments: &[PeerSegment],
    key: ExchangeKey,
    coordinate_extent: usize,
    check_displacement: bool,
    count_max: usize,
    send_required: usize,
    receive_required: usize,
    self_index: usize,
    send_counts: &mut [i32],
    send_displacements: &mut [i32],
    receive_counts: &mut [i32],
    receive_displacements: &mut [i32],
) -> Result<(), TransposeKernelError> {
    let displacements = if check_displacement {
        segments.len()
    } else {
        0
    };
    if send_counts.len() != segments.len()
        || receive_counts.len() != segments.len()
        || send_displacements.len() != displacements
        || receive_displacements.len() != displacements
        || self_index >= segments.len()
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    write_peer_counts(
        segments,
        key.extra_count,
        coordinate_extent,
        check_displacement,
        count_max,
        send_required,
        receive_required,
        send_counts,
        send_displacements,
        receive_counts,
        receive_displacements,
    )?;
    if send_required != key.source_len || receive_required != key.destination_len {
        return Err(TransposeKernelError::PreparationFailed);
    }
    let send_total_matches = match counts_total(send_counts) {
        Some(total) => total == key.source_len,
        None => false,
    };
    let receive_total_matches = match counts_total(receive_counts) {
        Some(total) => total == key.destination_len,
        None => false,
    };
    if !send_total_matches || !receive_total_matches {
        return Err(TransposeKernelError::PreparationFailed);
    }
    if check_displacement {
        let rank = segments[self_index].rank;
        send_counts[rank] = 0;
        receive_counts[rank] = 0;
    }
    Ok(())
}

/// Whether one peer's regions match its segment and fit the storage: each region's spatial length
/// is the segment's, and [`validate_region_offsets`] accepts the send region in the source layout
/// and the receive region in the destination layout.
#[allow(clippy::too_many_arguments)]
fn peer_regions_ok(
    segment: PeerSegment,
    send_region: &[AxisRange],
    receive_region: &[AxisRange],
    source_ranges: &[AxisRange],
    source_shape_memory: &[usize],
    source_perm: &[usize],
    source_local_len: usize,
    source_len: usize,
    destination_ranges: &[AxisRange],
    destination_shape_memory: &[usize],
    destination_perm: &[usize],
    destination_local_len: usize,
    destination_len: usize,
    extra_count: usize,
) -> bool {
    let send_len = match region_spatial_len(send_region) {
        Ok(len) => len,
        Err(_) => return false,
    };
    let receive_len = match region_spatial_len(receive_region) {
        Ok(len) => len,
        Err(_) => return false,
    };
    if send_len != segment.send_len || receive_len != segment.receive_len {
        return false;
    }
    match validate_region_offsets(
        source_ranges,
        source_shape_memory,
        source_perm,
        source_local_len,
        source_len,
        send_region,
        extra_count,
    ) {
        Ok(()) => {}
        Err(_) => return false,
    }
    match validate_region_offsets(
        destination_ranges,
        destination_shape_memory,
        destination_perm,
        destination_local_len,
        destination_len,
        receive_region,
        extra_count,
    ) {
        Ok(()) => true,
        Err(_) => false,
    }
}

/// Checks every peer's regions with [`peer_regions_ok`]. Peer `i`'s send and receive regions are
/// `send_regions[i * n..(i + 1) * n]` and the same slice of `receive_regions`, where `n` is the
/// rank of the layouts.
#[allow(clippy::too_many_arguments)]
pub fn check_peer_regions(
    segments: &[PeerSegment],
    send_regions: &[AxisRange],
    receive_regions: &[AxisRange],
    source_ranges: &[AxisRange],
    source_shape_memory: &[usize],
    source_perm: &[usize],
    source_local_len: usize,
    source_len: usize,
    destination_ranges: &[AxisRange],
    destination_shape_memory: &[usize],
    destination_perm: &[usize],
    destination_local_len: usize,
    destination_len: usize,
    extra_count: usize,
) -> Result<(), TransposeKernelError> {
    let n = source_ranges.len();
    let axes = match segments.len().checked_mul(n) {
        Some(axes) => axes,
        None => return Err(TransposeKernelError::LengthMismatch),
    };
    if send_regions.len() != axes || receive_regions.len() != axes || destination_ranges.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    let mut at = 0usize;
    let mut i = 0usize;
    while i < segments.len() {
        let next = at + n;
        if !peer_regions_ok(
            segments[i],
            &send_regions[at..next],
            &receive_regions[at..next],
            source_ranges,
            source_shape_memory,
            source_perm,
            source_local_len,
            source_len,
            destination_ranges,
            destination_shape_memory,
            destination_perm,
            destination_local_len,
            destination_len,
            extra_count,
        ) {
            return Err(TransposeKernelError::PreparationFailed);
        }
        at = next;
        i += 1;
    }
    Ok(())
}

/// The layout checks of an out-of-place execution: the source view's layout, the destination
/// view's layout, then equal extra extents.
#[inline]
pub fn views_gate(
    source_matches: bool,
    destination_matches: bool,
    source_extra: &[usize],
    destination_extra: &[usize],
) -> Result<(), TransposeKernelError> {
    if !source_matches {
        return Err(TransposeKernelError::SourceLayoutMismatch);
    }
    if !destination_matches {
        return Err(TransposeKernelError::DestinationLayoutMismatch);
    }
    if !same_extents(source_extra, destination_extra) {
        return Err(TransposeKernelError::ExtraShapeMismatch);
    }
    Ok(())
}

#[inline]
fn same_extents(left: &[usize], right: &[usize]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut same = true;
    let mut i = 0usize;
    while i < left.len() {
        if left[i] != right[i] {
            same = false;
        }
        i += 1;
    }
    same
}

/// The layout checks of an in-place execution after the active layout is read: the active layout
/// is the plan's source, then the array registers the plan's destination.
#[inline]
pub fn in_place_gate(source_matches: bool, registered: bool) -> Result<(), TransposeKernelError> {
    if !source_matches {
        return Err(TransposeKernelError::SourceLayoutMismatch);
    }
    if !registered {
        return Err(TransposeKernelError::DestinationLayoutMismatch);
    }
    Ok(())
}

/// The word count of an execution descriptor whose plan descriptor, extra shapes and type names
/// have the given lengths: four head words, the plan descriptor, each extra shape with its rank,
/// the element size and alignment, and each type name as its byte length and its bytes packed
/// eight per word.
#[inline]
pub fn execute_descriptor_len(
    plan: usize,
    source_extra: usize,
    destination_extra: usize,
    element_name: usize,
    output_name: usize,
) -> usize {
    4 + plan
        + (1 + source_extra)
        + (1 + destination_extra)
        + 2
        + name_word_count(element_name)
        + name_word_count(output_name)
}

#[inline]
fn name_word_count(bytes: usize) -> usize {
    1 + bytes / 8 + if bytes.is_multiple_of(8) { 0 } else { 1 }
}

/// Word `index` of an execution descriptor, `index < execute_descriptor_len(..)` of its parts:
/// the schema, the operation, `N` and `M`, the plan descriptor, the source and destination extra
/// shapes, each as its rank and extents, the element size and alignment, then the element and
/// output type names, each as its byte length and its bytes packed eight per little-endian word.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn execute_descriptor_word(
    index: usize,
    operation: u64,
    n: usize,
    m: usize,
    plan: &[u64],
    source_extra: &[usize],
    destination_extra: &[usize],
    size: usize,
    align: usize,
    element_name: &[u8],
    output_name: &[u8],
) -> u64 {
    if index == 0 {
        return DESCRIPTOR_SCHEMA;
    }
    if index == 1 {
        return operation;
    }
    if index == 2 {
        return n as u64;
    }
    if index == 3 {
        return m as u64;
    }
    let at = index - 4;
    if at < plan.len() {
        return plan[at];
    }
    let at = at - plan.len();
    if at <= source_extra.len() {
        return shape_word(source_extra, at);
    }
    let at = at - (source_extra.len() + 1);
    if at <= destination_extra.len() {
        return shape_word(destination_extra, at);
    }
    let at = at - (destination_extra.len() + 1);
    if at == 0 {
        return size as u64;
    }
    if at == 1 {
        return align as u64;
    }
    let at = at - 2;
    let element_words = name_word_count(element_name.len());
    if at < element_words {
        return name_word(element_name, at);
    }
    name_word(output_name, at - element_words)
}

// Word `at` of a shape: its rank, then its extents.
#[inline]
fn shape_word(shape: &[usize], at: usize) -> u64 {
    if at == 0 {
        return shape.len() as u64;
    }
    shape[at - 1] as u64
}

// Word `at` of a name: its byte length, then eight bytes per little-endian word, the last one
// zero-padded.
#[inline]
fn name_word(name: &[u8], at: usize) -> u64 {
    if at == 0 {
        return name.len() as u64;
    }
    let first = (at - 1) * 8;
    let rest = name.len() - first;
    let mut word = 0u64;
    let mut j = 0usize;
    while j < 8 && j < rest {
        word |= (name[first + j] as u64) << (8 * j);
        j += 1;
    }
    word
}

/// The header agreed before an execution descriptor: the schema, the operation, `N`, `M` and the
/// descriptor's word count.
#[inline]
pub fn execute_header(operation: u64, n: usize, m: usize, len: usize) -> [u64; 5] {
    [DESCRIPTOR_SCHEMA, operation, n as u64, m as u64, len as u64]
}

/// Word count of a plan descriptor: six header words, four per topology axis and four per
/// spatial axis.
pub fn plan_descriptor_len(n: usize, m: usize) -> Result<usize, TransposeKernelError> {
    let axes = match n.checked_add(m) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let axis_words = match axes.checked_mul(4) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    match 6usize.checked_add(axis_words) {
        Some(value) => Ok(value),
        None => Err(TransposeKernelError::CountOverflow),
    }
}

/// Bounds a region's storage offsets with metadata only: the last corner of a nonempty in-box
/// region must lie inside the local block and the last extra block inside `storage_len`.
pub fn validate_region_offsets(
    local_ranges: &[AxisRange],
    local_shape_memory: &[usize],
    perm_axes: &[usize],
    local_len: usize,
    storage_len: usize,
    region: &[AxisRange],
    extra_count: usize,
) -> Result<(), TransposeKernelError> {
    let n = region.len();
    if local_ranges.len() != n || local_shape_memory.len() != n || perm_axes.len() != n {
        return Err(TransposeKernelError::LengthMismatch);
    }
    if extra_count == 0 {
        return Ok(());
    }
    match region_spatial_len(region) {
        Ok(0) => return Ok(()),
        Ok(_) => {}
        Err(err) => return Err(err),
    }
    region_inside(local_ranges, region)?;
    let max_spatial = last_corner_offset(local_ranges, local_shape_memory, perm_axes, region)?;
    if max_spatial >= local_len {
        return Err(TransposeKernelError::PreparationFailed);
    }
    let extra_offset = match (extra_count - 1).checked_mul(local_len) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    let max_offset = match extra_offset.checked_add(max_spatial) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    if max_offset >= storage_len {
        return Err(TransposeKernelError::PreparationFailed);
    }
    Ok(())
}

fn region_inside(
    local_ranges: &[AxisRange],
    region: &[AxisRange],
) -> Result<(), TransposeKernelError> {
    let mut axis = 0usize;
    while axis < region.len() {
        let local = local_ranges[axis];
        let requested = region[axis];
        if requested.start < local.start || requested.end > local.end {
            return Err(TransposeKernelError::PreparationFailed);
        }
        axis += 1;
    }
    Ok(())
}

// Column-major offset of the region's last corner, permuted into memory order.
fn last_corner_offset(
    local_ranges: &[AxisRange],
    local_shape_memory: &[usize],
    perm_axes: &[usize],
    region: &[AxisRange],
) -> Result<usize, TransposeKernelError> {
    let mut offset = 0usize;
    let mut stride = 1usize;
    let mut pos = 0usize;
    while pos < perm_axes.len() {
        let axis = perm_axes[pos];
        if axis >= region.len() {
            return Err(TransposeKernelError::PreparationFailed);
        }
        let index = region[axis].end - 1 - local_ranges[axis].start;
        let extent = local_shape_memory[pos];
        if index >= extent {
            return Err(TransposeKernelError::PreparationFailed);
        }
        let term = match index.checked_mul(stride) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        offset = match offset.checked_add(term) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        if pos + 1 < perm_axes.len() {
            stride = match stride.checked_mul(extent) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        pos += 1;
    }
    Ok(offset)
}

/// Builds the walk of a nonempty in-box `region`: per-axis strides and extents into the output
/// slices, and the scalar summary.
pub fn build_region_walk(
    local_ranges: &[AxisRange],
    shape_memory: &[usize],
    perm_axes: &[usize],
    region: &[AxisRange],
    stride_out: &mut [usize],
    extent_out: &mut [usize],
) -> Result<RegionWalkSummary, TransposeKernelError> {
    let n = region.len();
    if local_ranges.len() != n
        || shape_memory.len() != n
        || perm_axes.len() != n
        || stride_out.len() != n
        || extent_out.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    region_nonempty_inside(local_ranges, region)?;
    match axes_below(perm_axes, n) {
        Ok(()) => {}
        Err(_) => return Err(TransposeKernelError::PreparationFailed),
    }
    fill(stride_out, 0);
    write_walk_strides(shape_memory, perm_axes, stride_out)?;
    walk_summary(local_ranges, region, stride_out, extent_out)
}

fn region_nonempty_inside(
    local_ranges: &[AxisRange],
    region: &[AxisRange],
) -> Result<(), TransposeKernelError> {
    let mut axis = 0usize;
    while axis < region.len() {
        let local = local_ranges[axis];
        let requested = region[axis];
        if requested.start < local.start
            || requested.start >= requested.end
            || requested.end > local.end
        {
            return Err(TransposeKernelError::PreparationFailed);
        }
        axis += 1;
    }
    Ok(())
}

fn write_walk_strides(
    shape_memory: &[usize],
    perm_axes: &[usize],
    stride_out: &mut [usize],
) -> Result<(), TransposeKernelError> {
    let mut running = 1usize;
    let mut pos = 0usize;
    while pos < perm_axes.len() {
        stride_out[perm_axes[pos]] = running;
        if pos + 1 < perm_axes.len() {
            running = match running.checked_mul(shape_memory[pos]) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        pos += 1;
    }
    Ok(())
}

fn walk_summary(
    local_ranges: &[AxisRange],
    region: &[AxisRange],
    stride: &[usize],
    extent_out: &mut [usize],
) -> Result<RegionWalkSummary, TransposeKernelError> {
    let mut start = 0usize;
    let mut offset_span = 0usize;
    let mut outer_len = 1usize;
    let mut run_len = 0usize;
    let mut run_stride = 0usize;
    let mut axis = 0usize;
    while axis < region.len() {
        let requested = region[axis];
        let length = requested.end - requested.start;
        let first = requested.start - local_ranges[axis].start;
        let last = length - 1;
        extent_out[axis] = length;
        let start_term = match first.checked_mul(stride[axis]) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        start = match start.checked_add(start_term) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        let span_term = match last.checked_mul(stride[axis]) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        offset_span = match offset_span.checked_add(span_term) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        if axis == 0 {
            run_len = length;
            run_stride = stride[axis];
        } else {
            outer_len = match outer_len.checked_mul(length) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        axis += 1;
    }
    let max_offset = match start.checked_add(offset_span) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    Ok(RegionWalkSummary {
        start,
        outer_len,
        run_len,
        run_stride,
        max_offset,
    })
}

/// Re-indexes a walk's inputs by the wire axis order `wire_perm` (wire axis `k` is logical axis
/// `wire_perm[k]`, a permutation of `0..n`): `ranges_out[k] = local_ranges[wire_perm[k]]`,
/// `region_out[k] = region[wire_perm[k]]`, and memory position `m` holds wire axis
/// `wire_inv[perm_axes[m]]`, where `wire_inv` receives the inverse of `wire_perm`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn permute_walk_axes(
    local_ranges: &[AxisRange],
    region: &[AxisRange],
    perm_axes: &[usize],
    wire_perm: &[usize],
    wire_inv: &mut [usize],
    ranges_out: &mut [AxisRange],
    region_out: &mut [AxisRange],
    perm_out: &mut [usize],
) -> Result<(), TransposeKernelError> {
    let n = wire_perm.len();
    if local_ranges.len() != n
        || region.len() != n
        || perm_axes.len() != n
        || wire_inv.len() != n
        || ranges_out.len() != n
        || region_out.len() != n
        || perm_out.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    write_inverse(wire_perm, wire_inv);
    gather_ranges(local_ranges, wire_perm, ranges_out);
    gather_ranges(region, wire_perm, region_out);
    let mut pos = 0usize;
    while pos < n {
        perm_out[pos] = wire_inv[perm_axes[pos]];
        pos += 1;
    }
    Ok(())
}

#[inline(always)]
fn gather_ranges(ranges: &[AxisRange], axes: &[usize], out: &mut [AxisRange]) {
    let mut k = 0usize;
    while k < axes.len() {
        out[k] = ranges[axes[k]];
        k += 1;
    }
}

/// Copies a region between two walks over the same `extent` (`outer_len` runs of `extent[0]`
/// elements): `dst[d] = src[s]` for every position of the region, where a side's offsets come from
/// its `start` and `stride` (`run_stride` is `stride[0]`) and, when `packed`, from consecutive
/// payload order instead (the side's strides are then unused). Runs whose side strides are not both one use the cache-oblivious 2D tiles of
/// `copy_region_tiles` when the region has two or three axes and two unit-stride axes exist;
/// otherwise `copy_region_runs` copies run by run. A region dense on both sides (`dense_side`) is
/// copied in contiguous chunks of `max(512, run_len)` elements, with a shorter final tail when the
/// total length is not a multiple of the chunk size. Both counters must be zero on axes `1..`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn copy_region<T: Copy>(
    extent: &[usize],
    outer_len: usize,
    src_packed: bool,
    src_start: usize,
    src_run_stride: usize,
    src_stride: &[usize],
    src_counter: &mut [usize],
    dst_packed: bool,
    dst_start: usize,
    dst_run_stride: usize,
    dst_stride: &[usize],
    dst_counter: &mut [usize],
    src: &[T],
    dst: &mut [T],
) -> Result<(), TransposeKernelError> {
    let n = extent.len();
    if n == 0
        || src_stride.len() != n
        || dst_stride.len() != n
        || src_counter.len() != n
        || dst_counter.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    let run_len = extent[0];
    if run_len == 0 {
        return Ok(());
    }
    let src_run = if src_packed { 1 } else { src_run_stride };
    let dst_run = if dst_packed { 1 } else { dst_run_stride };
    let unit_runs = (src_run == 1) & (dst_run == 1);
    if dense_region(
        unit_runs, src_packed, src_stride, dst_packed, dst_stride, extent,
    ) {
        let src_off = if src_packed { 0 } else { src_start };
        let dst_off = if dst_packed { 0 } else { dst_start };
        let chunk = if run_len < DENSE_CHUNK {
            DENSE_CHUNK
        } else {
            run_len
        };
        assign_chunks(src, dst, src_off, dst_off, outer_len * run_len, chunk);
        return Ok(());
    }
    if ((n == 2) | (n == 3))
        && !unit_runs
        && copy_region_tiles(
            extent, src_packed, src_start, src_stride, dst_packed, dst_start, dst_stride, src, dst,
        )
    {
        return Ok(());
    }
    copy_region_runs(
        extent,
        outer_len,
        src_packed,
        src_start,
        src_stride,
        src_counter,
        dst_packed,
        dst_start,
        dst_stride,
        dst_counter,
        src_run,
        dst_run,
        src,
        dst,
    )
}

/// Minimum chunk size for a dense copy; every chunk has length `max(DENSE_CHUNK, run_len)` except
/// for a shorter final tail when the total length is not a multiple of the chunk size, so a dense
/// copy makes no more `assign_contiguous` calls than the run loop. Measured on the distributed
/// transpose: one large copy (taking memcpy's string-store path) left the in-place unpack that
/// reads it back up to 3% slower than chunked copies.
const DENSE_CHUNK: usize = 512;

/// `assign_contiguous` of `len` elements in pieces of at most `chunk` (positive).
#[inline(always)]
fn assign_chunks<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_off: usize,
    dst_off: usize,
    len: usize,
    chunk: usize,
) {
    let mut done = 0usize;
    while done < len {
        let rest = len - done;
        let step = if rest < chunk { rest } else { chunk };
        assign_contiguous(src, dst, src_off + done, dst_off + done, step);
        done += step;
    }
}

/// Whether both sides of a copy with unit run strides are one contiguous range (`dense_side`).
#[inline(always)]
fn dense_region(
    unit_runs: bool,
    src_packed: bool,
    src_stride: &[usize],
    dst_packed: bool,
    dst_stride: &[usize],
    extent: &[usize],
) -> bool {
    unit_runs
        && dense_side(src_packed, src_stride, extent)
        && dense_side(dst_packed, dst_stride, extent)
}

/// Whether a side's region is one contiguous range in run order: always when packed, else when
/// each walk stride is the product of the extents before it.
#[inline(always)]
fn dense_side(packed: bool, stride: &[usize], extent: &[usize]) -> bool {
    if packed {
        return true;
    }
    let mut span = 1usize;
    let mut axis = 0usize;
    while axis < extent.len() {
        if stride[axis] != span {
            return false;
        }
        if axis + 1 < extent.len() {
            span *= extent[axis];
        }
        axis += 1;
    }
    true
}

/// The run loop of `copy_region`: run `p` starts at payload offset `p * extent[0]` on a packed side
/// and at the walk's odometer offset (`advance_region_outer`) otherwise.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn copy_region_runs<T: Copy>(
    extent: &[usize],
    outer_len: usize,
    src_packed: bool,
    src_start: usize,
    src_stride: &[usize],
    src_counter: &mut [usize],
    dst_packed: bool,
    dst_start: usize,
    dst_stride: &[usize],
    dst_counter: &mut [usize],
    src_run: usize,
    dst_run: usize,
    src: &[T],
    dst: &mut [T],
) -> Result<(), TransposeKernelError> {
    if outer_len == 0 {
        return Ok(());
    }
    let run_len = extent[0];
    let mut src_off = if src_packed { 0 } else { src_start };
    let mut dst_off = if dst_packed { 0 } else { dst_start };
    let mut position = 0usize;
    loop {
        assign_run(src, dst, src_off, src_run, dst_off, dst_run, run_len);
        position += 1;
        if position == outer_len {
            break;
        }
        let (next_src, next_dst) = advance_offsets(
            extent,
            src_packed,
            src_stride,
            src_counter,
            src_off,
            dst_packed,
            dst_stride,
            dst_counter,
            dst_off,
        )?;
        src_off = next_src;
        dst_off = next_dst;
    }
    Ok(())
}

/// Both sides' offsets of the next run: `+ extent[0]` on a packed side, `advance_region_outer`
/// otherwise.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn advance_offsets(
    extent: &[usize],
    src_packed: bool,
    src_stride: &[usize],
    src_counter: &mut [usize],
    src_off: usize,
    dst_packed: bool,
    dst_stride: &[usize],
    dst_counter: &mut [usize],
    dst_off: usize,
) -> Result<(usize, usize), TransposeKernelError> {
    let next_src = if src_packed {
        src_off + extent[0]
    } else {
        advance_region_outer(extent, src_stride, src_counter, src_off)?
    };
    let next_dst = if dst_packed {
        dst_off + extent[0]
    } else {
        advance_region_outer(extent, dst_stride, dst_counter, dst_off)?
    };
    Ok((next_src, next_dst))
}

/// Copies `len` elements `dst[dst_off + i * dst_stride] = src[src_off + i * src_stride]`, as one
/// contiguous run when both strides are one.
#[inline(always)]
fn assign_run<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_off: usize,
    src_stride: usize,
    dst_off: usize,
    dst_stride: usize,
    len: usize,
) {
    if (src_stride == 1) & (dst_stride == 1) {
        assign_contiguous(src, dst, src_off, dst_off, len);
    } else {
        assign_strided(src, dst, src_off, src_stride, dst_off, dst_stride, len);
    }
}

#[inline(always)]
fn assign_contiguous<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_off: usize,
    dst_off: usize,
    len: usize,
) {
    let src = &src[src_off..src_off + len];
    let dst = &mut dst[dst_off..dst_off + len];
    let mut i = 0usize;
    while i < len {
        dst[i] = src[i];
        i += 1;
    }
}

#[inline(always)]
fn assign_strided<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_off: usize,
    src_stride: usize,
    dst_off: usize,
    dst_stride: usize,
    len: usize,
) {
    let mut i = 0usize;
    while i < len {
        dst[dst_off + i * dst_stride] = src[src_off + i * src_stride];
        i += 1;
    }
}

/// The strides of the three tile axes of a side: the payload strides `1, extent[0], extent[0] *
/// extent[1]` when packed, else the walk strides; axis `2` is `0` for a two-axis region.
#[inline(always)]
fn tile_strides(packed: bool, stride: &[usize], extent: &[usize]) -> [usize; 3] {
    let three = extent.len() == 3;
    if packed {
        [1, extent[0], if three { extent[0] * extent[1] } else { 0 }]
    } else {
        [stride[0], stride[1], if three { stride[2] } else { 0 }]
    }
}

/// The first pair `(s, d)` of distinct axes, in the order `(0, 1), (1, 0), (0, 2), (2, 0), (1, 2),
/// (2, 1)`, with source stride `s3[s] = 1` and destination stride `d3[d] = 1`.
#[inline(always)]
fn unit_pair(s3: &[usize; 3], d3: &[usize; 3]) -> Option<(usize, usize)> {
    if (s3[0] == 1) & (d3[1] == 1) {
        Some((0, 1))
    } else if (s3[1] == 1) & (d3[0] == 1) {
        Some((1, 0))
    } else if (s3[0] == 1) & (d3[2] == 1) {
        Some((0, 2))
    } else if (s3[2] == 1) & (d3[0] == 1) {
        Some((2, 0))
    } else if (s3[1] == 1) & (d3[2] == 1) {
        Some((1, 2))
    } else if (s3[2] == 1) & (d3[1] == 1) {
        Some((2, 1))
    } else {
        None
    }
}

/// The tiled form of `copy_region` for a two- or three-axis region: rows along a source unit-stride
/// axis `s`, columns along a destination unit-stride axis `d` (`unit_pair`), one `assign_tile` per
/// position of the remaining axis. `false`, with nothing copied, when no such pair exists.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_region_tiles<T: Copy>(
    extent: &[usize],
    src_packed: bool,
    src_start: usize,
    src_stride: &[usize],
    dst_packed: bool,
    dst_start: usize,
    dst_stride: &[usize],
    src: &[T],
    dst: &mut [T],
) -> bool {
    let s3 = tile_strides(src_packed, src_stride, extent);
    let d3 = tile_strides(dst_packed, dst_stride, extent);
    let (s, d) = match unit_pair(&s3, &d3) {
        Some(pair) => pair,
        None => return false,
    };
    let ext = [
        extent[0],
        extent[1],
        if extent.len() == 3 { extent[2] } else { 1 },
    ];
    let o = 3 - s - d;
    let src_base = if src_packed { 0 } else { src_start };
    let dst_base = if dst_packed { 0 } else { dst_start };
    if ext[d] > OBLIVIOUS_LEAF {
        let mut stack = [0usize; OBLIVIOUS_STACK_WORDS];
        assign_tiles(
            src, dst, src_base, s3[o], s3[d], dst_base, d3[o], d3[s], ext[s], ext[d], ext[o],
            &mut stack,
        );
    } else {
        let mut no_stack = [0usize; 0];
        assign_tiles(
            src,
            dst,
            src_base,
            s3[o],
            s3[d],
            dst_base,
            d3[o],
            d3[s],
            ext[s],
            ext[d],
            ext[o],
            &mut no_stack,
        );
    }
    true
}

/// `assign_tile` of the `rows x cols` tile at every position `idx < count` of the outer tile axis.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn assign_tiles<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_base: usize,
    src_outer_stride: usize,
    src_col_stride: usize,
    dst_base: usize,
    dst_outer_stride: usize,
    dst_row_stride: usize,
    rows: usize,
    cols: usize,
    count: usize,
    stack: &mut [usize],
) {
    let mut idx = 0usize;
    while idx < count {
        assign_tile(
            src,
            dst,
            src_base + idx * src_outer_stride,
            dst_base + idx * dst_outer_stride,
            src_col_stride,
            dst_row_stride,
            rows,
            cols,
            stack,
        );
        idx += 1;
    }
}

/// `copy_tile` with `Copy` assignment instead of `Clone::clone_from`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn assign_tile<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_base: usize,
    dst_base: usize,
    src_col_stride: usize,
    dst_row_stride: usize,
    rows: usize,
    cols: usize,
    stack: &mut [usize],
) {
    if cols <= OBLIVIOUS_LEAF {
        assign_leaf(
            src,
            dst,
            src_base,
            dst_base,
            src_col_stride,
            dst_row_stride,
            0,
            rows,
            0,
            cols,
        );
    } else {
        assign_oblivious(
            src,
            dst,
            src_base,
            dst_base,
            src_col_stride,
            dst_row_stride,
            rows,
            cols,
            stack,
        );
    }
}

/// `copy_oblivious` with `Copy` assignment.
#[allow(clippy::too_many_arguments)]
fn assign_oblivious<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_base: usize,
    dst_base: usize,
    src_col_stride: usize,
    dst_row_stride: usize,
    rows: usize,
    cols: usize,
    stack: &mut [usize],
) {
    stack[0] = 0;
    stack[1] = rows;
    stack[2] = 0;
    stack[3] = cols;
    let mut top = 1usize;
    while top > 0 {
        let (next_top, r0, dr, c0, dc) = next_oblivious_tile(stack, top);
        top = next_top;
        assign_leaf(
            src,
            dst,
            src_base,
            dst_base,
            src_col_stride,
            dst_row_stride,
            r0,
            dr,
            c0,
            dc,
        );
    }
}

/// `copy_leaf` with `Copy` assignment.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn assign_leaf<T: Copy>(
    src: &[T],
    dst: &mut [T],
    src_base: usize,
    dst_base: usize,
    src_col_stride: usize,
    dst_row_stride: usize,
    r0: usize,
    dr: usize,
    c0: usize,
    dc: usize,
) {
    let mut r = r0;
    while r < r0 + dr {
        let dst_start = dst_base + r * dst_row_stride + c0;
        let dst_row = &mut dst[dst_start..dst_start + dc];
        let src_start = src_base + r + c0 * src_col_stride;
        let mut k = 0usize;
        while k < dc {
            dst_row[k] = src[src_start + k * src_col_stride];
            k += 1;
        }
        r += 1;
    }
}

/// Axis and aligned destination slice bounds for splitting a single-batch region walk into
/// disjoint slabs along its widest-stride axis.
#[derive(Clone, Copy)]
pub struct SlabSplit {
    pub axis: usize,
    pub slab: usize,
    pub dst_start: usize,
    pub dst_len: usize,
}

/// Selects the widest-stride axis of a walk (breaking ties toward the highest axis index) and the
/// aligned destination range `[dst_start .. dst_start + dst_len)` holding `extent[axis]` slabs of
/// length `slab = stride[axis]`. Returns `None` when the walk has no splittable axis
/// (`extent.is_empty()`, `extent[axis] < 2`, or `stride[axis] == 0`).
#[inline(always)]
pub fn select_slab_split(
    extent: &[usize],
    stride: &[usize],
    start: usize,
) -> Result<Option<SlabSplit>, TransposeKernelError> {
    let n = extent.len();
    if stride.len() != n {
        return Err(TransposeKernelError::LengthMismatch);
    }
    if n == 0 {
        return Ok(None);
    }
    let mut axis = 0usize;
    let mut slab = stride[0];
    let mut i = 1usize;
    while i < n {
        if stride[i] >= slab {
            slab = stride[i];
            axis = i;
        }
        i += 1;
    }
    if extent[axis] < 2 || slab == 0 {
        return Ok(None);
    }
    let dst_start = start / slab * slab;
    let dst_len = extent[axis] * slab;
    Ok(Some(SlabSplit {
        axis,
        slab,
        dst_start,
        dst_len,
    }))
}

/// Writes the column-major packed strides of `extent` (`stride_out[a] = prod_{k < a} extent[k]`)
/// and returns `max_offset = prod(extent) - 1`.
#[inline(always)]
pub fn packed_walk_strides(
    extent: &[usize],
    stride_out: &mut [usize],
) -> Result<usize, TransposeKernelError> {
    let n = extent.len();
    if n == 0 || stride_out.len() != n {
        return Err(TransposeKernelError::LengthMismatch);
    }
    let mut len = 1usize;
    let mut axis = 0usize;
    while axis < n {
        stride_out[axis] = len;
        len *= extent[axis];
        axis += 1;
    }
    Ok(len - 1)
}

/// Restricts a region walk to the contiguous sub-slab `first..first + count` along `axis` and
/// rebases its offsets by subtracting `base`. Updates `extent` in place and returns the updated
/// scalar walk summary.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn slab_walk(
    extent: &mut [usize],
    stride: &[usize],
    start: usize,
    outer_len: usize,
    run_len: usize,
    run_stride: usize,
    max_offset: usize,
    axis: usize,
    first: usize,
    count: usize,
    base: usize,
) -> Result<RegionWalkSummary, TransposeKernelError> {
    let n = extent.len();
    if n == 0 || stride.len() != n || axis >= n {
        return Err(TransposeKernelError::LengthMismatch);
    }
    let axis_extent = extent[axis];
    let axis_stride = stride[axis];
    let new_start = start + first * axis_stride - base;
    let new_max_offset = max_offset - ((axis_extent - first - count) * axis_stride + base);
    let (new_outer_len, new_run_len) = if axis == 0 {
        (outer_len, count)
    } else {
        (outer_len / axis_extent * count, run_len)
    };
    extent[axis] = count;
    Ok(RegionWalkSummary {
        start: new_start,
        outer_len: new_outer_len,
        run_len: new_run_len,
        run_stride,
        max_offset: new_max_offset,
    })
}

/// Advances the odometer over axes `1..` and returns the next run's storage offset. A wrapping
/// axis first gives back `counter * stride` and only then carries, so a length-1 axis whose
/// stride exceeds the remaining range cannot overflow. Every outer axis wrapping returns
/// `offset` unchanged.
#[inline]
pub fn advance_region_outer(
    extent: &[usize],
    stride: &[usize],
    counter: &mut [usize],
    offset: usize,
) -> Result<usize, TransposeKernelError> {
    if stride.len() != extent.len() || counter.len() != extent.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    carry_outer(extent, stride, counter, offset)
}

#[inline]
fn carry_outer(
    extent: &[usize],
    stride: &[usize],
    counter: &mut [usize],
    offset: usize,
) -> Result<usize, TransposeKernelError> {
    let mut offset = offset;
    let mut axis = 1usize;
    while axis < extent.len() {
        let current = counter[axis];
        // `usize::MAX` cannot step, so it wraps like a counter at its extent.
        let next = match current.checked_add(1) {
            Some(value) => value,
            None => extent[axis],
        };
        if next < extent[axis] {
            let advanced = match offset.checked_add(stride[axis]) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
            counter[axis] = next;
            return Ok(advanced);
        }
        let delta = match current.checked_mul(stride[axis]) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        offset = match offset.checked_sub(delta) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        counter[axis] = 0;
        axis += 1;
    }
    Ok(offset)
}

/// Computes the axis-fused local transpose plan from validated layout shapes and permutations.
/// Writes `rank` fused entries into `extents[..rank]`, `src_strides[..rank]`, and
/// `dst_strides[..rank]`. Skips extent-1 axes and merges adjacent axes whose source and
/// destination strides both match `prev_stride * prev_extent`.
#[allow(clippy::too_many_arguments)]
pub fn build_fused_transpose_plan(
    local_len: usize,
    logical_shape: &[usize],
    src_mem_shape: &[usize],
    src_perm: &[usize],
    dst_mem_shape: &[usize],
    dst_perm: &[usize],
    src_logical_strides: &mut [usize],
    dst_logical_strides: &mut [usize],
    extents: &mut [usize],
    src_strides: &mut [usize],
    dst_strides: &mut [usize],
) -> Result<FusedPlanSummary, TransposeKernelError> {
    let n = logical_shape.len();
    if src_mem_shape.len() != n
        || src_perm.len() != n
        || dst_mem_shape.len() != n
        || dst_perm.len() != n
        || src_logical_strides.len() != n
        || dst_logical_strides.len() != n
        || extents.len() != n
        || src_strides.len() != n
        || dst_strides.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    if local_len == 0 {
        return Ok(FusedPlanSummary {
            rank: 0,
            src_unit_axis: None,
        });
    }
    write_logical_strides(src_mem_shape, src_perm, src_logical_strides)?;
    write_logical_strides(dst_mem_shape, dst_perm, dst_logical_strides)?;
    let rank = fuse_transpose_axes(
        logical_shape,
        dst_perm,
        src_logical_strides,
        dst_logical_strides,
        extents,
        src_strides,
        dst_strides,
    )?;
    let src_unit_axis = find_unit_stride(src_strides, rank);
    Ok(FusedPlanSummary {
        rank,
        src_unit_axis,
    })
}

fn write_logical_strides(
    mem_shape: &[usize],
    perm: &[usize],
    out: &mut [usize],
) -> Result<(), TransposeKernelError> {
    let n = perm.len();
    let mut stride = 1usize;
    let mut pos = 0usize;
    while pos < n {
        let axis = perm[pos];
        if axis >= n {
            return Err(TransposeKernelError::PreparationFailed);
        }
        out[axis] = stride;
        if pos + 1 < n {
            stride = match stride.checked_mul(mem_shape[pos]) {
                Some(next) => next,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        pos += 1;
    }
    Ok(())
}

fn fuse_transpose_axes(
    logical_shape: &[usize],
    dst_perm: &[usize],
    src_logical_strides: &[usize],
    dst_logical_strides: &[usize],
    extents: &mut [usize],
    src_strides: &mut [usize],
    dst_strides: &mut [usize],
) -> Result<usize, TransposeKernelError> {
    let n = dst_perm.len();
    let mut rank = 0usize;
    let mut pos = 0usize;
    while pos < n {
        let axis = dst_perm[pos];
        let ext = logical_shape[axis];
        if ext == 0 {
            return Err(TransposeKernelError::PreparationFailed);
        }
        if ext > 1 {
            let ss = src_logical_strides[axis];
            let ds = dst_logical_strides[axis];
            if rank > 0 {
                let prev = rank - 1;
                let prev_ext = extents[prev];
                let expected_ss = match src_strides[prev].checked_mul(prev_ext) {
                    Some(v) => v,
                    None => return Err(TransposeKernelError::PreparationFailed),
                };
                let expected_ds = match dst_strides[prev].checked_mul(prev_ext) {
                    Some(v) => v,
                    None => return Err(TransposeKernelError::PreparationFailed),
                };
                if ss == expected_ss && ds == expected_ds {
                    extents[prev] = match prev_ext.checked_mul(ext) {
                        Some(v) => v,
                        None => return Err(TransposeKernelError::PreparationFailed),
                    };
                } else {
                    extents[rank] = ext;
                    src_strides[rank] = ss;
                    dst_strides[rank] = ds;
                    rank += 1;
                }
            } else {
                extents[rank] = ext;
                src_strides[rank] = ss;
                dst_strides[rank] = ds;
                rank += 1;
            }
        }
        pos += 1;
    }
    Ok(rank)
}

fn find_unit_stride(strides: &[usize], rank: usize) -> Option<usize> {
    let mut k = 0usize;
    while k < rank && k < strides.len() {
        if strides[k] == 1 {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// Longest side of a leaf rectangle of the cache-oblivious 2D copy. A longer side is halved, so
/// leaves stay small without a hardware cache constant.
const OBLIVIOUS_LEAF: usize = 16;

/// Words of the pending-rectangle stack of the 2D copy, four per rectangle. Every split halves a
/// side longer than `OBLIVIOUS_LEAF`; with `rows * cols <= usize::MAX` a rectangle is split at
/// most 60 times on its way to a leaf, and each split leaves one rectangle pending.
const OBLIVIOUS_STACK_WORDS: usize = 240;

/// Copies the `required / local_len` blocks of `src` into `dst` in the order of the fused plan
/// `extents`, `src_strides`, `dst_strides` (`[..rank]`): one run for `rank <= 1`, otherwise
/// `fused_copy_block` per block, without a division. `counter` (`rank` words) must be zero; each
/// block leaves it zero for the next. With `fused_copy_block`, `copy_tiles` and `copy_tile` it
/// inlines into the caller, so a small plan makes no call before its first leaf.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn fused_copy<T: Clone>(
    local_len: usize,
    rank: usize,
    extents: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    src_unit_axis: Option<usize>,
    counter: &mut [usize],
    src: &[T],
    dst: &mut [T],
    required: usize,
) {
    if (required == 0) | (local_len == 0) {
        return;
    }
    if rank <= 1 {
        copy_run(src, dst, 0, 0, required);
        return;
    }
    let mut base = 0usize;
    while required - base >= local_len {
        fused_copy_block(
            rank,
            extents,
            src_strides,
            dst_strides,
            src_unit_axis,
            counter,
            src,
            dst,
            base,
        );
        base += local_len;
    }
}

/// Copies the block at offset `base` of a fused plan with `rank >= 2`: runs of the leading axis
/// when it is contiguous in the source, otherwise 2D tiles of the leading axis and the
/// source's unit-stride axis `src_unit_axis`. `counter` must be zero; the odometer's last carry
/// resets it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn fused_copy_block<T: Clone>(
    rank: usize,
    extents: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    src_unit_axis: Option<usize>,
    counter: &mut [usize],
    src: &[T],
    dst: &mut [T],
    base: usize,
) {
    if src_strides[0] == 1 {
        copy_runs(
            rank,
            extents,
            src_strides,
            dst_strides,
            counter,
            src,
            dst,
            base,
        );
    } else if let Some(unit) = src_unit_axis {
        if extents[0] > OBLIVIOUS_LEAF {
            let mut stack = [0usize; OBLIVIOUS_STACK_WORDS];
            copy_tiles(
                rank,
                extents,
                src_strides,
                dst_strides,
                unit,
                counter,
                &mut stack,
                src,
                dst,
                base,
            );
        } else {
            let mut no_stack = [0usize; 0];
            copy_tiles(
                rank,
                extents,
                src_strides,
                dst_strides,
                unit,
                counter,
                &mut no_stack,
                src,
                dst,
                base,
            );
        }
    }
}

/// Copies the leading-axis runs at every position of axis 1 (inner loop) and of the odometer
/// over the remaining axes. Out of line: inlined, its run loop measured slower in the benchmark.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_runs<T: Clone>(
    rank: usize,
    extents: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    counter: &mut [usize],
    src: &[T],
    dst: &mut [T],
    base: usize,
) {
    let extents = &extents[..rank];
    let src_strides = &src_strides[..rank];
    let dst_strides = &dst_strides[..rank];
    let counter = &mut counter[..rank];
    let run = extents[0];
    let inner = extents[1];
    let inner_src_stride = src_strides[1];
    let inner_dst_stride = dst_strides[1];
    let mut src_off = base;
    let mut dst_off = base;
    loop {
        let mut c = 0usize;
        while c < inner {
            copy_run(
                src,
                dst,
                src_off + c * inner_src_stride,
                dst_off + c * inner_dst_stride,
                run,
            );
            c += 1;
        }
        let (more, next_src, next_dst) = advance_fused(
            rank,
            extents,
            src_strides,
            dst_strides,
            1,
            counter,
            src_off,
            dst_off,
        );
        if !more {
            break;
        }
        src_off = next_src;
        dst_off = next_dst;
    }
}

/// Copies the 2D tiles of the leading axis (`cols`, contiguous in `dst`) and axis `unit`
/// (`rows`, contiguous in `src`) at every odometer position of the other axes. `stack` holds
/// `OBLIVIOUS_STACK_WORDS` words unless `cols` is at most `OBLIVIOUS_LEAF`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn copy_tiles<T: Clone>(
    rank: usize,
    extents: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    unit: usize,
    counter: &mut [usize],
    stack: &mut [usize],
    src: &[T],
    dst: &mut [T],
    base: usize,
) {
    let extents = &extents[..rank];
    let src_strides = &src_strides[..rank];
    let dst_strides = &dst_strides[..rank];
    let counter = &mut counter[..rank];
    let cols = extents[0];
    let src_col_stride = src_strides[0];
    let rows = extents[unit];
    let dst_row_stride = dst_strides[unit];
    let mut src_off = base;
    let mut dst_off = base;
    loop {
        copy_tile(
            src,
            dst,
            src_off,
            dst_off,
            src_col_stride,
            dst_row_stride,
            rows,
            cols,
            stack,
        );
        let (more, next_src, next_dst) = advance_fused(
            rank,
            extents,
            src_strides,
            dst_strides,
            unit,
            counter,
            src_off,
            dst_off,
        );
        if !more {
            break;
        }
        src_off = next_src;
        dst_off = next_dst;
    }
}

/// Advances the odometer `counter` over the fused axes `1..rank` other than `skip` (axis 1
/// fastest) and moves both offsets with it. After the last position it returns `false` with
/// every counter and both offsets back at their start.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn advance_fused(
    rank: usize,
    extents: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    skip: usize,
    counter: &mut [usize],
    src_off: usize,
    dst_off: usize,
) -> (bool, usize, usize) {
    let mut src_off = src_off;
    let mut dst_off = dst_off;
    let mut axis = 1usize;
    while axis < rank {
        if axis != skip {
            let current = counter[axis];
            if current + 1 < extents[axis] {
                counter[axis] = current + 1;
                return (
                    true,
                    src_off + src_strides[axis],
                    dst_off + dst_strides[axis],
                );
            }
            src_off -= current * src_strides[axis];
            dst_off -= current * dst_strides[axis];
            counter[axis] = 0;
        }
        axis += 1;
    }
    (false, src_off, dst_off)
}

/// Copies the `rows x cols` transpose `dst[dst_base + r * dst_row_stride + c] =
/// src[src_base + r + c * src_col_stride]` in the order of `copy_oblivious`. With `cols <=
/// OBLIVIOUS_LEAF` every halving splits rows, so the leaves are consecutive row ranges: one leaf
/// of all rows, without a stack, visits the same elements in the same order. Inlined, so a narrow
/// tile makes one call, to `copy_leaf`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn copy_tile<T: Clone>(
    src: &[T],
    dst: &mut [T],
    src_base: usize,
    dst_base: usize,
    src_col_stride: usize,
    dst_row_stride: usize,
    rows: usize,
    cols: usize,
    stack: &mut [usize],
) {
    if cols <= OBLIVIOUS_LEAF {
        copy_leaf(
            src,
            dst,
            src_base,
            dst_base,
            src_col_stride,
            dst_row_stride,
            0,
            rows,
            0,
            cols,
        );
    } else {
        copy_oblivious(
            src,
            dst,
            src_base,
            dst_base,
            src_col_stride,
            dst_row_stride,
            rows,
            cols,
            stack,
        );
    }
}

/// Copies the `rows x cols` transpose of `copy_tile` leaf by leaf, in the order of the recursive
/// halving that `next_oblivious_tile` replays on `stack` (`OBLIVIOUS_STACK_WORDS` words).
#[allow(clippy::too_many_arguments)]
fn copy_oblivious<T: Clone>(
    src: &[T],
    dst: &mut [T],
    src_base: usize,
    dst_base: usize,
    src_col_stride: usize,
    dst_row_stride: usize,
    rows: usize,
    cols: usize,
    stack: &mut [usize],
) {
    stack[0] = 0;
    stack[1] = rows;
    stack[2] = 0;
    stack[3] = cols;
    let mut top = 1usize;
    while top > 0 {
        let (next_top, r0, dr, c0, dc) = next_oblivious_tile(stack, top);
        top = next_top;
        copy_leaf(
            src,
            dst,
            src_base,
            dst_base,
            src_col_stride,
            dst_row_stride,
            r0,
            dr,
            c0,
            dc,
        );
    }
}

/// Pops the last of the `top` pending rectangles `[r0, dr, c0, dc]` of `stack` and halves it
/// along its longer side (rows on a tie), pushing each second half, until both sides are at
/// most `OBLIVIOUS_LEAF`. Returns the new `top` and that leaf `(r0, dr, c0, dc)`.
#[inline(always)]
fn next_oblivious_tile(stack: &mut [usize], top: usize) -> (usize, usize, usize, usize, usize) {
    let mut top = top - 1;
    let r0 = stack[4 * top];
    let mut dr = stack[4 * top + 1];
    let c0 = stack[4 * top + 2];
    let mut dc = stack[4 * top + 3];
    while (dr > OBLIVIOUS_LEAF) | (dc > OBLIVIOUS_LEAF) {
        if dr >= dc {
            let mid = dr / 2;
            stack[4 * top] = r0 + mid;
            stack[4 * top + 1] = dr - mid;
            stack[4 * top + 2] = c0;
            stack[4 * top + 3] = dc;
            dr = mid;
        } else {
            let mid = dc / 2;
            stack[4 * top] = r0;
            stack[4 * top + 1] = dr;
            stack[4 * top + 2] = c0 + mid;
            stack[4 * top + 3] = dc - mid;
            dc = mid;
        }
        top += 1;
    }
    (top, r0, dr, c0, dc)
}

/// Copies the leaf `[r0, r0 + dr) x [c0, c0 + dc)` row by row. Out of line: one copy of the
/// leaf loop per element type keeps its speed independent of where the callers land.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_leaf<T: Clone>(
    src: &[T],
    dst: &mut [T],
    src_base: usize,
    dst_base: usize,
    src_col_stride: usize,
    dst_row_stride: usize,
    r0: usize,
    dr: usize,
    c0: usize,
    dc: usize,
) {
    let mut r = r0;
    while r < r0 + dr {
        let dst_start = dst_base + r * dst_row_stride + c0;
        let dst_row = &mut dst[dst_start..dst_start + dc];
        let src_start = src_base + r + c0 * src_col_stride;
        let mut k = 0usize;
        while k < dc {
            dst_row[k].clone_from(&src[src_start + k * src_col_stride]);
            k += 1;
        }
        r += 1;
    }
}

/// Copies `len` consecutive elements of `src` from `src_off` into `dst` at `dst_off`.
fn copy_run<T: Clone>(src: &[T], dst: &mut [T], src_off: usize, dst_off: usize, len: usize) {
    let src = &src[src_off..src_off + len];
    let dst = &mut dst[dst_off..dst_off + len];
    let mut i = 0usize;
    while i < len {
        dst[i].clone_from(&src[i]);
        i += 1;
    }
}

/// Selected buffer slice for one peer in `transfer_region_regions`.
#[derive(Clone, Copy)]
pub struct PeerTransferSlice {
    pub use_send_source: bool,
    pub spatial_len: usize,
    pub segment_start: usize,
    pub segment_end: usize,
}

/// Selects the peer's packed segment slice across `extra_count` batches, or `Ok(None)` when the
/// peer is skipped (`extra_count == 0`, empty region, or `skip_coord == Some(peer.coordinate)`).
/// When unpacking (`!is_pack`) with `packed_self_coord == Some(peer.coordinate)`, selects the
/// send buffer (`use_send_source = true`) and `peer.send_displacement`.
#[inline(always)]
pub fn peer_transfer_slice(
    peer: PeerSegment,
    is_pack: bool,
    skip_coord: Option<usize>,
    packed_self_coord: Option<usize>,
    extra_count: usize,
) -> Result<Option<PeerTransferSlice>, TransposeKernelError> {
    if extra_count == 0 {
        return Ok(None);
    }
    let spatial_len = if is_pack {
        peer.send_len
    } else {
        peer.receive_len
    };
    if spatial_len == 0 {
        return Ok(None);
    }
    if let Some(skip) = skip_coord
        && skip == peer.coordinate
    {
        return Ok(None);
    }
    let use_send_source = match packed_self_coord {
        Some(coord) => !is_pack && coord == peer.coordinate,
        None => false,
    };
    let displacement = if is_pack || use_send_source {
        peer.send_displacement
    } else {
        peer.receive_displacement
    };
    let segment_start = match displacement.checked_mul(extra_count) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let segment_len = match spatial_len.checked_mul(extra_count) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let segment_end = match segment_start.checked_add(segment_len) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    Ok(Some(PeerTransferSlice {
        use_send_source,
        spatial_len,
        segment_start,
        segment_end,
    }))
}

/// Source and destination slice bounds for one trailing batch in `transfer_region_regions` or
/// `Region::blocks`.
#[derive(Clone, Copy)]
pub struct BatchBlockBounds {
    pub src_start: usize,
    pub src_end: usize,
    pub dst_start: usize,
    pub dst_end: usize,
}

/// Computes the source and destination slice bounds for one trailing batch (`src_batch` from
/// `src_segment_start` with block length `src_block`; `dst_batch` from `dst_segment_start` with
/// block length `dst_block`).
#[inline(always)]
pub fn batch_block_bounds(
    src_batch: usize,
    src_segment_start: usize,
    src_block: usize,
    dst_batch: usize,
    dst_segment_start: usize,
    dst_block: usize,
) -> Result<BatchBlockBounds, TransposeKernelError> {
    let src_off = match src_batch.checked_mul(src_block) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let src_start = match src_segment_start.checked_add(src_off) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let src_end = match src_start.checked_add(src_block) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let dst_off = match dst_batch.checked_mul(dst_block) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let dst_start = match dst_segment_start.checked_add(dst_off) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let dst_end = match dst_start.checked_add(dst_block) {
        Some(v) => v,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    Ok(BatchBlockBounds {
        src_start,
        src_end,
        dst_start,
        dst_end,
    })
}

/// Whether a rank's local preflight passed while its request-vector reservation failed, so the
/// local reservation stage turns `Ok(_)` into `Err(local_reservation_error)`.
#[inline(always)]
pub fn local_reservation_failed(preflight_ok: bool, reserved: bool) -> bool {
    preflight_ok && !reserved
}

/// Wire operation words for the ordinary execute entries, untimed then timed.
#[inline(always)]
pub const fn execute_operations(alltoallv: bool, in_place: bool) -> (u64, u64) {
    match (alltoallv, in_place) {
        (true, false) => (2, 0x10004),
        (true, true) => (3, 0x10005),
        (false, false) => (5, 0x10002),
        (false, true) => (6, 0x10003),
    }
}

#[inline(always)]
pub const fn execute_operation(alltoallv: bool, in_place: bool, timed: bool) -> u64 {
    let (plain, profiled) = execute_operations(alltoallv, in_place);
    if timed { profiled } else { plain }
}

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub enum TimingStep {
    Pack,
    PostReceive,
    ReceiveWait,
    CollectiveWait,
    Unpack,
    SendWait,
    Total,
}

#[inline(always)]
pub const fn alltoallv_timing_steps() -> [TimingStep; 3] {
    [
        TimingStep::Pack,
        TimingStep::CollectiveWait,
        TimingStep::Unpack,
    ]
}

#[inline(always)]
pub const fn p2p_timing_steps() -> [TimingStep; 5] {
    [
        TimingStep::Pack,
        TimingStep::PostReceive,
        TimingStep::ReceiveWait,
        TimingStep::SendWait,
        TimingStep::Unpack,
    ]
}

pub struct TimingFields<T> {
    pub pack: T,
    pub post_receive: T,
    pub receive_wait: T,
    pub collective_wait: T,
    pub unpack: T,
    pub send_wait: T,
    pub total: T,
}

#[inline(always)]
pub fn timing_field<T>(fields: &mut TimingFields<T>, step: TimingStep) -> &mut T {
    match step {
        TimingStep::Pack => &mut fields.pack,
        TimingStep::PostReceive => &mut fields.post_receive,
        TimingStep::ReceiveWait => &mut fields.receive_wait,
        TimingStep::CollectiveWait => &mut fields.collective_wait,
        TimingStep::Unpack => &mut fields.unpack,
        TimingStep::SendWait => &mut fields.send_wait,
        TimingStep::Total => &mut fields.total,
    }
}
