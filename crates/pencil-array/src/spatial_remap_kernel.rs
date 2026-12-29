//! Standalone spatial remap kernels (`PencilSpec.Impl.SpatialRemapKernel`).

pub enum SpatialRemapKernelError {
    StructuralInconsistency,
    SizeOverflow,
    MpiCountOverflow,
    UnsupportedDatatype,
}

/// One destination slot's request: the source owner rank, the global source index and the
/// destination memory offset.
#[derive(Clone, Copy)]
pub struct RequestRoute {
    pub owner: usize,
    pub global_index: u64,
    pub destination_offset: usize,
}

/// Copies each route's global index into `send_indices` and its destination offset into
/// `destination_offsets`, in route order. `send_indices` holds `max(routes.len(), 1)` words (MPI
/// needs a nonempty buffer) and `destination_offsets` exactly `routes.len()`; the padding word is
/// left as it is.
pub fn fill_request_buffers(
    routes: &[RequestRoute],
    send_indices: &mut [u64],
    destination_offsets: &mut [usize],
) -> Result<(), SpatialRemapKernelError> {
    let len = routes.len();
    let padded = if len == 0 { 1 } else { len };
    if send_indices.len() != padded || destination_offsets.len() != len {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    let mut i = 0;
    while i < len {
        send_indices[i] = routes[i].global_index;
        destination_offsets[i] = routes[i].destination_offset;
        i += 1;
    }
    Ok(())
}

/// The descriptor word of an affine sign: its two's-complement byte.
pub fn sign_word(sign: i8) -> u64 {
    (sign as u8) as u64
}

/// Writes the column-major (first axis fastest) digits of `logical_linear` in `logical_shape`
/// into `out`. `out` is unchanged on every error.
#[inline]
pub fn decode_local_logical(
    logical_linear: usize,
    local_len: usize,
    logical_shape: &[usize],
    out: &mut [usize],
) -> Result<(), SpatialRemapKernelError> {
    if logical_shape.len() != out.len() || logical_linear >= local_len {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    if !radix_fits(logical_linear, logical_shape) {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    write_digits(logical_linear, logical_shape, out);
    Ok(())
}

// Every extent is nonzero and `value` divides down to zero, so `value` is
// below the product of `shape` without forming that product.
#[inline]
fn radix_fits(value: usize, shape: &[usize]) -> bool {
    let mut remainder = value;
    let mut axis = 0usize;
    while axis < shape.len() {
        let extent = shape[axis];
        if extent == 0 {
            return false;
        }
        remainder /= extent;
        axis += 1;
    }
    remainder == 0
}

#[inline]
fn write_digits(value: usize, shape: &[usize], out: &mut [usize]) {
    let mut remainder = value;
    let mut axis = 0usize;
    while axis < shape.len() {
        let extent = shape[axis];
        out[axis] = remainder % extent;
        remainder /= extent;
        axis += 1;
    }
}

/// [`decode_local_logical`] of a request's global index; an index beyond `usize` is rejected
/// before the cast.
#[inline]
pub fn decode_global_coordinate(
    global_index: u64,
    global_len: usize,
    global_shape: &[usize],
    out: &mut [usize],
) -> Result<(), SpatialRemapKernelError> {
    if global_index > usize::MAX as u64 {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    decode_local_logical(global_index as usize, global_len, global_shape, out)
}

/// Memory offset of `global` in the local box `local_starts..local_ends` stored with logical
/// axis `perm_axes[pos]` at memory position `pos`.
#[inline]
pub fn local_source_offset(
    global: &[usize],
    local_starts: &[usize],
    local_ends: &[usize],
    perm_axes: &[usize],
    local_shape_memory: &[usize],
) -> Result<usize, SpatialRemapKernelError> {
    let n = global.len();
    if local_starts.len() != n
        || local_ends.len() != n
        || perm_axes.len() != n
        || local_shape_memory.len() != n
    {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    if !inside_box_with_axes(global, local_starts, local_ends, perm_axes) {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    memory_offset(global, local_starts, perm_axes, local_shape_memory)
}

#[inline]
fn inside_box_with_axes(
    global: &[usize],
    local_starts: &[usize],
    local_ends: &[usize],
    perm_axes: &[usize],
) -> bool {
    let n = global.len();
    let mut i = 0usize;
    while i < n {
        let coordinate = global[i];
        if coordinate < local_starts[i] || coordinate >= local_ends[i] || perm_axes[i] >= n {
            return false;
        }
        i += 1;
    }
    true
}

// Same arithmetic as `layout_kernel::column_major_offset`: the stride past the
// last position is never formed.
#[inline]
fn memory_offset(
    global: &[usize],
    local_starts: &[usize],
    perm_axes: &[usize],
    local_shape_memory: &[usize],
) -> Result<usize, SpatialRemapKernelError> {
    let mut offset = 0usize;
    let mut stride = 1usize;
    let mut pos = 0usize;
    while pos < perm_axes.len() {
        let axis = perm_axes[pos];
        let coordinate = global[axis] - local_starts[axis];
        let extent = local_shape_memory[pos];
        if coordinate >= extent {
            return Err(SpatialRemapKernelError::StructuralInconsistency);
        }
        let term = match coordinate.checked_mul(stride) {
            Some(value) => value,
            None => return Err(SpatialRemapKernelError::SizeOverflow),
        };
        offset = match offset.checked_add(term) {
            Some(value) => value,
            None => return Err(SpatialRemapKernelError::SizeOverflow),
        };
        if pos + 1 < perm_axes.len() {
            stride = match stride.checked_mul(extent) {
                Some(value) => value,
                None => return Err(SpatialRemapKernelError::SizeOverflow),
            };
        }
        pos += 1;
    }
    Ok(offset)
}

/// Writes the exclusive prefix sums of `counts` into `displacements` and returns the total,
/// which may exceed `i32::MAX`.
pub fn prefix_displacements(
    counts: &[i32],
    displacements: &mut [i32],
) -> Result<usize, SpatialRemapKernelError> {
    if counts.len() != displacements.len() {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    write_prefix(counts, displacements)
}

fn write_prefix(
    counts: &[i32],
    displacements: &mut [i32],
) -> Result<usize, SpatialRemapKernelError> {
    let mut total = 0usize;
    let mut peer = 0usize;
    while peer < counts.len() {
        let count = counts[peer];
        if count < 0 || total > i32::MAX as usize {
            return Err(SpatialRemapKernelError::MpiCountOverflow);
        }
        displacements[peer] = total as i32;
        total = match total.checked_add(count as usize) {
            Some(value) => value,
            None => return Err(SpatialRemapKernelError::SizeOverflow),
        };
        peer += 1;
    }
    Ok(total)
}

/// Checks that the segments `displacements[p]..displacements[p] + counts[p]` tile
/// `0..logical_len` in peer order and returns `logical_len`.
pub fn validate_partition_layout(
    counts: &[i32],
    displacements: &[i32],
    logical_len: usize,
) -> Result<usize, SpatialRemapKernelError> {
    if counts.len() != displacements.len() {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    let next = partition_end(counts, displacements, logical_len)?;
    if next != logical_len {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    Ok(next)
}

fn partition_end(
    counts: &[i32],
    displacements: &[i32],
    logical_len: usize,
) -> Result<usize, SpatialRemapKernelError> {
    let mut next = 0usize;
    let mut peer = 0usize;
    while peer < counts.len() {
        let count = counts[peer];
        let displacement = displacements[peer];
        if count < 0 || displacement < 0 {
            return Err(SpatialRemapKernelError::MpiCountOverflow);
        }
        let displacement = displacement as usize;
        if displacement != next {
            return Err(SpatialRemapKernelError::StructuralInconsistency);
        }
        let end = match displacement.checked_add(count as usize) {
            Some(value) => value,
            None => return Err(SpatialRemapKernelError::SizeOverflow),
        };
        if end > logical_len {
            return Err(SpatialRemapKernelError::StructuralInconsistency);
        }
        next = end;
        peer += 1;
    }
    Ok(next)
}

/// Checks the request partitions and payload sizes before the payload count buffers are
/// allocated, and returns the send and receive element counts.
#[allow(clippy::too_many_arguments)]
pub fn validate_payload_layout(
    request_receive_counts: &[i32],
    request_receive_displacements: &[i32],
    route_counts: &[i32],
    route_displacements: &[i32],
    route_entries_len: usize,
    source_spatial_len: usize,
    destination_spatial_len: usize,
    extra_count: usize,
    elem_size: usize,
    communicator_size: usize,
) -> Result<(usize, usize), SpatialRemapKernelError> {
    if elem_size == 0 {
        return Err(SpatialRemapKernelError::UnsupportedDatatype);
    }
    if route_counts.len() != communicator_size
        || route_displacements.len() != communicator_size
        || request_receive_counts.len() != communicator_size
        || request_receive_displacements.len() != communicator_size
        || route_entries_len != destination_spatial_len
    {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    validate_partition_layout(route_counts, route_displacements, route_entries_len)?;
    validate_partition_layout(
        request_receive_counts,
        request_receive_displacements,
        source_spatial_len,
    )?;
    let send_len = match source_spatial_len.checked_mul(extra_count) {
        Some(value) => value,
        None => return Err(SpatialRemapKernelError::SizeOverflow),
    };
    let receive_len = match destination_spatial_len.checked_mul(extra_count) {
        Some(value) => value,
        None => return Err(SpatialRemapKernelError::SizeOverflow),
    };
    if send_len.checked_mul(elem_size).is_some() && receive_len.checked_mul(elem_size).is_some() {
        Ok((send_len, receive_len))
    } else {
        Err(SpatialRemapKernelError::SizeOverflow)
    }
}

/// Scales every peer's request segment by `extra_count`: the request receive segments become
/// payload send segments and the routes become payload receive segments. Both scaled partitions
/// are then validated.
#[allow(clippy::too_many_arguments)]
pub fn fill_scaled_payload_layout(
    request_receive_counts: &[i32],
    request_receive_displacements: &[i32],
    route_counts: &[i32],
    route_displacements: &[i32],
    extra_count: usize,
    send_len: usize,
    receive_len: usize,
    send_counts: &mut [i32],
    send_displacements: &mut [i32],
    receive_counts: &mut [i32],
    receive_displacements: &mut [i32],
) -> Result<(), SpatialRemapKernelError> {
    let n = request_receive_counts.len();
    if request_receive_displacements.len() != n
        || route_counts.len() != n
        || route_displacements.len() != n
        || send_counts.len() != n
        || send_displacements.len() != n
        || receive_counts.len() != n
        || receive_displacements.len() != n
    {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    scale_peers(
        request_receive_counts,
        request_receive_displacements,
        route_counts,
        route_displacements,
        extra_count,
        send_counts,
        send_displacements,
        receive_counts,
        receive_displacements,
    )?;
    validate_partition_layout(send_counts, send_displacements, send_len)?;
    validate_partition_layout(receive_counts, receive_displacements, receive_len)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scale_peers(
    request_receive_counts: &[i32],
    request_receive_displacements: &[i32],
    route_counts: &[i32],
    route_displacements: &[i32],
    extra_count: usize,
    send_counts: &mut [i32],
    send_displacements: &mut [i32],
    receive_counts: &mut [i32],
    receive_displacements: &mut [i32],
) -> Result<(), SpatialRemapKernelError> {
    let mut peer = 0usize;
    while peer < request_receive_counts.len() {
        let incoming = request_receive_counts[peer];
        let incoming_displacement = request_receive_displacements[peer];
        let outgoing = route_counts[peer];
        let outgoing_displacement = route_displacements[peer];
        if incoming < 0 || incoming_displacement < 0 || outgoing < 0 || outgoing_displacement < 0 {
            return Err(SpatialRemapKernelError::MpiCountOverflow);
        }
        let (count, displacement) = scale_segment(
            incoming as usize,
            incoming_displacement as usize,
            extra_count,
        )?;
        send_counts[peer] = count;
        send_displacements[peer] = displacement;
        let (count, displacement) = scale_segment(
            outgoing as usize,
            outgoing_displacement as usize,
            extra_count,
        )?;
        receive_counts[peer] = count;
        receive_displacements[peer] = displacement;
        peer += 1;
    }
    Ok(())
}

fn scale_segment(
    count: usize,
    displacement: usize,
    extra_count: usize,
) -> Result<(i32, i32), SpatialRemapKernelError> {
    let elements = match count.checked_mul(extra_count) {
        Some(value) => value,
        None => return Err(SpatialRemapKernelError::SizeOverflow),
    };
    let offset = match displacement.checked_mul(extra_count) {
        Some(value) => value,
        None => return Err(SpatialRemapKernelError::SizeOverflow),
    };
    if elements > i32::MAX as usize || offset > i32::MAX as usize {
        return Err(SpatialRemapKernelError::MpiCountOverflow);
    }
    Ok((elements as i32, offset as i32))
}
