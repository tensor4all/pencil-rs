//! Standalone spatial remap kernels (`PencilSpec.Impl.SpatialRemapKernel`).

/// Schema word of the fixed operation header and of the plan descriptor.
pub const DESCRIPTOR_SCHEMA: u64 = 2;
/// Layout word of the plan descriptor: column-major request indices.
pub const LAYOUT_COLUMN_MAJOR: u64 = 0x434d_0001;
/// Operation word of `SpatialRemapPlan::prepare`.
pub const OP_PREPARE: u64 = 0x3601;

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

/// Counts the routes of each owner into the zeroed `counts`, stopping at the first route whose
/// owner is not below `counts.len()` or whose count would exceed `i32::MAX`.
pub fn count_owners(
    routes: &[RequestRoute],
    counts: &mut [i32],
) -> Result<(), SpatialRemapKernelError> {
    let mut i = 0;
    while i < routes.len() {
        let owner = routes[i].owner;
        if owner >= counts.len() {
            return Err(SpatialRemapKernelError::StructuralInconsistency);
        }
        if counts[owner] == i32::MAX {
            return Err(SpatialRemapKernelError::MpiCountOverflow);
        }
        counts[owner] += 1;
        i += 1;
    }
    Ok(())
}

/// The descriptor word of an affine sign: its two's-complement byte.
pub fn sign_word(sign: i8) -> u64 {
    (sign as u8) as u64
}

/// The two descriptor words of an affine offset: the low and high halves of its two's-complement
/// bits.
pub fn offset_words(offset: i128) -> (u64, u64) {
    let bits = offset as u128;
    (bits as u64, (bits >> 64) as u64)
}

fn copy_usizes(values: &[usize], out: &mut [u64], at: usize) -> usize {
    let mut i = 0;
    while i < values.len() {
        out[at + i] = values[i] as u64;
        i += 1;
    }
    at + values.len()
}

fn copy_bytes(bytes: &[u8], out: &mut [u64], at: usize) -> usize {
    let mut i = 0;
    while i < bytes.len() {
        out[at + i] = bytes[i] as u64;
        i += 1;
    }
    at + bytes.len()
}

fn copy_signs(signs: &[i8], out: &mut [u64], at: usize) -> usize {
    let mut i = 0;
    while i < signs.len() {
        out[at + i] = sign_word(signs[i]);
        i += 1;
    }
    at + signs.len()
}

fn copy_offsets(offsets: &[i128], out: &mut [u64], at: usize) -> usize {
    let mut i = 0;
    while i < offsets.len() {
        let (low, high) = offset_words(offsets[i]);
        out[at + 2 * i] = low;
        out[at + 2 * i + 1] = high;
        i += 1;
    }
    at + 2 * offsets.len()
}

/// Writes the plan descriptor: the header (schema, layout, prepare operation, the dimension
/// counts `source_shape.len()` and `grid.len()`, `ranks`), the process grid, the shape,
/// decomposition and permutation of both pencils, the extra rank and extents, the sign and offset
/// words, the element size and alignment, then each type name's length and bytes. `out` must hold
/// exactly that many words; it is unchanged on `Err`. Every `usize` fits a `u64` on supported
/// targets.
#[allow(clippy::too_many_arguments)]
pub fn fill_plan_descriptor(
    ranks: usize,
    grid: &[usize],
    source_shape: &[usize],
    source_decomposition: &[usize],
    source_permutation: &[usize],
    destination_shape: &[usize],
    destination_decomposition: &[usize],
    destination_permutation: &[usize],
    extra: &[usize],
    signs: &[i8],
    offsets: &[i128],
    element_size: usize,
    element_align: usize,
    type_name: &[u8],
    equivalent_name: &[u8],
    out: &mut [u64],
) -> Result<(), SpatialRemapKernelError> {
    let len = 6
        + grid.len() as u128
        + source_shape.len() as u128
        + source_decomposition.len() as u128
        + source_permutation.len() as u128
        + destination_shape.len() as u128
        + destination_decomposition.len() as u128
        + destination_permutation.len() as u128
        + 1
        + extra.len() as u128
        + signs.len() as u128
        + 2 * offsets.len() as u128
        + 3
        + type_name.len() as u128
        + 1
        + equivalent_name.len() as u128;
    if len != out.len() as u128 {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    out[0] = DESCRIPTOR_SCHEMA;
    out[1] = LAYOUT_COLUMN_MAJOR;
    out[2] = OP_PREPARE;
    out[3] = source_shape.len() as u64;
    out[4] = grid.len() as u64;
    out[5] = ranks as u64;
    let at = copy_usizes(grid, out, 6);
    let at = copy_usizes(source_shape, out, at);
    let at = copy_usizes(source_decomposition, out, at);
    let at = copy_usizes(source_permutation, out, at);
    let at = copy_usizes(destination_shape, out, at);
    let at = copy_usizes(destination_decomposition, out, at);
    let at = copy_usizes(destination_permutation, out, at);
    out[at] = extra.len() as u64;
    let at = copy_usizes(extra, out, at + 1);
    let at = copy_signs(signs, out, at);
    let at = copy_offsets(offsets, out, at);
    out[at] = element_size as u64;
    out[at + 1] = element_align as u64;
    out[at + 2] = type_name.len() as u64;
    let at = copy_bytes(type_name, out, at + 3);
    out[at] = equivalent_name.len() as u64;
    copy_bytes(equivalent_name, out, at + 1);
    Ok(())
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

/// The global coordinate of local logical slot `logical_linear`: [`decode_local_logical`] into
/// `out`, then `starts` added axis by axis (`SizeOverflow` on overflow).
#[inline]
pub fn destination_coordinate(
    logical_linear: usize,
    local_len: usize,
    logical_shape: &[usize],
    starts: &[usize],
    out: &mut [usize],
) -> Result<(), SpatialRemapKernelError> {
    if starts.len() != out.len() {
        return Err(SpatialRemapKernelError::StructuralInconsistency);
    }
    decode_local_logical(logical_linear, local_len, logical_shape, out)?;
    let mut axis = 0usize;
    while axis < out.len() {
        out[axis] = match starts[axis].checked_add(out[axis]) {
            Some(value) => value,
            None => return Err(SpatialRemapKernelError::SizeOverflow),
        };
        axis += 1;
    }
    Ok(())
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

/// Checks that every offset is below `local_len`, the bound under which the payload copies index
/// one local block. `prepare` runs it on both offset tables, so `apply_views` needs no check.
pub fn check_offsets_below(
    offsets: &[usize],
    local_len: usize,
) -> Result<(), SpatialRemapKernelError> {
    let mut i = 0usize;
    while i < offsets.len() {
        if offsets[i] >= local_len {
            return Err(SpatialRemapKernelError::StructuralInconsistency);
        }
        i += 1;
    }
    Ok(())
}

/// For every peer `p` with requests and every extra block `e`, copies the requested local values
/// into the peer's payload segment:
/// `dst[pay_displs[p] + e * req_counts[p] + j] = src[e * local_len + offsets[req_displs[p] + j]]`.
/// `prepare` validated every index (counts, displacements, offsets and both lengths).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn pack_payload<T: Copy>(
    extra_count: usize,
    local_len: usize,
    req_counts: &[i32],
    req_displs: &[i32],
    pay_displs: &[i32],
    offsets: &[usize],
    src: &[T],
    dst: &mut [T],
) {
    let mut peer = 0usize;
    while peer < req_counts.len() {
        let req_count = req_counts[peer] as usize;
        if req_count != 0 {
            let req_start = req_displs[peer] as usize;
            let pay_start = pay_displs[peer] as usize;
            let offs = &offsets[req_start..req_start + req_count];
            let mut extra = 0usize;
            while extra < extra_count {
                let local = extra * local_len;
                let block = &src[local..local + local_len];
                let pay = pay_start + extra * req_count;
                let segment = &mut dst[pay..pay + req_count];
                let mut j = 0usize;
                while j < req_count {
                    segment[j] = block[offs[j]];
                    j += 1;
                }
                extra += 1;
            }
        }
        peer += 1;
    }
}

/// The inverse placement of [`pack_payload`]: for every peer `p` with requests and every extra
/// block `e`, `dst[e * local_len + offsets[req_displs[p] + j]] = src[pay_displs[p] + e *
/// req_counts[p] + j]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn unpack_payload<T: Copy>(
    extra_count: usize,
    local_len: usize,
    req_counts: &[i32],
    req_displs: &[i32],
    pay_displs: &[i32],
    offsets: &[usize],
    src: &[T],
    dst: &mut [T],
) {
    let mut peer = 0usize;
    while peer < req_counts.len() {
        let req_count = req_counts[peer] as usize;
        if req_count != 0 {
            let req_start = req_displs[peer] as usize;
            let pay_start = pay_displs[peer] as usize;
            let offs = &offsets[req_start..req_start + req_count];
            let mut extra = 0usize;
            while extra < extra_count {
                let pay = pay_start + extra * req_count;
                let segment = &src[pay..pay + req_count];
                let local = extra * local_len;
                let block = &mut dst[local..local + local_len];
                let mut j = 0usize;
                while j < req_count {
                    block[offs[j]] = segment[j];
                    j += 1;
                }
                extra += 1;
            }
        }
        peer += 1;
    }
}
