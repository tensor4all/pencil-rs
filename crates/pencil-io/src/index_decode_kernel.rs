//! Standalone logical-dimension and column-major flat-index decoding kernels
//! (`PencilSpec.Impl.IndexDecodeKernel`).

pub const MAX_LOGICAL_RANK: usize = 1024;

pub enum IndexDecodeKernelError {
    LengthMismatch,
    ZeroExtent,
    RankLimit,
    MemberLength,
}

pub enum PackBytesError {
    StorageMismatch,
    SizeLimit,
}

/// The payload bytes of `elements` values of `width` bytes, rejecting storage of another length
/// first and then a product above `usize::MAX`.
pub fn checked_pack_bytes(
    elements: usize,
    storage_len: usize,
    width: usize,
) -> Result<usize, PackBytesError> {
    if elements != storage_len {
        return Err(PackBytesError::StorageMismatch);
    }
    match elements.checked_mul(width) {
        Some(bytes) => Ok(bytes),
        None => Err(PackBytesError::SizeLimit),
    }
}

/// The rank of `[first..., second...]`, rejecting an overflowing, zero or above-1024 rank.
pub fn logical_rank(first_len: usize, second_len: usize) -> Result<usize, IndexDecodeKernelError> {
    match first_len.checked_add(second_len) {
        Some(rank) => {
            if rank == 0 || rank > MAX_LOGICAL_RANK {
                Err(IndexDecodeKernelError::RankLimit)
            } else {
                Ok(rank)
            }
        }
        None => Err(IndexDecodeKernelError::RankLimit),
    }
}

/// Writes `[first..., second...]` to `out`, which must have exactly that length; `Err` leaves
/// `out` unchanged.
pub fn concat_dims(
    first: &[usize],
    second: &[usize],
    out: &mut [usize],
) -> Result<(), IndexDecodeKernelError> {
    if first.len() > out.len() || out.len() - first.len() != second.len() {
        return Err(IndexDecodeKernelError::LengthMismatch);
    }
    let mut i = 0;
    while i < first.len() {
        out[i] = first[i];
        i += 1;
    }
    let mut j = 0;
    while j < second.len() {
        out[first.len() + j] = second[j];
        j += 1;
    }
    Ok(())
}

/// Writes column-major coordinates of `flat` in `dims` to `indices`, checking length and
/// nonzero extents before the first write so `Err` preserves `indices`.
// This and the decode kernels below are inlined so the per-element loops of `pack_logical` and
// the decode kernels see the caller's constant width and rank (measured: outlined, integer
// decode was 5% slower).
#[inline(always)]
pub fn set_indices_column_major(
    flat: usize,
    dims: &[usize],
    indices: &mut [usize],
) -> Result<(), IndexDecodeKernelError> {
    if dims.len() != indices.len() {
        return Err(IndexDecodeKernelError::LengthMismatch);
    }
    let mut axis = 0;
    while axis < dims.len() {
        if dims[axis] == 0 {
            return Err(IndexDecodeKernelError::ZeroExtent);
        }
        axis += 1;
    }
    let mut remaining = flat;
    let mut axis = 0;
    while axis < dims.len() {
        indices[axis] = remaining % dims[axis];
        remaining /= dims[axis];
        axis += 1;
    }
    Ok(())
}

/// One canonical little-endian scalar decoder (`IoElement::decode_le`, implemented for every
/// `IoElement` in `format.rs`).
pub trait LeDecode {
    fn decode_le(bytes: &[u8]) -> Self;
}

/// One canonical little-endian scalar encoder (`IoElement::encode_le`, implemented for every
/// `IoElement` in `format.rs`): appends the `width` bytes of `self` to `out`.
pub trait LeEncode {
    fn encode_le(self, out: &mut Vec<u8>);
}

/// The column-major offset in physical (memory-order) storage of logical coordinates `indices`:
/// memory axis `a < memory_to_logical.len()` is logical axis `memory_to_logical[a]`, every later
/// axis is itself, and each axis has its logical extent.
fn memory_offset(logical_dims: &[usize], memory_to_logical: &[usize], indices: &[usize]) -> usize {
    let mut offset = 0;
    let mut stride = 1;
    let mut axis = 0;
    while axis < logical_dims.len() {
        let logical_axis = if axis < memory_to_logical.len() {
            memory_to_logical[axis]
        } else {
            axis
        };
        offset += indices[logical_axis] * stride;
        stride *= logical_dims[logical_axis];
        axis += 1;
    }
    offset
}

/// Appends to `out` the encoding of every element of physical storage `src` in logical
/// column-major order: logical flat index `n` decodes to coordinates in `logical_dims` and reads
/// `src[memory_offset(..)]`. `indices` is scratch of length `logical_dims.len()`.
pub fn pack_logical<T: LeEncode + Copy>(
    logical_dims: &[usize],
    memory_to_logical: &[usize],
    indices: &mut [usize],
    src: &[T],
    out: &mut Vec<u8>,
) -> Result<(), IndexDecodeKernelError> {
    let mut flat = 0;
    while flat < src.len() {
        set_indices_column_major(flat, logical_dims, indices)?;
        src[memory_offset(logical_dims, memory_to_logical, indices)].encode_le(out);
        flat += 1;
    }
    Ok(())
}

/// Decodes the element at physical flat index `physical_flat`: its physical coordinates in
/// `physical_dims` are moved to logical order (`memory_to_logical[a]` is the logical axis of
/// memory axis `a`; later axes keep their position), and the `width` bytes at that logical
/// column-major offset in `packed` are decoded. `physical_indices` and `logical_spatial` are
/// scratch of lengths `physical_dims.len()` and `memory_to_logical.len()`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn decode_at<T: LeDecode>(
    physical_dims: &[usize],
    logical_dims: &[usize],
    memory_to_logical: &[usize],
    physical_indices: &mut [usize],
    logical_spatial: &mut [usize],
    width: usize,
    packed: &[u8],
    physical_flat: usize,
) -> Result<T, IndexDecodeKernelError> {
    set_indices_column_major(physical_flat, physical_dims, physical_indices)?;
    let mut memory_axis = 0;
    while memory_axis < memory_to_logical.len() {
        logical_spatial[memory_to_logical[memory_axis]] = physical_indices[memory_axis];
        memory_axis += 1;
    }
    let mut logical_flat = 0;
    let mut stride = 1;
    let mut axis = 0;
    while axis < logical_dims.len() {
        let index = if axis < memory_to_logical.len() {
            logical_spatial[axis]
        } else {
            physical_indices[axis]
        };
        logical_flat += index * stride;
        stride *= logical_dims[axis];
        axis += 1;
    }
    let start = logical_flat * width;
    Ok(T::decode_le(&packed[start..start + width]))
}

/// Decodes physical flat indices `first..first + destination.len()` into `destination` in order
/// ([`decode_at`]); an `Err` stops before its slot.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn decode_run<T: LeDecode>(
    physical_dims: &[usize],
    logical_dims: &[usize],
    memory_to_logical: &[usize],
    physical_indices: &mut [usize],
    logical_spatial: &mut [usize],
    width: usize,
    packed: &[u8],
    first: usize,
    destination: &mut [T],
) -> Result<(), IndexDecodeKernelError> {
    let mut slot = 0;
    while slot < destination.len() {
        destination[slot] = decode_at(
            physical_dims,
            logical_dims,
            memory_to_logical,
            physical_indices,
            logical_spatial,
            width,
            packed,
            first + slot,
        )?;
        slot += 1;
    }
    Ok(())
}

/// The mutable local storage of a collection's members, in collection order.
pub trait MemberSlicesMut<T> {
    fn member_mut(&mut self, index: usize) -> &mut [T];
}

/// Decodes member `index < count` from physical flat index `index * per_member` into its
/// storage ([`decode_run`]), in collection order. A member whose length is not `per_member`
/// stops with `MemberLength` before its first write.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn decode_members<T: LeDecode, S: MemberSlicesMut<T>>(
    physical_dims: &[usize],
    logical_dims: &[usize],
    memory_to_logical: &[usize],
    physical_indices: &mut [usize],
    logical_spatial: &mut [usize],
    width: usize,
    packed: &[u8],
    members: &mut S,
    count: usize,
    per_member: usize,
) -> Result<(), IndexDecodeKernelError> {
    let mut index = 0;
    while index < count {
        let member = members.member_mut(index);
        if member.len() != per_member {
            return Err(IndexDecodeKernelError::MemberLength);
        }
        decode_run(
            physical_dims,
            logical_dims,
            memory_to_logical,
            physical_indices,
            logical_spatial,
            width,
            packed,
            index * per_member,
            member,
        )?;
        index += 1;
    }
    Ok(())
}

/// The local storage of a collection's members, in collection order.
pub trait MemberSlices<T> {
    fn member(&self, index: usize) -> &[T];
}

/// Appends the storage of members `0..count` to `storage` in collection order.
pub fn concat_members<T: Clone, S: MemberSlices<T>>(
    members: &S,
    count: usize,
    storage: &mut Vec<T>,
) {
    let mut index = 0;
    while index < count {
        storage.extend_from_slice(members.member(index));
        index += 1;
    }
}
