//! Checked affine redistribution between arbitrary pencil layouts.

use std::{
    any::type_name,
    fmt,
    mem::{MaybeUninit, align_of, size_of},
    sync::Arc,
};

use mpi::{
    Count,
    collective::CommunicatorCollectives,
    datatype::{DatatypeRef, Equivalence, UserDatatype},
    raw::traits::{AsRaw, FromRaw},
    topology::Communicator,
};
use thiserror::Error;

use crate::{
    ExtraShape, MpiTopology, Pencil, TopologyError,
    checked::try_reserve_vec,
    checked_partition::{
        CheckedPartition, CheckedPartitionMut, DatatypePartition, DatatypePartitionMut,
    },
    geometry::column_major_offset,
    preflight::{WORD_CHUNK, agree_header, agree_preflight, agree_words},
    scalar_kernel::{
        AffineKernelError, affine_coordinate_axis, partition_owner as kernel_partition_owner,
    },
    spatial_remap_kernel::{self, SpatialRemapKernelError, sign_word},
};

const DESCRIPTOR_SCHEMA: u64 = 2;
const LAYOUT_COLUMN_MAJOR: u64 = 0x434d_0001;
const OP_PREPARE: u64 = 0x3601;
const OP_APPLY: u64 = 0x3602;

#[cfg(test)]
crate::protocol_tests::pin_protocol! {
    2;
    OP_PREPARE = 0x3601,
    OP_APPLY = 0x3602,
}

/// Errors returned while preparing or applying a [`SpatialRemapPlan`].
#[derive(Debug, Error)]
pub enum SpatialRemapError {
    /// The two pencils do not share the same topology object.
    #[error("source and destination pencils use different topology objects")]
    DifferentTopology,

    /// The source and destination global spatial shapes differ.
    #[error("source and destination global spatial shapes differ")]
    DifferentShape,

    /// An affine-map sign is not `-1` or `1`.
    #[error("affine sign {sign} on spatial axis {axis} is not -1 or 1")]
    InvalidAffineSign {
        /// The spatial axis with the invalid sign.
        axis: usize,
        /// The rejected sign.
        sign: i8,
    },

    /// A supplied view's extra dimensions differ from the prepared shape.
    #[error("view extra shape differs from the spatial remap plan")]
    DifferentExtraShape,

    /// A supplied view's pencil layout differs from the prepared layout.
    #[error("view layout differs from the spatial remap plan")]
    LayoutMismatch,

    /// At least one rank rejected a local collective precondition.
    #[error("a collective spatial-remap precondition failed on another rank")]
    CollectivePreconditionFailed,

    /// Ranks supplied different operation or plan descriptors.
    #[error("collective spatial-remap descriptors differ between ranks")]
    CollectiveDescriptorMismatch,

    /// A shape, linear index, byte count, or displacement overflowed `usize`.
    #[error("spatial-remap size or index overflowed usize")]
    SizeOverflow,

    /// An element count or displacement does not fit MPI's `Count`.
    #[error("spatial-remap count or displacement does not fit MPI Count")]
    MpiCountOverflow,

    /// Allocation failed during collective preparation.
    #[error("allocation failed while preparing {stage} ({elements} elements)")]
    Allocation {
        /// The data being prepared.
        stage: &'static str,
        /// The requested number of elements.
        elements: usize,
    },

    /// An index sent to this rank is not owned by this rank.
    #[error("rank {rank} received a request for non-owned global index {global_index}")]
    WrongOwner {
        /// The rank that received the invalid request.
        rank: i32,
        /// The requested column-major global spatial index.
        global_index: u64,
    },

    /// Prepared metadata contradicted the validated pencil geometry.
    #[error("spatial-remap metadata is internally inconsistent")]
    StructuralInconsistency,

    /// The payload type or its MPI datatype cannot safely describe one Rust value.
    #[error("payload type has an unsupported MPI datatype layout")]
    UnsupportedDatatype,

    /// A topology operation failed while preparing the remap.
    #[error(transparent)]
    Topology(#[from] TopologyError),
}

#[derive(Clone, Copy)]
struct RequestRoute {
    owner: usize,
    global_index: u64,
    destination_offset: usize,
}

struct OwnerRoutes {
    entries: Vec<RequestRoute>,
    counts: Vec<Count>,
    displacements: Vec<Count>,
}

struct RequestBuffers {
    send_indices: Vec<u64>,
    destination_offsets: Vec<usize>,
    receive_indices: Vec<u64>,
}

struct ReceiveLayout {
    displacements: Vec<Count>,
    total: usize,
}

#[cfg_attr(test, derive(Debug, Clone, PartialEq, Eq))]
struct PayloadLayout {
    send_counts: Vec<Count>,
    send_displacements: Vec<Count>,
    receive_counts: Vec<Count>,
    receive_displacements: Vec<Count>,
    send_len: usize,
    receive_len: usize,
}

/// A reusable, collectively prepared affine redistribution plan.
///
/// `prepare` and every `apply_views` call are collective over the source
/// topology's full Cartesian communicator. The source and destination pencils
/// must share that rank-local topology object and global shape; arbitrary
/// decomposition and memory permutations are supported. Each logical point
/// maps as `source[a] = (signs[a] * destination[a] + offsets[a]) mod extent[a]`.
/// The raw `i128` offsets are collectively compared without normalization;
/// reduction modulo the positive extent is used only while preparing routes.
/// Every extra-shape group uses the same spatial map, and its axes are not
/// transformed.
///
/// The plan owns the pencils, exact extra shape, descriptor, routes, a duplicated
/// standard MPI datatype, and initialized send/receive storage. Reuse the plan
/// for repeated calls with checked views of those layouts. `apply_views` does
/// not allocate or call user `Clone`, `Default`, `Equivalence`, or datatype
/// methods. Its collective preflight runs before packing and ordinary failures
/// preserve both views and all plan contents. The payload type must have a
/// correct unsafe `Equivalence` implementation whose typemap accesses only
/// initialized fields within each `T`; the plan validates extent and true
/// extent, but cannot prove a custom typemap's semantic correctness.
///
/// Drop the plan and its topology before MPI is finalized. MPI failures,
/// process loss, and arbitrary panics are outside the recovery guarantee.
pub struct SpatialRemapPlan<T, const N: usize, const M: usize> {
    source: Arc<Pencil<N, M>>,
    destination: Arc<Pencil<N, M>>,
    extra_shape: ExtraShape,
    signs: [i8; N],
    offsets: [i128; N],
    descriptor: Vec<u64>,
    request_send_counts: Vec<Count>,
    request_send_displacements: Vec<Count>,
    request_receive_counts: Vec<Count>,
    request_receive_displacements: Vec<Count>,
    destination_offsets: Vec<usize>,
    source_offsets: Vec<usize>,
    payload: PayloadLayout,
    send_buffer: Vec<T>,
    receive_buffer: Vec<T>,
    datatype: UserDatatype,
}

impl<T, const N: usize, const M: usize> fmt::Debug for SpatialRemapPlan<T, N, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpatialRemapPlan")
            .field("source", &self.source)
            .field("destination", &self.destination)
            .field("extra_shape", &self.extra_shape)
            .field("signs", &self.signs)
            .field("offsets", &self.offsets)
            .field("send_len", &self.payload.send_len)
            .field("receive_len", &self.payload.receive_len)
            .finish_non_exhaustive()
    }
}

impl<T, const N: usize, const M: usize> SpatialRemapPlan<T, N, M>
where
    T: Equivalence + Copy,
{
    /// Collectively prepares a reusable affine redistribution plan.
    ///
    /// All ranks must use the same source communicator context, `T`, `N`, `M`,
    /// call order, and correct `Equivalence` implementation. Preparation
    /// compares the complete descriptor and allocates all routes and initialized
    /// payload buffers before returning. `buffer_init` is copied into those
    /// buffers; it need not implement `Default`. Zero-sized payload types are
    /// rejected. Each peer count and displacement must fit `mpi::Count`;
    /// segment ends and total lengths use checked `usize` arithmetic and need
    /// not fit `mpi::Count`. Large-message chunking is not provided.
    pub fn prepare(
        source: Arc<Pencil<N, M>>,
        destination: Arc<Pencil<N, M>>,
        extra_shape: ExtraShape,
        signs: [i8; N],
        offsets: [i128; N],
        buffer_init: T,
    ) -> Result<Self, SpatialRemapError> {
        let communicator = source.topology().communicator();
        let header = [
            DESCRIPTOR_SCHEMA,
            OP_PREPARE,
            dimension_word(N),
            dimension_word(M),
            0,
        ];
        if !agree_header(communicator, header) {
            return Err(SpatialRemapError::CollectiveDescriptorMismatch);
        }

        agree_signs(communicator, &signs)?;
        agree_pencil_metadata(communicator, &source, &destination)?;
        let descriptor = agree_plan_descriptor::<T, N, M, _>(
            communicator,
            &source,
            &destination,
            &extra_shape,
            &signs,
            &offsets,
        )?;

        if size_of::<T>() == 0 {
            return Err(SpatialRemapError::UnsupportedDatatype);
        }

        let routes = agree_stage(
            communicator,
            build_owner_routes(&source, &destination, &signs, &offsets),
        )?;
        let communicator_size = source.topology().size();
        let mut receive_counts = agree_stage(
            communicator,
            filled_vec(communicator_size, 0, "request receive counts"),
        )?;
        communicator.all_to_all_into(&routes.counts[..], &mut receive_counts[..]);

        let receive_layout = agree_stage(
            communicator,
            receive_layout(&receive_counts, source.local_len()),
        )?;
        let mut request_buffers = agree_stage(
            communicator,
            allocate_request_buffers(&routes, receive_layout.total),
        )?;

        let send_partition = CheckedPartition::new(
            &request_buffers.send_indices[..],
            routes.counts.as_slice(),
            routes.displacements.as_slice(),
        );
        let mut receive_partition = CheckedPartitionMut::new(
            &mut request_buffers.receive_indices[..],
            receive_counts.as_slice(),
            receive_layout.displacements.as_slice(),
        );
        communicator.all_to_all_varcount_into(&send_partition, &mut receive_partition);

        let source_offsets = agree_stage(
            communicator,
            incoming_source_offsets(
                &source,
                &request_buffers.receive_indices[..receive_layout.total],
            ),
        )?;
        let payload = agree_stage(
            communicator,
            payload_layout::<T>(
                &routes,
                &receive_counts,
                &receive_layout.displacements,
                source.local_len(),
                destination.local_len(),
                extra_shape.element_count(),
                communicator_size,
            ),
        )?;
        let (send_buffer, receive_buffer) = agree_stage(
            communicator,
            filled_vec(payload.send_len.max(1), buffer_init, "payload send buffer").and_then(
                |send| {
                    Ok((
                        send,
                        filled_vec(
                            payload.receive_len.max(1),
                            buffer_init,
                            "payload receive buffer",
                        )?,
                    ))
                },
            ),
        )?;
        let datatype = agree_stage(
            communicator,
            duplicate_checked_datatype::<T, M>(source.topology().as_ref()),
        )?;

        Ok(Self {
            source,
            destination,
            extra_shape,
            signs,
            offsets,
            descriptor,
            request_send_counts: routes.counts,
            request_send_displacements: routes.displacements,
            request_receive_counts: receive_counts,
            request_receive_displacements: receive_layout.displacements,
            destination_offsets: request_buffers.destination_offsets,
            source_offsets,
            payload,
            send_buffer,
            receive_buffer,
            datatype,
        })
    }

    /// Collectively applies the prepared map to checked source and destination views.
    ///
    /// View construction itself is local; callers must agree any failure there
    /// before entering this method. This method first agrees the operation and
    /// immutable plan descriptor, then validates extra shapes and pencil layouts
    /// on all ranks. Only after successful validation does it pack, execute one
    /// full-Cartesian `MPI_Alltoallv`, and unpack. It performs no Rust
    /// allocation. Ordinary preflight errors leave source, destination, and all
    /// plan contents unchanged.
    pub fn apply_views(
        &mut self,
        source: crate::PencilArrayView<'_, T, N, M>,
        mut destination: crate::PencilArrayViewMut<'_, T, N, M>,
    ) -> Result<(), SpatialRemapError> {
        let communicator = self.source.topology().communicator();
        let header = [
            DESCRIPTOR_SCHEMA,
            OP_APPLY,
            dimension_word(N),
            dimension_word(M),
            dimension_word(self.descriptor.len()),
        ];
        if !agree_header(communicator, header) {
            return Err(SpatialRemapError::CollectiveDescriptorMismatch);
        }
        agree_or::<_, WORD_CHUNK>(
            communicator,
            &self.descriptor,
            SpatialRemapError::CollectiveDescriptorMismatch,
        )?;

        agree_stage(communicator, validate_views(self, &source, &destination))?;

        let extra_count = self.extra_shape.element_count();
        transfer_payload::<T, true>(
            extra_count,
            self.source.local_len(),
            &self.request_receive_counts,
            &self.request_receive_displacements,
            &self.payload.send_displacements,
            &self.source_offsets,
            source.as_slice(),
            &mut self.send_buffer,
        );
        {
            // SAFETY: `prepare` duplicated and checked this datatype: its extent
            // equals `size_of::<T>()`, its true typemap lies within one T, and
            // `Equivalence` guarantees it does not read uninitialized padding.
            // Peer counts and displacements were checked against the initialized
            // logical lengths and fit `mpi::Count`; the physical one-element
            // dummy is used only when the logical length is zero.
            let send_partition = unsafe {
                DatatypePartition::new(
                    &self.send_buffer[..],
                    self.payload.send_counts.as_slice(),
                    self.payload.send_displacements.as_slice(),
                    &self.datatype,
                )
            };
            // SAFETY: the same checked receive datatype and bounds apply; the
            // exclusive view cannot alias the source or the separately owned
            // send buffer.
            let mut receive_partition = unsafe {
                DatatypePartitionMut::new(
                    &mut self.receive_buffer[..],
                    self.payload.receive_counts.as_slice(),
                    self.payload.receive_displacements.as_slice(),
                    &self.datatype,
                )
            };
            self.source
                .topology()
                .communicator()
                .all_to_all_varcount_into(&send_partition, &mut receive_partition);
        }
        transfer_payload::<T, false>(
            extra_count,
            self.destination.local_len(),
            &self.request_send_counts,
            &self.request_send_displacements,
            &self.payload.receive_displacements,
            &self.destination_offsets,
            &self.receive_buffer,
            destination.as_mut_slice(),
        );
        Ok(())
    }
}

fn dimension_word(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn count_of(value: usize) -> Result<Count, SpatialRemapError> {
    Count::try_from(value).map_err(|_| SpatialRemapError::MpiCountOverflow)
}

fn kernel_error(err: SpatialRemapKernelError) -> SpatialRemapError {
    match err {
        SpatialRemapKernelError::StructuralInconsistency => {
            SpatialRemapError::StructuralInconsistency
        }
        SpatialRemapKernelError::SizeOverflow => SpatialRemapError::SizeOverflow,
        SpatialRemapKernelError::MpiCountOverflow => SpatialRemapError::MpiCountOverflow,
        SpatialRemapKernelError::UnsupportedDatatype => SpatialRemapError::UnsupportedDatatype,
    }
}

fn agree_stage<C, V>(comm: &C, local: Result<V, SpatialRemapError>) -> Result<V, SpatialRemapError>
where
    C: CommunicatorCollectives,
{
    agree_preflight(comm, local, SpatialRemapError::CollectivePreconditionFailed)
}

fn agree_or<C: CommunicatorCollectives, const CHUNK: usize>(
    comm: &C,
    words: &[u64],
    mismatch: SpatialRemapError,
) -> Result<(), SpatialRemapError> {
    if agree_words::<_, CHUNK>(comm, words) {
        Ok(())
    } else {
        Err(mismatch)
    }
}

fn agree_signs<C: CommunicatorCollectives, const N: usize>(
    comm: &C,
    signs: &[i8; N],
) -> Result<(), SpatialRemapError> {
    let words = signs.map(sign_word);
    agree_or::<_, WORD_CHUNK>(
        comm,
        &words,
        SpatialRemapError::CollectiveDescriptorMismatch,
    )?;
    let valid = signs
        .iter()
        .enumerate()
        .find(|(_, sign)| **sign != -1 && **sign != 1)
        .map(|(axis, sign)| SpatialRemapError::InvalidAffineSign { axis, sign: *sign })
        .map_or(Ok(()), Err);
    agree_stage(comm, valid)
}

fn agree_pencil_metadata<C: CommunicatorCollectives, const N: usize, const M: usize>(
    comm: &C,
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
) -> Result<(), SpatialRemapError> {
    agree_stage(
        comm,
        source
            .same_topology(destination)
            .then_some(())
            .ok_or(SpatialRemapError::DifferentTopology),
    )?;
    agree_stage(
        comm,
        (source.global_shape() == destination.global_shape())
            .then_some(())
            .ok_or(SpatialRemapError::DifferentShape),
    )?;
    agree_usize_array(
        comm,
        source.topology().process_grid(),
        SpatialRemapError::DifferentTopology,
    )?;
    agree_or::<_, 1>(
        comm,
        &[dimension_word(source.topology().size())],
        SpatialRemapError::DifferentTopology,
    )?;
    agree_usize_array(
        comm,
        source.global_shape(),
        SpatialRemapError::DifferentShape,
    )
}

fn agree_usize_array<C: CommunicatorCollectives, const K: usize>(
    comm: &C,
    values: &[usize; K],
    mismatch: SpatialRemapError,
) -> Result<(), SpatialRemapError> {
    agree_stage(comm, count_of(K).map(|_| ()))?;
    if K == 0 {
        return Ok(());
    }
    agree_or::<_, K>(comm, &(*values).map(dimension_word), mismatch)
}

fn descriptor_length<T: Equivalence, const N: usize, const M: usize>(
    extra_shape: &ExtraShape,
) -> Result<usize, SpatialRemapError> {
    [
        Some(6),
        Some(M),
        N.checked_mul(4),
        M.checked_mul(2),
        Some(1),
        Some(extra_shape.dimensions().len()),
        Some(N),
        N.checked_mul(2),
        Some(4),
        Some(type_name::<T>().len()),
        Some(type_name::<<T as Equivalence>::Out>().len()),
    ]
    .into_iter()
    .try_fold(0usize, |acc, part| acc.checked_add(part?))
    .ok_or(SpatialRemapError::SizeOverflow)
}

fn agree_plan_descriptor<T, const N: usize, const M: usize, C>(
    comm: &C,
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
    extra_shape: &ExtraShape,
    signs: &[i8; N],
    offsets: &[i128; N],
) -> Result<Vec<u64>, SpatialRemapError>
where
    T: Equivalence,
    C: CommunicatorCollectives,
{
    let descriptor_len = agree_stage(comm, descriptor_length::<T, N, M>(extra_shape))?;
    let length_word = agree_stage(
        comm,
        u64::try_from(descriptor_len).map_err(|_| SpatialRemapError::SizeOverflow),
    )?;
    agree_or::<_, 1>(
        comm,
        &[length_word],
        SpatialRemapError::CollectiveDescriptorMismatch,
    )?;

    let descriptor = agree_stage(
        comm,
        build_descriptor::<T, N, M>(
            descriptor_len,
            source,
            destination,
            extra_shape,
            signs,
            offsets,
        ),
    )?;
    agree_or::<_, WORD_CHUNK>(
        comm,
        &descriptor,
        SpatialRemapError::CollectiveDescriptorMismatch,
    )?;
    Ok(descriptor)
}

fn push_usizes(
    out: &mut Vec<u64>,
    values: impl IntoIterator<Item = usize>,
) -> Result<(), SpatialRemapError> {
    for value in values {
        out.push(u64::try_from(value).map_err(|_| SpatialRemapError::SizeOverflow)?);
    }
    Ok(())
}

fn build_descriptor<T: Equivalence, const N: usize, const M: usize>(
    length: usize,
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
    extra_shape: &ExtraShape,
    signs: &[i8; N],
    offsets: &[i128; N],
) -> Result<Vec<u64>, SpatialRemapError> {
    let mut out = reserve_vec(length, "collective descriptor")?;
    out.extend([
        DESCRIPTOR_SCHEMA,
        LAYOUT_COLUMN_MAJOR,
        OP_PREPARE,
        dimension_word(N),
        dimension_word(M),
        dimension_word(source.topology().size()),
    ]);
    push_usizes(&mut out, source.topology().process_grid().iter().copied())?;
    for p in [source, destination] {
        push_usizes(&mut out, p.global_shape().iter().copied())?;
        push_usizes(&mut out, p.decomposition().iter().map(|a| a.index()))?;
        push_usizes(&mut out, p.permutation().axes().iter().map(|a| a.index()))?;
    }
    let extra = extra_shape.dimensions();
    push_usizes(
        &mut out,
        std::iter::once(extra.len()).chain(extra.iter().copied()),
    )?;
    out.extend(signs.iter().map(|&s| sign_word(s)));
    for &offset in offsets {
        let bits = offset as u128;
        out.extend([bits as u64, (bits >> 64) as u64]);
    }
    push_usizes(&mut out, [size_of::<T>(), align_of::<T>()])?;
    for name in [type_name::<T>(), type_name::<<T as Equivalence>::Out>()] {
        push_usizes(&mut out, [name.len()])?;
        out.extend(name.bytes().map(u64::from));
    }
    (out.len() == length)
        .then_some(out)
        .ok_or(SpatialRemapError::StructuralInconsistency)
}

fn reserve_vec<T>(elements: usize, stage: &'static str) -> Result<Vec<T>, SpatialRemapError> {
    try_reserve_vec(elements, |elements| SpatialRemapError::Allocation {
        stage,
        elements,
    })
}

fn filled_vec<T: Copy>(
    length: usize,
    value: T,
    stage: &'static str,
) -> Result<Vec<T>, SpatialRemapError> {
    let mut values = reserve_vec(length, stage)?;
    values.resize_with(length, || value);
    Ok(values)
}

fn build_owner_routes<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
    signs: &[i8; N],
    offsets: &[i128; N],
) -> Result<OwnerRoutes, SpatialRemapError> {
    let rank_count = source.topology().size();
    let mut entries = reserve_vec(destination.local_len(), "owner request routes")?;

    for logical_linear in 0..destination.local_len() {
        let mut local = [0usize; N];
        spatial_remap_kernel::decode_local_logical(
            logical_linear,
            destination.local_len(),
            &destination.local_shape_logical(),
            &mut local,
        )
        .map_err(kernel_error)?;
        let mut destination_global = [0usize; N];
        for axis in 0..N {
            destination_global[axis] = destination.local_ranges()[axis]
                .start
                .checked_add(local[axis])
                .ok_or(SpatialRemapError::SizeOverflow)?;
        }
        let source_global =
            affine_coordinate(destination_global, *source.global_shape(), signs, offsets)?;
        let owner = owner_rank(source, source_global)?;
        let global_linear = column_major_offset(&source.global_shape()[..], &source_global[..])
            .map_err(|_| SpatialRemapError::StructuralInconsistency)?;
        let destination_offset = local_source_offset(destination, destination_global)
            .ok_or(SpatialRemapError::StructuralInconsistency)?;
        entries.push(RequestRoute {
            owner,
            global_index: u64::try_from(global_linear)
                .map_err(|_| SpatialRemapError::SizeOverflow)?,
            destination_offset,
        });
    }
    // Destination offsets are unique, so the unstable sort is deterministic and
    // needs no scratch allocation.
    entries.sort_unstable_by_key(|entry| (entry.owner, entry.destination_offset));

    let mut counts = filled_vec(rank_count, 0 as Count, "owner MPI counts")?;
    for entry in &entries {
        let count = counts
            .get_mut(entry.owner)
            .ok_or(SpatialRemapError::StructuralInconsistency)?;
        *count = count
            .checked_add(1)
            .ok_or(SpatialRemapError::MpiCountOverflow)?;
    }
    let (displacements, total) = prefix_displacements(&counts, "owner MPI displacements")?;
    if total != entries.len() {
        return Err(SpatialRemapError::StructuralInconsistency);
    }
    Ok(OwnerRoutes {
        entries,
        counts,
        displacements,
    })
}

fn affine_coordinate<const N: usize>(
    destination: [usize; N],
    shape: [usize; N],
    signs: &[i8; N],
    offsets: &[i128; N],
) -> Result<[usize; N], SpatialRemapError> {
    let mut source = [0usize; N];
    for axis in 0..N {
        source[axis] =
            affine_coordinate_axis(destination[axis], shape[axis], signs[axis], offsets[axis])
                .map_err(|err| match err {
                    AffineKernelError::InvalidExtent | AffineKernelError::InvalidSign => {
                        SpatialRemapError::StructuralInconsistency
                    }
                    AffineKernelError::SizeOverflow => SpatialRemapError::SizeOverflow,
                })?;
    }
    Ok(source)
}

fn owner_rank<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    global: [usize; N],
) -> Result<usize, SpatialRemapError> {
    let mut owner_coords = [0usize; M];
    for (topology_axis, owner_coordinate) in owner_coords.iter_mut().enumerate() {
        let spatial_axis = source.decomposition()[topology_axis].index();
        *owner_coordinate = partition_owner(
            global[spatial_axis],
            source.global_shape()[spatial_axis],
            source.topology().process_grid()[topology_axis],
        )?;
    }
    let rank = source.topology().rank_at(owner_coords)?;
    let rank = usize::try_from(rank).map_err(|_| SpatialRemapError::StructuralInconsistency)?;
    if rank >= source.topology().size() {
        return Err(SpatialRemapError::StructuralInconsistency);
    }
    Ok(rank)
}

fn partition_owner(index: usize, extent: usize, parts: usize) -> Result<usize, SpatialRemapError> {
    kernel_partition_owner(index, extent, parts)
        .map_err(|_| SpatialRemapError::StructuralInconsistency)
}

fn prefix_displacements(
    counts: &[Count],
    stage: &'static str,
) -> Result<(Vec<Count>, usize), SpatialRemapError> {
    let mut displacements = filled_vec(counts.len(), 0 as Count, stage)?;
    let total = spatial_remap_kernel::prefix_displacements(counts, &mut displacements)
        .map_err(kernel_error)?;
    Ok((displacements, total))
}

fn receive_layout(
    counts: &[Count],
    expected_total: usize,
) -> Result<ReceiveLayout, SpatialRemapError> {
    let (displacements, total) = prefix_displacements(counts, "request receive displacements")?;
    if total != expected_total {
        return Err(SpatialRemapError::StructuralInconsistency);
    }
    Ok(ReceiveLayout {
        displacements,
        total,
    })
}

fn allocate_request_buffers(
    routes: &OwnerRoutes,
    receive_len: usize,
) -> Result<RequestBuffers, SpatialRemapError> {
    let mut send_indices = reserve_vec(routes.entries.len().max(1), "request send buffer")?;
    let mut destination_offsets = reserve_vec(routes.entries.len(), "destination request indices")?;
    for entry in &routes.entries {
        send_indices.push(entry.global_index);
        destination_offsets.push(entry.destination_offset);
    }
    if send_indices.is_empty() {
        send_indices.push(0);
    }
    let receive_indices = filled_vec(receive_len.max(1), 0u64, "request receive buffer")?;
    Ok(RequestBuffers {
        send_indices,
        destination_offsets,
        receive_indices,
    })
}

fn incoming_source_offsets<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    requests: &[u64],
) -> Result<Vec<usize>, SpatialRemapError> {
    let mut offsets = filled_vec(requests.len(), 0usize, "incoming source indices")?;
    let rank = source.topology().rank();
    let local_rank =
        usize::try_from(rank).map_err(|_| SpatialRemapError::StructuralInconsistency)?;
    for (slot, global_index) in requests.iter().copied().enumerate() {
        let mut global = [0usize; N];
        spatial_remap_kernel::decode_global_coordinate(
            global_index,
            source.global_len(),
            source.global_shape(),
            &mut global,
        )
        .map_err(|_| SpatialRemapError::WrongOwner { rank, global_index })?;
        if owner_rank(source, global)? != local_rank {
            return Err(SpatialRemapError::WrongOwner { rank, global_index });
        }
        offsets[slot] = local_source_offset(source, global)
            .ok_or(SpatialRemapError::WrongOwner { rank, global_index })?;
    }
    if offsets.len() != source.local_len() {
        return Err(SpatialRemapError::StructuralInconsistency);
    }
    Ok(offsets)
}

fn local_source_offset<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    global: [usize; N],
) -> Option<usize> {
    let ranges = pencil.local_ranges();
    spatial_remap_kernel::local_source_offset(
        &global,
        &ranges.each_ref().map(|range| range.start),
        &ranges.each_ref().map(|range| range.end),
        &pencil.permutation().axes().map(|axis| axis.index()),
        &pencil.local_shape_memory(),
    )
    .ok()
}

fn payload_layout<T>(
    routes: &OwnerRoutes,
    request_receive_counts: &[Count],
    request_receive_displacements: &[Count],
    source_spatial_len: usize,
    destination_spatial_len: usize,
    extra_count: usize,
    communicator_size: usize,
) -> Result<PayloadLayout, SpatialRemapError> {
    let (send_len, receive_len) = spatial_remap_kernel::validate_payload_layout(
        request_receive_counts,
        request_receive_displacements,
        &routes.counts,
        &routes.displacements,
        routes.entries.len(),
        source_spatial_len,
        destination_spatial_len,
        extra_count,
        size_of::<T>(),
        communicator_size,
    )
    .map_err(kernel_error)?;

    let mut send_counts = filled_vec(communicator_size, 0 as Count, "payload send counts")?;
    let mut send_displacements =
        filled_vec(communicator_size, 0 as Count, "payload send displacements")?;
    let mut receive_counts = filled_vec(communicator_size, 0 as Count, "payload receive counts")?;
    let mut receive_displacements = filled_vec(
        communicator_size,
        0 as Count,
        "payload receive displacements",
    )?;
    spatial_remap_kernel::fill_scaled_payload_layout(
        request_receive_counts,
        request_receive_displacements,
        &routes.counts,
        &routes.displacements,
        extra_count,
        send_len,
        receive_len,
        &mut send_counts,
        &mut send_displacements,
        &mut receive_counts,
        &mut receive_displacements,
    )
    .map_err(kernel_error)?;
    Ok(PayloadLayout {
        send_counts,
        send_displacements,
        receive_counts,
        receive_displacements,
        send_len,
        receive_len,
    })
}

// SAFETY: `raw` must be a valid committed `MPI_Datatype` and `query` must
// initialize both `MPI_Aint` outputs when it returns `0`.
unsafe fn query_datatype_extent<const M: usize>(
    topology: &MpiTopology<M>,
    raw: mpi::ffi::MPI_Datatype,
    query: unsafe extern "C" fn(
        mpi::ffi::MPI_Datatype,
        *mut mpi::ffi::MPI_Aint,
        *mut mpi::ffi::MPI_Aint,
    ) -> std::os::raw::c_int,
) -> Result<(i128, i128), SpatialRemapError> {
    let (mut lb, mut extent) = (MaybeUninit::uninit(), MaybeUninit::uninit());
    // SAFETY: `raw` is valid and `query` writes both outputs on status 0; on error we abort.
    let status = unsafe { query(raw, lb.as_mut_ptr(), extent.as_mut_ptr()) };
    if status != 0 {
        topology.communicator().abort(status);
    }
    // SAFETY: `query` returned 0, so both output values are initialized.
    let (lb, extent) = unsafe { (lb.assume_init(), extent.assume_init()) };
    Ok((
        i128::try_from(lb).map_err(|_| SpatialRemapError::UnsupportedDatatype)?,
        i128::try_from(extent).map_err(|_| SpatialRemapError::UnsupportedDatatype)?,
    ))
}

fn duplicate_checked_datatype<T, const M: usize>(
    topology: &MpiTopology<M>,
) -> Result<UserDatatype, SpatialRemapError>
where
    T: Equivalence,
{
    let output = T::equivalent_datatype();
    // Convert even user datatypes to the standard borrowed handle first. Do
    // not call `output.dup()`: its associated return type is user-controlled.
    let borrowed = unsafe { DatatypeRef::from_raw(output.as_raw()) };
    let mut duplicated = MaybeUninit::uninit();
    // SAFETY: `borrowed` is valid for the duration of this call and the output
    // remains uninitialized unless MPI reports success. On failure, abort before
    // reading it, as MPI provides no recoverable initialized handle.
    let status = unsafe { mpi::ffi::MPI_Type_dup(borrowed.as_raw(), duplicated.as_mut_ptr()) };
    if status != 0 {
        topology.communicator().abort(status);
    }
    // SAFETY: MPI_Type_dup returned success, which initializes a valid owned
    // datatype handle. UserDatatype's standard Drop owns MPI_Type_free.
    let datatype = unsafe { UserDatatype::from_raw(duplicated.assume_init()) };

    // SAFETY: `datatype` is a valid duplicated datatype handle.
    let (_, extent) = unsafe {
        query_datatype_extent(topology, datatype.as_raw(), mpi::ffi::MPI_Type_get_extent)
    }?;
    // SAFETY: `datatype` is the same valid duplicated handle.
    let (true_lower_bound, true_extent) = unsafe {
        query_datatype_extent(
            topology,
            datatype.as_raw(),
            mpi::ffi::MPI_Type_get_true_extent,
        )
    }?;

    let rust_size =
        i128::try_from(size_of::<T>()).map_err(|_| SpatialRemapError::UnsupportedDatatype)?;
    let true_end = true_lower_bound
        .checked_add(true_extent)
        .ok_or(SpatialRemapError::UnsupportedDatatype)?;
    if rust_size <= 0
        || extent != rust_size
        || true_lower_bound < 0
        || true_extent < 0
        || true_end > rust_size
    {
        return Err(SpatialRemapError::UnsupportedDatatype);
    }
    Ok(datatype)
}

fn validate_views<T, const N: usize, const M: usize>(
    plan: &SpatialRemapPlan<T, N, M>,
    source: &crate::PencilArrayView<'_, T, N, M>,
    destination: &crate::PencilArrayViewMut<'_, T, N, M>,
) -> Result<(), SpatialRemapError>
where
    T: Equivalence + Copy,
{
    if source.extra_shape() != &plan.extra_shape
        || destination.extra_shape() != &plan.extra_shape
        || source.extra_shape() != destination.extra_shape()
    {
        return Err(SpatialRemapError::DifferentExtraShape);
    }
    if !source.pencil().same_layout(plan.source.as_ref())
        || !destination.pencil().same_layout(plan.destination.as_ref())
        || source.len() != plan.payload.send_len
        || destination.len() != plan.payload.receive_len
    {
        return Err(SpatialRemapError::LayoutMismatch);
    }
    Ok(())
}

fn prepared_count(value: Count) -> usize {
    usize::try_from(value).expect("prepared MPI count is nonnegative")
}

#[allow(clippy::too_many_arguments)]
fn transfer_payload<T: Copy, const PACK: bool>(
    extra_count: usize,
    local_len: usize,
    req_counts: &[Count],
    req_displs: &[Count],
    pay_displs: &[Count],
    offsets: &[usize],
    src: &[T],
    dst: &mut [T],
) {
    for peer in 0..req_counts.len() {
        let req_start = prepared_count(req_displs[peer]);
        let req_count = prepared_count(req_counts[peer]);
        if req_count == 0 {
            continue;
        }
        let pay_start = prepared_count(pay_displs[peer]);
        let offs = &offsets[req_start..req_start + req_count];
        for extra in 0..extra_count {
            let (local_off, pay_off) = (extra * local_len, pay_start + extra * req_count);
            if PACK {
                let s = &src[local_off..local_off + local_len];
                for (d, &o) in dst[pay_off..pay_off + req_count].iter_mut().zip(offs) {
                    *d = s[o];
                }
            } else {
                let d = &mut dst[local_off..local_off + local_len];
                for (&s, &o) in src[pay_off..pay_off + req_count].iter().zip(offs) {
                    d[o] = s;
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "tests/spatial_remap.rs"]
mod tests;
