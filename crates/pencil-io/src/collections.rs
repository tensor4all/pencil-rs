use crate::format::{ReadTarget, try_vec_cap};
use crate::mpi_io::{
    MPI_LOCAL_BYTE_LIMIT_WHAT, agree_local, agree_prepared, agreement_all_reduce, build_layout,
    checked_local_byte_count, descriptor_agreement,
};
use crate::mpi_protocol_kernel::{
    MemberCompatibility, collection_fixed_header, collection_is_empty, first_incompatible,
    incompatible_index, member_compatible,
};
use crate::named_mpi::agree_name;
use crate::options::MpiIoOptions;
use crate::{IoElement, IoError, NamedIoError};
use mpi::{collective::SystemOperation, topology::CartesianCommunicator, traits::AsRaw};
use pencil_array::{ExtraShape, Pencil, PencilArray, PencilArrayView, PencilArrayViewMut};
use std::path::Path;

#[cfg(test)]
thread_local! {
    pub(crate) static STAGING_FAILURE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Test-only injection of the first combined byte-staging reservation.
    pub(crate) static STAGING_ALLOCATION_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static STAGING_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const MPI_WRITE: u64 = 61;
const MPI_READ: u64 = 62;
#[cfg(feature = "parallel-hdf5")]
const HDF5_WRITE: u64 = 63;
#[cfg(feature = "parallel-hdf5")]
const HDF5_READ: u64 = 64;
const MPI_WRITE_OPTIONS: u64 = 0x301;
const MPI_READ_OPTIONS: u64 = 0x302;
#[cfg(feature = "parallel-hdf5")]
const HDF5_WRITE_OPTIONS: u64 = 0x303;
#[cfg(feature = "parallel-hdf5")]
const HDF5_READ_OPTIONS: u64 = 0x304;
const MPI_NAMED_WRITE_OPTIONS: u64 = 0x305;
const MPI_NAMED_APPEND_OPTIONS: u64 = 0x306;
const MPI_NAMED_READ_OPTIONS: u64 = 0x307;
#[cfg(feature = "parallel-hdf5")]
const HDF5_NAMED_WRITE_OPTIONS: u64 = 0x308;
#[cfg(feature = "parallel-hdf5")]
const HDF5_NAMED_APPEND_OPTIONS: u64 = 0x309;
#[cfg(feature = "parallel-hdf5")]
const HDF5_NAMED_READ_OPTIONS: u64 = 0x30a;

/// Collection validation and payload errors. Failed writes are not transactions.
#[non_exhaustive]
#[derive(Debug, Clone, thiserror::Error)]
pub enum CollectionIoError {
    /// No collection members were supplied.
    #[error("collection is empty")]
    Empty,
    /// A member has incompatible metadata or topology.
    #[error("collection member {index} has incompatible metadata")]
    Incompatible {
        /// Index of the first incompatible member.
        index: usize,
    },
    /// A combined collection I/O operation failed.
    #[error("collection I/O: {0}")]
    Io(#[from] IoError),
    /// A named collection I/O operation failed.
    #[error("named collection I/O: {0}")]
    Named(#[from] NamedIoError),
}

pub(crate) fn header(
    comm: &CartesianCommunicator,
    operation: u64,
    count: usize,
) -> Result<(), CollectionIoError> {
    let fixed = collection_fixed_header(operation, count);
    crate::options::agree_values(comm, &fixed)?;
    if collection_is_empty(count) {
        return Err(CollectionIoError::Empty);
    }
    Ok(())
}

pub(crate) use crate::mpi_protocol_kernel::GlobalPayloadKind as PayloadKind;

/// Checks wire-order `[spatial..., extra..., count]` `u64` prefix products (so
/// mid-way overflow wins over trailing zeros while a zero reached first stays
/// empty) and `kind`'s `word_max` (`usize::MAX`) prefix/byte limits.
fn check_mpi_global_payload(
    kind: PayloadKind,
    global: &[usize],
    combined_extra: &[usize],
    width: usize,
    word_max: u64,
) -> Result<(), IoError> {
    crate::mpi_protocol_kernel::check_mpi_global_payload(
        kind,
        global,
        combined_extra,
        width,
        word_max,
    )
    .map_err(crate::mpi_io::protocol_size_limit)
}

/// Member `index`'s local comparison with member zero.
struct MemberFlags<F>(F);

impl<F: Fn(usize) -> bool> MemberCompatibility for MemberFlags<F> {
    fn compatible(&self, index: usize) -> bool {
        (self.0)(index)
    }
}

pub(crate) fn prepare_metadata<'a, T: IoElement + 'a, const N: usize, const M: usize>(
    comm: &CartesianCommunicator,
    path: &Path,
    operation: u64,
    preflight: Option<PayloadKind>,
    count: usize,
    member: impl Fn(usize) -> (&'a Pencil<N, M>, &'a ExtraShape, &'a [T]),
) -> Result<Vec<usize>, CollectionIoError> {
    let (first, extra, data) = member(0);
    let bad = first_incompatible(
        &MemberFlags(|index| {
            let (p, e, d) = member(index);
            member_compatible(
                comm.as_raw() == p.topology().communicator().as_raw(),
                first.same_layout(p),
                extra.dimensions(),
                e.dimensions(),
                data.len(),
                d.len(),
            )
        }),
        count,
    );
    let mut first_bad = u64::MAX;
    agreement_all_reduce(
        comm,
        std::slice::from_ref(&bad),
        std::slice::from_mut(&mut first_bad),
        SystemOperation::min(),
    );
    if let Some(index) = incompatible_index(first_bad) {
        return Err(CollectionIoError::Incompatible { index });
    }
    let has_preflight = preflight.is_some();
    let dims = (|| {
        let combined = if has_preflight {
            let combined = data.len().checked_mul(count).ok_or(IoError::SizeLimit {
                what: MPI_LOCAL_BYTE_LIMIT_WHAT,
            })?;
            checked_local_byte_count(combined, T::WIDTH)?;
            combined
        } else {
            0
        };
        let n = extra
            .dimensions()
            .len()
            .checked_add(1)
            .ok_or(IoError::SizeLimit {
                what: "collection rank",
            })?;
        if n + N > crate::MAX_PROTOCOL_RANK {
            return Err(IoError::SizeLimit {
                what: "collection rank",
            });
        }
        let mut dims = try_vec_cap(n)?;
        dims.extend_from_slice(extra.dimensions());
        dims.push(count);
        if let Some(kind) = preflight {
            build_layout(
                first.global_shape(),
                &dims,
                &first.local_shape_logical(),
                first.local_ranges(),
                combined,
                T::WIDTH,
            )?;
            // Match the anonymous reader: fold the wire-order
            // [spatial..., extra..., count] extents in u64 so a prefix that
            // overflows is rejected before the file is opened. The trailing
            // global byte count keeps the header writer's representation.
            check_mpi_global_payload(
                kind,
                first.global_shape(),
                &dims,
                T::WIDTH,
                usize::MAX as u64,
            )?;
        }
        Ok::<_, IoError>(dims)
    })();
    let dims = if has_preflight {
        agree_prepared(comm, dims, "collection descriptor allocation")?
    } else {
        agree_local(comm, dims, "collection descriptor allocation")?
    };
    descriptor_agreement(comm, path, operation, first, &dims, T::CODE, T::WIDTH)?;
    crate::options::agree_decomposition(first)?;
    Ok(dims)
}

fn stage_collection<T>(
    comm: &CartesianCommunicator,
    member_len: usize,
    count: usize,
    width: usize,
    alloc: impl FnOnce(usize, usize) -> Result<T, IoError>,
) -> Result<T, CollectionIoError> {
    #[cfg(test)]
    STAGING_CALLS.with(|calls| calls.set(calls.get() + 1));
    let staged = (|| {
        let len = member_len.checked_mul(count).ok_or(IoError::SizeLimit {
            what: "collection storage",
        })?;
        let bytes = len.checked_mul(width).ok_or(IoError::SizeLimit {
            what: "collection storage",
        })?;
        alloc(len, bytes)
    })();
    Ok(agree_local(comm, staged, "collection staging allocation")?)
}

impl<T, const N: usize, const M: usize> crate::index_decode_kernel::MemberSlices<T>
    for &[PencilArrayView<'_, T, N, M>]
{
    fn member(&self, index: usize) -> &[T] {
        self[index].as_slice()
    }
}

fn prepare<T: IoElement, const N: usize, const M: usize>(
    comm: &CartesianCommunicator,
    path: &Path,
    operation: u64,
    preflight: Option<PayloadKind>,
    views: &[PencilArrayView<'_, T, N, M>],
) -> Result<PencilArray<T, N, M>, CollectionIoError> {
    let first = views.first().expect("nonempty collection");
    let dims = prepare_metadata(comm, path, operation, preflight, views.len(), |i| {
        (
            views[i].pencil(),
            views[i].extra_shape(),
            views[i].as_slice(),
        )
    })?;
    stage_collection(comm, first.len(), views.len(), T::WIDTH, |len, bytes| {
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(len)
            .map_err(|_| IoError::AllocationFailed { requested: bytes })?;
        #[cfg(test)]
        if STAGING_FAILURE.with(|failure| failure.get().is_some_and(|index| index < views.len())) {
            return Err(IoError::AllocationFailed { requested: bytes });
        }
        crate::index_decode_kernel::concat_members(&views, views.len(), &mut storage);
        let extra =
            ExtraShape::new(dims).map_err(|_| IoError::InvalidInput("collection extra shape"))?;
        let pencil = Pencil::new_permuted(
            first.pencil().topology().clone(),
            *first.pencil().global_shape(),
            std::array::from_fn(|i| first.pencil().decomposition()[i].index()),
            first.pencil().permutation().clone(),
        )
        .map_err(|_| IoError::InvalidInput("collection pencil"))?;
        PencilArray::from_vec(pencil, extra, storage)
            .map_err(|_| IoError::InvalidInput("collection storage"))
    })
}

/// Prepares collection read metadata and reserves one combined byte-staging
/// buffer before any destination is touched.
fn prepare_read<'a, 'b, T: IoElement, const N: usize, const M: usize>(
    comm: &CartesianCommunicator,
    path: &Path,
    operation: u64,
    preflight: Option<PayloadKind>,
    views: &'b mut [PencilArrayViewMut<'a, T, N, M>],
) -> Result<ReadTarget<'a, 'b, T, N, M>, CollectionIoError> {
    let dims = prepare_metadata(comm, path, operation, preflight, views.len(), |i| {
        (
            views[i].pencil(),
            views[i].extra_shape(),
            views[i].as_slice(),
        )
    })?;
    let first_len = views.first().expect("nonempty collection").len();
    let (len, staging) = stage_collection(comm, first_len, views.len(), T::WIDTH, |len, bytes| {
        #[cfg(test)]
        if STAGING_ALLOCATION_FAILURE.with(std::cell::Cell::get)
            || STAGING_FAILURE.with(|failure| failure.get().is_some())
        {
            return Err(IoError::AllocationFailed { requested: bytes });
        }
        Ok((len, try_vec_cap(bytes)?))
    })?;
    Ok(ReadTarget::collection(views, dims, len, staging))
}

macro_rules! collection_wrapper {
    ($(#[$meta:meta])* write $fn_name:ident $(, $opt:ident : $opt_ty:ty)? => $call:ident($($arg:expr),+)) => {
        $(#[$meta])*
        pub fn $fn_name<P: AsRef<Path>, T: IoElement, const N: usize, const M: usize>(
            path: P,
            comm: &CartesianCommunicator,
            views: &[PencilArrayView<'_, T, N, M>],
            $($opt: $opt_ty,)?
        ) -> Result<(), CollectionIoError> {
            $call(path, comm, views, $($arg),+)
        }
    };
    ($(#[$meta:meta])* read $fn_name:ident $(, $opt:ident : $opt_ty:ty)? => $call:ident($($arg:expr),+)) => {
        $(#[$meta])*
        pub fn $fn_name<P: AsRef<Path>, T: IoElement, const N: usize, const M: usize>(
            path: P,
            comm: &CartesianCommunicator,
            views: &mut [PencilArrayViewMut<'_, T, N, M>],
            $($opt: $opt_ty,)?
        ) -> Result<(), CollectionIoError> {
            $call(path, comm, views, $($arg),+)
        }
    };
    ($(#[$meta:meta])* named_write $fn_name:ident, $opt:ident : $opt_ty:ty => $call:ident($($arg:expr),+)) => {
        $(#[$meta])*
        pub fn $fn_name<P: AsRef<Path>, S: AsRef<str>, T: IoElement, const N: usize, const M: usize>(
            path: P,
            name: S,
            comm: &CartesianCommunicator,
            views: &[PencilArrayView<'_, T, N, M>],
            $opt: $opt_ty,
        ) -> Result<(), CollectionIoError> {
            $call(path, name, comm, views, $($arg),+)
        }
    };
    ($(#[$meta:meta])* named_read $fn_name:ident, $opt:ident : $opt_ty:ty => $call:ident) => {
        $(#[$meta])*
        pub fn $fn_name<P: AsRef<Path>, S: AsRef<str>, T: IoElement, const N: usize, const M: usize>(
            path: P,
            name: S,
            comm: &CartesianCommunicator,
            views: &mut [PencilArrayViewMut<'_, T, N, M>],
            $opt: $opt_ty,
        ) -> Result<(), CollectionIoError> {
            $call(path, name, comm, views, $opt)
        }
    };
}

fn mpi_write<P: AsRef<Path>, T: IoElement, const N: usize, const M: usize>(
    path: P,
    comm: &CartesianCommunicator,
    views: &[PencilArrayView<'_, T, N, M>],
    options: Option<&MpiIoOptions>,
    operation: u64,
) -> Result<(), CollectionIoError> {
    header(comm, operation, views.len())?;
    let path = path.as_ref();
    let array = prepare(comm, path, operation, Some(PayloadKind::Write), views)?;
    crate::mpi_io::write_mpi_target(path, array.view(), options)?;
    Ok(())
}

collection_wrapper! {
    /// Writes one combined `[spatial..., extra..., member]` MPI payload (all
    /// ranks participate; same-file writers require external serialization; no
    /// rollback, overwrite, or resize). Applies the [crate-level 2147483647
    /// bytes/rank MPI local payload limit](crate#collective-io-mpi) to the
    /// combined local payload before allocating combined typed storage.
    write write_mpi_collection => mpi_write(None, MPI_WRITE)
}
collection_wrapper! {
    /// [`write_mpi_collection`] with explicit `MpiIoOptions`.
    write write_mpi_collection_with_options, options: &MpiIoOptions => mpi_write(Some(options), MPI_WRITE_OPTIONS)
}

fn mpi_read<P: AsRef<Path>, T: IoElement, const N: usize, const M: usize>(
    path: P,
    comm: &CartesianCommunicator,
    views: &mut [PencilArrayViewMut<'_, T, N, M>],
    options: Option<&MpiIoOptions>,
    operation: u64,
) -> Result<(), CollectionIoError> {
    header(comm, operation, views.len())?;
    let path = path.as_ref();
    let target = prepare_read(comm, path, operation, Some(PayloadKind::Read), views)?;
    crate::mpi_io::read_mpi_target(path, target, options)?;
    Ok(())
}

collection_wrapper! {
    /// Reads a combined MPI collection into `views` via one byte-staging payload,
    /// decoding only after native cleanup and collective success (leaving every
    /// destination unchanged on error; [`write_mpi_collection`]'s combined local
    /// payload limit applies before staging, and the file is never modified).
    read read_mpi_collection => mpi_read(None, MPI_READ)
}
collection_wrapper! {
    /// [`read_mpi_collection`] with explicit `MpiIoOptions`.
    read read_mpi_collection_with_options, options: &MpiIoOptions => mpi_read(Some(options), MPI_READ_OPTIONS)
}

fn named_prelude(
    comm: &CartesianCommunicator,
    operation: u64,
    count: usize,
    name: &str,
) -> Result<(), CollectionIoError> {
    header(comm, operation, count)?;
    agree_name(comm, name)?;
    Ok(())
}

fn named_header(
    comm: &CartesianCommunicator,
    operation: u64,
    count: usize,
    name: &str,
    options: &MpiIoOptions,
) -> Result<(), CollectionIoError> {
    named_prelude(comm, operation, count, name)?;
    crate::options::agree_options(comm, options, &[])?;
    Ok(())
}

fn named_write_collection<
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
    const N: usize,
    const M: usize,
>(
    path: P,
    name: S,
    comm: &CartesianCommunicator,
    views: &[PencilArrayView<'_, T, N, M>],
    o: &MpiIoOptions,
    operation: u64,
    append: bool,
) -> Result<(), CollectionIoError> {
    let name = name.as_ref();
    named_header(comm, operation, views.len(), name, o)?;
    let path = path.as_ref();
    let a = prepare(comm, path, operation, Some(PayloadKind::Named), views)?;
    crate::named_mpi::write_named_target(path, name, a.view(), append, o)?;
    Ok(())
}

fn named_read_collection<
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
    const N: usize,
    const M: usize,
>(
    path: P,
    name: S,
    comm: &CartesianCommunicator,
    views: &mut [PencilArrayViewMut<'_, T, N, M>],
    o: &MpiIoOptions,
) -> Result<(), CollectionIoError> {
    let name = name.as_ref();
    named_header(comm, MPI_NAMED_READ_OPTIONS, views.len(), name, o)?;
    let path = path.as_ref();
    let target = prepare_read(
        comm,
        path,
        MPI_NAMED_READ_OPTIONS,
        Some(PayloadKind::Named),
        views,
    )?;
    crate::named_mpi::read_named_target(path, name, target, Some(o))?;
    Ok(())
}

collection_wrapper! {
    /// Writes a named combined MPI collection under [`write_mpi_collection`]'s
    /// per-record combined payload limit, external-serialization, and no-rollback/no-overwrite rules.
    named_write write_mpi_named_collection, o: &MpiIoOptions => named_write_collection(o, MPI_NAMED_WRITE_OPTIONS, false)
}
collection_wrapper! {
    /// Appends a named combined MPI collection under [`write_mpi_named_collection`]'s rules.
    named_write append_mpi_named_collection, o: &MpiIoOptions => named_write_collection(o, MPI_NAMED_APPEND_OPTIONS, true)
}
collection_wrapper! {
    /// Reads a named combined MPI collection atomically under [`read_mpi_collection`]'s rules.
    named_read read_mpi_named_collection, o: &MpiIoOptions => named_read_collection
}

#[cfg(feature = "parallel-hdf5")]
fn hdf5_descriptor_settings(
    settings: Option<crate::hdf5_io::Hdf5Settings<'_>>,
) -> crate::hdf5_io::Hdf5Settings<'_> {
    crate::hdf5_io::Hdf5Settings {
        agreement: crate::hdf5_io::Agreement::Descriptor,
        ..settings.unwrap_or_default()
    }
}

#[cfg(feature = "parallel-hdf5")]
fn hdf5_named_prelude<'a, const N: usize>(
    comm: &CartesianCommunicator,
    operation: u64,
    count: usize,
    extra_len: usize,
    name: &str,
    settings: crate::hdf5_io::Hdf5Settings<'a>,
    width: usize,
) -> Result<crate::hdf5_io::Hdf5Settings<'a>, CollectionIoError> {
    named_prelude(comm, operation, count, name)?;
    crate::hdf5_io::validate_controls(comm, settings, N + extra_len + 1, width)?;
    Ok(crate::hdf5_io::Hdf5Settings {
        agreement: crate::hdf5_io::Agreement::DescriptorAndOptions,
        ..settings
    })
}

#[cfg(feature = "parallel-hdf5")]
fn hdf5_write<P: AsRef<Path>, T: IoElement, const N: usize, const M: usize>(
    path: P,
    comm: &CartesianCommunicator,
    views: &[PencilArrayView<'_, T, N, M>],
    operation: u64,
    settings: Option<&crate::hdf5_options::Hdf5WriteOptions>,
) -> Result<(), CollectionIoError> {
    header(comm, operation, views.len())?;
    let path = path.as_ref();
    let a = prepare(comm, path, operation, None, views)?;
    crate::hdf5_io::write_hdf5_target(
        path,
        a.view(),
        hdf5_descriptor_settings(settings.map(|o| o.settings())),
    )?;
    Ok(())
}

#[cfg(feature = "parallel-hdf5")]
fn hdf5_read<P: AsRef<Path>, T: IoElement, const N: usize, const M: usize>(
    path: P,
    comm: &CartesianCommunicator,
    views: &mut [PencilArrayViewMut<'_, T, N, M>],
    operation: u64,
    settings: Option<&crate::hdf5_options::Hdf5ReadOptions>,
) -> Result<(), CollectionIoError> {
    header(comm, operation, views.len())?;
    let path = path.as_ref();
    let target = prepare_read(comm, path, operation, None, views)?;
    crate::hdf5_io::read_hdf5_target(
        path,
        target,
        hdf5_descriptor_settings(settings.map(|o| o.settings())),
    )?;
    Ok(())
}

#[cfg(feature = "parallel-hdf5")]
fn hdf5_named_read<P: AsRef<Path>, S: AsRef<str>, T: IoElement, const N: usize, const M: usize>(
    path: P,
    name: S,
    comm: &CartesianCommunicator,
    views: &mut [PencilArrayViewMut<'_, T, N, M>],
    o: &crate::hdf5_options::Hdf5ReadOptions,
) -> Result<(), CollectionIoError> {
    let name = name.as_ref();
    let extra_len = views
        .first()
        .map_or(0, |v| v.extra_shape().dimensions().len());
    let settings = hdf5_named_prelude::<N>(
        comm,
        HDF5_NAMED_READ_OPTIONS,
        views.len(),
        extra_len,
        name,
        o.settings(),
        T::WIDTH,
    )?;
    let path = path.as_ref();
    let target = prepare_read(comm, path, HDF5_NAMED_READ_OPTIONS, None, views)?;
    crate::hdf5_io::read_named_with_options(path, name, target, settings, 73)?;
    Ok(())
}

#[cfg(feature = "parallel-hdf5")]
fn hdf5_named_write<P: AsRef<Path>, S: AsRef<str>, T: IoElement, const N: usize, const M: usize>(
    path: P,
    name: S,
    comm: &CartesianCommunicator,
    views: &[PencilArrayView<'_, T, N, M>],
    operation: u64,
    o: &crate::hdf5_options::Hdf5WriteOptions,
    append: bool,
) -> Result<(), CollectionIoError> {
    let name = name.as_ref();
    let extra_len = views
        .first()
        .map_or(0, |v| v.extra_shape().dimensions().len());
    let settings = hdf5_named_prelude::<N>(
        comm,
        operation,
        views.len(),
        extra_len,
        name,
        o.settings(),
        T::WIDTH,
    )?;
    let path = path.as_ref();
    let a = prepare(comm, path, operation, None, views)?;
    if append {
        crate::hdf5_io::append_hdf5_named_with_options_inner(path, name, a.view(), settings)?;
    } else {
        crate::hdf5_io::write_hdf5_named_with_options_inner(path, name, a.view(), settings)?;
    }
    Ok(())
}

collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Writes one combined parallel HDF5 collection (external writer serialization required; no rollback, overwrite, or resize).
    write write_hdf5_collection => hdf5_write(HDF5_WRITE, None)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// [`write_hdf5_collection`] with explicit `Hdf5WriteOptions`.
    write write_hdf5_collection_with_options, o: &crate::hdf5_options::Hdf5WriteOptions => hdf5_write(HDF5_WRITE_OPTIONS, Some(o))
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Reads one combined parallel HDF5 collection via one byte-staging payload,
    /// decoding only after cleanup and collective success (all destinations unchanged on error).
    read read_hdf5_collection => hdf5_read(HDF5_READ, None)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// [`read_hdf5_collection`] with explicit `Hdf5ReadOptions`.
    read read_hdf5_collection_with_options, o: &crate::hdf5_options::Hdf5ReadOptions => hdf5_read(HDF5_READ_OPTIONS, Some(o))
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Writes a named combined HDF5 collection under [`write_hdf5_collection`]'s rules.
    named_write write_hdf5_named_collection, o: &crate::hdf5_options::Hdf5WriteOptions => hdf5_named_write(HDF5_NAMED_WRITE_OPTIONS, o, false)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Appends a named combined HDF5 collection under [`write_hdf5_collection`]'s rules.
    named_write append_hdf5_named_collection, o: &crate::hdf5_options::Hdf5WriteOptions => hdf5_named_write(HDF5_NAMED_APPEND_OPTIONS, o, true)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Reads a named combined HDF5 collection atomically under [`read_hdf5_collection`]'s rules.
    named_read read_hdf5_named_collection, o: &crate::hdf5_options::Hdf5ReadOptions => hdf5_named_read
}

#[cfg(test)]
mod tests;
