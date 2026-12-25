use crate::format::{ReadTarget, try_vec_cap};
use crate::mpi_io::{
    MPI_LOCAL_BYTE_LIMIT_WHAT, agree_local, agree_prepared, build_layout, checked_local_byte_count,
    descriptor_agreement,
};
use crate::named_mpi::agree_name;
use crate::options::MpiIoOptions;
use crate::{FORMAT_VERSION, IO_NAMESPACE, IoElement, IoError, NamedIoError};
use mpi::{
    collective::{CommunicatorCollectives, SystemOperation},
    topology::CartesianCommunicator,
    traits::AsRaw,
};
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

fn header(
    comm: &CartesianCommunicator,
    operation: u64,
    count: usize,
) -> Result<(), CollectionIoError> {
    let fixed = [IO_NAMESPACE, operation, FORMAT_VERSION, count as u64, 1];
    crate::options::agree_values(comm, &fixed)?;
    if count == 0 {
        return Err(CollectionIoError::Empty);
    }
    Ok(())
}

use crate::mpi_protocol_kernel::GlobalPayloadKind as PayloadKind;

/// Checks the wire-order global element prefix and the writer-representation
/// global payload bytes of one collection payload.
///
/// The `[spatial..., extra..., count]` extents are folded in wire order as
/// `u64`, so a prefix that overflows is reported before a later zero extent can
/// hide it, and a zero reached first stays a legal empty payload.
///
/// `kind` selects which counts must fit `word_max`, the native `usize`: named
/// records keep every wire prefix and the final payload bytes within it,
/// anonymous writers keep the final element and byte counts within it, and
/// anonymous readers keep the `u64` global count and reject only a `u64`
/// overflow (local, rank and descriptor limits are checked by their owners).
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

fn prepare_metadata<'a, T: IoElement + 'a, const N: usize, const M: usize>(
    comm: &CartesianCommunicator,
    path: &Path,
    operation: u64,
    preflight: Option<PayloadKind>,
    count: usize,
    mut members: impl Iterator<Item = (&'a Pencil<N, M>, &'a ExtraShape, &'a [T])> + Clone,
) -> Result<Vec<usize>, CollectionIoError> {
    let all = members.clone();
    let (first, extra, data) = members.next().expect("nonempty collection");
    let bad = all
        .clone()
        .enumerate()
        .find(|(_, (p, e, d))| {
            comm.as_raw() != p.topology().communicator().as_raw()
                || !first.same_layout(p)
                || extra != *e
                || data.len() != d.len()
        })
        .map_or(u64::MAX, |(i, _)| i as u64);
    let mut first_bad = u64::MAX;
    comm.all_reduce_into(&bad, &mut first_bad, SystemOperation::min());
    if first_bad != u64::MAX {
        return Err(CollectionIoError::Incompatible {
            index: first_bad as usize,
        });
    }
    let dims = (|| {
        let combined = if preflight.is_some() {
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
    let dims = if preflight.is_some() {
        agree_prepared(comm, dims, "collection descriptor allocation")
    } else {
        agree_local(comm, dims, "collection descriptor allocation")
    }?;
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

fn prepare<T: IoElement, const N: usize, const M: usize>(
    comm: &CartesianCommunicator,
    path: &Path,
    operation: u64,
    preflight: Option<PayloadKind>,
    views: &[PencilArrayView<'_, T, N, M>],
) -> Result<PencilArray<T, N, M>, CollectionIoError> {
    let first = views.first().expect("nonempty collection");
    let dims = prepare_metadata(
        comm,
        path,
        operation,
        preflight,
        views.len(),
        views
            .iter()
            .map(|v| (v.pencil(), v.extra_shape(), v.as_slice())),
    )?;
    stage_collection(comm, first.len(), views.len(), T::WIDTH, |len, bytes| {
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(len)
            .map_err(|_| IoError::AllocationFailed { requested: bytes })?;
        #[cfg_attr(not(test), allow(clippy::unused_enumerate_index))]
        for (_index, view) in views.iter().enumerate() {
            #[cfg(test)]
            if STAGING_FAILURE.with(|failure| failure.get() == Some(_index)) {
                return Err(IoError::AllocationFailed { requested: bytes });
            }
            storage.extend_from_slice(view.as_slice());
        }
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
    let dims = prepare_metadata(
        comm,
        path,
        operation,
        preflight,
        views.len(),
        views
            .iter()
            .map(|v| (v.pencil(), v.extra_shape(), v.as_slice())),
    )?;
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
    /// Write one native combined `[spatial..., extra..., member]` MPI payload.
    ///
    /// Each rank's combined local payload is limited to 2147483647 bytes/rank
    /// (`combined_local_elements * scalar_width`; for `f64`, up to 268435455
    /// elements), not each member separately or the whole file. If any rank exceeds
    /// it, every rank returns `CollectionIoError::Io(IoError::SizeLimit { what: "MPI
    /// local byte count" })` before combined typed storage is allocated. Successful
    /// paths still allocate and copy the combined typed storage.
    ///
    /// All ranks in `comm` participate. Writers using the same file from different
    /// jobs or communicators must be externally serialized. A failed write is not
    /// rolled back, and this operation does not overwrite or resize an existing
    /// dataset.
    write write_mpi_collection => mpi_write(None, MPI_WRITE)
}
collection_wrapper! {
    /// Write a collection with explicit MPI-IO controls. Applies the same
    /// combined-payload MPI local byte limit as [`write_mpi_collection`].
    ///
    /// Writers using the same file from different jobs or communicators must be
    /// externally serialized. A failed write is not rolled back, and this
    /// operation does not overwrite or resize an existing dataset.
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
    /// Read a combined MPI collection into its member destinations.
    /// One combined byte-staging payload is reserved and read once; members are
    /// decoded directly from it only after native cleanup and collective success,
    /// so a returned error leaves every destination unchanged. The same
    /// combined-payload 2147483647 bytes/rank limit as [`write_mpi_collection`]
    /// applies before staging.
    ///
    /// All ranks in `comm` participate; the file is not overwritten or resized.
    read read_mpi_collection => mpi_read(None, MPI_READ)
}
collection_wrapper! {
    /// Read a collection with explicit MPI-IO controls. Applies the same
    /// combined-payload MPI local byte limit and one-payload direct decode as
    /// [`read_mpi_collection`].
    ///
    /// All ranks in `comm` participate; the file is not overwritten or resized.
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
    /// Write a named combined MPI collection. Applies the same combined-payload MPI
    /// local byte limit as [`write_mpi_collection`] to each named record, not the
    /// whole container.
    ///
    /// Writers using the same file from different jobs or communicators must be
    /// externally serialized. A failed write is not rolled back, and this
    /// operation does not overwrite or resize an existing named dataset.
    named_write write_mpi_named_collection, o: &MpiIoOptions => named_write_collection(o, MPI_NAMED_WRITE_OPTIONS, false)
}
collection_wrapper! {
    /// Append a named combined MPI collection. Applies the same combined-payload MPI
    /// local byte limit as [`write_mpi_collection`] to the appended record.
    ///
    /// Writers using the same file from different jobs or communicators must be
    /// externally serialized. Append is not rolled back and does not overwrite or
    /// resize an existing named dataset.
    named_write append_mpi_named_collection, o: &MpiIoOptions => named_write_collection(o, MPI_NAMED_APPEND_OPTIONS, true)
}
collection_wrapper! {
    /// Read a named combined MPI collection atomically into member destinations.
    /// Applies the same combined-payload MPI local byte limit and direct decode
    /// after cleanup as [`read_mpi_collection`]; a rejected read leaves all
    /// destinations unchanged.
    ///
    /// The file is not overwritten or resized.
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
    /// Write one combined parallel HDF5 collection.
    ///
    /// Writers using the same file from different jobs or communicators must be
    /// externally serialized. A failed write is not rolled back, and this
    /// operation does not overwrite or resize an existing dataset.
    write write_hdf5_collection => hdf5_write(HDF5_WRITE, None)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Write a combined HDF5 collection with explicit controls.
    ///
    /// Writers using the same file from different jobs or communicators must be
    /// externally serialized. A failed write is not rolled back, and this
    /// operation does not overwrite or resize an existing dataset.
    write write_hdf5_collection_with_options, o: &crate::hdf5_options::Hdf5WriteOptions => hdf5_write(HDF5_WRITE_OPTIONS, Some(o))
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Read one combined parallel HDF5 collection into its member destinations.
    /// One combined byte-staging payload is reserved and read once; members are
    /// decoded directly from it only after native cleanup and collective success,
    /// so a returned error leaves every destination unchanged. The file is not
    /// overwritten or resized.
    read read_hdf5_collection => hdf5_read(HDF5_READ, None)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Read a combined HDF5 collection with explicit controls; members are decoded
    /// directly from one byte-staging payload after native cleanup, so a returned
    /// error leaves every destination unchanged.
    ///
    /// The file is not overwritten or resized.
    read read_hdf5_collection_with_options, o: &crate::hdf5_options::Hdf5ReadOptions => hdf5_read(HDF5_READ_OPTIONS, Some(o))
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Write a named combined HDF5 collection.
    ///
    /// Writers using the same file from different jobs or communicators must be
    /// externally serialized. A failed write is not rolled back, and this
    /// operation does not overwrite or resize an existing named dataset.
    named_write write_hdf5_named_collection, o: &crate::hdf5_options::Hdf5WriteOptions => hdf5_named_write(HDF5_NAMED_WRITE_OPTIONS, o, false)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Append a named combined HDF5 collection.
    ///
    /// Writers using the same file from different jobs or communicators must be
    /// externally serialized. Append is not rolled back and does not overwrite or
    /// resize an existing named dataset.
    named_write append_hdf5_named_collection, o: &crate::hdf5_options::Hdf5WriteOptions => hdf5_named_write(HDF5_NAMED_APPEND_OPTIONS, o, true)
}
collection_wrapper! {
    #[cfg(feature = "parallel-hdf5")]
    /// Read a named combined HDF5 collection atomically into member destinations,
    /// decoding directly from one byte-staging payload after native cleanup.
    ///
    /// The file is not overwritten or resized.
    named_read read_hdf5_named_collection, o: &crate::hdf5_options::Hdf5ReadOptions => hdf5_named_read
}

#[cfg(test)]
mod tests;
