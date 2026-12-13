use std::ffi::{CStr, CString};
use std::ops::Range;
use std::path::Path;

use hdf5_metno_sys::h5::hsize_t;
use mpi::collective::CommunicatorCollectives;
use mpi::raw::AsRaw;
use mpi::topology::Communicator;
use pencil_array::{PencilArrayView, PencilArrayViewMut};

#[cfg(test)]
use crate::INCOMPLETE_MARKER;
use crate::catalog::{DatasetInfo, ScalarType};
use crate::ffi;
use crate::ffi::hdf5 as native;
use crate::format::{IoElement, ReadTarget, pack_view};
use crate::hdf5_schema::{
    ATTR_COMMIT, Attribute, Metadata, MetadataIssue, ShapeMetadata, ShapeRule,
    combined_rank_in_range, metadata_acceptance, rank_in_range,
};
use crate::mpi_io::{
    CommGuard, abort_unrecoverable, aggregate_cleanup_result, agree_phase, close_agreed,
    collective_state, descriptor_agreement, duplicate_comm, first_error2, try_u64_values,
};
use crate::{
    COMMIT_MARKER, IoError, MAX_NAME, MAX_PROTOCOL_RANK, NamedIoError, OP_APPEND_HDF5_NAMED,
    OP_READ_HDF5, OP_READ_HDF5_NAMED, OP_WRITE_HDF5, OP_WRITE_HDF5_NAMED, valid_name_bytes,
};

mod session;
#[cfg(test)]
pub(crate) use session::native_contracts as test_session_native_contracts;
pub use session::{Hdf5FileSession, Hdf5SessionError};

const OP_OPTIONS_WRITE_HDF5: u64 = 13;
const OP_OPTIONS_READ_HDF5: u64 = 14;

/// Stores one acquired attribute handle and turns a failed acquisition into the
/// single attribute cleanup path.
///
/// Every attribute handle goes through this one store-and-fail sequence, so the
/// handles closed on failure, the agreement count and the cleanup order cannot
/// drift between the five attribute call sites.
macro_rules! acquire {
    ($comm:expr, $handles:expr, $field:ident, $call:expr, $phase:expr) => {{
        let (slot, error) = local_handle_phase($comm, $call, $phase);
        $handles.$field = slot;
        match error {
            Some(error) => return Err(attr_error($comm, &mut $handles, error)),
            None => $handles.$field.expect("agreed attribute handle"),
        }
    }};
}

/// Which agreements a caller already completed before entering a HDF5 path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Agreement {
    /// The caller agreed neither the descriptor nor the control rules.
    Fresh,
    /// The caller agreed the descriptor (including the path and name) only.
    Descriptor,
    /// The caller agreed the descriptor and the control rules.
    DescriptorAndOptions,
}

impl Agreement {
    fn descriptor_agreed(self) -> bool {
        self != Self::Fresh
    }

    fn options_agreed(self) -> bool {
        self == Self::DescriptorAndOptions
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Hdf5Settings<'a> {
    pub collective: bool,
    pub chunks: Option<&'a [usize]>,
    pub hints: &'a [(String, String)],
    pub explicit: bool,
    pub agreement: Agreement,
    pub shuffle: bool,
    pub deflate: Option<u8>,
}

impl Default for Hdf5Settings<'_> {
    fn default() -> Self {
        Self {
            collective: true,
            chunks: None,
            hints: &[],
            explicit: false,
            agreement: Agreement::Fresh,
            shuffle: false,
            deflate: None,
        }
    }
}

fn named_link<C: CommunicatorCollectives>(comm: &C, name: &str) -> Result<CString, NamedIoError> {
    crate::named_mpi::agree_name(comm, name)?;
    named_link_component(comm, name)
}

/// Builds the hex link after the caller agreed the name. The small allocation
/// is still agreed collectively so a local failure cannot desynchronize ranks.
fn named_link_component<C: CommunicatorCollectives>(
    comm: &C,
    name: &str,
) -> Result<CString, NamedIoError> {
    if !valid_name_bytes(name.as_bytes()) {
        return Err(NamedIoError::InvalidName);
    }
    let hex_len = name
        .len()
        .checked_mul(2)
        .and_then(|len| len.checked_add(1))
        .ok_or(NamedIoError::Io(IoError::SizeLimit {
            what: "named descriptor",
        }))?;
    let mut hex = Vec::new();
    let reserve = hex.try_reserve_exact(hex_len);
    if let Err(agreement) = agree_phase(comm, reserve.is_ok(), "named link allocation") {
        return Err(NamedIoError::Io(if reserve.is_err() {
            IoError::AllocationFailed { requested: hex_len }
        } else {
            agreement
        }));
    }
    for byte in name.bytes() {
        hex.push(b"0123456789abcdef"[(byte >> 4) as usize]);
        hex.push(b"0123456789abcdef"[(byte & 15) as usize]);
    }
    hex.push(0);
    CString::from_vec_with_nul(hex).map_err(|_| NamedIoError::InvalidName)
}

#[allow(clippy::too_many_arguments)]
fn named_dataset_link<const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    path: &Path,
    operation: u64,
    pencil: &pencil_array::Pencil<N, M>,
    extra: &[usize],
    type_code: u64,
    width: usize,
    name: &str,
    settings: Hdf5Settings<'_>,
) -> Result<CString, NamedIoError> {
    if !settings.agreement.descriptor_agreed() {
        descriptor_agreement(
            comm,
            path,
            operation,
            pencil.global_shape(),
            extra,
            pencil.topology().process_grid(),
            pencil.decomposition(),
            pencil.permutation().axes(),
            type_code,
            width,
        )
        .map_err(NamedIoError::Io)?;
        if settings.explicit {
            crate::options::agree_decomposition(pencil).map_err(NamedIoError::Io)?;
        }
    }
    if settings.explicit {
        agree_named_options(comm, settings, N + extra.len(), width).map_err(NamedIoError::Io)?;
    }
    if settings.agreement.descriptor_agreed() {
        named_link_component(comm, name)
    } else {
        named_link(comm, name)
    }
}

const GROUP_NAME: &[u8] = b"/pencil_io_v4\0";
const DATASET_NAME: &[u8] = b"data\0";
const NAMED_GROUP: &[u8] = b"/pencil_io_named_v4\0";
const NAME_ATTR: &[u8] = b"pencil_io_original_name\0";

/// Writes one view collectively with the optional parallel HDF5 backend.
///
/// The dataset is `/pencil_io_v4/data`. Its native HDF5 C-order dimensions
/// reverse the logical `[spatial..., extra...]` axes once, so the payload stays
/// logical column-major with the first spatial axis fastest while the shape
/// attributes keep logical order. Its HDF5 datatype is explicit little-endian;
/// complex values use a packed compound with fields `r` and `i`.
///
/// The call is collective and must not overlap another operation on the
/// topology communicator.
pub fn write_hdf5<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    write_hdf5_inner(
        path,
        view,
        false,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        false,
        None,
        OP_WRITE_HDF5,
        Hdf5Settings::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_hdf5_inner_options<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    write_hdf5_inner(
        path,
        view,
        false,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        false,
        None,
        OP_OPTIONS_WRITE_HDF5,
        settings,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_hdf5_inner<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
    inject_post_cleanup_failure: bool,
    group_name: &CStr,
    dataset_name: &CStr,
    update: bool,
    original_name: Option<&[u8]>,
    operation: u64,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    let comm = view.pencil().topology().communicator();
    if !settings.agreement.descriptor_agreed() {
        descriptor_agreement(
            comm,
            path.as_ref(),
            operation,
            view.pencil().global_shape(),
            view.extra_shape().dimensions(),
            view.pencil().topology().process_grid(),
            view.pencil().decomposition(),
            view.pencil().permutation().axes(),
            T::CODE,
            T::WIDTH,
        )?;
    }
    let path = path_cstring(
        path.as_ref(),
        comm,
        "HDF5 path preparation",
        crate::MAX_DESCRIPTOR_BYTES,
        true,
    )?;
    let (mut packed, layout) = prepare_write(comm, &view)?;
    if settings.explicit && !settings.agreement.descriptor_agreed() {
        crate::options::agree_decomposition(view.pencil())?;
    }
    if !settings.agreement.options_agreed() {
        validate_options(comm, settings, layout.global.len(), T::WIDTH)?;
    }

    let (duplicate, opened) = open_hdf5_comm(comm, &path, settings.hints, !update, update)?;
    let mut resources = Hdf5Resources::default();

    let group = match collective_handle_phase(
        comm,
        if update {
            native::group_open(opened, group_name)
        } else {
            native::group_create(opened, group_name)
        },
        "HDF5 group create",
    ) {
        Ok(group) => group,
        Err(error) => return Err(cleanup_ready(comm, duplicate, opened, resources, error)),
    };
    resources.group = Some(group);

    if let Err(error) = create_type_and_space_handles(
        comm,
        duplicate.raw,
        &mut resources,
        &layout,
        settings,
        T::CODE,
        T::WIDTH,
    ) {
        return Err(cleanup_ready(comm, duplicate, opened, resources, error));
    }
    if let Err(error) = create_dataset_with_metadata(
        comm,
        duplicate.raw,
        opened,
        &mut resources,
        dataset_name,
        original_name,
        view.pencil(),
        view.extra_shape().dimensions(),
        T::CODE,
        T::WIDTH,
    ) {
        return Err(cleanup_ready(comm, duplicate, opened, resources, error));
    }
    if let Err(error) = open_hyperslab_spaces(comm, &mut resources, &layout) {
        return Err(cleanup_ready(comm, duplicate, opened, resources, error));
    }
    if let Err(error) = create_transfer_plist(comm, duplicate.raw, &mut resources, settings) {
        return Err(cleanup_ready(comm, duplicate, opened, resources, error));
    }
    if let Err(error) = write_payload_and_commit(comm, opened, &mut resources, &layout, &mut packed)
    {
        return Err(cleanup_ready(comm, duplicate, opened, resources, error));
    }

    finish_hdf5(comm, duplicate, opened, resources);
    let injected = if inject_post_cleanup_failure && comm.rank() == 0 {
        Some(IoError::CommitUncertain {
            stage: "test post-marker cleanup result",
        })
    } else {
        None
    };
    if let Some(error) = aggregate_cleanup_result(comm, injected) {
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_hdf5_with_postmarker_uncertainty<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    write_hdf5_inner(
        path,
        view,
        true,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        false,
        None,
        OP_WRITE_HDF5,
        Hdf5Settings::default(),
    )
}

/// Creates an exclusive named HDF5 container and writes its first dataset.
/// UTF-8 keys (1..=1024 bytes, no NUL) are hex-encoded as link components.
pub fn write_hdf5_named<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayView<'_, T, N, M>,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    write_named(path.as_ref(), name.as_ref(), view, false)
}

/// Creates a named HDF5 dataset using explicit native HDF5 controls.
pub fn write_hdf5_named_with_options<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayView<'_, T, N, M>,
    options: &crate::hdf5_options::Hdf5WriteOptions,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    write_hdf5_named_with_options_inner(path, name, view, options.settings())
}

/// Creates a named dataset with explicit controls.  `settings.agreement`
/// records which agreements the caller already performed.
pub(crate) fn write_hdf5_named_with_options_inner<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayView<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    write_named_impl(
        path.as_ref(),
        name.as_ref(),
        view,
        71,
        false,
        false,
        settings,
    )
}

pub(crate) fn write_named<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    view: PencilArrayView<'_, T, N, M>,
    inject: bool,
) -> Result<(), NamedIoError> {
    write_named_impl(
        path,
        name,
        view,
        OP_WRITE_HDF5_NAMED,
        false,
        inject,
        Hdf5Settings::default(),
    )
}

/// Shared named write path. The wrappers choose the operation word, whether
/// the dataset is created or appended, the duplicate-name check, and settings.
#[allow(clippy::too_many_arguments)]
fn write_named_impl<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    view: PencilArrayView<'_, T, N, M>,
    operation: u64,
    append: bool,
    inject: bool,
    settings: Hdf5Settings<'_>,
) -> Result<(), NamedIoError> {
    let comm = view.pencil().topology().communicator();
    let link = named_dataset_link(
        comm,
        path,
        operation,
        view.pencil(),
        view.extra_shape().dimensions(),
        T::CODE,
        T::WIDTH,
        name,
        settings,
    )?;
    if append {
        check_named_absent(comm, path, &link, settings.hints)?;
    }
    write_hdf5_inner(
        path,
        view,
        inject,
        cstr(NAMED_GROUP),
        &link,
        append,
        Some(name.as_bytes()),
        operation,
        Hdf5Settings {
            agreement: if settings.explicit {
                Agreement::DescriptorAndOptions
            } else {
                Agreement::Descriptor
            },
            ..settings
        },
    )
    .map_err(NamedIoError::Io)
}

fn check_named_absent(
    comm: &mpi::topology::CartesianCommunicator,
    path: &Path,
    link: &CStr,
    hints: &[(String, String)],
) -> Result<(), NamedIoError> {
    let pc = path_cstring(
        path,
        comm,
        "HDF5 path preparation",
        crate::MAX_DESCRIPTOR_BYTES,
        true,
    )
    .map_err(NamedIoError::Io)?;
    let (dup, file) = open_hdf5_comm(comm, &pc, hints, false, true).map_err(NamedIoError::Io)?;
    let group = match collective_handle_phase(
        comm,
        native::group_open(file, cstr(NAMED_GROUP)),
        "HDF5 named group open",
    ) {
        Ok(group) => group,
        Err(error) => {
            return Err(NamedIoError::Io(cleanup_ready(
                comm,
                dup,
                file,
                Hdf5Resources::default(),
                error,
            )));
        }
    };
    let exists_result = native::link_exists(group, link);
    let query_agreement = agree_phase(comm, exists_result.is_ok(), "HDF5 named link query");
    finish_hdf5(
        comm,
        dup,
        file,
        Hdf5Resources {
            group: Some(group),
            ..Default::default()
        },
    );
    let exists = match query_agreement {
        Ok(()) => {
            exists_result.map_err(|c| NamedIoError::Io(hdf5_error("HDF5 named link query", c)))?
        }
        Err(error) => return Err(NamedIoError::Io(error)),
    };
    let (all_exist, mixed) = collective_state(comm, exists);
    if mixed {
        return Err(IoError::CollectiveDescriptorMismatch.into());
    }
    if all_exist {
        return Err(NamedIoError::DuplicateName);
    }
    Ok(())
}

/// Appends a named dataset to an existing parallel HDF5 container.
///
/// The operation fails with [`NamedIoError::DuplicateName`] without changing
/// the container when `name` already exists. Name duplication is checked after
/// the rank-to-rank descriptor agreement, so a decomposition mismatch is
/// reported first as `NamedIoError::Io(IoError::CollectiveDescriptorMismatch)`.
pub fn append_hdf5_named<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayView<'_, T, N, M>,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    write_named_impl(
        path.as_ref(),
        name.as_ref(),
        view,
        OP_APPEND_HDF5_NAMED,
        true,
        false,
        Hdf5Settings::default(),
    )
}

/// Appends a named HDF5 dataset using explicit native HDF5 controls.
pub fn append_hdf5_named_with_options<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayView<'_, T, N, M>,
    options: &crate::hdf5_options::Hdf5WriteOptions,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    append_hdf5_named_with_options_inner(path, name, view, options.settings())
}

/// Appends a named dataset with explicit controls.  `settings.agreement`
/// records which agreements the caller already performed.
pub(crate) fn append_hdf5_named_with_options_inner<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayView<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    write_named_impl(
        path.as_ref(),
        name.as_ref(),
        view,
        72,
        true,
        false,
        settings,
    )
}

/// Reads a named dataset collectively without modifying the destination on failure.
pub fn read_hdf5_named<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayViewMut<'_, T, N, M>,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    read_named(path.as_ref(), name.as_ref(), view, false)
}

pub(crate) fn read_named<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    view: PencilArrayViewMut<'_, T, N, M>,
    inject: bool,
) -> Result<(), NamedIoError> {
    read_named_impl(
        path,
        name,
        ReadTarget::Single(view),
        inject,
        Hdf5Settings::default(),
        OP_READ_HDF5_NAMED,
    )
}

/// Shared named read path. The wrappers choose the operation word and settings;
/// the missing-dataset conversion lives here once.
#[allow(clippy::too_many_arguments)]
fn read_named_impl<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    target: ReadTarget<'_, '_, T, N, M>,
    inject: bool,
    settings: Hdf5Settings<'_>,
    operation: u64,
) -> Result<(), NamedIoError> {
    let comm = target.pencil().topology().communicator();
    let link = named_dataset_link(
        comm,
        path,
        operation,
        target.pencil(),
        target.extra(),
        T::CODE,
        T::WIDTH,
        name,
        settings,
    )?;
    read_hdf5_inner(
        path,
        target,
        inject,
        cstr(NAMED_GROUP),
        &link,
        Some(name.as_bytes()),
        operation,
        Hdf5Settings {
            agreement: if settings.explicit {
                Agreement::DescriptorAndOptions
            } else {
                Agreement::Descriptor
            },
            ..settings
        },
    )
    .map_err(|error| match error {
        IoError::MetadataMismatch {
            field: "named dataset missing",
        } => NamedIoError::NotFound,
        other => NamedIoError::Io(other),
    })
}

/// Reads a named HDF5 dataset using explicit native HDF5 controls.
pub fn read_hdf5_named_with_options<P, S, T, const N: usize, const M: usize>(
    path: P,
    name: S,
    view: PencilArrayViewMut<'_, T, N, M>,
    options: &crate::hdf5_options::Hdf5ReadOptions,
) -> Result<(), NamedIoError>
where
    P: AsRef<Path>,
    S: AsRef<str>,
    T: IoElement,
{
    read_named_with_options(
        path.as_ref(),
        name.as_ref(),
        ReadTarget::Single(view),
        options.settings(),
        73,
    )
}

pub(crate) fn read_named_with_options<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    target: ReadTarget<'_, '_, T, N, M>,
    settings: Hdf5Settings<'_>,
    operation: u64,
) -> Result<(), NamedIoError> {
    read_named_impl(path, name, target, false, settings, operation)
}

/// Writes a prepared HDF5 collection after its caller agreed the descriptor
/// and decomposition.
pub(crate) fn write_hdf5_target<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    write_hdf5_inner(
        path,
        view,
        false,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        false,
        None,
        OP_WRITE_HDF5,
        Hdf5Settings {
            agreement: Agreement::Descriptor,
            ..Default::default()
        },
    )
}

/// Writes a prepared HDF5 collection with explicit controls.
pub(crate) fn write_hdf5_target_options<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    write_hdf5_inner(
        path,
        view,
        false,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        false,
        None,
        OP_OPTIONS_WRITE_HDF5,
        settings,
    )
}

/// Reads the version-4 HDF5 dataset collectively without modifying the destination on failure.
pub fn read_hdf5<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayViewMut<'_, T, N, M>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    read_hdf5_target(path, ReadTarget::Single(view), Agreement::Fresh)
}

pub(crate) fn read_hdf5_target<P, T, const N: usize, const M: usize>(
    path: P,
    target: ReadTarget<'_, '_, T, N, M>,
    agreement: Agreement,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    read_hdf5_inner(
        path,
        target,
        false,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        None,
        OP_READ_HDF5,
        Hdf5Settings {
            agreement,
            ..Default::default()
        },
    )
}

pub(crate) fn read_hdf5_target_options<P, T, const N: usize, const M: usize>(
    path: P,
    target: ReadTarget<'_, '_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    read_hdf5_inner(
        path,
        target,
        false,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        None,
        OP_OPTIONS_READ_HDF5,
        settings,
    )
}

pub(crate) fn read_hdf5_inner_options<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayViewMut<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    read_hdf5_target_options(path, ReadTarget::Single(view), settings)
}

#[allow(clippy::too_many_arguments)]
fn read_hdf5_inner<P, T, const N: usize, const M: usize>(
    path: P,
    mut target: ReadTarget<'_, '_, T, N, M>,
    inject_post_cleanup_failure: bool,
    group_name: &CStr,
    dataset_name: &CStr,
    expected_name: Option<&[u8]>,
    operation: u64,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    // Take the reserved staging out before borrowing the target's metadata.
    let mut staging = target.take_staging();
    let comm = target.pencil().topology().communicator();
    if !settings.agreement.descriptor_agreed() {
        descriptor_agreement(
            comm,
            path.as_ref(),
            operation,
            target.pencil().global_shape(),
            target.extra(),
            target.pencil().topology().process_grid(),
            target.pencil().decomposition(),
            target.pencil().permutation().axes(),
            T::CODE,
            T::WIDTH,
        )?;
    }
    let path = path_cstring(
        path.as_ref(),
        comm,
        "HDF5 path preparation",
        crate::MAX_DESCRIPTOR_BYTES,
        true,
    )?;
    let layout = prepare_read_staging(
        comm,
        target.first(),
        target.extra(),
        target.len(),
        &mut staging,
    )?;
    if settings.explicit && !settings.agreement.descriptor_agreed() {
        crate::options::agree_decomposition(target.pencil())?;
    }
    if !settings.agreement.options_agreed() {
        validate_options(comm, settings, layout.global.len(), T::WIDTH)?;
    }

    let (duplicate, opened) = open_hdf5_comm(comm, &path, settings.hints, false, false)?;
    let mut resources = Hdf5Resources::default();

    let group = match collective_handle_phase(
        comm,
        native::group_open(opened, group_name),
        "HDF5 group open",
    ) {
        Ok(group) => group,
        Err(error) => return Err(cleanup_ready(comm, duplicate, opened, resources, error)),
    };
    resources.group = Some(group);
    if expected_name.is_some() {
        let exists = native::link_exists(group, dataset_name);
        if let Err(error) = agree_phase(comm, exists.is_ok(), "HDF5 named lookup") {
            return Err(cleanup_ready(comm, duplicate, opened, resources, error));
        }
        let present = exists.expect("named lookup agreed");
        if let Err(error) = metadata_gate(comm, present, None, "named dataset missing") {
            return Err(cleanup_ready(comm, duplicate, opened, resources, error));
        }
    }
    if let Err(error) = validate_and_open_dataset::<T, N, M>(
        comm,
        duplicate.raw,
        &mut resources,
        group,
        dataset_name,
        expected_name,
        target.pencil(),
        target.extra(),
        &layout,
    ) {
        return Err(cleanup_ready(comm, duplicate, opened, resources, error));
    }
    if let Err(error) = read_payload(
        comm,
        duplicate.raw,
        &mut resources,
        &layout,
        &mut staging,
        settings,
    ) {
        return Err(cleanup_ready(comm, duplicate, opened, resources, error));
    }

    // Validate layout and allocate decode scratch before native cleanup.
    let plan_result = target.prepare(&staging);
    if let Err(agreement) = agree_phase(comm, plan_result.is_ok(), "HDF5 read physical staging") {
        return Err(cleanup_ready(
            comm,
            duplicate,
            opened,
            resources,
            plan_result.err().unwrap_or(agreement),
        ));
    }
    let plan = plan_result.expect("HDF5 read physical staging agreement");
    finish_hdf5(comm, duplicate, opened, resources);
    let injected = if crate::mpi_io::post_cleanup_failure_injected(inject_post_cleanup_failure)
        && comm.rank() == 0
    {
        Some(IoError::Native {
            operation: "test post-cleanup result",
            code: -1,
        })
    } else {
        None
    };
    if let Some(error) = aggregate_cleanup_result(comm, injected) {
        return Err(error);
    }
    target.commit(plan, &staging);
    Ok(())
}

#[cfg(test)]
pub(crate) fn read_hdf5_with_post_cleanup_failure<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayViewMut<'_, T, N, M>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    read_hdf5_inner(
        path,
        ReadTarget::Single(view),
        true,
        cstr(GROUP_NAME),
        cstr(DATASET_NAME),
        None,
        OP_READ_HDF5,
        Hdf5Settings::default(),
    )
}

#[derive(Debug, Default)]
pub(crate) struct Hdf5Resources {
    group: Option<native::Hid>,
    dataset: Option<native::Hid>,
    datatype: Option<native::Hid>,
    dataspace: Option<native::Hid>,
    file_space: Option<native::Hid>,
    mem_space: Option<native::Hid>,
    xfer: Option<native::Hid>,
    dcpl: Option<native::Hid>,
}

fn configure_chunks(
    comm: &mpi::topology::CartesianCommunicator,
    settings: Hdf5Settings<'_>,
    chunks: Option<&[usize]>,
    resources: &mut Hdf5Resources,
) -> Result<(), IoError> {
    let Some(chunks) = chunks else {
        return Ok(());
    };
    let (dcpl, error) = local_handle_phase(
        comm,
        native::dcpl_create(),
        "HDF5 dataset-create property list",
    );
    resources.dcpl = dcpl;
    if let Some(error) = error {
        return Err(error);
    }
    let mut native_chunks = [0 as hsize_t; crate::MAX_PROTOCOL_RANK];
    for (dst, &x) in native_chunks.iter_mut().zip(chunks) {
        *dst = x as hsize_t;
    }
    phase_code(
        comm,
        native::dcpl_set_chunk(
            resources.dcpl.expect("dcpl agreement"),
            &native_chunks[..chunks.len()],
        ),
        "HDF5 chunk layout",
    )?;
    if settings.shuffle {
        phase_code(
            comm,
            native::plist_set_shuffle(resources.dcpl.expect("dcpl agreement")),
            "HDF5 shuffle filter",
        )?;
    }
    if let Some(level) = settings.deflate {
        phase_code(
            comm,
            native::plist_set_deflate(resources.dcpl.expect("dcpl agreement"), u32::from(level)),
            "HDF5 deflate filter",
        )?;
    }
    Ok(())
}

pub(crate) fn validate_options(
    comm: &mpi::topology::CartesianCommunicator,
    settings: Hdf5Settings<'_>,
    rank: usize,
    width: usize,
) -> Result<(), IoError> {
    validate_controls(comm, settings, rank, width)?;
    agree_filter_capability(comm, settings)
}

/// Applies the shared control rules and agrees the resulting controls.
///
/// Collections call this at their old outer position, before staging; it never
/// queries filter capability.
pub(crate) fn validate_controls(
    comm: &mpi::topology::CartesianCommunicator,
    settings: Hdf5Settings<'_>,
    rank: usize,
    width: usize,
) -> Result<(), IoError> {
    // Legacy calls retain their original collective sequence and native defaults.
    if !settings.explicit {
        return Ok(());
    }
    let mut extra = [0u64; crate::MAX_PROTOCOL_RANK + 5];
    let filtered = settings.shuffle || settings.deflate.is_some();
    let valid = if let Some(chunks) = settings.chunks {
        let bytes = chunks
            .iter()
            .try_fold(width as u64, |n, &x| n.checked_mul(x as u64));
        chunks.len() == rank
            && chunks.len() <= hdf5_metno_sys::h5s::H5S_MAX_RANK as usize
            && chunks.iter().all(|&x| x > 0 && x <= u32::MAX as usize)
            && bytes.is_some_and(|n| n < (1u64 << 32))
    } else {
        true
    } && (!filtered || settings.chunks.is_some())
        && settings.deflate.is_none_or(|level| level <= 9)
        && !(filtered && !settings.collective && settings.chunks.is_some());
    agree_phase(comm, valid, "HDF5 filter/chunk validation")?;
    let len = if let Some(chunks) = settings.chunks {
        extra[0] = 2;
        extra[1] = u64::from(settings.shuffle);
        extra[2] = settings.deflate.map_or(0, |level| u64::from(level) + 1);
        extra[3] = chunks.len() as u64;
        for (dst, &x) in extra[4..].iter_mut().zip(chunks) {
            *dst = x as u64;
        }
        chunks.len() + 4
    } else {
        extra[0] = 2;
        extra[1] = u64::from(settings.shuffle);
        extra[2] = settings.deflate.map_or(0, |level| u64::from(level) + 1);
        extra[3] = 0;
        4
    };
    crate::options::agree_controls(
        comm,
        if settings.collective {
            crate::MpiIoMode::Collective
        } else {
            crate::MpiIoMode::Independent
        },
        settings.hints,
        &extra[..len],
    )?;
    Ok(())
}

/// Queries the requested filters on every rank.
///
/// Options agree before filter-dependent collectives. Both directions must be
/// supported so a successfully written dataset remains readable.
fn agree_filter_capability(
    comm: &mpi::topology::CartesianCommunicator,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError> {
    if !settings.explicit {
        return Ok(());
    }
    for (requested, filter) in [(settings.shuffle, 2), (settings.deflate.is_some(), 1)] {
        if requested {
            let capable = native::filter_avail(filter)
                && native::filter_info(filter).is_ok_and(|flags| flags & 3 == 3);
            agree_phase(comm, capable, "HDF5 filter capability")?;
        }
    }
    Ok(())
}

/// Runs the agreement a named wrapper owes after its caller's outer step.
///
/// When the caller already agreed the control rules, only the filter
/// capability query remains, at the same position as the unsplit base.
fn agree_named_options(
    comm: &mpi::topology::CartesianCommunicator,
    settings: Hdf5Settings<'_>,
    rank: usize,
    width: usize,
) -> Result<(), IoError> {
    if settings.agreement.options_agreed() {
        agree_filter_capability(comm, settings)
    } else {
        validate_options(comm, settings, rank, width)
    }
}

fn prepare_hdf5_fapl(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    hints: &[(String, String)],
) -> Result<native::Hid, IoError> {
    let (fapl, error) = local_handle_phase(
        comm,
        native::fapl_create(),
        "HDF5 file-access property-list create",
    );
    if let Some(error) = error {
        return Err(cleanup_fapl(comm, fapl, error));
    }
    let fapl = fapl.expect("HDF5 file-access property-list creation agreement");
    let info = if hints.is_empty() {
        None
    } else {
        match crate::options::InfoGuard::from_hints(comm, hints) {
            Ok(info) => Some(info),
            Err(error) => return Err(cleanup_fapl(comm, Some(fapl), error)),
        }
    };
    let set_code = native::fapl_set_mpio(
        fapl,
        duplicate,
        info.as_ref().map_or_else(ffi::info_null, |i| i.raw),
    );
    drop(info); // H5Pset_fapl_mpio retains its own copy.
    if let Err(agreement) = agree_phase(
        comm,
        set_code >= 0,
        "HDF5 file-access property-list MPI setup",
    ) {
        let primary = if set_code < 0 {
            hdf5_error("H5Pset_fapl_mpio", set_code)
        } else {
            agreement
        };
        return Err(cleanup_fapl(comm, Some(fapl), primary));
    }
    Ok(fapl)
}

fn cleanup_fapl(
    comm: &mpi::topology::CartesianCommunicator,
    mut fapl: Option<native::Hid>,
    primary: IoError,
) -> IoError {
    let close_code = fapl.as_mut().map_or(0, native::plist_close);
    close_agreed(
        comm,
        close_code >= 0,
        "H5Pclose unrecoverable native handle",
    );
    primary
}

/// Duplicates the communicator, builds the FAPL and opens the file, closing
/// everything it owns on failure.
fn open_hdf5_comm(
    comm: &mpi::topology::CartesianCommunicator,
    path: &CString,
    hints: &[(String, String)],
    write: bool,
    update: bool,
) -> Result<(CommGuard, native::Hid), IoError> {
    let duplicate = duplicate_comm(comm)?;
    let fapl = match prepare_hdf5_fapl(comm, duplicate.raw, hints) {
        Ok(fapl) => fapl,
        Err(error) => return Err(cleanup_comm_only(comm, duplicate, error)),
    };
    match open_hdf5_mode(comm, fapl, path, write, update) {
        Ok(file) => Ok((duplicate, file)),
        Err(error) => Err(cleanup_comm_only(comm, duplicate, error)),
    }
}

fn open_hdf5_mode(
    comm: &mpi::topology::CartesianCommunicator,
    mut fapl: native::Hid,
    path: &CString,
    write: bool,
    update: bool,
) -> Result<native::Hid, IoError> {
    let result = if update {
        native::file_open_update(fapl, path.as_c_str())
    } else {
        native::file_open(fapl, path.as_c_str(), write)
    };
    // The FAPL is local and must be closed on every rank before any caller can
    // enter another HDF5 collective. Keep it retained until that agreement.
    let fapl_close = native::plist_close(&mut fapl);
    close_agreed(
        comm,
        fapl_close >= 0,
        "H5Pclose unrecoverable native handle",
    );

    let (all_succeeded, mixed) = collective_state(comm, result.is_ok());
    if mixed {
        abort_unrecoverable(comm.as_raw(), "HDF5 file open partial native file handle");
    }
    if !all_succeeded {
        return Err(result
            .err()
            .map(|code| hdf5_error(if write { "H5Fcreate" } else { "H5Fopen" }, code))
            .unwrap_or(IoError::CollectivePrecondition {
                phase: "HDF5 file open",
            }));
    }
    Ok(result.expect("HDF5 file-open agreement"))
}

/// H5G/H5D create/open are collective metadata operations.  Mixed success is
/// not treated as an ordinary Rust error because a subset cannot portably
/// close the resulting native object; the bounded fail-stop path avoids
/// leaking it while still allowing ordinary all-rank file/metadata errors.
fn collective_handle_phase(
    comm: &mpi::topology::CartesianCommunicator,
    result: Result<native::Hid, i32>,
    phase: &'static str,
) -> Result<native::Hid, IoError> {
    let (all_succeeded, mixed) = collective_state(comm, result.is_ok());
    if mixed {
        abort_unrecoverable(comm.as_raw(), phase);
    }
    if !all_succeeded {
        return Err(result
            .err()
            .map(|code| hdf5_error(phase, code))
            .unwrap_or(IoError::CollectivePrecondition { phase }));
    }
    Ok(result.expect("collective HDF5 handle agreement"))
}

/// Type, dataspace, transfer-list, and queried object handles are local
/// creations.  A successful peer handle is retained in the returned slot so
/// cleanup can close it when another rank fails.
fn local_handle_phase(
    comm: &mpi::topology::CartesianCommunicator,
    result: Result<native::Hid, i32>,
    phase: &'static str,
) -> (Option<native::Hid>, Option<IoError>) {
    let (handle, native_error) = match result {
        Ok(handle) => (Some(handle), None),
        Err(code) => (None, Some(hdf5_error(phase, code))),
    };
    let agreement = agree_phase(comm, handle.is_some(), phase);
    let error = agreement.err().or(native_error);
    (handle, error)
}

fn select_spaces(
    comm: &mpi::topology::CartesianCommunicator,
    file_space: native::Hid,
    mem_space: native::Hid,
    layout: &H5Layout,
) -> Result<(), IoError> {
    let rank = layout.global.len();
    let mut count = Vec::new();
    let mut mem_start = Vec::new();
    let mut mem_count = Vec::new();
    let allocation = count
        .try_reserve_exact(rank)
        .and_then(|_| mem_start.try_reserve_exact(rank))
        .and_then(|_| mem_count.try_reserve_exact(rank))
        .map_err(|_| IoError::AllocationFailed {
            requested: rank * std::mem::size_of::<hsize_t>() * 3,
        });
    if let Err(agreement) = agree_phase(
        comm,
        allocation.is_ok(),
        "HDF5 hyperslab selection allocation",
    ) {
        return Err(allocation.err().unwrap_or(agreement));
    }
    count.resize(rank, 1);
    mem_start.resize(rank, 0);
    mem_count.resize(rank, 1);

    // Establish an explicit none selection on every rank before any
    // non-empty rank installs its hyperslab. Empty ranks retain the required
    // none selection on the real file dataspace.
    let file_none = native::dataspace_select_none(file_space);
    let mem_none = native::dataspace_select_none(mem_space);
    let file_code = if layout.empty {
        0
    } else {
        native::dataspace_select_hyperslab(file_space, &layout.starts, &count, &layout.block)
    };
    let mem_code = if layout.empty {
        0
    } else {
        native::dataspace_select_hyperslab(mem_space, &mem_start, &mem_count, &layout.block)
    };
    let code = if file_none < 0 {
        file_none
    } else if mem_none < 0 {
        mem_none
    } else if file_code < 0 {
        file_code
    } else {
        mem_code
    };
    phase_code(comm, code, "HDF5 hyperslab selection")
}

/// Creates the datatype, dataspace, and chunk property list used to create a
/// dataset. The single-shot writer creates its transfer list after
/// [`open_hyperslab_spaces`]; the session writer creates it before
/// [`create_dataset_with_metadata`], so that step stays a separate helper.
#[allow(clippy::too_many_arguments)]
fn create_type_and_space_handles(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    resources: &mut Hdf5Resources,
    layout: &H5Layout,
    settings: Hdf5Settings<'_>,
    type_code: u64,
    width: usize,
) -> Result<(), IoError> {
    let (datatype, error) = local_handle_phase(
        comm,
        native::type_from_kind(type_code, width, duplicate),
        "HDF5 datatype create",
    );
    resources.datatype = datatype;
    if let Some(error) = error {
        return Err(error);
    }

    // The public chunk shape is logical and the native HDF5 C order reverses
    // every logical axis. Reverse once here and drive both the dataspace
    // maxima and the dataset-creation chunk list from the same native slice.
    let mut native_chunks = [0usize; crate::MAX_PROTOCOL_RANK];
    if let Some(chunks) = settings.chunks {
        for (slot, &value) in native_chunks[..chunks.len()]
            .iter_mut()
            .zip(chunks.iter().rev())
        {
            *slot = value;
        }
    }
    let native_chunks = settings.chunks.map(|chunks| &native_chunks[..chunks.len()]);
    let (dataspace, error) = local_handle_phase(
        comm,
        match native_chunks {
            Some(chunks) => native::dataspace_chunked(&layout.global, chunks),
            None => native::dataspace_simple(&layout.global),
        },
        "HDF5 dataspace create",
    );
    resources.dataspace = dataspace;
    if let Some(error) = error {
        return Err(error);
    }

    configure_chunks(comm, settings, native_chunks, resources)
}

fn create_transfer_plist(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    resources: &mut Hdf5Resources,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError> {
    let (xfer, error) = local_handle_phase(
        comm,
        native::xfer_create(duplicate, settings.collective),
        "HDF5 collective transfer plist",
    );
    resources.xfer = xfer;
    if let Some(error) = error {
        return Err(error);
    }
    Ok(())
}

/// Creates the dataset, writes its provenance and schema attributes, and
/// flushes the initial metadata.
#[allow(clippy::too_many_arguments)]
fn create_dataset_with_metadata<const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    file: native::Hid,
    resources: &mut Hdf5Resources,
    name: &CStr,
    original_name: Option<&[u8]>,
    pencil: &pencil_array::Pencil<N, M>,
    extra_dims: &[usize],
    type_code: u64,
    width: usize,
) -> Result<(), IoError> {
    let dataset = collective_handle_phase(
        comm,
        native::dataset_create(
            resources.group.expect("group creation agreement"),
            name,
            resources.datatype.expect("datatype creation agreement"),
            resources.dataspace.expect("dataspace creation agreement"),
            resources.dcpl.unwrap_or(0),
        ),
        "HDF5 dataset create",
    )?;
    resources.dataset = Some(dataset);

    if let Some(name) = original_name
        && let Err(error) = write_original_name(
            comm,
            duplicate,
            dataset,
            name,
            "HDF5 original-name attribute",
        )
    {
        return Err(error);
    }
    write_metadata(
        comm,
        dataset,
        pencil.topology().process_grid(),
        pencil.permutation().axes(),
        pencil.global_shape(),
        extra_dims,
        type_code,
        width,
    )?;
    phase_code(
        comm,
        native::file_flush(file),
        "HDF5 initial metadata flush",
    )
}

/// Queries the file and memory dataspaces and installs the hyperslab
/// selection. Resource slots are updated before each fallible collective so
/// the caller's existing cleanup closes every opened handle.
fn open_hyperslab_spaces(
    comm: &mpi::topology::CartesianCommunicator,
    resources: &mut Hdf5Resources,
    layout: &H5Layout,
) -> Result<(), IoError> {
    let file_result = native::dataset_space(resources.dataset.expect("dataset creation agreement"));
    let file_space = file_result.as_ref().ok().copied();
    let mem_result = layout.memory_dataspace();
    let mem_space = mem_result.as_ref().ok().copied();
    let space_error = file_result
        .as_ref()
        .err()
        .map(|&code| hdf5_error("H5Dget_space", code))
        .or_else(|| {
            mem_result
                .as_ref()
                .err()
                .map(|&code| hdf5_error("H5Screate memory space", code))
        });
    resources.file_space = file_space;
    resources.mem_space = mem_space;
    if let Err(agreement) = agree_phase(
        comm,
        file_space.is_some() && mem_space.is_some(),
        "HDF5 hyperslab spaces",
    ) {
        return Err(space_error.unwrap_or(agreement));
    }
    if let Some(error) = space_error {
        return Err(error);
    }
    let file_space = resources.file_space.expect("file-space agreement");
    let mem_space = resources.mem_space.expect("memory-space agreement");
    select_spaces(comm, file_space, mem_space, layout)
}

/// Transfers the packed payload into the selected hyperslab and publishes the
/// commit marker with the two trailing collective flushes.
fn write_payload_and_commit(
    comm: &mpi::topology::CartesianCommunicator,
    file: native::Hid,
    resources: &mut Hdf5Resources,
    layout: &H5Layout,
    packed: &mut [u8],
) -> Result<(), IoError> {
    let dataset = resources.dataset.expect("dataset creation agreement");
    let datatype = resources.datatype.expect("datatype creation agreement");
    let mem_space = resources.mem_space.expect("memory-space agreement");
    let file_space = resources.file_space.expect("file-space agreement");
    let xfer = resources.xfer.expect("transfer-property agreement");
    // HDF5 1.10's MPIO driver cannot issue a zero-byte collective write to
    // a genuinely zero-extent dataset (it reports an address overflow). All
    // ranks still reach the phase agreement and surrounding collective flush;
    // there is no payload operation to perform in this case.
    let io_code = if layout.has_zero_extent() {
        0
    } else {
        native::dataset_io(dataset, datatype, mem_space, file_space, xfer, packed, true)
    };
    if let Err(agreement) = agree_phase(comm, io_code >= 0, "HDF5 collective dataset write") {
        let primary = if io_code < 0 {
            hdf5_error("H5Dwrite", io_code)
        } else {
            agreement
        };
        return Err(primary);
    }
    phase_code(comm, native::file_flush(file), "HDF5 payload flush")?;

    if write_existing_attr(comm, dataset, ATTR_COMMIT, COMMIT_MARKER).is_err() {
        return Err(IoError::CommitUncertain {
            stage: "HDF5 commit marker",
        });
    }
    if phase_code(comm, native::file_flush(file), "HDF5 commit marker flush").is_err() {
        return Err(IoError::CommitUncertain {
            stage: "HDF5 commit marker flush",
        });
    }
    Ok(())
}

/// Opens the dataset, checks its name and schema metadata, validates the
/// datatype and shape, and installs the read hyperslab selection.
#[allow(clippy::too_many_arguments)]
fn validate_and_open_dataset<T: IoElement, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    resources: &mut Hdf5Resources,
    group: native::Hid,
    name: &CStr,
    expected_name: Option<&[u8]>,
    pencil: &pencil_array::Pencil<N, M>,
    extra_dims: &[usize],
    layout: &H5Layout,
) -> Result<(), IoError> {
    let dataset =
        collective_handle_phase(comm, native::dataset_open(group, name), "HDF5 dataset open")?;
    resources.dataset = Some(dataset);
    if let Some(expected) = expected_name {
        let actual = read_original_name(comm, dataset, "HDF5 original-name metadata read")?;
        metadata_gate(comm, actual == expected, None, "original name")?;
    }

    validate_read_metadata::<T, N, M>(comm, dataset, pencil, extra_dims)?;

    let (dataset_type, error) = local_handle_phase(
        comm,
        native::dataset_type(dataset),
        "HDF5 dataset type query",
    );
    resources.datatype = dataset_type;
    if let Some(error) = error {
        return Err(error);
    }
    let datatype = resources.datatype.expect("dataset type agreement");
    let type_result = native::type_matches(datatype, T::CODE, T::WIDTH, duplicate);
    if let Err(agreement) = agree_phase(comm, type_result.is_ok(), "HDF5 datatype validation query")
    {
        return Err(type_result
            .err()
            .map(|code| hdf5_error("HDF5 datatype validation query", code))
            .unwrap_or(agreement));
    }
    let type_ok = type_result.expect("datatype validation query agreement");
    metadata_gate(comm, type_ok, None, "dataset datatype")?;

    let (file_space, error) = local_handle_phase(
        comm,
        native::dataset_space(dataset),
        "HDF5 dataset shape query",
    );
    resources.file_space = file_space;
    if let Some(error) = error {
        return Err(error);
    }
    let file_space = resources.file_space.expect("dataset-space agreement");
    let shape_result = native::space_shape(file_space);
    if let Err(agreement) = agree_phase(comm, shape_result.is_ok(), "HDF5 dataset dimensions query")
    {
        return Err(shape_result
            .err()
            .map(|code| hdf5_error("H5Sget_simple_extent_dims", code))
            .unwrap_or(agreement));
    }
    let shape_ok = shape_result.expect("dataset dimensions agreement") == layout.global;
    metadata_gate(comm, shape_ok, None, "dataset dimensions")?;

    let mem_result = layout.memory_dataspace();
    let (mem_space, error) = local_handle_phase(comm, mem_result, "HDF5 read memory space");
    resources.mem_space = mem_space;
    if let Some(error) = error {
        return Err(error);
    }
    let mem_space = resources.mem_space.expect("memory-space agreement");
    select_spaces(comm, file_space, mem_space, layout)
}

/// Creates the read transfer list and transfers the payload into `staging`.
fn read_payload(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    resources: &mut Hdf5Resources,
    layout: &H5Layout,
    staging: &mut [u8],
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError> {
    create_transfer_plist(comm, duplicate, resources, settings)?;
    let dataset = resources.dataset.expect("dataset open agreement");
    let datatype = resources.datatype.expect("dataset type agreement");
    let file_space = resources.file_space.expect("dataset-space agreement");
    let mem_space = resources.mem_space.expect("memory-space agreement");
    let xfer = resources.xfer.expect("transfer-property agreement");
    // See the write-side zero-extent guard above. The branch is descriptor
    // identical on every rank, while the phase agreement remains collective.
    let io_code = if layout.has_zero_extent() {
        0
    } else {
        native::dataset_io(
            dataset, datatype, mem_space, file_space, xfer, staging, false,
        )
    };
    if let Err(agreement) = agree_phase(comm, io_code >= 0, "HDF5 collective dataset read") {
        let primary = if io_code < 0 {
            hdf5_error("H5Dread", io_code)
        } else {
            agreement
        };
        return Err(primary);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_metadata<const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    dataset: native::Hid,
    grid: &[usize; M],
    permutation: &[pencil_array::SpatialAxis; N],
    global: &[usize; N],
    extra: &[usize],
    type_code: u64,
    width: usize,
) -> Result<(), IoError> {
    let prepared = (|| {
        Ok::<_, IoError>((
            try_u64_values(global, "HDF5 metadata value")?,
            try_u64_values(extra, "HDF5 metadata value")?,
            try_u64_values(grid, "HDF5 metadata value")?,
            to_permutation_values(permutation)?,
        ))
    })();
    if let Err(agreement) = agree_phase(comm, prepared.is_ok(), "HDF5 metadata preparation") {
        return Err(prepared.err().unwrap_or(agreement));
    }
    let (global_values, extra_values, grid_values, perm_values) =
        prepared.expect("HDF5 metadata preparation agreement");

    let metadata = Metadata::for_write(
        N as u64,
        type_code,
        width as u64,
        &extra_values,
        &global_values,
        &grid_values,
        &perm_values,
    );
    const PHASES: [&str; 10] = [
        "HDF5 version attribute",
        "HDF5 commit attribute",
        "HDF5 rank attribute",
        "HDF5 type attribute",
        "HDF5 width attribute",
        "HDF5 extra-rank attribute",
        "HDF5 extra-shape attribute",
        "HDF5 global-shape attribute",
        "HDF5 writer-grid attribute",
        "HDF5 permutation attribute",
    ];
    for (attribute, phase) in Attribute::ALL.into_iter().zip(PHASES) {
        if attribute.present(extra_values.len()) {
            attr_phase(
                comm,
                dataset,
                attribute.name(),
                metadata.value(attribute),
                phase,
            )?;
        }
    }
    Ok(())
}

fn write_original_name(
    comm: &mpi::topology::CartesianCommunicator,
    abort_comm: ffi::MPI_Comm,
    object: native::Hid,
    name: &[u8],
    phase: &'static str,
) -> Result<(), IoError> {
    let size = name.len().checked_add(1).ok_or(IoError::SizeLimit {
        what: "HDF5 original-name attribute",
    });
    let mut bytes = Vec::new();
    let allocation = size.and_then(|size| {
        bytes
            .try_reserve_exact(size)
            .map_err(|_| IoError::AllocationFailed { requested: size })
    });
    if let Err(agreement) = agree_phase(comm, allocation.is_ok(), "HDF5 original-name allocation") {
        return Err(allocation.err().unwrap_or(agreement));
    }
    bytes.extend_from_slice(name);
    bytes.push(0);
    let size = bytes.len();
    let mut handles = AttrHandles::default();
    acquire!(
        comm,
        handles,
        datatype,
        native::type_create_string(size, abort_comm),
        phase
    );
    acquire!(comm, handles, space, native::dataspace_scalar(), phase);
    let attr = collective_handle_phase(
        comm,
        native::attr_create(
            object,
            cstr(NAME_ATTR),
            handles.datatype.expect("name datatype"),
            handles.space.expect("name space"),
        ),
        phase,
    );
    handles.attr = match attr {
        Ok(attr) => Some(attr),
        Err(error) => return Err(attr_error(comm, &mut handles, error)),
    };
    let code = native::attr_write(
        handles.attr.expect("name attribute"),
        handles.datatype.expect("name datatype"),
        &bytes,
    );
    if let Err(agreement) = agree_phase(comm, code >= 0, phase) {
        return Err(attr_error(
            comm,
            &mut handles,
            if code < 0 {
                hdf5_error("H5Awrite", code)
            } else {
                agreement
            },
        ));
    }
    finish_attr_handles(comm, &mut handles);
    Ok(())
}

fn read_original_name(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    phase: &'static str,
) -> Result<Vec<u8>, IoError> {
    let mut handles = AttrHandles::default();
    acquire!(
        comm,
        handles,
        attr,
        native::attr_open(object, cstr(NAME_ATTR)),
        phase
    );
    let attr = handles.attr.expect("name attribute");
    acquire!(comm, handles, datatype, native::attr_type(attr), phase);
    let datatype = handles.datatype.expect("name datatype");
    acquire!(comm, handles, space, native::attr_space(attr), phase);
    let space = handles.space.expect("name space");
    let shape = native::attr_shape(space);
    let size = native::type_size(datatype);
    let valid = shape.is_ok_and(|shape| shape.is_empty())
        && size.is_ok_and(|size| (1..=MAX_NAME + 1).contains(&size))
        && size.is_ok_and(|size| native::type_matches_string(datatype, size));
    if let Err(agreement) = agree_phase(comm, size.is_ok() && valid, phase) {
        return Err(attr_error(
            comm,
            &mut handles,
            size.err()
                .map(|code| hdf5_error("HDF5 name type", code))
                .unwrap_or(agreement),
        ));
    }
    let size = size.expect("name size agreement");
    let mut bytes = Vec::new();
    if let Err(error) = crate::mpi_io::reserve_agreed(comm, &mut bytes, size, phase) {
        return Err(attr_error(comm, &mut handles, error));
    }
    let code = native::attr_read(attr, datatype, &mut bytes);
    if let Err(agreement) = agree_phase(comm, code >= 0, phase) {
        return Err(attr_error(
            comm,
            &mut handles,
            if code < 0 {
                hdf5_error("H5Aread", code)
            } else {
                agreement
            },
        ));
    }
    let valid = bytes.last() == Some(&0);
    if let Err(error) = metadata_gate(comm, valid, None, "original name") {
        return Err(attr_error(comm, &mut handles, error));
    }
    bytes.pop();
    finish_attr_handles(comm, &mut handles);
    Ok(bytes)
}

fn attr_phase(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    values: &[u64],
    phase: &'static str,
) -> Result<(), IoError> {
    write_attr_u64(comm, object, name, values, phase)
}

fn write_attr_u64(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    values: &[u64],
    phase: &'static str,
) -> Result<(), IoError> {
    if values.is_empty() {
        return Err(IoError::InvalidInput("HDF5 attributes cannot be empty"));
    }
    let mut handles = AttrHandles::default();
    acquire!(
        comm,
        handles,
        datatype,
        native::type_copy(*hdf5_metno::globals::H5T_STD_U64LE),
        phase
    );
    let datatype = handles.datatype.expect("attribute datatype agreement");

    let space_result = if values.len() == 1 {
        native::dataspace_scalar()
    } else {
        match to_hsize(values.len()) {
            Ok(dimension) => native::dataspace_simple(&[dimension]),
            Err(_) => Err(-1),
        }
    };
    acquire!(comm, handles, space, space_result, phase);
    let space = handles.space.expect("attribute dataspace agreement");

    let attr = match collective_handle_phase(
        comm,
        native::attr_create(object, name, datatype, space),
        phase,
    ) {
        Ok(attr) => attr,
        Err(error) => return Err(attr_error(comm, &mut handles, error)),
    };
    handles.attr = Some(attr);

    let byte_len = values.len().checked_mul(8).ok_or(IoError::SizeLimit {
        what: "HDF5 attribute bytes",
    });
    let mut bytes = Vec::new();
    let allocation = match byte_len {
        Ok(byte_len) => bytes
            .try_reserve_exact(byte_len)
            .map_err(|_| IoError::AllocationFailed {
                requested: byte_len,
            }),
        Err(error) => Err(error),
    };
    if let Err(agreement) = agree_phase(comm, allocation.is_ok(), "HDF5 attribute allocation") {
        return Err(attr_error(
            comm,
            &mut handles,
            allocation.err().unwrap_or(agreement),
        ));
    }
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    let code = native::attr_write(
        handles.attr.expect("attribute creation agreement"),
        datatype,
        &bytes,
    );
    if let Err(agreement) = agree_phase(comm, code >= 0, "HDF5 attribute write") {
        return Err(attr_error(
            comm,
            &mut handles,
            if code < 0 {
                hdf5_error("H5Awrite", code)
            } else {
                agreement
            },
        ));
    }
    finish_attr_handles(comm, &mut handles);
    Ok(())
}

fn write_existing_attr(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    value: u64,
) -> Result<(), IoError> {
    let mut handles = AttrHandles::default();
    acquire!(
        comm,
        handles,
        attr,
        native::attr_open(object, name),
        "HDF5 commit marker open"
    );
    acquire!(
        comm,
        handles,
        datatype,
        native::type_copy(*hdf5_metno::globals::H5T_STD_U64LE),
        "HDF5 commit marker datatype"
    );
    let code = native::attr_write(
        handles.attr.expect("commit attribute agreement"),
        handles.datatype.expect("commit datatype agreement"),
        &value.to_le_bytes(),
    );
    if let Err(agreement) = agree_phase(comm, code >= 0, "HDF5 commit marker write") {
        return Err(attr_error(
            comm,
            &mut handles,
            if code < 0 {
                hdf5_error("H5Awrite", code)
            } else {
                agreement
            },
        ));
    }
    finish_attr_handles(comm, &mut handles);
    Ok(())
}

#[derive(Default)]
struct AttrHandles {
    attr: Option<native::Hid>,
    datatype: Option<native::Hid>,
    space: Option<native::Hid>,
    memory: Option<native::Hid>,
}

fn attr_error(
    comm: &mpi::topology::CartesianCommunicator,
    handles: &mut AttrHandles,
    primary: IoError,
) -> IoError {
    finish_attr_handles(comm, handles);
    primary
}

fn finish_attr_handles(comm: &mpi::topology::CartesianCommunicator, handles: &mut AttrHandles) {
    close_optional(
        comm,
        &mut handles.memory,
        native::type_close,
        "H5Tclose(attribute memory)",
    );
    close_optional(
        comm,
        &mut handles.space,
        native::dataspace_close,
        "H5Sclose(attribute)",
    );
    close_optional(
        comm,
        &mut handles.datatype,
        native::type_close,
        "H5Tclose(attribute)",
    );
    close_optional(comm, &mut handles.attr, native::attr_close, "H5Aclose");
}

fn validate_read_metadata<T: IoElement, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    dataset: native::Hid,
    pencil: &pencil_array::Pencil<N, M>,
    extra_dims: &[usize],
) -> Result<(), IoError> {
    let expected = Metadata::expected(
        N as u64,
        T::CODE,
        T::WIDTH as u64,
        extra_dims.len() as u64,
        extra_dims,
        pencil.global_shape(),
    );
    let read_attr = |attribute: Attribute, phase| {
        let (expected, max) = attribute.read_len(N, extra_dims.len());
        read_agreed_attr_phase(
            comm,
            dataset,
            attribute.name(),
            expected,
            max,
            phase,
            |comm, bytes| {
                crate::mpi_io::agree_bytes(comm, bytes)
                    .map_err(|_| IoError::CollectivePrecondition { phase })
            },
        )
    };
    let version = read_attr(Attribute::Version, "HDF5 version metadata")?;
    let commit = read_attr(Attribute::Commit, "HDF5 commit metadata")?;
    let n = read_attr(Attribute::Rank, "HDF5 rank metadata")?;
    let type_code = read_attr(Attribute::TypeCode, "HDF5 type metadata")?;
    // Every rank reads the same agreed bytes, so a retired code returns on all
    // ranks before the next collective and no destination is touched. Only a
    // v4 header states v4 codes; another version stays a metadata mismatch.
    if expected.matches(Attribute::Version, &version)
        && crate::format::is_retired_scalar_code(type_code[0])
    {
        return Err(IoError::UnsupportedScalar { code: type_code[0] });
    }
    let width = read_attr(Attribute::Width, "HDF5 width metadata")?;
    let extra_rank = read_attr(Attribute::ExtraRank, "HDF5 extra-rank metadata")?;
    let metadata_ok = expected.matches(Attribute::Version, &version)
        && expected.matches(Attribute::Rank, &n)
        && expected.matches(Attribute::TypeCode, &type_code)
        && expected.matches(Attribute::Width, &width)
        && expected.matches(Attribute::ExtraRank, &extra_rank)
        && rank_in_range(extra_rank[0]);
    let commit_result = match metadata_acceptance(&expected, Some(commit[0]), None) {
        Ok(()) => Ok(()),
        Err(MetadataIssue::Incomplete) => Err(IoError::IncompleteFile),
        Err(MetadataIssue::InvalidCommit) => Err(IoError::InvalidFile {
            reason: "HDF5 commit marker",
        }),
        Err(MetadataIssue::Shape) => unreachable!("shape was not checked"),
    };
    let scalar_ok = metadata_ok && commit_result.is_ok();
    let scalar_error = if metadata_ok {
        commit_result.err()
    } else {
        None
    };
    metadata_gate(comm, scalar_ok, scalar_error, "version, rank, or type")?;

    let extra = if Attribute::ExtraShape.present(extra_rank[0] as usize) {
        read_attr(Attribute::ExtraShape, "HDF5 extra shape metadata")?
    } else {
        attribute_absent_phase(
            comm,
            dataset,
            Attribute::ExtraShape.name(),
            "HDF5 zero-extra metadata",
            "extra shape",
        )?;
        Vec::new()
    };
    let global = read_attr(Attribute::GlobalShape, "HDF5 global shape metadata")?;
    let writer_grid = read_attr(Attribute::WriterGrid, "HDF5 writer grid metadata")?;
    let writer_perm = read_attr(
        Attribute::WriterPermutation,
        "HDF5 writer permutation metadata",
    )?;
    let metadata_ok = metadata_acceptance(
        &expected,
        None,
        Some(ShapeMetadata {
            extra: &extra,
            global: &global,
            grid: &writer_grid,
            permutation: &writer_perm,
            spatial_rank: N,
            width: T::WIDTH as u64,
            rule: ShapeRule::Global,
        }),
    )
    .is_ok();
    metadata_gate(comm, metadata_ok, None, "shape or writer provenance")?;
    Ok(())
}

/// Reports metadata that every rank already agreed must be absent.
///
/// The presence check is collective, so the decision itself adds no agreement;
/// keeping the variant in one helper keeps an agreed-present attribute from
/// being reported as a per-rank disagreement.
fn unexpected_metadata(field: &'static str) -> IoError {
    IoError::MetadataMismatch { field }
}

/// Classifies one attribute dataspace against the expected and maximum lengths.
///
/// `H5S_NULL` also reports rank zero but carries no value, so only an
/// `H5S_SCALAR` dataspace stands for a one-element attribute.
fn attribute_length(
    space: native::Hid,
    shape: &[hsize_t],
    expected_len: Option<usize>,
    max_len: usize,
) -> Result<usize, IoError> {
    let length = if shape.is_empty() {
        if native::space_is_scalar(space) {
            Ok(1usize)
        } else {
            Err(unexpected_metadata("HDF5 attribute type or shape"))
        }
    } else if shape.len() == 1 {
        usize::try_from(shape[0]).map_err(|_| IoError::InvalidFile {
            reason: "HDF5 attribute length",
        })
    } else {
        Err(unexpected_metadata("HDF5 attribute type or shape"))
    }?;
    if length <= max_len && expected_len.is_none_or(|expected| expected == length) {
        Ok(length)
    } else {
        Err(unexpected_metadata("HDF5 attribute type or shape"))
    }
}

fn read_attr_phase(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    expected_len: Option<usize>,
    max_len: usize,
    phase: &'static str,
) -> Result<Vec<u64>, IoError> {
    let exists_result = native::attr_exists(object, name);
    if let Err(agreement) = agree_phase(comm, exists_result.is_ok(), phase) {
        return Err(exists_result
            .err()
            .map(|code| hdf5_error("H5Aexists", code))
            .unwrap_or(agreement));
    }
    let exists = exists_result.expect("attribute-exists agreement");
    metadata_gate(comm, exists, None, "missing HDF5 attribute")?;

    let mut handles = AttrHandles::default();
    acquire!(comm, handles, attr, native::attr_open(object, name), phase);
    let attr = handles.attr.expect("attribute-open agreement");

    acquire!(comm, handles, datatype, native::attr_type(attr), phase);
    let datatype = handles.datatype.expect("attribute-type agreement");
    let type_ok = native::header_attribute_type_matches(datatype);
    if let Err(error) = metadata_gate(comm, type_ok, None, "HDF5 attribute type or shape") {
        return Err(attr_error(comm, &mut handles, error));
    }

    acquire!(comm, handles, space, native::attr_space(attr), phase);
    let space = handles.space.expect("attribute-space agreement");
    let shape_result = native::attr_shape(space);
    if let Err(agreement) = agree_phase(comm, shape_result.is_ok(), phase) {
        return Err(attr_error(
            comm,
            &mut handles,
            shape_result
                .err()
                .map(|code| hdf5_error("H5Sget_simple_extent_dims", code))
                .unwrap_or(agreement),
        ));
    }
    let shape = shape_result.expect("attribute shape agreement");
    let length_result = attribute_length(space, &shape, expected_len, max_len);
    if let Err(error) = metadata_gate(
        comm,
        length_result.is_ok(),
        length_result.as_ref().err().cloned(),
        "HDF5 attribute type or shape",
    ) {
        return Err(attr_error(comm, &mut handles, error));
    }
    let length = length_result.expect("attribute length agreement");
    let byte_len = length.checked_mul(8).ok_or(IoError::SizeLimit {
        what: "HDF5 attribute bytes",
    });
    let mut bytes = Vec::new();
    let mut values = Vec::new();
    let allocation = match &byte_len {
        Ok(byte_len) => bytes
            .try_reserve_exact(*byte_len)
            .and_then(|_| values.try_reserve_exact(length))
            .map_err(|_| IoError::AllocationFailed {
                requested: *byte_len,
            }),
        Err(error) => Err(error.clone()),
    };
    if let Err(agreement) = agree_phase(comm, allocation.is_ok(), "HDF5 attribute allocation") {
        return Err(attr_error(
            comm,
            &mut handles,
            allocation.err().unwrap_or(agreement),
        ));
    }
    bytes.resize(byte_len.expect("attribute byte length agreement"), 0);

    acquire!(
        comm,
        handles,
        memory,
        native::type_copy(*hdf5_metno::globals::H5T_STD_U64LE),
        phase
    );
    let memory = handles.memory.expect("attribute memory-type agreement");
    let code = native::attr_read(attr, memory, &mut bytes);
    if let Err(agreement) = agree_phase(comm, code >= 0, phase) {
        return Err(attr_error(
            comm,
            &mut handles,
            if code < 0 {
                hdf5_error("H5Aread", code)
            } else {
                agreement
            },
        ));
    }
    // `values` was reserved and bytes have an exact validated length, so this
    // decode cannot allocate or fail after the read agreement.
    for chunk in bytes.as_chunks::<8>().0 {
        values.push(u64::from_le_bytes(*chunk));
    }
    finish_attr_handles(comm, &mut handles);
    Ok(values)
}

/// Catalog flavor for the shared leaf reader: error phases and the accepted
/// shape rule differ, while the attribute order and checks are identical.
#[derive(Clone, Copy)]
pub(crate) enum LeafCatalogKind {
    Parallel,
    Session,
}

struct LeafPhases {
    attr: &'static str,
    metadata: &'static str,
    extra_exists: &'static str,
    extra_absent: &'static str,
    shape: &'static str,
    native_shape: &'static str,
    dataspace: &'static str,
    actual_shape: &'static str,
    compare_shape: &'static str,
    datatype: &'static str,
    datatype_query: &'static str,
    datatype_match: &'static str,
    provenance: &'static str,
}

const PARALLEL_LEAF_PHASES: LeafPhases = LeafPhases {
    attr: "HDF5 catalog attribute",
    metadata: "HDF5 catalog metadata",
    extra_exists: "HDF5 catalog extra shape",
    extra_absent: "HDF5 catalog extra shape",
    shape: "HDF5 catalog shape or provenance",
    native_shape: "HDF5 catalog native shape bounds",
    dataspace: "HDF5 catalog dataset space",
    actual_shape: "HDF5 catalog dataset shape",
    compare_shape: "HDF5 catalog dataset shape",
    datatype: "HDF5 catalog datatype",
    datatype_query: "HDF5 catalog datatype query",
    datatype_match: "HDF5 catalog datatype",
    provenance: "HDF5 catalog provenance allocation",
};

const SESSION_LEAF_PHASES: LeafPhases = LeafPhases {
    attr: "session catalog attribute",
    metadata: "session catalog scalar metadata",
    extra_exists: "session extra metadata",
    extra_absent: "session absent extra shape",
    shape: "session catalog shape and provenance",
    native_shape: "session catalog shape",
    dataspace: "session catalog dataspace",
    actual_shape: "session catalog shape query",
    compare_shape: "session catalog shape",
    datatype: "session catalog datatype",
    datatype_query: "session catalog datatype",
    datatype_match: "session catalog datatype match",
    provenance: "session provenance allocation",
};

enum ExpectedDatasetShape {
    AgreedNative(Vec<hsize_t>),
    DirectLogical,
}

impl LeafCatalogKind {
    fn phases(self) -> &'static LeafPhases {
        match self {
            Self::Parallel => &PARALLEL_LEAF_PHASES,
            Self::Session => &SESSION_LEAF_PHASES,
        }
    }
    fn rule(self) -> ShapeRule {
        match self {
            Self::Parallel => ShapeRule::Bytes,
            Self::Session => ShapeRule::BytesFromWidth,
        }
    }
    fn descriptor_agree(
        self,
        comm: &mpi::topology::CartesianCommunicator,
        bytes: &[u8],
    ) -> Result<(), IoError> {
        match self {
            Self::Parallel => crate::mpi_io::agree_bytes(comm, bytes),
            Self::Session => crate::mpi_io::agree_bytes(comm, bytes).map_err(|_| {
                IoError::CollectivePrecondition {
                    phase: "session descriptor agreement",
                }
            }),
        }
    }
    fn agree_scalar_and_ranks(
        self,
        comm: &mpi::topology::CartesianCommunicator,
        scalar_ok: bool,
        nvals: u64,
        erank: u64,
    ) -> Result<(), IoError> {
        match self {
            Self::Parallel => {
                agree_phase(comm, scalar_ok, "HDF5 catalog scalar type")?;
                let ranks = usize::try_from(nvals).is_ok() && usize::try_from(erank).is_ok();
                agree_phase(comm, ranks, "HDF5 catalog rank conversion")
            }
            Self::Session => Ok(()),
        }
    }
    fn prepare_native_shape(
        self,
        comm: &mpi::topology::CartesianCommunicator,
        global: &[u64],
        extra: &[u64],
        phases: &LeafPhases,
    ) -> Result<ExpectedDatasetShape, IoError> {
        match self {
            Self::Parallel => {
                let shape = crate::format::native_axes(global, extra).map(|axis| axis.extent);
                let converted: Result<Vec<hsize_t>, _> = shape.map(hsize_t::try_from).collect();
                agree_phase(comm, converted.is_ok(), phases.native_shape)?;
                Ok(ExpectedDatasetShape::AgreedNative(
                    converted.expect("agreed native shape"),
                ))
            }
            Self::Session => Ok(ExpectedDatasetShape::DirectLogical),
        }
    }
    fn agree_datatype_query(
        self,
        comm: &mpi::topology::CartesianCommunicator,
        query_ok: bool,
        datatype_matches: bool,
        phases: &LeafPhases,
    ) -> Result<(), IoError> {
        match self {
            Self::Parallel => {
                agree_phase(comm, query_ok, phases.datatype_query)?;
                crate::mpi_io::agree_bytes(comm, &[u8::from(datatype_matches)])
            }
            Self::Session => Ok(()),
        }
    }
    fn provenance_allocation_error(self, requested: usize, phases: &LeafPhases) -> IoError {
        match self {
            Self::Parallel => IoError::AllocationFailed { requested },
            Self::Session => IoError::CollectivePrecondition {
                phase: phases.provenance,
            },
        }
    }
}

/// The name a catalog leaf reports. Parallel named reads decode the hex link
/// and verify the original-name attribute; the session reports its tree path.
pub(crate) enum LeafName<'a> {
    None,
    Path(String),
    HexLink(&'a [u8]),
}

/// Reads one leaf's ten metadata attributes and validates rank, commit, shape,
/// dataspace and datatype. Both catalog readers call this one function; the
/// reported name, shape rule and error phases differ, and the parallel catalog
/// adds its scalar, native-shape and datatype agreements.
pub(crate) fn read_leaf_metadata(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    dataset: native::Hid,
    resources: &mut Hdf5Resources,
    name: LeafName<'_>,
    kind: LeafCatalogKind,
) -> Result<DatasetInfo, crate::catalog::CatalogError> {
    let phases = kind.phases();
    macro_rules! attr {
        ($attribute:expr) => {
            attr!($attribute, 0, 0)
        };
        ($attribute:expr, $n:expr, $er:expr) => {{
            let (expected, max) = $attribute.read_len($n, $er);
            read_agreed_attr_phase(
                comm,
                dataset,
                $attribute.name(),
                expected,
                max,
                phases.attr,
                |comm, bytes| kind.descriptor_agree(comm, bytes),
            )?
        }};
    }
    let version = attr!(Attribute::Version);
    let commit = attr!(Attribute::Commit);
    let nvals = attr!(Attribute::Rank);
    let typ = attr!(Attribute::TypeCode);
    let width = attr!(Attribute::Width);
    let erank = attr!(Attribute::ExtraRank);
    let scalar_result = ScalarType::decode(typ[0], width[0]);
    // Like the read path, a retired code in a v4 header is reported on every
    // rank before the next collective rather than as a metadata mismatch.
    if Metadata::version_only().matches(Attribute::Version, &version)
        && crate::format::is_retired_scalar_code(typ[0])
    {
        return Err(crate::catalog::CatalogError::Io(
            IoError::UnsupportedScalar { code: typ[0] },
        ));
    }
    kind.agree_scalar_and_ranks(comm, scalar_result.is_some(), nvals[0], erank[0])?;
    let metadata = Metadata::version_only();
    let metadata_ok = metadata.matches(Attribute::Version, &version)
        && metadata_acceptance(&metadata, Some(commit[0]), None).is_ok()
        && nvals[0] > 0
        && rank_in_range(nvals[0])
        && rank_in_range(erank[0])
        && combined_rank_in_range(nvals[0], erank[0])
        && scalar_result.is_some();
    agree_phase(comm, metadata_ok, phases.metadata)?;
    let scalar = scalar_result.expect("agreed scalar type");
    let n = usize::try_from(nvals[0]).expect("agreed spatial rank");
    let er = usize::try_from(erank[0]).expect("agreed extra rank");
    let extra = if Attribute::ExtraShape.present(er) {
        attr!(Attribute::ExtraShape, n, er)
    } else {
        let exists = attribute_exists_phase(
            comm,
            dataset,
            Attribute::ExtraShape.name(),
            phases.extra_exists,
        )?;
        agree_phase(comm, !exists, phases.extra_absent)?;
        Vec::new()
    };
    let global = attr!(Attribute::GlobalShape, n, er);
    let grid = attr!(Attribute::WriterGrid, n, er);
    let perm = attr!(Attribute::WriterPermutation, n, er);
    let shape_ok = metadata_acceptance(
        &metadata,
        None,
        Some(ShapeMetadata {
            extra: &extra,
            global: &global,
            grid: &grid,
            permutation: &perm,
            spatial_rank: n,
            width: scalar.width() as u64,
            rule: kind.rule(),
        }),
    )
    .is_ok();
    agree_phase(comm, shape_ok, phases.shape)?;
    let expected = kind.prepare_native_shape(comm, &global, &extra, phases)?;
    let (space, error) = local_handle_phase(comm, native::dataset_space(dataset), phases.dataspace);
    resources.file_space = space;
    if let Some(error) = error {
        return Err(error.into());
    }
    let actual = catalog_query(
        comm,
        native::space_shape(resources.file_space.expect("agreed file space")),
        phases.actual_shape,
        "H5Sget_simple_extent_dims",
    )?;
    match expected {
        ExpectedDatasetShape::AgreedNative(expected) => {
            let actual_bytes: Vec<u8> = actual.iter().flat_map(|x| x.to_le_bytes()).collect();
            crate::mpi_io::agree_bytes(comm, &actual_bytes)?;
            agree_phase(comm, actual == expected, phases.compare_shape)?;
        }
        ExpectedDatasetShape::DirectLogical => {
            let same = actual.len() == global.len() + extra.len()
                && crate::format::native_axes(&global, &extra)
                    .zip(actual.iter())
                    .all(|(logical, &native)| logical.extent == native);
            agree_phase(comm, same, phases.compare_shape)?;
        }
    }
    let (datatype, error) =
        local_handle_phase(comm, native::dataset_type(dataset), phases.datatype);
    resources.datatype = datatype;
    if let Some(error) = error {
        return Err(error.into());
    }
    let matches = native::type_matches(
        resources.datatype.expect("agreed datatype"),
        scalar.code(),
        scalar.width(),
        duplicate,
    );
    let datatype_matches = matches!(matches, Ok(true));
    kind.agree_datatype_query(comm, matches.is_ok(), datatype_matches, phases)?;
    agree_phase(comm, datatype_matches, phases.datatype_match)?;
    let name = match name {
        LeafName::None => None,
        LeafName::Path(path) => Some(path),
        LeafName::HexLink(link) => {
            let link_ok = !link.is_empty()
                && link.len() % 2 == 0
                && link.len() <= MAX_NAME * 2
                && link
                    .iter()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b));
            agree_phase(comm, link_ok, "HDF5 catalog named link")?;
            let decoded_len = link.len() / 2;
            let mut decoded = Vec::new();
            let reserve = decoded.try_reserve_exact(decoded_len);
            if let Err(error) = agree_phase(comm, reserve.is_ok(), "HDF5 catalog name allocation") {
                return Err(crate::catalog::CatalogError::Io(
                    reserve
                        .err()
                        .map(|_| IoError::AllocationFailed {
                            requested: decoded_len,
                        })
                        .unwrap_or(error),
                ));
            }
            for p in link.as_chunks::<2>().0 {
                let hi = if p[0] <= b'9' {
                    p[0] - b'0'
                } else {
                    p[0] - b'a' + 10
                };
                let lo = if p[1] <= b'9' {
                    p[1] - b'0'
                } else {
                    p[1] - b'a' + 10
                };
                decoded.push((hi << 4) | lo);
            }
            let original = read_original_name(comm, dataset, "HDF5 catalog original name")?;
            crate::mpi_io::agree_bytes(comm, &original)?;
            let original_ok = valid_name_bytes(&original) && original == decoded;
            agree_phase(comm, original_ok, "HDF5 catalog original name")?;
            Some(String::from_utf8(decoded).expect("UTF-8 name agreement"))
        }
    };
    let provenance_len = (grid.len() + perm.len())
        .checked_mul(8)
        .ok_or(IoError::SizeLimit {
            what: "catalog provenance",
        })?;
    let mut provenance = Vec::new();
    crate::mpi_io::reserve_agreed_with(
        comm,
        &mut provenance,
        provenance_len,
        phases.provenance,
        |requested| kind.provenance_allocation_error(requested, phases),
    )
    .map_err(crate::catalog::CatalogError::Io)?;
    provenance.clear();
    for &x in grid.iter().chain(perm.iter()) {
        provenance.extend_from_slice(&x.to_le_bytes());
    }
    Ok(DatasetInfo {
        name,
        scalar_type: scalar,
        global_shape: global,
        extra_shape: extra,
        provenance,
    })
}

#[allow(clippy::too_many_arguments)]
fn read_agreed_attr_phase<A>(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    expected_len: Option<usize>,
    max_len: usize,
    phase: &'static str,
    agree: A,
) -> Result<Vec<u64>, IoError>
where
    A: FnOnce(&mpi::topology::CartesianCommunicator, &[u8]) -> Result<(), IoError>,
{
    let values = read_attr_phase(comm, object, name, expected_len, max_len, phase)?;
    let mut bytes = [0u8; MAX_PROTOCOL_RANK * 8];
    for (slot, value) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(&values) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    agree(comm, &bytes[..values.len() * 8])?;
    Ok(values)
}

fn attribute_exists_phase(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    phase: &'static str,
) -> Result<bool, IoError> {
    let result = native::attr_exists(object, name);
    if let Err(agreement) = agree_phase(comm, result.is_ok(), phase) {
        return Err(result
            .err()
            .map(|code| hdf5_error("H5Aexists", code))
            .unwrap_or(agreement));
    }
    collective_bool(comm, result.expect("attribute-exists agreement"), phase)
}

/// Requires an attribute to be absent on every rank after agreeing the native
/// existence query itself. A mixed presence result is the same
/// `MetadataMismatch` field as an agreed-present attribute, so no rank keeps a
/// different public variant.
pub(crate) fn attribute_absent_phase(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    phase: &'static str,
    field: &'static str,
) -> Result<(), IoError> {
    let result = native::attr_exists(object, name);
    if let Err(agreement) = agree_phase(comm, result.is_ok(), phase) {
        return Err(result
            .err()
            .map(|code| hdf5_error("H5Aexists", code))
            .unwrap_or(agreement));
    }
    metadata_gate(
        comm,
        !result.expect("attribute-exists agreement"),
        None,
        field,
    )
}

fn cleanup_comm_only(
    comm: &mpi::topology::CartesianCommunicator,
    mut duplicate: CommGuard,
    primary: IoError,
) -> IoError {
    let code = ffi::comm_free(&mut duplicate.raw);
    close_agreed(comm, code == 0, "MPI_Comm_free unrecoverable native handle");
    primary
}

fn cleanup_ready(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: CommGuard,
    file: native::Hid,
    resources: Hdf5Resources,
    primary: IoError,
) -> IoError {
    finish_hdf5(comm, duplicate, file, resources);
    primary
}

fn finish_hdf5(
    comm: &mpi::topology::CartesianCommunicator,
    mut duplicate: CommGuard,
    file: native::Hid,
    mut resources: Hdf5Resources,
) {
    close_hdf5_resources(comm, &mut resources);
    let mut file_id = file;
    let file_code = native::file_close(&mut file_id);
    // H5Fclose is collective in the parallel build. Do not free the
    // communicator after a mixed/all-failed close while a file handle may
    // still reference it.
    close_agreed(comm, file_code >= 0, "H5Fclose unrecoverable native handle");

    let comm_code = ffi::comm_free(&mut duplicate.raw);
    // The duplicate may be null or indeterminate after MPI_Comm_free; only the
    // original topology communicator is a valid fail-stop path.
    close_agreed(
        comm,
        comm_code == 0,
        "MPI_Comm_free unrecoverable native handle",
    );
}

/// Closes the eight native handles one HDF5 operation may own. The single API
/// and the session share this order so a new handle is added in one place.
pub(super) fn close_hdf5_resources(
    comm: &mpi::topology::CartesianCommunicator,
    resources: &mut Hdf5Resources,
) {
    close_optional(comm, &mut resources.xfer, native::plist_close, "H5Pclose");
    close_optional(comm, &mut resources.dcpl, native::plist_close, "H5Pclose");
    close_optional(
        comm,
        &mut resources.mem_space,
        native::dataspace_close,
        "H5Sclose(memory)",
    );
    close_optional(
        comm,
        &mut resources.file_space,
        native::dataspace_close,
        "H5Sclose(file)",
    );
    close_optional(
        comm,
        &mut resources.datatype,
        native::type_close,
        "H5Tclose",
    );
    close_optional(
        comm,
        &mut resources.dataspace,
        native::dataspace_close,
        "H5Sclose(dataset)",
    );
    close_optional(
        comm,
        &mut resources.dataset,
        native::dataset_close,
        "H5Dclose",
    );
    close_optional(comm, &mut resources.group, native::group_close, "H5Gclose");
}

fn close_optional(
    comm: &mpi::topology::CartesianCommunicator,
    slot: &mut Option<native::Hid>,
    close: fn(&mut native::Hid) -> i32,
    operation: &'static str,
) {
    let code = slot.as_mut().map_or(0, close);
    // Retain the failed handle and stop instead of dropping a still-live native
    // object or continuing toward communicator/file cleanup.
    close_agreed(comm, code >= 0, operation);
    slot.take();
}

fn phase_code(
    comm: &mpi::topology::CartesianCommunicator,
    code: i32,
    phase: &'static str,
) -> Result<(), IoError> {
    if let Err(agreement) = agree_phase(comm, code >= 0, phase) {
        Err(if code < 0 {
            hdf5_error(phase, code)
        } else {
            agreement
        })
    } else if code < 0 {
        Err(hdf5_error(phase, code))
    } else {
        Ok(())
    }
}

/// Agrees one local metadata decision and returns the same public variant on
/// every rank.
///
/// `ok` is this rank's decision and `error` its own metadata error, if any. The
/// agreement sees both min and max. A mixed result is `MetadataMismatch` on
/// every rank; only an all-rank failure keeps this rank's own error.
fn metadata_gate(
    comm: &mpi::topology::CartesianCommunicator,
    ok: bool,
    error: Option<IoError>,
    field: &'static str,
) -> Result<(), IoError> {
    let (all_ok, mixed) = collective_state(comm, ok);
    if all_ok {
        return Ok(());
    }
    if mixed {
        return Err(IoError::MetadataMismatch { field });
    }
    Err(error.unwrap_or(IoError::MetadataMismatch { field }))
}

fn collective_bool(
    comm: &mpi::topology::CartesianCommunicator,
    value: bool,
    phase: &'static str,
) -> Result<bool, IoError> {
    let (all_true, mixed) = collective_state(comm, value);
    if mixed {
        Err(IoError::CollectivePrecondition { phase })
    } else {
        Ok(all_true)
    }
}

fn to_permutation_values<const N: usize>(
    values: &[pencil_array::SpatialAxis; N],
) -> Result<Vec<u64>, IoError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(N)
        .map_err(|_| IoError::AllocationFailed {
            requested: N * std::mem::size_of::<u64>(),
        })?;
    for axis in values {
        result.push(u64::try_from(axis.index()).map_err(|_| IoError::SizeLimit {
            what: "HDF5 permutation",
        })?);
    }
    Ok(result)
}

/// Packs one view and builds its layout, agreeing the combined preparation
/// failure once. The single write API and the session share this order.
fn prepare_write<T: IoElement, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<(Vec<u8>, H5Layout), IoError> {
    let packed_result = pack_view(view);
    let layout_result = build_layout(
        view.pencil().global_shape(),
        view.extra_shape().dimensions(),
        &view.local_spatial_shape(),
        view.pencil().local_ranges(),
        view.len(),
    );
    let prep_error = first_error2(&packed_result, &layout_result);
    if let Err(agreement) = agree_phase(comm, prep_error.is_none(), "HDF5 write preparation") {
        return Err(prep_error.unwrap_or(agreement));
    }
    Ok((
        packed_result.expect("HDF5 preparation agreement established"),
        layout_result.expect("HDF5 preparation agreement established"),
    ))
}

/// Builds the read layout and reserves the byte staging, agreeing the combined
/// preparation failure once. The single read API and the session share it.
fn prepare_read_staging<T: IoElement, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    view: &PencilArrayViewMut<'_, T, N, M>,
    extra: &[usize],
    len: usize,
    staging: &mut Vec<u8>,
) -> Result<H5Layout, IoError> {
    let layout_result = build_layout(
        view.pencil().global_shape(),
        extra,
        &view.local_spatial_shape(),
        view.pencil().local_ranges(),
        len,
    );
    let bytes = len.checked_mul(T::WIDTH).ok_or(IoError::SizeLimit {
        what: "HDF5 staging bytes",
    });
    let staging_result = match bytes {
        Ok(bytes) => staging
            .try_reserve_exact(bytes)
            .map(|_| bytes)
            .map_err(|_| IoError::AllocationFailed { requested: bytes }),
        Err(error) => Err(error),
    };
    let prep_error = first_error2(&layout_result, &staging_result);
    if let Err(agreement) = agree_phase(comm, prep_error.is_none(), "HDF5 read preparation") {
        return Err(prep_error.unwrap_or(agreement));
    }
    let layout = layout_result.expect("HDF5 preparation agreement established");
    staging.resize(
        staging_result.expect("HDF5 preparation agreement established"),
        0,
    );
    Ok(layout)
}

fn build_layout<const N: usize>(
    global: &[usize; N],
    extra: &[usize],
    local: &[usize; N],
    ranges: &[Range<usize>; N],
    local_elements: usize,
) -> Result<H5Layout, IoError> {
    let rank = extra
        .len()
        .checked_add(N)
        .ok_or(IoError::SizeLimit { what: "HDF5 rank" })?;
    if rank == 0 || rank > MAX_PROTOCOL_RANK {
        return Err(IoError::SizeLimit { what: "HDF5 rank" });
    }
    if rank > hdf5_metno_sys::h5s::H5S_MAX_RANK as usize {
        return Err(IoError::SizeLimit { what: "HDF5 rank" });
    }
    let mut global_dims = Vec::new();
    let mut local_dims = Vec::new();
    let mut starts = Vec::new();
    let mut block = Vec::new();
    for vector in [&mut global_dims, &mut local_dims, &mut starts, &mut block] {
        vector
            .try_reserve_exact(rank)
            .map_err(|_| IoError::AllocationFailed {
                requested: rank * std::mem::size_of::<hsize_t>(),
            })?;
    }
    // HDF5 C order runs the last dataspace axis fastest, while the logical
    // payload is `[spatial..., extra...]` column-major; the shared
    // `native_axes` walk reverses every logical axis once.
    for axis in crate::format::native_axes(global, extra) {
        global_dims.push(to_hsize(axis.extent)?);
        match axis.spatial {
            Some(spatial) => {
                local_dims.push(to_hsize(local[spatial])?);
                starts.push(to_hsize(ranges[spatial].start)?);
                block.push(to_hsize(ranges[spatial].len())?);
            }
            None => {
                local_dims.push(to_hsize(axis.extent)?);
                starts.push(0);
                block.push(to_hsize(axis.extent)?);
            }
        }
    }
    let empty = local_elements == 0 || extra.contains(&0);
    Ok(H5Layout {
        global: global_dims,
        local: local_dims,
        starts,
        block,
        empty,
    })
}

struct H5Layout {
    global: Vec<hsize_t>,
    local: Vec<hsize_t>,
    starts: Vec<hsize_t>,
    block: Vec<hsize_t>,
    empty: bool,
}

impl H5Layout {
    /// The memory dataspace rule shared by the write and read paths.
    ///
    /// An empty rank whose dataset has no zero extent keeps the global memory
    /// dataspace; every other rank and empty dataset uses the local one.
    fn memory_dataspace(&self) -> Result<native::Hid, i32> {
        if self.empty && !self.global.contains(&0) {
            native::dataspace_simple(&self.global)
        } else {
            native::dataspace_simple(&self.local)
        }
    }

    /// True when the dataset has a zero extent, so the payload transfer is
    /// skipped identically on the write and read paths.
    fn has_zero_extent(&self) -> bool {
        self.global.contains(&0)
    }
}

/// Agrees a session descriptor under the session bound and error phase.
fn agree_session_descriptor(
    comm: &mpi::topology::CartesianCommunicator,
    bytes: &[u8],
) -> Result<(), IoError> {
    agree_phase(
        comm,
        bytes.len() <= crate::MAX_DESCRIPTOR_BYTES,
        "session descriptor bound",
    )?;
    crate::mpi_io::agree_bytes(comm, bytes).map_err(|_| IoError::CollectivePrecondition {
        phase: "session descriptor agreement",
    })
}

/// Converts one path and agrees its rules; `content_agreed` skips the bound and
/// content agreements when a prior descriptor agreement already covered them.
///
/// `path_bytes` is the only byte conversion, so the single, named, catalog and
/// session entry points accept and reject the same path. Without a prior
/// descriptor agreement the path is a session descriptor: the non-empty/NUL
/// rule keeps the caller's `phase`, the non-Unix encoding agreement reuses the
/// `path_bytes` result, and the 64 KiB `max_len` bound and the one content
/// agreement use the baseline session descriptor phases, so the external
/// session name reports the same defects as a tree member path.
fn path_cstring(
    path: &Path,
    comm: &mpi::topology::CartesianCommunicator,
    phase: &'static str,
    max_len: usize,
    content_agreed: bool,
) -> Result<CString, IoError> {
    let bytes_result = crate::mpi_io::path_bytes(path);
    if content_agreed {
        let valid = bytes_result
            .as_ref()
            .is_ok_and(|bytes| !bytes.is_empty() && bytes.len() <= max_len && !bytes.contains(&0));
        if let Err(agreement) = agree_phase(comm, valid, phase) {
            return Err(match bytes_result {
                Ok(_) => agreement,
                Err(error) => error,
            });
        }
        let bytes = bytes_result.map_err(|_| IoError::InvalidPath)?;
        return CString::new(bytes).map_err(|_| IoError::InvalidPath);
    }
    // On platforms without an OS-string byte view the UTF-8 conversion failure
    // is agreed before the path validity agreement. This call owns that
    // agreement when no prior descriptor agreement covered the path, and the
    // `path_bytes` result is reused instead of converted twice.
    #[cfg(not(unix))]
    agree_phase(comm, bytes_result.is_ok(), "session file path encoding")?;
    let present = bytes_result
        .as_ref()
        .is_ok_and(|bytes| !bytes.is_empty() && !bytes.contains(&0));
    if let Err(agreement) = agree_phase(comm, present, phase) {
        return Err(match bytes_result {
            Ok(_) => agreement,
            Err(error) => error,
        });
    }
    let bytes = bytes_result.map_err(|_| IoError::InvalidPath)?;
    agree_phase(comm, bytes.len() <= max_len, "session descriptor bound")?;
    crate::mpi_io::agree_bytes(comm, bytes).map_err(|_| IoError::CollectivePrecondition {
        phase: "session descriptor agreement",
    })?;
    CString::new(bytes).map_err(|_| IoError::InvalidPath)
}

fn to_hsize(value: usize) -> Result<hsize_t, IoError> {
    hsize_t::try_from(value).map_err(|_| IoError::SizeLimit {
        what: "HDF5 dimension",
    })
}

fn cstr(bytes: &[u8]) -> &CStr {
    CStr::from_bytes_with_nul(bytes).expect("HDF5 name is NUL terminated")
}

fn hdf5_error(operation: &'static str, code: i32) -> IoError {
    IoError::Native {
        operation,
        code: i64::from(code),
    }
}

fn catalog_agree_bytes(
    comm: &mpi::topology::CartesianCommunicator,
    bytes: &[u8],
) -> Result<(), crate::catalog::CatalogError> {
    crate::catalog::agree_bytes(comm, bytes)
}

fn catalog_valid(
    comm: &mpi::topology::CartesianCommunicator,
    valid: bool,
    phase: &'static str,
) -> Result<(), crate::catalog::CatalogError> {
    agree_phase(comm, valid, phase).map_err(crate::catalog::CatalogError::Io)
}

/// Agrees a native query result before deciding its error, so a mixed native
/// failure is the agreement error on every rank.
fn catalog_query<T>(
    comm: &mpi::topology::CartesianCommunicator,
    result: Result<T, i32>,
    phase: &'static str,
    operation: &'static str,
) -> Result<T, crate::catalog::CatalogError> {
    agree_phase(comm, result.is_ok(), phase).map_err(crate::catalog::CatalogError::Io)?;
    result.map_err(|code| crate::catalog::CatalogError::Io(hdf5_error(operation, code)))
}

pub(crate) fn inspect_catalog(
    path: &Path,
    comm: &mpi::topology::CartesianCommunicator,
) -> Result<Vec<crate::catalog::DatasetInfo>, crate::catalog::CatalogError> {
    use crate::catalog::CatalogError;
    // `read_hdf5_catalog` agreed the path before opening the file, so this
    // conversion keeps the shared path rules without a second content
    // agreement.
    let path = path_cstring(
        path,
        comm,
        "HDF5 path preparation",
        crate::MAX_DESCRIPTOR_BYTES,
        true,
    )
    .map_err(CatalogError::Io)?;
    let (duplicate, file) =
        open_hdf5_comm(comm, &path, &[], false, false).map_err(CatalogError::Io)?;
    let mut resources = Hdf5Resources::default();
    let result = (|| {
        let mut out = Vec::new();
        let mut groups = Vec::new();
        let reserve = groups.try_reserve_exact(2);
        if let Err(e) = agree_phase(
            comm,
            reserve.is_ok(),
            "HDF5 catalog group collection allocation",
        ) {
            return Err(CatalogError::Io(
                reserve
                    .err()
                    .map(|_| IoError::AllocationFailed { requested: 2 })
                    .unwrap_or(e),
            ));
        }
        for group_name in [cstr(GROUP_NAME), cstr(NAMED_GROUP)] {
            let exists = catalog_query(
                comm,
                native::link_exists(file, group_name),
                "HDF5 catalog group link query",
                "HDF5 catalog group link query",
            )?;
            catalog_agree_bytes(comm, &[u8::from(exists)])?;
            if exists {
                let is_group = catalog_query(
                    comm,
                    native::link_is_hard_and_type(file, group_name, native::LinkObjectType::Group),
                    "HDF5 catalog group link type query",
                    "HDF5 catalog group link type query",
                )?;
                catalog_valid(comm, is_group, "HDF5 catalog group link type")?;
            }
            groups.push(exists);
        }
        catalog_valid(
            comm,
            groups.iter().any(|&x| x),
            "HDF5 catalog recognized group",
        )?;
        for (group_name, named) in [(cstr(GROUP_NAME), false), (cstr(NAMED_GROUP), true)] {
            if !groups[usize::from(named)] {
                continue;
            }
            let group = match collective_handle_phase(
                comm,
                native::group_open(file, group_name),
                "HDF5 catalog group open",
            ) {
                Ok(x) => x,
                Err(e) => return Err(CatalogError::Io(e)),
            };
            resources.group = Some(group);
            let count = catalog_query(
                comm,
                native::group_link_count(group),
                "HDF5 catalog link count",
                "H5Gget_info",
            )?;
            catalog_agree_bytes(comm, &count.to_le_bytes())?;
            catalog_valid(
                comm,
                count > 0 && count <= 65_536 && (named || count == 1),
                "HDF5 catalog link count validation",
            )?;
            for index in 0..count {
                let buf_len = if named {
                    MAX_NAME * 2 + 1
                } else {
                    MAX_NAME + 1
                };
                let mut buf = Vec::new();
                crate::mpi_io::reserve_agreed(
                    comm,
                    &mut buf,
                    buf_len,
                    "HDF5 catalog link-name allocation",
                )
                .map_err(CatalogError::Io)?;
                let nl = catalog_query(
                    comm,
                    native::link_name_by_idx(group, index, &mut buf),
                    "HDF5 catalog link name",
                    "H5Lget_name_by_idx",
                )?;
                if let Err(e) = agree_phase(
                    comm,
                    nl <= if named { MAX_NAME * 2 } else { MAX_NAME } && nl < buf.len(),
                    "HDF5 catalog link name validation",
                ) {
                    return Err(CatalogError::Io(e));
                }
                let link = &buf[..nl];
                catalog_agree_bytes(comm, link)?;
                catalog_valid(comm, named || link == b"data", "HDF5 catalog legacy link")?;
                let dname_result = CString::new(link);
                catalog_valid(comm, dname_result.is_ok(), "HDF5 catalog link name")?;
                let dname = dname_result.expect("link name agreement");
                let dataset_link = catalog_query(
                    comm,
                    native::link_is_hard_and_type(group, &dname, native::LinkObjectType::Dataset),
                    "HDF5 catalog dataset link query",
                    "HDF5 catalog dataset link query",
                )?;
                catalog_agree_bytes(comm, &[u8::from(dataset_link)])?;
                catalog_valid(comm, dataset_link, "HDF5 catalog dataset link")?;
                let dataset = match collective_handle_phase(
                    comm,
                    native::dataset_open(group, &dname),
                    "HDF5 catalog dataset open",
                ) {
                    Ok(x) => x,
                    Err(e) => return Err(CatalogError::Io(e)),
                };
                resources.dataset = Some(dataset);
                let name = if named {
                    LeafName::HexLink(link)
                } else {
                    LeafName::None
                };
                let info = read_leaf_metadata(
                    comm,
                    duplicate.raw,
                    dataset,
                    &mut resources,
                    name,
                    LeafCatalogKind::Parallel,
                )?;
                let reserve = out.try_reserve_exact(1);
                if let Err(e) =
                    agree_phase(comm, reserve.is_ok(), "HDF5 catalog collection allocation")
                {
                    return Err(CatalogError::Io(
                        reserve
                            .err()
                            .map(|_| IoError::AllocationFailed { requested: 1 })
                            .unwrap_or(e),
                    ));
                }
                out.push(info);
                close_optional(
                    comm,
                    &mut resources.datatype,
                    native::type_close,
                    "H5Tclose(catalog)",
                );
                close_optional(
                    comm,
                    &mut resources.file_space,
                    native::dataspace_close,
                    "H5Sclose(catalog)",
                );
                close_optional(
                    comm,
                    &mut resources.dataset,
                    native::dataset_close,
                    "H5Dclose(catalog)",
                );
            }
            close_optional(
                comm,
                &mut resources.group,
                native::group_close,
                "H5Gclose(catalog)",
            );
        }
        Ok(out)
    })();
    let agreement = agree_phase(comm, result.is_ok(), "HDF5 catalog validation");
    finish_hdf5(comm, duplicate, file, resources);
    match (result, agreement) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(CatalogError::Io(e)),
        (Ok(x), Ok(())) => Ok(x),
    }
}
