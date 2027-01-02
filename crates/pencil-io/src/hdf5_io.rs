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
use crate::hdf5_control_kernel;
use crate::hdf5_schema::{
    self, ATTR_COMMIT, Attribute, Metadata, ShapeMetadata, ShapeRule, accept_commit,
    metadata_acceptance,
};
use crate::mpi_io::{
    CommGuard, abort_unrecoverable, agree_local, agree_phase, close_agreed, collective_state,
    descriptor_agreement, duplicate_comm, finish_comm, post_marker_cleanup, post_read_cleanup,
    try_u64_values,
};
use crate::mpi_protocol_kernel::StoredScalarStatus;
use crate::schema_kernel::{combined_rank_in_range, rank_in_range};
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

macro_rules! attr_try {
    ($comm:expr, $handles:expr, $expr:expr) => {
        match $expr {
            Ok(value) => value,
            Err(error) => return Err(attr_error($comm, &mut $handles, error)),
        }
    };
}

macro_rules! acquire {
    ($comm:expr, $handles:expr, $field:ident, $call:expr, $phase:expr) => {
        attr_try!(
            $comm,
            $handles,
            store_local_handle($comm, &mut $handles.$field, $call, $phase)
        )
    };
}

macro_rules! close_handles {
    ($comm:expr, $owner:expr, $(($field:ident, $close:path, $label:literal)),+ $(,)?) => {
        $(close_optional($comm, &mut $owner.$field, $close, $label);)+
    };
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

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

/// Builds the hex link after the caller agreed the name. The small allocation
/// is still agreed collectively so a local failure cannot desynchronize ranks.
pub(crate) fn named_link_component<C: CommunicatorCollectives>(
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
    reserve_cap_agreed(comm, &mut hex, hex_len, "named link allocation")
        .map_err(NamedIoError::Io)?;
    crate::hdf5_control_kernel::push_hex_link(name.as_bytes(), &mut hex);
    hex.push(0);
    CString::from_vec_with_nul(hex).map_err(|_| NamedIoError::InvalidName)
}

fn named_dataset_link<T: IoElement, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    path: &Path,
    operation: u64,
    pencil: &pencil_array::Pencil<N, M>,
    extra: &[usize],
    name: &str,
    settings: Hdf5Settings<'_>,
) -> Result<CString, NamedIoError> {
    if !settings.agreement.descriptor_agreed() {
        descriptor_agreement(comm, path, operation, pencil, extra, T::CODE, T::WIDTH)?;
        if settings.explicit {
            crate::options::agree_decomposition(pencil)?;
        }
    }
    if settings.explicit {
        if settings.agreement.options_agreed() {
            agree_filter_capability(comm, settings)?;
        } else {
            validate_options(comm, settings, N + extra.len(), T::WIDTH)?;
        }
    }
    if !settings.agreement.descriptor_agreed() {
        crate::named_mpi::agree_name(comm, name)?;
    }
    named_link_component(comm, name)
}

fn preflight_hdf5<T: IoElement, R, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    path: &Path,
    operation: u64,
    pencil: &pencil_array::Pencil<N, M>,
    extra: &[usize],
    settings: Hdf5Settings<'_>,
    prepare: impl FnOnce() -> Result<(R, usize), IoError>,
) -> Result<(CString, R), IoError> {
    if !settings.agreement.descriptor_agreed() {
        descriptor_agreement(comm, path, operation, pencil, extra, T::CODE, T::WIDTH)?;
    }
    let path = descriptor_path(comm, path)?;
    let (prepared, rank) = prepare()?;
    if settings.explicit && !settings.agreement.descriptor_agreed() {
        crate::options::agree_decomposition(pencil)?;
    }
    if !settings.agreement.options_agreed() {
        validate_options(comm, settings, rank, T::WIDTH)?;
    }
    Ok((path, prepared))
}

fn with_open_hdf5<R>(
    comm: &mpi::topology::CartesianCommunicator,
    path: &CString,
    hints: &[(String, String)],
    write: bool,
    update: bool,
    body: impl FnOnce(ffi::MPI_Comm, native::Hid, &mut Hdf5Resources) -> R,
) -> Result<R, IoError> {
    let (duplicate, file) = open_hdf5_comm(comm, path, hints, write, update)?;
    let mut resources = Hdf5Resources::default();
    let out = body(duplicate.raw, file, &mut resources);
    finish_hdf5(comm, duplicate, file, resources);
    Ok(out)
}

const GROUP_NAME: &CStr = c"/pencil_io_v4";
const DATASET_NAME: &CStr = c"data";
const NAMED_GROUP: &CStr = c"/pencil_io_named_v4";
const NAME_ATTR: &CStr = c"pencil_io_original_name";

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
    write_hdf5_target(path, view, Hdf5Settings::default())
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
    let (path, (mut packed, layout)) = preflight_hdf5::<T, _, N, M>(
        comm,
        path.as_ref(),
        operation,
        view.pencil(),
        view.extra_shape().dimensions(),
        settings,
        || {
            let (packed, layout) = prepare_write(comm, &view)?;
            let rank = layout.global.len();
            Ok(((packed, layout), rank))
        },
    )?;

    with_open_hdf5(
        comm,
        &path,
        settings.hints,
        !update,
        update,
        |duplicate, opened, resources| {
            let group = collective_handle_phase(
                comm,
                if update {
                    native::group_open(opened, group_name)
                } else {
                    native::group_create(opened, group_name)
                },
                "HDF5 group create",
            )?;
            resources.group = Some(group);
            create_type_and_space_handles(
                comm,
                duplicate,
                resources,
                &layout,
                settings,
                T::CODE,
                T::WIDTH,
            )?;
            create_dataset_with_metadata(
                comm,
                duplicate,
                opened,
                resources,
                dataset_name,
                original_name,
                view.pencil(),
                view.extra_shape().dimensions(),
                T::CODE,
                T::WIDTH,
            )?;
            open_hyperslab_spaces(comm, resources, &layout)?;
            create_transfer_plist(comm, duplicate, resources, settings)?;
            write_payload_and_commit(comm, opened, resources, &layout, &mut packed)
        },
    )??;
    post_marker_cleanup(comm, inject_post_cleanup_failure)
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
        GROUP_NAME,
        DATASET_NAME,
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
    let link = named_dataset_link::<T, N, M>(
        comm,
        path,
        operation,
        view.pencil(),
        view.extra_shape().dimensions(),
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
        NAMED_GROUP,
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

pub(crate) fn check_named_absent(
    comm: &mpi::topology::CartesianCommunicator,
    path: &Path,
    link: &CStr,
    hints: &[(String, String)],
) -> Result<(), NamedIoError> {
    let pc = descriptor_path(comm, path)?;
    let exists = with_open_hdf5(comm, &pc, hints, false, true, |_, file, resources| {
        let group = collective_handle_phase(
            comm,
            native::group_open(file, NAMED_GROUP),
            "HDF5 named group open",
        )?;
        resources.group = Some(group);
        let exists_result = native::link_exists(group, link);
        agree_phase(comm, exists_result.is_ok(), "HDF5 named link query")?;
        exists_result.map_err(|c| hdf5_error("HDF5 named link query", c))
    })??;
    let (all_exist, mixed) = collective_state(comm, exists);
    match hdf5_control_kernel::classify_named_link_absence(all_exist, mixed) {
        hdf5_control_kernel::NamedLinkAbsence::Mixed => {
            Err(IoError::CollectiveDescriptorMismatch.into())
        }
        hdf5_control_kernel::NamedLinkAbsence::Duplicate => Err(NamedIoError::DuplicateName),
        hdf5_control_kernel::NamedLinkAbsence::Absent => Ok(()),
    }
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
fn read_named_impl<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    target: ReadTarget<'_, '_, T, N, M>,
    inject: bool,
    settings: Hdf5Settings<'_>,
    operation: u64,
) -> Result<(), NamedIoError> {
    let comm = target.pencil().topology().communicator();
    let link = named_dataset_link::<T, N, M>(
        comm,
        path,
        operation,
        target.pencil(),
        target.extra(),
        name,
        settings,
    )?;
    read_hdf5_inner(
        path,
        target,
        inject,
        NAMED_GROUP,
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

/// Writes a prepared HDF5 target (single view or collection, default or explicit controls).
pub(crate) fn write_hdf5_target<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    let operation = if settings.explicit {
        OP_OPTIONS_WRITE_HDF5
    } else {
        OP_WRITE_HDF5
    };
    write_hdf5_inner(
        path,
        view,
        false,
        GROUP_NAME,
        DATASET_NAME,
        false,
        None,
        operation,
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
    read_hdf5_target(path, ReadTarget::Single(view), Hdf5Settings::default())
}

pub(crate) fn read_hdf5_target<P, T, const N: usize, const M: usize>(
    path: P,
    target: ReadTarget<'_, '_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    let operation = if settings.explicit {
        OP_OPTIONS_READ_HDF5
    } else {
        OP_READ_HDF5
    };
    read_hdf5_inner(
        path,
        target,
        false,
        GROUP_NAME,
        DATASET_NAME,
        None,
        operation,
        settings,
    )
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
    let mut staging = target.take_staging();
    let comm = target.pencil().topology().communicator();
    let (path, layout) = preflight_hdf5::<T, _, N, M>(
        comm,
        path.as_ref(),
        operation,
        target.pencil(),
        target.extra(),
        settings,
        || {
            let layout = prepare_read_staging(
                comm,
                target.first(),
                target.extra(),
                target.len(),
                &mut staging,
            )?;
            let rank = layout.global.len();
            Ok((layout, rank))
        },
    )?;

    let plan = with_open_hdf5(
        comm,
        &path,
        settings.hints,
        false,
        false,
        |duplicate, opened, resources| {
            let group = collective_handle_phase(
                comm,
                native::group_open(opened, group_name),
                "HDF5 group open",
            )?;
            resources.group = Some(group);
            if expected_name.is_some() {
                let exists = native::link_exists(group, dataset_name);
                agree_phase(comm, exists.is_ok(), "HDF5 named lookup")?;
                let present = exists.expect("named lookup agreed");
                metadata_gate(comm, present, None, "named dataset missing")?;
            }
            read_dataset_and_prepare::<T, _, N, M>(
                comm,
                duplicate,
                resources,
                group,
                dataset_name,
                expected_name,
                target.pencil(),
                target.extra(),
                &layout,
                &mut staging,
                settings,
                |staged| target.prepare(staged),
            )
        },
    )??;
    post_read_cleanup(comm, inject_post_cleanup_failure)?;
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
        GROUP_NAME,
        DATASET_NAME,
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
    chunks: Option<&[hsize_t]>,
    resources: &mut Hdf5Resources,
) -> Result<(), IoError> {
    let Some(chunks) = chunks else {
        return Ok(());
    };
    let dcpl = store_local_handle(
        comm,
        &mut resources.dcpl,
        native::plist_create(*hdf5_metno::globals::H5P_DATASET_CREATE),
        "HDF5 dataset-create property list",
    )?;
    phase_code(
        comm,
        native::dcpl_set_chunk(dcpl, chunks),
        "HDF5 chunk layout",
    )?;
    if settings.shuffle {
        phase_code(comm, native::plist_set_shuffle(dcpl), "HDF5 shuffle filter")?;
    }
    if let Some(level) = settings.deflate {
        phase_code(
            comm,
            native::plist_set_deflate(dcpl, u32::from(level)),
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

const _: () =
    assert!(hdf5_control_kernel::HDF5_MAX_RANK == hdf5_metno_sys::h5s::H5S_MAX_RANK as usize);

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
    let chunks = settings.chunks.unwrap_or(&[]);
    let valid = hdf5_control_kernel::validate_hdf5_controls(
        settings.chunks.is_some(),
        chunks,
        rank,
        width,
        settings.shuffle,
        settings.deflate.is_some(),
        settings.deflate.unwrap_or(0),
        settings.collective,
    );
    agree_phase(comm, valid, "HDF5 filter/chunk validation")?;
    let mut extra = [0u64; crate::MAX_PROTOCOL_RANK + 5];
    let Ok(len) = hdf5_control_kernel::encode_hdf5_control_words(
        chunks,
        settings.shuffle,
        settings.deflate.is_some(),
        settings.deflate.unwrap_or(0),
        &mut extra,
    ) else {
        unreachable!("validated chunks fit the control words");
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

fn prepare_hdf5_fapl(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    hints: &[(String, String)],
) -> Result<native::Hid, IoError> {
    let mut fapl = None;
    let id = match store_local_handle(
        comm,
        &mut fapl,
        native::plist_create(*hdf5_metno::globals::H5P_FILE_ACCESS),
        "HDF5 file-access property-list create",
    ) {
        Ok(id) => id,
        Err(error) => return Err(cleanup_fapl(comm, fapl, error)),
    };
    let info = if hints.is_empty() {
        None
    } else {
        match crate::options::InfoGuard::from_hints(comm, hints) {
            Ok(info) => Some(info),
            Err(error) => return Err(cleanup_fapl(comm, fapl, error)),
        }
    };
    let set_code = native::fapl_set_mpio(
        id,
        duplicate,
        info.as_ref().map_or_else(ffi::info_null, |i| i.raw),
    );
    drop(info); // H5Pset_fapl_mpio retains its own copy.
    if let Err(error) = agreed_code(
        comm,
        set_code,
        "H5Pset_fapl_mpio",
        "HDF5 file-access property-list MPI setup",
    ) {
        return Err(cleanup_fapl(comm, fapl, error));
    }
    Ok(id)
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
    match prepare_hdf5_fapl(comm, duplicate.raw, hints)
        .and_then(|fapl| open_hdf5_mode(comm, fapl, path, write, update))
    {
        Ok(file) => Ok((duplicate, file)),
        Err(error) => {
            finish_comm(comm, duplicate);
            Err(error)
        }
    }
}

fn open_hdf5_mode(
    comm: &mpi::topology::CartesianCommunicator,
    mut fapl: native::Hid,
    path: &CString,
    write: bool,
    update: bool,
) -> Result<native::Hid, IoError> {
    let result = native::file_open(fapl, path.as_c_str(), write, update);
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

fn store_local_handle(
    comm: &mpi::topology::CartesianCommunicator,
    slot: &mut Option<native::Hid>,
    result: Result<native::Hid, i32>,
    phase: &'static str,
) -> Result<native::Hid, IoError> {
    let (handle, error) = local_handle_phase(comm, result, phase);
    *slot = handle;
    match error {
        Some(error) => Err(error),
        None => Ok(slot.expect("agreed native handle")),
    }
}

fn agreed_code(
    comm: &mpi::topology::CartesianCommunicator,
    code: i32,
    operation: &'static str,
    phase: &'static str,
) -> Result<(), IoError> {
    if let Err(agreement) = agree_phase(comm, code >= 0, phase) {
        return Err(if code < 0 {
            hdf5_error(operation, code)
        } else {
            agreement
        });
    }
    Ok(())
}

fn agreed_query<T>(
    comm: &mpi::topology::CartesianCommunicator,
    result: Result<T, i32>,
    operation: &'static str,
    phase: &'static str,
) -> Result<T, IoError> {
    if let Err(agreement) = agree_phase(comm, result.is_ok(), phase) {
        return Err(result
            .err()
            .map(|code| hdf5_error(operation, code))
            .unwrap_or(agreement));
    }
    Ok(result.expect("agreed native query"))
}

fn reserve_cap_agreed<T, C: CommunicatorCollectives>(
    comm: &C,
    buffer: &mut Vec<T>,
    len: usize,
    phase: &'static str,
) -> Result<(), IoError> {
    let reserved = buffer.try_reserve_exact(len);
    if let Err(agreement) = agree_phase(comm, reserved.is_ok(), phase) {
        return Err(if reserved.is_err() {
            IoError::AllocationFailed {
                requested: len.saturating_mul(std::mem::size_of::<T>()),
            }
        } else {
            agreement
        });
    }
    Ok(())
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

    // Empty ranks keep their none selection; non-empty ranks replace it with a hyperslab.
    let file_none = native::dataspace_select_none(file_space);
    let mem_none = native::dataspace_select_none(mem_space);
    let file_code = if layout.empty {
        0
    } else {
        native::dataspace_select_hyperslab(file_space, &layout.starts, &count, &layout.local)
    };
    let mem_code = if layout.empty {
        0
    } else {
        native::dataspace_select_hyperslab(mem_space, &mem_start, &mem_count, &layout.local)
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
fn create_type_and_space_handles(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    resources: &mut Hdf5Resources,
    layout: &H5Layout,
    settings: Hdf5Settings<'_>,
    type_code: u64,
    width: usize,
) -> Result<(), IoError> {
    store_local_handle(
        comm,
        &mut resources.datatype,
        native::type_from_kind(type_code, width, duplicate),
        "HDF5 datatype create",
    )?;

    // The public chunk shape is logical and the native HDF5 C order reverses
    // every logical axis. Reverse once here and drive both the dataspace
    // maxima and the dataset-creation chunk list from the same native slice.
    let mut native_chunks = [0 as hsize_t; crate::MAX_PROTOCOL_RANK];
    if let Some(chunks) = settings.chunks {
        for (slot, &value) in native_chunks[..chunks.len()]
            .iter_mut()
            .zip(chunks.iter().rev())
        {
            *slot = value as hsize_t;
        }
    }
    let native_chunks = settings.chunks.map(|chunks| &native_chunks[..chunks.len()]);
    store_local_handle(
        comm,
        &mut resources.dataspace,
        match native_chunks {
            Some(chunks) => native::dataspace_chunked(&layout.global, chunks),
            None => native::dataspace_simple(&layout.global),
        },
        "HDF5 dataspace create",
    )?;

    configure_chunks(comm, settings, native_chunks, resources)
}

fn create_transfer_plist(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    resources: &mut Hdf5Resources,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError> {
    store_local_handle(
        comm,
        &mut resources.xfer,
        native::xfer_create(duplicate, settings.collective),
        "HDF5 collective transfer plist",
    )?;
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
    agreed_code(comm, io_code, "H5Dwrite", "HDF5 collective dataset write")?;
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

/// Validates and opens the dataset, reads the payload into `staging`, and
/// prepares the physical decode plan before native cleanup.
#[allow(clippy::too_many_arguments)]
fn read_dataset_and_prepare<T: IoElement, Plan, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    resources: &mut Hdf5Resources,
    group: native::Hid,
    name: &CStr,
    expected_name: Option<&[u8]>,
    pencil: &pencil_array::Pencil<N, M>,
    extra_dims: &[usize],
    layout: &H5Layout,
    staging: &mut [u8],
    settings: Hdf5Settings<'_>,
    prepare_decode: impl FnOnce(&[u8]) -> Result<Plan, IoError>,
) -> Result<Plan, IoError> {
    validate_and_open_dataset::<T, N, M>(
        comm,
        duplicate,
        resources,
        group,
        name,
        expected_name,
        pencil,
        extra_dims,
        layout,
    )?;
    read_payload(comm, duplicate, resources, layout, staging, settings)?;
    agree_local(comm, prepare_decode(staging), "HDF5 read physical staging")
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
        let name_matches = hdf5_control_kernel::named_bytes_equal(&actual, expected);
        metadata_gate(comm, name_matches, None, "original name")?;
    }

    validate_read_metadata::<T, N, M>(comm, dataset, pencil, extra_dims)?;

    let datatype = store_local_handle(
        comm,
        &mut resources.datatype,
        native::dataset_type(dataset),
        "HDF5 dataset type query",
    )?;
    let type_ok = agreed_query(
        comm,
        native::type_matches(datatype, T::CODE, T::WIDTH, duplicate),
        "HDF5 datatype validation query",
        "HDF5 datatype validation query",
    )?;
    metadata_gate(comm, type_ok, None, "dataset datatype")?;

    let file_space = store_local_handle(
        comm,
        &mut resources.file_space,
        native::dataset_space(dataset),
        "HDF5 dataset shape query",
    )?;
    let shape = agreed_query(
        comm,
        native::space_shape(file_space),
        "H5Sget_simple_extent_dims",
        "HDF5 dataset dimensions query",
    )?;
    metadata_gate(comm, shape == layout.global, None, "dataset dimensions")?;

    let mem_space = store_local_handle(
        comm,
        &mut resources.mem_space,
        layout.memory_dataspace(),
        "HDF5 read memory space",
    )?;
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
    agreed_code(comm, io_code, "H5Dread", "HDF5 collective dataset read")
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
    let (global_values, extra_values, grid_values, perm_values) = agree_local(
        comm,
        (|| {
            Ok((
                try_u64_values(global, "HDF5 metadata value")?,
                try_u64_values(extra, "HDF5 metadata value")?,
                try_u64_values(grid, "HDF5 metadata value")?,
                try_u64_values(&permutation.map(|a| a.index()), "HDF5 permutation")?,
            ))
        })(),
        "HDF5 metadata preparation",
    )?;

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
            write_attr_u64(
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
    let size = name.len() + 1;
    let mut bytes = Vec::new();
    crate::mpi_io::reserve_agreed(comm, &mut bytes, size, "HDF5 original-name allocation")?;
    bytes[..name.len()].copy_from_slice(name);
    let mut handles = AttrHandles::default();
    acquire!(
        comm,
        handles,
        datatype,
        native::type_create_string(size, abort_comm),
        phase
    );
    acquire!(comm, handles, space, native::dataspace_scalar(), phase);
    handles.attr = Some(attr_try!(
        comm,
        handles,
        collective_handle_phase(
            comm,
            native::attr_create(
                object,
                NAME_ATTR,
                handles.datatype.expect("name datatype"),
                handles.space.expect("name space"),
            ),
            phase,
        )
    ));
    let code = native::attr_write(
        handles.attr.expect("name attribute"),
        handles.datatype.expect("name datatype"),
        &bytes,
    );
    attr_code_phase(comm, &mut handles, code, "H5Awrite", phase)?;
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
        native::attr_open(object, NAME_ATTR),
        phase
    );
    let attr = handles.attr.expect("name attribute");
    acquire!(comm, handles, datatype, native::attr_type(attr), phase);
    let datatype = handles.datatype.expect("name datatype");
    acquire!(comm, handles, space, native::attr_space(attr), phase);
    let space = handles.space.expect("name space");
    let shape = native::space_shape(space);
    let size = native::type_size(datatype);
    let valid = shape.is_ok_and(|shape| shape.is_empty())
        && size.is_ok_and(|size| (1..=MAX_NAME + 1).contains(&size))
        && size.is_ok_and(|size| native::type_matches_string(datatype, size));
    attr_try!(
        comm,
        handles,
        agree_phase(comm, size.is_ok() && valid, phase).map_err(|agreement| {
            size.err()
                .map(|code| hdf5_error("HDF5 name type", code))
                .unwrap_or(agreement)
        })
    );
    let size = size.expect("name size agreement");
    let mut bytes = Vec::new();
    attr_try!(
        comm,
        handles,
        crate::mpi_io::reserve_agreed(comm, &mut bytes, size, phase)
    );
    let code = native::attr_read(attr, datatype, &mut bytes);
    attr_code_phase(comm, &mut handles, code, "H5Aread", phase)?;
    let valid = bytes.last() == Some(&0);
    attr_try!(
        comm,
        handles,
        metadata_gate(comm, valid, None, "original name")
    );
    bytes.pop();
    finish_attr_handles(comm, &mut handles);
    Ok(bytes)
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

    let attr = attr_try!(
        comm,
        handles,
        collective_handle_phase(
            comm,
            native::attr_create(object, name, datatype, space),
            phase
        )
    );
    handles.attr = Some(attr);

    let byte_len = values.len() * 8;
    let mut bytes = Vec::new();
    attr_try!(
        comm,
        handles,
        crate::mpi_io::reserve_agreed(comm, &mut bytes, byte_len, "HDF5 attribute allocation")
    );
    for (chunk, &value) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }

    let code = native::attr_write(
        handles.attr.expect("attribute creation agreement"),
        datatype,
        &bytes,
    );
    attr_code_phase(comm, &mut handles, code, "H5Awrite", "HDF5 attribute write")?;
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
    attr_code_phase(
        comm,
        &mut handles,
        code,
        "H5Awrite",
        "HDF5 commit marker write",
    )?;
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

fn attr_code_phase(
    comm: &mpi::topology::CartesianCommunicator,
    handles: &mut AttrHandles,
    code: i32,
    operation: &'static str,
    phase: &'static str,
) -> Result<(), IoError> {
    agreed_code(comm, code, operation, phase).map_err(|error| attr_error(comm, handles, error))
}

fn finish_attr_handles(comm: &mpi::topology::CartesianCommunicator, handles: &mut AttrHandles) {
    close_handles!(
        comm,
        handles,
        (memory, native::type_close, "H5Tclose(attribute memory)"),
        (space, native::dataspace_close, "H5Sclose(attribute)"),
        (datatype, native::type_close, "H5Tclose(attribute)"),
        (attr, native::attr_close, "H5Aclose"),
    );
}

enum SchemaReadMode<'a> {
    Read {
        expected: &'a Metadata<'a>,
        spatial_rank: usize,
        width: usize,
    },
    Catalog {
        kind: LeafCatalogKind,
        phases: &'static LeafPhases,
    },
}

#[allow(clippy::type_complexity)]
fn read_schema_metadata(
    comm: &mpi::topology::CartesianCommunicator,
    dataset: native::Hid,
    mode: SchemaReadMode<'_>,
) -> Result<(Option<ScalarType>, Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>), IoError> {
    const READ_PHASES: [&str; 10] = [
        "HDF5 version metadata",
        "HDF5 commit metadata",
        "HDF5 rank metadata",
        "HDF5 type metadata",
        "HDF5 width metadata",
        "HDF5 extra-rank metadata",
        "HDF5 extra shape metadata",
        "HDF5 global shape metadata",
        "HDF5 writer grid metadata",
        "HDF5 writer permutation metadata",
    ];
    let read_attr = |attribute: Attribute, n: usize, er: usize| {
        let (expected, max) = attribute.read_len(n, er);
        let phase = match &mode {
            SchemaReadMode::Read { .. } => READ_PHASES[attribute as usize],
            SchemaReadMode::Catalog { phases, .. } => phases.attr,
        };
        read_agreed_attr_phase(
            comm,
            dataset,
            attribute.name(),
            expected,
            max,
            phase,
            |comm, bytes| match &mode {
                SchemaReadMode::Read { .. } => crate::mpi_io::agree_bytes(comm, bytes)
                    .map_err(|_| IoError::CollectivePrecondition { phase }),
                SchemaReadMode::Catalog {
                    kind: LeafCatalogKind::Parallel,
                    ..
                } => crate::mpi_io::agree_bytes(comm, bytes),
                SchemaReadMode::Catalog {
                    kind: LeafCatalogKind::Session,
                    ..
                } => crate::mpi_io::agree_bytes(comm, bytes).map_err(|_| {
                    IoError::CollectivePrecondition {
                        phase: "session descriptor agreement",
                    }
                }),
            },
        )
    };
    let version = read_attr(Attribute::Version, 0, 0)?;
    let commit = read_attr(Attribute::Commit, 0, 0)?;
    let nvals = read_attr(Attribute::Rank, 0, 0)?;
    let type_code = read_attr(Attribute::TypeCode, 0, 0)?;
    if let SchemaReadMode::Read { .. } = &mode {
        Metadata::check_retired_scalar(&version, type_code[0])?;
    }
    let width = read_attr(Attribute::Width, 0, 0)?;
    let erank = read_attr(Attribute::ExtraRank, 0, 0)?;

    let (expected, scalar, n, er, elem_width, rule) = match &mode {
        SchemaReadMode::Read {
            expected,
            spatial_rank,
            width: elem_width,
        } => {
            let metadata_ok = expected.matches_view(&version, &nvals, &type_code, &width, &erank)
                && rank_in_range(erank[0]);
            let commit_result = accept_commit(commit[0]);
            metadata_gate(
                comm,
                metadata_ok && commit_result.is_ok(),
                metadata_ok.then(|| commit_result.err()).flatten(),
                "version, rank, or type",
            )?;
            (
                *expected,
                None,
                *spatial_rank,
                erank[0] as usize,
                *elem_width as u64,
                ShapeRule::Elements,
            )
        }
        SchemaReadMode::Catalog { kind, phases } => {
            let version_only = Metadata::version_only();
            let version_ok = version_only.matches(Attribute::Version, &version);
            let (supported, retired) = crate::format::scalar_table_widths(type_code[0]);
            let scalar_result = match crate::mpi_protocol_kernel::scalar_status(
                supported, retired, width[0], false,
            ) {
                StoredScalarStatus::Supported => ScalarType::from_code(type_code[0]),
                // Only a current-version leaf reports a retired scalar; older leaves fail agreement.
                StoredScalarStatus::Retired if version_ok => {
                    return Err(IoError::UnsupportedScalar { code: type_code[0] });
                }
                StoredScalarStatus::Retired | StoredScalarStatus::Unknown => None,
            };
            if matches!(kind, LeafCatalogKind::Parallel) {
                agree_phase(comm, scalar_result.is_some(), "HDF5 catalog scalar type")?;
                let ranks = usize::try_from(nvals[0]).is_ok() && usize::try_from(erank[0]).is_ok();
                agree_phase(comm, ranks, "HDF5 catalog rank conversion")?;
            }
            let metadata_ok = version_ok
                && accept_commit(commit[0]).is_ok()
                && nvals[0] > 0
                && rank_in_range(nvals[0])
                && rank_in_range(erank[0])
                && combined_rank_in_range(nvals[0], erank[0])
                && scalar_result.is_some();
            agree_phase(comm, metadata_ok, phases.metadata)?;
            let scalar = scalar_result.expect("agreed scalar type");
            return finish_schema_shapes(
                comm,
                dataset,
                &mode,
                &version_only,
                Some(scalar),
                usize::try_from(nvals[0]).expect("agreed spatial rank"),
                usize::try_from(erank[0]).expect("agreed extra rank"),
                scalar.width() as u64,
                ShapeRule::Bytes,
                &read_attr,
            );
        }
    };
    finish_schema_shapes(
        comm, dataset, &mode, expected, scalar, n, er, elem_width, rule, &read_attr,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn finish_schema_shapes(
    comm: &mpi::topology::CartesianCommunicator,
    dataset: native::Hid,
    mode: &SchemaReadMode<'_>,
    expected: &Metadata<'_>,
    scalar: Option<ScalarType>,
    n: usize,
    er: usize,
    width: u64,
    rule: ShapeRule,
    read_attr: &dyn Fn(Attribute, usize, usize) -> Result<Vec<u64>, IoError>,
) -> Result<(Option<ScalarType>, Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>), IoError> {
    let extra = if Attribute::ExtraShape.present(er) {
        read_attr(Attribute::ExtraShape, n, er)?
    } else {
        match mode {
            SchemaReadMode::Read { .. } => attribute_absent_phase(
                comm,
                dataset,
                Attribute::ExtraShape.name(),
                "HDF5 zero-extra metadata",
                "extra shape",
            )?,
            SchemaReadMode::Catalog { phases, .. } => {
                let exists = collective_bool(
                    comm,
                    agreed_attr_exists(
                        comm,
                        dataset,
                        Attribute::ExtraShape.name(),
                        phases.extra_exists,
                    )?,
                    phases.extra_exists,
                )?;
                agree_phase(comm, !exists, phases.extra_absent)?;
            }
        }
        Vec::new()
    };
    let global = read_attr(Attribute::GlobalShape, n, er)?;
    let grid = read_attr(Attribute::WriterGrid, n, er)?;
    let perm = read_attr(Attribute::WriterPermutation, n, er)?;
    let shape_ok = metadata_acceptance(
        expected,
        ShapeMetadata {
            extra: &extra,
            global: &global,
            grid: &grid,
            permutation: &perm,
            spatial_rank: n,
            width,
            rule,
        },
    )
    .is_ok();
    match mode {
        SchemaReadMode::Read { .. } => {
            metadata_gate(comm, shape_ok, None, "shape or writer provenance")?;
        }
        SchemaReadMode::Catalog { phases, .. } => {
            agree_phase(comm, shape_ok, phases.shape)?;
        }
    }
    Ok((scalar, extra, global, grid, perm))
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
    read_schema_metadata(
        comm,
        dataset,
        SchemaReadMode::Read {
            expected: &expected,
            spatial_rank: N,
            width: T::WIDTH,
        },
    )
    .map(|_| ())
}

#[cfg(test)]
thread_local! {
    static FAIL_GLOBAL_SHAPE_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn read_attr_phase(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    expected_len: Option<usize>,
    max_len: usize,
    phase: &'static str,
) -> Result<Vec<u64>, IoError> {
    let exists = agreed_attr_exists(comm, object, name, phase)?;
    metadata_gate(comm, exists, None, "missing HDF5 attribute")?;

    let mut handles = AttrHandles::default();
    acquire!(comm, handles, attr, native::attr_open(object, name), phase);
    let attr = handles.attr.expect("attribute-open agreement");

    acquire!(comm, handles, datatype, native::attr_type(attr), phase);
    let datatype = handles.datatype.expect("attribute-type agreement");
    let type_ok = native::header_attribute_type_matches(datatype);
    attr_try!(
        comm,
        handles,
        metadata_gate(comm, type_ok, None, "HDF5 attribute type or shape")
    );

    acquire!(comm, handles, space, native::attr_space(attr), phase);
    let space = handles.space.expect("attribute-space agreement");
    let shape = attr_try!(
        comm,
        handles,
        agreed_query(
            comm,
            native::space_shape(space),
            "H5Sget_simple_extent_dims",
            phase,
        )
    );
    let length_result = hdf5_schema::attribute_length(
        &shape,
        || native::space_is_scalar(space),
        expected_len,
        max_len,
        |dim| {
            usize::try_from(dim).map_err(|_| IoError::InvalidFile {
                reason: "HDF5 attribute length",
            })
        },
    );
    attr_try!(
        comm,
        handles,
        metadata_gate(
            comm,
            length_result.is_ok(),
            length_result.as_ref().err().cloned(),
            "HDF5 attribute type or shape",
        )
    );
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
    attr_try!(
        comm,
        handles,
        agree_phase(comm, allocation.is_ok(), "HDF5 attribute allocation")
            .map_err(|agreement| allocation.err().unwrap_or(agreement))
    );
    bytes.resize(byte_len.expect("attribute byte length agreement"), 0);

    acquire!(
        comm,
        handles,
        memory,
        native::type_copy(*hdf5_metno::globals::H5T_STD_U64LE),
        phase
    );
    let memory = handles.memory.expect("attribute memory-type agreement");
    #[cfg(test)]
    let attr = if phase == "HDF5 global shape metadata" && FAIL_GLOBAL_SHAPE_READ.take() {
        -1
    } else {
        attr
    };
    let code = native::attr_read(attr, memory, &mut bytes);
    attr_code_phase(comm, &mut handles, code, "H5Aread", phase)?;
    for chunk in bytes.as_chunks::<8>().0 {
        values.push(u64::from_le_bytes(*chunk));
    }
    finish_attr_handles(comm, &mut handles);
    Ok(values)
}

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

pub(crate) enum LeafName<'a> {
    None,
    Path(String),
    HexLink(&'a [u8]),
}

pub(crate) fn read_leaf_metadata(
    comm: &mpi::topology::CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    dataset: native::Hid,
    resources: &mut Hdf5Resources,
    name: LeafName<'_>,
    kind: LeafCatalogKind,
) -> Result<DatasetInfo, IoError> {
    let is_parallel = matches!(kind, LeafCatalogKind::Parallel);
    let phases = if is_parallel {
        &PARALLEL_LEAF_PHASES
    } else {
        &SESSION_LEAF_PHASES
    };
    let (Some(scalar), extra, global, grid, perm) =
        read_schema_metadata(comm, dataset, SchemaReadMode::Catalog { kind, phases })?
    else {
        unreachable!("catalog mode decodes scalar type");
    };
    let expected_native = if is_parallel {
        let converted: Result<Vec<hsize_t>, _> = crate::format::native_axes(&global, &extra)
            .map(|axis| hsize_t::try_from(axis.extent))
            .collect();
        agree_phase(comm, converted.is_ok(), phases.native_shape)?;
        Some(converted.expect("agreed native shape"))
    } else {
        None
    };
    let file_space = store_local_handle(
        comm,
        &mut resources.file_space,
        native::dataset_space(dataset),
        phases.dataspace,
    )?;
    let actual = agreed_step_query(
        comm,
        native::space_shape(file_space),
        phases.actual_shape,
        "H5Sget_simple_extent_dims",
    )?;
    if let Some(expected) = expected_native {
        let actual_bytes: Vec<u8> = actual.iter().flat_map(|x| x.to_le_bytes()).collect();
        crate::mpi_io::agree_bytes(comm, &actual_bytes)?;
        agree_phase(comm, actual == expected, phases.compare_shape)?;
    } else {
        let same = actual.len() == global.len() + extra.len()
            && crate::format::native_axes(&global, &extra)
                .zip(&actual)
                .all(|(logical, &native)| logical.extent == native);
        agree_phase(comm, same, phases.compare_shape)?;
    }
    let datatype = store_local_handle(
        comm,
        &mut resources.datatype,
        native::dataset_type(dataset),
        phases.datatype,
    )?;
    let matches = native::type_matches(datatype, scalar.code(), scalar.width(), duplicate);
    let datatype_matches = matches!(matches, Ok(true));
    if is_parallel {
        agree_phase(comm, matches.is_ok(), phases.datatype_query)?;
        crate::mpi_io::agree_bytes(comm, &[u8::from(datatype_matches)])?;
    }
    agree_phase(comm, datatype_matches, phases.datatype_match)?;
    let name = match name {
        LeafName::None => None,
        LeafName::Path(path) => Some(path),
        LeafName::HexLink(link) => {
            let link_ok = !link.is_empty()
                && link.len() % 2 == 0
                && link.len() <= MAX_NAME * 2
                && link.iter().copied().all(|b| hex_nibble(b).is_some());
            agree_phase(comm, link_ok, "HDF5 catalog named link")?;
            let mut decoded = Vec::new();
            reserve_cap_agreed(
                comm,
                &mut decoded,
                link.len() / 2,
                "HDF5 catalog name allocation",
            )?;
            for &[hi, lo] in link.as_chunks::<2>().0 {
                decoded.push((hex_nibble(hi).unwrap() << 4) | hex_nibble(lo).unwrap());
            }
            let original = read_original_name(comm, dataset, "HDF5 catalog original name")?;
            crate::mpi_io::agree_bytes(comm, &original)?;
            agree_phase(
                comm,
                valid_name_bytes(&original) && original == decoded,
                "HDF5 catalog original name",
            )?;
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
        |requested| {
            if is_parallel {
                IoError::AllocationFailed { requested }
            } else {
                IoError::CollectivePrecondition {
                    phase: phases.provenance,
                }
            }
        },
    )?;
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

fn agreed_attr_exists(
    comm: &mpi::topology::CartesianCommunicator,
    object: native::Hid,
    name: &CStr,
    phase: &'static str,
) -> Result<bool, IoError> {
    agreed_query(comm, native::attr_exists(object, name), "H5Aexists", phase)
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
    let exists = agreed_attr_exists(comm, object, name, phase)?;
    metadata_gate(comm, !exists, None, field)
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

pub(super) fn close_hdf5_resources(
    comm: &mpi::topology::CartesianCommunicator,
    resources: &mut Hdf5Resources,
) {
    close_handles!(
        comm,
        resources,
        (xfer, native::plist_close, "H5Pclose"),
        (dcpl, native::plist_close, "H5Pclose"),
        (mem_space, native::dataspace_close, "H5Sclose(memory)"),
        (file_space, native::dataspace_close, "H5Sclose(file)"),
        (datatype, native::type_close, "H5Tclose"),
        (dataspace, native::dataspace_close, "H5Sclose(dataset)"),
        (dataset, native::dataset_close, "H5Dclose"),
        (group, native::group_close, "H5Gclose"),
    );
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
    agreed_code(comm, code, phase, phase)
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

/// Packs one view and builds its layout, agreeing the combined preparation
/// failure once. The single write API and the session share this order.
fn prepare_write<T: IoElement, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<(Vec<u8>, H5Layout), IoError> {
    agree_local(
        comm,
        pack_view(view).and_then(|packed| {
            build_layout(
                view.pencil().global_shape(),
                view.extra_shape().dimensions(),
                &view.local_spatial_shape(),
                view.pencil().local_ranges(),
                view.len(),
            )
            .map(|layout| (packed, layout))
        }),
        "HDF5 write preparation",
    )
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
    let (layout, bytes) = agree_local(
        comm,
        build_layout(
            view.pencil().global_shape(),
            extra,
            &view.local_spatial_shape(),
            view.pencil().local_ranges(),
            len,
        )
        .and_then(|layout| {
            let bytes = len.checked_mul(T::WIDTH).ok_or(IoError::SizeLimit {
                what: "HDF5 staging bytes",
            })?;
            staging
                .try_reserve_exact(bytes)
                .map_err(|_| IoError::AllocationFailed { requested: bytes })?;
            Ok((layout, bytes))
        }),
        "HDF5 read preparation",
    )?;
    staging.resize(bytes, 0);
    Ok(layout)
}

fn build_layout<const N: usize>(
    global: &[usize; N],
    extra: &[usize],
    local: &[usize; N],
    ranges: &[Range<usize>; N],
    local_elements: usize,
) -> Result<H5Layout, IoError> {
    let max_rank = MAX_PROTOCOL_RANK.min(hdf5_metno_sys::h5s::H5S_MAX_RANK as usize);
    let rank = extra
        .len()
        .checked_add(N)
        .filter(|&r| (1..=max_rank).contains(&r))
        .ok_or(IoError::SizeLimit { what: "HDF5 rank" })?;
    let mut layout = H5Layout {
        global: crate::format::try_vec_cap(rank)?,
        local: crate::format::try_vec_cap(rank)?,
        starts: crate::format::try_vec_cap(rank)?,
        empty: local_elements == 0 || extra.contains(&0),
    };
    for axis in crate::format::native_axes(global, extra) {
        layout.global.push(to_hsize(axis.extent)?);
        let (local_ext, start) = match axis.spatial {
            Some(spatial) => (local[spatial], ranges[spatial].start),
            None => (axis.extent, 0),
        };
        layout.local.push(to_hsize(local_ext)?);
        layout.starts.push(to_hsize(start)?);
    }
    Ok(layout)
}

struct H5Layout {
    global: Vec<hsize_t>,
    local: Vec<hsize_t>,
    starts: Vec<hsize_t>,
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

const _: () =
    assert!(crate::MAX_DESCRIPTOR_BYTES == hdf5_control_kernel::MAX_SESSION_DESCRIPTOR_BYTES);

/// Agrees a session descriptor under the session bound and error phase.
pub(crate) fn agree_session_descriptor(
    comm: &mpi::topology::CartesianCommunicator,
    bytes: &[u8],
) -> Result<(), IoError> {
    agree_phase(
        comm,
        hdf5_control_kernel::session_descriptor_within_bound(bytes.len()),
        "session descriptor bound",
    )?;
    crate::mpi_io::agree_bytes(comm, bytes).map_err(|_| IoError::CollectivePrecondition {
        phase: "session descriptor agreement",
    })
}

fn descriptor_path(
    comm: &mpi::topology::CartesianCommunicator,
    path: &Path,
) -> Result<CString, IoError> {
    path_cstring(path, comm, "HDF5 path preparation", true)
}

fn path_cstring(
    path: &Path,
    comm: &mpi::topology::CartesianCommunicator,
    phase: &'static str,
    content_agreed: bool,
) -> Result<CString, IoError> {
    let bytes_result = crate::mpi_io::path_bytes(path);
    #[cfg(not(unix))]
    if !content_agreed {
        agree_phase(comm, bytes_result.is_ok(), "session file path encoding")?;
    }
    let valid = bytes_result.as_ref().is_ok_and(|bytes| {
        !bytes.is_empty()
            && (!content_agreed || bytes.len() <= crate::MAX_DESCRIPTOR_BYTES)
            && !bytes.contains(&0)
    });
    if let Err(agreement) = agree_phase(comm, valid, phase) {
        return Err(bytes_result.err().unwrap_or(agreement));
    }
    let bytes = bytes_result?;
    if !content_agreed {
        agree_session_descriptor(comm, bytes)?;
    }
    CString::new(bytes).map_err(|_| IoError::InvalidPath)
}

fn to_hsize(value: usize) -> Result<hsize_t, IoError> {
    hsize_t::try_from(value).map_err(|_| IoError::SizeLimit {
        what: "HDF5 dimension",
    })
}

fn hdf5_error(operation: &'static str, code: i32) -> IoError {
    IoError::Native {
        operation,
        code: i64::from(code),
    }
}

pub(super) fn agreed_step_query<T>(
    comm: &mpi::topology::CartesianCommunicator,
    result: Result<T, i32>,
    phase: &'static str,
    operation: &'static str,
) -> Result<T, IoError> {
    agree_phase(comm, result.is_ok(), phase)?;
    result.map_err(|code| hdf5_error(operation, code))
}

pub(super) fn read_group_link_count(
    comm: &mpi::topology::CartesianCommunicator,
    group: native::Hid,
    count_phase: &'static str,
    agree_desc: fn(&mpi::topology::CartesianCommunicator, &[u8]) -> Result<(), IoError>,
    valid_count: impl FnOnce(u64) -> bool,
    bound_phase: &'static str,
) -> Result<u64, IoError> {
    let count = agreed_step_query(
        comm,
        native::group_link_count(group),
        count_phase,
        "H5Gget_info",
    )?;
    agree_desc(comm, &count.to_le_bytes())?;
    agree_phase(comm, valid_count(count), bound_phase)?;
    Ok(count)
}

pub(super) fn agreed_link_kind(
    comm: &mpi::topology::CartesianCommunicator,
    group: native::Hid,
    name: &CStr,
    kind: native::LinkObjectType,
    phase: &'static str,
    operation: &'static str,
    agree_desc: fn(&mpi::topology::CartesianCommunicator, &[u8]) -> Result<(), IoError>,
) -> Result<bool, IoError> {
    let matched = agreed_step_query(
        comm,
        native::link_is_hard_and_type(group, name, kind),
        phase,
        operation,
    )?;
    agree_desc(comm, &[u8::from(matched)])?;
    Ok(matched)
}

pub(crate) fn inspect_catalog(
    path: &Path,
    comm: &mpi::topology::CartesianCommunicator,
) -> Result<Vec<crate::catalog::DatasetInfo>, crate::catalog::CatalogError> {
    let path = descriptor_path(comm, path)?;
    let (result, agreement) = with_open_hdf5(
        comm,
        &path,
        &[],
        false,
        false,
        |duplicate, file, resources| {
            let result = (|| -> Result<Vec<DatasetInfo>, crate::catalog::CatalogError> {
                let mut out = Vec::new();
                let mut groups = Vec::new();
                reserve_cap_agreed(
                    comm,
                    &mut groups,
                    2,
                    "HDF5 catalog group collection allocation",
                )?;
                for group_name in [GROUP_NAME, NAMED_GROUP] {
                    let exists = agreed_step_query(
                        comm,
                        native::link_exists(file, group_name),
                        "HDF5 catalog group link query",
                        "HDF5 catalog group link query",
                    )?;
                    crate::mpi_io::agree_bytes(comm, &[u8::from(exists)])?;
                    if exists {
                        let is_group = agreed_step_query(
                            comm,
                            native::link_is_hard_and_type(
                                file,
                                group_name,
                                native::LinkObjectType::Group,
                            ),
                            "HDF5 catalog group link type query",
                            "HDF5 catalog group link type query",
                        )?;
                        agree_phase(comm, is_group, "HDF5 catalog group link type")?;
                    }
                    groups.push(exists);
                }
                agree_phase(
                    comm,
                    groups.iter().any(|&x| x),
                    "HDF5 catalog recognized group",
                )?;
                for (group_name, named) in [(GROUP_NAME, false), (NAMED_GROUP, true)] {
                    if !groups[usize::from(named)] {
                        continue;
                    }
                    let group = collective_handle_phase(
                        comm,
                        native::group_open(file, group_name),
                        "HDF5 catalog group open",
                    )?;
                    resources.group = Some(group);
                    let count = read_group_link_count(
                        comm,
                        group,
                        "HDF5 catalog link count",
                        crate::mpi_io::agree_bytes,
                        |c| c > 0 && c <= 65_536 && (named || c == 1),
                        "HDF5 catalog link count validation",
                    )?;
                    let max_name = if named { MAX_NAME * 2 } else { MAX_NAME };
                    for index in 0..count {
                        let mut buf = Vec::new();
                        crate::mpi_io::reserve_agreed(
                            comm,
                            &mut buf,
                            max_name + 1,
                            "HDF5 catalog link-name allocation",
                        )?;
                        let nl = agreed_step_query(
                            comm,
                            native::link_name_by_idx(group, index, &mut buf),
                            "HDF5 catalog link name",
                            "H5Lget_name_by_idx",
                        )?;
                        agree_phase(
                            comm,
                            nl <= max_name && nl < buf.len(),
                            "HDF5 catalog link name validation",
                        )?;
                        let link = &buf[..nl];
                        crate::mpi_io::agree_bytes(comm, link)?;
                        agree_phase(comm, named || link == b"data", "HDF5 catalog legacy link")?;
                        let dname_result = CString::new(link);
                        agree_phase(comm, dname_result.is_ok(), "HDF5 catalog link name")?;
                        let dname = dname_result.expect("link name agreement");
                        let dataset_link = agreed_link_kind(
                            comm,
                            group,
                            &dname,
                            native::LinkObjectType::Dataset,
                            "HDF5 catalog dataset link query",
                            "HDF5 catalog dataset link query",
                            crate::mpi_io::agree_bytes,
                        )?;
                        agree_phase(comm, dataset_link, "HDF5 catalog dataset link")?;
                        let dataset = collective_handle_phase(
                            comm,
                            native::dataset_open(group, &dname),
                            "HDF5 catalog dataset open",
                        )?;
                        resources.dataset = Some(dataset);
                        let name = if named {
                            LeafName::HexLink(link)
                        } else {
                            LeafName::None
                        };
                        let info = read_leaf_metadata(
                            comm,
                            duplicate,
                            dataset,
                            resources,
                            name,
                            LeafCatalogKind::Parallel,
                        )?;
                        let reserve = out.try_reserve_exact(1);
                        if let Err(e) =
                            agree_phase(comm, reserve.is_ok(), "HDF5 catalog collection allocation")
                        {
                            return Err(reserve
                                .err()
                                .map(|_| IoError::AllocationFailed { requested: 1 })
                                .unwrap_or(e)
                                .into());
                        }
                        out.push(info);
                        close_handles!(
                            comm,
                            resources,
                            (datatype, native::type_close, "H5Tclose(catalog)"),
                            (file_space, native::dataspace_close, "H5Sclose(catalog)"),
                            (dataset, native::dataset_close, "H5Dclose(catalog)"),
                        );
                    }
                    close_handles!(
                        comm,
                        resources,
                        (group, native::group_close, "H5Gclose(catalog)")
                    );
                }
                Ok(out)
            })();
            let agreement = agree_phase(comm, result.is_ok(), "HDF5 catalog validation");
            (result, agreement)
        },
    )?;
    match (result, agreement) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(e.into()),
        (Ok(x), Ok(())) => Ok(x),
    }
}
