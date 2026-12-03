use super::*;
use crate::IoError;
use crate::ffi;
use crate::ffi::hdf5 as native;
use crate::format::{IoElement, prepare_physical_decode};
use crate::hdf5_io::{Hdf5Settings, validate_options};
use crate::mpi_io::{agree_phase, descriptor_agreement};
use pencil_array::{PencilArrayView, PencilArrayViewMut};
use std::ffi::CStr;

impl<'c> Hdf5FileSession<'c> {
    /// One view preflight for the session write and read entry points.
    ///
    /// The incoming op word, the communicator congruence, the descriptor, the
    /// options and the hints agree in this order; the entry points only keep
    /// their own op word and the `writable`/`check_kind` step.
    #[allow(clippy::too_many_arguments)]
    fn view_preflight<const N: usize, const M: usize>(
        &self,
        op: u64,
        path: &str,
        pencil: &pencil_array::Pencil<N, M>,
        extra: &[usize],
        descriptor_op: u64,
        code: u64,
        width: usize,
        settings: Hdf5Settings<'_>,
    ) -> Result<(), Hdf5SessionError> {
        self.entry_without_path(op)?;
        agree_phase(
            self.comm,
            matches!(
                ffi::comm_is_congruent(
                    self.comm.as_raw(),
                    pencil.topology().communicator().as_raw()
                ),
                Ok(true)
            ),
            "session view communicator",
        )?;
        descriptor_agreement(
            self.comm,
            std::path::Path::new(path),
            descriptor_op,
            pencil.global_shape(),
            extra,
            pencil.topology().process_grid(),
            pencil.decomposition(),
            pencil.permutation().axes(),
            code,
            width,
        )
        .map_err(Hdf5SessionError::Io)?;
        validate_options(self.comm, settings, N + extra.len(), width)?;
        self.check_hints(settings)?;
        Ok(())
    }

    /// Append a unique dataset. Preflight failures do not mutate the file;
    /// uncertain native mutations poison the session until collective close.
    pub fn write<T: IoElement, const N: usize, const M: usize>(
        &mut self,
        path: &str,
        view: PencilArrayView<'_, T, N, M>,
        options: &crate::hdf5_options::Hdf5WriteOptions,
    ) -> Result<(), Hdf5SessionError> {
        let comm = &self.comm;
        self.view_preflight(
            0x705,
            path,
            view.pencil(),
            view.extra_shape().dimensions(),
            OP_OPTIONS_WRITE_HDF5,
            T::CODE,
            T::WIDTH,
            options.settings(),
        )?;
        let settings = options.settings();
        self.writable()?;
        let (parent, name) = self.parent(path)?;
        if let Err(e) = require_absent(comm, parent, &name) {
            close_group(comm, parent)?;
            return Err(e);
        }
        let result = session_write(
            comm,
            self.file.expect("open"),
            self.duplicate.expect("open"),
            parent,
            &name,
            view,
            settings,
            &mut self.poisoned,
        );
        result.map_err(Into::into)
    }
    /// Stage and validate a dataset, publishing only after operation cleanup.
    pub fn read<T: IoElement, const N: usize, const M: usize>(
        &mut self,
        path: &str,
        view: PencilArrayViewMut<'_, T, N, M>,
        options: &crate::hdf5_options::Hdf5ReadOptions,
    ) -> Result<(), Hdf5SessionError> {
        self.view_preflight(
            0x706,
            path,
            view.pencil(),
            view.extra_shape().dimensions(),
            OP_OPTIONS_READ_HDF5,
            T::CODE,
            T::WIDTH,
            options.settings(),
        )?;
        let settings = options.settings();
        let comm = &self.comm;
        let (parent, name) = self.parent(path)?;
        if let Err(e) = check_kind(comm, parent, &name, native::LinkObjectType::Dataset) {
            close_group(comm, parent)?;
            return Err(e);
        }
        session_read(
            comm,
            self.duplicate.expect("open"),
            parent,
            &name,
            view,
            settings,
        )
        .map_err(Into::into)
    }
}
fn cleanup_session(
    comm: &mpi::topology::CartesianCommunicator,
    resources: Hdf5Resources,
    primary: IoError,
) -> IoError {
    finish_session(comm, resources);
    primary
}
pub(super) fn finish_session(comm: &mpi::topology::CartesianCommunicator, mut r: Hdf5Resources) {
    crate::hdf5_io::close_hdf5_resources(comm, &mut r);
}
#[allow(clippy::too_many_arguments)]
fn session_write<T, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    session_file: native::Hid,
    session_duplicate: ffi::MPI_Comm,
    group: native::Hid,
    name: &CStr,
    view: PencilArrayView<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
    poisoned: &mut bool,
) -> Result<(), IoError>
where
    T: IoElement,
{
    let mut resources = Hdf5Resources {
        group: Some(group),
        ..Hdf5Resources::default()
    };
    let (mut packed, layout) = match crate::hdf5_io::prepare_write(comm, &view) {
        Ok(prepared) => prepared,
        Err(error) => return Err(cleanup_session(comm, resources, error)),
    };
    let file = session_file;
    let duplicate = session_duplicate;

    if let Err(error) = create_type_and_space_handles(
        comm,
        duplicate,
        &mut resources,
        &layout,
        settings,
        T::CODE,
        T::WIDTH,
    ) {
        return Err(cleanup_session(comm, resources, error));
    }
    if let Err(error) = create_transfer_plist(comm, duplicate, &mut resources, settings) {
        return Err(cleanup_session(comm, resources, error));
    }
    *poisoned = true;
    if let Err(error) = create_dataset_with_metadata(
        comm,
        duplicate,
        file,
        &mut resources,
        name,
        None,
        view.pencil(),
        view.extra_shape().dimensions(),
        T::CODE,
        T::WIDTH,
    ) {
        return Err(cleanup_session(comm, resources, error));
    }
    if let Err(error) = open_hyperslab_spaces(comm, &mut resources, &layout) {
        return Err(cleanup_session(comm, resources, error));
    }
    if let Err(error) = write_payload_and_commit(comm, file, &mut resources, &layout, &mut packed) {
        return Err(cleanup_session(comm, resources, error));
    }

    finish_session(comm, resources);
    #[cfg(test)]
    test_post_op(comm, 1)?;
    *poisoned = false;
    Ok(())
}

fn session_read<T, const N: usize, const M: usize>(
    comm: &mpi::topology::CartesianCommunicator,
    session_duplicate: ffi::MPI_Comm,
    group: native::Hid,
    name: &CStr,
    mut view: PencilArrayViewMut<'_, T, N, M>,
    settings: Hdf5Settings<'_>,
) -> Result<(), IoError>
where
    T: IoElement,
{
    let mut resources = Hdf5Resources {
        group: Some(group),
        ..Hdf5Resources::default()
    };
    let mut staging = Vec::new();
    let layout = match crate::hdf5_io::prepare_read_staging(
        comm,
        &view,
        view.extra_shape().dimensions(),
        view.len(),
        &mut staging,
    ) {
        Ok(layout) => layout,
        Err(error) => return Err(cleanup_session(comm, resources, error)),
    };
    let duplicate = session_duplicate;
    if let Err(error) = validate_and_open_dataset::<T, N, M>(
        comm,
        duplicate,
        &mut resources,
        group,
        name,
        None,
        view.pencil(),
        view.extra_shape().dimensions(),
        &layout,
    ) {
        return Err(cleanup_session(comm, resources, error));
    }
    if let Err(error) = read_payload(
        comm,
        duplicate,
        &mut resources,
        &layout,
        &mut staging,
        settings,
    ) {
        return Err(cleanup_session(comm, resources, error));
    }

    // Validate layout and allocate decode scratch before native cleanup.
    let plan_result = prepare_physical_decode(&view, &staging);
    if let Err(agreement) = agree_phase(comm, plan_result.is_ok(), "HDF5 read physical staging") {
        return Err(cleanup_session(
            comm,
            resources,
            plan_result.err().unwrap_or(agreement),
        ));
    }
    let plan = plan_result.expect("HDF5 read physical staging agreement");
    finish_session(comm, resources);
    #[cfg(test)]
    test_post_op(comm, 2)?;
    plan.decode_into(&staging, view.as_mut_slice());
    Ok(())
}
