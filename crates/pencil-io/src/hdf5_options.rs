use crate::format::IoElement;
use crate::hdf5_io::{self, Hdf5Settings};
use crate::{IoError, MpiIoMode, MpiIoOptions};
use pencil_array::{PencilArrayView, PencilArrayViewMut};
use std::path::Path;

/// Parallel HDF5 read controls. All ranks participate even in independent mode.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Hdf5ReadOptions {
    pub(crate) mpi: MpiIoOptions,
}
/// Parallel HDF5 write controls.
///
/// Writers to the same file from different jobs or communicators must be
/// externally serialized. Writes are not rolled back and do not overwrite or
/// resize an existing dataset.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Hdf5WriteOptions {
    pub(crate) mpi: MpiIoOptions,
    pub(crate) chunks: Option<Vec<usize>>,
    pub(crate) shuffle: bool,
    pub(crate) deflate: Option<u8>,
}

impl Hdf5ReadOptions {
    /// Select native payload mode.
    pub fn mode(mut self, mode: MpiIoMode) -> Self {
        self.mpi.mode = mode;
        self
    }
    /// Add a native MPI hint; duplicates and invalid strings fail collectively.
    pub fn hint(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.mpi = self.mpi.hint(key, value);
        self
    }
    pub(crate) fn settings(&self) -> Hdf5Settings<'_> {
        Hdf5Settings {
            collective: self.mpi.mode == MpiIoMode::Collective,
            chunks: None,
            hints: &self.mpi.hints,
            explicit: true,
            agreement: crate::hdf5_io::Agreement::Fresh,
            shuffle: false,
            deflate: None,
        }
    }
}
impl Hdf5WriteOptions {
    /// Select native payload mode.
    pub fn mode(mut self, mode: MpiIoMode) -> Self {
        self.mpi.mode = mode;
        self
    }
    /// Set native HDF5 chunk extents in canonical logical order.
    /// Chunks may exceed the current extent, including an empty extent.
    pub fn chunks(mut self, chunks: impl Into<Vec<usize>>) -> Self {
        self.chunks = Some(chunks.into());
        self
    }
    /// Enable or disable the HDF5 shuffle filter.
    pub fn shuffle(mut self, enabled: bool) -> Self {
        self.shuffle = enabled;
        self
    }
    /// Set the HDF5 deflate compression level.
    pub fn deflate(mut self, level: u8) -> Self {
        self.deflate = Some(level);
        self
    }
    /// Add a native MPI hint; duplicates and invalid strings fail collectively.
    pub fn hint(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.mpi = self.mpi.hint(key, value);
        self
    }
    pub(crate) fn settings(&self) -> Hdf5Settings<'_> {
        Hdf5Settings {
            collective: self.mpi.mode == MpiIoMode::Collective,
            chunks: self.chunks.as_deref(),
            hints: &self.mpi.hints,
            explicit: true,
            agreement: crate::hdf5_io::Agreement::Fresh,
            shuffle: self.shuffle,
            deflate: self.deflate,
        }
    }
}
/// Read using explicit native HDF5 controls.
///
/// The file is not overwritten or resized.
pub fn read_hdf5_with_options<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayViewMut<'_, T, N, M>,
    options: &Hdf5ReadOptions,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    hdf5_io::read_hdf5_target(
        path,
        crate::format::ReadTarget::Single(view),
        options.settings(),
    )
}
/// Create a dataset using explicit native HDF5 controls.
///
/// Writers to the same file from different jobs or communicators must be
/// externally serialized. A failed write is not rolled back, and this
/// operation does not overwrite or resize an existing dataset.
pub fn write_hdf5_with_options<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayView<'_, T, N, M>,
    options: &Hdf5WriteOptions,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    hdf5_io::write_hdf5_target(path, view, options.settings())
}
