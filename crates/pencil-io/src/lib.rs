#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

//! Native MPI-IO and HDF5 storage.
//!
//! # Features
//!
//! - `mpi` (default): collective I/O for `pencil_array` views. Requires native MPI.
//! - `hdf5`: serial HDF5 over flat slices (`default-features = false, features = ["hdf5"]`
//!   omits MPI and `pencil-array`; link a serial HDF5 build to omit native MPI).
//! - `parallel-hdf5`: enables `mpi`, `hdf5`, and collective HDF5 against a
//!   parallel HDF5 build for the active MPI implementation.
//!
//! # Serial HDF5 (`hdf5`)
//!
//! `write_hdf5_serial` (exclusive create, no overwrite) and `read_hdf5_serial`
//! (destination unchanged on error) store one `/pencil_io_v4/data` dataset over
//! flat logical column-major `[spatial..., extra...]` slices (first axis
//! fastest) for `i32`, `i64`, `f32`, `f64`, and `num_complex::Complex<f32>` /
//! `Complex<f64>`. Named datasets, collections, catalogs, sessions, and raw
//! reads are not provided in serial mode.
//!
//! ```no_run
//! # #[cfg(feature = "hdf5")]
//! # fn main() -> Result<(), pencil_io::IoError> {
//! use pencil_io::{read_hdf5_serial, write_hdf5_serial};
//!
//! let (global_shape, extra_shape) = ([2, 3], [2]);
//! let values: Vec<f64> = (0..12).map(f64::from).collect();
//! write_hdf5_serial("field.h5", &global_shape, &extra_shape, &values)?;
//! let mut destination = vec![0.0; values.len()];
//! read_hdf5_serial("field.h5", &global_shape, &extra_shape, &mut destination)?;
//! assert_eq!(destination, values);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "hdf5"))]
//! # fn main() {}
//! ```
//!
//! # Collective I/O (`mpi`)
//!
//! `write_mpi` and `read_mpi` store one v4 little-endian logical column-major
//! `[spatial..., extra...]` payload per file without rank-zero gathering;
//! readers may use a different process grid, decomposition, or memory
//! permutation. With `parallel-hdf5`, `write_hdf5` and `read_hdf5` store the
//! self-describing `/pencil_io_v4/data` dataset (not a Julia PencilIO binary
//! format). Single-call reads update the destination only after staging,
//! validation, native cleanup, and collective agreement.
//!
//! MPI local payloads cap at `2147483647` bytes per rank (`local_elements *
//! scalar_width`, up to `268435455` `f64` elements). If any rank exceeds that
//! cap, all ranks return [`IoError::SizeLimit`] (`what == "MPI local byte
//! count"`, wrapped by the API error) before packing or staging. Collections
//! check combined local payloads and sessions check each record; HDF5 and
//! metadata-only catalog calls have no MPI local byte cap, while dimension,
//! offset, and full-local-packing rules still apply.
//!
//! Calls are collective on the view's Cartesian communicator (all ranks
//! participate even in independent transfer mode). Ranks must agree on global
//! and extra shapes, scalar type, process grid, ordered decomposition
//! (including extent-1 axes), memory permutation, and path. Once every rank
//! builds its descriptor within the 64 KiB per-rank and 64 MiB total limits,
//! mismatches return [`IoError::CollectiveDescriptorMismatch`] before file open
//! (or session member access); earlier path, size, or allocation errors can
//! differ across ranks.
//!
//! Drop all arrays, topologies, and MPI-IO handles before `MPI_Finalize`, and
//! close persistent sessions explicitly. Do not overlap I/O calls with any
//! concurrent MPI operation on the topology communicator (`MPI_ERRORS_RETURN`
//! is installed around `MPI_Comm_dup` and then restored). Process loss promises
//! no global recovery and unrecoverable native cleanup faults are fail-stop,
//! whereas missing, existing, or malformed files return ordinary errors.
//!
//! `write_mpi_named`, `append_mpi_named`, `read_mpi_named`, and their HDF5
//! counterparts store append-only UTF-8 dataset keys (duplicate names fail
//! before mutation; `NamedIoError` preserves native and commit errors; no
//! crash-atomic HDF5 journaling is promised). Same-file writers and appenders
//! require external serialization across jobs and communicators. Failed writes
//! have no whole-file rollback and may leave a valid commit
//! ([`IoError::CommitUncertain`] is not a safe-retry guarantee). Raw reads must
//! be requested explicitly via `read_mpi_raw`.

#[cfg(feature = "mpi")]
mod catalog;
#[cfg(feature = "mpi")]
mod chunked;
#[cfg(feature = "mpi")]
mod collections;
mod format;
#[cfg(any(feature = "mpi", feature = "hdf5"))]
mod format_kernel;
#[cfg(feature = "hdf5")]
mod hdf5_schema;
#[cfg(feature = "mpi")]
mod index_decode_kernel;
#[cfg(feature = "mpi")]
mod mpi_io;
#[cfg(feature = "mpi")]
mod mpi_protocol_kernel;
#[cfg(feature = "mpi")]
mod named_mpi;
#[cfg(feature = "mpi")]
mod options;
#[cfg(feature = "mpi")]
mod raw;
mod scalar_code_kernel;
#[cfg(any(feature = "mpi", feature = "hdf5"))]
mod schema_kernel;
#[cfg(feature = "hdf5")]
mod serial_hdf5;
#[cfg(feature = "hdf5")]
mod serial_layout_kernel;
#[cfg(feature = "mpi")]
mod session_id;

#[cfg(feature = "mpi")]
mod ffi;

#[cfg(feature = "parallel-hdf5")]
mod hdf5_control_kernel;
#[cfg(feature = "parallel-hdf5")]
mod hdf5_io;
#[cfg(feature = "parallel-hdf5")]
mod hdf5_options;

#[cfg(feature = "mpi")]
pub use named_mpi::session::{MpiFileSession, MpiSessionError};

#[cfg(feature = "parallel-hdf5")]
pub use catalog::read_hdf5_catalog;
#[cfg(feature = "mpi")]
pub use catalog::{
    CatalogError, DatasetInfo, ScalarType, read_mpi_catalog, read_mpi_named_catalog,
};
#[cfg(feature = "mpi")]
pub use chunked::{read_mpi_chunked, read_mpi_chunked_catalog, write_mpi_chunked};
#[cfg(feature = "mpi")]
pub use collections::*;
pub use format::IoElement;
#[cfg(feature = "mpi")]
pub use mpi_io::{read_mpi, read_mpi_with_options, write_mpi, write_mpi_with_options};
#[cfg(feature = "mpi")]
pub use named_mpi::{
    append_mpi_named, append_mpi_named_with_options, read_mpi_named, read_mpi_named_with_options,
    write_mpi_named, write_mpi_named_with_options,
};
#[cfg(feature = "mpi")]
pub use options::{MpiIoMode, MpiIoOptions, RawByteOrder, RawReadOptions};
#[cfg(feature = "mpi")]
pub use raw::read_mpi_raw;
#[cfg(feature = "hdf5")]
pub use serial_hdf5::{read_hdf5_serial, write_hdf5_serial};

#[cfg(feature = "parallel-hdf5")]
pub use hdf5_io::{
    Hdf5FileSession, Hdf5SessionError, append_hdf5_named, append_hdf5_named_with_options,
    read_hdf5, read_hdf5_named, read_hdf5_named_with_options, write_hdf5, write_hdf5_named,
    write_hdf5_named_with_options,
};
#[cfg(feature = "parallel-hdf5")]
pub use hdf5_options::{
    Hdf5ReadOptions, Hdf5WriteOptions, read_hdf5_with_options, write_hdf5_with_options,
};

use thiserror::Error;

/// Errors returned by native I/O.
///
/// For collective I/O, variants can differ across ranks: a flush failure on rank
/// zero may report [`IoError::WriteIncomplete`] there and
/// [`IoError::CollectivePrecondition`] on peers.  The MPI local payload byte
/// limit is agreed collectively instead: every rank returns the same
/// [`IoError::SizeLimit`] with `what == "MPI local byte count"` before packing
/// or staging the payload.  That limit is per local payload, not a whole-file or
/// container cap.  All ranks must still follow the
/// same subsequent collective call order,
/// not branch independently on their local error variant.
#[derive(Debug, Clone, Error)]
pub enum IoError {
    /// A rank-local operation argument was invalid.
    #[error("invalid I/O argument: {0}")]
    InvalidInput(&'static str),

    /// A path contained an embedded NUL or could not be represented natively.
    #[error("path cannot be represented as a native path")]
    InvalidPath,

    /// Ranks supplied different operation descriptors.
    #[error("collective I/O descriptor differs between ranks")]
    CollectiveDescriptorMismatch,

    /// At least one rank failed a fallible phase before the next collective.
    #[error("collective I/O phase failed: {phase}")]
    CollectivePrecondition {
        /// The phase whose local validation failed on at least one rank.
        phase: &'static str,
    },

    /// A checked size calculation overflowed or exceeded the native limit.
    /// For MPI I/O, the `"MPI local byte count"` case is agreed by every rank
    /// before payload packing or staging allocation and is not a whole-file or
    /// container cap.
    #[error("I/O size or native count limit exceeded: {what}")]
    SizeLimit {
        /// The checked quantity that exceeded its native representation.
        what: &'static str,
    },

    /// A temporary or packing allocation failed.
    #[error("I/O allocation failed for {requested} bytes")]
    AllocationFailed {
        /// The requested byte count.
        requested: usize,
    },

    /// An MPI call failed.
    #[error("MPI operation {operation} failed with error code {code}")]
    Mpi {
        /// The MPI operation.
        operation: &'static str,
        /// The native MPI return code.
        code: i32,
    },

    /// A completed file did not have the requested metadata.
    #[error("file metadata mismatch: {field}")]
    MetadataMismatch {
        /// The metadata field that differed.
        field: &'static str,
    },

    /// A file was malformed, truncated, or had trailing bytes.
    #[error("invalid I/O file: {reason}")]
    InvalidFile {
        /// The structural file property that was invalid.
        reason: &'static str,
    },

    /// A dataset states a scalar type code this version no longer reads.
    ///
    /// Codes `1`, `2`, `3`, `4`, `6`, and `8` named scalars outside the
    /// supported `i32`/`i64`/`f32`/`f64`/`Complex32`/`Complex64` set. The
    /// metadata is intact, so this is not a malformed-file error, and the read
    /// returns before any destination buffer is written.
    #[error("file stores unsupported scalar type code {code}")]
    UnsupportedScalar {
        /// The retired on-disk scalar type code.
        code: u64,
    },

    /// A file was observed before its commit marker.
    #[error("I/O file has no completed commit marker")]
    IncompleteFile,

    /// A native backend operation failed, including opening a file, creating
    /// native resources, or transferring data. This can occur after a write
    /// has started; this variant does not imply that the file is unchanged.
    #[error("native backend operation {operation} failed with code {code}")]
    Native {
        /// The native operation.
        operation: &'static str,
        /// The native library return code.
        code: i64,
    },

    /// A write failed before its marker was durably flushed.
    /// The file may already be modified; no rollback is implied.
    #[error("write is incomplete; the failed file was preserved ({stage})")]
    WriteIncomplete {
        /// The last write stage reached before failure.
        stage: &'static str,
    },

    /// The commit marker write or flush did not reach a known state.
    /// The file may contain a valid commit; this is not a guarantee of rollback
    /// or a safe retry.
    #[error("write commit state is uncertain; the failed file was preserved ({stage})")]
    CommitUncertain {
        /// The marker stage whose durability is unknown.
        stage: &'static str,
    },
}

/// Errors specific to named datasets.
#[cfg(feature = "mpi")]
#[derive(Debug, Clone, Error)]
pub enum NamedIoError {
    /// The name is empty, too long, or contains a NUL byte.
    #[error("invalid dataset name")]
    InvalidName,
    /// The requested name is already present.
    #[error("dataset name already exists")]
    DuplicateName,
    /// The requested name is not present.
    #[error("dataset name was not found")]
    NotFound,
    /// The append container has an incomplete or malformed tail.
    #[error("dataset container has an invalid tail")]
    InvalidTail,
    /// The underlying collective I/O operation failed.
    #[error(transparent)]
    Io(#[from] IoError),
}

#[cfg(any(feature = "mpi", feature = "hdf5"))]
use schema_kernel::{COMMIT_MARKER, FORMAT_VERSION, INCOMPLETE_MARKER};

/// The I/O protocol namespace; array and FFT operation namespaces are unrelated.
#[cfg(feature = "mpi")]
const IO_NAMESPACE: u64 = 0x494f_0000;

/// Maximum descriptor/header size accepted before any file-controlled allocation.
#[cfg(feature = "mpi")]
const MAX_HEADER_BYTES: usize = 1024 * 1024;

/// Maximum collective descriptor size.  Paths and ranks are bounded before allgather.
#[cfg(feature = "mpi")]
const MAX_DESCRIPTOR_BYTES: usize = 64 * 1024;

#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) use format_kernel::MAX_PROTOCOL_RANK;
// Each standalone kernel keeps its own copy of the limit; they must agree.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
const _: () = assert!(MAX_PROTOCOL_RANK == schema_kernel::MAX_PROTOCOL_RANK);
#[cfg(feature = "mpi")]
const _: () = assert!(MAX_PROTOCOL_RANK == index_decode_kernel::MAX_LOGICAL_RANK);
#[cfg(feature = "hdf5")]
const _: () = assert!(FORMAT_VERSION == serial_layout_kernel::FORMAT_VERSION);

#[cfg(feature = "mpi")]
pub(crate) const MAX_NAME: usize = 1024;

#[cfg(feature = "mpi")]
const _: () = assert!(MAX_NAME as u64 == mpi_protocol_kernel::MAX_NAME);

#[cfg(feature = "mpi")]
pub(crate) fn valid_name_bytes(bytes: &[u8]) -> bool {
    mpi_protocol_kernel::valid_named_key_structure(bytes) && mpi_protocol_kernel::valid_utf8(bytes)
}

#[cfg(feature = "mpi")]
const OP_WRITE_MPI: u64 = 1;
#[cfg(feature = "mpi")]
const OP_READ_MPI: u64 = 2;
#[cfg(feature = "mpi")]
const OP_READ_RAW_MPI: u64 = 8;
#[cfg(feature = "parallel-hdf5")]
const OP_WRITE_HDF5: u64 = 3;
#[cfg(feature = "parallel-hdf5")]
const OP_READ_HDF5: u64 = 4;
#[cfg(feature = "parallel-hdf5")]
const OP_WRITE_HDF5_NAMED: u64 = 5;
#[cfg(feature = "parallel-hdf5")]
const OP_APPEND_HDF5_NAMED: u64 = 6;
#[cfg(feature = "parallel-hdf5")]
const OP_READ_HDF5_NAMED: u64 = 7;

#[cfg(all(test, feature = "mpi"))]
mod mpi_preflight_tests;

#[cfg(all(test, feature = "mpi"))]
mod tests;
