//! Collective, metadata-only catalog readers.
use crate::mpi_io::{
    FileGuard, FileOpenMode, HEADER_PREFIX_BYTES, V1HeaderDefect, agree_file_error_handler,
    decode_v1_catalog, duplicate_comm, finish_resources, open_guarded, path_bytes,
    root_read_broadcast, v1_header_len,
};
use crate::mpi_protocol_kernel;
use crate::named_mpi::scan_file_bounded;
use crate::{FORMAT_VERSION, IoError, MAX_DESCRIPTOR_BYTES, MAX_HEADER_BYTES, ffi};
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::topology::CartesianCommunicator;
use std::{ffi::CString, path::Path};

const CATALOG_NAMESPACE: u64 = 0x494f_0000_0003;
const _: () = assert!(CATALOG_NAMESPACE == mpi_protocol_kernel::CATALOG_NAMESPACE);
const _: () = assert!(MAX_DESCRIPTOR_BYTES == mpi_protocol_kernel::MAX_CATALOG_PATH_BYTES);
const _: () = assert!(FORMAT_VERSION == 4);
const MPI_CATALOG_OP: u64 = 0x401;
const NAMED_CATALOG_OP: u64 = 0x402;
#[cfg(feature = "parallel-hdf5")]
const HDF5_CATALOG_OP: u64 = 0x403;

/// Scalar element types recorded in a dataset catalog.
///
/// Each discriminant is the fixed v4 on-disk type code, so `code` is never
/// restated and a type that is not on disk cannot be constructed here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScalarType {
    /// Signed 32-bit integer.
    I32 = 5,
    /// Signed 64-bit integer.
    I64 = 7,
    /// 32-bit floating point.
    F32 = 9,
    /// 64-bit floating point.
    F64 = 10,
    /// Complex number with 32-bit floating-point components.
    ComplexF32 = 11,
    /// Complex number with 64-bit floating-point components.
    ComplexF64 = 12,
}
impl ScalarType {
    /// Return the stable catalog code for this scalar type.
    pub fn code(self) -> u64 {
        self as u64
    }
    /// Return the number of bytes occupied by one scalar value.
    pub fn width(self) -> usize {
        crate::format::scalar_shape(self as u64)
            .expect("ScalarType covers the shared table")
            .width
    }
    /// Parses one on-disk code/width pair, or `None` when this version reads
    /// neither the code nor that width of it.
    pub(crate) fn decode(c: u64, w: u64) -> Option<Self> {
        Self::from_code(c).filter(|scalar| scalar.width() as u64 == w)
    }
    /// Maps one on-disk type code back to its variant.
    pub(crate) fn from_code(code: u64) -> Option<Self> {
        match code {
            5 => Some(Self::I32),
            7 => Some(Self::I64),
            9 => Some(Self::F32),
            10 => Some(Self::F64),
            11 => Some(Self::ComplexF32),
            12 => Some(Self::ComplexF64),
            _ => None,
        }
    }
}
/// Metadata for one dataset returned by a catalog reader.
///
/// The shape vectors are strict metadata: readers do not infer or alter them.
/// Provenance contains the writer process-grid extents followed by the writer
/// axis permutation, encoded as little-endian u64 values. The final
/// `global_shape().len()` values are the permutation. The writer grid never has
/// more axes than the spatial rank. Named MPI catalogs do not
/// store writer provenance and therefore return an empty slice.
/// Collection component axes remain verbatim in `extra_shape`; no component
/// count is inferred. Legacy path catalogs are bounded to 65,536 named datasets
/// per container/group, 1,024-byte UTF-8 keys, 1 MiB MPI metadata headers,
/// and the existing protocol/native rank limits. Hierarchical HDF5 session
/// catalogs instead return relative paths under their documented component,
/// depth, 4,096-byte full-path and aggregate tree bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetInfo {
    pub(crate) name: Option<String>,
    pub(crate) scalar_type: ScalarType,
    pub(crate) global_shape: Vec<u64>,
    pub(crate) extra_shape: Vec<u64>,
    pub(crate) provenance: Vec<u8>,
}
impl DatasetInfo {
    /// Return the dataset name, if the format stores one.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
    /// Return the dataset scalar type.
    pub fn scalar_type(&self) -> ScalarType {
        self.scalar_type
    }
    /// Return the strict global shape metadata.
    pub fn global_shape(&self) -> &[u64] {
        &self.global_shape
    }
    /// Return the strict extra (non-spatial) shape metadata.
    pub fn extra_shape(&self) -> &[u64] {
        &self.extra_shape
    }
    /// Return format-defined writer provenance bytes.
    pub fn provenance(&self) -> &[u8] {
        &self.provenance
    }
}
/// Errors returned while collectively reading a catalog.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CatalogError {
    /// The underlying I/O operation failed.
    #[error(transparent)]
    Io(#[from] IoError),
    /// The catalog header or metadata is malformed.
    #[error("malformed catalog: {0}")]
    Malformed(&'static str),
    /// The file contains bytes after its committed records.
    #[error("invalid catalog tail")]
    InvalidTail,
}
fn catalog_header(c: &CartesianCommunicator, op: u64) -> Result<(), CatalogError> {
    let fixed = mpi_protocol_kernel::catalog_fixed_header(op);
    crate::options::agree_values(c, &fixed).map_err(Into::into)
}

fn agree<C: CommunicatorCollectives>(
    c: &C,
    ok: bool,
    why: &'static str,
) -> Result<(), CatalogError> {
    crate::mpi_io::agree_phase(c, ok, why).map_err(Into::into)
}
pub(crate) fn agree_path<P: AsRef<Path> + ?Sized>(
    c: &CartesianCommunicator,
    op: u64,
    p: &P,
) -> Result<CString, CatalogError> {
    catalog_header(c, op)?;
    let p = p.as_ref();
    let local = path_bytes(p);
    let valid = local
        .as_ref()
        .is_ok_and(|s| mpi_protocol_kernel::valid_catalog_path(s));
    let flag = mpi_protocol_kernel::phase_word(valid);
    let mut all_valid = 0;
    crate::mpi_io::agreement_all_reduce(
        c,
        std::slice::from_ref(&flag),
        std::slice::from_mut(&mut all_valid),
        SystemOperation::min(),
    );
    if !mpi_protocol_kernel::phase_passed(all_valid) {
        return Err(if valid {
            IoError::CollectiveDescriptorMismatch.into()
        } else {
            IoError::InvalidPath.into()
        });
    }
    let s = local.expect("path validity agreed");
    crate::options::agree_values(c, &[s.len() as u64])?;
    agree_bytes(c, s)?;
    Ok(crate::mpi_io::path_cstring(p)?)
}
pub(crate) fn agree_bytes(c: &CartesianCommunicator, bytes: &[u8]) -> Result<(), CatalogError> {
    crate::mpi_io::agree_bytes(c, bytes).map_err(Into::into)
}

fn read_at(
    c: &CartesianCommunicator,
    f: ffi::MPI_File,
    off: usize,
    n: usize,
) -> Result<Vec<u8>, CatalogError> {
    if n > MAX_HEADER_BYTES {
        agree(c, false, "catalog metadata allocation")?;
        unreachable!("oversized catalog metadata length was agreed");
    }
    let mut b = Vec::new();
    crate::mpi_io::reserve_agreed_with(c, &mut b, n, "catalog metadata allocation", |_| {
        IoError::CollectivePrecondition {
            phase: "catalog metadata allocation",
        }
    })
    .map_err(CatalogError::Io)?;
    root_read_broadcast(c, f, off as i64, &mut b, "catalog metadata read", None)
        .map_err(CatalogError::Io)?;
    Ok(b)
}
fn open<P: AsRef<Path>>(
    c: &CartesianCommunicator,
    op: u64,
    p: P,
) -> Result<(crate::mpi_io::CommGuard, FileGuard), CatalogError> {
    let p = agree_path(c, op, &p)?;
    let (file, d) = open_guarded(
        c,
        duplicate_comm(c)?,
        &p,
        FileOpenMode::Read,
        None,
        Some("catalog file open"),
    )?;
    if let Err(error) =
        agree_file_error_handler(c, file.raw, "catalog file error handler", |_| None)
    {
        finish_resources(c, d, file, None);
        return Err(error.into());
    }
    Ok((d, file))
}

fn catalog_header_defect(defect: V1HeaderDefect) -> CatalogError {
    match defect {
        V1HeaderDefect::Allocation { requested } => {
            CatalogError::Io(IoError::AllocationFailed { requested })
        }
        V1HeaderDefect::WriterGridOverflow => CatalogError::Malformed("grid"),
        V1HeaderDefect::PayloadElements => CatalogError::Malformed("shape"),
        V1HeaderDefect::Incomplete => CatalogError::Malformed("header"),
        V1HeaderDefect::PayloadTail => CatalogError::Malformed("tail"),
        V1HeaderDefect::UnsupportedScalar(code) => {
            CatalogError::Io(IoError::UnsupportedScalar { code })
        }
        V1HeaderDefect::Invalid(reason) => CatalogError::Malformed(match reason {
            "rank bound" | "header length" | "header dimensions" => "header bounds",
            "type descriptor" => "type",
            "payload offset" | "reserved field" | "payload tail" => "tail",
            "header metadata" | "header array" | "payload bytes" => "shape/grid/permutation",
            _ => "header",
        }),
    }
}
fn with_catalog_file<P: AsRef<Path>>(
    p: P,
    c: &CartesianCommunicator,
    op: u64,
    body: impl FnOnce(ffi::MPI_File) -> Result<Vec<DatasetInfo>, CatalogError>,
) -> Result<Vec<DatasetInfo>, CatalogError> {
    let (d, f) = open(c, op, p)?;
    let r = body(f.raw);
    let agreement = agree(c, r.is_ok(), "catalog result validation");
    finish_resources(c, d, f, None);
    if r.is_ok() {
        agreement?;
    }
    r
}

/// Read a strict metadata-only catalog from a native MPI v1 dataset collectively.
///
/// All ranks in `c` must call this function with the same path. The returned
/// vector contains strict metadata only; writers from different jobs or
/// communicators must serialize access externally. This reader does not roll
/// back, overwrite, or resize a file.
pub fn read_mpi_catalog<P: AsRef<Path>>(
    p: P,
    c: &CartesianCommunicator,
) -> Result<Vec<DatasetInfo>, CatalogError> {
    with_catalog_file(p, c, MPI_CATALOG_OP, |raw| {
        let native_size = ffi::file_get_size(raw);
        agree(c, native_size.is_ok(), "MPI_File_get_size")?;
        let size = mpi_protocol_kernel::v1_catalog_size(native_size.map_err(|x| IoError::Mpi {
            operation: "MPI_File_get_size",
            code: x,
        })?)
        .ok_or(CatalogError::Malformed("size"))?;
        let file_size = size as u64;
        agree_bytes(c, &file_size.to_le_bytes())?;
        if !mpi_protocol_kernel::v1_prefix_in_file(file_size) {
            return Err(CatalogError::Malformed("header"));
        }
        let pre: [u8; HEADER_PREFIX_BYTES] = read_at(c, raw, 0, HEADER_PREFIX_BYTES)?
            .try_into()
            .expect("catalog reads the complete v1 prefix");
        let hl = v1_header_len(&pre, file_size).map_err(catalog_header_defect)?;
        let h = read_at(c, raw, 0, hl)?;
        decode_v1_catalog(&h, file_size)
            .map(|metadata| vec![metadata])
            .map_err(catalog_header_defect)
    })
}

#[cfg(feature = "parallel-hdf5")]
/// List strict metadata from the legacy and named Pencil HDF5 groups collectively.
///
/// All ranks in `c` must call this function with the same path. The returned
/// vector contains strict metadata only; writers from different jobs or
/// communicators must serialize access externally. This reader does not roll
/// back, overwrite, or resize a file.
pub fn read_hdf5_catalog<P: AsRef<Path>>(
    p: P,
    c: &CartesianCommunicator,
) -> Result<Vec<DatasetInfo>, CatalogError> {
    let _ = agree_path(c, HDF5_CATALOG_OP, &p)?;
    crate::hdf5_io::inspect_catalog(p.as_ref(), c)
}

/// Read metadata for all named MPI datasets collectively.
///
/// All ranks in `c` must call this function with the same path. Named MPI
/// metadata has no writer-provenance field, so each returned
/// [`DatasetInfo::provenance`] is empty. Writers from different jobs or
/// communicators must serialize access externally; this reader does not roll
/// back, overwrite, or resize a file.
///
/// The scan itself uses collectives that do not grow with the record count:
/// rank zero reads metadata independently, and the encoded catalog is
/// broadcast in chunks of at most 1 GiB with an agreement after every chunk.
/// A scan of a catalog up to 1 GiB uses nine collectives, then two more for
/// each additional chunk; this excludes this reader's descriptor, path, open,
/// and close agreements.
pub fn read_mpi_named_catalog<P: AsRef<Path>>(
    p: P,
    c: &CartesianCommunicator,
) -> Result<Vec<DatasetInfo>, CatalogError> {
    with_catalog_file(p, c, NAMED_CATALOG_OP, |raw| {
        let (records, tail, size) = scan_file_bounded(c, raw, 65_536).map_err(|e| match e {
            crate::NamedIoError::Io(e) => CatalogError::Io(e),
            _ => CatalogError::InvalidTail,
        })?;
        if tail != size || records.is_empty() {
            return Err(CatalogError::InvalidTail);
        }
        records
            .into_iter()
            .map(|r| r.dataset_info().ok_or(CatalogError::InvalidTail))
            .collect()
    })
}
