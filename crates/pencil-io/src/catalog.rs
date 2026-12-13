//! Collective, metadata-only catalog readers.
use crate::mpi_io::{
    FileGuard, FileOpenMode, HEADER_PREFIX_BYTES, V1HeaderDefect, agree_file_error_handler,
    decode_v1_catalog, duplicate_comm, finish_resources, open_file_collective, path_bytes,
    root_read_broadcast, v1_header_len,
};
use crate::named_mpi::scan_file_bounded;
use crate::{FORMAT_VERSION, IoError, MAX_DESCRIPTOR_BYTES, MAX_HEADER_BYTES, ffi};
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::topology::CartesianCommunicator;
use std::{ffi::CString, path::Path};

const CATALOG_NAMESPACE: u64 = 0x494f_0000_0003;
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
    /// Every scalar type this version reads.
    const ALL: [Self; 6] = [
        Self::I32,
        Self::I64,
        Self::F32,
        Self::F64,
        Self::ComplexF32,
        Self::ComplexF64,
    ];

    /// The shared code/width table row of this scalar type; code and width are
    /// never restated here.
    fn shape(self) -> &'static crate::format::ScalarShape {
        crate::format::scalar_shape(self as u64).expect("ScalarType covers the shared table")
    }
    /// Return the stable catalog code for this scalar type.
    pub fn code(self) -> u64 {
        self as u64
    }
    /// Return the number of bytes occupied by one scalar value.
    pub fn width(self) -> usize {
        self.shape().width
    }
    /// Parses one on-disk code/width pair, or `None` when this version reads
    /// neither the code nor that width of it.
    pub(crate) fn decode(c: u64, w: u64) -> Option<Self> {
        Self::from_code(c).filter(|scalar| scalar.width() as u64 == w)
    }
    /// Maps one on-disk type code back to its variant.
    fn from_code(code: u64) -> Option<Self> {
        Self::ALL.into_iter().find(|scalar| scalar.code() == code)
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
fn path<P: AsRef<Path>>(p: P) -> Result<CString, CatalogError> {
    CString::new(path_bytes(p.as_ref())?).map_err(|_| IoError::InvalidPath.into())
}
fn catalog_header(c: &CartesianCommunicator, op: u64) -> Result<(), CatalogError> {
    let fixed = [CATALOG_NAMESPACE, op, FORMAT_VERSION, 0, 0];
    crate::options::agree_values(c, &fixed).map_err(Into::into)
}

fn agree<C: CommunicatorCollectives>(
    c: &C,
    ok: bool,
    why: &'static str,
) -> Result<(), CatalogError> {
    crate::mpi_io::agree_phase(c, ok, why).map_err(Into::into)
}
fn agree_path(c: &CartesianCommunicator, p: &Path) -> Result<CString, CatalogError> {
    let local = path_bytes(p);
    let valid = local
        .as_ref()
        .is_ok_and(|s| !s.is_empty() && s.len() <= MAX_DESCRIPTOR_BYTES && !s.contains(&0));
    let flag = i32::from(valid);
    let mut all_valid = 0;
    c.all_reduce_into(&flag, &mut all_valid, SystemOperation::min());
    if all_valid == 0 {
        return Err(if valid {
            IoError::CollectiveDescriptorMismatch.into()
        } else {
            IoError::InvalidPath.into()
        });
    }
    let s = local.expect("path validity agreed");
    let n = s.len();
    let mut lo = 0;
    let mut hi = 0;
    c.all_reduce_into(&(n as u64), &mut lo, SystemOperation::min());
    c.all_reduce_into(&(n as u64), &mut hi, SystemOperation::max());
    if lo != hi || n > MAX_DESCRIPTOR_BYTES {
        return Err(IoError::CollectiveDescriptorMismatch.into());
    }
    agree_bytes(c, s)?;
    path(p)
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
    p: P,
) -> Result<(crate::mpi_io::CommGuard, ffi::MPI_File), CatalogError> {
    let p = agree_path(c, p.as_ref())?;
    let d = duplicate_comm(c)?;
    let f = match open_file_collective(c, &d, &p, FileOpenMode::Read, None, |code| {
        code.map(|code| IoError::Mpi {
            operation: "MPI_File_open",
            code,
        })
        .unwrap_or(IoError::CollectivePrecondition {
            phase: "catalog file open",
        })
    }) {
        Ok(file) => file.raw,
        Err(error) => {
            crate::mpi_io::finish_comm(c, d);
            return Err(error.into());
        }
    };
    if let Err(error) = agree_file_error_handler(c, f, "catalog file error handler", |_| None) {
        close(c, d, f);
        return Err(error.into());
    }
    Ok((d, f))
}
fn close(c: &CartesianCommunicator, d: crate::mpi_io::CommGuard, f: ffi::MPI_File) {
    finish_resources(c, d, FileGuard { raw: f }, None);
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
    catalog_header(c, MPI_CATALOG_OP)?;
    let (d, f) = open(c, p)?;
    let r = (|| {
        let native_size = ffi::file_get_size(f);
        agree(c, native_size.is_ok(), "MPI_File_get_size")?;
        let size = usize::try_from(native_size.map_err(|x| IoError::Mpi {
            operation: "MPI_File_get_size",
            code: x,
        })?)
        .map_err(|_| CatalogError::Malformed("size"))?;
        agree_bytes(c, &(size as u64).to_le_bytes())?;
        if size < HEADER_PREFIX_BYTES {
            return Err(CatalogError::Malformed("header"));
        }
        let pre: [u8; HEADER_PREFIX_BYTES] = read_at(c, f, 0, HEADER_PREFIX_BYTES)?
            .try_into()
            .expect("catalog reads the complete v1 prefix");
        let file_size = u64::try_from(size).map_err(|_| CatalogError::Malformed("size"))?;
        // The file bound is decided before the type descriptor and the payload
        // offset, so a truncated header keeps the bounds defect.
        let hl = v1_header_len(&pre, file_size).map_err(catalog_header_defect)?;
        let h = read_at(c, f, 0, hl)?;
        let metadata = decode_v1_catalog(&h, file_size).map_err(catalog_header_defect)?;
        Ok(vec![DatasetInfo {
            name: None,
            scalar_type: metadata.scalar_type,
            global_shape: metadata.global_shape,
            extra_shape: metadata.extra_shape,
            provenance: metadata.provenance,
        }])
    })();
    let agreement = agree(c, r.is_ok(), "catalog result validation");
    close(c, d, f);
    if r.is_ok() {
        agreement?;
    }
    r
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
    catalog_header(c, HDF5_CATALOG_OP)?;
    let _ = agree_path(c, p.as_ref())?;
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
    catalog_header(c, NAMED_CATALOG_OP)?;
    let (d, f) = open(c, p)?;
    let r = (|| {
        let (records, tail, size) = scan_file_bounded(c, f, 65_536).map_err(|e| match e {
            crate::NamedIoError::InvalidTail => CatalogError::InvalidTail,
            crate::NamedIoError::Io(e) => CatalogError::Io(e),
            _ => CatalogError::InvalidTail,
        })?;
        if tail != size || records.is_empty() {
            // The path catalog rejects an empty container; the retained session
            // catalog returns an empty Vec for the same file.
            return Err(CatalogError::InvalidTail);
        }
        records
            .into_iter()
            .map(|r| r.dataset_info().ok_or(CatalogError::InvalidTail))
            .collect()
    })();
    let agreement = agree(c, r.is_ok(), "catalog result validation");
    close(c, d, f);
    if r.is_ok() {
        agreement?;
    }
    r
}
