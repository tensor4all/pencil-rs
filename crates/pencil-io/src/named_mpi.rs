//! Append-only v4: all integers are little-endian u64. The 32-byte container
//! header is magic/version/header-size/reserved. Each 72-byte record header is
//! magic/version/name-length/metadata-length/payload-length/total-length/type/
//! width/reserved, followed by UTF-8 name, metadata, canonical payload, and a
//! commit word. Metadata is spatial-rank/extra-rank/spatial-dims/extra-dims.
//! Header and payload are flushed before the independent trailing commit word.
//! No mutable global index is needed to recover the committed prefix.

pub(crate) mod session;

use std::ffi::CString;
use std::path::Path;

use mpi::collective::CommunicatorCollectives;
use mpi::topology::CartesianCommunicator;
use mpi::traits::AsRaw;
use pencil_array::{Pencil, PencilArrayView, PencilArrayViewMut};

use crate::ffi;
use crate::format::{IoElement, ReadTarget, element_count, pack_view, try_vec_cap};
use crate::mpi_io::{
    DatatypeGuard, FileOpenMode, MpiLayout, NativeFileScope, agree_mpi_preparation_with,
    agree_phase, create_subarray_datatype, duplicate_comm, finish_resources,
    mpi_preparation_error_with, open_guarded, path_cstring, post_cleanup_gate, read_payload_error,
    write_root_bytes,
};
use crate::mpi_protocol_kernel::{
    self, NamedFailureKind, NamedRecordCheck, NamedRecordScalar, STATUS_ALLOCATION,
    STATUS_CATALOG_BYTES, STATUS_CATALOG_ENCODING, STATUS_CONTAINER_HEADER, STATUS_CONTAINER_SIZE,
    STATUS_DIMENSIONS_ALLOCATION, STATUS_INDEX_ALLOCATION, STATUS_METADATA_READ,
    STATUS_RECORD_LIMIT, STATUS_UNSUPPORTED_SCALAR, decode_named_report, encode_named_report,
    named_record_layout,
};
use crate::options::{InfoGuard, MpiIoMode, MpiIoOptions, agree_options};
use crate::{
    COMMIT_MARKER, IoError, MAX_NAME, MAX_PROTOCOL_RANK, NamedIoError, ScalarType, valid_name_bytes,
};

const RECORD_MAGIC: &[u8; 8] = b"PIOREC04";
const VERSION: u64 = 4;
const CONTAINER_BYTES: usize = 32;
const RECORD_HEADER_BYTES: usize = 72;
const OP_WRITE: u64 = 0x101;
const OP_READ: u64 = 0x102;
const OP_APPEND: u64 = 0x103;
const OP_WRITE_OPTIONS: u64 = 51;
const OP_APPEND_OPTIONS: u64 = 52;
const OP_READ_OPTIONS: u64 = 53;

fn u64at(b: &[u8], p: usize) -> Option<u64> {
    mpi_protocol_kernel::read_u64_le(b, p)
}
fn put(out: &mut Vec<u8>, x: u64) {
    out.extend_from_slice(&x.to_le_bytes());
}

pub(crate) fn agree_name<C: CommunicatorCollectives>(
    comm: &C,
    name: &str,
) -> Result<(), NamedIoError> {
    let valid = valid_name_bytes(name.as_bytes());
    if agree_phase(comm, valid, "named key validation").is_err() {
        return Err(NamedIoError::InvalidName);
    }
    crate::options::agree_values(comm, &[name.len() as u64])?;
    crate::mpi_io::check_allgather_limit(
        comm,
        name.len(),
        "named descriptor",
        "named descriptor allgather",
    )?;
    crate::mpi_io::agree_byte_content(comm, name.as_bytes()).map_err(|_| {
        IoError::CollectivePrecondition {
            phase: "named key agreement",
        }
    })?;
    Ok(())
}

fn allocate<C: CommunicatorCollectives>(
    comm: &C,
    bytes: &mut Vec<u8>,
    len: usize,
) -> Result<(), NamedIoError> {
    crate::mpi_io::reserve_agreed_with(comm, bytes, len, "named allocation", |_| {
        IoError::CollectivePrecondition {
            phase: "named allocation",
        }
    })?;
    Ok(())
}

fn prepared<C: CommunicatorCollectives, T>(
    comm: &C,
    value: Result<T, IoError>,
    phase: &'static str,
) -> Result<T, NamedIoError> {
    agree_phase(comm, value.is_ok(), phase)?;
    value.map_err(Into::into)
}

fn open_named<'c>(
    comm: &'c CartesianCommunicator,
    p: &CString,
    mode: FileOpenMode,
    info: Option<&InfoGuard>,
) -> Result<NativeFileScope<'c>, NamedIoError> {
    Ok(NativeFileScope::open_raw(
        comm,
        p,
        mode,
        info.map(|i| i.raw),
        Some("named file open"),
    )?)
}

#[derive(Clone)]
pub(crate) struct Rec {
    pub(crate) name: Vec<u8>,
    pub(crate) typ: u64,
    pub(crate) width: usize,
    pub(crate) global: Vec<usize>,
    pub(crate) extra: Vec<usize>,
    pub(crate) payload_offset: usize,
}

impl Rec {
    /// Converts one accepted record into its public catalog entry.
    ///
    /// Both catalog readers call this, so the same named file cannot describe
    /// itself differently through `read_mpi_named_catalog` and a session
    /// catalog. The name is the validated record name and named records carry
    /// no writer provenance.
    pub(crate) fn dataset_info(self) -> Option<crate::catalog::DatasetInfo> {
        let scalar_type = ScalarType::decode(self.typ, self.width as u64)?;
        let name = String::from_utf8(self.name).ok()?;
        Some(crate::catalog::DatasetInfo {
            name: Some(name),
            scalar_type,
            global_shape: self.global.into_iter().map(|x| x as u64).collect(),
            extra_shape: self.extra.into_iter().map(|x| x as u64).collect(),
            provenance: Vec::new(),
        })
    }
}

#[cfg(test)]
pub(crate) struct TestScanned {
    pub(crate) records: Vec<Rec>,
    pub(crate) tail: usize,
    pub(crate) size: usize,
}

#[cfg(test)]
pub(crate) struct TestScan {
    pub(crate) scanned: Result<TestScanned, NamedIoError>,
    pub(crate) allreduces: usize,
    pub(crate) broadcasts: usize,
    pub(crate) independent_reads: usize,
    pub(crate) collective_reads: usize,
}

const CATALOG_CHUNK_BYTES: usize = 1 << 30;

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScanFault {
    None,
    BodyAllocation,
    DimensionsAllocation,
    IndexAllocation,
    EncodeAllocation,
    ReportBroadcast,
    ReportValidation,
    ReceiveAllocation,
    Decode,
    ChunkBroadcast(usize),
}

#[cfg(test)]
thread_local! {
    static SCAN_COLLECTIVES: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static SCAN_FAULT: std::cell::Cell<ScanFault> = const { std::cell::Cell::new(ScanFault::None) };
    static SCAN_CHUNK_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(CATALOG_CHUNK_BYTES) };
}

#[cfg(test)]
fn bump_scan(allreduces: usize, broadcasts: usize) {
    SCAN_COLLECTIVES.with(|c| {
        let (a, b) = c.get();
        c.set((a + allreduces, b + broadcasts));
    });
}

#[cfg(test)]
pub(crate) fn set_scan_fault(fault: ScanFault) {
    SCAN_FAULT.with(|current| current.set(fault));
}

#[cfg(test)]
pub(crate) fn set_catalog_chunk_bytes(bytes: usize) {
    SCAN_CHUNK_BYTES.with(|current| current.set(bytes));
}

#[cfg(test)]
fn scan_fault(fault: ScanFault) -> bool {
    SCAN_FAULT.with(|current| current.get() == fault)
}

#[cfg(test)]
pub(crate) fn scan_path_for_test(
    comm: &CartesianCommunicator,
    path: &Path,
    max_records: usize,
) -> Result<TestScan, NamedIoError> {
    open_named(comm, &path_cstring(path)?, FileOpenMode::Read, None)?.run_with_handler(
        None,
        "named file error-handler setup",
        false,
        |scope| {
            let (ar0, bc0) = SCAN_COLLECTIVES.with(std::cell::Cell::get);
            let at0 = ffi::test_at_calls();
            let scanned =
                scan_file_bounded(comm, scope.file(), max_records).map(|(records, tail, size)| {
                    TestScanned {
                        records,
                        tail,
                        size,
                    }
                });
            let (ar1, bc1) = SCAN_COLLECTIVES.with(std::cell::Cell::get);
            let at1 = ffi::test_at_calls();
            Ok(TestScan {
                scanned,
                allreduces: ar1 - ar0,
                broadcasts: bc1 - bc0,
                independent_reads: at1[3] - at0[3],
                collective_reads: at1[2] - at0[2],
            })
        },
    )
}

fn catalog_chunk_bytes() -> usize {
    #[cfg(test)]
    {
        SCAN_CHUNK_BYTES.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        CATALOG_CHUNK_BYTES
    }
}

fn scan_agree<C: CommunicatorCollectives>(
    comm: &C,
    local_ok: bool,
    phase: &'static str,
) -> Result<(), NamedIoError> {
    #[cfg(test)]
    bump_scan(1, 0);
    agree_phase(comm, local_ok, phase).map_err(NamedIoError::Io)
}

fn scan_bcast<C: CommunicatorCollectives>(
    comm: &C,
    bytes: &mut [u8],
    _chunk_index: usize,
    phase: &'static str,
) -> Result<(), NamedIoError> {
    let code = ffi::bcast_bytes(comm.as_raw(), 0, bytes);
    #[cfg(test)]
    let code = if scan_fault(if _chunk_index == 0 {
        ScanFault::ReportBroadcast
    } else {
        ScanFault::ChunkBroadcast(_chunk_index)
    }) {
        mpi::ffi::MPI_ERR_OTHER as i32
    } else {
        code
    };
    #[cfg(test)]
    bump_scan(0, 1);
    scan_agree(comm, code == ffi::MPI_SUCCESS as i32, phase)
}

fn root_read(file: ffi::MPI_File, offset: usize, bytes: &mut [u8]) -> Result<(), u64> {
    let offset = i64::try_from(offset).map_err(|_| STATUS_METADATA_READ)?;
    match ffi::file_read_at(file, offset, bytes, false) {
        Ok(read) if read == bytes.len() => Ok(()),
        _ => Err(STATUS_METADATA_READ),
    }
}

/// The fields one named record offers to the shared acceptance rule.
///
/// `scan_root` fills them from the container and `decode_catalog` from the
/// broadcast catalog. The two paths read bytes differently, but one rule
/// decides whether a record is accepted, so a record rank zero accepted cannot
/// be rejected by the ranks that decode the broadcast catalog.
struct RecordFields<'a> {
    name: &'a [u8],
    typ: u64,
    width: usize,
    metadata_len: usize,
    /// The declared payload byte count, when the container states it. The
    /// broadcast catalog derives it from the next record offset instead.
    payload: Option<usize>,
    global: &'a [usize],
    extra: &'a [usize],
}

/// Returns the payload byte count of an accepted record, or `None` when the
/// record is rejected.
///
/// The rule covers a non-empty valid name, the spatial/extra rank bounds and
/// their sum, the metadata length implied by that rank, the checked element
/// product, the scalar code/width pair, and a declared `payload` equal to
/// `elements * width`.
fn accept_record(fields: RecordFields<'_>) -> Option<usize> {
    let check = check_record(fields)?;
    (check.scalar == NamedRecordScalar::Supported).then_some(check.payload_bytes)
}

/// Checks a structurally valid record and whether this version reads its
/// scalar. A retired scalar must keep its historical width, so a retired code
/// never hides other damage.
fn check_record(fields: RecordFields<'_>) -> Option<NamedRecordCheck> {
    let RecordFields {
        name,
        typ,
        width,
        metadata_len,
        payload,
        global,
        extra,
    } = fields;
    let scalar_status = if ScalarType::decode(typ, width as u64).is_some() {
        Some(NamedRecordScalar::Supported)
    } else if crate::format::retired_scalar_width(typ) == Some(width) {
        Some(NamedRecordScalar::Retired)
    } else {
        None
    };
    mpi_protocol_kernel::check_named_record(
        width,
        metadata_len,
        payload,
        global,
        extra,
        valid_name_bytes(name),
        scalar_status,
    )
}

/// Rank zero scans metadata with independent reads. Payload bytes never enter
/// its buffers.
fn scan_root(
    file: ffi::MPI_File,
    size: usize,
    max_records: usize,
) -> Result<(Vec<Rec>, usize), u64> {
    if size < CONTAINER_BYTES {
        return Err(STATUS_CONTAINER_HEADER);
    }
    let mut header = [0u8; CONTAINER_BYTES];
    root_read(file, 0, &mut header)?;
    if !mpi_protocol_kernel::valid_named_container_header(&header) {
        return Err(STATUS_CONTAINER_HEADER);
    }
    let mut p = CONTAINER_BYTES;
    let mut out: Vec<Rec> = Vec::new();
    let mut names: std::collections::HashSet<Vec<u8>> = std::collections::HashSet::new();
    while p < size {
        if out.len() == max_records {
            return Err(STATUS_RECORD_LIMIT);
        }
        if size - p < RECORD_HEADER_BYTES {
            break;
        }
        let mut rh = [0u8; RECORD_HEADER_BYTES];
        root_read(file, p, &mut rh)?;
        let Some(record_header) = mpi_protocol_kernel::parse_named_record_header(&rh, p, size)
        else {
            break;
        };
        let (nl, ml, payload, end, body_len) = (
            record_header.name_len,
            record_header.metadata_len,
            record_header.payload_len,
            record_header.end_offset,
            record_header.body_len,
        );
        let mut body = Vec::new();
        let body_allocated = body.try_reserve_exact(body_len).is_ok();
        #[cfg(test)]
        let body_allocated = body_allocated && !scan_fault(ScanFault::BodyAllocation);
        if !body_allocated {
            return Err(STATUS_ALLOCATION);
        }
        body.resize(body_len, 0);
        root_read(file, p + RECORD_HEADER_BYTES, &mut body)?;
        let name = &body[..nl];
        if names.contains(name) {
            break;
        }
        let meta = &body[nl..];
        let nr = match u64at(meta, 0).and_then(|x| usize::try_from(x).ok()) {
            Some(x) if x > 0 && x <= MAX_PROTOCOL_RANK => x,
            _ => break,
        };
        let er = match u64at(meta, 8).and_then(|x| usize::try_from(x).ok()) {
            Some(x) if x <= MAX_PROTOCOL_RANK => x,
            _ => break,
        };
        let rank = match named_record_layout(nr, er, ml) {
            Some(rank) => rank,
            None => break,
        };
        let mut dims = Vec::new();
        let dims_allocated = dims.try_reserve_exact(rank).is_ok();
        #[cfg(test)]
        let dims_allocated = dims_allocated && !scan_fault(ScanFault::DimensionsAllocation);
        if !dims_allocated {
            return Err(STATUS_DIMENSIONS_ALLOCATION);
        }
        for i in 0..rank {
            match u64at(meta, 16 + i * 8).and_then(|x| usize::try_from(x).ok()) {
                Some(x) => dims.push(x),
                None => break,
            }
        }
        if dims.len() != rank {
            break;
        }
        let typ = match u64at(&rh, 48) {
            Some(x) => x,
            None => break,
        };
        let width = match u64at(&rh, 56).and_then(|x| usize::try_from(x).ok()) {
            Some(x) => x,
            None => break,
        };
        let fields = RecordFields {
            name,
            typ,
            width,
            metadata_len: ml,
            payload: Some(payload),
            global: &dims[..nr],
            extra: &dims[nr..],
        };
        let Some(NamedRecordCheck { scalar, .. }) = check_record(fields) else {
            break;
        };
        let mut marker = [0u8; 8];
        root_read(file, end - 8, &mut marker)?;
        if u64::from_le_bytes(marker) != COMMIT_MARKER {
            break;
        }
        // A committed, otherwise valid record whose scalar this version no
        // longer reads is a named failure, not a broken tail.
        if scalar == NamedRecordScalar::Retired {
            return Err(STATUS_UNSUPPORTED_SCALAR | typ);
        }
        let mut extra = Vec::new();
        let mut key = Vec::new();
        let mut set_key = Vec::new();
        let allocated = extra.try_reserve_exact(er).is_ok()
            && key.try_reserve_exact(nl).is_ok()
            && set_key.try_reserve_exact(nl).is_ok()
            && out.try_reserve(1).is_ok()
            && names.try_reserve(1).is_ok();
        #[cfg(test)]
        let allocated = allocated && !scan_fault(ScanFault::IndexAllocation);
        if !allocated {
            return Err(STATUS_INDEX_ALLOCATION);
        }
        extra.extend_from_slice(&dims[nr..]);
        set_key.extend_from_slice(name);
        dims.truncate(nr);
        key.extend_from_slice(name);
        names.insert(set_key);
        out.push(Rec {
            name: key,
            typ,
            width,
            global: dims,
            extra,
            payload_offset: p + RECORD_HEADER_BYTES + nl + ml,
        });
        p = end;
    }
    Ok((out, p))
}

pub(crate) fn encode_catalog(records: &[Rec]) -> Result<Vec<u8>, u64> {
    let mut catalog_len = 0u64;
    for record in records {
        catalog_len = mpi_protocol_kernel::named_catalog_add_entry_len(
            catalog_len,
            record.name.len(),
            record.global.len(),
            record.extra.len(),
        )
        .map_err(|_| STATUS_CATALOG_BYTES)?;
    }
    let catalog_len = mpi_protocol_kernel::checked_catalog_len_usize(catalog_len)
        .map_err(|_| STATUS_CATALOG_BYTES)?;
    let mut out = Vec::new();
    let prepared = out.try_reserve_exact(catalog_len).is_ok();
    #[cfg(test)]
    let prepared = prepared && !scan_fault(ScanFault::EncodeAllocation);
    if !prepared {
        return Err(STATUS_CATALOG_ENCODING);
    }
    for record in records {
        put(&mut out, record.name.len() as u64);
        put(&mut out, record.typ);
        put(&mut out, record.width as u64);
        put(&mut out, record.global.len() as u64);
        put(&mut out, record.extra.len() as u64);
        put(&mut out, record.payload_offset as u64);
        out.extend_from_slice(&record.name);
        for &dim in record.global.iter().chain(record.extra.iter()) {
            put(&mut out, dim as u64);
        }
    }
    debug_assert_eq!(out.len(), catalog_len);
    Ok(out)
}

fn catalog_word(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let word = u64at(bytes, *at)?;
    *at = at.checked_add(8)?;
    Some(word)
}

fn catalog_slice<'a>(bytes: &'a [u8], at: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = at.checked_add(len)?;
    let slice = bytes.get(*at..end)?;
    *at = end;
    Some(slice)
}

pub(crate) fn decode_catalog(
    bytes: &[u8],
    count: usize,
    tail: usize,
    size: usize,
) -> Option<Vec<Rec>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count).ok()?;
    let mut at = 0usize;
    let mut start = CONTAINER_BYTES;
    for _ in 0..count {
        let name_len = usize::try_from(catalog_word(bytes, &mut at)?).ok()?;
        if name_len == 0 || name_len > MAX_NAME {
            return None;
        }
        let typ = catalog_word(bytes, &mut at)?;
        let width = usize::try_from(catalog_word(bytes, &mut at)?).ok()?;
        let spatial = usize::try_from(catalog_word(bytes, &mut at)?).ok()?;
        let extra_rank = usize::try_from(catalog_word(bytes, &mut at)?).ok()?;
        let payload_offset = usize::try_from(catalog_word(bytes, &mut at)?).ok()?;
        let metadata_len = 16usize.checked_add(spatial.checked_add(extra_rank)?.checked_mul(8)?)?;
        let rank = named_record_layout(spatial, extra_rank, metadata_len)?;
        let name = catalog_slice(bytes, &mut at, name_len)?;
        // Offset accounting stays structural: it decides where the next record
        // starts, not whether this one is accepted.
        let header_len = RECORD_HEADER_BYTES
            .checked_add(name_len)?
            .checked_add(metadata_len)?;
        if payload_offset.checked_sub(header_len)? != start {
            return None;
        }
        if bytes.len().checked_sub(at)? < rank.checked_mul(8)? {
            return None;
        }
        let mut global = Vec::new();
        global.try_reserve_exact(spatial).ok()?;
        for _ in 0..spatial {
            global.push(usize::try_from(catalog_word(bytes, &mut at)?).ok()?);
        }
        let mut extra = Vec::new();
        extra.try_reserve_exact(extra_rank).ok()?;
        for _ in 0..extra_rank {
            extra.push(usize::try_from(catalog_word(bytes, &mut at)?).ok()?);
        }
        // A retired scalar code never reaches this decode: rank zero's scan
        // stops the whole catalog first and that status is already agreed.
        let payload = accept_record(RecordFields {
            name,
            typ,
            width,
            metadata_len,
            payload: None,
            global: &global,
            extra: &extra,
        })?;
        let end = payload_offset.checked_add(payload)?.checked_add(8)?;
        if end > size || i64::try_from(end).is_err() {
            return None;
        }
        let mut owned = Vec::new();
        owned.try_reserve_exact(name_len).ok()?;
        owned.extend_from_slice(name);
        out.push(Rec {
            name: owned,
            typ,
            width,
            global,
            extra,
            payload_offset,
        });
        start = end;
    }
    if at != bytes.len() || start != tail {
        return None;
    }
    Some(out)
}

fn failure_status(status: u64) -> Option<NamedIoError> {
    use NamedFailureKind::*;
    let io = match mpi_protocol_kernel::decode_named_failure_status(status)? {
        UnsupportedScalar { code } => IoError::UnsupportedScalar { code },
        ContainerHeader => IoError::InvalidFile {
            reason: "named container header",
        },
        kind @ (ContainerSize | RecordLimit | CatalogBytes) => IoError::SizeLimit {
            what: match kind {
                ContainerSize => "container size",
                RecordLimit => "catalog dataset count",
                _ => "named catalog bytes",
            },
        },
        kind => IoError::CollectivePrecondition {
            phase: match kind {
                MetadataRead => "named metadata read",
                Allocation => "named allocation",
                DimensionsAllocation => "named dimensions allocation",
                IndexAllocation => "named record index allocation",
                _ => "named catalog encoding",
            },
        },
    };
    Some(NamedIoError::Io(io))
}

/// Scan only fixed headers, names, metadata, and commit markers. Rank zero
/// reads them independently; the parsed catalog is broadcast once for catalogs
/// up to 1 GiB and once per additional 1 GiB chunk.
fn scan_file<C: CommunicatorCollectives>(
    comm: &C,
    file: ffi::MPI_File,
) -> Result<(Vec<Rec>, usize, usize), NamedIoError> {
    scan_file_bounded(comm, file, usize::MAX)
}

/// Scan metadata with collectives independent of the record count. Rank zero
/// scans metadata with independent reads; payload bytes are skipped. The
/// encoded catalog is broadcast in chunks of at most 1 GiB, with an agreement
/// after every chunk. An empty catalog uses one zero-count broadcast. The scan
/// performs nine collectives for catalogs up to 1 GiB, then two more for each
/// additional chunk. This excludes caller-side collectives such as opening,
/// closing, resetting views, and transferring payloads.
pub(crate) fn scan_file_bounded<C: CommunicatorCollectives>(
    comm: &C,
    file: ffi::MPI_File,
    max_records: usize,
) -> Result<(Vec<Rec>, usize, usize), NamedIoError> {
    let native_size = ffi::file_get_size(file);
    scan_agree(comm, native_size.is_ok(), "MPI_File_get_size")?;
    let local_size = native_size.map_err(|code| {
        NamedIoError::Io(IoError::Mpi {
            operation: "MPI_File_get_size",
            code,
        })
    })?;
    #[cfg(test)]
    bump_scan(2, 0);
    crate::mpi_io::agree_file_size_value(comm, u64::try_from(local_size).unwrap_or(u64::MAX))?;
    let size = usize::try_from(local_size).ok();

    let mut report = encode_named_report([0; 5]);
    let mut root_catalog: Option<Vec<u8>> = None;
    let mut root_records: Option<Vec<Rec>> = None;
    if comm.rank() == 0 {
        let outcome = match size {
            Some(size) => scan_root(file, size, max_records).and_then(|(records, tail)| {
                encode_catalog(&records).map(|catalog| (records, tail, catalog))
            }),
            None => Err(STATUS_CONTAINER_SIZE),
        };
        match outcome {
            Ok((records, tail, catalog)) => {
                report = encode_named_report([
                    0,
                    catalog.len() as u64,
                    records.len() as u64,
                    tail as u64,
                    size.unwrap() as u64,
                ]);
                root_catalog = Some(catalog);
                root_records = Some(records);
            }
            Err(status) => report = encode_named_report([status, 0, 0, 0, 0]),
        }
    }
    scan_bcast(comm, &mut report, 0, "named catalog report broadcast")?;

    let fields = decode_named_report(&report);
    if fields[0] != 0 {
        if let Some(error) = failure_status(fields[0]) {
            return Err(error);
        }
        scan_agree(comm, false, "named catalog preparation")?;
        unreachable!("failed preparation agreement returned success");
    }

    let catalog_len = usize::try_from(fields[1]).ok();
    let count = usize::try_from(fields[2]).ok();
    let tail = usize::try_from(fields[3]).ok();
    let report_valid =
        size.zip(catalog_len)
            .zip(count)
            .zip(tail)
            .is_some_and(|(((size, len), count), tail)| {
                usize::try_from(fields[4]).ok() == Some(size)
                    && (CONTAINER_BYTES..=size).contains(&tail)
                    && count <= max_records
                    && if count == 0 {
                        len == 0 && tail == CONTAINER_BYTES
                    } else {
                        count.checked_mul(48).is_some_and(|min| len >= min)
                    }
            });
    #[cfg(test)]
    let report_valid = report_valid && !scan_fault(ScanFault::ReportValidation);
    let catalog_len = catalog_len.unwrap_or(0);
    let mut receive = Vec::new();
    let receive_prepared = comm.rank() == 0 || receive.try_reserve_exact(catalog_len).is_ok();
    #[cfg(test)]
    let receive_prepared =
        receive_prepared && (comm.rank() == 0 || !scan_fault(ScanFault::ReceiveAllocation));
    scan_agree(
        comm,
        report_valid && receive_prepared,
        "named catalog preparation",
    )?;
    if comm.rank() != 0 {
        receive.resize(catalog_len, 0);
    }

    let (count, tail) = (
        count.expect("validated catalog count"),
        tail.expect("validated catalog tail"),
    );
    let chunk = catalog_chunk_bytes();
    for index in 1..=catalog_len.saturating_sub(1) / chunk + 1 {
        let start = (index - 1) * chunk;
        let range = start..start.saturating_add(chunk).min(catalog_len);
        let buf = if comm.rank() == 0 {
            &mut root_catalog.as_mut().expect("root catalog")[range]
        } else {
            &mut receive[range]
        };
        scan_bcast(comm, buf, index, "named catalog broadcast")?;
    }
    drop(root_catalog);

    let decoded =
        (comm.rank() != 0).then(|| decode_catalog(&receive, count, tail, size.unwrap_or(0)));
    let decode_ok = decoded.as_ref().is_none_or(Option::is_some);
    #[cfg(test)]
    let decode_ok = decode_ok && (comm.rank() == 0 || !scan_fault(ScanFault::Decode));
    scan_agree(comm, decode_ok, "named catalog decode")?;
    drop(receive);
    let records = match decoded {
        Some(Some(records)) => records,
        Some(None) => unreachable!("failed decode agreement returned success"),
        None => root_records.expect("root scan records"),
    };
    Ok((records, tail, size.unwrap_or(0)))
}

fn record<T: IoElement, const N: usize, const M: usize>(
    comm: &impl CommunicatorCollectives,
    name: &str,
    view: &PencilArrayView<'_, T, N, M>,
    offset: usize,
    phase: &'static str,
) -> Result<(Vec<u8>, usize), NamedIoError> {
    const NON_IO_REDUCTION_STANDIN: IoError = IoError::CollectivePrecondition {
        phase: "named record preparation",
    };
    let lim = |what| NamedIoError::Io(IoError::SizeLimit { what });
    let prepared = (|| -> Result<(Vec<u8>, usize), NamedIoError> {
        let global = view.pencil().global_shape();
        let extra = view.extra_shape().dimensions();
        let rank = N
            .checked_add(extra.len())
            .ok_or_else(|| lim("logical rank"))?;
        if !valid_name_bytes(name.as_bytes())
            || N == 0
            || N > MAX_PROTOCOL_RANK
            || extra.len() > MAX_PROTOCOL_RANK
            || rank > MAX_PROTOCOL_RANK
        {
            return Err(NamedIoError::InvalidName);
        }
        let elems = element_count(global)?
            .checked_mul(element_count(extra)?)
            .ok_or_else(|| lim("global elements"))?;
        let payload = elems.checked_mul(T::WIDTH).ok_or_else(|| lim("payload"))?;
        let meta_len = rank
            .checked_mul(8)
            .and_then(|n| 16usize.checked_add(n))
            .filter(|&n| n <= crate::MAX_HEADER_BYTES)
            .ok_or_else(|| lim("metadata"))?;
        let mut meta = try_vec_cap(meta_len)?;
        for &x in [N, extra.len()].iter().chain(global).chain(extra) {
            put(&mut meta, x as u64);
        }
        let header_len = RECORD_HEADER_BYTES + name.len() + meta.len();
        let total = header_len
            .checked_add(payload)
            .and_then(|x| x.checked_add(8))
            .filter(|&t| {
                offset
                    .checked_add(t)
                    .is_some_and(|e| i64::try_from(e).is_ok())
            })
            .ok_or_else(|| lim("record"))?;
        let mut h = try_vec_cap(header_len)?;
        if elems == 0 {
            global.iter().chain(extra).try_fold(1usize, |acc, &dim| {
                acc.checked_mul(dim)
                    .ok_or_else(|| lim("global element count"))
            })?;
        }
        h.extend_from_slice(RECORD_MAGIC);
        for w in [
            VERSION,
            name.len() as u64,
            meta.len() as u64,
            payload as u64,
            total as u64,
            T::CODE,
            T::WIDTH as u64,
            0,
        ] {
            put(&mut h, w);
        }
        h.extend_from_slice(name.as_bytes());
        h.extend_from_slice(&meta);
        Ok((h, offset + total))
    })();
    let local_error = match &prepared {
        Ok(_) => None,
        Err(NamedIoError::Io(error)) => Some(error),
        Err(_) => Some(&NON_IO_REDUCTION_STANDIN),
    };
    if let Err(agreement) =
        agree_mpi_preparation_with(comm, local_error, "global element count", phase)
    {
        return Err(match prepared {
            _ if matches!(
                &agreement,
                IoError::SizeLimit {
                    what: "global element count"
                }
            ) =>
            {
                agreement.into()
            }
            Err(NamedIoError::Io(local)) => {
                mpi_preparation_error_with(Some(local), agreement, "global element count").into()
            }
            Err(other) => other,
            Ok(_) => agreement.into(),
        });
    }
    prepared
}

macro_rules! named_wrapper {
    ($(#[$meta:meta])* write $fn_name:ident $(, $opt:ident : &MpiIoOptions)? => ($append:expr, $opt_expr:expr)) => {
        $(#[$meta])*
        pub fn $fn_name<P: AsRef<Path>, S: AsRef<str>, T: IoElement, const N: usize, const M: usize>(
            path: P,
            name: S,
            view: PencilArrayView<'_, T, N, M>,
            $($opt: &MpiIoOptions,)?
        ) -> Result<(), NamedIoError> {
            write_named(path.as_ref(), name.as_ref(), view, $append, false, $opt_expr, false)
        }
    };
    ($(#[$meta:meta])* read $fn_name:ident $(, $opt:ident : &MpiIoOptions)? => $opt_expr:expr) => {
        $(#[$meta])*
        pub fn $fn_name<P: AsRef<Path>, S: AsRef<str>, T: IoElement, const N: usize, const M: usize>(
            path: P,
            name: S,
            view: PencilArrayViewMut<'_, T, N, M>,
            $($opt: &MpiIoOptions,)?
        ) -> Result<(), NamedIoError> {
            read_named(path.as_ref(), name.as_ref(), view, false, $opt_expr)
        }
    };
}

named_wrapper! {
    /// Creates an exclusive v4 named container and collectively writes its first record.
    /// Keys are nonempty UTF-8 (at most 1024 bytes), without NUL; slashes are literal.
    /// Container offsets must fit MPI_Offset; local transfer counts and subarray
    /// dimensions must fit native MPI integers. Each record's local payload is limited
    /// to 2147483647 bytes/rank (`local_elements * scalar_width`; for `f64`, up to
    /// 268435455 elements), which is not a whole-container cap. If any rank exceeds
    /// it, every rank returns `NamedIoError::Io(IoError::SizeLimit { what: "MPI local
    /// byte count" })` before packing or staging that record.
    write write_mpi_named => (false, None)
}
named_wrapper! {
    /// Create a named MPI container with explicit native controls. Applies the same
    /// per-record MPI local payload limit as [`write_mpi_named`].
    write write_mpi_named_with_options, options: &MpiIoOptions => (false, Some(options))
}
named_wrapper! {
    /// Appends an independently committed record without modifying the committed prefix.
    /// Each appended record is independently limited to 2147483647 bytes/rank
    /// (`local_elements * scalar_width`; for `f64`, up to 268435455 elements), not
    /// the whole container; every rank returns the same wrapped `SizeLimit` as
    /// [`write_mpi_named`] before packing or staging that record. Duplicate keys and
    /// malformed or incomplete tails are rejected before writing.
    write append_mpi_named => (true, None)
}
named_wrapper! {
    /// Append a new name with native controls. Same-file writers require external
    /// serialization. Applies the same per-record MPI local payload limit as
    /// [`append_mpi_named`].
    write append_mpi_named_with_options, options: &MpiIoOptions => (true, Some(options))
}

/// Writes a prepared named collection after its caller agreed the options.
pub(crate) fn write_named_target<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    view: PencilArrayView<'_, T, N, M>,
    append: bool,
    options: &MpiIoOptions,
) -> Result<(), NamedIoError> {
    write_named(path, name, view, append, false, Some(options), true)
}

pub(crate) struct NamedProfile {
    pub(crate) write_layout: &'static str,
    pub(crate) payload_packing: &'static str,
    pub(crate) record_prep: &'static str,
    pub(crate) write_datatype: &'static str,
    pub(crate) header_flush: &'static str,
    pub(crate) write_phases: crate::mpi_io::WritePhases,
    pub(crate) commit_uncertain: &'static str,
    pub(crate) read_layout: &'static str,
    pub(crate) read_buffer_what: &'static str,
    pub(crate) read_size: &'static str,
    pub(crate) read_metadata: Option<&'static str>,
    pub(crate) read_datatype: &'static str,
    pub(crate) staging: &'static str,
    pub(crate) read_phases: crate::mpi_io::ReadPhases,
}

const SINGLE_PROFILE: NamedProfile = NamedProfile {
    write_layout: "named layout preparation",
    payload_packing: "named payload packing",
    record_prep: "named record preparation",
    write_datatype: "named datatype",
    header_flush: "named header flush",
    write_phases: crate::mpi_io::WritePhases {
        payload_view: "named payload view",
        payload_write: "named payload write",
        payload_flush: "named payload flush",
        marker_view: "named marker view",
        marker_write: "named metadata write",
        marker_flush: "named marker flush",
    },
    commit_uncertain: "named commit or cleanup",
    read_layout: "named read layout",
    read_buffer_what: "named read buffer",
    read_size: "named read size",
    read_metadata: None,
    read_datatype: "named read datatype",
    staging: "named physical staging",
    read_phases: crate::mpi_io::ReadPhases {
        view: "named read view",
        payload: "named payload read",
    },
};

pub(crate) const SESSION_PROFILE: NamedProfile = NamedProfile {
    write_layout: "session write layout",
    payload_packing: "session payload packing",
    record_prep: "session record preparation",
    write_datatype: "session write datatype",
    header_flush: "session header flush",
    write_phases: crate::mpi_io::WritePhases {
        payload_view: "session write view",
        payload_write: "session payload write",
        payload_flush: "session payload flush",
        marker_view: "session byte view reset",
        marker_write: "named metadata write",
        marker_flush: "session marker flush",
    },
    commit_uncertain: "session append or operation cleanup",
    read_layout: "session read layout",
    read_buffer_what: "session read buffer",
    read_size: "session read size",
    read_metadata: Some("session read metadata"),
    read_datatype: "session read datatype",
    staging: "session physical staging",
    read_phases: crate::mpi_io::ReadPhases {
        view: "session read view",
        payload: "session payload read",
    },
};

#[derive(Debug, thiserror::Error)]
pub(crate) enum RecordError {
    #[error(transparent)]
    Named(NamedIoError),
    #[error(transparent)]
    Io(IoError),
}

impl From<RecordError> for NamedIoError {
    fn from(error: RecordError) -> Self {
        match error {
            RecordError::Named(error) => error,
            RecordError::Io(error) => NamedIoError::Io(error),
        }
    }
}

pub(crate) fn ensure_complete_tail(tail: usize, size: usize) -> Result<usize, NamedIoError> {
    (tail == size)
        .then_some(size)
        .ok_or(NamedIoError::InvalidTail)
}

pub(crate) fn check_append_target(
    (records, tail, size): (Vec<Rec>, usize, usize),
    name: &str,
    max_records: Option<usize>,
) -> Result<usize, RecordError> {
    ensure_complete_tail(tail, size).map_err(RecordError::Named)?;
    if records.iter().any(|r| r.name == name.as_bytes()) {
        return Err(RecordError::Named(NamedIoError::DuplicateName));
    }
    if max_records.is_some_and(|max| records.len() == max) {
        return Err(RecordError::Io(IoError::SizeLimit {
            what: "session records",
        }));
    }
    Ok(size)
}

pub(crate) fn find_matching_record<T: IoElement>(
    comm: &CartesianCommunicator,
    records: &[Rec],
    name: &str,
    global: &[usize],
    extra: &[usize],
    agree_metadata: Option<&'static str>,
) -> Result<usize, RecordError> {
    let rec = records
        .iter()
        .find(|r| r.name == name.as_bytes())
        .ok_or(RecordError::Named(NamedIoError::NotFound))?;
    let matches =
        rec.typ == T::CODE && rec.width == T::WIDTH && rec.global == global && rec.extra == extra;
    match agree_metadata {
        Some(phase) => agree_phase(comm, matches, phase).map_err(RecordError::Io)?,
        None if !matches => {
            return Err(RecordError::Io(IoError::MetadataMismatch {
                field: "named record",
            }));
        }
        None => {}
    }
    Ok(rec.payload_offset)
}

pub(crate) fn prepare_write_payload<T: IoElement, const N: usize, const M: usize>(
    profile: &NamedProfile,
    comm: &CartesianCommunicator,
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<(MpiLayout, Vec<u8>), NamedIoError> {
    let layout = crate::mpi_io::prepared_layout(
        comm,
        view.pencil().global_shape(),
        view.extra_shape().dimensions(),
        &view.local_spatial_shape(),
        view.pencil().local_ranges(),
        view.len(),
        T::WIDTH,
        profile.write_layout,
    )
    .map_err(NamedIoError::Io)?;
    let packed = prepared(comm, pack_view(view), profile.payload_packing)?;
    Ok((layout, packed))
}

pub(crate) fn prepare_read_target<T: IoElement, const N: usize, const M: usize>(
    profile: &NamedProfile,
    comm: &CartesianCommunicator,
    target: &ReadTarget<'_, '_, T, N, M>,
    packed: &mut Vec<u8>,
) -> Result<MpiLayout, NamedIoError> {
    let layout = crate::mpi_io::prepared_layout(
        comm,
        target.pencil().global_shape(),
        target.extra(),
        &target.local_spatial_shape(),
        target.pencil().local_ranges(),
        target.len(),
        T::WIDTH,
        profile.read_layout,
    )
    .map_err(NamedIoError::Io)?;
    let size = prepared(
        comm,
        target
            .len()
            .checked_mul(T::WIDTH)
            .ok_or(IoError::SizeLimit {
                what: profile.read_buffer_what,
            }),
        profile.read_size,
    )?;
    allocate(comm, packed, size)?;
    Ok(layout)
}

fn preflight_path<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    options: Option<&MpiIoOptions>,
    operation: u64,
    agreed: bool,
    pencil: &Pencil<N, M>,
    extra: &[usize],
) -> Result<CString, NamedIoError> {
    let comm = pencil.topology().communicator();
    if !agreed {
        crate::mpi_io::descriptor_agreement(
            comm,
            path,
            operation,
            pencil,
            extra,
            T::CODE,
            T::WIDTH,
        )?;
        agree_name(comm, name)?;
        if let Some(options) = options {
            agree_options(comm, options, &[])?;
        }
    }
    prepared(comm, path_cstring(path), "named path preparation")
}

fn open_named_ready<'c, const N: usize, const M: usize>(
    comm: &'c CartesianCommunicator,
    pc: &CString,
    pencil: &Pencil<N, M>,
    options: Option<&MpiIoOptions>,
    agreed: bool,
    mode: FileOpenMode,
) -> Result<(NativeFileScope<'c>, Option<InfoGuard>, ffi::MPI_Info), NamedIoError> {
    if options.is_some() && !agreed {
        crate::options::agree_decomposition(pencil)?;
    }
    let info = options.map(|o| InfoGuard::new(comm, o)).transpose()?;
    let native_info = info.as_ref().map_or_else(ffi::info_null, |i| i.raw);
    let scope = open_named(comm, pc, mode, info.as_ref())?;
    Ok((scope, info, native_info))
}

pub(crate) fn write_named<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    view: PencilArrayView<'_, T, N, M>,
    append: bool,
    inject_post_cleanup_failure: bool,
    options: Option<&MpiIoOptions>,
    agreed: bool,
) -> Result<(), NamedIoError> {
    let comm = view.pencil().topology().communicator();
    let operation = match (options.is_some(), append) {
        (true, true) => OP_APPEND_OPTIONS,
        (true, false) => OP_WRITE_OPTIONS,
        (false, true) => OP_APPEND,
        (false, false) => OP_WRITE,
    };
    let pc = preflight_path::<T, N, M>(
        path,
        name,
        options,
        operation,
        agreed,
        view.pencil(),
        view.extra_shape().dimensions(),
    )?;
    let (layout, packed) = prepare_write_payload(&SINGLE_PROFILE, comm, &view)?;
    let (head, record_len) = record(comm, name, &view, 0, SINGLE_PROFILE.record_prep)?;
    let mode = if append {
        FileOpenMode::Update
    } else {
        FileOpenMode::Write
    };
    let (scope, info, native_info) =
        open_named_ready(comm, &pc, view.pencil(), options, agreed, mode)?;
    let (mut mutated, mut marker_attempted) = (false, false);
    let header = (!append).then(mpi_protocol_kernel::named_container_header);
    let result: Result<_, NamedIoError> =
        scope.run_with_handler(info, "named file error-handler setup", false, |scope| {
            let raw = scope.file();
            let offset = if append {
                check_append_target(scan_file(comm, raw)?, name, None)?
            } else {
                CONTAINER_BYTES
            };
            let end = offset
                .checked_add(record_len)
                .filter(|&n| i64::try_from(n).is_ok())
                .ok_or(IoError::SizeLimit {
                    what: "named container",
                })?;
            Ok(append_record(
                &SINGLE_PROFILE,
                comm,
                raw,
                native_info,
                options.map_or(MpiIoMode::Collective, |o| o.mode),
                &layout,
                header.as_ref().map(|h| h.as_slice()),
                offset,
                &head,
                &packed,
                end,
                &mut scope.datatype,
                &mut mutated,
                &mut marker_attempted,
            )?)
        });
    let cleanup = post_cleanup_gate(
        comm,
        inject_post_cleanup_failure,
        IoError::CommitUncertain {
            stage: "named post-cleanup result",
        },
        None,
    )
    .map_err(NamedIoError::from);
    finish_record_commit(
        result,
        cleanup,
        marker_attempted,
        SINGLE_PROFILE.commit_uncertain,
    )
}

fn write_metadata<C: CommunicatorCollectives>(
    comm: &C,
    file: ffi::MPI_File,
    offset: usize,
    bytes: &[u8],
) -> Result<(), NamedIoError> {
    write_root_bytes(comm, file, offset as i64, bytes, "named metadata write")
        .map_err(|(agreement, _)| agreement.into())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_record(
    profile: &NamedProfile,
    comm: &CartesianCommunicator,
    file: ffi::MPI_File,
    info: ffi::MPI_Info,
    mode: MpiIoMode,
    layout: &MpiLayout,
    container_header: Option<&[u8]>,
    offset: usize,
    head: &[u8],
    packed: &[u8],
    end: usize,
    datatype: &mut Option<DatatypeGuard>,
    mutated: &mut bool,
    marker_attempted: &mut bool,
) -> Result<(), RecordError> {
    let (native, filetype) =
        create_subarray_datatype(comm, layout, || IoError::CollectivePrecondition {
            phase: profile.write_datatype,
        })
        .map_err(RecordError::Io)?;
    *datatype = native;
    *mutated = true;
    if let Some(header) = container_header {
        write_metadata(comm, file, 0, header).map_err(RecordError::Named)?;
    }
    write_metadata(comm, file, offset, head).map_err(RecordError::Named)?;
    crate::mpi_io::sync_agreed(comm, file, profile.header_flush).map_err(RecordError::Io)?;
    crate::mpi_io::write_payload_and_commit(
        comm,
        file,
        info,
        mode,
        (offset + head.len()) as i64,
        packed,
        filetype,
        None,
        (end - 8) as i64,
        profile.write_phases,
        marker_attempted,
    )
    .map_err(|error| RecordError::Io(crate::mpi_io::write_payload_error(error)))
}

fn finish_record_commit<E: From<IoError>>(
    result: Result<(), E>,
    cleanup: Result<(), E>,
    marker_attempted: bool,
    uncertain_stage: &'static str,
) -> Result<(), E> {
    result?;
    if marker_attempted && cleanup.is_err() {
        return Err(IoError::CommitUncertain {
            stage: uncertain_stage,
        }
        .into());
    }
    cleanup
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read_record_payload<Plan>(
    profile: &NamedProfile,
    comm: &CartesianCommunicator,
    file: ffi::MPI_File,
    info: ffi::MPI_Info,
    mode: MpiIoMode,
    layout: &MpiLayout,
    payload_offset: usize,
    packed: &mut [u8],
    datatype: &mut Option<DatatypeGuard>,
    prepare_decode: impl FnOnce(&[u8]) -> Result<Plan, IoError>,
) -> Result<Plan, RecordError> {
    let (native, filetype) =
        create_subarray_datatype(comm, layout, || IoError::CollectivePrecondition {
            phase: profile.read_datatype,
        })
        .map_err(RecordError::Io)?;
    *datatype = native;
    crate::mpi_io::read_payload(
        comm,
        file,
        info,
        mode,
        payload_offset as i64,
        filetype,
        packed,
        profile.read_phases,
    )
    .map_err(|error| RecordError::Io(read_payload_error(error)))?;
    prepared(comm, prepare_decode(packed), profile.staging).map_err(RecordError::Named)
}

named_wrapper! {
    /// Reads a committed named record using collective MPI payload I/O.
    /// A damaged tail does not hide earlier records. The destination changes only
    /// after staging, native cleanup, and final collective success. Each record is
    /// subject to the 2147483647 bytes/rank local payload limit described by
    /// [`write_mpi_named`]; a rejected read leaves the destination unchanged.
    read read_mpi_named => None
}
named_wrapper! {
    /// Read a named MPI payload with explicit native controls. Applies the same
    /// per-record MPI local payload limit and destination guarantee as
    /// [`read_mpi_named`].
    read read_mpi_named_with_options, options: &MpiIoOptions => Some(options)
}

/// Reads into a single view or a collection of member views using one byte
/// payload. Collection callers prepare the target and its staging first.
pub(crate) fn read_named_target<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    target: ReadTarget<'_, '_, T, N, M>,
    options: Option<&MpiIoOptions>,
) -> Result<(), NamedIoError> {
    read_named_inner(path, name, target, false, options, true)
}

pub(crate) fn read_named<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    view: PencilArrayViewMut<'_, T, N, M>,
    inject_post_cleanup_failure: bool,
    options: Option<&MpiIoOptions>,
) -> Result<(), NamedIoError> {
    read_named_inner(
        path,
        name,
        ReadTarget::Single(view),
        inject_post_cleanup_failure,
        options,
        false,
    )
}

fn read_named_inner<T: IoElement, const N: usize, const M: usize>(
    path: &Path,
    name: &str,
    mut target: ReadTarget<'_, '_, T, N, M>,
    inject_post_cleanup_failure: bool,
    options: Option<&MpiIoOptions>,
    agreed: bool,
) -> Result<(), NamedIoError> {
    let mut packed = target.take_staging();
    let comm = target.pencil().topology().communicator();
    let operation = if options.is_some() {
        OP_READ_OPTIONS
    } else {
        OP_READ
    };
    let pc = preflight_path::<T, N, M>(
        path,
        name,
        options,
        operation,
        agreed,
        target.pencil(),
        target.extra(),
    )?;
    let layout = prepare_read_target::<T, N, M>(&SINGLE_PROFILE, comm, &target, &mut packed)?;
    let (scope, info, native_info) = open_named_ready(
        comm,
        &pc,
        target.pencil(),
        options,
        agreed,
        FileOpenMode::Read,
    )?;
    let result: Result<_, NamedIoError> =
        scope.run_with_handler(info, "named file error-handler setup", false, |scope| {
            let raw = scope.file();
            let (records, _, _) = scan_file(comm, raw)?;
            let payload_offset = find_matching_record::<T>(
                comm,
                &records,
                name,
                target.pencil().global_shape(),
                target.extra(),
                SINGLE_PROFILE.read_metadata,
            )?;
            Ok(read_record_payload(
                &SINGLE_PROFILE,
                comm,
                raw,
                native_info,
                options.map_or(MpiIoMode::Collective, |o| o.mode),
                &layout,
                payload_offset,
                &mut packed,
                &mut scope.datatype,
                |packed| target.prepare(packed),
            )?)
        });
    let cleanup = post_cleanup_gate(
        comm,
        crate::mpi_io::post_cleanup_failure_injected(inject_post_cleanup_failure),
        IoError::Native {
            operation: "named post-cleanup result",
            code: -1,
        },
        None,
    );
    let plan = result?;
    cleanup?;
    target.commit(plan, &packed);
    Ok(())
}
