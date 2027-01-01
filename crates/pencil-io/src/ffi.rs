//! Raw native boundary for the collective MPI and parallel HDF5 backends.
//! Serial HDF5 uses separate, lock-protected calls with RAII-owned handles.
//!
//! Every function below validates the Rust slice/handle preconditions at its
//! caller and keeps the corresponding FFI safety argument next to the unsafe
//! call.  No raw handle is exposed by the public crate API.

use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::os::raw::{c_int, c_void};
use std::ptr;

use mpi::ffi;

pub(crate) use mpi::ffi::{
    MPI_Comm, MPI_Datatype, MPI_Errhandler, MPI_File, MPI_Info, MPI_Offset, MPI_SUCCESS,
};

fn require_cleanup(ok: bool, abort_comm: ffi::MPI_Comm) {
    if !ok {
        abort_fail_stop(abort_comm);
    }
}

pub(crate) fn info_from_hints<I, K, V>(hints: I, abort_comm: MPI_Comm) -> Result<MPI_Info, i32>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    // SAFETY: MPI is initialized. Fixed, NUL-terminated buffers remain alive for
    // each Info_set; all partial native handles are released or fail-stop.
    unsafe {
        let mut info = ffi::RSMPI_INFO_NULL;
        let code = ffi::MPI_Info_create(&mut info);
        if code != ffi::MPI_SUCCESS as c_int {
            require_cleanup(
                info == ffi::RSMPI_INFO_NULL
                    || ffi::MPI_Info_free(&mut info) == ffi::MPI_SUCCESS as c_int,
                abort_comm,
            );
            return Err(code);
        }
        for (key, value) in hints {
            let (key, value) = (key.as_ref().as_bytes(), value.as_ref().as_bytes());
            let mut k = [0u8; ffi::MPI_MAX_INFO_KEY as usize];
            let mut v = [0u8; ffi::MPI_MAX_INFO_VAL as usize];
            let code = if key.is_empty()
                || value.is_empty()
                || key.len() >= k.len()
                || value.len() >= v.len()
                || key.contains(&0)
                || value.contains(&0)
            {
                ffi::MPI_ERR_ARG as c_int
            } else {
                k[..key.len()].copy_from_slice(key);
                v[..value.len()].copy_from_slice(value);
                #[cfg(test)]
                {
                    if FAIL_INFO_SET.with(|flag| flag.replace(false)) {
                        ffi::MPI_ERR_OTHER as c_int
                    } else {
                        ffi::MPI_Info_set(info, k.as_ptr().cast(), v.as_ptr().cast())
                    }
                }
                #[cfg(not(test))]
                {
                    ffi::MPI_Info_set(info, k.as_ptr().cast(), v.as_ptr().cast())
                }
            };
            if code != ffi::MPI_SUCCESS as c_int {
                require_cleanup(
                    ffi::MPI_Info_free(&mut info) == ffi::MPI_SUCCESS as c_int,
                    abort_comm,
                );
                return Err(code);
            }
        }
        Ok(info)
    }
}

pub(crate) fn info_free(info: &mut MPI_Info) -> i32 {
    // SAFETY: info is the uniquely owned live handle created by info_from_hints.
    unsafe { ffi::MPI_Info_free(info) }
}

pub(crate) fn info_null() -> MPI_Info {
    // SAFETY: MPI is initialized at all callers.
    unsafe { ffi::RSMPI_INFO_NULL }
}

pub(crate) fn mpi_is_finalized() -> Result<bool, i32> {
    let mut finalized = 0;
    // SAFETY: MPI_Finalized is permitted after finalization; output is live.
    let code = unsafe { ffi::MPI_Finalized(&mut finalized) };
    if code == ffi::MPI_SUCCESS as i32 {
        Ok(finalized != 0)
    } else {
        Err(code)
    }
}

pub(crate) fn comm_is_congruent(a: ffi::MPI_Comm, b: ffi::MPI_Comm) -> Result<bool, i32> {
    let mut relation = 0;
    // SAFETY: callers retain both live communicators for this local query.
    let code = unsafe { ffi::MPI_Comm_compare(a, b, &mut relation) };
    if code == ffi::MPI_SUCCESS as i32 {
        Ok(relation == ffi::MPI_IDENT as i32 || relation == ffi::MPI_CONGRUENT as i32)
    } else {
        Err(code)
    }
}

pub(crate) fn comm_dup(comm: ffi::MPI_Comm) -> Result<ffi::MPI_Comm, i32> {
    #[cfg(test)]
    DUPLICATE_CALLS.with(|calls| calls.set(calls.get() + 1));
    // SAFETY: `comm` is the live intracommunicator borrowed from a validated
    // pencil topology and all ranks call this collective in the same phase.
    unsafe {
        let mut duplicate = ffi::RSMPI_COMM_NULL;
        let code = ffi::MPI_Comm_dup(comm, &mut duplicate);
        if code == ffi::MPI_SUCCESS as c_int && duplicate != ffi::RSMPI_COMM_NULL {
            #[cfg(test)]
            crate::mpi_preflight_tests::record_native_wire(
                crate::mpi_preflight_tests::NativeWireCall::Dup(comm, duplicate),
            );
            Ok(duplicate)
        } else {
            Err(code)
        }
    }
}

pub(crate) fn comm_get_errhandler(comm: ffi::MPI_Comm) -> Result<ffi::MPI_Errhandler, i32> {
    // SAFETY: `comm` is a live communicator and `handler` points to writable
    // storage for the handler returned by MPI.
    unsafe {
        let mut handler = ffi::MPI_Errhandler(ptr::null_mut());
        let code = ffi::MPI_Comm_get_errhandler(comm, &mut handler);
        if code == ffi::MPI_SUCCESS as c_int {
            Ok(handler)
        } else {
            Err(code)
        }
    }
}

pub(crate) fn comm_set_errhandler(comm: ffi::MPI_Comm, handler: ffi::MPI_Errhandler) -> i32 {
    // SAFETY: `comm` is live and `handler` is either the saved live handler or
    // the predefined MPI_ERRORS_RETURN handler.
    unsafe { ffi::MPI_Comm_set_errhandler(comm, handler) }
}

pub(crate) fn comm_set_errors_return(comm: ffi::MPI_Comm) -> i32 {
    comm_set_errhandler(
        comm,
        // SAFETY: MPI_ERRORS_RETURN is a predefined handler valid after MPI initialization.
        unsafe { ffi::RSMPI_ERRORS_RETURN },
    )
}

pub(crate) fn errhandler_free(handler: &mut ffi::MPI_Errhandler) -> i32 {
    // SAFETY: `handler` is the reference returned by MPI_Comm_get_errhandler;
    // it is released after the communicator has been restored.
    unsafe { ffi::MPI_Errhandler_free(handler) }
}

pub(crate) fn comm_abort(comm: ffi::MPI_Comm, code: i32) -> i32 {
    // SAFETY: `comm` is live.  This is used only for an unrecoverable partial
    // native-resource state where returning would leak a collective handle.
    unsafe { ffi::MPI_Abort(comm, code) }
}

pub(crate) fn abort_fail_stop(comm: ffi::MPI_Comm) -> ! {
    // MPI_Abort is not allowed to fall through into a recoverable native
    // error. A broken MPI implementation that returns still gets process
    // termination.
    let _ = comm_abort(comm, 1);
    std::process::abort();
}

pub(crate) fn comm_free(comm: &mut ffi::MPI_Comm) -> i32 {
    // SAFETY: `comm` points to the live duplicate owned by this wrapper.  The
    // caller invokes this collective on every rank before MPI finalization.
    let code = unsafe { ffi::MPI_Comm_free(comm) };
    #[cfg(test)]
    let code = cleanup_fault(3, "MPI_Comm_free", code);
    code
}

pub(crate) fn file_open(
    comm: ffi::MPI_Comm,
    path: &CStr,
    mode: crate::mpi_io::FileOpenMode,
    info: Option<MPI_Info>,
) -> Result<ffi::MPI_File, i32> {
    use crate::mpi_io::FileOpenMode;
    let info = info.unwrap_or_else(info_null);
    // SAFETY: `path` is NUL-terminated for the duration of MPI_File_open,
    // `comm` is live, and all ranks enter the same collective call.
    unsafe {
        let mut file = ffi::RSMPI_FILE_NULL;
        let flags = match mode {
            FileOpenMode::Write => {
                (ffi::MPI_MODE_WRONLY | ffi::MPI_MODE_CREATE | ffi::MPI_MODE_EXCL) as c_int
            }
            FileOpenMode::Update => ffi::MPI_MODE_RDWR as c_int,
            FileOpenMode::Create => {
                (ffi::MPI_MODE_RDWR | ffi::MPI_MODE_CREATE | ffi::MPI_MODE_EXCL) as c_int
            }
            FileOpenMode::Read => ffi::MPI_MODE_RDONLY as c_int,
        };
        #[cfg(test)]
        inspect_info_argument(info, 0);
        #[cfg(test)]
        bump(&FILE_CALLS, 0);
        let code = ffi::MPI_File_open(comm, path.as_ptr(), flags, info, &mut file);
        if code == ffi::MPI_SUCCESS as c_int && file != ffi::RSMPI_FILE_NULL {
            Ok(file)
        } else {
            require_cleanup(file == ffi::RSMPI_FILE_NULL, comm);
            Err(code)
        }
    }
}

pub(crate) fn file_set_errors_return(file: ffi::MPI_File) -> i32 {
    // SAFETY: `file` is the live handle returned by MPI_File_open and the
    // predefined MPI_ERRORS_RETURN handler is valid for MPI files.
    unsafe { ffi::MPI_File_set_errhandler(file, ffi::RSMPI_ERRORS_RETURN) }
}

pub(crate) fn file_close(file: &mut ffi::MPI_File) -> i32 {
    #[cfg(test)]
    bump(&FILE_CALLS, 1);
    // SAFETY: `file` points to a live MPI file handle and all ranks call the
    // collective close while their duplicate communicator remains alive.
    let code = unsafe { ffi::MPI_File_close(file) };
    #[cfg(test)]
    let code = cleanup_fault(2, "MPI_File_close", code);
    code
}

pub(crate) fn file_get_size(file: ffi::MPI_File) -> Result<ffi::MPI_Offset, i32> {
    // SAFETY: `file` is live and `size` points to writable storage for MPI_Offset.
    unsafe {
        let mut size = 0;
        let code = ffi::MPI_File_get_size(file, &mut size);
        if code == ffi::MPI_SUCCESS as c_int {
            #[cfg(test)]
            match FAIL_GET_SIZE.with(std::cell::Cell::get) {
                GET_SIZE_ERROR => return Err(ffi::MPI_ERR_OTHER as i32),
                GET_SIZE_PLUS_ONE => return Ok(size.saturating_add(1)),
                _ => {}
            }
            Ok(size)
        } else {
            Err(code)
        }
    }
}

pub(crate) fn file_sync(file: ffi::MPI_File) -> i32 {
    // SAFETY: `file` is live and all ranks call this collective synchronization.
    let code = unsafe { ffi::MPI_File_sync(file) };
    #[cfg(test)]
    if FAIL_FILE_SYNC.with(|f| f.replace(false)) {
        return ffi::MPI_ERR_OTHER as i32;
    }
    code
}

pub(crate) fn file_set_view_with_info(
    file: ffi::MPI_File,
    displacement: ffi::MPI_Offset,
    filetype: ffi::MPI_Datatype,
    info: MPI_Info,
) -> i32 {
    // SAFETY: `file` and `filetype` are live; the static data representation and
    // null info handle are valid MPI constants.  The filetype was committed
    // by the caller or is the predefined byte type.
    unsafe {
        static DATAREP: &[u8] = b"native\0";
        #[cfg(test)]
        inspect_info_argument(info, 1);
        #[cfg(test)]
        bump(&FILE_CALLS, 3);
        let code = ffi::MPI_File_set_view(
            file,
            displacement,
            ffi::RSMPI_UINT8_T,
            filetype,
            DATAREP.as_ptr().cast(),
            info,
        );
        #[cfg(test)]
        if displacement == 0 && take_post_call_byte_reset_fault() {
            return ffi::MPI_ERR_OTHER as i32;
        }
        code
    }
}

fn byte_transfer_result(code: c_int, status: &ffi::MPI_Status) -> Result<usize, i32> {
    if code != ffi::MPI_SUCCESS as c_int {
        return Err(code);
    }
    let mut actual = 0;
    // SAFETY: callers supply the status of a completed byte transfer while MPI
    // is initialized; the predefined datatype and writable count are valid.
    let count_code = unsafe { ffi::MPI_Get_count(status, ffi::RSMPI_UINT8_T, &mut actual) };
    if count_code != ffi::MPI_SUCCESS as c_int || actual < 0 {
        return Err(if count_code == ffi::MPI_SUCCESS as c_int {
            ffi::MPI_ERR_OTHER as i32
        } else {
            count_code
        });
    }
    Ok(actual as usize)
}

enum Buf<'a> {
    Write(&'a [u8]),
    Read(&'a mut [u8]),
}

fn byte_transfer(
    file: ffi::MPI_File,
    offset: Option<ffi::MPI_Offset>,
    collective: bool,
    buf: Buf<'_>,
) -> Result<usize, i32> {
    let len = match &buf {
        Buf::Write(b) => b.len(),
        Buf::Read(b) => b.len(),
    };
    #[cfg(test)]
    let write = matches!(buf, Buf::Write(_));
    #[cfg(test)]
    if offset.is_none() {
        bump(
            &PAYLOAD_CALLS,
            usize::from(!write) * 2 + usize::from(!collective),
        );
    }
    let count = c_int::try_from(len).map_err(|_| ffi::MPI_ERR_COUNT as i32)?;
    #[cfg(test)]
    if offset.is_some() {
        record_at(write, collective, len);
    }
    // SAFETY: `file` is a live open handle; each arm passes a live borrowed
    // slice of `count` bytes (or a null pointer when `count == 0`), the
    // predefined `RSMPI_UINT8_T` datatype, and an `offset` that callers keep
    // non-negative within the `MpiLayout`, chunked or named-record bounds.
    unsafe {
        let mut status = MaybeUninit::<ffi::MPI_Status>::zeroed().assume_init();
        let dt = ffi::RSMPI_UINT8_T;
        let code = match buf {
            Buf::Write(bytes) => {
                let p = if bytes.is_empty() {
                    ptr::null()
                } else {
                    bytes.as_ptr().cast()
                };
                match (offset, collective) {
                    (None, true) => ffi::MPI_File_write_all(file, p, count, dt, &mut status),
                    (None, false) => ffi::MPI_File_write(file, p, count, dt, &mut status),
                    (Some(o), true) => {
                        ffi::MPI_File_write_at_all(file, o, p, count, dt, &mut status)
                    }
                    (Some(o), false) => ffi::MPI_File_write_at(file, o, p, count, dt, &mut status),
                }
            }
            Buf::Read(bytes) => {
                let p = if bytes.is_empty() {
                    ptr::null_mut()
                } else {
                    bytes.as_mut_ptr().cast()
                };
                match (offset, collective) {
                    (None, true) => ffi::MPI_File_read_all(file, p, count, dt, &mut status),
                    (None, false) => ffi::MPI_File_read(file, p, count, dt, &mut status),
                    (Some(o), true) => {
                        ffi::MPI_File_read_at_all(file, o, p, count, dt, &mut status)
                    }
                    (Some(o), false) => ffi::MPI_File_read_at(file, o, p, count, dt, &mut status),
                }
            }
        };
        let result = byte_transfer_result(code, &status);
        #[cfg(test)]
        if !write && offset.is_some() && !collective {
            match FAIL_INDEPENDENT_READ.with(std::cell::Cell::get) {
                1 => return Err(ffi::MPI_ERR_OTHER as i32),
                2 => return result.map(|read| read.saturating_sub(1)),
                _ => {}
            }
        }
        result
    }
}

pub(crate) fn file_write_at_all(
    file: ffi::MPI_File,
    offset: ffi::MPI_Offset,
    bytes: &[u8],
) -> Result<usize, i32> {
    file_write_at(file, offset, bytes, true)
}

pub(crate) fn file_write_at(
    file: ffi::MPI_File,
    offset: ffi::MPI_Offset,
    bytes: &[u8],
    collective: bool,
) -> Result<usize, i32> {
    byte_transfer(file, Some(offset), collective, Buf::Write(bytes))
}

pub(crate) fn file_read_at_all(
    file: ffi::MPI_File,
    offset: ffi::MPI_Offset,
    bytes: &mut [u8],
) -> Result<usize, i32> {
    file_read_at(file, offset, bytes, true)
}

pub(crate) fn file_read_at(
    file: ffi::MPI_File,
    offset: ffi::MPI_Offset,
    bytes: &mut [u8],
    collective: bool,
) -> Result<usize, i32> {
    byte_transfer(file, Some(offset), collective, Buf::Read(bytes))
}

pub(crate) fn file_write_all(file: ffi::MPI_File, bytes: &[u8]) -> Result<usize, i32> {
    byte_transfer(file, None, true, Buf::Write(bytes))
}

pub(crate) fn file_write_independent(file: ffi::MPI_File, bytes: &[u8]) -> Result<usize, i32> {
    byte_transfer(file, None, false, Buf::Write(bytes))
}

pub(crate) fn file_read_independent(file: ffi::MPI_File, bytes: &mut [u8]) -> Result<usize, i32> {
    byte_transfer(file, None, false, Buf::Read(bytes))
}

pub(crate) fn file_read_all(file: ffi::MPI_File, bytes: &mut [u8]) -> Result<usize, i32> {
    byte_transfer(file, None, true, Buf::Read(bytes))
}

pub(crate) fn byte_datatype() -> ffi::MPI_Datatype {
    // SAFETY: MPI_UINT8_T is a predefined datatype that remains valid until
    // MPI_Finalize, and this function is only used after MPI initialization.
    unsafe { ffi::RSMPI_UINT8_T }
}

pub(crate) fn type_create_subarray(
    global: &[c_int],
    local: &[c_int],
    starts: &[c_int],
    abort_comm: ffi::MPI_Comm,
) -> Result<ffi::MPI_Datatype, i32> {
    debug_assert_eq!(global.len(), local.len());
    debug_assert_eq!(global.len(), starts.len());
    // SAFETY: all slices have the same positive rank and remain borrowed for
    // the call; every entry was checked to fit c_int and the byte datatype is
    // a live predefined MPI datatype.
    unsafe {
        let mut datatype = ffi::RSMPI_DATATYPE_NULL;
        let rank = c_int::try_from(global.len()).map_err(|_| ffi::MPI_ERR_DIMS as i32)?;
        let code = ffi::MPI_Type_create_subarray(
            rank,
            global.as_ptr(),
            local.as_ptr(),
            starts.as_ptr(),
            ffi::MPI_ORDER_C as c_int,
            ffi::RSMPI_UINT8_T,
            &mut datatype,
        );
        if code != ffi::MPI_SUCCESS as c_int || datatype == ffi::RSMPI_DATATYPE_NULL {
            require_cleanup(
                datatype == ffi::RSMPI_DATATYPE_NULL
                    || ffi::MPI_Type_free(&mut datatype) == ffi::MPI_SUCCESS as c_int,
                abort_comm,
            );
            return Err(code);
        }
        let commit_code = ffi::MPI_Type_commit(&mut datatype);
        if commit_code != ffi::MPI_SUCCESS as c_int {
            require_cleanup(
                ffi::MPI_Type_free(&mut datatype) == ffi::MPI_SUCCESS as c_int,
                abort_comm,
            );
            return Err(commit_code);
        }
        Ok(datatype)
    }
}

pub(crate) fn type_free(datatype: &mut ffi::MPI_Datatype) -> i32 {
    #[cfg(test)]
    bump(&FILE_CALLS, 2);
    // SAFETY: `datatype` points to a live committed derived datatype owned by
    // this rank and no in-flight operation refers to it.
    let code = unsafe { ffi::MPI_Type_free(datatype) };
    #[cfg(test)]
    let code = cleanup_fault(1, "MPI_Type_free", code);
    code
}

pub(crate) fn bcast_bytes(comm: ffi::MPI_Comm, root: i32, bytes: &mut [u8]) -> i32 {
    let count = match c_int::try_from(bytes.len()) {
        Ok(value) => value,
        Err(_) => return ffi::MPI_ERR_COUNT as i32,
    };
    // SAFETY: RSMPI_UINT8_T is a predefined MPI datatype.
    let datatype = unsafe { ffi::RSMPI_UINT8_T };
    #[cfg(test)]
    crate::mpi_preflight_tests::record_native_wire(
        crate::mpi_preflight_tests::NativeWireCall::Bcast {
            comm,
            root,
            count,
            datatype,
        },
    );
    // SAFETY: `bytes` is writable for the duration of MPI_Bcast and the byte
    // datatype is predefined; all ranks pass the same count and root.
    let code = unsafe {
        ffi::MPI_Bcast(
            if bytes.is_empty() {
                ptr::null_mut()
            } else {
                bytes.as_mut_ptr().cast::<c_void>()
            },
            count,
            datatype,
            root,
            comm,
        )
    };
    #[cfg(test)]
    if code == ffi::MPI_SUCCESS as i32
        && crate::mpi_preflight_tests::FAIL_BCAST_ON_COUNT
            .with(|target| target.get() == Some(count))
    {
        return -5;
    }
    code
}

#[cfg(feature = "parallel-hdf5")]
pub(crate) mod hdf5 {
    use super::*;
    use hdf5_metno_sys::{
        h5::{self, hsize_t},
        h5a, h5d, h5f, h5g,
        h5i::hid_t,
        h5l, h5o,
        h5p::{self, H5P_DEFAULT},
        h5s, h5t, h5z,
    };

    #[cfg(test)]
    pub(crate) use super::test_hooks::FAIL_XFER_MODE;
    pub(crate) use crate::hdf5_schema::{attr_create, attr_exists};

    pub(crate) type Hid = hid_t;

    pub(crate) fn space_shape(space: Hid) -> Result<Vec<hsize_t>, i32> {
        crate::hdf5_schema::space_shape(space).map_err(|(_, code)| code)
    }

    fn owned(id: Hid) -> Result<Hid, i32> {
        if id < 0 { Err(id as i32) } else { Ok(id) }
    }

    fn tribool(code: i32) -> Result<bool, i32> {
        if code < 0 { Err(code) } else { Ok(code > 0) }
    }

    fn close_or_abort(code: i32, abort_comm: ffi::MPI_Comm) {
        super::require_cleanup(code >= 0, abort_comm);
    }

    macro_rules! h5 {
        ($body:expr) => {
            hdf5_metno::sync::sync(|| $body)
        };
    }

    macro_rules! h5_fns {
        ($($vis:vis fn $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block)+) => {
            $($vis fn $name($($arg: $ty),*) -> $ret {
                hdf5_metno::sync::sync(|| $body)
            })+
        };
    }

    pub(crate) fn file_open(fapl: Hid, path: &CStr, write: bool, update: bool) -> Result<Hid, i32> {
        #[cfg(test)]
        super::bump(&super::HDF_FILE_CALLS, 0);
        h5!(owned(
            // SAFETY: HDF5 is serialized by its crate-global lock; `fapl` and
            // `path` remain live for this collective call.
            unsafe {
                if update {
                    h5f::H5Fopen(path.as_ptr(), h5f::H5F_ACC_RDWR, fapl)
                } else if write {
                    h5f::H5Fcreate(path.as_ptr(), h5f::H5F_ACC_EXCL, H5P_DEFAULT, fapl)
                } else {
                    h5f::H5Fopen(path.as_ptr(), h5f::H5F_ACC_RDONLY, fapl)
                }
            }
        ))
    }

    pub(crate) fn file_close(file: &mut Hid) -> i32 {
        #[cfg(test)]
        super::bump(&super::HDF_FILE_CALLS, 1);
        // SAFETY: `file` is a live identifier owned by this rank and closed collectively.
        h5!(unsafe { h5f::H5Fclose(*file) })
    }

    pub(crate) fn dcpl_set_chunk(dcpl: Hid, dims: &[hsize_t]) -> i32 {
        let Ok(rank) = c_int::try_from(dims.len()) else {
            return -1;
        };
        // SAFETY: `dcpl` is live and `dims` has `rank` valid chunk extents.
        h5!(unsafe { h5p::H5Pset_chunk(dcpl, rank, dims.as_ptr()) })
    }

    pub(crate) fn dataspace_simple(dims: &[hsize_t]) -> Result<Hid, i32> {
        let rank = c_int::try_from(dims.len()).map_err(|_| -1)?;
        // SAFETY: `dims` has `rank` entries and remains borrowed; null maxdims sets fixed extents.
        h5!(owned(unsafe {
            h5s::H5Screate_simple(rank, dims.as_ptr(), ptr::null())
        }))
    }

    pub(crate) fn dataspace_chunked(dims: &[hsize_t], chunks: &[hsize_t]) -> Result<Hid, i32> {
        let mut max = [0 as hsize_t; crate::MAX_PROTOCOL_RANK];
        if dims.len() != chunks.len() || dims.len() > max.len() {
            return Err(-1);
        }
        for ((dst, &dim), &chunk) in max.iter_mut().zip(dims).zip(chunks) {
            *dst = dim.max(chunk);
        }
        // SAFETY: dimensions and maxima have checked equal rank accommodating chunks.
        h5!(owned(unsafe {
            h5s::H5Screate_simple(dims.len() as c_int, dims.as_ptr(), max.as_ptr())
        }))
    }

    pub(crate) fn dataspace_select_hyperslab(
        space: Hid,
        start: &[hsize_t],
        count: &[hsize_t],
        block: &[hsize_t],
    ) -> i32 {
        debug_assert_eq!(start.len(), count.len());
        debug_assert_eq!(start.len(), block.len());
        // SAFETY: `space` is live and `start`/`count`/`block` have equal rank; null stride uses unit stride.
        h5!(unsafe {
            h5s::H5Sselect_hyperslab(
                space,
                h5s::H5S_seloper_t::H5S_SELECT_SET,
                start.as_ptr(),
                ptr::null(),
                count.as_ptr(),
                block.as_ptr(),
            )
        })
    }

    pub(crate) fn type_from_kind(
        code: u64,
        width: usize,
        abort_comm: ffi::MPI_Comm,
    ) -> Result<Hid, i32> {
        crate::hdf5_schema::type_from_kind_with(code, width, true, || {
            super::abort_fail_stop(abort_comm)
        })
        .map_err(|(_, code)| code)
    }

    pub(crate) fn filter_info(filter: h5z::H5Z_filter_t) -> Result<u32, i32> {
        #[cfg(test)]
        if let Some(flags) = super::FILTER_CAPABILITIES.with(std::cell::Cell::get) {
            return Ok(flags);
        }
        h5!({
            let mut flags = 0u32;
            // SAFETY: `flags` is writable storage for the filter capability bitmask.
            let code = unsafe { h5z::H5Zget_filter_info(filter, &mut flags) };
            if code < 0 { Err(code) } else { Ok(flags) }
        })
    }

    #[derive(Clone, Copy)]
    pub(crate) enum LinkObjectType {
        Group,
        Dataset,
    }

    impl LinkObjectType {
        fn hdf5(self) -> h5o::H5O_type_t {
            match self {
                Self::Group => h5o::H5O_TYPE_GROUP,
                Self::Dataset => h5o::H5O_TYPE_DATASET,
            }
        }
    }

    /// Checks a link without resolving it until its class is known to be hard.
    pub(crate) fn link_is_hard_and_type(
        loc: Hid,
        name: &CStr,
        expected: LinkObjectType,
    ) -> Result<bool, i32> {
        Ok(hard_object_info(loc, name)?.is_some_and(|object| object.type_ == expected.hdf5()))
    }

    /// Identity of a hard-linked object. Never follows soft or external links.
    #[allow(clippy::unnecessary_cast)] // c_ulong is 32-bit on some targets.
    pub(crate) fn hard_object_identity(loc: Hid, name: &CStr) -> Result<(u64, u64), i32> {
        hard_object_info(loc, name)?
            .map(|object| (object.fileno as u64, object.addr))
            .ok_or(-1)
    }

    h5_fns! {
        pub(crate) fn plist_create(class: Hid) -> Result<Hid, i32> {
            // SAFETY: callers supply a live predefined property-list class.
            owned(unsafe { h5p::H5Pcreate(class) })
        }

        pub(crate) fn fapl_set_mpio(fapl: Hid, comm: ffi::MPI_Comm, info: ffi::MPI_Info) -> i32 {
            #[cfg(test)]
            super::inspect_info_argument(info, 2);
            // SAFETY: `fapl` and `comm` are live; `rsmpi-sys` handles wrap the same Open MPI ABI pointers.
            unsafe { h5p::H5Pset_fapl_mpio(fapl, comm.0 as _, info.0 as _) }
        }

        pub(crate) fn file_flush(file: Hid) -> i32 {
            // SAFETY: `file` is a live HDF5 file identifier and `H5F_SCOPE_GLOBAL` is valid.
            unsafe { h5f::H5Fflush(file, h5f::H5F_SCOPE_GLOBAL) }
        }

        pub(crate) fn group_create(file: Hid, name: &CStr) -> Result<Hid, i32> {
            // SAFETY: `file` and `name` are live for this collective metadata operation.
            owned(unsafe { h5g::H5Gcreate2(file, name.as_ptr(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) })
        }

        pub(crate) fn group_open(file: Hid, name: &CStr) -> Result<Hid, i32> {
            // SAFETY: `file` and `name` are live for this collective metadata operation.
            owned(unsafe { h5g::H5Gopen2(file, name.as_ptr(), H5P_DEFAULT) })
        }

        pub(crate) fn group_close(group: &mut Hid) -> i32 {
            // SAFETY: `group` points to a live group identifier owned here.
            unsafe { h5g::H5Gclose(*group) }
        }

        pub(crate) fn dataset_create(group: Hid, name: &CStr, datatype: Hid, space: Hid, dcpl: Hid) -> Result<Hid, i32> {
            // SAFETY: all identifiers and NUL-terminated `name` remain live through the create call.
            owned(unsafe { h5d::H5Dcreate2(group, name.as_ptr(), datatype, space, H5P_DEFAULT, dcpl, H5P_DEFAULT) })
        }

        pub(crate) fn link_exists(group: Hid, name: &CStr) -> Result<bool, i32> {
            // SAFETY: `group` and `name` are live for this metadata query.
            tribool(unsafe { h5l::H5Lexists(group, name.as_ptr(), H5P_DEFAULT) })
        }

        fn hard_object_info(loc: Hid, name: &CStr) -> Result<Option<h5o::H5O_info1_t>, i32> {
            // SAFETY: `loc`/`name` are live (HDF5 1.12 ABI); hard-link check precedes object lookup.
            unsafe {
                let mut link = h5l::H5L_info2_t::default();
                let code = h5l::H5Lget_info2(loc, name.as_ptr(), &mut link, H5P_DEFAULT);
                if code < 0 {
                    return Err(code as i32);
                }
                if link.type_ != h5l::H5L_TYPE_HARD {
                    return Ok(None);
                }
                let mut object = h5o::H5O_info1_t::default();
                let code = h5o::H5Oget_info_by_name2(loc, name.as_ptr(), &mut object, h5o::H5O_INFO_BASIC, H5P_DEFAULT);
                if code < 0 { Err(code as i32) } else { Ok(Some(object)) }
            }
        }

        pub(crate) fn dataset_open(group: Hid, name: &CStr) -> Result<Hid, i32> {
            // SAFETY: `group` and `name` are live for the collective open operation.
            owned(unsafe { h5d::H5Dopen2(group, name.as_ptr(), H5P_DEFAULT) })
        }

        pub(crate) fn dataset_close(dataset: &mut Hid) -> i32 {
            // SAFETY: `dataset` points to a live dataset identifier owned here.
            unsafe { h5d::H5Dclose(*dataset) }
        }

        pub(crate) fn dataset_space(dataset: Hid) -> Result<Hid, i32> {
            // SAFETY: `dataset` is live and `H5Dget_space` returns a new identifier.
            owned(unsafe { h5d::H5Dget_space(dataset) })
        }

        pub(crate) fn dataset_type(dataset: Hid) -> Result<Hid, i32> {
            // SAFETY: `dataset` is live and `H5Dget_type` returns a new identifier.
            owned(unsafe { h5d::H5Dget_type(dataset) })
        }

        pub(crate) fn dataspace_scalar() -> Result<Hid, i32> {
            // SAFETY: `H5S_SCALAR` is a valid HDF5 dataspace class.
            owned(unsafe { h5s::H5Screate(h5s::H5S_class_t::H5S_SCALAR) })
        }

        pub(crate) fn dataspace_close(space: &mut Hid) -> i32 {
            // SAFETY: `space` points to a live HDF5 dataspace identifier.
            unsafe { h5s::H5Sclose(*space) }
        }

        pub(crate) fn dataspace_select_none(space: Hid) -> i32 {
            // SAFETY: `space` is live and `H5Sselect_none` accepts all dataspace classes used here.
            unsafe { h5s::H5Sselect_none(space) }
        }

        pub(crate) fn type_copy(type_id: Hid) -> Result<Hid, i32> {
            // SAFETY: `type_id` is a live HDF5 datatype identifier.
            owned(unsafe { h5t::H5Tcopy(type_id) })
        }

        pub(crate) fn type_close(type_id: &mut Hid) -> i32 {
            // SAFETY: `type_id` points to a live datatype identifier owned here.
            unsafe { h5t::H5Tclose(*type_id) }
        }

        pub(crate) fn header_attribute_type_matches(type_id: Hid) -> bool {
            // SAFETY: `type_id` is live; every query only reads the datatype.
            unsafe {
                h5t::H5Tget_class(type_id) == h5t::H5T_class_t::H5T_INTEGER
                    && h5t::H5Tget_size(type_id) == 8
                    && h5t::H5Tequal(type_id, *hdf5_metno::globals::H5T_STD_U64LE) > 0
            }
        }

        pub(crate) fn type_matches(type_id: Hid, code: u64, width: usize, abort_comm: ffi::MPI_Comm) -> Result<bool, i32> {
            // SAFETY: `type_id` is live; queries write only local scalars and release member handles.
            unsafe {
                let class = h5t::H5Tget_class(type_id);
                if h5t::H5Tget_size(type_id) != width {
                    return Ok(false);
                }
                let Some(spec) = crate::hdf5_schema::scalar_spec(code) else {
                    return Ok(false);
                };
                if !spec.complex {
                    return Ok(h5t::H5Tequal(type_id, spec.base) > 0);
                }
                if class != h5t::H5T_class_t::H5T_COMPOUND || h5t::H5Tget_nmembers(type_id) != 2 {
                    return Ok(false);
                }
                let half = width / 2;
                for (index, expected_name, expected_offset) in [
                    (0u32, b"r".as_slice(), 0usize),
                    (1u32, b"i".as_slice(), half),
                ] {
                    let name = h5t::H5Tget_member_name(type_id, index);
                    if name.is_null() {
                        return Ok(false);
                    }
                    let actual_name = CStr::from_ptr(name).to_bytes();
                    let member_type = h5t::H5Tget_member_type(type_id, index);
                    let valid = actual_name == expected_name
                        && h5t::H5Tget_member_offset(type_id, index) == expected_offset
                        && member_type >= 0
                        && half == h5t::H5Tget_size(member_type)
                        && h5t::H5Tequal(member_type, spec.base) > 0;
                    close_or_abort(h5::H5free_memory(name.cast()), abort_comm);
                    if member_type >= 0 {
                        close_or_abort(h5t::H5Tclose(member_type), abort_comm);
                    }
                    if !valid {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }

        pub(crate) fn attr_open(obj: Hid, name: &CStr) -> Result<Hid, i32> {
            // SAFETY: `obj` and `name` are live for the duration of the open call.
            owned(unsafe { h5a::H5Aopen(obj, name.as_ptr(), H5P_DEFAULT) })
        }

        pub(crate) fn attr_write(attr: Hid, datatype: Hid, bytes: &[u8]) -> i32 {
            // SAFETY: `attr` and `datatype` are live; `bytes` covers the full attribute dataspace in `datatype`.
            unsafe {
                h5a::H5Awrite(attr, datatype, if bytes.is_empty() { ptr::null() } else { bytes.as_ptr().cast() })
            }
        }

        pub(crate) fn type_create_string(size: usize, abort_comm: ffi::MPI_Comm) -> Result<Hid, i32> {
            // SAFETY: `H5T_C_S1` is initialized; any partially configured copy is closed or fail-stopped.
            unsafe {
                let datatype = owned(h5t::H5Tcopy(*hdf5_metno::globals::H5T_C_S1))?;
                let valid = h5t::H5Tset_size(datatype, size) >= 0
                    && h5t::H5Tset_cset(datatype, h5t::H5T_cset_t::H5T_CSET_UTF8) >= 0
                    && h5t::H5Tset_strpad(datatype, h5t::H5T_str_t::H5T_STR_NULLTERM) >= 0;
                if valid {
                    Ok(datatype)
                } else {
                    close_or_abort(h5t::H5Tclose(datatype), abort_comm);
                    Err(-1)
                }
            }
        }

        pub(crate) fn type_size(type_id: Hid) -> Result<usize, i32> {
            // SAFETY: `type_id` is a live datatype identifier.
            let size = unsafe { h5t::H5Tget_size(type_id) };
            if size == 0 { Err(-1) } else { Ok(size) }
        }

        pub(crate) fn type_matches_string(type_id: Hid, size: usize) -> bool {
            // SAFETY: `type_id` is a live datatype identifier; every query is read-only.
            unsafe {
                h5t::H5Tget_class(type_id) == h5t::H5T_class_t::H5T_STRING
                    && h5t::H5Tget_size(type_id) == size
                    && h5t::H5Tis_variable_str(type_id) == 0
                    && h5t::H5Tget_cset(type_id) == h5t::H5T_cset_t::H5T_CSET_UTF8
                    && h5t::H5Tget_strpad(type_id) == h5t::H5T_str_t::H5T_STR_NULLTERM
            }
        }

        pub(crate) fn attr_read(attr: Hid, datatype: Hid, bytes: &mut [u8]) -> i32 {
            // SAFETY: `attr` and `datatype` are live; `bytes` is writable and sized for the full attribute dataspace in `datatype`.
            unsafe {
                h5a::H5Aread(attr, datatype, if bytes.is_empty() { ptr::null_mut() } else { bytes.as_mut_ptr().cast() })
            }
        }

        pub(crate) fn attr_space(attr: Hid) -> Result<Hid, i32> {
            // SAFETY: `attr` is live and `H5Aget_space` returns a new identifier.
            owned(unsafe { h5a::H5Aget_space(attr) })
        }

        pub(crate) fn attr_type(attr: Hid) -> Result<Hid, i32> {
            // SAFETY: `attr` is live and `H5Aget_type` returns a new identifier.
            owned(unsafe { h5a::H5Aget_type(attr) })
        }

        pub(crate) fn attr_close(attr: &mut Hid) -> i32 {
            // SAFETY: `attr` points to a live attribute identifier.
            unsafe { h5a::H5Aclose(*attr) }
        }

        pub(crate) fn space_is_scalar(space: Hid) -> bool {
            // SAFETY: `space` is a live dataspace for the duration of the query.
            unsafe { h5s::H5Sget_simple_extent_type(space) == h5s::H5S_class_t::H5S_SCALAR }
        }

        pub(crate) fn xfer_create(abort_comm: ffi::MPI_Comm, collective: bool) -> Result<Hid, i32> {
            // SAFETY: `H5P_DATASET_XFER` is live; any failed plist is closed or fail-stopped.
            unsafe {
                let id = owned(h5p::H5Pcreate(*hdf5_metno::globals::H5P_DATASET_XFER))?;
                let mode_id = id;
                #[cfg(test)]
                let mode_id = if FAIL_XFER_MODE.with(std::cell::Cell::get) { -1 } else { mode_id };
                let code = h5p::H5Pset_dxpl_mpio(
                    mode_id,
                    if collective {
                        h5p::H5FD_mpio_xfer_t::H5FD_MPIO_COLLECTIVE
                    } else {
                        h5p::H5FD_mpio_xfer_t::H5FD_MPIO_INDEPENDENT
                    },
                );
                if code < 0 {
                    close_or_abort(h5p::H5Pclose(id), abort_comm);
                    Err(code)
                } else {
                    Ok(id)
                }
            }
        }

        pub(crate) fn plist_close(plist: &mut Hid) -> i32 {
            // SAFETY: `plist` points to a live property-list identifier.
            unsafe { h5p::H5Pclose(*plist) }
        }

        pub(crate) fn group_link_count(group: Hid) -> Result<u64, i32> {
            // SAFETY: `group` is live and `info` is initialized to the native layout.
            unsafe {
                let mut info = h5g::H5G_info_t::default();
                let code = h5g::H5Gget_info(group, &mut info);
                if code < 0 { Err(code) } else { Ok(info.nlinks) }
            }
        }

        pub(crate) fn link_name_by_idx(group: Hid, index: u64, buffer: &mut [u8]) -> Result<usize, i32> {
            // SAFETY: `group` is live and `buffer` is writable for `buffer.len()` bytes.
            unsafe {
                let n = h5l::H5Lget_name_by_idx(
                    group,
                    c".".as_ptr(),
                    h5::H5_index_t::H5_INDEX_NAME,
                    h5::H5_iter_order_t::H5_ITER_INC,
                    index as hsize_t,
                    buffer.as_mut_ptr().cast(),
                    buffer.len(),
                    H5P_DEFAULT,
                );
                if n < 0 { Err(n as i32) } else { Ok(n as usize) }
            }
        }

        pub(crate) fn filter_avail(filter: h5z::H5Z_filter_t) -> bool {
            // SAFETY: called under the global HDF5 lock (`h5_fns!`) with a valid filter identifier.
            unsafe { h5z::H5Zfilter_avail(filter) > 0 }
        }

        pub(crate) fn plist_set_shuffle(plist: Hid) -> i32 {
            // SAFETY: `plist` is a live dataset creation property list.
            unsafe { h5p::H5Pset_shuffle(plist) }
        }

        pub(crate) fn plist_set_deflate(plist: Hid, level: u32) -> i32 {
            // SAFETY: `plist` is a live dataset creation property list.
            unsafe { h5p::H5Pset_deflate(plist, level) }
        }

        pub(crate) fn dataset_io(
            dataset: Hid,
            mem_type: Hid,
            mem_space: Hid,
            file_space: Hid,
            xfer: Hid,
            buffer: &mut [u8],
            write: bool,
        ) -> i32 {
            // SAFETY: all identifiers are live, `buffer` matches the selected count in `mem_type`,
            // and `xfer` matches the caller's collective or independent MPI participation.
            unsafe {
                #[cfg(test)]
                {
                    use h5p::H5FD_mpio_xfer_t;
                    let mut actual = H5FD_mpio_xfer_t::H5FD_MPIO_COLLECTIVE;
                    assert!(h5p::H5Pget_dxpl_mpio(xfer, &mut actual) >= 0);
                    super::bump(
                        &super::PAYLOAD_CALLS,
                        if actual == H5FD_mpio_xfer_t::H5FD_MPIO_INDEPENDENT { 5 } else { 4 },
                    );
                }
                if write {
                    let p = if buffer.is_empty() { ptr::null() } else { buffer.as_ptr().cast() };
                    h5d::H5Dwrite(dataset, mem_type, mem_space, file_space, xfer, p)
                } else {
                    let p = if buffer.is_empty() { ptr::null_mut() } else { buffer.as_mut_ptr().cast() };
                    h5d::H5Dread(dataset, mem_type, mem_space, file_space, xfer, p)
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) use test_hooks::*;

#[cfg(test)]
mod test_hooks {
    use super::*;
    use std::{cell::Cell, os::raw::c_char, thread::LocalKey};

    thread_local! {
        pub(crate) static DUPLICATE_CALLS: Cell<usize> = const { Cell::new(0) };
        pub(crate) static AT_CALLS: Cell<[usize; 5]> = const { Cell::new([0; 5]) };
        pub(crate) static FILE_CALLS: Cell<[usize; 4]> = const { Cell::new([0; 4]) };
        pub(crate) static FAIL_FILE_SYNC: Cell<bool> = const { Cell::new(false) };
        pub(crate) static FAIL_INFO_SET: Cell<bool> = const { Cell::new(false) };
        pub(crate) static FAIL_BYTE_RESET: Cell<usize> = const { Cell::new(0) };
        pub(crate) static FAIL_SESSION_CLEANUP: Cell<u8> = const { Cell::new(0) };
        pub(crate) static FAIL_GET_SIZE: Cell<u8> = const { Cell::new(0) };
        pub(crate) static FAIL_INDEPENDENT_READ: Cell<u8> = const { Cell::new(0) };
        pub(super) static PAYLOAD_CALLS: Cell<[usize; 6]> = const { Cell::new([0; 6]) };
        static INFO_ARGUMENTS: Cell<[i64; 3]> = const { Cell::new([-1; 3]) };
    }

    pub(super) const GET_SIZE_ERROR: u8 = 1;
    pub(super) const GET_SIZE_PLUS_ONE: u8 = 3;

    pub(super) fn take_post_call_byte_reset_fault() -> bool {
        FAIL_BYTE_RESET.with(|f| {
            let remaining = f.get();
            f.set(remaining.saturating_sub(1));
            remaining == 1
        })
    }

    #[cfg(feature = "parallel-hdf5")]
    thread_local! {
        pub(crate) static FILTER_CAPABILITIES: Cell<Option<u32>> = const { Cell::new(None) };
        pub(crate) static HDF_FILE_CALLS: Cell<[usize; 2]> = const { Cell::new([0; 2]) };
        pub(crate) static FAIL_XFER_MODE: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn bump<const N: usize>(calls: &'static LocalKey<Cell<[usize; N]>>, index: usize) {
        calls.with(|c| {
            let mut n = c.get();
            n[index] += 1;
            c.set(n);
        });
    }

    pub(super) fn record_at(write: bool, collective: bool, len: usize) {
        AT_CALLS.with(|c| {
            let mut n = c.get();
            n[usize::from(!write) * 2 + usize::from(!collective)] += 1;
            if !write {
                n[4] += len;
            }
            c.set(n);
        });
    }

    pub(super) fn cleanup_fault(stage: u8, name: &str, code: i32) -> i32 {
        if FAIL_SESSION_CLEANUP.with(|f| f.get() == stage) {
            eprintln!("{name} fault after native cleanup");
            ffi::MPI_ERR_OTHER as i32
        } else {
            code
        }
    }

    pub(super) fn inspect_info_argument(info: ffi::MPI_Info, index: usize) {
        let mut value = -1;
        // SAFETY: `info` is the live argument passed immediately to the native call;
        // `MPI_Info_get` writes at most the fixed buffer length including NUL.
        unsafe {
            if info != ffi::RSMPI_INFO_NULL {
                let mut bytes = [0 as c_char; 64];
                let mut flag = 0;
                assert_eq!(
                    ffi::MPI_Info_get(
                        info,
                        c"cb_buffer_size".as_ptr(),
                        63,
                        bytes.as_mut_ptr(),
                        &mut flag
                    ),
                    ffi::MPI_SUCCESS as i32
                );
                if flag != 0 {
                    value = CStr::from_ptr(bytes.as_ptr())
                        .to_str()
                        .unwrap()
                        .parse()
                        .unwrap();
                }
            }
        }
        INFO_ARGUMENTS.with(|c| {
            let mut args = c.get();
            args[index] = value;
            c.set(args);
        });
    }

    pub(crate) fn test_at_calls() -> [usize; 5] {
        AT_CALLS.with(Cell::get)
    }
    pub(crate) fn test_payload_calls() -> [usize; 6] {
        PAYLOAD_CALLS.with(Cell::get)
    }
    pub(crate) fn test_info_arguments() -> [i64; 3] {
        INFO_ARGUMENTS.with(Cell::get)
    }

    pub(crate) fn test_file_byte_offsets(file: MPI_File) -> [i64; 2] {
        // SAFETY: test supplies a retained live file; both outputs are writable.
        unsafe {
            let mut offsets = [0; 2];
            for (i, offset) in offsets.iter_mut().enumerate() {
                assert_eq!(
                    ffi::MPI_File_get_byte_offset(file, i as i64, offset),
                    ffi::MPI_SUCCESS as i32
                );
            }
            offsets
        }
    }

    pub(crate) fn test_comm_errhandler_token(comm: ffi::MPI_Comm) -> Result<i32, i32> {
        let mut handler = comm_get_errhandler(comm)?;
        // SAFETY: `handler` is the live value returned by `MPI_Comm_get_errhandler`.
        let token = unsafe { ffi::RSMPI_Errhandler_c2f(handler) };
        let code = errhandler_free(&mut handler);
        if code == ffi::MPI_SUCCESS as c_int {
            Ok(token)
        } else {
            Err(code)
        }
    }
}
