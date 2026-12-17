use crate::format::{IoElement, element_count, prepare_physical_decode};
use crate::mpi_io::{
    FileOpenMode, ReadPhases, aggregate_cleanup_result, agree_file_error_handler,
    agree_mpi_preparation, agree_phase, build_layout, checked_local_byte_count,
    create_subarray_datatype, descriptor_agreement, duplicate_comm, finish_resources,
    mpi_preparation_error, open_guarded, path_cstring, read_payload, read_payload_error,
};
use crate::mpi_protocol_kernel::{self, MpiProtocolKernelError};
use crate::options::{InfoGuard, RawByteOrder, RawReadOptions, agree_options};
use crate::{IoError, OP_READ_RAW_MPI, ffi};
use mpi::traits::Communicator;
use pencil_array::PencilArrayViewMut;
use std::path::Path;

/// Reads an explicitly requested raw `[spatial..., extra...]` logical
/// column-major payload.
///
/// The view supplies its type and global shape. No header, commit marker, format,
/// type or Julia-wire detection is performed. Prefix and trailing records are
/// allowed. Every rank participates even with independent payload transfers. The
/// local payload is limited to 2147483647 bytes/rank (`local_elements *
/// scalar_width`; for `f64`, up to 268435455 elements); every rank returns the
/// same `IoError::SizeLimit` with `what == "MPI local byte count"` before staging
/// when any rank exceeds it. The destination changes only after native cleanup and
/// collective agreement.
pub fn read_mpi_raw<P, T, const N: usize, const M: usize>(
    path: P,
    view: PencilArrayViewMut<'_, T, N, M>,
    options: RawReadOptions,
) -> Result<(), IoError>
where
    P: AsRef<Path>,
    T: IoElement,
{
    read_raw_inner(path, view, options, false)
}

#[cfg(test)]
pub(crate) fn read_raw_with_post_cleanup_failure<
    P: AsRef<Path>,
    T: IoElement,
    const N: usize,
    const M: usize,
>(
    path: P,
    view: PencilArrayViewMut<'_, T, N, M>,
    options: RawReadOptions,
) -> Result<(), IoError> {
    read_raw_inner(path, view, options, true)
}

fn read_raw_inner<P: AsRef<Path>, T: IoElement, const N: usize, const M: usize>(
    path: P,
    mut view: PencilArrayViewMut<'_, T, N, M>,
    options: RawReadOptions,
    inject_cleanup_failure: bool,
) -> Result<(), IoError> {
    let comm = view.pencil().topology().communicator();
    let global = view.pencil().global_shape();
    let extra = view.extra_shape().dimensions();
    descriptor_agreement(
        comm,
        path.as_ref(),
        OP_READ_RAW_MPI,
        view.pencil(),
        extra,
        T::CODE,
        T::WIDTH,
    )?;
    crate::options::agree_decomposition(view.pencil())?;
    agree_options(
        comm,
        &options.mpi,
        &[
            options.offset,
            options.endian as u64,
            options.endian.effective() as u64,
        ],
    )?;
    let preparation = (|| {
        let local_bytes = checked_local_byte_count(view.len(), T::WIDTH)?;
        let layout = build_layout(
            global,
            extra,
            &view.local_spatial_shape(),
            view.pencil().local_ranges(),
            view.len(),
            T::WIDTH,
        )?;
        let path = path_cstring(path.as_ref())?;
        let what = match mpi_protocol_kernel::raw_payload_bounds(
            element_count(global)?,
            element_count(extra)?,
            T::WIDTH,
            options.offset,
        ) {
            Ok(bounds) => return Ok((path, layout, bounds.offset, bounds.end, local_bytes)),
            Err(MpiProtocolKernelError::RawGlobalPayload) => "raw global payload",
            Err(MpiProtocolKernelError::RawPayloadEnd) => "raw payload end",
            Err(MpiProtocolKernelError::RawOffset) => "raw offset",
            Err(_) => unreachable!("the raw payload bounds report only their three limits"),
        };
        Err(IoError::SizeLimit { what })
    })();
    if let Err(agreement) =
        agree_mpi_preparation(comm, preparation.as_ref().err(), "raw preparation")
    {
        return Err(mpi_preparation_error(preparation.err(), agreement));
    }
    let (path, layout, offset, end, local_bytes) =
        preparation.expect("raw preparation agreement established");
    let info = InfoGuard::new(comm, &options.mpi)?;
    let duplicate = duplicate_comm(comm)?;
    let (file, duplicate) = open_guarded(comm, duplicate, &path, FileOpenMode::Read, info.raw)?;
    let mut datatype = None;
    let result = (|| {
        agree_file_error_handler(comm, file.raw, "raw file handler", |code| {
            Some(IoError::Mpi {
                operation: "MPI_File_set_errhandler",
                code,
            })
        })?;
        let allocation = (|| {
            let size = ffi::file_get_size(file.raw).map_err(|code| IoError::Mpi {
                operation: "MPI_File_get_size",
                code,
            })?;
            if !mpi_protocol_kernel::raw_file_size_sufficient(size, end) {
                return Err(IoError::InvalidFile {
                    reason: "truncated raw payload",
                });
            }
            let mut staging = Vec::new();
            staging
                .try_reserve_exact(local_bytes)
                .map_err(|_| IoError::AllocationFailed {
                    requested: local_bytes,
                })?;
            Ok::<_, IoError>(staging)
        })();
        if let Err(e) = agree_phase(comm, allocation.is_ok(), "raw file size") {
            return Err(allocation.err().unwrap_or(e));
        }
        let mut staging = allocation.expect("raw file-size agreement established");
        staging.resize(local_bytes, 0);
        let (native, filetype) =
            create_subarray_datatype(comm, &layout, || IoError::CollectivePrecondition {
                phase: "raw datatype",
            })?;
        datatype = native;
        if let Err(error) = read_payload(
            comm,
            file.raw,
            info.raw,
            options.mpi.mode,
            offset,
            filetype,
            &mut staging,
            ReadPhases {
                view: "raw file view",
                payload: "raw payload read",
            },
        ) {
            return Err(read_payload_error(error));
        }
        // Existing v1 decoding is little endian, not native endian. Reverse each
        // real component independently; never reverse a whole complex number.
        if options.endian.effective() == RawByteOrder::Big {
            let Ok(width) = mpi_protocol_kernel::raw_component_width(T::CODE, T::WIDTH) else {
                unreachable!("every scalar width is positive and a complex width is even")
            };
            let Ok(()) = mpi_protocol_kernel::swap_component_endianness(&mut staging, width) else {
                unreachable!("the staging length is a multiple of the scalar width")
            };
        }
        let plan_result = prepare_physical_decode(&view, &staging);
        if let Err(e) = agree_phase(comm, plan_result.is_ok(), "raw physical values") {
            return Err(plan_result.err().unwrap_or(e));
        }
        plan_result.map(|plan| (plan, staging))
    })();
    finish_resources(comm, duplicate, file, datatype);
    drop(info);
    let injected = if inject_cleanup_failure && comm.rank() == 0 {
        Some(IoError::Native {
            operation: "raw post-cleanup result",
            code: -1,
        })
    } else {
        None
    };
    let error = aggregate_cleanup_result(comm, injected.or_else(|| result.as_ref().err().cloned()));
    if let Some(e) = error {
        return Err(e);
    }
    let (plan, staging) = result.expect("read and cleanup agreement");
    plan.decode_into(&staging, view.as_mut_slice());
    Ok(())
}
