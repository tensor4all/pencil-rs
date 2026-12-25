use crate::format::{IoElement, element_count, prepare_physical_decode, try_vec_cap};
use crate::mpi_io::{
    FileOpenMode, NativeFileScope, ReadPhases, agree_local, agree_prepared, build_layout,
    checked_local_byte_count, descriptor_agreement, path_cstring, post_cleanup_gate,
    protocol_size_limit, read_payload, read_payload_error,
};
use crate::mpi_protocol_kernel;
use crate::options::{InfoGuard, RawByteOrder, RawReadOptions, agree_options};
use crate::{IoError, OP_READ_RAW_MPI, ffi};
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
    let (path, layout, offset, end, local_bytes) = agree_prepared(
        comm,
        (|| {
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
            let bounds = mpi_protocol_kernel::raw_payload_bounds(
                element_count(global)?,
                element_count(extra)?,
                T::WIDTH,
                options.offset,
            )
            .map_err(protocol_size_limit)?;
            Ok((path, layout, bounds.offset, bounds.end, local_bytes))
        })(),
        "raw preparation",
    )?;
    let info = InfoGuard::new(comm, &options.mpi)?;
    let info_raw = info.raw;
    let result = NativeFileScope::open_raw(comm, &path, FileOpenMode::Read, Some(info_raw), None)?
        .run_with_handler(Some(info), "raw file handler", true, |scope| {
            let mut staging = agree_local(
                comm,
                (|| {
                    let size = ffi::file_get_size(scope.file()).map_err(|code| IoError::Mpi {
                        operation: "MPI_File_get_size",
                        code,
                    })?;
                    if !mpi_protocol_kernel::raw_file_size_sufficient(size, end) {
                        return Err(IoError::InvalidFile {
                            reason: "truncated raw payload",
                        });
                    }
                    try_vec_cap(local_bytes)
                })(),
                "raw file size",
            )?;
            staging.resize(local_bytes, 0);
            let filetype = scope.subarray(&layout, || IoError::CollectivePrecondition {
                phase: "raw datatype",
            })?;
            read_payload(
                comm,
                scope.file(),
                info_raw,
                options.mpi.mode,
                offset,
                filetype,
                &mut staging,
                ReadPhases {
                    view: "raw file view",
                    payload: "raw payload read",
                },
            )
            .map_err(read_payload_error)?;
            if options.endian.effective() == RawByteOrder::Big {
                let Ok(width) = mpi_protocol_kernel::raw_component_width(T::CODE, T::WIDTH) else {
                    unreachable!("every scalar width is positive and a complex width is even")
                };
                let Ok(()) = mpi_protocol_kernel::swap_component_endianness(&mut staging, width)
                else {
                    unreachable!("the staging length is a multiple of the scalar width")
                };
            }
            let plan = agree_local(
                comm,
                prepare_physical_decode(&view, &staging),
                "raw physical values",
            )?;
            Ok((plan, staging))
        });
    post_cleanup_gate(
        comm,
        inject_cleanup_failure,
        IoError::Native {
            operation: "raw post-cleanup result",
            code: -1,
        },
        result.as_ref().err().cloned(),
    )?;
    let (plan, staging) = result.expect("read and cleanup agreement");
    plan.decode_into(&staging, view.as_mut_slice());
    Ok(())
}
