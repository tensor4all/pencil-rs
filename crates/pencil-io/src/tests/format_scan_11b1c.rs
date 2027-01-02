//! Entry-scoped tests for #445 slice `11b1c`:
//! - `prepare_metadata_bytes_ok_11b1c` (`collections::prepare_metadata`, `IoFormat.Checks.bytesOk`)
//! - `checks_run_anon_mpi_11b1c` (`collections::mpi_read`, `IoFormat.Checks.run`)
//! - `checks_run_named_mpi_11b1c` (`collections::named_read_collection`, `IoFormat.Checks.run`)
//! - `checks_run_anon_hdf5_11b1c` (`collections::hdf5_read`, `IoFormat.Checks.run`)
//! - `checks_run_named_hdf5_11b1c` (`collections::hdf5_named_read`, `IoFormat.Checks.run`)
//! - `scan_file_bounded_11b1c` (`named_mpi::scan_file_bounded`, `NamedScan.scanFileBounded`)

use super::*;
use crate::collections::{
    PayloadKind, STAGING_ALLOCATION_FAILURE, STAGING_CALLS, prepare_metadata,
};
use crate::mpi_io::{LocalByteLimitGuard, MPI_LOCAL_BYTE_LIMIT_WHAT, take_agreement_wire_trace};
use crate::mpi_preflight_tests::{
    with_injected_allocation_failure, with_injected_nth_allocation_failure,
};
use crate::{
    CollectionIoError, IoError, MpiIoOptions, NamedIoError, read_mpi_collection,
    read_mpi_collection_with_options, read_mpi_named_collection,
};
use pencil_array::PencilArrayViewMut;
use std::sync::Arc;

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn prepare_metadata_bytes_ok_11b1c() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let path = std::path::Path::new("prepare_metadata_11b1c.pio");

    let a0 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), 0.0).unwrap();
    let a1 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), 0.0).unwrap();
    let a_bad = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, 0.0).unwrap();

    // 1. Incompatible member returns early BEFORE the MPI byte gate (even with limit=0).
    {
        let _limit = LocalByteLimitGuard::new(0);
        let views = [a0.view(), a_bad.view()];
        let res = prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        every_rank_step(
            &world,
            "prepare_metadata:1_incompatible_before_bytes",
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 })),
        );
    }

    // 2. HDF5 (`preflight = None`) skips the MPI byte gate (succeeds even with limit=0).
    {
        let _limit = LocalByteLimitGuard::new(0);
        let views = [a0.view(), a1.view()];
        let res = prepare_metadata(comm, path, 64, None, views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        every_rank_step(
            &world,
            "prepare_metadata:2_hdf5_skips_bytes",
            matches!(res, Ok(ref dims) if dims == &[2]),
        );
    }

    // 3. MPI (`preflight = Some(Read)`) valid call returns combined dims `[count]`.
    {
        let views = [a0.view(), a1.view()];
        let res = prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        every_rank_step(
            &world,
            "prepare_metadata:3_mpi_ok",
            matches!(res, Ok(ref dims) if dims == &[2]),
        );
    }

    // 4. MPI local byte limit on rank 0 is a priority limit and beats peer non-priority errors.
    {
        let _limit = (rank == 0).then(|| LocalByteLimitGuard::new(0));
        let views = [a0.view(), a1.view()];
        let res = prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        every_rank_step(
            &world,
            "prepare_metadata:4_mpi_byte_limit",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::SizeLimit { what }))
                    if what == MPI_LOCAL_BYTE_LIMIT_WHAT
            ),
        );
    }

    // 5. Collection rank overflow (`N=2 + extra=1022 + count=1 = 1025 > 1024`) on both MPI & HDF5.
    {
        let extra_1022 = ExtraShape::new(vec![1usize; 1022]).unwrap();
        let b0 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_1022.clone(), 0.0)
            .unwrap();
        let b1 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_1022, 0.0).unwrap();
        let views = [b0.view(), b1.view()];
        let res_mpi = prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        let res_h5 = prepare_metadata(comm, path, 64, None, views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        every_rank_step(
            &world,
            "prepare_metadata:5_collection_rank_overflow",
            matches!(
                res_mpi,
                Err(CollectionIoError::Io(IoError::SizeLimit {
                    what: "collection rank"
                }))
            ) && matches!(
                res_h5,
                Err(CollectionIoError::Io(IoError::SizeLimit {
                    what: "collection rank"
                }))
            ),
        );
    }

    // 6. MPI datatype rank overflow (`N=2 + extra=1021 + count=1 = 1024` passes collection rank,
    //    then `mpi_subarray_rank` adds the byte axis -> 1025 > 1024 -> `SizeLimit("MPI datatype rank")`),
    //    while HDF5 (`preflight = None`) accepts rank 1024 inside `prepare_metadata`.
    {
        let extra_1021 = ExtraShape::new(vec![1usize; 1021]).unwrap();
        let b0 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_1021.clone(), 0.0)
            .unwrap();
        let b1 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_1021, 0.0).unwrap();
        let views = [b0.view(), b1.view()];
        let res_mpi = prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        let res_h5 = prepare_metadata(comm, path, 64, None, views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        every_rank_step(
            &world,
            "prepare_metadata:6_mpi_subarray_rank_overflow",
            matches!(
                res_mpi,
                Err(CollectionIoError::Io(IoError::SizeLimit {
                    what: "MPI datatype rank"
                }))
            ) && matches!(res_h5, Ok(ref dims) if dims.len() == 1022),
        );
    }

    // 7. Dimension reservation (`try_vec_cap(1)` -> `size_of::<usize>()`) failure on rank 0.
    {
        let req = std::mem::size_of::<usize>();
        let views = [a0.view(), a1.view()];
        let (res, injected) =
            with_injected_allocation_failure(if rank == 0 { Some(req) } else { None }, || {
                prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
                    (
                        views[i].pencil(),
                        views[i].extra_shape(),
                        views[i].as_slice(),
                    )
                })
            });
        every_rank_step(
            &world,
            "prepare_metadata:7_dims_alloc_failure",
            if rank == 0 {
                injected == Some(req)
                    && matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::AllocationFailed { requested }))
                            if requested == req
                    )
            } else {
                matches!(
                    res,
                    Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                        phase: "collection descriptor allocation"
                    }))
                )
            },
        );
    }

    // 8. `build_layout` (`native_subarray` `try_vec_zeroed(4)` -> 16 bytes) failure on rank 0.
    {
        let req = 4 * std::mem::size_of::<std::ffi::c_int>();
        let views = [a0.view(), a1.view()];
        let (res, injected) =
            with_injected_allocation_failure(if rank == 0 { Some(req) } else { None }, || {
                prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
                    (
                        views[i].pencil(),
                        views[i].extra_shape(),
                        views[i].as_slice(),
                    )
                })
            });
        every_rank_step(
            &world,
            "prepare_metadata:8_layout_alloc_failure",
            if rank == 0 {
                injected == Some(req)
                    && matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::AllocationFailed { requested }))
                            if requested == req
                    )
            } else {
                matches!(
                    res,
                    Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                        phase: "collection descriptor allocation"
                    }))
                )
            },
        );
    }

    // 9. `check_mpi_global_payload` overflow with trailing zero (`[4, 4, 2^32, 2^32, 0, 2]`):
    //    `local_elements = 0` passes `checked_local_byte_count` and `build_layout` if extents fit
    //    `c_int`, so use `[2^30, 2^30, 2^30, 0]` (each fits `c_int`, product overflows `u64` before 0).
    {
        let big = 1usize << 30;
        let extra_ovf = ExtraShape::new([big, big, big, 0]).unwrap();
        let z0 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_ovf.clone(), 0.0)
            .unwrap();
        let z1 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_ovf, 0.0).unwrap();
        let views = [z0.view(), z1.view()];
        let res = prepare_metadata(comm, path, 62, Some(PayloadKind::Read), views.len(), |i| {
            (
                views[i].pencil(),
                views[i].extra_shape(),
                views[i].as_slice(),
            )
        });
        every_rank_step(
            &world,
            "prepare_metadata:9_global_payload_overflow",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::SizeLimit {
                    what: "global element count"
                }))
            ),
        );
    }

    // 10. Divergent paths across ranks reject in `descriptor_agreement`.
    if size > 1 {
        let div_path = std::path::Path::new(if rank == 0 { "a.pio" } else { "b.pio" });
        let views = [a0.view(), a1.view()];
        let res = prepare_metadata(
            comm,
            div_path,
            62,
            Some(PayloadKind::Read),
            views.len(),
            |i| {
                (
                    views[i].pencil(),
                    views[i].extra_shape(),
                    views[i].as_slice(),
                )
            },
        );
        every_rank_step(
            &world,
            "prepare_metadata:10_divergent_path",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ),
        );
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn checks_run_anon_mpi_11b1c() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1c-anon-mpi");

    let vals: Vec<f64> = (0..32).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mpi_path = directory.join("anon_coll.pio");
    let mpi_bytes = raw_v4_mpi_file(&[4, 4], &[2], &[size as u64], &[0, 1], 10, 8, &payload);
    let bad_path = directory.join("short.pio");
    root_status(&world, || {
        std::fs::write(&mpi_path, &mpi_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&bad_path, [0u8; 8]).map_err(|e| e.to_string())
    });
    world.barrier();

    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -7.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -7.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -7.0).unwrap();

    // (.empty, false) — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
        let res = read_mpi_collection(&mpi_path, comm, &mut empty);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:empty",
            matches!(res, Err(CollectionIoError::Empty)) && after == before,
        );
    }

    // (.header, false) & (.preparation, false) divergent path — 0 staging calls
    if size > 1 {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let raw = comm.as_raw();
        take_agreement_wire_trace();
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_mpi_collection(&mpi_path, comm, &mut one)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_mpi_collection(&mpi_path, comm, &mut two)
        };
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:header",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before
                && take_agreement_wire_trace() == [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)],
        );

        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.pio" } else { "b.pio" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_mpi_collection(&alt_path, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:preparation_divergent_path",
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before,
        );
    }

    // (.incompatible 1, false) — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_mpi_collection(&mpi_path, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:incompatible",
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 })) && after == before,
        );
    }

    // (.sizeLimit, false) — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let _guard = (rank == 0).then(|| LocalByteLimitGuard::new(0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_collection(&mpi_path, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:size_limit",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::SizeLimit { what }))
                    if what == MPI_LOCAL_BYTE_LIMIT_WHAT
            ) && after == before,
        );
    }

    // (.staging, true) via stage_collection allocation failure — 1 staging call
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(rank == 0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_collection(&mpi_path, comm, &mut views);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(false));
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:staging_alloc",
            after == before + 1
                && if rank == 0 {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::AllocationFailed { .. }))
                    )
                } else {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                            phase: "collection staging allocation"
                        }))
                    )
                }
                && a0.as_slice().iter().all(|&x| x == -7.0)
                && a1.as_slice().iter().all(|&x| x == -7.0),
        );
    }

    // (.options, true) vs (.staging, true) at second `build_layout` in `read_mpi_inner`:
    // With an invalid hint in `MpiIoOptions`, the normal call hits `(.options, true)` after 1
    // staging call; injecting rank-0's 4th 16-byte allocation failure hits `read_mpi_inner`'s
    // second `build_layout` inside `agree_prepared("path preparation")` BEFORE `prepare_mpi_options`
    // (`(.staging, true)` with 1 staging call and unchanged destinations).
    {
        let bad_opts = MpiIoOptions::default().hint("", "bad");
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let norm = read_mpi_collection_with_options(&mpi_path, comm, &mut views, &bad_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:options_invalid_hint",
            after == before + 1
                && matches!(
                    norm,
                    Err(CollectionIoError::Io(IoError::InvalidInput(
                        "invalid or duplicate MPI hint"
                    )))
                )
                && a0.as_slice().iter().all(|&x| x == -7.0),
        );

        let req16 = 4 * std::mem::size_of::<std::ffi::c_int>();
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut a2 =
            PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -7.0).unwrap();
        let (inj_res, injected) = with_injected_nth_allocation_failure(
            if rank == 0 { Some(req16) } else { None },
            3,
            || {
                let mut views = [a0.view_mut(), a1.view_mut(), a2.view_mut()];
                read_mpi_collection_with_options(&mpi_path, comm, &mut views, &bad_opts)
            },
        );
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:staging_second_build_layout_alloc",
            after == before + 1
                && if rank == 0 {
                    injected == Some(req16)
                        && matches!(
                            inj_res,
                            Err(CollectionIoError::Io(IoError::AllocationFailed { requested }))
                                if requested == req16
                        )
                } else {
                    matches!(
                        inj_res,
                        Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                            phase: "path preparation"
                        }))
                    )
                }
                && a0.as_slice().iter().all(|&x| x == -7.0)
                && a1.as_slice().iter().all(|&x| x == -7.0)
                && a2.as_slice().iter().all(|&x| x == -7.0),
        );
    }

    // (.validation, true) — short header preserves destinations after 1 staging call
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_collection(&bad_path, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:validation_short_header",
            after == before + 1
                && matches!(
                    res,
                    Err(CollectionIoError::Io(IoError::InvalidFile {
                        reason: "short header"
                    }))
                )
                && a0.as_slice().iter().all(|&x| x == -7.0)
                && a1.as_slice().iter().all(|&x| x == -7.0),
        );
    }

    // (.publish, true)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_collection(&mpi_path, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_mpi:publish",
            res.is_ok()
                && after == before + 1
                && a0.as_slice().iter().all(|&x| x >= 1.0)
                && a1.as_slice().iter().all(|&x| x >= 9.0),
        );
    }

    cleanup_owned_temp_dir(&world, &directory);
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn checks_run_named_mpi_11b1c() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1c-named-mpi");

    let vals: Vec<f64> = (0..32).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let named_path = directory.join("named_coll.pio");
    let named_bytes = raw_v4_named_mpi_file(&[(b"pair", 10, 8, &[4, 4], &[2], &payload)]);
    root_status(&world, || {
        std::fs::write(&named_path, &named_bytes).map_err(|e| e.to_string())
    });
    world.barrier();

    let opts = MpiIoOptions::default();
    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -9.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -9.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -9.0).unwrap();

    // (.empty, false)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut empty, &opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:empty",
            matches!(res, Err(CollectionIoError::Empty)) && after == before,
        );
    }

    // (.header, false) & (.preparation, false) divergent path — 0 staging calls
    if size > 1 {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_mpi_named_collection(&named_path, "pair", comm, &mut one, &opts)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_mpi_named_collection(&named_path, "pair", comm, &mut two, &opts)
        };
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:header",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before,
        );

        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.pio" } else { "b.pio" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_mpi_named_collection(&alt_path, "pair", comm, &mut views, &opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:preparation_divergent_path",
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before,
        );
    }

    // (.name, false) — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_named_collection(&named_path, "", comm, &mut views, &opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:name",
            matches!(
                res,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            ) && after == before,
        );
    }

    // (.options, false) precedes incompatible member — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let bad_opts = MpiIoOptions::default().hint("", "bad");
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &bad_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:options_before_incompatible",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::InvalidInput(
                    "invalid or duplicate MPI hint"
                )))
            ) && after == before,
        );
    }

    // (.incompatible 1, false) — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:incompatible",
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 })) && after == before,
        );
    }

    // (.sizeLimit, false) — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let _guard = (rank == 0).then(|| LocalByteLimitGuard::new(0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:size_limit",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::SizeLimit { what }))
                    if what == MPI_LOCAL_BYTE_LIMIT_WHAT
            ) && after == before,
        );
    }

    // (.staging, true) — 1 staging call
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(rank == 0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &opts);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(false));
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:staging_alloc",
            after == before + 1
                && if rank == 0 {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::AllocationFailed { .. }))
                    )
                } else {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                            phase: "collection staging allocation"
                        }))
                    )
                }
                && a0.as_slice().iter().all(|&x| x == -9.0),
        );
    }

    // (.validation, true) via native `MPI_Info` (`FAIL_INFO_SET`) in `open_named_ready`:
    // occurs AFTER 1 staging call and leaves destinations unchanged.
    {
        let hint_opts = MpiIoOptions::default().hint("romio_ds_read", "disable");
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        crate::ffi::FAIL_INFO_SET.with(|f| f.set(true));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &hint_opts);
        crate::ffi::FAIL_INFO_SET.with(|f| f.set(false));
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:validation_fail_info_set",
            after == before + 1
                && matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(IoError::Mpi {
                        operation: "MPI_Info",
                        ..
                    })))
                )
                && a0.as_slice().iter().all(|&x| x == -9.0)
                && a1.as_slice().iter().all(|&x| x == -9.0),
        );
    }

    // (.validation, true) missing dataset preserves destinations
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_named_collection(&named_path, "missing", comm, &mut views, &opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:validation_not_found",
            after == before + 1
                && matches!(res, Err(CollectionIoError::Named(NamedIoError::NotFound)))
                && a0.as_slice().iter().all(|&x| x == -9.0),
        );
    }

    // (.publish, true)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_mpi:publish",
            res.is_ok()
                && after == before + 1
                && a0.as_slice().iter().all(|&x| x >= 1.0)
                && a1.as_slice().iter().all(|&x| x >= 9.0),
        );
    }

    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn checks_run_anon_hdf5_11b1c() {
    use crate::{Hdf5ReadOptions, read_hdf5_collection, read_hdf5_collection_with_options};

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1c-anon-h5");

    let vals: Vec<f64> = (0..32).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let h5_anon = directory.join("anon_coll.h5");
    root_status(&world, || {
        let f = hdf5_metno::File::create(&h5_anon).map_err(|e| e.to_string())?;
        let g = f.create_group("pencil_io_v4").map_err(|e| e.to_string())?;
        raw_h5_write_v4_dataset(
            &g,
            "data",
            &[4, 4],
            &[2],
            &[size as u64],
            &[0, 1],
            &vals,
            None,
        )?;
        f.close().map_err(|e| e.to_string())
    });
    world.barrier();

    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -5.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -5.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -5.0).unwrap();

    // (.empty, false)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
        let res = read_hdf5_collection(&h5_anon, comm, &mut empty);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:empty",
            matches!(res, Err(CollectionIoError::Empty)) && after == before,
        );
    }

    // (.header, false) & (.preparation, false) divergent path — 0 staging calls
    if size > 1 {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_hdf5_collection(&h5_anon, comm, &mut one)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_hdf5_collection(&h5_anon, comm, &mut two)
        };
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:header",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before,
        );

        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.h5" } else { "b.h5" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_hdf5_collection(&alt_path, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:preparation_divergent_path",
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before,
        );
    }

    // (.incompatible 1, false)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_hdf5_collection(&h5_anon, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:incompatible",
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 })) && after == before,
        );
    }

    // (.staging, true) via stage_collection allocation failure
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(rank == 0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_hdf5_collection(&h5_anon, comm, &mut views);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(false));
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:staging_alloc",
            after == before + 1
                && if rank == 0 {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::AllocationFailed { .. }))
                    )
                } else {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                            phase: "collection staging allocation"
                        }))
                    )
                }
                && a0.as_slice().iter().all(|&x| x == -5.0),
        );
    }

    // Rank-33 (`prepare_read_staging` -> `SizeLimit("HDF5 rank")` -> `(.staging, true)`)
    // vs Rank-32 (`validate_options` -> `InvalidInput("invalid or duplicate MPI hint")` -> `(.options, true)`),
    // both with 1 staging call and the same invalid hint.
    {
        let bad_h5_opts = Hdf5ReadOptions::default().hint("", "bad");

        let extra_30 = ExtraShape::new(vec![1usize; 30]).unwrap();
        let mut r33_0 =
            PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_30.clone(), -5.0)
                .unwrap();
        let mut r33_1 =
            PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_30, -5.0).unwrap();
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [r33_0.view_mut(), r33_1.view_mut()];
        let res33 = read_hdf5_collection_with_options(&h5_anon, comm, &mut views, &bad_h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:rank33_staging_before_options",
            after == before + 1
                && matches!(
                    res33,
                    Err(CollectionIoError::Io(IoError::SizeLimit {
                        what: "HDF5 rank"
                    }))
                ),
        );

        let extra_29 = ExtraShape::new(vec![1usize; 29]).unwrap();
        let mut r32_0 =
            PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_29.clone(), -5.0)
                .unwrap();
        let mut r32_1 =
            PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_29, -5.0).unwrap();
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [r32_0.view_mut(), r32_1.view_mut()];
        let res32 = read_hdf5_collection_with_options(&h5_anon, comm, &mut views, &bad_h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:rank32_options_invalid_hint",
            after == before + 1
                && matches!(
                    res32,
                    Err(CollectionIoError::Io(IoError::InvalidInput(
                        "invalid or duplicate MPI hint"
                    )))
                ),
        );
    }

    // (.validation, true) missing file preserves destinations
    {
        let missing = directory.join("missing.h5");
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_hdf5_collection(&missing, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:validation_missing",
            after == before + 1
                && res.is_err()
                && a0.as_slice().iter().all(|&x| x == -5.0)
                && a1.as_slice().iter().all(|&x| x == -5.0),
        );
    }

    // (.publish, true)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_hdf5_collection(&h5_anon, comm, &mut views);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "anon_hdf5:publish",
            res.is_ok()
                && after == before + 1
                && a0.as_slice().iter().all(|&x| x >= 1.0)
                && a1.as_slice().iter().all(|&x| x >= 9.0),
        );
    }

    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn checks_run_named_hdf5_11b1c() {
    use crate::{Hdf5ReadOptions, read_hdf5_named_collection};

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1c-named-h5");

    let vals: Vec<f64> = (0..32).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let h5_named = directory.join("named_coll.h5");
    root_status(&world, || {
        let f = hdf5_metno::File::create(&h5_named).map_err(|e| e.to_string())?;
        let g = f
            .create_group("pencil_io_named_v4")
            .map_err(|e| e.to_string())?;
        let link = raw_hex_encode(b"pair");
        raw_h5_write_v4_dataset(
            &g,
            &link,
            &[4, 4],
            &[2],
            &[size as u64],
            &[0, 1],
            &vals,
            Some(b"pair"),
        )?;
        f.close().map_err(|e| e.to_string())
    });
    world.barrier();

    let h5_opts = Hdf5ReadOptions::default();
    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -6.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -6.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -6.0).unwrap();

    // (.empty, false)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
        let res = read_hdf5_named_collection(&h5_named, "pair", comm, &mut empty, &h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:empty",
            matches!(res, Err(CollectionIoError::Empty)) && after == before,
        );
    }

    // (.header, false) & (.preparation, false) divergent path — 0 staging calls
    if size > 1 {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_hdf5_named_collection(&h5_named, "pair", comm, &mut one, &h5_opts)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_hdf5_named_collection(&h5_named, "pair", comm, &mut two, &h5_opts)
        };
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:header",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before,
        );

        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.h5" } else { "b.h5" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_hdf5_named_collection(&alt_path, "pair", comm, &mut views, &h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:preparation_divergent_path",
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after == before,
        );
    }

    // (.name, false)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "", comm, &mut views, &h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:name",
            matches!(
                res,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            ) && after == before,
        );
    }

    // (.options, false) precedes incompatible member — 0 staging calls
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let bad_opts = Hdf5ReadOptions::default().hint("", "bad");
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "pair", comm, &mut views, &bad_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:options_before_incompatible",
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::InvalidInput(
                    "invalid or duplicate MPI hint"
                )))
            ) && after == before,
        );
    }

    // (.incompatible 1, false)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "pair", comm, &mut views, &h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:incompatible",
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 })) && after == before,
        );
    }

    // (.staging, true) via stage_collection allocation failure
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(rank == 0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "pair", comm, &mut views, &h5_opts);
        STAGING_ALLOCATION_FAILURE.with(|f| f.set(false));
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:staging_alloc",
            after == before + 1
                && if rank == 0 {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::AllocationFailed { .. }))
                    )
                } else {
                    matches!(
                        res,
                        Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                            phase: "collection staging allocation"
                        }))
                    )
                }
                && a0.as_slice().iter().all(|&x| x == -6.0),
        );
    }

    // (.staging, true) via rank-33 `SizeLimit("HDF5 rank")` in `prepare_read_staging` (1 staging call)
    {
        let extra_30 = ExtraShape::new(vec![1usize; 30]).unwrap();
        let mut r33_0 =
            PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_30.clone(), -6.0)
                .unwrap();
        let mut r33_1 =
            PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_30, -6.0).unwrap();
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [r33_0.view_mut(), r33_1.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "pair", comm, &mut views, &h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:rank33_staging",
            after == before + 1
                && matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::SizeLimit { what: "HDF5 rank" }
                    )))
                ),
        );
    }

    // (.validation, true) missing dataset preserves destinations
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "missing", comm, &mut views, &h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:validation_missing_dataset",
            after == before + 1
                && matches!(res, Err(CollectionIoError::Named(NamedIoError::NotFound)))
                && a0.as_slice().iter().all(|&x| x == -6.0),
        );
    }

    // (.publish, true)
    {
        let before = STAGING_CALLS.with(std::cell::Cell::get);
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "pair", comm, &mut views, &h5_opts);
        let after = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank_step(
            &world,
            "named_hdf5:publish",
            res.is_ok()
                && after == before + 1
                && a0.as_slice().iter().all(|&x| x >= 1.0)
                && a1.as_slice().iter().all(|&x| x >= 9.0),
        );
    }

    cleanup_owned_temp_dir(&world, &directory);
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn scan_file_bounded_11b1c() {
    use crate::ffi;
    use crate::mpi_io::FileOpenMode;
    use crate::named_mpi::{ScanFault, scan_file_bounded, set_catalog_chunk_bytes, set_scan_fault};
    use std::ffi::CString;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let directory = owned_temp_dir(&world, "pencil-io-11b1c-scan-bounded");

    let run_scan = |path: &std::path::Path, max_records: usize| {
        let cpath = CString::new(path.to_str().expect("utf8 path")).expect("cstr path");
        let mut file =
            ffi::file_open(comm.as_raw(), &cpath, FileOpenMode::Read, None).expect("raw MPI open");
        let res = scan_file_bounded(comm, file, max_records);
        assert_eq!(ffi::file_close(&mut file), ffi::MPI_SUCCESS as i32);
        res
    };

    let payload_a = [0u8; 32]; // 4 * f64
    let payload_b = [0u8; 48]; // 2 * 3 * 2 * f32 (code=9, width=4)
    let valid_bytes = raw_v4_named_mpi_file(&[
        (b"alpha", 10, 8, &[4], &[], &payload_a),
        (b"beta", 9, 4, &[2, 3], &[2], &payload_b),
    ]);
    let one_rec_bytes = raw_v4_named_mpi_file(&[(b"alpha", 10, 8, &[4], &[], &payload_a)]);
    let empty_bytes = raw_v4_named_mpi_file(&[]);
    let dup_bytes = raw_v4_named_mpi_file(&[
        (b"alpha", 10, 8, &[4], &[], &payload_a),
        (b"alpha", 10, 8, &[4], &[], &payload_a),
    ]);
    let mut partial_tail_bytes = one_rec_bytes.clone();
    partial_tail_bytes.extend_from_slice(&[0xABu8; 100]);
    let bad_hdr_bytes = [0u8; 32];
    let retired_bytes = raw_v4_named_mpi_file(&[(b"old", 1, 1, &[4], &[], &[0u8; 4])]);

    let valid_path = directory.join("valid.pio");
    let one_path = directory.join("one.pio");
    let empty_path = directory.join("empty.pio");
    let dup_path = directory.join("dup.pio");
    let partial_path = directory.join("partial.pio");
    let bad_hdr_path = directory.join("bad_hdr.pio");
    let retired_path = directory.join("retired.pio");

    root_status(&world, || {
        std::fs::write(&valid_path, &valid_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&one_path, &one_rec_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&empty_path, &empty_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&dup_path, &dup_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&partial_path, &partial_tail_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&bad_hdr_path, bad_hdr_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&retired_path, &retired_bytes).map_err(|e| e.to_string())
    });
    world.barrier();

    let expected_alpha_off = 32 + 72 + 5 + 16 + 8; // container(32) + header(72) + "alpha"(5) + meta(24)
    let expected_beta_off = one_rec_bytes.len() + 72 + 4 + 16 + 3 * 8;

    // 1. Valid multi-record file: verify EVERY decoded field on EVERY rank
    //    (kills mutations in scan_root, named_catalog_len, write_named_catalog, decode_named_catalog).
    let (records, tail, fsize) = run_scan(&valid_path, 10).unwrap();
    every_rank_step(
        &world,
        "scan:1_valid_fields",
        records.len() == 2
            && records[0].name == b"alpha"
            && records[0].typ == 10
            && records[0].width == 8
            && records[0].global == [4]
            && records[0].extra.is_empty()
            && records[0].payload_offset == expected_alpha_off
            && records[1].name == b"beta"
            && records[1].typ == 9
            && records[1].width == 4
            && records[1].global == [2, 3]
            && records[1].extra == [2]
            && records[1].payload_offset == expected_beta_off
            && tail == valid_bytes.len()
            && fsize == valid_bytes.len(),
    );

    // 2. Empty container: 0 records, tail == 32, size == 32.
    let (empty_recs, empty_tail, empty_size) = run_scan(&empty_path, 0).unwrap();
    every_rank_step(
        &world,
        "scan:2_empty_container",
        empty_recs.is_empty() && empty_tail == 32 && empty_size == 32,
    );

    // 3. Uncommitted/corrupt trailing bytes stop cleanly at valid prefix.
    let (pt_recs, pt_tail, pt_size) = run_scan(&partial_path, 10).unwrap();
    every_rank_step(
        &world,
        "scan:3_partial_tail_stop",
        pt_recs.len() == 1
            && pt_recs[0].name == b"alpha"
            && pt_tail == one_rec_bytes.len()
            && pt_size == partial_tail_bytes.len(),
    );

    // 4. Duplicate record name stops cleanly before duplicate.
    let (dup_recs, dup_tail, dup_size) = run_scan(&dup_path, 10).unwrap();
    every_rank_step(
        &world,
        "scan:4_duplicate_stop",
        dup_recs.len() == 1
            && dup_recs[0].name == b"alpha"
            && dup_tail == one_rec_bytes.len()
            && dup_size == dup_bytes.len(),
    );

    // 5. Multi-chunk catalog broadcast exercises `catalog_chunk_count > 1` and exact field decoding.
    set_catalog_chunk_bytes(24);
    let (mc_recs, mc_tail, mc_size) = run_scan(&valid_path, 10).unwrap();
    set_catalog_chunk_bytes(1 << 30);
    every_rank_step(
        &world,
        "scan:5_multi_chunk_exact",
        mc_recs.len() == 2
            && mc_recs[0].name == b"alpha"
            && mc_recs[0].payload_offset == expected_alpha_off
            && mc_recs[1].name == b"beta"
            && mc_recs[1].global == [2, 3]
            && mc_recs[1].extra == [2]
            && mc_recs[1].payload_offset == expected_beta_off
            && mc_tail == valid_bytes.len()
            && mc_size == valid_bytes.len(),
    );

    // 6. `max_records = 1` on 2-record file -> `SizeLimit("catalog dataset count")`.
    let lim = run_scan(&valid_path, 1);
    every_rank_step(
        &world,
        "scan:6_record_limit",
        matches!(
            lim,
            Err(NamedIoError::Io(IoError::SizeLimit {
                what: "catalog dataset count"
            }))
        ),
    );

    // 7. Bad container header -> `InvalidFile("named container header")`.
    let hdr_err = run_scan(&bad_hdr_path, 10);
    every_rank_step(
        &world,
        "scan:7_bad_header",
        matches!(
            hdr_err,
            Err(NamedIoError::Io(IoError::InvalidFile {
                reason: "named container header"
            }))
        ),
    );

    // 8. Retired scalar -> `UnsupportedScalar { code: 1 }`.
    let ret_err = run_scan(&retired_path, 10);
    every_rank_step(
        &world,
        "scan:8_retired_scalar",
        matches!(
            ret_err,
            Err(NamedIoError::Io(IoError::UnsupportedScalar { code: 1 }))
        ),
    );

    // 9. Divergent file sizes across ranks -> `InvalidFile("file size differs between ranks")`.
    if size > 1 {
        let pick = if rank == 0 { &valid_path } else { &one_path };
        let cpath = CString::new(pick.to_str().expect("utf8 path")).expect("cstr path");
        let mut file = ffi::file_open(
            mpi::topology::SimpleCommunicator::self_comm().as_raw(),
            &cpath,
            FileOpenMode::Read,
            None,
        )
        .expect("self MPI open");
        let res = scan_file_bounded(comm, file, 10);
        assert_eq!(ffi::file_close(&mut file), ffi::MPI_SUCCESS as i32);
        every_rank_step(
            &world,
            "scan:9_size_mismatch",
            matches!(
                res,
                Err(NamedIoError::Io(IoError::InvalidFile {
                    reason: "file size differs between ranks"
                }))
            ),
        );
    }

    // 10. All fault-injection branches match exact `CollectivePrecondition { phase }`.
    for (fault, expected_phase) in [
        (ScanFault::BodyAllocation, "named allocation"),
        (
            ScanFault::DimensionsAllocation,
            "named dimensions allocation",
        ),
        (ScanFault::IndexAllocation, "named record index allocation"),
        (ScanFault::EncodeAllocation, "named catalog encoding"),
        (ScanFault::ReportBroadcast, "named catalog report broadcast"),
        (ScanFault::ReportValidation, "named catalog preparation"),
        (ScanFault::ChunkBroadcast(1), "named catalog broadcast"),
    ] {
        set_scan_fault(fault);
        let res = run_scan(&valid_path, 10);
        set_scan_fault(ScanFault::None);
        every_rank_step(
            &world,
            expected_phase,
            matches!(
                res,
                Err(NamedIoError::Io(IoError::CollectivePrecondition { phase }))
                    if phase == expected_phase
            ),
        );
    }
    if size > 1 {
        for (fault, expected_phase) in [
            (ScanFault::ReceiveAllocation, "named catalog preparation"),
            (ScanFault::Decode, "named catalog decode"),
        ] {
            set_scan_fault(fault);
            let res = run_scan(&valid_path, 10);
            set_scan_fault(ScanFault::None);
            every_rank_step(
                &world,
                expected_phase,
                matches!(
                    res,
                    Err(NamedIoError::Io(IoError::CollectivePrecondition { phase }))
                        if phase == expected_phase
                ),
            );
        }
    }

    cleanup_owned_temp_dir(&world, &directory);
}
