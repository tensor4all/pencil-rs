//! Behavioral regressions for the I/O refactors (#110, #111).
//!
//! The #110 MPI-session read regression is portable: MPI may ignore its large
//! buffer hint, so success must publish correct values; if a real `Io` error
//! occurs, it must remain `MpiSessionError::Io(..)` and leave the destination
//! unchanged rather than being wrapped as `MpiSessionError::Named(..)`.
//!
//! The HDF5 regression below runs under `parallel-hdf5` and reproduces the two
//! #111 metadata defects with real files: (1) a shape whose final product is
//! zero must be accepted even when an earlier partial product would overflow,
//! identically in the serial, parallel, catalog and session readers, while a
//! nonzero overflow stays rejected; (2) a `H5S_NULL` u64 attribute must be
//! rejected as malformed instead of being mistaken for a scalar.

#[cfg(feature = "parallel-hdf5")]
mod support {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/support/mod.rs"));
}
#[cfg(feature = "parallel-hdf5")]
mod hdf5_fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/hdf5_fixtures.rs"
    ));
}

#[cfg(feature = "parallel-hdf5")]
mod hdf5_metadata_regressions {
    use std::path::Path;

    use super::hdf5_fixtures::{edit_h5_file, h5, write_v4_attrs};
    use super::support::{cleanup_owned_temp_dir, owned_temp_dir, root_status};
    include!("support/commit.rs");
    use hdf5_metno::{Dataset, Extents, File};
    use mpi::collective::{CommunicatorCollectives, Root};
    use mpi::traits::*;
    use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    use pencil_io::{
        Hdf5FileSession, MpiFileSession, MpiIoOptions, MpiSessionError, ScalarType, read_hdf5,
        read_hdf5_catalog, read_hdf5_serial,
    };

    /// Creates a chunked f64 dataset through the native HDF5 API. Chunked
    /// storage is metadata-only until a chunk is written, and avoiding the
    /// high-level builder keeps `Extents::size` from multiplying a deliberately
    /// overflowing metadata shape.
    fn create_chunked_f64_dataset(
        group: &hdf5_metno::Group,
        name: &str,
        shape: &[usize],
    ) -> Result<Dataset, String> {
        use hdf5_metno_sys::{h5d, h5p, h5s};

        let dims: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let chunks: Vec<u64> = vec![1; dims.len()];
        hdf5_metno::sync::sync(|| {
            let name = std::ffi::CString::new(name).map_err(|error| error.to_string())?;
            // SAFETY: dims/chunks are rank-sized arrays; every handle returned
            // by HDF5 is closed below, and the dataset is RAII-owned after
            // from_id.
            unsafe {
                let space =
                    h5s::H5Screate_simple(dims.len() as i32, dims.as_ptr(), std::ptr::null());
                if space < 0 {
                    return Err("H5Screate_simple".to_owned());
                }
                let dcpl = h5p::H5Pcreate(*hdf5_metno::globals::H5P_DATASET_CREATE);
                if dcpl < 0 {
                    let _ = h5s::H5Sclose(space);
                    return Err("H5Pcreate".to_owned());
                }
                let chunk_code = h5p::H5Pset_chunk(dcpl, dims.len() as i32, chunks.as_ptr());
                let did = if chunk_code < 0 {
                    -1
                } else {
                    h5d::H5Dcreate2(
                        group.id(),
                        name.as_ptr(),
                        *hdf5_metno::globals::H5T_IEEE_F64LE,
                        space,
                        h5p::H5P_DEFAULT,
                        dcpl,
                        h5p::H5P_DEFAULT,
                    )
                };
                let _ = h5p::H5Pclose(dcpl);
                let _ = h5s::H5Sclose(space);
                if chunk_code < 0 || did < 0 {
                    return Err(format!("H5Dcreate2 chunk={chunk_code} id={did}"));
                }
                hdf5_metno::from_id(did).map_err(|error| error.to_string())
            }
        })
    }

    /// Writes one v4 HDF5 dataset with explicit metadata. Shapes are metadata
    /// only: the dataset uses chunked storage and is never written.
    fn write_fixture(
        path: &Path,
        group_name: &str,
        dataset_name: &str,
        extra: &[u64],
        global: &[u64],
        grid: &[u64],
    ) -> Result<(), String> {
        let file = h5(File::create(path))?;
        let group = h5(file.create_group(group_name))?;
        let shape: Vec<usize> = global
            .iter()
            .chain(extra)
            .rev()
            .map(|&extent| usize::try_from(extent).map_err(|error| error.to_string()))
            .collect::<Result<_, _>>()?;
        let dataset = create_chunked_f64_dataset(&group, dataset_name, &shape)?;
        let rank = global.len() as u64;
        let permutation: Vec<u64> = (0..rank).collect();
        write_v4_attrs(
            &dataset,
            COMMIT,
            rank,
            ScalarType::F64.code(),
            ScalarType::F64.width() as u64,
            extra,
            global,
            grid,
            &permutation,
        )?;
        h5(file.flush())?;
        h5(file.close())
    }

    /// Replaces one u64 attribute with an `H5S_NULL` dataspace of the same
    /// type. Reading it must be rejected as malformed, not treated as a scalar
    /// zero.
    fn replace_with_null_dataspace(
        path: &Path,
        group_name: &str,
        dataset_name: &str,
        attribute: &str,
    ) -> Result<(), String> {
        edit_h5_file(path, true, |file| {
            let dataset = h5(file.group(group_name))?
                .dataset(dataset_name)
                .map_err(|e| e.to_string())?;
            let _ = dataset.delete_attr(attribute);
            let _null = h5(dataset
                .new_attr::<u64>()
                .shape(Extents::null())
                .create(attribute))?;
            Ok(())
        })
    }

    /// Opens a session tree, catalogs it, and always closes it collectively
    /// before returning. Dropping an open session aborts by design.
    fn session_catalog(
        path: &Path,
        comm: &mpi::topology::CartesianCommunicator,
    ) -> Result<Vec<pencil_io::DatasetInfo>, String> {
        let mut session = Hdf5FileSession::open_read(path, comm, &MpiIoOptions::default())
            .map_err(|error| error.to_string())?;
        let catalog = session.catalog().map_err(|error| error.to_string());
        let closed = session.close().map_err(|error| error.to_string());
        let catalog = catalog?;
        closed?;
        Ok(catalog)
    }

    /// Runs a rank-zero operation and broadcasts its success flag so every
    /// rank reaches the same assertion and the same cleanup barrier.
    fn root_ok<C, F>(world: &C, operation: F) -> bool
    where
        C: Communicator + CommunicatorCollectives,
        F: FnOnce() -> Result<(), String>,
    {
        let mut ok = i32::from(if world.rank() == 0 {
            operation().is_ok()
        } else {
            true
        });
        world.process_at_rank(0).broadcast_into(&mut ok);
        ok == 1
    }

    fn check_outcome<T: std::fmt::Debug, E: std::fmt::Debug>(
        failures: &mut Vec<String>,
        accept: bool,
        label: &str,
        result: Result<T, E>,
    ) {
        match (accept, result) {
            (true, Err(error)) => {
                failures.push(format!("{label}: expected acceptance, got {error:?}"))
            }
            (false, Ok(value)) => {
                failures.push(format!("{label}: expected rejection, got {value:?}"))
            }
            _ => {}
        }
    }

    /// #110: an MPI hint is advisory and may be ignored. A successful read
    /// must publish the file values; an actual `MpiSessionError::Io` must keep
    /// the destination unchanged and must not be wrapped as `Named(..)`.
    fn session_read_keeps_the_io_variant_or_publishes_values<C>(
        world: &C,
        directory: &Path,
        failures: &mut Vec<String>,
    ) where
        C: Communicator + CommunicatorCollectives,
    {
        let size = usize::try_from(world.size()).expect("world size fits usize");
        let topology = MpiTopology::<1>::new(world, [size]).expect("1-D process grid");
        let comm = topology.communicator();
        let pencil = || Pencil::<1, 1>::new(topology.clone(), [4], [0]).expect("1-D pencil");
        let path = directory.join("session-payload-variant.pio");
        let record_err =
            |failures: &mut Vec<String>, label: &str, res: Result<(), MpiSessionError>| -> bool {
                if let Err(e) = res {
                    failures.push(format!("{label}: {e:?}"));
                    false
                } else {
                    true
                }
            };

        let source = PencilArray::from_elem(pencil(), ExtraShape::scalar(), 11i32).unwrap();
        let Ok(mut session) = MpiFileSession::create(comm, &path, &MpiIoOptions::default())
            .map_err(|e| failures.push(format!("session create: {e:?}")))
        else {
            return;
        };
        let _ = record_err(
            failures,
            "session write",
            session.write_named("data", source.view()),
        );
        if !record_err(failures, "session close after write", session.close()) {
            return;
        }

        let hint = MpiIoOptions::default().hint("cb_buffer_size", "1000000000000000000");
        let Ok(mut reader) = MpiFileSession::open_read(comm, &path, &hint)
            .map_err(|e| failures.push(format!("session open for read: {e:?}")))
        else {
            return;
        };
        let mut target = PencilArray::from_elem(pencil(), ExtraShape::scalar(), -1i32).unwrap();
        let before = target.as_slice().to_vec();
        let read = reader.read_named("data", target.view_mut());
        let _ = record_err(failures, "session close after read", reader.close());
        match read {
            Ok(()) if target.as_slice().iter().any(|&v| v != 11) => {
                failures.push("successful session read published incorrect values".to_owned());
            }
            Ok(()) => {}
            Err(MpiSessionError::Io(e)) if target.as_slice() != before => {
                failures.push(format!(
                    "failed session read ({e:?}) modified its destination"
                ));
            }
            Err(MpiSessionError::Io(_)) => {}
            Err(e) => failures.push(format!(
                "session read error must retain the MpiSessionError::Io variant: {e:?}"
            )),
        }
    }

    #[test]
    fn hdf5_empty_shape_and_null_dataspace_acceptance_is_shared() {
        let universe = mpi::initialize().expect("one MPI initialization per process");
        let world = universe.world();
        let size = usize::try_from(world.size()).expect("world size fits usize");
        let grid = [size as u64];
        let directory = owned_temp_dir(&world, "pencil-io-metadata-regressions");
        let mut failures = Vec::new();

        session_read_keeps_the_io_variant_or_publishes_values(&world, &directory, &mut failures);

        let topology = MpiTopology::<1>::new(&world, [size]).expect("1-D process grid");
        let comm = topology.communicator();

        let write_pair =
            |stem: &str, extra: &[u64], global: &[u64], g: &[u64], null_attr: Option<&str>| {
                let p = directory.join(format!("{stem}.h5"));
                let t = directory.join(format!("{stem}-tree.h5"));
                root_status(&world, || {
                    write_fixture(&p, "pencil_io_v4", "data", extra, global, g)?;
                    write_fixture(&t, "pencil_io_tree_v4", "x", extra, global, g)?;
                    if let Some(attr) = null_attr {
                        replace_with_null_dataspace(&p, "pencil_io_v4", "data", attr)?;
                        replace_with_null_dataspace(&t, "pencil_io_tree_v4", "x", attr)?;
                    }
                    Ok(())
                });
                world.barrier();
                (p, t)
            };

        for (stem, label, global_len, extra, fill_len, accept, null_attr) in [
            (
                "empty-after-overflow",
                "trailing zero after overflowing extents",
                1usize << 32,
                &[1usize << 32, 0][..],
                0usize,
                true,
                None,
            ),
            (
                "empty-width-first",
                "width-first empty shape",
                1usize << 32,
                &[1usize << 30, 0][..],
                0,
                true,
                None,
            ),
            (
                "null-extra-rank",
                "H5S_NULL scalar attribute",
                4,
                &[][..],
                4,
                false,
                Some("pencil_io_extra_rank"),
            ),
        ] {
            let extra_u64: Vec<u64> = extra.iter().map(|&d| d as u64).collect();
            let (p, t) = write_pair(stem, &extra_u64, &[global_len as u64], &grid, null_attr);
            let mut serial_dst = vec![-1.0f64; fill_len];
            let serial_matched = root_ok(&world, || {
                match (
                    accept,
                    read_hdf5_serial(&p, &[global_len], extra, &mut serial_dst),
                ) {
                    (true, Ok(())) | (false, Err(_)) => Ok(()),
                    (true, Err(e)) => Err(format!("serial {label}: {e:?}")),
                    (false, Ok(())) => Err(format!("serial {label}: unexpectedly accepted")),
                }
            });
            if !serial_matched {
                failures.push(format!(
                    "serial read: {label} was {}",
                    if accept { "rejected" } else { "accepted" }
                ));
            }
            let pencil = Pencil::<1, 1>::new(topology.clone(), [global_len], [0]).unwrap();
            let mut parallel_dst =
                PencilArray::from_elem(pencil, ExtraShape::new(extra).unwrap(), -1.0f64).unwrap();
            check_outcome(
                &mut failures,
                accept,
                &format!("parallel read: {label}"),
                read_hdf5(&p, parallel_dst.view_mut()),
            );
            check_outcome(
                &mut failures,
                accept,
                &format!("catalog: {label}"),
                read_hdf5_catalog(&p, comm),
            );
            check_outcome(
                &mut failures,
                accept,
                &format!("session catalog: {label}"),
                session_catalog(&t, comm),
            );
        }

        let (overflow_path, overflow_tree) = write_pair(
            "nonzero-overflow",
            &[],
            &[1u64 << 32, 1u64 << 32],
            &[1, 1],
            None,
        );
        check_outcome(
            &mut failures,
            false,
            "catalog: nonzero product overflow",
            read_hdf5_catalog(&overflow_path, comm),
        );
        check_outcome(
            &mut failures,
            false,
            "session catalog: nonzero product overflow",
            session_catalog(&overflow_tree, comm),
        );

        cleanup_owned_temp_dir(&world, &directory);
        assert!(
            failures.is_empty(),
            "#111 HDF5 metadata acceptance regressions:\n{}",
            failures.join("\n")
        );
    }
}
