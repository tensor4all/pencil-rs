use super::*;
use crate::catalog::DatasetInfo;
use crate::hdf5_control_kernel;
use std::collections::BTreeSet;

const _: () = assert!(MAX_OBJECTS == hdf5_control_kernel::MAX_TREE_OBJECTS);
const _: () = assert!(MAX_TREE_BYTES == hdf5_control_kernel::MAX_TREE_BYTES);

impl Hdf5FileSession<'_> {
    /// Inspect all dataset metadata on the retained file, without payload reads.
    /// Unknown objects, incomplete leaves, aliases and cycles reject the snapshot.
    pub fn catalog(&mut self) -> Result<Vec<DatasetInfo>, Hdf5SessionError> {
        self.entry(0x707, "")?;
        self.inspect_tree()
    }
    pub(super) fn inspect_tree(&self) -> Result<Vec<DatasetInfo>, Hdf5SessionError> {
        let root = self.root()?;
        let result = (|| {
            let mut identities = BTreeSet::new();
            let identity = identity(self.comm, self.file.expect("open"), TREE)?;
            identities.insert(identity);
            let mut out = Vec::new();
            let mut bytes = 0;
            self.walk(root, "", &mut identities, &mut bytes, &mut out)?;
            Ok(out)
        })();
        close_group(self.comm, root);
        result
    }
    fn walk(
        &self,
        group: native::Hid,
        prefix: &str,
        seen: &mut BTreeSet<(u64, u64)>,
        bytes: &mut usize,
        out: &mut Vec<DatasetInfo>,
    ) -> Result<(), Hdf5SessionError> {
        let count = read_group_link_count(
            self.comm,
            group,
            "session catalog link count",
            agree_session_descriptor,
            |count| {
                hdf5_control_kernel::tree_child_count_within_bound(count, seen.len(), MAX_OBJECTS)
            },
            "session catalog object bound",
        )?;
        for index in 0..count {
            let mut buf = [0u8; MAX_COMPONENT + 1];
            let len = native::link_name_by_idx(group, index, &mut buf);
            agree_phase(
                self.comm,
                matches!(len, Ok(n) if n > 0 && n <= MAX_COMPONENT),
                "session catalog component bound",
            )?;
            let len = len.map_err(|c| hdf5_error("H5Lget_name_by_idx", c))?;
            agree_session_descriptor(self.comm, &buf[..len])?;
            let component = std::str::from_utf8(&buf[..len]);
            agree_phase(self.comm, component.is_ok(), "session catalog UTF-8")?;
            let component = component.expect("agreed UTF-8");
            let path = if prefix.is_empty() {
                component.to_owned()
            } else {
                format!("{prefix}/{component}")
            };
            agree_phase(self.comm, valid_path(&path), "session catalog path bound")?;
            let next_bytes =
                hdf5_control_kernel::tree_add_bytes(*bytes, path.len(), MAX_TREE_BYTES);
            agree_phase(
                self.comm,
                next_bytes.is_some(),
                "session catalog aggregate bound",
            )?;
            *bytes = next_bytes.expect("agreed aggregate bound");
            let name = CString::new(component).expect("validated component");
            let is_group = agreed_link_kind(
                self.comm,
                group,
                &name,
                native::LinkObjectType::Group,
                "session catalog group kind",
                "session object kind",
                agree_session_descriptor,
            )?;
            if !is_group {
                check_kind(self.comm, group, &name, native::LinkObjectType::Dataset)?;
            }
            let object_id = identity(self.comm, group, &name)?;
            let prior_len = seen.len();
            let admitted = hdf5_control_kernel::tree_admit_object(prior_len, true, MAX_OBJECTS)
                && hdf5_control_kernel::tree_admit_object(
                    prior_len,
                    seen.insert(object_id),
                    MAX_OBJECTS,
                );
            agree_phase(self.comm, admitted, "session catalog alias or cycle")?;
            if is_group {
                let child = collective_handle_phase(
                    self.comm,
                    native::group_open(group, &name),
                    "session catalog group open",
                )?;
                let result = self.walk(child, &path, seen, bytes, out);
                close_group(self.comm, child);
                result?;
            } else {
                let dataset = collective_handle_phase(
                    self.comm,
                    native::dataset_open(group, &name),
                    "session catalog dataset open",
                )?;
                let mut resources = Hdf5Resources {
                    dataset: Some(dataset),
                    ..Hdf5Resources::default()
                };
                let result = read_leaf_metadata(
                    self.comm,
                    self.duplicate.expect("open"),
                    dataset,
                    &mut resources,
                    LeafName::Path(path),
                    LeafCatalogKind::Session,
                );
                crate::hdf5_io::close_hdf5_resources(self.comm, &mut resources);
                let info = result?;
                let leaf_bytes =
                    (info.global_shape.len() + info.extra_shape.len()) * 8 + info.provenance.len();
                let next_bytes =
                    hdf5_control_kernel::tree_add_bytes(*bytes, leaf_bytes, MAX_TREE_BYTES);
                agree_phase(
                    self.comm,
                    next_bytes.is_some(),
                    "session catalog metadata bound",
                )?;
                *bytes = next_bytes.expect("agreed metadata bound");
                let allocation = out.try_reserve(1);
                agree_phase(self.comm, allocation.is_ok(), "session catalog allocation")?;
                out.push(info);
            }
        }
        Ok(())
    }
}
fn identity(
    comm: &CartesianCommunicator,
    group: native::Hid,
    name: &CStr,
) -> Result<(u64, u64), Hdf5SessionError> {
    // Native file numbers are process-local; only use them in the local visited
    // set. Rank agreement on alias detection is performed by the caller.
    Ok(agreed_query(
        comm,
        native::hard_object_identity(group, name),
        "session object identity",
        "session hard object identity",
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{
        cleanup_owned_temp_dir_11b1, every_rank_11b1, owned_temp_dir_11b1, raw_h5_u64_attr,
        raw_h5_write_v4_dataset, raw_hex_encode, root_status_11b1,
    };
    use mpi::traits::Communicator;
    use pencil_array::MpiTopology;

    struct RawH5File {
        file: native::Hid,
        duplicate: ffi::MPI_Comm,
    }

    impl RawH5File {
        fn open(comm: &CartesianCommunicator, path: &Path) -> Self {
            let cpath = CString::new(path.to_str().expect("utf8 path")).expect("cstr path");
            let duplicate = ffi::comm_dup(comm.as_raw()).expect("raw MPI_Comm_dup");
            let mut fapl =
                native::plist_create(*hdf5_metno::globals::H5P_FILE_ACCESS).expect("raw fapl");
            assert!(native::fapl_set_mpio(fapl, duplicate, ffi::info_null()) >= 0);
            let file = native::file_open(fapl, &cpath, false, false).expect("raw H5Fopen");
            assert!(native::plist_close(&mut fapl) >= 0);
            Self { file, duplicate }
        }

        fn into_session<'c>(
            self,
            comm: &'c CartesianCommunicator,
            path: &Path,
        ) -> Hdf5FileSession<'c> {
            let cpath = CString::new(path.to_str().expect("utf8 path")).expect("cstr path");
            let file = self.file;
            let duplicate = self.duplicate;
            std::mem::forget(self);
            Hdf5FileSession {
                comm,
                file: Some(file),
                duplicate: Some(duplicate),
                id: 1,
                mode: 2,
                poisoned: false,
                path: cpath,
                hints: Vec::new(),
            }
        }
    }

    impl Drop for RawH5File {
        fn drop(&mut self) {
            assert!(native::file_close(&mut self.file) >= 0);
            assert_eq!(ffi::comm_free(&mut self.duplicate), ffi::MPI_SUCCESS as i32);
        }
    }

    fn close_raw_session(mut session: Hdf5FileSession<'_>) {
        if let Some(mut f) = session.file.take() {
            assert!(native::file_close(&mut f) >= 0);
        }
        if let Some(mut d) = session.duplicate.take() {
            assert_eq!(ffi::comm_free(&mut d), ffi::MPI_SUCCESS as i32);
        }
    }

    #[test]
    #[ignore = "requires a fresh MPI process; run this case under mpiexec"]
    fn hdf5_metadata_gate_direct() {
        let universe = mpi::initialize().expect("MPI must initialize once");
        let world = universe.world();
        let size = world.size() as usize;
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();

        assert!(metadata_gate(comm, true, None, "test").is_ok());
        assert!(matches!(
            metadata_gate(comm, false, Some(IoError::IncompleteFile), "test"),
            Err(IoError::IncompleteFile)
        ));
        assert!(matches!(
            metadata_gate(comm, false, None, "test"),
            Err(IoError::MetadataMismatch { field: "test" })
        ));
        if size > 1 {
            let local_ok = world.rank() == 0;
            let res = metadata_gate(comm, local_ok, Some(IoError::IncompleteFile), "mixed");
            every_rank_11b1(&world, || {
                matches!(res, Err(IoError::MetadataMismatch { field: "mixed" }))
            });
        }
    }

    #[test]
    #[ignore = "requires a fresh MPI process; run this case under mpiexec"]
    fn hdf5_collective_handle_phase_direct() {
        let universe = mpi::initialize().expect("MPI must initialize once");
        let world = universe.world();
        let size = world.size() as usize;
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();

        let opened = collective_handle_phase(comm, Ok(42), "direct handle open");
        every_rank_11b1(&world, || matches!(opened, Ok(42)));

        let failed = collective_handle_phase(comm, Err(-1), "direct handle fail");
        every_rank_11b1(&world, || {
            matches!(
                failed,
                Err(IoError::Native {
                    operation: "direct handle fail",
                    code: -1
                })
            )
        });
    }

    #[test]
    #[ignore = "requires a fresh MPI process; run this case under mpiexec"]
    fn hdf5_read_schema_metadata_direct() {
        use crate::INCOMPLETE_MARKER;
        use crate::hdf5_schema::Metadata;

        let universe = mpi::initialize().expect("MPI must initialize once");
        let world = universe.world();
        let size = world.size() as usize;
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let directory = owned_temp_dir_11b1(&world, "pencil-io-11b1-schema-direct");
        let vals: Vec<f64> = (0..16).map(|i| (i as f64) + 10.0).collect();

        let run_read = |path: &Path, extra_dims: &[usize]| -> Result<(), IoError> {
            let raw = RawH5File::open(comm, path);
            let mut g = native::group_open(raw.file, c"pencil_io_v4").expect("raw group");
            let mut ds = native::dataset_open(g, c"data").expect("raw dataset");
            let expected =
                Metadata::expected(2, 10, 8, extra_dims.len() as u64, extra_dims, &[4, 4]);
            let res = read_schema_metadata(
                comm,
                ds,
                SchemaReadMode::Read {
                    expected: &expected,
                    spatial_rank: 2,
                    width: 8,
                },
            )
            .map(|_| ());
            assert!(native::dataset_close(&mut ds) >= 0);
            assert!(native::group_close(&mut g) >= 0);
            drop(raw);
            res
        };

        let make_anon =
            |name: &str, mutate: &dyn Fn(&hdf5_metno::Dataset) -> Result<(), String>| {
                let p = directory.join(name);
                root_status_11b1(&world, || {
                    let f = hdf5_metno::File::create(&p).map_err(|e| e.to_string())?;
                    let g = f.create_group("pencil_io_v4").map_err(|e| e.to_string())?;
                    let ds = raw_h5_write_v4_dataset(
                        &g,
                        "data",
                        &[4, 4],
                        &[],
                        &[size as u64],
                        &[0, 1],
                        &vals,
                        None,
                    )?;
                    mutate(&ds)?;
                    f.close().map_err(|e| e.to_string())
                });
                world.barrier();
                p
            };

        let ok_p = make_anon("ok.h5", &|_| Ok(()));
        every_rank_11b1(&world, || run_read(&ok_p, &[]).is_ok());
        FAIL_GLOBAL_SHAPE_READ.set(world.rank() == 0);
        let failed = run_read(&ok_p, &[]);
        every_rank_11b1(&world, || {
            if world.rank() == 0 {
                matches!(
                    failed,
                    Err(IoError::Native {
                        operation: "H5Aread",
                        code: -1
                    })
                )
            } else {
                matches!(
                    failed,
                    Err(IoError::CollectivePrecondition {
                        phase: "HDF5 global shape metadata"
                    })
                )
            }
        });
        every_rank_11b1(&world, || run_read(&ok_p, &[]).is_ok());

        let ok_extra = directory.join("ok_extra.h5");
        let vals2: Vec<f64> = (0..32).map(|i| (i as f64) + 1.0).collect();
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&ok_extra).map_err(|e| e.to_string())?;
            let g = f.create_group("pencil_io_v4").map_err(|e| e.to_string())?;
            raw_h5_write_v4_dataset(
                &g,
                "data",
                &[4, 4],
                &[2],
                &[size as u64],
                &[0, 1],
                &vals2,
                None,
            )?;
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        every_rank_11b1(&world, || run_read(&ok_extra, &[2]).is_ok());

        // Order precedence: missing Commit beats retired TypeCode.
        let miss_commit_retired = make_anon("miss_commit_retired.h5", &|ds| {
            ds.delete_attr("pencil_io_commit")
                .map_err(|e| e.to_string())?;
            raw_h5_u64_attr(ds, "pencil_io_type", &[1])
        });
        every_rank_11b1(&world, || {
            matches!(
                run_read(&miss_commit_retired, &[]),
                Err(IoError::MetadataMismatch {
                    field: "missing HDF5 attribute"
                })
            )
        });

        // Order precedence: retired TypeCode beats missing Width.
        let retired_miss_width = make_anon("retired_miss_width.h5", &|ds| {
            raw_h5_u64_attr(ds, "pencil_io_type", &[1])?;
            ds.delete_attr("pencil_io_width").map_err(|e| e.to_string())
        });
        every_rank_11b1(&world, || {
            matches!(
                run_read(&retired_miss_width, &[]),
                Err(IoError::UnsupportedScalar { code: 1 })
            )
        });

        // Order precedence: missing GlobalShape exits before WriterGrid.
        let miss_global_bad_grid = make_anon("miss_global.h5", &|ds| {
            ds.delete_attr("pencil_io_global_shape")
                .map_err(|e| e.to_string())?;
            raw_h5_u64_attr(ds, "pencil_io_writer_grid", &[0])
        });
        every_rank_11b1(&world, || {
            matches!(
                run_read(&miss_global_bad_grid, &[]),
                Err(IoError::MetadataMismatch {
                    field: "missing HDF5 attribute"
                })
            )
        });

        let inc_p = make_anon("inc.h5", &|ds| {
            raw_h5_u64_attr(ds, "pencil_io_commit", &[INCOMPLETE_MARKER])
        });
        every_rank_11b1(&world, || {
            matches!(run_read(&inc_p, &[]), Err(IoError::IncompleteFile))
        });

        let inv_commit = make_anon("inv_commit.h5", &|ds| {
            raw_h5_u64_attr(ds, "pencil_io_commit", &[0xdead_beef])
        });
        every_rank_11b1(&world, || {
            matches!(run_read(&inv_commit, &[]), Err(IoError::InvalidFile { .. }))
        });

        for (tag, mutate) in [
            (
                "ver",
                &(|ds: &hdf5_metno::Dataset| raw_h5_u64_attr(ds, "pencil_io_version", &[3]))
                    as &dyn Fn(&hdf5_metno::Dataset) -> Result<(), String>,
            ),
            ("rank", &|ds| raw_h5_u64_attr(ds, "pencil_io_n", &[3])),
            ("type", &|ds| raw_h5_u64_attr(ds, "pencil_io_type", &[9])),
            ("width", &|ds| raw_h5_u64_attr(ds, "pencil_io_width", &[4])),
            ("erank", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_extra_rank", &[1])
            }),
            ("erank_big", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_extra_rank", &[1025])
            }),
            ("extra_present", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_extra_shape", &[2])
            }),
            ("global", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_global_shape", &[8, 2])
            }),
            ("zero_dim", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_global_shape", &[4, 0])
            }),
            ("grid_zero", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_writer_grid", &[0])
            }),
            ("perm_dup", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_writer_permutation", &[0, 0])
            }),
        ] {
            let p = make_anon(&format!("bad_{tag}.h5"), mutate);
            let res = run_read(&p, &[]);
            every_rank_11b1(&world, || {
                matches!(res, Err(IoError::MetadataMismatch { .. }))
            });
        }

        cleanup_owned_temp_dir_11b1(&world, &directory);
    }

    #[test]
    #[ignore = "requires a fresh MPI process; run this case under mpiexec"]
    fn hdf5_read_leaf_metadata_direct() {
        use crate::INCOMPLETE_MARKER;

        let universe = mpi::initialize().expect("MPI must initialize once");
        let world = universe.world();
        let size = world.size() as usize;
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let directory = owned_temp_dir_11b1(&world, "pencil-io-11b1-leaf-direct");
        let vals: Vec<f64> = (0..16).map(|i| (i as f64) + 10.0).collect();

        let make_named =
            |file_name: &str,
             orig: &[u8],
             mutate: &dyn Fn(&hdf5_metno::Dataset) -> Result<(), String>| {
                let p = directory.join(file_name);
                let link = raw_hex_encode(orig);
                root_status_11b1(&world, || {
                    let f = hdf5_metno::File::create(&p).map_err(|e| e.to_string())?;
                    let g = f
                        .create_group("pencil_io_named_v4")
                        .map_err(|e| e.to_string())?;
                    let ds = raw_h5_write_v4_dataset(
                        &g,
                        &link,
                        &[4, 4],
                        &[],
                        &[size as u64],
                        &[0, 1],
                        &vals,
                        Some(orig),
                    )?;
                    mutate(&ds)?;
                    f.close().map_err(|e| e.to_string())
                });
                world.barrier();
                (p, link)
            };

        let run_leaf = |path: &Path, link: &str, kind: LeafCatalogKind, with_hex: bool| {
            let raw = RawH5File::open(comm, path);
            let mut g = native::group_open(raw.file, c"pencil_io_named_v4").expect("raw group");
            let clink = CString::new(link).expect("link cstr");
            let ds = native::dataset_open(g, &clink).expect("raw dataset");
            let mut resources = Hdf5Resources {
                dataset: Some(ds),
                ..Hdf5Resources::default()
            };
            let leaf_name = if with_hex {
                LeafName::HexLink(link.as_bytes())
            } else {
                LeafName::Path("leaf".to_owned())
            };
            let res = read_leaf_metadata(comm, raw.duplicate, ds, &mut resources, leaf_name, kind);
            close_hdf5_resources(comm, &mut resources);
            assert!(native::group_close(&mut g) >= 0);
            drop(raw);
            res
        };

        let (valid_p, valid_link) = make_named("cat_ok.h5", "alpha_β".as_bytes(), &|_| Ok(()));
        let par_ok = run_leaf(&valid_p, &valid_link, LeafCatalogKind::Parallel, true);
        let expected_provenance = [size as u64, 0, 1].map(u64::to_le_bytes).concat();
        let matches_info = |info: &DatasetInfo, name| {
            info.name.as_deref() == Some(name)
                && info.scalar_type == ScalarType::F64
                && info.global_shape == [4, 4]
                && info.extra_shape.is_empty()
                && info.provenance == expected_provenance
        };
        every_rank_11b1(
            &world,
            || matches!(&par_ok, Ok(info) if matches_info(info, "alpha_β")),
        );
        let ses_ok = run_leaf(&valid_p, &valid_link, LeafCatalogKind::Session, false);
        every_rank_11b1(
            &world,
            || matches!(&ses_ok, Ok(info) if matches_info(info, "leaf")),
        );

        // 8d2: invalid UTF-8 and NUL rejected directly inside `read_leaf_metadata`.
        let (bad_utf8_p, bad_utf8_link) =
            make_named("cat_bad_utf8.h5", b"bad\xffname", &|_| Ok(()));
        let res_utf8 = run_leaf(&bad_utf8_p, &bad_utf8_link, LeafCatalogKind::Parallel, true);
        every_rank_11b1(&world, || res_utf8.is_err());

        let (bad_nul_p, bad_nul_link) = make_named("cat_bad_nul.h5", b"bad\0name", &|_| Ok(()));
        let res_nul = run_leaf(&bad_nul_p, &bad_nul_link, LeafCatalogKind::Parallel, true);
        every_rank_11b1(&world, || res_nul.is_err());

        let (unterminated_p, unterminated_link) =
            make_named("cat_unterminated.h5", b"leaf", &|ds| {
                let attr = ds
                    .attr("pencil_io_original_name")
                    .map_err(|e| e.to_string())?;
                let datatype = attr.dtype().map_err(|e| e.to_string())?;
                let raw = b"leafX";
                assert!(attr.shape().is_empty());
                assert_eq!(datatype.size(), raw.len());
                // SAFETY: Both handles are live and the scalar attribute consumes exactly five bytes.
                let code = unsafe {
                    hdf5_metno_sys::h5a::H5Awrite(attr.id(), datatype.id(), raw.as_ptr().cast())
                };
                assert!(code >= 0);
                Ok(())
            });
        let unterminated = run_leaf(
            &unterminated_p,
            &unterminated_link,
            LeafCatalogKind::Parallel,
            true,
        );
        every_rank_11b1(&world, || {
            matches!(
                unterminated,
                Err(IoError::MetadataMismatch {
                    field: "original name"
                })
            )
        });

        for (tag, mutate) in [
            (
                "ver",
                &(|ds: &hdf5_metno::Dataset| raw_h5_u64_attr(ds, "pencil_io_version", &[3]))
                    as &dyn Fn(&hdf5_metno::Dataset) -> Result<(), String>,
            ),
            ("commit", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_commit", &[INCOMPLETE_MARKER])
            }),
            ("retired", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_type", &[1])?;
                raw_h5_u64_attr(ds, "pencil_io_width", &[1])
            }),
            ("unknown_type", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_type", &[99])
            }),
            ("rank0", &|ds| raw_h5_u64_attr(ds, "pencil_io_n", &[0])),
            ("erank_big", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_extra_rank", &[1025])
            }),
            ("zero_dim", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_global_shape", &[4, 0])
            }),
            ("overflow_bytes", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_global_shape", &[u64::MAX / 2, 1])
            }),
            ("grid_bad", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_writer_grid", &[0])
            }),
            ("perm_bad", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_writer_permutation", &[1, 1])
            }),
            ("native_mismatch", &|ds| {
                raw_h5_u64_attr(ds, "pencil_io_global_shape", &[2, 8])
            }),
        ] {
            let (p, link) = make_named(&format!("cat_{tag}.h5"), b"leaf", mutate);
            let res = run_leaf(&p, &link, LeafCatalogKind::Parallel, true);
            if tag == "retired" {
                every_rank_11b1(&world, || {
                    matches!(res, Err(IoError::UnsupportedScalar { code: 1 }))
                });
            } else if tag == "overflow_bytes" {
                every_rank_11b1(&world, || {
                    matches!(
                        res,
                        Err(IoError::CollectivePrecondition {
                            phase: "HDF5 catalog shape or provenance"
                        })
                    )
                });
            } else {
                every_rank_11b1(&world, || res.is_err());
            }
            if tag == "ver" || tag == "native_mismatch" {
                let res_s = run_leaf(&p, &link, LeafCatalogKind::Session, false);
                every_rank_11b1(&world, || res_s.is_err());
            }
        }

        cleanup_owned_temp_dir_11b1(&world, &directory);
    }

    #[test]
    #[ignore = "requires a fresh MPI process; run this case under mpiexec"]
    fn hdf5_tree_walk_direct() {
        let universe = mpi::initialize().expect("MPI must initialize once");
        let world = universe.world();
        let size = world.size() as usize;
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let directory = owned_temp_dir_11b1(&world, "pencil-io-11b1-tree-walk-direct");
        let vals: Vec<f64> = (0..16).map(|i| i as f64).collect();

        let walk_raw = |path: &Path| -> Result<(Vec<DatasetInfo>, usize), Hdf5SessionError> {
            let session = RawH5File::open(comm, path).into_session(comm, path);
            let mut root =
                native::group_open(session.file.expect("open"), TREE).expect("raw root group");
            let mut identities = BTreeSet::new();
            let root_id = native::hard_object_identity(session.file.expect("open"), TREE)
                .expect("raw root id");
            identities.insert(root_id);
            let mut out = Vec::new();
            let mut bytes = 0;
            let res = session.walk(root, "", &mut identities, &mut bytes, &mut out);
            // SAFETY: the session still owns the live H5Fopen identifier.
            let groups = unsafe {
                hdf5_metno_sys::h5f::H5Fget_obj_count(
                    session.file.expect("open"),
                    hdf5_metno_sys::h5f::H5F_OBJ_GROUP,
                )
            };
            assert!(native::group_close(&mut root) >= 0);
            let seen_len = identities.len();
            close_raw_session(session);
            every_rank_11b1(&world, || groups == 1);
            res.map(|()| (out, seen_len))
        };

        // 1. Valid nested hierarchy: root -> leaf_b, empty_sub/, sub/leaf_a.
        let ok_path = directory.join("tree_ok.h5");
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&ok_path).map_err(|e| e.to_string())?;
            let root = f
                .create_group("pencil_io_tree_v4")
                .map_err(|e| e.to_string())?;
            raw_h5_write_v4_dataset(
                &root,
                "leaf_b",
                &[4, 4],
                &[],
                &[size as u64],
                &[0, 1],
                &vals,
                None,
            )?;
            root.create_group("empty_sub").map_err(|e| e.to_string())?;
            let sub = root.create_group("sub").map_err(|e| e.to_string())?;
            raw_h5_write_v4_dataset(
                &sub,
                "leaf_a",
                &[4, 4],
                &[],
                &[size as u64],
                &[0, 1],
                &vals,
                None,
            )?;
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        let (cat, _) = walk_raw(&ok_path).unwrap();
        let names: Vec<String> = cat.into_iter().filter_map(|d| d.name).collect();
        every_rank_11b1(&world, || names == ["leaf_b", "sub/leaf_a"]);

        // An empty group still performs the count query before visiting any link.
        {
            let session = RawH5File::open(comm, &ok_path).into_session(comm, &ok_path);
            let file = session.file.expect("open");
            let path = c"/pencil_io_tree_v4/empty_sub";
            let mut group = native::group_open(file, path).expect("open empty group");
            let id = native::hard_object_identity(file, path).expect("empty group identity");
            let mut seen = BTreeSet::from([id]);
            let mut bytes = 0;
            let mut out = Vec::new();
            let bad_group = if world.rank() == 0 { -1 } else { group };
            let failed = session.walk(bad_group, "", &mut seen, &mut bytes, &mut out);
            every_rank_11b1(&world, || {
                matches!(
                    failed,
                    Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                        phase: "session catalog link count"
                    }))
                ) && seen.len() == 1
                    && bytes == 0
                    && out.is_empty()
            });
            let retry = session.walk(group, "", &mut seen, &mut bytes, &mut out);
            every_rank_11b1(&world, || retry.is_ok() && out.is_empty());
            assert!(native::group_close(&mut group) >= 0);
            close_raw_session(session);
        }

        // 2. Hard-link alias rejected by `tree_admit_object`.
        let alias_path = directory.join("tree_alias.h5");
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&alias_path).map_err(|e| e.to_string())?;
            let root = f
                .create_group("pencil_io_tree_v4")
                .map_err(|e| e.to_string())?;
            raw_h5_write_v4_dataset(
                &root,
                "leaf_b",
                &[4, 4],
                &[],
                &[size as u64],
                &[0, 1],
                &vals,
                None,
            )?;
            root.link_hard("/pencil_io_tree_v4/leaf_b", "alias")
                .map_err(|e| e.to_string())?;
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        let alias_res = walk_raw(&alias_path);
        every_rank_11b1(&world, || alias_res.is_err());

        // 3. Sibling after a full subtree reaches the 65,537th object cap inside `tree_admit_object`
        // WITHOUT inserting the 65,537th identity into `seen`.
        let cap_path = directory.join("tree_cap_65537.h5");
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&cap_path).map_err(|e| e.to_string())?;
            let root = f
                .create_group("pencil_io_tree_v4")
                .map_err(|e| e.to_string())?;
            // Fill the cap below `a`, keeping each group's link count below the cap.
            // The root's second child `z` is visited only after `a` fills the set.
            let a = root.create_group("a").map_err(|e| e.to_string())?;
            let mut created = 2usize; // root + a
            let mut bucket_idx = 0usize;
            while created < MAX_OBJECTS {
                let b = a
                    .create_group(&format!("b{bucket_idx:03}"))
                    .map_err(|e| e.to_string())?;
                created += 1;
                let take = (MAX_OBJECTS - created).min(255);
                for j in 0..take {
                    b.create_group(&format!("c{j:03}"))
                        .map_err(|e| e.to_string())?;
                }
                created += take;
                bucket_idx += 1;
            }
            assert_eq!(created, MAX_OBJECTS);
            root.create_group("z").map_err(|e| e.to_string())?;
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        {
            let session = RawH5File::open(comm, &cap_path).into_session(comm, &cap_path);
            let mut root =
                native::group_open(session.file.expect("open"), TREE).expect("raw root group");
            let mut identities = BTreeSet::new();
            let root_id = native::hard_object_identity(session.file.expect("open"), TREE)
                .expect("raw root id");
            identities.insert(root_id);
            let mut out = Vec::new();
            let mut bytes = 0;
            let res = session.walk(root, "", &mut identities, &mut bytes, &mut out);
            assert!(native::group_close(&mut root) >= 0);
            close_raw_session(session);
            every_rank_11b1(&world, || {
                matches!(
                    res,
                    Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                        phase: "session catalog alias or cycle"
                    }))
                ) && identities.len() == MAX_OBJECTS
            });
        }

        // 4. Depth > 32 rejected by `valid_hdf5_path_bytes` and unwound cleanly.
        let deep_path = directory.join("tree_deep.h5");
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&deep_path).map_err(|e| e.to_string())?;
            let mut g = f
                .create_group("pencil_io_tree_v4")
                .map_err(|e| e.to_string())?;
            for i in 0..33 {
                g = g
                    .create_group(&format!("g{i}"))
                    .map_err(|e| e.to_string())?;
            }
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        let deep_res = walk_raw(&deep_path);
        every_rank_11b1(&world, || deep_res.is_err());

        // 5. Bad leaf inside subgroup unwinds open ancestor group cleanly.
        let unwind_path = directory.join("tree_unwind.h5");
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&unwind_path).map_err(|e| e.to_string())?;
            let root = f
                .create_group("pencil_io_tree_v4")
                .map_err(|e| e.to_string())?;
            let sub = root.create_group("sub").map_err(|e| e.to_string())?;
            let ds = raw_h5_write_v4_dataset(
                &sub,
                "bad_leaf",
                &[4, 4],
                &[],
                &[size as u64],
                &[0, 1],
                &vals,
                None,
            )?;
            raw_h5_u64_attr(&ds, "pencil_io_version", &[3])?;
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        let unwind_res = walk_raw(&unwind_path);
        every_rank_11b1(&world, || {
            matches!(
                unwind_res,
                Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                    phase: "session catalog scalar metadata"
                }))
            )
        });

        cleanup_owned_temp_dir_11b1(&world, &directory);
    }

    #[test]
    #[ignore = "requires a fresh MPI process; run this case under mpiexec"]
    fn hdf5_inspect_tree_direct() {
        let universe = mpi::initialize().expect("MPI must initialize once");
        let world = universe.world();
        let size = world.size() as usize;
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let directory = owned_temp_dir_11b1(&world, "pencil-io-11b1-inspect-tree-direct");
        let vals: Vec<f64> = (0..16).map(|i| i as f64).collect();

        // 1. Valid tree inspected directly via `Hdf5FileSession::inspect_tree`.
        let ok_path = directory.join("inspect_ok.h5");
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&ok_path).map_err(|e| e.to_string())?;
            let root = f
                .create_group("pencil_io_tree_v4")
                .map_err(|e| e.to_string())?;
            raw_h5_write_v4_dataset(
                &root,
                "leaf",
                &[4, 4],
                &[],
                &[size as u64],
                &[0, 1],
                &vals,
                None,
            )?;
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        {
            let session = RawH5File::open(comm, &ok_path).into_session(comm, &ok_path);
            let cat = session.inspect_tree();
            let (failed, injected_ok) = if world.rank() == 0 {
                // Match the allocator request of the same empty Vec::try_reserve(1)
                // used by walk; do not bake in a Vec growth strategy or ABI size.
                let mut probe = Vec::<DatasetInfo>::new();
                probe.try_reserve(1).unwrap();
                let bytes = probe.capacity() * std::mem::size_of::<DatasetInfo>();
                let (result, injected) =
                    crate::mpi_preflight_tests::with_injected_allocation_failure(
                        Some(bytes),
                        || session.inspect_tree(),
                    );
                (result, injected == Some(bytes))
            } else {
                (session.inspect_tree(), true)
            };
            let retry = session.inspect_tree();
            close_raw_session(session);
            every_rank_11b1(&world, || {
                injected_ok
                    && matches!(
                        failed,
                        Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                            phase: "session catalog allocation"
                        }))
                    )
                    && matches!(cat, Ok(ref entries) if entries.len() == 1
                        && entries[0].name.as_deref() == Some("leaf"))
                    && matches!(retry, Ok(ref entries) if cat.as_ref().is_ok_and(|first| first == entries))
            });
        }

        // 2. Missing root `/pencil_io_tree_v4` rejected directly inside `inspect_tree` (`self.root()`).
        let no_root = directory.join("inspect_no_root.h5");
        root_status_11b1(&world, || {
            let f = hdf5_metno::File::create(&no_root).map_err(|e| e.to_string())?;
            f.close().map_err(|e| e.to_string())
        });
        world.barrier();
        {
            let session = RawH5File::open(comm, &no_root).into_session(comm, &no_root);
            let res = session.inspect_tree();
            close_raw_session(session);
            every_rank_11b1(&world, || res.is_err());
        }

        cleanup_owned_temp_dir_11b1(&world, &directory);
    }
}
