#![cfg(feature = "parallel-hdf5")]

use mpi::traits::*;
use num_complex::{Complex32, Complex64};
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    Hdf5FileSession, Hdf5ReadOptions, Hdf5SessionError, Hdf5WriteOptions, IoElement, IoError,
    MpiIoMode, MpiIoOptions,
};
use std::path::Path;

mod support;
use support::{cleanup_owned_temp_dir, owned_temp_dir};

fn all_ranks_ok<C: CommunicatorCollectives>(world: &C, ok: bool) -> bool {
    let mut all_ok = 0;
    world.all_reduce_into(
        &i32::from(ok),
        &mut all_ok,
        mpi::collective::SystemOperation::min(),
    );
    all_ok == 1
}

fn array<T: IoElement>(
    world: &mpi::topology::SimpleCommunicator,
    extra: ExtraShape,
    value: T,
) -> PencilArray<T, 2, 2> {
    let topology = MpiTopology::<2>::new(world, [world.size() as usize, 1]).unwrap();
    let pencil = Pencil::new(topology, [world.size() as usize + 1, 3], [1, 0]).unwrap();
    PencilArray::from_elem(pencil, extra, value).unwrap()
}
fn roundtrip<T: IoElement + PartialEq + std::fmt::Debug>(
    world: &mpi::topology::SimpleCommunicator,
    session: &mut Hdf5FileSession<'_>,
    name: &str,
    value: T,
    zero: T,
    empty: bool,
) {
    let extra = if empty {
        ExtraShape::new([0]).unwrap()
    } else {
        ExtraShape::scalar()
    };
    let source = array(world, extra.clone(), value);
    let mut dest = array(world, extra, zero);
    let chunks = if empty { vec![1, 1, 2] } else { vec![1, 2] };
    let options = Hdf5WriteOptions::default()
        .chunks(chunks)
        .shuffle(true)
        .deflate(1);
    session.write(name, source.view(), &options).unwrap();
    assert!(session.write(name, source.view(), &options).is_err());
    session
        .read(
            name,
            dest.view_mut(),
            &Hdf5ReadOptions::default().mode(MpiIoMode::Independent),
        )
        .unwrap();
    assert_eq!(dest.as_slice(), source.as_slice());
}
fn root_action(world: &mpi::topology::SimpleCommunicator, action: impl FnOnce()) {
    world.barrier();
    if world.rank() == 0 {
        action();
    }
    world.barrier();
}
fn malicious(world: &mpi::topology::SimpleCommunicator, path: &Path, kind: usize) {
    support::root_status(world, || {
        let file = hdf5_metno::File::create(path).map_err(|e| e.to_string())?;
        let group = file
            .create_group("pencil_io_tree_v4")
            .map_err(|e| e.to_string())?;
        match kind {
            0 => group.link_soft("/missing", "soft"),
            1 => group.link_external("missing-external.h5", "/outside", "external"),
            2 => group.link_hard("/pencil_io_tree_v4", "cycle"),
            3 => group
                .new_dataset::<f64>()
                .shape([2])
                .create("unknown")
                .map(|_| ()),
            4 => {
                file.unlink("pencil_io_tree_v4")
                    .map_err(|e| e.to_string())?;
                file.link_soft("/missing", "pencil_io_tree_v4")
            }
            5 => {
                file.unlink("pencil_io_tree_v4")
                    .map_err(|e| e.to_string())?;
                file.link_external("missing-external.h5", "/outside", "pencil_io_tree_v4")
            }
            _ => unreachable!(),
        }
        .map_err(|e| e.to_string())?;
        file.close().map_err(|e| e.to_string())
    });
    let topology = MpiTopology::<2>::new(world, [world.size() as usize, 1]).unwrap();
    let opened =
        Hdf5FileSession::open_read(path, topology.communicator(), &MpiIoOptions::default());
    let open_ok = opened.is_ok();
    let mut session = opened.ok();
    let mut dest = array(world, ExtraShape::scalar(), -123.0);
    let catalog_ok = session
        .as_mut()
        .is_some_and(|session| session.catalog().is_err());
    let read_ok = session.as_mut().is_some_and(|session| {
        session
            .read("soft", dest.view_mut(), &Hdf5ReadOptions::default())
            .is_err()
    });
    let unchanged = dest.as_slice().iter().all(|&v| v == -123.0);
    let close_ok = session
        .as_mut()
        .is_some_and(|session| session.close().is_ok());
    let ok = if kind >= 4 {
        !open_ok
    } else {
        open_ok && catalog_ok && read_ok && unchanged && close_ok
    };
    // HDF5 session open uses agreed phases, so a mixed open result aborts in the
    // source before this branch and cannot leave peers in a later collective.
    assert!(all_ranks_ok(world, ok), "malicious case {kind}");
}

#[test]
fn persistent_native_hierarchy_and_protocol() {
    let universe = mpi::initialize().expect("one MPI initialization per process");
    let world = universe.world();
    if let Ok(mode) = std::env::var("PENCIL_HDF_SESSION_CHILD") {
        let topology = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
        let mut session = Hdf5FileSession::create(
            std::env::var("PENCIL_HDF_SESSION_PATH").unwrap(),
            topology.communicator(),
            &MpiIoOptions::default(),
        )
        .unwrap();
        if mode == "closed" || mode == "closed-finalized" {
            session.close().unwrap();
            if mode == "closed-finalized" {
                drop(universe);
                drop(session);
                std::process::exit(0);
            }
            drop(session);
            drop(topology);
            drop(universe);
            std::process::exit(0);
        }
        if mode == "finalized" {
            drop(universe);
        }
        eprintln!("session child {mode}: entering unclosed Drop");
        drop(session);
        std::process::exit(86);
    }
    let directory = owned_temp_dir(&world, "pencil-hdf-session");
    let path = directory.join("tree.h5");
    let topology = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
    let comm = topology.communicator();
    let mut session = Hdf5FileSession::create(
        &path,
        comm,
        &MpiIoOptions::default().hint("cb_buffer_size", "1048576"),
    )
    .unwrap();
    assert!(session.catalog().unwrap().is_empty());
    for invalid in [
        "",
        "/a",
        "a/",
        "a//b",
        ".",
        "..",
        "a/../b",
        "bad\0name",
        "missing/child",
    ] {
        assert!(session.create_group(invalid).is_err(), "{invalid:?}");
    }
    assert!(session.create_group(&"x".repeat(256)).is_err());
    session.create_group("a").unwrap();
    session.create_group("a/b").unwrap();
    assert!(session.create_group("a/b").is_err());
    roundtrip(&world, &mut session, "a/b/f32", 1.25f32, -1.0, false);
    roundtrip(&world, &mut session, "a/f64", 2.5f64, -1.0, false);
    roundtrip(&world, &mut session, "i32", 123i32, -1, false);
    roundtrip(
        &world,
        &mut session,
        "c32",
        Complex32::new(1.0, -2.0),
        Complex32::new(0.0, 0.0),
        false,
    );
    roundtrip(
        &world,
        &mut session,
        "c64",
        Complex64::new(3.0, -4.0),
        Complex64::new(0.0, 0.0),
        false,
    );
    roundtrip(&world, &mut session, "empty", 1.0f64, 0.0, true);
    assert_eq!(session.catalog().unwrap().len(), 6);
    assert!(session.create_group("i32/child").is_err());
    let mut wrong_kind = array(&world, ExtraShape::scalar(), -77i32);
    assert!(
        session
            .read("a/b", wrong_kind.view_mut(), &Hdf5ReadOptions::default())
            .is_err()
    );
    assert!(wrong_kind.as_slice().iter().all(|&v| v == -77));
    let source = array(&world, ExtraShape::scalar(), 9i32);
    assert!(
        session
            .write(
                "bad_options",
                source.view(),
                &Hdf5WriteOptions::default().deflate(10)
            )
            .is_err()
    );
    assert!(
        session
            .write(
                "independent_filter",
                source.view(),
                &Hdf5WriteOptions::default()
                    .chunks(vec![1, 2])
                    .shuffle(true)
                    .mode(MpiIoMode::Independent)
            )
            .is_err()
    );
    let mut wrong = array(&world, ExtraShape::scalar(), -9f64);
    assert!(
        session
            .read("i32", wrong.view_mut(), &Hdf5ReadOptions::default())
            .is_err()
    );
    assert!(wrong.as_slice().iter().all(|&v| v == -9.0));
    // A tree member path is agreed as a session descriptor as well: a
    // rank-dependent path is the descriptor agreement phase, and a path over
    // the 64 KiB descriptor bound is rejected before any native call. This is
    // not #189; that rule is about the external file path, covered below.
    let over_bound = session.create_group(&"h".repeat(64 * 1024 + 1));
    assert!(
        matches!(
            &over_bound,
            Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                phase: "session descriptor bound"
            }))
        ),
        "over-bound session member path: {over_bound:?}"
    );
    if world.size() > 1 {
        let mixed = session.create_group(if world.rank() == 0 { "one" } else { "two" });
        assert!(
            matches!(
                &mixed,
                Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                    phase: "session descriptor agreement"
                }))
            ),
            "mixed session member path: {mixed:?}"
        );
        let result = if world.rank() == 0 {
            session.close()
        } else {
            session.catalog().map(|_| ())
        };
        assert!(result.is_err());
        let options = Hdf5WriteOptions::default().mode(if world.rank() == 0 {
            MpiIoMode::Independent
        } else {
            MpiIoMode::Collective
        });
        assert!(
            session
                .write("rank_options", source.view(), &options)
                .is_err()
        );
    }
    session
        .write("retry", source.view(), &Hdf5WriteOptions::default())
        .unwrap();
    session.close().unwrap();
    session.close().unwrap();
    assert!(session.catalog().is_err());
    drop(session);

    // Old tree roots fail at root kind checking; a v4 root with an old leaf
    // version is lazy for open_read and fails in the catalog scalar metadata.
    // Every version uses its own copy of the normal v4 file.
    for version in 1..=3u64 {
        let old_tree_root = directory.join(format!("old-tree-root-v{version}.h5"));
        support::root_status(&world, || {
            std::fs::copy(&path, &old_tree_root).map_err(|e| e.to_string())?;
            let file = hdf5_metno::File::open_rw(&old_tree_root).map_err(|e| e.to_string())?;
            file.relink("pencil_io_tree_v4", &format!("pencil_io_tree_v{version}"))
                .map_err(|e| e.to_string())?;
            file.close().map_err(|e| e.to_string())
        });
        world.barrier();
        for append in [false, true] {
            let opened = if append {
                Hdf5FileSession::open_append(&old_tree_root, comm, &MpiIoOptions::default())
            } else {
                Hdf5FileSession::open_read(&old_tree_root, comm, &MpiIoOptions::default())
            };
            let (open_ok, open_err, close_ok) = match opened {
                Ok(mut session) => (true, None, session.close().is_ok()),
                Err(error) => (false, Some(error), true),
            };
            let expected = !open_ok
                && matches!(
                    open_err.as_ref(),
                    Some(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                        phase: "session hard link and object kind"
                    }))
                )
                && close_ok;
            assert!(
                all_ranks_ok(&world, expected),
                "old tree root v{version} append={append}: open_ok={open_ok} err={open_err:?} close={close_ok}"
            );
        }
    }
    for version in 1..=3u64 {
        let old_tree_leaf = directory.join(format!("old-tree-leaf-v{version}.h5"));
        support::root_status(&world, || {
            std::fs::copy(&path, &old_tree_leaf).map_err(|e| e.to_string())?;
            let file = hdf5_metno::File::open_rw(&old_tree_leaf).map_err(|e| e.to_string())?;
            let dataset = file
                .dataset("pencil_io_tree_v4/i32")
                .map_err(|e| e.to_string())?;
            dataset
                .delete_attr("pencil_io_version")
                .map_err(|e| e.to_string())?;
            dataset
                .new_attr::<u64>()
                .create("pencil_io_version")
                .and_then(|attr| attr.as_writer().write_scalar(&version))
                .map_err(|e| e.to_string())?;
            drop(dataset);
            file.close().map_err(|e| e.to_string())
        });
        world.barrier();
        let opened = Hdf5FileSession::open_read(&old_tree_leaf, comm, &MpiIoOptions::default());
        let (mut leaf_session, open_ok) = match opened {
            Ok(session) => (Some(session), true),
            Err(error) => {
                eprintln!("old tree leaf v{version} open_read: {error:?}");
                (None, false)
            }
        };
        let old_leaf_catalog = leaf_session.as_mut().map(|session| session.catalog());
        let catalog_ok = open_ok
            && matches!(
                &old_leaf_catalog,
                Some(Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                    phase: "session catalog scalar metadata"
                })))
            );
        let close_ok = leaf_session
            .as_mut()
            .is_none_or(|session| session.close().is_ok());
        let all_ok = all_ranks_ok(&world, catalog_ok && close_ok);
        assert!(
            all_ok,
            "old tree leaf v{version} catalog/close: open_ok={open_ok} catalog={old_leaf_catalog:?} close_ok={close_ok}"
        );
        let old_leaf_append =
            Hdf5FileSession::open_append(&old_tree_leaf, comm, &MpiIoOptions::default());
        let (append_ok, append_err, append_close) = match old_leaf_append {
            Ok(mut session) => (true, None, session.close().is_ok()),
            Err(error) => (false, Some(error), true),
        };
        let append_expected = !append_ok
            && matches!(
                append_err.as_ref(),
                Some(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                    phase: "session catalog scalar metadata"
                }))
            )
            && append_close;
        assert!(
            all_ranks_ok(&world, append_expected),
            "old tree leaf v{version} open_append: open_ok={append_ok} err={append_err:?} close={append_close}"
        );
    }
    support::root_status(&world, || {
        let file = hdf5_metno::File::open(&path).map_err(|e| e.to_string())?;
        let members = file
            .group("pencil_io_tree_v4/a/b")
            .and_then(|group| group.member_names())
            .map_err(|e| e.to_string())?;
        if members.len() != 1 || members.first().is_none_or(|name| name.as_str() != "f32") {
            return Err("nested tree members".to_owned());
        }
        let dataset = file
            .dataset("pencil_io_tree_v4/a/b/f32")
            .map_err(|e| e.to_string())?;
        if dataset.shape() != [3, world.size() as usize + 1] {
            return Err("nested tree native shape".to_owned());
        }
        if dataset
            .dcpl()
            .map_err(|e| e.to_string())?
            .get_filters()
            .map_err(|e| e.to_string())?
            .is_empty()
        {
            return Err("nested tree filters".to_owned());
        }
        let raw = dataset.read_raw::<f32>().map_err(|e| e.to_string())?;
        if !raw.iter().all(|&value| value == 1.25) {
            return Err("nested tree payload".to_owned());
        }
        let roots = file.member_names().map_err(|e| e.to_string())?;
        if roots
            .iter()
            .any(|name| name.trim_start_matches('/') == "pencil_io_named_v4")
        {
            return Err("unexpected named namespace".to_owned());
        }
        file.close().map_err(|e| e.to_string())
    });
    world.barrier();
    let mut a = Hdf5FileSession::open_read(&path, comm, &MpiIoOptions::default()).unwrap();
    let mut b = Hdf5FileSession::open_read(&path, comm, &MpiIoOptions::default()).unwrap();
    if world.size() > 1 {
        let crossed = if world.rank() == 0 { &mut a } else { &mut b };
        assert!(crossed.close().is_err());
        let crossed = if world.rank() == 0 { &mut a } else { &mut b };
        assert!(crossed.catalog().is_err());
    }
    assert!(a.create_group("read_only").is_err());
    assert!(
        a.write("read_only", source.view(), &Hdf5WriteOptions::default())
            .is_err()
    );
    assert_eq!(a.catalog().unwrap().len(), 7);
    assert_eq!(b.catalog().unwrap().len(), 7);
    let mut persisted = array(&world, ExtraShape::scalar(), -1.0f32);
    for reopened in [&mut a, &mut b] {
        reopened
            .read("a/b/f32", persisted.view_mut(), &Hdf5ReadOptions::default())
            .unwrap();
        assert!(persisted.as_slice().iter().all(|&v| v == 1.25));
        persisted.as_mut_slice().fill(-1.0);
    }
    a.close().unwrap();
    b.close().unwrap();
    let mut append = Hdf5FileSession::open_append(&path, comm, &MpiIoOptions::default()).unwrap();
    append.create_group("later").unwrap();
    append
        .write("later/data", source.view(), &Hdf5WriteOptions::default())
        .unwrap();
    append.close().unwrap();
    // A second name for a valid leaf must reject the entire catalog.
    support::root_status(&world, || {
        let file = hdf5_metno::File::open_rw(&path).map_err(|e| e.to_string())?;
        file.link_hard("/pencil_io_tree_v4/i32", "/pencil_io_tree_v4/alias")
            .map_err(|e| e.to_string())?;
        file.close().map_err(|e| e.to_string())
    });
    world.barrier();
    let mut invalid = Hdf5FileSession::open_read(&path, comm, &MpiIoOptions::default()).unwrap();
    let catalog_ok = invalid.catalog().is_err();
    let close_ok = invalid.close().is_ok();
    let all_ok = all_ranks_ok(&world, catalog_ok && close_ok);
    assert!(
        all_ok,
        "aliased tree catalog/close: catalog_ok={catalog_ok} close_ok={close_ok}"
    );
    support::root_status(&world, || {
        let file = hdf5_metno::File::open_rw(&path).map_err(|e| e.to_string())?;
        file.unlink("pencil_io_tree_v4/alias")
            .map_err(|e| e.to_string())?;
        file.dataset("pencil_io_tree_v4/i32")
            .map_err(|e| e.to_string())?
            .attr("pencil_io_commit")
            .map_err(|e| e.to_string())?
            .write_scalar(&0x494e_434f_4d50_4c45u64)
            .map_err(|e| e.to_string())?;
        file.close().map_err(|e| e.to_string())
    });
    world.barrier();
    let mut invalid = Hdf5FileSession::open_read(&path, comm, &MpiIoOptions::default()).unwrap();
    let catalog_ok = invalid.catalog().is_err();
    let close_ok = invalid.close().is_ok();
    let all_ok = all_ranks_ok(&world, catalog_ok && close_ok);
    assert!(
        all_ok,
        "incomplete tree catalog/close: catalog_ok={catalog_ok} close_ok={close_ok}"
    );
    let reopened = Hdf5FileSession::open_append(&path, comm, &MpiIoOptions::default());
    let (open_ok, open_err, close_ok) = match reopened {
        Ok(mut session) => (true, None, session.close().is_ok()),
        Err(error) => (false, Some(error), true),
    };
    assert!(
        all_ranks_ok(&world, !open_ok && close_ok),
        "incomplete tree open_append: open_ok={open_ok} err={open_err:?} close_ok={close_ok}"
    );
    for kind in 0..6 {
        malicious(
            &world,
            &directory.join(format!("malicious-{kind}.h5")),
            kind,
        );
    }
    root_action(&world, || {
        for mode in ["open", "closed", "finalized", "closed-finalized"] {
            let mpi_tmp = directory.join(format!("child-mpi-{mode}"));
            std::fs::create_dir(&mpi_tmp).unwrap();
            let mut command = std::process::Command::new("/bin/bash");
            command.env_clear().env("PATH", std::env::var("PATH").unwrap()).env("LD_LIBRARY_PATH", std::env::var("LD_LIBRARY_PATH").unwrap_or_default())
                .env("HOME", &mpi_tmp)
                .env("PENCIL_HDF_SESSION_CHILD", mode).env("PENCIL_HDF_SESSION_PATH", directory.join(format!("child-{mode}.h5")))
                .arg("-c").arg("ulimit -c 0; exec mpiexec --mca orte_base_help_aggregate 0 --mca orte_tmpdir_base \"$2\" --oversubscribe -n 1 \"$1\" --exact persistent_native_hierarchy_and_protocol --nocapture")
                .arg("hdf-session-child").arg(std::env::current_exe().unwrap()).arg(&mpi_tmp);
            let output = command.output().unwrap();
            eprintln!(
                "session child diag {mode}: directory={directory:?} directory_bytes={} mpi_tmp={mpi_tmp:?} mpi_tmp_bytes={} child_path={:?} child_path_bytes={} status={:?} stdout={:?} mpi_tmp_entries={:?}",
                std::os::unix::ffi::OsStrExt::as_bytes(directory.as_os_str()).len(),
                std::os::unix::ffi::OsStrExt::as_bytes(mpi_tmp.as_os_str()).len(),
                directory.join(format!("child-{mode}.h5")),
                std::os::unix::ffi::OsStrExt::as_bytes(
                    directory.join(format!("child-{mode}.h5")).as_os_str()
                )
                .len(),
                output.status,
                output.stdout,
                std::fs::read_dir(&mpi_tmp).and_then(|entries| entries
                    .map(|entry| entry.map(|entry| entry.file_name()))
                    .collect::<std::io::Result<Vec<_>>>()),
            );
            assert_eq!(
                output.status.success(),
                mode == "closed" || mode == "closed-finalized",
                "{mode}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            eprintln!(
                "session child {mode}: status={} stderr={}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
            if mode == "open" {
                assert!(
                    String::from_utf8_lossy(&output.stderr)
                        .contains("session child open: entering unclosed Drop")
                );
                // Open MPI's help-message transport can itself fail during abort.
                // Require its exit code, not localized/best-effort help output.
                assert_eq!(output.status.code(), Some(1));
            }
            if mode == "finalized" {
                assert!(
                    String::from_utf8_lossy(&output.stderr)
                        .contains("session child finalized: entering unclosed Drop")
                );
                assert!(!String::from_utf8_lossy(&output.stderr).contains("MPI_ABORT was invoked"));
                assert_eq!(
                    output.status.code(),
                    Some(134),
                    "SIGABRT, not an MPI call after finalize"
                );
            }
        }
    });
    // A writer grid with more axes than the spatial rank is invalid provenance:
    // both the catalog and a read must reject it without touching the array.
    let bad_grid = directory.join("bad-grid.h5");
    let mut grid_session =
        Hdf5FileSession::create(&bad_grid, comm, &MpiIoOptions::default()).unwrap();
    grid_session
        .write("grid", source.view(), &Hdf5WriteOptions::default())
        .unwrap();
    grid_session.close().unwrap();
    support::root_status(&world, || {
        let file = hdf5_metno::File::open_rw(&bad_grid).map_err(|e| e.to_string())?;
        let dataset = file
            .dataset("pencil_io_tree_v4/grid")
            .map_err(|e| e.to_string())?;
        dataset
            .delete_attr("pencil_io_writer_grid")
            .map_err(|e| e.to_string())?;
        dataset
            .new_attr::<u64>()
            .shape([3usize])
            .create("pencil_io_writer_grid")
            .and_then(|attr| attr.write_raw(&[1u64, 1, 1]))
            .map_err(|e| e.to_string())?;
        file.close().map_err(|e| e.to_string())
    });
    world.barrier();
    let mut bad = Hdf5FileSession::open_read(&bad_grid, comm, &MpiIoOptions::default()).unwrap();
    let catalog_ok = bad.catalog().is_err();
    let mut untouched = array(&world, ExtraShape::scalar(), -5i32);
    let read_ok = bad
        .read("grid", untouched.view_mut(), &Hdf5ReadOptions::default())
        .is_err();
    let untouched_ok = untouched.as_slice().iter().all(|&v| v == -5);
    let close_ok = bad.close().is_ok();
    let all_ok = all_ranks_ok(&world, catalog_ok && read_ok && untouched_ok && close_ok);
    assert!(
        all_ok,
        "bad grid catalog/read/close: catalog_ok={catalog_ok} read_ok={read_ok} untouched_ok={untouched_ok} close_ok={close_ok}"
    );
    // Run after the normal HDF5 session control to separate native path failures
    // from failures in the existing lifecycle/protocol coverage.
    //
    // #189: the external session file name keeps the descriptor bound (64 KiB);
    // only member paths inside the tree use MAX_PATH (4096). A 4097-byte name
    // must pass path preflight, so the deliberately invalid hint is the error;
    // a 64 KiB + 1 name is rejected by the path preflight before any options or
    // native call. The old tree bound rejected the 4097-byte name early.
    let invalid_hint = MpiIoOptions::default().hint("", "x");
    let long_external = std::path::PathBuf::from("h".repeat(4097));
    let long_external_result = Hdf5FileSession::create(&long_external, comm, &invalid_hint);
    let long_external_detail = match &long_external_result {
        Ok(_) => "Ok(session)".to_owned(),
        Err(error) => format!("{error:?}"),
    };
    let long_external_passed_path = matches!(
        &long_external_result,
        Err(Hdf5SessionError::Io(IoError::InvalidInput(
            "invalid or duplicate MPI hint"
        )))
    );
    let long_external_all_ok = all_ranks_ok(&world, long_external_passed_path);
    assert!(
        long_external_all_ok,
        "4097-byte external HDF5 session path must pass path preflight and reach the hint check: {long_external_detail}"
    );
    if let Ok(mut session) = long_external_result {
        session.close().unwrap();
    }

    // #189: the external file path passed to `Hdf5FileSession::open` keeps the
    // session descriptor rule. A rank-dependent name is the descriptor
    // agreement phase on every rank, decided before any native open.
    if world.size() > 1 {
        let mixed_external = directory.join(if world.rank() == 0 {
            "mixed-a.h5"
        } else {
            "mixed-b.h5"
        });
        let mixed_result = Hdf5FileSession::create(&mixed_external, comm, &invalid_hint);
        let mixed_detail = match &mixed_result {
            Ok(_) => "Ok(session)".to_owned(),
            Err(error) => format!("{error:?}"),
        };
        let mixed_ok = matches!(
            &mixed_result,
            Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
                phase: "session descriptor agreement"
            }))
        );
        assert!(
            all_ranks_ok(&world, mixed_ok),
            "rank-dependent external HDF5 session path must fail the session descriptor \
             agreement, got {mixed_detail}"
        );
        if let Ok(mut session) = mixed_result {
            session.close().unwrap();
        }
    }

    // #189: an over-bound external name is the descriptor bound phase on every
    // rank; it is not `InvalidPath` and not the member-path phase. The
    // deliberately invalid hint would be the next error, so reaching it would
    // prove the bound was skipped.
    let oversized_path = std::path::PathBuf::from("h".repeat(64 * 1024 + 1));
    let oversized_result = Hdf5FileSession::create(&oversized_path, comm, &invalid_hint);
    let oversized_detail = match &oversized_result {
        Ok(_) => "Ok(session)".to_owned(),
        Err(error) => format!("{error:?}"),
    };
    let oversized_ok = matches!(
        &oversized_result,
        Err(Hdf5SessionError::Io(IoError::CollectivePrecondition {
            phase: "session descriptor bound"
        }))
    );
    assert!(
        all_ranks_ok(&world, oversized_ok),
        "64 KiB + 1 external HDF5 session path must fail the session descriptor \
         bound, got {oversized_detail}"
    );
    if let Ok(mut session) = oversized_result {
        session.close().unwrap();
    }
    // The tree API has no collection writer: a combined-extra array is the
    // documented representation. Member stays the outermost native block.
    let combined_path = directory.join("combined-extra.h5");
    let combined_topology =
        MpiTopology::<3>::new(&world, [world.size() as usize, 1, 1]).map_err(|e| e.to_string());
    let combined_prepared = (|| -> Result<_, String> {
        let topology = combined_topology.as_ref().map_err(|e| e.to_string())?;
        let pencil = Pencil::<3, 3>::new_permuted(
            topology.clone(),
            [2, 3, 5],
            [2, 0, 1],
            AxisPermutation::new([2, 0, 1]).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let extra = ExtraShape::new([4, 7, 3]).map_err(|e| e.to_string())?;
        PencilArray::from_elem(pencil, extra, 0i32).map_err(|e| e.to_string())
    })();
    assert!(
        all_ranks_ok(&world, combined_prepared.is_ok()),
        "combined tree writer preparation: {:?}",
        combined_prepared.as_ref().err()
    );
    let mut combined = combined_prepared.unwrap();
    let combined_pencil = combined.pencil().clone();
    let combined_extra = combined.extra_shape().clone();
    {
        let mut view = combined.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        let mut fill_ok = true;
        for e0 in 0..4 {
            for e1 in 0..7 {
                for member in 0..3 {
                    for z in 0..ranges[2].len() {
                        for y in 0..ranges[1].len() {
                            for x in 0..ranges[0].len() {
                                let tag =
                                    (((((member * 7 + e1) * 4 + e0) * 5 + ranges[2].start + z) * 3
                                        + ranges[1].start
                                        + y)
                                        * 2
                                        + ranges[0].start
                                        + x) as i32;
                                if let Some(slot) = view.get_local_mut(&[e0, e1, member], [x, y, z])
                                {
                                    *slot = tag;
                                } else {
                                    fill_ok = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            all_ranks_ok(&world, fill_ok),
            "combined tree writer local indices"
        );
    }
    let combined_comm = combined_pencil.topology().communicator();
    let mut combined_session =
        Hdf5FileSession::create(&combined_path, combined_comm, &MpiIoOptions::default()).unwrap();
    let combined_group = combined_session.create_group("a");
    let combined_write =
        combined_session.write("a/combined", combined.view(), &Hdf5WriteOptions::default());
    let combined_close = combined_session.close();
    assert!(
        all_ranks_ok(
            &world,
            combined_group.is_ok() && combined_write.is_ok() && combined_close.is_ok()
        ),
        "combined tree create/write/close: {combined_group:?} {combined_write:?} {combined_close:?}"
    );
    support::root_status(&world, || {
        let file = hdf5_metno::File::open(&combined_path).map_err(|e| e.to_string())?;
        let dataset = file
            .dataset("pencil_io_tree_v4/a/combined")
            .map_err(|e| e.to_string())?;
        if dataset.shape() != [3, 7, 4, 5, 3, 2] {
            return Err("combined tree native shape".to_owned());
        }
        let raw = dataset.read_raw::<i32>().map_err(|e| e.to_string())?;
        for member in 0..3 {
            for e1 in 0..7 {
                for e0 in 0..4 {
                    for z in 0..5 {
                        for y in 0..3 {
                            for x in 0..2 {
                                let index = (((((member * 7 + e1) * 4 + e0) * 5 + z) * 3 + y) * 2
                                    + x) as usize;
                                if raw.get(index) != Some(&(index as i32)) {
                                    return Err(format!("combined tree payload {index}"));
                                }
                            }
                        }
                    }
                }
            }
        }
        file.close().map_err(|e| e.to_string())
    });
    world.barrier();
    let reader_topology =
        MpiTopology::<3>::new(&world, [world.size() as usize, 1, 1]).map_err(|e| e.to_string());
    let reader_prepared = (|| -> Result<_, String> {
        let topology = reader_topology.as_ref().map_err(|e| e.to_string())?;
        let pencil = Pencil::<3, 3>::new_permuted(
            topology.clone(),
            [2, 3, 5],
            [0, 1, 2],
            AxisPermutation::new([1, 2, 0]).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        PencilArray::from_elem(pencil, combined_extra.clone(), -1).map_err(|e| e.to_string())
    })();
    assert!(
        all_ranks_ok(&world, reader_prepared.is_ok()),
        "combined tree reader preparation: {:?}",
        reader_prepared.as_ref().err()
    );
    let mut combined_dest = reader_prepared.unwrap();
    let mut combined_reader =
        Hdf5FileSession::open_read(&combined_path, combined_comm, &MpiIoOptions::default())
            .unwrap();
    let combined_catalog = combined_reader.catalog();
    let combined_catalog_ok = combined_catalog.as_ref().is_ok_and(|entries| {
        entries.len() == 1
            && entries.first().is_some_and(|info| {
                info.name() == Some("a/combined")
                    && info.global_shape() == [2u64, 3, 5].as_slice()
                    && info.extra_shape() == [4u64, 7, 3].as_slice()
            })
    });
    let combined_read = combined_reader.read(
        "a/combined",
        combined_dest.view_mut(),
        &Hdf5ReadOptions::default(),
    );
    let combined_read_close = combined_reader.close();
    let mut combined_values = combined_read.is_ok();
    if combined_values {
        let ranges = combined_dest.pencil().local_ranges().clone();
        for e0 in 0..4 {
            for e1 in 0..7 {
                for member in 0..3 {
                    for z in 0..ranges[2].len() {
                        for y in 0..ranges[1].len() {
                            for x in 0..ranges[0].len() {
                                let index =
                                    ((((member * 7 + e1) * 4 + e0) * 5 + ranges[2].start + z) * 3
                                        + ranges[1].start
                                        + y)
                                        * 2
                                        + ranges[0].start
                                        + x;
                                combined_values &=
                                    combined_dest.view().get_local(&[e0, e1, member], [x, y, z])
                                        == Some(&(index as i32));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        all_ranks_ok(&world, combined_catalog_ok),
        "combined tree catalog: {combined_catalog:?}"
    );
    assert!(
        all_ranks_ok(&world, combined_values && combined_read_close.is_ok()),
        "combined tree reader: {combined_read:?} {combined_read_close:?}"
    );

    cleanup_owned_temp_dir(&world, &directory);
}
