#![cfg(feature = "parallel-hdf5")]

use mpi::traits::*;
use num_complex::{Complex32, Complex64};
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    Hdf5FileSession, Hdf5ReadOptions, Hdf5SessionError, Hdf5WriteOptions, IoElement, IoError,
    MpiIoMode, MpiIoOptions,
};
use std::io::Write as _;
use std::path::Path;

#[path = "support/hdf5_fixtures.rs"]
mod hdf5_fixtures;
mod support;
use hdf5_fixtures::{h5, mutate_h5_copy, replace_u64_attr, with_h5_rw};
use support::{all_ranks as all_ranks_ok, cleanup_owned_temp_dir, owned_temp_dir};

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
        // One write: `eprintln!` splits the line, and the MPI_Abort banner can land in between.
        std::io::stderr()
            .write_all(format!("session child {mode}: entering unclosed Drop\n").as_bytes())
            .unwrap();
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
    assert!(matches!(
        session.catalog(),
        Err(Hdf5SessionError::Invalid("closed or poisoned"))
    ));
    drop(session);

    let assert_session_open_err =
        |opened: Result<Hdf5FileSession<'_>, Hdf5SessionError>,
         label: &str,
         pred: &dyn Fn(&Hdf5SessionError) -> bool| {
            let (ok, detail) = match opened {
                Ok(mut session) => {
                    let closed = session.close().is_ok();
                    (false, format!("Ok(session) closed={closed}"))
                }
                Err(error) => (pred(&error), format!("{error:?}")),
            };
            assert!(all_ranks_ok(&world, ok), "{label}: {detail}");
        };

    let assert_catalog_err_and_close = |p: &Path, label: &str| {
        let mut s = Hdf5FileSession::open_read(p, comm, &MpiIoOptions::default()).unwrap();
        let catalog_ok = s.catalog().is_err();
        let close_ok = s.close().is_ok();
        assert!(
            all_ranks_ok(&world, catalog_ok && close_ok),
            "{label}: catalog_ok={catalog_ok} close_ok={close_ok}"
        );
    };
    let phase_err = |phase: &'static str| move |e: &Hdf5SessionError| matches!(e, Hdf5SessionError::Io(IoError::CollectivePrecondition { phase: p }) if *p == phase);

    for version in 1..=3u64 {
        let old_tree_root = directory.join(format!("old-tree-root-v{version}.h5"));
        mutate_h5_copy(&world, &path, &old_tree_root, false, |file| {
            h5(file.relink("pencil_io_tree_v4", &format!("pencil_io_tree_v{version}")))
        });
        for append in [false, true] {
            let opened = if append {
                Hdf5FileSession::open_append(&old_tree_root, comm, &MpiIoOptions::default())
            } else {
                Hdf5FileSession::open_read(&old_tree_root, comm, &MpiIoOptions::default())
            };
            assert_session_open_err(
                opened,
                &format!("old tree root v{version} append={append}"),
                &phase_err("session hard link and object kind"),
            );
        }

        let old_tree_leaf = directory.join(format!("old-tree-leaf-v{version}.h5"));
        mutate_h5_copy(&world, &path, &old_tree_leaf, false, |file| {
            let dataset = h5(file.dataset("pencil_io_tree_v4/i32"))?;
            replace_u64_attr(&dataset, "pencil_io_version", &[version])
        });
        let opened = Hdf5FileSession::open_read(&old_tree_leaf, comm, &MpiIoOptions::default());
        let (mut leaf_session, open_ok) = match opened {
            Ok(s) => (Some(s), true),
            Err(e) => {
                eprintln!("old tree leaf v{version} open_read: {e:?}");
                (None, false)
            }
        };
        let old_leaf_catalog = leaf_session.as_mut().map(Hdf5FileSession::catalog);
        let catalog_ok = open_ok
            && old_leaf_catalog.as_ref().is_some_and(|r| {
                r.as_ref()
                    .err()
                    .is_some_and(phase_err("session catalog scalar metadata"))
            });
        let close_ok = leaf_session.as_mut().is_none_or(|s| s.close().is_ok());
        assert!(
            all_ranks_ok(&world, catalog_ok && close_ok),
            "old tree leaf v{version} catalog/close: open_ok={open_ok} catalog={old_leaf_catalog:?} close_ok={close_ok}"
        );
        assert_session_open_err(
            Hdf5FileSession::open_append(&old_tree_leaf, comm, &MpiIoOptions::default()),
            &format!("old tree leaf v{version} open_append"),
            &phase_err("session catalog scalar metadata"),
        );
    }
    support::root_status(&world, || {
        let file = h5(hdf5_metno::File::open(&path))?;
        let members = h5(file
            .group("pencil_io_tree_v4/a/b")
            .and_then(|g| g.member_names()))?;
        if members != ["f32"] {
            return Err("nested tree members".to_owned());
        }
        let dataset = h5(file.dataset("pencil_io_tree_v4/a/b/f32"))?;
        if dataset.shape() != [3, world.size() as usize + 1] {
            return Err("nested tree native shape".to_owned());
        }
        if h5(h5(dataset.dcpl())?.get_filters())?.is_empty() {
            return Err("nested tree filters".to_owned());
        }
        if !h5(dataset.read_raw::<f32>())?.iter().all(|&v| v == 1.25) {
            return Err("nested tree payload".to_owned());
        }
        if h5(file.member_names())?
            .iter()
            .any(|n| n.trim_start_matches('/') == "pencil_io_named_v4")
        {
            return Err("unexpected named namespace".to_owned());
        }
        h5(file.close())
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
    assert_eq!(
        (a.catalog().unwrap().len(), b.catalog().unwrap().len()),
        (7, 7)
    );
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
    with_h5_rw(&world, &path, |file| {
        h5(file.link_hard("/pencil_io_tree_v4/i32", "/pencil_io_tree_v4/alias"))
    });
    assert_catalog_err_and_close(&path, "aliased tree catalog/close");
    with_h5_rw(&world, &path, |file| {
        h5(file.unlink("pencil_io_tree_v4/alias"))?;
        h5(h5(file.dataset("pencil_io_tree_v4/i32"))?
            .attr("pencil_io_commit")
            .and_then(|a| a.write_scalar(&0x494e_434f_4d50_4c45u64)))
    });
    assert_catalog_err_and_close(&path, "incomplete tree catalog/close");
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
        for (mode, ok, expected_code) in [
            ("open", false, Some(1)),
            ("closed", true, None),
            ("finalized", false, Some(134)),
            ("closed-finalized", true, None),
        ] {
            let mpi_tmp = directory.join(format!("child-mpi-{mode}"));
            let child_path = directory.join(format!("child-{mode}.h5"));
            std::fs::create_dir(&mpi_tmp).unwrap();
            let output = std::process::Command::new("/bin/bash")
                .env_clear()
                .env("PATH", std::env::var("PATH").unwrap())
                .env("LD_LIBRARY_PATH", std::env::var("LD_LIBRARY_PATH").unwrap_or_default())
                .env("HOME", &mpi_tmp)
                .env("PENCIL_HDF_SESSION_CHILD", mode)
                .env("PENCIL_HDF_SESSION_PATH", &child_path)
                .args([
                    "-c",
                    "ulimit -c 0; exec mpiexec --mca orte_base_help_aggregate 0 --mca orte_tmpdir_base \"$2\" --oversubscribe -n 1 \"$1\" --exact persistent_native_hierarchy_and_protocol --nocapture",
                    "hdf-session-child",
                ])
                .arg(std::env::current_exe().unwrap())
                .arg(&mpi_tmp)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            eprintln!(
                "session child {mode}: status={} tmp={mpi_tmp:?} stderr={stderr}",
                output.status
            );
            assert_eq!(output.status.success(), ok, "{mode}: {stderr}");
            if let Some(code) = expected_code {
                assert!(stderr.contains(&format!("session child {mode}: entering unclosed Drop")));
                if mode == "finalized" {
                    assert!(!stderr.contains("MPI_ABORT was invoked"));
                }
                assert_eq!(output.status.code(), Some(code), "{mode}");
            }
        }
    });
    // A writer grid with more axes than the spatial rank is invalid provenance.
    let bad_grid = directory.join("bad-grid.h5");
    let mut grid_session =
        Hdf5FileSession::create(&bad_grid, comm, &MpiIoOptions::default()).unwrap();
    grid_session
        .write("grid", source.view(), &Hdf5WriteOptions::default())
        .unwrap();
    grid_session.close().unwrap();
    with_h5_rw(&world, &bad_grid, |file| {
        let dataset = h5(file.dataset("pencil_io_tree_v4/grid"))?;
        replace_u64_attr(&dataset, "pencil_io_writer_grid", &[1, 1, 1])
    });
    let mut bad = Hdf5FileSession::open_read(&bad_grid, comm, &MpiIoOptions::default()).unwrap();
    let catalog_ok = bad.catalog().is_err();
    let mut untouched = array(&world, ExtraShape::scalar(), -5i32);
    let read_ok = bad
        .read("grid", untouched.view_mut(), &Hdf5ReadOptions::default())
        .is_err();
    let untouched_ok = untouched.as_slice().iter().all(|&v| v == -5);
    let close_ok = bad.close().is_ok();
    assert!(
        all_ranks_ok(&world, catalog_ok && read_ok && untouched_ok && close_ok),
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
    assert_session_open_err(
        Hdf5FileSession::create(&long_external, comm, &invalid_hint),
        "4097-byte external HDF5 session path must pass path preflight and reach the hint check",
        &|e| {
            matches!(
                e,
                Hdf5SessionError::Io(IoError::InvalidInput("invalid or duplicate MPI hint"))
            )
        },
    );

    if world.size() > 1 {
        let mixed_external = directory.join(if world.rank() == 0 {
            "mixed-a.h5"
        } else {
            "mixed-b.h5"
        });
        assert_session_open_err(
            Hdf5FileSession::create(&mixed_external, comm, &invalid_hint),
            "rank-dependent external HDF5 session path must fail the session descriptor agreement",
            &|e| {
                matches!(
                    e,
                    Hdf5SessionError::Io(IoError::CollectivePrecondition {
                        phase: "session descriptor agreement"
                    })
                )
            },
        );
    }

    let oversized_path = std::path::PathBuf::from("h".repeat(64 * 1024 + 1));
    assert_session_open_err(
        Hdf5FileSession::create(&oversized_path, comm, &invalid_hint),
        "64 KiB + 1 external HDF5 session path must fail the session descriptor bound",
        &|e| {
            matches!(
                e,
                Hdf5SessionError::Io(IoError::CollectivePrecondition {
                    phase: "session descriptor bound"
                })
            )
        },
    );
    fn for_combined_local(
        ranges: &[std::ops::Range<usize>; 3],
        mut f: impl FnMut([usize; 3], [usize; 3], i32) -> bool,
    ) -> bool {
        let mut ok = true;
        for e0 in 0..4 {
            for e1 in 0..7 {
                for member in 0..3 {
                    for z in 0..ranges[2].len() {
                        for y in 0..ranges[1].len() {
                            for x in 0..ranges[0].len() {
                                let gx = ranges[0].start + x;
                                let gy = ranges[1].start + y;
                                let gz = ranges[2].start + z;
                                let tag = (((((member * 7 + e1) * 4 + e0) * 5 + gz) * 3 + gy) * 2
                                    + gx) as i32;
                                ok &= f([e0, e1, member], [x, y, z], tag);
                            }
                        }
                    }
                }
            }
        }
        ok
    }
    let prep_3d = |decomp: [usize; 3], perm: [usize; 3], fill: i32, extra: ExtraShape| {
        let topo =
            MpiTopology::<3>::new(&world, [world.size() as usize, 1, 1]).map_err(|e| e.to_string());
        let res = (|| -> Result<_, String> {
            let t = topo.as_ref().map_err(|e| e.to_string())?;
            let p = Pencil::<3, 3>::new_permuted(
                t.clone(),
                [2, 3, 5],
                decomp,
                AxisPermutation::new(perm).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            PencilArray::from_elem(p, extra, fill).map_err(|e| e.to_string())
        })();
        assert!(
            all_ranks_ok(&world, res.is_ok()),
            "combined tree preparation: {:?}",
            res.as_ref().err()
        );
        res.unwrap()
    };

    let combined_path = directory.join("combined-extra.h5");
    let combined_extra = ExtraShape::new([4, 7, 3]).unwrap();
    let mut combined = prep_3d([2, 0, 1], [2, 0, 1], 0, combined_extra.clone());
    let combined_pencil = combined.pencil().clone();
    {
        let mut view = combined.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        let fill_ok = for_combined_local(&ranges, |extra_idx, local, tag| {
            view.get_local_mut(&extra_idx, local)
                .map(|slot| *slot = tag)
                .is_some()
        });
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
        let file = h5(hdf5_metno::File::open(&combined_path))?;
        let dataset = h5(file.dataset("pencil_io_tree_v4/a/combined"))?;
        if dataset.shape() != [3, 7, 4, 5, 3, 2] {
            return Err("combined tree native shape".to_owned());
        }
        let raw = h5(dataset.read_raw::<i32>())?;
        if raw.len() != 3 * 7 * 4 * 5 * 3 * 2 || raw.iter().enumerate().any(|(i, &v)| v != i as i32)
        {
            return Err("combined tree payload".to_owned());
        }
        h5(file.close())
    });
    world.barrier();
    let mut combined_dest = prep_3d([0, 1, 2], [1, 2, 0], -1, combined_extra);
    let mut combined_reader =
        Hdf5FileSession::open_read(&combined_path, combined_comm, &MpiIoOptions::default())
            .unwrap();
    let combined_catalog = combined_reader.catalog();
    let combined_catalog_ok = combined_catalog.as_ref().is_ok_and(|entries| {
        entries.len() == 1
            && entries[0].name() == Some("a/combined")
            && entries[0].global_shape() == [2, 3, 5]
            && entries[0].extra_shape() == [4, 7, 3]
    });
    let combined_read = combined_reader.read(
        "a/combined",
        combined_dest.view_mut(),
        &Hdf5ReadOptions::default(),
    );
    let combined_read_close = combined_reader.close();
    let ranges = combined_dest.pencil().local_ranges().clone();
    let combined_values = combined_read.is_ok()
        && for_combined_local(&ranges, |extra_idx, local, tag| {
            combined_dest.view().get_local(&extra_idx, local) == Some(&tag)
        });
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
