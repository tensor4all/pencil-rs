use std::{path::Path, process::Command, sync::Arc};

use mpi::traits::{Communicator, CommunicatorCollectives};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    CatalogError, DatasetInfo, IoError, MpiFileSession, MpiIoOptions, MpiSessionError,
    NamedIoError, append_mpi_named, read_mpi_named, read_mpi_named_catalog,
};

mod support;
use support::{
    all_ranks as all_ranks_ok, cleanup_owned_temp_dir, owned_temp_dir,
    root_image_status as session_root_bytes, root_write, u64_word,
};

const COMMIT_WORD: u64 = 0x434f_4d4d_4954_5445;

fn array(topology: &Arc<MpiTopology<2>>, value: i32) -> PencilArray<i32, 2, 2> {
    let pencil = Pencil::<2, 2>::new(topology.clone(), [4, 5], [0, 1]).unwrap();
    PencilArray::from_elem(pencil, ExtraShape::scalar(), value).unwrap()
}

fn names(catalog: &[DatasetInfo]) -> Vec<&str> {
    catalog.iter().map(|d| d.name().unwrap()).collect()
}

// Run directly, outside mpiexec: this harness launches a fresh MPI child.
#[test]
#[ignore = "fresh MPI subprocess harness; run outside mpiexec"]
fn mpi_file_session_active_drop_is_failstop() {
    for mode in ["active", "finalized"] {
        let output = Command::new("timeout")
            .args(["30", "mpiexec", "-n", "1"])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mpi_file_session_lifecycle_and_collective_errors",
                "--nocapture",
            ])
            .env("PENCIL_MPI_ACTIVE_DROP_CHILD", mode)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("SESSION_DROP_REACHED"),
            "child did not reach Drop: {stderr}"
        );
        assert!(
            !output.status.success(),
            "an open session Drop must fail-stop"
        );
        assert_ne!(output.status.code(), Some(124), "Drop hung: {stderr}");
        if mode == "finalized" {
            assert!(
                !stderr.contains("MPI_ABORT"),
                "must not call MPI_Abort after finalization: {stderr}"
            );
        }
    }
}

#[test]
fn mpi_file_session_lifecycle_and_collective_errors() {
    let universe = mpi::initialize().expect("MPI initialize once");
    let world = universe.world();
    let topology = MpiTopology::new(&world, [world.size() as usize, 1]).unwrap();
    let comm = topology.communicator();

    if std::env::var_os("PENCIL_MPI_ACTIVE_DROP_CHILD").is_some() {
        let dir = owned_temp_dir(&world, "pencil-mpi-session-child");
        let path = dir.join("persistent.pio");
        let active = MpiFileSession::create(comm, &path, &MpiIoOptions::default()).unwrap();
        // Unlink the test-owned path before fail-stop; the native handle stays open.
        cleanup_owned_temp_dir(&world, &dir);
        if std::env::var("PENCIL_MPI_ACTIVE_DROP_CHILD").unwrap() == "finalized" {
            drop(universe);
        }
        eprintln!("SESSION_DROP_REACHED");
        drop(active);
        unreachable!("active Drop aborts");
    }

    // P1: a session record whose wire-order [spatial..., extra...] product
    // overflows before its trailing zero must be rejected before any commit,
    // not accepted because global and extra products are computed separately.
    let empty_axis = (1usize << (usize::BITS / 2 - 1)) - 1;
    let empty_pencil = Pencil::<2, 2>::new(topology.clone(), [2, 1], [0, 1]).unwrap();
    let empty = PencilArray::from_elem(
        empty_pencil.clone(),
        ExtraShape::new([empty_axis, empty_axis, 3, 0]).unwrap(),
        0i32,
    )
    .unwrap();
    let control = PencilArray::from_elem(
        empty_pencil.clone(),
        ExtraShape::new([empty_axis, empty_axis, 0, 3]).unwrap(),
        -1i32,
    )
    .unwrap();
    macro_rules! assert_all {
        ($cond:expr $(, $($msg:tt)+)?) => {{
            let ok = all_ranks_ok(&world, $cond);
            assert!(ok $(, $($msg)+)?);
        }};
    }
    let p1_options = MpiIoOptions::default();
    let retry_source = array(&topology, 7);
    let empty_dir = owned_temp_dir(&world, "pencil-mpi-session-empty-wire");
    let empty_path = empty_dir.join("empty-wire.pio");
    let mut empty_session = MpiFileSession::create(comm, &empty_path, &p1_options).unwrap();
    let baseline = session_root_bytes(&world, &empty_path);
    let rejected = empty_session.write_named("empty-wire", empty.view());
    let after_reject = session_root_bytes(&world, &empty_path);
    let retry = empty_session.write_named("after-reject", retry_source.view());
    let closed = empty_session.close();
    let mut reopened = array(&topology, -1);
    let observation = match MpiFileSession::open_read(comm, &empty_path, &p1_options) {
        Ok(mut session) => {
            let read = session.read_named("after-reject", reopened.view_mut());
            let catalog = session.catalog();
            let close = session.close();
            Some((read, catalog, close))
        }
        Err(error) => {
            eprintln!("empty-wire reopen failed: {error:?}");
            None
        }
    };
    cleanup_owned_temp_dir(&world, &empty_dir);
    let baseline = baseline.expect("session empty-wire baseline observation");
    let after_reject = after_reject.expect("session empty-wire byte observation");
    assert_all!(
        matches!(
            &rejected,
            Err(MpiSessionError::Named(NamedIoError::Io(
                IoError::SizeLimit {
                    what: "global element count"
                }
            )))
        ),
        "CM_NAMED_RECORD_PREFIX rank={} actual={rejected:?} expected=SizeLimit",
        world.rank()
    );
    assert_all!(
        retry.is_ok(),
        "session write after rejected empty record: {retry:?}"
    );
    assert_all!(
        closed.is_ok(),
        "session close after rejected empty record: {closed:?}"
    );
    assert_all!(
        baseline.len() == 32,
        "session create baseline is the 32-byte header"
    );
    assert_all!(
        baseline == after_reject,
        "rejected empty record must leave every byte unchanged"
    );
    let (obs_present, read_ok, values_ok, cat_ok, obs_close_ok) = match &observation {
        Some((read, catalog, close)) => (
            true,
            read.is_ok(),
            reopened.as_slice().iter().all(|&v| v == 7),
            catalog
                .as_ref()
                .is_ok_and(|r| r.len() == 1 && r[0].name() == Some("after-reject")),
            close.is_ok(),
        ),
        None => (false, false, false, false, false),
    };
    assert_all!(obs_present, "rejected empty record prevented a fresh open");
    assert_all!(read_ok, "reopened read: {observation:?}");
    assert_all!(values_ok, "reopened values must be the known 7");
    assert_all!(cat_ok, "reopened catalog: {observation:?}");
    assert_all!(obs_close_ok, "reopened close: {observation:?}");

    let control_dir = owned_temp_dir(&world, "pencil-mpi-session-empty-control");
    let control_path = control_dir.join("empty-wire-control.pio");
    let mut control_read = PencilArray::from_elem(
        empty_pencil,
        ExtraShape::new([empty_axis, empty_axis, 0, 3]).unwrap(),
        -2i32,
    )
    .unwrap();
    let mut control_session = MpiFileSession::create(comm, &control_path, &p1_options).unwrap();
    let control_empty = control_session.catalog();
    let control_write = control_session.write_named("control", control.view());
    let control_load = control_session.read_named("control", control_read.view_mut());
    let control_names = control_session.catalog();
    let control_close = control_session.close();
    cleanup_owned_temp_dir(&world, &control_dir);
    assert_all!(
        matches!(&control_empty, Ok(c) if c.is_empty()),
        "empty session catalog: {control_empty:?}"
    );
    assert_all!(
        control_write.is_ok(),
        "legal zero-reached empty record: {control_write:?}"
    );
    assert_all!(
        control_load.is_ok(),
        "legal empty record round trip: {control_load:?}"
    );
    assert_all!(control_read.as_slice().is_empty());
    assert_all!(
        control_names
            .as_ref()
            .is_ok_and(|r| r.len() == 1 && r[0].name() == Some("control")),
        "control catalog: {control_names:?}"
    );
    assert_all!(control_close.is_ok(), "control close: {control_close:?}");

    let dir = owned_temp_dir(&world, "pencil-mpi-session");
    let path = dir.join("persistent.pio");
    let options = MpiIoOptions::default();
    assert!(MpiFileSession::open_read(comm, dir.join("missing.pio"), &options).is_err());
    assert!(
        MpiFileSession::create(
            comm,
            dir.join("bad-options.pio"),
            &MpiIoOptions::default().hint("", "invalid")
        )
        .is_err()
    );
    assert!(!dir.join("bad-options.pio").exists());
    let source = array(&topology, 11);
    let second = array(&topology, 22);
    let mut session = MpiFileSession::create(comm, &path, &options).unwrap();
    session.write_named("first", source.view()).unwrap();
    session.write_named("second", second.view()).unwrap();
    session.flush().unwrap();
    assert_eq!(names(&session.catalog().unwrap()), vec!["first", "second"]);

    let mut first = array(&topology, -1);
    let mut second_read = array(&topology, -1);
    session.read_named("first", first.view_mut()).unwrap();
    session
        .read_named("second", second_read.view_mut())
        .unwrap();
    assert!(first.as_slice().iter().all(|&x| x == 11));
    assert!(second_read.as_slice().iter().all(|&x| x == 22));
    session.close().unwrap();
    assert!(MpiFileSession::create(comm, &path, &options).is_err());
    assert!(matches!(
        session.write_named("closed", source.view()),
        Err(MpiSessionError::Closed)
    ));
    assert!(matches!(
        session.read_named("first", first.view_mut()),
        Err(MpiSessionError::Closed)
    ));

    // The old path API can read and inspect a session-created container.
    read_mpi_named(&path, "first", first.view_mut()).unwrap();
    assert_eq!(read_mpi_named_catalog(&path, comm).unwrap().len(), 2);

    let mut append = MpiFileSession::open_append(comm, &path, &options).unwrap();
    append.write_named("third", source.view()).unwrap();
    assert_eq!(
        names(&append.catalog().unwrap()),
        vec!["first", "second", "third"]
    );
    append.close().unwrap();
    append_mpi_named(&path, "legacy", source.view()).unwrap();

    let mut readonly = MpiFileSession::open_read(comm, &path, &options).unwrap();
    let before = first.as_slice().to_vec();
    assert!(readonly.write_named("forbidden", source.view()).is_err());
    assert_eq!(first.as_slice(), before.as_slice());
    assert!(readonly.read_named("missing", first.view_mut()).is_err());
    assert_eq!(first.as_slice(), before.as_slice());
    readonly.close().unwrap();

    if world.size() > 1 {
        // Every rank chooses a different operation, then the same handle remains usable.
        let mut mixed = MpiFileSession::open_append(comm, &path, &options).unwrap();
        let mut mixed_target = array(&topology, -9);
        let mixed_result = if world.rank() == 0 {
            mixed.write_named("mixed", source.view()).map(|_| ())
        } else {
            mixed
                .read_named("first", mixed_target.view_mut())
                .map(|_| ())
        };
        assert!(mixed_result.is_err());
        let legacy_result = if world.rank() == 0 {
            mixed.close().map_err(|e| e.to_string())
        } else {
            read_mpi_named(&path, "first", mixed_target.view_mut()).map_err(|e| e.to_string())
        };
        assert!(legacy_result.is_err());
        let name_result = mixed.write_named(
            if world.rank() == 0 {
                "rank-zero"
            } else {
                "other"
            },
            source.view(),
        );
        assert!(name_result.is_err());
        let close_result = if world.rank() == 0 {
            mixed.close()
        } else if world.rank() % 2 == 0 {
            mixed.write_named("mixed-close", source.view())
        } else {
            mixed.read_named("first", mixed_target.view_mut())
        };
        assert!(close_result.is_err());
        assert!(mixed_target.as_slice().iter().all(|&v| v == -9));
        assert!(mixed.write_named("after-mixed", source.view()).is_ok());
        mixed.close().unwrap();

        // Different retained handles must not cross-wire; retry on the same handle.
        let mut left = MpiFileSession::open_append(comm, &path, &options).unwrap();
        let mut right = MpiFileSession::open_append(comm, &path, &options).unwrap();
        let crosswire = if world.rank() == 0 {
            left.write_named("crosswire", source.view()).map(|_| ())
        } else {
            right.write_named("crosswire", source.view()).map(|_| ())
        };
        assert!(crosswire.is_err());
        left.write_named("same-handle-retry", source.view())
            .unwrap();
        left.close().unwrap();
        right.close().unwrap();
    }

    // Invalid names, duplicates, and type mismatches do not mutate the target/file.
    let mut checked = MpiFileSession::open_append(comm, &path, &options).unwrap();
    assert!(checked.write_named("", source.view()).is_err());
    assert!(matches!(
        checked.write_named("first", source.view()),
        Err(MpiSessionError::Named(NamedIoError::DuplicateName))
    ));
    let mut wrong = PencilArray::from_elem(
        Pencil::<2, 2>::new(topology.clone(), [4, 5], [0, 1]).unwrap(),
        ExtraShape::new([2]).unwrap(),
        -77,
    )
    .unwrap();
    let wrong_before = wrong.as_slice().to_vec();
    assert!(checked.read_named("first", wrong.view_mut()).is_err());
    assert_eq!(wrong.as_slice(), wrong_before.as_slice());
    let mut wrong_type =
        PencilArray::from_elem(source.pencil().clone(), ExtraShape::scalar(), -77.0f64).unwrap();
    assert!(checked.read_named("first", wrong_type.view_mut()).is_err());
    assert!(wrong_type.as_slice().iter().all(|&v| v == -77.0));
    let mut target = array(&topology, -77);
    assert!(checked.read_named("first", target.view_mut()).is_ok());
    assert!(target.as_slice().iter().all(|&x| x == 11));
    checked.close().unwrap();

    // A v4 session image is checked after close: container and record magic and
    // version, the unchanged 32-byte header, and both commit words.
    let wire_dir = owned_temp_dir(&world, "pencil-mpi-session-wire");
    let wire_path = wire_dir.join("v4-wire.pio");
    let mut wire_session = MpiFileSession::create(comm, &wire_path, &options).unwrap();
    let first_write = wire_session.write_named("first", source.view());
    let second_write = wire_session.write_named("second", second.view());
    let wire_close = wire_session.close();
    assert!(
        all_ranks_ok(
            &world,
            first_write.is_ok() && second_write.is_ok() && wire_close.is_ok()
        ),
        "session v4 fixture writes/close: {first_write:?} {second_write:?} {wire_close:?}"
    );
    let wire = session_root_bytes(&world, &wire_path)
        .unwrap_or_else(|error| panic!("session v4 wire observation failed: {error}"));
    let wire_word = |at: usize| u64::from_le_bytes(wire[at..at + 8].try_into().unwrap());
    assert_eq!(&wire[..8], b"PIONAM04");
    assert_eq!(wire_word(8), 4);
    assert_eq!(wire_word(16), 32);
    let mut at = 32usize;
    for name in ["first", "second"] {
        assert_eq!(&wire[at..at + 8], b"PIOREC04");
        assert_eq!(wire_word(at + 8), 4);
        let name_len = wire_word(at + 16) as usize;
        let metadata_len = wire_word(at + 24) as usize;
        let payload = wire_word(at + 32) as usize;
        let total = wire_word(at + 40) as usize;
        assert_eq!(&wire[at + 72..at + 72 + name_len], name.as_bytes());
        assert_eq!(metadata_len, 16 + 8 * 2);
        assert_eq!(payload, 4 * 5 * 4);
        assert_eq!(total, 72 + name_len + metadata_len + payload + 8);
        assert_eq!(
            &wire[at + total - 8..at + total],
            &COMMIT_WORD.to_le_bytes()
        );
        at += total;
    }
    assert_eq!(at, wire.len());

    let header_path = wire_dir.join("old-header.pio");
    let mut header_session = MpiFileSession::create(comm, &header_path, &options).unwrap();
    let header_write = header_session.write_named("first", source.view());
    let header_close = header_session.close();
    assert_all!(
        header_write.is_ok() && header_close.is_ok(),
        "session header fixture write/close: {header_write:?} {header_close:?}"
    );
    let header_image = session_root_bytes(&world, &header_path)
        .unwrap_or_else(|error| panic!("session header image observation failed: {error}"));
    let header_rejected = |opened: Result<MpiFileSession<'_>, MpiSessionError>| match opened {
        Ok(mut session) => {
            let _ = session.close();
            false
        }
        Err(MpiSessionError::Named(NamedIoError::Io(IoError::InvalidFile {
            reason: "named container header",
        }))) => true,
        Err(_) => false,
    };
    for (v, is_magic) in [
        (1u64, true),
        (2, true),
        (3, true),
        (1, false),
        (2, false),
        (3, false),
    ] {
        let mut bytes = header_image.clone();
        if is_magic {
            bytes[..8].copy_from_slice(format!("PIONAM0{v}").as_bytes());
        } else {
            bytes[8..16].copy_from_slice(&v.to_le_bytes());
        }
        root_write(&world, &header_path, &bytes);
        assert_all!(
            header_rejected(MpiFileSession::open_read(comm, &header_path, &options)),
            "old header {v}/{is_magic} open_read"
        );
        assert_all!(
            header_rejected(MpiFileSession::open_append(comm, &header_path, &options)),
            "old header {v}/{is_magic} open_append"
        );
    }

    let empty_path = wire_dir.join("empty-v4.pio");
    let mut empty_session = MpiFileSession::create(comm, &empty_path, &options).unwrap();
    let empty_cat = empty_session.catalog();
    let empty_close = empty_session.close();
    assert_all!(empty_cat.is_ok_and(|r| r.is_empty()) && empty_close.is_ok());
    let empty_header = session_root_bytes(&world, &empty_path)
        .unwrap_or_else(|error| panic!("session empty image observation failed: {error}"));
    assert_eq!(
        (
            empty_header.len(),
            &empty_header[..8],
            u64_word(&empty_header, 1)
        ),
        (32, &b"PIONAM04"[..], 4)
    );
    assert_all!(matches!(
        read_mpi_named_catalog(&empty_path, comm),
        Err(CatalogError::InvalidTail)
    ));
    let reopened_empty_ok =
        MpiFileSession::open_read(comm, &empty_path, &options).is_ok_and(|mut s| {
            let cat = s.catalog();
            let closed = s.close();
            cat.is_ok_and(|r| r.is_empty()) && closed.is_ok()
        });
    assert_all!(reopened_empty_ok);
    let mut missing_dest = array(&topology, -5);
    let missing_before = missing_dest.as_slice().to_vec();
    let missing = read_mpi_named(&empty_path, "missing", missing_dest.view_mut());
    assert_all!(
        matches!(missing, Err(NamedIoError::NotFound)) && missing_dest.as_slice() == missing_before
    );
    assert_all!(append_mpi_named(&empty_path, "after-empty", source.view()).is_ok());
    let mut after_empty = array(&topology, -6);
    let after_empty_read = read_mpi_named(&empty_path, "after-empty", after_empty.view_mut());
    assert_all!(after_empty_read.is_ok() && after_empty.as_slice().iter().all(|&v| v == 11));
    cleanup_owned_temp_dir(&world, &wire_dir);

    // A congruent context is accepted, including rank-local choices of context.
    // A differently ordered rank group is rejected without source communication.
    let congruent = MpiTopology::from_cartesian(comm).unwrap();
    let mut congruent_array = array(&congruent, -1);
    let mut view_check = MpiFileSession::open_read(comm, &path, &options).unwrap();
    if world.rank() == 0 {
        view_check.read_named("first", first.view_mut()).unwrap();
    } else {
        view_check
            .read_named("first", congruent_array.view_mut())
            .unwrap();
    }
    view_check.close().unwrap();
    if world.size() > 1 {
        let reversed = world
            .split_by_color_with_key(
                mpi::topology::Color::with_value(0),
                world.size() - world.rank(),
            )
            .unwrap();
        let other = MpiTopology::new(&reversed, [world.size() as usize, 1]).unwrap();
        let mut other_array = array(&other, -1);
        let mut reject = MpiFileSession::open_read(comm, &path, &options).unwrap();
        assert!(reject.read_named("first", other_array.view_mut()).is_err());
        reject.close().unwrap();
    }

    // Read-only recovery exposes the committed prefix, while strict catalog and
    // append reject a trailing partial record.
    world.barrier();
    if world.rank() == 0 {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"partial-tail")
            .unwrap();
    }
    world.barrier();
    let mut prefix = MpiFileSession::open_read(comm, &path, &options).unwrap();
    let mut recovered = array(&topology, -1);
    prefix.read_named("first", recovered.view_mut()).unwrap();
    assert!(prefix.catalog().is_err());
    prefix.close().unwrap();
    assert!(MpiFileSession::open_append(comm, &path, &options).is_err());

    // Run after the normal lifecycle control so an overlong-path native failure
    // cannot prevent the control case from exercising this process environment.
    let oversized_path = std::path::PathBuf::from("p".repeat(64 * 1024 + 1));
    match MpiFileSession::create(comm, &oversized_path, &options) {
        Err(error) => assert!(
            matches!(
                &error,
                MpiSessionError::Io(IoError::CollectivePrecondition {
                    phase: "session path validation"
                })
            ),
            "64 KiB session path must fail collective path preflight, got {error:?}"
        ),
        Ok(mut session) => {
            session.close().unwrap();
            panic!("64 KiB session path unexpectedly reached native create");
        }
    }

    cleanup_owned_temp_dir(&world, Path::new(&dir));
}
