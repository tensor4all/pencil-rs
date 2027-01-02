#[cfg(feature = "parallel-hdf5")]
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use mpi::collective::Root;
use mpi::raw::AsRaw;
use mpi::traits::{Communicator, CommunicatorCollectives};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};

use super::{IoError, read_mpi, write_mpi};

#[test]
#[ignore = "requires an MPI launcher and one fresh MPI process"]
fn mpi_payload_limit_precedes_allocation() {
    crate::mpi_preflight_tests::run();
}

#[test]
fn write_payload_error_maps_native_steps_and_preserves_peer_agreements() {
    use crate::mpi_io::{WriteError, WriteStep};

    #[derive(Clone, Copy, Debug)]
    enum Expected {
        Agreement,
        Incomplete(&'static str),
        Uncertain(&'static str),
    }

    let cases = [
        (
            WriteStep::PayloadView,
            Some(-71),
            Expected::Incomplete("MPI_File_set_view"),
        ),
        (WriteStep::PayloadView, None, Expected::Agreement),
        (
            WriteStep::PayloadWrite,
            Some(-71),
            Expected::Incomplete("payload write"),
        ),
        (
            WriteStep::PayloadWrite,
            None,
            Expected::Incomplete("payload write"),
        ),
        (
            WriteStep::PayloadFlush,
            Some(-71),
            Expected::Incomplete("payload flush"),
        ),
        (WriteStep::PayloadFlush, None, Expected::Agreement),
        (
            WriteStep::PayloadSize,
            None,
            Expected::Incomplete("payload size"),
        ),
        (
            WriteStep::MarkerView,
            Some(-71),
            Expected::Incomplete("commit marker view"),
        ),
        (WriteStep::MarkerView, None, Expected::Agreement),
        (
            WriteStep::MarkerWrite,
            Some(-71),
            Expected::Uncertain("commit marker write"),
        ),
        (
            WriteStep::MarkerWrite,
            None,
            Expected::Uncertain("commit marker write"),
        ),
        (
            WriteStep::MarkerFlush,
            Some(-71),
            Expected::Uncertain("commit marker flush"),
        ),
        (WriteStep::MarkerFlush, None, Expected::Agreement),
    ];

    for (step, native, expected) in cases {
        let actual = crate::mpi_io::write_payload_error(WriteError {
            step,
            agreement: IoError::CollectivePrecondition {
                phase: "write error agreement",
            },
            native,
        });
        match (expected, actual) {
            (
                Expected::Agreement,
                IoError::CollectivePrecondition {
                    phase: "write error agreement",
                },
            ) => {}
            (Expected::Incomplete(expected), IoError::WriteIncomplete { stage }) => {
                assert_eq!(stage, expected);
            }
            (Expected::Uncertain(expected), IoError::CommitUncertain { stage }) => {
                assert_eq!(stage, expected);
            }
            (expected, actual) => panic!("unexpected mapping for {expected:?}: {actual:?}"),
        }
    }
}

#[test]
fn read_payload_error_maps_native_view_and_preserves_peer_agreements() {
    use crate::mpi_io::{ReadError, ReadStep};

    for (step, native, expected) in [
        (ReadStep::View, Some(-71), Some("MPI_File_set_view")),
        (ReadStep::View, None, None),
        (ReadStep::Payload, Some(-71), None),
        (ReadStep::Payload, None, None),
    ] {
        let actual = crate::mpi_io::read_payload_error(ReadError {
            step,
            agreement: IoError::CollectivePrecondition {
                phase: "read error agreement",
            },
            native,
        });
        match (expected, actual) {
            (
                Some(operation),
                IoError::Mpi {
                    operation: got,
                    code: -71,
                },
            ) => {
                assert_eq!(got, operation);
            }
            (
                None,
                IoError::CollectivePrecondition {
                    phase: "read error agreement",
                },
            ) => {}
            (expected, actual) => panic!("unexpected mapping for {expected:?}: {actual:?}"),
        }
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn session_and_named_write_errors_keep_pre_marker_primary_and_reads_are_atomic() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<1, 1>::new(topology.clone(), [size * 2], [0]).unwrap();
    let source = PencilArray::from_elem(pencil.clone(), ExtraShape::scalar(), 11i32).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-write-error-primary");

    let is_root = world.rank() == 0;
    let create_session = |file: &str| {
        super::MpiFileSession::create(comm, directory.join(file), &super::MpiIoOptions::default())
            .unwrap()
    };
    let set_byte_reset = |step: usize| {
        crate::ffi::FAIL_BYTE_RESET.with(|f| f.set(if is_root { step } else { 0 }));
    };
    let matches_rank_io =
        |err: Option<&IoError>, root_ok: fn(&IoError) -> bool, peer_phase: &'static str| {
            err.is_some_and(|e| {
                if is_root {
                    root_ok(e)
                } else {
                    matches!(e, IoError::CollectivePrecondition { phase } if *phase == peer_phase)
                }
            })
        };
    fn named_io(r: &Result<(), NamedIoError>) -> Option<&IoError> {
        match r {
            Err(NamedIoError::Io(e)) => Some(e),
            _ => None,
        }
    }
    fn session_io(r: &Result<(), super::MpiSessionError>) -> Option<&IoError> {
        match r {
            Err(super::MpiSessionError::Io(e)) => Some(e),
            _ => None,
        }
    }
    let is_marker_view = |e: &IoError| {
        matches!(
            e,
            IoError::WriteIncomplete {
                stage: "commit marker view"
            }
        )
    };
    let is_marker_flush = |e: &IoError| {
        matches!(
            e,
            IoError::CommitUncertain {
                stage: "commit marker flush"
            }
        )
    };

    set_byte_reset(1);
    let named_result = super::write_mpi_named(
        directory.join("named-before-marker.pio"),
        "data",
        source.view(),
    );
    every_rank(&world, || {
        matches_rank_io(named_io(&named_result), is_marker_view, "named marker view")
    });

    let mut writer = create_session("session-before-marker.pio");
    set_byte_reset(1);
    let session_result = writer.write_named("data", source.view());
    every_rank(&world, || {
        matches_rank_io(
            session_io(&session_result),
            is_marker_view,
            "session byte view reset",
        )
    });
    // A failed write after the payload mutation poisons the session. Check after close: an
    // open session aborts on drop.
    let poisoned = writer.catalog();
    writer.close().unwrap();
    every_rank(&world, || {
        matches!(poisoned, Err(super::MpiSessionError::Poisoned))
    });

    let mut writer = create_session("session-header-flush.pio");
    crate::ffi::FAIL_FILE_SYNC.with(|fault| fault.set(is_root));
    let header_flush = writer.write_named("data", source.view());
    every_rank(&world, || {
        matches!(
            session_io(&header_flush),
            Some(IoError::CollectivePrecondition {
                phase: "session header flush"
            })
        )
    });
    writer.close().unwrap();

    FAIL_NEXT_MARKER_FLUSH.store(is_root, Ordering::SeqCst);
    let named_marker_flush = super::write_mpi_named(
        directory.join("named-marker-flush.pio"),
        "data",
        source.view(),
    );
    let named_fault_pending = FAIL_NEXT_MARKER_FLUSH.swap(false, Ordering::SeqCst);

    let mut writer = create_session("session-marker-flush.pio");
    FAIL_NEXT_MARKER_FLUSH.store(is_root, Ordering::SeqCst);
    let session_marker_flush = writer.write_named("data", source.view());
    let session_fault_pending = FAIL_NEXT_MARKER_FLUSH.swap(false, Ordering::SeqCst);
    writer.close().unwrap();

    assert!(
        support::all_ranks(&world, !named_fault_pending),
        "named marker-flush fault wiring is not connected"
    );
    assert!(
        support::all_ranks(&world, !session_fault_pending),
        "session marker-flush fault wiring is not connected"
    );
    every_rank(&world, || {
        matches_rank_io(
            named_io(&named_marker_flush),
            is_marker_flush,
            "named marker flush",
        )
    });
    every_rank(&world, || {
        matches_rank_io(
            session_io(&session_marker_flush),
            is_marker_flush,
            "session marker flush",
        )
    });

    let post_commit_path = directory.join("session-post-commit-cleanup.pio");
    let mut writer =
        super::MpiFileSession::create(comm, &post_commit_path, &super::MpiIoOptions::default())
            .unwrap();
    set_byte_reset(2);
    let cleanup_error = writer.write_named("data", source.view());
    writer.close().unwrap();
    every_rank(&world, || {
        matches!(
            session_io(&cleanup_error),
            Some(IoError::CommitUncertain {
                stage: "session append or operation cleanup"
            })
        )
    });
    let mut reader =
        super::MpiFileSession::open_read(comm, &post_commit_path, &super::MpiIoOptions::default())
            .unwrap();
    let mut committed =
        PencilArray::from_elem(pencil.clone(), ExtraShape::scalar(), -1i32).unwrap();
    reader.read_named("data", committed.view_mut()).unwrap();
    every_rank(&world, || committed.as_slice() == source.as_slice());
    reader.close().unwrap();

    let valid_path = directory.join("valid-session.pio");
    let mut writer =
        super::MpiFileSession::create(comm, &valid_path, &super::MpiIoOptions::default()).unwrap();
    writer.write_named("data", source.view()).unwrap();
    writer.close().unwrap();
    let mut reader =
        super::MpiFileSession::open_read(comm, &valid_path, &super::MpiIoOptions::default())
            .unwrap();
    let mut destination = PencilArray::from_elem(pencil, ExtraShape::scalar(), -777i32).unwrap();
    let before = destination.as_slice().to_vec();
    let calls_before = crate::ffi::test_payload_calls();
    set_byte_reset(2);
    let read = reader.read_named("data", destination.view_mut());
    every_rank(&world, || {
        matches!(
            session_io(&read),
            Some(IoError::CollectivePrecondition {
                phase: "session byte view reset"
            })
        )
    });
    every_rank(&world, || destination.as_slice() == before.as_slice());
    assert_eq!(
        crate::ffi::test_payload_calls()[2] - calls_before[2],
        1,
        "the injected reset failure must happen after the native payload read"
    );
    // A failed view reset poisons the session even without a mutation.
    let poisoned = reader.catalog();
    reader.close().unwrap();
    every_rank(&world, || {
        matches!(poisoned, Err(super::MpiSessionError::Poisoned))
    });

    // #164: the raw payload view sits at the option byte offset, so the
    // zero-displacement reset fault reaches MPI_File_set_view itself.
    let raw_pencil = source.pencil().clone();
    let raw_view_path = directory.join("raw-view-failure.bin");
    root_status(&world, || {
        let bytes =
            raw_pencil.global_shape().iter().product::<usize>() * std::mem::size_of::<i32>();
        std::fs::write(&raw_view_path, vec![0u8; bytes]).map_err(|error| error.to_string())
    });
    world.barrier();
    let mut raw_target = PencilArray::from_elem(raw_pencil, ExtraShape::scalar(), -1i32).unwrap();
    let raw_before = raw_target.as_slice().to_vec();
    set_byte_reset(1);
    let raw_view = super::read_mpi_raw(
        &raw_view_path,
        raw_target.view_mut(),
        super::RawReadOptions::default(),
    );
    crate::ffi::FAIL_BYTE_RESET.with(|fault| fault.set(0));
    every_rank(&world, || {
        matches_rank_io(
            raw_view.as_ref().err(),
            |e| {
                matches!(
                    e,
                    IoError::Mpi {
                        operation: "MPI_File_set_view",
                        ..
                    }
                )
            },
            "raw file view",
        ) && raw_target.as_slice() == raw_before.as_slice()
    });

    cleanup_owned_temp_dir(&world, &directory);
}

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
use support::{cleanup_owned_temp_dir, owned_temp_dir, reset_file, root_status};

use super::{CollectionIoError, NamedIoError};

// Test-only handoff for injecting a failure at the actual marker-flush site.
pub(crate) static FAIL_NEXT_MARKER_FLUSH: AtomicBool = AtomicBool::new(false);

fn every_rank<C, F>(world: &C, holds: F)
where
    C: CommunicatorCollectives,
    F: FnOnce() -> bool,
{
    assert!(
        support::all_ranks(world, holds()),
        "per-rank expectation failed"
    );
}

fn inner_io(error: &CollectionIoError) -> Option<&IoError> {
    match error {
        CollectionIoError::Io(error) => Some(error),
        CollectionIoError::Named(NamedIoError::Io(error)) => Some(error),
        _ => None,
    }
}

fn member_views(
    members: &mut [PencilArray<i32, 2, 2>],
) -> Vec<pencil_array::PencilArrayViewMut<'_, i32, 2, 2>> {
    members.iter_mut().map(|array| array.view_mut()).collect()
}

fn poison_members(members: &mut [PencilArray<i32, 2, 2>]) {
    // Distinct negative sentinels never match the non-negative fixture, so a
    // failed read that still publishes file values is detected.
    for (index, member) in members.iter_mut().enumerate() {
        member.as_mut_slice().fill(-10_000 - index as i32);
    }
}

fn snapshot(members: &[PencilArray<i32, 2, 2>]) -> Vec<Vec<i32>> {
    members
        .iter()
        .map(|array| array.as_slice().to_vec())
        .collect()
}

fn assert_members_unchanged(members: &[PencilArray<i32, 2, 2>], before: &[Vec<i32>]) {
    for (member, saved) in members.iter().zip(before) {
        assert_eq!(member.as_slice(), saved.as_slice(), "member changed");
    }
}

fn keeps_errhandler<T>(comm: crate::ffi::MPI_Comm, operation: impl FnOnce() -> T) -> T {
    let before = crate::ffi::test_comm_errhandler_token(comm).unwrap();
    let result = operation();
    assert_eq!(
        before,
        crate::ffi::test_comm_errhandler_token(comm).unwrap(),
        "communicator error handler was replaced"
    );
    result
}

#[test]
fn post_cleanup_errors_preserve_destination_and_valid_commits() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert_eq!(crate::mpi_io::collective_state(&world, true), (true, false));
    assert_eq!(
        crate::mpi_io::collective_state(&world, false),
        (false, false)
    );
    assert_eq!(
        crate::mpi_io::collective_state(&world, world.rank() == 0),
        (size == 1, size > 1)
    );
    let directory = owned_temp_dir(&world, "pencil-io-private-hook");

    let writer_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let writer_pencil = Pencil::<2, 2>::new(writer_topology, [4, 5], [0, 1]).unwrap();
    let mut source = PencilArray::from_elem(writer_pencil, ExtraShape::scalar(), -1i32).unwrap();
    {
        let mut view = source.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for x in 0..ranges[0].len() {
            for y in 0..ranges[1].len() {
                *view.get_local_mut(&[], [x, y]).unwrap() =
                    (100 * (ranges[0].start + x) + ranges[1].start + y) as i32;
            }
        }
    }

    if std::env::var_os("PENCIL_MPI_SESSION_CLEANUP_CHILD").is_some() {
        crate::named_mpi::session::test_native_cleanup_child(&directory, &source);
    }

    // The named record header of the 4x5 `i32` view at offset 32: its payload word is 20 * 4
    // bytes and its end is the header, the payload and the 8-byte commit marker.
    let (head, end) = crate::named_mpi::record(&world, "field", &source.view(), 32, "record")
        .expect("named record header");
    let payload = u64::from_le_bytes(head[32..40].try_into().unwrap());
    assert_eq!((payload, end), (80, 32 + head.len() + 80 + 8));

    // pack_view emits the local logical column-major payload of permuted storage: logical
    // [x, y, e] = [2, 3, 2] kept in memory order [y, x, e] (axes [1, 0]).
    {
        let topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
        let axes = pencil_array::AxisPermutation::new([1, 0]).unwrap();
        let pencil = Pencil::<2, 2>::new_permuted(topology, [2 * size, 3], [0, 1], axes).unwrap();
        let mut array =
            PencilArray::from_elem(pencil, ExtraShape::new([2]).unwrap(), 0i32).unwrap();
        let tag = |x: usize, y: usize, e: usize| (100 * e + 10 * y + x) as i32;
        let mut view = array.view_mut();
        for (e, x, y) in
            (0..2).flat_map(|e| (0..2).flat_map(move |x| (0..3).map(move |y| (e, x, y))))
        {
            *view.get_local_mut(&[e], [x, y]).unwrap() = tag(x, y, e);
        }
        let expected: Vec<u8> = (0..2)
            .flat_map(|e| (0..3).flat_map(move |y| (0..2).map(move |x| tag(x, y, e))))
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(crate::format::pack_view(&array.view()).unwrap(), expected);

        // The same layout with `i64` values whose eight bytes all differ.
        let wide = |x: usize, y: usize, e: usize| -((tag(x, y, e) as i64) << 40 | 0x0102_0304);
        let mut array = PencilArray::from_elem(
            std::sync::Arc::clone(array.pencil()),
            ExtraShape::new([2]).unwrap(),
            0i64,
        )
        .unwrap();
        let mut view = array.view_mut();
        for (e, x, y) in
            (0..2).flat_map(|e| (0..2).flat_map(move |x| (0..3).map(move |y| (e, x, y))))
        {
            *view.get_local_mut(&[e], [x, y]).unwrap() = wide(x, y, e);
        }
        let expected: Vec<u8> = (0..2)
            .flat_map(|e| (0..3).flat_map(move |y| (0..2).map(move |x| wide(x, y, e))))
            .flat_map(i64::to_le_bytes)
            .collect();
        assert_eq!(crate::format::pack_view(&array.view()).unwrap(), expected);
    }

    // #193: a zero extent anywhere makes the element count zero first, so
    // both an overflowing prefix before the zero and a leading zero decode as
    // an empty payload. A zero-less shape keeps the checked overflow
    // rejection; `[usize::MAX, 2]` is a genuine overflow that cannot be an
    // `ExtraShape`, so check the shared count directly.
    for dims in [[usize::MAX, 2, 0], [0, usize::MAX, 2]] {
        let mut empty = PencilArray::from_elem(
            std::sync::Arc::clone(source.pencil()),
            ExtraShape::new(dims).unwrap(),
            0i32,
        )
        .unwrap();
        if dims[0] == usize::MAX {
            // `record` checks the end offset before the wire-order prefix, so a record failing
            // both reports `record`.
            let near_end = usize::try_from(i64::MAX).unwrap_or(usize::MAX) - 2;
            for (offset, limit) in [(32, "global element count"), (near_end, "record")] {
                assert!(matches!(
                    crate::named_mpi::record(&world, "field", &empty.view(), offset, "record"),
                    Err(NamedIoError::Io(IoError::SizeLimit { what })) if what == limit
                ));
            }
        }
        let mut view = empty.view_mut();
        let plan = crate::format::prepare_physical_decode(&view, &[]).unwrap();
        plan.decode_into(&[], view.as_mut_slice());
        assert!(view.is_empty());
    }
    assert!(matches!(
        crate::format::element_count(&[usize::MAX, 2]),
        Err(IoError::SizeLimit {
            what: "element count"
        })
    ));
    crate::chunked::tests::cleanup_and_native_contracts(&world);
    let valid_path = directory.join("valid.pio");
    let reader_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let reader_pencil = Pencil::<2, 2>::new(reader_topology, [4, 5], [0, 1]).unwrap();
    let mut destination =
        PencilArray::from_elem(reader_pencil, ExtraShape::scalar(), -777i32).unwrap();
    let source_comm = source.pencil().topology().communicator().as_raw();
    let dest_comm = destination.pencil().topology().communicator().as_raw();
    macro_rules! check_post_cleanup_and_uncertain {
        ($valid:expr, $uncertain:expr, $write:expr, $read_fail:expr, $read:expr, $write_uncertain:expr, $label:literal) => {{
            reset_file(&world, &$valid);
            keeps_errhandler(source_comm, || $write(&$valid, source.view()).unwrap());
            world.barrier();
            let before = destination.as_slice().to_vec();
            let error = keeps_errhandler(dest_comm, || {
                $read_fail(&$valid, destination.view_mut()).expect_err(concat!(
                    "synthetic ",
                    $label,
                    " post-cleanup read failure"
                ))
            });
            if world.rank() == 0 {
                assert!(matches!(
                    error,
                    IoError::Native {
                        operation: "test post-cleanup result",
                        code: -1
                    }
                ));
            } else {
                assert!(matches!(
                    error,
                    IoError::CollectivePrecondition {
                        phase: "post-cleanup result"
                    }
                ));
            }
            assert_eq!(destination.as_slice(), before.as_slice());
            world.barrier();
            keeps_errhandler(dest_comm, || {
                $read(&$valid, destination.view_mut()).unwrap()
            });
            assert_i32_values(&destination);
            world.barrier();

            reset_file(&world, &$uncertain);
            let error = keeps_errhandler(source_comm, || {
                $write_uncertain(&$uncertain, source.view()).expect_err(concat!(
                    "synthetic ",
                    $label,
                    " post-marker uncertainty"
                ))
            });
            every_rank(&world, || {
                if world.rank() == 0 {
                    matches!(
                        &error,
                        IoError::CommitUncertain {
                            stage: "test post-marker cleanup result"
                        }
                    )
                } else {
                    matches!(
                        &error,
                        IoError::CollectivePrecondition {
                            phase: "post-cleanup result"
                        }
                    )
                }
            });
            world.barrier();
            keeps_errhandler(dest_comm, || {
                $read(&$uncertain, destination.view_mut()).unwrap()
            });
            assert_i32_values(&destination);
            world.barrier();
        }};
    }

    check_post_cleanup_and_uncertain!(
        valid_path,
        directory.join("uncertain.pio"),
        write_mpi,
        crate::mpi_io::read_mpi_with_post_cleanup_failure,
        read_mpi,
        crate::mpi_io::write_mpi_with_postmarker_uncertainty,
        "MPI"
    );

    // A native flush error is local; peers keep the agreement failure.
    let failed_flush = directory.join("failed-flush.pio");
    crate::ffi::FAIL_FILE_SYNC.with(|f| f.set(world.rank() == 0));
    let error = write_mpi(&failed_flush, source.view()).expect_err("injected header flush");
    assert!(
        matches!(
            (&error, world.rank() == 0),
            (
                IoError::WriteIncomplete {
                    stage: "header flush"
                },
                true
            ) | (
                IoError::CollectivePrecondition {
                    phase: "MPI-IO header flush"
                },
                false
            )
        ),
        "{error:?}"
    );
    let before_flush_read = destination.as_slice().to_vec();
    assert!(matches!(
        read_mpi(&failed_flush, destination.view_mut()),
        Err(IoError::IncompleteFile)
    ));
    assert_eq!(destination.as_slice(), before_flush_read);
    world.barrier();

    #[cfg(feature = "parallel-hdf5")]
    {
        use super::{read_hdf5, write_hdf5};

        crate::hdf5_io::test_session_native_contracts(
            &directory.join("session-native.h5"),
            &source,
            &mut destination,
        );
        check_post_cleanup_and_uncertain!(
            directory.join("valid.h5"),
            directory.join("uncertain.h5"),
            write_hdf5,
            crate::hdf5_io::read_hdf5_with_post_cleanup_failure,
            read_hdf5,
            crate::hdf5_io::write_hdf5_with_postmarker_uncertainty,
            "HDF5"
        );
    }

    let check_named_uncertain =
        |destination: &mut PencilArray<i32, 2, 2>,
         path: &std::path::Path,
         write_ok: bool,
         read_fail: &mut dyn FnMut(&mut PencilArray<i32, 2, 2>),
         read_ok: &mut dyn FnMut(&mut PencilArray<i32, 2, 2>)| {
            assert!(write_ok);
            let before = destination.as_slice().to_vec();
            keeps_errhandler(dest_comm, || read_fail(destination));
            assert_eq!(destination.as_slice(), before);
            read_ok(destination);
            assert_i32_values(destination);
            let _ = path;
        };

    #[cfg(feature = "parallel-hdf5")]
    {
        let named_path = directory.join("named-uncertain.h5");
        reset_file(&world, &named_path);
        let result = crate::hdf5_io::write_named(&named_path, "A/温度", source.view(), true);
        check_named_uncertain(
            &mut destination,
            &named_path,
            result.is_err(),
            &mut |dst| {
                crate::hdf5_io::read_named(&named_path, "A/温度", dst.view_mut(), true)
                    .expect_err("named HDF5 post-cleanup failure");
            },
            &mut |dst| super::read_hdf5_named(&named_path, "A/温度", dst.view_mut()).unwrap(),
        );
    }

    let named_path = directory.join("named-uncertain.pio");
    reset_file(&world, &named_path);
    let named_error = crate::named_mpi::write_named(
        &named_path,
        "A/温度",
        source.view(),
        false,
        true,
        None,
        false,
    )
    .expect_err("named post-marker uncertainty");
    check_named_uncertain(
        &mut destination,
        &named_path,
        matches!(
            named_error,
            super::NamedIoError::Io(IoError::CommitUncertain { .. })
        ),
        &mut |dst| {
            crate::named_mpi::read_named(&named_path, "A/温度", dst.view_mut(), true, None)
                .expect_err("named post-cleanup failure");
        },
        &mut |dst| super::read_mpi_named(&named_path, "A/温度", dst.view_mut()).unwrap(),
    );

    // Verify actual native dispatch, not merely option descriptors or numerics.
    let assert_payload_delta =
        |destination: &mut PencilArray<i32, 2, 2>,
         slots: &[usize],
         expected: &[usize],
         op: &mut dyn FnMut(&mut PencilArray<i32, 2, 2>)| {
            let counts = crate::ffi::test_payload_calls();
            op(destination);
            let after = crate::ffi::test_payload_calls();
            let deltas: Vec<_> = slots.iter().map(|&i| after[i] - counts[i]).collect();
            assert_eq!(deltas, expected);
            assert_i32_values(destination);
        };
    let controls = super::MpiIoOptions::default()
        .mode(super::MpiIoMode::Independent)
        .hint("cb_buffer_size", "2097152");
    let independent = directory.join("native-independent.pio");
    assert_payload_delta(&mut destination, &[0, 1, 2, 3], &[0, 1, 0, 1], &mut |dst| {
        super::write_mpi_with_options(&independent, source.view(), &controls).unwrap();
        super::read_mpi_with_options(&independent, dst.view_mut(), &controls).unwrap();
        assert_eq!(&crate::ffi::test_info_arguments()[..2], &[2097152, 2097152]);
    });
    let named = directory.join("native-independent-named.pio");
    assert_payload_delta(&mut destination, &[0, 1, 2, 3], &[0, 2, 0, 1], &mut |dst| {
        super::write_mpi_named_with_options(&named, "first", source.view(), &controls).unwrap();
        super::append_mpi_named_with_options(&named, "second", source.view(), &controls).unwrap();
        super::read_mpi_named_with_options(&named, "second", dst.view_mut(), &controls).unwrap();
    });
    let mut offset = 0u64;
    if world.rank() == 0 {
        let bytes = std::fs::read(&independent).unwrap();
        offset = u64::from_le_bytes(bytes[64..72].try_into().unwrap());
    }
    world.process_at_rank(0).broadcast_into(&mut offset);
    let raw_controls = super::RawReadOptions::default()
        .mode(super::MpiIoMode::Independent)
        .byte_offset(offset)
        .byte_order(super::RawByteOrder::Little);
    assert_payload_delta(&mut destination, &[2, 3], &[0, 2], &mut |dst| {
        dst.as_mut_slice().fill(-999);
        let raw_before = dst.as_slice().to_vec();
        crate::raw::read_raw_with_post_cleanup_failure(
            &independent,
            dst.view_mut(),
            raw_controls.clone(),
        )
        .expect_err("raw cleanup fault");
        assert_eq!(dst.as_slice(), raw_before);
        super::read_mpi_raw(&independent, dst.view_mut(), raw_controls.clone()).unwrap();
    });
    #[cfg(feature = "parallel-hdf5")]
    {
        let path = directory.join("native-independent.h5");
        assert_payload_delta(&mut destination, &[4, 5], &[0, 2], &mut |dst| {
            super::write_hdf5_with_options(
                &path,
                source.view(),
                &super::Hdf5WriteOptions::default()
                    .mode(super::MpiIoMode::Independent)
                    .hint("cb_buffer_size", "2097152"),
            )
            .unwrap();
            super::read_hdf5_with_options(
                &path,
                dst.view_mut(),
                &super::Hdf5ReadOptions::default()
                    .mode(super::MpiIoMode::Independent)
                    .hint("cb_buffer_size", "2097152"),
            )
            .unwrap();
            assert_eq!(crate::ffi::test_info_arguments()[2], 2097152);
        });
        let named = directory.join("native-independent-named.h5");
        let write = super::Hdf5WriteOptions::default().mode(super::MpiIoMode::Independent);
        let read = super::Hdf5ReadOptions::default().mode(super::MpiIoMode::Independent);
        assert_payload_delta(&mut destination, &[4, 5], &[0, 3], &mut |dst| {
            super::write_hdf5_named_with_options(&named, "first", source.view(), &write).unwrap();
            super::append_hdf5_named_with_options(&named, "second", source.view(), &write).unwrap();
            super::read_hdf5_named_with_options(&named, "second", dst.view_mut(), &read).unwrap();
        });
    }
    // Every member is staged before any native read or destination copy.
    let comm = source.pencil().topology().communicator();
    let collection = directory.join("staging-collection.pio");
    let options = super::MpiIoOptions::default();
    super::write_mpi_named_collection(
        &collection,
        "members",
        comm,
        &[source.view(), source.view()],
        &options,
    )
    .unwrap();
    let mut members: Vec<_> = (0..2)
        .map(|_| {
            PencilArray::from_elem(source.pencil().clone(), ExtraShape::scalar(), -900i32).unwrap()
        })
        .collect();
    for index in 0..members.len() {
        poison_members(&mut members);
        let before = snapshot(&members);
        let calls = crate::ffi::test_payload_calls();
        crate::collections::STAGING_FAILURE.with(|f| f.set((world.rank() == 0).then_some(index)));
        let result = super::read_mpi_named_collection(
            &collection,
            "members",
            comm,
            &mut member_views(&mut members),
            &options,
        );
        crate::collections::STAGING_FAILURE.with(|f| f.set(None));
        assert!(result.is_err());
        assert_eq!(calls, crate::ffi::test_payload_calls());
        assert_members_unchanged(&members, &before);
    }

    // Collection controls are agreed after staging; the legacy MPI
    // collection entry points still check their named-name precondition
    // first.
    let assert_staging_rejected = |expected_calls: usize, op: &mut dyn FnMut() -> bool| {
        crate::collections::STAGING_CALLS.with(|c| c.set(0));
        assert!(op());
        assert_eq!(
            crate::collections::STAGING_CALLS.with(std::cell::Cell::get),
            expected_calls
        );
    };
    let mut bad_hint = super::MpiIoOptions::default();
    if world.rank() == 0 {
        bad_hint = bad_hint.hint("", "bad");
    }
    assert_staging_rejected(1, &mut || {
        super::write_mpi_collection_with_options(
            directory.join("bad-hint-collection.pio"),
            comm,
            &[source.view(), source.view()],
            &bad_hint,
        )
        .is_err()
    });

    let option_collection = directory.join("option-collection.pio");
    super::write_mpi_collection_with_options(
        &option_collection,
        comm,
        &[source.view(), source.view()],
        &options,
    )
    .unwrap();
    let bad_read_hint = if world.rank() == 0 {
        super::MpiIoOptions::default().hint("", "bad")
    } else {
        super::MpiIoOptions::default()
    };
    assert_staging_rejected(1, &mut || {
        super::read_mpi_collection_with_options(
            &option_collection,
            comm,
            &mut member_views(&mut members),
            &bad_read_hint,
        )
        .is_err()
    });

    let bad_name = if size == 1 {
        ""
    } else if world.rank() == 0 {
        "missing"
    } else {
        "members"
    };
    crate::collections::STAGING_FAILURE.with(|f| f.set(Some(0)));
    assert_staging_rejected(0, &mut || {
        super::read_mpi_named_collection(
            &collection,
            bad_name,
            comm,
            &mut member_views(&mut members),
            &options,
        )
        .is_err()
    });
    crate::collections::STAGING_FAILURE.with(|f| f.set(None));

    if size > 1 {
        for (file, opts) in [
            (
                "mixed-mode-collection.pio",
                super::MpiIoOptions::default().mode(if world.rank() == 0 {
                    super::MpiIoMode::Independent
                } else {
                    super::MpiIoMode::Collective
                }),
            ),
            (
                "mixed-hints-collection.pio",
                super::MpiIoOptions::default()
                    .hint("cb_buffer_size", if world.rank() == 0 { "1" } else { "2" }),
            ),
        ] {
            assert_staging_rejected(1, &mut || {
                super::write_mpi_collection_with_options(
                    directory.join(file),
                    comm,
                    &[source.view(), source.view()],
                    &opts,
                )
                .is_err()
            });
        }
    }

    #[cfg(feature = "parallel-hdf5")]
    {
        let mut bad_hdf_hint = super::Hdf5WriteOptions::default();
        if world.rank() == 0 {
            bad_hdf_hint = bad_hdf_hint.hint("", "bad");
        }
        assert_staging_rejected(1, &mut || {
            super::write_hdf5_collection_with_options(
                directory.join("bad-hdf-hint-collection.h5"),
                comm,
                &[source.view(), source.view()],
                &bad_hdf_hint,
            )
            .is_err()
        });
    }

    super::read_mpi_named_collection(
        &collection,
        "members",
        comm,
        &mut member_views(&mut members),
        &options,
    )
    .unwrap();

    // Collection reads reserve one combined byte payload, read it once, and
    // publish only after native cleanup. Every injected failure must leave
    // all members unchanged, and the following read must recover.
    let plain_collection = directory.join("plain-collection.pio");
    super::write_mpi_collection(&plain_collection, comm, &[source.view(), source.view()]).unwrap();
    #[cfg(feature = "parallel-hdf5")]
    let hdf5_collections = {
        let plain = directory.join("plain-collection.h5");
        let options_path = directory.join("option-collection.h5");
        let named = directory.join("named-collection.h5");
        let write = super::Hdf5WriteOptions::default();
        super::write_hdf5_collection(&plain, comm, &[source.view(), source.view()]).unwrap();
        super::write_hdf5_collection_with_options(
            &options_path,
            comm,
            &[source.view(), source.view()],
            &write,
        )
        .unwrap();
        super::write_hdf5_named_collection(
            &named,
            "members",
            comm,
            &[source.view(), source.view()],
            &write,
        )
        .unwrap();
        (plain, options_path, named)
    };

    macro_rules! collection_failures {
        ($label:literal, $read:expr) => {{
            poison_members(&mut members);
            let before = snapshot(&members);

            crate::collections::STAGING_ALLOCATION_FAILURE.with(|f| f.set(world.rank() == 0));
            let calls = crate::ffi::test_payload_calls();
            let error = $read().expect_err(concat!($label, ": staging allocation failure"));
            crate::collections::STAGING_ALLOCATION_FAILURE.with(|f| f.set(false));
            let expected = if world.rank() == 0 {
                matches!(inner_io(&error), Some(IoError::AllocationFailed { .. }))
            } else {
                matches!(
                    inner_io(&error),
                    Some(IoError::CollectivePrecondition {
                        phase: "collection staging allocation"
                    })
                )
            };
            every_rank(&world, || expected);
            assert_eq!(
                calls,
                crate::ffi::test_payload_calls(),
                concat!($label, ": staging failure must precede the payload read")
            );
            assert_members_unchanged(&members, &before);

            crate::format::PLAN_FAILURE.with(|f| f.set(world.rank() == 0));
            let calls = crate::ffi::test_payload_calls();
            let error = $read().expect_err(concat!($label, ": plan preparation failure"));
            crate::format::PLAN_FAILURE.with(|f| f.set(false));
            // Named readers report the collective staging agreement even on
            // the failing rank, so only the local allocation is required there.
            let expected = if world.rank() == 0 {
                matches!(
                    inner_io(&error),
                    Some(
                        IoError::AllocationFailed { requested: 8 }
                            | IoError::CollectivePrecondition { .. }
                    )
                )
            } else {
                matches!(
                    inner_io(&error),
                    Some(IoError::CollectivePrecondition { .. })
                )
            };
            every_rank(&world, || expected);
            assert_ne!(
                calls,
                crate::ffi::test_payload_calls(),
                concat!($label, ": plan failure must follow the payload read")
            );
            assert_members_unchanged(&members, &before);

            crate::mpi_io::POST_CLEANUP_FAILURE.with(|f| f.set(world.rank() == 0));
            let error = $read().expect_err(concat!($label, ": post-cleanup failure"));
            crate::mpi_io::POST_CLEANUP_FAILURE.with(|f| f.set(false));
            let expected = if world.rank() == 0 {
                matches!(
                    inner_io(&error),
                    Some(IoError::Native {
                        operation: "test post-cleanup result" | "named post-cleanup result",
                        code: -1
                    })
                )
            } else {
                matches!(
                    inner_io(&error),
                    Some(IoError::CollectivePrecondition {
                        phase: "post-cleanup result"
                    })
                )
            };
            every_rank(&world, || expected);
            assert_members_unchanged(&members, &before);

            $read().expect(concat!($label, ": recovery read"));
            assert_i32_values(&members[0]);
            assert_i32_values(&members[1]);
            world.barrier();
        }};
    }

    collection_failures!("read_mpi_collection", || super::read_mpi_collection(
        &plain_collection,
        comm,
        &mut member_views(&mut members)
    ));
    collection_failures!("read_mpi_collection_with_options", || {
        super::read_mpi_collection_with_options(
            &option_collection,
            comm,
            &mut member_views(&mut members),
            &options,
        )
    });
    collection_failures!("read_mpi_named_collection", || {
        super::read_mpi_named_collection(
            &collection,
            "members",
            comm,
            &mut member_views(&mut members),
            &options,
        )
    });

    // Native collection controls reach the payload read, not just the
    // post-staging agreement.
    let assert_collection_dispatch =
        |members: &mut [PencilArray<i32, 2, 2>],
         pair: (usize, usize),
         info_slot: usize,
         label: &str,
         op: &mut dyn FnMut(&mut [PencilArray<i32, 2, 2>])| {
            let counts = crate::ffi::test_payload_calls();
            op(members);
            let after = crate::ffi::test_payload_calls();
            assert_eq!(
                [
                    after[pair.0] - counts[pair.0],
                    after[pair.1] - counts[pair.1]
                ],
                [0, 1],
                "{label}"
            );
            assert_eq!(crate::ffi::test_info_arguments()[info_slot], 3145728);
            assert_i32_values(&members[0]);
            assert_i32_values(&members[1]);
        };
    let native_collection_options = super::MpiIoOptions::default()
        .mode(super::MpiIoMode::Independent)
        .hint("cb_buffer_size", "3145728");
    assert_collection_dispatch(
        &mut members,
        (2, 3),
        1,
        "collection options read dispatch",
        &mut |m| {
            super::read_mpi_collection_with_options(
                &option_collection,
                comm,
                &mut member_views(m),
                &native_collection_options,
            )
            .unwrap()
        },
    );
    assert_collection_dispatch(
        &mut members,
        (2, 3),
        1,
        "named collection options read dispatch",
        &mut |m| {
            super::read_mpi_named_collection(
                &collection,
                "members",
                comm,
                &mut member_views(m),
                &native_collection_options,
            )
            .unwrap()
        },
    );
    world.barrier();

    #[cfg(feature = "parallel-hdf5")]
    {
        let (plain, options_path, named) = &hdf5_collections;
        let read = super::Hdf5ReadOptions::default();
        collection_failures!("read_hdf5_collection", || super::read_hdf5_collection(
            plain,
            comm,
            &mut member_views(&mut members)
        ));
        collection_failures!("read_hdf5_collection_with_options", || {
            super::read_hdf5_collection_with_options(
                options_path,
                comm,
                &mut member_views(&mut members),
                &read,
            )
        });
        collection_failures!("read_hdf5_named_collection", || {
            super::read_hdf5_named_collection(
                named,
                "members",
                comm,
                &mut member_views(&mut members),
                &read,
            )
        });

        let native_hdf5_read = super::Hdf5ReadOptions::default()
            .mode(super::MpiIoMode::Independent)
            .hint("cb_buffer_size", "3145728");
        assert_collection_dispatch(
            &mut members,
            (4, 5),
            2,
            "HDF5 collection options read dispatch",
            &mut |m| {
                super::read_hdf5_collection_with_options(
                    options_path,
                    comm,
                    &mut member_views(m),
                    &native_hdf5_read,
                )
                .unwrap()
            },
        );
        assert_collection_dispatch(
            &mut members,
            (4, 5),
            2,
            "named HDF5 collection options read dispatch",
            &mut |m| {
                super::read_hdf5_named_collection(
                    named,
                    "members",
                    comm,
                    &mut member_views(m),
                    &native_hdf5_read,
                )
                .unwrap()
            },
        );
        world.barrier();
    }

    // Collection preparation validates every member and the staging length
    // before commit. #193 makes a zero extent empty before an overflowing
    // nonzero prefix, while a zero-less overflow still fails with SizeLimit.
    {
        let extra = ExtraShape::new([2]).unwrap();
        let mut members: Vec<_> = (0..2)
            .map(|_| {
                PencilArray::from_elem(destination.pencil().clone(), extra.clone(), -41i32).unwrap()
            })
            .collect();
        let count = members.len();
        let len = members[0].len() * count;
        let mut views = member_views(&mut members);
        {
            let target =
                crate::format::ReadTarget::collection(&mut views, vec![count, 2], len, Vec::new());
            let wrong = vec![0u8; len * std::mem::size_of::<i32>() + 1];
            assert!(matches!(
                target.prepare(&wrong),
                Err(IoError::InvalidFile {
                    reason: "local staging length"
                })
            ));
        }
        drop(views);
        assert!(
            members
                .iter()
                .all(|member| member.as_slice().iter().all(|&value| value == -41))
        );

        let zero_first =
            ExtraShape::new([i32::MAX as usize, i32::MAX as usize, i32::MAX as usize, 0]).unwrap();
        let mut empty: Vec<_> = (0..2)
            .map(|_| {
                PencilArray::from_elem(destination.pencil().clone(), zero_first.clone(), -42i32)
                    .unwrap()
            })
            .collect();
        let empty_count = empty.len();
        let mut empty_views = member_views(&mut empty);
        let target = crate::format::ReadTarget::collection(
            &mut empty_views,
            vec![
                i32::MAX as usize,
                i32::MAX as usize,
                i32::MAX as usize,
                0,
                empty_count,
            ],
            0,
            Vec::new(),
        );
        assert!(
            target.prepare(&[]).is_ok(),
            "a zero extent must make the collection payload empty before overflow"
        );
        drop(target);
        drop(empty_views);
        assert!(empty.iter().all(|member| member.is_empty()));

        // Without a zero extent the overflowing prefix is still rejected before
        // commit, and a destination with storage keeps its values. The dense
        // layout gives every rank a nonzero local spatial extent, so the check
        // does not depend on the process count. The overflowing shape cannot be
        // an `ExtraShape`, so the combined wire shape carries it instead.
        let dense_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
        let dense_pencil = Pencil::<2, 2>::new(dense_topology, [size, 5], [0, 1]).unwrap();
        let member_extra = ExtraShape::new([2]).unwrap();
        let mut protected: Vec<_> = (0..2)
            .map(|_| {
                PencilArray::from_elem(dense_pencil.clone(), member_extra.clone(), -43i32).unwrap()
            })
            .collect();
        let before = snapshot(&protected);
        let protected_count = protected.len();
        let protected_len = protected[0].len() * protected_count;
        let mut protected_views = member_views(&mut protected);
        let target = crate::format::ReadTarget::collection(
            &mut protected_views,
            vec![
                i32::MAX as usize,
                i32::MAX as usize,
                i32::MAX as usize,
                5,
                protected_count,
            ],
            protected_len,
            Vec::new(),
        );
        assert!(matches!(
            target.prepare(&[]),
            Err(IoError::SizeLimit {
                what: "element count"
            })
        ));
        drop(target);
        drop(protected_views);
        assert_members_unchanged(&protected, &before);
    }

    let calls = crate::ffi::test_payload_calls();
    assert_eq!(
        super::read_mpi_named_catalog(&collection, comm).unwrap()[0].extra_shape(),
        &[2]
    );
    super::read_mpi_catalog(&valid_path, comm).unwrap();
    assert_eq!(calls, crate::ffi::test_payload_calls());
    #[cfg(feature = "parallel-hdf5")]
    {
        for shuffle in [false, true] {
            for capabilities in [0, 1, 2] {
                let path = directory.join(format!("unsupported-{shuffle}-{capabilities}.h5"));
                let options = super::Hdf5WriteOptions::default().chunks([1, 1]);
                let options = if shuffle {
                    options.shuffle(true)
                } else {
                    options.deflate(0)
                };
                let duplicates = crate::ffi::DUPLICATE_CALLS.with(std::cell::Cell::get);
                crate::ffi::FILTER_CAPABILITIES
                    .with(|f| f.set((world.rank() == 0).then_some(capabilities)));
                let result = super::write_hdf5_with_options(&path, source.view(), &options);
                crate::ffi::FILTER_CAPABILITIES.with(|f| f.set(None));
                assert!(result.is_err());
                assert_eq!(
                    duplicates,
                    crate::ffi::DUPLICATE_CALLS.with(std::cell::Cell::get)
                );
                assert!(!path.exists());
            }
        }
        let path = directory.join("catalog-filtered.h5");
        super::write_hdf5_with_options(
            &path,
            source.view(),
            &super::Hdf5WriteOptions::default().chunks([1, 1]).deflate(0),
        )
        .unwrap();
        let calls = crate::ffi::test_payload_calls();
        super::read_hdf5_catalog(&path, comm).unwrap();
        assert_eq!(calls, crate::ffi::test_payload_calls());
    }
    // Catalog inspection must reject links and wrong object kinds on every
    // rank without dispatching any payload operation, then recover on valid files.
    #[cfg(feature = "parallel-hdf5")]
    {
        let legacy_target = directory.join("catalog-proof-legacy.h5");
        let named_target = directory.join("catalog-proof-named.h5");
        reset_file(&world, &legacy_target);
        reset_file(&world, &named_target);
        super::write_hdf5(&legacy_target, source.view()).unwrap();
        super::write_hdf5_named(&named_target, "data", source.view()).unwrap();
        world.barrier();
        for named_ns in [false, true] {
            let (ns, target_group, target_dataset, target_file) =
                hdf5_fixtures::hostile_link_target(named_ns, &legacy_target, &named_target);
            let leaf = if named_ns { "64617461" } else { "data" };
            for kind in [
                "soft-root",
                "external-root",
                "soft-leaf",
                "external-leaf",
                "wrong-object-group",
            ] {
                let path = directory.join(format!("catalog-proof-{ns}-{kind}.h5"));
                if named_ns {
                    super::write_hdf5(&path, source.view()).unwrap();
                } else {
                    super::write_hdf5_named(&path, "data", source.view()).unwrap();
                }
                hdf5_fixtures::with_h5_rw(&world, &path, |file| {
                    hdf5_fixtures::install_hostile_link(
                        file,
                        ns,
                        leaf,
                        target_file,
                        target_group,
                        target_dataset,
                        kind,
                    )
                });
                let before = crate::ffi::test_payload_calls();
                let result = super::read_hdf5_catalog(&path, comm);
                let after = crate::ffi::test_payload_calls();
                assert!(
                    support::all_ranks(&world, result.is_err() && before == after),
                    "{ns}/{kind} was accepted or read payload on some rank"
                );
                world.barrier();
            }
        }
        assert_eq!(
            super::read_hdf5_catalog(&legacy_target, comm)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            super::read_hdf5_catalog(&named_target, comm).unwrap().len(),
            1
        );
    }
    crate::named_mpi::session::test_retained_native_handles(&directory, &source, &mut destination);
    if world.rank() == 0 {
        println!("IO3_PRIVATE_CHECKS_OK");
    }
    cleanup_owned_temp_dir(&world, &directory);
}

fn assert_i32_values(array: &PencilArray<i32, 2, 2>) {
    let view = array.view();
    let ranges = view.pencil().local_ranges().clone();
    for x in 0..ranges[0].len() {
        for y in 0..ranges[1].len() {
            assert_eq!(
                view.get_local(&[], [x, y]),
                Some(&((100 * (ranges[0].start + x) + ranges[1].start + y) as i32))
            );
        }
    }
}

#[test]
fn ensure_complete_tail_accepts_only_a_tail_at_the_file_size() {
    use crate::named_mpi::ensure_complete_tail;
    assert!(matches!(ensure_complete_tail(40, 40), Ok(40)));
    assert!(matches!(
        ensure_complete_tail(32, 40),
        Err(NamedIoError::InvalidTail)
    ));
}

/// Names that are well-formed UTF-8 at each sequence length and boundary, up to 1024 bytes.
fn utf8_boundary_names() -> Vec<String> {
    let mut names: Vec<String> = [
        "a",
        "\u{7f}",
        "\u{80}",
        "\u{7ff}",
        "\u{800}",
        "\u{d7ff}",
        "\u{e000}",
        "\u{ffff}",
        "\u{10000}",
        "\u{10ffff}",
        "日本",
        "é/𝄞",
    ]
    .map(String::from)
    .into();
    names.push("é".repeat(512));
    names
}

/// `mpi_protocol_kernel::valid_utf8` decides as `str::from_utf8` on every sequence of up to three
/// bytes, on four-byte sequences around each boundary and on pseudo-random sequences.
#[test]
fn valid_utf8_agrees_with_std() {
    use crate::mpi_protocol_kernel::valid_utf8;

    let agree = |bytes: &[u8]| {
        assert_eq!(
            valid_utf8(bytes),
            std::str::from_utf8(bytes).is_ok(),
            "{bytes:x?}"
        );
    };
    agree(&[]);
    for x in 0..=0xff_ffffu32 {
        let [a, b, c, _] = x.to_le_bytes();
        agree(&[a]);
        agree(&[a, b]);
        agree(&[a, b, c]);
    }
    let edges = [0x00, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xff];
    for lead in 0xf0..=0xffu8 {
        for second in 0..=0xffu8 {
            for third in edges {
                for fourth in edges {
                    agree(&[lead, second, third, fourth]);
                }
            }
        }
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..1_000_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bytes = state.to_le_bytes();
        let len = 4 + (bytes[0] & 3) as usize;
        // Bias the bytes toward lead and continuation bytes.
        let mut seq = [0u8; 8];
        for (i, byte) in seq.iter_mut().enumerate().take(len) {
            *byte = bytes[(i + 1) % 8] | if i == 0 { 0xc0 } else { 0x80 };
        }
        agree(&seq[..len]);
    }
}

/// Raw record names that are not accepted: overlong forms, surrogates, scalars above U+10FFFF,
/// stray continuation bytes and truncated sequences are not UTF-8; an empty name, a NUL and 1025
/// bytes break the structure rule.
fn invalid_record_names() -> Vec<Vec<u8>> {
    let mut names: Vec<Vec<u8>> = [
        &[0xff][..],
        &[0xc0, 0x80],
        &[0xc1, 0xbf],
        &[0xe0, 0x9f, 0xbf],
        &[0xed, 0xa0, 0x80],
        &[0xed, 0xbf, 0xbf],
        &[0xf0, 0x8f, 0xbf, 0xbf],
        &[0xf4, 0x90, 0x80, 0x80],
        &[0xf5, 0x80, 0x80, 0x80],
        &[0x80],
        &[b'a', 0xbf],
        &[0xe6, 0x97],
        &[0xf0, 0x9d, 0x84],
        &[0xc3, b'a'],
        &[],
        &[b'a', 0, b'b'],
    ]
    .map(<[u8]>::to_vec)
    .into();
    names.push(vec![b'a'; 1025]);
    names
}

/// A record of `[4, 5]` spatial and `[2]` extra dims (40 elements).
fn record_fields(
    name: &[u8],
    typ: u64,
    width: usize,
    payload: Option<usize>,
) -> crate::named_mpi::RecordFields<'_> {
    crate::named_mpi::RecordFields {
        name,
        typ,
        width,
        metadata_len: 16 + 3 * 8,
        payload,
        global: &[4, 5],
        extra: &[2],
    }
}

/// `check_record`, the rule `scan_root` applies to each record read from the file: the name
/// (structure and UTF-8), the layout, the `u64` element product, the scalar status and the declared
/// payload.
#[test]
fn check_record_decides_names_layout_scalars_and_declared_payload() {
    use crate::format::IoElement;
    use crate::mpi_protocol_kernel::NamedRecordScalar;
    use crate::named_mpi::{RecordFields, check_record};

    let (code, width) = (<i32 as IoElement>::CODE, <i32 as IoElement>::WIDTH);
    let check = |f: RecordFields<'_>| {
        check_record(f).map(|c| {
            (
                c.payload_bytes,
                matches!(c.scalar, NamedRecordScalar::Supported),
            )
        })
    };
    for name in utf8_boundary_names() {
        let fields = record_fields(name.as_bytes(), code, width, Some(160));
        assert_eq!(check(fields), Some((160, true)), "{name:?}");
    }
    for name in invalid_record_names() {
        let fields = record_fields(&name, code, width, Some(160));
        assert_eq!(check(fields), None, "{name:x?}");
    }
    // The declared payload must be the checked byte count; the layout must match the ranks.
    assert_eq!(check(record_fields(b"x", code, width, Some(159))), None);
    let mut bad_layout = record_fields(b"x", code, width, None);
    bad_layout.metadata_len += 8;
    assert_eq!(check(bad_layout), None);
    // A retired code at its historical width is checked as retired; at another width, or for an
    // unknown code, the record is rejected.
    assert_eq!(
        check(record_fields(b"x", 2, 1, Some(40))),
        Some((40, false))
    );
    assert_eq!(check(record_fields(b"x", 2, 4, Some(160))), None);
    assert_eq!(check(record_fields(b"x", code, width + 1, None)), None);
    assert_eq!(check(record_fields(b"x", u64::MAX, width, None)), None);
    // The products are `u64` on every target: a prefix above `u32::MAX` followed by a zero extent
    // is accepted, but a declared payload equal to a product whose prefix overflows `u64` is still
    // rejected. The factors fit a 32-bit `usize`.
    const BIG: usize = 1 << 31;
    let zero_after = |global: &'static [usize]| RecordFields {
        name: b"x",
        typ: code,
        width,
        metadata_len: 16 + (global.len() + 1) * 8,
        payload: Some(0),
        global,
        extra: &[0],
    };
    assert_eq!(check(zero_after(&[BIG, 4])), Some((0, true)));
    assert_eq!(check(zero_after(&[BIG, BIG, 4])), None);
}

/// `accept_record`, the rule `decode_catalog` applies to each broadcast catalog entry: the
/// `check_record` rule without a declared payload, keeping only supported scalars.
#[test]
fn accept_record_decides_names_products_and_supported_scalars() {
    use crate::format::IoElement;
    use crate::named_mpi::{RecordFields, accept_record};

    let (code, width) = (<i32 as IoElement>::CODE, <i32 as IoElement>::WIDTH);
    for name in utf8_boundary_names() {
        let fields = record_fields(name.as_bytes(), code, width, None);
        assert_eq!(accept_record(fields), Some(160), "{name:?}");
    }
    for name in invalid_record_names() {
        let fields = record_fields(&name, code, width, None);
        assert_eq!(accept_record(fields), None, "{name:x?}");
    }
    let mut bad_layout = record_fields(b"x", code, width, None);
    bad_layout.metadata_len += 8;
    assert_eq!(accept_record(bad_layout), None);
    // A retired code is checked but not accepted; an unknown code or width is rejected.
    assert_eq!(accept_record(record_fields(b"x", 2, 1, None)), None);
    assert_eq!(
        accept_record(record_fields(b"x", code, width + 1, None)),
        None
    );
    assert_eq!(
        accept_record(record_fields(b"x", u64::MAX, width, None)),
        None
    );
    // The left-to-right product rejects an overflowing prefix even before a zero extent; a
    // product that fits but whose bytes do not is rejected too.
    let product = |global: &'static [usize], extra: &'static [usize]| {
        accept_record(RecordFields {
            name: b"x",
            typ: code,
            width,
            metadata_len: 16 + (global.len() + extra.len()) * 8,
            payload: None,
            global,
            extra,
        })
    };
    // The factors fit a 32-bit `usize`; the products are `u64` on every target.
    const BIG: usize = 1 << 31;
    assert_eq!(product(&[BIG, BIG, 4], &[0]), None);
    assert_eq!(product(&[BIG, 4], &[0]), Some(0));
    assert_eq!(product(&[0, usize::MAX], &[2]), Some(0));
    assert_eq!(product(&[usize::MAX / 4], &[]), Some(usize::MAX as u64 - 3));
    assert_eq!(product(&[BIG, 4], &[]), Some(1 << 35));
    assert_eq!(product(&[BIG, BIG], &[]), None);
}

/// Every site of `valid_name_bytes` on a `str` key: the multibyte and boundary names pass and the
/// structure rule rejects an empty name, a NUL and 1025 bytes. Each site is checked on every name
/// and the failures are reported per site.
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn named_key_sites_take_utf8_names_and_reject_bad_structure() {
    use crate::named_mpi::{agree_name, record};

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let pencil = Pencil::<2, 2>::new(topology, [4, 5], [0, 1]).unwrap();
    let source = PencilArray::from_elem(pencil, ExtraShape::scalar(), 0i32).unwrap();
    let long = "a".repeat(1025);
    let (valid, invalid) = (utf8_boundary_names(), ["", "a\0b", long.as_str()]);
    let mut wrong: Vec<(&str, String)> = Vec::new();
    let mut site = |label: &'static str, decide: &dyn Fn(&str) -> Result<(), NamedIoError>| {
        for name in &valid {
            if let Err(error) = decide(name) {
                wrong.push((label, format!("rejected {name:?}: {error:?}")));
            }
        }
        for name in invalid {
            if !matches!(decide(name), Err(NamedIoError::InvalidName)) {
                wrong.push((label, format!("did not reject {name:?}")));
            }
        }
    };
    site("agree_name", &|name| agree_name(&world, name));
    site("record", &|name| {
        record(&world, name, &source.view(), 32, "record").map(|_| ())
    });
    #[cfg(feature = "parallel-hdf5")]
    {
        site("named_link_component", &|name| {
            crate::hdf5_io::named_link_component(&world, name).map(|_| ())
        });
        let link = crate::hdf5_io::named_link_component(&world, "é/𝄞").unwrap();
        assert_eq!(link.to_bytes(), b"c3a92ff09d849e");
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn element_count_reaches_a_zero_extent_before_it_can_overflow() {
    use crate::format::element_count;

    // #193: a zero extent makes the element count zero wherever it appears,
    // matching `pencil_array`'s `checked_product`. A shape without a zero
    // extent keeps the `SizeLimit` rejection.
    for dims in [
        &[i32::MAX as usize, i32::MAX as usize, 5, 0][..],
        &[0, i32::MAX as usize, i32::MAX as usize][..],
        &[i32::MAX as usize, 0, i32::MAX as usize][..],
        &[0][..],
    ] {
        assert_eq!(
            element_count(dims).ok(),
            Some(0),
            "a zero extent must zero the count before it can overflow: {dims:?}"
        );
    }
    assert_eq!(element_count(&[2, 3]).ok(), Some(6));
    // `[i32::MAX, i32::MAX]` is only about 2^62 and fits a 64-bit `usize`, so
    // a genuine overflow needs a third non-zero extent (the issue's `5`).
    for dims in [
        &[i32::MAX as usize, i32::MAX as usize, 5][..],
        &[i32::MAX as usize, i32::MAX as usize, 5, 5][..],
    ] {
        assert!(
            matches!(
                element_count(dims),
                Err(crate::IoError::SizeLimit {
                    what: "element count"
                })
            ),
            "a nonzero overflowing shape must keep failing with SizeLimit: {dims:?}"
        );
    }
}

/// Writes one v4-shaped HDF5 file whose dataset optionally carries the
/// zero-extra attribute. Only that attribute's presence matters: the production
/// zero-extra branch queries `H5Aexists` before reading any other metadata.
#[cfg(feature = "parallel-hdf5")]
fn write_zero_extra_fixture(path: &Path, extra_present: bool) -> Result<(), String> {
    let file = hdf5_metno::File::create(path).map_err(|error| error.to_string())?;
    let group = file
        .create_group("pencil_io_v4")
        .map_err(|error| error.to_string())?;
    let dataset = group
        .new_dataset::<f64>()
        .shape([1usize])
        .create("data")
        .map_err(|error| error.to_string())?;
    if extra_present {
        dataset
            .new_attr::<u64>()
            .shape([1usize])
            .create("pencil_io_extra_shape")
            .and_then(|attribute| attribute.write_raw(&[2u64]))
            .map_err(|error| error.to_string())?;
    }
    drop((dataset, group));
    file.close().map_err(|error| error.to_string())
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires an MPI launcher and exactly two fresh MPI processes"]
fn mixed_zero_extra_branch_returns_extra_shape_mismatch_on_every_rank() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    assert_eq!(world.size(), 2, "run this test with exactly two ranks");
    let topology = MpiTopology::<1>::new(&world, [2]).expect("1-D process grid");
    let directory = owned_temp_dir(&world, "pencil-io-zero-extra-mixed");

    // #180: the zero-extra branch of the metadata validation, not a synthetic
    // gate call, must decide the mixed presence. Rank 0's object carries the
    // extra-shape attribute source and rank 1's does not, so the production
    // branch has to report the same `extra shape` mismatch on every rank.
    let present = directory.join("extra-shape-present.h5");
    let absent = directory.join("extra-shape-absent.h5");
    root_status(&world, || {
        write_zero_extra_fixture(&present, true)?;
        write_zero_extra_fixture(&absent, false)
    });
    world.barrier();

    let local = if world.rank() == 0 { &present } else { &absent };
    let file = hdf5_metno::File::open_rw(local).expect("open the zero-extra fixture");
    let dataset = file
        .dataset("pencil_io_v4/data")
        .expect("zero-extra fixture dataset");
    let result = crate::hdf5_io::attribute_absent_phase(
        topology.communicator(),
        dataset.id(),
        crate::hdf5_schema::Attribute::ExtraShape.name(),
        "HDF5 zero-extra metadata",
        "extra shape",
    );
    assert!(
        matches!(
            &result,
            Err(IoError::MetadataMismatch {
                field: "extra shape"
            })
        ),
        "rank {}: mixed zero-extra presence must be MetadataMismatch {{ field: \"extra shape\" }}, got {result:?}",
        world.rank()
    );
    drop(dataset);
    file.close().expect("close the zero-extra fixture");
    cleanup_owned_temp_dir(&world, &directory);
}

// #445 8f: the options descriptor of `agree_controls`. A descriptor of
// 16 + 8 * extra + sum(16 + key + value) bytes is accepted up to 64 KiB.
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_controls_sizes_validates_and_encodes_the_descriptor() {
    use crate::options::{MpiIoMode, agree_controls};
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let hint = |key: &str, value: &str| (key.to_owned(), value.to_owned());
    let words = |count: usize| vec![7u64; count];
    let agree = |mode, hints: &[(String, String)], extra: &[u64]| {
        agree_controls(&world, mode, hints, extra)
    };
    let size_limit = |result: Result<(), IoError>| matches!(result, Err(IoError::SizeLimit { what }) if what == "options descriptor");
    let invalid = |result: Result<(), IoError>| {
        matches!(
            result,
            Err(IoError::InvalidInput("invalid or duplicate MPI hint"))
        )
    };

    let collective = MpiIoMode::Collective;
    agree(collective, &[], &[]).unwrap();
    agree(
        collective,
        &[hint("access", "read"), hint("striping_unit", "4096")],
        &[3, 5],
    )
    .unwrap();
    // Size boundaries at 65536: 16 + 8 * 8190, 16 + 8 * 8187 + (16 + 2 + 6) and
    // 16 + 8 * 8175 + 5 * (16 + 2 + 6).
    agree(collective, &[], &words(8190)).unwrap();
    assert!(size_limit(agree(collective, &[], &words(8191))));
    agree(collective, &[hint("kk", "vvvvvv")], &words(8187)).unwrap();
    assert!(size_limit(agree(
        collective,
        &[hint("kk", "vvvvvvv")],
        &words(8187)
    )));
    assert!(size_limit(agree(
        collective,
        &[hint("kkk", "vvvvvv")],
        &words(8187)
    )));
    let hints: Vec<_> = (0..5).map(|i| hint(&format!("k{i}"), "vvvvvv")).collect();
    agree(collective, &hints, &words(8175)).unwrap();
    assert!(size_limit(agree(collective, &hints, &words(8176))));
    // The size check precedes the hint check.
    assert!(size_limit(agree(
        collective,
        &[hint("", "x")],
        &words(8190)
    )));
    // Each hint is checked against the key before it.
    assert!(invalid(agree(collective, &[hint("", "x")], &[])));
    assert!(invalid(agree(
        collective,
        &[hint("a", "x"), hint("a", "y")],
        &[]
    )));
    assert!(invalid(agree(
        collective,
        &[hint("b", "x"), hint("a", "y")],
        &[]
    )));
    assert!(invalid(agree(
        collective,
        &[hint("a", "x"), hint("b", "y"), hint("c", "")],
        &[]
    )));
    assert!(invalid(agree(
        collective,
        &[hint("a", "x"), hint("c", "y"), hint("b", "z")],
        &[]
    )));
    agree(
        collective,
        &[hint("a", "x"), hint("b", "y"), hint("c", "z")],
        &[],
    )
    .unwrap();

    // Every field of the descriptor reaches the comparison.
    if world.size() > 1 {
        let first = world.rank() == 0;
        let pick = |a: &str, b: &str| if first { a.to_owned() } else { b.to_owned() };
        let mismatch = |result: Result<(), IoError>| {
            every_rank(&world, || {
                matches!(result, Err(IoError::CollectiveDescriptorMismatch))
            })
        };
        let independent = MpiIoMode::Independent;
        mismatch(agree(
            if first { collective } else { independent },
            &[],
            &[],
        ));
        mismatch(agree(collective, &[], &[if first { 1 } else { 2 }]));
        mismatch(agree(collective, &[], &[1, if first { 1 } else { 2 }]));
        mismatch(agree(collective, &[], &[if first { 1 } else { 2 }, 1]));
        mismatch(agree(
            collective,
            &[],
            &[if first { 1 } else { 1 | 1 << 56 }],
        ));
        // The same bytes after the two leading words, as one hint or as three extra words: only
        // the hint-count word tells them apart.
        let as_words = [
            7,
            u64::from_le_bytes(*b"abcdefg\x01"),
            u64::from_le_bytes([0, 0, 0, 0, 0, 0, 0, b'x']),
        ];
        mismatch(if first {
            agree(collective, &[hint("abcdefg", "x")], &[])
        } else {
            agree(collective, &[], &as_words)
        });
        mismatch(agree(
            collective,
            &[(pick("ab", "ac"), "v".to_owned())],
            &[],
        ));
        mismatch(agree(
            collective,
            &[("k".to_owned(), pick("read", "rite"))],
            &[],
        ));
        mismatch(agree(
            collective,
            &[(pick("a", "abc"), pick("bcdef", "def"))],
            &[],
        ));
        mismatch(agree(
            collective,
            &[hint("a", "x"), (pick("b", "c"), "y".to_owned())],
            &[],
        ));
        mismatch(agree(
            collective,
            &[hint("a", "x"), ("b".to_owned(), pick("y", "z"))],
            &[],
        ));
        let one: Vec<_> = if first {
            vec![hint("a", "bcdefghij")]
        } else {
            vec![hint("a", "b")]
        };
        let pad = if first { 0 } else { 1 };
        mismatch(agree(collective, &one, &words(pad)));
        agree(collective, &[hint("a", "x"), hint("b", "y")], &[1, 2]).unwrap();
    }
}

// #445 8e1: `build_descriptor`, the primary descriptor of `descriptor_agreement`:
// eight header words, the shape, extra shape, grid, decomposition and
// permutation words, the path length and the path, at most 64 KiB.
#[cfg(unix)]
#[test]
fn build_descriptor_encodes_fields_and_rejects_nul_and_oversized_paths() {
    use crate::mpi_io::build_descriptor;
    use pencil_array::SpatialAxis;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    let axis = |index| SpatialAxis::new::<3>(index).unwrap();
    let build = |path: &[u8]| {
        build_descriptor(
            Path::new(OsStr::from_bytes(path)),
            7,
            &[4, 5, 6],
            &[2, 3],
            &[3, 1],
            &[axis(1), axis(2)],
            &[axis(2), axis(0), axis(1)],
            9,
            8,
        )
    };
    let words = [
        0x494f_0000u64,
        7,
        4,
        3,
        2,
        9,
        8,
        2,
        4,
        5,
        6,
        2,
        3,
        3,
        1,
        1,
        2,
        2,
        0,
        1,
    ];
    let mut expected: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let fixed = expected.len() + 8;
    expected.extend_from_slice(&12u64.to_le_bytes());
    expected.extend_from_slice(b"dir/file.pio");
    let descriptor = build(b"dir/file.pio").unwrap();
    assert_eq!(&descriptor.bytes[..descriptor.len], &expected[..]);

    assert!(matches!(build(b"dir/\0file"), Err(IoError::InvalidPath)));
    let longest = vec![b'p'; 64 * 1024 - fixed];
    let descriptor = build(&longest).unwrap();
    assert_eq!(descriptor.len, 64 * 1024);
    assert_eq!(
        &descriptor.bytes[fixed - 8..fixed],
        &(longest.len() as u64).to_le_bytes()
    );
    assert_eq!(&descriptor.bytes[fixed..], &longest[..]);
    assert!(matches!(
        build(&vec![b'p'; longest.len() + 1]),
        Err(IoError::SizeLimit { what: "descriptor" })
    ));
}

// #445 8e1: `check_allgather_limit` (at most 64 MiB gathered) and the chunk
// comparison of `gather_agreed`.
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn allgather_limit_and_gathered_chunks() {
    use crate::mpi_io::{check_allgather_limit, gather_agreed};
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let ranks = world.size() as usize;
    let limit = |len| check_allgather_limit(&world, len, "product", "total");
    let total = 64 * 1024 * 1024;
    assert_eq!(limit(0).unwrap(), 0);
    assert_eq!(limit(total / ranks).unwrap(), total / ranks * ranks);
    assert!(matches!(
        limit(total / ranks + 1),
        Err(IoError::SizeLimit { what: "total" })
    ));
    let overflow = if ranks > 1 && usize::BITS == 64 {
        "product"
    } else {
        "total"
    };
    assert!(matches!(limit(usize::MAX), Err(IoError::SizeLimit { what }) if what == overflow));

    gather_agreed(&world, &[1, 2, 3], "gather", "allocation").unwrap();
    if ranks > 1 {
        let last = world.rank() as usize == ranks - 1;
        for (at, rank_differs) in [(0, world.rank() == 0), (2, last), (1, last)] {
            let mut bytes = [1u8, 2, 3];
            bytes[at] += u8::from(rank_differs);
            let result = gather_agreed(&world, &bytes, "gather", "allocation");
            every_rank(&world, || {
                matches!(result, Err(IoError::CollectiveDescriptorMismatch))
            });
        }
    }
}

// #445 8e1: the descriptor operation of `write_mpi`/`read_mpi` (1 and 2, 41
// and 42 with options). With no local byte allowed, a call whose descriptor
// agrees fails at path preparation on every rank, before any file is opened;
// ranks that make different calls fail at the descriptor.
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn descriptor_operation_separates_reads_writes_and_options() {
    use crate::mpi_io::LocalByteLimitGuard;
    use std::path::Path;
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let pencil = Pencil::<1, 1>::new(topology, [size * 2], [0]).unwrap();
    let source = PencilArray::from_elem(pencil.clone(), ExtraShape::scalar(), 1.0f64).unwrap();
    let mut target = PencilArray::from_elem(pencil, ExtraShape::scalar(), 0.0f64).unwrap();
    let options = super::MpiIoOptions::default();
    let path = Path::new("pencil-io-descriptor-operation-never-created.pio");
    let _limit = LocalByteLimitGuard::new(0);
    let mut call = |kind: usize| match kind {
        0 => write_mpi(path, source.view()),
        1 => super::write_mpi_with_options(path, source.view(), &options),
        2 => read_mpi(path, target.view_mut()),
        _ => super::read_mpi_with_options(path, target.view_mut(), &options),
    };
    for kind in 0..4 {
        let result = call(kind);
        every_rank(&world, || matches!(result, Err(IoError::SizeLimit { .. })));
    }
    if size > 1 {
        for first in 0..4 {
            for other in first + 1..4 {
                let result = call(if world.rank() == 0 { first } else { other });
                every_rank(&world, || {
                    matches!(result, Err(IoError::CollectiveDescriptorMismatch))
                });
            }
        }
    }
    assert!(!path.exists());
}

/// A parallel HDF5 collection read is the first decode of each member: `i32` and `i64` members
/// read back from `write_hdf5_collection` equal their sources.
#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn hdf5_collection_reads_decode_every_member() {
    fn case<T: crate::IoElement + PartialEq + std::fmt::Debug>(
        world: &mpi::topology::SimpleCommunicator,
        path: &Path,
        value: impl Fn(usize, usize) -> T,
    ) {
        let topology = MpiTopology::new(world, [world.size() as usize, 1]).unwrap();
        let pencil = Pencil::new(topology, [3, 5], [0, 1]).unwrap();
        let comm = pencil.topology().communicator();
        let member = |m: usize| {
            let mut a =
                PencilArray::from_elem(pencil.clone(), ExtraShape::new([2]).unwrap(), value(0, 0))
                    .unwrap();
            for (i, v) in a.as_mut_slice().iter_mut().enumerate() {
                *v = value(m, i);
            }
            a
        };
        let sources: Vec<_> = (1..4).map(member).collect();
        let views: Vec<_> = sources.iter().map(PencilArray::view).collect();
        crate::write_hdf5_collection(path, comm, &views).unwrap();
        let mut dest: Vec<_> = (0..3).map(|_| member(0)).collect();
        let mut dest_views: Vec<_> = dest.iter_mut().map(PencilArray::view_mut).collect();
        crate::read_hdf5_collection(path, comm, &mut dest_views).unwrap();
        let equal = dest
            .iter()
            .zip(&sources)
            .all(|(d, s)| d.as_slice() == s.as_slice());
        assert!(
            support::all_ranks(world, equal),
            "collection members differ"
        );
    }
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let directory = owned_temp_dir(&world, "pencil-io-hdf5-collection-decode");
    let rank = world.rank() as usize;
    case(&world, &directory.join("i32.h5"), |m, i| {
        (m * 100_000 + rank * 1000 + i) as i32
    });
    case(&world, &directory.join("i64.h5"), |m, i| {
        (m * 100_000 + rank * 1000 + i) as i64
    });
    cleanup_owned_temp_dir(&world, &directory);
}

// #445 11d: direct-entry tests and MPI wire-call checks for the eight
// collective I/O agreement protocols.

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_values_protocol_and_wire_calls() {
    use crate::mpi_io::take_agreement_wire_trace;
    use crate::options::agree_values;
    use mpi::raw::AsRaw;

    assert_eq!(
        include_str!("../options.rs")
            .matches(concat!("all_reduce", "_into("))
            .count(),
        0
    );

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let comm = world.as_raw();
    let size = world.size();
    let rank = world.rank();

    take_agreement_wire_trace();
    agree_values(&world, &[7u64]).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 1, comm), ("MAX", "u64", 1, comm)]
    );

    agree_values(&world, &[1u64, 2, 3, 4, 5]).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 5, comm), ("MAX", "u64", 5, comm)]
    );

    if size > 1 {
        let one = [if rank == 0 { 1u64 } else { 2u64 }];
        let res = agree_values(&world, &one);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 1, comm), ("MAX", "u64", 1, comm)]
        );

        let five = [1u64, 2, 3, 4, if rank == size - 1 { 9 } else { 5 }];
        let res = agree_values(&world, &five);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, comm), ("MAX", "u64", 5, comm)]
        );
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_phase_protocol_and_wire_calls() {
    use crate::mpi_io::{agree_phase, take_agreement_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let comm = world.as_raw();
    let size = world.size();
    let rank = world.rank();

    take_agreement_wire_trace();
    agree_phase(&world, true, "ok phase").unwrap();
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, comm)]);

    let all_false = agree_phase(&world, false, "all false");
    every_rank(&world, || {
        matches!(
            all_false,
            Err(IoError::CollectivePrecondition { phase: "all false" })
        )
    });
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, comm)]);

    if size > 1 {
        for failing_rank in [0, size - 1] {
            let res = agree_phase(&world, rank != failing_rank, "one failed");
            every_rank(&world, || {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "one failed"
                    })
                )
            });
            assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, comm)]);
        }
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn gather_agreed_protocol_and_wire_calls() {
    use crate::mpi_io::{gather_agreed, take_agreement_wire_trace};
    use mpi::raw::AsRaw;

    assert_eq!(
        include_str!("../mpi_io.rs")
            .matches(concat!("all_gather", "_into("))
            .count(),
        1
    );

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let comm = world.as_raw();
    let ranks = world.size() as usize;
    let rank = world.rank() as usize;

    take_agreement_wire_trace();
    gather_agreed(&world, &[1, 2, 3, 4], "gather", "alloc").unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "i32", 1, comm), ("ALLGATHER", "u8", 4, comm)]
    );

    // Oversized allgather exits at check_allgather_limit before any collective.
    let too_big = vec![0u8; 64 * 1024 * 1024 / ranks + 1];
    let limit_res = gather_agreed(&world, &too_big, "gather", "alloc");
    every_rank(&world, || {
        matches!(limit_res, Err(IoError::SizeLimit { what: "gather" }))
    });
    assert_eq!(take_agreement_wire_trace(), []);

    if ranks > 1 {
        for (at, differs) in [(0, rank == 0), (3, rank == ranks - 1)] {
            let mut bytes = [1u8, 2, 3, 4];
            bytes[at] ^= u8::from(differs);
            let res = gather_agreed(&world, &bytes, "gather", "alloc");
            every_rank(&world, || {
                matches!(res, Err(IoError::CollectiveDescriptorMismatch))
            });
            assert_eq!(
                take_agreement_wire_trace(),
                [("MIN", "i32", 1, comm), ("ALLGATHER", "u8", 4, comm)]
            );
        }
    }
}

#[cfg(unix)]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn descriptor_agreement_protocol_and_wire_calls() {
    use crate::mpi_io::{descriptor_agreement, take_agreement_wire_trace};
    use mpi::raw::AsRaw;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let pencil = Pencil::<1, 1>::new(topology, [size * 2], [0]).unwrap();
    let comm = pencil.topology().communicator();
    let raw = comm.as_raw();
    let ok_path = Path::new("dir/descriptor.pio");
    let nul_path = Path::new(OsStr::from_bytes(b"dir/\0bad"));
    let over_bytes = vec![b'a'; 64 * 1024];
    let over_path = Path::new(OsStr::from_bytes(&over_bytes));

    // Agreement succeeds: fixed 5-word MIN/MAX, then gather_agreed MIN + ALLGATHER.
    take_agreement_wire_trace();
    descriptor_agreement(comm, ok_path, 1, &pencil, &[2], 10, 8).unwrap();
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 4);
    assert_eq!(
        &trace[..3],
        [
            ("MIN", "u64", 5, raw),
            ("MAX", "u64", 5, raw),
            ("MIN", "i32", 1, raw),
        ]
    );
    assert_eq!(trace[3].0, "ALLGATHER");
    assert_eq!(trace[3].1, "u8");
    assert!(trace[3].2 > 72);
    assert_eq!(trace[3].3, raw);

    // Local NUL on every rank stops at fixed header agreement without gather_agreed.
    let res = descriptor_agreement(comm, nul_path, 1, &pencil, &[], 10, 8);
    every_rank(&world, || matches!(res, Err(IoError::InvalidPath)));
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
    );

    // Oversized descriptor (> 64 KiB) stops at fixed header agreement with SizeLimit.
    let res = descriptor_agreement(comm, over_path, 1, &pencil, &[], 10, 8);
    every_rank(&world, || {
        matches!(res, Err(IoError::SizeLimit { what: "descriptor" }))
    });
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
    );

    if size > 1 {
        // Rank 0 has NUL, peers valid: rank 0 keeps InvalidPath, peers get mismatch; no gather.
        let path = if rank == 0 { nul_path } else { ok_path };
        let res = descriptor_agreement(comm, path, 1, &pencil, &[], 10, 8);
        if rank == 0 {
            assert!(matches!(res, Err(IoError::InvalidPath)));
        } else {
            assert!(matches!(res, Err(IoError::CollectiveDescriptorMismatch)));
        }
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Operation mismatch stops at fixed header without gather_agreed.
        let op = if rank == 0 { 1 } else { 2 };
        let res = descriptor_agreement(comm, ok_path, op, &pencil, &[], 10, 8);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Different path length stops at fixed header without gather_agreed.
        let path = if rank == 0 {
            Path::new("a.pio")
        } else {
            Path::new("longer.pio")
        };
        let res = descriptor_agreement(comm, path, 1, &pencil, &[], 10, 8);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Same-length different path passes fixed header and is caught in gather_agreed.
        let path = if rank == 0 {
            Path::new("dir/file_a.pio")
        } else {
            Path::new("dir/file_b.pio")
        };
        let res = descriptor_agreement(comm, path, 1, &pencil, &[], 10, 8);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        let trace = take_agreement_wire_trace();
        assert_eq!(trace.len(), 4);
        assert_eq!(trace[3].0, "ALLGATHER");
        assert_eq!(trace[3].3, raw);
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_controls_protocol_and_wire_calls() {
    use crate::mpi_io::take_agreement_wire_trace;
    use crate::options::{MpiIoMode, agree_controls};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let raw = world.as_raw();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let hints = vec![("access".to_owned(), "read".to_owned())];
    let bad_hints = vec![("".to_owned(), "read".to_owned())];
    let too_many_extra = vec![0u64; 8191];

    // Full success path: build phase MIN, length MIN/MAX, gather MIN + ALLGATHER.
    take_agreement_wire_trace();
    agree_controls(&world, MpiIoMode::Collective, &hints, &[3, 5]).unwrap();
    let expected_len = 16 + 8 * 2 + (16 + 6 + 4);
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "i32", 1, raw),
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "i32", 1, raw),
            ("ALLGATHER", "u8", expected_len, raw),
        ]
    );

    // Oversized options descriptor exits at build phase without length or gather.
    let res = agree_controls(&world, MpiIoMode::Collective, &[], &too_many_extra);
    every_rank(&world, || {
        matches!(
            res,
            Err(IoError::SizeLimit {
                what: "options descriptor"
            })
        )
    });
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, raw)]);

    if size > 1 {
        // Rank 0 invalid hint, peers valid: rank 0 keeps InvalidInput, peers get Precondition.
        let local_hints = if rank == 0 { &bad_hints } else { &hints };
        let res = agree_controls(&world, MpiIoMode::Collective, local_hints, &[]);
        if rank == 0 {
            assert!(matches!(res, Err(IoError::InvalidInput(_))));
        } else {
            assert!(matches!(res, Err(IoError::CollectivePrecondition { .. })));
        }
        assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, raw)]);

        // Length mismatch exits at agree_values without gather_agreed.
        let extra: &[u64] = if rank == 0 { &[1] } else { &[1, 2] };
        let res = agree_controls(&world, MpiIoMode::Collective, &[], extra);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
            ]
        );

        // Same-length mode mismatch reaches gather_agreed and is rejected there.
        let mode = if rank == 0 {
            MpiIoMode::Collective
        } else {
            MpiIoMode::Independent
        };
        let res = agree_controls(&world, mode, &[], &[]);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "i32", 1, raw),
                ("ALLGATHER", "u8", 16, raw),
            ]
        );
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_byte_content_protocol_and_wire_calls() {
    use crate::mpi_io::{agree_byte_content, take_agreement_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let raw = world.as_raw();
    let size = world.size() as usize;
    let rank = world.rank() as usize;

    // Empty slice issues zero collectives.
    take_agreement_wire_trace();
    agree_byte_content(&world, &[]).unwrap();
    assert_eq!(take_agreement_wire_trace(), []);

    // Exact single 512-byte chunk.
    let one = vec![0x5au8; 512];
    agree_byte_content(&world, &one).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u8", 512, raw), ("MAX", "u8", 512, raw)]
    );

    // Two chunks: 512 + 88 = 600 bytes.
    let two = vec![0x3cu8; 600];
    agree_byte_content(&world, &two).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "u8", 512, raw),
            ("MAX", "u8", 512, raw),
            ("MIN", "u8", 88, raw),
            ("MAX", "u8", 88, raw),
        ]
    );

    if size > 1 {
        // Mismatch in chunk 0 exits immediately without issuing chunk 1 collectives.
        let mut bad0 = two.clone();
        if rank == 0 {
            bad0[511] ^= 1;
        }
        let res = agree_byte_content(&world, &bad0);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u8", 512, raw), ("MAX", "u8", 512, raw)]
        );

        // Mismatch in chunk 1 (at byte 512 and byte 599) issues both chunks.
        for pos in [512, 599] {
            let mut bad1 = two.clone();
            if rank == size - 1 {
                bad1[pos] ^= 1;
            }
            let res = agree_byte_content(&world, &bad1);
            every_rank(&world, || {
                matches!(res, Err(IoError::CollectiveDescriptorMismatch))
            });
            assert_eq!(
                take_agreement_wire_trace(),
                [
                    ("MIN", "u8", 512, raw),
                    ("MAX", "u8", 512, raw),
                    ("MIN", "u8", 88, raw),
                    ("MAX", "u8", 88, raw),
                ]
            );
        }
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_bytes_protocol_and_wire_calls() {
    use crate::mpi_io::{agree_bytes, take_agreement_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let raw = world.as_raw();
    let size = world.size() as usize;
    let rank = world.rank() as usize;

    // Empty slice agrees length only.
    take_agreement_wire_trace();
    agree_bytes(&world, &[]).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 1, raw), ("MAX", "u64", 1, raw)]
    );

    // Multi-chunk 600-byte agreement: length MIN/MAX, then two content chunks.
    let buf = vec![0x22u8; 600];
    agree_bytes(&world, &buf).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "u8", 512, raw),
            ("MAX", "u8", 512, raw),
            ("MIN", "u8", 88, raw),
            ("MAX", "u8", 88, raw),
        ]
    );

    if size > 1 {
        // Length mismatch stops before agree_byte_content.
        let local = if rank == 0 { &buf[..599] } else { &buf[..] };
        let res = agree_bytes(&world, local);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 1, raw), ("MAX", "u64", 1, raw)]
        );

        // Equal-length content mismatch in chunk 1.
        let mut bad = buf.clone();
        if rank == 0 {
            bad[550] ^= 1;
        }
        let res = agree_bytes(&world, &bad);
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "u8", 512, raw),
                ("MAX", "u8", 512, raw),
                ("MIN", "u8", 88, raw),
                ("MAX", "u8", 88, raw),
            ]
        );
    }
}

#[cfg(unix)]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_path_protocol_and_wire_calls() {
    use crate::CatalogError;
    use crate::catalog::agree_path;
    use crate::mpi_io::take_agreement_wire_trace;
    use mpi::raw::AsRaw;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    assert_eq!(
        include_str!("../catalog.rs")
            .matches(concat!("all_reduce", "_into("))
            .count(),
        0
    );

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let raw = comm.as_raw();

    // Multi-chunk valid path (600 bytes).
    let path600_bytes = vec![b'x'; 600];
    let path600 = Path::new(OsStr::from_bytes(&path600_bytes));
    take_agreement_wire_trace();
    let cstr = agree_path(comm, 0x401, path600).unwrap();
    assert_eq!(cstr.as_bytes(), &path600_bytes[..]);
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "u64", 5, raw),
            ("MAX", "u64", 5, raw),
            ("MIN", "i32", 1, raw),
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "u8", 512, raw),
            ("MAX", "u8", 512, raw),
            ("MIN", "u8", 88, raw),
            ("MAX", "u8", 88, raw),
        ]
    );

    // Exact 64 KiB boundary: accepted at 65536, rejected at 65537.
    let max_bytes = vec![b'p'; 64 * 1024];
    agree_path(comm, 0x401, Path::new(OsStr::from_bytes(&max_bytes))).unwrap();
    take_agreement_wire_trace();
    let over_bytes = vec![b'p'; 64 * 1024 + 1];
    let over_res = agree_path(comm, 0x401, Path::new(OsStr::from_bytes(&over_bytes)));
    every_rank(&world, || {
        matches!(over_res, Err(CatalogError::Io(IoError::InvalidPath)))
    });
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "u64", 5, raw),
            ("MAX", "u64", 5, raw),
            ("MIN", "i32", 1, raw),
        ]
    );

    // Empty and NUL paths rejected at validity gate.
    for bad in [b"".as_slice(), b"a\0b".as_slice()] {
        let res = agree_path(comm, 0x401, Path::new(OsStr::from_bytes(bad)));
        every_rank(&world, || {
            matches!(res, Err(CatalogError::Io(IoError::InvalidPath)))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
            ]
        );
    }

    if size > 1 {
        // Header op mismatch exits before path validity gate.
        let op = if rank == 0 { 0x401 } else { 0x402 };
        let res = agree_path(comm, op, path600);
        every_rank(&world, || {
            matches!(
                res,
                Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Rank 0 invalid path, peers valid: rank 0 keeps InvalidPath, peers get mismatch.
        let p = if rank == 0 {
            Path::new(OsStr::from_bytes(b"bad\0path"))
        } else {
            path600
        };
        let res = agree_path(comm, 0x401, p);
        if rank == 0 {
            assert!(matches!(res, Err(CatalogError::Io(IoError::InvalidPath))));
        } else {
            assert!(matches!(
                res,
                Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
            ));
        }
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
            ]
        );

        // Path length mismatch exits before agree_bytes.
        let p = if rank == 0 {
            Path::new("short.pio")
        } else {
            path600
        };
        let res = agree_path(comm, 0x401, p);
        every_rank(&world, || {
            matches!(
                res,
                Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
            ]
        );

        // Equal-length mismatch in chunk 0 stops before chunk 1.
        let mut p_bad = path600_bytes.clone();
        if rank == size - 1 {
            p_bad[10] = b'y';
        }
        let res = agree_path(comm, 0x401, Path::new(OsStr::from_bytes(&p_bad)));
        every_rank(&world, || {
            matches!(
                res,
                Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "u8", 512, raw),
                ("MAX", "u8", 512, raw),
            ]
        );
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn catalog_header_mismatch_skips_path_as_ref() {
    use crate::CatalogError;
    use std::cell::Cell;
    use std::path::Path;

    struct CountingPath<'a> {
        path: &'a Path,
        calls: &'a Cell<usize>,
    }

    impl AsRef<Path> for CountingPath<'_> {
        fn as_ref(&self) -> &Path {
            self.calls.set(self.calls.get() + 1);
            self.path
        }
    }

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();

    if size > 1 {
        let calls = Cell::new(0usize);
        let path = Path::new("unused_catalog.pio");
        let res = if rank == 0 {
            super::read_mpi_catalog(
                CountingPath {
                    path,
                    calls: &calls,
                },
                comm,
            )
        } else {
            super::read_mpi_named_catalog(
                CountingPath {
                    path,
                    calls: &calls,
                },
                comm,
            )
        };
        every_rank(&world, || {
            matches!(
                res,
                Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
            ) && calls.get() == 0
        });

        let calls = Cell::new(0usize);
        let res = if rank == 0 {
            super::read_mpi_named_catalog(
                CountingPath {
                    path,
                    calls: &calls,
                },
                comm,
            )
        } else {
            super::read_mpi_catalog(
                CountingPath {
                    path,
                    calls: &calls,
                },
                comm,
            )
        };
        every_rank(&world, || {
            matches!(
                res,
                Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
            ) && calls.get() == 0
        });

        #[cfg(feature = "parallel-hdf5")]
        {
            let calls = Cell::new(0usize);
            let res = if rank == 0 {
                super::read_hdf5_catalog(
                    CountingPath {
                        path,
                        calls: &calls,
                    },
                    comm,
                )
            } else {
                super::read_mpi_catalog(
                    CountingPath {
                        path,
                        calls: &calls,
                    },
                    comm,
                )
            };
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
                ) && calls.get() == 0
            });
        }
    }

    // Positive control: once the header agrees, `AsRef<Path>` runs exactly once before path
    // validation rejects an empty path.
    let empty = Path::new("");
    let calls = Cell::new(0usize);
    let res = super::read_mpi_catalog(
        CountingPath {
            path: empty,
            calls: &calls,
        },
        comm,
    );
    every_rank(&world, || {
        matches!(res, Err(CatalogError::Io(IoError::InvalidPath))) && calls.get() == 1
    });

    let calls = Cell::new(0usize);
    let res = super::read_mpi_named_catalog(
        CountingPath {
            path: empty,
            calls: &calls,
        },
        comm,
    );
    every_rank(&world, || {
        matches!(res, Err(CatalogError::Io(IoError::InvalidPath))) && calls.get() == 1
    });

    #[cfg(feature = "parallel-hdf5")]
    {
        let calls = Cell::new(0usize);
        let res = super::read_hdf5_catalog(
            CountingPath {
                path: empty,
                calls: &calls,
            },
            comm,
        );
        every_rank(&world, || {
            matches!(res, Err(CatalogError::Io(IoError::InvalidPath))) && calls.get() == 1
        });
    }
}

// #445 11e: direct-entry tests and MPI wire-call checks for the twelve
// collective I/O agreement-entry and collection-preparation protocol rows.

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_name_protocol_and_wire_calls() {
    use crate::mpi_io::take_agreement_wire_trace;
    use crate::named_mpi::agree_name;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let comm = world.as_raw();
    let size = world.size();
    let rank = world.rank();

    // Valid short name: 1 validation MIN, 1 length MIN/MAX, 1 chunk MIN/MAX.
    take_agreement_wire_trace();
    agree_name(&world, "field_alpha").unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "i32", 1, comm),
            ("MIN", "u64", 1, comm),
            ("MAX", "u64", 1, comm),
            ("MIN", "u8", 11, comm),
            ("MAX", "u8", 11, comm),
        ]
    );

    // Valid multi-chunk name (600 bytes -> 512 + 88).
    let long = "a".repeat(600);
    agree_name(&world, &long).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "i32", 1, comm),
            ("MIN", "u64", 1, comm),
            ("MAX", "u64", 1, comm),
            ("MIN", "u8", 512, comm),
            ("MAX", "u8", 512, comm),
            ("MIN", "u8", 88, comm),
            ("MAX", "u8", 88, comm),
        ]
    );

    // Invalid name on one rank (or rank 0 when size == 1) stops at validation.
    let bad = if rank == 0 { "" } else { "field_alpha" };
    let res = agree_name(&world, bad);
    every_rank(&world, || matches!(res, Err(NamedIoError::InvalidName)));
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, comm)]);

    if size > 1 {
        // Length mismatch stops before byte content agreement.
        let diff_len = if rank == 0 { "short" } else { "longer_name" };
        let res = agree_name(&world, diff_len);
        every_rank(&world, || {
            matches!(
                res,
                Err(NamedIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, comm),
                ("MIN", "u64", 1, comm),
                ("MAX", "u64", 1, comm),
            ]
        );

        // Equal-length mismatch in chunk 0 stops before chunk 1.
        let mut c0 = long.clone().into_bytes();
        if rank == size - 1 {
            c0[10] = b'z';
        }
        let c0_str = std::str::from_utf8(&c0).unwrap();
        let res = agree_name(&world, c0_str);
        every_rank(&world, || {
            matches!(
                res,
                Err(NamedIoError::Io(IoError::CollectivePrecondition {
                    phase: "named key agreement"
                }))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, comm),
                ("MIN", "u64", 1, comm),
                ("MAX", "u64", 1, comm),
                ("MIN", "u8", 512, comm),
                ("MAX", "u8", 512, comm),
            ]
        );

        // Equal-length mismatch in chunk 1 completes chunk 0 then fails on chunk 1.
        let mut c1 = long.clone().into_bytes();
        if rank == size - 1 {
            c1[550] = b'z';
        }
        let c1_str = std::str::from_utf8(&c1).unwrap();
        let res = agree_name(&world, c1_str);
        every_rank(&world, || {
            matches!(
                res,
                Err(NamedIoError::Io(IoError::CollectivePrecondition {
                    phase: "named key agreement"
                }))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, comm),
                ("MIN", "u64", 1, comm),
                ("MAX", "u64", 1, comm),
                ("MIN", "u8", 512, comm),
                ("MAX", "u8", 512, comm),
                ("MIN", "u8", 88, comm),
                ("MAX", "u8", 88, comm),
            ]
        );
    }
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_session_key_protocol_and_wire_calls() {
    use crate::MAX_DESCRIPTOR_BYTES;
    use crate::hdf5_io::agree_session_descriptor;
    use crate::mpi_io::take_agreement_wire_trace;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let raw = comm.as_raw();

    // Valid multi-chunk session key (600 bytes -> 512 + 88).
    let key600 = vec![b'k'; 600];
    take_agreement_wire_trace();
    agree_session_descriptor(comm, &key600).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "i32", 1, raw),
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "u8", 512, raw),
            ("MAX", "u8", 512, raw),
            ("MIN", "u8", 88, raw),
            ("MAX", "u8", 88, raw),
        ]
    );

    // Exact 64 KiB boundary succeeds.
    let key_exact = vec![b'e'; MAX_DESCRIPTOR_BYTES];
    agree_session_descriptor(comm, &key_exact).unwrap();
    take_agreement_wire_trace();

    // Oversized key (64 KiB + 1 on rank 0) stops at the bound phase before agree_bytes.
    let key_over = if rank == 0 {
        vec![b'o'; MAX_DESCRIPTOR_BYTES + 1]
    } else {
        vec![b'o'; 16]
    };
    let res = agree_session_descriptor(comm, &key_over);
    every_rank(&world, || {
        matches!(
            res,
            Err(IoError::CollectivePrecondition {
                phase: "session descriptor bound"
            })
        )
    });
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, raw)]);

    if size > 1 {
        // Length mismatch stops before chunk content agreement.
        let diff_len = if rank == 0 {
            b"short".as_slice()
        } else {
            b"longer_key".as_slice()
        };
        let res = agree_session_descriptor(comm, diff_len);
        every_rank(&world, || {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "session descriptor agreement"
                })
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
            ]
        );

        // Equal-length mismatch in chunk 0 stops before chunk 1.
        let mut c0 = key600.clone();
        if rank == size - 1 {
            c0[5] = b'z';
        }
        let res = agree_session_descriptor(comm, &c0);
        every_rank(&world, || {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "session descriptor agreement"
                })
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "u8", 512, raw),
                ("MAX", "u8", 512, raw),
            ]
        );

        // Equal-length mismatch in chunk 1 completes chunk 0 then fails on chunk 1.
        let mut c1 = key600.clone();
        if rank == size - 1 {
            c1[550] = b'z';
        }
        let res = agree_session_descriptor(comm, &c1);
        every_rank(&world, || {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "session descriptor agreement"
                })
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "u8", 512, raw),
                ("MAX", "u8", 512, raw),
                ("MIN", "u8", 88, raw),
                ("MAX", "u8", 88, raw),
            ]
        );
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_local_protocol_and_wire_calls() {
    use crate::mpi_io::{agree_local, take_agreement_wire_trace};

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let comm = world.as_raw();
    let size = world.size();
    let rank = world.rank();

    take_agreement_wire_trace();
    assert_eq!(agree_local(&world, Ok(42usize), "local ok").unwrap(), 42);
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, comm)]);

    let all_err: Result<usize, IoError> = agree_local(&world, Err(IoError::InvalidPath), "all err");
    every_rank(&world, || matches!(all_err, Err(IoError::InvalidPath)));
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, comm)]);

    if size > 1 {
        let local = if rank == 0 {
            Err(IoError::InvalidPath)
        } else {
            Ok(1usize)
        };
        let res = agree_local(&world, local, "mixed local");
        every_rank(&world, || {
            if rank == 0 {
                matches!(res, Err(IoError::InvalidPath))
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "mixed local"
                    })
                )
            }
        });
        assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, comm)]);
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn agree_prepared_protocol_and_wire_calls() {
    use crate::mpi_io::{MPI_LOCAL_BYTE_LIMIT_WHAT, agree_prepared, take_agreement_wire_trace};

    // Pin that agree_mpi_preparation_with uses agreement_all_reduce, not raw all_reduce_into.
    let src = include_str!("../mpi_io.rs");
    let start = src
        .find("pub(crate) fn agree_mpi_preparation_with")
        .expect("agree_mpi_preparation_with present");
    let end = src[start..]
        .find("\n}\n")
        .expect("agree_mpi_preparation_with closing brace");
    let body = &src[start..start + end + 2];
    assert!(
        !body.contains(concat!("all_reduce", "_into(")),
        "agree_mpi_preparation_with must route through agreement_all_reduce"
    );

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let comm = world.as_raw();
    let size = world.size();
    let rank = world.rank();

    take_agreement_wire_trace();
    assert_eq!(agree_prepared(&world, Ok(7usize), "prep ok").unwrap(), 7);
    assert_eq!(take_agreement_wire_trace(), [("MAX", "i32", 1, comm)]);

    // All-priority-limit returns SizeLimit on every rank.
    let lim_all: Result<usize, IoError> = agree_prepared(
        &world,
        Err(IoError::SizeLimit {
            what: MPI_LOCAL_BYTE_LIMIT_WHAT,
        }),
        "prep lim",
    );
    every_rank(&world, || {
        matches!(
            lim_all,
            Err(IoError::SizeLimit { what }) if what == MPI_LOCAL_BYTE_LIMIT_WHAT
        )
    });
    assert_eq!(take_agreement_wire_trace(), [("MAX", "i32", 1, comm)]);

    // All non-priority error preserves local error.
    let other_all: Result<usize, IoError> =
        agree_prepared(&world, Err(IoError::InvalidPath), "prep other");
    every_rank(&world, || matches!(other_all, Err(IoError::InvalidPath)));
    assert_eq!(take_agreement_wire_trace(), [("MAX", "i32", 1, comm)]);

    if size > 1 {
        // Mixed other error: failing rank keeps its own error, peers get CollectivePrecondition.
        let local = if rank == 0 {
            Err(IoError::InvalidPath)
        } else {
            Ok(1usize)
        };
        let res = agree_prepared(&world, local, "prep mixed");
        every_rank(&world, || {
            if rank == 0 {
                matches!(res, Err(IoError::InvalidPath))
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "prep mixed"
                    })
                )
            }
        });
        assert_eq!(take_agreement_wire_trace(), [("MAX", "i32", 1, comm)]);

        // Priority byte limit on one rank overrides another rank's InvalidPath and peers' Ok.
        let local = if rank == size - 1 {
            Err(IoError::SizeLimit {
                what: MPI_LOCAL_BYTE_LIMIT_WHAT,
            })
        } else if rank == 0 {
            Err(IoError::InvalidPath)
        } else {
            Ok(1usize)
        };
        let res = agree_prepared(&world, local, "prep priority");
        every_rank(&world, || {
            matches!(
                res,
                Err(IoError::SizeLimit { what }) if what == MPI_LOCAL_BYTE_LIMIT_WHAT
            )
        });
        assert_eq!(take_agreement_wire_trace(), [("MAX", "i32", 1, comm)]);

        // Non-priority SizeLimit does NOT override another rank's InvalidPath.
        let local = if rank == size - 1 {
            Err(IoError::SizeLimit { what: "other" })
        } else if rank == 0 {
            Err(IoError::InvalidPath)
        } else {
            Ok(1usize)
        };
        let res = agree_prepared(&world, local, "prep non-priority");
        every_rank(&world, || {
            if rank == size - 1 {
                matches!(res, Err(IoError::SizeLimit { what: "other" }))
            } else if rank == 0 {
                matches!(res, Err(IoError::InvalidPath))
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "prep non-priority"
                    })
                )
            }
        });
        assert_eq!(take_agreement_wire_trace(), [("MAX", "i32", 1, comm)]);
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn prepare_mpi_options_protocol_and_wire_calls() {
    use crate::mpi_io::{AgreedInputs, prepare_mpi_options, take_agreement_wire_trace};
    use crate::options::{MpiIoMode, MpiIoOptions};
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let raw = comm.as_raw();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [8, 8], [1]).unwrap();
    let pencil_alt = Pencil::<2, 1>::new(Arc::clone(&topology), [8, 8], [0]).unwrap();

    // options = None emits zero collectives.
    take_agreement_wire_trace();
    let (mode, info) = prepare_mpi_options(comm, &pencil, None, AgreedInputs::default()).unwrap();
    assert_eq!(mode, MpiIoMode::Collective);
    assert!(info.is_none());
    assert!(take_agreement_wire_trace().is_empty());

    // options = Some with a valid hint runs Stage 1 (controls), Stage 2 (axes), Stage 3 (info).
    let opts = MpiIoOptions::default()
        .mode(MpiIoMode::Independent)
        .hint("romio_cb_read", "enable");
    // Controls descriptor length: 16 + (8 + 13 + 8 + 6) = 51 bytes.
    // Axes descriptor length: 16 + 8 * 1 = 24 bytes.
    let (mode, info) =
        prepare_mpi_options(comm, &pencil, Some(&opts), AgreedInputs::default()).unwrap();
    assert_eq!(mode, MpiIoMode::Independent);
    assert!(info.is_some());
    drop(info);
    assert_eq!(
        take_agreement_wire_trace(),
        [
            // Stage 1: agree_controls(controls)
            ("MIN", "i32", 1, raw),
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "i32", 1, raw),
            ("ALLGATHER", "u8", 51, raw),
            // Stage 2: agree_controls(axes)
            ("MIN", "i32", 1, raw),
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "i32", 1, raw),
            ("ALLGATHER", "u8", 24, raw),
            // Stage 3: InfoGuard::new (agree_phase)
            ("MIN", "i32", 1, raw),
        ]
    );

    // Stage 1 local invalid hint (duplicate key) stops at Stage 1 phase.
    let dup = MpiIoOptions::default()
        .hint("dup_key", "a")
        .hint("dup_key", "b");
    let local_opts = if rank == 0 { &dup } else { &opts };
    let res = prepare_mpi_options(comm, &pencil, Some(local_opts), AgreedInputs::default());
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::InvalidInput(_)))
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "options preparation"
                })
            )
        }
    });
    assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, raw)]);

    if size > 1 {
        // Stage 1 hint-length mismatch stops at Stage 1 length agree_values.
        let other_len = MpiIoOptions::default().hint("k", "v");
        let local_opts = if rank == 0 { &other_len } else { &opts };
        let res = prepare_mpi_options(comm, &pencil, Some(local_opts), AgreedInputs::default());
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
            ]
        );

        // Stage 1 equal-length mode mismatch stops at Stage 1 gather_agreed.
        let other_mode = MpiIoOptions::default()
            .mode(MpiIoMode::Collective)
            .hint("romio_cb_read", "enable");
        let local_opts = if rank == 0 { &other_mode } else { &opts };
        let res = prepare_mpi_options(comm, &pencil, Some(local_opts), AgreedInputs::default());
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "i32", 1, raw),
                ("ALLGATHER", "u8", 51, raw),
            ]
        );

        // Stage 2 decomposition mismatch stops at Stage 2 gather_agreed before Stage 3 InfoGuard.
        let local_pencil = if rank == 0 { &pencil_alt } else { &pencil };
        let res = prepare_mpi_options(comm, local_pencil, Some(&opts), AgreedInputs::default());
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "i32", 1, raw),
                ("ALLGATHER", "u8", 51, raw),
                ("MIN", "i32", 1, raw),
                ("MIN", "u64", 1, raw),
                ("MAX", "u64", 1, raw),
                ("MIN", "i32", 1, raw),
                ("ALLGATHER", "u8", 24, raw),
            ]
        );
    }

    // Collection hand-off path (descriptor already agreed): omits Stage 2 decomposition
    // (6 wire calls: 5 controls + 1 info MIN).
    let pre_agreed = AgreedInputs {
        descriptor: true,
        options: false,
    };
    let (mode, info) = prepare_mpi_options(comm, &pencil, Some(&opts), pre_agreed).unwrap();
    assert_eq!(mode, MpiIoMode::Independent);
    assert!(info.is_some());
    drop(info);
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "i32", 1, raw),
            ("MIN", "u64", 1, raw),
            ("MAX", "u64", 1, raw),
            ("MIN", "i32", 1, raw),
            ("ALLGATHER", "u8", 51, raw),
            ("MIN", "i32", 1, raw),
        ]
    );

    // Stage 3 rank-local MPI_Info_set failure on default path (11 wire calls) and
    // pre-agreed collection path (6 wire calls): failing rank gets IoError::Mpi,
    // peers get CollectivePrecondition { phase: "MPI_Info creation" }.
    for (agreed, expected_len) in [(AgreedInputs::default(), 11usize), (pre_agreed, 6usize)] {
        if rank == 0 {
            crate::ffi::FAIL_INFO_SET.with(|flag| flag.set(true));
        }
        let res = prepare_mpi_options(comm, &pencil, Some(&opts), agreed);
        crate::ffi::FAIL_INFO_SET.with(|flag| flag.set(false));
        every_rank(&world, || {
            if rank == 0 {
                matches!(
                    res,
                    Err(IoError::Mpi {
                        operation: "MPI_Info",
                        ..
                    })
                )
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "MPI_Info creation"
                    })
                )
            }
        });
        let trace = take_agreement_wire_trace();
        assert_eq!(trace.len(), expected_len);
        assert_eq!(trace[expected_len - 1], ("MIN", "i32", 1, raw));
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn write_mpi_entry_gates_protocol_and_wire_calls() {
    use crate::mpi_io::{
        LocalByteLimitGuard, MPI_LOCAL_BYTE_LIMIT_WHAT, take_agreement_wire_trace,
    };
    use crate::options::{MpiIoMode, MpiIoOptions};
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11e-write-entry");
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let raw = topology.communicator().as_raw();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [8, 8], [1]).unwrap();
    let mut array =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 0.0)
            .unwrap();
    for (i, slot) in array.as_mut_slice().iter_mut().enumerate() {
        *slot = (rank * 100 + i) as f64;
    }

    let target = directory.join("write_entry_ok.pio");
    let opts = MpiIoOptions::default()
        .mode(MpiIoMode::Collective)
        .hint("romio_cb_write", "enable");

    // Gate 1: NUL path on rank 0 stops at fixed header and creates no file.
    take_agreement_wire_trace();
    let nul_path = Path::new(OsStr::from_bytes(b"bad\0path.pio"));
    let res = if rank == 0 {
        write_mpi(nul_path, array.view())
    } else {
        write_mpi(&target, array.view())
    };
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::InvalidPath))
        } else {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        }
    });
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
    );
    every_rank(&world, || !target.exists());

    if size > 1 {
        // Gate 1: write_mpi vs write_mpi_with_options operation mismatch stops at fixed header.
        let res = if rank == 0 {
            write_mpi(&target, array.view())
        } else {
            super::write_mpi_with_options(&target, array.view(), &opts)
        };
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );
        every_rank(&world, || !target.exists());

        // Gate 1: same-length different paths fail at Stage 1 gather_agreed.
        let p_a = directory.join("entry_path_a.pio");
        let p_b = directory.join("entry_path_b.pio");
        let local_p = if rank == 0 { &p_a } else { &p_b };
        let res = write_mpi(local_p, array.view());
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        let trace = take_agreement_wire_trace();
        assert_eq!(trace.len(), 4);
        assert_eq!(trace[3].0, "ALLGATHER");
        every_rank(&world, || !p_a.exists() && !p_b.exists());
    }

    // Gate 2: local byte limit on rank size - 1 fails agree_prepared (MAX i32 1) before options.
    {
        let _guard = if rank == size - 1 {
            Some(LocalByteLimitGuard::new(0))
        } else {
            None
        };
        let res = super::write_mpi_with_options(&target, array.view(), &opts);
        every_rank(&world, || {
            matches!(
                res,
                Err(IoError::SizeLimit { what }) if what == MPI_LOCAL_BYTE_LIMIT_WHAT
            )
        });
    }
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 5);
    assert_eq!(trace[4], ("MAX", "i32", 1, raw));
    every_rank(&world, || !target.exists());

    // Gate 3: invalid hint stops inside prepare_mpi_options before staging or open.
    let bad_opts = MpiIoOptions::default().hint("dup", "1").hint("dup", "2");
    let local_opts = if rank == 0 { &bad_opts } else { &opts };
    let res = super::write_mpi_with_options(&target, array.view(), local_opts);
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::InvalidInput(_)))
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "options preparation"
                })
            )
        }
    });
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 6);
    assert_eq!(trace[5], ("MIN", "i32", 1, raw));
    every_rank(&world, || !target.exists());

    // All 4 gates pass: pin final staging agreement MIN (index 16) immediately before NATIVE_OPEN.
    super::write_mpi_with_options(&target, array.view(), &opts).unwrap();
    every_rank(&world, || target.exists());
    let trace = take_agreement_wire_trace();
    let open_idx = trace
        .iter()
        .position(|event| event.0 == "NATIVE_OPEN")
        .expect("NATIVE_OPEN recorded on successful write");
    assert_eq!(open_idx, 17);
    assert_eq!(trace[16], ("MIN", "i32", 1, raw));

    // Gate 4: rank-local staging failure returns AllocationFailed on rank 0,
    // CollectivePrecondition on peers, runs staging MIN, and skips NATIVE_OPEN/file creation.
    let target_stg_fail = directory.join("write_entry_staging_fail.pio");
    if rank == 0 {
        crate::mpi_io::WRITE_STAGING_FAILURE.with(|flag| flag.set(true));
    }
    let res = super::write_mpi_with_options(&target_stg_fail, array.view(), &opts);
    crate::mpi_io::WRITE_STAGING_FAILURE.with(|flag| flag.set(false));
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::AllocationFailed { .. }))
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "write preparation"
                })
            )
        }
    });
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 17);
    assert_eq!(trace[16], ("MIN", "i32", 1, raw));
    assert!(!trace.iter().any(|event| event.0 == "NATIVE_OPEN"));
    every_rank(&world, || !target_stg_fail.exists());

    // Pre-agreed collection hand-off path (descriptor = true): omits descriptor & decomposition
    // (8 wire calls with options: 1 MAX + 6 options + 1 staging MIN before NATIVE_OPEN).
    let target_coll_opts = directory.join("write_entry_coll_opts.pio");
    crate::mpi_io::write_mpi_target(&target_coll_opts, array.view(), Some(&opts)).unwrap();
    every_rank(&world, || target_coll_opts.exists());
    let trace = take_agreement_wire_trace();
    let open_idx = trace
        .iter()
        .position(|event| event.0 == "NATIVE_OPEN")
        .expect("NATIVE_OPEN recorded on pre-agreed write with options");
    assert_eq!(open_idx, 8);
    assert_eq!(trace[0], ("MAX", "i32", 1, raw));
    assert_eq!(trace[6], ("MIN", "i32", 1, raw));
    assert_eq!(trace[7], ("MIN", "i32", 1, raw));

    // Pre-agreed collection hand-off staging failure skips NATIVE_OPEN and creates no file.
    let target_coll_fail = directory.join("write_entry_coll_staging_fail.pio");
    if rank == 0 {
        crate::mpi_io::WRITE_STAGING_FAILURE.with(|flag| flag.set(true));
    }
    let res = crate::mpi_io::write_mpi_target(&target_coll_fail, array.view(), Some(&opts));
    crate::mpi_io::WRITE_STAGING_FAILURE.with(|flag| flag.set(false));
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::AllocationFailed { .. }))
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "write preparation"
                })
            )
        }
    });
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 8);
    assert_eq!(trace[7], ("MIN", "i32", 1, raw));
    assert!(!trace.iter().any(|event| event.0 == "NATIVE_OPEN"));
    every_rank(&world, || !target_coll_fail.exists());

    // Pre-agreed collection hand-off with options = None: 2 wire calls (MAX + staging MIN).
    let target_coll_none = directory.join("write_entry_coll_none.pio");
    crate::mpi_io::write_mpi_target(&target_coll_none, array.view(), None).unwrap();
    every_rank(&world, || target_coll_none.exists());
    let trace = take_agreement_wire_trace();
    let open_idx = trace
        .iter()
        .position(|event| event.0 == "NATIVE_OPEN")
        .expect("NATIVE_OPEN recorded on pre-agreed write without options");
    assert_eq!(open_idx, 2);
    assert_eq!(trace[..2], [("MAX", "i32", 1, raw), ("MIN", "i32", 1, raw)]);

    cleanup_owned_temp_dir(&world, &directory);
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn read_mpi_entry_gates_protocol_and_wire_calls() {
    use crate::mpi_io::{
        LocalByteLimitGuard, MPI_LOCAL_BYTE_LIMIT_WHAT, take_agreement_wire_trace,
    };
    use crate::options::{MpiIoMode, MpiIoOptions};
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11e-read-entry");
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let raw = topology.communicator().as_raw();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [8, 8], [1]).unwrap();
    let mut src =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 0.0)
            .unwrap();
    for (i, slot) in src.as_mut_slice().iter_mut().enumerate() {
        *slot = (rank * 100 + i + 1) as f64;
    }
    let target = directory.join("read_entry_fixture.pio");
    write_mpi(&target, src.view()).unwrap();

    let mut dst =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), -99.0)
            .unwrap();
    let opts = MpiIoOptions::default()
        .mode(MpiIoMode::Collective)
        .hint("romio_cb_read", "enable");

    // Gate 1: NUL path on rank 0 leaves dst untouched.
    take_agreement_wire_trace();
    let nul_path = Path::new(OsStr::from_bytes(b"bad\0read.pio"));
    let res = if rank == 0 {
        read_mpi(nul_path, dst.view_mut())
    } else {
        read_mpi(&target, dst.view_mut())
    };
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::InvalidPath))
        } else {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        }
    });
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
    );
    assert!(dst.as_slice().iter().all(|&x| x == -99.0));

    if size > 1 {
        // Gate 1: read_mpi vs read_mpi_with_options operation mismatch stops at fixed header.
        let res = if rank == 0 {
            read_mpi(&target, dst.view_mut())
        } else {
            super::read_mpi_with_options(&target, dst.view_mut(), &opts)
        };
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );
        assert!(dst.as_slice().iter().all(|&x| x == -99.0));

        // Gate 1: same-length different paths fail at Stage 1 gather_agreed.
        let p_a = directory.join("read_path_a.pio");
        let p_b = directory.join("read_path_b.pio");
        let local_p = if rank == 0 { &p_a } else { &p_b };
        let res = read_mpi(local_p, dst.view_mut());
        every_rank(&world, || {
            matches!(res, Err(IoError::CollectiveDescriptorMismatch))
        });
        let trace = take_agreement_wire_trace();
        assert_eq!(trace.len(), 4);
        assert_eq!(trace[3].0, "ALLGATHER");
        assert!(dst.as_slice().iter().all(|&x| x == -99.0));
    }

    // Gate 2: local byte limit fails agree_prepared (MAX i32 1) before options, leaving dst intact.
    {
        let _guard = if rank == size - 1 {
            Some(LocalByteLimitGuard::new(0))
        } else {
            None
        };
        let res = super::read_mpi_with_options(&target, dst.view_mut(), &opts);
        every_rank(&world, || {
            matches!(
                res,
                Err(IoError::SizeLimit { what }) if what == MPI_LOCAL_BYTE_LIMIT_WHAT
            )
        });
    }
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 5);
    assert_eq!(trace[4], ("MAX", "i32", 1, raw));
    assert!(dst.as_slice().iter().all(|&x| x == -99.0));

    // Gate 3: invalid hint stops inside prepare_mpi_options before staging or open.
    let bad_opts = MpiIoOptions::default().hint("dup", "1").hint("dup", "2");
    let local_opts = if rank == 0 { &bad_opts } else { &opts };
    let res = super::read_mpi_with_options(&target, dst.view_mut(), local_opts);
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::InvalidInput(_)))
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "options preparation"
                })
            )
        }
    });
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 6);
    assert_eq!(trace[5], ("MIN", "i32", 1, raw));
    assert!(dst.as_slice().iter().all(|&x| x == -99.0));

    // All 4 gates pass: pin final staging agreement MIN (index 16) immediately before NATIVE_OPEN.
    super::read_mpi_with_options(&target, dst.view_mut(), &opts).unwrap();
    assert_eq!(dst.as_slice(), src.as_slice());
    let trace = take_agreement_wire_trace();
    let open_idx = trace
        .iter()
        .position(|event| event.0 == "NATIVE_OPEN")
        .expect("NATIVE_OPEN recorded on successful read");
    assert_eq!(open_idx, 17);
    assert_eq!(trace[16], ("MIN", "i32", 1, raw));

    // Gate 4: rank-local staging failure returns AllocationFailed on rank 0,
    // CollectivePrecondition on peers, runs staging MIN, skips NATIVE_OPEN, and leaves dst intact.
    dst.as_mut_slice().fill(-99.0);
    if rank == 0 {
        crate::mpi_io::READ_STAGING_FAILURE.with(|flag| flag.set(true));
    }
    let res = super::read_mpi_with_options(&target, dst.view_mut(), &opts);
    crate::mpi_io::READ_STAGING_FAILURE.with(|flag| flag.set(false));
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::AllocationFailed { .. }))
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "read preparation"
                })
            )
        }
    });
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 17);
    assert_eq!(trace[16], ("MIN", "i32", 1, raw));
    assert!(!trace.iter().any(|event| event.0 == "NATIVE_OPEN"));
    assert!(dst.as_slice().iter().all(|&x| x == -99.0));

    // Pre-agreed collection hand-off path (descriptor = true): omits descriptor & decomposition
    // (8 wire calls with options: 1 MAX + 6 options + 1 staging MIN before NATIVE_OPEN).
    dst.as_mut_slice().fill(-99.0);
    crate::mpi_io::read_mpi_target(
        &target,
        crate::format::ReadTarget::Single(dst.view_mut()),
        Some(&opts),
    )
    .unwrap();
    assert_eq!(dst.as_slice(), src.as_slice());
    let trace = take_agreement_wire_trace();
    let open_idx = trace
        .iter()
        .position(|event| event.0 == "NATIVE_OPEN")
        .expect("NATIVE_OPEN recorded on pre-agreed read with options");
    assert_eq!(open_idx, 8);
    assert_eq!(trace[0], ("MAX", "i32", 1, raw));
    assert_eq!(trace[6], ("MIN", "i32", 1, raw));
    assert_eq!(trace[7], ("MIN", "i32", 1, raw));

    // Pre-agreed collection hand-off staging failure skips NATIVE_OPEN and leaves dst intact.
    dst.as_mut_slice().fill(-99.0);
    if rank == 0 {
        crate::mpi_io::READ_STAGING_FAILURE.with(|flag| flag.set(true));
    }
    let res = crate::mpi_io::read_mpi_target(
        &target,
        crate::format::ReadTarget::Single(dst.view_mut()),
        Some(&opts),
    );
    crate::mpi_io::READ_STAGING_FAILURE.with(|flag| flag.set(false));
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(IoError::AllocationFailed { .. }))
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "read preparation"
                })
            )
        }
    });
    let trace = take_agreement_wire_trace();
    assert_eq!(trace.len(), 8);
    assert_eq!(trace[7], ("MIN", "i32", 1, raw));
    assert!(!trace.iter().any(|event| event.0 == "NATIVE_OPEN"));
    assert!(dst.as_slice().iter().all(|&x| x == -99.0));

    // Pre-agreed collection hand-off with options = None: 2 wire calls (MAX + staging MIN).
    dst.as_mut_slice().fill(-99.0);
    crate::mpi_io::read_mpi_target(
        &target,
        crate::format::ReadTarget::Single(dst.view_mut()),
        None,
    )
    .unwrap();
    assert_eq!(dst.as_slice(), src.as_slice());
    let trace = take_agreement_wire_trace();
    let open_idx = trace
        .iter()
        .position(|event| event.0 == "NATIVE_OPEN")
        .expect("NATIVE_OPEN recorded on pre-agreed read without options");
    assert_eq!(open_idx, 2);
    assert_eq!(trace[..2], [("MAX", "i32", 1, raw), ("MIN", "i32", 1, raw)]);

    cleanup_owned_temp_dir(&world, &directory);
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn collections_header_protocol_and_wire_calls() {
    use crate::collections::header;
    use crate::mpi_io::take_agreement_wire_trace;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let raw = comm.as_raw();

    take_agreement_wire_trace();
    header(comm, 61, 2).unwrap();
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
    );

    // Agreed count == 0 returns Empty after header agreement.
    let res = header(comm, 61, 0);
    every_rank(&world, || matches!(res, Err(CollectionIoError::Empty)));
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
    );

    if size > 1 {
        // Operation mismatch returns CollectiveDescriptorMismatch.
        let op = if rank == 0 { 61 } else { 62 };
        let res = header(comm, op, 2);
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Count mismatch (0 vs 1) returns CollectiveDescriptorMismatch before Empty.
        let count = if rank == 0 { 0 } else { 1 };
        let res = header(comm, 61, count);
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );
    }
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn collections_prepare_metadata_protocol_and_wire_calls() {
    use crate::collections::{PayloadKind, prepare_metadata};
    use crate::mpi_io::{
        LocalByteLimitGuard, MPI_LOCAL_BYTE_LIMIT_WHAT, take_agreement_wire_trace,
    };
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::Arc;

    assert_eq!(
        include_str!("../collections.rs")
            .matches(concat!("all_reduce", "_into("))
            .count(),
        0,
        "collections.rs must route collectives through agreement_all_reduce"
    );

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let raw = comm.as_raw();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [8, 8], [1]).unwrap();
    let extra2 = ExtraShape::new([2]).unwrap();
    let extra21 = ExtraShape::new([2, 1]).unwrap();
    let extra12 = ExtraShape::new([1, 2]).unwrap();
    let a0 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra2.clone(), 0.0).unwrap();
    let a1 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra2.clone(), 0.0).unwrap();
    let a21 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra21, 0.0).unwrap();
    let a12 = PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra12, 0.0).unwrap();
    let path = Path::new("collection_meta_ok.pio");

    // Stage 1: incompatible member (same slice len, different extra shape) returns global MIN
    // index across ranks, stopping after MIN u64 1.
    take_agreement_wire_trace();
    let members_bad = if size > 1 && rank == 1 {
        [a21.view(), a12.view(), a21.view()]
    } else {
        [a21.view(), a21.view(), a12.view()]
    };
    let expected_idx = if size > 1 { 1 } else { 2 };
    let res = prepare_metadata(comm, path, 61, Some(PayloadKind::Write), 3, |i| {
        (
            members_bad[i].pencil(),
            members_bad[i].extra_shape(),
            members_bad[i].as_slice(),
        )
    });
    every_rank(
        &world,
        || matches!(res, Err(CollectionIoError::Incompatible { index }) if index == expected_idx),
    );
    assert_eq!(take_agreement_wire_trace(), [("MIN", "u64", 1, raw)]);

    // Stage 2 (MPI preflight = Some): uses agree_prepared (MAX i32 1) and propagates SizeLimit.
    let members_ok = [a0.view(), a1.view()];
    {
        let _guard = if rank == size - 1 {
            Some(LocalByteLimitGuard::new(0))
        } else {
            None
        };
        let res = prepare_metadata(comm, path, 61, Some(PayloadKind::Write), 2, |i| {
            (
                members_ok[i].pencil(),
                members_ok[i].extra_shape(),
                members_ok[i].as_slice(),
            )
        });
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::SizeLimit { what }))
                    if what == MPI_LOCAL_BYTE_LIMIT_WHAT
            )
        });
    }
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 1, raw), ("MAX", "i32", 1, raw)]
    );

    // Stage 2 (HDF5 preflight = None, F16): uses agree_local (MIN i32 1), keeping failing rank's
    // local error and returning CollectivePrecondition to peers.
    let huge_extra = ExtraShape::new(vec![1usize; crate::MAX_PROTOCOL_RANK]).unwrap();
    let a_huge0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), huge_extra.clone(), 0.0).unwrap();
    let a_huge1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), huge_extra, 0.0).unwrap();
    let members_huge = if rank == 0 {
        [a_huge0.view(), a_huge1.view()]
    } else {
        [a0.view(), a1.view()]
    };
    let res = prepare_metadata(comm, path, 63, None, 2, |i| {
        (
            members_huge[i].pencil(),
            members_huge[i].extra_shape(),
            members_huge[i].as_slice(),
        )
    });
    every_rank(&world, || {
        if rank == 0 {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::SizeLimit {
                    what: "collection rank"
                }))
            )
        } else {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectivePrecondition {
                    phase: "collection descriptor allocation"
                }))
            )
        }
    });
    assert_eq!(
        take_agreement_wire_trace(),
        [("MIN", "u64", 1, raw), ("MIN", "i32", 1, raw)]
    );

    // Stage 3: NUL path on rank 0 stops at descriptor_agreement fixed header before Stage 4.
    let nul_path = Path::new(OsStr::from_bytes(b"bad\0coll.pio"));
    let local_path = if rank == 0 { nul_path } else { path };
    let res = prepare_metadata(comm, local_path, 61, Some(PayloadKind::Write), 2, |i| {
        (
            members_ok[i].pencil(),
            members_ok[i].extra_shape(),
            members_ok[i].as_slice(),
        )
    });
    every_rank(&world, || {
        if rank == 0 {
            matches!(res, Err(CollectionIoError::Io(IoError::InvalidPath)))
        } else {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        }
    });
    assert_eq!(
        take_agreement_wire_trace(),
        [
            ("MIN", "u64", 1, raw),
            ("MAX", "i32", 1, raw),
            ("MIN", "u64", 5, raw),
            ("MAX", "u64", 5, raw),
        ]
    );

    if size > 1 {
        // Stage 3: operation mismatch stops at descriptor_agreement fixed header before ALLGATHER.
        let op = if rank == 0 { 61 } else { 62 };
        let res = prepare_metadata(comm, path, op, Some(PayloadKind::Write), 2, |i| {
            (
                members_ok[i].pencil(),
                members_ok[i].extra_shape(),
                members_ok[i].as_slice(),
            )
        });
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 1, raw),
                ("MAX", "i32", 1, raw),
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
            ]
        );

        // Stage 3: same-length path mismatch fails at descriptor_agreement ALLGATHER before Stage 4.
        let p_a = Path::new("coll_meta_a.pio");
        let p_b = Path::new("coll_meta_b.pio");
        let local_p = if rank == 0 { p_a } else { p_b };
        let res = prepare_metadata(comm, local_p, 61, Some(PayloadKind::Write), 2, |i| {
            (
                members_ok[i].pencil(),
                members_ok[i].extra_shape(),
                members_ok[i].as_slice(),
            )
        });
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        let trace = take_agreement_wire_trace();
        assert_eq!(trace.len(), 6);
        assert_eq!(trace[5].0, "ALLGATHER");
    }

    // Full success (both MPI preflight = Some and HDF5 preflight = None): returns combined dims
    // [2, 2] and completes Stage 4 agree_decomposition (24-byte axes descriptor).
    let dims_mpi = prepare_metadata(comm, path, 61, Some(PayloadKind::Write), 2, |i| {
        (
            members_ok[i].pencil(),
            members_ok[i].extra_shape(),
            members_ok[i].as_slice(),
        )
    })
    .unwrap();
    assert_eq!(dims_mpi, vec![2, 2]);
    let trace_mpi = take_agreement_wire_trace();
    assert_eq!(trace_mpi.len(), 11);
    assert_eq!(trace_mpi[0], ("MIN", "u64", 1, raw));
    assert_eq!(trace_mpi[1], ("MAX", "i32", 1, raw));
    assert_eq!(trace_mpi[10], ("ALLGATHER", "u8", 24, raw));

    let dims_hdf5 = prepare_metadata(comm, path, 63, None, 2, |i| {
        (
            members_ok[i].pencil(),
            members_ok[i].extra_shape(),
            members_ok[i].as_slice(),
        )
    })
    .unwrap();
    assert_eq!(dims_hdf5, vec![2, 2]);
    let trace_hdf5 = take_agreement_wire_trace();
    assert_eq!(trace_hdf5.len(), 11);
    assert_eq!(trace_hdf5[0], ("MIN", "u64", 1, raw));
    assert_eq!(trace_hdf5[1], ("MIN", "i32", 1, raw));
    assert_eq!(trace_hdf5[10], ("ALLGATHER", "u8", 24, raw));
}

// #445 8b2: direct contract checks for `named_mpi::{encode_catalog, decode_catalog}`:
// exact wire encoding (header words, name bytes, global and extra words), round-trip
// decoding, and rejection of truncated, oversized, misaligned, invalid-layout,
// retired-scalar, or non-exact-tail catalog buffers.
#[test]
fn named_catalog_codec_encodes_and_decodes_records() {
    use crate::named_mpi::{Rec, decode_catalog, encode_catalog};

    let empty = encode_catalog(&[]).unwrap();
    assert!(empty.is_empty());
    let decoded_empty = decode_catalog(&empty, 0, 32, 32).unwrap();
    assert!(decoded_empty.is_empty());
    assert!(decode_catalog(&empty, 0, 33, 33).is_none());
    assert!(decode_catalog(&empty, 1, 32, 32).is_none());
    assert!(decode_catalog(&[0u8], 0, 32, 32).is_none());

    // Record 0 ("u", f64 code 10 width 8, global [4, 5], extra [2, 3]):
    // meta = 16 + 4*8 = 48, payload_offset = 32 + 72 + 1 + 48 = 153,
    // payload = 4*5*2*3*8 = 960, next start = 153 + 960 + 8 = 1121.
    // Record 1 ("vel", i32 code 5 width 4, global [6], extra []):
    // meta = 16 + 1*8 = 24, payload_offset = 1121 + 72 + 3 + 24 = 1220,
    // payload = 6*4 = 24, tail = 1220 + 24 + 8 = 1252.
    let r0 = Rec {
        name: b"u".to_vec(),
        typ: 10,
        width: 8,
        global: vec![4, 5],
        extra: vec![2, 3],
        payload_offset: 153,
    };
    let r1 = Rec {
        name: b"vel".to_vec(),
        typ: 5,
        width: 4,
        global: vec![6],
        extra: vec![],
        payload_offset: 1220,
    };
    let encoded = encode_catalog(&[
        Rec {
            name: r0.name.clone(),
            typ: r0.typ,
            width: r0.width,
            global: r0.global.clone(),
            extra: r0.extra.clone(),
            payload_offset: r0.payload_offset,
        },
        Rec {
            name: r1.name.clone(),
            typ: r1.typ,
            width: r1.width,
            global: r1.global.clone(),
            extra: r1.extra.clone(),
            payload_offset: r1.payload_offset,
        },
    ])
    .unwrap();

    let mut expected = Vec::new();
    for w in [1u64, 10, 8, 2, 2, 153] {
        expected.extend_from_slice(&w.to_le_bytes());
    }
    expected.extend_from_slice(b"u");
    for w in [4u64, 5, 2, 3] {
        expected.extend_from_slice(&w.to_le_bytes());
    }
    for w in [3u64, 5, 4, 1, 0, 1220] {
        expected.extend_from_slice(&w.to_le_bytes());
    }
    expected.extend_from_slice(b"vel");
    expected.extend_from_slice(&6u64.to_le_bytes());
    assert_eq!(encoded, expected);

    let decoded = decode_catalog(&encoded, 2, 1252, 1252).unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].name, r0.name);
    assert_eq!(decoded[0].typ, r0.typ);
    assert_eq!(decoded[0].width, r0.width);
    assert_eq!(decoded[0].global, r0.global);
    assert_eq!(decoded[0].extra, r0.extra);
    assert_eq!(decoded[0].payload_offset, r0.payload_offset);
    assert_eq!(decoded[1].name, r1.name);
    assert_eq!(decoded[1].typ, r1.typ);
    assert_eq!(decoded[1].width, r1.width);
    assert_eq!(decoded[1].global, r1.global);
    assert_eq!(decoded[1].extra, r1.extra);
    assert_eq!(decoded[1].payload_offset, r1.payload_offset);
    // Size larger than tail (uncommitted trailing bytes) is still valid.
    assert!(decode_catalog(&encoded, 2, 1252, 1300).is_some());
    // Size smaller than tail fails nextOffset.
    assert!(decode_catalog(&encoded, 2, 1252, 1251).is_none());
    // Wrong tail or wrong count or trailing bytes fail.
    assert!(decode_catalog(&encoded, 2, 1253, 1300).is_none());
    assert!(decode_catalog(&encoded, 1, 1121, 1300).is_none());
    assert!(decode_catalog(&encoded, 3, 1252, 1300).is_none());
    let mut with_extra = encoded.clone();
    with_extra.push(0);
    assert!(decode_catalog(&with_extra, 2, 1252, 1300).is_none());
    // Truncating at any prefix fails.
    for cut in [0, 7, 8, 47, 48, 49, 80, encoded.len() - 1] {
        assert!(decode_catalog(&encoded[..cut], 2, 1252, 1300).is_none());
    }
    // Mutating individual header words fails: zero name_len, oversized name_len,
    // retired scalar, zero spatial rank, rank > 1024, bad payload_offset.
    for (word_idx, bad) in [
        (0usize, 0u64),
        (0, 1025),
        (1, 1), // retired i8 code with width 8 -> unknown/rejected
        (3, 0),
        (3, 1025),
        (4, 1023), // 2 + 1023 > 1024
        (5, 154),  // misaligned payload_offset
    ] {
        let mut bad_buf = encoded.clone();
        bad_buf[word_idx * 8..(word_idx + 1) * 8].copy_from_slice(&bad.to_le_bytes());
        assert!(decode_catalog(&bad_buf, 2, 1252, 1300).is_none());
    }
    // Standalone `catalog_read_entry` matches `NamedScan.readEntry` on 48 zero bytes
    // (accepting name_len=0, spatial=0, extra_rank=0), while `decode_catalog` rejects it
    // via `named_record_layout` / `accept_record` / `nextOffset`.
    let zero_entry = crate::mpi_protocol_kernel::catalog_read_entry(&[0u8; 48], 0)
        .expect("48 zero bytes decode as an entry in NamedScan.readEntry");
    assert_eq!(zero_entry.name_start, 48);
    assert_eq!(zero_entry.name_len, 0);
    assert_eq!(zero_entry.typ, 0);
    assert_eq!(zero_entry.width, 0);
    assert_eq!(zero_entry.spatial, 0);
    assert_eq!(zero_entry.extra_rank, 0);
    assert_eq!(zero_entry.dims_start, 48);
    assert_eq!(zero_entry.payload_offset, 0);
    assert_eq!(zero_entry.next_at, 48);
    assert!(decode_catalog(&[0u8; 48], 1, 32, 32).is_none());

    // Retired scalar with matching historical width (i8: code 1, width 1) is rejected by accept_record.
    let mut retired_buf = Vec::new();
    for w in [1u64, 1, 1, 1, 0, 129] {
        retired_buf.extend_from_slice(&w.to_le_bytes());
    }
    retired_buf.extend_from_slice(b"x");
    retired_buf.extend_from_slice(&4u64.to_le_bytes());
    assert!(decode_catalog(&retired_buf, 1, 141, 141).is_none());
}

// #445 8b2: direct contract check for `named_mpi::find_record` (`MpiFile.find`).
#[test]
fn find_record_matches_first_name_or_returns_not_found() {
    use crate::named_mpi::{Rec, find_record};

    let make = |name: &[u8], payload_offset: usize| Rec {
        name: name.to_vec(),
        typ: 10,
        width: 8,
        global: vec![4],
        extra: vec![],
        payload_offset,
    };
    assert!(matches!(find_record(&[], "u"), Err(NamedIoError::NotFound)));
    let records = [
        make(b"alpha", 100),
        make(b"beta", 200),
        make(b"alpha", 300),
        make(b"omega", 400),
    ];
    assert_eq!(find_record(&records, "alpha").unwrap().payload_offset, 100);
    assert_eq!(find_record(&records, "beta").unwrap().payload_offset, 200);
    assert_eq!(find_record(&records, "omega").unwrap().payload_offset, 400);
    assert!(matches!(
        find_record(&records, "gamma"),
        Err(NamedIoError::NotFound)
    ));
    assert!(matches!(
        find_record(&records, "alph"),
        Err(NamedIoError::NotFound)
    ));
    assert!(matches!(
        find_record(&records, "alpha2"),
        Err(NamedIoError::NotFound)
    ));
}

// #445 11f: direct-entry tests and MPI wire-call checks for NamedCollections
// MPI and parallel HDF5 protocol rows (fixtures built without pencil-io kernels).

type RawV4Record<'a> = (&'a str, u64, u64, &'a [u64], &'a [u64], &'a [u8], u64);

fn write_raw_v4_mpi_fixture(path: &std::path::Path, records: &[RawV4Record<'_>], trailing: &[u8]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"PIONAM04");
    for w in [4u64, 32, 0] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &(name, typ, width, global, extra, payload, commit) in records {
        let name_bytes = name.as_bytes();
        let mut meta = Vec::new();
        meta.extend_from_slice(&(global.len() as u64).to_le_bytes());
        meta.extend_from_slice(&(extra.len() as u64).to_le_bytes());
        for &d in global {
            meta.extend_from_slice(&d.to_le_bytes());
        }
        for &d in extra {
            meta.extend_from_slice(&d.to_le_bytes());
        }
        let total = 72u64 + name_bytes.len() as u64 + meta.len() as u64 + payload.len() as u64 + 8;
        out.extend_from_slice(b"PIOREC04");
        for w in [
            4u64,
            name_bytes.len() as u64,
            meta.len() as u64,
            payload.len() as u64,
            total,
            typ,
            width,
            0,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&meta);
        out.extend_from_slice(payload);
        out.extend_from_slice(&commit.to_le_bytes());
    }
    out.extend_from_slice(trailing);
    std::fs::write(path, out).expect("write raw v4 MPI fixture");
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn named_mpi_write_collection_protocol_and_wire_calls() {
    use crate::mpi_io::take_agreement_wire_trace;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11f-mpi-write");
    {
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let raw = comm.as_raw();
        let n_global = size * 2;
        let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [n_global], [0]).unwrap();
        let mut a0 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 0)
                .unwrap();
        let mut a1 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 0)
                .unwrap();
        for i in 0..2 {
            a0.as_mut_slice()[i] = (rank * 2 + i + 1) as i32;
            a1.as_mut_slice()[i] = (100 + rank * 2 + i + 1) as i32;
        }
        let opts = super::MpiIoOptions::default();

        // Empty collection fails after header agreement.
        take_agreement_wire_trace();
        let empty: [pencil_array::PencilArrayView<'_, i32, 1, 1>; 0] = [];
        let res = super::write_mpi_named_collection(
            directory.join("empty.pio"),
            "alpha",
            comm,
            &empty,
            &opts,
        );
        every_rank(&world, || matches!(res, Err(CollectionIoError::Empty)));
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Header count mismatch fails with CollectiveDescriptorMismatch before Empty.
        if size > 1 {
            let views = if rank == 0 {
                vec![a0.view()]
            } else {
                vec![a0.view(), a1.view()]
            };
            take_agreement_wire_trace();
            let res = super::write_mpi_named_collection(
                directory.join("mismatch.pio"),
                "alpha",
                comm,
                &views,
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
                )
            });
            assert_eq!(
                take_agreement_wire_trace(),
                [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
            );
        }

        // Invalid name fails at agree_name (after header MIN/MAX u64 5).
        take_agreement_wire_trace();
        let res = super::write_mpi_named_collection(
            directory.join("bad_name.pio"),
            "",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
            ]
        );

        // Cross-rank name mismatch (length and same-length content).
        if size > 1 {
            let name_len = if rank == 0 { "a" } else { "ab" };
            take_agreement_wire_trace();
            let res = super::write_mpi_named_collection(
                directory.join("name_len.pio"),
                name_len,
                comm,
                &[a0.view(), a1.view()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectiveDescriptorMismatch
                    )))
                )
            });
            assert_eq!(
                take_agreement_wire_trace(),
                [
                    ("MIN", "u64", 5, raw),
                    ("MAX", "u64", 5, raw),
                    ("MIN", "i32", 1, raw),
                    ("MIN", "u64", 1, raw),
                    ("MAX", "u64", 1, raw),
                ]
            );

            let name_bytes = if rank == 0 { "aa" } else { "ab" };
            take_agreement_wire_trace();
            let res = super::write_mpi_named_collection(
                directory.join("name_bytes.pio"),
                name_bytes,
                comm,
                &[a0.view(), a1.view()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectivePrecondition {
                            phase: "named key agreement"
                        }
                    )))
                )
            });
            assert!(!take_agreement_wire_trace().is_empty());

            // Multi-chunk name (> 512 B) disagreeing only in the last byte of the last chunk.
            let name_long = if rank == 0 {
                format!("{}a", "x".repeat(599))
            } else {
                format!("{}b", "x".repeat(599))
            };
            let res = super::write_mpi_named_collection(
                directory.join("name_long.pio"),
                &name_long,
                comm,
                &[a0.view(), a1.view()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectivePrecondition {
                            phase: "named key agreement"
                        }
                    )))
                )
            });
        }

        // Member incompatibility (rank 0/all ranks pass mismatched ExtraShape at index 1).
        let a_bad = PencilArray::<i32, 1, 1>::from_elem(
            Arc::clone(&pencil),
            ExtraShape::new([2]).unwrap(),
            0,
        )
        .unwrap();
        let res = super::write_mpi_named_collection(
            directory.join("incompat.pio"),
            "alpha",
            comm,
            &[a0.view(), a_bad.view()],
            &opts,
        );
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });

        // Create happy path + exclusive-create refusal on existing file.
        let created = directory.join("created.pio");
        take_agreement_wire_trace();
        super::write_mpi_named_collection(&created, "first", comm, &[a0.view(), a1.view()], &opts)
            .unwrap();
        let trace = take_agreement_wire_trace();
        assert!(trace.len() >= 10);
        assert_eq!(trace[0], ("MIN", "u64", 5, raw));
        assert_eq!(trace[1], ("MAX", "u64", 5, raw));
        assert_eq!(trace[2], ("MIN", "i32", 1, raw));

        let before = if rank == 0 {
            std::fs::read(&created).unwrap()
        } else {
            Vec::new()
        };
        let excl = super::write_mpi_named_collection(
            &created,
            "second",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        every_rank(&world, || excl.is_err());
        if rank == 0 {
            assert_eq!(std::fs::read(&created).unwrap(), before);
        }

        // Append on raw-byte v4 fixtures (no pencil-io kernels used in fixture setup):
        // duplicate name, invalid trailing bytes, and happy append.
        let payload: Vec<u8> = (0..(n_global * 2))
            .flat_map(|v| ((v + 1) as i32).to_le_bytes())
            .collect();
        let clean_fixture = directory.join("raw_clean.pio");
        let tail_fixture = directory.join("raw_tail.pio");
        if rank == 0 {
            write_raw_v4_mpi_fixture(
                &clean_fixture,
                &[(
                    "alpha",
                    5,
                    4,
                    &[n_global as u64],
                    &[2],
                    &payload,
                    crate::COMMIT_MARKER,
                )],
                &[],
            );
            write_raw_v4_mpi_fixture(
                &tail_fixture,
                &[(
                    "alpha",
                    5,
                    4,
                    &[n_global as u64],
                    &[2],
                    &payload,
                    crate::COMMIT_MARKER,
                )],
                &[0xAA, 0xBB, 0xCC, 0xDD],
            );
        }
        world.barrier();

        let dup = super::append_mpi_named_collection(
            &clean_fixture,
            "alpha",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                dup,
                Err(CollectionIoError::Named(NamedIoError::DuplicateName))
            )
        });

        let tail = super::append_mpi_named_collection(
            &tail_fixture,
            "beta",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                tail,
                Err(CollectionIoError::Named(NamedIoError::InvalidTail))
            )
        });

        let len_before = if rank == 0 {
            std::fs::metadata(&clean_fixture).unwrap().len()
        } else {
            0
        };
        super::append_mpi_named_collection(
            &clean_fixture,
            "beta",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        )
        .unwrap();
        if rank == 0 {
            assert!(std::fs::metadata(&clean_fixture).unwrap().len() > len_before);
        }

        // Entry-level record_commit_outcome coverage inside write/append_mpi_named_collection:
        // (a) cleanup failure after commit marker -> CommitUncertain { stage: "named commit or cleanup" }
        //     (distinguishes CommitUncertain from Committed and Cleanup).
        let uncertain_path = directory.join("commit_uncertain.pio");
        crate::mpi_io::POST_CLEANUP_FAILURE.with(|f| f.set(rank == 0));
        let uncertain = super::write_mpi_named_collection(
            &uncertain_path,
            "gamma",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        crate::mpi_io::POST_CLEANUP_FAILURE.with(|f| f.set(false));
        every_rank(&world, || {
            matches!(
                uncertain,
                Err(CollectionIoError::Named(NamedIoError::Io(
                    IoError::CommitUncertain {
                        stage: "named commit or cleanup"
                    }
                )))
            )
        });

        // (b) primary error (DuplicateName) + cleanup failure -> Primary wins.
        crate::mpi_io::POST_CLEANUP_FAILURE.with(|f| f.set(rank == 0));
        let primary_wins = super::append_mpi_named_collection(
            &clean_fixture,
            "alpha",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        crate::mpi_io::POST_CLEANUP_FAILURE.with(|f| f.set(false));
        every_rank(&world, || {
            matches!(
                primary_wins,
                Err(CollectionIoError::Named(NamedIoError::DuplicateName))
            )
        });
    }
    cleanup_owned_temp_dir(&world, &directory);
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn named_mpi_read_collection_protocol_and_wire_calls() {
    use crate::mpi_io::take_agreement_wire_trace;
    use crate::mpi_protocol_kernel::named_record_metadata_matches;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11f-mpi-read");
    {
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let raw = comm.as_raw();
        let n_global = size * 2;
        let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [n_global], [0]).unwrap();
        let mut d0 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), -999)
                .unwrap();
        let mut d1 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), -999)
                .unwrap();
        let opts = super::MpiIoOptions::default();

        // Build raw v4 fixture on rank 0 with ZERO pencil-io kernel calls:
        // - "good": i32 (code 5, width 4), global [n_global], extra [2]
        // - "wrong_typ": f32 (code 9, width 4), global [n_global], extra [2]
        // - "wrong_global": i32 (code 5, width 4), global [n_global + 1], extra [2]
        // - "wrong_extra": i32 (code 5, width 4), global [n_global], extra [3]
        // - "wrong_extra_rank": i32 (code 5, width 4), global [n_global], extra [2, 1]
        let mut good_payload = Vec::new();
        for g in 0..n_global {
            good_payload.extend_from_slice(&((10 + g) as i32).to_le_bytes());
        }
        for g in 0..n_global {
            good_payload.extend_from_slice(&((110 + g) as i32).to_le_bytes());
        }
        let global_plus = vec![0u8; (n_global + 1) * 2 * 4];
        let extra3 = vec![0u8; n_global * 3 * 4];
        let fixture = directory.join("raw_read.pio");
        if rank == 0 {
            write_raw_v4_mpi_fixture(
                &fixture,
                &[
                    (
                        "good",
                        5,
                        4,
                        &[n_global as u64],
                        &[2],
                        &good_payload,
                        crate::COMMIT_MARKER,
                    ),
                    (
                        "wrong_typ",
                        9,
                        4,
                        &[n_global as u64],
                        &[2],
                        &good_payload,
                        crate::COMMIT_MARKER,
                    ),
                    (
                        "wrong_global",
                        5,
                        4,
                        &[(n_global + 1) as u64],
                        &[2],
                        &global_plus,
                        crate::COMMIT_MARKER,
                    ),
                    (
                        "wrong_extra",
                        5,
                        4,
                        &[n_global as u64],
                        &[3],
                        &extra3,
                        crate::COMMIT_MARKER,
                    ),
                    (
                        "wrong_extra_rank",
                        5,
                        4,
                        &[n_global as u64],
                        &[2, 1],
                        &good_payload,
                        crate::COMMIT_MARKER,
                    ),
                ],
                &[],
            );
        }
        world.barrier();

        // Empty collection fails after header MIN/MAX u64 5.
        take_agreement_wire_trace();
        let mut empty: [pencil_array::PencilArrayViewMut<'_, i32, 1, 1>; 0] = [];
        let res = super::read_mpi_named_collection(&fixture, "good", comm, &mut empty, &opts);
        every_rank(&world, || matches!(res, Err(CollectionIoError::Empty)));
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Header count mismatch fails with CollectiveDescriptorMismatch.
        if size > 1 {
            let mut views = if rank == 0 {
                vec![d0.view_mut()]
            } else {
                vec![d0.view_mut(), d1.view_mut()]
            };
            take_agreement_wire_trace();
            let res = super::read_mpi_named_collection(&fixture, "good", comm, &mut views, &opts);
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
                )
            });
            assert_eq!(
                take_agreement_wire_trace(),
                [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
            );
        }

        // Invalid name fails at agree_name.
        take_agreement_wire_trace();
        let res = super::read_mpi_named_collection(
            &fixture,
            "",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
            ]
        );

        // Cross-rank name mismatch (length and >512 B last-byte mismatch) + member incompatibility.
        if size > 1 {
            let name_len = if rank == 0 { "a" } else { "ab" };
            let res = super::read_mpi_named_collection(
                &fixture,
                name_len,
                comm,
                &mut [d0.view_mut(), d1.view_mut()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectiveDescriptorMismatch
                    )))
                )
            });

            let name_long = if rank == 0 {
                format!("{}a", "x".repeat(599))
            } else {
                format!("{}b", "x".repeat(599))
            };
            let res = super::read_mpi_named_collection(
                &fixture,
                &name_long,
                comm,
                &mut [d0.view_mut(), d1.view_mut()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectivePrecondition {
                            phase: "named key agreement"
                        }
                    )))
                )
            });
        }
        let mut d_bad = PencilArray::<i32, 1, 1>::from_elem(
            Arc::clone(&pencil),
            ExtraShape::new([2]).unwrap(),
            -999,
        )
        .unwrap();
        let res = super::read_mpi_named_collection(
            &fixture,
            "good",
            comm,
            &mut [d0.view_mut(), d_bad.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });

        // NotFound leaves destination intact.
        let res = super::read_mpi_named_collection(
            &fixture,
            "missing",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Named(NamedIoError::NotFound)))
        });
        assert_eq!(d0.as_slice(), &[-999, -999]);
        assert_eq!(d1.as_slice(), &[-999, -999]);

        // Metadata mismatches on type, global, extra value, and extra rank leave dst intact.
        for bad_name in [
            "wrong_typ",
            "wrong_global",
            "wrong_extra",
            "wrong_extra_rank",
        ] {
            let res = super::read_mpi_named_collection(
                &fixture,
                bad_name,
                comm,
                &mut [d0.view_mut(), d1.view_mut()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    inner_io(res.as_ref().unwrap_err()),
                    Some(IoError::MetadataMismatch { .. })
                )
            });
            assert_eq!(d0.as_slice(), &[-999, -999]);
            assert_eq!(d1.as_slice(), &[-999, -999]);
        }

        // Happy path decodes both members and records wire trace.
        take_agreement_wire_trace();
        super::read_mpi_named_collection(
            &fixture,
            "good",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        )
        .unwrap();
        let trace = take_agreement_wire_trace();
        assert!(trace.len() >= 10);
        assert_eq!(trace[0], ("MIN", "u64", 5, raw));
        assert_eq!(trace[1], ("MAX", "u64", 5, raw));
        assert_eq!(trace[2], ("MIN", "i32", 1, raw));
        assert_eq!(
            d0.as_slice(),
            &[(10 + rank * 2) as i32, (10 + rank * 2 + 1) as i32]
        );
        assert_eq!(
            d1.as_slice(),
            &[(110 + rank * 2) as i32, (110 + rank * 2 + 1) as i32]
        );

        // Width-only edge for named_record_metadata_matches (on-disk v4 records
        // couple typ and width during scan_root/accept_record).
        assert!(named_record_metadata_matches(
            5,
            4,
            &[4],
            &[2],
            5,
            4,
            &[4],
            &[2]
        ));
        assert!(!named_record_metadata_matches(
            5,
            8,
            &[4],
            &[2],
            5,
            4,
            &[4],
            &[2]
        ));
    }
    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
struct SerialNamedHdf5Spec<'a> {
    link: &'a str,
    original_name: &'a str,
    version: u64,
    commit: u64,
    n_rank: u64,
    type_code: u64,
    width: u64,
    extra_rank: u64,
    extra_shape: &'a [u64],
    global_shape: &'a [u64],
    c_dims: &'a [u64],
    payload_i32: &'a [i32],
}

#[cfg(feature = "parallel-hdf5")]
fn write_serial_named_hdf5_fixture(path: &Path, specs: &[SerialNamedHdf5Spec<'_>]) {
    use hdf5_metno_sys::{h5a, h5d, h5f, h5g, h5p, h5s, h5t};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::ptr;

    unsafe fn write_u64_attr(obj: hdf5_metno_sys::h5i::hid_t, name: &std::ffi::CStr, vals: &[u64]) {
        unsafe {
            let space = if vals.len() == 1 {
                h5s::H5Screate(h5s::H5S_class_t::H5S_SCALAR)
            } else {
                let d = vals.len() as hdf5_metno_sys::h5::hsize_t;
                h5s::H5Screate_simple(1, &d, ptr::null())
            };
            assert!(space >= 0);
            let tid = h5t::H5Tcopy(*hdf5_metno::globals::H5T_STD_U64LE);
            assert!(tid >= 0);
            let attr = h5a::H5Acreate2(
                obj,
                name.as_ptr(),
                tid,
                space,
                h5p::H5P_DEFAULT,
                h5p::H5P_DEFAULT,
            );
            assert!(attr >= 0);
            let mut buf = Vec::with_capacity(vals.len() * 8);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            assert!(h5a::H5Awrite(attr, tid, buf.as_ptr().cast()) >= 0);
            assert!(h5a::H5Aclose(attr) >= 0);
            assert!(h5t::H5Tclose(tid) >= 0);
            assert!(h5s::H5Sclose(space) >= 0);
        }
    }

    let cpath = CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: serial fixture construction on rank 0 using standard HDF5 C APIs; every handle is closed.
    unsafe {
        let file = h5f::H5Fcreate(
            cpath.as_ptr(),
            h5f::H5F_ACC_TRUNC,
            h5p::H5P_DEFAULT,
            h5p::H5P_DEFAULT,
        );
        assert!(file >= 0);
        let group = h5g::H5Gcreate2(
            file,
            c"/pencil_io_named_v4".as_ptr(),
            h5p::H5P_DEFAULT,
            h5p::H5P_DEFAULT,
            h5p::H5P_DEFAULT,
        );
        assert!(group >= 0);

        for spec in specs {
            let clink = CString::new(spec.link).unwrap();
            let space =
                h5s::H5Screate_simple(spec.c_dims.len() as i32, spec.c_dims.as_ptr(), ptr::null());
            assert!(space >= 0);
            let dtype = h5t::H5Tcopy(*hdf5_metno::globals::H5T_STD_I32LE);
            assert!(dtype >= 0);
            let dset = h5d::H5Dcreate2(
                group,
                clink.as_ptr(),
                dtype,
                space,
                h5p::H5P_DEFAULT,
                h5p::H5P_DEFAULT,
                h5p::H5P_DEFAULT,
            );
            assert!(dset >= 0);
            let mut raw_bytes = Vec::with_capacity(spec.payload_i32.len() * 4);
            for &v in spec.payload_i32 {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
            assert!(
                h5d::H5Dwrite(
                    dset,
                    dtype,
                    h5s::H5S_ALL,
                    h5s::H5S_ALL,
                    h5p::H5P_DEFAULT,
                    raw_bytes.as_ptr().cast(),
                ) >= 0
            );

            // Original name fixed-length UTF-8 null-terminated scalar string attribute.
            let mut name_buf = spec.original_name.as_bytes().to_vec();
            name_buf.push(0);
            let str_tid = h5t::H5Tcopy(*hdf5_metno::globals::H5T_C_S1);
            assert!(str_tid >= 0);
            assert!(h5t::H5Tset_size(str_tid, name_buf.len()) >= 0);
            assert!(h5t::H5Tset_cset(str_tid, h5t::H5T_cset_t::H5T_CSET_UTF8) >= 0);
            assert!(h5t::H5Tset_strpad(str_tid, h5t::H5T_str_t::H5T_STR_NULLTERM) >= 0);
            let str_space = h5s::H5Screate(h5s::H5S_class_t::H5S_SCALAR);
            assert!(str_space >= 0);
            let name_attr = h5a::H5Acreate2(
                dset,
                c"pencil_io_original_name".as_ptr(),
                str_tid,
                str_space,
                h5p::H5P_DEFAULT,
                h5p::H5P_DEFAULT,
            );
            assert!(name_attr >= 0);
            assert!(h5a::H5Awrite(name_attr, str_tid, name_buf.as_ptr().cast()) >= 0);
            assert!(h5a::H5Aclose(name_attr) >= 0);
            assert!(h5s::H5Sclose(str_space) >= 0);
            assert!(h5t::H5Tclose(str_tid) >= 0);

            write_u64_attr(dset, c"pencil_io_version", &[spec.version]);
            write_u64_attr(dset, c"pencil_io_commit", &[spec.commit]);
            write_u64_attr(dset, c"pencil_io_n", &[spec.n_rank]);
            write_u64_attr(dset, c"pencil_io_type", &[spec.type_code]);
            write_u64_attr(dset, c"pencil_io_width", &[spec.width]);
            write_u64_attr(dset, c"pencil_io_extra_rank", &[spec.extra_rank]);
            if !spec.extra_shape.is_empty() {
                write_u64_attr(dset, c"pencil_io_extra_shape", spec.extra_shape);
            }
            write_u64_attr(dset, c"pencil_io_global_shape", spec.global_shape);
            write_u64_attr(dset, c"pencil_io_writer_grid", &[1]);
            write_u64_attr(dset, c"pencil_io_writer_permutation", &[0]);

            assert!(h5d::H5Dclose(dset) >= 0);
            assert!(h5t::H5Tclose(dtype) >= 0);
            assert!(h5s::H5Sclose(space) >= 0);
        }

        assert!(h5g::H5Gclose(group) >= 0);
        assert!(h5f::H5Fclose(file) >= 0);
    }
}

#[cfg(feature = "parallel-hdf5")]
fn serial_hdf5_link_exists(path: &Path, link: &str) -> bool {
    use hdf5_metno_sys::{h5f, h5g, h5l, h5p};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let cpath = CString::new(path.as_os_str().as_bytes()).unwrap();
    let clink = CString::new(link).unwrap();
    // SAFETY: serial read-only check on rank 0; every handle is closed.
    unsafe {
        let file = h5f::H5Fopen(cpath.as_ptr(), h5f::H5F_ACC_RDONLY, h5p::H5P_DEFAULT);
        assert!(file >= 0);
        let group = h5g::H5Gopen2(file, c"/pencil_io_named_v4".as_ptr(), h5p::H5P_DEFAULT);
        assert!(group >= 0);
        let exists = h5l::H5Lexists(group, clink.as_ptr(), h5p::H5P_DEFAULT);
        assert!(h5g::H5Gclose(group) >= 0);
        assert!(h5f::H5Fclose(file) >= 0);
        exists > 0
    }
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn hdf5_check_named_absent_protocol_and_decisions() {
    use crate::mpi_io::take_agreement_wire_trace;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11f-check-absent");
    {
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let raw = comm.as_raw();
        let fixture = directory.join("absent_fixture.h5");
        if rank == 0 {
            write_serial_named_hdf5_fixture(
                &fixture,
                &[SerialNamedHdf5Spec {
                    link: "61",
                    original_name: "a",
                    version: 4,
                    commit: crate::COMMIT_MARKER,
                    n_rank: 1,
                    type_code: 5,
                    width: 4,
                    extra_rank: 0,
                    extra_shape: &[],
                    global_shape: &[4],
                    c_dims: &[4],
                    payload_i32: &[1, 2, 3, 4],
                }],
            );
        }
        world.barrier();

        // Absent link returns Ok(()) after the 6 instrumented agree_phase calls
        // (descriptor_path, duplicate_comm, plist_create, fapl_set_mpio, link_query, cleanup);
        // collective_state runs all_reduce_into directly outside the wire-trace recorder.
        take_agreement_wire_trace();
        crate::hdf5_io::check_named_absent(comm, &fixture, c"62", &[]).unwrap();
        assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, raw); 6]);

        // Missing file returns native H5Fopen failure (-1).
        let missing = directory.join("does_not_exist.h5");
        let res = crate::hdf5_io::check_named_absent(comm, &missing, c"62", &[]);
        every_rank(&world, || {
            matches!(
                res,
                Err(NamedIoError::Io(IoError::Native {
                    operation: "H5Fopen",
                    code: -1
                }))
            )
        });

        // Present link returns DuplicateName with the same exact collective sequence.
        take_agreement_wire_trace();
        let dup = crate::hdf5_io::check_named_absent(comm, &fixture, c"61", &[]);
        every_rank(&world, || matches!(dup, Err(NamedIoError::DuplicateName)));
        assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, raw); 6]);

        // Multi-rank mixed (rank 0 sees existing link, other ranks see absent link)
        // returns CollectiveDescriptorMismatch via classify_named_link_absence::Mixed.
        if size > 1 {
            let link = if rank == 0 { c"61" } else { c"62" };
            take_agreement_wire_trace();
            let mixed = crate::hdf5_io::check_named_absent(comm, &fixture, link, &[]);
            every_rank(&world, || {
                matches!(
                    mixed,
                    Err(NamedIoError::Io(IoError::CollectiveDescriptorMismatch))
                )
            });
            assert_eq!(take_agreement_wire_trace(), [("MIN", "i32", 1, raw); 6]);
        }

        // Invalid path with interior NUL fails at descriptor_path before HDF5 open.
        let bad_path = Path::new(OsStr::from_bytes(b"bad\0path.h5"));
        let res = crate::hdf5_io::check_named_absent(comm, bad_path, c"62", &[]);
        every_rank(&world, || res.is_err());
    }
    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn hdf5_find_dataset_and_f18_n5_precedence() {
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11f-find-dataset");
    {
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let n_global = size * 2;
        let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [n_global], [0]).unwrap();
        let mut dst =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), -777)
                .unwrap();
        let payload: Vec<i32> = (0..n_global).map(|i| (10 + i) as i32).collect();
        let g = [n_global as u64];
        let fixture = directory.join("find_fixture.h5");
        if rank == 0 {
            // Hex links:
            // "a" -> "61" (happy complete)
            // "b" -> "62" (wrong original name, same length "x")
            // "c" -> "63" (wrong original name, different length "cc")
            // "d" -> "64" (retired scalar i8: code 1, width 1)
            // "e" -> "65" (F18/N5: width 8 != 4 AND INCOMPLETE_MARKER -> MetadataMismatch!)
            // "f" -> "66" (matching scalars + INCOMPLETE_MARKER -> IncompleteFile)
            // "g" -> "67" (matching scalars + invalid commit -> InvalidFile)
            // "h" -> "68" (bad version 3 -> MetadataMismatch)
            // "i" -> "69" (bad rank 2 -> MetadataMismatch)
            // "j" -> "6a" (bad type code 9 -> MetadataMismatch)
            // "k" -> "6b" (bad extra_rank 1025 > MAX_PROTOCOL_RANK -> MetadataMismatch)
            write_serial_named_hdf5_fixture(
                &fixture,
                &[
                    SerialNamedHdf5Spec {
                        link: "61",
                        original_name: "a",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "62",
                        original_name: "x",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "63",
                        original_name: "cc",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "64",
                        original_name: "d",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 1,
                        width: 1,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "65",
                        original_name: "e",
                        version: 4,
                        commit: crate::INCOMPLETE_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 8,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "66",
                        original_name: "f",
                        version: 4,
                        commit: crate::INCOMPLETE_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "67",
                        original_name: "g",
                        version: 4,
                        commit: 0xDEAD_BEEF,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "68",
                        original_name: "h",
                        version: 3,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "69",
                        original_name: "i",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 2,
                        type_code: 5,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "6a",
                        original_name: "j",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 9,
                        width: 4,
                        extra_rank: 0,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "6b",
                        original_name: "k",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 1025,
                        extra_shape: &[],
                        global_shape: &g,
                        c_dims: &g,
                        payload_i32: &payload,
                    },
                ],
            );
        }
        world.barrier();

        // Missing link -> NotFound.
        let res = super::read_hdf5_named(&fixture, "missing", dst.view_mut());
        every_rank(&world, || matches!(res, Err(NamedIoError::NotFound)));
        assert_eq!(dst.as_slice(), &[-777, -777]);

        // Original name mismatch (same length and different length -> named_bytes_equal).
        for bad in ["b", "c"] {
            let res = super::read_hdf5_named(&fixture, bad, dst.view_mut());
            every_rank(&world, || {
                matches!(
                    res,
                    Err(NamedIoError::Io(IoError::MetadataMismatch {
                        field: "original name"
                    }))
                )
            });
            assert_eq!(dst.as_slice(), &[-777, -777]);
        }

        // Retired scalar -> UnsupportedScalar.
        let res = super::read_hdf5_named(&fixture, "d", dst.view_mut());
        every_rank(&world, || {
            matches!(
                res,
                Err(NamedIoError::Io(IoError::UnsupportedScalar { .. }))
            )
        });
        assert_eq!(dst.as_slice(), &[-777, -777]);

        // F18/N5: width mismatch + incomplete commit marker reports MetadataMismatch
        // (Rust checks scalar attributes before commit marker).
        let res = super::read_hdf5_named(&fixture, "e", dst.view_mut());
        every_rank(&world, || {
            matches!(res, Err(NamedIoError::Io(IoError::MetadataMismatch { .. })))
        });
        assert_eq!(dst.as_slice(), &[-777, -777]);

        // Matching scalars + INCOMPLETE_MARKER -> IncompleteFile.
        let res = super::read_hdf5_named(&fixture, "f", dst.view_mut());
        every_rank(&world, || {
            matches!(res, Err(NamedIoError::Io(IoError::IncompleteFile)))
        });
        assert_eq!(dst.as_slice(), &[-777, -777]);

        // Matching scalars + invalid commit -> InvalidFile.
        let res = super::read_hdf5_named(&fixture, "g", dst.view_mut());
        every_rank(&world, || {
            matches!(res, Err(NamedIoError::Io(IoError::InvalidFile { .. })))
        });
        assert_eq!(dst.as_slice(), &[-777, -777]);

        // Scalar attribute mismatches (version, rank, type, extra_rank > MAX_PROTOCOL_RANK).
        for bad in ["h", "i", "j", "k"] {
            let res = super::read_hdf5_named(&fixture, bad, dst.view_mut());
            every_rank(&world, || {
                matches!(res, Err(NamedIoError::Io(IoError::MetadataMismatch { .. })))
            });
            assert_eq!(dst.as_slice(), &[-777, -777]);
        }

        // Six scalars and three shape/provenance attributes each agree one LE word.
        crate::mpi_io::take_agreement_wire_trace();
        super::read_hdf5_named(&fixture, "a", dst.view_mut()).unwrap();
        let trace = crate::mpi_io::take_agreement_wire_trace();
        for op in ["MIN", "MAX"] {
            assert_eq!(
                trace
                    .iter()
                    .filter(|&&(o, ty, n, _)| (o, ty, n) == (op, "u8", 8))
                    .count(),
                9
            );
        }
        assert_eq!(
            dst.as_slice(),
            &[(10 + rank * 2) as i32, (10 + rank * 2 + 1) as i32]
        );

        // Raw staged attribute-order & non-UTF-8 edge cases (built via HDF5 C APIs directly):
        // - "l" (link "6c"): retired scalar (type 1) + omitted commit -> MetadataMismatch
        // - "m" (link "6d"): retired scalar (type 1) + omitted width -> UnsupportedScalar { code: 1 }
        // - "n" (link "6e"): non-UTF-8 raw original name bytes [0xFF, 0xFE] -> MetadataMismatch
        // - "o" (link "6f"): valid scalars + complete commit + wrong global_shape -> MetadataMismatch
        let raw_edges = directory.join("find_raw_edges.h5");
        if rank == 0 {
            use hdf5_metno_sys::{h5a, h5d, h5f, h5g, h5p, h5s, h5t};
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            use std::ptr;

            unsafe fn w_u64(obj: hdf5_metno_sys::h5i::hid_t, name: &std::ffi::CStr, vals: &[u64]) {
                unsafe {
                    let space = if vals.len() == 1 {
                        h5s::H5Screate(h5s::H5S_class_t::H5S_SCALAR)
                    } else {
                        let d = vals.len() as hdf5_metno_sys::h5::hsize_t;
                        h5s::H5Screate_simple(1, &d, ptr::null())
                    };
                    let tid = h5t::H5Tcopy(*hdf5_metno::globals::H5T_STD_U64LE);
                    let attr = h5a::H5Acreate2(
                        obj,
                        name.as_ptr(),
                        tid,
                        space,
                        h5p::H5P_DEFAULT,
                        h5p::H5P_DEFAULT,
                    );
                    let buf: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert!(h5a::H5Awrite(attr, tid, buf.as_ptr().cast()) >= 0);
                    assert!(h5a::H5Aclose(attr) >= 0);
                    assert!(h5t::H5Tclose(tid) >= 0);
                    assert!(h5s::H5Sclose(space) >= 0);
                }
            }

            let cpath = CString::new(raw_edges.as_os_str().as_bytes()).unwrap();
            let raw_cases = [
                ("6c", b"l".as_slice(), None, 1, Some(1), n_global as u64),
                (
                    "6d",
                    b"m",
                    Some(crate::COMMIT_MARKER),
                    1,
                    None,
                    n_global as u64,
                ),
                (
                    "6e",
                    &[0xFF, 0xFE],
                    Some(crate::COMMIT_MARKER),
                    5,
                    Some(4),
                    n_global as u64,
                ),
                (
                    "6f",
                    b"o",
                    Some(crate::COMMIT_MARKER),
                    5,
                    Some(4),
                    n_global as u64 + 1,
                ),
            ];
            // SAFETY: serial rank-0 raw fixture creation; every HDF5 handle is closed.
            unsafe {
                let file = h5f::H5Fcreate(
                    cpath.as_ptr(),
                    h5f::H5F_ACC_TRUNC,
                    h5p::H5P_DEFAULT,
                    h5p::H5P_DEFAULT,
                );
                let group = h5g::H5Gcreate2(
                    file,
                    c"/pencil_io_named_v4".as_ptr(),
                    h5p::H5P_DEFAULT,
                    h5p::H5P_DEFAULT,
                    h5p::H5P_DEFAULT,
                );
                for (link, orig_bytes, commit, type_code, width, gdim) in raw_cases {
                    let clink = CString::new(link).unwrap();
                    let space = h5s::H5Screate_simple(1, g.as_ptr(), ptr::null());
                    let dtype = h5t::H5Tcopy(*hdf5_metno::globals::H5T_STD_I32LE);
                    let dset = h5d::H5Dcreate2(
                        group,
                        clink.as_ptr(),
                        dtype,
                        space,
                        h5p::H5P_DEFAULT,
                        h5p::H5P_DEFAULT,
                        h5p::H5P_DEFAULT,
                    );
                    let mut name_buf = orig_bytes.to_vec();
                    name_buf.push(0);
                    let str_tid = h5t::H5Tcopy(*hdf5_metno::globals::H5T_C_S1);
                    assert!(h5t::H5Tset_size(str_tid, name_buf.len()) >= 0);
                    assert!(h5t::H5Tset_cset(str_tid, h5t::H5T_cset_t::H5T_CSET_UTF8) >= 0);
                    assert!(h5t::H5Tset_strpad(str_tid, h5t::H5T_str_t::H5T_STR_NULLTERM) >= 0);
                    let str_space = h5s::H5Screate(h5s::H5S_class_t::H5S_SCALAR);
                    let name_attr = h5a::H5Acreate2(
                        dset,
                        c"pencil_io_original_name".as_ptr(),
                        str_tid,
                        str_space,
                        h5p::H5P_DEFAULT,
                        h5p::H5P_DEFAULT,
                    );
                    assert!(h5a::H5Awrite(name_attr, str_tid, name_buf.as_ptr().cast()) >= 0);
                    assert!(h5a::H5Aclose(name_attr) >= 0);
                    assert!(h5s::H5Sclose(str_space) >= 0);
                    assert!(h5t::H5Tclose(str_tid) >= 0);

                    w_u64(dset, c"pencil_io_version", &[4]);
                    if let Some(c) = commit {
                        w_u64(dset, c"pencil_io_commit", &[c]);
                    }
                    w_u64(dset, c"pencil_io_n", &[1]);
                    w_u64(dset, c"pencil_io_type", &[type_code]);
                    if let Some(w) = width {
                        w_u64(dset, c"pencil_io_width", &[w]);
                    }
                    w_u64(dset, c"pencil_io_extra_rank", &[0]);
                    w_u64(dset, c"pencil_io_global_shape", &[gdim]);
                    w_u64(dset, c"pencil_io_writer_grid", &[1]);
                    w_u64(dset, c"pencil_io_writer_permutation", &[0]);

                    assert!(h5d::H5Dclose(dset) >= 0);
                    assert!(h5t::H5Tclose(dtype) >= 0);
                    assert!(h5s::H5Sclose(space) >= 0);
                }
                assert!(h5g::H5Gclose(group) >= 0);
                assert!(h5f::H5Fclose(file) >= 0);
            }
        }
        world.barrier();

        let r_omit_commit = super::read_hdf5_named(&raw_edges, "l", dst.view_mut());
        every_rank(&world, || {
            matches!(
                r_omit_commit,
                Err(NamedIoError::Io(IoError::MetadataMismatch { .. }))
            )
        });
        let r_omit_width = super::read_hdf5_named(&raw_edges, "m", dst.view_mut());
        every_rank(&world, || {
            matches!(
                r_omit_width,
                Err(NamedIoError::Io(IoError::UnsupportedScalar { code: 1 }))
            )
        });
        let r_non_utf8 = super::read_hdf5_named(&raw_edges, "n", dst.view_mut());
        every_rank(&world, || {
            matches!(
                r_non_utf8,
                Err(NamedIoError::Io(IoError::MetadataMismatch {
                    field: "original name"
                }))
            )
        });
        let r_bad_shape = super::read_hdf5_named(&raw_edges, "o", dst.view_mut());
        every_rank(&world, || {
            matches!(
                r_bad_shape,
                Err(NamedIoError::Io(IoError::MetadataMismatch { .. }))
            )
        });
        // Defensive rank_in_range boundary (in read_schema_metadata, matches_view already
        // bounds erank[0] to the caller's ExtraShape rank <= MAX_PROTOCOL_RANK).
        assert!(crate::schema_kernel::rank_in_range(
            crate::MAX_PROTOCOL_RANK as u64
        ));
        assert!(!crate::schema_kernel::rank_in_range(
            crate::MAX_PROTOCOL_RANK as u64 + 1
        ));
    }
    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn hdf5_named_write_collection_protocol_and_wire_calls() {
    use crate::mpi_io::take_agreement_wire_trace;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11f-hdf5-write");
    {
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let raw = comm.as_raw();
        let n_global = size * 2;
        let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [n_global], [0]).unwrap();
        let mut a0 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 0)
                .unwrap();
        let mut a1 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 0)
                .unwrap();
        for i in 0..2 {
            a0.as_mut_slice()[i] = (rank * 2 + i + 1) as i32;
            a1.as_mut_slice()[i] = (100 + rank * 2 + i + 1) as i32;
        }
        let opts = super::Hdf5WriteOptions::default();

        // Empty collection fails after header MIN/MAX u64 5.
        take_agreement_wire_trace();
        let empty: [pencil_array::PencilArrayView<'_, i32, 1, 1>; 0] = [];
        let res = super::write_hdf5_named_collection(
            directory.join("empty.h5"),
            "a",
            comm,
            &empty,
            &opts,
        );
        every_rank(&world, || matches!(res, Err(CollectionIoError::Empty)));
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Header mismatch across ranks fails with CollectiveDescriptorMismatch.
        if size > 1 {
            let views = if rank == 0 {
                vec![a0.view()]
            } else {
                vec![a0.view(), a1.view()]
            };
            take_agreement_wire_trace();
            let res = super::write_hdf5_named_collection(
                directory.join("mismatch.h5"),
                "a",
                comm,
                &views,
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
                )
            });
            assert_eq!(
                take_agreement_wire_trace(),
                [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
            );
        }

        // Invalid name fails at agree_name.
        take_agreement_wire_trace();
        let res = super::write_hdf5_named_collection(
            directory.join("bad_name.h5"),
            "",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
            ]
        );

        // Cross-rank name mismatch (length and >512 B last-byte mismatch) + member incompatibility.
        if size > 1 {
            let name_len = if rank == 0 { "a" } else { "ab" };
            let res = super::write_hdf5_named_collection(
                directory.join("name_len.h5"),
                name_len,
                comm,
                &[a0.view(), a1.view()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectiveDescriptorMismatch
                    )))
                )
            });

            let name_long = if rank == 0 {
                format!("{}a", "x".repeat(599))
            } else {
                format!("{}b", "x".repeat(599))
            };
            let res = super::write_hdf5_named_collection(
                directory.join("name_long.h5"),
                &name_long,
                comm,
                &[a0.view(), a1.view()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectivePrecondition {
                            phase: "named key agreement"
                        }
                    )))
                )
            });
        }
        let a_bad = PencilArray::<i32, 1, 1>::from_elem(
            Arc::clone(&pencil),
            ExtraShape::new([2]).unwrap(),
            0,
        )
        .unwrap();
        let res = super::write_hdf5_named_collection(
            directory.join("incompat.h5"),
            "a",
            comm,
            &[a0.view(), a_bad.view()],
            &opts,
        );
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });

        // Create happy path verifies hex link encoding ("a\x01" -> "6101") and wire trace.
        let created = directory.join("created.h5");
        take_agreement_wire_trace();
        super::write_hdf5_named_collection(&created, "a\x01", comm, &[a0.view(), a1.view()], &opts)
            .unwrap();
        let trace = take_agreement_wire_trace();
        assert!(trace.len() >= 10);
        assert_eq!(trace[0], ("MIN", "u64", 5, raw));
        assert_eq!(trace[1], ("MAX", "u64", 5, raw));
        assert_eq!(trace[2], ("MIN", "i32", 1, raw));
        let mut has_6101 = rank == 0 && serial_hdf5_link_exists(&created, "6101");
        world.process_at_rank(0).broadcast_into(&mut has_6101);
        assert!(has_6101, "expected hex link 6101 for \"a\\x01\"");

        // Exclusive create refuses existing file.
        let excl =
            super::write_hdf5_named_collection(&created, "b", comm, &[a0.view(), a1.view()], &opts);
        every_rank(&world, || excl.is_err());

        // Append on serial raw HDF5 fixture (ZERO pencil-io kernels in setup):
        // duplicate name fails with DuplicateName; fresh name appends link "62".
        let fixture = directory.join("append_fixture.h5");
        let payload: Vec<i32> = (0..(n_global * 2)).map(|i| i as i32).collect();
        if rank == 0 {
            write_serial_named_hdf5_fixture(
                &fixture,
                &[SerialNamedHdf5Spec {
                    link: "61",
                    original_name: "a",
                    version: 4,
                    commit: crate::COMMIT_MARKER,
                    n_rank: 1,
                    type_code: 5,
                    width: 4,
                    extra_rank: 1,
                    extra_shape: &[2],
                    global_shape: &[n_global as u64],
                    c_dims: &[2, n_global as u64],
                    payload_i32: &payload,
                }],
            );
        }
        world.barrier();

        let dup = super::append_hdf5_named_collection(
            &fixture,
            "a",
            comm,
            &[a0.view(), a1.view()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                dup,
                Err(CollectionIoError::Named(NamedIoError::DuplicateName))
            )
        });

        super::append_hdf5_named_collection(&fixture, "b", comm, &[a0.view(), a1.view()], &opts)
            .unwrap();
        if rank == 0 {
            assert!(serial_hdf5_link_exists(&fixture, "61"));
            assert!(serial_hdf5_link_exists(&fixture, "62"));
        }
    }
    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn hdf5_named_read_collection_protocol_and_wire_calls() {
    use crate::mpi_io::take_agreement_wire_trace;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let directory = owned_temp_dir(&world, "pencil-io-11f-hdf5-read");
    {
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let comm = topology.communicator();
        let raw = comm.as_raw();
        let n_global = size * 2;
        let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [n_global], [0]).unwrap();
        let mut d0 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), -888)
                .unwrap();
        let mut d1 =
            PencilArray::<i32, 1, 1>::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), -888)
                .unwrap();
        let opts = super::Hdf5ReadOptions::default();

        // Build serial raw HDF5 collection fixture on rank 0 (ZERO pencil-io kernels).
        let mut payload = Vec::with_capacity(n_global * 2);
        for g in 0..n_global {
            payload.push((20 + g) as i32);
        }
        for g in 0..n_global {
            payload.push((220 + g) as i32);
        }
        let g = [n_global as u64];
        let c_dims = [2u64, n_global as u64];
        let fixture = directory.join("read_collection_fixture.h5");
        if rank == 0 {
            write_serial_named_hdf5_fixture(
                &fixture,
                &[
                    SerialNamedHdf5Spec {
                        link: "61",
                        original_name: "a",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 1,
                        extra_shape: &[2],
                        global_shape: &g,
                        c_dims: &c_dims,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "62",
                        original_name: "wrong",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 1,
                        extra_shape: &[2],
                        global_shape: &g,
                        c_dims: &c_dims,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "63",
                        original_name: "c",
                        version: 4,
                        commit: crate::COMMIT_MARKER,
                        n_rank: 1,
                        type_code: 1,
                        width: 1,
                        extra_rank: 1,
                        extra_shape: &[2],
                        global_shape: &g,
                        c_dims: &c_dims,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "64",
                        original_name: "d",
                        version: 4,
                        commit: crate::INCOMPLETE_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 8,
                        extra_rank: 1,
                        extra_shape: &[2],
                        global_shape: &g,
                        c_dims: &c_dims,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "65",
                        original_name: "e",
                        version: 4,
                        commit: crate::INCOMPLETE_MARKER,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 1,
                        extra_shape: &[2],
                        global_shape: &g,
                        c_dims: &c_dims,
                        payload_i32: &payload,
                    },
                    SerialNamedHdf5Spec {
                        link: "66",
                        original_name: "f",
                        version: 4,
                        commit: 0xBAD0_C0DE,
                        n_rank: 1,
                        type_code: 5,
                        width: 4,
                        extra_rank: 1,
                        extra_shape: &[2],
                        global_shape: &g,
                        c_dims: &c_dims,
                        payload_i32: &payload,
                    },
                ],
            );
        }
        world.barrier();

        // Empty collection -> Empty after header MIN/MAX u64 5.
        take_agreement_wire_trace();
        let mut empty: [pencil_array::PencilArrayViewMut<'_, i32, 1, 1>; 0] = [];
        let res = super::read_hdf5_named_collection(&fixture, "a", comm, &mut empty, &opts);
        every_rank(&world, || matches!(res, Err(CollectionIoError::Empty)));
        assert_eq!(
            take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Header count mismatch -> CollectiveDescriptorMismatch.
        if size > 1 {
            let mut views = if rank == 0 {
                vec![d0.view_mut()]
            } else {
                vec![d0.view_mut(), d1.view_mut()]
            };
            take_agreement_wire_trace();
            let res = super::read_hdf5_named_collection(&fixture, "a", comm, &mut views, &opts);
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
                )
            });
            assert_eq!(
                take_agreement_wire_trace(),
                [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
            );
        }

        // Invalid name -> InvalidName.
        take_agreement_wire_trace();
        let res = super::read_hdf5_named_collection(
            &fixture,
            "",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            )
        });
        assert_eq!(
            take_agreement_wire_trace(),
            [
                ("MIN", "u64", 5, raw),
                ("MAX", "u64", 5, raw),
                ("MIN", "i32", 1, raw),
            ]
        );

        // Cross-rank name mismatch (length and >512 B last-byte mismatch) + member incompatibility.
        if size > 1 {
            let name_len = if rank == 0 { "a" } else { "ab" };
            let res = super::read_hdf5_named_collection(
                &fixture,
                name_len,
                comm,
                &mut [d0.view_mut(), d1.view_mut()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectiveDescriptorMismatch
                    )))
                )
            });

            let name_long = if rank == 0 {
                format!("{}a", "x".repeat(599))
            } else {
                format!("{}b", "x".repeat(599))
            };
            let res = super::read_hdf5_named_collection(
                &fixture,
                &name_long,
                comm,
                &mut [d0.view_mut(), d1.view_mut()],
                &opts,
            );
            every_rank(&world, || {
                matches!(
                    res,
                    Err(CollectionIoError::Named(NamedIoError::Io(
                        IoError::CollectivePrecondition {
                            phase: "named key agreement"
                        }
                    )))
                )
            });
        }
        let mut d_bad = PencilArray::<i32, 1, 1>::from_elem(
            Arc::clone(&pencil),
            ExtraShape::new([2]).unwrap(),
            -888,
        )
        .unwrap();
        let res = super::read_hdf5_named_collection(
            &fixture,
            "a",
            comm,
            &mut [d0.view_mut(), d_bad.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });

        // Missing link -> NotFound.
        let res = super::read_hdf5_named_collection(
            &fixture,
            "missing",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Named(NamedIoError::NotFound)))
        });

        // Wrong original name -> MetadataMismatch.
        let res = super::read_hdf5_named_collection(
            &fixture,
            "b",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                inner_io(res.as_ref().unwrap_err()),
                Some(IoError::MetadataMismatch {
                    field: "original name"
                })
            )
        });

        // Retired scalar -> UnsupportedScalar.
        let res = super::read_hdf5_named_collection(
            &fixture,
            "c",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                inner_io(res.as_ref().unwrap_err()),
                Some(IoError::UnsupportedScalar { .. })
            )
        });

        // F18/N5 (width mismatch + INCOMPLETE_MARKER) -> MetadataMismatch.
        let res = super::read_hdf5_named_collection(
            &fixture,
            "d",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                inner_io(res.as_ref().unwrap_err()),
                Some(IoError::MetadataMismatch { .. })
            )
        });

        // Matching scalars + INCOMPLETE_MARKER -> IncompleteFile.
        let res = super::read_hdf5_named_collection(
            &fixture,
            "e",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                inner_io(res.as_ref().unwrap_err()),
                Some(IoError::IncompleteFile)
            )
        });

        // Matching scalars + invalid commit -> InvalidFile.
        let res = super::read_hdf5_named_collection(
            &fixture,
            "f",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        );
        every_rank(&world, || {
            matches!(
                inner_io(res.as_ref().unwrap_err()),
                Some(IoError::InvalidFile { .. })
            )
        });
        assert_eq!(d0.as_slice(), &[-888, -888]);
        assert_eq!(d1.as_slice(), &[-888, -888]);

        // Happy path decodes both members and records wire trace.
        take_agreement_wire_trace();
        super::read_hdf5_named_collection(
            &fixture,
            "a",
            comm,
            &mut [d0.view_mut(), d1.view_mut()],
            &opts,
        )
        .unwrap();
        let trace = take_agreement_wire_trace();
        assert!(trace.len() >= 10);
        assert_eq!(trace[0], ("MIN", "u64", 5, raw));
        assert_eq!(trace[1], ("MAX", "u64", 5, raw));
        assert_eq!(trace[2], ("MIN", "i32", 1, raw));
        for op in ["MIN", "MAX"] {
            assert_eq!(
                trace
                    .iter()
                    .filter(|&&(o, ty, n, _)| (o, ty, n) == (op, "u8", 8))
                    .count(),
                10
            );
        }
        assert_eq!(
            d0.as_slice(),
            &[(20 + rank * 2) as i32, (20 + rank * 2 + 1) as i32]
        );
        assert_eq!(
            d1.as_slice(),
            &[(220 + rank * 2) as i32, (220 + rank * 2 + 1) as i32]
        );
    }
    cleanup_owned_temp_dir(&world, &directory);
}

// #445 11b1+8d2: direct-entry tests with raw fixtures (no pencil-io kernels in
// setup) for collective_state, scan_file_bounded/failure_status, isolated
// collection Checks.run entries, and shared helpers for tree.rs direct tests.

#[cfg(feature = "parallel-hdf5")]
pub(crate) fn owned_temp_dir_11b1(
    world: &mpi::topology::SimpleCommunicator,
    prefix: &str,
) -> std::path::PathBuf {
    owned_temp_dir(world, prefix)
}

#[cfg(feature = "parallel-hdf5")]
pub(crate) fn cleanup_owned_temp_dir_11b1(world: &mpi::topology::SimpleCommunicator, path: &Path) {
    cleanup_owned_temp_dir(world, path);
}

#[cfg(feature = "parallel-hdf5")]
pub(crate) fn root_status_11b1(
    world: &mpi::topology::SimpleCommunicator,
    action: impl FnOnce() -> Result<(), String>,
) {
    root_status(world, action);
}

#[cfg(feature = "parallel-hdf5")]
pub(crate) fn every_rank_11b1(
    world: &mpi::topology::SimpleCommunicator,
    ok: impl FnOnce() -> bool,
) {
    every_rank(world, ok);
}

fn raw_v4_mpi_file(
    global: &[u64],
    extra: &[u64],
    grid: &[u64],
    perm: &[u64],
    type_code: u64,
    width: u64,
    payload: &[u8],
) -> Vec<u8> {
    let payload_offset =
        96u64 + ((global.len() + extra.len() + grid.len() + perm.len()) as u64) * 8;
    let mut out = Vec::with_capacity(payload_offset as usize + payload.len());
    out.extend_from_slice(b"PENCILIO");
    for w in [
        4u64,
        payload_offset,
        crate::COMMIT_MARKER,
        global.len() as u64,
        type_code,
        width,
        extra.len() as u64,
        payload_offset,
        payload.len() as u64,
        grid.len() as u64,
        0,
    ] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in global.iter().chain(extra).chain(grid).chain(perm) {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(payload);
    out
}

#[allow(clippy::type_complexity)]
fn raw_v4_named_mpi_file(records: &[(&[u8], u64, u64, &[u64], &[u64], &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PIONAM04");
    for w in [4u64, 32, 0] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &(name, typ, width, global, extra, payload) in records {
        let meta_len = (2 + global.len() + extra.len()) as u64 * 8;
        let total_len = 72u64 + name.len() as u64 + meta_len + payload.len() as u64 + 8;
        out.extend_from_slice(b"PIOREC04");
        for w in [
            4u64,
            name.len() as u64,
            meta_len,
            payload.len() as u64,
            total_len,
            typ,
            width,
            0,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(name);
        out.extend_from_slice(&(global.len() as u64).to_le_bytes());
        out.extend_from_slice(&(extra.len() as u64).to_le_bytes());
        for &w in global.iter().chain(extra) {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(payload);
        out.extend_from_slice(&crate::COMMIT_MARKER.to_le_bytes());
    }
    out
}

#[cfg(feature = "parallel-hdf5")]
pub(crate) fn raw_h5_u64_attr(
    ds: &hdf5_metno::Dataset,
    name: &str,
    vals: &[u64],
) -> Result<(), String> {
    let _ = ds.delete_attr(name);
    if vals.len() == 1 {
        let a = ds
            .new_attr::<u64>()
            .create(name)
            .map_err(|e| e.to_string())?;
        a.as_writer()
            .write_scalar(&vals[0])
            .map_err(|e| e.to_string())
    } else {
        let a = ds
            .new_attr::<u64>()
            .shape(vals.len())
            .create(name)
            .map_err(|e| e.to_string())?;
        a.as_writer().write_raw(vals).map_err(|e| e.to_string())
    }
}

#[cfg(feature = "parallel-hdf5")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_h5_write_v4_dataset(
    group: &hdf5_metno::Group,
    name: &str,
    global: &[u64],
    extra: &[u64],
    grid: &[u64],
    perm: &[u64],
    data: &[f64],
    original_name: Option<&[u8]>,
) -> Result<hdf5_metno::Dataset, String> {
    let native_shape: Vec<usize> = global
        .iter()
        .chain(extra)
        .rev()
        .map(|&d| d as usize)
        .collect();
    let ds = group
        .new_dataset::<f64>()
        .shape(native_shape)
        .create(name)
        .map_err(|e| e.to_string())?;
    ds.as_writer().write_raw(data).map_err(|e| e.to_string())?;
    raw_h5_u64_attr(&ds, "pencil_io_version", &[4])?;
    raw_h5_u64_attr(&ds, "pencil_io_commit", &[crate::COMMIT_MARKER])?;
    raw_h5_u64_attr(&ds, "pencil_io_n", &[global.len() as u64])?;
    raw_h5_u64_attr(&ds, "pencil_io_type", &[10])?;
    raw_h5_u64_attr(&ds, "pencil_io_width", &[8])?;
    raw_h5_u64_attr(&ds, "pencil_io_extra_rank", &[extra.len() as u64])?;
    if !extra.is_empty() {
        raw_h5_u64_attr(&ds, "pencil_io_extra_shape", extra)?;
    }
    raw_h5_u64_attr(&ds, "pencil_io_global_shape", global)?;
    raw_h5_u64_attr(&ds, "pencil_io_writer_grid", grid)?;
    raw_h5_u64_attr(&ds, "pencil_io_writer_permutation", perm)?;
    if let Some(orig) = original_name {
        // Match `hdf5_io::write_original_name`: scalar fixed-size `H5T_C_S1` of `len + 1` bytes.
        let mut buf = Vec::with_capacity(orig.len() + 1);
        buf.extend_from_slice(orig);
        buf.push(0);
        // SAFETY: `ds.id()` is a live HDF5 dataset handle owned by this function; `H5T_C_S1` is an
        // initialized global predefined type; `ty`, `sp`, and `attr` are checked `>= 0` before use
        // and closed in reverse order before returning; `buf` holds `orig.len() + 1` valid
        // NUL-terminated bytes matching `H5Tset_size(ty, buf.len())` for the scalar `H5Awrite`.
        unsafe {
            let ty = hdf5_metno_sys::h5t::H5Tcopy(*hdf5_metno_sys::h5t::H5T_C_S1);
            assert!(ty >= 0);
            assert!(hdf5_metno_sys::h5t::H5Tset_size(ty, buf.len()) >= 0);
            assert!(
                hdf5_metno_sys::h5t::H5Tset_strpad(
                    ty,
                    hdf5_metno_sys::h5t::H5T_str_t::H5T_STR_NULLTERM
                ) >= 0
            );
            assert!(
                hdf5_metno_sys::h5t::H5Tset_cset(
                    ty,
                    hdf5_metno_sys::h5t::H5T_cset_t::H5T_CSET_UTF8
                ) >= 0
            );
            let sp = hdf5_metno_sys::h5s::H5Screate(hdf5_metno_sys::h5s::H5S_class_t::H5S_SCALAR);
            assert!(sp >= 0);
            let attr = hdf5_metno_sys::h5a::H5Acreate2(
                ds.id(),
                c"pencil_io_original_name".as_ptr(),
                ty,
                sp,
                hdf5_metno_sys::h5p::H5P_DEFAULT,
                hdf5_metno_sys::h5p::H5P_DEFAULT,
            );
            assert!(attr >= 0);
            assert!(hdf5_metno_sys::h5a::H5Awrite(attr, ty, buf.as_ptr().cast()) >= 0);
            assert!(hdf5_metno_sys::h5a::H5Aclose(attr) >= 0);
            assert!(hdf5_metno_sys::h5s::H5Sclose(sp) >= 0);
            assert!(hdf5_metno_sys::h5t::H5Tclose(ty) >= 0);
        }
    }
    Ok(ds)
}

#[cfg(feature = "parallel-hdf5")]
pub(crate) fn raw_hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn collective_state_protocol_and_wire_calls() {
    use crate::mpi_io::{collective_state, take_collective_state_wire_trace};

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();
    let raw = world.as_raw();
    let expected_wire = [("MIN", "i32", 1, raw), ("MAX", "i32", 1, raw)];

    take_collective_state_wire_trace();
    assert_eq!(collective_state(&world, true), (true, false));
    assert_eq!(take_collective_state_wire_trace(), expected_wire);

    assert_eq!(collective_state(&world, false), (false, false));
    assert_eq!(take_collective_state_wire_trace(), expected_wire);

    if size > 1 {
        assert_eq!(collective_state(&world, rank == 0), (false, true));
        assert_eq!(take_collective_state_wire_trace(), expected_wire);

        assert_eq!(collective_state(&world, rank != 0), (false, true));
        assert_eq!(take_collective_state_wire_trace(), expected_wire);
    }
}

#[test]
fn named_check_append_target_reports_errors_in_order() {
    use crate::named_mpi::{Rec, RecordError, check_append_target};

    let records = vec![Rec {
        name: b"alpha".to_vec(),
        typ: 10,
        width: 8,
        global: vec![4],
        extra: vec![],
        payload_offset: 128,
    }];
    assert!(matches!(
        check_append_target((records.clone(), 160, 161), "alpha", Some(1)),
        Err(RecordError::Named(NamedIoError::InvalidTail))
    ));
    assert!(matches!(
        check_append_target((records.clone(), 160, 160), "alpha", Some(1)),
        Err(RecordError::Named(NamedIoError::DuplicateName))
    ));
    assert!(matches!(
        check_append_target((records.clone(), 160, 160), "beta", Some(1)),
        Err(RecordError::Io(IoError::SizeLimit {
            what: "session records"
        }))
    ));
    assert!(matches!(
        check_append_target((records, 160, 160), "beta", None),
        Ok(160)
    ));
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn named_scan_file_bounded_direct() {
    use crate::ffi;
    use crate::mpi_io::FileOpenMode;
    use crate::named_mpi::{ScanFault, scan_file_bounded, set_catalog_chunk_bytes, set_scan_fault};
    use std::ffi::CString;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let directory = owned_temp_dir(&world, "pencil-io-11b1-scan-bounded-direct");

    let run_scan = |path: &std::path::Path, max_records: usize| {
        let cpath = CString::new(path.to_str().expect("utf8 path")).expect("cstr path");
        let mut file =
            ffi::file_open(comm.as_raw(), &cpath, FileOpenMode::Read, None).expect("raw MPI open");
        let res = scan_file_bounded(comm, file, max_records);
        assert_eq!(ffi::file_close(&mut file), ffi::MPI_SUCCESS as i32);
        res
    };

    let payload = [0u8; 32];
    let valid_path = directory.join("valid.pio");
    let valid_bytes = raw_v4_named_mpi_file(&[
        (b"alpha", 10, 8, &[4], &[], &payload),
        (b"beta", 10, 8, &[4], &[], &payload),
    ]);
    root_status(&world, || {
        std::fs::write(&valid_path, &valid_bytes).map_err(|e| e.to_string())
    });
    world.barrier();

    // Direct call to `scan_file_bounded` (no preliminary `agree_path` / `open_named`).
    let (records, tail, fsize) = run_scan(&valid_path, 10).unwrap();
    every_rank(&world, || {
        records.len() == 2
            && records[0].name == b"alpha"
            && records[1].name == b"beta"
            && tail == valid_bytes.len()
            && fsize == valid_bytes.len()
    });

    // Multi-chunk catalog broadcast exercises catalog_chunk_count > 1 and all decode/report kernels.
    set_catalog_chunk_bytes(24);
    let (records_mc, tail_mc, size_mc) = run_scan(&valid_path, 10).unwrap();
    set_catalog_chunk_bytes(1 << 30);
    every_rank(&world, || {
        records_mc.len() == 2 && tail_mc == valid_bytes.len() && size_mc == valid_bytes.len()
    });

    // max_records = 1 triggers STATUS_RECORD_LIMIT -> failure_status -> SizeLimit("catalog dataset count").
    let lim = run_scan(&valid_path, 1);
    every_rank(&world, || {
        matches!(
            lim,
            Err(NamedIoError::Io(IoError::SizeLimit {
                what: "catalog dataset count"
            }))
        )
    });

    // Bad container header magic -> STATUS_CONTAINER_HEADER -> InvalidFile("named container header").
    let bad_hdr = directory.join("bad_hdr.pio");
    root_status(&world, || {
        std::fs::write(&bad_hdr, [0u8; 32]).map_err(|e| e.to_string())
    });
    world.barrier();
    let hdr_err = run_scan(&bad_hdr, 10);
    every_rank(&world, || {
        matches!(
            hdr_err,
            Err(NamedIoError::Io(IoError::InvalidFile {
                reason: "named container header"
            }))
        )
    });

    // Retired v4 scalar (i8 code 1 width 1) -> STATUS_UNSUPPORTED_SCALAR | 1 -> UnsupportedScalar { code: 1 }.
    let retired_path = directory.join("retired.pio");
    let retired_bytes = raw_v4_named_mpi_file(&[(b"old", 1, 1, &[4], &[], &[0u8; 4])]);
    root_status(&world, || {
        std::fs::write(&retired_path, &retired_bytes).map_err(|e| e.to_string())
    });
    world.barrier();
    let ret_err = run_scan(&retired_path, 10);
    every_rank(&world, || {
        matches!(
            ret_err,
            Err(NamedIoError::Io(IoError::UnsupportedScalar { code: 1 }))
        )
    });

    // Fault injection exercises every failure_status phase + report broadcast / preparation / chunk / decode gates.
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
        every_rank(&world, || {
            matches!(
                res,
                Err(NamedIoError::Io(IoError::CollectivePrecondition { phase }))
                    if phase == expected_phase
            )
        });
    }
    if size > 1 {
        for (fault, expected_phase) in [
            (ScanFault::ReceiveAllocation, "named catalog preparation"),
            (ScanFault::Decode, "named catalog decode"),
        ] {
            set_scan_fault(fault);
            let res = run_scan(&valid_path, 10);
            set_scan_fault(ScanFault::None);
            every_rank(&world, || {
                matches!(
                    res,
                    Err(NamedIoError::Io(IoError::CollectivePrecondition { phase }))
                        if phase == expected_phase
                )
            });
        }
    }

    cleanup_owned_temp_dir(&world, &directory);
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn collection_checks_run_anon_mpi() {
    use crate::collections::STAGING_CALLS;
    use crate::mpi_io::LocalByteLimitGuard;
    use crate::{CollectionIoError, read_mpi_collection};
    use pencil_array::PencilArrayViewMut;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1-coll-anon-mpi");

    let vals: Vec<f64> = (0..32).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mpi_path = directory.join("anon_coll.pio");
    let mpi_bytes = raw_v4_mpi_file(&[4, 4], &[2], &[size as u64], &[0, 1], 10, 8, &payload);
    root_status(&world, || {
        std::fs::write(&mpi_path, &mpi_bytes).map_err(|e| e.to_string())
    });
    world.barrier();

    let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
    every_rank(&world, || {
        matches!(
            read_mpi_collection(&mpi_path, comm, &mut empty),
            Err(CollectionIoError::Empty)
        )
    });

    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -1.0).unwrap();

    if size > 1 {
        let rank = world.rank();
        let raw = comm.as_raw();
        crate::mpi_io::take_agreement_wire_trace();
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_mpi_collection(&mpi_path, comm, &mut one)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_mpi_collection(&mpi_path, comm, &mut two)
        };
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            crate::mpi_io::take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Divergent file paths across ranks reject in descriptor_agreement with 0 staging calls.
        let before_staging = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.pio" } else { "b.pio" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_mpi_collection(&alt_path, comm, &mut views);
        let after_staging = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank(&world, || {
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after_staging == before_staging
        });
    }
    {
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_mpi_collection(&mpi_path, comm, &mut views);
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });
    }
    {
        let _guard = (world.rank() == 0).then(|| LocalByteLimitGuard::new(0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_collection(&mpi_path, comm, &mut views);
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Io(IoError::SizeLimit { .. })))
        });
    }
    {
        let mut views = [a0.view_mut(), a1.view_mut()];
        read_mpi_collection(&mpi_path, comm, &mut views).unwrap();
    }
    every_rank(&world, || {
        a0.as_slice().iter().all(|&x| x >= 1.0) && a1.as_slice().iter().all(|&x| x >= 9.0)
    });

    cleanup_owned_temp_dir(&world, &directory);
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn collection_checks_run_named_mpi() {
    use crate::collections::STAGING_CALLS;
    use crate::mpi_io::LocalByteLimitGuard;
    use crate::{CollectionIoError, MpiIoOptions, read_mpi_named_collection};
    use pencil_array::PencilArrayViewMut;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1-coll-named-mpi");

    let vals: Vec<f64> = (0..32).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let named_path = directory.join("named_coll.pio");
    let named_bytes = raw_v4_named_mpi_file(&[(b"pair", 10, 8, &[4, 4], &[2], &payload)]);
    root_status(&world, || {
        std::fs::write(&named_path, &named_bytes).map_err(|e| e.to_string())
    });
    world.barrier();

    let opts = MpiIoOptions::default();
    let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
    every_rank(&world, || {
        matches!(
            read_mpi_named_collection(&named_path, "pair", comm, &mut empty, &opts),
            Err(CollectionIoError::Empty)
        )
    });

    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -1.0).unwrap();

    if size > 1 {
        let rank = world.rank();
        let raw = comm.as_raw();
        crate::mpi_io::take_agreement_wire_trace();
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_mpi_named_collection(&named_path, "pair", comm, &mut one, &opts)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_mpi_named_collection(&named_path, "pair", comm, &mut two, &opts)
        };
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            crate::mpi_io::take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        let before_staging = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.pio" } else { "b.pio" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_mpi_named_collection(&alt_path, "pair", comm, &mut views, &opts);
        let after_staging = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank(&world, || {
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after_staging == before_staging
        });
    }
    {
        let mut views = [a0.view_mut(), a1.view_mut()];
        let bad = read_mpi_named_collection(&named_path, "", comm, &mut views, &opts);
        every_rank(&world, || {
            matches!(
                bad,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            )
        });
    }
    {
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &opts);
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });
    }
    {
        let _guard = (world.rank() == 0).then(|| LocalByteLimitGuard::new(0));
        let mut views = [a0.view_mut(), a1.view_mut()];
        let res = read_mpi_named_collection(&named_path, "pair", comm, &mut views, &opts);
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Io(IoError::SizeLimit { .. })))
        });
    }
    {
        let mut views = [a0.view_mut(), a1.view_mut()];
        read_mpi_named_collection(&named_path, "pair", comm, &mut views, &opts).unwrap();
    }
    every_rank(&world, || {
        a0.as_slice().iter().all(|&x| x >= 1.0) && a1.as_slice().iter().all(|&x| x >= 9.0)
    });

    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn collection_checks_run_anon_hdf5() {
    use crate::collections::STAGING_CALLS;
    use crate::{CollectionIoError, read_hdf5_collection};
    use pencil_array::PencilArrayViewMut;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1-coll-anon-h5");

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

    let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
    every_rank(&world, || {
        matches!(
            read_hdf5_collection(&h5_anon, comm, &mut empty),
            Err(CollectionIoError::Empty)
        )
    });

    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -1.0).unwrap();

    if size > 1 {
        let rank = world.rank();
        let raw = comm.as_raw();
        crate::mpi_io::take_agreement_wire_trace();
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_hdf5_collection(&h5_anon, comm, &mut one)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_hdf5_collection(&h5_anon, comm, &mut two)
        };
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            crate::mpi_io::take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        // Divergent file paths across ranks reject in descriptor_agreement with 0 staging calls.
        let before_staging = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.h5" } else { "b.h5" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_hdf5_collection(&alt_path, comm, &mut views);
        let after_staging = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank(&world, || {
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after_staging == before_staging
        });
    }
    {
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_hdf5_collection(&h5_anon, comm, &mut views);
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });
    }
    {
        let mut views = [a0.view_mut(), a1.view_mut()];
        read_hdf5_collection(&h5_anon, comm, &mut views).unwrap();
    }
    every_rank(&world, || {
        a0.as_slice().iter().all(|&x| x >= 1.0) && a1.as_slice().iter().all(|&x| x >= 9.0)
    });

    cleanup_owned_temp_dir(&world, &directory);
}

#[cfg(feature = "parallel-hdf5")]
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn collection_checks_run_named_hdf5() {
    use crate::collections::STAGING_CALLS;
    use crate::{CollectionIoError, Hdf5ReadOptions, read_hdf5_named_collection};
    use pencil_array::PencilArrayViewMut;
    use std::sync::Arc;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let comm = topology.communicator();
    let pencil = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();
    let extra = ExtraShape::scalar();
    let extra_other = ExtraShape::new([1]).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-11b1-coll-named-h5");

    let vals: Vec<f64> = (0..32).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let h5_named = directory.join("named_coll.h5");
    root_status(&world, || {
        let f2 = hdf5_metno::File::create(&h5_named).map_err(|e| e.to_string())?;
        let g2 = f2
            .create_group("pencil_io_named_v4")
            .map_err(|e| e.to_string())?;
        let link = raw_hex_encode(b"pair");
        raw_h5_write_v4_dataset(
            &g2,
            &link,
            &[4, 4],
            &[2],
            &[size as u64],
            &[0, 1],
            &vals,
            Some(b"pair"),
        )?;
        f2.close().map_err(|e| e.to_string())
    });
    world.barrier();

    let h5_opts = Hdf5ReadOptions::default();
    let mut empty: [PencilArrayViewMut<'_, f64, 2, 1>; 0] = [];
    every_rank(&world, || {
        matches!(
            read_hdf5_named_collection(&h5_named, "pair", comm, &mut empty, &h5_opts),
            Err(CollectionIoError::Empty)
        )
    });

    let mut a0 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a1 =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra.clone(), -1.0).unwrap();
    let mut a_bad =
        PencilArray::<f64, 2, 1>::from_elem(Arc::clone(&pencil), extra_other, -1.0).unwrap();

    if size > 1 {
        let rank = world.rank();
        let raw = comm.as_raw();
        crate::mpi_io::take_agreement_wire_trace();
        let res = if rank == 0 {
            let mut one = [a0.view_mut()];
            read_hdf5_named_collection(&h5_named, "pair", comm, &mut one, &h5_opts)
        } else {
            let mut two = [a0.view_mut(), a1.view_mut()];
            read_hdf5_named_collection(&h5_named, "pair", comm, &mut two, &h5_opts)
        };
        every_rank(&world, || {
            matches!(
                res,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            )
        });
        assert_eq!(
            crate::mpi_io::take_agreement_wire_trace(),
            [("MIN", "u64", 5, raw), ("MAX", "u64", 5, raw)]
        );

        let before_staging = STAGING_CALLS.with(std::cell::Cell::get);
        let alt_path = directory.join(if rank == 0 { "a.h5" } else { "b.h5" });
        let mut views = [a0.view_mut(), a1.view_mut()];
        let div = read_hdf5_named_collection(&alt_path, "pair", comm, &mut views, &h5_opts);
        let after_staging = STAGING_CALLS.with(std::cell::Cell::get);
        every_rank(&world, || {
            matches!(
                div,
                Err(CollectionIoError::Io(IoError::CollectiveDescriptorMismatch))
            ) && after_staging == before_staging
        });
    }
    {
        let mut views = [a0.view_mut(), a1.view_mut()];
        let bad = read_hdf5_named_collection(&h5_named, "", comm, &mut views, &h5_opts);
        every_rank(&world, || {
            matches!(
                bad,
                Err(CollectionIoError::Named(NamedIoError::InvalidName))
            )
        });
    }
    {
        let mut views = [a0.view_mut(), a_bad.view_mut()];
        let res = read_hdf5_named_collection(&h5_named, "pair", comm, &mut views, &h5_opts);
        every_rank(&world, || {
            matches!(res, Err(CollectionIoError::Incompatible { index: 1 }))
        });
    }
    {
        let mut views = [a0.view_mut(), a1.view_mut()];
        read_hdf5_named_collection(&h5_named, "pair", comm, &mut views, &h5_opts).unwrap();
    }
    every_rank(&world, || {
        a0.as_slice().iter().all(|&x| x >= 1.0) && a1.as_slice().iter().all(|&x| x >= 9.0)
    });

    cleanup_owned_temp_dir(&world, &directory);
}

fn every_rank_step<C: CommunicatorCollectives>(world: &C, label: &str, holds: bool) {
    if !holds {
        eprintln!("rank {} FAILED step: {label}", world.rank());
    }
    let mut all_ok = 0u8;
    world.all_reduce_into(
        &u8::from(holds),
        &mut all_ok,
        mpi::collective::SystemOperation::logical_and(),
    );
    assert_eq!(all_ok, 1, "per-rank expectation failed at step: {label}");
}

#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn v1_catalog_protocol_alloc_and_native_failures() {
    use crate::mpi_io::{AgreementWireCall, take_agreement_wire_trace};
    use crate::mpi_preflight_tests::{
        with_injected_allocation_failure, with_injected_nth_allocation_failure,
    };
    use crate::{CatalogError, ScalarType, read_mpi_catalog};
    use std::mem::size_of;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let rank = world.rank() as usize;
    let size = world.size() as usize;
    let dir = support::owned_temp_dir(&world, "v1-catalog-11g");

    // Build a valid v1 dataset directly on rank 0 (no `write_mpi` call):
    // N=19, E=11, G=7, ranks=size, f64 (code=10, width=8).
    // Header len = 96 + (2*19 + 11 + 7)*8 = 544 bytes.
    // Every `decode_v1_catalog` reservation uses `u64` elements (`size_of::<u64>() == 8`)
    // and avoids powers of two (path/CString/Vec growth) and 512B chunk buffers:
    //   prefix = 96 B, full header = 544 B,
    //   global = 19 * size_of::<u64>() = 152 B (1st match),
    //   extra = 11 * size_of::<u64>() = 88 B,
    //   writer_grid = 7 * size_of::<u64>() = 56 B,
    //   writer_permutation = 19 * size_of::<u64>() = 152 B (2nd match),
    //   provenance = (7 + 19) * size_of::<u64>() = 208 B.
    let mut global = [1usize; 19];
    global[0] = 2 * size;
    global[1] = 2;
    let mut extra = [1usize; 11];
    extra[0] = 2;
    let mut grid = [1usize; 7];
    grid[0] = size;
    let perm: [usize; 19] = std::array::from_fn(|i| i);
    let expected_hl = 96 + (2 * global.len() + extra.len() + grid.len()) * size_of::<u64>();
    assert_eq!(expected_hl, 544);
    let payload_bytes = global.iter().product::<usize>() * extra.iter().product::<usize>() * 8;

    let build_v1 = |header_len: u64,
                    payload_len: u64,
                    code: u64,
                    width: u64,
                    n: u64,
                    extra_rank: u64,
                    grid_rank: u64,
                    commit: u64,
                    reserved: u64,
                    perm_override: Option<[usize; 19]>,
                    grid_override: Option<[usize; 7]>,
                    total_bytes: usize|
     -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PENCILIO");
        for w in [
            4u64,       // FORMAT_VERSION
            header_len, // 16: header_len
            if commit == 1 {
                crate::COMMIT_MARKER
            } else {
                crate::INCOMPLETE_MARKER
            }, // 24: commit
            n,          // 32: n
            code,       // 40: type_code
            width,      // 48: width
            extra_rank, // 56: extra_rank
            header_len, // 64: payload_offset
            payload_len, // 72: payload_bytes
            grid_rank,  // 80: grid_rank
            reserved,   // 88: reserved
        ] {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(buf.len(), 96);
        for &d in &global {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &d in &extra {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &d in &grid_override.unwrap_or(grid) {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &d in &perm_override.unwrap_or(perm) {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.resize(total_bytes, 0);
        buf
    };

    let write_fixture = |name: &str, bytes: &[u8]| -> std::path::PathBuf {
        let path = dir.join(name);
        if rank == 0 {
            std::fs::write(&path, bytes).expect("write v1 fixture");
        }
        world.barrier();
        path
    };

    {
        let topo = MpiTopology::new(&world, [size]).unwrap();
        let comm = topo.communicator();
        let raw_comm = comm.as_raw();

        // 1. Happy path + exact stage-ordered wire-call trace pinning.
        let valid_bytes = build_v1(
            expected_hl as u64,
            payload_bytes as u64,
            ScalarType::F64.code(),
            8,
            19,
            11,
            7,
            1,
            0,
            None,
            None,
            expected_hl + payload_bytes,
        );
        let valid_path = write_fixture("valid.v1", &valid_bytes);
        let path_len = valid_path.as_os_str().as_encoded_bytes().len();
        take_agreement_wire_trace();
        let info = read_mpi_catalog(&valid_path, comm).expect("valid v1 catalog must succeed");
        let trace = take_agreement_wire_trace();
        every_rank_step(&world, "v1_catalog:1_happy_info", {
            info.len() == 1
                && info[0].name.is_none()
                && info[0].scalar_type == ScalarType::F64
                && info[0].global_shape == global.map(|x| x as u64)
                && info[0].extra_shape == extra.map(|x| x as u64)
                && info[0].provenance.len() == (grid.len() + global.len()) * size_of::<u64>()
        });
        // Pin exact stage-ordered wire calls on `raw_comm`:
        //   1) catalog_header: agree_values(5 u64)
        //   2) agree_path: valid_path (MIN i32 1), len (MIN/MAX u64 1),
        //      agree_bytes(path): len (MIN/MAX u64 1) + content (MIN/MAX u8 path_len)
        //   3) open_file: dup (MIN i32 1), open (MIN i32 1), errhandler (MIN i32 1)
        //   4) file_get_size (MIN i32 1) + agree_bytes(size: len + 8 u8)
        //   5) read_at(0, 96): alloc (MIN i32 1) + read (MIN i32 1)
        //   6) read_at(0, 544): alloc (MIN i32 1) + read (MIN i32 1)
        //   7) closing catalog result validation (MIN i32 1)
        let expected_trace: Vec<AgreementWireCall> = vec![
            ("MIN", "u64", 5, raw_comm),
            ("MAX", "u64", 5, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "u8", path_len, raw_comm),
            ("MAX", "u8", path_len, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "u8", 8, raw_comm),
            ("MAX", "u8", 8, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
        ];
        every_rank_step(
            &world,
            &format!("v1_catalog:1_wire_trace got={trace:?}"),
            trace == expected_trace,
        );

        // 1a. Catalog operation mismatch on a shared nonexistent path exercises `values_equal_u64`
        //     inside `catalog_header` -> `agree_values` with equal-length buffers on all ranks.
        if size > 1 {
            let missing_op_path = dir.join("missing-op-mismatch.v1");
            let res = if rank == 0 {
                read_mpi_catalog(&missing_op_path, comm)
            } else {
                crate::catalog::read_mpi_named_catalog(&missing_op_path, comm)
            };
            every_rank_step(
                &world,
                &format!("v1_catalog:1a_op_mismatch res={res:?}"),
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
                ),
            );
        }

        // 1b. Path-length mismatch across ranks exercises `values_equal_u64` rejection in `agree_path`.
        if size > 1 {
            let longer_path = dir.join("valid-longer.v1");
            let my_path = if rank == 0 { &valid_path } else { &longer_path };
            let res = read_mpi_catalog(my_path, comm);
            every_rank_step(
                &world,
                &format!("v1_catalog:1b_path_len_mismatch res={res:?}"),
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
                ),
            );
        }

        // 2. V1File.lengthOk + rank-bound defects (all inside read_mpi_catalog).
        let length_cases: [(&str, Vec<u8>); 6] = [
            (
                "decl-short.v1",
                build_v1(
                    88,
                    payload_bytes as u64,
                    ScalarType::F64.code(),
                    8,
                    19,
                    11,
                    7,
                    1,
                    0,
                    None,
                    None,
                    expected_hl + payload_bytes,
                ),
            ),
            (
                "decl-huge.v1",
                build_v1(
                    1024 * 1024 + 8,
                    payload_bytes as u64,
                    ScalarType::F64.code(),
                    8,
                    19,
                    11,
                    7,
                    1,
                    0,
                    None,
                    None,
                    expected_hl + payload_bytes,
                ),
            ),
            (
                "decl-past-eof.v1",
                build_v1(
                    expected_hl as u64,
                    payload_bytes as u64,
                    ScalarType::F64.code(),
                    8,
                    19,
                    11,
                    7,
                    1,
                    0,
                    None,
                    None,
                    160,
                ),
            ),
            (
                "decl-mismatch.v1",
                build_v1(
                    (expected_hl + 8) as u64,
                    payload_bytes as u64,
                    ScalarType::F64.code(),
                    8,
                    19,
                    11,
                    7,
                    1,
                    0,
                    None,
                    None,
                    expected_hl + payload_bytes + 8,
                ),
            ),
            (
                "rank-zero.v1",
                build_v1(
                    expected_hl as u64,
                    payload_bytes as u64,
                    ScalarType::F64.code(),
                    8,
                    0,
                    11,
                    7,
                    1,
                    0,
                    None,
                    None,
                    expected_hl + payload_bytes,
                ),
            ),
            (
                "rank-too-big.v1",
                build_v1(
                    expected_hl as u64,
                    payload_bytes as u64,
                    ScalarType::F64.code(),
                    8,
                    1025,
                    0,
                    7,
                    1,
                    0,
                    None,
                    None,
                    expected_hl + payload_bytes,
                ),
            ),
        ];
        for (name, bytes) in length_cases {
            let p = write_fixture(name, &bytes);
            let res = read_mpi_catalog(&p, comm);
            every_rank_step(&world, &format!("v1_catalog:2_{name}"), {
                matches!(res, Err(CatalogError::Malformed("header bounds")))
            });
        }

        // 3. Prefix shorter than 96 bytes (`v1_prefix_in_file = false`) and 128B all-zero fixture
        //    (identity check precedes declared-length check -> Malformed("header")).
        let short_path = write_fixture("short-95.v1", &[0u8; 95]);
        let res = read_mpi_catalog(&short_path, comm);
        every_rank_step(&world, "v1_catalog:3a_short_95", {
            matches!(res, Err(CatalogError::Malformed("header")))
        });

        let zero_128_path = write_fixture("zero-128.v1", &[0u8; 128]);
        let res = read_mpi_catalog(&zero_128_path, comm);
        every_rank_step(&world, "v1_catalog:3b_zero_128", {
            matches!(res, Err(CatalogError::Malformed("header")))
        });

        // 4. Other v1 header/catalog defects: commit=0, reserved!=0, retired scalar, unknown scalar,
        //    bad perm, bad grid, truncated payload tail.
        let commit0 = write_fixture(
            "commit0.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                19,
                11,
                7,
                0,
                0,
                None,
                None,
                expected_hl + payload_bytes,
            ),
        );
        let res = read_mpi_catalog(&commit0, comm);
        every_rank_step(&world, "v1_catalog:4a_commit0", {
            matches!(res, Err(CatalogError::Malformed("header")))
        });

        let bad_resv = write_fixture(
            "reserved.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                19,
                11,
                7,
                1,
                7,
                None,
                None,
                expected_hl + payload_bytes,
            ),
        );
        let res = read_mpi_catalog(&bad_resv, comm);
        every_rank_step(&world, "v1_catalog:4b_reserved", {
            matches!(res, Err(CatalogError::Malformed("tail")))
        });

        let retired = write_fixture(
            "retired.v1",
            &build_v1(
                expected_hl as u64,
                (payload_bytes / 8) as u64,
                1,
                1,
                19,
                11,
                7,
                1,
                0,
                None,
                None,
                expected_hl + payload_bytes / 8,
            ),
        );
        let res = read_mpi_catalog(&retired, comm);
        every_rank_step(&world, "v1_catalog:4c_retired", {
            matches!(
                res,
                Err(CatalogError::Io(IoError::UnsupportedScalar { code: 1 }))
            )
        });

        let unknown_scalar = write_fixture(
            "unknown-scalar.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                99,
                8,
                19,
                11,
                7,
                1,
                0,
                None,
                None,
                expected_hl + payload_bytes,
            ),
        );
        let res = read_mpi_catalog(&unknown_scalar, comm);
        every_rank_step(&world, "v1_catalog:4d_unknown_scalar", {
            matches!(res, Err(CatalogError::Malformed("type")))
        });

        let mut dup_perm = perm;
        dup_perm[1] = 0;
        let bad_perm = write_fixture(
            "bad-perm.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                19,
                11,
                7,
                1,
                0,
                Some(dup_perm),
                None,
                expected_hl + payload_bytes,
            ),
        );
        let res = read_mpi_catalog(&bad_perm, comm);
        every_rank_step(&world, "v1_catalog:4e_bad_perm", {
            matches!(res, Err(CatalogError::Malformed("shape/grid/permutation")))
        });

        let mut zero_grid = grid;
        zero_grid[0] = 0;
        let bad_grid = write_fixture(
            "bad-grid.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                19,
                11,
                7,
                1,
                0,
                None,
                Some(zero_grid),
                expected_hl + payload_bytes,
            ),
        );
        let res = read_mpi_catalog(&bad_grid, comm);
        every_rank_step(&world, "v1_catalog:4f_bad_grid", {
            matches!(res, Err(CatalogError::Malformed("shape/grid/permutation")))
        });

        let bad_tail = write_fixture(
            "bad-tail.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                19,
                11,
                7,
                1,
                0,
                None,
                None,
                expected_hl + payload_bytes - 1,
            ),
        );
        let res = read_mpi_catalog(&bad_tail, comm);
        every_rank_step(&world, "v1_catalog:4g_bad_tail", {
            matches!(res, Err(CatalogError::Malformed("tail")))
        });

        // 5. File-size disagreement (`agree_bytes` -> CollectiveDescriptorMismatch) on multi-rank.
        if size > 1 {
            crate::ffi::FAIL_GET_SIZE.with(|f| f.set(if rank == 0 { 3 } else { 0 }));
            let res = read_mpi_catalog(&valid_path, comm);
            crate::ffi::FAIL_GET_SIZE.with(|f| f.set(0));
            every_rank_step(&world, "v1_catalog:5_size_mismatch", {
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectiveDescriptorMismatch))
                )
            });
        }

        // 6. Native read failures (Row 4: `trusted:mpi-native`):
        //    6a) `MPI_File_get_size` error on rank 0 -> CollectivePrecondition("MPI_File_get_size").
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(if rank == 0 { 1 } else { 0 }));
        let res = read_mpi_catalog(&valid_path, comm);
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(0));
        every_rank_step(&world, "v1_catalog:6a_get_size_err", {
            matches!(
                res,
                Err(CatalogError::Io(IoError::CollectivePrecondition {
                    phase: "MPI_File_get_size"
                }))
            )
        });

        //    6b) `MPI_File_read_at_all` short prefix read: 95-byte file with GET_SIZE_PLUS_ONE (3)
        //        on ALL ranks so `file_get_size` reports 96 (passes `v1_prefix_in_file`) and
        //        `root_read_broadcast` hits short read 95 != 96 -> CollectivePrecondition("catalog metadata read").
        //        (OpenMPI 5 OMPIO two-phase collective read at n>=4 may zero-pad past EOF and
        //        report count==96, in which case downstream header parsing rejects the zero prefix.)
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(3));
        let res = read_mpi_catalog(&short_path, comm);
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(0));
        every_rank_step(&world, &format!("v1_catalog:6b_short_pfx res={res:?}"), {
            if size <= 2 {
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "catalog metadata read"
                    }))
                )
            } else {
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "catalog metadata read"
                    })) | Err(CatalogError::Malformed("header" | "header bounds"))
                )
            }
        });

        //    6c) `MPI_File_read_at_all` short full-header read: 543-byte file whose prefix declares
        //        544 bytes, with GET_SIZE_PLUS_ONE (3) on ALL ranks -> full header read gets 543 != 544.
        let short_hdr_bytes = build_v1(
            expected_hl as u64,
            payload_bytes as u64,
            ScalarType::F64.code(),
            8,
            19,
            11,
            7,
            1,
            0,
            None,
            None,
            expected_hl - 1,
        );
        let short_hdr_path = write_fixture("short-hdr-543.v1", &short_hdr_bytes);
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(3));
        let res = read_mpi_catalog(&short_hdr_path, comm);
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(0));
        every_rank_step(&world, &format!("v1_catalog:6c_short_hdr res={res:?}"), {
            if size <= 2 {
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "catalog metadata read"
                    }))
                )
            } else {
                matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "catalog metadata read"
                    })) | Err(CatalogError::Malformed("tail" | "shape/grid/permutation"))
                )
            }
        });

        // 7. Heap-allocation failures (Row 3: `dom=alloc-failure`) at EVERY site on rank 0:
        //    7a) Prefix 96B reservation in `read_at(0, 96)`.
        let (res, injected) =
            with_injected_allocation_failure(if rank == 0 { Some(96) } else { None }, || {
                read_mpi_catalog(&valid_path, comm)
            });
        every_rank_step(&world, "v1_catalog:7a_prefix_alloc", {
            (rank != 0 || injected == Some(96))
                && matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "catalog metadata allocation"
                    }))
                )
        });

        //    7b) Full header 544B reservation in `read_at(0, expected_hl)`.
        let (res, injected) = with_injected_allocation_failure(
            if rank == 0 { Some(expected_hl) } else { None },
            || read_mpi_catalog(&valid_path, comm),
        );
        every_rank_step(&world, "v1_catalog:7b_header_alloc", {
            (rank != 0 || injected == Some(expected_hl))
                && matches!(
                    res,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "catalog metadata allocation"
                    }))
                )
        });

        //    7c..7f) All four `read_vec` (`Vec<u64>`) reservations inside `decode_v1_catalog`:
        //      global (19*8=152B, skip=0), extra (11*8=88B, skip=0),
        //      writer_grid (7*8=56B, skip=0), writer_permutation (19*8=152B, skip=1).
        let global_req = global.len() * size_of::<u64>();
        let extra_req = extra.len() * size_of::<u64>();
        let grid_req = grid.len() * size_of::<u64>();
        let perm_req = perm.len() * size_of::<u64>();
        let prov_req = (grid.len() + global.len()) * size_of::<u64>();
        for (label, req, skip) in [
            ("7c_global_alloc", global_req, 0usize),
            ("7d_extra_alloc", extra_req, 0usize),
            ("7e_grid_alloc", grid_req, 0usize),
            ("7f_perm_alloc", perm_req, 1usize),
            ("7h_provenance_alloc", prov_req, 0usize),
        ] {
            let (res, injected) = with_injected_nth_allocation_failure(
                if rank == 0 { Some(req) } else { None },
                skip,
                || read_mpi_catalog(&valid_path, comm),
            );
            every_rank_step(
                &world,
                &format!("v1_catalog:{label} res={res:?} inj={injected:?}"),
                {
                    if rank == 0 {
                        injected == Some(req)
                            && matches!(
                                res,
                                Err(CatalogError::Io(IoError::AllocationFailed { requested }))
                                    if requested == req
                            )
                    } else {
                        matches!(
                            res,
                            Err(CatalogError::Io(IoError::CollectivePrecondition {
                                phase: "catalog result validation"
                            }))
                        )
                    }
                },
            );
        }

        //    7g) Confirm there are exactly 2 reservations of size `152`B (global + perm):
        //        skipping 2 matches succeeds with `injected == None`.
        let (res, injected) = with_injected_nth_allocation_failure(
            if rank == 0 { Some(global_req) } else { None },
            2,
            || read_mpi_catalog(&valid_path, comm),
        );
        every_rank_step(&world, "v1_catalog:7g_exact_two_152b_allocs", {
            res.is_ok() && injected.is_none()
        });
    }

    support::cleanup_owned_temp_dir(&world, &dir);
}

// #445 11g: V1File.read (`proto`, `composed`, `domain=all`) at `mpi_io::read_mpi_inner`,
// using raw fixture bytes so every mutation kill is strictly scoped inside `read_mpi_inner`.
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn v1_read_composed_protocol_and_wire_calls() {
    use crate::ScalarType;
    use crate::mpi_io::{
        AgreementWireCall, read_mpi_with_post_cleanup_failure, take_agreement_wire_trace,
    };
    use crate::mpi_preflight_tests::with_injected_allocation_failure;
    use std::mem::size_of;

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let rank = world.rank() as usize;
    let size = world.size() as usize;
    let dir = support::owned_temp_dir(&world, "v1-read-11g");

    // 2D shape [2*size, 5], extra [2, 1, ..., 1] (E=11), decomposed along axis 0 on [size] grid.
    // Header len = 96 + (2*2 + 11 + 1)*8 = 224 bytes; local staging = 2*5*2*8 = 160 bytes;
    // `extra` read_vec (`Vec<u64>`) = 11 * size_of::<u64>() = 88B;
    // all distinct from 96B prefix and powers of two.
    let global = [2 * size, 5];
    let mut extra = [1usize; 11];
    extra[0] = 2;
    let grid = [size];
    let perm = [0usize, 1];
    let expected_hl = 96 + (2 * global.len() + extra.len() + grid.len()) * 8;
    assert_eq!(expected_hl, 224);
    let total_elems = global[0] * global[1] * extra[0];
    let payload_bytes = total_elems * 8;

    let build_v1 = |header_len: u64,
                    payload_len: u64,
                    code: u64,
                    width: u64,
                    commit: u64,
                    reserved: u64,
                    global_override: Option<[u64; 2]>,
                    grid_override: Option<[usize; 1]>,
                    perm_override: Option<[usize; 2]>,
                    truncate_to: Option<usize>|
     -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PENCILIO");
        for w in [
            4u64,       // FORMAT_VERSION
            header_len, // 16: header_len
            if commit == 1 {
                crate::COMMIT_MARKER
            } else {
                crate::INCOMPLETE_MARKER
            }, // 24: commit
            2,          // 32: n
            code,       // 40: type_code
            width,      // 48: width
            extra.len() as u64, // 56: extra_rank
            header_len, // 64: payload_offset
            payload_len, // 72: payload_bytes
            1,          // 80: grid_rank
            reserved,   // 88: reserved
        ] {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let g_words = global_override.unwrap_or([global[0] as u64, global[1] as u64]);
        for d in g_words {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        for &d in &extra {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &d in &grid_override.unwrap_or(grid) {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &d in &perm_override.unwrap_or(perm) {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        assert_eq!(buf.len(), expected_hl);
        // Column-major Fortran layout over [global[0], global[1], extra[0], 1, ...]:
        for e in 0..extra[0] {
            for y in 0..global[1] {
                for x in 0..global[0] {
                    let val = (1000 * e + 100 * y + x) as f64;
                    buf.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        if let Some(len) = truncate_to {
            buf.truncate(len);
        }
        buf
    };

    let write_fixture = |name: &str, bytes: &[u8]| -> std::path::PathBuf {
        let path = dir.join(name);
        if rank == 0 {
            std::fs::write(&path, bytes).expect("write v1 read fixture");
        }
        world.barrier();
        path
    };

    {
        let topo = MpiTopology::new(&world, [size]).unwrap();
        let comm = topo.communicator();
        let raw_comm = comm.as_raw();
        let pencil = Pencil::new(topo, global, [0]).unwrap();
        let mut dst =
            PencilArray::from_elem(pencil.clone(), ExtraShape::new(extra).unwrap(), -7.0f64)
                .unwrap();

        let valid_bytes = build_v1(
            expected_hl as u64,
            payload_bytes as u64,
            ScalarType::F64.code(),
            8,
            1,
            0,
            None,
            None,
            None,
            None,
        );
        let valid_path = write_fixture("valid.v1", &valid_bytes);
        let path_len = valid_path.as_os_str().as_encoded_bytes().len();
        // Primary descriptor length for v1 read (N=2, E=11, M=1): 26 u64 header/shape words + path_len.
        let desc_len = (12 + global.len() + extra.len() + grid.len()) * 8 + path_len;

        // 1. Happy path decodes exact elements and pins exact stage-ordered agreement wire calls.
        take_agreement_wire_trace();
        use crate::mpi_preflight_tests::{FAIL_BCAST_ON_COUNT, NativeWireCall, trace_native_wire};

        let (result, native) = trace_native_wire(|| read_mpi(&valid_path, dst.view_mut()));
        result.expect("valid v1 read must succeed");
        let trace = take_agreement_wire_trace();
        // SAFETY: RSMPI_UINT8_T is a predefined MPI datatype.
        let datatype = unsafe { mpi::ffi::RSMPI_UINT8_T };
        let native_ok = match native.as_slice() {
            [
                NativeWireCall::Dup(original, duplicate),
                _,
                _,
                NativeWireCall::Cleanup { .. },
            ] => {
                *original == raw_comm
                    && *duplicate != raw_comm
                    && native[1..3]
                        == [
                            NativeWireCall::Bcast {
                                comm: *duplicate,
                                root: 0,
                                count: 96,
                                datatype,
                            },
                            NativeWireCall::Bcast {
                                comm: *duplicate,
                                root: 0,
                                count: expected_hl as i32,
                                datatype,
                            },
                        ]
            }
            _ => false,
        };
        every_rank_step(
            &world,
            &format!("v1_read:1_bcast_communicator {native:?}"),
            native_ok,
        );
        let ranges = pencil.local_ranges();
        let mut decoded_ok = true;
        for x in ranges[0].clone() {
            for y in ranges[1].clone() {
                for e in 0..extra[0] {
                    let mut extra_idx = [0usize; 11];
                    extra_idx[0] = e;
                    let expected = (1000 * e + 100 * y + x) as f64;
                    if dst.view().get_global(&extra_idx, [x, y]) != Some(&expected) {
                        decoded_ok = false;
                    }
                }
            }
        }
        // Pin exact stage-ordered wire calls on `raw_comm`:
        //   1) descriptor_agreement: fixed header (MIN/MAX u64 5), alloc (MIN i32 1),
        //      gather (ALLGATHER u8 desc_len)
        //   2) agree_prepared (MAX i32 1) + prepare_mpi_options (MIN i32 1)
        //   3) open_mpi: NATIVE_OPEN, dup + open + handler (3x MIN i32 1)
        //   4) file_get_size (MIN i32 1) + size agree (MIN/MAX u64 1)
        //   5) prefix read/bcast, header alloc/read/bcast, header validation,
        //      staging alloc, view/payload read (10x MIN i32 1)
        let expected_trace: Vec<AgreementWireCall> = vec![
            ("MIN", "u64", 5, raw_comm),
            ("MAX", "u64", 5, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("ALLGATHER", "u8", desc_len, raw_comm),
            ("MAX", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("NATIVE_OPEN", "", 0, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
        ];
        every_rank_step(
            &world,
            &format!("v1_read:1_happy decoded={decoded_ok} trace={trace:?}"),
            decoded_ok && trace == expected_trace,
        );

        // Both checked broadcasts are entered on every rank before injecting a local status.
        dst.as_mut_slice().fill(-99.0);
        for (count, operation, phase) in [
            (
                96,
                "MPI_Bcast(header prefix)",
                "MPI-IO header prefix broadcast",
            ),
            (
                expected_hl as i32,
                "MPI_Bcast(header)",
                "MPI-IO complete header broadcast",
            ),
        ] {
            let failing_rank = usize::from(size > 1);
            let (res, native) = trace_native_wire(|| {
                FAIL_BCAST_ON_COUNT
                    .with(|fault| fault.set((rank == failing_rank).then_some(count)));
                read_mpi(&valid_path, dst.view_mut())
            });
            let exact = if rank == failing_rank {
                matches!(res, Err(IoError::Mpi { operation: op, code: -5 }) if op == operation)
            } else {
                matches!(res, Err(IoError::CollectivePrecondition { phase: p }) if p == phase)
            };
            every_rank_step(
                &world,
                &format!("v1_read:checked_bcast_{count} {res:?} {native:?}"),
                exact
                    && matches!(native.last(), Some(NativeWireCall::Bcast { count: n, .. }) if *n == count)
                    && dst.as_slice().iter().all(|&v| v == -99.0),
            );
        }

        // 2. Native file_get_size failure & mismatch preserve destination.
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(if rank == 0 { 1 } else { 0 }));
        let res = read_mpi(&valid_path, dst.view_mut());
        crate::ffi::FAIL_GET_SIZE.with(|f| f.set(0));
        every_rank_step(&world, &format!("v1_read:2a_get_size_err res={res:?}"), {
            let err_ok = if rank == 0 {
                matches!(
                    res,
                    Err(IoError::InvalidFile {
                        reason: "file size"
                    })
                )
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "MPI-IO file size"
                    })
                )
            };
            err_ok && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        if size > 1 {
            crate::ffi::FAIL_GET_SIZE.with(|f| f.set(if rank == 0 { 3 } else { 0 }));
            let res = read_mpi(&valid_path, dst.view_mut());
            crate::ffi::FAIL_GET_SIZE.with(|f| f.set(0));
            every_rank_step(&world, &format!("v1_read:2b_size_mismatch res={res:?}"), {
                matches!(
                    res,
                    Err(IoError::InvalidFile {
                        reason: "file size differs between ranks"
                    })
                ) && dst.as_slice().iter().all(|&v| v == -99.0)
            });
        }

        // 3. Header/metadata defects ALL preserve destination:
        //    short file (< 96B), truncated header (< header_len), bad commit, retired scalar,
        //    unknown scalar, bad reserved, bad global shape (zero extent), bad writer grid,
        //    bad writer permutation, wrong shape, wrong scalar, truncated payload tail.
        let short_path = write_fixture("short.v1", &[0u8; 64]);
        let res = read_mpi(&short_path, dst.view_mut());
        every_rank_step(&world, "v1_read:3a_short", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "short header"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let trunc_hdr = write_fixture(
            "trunc-hdr.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                1,
                0,
                None,
                None,
                None,
                Some(120),
            ),
        );
        let res = read_mpi(&trunc_hdr, dst.view_mut());
        every_rank_step(&world, "v1_read:3b_trunc_hdr", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "truncated header"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let commit0 = write_fixture(
            "commit0.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                0,
                0,
                None,
                None,
                None,
                None,
            ),
        );
        let res = read_mpi(&commit0, dst.view_mut());
        every_rank_step(&world, "v1_read:3c_commit0", {
            matches!(res, Err(IoError::IncompleteFile))
                && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let retired = write_fixture(
            "retired.v1",
            &build_v1(
                expected_hl as u64,
                total_elems as u64,
                1,
                1,
                1,
                0,
                None,
                None,
                None,
                None,
            ),
        );
        let res = read_mpi(&retired, dst.view_mut());
        every_rank_step(&world, "v1_read:3d_retired", {
            matches!(res, Err(IoError::UnsupportedScalar { code: 1 }))
                && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let unknown_scalar = write_fixture(
            "unknown-scalar.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                99,
                8,
                1,
                0,
                None,
                None,
                None,
                None,
            ),
        );
        let res = read_mpi(&unknown_scalar, dst.view_mut());
        every_rank_step(&world, "v1_read:3e_unknown_scalar", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "type descriptor"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let bad_resv = write_fixture(
            "reserved.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                1,
                9,
                None,
                None,
                None,
                None,
            ),
        );
        let res = read_mpi(&bad_resv, dst.view_mut());
        every_rank_step(&world, "v1_read:3f_reserved", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "reserved field"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let bad_shape = write_fixture(
            "bad-shape.v1",
            &build_v1(
                expected_hl as u64,
                0,
                ScalarType::F64.code(),
                8,
                1,
                0,
                Some([1u64 << 40, 1u64 << 40]),
                None,
                None,
                Some(expected_hl),
            ),
        );
        let res = read_mpi(&bad_shape, dst.view_mut());
        every_rank_step(&world, "v1_read:3g_bad_shape", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "header metadata"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let bad_grid = write_fixture(
            "bad-grid.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                1,
                0,
                None,
                Some([0]),
                None,
                None,
            ),
        );
        let res = read_mpi(&bad_grid, dst.view_mut());
        every_rank_step(&world, "v1_read:3h_bad_grid", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "header metadata"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let bad_perm = write_fixture(
            "bad-perm.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                1,
                0,
                None,
                None,
                Some([0, 0]),
                None,
            ),
        );
        let res = read_mpi(&bad_perm, dst.view_mut());
        every_rank_step(&world, "v1_read:3i_bad_perm", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "header metadata"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let wrong_shape = write_fixture(
            "wrong-shape.v1",
            &build_v1(
                expected_hl as u64,
                (payload_bytes + 10 * 8) as u64,
                ScalarType::F64.code(),
                8,
                1,
                0,
                Some([(2 * size + 1) as u64, 5]),
                None,
                None,
                None,
            ),
        );
        let res = read_mpi(&wrong_shape, dst.view_mut());
        every_rank_step(&world, "v1_read:3j_wrong_shape", {
            matches!(
                res,
                Err(IoError::MetadataMismatch {
                    field: "global shape"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let wrong_scalar = write_fixture(
            "wrong-scalar.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::I64.code(),
                8,
                1,
                0,
                None,
                None,
                None,
                None,
            ),
        );
        let res = read_mpi(&wrong_scalar, dst.view_mut());
        every_rank_step(&world, "v1_read:3k_wrong_scalar", {
            matches!(
                res,
                Err(IoError::MetadataMismatch {
                    field: "type or rank"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        let short_payload = write_fixture(
            "short-payload.v1",
            &build_v1(
                expected_hl as u64,
                payload_bytes as u64,
                ScalarType::F64.code(),
                8,
                1,
                0,
                None,
                None,
                None,
                Some(expected_hl + payload_bytes - 8),
            ),
        );
        let res = read_mpi(&short_payload, dst.view_mut());
        every_rank_step(&world, "v1_read:3l_short_payload", {
            matches!(
                res,
                Err(IoError::InvalidFile {
                    reason: "trailing or truncated payload"
                })
            ) && dst.as_slice().iter().all(|&v| v == -99.0)
        });

        // 4. Header allocation failure on rank 0 (`reserve_agreed(..., "header allocation")`).
        let (res, injected) = with_injected_allocation_failure(
            if rank == 0 { Some(expected_hl) } else { None },
            || read_mpi(&valid_path, dst.view_mut()),
        );
        every_rank_step(&world, "v1_read:4a_header_alloc", {
            if rank == 0 {
                injected == Some(expected_hl)
                    && matches!(res, Err(IoError::AllocationFailed { requested }) if requested == expected_hl)
                    && dst.as_slice().iter().all(|&v| v == -99.0)
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "header allocation"
                    })
                ) && dst.as_slice().iter().all(|&v| v == -99.0)
            }
        });

        // 4b. `read_vec` (`extra`: `11 * size_of::<u64>() = 88B`) allocation failure on rank 0.
        let extra_vec_req = extra.len() * size_of::<u64>();
        let (res, injected) = with_injected_allocation_failure(
            if rank == 0 { Some(extra_vec_req) } else { None },
            || read_mpi(&valid_path, dst.view_mut()),
        );
        every_rank_step(
            &world,
            &format!("v1_read:4b_read_vec_alloc res={res:?} inj={injected:?}"),
            {
                if rank == 0 {
                    injected == Some(extra_vec_req)
                        && matches!(res, Err(IoError::AllocationFailed { requested }) if requested == extra_vec_req)
                        && dst.as_slice().iter().all(|&v| v == -99.0)
                } else {
                    matches!(
                        res,
                        Err(IoError::CollectivePrecondition {
                            phase: "header metadata validation"
                        })
                    ) && dst.as_slice().iter().all(|&v| v == -99.0)
                }
            },
        );

        // 5. Post-cleanup failure preserves destination.
        let res = read_mpi_with_post_cleanup_failure(&valid_path, dst.view_mut());
        every_rank_step(&world, "v1_read:5_post_cleanup", {
            res.is_err() && dst.as_slice().iter().all(|&v| v == -99.0)
        });
    }

    support::cleanup_owned_temp_dir(&world, &dir);
}

// #445 11g: ChunkedHeader.read and IoChunkedRaw.chunkedScan at `chunked::scan`,
// calling ONLY `read_mpi_chunked_catalog` (never `read_mpi_chunked` or `write_mpi_chunked`)
// so every mutation kill is strictly scoped inside `chunked::scan`.
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn chunked_scan_protocol_and_wire_calls() {
    use crate::mpi_io::{AgreementWireCall, take_agreement_wire_trace};
    use crate::mpi_preflight_tests::{
        with_injected_allocation_failure, with_injected_nth_allocation_failure,
    };
    use crate::{MpiIoOptions, ScalarType, read_mpi_chunked_catalog};

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let rank = world.rank() as usize;
    let size = world.size() as usize;
    let dir = support::owned_temp_dir(&world, "chunked-scan-11g");

    // 1D global shape [50 * size], extra [], grid [size], decomp [0], perm [0].
    // Header words = 12 + 2*1 + 0 + 2*1 + size*(1 + 2*1 + 2) = 16 + 5*size words.
    // Header len = (16 + 5*size) * 8 (168B at n=1, 208B at n=2, 288B at n=4; all distinct from 96B).
    let local_elems = 50usize;
    let global_len = local_elems * size;
    let header_words = 16 + 5 * size;
    let header_len = header_words * 8;
    let payload_bytes = global_len * 8;
    let total_size = header_len + payload_bytes;

    let build_chunked = |magic: &[u8; 8],
                         version: u64,
                         decl_hdr_len: u64,
                         decl_end: u64,
                         code: u64,
                         width: u64,
                         n_word: u64,
                         commit: u64,
                         grid_word: u64,
                         corrupt_table: bool,
                         fill_f64: bool|
     -> Vec<u8> {
        let mut buf = Vec::with_capacity(total_size);
        buf.extend_from_slice(magic);
        for w in [
            version,
            decl_hdr_len,
            decl_end,
            code,
            width,
            n_word,
            0, // extra_rank
            1, // grid_rank
            size as u64,
            commit,
            0, // reserved
            global_len as u64,
            grid_word,
            0, // decomp[0]
            0, // perm[0]
        ] {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let mut off = header_len as u64;
        for r in 0..size {
            let start = (r * local_elems) as u64;
            let end = ((r + 1) * local_elems) as u64;
            let cnt = local_elems as u64;
            let rec_off = if corrupt_table && r == 0 {
                off + 8
            } else {
                off
            };
            for w in [r as u64, start, end, cnt, rec_off] {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            off += cnt * width;
        }
        assert_eq!(buf.len(), header_len);
        for r in 0..size {
            for i in 0..local_elems {
                if fill_f64 {
                    let v = (r * 1000 + i) as f64;
                    buf.extend_from_slice(&v.to_le_bytes());
                } else {
                    let v = (r * 1000 + i) as i64;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        buf
    };

    let write_fixture = |name: &str, bytes: &[u8]| -> std::path::PathBuf {
        let path = dir.join(name);
        if rank == 0 {
            std::fs::write(&path, bytes).expect("write chunked scan fixture");
        }
        world.barrier();
        path
    };

    {
        let topo = MpiTopology::new(&world, [size]).unwrap();
        let comm = topo.communicator();
        let raw_comm = comm.as_raw();
        let opts = MpiIoOptions::default();

        let valid_f64 = build_chunked(
            b"PNCHUNK4",
            4,
            header_len as u64,
            total_size as u64,
            ScalarType::F64.code(),
            8,
            1,
            1,
            size as u64,
            false,
            true,
        );
        let valid_path = write_fixture("valid-f64.pchk", &valid_f64);
        let path_len = valid_path.as_os_str().as_encoded_bytes().len();

        // 1. `chunked::scan` happy path + exact stage-ordered wire-call trace pinning.
        take_agreement_wire_trace();
        let info = read_mpi_chunked_catalog(&valid_path, comm, &opts)
            .expect("valid chunked catalog must succeed");
        let scan_trace = take_agreement_wire_trace();
        // Pin exact stage-ordered wire calls on `raw_comm`:
        //   1) catalog_header (MIN/MAX u64 5)
        //   2) open_file: path_cstring (MIN i32 1), agree_bytes(path) (MIN/MAX u64 1 + MIN/MAX u8 path_len),
        //      agree_options (MIN i32 1, MIN/MAX u64 1, MIN i32 1, ALLGATHER u8 16),
        //      InfoGuard + open_raw (3x MIN i32 1)
        //   3) scan: get_size + size_conv + pfx_alloc + pfx_read + pfx_val + hdr_alloc + hdr_read + parse (8x MIN i32 1)
        let expected_scan_trace: Vec<AgreementWireCall> = vec![
            ("MIN", "u64", 5, raw_comm),
            ("MAX", "u64", 5, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "u8", path_len, raw_comm),
            ("MAX", "u8", path_len, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("ALLGATHER", "u8", 16, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
        ];
        every_rank_step(
            &world,
            &format!("chunked_scan:1_happy info={info:?} trace={scan_trace:?}"),
            info.scalar_type == ScalarType::F64
                && info.global_shape == [global_len as u64]
                && info.extra_shape.is_empty()
                && scan_trace == expected_scan_trace,
        );

        // 2. Short-file (< 96B) gap: OpenMPI n<=2 returns CollectivePrecondition("chunked metadata read"),
        //    while OMPIO n>=4 may zero-pad past EOF -> InvalidFile.
        let short_path = write_fixture("short-16.pchk", &[0u8; 16]);
        let res = read_mpi_chunked_catalog(&short_path, comm, &opts);
        every_rank_step(&world, &format!("chunked_scan:2a_short16 res={res:?}"), {
            if size <= 2 {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "chunked metadata read"
                    })
                )
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "chunked metadata read"
                    }) | Err(IoError::InvalidFile { .. })
                )
            }
        });

        // 2b. 96B valid prefix declaring N=1, E=0, M=1 with NO array words (`read_u64_le` OOB).
        let mut trunc_96 = Vec::with_capacity(96);
        trunc_96.extend_from_slice(b"PNCHUNK4");
        for w in [
            4u64,
            96,
            96,
            ScalarType::F64.code(),
            8,
            1, // n = 1
            0, // e = 0
            1, // m = 1
            size as u64,
            1, // commit
            0, // reserved
        ] {
            trunc_96.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(trunc_96.len(), 96);
        let trunc_96_path = write_fixture("trunc-96-n1.pchk", &trunc_96);
        let res = read_mpi_chunked_catalog(&trunc_96_path, comm, &opts);
        every_rank_step(&world, &format!("chunked_scan:2b_oob96 res={res:?}"), {
            matches!(res, Err(IoError::InvalidFile { .. }))
        });

        // 3. Retired scalar gap: code=1 (i8, width=1) -> UnsupportedScalar { code: 1 }.
        let mut retired_bytes = build_chunked(
            b"PNCHUNK4",
            4,
            header_len as u64,
            (header_len + global_len) as u64,
            1,
            1,
            1,
            1,
            size as u64,
            false,
            false,
        );
        retired_bytes.truncate(header_len + global_len);
        let retired_path = write_fixture("retired-i8.pchk", &retired_bytes);
        let res = read_mpi_chunked_catalog(&retired_path, comm, &opts);
        every_rank_step(&world, "chunked_scan:3_retired", {
            matches!(res, Err(IoError::UnsupportedScalar { code: 1 }))
        });

        // 4. Invalid-file branches: bad magic, bad version, bad header_len, bad file_end,
        //    unknown scalar, bad n_word, bad comm grid, commit=0, corrupted table.
        let invalid_cases: [(&str, Vec<u8>); 9] = [
            (
                "bad-magic.pchk",
                build_chunked(
                    b"BADMAGIC",
                    4,
                    header_len as u64,
                    total_size as u64,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-ver.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    3,
                    header_len as u64,
                    total_size as u64,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-hdrlen.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    4,
                    88,
                    total_size as u64,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-end.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    4,
                    header_len as u64,
                    (total_size + 8) as u64,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "unknown-scalar.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    4,
                    header_len as u64,
                    total_size as u64,
                    99,
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-ranks.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    4,
                    header_len as u64,
                    total_size as u64,
                    ScalarType::F64.code(),
                    8,
                    0,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-grid.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    4,
                    header_len as u64,
                    total_size as u64,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    (size + 1) as u64,
                    false,
                    true,
                ),
            ),
            (
                "commit0.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    4,
                    header_len as u64,
                    total_size as u64,
                    ScalarType::F64.code(),
                    8,
                    1,
                    0,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-table.pchk",
                build_chunked(
                    b"PNCHUNK4",
                    4,
                    header_len as u64,
                    total_size as u64,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    true,
                    true,
                ),
            ),
        ];
        for (name, bytes) in invalid_cases {
            let p = write_fixture(name, &bytes);
            let res = read_mpi_chunked_catalog(&p, comm, &opts);
            every_rank_step(
                &world,
                &format!("chunked_scan:4_{name} res={res:?}"),
                matches!(res, Err(IoError::InvalidFile { .. })),
            );
        }

        // 5. Allocation failures inside `chunked::scan` on rank 0:
        //    5a) prefix 96B reservation -> AllocationFailed on rank 0, CollectivePrecondition on peers.
        let (res, injected) =
            with_injected_allocation_failure(if rank == 0 { Some(96) } else { None }, || {
                read_mpi_chunked_catalog(&valid_path, comm, &opts)
            });
        every_rank_step(&world, &format!("chunked_scan:5a_pfx_alloc res={res:?}"), {
            if rank == 0 {
                injected == Some(96)
                    && matches!(res, Err(IoError::AllocationFailed { requested: 96 }))
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "chunked preparation"
                    })
                )
            }
        });

        //    5b) full header `header_len` reservation (1st match: `read_at(0, header_len)`).
        let (res, injected) = with_injected_nth_allocation_failure(
            if rank == 0 { Some(header_len) } else { None },
            0,
            || read_mpi_chunked_catalog(&valid_path, comm, &opts),
        );
        every_rank_step(&world, &format!("chunked_scan:5b_hdr_alloc res={res:?}"), {
            if rank == 0 {
                injected == Some(header_len)
                    && matches!(res, Err(IoError::AllocationFailed { requested }) if requested == header_len)
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "chunked preparation"
                    })
                )
            }
        });

        //    5c) canonical header buffer reservation (2nd match of `header_len`: `try_vec_zeroed` in `header`).
        let (res, injected) = with_injected_nth_allocation_failure(
            if rank == 0 { Some(header_len) } else { None },
            1,
            || read_mpi_chunked_catalog(&valid_path, comm, &opts),
        );
        every_rank_step(
            &world,
            &format!("chunked_scan:5c_canon_alloc res={res:?}"),
            {
                if rank == 0 {
                    injected == Some(header_len)
                        && matches!(res, Err(IoError::AllocationFailed { requested }) if requested == header_len)
                } else {
                    matches!(
                        res,
                        Err(IoError::CollectivePrecondition {
                            phase: "chunked preparation"
                        })
                    )
                }
            },
        );
    }

    support::cleanup_owned_temp_dir(&world, &dir);
}

// #445 11g: IoChunkedRaw.chunkedRead at `chunked::read_inner`,
// calling `read_inner` through `read_mpi_chunked` or the post-cleanup fault hook;
// neither writer nor catalog runs while the read mutations are active.
#[test]
#[ignore = "requires a fresh MPI process; run this case under mpiexec"]
fn chunked_read_protocol_and_wire_calls() {
    use crate::mpi_io::{
        AgreementWireCall, LocalByteLimitGuard, MPI_LOCAL_BYTE_LIMIT_WHAT,
        take_agreement_wire_trace,
    };
    use crate::mpi_preflight_tests::with_injected_allocation_failure;
    use crate::{MpiIoOptions, ScalarType, read_mpi_chunked};

    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let rank = world.rank() as usize;
    let size = world.size() as usize;
    let dir = support::owned_temp_dir(&world, "chunked-read-11g");

    // 1D global shape [50 * size], extra [], grid [size], decomp [0], perm [0].
    // Per-rank payload = 50 * 8 = 400 bytes (distinct from 96B prefix and header_len!).
    let local_elems = 50usize;
    let global_len = local_elems * size;
    let header_words = 16 + 5 * size;
    let header_len = header_words * 8;
    let payload_bytes = global_len * 8;
    let total_size = header_len + payload_bytes;

    let build_chunked_1d = |magic: &[u8; 8],
                            version: u64,
                            loc: usize,
                            decl_hdr_len: Option<u64>,
                            decl_end: Option<u64>,
                            code: u64,
                            width: u64,
                            n_word: u64,
                            commit: u64,
                            grid_word: u64,
                            corrupt_table: bool,
                            fill_f64: bool|
     -> Vec<u8> {
        let g_len = loc * size;
        let h_len = (16 + 5 * size) * 8;
        let p_bytes = g_len * (width as usize);
        let t_size = h_len + p_bytes;
        let d_hl = decl_hdr_len.unwrap_or(h_len as u64);
        let d_end = decl_end.unwrap_or(t_size as u64);
        let mut buf = Vec::with_capacity(t_size);
        buf.extend_from_slice(magic);
        for w in [
            version,
            d_hl,
            d_end,
            code,
            width,
            n_word,
            0, // extra_rank
            1, // grid_rank
            size as u64,
            commit,
            0, // reserved
            g_len as u64,
            grid_word,
            0, // decomp[0]
            0, // perm[0]
        ] {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let mut off = h_len as u64;
        for r in 0..size {
            let start = (r * loc) as u64;
            let end = ((r + 1) * loc) as u64;
            let cnt = loc as u64;
            let rec_off = if corrupt_table && r == 0 {
                off + 8
            } else {
                off
            };
            for w in [r as u64, start, end, cnt, rec_off] {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            off += cnt * width;
        }
        assert_eq!(buf.len(), h_len);
        for r in 0..size {
            for i in 0..loc {
                if width == 8 {
                    if fill_f64 {
                        let v = (r * 1000 + i) as f64;
                        buf.extend_from_slice(&v.to_le_bytes());
                    } else {
                        let v = (r * 1000 + i) as i64;
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                } else {
                    buf.push((i & 0xff) as u8);
                }
            }
        }
        buf
    };

    // Build a valid 2D chunked file (N_w = 2, shape [2*size, 3], grid [size], decomp [0], perm [0,1])
    // to exercise differing-rank rejection (N_w = 2 vs reader N_r = 1).
    let build_chunked_2d = || -> Vec<u8> {
        let g0 = 2 * size;
        let g1 = 3usize;
        // Header words = 12 + 2*2 + 0 + 2*1 + size*(1 + 2*2 + 2) = 18 + 7*size
        let h_len = (18 + 7 * size) * 8;
        let p_bytes = g0 * g1 * 8;
        let t_size = h_len + p_bytes;
        let mut buf = Vec::with_capacity(t_size);
        buf.extend_from_slice(b"PNCHUNK4");
        for w in [
            4u64,
            h_len as u64,
            t_size as u64,
            ScalarType::F64.code(),
            8,
            2, // n = 2
            0, // extra_rank
            1, // grid_rank
            size as u64,
            1, // commit
            0, // reserved
            g0 as u64,
            g1 as u64,
            size as u64, // grid
            0,           // decomp[0]
            0,           // perm[0]
            1,           // perm[1]
        ] {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let mut off = h_len as u64;
        for r in 0..size {
            let s0 = (r * 2) as u64;
            let e0 = ((r + 1) * 2) as u64;
            let cnt = (2 * g1) as u64;
            for w in [r as u64, s0, e0, 0u64, g1 as u64, cnt, off] {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            off += cnt * 8;
        }
        assert_eq!(buf.len(), h_len);
        buf.resize(t_size, 0);
        buf
    };

    let write_fixture = |name: &str, bytes: &[u8]| -> std::path::PathBuf {
        let path = dir.join(name);
        if rank == 0 {
            std::fs::write(&path, bytes).expect("write chunked read fixture");
        }
        world.barrier();
        path
    };

    {
        let topo = MpiTopology::new(&world, [size]).unwrap();
        let comm = topo.communicator();
        let raw_comm = comm.as_raw();
        let pencil = Pencil::new(topo.clone(), [global_len], [0]).unwrap();
        let mut dst = PencilArray::from_elem(pencil, ExtraShape::scalar(), -5.0f64).unwrap();
        let opts = MpiIoOptions::default();

        let valid_f64 = build_chunked_1d(
            b"PNCHUNK4",
            4,
            local_elems,
            None,
            None,
            ScalarType::F64.code(),
            8,
            1,
            1,
            size as u64,
            false,
            true,
        );
        let valid_path = write_fixture("valid-f64.pchk", &valid_f64);
        let path_len = valid_path.as_os_str().as_encoded_bytes().len();
        // descriptor_agreement byte len for 1D scalar view (N=1, E=0, M=1): 13 u64 words (104B) + path_len.
        let desc_len = 104 + path_len;

        // 1. Happy path decodes exact elements and pins exact stage-ordered wire calls.
        take_agreement_wire_trace();
        read_mpi_chunked(&valid_path, dst.view_mut(), &opts)
            .expect("valid chunked read must succeed");
        let read_trace = take_agreement_wire_trace();
        let decoded_ok = dst
            .as_slice()
            .iter()
            .enumerate()
            .all(|(i, &v)| v == (rank * 1000 + i) as f64);
        let expected_read_trace: Vec<AgreementWireCall> = vec![
            // chunked_header + view_header: descriptor_agreement + agree_decomposition(24B) + agree_prepared(MAX i32 1)
            ("MIN", "u64", 5, raw_comm),
            ("MAX", "u64", 5, raw_comm),
            ("MIN", "u64", 5, raw_comm),
            ("MAX", "u64", 5, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("ALLGATHER", "u8", desc_len, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("ALLGATHER", "u8", 24, raw_comm),
            ("MAX", "i32", 1, raw_comm),
            // open_file: path_cstring + agree_bytes(path) + agree_options(16B) + InfoGuard/open_raw
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "u8", path_len, raw_comm),
            ("MAX", "u8", path_len, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "u64", 1, raw_comm),
            ("MAX", "u64", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("ALLGATHER", "u8", 16, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            // scan (8x MIN i32 1) + read_inner (layout_match + payload_alloc + payload_read = 3x MIN i32 1)
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
            ("MIN", "i32", 1, raw_comm),
        ];
        every_rank_step(
            &world,
            &format!("chunked_read:1_happy decoded={decoded_ok} trace={read_trace:?}"),
            decoded_ok && read_trace == expected_read_trace,
        );

        // A fully successful action followed by a root-only cleanup failure must not publish.
        use crate::mpi_preflight_tests::{NativeWireCall, trace_native_wire};
        dst.as_mut_slice().fill(-123.0);
        let (res, native) = trace_native_wire(|| {
            crate::chunked::tests::read_with_cleanup_failure(&valid_path, dst.view_mut(), &opts)
        });
        let local_error = if rank == 0 {
            matches!(
                res,
                Err(IoError::Native {
                    operation: "chunked post-cleanup test",
                    code: -1
                })
            )
        } else {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "post-cleanup result"
                })
            )
        };
        every_rank_step(
            &world,
            &format!("chunked_read:cleanup_max {res:?} {native:?}"),
            local_error
                && native.last()
                    == Some(&NativeWireCall::Cleanup {
                        comm: raw_comm,
                        op: mpi::collective::SystemOperation::max().as_raw(),
                        local: i32::from(rank == 0),
                        reduced: 1,
                    })
                && dst.as_slice().iter().all(|&v| v == -123.0),
        );

        // 2. Pre-scan `view_header` `checked_local_byte_count` + `agree_prepared` limit exit
        //    preserves destination without touching the file.
        let pay_req = local_elems * 8;
        dst.as_mut_slice().fill(-123.0);
        let res = {
            let _limit = if rank == 0 {
                Some(LocalByteLimitGuard::new(pay_req - 1))
            } else {
                None
            };
            read_mpi_chunked(&valid_path, dst.view_mut(), &opts)
        };
        every_rank_step(
            &world,
            &format!("chunked_read:2_local_byte_limit res={res:?}"),
            matches!(
                res,
                Err(IoError::SizeLimit {
                    what: MPI_LOCAL_BYTE_LIMIT_WHAT,
                })
            ) && dst.as_slice().iter().all(|&v| v == -123.0),
        );

        // 3. Differing-layout same-rank read (`N_w = N_r = 1`, writer `[4*size]` vs reader `[50*size]`,
        //    separate `partsOf_w` vs `partsOf_r`) -> CollectivePrecondition("chunked writer layout").
        let diff_layout = build_chunked_1d(
            b"PNCHUNK4",
            4,
            4,
            None,
            None,
            ScalarType::F64.code(),
            8,
            1,
            1,
            size as u64,
            false,
            true,
        );
        let diff_layout_path = write_fixture("diff-layout-1d.pchk", &diff_layout);
        let res = read_mpi_chunked(&diff_layout_path, dst.view_mut(), &opts);
        every_rank_step(&world, "chunked_read:3a_diff_layout_same_rank", {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "chunked writer layout"
                })
            ) && dst.as_slice().iter().all(|&v| v == -123.0)
        });

        // 3b. Differing-rank read (`N_w = 2` vs reader `N_r = 1`, same comm grid `[size]`) ->
        //     CollectivePrecondition("chunked writer layout") & destination preserved.
        let diff_rank_path = write_fixture("diff-rank-2d.pchk", &build_chunked_2d());
        let res = read_mpi_chunked(&diff_rank_path, dst.view_mut(), &opts);
        every_rank_step(&world, "chunked_read:3b_diff_rank_2d_into_1d", {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "chunked writer layout"
                })
            ) && dst.as_slice().iter().all(|&v| v == -123.0)
        });

        // 4. `wrong_f64` scalar-mismatch gap: i64 file (code=7, width=8) read into f64 view
        //    (code=10, width=8) with IDENTICAL layout -> CollectivePrecondition("chunked writer layout").
        let valid_i64 = build_chunked_1d(
            b"PNCHUNK4",
            4,
            local_elems,
            None,
            None,
            ScalarType::I64.code(),
            8,
            1,
            1,
            size as u64,
            false,
            false,
        );
        let i64_path = write_fixture("valid-i64.pchk", &valid_i64);
        let res = read_mpi_chunked(&i64_path, dst.view_mut(), &opts);
        every_rank_step(&world, "chunked_read:4_wrong_f64", {
            matches!(
                res,
                Err(IoError::CollectivePrecondition {
                    phase: "chunked writer layout"
                })
            ) && dst.as_slice().iter().all(|&v| v == -123.0)
        });

        // 5. Scan failures inside `read_inner` propagate error & preserve destination
        //    (exercises all scan kernels strictly under `chunked::read_inner`).
        let short_path = write_fixture("short-16.pchk", &[0u8; 16]);
        let res = read_mpi_chunked(&short_path, dst.view_mut(), &opts);
        every_rank_step(&world, &format!("chunked_read:5a_short16 res={res:?}"), {
            let err_ok = if size <= 2 {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "chunked metadata read"
                    })
                )
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "chunked metadata read"
                    }) | Err(IoError::InvalidFile { .. })
                )
            };
            err_ok && dst.as_slice().iter().all(|&v| v == -123.0)
        });

        let mut trunc_96 = Vec::with_capacity(96);
        trunc_96.extend_from_slice(b"PNCHUNK4");
        for w in [
            4u64,
            96,
            96,
            ScalarType::F64.code(),
            8,
            1,
            0,
            1,
            size as u64,
            1,
            0,
        ] {
            trunc_96.extend_from_slice(&w.to_le_bytes());
        }
        let trunc_96_path = write_fixture("trunc-96-n1.pchk", &trunc_96);
        let res = read_mpi_chunked(&trunc_96_path, dst.view_mut(), &opts);
        every_rank_step(&world, "chunked_read:5b_oob96", {
            matches!(res, Err(IoError::InvalidFile { .. }))
                && dst.as_slice().iter().all(|&v| v == -123.0)
        });

        let retired_i8 = build_chunked_1d(
            b"PNCHUNK4",
            4,
            local_elems,
            None,
            None,
            1,
            1,
            1,
            1,
            size as u64,
            false,
            false,
        );
        let retired_path = write_fixture("retired-i8.pchk", &retired_i8);
        let res = read_mpi_chunked(&retired_path, dst.view_mut(), &opts);
        every_rank_step(&world, "chunked_read:5c_retired", {
            matches!(res, Err(IoError::UnsupportedScalar { code: 1 }))
                && dst.as_slice().iter().all(|&v| v == -123.0)
        });

        let invalid_scan_cases: [(&str, Vec<u8>); 7] = [
            (
                "bad-magic.pchk",
                build_chunked_1d(
                    b"BADMAGIC",
                    4,
                    local_elems,
                    None,
                    None,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-hdrlen.pchk",
                build_chunked_1d(
                    b"PNCHUNK4",
                    4,
                    local_elems,
                    Some(88),
                    Some(total_size as u64),
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-end.pchk",
                build_chunked_1d(
                    b"PNCHUNK4",
                    4,
                    local_elems,
                    Some(header_len as u64),
                    Some((total_size + 8) as u64),
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "unknown-scalar.pchk",
                build_chunked_1d(
                    b"PNCHUNK4",
                    4,
                    local_elems,
                    None,
                    None,
                    99,
                    8,
                    1,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-ranks.pchk",
                build_chunked_1d(
                    b"PNCHUNK4",
                    4,
                    local_elems,
                    None,
                    None,
                    ScalarType::F64.code(),
                    8,
                    0,
                    1,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "commit0.pchk",
                build_chunked_1d(
                    b"PNCHUNK4",
                    4,
                    local_elems,
                    None,
                    None,
                    ScalarType::F64.code(),
                    8,
                    1,
                    0,
                    size as u64,
                    false,
                    true,
                ),
            ),
            (
                "bad-table.pchk",
                build_chunked_1d(
                    b"PNCHUNK4",
                    4,
                    local_elems,
                    None,
                    None,
                    ScalarType::F64.code(),
                    8,
                    1,
                    1,
                    size as u64,
                    true,
                    true,
                ),
            ),
        ];
        for (name, bytes) in invalid_scan_cases {
            let p = write_fixture(name, &bytes);
            let res = read_mpi_chunked(&p, dst.view_mut(), &opts);
            every_rank_step(
                &world,
                &format!("chunked_read:5d_{name} res={res:?}"),
                matches!(res, Err(IoError::InvalidFile { .. }))
                    && dst.as_slice().iter().all(|&v| v == -123.0),
            );
        }

        // 6. Payload allocation failure on rank 0 (`local_elems * 8 = 400 B`)
        //    returns AllocationFailed on rank 0, CollectivePrecondition on peers, & preserves dst.
        let (res, injected) =
            with_injected_allocation_failure(if rank == 0 { Some(pay_req) } else { None }, || {
                read_mpi_chunked(&valid_path, dst.view_mut(), &opts)
            });
        every_rank_step(&world, "chunked_read:6_payload_alloc", {
            let err_ok = if rank == 0 {
                injected == Some(pay_req)
                    && matches!(res, Err(IoError::AllocationFailed { requested }) if requested == pay_req)
            } else {
                matches!(
                    res,
                    Err(IoError::CollectivePrecondition {
                        phase: "chunked preparation"
                    })
                )
            };
            err_ok && dst.as_slice().iter().all(|&v| v == -123.0)
        });
    }

    support::cleanup_owned_temp_dir(&world, &dir);
}

mod format_scan_11b1c;
