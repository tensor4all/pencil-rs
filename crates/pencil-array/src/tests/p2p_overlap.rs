use super::*;
use crate::{ArrayError, MpiTopology, PencilArray, preflight::take_wire_trace};
use mpi::{collective::SystemOperation, raw::AsRaw};
use std::{
    cell::{Cell, RefCell},
    panic::panic_any,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PanicOrigin {
    Callback,
    UnusedClosure,
    DiscardedError,
}

#[derive(Debug)]
struct ProbeDrop<'a> {
    dropped: &'a Cell<bool>,
    panic: Option<PanicOrigin>,
    rejected_wire: Option<&'a RefCell<Vec<crate::preflight::WireCall>>>,
    p2p_at_drop: Option<&'a RefCell<Vec<P2pTraceEvent>>>,
}

impl Drop for ProbeDrop<'_> {
    fn drop(&mut self) {
        self.dropped.set(true);
        if let Some(wire) = self.rejected_wire {
            *wire.borrow_mut() = take_wire_trace();
        }
        if let Some(trace) = self.p2p_at_drop {
            *trace.borrow_mut() = P2P_TRACE.with_borrow(Clone::clone);
        }
        if let Some(origin) = self.panic {
            panic_any(origin);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Ok,
    Error,
    Panic,
    Workspace,
    Reserve,
    Header,
    Prefix,
    Tail,
}

fn exercise<const IN_PLACE: bool>() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size() as usize;
    assert!(matches!(size, 1 | 2 | 4 | 6));
    for parts in [size, if size >= 4 { size / 2 } else { size }] {
        let topology = MpiTopology::new(&world, [parts, size / parts]).unwrap();
        let root = topology.rank() == 0;
        let cart = topology.cartesian().as_raw();
        // Dense, sparse (zero intersections), and payloads beyond ordinary eager limits.
        for shape in [[7, 11, 3], [2, 5, 3], [257, 521, 3]] {
            let src = Pencil::new(Arc::clone(&topology), shape, [0, 2]).unwrap();
            let dst = Pencil::new(Arc::clone(&topology), shape, [1, 2]).unwrap();
            let plan = PointToPointTransposePlan::new(Arc::clone(&src), Arc::clone(&dst)).unwrap();
            for (case, panic_drop, dims) in [
                (Case::Ok, false, vec![1]),
                (Case::Ok, false, vec![0]),
                (Case::Error, false, vec![1]),
                (Case::Panic, false, vec![1]),
                (Case::Panic, true, vec![1]),
                (Case::Workspace, false, vec![1]),
                (Case::Workspace, true, vec![1]),
                (Case::Reserve, false, vec![1]),
                (Case::Header, true, vec![1]),
                (Case::Prefix, false, vec![1; 64]),
                (Case::Tail, false, vec![1]),
            ] {
                if size == 1 && matches!(case, Case::Header | Case::Prefix | Case::Tail) {
                    continue;
                }
                // Ensure the selected descriptor failures are not also workspace failures.
                let mut dims = dims;
                if root {
                    match case {
                        Case::Header => dims.push(1),
                        Case::Prefix | Case::Tail => dims[0] = 2,
                        _ => {}
                    }
                }
                let extra = ExtraShape::new(dims).unwrap();
                let req = plan.workspace_requirements(&extra).unwrap();
                // Use workspace rejection on the full shape, where rank 0 always owns data.
                if shape[0] < parts && case == Case::Workspace {
                    continue;
                }
                let mut ws = if root && case == Case::Workspace {
                    TransposeWorkspace::from_vecs(vec![], vec![])
                } else {
                    TransposeWorkspace::from_vecs(
                        vec![42; req.send_len + 1],
                        vec![43; req.receive_len + 1],
                    )
                };
                let source = PencilArray::from_elem(Arc::clone(&src), extra.clone(), 7u64).unwrap();
                let mut destination =
                    PencilArray::from_elem(Arc::clone(&dst), extra.clone(), 99u64).unwrap();
                let mut array = ManyPencilArray::from_elem(
                    vec![Arc::clone(&src), Arc::clone(&dst)],
                    0,
                    extra.clone(),
                    7u64,
                )
                .unwrap();
                let admitted = matches!(case, Case::Ok | Case::Error | Case::Panic);
                let expected_wire = if case == Case::Header {
                    vec![("MAX", "u64", 10, cart)]
                } else {
                    expected_p2p_wire_trace(
                        plan.core.execute_descriptor_len_for::<u64>(&extra),
                        cart,
                    )
                };
                let expected = if admitted {
                    let mut events =
                        expected_p2p_events(&plan, extra.element_count(), &ws, !IN_PLACE);
                    events.pop(); // This entry unpacks during the exchange, not afterward.
                    events
                } else {
                    vec![]
                };
                let callback_prefix = expected
                    .iter()
                    .position(|e| matches!(e, P2pTraceEvent::WaitSend { .. }))
                    .unwrap_or(expected.len());
                let p2p_at_callback = RefCell::new(Vec::new());
                let p2p_at_drop = RefCell::new(Vec::new());
                let dropped_capture = Cell::new(false);
                let dropped_error = Cell::new(false);
                let rejected_wire = RefCell::new(Vec::new());
                let called = Cell::new(0);
                let capture = ProbeDrop {
                    dropped: &dropped_capture,
                    panic: (!admitted && !root && panic_drop).then_some(PanicOrigin::UnusedClosure),
                    rejected_wire: (!admitted).then_some(&rejected_wire),
                    p2p_at_drop: None,
                };
                let callback = {
                    let called = &called;
                    let dropped_error = &dropped_error;
                    let p2p_at_callback = &p2p_at_callback;
                    let p2p_at_drop = &p2p_at_drop;
                    move |values: &mut [u64]| {
                        drop(capture);
                        called.set(called.get() + 1);
                        *p2p_at_callback.borrow_mut() = P2P_TRACE.with_borrow(Clone::clone);
                        test_trace_event("callback");
                        assert!(
                            values.iter().all(|&v| v == 7),
                            "callback sees unpacked data"
                        );
                        values.fill(17);
                        match case {
                            Case::Panic if root => panic_any(PanicOrigin::Callback),
                            Case::Error if root => Err(ProbeDrop {
                                dropped: dropped_error,
                                panic: None,
                                rejected_wire: None,
                                p2p_at_drop: None,
                            }),
                            Case::Panic => Err(ProbeDrop {
                                dropped: dropped_error,
                                panic: panic_drop.then_some(PanicOrigin::DiscardedError),
                                rejected_wire: None,
                                p2p_at_drop: Some(p2p_at_drop),
                            }),
                            _ => Ok(()),
                        }
                    }
                };
                let _ = take_wire_trace();
                test_trace_start();
                P2P_TRACE.with_borrow_mut(Vec::clear);
                FAIL_RESERVATION.set(case == Case::Reserve && root);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    if IN_PLACE {
                        plan.execute_in_place_with_callback(&mut array, &mut ws, callback)
                    } else {
                        plan.execute_views_with_callback(
                            source.view(),
                            destination.view_mut(),
                            &mut ws,
                            callback,
                        )
                    }
                }));
                let checks = catch_unwind(AssertUnwindSafe(|| {
                    assert!(dropped_capture.get());
                    assert_eq!(called.get(), usize::from(admitted));
                    let wire = if admitted {
                        take_wire_trace()
                    } else {
                        assert!(take_wire_trace().is_empty());
                        rejected_wire.take()
                    };
                    assert_eq!(wire, expected_wire, "{case:?}");
                    assert_eq!(P2P_TRACE.take(), expected, "{case:?}");
                    let stages = test_trace_finish();
                    if admitted {
                        assert_eq!(stages, ["unpack", "callback", "send_wait"]);
                        assert_eq!(*p2p_at_callback.borrow(), expected[..callback_prefix]);
                    } else {
                        assert!(stages.is_empty());
                    }
                    assert_eq!(dropped_error.get(), !root && case == Case::Panic);
                    if !root && case == Case::Panic {
                        assert_eq!(
                            *p2p_at_drop.borrow(),
                            expected,
                            "discarded E after send drain"
                        );
                    }
                    match (case, root, panic_drop, result) {
                        (Case::Ok, _, _, Ok(Ok(())))
                        | (Case::Error, true, _, Ok(Err(OverlapError::Callback(_))))
                        | (Case::Error, false, _, Ok(Err(OverlapError::PeerCallbackFailed)))
                        | (Case::Panic, false, false, Ok(Err(OverlapError::PeerPanicked)))
                        | (
                            Case::Workspace,
                            true,
                            _,
                            Ok(Err(OverlapError::Transpose(TransposeError::WorkspaceTooSmall {
                                ..
                            }))),
                        )
                        | (
                            Case::Workspace,
                            false,
                            false,
                            Ok(Err(OverlapError::CollectivePreconditionFailed)),
                        )
                        | (
                            Case::Reserve,
                            _,
                            _,
                            Ok(Err(OverlapError::CollectivePreconditionFailed)),
                        )
                        | (
                            Case::Header | Case::Prefix | Case::Tail,
                            _,
                            _,
                            Ok(Err(OverlapError::Transpose(
                                TransposeError::CollectiveDescriptorMismatch,
                            ))),
                        ) => {}
                        (Case::Panic, true, _, Err(payload)) => {
                            assert_eq!(payload.downcast_ref(), Some(&PanicOrigin::Callback))
                        }
                        (Case::Panic, false, true, Err(payload)) => {
                            assert_eq!(payload.downcast_ref(), Some(&PanicOrigin::DiscardedError))
                        }
                        (Case::Header | Case::Workspace, false, true, Err(payload)) => {
                            assert_eq!(payload.downcast_ref(), Some(&PanicOrigin::UnusedClosure))
                        }
                        other => panic!("unexpected overlap result: {other:?}"),
                    }
                    if IN_PLACE {
                        if admitted && case != Case::Ok {
                            assert!(matches!(array.active_pencil(), Err(ArrayError::Poisoned)));
                        } else {
                            let (pencil, fill) = if admitted { (&dst, 17) } else { (&src, 7) };
                            assert!(array.active_pencil().unwrap().same_layout(pencil));
                            assert!(
                                array
                                    .active_view()
                                    .unwrap()
                                    .as_slice()
                                    .iter()
                                    .all(|&v| v == fill)
                            );
                        }
                    } else {
                        let fill = if admitted { 17 } else { 99 };
                        assert!(destination.as_slice().iter().all(|&v| v == fill));
                    }
                    if !admitted {
                        assert!(ws.send_buffer.iter().all(|&v| v == 42));
                        assert!(ws.receive_buffer.iter().all(|&v| v == 43));
                    }
                }));
                // A failed rank-local assertion must not strand its peers in the next case.
                let mut failed = 0;
                world.all_reduce_into(
                    &i32::from(checks.is_err()),
                    &mut failed,
                    SystemOperation::max(),
                );
                if let Err(payload) = checks {
                    std::panic::resume_unwind(payload);
                }
                assert_eq!(
                    failed, 0,
                    "a peer observed a different overlap trace or exit"
                );
            }
        }
    }
}

#[test]
#[ignore = "run this entry alone under MPI"]
fn views_wire_and_public_exit() {
    exercise::<false>();
}

#[test]
#[ignore = "run this entry alone under MPI"]
fn in_place_wire_and_public_exit() {
    exercise::<true>();
}
