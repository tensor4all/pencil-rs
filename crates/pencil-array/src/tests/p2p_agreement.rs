use super::*;
use crate::preflight::{WORD_CHUNK, agree_descriptor_and_preflight};

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn fused_descriptor_and_failure_precedence() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    assert!(world.size() >= 2);
    let root = world.rank() == 0;
    for len in [
        1,
        WORD_CHUNK - 1,
        WORD_CHUNK,
        WORD_CHUNK + 1,
        2 * WORD_CHUNK,
        2 * WORD_CHUNK + 1,
    ] {
        let begin = |bad_word: Option<usize>| {
            let words = (0..len).map(|i| {
                if root && Some(i) == bad_word {
                    0
                } else {
                    u64::MAX
                }
            });
            let agreement = DescriptorAgreement::begin(&world, len, words);
            assert_eq!(agreement.tail().len(), (len - 1) % WORD_CHUNK + 1);
            agreement
        };
        let local_status = |invalid: bool| {
            if invalid {
                Err(TransposeError::SourceLayoutMismatch)
            } else {
                Ok(())
            }
        };
        let check_p2p = |bad_word: Option<usize>, invalid: bool, reserved: bool| {
            agree_preflight_and_reservation(
                &world,
                &begin(bad_word),
                local_status(invalid),
                reserved,
                TransposeError::CollectivePreconditionFailed,
                TransposeError::PreparationFailed,
            )
        };
        let check_a2a = |bad_word: Option<usize>, invalid: bool| {
            agree_descriptor_and_preflight(
                &world,
                &begin(bad_word),
                local_status(invalid),
                TransposeError::CollectiveDescriptorMismatch,
                TransposeError::CollectivePreconditionFailed,
            )
        };
        for i in [0, len - 1] {
            assert_eq!(
                check_p2p(Some(i), false, true),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
            assert_eq!(
                check_p2p(Some(i), root, root),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
            assert_eq!(
                check_a2a(Some(i), false),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
            assert_eq!(
                check_a2a(Some(i), root),
                Err(TransposeError::CollectiveDescriptorMismatch)
            );
        }
        assert_eq!(
            check_p2p(None, root, root),
            Err(if root {
                TransposeError::SourceLayoutMismatch
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(
            check_p2p(None, false, !root),
            Err(if root {
                TransposeError::PreparationFailed
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(check_p2p(None, false, true), Ok(()));
        assert_eq!(
            check_a2a(None, root),
            Err(if root {
                TransposeError::SourceLayoutMismatch
            } else {
                TransposeError::CollectivePreconditionFailed
            })
        );
        assert_eq!(check_a2a(None, false), Ok(()));
    }
}

/// Plans built from matching inputs on every rank, so plan setup never sees a mismatch.
struct EntrySetup {
    source: Arc<Pencil<2, 1>>,
    destination: Arc<Pencil<2, 1>>,
    extra: ExtraShape,
    all_to_allv: crate::AllToAllvTransposePlan<2, 1>,
    point_to_point: PointToPointTransposePlan<2, 1>,
}

impl EntrySetup {
    /// Runs one execution entry, or its timed variant (another operation word), and checks that
    /// the destination is written exactly when the result is `Ok`.
    fn run<T: Equivalence + Copy + PartialEq>(
        &self,
        (p2p, views): (bool, bool),
        timed: bool,
        [value, fill]: [T; 2],
        full_workspace: bool,
    ) -> Result<(), TransposeError> {
        let plan = if p2p {
            self.point_to_point.workspace_requirements(&self.extra)
        } else {
            self.all_to_allv.workspace_requirements(&self.extra)
        };
        let req = plan.unwrap();
        let len = |n| if full_workspace { n } else { 0 };
        let mut ws = TransposeWorkspace::from_vecs(
            vec![fill; len(req.send_len)],
            vec![fill; len(req.receive_len)],
        );
        let pencils = vec![Arc::clone(&self.source), Arc::clone(&self.destination)];
        let mut array = ManyPencilArray::from_elem(pencils, 0, self.extra.clone(), value).unwrap();
        let (a2a, p2p_plan) = (&self.all_to_allv, &self.point_to_point);
        if !views {
            let result = match (p2p, timed) {
                (false, false) => a2a.execute_in_place(&mut array, &mut ws),
                (false, true) => a2a
                    .execute_in_place_with_timing(&mut array, &mut ws)
                    .map(drop),
                (true, false) => p2p_plan.execute_in_place(&mut array, &mut ws),
                (true, true) => p2p_plan
                    .execute_in_place_with_timing(&mut array, &mut ws)
                    .map(drop),
            };
            assert_eq!(array.active_index().unwrap(), usize::from(result.is_ok()));
            return result;
        }
        let mut out =
            crate::PencilArray::from_elem(Arc::clone(&self.destination), self.extra.clone(), fill)
                .unwrap();
        let (source, destination) = (array.active_view().unwrap(), out.view_mut());
        let result = match (p2p, timed) {
            (false, false) => a2a.execute_views(source, destination, &mut ws),
            (false, true) => a2a
                .execute_views_with_timing(source, destination, &mut ws)
                .map(drop),
            (true, false) => p2p_plan.execute_views(source, destination, &mut ws),
            (true, true) => p2p_plan
                .execute_views_with_timing(source, destination, &mut ws)
                .map(drop),
        };
        let expected = if result.is_ok() { value } else { fill };
        assert!(out.as_slice().iter().all(|&x| x == expected));
        result
    }
}

/// One execution entry per test process, so the first failing assertion is that entry's
/// agreement result: matching calls, a header mismatch, a descriptor mismatch, rank 0's local
/// preflight failure and (point-to-point) rank 0's reservation failure.
fn check_execution_agreement(entry: (bool, bool)) {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    assert!(world.size() >= 2);
    let root = world.rank() == 0;
    let topology = crate::MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
    let source = Pencil::new(Arc::clone(&topology), [6, 8], [0]).unwrap();
    let destination = Pencil::new(Arc::clone(&topology), [6, 8], [1]).unwrap();
    let setup = EntrySetup {
        all_to_allv: crate::AllToAllvTransposePlan::new(
            Arc::clone(&source),
            Arc::clone(&destination),
        )
        .unwrap(),
        point_to_point: PointToPointTransposePlan::new(
            Arc::clone(&source),
            Arc::clone(&destination),
        )
        .unwrap(),
        source,
        destination,
        extra: ExtraShape::new([2]).unwrap(),
    };
    let run = |timed, full_workspace| setup.run(entry, timed, [7_u64, 0], full_workspace);
    let mismatch = Err(TransposeError::CollectiveDescriptorMismatch);
    let peer = Err(TransposeError::CollectivePreconditionFailed);

    assert_eq!(run(false, true), Ok(()), "matching calls");
    // Rank 0 runs the timed variant: only the operation word differs.
    assert_eq!(run(root, true), mismatch, "header mismatch");
    // `i64` and `u64` have one descriptor length: the header agrees, the element words do not.
    let typed = if root {
        setup.run(entry, false, [7_i64, 0], true)
    } else {
        run(false, true)
    };
    assert_eq!(typed, mismatch, "descriptor mismatch");
    let result = run(false, !root);
    if root {
        assert!(
            matches!(result, Err(TransposeError::WorkspaceTooSmall { .. })),
            "local preflight failure: {result:?}"
        );
    } else {
        assert_eq!(result, peer, "peer preflight failure");
    }
    if entry.0 {
        FAIL_RESERVATION.set(root);
        let expected = if root {
            Err(TransposeError::PreparationFailed)
        } else {
            peer
        };
        assert_eq!(run(false, true), expected, "reservation failure");
    }
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn alltoallv_execute_views_agreement() {
    check_execution_agreement((false, true));
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn alltoallv_execute_in_place_agreement() {
    check_execution_agreement((false, false));
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn point_to_point_execute_views_agreement() {
    check_execution_agreement((true, true));
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn point_to_point_execute_in_place_agreement() {
    check_execution_agreement((true, false));
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn last_pair_chunk_boundary_agreement() {
    use crate::preflight::take_wire_trace;
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    assert!(world.size() >= 2);
    let root = world.rank() == 0;
    let topology = crate::MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
    let cart = topology.cartesian().as_raw();
    let source = Pencil::new(Arc::clone(&topology), [6, 8], [0]).unwrap();
    let destination = Pencil::new(Arc::clone(&topology), [6, 8], [1]).unwrap();
    let all_to_allv =
        crate::AllToAllvTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();
    let point_to_point =
        PointToPointTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();

    // `ExtraShape::new([1; 18])` places the `i64`/`u64` type-name mismatch at descriptor word 63
    // (the last pair of the first 64-word prefix chunk, killing a `paired_max_agrees` last-pair
    // skip across all 4 entries), while `[1; 19]` pushes the mismatch into the fused tail chunk
    // (word 65, followed by the 4-word `Equivalence::Out` name); empty workspace guarantees no
    // payload communication even on an unkilled mutant.
    for (label, dims) in [
        ("prefix-chunk last-pair (word 63)", vec![1; 18]),
        ("fused tail-chunk (word 65)", vec![1; 19]),
    ] {
        let extra = ExtraShape::new(dims).unwrap();
        let setup = EntrySetup {
            source: Arc::clone(&source),
            destination: Arc::clone(&destination),
            extra,
            all_to_allv: crate::AllToAllvTransposePlan::new(
                Arc::clone(&source),
                Arc::clone(&destination),
            )
            .unwrap(),
            point_to_point: PointToPointTransposePlan::new(
                Arc::clone(&source),
                Arc::clone(&destination),
            )
            .unwrap(),
        };
        for entry in [(false, true), (false, false), (true, true), (true, false)] {
            take_wire_trace();
            let result = if root {
                setup.run(entry, false, [7_i64, 0], false)
            } else {
                setup.run(entry, false, [7_u64, 0], false)
            };
            assert_eq!(
                result,
                Err(TransposeError::CollectiveDescriptorMismatch),
                "{label} mismatch entry={entry:?}"
            );
            let trace = take_wire_trace();
            assert_eq!(trace[0], ("MAX", "u64", 10, cart), "header allreduce");
            assert_eq!(
                trace[1],
                ("MAX", "u64", 2 * WORD_CHUNK, cart),
                "prefix chunk"
            );
            let expected_bits = if entry.0 { 2 } else { 1 };
            let tail_call = trace.last().unwrap();
            assert_eq!(tail_call.0, "MAX");
            assert_eq!(tail_call.1, "u64");
            assert_eq!(tail_call.3, cart);
            assert!(
                tail_call.2 >= expected_bits + 2 && (tail_call.2 - expected_bits).is_multiple_of(2),
                "fused tail+bits wire count: {trace:?}"
            );
        }
    }
    drop(point_to_point);
    drop(all_to_allv);
}

fn expected_p2p_wire_trace(
    desc_len: usize,
    cart: mpi::ffi::MPI_Comm,
) -> Vec<(&'static str, &'static str, usize, mpi::ffi::MPI_Comm)> {
    let mut trace = vec![("MAX", "u64", 10, cart)];
    let prefix_chunks = (desc_len - 1) / WORD_CHUNK;
    let tail_len = (desc_len - 1) % WORD_CHUNK + 1;
    for _ in 0..prefix_chunks {
        trace.push(("MAX", "u64", 2 * WORD_CHUNK, cart));
    }
    trace.push(("MAX", "u64", 2 + 2 * tail_len, cart));
    trace
}

fn expected_p2p_events<T, const N: usize, const M: usize>(
    plan: &PointToPointTransposePlan<N, M>,
    extra_count: usize,
    ws: &TransposeWorkspace<T>,
    is_views: bool,
) -> Vec<P2pTraceEvent> {
    use mpi::raw::AsRaw;

    let mut events = vec![P2pTraceEvent::Pack];
    let subcomm = plan
        .core
        .source
        .topology()
        .subcommunicator(plan.core.changed_topology_axis)
        .as_raw();
    let self_idx = plan.core.self_peer_index;
    let self_coord = plan.core.segments[self_idx].coordinate;

    if extra_count > 0 {
        let mut recv_count = 0usize;
        for seg in &plan.core.segments {
            if seg.coordinate == self_coord || seg.receive_len == 0 {
                continue;
            }
            let start = seg.receive_displacement * extra_count;
            let len = seg.receive_len * extra_count;
            events.push(P2pTraceEvent::PostRecv {
                comm: subcomm,
                rank: seg.rank as i32,
                ptr: ws.receive_buffer[start..start + len].as_ptr() as usize,
                len,
            });
            recv_count += 1;
        }
        let mut send_waits = Vec::new();
        let (before, from_self) = plan.core.segments.split_at(self_idx);
        for seg in from_self.iter().chain(before) {
            if seg.coordinate == self_coord || seg.send_len == 0 {
                continue;
            }
            let start = seg.send_displacement * extra_count;
            let len = seg.send_len * extra_count;
            let ptr = ws.send_buffer[start..start + len].as_ptr() as usize;
            events.push(P2pTraceEvent::PostSend {
                comm: subcomm,
                rank: seg.rank as i32,
                ptr,
                len,
            });
            send_waits.push(P2pTraceEvent::WaitSend { ptr, len });
        }
        for _ in 0..recv_count {
            events.push(P2pTraceEvent::WaitRecv);
        }
        events.extend(send_waits);
    }

    events.push(if is_views {
        P2pTraceEvent::UnpackViews
    } else {
        P2pTraceEvent::FinishInPlace
    });
    events
}

#[test]
fn local_reservation_stage_cases() {
    // Direct unit check of `local_reservation_stage` across all 4 (preflight_ok, reserved) pairs,
    // kept separate from MPI entry tests so entry-level §4.3 kills prove coverage inside the
    // public entry points themselves.
    assert_eq!(
        local_reservation_stage::<u32, TransposeError>(
            Ok(5),
            true,
            TransposeError::PreparationFailed
        ),
        Ok(5)
    );
    assert_eq!(
        local_reservation_stage::<u32, TransposeError>(
            Ok(5),
            false,
            TransposeError::PreparationFailed
        ),
        Err(TransposeError::PreparationFailed)
    );
    assert_eq!(
        local_reservation_stage::<u32, TransposeError>(
            Err(TransposeError::SourceLayoutMismatch),
            true,
            TransposeError::PreparationFailed
        ),
        Err(TransposeError::SourceLayoutMismatch)
    );
    assert_eq!(
        local_reservation_stage::<u32, TransposeError>(
            Err(TransposeError::SourceLayoutMismatch),
            false,
            TransposeError::PreparationFailed
        ),
        Err(TransposeError::SourceLayoutMismatch)
    );
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn point_to_point_views_protocol_wire_posts_and_exchange() {
    use crate::preflight::take_wire_trace;
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size() as usize;
    assert!(size >= 2);
    let rank = world.rank();
    let root = rank == 0;
    let topology = crate::MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.cartesian().as_raw();
    let source = Pencil::new_permuted(
        Arc::clone(&topology),
        [7, 11],
        [0],
        crate::AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let destination = Pencil::new_permuted(
        Arc::clone(&topology),
        [7, 11],
        [1],
        crate::AxisPermutation::new([0, 1]).unwrap(),
    )
    .unwrap();
    let other_pencil = Pencil::new(Arc::clone(&topology), [7, 11], [0]).unwrap();
    let plan =
        PointToPointTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();
    assert_eq!(plan.core.validated_key(), None);
    let self_seg = plan.core.segments[plan.core.self_peer_index];

    // Verify zero-extra, single-batch (`extra = 1`, slab-split path), and multi-batch (`extra = 3`)
    let max_req = plan
        .workspace_requirements(&ExtraShape::new([3]).unwrap())
        .unwrap();
    let sentinel = 0xdead_beef_u64;
    let mut ws = TransposeWorkspace::from_vecs(
        vec![sentinel; max_req.send_len + 5],
        vec![sentinel; max_req.receive_len + 7],
    );
    // exchanges with excess storage tail preservation, self-segment frames, cache keys, and exact
    // Cartesian wire + subcommunicator P2P traces.
    for extra_dims in [vec![0], vec![1], vec![3]] {
        let extra = ExtraShape::new(extra_dims).unwrap();
        let extra_count = extra.element_count();
        let req = plan.workspace_requirements(&extra).unwrap();
        ws.send_buffer.fill(sentinel);
        ws.receive_buffer.fill(sentinel);

        let src_len = source.local_len() * extra_count;
        let dst_len = destination.local_len() * extra_count;
        let expected_key = transpose_kernel::ExchangeKey {
            extra_count,
            source_len: src_len,
            destination_len: dst_len,
        };
        let mut src_data = vec![0_u64; src_len];
        {
            let mut src_view_mut =
                PencilArrayViewMut::from_slice_mut(&source, &extra, &mut src_data).unwrap();
            let src_ranges = source.local_ranges();
            for e in 0..extra_count {
                for g0 in src_ranges[0].clone() {
                    for g1 in src_ranges[1].clone() {
                        let val = (e as u64 + 1) * 10_000 + (g0 as u64) * 100 + (g1 as u64) + 1;
                        *src_view_mut.get_global_mut(&[e], [g0, g1]).unwrap() = val;
                    }
                }
            }
        }
        let src_view = PencilArrayView::from_slice(&source, &extra, &src_data).unwrap();

        let mut dst_buf = vec![sentinel; dst_len + 9];
        let dst_view =
            PencilArrayViewMut::from_slice_mut(&destination, &extra, &mut dst_buf[..dst_len])
                .unwrap();

        let expected_wire =
            expected_p2p_wire_trace(plan.core.execute_descriptor_len_for::<u64>(&extra), cart);
        let expected_events = expected_p2p_events(&plan, extra_count, &ws, true);

        take_wire_trace();
        P2P_TRACE.with_borrow_mut(Vec::clear);

        plan.execute_views(src_view, dst_view, &mut ws).unwrap();

        assert_eq!(plan.core.validated_key(), Some(expected_key));
        assert_eq!(take_wire_trace(), expected_wire);
        assert_eq!(P2P_TRACE.take(), expected_events);

        // Verify every active destination slot matches global coordinates and all frames hold:
        // destination tail, skipped self-send segment, skipped self-receive segment, and workspace tails.
        let dst_view_ro =
            PencilArrayView::from_slice(&destination, &extra, &dst_buf[..dst_len]).unwrap();
        let dst_ranges = destination.local_ranges();
        for e in 0..extra_count {
            for g0 in dst_ranges[0].clone() {
                for g1 in dst_ranges[1].clone() {
                    let expected = (e as u64 + 1) * 10_000 + (g0 as u64) * 100 + (g1 as u64) + 1;
                    assert_eq!(*dst_view_ro.get_global(&[e], [g0, g1]).unwrap(), expected);
                }
            }
        }
        assert!(dst_buf[dst_len..].iter().all(|&x| x == sentinel));
        let self_send_start = self_seg.send_displacement * extra_count;
        let self_send_end = self_send_start + self_seg.send_len * extra_count;
        assert!(
            ws.send_buffer[self_send_start..self_send_end]
                .iter()
                .all(|&x| x == sentinel),
            "views must not touch skipped self-send workspace slots"
        );
        let self_recv_start = self_seg.receive_displacement * extra_count;
        let self_recv_end = self_recv_start + self_seg.receive_len * extra_count;
        assert!(
            ws.receive_buffer[self_recv_start..self_recv_end]
                .iter()
                .all(|&x| x == sentinel),
            "views must not touch skipped self-receive workspace slots"
        );
        assert!(
            ws.send_buffer[req.send_len..]
                .iter()
                .all(|&x| x == sentinel)
        );
        assert!(
            ws.receive_buffer[req.receive_len..]
                .iter()
                .all(|&x| x == sentinel)
        );

        // Repeat once more on the same key to exercise the cache-hit path.
        let src_view2 = PencilArrayView::from_slice(&source, &extra, &src_data).unwrap();
        let dst_view2 =
            PencilArrayViewMut::from_slice_mut(&destination, &extra, &mut dst_buf[..dst_len])
                .unwrap();
        take_wire_trace();
        P2P_TRACE.with_borrow_mut(Vec::clear);
        plan.execute_views(src_view2, dst_view2, &mut ws).unwrap();
        assert_eq!(plan.core.validated_key(), Some(expected_key));
        assert_eq!(take_wire_trace(), expected_wire);
        assert_eq!(P2P_TRACE.take(), expected_events);
    }

    // Error paths: header mismatch stops after 1 Allreduce without populating cache; layout
    // mismatch, workspace-too-small, and reservation failure emit exact wire calls, zero payload
    // events, and leave destination and workspace untouched.
    let extra = ExtraShape::new([2]).unwrap();
    let req = plan.workspace_requirements(&extra).unwrap();
    let fill = 0xcafe_u64;
    let src_arr =
        crate::PencilArray::from_elem(Arc::clone(&source), extra.clone(), 42_u64).unwrap();
    let bad_src_arr =
        crate::PencilArray::from_elem(Arc::clone(&other_pencil), extra.clone(), 42_u64).unwrap();
    let mut dst_arr =
        crate::PencilArray::from_elem(Arc::clone(&destination), extra.clone(), fill).unwrap();
    let mut ws =
        TransposeWorkspace::from_vecs(vec![fill; req.send_len], vec![fill; req.receive_len]);
    let expected_err_wire =
        expected_p2p_wire_trace(plan.core.execute_descriptor_len_for::<u64>(&extra), cart);

    // 1. Header mismatch on a fresh plan: rank 0 calls timed variant; only header Allreduce runs,
    // 0 payload events, cache stays None, destination and workspace untouched.
    let fresh_plan =
        PointToPointTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    let err = if root {
        fresh_plan
            .execute_views_with_timing(src_arr.view(), dst_arr.view_mut(), &mut ws)
            .map(drop)
    } else {
        fresh_plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws)
    };
    assert_eq!(err, Err(TransposeError::CollectiveDescriptorMismatch));
    assert_eq!(fresh_plan.core.validated_key(), None);
    assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);
    assert!(P2P_TRACE.take().is_empty());
    assert!(dst_arr.as_slice().iter().all(|&x| x == fill));
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 2. Source layout mismatch on rank 0 -> local error on rank 0, peer error on others, 0 payload events.
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    let err = if root {
        plan.execute_views(bad_src_arr.view(), dst_arr.view_mut(), &mut ws)
    } else {
        plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws)
    };
    assert_eq!(
        err,
        Err(if root {
            TransposeError::SourceLayoutMismatch
        } else {
            TransposeError::CollectivePreconditionFailed
        })
    );
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert!(dst_arr.as_slice().iter().all(|&x| x == fill));
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 3. Local reservation failure on rank 0 -> PreparationFailed on rank 0, peer error on others.
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    FAIL_RESERVATION.set(root);
    let err = plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws);
    assert_eq!(
        err,
        Err(if root {
            TransposeError::PreparationFailed
        } else {
            TransposeError::CollectivePreconditionFailed
        })
    );
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert!(dst_arr.as_slice().iter().all(|&x| x == fill));
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 4. Both preflight failure and reservation failure on rank 0 -> preflight error takes precedence.
    let mut small_ws = TransposeWorkspace::from_vecs(Vec::<u64>::new(), Vec::<u64>::new());
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    FAIL_RESERVATION.set(root);
    let err = if root {
        plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut small_ws)
    } else {
        plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws)
    };
    if root {
        assert!(matches!(err, Err(TransposeError::WorkspaceTooSmall { .. })));
    } else {
        assert_eq!(err, Err(TransposeError::CollectivePreconditionFailed));
    }
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert!(dst_arr.as_slice().iter().all(|&x| x == fill));
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));
    FAIL_RESERVATION.set(false);

    // Exercise parallel Exec::copy slab-split (select_slab_split, packed_walk_strides, slab_walk)
    // on a single-batch grid whose per-peer regions reach 2 * MIN_ELEMENTS_PER_TASK (32768).
    if size == 2 {
        let pool = threadteam::Pool::builder().threads(2).build().unwrap();
        let big_src = Pencil::new_permuted(
            Arc::clone(&topology),
            [256, 512],
            [0],
            crate::AxisPermutation::new([1, 0]).unwrap(),
        )
        .unwrap();
        let big_dst = Pencil::new_permuted(
            Arc::clone(&topology),
            [256, 512],
            [1],
            crate::AxisPermutation::new([0, 1]).unwrap(),
        )
        .unwrap();
        let big_plan =
            PointToPointTransposePlan::new(Arc::clone(&big_src), Arc::clone(&big_dst)).unwrap();
        let empty_extra = ExtraShape::scalar();
        let big_req = big_plan.workspace_requirements(&empty_extra).unwrap();
        let mut big_ws = TransposeWorkspace::from_vecs(
            vec![0u64; big_req.send_len],
            vec![0u64; big_req.receive_len],
        );
        let mut s_arr =
            crate::PencilArray::from_elem(Arc::clone(&big_src), empty_extra.clone(), 0u64).unwrap();
        let s_ranges = big_src.local_ranges();
        for g0 in s_ranges[0].clone() {
            for g1 in s_ranges[1].clone() {
                *s_arr.get_global_mut(&[], [g0, g1]).unwrap() = (g0 as u64) * 1000 + (g1 as u64);
            }
        }
        let mut d_arr =
            crate::PencilArray::from_elem(Arc::clone(&big_dst), empty_extra, 0u64).unwrap();
        let exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
        big_plan
            .execute_views_with_exec(s_arr.view(), d_arr.view_mut(), &mut big_ws, exec)
            .unwrap();
        let d_ranges = big_dst.local_ranges();
        for g0 in d_ranges[0].clone() {
            for g1 in d_ranges[1].clone() {
                assert_eq!(
                    *d_arr.get_global(&[], [g0, g1]).unwrap(),
                    (g0 as u64) * 1000 + (g1 as u64)
                );
            }
        }
    }
}

#[test]
#[ignore = "run in an isolated MPI test process with at least two ranks"]
fn point_to_point_in_place_protocol_wire_posts_and_state() {
    use crate::preflight::take_wire_trace;
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size() as usize;
    assert!(size >= 2);
    let rank = world.rank();
    let root = rank == 0;
    let topology = crate::MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.cartesian().as_raw();
    let source = Pencil::new_permuted(
        Arc::clone(&topology),
        [7, 11],
        [0],
        crate::AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let destination = Pencil::new_permuted(
        Arc::clone(&topology),
        [7, 11],
        [1],
        crate::AxisPermutation::new([0, 1]).unwrap(),
    )
    .unwrap();
    let plan =
        PointToPointTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();
    assert_eq!(plan.core.validated_key(), None);
    let self_seg = plan.core.segments[plan.core.self_peer_index];

    let max_req = plan
        .workspace_requirements(&ExtraShape::new([3]).unwrap())
        .unwrap();
    let sentinel = 0xfeed_face_u64;
    let mut ws = TransposeWorkspace::from_vecs(
        vec![sentinel; max_req.send_len + 4],
        vec![sentinel; max_req.receive_len + 6],
    );
    // Success across extra = 0, 1 (slab-split), and 3 (multi-batch) with excess storage tail,
    // self-receive & workspace tail frames, cache keys, and exact Cartesian wire + P2P traces.
    for extra_dims in [vec![0], vec![1], vec![3]] {
        let extra = ExtraShape::new(extra_dims).unwrap();
        let extra_count = extra.element_count();
        let req = plan.workspace_requirements(&extra).unwrap();
        ws.send_buffer.fill(sentinel);
        ws.receive_buffer.fill(sentinel);

        let min_len = source.local_len().max(destination.local_len()) * extra_count;
        let src_len = source.local_len() * extra_count;
        let dst_len = destination.local_len() * extra_count;
        let expected_key = transpose_kernel::ExchangeKey {
            extra_count,
            source_len: src_len,
            destination_len: dst_len,
        };
        let storage = vec![sentinel; min_len];
        let mut array = ManyPencilArray::from_vec_preserving(
            vec![Arc::clone(&source), Arc::clone(&destination)],
            0,
            extra.clone(),
            storage,
        )
        .unwrap();
        {
            let mut v = array.active_view_mut().unwrap();
            let src_ranges = source.local_ranges();
            for e in 0..extra_count {
                for g0 in src_ranges[0].clone() {
                    for g1 in src_ranges[1].clone() {
                        let val = (e as u64 + 1) * 20_000 + (g0 as u64) * 100 + (g1 as u64) + 1;
                        *v.get_global_mut(&[e], [g0, g1]).unwrap() = val;
                    }
                }
            }
        }
        let tail_before: Vec<u64> = if dst_len < src_len {
            array.active_view().unwrap().as_slice()[dst_len..src_len].to_vec()
        } else {
            vec![sentinel; min_len - dst_len]
        };

        let expected_wire =
            expected_p2p_wire_trace(plan.core.execute_descriptor_len_for::<u64>(&extra), cart);
        let expected_events = expected_p2p_events(&plan, extra_count, &ws, false);

        take_wire_trace();
        P2P_TRACE.with_borrow_mut(Vec::clear);

        plan.execute_in_place(&mut array, &mut ws).unwrap();

        assert_eq!(plan.core.validated_key(), Some(expected_key));
        assert_eq!(take_wire_trace(), expected_wire);
        assert_eq!(P2P_TRACE.take(), expected_events);

        assert_eq!(array.active_index(), Ok(1));
        {
            let view = array.active_view().unwrap();
            let dst_ranges = destination.local_ranges();
            for e in 0..extra_count {
                for g0 in dst_ranges[0].clone() {
                    for g1 in dst_ranges[1].clone() {
                        let expected =
                            (e as u64 + 1) * 20_000 + (g0 as u64) * 100 + (g1 as u64) + 1;
                        assert_eq!(*view.get_global(&[e], [g0, g1]).unwrap(), expected);
                    }
                }
            }
        }
        let self_recv_start = self_seg.receive_displacement * extra_count;
        let self_recv_end = self_recv_start + self_seg.receive_len * extra_count;
        assert!(
            ws.receive_buffer[self_recv_start..self_recv_end]
                .iter()
                .all(|&x| x == sentinel),
            "in-place must not touch skipped self-receive workspace slots"
        );
        assert!(
            ws.send_buffer[req.send_len..]
                .iter()
                .all(|&x| x == sentinel)
        );
        assert!(
            ws.receive_buffer[req.receive_len..]
                .iter()
                .all(|&x| x == sentinel)
        );
        let raw = array.into_storage();
        assert_eq!(&raw[dst_len..], &tail_before[..]);

        // Repeat once more on the same key to exercise the cache-hit path.
        let mut array2 = ManyPencilArray::from_elem(
            vec![Arc::clone(&source), Arc::clone(&destination)],
            0,
            extra.clone(),
            7_u64,
        )
        .unwrap();
        take_wire_trace();
        P2P_TRACE.with_borrow_mut(Vec::clear);
        plan.execute_in_place(&mut array2, &mut ws).unwrap();
        assert_eq!(plan.core.validated_key(), Some(expected_key));
        assert_eq!(take_wire_trace(), expected_wire);
        assert_eq!(P2P_TRACE.take(), expected_events);
        assert_eq!(array2.active_index(), Ok(1));
    }

    // Error paths: header mismatch, unregistered destination, wrong active layout, poisoned array,
    // reservation failure, and preflight+reservation failure preserve active layout, storage, and
    // workspace and emit exact wire calls with zero payload events.
    let extra = ExtraShape::new([2]).unwrap();
    let req = plan.workspace_requirements(&extra).unwrap();
    let fill = 0x5555_u64;
    let mut ws =
        TransposeWorkspace::from_vecs(vec![fill; req.send_len], vec![fill; req.receive_len]);
    let mut array = ManyPencilArray::from_elem(
        vec![Arc::clone(&source), Arc::clone(&destination)],
        0,
        extra.clone(),
        fill,
    )
    .unwrap();
    let expected_err_wire =
        expected_p2p_wire_trace(plan.core.execute_descriptor_len_for::<u64>(&extra), cart);

    // 1. Header mismatch on a fresh plan stops after header Allreduce without caching.
    let fresh_plan =
        PointToPointTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    let err = if root {
        fresh_plan
            .execute_in_place_with_timing(&mut array, &mut ws)
            .map(drop)
    } else {
        fresh_plan.execute_in_place(&mut array, &mut ws)
    };
    assert_eq!(err, Err(TransposeError::CollectiveDescriptorMismatch));
    assert_eq!(fresh_plan.core.validated_key(), None);
    assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);
    assert!(P2P_TRACE.take().is_empty());
    assert_eq!(array.active_index(), Ok(0));
    assert!(
        array
            .active_view()
            .unwrap()
            .as_slice()
            .iter()
            .all(|&x| x == fill)
    );
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 2. Unregistered destination on rank 0 -> DestinationLayoutMismatch on rank 0, peer error on others.
    let mut unreg =
        ManyPencilArray::from_elem(vec![Arc::clone(&source)], 0, extra.clone(), fill).unwrap();
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    let err = if root {
        plan.execute_in_place(&mut unreg, &mut ws)
    } else {
        plan.execute_in_place(&mut array, &mut ws)
    };
    assert_eq!(
        err,
        Err(if root {
            TransposeError::DestinationLayoutMismatch
        } else {
            TransposeError::CollectivePreconditionFailed
        })
    );
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert_eq!(array.active_index(), Ok(0));
    assert_eq!(unreg.active_index(), Ok(0));
    assert!(
        unreg
            .active_view()
            .unwrap()
            .as_slice()
            .iter()
            .all(|&x| x == fill)
    );
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 3. Reservation failure on rank 0 -> PreparationFailed on rank 0, peer error on others, state preserved.
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    FAIL_RESERVATION.set(root);
    let err = plan.execute_in_place(&mut array, &mut ws);
    assert_eq!(
        err,
        Err(if root {
            TransposeError::PreparationFailed
        } else {
            TransposeError::CollectivePreconditionFailed
        })
    );
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert_eq!(array.active_index(), Ok(0));
    assert!(
        array
            .active_view()
            .unwrap()
            .as_slice()
            .iter()
            .all(|&x| x == fill)
    );
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 4. Active layout mismatch on rank 0 -> SourceLayoutMismatch on rank 0, peer error on others.
    let mut wrong_active = ManyPencilArray::from_elem(
        vec![Arc::clone(&source), Arc::clone(&destination)],
        1,
        extra.clone(),
        fill,
    )
    .unwrap();
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    let err = if root {
        plan.execute_in_place(&mut wrong_active, &mut ws)
    } else {
        plan.execute_in_place(&mut array, &mut ws)
    };
    assert_eq!(
        err,
        Err(if root {
            TransposeError::SourceLayoutMismatch
        } else {
            TransposeError::CollectivePreconditionFailed
        })
    );
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert_eq!(array.active_index(), Ok(0));
    assert_eq!(wrong_active.active_index(), Ok(1));
    assert!(
        wrong_active
            .active_view()
            .unwrap()
            .as_slice()
            .iter()
            .all(|&x| x == fill)
    );
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 5. Poisoned array on rank 0 -> ArrayError::Poisoned on rank 0, peer error on others.
    let mut poisoned = ManyPencilArray::from_elem(
        vec![Arc::clone(&source), Arc::clone(&destination)],
        0,
        extra.clone(),
        fill,
    )
    .unwrap();
    if root {
        let _ = poisoned.overwrite_with(&destination, |_| Err::<(), _>(()));
    }
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    let err = if root {
        plan.execute_in_place(&mut poisoned, &mut ws)
    } else {
        plan.execute_in_place(&mut array, &mut ws)
    };
    assert_eq!(
        err,
        Err(if root {
            TransposeError::Array(crate::ArrayError::Poisoned)
        } else {
            TransposeError::CollectivePreconditionFailed
        })
    );
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert_eq!(array.active_index(), Ok(0));
    if root {
        assert_eq!(poisoned.active_index(), Err(crate::ArrayError::Poisoned));
    }
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));

    // 6. Both preflight failure and reservation failure on rank 0 -> preflight error takes precedence.
    let mut small_ws = TransposeWorkspace::from_vecs(Vec::<u64>::new(), Vec::<u64>::new());
    take_wire_trace();
    P2P_TRACE.with_borrow_mut(Vec::clear);
    FAIL_RESERVATION.set(root);
    let err = if root {
        plan.execute_in_place(&mut array, &mut small_ws)
    } else {
        plan.execute_in_place(&mut array, &mut ws)
    };
    if root {
        assert!(matches!(err, Err(TransposeError::WorkspaceTooSmall { .. })));
    } else {
        assert_eq!(err, Err(TransposeError::CollectivePreconditionFailed));
    }
    assert_eq!(take_wire_trace(), expected_err_wire);
    assert!(P2P_TRACE.take().is_empty());
    assert_eq!(array.active_index(), Ok(0));
    assert!(
        array
            .active_view()
            .unwrap()
            .as_slice()
            .iter()
            .all(|&x| x == fill)
    );
    assert!(ws.send_buffer.iter().all(|&x| x == fill));
    assert!(ws.receive_buffer.iter().all(|&x| x == fill));
    FAIL_RESERVATION.set(false);

    // Exercise parallel Exec::copy slab-split in-place (select_slab_split, packed_walk_strides, slab_walk).
    if size == 2 {
        let pool = threadteam::Pool::builder().threads(2).build().unwrap();
        let big_src = Pencil::new_permuted(
            Arc::clone(&topology),
            [256, 512],
            [0],
            crate::AxisPermutation::new([1, 0]).unwrap(),
        )
        .unwrap();
        let big_dst = Pencil::new_permuted(
            Arc::clone(&topology),
            [256, 512],
            [1],
            crate::AxisPermutation::new([0, 1]).unwrap(),
        )
        .unwrap();
        let big_plan =
            PointToPointTransposePlan::new(Arc::clone(&big_src), Arc::clone(&big_dst)).unwrap();
        let empty_extra = ExtraShape::scalar();
        let big_req = big_plan.workspace_requirements(&empty_extra).unwrap();
        let mut big_ws = TransposeWorkspace::from_vecs(
            vec![0u64; big_req.send_len],
            vec![0u64; big_req.receive_len],
        );
        let mut big_arr = ManyPencilArray::from_elem(
            vec![Arc::clone(&big_src), Arc::clone(&big_dst)],
            0,
            empty_extra,
            0u64,
        )
        .unwrap();
        {
            let mut v = big_arr.active_view_mut().unwrap();
            let s_ranges = big_src.local_ranges();
            for g0 in s_ranges[0].clone() {
                for g1 in s_ranges[1].clone() {
                    *v.get_global_mut(&[], [g0, g1]).unwrap() = (g0 as u64) * 1000 + (g1 as u64);
                }
            }
        }
        let exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
        big_plan
            .execute_in_place_with_exec(&mut big_arr, &mut big_ws, exec)
            .unwrap();
        assert_eq!(big_arr.active_index(), Ok(1));
        let v = big_arr.active_view().unwrap();
        let d_ranges = big_dst.local_ranges();
        for g0 in d_ranges[0].clone() {
            for g1 in d_ranges[1].clone() {
                assert_eq!(
                    *v.get_global(&[], [g0, g1]).unwrap(),
                    (g0 as u64) * 1000 + (g1 as u64)
                );
            }
        }
    }
}
