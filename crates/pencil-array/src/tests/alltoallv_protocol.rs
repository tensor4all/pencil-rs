use std::sync::Arc;

use mpi::{
    datatype::{Datatype, Equivalence, SystemDatatype, UncommittedDatatype, UserDatatype},
    raw::AsRaw,
    traits::Communicator,
};

use super::*;
use crate::{
    ArrayError, AxisPermutation, ExtraShape, ManyPencilArray, MpiTopology, Pencil, PencilArray,
    preflight::{HEADER_WORDS, WORD_CHUNK, take_protocol_trace, take_wire_trace},
    transpose::TransposeError,
    transpose_kernel::{self, ExchangeKey},
};

#[derive(Clone, Copy)]
struct OutLastA(SystemDatatype);

#[derive(Clone, Copy)]
struct OutLastB(SystemDatatype);

// SAFETY: transparent wrapper around a committed MPI system datatype.
unsafe impl AsRaw for OutLastA {
    type Raw = <SystemDatatype as AsRaw>::Raw;
    fn as_raw(&self) -> Self::Raw {
        self.0.as_raw()
    }
}

// SAFETY: transparent wrapper around a committed MPI system datatype.
unsafe impl AsRaw for OutLastB {
    type Raw = <SystemDatatype as AsRaw>::Raw;
    fn as_raw(&self) -> Self::Raw {
        self.0.as_raw()
    }
}

impl UncommittedDatatype for OutLastA {
    type DuplicatedDatatype = UserDatatype;
}

impl UncommittedDatatype for OutLastB {
    type DuplicatedDatatype = UserDatatype;
}

impl Datatype for OutLastA {}
impl Datatype for OutLastB {}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LastWordA(u64);

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LastWordB(u64);

// SAFETY: transparent over `u64` with matching `SystemDatatype`.
unsafe impl Equivalence for LastWordA {
    type Out = OutLastA;
    fn equivalent_datatype() -> Self::Out {
        OutLastA(<u64 as Equivalence>::equivalent_datatype())
    }
}

// SAFETY: transparent over `u64` with matching `SystemDatatype`.
unsafe impl Equivalence for LastWordB {
    type Out = OutLastB;
    fn equivalent_datatype() -> Self::Out {
        OutLastB(<u64 as Equivalence>::equivalent_datatype())
    }
}

fn clear_traces() {
    let _ = take_wire_trace();
    let _ = take_protocol_trace();
}

fn expected_descriptor_len<T: Equivalence, const N: usize, const M: usize>(
    source_extra: &ExtraShape,
    destination_extra: &ExtraShape,
) -> usize {
    let plan_len = transpose_kernel::plan_descriptor_len(N, M).ok().unwrap();
    transpose_kernel::execute_descriptor_len(
        plan_len,
        source_extra.dimensions().len(),
        destination_extra.dimensions().len(),
        std::any::type_name::<T>().len(),
        std::any::type_name::<T::Out>().len(),
    )
}

fn expected_preflight_wire_calls(
    cart: mpi::ffi::MPI_Comm,
    descriptor_len: usize,
) -> Vec<AllToAllvStage> {
    let mut calls = vec![("Allreduce", "MAX", "u64", Some(2 * HEADER_WORDS), cart)];
    let prefix_chunks = (descriptor_len - 1) / WORD_CHUNK;
    for _ in 0..prefix_chunks {
        calls.push(("Allreduce", "MAX", "u64", Some(2 * WORD_CHUNK), cart));
    }
    let tail_len = descriptor_len - prefix_chunks * WORD_CHUNK;
    calls.push(("Allreduce", "MAX", "u64", Some(1 + 2 * tail_len), cart));
    calls.into_iter().map(AllToAllvStage::Wire).collect()
}

fn assert_payload_trace(
    plan: &AllToAllvTransposePlan<2, 1>,
    src: &Pencil<2, 1>,
    dst: &Pencil<2, 1>,
    extra: &ExtraShape,
    in_place: bool,
) {
    let topology = src.topology();
    let [rank] = *topology.local_coords();
    let [size] = *topology.process_grid();
    let batch = extra.element_count();
    let send_len = src.local_len() * batch;
    let receive_len = dst.local_len() * batch;
    let partition = |sending: bool| {
        let mut total = 0;
        (0..size)
            .map(|peer| {
                let len = if sending {
                    src.local_ranges()[0].len() * dst.ranges_at([peer]).unwrap()[1].len()
                } else {
                    dst.local_ranges()[1].len() * src.ranges_at([peer]).unwrap()[0].len()
                } * batch;
                let count = if peer == rank { 0 } else { len };
                let displacement = total;
                total += len;
                (
                    mpi::Count::try_from(count).unwrap(),
                    mpi::Count::try_from(displacement).unwrap(),
                )
            })
            .unzip()
    };
    let (send_counts, send_displacements) = partition(true);
    let (receive_counts, receive_displacements) = partition(false);
    let cart = plan.cart_comm_raw();
    let mut expected =
        expected_preflight_wire_calls(cart, expected_descriptor_len::<u64, 2, 1>(extra, extra));
    expected.extend([
        AllToAllvStage::PreflightOk,
        AllToAllvStage::Pack {
            skip_self: !in_place,
            send_len,
        },
        AllToAllvStage::Exchange {
            comm: plan.subcomm_raw(),
            cart,
            axis: 0,
            coords: vec![rank],
            sub_rank: mpi::Rank::try_from(rank).unwrap(),
            dtype: "u64",
            send_len,
            receive_len,
            send_counts,
            send_displacements,
            receive_counts,
            receive_displacements,
        },
    ]);
    if in_place {
        expected.extend([
            AllToAllvStage::BeginWrite,
            AllToAllvStage::UnpackInPlace {
                send_len,
                receive_len,
            },
            AllToAllvStage::Commit(1),
        ]);
    } else {
        expected.push(AllToAllvStage::UnpackViews {
            receive_len,
            destination_len: receive_len,
        });
    }
    assert_eq!(take_protocol_trace(), expected);
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Partial(u64, u64, u64);

// SAFETY: offsets 0 and 16 are the first and last u64 fields; the datatype's
// extent is 24, matching the stride of this repr(C) triple. The middle field is omitted.
unsafe impl Equivalence for Partial {
    type Out = UserDatatype;
    fn equivalent_datatype() -> Self::Out {
        UserDatatype::structured(&[1, 1], &[0, 16], &[u64::equivalent_datatype(); 2])
    }
}

fn assert_two_rank_contracts(topology: &Arc<MpiTopology<1>>, in_place: bool) {
    if topology.process_grid() != &[2] {
        return;
    }
    let [rank] = *topology.local_coords();
    let src = Pencil::new(Arc::clone(topology), [2, 2], [0]).unwrap();
    let dst = Pencil::new(Arc::clone(topology), [2, 2], [1]).unwrap();
    let plan = AllToAllvTransposePlan::new(Arc::clone(&src), Arc::clone(&dst)).unwrap();
    let batch = rank + 2;
    let extra = ExtraShape::new([batch]).unwrap();
    let mut ws = TransposeWorkspace::from_vecs(vec![-1; 2 * batch], vec![-2; 2 * batch]);
    clear_traces();
    let result = if in_place {
        let mut array = ManyPencilArray::from_elem(
            vec![Arc::clone(&src), Arc::clone(&dst)],
            0,
            extra.clone(),
            8,
        )
        .unwrap();
        let result = plan.execute_in_place(&mut array, &mut ws);
        assert_eq!(array.active_index().unwrap(), 0);
        assert_eq!(array.active_view().unwrap().as_slice(), vec![8; 2 * batch]);
        result
    } else {
        let source = PencilArray::from_elem(Arc::clone(&src), extra.clone(), 8).unwrap();
        let mut dest = PencilArray::from_elem(Arc::clone(&dst), extra.clone(), 9).unwrap();
        let result = plan.execute_views(source.view(), dest.view_mut(), &mut ws);
        assert_eq!(dest.as_slice(), vec![9; 2 * batch]);
        result
    };
    assert_eq!(result, Err(TransposeError::CollectiveDescriptorMismatch));
    assert_eq!(
        plan.validated_key(),
        Some(ExchangeKey {
            extra_count: batch,
            source_len: 2 * batch,
            destination_len: 2 * batch,
        })
    );
    assert_eq!(
        take_protocol_trace(),
        expected_preflight_wire_calls(
            plan.cart_comm_raw(),
            expected_descriptor_len::<i32, 2, 1>(&extra, &extra),
        )
    );
    assert_eq!(ws.send_buffer, vec![-1; 2 * batch]);
    assert_eq!(ws.receive_buffer, vec![-2; 2 * batch]);

    let extra = ExtraShape::scalar();
    let source = Partial(10 + rank as u64, 42, rank as u64);
    let before = [
        Partial(0, 300 + 2 * rank as u64, 0),
        Partial(0, 301 + 2 * rank as u64, 0),
    ];
    let tail = Partial(0, 999, 0);
    let mut ws = TransposeWorkspace::from_vecs(vec![tail; 3], vec![before[0], before[1], tail]);
    let mut expected = before;
    let remote = 1 - rank;
    expected[rank] = source;
    expected[remote] = Partial(10 + remote as u64, before[remote].1, remote as u64);
    if in_place {
        let mut array = ManyPencilArray::from_elem(vec![src, dst], 0, extra, source).unwrap();
        plan.execute_in_place(&mut array, &mut ws).unwrap();
        assert_eq!(array.active_index().unwrap(), 1);
        let view = array.active_view().unwrap();
        for (g0, value) in expected.into_iter().enumerate() {
            assert_eq!(view.get_global(&[], [g0, rank]), Some(&value));
        }
    } else {
        let source = PencilArray::from_elem(src, extra.clone(), source).unwrap();
        let mut dest = PencilArray::from_elem(dst, extra, tail).unwrap();
        plan.execute_views(source.view(), dest.view_mut(), &mut ws)
            .unwrap();
        for (g0, value) in expected.into_iter().enumerate() {
            assert_eq!(dest.view().get_global(&[], [g0, rank]), Some(&value));
        }
    }
    assert_eq!(ws.receive_buffer[rank], before[rank]);
    assert_eq!(ws.receive_buffer[remote], expected[remote]);
    assert_eq!(ws.receive_buffer[2], tail);
    assert_eq!(ws.send_buffer[rank], if in_place { source } else { tail });
    assert_eq!(ws.send_buffer[2], tail);
}

fn encode_point(g0: usize, g1: usize, batch: usize) -> u64 {
    ((batch as u64) << 32) ^ ((g0 as u64) << 16) ^ (g1 as u64) ^ 0x5A5A_0000_0000_0001
}

fn encode_point_u32(g0: usize, g1: usize) -> u32 {
    ((g0 as u32) << 16) ^ (g1 as u32) ^ 0xA5A5_0001
}

fn fill_source_2d(array: &mut PencilArray<u64, 2, 1>) {
    let ranges = array.pencil().local_ranges().clone();
    let batch_count = array.extra_shape().element_count();
    let mut view = array.view_mut();
    for g0 in ranges[0].clone() {
        for g1 in ranges[1].clone() {
            for b in 0..batch_count {
                *view.get_global_mut(&[b], [g0, g1]).unwrap() = encode_point(g0, g1, b);
            }
        }
    }
}

fn fill_many_source_2d(array: &mut ManyPencilArray<u64, 2, 1>) {
    let ranges = array.active_pencil().unwrap().local_ranges().clone();
    let batch_count = array.extra_shape().element_count();
    let mut view = array.active_view_mut().unwrap();
    for g0 in ranges[0].clone() {
        for g1 in ranges[1].clone() {
            for b in 0..batch_count {
                *view.get_global_mut(&[b], [g0, g1]).unwrap() = encode_point(g0, g1, b);
            }
        }
    }
}

fn assert_destination_2d(view: &crate::PencilArrayView<'_, u64, 2, 1>) {
    let ranges = view.pencil().local_ranges().clone();
    let batch_count = view.extra_shape().element_count();
    for g0 in ranges[0].clone() {
        for g1 in ranges[1].clone() {
            for b in 0..batch_count {
                assert_eq!(
                    *view.get_global(&[b], [g0, g1]).unwrap(),
                    encode_point(g0, g1, b),
                    "mismatch at global [{g0}, {g1}] batch {b}"
                );
            }
        }
    }
}

fn assert_self_segment_sentinel(
    plan: &AllToAllvTransposePlan<2, 1>,
    workspace: &TransposeWorkspace<u64>,
    extra_count: usize,
    sentinel: u64,
    check_send_untouched: bool,
    check_send_packed: bool,
) {
    let seg = plan.self_peer_segment();
    let recv_start = seg.receive_displacement * extra_count;
    let recv_end = recv_start + seg.receive_len * extra_count;
    assert!(
        workspace.receive_buffer[recv_start..recv_end]
            .iter()
            .all(|&v| v == sentinel),
        "Alltoallv clobbered self-receive segment [{recv_start}..{recv_end}]"
    );
    let send_start = seg.send_displacement * extra_count;
    let send_end = send_start + seg.send_len * extra_count;
    if check_send_untouched {
        assert!(
            workspace.send_buffer[send_start..send_end]
                .iter()
                .all(|&v| v == sentinel),
            "views pack clobbered skipped self-send segment [{send_start}..{send_end}]"
        );
    }
    if check_send_packed && send_start < send_end {
        assert!(
            workspace.send_buffer[send_start..send_end]
                .iter()
                .all(|&v| v != sentinel),
            "in-place pack failed to populate self-send segment [{send_start}..{send_end}]"
        );
    }
}

#[test]
#[ignore = "run in an isolated MPI test process across 1, 2, or 4 ranks"]
fn alltoallv_views_protocol_wire_cache_and_exchange() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size() as usize;
    let root = world.rank() == 0;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    assert_two_rank_contracts(&topology, false);

    // 1. Uneven 4-rank send totals ([14, 10] on 4 ranks -> local lengths [40, 40, 30, 30])
    //    with permuted destination layout [1, 0].
    let src_pencil = Pencil::new(Arc::clone(&topology), [14, 10], [0]).unwrap();
    let dst_pencil = Pencil::new(Arc::clone(&topology), [14, 10], [1])
        .unwrap()
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();
    let plan =
        AllToAllvTransposePlan::new(Arc::clone(&src_pencil), Arc::clone(&dst_pencil)).unwrap();
    assert_eq!(plan.validated_key(), None);

    let extra2 = ExtraShape::new([2]).unwrap();
    let req2 = plan.workspace_requirements(&extra2).unwrap();
    let send_sentinel = 0xDEAD_BEEF_1111_2222_u64;
    let recv_sentinel = 0xCAFE_BABE_3333_4444_u64;
    let dst_sentinel = 0x1234_5678_9ABC_DEF0_u64;
    let tail_pad = 7usize;

    let mut src_arr =
        PencilArray::from_elem(Arc::clone(&src_pencil), extra2.clone(), 0u64).unwrap();
    fill_source_2d(&mut src_arr);
    let mut dst_arr =
        PencilArray::from_elem(Arc::clone(&dst_pencil), extra2.clone(), dst_sentinel).unwrap();
    let mut ws = TransposeWorkspace::from_vecs(
        vec![send_sentinel; req2.send_len + tail_pad],
        vec![recv_sentinel; req2.receive_len + tail_pad],
    );

    // 1a. Multi-rank header mismatch: rank 0 uses extra rank 1 vs rank > 0 extra rank 2
    //     (different descriptor_len in header[4] -> single 10-word MAX, zero payload).
    if size >= 2 {
        let mismatch_extra = if root {
            ExtraShape::new([2]).unwrap()
        } else {
            ExtraShape::new([2, 1]).unwrap()
        };
        let s_m =
            PencilArray::from_elem(Arc::clone(&src_pencil), mismatch_extra.clone(), 9u64).unwrap();
        let mut d_m =
            PencilArray::from_elem(Arc::clone(&dst_pencil), mismatch_extra, dst_sentinel).unwrap();
        clear_traces();
        let err = plan.execute_views(s_m.view(), d_m.view_mut(), &mut ws);
        assert_eq!(err, Err(TransposeError::CollectiveDescriptorMismatch));
        assert_eq!(
            take_protocol_trace(),
            [AllToAllvStage::Wire((
                "Allreduce",
                "MAX",
                "u64",
                Some(2 * HEADER_WORDS),
                plan.cart_comm_raw()
            ))]
        );
        assert!(d_m.as_slice().iter().all(|&v| v == dst_sentinel));
        assert_eq!(plan.validated_key(), None);

        // 1b. Prefix chunk descriptor mismatch (extra rank 60 -> descriptor_len > 64; differs in
        //     first extra extent so header[4] matches, prefix chunk disagrees).
        let mut long_dims = vec![1usize; 60];
        if root {
            long_dims[0] = 2;
        }
        let long_extra = ExtraShape::new(long_dims).unwrap();
        let s_long =
            PencilArray::from_elem(Arc::clone(&src_pencil), long_extra.clone(), 5u64).unwrap();
        let mut d_long =
            PencilArray::from_elem(Arc::clone(&dst_pencil), long_extra.clone(), dst_sentinel)
                .unwrap();
        let desc_len_long = expected_descriptor_len::<u64, 2, 1>(&long_extra, &long_extra);
        assert!(desc_len_long > WORD_CHUNK);
        clear_traces();
        let err = plan.execute_views(s_long.view(), d_long.view_mut(), &mut ws);
        assert_eq!(err, Err(TransposeError::CollectiveDescriptorMismatch));
        assert_eq!(
            take_protocol_trace(),
            expected_preflight_wire_calls(plan.cart_comm_raw(), desc_len_long)
        );
        assert!(d_long.as_slice().iter().all(|&v| v == dst_sentinel));

        // 1c. Tail descriptor mismatch (`i64` vs `u64` in element_name).
        let desc_len_u64 = expected_descriptor_len::<u64, 2, 1>(&extra2, &extra2);
        assert_eq!(
            desc_len_u64,
            expected_descriptor_len::<i64, 2, 1>(&extra2, &extra2)
        );
        clear_traces();
        let err = if root {
            let si = PencilArray::from_elem(Arc::clone(&src_pencil), extra2.clone(), 5i64).unwrap();
            let mut di =
                PencilArray::from_elem(Arc::clone(&dst_pencil), extra2.clone(), -1i64).unwrap();
            let mut wsi = TransposeWorkspace::from_vecs(
                vec![-2i64; req2.send_len],
                vec![-3i64; req2.receive_len],
            );
            plan.execute_views(si.view(), di.view_mut(), &mut wsi)
        } else {
            plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws)
        };
        assert_eq!(err, Err(TransposeError::CollectiveDescriptorMismatch));
        assert_eq!(
            take_protocol_trace(),
            expected_preflight_wire_calls(plan.cart_comm_raw(), desc_len_u64)
        );

        // 1d. Exact LAST-WORD boundary mismatch (`OutLastA` vs `OutLastB` differ only in the final
        //     byte of `output_name`, index `descriptor_len - 1`).
        let desc_len_last = expected_descriptor_len::<LastWordA, 2, 1>(&extra2, &extra2);
        assert_eq!(
            desc_len_last,
            expected_descriptor_len::<LastWordB, 2, 1>(&extra2, &extra2)
        );
        clear_traces();
        let err = if root {
            let sa = PencilArray::from_elem(Arc::clone(&src_pencil), extra2.clone(), LastWordA(1))
                .unwrap();
            let mut da =
                PencilArray::from_elem(Arc::clone(&dst_pencil), extra2.clone(), LastWordA(2))
                    .unwrap();
            let mut wsa = TransposeWorkspace::from_vecs(
                vec![LastWordA(3); req2.send_len],
                vec![LastWordA(4); req2.receive_len],
            );
            plan.execute_views(sa.view(), da.view_mut(), &mut wsa)
        } else {
            let sb = PencilArray::from_elem(Arc::clone(&src_pencil), extra2.clone(), LastWordB(1))
                .unwrap();
            let mut db =
                PencilArray::from_elem(Arc::clone(&dst_pencil), extra2.clone(), LastWordB(2))
                    .unwrap();
            let mut wsb = TransposeWorkspace::from_vecs(
                vec![LastWordB(3); req2.send_len],
                vec![LastWordB(4); req2.receive_len],
            );
            plan.execute_views(sb.view(), db.view_mut(), &mut wsb)
        };
        assert_eq!(err, Err(TransposeError::CollectiveDescriptorMismatch));
        assert_eq!(
            take_protocol_trace(),
            expected_preflight_wire_calls(plan.cart_comm_raw(), desc_len_last)
        );
        // Local preflight ran before the fused tail (`Setting.cached`).
        assert_eq!(
            plan.validated_key(),
            Some(ExchangeKey {
                extra_count: 2,
                source_len: src_arr.as_slice().len(),
                destination_len: dst_arr.as_slice().len(),
            })
        );
    }

    // Use a fresh plan so local preflight failures and cold cache-miss start from `None`.
    let plan =
        AllToAllvTransposePlan::new(Arc::clone(&src_pencil), Arc::clone(&dst_pencil)).unwrap();
    assert_eq!(plan.validated_key(), None);

    // 1e. Local preflight rejections (ordered: source layout, destination layout, extra mismatch,
    //     send workspace too small, receive workspace too small) + peer failure propagation.
    {
        let wrong_src =
            PencilArray::from_elem(Arc::clone(&dst_pencil), extra2.clone(), 0u64).unwrap();
        let wrong_dst_extra =
            PencilArray::from_elem(Arc::clone(&dst_pencil), ExtraShape::new([3]).unwrap(), 0u64)
                .unwrap();
        let mut wrong_dst =
            PencilArray::from_elem(Arc::clone(&src_pencil), extra2.clone(), dst_sentinel).unwrap();

        clear_traces();
        assert_eq!(
            plan.execute_views(wrong_src.view(), dst_arr.view_mut(), &mut ws),
            Err(TransposeError::SourceLayoutMismatch)
        );
        assert!(
            take_protocol_trace()
                .into_iter()
                .all(|event| matches!(event, AllToAllvStage::Wire(_)))
        );

        clear_traces();
        assert_eq!(
            plan.execute_views(src_arr.view(), wrong_dst.view_mut(), &mut ws),
            Err(TransposeError::DestinationLayoutMismatch)
        );
        assert!(
            take_protocol_trace()
                .into_iter()
                .all(|event| matches!(event, AllToAllvStage::Wire(_)))
        );

        let mut wrong_dst_extra_mut = wrong_dst_extra;
        clear_traces();
        assert_eq!(
            plan.execute_views(src_arr.view(), wrong_dst_extra_mut.view_mut(), &mut ws),
            Err(TransposeError::ExtraShapeMismatch)
        );
        assert!(
            take_protocol_trace()
                .into_iter()
                .all(|event| matches!(event, AllToAllvStage::Wire(_)))
        );

        // Peer failure: rank 0 passes undersized send workspace, others pass valid workspace.
        let mut short_send = TransposeWorkspace::from_vecs(
            vec![send_sentinel; req2.send_len.saturating_sub(1)],
            vec![recv_sentinel; req2.receive_len],
        );
        let desc_len_u64 = expected_descriptor_len::<u64, 2, 1>(&extra2, &extra2);
        clear_traces();
        let res = if root {
            plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut short_send)
        } else {
            plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws)
        };
        if root {
            assert_eq!(
                res,
                Err(TransposeError::WorkspaceTooSmall {
                    send_required: req2.send_len,
                    send_len: req2.send_len - 1,
                    receive_required: req2.receive_len,
                    receive_len: req2.receive_len,
                })
            );
        } else {
            assert_eq!(res, Err(TransposeError::CollectivePreconditionFailed));
        }
        assert_eq!(
            take_protocol_trace(),
            expected_preflight_wire_calls(plan.cart_comm_raw(), desc_len_u64)
        );
        assert!(dst_arr.as_slice().iter().all(|&v| v == dst_sentinel));
        assert!(ws.send_buffer.iter().all(|&v| v == send_sentinel));
        assert!(ws.receive_buffer.iter().all(|&v| v == recv_sentinel));
        if root {
            assert_eq!(plan.validated_key(), None);
        } else {
            assert_eq!(
                plan.validated_key(),
                Some(ExchangeKey {
                    extra_count: 2,
                    source_len: src_arr.as_slice().len(),
                    destination_len: dst_arr.as_slice().len(),
                })
            );
        }
    }

    // 1f. Cold valid execution on a fresh plan (cache miss -> fills counts, sets validated_key,
    //     exact wire + stage order, self-receive & self-send sentinels untouched, tails untouched).
    let plan =
        AllToAllvTransposePlan::new(Arc::clone(&src_pencil), Arc::clone(&dst_pencil)).unwrap();
    assert_eq!(plan.validated_key(), None);
    let key2 = ExchangeKey {
        extra_count: 2,
        source_len: src_arr.as_slice().len(),
        destination_len: dst_arr.as_slice().len(),
    };
    clear_traces();
    plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws)
        .unwrap();
    assert_payload_trace(&plan, &src_pencil, &dst_pencil, &extra2, false);
    assert_destination_2d(&dst_arr.view());
    assert_self_segment_sentinel(&plan, &ws, 2, recv_sentinel, false, false);
    {
        let seg = plan.self_peer_segment();
        let s0 = seg.send_displacement * 2;
        let s1 = s0 + seg.send_len * 2;
        assert!(
            ws.send_buffer[s0..s1].iter().all(|&v| v == send_sentinel),
            "views must not pack self segment"
        );
    }
    assert!(
        ws.send_buffer[req2.send_len..]
            .iter()
            .all(|&v| v == send_sentinel)
    );
    assert!(
        ws.receive_buffer[req2.receive_len..]
            .iter()
            .all(|&v| v == recv_sentinel)
    );
    assert_eq!(plan.validated_key(), Some(key2));

    // 1g. Cache hit + undersized workspace on cached key (kills skipping ensure_workspace on hit).
    dst_arr.as_mut_slice().fill(dst_sentinel);
    clear_traces();
    plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut ws)
        .unwrap();
    assert_payload_trace(&plan, &src_pencil, &dst_pencil, &extra2, false);
    assert_destination_2d(&dst_arr.view());
    assert_eq!(plan.validated_key(), Some(key2));

    let mut short_recv_cached = TransposeWorkspace::from_vecs(
        vec![send_sentinel; req2.send_len],
        vec![recv_sentinel; req2.receive_len - 1],
    );
    dst_arr.as_mut_slice().fill(dst_sentinel);
    assert_eq!(
        plan.execute_views(src_arr.view(), dst_arr.view_mut(), &mut short_recv_cached),
        Err(TransposeError::WorkspaceTooSmall {
            send_required: req2.send_len,
            send_len: req2.send_len,
            receive_required: req2.receive_len,
            receive_len: req2.receive_len - 1,
        })
    );
    assert!(dst_arr.as_slice().iter().all(|&v| v == dst_sentinel));
    assert_eq!(plan.validated_key(), Some(key2));

    // 1h. Cache miss: switch extra [2] -> [3] (kills cache_hit returning true unconditionally!).
    let extra3 = ExtraShape::new([3]).unwrap();
    let req3 = plan.workspace_requirements(&extra3).unwrap();
    let mut src3 = PencilArray::from_elem(Arc::clone(&src_pencil), extra3.clone(), 0u64).unwrap();
    fill_source_2d(&mut src3);
    let mut dst3 =
        PencilArray::from_elem(Arc::clone(&dst_pencil), extra3.clone(), dst_sentinel).unwrap();
    let mut ws3 = TransposeWorkspace::from_vecs(
        vec![send_sentinel; req3.send_len + tail_pad],
        vec![recv_sentinel; req3.receive_len + tail_pad],
    );
    plan.execute_views(src3.view(), dst3.view_mut(), &mut ws3)
        .unwrap();
    assert_destination_2d(&dst3.view());
    assert_self_segment_sentinel(&plan, &ws3, 3, recv_sentinel, false, false);
    assert_eq!(
        plan.validated_key(),
        Some(ExchangeKey {
            extra_count: 3,
            source_len: src3.as_slice().len(),
            destination_len: dst3.as_slice().len(),
        })
    );

    // 1i. Zero-extra (`extra = [0]`): succeeds and caches zero key.
    let extra0 = ExtraShape::new([0]).unwrap();
    let src0 = PencilArray::from_elem(Arc::clone(&src_pencil), extra0.clone(), 0u64).unwrap();
    let mut dst0 = PencilArray::from_elem(Arc::clone(&dst_pencil), extra0, 0u64).unwrap();
    let mut ws0 = TransposeWorkspace::from_vecs(Vec::<u64>::new(), Vec::<u64>::new());
    clear_traces();
    plan.execute_views(src0.view(), dst0.view_mut(), &mut ws0)
        .unwrap();
    assert_eq!(
        plan.validated_key(),
        Some(ExchangeKey {
            extra_count: 0,
            source_len: 0,
            destination_len: 0,
        })
    );
    assert_payload_trace(
        &plan,
        &src_pencil,
        &dst_pencil,
        &ExtraShape::new([0]).unwrap(),
        false,
    );

    // 2. Empty peers (`[2, 6]` on 4 ranks: ranks 2,3 own empty source boxes).
    let empty_src = Pencil::new(Arc::clone(&topology), [2, 6], [0]).unwrap();
    let empty_dst = Pencil::new(Arc::clone(&topology), [2, 6], [1]).unwrap();
    let empty_plan =
        AllToAllvTransposePlan::new(Arc::clone(&empty_src), Arc::clone(&empty_dst)).unwrap();
    let req_e = empty_plan.workspace_requirements(&extra2).unwrap();
    let mut es = PencilArray::from_elem(Arc::clone(&empty_src), extra2.clone(), 0u64).unwrap();
    fill_source_2d(&mut es);
    let mut ed =
        PencilArray::from_elem(Arc::clone(&empty_dst), extra2.clone(), dst_sentinel).unwrap();
    let mut wse = TransposeWorkspace::from_vecs(
        vec![send_sentinel; req_e.send_len],
        vec![recv_sentinel; req_e.receive_len],
    );
    empty_plan
        .execute_views(es.view(), ed.view_mut(), &mut wse)
        .unwrap();
    assert_destination_2d(&ed.view());

    // 3. Single-batch parallel Exec slab-split (`>= 32768` elements per peer) across both
    //    identity [0, 1] and transposed [1, 0] destination permutations.
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
    let big_shape = [132 * size, 260 * size];
    let big_src = Pencil::new(Arc::clone(&topology), big_shape, [0]).unwrap();
    for perm_axes in [[0, 1], [1, 0]] {
        let big_dst = Pencil::new(Arc::clone(&topology), big_shape, [1])
            .unwrap()
            .with_permutation(AxisPermutation::new(perm_axes).unwrap())
            .unwrap();
        let big_plan =
            AllToAllvTransposePlan::new(Arc::clone(&big_src), Arc::clone(&big_dst)).unwrap();
        let scalar = ExtraShape::scalar();
        let req_big = big_plan.workspace_requirements(&scalar).unwrap();
        let mut bs = PencilArray::from_elem(Arc::clone(&big_src), scalar.clone(), 0u32).unwrap();
        {
            let ranges = bs.pencil().local_ranges().clone();
            let mut v = bs.view_mut();
            for g0 in ranges[0].clone() {
                for g1 in ranges[1].clone() {
                    *v.get_global_mut(&[], [g0, g1]).unwrap() = encode_point_u32(g0, g1);
                }
            }
        }
        let mut bd = PencilArray::from_elem(Arc::clone(&big_dst), scalar, u32::MAX).unwrap();
        let mut ws_big = TransposeWorkspace::from_vecs(
            vec![0u32; req_big.send_len],
            vec![0u32; req_big.receive_len],
        );
        big_plan
            .execute_views_with_exec(bs.view(), bd.view_mut(), &mut ws_big, exec.reborrow())
            .unwrap();
        let ranges = bd.pencil().local_ranges().clone();
        let v = bd.view();
        for g0 in ranges[0].clone() {
            for g1 in ranges[1].clone() {
                assert_eq!(
                    *v.get_global(&[], [g0, g1]).unwrap(),
                    encode_point_u32(g0, g1),
                    "parallel views perm={perm_axes:?} mismatch at [{g0}, {g1}]"
                );
            }
        }
    }
}

#[test]
#[ignore = "run in an isolated MPI test process across 1, 2, or 4 ranks"]
fn alltoallv_in_place_protocol_wire_cache_and_exchange() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size() as usize;
    let root = world.rank() == 0;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    assert_two_rank_contracts(&topology, true);

    // 1. Uneven 4-rank send totals ([14, 10] on 4 ranks -> local lengths [40, 40, 30, 30])
    //    with permuted destination layout [1, 0] and excess storage tail via a 3rd layout.
    let src_pencil = Pencil::new(Arc::clone(&topology), [14, 10], [0]).unwrap();
    let dst_pencil = Pencil::new(Arc::clone(&topology), [14, 10], [1])
        .unwrap()
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();
    let plan =
        AllToAllvTransposePlan::new(Arc::clone(&src_pencil), Arc::clone(&dst_pencil)).unwrap();
    assert_eq!(plan.validated_key(), None);

    let extra2 = ExtraShape::new([2]).unwrap();
    let req2 = plan.workspace_requirements(&extra2).unwrap();
    let send_sentinel = 0xDEAD_BEEF_5555_6666_u64;
    let recv_sentinel = 0xCAFE_BABE_7777_8888_u64;
    let tail_pad = 5usize;

    let mut array = ManyPencilArray::from_elem(
        vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
        0,
        extra2.clone(),
        0u64,
    )
    .unwrap();
    fill_many_source_2d(&mut array);
    let initial_snapshot = array.active_view().unwrap().as_slice().to_vec();
    let mut ws = TransposeWorkspace::from_vecs(
        vec![send_sentinel; req2.send_len + tail_pad],
        vec![recv_sentinel; req2.receive_len + tail_pad],
    );

    // 1a. Multi-rank header, prefix-chunk, tail, and last-word boundary mismatches.
    if size >= 2 {
        let mismatch_extra = if root {
            ExtraShape::new([2]).unwrap()
        } else {
            ExtraShape::new([2, 1]).unwrap()
        };
        let mut am = ManyPencilArray::from_elem(
            vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
            0,
            mismatch_extra,
            9u64,
        )
        .unwrap();
        clear_traces();
        assert_eq!(
            plan.execute_in_place(&mut am, &mut ws),
            Err(TransposeError::CollectiveDescriptorMismatch)
        );
        assert_eq!(
            take_protocol_trace(),
            [AllToAllvStage::Wire((
                "Allreduce",
                "MAX",
                "u64",
                Some(2 * HEADER_WORDS),
                plan.cart_comm_raw()
            ))]
        );
        assert_eq!(am.active_index().unwrap(), 0);
        assert_eq!(plan.validated_key(), None);

        // Prefix chunk mismatch (extra rank 60 -> len > 64).
        let mut long_dims = vec![1usize; 60];
        if root {
            long_dims[0] = 2;
        }
        let long_extra = ExtraShape::new(long_dims).unwrap();
        let desc_len_long = expected_descriptor_len::<u64, 2, 1>(&long_extra, &long_extra);
        assert!(desc_len_long > WORD_CHUNK);
        let mut a_long = ManyPencilArray::from_elem(
            vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
            0,
            long_extra,
            4u64,
        )
        .unwrap();
        clear_traces();
        assert_eq!(
            plan.execute_in_place(&mut a_long, &mut ws),
            Err(TransposeError::CollectiveDescriptorMismatch)
        );
        assert_eq!(
            take_protocol_trace(),
            expected_preflight_wire_calls(plan.cart_comm_raw(), desc_len_long)
        );
        assert_eq!(a_long.active_index().unwrap(), 0);

        // Exact last-word boundary mismatch (`OutLastA` vs `OutLastB`).
        let desc_len_last = expected_descriptor_len::<LastWordA, 2, 1>(&extra2, &extra2);
        clear_traces();
        let err = if root {
            let mut aa = ManyPencilArray::from_elem(
                vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
                0,
                extra2.clone(),
                LastWordA(1),
            )
            .unwrap();
            let mut wsa = TransposeWorkspace::from_vecs(
                vec![LastWordA(2); req2.send_len],
                vec![LastWordA(3); req2.receive_len],
            );
            let res = plan.execute_in_place(&mut aa, &mut wsa);
            assert_eq!(aa.active_index().unwrap(), 0);
            res
        } else {
            let mut ab = ManyPencilArray::from_elem(
                vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
                0,
                extra2.clone(),
                LastWordB(1),
            )
            .unwrap();
            let mut wsb = TransposeWorkspace::from_vecs(
                vec![LastWordB(2); req2.send_len],
                vec![LastWordB(3); req2.receive_len],
            );
            let res = plan.execute_in_place(&mut ab, &mut wsb);
            assert_eq!(ab.active_index().unwrap(), 0);
            res
        };
        assert_eq!(err, Err(TransposeError::CollectiveDescriptorMismatch));
        assert_eq!(
            take_protocol_trace(),
            expected_preflight_wire_calls(plan.cart_comm_raw(), desc_len_last)
        );
        // Local preflight ran before the fused tail (`Setting.cached`).
        assert_eq!(
            plan.validated_key(),
            Some(ExchangeKey {
                extra_count: 2,
                source_len: src_pencil.local_len() * 2,
                destination_len: dst_pencil.local_len() * 2,
            })
        );
    }

    // Fresh plan for local preflight failure and cold cache-miss checks from `None`.
    let plan =
        AllToAllvTransposePlan::new(Arc::clone(&src_pencil), Arc::clone(&dst_pencil)).unwrap();
    assert_eq!(plan.validated_key(), None);

    // 1b. In-place preflight rejections: poisoned, wrong active layout, unregistered destination,
    //     undersized workspace (with peer CollectivePreconditionFailed).
    {
        let mut poisoned = ManyPencilArray::from_elem(
            vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
            0,
            extra2.clone(),
            0u64,
        )
        .unwrap();
        {
            let _guard = poisoned.begin_in_place_write().unwrap();
        }
        clear_traces();
        assert_eq!(
            plan.execute_in_place(&mut poisoned, &mut ws),
            Err(TransposeError::Array(ArrayError::Poisoned))
        );
        assert!(
            take_protocol_trace()
                .into_iter()
                .all(|event| matches!(event, AllToAllvStage::Wire(_)))
        );

        let mut wrong_active = ManyPencilArray::from_elem(
            vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
            1,
            extra2.clone(),
            0u64,
        )
        .unwrap();
        clear_traces();
        assert_eq!(
            plan.execute_in_place(&mut wrong_active, &mut ws),
            Err(TransposeError::SourceLayoutMismatch)
        );
        assert!(
            take_protocol_trace()
                .into_iter()
                .all(|event| matches!(event, AllToAllvStage::Wire(_)))
        );

        let mut no_dst =
            ManyPencilArray::from_elem(vec![Arc::clone(&src_pencil)], 0, extra2.clone(), 0u64)
                .unwrap();
        clear_traces();
        assert_eq!(
            plan.execute_in_place(&mut no_dst, &mut ws),
            Err(TransposeError::DestinationLayoutMismatch)
        );
        assert!(
            take_protocol_trace()
                .into_iter()
                .all(|event| matches!(event, AllToAllvStage::Wire(_)))
        );

        // Peer failure: rank 0 passes undersized send workspace.
        let mut short_send = TransposeWorkspace::from_vecs(
            vec![send_sentinel; req2.send_len - 1],
            vec![recv_sentinel; req2.receive_len],
        );
        let desc_len_u64 = expected_descriptor_len::<u64, 2, 1>(&extra2, &extra2);
        clear_traces();
        let res = if root {
            plan.execute_in_place(&mut array, &mut short_send)
        } else {
            plan.execute_in_place(&mut array, &mut ws)
        };
        if root {
            assert_eq!(
                res,
                Err(TransposeError::WorkspaceTooSmall {
                    send_required: req2.send_len,
                    send_len: req2.send_len - 1,
                    receive_required: req2.receive_len,
                    receive_len: req2.receive_len,
                })
            );
        } else {
            assert_eq!(res, Err(TransposeError::CollectivePreconditionFailed));
        }
        assert_eq!(
            take_protocol_trace(),
            expected_preflight_wire_calls(plan.cart_comm_raw(), desc_len_u64)
        );
        assert_eq!(array.active_index().unwrap(), 0);
        assert_eq!(array.active_view().unwrap().as_slice(), initial_snapshot);
        assert!(ws.send_buffer.iter().all(|&v| v == send_sentinel));
        assert!(ws.receive_buffer.iter().all(|&v| v == recv_sentinel));
        if root {
            assert_eq!(plan.validated_key(), None);
        } else {
            assert_eq!(
                plan.validated_key(),
                Some(ExchangeKey {
                    extra_count: 2,
                    source_len: src_pencil.local_len() * 2,
                    destination_len: dst_pencil.local_len() * 2,
                })
            );
        }
    }

    // 1c. Cold valid in-place execution on a fresh plan: exact wire & stage order, self-receive
    //     sentinel untouched, self-send packed (skip_self = false), receive/send tails untouched,
    //     active layout = 1, validated_key cached.
    let plan =
        AllToAllvTransposePlan::new(Arc::clone(&src_pencil), Arc::clone(&dst_pencil)).unwrap();
    assert_eq!(plan.validated_key(), None);
    let key2 = ExchangeKey {
        extra_count: 2,
        source_len: src_pencil.local_len() * 2,
        destination_len: dst_pencil.local_len() * 2,
    };
    clear_traces();
    plan.execute_in_place(&mut array, &mut ws).unwrap();
    assert_payload_trace(&plan, &src_pencil, &dst_pencil, &extra2, true);
    assert_eq!(array.active_index().unwrap(), 1);
    assert_destination_2d(&array.active_view().unwrap());
    assert_self_segment_sentinel(&plan, &ws, 2, recv_sentinel, false, true);
    assert!(
        ws.send_buffer[req2.send_len..]
            .iter()
            .all(|&v| v == send_sentinel)
    );
    assert!(
        ws.receive_buffer[req2.receive_len..]
            .iter()
            .all(|&v| v == recv_sentinel)
    );
    assert_eq!(plan.validated_key(), Some(key2));

    // 1d. Cache hit + undersized workspace on cached key + cache miss ([2] -> [3]).
    let mut array_hit = ManyPencilArray::from_elem(
        vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
        0,
        extra2.clone(),
        0u64,
    )
    .unwrap();
    fill_many_source_2d(&mut array_hit);
    let mut short_recv_cached = TransposeWorkspace::from_vecs(
        vec![send_sentinel; req2.send_len],
        vec![recv_sentinel; req2.receive_len - 1],
    );
    assert_eq!(
        plan.execute_in_place(&mut array_hit, &mut short_recv_cached),
        Err(TransposeError::WorkspaceTooSmall {
            send_required: req2.send_len,
            send_len: req2.send_len,
            receive_required: req2.receive_len,
            receive_len: req2.receive_len - 1,
        })
    );
    assert_eq!(array_hit.active_index().unwrap(), 0);
    assert_eq!(plan.validated_key(), Some(key2));

    clear_traces();
    plan.execute_in_place(&mut array_hit, &mut ws).unwrap();
    assert_payload_trace(&plan, &src_pencil, &dst_pencil, &extra2, true);
    assert_eq!(array_hit.active_index().unwrap(), 1);
    assert_destination_2d(&array_hit.active_view().unwrap());

    // Switch extra [2] -> [3] (cache miss).
    let extra3 = ExtraShape::new([3]).unwrap();
    let req3 = plan.workspace_requirements(&extra3).unwrap();
    let mut array3 = ManyPencilArray::from_elem(
        vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
        0,
        extra3,
        0u64,
    )
    .unwrap();
    fill_many_source_2d(&mut array3);
    let mut ws3 = TransposeWorkspace::from_vecs(
        vec![send_sentinel; req3.send_len + tail_pad],
        vec![recv_sentinel; req3.receive_len + tail_pad],
    );
    plan.execute_in_place(&mut array3, &mut ws3).unwrap();
    assert_eq!(array3.active_index().unwrap(), 1);
    assert_destination_2d(&array3.active_view().unwrap());
    assert_self_segment_sentinel(&plan, &ws3, 3, recv_sentinel, false, true);
    assert_eq!(
        plan.validated_key(),
        Some(ExchangeKey {
            extra_count: 3,
            source_len: src_pencil.local_len() * 3,
            destination_len: dst_pencil.local_len() * 3,
        })
    );

    // 1e. Zero-extra (`extra = [0]`): commits active layout to destination AND sets validated_key.
    let extra0 = ExtraShape::new([0]).unwrap();
    let mut array0 = ManyPencilArray::from_elem(
        vec![Arc::clone(&src_pencil), Arc::clone(&dst_pencil)],
        0,
        extra0,
        0u64,
    )
    .unwrap();
    let mut ws0 = TransposeWorkspace::from_vecs(Vec::<u64>::new(), Vec::<u64>::new());
    clear_traces();
    plan.execute_in_place(&mut array0, &mut ws0).unwrap();
    assert_eq!(array0.active_index().unwrap(), 1);
    assert_eq!(
        plan.validated_key(),
        Some(ExchangeKey {
            extra_count: 0,
            source_len: 0,
            destination_len: 0,
        })
    );
    assert_payload_trace(
        &plan,
        &src_pencil,
        &dst_pencil,
        &ExtraShape::new([0]).unwrap(),
        true,
    );

    // 2. Single-batch parallel Exec slab-split (`>= 32768` elements per peer) across both
    //    identity [0, 1] and transposed [1, 0] destination permutations.
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
    let big_shape = [132 * size, 260 * size];
    let big_src = Pencil::new(Arc::clone(&topology), big_shape, [0]).unwrap();
    for perm_axes in [[0, 1], [1, 0]] {
        let big_dst = Pencil::new(Arc::clone(&topology), big_shape, [1])
            .unwrap()
            .with_permutation(AxisPermutation::new(perm_axes).unwrap())
            .unwrap();
        let big_plan =
            AllToAllvTransposePlan::new(Arc::clone(&big_src), Arc::clone(&big_dst)).unwrap();
        let scalar = ExtraShape::scalar();
        let req_big = big_plan.workspace_requirements(&scalar).unwrap();
        let mut ba = ManyPencilArray::from_elem(
            vec![Arc::clone(&big_src), Arc::clone(&big_dst)],
            0,
            scalar,
            0u32,
        )
        .unwrap();
        {
            let ranges = ba.active_pencil().unwrap().local_ranges().clone();
            let mut v = ba.active_view_mut().unwrap();
            for g0 in ranges[0].clone() {
                for g1 in ranges[1].clone() {
                    *v.get_global_mut(&[], [g0, g1]).unwrap() = encode_point_u32(g0, g1);
                }
            }
        }
        let mut ws_big = TransposeWorkspace::from_vecs(
            vec![0u32; req_big.send_len],
            vec![0u32; req_big.receive_len],
        );
        big_plan
            .execute_in_place_with_exec(&mut ba, &mut ws_big, exec.reborrow())
            .unwrap();
        assert_eq!(ba.active_index().unwrap(), 1);
        let ranges = ba.active_pencil().unwrap().local_ranges().clone();
        let v = ba.active_view().unwrap();
        for g0 in ranges[0].clone() {
            for g1 in ranges[1].clone() {
                assert_eq!(
                    *v.get_global(&[], [g0, g1]).unwrap(),
                    encode_point_u32(g0, g1),
                    "parallel in_place perm={perm_axes:?} mismatch at [{g0}, {g1}]"
                );
            }
        }
    }
}
