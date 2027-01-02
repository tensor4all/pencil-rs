#[path = "support/alloc.rs"]
mod alloc;
#[path = "support/alloc_tls_count.rs"]
mod alloc_tls_count;
#[path = "support/grid_2d_3d.rs"]
mod grid_2d_3d;

use std::{
    cell::{Cell, RefCell},
    fmt::Debug,
    marker::PhantomData,
    rc::Rc,
    sync::Arc,
};

use alloc_tls_count::{TlsCount, allocations};
use grid_2d_3d::{check_view_2d, check_view_3d, fill_2d, value_2d_u64, value_3d};
use mpi::traits::*;
use num_complex::Complex64;
use pencil_array::{
    AllToAllvTransposeError, AllToAllvTransposePlan, AllToAllvTransposeWorkspace, ArrayError,
    AxisPermutation, ExtraShape, ManyPencilArray, MpiTopology, Pencil, PencilArray,
    PencilArrayView, PencilArrayViewMut, PointToPointTransposePlan, TransposeWorkspaceRequirements,
};

#[global_allocator]
static ALLOCATOR: alloc::CountingAllocator<TlsCount> = alloc::CountingAllocator(PhantomData);

trait TransposePlanExt<const N: usize, const M: usize>: Sized {
    const IS_P2P: bool;

    fn new_plan(
        source: Arc<Pencil<N, M>>,
        destination: Arc<Pencil<N, M>>,
    ) -> Result<Self, AllToAllvTransposeError>;

    fn requirements(
        &self,
        extra: &ExtraShape,
    ) -> Result<TransposeWorkspaceRequirements, AllToAllvTransposeError>;

    fn exec_views<T: Equivalence + Copy>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        destination: PencilArrayViewMut<'_, T, N, M>,
        workspace: &mut AllToAllvTransposeWorkspace<T>,
    ) -> Result<(), AllToAllvTransposeError>;

    fn exec_in_place<T: Equivalence + Copy>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut AllToAllvTransposeWorkspace<T>,
    ) -> Result<(), AllToAllvTransposeError>;
}

macro_rules! impl_plan_ext {
    ($ty:ident, $is_p2p:expr) => {
        impl<const N: usize, const M: usize> TransposePlanExt<N, M> for $ty<N, M> {
            const IS_P2P: bool = $is_p2p;

            fn new_plan(
                source: Arc<Pencil<N, M>>,
                destination: Arc<Pencil<N, M>>,
            ) -> Result<Self, AllToAllvTransposeError> {
                Self::new(source, destination)
            }

            fn requirements(
                &self,
                extra: &ExtraShape,
            ) -> Result<TransposeWorkspaceRequirements, AllToAllvTransposeError> {
                self.workspace_requirements(extra)
            }

            fn exec_views<T: Equivalence + Copy>(
                &self,
                source: PencilArrayView<'_, T, N, M>,
                destination: PencilArrayViewMut<'_, T, N, M>,
                workspace: &mut AllToAllvTransposeWorkspace<T>,
            ) -> Result<(), AllToAllvTransposeError> {
                self.execute_views(source, destination, workspace)
            }

            fn exec_in_place<T: Equivalence + Copy>(
                &self,
                array: &mut ManyPencilArray<T, N, M>,
                workspace: &mut AllToAllvTransposeWorkspace<T>,
            ) -> Result<(), AllToAllvTransposeError> {
                self.execute_in_place(array, workspace)
            }
        }
    };
}

impl_plan_ext!(AllToAllvTransposePlan, false);
impl_plan_ext!(PointToPointTransposePlan, true);

fn value_2d_f64(extra: [usize; 2], global: [usize; 2]) -> f64 {
    value_2d_u64(extra, global) as f64
}

fn value_3d_f64(global: [usize; 3]) -> f64 {
    value_3d(global) as f64
}

fn new_both_plans<const N: usize, const M: usize>(
    source: &Arc<Pencil<N, M>>,
    destination: &Arc<Pencil<N, M>>,
) -> (
    AllToAllvTransposePlan<N, M>,
    PointToPointTransposePlan<N, M>,
) {
    (
        AllToAllvTransposePlan::new(Arc::clone(source), Arc::clone(destination)).unwrap(),
        PointToPointTransposePlan::new(Arc::clone(source), Arc::clone(destination)).unwrap(),
    )
}

fn both_plans<const N: usize, const M: usize>(
    source: &Arc<Pencil<N, M>>,
    destination: &Arc<Pencil<N, M>>,
    extra: &ExtraShape,
) -> (
    AllToAllvTransposePlan<N, M>,
    PointToPointTransposePlan<N, M>,
    TransposeWorkspaceRequirements,
) {
    let (all, p2p) = new_both_plans(source, destination);
    let all_req = all.workspace_requirements(extra).unwrap();
    let p2p_req = p2p.workspace_requirements(extra).unwrap();
    assert_eq!(all_req, p2p_req);
    (all, p2p, all_req)
}

fn workspace_from<T: Clone>(
    requirements: TransposeWorkspaceRequirements,
    value: T,
) -> AllToAllvTransposeWorkspace<T> {
    AllToAllvTransposeWorkspace::from_vecs(
        vec![value.clone(); requirements.send_len],
        vec![value; requirements.receive_len],
    )
}

fn max_workspace<T: Clone>(
    forward: TransposeWorkspaceRequirements,
    reverse: TransposeWorkspaceRequirements,
    value: T,
) -> AllToAllvTransposeWorkspace<T> {
    AllToAllvTransposeWorkspace::from_vecs(
        vec![value.clone(); forward.send_len.max(reverse.send_len)],
        vec![value; forward.receive_len.max(reverse.receive_len)],
    )
}

fn workspace_for<P: TransposePlanExt<N, M>, T: Clone, const N: usize, const M: usize>(
    plan: &P,
    extra: &ExtraShape,
    value: T,
) -> AllToAllvTransposeWorkspace<T> {
    workspace_from(plan.requirements(extra).unwrap(), value)
}

fn permuted_2d_pair(topology: &Arc<MpiTopology<1>>) -> [Arc<Pencil<2, 1>>; 2] {
    [([0], [0, 1]), ([1], [1, 0])].map(|(decomposition, permutation)| {
        Pencil::<2, 1>::new_permuted(
            Arc::clone(topology),
            [7, 9],
            decomposition,
            AxisPermutation::new(permutation).unwrap(),
        )
        .unwrap()
    })
}

fn check_2d<T: PartialEq + Debug>(
    array: &PencilArray<T, 2, 1>,
    expected_extra: [usize; 2],
    value: fn([usize; 2], [usize; 2]) -> T,
) {
    check_view_2d(&array.view(), array.pencil(), expected_extra, value);
}

fn fill_2d_scalar(pencil: Arc<Pencil<2, 1>>, value: u64) -> PencilArray<u64, 2, 1> {
    let mut array =
        PencilArray::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), value).unwrap();
    let shape = pencil.local_shape_logical();
    let ranges = pencil.local_ranges();
    for x in 0..shape[0] {
        for y in 0..shape[1] {
            *array.get_local_mut(&[], [x, y]).unwrap() =
                value_2d_u64([0, 0], [ranges[0].start + x, ranges[1].start + y]);
        }
    }
    array
}

fn many_from_source<T: Copy, const N: usize, const M: usize>(
    source_pencil: Arc<Pencil<N, M>>,
    destination_pencil: Arc<Pencil<N, M>>,
    extra_shape: ExtraShape,
    source: &PencilArray<T, N, M>,
    tail: T,
) -> ManyPencilArray<T, N, M> {
    let required = source_pencil
        .local_len()
        .max(destination_pencil.local_len())
        * extra_shape.element_count();
    let mut array = ManyPencilArray::from_vec(
        vec![source_pencil, destination_pencil],
        0,
        extra_shape,
        vec![tail; required],
    )
    .unwrap();
    array
        .active_view_mut()
        .unwrap()
        .as_mut_slice()
        .copy_from_slice(source.as_slice());
    array
}

fn many_2d_with_value(
    source_pencil: Arc<Pencil<2, 1>>,
    destination_pencil: Arc<Pencil<2, 1>>,
    active: usize,
    extra_shape: ExtraShape,
    value: u64,
) -> ManyPencilArray<u64, 2, 1> {
    ManyPencilArray::from_elem(
        vec![source_pencil, destination_pencil],
        active,
        extra_shape,
        value,
    )
    .unwrap()
}

fn execute_both_plans<T, const N: usize, const M: usize>(
    all_plan: &AllToAllvTransposePlan<N, M>,
    p2p_plan: &PointToPointTransposePlan<N, M>,
    source: &PencilArray<T, N, M>,
    (destination_pencil, extra): (&Arc<Pencil<N, M>>, &ExtraShape),
    [all_requirements, p2p_requirements]: [TransposeWorkspaceRequirements; 2],
    (dest_fill, ws_fill): (T, T),
) -> [PencilArray<T, N, M>; 2]
where
    T: Equivalence + Copy + PartialEq + Debug,
{
    let [mut all_destination, mut p2p_destination] = [(); 2].map(|()| {
        PencilArray::from_elem(Arc::clone(destination_pencil), extra.clone(), dest_fill).unwrap()
    });
    let mut all_workspace = workspace_from(all_requirements, ws_fill);
    let mut p2p_workspace = workspace_from(p2p_requirements, ws_fill);
    all_plan
        .execute_views(
            source.view(),
            all_destination.view_mut(),
            &mut all_workspace,
        )
        .unwrap();
    p2p_plan
        .execute_views(
            source.view(),
            p2p_destination.view_mut(),
            &mut p2p_workspace,
        )
        .unwrap();
    assert_eq!(p2p_destination.as_slice(), all_destination.as_slice());
    [all_destination, p2p_destination]
}

fn check_forward_reverse_forward<P, T, const N: usize, const M: usize>(
    (forward, reverse): (&P, &P),
    array: &mut ManyPencilArray<T, N, M>,
    (fwd_ws, rev_ws): (
        &mut AllToAllvTransposeWorkspace<T>,
        &mut AllToAllvTransposeWorkspace<T>,
    ),
    (source_pencil, destination_pencil): (&Pencil<N, M>, &Pencil<N, M>),
    (source_before, destination_expected): (&[T], &[T]),
) where
    P: TransposePlanExt<N, M>,
    T: Equivalence + Copy + PartialEq + Debug,
{
    for is_fwd in [true, false, true] {
        let (plan, ws, pencil, expected) = if is_fwd {
            (
                forward,
                &mut *fwd_ws,
                destination_pencil,
                destination_expected,
            )
        } else {
            (reverse, &mut *rev_ws, source_pencil, source_before)
        };
        plan.exec_in_place(array, ws).unwrap();
        assert!(array.active_pencil().unwrap().same_layout(pencil));
        assert_eq!(array.active_view().unwrap().as_slice(), expected);
    }
}

fn check_plan_in_place_and_roundtrip<P, T, const N: usize, const M: usize>(
    forward: &P,
    source_pencil: &Arc<Pencil<N, M>>,
    destination_pencil: &Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    source: &PencilArray<T, N, M>,
    destination: &PencilArray<T, N, M>,
    (tail_fill, ws_fill): (T, T),
) where
    P: TransposePlanExt<N, M>,
    T: Equivalence + Copy + PartialEq + Debug,
{
    let source_before = source.as_slice();
    let reverse = P::new_plan(Arc::clone(destination_pencil), Arc::clone(source_pencil)).unwrap();
    let fwd_req = forward.requirements(extra).unwrap();
    let rev_req = reverse.requirements(extra).unwrap();

    let mut in_place = many_from_source(
        Arc::clone(source_pencil),
        Arc::clone(destination_pencil),
        extra.clone(),
        source,
        tail_fill,
    );
    // Use each direction's exact minimum workspace (preserving empty send/recv buffers).
    let mut fwd_ws = workspace_from(fwd_req, ws_fill);
    let mut rev_ws = workspace_from(rev_req, ws_fill);
    check_forward_reverse_forward(
        (forward, &reverse),
        &mut in_place,
        (&mut fwd_ws, &mut rev_ws),
        (source_pencil.as_ref(), destination_pencil.as_ref()),
        (source_before, destination.as_slice()),
    );

    let mut roundtrip =
        PencilArray::from_elem(Arc::clone(source_pencil), extra.clone(), ws_fill).unwrap();
    reverse
        .exec_views(destination.view(), roundtrip.view_mut(), &mut rev_ws)
        .unwrap();
    assert_eq!(roundtrip.as_slice(), source_before);
}

fn assert_empty_partition_requirements(
    size: usize,
    rank: usize,
    req: TransposeWorkspaceRequirements,
    rev_req: Option<TransposeWorkspaceRequirements>,
) {
    if size == 4 && rank == 0 {
        assert_eq!(req.send_len, 0);
        assert!(req.receive_len > 0);
        if let Some(rev) = rev_req {
            assert!(rev.send_len > 0);
            assert_eq!(rev.receive_len, 0);
        }
    }
    if size == 6 {
        match rank {
            0 => {
                assert_eq!((req.send_len, req.receive_len), (0, 0));
                if let Some(rev) = rev_req {
                    assert_eq!((rev.send_len, rev.receive_len), (0, 0));
                }
            }
            2 | 4 => {
                assert_eq!(req.send_len, 0);
                assert!(req.receive_len > 0);
                if let Some(rev) = rev_req {
                    assert!(rev.send_len > 0);
                    assert_eq!(rev.receive_len, 0);
                }
            }
            _ => {
                assert!(req.send_len > 0 && req.receive_len > 0);
                if let Some(rev) = rev_req {
                    assert!(rev.send_len > 0 && rev.receive_len > 0);
                }
            }
        }
    }
}

fn run_2d_success<T>(
    topology: &Arc<MpiTopology<1>>,
    value: fn([usize; 2], [usize; 2]) -> T,
    zero: T,
) where
    T: Equivalence + Copy + PartialEq + Debug,
{
    let [source_pencil, destination_pencil] = permuted_2d_pair(topology);
    let extra = ExtraShape::new([2, 3]).unwrap();
    let source = fill_2d(Arc::clone(&source_pencil), extra.clone(), zero, value);
    let source_before = source.as_slice().to_vec();

    let (all_plan, p2p_plan, req) = both_plans(&source_pencil, &destination_pencil, &extra);

    let [all_dst, p2p_dst] = execute_both_plans(
        &all_plan,
        &p2p_plan,
        &source,
        (&destination_pencil, &extra),
        [req, req],
        (zero, zero),
    );
    assert_eq!(source.as_slice(), source_before.as_slice());
    check_2d(&p2p_dst, [2, 3], value);

    check_plan_in_place_and_roundtrip(
        &all_plan,
        &source_pencil,
        &destination_pencil,
        &extra,
        &source,
        &all_dst,
        (zero, zero),
    );
    check_plan_in_place_and_roundtrip(
        &p2p_plan,
        &source_pencil,
        &destination_pencil,
        &extra,
        &source,
        &p2p_dst,
        (zero, zero),
    );
}

fn check_zero_extra_plan<P: TransposePlanExt<2, 1>, T: Equivalence + Copy>(
    plan: &P,
    source_pencil: &Arc<Pencil<2, 1>>,
    destination_pencil: &Arc<Pencil<2, 1>>,
    zero_extra: &ExtraShape,
) {
    let req = plan.requirements(zero_extra).unwrap();
    assert_eq!((req.send_len, req.receive_len), (0, 0));
    let src =
        PencilArray::<T, 2, 1>::from_vec(Arc::clone(source_pencil), zero_extra.clone(), Vec::new())
            .unwrap();
    let mut dst = PencilArray::<T, 2, 1>::from_vec(
        Arc::clone(destination_pencil),
        zero_extra.clone(),
        Vec::new(),
    )
    .unwrap();
    let mut ws = AllToAllvTransposeWorkspace::from_vecs(Vec::new(), Vec::new());
    plan.exec_views(src.view(), dst.view_mut(), &mut ws)
        .unwrap();
    assert!(dst.is_empty());

    let mut many = ManyPencilArray::<T, 2, 1>::from_vec(
        vec![Arc::clone(source_pencil), Arc::clone(destination_pencil)],
        0,
        zero_extra.clone(),
        Vec::new(),
    )
    .unwrap();
    let mut in_ws = AllToAllvTransposeWorkspace::from_vecs(Vec::new(), Vec::new());
    plan.exec_in_place(&mut many, &mut in_ws).unwrap();
    assert!(
        many.active_pencil()
            .unwrap()
            .same_layout(destination_pencil.as_ref())
    );
    assert!(many.active_view().unwrap().is_empty());
}

fn run_2d_empty_success(topology: &Arc<MpiTopology<1>>) {
    let source_pencil = Pencil::<2, 1>::new(Arc::clone(topology), [3, 5], [0]).unwrap();
    let destination_pencil = source_pencil.with_decomposition([1]).unwrap();
    let rank = usize::try_from(topology.rank()).unwrap();
    let coordinate = topology.local_coords()[0];
    if (topology.process_grid()[0] == 4 && coordinate == 0)
        || (topology.process_grid()[0] == 6 && matches!(coordinate, 2 | 4))
    {
        assert_eq!(source_pencil.local_len(), 0);
        assert!(destination_pencil.local_len() > 0);
    }

    let extra = ExtraShape::scalar();
    let source = fill_2d_scalar(Arc::clone(&source_pencil), 0);
    let source_before = source.as_slice().to_vec();
    let (all_plan, p2p_plan, req) = both_plans(&source_pencil, &destination_pencil, &extra);
    assert_empty_partition_requirements(topology.size(), rank, req, None);

    let [all_dst, p2p_dst] = execute_both_plans(
        &all_plan,
        &p2p_plan,
        &source,
        (&destination_pencil, &extra),
        [req, req],
        (u64::MAX, 0_u64),
    );
    assert_eq!(source.as_slice(), source_before.as_slice());
    for x in 0..destination_pencil.local_shape_logical()[0] {
        for y in 0..destination_pencil.local_shape_logical()[1] {
            let global = [
                destination_pencil.local_ranges()[0].start + x,
                destination_pencil.local_ranges()[1].start + y,
            ];
            assert_eq!(
                p2p_dst.get_local(&[], [x, y]),
                Some(&value_2d_u64([0, 0], global))
            );
        }
    }
    check_plan_in_place_and_roundtrip(
        &all_plan,
        &source_pencil,
        &destination_pencil,
        &extra,
        &source,
        &all_dst,
        (u64::MAX, 0_u64),
    );
    check_plan_in_place_and_roundtrip(
        &p2p_plan,
        &source_pencil,
        &destination_pencil,
        &extra,
        &source,
        &p2p_dst,
        (u64::MAX, 0_u64),
    );

    // One-byte type: an empty `Vec<u8>` points at address 1 (`MPI_IN_PLACE` in Open MPI).
    let src_u8 = PencilArray::from_vec(
        Arc::clone(&source_pencil),
        extra.clone(),
        source.as_slice().iter().map(|&v| v as u8).collect(),
    )
    .unwrap();
    let [all_u8, _] = execute_both_plans(
        &all_plan,
        &p2p_plan,
        &src_u8,
        (&destination_pencil, &extra),
        [req, req],
        (0_u8, 0_u8),
    );
    check_plan_in_place_and_roundtrip(
        &all_plan,
        &source_pencil,
        &destination_pencil,
        &extra,
        &src_u8,
        &all_u8,
        (u8::MAX, 0_u8),
    );

    let zero_extra = ExtraShape::new([3, 0]).unwrap();
    check_zero_extra_plan::<_, u64>(&all_plan, &source_pencil, &destination_pencil, &zero_extra);
    check_zero_extra_plan::<_, u64>(&p2p_plan, &source_pencil, &destination_pencil, &zero_extra);
}

fn run_point_to_point_large_payload(topology: &Arc<MpiTopology<1>>) {
    let size = topology.size();
    // Each nonzero peer segment is 128 * 512 u64 values = 512 KiB.
    let global_shape = [128 * size, 512 * size];
    let source_pencil = Pencil::<2, 1>::new(Arc::clone(topology), global_shape, [0]).unwrap();
    let destination_pencil = source_pencil.with_decomposition([1]).unwrap();
    let shape = source_pencil.local_shape_logical();
    let ranges = source_pencil.local_ranges();
    let mut storage = Vec::with_capacity(source_pencil.local_len());
    for y in 0..shape[1] {
        for x in 0..shape[0] {
            storage.push(((ranges[0].start + x) * global_shape[1] + ranges[1].start + y) as u64);
        }
    }
    let source =
        PencilArray::from_vec(Arc::clone(&source_pencil), ExtraShape::scalar(), storage).unwrap();
    let (all_plan, p2p_plan, p2p_req) =
        both_plans(&source_pencil, &destination_pencil, &ExtraShape::scalar());
    let [all_dst, p2p_dst] = execute_both_plans(
        &all_plan,
        &p2p_plan,
        &source,
        (&destination_pencil, &ExtraShape::scalar()),
        [p2p_req, p2p_req],
        (u64::MAX, 0_u64),
    );
    let dst_shape = destination_pencil.local_shape_logical();
    for x in 0..dst_shape[0] {
        for y in 0..dst_shape[1] {
            let global = [
                destination_pencil.local_ranges()[0].start + x,
                destination_pencil.local_ranges()[1].start + y,
            ];
            assert_eq!(
                p2p_dst.get_local(&[], [x, y]),
                Some(&((global[0] * global_shape[1] + global[1]) as u64))
            );
        }
    }

    let mut p2p_in_place = many_from_source(
        Arc::clone(&source_pencil),
        Arc::clone(&destination_pencil),
        ExtraShape::scalar(),
        &source,
        u64::MAX,
    );
    let mut ws = workspace_from(p2p_req, 0_u64);
    p2p_plan
        .execute_in_place(&mut p2p_in_place, &mut ws)
        .unwrap();
    assert_eq!(
        p2p_in_place.active_view().unwrap().as_slice(),
        all_dst.as_slice()
    );
}

fn run_views_preflight_failures<P: TransposePlanExt<2, 1>>(
    topology: &Arc<MpiTopology<1>>,
    global_shape: [usize; 2],
) {
    let source_pencil = Pencil::<2, 1>::new_permuted(
        Arc::clone(topology),
        global_shape,
        [0],
        AxisPermutation::identity(),
    )
    .unwrap();
    let destination_pencil = source_pencil
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap()
        .with_decomposition([1])
        .unwrap();
    let extra = ExtraShape::new([2, 3]).unwrap();
    let source = fill_2d(
        Arc::clone(&source_pencil),
        extra.clone(),
        0_u64,
        value_2d_u64,
    );
    let source_before = source.as_slice().to_vec();
    let plan = P::new_plan(Arc::clone(&source_pencil), Arc::clone(&destination_pencil)).unwrap();
    let req = plan.requirements(&extra).unwrap();
    let reverse = P::new_plan(Arc::clone(&destination_pencil), Arc::clone(&source_pencil)).unwrap();
    let rev_req = reverse.requirements(&extra).unwrap();
    let rank = usize::try_from(topology.rank()).unwrap();
    let size = topology.size();
    let full_ws = || workspace_from(req, 0_u64);

    if global_shape == [3, 5] {
        assert_empty_partition_requirements(size, rank, req, Some(rev_req));
    }

    let dst_with = |fill: u64| {
        PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), fill).unwrap()
    };
    let expect_views_err = |fill: u64,
                            run: &mut dyn FnMut(
        &mut PencilArray<u64, 2, 1>,
    ) -> Result<(), AllToAllvTransposeError>| {
        let mut dst = dst_with(fill);
        let before = dst.as_slice().to_vec();
        assert!(run(&mut dst).is_err());
        assert_eq!(dst.as_slice(), before.as_slice());
        assert_eq!(source.as_slice(), source_before.as_slice());
    };

    let last = topology.local_coords()[0] + 1 == topology.process_grid()[0];
    let send_trigger = if global_shape == [3, 5] {
        last
    } else {
        rank == 0
    };
    for (short_send, trigger, fill) in [(true, send_trigger, 700_u64), (false, last, 701_u64)] {
        expect_views_err(fill, &mut |dst| {
            let mut ws = if trigger {
                let (s, r) = if short_send {
                    (Vec::new(), vec![0_u64; req.receive_len])
                } else {
                    (vec![0_u64; req.send_len], Vec::new())
                };
                AllToAllvTransposeWorkspace::from_vecs(s, r)
            } else {
                full_ws()
            };
            plan.exec_views(source.view(), dst.view_mut(), &mut ws)
        });
    }

    let mut cap_ws = AllToAllvTransposeWorkspace::from_vecs(
        Vec::with_capacity(req.send_len),
        Vec::with_capacity(req.receive_len),
    );
    let mut cap_dst = dst_with(95_u64);
    let cap_before = cap_dst.as_slice().to_vec();
    let cap_res = plan.exec_views(source.view(), cap_dst.view_mut(), &mut cap_ws);
    if req.send_len > 0 || req.receive_len > 0 || size > 1 {
        assert!(matches!(
            cap_res,
            Err(AllToAllvTransposeError::WorkspaceTooSmall { .. })
                | Err(AllToAllvTransposeError::CollectivePreconditionFailed)
        ));
        assert_eq!(cap_dst.as_slice(), cap_before.as_slice());
    }

    let wrong_src = dst_with(17_u64);
    expect_views_err(91_u64, &mut |dst| {
        let mut ws = full_ws();
        let src_v = if rank == 0 {
            wrong_src.view()
        } else {
            source.view()
        };
        plan.exec_views(src_v, dst.view_mut(), &mut ws)
    });

    let mut dst = PencilArray::from_elem(
        Arc::clone(if rank == 0 {
            &source_pencil
        } else {
            &destination_pencil
        }),
        extra.clone(),
        702_u64,
    )
    .unwrap();
    let before = dst.as_slice().to_vec();
    assert!(
        plan.exec_views(source.view(), dst.view_mut(), &mut full_ws())
            .is_err()
    );
    assert_eq!(dst.as_slice(), before.as_slice());

    let alt_extra = ExtraShape::new([3, 2]).unwrap();
    let alt_src =
        PencilArray::from_elem(Arc::clone(&source_pencil), alt_extra.clone(), 18_u64).unwrap();
    expect_views_err(94_u64, &mut |dst| {
        let mut ws = full_ws();
        let src_v = if rank == 0 {
            alt_src.view()
        } else {
            source.view()
        };
        plan.exec_views(src_v, dst.view_mut(), &mut ws)
    });

    for (alt, fill_with_2d) in [(alt_extra, true), (ExtraShape::new([6]).unwrap(), false)] {
        let local_extra = if rank == 0 { alt } else { extra.clone() };
        let local_src = if fill_with_2d {
            fill_2d(
                Arc::clone(&source_pencil),
                local_extra.clone(),
                0_u64,
                value_2d_u64,
            )
        } else {
            PencilArray::from_elem(Arc::clone(&source_pencil), local_extra.clone(), 19_u64).unwrap()
        };
        let local_src_before = local_src.as_slice().to_vec();
        let mut local_dst = PencilArray::from_elem(
            Arc::clone(&destination_pencil),
            local_extra.clone(),
            703_u64,
        )
        .unwrap();
        let before = local_dst.as_slice().to_vec();
        let mut local_ws = workspace_for(&plan, &local_extra, 0_u64);
        let res = plan.exec_views(local_src.view(), local_dst.view_mut(), &mut local_ws);
        if size == 1 {
            assert!(res.is_ok());
            if fill_with_2d {
                check_2d(&local_dst, [3, 2], value_2d_u64);
            } else {
                assert!(local_dst.as_slice().iter().all(|&v| v == 19));
            }
        } else {
            assert!(res.is_err());
            assert_eq!(local_dst.as_slice(), before.as_slice());
        }
        assert_eq!(local_src.as_slice(), local_src_before.as_slice());
    }

    let mut reusable_ws = max_workspace(req, rev_req, 0_u64);
    expect_views_err(704_u64, &mut |dst| {
        if rank == 0 {
            reverse.exec_views(source.view(), dst.view_mut(), &mut reusable_ws)
        } else {
            plan.exec_views(source.view(), dst.view_mut(), &mut reusable_ws)
        }
    });

    let check_rank0_mismatch =
        |run_rank0: &mut dyn FnMut() -> Result<(), AllToAllvTransposeError>| {
            let mut dst_u64 = dst_with(705_u64);
            let u64_before = dst_u64.as_slice().to_vec();
            let res = if rank == 0 {
                run_rank0()
            } else {
                plan.exec_views(source.view(), dst_u64.view_mut(), &mut full_ws())
            };
            assert_eq!(res.is_ok(), size == 1);
            if size > 1 {
                assert_eq!(dst_u64.as_slice(), u64_before.as_slice());
            }
        };
    check_rank0_mismatch(&mut || {
        let src_f64 = fill_2d(
            Arc::clone(&source_pencil),
            extra.clone(),
            0.0_f64,
            value_2d_f64,
        );
        let mut dst_f64 =
            PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), 705.0_f64)
                .unwrap();
        let before = dst_f64.as_slice().to_vec();
        let res = plan.exec_views(
            src_f64.view(),
            dst_f64.view_mut(),
            &mut workspace_for(&plan, &extra, 0.0_f64),
        );
        if size > 1 {
            assert_eq!(dst_f64.as_slice(), before.as_slice());
        }
        res
    });
    check_rank0_mismatch(&mut || {
        let src_u32 =
            PencilArray::from_elem(Arc::clone(&source_pencil), extra.clone(), 1_u32).unwrap();
        let mut dst_u32 =
            PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), 97_u32).unwrap();
        let before = dst_u32.as_slice().to_vec();
        let res = plan.exec_views(
            src_u32.view(),
            dst_u32.view_mut(),
            &mut workspace_for(&plan, &extra, 0_u32),
        );
        if size > 1 {
            assert_eq!(dst_u32.as_slice(), before.as_slice());
        }
        res
    });

    check_rank0_mismatch(&mut || {
        P::new_plan(Arc::clone(&source_pencil), Arc::clone(&destination_pencil)).map(|_| ())
    });

    let mut final_dst = dst_with(709_u64);
    plan.exec_views(source.view(), final_dst.view_mut(), &mut reusable_ws)
        .unwrap();
    check_2d(&final_dst, [2, 3], value_2d_u64);
}

fn run_in_place_preflight_failures<P: TransposePlanExt<2, 1>>(topology: &Arc<MpiTopology<1>>) {
    let [source_pencil, destination_pencil] = permuted_2d_pair(topology);
    let extra = ExtraShape::new([2, 3]).unwrap();
    let source = fill_2d(
        Arc::clone(&source_pencil),
        extra.clone(),
        0_u64,
        value_2d_u64,
    );
    let source_before = source.as_slice().to_vec();
    let plan = P::new_plan(Arc::clone(&source_pencil), Arc::clone(&destination_pencil)).unwrap();
    let (all_plan, p2p_plan) = new_both_plans(&source_pencil, &destination_pencil);
    let req = plan.requirements(&extra).unwrap();
    let reverse = P::new_plan(Arc::clone(&destination_pencil), Arc::clone(&source_pencil)).unwrap();
    let rev_req = reverse.requirements(&extra).unwrap();
    let rank = usize::try_from(topology.rank()).unwrap();
    let size = topology.size();
    let full_ws = || workspace_from(req, u64::MAX);
    let make_array = || {
        many_from_source(
            Arc::clone(&source_pencil),
            Arc::clone(&destination_pencil),
            extra.clone(),
            &source,
            700_u64,
        )
    };
    let expect_in_place_preserved = |arr: &mut ManyPencilArray<u64, 2, 1>,
                                     ws: &mut AllToAllvTransposeWorkspace<u64>,
                                     expected_layout: &Pencil<2, 1>,
                                     rev_on_root: bool| {
        let before = arr.active_view().unwrap().as_slice().to_vec();
        let ws_before = format!("{ws:?}");
        let active_plan = if rev_on_root && rank == 0 {
            &reverse
        } else {
            &plan
        };
        assert!(active_plan.exec_in_place(arr, ws).is_err());
        assert!(arr.active_pencil().unwrap().same_layout(expected_layout));
        assert_eq!(arr.active_view().unwrap().as_slice(), before.as_slice());
        assert_eq!(format!("{ws:?}"), ws_before);
    };

    let mut expected =
        PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), 0_u64).unwrap();
    plan.exec_views(source.view(), expected.view_mut(), &mut full_ws())
        .unwrap();

    assert!(req.send_len > 0 && req.receive_len > 0);
    for short_send in [true, false] {
        let mut arr = make_array();
        let mut ws = if rank == 0 {
            let (s, r) = if short_send {
                (Vec::new(), vec![u64::MAX; req.receive_len])
            } else {
                (vec![u64::MAX; req.send_len], Vec::new())
            };
            AllToAllvTransposeWorkspace::from_vecs(s, r)
        } else {
            full_ws()
        };
        expect_in_place_preserved(&mut arr, &mut ws, &source_pencil, false);
    }

    let mut wrong_src = if rank == 0 {
        many_2d_with_value(
            Arc::clone(&source_pencil),
            Arc::clone(&destination_pencil),
            1,
            extra.clone(),
            701_u64,
        )
    } else {
        make_array()
    };
    let mut ws = full_ws();
    let wrong_layout = if rank == 0 {
        &destination_pencil
    } else {
        &source_pencil
    };
    expect_in_place_preserved(&mut wrong_src, &mut ws, wrong_layout, false);

    if rank == 0 {
        wrong_src
            .overwrite_with(source_pencil.as_ref(), |mut view| {
                view.as_mut_slice().copy_from_slice(source.as_slice());
                Ok::<_, ()>(())
            })
            .unwrap();
    }
    plan.exec_in_place(&mut wrong_src, &mut ws).unwrap();
    assert!(
        wrong_src
            .active_pencil()
            .unwrap()
            .same_layout(destination_pencil.as_ref())
    );
    assert_eq!(
        wrong_src.active_view().unwrap().as_slice(),
        expected.as_slice()
    );

    let mut missing_dst = if rank == 0 {
        ManyPencilArray::from_elem(vec![Arc::clone(&source_pencil)], 0, extra.clone(), 702_u64)
            .unwrap()
    } else {
        make_array()
    };
    missing_dst
        .active_view_mut()
        .unwrap()
        .as_mut_slice()
        .copy_from_slice(source.as_slice());
    expect_in_place_preserved(&mut missing_dst, &mut full_ws(), &source_pencil, false);

    let mut poisoned = make_array();
    let mut poisoned_expected = poisoned.active_view().unwrap().as_slice().to_vec();
    if let Some(first) = poisoned_expected.first_mut() {
        *first = 777;
    }
    if rank == 0 {
        assert!(matches!(
            poisoned.overwrite_with(source_pencil.as_ref(), |mut view| {
                if let Some(first) = view.as_mut_slice().first_mut() {
                    *first = 777;
                }
                Err::<(), _>("poison")
            }),
            Err(pencil_array::OverwriteError::Writer("poison"))
        ));
    }
    let mut ws = full_ws();
    let ws_before = format!("{ws:?}");
    assert!(plan.exec_in_place(&mut poisoned, &mut ws).is_err());
    if rank == 0 {
        assert_eq!(poisoned.active_view().unwrap_err(), ArrayError::Poisoned);
        poisoned
            .overwrite_with(source_pencil.as_ref(), |mut view| {
                assert_eq!(view.as_slice(), poisoned_expected.as_slice());
                view.as_mut_slice().copy_from_slice(&poisoned_expected);
                Ok::<_, ()>(())
            })
            .unwrap();
    } else {
        assert!(
            poisoned
                .active_pencil()
                .unwrap()
                .same_layout(source_pencil.as_ref())
        );
        assert_eq!(
            poisoned.active_view().unwrap().as_slice(),
            source.as_slice()
        );
    }
    assert_eq!(format!("{ws:?}"), ws_before);

    let local_extra = if rank == 0 {
        ExtraShape::new([3, 2]).unwrap()
    } else {
        extra.clone()
    };
    let local_src = fill_2d(
        Arc::clone(&source_pencil),
        local_extra.clone(),
        0_u64,
        value_2d_u64,
    );
    let mut local_arr = many_from_source(
        Arc::clone(&source_pencil),
        Arc::clone(&destination_pencil),
        local_extra.clone(),
        &local_src,
        703_u64,
    );
    let mut local_ws = workspace_for(&plan, &local_extra, u64::MAX);
    if size == 1 {
        plan.exec_in_place(&mut local_arr, &mut local_ws).unwrap();
        assert!(
            local_arr
                .active_pencil()
                .unwrap()
                .same_layout(destination_pencil.as_ref())
        );
    } else {
        expect_in_place_preserved(&mut local_arr, &mut local_ws, &source_pencil, false);
    }

    let src_f64 = fill_2d(
        Arc::clone(&source_pencil),
        extra.clone(),
        0.0_f64,
        value_2d_f64,
    );
    let type_res = if rank == 0 {
        let mut arr = many_from_source(
            Arc::clone(&source_pencil),
            Arc::clone(&destination_pencil),
            extra.clone(),
            &src_f64,
            704.0_f64,
        );
        let mut ws = workspace_for(&plan, &extra, -1.0_f64);
        let before = format!("{ws:?}");
        let res = plan.exec_in_place(&mut arr, &mut ws);
        if size > 1 {
            assert_eq!(format!("{ws:?}"), before);
        }
        res
    } else {
        let mut arr = make_array();
        let mut ws = full_ws();
        let before = format!("{ws:?}");
        let res = plan.exec_in_place(&mut arr, &mut ws);
        if size > 1 {
            assert_eq!(format!("{ws:?}"), before);
        }
        res
    };
    assert_eq!(type_res.is_ok(), size == 1);

    let mut dir_arr = if rank == 0 {
        many_2d_with_value(
            Arc::clone(&source_pencil),
            Arc::clone(&destination_pencil),
            1,
            extra.clone(),
            705_u64,
        )
    } else {
        make_array()
    };
    let mut dir_ws = max_workspace(req, rev_req, u64::MAX);
    if size == 1 {
        let active_plan = if rank == 0 { &reverse } else { &plan };
        active_plan
            .exec_in_place(&mut dir_arr, &mut dir_ws)
            .unwrap();
    } else {
        expect_in_place_preserved(&mut dir_arr, &mut dir_ws, wrong_layout, true);
        if rank == 0 {
            dir_arr = make_array();
        }
        plan.exec_in_place(&mut dir_arr, &mut dir_ws).unwrap();
        assert_eq!(
            dir_arr.active_view().unwrap().as_slice(),
            expected.as_slice()
        );
    }

    let check_mixed_op =
        |skip: bool, rank0: &mut dyn FnMut() -> Result<(), AllToAllvTransposeError>| {
            if skip {
                return;
            }
            let res = if rank == 0 {
                rank0()
            } else {
                let mut arr = make_array();
                let before = arr.active_view().unwrap().as_slice().to_vec();
                let res = plan.exec_in_place(&mut arr, &mut full_ws());
                if size > 1 {
                    assert!(
                        arr.active_pencil()
                            .unwrap()
                            .same_layout(source_pencil.as_ref())
                    );
                    assert_eq!(arr.active_view().unwrap().as_slice(), before.as_slice());
                }
                res
            };
            assert_eq!(res.is_ok(), size == 1);
        };
    let check_mixed_views = |fill: u64, is_p2p: bool| {
        let mut dst =
            PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), fill).unwrap();
        let before = dst.as_slice().to_vec();
        let mut ws = workspace_from(req, 0_u64);
        let res = if is_p2p {
            p2p_plan.execute_views(source.view(), dst.view_mut(), &mut ws)
        } else {
            all_plan.execute_views(source.view(), dst.view_mut(), &mut ws)
        };
        if size > 1 {
            assert_eq!(dst.as_slice(), before.as_slice());
        }
        res
    };
    let check_mixed_in_place = |is_p2p: bool| {
        let mut arr = make_array();
        let before = arr.active_view().unwrap().as_slice().to_vec();
        let mut ws = workspace_from(req, 0_u64);
        let res = if is_p2p {
            p2p_plan.execute_in_place(&mut arr, &mut ws)
        } else {
            all_plan.execute_in_place(&mut arr, &mut ws)
        };
        if size > 1 {
            assert_eq!(arr.active_view().unwrap().as_slice(), before.as_slice());
        }
        res
    };
    check_mixed_op(false, &mut || {
        AllToAllvTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
            .map(|_| ())
    });
    check_mixed_op(false, &mut || check_mixed_views(706_u64, false));
    check_mixed_op(!P::IS_P2P, &mut || check_mixed_in_place(false));
    check_mixed_op(false, &mut || {
        PointToPointTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
            .map(|_| ())
    });
    check_mixed_op(false, &mut || check_mixed_views(707_u64, true));
    check_mixed_op(P::IS_P2P, &mut || check_mixed_in_place(true));

    // Zero extra elements complete the collective and commit the layout.
    let zero_extra = ExtraShape::new([2, 0]).unwrap();
    check_zero_extra_plan::<_, u64>(&plan, &source_pencil, &destination_pencil, &zero_extra);
    assert_eq!(source.as_slice(), source_before.as_slice());
}

fn pencil_3d(
    topology: &Arc<MpiTopology<2>>,
    decomposition: [usize; 2],
    permutation: [usize; 3],
) -> Arc<Pencil<3, 2>> {
    Pencil::<3, 2>::new_permuted(
        Arc::clone(topology),
        [5, 2, 7],
        decomposition,
        AxisPermutation::new(permutation).unwrap(),
    )
    .unwrap()
}

fn collect_3d_order<T: Copy>(
    pencil: &Pencil<3, 2>,
    axes_slow_to_fast: [usize; 3],
    value: fn([usize; 3]) -> T,
) -> Vec<T> {
    let shape = pencil.local_shape_logical();
    let ranges = pencil.local_ranges();
    let [a0, a1, a2] = axes_slow_to_fast;
    let mut out = Vec::with_capacity(pencil.local_len());
    for i0 in 0..shape[a0] {
        for i1 in 0..shape[a1] {
            for i2 in 0..shape[a2] {
                let mut g = [0; 3];
                g[a0] = ranges[a0].start + i0;
                g[a1] = ranges[a1].start + i1;
                g[a2] = ranges[a2].start + i2;
                out.push(value(g));
            }
        }
    }
    out
}

fn fill_3d_physical<T: Copy>(
    pencil: Arc<Pencil<3, 2>>,
    value: fn([usize; 3]) -> T,
) -> PencilArray<T, 3, 2> {
    let physical = collect_3d_order(&pencil, [1, 0, 2], value);
    PencilArray::from_vec(pencil, ExtraShape::scalar(), physical).unwrap()
}

fn expected_3d_physical<T: Copy>(pencil: &Pencil<3, 2>, value: fn([usize; 3]) -> T) -> Vec<T> {
    collect_3d_order(pencil, [0, 2, 1], value)
}

fn run_3d_success<T>(
    topology: &Arc<MpiTopology<2>>,
    source_decomposition: [usize; 2],
    destination_decomposition: [usize; 2],
    value: fn([usize; 3]) -> T,
    zero: T,
    check_last_coord_shortage: bool,
) where
    T: Equivalence + Copy + PartialEq + Debug,
{
    let source_pencil = pencil_3d(topology, source_decomposition, [2, 0, 1]);
    let destination_pencil = pencil_3d(topology, destination_decomposition, [1, 2, 0]);
    let source = fill_3d_physical(Arc::clone(&source_pencil), value);
    let source_before = source.as_slice().to_vec();
    let expected = expected_3d_physical(&destination_pencil, value);
    let extra = ExtraShape::scalar();
    let (all_plan, p2p_plan, all_req) = both_plans(&source_pencil, &destination_pencil, &extra);

    let [mut all_dst, p2p_dst] = execute_both_plans(
        &all_plan,
        &p2p_plan,
        &source,
        (&destination_pencil, &extra),
        [all_req, all_req],
        (zero, zero),
    );
    assert_eq!(source.as_slice(), source_before.as_slice());
    assert_eq!(all_dst.as_slice(), expected.as_slice());
    assert_eq!(p2p_dst.as_slice(), expected.as_slice());
    check_view_3d(&p2p_dst.view(), p2p_dst.pencil(), value);

    if check_last_coord_shortage {
        let dst_before = all_dst.as_slice().to_vec();
        let last_coords: [usize; 2] = std::array::from_fn(|axis| topology.process_grid()[axis] - 1);
        let on_last = *topology.local_coords() == last_coords;
        if on_last {
            assert!(all_req.send_len > 0 && all_req.receive_len > 0);
        }
        for short_send in [true, false] {
            let mut ws = if on_last {
                if short_send {
                    AllToAllvTransposeWorkspace::from_vecs(
                        Vec::new(),
                        vec![zero; all_req.receive_len],
                    )
                } else {
                    AllToAllvTransposeWorkspace::from_vecs(vec![zero; all_req.send_len], Vec::new())
                }
            } else {
                workspace_from(all_req, zero)
            };
            let result = all_plan.execute_views(source.view(), all_dst.view_mut(), &mut ws);
            if on_last {
                assert!(matches!(
                    result,
                    Err(AllToAllvTransposeError::WorkspaceTooSmall { .. })
                ));
            } else {
                assert_eq!(
                    result,
                    Err(AllToAllvTransposeError::CollectivePreconditionFailed)
                );
            }
            assert_eq!(source.as_slice(), source_before.as_slice());
            assert_eq!(all_dst.as_slice(), dst_before.as_slice());
        }
    }

    check_plan_in_place_and_roundtrip(
        &all_plan,
        &source_pencil,
        &destination_pencil,
        &extra,
        &source,
        &all_dst,
        (zero, zero),
    );
    check_plan_in_place_and_roundtrip(
        &p2p_plan,
        &source_pencil,
        &destination_pencil,
        &extra,
        &source,
        &p2p_dst,
        (zero, zero),
    );
}

fn run_3d_tail_check(topology: &Arc<MpiTopology<2>>) {
    let source_pencil = pencil_3d(topology, [2, 0], [2, 0, 1]);
    let destination_pencil = pencil_3d(topology, [2, 1], [1, 2, 0]);
    let third_pencil = pencil_3d(topology, [0, 1], [0, 1, 2]);
    let source = fill_3d_physical(Arc::clone(&source_pencil), value_3d);
    let expected = expected_3d_physical(&destination_pencil, value_3d);
    let max_len = source_pencil
        .local_len()
        .max(destination_pencil.local_len())
        .max(third_pencil.local_len());
    let mut initial = vec![0xfeed_u64; max_len];
    initial[..source.as_slice().len()].copy_from_slice(source.as_slice());

    if (*topology.process_grid() == [2, 2] && *topology.local_coords() == [1, 0])
        || (*topology.process_grid() == [2, 3] && *topology.local_coords() == [1, 1])
    {
        assert!(third_pencil.local_len() > destination_pencil.local_len());
    }

    fn check_one<P: TransposePlanExt<3, 2>>(
        source_pencil: &Arc<Pencil<3, 2>>,
        destination_pencil: &Arc<Pencil<3, 2>>,
        third_pencil: &Arc<Pencil<3, 2>>,
        initial: &[u64],
        expected: &[u64],
    ) {
        let plan = P::new_plan(Arc::clone(source_pencil), Arc::clone(destination_pencil)).unwrap();
        let req = plan.requirements(&ExtraShape::scalar()).unwrap();
        let mut array = ManyPencilArray::from_vec(
            vec![
                Arc::clone(source_pencil),
                Arc::clone(destination_pencil),
                Arc::clone(third_pencil),
            ],
            0,
            ExtraShape::scalar(),
            initial.to_vec(),
        )
        .unwrap();
        let mut ws = workspace_from(req, 0_u64);
        plan.exec_in_place(&mut array, &mut ws).unwrap();
        assert_eq!(array.active_view().unwrap().as_slice(), expected);

        let dst_before = array.active_view().unwrap().as_slice().to_vec();
        let mut failed_ws = AllToAllvTransposeWorkspace::from_vecs(Vec::new(), Vec::new());
        assert!(plan.exec_in_place(&mut array, &mut failed_ws).is_err());
        assert_eq!(
            array.active_view().unwrap().as_slice(),
            dst_before.as_slice()
        );

        if third_pencil.local_len() > destination_pencil.local_len() {
            let dst_len = destination_pencil.local_len();
            array
                .overwrite_with(third_pencil.as_ref(), |mut view| {
                    assert_eq!(
                        &view.as_slice()[dst_len..],
                        &initial[dst_len..third_pencil.local_len()]
                    );
                    view.as_mut_slice()
                        .copy_from_slice(&initial[..third_pencil.local_len()]);
                    Ok::<_, ()>(())
                })
                .unwrap();
        }
    }

    check_one::<AllToAllvTransposePlan<3, 2>>(
        &source_pencil,
        &destination_pencil,
        &third_pencil,
        &initial,
        &expected,
    );
    check_one::<PointToPointTransposePlan<3, 2>>(
        &source_pencil,
        &destination_pencil,
        &third_pencil,
        &initial,
        &expected,
    );
}

#[cfg(target_pointer_width = "64")]
fn run_metadata_only_count_limits(topology: &Arc<MpiTopology<1>>) {
    let size = topology.process_grid()[0];
    let (x, peer_count) = match size {
        4 => (2_147_483_648usize, 536_870_912usize),
        6 => (2_147_483_652usize, 357_913_942usize),
        _ => return,
    };

    assert_eq!(peer_count.checked_mul(size), Some(x));
    let last_displacement = peer_count.checked_mul(size - 1).unwrap();
    assert!(mpi::Count::try_from(peer_count).is_ok());
    assert!(mpi::Count::try_from(last_displacement).is_ok());
    assert!(mpi::Count::try_from(x).is_err());

    let source = Pencil::<2, 1>::new(Arc::clone(topology), [x, size], [0]).unwrap();
    let destination = source.with_decomposition([1]).unwrap();
    assert_eq!((source.local_len(), destination.local_len()), (x, x));

    let (_, _, req) = both_plans(&source, &destination, &ExtraShape::scalar());
    assert_eq!(
        req,
        TransposeWorkspaceRequirements {
            send_len: x,
            receive_len: x
        }
    );
}

/// Executions do not allocate (#255), from the first call on: the plan owns
/// its per-peer counts and the descriptor is agreed from stack chunks.
/// Point-to-point still reserves its receive and send request vectors.
fn run_steady_state_allocations(topology: &Arc<MpiTopology<1>>) {
    let [source_pencil, destination_pencil] = permuted_2d_pair(topology);
    let extra = ExtraShape::new([2, 3]).unwrap();
    let zero = Complex64::new(0.0, 0.0);
    let source = PencilArray::from_elem(
        Arc::clone(&source_pencil),
        extra.clone(),
        Complex64::new(1.0, -2.0),
    )
    .unwrap();
    let mut destination =
        PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), zero).unwrap();
    let mut many = ManyPencilArray::from_elem(
        vec![Arc::clone(&source_pencil), Arc::clone(&destination_pencil)],
        0,
        extra.clone(),
        zero,
    )
    .unwrap();
    let len = source_pencil
        .local_len()
        .max(destination_pencil.local_len())
        * extra.element_count();
    let mut workspace = AllToAllvTransposeWorkspace::from_vecs(vec![zero; len], vec![zero; len]);

    macro_rules! measure_ops {
        ($($op:expr),+ $(,)?) => {
            (0..3).map(|_| [$(allocations(|| { $op })),+]).collect::<Vec<_>>()
        };
    }

    let forward =
        AllToAllvTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
            .unwrap();
    let backward =
        AllToAllvTransposePlan::new(Arc::clone(&destination_pencil), Arc::clone(&source_pencil))
            .unwrap();
    let alltoallv = measure_ops!(
        forward
            .execute_views(source.view(), destination.view_mut(), &mut workspace)
            .unwrap(),
        {
            forward
                .execute_views_with_timing(source.view(), destination.view_mut(), &mut workspace)
                .unwrap();
        },
        forward.execute_in_place(&mut many, &mut workspace).unwrap(),
        backward
            .execute_in_place(&mut many, &mut workspace)
            .unwrap(),
        {
            forward
                .execute_in_place_with_timing(&mut many, &mut workspace)
                .unwrap();
        },
        {
            backward
                .execute_in_place_with_timing(&mut many, &mut workspace)
                .unwrap();
        },
    );

    let forward =
        PointToPointTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
            .unwrap();
    let backward =
        PointToPointTransposePlan::new(Arc::clone(&destination_pencil), Arc::clone(&source_pencil))
            .unwrap();
    let point_to_point = measure_ops!(
        forward
            .execute_views(source.view(), destination.view_mut(), &mut workspace)
            .unwrap(),
        {
            forward
                .execute_views_with_timing(source.view(), destination.view_mut(), &mut workspace)
                .unwrap();
        },
        forward
            .execute_views_with_callback(
                source.view(),
                destination.view_mut(),
                &mut workspace,
                |_| Ok::<(), ()>(())
            )
            .unwrap(),
        forward.execute_in_place(&mut many, &mut workspace).unwrap(),
        backward
            .execute_in_place(&mut many, &mut workspace)
            .unwrap(),
        {
            forward
                .execute_in_place_with_timing(&mut many, &mut workspace)
                .unwrap();
        },
        {
            backward
                .execute_in_place_with_timing(&mut many, &mut workspace)
                .unwrap();
        },
        {
            forward
                .execute_in_place_with_callback(&mut many, &mut workspace, |_| Ok::<(), ()>(()))
                .unwrap();
            backward
                .execute_in_place(&mut many, &mut workspace)
                .unwrap();
        },
    );
    println!("execution allocations: alltoallv={alltoallv:?} point_to_point={point_to_point:?}");

    for calls in &alltoallv {
        assert_eq!(
            calls, &[0; 6],
            "Alltoallv executions allocate: {alltoallv:?}"
        );
    }
    // The last entry runs two transposes, so it reserves twice.
    for calls in &point_to_point {
        assert_eq!(
            calls,
            &[2, 2, 2, 2, 2, 2, 2, 4],
            "point-to-point executions allocate beyond their request vectors: {point_to_point:?}"
        );
    }
}

fn run_registry_validation_allocations(topology: &Arc<MpiTopology<1>>) {
    // 18 distinct layouts (the reviewed head spilled its row tables to the heap past 14): validation
    // reads the pencils in place and allocates on no outcome (pencils boxed, storage sized beforehand).
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let layouts: Vec<Arc<Pencil<3, 1>>> = (0..3)
        .flat_map(|axis| permutations.map(|logical_to_memory| (axis, logical_to_memory)))
        .map(|(axis, logical_to_memory)| {
            Pencil::new(Arc::clone(topology), [4, 5, 6], [axis])
                .unwrap()
                .with_permutation(AxisPermutation::new(logical_to_memory).unwrap())
                .unwrap()
        })
        .collect();
    let required = layouts
        .iter()
        .map(|pencil| pencil.local_len())
        .max()
        .unwrap();
    let mut duplicated = layouts.clone();
    duplicated[17] = Arc::clone(&layouts[0]);
    let invalid_active = ArrayError::InvalidActiveLayout {
        index: 18,
        layout_count: 18,
    };
    for (pencils, active, expected) in [
        (layouts.clone(), 17, None),
        (layouts.clone(), 18, Some(invalid_active)),
        (duplicated, 0, Some(ArrayError::IncompatiblePencils)),
    ] {
        let pencils = pencils.into_boxed_slice();
        let (extra, storage) = (ExtraShape::scalar(), vec![0_u64; required]);
        let mut result = None;
        let count = allocations(|| {
            result = Some(ManyPencilArray::from_vec_preserving(
                pencils, active, extra, storage,
            ));
        });
        assert_eq!(count, 0, "registry validation allocated ({expected:?})");
        match (result.unwrap(), expected) {
            (Ok(array), None) => {
                assert!(std::ptr::eq(
                    array.active_pencil().unwrap(),
                    layouts[17].as_ref()
                ));
            }
            (Err((error, storage)), Some(expected)) => {
                assert_eq!(error, expected);
                assert_eq!(storage.len(), required);
            }
            (outcome, expected) => panic!("{:?} instead of {expected:?}", outcome.err()),
        }
    }
}

/// Seventy extra axes spread the execution descriptor over three 64-word
/// agreement chunks. Every rank reports a difference confined to the first or
/// to the last chunk as a descriptor mismatch and leaves the destination
/// untouched.
fn run_chunked_descriptor_agreement(topology: &Arc<MpiTopology<1>>) {
    fn execute<T: Equivalence + Copy + PartialEq + Debug>(
        [source_pencil, destination_pencil]: &[Arc<Pencil<2, 1>>; 2],
        [source_extra, destination_extra]: [&ExtraShape; 2],
        value: T,
        fill: T,
    ) -> [Result<(), AllToAllvTransposeError>; 2] {
        let source =
            PencilArray::from_elem(Arc::clone(source_pencil), source_extra.clone(), value).unwrap();
        let mut destination = PencilArray::from_elem(
            Arc::clone(destination_pencil),
            destination_extra.clone(),
            fill,
        )
        .unwrap();
        let (alltoallv, point_to_point, req) =
            both_plans(source_pencil, destination_pencil, source_extra);
        let mut workspace = workspace_from(req, fill);
        let results = [
            alltoallv.execute_views(source.view(), destination.view_mut(), &mut workspace),
            point_to_point.execute_views(source.view(), destination.view_mut(), &mut workspace),
        ];
        let expected = if results[0].is_ok() { value } else { fill };
        assert!(
            destination
                .as_slice()
                .iter()
                .all(|&element| element == expected)
        );
        results
    }

    let pencils = permuted_2d_pair(topology);
    let uniform = ExtraShape::new(vec![1; 70]).unwrap();
    assert_eq!(
        execute(&pencils, [&uniform, &uniform], 7_u64, 0),
        [Ok(()), Ok(())]
    );
    if topology.communicator().size() == 1 {
        return;
    }
    let rank_zero = topology.communicator().rank() == 0;
    let mismatch = [
        Err(AllToAllvTransposeError::CollectiveDescriptorMismatch),
        Err(AllToAllvTransposeError::CollectiveDescriptorMismatch),
    ];

    let mut early = vec![1; 70];
    if rank_zero {
        early[0] = 2;
    }
    let early = ExtraShape::new(early).unwrap();
    assert_eq!(execute(&pencils, [&early, &uniform], 7_u64, 0), mismatch);

    // `u64` and `i64` names have one length, so only the last chunk differs.
    let results = if rank_zero {
        execute(&pencils, [&uniform, &uniform], 7_i64, 0)
    } else {
        execute(&pencils, [&uniform, &uniform], 7_u64, 0)
    };
    assert_eq!(results, mismatch);
}

thread_local! {
    /// A nested transpose for the next `ReentrantScalar` datatype lookup.
    static NESTED_TRANSPOSE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// A `u64` whose MPI datatype lookup first runs a pending nested transpose,
/// as a caller's `Equivalence` implementation may before MPI is entered.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct ReentrantScalar(u64);

// SAFETY: `repr(transparent)` gives `u64`'s layout, whose datatype is returned.
unsafe impl Equivalence for ReentrantScalar {
    type Out = <u64 as Equivalence>::Out;

    fn equivalent_datatype() -> Self::Out {
        if let Some(nested) = NESTED_TRANSPOSE.with(|slot| slot.borrow_mut().take()) {
            nested();
        }
        u64::equivalent_datatype()
    }
}

/// A transpose nested in the outer call's datatype lookup may use the same
/// plan: the outer call holds its counts without locking the plan.
fn run_reentrant_datatype_lookup(topology: &Arc<MpiTopology<1>>) {
    let [source_pencil, destination_pencil] = permuted_2d_pair(topology);
    let extra = ExtraShape::new([2]).unwrap();
    let plan = Rc::new(
        AllToAllvTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
            .unwrap(),
    );
    let nested_done = Rc::new(Cell::new(false));
    {
        let (plan, extra, done) = (Rc::clone(&plan), extra.clone(), Rc::clone(&nested_done));
        let (source_pencil, destination_pencil) =
            (Arc::clone(&source_pencil), Arc::clone(&destination_pencil));
        NESTED_TRANSPOSE.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let source = PencilArray::from_elem(source_pencil, extra.clone(), 5_u64).unwrap();
                let mut destination =
                    PencilArray::from_elem(destination_pencil, extra.clone(), 0_u64).unwrap();
                let mut workspace = workspace_for(&*plan, &extra, 0_u64);
                plan.execute_views(source.view(), destination.view_mut(), &mut workspace)
                    .unwrap();
                assert!(destination.as_slice().iter().all(|&value| value == 5));
                done.set(true);
            }))
        });
    }
    let source = PencilArray::from_elem(source_pencil, extra.clone(), ReentrantScalar(9)).unwrap();
    let mut destination =
        PencilArray::from_elem(destination_pencil, extra.clone(), ReentrantScalar(0)).unwrap();
    let mut workspace = workspace_for(&*plan, &extra, ReentrantScalar(0));
    plan.execute_views(source.view(), destination.view_mut(), &mut workspace)
        .unwrap();
    assert!(nested_done.get());
    assert!(
        destination
            .as_slice()
            .iter()
            .all(|&value| value == ReentrantScalar(9))
    );
}

fn run_cross_api_and_constructor_failures(
    topology_1d: &Arc<MpiTopology<1>>,
    topology_2d: &Arc<MpiTopology<2>>,
) {
    let rank = usize::try_from(topology_1d.rank()).unwrap();
    let size = topology_1d.size();
    let [source_pencil, destination_pencil] = permuted_2d_pair(topology_1d);
    let extra = ExtraShape::new([2, 3]).unwrap();
    let source = fill_2d(
        Arc::clone(&source_pencil),
        extra.clone(),
        0_u64,
        value_2d_u64,
    );

    // An unchanged decomposition is never silently routed to the local API.
    let same_dist = source_pencil
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();
    assert!(matches!(
        AllToAllvTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&same_dist)),
        Err(AllToAllvTransposeError::UnsupportedDecompositionChange)
    ));

    // Rank-0 unchanged-decomp constructor mismatch, 3D dest mismatch, and const-N mismatch.
    let one_rank_same = if rank == 0 {
        AllToAllvTransposePlan::new(Arc::clone(&source_pencil), same_dist)
    } else {
        AllToAllvTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
    };
    assert!(one_rank_same.is_err());

    let source_3d = Pencil::<3, 2>::new(Arc::clone(topology_2d), [5, 2, 7], [2, 0]).unwrap();
    let dst_3d = source_3d
        .with_decomposition(if rank == 0 { [1, 0] } else { [2, 1] })
        .unwrap();
    assert_eq!(
        AllToAllvTransposePlan::new(source_3d, dst_3d).is_ok(),
        size == 1
    );

    if rank == 0 {
        let s3 = Pencil::<3, 1>::new(Arc::clone(topology_1d), [7, 9, 5], [0]).unwrap();
        let d3 = s3.with_decomposition([1]).unwrap();
        assert_eq!(AllToAllvTransposePlan::new(s3, d3).is_ok(), size == 1);
    } else {
        assert!(
            AllToAllvTransposePlan::new(
                Arc::clone(&source_pencil),
                Arc::clone(&destination_pencil),
            )
            .is_err()
        );
    }

    // Distinct construction and execution operation codes between AllToAllv and P2P.
    let mixed_new = if rank == 0 {
        PointToPointTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
            .map(|_| ())
    } else {
        AllToAllvTransposePlan::new(Arc::clone(&source_pencil), Arc::clone(&destination_pencil))
            .map(|_| ())
    };
    assert_eq!(mixed_new.is_ok(), size == 1);

    let (all_plan, p2p_plan, _) = both_plans(&source_pencil, &destination_pencil, &extra);
    let mut mixed_dst =
        PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), 706_u64).unwrap();
    let mixed_before = mixed_dst.as_slice().to_vec();
    let mut mixed_ws = workspace_for(&p2p_plan, &extra, 0_u64);
    let res = if rank == 0 {
        p2p_plan.execute_views(source.view(), mixed_dst.view_mut(), &mut mixed_ws)
    } else {
        all_plan.execute_views(source.view(), mixed_dst.view_mut(), &mut mixed_ws)
    };
    assert_eq!(res.is_ok(), size == 1);
    if size > 1 {
        assert_eq!(mixed_dst.as_slice(), mixed_before.as_slice());
    }

    // P2P views vs AllToAllv in-place.
    if rank == 0 {
        let mut dst =
            PencilArray::from_elem(Arc::clone(&destination_pencil), extra.clone(), 707_u64)
                .unwrap();
        let before = dst.as_slice().to_vec();
        let mut ws = workspace_for(&p2p_plan, &extra, 0_u64);
        let res = p2p_plan.execute_views(source.view(), dst.view_mut(), &mut ws);
        assert_eq!(res.is_ok(), size == 1);
        if size > 1 {
            assert_eq!(dst.as_slice(), before.as_slice());
        }
    } else {
        let mut arr = many_from_source(
            Arc::clone(&source_pencil),
            Arc::clone(&destination_pencil),
            extra.clone(),
            &source,
            707_u64,
        );
        let before = arr.active_view().unwrap().as_slice().to_vec();
        let mut ws = workspace_for(&all_plan, &extra, 0_u64);
        assert!(all_plan.execute_in_place(&mut arr, &mut ws).is_err());
        assert_eq!(arr.active_view().unwrap().as_slice(), before.as_slice());
    }

    // Metadata-only CountOverflow and zero-extra views/in-place for both plans.
    let giant_x = (i32::MAX as usize + 1).checked_mul(size).unwrap();
    let giant_src = Pencil::<2, 1>::new(Arc::clone(topology_1d), [giant_x, size], [0]).unwrap();
    let giant_dst = giant_src.with_decomposition([1]).unwrap();
    let zero_extra = ExtraShape::new([2, 0]).unwrap();
    fn check_giant<P: TransposePlanExt<2, 1>>(
        src: &Arc<Pencil<2, 1>>,
        dst: &Arc<Pencil<2, 1>>,
        zero_extra: &ExtraShape,
    ) {
        let plan = P::new_plan(Arc::clone(src), Arc::clone(dst)).unwrap();
        assert!(matches!(
            plan.requirements(&ExtraShape::scalar()),
            Err(AllToAllvTransposeError::CountOverflow)
        ));
        check_zero_extra_plan::<_, u8>(&plan, src, dst, zero_extra);
    }
    check_giant::<AllToAllvTransposePlan<2, 1>>(&giant_src, &giant_dst, &zero_extra);
    check_giant::<PointToPointTransposePlan<2, 1>>(&giant_src, &giant_dst, &zero_extra);

    assert!(Pencil::<2, 1>::new(Arc::clone(topology_1d), [usize::MAX, 2], [0]).is_err());
    assert!(ExtraShape::new([usize::MAX, 2]).is_err());

    // Exercise ExchangeCounts cache transitions on a single plan:
    // miss(2) -> hit(2) -> miss(3)+err -> hit(3)+err -> miss(2) -> hit(2).
    for extra_count in [2usize, 2, 3, 3, 2, 2] {
        let ex = ExtraShape::new([extra_count, 1]).unwrap();
        let src = fill_2d(Arc::clone(&source_pencil), ex.clone(), 0_u64, value_2d_u64);
        let mut dst =
            PencilArray::from_elem(Arc::clone(&destination_pencil), ex.clone(), 0_u64).unwrap();
        let mut ws = workspace_for(&all_plan, &ex, 0_u64);
        all_plan
            .execute_views(src.view(), dst.view_mut(), &mut ws)
            .unwrap();
        check_2d(&dst, [extra_count, 1], value_2d_u64);
        if extra_count == 3 {
            let mut short_ws = AllToAllvTransposeWorkspace::from_vecs(Vec::new(), Vec::new());
            assert!(matches!(
                all_plan
                    .execute_views(src.view(), dst.view_mut(), &mut short_ws)
                    .unwrap_err(),
                AllToAllvTransposeError::WorkspaceTooSmall { .. }
            ));
        }
    }
}

/// Plans stay usable inside `catch_unwind` closures.
#[test]
fn transpose_plans_are_unwind_safe() {
    fn unwind_safe<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
    unwind_safe::<AllToAllvTransposePlan<2, 1>>();
    unwind_safe::<PointToPointTransposePlan<2, 1>>();
}

#[test]
fn alltoallv_transpose_integration() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert!(matches!(size, 1 | 2 | 4 | 6));
    let rank = usize::try_from(world.rank()).unwrap();

    let topology_1d = MpiTopology::<1>::new(&world, [size]).unwrap();
    let grid_2d = match size {
        6 => [2, 3],
        4 => [2, 2],
        2 => [2, 1],
        _ => [1, 1],
    };
    // Reversed communicator ensures Cartesian coordinates, not world ranks, are used.
    let reversed_world = (size == 6).then(|| {
        world
            .split_by_color_with_key(
                mpi::topology::Color::with_value(0),
                i32::try_from(size - 1 - rank).unwrap(),
            )
            .expect("all ranks join the reversed communicator")
    });
    let topology_2d = match reversed_world.as_ref() {
        Some(comm) => MpiTopology::<2>::new(comm, grid_2d).unwrap(),
        None => MpiTopology::<2>::new(&world, grid_2d).unwrap(),
    };

    run_2d_success(&topology_1d, value_2d_u64, 0_u64);
    run_2d_success(&topology_1d, value_2d_f64, 0.0_f64);
    run_2d_empty_success(&topology_1d);
    run_views_preflight_failures::<PointToPointTransposePlan<2, 1>>(&topology_1d, [7, 9]);
    run_views_preflight_failures::<AllToAllvTransposePlan<2, 1>>(&topology_1d, [3, 5]);
    run_in_place_preflight_failures::<PointToPointTransposePlan<2, 1>>(&topology_1d);
    run_in_place_preflight_failures::<AllToAllvTransposePlan<2, 1>>(&topology_1d);
    run_point_to_point_large_payload(&topology_1d);
    run_3d_success(&topology_2d, [2, 0], [2, 1], value_3d, 0_u64, true);
    run_3d_success(&topology_2d, [0, 2], [1, 2], value_3d, 0_u64, true);
    run_3d_success(&topology_2d, [2, 0], [2, 1], value_3d_f64, 0.0_f64, false);
    run_3d_success(&topology_2d, [0, 2], [1, 2], value_3d_f64, 0.0_f64, false);
    run_3d_tail_check(&topology_2d);
    #[cfg(target_pointer_width = "64")]
    run_metadata_only_count_limits(&topology_1d);
    run_steady_state_allocations(&topology_1d);
    run_registry_validation_allocations(&topology_1d);
    run_chunked_descriptor_agreement(&topology_1d);
    run_reentrant_datatype_lookup(&topology_1d);
    run_cross_api_and_constructor_failures(&topology_1d, &topology_2d);
    world.barrier();
}
