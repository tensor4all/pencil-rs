#[path = "support/grid_2d_3d.rs"]
mod grid_2d_3d;

use std::{
    cell::{Cell, RefCell},
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
    sync::Arc,
};

use grid_2d_3d::{check_view_2d, check_view_3d, fill_2d, value_2d_u64, value_3d};
use mpi::traits::*;
use pencil_array::{
    AllToAllvTransposePlan, ArrayError, AxisPermutation, ExtraShape, GeometryError,
    LocalTransposeError, LocalTransposePlan, ManyPencilArray, MpiTopology, Pencil, PencilArray,
    PencilArrayView, TransposeWorkspace,
};

#[derive(Debug)]
struct PanicClone {
    value: usize,
    remaining: Rc<Cell<usize>>,
}

impl Clone for PanicClone {
    fn clone(&self) -> Self {
        let remaining = self.remaining.get();
        assert!(remaining > 0, "injected clone panic");
        self.remaining.set(remaining - 1);
        Self {
            value: self.value,
            remaining: Rc::clone(&self.remaining),
        }
    }
}

#[derive(Debug)]
struct PanicCloneFrom {
    value: usize,
    panic: Rc<Cell<bool>>,
}

impl Clone for PanicCloneFrom {
    fn clone(&self) -> Self {
        Self {
            value: self.value,
            panic: Rc::clone(&self.panic),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.value = source.value;
        if self.panic.get() {
            panic!("injected clone_from panic");
        }
    }
}

#[derive(Debug)]
struct PanicDrop {
    value: usize,
    panic_on_drop: Rc<Cell<bool>>,
}

impl Clone for PanicDrop {
    fn clone(&self) -> Self {
        Self {
            value: self.value,
            panic_on_drop: Rc::clone(&self.panic_on_drop),
        }
    }
}

impl Drop for PanicDrop {
    fn drop(&mut self) {
        if self.panic_on_drop.replace(false) {
            panic!("injected drop panic");
        }
    }
}

thread_local! {
    static CLONE_FROM_TRACE: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

/// Element whose `clone_from` records `(source value, destination value)` in call order.
#[derive(Debug)]
struct Traced(usize);

impl Clone for Traced {
    fn clone(&self) -> Self {
        Self(self.0)
    }

    fn clone_from(&mut self, source: &Self) {
        CLONE_FROM_TRACE.with(|trace| trace.borrow_mut().push((source.0, self.0)));
        self.0 = source.0;
    }
}

/// The cells of `[r0, r0 + dr) x [c0, c0 + dc)` in `Oblivious.obliviousVisit` order: the longer
/// side (rows on a tie) is halved until both sides are at most 16, then cells go row by row.
fn oblivious_visit(r0: usize, dr: usize, c0: usize, dc: usize, cells: &mut Vec<(usize, usize)>) {
    if dr <= 16 && dc <= 16 {
        cells.extend((r0..r0 + dr).flat_map(|r| (c0..c0 + dc).map(move |c| (r, c))));
    } else if dr >= dc {
        oblivious_visit(r0, dr / 2, c0, dc, cells);
        oblivious_visit(r0 + dr / 2, dr - dr / 2, c0, dc, cells);
    } else {
        oblivious_visit(r0, dr, c0, dc / 2, cells);
        oblivious_visit(r0, dr, c0 + dc / 2, dc - dc / 2, cells);
    }
}

/// Checks that `execute_views` of a local `rows x cols` transpose clones its elements in
/// `obliviousVisit` order, each cell `(r, c)` from source offset `r + c * rows` into destination
/// offset `r * cols + c` (`strided2dOffsets`).
fn check_clone_from_order(
    topology: &Arc<MpiTopology<1>>,
    world_size: usize,
    [rows, cols]: [usize; 2],
    failures: &mut Vec<String>,
) {
    let source = Pencil::<2, 1>::new(Arc::clone(topology), [rows * world_size, cols], [0]).unwrap();
    let destination = source
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();
    let plan = LocalTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();
    let len = rows * cols;
    let input = PencilArray::from_vec(source, ExtraShape::scalar(), (0..len).map(Traced).collect())
        .unwrap();
    let mut output = PencilArray::from_vec(
        destination,
        ExtraShape::scalar(),
        (0..len).map(|d| Traced(len + d)).collect(),
    )
    .unwrap();
    CLONE_FROM_TRACE.with(|trace| trace.borrow_mut().clear());
    let run = catch_unwind(AssertUnwindSafe(|| {
        plan.execute_views(input.view(), output.view_mut()).unwrap();
    }));
    let recorded = CLONE_FROM_TRACE.with(|trace| trace.take());
    let mut cells = Vec::new();
    oblivious_visit(0, rows, 0, cols, &mut cells);
    let expected: Vec<(usize, usize)> = cells
        .iter()
        .map(|&(r, c)| (r + c * rows, len + r * cols + c))
        .collect();
    if run.is_err() || recorded != expected {
        let first = recorded.iter().zip(&expected).position(|(a, b)| a != b);
        failures.push(format!(
            "views clone_from order {rows}x{cols}: first difference at {first:?} of {}",
            expected.len()
        ));
    }
}

fn assert_active_layout<T, const N: usize, const M: usize>(
    array: &ManyPencilArray<T, N, M>,
    pencil: &Pencil<N, M>,
) {
    assert!(array.active_pencil().unwrap().same_layout(pencil));
}

fn assert_values_2d(view: &PencilArrayView<'_, u64, 2, 1>, expected: &Pencil<2, 1>) {
    check_view_2d(view, expected, [2, 3], value_2d_u64);
}

fn assert_values_3d(view: &PencilArrayView<'_, u64, 3, 2>, expected: &Pencil<3, 2>) {
    check_view_3d(view, expected, value_3d);
}

fn assert_many_values_3d(array: &ManyPencilArray<u64, 3, 2>, pencil: &Pencil<3, 2>) {
    assert_active_layout(array, pencil);
    assert_values_3d(&array.active_view().unwrap(), pencil);
}

fn many_2d<T>(
    source: &Arc<Pencil<2, 1>>,
    destination: &Arc<Pencil<2, 1>>,
    active: usize,
    extra: &ExtraShape,
    storage: Vec<T>,
) -> ManyPencilArray<T, 2, 1> {
    ManyPencilArray::from_vec(
        vec![Arc::clone(source), Arc::clone(destination)],
        active,
        extra.clone(),
        storage,
    )
    .unwrap()
}

fn values<T>(items: &[T], value: impl Fn(&T) -> usize) -> Vec<usize> {
    items.iter().map(value).collect()
}

/// Storage offset of the local logical index `logical` in `pencil`'s memory order.
fn memory_offset<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    logical: [usize; N],
) -> usize {
    let shape = pencil.local_shape_memory();
    let axes = pencil.permutation().axes();
    (0..N)
        .rev()
        .fold(0, |offset, p| offset * shape[p] + logical[axes[p].index()])
}

/// Checks `execute_views` and `execute_in_place` against a coordinate reference for every pair
/// of permutations of `shape`: runs of a contiguous leading axis, tiles with and without the
/// explicit stack (sides above and below 16), the plain copy of equal layouts, and two extra
/// blocks. Each entry runs on its own, so a broken kernel is reported once per entry it breaks.
fn check_fused_copy_reference<const N: usize>(
    topology: &Arc<MpiTopology<1>>,
    shape: [usize; N],
    perms: &[[usize; N]],
    failures: &mut Vec<String>,
) {
    let extra = ExtraShape::new([2]).unwrap();
    for &src_axes in perms {
        for &dst_axes in perms {
            let base = Pencil::<N, 1>::new(Arc::clone(topology), shape, [0]).unwrap();
            let source = base
                .with_permutation(AxisPermutation::new(src_axes).unwrap())
                .unwrap();
            let destination = base
                .with_permutation(AxisPermutation::new(dst_axes).unwrap())
                .unwrap();
            let local_len = source.local_len();
            let logical_shape = source.local_shape_logical();
            let values: Vec<u64> = (0..2 * local_len as u64).map(|v| v * 7 + 3).collect();
            let mut expected = vec![0_u64; 2 * local_len];
            for block in 0..2 {
                for linear in 0..local_len {
                    let mut rest = linear;
                    let logical: [usize; N] = std::array::from_fn(|a| {
                        let index = rest % logical_shape[a];
                        rest /= logical_shape[a];
                        index
                    });
                    expected[block * local_len + memory_offset(&destination, logical)] =
                        values[block * local_len + memory_offset(&source, logical)];
                }
            }
            let plan =
                LocalTransposePlan::new(Arc::clone(&source), Arc::clone(&destination)).unwrap();
            let views = catch_unwind(AssertUnwindSafe(|| {
                let input =
                    PencilArray::from_vec(Arc::clone(&source), extra.clone(), values.clone())
                        .unwrap();
                let mut output =
                    PencilArray::from_elem(Arc::clone(&destination), extra.clone(), 0_u64).unwrap();
                plan.execute_views(input.view(), output.view_mut()).unwrap();
                output.as_slice().to_vec()
            }));
            let in_place = catch_unwind(AssertUnwindSafe(|| {
                let registry = if src_axes == dst_axes {
                    vec![Arc::clone(&source)]
                } else {
                    vec![Arc::clone(&source), Arc::clone(&destination)]
                };
                let mut many =
                    ManyPencilArray::from_vec(registry, 0, extra.clone(), values.clone()).unwrap();
                let mut scratch = Vec::with_capacity(2 * local_len);
                plan.execute_in_place(&mut many, &mut scratch).unwrap();
                many.active_view().unwrap().as_slice().to_vec()
            }));
            for (entry, result) in [("views", views), ("in place", in_place)] {
                let failure = match result {
                    Ok(actual) if actual == expected => continue,
                    Ok(_) => "wrong values".to_string(),
                    Err(payload) => payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default(),
                };
                failures.push(format!("{entry} {src_axes:?} -> {dst_axes:?}: {failure}"));
            }
        }
    }
}

#[test]
fn local_transpose_covers_layouts_shapes_validation_and_panics() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let world_size = usize::try_from(world.size()).unwrap();
    assert!(matches!(world_size, 1 | 4));
    let rank = world.rank();
    let grid_2d = if world_size == 1 { [1, 1] } else { [2, 2] };

    // All MPI/topology construction is unconditional. The local operation is
    // tested below on only one rank as well.
    let topology_1d = MpiTopology::<1>::new(&world, [world_size]).unwrap();
    // Keep every topology constructor in the same order on every rank.
    let topology_1d_other = MpiTopology::<1>::new(&world, [world_size]).unwrap();
    let topology_2d = MpiTopology::<2>::new(&world, grid_2d).unwrap();

    let perms_3d = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    // Kernel panics are collected per entry and reported by the assertion below.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut failures = Vec::new();
    let f = &mut failures;
    check_fused_copy_reference(&topology_1d, [33 * world_size, 35, 3], &perms_3d, f);
    check_fused_copy_reference(&topology_1d, [17 * world_size, 16, 2], &perms_3d, f);
    check_fused_copy_reference(&topology_1d, [5 * world_size, 7, 3], &perms_3d, f);
    check_fused_copy_reference(&topology_1d, [1000 * world_size, 3], &[[0, 1], [1, 0]], f);
    check_fused_copy_reference(
        &topology_1d,
        [3 * world_size, 4, 5, 2],
        &[[0, 1, 2, 3], [2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 1, 0]],
        f,
    );
    // Split ties, row and column splits, odd halves and the narrow single-leaf tile.
    for shape in [[32, 32], [24, 40], [35, 33], [40, 16]] {
        check_clone_from_order(&topology_1d, world_size, shape, f);
    }
    std::panic::set_hook(hook);
    let failed = |entry: &str| failures.iter().filter(|f| f.starts_with(entry)).count();
    assert!(
        failures.is_empty(),
        "fused copy differs from the reference: views {} in place {}: {failures:?}",
        failed("views "),
        failed("in place "),
    );

    let source_2d =
        Pencil::<2, 1>::new(Arc::clone(&topology_1d), [8 * world_size, 5], [0]).unwrap();
    let destination_2d = source_2d
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();
    let incompatible_2d = source_2d.with_decomposition([1]).unwrap();

    let source_3d = Pencil::<3, 2>::new(
        Arc::clone(&topology_2d),
        [4 * grid_2d[0], 6 * grid_2d[1], 5],
        [0, 1],
    )
    .unwrap();
    let destination_3d = source_3d
        .with_permutation(AxisPermutation::new([2, 0, 1]).unwrap())
        .unwrap();
    let redistributed_3d = source_3d.with_decomposition([1, 2]).unwrap();

    let empty_source_pencil =
        Pencil::<2, 2>::new(Arc::clone(&topology_2d), [1, 4 * grid_2d[1]], [0, 1]).unwrap();
    let empty_destination_pencil = empty_source_pencil
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();

    let extra = ExtraShape::new([2, 3]).unwrap();
    let source = fill_2d(Arc::clone(&source_2d), extra.clone(), 0_u64, value_2d_u64);
    let source_before = source.as_slice().to_vec();

    let plan_2d =
        LocalTransposePlan::new(Arc::clone(&source_2d), Arc::clone(&destination_2d)).unwrap();
    let mut destination =
        PencilArray::from_elem(Arc::clone(&destination_2d), extra.clone(), 0_u64).unwrap();
    plan_2d
        .execute_views(source.view(), destination.view_mut())
        .unwrap();
    assert_eq!(source.as_slice(), source_before.as_slice());
    assert_values_2d(&destination.view(), &source_2d);

    let same_layout_plan =
        LocalTransposePlan::new(Arc::clone(&source_2d), Arc::clone(&source_2d)).unwrap();
    let mut copied = PencilArray::from_elem(Arc::clone(&source_2d), extra.clone(), 0_u64).unwrap();
    same_layout_plan
        .execute_views(source.view(), copied.view_mut())
        .unwrap();
    assert_eq!(copied.as_slice(), source_before.as_slice());

    let backward_plan =
        LocalTransposePlan::new(Arc::clone(&destination_2d), Arc::clone(&source_2d)).unwrap();
    let mut roundtrip =
        PencilArray::from_elem(Arc::clone(&source_2d), extra.clone(), 0_u64).unwrap();
    backward_plan
        .execute_views(destination.view(), roundtrip.view_mut())
        .unwrap();
    assert_eq!(roundtrip.as_slice(), source_before.as_slice());

    let required_2d = source_2d.local_len() * extra.element_count();
    let mut in_place_2d = many_2d(
        &source_2d,
        &destination_2d,
        0,
        &extra,
        source_before.clone(),
    );
    let mut scratch_2d = Vec::with_capacity(required_2d);
    let scratch_2d_ptr = scratch_2d.as_ptr();
    let scratch_2d_capacity = scratch_2d.capacity();
    plan_2d
        .execute_in_place(&mut in_place_2d, &mut scratch_2d)
        .unwrap();
    assert_eq!(scratch_2d.as_ptr(), scratch_2d_ptr);
    assert_eq!(scratch_2d.capacity(), scratch_2d_capacity);
    assert_eq!(scratch_2d.as_slice(), source_before.as_slice());
    assert_active_layout(&in_place_2d, &destination_2d);
    assert_values_2d(&in_place_2d.active_view().unwrap(), &source_2d);
    let mut backward_scratch_2d = Vec::with_capacity(required_2d);
    backward_plan
        .execute_in_place(&mut in_place_2d, &mut backward_scratch_2d)
        .unwrap();
    assert_active_layout(&in_place_2d, &source_2d);
    assert_eq!(
        in_place_2d.active_view().unwrap().as_slice(),
        source_before.as_slice()
    );

    let mut same_layout_array = ManyPencilArray::from_vec(
        vec![Arc::clone(&source_2d)],
        0,
        extra.clone(),
        source_before.clone(),
    )
    .unwrap();
    let mut same_layout_scratch = Vec::with_capacity(required_2d);
    same_layout_plan
        .execute_in_place(&mut same_layout_array, &mut same_layout_scratch)
        .unwrap();
    assert_active_layout(&same_layout_array, &source_2d);
    assert_eq!(
        same_layout_array.active_view().unwrap().as_slice(),
        source_before.as_slice()
    );

    assert!(matches!(
        LocalTransposePlan::new(Arc::clone(&source_2d), incompatible_2d),
        Err(LocalTransposeError::IncompatibleDistribution),
    ));
    let other_topology_pencil =
        Pencil::<2, 1>::new(Arc::clone(&topology_1d_other), [8 * world_size, 5], [0]).unwrap();
    assert!(matches!(
        LocalTransposePlan::new(Arc::clone(&source_2d), other_topology_pencil),
        Err(LocalTransposeError::IncompatibleDistribution),
    ));
    let different_shape = source_2d.with_global_shape([8 * world_size, 6]).unwrap();
    assert!(matches!(
        LocalTransposePlan::new(Arc::clone(&source_2d), different_shape),
        Err(LocalTransposeError::IncompatibleDistribution),
    ));

    let check_views_err = |src: &PencilArray<u64, 2, 1>,
                           dst_pencil: &Arc<Pencil<2, 1>>,
                           dst_extra: ExtraShape,
                           fill: u64,
                           expect: fn(&LocalTransposeError) -> bool| {
        let mut dst = PencilArray::from_elem(Arc::clone(dst_pencil), dst_extra, fill).unwrap();
        let before = dst.as_slice().to_vec();
        assert!(expect(
            &plan_2d
                .execute_views(src.view(), dst.view_mut())
                .unwrap_err()
        ));
        assert_eq!(dst.as_slice(), before.as_slice());
    };
    let wrong_source =
        PencilArray::from_elem(Arc::clone(&destination_2d), extra.clone(), 11_u64).unwrap();
    check_views_err(&wrong_source, &destination_2d, extra.clone(), 17, |e| {
        matches!(e, LocalTransposeError::SourceLayoutMismatch)
    });
    check_views_err(&source, &source_2d, extra.clone(), 23, |e| {
        matches!(e, LocalTransposeError::DestinationLayoutMismatch)
    });
    check_views_err(
        &source,
        &destination_2d,
        ExtraShape::new([6]).unwrap(),
        29,
        |e| matches!(e, LocalTransposeError::ExtraShapeMismatch),
    );
    assert_eq!(source.as_slice(), source_before.as_slice());

    // Zero-extra views and in-place for normal and huge pencils.
    let check_zero_extra = |src_p: &Arc<Pencil<2, 1>>,
                            dst_p: &Arc<Pencil<2, 1>>,
                            zero_ex: &ExtraShape,
                            push_scratch: bool| {
        let z_plan = LocalTransposePlan::new(Arc::clone(src_p), Arc::clone(dst_p)).unwrap();
        let z_src =
            PencilArray::<u8, 2, 1>::from_vec(Arc::clone(src_p), zero_ex.clone(), Vec::new())
                .unwrap();
        let mut z_dst =
            PencilArray::<u8, 2, 1>::from_vec(Arc::clone(dst_p), zero_ex.clone(), Vec::new())
                .unwrap();
        z_plan
            .execute_views(z_src.view(), z_dst.view_mut())
            .unwrap();
        assert!(z_src.is_empty() && z_dst.is_empty());

        let mut z_many = ManyPencilArray::from_vec(
            vec![Arc::clone(src_p), Arc::clone(dst_p)],
            0,
            zero_ex.clone(),
            Vec::<u8>::new(),
        )
        .unwrap();
        let mut z_scratch = if push_scratch { vec![99] } else { Vec::new() };
        let (ptr, cap) = (z_scratch.as_ptr(), z_scratch.capacity());
        z_plan
            .execute_in_place(&mut z_many, &mut z_scratch)
            .unwrap();
        assert_active_layout(&z_many, dst_p);
        assert!(z_many.active_view().unwrap().is_empty());
        assert!(z_scratch.is_empty());
        assert_eq!((z_scratch.as_ptr(), z_scratch.capacity()), (ptr, cap));
    };

    check_zero_extra(
        &source_2d,
        &destination_2d,
        &ExtraShape::new([2, 0]).unwrap(),
        true,
    );

    let huge_pencil = Pencil::<2, 1>::new(Arc::clone(&topology_1d), [usize::MAX, 1], [0]).unwrap();
    let huge_destination_pencil = huge_pencil
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();
    let overflowing_extra = ExtraShape::new([5]).unwrap();
    assert!(matches!(
        PencilArray::<u8, 2, 1>::from_vec(
            Arc::clone(&huge_pencil),
            overflowing_extra.clone(),
            Vec::new(),
        ),
        Err(ArrayError::Geometry(GeometryError::SizeOverflow)),
    ));
    assert!(matches!(
        ManyPencilArray::<u8, 2, 1>::from_vec(
            vec![
                Arc::clone(&huge_pencil),
                Arc::clone(&huge_destination_pencil),
            ],
            0,
            overflowing_extra,
            Vec::new(),
        ),
        Err(ArrayError::Geometry(GeometryError::SizeOverflow)),
    ));
    check_zero_extra(
        &huge_pencil,
        &huge_destination_pencil,
        &ExtraShape::new([5, 0]).unwrap(),
        false,
    );

    let mut source_3d_array =
        PencilArray::from_elem(Arc::clone(&source_3d), ExtraShape::scalar(), 0_u64).unwrap();
    let shape_3d = source_3d.local_shape_logical();
    let r3 = source_3d.local_ranges();
    for x in 0..shape_3d[0] {
        for y in 0..shape_3d[1] {
            for z in 0..shape_3d[2] {
                *source_3d_array.get_local_mut(&[], [x, y, z]).unwrap() =
                    value_3d([r3[0].start + x, r3[1].start + y, r3[2].start + z]);
            }
        }
    }
    let source_3d_before = source_3d_array.as_slice().to_vec();
    let mut destination_3d_array =
        PencilArray::from_elem(Arc::clone(&destination_3d), ExtraShape::scalar(), 0_u64).unwrap();
    let plan_3d =
        LocalTransposePlan::new(Arc::clone(&source_3d), Arc::clone(&destination_3d)).unwrap();

    // The initialized-prefix adapter keeps its Vec length and tail intact,
    // then the same workspace remains usable by Alltoallv.
    let alltoallv_redistributed_3d = source_3d.with_decomposition([0, 2]).unwrap();
    let redistributed_3d_transposed = alltoallv_redistributed_3d
        .with_permutation(AxisPermutation::new([2, 0, 1]).unwrap())
        .unwrap();
    let alltoallv_after_local = AllToAllvTransposePlan::new(
        Arc::clone(&destination_3d),
        Arc::clone(&redistributed_3d_transposed),
    )
    .unwrap();
    let alltoallv_requirements = alltoallv_after_local
        .workspace_requirements(&ExtraShape::scalar())
        .unwrap();
    let required_local = source_3d.local_len();
    assert!(required_local > 0);
    let shared_send_len = required_local.max(alltoallv_requirements.send_len);
    let tail = [0xfeed_u64, 0xcafe_u64, 0xbeef_u64];
    let mut shared_send = vec![0xabad_u64; shared_send_len];
    shared_send.extend_from_slice(&tail);
    let mut shared_workspace =
        TransposeWorkspace::from_vecs(shared_send, vec![0_u64; alltoallv_requirements.receive_len]);
    let mut shared_storage = source_3d_before.clone();
    shared_storage.resize(
        source_3d
            .local_len()
            .max(redistributed_3d_transposed.local_len()),
        0_u64,
    );
    let mut shared_many = ManyPencilArray::from_vec(
        vec![
            Arc::clone(&source_3d),
            Arc::clone(&destination_3d),
            Arc::clone(&redistributed_3d_transposed),
        ],
        0,
        ExtraShape::scalar(),
        shared_storage,
    )
    .unwrap();
    plan_3d
        .execute_in_place_with_transpose_workspace(&mut shared_many, &mut shared_workspace)
        .unwrap();
    assert_eq!(shared_workspace.send_len(), shared_send_len + tail.len());
    assert_eq!(
        shared_workspace.receive_len(),
        alltoallv_requirements.receive_len
    );
    assert_many_values_3d(&shared_many, destination_3d.as_ref());
    alltoallv_after_local
        .execute_in_place(&mut shared_many, &mut shared_workspace)
        .unwrap();
    assert_many_values_3d(&shared_many, redistributed_3d_transposed.as_ref());

    // Initialized length, not spare capacity, controls the adapter's check.
    let mut short_many = ManyPencilArray::from_vec(
        vec![Arc::clone(&source_3d), Arc::clone(&destination_3d)],
        0,
        ExtraShape::scalar(),
        source_3d_before.clone(),
    )
    .unwrap();
    let mut short_send = Vec::with_capacity(required_local);
    short_send.resize(required_local - 1, 0_u64);
    let mut short_workspace = TransposeWorkspace::from_vecs(short_send, Vec::new());
    let short_before = short_many.active_view().unwrap().as_slice().to_vec();
    assert!(matches!(
        plan_3d.execute_in_place_with_transpose_workspace(&mut short_many, &mut short_workspace),
        Err(LocalTransposeError::ScratchTooSmall { required, actual })
            if required == required_local && actual == required_local - 1
    ));
    assert_eq!(short_many.active_view().unwrap().as_slice(), short_before);
    assert_eq!(short_workspace.send_len(), required_local - 1);

    plan_3d
        .execute_views(source_3d_array.view(), destination_3d_array.view_mut())
        .unwrap();
    assert_eq!(source_3d_array.as_slice(), source_3d_before.as_slice());
    assert_values_3d(&destination_3d_array.view(), &source_3d);
    let reverse_plan_3d =
        LocalTransposePlan::new(Arc::clone(&destination_3d), Arc::clone(&source_3d)).unwrap();
    let mut reverse_3d_array =
        PencilArray::from_elem(Arc::clone(&source_3d), ExtraShape::scalar(), 0_u64).unwrap();
    reverse_plan_3d
        .execute_views(destination_3d_array.view(), reverse_3d_array.view_mut())
        .unwrap();
    assert_values_3d(&reverse_3d_array.view(), &source_3d);
    assert_eq!(reverse_3d_array.as_slice(), source_3d_before.as_slice());

    let required_3d = source_3d.local_len();
    let max_required_3d = required_3d.max(redistributed_3d.local_len());
    let suffix_sentinel = 0xfeed_u64;
    let mut in_place_3d_storage = source_3d_before.clone();
    in_place_3d_storage.resize(max_required_3d, suffix_sentinel);
    let mut in_place_3d = ManyPencilArray::from_vec(
        vec![
            Arc::clone(&source_3d),
            Arc::clone(&destination_3d),
            Arc::clone(&redistributed_3d),
        ],
        0,
        ExtraShape::scalar(),
        in_place_3d_storage,
    )
    .unwrap();
    let mut scratch_3d = Vec::with_capacity(required_3d);
    let scratch_3d_ptr = scratch_3d.as_ptr();
    let scratch_3d_capacity = scratch_3d.capacity();
    plan_3d
        .execute_in_place(&mut in_place_3d, &mut scratch_3d)
        .unwrap();
    assert_eq!(scratch_3d.as_ptr(), scratch_3d_ptr);
    assert_eq!(scratch_3d.capacity(), scratch_3d_capacity);
    assert_eq!(scratch_3d.as_slice(), source_3d_before.as_slice());
    assert_active_layout(&in_place_3d, &destination_3d);
    assert_values_3d(&in_place_3d.active_view().unwrap(), &source_3d);
    if redistributed_3d.local_len() > required_3d {
        in_place_3d
            .overwrite_with(redistributed_3d.as_ref(), |mut view| {
                assert!(
                    view.as_slice()[required_3d..]
                        .iter()
                        .all(|&value| value == suffix_sentinel)
                );
                view.as_mut_slice().fill(suffix_sentinel);
                Ok::<_, ()>(())
            })
            .unwrap();
    }

    let empty_source = PencilArray::from_elem(
        Arc::clone(&empty_source_pencil),
        ExtraShape::scalar(),
        31_u8,
    )
    .unwrap();
    let mut empty_destination = PencilArray::from_elem(
        Arc::clone(&empty_destination_pencil),
        ExtraShape::scalar(),
        37_u8,
    )
    .unwrap();
    let empty_plan = LocalTransposePlan::new(
        Arc::clone(&empty_source_pencil),
        Arc::clone(&empty_destination_pencil),
    )
    .unwrap();
    if rank == 0 {
        empty_plan
            .execute_views(empty_source.view(), empty_destination.view_mut())
            .unwrap();
        if world_size == 4 {
            assert!(empty_source.is_empty());
            assert!(empty_destination.is_empty());
        } else {
            assert!(
                empty_destination
                    .as_slice()
                    .iter()
                    .all(|&value| value == 31)
            );
        }
    }

    let mut empty_many = ManyPencilArray::from_elem(
        vec![
            Arc::clone(&empty_source_pencil),
            Arc::clone(&empty_destination_pencil),
        ],
        0,
        ExtraShape::scalar(),
        31_u8,
    )
    .unwrap();
    let mut empty_scratch = Vec::with_capacity(empty_source_pencil.local_len());
    empty_plan
        .execute_in_place(&mut empty_many, &mut empty_scratch)
        .unwrap();
    assert_active_layout(&empty_many, &empty_destination_pencil);
    assert_eq!(
        empty_many.active_view().unwrap().len(),
        empty_destination_pencil.local_len()
    );
    assert_eq!(empty_scratch.len(), empty_destination_pencil.local_len());

    let panic_budget = Rc::new(Cell::new(2));
    let panic_source_values = (0..source_2d.local_len())
        .map(|value| PanicClone {
            value,
            remaining: Rc::clone(&panic_budget),
        })
        .collect();
    let panic_destination_values = (0..destination_2d.local_len())
        .map(|value| PanicClone {
            value,
            remaining: Rc::new(Cell::new(usize::MAX)),
        })
        .collect();
    let panic_source = PencilArray::from_vec(
        Arc::clone(&source_2d),
        ExtraShape::scalar(),
        panic_source_values,
    )
    .unwrap();
    let mut panic_destination = PencilArray::from_vec(
        Arc::clone(&destination_2d),
        ExtraShape::scalar(),
        panic_destination_values,
    )
    .unwrap();
    let panic_source_before = values(panic_source.as_slice(), |item| item.value);
    let panic_plan =
        LocalTransposePlan::new(Arc::clone(&source_2d), Arc::clone(&destination_2d)).unwrap();
    let panic_result = catch_unwind(AssertUnwindSafe(|| {
        panic_plan
            .execute_views(panic_source.view(), panic_destination.view_mut())
            .unwrap();
    }));
    assert!(panic_result.is_err());
    assert_eq!(
        values(panic_source.as_slice(), |item| item.value),
        panic_source_before
    );

    let check_in_place_err =
        |mut arr: ManyPencilArray<u64, 2, 1>,
         mut scratch: Vec<u64>,
         expected_layout: &Pencil<2, 1>,
         pred: &dyn Fn(&LocalTransposeError) -> bool| {
            let before = arr.active_view().unwrap().as_slice().to_vec();
            let scratch_before = scratch.clone();
            let (ptr, cap) = (scratch.as_ptr(), scratch.capacity());
            assert!(pred(
                &plan_2d
                    .execute_in_place(&mut arr, &mut scratch)
                    .unwrap_err()
            ));
            assert_active_layout(&arr, expected_layout);
            assert_eq!(arr.active_view().unwrap().as_slice(), before.as_slice());
            assert_eq!(scratch, scratch_before);
            assert_eq!((scratch.as_ptr(), scratch.capacity()), (ptr, cap));
        };

    let empty_scratch = Vec::<u64>::new();
    let empty_cap = empty_scratch.capacity();
    assert!(empty_cap < required_2d);
    check_in_place_err(
        many_2d(
            &source_2d,
            &destination_2d,
            0,
            &extra,
            source_before.clone(),
        ),
        empty_scratch,
        &source_2d,
        &|e| matches!(e, LocalTransposeError::ScratchTooSmall { required, actual } if *required == required_2d && *actual == empty_cap),
    );

    let mut wrong_scratch = Vec::with_capacity(required_2d);
    wrong_scratch.push(73);
    check_in_place_err(
        many_2d(
            &source_2d,
            &destination_2d,
            1,
            &extra,
            source_before.clone(),
        ),
        wrong_scratch,
        &destination_2d,
        &|e| matches!(e, LocalTransposeError::SourceLayoutMismatch),
    );

    let mut unreg_scratch = Vec::with_capacity(required_2d);
    unreg_scratch.push(74);
    check_in_place_err(
        ManyPencilArray::from_vec(
            vec![Arc::clone(&source_2d)],
            0,
            extra.clone(),
            source_before.clone(),
        )
        .unwrap(),
        unreg_scratch,
        &source_2d,
        &|e| matches!(e, LocalTransposeError::DestinationLayoutMismatch),
    );

    fn check_pre_commit_panic<T: Clone>(
        plan_2d: &LocalTransposePlan<2, 1>,
        source_2d: &Pencil<2, 1>,
        mut arr: ManyPencilArray<T, 2, 1>,
        mut scratch: Vec<T>,
        val_of: fn(&T) -> usize,
        after: impl FnOnce(),
    ) {
        let before = values(arr.active_view().unwrap().as_slice(), val_of);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                plan_2d.execute_in_place(&mut arr, &mut scratch).unwrap();
            }))
            .is_err()
        );
        after();
        assert_active_layout(&arr, source_2d);
        assert_eq!(
            values(arr.active_view().unwrap().as_slice(), val_of),
            before
        );
    }

    let staging_budget = Rc::new(Cell::new(2));
    check_pre_commit_panic(
        &plan_2d,
        &source_2d,
        many_2d(
            &source_2d,
            &destination_2d,
            0,
            &extra,
            (0..required_2d)
                .map(|value| PanicClone {
                    value,
                    remaining: Rc::clone(&staging_budget),
                })
                .collect(),
        ),
        Vec::with_capacity(required_2d),
        |item: &PanicClone| item.value,
        || {},
    );

    let clear_drop_panic = Rc::new(Cell::new(false));
    let mut clear_scratch = Vec::with_capacity(required_2d);
    clear_scratch.push(PanicDrop {
        value: usize::MAX,
        panic_on_drop: Rc::clone(&clear_drop_panic),
    });
    let clear_arr = many_2d(
        &source_2d,
        &destination_2d,
        0,
        &extra,
        (0..required_2d)
            .map(|value| PanicDrop {
                value,
                panic_on_drop: Rc::clone(&clear_drop_panic),
            })
            .collect(),
    );
    clear_drop_panic.set(true);
    check_pre_commit_panic(
        &plan_2d,
        &source_2d,
        clear_arr,
        clear_scratch,
        |item: &PanicDrop| item.value,
        || assert!(!clear_drop_panic.get()),
    );

    let body_drop_panic = Rc::new(Cell::new(false));
    let mut body_drop_array = many_2d(
        &source_2d,
        &destination_2d,
        0,
        &extra,
        (0..required_2d)
            .map(|value| PanicDrop {
                value,
                panic_on_drop: Rc::clone(&body_drop_panic),
            })
            .collect(),
    );
    let mut body_drop_scratch = Vec::with_capacity(required_2d);
    body_drop_panic.set(true);
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            plan_2d
                .execute_in_place(&mut body_drop_array, &mut body_drop_scratch)
                .unwrap();
        }))
        .is_err()
    );
    assert!(!body_drop_panic.get());
    assert_eq!(
        body_drop_array.active_pencil().unwrap_err(),
        ArrayError::Poisoned
    );
    body_drop_array
        .overwrite_with(destination_2d.as_ref(), |mut view| {
            view.as_mut_slice().fill(PanicDrop {
                value: 902,
                panic_on_drop: Rc::clone(&body_drop_panic),
            });
            Ok::<_, ()>(())
        })
        .unwrap();
    assert!(
        body_drop_array
            .active_view()
            .unwrap()
            .as_slice()
            .iter()
            .all(|x| x.value == 902)
    );

    let clone_from_panic = Rc::new(Cell::new(true));
    let mut post_poison_array = many_2d(
        &source_2d,
        &destination_2d,
        0,
        &extra,
        (0..required_2d)
            .map(|value| PanicCloneFrom {
                value,
                panic: Rc::clone(&clone_from_panic),
            })
            .collect(),
    );
    let mut post_poison_scratch = Vec::with_capacity(required_2d);
    let (pp_ptr, pp_cap) = (post_poison_scratch.as_ptr(), post_poison_scratch.capacity());
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            plan_2d
                .execute_in_place(&mut post_poison_array, &mut post_poison_scratch)
                .unwrap();
        }))
        .is_err()
    );
    assert_eq!(
        post_poison_array.active_pencil().unwrap_err(),
        ArrayError::Poisoned
    );
    assert_eq!(
        post_poison_array.active_view().unwrap_err(),
        ArrayError::Poisoned
    );
    assert_eq!(
        (
            post_poison_scratch.len(),
            post_poison_scratch.as_ptr(),
            post_poison_scratch.capacity()
        ),
        (required_2d, pp_ptr, pp_cap)
    );
    let pp_before = values(&post_poison_scratch, |item| item.value);
    assert!(matches!(
        plan_2d.execute_in_place(&mut post_poison_array, &mut post_poison_scratch),
        Err(LocalTransposeError::Array(ArrayError::Poisoned)),
    ));
    assert_eq!(
        (
            values(&post_poison_scratch, |item| item.value),
            post_poison_scratch.as_ptr()
        ),
        (pp_before, pp_ptr)
    );
    post_poison_array
        .overwrite_with(destination_2d.as_ref(), |mut view| {
            view.as_mut_slice().iter_mut().for_each(|x| x.value = 901);
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_active_layout(&post_poison_array, &destination_2d);
    assert!(
        post_poison_array
            .active_view()
            .unwrap()
            .as_slice()
            .iter()
            .all(|x| x.value == 901)
    );

    let root_source =
        PencilArray::from_elem(Arc::clone(&source_2d), ExtraShape::scalar(), 41_u64).unwrap();
    let mut root_destination =
        PencilArray::from_elem(Arc::clone(&destination_2d), ExtraShape::scalar(), 0_u64).unwrap();
    let mut root_many = ManyPencilArray::from_elem(
        vec![Arc::clone(&source_2d), Arc::clone(&destination_2d)],
        0,
        ExtraShape::scalar(),
        41_u64,
    )
    .unwrap();
    let mut root_scratch = Vec::with_capacity(source_2d.local_len());
    if rank == 0 {
        plan_2d
            .execute_views(root_source.view(), root_destination.view_mut())
            .unwrap();
        assert!(root_destination.as_slice().iter().all(|&v| v == 41));
        plan_2d
            .execute_in_place(&mut root_many, &mut root_scratch)
            .unwrap();
        assert_active_layout(&root_many, &destination_2d);
        assert!(
            root_many
                .active_view()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&v| v == 41)
        );
    }
}
