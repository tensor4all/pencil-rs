#![forbid(unsafe_op_in_unsafe_fn)]
#![deny(missing_debug_implementations)]
#![warn(missing_docs)]

//! MPI-distributed, column-major multidimensional array foundations.
//!
//! [`Pencil`] describes spatial distribution, [`PencilArray`] owns one layout
//! and buffer, and [`ManyPencilArray`] shares storage across registered layouts
//! while exposing only its active layout. Logical axes `[spatial..., extra...]`
//! map to column-major memory `[permuted spatial..., extra...]` (first physical
//! axis fastest; [`AxisPermutation`] permutes spatial axes only;
//! [`ExtraShape::scalar`] has zero extra axes). Global index accessors return
//! `None` off-rank; [`LocalGrid`] iterates local spatial coordinates in memory order.
//!
//! [`MpiTopology`] construction is collective on MPI intracommunicators, and all
//! topologies, pencils, arrays, and views must drop before `MPI_Finalize`.
//! [`LocalTransposePlan`] permutes local memory axes; [`AllToAllvTransposePlan`]
//! and [`PointToPointTransposePlan`] execute checked single-axis redistributions
//! out-of-place or in-place (`pencil-fft` composes these transitions).
//!
//! The two distributed transports share the canonical [`TransposeError`],
//! [`TransposeWorkspace`] and [`TransposeWorkspaceRequirements`] types. The
//! older [`AllToAllvTransposeError`], [`AllToAllvTransposeWorkspace`] and
//! [`AllToAllvTransposeWorkspaceRequirements`] names remain compatibility
//! aliases for those exact types.
//!
//! Distributed plan construction, `execute_views`, and `execute_in_place` are
//! collective on the source topology's Cartesian communicator (requiring
//! matching communicator context, call order, `T`, `Equivalence`, topology
//! object, global shape, and a single changed decomposition slot).
//! [`TransposeWorkspace::from_vecs`] and `workspace_requirements` are local;
//! validation checks `Vec::len` (never capacity or resizing). Alltoallv does not
//! allocate (unless nested inside a caller's `Equivalence` on the same plan);
//! point-to-point allocates only request vectors (caller `Equivalence` or overlap
//! hooks may allocate). Peer counts (and Alltoallv displacements) must fit
//! `mpi::Count`; segment ends, totals, and P2P displacements use checked `usize`.
//! Ordinary preflight errors return collectively before payload communication,
//! preserving source, destination/active array state, and workspace (distributed
//! FFTs guarantee preservation only through their initial preflight; later
//! resource/metadata errors may touch workspace). Successful in-place execution
//! updates active layout/data while preserving any excess storage tail.
//!
//! Point-to-point plans use the topology's changed-axis communicator and a fixed
//! internal tag: do not overlap unfinished transposes on that context. MPI
//! errors, panics, or rank loss have no global recovery guarantee, and
//! `mpi::request::scope` may abort on unfinished requests.
//!
//! [`SpatialRemapPlan`] applies per-axis affine sign/offset routing with
//! reusable buffers (`apply_views` is allocation-free and atomic on preflight
//! errors; callers must agree local view-construction failures before entering).
//! Global reductions (`global_sum`, `global_min`, `global_max`, `l2_norm`,
//! `any`, `all`, `sum_by`, `norm_by`) and root `gather` (logical column-major on
//! root, `None` elsewhere) share the collective descriptor/count preflight.
//!
//! # MPI-owning types are not transferable between threads
//!
//! Sharing ownership through `Arc` does not make a topology `Send` or `Sync`.
//! These compile-time checks do not initialize MPI.
//!
//! ```compile_fail
//! fn require_send<T: Send>() {}
//! require_send::<pencil_array::MpiTopology<1>>();
//! ```
//!
//! ```compile_fail
//! fn require_sync<T: Sync>() {}
//! require_sync::<pencil_array::MpiTopology<1>>();
//! ```
//!
//! # One-rank example
//!
//! ```
//! use mpi::traits::*;
//! use pencil_array::{
//!     AllToAllvTransposePlan, AxisPermutation, ExtraShape, LocalTransposePlan,
//!     ManyPencilArray, MpiTopology, Pencil, PencilArray, PointToPointTransposePlan,
//!     TransposeWorkspace,
//! };
//!
//! let universe = mpi::initialize().expect("MPI must not already be initialized");
//! let world = universe.world();
//! assert_eq!(world.size(), 1, "this example requires exactly one MPI rank");
//!
//! let topology = MpiTopology::<1>::new(&world, [1])?;
//! let src_p = Pencil::<2, 1>::new(topology, [4, 6], [0])?;
//! let mem_p = src_p.with_permutation(AxisPermutation::new([1, 0])?)?;
//! let extra = ExtraShape::scalar();
//! let src = PencilArray::from_elem(src_p.clone(), extra.clone(), 0.0_f64)?;
//! let mut mem_dst = PencilArray::from_elem(mem_p.clone(), extra.clone(), 0.0_f64)?;
//! LocalTransposePlan::new(src_p.clone(), mem_p)?.execute_views(src.view(), mem_dst.view_mut())?;
//!
//! let dist_p = src_p.with_decomposition([1])?;
//! let a2a = AllToAllvTransposePlan::new(src_p.clone(), dist_p.clone())?;
//! let p2p = PointToPointTransposePlan::new(src_p.clone(), dist_p.clone())?;
//! let req = a2a.workspace_requirements(&extra)?;
//! let mut ws = TransposeWorkspace::from_vecs(vec![0.0; req.send_len], vec![0.0; req.receive_len]);
//! let mut dist_dst = PencilArray::from_elem(dist_p.clone(), extra.clone(), 0.0_f64)?;
//! a2a.execute_views(src.view(), dist_dst.view_mut(), &mut ws)?;
//! p2p.execute_views(src.view(), dist_dst.view_mut(), &mut ws)?;
//!
//! let mut a2a_ip = ManyPencilArray::from_elem(vec![src_p.clone(), dist_p.clone()], 0, extra.clone(), 0.0_f64)?;
//! let mut p2p_ip = ManyPencilArray::from_elem(vec![src_p, dist_p], 0, extra, 0.0_f64)?;
//! a2a.execute_in_place(&mut a2a_ip, &mut ws)?;
//! p2p.execute_in_place(&mut p2p_ip, &mut ws)?;
//!
//! assert_eq!(src.logical_shape(), [4, 6]);
//! assert_eq!(mem_dst.memory_shape(), [6, 4]);
//! assert_eq!(
//!     [mem_dst.len(), dist_dst.len(), a2a_ip.active_view()?.len(), p2p_ip.active_view()?.len()],
//!     [24; 4],
//! );
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Borrowing and API boundaries
//!
//! Shared and exclusive views can be borrowed in sequence once the earlier
//! borrow is no longer used:
//!
//! ```
//! use pencil_array::{ManyPencilArray, PencilArray};
//!
//! fn borrow_active<T>(many: &mut ManyPencilArray<T, 3, 2>) {
//!     let _view = many.active_view().unwrap();
//!     let _view_mut = many.active_view_mut().unwrap();
//! }
//!
//! fn borrow_owner<T>(array: &mut PencilArray<T, 3, 2>) {
//!     let _view = array.view();
//!     let _view_mut = array.view_mut();
//! }
//! ```
//!
//! Two live mutable views cannot alias the same storage:
//!
//! ```compile_fail
//! # use pencil_array::ManyPencilArray;
//! # fn alias_mutable_view<T>(many: &mut ManyPencilArray<T, 3, 2>) {
//! let first = many.active_view_mut().unwrap();
//! let second = many.active_view_mut().unwrap();
//! let _ = (first, second);
//! # }
//! ```
//!
//! A view cannot outlive its owning array:
//!
//! ```compile_fail
//! # use pencil_array::{PencilArray, PencilArrayView};
//! fn outlive_owner<'a, T>(array: PencilArray<T, 3, 2>) -> PencilArrayView<'a, T, 3, 2> {
//!     array.view()
//! }
//! ```
//!
//! Shared-storage arrays expose only the active layout, not an arbitrary view:
//!
//! ```compile_fail
//! # use pencil_array::ManyPencilArray;
//! # fn arbitrary_view<T>(many: &ManyPencilArray<T, 3, 2>) {
//! let _ = many.view_at(1);
//! # }
//! ```
//!
//! The active layout cannot be changed without a complete overwrite:
//!
//! ```compile_fail
//! # use pencil_array::ManyPencilArray;
//! # fn set_active<T>(many: &mut ManyPencilArray<T, 3, 2>) {
//! many.set_active_layout(1);
//! # }
//! ```
//!
//! Internal write transactions are not part of the public API:
//!
//! ```compile_fail
//! # use pencil_array::ManyPencilArray;
//! # fn start_internal_write<T>(many: &mut ManyPencilArray<T, 3, 2>) {
//! let _ = many.begin_in_place_write();
//! # }
//! ```
//!
//! Views must be borrowed through an owning array, not constructed directly:
//!
//! ```compile_fail
//! # use pencil_array::{ExtraShape, Pencil, PencilArrayView};
//! # fn construct_view<T>(pencil: &Pencil<3, 2>, extra_shape: &ExtraShape, storage: &[T]) {
//! let _ = PencilArrayView::new(pencil, extra_shape, storage);
//! # }
//! ```
//!
//! ```compile_fail
//! # use pencil_array::{ExtraShape, Pencil, PencilArrayViewMut};
//! # fn construct_view_mut<T>(pencil: &Pencil<3, 2>, extra_shape: &ExtraShape, storage: &mut [T]) {
//! let _ = PencilArrayViewMut::new(pencil, extra_shape, storage);
//! # }
//! ```
//!
//! The topology's crate-private internals are not public:
//!
//! ```compile_fail
//! # use pencil_array::MpiTopology;
//! # fn expose_cartesian(topology: &MpiTopology<2>) {
//! let _ = topology.cartesian();
//! # }
//! ```
//!
//! ```compile_fail
//! # use pencil_array::MpiTopology;
//! # fn expose_subcommunicator(topology: &MpiTopology<2>) {
//! let _ = topology.subcommunicator(0);
//! # }
//! ```
//!
//! Internal layout state, write guards, and implementation traits are not exported:
//!
//! ```compile_fail
//! use pencil_array::LayoutState;
//! ```
//!
//! ```compile_fail
//! use pencil_array::LayoutWriteGuard;
//! ```
//!
//! ```compile_fail
//! use pencil_array::LocalArrayLayout;
//! ```

// ponytail: rustdoc checks API restrictions; snapshots only if exact diagnostics become a contract.
mod alltoallv_transpose;
mod array;
mod array_control_kernel;
mod axis;
mod checked;
mod checked_partition;
mod collectives;
mod decomposition;
mod error;
mod extra_shape;
mod geometry;
mod grid;
mod layout_kernel;
mod local_transpose;
mod many;
mod pencil;
mod point_to_point_transpose;
mod pointwise;
mod preflight;
mod preflight_kernel;
#[cfg(test)]
#[path = "tests/protocol.rs"]
mod protocol_tests;
mod scalar_kernel;
mod spatial_remap;
mod spatial_remap_kernel;
mod topology;
mod transpose;
// `local_transpose_offsets` is kept in this Aeneas-extracted kernel as the
// reference oracle verified by `local_transpose::tests`.
#[cfg_attr(not(test), allow(dead_code))]
mod transpose_kernel;
mod view;

pub use alltoallv_transpose::AllToAllvTransposePlan;
pub use array::PencilArray;
pub use axis::{AxisPermutation, SpatialAxis};
pub use collectives::{
    NormOutput, OrderedScalar, SupportedScalar, TruthValue, all, all_by, any, any_by, gather,
    global_max, global_min, global_sum, l2_norm, map_reduce_many, map_reduce2, map_reduce3, max_by,
    max_many_by, min_by, min_many_by, norm_by, norm_many_by, sum_by, sum_many_by, zip_norm_by,
    zip_sum_by,
};
pub use decomposition::Decomposition;
pub use error::{
    ArrayError, AxisError, CollectiveError, GeometryError, LocalGridError, PencilError, ShapeError,
    TopologyError,
};
pub use extra_shape::ExtraShape;
pub use geometry::partition_range;
pub use grid::{LocalGrid, LocalGridIter};
pub use local_transpose::{LocalTransposeError, LocalTransposePlan};
pub use many::{ManyPencilArray, OverwriteError};
pub use pencil::{Pencil, PencilConfig};
pub use point_to_point_transpose::PointToPointTransposePlan;
pub use pointwise::{
    MultiInputError, PointwiseError, pointwise_many, pointwise_many_in_place,
    pointwise_many_in_place_views, pointwise_many_views, pointwise2, pointwise2_in_place,
    pointwise2_in_place_views, pointwise2_views, pointwise3, pointwise3_in_place,
    pointwise3_in_place_views, pointwise3_views,
};
pub use preflight::all_ranks_succeeded;
pub use spatial_remap::{SpatialRemapError, SpatialRemapPlan};
pub use threadteam;
pub use topology::MpiTopology;
pub use transpose::{
    OverlapError, TransposeError, TransposeTiming, TransposeWorkspace,
    TransposeWorkspaceRequirements,
};

/// Compatibility alias for the canonical [`TransposeError`].
pub use transpose::TransposeError as AllToAllvTransposeError;
/// Compatibility alias for the canonical [`TransposeWorkspace`].
pub use transpose::TransposeWorkspace as AllToAllvTransposeWorkspace;
/// Compatibility alias for the canonical [`TransposeWorkspaceRequirements`].
pub use transpose::TransposeWorkspaceRequirements as AllToAllvTransposeWorkspaceRequirements;
pub use view::{PencilArrayView, PencilArrayViewMut};
