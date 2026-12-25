use std::sync::Arc;

use mpi::datatype::Equivalence;
use pencil_array::{ExtraShape, Pencil};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, DhtnOptions, R2rKind, R2rNorm, R2rOptions, R2rnOptions};
use tenferro_tensor::{Dest, TensorScalar, TypedTensorView, TypedTensorViewMut, TypedTensorWrite};

use super::same_type::StageBuffers;
use super::{
    DistributedLayout, FftError, Fold, LocalExec, MpiFftError, MpiFftPlan, Request, RunDirection,
    build_core, initialized_vec, map_backend, resolve_axes, warm_stages,
};
use crate::R2rScalar;
use crate::route_kernel::{self, RouteKernelError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum R2rOp {
    R2r(R2rKind),
    Dht,
}

impl R2rOp {
    fn for_direction(self, direction: RunDirection) -> Self {
        match (self, direction) {
            (Self::R2r(kind), RunDirection::Inverse) => Self::R2r(kind.inverse_kind()),
            _ => self,
        }
    }

    fn run<T: TensorScalar>(
        self,
        exec: &LocalExec,
        fold: Fold,
        norm: R2rNorm,
        buffers: StageBuffers<'_, T>,
    ) -> Result<(), MpiFftError> {
        let len = fold.len()?;
        let (source, destination) = match buffers {
            StageBuffers::Split(src, dst) => (Some(src), dst),
            StageBuffers::InPlace(dst) => (None, dst),
        };
        if destination.len() != len || source.is_some_and(|src| src.len() != len) {
            return Err(FftError::PreparationFailed.into());
        }
        if len == 0 {
            return Ok(());
        }
        let strides = fold.strides()?;
        let src = source
            .map(|s| TypedTensorView::from_slice(fold.dims, strides, 0, s))
            .transpose()
            .map_err(map_backend)?;
        let dst = TypedTensorViewMut::from_slice(fold.dims, strides, 0, destination)
            .map_err(map_backend)?;
        let write = TypedTensorWrite::from_view(dst).into_tensor_write();
        exec.with(|fft, engine| match self {
            Self::R2r(kind) => {
                let opts = R2rOptions::default().axis(1).kind(kind).norm(norm);
                match src {
                    Some(s) => fft.r2r_into(&s, &opts, engine, Dest::overwrite(write)),
                    None => fft.r2r_in_place(write, &opts, engine),
                }
            }
            Self::Dht => {
                let opts = DhtOptions::default().axis(1).norm(norm);
                match src {
                    Some(s) => fft.dht_into(&s, &opts, engine, Dest::overwrite(write)),
                    None => fft.dht_in_place(write, &opts, engine),
                }
            }
        })
        .map_err(map_backend)
    }
}

pub(super) struct R2rStages {
    operations: Box<[R2rOp]>,
    norm: R2rNorm,
}

impl R2rStages {
    pub(super) fn prepare<T: R2rScalar + TensorScalar>(
        exec: &LocalExec,
        stages: impl Iterator<Item = (Fold, R2rOp)> + Clone,
        norm: R2rNorm,
    ) -> Result<Self, MpiFftError> {
        let buffer = warm_stages(
            stages.clone(),
            T::zero(),
            true,
            |&(fold, op)| {
                if let R2rOp::R2r(kind) = op {
                    kind.checked_logical_dft_len(fold.dims[1])
                        .ok_or(MpiFftError::InvalidShape)?;
                }
                Ok(())
            },
            |&(fold, _)| fold,
            |_, &(fold, op), direction, buf| {
                op.for_direction(direction)
                    .run(exec, fold, norm, StageBuffers::InPlace(buf))
            },
        )?;
        if let Some((fold, op)) = stages.clone().last().filter(|_| !buffer.is_empty()) {
            let len = fold.len()?;
            let mut dst = initialized_vec(len, T::zero())?;
            for direction in [RunDirection::Forward, RunDirection::Inverse] {
                op.for_direction(direction).run(
                    exec,
                    fold,
                    norm,
                    StageBuffers::Split(&buffer[..len], &mut dst),
                )?;
            }
        }
        Ok(Self {
            operations: stages.map(|(_, op)| op).collect(),
            norm,
        })
    }

    pub(super) fn run<T: TensorScalar>(
        &self,
        exec: &LocalExec,
        stage: usize,
        fold: Fold,
        direction: RunDirection,
        buffers: StageBuffers<'_, T>,
    ) -> Result<(), MpiFftError> {
        self.operations[stage]
            .for_direction(direction)
            .run(exec, fold, self.norm, buffers)
    }
}

impl<T: R2rScalar + TensorScalar + Equivalence, const N: usize, const M: usize>
    MpiFftPlan<T, T, N, M>
{
    /// Collectively builds a CPU plan for separable DCT or DST transforms.
    ///
    /// Axes index the spatial dimensions only. Negative indices count from
    /// `N` and an empty list selects all axes. Pass one kind for all selected
    /// axes or one kind per listed axis, in the listed order. `shape` must be
    /// `None`. The kind type is [`crate::R2rKind`], re-exported from
    /// `tenferro-fft`. Both real and complex `f32`/`f64` inputs
    /// are supported. Complex input transforms each component separately.
    ///
    /// Forward applies the listed kinds. Inverse applies their paired kinds
    /// in reverse route order. [`crate::R2rNorm::None`] leaves both unscaled and
    /// [`crate::R2rNorm::Inverse`] divides both by the product of the logical DFT
    /// lengths: `2(n - 1)` for DCT-I, `2(n + 1)` for DST-I, and `2n` otherwise.
    /// A round trip with one plan therefore has a scale factor rather than
    /// being the identity in general.
    ///
    /// # Examples
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    /// use pencil_fft::{DhtnOptions, DistributedLayout, MpiFftPlan, MpiFftRunOptions, R2rnOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI is not yet initialized");
    ///     let world = universe.world();
    ///     let ranks = usize::try_from(world.size())?;
    ///     let topology = MpiTopology::<1>::new(&world, [ranks])?;
    ///     let input = Pencil::new_default(topology, [3, 2 * ranks])?;
    ///     let extra = ExtraShape::scalar();
    ///     type Plan = MpiFftPlan<f64, f64, 2, 1>;
    ///     let layout = DistributedLayout::default();
    ///     let cosine = Plan::r2rn(input.clone(), extra.clone(),
    ///         &R2rnOptions::default().axes(vec![0]), layout)?;
    ///     let hartley = Plan::dhtn(input, extra.clone(),
    ///         &DhtnOptions::default().axes(vec![0]), layout)?;
    ///     for (plan, dc) in [(cosine, 6.0), (hartley, 3.0)] {
    ///         let src = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 1.0)?;
    ///         let mut dst = PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 0.0)?;
    ///         let mut workspace = plan.allocate_workspace()?;
    ///         plan.forward_into(&src, &mut dst, &mut workspace, &MpiFftRunOptions::default())?;
    ///         assert!(!dst.as_slice().is_empty());
    ///         for line in dst.as_slice().chunks_exact(3) {
    ///             assert!((line[0] - dc).abs() < 1e-12);
    ///             assert!(line[1..].iter().all(|x| x.abs() < 1e-12));
    ///         }
    ///     }
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidAxes`], [`MpiFftError::DuplicateAxes`],
    /// or [`MpiFftError::InvalidKinds`] for invalid options, and
    /// [`MpiFftError::Unsupported`] if a shape is specified. A length rejected
    /// by a local kernel, such as DCT-I of length one, returns
    /// [`MpiFftError::InvalidShape`]. Backend failures return
    /// [`MpiFftError::Backend`]. Descriptor, route, and preparation errors
    /// return [`MpiFftError::Fft`]. Every rejection is agreed across ranks.
    pub fn r2rn(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &R2rnOptions,
        layout: DistributedLayout,
    ) -> Result<Self, MpiFftError> {
        Self::r2rn_with_engine(input, extra, options, layout, Ok(CpuEngine::serial()))
    }

    /// Collectively builds a DCT or DST plan with explicit engine selection.
    ///
    /// This is [`Self::r2rn`] with the same rank-local engine preparation
    /// convention as [`MpiFftPlan::fftn_with_engine`]. The plan keeps the
    /// engine, including an installed FFTW provider, for all local stages.
    ///
    /// # Errors
    ///
    /// Returns [`Self::r2rn`]'s errors and any rank-local engine setup error.
    /// An unrecognized provider or a non-serial engine
    /// returns [`MpiFftError::Unsupported`].
    pub fn r2rn_with_engine(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &R2rnOptions,
        layout: DistributedLayout,
        engine: Result<CpuEngine, MpiFftError>,
    ) -> Result<Self, MpiFftError> {
        build::<T, N, M>(
            input,
            extra,
            layout,
            engine,
            options.shape.as_deref(),
            &options.axes,
            options.norm,
            |listed| {
                let mut kind_index = [None; N];
                match route_kernel::assign_r2r_kind_indices(
                    listed,
                    options.kinds.len(),
                    &mut kind_index,
                ) {
                    Ok(()) => Ok(kind_index.map(|i| i.map(|i| R2rOp::R2r(options.kinds[i])))),
                    Err(RouteKernelError::InvalidKinds { axes, actual }) => {
                        Err(MpiFftError::InvalidKinds { axes, actual })
                    }
                    Err(_) => unreachable!("resolved axes lie below N"),
                }
            },
        )
    }

    /// Collectively builds a CPU plan for separable Hartley transforms.
    ///
    /// Axes and shape follow [`Self::r2rn`]. The DHT is self-paired: both
    /// directions apply the same transform. [`crate::R2rNorm::Inverse`] divides
    /// both by the product of the selected spatial extents, while
    /// [`crate::R2rNorm::None`] leaves both unscaled.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidAxes`] or [`MpiFftError::DuplicateAxes`]
    /// for invalid axes and [`MpiFftError::Unsupported`] for a specified
    /// shape. Returns [`MpiFftError::Backend`] for a local kernel error and
    /// [`MpiFftError::Fft`] for a descriptor, route, or preparation failure.
    /// Every rejection is agreed across ranks.
    pub fn dhtn(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &DhtnOptions,
        layout: DistributedLayout,
    ) -> Result<Self, MpiFftError> {
        Self::dhtn_with_engine(input, extra, options, layout, Ok(CpuEngine::serial()))
    }

    /// Collectively builds a Hartley plan with explicit engine selection.
    ///
    /// This is [`Self::dhtn`] with the same engine restrictions as
    /// [`Self::r2rn_with_engine`].
    ///
    /// # Errors
    ///
    /// Returns [`Self::dhtn`]'s errors and any rank-local engine setup error.
    /// An unrecognized provider or a non-serial engine
    /// returns [`MpiFftError::Unsupported`].
    pub fn dhtn_with_engine(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &DhtnOptions,
        layout: DistributedLayout,
        engine: Result<CpuEngine, MpiFftError>,
    ) -> Result<Self, MpiFftError> {
        build::<T, N, M>(
            input,
            extra,
            layout,
            engine,
            options.shape.as_deref(),
            &options.axes,
            options.norm,
            |listed| {
                let mut flags = [false; N];
                let Ok(()) = route_kernel::assign_dht_axes(listed, &mut flags) else {
                    unreachable!("resolved axes lie below N");
                };
                Ok(flags.map(|selected| selected.then_some(R2rOp::Dht)))
            },
        )
    }
}

fn build<T: R2rScalar + TensorScalar + Equivalence, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: ExtraShape,
    layout: DistributedLayout,
    engine: Result<CpuEngine, MpiFftError>,
    shape: Option<&[usize]>,
    axes: &[isize],
    norm: R2rNorm,
    map_axes: impl FnOnce(&[usize]) -> Result<[Option<R2rOp>; N], MpiFftError>,
) -> Result<MpiFftPlan<T, T, N, M>, MpiFftError> {
    let (core, local) = build_core::<<T as R2rScalar>::Real, N, M, _>(
        input,
        extra,
        layout,
        engine,
        |_| {
            let listed = resolve_axes::<N>(shape, axes)?;
            Ok(Request::RealSame {
                axes: map_axes(&listed)?,
                norm,
                complex: T::IS_COMPLEX,
            })
        },
        |request, parts, stages, _, exec| {
            let Request::RealSame { axes, norm, .. } = request else {
                unreachable!("a real-to-real or Hartley constructor resolves its own family");
            };
            let operations = parts.route.stages.iter().zip(stages).map(|(route, stage)| {
                (
                    stage.fold,
                    axes[route.axis].expect("the route contains only selected axes"),
                )
            });
            R2rStages::prepare::<T>(exec, operations, *norm)
        },
    )?;
    Ok(
        MpiFftPlan::from_core(core).with_stage(move |core, stage, direction, buffers| {
            #[cfg(test)]
            if super::consume_stage_failure() {
                return Err(crate::FftError::PreparationFailed.into());
            }
            local.run(
                &core.exec,
                stage,
                core.stages[stage].fold,
                direction,
                buffers,
            )
        }),
    )
}

#[cfg(test)]
mod tests;
