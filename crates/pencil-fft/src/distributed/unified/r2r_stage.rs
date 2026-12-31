use std::sync::Arc;

use mpi::datatype::Equivalence;
use pencil_array::{ExtraShape, Pencil};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{
    DhtOptions, DhtnOptions, FftExecutor, R2rKind, R2rNorm, R2rOptions, R2rnOptions,
};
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

/// The kinds by discriminant: `R2R_KINDS[kind as usize] == kind`.
const R2R_KINDS: [R2rKind; 8] = [
    R2rKind::DctI,
    R2rKind::DctII,
    R2rKind::DctIII,
    R2rKind::DctIV,
    R2rKind::DstI,
    R2rKind::DstII,
    R2rKind::DstIII,
    R2rKind::DstIV,
];

impl R2rOp {
    // Inlined into the stage loop, this dispatch made dhtn on finite 32^3 input about 6%
    // slower than before the kernel existed; kept out of line it runs at base speed.
    #[inline(never)]
    fn for_direction(self, direction: RunDirection) -> Self {
        match self {
            // The kernel maps a discriminant below 8 to one below 8, so the mask changes no
            // index; it only drops the bounds-check panic.
            Self::R2r(kind) => Self::R2r(
                R2R_KINDS[route_kernel::effective_kind(
                    direction == RunDirection::Inverse,
                    kind as usize,
                ) & 7],
            ),
            Self::Dht => self,
        }
    }

    /// The line length condition of this stage (`Request::logical_len`): the kind's checked
    /// logical DFT length of the fold's line, or `None` for the Hartley transform.
    pub(super) fn logical_len(self, fold: Fold) -> Option<Option<usize>> {
        match self {
            Self::R2r(kind) => Some(R2rKind::checked_logical_dft_len(kind, fold.dims[1])),
            Self::Dht => None,
        }
    }

    fn run<T: TensorScalar>(
        self,
        exec: &mut LocalExec<'_>,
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
        let (fft, engine) = (&mut *exec.executor, &mut *exec.engine);
        match self {
            Self::R2r(kind) => {
                let opts = R2rOptions::default().axis(1).kind(kind).norm(norm);
                match src {
                    Some(s) => {
                        FftExecutor::r2r_into(fft, &s, &opts, engine, Dest::overwrite(write))
                    }
                    None => FftExecutor::r2r_in_place(fft, write, &opts, engine),
                }
            }
            Self::Dht => {
                let opts = DhtOptions::default().axis(1).norm(norm);
                match src {
                    Some(s) => {
                        FftExecutor::dht_into(fft, &s, &opts, engine, Dest::overwrite(write))
                    }
                    None => FftExecutor::dht_in_place(fft, write, &opts, engine),
                }
            }
        }
        .map_err(map_backend)
    }
}

pub(super) struct R2rStages {
    operations: Box<[R2rOp]>,
    norm: R2rNorm,
}

impl R2rStages {
    /// Warms `stages` with a buffer of `required` elements, the largest fold length that
    /// `build_core` checked (`check_stage_lengths`).
    pub(super) fn prepare<T: R2rScalar + TensorScalar>(
        exec: &mut LocalExec<'_>,
        stages: impl Iterator<Item = (Fold, R2rOp)> + Clone,
        norm: R2rNorm,
        required: usize,
    ) -> Result<Self, MpiFftError> {
        let buffer = warm_stages(
            stages.clone(),
            T::zero(),
            true,
            required,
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
        exec: &mut LocalExec<'_>,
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
    /// Axes index spatial dimensions only (negatives count from `N`; empty
    /// selects all; `shape` must be `None`). Pass one [`crate::R2rKind`] or one
    /// per listed axis (`f32`/`f64` real or componentwise complex). Forward
    /// applies listed kinds and inverse applies their paired kinds in reverse
    /// route order: [`crate::R2rNorm::None`] leaves both unscaled and
    /// [`crate::R2rNorm::Inverse`] divides both by the logical DFT-length
    /// product (`2(n - 1)` for DCT-I, `2(n + 1)` for DST-I, `2n` otherwise), so
    /// a single-plan round trip carries a scale factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    /// use pencil_fft::{CpuEngine, DhtnOptions, DistributedLayout, MpiFftPlan, MpiFftRunOptions, R2rnOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI is not yet initialized");
    ///     let world = universe.world();
    ///     let ranks = usize::try_from(world.size())?;
    ///     let input = Pencil::new_default(MpiTopology::<1>::new(&world, [ranks])?, [3, 2 * ranks])?;
    ///     let (extra, layout) = (ExtraShape::scalar(), DistributedLayout::default());
    ///     let mut engine = CpuEngine::serial();
    ///     type Plan = MpiFftPlan<f64, f64, 2, 1>;
    ///     let cosine = Plan::r2rn(input.clone(), extra.clone(), &R2rnOptions::default().axes(vec![0]), layout, Ok(&mut engine))?;
    ///     let hartley = Plan::dhtn(input, extra.clone(), &DhtnOptions::default().axes(vec![0]), layout, Ok(&mut engine))?;
    ///     for (plan, dc) in [(cosine, 6.0), (hartley, 3.0)] {
    ///         let src = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 1.0)?;
    ///         let mut dst = PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 0.0)?;
    ///         let mut ws = plan.allocate_workspace()?;
    ///         plan.forward_into(&src, &mut dst, &mut ws, &MpiFftRunOptions::default(), &mut engine)?;
    ///         assert!(!dst.as_slice().is_empty());
    ///         for line in dst.as_slice().chunks_exact(3) {
    ///             assert!((line[0] - dc).abs() < 1e-12 && line[1..].iter().all(|x| x.abs() < 1e-12));
    ///         }
    ///     }
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftError::InvalidAxes`],
    /// [`MpiFftError::DuplicateAxes`], [`MpiFftError::InvalidKinds`],
    /// [`MpiFftError::Unsupported`] (when `shape` is set or for unknown
    /// providers or dual thread pools), [`MpiFftError::BrokenEngine`] for a
    /// broken engine, [`MpiFftError::InvalidShape`] (e.g. DCT-I of length 1),
    /// [`MpiFftError::Backend`], or [`MpiFftError::Fft`].
    pub fn r2rn(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &R2rnOptions,
        layout: DistributedLayout,
        engine: Result<&mut CpuEngine, MpiFftError>,
    ) -> Result<Self, MpiFftError> {
        build::<T, N, M>(
            input,
            extra,
            layout,
            engine,
            options.shape.as_deref(),
            &options.axes,
            options.norm,
            Some(&options.kinds),
        )
    }

    /// Collectively builds a CPU plan for separable self-paired Hartley transforms.
    ///
    /// Axes and `shape` follow [`Self::r2rn`]; [`crate::R2rNorm::Inverse`]
    /// divides both directions by the selected spatial-extent product while
    /// [`crate::R2rNorm::None`] leaves both unscaled. Uses the caller-owned
    /// `engine`, borrowed only during construction and warm-up.
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftError::InvalidAxes`],
    /// [`MpiFftError::DuplicateAxes`], [`MpiFftError::Unsupported`] (when
    /// `shape` is set or for unknown providers or dual thread pools),
    /// [`MpiFftError::BrokenEngine`], [`MpiFftError::Backend`], or [`MpiFftError::Fft`].
    pub fn dhtn(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &DhtnOptions,
        layout: DistributedLayout,
        engine: Result<&mut CpuEngine, MpiFftError>,
    ) -> Result<Self, MpiFftError> {
        build::<T, N, M>(
            input,
            extra,
            layout,
            engine,
            options.shape.as_deref(),
            &options.axes,
            options.norm,
            None,
        )
    }
}

fn build<T: R2rScalar + TensorScalar + Equivalence, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: ExtraShape,
    layout: DistributedLayout,
    engine: Result<&mut CpuEngine, MpiFftError>,
    shape: Option<&[usize]>,
    axes: &[isize],
    norm: R2rNorm,
    kinds: Option<&[R2rKind]>,
) -> Result<MpiFftPlan<T, T, N, M>, MpiFftError> {
    let (core, local) = build_core::<<T as R2rScalar>::Real, N, M, _>(
        input,
        extra,
        layout,
        engine,
        |_| {
            let listed = resolve_axes::<N>(shape, axes)?;
            Ok(Request::RealSame {
                axes: real_same_axes::<N>(&listed, kinds)?,
                norm,
                complex: T::IS_COMPLEX,
            })
        },
        |request, parts, stages, _, required, exec| {
            let Request::RealSame { axes, norm, .. } = request else {
                unreachable!("a real-to-real or Hartley constructor resolves its own family");
            };
            let operations = parts.route.stages.iter().zip(stages).map(|(route, stage)| {
                (
                    stage.fold,
                    axes[route.axis].expect("the route contains only selected axes"),
                )
            });
            R2rStages::prepare::<T>(exec, operations, *norm, required)
        },
    )?;
    Ok(
        MpiFftPlan::from_core(core).with_stage(move |core, stage, direction, buffers, engine| {
            #[cfg(test)]
            if super::consume_stage_failure() {
                return Err(crate::FftError::PreparationFailed.into());
            }
            core.with_local(engine, |exec| {
                local.run(exec, stage, core.stages[stage].fold, direction, buffers)
            })
        }),
    )
}

/// The operation of each axis: `kinds` binds R2R kinds to the listed axes (one shared kind or one
/// per listed axis), and `None` selects the Hartley transform on every listed axis.
fn real_same_axes<const N: usize>(
    listed: &[usize],
    kinds: Option<&[R2rKind]>,
) -> Result<[Option<R2rOp>; N], MpiFftError> {
    let Some(kinds) = kinds else {
        let mut flags = [false; N];
        let Ok(()) = route_kernel::assign_dht_axes(listed, &mut flags) else {
            unreachable!("resolved axes lie below N");
        };
        return Ok(flags.map(|selected| selected.then_some(R2rOp::Dht)));
    };
    let mut kind_index = [None; N];
    match route_kernel::assign_r2r_kind_indices(listed, kinds.len(), &mut kind_index) {
        Ok(()) => Ok(kind_index.map(|i| i.map(|i| R2rOp::R2r(kinds[i])))),
        Err(RouteKernelError::InvalidKinds { axes, actual }) => {
            Err(MpiFftError::InvalidKinds { axes, actual })
        }
        Err(_) => unreachable!("resolved axes lie below N"),
    }
}

#[cfg(test)]
mod tests;
