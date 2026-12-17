use std::sync::Arc;

use mpi::datatype::Equivalence;
use pencil_array::{ExtraShape, Pencil};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtnOptions, R2rnOptions};

use super::{
    DistributedLayout, MpiFftError, MpiFftPlan, Request, build_core,
    r2r_stage::{R2rOp, R2rStages},
    resolve_axes,
};
use crate::R2rScalar;
use crate::route_kernel::{self, RouteKernelError};
use tenferro_tensor::TensorScalar;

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
        build(input, extra, layout, engine, || {
            r2r_request::<T, N>(options)
        })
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
        build(input, extra, layout, engine, || {
            dht_request::<T, N>(options)
        })
    }
}

fn real_same_request<T: R2rScalar, const N: usize>(
    axes: [Option<R2rOp>; N],
    norm: tenferro_fft::R2rNorm,
) -> Request<N> {
    Request::RealSame {
        axes,
        norm,
        complex: T::IS_COMPLEX,
    }
}

fn r2r_request<T: R2rScalar, const N: usize>(
    options: &R2rnOptions,
) -> Result<Request<N>, MpiFftError> {
    let listed = selected::<N>(options.shape.as_deref(), &options.axes)?;
    let mut kind_index = [None; N];
    match route_kernel::assign_r2r_kind_indices(&listed, options.kinds.len(), &mut kind_index) {
        Ok(()) => {}
        Err(RouteKernelError::InvalidKinds { axes, actual }) => {
            return Err(MpiFftError::InvalidKinds { axes, actual });
        }
        Err(
            RouteKernelError::InvalidAxis { .. }
            | RouteKernelError::DuplicateAxis { .. }
            | RouteKernelError::PreparationFailed
            | RouteKernelError::LengthMismatch
            | RouteKernelError::InvalidAxisIndex,
        ) => unreachable!("resolved axes lie below N"),
    }
    let axes = kind_index.map(|index| index.map(|index| R2rOp::R2r(options.kinds[index])));
    Ok(real_same_request::<T, N>(axes, options.norm))
}

fn dht_request<T: R2rScalar, const N: usize>(
    options: &DhtnOptions,
) -> Result<Request<N>, MpiFftError> {
    let listed = selected::<N>(options.shape.as_deref(), &options.axes)?;
    let mut flags = [false; N];
    let Ok(()) = route_kernel::assign_dht_axes(&listed, &mut flags) else {
        unreachable!("resolved axes lie below N");
    };
    let axes = flags.map(|selected| selected.then_some(R2rOp::Dht));
    Ok(real_same_request::<T, N>(axes, options.norm))
}

fn selected<const N: usize>(
    shape: Option<&[usize]>,
    axes: &[isize],
) -> Result<Vec<usize>, MpiFftError> {
    if shape.is_some() {
        return Err(MpiFftError::Unsupported("a padded or cropped transform"));
    }
    resolve_axes::<N>(axes)
}

fn build<T: R2rScalar + TensorScalar + Equivalence, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: ExtraShape,
    layout: DistributedLayout,
    engine: Result<CpuEngine, MpiFftError>,
    resolve: impl FnOnce() -> Result<Request<N>, MpiFftError>,
) -> Result<MpiFftPlan<T, T, N, M>, MpiFftError> {
    let (core, local) = build_core::<<T as R2rScalar>::Real, N, M, _>(
        input,
        extra,
        layout,
        engine,
        |_| resolve(),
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
