//! Real-to-complex and standalone complex-to-real plans.
//!
//! Both families share one boundary stage that changes the element type, and
//! the complex stages and transitions of the complex plan. Complex to real
//! checks the constrained spectrum bins on every rank after the transverse
//! inverse stages and before anything writes the real side.

use std::sync::Arc;

use mpi::datatype::Equivalence;
use pencil_array::{ExtraShape, ManyPencilArray, Pencil, PencilArray, TransposeWorkspace};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftnOptions};
use tenferro_tensor::{Dest, TensorScalar, TypedTensorView, TypedTensorViewMut, TypedTensorWrite};

use super::same_type::{self, StageBuffers};
use super::spectrum::{
    EndpointStatistics, endpoint_tolerances, for_each_boundary_endpoint_ref, normalization_depth,
    parse_boundary_endpoint_layout,
};
use super::{
    Fold, LocalExec, MpiFftError, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace,
    Orientation, RealBoundary, RealStaging, RequestedBoundary, RouteParts, RunDirection,
    StageOutcome, UnifiedCore, UnifiedStage, build_fft_core, check_stage, collections, copy_into,
    execute_out_of_place, map_array, map_backend, preflight_out_of_place, run_transition,
    run_transition_and_stage, run_transition_into, stage_options, validate_transpose_lengths,
    warm_complex_stages, write_stage_and_commit_layout,
};
use crate::distributed::{
    CollectionError, DistributedLayout, FftError, Transition, agree_result, initialized_vec,
    registered_pencils, zero_complex,
};
use crate::{Complex, FftReal};

type RealWorkspace<R, const N: usize, const M: usize> = MpiFftWorkspace<Complex<R>, N, M, R>;

impl Orientation {
    fn boundary(self, stage_count: usize) -> usize {
        match self {
            Orientation::R2c => 0,
            Orientation::C2r => stage_count - 1,
        }
    }
}

impl<const N: usize, const M: usize> RealBoundary<N, M> {
    fn plane_count(&self) -> usize {
        if self.n.is_multiple_of(2) { 2 } else { 1 }
    }
}

/// Checks the boundary of a real route and derives its spectrum tolerances.
pub(super) fn prepare_boundary<R: FftReal, const N: usize, const M: usize>(
    parts: &RouteParts<N, M>,
    mask: [bool; N],
    RequestedBoundary {
        orientation,
        axis,
        n,
    }: RequestedBoundary,
    stages: &[UnifiedStage<N, M>],
    extra_count: usize,
    norm: FftNorm,
) -> Result<RealBoundary<N, M>, MpiFftError> {
    let failed = || MpiFftError::from(FftError::PreparationFailed);
    let pencil = parts.real_pencil.clone().ok_or_else(failed)?;
    let index = orientation.boundary(stages.len());
    let complex = &stages[index];
    let fold = Fold::new(pencil.as_ref(), axis, extra_count)?;
    let [leading, line, trailing] = complex.fold.dims;
    if parts.route.stages[index].axis != axis
        || line != crate::route_kernel::half_spectrum_len(n)
        || fold.dims != [leading, n, trailing]
        || pencil.decomposition() != complex.output.decomposition()
        || pencil.permutation() != complex.output.permutation()
        || pencil
            .decomposition()
            .iter()
            .any(|slot| slot.index() == axis)
        || pencil.local_shape_logical()[axis] != n
    {
        return Err(failed());
    }

    let shape = *pencil.global_shape();
    let (relative, inverse_absolute) =
        endpoint_tolerances::<R>(normalization_depth(shape, mask, axis));
    let transverse = (0..N)
        .filter(|&other| other != axis && mask[other])
        .map(|other| shape[other] as f64)
        .product::<f64>();
    let absolute = match norm {
        FftNorm::Backward => inverse_absolute,
        FftNorm::Forward => inverse_absolute * transverse,
        FftNorm::Ortho => inverse_absolute * transverse.sqrt(),
    };
    if !(relative.is_finite() && absolute.is_finite() && absolute > 0.0) {
        return Err(failed());
    }
    Ok(RealBoundary {
        orientation,
        pencil,
        fold,
        n,
        relative,
        absolute,
        transpose_send_len: 0,
        transpose_receive_len: 0,
    })
}

fn run_folded_into<S: TensorScalar, D: TensorScalar>(
    exec: &LocalExec,
    src_fold: Fold,
    dst_fold: Fold,
    is_empty: bool,
    source: &[S],
    destination: &mut [D],
    op: impl FnOnce(
        &mut FftExecutor,
        &TypedTensorView<'_, S>,
        &mut CpuEngine,
        Dest<tenferro_tensor::TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()>,
) -> Result<(), MpiFftError> {
    check_stage(src_fold, source.len(), dst_fold, destination.len())?;
    if is_empty {
        return Ok(());
    }
    let view = TypedTensorView::from_slice(src_fold.dims, src_fold.strides()?, 0, source)
        .map_err(map_backend)?;
    let target = TypedTensorViewMut::from_slice(dst_fold.dims, dst_fold.strides()?, 0, destination)
        .map_err(map_backend)?;
    let write = Dest::overwrite(TypedTensorWrite::from_view(target).into_tensor_write());
    exec.with(|executor, engine| op(executor, &view, engine, write))
        .map_err(map_backend)
}

fn rfft_folded<R: FftReal + TensorScalar>(
    exec: &LocalExec,
    real: Fold,
    complex: Fold,
    norm: FftNorm,
    source: &[R],
    destination: &mut [Complex<R>],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    run_folded_into(
        exec,
        real,
        complex,
        complex.is_empty(),
        source,
        destination,
        |e, v, eng, w| e.rfft_into(v, &stage_options(norm), eng, w),
    )
}

fn irfft_folded<R: FftReal + TensorScalar>(
    exec: &LocalExec,
    complex: Fold,
    real: Fold,
    norm: FftNorm,
    source: &[Complex<R>],
    destination: &mut [R],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    run_folded_into(
        exec,
        complex,
        real,
        complex.is_empty(),
        source,
        destination,
        |e, v, eng, w| e.irfft_into(v, &stage_options(norm).n(Some(real.dims[1])), eng, w),
    )
}

/// Primes the backend's plan and schedule caches and scratch pool with the
/// route's local calls in both directions.
fn warm_real<R: FftReal + TensorScalar, const N: usize, const M: usize>(
    exec: &LocalExec,
    stages: &[UnifiedStage<N, M>],
    real: Option<&RealBoundary<N, M>>,
    norm: FftNorm,
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    let real = real.ok_or(FftError::PreparationFailed)?;
    let boundary = real.orientation.boundary(stages.len());
    let mut buffer = warm_complex_stages::<R, N, M>(exec, stages, Some(boundary), norm)?;
    let stage = &stages[boundary];
    if buffer.is_empty() || stage.fold.is_empty() {
        return Ok(());
    }
    let mut real_buffer = initialized_vec(real.fold.len()?, R::zero())?;
    let buf = &mut buffer[..stage.fold.len()?];
    rfft_folded(exec, real.fold, stage.fold, norm, &real_buffer, buf)?;
    irfft_folded(exec, stage.fold, real.fold, norm, buf, &mut real_buffer)
}

impl<const N: usize, const M: usize> UnifiedCore<N, M> {
    fn real(&self) -> &RealBoundary<N, M> {
        self.real.as_ref().expect("a real plan has a real boundary")
    }

    fn real_staging(&self) -> bool {
        self.real
            .as_ref()
            .is_some_and(|real| real.orientation == Orientation::R2c)
            && !matches!(self.initial_transition.forward, Transition::Identity)
    }

    /// Agrees the run so far, then checks the constrained bins of the complex
    /// side of the boundary on every rank before any real output is written.
    fn check_spectrum<R: FftReal>(
        &self,
        outcome: &mut StageOutcome<N>,
        statistics: &mut EndpointStatistics,
        data: Option<&[Complex<R>]>,
    ) -> Result<(), MpiFftError> {
        let communicator = self.input_pencil().topology().communicator();
        outcome.agree(communicator)?;
        let data = data.expect("the agreed run left a valid boundary view on every rank");

        let real = self.real();
        let boundary = &self.stages[real.orientation.boundary(self.stages.len())];
        let [stride, line, _] = boundary.fold.dims;
        let local_len = boundary.output.local_len();
        let batch_count = self.extra_shape.element_count();
        let layout = agree_result(
            communicator,
            batch_count
                .checked_mul(local_len)
                .filter(|&required| required == data.len())
                .ok_or(FftError::PreparationFailed)
                .and_then(|_| {
                    parse_boundary_endpoint_layout(local_len, local_len, line, 0, stride, real.n)
                })
                .map_err(MpiFftError::from),
        )?;

        statistics.reduce_chunks(
            communicator,
            batch_count,
            data,
            local_len,
            |values, visit| {
                for_each_boundary_endpoint_ref(
                    values,
                    layout,
                    local_len,
                    0,
                    stride,
                    |_, _, plane, value| visit(plane * 2, *value),
                )
                .expect("validated C2R boundary endpoint layout");
            },
        );
        if !statistics.accepted(communicator) {
            return Err(MpiFftError::InvalidSpectrum);
        }
        Ok(())
    }

    /// Shared real-to-complex execution (`rfftn` forward and `irfftn` inverse).
    fn run_r2c<R: FftReal + TensorScalar>(
        &self,
        outcome: &mut StageOutcome<N>,
        src: &PencilArray<R, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut RealWorkspace<R, N, M>,
    ) -> Result<(), MpiFftError>
    where
        Complex<R>: Equivalence + TensorScalar,
    {
        let real = self.real();
        let MpiFftWorkspace {
            intermediate,
            transpose,
            staging,
            ..
        } = ws;
        let intermediate = intermediate
            .as_mut()
            .expect("the agreed out-of-place preflight requires an intermediate");
        let last = self.stages.len() - 1;
        let boundary = &self.stages[real.orientation.boundary(self.stages.len())];
        let norm = self.fft_norm();
        if real.orientation == Orientation::C2r {
            return self.run_reverse_out_of_place(
                outcome,
                intermediate,
                dst,
                transpose,
                |target| {
                    rfft_folded(
                        &self.exec,
                        real.fold,
                        boundary.fold,
                        norm,
                        src.as_slice(),
                        target,
                    )
                },
                |i, data| {
                    same_type::c2c(self, i, RunDirection::Forward, StageBuffers::InPlace(data))
                },
            );
        }
        let mut run_boundary = |source: &[R]| {
            if last == 0 {
                rfft_folded(
                    &self.exec,
                    real.fold,
                    boundary.fold,
                    norm,
                    source,
                    dst.as_mut_slice(),
                )
            } else {
                write_stage_and_commit_layout(intermediate, &boundary.output, |target| {
                    rfft_folded(&self.exec, real.fold, boundary.fold, norm, source, target)
                })
            }
        };
        match staging.as_mut() {
            Some(staging) => {
                outcome.local(|| {
                    copy_into(
                        &mut staging.intermediate,
                        &self.stages[0].input,
                        src.as_slice(),
                    )
                });
                run_transition_and_stage(
                    outcome,
                    &self.initial_transition.forward,
                    &mut staging.intermediate,
                    &mut staging.transpose,
                    None,
                    0,
                    |source: &mut [R]| run_boundary(source),
                )?;
            }
            None => outcome.stage(0, || run_boundary(src.as_slice())),
        }
        self.run_forward_tail(outcome, intermediate, dst, transpose, |i, b| {
            same_type::c2c(self, i, RunDirection::Forward, b)
        })
    }

    /// Shared complex-to-real execution (`rfftn` inverse and `irfftn` forward).
    ///
    /// Runs every transverse inverse stage, collectively checks constrained DC
    /// and Nyquist planes before touching `dst`, then runs the real boundary.
    fn run_c2r<R: FftReal + TensorScalar>(
        &self,
        outcome: &mut StageOutcome<N>,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<R, N, M>,
        ws: &mut RealWorkspace<R, N, M>,
    ) -> Result<(), MpiFftError>
    where
        Complex<R>: Equivalence + TensorScalar,
    {
        let real = self.real();
        let MpiFftWorkspace {
            intermediate,
            transpose,
            staging,
            spectrum,
            ..
        } = ws;
        let intermediate = intermediate
            .as_mut()
            .expect("the agreed out-of-place preflight requires an intermediate");
        let spectrum = spectrum
            .as_mut()
            .expect("the agreed real preflight requires the spectrum statistics");
        let last = self.stages.len() - 1;
        let run_transverse_inverse = |outcome: &mut StageOutcome<N>,
                                      transition: &Transition<N, M>,
                                      intermediate: &mut ManyPencilArray<Complex<R>, N, M>,
                                      transpose: &mut TransposeWorkspace<Complex<R>>,
                                      slot: Option<usize>,
                                      idx: usize| {
            run_transition_and_stage(
                outcome,
                transition,
                intermediate,
                transpose,
                slot,
                idx,
                |data| {
                    same_type::c2c(
                        self,
                        idx,
                        RunDirection::Inverse,
                        StageBuffers::InPlace(data),
                    )
                },
            )
        };

        match real.orientation {
            Orientation::R2c if last > 0 => {
                outcome.stage(last, || {
                    write_stage_and_commit_layout(
                        intermediate,
                        &self.stages[last].output,
                        |target| {
                            same_type::c2c(
                                self,
                                last,
                                RunDirection::Inverse,
                                StageBuffers::Split(src.as_slice(), target),
                            )
                        },
                    )
                });
                for index in (1..self.transitions.len()).rev() {
                    run_transverse_inverse(
                        outcome,
                        &self.transitions[index].backward,
                        intermediate,
                        transpose,
                        Some(index),
                        index,
                    )?;
                }
                run_transition(
                    outcome,
                    &self.transitions[0].backward,
                    intermediate,
                    transpose,
                    Some(0),
                )?;
            }
            Orientation::R2c => {}
            Orientation::C2r => {
                outcome.local(|| copy_into(intermediate, &self.stages[0].input, src.as_slice()));
                if last > 0 {
                    run_transverse_inverse(
                        outcome,
                        &self.initial_transition.forward,
                        intermediate,
                        transpose,
                        None,
                        0,
                    )?;
                    for (index, step) in self.transitions.iter().enumerate() {
                        if index + 1 < last {
                            run_transverse_inverse(
                                outcome,
                                &step.forward,
                                intermediate,
                                transpose,
                                Some(index),
                                index + 1,
                            )?;
                        } else {
                            run_transition(
                                outcome,
                                &step.forward,
                                intermediate,
                                transpose,
                                Some(index),
                            )?;
                        }
                    }
                } else {
                    run_transition(
                        outcome,
                        &self.initial_transition.forward,
                        intermediate,
                        transpose,
                        None,
                    )?;
                }
            }
        }

        let direct_src = real.orientation == Orientation::R2c && last == 0;
        let view = if direct_src {
            None
        } else {
            match intermediate.active_view() {
                Ok(view) => Some(view),
                Err(error) => {
                    outcome.record(Err(map_array(error)));
                    None
                }
            }
        };
        let data = if direct_src {
            Some(src.as_slice())
        } else {
            view.as_ref().map(|v| v.as_slice())
        };
        self.check_spectrum(outcome, spectrum, data)?;
        let source = data.expect("the agreed spectrum check read the boundary view");
        let b_idx = real.orientation.boundary(self.stages.len());
        let b_fold = self.stages[b_idx].fold;
        let norm = self.fft_norm();
        match staging.as_mut() {
            None => outcome.stage(b_idx, || {
                irfft_folded(
                    &self.exec,
                    b_fold,
                    real.fold,
                    norm,
                    source,
                    dst.as_mut_slice(),
                )
            }),
            Some(staging) => {
                outcome.stage(0, || {
                    write_stage_and_commit_layout(
                        &mut staging.intermediate,
                        &real.pencil,
                        |target| irfft_folded(&self.exec, b_fold, real.fold, norm, source, target),
                    )
                });
                run_transition_into(
                    outcome,
                    &self.initial_transition.backward,
                    &staging.intermediate,
                    dst,
                    &mut staging.transpose,
                    None,
                )?;
            }
        }
        Ok(())
    }
}

fn preflight_real_extra<R, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    ws: &RealWorkspace<R, N, M>,
) -> Result<(), MpiFftError> {
    if ws.spectrum.is_none() {
        return Err(FftError::WorkspaceMismatch.into());
    }
    match (&ws.staging, core.real_staging()) {
        (None, false) => Ok(()),
        (Some(staging), true) => {
            let real = core.real();
            if staging.intermediate.extra_shape() != &core.extra_shape {
                return Err(FftError::WorkspaceMismatch.into());
            }
            validate_transpose_lengths(
                &staging.transpose,
                real.transpose_send_len,
                real.transpose_receive_len,
            )?;
            let active = staging.intermediate.active_pencil().map_err(map_array)?;
            if active.same_layout(core.input_pencil()) || active.same_layout(&real.pencil) {
                Ok(())
            } else {
                Err(FftError::WorkspaceMismatch.into())
            }
        }
        _ => Err(FftError::WorkspaceMismatch.into()),
    }
}

type RealBody<A, B, R, const N: usize, const M: usize> = fn(
    &UnifiedCore<N, M>,
    &mut StageOutcome<N>,
    &PencilArray<A, N, M>,
    &mut PencilArray<B, N, M>,
    &mut RealWorkspace<R, N, M>,
) -> Result<(), MpiFftError>;

fn execute_real<A, B, R, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    direction: RunDirection,
    src: &PencilArray<A, N, M>,
    dst: &mut PencilArray<B, N, M>,
    ws: &mut RealWorkspace<R, N, M>,
    run: MpiFftRunOptions,
    body: RealBody<A, B, R, N, M>,
) -> Result<MpiFftRunReport<N>, MpiFftError> {
    execute_out_of_place(
        core,
        direction,
        src,
        dst,
        ws,
        run,
        |ws| preflight_real_extra(core, ws),
        |outcome, src, dst, ws| body(core, outcome, src, dst, ws),
    )
}

fn real_workspace<R: FftReal, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
) -> Result<RealWorkspace<R, N, M>, MpiFftError> {
    let real = core.real();
    let extra = &core.extra_shape;
    let intermediate = core.empty_array(zero_complex::<R>())?;
    let transpose = core.transpose_workspace(zero_complex::<R>())?;
    let staging = if core.real_staging() {
        let pencils = registered_pencils([core.input_pencil(), &real.pencil].into_iter())?;
        Some(RealStaging {
            intermediate: ManyPencilArray::from_elem(pencils, 0, extra.clone(), R::zero())
                .map_err(map_array)?,
            transpose: TransposeWorkspace::from_vecs(
                initialized_vec(real.transpose_send_len, R::zero())?,
                initialized_vec(real.transpose_receive_len, R::zero())?,
            ),
        })
    } else {
        None
    };
    let spectrum = EndpointStatistics::new(
        extra.element_count(),
        real.plane_count(),
        real.relative,
        real.absolute,
    )?;
    Ok(MpiFftWorkspace {
        core: Arc::clone(core),
        intermediate: Some(intermediate),
        transpose,
        staging,
        spectrum: Some(spectrum),
    })
}

fn execute_real_many<A, B, R: FftReal, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    family: u64,
    direction: RunDirection,
    sources: &[PencilArray<A, N, M>],
    destinations: &mut [PencilArray<B, N, M>],
    workspace: &mut RealWorkspace<R, N, M>,
    run: &MpiFftRunOptions,
    body: RealBody<A, B, R, N, M>,
) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
    let mut state = (destinations, workspace);
    collections::run_members(
        core,
        family,
        direction,
        false,
        sources.len(),
        state.0.len(),
        *run,
        &mut state,
        |i, (d, ws)| {
            preflight_out_of_place(core, direction, &sources[i], &d[i], ws)?;
            preflight_real_extra(core, ws)
        },
        |i, (d, ws)| execute_real(core, direction, &sources[i], &mut d[i], ws, *run, body),
    )
}

macro_rules! impl_real_plan {
    (
        $in_ty:ty,
        $out_ty:ty,
        $orientation:expr,
        $family:expr,
        $fwd_body:ident,
        $inv_body:ident,
        $(#[$ctor_doc:meta])* $ctor:ident,
        $(#[$engine_doc:meta])* $ctor_engine:ident,
        $(#[$ws_doc:meta])* allocate_workspace,
        $(#[$fwd_doc:meta])* forward_into,
        $(#[$inv_doc:meta])* inverse_into,
        $(#[$f_many_doc:meta])* forward_many_into,
        $(#[$i_many_doc:meta])* inverse_many_into
    ) => {
        impl<R: FftReal + TensorScalar, const N: usize, const M: usize>
            MpiFftPlan<$in_ty, $out_ty, N, M>
        where
            Complex<R>: Equivalence + TensorScalar,
        {
            $(#[$ctor_doc])*
            pub fn $ctor(
                input: Arc<Pencil<N, M>>,
                extra: ExtraShape,
                options: &FftnOptions,
                layout: DistributedLayout,
            ) -> Result<Self, MpiFftError> {
                Self::$ctor_engine(input, extra, options, layout, Ok(CpuEngine::serial()))
            }

            $(#[$engine_doc])*
            pub fn $ctor_engine(
                input: Arc<Pencil<N, M>>,
                extra: ExtraShape,
                options: &FftnOptions,
                layout: DistributedLayout,
                engine: Result<CpuEngine, MpiFftError>,
            ) -> Result<Self, MpiFftError> {
                build_fft_core::<R, N, M>(
                    input,
                    extra,
                    options,
                    layout,
                    Some($orientation),
                    engine,
                    warm_real::<R, N, M>,
                )
                .map(Self::from_core)
            }

            $(#[$ws_doc])*
            pub fn allocate_workspace(
                &self,
            ) -> Result<MpiFftWorkspace<Complex<R>, N, M, R>, MpiFftError> {
                real_workspace::<R, N, M>(&self.core)
            }

            $(#[$fwd_doc])*
            pub fn forward_into(
                &self,
                src: &PencilArray<$in_ty, N, M>,
                dst: &mut PencilArray<$out_ty, N, M>,
                ws: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
                run: &MpiFftRunOptions,
            ) -> Result<MpiFftRunReport<N>, MpiFftError> {
                execute_real(&self.core, RunDirection::Forward, src, dst, ws, *run, UnifiedCore::$fwd_body::<R>)
            }

            $(#[$inv_doc])*
            pub fn inverse_into(
                &self,
                src: &PencilArray<$out_ty, N, M>,
                dst: &mut PencilArray<$in_ty, N, M>,
                ws: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
                run: &MpiFftRunOptions,
            ) -> Result<MpiFftRunReport<N>, MpiFftError> {
                execute_real(&self.core, RunDirection::Inverse, src, dst, ws, *run, UnifiedCore::$inv_body::<R>)
            }

            $(#[$f_many_doc])*
            pub fn forward_many_into(
                &self,
                sources: &[PencilArray<$in_ty, N, M>],
                destinations: &mut [PencilArray<$out_ty, N, M>],
                workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
                run: &MpiFftRunOptions,
            ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
                execute_real_many(&self.core, $family, RunDirection::Forward, sources, destinations, workspace, run, UnifiedCore::$fwd_body::<R>)
            }

            $(#[$i_many_doc])*
            pub fn inverse_many_into(
                &self,
                sources: &[PencilArray<$out_ty, N, M>],
                destinations: &mut [PencilArray<$in_ty, N, M>],
                workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
                run: &MpiFftRunOptions,
            ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
                execute_real_many(&self.core, $family, RunDirection::Inverse, sources, destinations, workspace, run, UnifiedCore::$inv_body::<R>)
            }
        }
    };
}

impl_real_plan! {
    R,
    Complex<R>,
    Orientation::R2c,
    collections::FAMILY_R2C,
    run_r2c,
    run_c2r,
    /// Collectively builds a distributed real-to-complex plan.
    ///
    /// `input` is the canonical real input pencil. [`FftnOptions::axes`]
    /// indexes the logical spatial axes as in [`MpiFftPlan::fftn`], and the
    /// last listed axis is the real axis: with an empty list every spatial
    /// axis is transformed and the real axis is `N - 1`. The output keeps the
    /// global shape except on the real axis, whose extent becomes `n / 2 + 1`
    /// for its real extent `n`. [`FftnOptions::shape`] must be `None`.
    ///
    /// The route localizes the real axis first and visits the other selected
    /// axes in ascending order; [`MpiFftPlan::output_pencil`] is the
    /// authoritative spectrum layout. [`FftNorm`] has the backend's meaning:
    /// [`FftNorm::Backward`] leaves `forward_into` unnormalized and divides
    /// `inverse_into` by the product of the selected real lengths,
    /// [`FftNorm::Forward`] does the opposite, and [`FftNorm::Ortho`] applies
    /// the reciprocal square root to both.
    ///
    /// # Example
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    /// use pencil_fft::{Complex, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI must not already be initialized");
    ///     let world = universe.world();
    ///     let result = {
    ///         let world_size = usize::try_from(world.size())?;
    ///         let topology = MpiTopology::<1>::new(&world, [world_size])?;
    ///         let input = Pencil::<2, 1>::new_default(topology, [4, 6 * world_size])?;
    ///         let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
    ///             input,
    ///             ExtraShape::scalar(),
    ///             &FftnOptions::default(),
    ///             DistributedLayout::default(),
    ///         )?;
    ///         // The last axis is the real axis, so the spectrum keeps n / 2 + 1 of it.
    ///         assert_eq!(plan.output_pencil().global_shape(), &[4, 3 * world_size + 1]);
    ///         let mut source = PencilArray::from_elem(
    ///             plan.input_pencil().clone(),
    ///             ExtraShape::scalar(),
    ///             1.0,
    ///         )?;
    ///         for (index, value) in source.as_mut_slice().iter_mut().enumerate() {
    ///             *value = index as f64;
    ///         }
    ///         let original = source.as_slice().to_vec();
    ///         let mut spectrum = PencilArray::from_elem(
    ///             plan.output_pencil().clone(),
    ///             ExtraShape::scalar(),
    ///             Complex::new(0.0, 0.0),
    ///         )?;
    ///         let mut workspace = plan.allocate_workspace()?;
    ///         let run = MpiFftRunOptions::default();
    ///         plan.forward_into(&source, &mut spectrum, &mut workspace, &run)?;
    ///         let mut restored = PencilArray::from_elem(
    ///             plan.input_pencil().clone(),
    ///             ExtraShape::scalar(),
    ///             0.0,
    ///         )?;
    ///         plan.inverse_into(&spectrum, &mut restored, &mut workspace, &run)?;
    ///         for (actual, expected) in restored.as_slice().iter().zip(&original) {
    ///             assert!((actual - expected).abs() < 1e-9);
    ///         }
    ///         Ok::<(), Box<dyn std::error::Error>>(())
    ///     };
    ///     result
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Unsupported`] when `shape` is set,
    /// [`MpiFftError::InvalidAxes`] or [`MpiFftError::DuplicateAxes`] for a
    /// rejected axis list, and the shared [`FftError`] variants for a
    /// descriptor mismatch, a rejected route or a failed local preparation.
    /// This call is collective: every rejection is agreed and returned on every
    /// rank.
    rfftn,
    /// Collectively builds a real-to-complex plan on the caller's own CPU
    /// engine.
    ///
    /// The contract is [`MpiFftPlan::rfftn`]'s, with the local stages' engine
    /// chosen by the caller. The engine is taken over, must be serial, and its
    /// provider kind, FFTW planning mode and FFTW thread count are agreed
    /// across ranks, exactly as for [`MpiFftPlan::fftn_with_engine`], which
    /// documents the engine contract in full.
    ///
    /// # Errors
    ///
    /// Returns the variants of [`MpiFftPlan::rfftn`], the [`MpiFftError`]
    /// variant that carries this rank's provider load failure (available with
    /// the `fftw` feature), and [`MpiFftError::Unsupported`] for a non-serial
    /// engine or an FFT provider this build cannot identify. This call is
    /// collective.
    rfftn_with_engine,
    /// Allocates a zero-initialized workspace for this plan.
    ///
    /// The workspace holds the complex route layouts and transpose buffers,
    /// real staging buffers if the input layout needs a transition before the
    /// real transform, and the spectrum-check buffers of `inverse_into`.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local layout registration or
    /// vector allocation. This call is noncollective, so the caller that does
    /// not handle the error must agree it with its peers before the next
    /// collective call.
    allocate_workspace,
    /// Runs the real-to-complex transform from `src` into `dst`.
    ///
    /// # Errors
    ///
    /// Returns the same variants as the complex plan's `forward_into`, with
    /// `dst` unspecified on every rank once a local stage or a transition
    /// fails. This call is collective.
    forward_into,
    /// Runs the complex-to-real transform from the spectrum `src` into `dst`.
    ///
    /// After the transverse inverse stages, every extra batch's DC plane and,
    /// for even real lengths, Nyquist plane must be finite. Each plane must
    /// satisfy either the absolute imaginary bound or the relative L2 bound
    /// across ranks. The backend ignores accepted endpoint imaginary parts.
    /// The final bin is unconstrained for odd lengths greater than one.
    /// At length one, it is the DC bin and is checked.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidSpectrum`] on every rank when a
    /// constrained bin is rejected, before `dst` is written; `src` is never
    /// modified and the workspace may have changed. Otherwise returns the same
    /// variants as [`MpiFftPlan::forward_into`]. This call is collective.
    inverse_into,
    /// Runs the real-to-complex transform of every source into the matching
    /// spectrum, sequentially, with one workspace.
    ///
    /// # Errors
    ///
    /// Returns the [`CollectionError`] variants of
    /// [`MpiFftPlan::forward_many_into`] in the complex plan, with this plan's
    /// own [`MpiFftError`] carried through [`CollectionError::Member`]. Every
    /// member is preflighted on every rank before the first write, so a
    /// rejecting member reports its index and leaves all arrays untouched. A
    /// member that panics is fail-stop and aborts the communicator. This call is
    /// collective.
    forward_many_into,
    /// Runs the complex-to-real transform of every spectrum into the matching
    /// real output, sequentially, with one workspace.
    ///
    /// # Errors
    ///
    /// Returns the [`CollectionError`] variants of
    /// [`MpiFftPlan::forward_many_into`], including
    /// [`MpiFftError::InvalidSpectrum`] through [`CollectionError::Member`] for
    /// a member whose constrained bins are rejected, which is agreed on every
    /// rank before that member's real output is written. This call is
    /// collective.
    inverse_many_into
}

impl_real_plan! {
    Complex<R>,
    R,
    Orientation::C2r,
    collections::FAMILY_C2R,
    run_c2r,
    run_r2c,
    /// Collectively builds a standalone distributed complex-to-real plan.
    ///
    /// `input` is the canonical complex input pencil. [`FftnOptions::axes`]
    /// indexes the logical spatial axes as in [`MpiFftPlan::fftn`], and the
    /// last listed axis is the real axis (`N - 1` for an empty list).
    /// [`FftnOptions::shape`] is required and gives the output length of every
    /// listed axis in the listed order: each transverse length equals its
    /// input extent, and the last one is the real length `n`, whose input
    /// extent must be `n / 2 + 1`. Giving `n` separates the two real lengths
    /// of one half-spectrum extent; no padding or cropping is supported.
    ///
    /// The route visits the transverse axes in descending order and expands
    /// the real axis last; [`MpiFftPlan::output_pencil`] is the authoritative
    /// real layout. `forward_into` is the complex-to-real direction, so
    /// [`FftNorm::Backward`] divides it by the product of the selected real
    /// lengths and leaves `inverse_into` unnormalized, [`FftNorm::Forward`]
    /// does the opposite, and [`FftNorm::Ortho`] applies the reciprocal square
    /// root to both.
    ///
    /// # Example
    ///
    /// Under the default normalization a unit zero-frequency bin yields
    /// `1 / (4 * 6 * world_size)` at every output point.
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    /// use pencil_fft::{Complex, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI must not already be initialized");
    ///     let world = universe.world();
    ///     let result = {
    ///         let world_size = usize::try_from(world.size())?;
    ///         let topology = MpiTopology::<1>::new(&world, [world_size])?;
    ///         let input = Pencil::<2, 1>::new_default(topology, [6 * world_size, 3])?;
    ///         // The real axis is listed last: axis 1, with n = 4 and 4 / 2 + 1 = 3 bins.
    ///         let options = FftnOptions::default()
    ///             .axes(vec![0, 1])
    ///             .shape(Some(vec![6 * world_size, 4]));
    ///         let plan = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn(
    ///             input,
    ///             ExtraShape::scalar(),
    ///             &options,
    ///             DistributedLayout::default(),
    ///         )?;
    ///         assert_eq!(plan.output_pencil().global_shape(), &[6 * world_size, 4]);
    ///         let mut spectrum = PencilArray::from_elem(
    ///             plan.input_pencil().clone(),
    ///             ExtraShape::scalar(),
    ///             Complex::new(0.0, 0.0),
    ///         )?;
    ///         if let Some(dc) = spectrum.get_global_mut(&[], [0, 0]) {
    ///             *dc = Complex::new(1.0, 0.0);
    ///         }
    ///         let mut real = PencilArray::from_elem(
    ///             plan.output_pencil().clone(),
    ///             ExtraShape::scalar(),
    ///             0.0,
    ///         )?;
    ///         let mut workspace = plan.allocate_workspace()?;
    ///         plan.forward_into(&spectrum, &mut real, &mut workspace, &MpiFftRunOptions::default())?;
    ///         let expected = 1.0 / (6 * world_size * 4) as f64;
    ///         for value in real.as_slice() {
    ///             assert!((value - expected).abs() < 1e-12);
    ///         }
    ///         Ok::<(), Box<dyn std::error::Error>>(())
    ///     };
    ///     result
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidShape`] when `shape` is missing, does not
    /// hold one length per listed axis, or has a zero real length,
    /// [`MpiFftError::Unsupported`] when it asks for padding or cropping,
    /// [`MpiFftError::InvalidAxes`] or [`MpiFftError::DuplicateAxes`] for a
    /// rejected axis list, and the shared [`FftError`] variants for a
    /// descriptor mismatch (including ranks that pass different real lengths
    /// for one half-spectrum extent), a rejected route or a failed local
    /// preparation. This call is collective: every rejection is agreed and
    /// returned on every rank.
    irfftn,
    /// Collectively builds a standalone complex-to-real plan on the caller's
    /// own CPU engine.
    ///
    /// The contract is [`MpiFftPlan::irfftn`]'s, with the local stages' engine
    /// chosen by the caller. The engine is taken over, must be serial, and its
    /// provider kind, FFTW planning mode and FFTW thread count are agreed
    /// across ranks, exactly as for [`MpiFftPlan::fftn_with_engine`], which
    /// documents the engine contract in full.
    ///
    /// # Errors
    ///
    /// Returns the variants of [`MpiFftPlan::irfftn`], the [`MpiFftError`]
    /// variant that carries this rank's provider load failure (available with
    /// the `fftw` feature), and [`MpiFftError::Unsupported`] for a non-serial
    /// engine or an FFT provider this build cannot identify. This call is
    /// collective.
    irfftn_with_engine,
    /// Allocates a zero-initialized workspace for this plan.
    ///
    /// The workspace holds the complex route layouts, the transpose buffers
    /// and the spectrum-check buffers of `forward_into`.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local layout registration or
    /// vector allocation. This call is noncollective, so the caller that does
    /// not handle the error must agree it with its peers before the next
    /// collective call.
    allocate_workspace,
    /// Runs the complex-to-real transform from `src` into `dst`.
    ///
    /// After the transverse inverse stages, every extra batch's DC plane and,
    /// for even real lengths, Nyquist plane must be finite. Each plane must
    /// satisfy either the absolute imaginary bound or the relative L2 bound
    /// across ranks. The backend ignores accepted endpoint imaginary parts.
    /// The final bin is unconstrained for odd lengths greater than one.
    /// At length one, it is the DC bin and is checked.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidSpectrum`] on every rank when a
    /// constrained bin is rejected, before `dst` is written; `src` is never
    /// modified and the workspace may have changed. Otherwise returns the same
    /// variants as the complex plan's `forward_into`, with `dst` unspecified
    /// on every rank once a local stage or a transition fails. This call is
    /// collective.
    forward_into,
    /// Runs the real-to-complex transform from the real `src` into `dst`.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`MpiFftPlan::forward_into`] except
    /// [`MpiFftError::InvalidSpectrum`], with `dst` unspecified on every rank
    /// once a local stage or a transition fails. This call is collective.
    inverse_into,
    /// Runs the complex-to-real transform of every spectrum into the matching
    /// real output, sequentially, with one workspace.
    ///
    /// # Errors
    ///
    /// Returns the [`CollectionError`] variants of
    /// [`MpiFftPlan::forward_many_into`] in the complex plan, including
    /// [`MpiFftError::InvalidSpectrum`] through [`CollectionError::Member`] for a
    /// member whose constrained bins are rejected, which is agreed on every rank
    /// before that member's real output is written. This call is collective.
    forward_many_into,
    /// Runs the real-to-complex transform of every source into the matching
    /// spectrum, sequentially, with one workspace.
    ///
    /// # Errors
    ///
    /// Returns the [`CollectionError`] variants of
    /// [`MpiFftPlan::forward_many_into`], with this plan's own [`MpiFftError`]
    /// carried through [`CollectionError::Member`]. This call is collective.
    inverse_many_into
}
