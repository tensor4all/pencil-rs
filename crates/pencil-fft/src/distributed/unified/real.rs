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
    exec: &mut LocalExec<'_>,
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
    op(exec.executor, &view, exec.engine, write).map_err(map_backend)
}

fn rfft_folded<R: FftReal + TensorScalar>(
    exec: &mut LocalExec<'_>,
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
    exec: &mut LocalExec<'_>,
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
    exec: &mut LocalExec<'_>,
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
                    layout.as_ref(),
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
        engine: &mut CpuEngine,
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
                engine,
                |target, engine| {
                    self.with_local(engine, |exec| {
                        rfft_folded(exec, real.fold, boundary.fold, norm, src.as_slice(), target)
                    })
                },
                |i, data, engine| {
                    same_type::c2c(
                        self,
                        i,
                        RunDirection::Forward,
                        StageBuffers::InPlace(data),
                        engine,
                    )
                },
            );
        }
        let mut run_boundary = |source: &[R], engine: &mut CpuEngine| {
            if last == 0 {
                self.with_local(engine, |exec| {
                    rfft_folded(
                        exec,
                        real.fold,
                        boundary.fold,
                        norm,
                        source,
                        dst.as_mut_slice(),
                    )
                })
            } else {
                write_stage_and_commit_layout(intermediate, &boundary.output, |target| {
                    self.with_local(engine, |exec| {
                        rfft_folded(exec, real.fold, boundary.fold, norm, source, target)
                    })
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
                    engine,
                    |source: &mut [R], engine| run_boundary(source, engine),
                )?;
            }
            None => outcome.stage(0, || run_boundary(src.as_slice(), engine)),
        }
        self.run_forward_tail(
            outcome,
            intermediate,
            dst,
            transpose,
            engine,
            |i, b, engine| same_type::c2c(self, i, RunDirection::Forward, b, engine),
        )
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
        engine: &mut CpuEngine,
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
                                      idx: usize,
                                      engine: &mut CpuEngine| {
            run_transition_and_stage(
                outcome,
                transition,
                intermediate,
                transpose,
                slot,
                idx,
                engine,
                |data, engine| {
                    same_type::c2c(
                        self,
                        idx,
                        RunDirection::Inverse,
                        StageBuffers::InPlace(data),
                        engine,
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
                                engine,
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
                        engine,
                    )?;
                }
                run_transition(
                    outcome,
                    &self.transitions[0].backward,
                    intermediate,
                    transpose,
                    Some(0),
                    engine,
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
                        engine,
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
                                engine,
                            )?;
                        } else {
                            run_transition(
                                outcome,
                                &step.forward,
                                intermediate,
                                transpose,
                                Some(index),
                                engine,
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
                        engine,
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
                self.with_local(engine, |exec| {
                    irfft_folded(exec, b_fold, real.fold, norm, source, dst.as_mut_slice())
                })
            }),
            Some(staging) => {
                outcome.stage(0, || {
                    write_stage_and_commit_layout(
                        &mut staging.intermediate,
                        &real.pencil,
                        |target| {
                            self.with_local(engine, |exec| {
                                irfft_folded(exec, b_fold, real.fold, norm, source, target)
                            })
                        },
                    )
                });
                run_transition_into(
                    outcome,
                    &self.initial_transition.backward,
                    &staging.intermediate,
                    dst,
                    &mut staging.transpose,
                    None,
                    engine,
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
    &mut CpuEngine,
) -> Result<(), MpiFftError>;

fn execute_real<A, B, R, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    direction: RunDirection,
    src: &PencilArray<A, N, M>,
    dst: &mut PencilArray<B, N, M>,
    ws: &mut RealWorkspace<R, N, M>,
    run: MpiFftRunOptions,
    engine: &mut CpuEngine,
    body: RealBody<A, B, R, N, M>,
) -> Result<MpiFftRunReport<N>, MpiFftError> {
    execute_out_of_place(
        core,
        direction,
        src,
        dst,
        ws,
        run,
        engine,
        |ws| preflight_real_extra(core, ws),
        |outcome, src, dst, ws, engine| body(core, outcome, src, dst, ws, engine),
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
    engine: &mut CpuEngine,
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
        engine,
        &mut state,
        |i, (d, ws)| {
            preflight_out_of_place(core, direction, &sources[i], &d[i], ws)?;
            preflight_real_extra(core, ws)
        },
        |i, (d, ws), engine| {
            execute_real(
                core,
                direction,
                &sources[i],
                &mut d[i],
                ws,
                *run,
                engine,
                body,
            )
        },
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
                engine: Result<&mut CpuEngine, MpiFftError>,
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
                engine: &mut CpuEngine,
            ) -> Result<MpiFftRunReport<N>, MpiFftError> {
                execute_real(&self.core, RunDirection::Forward, src, dst, ws, *run, engine, UnifiedCore::$fwd_body::<R>)
            }

            $(#[$inv_doc])*
            pub fn inverse_into(
                &self,
                src: &PencilArray<$out_ty, N, M>,
                dst: &mut PencilArray<$in_ty, N, M>,
                ws: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
                run: &MpiFftRunOptions,
                engine: &mut CpuEngine,
            ) -> Result<MpiFftRunReport<N>, MpiFftError> {
                execute_real(&self.core, RunDirection::Inverse, src, dst, ws, *run, engine, UnifiedCore::$inv_body::<R>)
            }

            $(#[$f_many_doc])*
            pub fn forward_many_into(
                &self,
                sources: &[PencilArray<$in_ty, N, M>],
                destinations: &mut [PencilArray<$out_ty, N, M>],
                workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
                run: &MpiFftRunOptions,
                engine: &mut CpuEngine,
            ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
                execute_real_many(&self.core, $family, RunDirection::Forward, sources, destinations, workspace, run, engine, UnifiedCore::$fwd_body::<R>)
            }

            $(#[$i_many_doc])*
            pub fn inverse_many_into(
                &self,
                sources: &[PencilArray<$out_ty, N, M>],
                destinations: &mut [PencilArray<$in_ty, N, M>],
                workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
                run: &MpiFftRunOptions,
                engine: &mut CpuEngine,
            ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
                execute_real_many(&self.core, $family, RunDirection::Inverse, sources, destinations, workspace, run, engine, UnifiedCore::$inv_body::<R>)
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
    /// Collectively builds a distributed real-to-complex plan using the
    /// caller-owned `engine` (borrowed only during construction and warm-up).
    ///
    /// `input` is the canonical real pencil; [`FftnOptions::axes`] resolves as
    /// in [`MpiFftPlan::fftn`] with the last listed axis (`N - 1` if empty) as
    /// the real axis (localized first, reducing output extent `n -> n / 2 + 1`;
    /// transverse axes follow in ascending order; `shape` must be `None`).
    /// [`FftNorm::Backward`] divides `inverse_into` by the selected real-length
    /// product, [`FftNorm::Forward`] divides `forward_into`, and
    /// [`FftNorm::Ortho`] divides both by its square root.
    ///
    /// # Example
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    /// use pencil_fft::{Complex, CpuEngine, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI must not already be initialized");
    ///     let world = universe.world();
    ///     let ranks = usize::try_from(world.size())?;
    ///     let topology = MpiTopology::<1>::new(&world, [ranks])?;
    ///     let input = Pencil::<2, 1>::new_default(topology, [4, 6 * ranks])?;
    ///     let extra = ExtraShape::scalar();
    ///     let mut engine = CpuEngine::serial();
    ///     let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
    ///         input, extra.clone(), &FftnOptions::default(), DistributedLayout::default(), Ok(&mut engine),
    ///     )?;
    ///     assert_eq!(plan.output_pencil().global_shape(), &[4, 3 * ranks + 1]);
    ///     let mut src = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 1.0)?;
    ///     for (i, v) in src.as_mut_slice().iter_mut().enumerate() { *v = i as f64; }
    ///     let orig = src.as_slice().to_vec();
    ///     let mut spec = PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), Complex::new(0.0, 0.0))?;
    ///     let mut out = PencilArray::from_elem(plan.input_pencil().clone(), extra, 0.0)?;
    ///     let (mut ws, run) = (plan.allocate_workspace()?, MpiFftRunOptions::default());
    ///     plan.forward_into(&src, &mut spec, &mut ws, &run, &mut engine)?;
    ///     plan.inverse_into(&spec, &mut out, &mut ws, &run, &mut engine)?;
    ///     for (a, e) in out.as_slice().iter().zip(&orig) { assert!((a - e).abs() < 1e-9); }
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftError::Unsupported`] when `shape` is set,
    /// [`MpiFftError::InvalidAxes`] or [`MpiFftError::DuplicateAxes`] for bad
    /// axes, [`MpiFftError::BrokenEngine`] for a broken engine,
    /// [`MpiFftError::Unsupported`] for unknown providers or dual thread pools,
    /// this rank's engine setup error (with `fftw`), [`MpiFftError::Backend`]
    /// on stage warm-up failure, and [`FftError`] variants for descriptor,
    /// route, or preparation failures.
    rfftn,
    /// Noncollectively allocates a zero-initialized workspace (complex route,
    /// optional real staging, and C2R spectrum-check buffers).
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] on local layout/allocation failure (agree
    /// unhandled errors across ranks before the next collective).
    allocate_workspace,
    /// Collectively runs the real-to-complex transform from `src` into `dst`.
    ///
    /// # Errors
    ///
    /// Collectively returns complex `forward_into`'s error variants (`dst` is
    /// unspecified on stage or transition failure).
    forward_into,
    /// Collectively runs the complex-to-real transform from `src` into `dst`.
    ///
    /// Checks each batch's DC plane (including `n == 1`) and even-length
    /// Nyquist plane for finiteness and absolute/relative L2 imaginary bounds
    /// after transverse inverse stages (odd `n > 1` leaves the last bin unconstrained).
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftError::InvalidSpectrum`] before `dst` is
    /// written (`src` unchanged; workspace may change), or [`MpiFftPlan::forward_into`]'s errors.
    inverse_into,
    /// Collectively runs `forward_into` sequentially across `(sources, destinations)`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`CollectionError`] variants as in complex
    /// [`MpiFftPlan::forward_many_into`] (preflight preserves all arrays;
    /// panics abort the communicator).
    forward_many_into,
    /// Collectively runs `inverse_into` sequentially across `(sources, destinations)`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`CollectionError`] variants as in
    /// [`MpiFftPlan::forward_many_into`], reporting [`MpiFftError::InvalidSpectrum`]
    /// via [`CollectionError::Member`] before writing that member's real output.
    inverse_many_into
}

impl_real_plan! {
    Complex<R>,
    R,
    Orientation::C2r,
    collections::FAMILY_C2R,
    run_c2r,
    run_r2c,
    /// Collectively builds a standalone distributed complex-to-real plan using
    /// the caller-owned `engine` (borrowed only during construction and warm-up).
    ///
    /// `input` is the canonical complex pencil; [`FftnOptions::axes`] lists the
    /// real axis last (`N - 1` if empty), and [`FftnOptions::shape`] is
    /// required with matching transverse extents plus the final real length `n`
    /// (`input` extent `n / 2 + 1`, no padding/cropping). Visits transverse
    /// axes in descending order and expands the real axis last (`forward_into`
    /// is C2R: [`FftNorm::Backward`] divides `forward_into`, `Forward` divides
    /// `inverse_into`, `Ortho` divides both by the square root).
    ///
    /// # Example
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    /// use pencil_fft::{Complex, CpuEngine, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI must not already be initialized");
    ///     let world = universe.world();
    ///     let ranks = usize::try_from(world.size())?;
    ///     let topology = MpiTopology::<1>::new(&world, [ranks])?;
    ///     let input = Pencil::<2, 1>::new_default(topology, [6 * ranks, 3])?;
    ///     let opts = FftnOptions::default().axes(vec![0, 1]).shape(Some(vec![6 * ranks, 4]));
    ///     let extra = ExtraShape::scalar();
    ///     let mut engine = CpuEngine::serial();
    ///     let plan = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn(
    ///         input, extra.clone(), &opts, DistributedLayout::default(), Ok(&mut engine),
    ///     )?;
    ///     assert_eq!(plan.output_pencil().global_shape(), &[6 * ranks, 4]);
    ///     let mut spec = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), Complex::new(0.0, 0.0))?;
    ///     if let Some(dc) = spec.get_global_mut(&[], [0, 0]) { *dc = Complex::new(1.0, 0.0); }
    ///     let mut real = PencilArray::from_elem(plan.output_pencil().clone(), extra, 0.0)?;
    ///     let mut ws = plan.allocate_workspace()?;
    ///     plan.forward_into(&spec, &mut real, &mut ws, &MpiFftRunOptions::default(), &mut engine)?;
    ///     let expected = 1.0 / (6 * ranks * 4) as f64;
    ///     for v in real.as_slice() { assert!((v - expected).abs() < 1e-12); }
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftError::InvalidShape`] for missing,
    /// wrong-length, or zero-real-length `shape`, [`MpiFftError::Unsupported`]
    /// for padded/cropped shapes, [`MpiFftError::InvalidAxes`] or
    /// [`MpiFftError::DuplicateAxes`] for bad axes, [`MpiFftError::BrokenEngine`]
    /// for a broken engine, [`MpiFftError::Unsupported`] for unknown providers
    /// or dual thread pools, this rank's engine setup error (with `fftw`),
    /// [`MpiFftError::Backend`] on stage warm-up failure, and [`FftError`]
    /// variants for descriptor (including real-length disagreement), route, or
    /// preparation failures.
    irfftn,
    /// Noncollectively allocates a zero-initialized workspace (complex route,
    /// transpose, and `forward_into` spectrum-check buffers).
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] on local layout/allocation failure (agree
    /// unhandled errors across ranks before the next collective).
    allocate_workspace,
    /// Collectively runs the complex-to-real transform from `src` into `dst`,
    /// checking DC (including `n == 1`) and even-length Nyquist planes after
    /// transverse inverse stages.
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftError::InvalidSpectrum`] before `dst` is
    /// written (`src` unchanged; workspace may change), or complex
    /// `forward_into`'s errors (`dst` unspecified on stage/transition failure).
    forward_into,
    /// Collectively runs the real-to-complex transform from `src` into `dst`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftPlan::forward_into`]'s errors (excluding
    /// [`MpiFftError::InvalidSpectrum`]; `dst` unspecified on stage or
    /// transition failure).
    inverse_into,
    /// Collectively runs `forward_into` sequentially across `(sources, destinations)`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`CollectionError`] variants as in complex
    /// [`MpiFftPlan::forward_many_into`], reporting [`MpiFftError::InvalidSpectrum`]
    /// via [`CollectionError::Member`] before writing that member's real output.
    forward_many_into,
    /// Collectively runs `inverse_into` sequentially across `(sources, destinations)`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`CollectionError`] variants as in [`MpiFftPlan::forward_many_into`].
    inverse_many_into
}
