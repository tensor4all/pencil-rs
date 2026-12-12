//! Real-to-complex and standalone complex-to-real plans.
//!
//! Both families share one boundary stage that changes the element type, and
//! the complex stages and transitions of the complex plan. The construction
//! orientation only decides which endpoint the caller supplies, where the
//! boundary sits in the route and which direction is `forward_into`; the local
//! operations follow the mathematical direction. Real to complex runs `rfft`
//! on the boundary and `fft` on the complex stages, and complex to real runs
//! `ifft` on the complex stages and `irfft` on the boundary, both with the
//! plan's [`FftNorm`].
//!
//! Complex to real checks the constrained spectrum bins on every rank after
//! the transverse inverse stages and before anything writes the real side.

use std::sync::Arc;

use mpi::datatype::Equivalence;
use pencil_array::{
    ExtraShape, ManyPencilArray, Pencil, PencilArray, PencilArrayView, TransposeWorkspace,
};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftNorm, FftnOptions};
use tenferro_tensor::{Dest, TensorScalar, TypedTensorView, TypedTensorViewMut, TypedTensorWrite};

use super::{
    Fold, LocalExec, MpiFftError, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace,
    Orientation, RealBoundary, RealStaging, RequestedBoundary, RouteParts, RunDirection,
    StageOutcome, UnifiedCore, UnifiedStage, Warm, agree_run, build_fft_core, collections,
    copy_into, copy_out, map_array, map_backend, preflight_out_of_place, run_transition,
    run_transition_and_stage, stage_in_place, stage_into, stage_options,
    validate_transpose_lengths, write_stage_and_commit_layout,
};
use crate::distributed::CollectionError;
use crate::distributed::r2c::{
    endpoint_tolerances, for_each_boundary_endpoint_ref, normalization_depth,
    validate_boundary_endpoint_layout,
};
use crate::distributed::{
    AxisSelection, C2cTransition, DistributedLayout, EndpointStatistics, FftError, agree_result,
    collective_valid, initialized_vec, registered_pencils, zero_complex,
};
use crate::{Complex, FftReal};

/// The workspace of a real plan.
type RealWorkspace<R, const N: usize, const M: usize> = MpiFftWorkspace<Complex<R>, N, M, R>;

impl Orientation {
    /// The index of the boundary stage in a route of `stage_count` stages.
    fn boundary(self, stage_count: usize) -> usize {
        match self {
            Orientation::R2c => 0,
            Orientation::C2r => stage_count - 1,
        }
    }
}

impl<const N: usize, const M: usize> RealBoundary<N, M> {
    /// The constrained endpoint planes: DC, plus Nyquist for an even length.
    fn plane_count(&self) -> usize {
        if self.n.is_multiple_of(2) { 2 } else { 1 }
    }
}

/// Checks the boundary of a real route and derives its spectrum tolerances.
///
/// The real side keeps the complex side's decomposition and permutation, so
/// the two folds share their leading and trailing extents and differ only in
/// the line: `n` on the real side and `n / 2 + 1` on the complex side.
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
        || line != n / 2 + 1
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

    // The legacy C2R tolerance model: the relative bound and the normalized
    // absolute bound grow with the transverse depth, and the absolute bound
    // follows the actual normalization of the transverse inverse stages.
    let shape = *pencil.global_shape();
    let selection = AxisSelection { mask };
    let (relative, inverse_absolute) =
        endpoint_tolerances::<R>(normalization_depth(shape, selection, axis));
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
    let options = stage_options(norm);
    let view =
        TypedTensorView::from_slice(real.dims, real.strides()?, 0, source).map_err(map_backend)?;
    let target = TypedTensorViewMut::from_slice(complex.dims, complex.strides()?, 0, destination)
        .map_err(map_backend)?;
    let write = Dest::overwrite(TypedTensorWrite::from_view(target).into_tensor_write());
    exec.with(|executor, engine| executor.rfft_into(&view, &options, engine, write))
        .map_err(map_backend)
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
    let options = stage_options(norm).n(Some(real.dims[1]));
    let view = TypedTensorView::from_slice(complex.dims, complex.strides()?, 0, source)
        .map_err(map_backend)?;
    let target = TypedTensorViewMut::from_slice(real.dims, real.strides()?, 0, destination)
        .map_err(map_backend)?;
    let write = Dest::overwrite(TypedTensorWrite::from_view(target).into_tensor_write());
    exec.with(|executor, engine| executor.irfft_into(&view, &options, engine, write))
        .map_err(map_backend)
}

/// Runs the boundary from the real side to the complex side.
fn boundary_rfft<R: FftReal + TensorScalar, const N: usize, const M: usize>(
    exec: &LocalExec,
    real: &RealBoundary<N, M>,
    stage: &UnifiedStage<N, M>,
    norm: FftNorm,
    source: &[R],
    destination: &mut [Complex<R>],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    #[cfg(test)]
    if super::consume_stage_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    if real.fold.len()? != source.len() || stage.fold.len()? != destination.len() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.is_empty() {
        return Ok(());
    }
    rfft_folded(exec, real.fold, stage.fold, norm, source, destination)
}

/// Runs the boundary from the complex side to the real side.
fn boundary_irfft<R: FftReal + TensorScalar, const N: usize, const M: usize>(
    exec: &LocalExec,
    real: &RealBoundary<N, M>,
    stage: &UnifiedStage<N, M>,
    norm: FftNorm,
    source: &[Complex<R>],
    destination: &mut [R],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    #[cfg(test)]
    if super::consume_stage_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.len()? != source.len() || real.fold.len()? != destination.len() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.is_empty() {
        return Ok(());
    }
    irfft_folded(exec, stage.fold, real.fold, norm, source, destination)
}

/// Primes the backend's plan and schedule caches and scratch pool with the
/// route's local calls in both directions. The warm-up uses plan-owned buffers.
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
    let mut required = 0usize;
    for stage in stages {
        required = required.max(stage.fold.len()?);
    }
    if required == 0 {
        return Ok(());
    }
    let mut buffer = initialized_vec(required, zero_complex::<R>())?;
    let mut destination = initialized_vec(required, zero_complex::<R>())?;
    let mut real_buffer = initialized_vec(real.fold.len()?, R::zero())?;
    for direction in [RunDirection::Forward, RunDirection::Inverse] {
        for (index, stage) in stages.iter().enumerate() {
            if index != boundary {
                let len = stage.fold.len()?;
                stage_in_place(exec, stage, direction, norm, &mut buffer[..len])?;
            }
        }
    }
    // An R2C route with transverse axes ends in a complex stage, which is the
    // only complex `_into` call: forward writes the destination, and inverse
    // reads the caller's spectrum.
    let last = stages.len() - 1;
    if boundary != last {
        let stage = &stages[last];
        let len = stage.fold.len()?;
        for direction in [RunDirection::Forward, RunDirection::Inverse] {
            stage_into(
                exec,
                stage,
                direction,
                norm,
                &buffer[..len],
                &mut destination[..len],
            )?;
        }
    }
    let stage = &stages[boundary];
    if stage.fold.is_empty() {
        return Ok(());
    }
    if real.n == 1 {
        // The pinned backend drops a released pool buffer of capacity one,
        // which is exactly the per-line real and spectrum slab of a length-one
        // real axis, so every call would allocate it again. A length-4
        // transform on the same engine first leaves larger slabs, the
        // best-fit checkout lends them to the length-one lines, and those are
        // retained.
        let real_seed = Fold { dims: [1, 4, 1] };
        let complex_seed = Fold { dims: [1, 3, 1] };
        let mut seed_real = [R::zero(); 4];
        let mut seed_complex = [zero_complex::<R>(); 3];
        rfft_folded(
            exec,
            real_seed,
            complex_seed,
            norm,
            &seed_real,
            &mut seed_complex,
        )?;
        irfft_folded(
            exec,
            complex_seed,
            real_seed,
            norm,
            &seed_complex,
            &mut seed_real,
        )?;
    }
    let len = stage.fold.len()?;
    boundary_rfft(exec, real, stage, norm, &real_buffer, &mut buffer[..len])?;
    boundary_irfft(exec, real, stage, norm, &buffer[..len], &mut real_buffer)
}

impl<const N: usize, const M: usize> UnifiedCore<N, M> {
    fn real(&self) -> &RealBoundary<N, M> {
        self.real.as_ref().expect("a real plan has a real boundary")
    }

    /// Whether an R2C plan moves its real data before the boundary.
    fn real_staging(&self) -> bool {
        self.real
            .as_ref()
            .is_some_and(|real| real.orientation == Orientation::R2c)
            && !matches!(self.initial_transition.forward, C2cTransition::Identity)
    }

    /// Agrees the run so far, then checks the constrained bins of the complex
    /// side of the boundary on every rank.
    ///
    /// If a local stage failed, all ranks return before the statistics
    /// reductions. The failing rank keeps its error and peers get
    /// [`FftError::CollectivePreconditionFailed`].
    ///
    /// `data` is `None` when this rank could not borrow the boundary view; the
    /// caller has recorded that error in `outcome`.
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
        let prepared = batch_count
            .checked_mul(local_len)
            .filter(|&required| required == data.len())
            .ok_or(FftError::PreparationFailed)
            .and_then(|_| {
                validate_boundary_endpoint_layout(local_len, local_len, line, 0, stride, real.n)
            });
        agree_result(communicator, prepared.map_err(MpiFftError::from))?;

        statistics.invalid = false;
        statistics.reduce_chunks(
            communicator,
            batch_count,
            data,
            local_len,
            |values, visit| {
                for_each_boundary_endpoint_ref(
                    values,
                    local_len,
                    line,
                    0,
                    stride,
                    real.n,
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

    /// R2C `forward_into`: the real staging transition, the boundary, then
    /// the complex stages front to back.
    fn r2c_forward<R: FftReal + TensorScalar>(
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
        let boundary = &self.stages[0];
        let last = self.stages.len() - 1;
        let fft = self.fft();
        let exec = &fft.exec;
        let norm = fft.norm;
        // An R2C route with transverse axes ends in a complex stage, so the
        // boundary writes through the intermediate and commits its complex
        // layout. The commit failure is recorded rather than raised here, so
        // it cannot keep one rank out of the transport that follows.
        let mut run_boundary = |source: &[R]| {
            if last == 0 {
                boundary_rfft(exec, real, boundary, norm, source, dst.as_mut_slice())
            } else {
                write_stage_and_commit_layout(intermediate, &boundary.output, |target| {
                    boundary_rfft(exec, real, boundary, norm, source, target)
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
            // The real axis is already local in the caller's layout when
            // nothing is staged, so the boundary reads the caller's slice.
            None => outcome.stage(0, || run_boundary(src.as_slice())),
        }
        for (index, step) in self.transitions.iter().enumerate() {
            let stage = &self.stages[index + 1];
            if index + 1 == last {
                run_transition_and_stage(
                    outcome,
                    &step.forward,
                    intermediate,
                    transpose,
                    Some(index),
                    last,
                    |source| {
                        stage_into(
                            exec,
                            stage,
                            RunDirection::Forward,
                            norm,
                            source,
                            dst.as_mut_slice(),
                        )
                    },
                )?;
            } else {
                run_transition_and_stage(
                    outcome,
                    &step.forward,
                    intermediate,
                    transpose,
                    Some(index),
                    index + 1,
                    |data| stage_in_place(exec, stage, RunDirection::Forward, norm, data),
                )?;
            }
        }
        Ok(())
    }

    /// R2C `inverse_into`: the complex stages back to front, the spectrum
    /// check, the boundary, then the real staging transition.
    fn r2c_inverse<R: FftReal + TensorScalar>(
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
        let fft = self.fft();
        let exec = &fft.exec;
        let norm = fft.norm;
        let last = self.stages.len() - 1;
        if last > 0 {
            let stage = &self.stages[last];
            outcome.stage(last, || {
                write_stage_and_commit_layout(intermediate, &stage.output, |target| {
                    stage_into(
                        exec,
                        stage,
                        RunDirection::Inverse,
                        norm,
                        src.as_slice(),
                        target,
                    )
                })
            });
            for index in (0..self.transitions.len()).rev() {
                // The last backward transition lands on the boundary's complex
                // side, whose inverse transform follows the spectrum check, so
                // it has no local stage to overlap with.
                if index > 0 {
                    let stage = &self.stages[index];
                    run_transition_and_stage(
                        outcome,
                        &self.transitions[index].backward,
                        intermediate,
                        transpose,
                        Some(index),
                        index,
                        |data| stage_in_place(exec, stage, RunDirection::Inverse, norm, data),
                    )?;
                } else {
                    run_transition(
                        outcome,
                        &self.transitions[index].backward,
                        intermediate,
                        transpose,
                        Some(index),
                    )?;
                }
            }
        }
        // Without transverse stages the caller's spectrum is the complex side
        // of the boundary.
        let view = if last > 0 {
            boundary_view(outcome, intermediate)
        } else {
            None
        };
        let data = match &view {
            Some(view) => Some(view.as_slice()),
            None if last == 0 => Some(src.as_slice()),
            None => None,
        };
        self.check_spectrum(outcome, spectrum, data)?;
        let source = data.expect("the agreed spectrum check read the boundary view");
        let boundary = &self.stages[0];
        match staging.as_mut() {
            None => outcome.stage(0, || {
                boundary_irfft(
                    &self.fft().exec,
                    real,
                    boundary,
                    self.fft().norm,
                    source,
                    dst.as_mut_slice(),
                )
            }),
            Some(staging) => {
                outcome.stage(0, || {
                    write_stage_and_commit_layout(
                        &mut staging.intermediate,
                        &real.pencil,
                        |target| {
                            boundary_irfft(
                                &self.fft().exec,
                                real,
                                boundary,
                                self.fft().norm,
                                source,
                                target,
                            )
                        },
                    )
                });
                run_transition(
                    outcome,
                    &self.initial_transition.backward,
                    &mut staging.intermediate,
                    &mut staging.transpose,
                    None,
                )?;
                outcome.local(|| copy_out(&staging.intermediate, dst.as_mut_slice()));
            }
        }
        Ok(())
    }

    /// Standalone C2R `forward_into`: the complex stages front to back, the
    /// spectrum check, then the boundary into the caller's real output.
    fn c2r_forward<R: FftReal + TensorScalar>(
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
            spectrum,
            ..
        } = ws;
        let intermediate = intermediate
            .as_mut()
            .expect("the agreed out-of-place preflight requires an intermediate");
        let spectrum = spectrum
            .as_mut()
            .expect("the agreed real preflight requires the spectrum statistics");
        let fft = self.fft();
        let exec = &fft.exec;
        let norm = fft.norm;
        let last = self.stages.len() - 1;
        outcome.local(|| copy_into(intermediate, &self.stages[0].input, src.as_slice()));
        if last > 0 {
            run_transition_and_stage(
                outcome,
                &self.initial_transition.forward,
                intermediate,
                transpose,
                None,
                0,
                |data| stage_in_place(exec, &self.stages[0], RunDirection::Inverse, norm, data),
            )?;
        } else {
            // The only stage is the boundary, which follows the spectrum check.
            run_transition(
                outcome,
                &self.initial_transition.forward,
                intermediate,
                transpose,
                None,
            )?;
        }
        for (index, step) in self.transitions.iter().enumerate() {
            // The last transition lands on the boundary's complex side, whose
            // transform follows the spectrum check.
            if index + 1 < last {
                let stage = &self.stages[index + 1];
                run_transition_and_stage(
                    outcome,
                    &step.forward,
                    intermediate,
                    transpose,
                    Some(index),
                    index + 1,
                    |data| stage_in_place(exec, stage, RunDirection::Inverse, norm, data),
                )?;
            } else {
                run_transition(outcome, &step.forward, intermediate, transpose, Some(index))?;
            }
        }
        let view = boundary_view(outcome, intermediate);
        let data = view.as_ref().map(|view| view.as_slice());
        self.check_spectrum(outcome, spectrum, data)?;
        let source = data.expect("the agreed spectrum check read the boundary view");
        outcome.stage(last, || {
            boundary_irfft(
                &self.fft().exec,
                real,
                &self.stages[last],
                self.fft().norm,
                source,
                dst.as_mut_slice(),
            )
        });
        Ok(())
    }

    /// Standalone C2R `inverse_into`: the boundary from the caller's real
    /// input, then the complex stages back to front.
    fn c2r_inverse<R: FftReal + TensorScalar>(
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
            ..
        } = ws;
        let intermediate = intermediate
            .as_mut()
            .expect("the agreed out-of-place preflight requires an intermediate");
        let fft = self.fft();
        let exec = &fft.exec;
        let norm = fft.norm;
        let last = self.stages.len() - 1;
        let boundary = &self.stages[last];
        outcome.stage(last, || {
            write_stage_and_commit_layout(intermediate, &boundary.output, |target| {
                boundary_rfft(exec, real, boundary, norm, src.as_slice(), target)
            })
        });
        for index in (0..self.transitions.len()).rev() {
            let stage = &self.stages[index];
            run_transition_and_stage(
                outcome,
                &self.transitions[index].backward,
                intermediate,
                transpose,
                Some(index),
                index,
                |data| stage_in_place(exec, stage, RunDirection::Forward, norm, data),
            )?;
        }
        run_transition(
            outcome,
            &self.initial_transition.backward,
            intermediate,
            transpose,
            None,
        )?;
        outcome.local(|| copy_out(intermediate, dst.as_mut_slice()));
        Ok(())
    }
}

/// Borrows the active layout of `intermediate`, recording a failure in
/// `outcome` so the next agreement reports it.
fn boundary_view<'a, R, const N: usize, const M: usize>(
    outcome: &mut StageOutcome<N>,
    intermediate: &'a ManyPencilArray<Complex<R>, N, M>,
) -> Option<PencilArrayView<'a, Complex<R>, N, M>> {
    match intermediate.active_view() {
        Ok(view) => Some(view),
        Err(error) => {
            outcome.record(Err(map_array(error)));
            None
        }
    }
}

/// The real-plan preflight: the shared out-of-place checks, then the real
/// staging buffers and the spectrum statistics.
fn preflight_real<A, B, R, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    direction: RunDirection,
    src: &PencilArray<A, N, M>,
    dst: &PencilArray<B, N, M>,
    ws: &RealWorkspace<R, N, M>,
) -> Result<(), MpiFftError> {
    preflight_out_of_place(core, direction, src, dst, ws)?;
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

/// The body of one real execution, between the preflight and the closing
/// agreement.
type RealBody<A, B, R, const N: usize, const M: usize> = fn(
    &UnifiedCore<N, M>,
    &mut StageOutcome<N>,
    &PencilArray<A, N, M>,
    &mut PencilArray<B, N, M>,
    &mut RealWorkspace<R, N, M>,
) -> Result<(), MpiFftError>;

/// Runs one out-of-place real execution with the complex plan's agreement
/// sequence: the descriptor and run options, the agreed preflight, the body,
/// and one closing agreement of the local stage outcome.
fn execute_real<A, B, R, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    direction: RunDirection,
    src: &PencilArray<A, N, M>,
    dst: &mut PencilArray<B, N, M>,
    ws: &mut RealWorkspace<R, N, M>,
    run: MpiFftRunOptions,
    body: RealBody<A, B, R, N, M>,
) -> Result<MpiFftRunReport<N>, MpiFftError> {
    let communicator = core.input_pencil().topology().communicator();
    let mut outcome = StageOutcome::new(run);
    agree_run(communicator, core, direction.operation(false), run)?;
    run.validate(false, core.layout.transpose_method)?;
    let preflight = preflight_real(core, direction, src, dst, ws);
    if !collective_valid(communicator, preflight.is_ok()) {
        return Err(preflight
            .err()
            .unwrap_or(FftError::CollectivePreconditionFailed.into()));
    }
    // A transition error is agreed inside the transport, so every rank returns
    // here at once. A local stage failure is agreed below, or before the
    // spectrum check of a complex-to-real run.
    body(core, &mut outcome, src, dst, ws)?;
    outcome.agree(communicator)?;
    Ok(outcome.report(core.stages.len()))
}

/// Allocates the workspace of a real plan.
fn real_workspace<R: FftReal, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
) -> Result<RealWorkspace<R, N, M>, MpiFftError> {
    let real = core.real();
    let extra = &core.extra_shape;
    let intermediate =
        ManyPencilArray::from_elem(core.pencils()?, 0, extra.clone(), zero_complex::<R>())
            .map_err(map_array)?;
    let transpose = TransposeWorkspace::from_vecs(
        initialized_vec(core.transpose_send_len, zero_complex::<R>())?,
        initialized_vec(core.transpose_receive_len, zero_complex::<R>())?,
    );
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

fn build_real<R: FftReal + TensorScalar, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: ExtraShape,
    options: &FftnOptions,
    layout: DistributedLayout,
    orientation: Orientation,
    engine: Result<CpuEngine, MpiFftError>,
) -> Result<UnifiedCore<N, M>, MpiFftError>
where
    Complex<R>: TensorScalar,
{
    let warm: Warm<'_, N, M> = &warm_real::<R, N, M>;
    build_fft_core::<R, N, M>(
        input,
        extra,
        options,
        layout,
        Some(orientation),
        engine,
        warm,
    )
}

impl<R: FftReal + TensorScalar, const N: usize, const M: usize> MpiFftPlan<R, Complex<R>, N, M>
where
    Complex<R>: Equivalence + TensorScalar,
{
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
    pub fn rfftn(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &FftnOptions,
        layout: DistributedLayout,
    ) -> Result<Self, MpiFftError> {
        Self::rfftn_with_engine(input, extra, options, layout, Ok(CpuEngine::serial()))
    }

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
    pub fn rfftn_with_engine(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &FftnOptions,
        layout: DistributedLayout,
        engine: Result<CpuEngine, MpiFftError>,
    ) -> Result<Self, MpiFftError> {
        build_real::<R, N, M>(input, extra, options, layout, Orientation::R2c, engine)
            .map(Self::from_core)
    }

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
    pub fn allocate_workspace(&self) -> Result<MpiFftWorkspace<Complex<R>, N, M, R>, MpiFftError> {
        real_workspace::<R, N, M>(&self.core)
    }

    /// Runs the real-to-complex transform from `src` into `dst`.
    ///
    /// # Errors
    ///
    /// Returns the same variants as the complex plan's `forward_into`, with
    /// `dst` unspecified on every rank once a local stage or a transition
    /// fails. This call is collective.
    pub fn forward_into(
        &self,
        src: &PencilArray<R, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        execute_real(
            &self.core,
            RunDirection::Forward,
            src,
            dst,
            ws,
            *run,
            UnifiedCore::r2c_forward::<R>,
        )
    }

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
    pub fn inverse_into(
        &self,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<R, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        execute_real(
            &self.core,
            RunDirection::Inverse,
            src,
            dst,
            ws,
            *run,
            UnifiedCore::r2c_inverse::<R>,
        )
    }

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
    pub fn forward_many_into(
        &self,
        sources: &[PencilArray<R, N, M>],
        destinations: &mut [PencilArray<Complex<R>, N, M>],
        workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        collections::run_into(
            &self.core,
            collections::FAMILY_R2C,
            RunDirection::Forward,
            sources,
            destinations,
            workspace,
            run,
            |source, destination, workspace| {
                preflight_real(
                    &self.core,
                    RunDirection::Forward,
                    source,
                    destination,
                    workspace,
                )
            },
            |source, destination, workspace| self.forward_into(source, destination, workspace, run),
        )
    }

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
    pub fn inverse_many_into(
        &self,
        sources: &[PencilArray<Complex<R>, N, M>],
        destinations: &mut [PencilArray<R, N, M>],
        workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        collections::run_into(
            &self.core,
            collections::FAMILY_R2C,
            RunDirection::Inverse,
            sources,
            destinations,
            workspace,
            run,
            |source, destination, workspace| {
                preflight_real(
                    &self.core,
                    RunDirection::Inverse,
                    source,
                    destination,
                    workspace,
                )
            },
            |source, destination, workspace| self.inverse_into(source, destination, workspace, run),
        )
    }
}

impl<R: FftReal + TensorScalar, const N: usize, const M: usize> MpiFftPlan<Complex<R>, R, N, M>
where
    Complex<R>: Equivalence + TensorScalar,
{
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
    pub fn irfftn(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &FftnOptions,
        layout: DistributedLayout,
    ) -> Result<Self, MpiFftError> {
        Self::irfftn_with_engine(input, extra, options, layout, Ok(CpuEngine::serial()))
    }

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
    pub fn irfftn_with_engine(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &FftnOptions,
        layout: DistributedLayout,
        engine: Result<CpuEngine, MpiFftError>,
    ) -> Result<Self, MpiFftError> {
        build_real::<R, N, M>(input, extra, options, layout, Orientation::C2r, engine)
            .map(Self::from_core)
    }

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
    pub fn allocate_workspace(&self) -> Result<MpiFftWorkspace<Complex<R>, N, M, R>, MpiFftError> {
        real_workspace::<R, N, M>(&self.core)
    }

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
    pub fn forward_into(
        &self,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<R, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        execute_real(
            &self.core,
            RunDirection::Forward,
            src,
            dst,
            ws,
            *run,
            UnifiedCore::c2r_forward::<R>,
        )
    }

    /// Runs the real-to-complex transform from the real `src` into `dst`.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`MpiFftPlan::forward_into`] except
    /// [`MpiFftError::InvalidSpectrum`], with `dst` unspecified on every rank
    /// once a local stage or a transition fails. This call is collective.
    pub fn inverse_into(
        &self,
        src: &PencilArray<R, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        execute_real(
            &self.core,
            RunDirection::Inverse,
            src,
            dst,
            ws,
            *run,
            UnifiedCore::c2r_inverse::<R>,
        )
    }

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
    pub fn forward_many_into(
        &self,
        sources: &[PencilArray<Complex<R>, N, M>],
        destinations: &mut [PencilArray<R, N, M>],
        workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        collections::run_into(
            &self.core,
            collections::FAMILY_C2R,
            RunDirection::Forward,
            sources,
            destinations,
            workspace,
            run,
            |source, destination, workspace| {
                preflight_real(
                    &self.core,
                    RunDirection::Forward,
                    source,
                    destination,
                    workspace,
                )
            },
            |source, destination, workspace| self.forward_into(source, destination, workspace, run),
        )
    }

    /// Runs the real-to-complex transform of every source into the matching
    /// spectrum, sequentially, with one workspace.
    ///
    /// # Errors
    ///
    /// Returns the [`CollectionError`] variants of
    /// [`MpiFftPlan::forward_many_into`], with this plan's own [`MpiFftError`]
    /// carried through [`CollectionError::Member`]. This call is collective.
    pub fn inverse_many_into(
        &self,
        sources: &[PencilArray<R, N, M>],
        destinations: &mut [PencilArray<Complex<R>, N, M>],
        workspace: &mut MpiFftWorkspace<Complex<R>, N, M, R>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        collections::run_into(
            &self.core,
            collections::FAMILY_C2R,
            RunDirection::Inverse,
            sources,
            destinations,
            workspace,
            run,
            |source, destination, workspace| {
                preflight_real(
                    &self.core,
                    RunDirection::Inverse,
                    source,
                    destination,
                    workspace,
                )
            },
            |source, destination, workspace| self.inverse_into(source, destination, workspace, run),
        )
    }
}
