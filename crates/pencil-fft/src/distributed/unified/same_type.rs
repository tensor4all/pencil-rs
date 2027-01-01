use super::{
    CarrierState, FftError, MpiFftError, MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions,
    MpiFftRunReport, MpiFftWorkspace, RunDirection, StageOutcome, Transition, UnifiedCore,
    begin_run, collections, copy_into, copy_out, execute_out_of_place, map_array, map_fold_err,
    preflight_out_of_place, run_c2c_stage, run_transition, run_transition_and_stage,
    validate_transpose_lengths,
};
use crate::distributed::CollectionError;
use crate::route_kernel::{self, RunAction};
use crate::{Complex, FftReal, R2rScalar};
use mpi::datatype::Equivalence;
use pencil_array::{ManyPencilArray, PencilArray};
use std::sync::Arc;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::TensorScalar;

pub enum StageBuffers<'a, T> {
    Split(&'a [T], &'a mut [T]),
    InPlace(&'a mut [T]),
}

pub(crate) enum SameTypeStage {
    C2c,
    R2r(super::r2r_stage::R2rStages),
}

#[inline(never)]
pub(crate) fn c2c<R: FftReal, const N: usize, const M: usize>(
    core: &UnifiedCore<N, M>,
    index: usize,
    direction: RunDirection,
    buffers: StageBuffers<'_, Complex<R>>,
    engine: &mut CpuEngine,
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    core.with_local(engine, |exec| {
        run_c2c_stage(
            exec,
            &core.stages[index],
            direction,
            core.fft_norm(),
            buffers,
        )
    })
}

#[inline(never)]
pub(crate) fn r2r<T: TensorScalar, const N: usize, const M: usize>(
    stages: &super::r2r_stage::R2rStages,
    core: &UnifiedCore<N, M>,
    index: usize,
    direction: RunDirection,
    buffers: StageBuffers<'_, T>,
    engine: &mut CpuEngine,
) -> Result<(), MpiFftError> {
    #[cfg(test)]
    if super::consume_stage_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    core.with_local(engine, |exec| {
        stages.run(exec, index, core.stages[index].fold, direction, buffers)
    })
}

impl<T: R2rScalar + Equivalence, const N: usize, const M: usize> MpiFftPlan<T, T, N, M> {
    pub(super) fn with_same_type(mut self, stages: SameTypeStage) -> Self {
        self.same_type = Some(stages);
        self
    }

    fn stage(
        &self,
        index: usize,
        direction: RunDirection,
        buffers: StageBuffers<'_, T>,
        engine: &mut CpuEngine,
    ) -> Result<(), MpiFftError> {
        match self
            .same_type
            .as_ref()
            .expect("same-type plan has local stages")
        {
            SameTypeStage::C2c => T::run_c2c_stage(&self.core, index, direction, buffers, engine),
            SameTypeStage::R2r(stages) => {
                T::run_r2r_stage(stages, &self.core, index, direction, buffers, engine)
            }
        }
    }

    fn stage_on(
        &self,
        index: usize,
        direction: RunDirection,
        array: &mut ManyPencilArray<T, N, M>,
        engine: &mut CpuEngine,
    ) -> Result<(), MpiFftError> {
        let mut view = array.active_view_mut().map_err(map_array)?;
        self.stage(
            index,
            direction,
            StageBuffers::InPlace(view.as_mut_slice()),
            engine,
        )
    }

    /// Noncollectively allocates a zero-initialized workspace for in-place and out-of-place runs.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] on local layout/allocation failure (agree
    /// unhandled errors across ranks before the next collective).
    pub fn allocate_workspace(&self) -> Result<MpiFftWorkspace<T, N, M>, MpiFftError> {
        self.workspace(Some(self.core.empty_array(T::zero())?))
    }

    /// Noncollectively allocates a zero-initialized in-place-only workspace
    /// (omits out-of-place intermediates; out-of-place calls reject it with
    /// [`FftError::WorkspaceMismatch`]).
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] on local allocation failure (agree
    /// unhandled errors across ranks before the next collective).
    pub fn allocate_in_place_workspace(&self) -> Result<MpiFftWorkspace<T, N, M>, MpiFftError> {
        self.workspace(None)
    }

    fn workspace(
        &self,
        intermediate: Option<ManyPencilArray<T, N, M>>,
    ) -> Result<MpiFftWorkspace<T, N, M>, MpiFftError> {
        Ok(MpiFftWorkspace {
            core: Arc::clone(&self.core),
            intermediate,
            transpose: self.core.transpose_workspace(T::zero())?,
            staging: None,
            real: false,
        })
    }

    /// Noncollectively allocates a zero-initialized in-place carrier in the input state.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] on local layout/allocation failure (agree
    /// unhandled errors across ranks before the next collective).
    pub fn allocate_in_place(&self) -> Result<MpiFftInPlaceArray<T, N, M>, MpiFftError> {
        Ok(MpiFftInPlaceArray {
            core: Arc::clone(&self.core),
            array: self.core.empty_array(T::zero())?,
            state: CarrierState::Input,
        })
    }

    /// Collectively runs the forward transform from `src` into `dst` under the plan's normalization.
    ///
    /// # Errors
    ///
    /// Collectively returns [`FftError::CollectiveDescriptorMismatch`] on
    /// mismatched run options, [`FftError::InputLayoutMismatch`],
    /// [`FftError::OutputLayoutMismatch`], [`FftError::ExtraShapeMismatch`],
    /// [`FftError::WorkspaceMismatch`], [`FftError::WorkspaceTooSmall`], or
    /// [`MpiFftError::Unsupported`] (`overlap` without `PointToPoint` or an
    /// incompatible engine). A broken engine returns [`MpiFftError::BrokenEngine`].
    /// Peers see [`FftError::CollectivePreconditionFailed`] before any write. Local
    /// stage failures return [`MpiFftError::Backend`]/[`FftError`] locally and
    /// [`FftError::CollectivePreconditionFailed`] on peers (`dst` unspecified);
    /// transport failures win over saved stage errors (`dst` unspecified). An
    /// overlap callback panic returns [`MpiFftError::PeerPanicked`] on peers
    /// and leaves `ws` unusable.
    pub fn forward_into(
        &self,
        src: &PencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Forward, src, dst, ws, *run, engine)
    }

    /// Collectively runs the inverse transform from `src` into `dst` under the plan's normalization.
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftPlan::forward_into`]'s error variants (`dst`
    /// unspecified on stage or transition failure).
    pub fn inverse_into(
        &self,
        src: &PencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Inverse, src, dst, ws, *run, engine)
    }

    /// Collectively runs the forward transform inside `carrier`.
    ///
    /// # Example
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil};
    /// use pencil_fft::{Complex, CpuEngine, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI must not already be initialized");
    ///     let world = universe.world();
    ///     let ranks = usize::try_from(world.size())?;
    ///     let topology = MpiTopology::<1>::new(&world, [ranks])?;
    ///     let input = Pencil::<2, 1>::new_default(topology, [4 * ranks, 4])?;
    ///     let mut engine = CpuEngine::serial();
    ///     let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
    ///         input, ExtraShape::scalar(), &FftnOptions::default(), DistributedLayout::default(), Ok(&mut engine),
    ///     )?;
    ///     let mut carrier = plan.allocate_in_place()?;
    ///     for (i, v) in carrier.view_mut()?.as_mut_slice().iter_mut().enumerate() {
    ///         *v = Complex::new(i as f64 + 1.0, 0.0);
    ///     }
    ///     let orig = carrier.view()?.as_slice().to_vec();
    ///     let (mut ws, run) = (plan.allocate_in_place_workspace()?, MpiFftRunOptions::default());
    ///     plan.forward_in_place(&mut carrier, &mut ws, &run, &mut engine)?;
    ///     plan.inverse_in_place(&mut carrier, &mut ws, &run, &mut engine)?;
    ///     for (a, e) in carrier.view()?.as_slice().iter().zip(&orig) {
    ///         assert!((a.re - e.re).abs() < 1e-9 && (a.im - e.im).abs() < 1e-9);
    ///     }
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftError::InvalidCarrierState`] (wrong endpoint
    /// or poisoned), [`FftError::WorkspaceMismatch`],
    /// [`FftError::ExtraShapeMismatch`], [`FftError::WorkspaceTooSmall`],
    /// [`FftError::CollectiveDescriptorMismatch`], or [`MpiFftError::Unsupported`]
    /// (overlap or incompatible engine). A broken engine returns
    /// [`MpiFftError::BrokenEngine`]. Preflight rejections preserve
    /// `carrier`; post-preflight failures leave `carrier` poisoned on all ranks
    /// (transport errors win over local stage failures, which report
    /// [`FftError::CollectivePreconditionFailed`] on peers).
    pub fn forward_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Forward, carrier, ws, *run, engine)
    }

    /// Collectively runs the inverse transform inside `carrier`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftPlan::forward_in_place`]'s errors (preflight
    /// preserves `carrier`; post-preflight failures poison it on all ranks).
    pub fn inverse_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Inverse, carrier, ws, *run, engine)
    }

    /// Collectively runs `forward_into` sequentially across `(sources, destinations)` with one `workspace`.
    ///
    /// Agrees operation, counts, descriptor, run options, and all member
    /// preflights before the first write. With [`MpiFftRunOptions::timing`],
    /// stage slots sum across completed members and `total` covers the whole collection.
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
    ///     let input = Pencil::<2, 1>::new_default(topology, [4 * ranks, 4])?;
    ///     let extra = ExtraShape::scalar();
    ///     let mut engine = CpuEngine::serial();
    ///     let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
    ///         input, extra.clone(), &FftnOptions::default(), DistributedLayout::default(), Ok(&mut engine),
    ///     )?;
    ///     let sources = [1.0, 2.0].map(|x| PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), Complex::new(x, 0.0)).unwrap());
    ///     let mut destinations = [(); 2].map(|_| PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), Complex::new(0.0, 0.0)).unwrap());
    ///     let mut single = PencilArray::from_elem(plan.output_pencil().clone(), extra, Complex::new(0.0, 0.0))?;
    ///     let (mut ws, run) = (plan.allocate_workspace()?, MpiFftRunOptions::default());
    ///     plan.forward_into(&sources[1], &mut single, &mut ws, &run, &mut engine)?;
    ///     let report = plan.forward_many_into(&sources, &mut destinations, &mut ws, &run, &mut engine)?;
    ///     assert!(report.timing.is_none());
    ///     for (a, e) in destinations[1].as_slice().iter().zip(single.as_slice()) {
    ///         assert!((a.re - e.re).abs() < 1e-9 && (a.im - e.im).abs() < 1e-9);
    ///     }
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Collectively returns [`CollectionError::HeaderMismatch`] (on header or
    /// plan-descriptor disagreement), [`CollectionError::Empty`],
    /// [`CollectionError::CountMismatch`], or zero-based
    /// [`CollectionError::Member`] (run-option and engine errors report `index: 0`
    /// even for empty slices),
    /// [`CollectionError::PeerPreflight`], and [`CollectionError::PeerExecution`].
    /// Preflight preserves all arrays and `workspace`; post-preflight failures
    /// do not roll back earlier members, and panics abort the communicator.
    pub fn forward_many_into(
        &self,
        sources: &[PencilArray<T, N, M>],
        destinations: &mut [PencilArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_into(
            RunDirection::Forward,
            sources,
            destinations,
            workspace,
            run,
            engine,
        )
    }

    /// Collectively runs `inverse_into` sequentially across `(sources, destinations)` with one `workspace`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftPlan::forward_many_into`]'s indexed error variants.
    pub fn inverse_many_into(
        &self,
        sources: &[PencilArray<T, N, M>],
        destinations: &mut [PencilArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_into(
            RunDirection::Inverse,
            sources,
            destinations,
            workspace,
            run,
            engine,
        )
    }

    /// Collectively runs `forward_in_place` sequentially across `arrays` (same-type plans only; preflights all carriers first).
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftPlan::forward_many_into`]'s variants (with
    /// [`MpiFftError::InvalidCarrierState`] in [`CollectionError::Member`] for
    /// wrong-layout or poisoned carriers; preflight rejection preserves all
    /// carriers, while a member failing after execution begins stays poisoned).
    pub fn forward_many_in_place(
        &self,
        arrays: &mut [MpiFftInPlaceArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_in_place(RunDirection::Forward, arrays, workspace, run, engine)
    }

    /// Collectively runs `inverse_in_place` sequentially across `arrays`.
    ///
    /// # Errors
    ///
    /// Collectively returns [`MpiFftPlan::forward_many_in_place`]'s variants.
    pub fn inverse_many_in_place(
        &self,
        arrays: &mut [MpiFftInPlaceArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_in_place(RunDirection::Inverse, arrays, workspace, run, engine)
    }

    fn execute_many_into(
        &self,
        direction: RunDirection,
        sources: &[PencilArray<T, N, M>],
        destinations: &mut [PencilArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        let mut state = (destinations, workspace);
        collections::run_members(
            &self.core,
            collections::FAMILY_SAME_TYPE,
            direction,
            false,
            sources.len(),
            state.0.len(),
            *run,
            engine,
            &mut state,
            |i, (d, ws)| preflight_out_of_place(&self.core, direction, &sources[i], &d[i], ws),
            |i, (d, ws), engine| {
                self.execute_into(direction, &sources[i], &mut d[i], ws, *run, engine)
            },
        )
    }

    fn execute_many_in_place(
        &self,
        direction: RunDirection,
        arrays: &mut [MpiFftInPlaceArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        let len = arrays.len();
        let mut state = (arrays, workspace);
        collections::run_members(
            &self.core,
            collections::FAMILY_SAME_TYPE,
            direction,
            true,
            len,
            len,
            *run,
            engine,
            &mut state,
            |i, (a, ws)| self.preflight_in_place(direction, &a[i], ws),
            |i, (a, ws), engine| self.execute_in_place(direction, &mut a[i], ws, *run, engine),
        )
    }

    fn execute_into(
        &self,
        direction: RunDirection,
        src: &PencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        execute_out_of_place(
            &self.core,
            direction,
            src,
            dst,
            ws,
            run,
            engine,
            |_| Ok(()),
            |outcome, src, dst, ws, engine| {
                let core = &self.core;
                let intermediate = ws
                    .intermediate
                    .as_mut()
                    .expect("the agreed out-of-place preflight requires an intermediate");
                let stage_count = core.stages.len();
                let last = stage_count - 1;
                match direction {
                    RunDirection::Forward => {
                        let RunAction::Move {
                            transition: 0,
                            backward: false,
                        } = map_fold_err(route_kernel::run_action(stage_count, false, 0))?
                        else {
                            return Err(FftError::PreparationFailed.into());
                        };
                        let RunAction::Stage { stage: first } =
                            map_fold_err(route_kernel::run_action(stage_count, false, 1))?
                        else {
                            return Err(FftError::PreparationFailed.into());
                        };
                        if last == 0
                            && matches!(core.initial_transition.forward, Transition::Identity)
                        {
                            outcome.stage(first, || {
                                self.stage(
                                    first,
                                    direction,
                                    StageBuffers::Split(src.as_slice(), dst.as_mut_slice()),
                                    engine,
                                )
                            });
                            return Ok(());
                        }
                        outcome.local(|| {
                            copy_into(intermediate, &core.stages[first].input, src.as_slice())
                        });
                        if matches!(core.initial_transition.forward, Transition::Identity) {
                            outcome.stage(first, || {
                                self.stage_on(first, direction, intermediate, engine)
                            });
                        } else {
                            run_transition_and_stage(
                                outcome,
                                &core.initial_transition.forward,
                                intermediate,
                                &mut ws.transpose,
                                core.initial_slot(),
                                first,
                                engine,
                                |data, engine| {
                                    self.stage(
                                        first,
                                        direction,
                                        StageBuffers::InPlace(data),
                                        engine,
                                    )
                                },
                            )?;
                        }
                        core.run_forward_tail(
                            outcome,
                            intermediate,
                            dst,
                            &mut ws.transpose,
                            engine,
                            |i, b, engine| self.stage(i, direction, b, engine),
                        )?;
                        if last == 0 {
                            outcome.local(|| copy_out(intermediate, dst.as_mut_slice()));
                        }
                        Ok(())
                    }
                    RunDirection::Inverse => core.run_reverse_out_of_place(
                        outcome,
                        intermediate,
                        dst,
                        &mut ws.transpose,
                        engine,
                        |target, engine| {
                            self.stage(
                                last,
                                direction,
                                StageBuffers::Split(src.as_slice(), target),
                                engine,
                            )
                        },
                        |i, data, engine| {
                            self.stage(i, direction, StageBuffers::InPlace(data), engine)
                        },
                    ),
                }
            },
        )
    }

    fn execute_in_place(
        &self,
        direction: RunDirection,
        carrier: &mut MpiFftInPlaceArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: MpiFftRunOptions,
        engine: &mut CpuEngine,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        let communicator = self.core.input_pencil().topology().communicator();
        let mut outcome = StageOutcome::new(run);
        begin_run(
            communicator,
            &self.core,
            direction,
            true,
            run,
            engine,
            || self.preflight_in_place(direction, carrier, ws),
        )?;

        let target = match direction {
            RunDirection::Forward => CarrierState::Output,
            RunDirection::Inverse => CarrierState::Input,
        };
        carrier.state = CarrierState::Poisoned;
        // Test-only asymmetric panic inside the poison transaction. No owned
        // guard is live at this point, so it unwinds exactly like an arbitrary
        // panic from a local backend call.
        #[cfg(test)]
        super::collections::consume_in_place_panic();
        self.run_in_place(direction, &mut outcome, carrier, ws, engine)?;
        // The carrier commits only after the agreement, so one rank's failure
        // leaves it poisoned on every rank instead of half transformed.
        outcome.agree(communicator)?;
        carrier.state = target;
        Ok(outcome.report(self.core.stages.len()))
    }

    fn run_in_place(
        &self,
        direction: RunDirection,
        outcome: &mut StageOutcome<N>,
        carrier: &mut MpiFftInPlaceArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        engine: &mut CpuEngine,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        let transpose = &mut ws.transpose;
        let stage_count = core.stages.len();
        let inverse = direction == RunDirection::Inverse;
        for step in 0..2 * stage_count {
            match map_fold_err(route_kernel::run_action(stage_count, inverse, step))? {
                RunAction::Move {
                    transition: 0,
                    backward,
                } => {
                    let init = if backward {
                        &core.initial_transition.backward
                    } else {
                        &core.initial_transition.forward
                    };
                    if !matches!(init, Transition::Identity) {
                        run_transition(
                            outcome,
                            init,
                            &mut carrier.array,
                            transpose,
                            core.initial_slot(),
                            engine,
                        )?;
                    }
                }
                RunAction::Move {
                    transition,
                    backward,
                } => {
                    let step_index = transition - 1;
                    let step_transition = if backward {
                        &core.transitions[step_index].backward
                    } else {
                        &core.transitions[step_index].forward
                    };
                    run_transition(
                        outcome,
                        step_transition,
                        &mut carrier.array,
                        transpose,
                        Some(step_index),
                        engine,
                    )?;
                }
                RunAction::Stage { stage } => {
                    outcome.stage(stage, || {
                        self.stage_on(stage, direction, &mut carrier.array, engine)
                    });
                }
            }
        }
        Ok(())
    }

    fn preflight_in_place(
        &self,
        direction: RunDirection,
        carrier: &MpiFftInPlaceArray<T, N, M>,
        ws: &MpiFftWorkspace<T, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        if !Arc::ptr_eq(&carrier.core, core) || !Arc::ptr_eq(&ws.core, core) {
            return Err(FftError::WorkspaceMismatch.into());
        }
        let (expected_state, expected_pencil) = match direction {
            RunDirection::Forward => (CarrierState::Input, core.input_pencil()),
            RunDirection::Inverse => (CarrierState::Output, core.output_pencil()),
        };
        if carrier.state != expected_state {
            return Err(MpiFftError::InvalidCarrierState);
        }
        if carrier.array.extra_shape() != &core.extra_shape {
            return Err(FftError::ExtraShapeMismatch.into());
        }
        let active = carrier.array.active_pencil().map_err(map_array)?;
        if !active.same_layout(expected_pencil.as_ref()) {
            return Err(MpiFftError::InvalidCarrierState);
        }
        validate_transpose_lengths(
            &ws.transpose,
            core.transpose_send_len,
            core.transpose_receive_len,
        )
    }
}
