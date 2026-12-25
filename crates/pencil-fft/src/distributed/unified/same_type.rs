use super::{
    CarrierState, FftError, MpiFftError, MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions,
    MpiFftRunReport, MpiFftWorkspace, RunDirection, StageOutcome, Transition, UnifiedCore,
    begin_run, collections, copy_into, copy_out, execute_out_of_place, map_array,
    preflight_out_of_place, run_c2c_stage, run_transition, run_transition_and_stage,
    validate_transpose_lengths,
};
use crate::distributed::CollectionError;
use crate::{Complex, FftReal, R2rScalar};
use mpi::datatype::Equivalence;
use pencil_array::{ManyPencilArray, PencilArray};
use std::sync::Arc;
use tenferro_tensor::TensorScalar;

pub(super) enum StageBuffers<'a, T> {
    Split(&'a [T], &'a mut [T]),
    InPlace(&'a mut [T]),
}

pub(super) type StageFn<T, const N: usize, const M: usize> =
    dyn Fn(&UnifiedCore<N, M>, usize, RunDirection, StageBuffers<'_, T>) -> Result<(), MpiFftError>;

pub(super) fn c2c<R: FftReal, const N: usize, const M: usize>(
    core: &UnifiedCore<N, M>,
    index: usize,
    direction: RunDirection,
    buffers: StageBuffers<'_, Complex<R>>,
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    run_c2c_stage(
        &core.exec,
        &core.stages[index],
        direction,
        core.fft_norm(),
        buffers,
    )
}

impl<T: R2rScalar + Equivalence, const N: usize, const M: usize> MpiFftPlan<T, T, N, M> {
    pub(super) fn with_stage(
        mut self,
        stages: impl Fn(
            &UnifiedCore<N, M>,
            usize,
            RunDirection,
            StageBuffers<'_, T>,
        ) -> Result<(), MpiFftError>
        + 'static,
    ) -> Self {
        self.same_type = Some(Box::new(stages));
        self
    }

    fn stage(
        &self,
        index: usize,
        direction: RunDirection,
        buffers: StageBuffers<'_, T>,
    ) -> Result<(), MpiFftError> {
        self.same_type
            .as_ref()
            .expect("same-type plan has local stages")(&self.core, index, direction, buffers)
    }

    fn stage_on(
        &self,
        index: usize,
        direction: RunDirection,
        array: &mut ManyPencilArray<T, N, M>,
    ) -> Result<(), MpiFftError> {
        let mut view = array.active_view_mut().map_err(map_array)?;
        self.stage(index, direction, StageBuffers::InPlace(view.as_mut_slice()))
    }

    /// Allocates a zero-initialized workspace for in-place and out-of-place
    /// execution of this plan.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local layout registration or
    /// vector allocation. This call is noncollective, so the caller that does
    /// not handle the error must agree it with its peers before the next
    /// collective call.
    pub fn allocate_workspace(&self) -> Result<MpiFftWorkspace<T, N, M>, MpiFftError> {
        self.workspace(Some(self.core.empty_array(T::zero())?))
    }

    /// Allocates a zero-initialized workspace for in-place execution only.
    ///
    /// An in-place run transforms the carrier, so it never reads the
    /// out-of-place intermediate and this allocation leaves it out. The
    /// out-of-place methods reject such a workspace with
    /// [`FftError::WorkspaceMismatch`].
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local vector allocation. This
    /// call is noncollective, so the caller that does not handle the error must
    /// agree it with its peers before the next collective call.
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
            spectrum: None,
        })
    }

    /// Allocates a zero-initialized in-place carrier in the input state.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local layout registration or
    /// vector allocation. This call is noncollective, so the caller that does
    /// not handle the error must agree it with its peers before the next
    /// collective call.
    pub fn allocate_in_place(&self) -> Result<MpiFftInPlaceArray<T, N, M>, MpiFftError> {
        Ok(MpiFftInPlaceArray {
            core: Arc::clone(&self.core),
            array: self.core.empty_array(T::zero())?,
            state: CarrierState::Input,
        })
    }

    /// Runs the forward transform from `src` into `dst`.
    ///
    /// The normalization is the one selected at construction.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::CollectiveDescriptorMismatch`] when the ranks pass
    /// different run options, [`FftError::InputLayoutMismatch`],
    /// [`FftError::OutputLayoutMismatch`], [`FftError::ExtraShapeMismatch`],
    /// [`FftError::WorkspaceMismatch`] or [`FftError::WorkspaceTooSmall`] for a
    /// rejected call, and [`MpiFftError::Unsupported`] for
    /// `MpiFftRunOptions::overlap` on a route whose transitions are not
    /// point-to-point; [`MpiFftRunOptions::timing`] is reported in the returned
    /// [`MpiFftRunReport`]. A local stage that fails returns that rank's own
    /// [`MpiFftError::Backend`] or [`FftError`].
    /// Every other rank returns [`FftError::CollectivePreconditionFailed`],
    /// and `dst` is unspecified on
    /// every rank. A transition failure is agreed by the transport, so every
    /// rank returns an error at once, though the variant can differ between
    /// ranks, and `dst` is unspecified too. A transition failure takes priority
    /// over a local stage failure saved earlier in the run. A local stage that
    /// panics inside an overlapped transition makes its peers return
    /// [`MpiFftError::PeerPanicked`] and leaves this workspace unusable. This
    /// call is collective.
    pub fn forward_into(
        &self,
        src: &PencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Forward, src, dst, ws, *run)
    }

    /// Runs the inverse transform from `src` into `dst`.
    ///
    /// The normalization is the one selected at construction.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`MpiFftPlan::forward_into`], with `dst`
    /// unspecified on every rank once a local stage or a transition fails. This
    /// call is collective.
    pub fn inverse_into(
        &self,
        src: &PencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Inverse, src, dst, ws, *run)
    }

    /// Runs the forward transform inside `carrier`.
    ///
    /// # Example
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil};
    /// use pencil_fft::{Complex, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI must not already be initialized");
    ///     let world = universe.world();
    ///     let result = {
    ///         let world_size = usize::try_from(world.size())?;
    ///         let topology = MpiTopology::<1>::new(&world, [world_size])?;
    ///         let input = Pencil::<2, 1>::new_default(topology, [4 * world_size, 4])?;
    ///         let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
    ///             input,
    ///             ExtraShape::scalar(),
    ///             &FftnOptions::default(),
    ///             DistributedLayout::default(),
    ///         )?;
    ///         let mut carrier = plan.allocate_in_place()?;
    ///         {
    ///             let mut view = carrier.view_mut()?;
    ///             for (index, value) in view.as_mut_slice().iter_mut().enumerate() {
    ///                 *value = Complex::new(index as f64 + 1.0, 0.0);
    ///             }
    ///         }
    ///         let original = carrier.view()?.as_slice().to_vec();
    ///         let mut workspace = plan.allocate_in_place_workspace()?;
    ///         let run = MpiFftRunOptions::default();
    ///         plan.forward_in_place(&mut carrier, &mut workspace, &run)?;
    ///         plan.inverse_in_place(&mut carrier, &mut workspace, &run)?;
    ///         for (actual, expected) in carrier.view()?.as_slice().iter().zip(&original) {
    ///             assert!((actual.re - expected.re).abs() < 1e-9);
    ///             assert!((actual.im - expected.im).abs() < 1e-9);
    ///         }
    ///         Ok::<(), Box<dyn std::error::Error>>(())
    ///     };
    ///     result
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidCarrierState`] when the carrier holds the
    /// other endpoint layout or is poisoned, [`FftError::WorkspaceMismatch`],
    /// [`FftError::ExtraShapeMismatch`] or [`FftError::WorkspaceTooSmall`] for a
    /// rejected workspace, [`FftError::CollectiveDescriptorMismatch`] when the
    /// ranks pass different run options, and [`MpiFftError::Unsupported`] for
    /// `MpiFftRunOptions::overlap`, which an in-place run never accepts. A
    /// preflight rejection leaves the carrier unchanged. A failure after the
    /// preflight leaves it poisoned on every
    /// rank: a local stage failure returns that rank's own error while every
    /// other rank returns [`FftError::CollectivePreconditionFailed`]. A
    /// transition failure is already agreed by the transport, so every rank
    /// returns an error, though the variant can differ between ranks, and it
    /// takes priority over a saved local stage failure. This call is
    /// collective.
    pub fn forward_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Forward, carrier, ws, *run)
    }

    /// Runs the inverse transform inside `carrier`.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`MpiFftPlan::forward_in_place`]. A
    /// preflight rejection leaves the carrier unchanged, and a failure after the
    /// preflight leaves it poisoned on every rank. This call is collective.
    pub fn inverse_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Inverse, carrier, ws, *run)
    }

    /// Runs the forward transform of every source into the matching
    /// destination, sequentially, with one workspace.
    ///
    /// The collection agrees the operation, the count, the plan descriptor and
    /// the run options before any write, then every member's arrays and the
    /// shared workspace on every rank, and only then executes the members in
    /// slice order. With [`MpiFftRunOptions::timing`], each report slot is the
    /// sum over the successful members and the report total is the collection's
    /// own wall clock, including its agreement and every member preflight.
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
    ///         let input = Pencil::<2, 1>::new_default(topology, [4 * world_size, 4])?;
    ///         let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
    ///             input,
    ///             ExtraShape::scalar(),
    ///             &FftnOptions::default(),
    ///             DistributedLayout::default(),
    ///         )?;
    ///         let sources = (0..2)
    ///             .map(|member| {
    ///                 PencilArray::from_elem(
    ///                     plan.input_pencil().clone(),
    ///                     ExtraShape::scalar(),
    ///                     Complex::new(member as f64 + 1.0, 0.0),
    ///                 )
    ///             })
    ///             .collect::<Result<Vec<_>, _>>()?;
    ///         let mut destinations = (0..2)
    ///             .map(|_| {
    ///                 PencilArray::from_elem(
    ///                     plan.output_pencil().clone(),
    ///                     ExtraShape::scalar(),
    ///                     Complex::new(0.0, 0.0),
    ///                 )
    ///             })
    ///             .collect::<Result<Vec<_>, _>>()?;
    ///         let mut single = PencilArray::from_elem(
    ///             plan.output_pencil().clone(),
    ///             ExtraShape::scalar(),
    ///             Complex::new(0.0, 0.0),
    ///         )?;
    ///         let mut workspace = plan.allocate_workspace()?;
    ///         let run = MpiFftRunOptions::default();
    ///         plan.forward_into(&sources[1], &mut single, &mut workspace, &run)?;
    ///         let report = plan.forward_many_into(&sources, &mut destinations, &mut workspace, &run)?;
    ///         assert!(report.timing.is_none());
    ///         for (actual, expected) in destinations[1].as_slice().iter().zip(single.as_slice()) {
    ///             assert!((actual.re - expected.re).abs() < 1e-9);
    ///             assert!((actual.im - expected.im).abs() < 1e-9);
    ///         }
    ///         Ok::<(), Box<dyn std::error::Error>>(())
    ///     };
    ///     result
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CollectionError::HeaderMismatch`] when the ranks disagree on
    /// the operation, the family, the count, the plan descriptor or the run
    /// options, [`CollectionError::Descriptor`] if descriptor agreement reports
    /// a non-mismatch error, [`CollectionError::Empty`] for an empty collection,
    /// [`CollectionError::CountMismatch`] for unequal source and destination
    /// counts, and [`CollectionError::Member`] carrying the zero-based index and
    /// the unchanged [`MpiFftError`] this rank returned. Unsupported run
    /// options return `Member` with index 0 on every rank. If only peers reject
    /// a member during preflight, this rank returns [`CollectionError::PeerPreflight`].
    /// If this rank's single FFT call succeeds while a peer's fails, this rank
    /// returns [`CollectionError::PeerExecution`]. Both variants carry the same
    /// member index as the error. Preflight preserves all arrays and the
    /// workspace. There is no rollback of earlier outputs after execution
    /// starts. A member panic aborts the communicator. This call is collective.
    pub fn forward_many_into(
        &self,
        sources: &[PencilArray<T, N, M>],
        destinations: &mut [PencilArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_into(RunDirection::Forward, sources, destinations, workspace, run)
    }

    /// Runs the inverse transform of every source into the matching
    /// destination, sequentially, with one workspace.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`MpiFftPlan::forward_many_into`], with the
    /// same indexed member behaviour. This call is collective.
    pub fn inverse_many_into(
        &self,
        sources: &[PencilArray<T, N, M>],
        destinations: &mut [PencilArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_into(RunDirection::Inverse, sources, destinations, workspace, run)
    }

    /// Runs the forward transform of every carrier, sequentially, with one
    /// workspace.
    ///
    /// Only same-type plans carry an in-place collection. Every carrier state,
    /// the shared workspace and each carrier's layout are checked on every rank
    /// before the first write.
    ///
    /// # Errors
    ///
    /// Returns the variants of [`MpiFftPlan::forward_many_into`], and
    /// [`MpiFftError::InvalidCarrierState`] through [`CollectionError::Member`]
    /// for a carrier that holds the other endpoint layout or is already
    /// poisoned. A carrier the collection reached and then failed stays
    /// poisoned, exactly as a single in-place run leaves it. This call is
    /// collective.
    pub fn forward_many_in_place(
        &self,
        arrays: &mut [MpiFftInPlaceArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_in_place(RunDirection::Forward, arrays, workspace, run)
    }

    /// Runs the inverse transform of every carrier, sequentially, with one
    /// workspace.
    ///
    /// # Errors
    ///
    /// Returns the same variants as
    /// [`MpiFftPlan::forward_many_in_place`]. This call is collective.
    pub fn inverse_many_in_place(
        &self,
        arrays: &mut [MpiFftInPlaceArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, CollectionError<MpiFftError>> {
        self.execute_many_in_place(RunDirection::Inverse, arrays, workspace, run)
    }

    fn execute_many_into(
        &self,
        direction: RunDirection,
        sources: &[PencilArray<T, N, M>],
        destinations: &mut [PencilArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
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
            &mut state,
            |i, (d, ws)| preflight_out_of_place(&self.core, direction, &sources[i], &d[i], ws),
            |i, (d, ws)| self.execute_into(direction, &sources[i], &mut d[i], ws, *run),
        )
    }

    fn execute_many_in_place(
        &self,
        direction: RunDirection,
        arrays: &mut [MpiFftInPlaceArray<T, N, M>],
        workspace: &mut MpiFftWorkspace<T, N, M>,
        run: &MpiFftRunOptions,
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
            &mut state,
            |i, (a, ws)| self.preflight_in_place(direction, &a[i], ws),
            |i, (a, ws)| self.execute_in_place(direction, &mut a[i], ws, *run),
        )
    }

    fn execute_into(
        &self,
        direction: RunDirection,
        src: &PencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        ws: &mut MpiFftWorkspace<T, N, M>,
        run: MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        execute_out_of_place(
            &self.core,
            direction,
            src,
            dst,
            ws,
            run,
            |_| Ok(()),
            |outcome, src, dst, ws| {
                let core = &self.core;
                let intermediate = ws
                    .intermediate
                    .as_mut()
                    .expect("the agreed out-of-place preflight requires an intermediate");
                let last = core.stages.len() - 1;
                match direction {
                    RunDirection::Forward
                        if last == 0
                            && matches!(core.initial_transition.forward, Transition::Identity) =>
                    {
                        outcome.stage(0, || {
                            self.stage(
                                0,
                                direction,
                                StageBuffers::Split(src.as_slice(), dst.as_mut_slice()),
                            )
                        });
                        Ok(())
                    }
                    RunDirection::Forward => {
                        outcome.local(|| {
                            copy_into(intermediate, &core.stages[0].input, src.as_slice())
                        });
                        if matches!(core.initial_transition.forward, Transition::Identity) {
                            outcome.stage(0, || self.stage_on(0, direction, intermediate));
                        } else {
                            run_transition_and_stage(
                                outcome,
                                &core.initial_transition.forward,
                                intermediate,
                                &mut ws.transpose,
                                core.initial_slot(),
                                0,
                                |data| self.stage(0, direction, StageBuffers::InPlace(data)),
                            )?;
                        }
                        core.run_forward_tail(
                            outcome,
                            intermediate,
                            dst,
                            &mut ws.transpose,
                            |i, b| self.stage(i, direction, b),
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
                        |target| {
                            self.stage(last, direction, StageBuffers::Split(src.as_slice(), target))
                        },
                        |i, data| self.stage(i, direction, StageBuffers::InPlace(data)),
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
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        let communicator = self.core.input_pencil().topology().communicator();
        let mut outcome = StageOutcome::new(run);
        begin_run(communicator, &self.core, direction, true, run, || {
            self.preflight_in_place(direction, carrier, ws)
        })?;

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
        self.run_in_place(direction, &mut outcome, carrier, ws)?;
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
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        let transpose = &mut ws.transpose;
        let init = match direction {
            RunDirection::Forward => &core.initial_transition.forward,
            RunDirection::Inverse => &core.initial_transition.backward,
        };
        let has_init = !matches!(init, Transition::Identity);
        if direction == RunDirection::Forward && has_init {
            run_transition(
                outcome,
                init,
                &mut carrier.array,
                transpose,
                core.initial_slot(),
            )?;
        }
        let first = if direction == RunDirection::Forward {
            0
        } else {
            core.stages.len() - 1
        };
        outcome.stage(first, || {
            self.stage_on(first, direction, &mut carrier.array)
        });
        let steps = core.transitions.len();
        for k in 0..steps {
            let (step, transition, exit) = match direction {
                RunDirection::Forward => (k, &core.transitions[k].forward, k + 1),
                RunDirection::Inverse => {
                    let s = steps - 1 - k;
                    (s, &core.transitions[s].backward, s)
                }
            };
            run_transition(
                outcome,
                transition,
                &mut carrier.array,
                transpose,
                Some(step),
            )?;
            outcome.stage(exit, || self.stage_on(exit, direction, &mut carrier.array));
        }
        if direction == RunDirection::Inverse && has_init {
            run_transition(
                outcome,
                init,
                &mut carrier.array,
                transpose,
                core.initial_slot(),
            )?;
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
