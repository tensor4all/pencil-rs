import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Construction
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ArrayControlKernelRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement

/-!
# Topology construction protocol composed under `MpiSemantics`

Refines `Algorithm.Array.Construction.topologyNew` for `MpiTopology::new` (`topology.rs`):
1. Intercommunicator check returns `InterCommunicatorUnsupported` before any collective.
2. `validate_dimension_count`: `MPI_Allreduce(MIN/MAX, u64, 1)` on `M as u64`, then
   `ArrayControlKernel.validate_dimension_count`.
3. `collective_result(validate_grid)`: per-rank `validate_grid_nonzero`, `checked_product` and
   `validate_grid_dims_against_comm`, gated by `gate_word` -> `MPI_Allreduce(MIN, i32, 1)` ->
   `gate_outcome`.
4. Process-grid agreement: `MPI_Allreduce(MIN/MAX, i32, M)` on the validated `dims`, then
   `PreflightKernel.slices_equal_i32`. Cartesian communicator creation after this point stays
   `mpi-native`.
-/

namespace PencilSpec.Impl.Array.TopologyProtocolRefinement

open Aeneas Aeneas.Std Result ControlFlow
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Construction
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.ArrayControlKernelRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement

variable {k : ℕ} [NeZero k]

/-- The integers an `MPI_INT32_T` buffer carries. -/
def wireI32 (s : Slice Std.I32) : List ℤ := s.val.map fun x => x.val

private lemma wireI32_length (s : Slice Std.I32) : (wireI32 s).length = s.length := by
  simp [wireI32, Slice.length]

private lemma wireI32_getD (s : Slice Std.I32) (i : ℕ) :
    (wireI32 s).getD i 0 = (s.val[i]!).val := by
  unfold wireI32
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
  cases s.val[i]? <;> rfl

/-- `validate_dimension_count` checks `minimum != maximum`, then `dimensions == 0`, then
`dimensions > i32::MAX`, in that order on every `usize` width. -/
theorem validate_dimension_count_spec (dimensions : Std.Usize) (minimum maximum : Std.U64) :
    ArrayControlKernel.validate_dimension_count dimensions minimum maximum =
      ok (if minimum.val ≠ maximum.val then .InconsistentDimensions
        else if dimensions.val = 0 then .ZeroDimensions
        else if 2147483647 < dimensions.val then .CountOverflow
        else .Ok) := by
  unfold ArrayControlKernel.validate_dimension_count
  by_cases hne : minimum.val = maximum.val
  · have hbeq : (minimum != maximum) = false := by
      rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq hne
    simp only [hbeq, hne, ne_eq, not_true_eq_false, ↓reduceIte]
    by_cases hz : dimensions.val = 0
    · have hdz : dimensions = 0#usize := UScalar.eq_of_val_eq hz
      simp [hdz]
    · have hdz : dimensions ≠ 0#usize := fun h => hz (by simp [h])
      simp only [hdz, hz, ↓reduceIte, lift, bind_ok]
      by_cases hbig : 2147483647 < dimensions.val
      · have hgt : dimensions > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
        simp [hgt, hbig]
      · have hgt : ¬ dimensions > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv, i32_max_usize]; exact hbig
        simp [hgt, hbig]
  · have hbeq : (minimum != maximum) = true := by
      rw [bne_iff_ne]; intro h; exact hne (congrArg UScalar.val h)
    simp [hbeq, hne]

private lemma slices_equal_i32_loop_spec (left right : Slice Std.I32)
    (hlen : left.length = right.length) :
    slices_equal_i32_loop left right 0#usize ⦃ b =>
      b = decide (∀ j < left.length, left.val[j]! = right.val[j]!) ⦄ := by
  wp_slice_loop' slices_equal_i32_loop body slices_equal_i32_loop.body
    measure (fun j : Std.Usize => left.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ left.length ∧
      ∀ t < j.val, left.val[t]! = right.val[t]!)
    as j ⟨hj, hpre⟩ if hlt' | hge
  · wp_idx left j as x rfl
    wp_idx right j as y rfl
    have hjr : j.val < right.val.length := by simp only [Slice.length] at hlen hlt' ⊢; omega
    rw [getElem_eq_getElem! _ _ hlt', getElem_eq_getElem! _ _ hjr]
    by_cases heq : left.val[j.val]! = right.val[j.val]!
    · have hbne : (left.val[j.val]! != right.val[j.val]!) = false := by simp [heq]
      simp only [hbne, Bool.false_eq_true, ↓reduceIte]
      have := slice_len_le_max left
      wp_add_one j as j1 hj1
      wp_ok
      refine ⟨⟨by omega, fun t ht => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp (hj1 ▸ ht) with ht | rfl
      · exact hpre t ht
      · exact heq
    · have hbne : (left.val[j.val]! != right.val[j.val]!) = true := by
        rw [bne_iff_ne]; exact heq
      simp only [hbne, ↓reduceIte]
      wp_ok
      symm
      rw [decide_eq_false_iff_not]
      exact fun hall => heq (hall j.val hlt')
  · wp_ok
    symm
    rw [decide_eq_true_eq]
    intro t ht
    exact hpre t (by omega)
  · exact ⟨Nat.zero_le _, fun _ ht => absurd ht (Nat.not_lt_zero _)⟩

/-- `slices_equal_i32` decides lane-wise equality of two `i32` slices. -/
theorem slices_equal_i32_spec (left right : Slice Std.I32) :
    slices_equal_i32 left right = ok (decide (left.val = right.val)) := by
  unfold slices_equal_i32
  by_cases hlen : left.length = right.length
  · have hbne : (Slice.len left != Slice.len right) = false := by
      rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq hlen
    simp only [hbne, Bool.false_eq_true, ↓reduceIte]
    obtain ⟨b, hb, hbp⟩ := wp_spec_to_exists (slices_equal_i32_loop_spec left right hlen)
    rw [hb]; congr 1; rw [hbp]
    apply decide_eq_decide.mpr
    constructor
    · intro h
      apply List.ext_getElem hlen
      intro i hi hi'
      have := h i hi
      rwa [← getElem_eq_getElem! _ _ hi, ← getElem_eq_getElem! _ _ hi'] at this
    · intro h j hj; rw [h]
  · have hbne : (Slice.len left != Slice.len right) = true := by
      rw [bne_iff_ne]; intro h; exact hlen (congrArg UScalar.val h)
    simp only [hbne, ↓reduceIte]
    congr 1
    symm
    rw [decide_eq_false_iff_not]
    exact fun h => hlen (congrArg List.length h)

/-- **`Construction.topologyNew`** for `MpiTopology::new` (`topology.rs`), staged in Rust's exact
execution order under `MpiSemantics`:
- intercommunicators return `InterCommunicatorUnsupported` before any collective;
- otherwise `validate_dimension_count` reduces `M as u64` with `allreduceMin` and `allreduceMax`
  and returns `InconsistentDimensions`, `ZeroDimensions`, or `CountOverflow` before `validate_grid`;
- otherwise every rank runs `validate_grid` (`validate_grid_nonzero`, `checked_product`,
  `validate_grid_dims_against_comm`) and gates its validity via `gate_word` -> `allreduceMin` ->
  `gate_outcome` (`LocalFailed` preserves the rank's `controlError`, `PeerFailed` returns
  `CollectivePreconditionFailed` before the grid reductions);
- on `Proceed`, every rank reduces its validated `i32` process grid with `allreduceMin` and
  `allreduceMax` and compares them with `slices_equal_i32`, returning `InconsistentProcessGrid` on
  mismatch and `.ok (vals (grids r))` on agreement (Cartesian creation follows natively). -/
theorem topologyNew_final (sem : MpiSemantics k) (interCommunicator : Bool)
    (dims : Fin k → Std.Usize) (commSize : Std.I32) (grids : Fin k → Slice Std.Usize)
    (hglen : ∀ s, (grids s).length = (dims s).val) (r : Fin k) :
    (interCommunicator = true →
      topologyNew Usize.max 2147483647 interCommunicator (fun s => (dims s).val) commSize.val
        (fun s => vals (grids s)) r = .error .interCommunicatorUnsupported) ∧
    (interCommunicator = false →
      ∀ (dimMin dimMax : Std.U64),
        [(dimMin.val : ℤ)] = sem.allreduceMin (fun s => [((UScalar.cast .U64 (dims s)).val : ℤ)]) r →
        [(dimMax.val : ℤ)] = sem.allreduceMax (fun s => [((UScalar.cast .U64 (dims s)).val : ℤ)]) r →
        ∃ dc, ArrayControlKernel.validate_dimension_count (dims r) dimMin dimMax = ok dc ∧
          match dc with
          | .InconsistentDimensions =>
            topologyNew Usize.max 2147483647 interCommunicator (fun s => (dims s).val) commSize.val
              (fun s => vals (grids s)) r = .error .inconsistentDimensions
          | .ZeroDimensions =>
            topologyNew Usize.max 2147483647 interCommunicator (fun s => (dims s).val) commSize.val
              (fun s => vals (grids s)) r = .error .zeroDimensions
          | .CountOverflow =>
            topologyNew Usize.max 2147483647 interCommunicator (fun s => (dims s).val) commSize.val
              (fun s => vals (grids s)) r = .error .countOverflow
          | .Ok =>
            ∀ (out : Fin k → Slice Std.I32), (∀ s, (grids s).length = (out s).length) →
              ∃ (nz : Fin k → core.result.Result Unit ArrayControlKernelError)
                (localOk : Fin k → Bool)
                (gridDims : Fin k → Slice Std.I32)
                (word : Fin k → Std.I32),
                (∀ s, validate_grid_nonzero (grids s) = ok (nz s) ∧
                  match nz s with
                  | .Err _ => localOk s = false
                  | .Ok _ => ∃ p, LayoutKernel.checked_product (grids s) = ok p ∧
                      match p with
                      | .Err _ => localOk s = false
                      | .Ok gs => ∃ res,
                          validate_grid_dims_against_comm (grids s) gs commSize (out s) = ok res ∧
                          localOk s = (match res.1 with | .Ok _ => true | .Err _ => false) ∧
                          gridDims s = res.2) ∧
                (∀ s, gate_word (localOk s) = ok (word s)) ∧
                ∀ (reducedGate : Std.I32),
                  [reducedGate.val] = sem.allreduceMin (fun s => [(word s).val]) r →
                  ∃ go, gate_outcome (localOk r) reducedGate = ok go ∧
                    match go with
                    | .LocalFailed => ∃ e,
                        gridError Usize.max 2147483647 (vals (grids r)) commSize.val = some e ∧
                        topologyNew Usize.max 2147483647 interCommunicator (fun s => (dims s).val)
                          commSize.val (fun s => vals (grids s)) r = .error (controlError e)
                    | .PeerFailed =>
                        topologyNew Usize.max 2147483647 interCommunicator (fun s => (dims s).val)
                          commSize.val (fun s => vals (grids s)) r =
                            .error .collectivePreconditionFailed
                    | .Proceed =>
                      ∀ (gridMin gridMax : Slice Std.I32),
                        wireI32 gridMin = sem.allreduceMin (fun s => wireI32 (gridDims s)) r →
                        wireI32 gridMax = sem.allreduceMax (fun s => wireI32 (gridDims s)) r →
                        ∃ eq, slices_equal_i32 gridMin gridMax = ok eq ∧
                          topologyNew Usize.max 2147483647 interCommunicator (fun s => (dims s).val)
                            commSize.val (fun s => vals (grids s)) r =
                              if eq then .ok (vals (grids r))
                              else .error .inconsistentProcessGrid) := by
  refine ⟨fun ht => by simp [topologyNew, ht], fun hf dimMin dimMax hmin hmax => ?_⟩
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl)] at hmin
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl)] at hmax
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hmin hmax
  have hcast (s : Fin k) : ((UScalar.cast .U64 (dims s)).val : ℤ) = ((dims s).val : ℤ) := by
    have hb : (dims s).val < 2 ^ 64 := by
      have h1 := (dims s).hBounds
      rcases System.Platform.numBits_eq with h | h <;> simp [h] at h1 <;> omega
    have hval : (UScalar.cast .U64 (dims s)).val = (dims s).val := by
      rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt hb
    exact congrArg Nat.cast hval
  have hminNat : dimMin.val = univ.inf' univ_nonempty (fun s => (dims s).val) := by
    have : (dimMin.val : ℤ) = ((univ.inf' univ_nonempty fun s => (dims s).val : ℕ) : ℤ) := by
      rw [hmin, ← inf'_cast]; congr 1; funext s; exact hcast s
    exact Nat.cast_inj.mp this
  have hmaxNat : dimMax.val = univ.sup' univ_nonempty (fun s => (dims s).val) := by
    have : (dimMax.val : ℤ) = ((univ.sup' univ_nonempty fun s => (dims s).val : ℕ) : ℤ) := by
      rw [hmax, ← sup'_cast]; congr 1; funext s; exact hcast s
    exact Nat.cast_inj.mp this
  refine ⟨_, validate_dimension_count_spec (dims r) dimMin dimMax, ?_⟩
  by_cases hdimEq : dimMin.val ≠ dimMax.val
  · rw [ite_eq_left hdimEq]
    unfold topologyNew
    simp only [hf, Bool.false_eq_true, ↓reduceIte]
    rw [← hminNat, ← hmaxNat, ite_eq_left hdimEq]
  · rw [ite_eq_right hdimEq]
    have hdimEq' : univ.inf' univ_nonempty (fun s => (dims s).val) =
        univ.sup' univ_nonempty (fun s => (dims s).val) := by
      rw [← hminNat, ← hmaxNat]; exact not_not.mp hdimEq
    by_cases hzero : (dims r).val = 0
    · simp only [hzero, ↓reduceIte]
      unfold topologyNew
      simp only [hf, Bool.false_eq_true, ↓reduceIte, hdimEq', ne_eq, not_true_eq_false, hzero]
    · simp only [hzero, ↓reduceIte]
      by_cases hbig : 2147483647 < (dims r).val
      · simp only [hbig, ↓reduceIte]
        unfold topologyNew
        simp only [hf, Bool.false_eq_true, ↓reduceIte, hdimEq', ne_eq, not_true_eq_false, hzero,
          hbig]
      · simp only [hbig, ↓reduceIte]
        intro out hout
        have hallDims : ∀ s, (dims s).val = (dims r).val := fun s =>
          (inf'_eq_sup'_iff univ_nonempty (fun t => (dims t).val)).mp hdimEq' s (mem_univ s) r
            (mem_univ r)
        have hstep : ∀ s, ∃ (nz : core.result.Result Unit ArrayControlKernelError)
            (locOk : Bool) (gd : Slice Std.I32),
            (validate_grid_nonzero (grids s) = ok nz ∧
              match nz with
              | .Err _ => locOk = false
              | .Ok _ => ∃ p, LayoutKernel.checked_product (grids s) = ok p ∧
                  match p with
                  | .Err _ => locOk = false
                  | .Ok gs => ∃ res,
                      validate_grid_dims_against_comm (grids s) gs commSize (out s) = ok res ∧
                      locOk = (match res.1 with | .Ok _ => true | .Err _ => false) ∧
                      gd = res.2) ∧
            (locOk = (gridError Usize.max 2147483647 (vals (grids s)) commSize.val).isNone) ∧
            (locOk = true → gd.length = (dims r).val ∧
              ∀ j < (dims r).val, (gd.val[j]!).val = (((grids s).val[j]!).val : ℤ)) := by
          intro s
          obtain ⟨nz, hnz, hrest⟩ := validate_grid_final (grids s) commSize (out s) (hout s)
          cases nz with
          | Err e =>
            obtain ⟨a, rfl, hge⟩ := hrest
            exact ⟨.Err (.ZeroExtent a), false, out s, ⟨hnz, rfl⟩, by simp [hge],
              fun h => by cases h⟩
          | Ok u =>
            obtain ⟨p, hp, hprest⟩ := hrest
            cases p with
            | Err e =>
              obtain ⟨rfl, hge⟩ := hprest
              exact ⟨.Ok (), false, out s, ⟨hnz, .Err .SizeOverflow, hp, rfl⟩, by simp [hge],
                fun h => by cases h⟩
            | Ok gs =>
              obtain ⟨⟨r1, o1⟩, hres, hge⟩ := hprest
              obtain ⟨res', hres', hpost⟩ :=
                validate_grid_dims_against_comm_spec (grids s) gs commSize (out s)
              obtain rfl := Result.ok_injective (hres.symm.trans hres')
              have hpost' :
                  (if commSize.val < 0 then
                    (r1, o1) = (.Err .CountOverflow, out s)
                  else if (gs.val : ℤ) ≠ commSize.val then
                    ∃ cs : Std.Usize, (cs.val : ℤ) = commSize.val ∧
                      (r1, o1) = (.Err (.CommunicatorSizeMismatch gs cs), out s)
                  else if ∃ j < (grids s).length, 2147483647 < ((grids s).val[j]!).val then
                    (r1, o1) = (.Err .CountOverflow, out s)
                  else
                    r1 = .Ok () ∧
                      o1.val.map (fun x => x.val) = (grids s).val.map (fun d => (d.val : ℤ))) := by
                simpa [GridDimsPost, hout s] using hpost
              cases r1 with
              | Err e =>
                have hnone : gridError Usize.max 2147483647 (vals (grids s)) commSize.val ≠ none := by
                  rw [hge]
                  split_ifs at hpost'
                  · obtain ⟨he, -⟩ := Prod.mk.inj hpost'; cases he; simp [gridErrorToTopologyLocal]
                  · obtain ⟨cs, -, hpair⟩ := hpost'
                    obtain ⟨he, -⟩ := Prod.mk.inj hpair; cases he; simp [gridErrorToTopologyLocal]
                  · obtain ⟨he, -⟩ := Prod.mk.inj hpost'; cases he; simp [gridErrorToTopologyLocal]
                  · cases hpost'.1
                exact ⟨.Ok (), false, o1, ⟨hnz, .Ok gs, hp, ⟨.Err e, o1⟩, hres, rfl, rfl⟩,
                  by cases h : gridError Usize.max 2147483647 (vals (grids s)) commSize.val
                     · exact absurd h hnone
                     · rfl,
                  fun h => by cases h⟩
              | Ok u' =>
                have hmap : o1.val.map (fun x => x.val) = (grids s).val.map (fun d => (d.val : ℤ)) := by
                  split_ifs at hpost'
                  · cases (Prod.mk.inj hpost').1
                  · obtain ⟨_, _, hpair⟩ := hpost'; cases (Prod.mk.inj hpair).1
                  · cases (Prod.mk.inj hpost').1
                  · exact hpost'.2
                have hgl : (grids s).length = (dims r).val := (hglen s).trans (hallDims s)
                have hol : o1.length = (dims r).val := by
                  have := congrArg List.length hmap
                  simpa [Slice.length, hgl] using this
                refine ⟨.Ok (), true, o1, ⟨hnz, .Ok gs, hp, ⟨.Ok (), o1⟩, hres, rfl, rfl⟩,
                  by simp [hge], fun _ => ⟨hol, fun j hj => ?_⟩⟩
                have hj1 : j < o1.val.length := by simpa [Slice.length, hol] using hj
                have hj2 : j < (grids s).val.length := by simpa [Slice.length, hgl] using hj
                have hget := congrArg (fun l => l.getD j 0) hmap
                simp only [List.getD, List.getElem?_map, List.getElem?_eq_getElem hj1,
                  List.getElem?_eq_getElem hj2, Option.map_some, Option.getD_some,
                  getElem_eq_getElem! _ _ hj1, getElem_eq_getElem! _ _ hj2] at hget
                exact hget
        choose nz localOk gridDims hgrid hokEq hgdVal using hstep
        obtain ⟨word, hword, hgate⟩ := gate_composed sem localOk r
        refine ⟨nz, localOk, gridDims, word, hgrid, hword, fun reducedGate hredGate => ?_⟩
        have hgo := hgate reducedGate hredGate
        refine ⟨_, hgo, ?_⟩
        have hflags : (fun s => (gridError Usize.max 2147483647 (vals (grids s)) commSize.val).isNone) =
            localOk := funext fun s => (hokEq s).symm
        unfold topologyNew
        simp only [hf, Bool.false_eq_true, ↓reduceIte, hdimEq', ne_eq, not_true_eq_false, hzero,
          hbig, hflags]
        by_cases hcv : collectiveValid (R := univ) univ_nonempty localOk = true
        · simp only [hcv, ↓reduceIte, not_true_eq_false]
          have hallOk : ∀ s, localOk s = true := fun s =>
            (collectiveValid_iff univ_nonempty localOk).mp hcv s (mem_univ s)
          intro gridMin gridMax hgmin hgmax
          have hgLen : ∀ s, (wireI32 (gridDims s)).length = (dims r).val := fun s => by
            rw [wireI32_length]; exact (hgdVal s (hallOk s)).1
          rw [sem.allreduceMin_lanes (dims r).val _ hgLen] at hgmin
          rw [sem.allreduceMax_lanes (dims r).val _ hgLen] at hgmax
          have hminLen : gridMin.length = (dims r).val := by
            have := congrArg List.length hgmin
            rwa [wireI32_length, List.length_ofFn] at this
          have hmaxLen : gridMax.length = (dims r).val := by
            have := congrArg List.length hgmax
            rwa [wireI32_length, List.length_ofFn] at this
          refine ⟨_, slices_equal_i32_spec gridMin gridMax, ?_⟩
          have hiff : gridMin.val = gridMax.val ↔
              reductionsEqual (fun s => vals (grids s)) (dims r).val := by
            have hlane : ∀ j (hj : j < (dims r).val),
                (gridMin.val[j]!).val = ((univ.inf' univ_nonempty
                  fun s => (vals (grids s)).getD j 0 : ℕ) : ℤ) ∧
                (gridMax.val[j]!).val = ((univ.sup' univ_nonempty
                  fun s => (vals (grids s)).getD j 0 : ℕ) : ℤ) := by
              intro j hj
              have hfun : (fun s => (wireI32 (gridDims s)).getD j 0) =
                  fun s => (((vals (grids s)).getD j 0 : ℕ) : ℤ) := by
                funext s
                rw [wireI32_getD, (hgdVal s (hallOk s)).2 j hj]
                have hjs : j < (grids s).val.length := by
                  have := (hglen s).trans (hallDims s)
                  simpa [Slice.length] using hj.trans_eq this.symm
                simp only [vals, List.getD, List.getElem?_map, List.getElem?_eq_getElem hjs,
                  Option.map_some, Option.getD_some, ← getElem_eq_getElem! _ _ hjs]
              have h1 := congrArg (fun l => l.getD j 0) hgmin
              have h2 := congrArg (fun l => l.getD j 0) hgmax
              simp only [wireI32_getD] at h1 h2
              rw [h1, List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hj,
                Option.getD_some, Fin.val_mk]
              rw [h2, List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hj,
                Option.getD_some, Fin.val_mk]
              have h1' : (fun x => ((gridDims x).val[j]!).val) =
                  fun s => (((vals (grids s)).getD j 0 : ℕ) : ℤ) := by
                funext s
                rw [← wireI32_getD (gridDims s) j]
                exact congrFun hfun s
              rw [h1', inf'_cast, sup'_cast]
              exact ⟨rfl, rfl⟩
            constructor
            · intro heq j hj
              have ⟨h1, h2⟩ := hlane j hj
              have hv : (gridMin.val[j]!).val = (gridMax.val[j]!).val := by rw [heq]
              rw [h1, h2] at hv
              exact Nat.cast_inj.mp hv
            · intro hred
              apply List.ext_getElem (hminLen.trans hmaxLen.symm)
              intro j hj1 hj2
              have hj : j < (dims r).val := hminLen ▸ hj1
              have ⟨h1, h2⟩ := hlane j hj
              apply IScalar.eq_of_val_eq
              rw [getElem_eq_getElem! _ _ hj1, getElem_eq_getElem! _ _ hj2, h1, h2, hred j hj]
          by_cases heq : gridMin.val = gridMax.val
          · simp [heq, hiff.mp heq]
          · simp [heq, mt hiff.mpr heq]
        · simp only [hcv, Bool.false_eq_true, ↓reduceIte, not_false_eq_true]
          by_cases hloc : localOk r = true
          · have hnone : gridError Usize.max 2147483647 (vals (grids r)) commSize.val = none :=
              Option.isNone_iff_eq_none.mp ((hokEq r).symm.trans hloc)
            simp [hloc, hnone]
          · simp only [hloc]
            have hsome : (gridError Usize.max 2147483647 (vals (grids r)) commSize.val).isNone =
                false := by
              rw [← hokEq r]; exact Bool.eq_false_iff.mpr hloc
            cases hge : gridError Usize.max 2147483647 (vals (grids r)) commSize.val with
            | none => simp [hge] at hsome
            | some e => exact ⟨e, rfl, rfl⟩

end PencilSpec.Impl.Array.TopologyProtocolRefinement
