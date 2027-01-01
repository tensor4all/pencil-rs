import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Algorithm.Array.CollectiveProtocol.Model
import PencilSpec.Algorithm.Array.CollectiveProtocol.Observation
import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.CollectiveDecisionRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.LayoutPreflightRefinement
import PencilSpec.Impl.Array.Layout.GatherUnpack

/-!
# Gather protocol and observation refinements composed under `MpiSemantics`

Refines the gather collective and observation definitions of `Algorithm.Array.Collectives.Gather`
and `Algorithm.Array.CollectiveProtocol.{Model, Observation}` (`gather` / `gather_layout` in
`collectives.rs`):
- `gatherFirst_final`: `local_first` composed with `MPI_Allreduce(MIN, u64, 1)` computes
  `Collectives.Gather.first`.
- `observationFirst_final`: `gather_first_rank` maps the reduced `first_nonempty` (or sentinel
  `size`) to `Observation.first`.
- `needSeed_final`: `gather_need_seed` decides `Model.needSeed`.
- `observationSend_final` / `observationReceive_final`: `gather_send_message` and
  `gather_receive_message` compute `Observation.send` and `Observation.receive` for arbitrary
  rank-local block counts carried by `Inputs.counts`.
- `gatherResult_final`: full pre-`Comm_dup` admission and post-admission composition for
  `gather_layout`:
  1. `prepare_layout` (`LayoutPreflight.prepareLayout`, refined by `prepareLayout_final`),
     rejecting mismatched roots (`descriptorMismatch`) and layout/count failures;
  2. root validation gate (`agree_preflight`: local `rootOutOfBounds`, peer `preconditionFailed`);
  3. ZST gate (`size_of::<T>() == 0` -> `zeroSizedTypeUnsupported`);
  4. `build_gather_metadata` gate (local error or peer `preconditionFailed`);
  5. local rank/count conversion gate (local `countOverflow` or peer `preconditionFailed`);
  6. `MPI_Allreduce(MAX, u64, 1)` (`maximum_count`) and `MPI_Allreduce(MIN, u64, 1)`
     (`first_nonempty`), consistency check against BOTH received words, and the two root
     reservations (`global`, `scratch`) gated by `agree_preflight` (`allocationFailed` /
     `preconditionFailed`) before `Comm_dup`;
  7. admitted `gather_first_rank`, `gather_need_seed`, `gather_send_message`,
     `gather_receive_message` matching `Observation.{first, send, receive, rendezvous}` on
     `obsInputsOf` derived from the agreed metadata, explicit native seed/payload delivery, and
     the root `unpack_block` rank loop over `received` refining `Collectives.Gather.result`.
-/

namespace PencilSpec.Impl.Array.GatherProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.SpatialRemap.Routing
open PencilSpec.Algorithm.Array.Collectives.Gather
open PencilSpec.Algorithm.Array.CollectiveProtocol
open PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
open PencilSpec.Algorithm.Array.CollectiveProtocol.Model
open PencilSpec.Algorithm.Array.CollectiveProtocol.Observation
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.CollectiveDecisionRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.LayoutPreflightRefinement
open PencilSpec.Impl.Array.Layout.GatherUnpack

/-- Public `CollectiveError` outcomes reachable in `gather_layout`. -/
inductive GatherErr where
  | descriptorMismatch
  | preparationFailed
  | countOverflow
  | preconditionFailed
  | allocationFailed
  | rootOutOfBounds (root : ℤ) (size : ℕ)
  | storageLengthMismatch (required actual : ℕ)
  | zeroSizedTypeUnsupported
  deriving DecidableEq, Repr

/-- Maps a `prepare_layout` (`LayoutPreflight.Error`) outcome to `GatherErr`. -/
def ofLayoutError : LayoutPreflight.Error → GatherErr
  | .descriptorMismatch => .descriptorMismatch
  | .preparationFailed => .preparationFailed
  | .countOverflow => .countOverflow
  | .preconditionFailed => .preconditionFailed
  | .allocationFailed => .allocationFailed

/-- `agree_preflight` error semantics over `GatherErr`: succeeds iff every rank succeeds;
otherwise preserves a rank's own local error and maps an `ok` rank to `peer`. -/
def agreeErr {R : ℕ} [NeZero R] {γ : Type} (peer : GatherErr)
    (results : Fin R → Except GatherErr γ) (r : Fin R) : Except GatherErr γ :=
  if PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
      fun s => (results s).isOk then
    results r
  else match results r with
    | .error e => .error e
    | .ok _ => .error peer

private lemma agreeErr_gate_step {R : ℕ} [NeZero R] {γ : Type} (sem : MpiSemantics R)
    (peer : GatherErr) (res : Fin R → Except GatherErr γ) (r : Fin R) :
    ∃ word : Fin R → Std.I32, (∀ s, gate_word (res s).isOk = ok (word s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ go, gate_outcome (res r).isOk reduced = ok go ∧
          match go with
          | .Proceed => ∃ v, res r = .ok v ∧ agreeErr peer res r = .ok v ∧
              ∀ s, (res s).isOk = true
          | .LocalFailed => ∃ e, res r = .error e ∧ agreeErr peer res r = .error e
          | .PeerFailed => (∃ s, (res s).isOk = false) ∧
              agreeErr peer res r = .error peer := by
  obtain ⟨word, hword, hgate⟩ := gate_composed sem (fun s => (res s).isOk) r
  refine ⟨word, hword, fun reduced hred => ⟨_, hgate reduced hred, ?_⟩⟩
  unfold agreeErr
  by_cases hcv : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
      (fun s => (res s).isOk) = true
  · simp only [hcv, ↓reduceIte]
    have hall : ∀ s, (res s).isOk = true := fun s =>
      (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hcv s
        (mem_univ s)
    cases hr : res r with
    | error e => have := hall r; rw [hr] at this; cases this
    | ok v => exact ⟨v, rfl, rfl, hall⟩
  · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
    have hex : ∃ s, (res s).isOk = false := by
      by_contra hall
      push Not at hall
      exact hcv ((PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mpr
        fun s _ => Bool.eq_true_of_not_eq_false (hall s))
    cases hr : res r with
    | error e => exact ⟨e, rfl, rfl⟩
    | ok v => exact ⟨hex, rfl⟩

/-- Matches a Rust `GatherMessage` against an `Observation.Message n` by rank indices and count. -/
def messageMatches {n : ℕ} : GatherMessage → Message n → Prop
  | .Seed s r, .seed s' r' => s.val = s'.val ∧ r.val = r'.val
  | .Payload s r c, .payload s' r' c' => s.val = s'.val ∧ r.val = r'.val ∧ c.val = c'
  | _, _ => False

/-- Derives the `CollectiveProtocol` observation inputs directly from agreed gather metadata
(`tableCount p order extra`) and `root`. -/
noncomputable def obsInputsOf {N M R : ℕ} (p : Pencil N M) (order : RankOrder p R)
    (extra : ℕ) (root : Fin R) (shape : WireShape := {}) : Inputs R where
  api := fun _ => .gather
  fault := "none"
  bad := ∅
  root := root
  nonempty := univ.filter fun s => tableCount p order extra s ≠ 0
  batches := 1
  shape := shape
  counts := some (tableCount p order extra)

lemma obsInputsOf_count {N M R : ℕ} [NeZero R] (p : Pencil N M) (order : RankOrder p R)
    (extra : ℕ) (root i : Fin R) (shape : WireShape := {}) :
    Observation.count (obsInputsOf p order extra root shape) i = tableCount p order extra i := rfl

lemma obsInputsOf_scenario {N M R : ℕ} [NeZero R] (p : Pencil N M) (order : RankOrder p R)
    (extra : ℕ) (root : Fin R) (shape : WireShape := {}) (hvalid : shape.valid = true) :
    Plan.scenario (obsInputsOf p order extra root shape) = true := by
  simp [Plan.scenario, obsInputsOf, Plan.mixed, Plan.allowedFault, hvalid]

/-- Mismatched `root` words across ranks cannot pass `LayoutPreflight.prepareLayout`: once headers
and readiness pass, the descriptor `u32` MIN/MAX comparison rejects with `.descriptorMismatch`. -/
theorem prepareLayout_mismatched_roots {R : ℕ} [NeZero R]
    (calls : Fin R → LayoutPreflight.Call) (m : LayoutPreflight.Machine R) (r : Fin R)
    (hbound : ∀ s, (calls s).Bounded)
    (hperm : ∀ s, (calls s).perm.length = (calls s).shape.length)
    (hgrid : ∀ s, (calls s).grid.length = (calls s).decomp.length)
    (s t : Fin R) (hdiff : (calls s).root ≠ (calls t).root) :
    (∀ gc, LayoutPreflight.prepareLayout calls m r ≠ .ok gc) ∧
    (PencilSpec.Spec.Array.Collectives.CollectiveAgree univ
        (fun u => (calls u).header m.usizeMax) true →
      PencilSpec.Spec.Array.Collectives.CollectiveAllValid univ
        (fun u => (calls u).ready m.usizeMax (m.allocates u)) true →
      LayoutPreflight.prepareLayout calls m r = .error .descriptorMismatch) := by
  have hpayNe : (calls s).payload ≠ (calls t).payload := by
    intro hpay
    have hw : (calls s).words = (calls t).words := LayoutPreflight.halves_injective hpay
    simp only [LayoutPreflight.Call.words, List.append_assoc, List.cons_append, List.nil_append,
      List.cons.injEq, true_and] at hw
    obtain ⟨-, hsh, hdc, hw⟩ := hw
    obtain ⟨-, hw⟩ := List.append_inj hw hsh
    obtain ⟨-, hw⟩ := List.append_inj hw hdc
    obtain ⟨-, hw⟩ := List.append_inj hw (by rw [hperm s, hperm t, hsh])
    obtain ⟨hex, hw⟩ := List.cons.inj hw
    obtain ⟨-, hw⟩ := List.append_inj hw hex
    obtain ⟨-, hw⟩ := List.append_inj hw (by rw [hgrid s, hgrid t, hdc])
    exact hdiff (List.cons.inj hw).1
  have hnotPay : ¬ PencilSpec.Spec.Array.Collectives.CollectiveAgree univ
      (fun u => (calls u).payload) true := fun h =>
    hpayNe (h.mp rfl s (mem_univ s) t (mem_univ t))
  have hc := LayoutPreflight.prepareLayout_contract calls m hbound
  refine ⟨fun gc hok => ?_, fun hhdr hready => hc.2.2.1 hhdr hready hnotPay r⟩
  by_cases hhdr : PencilSpec.Spec.Array.Collectives.CollectiveAgree univ
      (fun u => (calls u).header m.usizeMax) true
  · by_cases hready : PencilSpec.Spec.Array.Collectives.CollectiveAllValid univ
        (fun u => (calls u).ready m.usizeMax (m.allocates u)) true
    · rw [hc.2.2.1 hhdr hready hnotPay r] at hok; cases hok
    · have hrf : PencilSpec.Spec.Array.Collectives.CollectiveAllValid univ
          (fun u => (calls u).ready m.usizeMax (m.allocates u)) false := by
        simpa [PencilSpec.Spec.Array.Collectives.CollectiveAllValid] using hready
      rw [hc.2.1 hhdr hrf r] at hok; cases hok
  · rw [hc.1 hhdr r] at hok; cases hok

/-! ## `Collectives.Gather.first` -/

/-- **`Collectives.Gather.first`** (`gather` -> `gather_layout` -> `local_first`,
`MPI_Allreduce(MIN, u64, 1)`): each rank computes `local_first(count, rank, R)` and reduces by
`MPI_Allreduce(MIN, u64, 1)` to obtain `Collectives.Gather.first counts root`. -/
theorem gatherFirst_final {R : ℕ} [NeZero R] (sem : MpiSemantics R)
    (counts : Fin R → ℕ) (root r : Fin R)
    (count rank size : Fin R → Std.Usize)
    (hcount : ∀ s, (count s).val = counts s)
    (hrank : ∀ s, (rank s).val = s.val)
    (hsize : ∀ s, (size s).val = R) :
    ∃ lf : Fin R → Std.Usize,
      (∀ s, local_first (count s) (rank s) (size s) = ok (lf s)) ∧
      ∀ reduced : Std.U64,
        [(reduced.val : ℤ)] = sem.allreduceMin (fun s => [((lf s).val : ℤ)]) r →
        reduced.val = Collectives.Gather.first counts root := by
  choose lf hlfOk hlfVal using fun s =>
    localFirst_final counts s (count s) (rank s) (size s) (hcount s) (hrank s) (hsize s)
  refine ⟨lf, hlfOk, fun reduced hred => ?_⟩
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl)] at hred
  have hget := congrArg (fun l => l.getD 0 0) hred
  have hget' : (reduced.val : ℤ) = univ.inf' univ_nonempty fun s => ((lf s).val : ℤ) := by
    simpa using hget
  have hfun : (fun s : Fin R => ((lf s).val : ℤ)) = fun s => (localFirst counts s : ℤ) :=
    funext fun s => congrArg (Nat.cast (R := ℤ)) (hlfVal s)
  rw [hfun, inf'_cast] at hget'
  exact Int.ofNat.inj hget'

/-- Links `Collectives.Gather.first` on block counts to the `first_nonempty` index used by
`Observation.first` and `Model.needSeed`. -/
lemma gatherFirst_eq_min'_or_size {R : ℕ} [NeZero R] (counts : Fin R → ℕ) (root : Fin R)
    (nonempty : Finset (Fin R)) (hmem : ∀ s, s ∈ nonempty ↔ counts s ≠ 0) :
    Collectives.Gather.first counts root =
      if h : nonempty.Nonempty then (nonempty.min' h).val else R := by
  by_cases h : nonempty.Nonempty
  · rw [dite_eq_left h]
    have hmin_mem : nonempty.min' h ∈ nonempty := Finset.min'_mem nonempty h
    have hmin_ne : counts (nonempty.min' h) ≠ 0 := (hmem _).mp hmin_mem
    have hmin_le : ∀ i : Fin R, counts i ≠ 0 → nonempty.min' h ≤ i := fun i hi =>
      Finset.min'_le nonempty i ((hmem i).mpr hi)
    exact first_nonempty counts root (nonempty.min' h) hmin_ne hmin_le
  · rw [dite_eq_right h]
    have hall : ∀ s : Fin R, counts s = 0 := fun s => by
      by_contra hne
      exact h ⟨s, (hmem s).mpr hne⟩
    exact first_empty counts root hall

/-! ## `CollectiveProtocol.Observation.first` -/

/-- **`CollectiveProtocol.Observation.first`** (`gather` -> `gather_layout` ->
`gather_first_rank`): given the reduced `first_nonempty` index (`min' p.nonempty` when nonempty,
else sentinel `n`), `gather_first_rank` returns `(Observation.first p).val`. -/
theorem observationFirst_final {n : ℕ} [NeZero n] (p : Inputs n)
    (firstNonempty size root : Std.Usize)
    (hsize : size.val = n) (hroot : root.val = p.root.val)
    (hfirst : firstNonempty.val =
      if h : p.nonempty.Nonempty then (p.nonempty.min' h).val else n) :
    ∃ res, gather_first_rank firstNonempty size root = ok res ∧
      res.val = (Observation.first p).val := by
  unfold gather_first_rank Observation.first
  by_cases h : p.nonempty.Nonempty
  · rw [dite_eq_left h] at hfirst ⊢
    have hlt : firstNonempty < size := by
      have : (p.nonempty.min' h).val < n := (p.nonempty.min' h).isLt
      change firstNonempty.val < size.val
      omega
    exact ⟨firstNonempty, by simp [hlt], hfirst⟩
  · rw [dite_eq_right h] at hfirst ⊢
    have hnlt : ¬ firstNonempty < size := by
      change ¬ firstNonempty.val < size.val
      omega
    exact ⟨root, by simp [hnlt], hroot⟩

/-! ## `CollectiveProtocol.Model.needSeed` -/

/-- **`CollectiveProtocol.Model.needSeed`** (`gather` -> `gather_layout` -> `gather_need_seed`):
comparing `firstRank` (`Observation.first p`) against `root` decides `Model.needSeed p`. -/
theorem needSeed_final {n : ℕ} [NeZero n] (p : Inputs n)
    (firstRank root : Std.Usize)
    (hfirst : firstRank.val = (Observation.first p).val)
    (hroot : root.val = p.root.val) :
    gather_need_seed firstRank root = ok (Model.needSeed p) := by
  unfold gather_need_seed Model.needSeed
  have hne : (firstRank != root) = decide (firstRank.val ≠ root.val) := by
    by_cases h : firstRank.val = root.val
    · have heq : firstRank = root := UScalar.eq_of_val_eq h
      simp [heq]
    · have hne' : firstRank ≠ root := fun e => h (congrArg UScalar.val e)
      simp [hne', h]
  rw [hne, hfirst, hroot]
  unfold Observation.first
  by_cases h : p.nonempty.Nonempty
  · rw [dite_eq_left h, dite_eq_left h]
    by_cases he : p.nonempty.min' h = p.root
    · simp [he]
    · have hv : (p.nonempty.min' h).val ≠ p.root.val := fun e => he (Fin.ext e)
      simp [he, hv]
  · simp [h]

/-! ## `CollectiveProtocol.Observation.send` and `Observation.receive` -/

/-- **`CollectiveProtocol.Observation.send`** (`gather` -> `gather_layout` ->
`gather_send_message`): returns the seed message for `first p` when a seed is needed and unsent,
and the rank's payload message (with real rank-local block count `Observation.count p i`) otherwise,
matching `Observation.send`. -/
theorem observationSend_final {n : ℕ} [NeZero n] (p : Inputs n) (x : Observation.Data n)
    (i : Fin n) (rank firstRank root count : Std.Usize) (ns : Bool)
    (hrank : rank.val = i.val)
    (hfirst : firstRank.val = (Observation.first p).val)
    (hroot : root.val = p.root.val)
    (hns : ns = Model.needSeed p)
    (hcount : count.val = Observation.count p i) :
    ∃ m, gather_send_message rank firstRank root ns x.seedSent count = ok m ∧
      messageMatches m (Observation.send p x i) := by
  unfold gather_send_message Observation.send
  have heqIff : rank = firstRank ↔ i = Observation.first p := by
    constructor
    · intro h; exact Fin.ext (hrank ▸ hfirst ▸ congrArg UScalar.val h)
    · intro h; exact UScalar.eq_of_val_eq (by rw [hrank, hfirst, h])
  subst hns
  by_cases hi : i = Observation.first p
  · have hrf : rank = firstRank := heqIff.mpr hi
    simp only [hrf, ↓reduceIte, hi, true_and]
    cases hnsv : Model.needSeed p <;> cases hss : x.seedSent <;>
      simp [messageMatches, hfirst, hroot, hcount, hi]
  · have hrf : rank ≠ firstRank := fun h => hi (heqIff.mp h)
    simp only [hrf, ↓reduceIte, hi, false_and]
    exact ⟨_, rfl, hrank, hroot, hcount⟩

/-- **`CollectiveProtocol.Observation.receive`** (`gather` -> `gather_layout` ->
`gather_receive_message`): returns the seed message from `first p` when a seed is needed and
unreceived, and rank `i`'s payload message (with real rank-local block count `Observation.count p i`)
otherwise, matching `Observation.receive`. -/
theorem observationReceive_final {n : ℕ} [NeZero n] (p : Inputs n) (x : Observation.Data n)
    (i : Fin n) (sourceRank firstRank root count : Std.Usize) (ns : Bool)
    (hsrc : sourceRank.val = i.val)
    (hfirst : firstRank.val = (Observation.first p).val)
    (hroot : root.val = p.root.val)
    (hns : ns = Model.needSeed p)
    (hcount : count.val = Observation.count p i) :
    ∃ m, gather_receive_message sourceRank firstRank root ns x.seedSent count = ok m ∧
      messageMatches m (Observation.receive p x i) := by
  unfold gather_receive_message Observation.receive
  subst hns
  cases hnsv : Model.needSeed p <;> cases hss : x.seedSent <;>
    simp [messageMatches, hsrc, hfirst, hroot, hcount]

/-! ## `Collectives.Gather.result` -/

private lemma tableCount_eq_extra_localLen {N M R : ℕ} (p : Pencil N M) (order : RankOrder p R)
    (extra : ℕ) (s : Fin R) : tableCount p order extra s = extra * localLen p order s := by
  unfold tableCount blockCount localLen Layout.localLen Pencil.layout
  rw [Nat.mul_comm]
  rfl

private lemma sup'_eq_sup_fin {R : ℕ} [NeZero R] (f : Fin R → ℕ) :
    univ.sup' univ_nonempty f = univ.sup f := by
  apply le_antisymm
  · exact Finset.sup'_le univ_nonempty f fun s hs => Finset.le_sup hs
  · exact Finset.sup_le fun s hs => Finset.le_sup' f hs

/-- `gather_layout` validates the same root word as `Call.words`. The invalid-word sentinel
and any root that does not fit in `i64` both produce the Rust error payload `-1`. -/
def checkGatherRoot (size rootWord : ℕ) : Except GatherErr (Fin size) :=
  if h : rootWord < size ∧ rootWord < 2 ^ 31 then .ok ⟨rootWord, h.1⟩
  else .error (.rootOutOfBounds (if rootWord < 2 ^ 63 then (rootWord : ℤ) else -1) size)

private theorem checkGatherRoot_ok {size word : ℕ} {root : Fin size}
    (h : checkGatherRoot size word = .ok root) : root.val = word := by
  unfold checkGatherRoot at h
  split at h
  · cases h; rfl
  · cases h

/-- The two summaries produced by `build_gather_metadata` after it has built the table. -/
structure Metadata where
  maximumCount : ℕ
  firstNonempty : ℕ

/-- `build_gather_metadata` on a valid Cartesian pencil. The `RankOrder` equivalence
accounts for `rank_at`, one initialized slot per rank, and in-range `ranges_at`;
`tableCount` is `block_count` on those extents (see `GatherAndGrid.blockCount_final`).
With nonnegative counts, all prefix additions fit iff the final total fits. The
only resource inputs are the ordered slots/blocks reservations, both of length `R`. -/
noncomputable def checkGatherMetadata {N M R : ℕ} [NeZero R]
    (p : Pencil N M) (order : RankOrder p R) (extra usizeMax globalCount viewLen : ℕ)
    (reserveSlots reserveBlocks : Bool) (r : Fin R) : Except GatherErr Metadata :=
  let counts := tableCount p order extra
  if !reserveSlots then .error .allocationFailed
  else if ∃ s, usizeMax < (p.box (order s).val).size ∨ usizeMax < counts s ∨
      2 ^ 31 ≤ counts s then .error .countOverflow
  else if !reserveBlocks then .error .allocationFailed
  else
    let total := (List.ofFn counts).sum
    if usizeMax < total then .error .countOverflow
    else if total ≠ globalCount then .error .preparationFailed
    else if counts r ≠ viewLen then .error (.storageLengthMismatch (counts r) viewLen)
    else .ok ⟨univ.sup counts, Collectives.Gather.first counts r⟩

private theorem checkGatherMetadata_own {N M R : ℕ} [NeZero R]
    (p : Pencil N M) (order : RankOrder p R) (extra usizeMax gc viewLen : ℕ)
    (slots blocks : Bool) (s : Fin R) (md : Metadata)
    (h : checkGatherMetadata p order extra usizeMax gc viewLen slots blocks s = .ok md) :
    viewLen = tableCount p order extra s := by
  by_contra hbad
  simp only [checkGatherMetadata, ite_eq_left (Ne.symm hbad)] at h
  split_ifs at h

/-- `gather_layout`'s rank, `u64` count/first and MPI `Count` conversions. `Fin R`
models the nonnegative MPI rank; `viewLen` is the same length checked by metadata. -/
def checkGatherCount {R : ℕ} (usizeMax : ℕ) (viewLen : Fin R → ℕ)
    (s : Fin R) : Except GatherErr Unit :=
  if s.val ≤ usizeMax ∧ viewLen s < 2 ^ 64 ∧ localFirst viewLen s < 2 ^ 64 ∧
      viewLen s < 2 ^ 31 then .ok () else .error .countOverflow

/-- **`Collectives.Gather.result`** (`gather` -> `gather_layout` -> `prepare_layout`,
root/ZST/metadata/count `agree_preflight` gates, `local_first`, `MPI_Allreduce(MAX/MIN, u64, 1)`,
consistency check + root global/scratch reservations gated by `agree_preflight`,
`gather_first_rank`, `gather_need_seed`, `gather_send_message`, `gather_receive_message`,
`unpack_block`):
composes all pre-`Comm_dup` admission stages with exact local/peer `GatherErr` outcomes, derives
`Observation` inputs `obsInputsOf` directly from the agreed metadata, connects `gather_send_message`
and `gather_receive_message` to `Observation.{send, receive, rendezvous}`, and under explicit
native seed and payload delivery proves the root `unpack_block` fold over `received` computes
`Collectives.Gather.result`. -/
theorem gatherResult_final {n M R : ℕ} [NeZero R] {α : Type}
    (sem : MpiSemantics R)
    (calls : Fin R → LayoutPreflight.Call) (m : LayoutPreflight.Machine R)
    (r : Fin R) (hbound : ∀ s, (calls s).Bounded)
    (hperm : ∀ s, (calls s).perm.length = (calls s).shape.length)
    (hgrid : ∀ s, (calls s).grid.length = (calls s).decomp.length) :
    match LayoutPreflight.prepareLayout calls m r with
    | .error e =>
      (Except.error (ofLayoutError e) : Except GatherErr (Option (List α))) =
        .error (ofLayoutError e)
    | .ok layoutGlobalCount =>
      let rootRes := fun s => checkGatherRoot R (calls s).root
        ∃ wordRoot : Fin R → Std.I32,
          (∀ s, gate_word (rootRes s).isOk = ok (wordRoot s)) ∧
          ∀ reducedRoot : Std.I32,
            [reducedRoot.val] = sem.allreduceMin (fun s => [(wordRoot s).val]) r →
            ∃ goRoot, gate_outcome (rootRes r).isOk reducedRoot = ok goRoot ∧
              match goRoot with
              | .LocalFailed =>
                rootRes r = .error (.rootOutOfBounds
                  (if (calls r).root < 2 ^ 63 then ((calls r).root : ℤ) else -1) R) ∧
                agreeErr .preconditionFailed rootRes r = .error (.rootOutOfBounds
                  (if (calls r).root < 2 ^ 63 then ((calls r).root : ℤ) else -1) R)
              | .PeerFailed =>
                agreeErr .preconditionFailed rootRes r = .error .preconditionFailed
              | .Proceed =>
                ∃ root : Fin R, (∀ s, rootRes s = .ok root) ∧
                root.val = (calls r).root ∧
                  if (calls r).layouts 0 = 0 then
                    ∃ wordZst : Fin R → Std.I32,
                      (∀ s, gate_word false = ok (wordZst s)) ∧
                      ∀ reducedZst : Std.I32,
                        [reducedZst.val] = sem.allreduceMin (fun s => [(wordZst s).val]) r →
                        gate_outcome false reducedZst = ok .LocalFailed ∧
                        agreeErr .zeroSizedTypeUnsupported
                          (fun _ => (Except.error .zeroSizedTypeUnsupported : Except GatherErr Unit))
                          r = .error .zeroSizedTypeUnsupported
                  else
                    ∀ (p : Pencil (n + 1) M) (order : RankOrder p R),
                      (∀ a, 0 < p.globalShape a) →
                      ∀ (extra : ℕ),
                      (∀ s, (calls s).shape = List.ofFn p.globalShape ∧
                        (calls s).decomp = List.ofFn (fun a => (p.dec a).val) ∧
                        (calls s).perm = List.ofFn (fun a => (p.perm a).val) ∧
                        (calls s).grid = List.ofFn p.parts ∧ (calls s).extra.prod = extra) →
                      layoutGlobalCount = extra * globalLen p →
                      ∀ (viewLen : Fin R → ℕ) (reserveSlots reserveBlocks : Fin R → Bool),
                      let metaRes := fun s => checkGatherMetadata p order extra m.usizeMax
                        layoutGlobalCount (viewLen s) (reserveSlots s) (reserveBlocks s) s
                      ∃ wordMeta : Fin R → Std.I32,
                        (∀ s, gate_word (metaRes s).isOk = ok (wordMeta s)) ∧
                        ∀ reducedMeta : Std.I32,
                          [reducedMeta.val] = sem.allreduceMin (fun s => [(wordMeta s).val]) r →
                          ∃ goMeta, gate_outcome (metaRes r).isOk reducedMeta = ok goMeta ∧
                            match goMeta with
                            | .LocalFailed =>
                              ∃ e, metaRes r = .error e ∧
                                agreeErr .preconditionFailed metaRes r = .error e
                            | .PeerFailed =>
                              agreeErr .preconditionFailed metaRes r = .error .preconditionFailed
                            | .Proceed =>
                              ∃ metadata : Fin R → Metadata, (∀ s, metaRes s = .ok (metadata s)) ∧
                                ∀ (metaMax metaFirst : Fin R → Std.Usize)
                                  (starts extents : Fin R → Slice Std.Usize)
                                  (axes shape : Slice Std.Usize),
                                (∀ s, (metaMax s).val = (metadata s).maximumCount) →
                                (∀ s, (metaFirst s).val = (metadata s).firstNonempty) →
                                (∀ s, (starts s).length = n + 1) →
                                (∀ s (a : Fin (n + 1)),
                                  ((starts s).val[a.val]!).val = (p.box (order s).val).lo a) →
                                (∀ s, (extents s).length = n + 1) →
                                (∀ s (a : Fin (n + 1)),
                                  ((extents s).val[a.val]!).val = (p.box (order s).val).ext a) →
                                axes.length = n + 1 →
                                (∀ q : Fin (n + 1), (axes.val[q.val]!).val = (p.perm q).val) →
                                shape.length = n + 1 →
                                (∀ a : Fin (n + 1),
                                  (shape.val[a.val]!).val = p.globalShape a) →
                                ∀ (count rankU sizeU rootU : Fin R → Std.Usize),
                                (∀ s, (count s).val = viewLen s) →
                                (∀ s, (rankU s).val = s.val) →
                                (∀ s, (sizeU s).val = R) →
                                (∀ s, (rootU s).val = root.val) →
                                let countRes := checkGatherCount m.usizeMax viewLen
                                ∃ wordCnt : Fin R → Std.I32,
                                  (∀ s, gate_word (countRes s).isOk = ok (wordCnt s)) ∧
                                  ∀ reducedCnt : Std.I32,
                                    [reducedCnt.val] =
                                      sem.allreduceMin (fun s => [(wordCnt s).val]) r →
                                    ∃ goCnt,
                                      gate_outcome (countRes r).isOk reducedCnt = ok goCnt ∧
                                      match goCnt with
                                      | .LocalFailed =>
                                        countRes r = .error .countOverflow ∧
                                        agreeErr .preconditionFailed countRes r =
                                          .error .countOverflow
                                      | .PeerFailed =>
                                        agreeErr .preconditionFailed countRes r =
                                          .error .preconditionFailed
                                      | .Proceed =>
                                        (∀ s, countRes s = .ok ()) ∧
                                        let counts : Fin R → ℕ := tableCount p order extra
                                        ∃ lf : Fin R → Std.Usize,
                                          (∀ s, local_first (count s) (rankU s) (sizeU s) =
                                            ok (lf s)) ∧
                                          ∀ (maxRed firstRed : Std.U64),
                                            [(maxRed.val : ℤ)] =
                                              sem.allreduceMax (fun s => [((count s).val : ℤ)]) r →
                                            [(firstRed.val : ℤ)] =
                                              sem.allreduceMin (fun s => [((lf s).val : ℤ)]) r →
                                            maxRed.val = univ.sup counts ∧
                                            firstRed.val = Collectives.Gather.first counts root ∧
                                            ∀ (allocGlobal allocScratch : Except GatherErr Unit),
                                              let consistent : Fin R → Bool := fun s =>
                                                decide (maxRed.val = (metaMax s).val ∧
                                                  firstRed.val = (metaFirst s).val)
                                              let rootBufRes : Fin R → Except GatherErr Unit :=
                                                fun s =>
                                                  if !consistent s then .error .preconditionFailed
                                                  else if s = root then
                                                    allocGlobal.bind fun _ => allocScratch
                                                  else .ok ()
                                              ∃ wordAlloc : Fin R → Std.I32,
                                                (∀ s, gate_word (rootBufRes s).isOk =
                                                  ok (wordAlloc s)) ∧
                                                ∀ reducedAlloc : Std.I32,
                                                  [reducedAlloc.val] =
                                                    sem.allreduceMin
                                                      (fun s => [(wordAlloc s).val]) r →
                                                  ∃ goAlloc,
                                                    gate_outcome (rootBufRes r).isOk reducedAlloc =
                                                      ok goAlloc ∧
                                                    match goAlloc with
                                                    | .LocalFailed =>
                                                      ∃ e, rootBufRes r = .error e ∧
                                                        agreeErr .preconditionFailed rootBufRes r =
                                                          .error e
                                                    | .PeerFailed =>
                                                      agreeErr .preconditionFailed rootBufRes r =
                                                        .error .preconditionFailed
                                                    | .Proceed =>
                                                      (∀ s, consistent s = true) ∧
                                                      allocGlobal = .ok () ∧
                                                      allocScratch = .ok () ∧
                                                      let obs := obsInputsOf p order extra root
                                                      ∃ (firstRank : Std.Usize)
                                                        (needSeedFlag : Bool),
                                                        gather_first_rank (metaFirst r) (sizeU r)
                                                          (rootU r) = ok firstRank ∧
                                                        firstRank.val =
                                                          (Observation.first obs).val ∧
                                                        gather_need_seed firstRank (rootU r) =
                                                          ok needSeedFlag ∧
                                                        needSeedFlag = Model.needSeed obs ∧
                                                        (needSeedFlag = true →
                                                          ∃ (hfr : firstRank.val < R),
                                                            let x0 : Observation.Data R :=
                                                              { duplicated := true
                                                                seedSent := false }
                                                            ∃ ms mr,
                                                              gather_send_message firstRank
                                                                  firstRank (rootU r) true false
                                                                  (count ⟨firstRank.val, hfr⟩) =
                                                                ok ms ∧
                                                              gather_receive_message firstRank
                                                                  firstRank (rootU r) true false
                                                                  (count ⟨firstRank.val, hfr⟩) =
                                                                ok mr ∧
                                                              messageMatches ms
                                                                (Observation.send obs x0
                                                                  ⟨firstRank.val, hfr⟩) ∧
                                                              messageMatches mr
                                                                (Observation.receive obs x0
                                                                  ⟨firstRank.val, hfr⟩) ∧
                                                              Observation.rendezvous obs x0 =
                                                                some (Observation.send obs x0
                                                                    ⟨firstRank.val, hfr⟩,
                                                                  Observation.receive obs x0
                                                                    ⟨firstRank.val, hfr⟩)) ∧
                                                        (∀ s : Fin R, s ≠ root →
                                                          let xs : Observation.Data R :=
                                                            { duplicated := true
                                                              seedSent := needSeedFlag
                                                              cursor := s.val }
                                                          ∃ ms mr,
                                                            gather_send_message (rankU s) firstRank
                                                                (rootU s) needSeedFlag
                                                                (decide (s.val = firstRank.val ∧
                                                                  needSeedFlag = true))
                                                                (count s) =
                                                              ok ms ∧
                                                            gather_receive_message (rankU s)
                                                                firstRank (rootU r) needSeedFlag
                                                                needSeedFlag (count s) =
                                                              ok mr ∧
                                                            messageMatches ms
                                                              (Observation.send obs xs s) ∧
                                                            messageMatches mr
                                                              (Observation.receive obs xs s) ∧
                                                            Observation.rendezvous obs xs =
                                                              some (Observation.send obs xs s,
                                                                Observation.receive obs xs s)) ∧
                                                        ∀ (inst : core.marker.Copy α)
                                                          (defaultSeed : α)
                                                          (localBlocks : Fin R → Slice α),
                                                          (∀ s, (localBlocks s).length =
                                                            extra * localLen p order s) →
                                                          let src : Physical p order extra → α :=
                                                            fun w =>
                                                              (localBlocks w.1).val.getD w.2.val
                                                                defaultSeed
                                                          if r = root then
                                                            ∀ (recvSeed : α),
                                                              (extra * globalLen p ≠ 0 →
                                                                ∃ hfr : firstRank.val < R,
                                                                  recvSeed =
                                                                    (localBlocks
                                                                      ⟨firstRank.val, hfr⟩).val.getD
                                                                      0 defaultSeed) →
                                                              ∀ (received : Fin R → Slice α),
                                                                received root = localBlocks root →
                                                                (∀ s, s ≠ root →
                                                                  (received s).val =
                                                                    (localBlocks s).val.take
                                                                      (count s).val) →
                                                                ∀ (dst : Slice α)
                                                                  (coords : Slice Std.Usize),
                                                                  coords.length = n + 1 →
                                                                  dst.length =
                                                                    extra * globalLen p →
                                                                  ∃ dst' coords',
                                                                    (List.finRange R).foldlM
                                                                      (fun
                                                                        (st : Slice α ×
                                                                          Slice Std.Usize) s => do
                                                                        let (res, d, c) ←
                                                                          unpack_block inst st.1
                                                                            (received s)
                                                                            (starts s) (extents s)
                                                                            axes shape st.2
                                                                        match res with
                                                                        | .Ok () => ok (d, c)
                                                                        | .Err _ => fail .panic)
                                                                      (dst, coords) =
                                                                        ok (dst', coords') ∧
                                                                    (Except.ok (some dst'.val) :
                                                                        Except GatherErr
                                                                          (Option (List α))) =
                                                                      .ok (Collectives.Gather.result
                                                                        p order src recvSeed
                                                                        root r)
                                                          else
                                                            ∀ (recvSeed : α),
                                                              (Except.ok none :
                                                                  Except GatherErr
                                                                    (Option (List α))) =
                                                                .ok (Collectives.Gather.result
                                                                  p order src recvSeed root r) := by
  cases hpl : LayoutPreflight.prepareLayout calls m r with
  | error e => rfl
  | ok layoutGlobalCount =>
    let rootRes := fun s => checkGatherRoot R (calls s).root
    have hsame : ∀ s, (calls s).root = (calls r).root := fun s => by
      by_contra hne
      exact (prepareLayout_mismatched_roots calls m r hbound hperm hgrid s r hne).1 _ hpl
    obtain ⟨wordRoot, hwordRoot, hgateRoot⟩ :=
      agreeErr_gate_step sem .preconditionFailed rootRes r
    refine ⟨wordRoot, hwordRoot, fun reducedRoot hredRoot => ?_⟩
    obtain ⟨goRoot, hgoRoot, hrootBranch⟩ := hgateRoot reducedRoot hredRoot
    refine ⟨goRoot, hgoRoot, ?_⟩
    cases goRoot with
    | LocalFailed =>
      obtain ⟨e, he, hout⟩ := hrootBranch
      have heq := he
      change checkGatherRoot R (calls r).root = .error e at heq
      unfold checkGatherRoot at heq
      split at heq
      · cases heq
      · cases heq; exact ⟨he, hout⟩
    | PeerFailed => exact hrootBranch.2
    | Proceed =>
      obtain ⟨root, hrr, -, _⟩ := hrootBranch
      have hrootAll : ∀ s, rootRes s = .ok root := fun s => by
        simpa only [rootRes, hsame s] using hrr
      refine ⟨root, hrootAll, checkGatherRoot_ok hrr, ?_⟩
      by_cases hzst : (calls r).layouts 0 = 0
      · simp only [hzst, ↓reduceIte]
        obtain ⟨wordZst, hwordZst, hgateZst⟩ :=
          gate_composed sem (fun _ => false) r
        refine ⟨wordZst, hwordZst, fun reducedZst hredZst => ?_⟩
        have hgoZ := hgateZst reducedZst hredZst
        have hcvf : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
            (fun _ : Fin R => false) = false :=
          Bool.eq_false_iff.mpr fun h => by
            have := (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp h
              r (mem_univ r)
            cases this
        rw [hcvf] at hgoZ
        refine ⟨hgoZ, ?_⟩
        unfold agreeErr
        have hfn : (fun _ : Fin R =>
            (Except.error GatherErr.zeroSizedTypeUnsupported : Except GatherErr Unit).isOk) =
            fun _ => false := rfl
        rw [hfn, hcvf]; rfl
      · simp only [hzst]
        intro p order pos extra _ hgc viewLen reserveSlots reserveBlocks
        let metaRes := fun s => checkGatherMetadata p order extra m.usizeMax layoutGlobalCount
          (viewLen s) (reserveSlots s) (reserveBlocks s) s
        obtain ⟨wordMeta, hwordMeta, hgateMeta⟩ :=
          agreeErr_gate_step sem .preconditionFailed metaRes r
        refine ⟨wordMeta, hwordMeta, fun reducedMeta hredMeta => ?_⟩
        obtain ⟨goMeta, hgoMeta, hmetaBranch⟩ := hgateMeta reducedMeta hredMeta
        refine ⟨goMeta, hgoMeta, ?_⟩
        cases goMeta with
        | LocalFailed => exact hmetaBranch
        | PeerFailed => exact hmetaBranch.2
        | Proceed =>
          obtain ⟨_, _, _, hallMeta⟩ := hmetaBranch
          have hex : ∀ s, ∃ md, metaRes s = .ok md := fun s => by
            cases hms : metaRes s with
            | error e => have := hallMeta s; rw [hms] at this; cases this
            | ok md => exact ⟨md, rfl⟩
          choose metadata hmetaAll using hex
          have hown : ∀ s, viewLen s = tableCount p order extra s := fun s =>
            checkGatherMetadata_own p order extra m.usizeMax layoutGlobalCount (viewLen s)
              (reserveSlots s) (reserveBlocks s) s (metadata s) (hmetaAll s)
          refine ⟨metadata, hmetaAll, fun metaMax metaFirst starts extents axes shape
            _ _ hsl hs hel he hal ha hgl hg count rankU sizeU rootU hcount hrank
            hsize hroot => ?_⟩
          let countRes := checkGatherCount m.usizeMax viewLen
          obtain ⟨wordCnt, hwordCnt, hgateCnt⟩ :=
            agreeErr_gate_step sem .preconditionFailed countRes r
          refine ⟨wordCnt, hwordCnt, fun reducedCnt hredCnt => ?_⟩
          obtain ⟨goCnt, hgoCnt, hcntBranch⟩ := hgateCnt reducedCnt hredCnt
          refine ⟨goCnt, hgoCnt, ?_⟩
          cases goCnt with
          | LocalFailed =>
            obtain ⟨e, he, hout⟩ := hcntBranch
            have heq := he
            change checkGatherCount m.usizeMax viewLen r = .error e at heq
            unfold checkGatherCount at heq
            split at heq
            · cases heq
            · cases heq; exact ⟨he, hout⟩
          | PeerFailed => exact hcntBranch.2
          | Proceed =>
            obtain ⟨_, _, _, hallCnt⟩ := hcntBranch
            have hcntAll : ∀ s, countRes s = .ok () := fun s => by
              cases hcs : countRes s with
              | error e => have := hallCnt s; rw [hcs] at this; cases this
              | ok u => cases u; rfl
            refine ⟨hcntAll, ?_⟩
            let counts : Fin R → ℕ := tableCount p order extra
            have hcount' : ∀ s, (count s).val = counts s := fun s =>
              (hcount s).trans (hown s)
            obtain ⟨lf, hlfOk, hfirstRed⟩ := gatherFirst_final sem counts root r count rankU sizeU
              hcount' hrank hsize
            refine ⟨lf, hlfOk, fun maxRed firstRed hredMax hredFirst => ?_⟩
            have hmaxVal : maxRed.val = univ.sup counts := by
              rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl)] at hredMax
              have hget := congrArg (fun l => l.getD 0 0) hredMax
              have hget' : (maxRed.val : ℤ) = univ.sup' univ_nonempty fun s =>
                  ((count s).val : ℤ) := by simpa using hget
              have hfun : (fun s : Fin R => ((count s).val : ℤ)) = fun s => (counts s : ℤ) :=
                funext fun s => congrArg (Nat.cast (R := ℤ)) (hcount' s)
              rw [hfun, sup'_cast, sup'_eq_sup_fin] at hget'
              exact Int.ofNat.inj hget'
            have hfirstVal : firstRed.val = Collectives.Gather.first counts root :=
              hfirstRed firstRed hredFirst
            refine ⟨hmaxVal, hfirstVal, fun allocGlobal allocScratch => ?_⟩
            let consistent : Fin R → Bool := fun s =>
              decide (maxRed.val = (metaMax s).val ∧ firstRed.val = (metaFirst s).val)
            let rootBufRes : Fin R → Except GatherErr Unit := fun s =>
              if !consistent s then .error .preconditionFailed
              else if s = root then allocGlobal.bind fun _ => allocScratch
              else .ok ()
            obtain ⟨wordAlloc, hwordAlloc, hgateAlloc⟩ :=
              agreeErr_gate_step sem .preconditionFailed rootBufRes r
            refine ⟨wordAlloc, hwordAlloc, fun reducedAlloc hredAlloc => ?_⟩
            obtain ⟨goAlloc, hgoAlloc, hallocBranch⟩ := hgateAlloc reducedAlloc hredAlloc
            refine ⟨goAlloc, hgoAlloc, ?_⟩
            cases goAlloc with
            | LocalFailed => exact hallocBranch
            | PeerFailed => exact hallocBranch.2
            | Proceed =>
              obtain ⟨_, _, _, hallAlloc⟩ := hallocBranch
              have hallCons : ∀ s, consistent s = true := fun s => by
                have hs := hallAlloc s
                by_contra hfc
                have hf : consistent s = false := Bool.eq_false_iff.mpr hfc
                simp [rootBufRes, hf, Except.isOk, Except.toBool] at hs
              have hrootOk : (allocGlobal.bind fun _ => allocScratch).isOk = true := by
                have hcr := hallCons root
                have hrOk := hallAlloc root
                simpa [rootBufRes, hcr] using hrOk
              have hglobOk : allocGlobal = .ok () := by
                cases allocGlobal with
                | error e => simp [Except.bind, Except.isOk, Except.toBool] at hrootOk
                | ok u => cases u; rfl
              have hscrOk : allocScratch = .ok () := by
                rw [hglobOk] at hrootOk
                cases allocScratch with
                | error e => simp [Except.bind, Except.isOk, Except.toBool] at hrootOk
                | ok u => cases u; rfl
              refine ⟨hallCons, hglobOk, hscrOk, ?_⟩
              let obs := obsInputsOf p order extra root
              have hmetaFirstEq : (metaFirst r).val =
                  if h : obs.nonempty.Nonempty then (obs.nonempty.min' h).val else R := by
                have hcr := of_decide_eq_true (hallCons r)
                rw [← hcr.2, hfirstVal]
                exact gatherFirst_eq_min'_or_size counts root obs.nonempty (fun s => by
                  simp [obs, obsInputsOf, counts])
              obtain ⟨firstRank, hfrOk, hfrVal⟩ :=
                observationFirst_final obs (metaFirst r) (sizeU r) (rootU r) (hsize r) (hroot r)
                  hmetaFirstEq
              have hnsOk : gather_need_seed firstRank (rootU r) = ok (Model.needSeed obs) :=
                needSeed_final obs firstRank (rootU r) hfrVal (hroot r)
              refine ⟨firstRank, Model.needSeed obs, hfrOk, hfrVal, hnsOk, rfl, ?_, ?_, ?_⟩
              · intro hns
                have hfrLt : firstRank.val < R := by rw [hfrVal]; exact (Observation.first obs).isLt
                refine ⟨hfrLt, ?_⟩
                let x0 : Observation.Data R := { duplicated := true, seedSent := false }
                have hfi : (⟨firstRank.val, hfrLt⟩ : Fin R) = Observation.first obs :=
                  Fin.ext hfrVal
                obtain ⟨ms, hmsOk, hmsMatch⟩ :=
                  observationSend_final obs x0 ⟨firstRank.val, hfrLt⟩ firstRank firstRank (rootU r)
                    (count ⟨firstRank.val, hfrLt⟩) true rfl hfrVal (hroot r) hns.symm
                    (hcount' ⟨firstRank.val, hfrLt⟩)
                obtain ⟨mr, hmrOk, hmrMatch⟩ :=
                  observationReceive_final obs x0 ⟨firstRank.val, hfrLt⟩ firstRank firstRank
                    (rootU r) (count ⟨firstRank.val, hfrLt⟩) true rfl hfrVal (hroot r) hns.symm
                    (hcount' ⟨firstRank.val, hfrLt⟩)
                refine ⟨ms, mr, hmsOk, hmrOk, hmsMatch, hmrMatch, ?_⟩
                change Observation.rendezvous obs x0 =
                  some (Observation.send obs x0 ⟨firstRank.val, hfrLt⟩,
                    Observation.receive obs x0 ⟨firstRank.val, hfrLt⟩)
                rw [hfi]
                unfold Observation.rendezvous
                simp [x0, hns]
              · intro s hsne
                let xs : Observation.Data R :=
                  { duplicated := true, seedSent := Model.needSeed obs, cursor := s.val }
                have hobsRoot : obs.root = root := rfl
                have hcountObs : (count s).val = Observation.count obs s := hcount' s
                have hsendOk : ∃ ms, gather_send_message (rankU s) firstRank (rootU s)
                    (Model.needSeed obs)
                    (decide (s.val = firstRank.val ∧ Model.needSeed obs = true)) (count s) = ok ms ∧
                    messageMatches ms (Observation.send obs xs s) := by
                  by_cases hsf : s.val = firstRank.val ∧ Model.needSeed obs = true
                  · have hdec : decide (s.val = firstRank.val ∧ Model.needSeed obs = true) =
                        xs.seedSent := by simp [xs, hsf.2, hsf.1]
                    rw [hdec]
                    exact observationSend_final obs xs s (rankU s) firstRank (rootU s) (count s)
                      (Model.needSeed obs) (hrank s) hfrVal (hroot s) rfl hcountObs
                  · have hdec : decide (s.val = firstRank.val ∧ Model.needSeed obs = true) =
                        false := by simp [hsf]
                    rw [hdec]
                    unfold gather_send_message Observation.send
                    by_cases hrf : rankU s = firstRank
                    · have hsval : s.val = firstRank.val := by rw [← hrank s, hrf]
                      have hnsFalse : Model.needSeed obs = false := by
                        by_contra hnt
                        exact hsf ⟨hsval, Bool.eq_true_of_not_eq_false hnt⟩
                      refine ⟨.Payload (rankU s) (rootU s) (count s), ?_, ?_⟩
                      · simp [hrf, hnsFalse]
                      · simp [hnsFalse, messageMatches, hrank s, hroot s, hobsRoot, hcountObs]
                    · have hsneFirst : s ≠ Observation.first obs := fun h =>
                        hrf (UScalar.eq_of_val_eq (by rw [hrank s, hfrVal, h]))
                      refine ⟨.Payload (rankU s) (rootU s) (count s), ?_, ?_⟩
                      · simp [hrf]
                      · simp [hsneFirst, messageMatches, hrank s, hroot s, hobsRoot, hcountObs]
                obtain ⟨ms, hmsOk, hmsMatch⟩ := hsendOk
                obtain ⟨mr, hmrOk, hmrMatch⟩ :=
                  observationReceive_final obs xs s (rankU s) firstRank (rootU r) (count s)
                    (Model.needSeed obs) (hrank s) hfrVal (hroot r) rfl hcountObs
                refine ⟨ms, mr, hmsOk, hmrOk, hmsMatch, hmrMatch, ?_⟩
                change Observation.rendezvous obs xs =
                  some (Observation.send obs xs s, Observation.receive obs xs s)
                unfold Observation.rendezvous
                have hdup : (!xs.duplicated) = false := rfl
                have hnoSeed : (Model.needSeed obs && !xs.seedSent) = false := by
                  cases h : Model.needSeed obs <;> simp [xs, h]
                have hlt : xs.cursor < R := s.isLt
                have hfin : (⟨xs.cursor, hlt⟩ : Fin R) = s := Fin.ext rfl
                rw [ite_eq_right (by simp [hdup]), ite_eq_right (by simp [hnoSeed]),
                  dite_eq_left hlt, hfin, ite_eq_right (by rw [hobsRoot]; exact hsne)]
              · intro inst defaultSeed localBlocks hblocks
                let src : Physical p order extra → α :=
                  fun w => (localBlocks w.1).val.getD w.2.val defaultSeed
                by_cases hrrEq : r = root
                · simp only [hrrEq, ↓reduceIte]
                  intro recvSeed _ received hrecRoot hrecOther dst coords hcl hdst
                  have hrecVal : ∀ s, (received s).val = (localBlocks s).val := fun s => by
                    by_cases hsr : s = root
                    · subst hsr; rw [hrecRoot]
                    · rw [hrecOther s hsr, List.take_of_length_le (by
                        rw [← Slice.length, hblocks s, hcount' s]
                        exact (tableCount_eq_extra_localLen p order extra s).ge)]
                  have hrecLen : ∀ s, (received s).length = extra * localLen p order s := fun s => by
                    rw [Slice.length, hrecVal s, ← Slice.length, hblocks s]
                  obtain ⟨dst', coords', hunpackOk, hunpackVal⟩ := unpack_final p order pos extra
                    recvSeed inst received starts extents axes shape hsl hs hel he hal ha hgl hg
                    hrecLen dst coords hcl hdst
                  refine ⟨dst', coords', hunpackOk, ?_⟩
                  have hsrcEq : (fun w : Physical p order extra =>
                      (received w.1).val.getD w.2.val recvSeed) = src := by
                    funext w
                    have hwlt : w.2.val < (localBlocks w.1).val.length := by
                      rw [← Slice.length, hblocks w.1]; exact w.2.isLt
                    simp only [src, hrecVal w.1, List.getD_eq_getElem?_getD,
                      List.getElem?_eq_getElem hwlt, Option.getD_some]
                  rw [hsrcEq] at hunpackVal
                  rw [Collectives.Gather.result, ite_eq_left rfl, hunpackVal]
                · simp only [hrrEq, ↓reduceIte]
                  intro recvSeed
                  rw [Collectives.Gather.result, ite_eq_right hrrEq]

end PencilSpec.Impl.Array.GatherProtocolRefinement
