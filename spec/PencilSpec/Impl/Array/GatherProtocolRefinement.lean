import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Algorithm.Array.CollectiveProtocol.Model
import PencilSpec.Algorithm.Array.CollectiveProtocol.Observation
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.CollectiveDecisionRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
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
  `gather_receive_message` compute `Observation.send` and `Observation.receive`.
- `gatherResult_final`: staged composition of `local_first`, `MPI_Allreduce(MIN, u64, 1)`, root
  allocation agreement (`gate_word`, `MPI_Allreduce(MIN, i32, 1)`, `gate_outcome`),
  `gather_first_rank`, `gather_need_seed`, `gather_send_message`, `gather_receive_message`, and
  the `unpack_block` rank loop over the modeled received buffers, refining
  `Collectives.Gather.result`.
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
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.CollectiveDecisionRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.Layout.GatherUnpack

/-- Matches a Rust `GatherMessage` against an `Observation.Message n` by rank indices and count. -/
def messageMatches {n : ℕ} : GatherMessage → Message n → Prop
  | .Seed s r, .seed s' r' => s.val = s'.val ∧ r.val = r'.val
  | .Payload s r c, .payload s' r' c' => s.val = s'.val ∧ r.val = r'.val ∧ c.val = c'
  | _, _ => False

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
and the rank's payload message otherwise, matching `Observation.send`. -/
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
unsent, and the payload message from `sourceRank` otherwise, matching `Observation.receive`. -/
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
    (extra : ℕ) (s : Fin R) :
    tableCount p order extra s = extra * localLen p order s := by
  rw [tableCount, blockCount, Nat.mul_comm]
  rfl

/-- **`Collectives.Gather.result`** (`gather` -> `gather_layout` -> `local_first`, `gate_word`,
`gate_outcome`, `gather_first_rank`, `gather_need_seed`, `gather_send_message`,
`gather_receive_message`, `unpack_block`): staged gather protocol after layout and metadata
agreement.
1. Each rank evaluates `local_first` and reduces `MPI_Allreduce(MIN, u64, 1)` to obtain
   `Collectives.Gather.first`.
2. Ranks agree on root buffer allocation via `gate_word` -> `MPI_Allreduce(MIN, i32, 1)` ->
   `gate_outcome`. On `.LocalFailed`/`.PeerFailed`, gather exits before `Comm_dup` or payload
   exchange (and no root buffer is bound).
3. On `.Proceed`, `gather_first_rank` and `gather_need_seed` determine the seed source and whether
   a seed exchange is needed, and `gather_send_message` / `gather_receive_message` emit matching
   seed (when needed) and per-rank payload messages.
4. Non-root ranks return `none = Collectives.Gather.result ... root r`; the root runs
   `unpack_block` over the modeled RECEIVED buffers `received` (with `received root = localBlocks root`
   and `∀ s ≠ root, (received s).val = (localBlocks s).val`) to produce
   `some dst'.val = Collectives.Gather.result ... root r`. -/
theorem gatherResult_final {n M R : ℕ} [NeZero R] {α : Type}
    (sem : MpiSemantics R) (p : Pencil (n + 1) M) (order : RankOrder p R)
    (pos : ∀ a, 0 < p.globalShape a) (extra : ℕ) (seed : α)
    (inst : core.marker.Copy α)
    (localBlocks : Fin R → Slice α)
    (starts extents : Fin R → Slice Std.Usize) (axes shape : Slice Std.Usize)
    (hsl : ∀ s, (starts s).length = n + 1)
    (hs : ∀ s (a : Fin (n + 1)), ((starts s).val[a.val]!).val = (p.box (order s).val).lo a)
    (hel : ∀ s, (extents s).length = n + 1)
    (he : ∀ s (a : Fin (n + 1)), ((extents s).val[a.val]!).val = (p.box (order s).val).ext a)
    (hal : axes.length = n + 1) (ha : ∀ q : Fin (n + 1), (axes.val[q.val]!).val = (p.perm q).val)
    (hgl : shape.length = n + 1) (hg : ∀ a : Fin (n + 1), (shape.val[a.val]!).val = p.globalShape a)
    (hblocks : ∀ s, (localBlocks s).length = extra * localLen p order s)
    (root r : Fin R)
    (count rankU sizeU rootU : Fin R → Std.Usize)
    (hcount : ∀ s, (count s).val = extra * localLen p order s)
    (hrank : ∀ s, (rankU s).val = s.val)
    (hsize : ∀ s, (sizeU s).val = R)
    (hroot : ∀ s, (rootU s).val = root.val)
    (allocOk : Fin R → Bool) :
    let counts : Fin R → ℕ := tableCount p order extra
    let src : Physical p order extra → α := fun w => (localBlocks w.1).val.getD w.2.val seed
    ∃ lf : Fin R → Std.Usize,
      (∀ s, local_first (count s) (rankU s) (sizeU s) = ok (lf s)) ∧
      ∀ firstRed : Std.U64,
        [(firstRed.val : ℤ)] = sem.allreduceMin (fun s => [((lf s).val : ℤ)]) r →
        firstRed.val = Collectives.Gather.first counts root ∧
        ∃ wordAlloc : Fin R → Std.I32,
          (∀ s, gate_word (allocOk s) = ok (wordAlloc s)) ∧
          ∀ reducedAlloc : Std.I32,
            [reducedAlloc.val] = sem.allreduceMin (fun s => [(wordAlloc s).val]) r →
            ∃ goAlloc, gate_outcome (allocOk r) reducedAlloc = ok goAlloc ∧
              match goAlloc with
              | .LocalFailed => allocOk r = false
              | .PeerFailed => allocOk r = true ∧ ∃ s, allocOk s = false
              | .Proceed =>
                (∀ s, allocOk s = true) ∧
                ∀ firstNonemptyU : Std.Usize,
                  firstNonemptyU.val = firstRed.val →
                  ∃ (firstRank : Std.Usize) (needSeedFlag : Bool),
                    gather_first_rank firstNonemptyU (sizeU r) (rootU r) = ok firstRank ∧
                    gather_need_seed firstRank (rootU r) = ok needSeedFlag ∧
                    (needSeedFlag = true →
                      ∃ (hfr : firstRank.val < R),
                        gather_send_message firstRank firstRank (rootU r) true false
                            (count ⟨firstRank.val, hfr⟩) =
                          ok (.Seed firstRank (rootU r)) ∧
                        gather_receive_message firstRank firstRank (rootU r) true false
                            (count ⟨firstRank.val, hfr⟩) =
                          ok (.Seed firstRank (rootU r))) ∧
                    (∀ s : Fin R, s ≠ root →
                      gather_send_message (rankU s) firstRank (rootU s) needSeedFlag
                          (decide (s.val = firstRank.val ∧ needSeedFlag = true)) (count s) =
                        ok (.Payload (rankU s) (rootU s) (count s)) ∧
                      gather_receive_message (rankU s) firstRank (rootU r) needSeedFlag
                          needSeedFlag (count s) =
                        ok (.Payload (rankU s) (rootU r) (count s))) ∧
                    if r = root then
                      ∀ (received : Fin R → Slice α),
                        received root = localBlocks root →
                        (∀ s, s ≠ root → (received s).val = (localBlocks s).val) →
                        ∀ (dst : Slice α) (coords : Slice Std.Usize),
                          coords.length = n + 1 →
                          dst.length = extra * globalLen p →
                          ∃ dst' coords',
                            (List.finRange R).foldlM (fun (st : Slice α × Slice Std.Usize) s => do
                              let (res, d, c) ← unpack_block inst st.1 (received s) (starts s)
                                (extents s) axes shape st.2
                              match res with
                              | .Ok () => ok (d, c)
                              | .Err _ => fail .panic) (dst, coords) = ok (dst', coords') ∧
                            some dst'.val = Collectives.Gather.result p order src seed root r
                    else
                      (none : Option (List α)) = Collectives.Gather.result p order src seed root r := by
  intro counts src
  have hcount' : ∀ s, (count s).val = counts s := fun s =>
    (hcount s).trans (tableCount_eq_extra_localLen p order extra s).symm
  obtain ⟨lf, hlfOk, hfirstRed⟩ := gatherFirst_final sem counts root r count rankU sizeU hcount'
    hrank hsize
  obtain ⟨wordAlloc, hwordAlloc, hgateAlloc⟩ := gate_composed sem allocOk r
  refine ⟨lf, hlfOk, fun firstRed hredFirst => ⟨hfirstRed firstRed hredFirst, wordAlloc, hwordAlloc,
    fun reducedAlloc hredAlloc => ?_⟩⟩
  refine ⟨_, hgateAlloc reducedAlloc hredAlloc, ?_⟩
  by_cases hcv : PencilSpec.Algorithm.Array.Preflight.collectiveValid (R := univ) univ_nonempty
      allocOk = true
  · simp only [hcv, ↓reduceIte]
    have hallAlloc : ∀ s, allocOk s = true := fun s =>
      (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mp hcv s
        (mem_univ s)
    refine ⟨hallAlloc, fun firstNonemptyU hfnVal => ?_⟩
    have hfr_res : ∃ firstRank : Std.Usize,
        gather_first_rank firstNonemptyU (sizeU r) (rootU r) = ok firstRank ∧
        firstRank.val < R := by
      unfold gather_first_rank
      by_cases hlt : firstNonemptyU < sizeU r
      · refine ⟨firstNonemptyU, by simp [hlt], ?_⟩
        have hlt' : firstNonemptyU.val < (sizeU r).val := hlt
        rwa [hsize r] at hlt'
      · refine ⟨rootU r, by simp [hlt], ?_⟩
        rw [hroot r]; exact root.isLt
    obtain ⟨firstRank, hfrOk, hfrLt⟩ := hfr_res
    refine ⟨firstRank, (firstRank != rootU r), hfrOk, rfl, ?_, ?_, ?_⟩
    · intro hns
      refine ⟨hfrLt, ?_, ?_⟩
      · simp [gather_send_message]
      · simp [gather_receive_message]
    · intro s _
      refine ⟨?_, ?_⟩
      · unfold gather_send_message
        by_cases hsf : rankU s = firstRank
        · have hval : s.val = firstRank.val := by
            rw [← hrank s, hsf]
          cases (firstRank != rootU r) <;> simp [hsf, hval]
        · simp [hsf]
      · unfold gather_receive_message
        cases (firstRank != rootU r) <;> simp
    · by_cases hrr : r = root
      · simp only [hrr, ↓reduceIte]
        intro received hrecRoot hrecOther dst coords hcl hdst
        have hrecVal : ∀ s, (received s).val = (localBlocks s).val := fun s => by
          by_cases hsr : s = root
          · subst hsr; rw [hrecRoot]
          · exact hrecOther s hsr
        have hrecLen : ∀ s, (received s).length = extra * localLen p order s := fun s => by
          rw [Slice.length, hrecVal s, ← Slice.length, hblocks s]
        obtain ⟨dst', coords', hunpackOk, hunpackVal⟩ := unpack_final p order pos extra seed inst
          received starts extents axes shape hsl hs hel he hal ha hgl hg hrecLen dst coords hcl hdst
        refine ⟨dst', coords', hunpackOk, ?_⟩
        have hsrcEq : (fun w : Physical p order extra => (received w.1).val.getD w.2.val seed) =
            src := by
          funext w
          simp only [src, hrecVal w.1]
        rw [hsrcEq] at hunpackVal
        simp [Collectives.Gather.result, hunpackVal]
      · simp only [hrr, ↓reduceIte]
        simp [Collectives.Gather.result, hrr]
  · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
    have hex : ∃ s, allocOk s = false := by
      by_contra hall
      push Not at hall
      have htrue : ∀ s ∈ (univ : Finset (Fin R)), allocOk s = true := fun s _ =>
        Bool.eq_true_of_not_eq_false (hall s)
      exact hcv ((PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff univ_nonempty _).mpr
        htrue)
    cases hr : allocOk r
    · rfl
    · exact ⟨rfl, hex⟩

end PencilSpec.Impl.Array.GatherProtocolRefinement
