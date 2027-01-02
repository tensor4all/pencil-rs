import PencilSpec.Impl.RunEntryWire

/-! The prefix MAX and the fused flag/word tail MAX used by single calls. -/
namespace PencilSpec.Impl.RunEntryFused

open Aeneas Aeneas.Std Finset
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Impl.Fft.PlanBuildAgreement (paired pairedAccepted pairedMax)
open PencilSpec.Impl.Fft.PlanBuildCore
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.Array.HeaderGateRefinement (sup'_cast)
local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error

variable {n len : Nat} [NeZero n]

def front (len : Nat) : Nat := (len - 1) / 64 * 64

lemma front_le (len : Nat) : front len ≤ len := by unfold front; omega

def prefixWord (word : Fin n → Fin len → Nat) (s : Fin n) (i : Fin (front len)) : Nat :=
  word s ⟨i.val, i.isLt.trans_le (front_le len)⟩

def tailWord (word : Fin n → Fin len → Nat) (s : Fin n) (i : Fin (len - front len)) : Nat :=
  word s ⟨front len + i.val, by have := i.isLt; omega⟩

def localError (validate preflight : Fin n → Option FftError) (s : Fin n) : Option FftError :=
  if (validate s).isNone then preflight s else none

def tailSend (tail : Fin n → Fin len → Nat) (localResult : Fin n → Option FftError) (s : Fin n) :
    List Int := (indicator (localResult s).isSome : Int) :: paired (tail s)

lemma tailReply (sem : MpiSemantics n) (tail : Fin n → Fin len → Nat)
    (localResult : Fin n → Option FftError) (r : Fin n) :
    sem.allreduceMax (tailSend tail localResult) r =
      (univ.sup' univ_nonempty (fun s => indicator (localResult s).isSome) : Int) ::
        sem.allreduceMax (fun s => paired (tail s)) r := by
  rw [sem.allreduceMax_lanes (len + len + 1) _ (fun s => by simp [tailSend, paired]),
    sem.allreduceMax_lanes (len + len) _ (fun s => by simp [paired])]
  rw [List.ofFn_succ]
  congr 1

noncomputable def viaWire (sem : MpiSemantics n) (word : Fin n → Fin len → Nat)
    (validate preflight : Fin n → Option FftError) (r : Fin n) : Option FftError := by
  classical
  let frontWords := fun s => List.ofFn (prefixWord word s)
  let reduced := sem.allreduceMax (tailSend (tailWord word) (localError validate preflight)) r
  exact if ¬ (descriptorChunksAgree sem frontWords (front len) r ∧
      pairedAccepted (len - front len) (reduced.drop 1) = true) then some .otherPreflight
    else match validate r with
      | some e => some e
      | none => if reduced.getD 0 0 ≠ 0 then some ((localError validate preflight r).getD .otherPreflight)
                else none

lemma tailAgrees_iff (sem : MpiSemantics n) (word : Fin n → Fin len → Nat) (r : Fin n)
    (bound : ∀ s i, word s i < 2 ^ 64) :
    pairedAccepted (len - front len) (sem.allreduceMax (fun s => paired (tailWord word s)) r) = true ↔
      ∀ s, tailWord word s = tailWord word 0 := by
  rw [pairedMax sem (tailWord word) r _ rfl, decide_eq_true_eq]
  have same := agreeHeader_complement_iff 64 (univ_nonempty (α := Fin n))
    (len - front len) (tailWord word) (fun s _ i => bound s _)
  simp only [mem_univ, true_implies] at same
  refine (Iff.trans (forall_congr' fun _ => eq_comm) same).trans ?_
  exact ⟨fun h s => h s 0, fun h s t => (h s).trans (h t).symm⟩

lemma words_eq (word : Fin n → Fin len → Nat) :
    ((∀ s, prefixWord word s = prefixWord word 0) ∧ (∀ s, tailWord word s = tailWord word 0)) ↔
      ∀ s, word s = word 0 := by
  constructor
  · rintro ⟨hp, ht⟩ s
    funext i
    by_cases hi : i.val < front len
    · exact congrFun (hp s) ⟨i.val, hi⟩
    · have hs := i.isLt
      let j : Fin (len - front len) := ⟨i.val - front len, by omega⟩
      have hindex : front len + j.val = i.val := by dsimp [j]; omega
      have h : (⟨front len + j.val, by have := j.isLt; omega⟩ : Fin len) = i := Fin.ext hindex
      simpa only [tailWord, h] using congrFun (ht s) j
  · intro h
    exact ⟨fun s => congrArg (fun f => prefixWord (fun _ => f) s) (h s),
      fun s => congrArg (fun f => tailWord (fun _ => f) s) (h s)⟩

lemma viaWire_eq (sem : MpiSemantics n) (hlen : 0 < len) (word : Fin n → Fin len → Nat)
    (bound : ∀ s i, word s i < 2 ^ 64) (validate preflight : Fin n → Option FftError)
    (hvalidate : (∀ s, word s = word 0) → ∀ s, validate s = validate 0) (r : Fin n) :
    viaWire sem word validate preflight r = fusedDescriptorAndPreflight hlen word validate preflight r := by
  classical
  rw [fusedDescriptorAndPreflight_spec hlen word bound validate hvalidate preflight r]
  unfold viaWire
  rw [tailReply]
  simp only [List.drop_succ_cons, List.drop_zero, List.getD_eq_getElem?_getD,
    List.getElem?_cons_zero, Option.getD_some]
  have hp : descriptorChunksAgree sem (fun s => List.ofFn (prefixWord word s)) (front len) r ↔
      ∀ s, prefixWord word s = prefixWord word 0 := by
    rw [descriptorChunksAgree_iff sem _ _ r (fun s w hw => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hw
      exact bound s _) (fun _ => List.length_ofFn)]
    exact forall_congr' fun s => List.ofFn_inj
  simp only [hp, tailAgrees_iff sem word r bound, words_eq]
  by_cases same : ∀ s, word s = word 0
  · simp only [ite_eq_right (not_not_intro same)]
    cases hv : validate r with
    | some e => rfl
    | none =>
      have hnone (s : Fin n) : validate s = none := (hvalidate same s).trans ((hvalidate same r).symm.trans hv)
      have hzero : univ.sup' univ_nonempty (fun s => indicator (preflight s).isSome) = 0 ↔
          ∀ s, preflight s = none := by
        rw [← Nat.le_zero, sup'_le_iff]
        simp only [mem_univ, true_implies]
        exact forall_congr' fun s => by cases preflight s <;> simp [indicator]
      simp only [localError, hnone, Option.isNone_none, ↓reduceIte]
      rw [sup'_cast (fun s => indicator (preflight s).isSome)]
      simp only [Int.natCast_ne_zero]
      split_ifs <;> simp_all
  · simp [same]

/-- The final MAX really contains the failure flag and the two word halves
of the tail. The preceding prefix MAX calls each use `agree_words`. -/
theorem fusedDescriptorAndPreflight_final (sem : MpiSemantics n) (hlen : 0 < len)
    (word : Fin n → Fin len → Nat) (bound : ∀ s i, word s i < 2 ^ 64)
    (validate preflight : Fin n → Option FftError)
    (hvalidate : (∀ s, word s = word 0) → ∀ s, validate s = validate 0) (r : Fin n) :
    (∀ (i : Fin (len - front len)) (a b : Std.U64),
      let received := sem.allreduceMax (tailSend (tailWord word) (localError validate preflight)) r
      (a.val : Int) = received.getD (1 + i.val) 0 →
      (b.val : Int) = received.getD (1 + (len - front len) + i.val) 0 →
      paired_word_agrees a b = .ok (decide (received.getD (1 + i.val) 0 =
        (complement 64 (received.getD (1 + (len - front len) + i.val) 0).toNat : Int)))) ∧
    viaWire sem word validate preflight r = fusedDescriptorAndPreflight hlen word validate preflight r := by
  refine ⟨?_, viaWire_eq sem hlen word bound validate preflight hvalidate r⟩
  intro i a b
  dsimp only
  intro ha hb
  rw [paired_word_agrees_eq, ← ha, ← hb]
  simp

/-- The descriptor component of the *same* flagged MAX buffer. In particular
its decision is independent of which ranks set the failure lane. -/
def descriptorAccepted (sem : MpiSemantics n) (word : Fin n → Fin len → Nat)
    (validate preflight : Fin n → Option FftError) (r : Fin n) : Prop :=
  descriptorChunksAgree sem (fun s => List.ofFn (prefixWord word s)) (front len) r ∧
  pairedAccepted (len - front len)
    ((sem.allreduceMax (tailSend (tailWord word) (localError validate preflight)) r).drop 1) = true

lemma descriptorAccepted_iff (sem : MpiSemantics n) (word : Fin n → Fin len → Nat)
    (bound : ∀ s i, word s i < 2 ^ 64) (validate preflight : Fin n → Option FftError) (r : Fin n) :
    descriptorAccepted sem word validate preflight r ↔ ∀ s, word s = word 0 := by
  have hp : descriptorChunksAgree sem (fun s => List.ofFn (prefixWord word s)) (front len) r ↔
      ∀ s, prefixWord word s = prefixWord word 0 := by
    rw [descriptorChunksAgree_iff sem _ _ r (fun s w hw => by
      obtain ⟨_, rfl⟩ := List.mem_ofFn.mp hw
      exact bound s _) (fun _ => List.length_ofFn)]
    exact forall_congr' fun s => List.ofFn_inj
  simp only [descriptorAccepted, tailReply, List.drop_succ_cons, List.drop_zero,
    hp, tailAgrees_iff sem word r bound, words_eq]

end PencilSpec.Impl.RunEntryFused
