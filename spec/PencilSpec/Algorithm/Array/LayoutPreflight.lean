import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum
import PencilSpec.Algorithm.Array.Preflight

/-! `prepare_layout` (`collectives.rs`): the preflight of every array reduction and gather. -/
namespace PencilSpec.Algorithm.Array.LayoutPreflight

open Finset
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Algorithm.Array.Preflight

/-- One rank's view and callback, as `emit_descriptor` reads them. -/
structure Call where
  shape : List ℕ
  decomp : List ℕ
  perm : List ℕ
  extra : List ℕ
  grid : List ℕ
  operation : ℕ
  root : ℕ
  /-- Size and alignment of the element and of the result. -/
  layouts : Fin 4 → ℕ
  /-- Bytes of the element, result and callback type names. -/
  names : Fin 3 → List ℕ

/-- What the model does not compute: whether a rank can allocate its descriptor and the two
reduction buffers. -/
structure Machine (k : ℕ) where
  usizeMax : ℕ
  /-- `usize` fits in a `u64`. -/
  usize_lt : usizeMax < 2 ^ 64
  allocates : Fin k → Bool

inductive Error where
  | descriptorMismatch | preparationFailed | countOverflow | preconditionFailed | allocationFailed
  deriving DecidableEq

/-- `append_word`: a word is sent as two `u32` halves. -/
def halves (words : List ℕ) : List ℕ := (words.map fun w => [w % 2 ^ 32, w / 2 ^ 32]).flatten

/-- `collective_descriptor` is ready: the descriptor has the expected length, MPI can count it, and
its buffers are allocated. -/
def descriptorReady (expected : Option ℕ) (payload : List ℕ) (allocates : Bool) : Bool :=
  match expected with
  | none => false
  | some len => allocates && payload.length == len && decide (len < 2 ^ 31)

namespace Call

/-- `emit_descriptor`. -/
def words (c : Call) : List ℕ :=
  [4, 0x434d0001, c.operation, c.shape.length, c.decomp.length] ++ c.shape ++ c.decomp ++ c.perm ++
    [c.extra.length] ++ c.extra ++ c.grid ++ [c.root] ++ List.ofFn c.layouts ++
      ((List.ofFn c.names).map fun name => name.length :: name).flatten

def payload (c : Call) : List ℕ := halves c.words

/-- `descriptor_len` and `descriptor_total`: a checked count of the halves. -/
def expected (c : Call) (usizeMax : ℕ) : Option ℕ :=
  if 2 * c.words.length ≤ usizeMax then some (2 * c.words.length) else none

/-- The five words of `agree_descriptor`; `u64::MAX` marks a missing length. -/
def header (c : Call) (usizeMax : ℕ) : Fin 5 → ℕ :=
  ![4, c.operation, c.shape.length, c.decomp.length, (c.expected usizeMax).getD (2 ^ 64 - 1)]

/-- `global_count`: a checked product. -/
def count (c : Call) (usizeMax : ℕ) : Except Error ℕ :=
  if c.extra.prod * c.shape.prod ≤ usizeMax then .ok (c.extra.prod * c.shape.prod)
  else .error .countOverflow

/-- The words fit in a `u64`. -/
def Bounded (c : Call) : Prop := ∀ w ∈ c.words, w < 2 ^ 64

end Call

variable {k : ℕ} [NeZero k]

/-- `agree_header`: one MAX over the words and their complements. -/
def headersEqual (header : Fin k → Fin 5 → ℕ) : Prop :=
  ∀ i, complement 64 (univ.sup' univ_nonempty fun r => complement 64 (header r i)) =
    univ.sup' univ_nonempty fun r => header r i

instance (header : Fin k → Fin 5 → ℕ) : Decidable (headersEqual header) := by
  unfold headersEqual; infer_instance

/-- `minimum == maximum` after the two all-reduces, on a rank whose buffer has `len` words. -/
def reductionsEqual (payload : Fin k → List ℕ) (len : ℕ) : Prop :=
  ∀ i < len, univ.inf' univ_nonempty (fun r => (payload r).getD i 0) =
    univ.sup' univ_nonempty fun r => (payload r).getD i 0

instance (payload : Fin k → List ℕ) (len : ℕ) : Decidable (reductionsEqual payload len) := by
  unfold reductionsEqual; infer_instance

/-- `agree_preflight`: one MIN over the success flags. -/
def agree {α : Type} (peer : Error) (results : Fin k → Except Error α) (r : Fin k) :
    Except Error α :=
  if collectiveValid (univ_nonempty (α := Fin k)) fun s => (results s).isOk then results r
  else match results r with
    | .error e => .error e
    | .ok _ => .error peer

/-- `collective_descriptor`: agree that every rank is ready, then compare the words. -/
def collectiveDescriptor (ready : Fin k → Bool) (payload : Fin k → List ℕ) (r : Fin k) :
    Except Error Unit :=
  (agree .preparationFailed (fun s =>
      if ready s then .ok (payload s) else .error .preparationFailed) r).bind fun words =>
    if ¬ reductionsEqual payload words.length then .error .descriptorMismatch else .ok ()

/-- `agree_descriptor`. -/
def agreeDescriptor (header : Fin k → Fin 5 → ℕ) (ready : Fin k → Bool)
    (payload : Fin k → List ℕ) (r : Fin k) : Except Error Unit :=
  if ¬ headersEqual header then .error .descriptorMismatch
  else collectiveDescriptor ready payload r

def Call.ready (c : Call) (usizeMax : ℕ) (allocates : Bool) : Bool :=
  descriptorReady (c.expected usizeMax) c.payload allocates

/-- `prepare_layout` on rank `r`. -/
def prepareLayout (calls : Fin k → Call) (m : Machine k) (r : Fin k) : Except Error ℕ :=
  (agreeDescriptor (fun s => (calls s).header m.usizeMax)
    (fun s => (calls s).ready m.usizeMax (m.allocates s)) (fun s => (calls s).payload) r).bind
      fun _ => agree .preconditionFailed (fun s => (calls s).count m.usizeMax) r

lemma headersEqual_iff (header : Fin k → Fin 5 → ℕ) (bound : ∀ r i, header r i < 2 ^ 64) :
    headersEqual header ↔ CollectiveAgree univ header true := by
  unfold headersEqual CollectiveAgree
  rw [agreeHeader_complement_iff 64 univ_nonempty 5 header fun r _ i => bound r i]
  simp

lemma reductionsEqual_iff (payload : Fin k → List ℕ) (len : ℕ)
    (same : ∀ r, (payload r).length = len) :
    reductionsEqual payload len ↔ CollectiveAgree univ payload true := by
  unfold reductionsEqual CollectiveAgree
  simp only [inf'_eq_sup'_iff, mem_univ, true_implies, true_iff]
  refine ⟨fun h r s => List.ext_getElem ((same r).trans (same s).symm) fun i hr hs => ?_,
    fun h i _ r s => by rw [h r s]⟩
  have := h i (same r ▸ hr) r s
  simpa [List.getD, List.getElem?_eq_getElem hr, List.getElem?_eq_getElem hs] using this

/-- `agree_preflight` keeps a rank's own error and gives its peers the shared one. -/
theorem agree_contract {α : Type} (peer : Error) (results : Fin k → Except Error α) :
    AsymmetricPreflightContract peer results (agree peer results) := by
  constructor
  · intro all r
    exact ite_eq_left ((collectiveValid_iff _ _).mpr (all.mp rfl))
  · intro bad r
    obtain ⟨s, hs, no⟩ := collectiveAllValid_false_iff.mp bad
    unfold agree
    rw [collectiveValid_false_of_false _ _ s hs no]
    cases results r <;> rfl

lemma halves_length (words : List ℕ) : (halves words).length = 2 * words.length := by
  unfold halves
  induction words with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.map_cons, List.flatten_cons, List.length_append, ih]; simp; omega

lemma halves_injective : Function.Injective halves := by
  intro a b h
  induction a generalizing b with
  | nil => cases b with
    | nil => rfl
    | cons => simp [halves] at h
  | cons x xs ih => cases b with
    | nil => simp [halves] at h
    | cons y ys =>
      simp only [halves, List.map_cons, List.flatten_cons, List.cons_append, List.nil_append,
        List.cons.injEq] at h
      obtain ⟨low, high, rest⟩ := h
      rw [ih rest, ← Nat.mod_add_div x (2 ^ 32), ← Nat.mod_add_div y (2 ^ 32), low, high]

/-- `collective_descriptor` on equally long buffers. -/
theorem collectiveDescriptor_spec (ready : Fin k → Bool) (payload : Fin k → List ℕ)
    (lengths : (∀ s, ready s = true) → ∀ s r, (payload s).length = (payload r).length)
    (r : Fin k) : collectiveDescriptor ready payload r =
      if ∀ s, ready s = true then
        if ∀ s, payload s = payload 0 then .ok () else .error .descriptorMismatch
      else .error .preparationFailed := by
  have ok (s : Fin k) : (if ready s then Except.ok (payload s)
      else .error Error.preparationFailed).isOk = ready s := by cases ready s <;> rfl
  unfold collectiveDescriptor agree
  simp only [ok]
  by_cases all : ∀ s, ready s = true
  · rw [ite_eq_left ((collectiveValid_iff _ _).mpr fun s _ => all s), ite_eq_left all,
      ite_eq_left (all r)]
    simp only [Except.bind]
    have words := reductionsEqual_iff payload (payload r).length fun s => lengths all s r
    have same : CollectiveAgree univ payload true ↔ ∀ s, payload s = payload 0 := by
      simp only [CollectiveAgree, mem_univ, true_implies, true_iff]
      exact ⟨fun h s => h s 0, fun h s t => (h s).trans (h t).symm⟩
    by_cases eq : ∀ s, payload s = payload 0
    · rw [ite_eq_right (not_not.mpr (words.mpr (same.mpr eq))), ite_eq_left eq]
    · rw [ite_eq_left fun h => eq (same.mp (words.mp h)), ite_eq_right eq]
  · have : collectiveValid (univ_nonempty (α := Fin k)) ready = false := by
      rw [Bool.eq_false_iff]; exact fun h => all fun s =>
          (collectiveValid_iff _ _).mp h s (mem_univ s)
    rw [this, ite_eq_right all]
    cases ready r <;> simp [Except.bind]

/-- The descriptor determines the shape and the extra shape. -/
lemma Call.words_fix {c d : Call} (hc : c.perm.length = c.shape.length)
    (hd : d.perm.length = d.shape.length) (h : c.words = d.words) :
    c.shape = d.shape ∧ c.extra = d.extra := by
  simp only [Call.words, List.append_assoc, List.cons_append, List.nil_append, List.cons.injEq,
    true_and] at h
  obtain ⟨-, shape, decomp, h⟩ := h
  obtain ⟨eq, h⟩ := List.append_inj h shape
  obtain ⟨-, h⟩ := List.append_inj h decomp
  obtain ⟨-, h⟩ := List.append_inj h (by rw [hc, hd, shape])
  obtain ⟨extra, h⟩ := List.cons.inj h
  exact ⟨eq, (List.append_inj h extra).1⟩

lemma Call.header_lt (c : Call) {usizeMax : ℕ} (small : usizeMax < 2 ^ 64) (bounded : c.Bounded)
    (i : Fin 5) : c.header usizeMax i < 2 ^ 64 := by
  have mem (w) (h : w ∈ [4, 0x434d0001, c.operation, c.shape.length, c.decomp.length]) :
      w < 2 ^ 64 := bounded w (by simp only [Call.words, List.mem_append]; tauto)
  fin_cases i
  · norm_num [Call.header]
  · exact mem c.operation (by simp)
  · exact mem c.shape.length (by simp)
  · exact mem c.decomp.length (by simp)
  · show (c.expected usizeMax).getD (2 ^ 64 - 1) < 2 ^ 64
    unfold Call.expected; split_ifs <;> simp; omega

/-- Ready ranks that agree on the length word have equally long descriptors. -/
lemma ready_length {e f : Option ℕ} {p q : List ℕ} {a b : Bool}
    (he : descriptorReady e p a = true) (hf : descriptorReady f q b = true)
    (same : e.getD (2 ^ 64 - 1) = f.getD (2 ^ 64 - 1)) : p.length = q.length := by
  unfold descriptorReady at he hf
  cases e <;> cases f <;> simp_all

lemma Call.length_of_header {c d : Call} {usizeMax : ℕ} {a b : Bool}
    (hc : c.ready usizeMax a = true) (hd : d.ready usizeMax b = true)
    (same : c.header usizeMax 4 = d.header usizeMax 4) : c.payload.length = d.payload.length := by
  exact ready_length hc hd same

/-- **`CollectivePreflightContract` for `prepare_layout`.** -/
theorem prepareLayout_contract (calls : Fin k → Call) (m : Machine k)
    (bounded : ∀ r, (calls r).Bounded) :
    CollectivePreflightContract .descriptorMismatch .preparationFailed .preconditionFailed
      (fun r => (calls r).header m.usizeMax)
      (fun r => (calls r).ready m.usizeMax (m.allocates r)) (fun r => (calls r).payload)
      (fun r => (calls r).count m.usizeMax) (prepareLayout calls m) := by
  have headers := headersEqual_iff (fun s => (calls s).header m.usizeMax) fun r =>
    (calls r).header_lt m.usize_lt (bounded r)
  have lengths (same : CollectiveAgree univ (fun s => (calls s).header m.usizeMax) true)
      (all : ∀ s, (calls s).ready m.usizeMax (m.allocates s) = true) (s r : Fin k) :
      (calls s).payload.length = (calls r).payload.length :=
    Call.length_of_header (all s) (all r)
      (congrFun (same.mp rfl s (mem_univ s) r (mem_univ r)) 4)
  have step (same : CollectiveAgree univ (fun s => (calls s).header m.usizeMax) true) (r : Fin k) :
      prepareLayout calls m r = (if ∀ s, (calls s).ready m.usizeMax (m.allocates s) = true then
        if ∀ s, (calls s).payload = (calls 0).payload then .ok () else .error .descriptorMismatch
      else .error .preparationFailed : Except Error Unit).bind fun _ =>
        agree .preconditionFailed (fun s => (calls s).count m.usizeMax) r := by
    unfold prepareLayout agreeDescriptor
    rw [ite_eq_right (not_not.mpr (headers.mpr same)), collectiveDescriptor_spec _ _ (lengths same)]
  refine ⟨fun bad r => ?_, fun same bad r => ?_, fun same good bad r => ?_, fun same good eq => ?_⟩
  · unfold prepareLayout agreeDescriptor; rw [ite_eq_left (mt headers.mp bad)]; rfl
  · obtain ⟨s, -, no⟩ := collectiveAllValid_false_iff.mp bad
    rw [step same, ite_eq_right fun all => by rw [all s] at no; cases no]; rfl
  · rw [step same, ite_eq_left fun s => good.mp rfl s (mem_univ s), ite_eq_right fun all => bad ⟨
      fun _ s _ t _ => (all s).trans (all t).symm, fun _ => rfl⟩]; rfl
  · have : prepareLayout calls m = agree .preconditionFailed fun s => (calls s).count m.usizeMax :=
      funext fun r => by
        rw [step same, ite_eq_left fun s => good.mp rfl s (mem_univ s),
          ite_eq_left fun s => eq.mp rfl s (mem_univ s) 0 (mem_univ 0)]; rfl
    rw [this]; exact agree_contract _ _

end PencilSpec.Algorithm.Array.LayoutPreflight
