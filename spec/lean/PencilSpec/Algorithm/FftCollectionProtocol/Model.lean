import PencilSpec.Spec.DistributedFft
import PencilSpec.Algorithm.Preflight

/-! The concrete single-run transaction and collection protocol of
`crates/pencil-fft` (`distributed.rs`, `distributed/collections.rs`,
`distributed/unified.rs` and `unified/{collections, same_type, real}.rs`).
Every collective is lock-step: one step advances all ranks, and rank-local
results are functions of rank-indexed faults fixed when an invocation begins. -/
namespace PencilSpec.Algorithm.FftCollectionProtocol.Model

open Finset
open PencilSpec.Spec.DistributedFft PencilSpec.Spec.Protocol PencilSpec.Algorithm.Preflight

variable {n m : ℕ} {α : Type}

/-! ## Agreed words -/

/-- `MpiFftRunOptions::operation_word` (`unified.rs:123-125`). -/
def operationWord (op : BitVec 32) (timing overlap : Bool) : BitVec 64 :=
  op.setWidth 64 ||| (BitVec.ofBool timing).setWidth 64 <<< 32 |||
    (BitVec.ofBool overlap).setWidth 64 <<< 33

theorem operationWord_injective {a b : BitVec 32} {t t' o o' : Bool}
    (h : operationWord a t o = operationWord b t' o') : a = b ∧ t = t' ∧ o = o' := by
  have low (op : BitVec 32) (t o : Bool) : (operationWord op t o).setWidth 32 = op := by
    ext i hi; simp [operationWord]
  have timing (op : BitVec 32) (t o : Bool) : (operationWord op t o).getLsbD 32 = t := by
    simp [operationWord]
  have overlap (op : BitVec 32) (t o : Bool) : (operationWord op t o).getLsbD 33 = o := by
    simp [operationWord]
  exact ⟨by rw [← low a t o, ← low b t' o', h], by rw [← timing a t o, ← timing b t' o', h],
    by rw [← overlap a t o, ← overlap b t' o', h]⟩

/-- `RunDirection::operation` and `collection_operation` (`unified.rs:332-349`) with the
words of `unified.rs:35-45`. Collection words lie above every single-call word. -/
def opcode (collection inPlace : Bool) : ApiDir → BitVec 32
  | .forward => if collection then (if inPlace then 148 else 146) else (if inPlace then 143 else 140)
  | .inverse => if collection then (if inPlace then 149 else 147) else (if inPlace then 145 else 142)

theorem opcode_injective {c c' i i' : Bool} {d d' : ApiDir} (h : opcode c i d = opcode c' i' d') :
    c = c' ∧ i = i' ∧ d = d' := by
  cases c <;> cases c' <;> cases i <;> cases i' <;> cases d <;> cases d' <;>
    first | exact ⟨rfl, rfl, rfl⟩ | exact absurd h (by decide)

def standaloneWireEncode (dir : ApiDir) (inPlace timing overlap : Bool) : ℕ :=
  (operationWord (opcode false inPlace dir) timing overlap).toNat

theorem standaloneWireEncode_injective : StandaloneOpEncodeInjective standaloneWireEncode := by
  intro d1 i1 t1 o1 d2 i2 t2 o2 h
  have hword : operationWord (opcode false i1 d1) t1 o1 =
      operationWord (opcode false i2 d2) t2 o2 := BitVec.eq_of_toNat_eq h
  obtain ⟨hop, ht, ho⟩ := operationWord_injective hword
  obtain ⟨_, hi, hd⟩ := opcode_injective hop
  exact ⟨hd, hi, ht, ho⟩

/-- `u64::try_from(count).unwrap_or(INVALID_WORD)` (`distributed.rs:26`). -/
def countWord (c : ℕ) : ℕ := if c < 2 ^ 64 then c else 2 ^ 64 - 1

theorem countWord_lt (c : ℕ) : countWord c < 2 ^ 64 := by
  unfold countWord; split <;> omega

theorem countWord_inj {a b : ℕ} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (h : countWord a = countWord b) : a = b := by
  unfold countWord at h
  split_ifs at h
  exact h

/-- `TransposeMethod::descriptor_word` (`distributed.rs:252-257`). -/
def methodWord : Method → ℕ
  | .allToAllv => 0
  | .pointToPoint => 1

/-- The inputs of `build_descriptor` (`unified.rs:857-924`), already converted to
`u64` words. `shape` has `N` words, `grid` `M`, `axes` `N` and `backend` three. -/
structure DescriptorFields where
  shape : List ℕ
  grid : List ℕ
  extra : List ℕ
  scalarWidth : ℕ
  axes : List ℕ
  values : ℕ × ℕ
  realAxis : ℕ
  realLen : ℕ
  norm : ℕ
  method : Method
  permute : Bool
  backend : List ℕ
  tag : ℕ

/-- The descriptor in push order. The method word sits at `2N + M + e + 7`, where
`e` is the extra-rank word the descriptor itself carries. -/
def DescriptorFields.words (d : DescriptorFields) : List ℕ :=
  d.shape ++ (d.grid ++ (d.extra.length :: (d.extra ++ (d.scalarWidth :: (d.axes ++
    (d.values.1 :: d.values.2 :: d.realAxis :: d.realLen :: d.norm :: methodWord d.method ::
      d.permute.toNat :: (d.backend ++ [d.tag])))))))

theorem descriptor_fixes_transposeMethod {d e : DescriptorFields}
    (shape : d.shape.length = e.shape.length) (grid : d.grid.length = e.grid.length)
    (axes : d.axes.length = e.axes.length) (h : d.words = e.words) : d.method = e.method := by
  simp only [DescriptorFields.words] at h
  obtain ⟨-, h⟩ := List.append_inj h shape
  obtain ⟨-, h⟩ := List.append_inj h grid
  obtain ⟨extra, h⟩ := List.cons.inj h
  obtain ⟨-, h⟩ := List.append_inj h extra
  obtain ⟨-, h⟩ := List.cons.inj h
  obtain ⟨-, h⟩ := List.append_inj h axes
  simp only [List.cons.injEq] at h
  have word := h.2.2.2.2.2.1
  cases hd : d.method <;> cases he : e.method <;> simp_all [methodWord]

/-! ## Collection entry -/

/-- `distributed.rs::agree_header`: one MAX over `[header, !header]`,
then every maximum must equal the complement of the complemented maximum. -/
def Agreed [NeZero n] (w : Fin n → Fin 5 → ℕ) : Prop :=
  ∀ i, univ.sup' univ_nonempty (fun r => w r i) =
    complement 64 (univ.sup' univ_nonempty fun r => complement 64 (w r i))

instance [NeZero n] (w : Fin n → Fin 5 → ℕ) : Decidable (Agreed w) := by
  unfold Agreed; infer_instance

/-- The 5-word bridge: `agree_header` succeeds iff every rank sent the same words. -/
theorem agreed_iff [NeZero n] (w : Fin n → Fin 5 → ℕ) (bound : ∀ r i, w r i < 2 ^ 64) :
    Agreed w ↔ ∀ r, w r = w 0 := by
  have bridge := agreeHeader_complement_iff 64 (univ_nonempty (α := Fin n)) 5 w
    (fun r _ i => bound r i)
  unfold Agreed
  constructor
  · intro h r
    exact bridge.1 (fun i => (h i).symm) r (mem_univ _) 0 (mem_univ _)
  · intro h i
    exact (bridge.2 (fun r _ s _ => (h r).trans (h s).symm) i).symm

/-- One rank's call. `collection = false` is a single call arriving at the same
10-word MAX with its plan header. Execution descriptor agreement
(`distributed.rs::agree_execution_descriptor_ref` and
`distributed.rs::agree_execution_descriptor_and_preflight`) uses stack-allocated
64-word complemented-MAX chunks and never allocates on the execution path. -/
structure RankCall where
  collection : Bool
  dir : ApiDir
  inPlace : Bool
  timing : Bool
  overlap : Bool
  family : BitVec 64
  sources : ℕ
  destinations : ℕ
  desc : DescriptorFields

namespace RankCall

def opWord (c : RankCall) : ℕ :=
  (operationWord (opcode c.collection c.inPlace c.dir) c.timing c.overlap).toNat

/-- `distributed.rs::agree_plan_header` with the descriptor length. -/
def planWords (c : RankCall) : Fin 5 → ℕ :=
  ![5, c.opWord, countWord c.desc.shape.length, countWord c.desc.grid.length,
    countWord c.desc.words.length]

/-- `begin`'s first header (`collections.rs:79-89`). -/
def headerWords (c : RankCall) : Fin 5 → ℕ :=
  if c.collection then ![5, c.opWord, countWord c.sources, countWord c.destinations, c.family.toNat]
  else c.planWords

def header (c : RankCall) : Header :=
  ⟨if c.collection then .collection else .single, c.opWord, c.family.toNat, c.sources,
    c.destinations⟩

def standaloneHeader (c : RankCall) : StandaloneHeader :=
  ⟨c.header.call, c.opWord, c.desc.shape.length, c.desc.grid.length, c.desc.words.length⟩

def run (c : RankCall) (plan : ℕ) : Run := ⟨plan, c.dir, c.inPlace, c.desc.method, c.overlap⟩

/-- `run.validate` as evaluated locally by rank `c` inside `begin_run`. -/
def validateErr (c : RankCall) : Option Error :=
  if overlapUnsupported c.inPlace c.overlap c.desc.method then some .unsupported else none

/-- `usize` counts and the const generics `N` and `M` fit in a `u64`. -/
def Bounded (c : RankCall) : Prop :=
  c.sources < 2 ^ 64 ∧ c.destinations < 2 ^ 64 ∧ c.desc.shape.length < 2 ^ 64 ∧
    c.desc.grid.length < 2 ^ 64

/-- One axis word per dimension (`unified.rs:883-903`). -/
def WellFormed (c : RankCall) : Prop := c.desc.axes.length = c.desc.shape.length

theorem opWord_lt (c : RankCall) : c.opWord < 2 ^ 64 := BitVec.isLt _

theorem planWords_lt (c : RankCall) (i : Fin 5) : c.planWords i < 2 ^ 64 := by
  fin_cases i <;> simp [planWords] <;> first | exact opWord_lt c | exact countWord_lt _

theorem headerWords_lt (c : RankCall) (i : Fin 5) : c.headerWords i < 2 ^ 64 := by
  unfold headerWords
  split
  · fin_cases i <;> simp <;> first | exact opWord_lt c | exact countWord_lt _ | exact BitVec.isLt _
  · exact planWords_lt c i

theorem headerWords_one (c : RankCall) : c.headerWords 1 = c.opWord := by
  unfold headerWords; split <;> rfl

theorem opWord_inj {a b : RankCall} (h : a.opWord = b.opWord) :
    a.collection = b.collection ∧ a.inPlace = b.inPlace ∧ a.dir = b.dir ∧ a.timing = b.timing ∧
      a.overlap = b.overlap := by
  obtain ⟨op, t, o⟩ := operationWord_injective (BitVec.eq_of_toNat_eq h)
  obtain ⟨c, i, d⟩ := opcode_injective op
  exact ⟨c, i, d, t, o⟩

theorem headerWords_of_header {a b : RankCall} (ha : a.collection = true)
    (h : a.header = b.header) : a.headerWords = b.headerWords := by
  simp only [header, Header.mk.injEq] at h
  obtain ⟨call, op, family, src, dst⟩ := h
  have hb : b.collection = true := by
    cases hc : b.collection <;> simp_all
  simp only [headerWords, ha, hb, ite_true, op, src, dst, family]

end RankCall

/-- Equal collection headers fix every count and the family, and a mixed single
and collection call never agrees. -/
theorem collectionHeader_fixes_counts {a b : RankCall} (ha : a.collection = true)
    (ba : a.Bounded) (bb : b.Bounded) (h : a.headerWords = b.headerWords) :
    a.opWord = b.opWord ∧ b.collection = true ∧ a.sources = b.sources ∧
      a.destinations = b.destinations ∧ a.family = b.family := by
  have op : a.opWord = b.opWord := by
    rw [← RankCall.headerWords_one, ← RankCall.headerWords_one, h]
  have hb : b.collection = true := (RankCall.opWord_inj op).1 ▸ ha
  have word (i : Fin 5) := congrFun h i
  simp only [RankCall.headerWords, ha, hb, ite_true] at word
  exact ⟨op, hb, countWord_inj ba.1 bb.1 (word 2), countWord_inj ba.2.1 bb.2.1 (word 3),
    BitVec.eq_of_toNat_eq (word 4)⟩

/-- `distributed.rs::agree_descriptor_chunks` compares descriptor
words in stack-allocated 64-word complemented-MAX chunks. Through
`Preflight.pairedChunks_eq`, all chunks agree iff every rank holds the same
descriptor words. -/
def DescriptorAgrees [NeZero n] (calls : Fin n → RankCall) : Prop :=
  ∀ s, (calls s).desc.words = (calls 0).desc.words

instance [NeZero n] (calls : Fin n → RankCall) : Decidable (DescriptorAgrees calls) := by
  unfold DescriptorAgrees; infer_instance

/-- Bridge between `DescriptorAgrees` and `agree_descriptor_chunks`
(`Preflight.pairedChunks` with chunk width 64) after `agree_plan_header` fixes
the descriptor word length `len`. -/
theorem descriptorAgrees_iff_pairedChunks [NeZero n] (calls : Fin n → RankCall) (len : ℕ)
    (hlen : ∀ r, (calls r).desc.words.length = len)
    (bound : ∀ r (i : Fin len), (calls r).desc.words[i.val]'(by rw [hlen r]; exact i.isLt) < 2 ^ 64) :
    pairedChunks (univ_nonempty (α := Fin n))
      (fun r (i : Fin len) => (calls r).desc.words[i.val]'(by rw [hlen r]; exact i.isLt)) ↔
      DescriptorAgrees calls := by
  rw [pairedChunks_eq (univ_nonempty (α := Fin n)) _ (fun r _ i => bound r i)]
  constructor
  · intro h s
    apply List.ext_getElem (by rw [hlen s, hlen 0])
    intro i hi1 hi2
    have hEq := congrFun (h s (mem_univ _) 0 (mem_univ _)) ⟨i, by rw [← hlen s]; exact hi1⟩
    exact hEq
  · intro h r _ t _
    funext i
    have hrt : (calls r).desc.words = (calls t).desc.words := (h r).trans (h t).symm
    simp only [hrt]

/-- Exact model of `distributed.rs::agree_execution_descriptor_and_preflight`
for a non-empty descriptor of length `len > 0` after `agree_plan_header` passes:
prefix chunks run `agree_descriptor_chunks`, `validate` and conditional `preflight`
run locally, and the final tail chunk is fused with `wire[0] = u64::from(local.is_err())`
into one stack-allocated MAX all-reduce.

Precedence is preserved verbatim: prefix or tail descriptor mismatch returns
`otherPreflight` ahead of `validate` (`unsupported`) and `preflight` (`localErr` /
`otherPreflight`). -/
def fusedDescriptorAndPreflight [NeZero n] {len : ℕ} (_hlen : 0 < len)
    (word : Fin n → Fin len → ℕ) (validateErr : Fin n → Option Error)
    (preflightErr : Fin n → Option Error) (r : Fin n) : Option Error :=
  let pre := (len - 1) / 64 * 64
  let prefixOk := ∀ (s : Finset (Fin len)), s ∈ (chunkTrace 64 len).take (pre / 64) →
    ∀ i ∈ s, complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
      univ.sup' univ_nonempty fun q => word q i
  let tailOk := ∀ i ∈ chunkSet 64 len (pre / 64),
    complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
      univ.sup' univ_nonempty fun q => word q i
  let localErr (q : Fin n) : Option Error :=
    if (validateErr q).isNone then preflightErr q else none
  let reducedFlag : ℕ := univ.sup' univ_nonempty fun q => indicator (localErr q).isSome
  if ¬ (prefixOk ∧ tailOk) then some .otherPreflight
  else match validateErr r with
    | some e => some e
    | none => if reducedFlag ≠ 0 then some ((localErr r).getD .otherPreflight) else none

theorem fusedDescriptorAndPreflight_spec [NeZero n] {len : ℕ} (hlen : 0 < len)
    (word : Fin n → Fin len → ℕ)
    (bound : ∀ q (i : Fin len), word q i < 2 ^ 64)
    (validateErr : Fin n → Option Error)
    (validateAgreed : (∀ q, word q = word 0) → ∀ q, validateErr q = validateErr 0)
    (preflightErr : Fin n → Option Error) (r : Fin n) :
    fusedDescriptorAndPreflight hlen word validateErr preflightErr r =
      if ¬ ∀ q, word q = word 0 then some .otherPreflight
      else match validateErr r with
        | some e => some e
        | none =>
          if ∀ q, preflightErr q = none then none
          else some ((preflightErr r).getD .otherPreflight) := by
  have ht := tail_shape len hlen
  set pre := (len - 1) / 64 * 64
  have htraceLen : (chunkTrace 64 len).length = pre / 64 + 1 := ht.2.2.2.1
  have hchunks :
      ((∀ s ∈ (chunkTrace 64 len).take (pre / 64),
          ∀ i ∈ s, complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
            univ.sup' univ_nonempty fun q => word q i) ∧
       (∀ i ∈ chunkSet 64 len (pre / 64),
          complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
            univ.sup' univ_nonempty fun q => word q i)) ↔
        pairedChunks (univ_nonempty (α := Fin n)) word := by
    have hlt : pre / 64 < (chunkTrace 64 len).length := by omega
    have htraceEq : chunkTrace 64 len =
        (chunkTrace 64 len).take (pre / 64) ++ [chunkSet 64 len (pre / 64)] := by
      have hlast := List.take_succ_eq_append_getElem hlt
      have hfull : (chunkTrace 64 len).take (pre / 64 + 1) = chunkTrace 64 len :=
        List.take_of_length_le (by omega)
      rw [hfull] at hlast
      rw [hlast]
      congr 1; congr 1
      simp [chunkTrace]
    unfold pairedChunks
    conv_rhs => rw [htraceEq]
    constructor
    · rintro ⟨hp, htail⟩ s hs
      simp only [List.mem_append, List.mem_singleton] at hs
      rcases hs with hs | rfl
      · exact hp s hs
      · exact htail
    · intro h
      exact ⟨fun s hs => h s (List.mem_append_left _ hs),
        h _ (List.mem_append_right _ (List.mem_singleton_self _))⟩
  have hpairEq : pairedChunks (univ_nonempty (α := Fin n)) word ↔ ∀ q, word q = word 0 := by
    rw [pairedChunks_eq (univ_nonempty (α := Fin n)) word (fun q _ i => bound q i)]
    exact ⟨fun h q => h q (mem_univ _) 0 (mem_univ _), fun h q _ t _ => (h q).trans (h t).symm⟩
  have hdescIff :
      ((∀ s ∈ (chunkTrace 64 len).take (pre / 64),
          ∀ i ∈ s, complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
            univ.sup' univ_nonempty fun q => word q i) ∧
       (∀ i ∈ chunkSet 64 len (pre / 64),
          complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
            univ.sup' univ_nonempty fun q => word q i)) ↔ ∀ q, word q = word 0 :=
    hchunks.trans hpairEq
  have hsupZero : ∀ (p : Fin n → Bool),
      (univ.sup' (univ_nonempty (α := Fin n)) fun q => indicator (p q)) = 0 ↔
        ∀ q, p q = false := by
    intro p
    constructor
    · intro hz q
      have hle : indicator (p q) ≤ 0 := hz ▸ Finset.le_sup' (fun q => indicator (p q)) (mem_univ q)
      cases hpq : p q <;> simp [indicator, hpq] at hle ⊢
    · intro hall
      apply Nat.le_zero.mp
      exact Finset.sup'_le _ _ fun q _ => by simp [indicator, hall q]
  unfold fusedDescriptorAndPreflight
  change (if ¬ ((∀ s ∈ (chunkTrace 64 len).take (pre / 64),
      ∀ i ∈ s, complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
        univ.sup' univ_nonempty fun q => word q i) ∧
    (∀ i ∈ chunkSet 64 len (pre / 64),
      complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
        univ.sup' univ_nonempty fun q => word q i)) then some .otherPreflight
    else match validateErr r with
      | some e => some e
      | none =>
        if (univ.sup' univ_nonempty fun q =>
            indicator (if (validateErr q).isNone then preflightErr q else none).isSome) ≠ 0 then
          some ((if (validateErr r).isNone then preflightErr r else none).getD .otherPreflight)
        else none) = _
  by_cases hdesc : ∀ q, word q = word 0
  · have hok := hdescIff.mpr hdesc
    rw [ite_eq_right (not_not.mpr hok), ite_eq_right (not_not.mpr hdesc)]
    have hval := validateAgreed hdesc
    cases hv : validateErr r with
    | some e => rfl
    | none =>
      have hvAll : ∀ q, validateErr q = none := fun q =>
        (hval q).trans ((hval r).symm.trans hv)
      have hflag :
          (univ.sup' (univ_nonempty (α := Fin n)) fun q =>
            indicator (if (validateErr q).isNone then preflightErr q else none).isSome) = 0 ↔
            ∀ q, preflightErr q = none := by
        rw [hsupZero]
        constructor
        · intro h q
          have hq := h q
          simp only [hvAll q, Option.isNone_none, ↓reduceIte, Option.isSome_eq_false_iff,
            Option.isNone_iff_eq_none] at hq
          exact hq
        · intro h q
          simp [hvAll q, h q]
      by_cases hp : ∀ q, preflightErr q = none
      · rw [ite_eq_right (not_not.mpr (hflag.mpr hp)), ite_eq_left hp]
      · have hne : (univ.sup' (univ_nonempty (α := Fin n)) fun q =>
            indicator (if (validateErr q).isNone then preflightErr q else none).isSome) ≠ 0 :=
          fun hz => hp (hflag.mp hz)
        rw [ite_eq_left hne, ite_eq_right hp]
        simp
  · have hbad : ¬ ((∀ s ∈ (chunkTrace 64 len).take (pre / 64),
        ∀ i ∈ s, complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
          univ.sup' univ_nonempty fun q => word q i) ∧
      (∀ i ∈ chunkSet 64 len (pre / 64),
        complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
          univ.sup' univ_nonempty fun q => word q i)) :=
      fun h => hdesc (hdescIff.mp h)
    rw [ite_eq_left hbad, ite_eq_left hdesc]

/-- One-line mutation of `fusedDescriptorAndPreflight` that omits the chunked
descriptor-word comparison (`prefixOk ∧ tailOk`) and proceeds directly to
`validateErr` and the fused preflight flag. -/
def fusedDescriptorAndPreflightNoDescCheck [NeZero n] {len : ℕ} (_hlen : 0 < len)
    (_word : Fin n → Fin len → ℕ) (validateErr : Fin n → Option Error)
    (preflightErr : Fin n → Option Error) (r : Fin n) : Option Error :=
  let localErr (q : Fin n) : Option Error :=
    if (validateErr q).isNone then preflightErr q else none
  let reducedFlag : ℕ := univ.sup' univ_nonempty fun q => indicator (localErr q).isSome
  match validateErr r with
  | some e => some e
  | none => if reducedFlag ≠ 0 then some ((localErr r).getD .otherPreflight) else none

/-- `begin` then `begin_collection`'s `run.validate` (`collections.rs:72-108`,
`unified/collections.rs:41-59`), as seen by rank `r`. `agree_execution_descriptor_ref`
uses stack-allocated 64-word complemented-MAX chunks and never allocates. -/
def entryAt [NeZero n] (calls : Fin n → RankCall) (r : Fin n) : Option CollectionError :=
  let c := calls r
  if ¬ Agreed fun s => (calls s).headerWords then some .headerMismatch
  else if c.sources ≠ c.destinations then some .countMismatch
  else if c.sources = 0 then some .empty
  else if ¬ Agreed fun s => (calls s).planWords then some .headerMismatch
  else if ¬ DescriptorAgrees calls then some .headerMismatch
  else if overlapUnsupported c.inPlace c.overlap c.desc.method then some (.member 0 .unsupported)
  else none

/-- The descriptor outcome `entryError` reads: the second header then the
chunked descriptor words, in `distributed.rs::agree_execution_descriptor_ref`'s
order. Execution-path agreement never allocates. -/
def specDescriptor [NeZero n] (calls : Fin n → RankCall) : Descriptor :=
  if ¬ Agreed fun s => (calls s).planWords then .mismatch
  else if ¬ DescriptorAgrees calls then .mismatch
  else .agreed

/-- The standalone `distributed.rs::agree_execution_descriptor_and_preflight`
descriptor-entry check. -/
def standaloneEntryAt [NeZero n] (calls : Fin n → RankCall) : Option Error :=
  if (calls 0).collection then some .otherPreflight
  else if ¬ Agreed fun r => (calls r).planWords then some .otherPreflight
  else if ¬ DescriptorAgrees calls then some .otherPreflight
  else none

private theorem standalonePlanWords_agree_headers [NeZero n] (calls : Fin n → RankCall)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64)
    (plan : Agreed fun r => (calls r).planWords) :
    ∀ r, (calls r).standaloneHeader = (calls 0).standaloneHeader := by
  have words := (agreed_iff _ fun s => (calls s).planWords_lt).1 plan
  intro r
  have hwords := words r
  have hop : (calls r).opWord = (calls 0).opWord := by
    simpa [RankCall.planWords] using congrFun hwords (1 : Fin 5)
  have flags := RankCall.opWord_inj hop
  have hshape : (calls r).desc.shape.length = (calls 0).desc.shape.length :=
    countWord_inj (bounded r).1 (bounded 0).1
      (by simpa [RankCall.planWords] using congrFun hwords (2 : Fin 5))
  have hgrid : (calls r).desc.grid.length = (calls 0).desc.grid.length :=
    countWord_inj (bounded r).2.1 (bounded 0).2.1
      (by simpa [RankCall.planWords] using congrFun hwords (3 : Fin 5))
  have hlen : (calls r).desc.words.length = (calls 0).desc.words.length :=
    countWord_inj (bounded r).2.2 (bounded 0).2.2
      (by simpa [RankCall.planWords] using congrFun hwords (4 : Fin 5))
  apply StandaloneHeader.ext
  · simp [RankCall.standaloneHeader, RankCall.header, flags.1]
  · exact hop
  · exact hshape
  · exact hgrid
  · exact hlen

theorem standaloneEntryAt_eq_standaloneEntryError [NeZero n] (calls : Fin n → RankCall)
    (single : (calls 0).collection = false)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64) :
    standaloneEntryAt calls =
      standaloneEntryError (fun r => (calls r).standaloneHeader) (specDescriptor calls) := by
  by_cases hplan : Agreed fun r => (calls r).planWords
  · by_cases hdesc : DescriptorAgrees calls
    · have headers := standalonePlanWords_agree_headers calls bounded hplan
      have first : (calls 0).standaloneHeader.call = .single := by
        simp [RankCall.standaloneHeader, RankCall.header, single]
      simp [standaloneEntryAt, specDescriptor, standaloneEntryError, single,
        hplan, hdesc, first, headers]
    · simp [standaloneEntryAt, specDescriptor, standaloneEntryError, single,
        hplan, hdesc]
  · simp [standaloneEntryAt, specDescriptor, standaloneEntryError, single, hplan]

private def RankCall.withCollectionFields (c : RankCall) (family : BitVec 64)
    (sources destinations : ℕ) : RankCall :=
  { c with family := family, sources := sources, destinations := destinations }

theorem standaloneEntryAt_ignores_collection_fields [NeZero n] (calls : Fin n → RankCall)
    (family : Fin n → BitVec 64) (sources destinations : Fin n → ℕ)
    (_single : (calls 0).collection = false) :
    standaloneEntryAt calls = standaloneEntryAt
      (fun r => (calls r).withCollectionFields (family r) (sources r) (destinations r)) := by
  rfl

theorem standaloneEntryAt_fixes_run [NeZero n] (calls : Fin n → RankCall) (plan : ℕ)
    (single : (calls 0).collection = false)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64)
    (wellFormed : ∀ r, (calls r).WellFormed) (entered : standaloneEntryAt calls = none) :
    ∀ r, (calls r).run plan = (calls 0).run plan := by
  have hplan : Agreed fun r => (calls r).planWords := by
    by_contra hnot
    simp [standaloneEntryAt, single, hnot] at entered
  have hdesc : DescriptorAgrees calls := by
    by_contra hnot
    simp [standaloneEntryAt, single, hplan, hnot] at entered
  have words := (agreed_iff _ fun s => (calls s).planWords_lt).1 hplan
  intro r
  have hwords := words r
  have hop : (calls r).opWord = (calls 0).opWord := by
    simpa [RankCall.planWords] using congrFun hwords (1 : Fin 5)
  have flags := RankCall.opWord_inj hop
  have hshape : (calls r).desc.shape.length = (calls 0).desc.shape.length :=
    countWord_inj (bounded r).1 (bounded 0).1
      (by simpa [RankCall.planWords] using congrFun hwords (2 : Fin 5))
  have hgrid : (calls r).desc.grid.length = (calls 0).desc.grid.length :=
    countWord_inj (bounded r).2.1 (bounded 0).2.1
      (by simpa [RankCall.planWords] using congrFun hwords (3 : Fin 5))
  have haxes : (calls r).desc.axes.length = (calls 0).desc.axes.length := by
    rw [(wellFormed r), (wellFormed 0), hshape]
  have hmethod := descriptor_fixes_transposeMethod hshape hgrid haxes (hdesc r)
  simp [RankCall.run, flags.2.1, flags.2.2.1, flags.2.2.2.2, hmethod]

/-- After both headers and the descriptor agree, the inputs of `run.validate` agree:
`in_place` through the operation word, `overlap` through its flag bit, and the
transport method through the descriptor. -/
theorem validate_inputs_agree [NeZero n] {calls : Fin n → RankCall}
    (coll : (calls 0).collection = true) (bounded : ∀ r, (calls r).Bounded)
    (wf : ∀ r, (calls r).WellFormed) (header : Agreed fun s => (calls s).headerWords)
    (plan : Agreed fun s => (calls s).planWords) (descriptor : DescriptorAgrees calls) (r : Fin n) :
    (calls r).inPlace = (calls 0).inPlace ∧ (calls r).overlap = (calls 0).overlap ∧
      (calls r).desc.method = (calls 0).desc.method := by
  have hw := (agreed_iff _ fun s => (calls s).headerWords_lt).1 header r
  have pw := (agreed_iff _ fun s => (calls s).planWords_lt).1 plan r
  obtain ⟨op, -⟩ := collectionHeader_fixes_counts coll (bounded 0) (bounded r) hw.symm
  have flags := RankCall.opWord_inj op
  have shape : (calls r).desc.shape.length = (calls 0).desc.shape.length :=
    countWord_inj (bounded r).2.2.1 (bounded 0).2.2.1 (congrFun pw 2)
  have grid : (calls r).desc.grid.length = (calls 0).desc.grid.length :=
    countWord_inj (bounded r).2.2.2 (bounded 0).2.2.2 (congrFun pw 3)
  refine ⟨flags.2.1.symm, flags.2.2.2.2.symm, descriptor_fixes_transposeMethod shape grid ?_
    (descriptor r)⟩
  rw [wf r, wf 0, shape]

/-- Every rank's entry result is the specification's `entryError` of the agreed
collection: the Rust order and variants, read through the header bridge. -/
theorem entryAt_eq_entryError [NeZero n] {calls : Fin n → RankCall}
    (coll : (calls 0).collection = true) (bounded : ∀ r, (calls r).Bounded)
    (wf : ∀ r, (calls r).WellFormed) (plan : ℕ) (r : Fin n) :
    entryAt calls r =
      entryError (fun s => (calls s).header) (specDescriptor calls) ((calls 0).run plan) := by
  have bridge := agreed_iff _ fun s => (calls s).headerWords_lt
  by_cases h : Agreed fun s => (calls s).headerWords
  · have fix (s : Fin n) := collectionHeader_fixes_counts coll (bounded 0) (bounded s)
      ((bridge.1 h s).symm)
    have heads (s : Fin n) : (calls s).header = (calls 0).header := by
      obtain ⟨op, hc, src, dst, fam⟩ := fix s
      simp [RankCall.header, hc, coll, op, src, dst, fam]
    obtain ⟨-, -, src, dst, -⟩ := fix r
    have first : ¬ ((calls 0).header.call ≠ .collection ∨
        ∃ s, (calls s).header ≠ (calls 0).header) := by
      simp only [ne_eq, not_or, not_not, not_exists]
      exact ⟨by simp [RankCall.header, coll], heads⟩
    simp only [entryAt, entryError, h, first, ← src, ← dst, not_true, ite_false]
    simp only [RankCall.header, specDescriptor]
    by_cases count : (calls 0).sources ≠ (calls 0).destinations
    · simp [count]
    by_cases empty : (calls 0).sources = 0
    · simp [empty]
    by_cases planned : Agreed fun s => (calls s).planWords
    swap; · simp [count, empty, planned]
    by_cases same : DescriptorAgrees calls
    swap; · simp [count, empty, planned, same]
    have v := validate_inputs_agree coll bounded wf h planned same r
    simp only [count, empty, planned, same, RankCall.run, v.1, v.2.1, v.2.2, not_true,
      ite_false]
    rfl
  · have mixed : ∃ s, (calls s).header ≠ (calls 0).header := by
      by_contra all
      push Not at all
      exact h (bridge.2 fun s => (RankCall.headerWords_of_header coll (all s).symm).symm)
    simp [entryAt, entryError, h, mixed]

/-! ## One single run

`unified.rs::begin_run` agrees the descriptor, validates the run
options and agrees the local preflight. The route then walks its gates in lock
step. A local stage error is deferred (`unified.rs::StageOutcome`):
the failing rank skips its later local stages but still joins every transition.
A transition error is agreed by the transport and returns at once, ahead of any
deferred stage error. -/

/-- The buffer an overlapped transition writes in place: the complex
`ws.intermediate` or the real `ws.staging.intermediate` of R2C/C2R plans. -/
inductive Site where
  | intermediate | staging
  deriving DecidableEq

/-- The plan identity, both intermediates and opaque scratch contents. `none` is
an absent buffer: an in-place-only workspace has no `intermediate`
(`same_type.rs:97-128`) and only a staged real plan has `staging`
(`real.rs:719-755`). `some false` is a buffer whose layout guard was dropped. -/
structure Ws where
  owner : ℕ
  intermediate : Option Bool
  staging : Option Bool
  scratch : ℕ
  deriving DecidableEq

namespace Ws

def poisoned (w : Ws) : Bool := w.intermediate == some false || w.staging == some false

def abs (w : Ws) : Workspace :=
  ⟨w.owner, w.intermediate.isNone, if w.poisoned then .unusable else .usable, w.scratch⟩

/-- A panicking overlapped callback drops the `LayoutWriteGuard` on every rank
(`point_to_point_transpose.rs:332-379, 741-757`), leaving that buffer poisoned. -/
def poison (w : Ws) : Site → Ws
  | .intermediate => { w with intermediate := some false }
  | .staging => { w with staging := some false }

theorem poison_poisoned (w : Ws) (site : Site) : (w.poison site).poisoned = true := by
  cases site <;> simp [poison, poisoned]

theorem abs_usable {w : Ws} (h : w.poisoned = false) : w.abs.state = .usable := by
  simp [abs, h]

end Ws

/-- Faults of one invocation, fixed when it begins. Gates are numbered from 0. -/
structure Faults (n : ℕ) (α : Type) where
  /-- A rank-local error code of the local stage at a gate. -/
  stage : Fin n → ℕ → Option ℕ
  /-- A transport error at a transition gate; the variant may differ per rank. -/
  transition : ℕ → Option (Fin n → ℕ)
  /-- The origin rank, transition gate and buffer of an overlapped callback panic. -/
  overlapPanic : Option (Fin n × ℕ × Site)
  /-- A panic inside the in-place poison transaction (`same_type.rs:537-541`). -/
  ipPanic : Option (Fin n)
  /-- The arbitrary contents a failed run leaves in a written destination. -/
  leftover : Fin n → α

/-- A local stage, which may go through `write_stage_and_commit_layout` and may
write the caller's destination; a collective transition (with `output = true`
when a succeeding `run_transition_into` writes directly into `dst`); or the C2R
check. -/
inductive Gate where
  | stage (commit output : Bool)
  | transition (output : Bool := false)
  | check
  deriving DecidableEq

/-- The first stage writes the intermediate and commits its layout; each
transition is followed by an in-place stage; C2R checks the spectrum before its
boundary stage (and any staged real tail) writes `dst` (`real.rs:425-525`).
For same-type and R2C runs with `transitions > 0`, `directFinal` is supplied by
the concrete route (`Job.directFinal`): `true` when the actual final transition
runs via `run_transition_into` (any non-overlapped-P2P final transition,
including `Identity`/`Local`/`AllToAllv`/non-overlapped `PointToPoint`, or a
reverse non-`Identity` `initial_transition.backward`, `same_type.rs:605-617,
693-726`, `real.rs:367-382, 663-692`), and `false` when it writes to
`intermediate` instead. -/
def route (kind : Execution) (transitions : ℕ) (directFinal : Bool := false) : List Gate :=
  match kind with
  | .complexToReal _ =>
      .stage true false ::
        ((List.replicate transitions [Gate.transition false, .stage false false]).flatten ++
          [Gate.check, .stage false true])
  | _ =>
      match transitions with
      | 0 => [.stage true false, .stage false true]
      | t + 1 =>
          .stage true false ::
            ((List.replicate t [Gate.transition false, .stage false false]).flatten ++
              [Gate.transition directFinal, .stage false false, .stage false true])

/-- The per-rank state the walk accumulates. `layout` is the gate whose layout the
intermediate has active; `none` is the layout an earlier call left, never one this
route commits. -/
structure Acc (n : ℕ) where
  firstError : Fin n → Option ℕ
  layout : Fin n → Option ℕ
  written : Fin n → Bool

namespace Acc

def start : Acc n := ⟨fun _ => none, fun _ => none, fun _ => false⟩

def failed (a : Acc n) : Bool := decide (∃ r, (a.firstError r).isSome)

def synced (a : Acc n) : Bool := decide (∀ r s, a.layout r = a.layout s)

/-- The code `CollectivePreconditionFailed` a peer reports after a failed agreement. -/
def peerCode : ℕ := 0

def codes (a : Acc n) (r : Fin n) : ℕ := (a.firstError r).getD peerCode

/-- `unified.rs::StageOutcome::stage` skips a stage after the first error. A stage
that runs commits its layout even when it fails. -/
def stage (a : Acc n) (f : Faults n α) (p : ℕ) (commit output : Bool) : Acc n where
  firstError r := match a.firstError r with
    | some e => some e
    | none => f.stage r p
  layout r := if commit && (a.firstError r).isNone then some p else a.layout r
  written r := a.written r || (output && (a.firstError r).isNone)

end Acc

inductive Halt (n : ℕ) where
  | success
  | invalidSpectrum
  | failed (codes : Fin n → ℕ) (written : Fin n → Bool)
  /-- A transition whose ranks hold different layouts fails its agreed preflight. -/
  | desync (written : Fin n → Bool)
  | overlapPanic (origin : Fin n) (site : Site) (written : Fin n → Bool)

def Faults.panicAt (f : Faults n α) (overlapped : Bool) (p : ℕ) : Option (Fin n × Site) :=
  match f.overlapPanic with
  | some (o, q, site) => if overlapped && q == p then some (o, site) else none
  | none => none

/-- `rejected` is the agreed spectrum verdict of a C2R run. The closing
agreement (`StageOutcome::agree`) runs at the C2R check and at the end. -/
def walk (f : Faults n α) (overlapped rejected : Bool) : ℕ → List Gate → Acc n → Halt n
  | _, [], a => if a.failed then .failed a.codes a.written else .success
  | p, .stage c o :: gs, a => walk f overlapped rejected (p + 1) gs (a.stage f p c o)
  | p, .transition out :: gs, a =>
    match f.panicAt overlapped p with
    | some (o, site) => .overlapPanic o site a.written
    | none =>
      if a.synced then
        match f.transition p with
        | some codes => .failed codes a.written
        | none =>
          walk f overlapped rejected (p + 1) gs
            { a with layout := fun _ => some p, written := fun r => a.written r || out }
      else .desync a.written
  | p, .check :: gs, a =>
    if a.failed then .failed a.codes a.written
    else if rejected then .invalidSpectrum
    else walk f overlapped rejected (p + 1) gs a

/-- One invocation. `structural` is a rank's layout, extent or buffer-length
preflight failure, which the specification reports as `otherPreflight`.
`descriptorAgreed` is whether `begin_run`'s plan-header and chunked
complemented-MAX descriptor comparison matched across every rank.
`directFinal` is a route-level property of the concrete plan (not inferred from
`Run.method` alone): `true` when an out-of-place non-C2R plan runs its final
transition directly into `dst` via `run_transition_into`. -/
structure Job (n : ℕ) (α : Type) where
  run : Run
  kind : Execution
  transitions : ℕ
  structural : Fin n → Option Error
  faults : Faults n α
  expected : Fin n → α
  descriptorAgreed : Bool := true
  directFinal : Bool := false

inductive Reply (n : ℕ) (α : Type) where
  | rejected (errors : Fin n → Error)
  /-- The panicking rank unwinds out of the poison transaction; peers stay in flight. -/
  | unwound (origin : Fin n)
  | done (out : RunOutcome) (failure : Fin n → RankFailure) (y : Fin n → Member α)
      (next : Fin n → Ws)

def Reply.toStandalone : Reply n α → StandaloneOutcome n
  | .rejected errors => .preflightRejected errors
  | .unwound origin => .unwound origin
  | .done out .. => .completed out

def Reply.postStates (reply : Reply n α) (x : Fin n → Member α) (ws : Fin n → Ws) :
    (Fin n → Member α) × (Fin n → Workspace) :=
  match reply with
  | .rejected _ => (x, fun r => (ws r).abs)
  | .unwound origin =>
      (fun r => if r = origin then { x r with carrier := .poisoned } else x r,
        fun r => (ws r).abs)
  | .done _ _ y next => (y, fun r => (next r).abs)

/-- A failed run poisons an in-place carrier and may leave partial output. -/
def failedMember (run : Run) (x : Member α) (leftover : α) (written : Bool) : Member α :=
  { x with dst := if run.inPlace || written then leftover else x.dst
           carrier := if run.inPlace then .poisoned else x.carrier }

namespace Job

/-- The local preflight. The out-of-place preflight reads the active layout of
both intermediates last (`unified.rs::preflight_out_of_place`,
`real.rs::preflight_real`). -/
def pre (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) (r : Fin n) : Option Error :=
  match resourceError j.run (j.kind == .sameType) (x r) (ws r).abs (j.structural r) with
  | some e => some e
  | none => if !j.run.inPlace && (ws r).poisoned then some .otherPreflight else none

def failedOutcome (j : Job n α) : RunOutcome := if j.run.inPlace then .ipExecErr else .oopStageErr

/-- The in-place carrier commits only after the closing agreement
(`same_type.rs:552-556`); C2R writes `dst` only after an accepted check. -/
def publish (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) : Halt n → Reply n α
  | .success => .done .success (fun _ => .localError Acc.peerCode)
      (fun r => Completed j.run (x r) (j.expected r)) ws
  | .invalidSpectrum => .done .invalidSpectrum (fun _ => .localError Acc.peerCode) x ws
  | .failed codes written => .done j.failedOutcome (fun r => .localError (codes r))
      (fun r => failedMember j.run (x r) (j.faults.leftover r) (written r)) ws
  | .desync written => .done j.failedOutcome (fun _ => .localError Acc.peerCode)
      (fun r => failedMember j.run (x r) (j.faults.leftover r) (written r)) ws
  | .overlapPanic o site written => .done .oopOverlapPanic
      (fun r => if r = o then .unwind else .peerPanicked)
      (fun r => failedMember j.run (x r) (j.faults.leftover r) (written r))
      (fun r => (ws r).poison site)

/-- Only an in-place run has a poison transaction. -/
def ipPanic (j : Job n α) : Option (Fin n) := if j.run.inPlace then j.faults.ipPanic else none

def route (j : Job n α) : List Gate :=
  Model.route j.kind j.transitions j.directFinal

def halt (j : Job n α) : Halt n :=
  walk j.faults j.run.overlap (decide (j.kind = .complexToReal false)) 0
    j.route .start

/-- In-place execution of a plan that is not same-type does not typecheck. -/
def static (j : Job n α) : Bool := j.run.inPlace && !(j.kind == .sameType)

/-- `execute_into`, `execute_in_place` and `execute_real` (`same_type.rs:488-557`,
`real.rs:715-740`). `begin_run` (`unified.rs:1607-1622`) fuses the final
descriptor chunk with the preflight flag in `agree_execution_descriptor_and_preflight`,
preserving precedence: descriptor mismatch wins over `run.validate`, which wins
over local/peer preflight errors. -/
def invoke (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) : Reply n α :=
  if j.static = false ∧ j.descriptorAgreed = false then .rejected fun _ => .otherPreflight
  else if ∀ r, j.pre x ws r = none then
    match j.ipPanic with
    | some o => .unwound o
    | none => j.publish x ws j.halt
  else .rejected fun r => (j.pre x ws r).getD .otherPreflight

def withEntry [NeZero n] (j : Job n α) (calls : Fin n → RankCall) : Job n α :=
  ⟨(calls 0).run j.run.plan, j.kind, j.transitions, j.structural, j.faults, j.expected,
    decide (standaloneEntryAt calls = none), j.directFinal⟩

end Job

/-! ## The walk -/

section Walk
variable {f : Faults n α} {ov rej : Bool}

theorem walk_invalid {p : ℕ} {gs : List Gate} {a : Acc n}
    (h : walk f ov rej p gs a = .invalidSpectrum) : rej = true := by
  induction gs generalizing p a with
  | nil => simp only [walk] at h; split at h <;> cases h
  | cons g gs ih =>
    cases g with
    | stage => exact ih h
    | transition =>
      simp only [walk] at h
      split at h
      · cases h
      · split at h
        · split at h
          · cases h
          · exact ih h
        · cases h
    | check =>
      simp only [walk] at h
      split at h
      · cases h
      · split at h
        · assumption
        · exact ih h

/-- A run that reaches the C2R check succeeds only after an accepted spectrum. -/
theorem walk_success {p : ℕ} {gs : List Gate} {a : Acc n}
    (h : walk f ov rej p gs a = .success) (checked : Gate.check ∈ gs) : rej = false := by
  induction gs generalizing p a with
  | nil => cases checked
  | cons g gs ih =>
    cases g with
    | stage => exact ih h (by simpa using checked)
    | transition =>
      simp only [walk] at h
      split at h
      · cases h
      · split at h
        · split at h
          · cases h
          · exact ih h (by simpa using checked)
        · cases h
    | check =>
      simp only [walk] at h
      split at h
      · cases h
      · split at h
        · cases h
        · simpa using ‹¬rej = true›

theorem walk_panic {p : ℕ} {gs : List Gate} {a : Acc n} {o : Fin n} {site : Site}
    {w : Fin n → Bool} (h : walk f ov rej p gs a = .overlapPanic o site w) : ov = true := by
  induction gs generalizing p a with
  | nil => simp only [walk] at h; split at h <;> cases h
  | cons g gs ih =>
    cases g with
    | stage => exact ih h
    | transition =>
      simp only [walk] at h
      split at h
      · rename_i panic
        unfold Faults.panicAt at panic
        split at panic
        · split at panic
          · rename_i on; exact (Bool.and_eq_true _ _).mp on |>.1
          · cases panic
        · cases panic
      · split at h
        · split at h
          · cases h
          · exact ih h
        · cases h
    | check =>
      simp only [walk] at h
      split at h
      · cases h
      · split at h
        · cases h
        · exact ih h

/-- Layouts stay equal on every rank when only the first stage commits, so a
deferred stage error never makes a later transition's agreed preflight fail. -/
theorem walk_synced {p : ℕ} {gs : List Gate} {a : Acc n} (sync : a.synced = true)
    (later : ∀ c o, Gate.stage c o ∈ gs → c = false) (w : Fin n → Bool) :
    walk f ov rej p gs a ≠ .desync w := by
  induction gs generalizing p a with
  | nil => simp only [walk]; split <;> simp
  | cons g gs ih =>
    have tail : ∀ c o, Gate.stage c o ∈ gs → c = false :=
      fun c o mem => later c o (List.mem_cons_of_mem _ mem)
    cases g with
    | stage c o =>
      have c0 : c = false := later c o List.mem_cons_self
      subst c0
      exact ih (by simpa [Acc.synced, Acc.stage] using sync) tail
    | transition =>
      simp only [walk, sync, ite_true]
      split
      · simp
      · split
        · simp
        · exact ih (by simp [Acc.synced]) tail
    | check =>
      simp only [walk]
      split
      · simp
      · split
        · simp
        · exact ih sync tail

/-- `unified.rs::write_stage_and_commit_layout`: from any earlier
layouts, a committing stage leaves every rank on that stage's layout, including
a rank whose stage fails there, and every later transition still runs on agreed
layouts. -/
theorem stage_error_activates_layout {p : ℕ} {o : Bool} (a : Acc n)
    (clean : ∀ r, a.firstError r = none) {r : Fin n} {e : ℕ} (fault : f.stage r p = some e) :
    (a.stage f p true o).firstError r = some e ∧ (∀ s, (a.stage f p true o).layout s = some p) ∧
      ∀ gs : List Gate, (∀ c o, Gate.stage c o ∈ gs → c = false) → ∀ w,
        walk f ov rej (p + 1) gs (a.stage f p true o) ≠ .desync w := by
  have layout (s : Fin n) : (a.stage f p true o).layout s = some p := by simp [Acc.stage, clean]
  refine ⟨by simp [Acc.stage, clean, fault], layout, fun gs later w => walk_synced ?_ later w⟩
  simp [Acc.synced, layout]

/-- The start layout is none of the route's, so this fails unless the first stage
commits on every rank, failing ones included. -/
theorem halt_synced (j : Job n α) (w : Fin n → Bool) : j.halt ≠ .desync w := by
  unfold Job.halt Job.route Model.route
  cases hk : j.kind with
  | complexToReal _ =>
    simp only [walk]
    refine walk_synced (by simp [Acc.synced, Acc.stage, Acc.start]) ?_ w
    intro c o mem
    simp only [List.mem_append, List.mem_flatten, List.mem_replicate, List.mem_cons,
      List.not_mem_nil, or_false, reduceCtorEq, Gate.stage.injEq, false_or] at mem
    rcases mem with ⟨l, ⟨-, rfl⟩, mem⟩ | h
    · simp at mem; exact mem.1
    · exact h.1
  | sameType | realToComplex =>
    cases ht : j.transitions with
    | zero =>
      simp only [walk]
      split <;> simp
    | succ t =>
      simp only [walk]
      refine walk_synced (by simp [Acc.synced, Acc.stage, Acc.start]) ?_ w
      intro c o mem
      simp only [List.mem_append, List.mem_flatten, List.mem_replicate, List.mem_cons,
        List.not_mem_nil, or_false, reduceCtorEq, Gate.stage.injEq, false_or] at mem
      rcases mem with ⟨l, ⟨-, rfl⟩, mem⟩ | h | h
      · simp at mem; exact mem.1
      · exact h.1
      · exact h.1

/-- A recorded local error is reported: the call neither succeeds nor reaches the
spectrum verdict. -/
theorem walk_failed {p : ℕ} {gs : List Gate} {a : Acc n} (failed : a.failed = true) :
    walk f ov rej p gs a ≠ .success ∧ walk f ov rej p gs a ≠ .invalidSpectrum := by
  have keep (b : Acc n) (q : ℕ) (c o : Bool) (h : b.failed = true) : (b.stage f q c o).failed = true := by
    simp only [Acc.failed, decide_eq_true_eq] at h ⊢
    obtain ⟨r, hr⟩ := h
    refine ⟨r, ?_⟩
    simp only [Acc.stage]
    split <;> simp_all
  induction gs generalizing p a with
  | nil => simp [walk, failed]
  | cons g gs ih =>
    cases g with
    | stage c o => exact ih (keep a p c o failed)
    | transition =>
      simp only [walk]
      split
      · simp
      · split
        · split
          · simp
          · exact ih (by simpa [Acc.failed] using failed)
        · simp
    | check => simp [walk, failed]

/-- A stage fault on a reached stage makes the call fail. Unless the spectrum
check comes first, it is reported ahead of the verdict, as `check_spectrum` runs
`StageOutcome::agree` before reducing the spectrum (`real.rs:248-292`). -/
theorem walk_stage_fault {p i : ℕ} {gs : List Gate} {a : Acc n} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : gs[i]? = some (.stage c o)) (fault : f.stage r (p + i) = some e) :
    walk f ov rej p gs a ≠ .success ∧
      (Gate.check ∉ gs.take i → walk f ov rej p gs a ≠ .invalidSpectrum) := by
  induction gs generalizing p a i with
  | nil => simp at hi
  | cons g gs ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
      subst hi
      have failed : (a.stage f p c o).failed = true := by
        simp only [Acc.failed, decide_eq_true_eq]
        refine ⟨r, ?_⟩
        simp only [Acc.stage]
        split <;> simp_all
      have h := walk_failed (f := f) (ov := ov) (rej := rej) (p := p + 1) (gs := gs) failed
      exact ⟨h.1, fun _ => h.2⟩
    | succ i =>
      simp only [List.getElem?_cons_succ] at hi
      rw [show p + (i + 1) = (p + 1) + i by omega] at fault
      cases g with
      | stage c' o' =>
        have h := ih (a := a.stage f p c' o') hi fault
        exact ⟨h.1, fun nc => h.2 (by simpa using nc)⟩
      | transition out =>
        simp only [walk]
        split
        · simp
        · split
          · split
            · simp
            · have h := ih (a := { a with layout := fun _ => some p, written := fun r => a.written r || out }) hi fault
              exact ⟨h.1, fun nc => h.2 (by simpa using nc)⟩
          · simp
      | check =>
        refine ⟨?_, fun nc => absurd (by simp) nc⟩
        simp only [walk]
        split
        · simp
        · split
          · simp
          · exact (ih hi fault).1

/-- An agreed transition error returns at once with its own per-rank variants,
ahead of any deferred local stage error (`same_type.rs:507-516, 547-555`), and
preserves `a.written` because transport preflight and reservation failures agree
before mutating the destination (`alltoallv_transpose.rs:209-220`,
`point_to_point_transpose.rs:591-611`). -/
theorem walk_transition_priority {p : ℕ} {out : Bool} {gs : List Gate} {a : Acc n}
    {codes : Fin n → ℕ}
    (sync : a.synced = true) (calm : f.panicAt ov p = none) (bad : f.transition p = some codes) :
    walk f ov rej p (.transition out :: gs) a = .failed codes a.written := by
  simp [walk, calm, sync, bad]

theorem check_mem_route (j : Job n α) (c2r : ∃ accepted, j.kind = .complexToReal accepted) :
    Gate.check ∈ j.route := by
  obtain ⟨_, h⟩ := c2r
  simp [Job.route, Model.route, h]

/-- A stage fault on any stage the route reaches makes the call fail. -/
theorem halt_stage_fault (j : Job n α) {i : ℕ} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : j.route[i]? = some (.stage c o)) (fault : j.faults.stage r i = some e) :
    j.halt ≠ .success :=
  (walk_stage_fault hi (by simpa using fault)).1

/-- A local error at a stage before the C2R check is reported as a failure even
when the spectrum would be rejected. -/
theorem halt_deferred_before_verdict (j : Job n α) {i : ℕ} {c o : Bool} {r : Fin n} {e : ℕ}
    (hi : j.route[i]? = some (.stage c o)) (fault : j.faults.stage r i = some e)
    (before : Gate.check ∉ j.route.take i) :
    (∃ codes w, j.halt = .failed codes w) ∨ ∃ o site w, j.halt = .overlapPanic o site w := by
  have h := walk_stage_fault (f := j.faults) (ov := j.run.overlap)
    (rej := decide (j.kind = .complexToReal false)) (p := 0) (a := .start) hi (by rwa [Nat.zero_add])
  have synced := halt_synced j
  unfold Job.halt at synced ⊢
  generalize walk _ _ _ _ _ _ = halt at h synced
  cases halt with
  | success => exact absurd rfl h.1
  | invalidSpectrum => exact absurd rfl (h.2 before)
  | failed codes w => exact .inl ⟨codes, w, rfl⟩
  | desync w => exact absurd rfl (synced w)
  | overlapPanic o site w => exact .inr ⟨o, site, w, rfl⟩

/-- The first transition's error wins over every deferred stage error of the
first stage, whatever the ranks' stage faults. -/
theorem halt_transition_priority (j : Job n α) (more : 0 < j.transitions) {codes : Fin n → ℕ}
    (calm : j.faults.panicAt j.run.overlap 1 = none) (bad : j.faults.transition 1 = some codes) :
    ∃ w, j.halt = .failed codes w := by
  obtain ⟨t, ht⟩ := Nat.exists_eq_add_of_lt more
  unfold Job.halt Job.route Model.route
  rw [ht, Nat.zero_add]
  cases j.kind with
  | complexToReal _ =>
    rw [List.replicate_succ, List.flatten_cons]
    exact ⟨_, walk_transition_priority (p := 1) (a := Acc.start.stage j.faults 0 true false)
      (by simp [Acc.synced, Acc.stage, Acc.start]) calm bad⟩
  | sameType | realToComplex =>
    cases t with
    | zero =>
      exact ⟨_, walk_transition_priority (p := 1) (a := Acc.start.stage j.faults 0 true false)
        (by simp [Acc.synced, Acc.stage, Acc.start]) calm bad⟩
    | succ t' =>
      rw [List.replicate_succ, List.flatten_cons]
      exact ⟨_, walk_transition_priority (p := 1) (a := Acc.start.stage j.faults 0 true false)
        (by simp [Acc.synced, Acc.stage, Acc.start]) calm bad⟩

private theorem walk_failed_written_all {p : ℕ} {gs : List Gate} {a : Acc n}
    (sync : a.synced = true) (failed : a.failed = true) (allW : ∀ r, a.written r = true)
    (later : ∀ c o, Gate.stage c o ∈ gs → c = false) (noCheck : Gate.check ∉ gs)
    (noPanic : ∀ q, f.panicAt ov q = none) (noTrans : ∀ q, f.transition q = none) :
    ∃ codes w, walk f ov rej p gs a = .failed codes w ∧ ∀ r, w r = true := by
  induction gs generalizing p a with
  | nil => exact ⟨a.codes, a.written, by simp [walk, failed], allW⟩
  | cons g gs ih =>
    have tailLater : ∀ c o, Gate.stage c o ∈ gs → c = false :=
      fun c o mem => later c o (List.mem_cons_of_mem _ mem)
    have tailNoCheck : Gate.check ∉ gs := fun mem => noCheck (List.mem_cons_of_mem _ mem)
    cases g with
    | stage c o =>
      have hc : c = false := later c o List.mem_cons_self
      subst hc
      have hfail : (a.stage f p false o).failed = true := by
        simp only [Acc.failed, decide_eq_true_eq] at failed ⊢
        obtain ⟨r, hr⟩ := failed
        refine ⟨r, ?_⟩; simp only [Acc.stage]; split <;> simp_all
      exact ih (by simpa [Acc.synced, Acc.stage] using sync) hfail
        (fun r => by simp [Acc.stage, allW r]) tailLater tailNoCheck
    | transition out =>
      simp only [walk, noPanic p, sync, ite_true, noTrans p]
      exact ih (by simp [Acc.synced]) (by simpa [Acc.failed] using failed)
        (fun r => by simp [allW r]) tailLater tailNoCheck
    | check => exact absurd List.mem_cons_self noCheck

private theorem walk_direct_transition_sets_written {p : ℕ} {gs : List Gate} {a : Acc n}
    (sync : a.synced = true) (failed : a.failed = true)
    (later : ∀ c o, Gate.stage c o ∈ gs → c = false) (noCheck : Gate.check ∉ gs)
    (hasDirect : Gate.transition true ∈ gs)
    (noPanic : ∀ q, f.panicAt ov q = none) (noTrans : ∀ q, f.transition q = none) :
    ∃ codes w, walk f ov rej p gs a = .failed codes w ∧ ∀ r, w r = true := by
  induction gs generalizing p a with
  | nil => cases hasDirect
  | cons g gs ih =>
    have tailLater : ∀ c o, Gate.stage c o ∈ gs → c = false :=
      fun c o mem => later c o (List.mem_cons_of_mem _ mem)
    have tailNoCheck : Gate.check ∉ gs := fun mem => noCheck (List.mem_cons_of_mem _ mem)
    cases g with
    | stage c o =>
      have hc : c = false := later c o List.mem_cons_self
      subst hc
      have hmem : Gate.transition true ∈ gs := by
        rcases List.mem_cons.mp hasDirect with h | h
        · cases h
        · exact h
      have hfail : (a.stage f p false o).failed = true := by
        simp only [Acc.failed, decide_eq_true_eq] at failed ⊢
        obtain ⟨r, hr⟩ := failed
        refine ⟨r, ?_⟩; simp only [Acc.stage]; split <;> simp_all
      exact ih (by simpa [Acc.synced, Acc.stage] using sync) hfail tailLater tailNoCheck hmem
    | transition out =>
      simp only [walk, noPanic p, sync, ite_true, noTrans p]
      cases out with
      | true =>
        exact walk_failed_written_all (by simp [Acc.synced]) (by simpa [Acc.failed] using failed)
          (fun _ => by simp) tailLater tailNoCheck noPanic noTrans
      | false =>
        have hmem : Gate.transition true ∈ gs := by
          rcases List.mem_cons.mp hasDirect with h | h
          · cases h
          · exact h
        exact ih (by simp [Acc.synced]) (by simpa [Acc.failed] using failed) tailLater tailNoCheck hmem
    | check => exact absurd List.mem_cons_self noCheck

/-- Direct-to-destination final transition (`run_transition_into`,
`same_type.rs:605-617, 693-726`, `real.rs:367-382, 663-692`): when the concrete
non-C2R route executes its final transition directly into `dst`
(`j.directFinal = true`, `transitions > 0`) and that transition succeeds, `dst`
is written on every rank even when stage 0 recorded a deferred local error,
while still reporting `.failed`. -/
theorem directFinalTransition_writes_dst_after_stage_fault (j : Job n α)
    (hdirect : j.directFinal = true)
    (notC2r : ∀ acc, j.kind ≠ .complexToReal acc)
    (more : 0 < j.transitions)
    (noPanic : ∀ q, j.faults.panicAt j.run.overlap q = none)
    (noTrans : ∀ q, j.faults.transition q = none)
    {r0 : Fin n} {e : ℕ} (fault : j.faults.stage r0 0 = some e) :
    ∃ codes w, j.halt = .failed codes w ∧ ∀ r, w r = true := by
  obtain ⟨t, ht⟩ := Nat.exists_eq_add_of_lt more
  have hsync : (Acc.start.stage j.faults 0 true false).synced = true := by
    simp [Acc.synced, Acc.stage, Acc.start]
  have hfail : (Acc.start.stage j.faults 0 true false).failed = true := by
    simp only [Acc.failed, decide_eq_true_eq]
    exact ⟨r0, by simp [Acc.stage, Acc.start, fault]⟩
  unfold Job.halt Job.route Model.route
  rw [ht, Nat.zero_add, hdirect]
  cases hk : j.kind with
  | complexToReal acc => exact absurd hk (notC2r acc)
  | sameType | realToComplex =>
    simp only [walk]
    refine walk_direct_transition_sets_written hsync hfail ?_ ?_ ?_ noPanic noTrans
    · intro c o mem
      simp only [List.mem_append, List.mem_flatten, List.mem_replicate, List.mem_cons,
        List.not_mem_nil, or_false, reduceCtorEq, Gate.stage.injEq, false_or] at mem
      rcases mem with ⟨l, ⟨-, rfl⟩, mem⟩ | h | h
      · simp at mem; exact mem.1
      · exact h.1
      · exact h.1
    · intro mem
      simp only [List.mem_append, List.mem_flatten, List.mem_replicate, List.mem_cons,
        List.not_mem_nil, or_false, reduceCtorEq] at mem
      rcases mem with ⟨l, ⟨-, rfl⟩, mem⟩
      simp at mem
    · simp

/-- When a direct-to-destination final transition (`j.directFinal = true`) fails
before writing `dst` (e.g. descriptor, preflight, or P2P request-reservation
failure), `written` remains `false` on every rank. -/
theorem directFinalTransition_failure_preserves_written (j : Job n α)
    (hdirect : j.directFinal = true)
    (notC2r : ∀ acc, j.kind ≠ .complexToReal acc)
    (one : j.transitions = 1) {codes : Fin n → ℕ}
    (calm : j.faults.panicAt j.run.overlap 1 = none)
    (bad : j.faults.transition 1 = some codes) :
    j.halt = .failed codes (fun _ => false) := by
  unfold Job.halt Job.route Model.route
  rw [one, hdirect]
  cases hk : j.kind with
  | complexToReal acc => exact absurd hk (notC2r acc)
  | sameType | realToComplex =>
    simp [walk, Acc.synced, Acc.stage, Acc.start, calm, bad]

end Walk

/-! ## The transaction refines `RunContract` -/

section Contract
variable {run : Run} {sk : Bool} {x y : Member α} {ws next : Workspace}

theorem resource_none {s : Option Error} (h : resourceError run sk x ws s = none) :
    s = none ∧ (run.inPlace = true → sk = true ∧ x.carrier = .active run.dir) ∧
      (run.overlap = true → run.inPlace = false) ∧ (run.inPlace = false → ws.inPlaceOnly = false) := by
  unfold resourceError at h
  split_ifs at h with h1 h0 h2 h3 h4 h5 h6 <;> try (exfalso; simp_all; done)
  refine ⟨by simpa using h5, fun ip => ?_, fun ov => ?_, fun op => ?_⟩
  · simp only [ip, Bool.true_and, Bool.not_eq_eq_eq_not, Bool.not_true] at h1 h4
    exact ⟨by simpa using h1, by simpa using h4⟩
  · simp only [overlapUnsupported, ov, Bool.true_and, Bool.or_eq_true] at h2
    simpa using (not_or.mp h2).1
  · simpa [op] using h6

theorem resource_unready {s : Option Error} (static : (run.inPlace && !sk) = false) :
    resourceError run sk x ws s false = some .otherPreflight := by
  unfold resourceError
  split_ifs <;> simp_all

theorem resource_static {s : Option Error} (h : resourceError run sk x ws s = none) :
    (run.inPlace && !sk) = false := by
  unfold resourceError at h
  split_ifs at h with h1 <;> simp_all

theorem resource_some (e : Error) : resourceError run sk x ws (some e) ≠ none := by
  unfold resourceError
  split_ifs <;> simp_all

end Contract

/-- `RunContract` on every rank with one shared outcome, and the diagnostic
agreement of `AgreedFailure` for both agreed failures. -/
def Contract [NeZero n] (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws) :
    Reply n α → Prop
  | .rejected errors => ∀ r, RunContract j.run j.kind (j.expected r) (.preflightErr (errors r))
      (x r) (x r) (ws r).abs (ws r).abs
  | .unwound o => RunContract j.run j.kind (j.expected o) .ipPanic (x o)
      { x o with carrier := .poisoned } (ws o).abs (ws o).abs
  | .done out failure y next => out ≠ .ipPanic ∧
      (∀ r, RunContract j.run j.kind (j.expected r) out (x r) (y r) (ws r).abs (next r).abs) ∧
      (out = .ipExecErr ∨ out = .oopOverlapPanic → AgreedFailure j.run j.kind j.expected out
        failure x y (fun r => (ws r).abs) fun r => (next r).abs)

theorem pre_usable (j : Job n α) (x : Fin n → Member α) {ws : Fin n → Ws} {r : Fin n}
    (usable : (ws r).poisoned = false) :
    j.pre x ws r = resourceError j.run (j.kind == .sameType) (x r) (ws r).abs (j.structural r) := by
  unfold Job.pre; split <;> simp_all

/-- A passed preflight leaves no structural error, so the specification's `err` is
`none` on every rank. -/
theorem pre_passed (j : Job n α) {x : Fin n → Member α} {ws : Fin n → Ws} {r : Fin n}
    (ok : j.pre x ws r = none) :
    resourceError j.run (j.kind == .sameType) (x r) (ws r).abs = none ∧
      (j.run.inPlace = false → (ws r).poisoned = false) ∧ j.structural r = none := by
  unfold Job.pre at ok
  split at ok
  · cases ok
  · rename_i h
    have s := (resource_none h).1
    rw [s] at h
    refine ⟨h, fun op => ?_, s⟩
    simpa [op] using ok

theorem invoke_contract [NeZero n] (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (structural : ∀ r, j.structural r = none ∨ j.structural r = some .otherPreflight)
    (usable : ∀ r, (ws r).poisoned = false) : Contract j x ws (j.invoke x ws) := by
  have st (r : Fin n) := Ws.abs_usable (usable r)
  unfold Job.invoke
  split_ifs with unready ok
  · exact fun r => ⟨st r, .inr (resource_unready unready.1), rfl⟩
  · have err (r : Fin n) := (pre_passed j (ok r)).1
    have facts (r : Fin n) := resource_none (err r)
    generalize hp : j.ipPanic = po
    cases po with
    | some o =>
      have ip : j.run.inPlace = true := by
        cases h : j.run.inPlace
        · simp [Job.ipPanic, h] at hp
        · rfl
      exact ⟨st o, err o, rfl, rfl, rfl, rfl, ip, rfl⟩
    | none =>
      generalize hh : j.halt = h
      cases h with
      | success =>
        refine ⟨by simp, fun r => ⟨st r, err r, rfl, rfl, rfl, rfl, fun hk => ?_, rfl, st r⟩,
          by simp⟩
        have rej := walk_success hh (check_mem_route j ⟨false, hk⟩)
        simp [hk] at rej
      | invalidSpectrum =>
        have rej : decide (j.kind = .complexToReal false) = true := walk_invalid hh
        refine ⟨by simp, fun r => ⟨st r, err r, rfl, rfl, rfl, rfl, by simpa using rej, rfl, st r⟩,
          by simp⟩
      | failed codes written | desync written =>
        have each (r : Fin n) : RunContract j.run j.kind (j.expected r) j.failedOutcome (x r)
            (failedMember j.run (x r) (j.faults.leftover r) (written r)) (ws r).abs (ws r).abs := by
          unfold Job.failedOutcome
          cases ip : j.run.inPlace
          · exact ⟨st r, err r, rfl, rfl, rfl, rfl, ip, by simp [failedMember, ip], st r⟩
          · exact ⟨st r, err r, rfl, rfl, rfl, rfl, ip, by simp [failedMember, ip], st r⟩
        refine ⟨by unfold Job.failedOutcome; split <;> simp, each, fun agreed => ⟨each, ?_⟩⟩
        unfold Job.failedOutcome at agreed ⊢
        cases ip : j.run.inPlace <;> simp [ip] at agreed ⊢
      | overlapPanic o site written =>
        have ov : j.run.overlap = true := walk_panic hh
        have op : j.run.inPlace = false := (facts o).2.2.1 ov
        have each (r : Fin n) : RunContract j.run j.kind (j.expected r) .oopOverlapPanic (x r)
            (failedMember j.run (x r) (j.faults.leftover r) (written r)) (ws r).abs
            ((ws r).poison site).abs := by
          refine ⟨st r, err r, rfl, rfl, by cases site <;> rfl, ?_, op, ov,
            by simp [failedMember, op], by simp [Ws.abs, Ws.poison_poisoned]⟩
          cases site
          · simpa [Ws.poison, Ws.abs] using ((facts r).2.2.2 op).symm
          · rfl
        refine ⟨by simp, each, fun _ => ⟨each, ⟨o, by simp⟩, fun r => ?_⟩⟩
        by_cases h : r = o <;> simp [h]
  · intro r
    refine ⟨st r, ?_, rfl⟩
    simp only [pre_usable j x (usable r)]
    rcases structural r with hs | hs <;> rw [hs]
    · cases hr : resourceError j.run (j.kind == .sameType) (x r) (ws r).abs none with
      | none => exact .inr (resource_unready (resource_static hr))
      | some e => exact .inl rfl
    · cases hr : resourceError j.run (j.kind == .sameType) (x r) (ws r).abs (some .otherPreflight) with
      | none => exact (resource_some _ hr).elim
      | some e => exact resource_structural_subsumed hr

/-- Reusing an `unusable` workspace in place is a caller obligation: the in-place
preflight (`same_type.rs:747-775`) never reads either intermediate. -/
def Obliged (j : Job n α) (ws : Fin n → Ws) : Prop :=
  j.run.inPlace = true → ∀ r, (ws r).poisoned = false

theorem passed_usable {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (ok : ∀ r, j.pre x ws r = none) (obliged : Obliged j ws) (r : Fin n) : (ws r).poisoned = false := by
  cases ip : j.run.inPlace
  · exact (pre_passed j (ok r)).2.1 ip
  · exact obliged ip r

theorem invoke_passed {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (h : ∀ errors, j.invoke x ws ≠ .rejected errors) : ∀ r, j.pre x ws r = none := by
  intro r
  by_contra bad
  unfold Job.invoke at h
  split_ifs at h with unready all
  · exact h _ rfl
  · exact bad (all r)
  · exact h _ rfl

/-- Any call that passes its agreed preflight meets the contract. -/
theorem passed_contract [NeZero n] {j : Job n α} {x : Fin n → Member α} {ws : Fin n → Ws}
    (h : ∀ errors, j.invoke x ws ≠ .rejected errors) (obliged : Obliged j ws) :
    Contract j x ws (j.invoke x ws) := by
  have ok := invoke_passed h
  exact invoke_contract j x ws (fun r => .inl (pre_passed j (ok r)).2.2) (passed_usable ok obliged)

/-- Out of place, a poisoned intermediate (either one) is rejected before any
payload moves, and a rejected call changes nothing. -/
theorem invoke_rejects_poisoned (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (op : j.run.inPlace = false) {r : Fin n} (poisoned : (ws r).poisoned = true) :
    ∃ errors, j.invoke x ws = .rejected errors := by
  have bad : j.pre x ws r ≠ none := by
    unfold Job.pre; split <;> simp [op, poisoned]
  unfold Job.invoke
  split_ifs with unready all
  · exact ⟨_, rfl⟩
  · exact absurd (all r) bad
  · exact ⟨_, rfl⟩

/-- A descriptor mismatch rejects the run on every rank with `otherPreflight`,
whatever the members, workspaces and structural checks. -/
theorem invoke_descriptor_mismatch (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (static : j.static = false) (bad : j.descriptorAgreed = false) :
    j.invoke x ws = .rejected fun _ => .otherPreflight := by
  unfold Job.invoke
  simp [static, bad]

/-- The specification accepts that rejection ahead of every resource error. -/
theorem invoke_descriptor_mismatch_contract (j : Job n α) (x : Fin n → Member α)
    (ws : Fin n → Ws) (static : j.static = false) (bad : j.descriptorAgreed = false)
    (usable : ∀ r, (ws r).poisoned = false) :
    ∃ errors, j.invoke x ws = .rejected errors ∧ ∀ r, errors r = .otherPreflight ∧
      RunContract j.run j.kind (j.expected r) (.preflightErr (errors r)) (x r) (x r) (ws r).abs
        (ws r).abs :=
  ⟨_, invoke_descriptor_mismatch j x ws static bad, fun r =>
    ⟨rfl, Ws.abs_usable (usable r), .inr (resource_unready static), rfl⟩⟩

/-- With matching descriptors, a rejected run reports each rank's own preflight
error, not `otherPreflight`. -/
theorem invoke_agreed_rejection (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (agreed : j.descriptorAgreed = true) (bad : ¬ ∀ r, j.pre x ws r = none) :
    j.invoke x ws = .rejected fun r => (j.pre x ws r).getD .otherPreflight := by
  unfold Job.invoke
  simp [agreed, bad]

theorem invoke_checkedStandaloneRun [NeZero n] (j : Job n α) (x : Fin n → Member α)
    (ws : Fin n → Ws)
    (structural : ∀ r, j.structural r = none ∨ j.structural r = some .otherPreflight)
    (usable : ∀ r, (ws r).poisoned = false) :
    CheckedStandaloneRun j.run j.kind j.expected j.structural
      j.descriptorAgreed (j.invoke x ws).toStandalone x
      ((j.invoke x ws).postStates x ws).1 (fun r => (ws r).abs)
      ((j.invoke x ws).postStates x ws).2 := by
  have usableWorkspace (r : Fin n) : (ws r).abs.state = .usable := Ws.abs_usable (usable r)
  have hContract := invoke_contract j x ws structural usable
  cases hrun : j.invoke x ws with
  | rejected errors =>
    refine ⟨usableWorkspace, structural, ?_⟩
    cases hstatic : j.static with
    | false =>
      have hstaticBool : (j.run.inPlace && !(j.kind == .sameType)) = false := by
        simpa [Job.static] using hstatic
      cases hagreed : j.descriptorAgreed with
      | true =>
        have hbad : ¬ ∀ r, j.pre x ws r = none := by
          intro hpass
          cases hp : j.ipPanic with
          | some o => simp [Job.invoke, hstatic, hagreed, hpass, hp] at hrun
          | none =>
            cases hh : j.halt <;>
              simp [Job.invoke, Job.publish, hstatic, hagreed, hpass, hp, hh] at hrun
        have hReply := invoke_agreed_rejection j x ws hagreed hbad
        have hEq : errors = fun r => (j.pre x ws r).getD .otherPreflight := by
          have hReplyEq := hrun.symm.trans hReply
          injection hReplyEq with hEq
        have hnot : ¬ ∀ r, resourceError j.run (j.kind == .sameType) (x r) (ws r).abs
            (j.structural r) true = none := by
          intro hnone
          apply hbad
          intro r
          rw [pre_usable j x (usable r)]
          exact hnone r
        have hErrors : standalonePreflightErrors j.run j.kind x
            (fun r => (ws r).abs) j.structural true = some errors := by
          dsimp [standalonePreflightErrors]
          by_cases hall : ∀ r, resourceError j.run (j.kind == .sameType) (x r) (ws r).abs
              (j.structural r) true = none
          · exact (hnot hall).elim
          · simp [hall]
            funext r
            rw [hEq]
            change (resourceError j.run (j.kind == .sameType) (x r) (ws r).abs
              (j.structural r) true).getD .otherPreflight = (j.pre x ws r).getD .otherPreflight
            rw [pre_usable j x (usable r)]
        simp [Reply.toStandalone, Reply.postStates,
          PencilSpec.Spec.Transpose.PreflightFailurePreservesState, hErrors]
      | false =>
        have hReply := invoke_descriptor_mismatch j x ws hstatic hagreed
        have hEq : errors = fun _ => Error.otherPreflight := by
          have hReplyEq := hrun.symm.trans hReply
          injection hReplyEq with hEq
        subst errors
        have hErrors : standalonePreflightErrors j.run j.kind x
            (fun r => (ws r).abs) j.structural false =
              some (fun _ => Error.otherPreflight) := by
          simp [standalonePreflightErrors, resourceError, hstaticBool]
        simp [Reply.toStandalone, Reply.postStates,
          PencilSpec.Spec.Transpose.PreflightFailurePreservesState, hErrors]
    | true =>
      have hstaticBool : (j.run.inPlace && !(j.kind == .sameType)) = true := by
        simpa [Job.static] using hstatic
      have hReply : j.invoke x ws = .rejected (fun _ => Error.unsupported) := by
        simp [Job.invoke, Job.pre, resourceError, hstatic, hstaticBool]
      have hEq : errors = fun _ => Error.unsupported := by
        have hReplyEq := hrun.symm.trans hReply
        injection hReplyEq with hEq
      subst errors
      have hErrors : standalonePreflightErrors j.run j.kind x
          (fun r => (ws r).abs) j.structural j.descriptorAgreed =
            some (fun _ => Error.unsupported) := by
        simp [standalonePreflightErrors, resourceError, hstaticBool]
      simp [Reply.toStandalone, Reply.postStates,
        PencilSpec.Spec.Transpose.PreflightFailurePreservesState, hErrors]
  | unwound origin =>
    have hNoRejected : ∀ errors, j.invoke x ws ≠ Reply.rejected errors := by
      intro errors hreject
      rw [hrun] at hreject
      cases hreject
    have hpass := invoke_passed hNoRejected
    have hstaticBool : (j.run.inPlace && !(j.kind == .sameType)) = false :=
      resource_static (pre_passed j (hpass 0)).1
    have hstatic : j.static = false := by simpa [Job.static] using hstaticBool
    have hagreed : j.descriptorAgreed = true := by
      cases h : j.descriptorAgreed
      · have hreject := invoke_descriptor_mismatch j x ws hstatic h
        rw [hrun] at hreject
        cases hreject
      · rfl
    have hErrors : standalonePreflightErrors j.run j.kind x
        (fun r => (ws r).abs) j.structural j.descriptorAgreed = none := by
      have hnone : ∀ r, resourceError j.run (j.kind == .sameType) (x r) (ws r).abs
          (j.structural r) true = none := by
        intro r
        have hp := pre_passed j (hpass r)
        simpa [hp.2.2] using hp.1
      simp [standalonePreflightErrors, hagreed, hnone]
    have hRunContract : RunContract j.run j.kind (j.expected origin) .ipPanic
        (x origin) { x origin with carrier := .poisoned } (ws origin).abs (ws origin).abs := by
      simpa [Contract, hrun] using hContract
    refine ⟨usableWorkspace, structural, ?_⟩
    simpa [CheckedStandaloneRun, Reply.toStandalone, Reply.postStates,
      PencilSpec.Spec.Transpose.PreflightFailurePreservesState, hrun, hErrors] using hRunContract
  | done out failure y next =>
    have hNoRejected : ∀ errors, j.invoke x ws ≠ Reply.rejected errors := by
      intro errors hreject
      rw [hrun] at hreject
      cases hreject
    have hpass := invoke_passed hNoRejected
    have hstaticBool : (j.run.inPlace && !(j.kind == .sameType)) = false :=
      resource_static (pre_passed j (hpass 0)).1
    have hstatic : j.static = false := by simpa [Job.static] using hstaticBool
    have hagreed : j.descriptorAgreed = true := by
      cases h : j.descriptorAgreed
      · have hreject := invoke_descriptor_mismatch j x ws hstatic h
        rw [hrun] at hreject
        cases hreject
      · rfl
    have hErrors : standalonePreflightErrors j.run j.kind x
        (fun r => (ws r).abs) j.structural j.descriptorAgreed = none := by
      have hnone : ∀ r, resourceError j.run (j.kind == .sameType) (x r) (ws r).abs
          (j.structural r) true = none := by
        intro r
        have hp := pre_passed j (hpass r)
        simpa [hp.2.2] using hp.1
      simp [standalonePreflightErrors, hagreed, hnone]
    have hContractDone := by simpa [Contract, hrun] using hContract
    have hDoneContract : out ≠ .ipPanic ∧
        (∀ r, RunContract j.run j.kind (j.expected r) out (x r) (y r) (ws r).abs (next r).abs) :=
      ⟨hContractDone.1, hContractDone.2.1⟩
    have hPanicNone : j.ipPanic = none := by
      cases hp : j.ipPanic with
      | none => rfl
      | some o => simp [Job.invoke, hstatic, hagreed, hpass, hp] at hrun
    have hPublish : j.publish x ws j.halt = .done out failure y next := by
      simpa [Job.invoke, hstatic, hagreed, hpass, hPanicNone] using hrun
    have hNotPreflight : ∀ e, out ≠ .preflightErr e := by
      intro e he
      cases hhalt : j.halt <;> cases hip : j.run.inPlace <;>
        simp_all [Job.publish, Job.failedOutcome]
    have hComplete : (∀ e, out ≠ .preflightErr e) ∧ out ≠ .ipPanic ∧
        ∀ r, RunContract j.run j.kind (j.expected r) out (x r) (y r) (ws r).abs (next r).abs :=
      ⟨hNotPreflight, hDoneContract.1, hDoneContract.2⟩
    refine ⟨usableWorkspace, structural, ?_⟩
    simp [Reply.toStandalone, Reply.postStates, hErrors, hComplete]

theorem invoke_withEntry_checkedStandaloneCall [NeZero n] (j : Job n α)
    (calls : Fin n → RankCall) (x : Fin n → Member α) (ws : Fin n → Ws)
    (single : (calls 0).collection = false)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64)
    (wellFormed : ∀ r, (calls r).WellFormed)
    (structural : ∀ r, j.structural r = none ∨ j.structural r = some .otherPreflight)
    (usable : ∀ r, (ws r).poisoned = false) :
    let job := Job.withEntry j calls
    let reply := job.invoke x ws
    let states := reply.postStates x ws
    CheckedStandaloneCall standaloneWireEncode (fun r => (calls r).standaloneHeader)
      (specDescriptor calls) job.run job.kind job.expected job.structural reply.toStandalone x states.1
      (fun r => (ws r).abs) states.2 ∧
      (standaloneEntryAt calls = none →
        ∀ r, (calls r).run j.run.plan = job.run) := by
  let job := Job.withEntry j calls
  let reply := job.invoke x ws
  let states := reply.postStates x ws
  have entryBridge := standaloneEntryAt_eq_standaloneEntryError calls single bounded
  have descriptorAgreedEq : job.descriptorAgreed =
      decide (standaloneEntryError (fun r => (calls r).standaloneHeader)
        (specDescriptor calls) = none) := by
    simp [job, Job.withEntry, entryBridge]
  have hdir : job.run.dir = (calls 0).dir := by rfl
  have hip : job.run.inPlace = (calls 0).inPlace := by rfl
  have hov : job.run.overlap = (calls 0).overlap := by rfl
  have headerRun : StandaloneHeaderConsistent standaloneWireEncode
      (calls 0).standaloneHeader job.run := by
    refine ⟨?_, ⟨(calls 0).timing, ?_⟩⟩
    · simp [RankCall.standaloneHeader, RankCall.header, single]
    · have hword : (calls 0).standaloneHeader.operation =
          standaloneWireEncode (calls 0).dir (calls 0).inPlace (calls 0).timing
            (calls 0).overlap := by
        simp [RankCall.standaloneHeader, RankCall.opWord, standaloneWireEncode,
          opcode, single]
      have hword' := hword
      rw [← hdir, ← hip, ← hov] at hword'
      exact hword'
  have runChecked := invoke_checkedStandaloneRun job x ws structural usable
  have callChecked : CheckedStandaloneCall standaloneWireEncode
      (fun r => (calls r).standaloneHeader) (specDescriptor calls) job.run job.kind job.expected
      job.structural reply.toStandalone x states.1 (fun r => (ws r).abs) states.2 := by
    refine ⟨standaloneWireEncode_injective, ?_, ?_⟩
    · intro _
      exact headerRun
    · have runChecked' : CheckedStandaloneRun job.run job.kind job.expected job.structural
          (decide (standaloneEntryError (fun r => (calls r).standaloneHeader)
            (specDescriptor calls) = none)) reply.toStandalone x states.1
          (fun r => (ws r).abs) states.2 := by
        simpa only [reply, states, descriptorAgreedEq] using runChecked
      simpa only [reply, states] using runChecked'
  refine ⟨?_, ?_⟩
  · simpa [job, reply, states] using callChecked
  · intro entered r
    have runAgreement := standaloneEntryAt_fixes_run calls j.run.plan single bounded wellFormed entered r
    calc
      (calls r).run j.run.plan = (calls 0).run j.run.plan := runAgreement
      _ = job.run := rfl

/-- Direct bridge from `fusedDescriptorAndPreflight` over the actual
`RankCall.desc.words` to `(Job.withEntry j calls).invoke`, proving
`validateAgreed` from `planWords` + descriptor agreement and showing exact
equivalence of preflight acceptance and per-rank rejection outcomes. -/
theorem fusedDescriptorAndPreflight_eq_withEntry_invoke [NeZero n]
    (j : Job n α) (calls : Fin n → RankCall) (x : Fin n → Member α) (ws : Fin n → Ws)
    (single : (calls 0).collection = false)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64)
    (wellFormed : ∀ r, (calls r).WellFormed)
    (plan : Agreed fun r => (calls r).planWords)
    (hnonempty : 0 < (calls 0).desc.words.length)
    (hwordBound : ∀ q (i : Fin (calls 0).desc.words.length),
      (calls q).desc.words[i.val]'(by
        have hEq : (calls q).desc.words.length = (calls 0).desc.words.length :=
          congrArg StandaloneHeader.descriptorLen
            (standalonePlanWords_agree_headers calls bounded plan q)
        rw [hEq]; exact i.isLt) < 2 ^ 64)
    (hstatic : (Job.withEntry j calls).static = false) :
    let j' := Job.withEntry j calls
    let word : Fin n → Fin (calls 0).desc.words.length → ℕ := fun q i =>
      (calls q).desc.words[i.val]'(by
        have hEq : (calls q).desc.words.length = (calls 0).desc.words.length :=
          congrArg StandaloneHeader.descriptorLen
            (standalonePlanWords_agree_headers calls bounded plan q)
        rw [hEq]; exact i.isLt)
    let out := fusedDescriptorAndPreflight hnonempty word
      (fun q => (calls q).validateErr) (fun q => j'.pre x ws q)
    (∀ r, out r = none ↔ ∀ errs, j'.invoke x ws ≠ .rejected errs) ∧
    (∀ r e, out r = some e ↔ ∃ errs, j'.invoke x ws = .rejected errs ∧ errs r = e) := by
  intro j' word out
  have hlen : ∀ q, (calls q).desc.words.length = (calls 0).desc.words.length := fun q =>
    congrArg StandaloneHeader.descriptorLen
      (standalonePlanWords_agree_headers calls bounded plan q)
  have hwordEq_iff : (∀ q, word q = word 0) ↔ DescriptorAgrees calls := by
    constructor
    · intro h q
      apply List.ext_getElem (hlen q)
      intro i hi1 hi2
      exact congrFun (h q) ⟨i, hi2⟩
    · intro h q
      funext i
      have hq := h q
      simp [word, hq]
  have hvalAgreed : (∀ q, word q = word 0) →
      ∀ q, (calls q).validateErr = (calls 0).validateErr := by
    intro hw q
    have hdesc : DescriptorAgrees calls := hwordEq_iff.mp hw
    have hentered : standaloneEntryAt calls = none := by
      simp [standaloneEntryAt, single, plan, hdesc]
    have hrun := standaloneEntryAt_fixes_run calls j.run.plan single bounded wellFormed hentered q
    have hip : (calls q).inPlace = (calls 0).inPlace := congrArg Run.inPlace hrun
    have hov : (calls q).overlap = (calls 0).overlap := congrArg Run.overlap hrun
    have hmeth : (calls q).desc.method = (calls 0).desc.method := congrArg Run.method hrun
    simp [RankCall.validateErr, hip, hov, hmeth]
  have hspec (r : Fin n) : out r =
      if ¬ ∀ q, word q = word 0 then some .otherPreflight
      else match (calls r).validateErr with
        | some e => some e
        | none =>
          if ∀ q, j'.pre x ws q = none then none
          else some ((j'.pre x ws r).getD .otherPreflight) :=
    fusedDescriptorAndPreflight_spec hnonempty word hwordBound
      (fun q => (calls q).validateErr) hvalAgreed (fun q => j'.pre x ws q) r
  have hnotRej (hagr : j'.descriptorAgreed = true) (hpre : ∀ q, j'.pre x ws q = none) :
      ∀ errs, j'.invoke x ws ≠ .rejected errs := by
    intro errs
    unfold Job.invoke
    simp only [hagr, hpre, Bool.true_eq_false, and_false, ↓reduceIte]
    cases j'.ipPanic with
    | some o => simp
    | none =>
      generalize j'.halt = h
      cases h <;> simp [Job.publish]
  by_cases hdesc : DescriptorAgrees calls
  · have hw : ∀ q, word q = word 0 := hwordEq_iff.mpr hdesc
    have hentered : standaloneEntryAt calls = none := by
      simp [standaloneEntryAt, single, plan, hdesc]
    have hagr : j'.descriptorAgreed = true := by simp [j', Job.withEntry, hentered]
    cases hov : overlapUnsupported (calls 0).inPlace (calls 0).overlap (calls 0).desc.method with
    | true =>
      have hout (r : Fin n) : out r = some .unsupported := by
        rw [hspec r, ite_eq_right (not_not.mpr hw), hvalAgreed hw r]
        simp [RankCall.validateErr, hov]
      have hpreUnsup (q : Fin n) : j'.pre x ws q = some .unsupported := by
        have hst : (j'.run.inPlace && !(j'.kind == .sameType)) = false := hstatic
        have hov' : overlapUnsupported j'.run.inPlace j'.run.overlap j'.run.method = true := hov
        unfold Job.pre resourceError
        simp [hst, hov']
      have hinv : j'.invoke x ws = .rejected (fun _ => .unsupported) := by
        unfold Job.invoke
        simp [hagr, hpreUnsup]
      refine ⟨fun r => ?_, fun r e => ?_⟩
      · simp [hout r, hinv]
      · simp [hout r, hinv]
    | false =>
      have hvalNone (r : Fin n) : (calls r).validateErr = none := by
        rw [hvalAgreed hw r]
        simp [RankCall.validateErr, hov]
      by_cases hpre : ∀ q, j'.pre x ws q = none
      · have hout (r : Fin n) : out r = none := by
          rw [hspec r, ite_eq_right (not_not.mpr hw), hvalNone r, ite_eq_left hpre]
        refine ⟨fun r => ?_, fun r e => ?_⟩
        · simp [hout r, hnotRej hagr hpre]
        · simp [hout r, hnotRej hagr hpre]
      · have hout (r : Fin n) : out r = some ((j'.pre x ws r).getD .otherPreflight) := by
          rw [hspec r, ite_eq_right (not_not.mpr hw), hvalNone r, ite_eq_right hpre]
        have hinv : j'.invoke x ws = .rejected (fun q => (j'.pre x ws q).getD .otherPreflight) := by
          unfold Job.invoke
          simp [hagr, hpre]
        refine ⟨fun r => ?_, fun r e => ?_⟩
        · simp [hout r, hinv]
        · simp [hout r, hinv, eq_comm]
  · have hnw : ¬ ∀ q, word q = word 0 := fun h => hdesc (hwordEq_iff.mp h)
    have hbad : standaloneEntryAt calls = some .otherPreflight := by
      simp [standaloneEntryAt, single, plan, hdesc]
    have hagr : j'.descriptorAgreed = false := by simp [j', Job.withEntry, hbad]
    have hst : j'.static = false := hstatic
    have hout (r : Fin n) : out r = some .otherPreflight := by
      rw [hspec r, ite_eq_left hnw]
    have hinv : j'.invoke x ws = .rejected (fun _ => .otherPreflight) := by
      unfold Job.invoke
      simp [hst, hagr]
    refine ⟨fun r => ?_, fun r e => ?_⟩
    · simp [hout r, hinv]
    · simp [hout r, hinv]

/-! ## The standalone call sequence -/

/-- A busy call has passed its agreed preflight, so its reply is fixed. -/
inductive Runner (n : ℕ) (α : Type) where
  | idle (x : Fin n → Member α) (ws : Fin n → Ws)
  | busy (x : Fin n → Member α) (ws : Fin n → Ws) (job : Job n α) (left : ℕ)
  | unwound (x : Fin n → Member α) (job : Job n α) (origin : Fin n)

/-- A busy call walks one milestone per route gate before it returns. -/
inductive RunMove : Runner n α → Runner n α → Prop where
  | reject {x ws} {j : Job n α} {errors} (h : j.invoke x ws = .rejected errors) :
      RunMove (.idle x ws) (.idle x ws)
  | start {x ws} {j : Job n α} {out failure y next} (obliged : Obliged j ws)
      (h : j.invoke x ws = .done out failure y next) :
      RunMove (.idle x ws) (.busy x ws j j.route.length)
  | unwind {x ws} {j : Job n α} {o} (obliged : Obliged j ws) (h : j.invoke x ws = .unwound o) :
      RunMove (.idle x ws) (.unwound x j o)
  | advance {x ws} {j : Job n α} {l} : RunMove (.busy x ws j (l + 1)) (.busy x ws j l)
  | finish {x ws} {j : Job n α} {out failure y next} (obliged : Obliged j ws)
      (h : j.invoke x ws = .done out failure y next) : RunMove (.busy x ws j 0) (.idle y next)

def runner : System (Runner n α) where
  init s := ∃ x ws, s = .idle x ws ∧ ∀ r, (x r).carrier = .active .forward ∧ (ws r).poisoned = false
  next := RunMove

/-- The carrier state a caller may rely on: the snapshot of an in-flight call.
Only the panicking rank's unwind publishes `poisoned` early. -/
def inFlightCarrier : Runner n α → Fin n → CarrierState
  | .idle x _, r | .busy x _ _ _, r => (x r).carrier
  | .unwound x _ o, r => if r = o then .poisoned else (x r).carrier

/-- Rust's `carrier.state`, `Poisoned` from the poison transaction to the commit. -/
def physicalCarrier : Runner n α → Fin n → CarrierState
  | .idle x _, r => (x r).carrier
  | .busy x _ j _, r | .unwound x j _, r => if j.run.inPlace then .poisoned else (x r).carrier

/-! ## The collection -/

structure CBatch (n m : ℕ) (α : Type) where
  member : Fin n → Fin m → Member α
  work : Fin n → Ws

namespace CBatch

def abs (b : CBatch n m α) : Batch n m α := ⟨b.member, fun r => (b.work r).abs⟩

def column (b : CBatch n m α) (i : Fin m) (r : Fin n) : Member α := b.member r i

def update (b : CBatch n m α) (k : Fin m) (y : Fin n → Member α) (next : Fin n → Ws) :
    CBatch n m α :=
  ⟨fun r i => if i = k then y r else b.member r i, next⟩

end CBatch

/-- The agreed collection of `run_into` and `run_in_place`
(`unified/collections.rs:85-162`). Every member uses the same execution kind on
every rank; for C2R that is the agreed spectrum verdict. Once collection entry
agrees the plan descriptor, each member's allocation-free inner `begin_run`
always agrees on that same descriptor. -/
structure Setup (n m : ℕ) (α : Type) [NeZero n] where
  calls : Fin n → RankCall
  plan : ℕ
  collection : (calls 0).collection = true
  bounded : ∀ r, (calls r).Bounded
  wellFormed : ∀ r, (calls r).WellFormed
  count : (calls 0).sources = m
  checks : Fin n → Fin m → Option Error
  kind : Fin m → Execution
  transitions : ℕ
  faults : Fin m → Faults n α
  expected : Fin n → Fin m → α
  directFinal : Bool := false

namespace Setup
variable [NeZero n] (s : Setup n m α)

def run : Run := (s.calls 0).run s.plan

def spec : Collection n m α where
  run := s.run
  headers r := (s.calls r).header
  count := s.count
  descriptor := specDescriptor s.calls
  checks := s.checks
  kinds _ := s.kind
  expected := s.expected

/-- Member `k` runs the checked single call with the collection's shared workspace.
Its `descriptorAgreed` flag is derived from `specDescriptor s.calls` (proved
`true` from collection entry acceptance in `Safety.executing_descriptorAgreed`). -/
def job (k : Fin m) : Job n α :=
  ⟨s.run, s.kind k, s.transitions, fun r => s.checks r k, s.faults k, fun r => s.expected r k,
    decide (specDescriptor s.calls = .agreed), s.directFinal⟩

def pre (b : CBatch n m α) (r : Fin n) (i : Fin m) : Option Error :=
  (s.job i).pre (b.column i) b.work r

end Setup

/-- `collections.rs::member_result`: one MIN over the local outcome. A
rank that succeeded reports its peer's failure. -/
def memberResult (index : ℕ) (preflight : Bool) (results : Fin n → Option Error) :
    Option (Fin n → CollectionError) :=
  if ∀ r, results r = none then none
  else some fun r => match results r with
    | some e => .member index e
    | none => if preflight then .peerPreflight index else .peerExecution index

def outcomeError : RunOutcome → Error
  | .preflightErr e => e
  | .invalidSpectrum => .invalidSpectrum
  | _ => .stage

/-- The local result an execute callback hands to `member_result`. -/
def Reply.results : Reply n α → Fin n → Option Error
  | .rejected errors => fun r => some (errors r)
  | .done .success .. => fun _ => none
  | .done out .. => fun _ => some (outcomeError out)
  | .unwound _ => fun _ => none

inductive Machine (n m : ℕ) (α : Type) where
  | ready (b : CBatch n m α)
  | checking (b : CBatch n m α) (i : ℕ)
  | executing (b0 b : CBatch n m α) (k : ℕ)
  | returned (b : CBatch n m α) (out : CollectionOutcome n)
  | aborted

inductive Label (n m : ℕ) where
  | internal
  | step (op : CollectionOp m) (out : CollectionOutcome n)

section Collection
variable [NeZero n] (s : Setup n m α)

/-- Entry, the preflight loop of every member, then sequential execution. Each
member step takes the shape of the checked single call's reply. A member panic
aborts the communicator (`collections.rs::execute_member`). -/
inductive Move : Label n m → Machine n m α → Machine n m α → Prop where
  | refuse {b} {errors : Fin n → CollectionError} (bad : ∀ r, entryAt s.calls r = some (errors r)) :
      Move (.step .enter (.rejected errors)) (.ready b) (.returned b (.rejected errors))
  | agree {b} (ok : ∀ r, entryAt s.calls r = none) : Move .internal (.ready b) (.checking b 0)
  | pass {b i} (h : i < m) (ok : memberResult i true (fun r => s.pre b r ⟨i, h⟩) = none) :
      Move .internal (.checking b i) (.checking b (i + 1))
  | reject {b i errors} (h : i < m)
      (bad : memberResult i true (fun r => s.pre b r ⟨i, h⟩) = some errors) :
      Move (.step .enter (.rejected errors)) (.checking b i) (.returned b (.rejected errors))
  | begin {b} : Move (.step .enter .accepted) (.checking b m) (.executing b b 0)
  | member {b0 b k out failure y next} (h : k < m)
      (ran : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .done out failure y next)
      (ok : memberResult k false (Reply.results (.done out failure y next)) = none) :
      Move .internal (.executing b0 b k) (.executing b0 (b.update ⟨k, h⟩ y next) (k + 1))
  | fail {b0 b k out failure y next errors} (h : k < m)
      (ran : (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .done out failure y next)
      (calm : out ≠ .oopOverlapPanic)
      (bad : memberResult k false (Reply.results (.done out failure y next)) = some errors) :
      Move (.step (.fail ⟨k, h⟩) (.rejected errors)) (.executing b0 b k)
        (.returned (b.update ⟨k, h⟩ y next) (.rejected errors))
  | panic {b0 b k} (h : k < m)
      (ran : (∃ o, (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work = .unwound o) ∨
        ∃ failure y next, (s.job ⟨k, h⟩).invoke (b.column ⟨k, h⟩) b.work =
          .done .oopOverlapPanic failure y next) :
      Move (.step (.panic ⟨k, h⟩) .aborted) (.executing b0 b k) .aborted
  | finish {b0 b} : Move (.step .execute .success) (.executing b0 b m) (.returned b .success)

def system : System (Machine n m α) where
  init x := ∃ b, x = .ready b ∧ ∀ r, (b.work r).poisoned = false
  next x y := ∃ l, Move s l x y

def view : Machine n m α → CollectionState n m α
  | .ready b | .checking b _ => .ready b.abs
  | .executing b0 _ _ => .running b0.abs
  | .returned b _ => .returned b.abs
  | .aborted => .aborted

def done : Machine n m α → Prop
  | .returned .. | .aborted => True
  | _ => False

end Collection

end PencilSpec.Algorithm.FftCollectionProtocol.Model
