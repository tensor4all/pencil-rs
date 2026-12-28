import PencilSpec.Spec.Fft.DistributedFftExecution
import PencilSpec.Algorithm.Array.Preflight

/-! Agreed words and the entry checks of single and collection calls in `crates/pencil-fft`. -/
namespace PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry

open Finset
open PencilSpec.Spec.Fft.DistributedFft PencilSpec.Spec.Fft.DistributedFftExecution
  PencilSpec.Algorithm.Array.Preflight

variable {n m : ℕ} {α : Type}

/-! ## Agreed words -/

/-- `MpiFftRunOptions::operation_word` (`crates/pencil-fft/src/distributed/unified.rs`). -/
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

/-- `RunDirection::operation` and `collection_operation`
(`crates/pencil-fft/src/distributed/unified.rs`) with the literals in those methods. Collection
words lie above every single-call word. -/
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

/-- `u64::try_from(count).unwrap_or(INVALID_WORD)` with `INVALID_WORD` from
`crates/pencil-fft/src/distributed.rs`. -/
def countWord (c : ℕ) : ℕ := if c < 2 ^ 64 then c else 2 ^ 64 - 1

theorem countWord_lt (c : ℕ) : countWord c < 2 ^ 64 := by
  unfold countWord; split <;> omega

theorem countWord_inj {a b : ℕ} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (h : countWord a = countWord b) : a = b := by
  unfold countWord at h
  split_ifs at h
  exact h

/-- `TransposeMethod::descriptor_word` (`crates/pencil-fft/src/distributed.rs`). -/
def methodWord : Method → ℕ
  | .allToAllv => 0
  | .pointToPoint => 1

/-- The inputs of `build_descriptor` (`crates/pencil-fft/src/distributed/unified.rs`), already
converted to `u64` words.
`shape` has `N` words, `grid` `M`, `axes` `N` and `backend` three. -/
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

/-- The descriptor in push order. The method word sits at `2N + M + e + 7`, where `e` is the
extra-rank word the descriptor itself carries. -/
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

/-- `distributed.rs::agree_words`: one MAX over `[header, !header]`, then every maximum must
equal the complement of the complemented maximum. -/
def Agreed [NeZero n] (w : Fin n → Fin 5 → ℕ) : Prop :=
  ∀ i, univ.sup' univ_nonempty (fun r => w r i) =
    complement 64 (univ.sup' univ_nonempty fun r => complement 64 (w r i))

instance [NeZero n] (w : Fin n → Fin 5 → ℕ) : Decidable (Agreed w) := by
  unfold Agreed; infer_instance

private theorem pairwise_eq_iff_eq_zero [NeZero n] {β : Type} (w : Fin n → β) :
    (∀ r ∈ univ, ∀ s ∈ univ, w r = w s) ↔ ∀ r, w r = w 0 :=
  ⟨fun h r => h r (mem_univ _) 0 (mem_univ _), fun h r _ s _ => (h r).trans (h s).symm⟩

/-- The 5-word bridge: `agree_words` succeeds iff every rank sent the same words. -/
theorem agreed_iff [NeZero n] (w : Fin n → Fin 5 → ℕ) (bound : ∀ r i, w r i < 2 ^ 64) :
    Agreed w ↔ ∀ r, w r = w 0 := by
  rw [← pairwise_eq_iff_eq_zero, ← agreeHeader_complement_iff 64 univ_nonempty 5 w
    fun r _ i => bound r i]
  exact forall_congr' fun _ => eq_comm

def backendWords : Provider → List ℕ
  | .cpu => [0, 0, 0]
  | .fftw measure threads _ => [1, if measure then 1 else 0, threads]

/-- One rank's call and its caller-owned execution engine. -/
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
  planProvider : Provider
  backendMatches : desc.backend = backendWords planProvider
  engine : Engine

namespace RankCall

def opWord (c : RankCall) : ℕ :=
  (operationWord (opcode c.collection c.inPlace c.dir) c.timing c.overlap).toNat

/-- `crates/pencil-fft/src/distributed.rs::agree_plan_header` with the descriptor length. -/
def planWords (c : RankCall) : Fin 5 → ℕ :=
  ![6, c.opWord, countWord c.desc.shape.length, countWord c.desc.grid.length,
    countWord c.desc.words.length]

/-- `run_members`'s first header (`crates/pencil-fft/src/distributed/unified/collections.rs`). -/
def headerWords (c : RankCall) : Fin 5 → ℕ :=
  if c.collection then ![6, c.opWord, countWord c.sources, countWord c.destinations, c.family.toNat]
  else c.planWords

def header (c : RankCall) : Header :=
  ⟨if c.collection then .collection else .single, c.opWord, c.family.toNat, c.sources,
    c.destinations⟩

def standaloneHeader (c : RankCall) : StandaloneHeader :=
  ⟨c.header.call, c.opWord, c.desc.shape.length, c.desc.grid.length, c.desc.words.length⟩

def run (c : RankCall) (plan : ℕ) : Run := ⟨plan, c.dir, c.inPlace, c.desc.method, c.overlap⟩

/-- `MpiFftRunOptions::validate` (`crates/pencil-fft/src/distributed/unified.rs`), called by
`begin_run` and by the collection entry:
overlap first excludes an in-place run, then every method but point-to-point. -/
def validateErr (c : RankCall) : Option Error :=
  if c.overlap then
    if c.inPlace then some .unsupported
    else match c.desc.method with
      | .pointToPoint => none
      | .allToAllv => some .unsupported
  else none

theorem validateErr_overlapContract (c : RankCall) :
    OverlapContract c.inPlace c.overlap c.desc.method c.validateErr := by
  unfold OverlapContract validateErr overlapUnsupported
  cases c.overlap <;> cases c.inPlace <;> cases c.desc.method <;> rfl

lemma validateErr_eq (c : RankCall) : c.validateErr =
    if overlapUnsupported c.inPlace c.overlap c.desc.method then some .unsupported else none :=
  validateErr_overlapContract c

/-- `usize` counts and the const generics `N` and `M` fit in a `u64`. -/
def Bounded (c : RankCall) : Prop :=
  c.sources < 2 ^ 64 ∧ c.destinations < 2 ^ 64 ∧ c.desc.shape.length < 2 ^ 64 ∧
    c.desc.grid.length < 2 ^ 64

/-- One axis word per dimension in `build_descriptor` (`crates/pencil-fft/src/distributed/unified.rs`). -/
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

/-- Equal collection headers fix every count and the family, and a mixed single and collection
call never agrees. -/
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

/-- `distributed.rs::agree_execution_descriptor_ref` compares descriptor words through
`agree_words` in stack-allocated 64-word complemented-MAX chunks. -/
def DescriptorAgrees [NeZero n] (calls : Fin n → RankCall) : Prop :=
  ∀ s, (calls s).desc.words = (calls 0).desc.words

instance [NeZero n] (calls : Fin n → RankCall) : Decidable (DescriptorAgrees calls) := by
  unfold DescriptorAgrees; infer_instance

private theorem pairedChunks_iff_all_eq_zero [NeZero n] {len : ℕ} (word : Fin n → Fin len → ℕ)
    (bound : ∀ q i, word q i < 2 ^ 64) :
    pairedChunks (univ_nonempty (α := Fin n)) word ↔ ∀ q, word q = word 0 := by
  rw [pairedChunks_eq (univ_nonempty (α := Fin n)) word (fun q _ i => bound q i),
    pairwise_eq_iff_eq_zero]

theorem word_eq_zero_iff_descriptorAgrees [NeZero n] (calls : Fin n → RankCall) {len : ℕ}
    (hlen : ∀ r, (calls r).desc.words.length = len) :
    (∀ r, (fun (i : Fin len) => (calls r).desc.words[i.val]'(by rw [hlen r]; exact i.isLt)) =
      fun i => (calls 0).desc.words[i.val]'(by rw [hlen 0]; exact i.isLt)) ↔
      DescriptorAgrees calls :=
  ⟨fun h s => List.ext_getElem (by rw [hlen s, hlen 0]) fun i hi1 _ =>
      congrFun (h s) ⟨i, by rw [← hlen s]; exact hi1⟩,
    fun h r => funext fun i => by simp [h r]⟩

private theorem sup_indicator_eq_zero_iff [NeZero n] (p : Fin n → Bool) :
    (univ.sup' (univ_nonempty (α := Fin n)) fun q => indicator (p q)) = 0 ↔
      ∀ q, p q = false :=
  ⟨fun hz q => by
      have hle : indicator (p q) ≤ 0 := hz ▸ Finset.le_sup' (fun q => indicator (p q)) (mem_univ q)
      cases hpq : p q <;> simp [indicator, hpq] at hle ⊢,
    fun hall => Nat.le_zero.mp (Finset.sup'_le _ _ fun q _ => by simp [indicator, hall q])⟩

/-- Bridge between `DescriptorAgrees` and `agree_words` (`Preflight.pairedChunks` with
chunk width 64) after `agree_plan_header` fixes the descriptor word length `len`. -/
theorem descriptorAgrees_iff_pairedChunks [NeZero n] (calls : Fin n → RankCall) (len : ℕ)
    (hlen : ∀ r, (calls r).desc.words.length = len)
    (bound : ∀ r (i : Fin len), (calls r).desc.words[i.val]'(by rw [hlen r]; exact i.isLt) < 2 ^ 64) :
    pairedChunks (univ_nonempty (α := Fin n))
      (fun r (i : Fin len) => (calls r).desc.words[i.val]'(by rw [hlen r]; exact i.isLt)) ↔
      DescriptorAgrees calls :=
  (pairedChunks_iff_all_eq_zero _ bound).trans (word_eq_zero_iff_descriptorAgrees calls hlen)

/-- Exact model of `distributed.rs::agree_execution_descriptor_and_preflight` for a non-empty
descriptor of length `len > 0` after `agree_plan_header` passes: prefix chunks run
`agree_words`, `validate` and conditional `preflight` run locally, and the final
tail chunk is fused with `wire[0] = u64::from(local.is_err())` into one stack-allocated MAX
all-reduce. -/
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
  set pre := (len - 1) / 64 * 64
  have htraceLen : (chunkTrace 64 len).length = pre / 64 + 1 := (tail_shape len hlen).2.2.2.1
  let wordEq (i : Fin len) : Prop :=
    complement 64 (univ.sup' univ_nonempty fun q => complement 64 (word q i)) =
      univ.sup' univ_nonempty fun q => word q i
  let allChunks : Prop := (∀ s ∈ (chunkTrace 64 len).take (pre / 64), ∀ i ∈ s, wordEq i) ∧
    (∀ i ∈ chunkSet 64 len (pre / 64), wordEq i)
  have hdescIff : allChunks ↔ ∀ q, word q = word 0 := by
    have hlast := List.take_succ_eq_append_getElem (show pre / 64 < (chunkTrace 64 len).length by omega)
    rw [List.take_of_length_le (by omega)] at hlast
    have htraceEq : chunkTrace 64 len =
        (chunkTrace 64 len).take (pre / 64) ++ [chunkSet 64 len (pre / 64)] := by
      rw [hlast]; congr 1; congr 1; simp [chunkTrace]
    refine Iff.trans ?_ (pairedChunks_iff_all_eq_zero word bound)
    unfold pairedChunks; conv_rhs => rw [htraceEq]
    dsimp only [allChunks, wordEq]; simp [List.mem_append, or_imp, forall_and]
  unfold fusedDescriptorAndPreflight
  change (if ¬ allChunks then some .otherPreflight
    else match validateErr r with
      | some e => some e
      | none =>
        if (univ.sup' univ_nonempty fun q =>
            indicator (if (validateErr q).isNone then preflightErr q else none).isSome) ≠ 0 then
          some ((if (validateErr r).isNone then preflightErr r else none).getD .otherPreflight)
        else none) = _
  by_cases hdesc : ∀ q, word q = word 0
  · rw [ite_eq_right (not_not.mpr (hdescIff.mpr hdesc)), ite_eq_right (not_not.mpr hdesc)]
    have hval := validateAgreed hdesc
    cases hv : validateErr r with
    | some e => rfl
    | none =>
      have hvAll : ∀ q, validateErr q = none := fun q => (hval q).trans ((hval r).symm.trans hv)
      have hflag : (univ.sup' (univ_nonempty (α := Fin n)) fun q =>
          indicator (if (validateErr q).isNone then preflightErr q else none).isSome) = 0 ↔
          ∀ q, preflightErr q = none := by
        rw [sup_indicator_eq_zero_iff]; simp [hvAll]
      by_cases hp : ∀ q, preflightErr q = none
      · rw [ite_eq_right (not_not.mpr (hflag.mpr hp)), ite_eq_left hp]
      · rw [ite_eq_left (mt hflag.mp hp), ite_eq_right hp]; simp
  · rw [ite_eq_left (mt hdescIff.mp hdesc), ite_eq_left hdesc]

/-- One-line mutation of `fusedDescriptorAndPreflight` that omits the chunked descriptor-word
comparison (`prefixOk ∧ tailOk`) and proceeds directly to `validateErr` and the fused
preflight flag. -/
def fusedDescriptorAndPreflightNoDescCheck [NeZero n] {len : ℕ} (_hlen : 0 < len)
    (_word : Fin n → Fin len → ℕ) (validateErr : Fin n → Option Error)
    (preflightErr : Fin n → Option Error) (r : Fin n) : Option Error :=
  let localErr (q : Fin n) : Option Error :=
    if (validateErr q).isNone then preflightErr q else none
  let reducedFlag : ℕ := univ.sup' univ_nonempty fun q => indicator (localErr q).isSome
  match validateErr r with
  | some e => some e
  | none => if reducedFlag ≠ 0 then some ((localErr r).getD .otherPreflight) else none

/-- Collection entry agreement (`crates/pencil-fft/src/distributed/unified/collections.rs::run_members`), as seen
by rank `r`. Descriptor and run-option checks precede engine agreement, which precedes the valid
zero-member rejection. -/
def entryAt [NeZero n] (calls : Fin n → RankCall) (r : Fin n) : Option CollectionError :=
  let c := calls r
  if ¬ Agreed fun s => (calls s).headerWords then some .headerMismatch
  else if c.sources ≠ c.destinations then some .countMismatch
  else if ¬ Agreed fun s => (calls s).planWords then some .headerMismatch
  else if ¬ DescriptorAgrees calls then some .headerMismatch
  else if c.validateErr ≠ none then c.validateErr.map (.member 0)
  else if ∃ q, executionEngineError (calls q).planProvider (calls q).engine ≠ none then
    some (.member 0 ((executionEngineError c.planProvider c.engine).getD .otherPreflight))
  else if c.sources = 0 then some .empty
  else none

/-- The descriptor outcome `entryError` reads: the second header then the chunked descriptor
words, in `distributed.rs::agree_execution_descriptor_ref`'s order. -/
def specDescriptor [NeZero n] (calls : Fin n → RankCall) : Descriptor :=
  if ¬ Agreed fun s => (calls s).planWords then .mismatch
  else if ¬ DescriptorAgrees calls then .mismatch
  else .agreed

/-- The standalone `distributed.rs::agree_execution_descriptor_and_preflight` descriptor-entry
check. -/
def standaloneEntryAt [NeZero n] (calls : Fin n → RankCall) : Option Error :=
  if (calls 0).collection then some .otherPreflight
  else if ¬ Agreed fun r => (calls r).planWords then some .otherPreflight
  else if ¬ DescriptorAgrees calls then some .otherPreflight
  else none

private theorem planWords_agree_fields [NeZero n] {calls : Fin n → RankCall}
    (hs : ∀ r, (calls r).desc.shape.length < 2 ^ 64)
    (hg : ∀ r, (calls r).desc.grid.length < 2 ^ 64)
    (plan : Agreed fun r => (calls r).planWords) (r : Fin n) :
    (calls r).opWord = (calls 0).opWord ∧
      (calls r).desc.shape.length = (calls 0).desc.shape.length ∧
      (calls r).desc.grid.length = (calls 0).desc.grid.length ∧
      ((calls r).desc.words.length < 2 ^ 64 → (calls 0).desc.words.length < 2 ^ 64 →
        (calls r).desc.words.length = (calls 0).desc.words.length) := by
  have pw := (agreed_iff _ fun s => (calls s).planWords_lt).1 plan r
  exact ⟨congrFun pw 1, countWord_inj (hs r) (hs 0) (congrFun pw 2),
    countWord_inj (hg r) (hg 0) (congrFun pw 3),
    fun hr h0 => countWord_inj hr h0 (congrFun pw 4)⟩

theorem standalonePlanWords_agree_headers [NeZero n] (calls : Fin n → RankCall)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64)
    (plan : Agreed fun r => (calls r).planWords) :
    ∀ r, (calls r).standaloneHeader = (calls 0).standaloneHeader := fun r => by
  obtain ⟨hop, hshape, hgrid, hlen⟩ := planWords_agree_fields (fun s => (bounded s).1)
    (fun s => (bounded s).2.1) plan r
  exact StandaloneHeader.ext (by simp [RankCall.standaloneHeader, RankCall.header,
    (RankCall.opWord_inj hop).1]) hop hshape hgrid (hlen (bounded r).2.2 (bounded 0).2.2)

theorem standaloneEntryAt_eq_standaloneEntryError [NeZero n] (calls : Fin n → RankCall)
    (single : (calls 0).collection = false)
    (bounded : ∀ r, (calls r).desc.shape.length < 2 ^ 64 ∧
      (calls r).desc.grid.length < 2 ^ 64 ∧ (calls r).desc.words.length < 2 ^ 64) :
    standaloneEntryAt calls =
      standaloneEntryError (fun r => (calls r).standaloneHeader) (specDescriptor calls) := by
  by_cases hplan : Agreed fun r => (calls r).planWords <;> by_cases hdesc : DescriptorAgrees calls
  · have first : (calls 0).standaloneHeader.call = .single := by
      simp [RankCall.standaloneHeader, RankCall.header, single]
    simp [standaloneEntryAt, specDescriptor, standaloneEntryError, single, hplan, hdesc, first,
      standalonePlanWords_agree_headers calls bounded hplan]
  all_goals simp [standaloneEntryAt, specDescriptor, standaloneEntryError, single, hplan, hdesc]

def RankCall.withCollectionFields (c : RankCall) (family : BitVec 64)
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
    ∀ r, (calls r).run plan = (calls 0).run plan := fun r => by
  have hplan : Agreed fun r => (calls r).planWords := by
    by_contra hnot; simp [standaloneEntryAt, single, hnot] at entered
  have hdesc : DescriptorAgrees calls := by
    by_contra hnot; simp [standaloneEntryAt, single, hplan, hnot] at entered
  obtain ⟨hop, hshape, hgrid, -⟩ := planWords_agree_fields (fun s => (bounded s).1)
    (fun s => (bounded s).2.1) hplan r
  have flags := RankCall.opWord_inj hop
  simp [RankCall.run, flags.2.1, flags.2.2.1, flags.2.2.2.2,
    descriptor_fixes_transposeMethod hshape hgrid (by rw [wellFormed r, wellFormed 0, hshape]) (hdesc r)]

/-- After both headers and the descriptor agree, the inputs of `run.validate` agree: `in_place`
through the operation word, `overlap` through its flag bit, and the transport method through
the descriptor. -/
theorem validate_inputs_agree [NeZero n] {calls : Fin n → RankCall}
    (coll : (calls 0).collection = true) (bounded : ∀ r, (calls r).Bounded)
    (wf : ∀ r, (calls r).WellFormed) (header : Agreed fun s => (calls s).headerWords)
    (plan : Agreed fun s => (calls s).planWords) (descriptor : DescriptorAgrees calls) (r : Fin n) :
    (calls r).inPlace = (calls 0).inPlace ∧ (calls r).overlap = (calls 0).overlap ∧
      (calls r).desc.method = (calls 0).desc.method := by
  have hw := (agreed_iff _ fun s => (calls s).headerWords_lt).1 header r
  obtain ⟨op, -⟩ := collectionHeader_fixes_counts coll (bounded 0) (bounded r) hw.symm
  obtain ⟨-, shape, grid, -⟩ := planWords_agree_fields (fun s => (bounded s).2.2.1)
    (fun s => (bounded s).2.2.2) plan r
  have flags := RankCall.opWord_inj op
  exact ⟨flags.2.1.symm, flags.2.2.2.2.symm,
    descriptor_fixes_transposeMethod shape grid (by rw [wf r, wf 0, shape]) (descriptor r)⟩

/-- Every rank's entry result is the specification's projected `entryError`: header and count
agreement, descriptor and run-option checks, collective engine agreement, then empty rejection. -/
theorem entryAt_eq_entryError [NeZero n] {calls : Fin n → RankCall}
    (coll : (calls 0).collection = true) (bounded : ∀ r, (calls r).Bounded)
    (wf : ∀ r, (calls r).WellFormed) (plan : ℕ) (r : Fin n) :
    entryAt calls r = entryErrorAt (fun s => (calls s).header) (specDescriptor calls)
      ((calls 0).run plan) (fun s => (calls s).planProvider) (fun s => (calls s).engine) r := by
  have bridge := agreed_iff _ fun s => (calls s).headerWords_lt
  by_cases h : Agreed fun s => (calls s).headerWords
  · have fix (s : Fin n) := collectionHeader_fixes_counts coll (bounded 0) (bounded s) (bridge.1 h s).symm
    have heads (s : Fin n) : (calls s).header = (calls 0).header := by
      obtain ⟨op, hc, src, dst, fam⟩ := fix s; simp [RankCall.header, hc, coll, op, src, dst, fam]
    obtain ⟨-, -, src, dst, -⟩ := fix r
    have first : ¬ ((calls 0).header.call ≠ .collection ∨ ∃ s, (calls s).header ≠ (calls 0).header) := by
      simp only [ne_eq, not_or, not_not, not_exists]; exact ⟨by simp [RankCall.header, coll], heads⟩
    simp only [entryAt, entryErrorAt, entryError, h, first, ← src, ← dst, not_true, ite_false]
    simp only [RankCall.header, specDescriptor]
    by_cases count : (calls 0).sources ≠ (calls 0).destinations
    · simp [count]
    by_cases planned : Agreed fun s => (calls s).planWords <;> by_cases same : DescriptorAgrees calls
    · obtain ⟨v1, v2, v3⟩ := validate_inputs_agree coll bounded wf h planned same r
      simp only [count, planned, same, RankCall.run, RankCall.validateErr_eq, v1, v2, v3, not_true,
        ite_false]
      split_ifs <;> grind
    all_goals simp [count, planned, same]
  · have mixed : ∃ s, (calls s).header ≠ (calls 0).header := by
      by_contra all; push Not at all
      exact h (bridge.2 fun s => (RankCall.headerWords_of_header coll (all s).symm).symm)
    simp [entryAt, entryErrorAt, entryError, h, mixed]

end PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
