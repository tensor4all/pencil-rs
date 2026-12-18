import PencilSpec.Spec.Fft
import PencilSpec.Spec.FftApi
import PencilSpec.Spec.DistributedFft
import PencilSpec.Algorithm.DistributedFftRoute

/-!
# R2R and DHT request validation of `pencil-fft`

An R2R plan validates its options in two stages:
- `r2rRequestValidate` is `r2r_request` (`real_same.rs`): a given shape is `Unsupported`,
  the signed axes resolve through `Spec.FftApi.resolveAxes` (`InvalidAxes`/`DuplicateAxes`,
  both `Error.invalidAxes`), the kind count is one or one per listed axis (`InvalidKinds`),
  and kinds bind to axes in listed order (`Algorithm.DistributedFftRoute.bindKinds`).
  `dhtRequestValidate` is `dht_request`.
- `r2rPrepareValidate` is the first loop of `R2rStages::prepare` (`r2r_stage.rs`), in route
  order: each R2R stage checks `tenferro-fft`'s `checked_logical_dft_len` on its line length
  (`InvalidShape`), then `Fold::len` (`unified.rs`, a `PreparationFailed` error).
  `checkedLogicalDftLen` models `R2rKind::checked_logical_dft_len` of `tenferro-fft@094f1b9b`
  (`spec.rs:136-162`) with `usize::MAX` as the parameter `usizeMax`:
  `checkedLogicalDftLen_isSome_iff` shows it needs both `R2rKind.ValidLen` and a representable
  `R2rKind.normalizationFactor`.
- `r2rRequest_and_prepare_refines_r2rError`: when the axes resolve, the route stages are a
  permutation of them with full-extent lines, no `Fold::len` fails and every logical DFT length
  is representable, the two stages together return exactly `Spec.DistributedFft.r2rError`, and
  the bound kinds are the listed ones. `sameType_stage_axes_perm` supplies the permutation from
  `unifiedBuildRoute_sameType` and `transverse_perm_none`.

Later preparation steps (the workspace allocation and the backend dry runs) are not modelled.
-/

namespace PencilSpec.Algorithm.R2rRequest

open PencilSpec.Spec.Fft PencilSpec.Spec.FftApi
open PencilSpec.Spec.DistributedFft (Error Coord r2rError r2rErrorBounded)
open PencilSpec.Algorithm.DistributedFftRoute (bindKinds)

variable {N : ℕ}

/-! ## Stage 1: `r2r_request` and `dht_request` -/

/-- `r2r_request`: the resolved listed axes and the kind bound to each axis. -/
def r2rRequestValidate (N : ℕ) (rawAxes : List ℤ) (shape : Option (List ℕ))
    (kinds : List R2rKind) : Except Error (List (Fin N) × (Fin N → Option R2rKind)) :=
  if shape.isSome then .error .unsupported
  else match resolveAxes N rawAxes with
    | none => .error .invalidAxes
    | some listed =>
      if kinds.length ≠ 1 ∧ kinds.length ≠ listed.length then .error .invalidKinds
      else .ok (listed, bindKinds listed kinds)

/-- `dht_request`: the axes the Hartley plan transforms. -/
def dhtRequestValidate (N : ℕ) (rawAxes : List ℤ) (shape : Option (List ℕ)) :
    Except Error (Fin N → Bool) :=
  if shape.isSome then .error .unsupported
  else match resolveAxes N rawAxes with
    | none => .error .invalidAxes
    | some listed => .ok fun a => decide (a ∈ listed)

/-! ## Stage 2: `R2rStages::prepare` -/

/-- `R2rKind::checked_logical_dft_len` (`tenferro-fft@094f1b9b`, `spec.rs:136-162`). -/
def checkedLogicalDftLen (usizeMax : ℕ) : R2rKind → ℕ → Option ℕ
  | .dctI, n => if n < 2 then none else if (n - 1) * 2 ≤ usizeMax then some ((n - 1) * 2) else none
  | .dstI, n =>
    if n < 1 then none
    else if n + 1 ≤ usizeMax then (if (n + 1) * 2 ≤ usizeMax then some ((n + 1) * 2) else none)
    else none
  | _, n => if n < 1 then none else if n * 2 ≤ usizeMax then some (n * 2) else none

theorem checkedLogicalDftLen_eq_some_iff (usizeMax : ℕ) (k : R2rKind) (n L : ℕ) :
    checkedLogicalDftLen usizeMax k n = some L ↔
      k.ValidLen n ∧ k.normalizationFactor n ≤ usizeMax ∧ L = k.normalizationFactor n := by
  cases k <;>
    simp only [checkedLogicalDftLen, R2rKind.ValidLen, R2rKind.normalizationFactor] <;>
    split_ifs <;> simp <;> omega

theorem checkedLogicalDftLen_isSome_iff (usizeMax : ℕ) (k : R2rKind) (n : ℕ) :
    (checkedLogicalDftLen usizeMax k n).isSome ↔
      k.ValidLen n ∧ k.normalizationFactor n ≤ usizeMax := by
  rw [Option.isSome_iff_exists]
  simp only [checkedLogicalDftLen_eq_some_iff, exists_and_left, exists_eq, and_true]

/-- DCT-I needs two points. -/
theorem checkedLogicalDftLen_dctI_one (usizeMax : ℕ) : checkedLogicalDftLen usizeMax .dctI 1 = none :=
  rfl

/-- `2 * (n + 1)` for DST-I and `2 * n` for DCT-II overflow at `n = usize::MAX`. -/
theorem checkedLogicalDftLen_overflow (usizeMax : ℕ) (h : 1 ≤ usizeMax) :
    checkedLogicalDftLen usizeMax .dstI usizeMax = none ∧
      checkedLogicalDftLen usizeMax .dctII usizeMax = none := by
  simp only [checkedLogicalDftLen]
  constructor <;> split_ifs <;> first | rfl | omega

/-- `Fold::len`: `leading * line`, then `* trailing`, each checked. -/
def checkedFoldLen (usizeMax : ℕ) (d : ℕ × ℕ × ℕ) : Option ℕ :=
  if d.1 * d.2.1 ≤ usizeMax ∧ d.1 * d.2.1 * d.2.2 ≤ usizeMax then some (d.1 * d.2.1 * d.2.2)
  else none

/-- The first failure of the length loop of `R2rStages::prepare`. -/
inductive PrepareFailure where
  /-- `checked_logical_dft_len` rejects a line: `MpiFftError::InvalidShape`. -/
  | invalidShape
  /-- `Fold::len` overflows: `FftError::PreparationFailed`. -/
  | foldLen
  deriving DecidableEq

/-- The `Spec.DistributedFft.Error` a failure is reported as; `r2rError` has no
`PreparationFailed`, so `foldLen` maps outside its range. -/
def PrepareFailure.toError : PrepareFailure → Error
  | .invalidShape => .invalidShape
  | .foldLen => .otherPreflight

/-- Whether the stage operation accepts line length `n`; `none` is `R2rOp::Dht`, which this
loop does not check. -/
def opAccepts (usizeMax : ℕ) (op : Option R2rKind) (n : ℕ) : Bool :=
  match op with
  | some k => (checkedLogicalDftLen usizeMax k n).isSome
  | none => true

/-- The length loop of `R2rStages::prepare` over `(fold dims, operation)` in route order. -/
def r2rPrepareValidate (usizeMax : ℕ) :
    List ((ℕ × ℕ × ℕ) × Option R2rKind) → Option PrepareFailure
  | [] => none
  | (d, op) :: rest =>
    if !opAccepts usizeMax op d.2.1 then some .invalidShape
    else if (checkedFoldLen usizeMax d).isNone then some .foldLen
    else r2rPrepareValidate usizeMax rest

/-- An empty local slice still rejects DCT-I of length one (`r2r_stage/tests.rs`). -/
theorem r2rPrepareValidate_empty_slice (usizeMax : ℕ) :
    r2rPrepareValidate usizeMax [((0, 1, 0), some .dctI)] = some .invalidShape := rfl

/-- Without `Fold::len` failures the loop fails exactly when some line is rejected. -/
theorem r2rPrepareValidate_of_fold (usizeMax : ℕ) (L : List ((ℕ × ℕ × ℕ) × Option R2rKind))
    (hfold : ∀ s ∈ L, checkedFoldLen usizeMax s.1 ≠ none) :
    r2rPrepareValidate usizeMax L =
      if ∀ s ∈ L, opAccepts usizeMax s.2 s.1.2.1 = true then none else some .invalidShape := by
  induction L with
  | nil => simp [r2rPrepareValidate]
  | cons s rest ih =>
    obtain ⟨d, op⟩ := s
    have hs : (checkedFoldLen usizeMax d).isNone = false := by
      have := hfold (d, op) List.mem_cons_self
      cases h : checkedFoldLen usizeMax d <;> simp_all
    rw [r2rPrepareValidate, ih fun x hx => hfold x (List.mem_cons_of_mem _ hx), hs]
    by_cases h : opAccepts usizeMax op d.2.1 = true
    · simp only [h, Bool.not_true, Bool.false_eq_true, ↓reduceIte, List.mem_cons,
        forall_eq_or_imp, true_and]
    · simp [h]

/-- Both stages of an R2R constructor in order, over route stages `(axis, fold dims)`. Every
route axis is bound (`r2rRequest_and_prepare_refines_r2rError`), so Rust's `expect` on an
unbound axis is unreachable. -/
def r2rOutcome (N usizeMax : ℕ) (rawAxes : List ℤ) (shape : Option (List ℕ))
    (kinds : List R2rKind) (stages : List (Fin N × ℕ × ℕ × ℕ)) : Option Error :=
  match r2rRequestValidate N rawAxes shape kinds with
  | .error e => some e
  | .ok (_, bound) =>
    (r2rPrepareValidate usizeMax (stages.map fun s => (s.2, bound s.1))).map PrepareFailure.toError

/-! ## Refinement of `Spec.DistributedFft.r2rError` -/

/-- `bindKinds` on a duplicate-free list: position `i` takes kind `0` or kind `i`. -/
theorem bindKinds_getElem (listed : List (Fin N)) (hnd : listed.Nodup) (kinds : List R2rKind)
    (hlen : kinds.length = 1 ∨ kinds.length = listed.length) (i : ℕ) (hi : i < listed.length) :
    bindKinds listed kinds listed[i] = kinds[if kinds.length = 1 then 0 else i]? := by
  have hidx : listed.idxOf? listed[i] = some i := List.idxOf?_eq_some_iff.mpr
    ⟨hi, rfl, fun j hj h => absurd ((hnd.getElem_inj_iff).mp h) (by omega)⟩
  simp only [bindKinds, hidx, Option.bind_some]
  by_cases h1 : kinds.length = 1
  · simp [h1, Nat.mod_one]
  · have hl : kinds.length = listed.length := hlen.resolve_left h1
    simp [h1, Nat.mod_eq_of_lt (hl ▸ hi : i < kinds.length)]

private lemma zip_forall_iff (listed : List (Fin N)) (ks : List R2rKind)
    (f : Fin N → Option R2rKind) (P : Fin N → R2rKind → Prop) (hkl : ks.length = listed.length)
    (hget : ∀ i (hi : i < listed.length), f listed[i] = ks[i]?) :
    (∀ pair ∈ listed.zip ks, P pair.1 pair.2) ↔ ∀ a ∈ listed, ∃ k, f a = some k ∧ P a k := by
  constructor
  · intro hall a ha
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
    have hk : i < ks.length := hkl ▸ hi
    refine ⟨ks[i], by rw [hget i hi, List.getElem?_eq_getElem hk], ?_⟩
    exact hall (listed[i], ks[i]) (List.mem_iff_getElem.mpr ⟨i, by simp [hkl, hi], by simp⟩)
  · intro hall pair hp
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hp
    have hi' : i < listed.length := by simp at hi; omega
    have hk : i < ks.length := hkl ▸ hi'
    obtain ⟨k, hfk, hv⟩ := hall _ (List.getElem_mem hi')
    rw [hget i hi', List.getElem?_eq_getElem hk, Option.some.injEq] at hfk
    simpa [List.getElem_zip, hfk] using hv

private lemma pairs_valid_iff (full : Coord N) (listed : List (Fin N)) (hnd : listed.Nodup)
    (kinds : List R2rKind) (hlen : kinds.length = 1 ∨ kinds.length = listed.length) :
    (∀ pair ∈ listed.zip (if kinds.length = 1 then
        List.replicate listed.length (kinds.headD .dctI) else kinds),
        pair.2.ValidLen (full pair.1)) ↔
      ∀ a ∈ listed, ∃ k, bindKinds listed kinds a = some k ∧ k.ValidLen (full a) := by
  apply zip_forall_iff listed _ _ (fun a k => k.ValidLen (full a))
  · split_ifs with h
    · simp
    · exact hlen.resolve_left h
  · intro i hi
    rw [bindKinds_getElem listed hnd kinds hlen i hi]
    split_ifs with h
    · obtain ⟨k, hk⟩ := List.length_eq_one_iff.mp h
      simp [hk, hi]
    · rfl

private lemma pairs_valid_bounded_iff (usizeMax : ℕ) (full : Coord N)
    (listed : List (Fin N)) (hnd : listed.Nodup) (kinds : List R2rKind)
    (hlen : kinds.length = 1 ∨ kinds.length = listed.length) :
    (∀ pair ∈ listed.zip (if kinds.length = 1 then
        List.replicate listed.length (kinds.headD .dctI) else kinds),
        pair.2.ValidLen (full pair.1) ∧
          pair.2.normalizationFactor (full pair.1) ≤ usizeMax) ↔
      ∀ a ∈ listed, ∃ k, bindKinds listed kinds a = some k ∧
        k.ValidLen (full a) ∧ k.normalizationFactor (full a) ≤ usizeMax := by
  apply zip_forall_iff listed _ _
    (fun a k => k.ValidLen (full a) ∧ k.normalizationFactor (full a) ≤ usizeMax)
  · split_ifs with h
    · simp
    · exact hlen.resolve_left h
  · intro i hi
    rw [bindKinds_getElem listed hnd kinds hlen i hi]
    split_ifs with h
    · obtain ⟨k, hk⟩ := List.length_eq_one_iff.mp h
      simp [hk, hi]
    · rfl

theorem r2rRequest_and_prepare_refines_r2rError (usizeMax : ℕ) (full : Coord N)
    (rawAxes : List ℤ) (shape : Option (List ℕ)) (kinds : List R2rKind)
    (resolved : List (Fin N)) (stages : List (Fin N × ℕ × ℕ × ℕ))
    (hres : resolveAxes N rawAxes = some resolved)
    (hperm : (stages.map Prod.fst).Perm resolved)
    (hline : ∀ s ∈ stages, s.2.2.1 = full s.1)
    (hfold : ∀ s ∈ stages, checkedFoldLen usizeMax s.2 ≠ none)
    (hrep : ∀ a ∈ resolved, ∀ k ∈ kinds, k.normalizationFactor (full a) ≤ usizeMax) :
    r2rOutcome N usizeMax rawAxes shape kinds stages = r2rError full resolved shape kinds ∧
      ∀ listed bound, r2rRequestValidate N rawAxes shape kinds = .ok (listed, bound) →
        listed = resolved ∧ ∀ i (hi : i < resolved.length),
          bound resolved[i] = kinds[if kinds.length = 1 then 0 else i]? := by
  have hnd := resolveAxes_nodup N rawAxes resolved hres
  by_cases hshape : shape.isSome
  · refine ⟨by simp [r2rOutcome, r2rRequestValidate, r2rError, hshape], ?_⟩
    intro listed bound h
    simp [r2rRequestValidate, hshape] at h
  by_cases hk : kinds.length ≠ 1 ∧ kinds.length ≠ resolved.length
  · refine ⟨by simp [r2rOutcome, r2rRequestValidate, r2rError, hshape, hres, hk], ?_⟩
    intro listed bound h
    simp [r2rRequestValidate, hshape, hres, hk] at h
  have hlen : kinds.length = 1 ∨ kinds.length = resolved.length := by tauto
  have hreq : r2rRequestValidate N rawAxes shape kinds = .ok (resolved, bindKinds resolved kinds) := by
    simp [r2rRequestValidate, hshape, hres, hk]
  refine ⟨?_, ?_⟩
  · rw [r2rOutcome, hreq]
    dsimp only
    rw [r2rPrepareValidate_of_fold _ _ fun x hx => by
      obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hx
      exact hfold s hs]
    have hiff : (∀ s ∈ stages.map (fun s => (s.2, bindKinds resolved kinds s.1)),
        opAccepts usizeMax s.2 s.1.2.1 = true) ↔
        ∀ a ∈ resolved, ∃ k, bindKinds resolved kinds a = some k ∧ k.ValidLen (full a) := by
      simp only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
      have hmem : ∀ a, a ∈ resolved ↔ ∃ s ∈ stages, s.1 = a := fun a => by
        rw [← hperm.mem_iff]; simp
      have hbound : ∀ a ∈ resolved, ∃ k ∈ kinds, bindKinds resolved kinds a = some k := by
        intro a ha
        obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
        rw [bindKinds_getElem resolved hnd kinds hlen i hi]
        have : (if kinds.length = 1 then 0 else i) < kinds.length := by
          split_ifs with h
          · omega
          · omega
        exact ⟨_, List.getElem_mem this, List.getElem?_eq_getElem this⟩
      have hacc : ∀ a ∈ resolved, (opAccepts usizeMax (bindKinds resolved kinds a) (full a) = true ↔
          ∃ k, bindKinds resolved kinds a = some k ∧ k.ValidLen (full a)) := by
        intro a ha
        obtain ⟨k, hkm, hb⟩ := hbound a ha
        rw [hb, opAccepts, checkedLogicalDftLen_isSome_iff]
        simp [hrep a ha k hkm]
      constructor
      · intro h a ha
        obtain ⟨s, hs, rfl⟩ := (hmem a).1 ha
        rw [← hacc _ ha, ← hline s hs]
        exact h s hs
      · intro h s hs
        have ha : s.1 ∈ resolved := (hmem _).2 ⟨s, hs, rfl⟩
        rw [hline s hs, hacc _ ha]
        exact h _ ha
    have hAB := hiff.trans (pairs_valid_iff full resolved hnd kinds hlen).symm
    simp only [r2rError, hshape, hk, Bool.false_eq_true, ↓reduceIte]
    by_cases hA : ∀ s ∈ stages.map (fun s => (s.2, bindKinds resolved kinds s.1)),
        opAccepts usizeMax s.2 s.1.2.1 = true
    · rw [ite_eq_left hA, ite_eq_left (hAB.1 hA)]
      rfl
    · rw [ite_eq_right hA, ite_eq_right (mt hAB.2 hA)]
      rfl
  · intro listed bound h
    rw [hreq] at h
    simp only [Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨h1, h2⟩ := h
    subst h1 h2
    exact ⟨rfl, bindKinds_getElem resolved hnd kinds hlen⟩

theorem r2rRequest_and_prepare_refines_r2rErrorBounded (usizeMax : ℕ) (full : Coord N)
    (rawAxes : List ℤ) (shape : Option (List ℕ)) (kinds : List R2rKind)
    (resolved : List (Fin N)) (stages : List (Fin N × ℕ × ℕ × ℕ))
    (hres : resolveAxes N rawAxes = some resolved)
    (hperm : (stages.map Prod.fst).Perm resolved)
    (hline : ∀ s ∈ stages, s.2.2.1 = full s.1)
    (hfold : ∀ s ∈ stages, checkedFoldLen usizeMax s.2 ≠ none) :
    r2rOutcome N usizeMax rawAxes shape kinds stages =
        r2rErrorBounded usizeMax full resolved shape kinds ∧
      ∀ listed bound, r2rRequestValidate N rawAxes shape kinds = .ok (listed, bound) →
        listed = resolved ∧ ∀ i (hi : i < resolved.length),
          bound resolved[i] = kinds[if kinds.length = 1 then 0 else i]? := by
  have hnd := resolveAxes_nodup N rawAxes resolved hres
  by_cases hshape : shape.isSome
  · refine ⟨by simp [r2rOutcome, r2rRequestValidate, r2rErrorBounded, hshape], ?_⟩
    intro listed bound h
    simp [r2rRequestValidate, hshape] at h
  by_cases hk : kinds.length ≠ 1 ∧ kinds.length ≠ resolved.length
  · refine ⟨by simp [r2rOutcome, r2rRequestValidate, r2rErrorBounded, hshape, hres, hk], ?_⟩
    intro listed bound h
    simp [r2rRequestValidate, hshape, hres, hk] at h
  have hlen : kinds.length = 1 ∨ kinds.length = resolved.length := by tauto
  have hreq : r2rRequestValidate N rawAxes shape kinds = .ok (resolved, bindKinds resolved kinds) := by
    simp [r2rRequestValidate, hshape, hres, hk]
  refine ⟨?_, ?_⟩
  · rw [r2rOutcome, hreq]
    dsimp only
    rw [r2rPrepareValidate_of_fold _ _ fun x hx => by
      obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hx
      exact hfold s hs]
    have hiff : (∀ s ∈ stages.map (fun s => (s.2, bindKinds resolved kinds s.1)),
        opAccepts usizeMax s.2 s.1.2.1 = true) ↔
        ∀ a ∈ resolved, ∃ k, bindKinds resolved kinds a = some k ∧
          k.ValidLen (full a) ∧ k.normalizationFactor (full a) ≤ usizeMax := by
      simp only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
      have hmem : ∀ a, a ∈ resolved ↔ ∃ s ∈ stages, s.1 = a := fun a => by
        rw [← hperm.mem_iff]; simp
      have hbound : ∀ a ∈ resolved, ∃ k ∈ kinds, bindKinds resolved kinds a = some k := by
        intro a ha
        obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
        rw [bindKinds_getElem resolved hnd kinds hlen i hi]
        have : (if kinds.length = 1 then 0 else i) < kinds.length := by
          split_ifs with h
          · omega
          · omega
        exact ⟨_, List.getElem_mem this, List.getElem?_eq_getElem this⟩
      have hacc : ∀ a ∈ resolved,
          (opAccepts usizeMax (bindKinds resolved kinds a) (full a) = true ↔
            ∃ k, bindKinds resolved kinds a = some k ∧ k.ValidLen (full a) ∧
              k.normalizationFactor (full a) ≤ usizeMax) := by
        intro a ha
        obtain ⟨k, hkm, hb⟩ := hbound a ha
        rw [hb, opAccepts, checkedLogicalDftLen_isSome_iff]
        constructor
        · intro h
          exact ⟨k, rfl, h.1, h.2⟩
        · rintro ⟨k', hbind, hvalid, hrep⟩
          have heq : k = k' := Option.some.inj hbind
          subst k'
          exact ⟨hvalid, hrep⟩
      constructor
      · intro h a ha
        obtain ⟨s, hs, rfl⟩ := (hmem a).1 ha
        rw [← hacc _ ha, ← hline s hs]
        exact h s hs
      · intro h s hs
        have ha : s.1 ∈ resolved := (hmem _).2 ⟨s, hs, rfl⟩
        rw [hline s hs, hacc _ ha]
        exact h _ ha
    have hAB := hiff.trans (pairs_valid_bounded_iff usizeMax full resolved hnd kinds hlen).symm
    simp only [r2rErrorBounded, hshape, hk, Bool.false_eq_true, ↓reduceIte]
    by_cases hA : ∀ s ∈ stages.map (fun s => (s.2, bindKinds resolved kinds s.1)),
        opAccepts usizeMax s.2 s.1.2.1 = true
    · rw [ite_eq_left hA, ite_eq_left (hAB.1 hA)]
      rfl
    · rw [ite_eq_right hA, ite_eq_right (mt hAB.2 hA)]
      rfl
  · intro listed bound h
    rw [hreq] at h
    simp only [Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨h1, h2⟩ := h
    subst h1 h2
    exact ⟨rfl, bindKinds_getElem resolved hnd kinds hlen⟩

theorem r2rPrepareValidate_fold_failure_precedes_later_invalid_shape :
    r2rPrepareValidate 7 [((3, 3, 1), some .dctII), ((1, 4, 1), some .dctII)] = some .foldLen ∧
    r2rPrepareValidate 7 [((1, 4, 1), some .dctII)] = some .invalidShape ∧
    checkedFoldLen 7 (1, 4, 1) ≠ none ∧ opAccepts 7 (some .dctII) 4 = false := by
  decide

/-- Same-type plans route over a permutation of the resolved axes. -/
theorem sameType_stage_axes_perm {M : ℕ} [NeZero N] (hMN : M < N)
    (input : DistributedFftRoute.StageLayout N M) (hcan : DistributedFftRoute.Canonical input)
    (resolved : List (Fin N)) (hnd : resolved.Nodup) (hne : resolved ≠ []) (n : ℕ) (pd : Bool) :
    ∃ parts, DistributedFftRoute.unifiedBuildRoute input resolved hne none n pd = some parts ∧
      (parts.stages.map DistributedFftRoute.RouteStage.axis).Perm resolved := by
  obtain ⟨parts, hp, hmap, -⟩ :=
    DistributedFftRoute.unifiedBuildRoute_sameType hMN input hcan resolved hne n pd
  exact ⟨parts, hp, hmap ▸ DistributedFftRoute.transverse_perm_none resolved hnd⟩

/-- The hypotheses are satisfiable: listed axes `[1, 0]` route ascending, DCT-I on the
three-point axis and DCT-II on the two-point axis are accepted. -/
theorem r2rOutcome_witness :
    resolveAxes 2 [1, 0] = some [1, 0] ∧
      r2rOutcome 2 (2 ^ 64 - 1) [1, 0] none [.dctI, .dctII] [(0, 1, 2, 1), (1, 1, 3, 1)] = none := by
  decide

end PencilSpec.Algorithm.R2rRequest
