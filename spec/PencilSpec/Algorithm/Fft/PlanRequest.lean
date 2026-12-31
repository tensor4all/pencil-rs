import PencilSpec.Algorithm.Fft.R2rRequest
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute

/-! The rank-local part of the plan constructors: `resolve_request` and `resolve_axes`
(`crates/pencil-fft/src/distributed/unified.rs`), the request resolution of `MpiFftPlan::r2rn` and
`MpiFftPlan::dhtn` (`crates/pencil-fft/src/distributed/unified/r2r_stage.rs`), and the geometry
checks of `build_route_ordered` (`crates/pencil-fft/src/distributed.rs`). -/
namespace PencilSpec.Algorithm.Fft.PlanRequest

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft
open DistributedFftRoute.StageRoute (StageLayout)
open DistributedFftRoute.UnifiedBuildRoute (RouteParts unifiedBuildRoute)
open DistributedFftRoute.RouteExecution (bindKinds bindKinds_getElem orientationOf)
open DistributedFftRoute.StorageRoute
open R2rRequest (r2rRequestValidate dhtRequestValidate)

variable {N M n : ℕ}

/-- The constructor and its options, without axes and shape. -/
inductive Family where
  | fftn (norm : FftNorm)
  | rfftn (norm : FftNorm)
  | irfftn (norm : FftNorm)
  | r2rn (kinds : List R2rKind) (norm : R2rNorm)
  | dhtn (norm : R2rNorm)

/-- `Request`: the listed axes, the transform on them and the logical real length. -/
structure Request (N : ℕ) where
  listed : List (Fin N)
  transform : Transform N
  full : Coord N

/-- `resolve_axes`: the shape is refused before the axes are read. -/
def resolveAxesNoShape (N : ℕ) (axes : List ℤ) (shape : Option (List ℕ)) :
    Except Error (List (Fin N)) :=
  if shape.isSome then .error .unsupported
  else match resolveAxes N axes with
    | none => .error .invalidAxes
    | some listed => .ok listed

/-- `resolve_request` and the R2R/DHT request resolution of `MpiFftPlan::r2rn` / `MpiFftPlan::dhtn`
on the input extents `global`. -/
def resolveRequest (global : Coord N) (axes : List ℤ) (shape : Option (List ℕ)) :
    Family → Except Error (Request N)
  | .fftn norm => (resolveAxesNoShape N axes shape).map fun l => ⟨l, .c2c norm, global⟩
  | .rfftn norm => (resolveAxesNoShape N axes shape).bind fun l =>
      match l.getLast? with
      | none => .error .invalidDimensions
      | some a => .ok ⟨l, .r2c a norm, global⟩
  | .irfftn norm => (resolveAxesNoShape N axes none).bind fun l =>
      match l.getLast? with
      | none => .error .invalidDimensions
      | some a =>
        match shape with
        | none => .error .invalidShape
        | some lengths =>
          match lengths.getLast? with
          | none => .error .invalidShape
          | some real =>
            if lengths.length ≠ l.length ∨ real = 0 then .error .invalidShape
            else if ((lengths.dropLast.zip l).any fun q => q.1 != global q.2) ∨
                real / 2 + 1 ≠ global a then .error .unsupported
            else .ok ⟨l, .c2r a norm, Function.update global a real⟩
  | .r2rn kinds norm => (r2rRequestValidate N axes shape kinds).map fun r =>
      ⟨r.1, .r2r (fun a => (r.2 a).getD .dctI) norm, global⟩
  | .dhtn norm => (resolveAxesNoShape N axes shape).map fun l => ⟨l, .dht norm, global⟩

/-- The kinds of an R2R constructor; the other families have none. -/
def Family.kinds : Family → List R2rKind
  | .r2rn kinds _ => kinds
  | _ => []

lemma resolveAxesNoShape_ok {axes : List ℤ} {shape : Option (List ℕ)} {l : List (Fin N)}
    (h : resolveAxesNoShape N axes shape = .ok l) : shape = none ∧ resolveAxes N axes = some l := by
  unfold resolveAxesNoShape at h
  split_ifs at h with hs
  cases hr : resolveAxes N axes with
  | none => simp [hr] at h
  | some l' =>
    simp only [hr, Except.ok.injEq] at h
    exact ⟨by simpa using hs, by rw [h]⟩

/-- The plan of a resolved request. -/
def Request.plan (q : Request N) (nd : q.listed.Nodup) (ne : q.listed ≠ []) (extra : List ℕ) :
    Plan N := ⟨q.full, q.listed, nd, ne, q.transform, extra⟩

/-- **An accepted request is valid**, once the R2R length check of `build_core` (`check_stage_lengths`) passed. -/
theorem resolveRequest_valid (global : Coord N) (axes : List ℤ) (shape : Option (List ℕ))
    (family : Family) (extra : List ℕ) (q : Request N) (pos : ∀ a, 0 < global a)
    (ok : resolveRequest global axes shape family = .ok q) (ne : q.listed ≠ [])
    (lens : ∀ kind norm, q.transform = .r2r kind norm → ∀ a ∈ q.listed,
      (kind a).ValidLen (q.full a)) :
    ∃ nd : q.listed.Nodup,
      let p := q.plan nd ne extra
      (∀ a, 0 < p.full a) ∧ ValidRequest p axes shape family.kinds ∧ p.endpoint .forward =
        global := by
  cases family with
  | fftn norm | dhtn norm =>
    simp only [resolveRequest] at ok
    cases hl : resolveAxesNoShape N axes shape with
    | error => simp [hl, Except.map] at ok
    | ok l =>
      simp only [hl, Except.map, Except.ok.injEq] at ok
      subst ok
      obtain ⟨hs, hr⟩ := resolveAxesNoShape_ok hl
      exact ⟨resolveAxes_nodup N axes l hr, pos, ⟨hr, hs⟩, rfl⟩
  | rfftn norm =>
    simp only [resolveRequest] at ok
    cases hl : resolveAxesNoShape N axes shape with
    | error => simp [hl, Except.bind] at ok
    | ok l =>
      obtain ⟨hs, hr⟩ := resolveAxesNoShape_ok hl
      cases ha : l.getLast? with
      | none => simp [hl, Except.bind, ha] at ok
      | some a =>
        simp only [hl, Except.bind, ha, Except.ok.injEq] at ok
        subst ok
        have last : a = l.getLast ne := by
          rw [List.getLast?_eq_some_getLast ne] at ha; exact (Option.some.inj ha).symm
        refine ⟨resolveAxes_nodup N axes l hr, pos, ⟨hr, hs, l, ne, hr, last, pos a, fun b => ?_⟩,
            rfl⟩
        by_cases h : b = a <;> simp [Plan.endpoint, Request.plan, Transform.realAxis,
          Transform.direction, h]
  | irfftn norm =>
    simp only [resolveRequest] at ok
    cases hl : resolveAxesNoShape N axes none with
    | error => simp [hl, Except.bind] at ok
    | ok l =>
      obtain ⟨-, hr⟩ := resolveAxesNoShape_ok hl
      simp only [hl, Except.bind] at ok
      split at ok
      · cases ok
      rename_i a ha
      split at ok
      · cases ok
      rename_i lengths
      split at ok
      · cases ok
      rename_i real hreal
      split_ifs at ok with h1 h2
      simp only [Except.ok.injEq] at ok
      subst ok
      simp only [not_or, not_not] at h1 h2
      obtain ⟨hlen, real0⟩ := h1
      obtain ⟨htrans, half⟩ := h2
      have nd := resolveAxes_nodup N axes l hr
      have last : a = l.getLast ne := by
        rw [List.getLast?_eq_some_getLast ne] at ha; exact (Option.some.inj ha).symm
      have nel : lengths ≠ [] := by rintro rfl; simp at hreal
      have rlast : lengths.getLast nel = real := by
        rw [List.getLast?_eq_some_getLast nel] at hreal; exact Option.some.inj hreal
      have fwd : (Request.plan ⟨l, .c2r a norm, Function.update global a real⟩ nd ne extra).endpoint
          .forward = global := by
        funext b
        by_cases h : b = a
        · subst h
          simp [Plan.endpoint, Request.plan, Transform.realAxis, Transform.direction,
            halfSpectrumLen, half]
        · simp [Plan.endpoint, Request.plan, Transform.realAxis, Transform.direction, h]
      have inv : (Request.plan ⟨l, .c2r a norm, Function.update global a real⟩ nd ne extra).endpoint
          .inverse = Function.update global a real := rfl
      refine ⟨nd, fun b => ?_, ⟨hr, l, lengths, ne, hr, last, rfl, hlen, fun i hi => ?_,
        fun b => ?_⟩,
        fwd⟩
      · show 0 < Function.update global a real b
        by_cases h : b = a
        · subst h; simpa using Nat.pos_of_ne_zero real0
        · simpa [h] using pos b
      · dsimp only
        rw [fwd]
        split_ifs with hi'
        · have e1 : lengths[i]'(hlen.symm ▸ hi) = real := by
            rw [← rlast, List.getLast_eq_getElem]; congr 1; omega
          have e2 : l[i] = a := by rw [last, List.getLast_eq_getElem]; congr 1; omega
          rw [e1, e2]
          exact ⟨Nat.pos_of_ne_zero real0, half.symm⟩
        · have hi1 : i < lengths.dropLast.length := by rw [List.length_dropLast]; omega
          have := List.any_eq_false.mp (Bool.not_eq_true _ ▸ htrans)
            (lengths.dropLast[i], l[i]) (List.mem_iff_getElem.mpr
              ⟨i, by rw [List.length_zip]; omega, List.getElem_zip⟩)
          simpa using this
      · rw [inv, fwd]
        by_cases h : b = a
        · subst h
          rw [ite_eq_left rfl, Function.update_self, ← rlast, List.getLast_eq_getElem]
          congr 1; omega
        · rw [ite_eq_right h, Function.update_of_ne h]
  | r2rn kinds norm =>
    simp only [resolveRequest] at ok
    cases hv : r2rRequestValidate N axes shape kinds with
    | error => simp [hv, Except.map] at ok
    | ok l =>
      simp only [hv, Except.map, Except.ok.injEq] at ok
      subst ok
      unfold r2rRequestValidate at hv
      split_ifs at hv with hs
      cases hr : resolveAxes N axes with
      | none => simp [hr] at hv
      | some l' =>
        simp only [hr] at hv
        split_ifs at hv with hk
        simp only [Except.ok.injEq] at hv
        subst hv
        have nd := resolveAxes_nodup N axes l' hr
        have hlen : kinds.length = 1 ∨ kinds.length = l'.length := by tauto
        refine ⟨nd, pos, ⟨hr, by simpa using hs, hlen, fun i => ?_, lens _ _ rfl⟩, rfl⟩
        have hi : i.val < l'.length := i.isLt
        have lt : (if kinds.length = 1 then 0 else i.val) < kinds.length := by split_ifs <;> omega
        show kinds[_]? = some ((bindKinds l' kinds l'[i.val]).getD .dctI)
        rw [bindKinds_getElem l' nd kinds hlen i.val hi, List.getElem?_eq_getElem lt]
        exact List.getElem?_eq_getElem lt

/-! ## Rejected requests -/

/-- The first error of a standalone C2R shape is that of the specification. -/
theorem resolveRequest_c2rShapeError (global : Coord N) (axes : List ℤ) (shape : Option (List ℕ))
    (norm : FftNorm) (l : List (Fin N)) (hr : resolveAxes N axes = some l) (ne : l ≠ []) :
    (match resolveRequest global axes shape (.irfftn norm) with
      | .ok _ => none
      | .error e => some e) = c2rShapeError global l shape := by
  have hl : resolveAxesNoShape N axes none = .ok l := by simp [resolveAxesNoShape, hr]
  have ha := List.getLast?_eq_some_getLast ne
  simp only [resolveRequest, hl, Except.bind, ha]
  cases shape with
  | none => simp [c2rShapeError]
  | some lengths =>
    simp only [c2rShapeError, ha]
    cases hreal : lengths.getLast? with
    | none => simp
    | some real =>
      simp only [Option.getD_some]
      by_cases h1 : lengths.length ≠ l.length ∨ real = 0
      · simp [h1]
      · have hlen : lengths.length = l.length := by tauto
        have trans : (((lengths.dropLast.zip l).any fun q => q.1 != global q.2) = true) ↔
            lengths.dropLast ≠ l.dropLast.map global := by
          rw [List.any_eq_true]
          constructor
          · rintro ⟨⟨u, a⟩, hm, hu⟩ eq
            obtain ⟨i, hi, he⟩ := List.mem_iff_getElem.mp hm
            rw [List.getElem_zip, Prod.mk.injEq] at he
            rw [List.length_zip, List.length_dropLast] at hi
            obtain ⟨rfl, rfl⟩ := he
            have := congrArg (·[i]?) eq
            simp only [List.getElem?_map] at this
            rw [List.getElem?_eq_getElem (by rw [List.length_dropLast]; omega),
              List.getElem?_eq_getElem (by rw [List.length_dropLast]; omega)] at this
            simp [List.getElem_dropLast] at this hu
            exact hu this
          · intro neq
            by_contra none
            apply neq
            refine List.ext_getElem (by simp [hlen]) fun i h1 h2 => ?_
            rw [List.length_dropLast] at h1
            by_contra bad
            refine none ⟨(lengths.dropLast[i]'(by rw [List.length_dropLast]; omega),
                l[i]'(by omega)),
              List.mem_iff_getElem.mpr ⟨i, by rw [List.length_zip, List.length_dropLast]; omega,
                List.getElem_zip⟩, ?_⟩
            simpa [List.getElem_dropLast] using bad
        simp only [h1, ite_false, trans, halfSpectrumLen]
        by_cases h2 : lengths.dropLast ≠ l.dropLast.map global ∨ real / 2 + 1 ≠ global
            (l.getLast ne)
        · simp only [h2, ite_true]
        · simp only [h2, ite_false]

/-- The geometry checks of `build_route_ordered`, in order, before it reads the axes. -/
def geometryError (input : StageLayout N M) : Option Error :=
  if N < 2 ∨ M = 0 ∨ N ≤ M then some .invalidDimensions
  else if ∃ a, input.shape a = 0 then some .zeroGlobalExtent
  else if input.perm ≠ Equiv.refl _ ∨ ∃ t, (input.decomp t).val ≠ N - M + t.val then
    some .invalidInputLayout
  else none

theorem geometryError_eq_inputError (topo : ℕ) (P : Pencil N M) :
    geometryError (layoutOf P) = inputError (specLayout topo P) := by
  have dims : (N < 2 ∨ M = 0 ∨ N ≤ M) ↔ (M = 0 ∨ N ≤ M) := by omega
  have canon : ((layoutOf P).perm ≠ Equiv.refl _ ∨
      ∃ t, ((layoutOf P).decomp t).val ≠ N - M + t.val) ↔
      ¬ Canonical (specLayout topo P) := by
    simp only [layoutOf, Canonical, specLayout, Pencil.toPencilDist, not_and_or, not_forall, ne_eq]
  classical
  have zero : (∃ a, (layoutOf P).shape a = 0) ↔ ∃ a, (specLayout topo P).dist.globalShape a = 0 :=
    Iff.rfl
  unfold geometryError inputError
  by_cases h1 : M = 0 ∨ N ≤ M
  · rw [ite_eq_left (dims.mpr h1), ite_eq_left h1]
  rw [ite_eq_right (mt dims.mp h1), ite_eq_right h1]
  by_cases h2 : ∃ a, (layoutOf P).shape a = 0
  · rw [ite_eq_left h2, ite_eq_left (zero.mp h2)]
  rw [ite_eq_right h2, ite_eq_right (mt zero.mpr h2)]
  by_cases h3 : Canonical (specLayout topo P)
  · rw [ite_eq_right (mt canon.mp (not_not.mpr h3)), ite_eq_right (not_not.mpr h3)]
  · rw [ite_eq_left (canon.mpr h3), ite_eq_left h3]

/-- An accepted geometry is the canonical input layout that the route theorems assume. -/
theorem geometryError_none (input : StageLayout N M) (h : geometryError input = none) :
    0 < M ∧ M < N ∧ (∀ a, 0 < input.shape a) ∧
      DistributedFftRoute.StageRoute.Canonical input := by
  unfold geometryError at h
  split_ifs at h with h1 h2 h3
  simp only [not_or, not_exists, not_not] at h1 h2 h3
  exact ⟨by omega, by omega, fun a => Nat.pos_of_ne_zero (h2 a), h3.1, h3.2⟩

end PencilSpec.Algorithm.Fft.PlanRequest
