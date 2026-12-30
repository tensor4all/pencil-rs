import Aeneas
import PencilSpec.Algorithm.Fft.PlanBuild
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Axis
import PencilSpec.Impl.Fft.FftRoute.R2rAndDht
import PencilSpec.Impl.Fft.FftRoute.Words

/-! Refinement of the request resolution of the plan constructors (`resolve_axes`,
`resolve_request` and `real_same_axes`, `crates/pencil-fft/src/distributed/unified.rs` and
`unified/r2r_stage.rs`) to `Algorithm.Fft.PlanRequest`, `Algorithm.Fft.R2rRequest` and
`PlanBuild.Call.resolve`. -/
namespace PencilSpec.Impl.Fft.FftRoute.Request

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Spec.Fft.Dft (R2rKind)
open PencilSpec.Spec.Fft.FftApi (FftNorm R2rNorm)
open PencilSpec.Spec.Fft.DistributedFft (Error Coord Transform Engine Provider)
open PencilSpec.Algorithm.Fft.PlanRequest (Request Family resolveAxesNoShape resolveRequest)
open PencilSpec.Algorithm.Fft.R2rRequest (r2rRequestValidate dhtRequestValidate)
open FftRoute.Axis (ResolveFailure)
open FftRoute.R2rAndDht (kvals)
open FftRoute.Words (SpecOf)

variable {N M : ℕ}

/-! ## Shared vocabulary -/

/-- The public error a wrapper returns for a kernel error, as `Spec` names it: `resolve_axes`
(`InvalidAxes`, `DuplicateAxes`, `Unsupported`), `resolve_request` (`InvalidDimensions`,
`InvalidShape`, `Unsupported`), `real_same_axes` (`InvalidKinds`) and `map_route_error`
(`distributed.rs`) for the route checks. Error-mapping glue. -/
def kernelError : RouteKernelError → PencilSpec.Spec.Fft.DistributedFft.Error
  | .InvalidAxis _ | .DuplicateAxis _ => .invalidAxes
  | .PaddedShape => .unsupported
  | .InvalidShape => .invalidShape
  | .InvalidDimensions => .invalidDimensions
  | .InvalidKinds _ _ => .invalidKinds
  | .ZeroGlobalExtent _ => .zeroGlobalExtent
  | .InvalidInputLayout => .invalidInputLayout
  | _ => .otherPreflight

/-- The constructor family of an FFT plan: `fftn` without an orientation, `rfftn` for R2C and
`irfftn` for C2R. -/
def fftFamily (o : Option Orientation) (norm : FftNorm) : Family :=
  match o with
  | none => .fftn norm
  | some .R2c => .rfftn norm
  | some .C2r => .irfftn norm

/-- The real boundary a model request records: none for a complex plan, otherwise the
orientation, the real axis and the real length. -/
def boundaryOf (q : Request N) : Option (Orientation × ℕ × ℕ) :=
  match q.transform with
  | .r2c a _ => some (.R2c, a.val, q.full a)
  | .c2r a _ => some (.C2r, a.val, q.full a)
  | _ => none

/-- The values of a kernel boundary. -/
def boundaryVals (b : Option RequestedBoundary) : Option (Orientation × ℕ × ℕ) :=
  b.map fun b => (b.orientation, b.axis.val, b.n.val)

/-- The operation of each axis of an R2R or DHT request: `none` for an axis that is not listed,
`some (some kind)` for an R2R axis and `some none` for a Hartley axis (`R2rOp`). -/
def opsOf (q : Request N) : List (Option (Option R2rKind)) :=
  List.ofFn fun a => if a ∈ q.listed then
    some (match q.transform with | .r2r kind _ => some (kind a) | _ => none) else none

/-! ## Kernel compositions of the wrappers -/

/-- `build_core`'s first local result (`unified.rs`): the family's request, then the caller's
engine argument, then `classify_engine` (`Broken` is `BrokenEngine`, the model's
`otherPreflight`; the other rejections are `Unsupported`). -/
def resolveAndClassify (req : Except PencilSpec.Spec.Fft.DistributedFft.Error (Request N))
    (engine : Except PencilSpec.Spec.Fft.DistributedFft.Error Engine)
    (classify : Engine → Result (core.result.Result BackendSpec EngineKernelError)) :
    Result (Except PencilSpec.Spec.Fft.DistributedFft.Error (Request N × BackendSpec)) :=
  match req with
  | .error e => ok (.error e)
  | .ok q =>
    match engine with
    | .error e => ok (.error e)
    | .ok eng => do
      let r ← classify eng
      match r with
      | .Ok s => ok (.ok (q, s))
      | .Err .Broken => ok (.error .otherPreflight)
      | .Err _ => ok (.error .unsupported)

/-! ## Helpers -/

private lemma returns_invalidAxes {f : ResolveFailure} {e : RouteKernelError}
    (h : f.Returns e) : kernelError e = .invalidAxes := by
  cases f <;> cases e <;> first | rfl | (simp [ResolveFailure.Returns] at h)

private lemma axes_err (rank : Std.Usize) (axes : Slice Std.Isize) (seen : Slice Bool)
    (out : Slice Std.Usize) (hmax : (rank.val : ℤ) ≤ Isize.max) (hseen : seen.length = rank.val)
    (hout : out.length = if axes.length = 0 then rank.val else axes.length)
    (hr : PencilSpec.Spec.Fft.FftApi.resolveAxes rank.val (axes.val.map (·.val)) = none) :
    ∃ e seen' out', resolve_request_axes rank false axes seen out = ok (.Err e, seen', out') ∧
      kernelError e = .invalidAxes ∧ ∃ f : ResolveFailure, f.Returns e := by
  obtain ⟨r, s', o', he, hs⟩ :=
    FftRoute.Axis.resolve_axes_into_refines_spec rank axes seen out hmax hseen hout
  simp only [hr] at hs
  obtain ⟨f, e, rfl, hf⟩ := hs
  exact ⟨e, s', o', by simp [resolve_request_axes, he], returns_invalidAxes hf, f, hf⟩

private lemma axes_ok (rank : Std.Usize) (axes : Slice Std.Isize) (seen : Slice Bool)
    (out : Slice Std.Usize) (hmax : (rank.val : ℤ) ≤ Isize.max) (hseen : seen.length = rank.val)
    (hout : out.length = if axes.length = 0 then rank.val else axes.length)
    {l : List (Fin rank.val)}
    (hr : PencilSpec.Spec.Fft.FftApi.resolveAxes rank.val (axes.val.map (·.val)) = some l) :
    ∃ seen' out', resolve_request_axes rank false axes seen out =
      ok (.Ok (if axes.length = 0 then rank else Slice.len axes), seen', out') ∧
      vals out' = l.map (·.val) := by
  obtain ⟨r, s', o', he, hs⟩ :=
    FftRoute.Axis.resolve_axes_into_refines_spec rank axes seen out hmax hseen hout
  simp only [hr] at hs
  obtain ⟨rfl, ho, -⟩ := hs
  exact ⟨s', o', by simp [resolve_request_axes, he], ho⟩

private lemma dht_mask (l : List (Fin N)) (listed : Slice Std.Usize) (mask : Slice Bool)
    (hl : vals listed = l.map (·.val)) (hm : mask.length = N) :
    ∃ m', assign_dht_axes listed mask = ok (.Ok (), m') ∧
      m'.val = List.ofFn fun a => decide (a ∈ l) := by
  obtain ⟨r, m', he, hs⟩ := FftRoute.R2rAndDht.assign_dht_axes_spec listed mask
  have hex : ¬ ∃ a ∈ vals listed, mask.length ≤ a := by
    rintro ⟨a, ha, hle⟩
    rw [hl] at ha
    obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha
    have := x.isLt
    omega
  rw [ite_eq_right_iff.mpr (fun h => absurd h hex)] at hs
  obtain ⟨rfl, hv⟩ := hs
  refine ⟨m', he, ?_⟩
  rw [hv, hm]
  apply List.ext_getElem (by simp)
  intro n h1 h2
  simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn, hl, List.mem_map,
    decide_eq_decide]
  exact ⟨fun ⟨b, hb, hbn⟩ => by subst hbn; exact hb, fun h => ⟨_, h, rfl⟩⟩

open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (bindKinds bindKinds_getElem) in
private lemma r2r_bound {axes : List ℤ} {shape : Option (List ℕ)} {kinds : List R2rKind}
    {l : List (Fin N)} {bound : Fin N → Option R2rKind}
    (h : r2rRequestValidate N axes shape kinds = .ok (l, bound)) :
    PencilSpec.Spec.Fft.FftApi.resolveAxes N axes = some l ∧
      ∀ a, (bound a).isSome ↔ a ∈ l := by
  unfold r2rRequestValidate at h
  split_ifs at h with hs
  cases hr : PencilSpec.Spec.Fft.FftApi.resolveAxes N axes with
  | none => simp [hr] at h
  | some l' =>
    simp only [hr] at h
    split_ifs at h with hk
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h)
    have nd := PencilSpec.Spec.Fft.FftApi.resolveAxes_nodup N axes l' hr
    have hlen : kinds.length = 1 ∨ kinds.length = l'.length := by tauto
    refine ⟨rfl, fun a => ⟨fun hb => ?_, fun ha => ?_⟩⟩
    · by_contra ha
      simp [bindKinds, List.idxOf?_eq_none_iff.mpr ha] at hb
    · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
      rw [bindKinds_getElem l' nd kinds hlen i hi]
      have : (if kinds.length = 1 then 0 else i) < kinds.length := by split_ifs <;> omega
      simp [List.getElem?_eq_getElem this]

private lemma r2r_ops (kinds : List R2rKind) (bound : Fin N → Option R2rKind)
    (kv : List (Option ℕ)) (hlen : kv.length = N)
    (hb : ∀ a : Fin N, ((kv[a.val]?).getD none).bind (kinds[·]?) = bound a)
    (hs : ∀ a : Fin N, ((kv[a.val]?).getD none).isSome → (bound a).isSome) :
    kv.map (·.bind (kinds[·]?)) = List.ofFn bound ∧
      kv.map (fun i => i.map fun i => kinds[i]?) = List.ofFn fun a => (bound a).map some := by
  refine ⟨List.ext_getElem (by simp [hlen]) fun n h1 h2 => ?_,
    List.ext_getElem (by simp [hlen]) fun n h1 h2 => ?_⟩
  · have hb' := hb ⟨n, by simpa using h2⟩
    simp only [List.getElem?_eq_getElem (show n < kv.length by simpa using h1),
      Option.getD_some] at hb'
    simp only [List.getElem_map, List.getElem_ofFn, ← hb']
  · have hn : n < N := by simpa using h2
    have hb' := hb ⟨n, hn⟩
    have hs' := hs ⟨n, hn⟩
    simp only [List.getElem?_eq_getElem (show n < kv.length by simpa using h1),
      Option.getD_some] at hb' hs'
    simp only [List.getElem_map, List.getElem_ofFn, ← hb']
    cases hx : kv[n] with
    | none => simp
    | some i =>
      rw [hx] at hs' hb'
      obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp (hs' rfl)
      simp only [Option.bind_some] at hb'
      simp [hb', hk]

open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (bindKinds) in
private lemma r2r_eq (axes : List ℤ) (shape : Option (List ℕ)) (kinds : List R2rKind) :
    r2rRequestValidate N axes shape kinds = (resolveAxesNoShape N axes shape).bind fun l =>
      if kinds.length ≠ 1 ∧ kinds.length ≠ l.length then .error .invalidKinds
      else .ok (l, bindKinds l kinds) := by
  unfold r2rRequestValidate resolveAxesNoShape
  split_ifs
  · rfl
  · cases PencilSpec.Spec.Fft.FftApi.resolveAxes N axes <;> rfl

private lemma dht_eq (axes : List ℤ) (shape : Option (List ℕ)) :
    dhtRequestValidate N axes shape =
      (resolveAxesNoShape N axes shape).map fun l a => decide (a ∈ l) := by
  unfold dhtRequestValidate resolveAxesNoShape
  split_ifs
  · rfl
  · cases PencilSpec.Spec.Fft.FftApi.resolveAxes N axes <;> rfl

private lemma vals_idx (s : Slice Std.Usize) (i : ℕ) (h : i < s.length) :
    (vals s)[i]? = some (s.val[i]'h).val := by
  simp only [vals, List.getElem?_map, List.getElem?_eq_getElem h, Option.map_some]

private lemma transverse_match_spec (shape listed global : Slice Std.Usize)
    (hne : 0 < shape.length) (hlen : shape.length ≤ listed.length)
    (hin : ∀ a ∈ vals listed, a < global.length) :
    transverse_match shape listed global ⦃ b => b = true ↔ ∀ j, j + 1 < shape.length →
      (vals shape)[j]? = ((vals listed)[j]?).bind ((vals global)[·]?) ⦄ := by
  wp_loop transverse_match transverse_match_loop
    measure (fun i : Std.Usize => shape.length - i.val)
    inv (fun i : Std.Usize => i.val < shape.length ∧ ∀ j < i.val,
      (vals shape)[j]? = ((vals listed)[j]?).bind ((vals global)[·]?))
  · rintro i ⟨hi, hpre⟩
    unfold transverse_match_loop.body
    wp_step_i shape i as i1 hi1
    wp_if_lt hlt | hge
    · wp_idx shape i as x hx
      wp_idx listed i as y hy
      have hyv : (vals listed)[i.val]? = some y.val := by rw [hy]; exact vals_idx _ _ _
      have hyg : y.val < global.length := hin _ (List.mem_of_getElem? hyv)
      wp_idx global y as z hz
      have hxv : (vals shape)[i.val]? = some x.val := by rw [hx]; exact vals_idx _ _ _
      have hzv : (vals global)[y.val]? = some z.val := by rw [hz]; exact vals_idx _ _ _
      by_cases hxz : x.val = z.val
      · simp only [usize_bne_false hxz, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp (hi1 ▸ hj) with hj | rfl
        · exact hpre j hj
        · rw [hxv, hyv, Option.bind_some, hzv, hxz]
      · simp only [usize_bne_true hxz, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff,
          not_forall]
        refine ⟨i.val, by omega, ?_⟩
        rw [hxv, hyv, Option.bind_some, hzv]
        simpa using hxz
    · wp_ok
      simp only [true_iff]
      exact fun j hj => hpre j (by omega)
  · exact ⟨hne, fun j hj => absurd hj (Nat.not_lt_zero _)⟩

private lemma transverse_iff (global : Coord N) (lengths : List ℕ) (l : List (Fin N))
    (hlen : lengths.length = l.length) :
    (∀ j, j + 1 < lengths.length →
      lengths[j]? = ((l.map (·.val))[j]?).bind ((List.ofFn global)[·]?)) ↔
      ¬ ((lengths.dropLast.zip l).any fun q => q.1 != global q.2) = true := by
  have hg : ∀ j (hj : j < l.length),
      ((l.map (·.val))[j]?).bind ((List.ofFn global)[·]?) = some (global l[j]) := by
    intro j hj
    simp [List.getElem?_eq_getElem hj, List.getElem?_ofFn, (l[j]).isLt]
  rw [List.any_eq_true]
  push Not
  constructor
  · rintro h ⟨u, a⟩ hm
    obtain ⟨j, hj, he⟩ := List.mem_iff_getElem.mp hm
    simp only [List.length_zip, List.length_dropLast] at hj
    rw [List.getElem_zip] at he
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
    have := h j (by omega)
    rw [hg j (by omega), List.getElem?_eq_getElem (by omega)] at this
    simp [List.getElem_dropLast, Option.some.inj this]
  · intro h j hj
    have := h (lengths.dropLast[j]'(by simp; omega), l[j]'(by omega))
      (List.mem_iff_getElem.mpr ⟨j, by simp; omega, List.getElem_zip⟩)
    rw [hg j (by omega), List.getElem?_eq_getElem (by omega)]
    simpa [List.getElem_dropLast] using this

private lemma r2c_boundary (global : Coord N) (norm : FftNorm) (axes : List ℤ) (l : List (Fin N))
    (listed globalS shape : Slice Std.Usize) (sp : Bool)
    (hr : PencilSpec.Spec.Fft.FftApi.resolveAxes N axes = some l)
    (hl : vals listed = l.map (·.val)) (hglobal : vals globalS = List.ofFn global) :
    request_boundary (some .R2c) listed sp shape globalS ⦃ r =>
      match resolveRequest global axes none (.rfftn norm) with
      | .ok q => q.listed = l ∧ ∃ b, r = .Ok b ∧ boundaryVals b = boundaryOf q
      | .error e => ∃ ke, r = .Err ke ∧ kernelError ke = e ⦄ := by
  have hrn : resolveAxesNoShape N axes none = .ok l := by simp [resolveAxesNoShape, hr]
  have hgl : globalS.length = N := by rw [← vals_length, hglobal, List.length_ofFn]
  have hll : listed.length = l.length := by rw [← vals_length, hl, List.length_map]
  unfold request_boundary
  simp only [resolveRequest, hrn, Except.bind, core.slice.Slice.is_empty, bind_ok]
  rcases List.eq_nil_or_concat l with rfl | ⟨L, a, h⟩
  · simp [show listed.length = 0 by simpa using hll, kernelError]
  · rw [List.concat_eq_append] at h
    subst h
    simp only [List.length_append, List.length_singleton] at hll
    have hne : listed.length ≠ 0 := by simp [hll]
    simp only [hne, decide_false, Bool.false_eq_true, ↓reduceIte, List.getLast?_concat]
    refine FftRoute.Step.all_below_cases listed (Slice.len globalS) _ _ (fun hall _ => ?_)
      (fun hex => ?_)
    · simp only [↓reduceIte]
      wp_bind (Usize.sub_spec (x := Slice.len listed) (y := 1#usize)
        (by rw [Slice.len_val, hll]; simp)) as i2 ⟨hi2, -⟩
      have hi2' : i2.val = L.length := by rw [hi2, Slice.len_val, hll]; simp
      wp_idx listed i2 as ax hax
      have haxv : ax.val = a.val := by
        have h1 : (vals listed)[i2.val]? = some ax.val := by rw [hax]; exact vals_idx _ _ _
        rw [hl, hi2'] at h1
        simpa using h1.symm
      wp_idx globalS ax as g hg
      have hgv : g.val = global a := by
        have h1 : (vals globalS)[ax.val]? = some g.val := by rw [hg]; exact vals_idx _ _ _
        rw [hglobal, haxv] at h1
        simpa [List.getElem?_ofFn, a.isLt] using h1.symm
      wp_ok
      exact ⟨trivial, _, rfl, by simp [boundaryVals, boundaryOf, haxv, hgv]⟩
    · exfalso
      obtain ⟨v, hv, hle⟩ := hex
      rw [hl] at hv
      obtain ⟨x, -, rfl⟩ := List.mem_map.1 hv
      have := x.isLt
      rw [Slice.len_val] at hle
      omega

private lemma c2r_boundary (global : Coord N) (norm : FftNorm) (axes : List ℤ)
    (rawShape : Option (List ℕ)) (l : List (Fin N)) (listed shape globalS : Slice Std.Usize)
    (hr : PencilSpec.Spec.Fft.FftApi.resolveAxes N axes = some l)
    (hl : vals listed = l.map (·.val)) (hshape : vals shape = rawShape.getD [])
    (hglobal : vals globalS = List.ofFn global) :
    request_boundary (some .C2r) listed rawShape.isSome shape globalS ⦃ r =>
      match resolveRequest global axes rawShape (.irfftn norm) with
      | .ok q => q.listed = l ∧ ∃ b, r = .Ok b ∧ boundaryVals b = boundaryOf q
      | .error e => ∃ ke, r = .Err ke ∧ kernelError ke = e ⦄ := by
  have hrn : resolveAxesNoShape N axes none = .ok l := by simp [resolveAxesNoShape, hr]
  have hgl : globalS.length = N := by rw [← vals_length, hglobal, List.length_ofFn]
  have hll : listed.length = l.length := by rw [← vals_length, hl, List.length_map]
  unfold request_boundary
  simp only [resolveRequest, hrn, Except.bind, core.slice.Slice.is_empty, bind_ok]
  rcases List.eq_nil_or_concat l with rfl | ⟨L, a, h⟩
  · simp [show listed.length = 0 by simpa using hll, kernelError]
  · rw [List.concat_eq_append] at h
    subst h
    simp only [List.length_append, List.length_singleton] at hll
    have hne : listed.length ≠ 0 := by simp [hll]
    simp only [hne, decide_false, Bool.false_eq_true, ↓reduceIte, List.getLast?_concat]
    refine FftRoute.Step.all_below_cases listed (Slice.len globalS) _ _ (fun hall _ => ?_)
      (fun hex => ?_)
    · simp only [↓reduceIte]
      wp_bind (Usize.sub_spec (x := Slice.len listed) (y := 1#usize)
        (by rw [Slice.len_val, hll]; simp)) as i2 ⟨hi2, -⟩
      have hi2' : i2.val = L.length := by rw [hi2, Slice.len_val, hll]; simp
      wp_idx listed i2 as ax hax
      have haxv : ax.val = a.val := by
        have h1 : (vals listed)[i2.val]? = some ax.val := by rw [hax]; exact vals_idx _ _ _
        rw [hl, hi2'] at h1
        simpa using h1.symm
      cases rawShape with
      | none => simp [kernelError]
      | some lengths =>
        simp only [Option.isSome_some, ↓reduceIte, Option.getD_some] at hshape ⊢
        have hsl : shape.length = lengths.length := by rw [← vals_length, hshape]
        rcases List.eq_nil_or_concat lengths with rfl | ⟨M, real, h⟩
        · simp [show shape.length = 0 by simpa using hsl, kernelError]
        · rw [List.concat_eq_append] at h
          subst h
          simp only [List.length_append, List.length_singleton] at hsl
          have hsne : shape.length ≠ 0 := by simp [hsl]
          simp only [hsne, decide_false, Bool.false_eq_true, ↓reduceIte, List.getLast?_concat]
          wp_bind (Usize.sub_spec (x := Slice.len shape) (y := 1#usize)
            (by rw [Slice.len_val, hsl]; simp)) as i4 ⟨hi4, -⟩
          have hi4' : i4.val = M.length := by rw [hi4, Slice.len_val, hsl]; simp
          wp_idx shape i4 as n hn
          have hnv : n.val = real := by
            have h1 : (vals shape)[i4.val]? = some n.val := by rw [hn]; exact vals_idx _ _ _
            rw [hshape, hi4'] at h1
            simpa using h1.symm
          by_cases hlen : M.length = L.length
          · have hlen' : shape.length = listed.length := by simp [hsl, hll, hlen]
            simp only [slice_len_eq_false hlen', Bool.false_eq_true, ↓reduceIte]
            by_cases hz : real = 0
            · simp [usize_eq_zero_iff, hnv, hz, kernelError]
            · simp only [usize_eq_zero_iff, hnv, hz, ↓reduceIte, List.length_append,
                List.length_singleton, hlen, ne_eq, not_true_eq_false, or_self, ↓reduceIte,
                List.dropLast_concat]
              wp_bind (transverse_match_spec shape listed globalS (by omega) (by omega)
                (by simpa [hgl] using hall)) => b hb
              have htr := transverse_iff global (M ++ [real]) (L ++ [a])
                (by simp [hlen])
              simp only [List.dropLast_concat] at htr
              rw [← hshape, ← hl, ← hglobal, vals_length, ← hb] at htr
              cases b
              · have hany : ((M.zip (L ++ [a])).any fun q => q.1 != global q.2) = true := by
                  simpa using htr
                simp [hany, kernelError]
              · have hany : ((M.zip (L ++ [a])).any fun q => q.1 != global q.2) = false := by
                  simpa using htr
                simp only [↓reduceIte, hany, Bool.false_eq_true, false_or]
                obtain ⟨h7, hh, hh7⟩ := FftRoute.Axis.half_spectrum_len_refines_spec n
                apply wp_bind_ok hh
                wp_idx globalS ax as g hg
                have hgv : g.val = global a := by
                  have h1 : (vals globalS)[ax.val]? = some g.val := by rw [hg]; exact vals_idx _ _ _
                  rw [hglobal, haxv] at h1
                  simpa [List.getElem?_ofFn, a.isLt] using h1.symm
                simp only [PencilSpec.Spec.Fft.FftApi.halfSpectrumLen, hnv] at hh7
                by_cases hhalf : real / 2 + 1 = global a
                · simp only [usize_bne_false (x := h7) (y := g) (by omega), Bool.false_eq_true,
                    ↓reduceIte, hhalf, not_true_eq_false, WP.spec_ok]
                  exact ⟨trivial, _, rfl, by simp [boundaryVals, boundaryOf, haxv, hnv]⟩
                · simp [usize_bne_true (x := h7) (y := g) (by omega), hhalf, kernelError]
          · have hlen' : shape.length ≠ listed.length := by simp [hsl, hll, hlen]
            simp [slice_len_ne_true hlen', hlen, kernelError]
    · exfalso
      obtain ⟨v, hv, hle⟩ := hex
      rw [hl] at hv
      obtain ⟨x, -, rfl⟩ := List.mem_map.1 hv
      have := x.isLt
      rw [Slice.len_val] at hle
      omega

private lemma request_boundary_total (o : Option Orientation) (listed : Slice Std.Usize)
    (sp : Bool) (shape global : Slice Std.Usize) :
    request_boundary o listed sp shape global ⦃ _ => True ⦄ := by
  unfold request_boundary
  cases o with
  | none => wp_ok
  | some or =>
    simp only [core.slice.Slice.is_empty, bind_ok]
    by_cases h0 : listed.length = 0
    · simp [h0]
    simp only [h0, decide_false, Bool.false_eq_true, ↓reduceIte]
    refine FftRoute.Step.all_below_cases listed (Slice.len global) _ _ (fun hall _ => ?_)
      (fun _ => by simp)
    simp only [↓reduceIte]
    wp_bind (Usize.sub_spec (x := Slice.len listed) (y := 1#usize)
      (by simpa [Nat.one_le_iff_ne_zero] using h0)) as i2 ⟨hi2, -⟩
    have hi2' : i2.val = listed.length - 1 := by simpa using hi2
    wp_idx listed i2 as ax hax
    have hax' : ax.val < global.length := by
      have := hall ax.val (by rw [hax, vals]; exact List.mem_map_of_mem (List.getElem_mem _))
      simpa using this
    cases or with
    | R2c =>
      wp_idx global ax as g -
      wp_ok
    | C2r =>
      cases sp
      · simp
      by_cases h1 : shape.length = 0
      · simp [h1]
      simp only [h1, decide_false, Bool.false_eq_true, ↓reduceIte]
      wp_bind (Usize.sub_spec (x := Slice.len shape) (y := 1#usize)
        (by simpa [Nat.one_le_iff_ne_zero] using h1)) as i4 ⟨hi4, -⟩
      have hi4' : i4.val = shape.length - 1 := by simpa using hi4
      wp_idx shape i4 as n -
      by_cases hlen : shape.length = listed.length
      · simp only [slice_len_eq_false hlen, Bool.false_eq_true, ↓reduceIte]
        split
        · wp_ok
        wp_bind (transverse_match_spec shape listed global (by omega) (by omega)
          (fun a ha => by simpa using hall a ha)) as b -
        cases b
        · simp
        obtain ⟨h7, hh, -⟩ := FftRoute.Axis.half_spectrum_len_refines_spec n
        simp only [↓reduceIte]
        apply wp_bind_ok hh
        wp_idx global ax as g -
        split <;> wp_ok
      · simp [slice_len_ne_true hlen]

/-! ## Coverage finals (#445) -/

/-- `resolve_axes`: a present shape is `PaddedShape` before any axis is read (the wrapper's
`Unsupported`), whatever `out` holds (the wrapper passes an empty one); otherwise `resolve_axes_into`, which on `rank = N ≤ isize::MAX` returns
`resolveAxes`'s listed axes or the first invalid or repeated axis. -/
theorem resolve_request_axes_resolveAxesNoShape_final (rank : Std.Usize) (shapePresent : Bool)
    (shape : Option (List ℕ)) (axes : Slice Std.Isize) (seen : Slice Bool) (out : Slice Std.Usize)
    (hrank : rank.val = N) (hmax : (N : ℤ) ≤ Isize.max) (hshape : shapePresent = shape.isSome)
    (hseen : seen.length = N)
    (hout : shapePresent = false → out.length = if axes.length = 0 then N else axes.length) :
    ∃ r seen' out', resolve_request_axes rank shapePresent axes seen out = ok (r, seen', out') ∧
      match resolveAxesNoShape N (axes.val.map (·.val)) shape with
      | .ok l => r = .Ok (if axes.length = 0 then rank else Slice.len axes) ∧
          vals out' = l.map (·.val)
      | .error e => ∃ ke, r = .Err ke ∧ kernelError ke = e ∧
          (ke = .PaddedShape ∨ ∃ f : ResolveFailure, f.Returns ke) := by
  subst hrank
  cases shape with
  | some s =>
    subst hshape
    refine ⟨.Err .PaddedShape, seen, out, by simp [resolve_request_axes], ?_⟩
    simp [resolveAxesNoShape, kernelError]
  | none =>
    subst hshape
    cases hr : PencilSpec.Spec.Fft.FftApi.resolveAxes rank.val (axes.val.map (·.val)) with
    | none =>
      obtain ⟨e, s', o', he, hke, f, hf⟩ := axes_err rank axes seen out hmax hseen (hout rfl) hr
      refine ⟨_, s', o', he, ?_⟩
      simp only [resolveAxesNoShape, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, hr]
      exact ⟨e, rfl, hke, .inr ⟨f, hf⟩⟩
    | some l =>
      obtain ⟨s', o', he, ho⟩ := axes_ok rank axes seen out hmax hseen (hout rfl) hr
      refine ⟨_, s', o', he, ?_⟩
      simp only [resolveAxesNoShape, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, hr]
      exact ⟨trivial, ho⟩

private lemma r2rn_core (kinds : List R2rKind) (rank : Std.Usize)
    (shape : Option (List ℕ)) (axes : Slice Std.Isize) (seen : Slice Bool)
    (listed : Slice Std.Usize) (kindsLen : Std.Usize) (kindOut : Slice (Option Std.Usize))
    (hrank : rank.val = N) (hmax : (N : ℤ) ≤ Isize.max) (hseen : seen.length = N)
    (hlisted : shape.isSome = false → listed.length = if axes.length = 0 then N else axes.length)
    (hk : kindsLen.val = kinds.length) (hko : kindOut.length = N) :
    ∃ r seen' out', resolve_request_axes rank shape.isSome axes seen listed = ok (r, seen', out') ∧
      ∃ rk ko, assign_r2r_kind_indices out' kindsLen kindOut = ok (rk, ko) ∧
      match r2rRequestValidate N (axes.val.map (·.val)) shape kinds with
      | .ok (_, bound) => (∃ c, r = .Ok c) ∧ rk = .Ok () ∧
          (kvals ko).map (·.bind (kinds[·]?)) = List.ofFn bound ∧
          (kvals ko).map (fun i => i.map fun i => kinds[i]?) = List.ofFn fun a => (bound a).map some
      | .error e => ∃ ke, kernelError ke = e ∧ (r = .Err ke ∨ ((∃ c, r = .Ok c) ∧ rk = .Err ke)) := by
  subst hrank
  obtain ⟨r, s', o', he, hm⟩ := resolve_request_axes_resolveAxesNoShape_final rank shape.isSome
    shape axes seen listed rfl hmax rfl hseen hlisted
  obtain ⟨rk, ko, hkk, -⟩ := FftRoute.R2rAndDht.assign_r2r_kind_indices_spec o' kindsLen kindOut
  refine ⟨r, s', o', he, rk, ko, hkk, ?_⟩
  rw [r2r_eq]
  cases hv : resolveAxesNoShape rank.val (axes.val.map (·.val)) shape with
  | error e =>
    simp only [hv] at hm
    obtain ⟨ke, rfl, hke, -⟩ := hm
    exact ⟨ke, hke, .inl rfl⟩
  | ok l =>
    simp only [hv] at hm
    obtain ⟨hrok, hl⟩ := hm
    obtain ⟨rfl, hr⟩ := PencilSpec.Algorithm.Fft.PlanRequest.resolveAxesNoShape_ok hv
    obtain ⟨rk', ko', he2, hs2⟩ := FftRoute.R2rAndDht.assign_r2r_kind_indices_refines_r2rRequest
      (axes.val.map (·.val)) kinds l o' kindsLen kindOut hr hl hk hko
    rw [hkk, ok.injEq, Prod.mk.injEq] at he2
    obtain ⟨rfl, rfl⟩ := he2
    rw [← hv, ← r2r_eq]
    revert hs2
    cases hv2 : r2rRequestValidate rank.val (axes.val.map (·.val)) none kinds with
    | error e =>
      rintro ⟨rfl, rfl, -⟩
      exact ⟨_, rfl, .inr ⟨⟨_, hrok⟩, rfl⟩⟩
    | ok p =>
      obtain ⟨l2, bound⟩ := p
      rintro ⟨rfl, hol, -, hrest, hb⟩
      obtain ⟨hr2, hiff⟩ := r2r_bound hv2
      rw [hr] at hr2
      obtain rfl := Option.some.inj hr2
      exact ⟨⟨_, hrok⟩, rfl, r2r_ops kinds bound _ (by simpa [kvals] using hol) hb fun a ha => by
        rw [hiff]
        by_cases hm : a.val ∈ vals o'
        · rw [hl] at hm
          obtain ⟨b, hb, hba⟩ := List.mem_map.1 hm
          exact Fin.ext hba ▸ hb
        · rw [hrest a.val a.isLt hm] at ha
          simp at ha⟩

/-- `MpiFftPlan::r2rn`'s request resolution (`build` with `kinds = Some(&options.kinds)`):
`resolve_request_axes` rejects a shape, then the axes; `assign_r2r_kind_indices` then rejects the
kind count or binds to every listed axis the kind `r2rRequestValidate` binds, and none elsewhere. -/
theorem r2rn_r2rRequestValidate_final (kinds : List R2rKind) (rank : Std.Usize)
    (shape : Option (List ℕ)) (axes : Slice Std.Isize) (seen : Slice Bool)
    (listed : Slice Std.Usize) (kindsLen : Std.Usize) (kindOut : Slice (Option Std.Usize))
    (hrank : rank.val = N) (hmax : (N : ℤ) ≤ Isize.max) (hseen : seen.length = N)
    (hlisted : shape.isSome = false → listed.length = if axes.length = 0 then N else axes.length)
    (hk : kindsLen.val = kinds.length) (hko : kindOut.length = N) :
    ∃ r seen' out', resolve_request_axes rank shape.isSome axes seen listed = ok (r, seen', out') ∧
      ∃ rk ko, assign_r2r_kind_indices out' kindsLen kindOut = ok (rk, ko) ∧
      match r2rRequestValidate N (axes.val.map (·.val)) shape kinds with
      | .ok (_, bound) => (∃ c, r = .Ok c) ∧ rk = .Ok () ∧
          (kvals ko).map (·.bind (kinds[·]?)) = List.ofFn bound
      | .error e => ∃ ke, kernelError ke = e ∧ (r = .Err ke ∨ ((∃ c, r = .Ok c) ∧ rk = .Err ke)) := by
  obtain ⟨r, s', o', he, rk, ko, hkk, hm⟩ := r2rn_core kinds rank shape axes seen listed kindsLen
    kindOut hrank hmax hseen hlisted hk hko
  refine ⟨r, s', o', he, rk, ko, hkk, ?_⟩
  revert hm
  cases r2rRequestValidate N (axes.val.map (·.val)) shape kinds with
  | error e => exact id
  | ok p => exact fun ⟨h1, h2, h3, _⟩ => ⟨h1, h2, h3⟩

/-- `MpiFftPlan::dhtn`'s request resolution (`build` with `kinds = None`): `resolve_request_axes`
rejects a shape, then the axes; `assign_dht_axes` then flags exactly the listed axes. -/
theorem dhtn_dhtRequestValidate_final (rank : Std.Usize) (shape : Option (List ℕ))
    (axes : Slice Std.Isize) (seen : Slice Bool) (listed : Slice Std.Usize)
    (flags : Slice Bool) (hrank : rank.val = N)
    (hmax : (N : ℤ) ≤ Isize.max) (hseen : seen.length = N)
    (hlisted : shape.isSome = false → listed.length = if axes.length = 0 then N else axes.length)
    (hflags : flags.length = N) :
    ∃ r seen' out', resolve_request_axes rank shape.isSome axes seen listed = ok (r, seen', out') ∧
      ∃ rd fl, assign_dht_axes out' flags = ok (rd, fl) ∧
      match dhtRequestValidate N (axes.val.map (·.val)) shape with
      | .ok sel => (∃ c, r = .Ok c) ∧ rd = .Ok () ∧ fl.val = List.ofFn sel
      | .error e => ∃ ke, kernelError ke = e ∧ r = .Err ke := by
  subst hrank
  obtain ⟨r, s', o', he, hm⟩ := resolve_request_axes_resolveAxesNoShape_final rank shape.isSome
    shape axes seen listed rfl hmax rfl hseen hlisted
  obtain ⟨rd, fl, hd, -⟩ := FftRoute.R2rAndDht.assign_dht_axes_spec o' flags
  refine ⟨r, s', o', he, rd, fl, hd, ?_⟩
  rw [dht_eq]
  cases hv : resolveAxesNoShape rank.val (axes.val.map (·.val)) shape with
  | error e =>
    simp only [hv] at hm
    obtain ⟨ke, rfl, hke, -⟩ := hm
    exact ⟨ke, hke, rfl⟩
  | ok l =>
    simp only [hv] at hm
    obtain ⟨hrok, hl⟩ := hm
    obtain ⟨m', hm', hmv⟩ := dht_mask l o' flags hl hflags
    rw [hd, ok.injEq, Prod.mk.injEq] at hm'
    obtain ⟨rfl, rfl⟩ := hm'
    exact ⟨⟨_, hrok⟩, rfl, hmv⟩

/-- `build`'s request (`r2r_stage.rs`): `resolve_request_axes`, then `assign_r2r_kind_indices`
for `r2rn` (`kinds = some ks`) or `assign_dht_axes` for `dhtn` (`kinds = none`). The first kernel
error is the model's error; otherwise each axis's operation is the one `resolveRequest`'s request
records (`opsOf`). -/
theorem build_resolveRequest_final (global : Coord N) (norm : R2rNorm)
    (kinds : Option (List R2rKind)) (rank : Std.Usize) (shape : Option (List ℕ))
    (axes : Slice Std.Isize) (seen : Slice Bool) (listed : Slice Std.Usize)
    (kindsLen : Std.Usize) (kindOut : Slice (Option Std.Usize)) (flags : Slice Bool)
    (hrank : rank.val = N) (hmax : (N : ℤ) ≤ Isize.max) (hseen : seen.length = N)
    (hlisted : shape.isSome = false → listed.length = if axes.length = 0 then N else axes.length)
    (hk : ∀ ks, kinds = some ks → kindsLen.val = ks.length) (hko : kindOut.length = N)
    (hflags : flags.length = N) :
    ∃ r seen' out', resolve_request_axes rank shape.isSome axes seen listed = ok (r, seen', out') ∧
      ∃ rk ko, assign_r2r_kind_indices out' kindsLen kindOut = ok (rk, ko) ∧
      ∃ rd fl, assign_dht_axes out' flags = ok (rd, fl) ∧
      match resolveRequest global (axes.val.map (·.val)) shape
          (match kinds with | some ks => .r2rn ks norm | none => .dhtn norm) with
      | .ok q => (∃ c, r = .Ok c) ∧ match kinds with
          | some ks => rk = .Ok () ∧ (kvals ko).map (fun i => i.map fun i => ks[i]?) = opsOf q
          | none => rd = .Ok () ∧ (fl.val.map fun b => if b then some none else none) = opsOf q
      | .error e => ∃ ke, kernelError ke = e ∧
          (r = .Err ke ∨ ((∃ c, r = .Ok c) ∧ kinds.isSome ∧ rk = .Err ke)) := by
  cases kinds with
  | some ks =>
    obtain ⟨r, s', o', he, rk, ko, hkk, hm⟩ := r2rn_core ks rank shape axes seen listed kindsLen
      kindOut hrank hmax hseen hlisted (hk ks rfl) hko
    obtain ⟨rd, fl, hd, -⟩ := FftRoute.R2rAndDht.assign_dht_axes_spec o' flags
    refine ⟨r, s', o', he, rk, ko, hkk, rd, fl, hd, ?_⟩
    simp only [resolveRequest]
    revert hm
    cases hv : r2rRequestValidate N (axes.val.map (·.val)) shape ks with
    | error e =>
      rintro ⟨ke, hke, h⟩
      exact ⟨ke, hke, h.imp_right fun ⟨h1, h2⟩ => ⟨h1, rfl, h2⟩⟩
    | ok p =>
      obtain ⟨l, bound⟩ := p
      rintro ⟨hr, hrk, -, hops⟩
      refine ⟨hr, hrk, ?_⟩
      rw [hops]
      simp only [opsOf]
      congr 1
      funext a
      have hiff := (r2r_bound hv).2 a
      by_cases ha : a ∈ l
      · obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp (hiff.2 ha)
        simp [ha, hk]
      · have hn : bound a = none := by simpa [ha] using hiff
        simp [ha, hn]
  | none =>
    obtain ⟨r, s', o', he, rd, fl, hd, hm⟩ := dhtn_dhtRequestValidate_final rank shape axes seen
      listed flags hrank hmax hseen hlisted hflags
    obtain ⟨rk, ko, hkk, -⟩ := FftRoute.R2rAndDht.assign_r2r_kind_indices_spec o' kindsLen kindOut
    refine ⟨r, s', o', he, rk, ko, hkk, rd, fl, hd, ?_⟩
    rw [dht_eq] at hm
    simp only [resolveRequest]
    revert hm
    cases resolveAxesNoShape N (axes.val.map (·.val)) shape with
    | error e =>
      rintro ⟨ke, hke, rfl⟩
      exact ⟨ke, hke, .inl rfl⟩
    | ok l =>
      rintro ⟨hr, hrd, hfl⟩
      refine ⟨hr, hrd, ?_⟩
      rw [hfl, List.map_ofFn]
      simp only [opsOf]
      congr 1
      funext a
      by_cases ha : a ∈ l <;> simp [ha]

/-- `resolve_request` for `fftn` (no orientation), `rfftn` (R2C) and `irfftn` (C2R):
`resolve_request_axes` (which ignores a C2R plan's shape), then `assign_dht_axes` for the mask,
then `request_boundary`. The first kernel error is `resolveRequest`'s error; otherwise the mask
holds exactly the listed axes and the boundary is the request's real axis and real length. -/
theorem resolve_request_resolveRequest_final (global : Coord N) (norm : FftNorm)
    (o : Option Orientation) (rawShape : Option (List ℕ)) (rank : Std.Usize)
    (shape globalS : Slice Std.Usize) (axes : Slice Std.Isize) (seen : Slice Bool)
    (listed : Slice Std.Usize) (mask : Slice Bool) (hrank : rank.val = N)
    (hmax : (N : ℤ) ≤ Isize.max) (hshape : vals shape = rawShape.getD [])
    (hglobal : vals globalS = List.ofFn global) (hseen : seen.length = N)
    (hlisted : (match o with | some .C2r => false | _ => rawShape.isSome) = false →
      listed.length = if axes.length = 0 then N else axes.length)
    (hmask : mask.length = N) :
    ∃ r seen' out', resolve_request_axes rank
        (match o with | some .C2r => false | _ => rawShape.isSome) axes seen listed =
        ok (r, seen', out') ∧
      ∃ rm mask', assign_dht_axes out' mask = ok (rm, mask') ∧
      ∃ rb, request_boundary o out' rawShape.isSome shape globalS = ok rb ∧
      match resolveRequest global (axes.val.map (·.val)) rawShape (fftFamily o norm) with
      | .ok q => (∃ c, r = .Ok c) ∧ rm = .Ok () ∧
          mask'.val = List.ofFn (fun a => decide (a ∈ q.listed)) ∧
          ∃ b, rb = .Ok b ∧ boundaryVals b = boundaryOf q
      | .error e => ∃ ke, kernelError ke = e ∧
          (r = .Err ke ∨ ((∃ c, r = .Ok c) ∧ rm = .Ok () ∧ rb = .Err ke)) := by
  subst hrank
  obtain ⟨sh, hsh⟩ : ∃ sh : Option (List ℕ),
      sh = match o with | some .C2r => none | _ => rawShape := ⟨_, rfl⟩
  obtain ⟨r, s', o', he, hm⟩ := resolve_request_axes_resolveAxesNoShape_final rank
    (match (generalizing := false) o with | some .C2r => false | _ => rawShape.isSome) sh axes
    seen listed rfl hmax
    (by subst hsh; cases o with | none => rfl | some x => cases x <;> rfl) hseen hlisted
  obtain ⟨rm, mask', hrm, -⟩ := FftRoute.R2rAndDht.assign_dht_axes_spec o' mask
  refine ⟨r, s', o', he, rm, mask', hrm, ?_⟩
  revert hm
  cases hv : resolveAxesNoShape rank.val (axes.val.map (·.val)) sh with
  | error e =>
    rintro ⟨ke, rfl, hke, -⟩
    obtain ⟨rb, hrb, -⟩ := wp_spec_to_exists
      (request_boundary_total o o' rawShape.isSome shape globalS)
    have hmod : resolveRequest global (axes.val.map (·.val)) rawShape (fftFamily o norm) =
        .error e := by
      cases o with
      | none => subst hsh; simp [fftFamily, resolveRequest, hv, Except.map]
      | some x => cases x <;> (simp only at hsh; subst hsh; simp [fftFamily, resolveRequest, hv,
        Except.bind])
    refine ⟨rb, hrb, ?_⟩
    rw [hmod]
    exact ⟨ke, hke, .inl rfl⟩
  | ok l =>
    rintro ⟨hrok, hl⟩
    obtain ⟨hsn, hr⟩ := PencilSpec.Algorithm.Fft.PlanRequest.resolveAxesNoShape_ok hv
    obtain ⟨m', hm', hmv⟩ := dht_mask l o' mask hl hmask
    rw [hrm, ok.injEq, Prod.mk.injEq] at hm'
    obtain ⟨rfl, rfl⟩ := hm'
    cases o with
    | none =>
      subst hsh hsn
      refine ⟨.Ok none, by simp [request_boundary], ?_⟩
      simp only [fftFamily, resolveRequest, resolveAxesNoShape, hr, Option.isSome_none,
        Bool.false_eq_true, ↓reduceIte, Except.map]
      exact ⟨⟨_, hrok⟩, trivial, hmv, none, rfl, rfl⟩
    | some x =>
      cases x with
      | R2c =>
        simp only at hsh
        subst hsh hsn
        obtain ⟨rb, hrb, hpost⟩ := wp_spec_to_exists
          (r2c_boundary global norm _ l o' globalS shape none.isSome hr hl hglobal)
        refine ⟨rb, hrb, ?_⟩
        simp only [fftFamily]
        revert hpost
        cases resolveRequest global (axes.val.map (·.val)) none (.rfftn norm) with
        | error e =>
          rintro ⟨ke, rfl, hke⟩
          exact ⟨ke, hke, .inr ⟨⟨_, hrok⟩, trivial, rfl⟩⟩
        | ok q =>
          rintro ⟨hql, b, rfl, hb⟩
          exact ⟨⟨_, hrok⟩, trivial, by rw [hmv, hql], b, rfl, hb⟩
      | C2r =>
        obtain ⟨rb, hrb, hpost⟩ := wp_spec_to_exists
          (c2r_boundary global norm _ rawShape l o' shape globalS hr hl hshape hglobal)
        refine ⟨rb, hrb, ?_⟩
        simp only [fftFamily]
        revert hpost
        cases resolveRequest global (axes.val.map (·.val)) rawShape (.irfftn norm) with
        | error e =>
          rintro ⟨ke, rfl, hke⟩
          exact ⟨ke, hke, .inr ⟨⟨_, hrok⟩, trivial, rfl⟩⟩
        | ok q =>
          rintro ⟨hql, b, rfl, hb⟩
          exact ⟨⟨_, hrok⟩, trivial, by rw [hmv, hql], b, rfl, hb⟩

/-- `build_core`'s first local result: the request's error, then the engine argument's, then
`classify_backend`'s decision, as `Call.resolve`; the accepted spec records the model's
provider. An unknown provider (outside the model's `Provider`, `classify_backend`'s
`UnknownProvider`) is `Unsupported` where the model accepts the CPU. -/
theorem build_core_resolve_final (c : PencilSpec.Algorithm.Fft.PlanBuild.Call N M)
    (installed : Engine → Option BackendSpec) (engineThreads : Engine → Std.Usize)
    (hasProvider : Engine → Bool)
    (hinst : ∀ e, c.engine = .ok e → match e.provider with
      | .cpu => installed e = none
      | .fftw .. => ∃ s, installed e = some s ∧ SpecOf s e.provider)
    (hthreads : ∀ e, c.engine = .ok e → (engineThreads e).val = e.cpuThreads)
    (hpos : ∀ e, c.engine = .ok e → 0 < e.cpuThreads) :
    ∃ res, resolveAndClassify
        (resolveRequest c.input.globalShape c.axes c.shape c.family) c.engine
        (fun e => classify_backend e.broken (installed e) (engineThreads e) (hasProvider e)) =
        ok res ∧
      match c.resolve with
      | .error err => res = .error err
      | .ok (q, p) =>
        (∀ e, c.engine = .ok e → e.broken = false ∧ installed e = none ∧
          hasProvider e = true → res = .error .unsupported) ∧
        (∀ e, c.engine = .ok e → ¬ (e.broken = false ∧ installed e = none ∧
          hasProvider e = true) → ∃ s, res = .ok (q, s) ∧ SpecOf s p) := by
  unfold resolveAndClassify
  cases hq : resolveRequest c.input.globalShape c.axes c.shape c.family with
  | error err =>
    refine ⟨_, rfl, ?_⟩
    simp [PencilSpec.Algorithm.Fft.PlanBuild.Call.resolve, hq, Except.bind]
  | ok q =>
    cases he : c.engine with
    | error err =>
      refine ⟨_, rfl, ?_⟩
      simp [PencilSpec.Algorithm.Fft.PlanBuild.Call.resolve, hq, he, Except.bind]
    | ok eng =>
      have hres : c.resolve = (PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine eng).map
          fun b => (q, b) := by
        simp only [PencilSpec.Algorithm.Fft.PlanBuild.Call.resolve, hq, he]
        rfl
      obtain ⟨r, hr, hs⟩ := FftRoute.Words.classify_backend_classifyEngine_final eng
        (installed eng) (engineThreads eng) (hasProvider eng) (hinst eng he) (hthreads eng he)
        (hpos eng he)
      simp only [hr, bind_ok, hres]
      by_cases hu : eng.broken = false ∧ installed eng = none ∧ hasProvider eng = true
      · rw [ite_eq_left_of_eq_true _ _ (eq_true hu)] at hs
        subst hs
        refine ⟨_, rfl, ?_⟩
        cases hc : PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine eng with
        | error err =>
          simp only [Except.map]
          unfold PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine at hc
          simp only [hu.1, Bool.false_eq_true, ↓reduceIte] at hc
          split_ifs at hc
          cases hc
          rfl
        | ok p =>
          simp only [Except.map]
          refine ⟨fun _ _ _ => trivial, fun e he' h => ?_⟩
          obtain rfl := Except.ok.inj he'
          exact absurd hu h
      · rw [ite_eq_right_of_eq_false _ _ (eq_false hu)] at hs
        cases hc : PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine eng with
        | error err =>
          rw [hc] at hs
          rcases hs with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact ⟨_, rfl, rfl⟩
        | ok p =>
          rw [hc] at hs
          obtain ⟨rfl, hsp⟩ := hs
          refine ⟨_, rfl, ?_⟩
          simp only [Except.map]
          refine ⟨fun e he' h => ?_, fun _ _ _ => ⟨_, rfl, hsp⟩⟩
          obtain rfl := Except.ok.inj he'
          exact absurd h hu

end PencilSpec.Impl.Fft.FftRoute.Request
