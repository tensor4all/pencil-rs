import Aeneas
import PencilSpec.Spec.Fft.FftApi
import PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution
import PencilSpec.Algorithm.Fft.R2rRequest
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Axis
import PencilSpec.Impl.Fft.FftRoute.Step

/-! Refinement of `assign_r2r_kind_indices` and `assign_dht_axes` to `R2rRequest`. -/
namespace PencilSpec.Impl.Fft.FftRoute.R2rAndDht

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open FftRoute.Axis FftRoute.Step

/-! ## R2R kind indices and DHT axes -/

/-- The values of a slice of optional `usize` kind indices. -/
abbrev kvals (s : Slice (Option Std.Usize)) : List (Option ℕ) := s.val.map (Option.map (·.val))

private lemma clear_option_usize_spec (out : Slice (Option Std.Usize)) :
    clear_option_usize out ⦃ s => s.val = List.replicate out.val.length none ⦄ := by
  have hol : out.length = out.val.length := rfl
  wp_slice_loop clear_option_usize clear_option_usize_loop body clear_option_usize_loop.body
    measure (fun st : Slice (Option Std.Usize) × Std.Usize => out.length - st.2.val)
    inv (fun st => st.2.val ≤ out.length ∧ st.1.length = out.length ∧
      st.1.val = List.replicate st.2.val none ++ out.val.drop st.2.val)
    as ⟨s, i⟩ ⟨hi, hl, hs⟩ if hlt | hlt
  · wp_idx_mut s i as ⟨o, back⟩ ⟨-, hback⟩
    simp only [core.option.Option.take]
    wp_step_i s i as i1 hi1'
    simp only [WP.spec_ok, hback]
    refine ⟨⟨by omega, by simp [hl], ?_⟩, by omega⟩
    have h := set_append_drop (List.replicate i.val (none : Option Std.Usize)) out.val none (by simp; omega)
    simp only [List.length_replicate] at h
    rw [Slice.set_val_eq, hs, h, hi1', List.replicate_succ']; simp
  · wp_ok (by rw [hs, show i.val = out.val.length by omega, List.drop_of_length_le (by simp), List.append_nil])

private lemma bind_kind_indices_spec (listed : Slice Std.Usize) (single : Bool)
    (out : Slice (Option Std.Usize)) (hin : ∀ a ∈ vals listed, a < out.length) :
    bind_kind_indices listed single out ⦃ s => s.length = out.length ∧
      ((vals listed).Nodup → ∀ j (hj : j < listed.length),
        (kvals s)[(vals listed)[j]'(by simpa using hj)]? = some (some (if single then 0 else j))) ∧
      ∀ a, a ∉ vals listed → (kvals s)[a]? = (kvals out)[a]? ⦄ := by
  wp_slice_loop' bind_kind_indices bind_kind_indices_loop body bind_kind_indices_loop.body
    measure (fun st : Slice (Option Std.Usize) × Std.Usize => listed.length - st.2.val)
    inv (fun st => st.2.val ≤ listed.length ∧ st.1.length = out.length ∧
      ((vals listed).Nodup → ∀ j (hj : j < listed.length), j < st.2.val →
        (kvals st.1)[(vals listed)[j]'(by simpa using hj)]? = some (some (if single then 0 else j))) ∧
      ∀ a, a ∉ (vals listed).take st.2.val → (kvals st.1)[a]? = (kvals out)[a]?)
    as ⟨s, i⟩ ⟨hi, hl, hset, hrest⟩ if hlt | hlt
  · obtain ⟨v, hvok, hvv⟩ : ∃ v : Std.Usize,
        (if single then ok 0#usize else ok i : Result Std.Usize) = ok v ∧
          v.val = if single then 0 else i.val := by cases single <;> simp
    rw [hvok, bind_ok]
    wp_idx listed i as x hx
    have hxv : x.val = (vals listed)[i.val]'(by simpa using hlt) := by simp [hx, vals_getElem]
    have hxo : x.val < out.length := hin _ (by rw [hxv]; exact List.getElem_mem _)
    have : x.val < s.length := hl ▸ hxo
    wp_upd s x _ as s1 hs1
    wp_step_i listed i as i1 hi1'
    wp_ok
    have htake := hx ▸ vals_take_succ listed i.val hlt
    have hkv : kvals s1 = (kvals s).set x.val (some (if single then 0 else i.val)) := by
      rw [hs1, kvals, Slice.set_val_eq, List.map_set, Option.map_some, hvv]
    refine ⟨⟨by omega, by simp [hs1, hl], fun hnd j hj hji1 => ?_, fun a ha => ?_⟩, by omega⟩
    · rw [hkv, List.getElem?_set]
      by_cases hji : j = i.val
      · subst hji; simp [← hxv, hl, hxo]
      · have hne : (vals listed)[j]'(by simpa using hj) ≠ x.val :=
          fun h => hji ((hnd.getElem_inj_iff).mp (hxv ▸ h))
        simp only [Ne.symm hne, ↓reduceIte]; exact hset hnd j hj (by omega)
    · rw [hi1', htake] at ha
      have hax : a ≠ x.val := fun h => ha (by simp [h])
      rw [hkv, List.getElem?_set, ite_eq_right (Ne.symm hax)]
      exact hrest a (fun h => ha (List.mem_append_left _ h))
  · wp_ok ⟨hl, fun hnd j hj => hset hnd j hj (by omega), fun a ha =>
      hrest a (by rwa [vals_take_eq_self listed hlt])⟩
  · exact ⟨by simp, rfl, fun _ j _ hj => absurd hj (by simp), fun a _ => rfl⟩

private lemma set_listed_flags_spec (listed : Slice Std.Usize) (out : Slice Bool)
    (hin : ∀ a ∈ vals listed, a < out.length) (hout : out.val = List.replicate out.length false) :
    set_listed_flags listed out ⦃ s =>
      s.val = (List.range out.length).map (fun a => decide (a ∈ vals listed)) ⦄ := by
  wp_slice_loop' set_listed_flags set_listed_flags_loop body set_listed_flags_loop.body
    measure (fun st : Slice Bool × Std.Usize => listed.length - st.2.val)
    inv (fun st => st.2.val ≤ listed.length ∧ st.1.length = out.length ∧
      st.1.val = (List.range out.length).map (fun a => decide (a ∈ (vals listed).take st.2.val)))
    as ⟨s, i⟩ ⟨hi, hsl, hs⟩ if hlt | hlt
  · wp_idx listed i as x hx
    have htake := hx ▸ vals_take_succ listed i.val hlt
    have hxo : x.val < out.length := hin _ (List.mem_of_mem_take
      (by rw [htake]; simp : x.val ∈ (vals listed).take (i.val + 1)))
    have : x.val < s.length := hsl ▸ hxo
    wp_upd s x true as s1 hs1
    wp_step_i listed i as i1 hi1'
    wp_ok; refine ⟨⟨by omega, by simp [hs1, hsl], ?_⟩, by omega⟩
    rw [hs1, Slice.set_val_eq, hs, hi1', htake]
    apply List.ext_getElem (by simp); intro n h1 h2
    simp only [List.getElem_set, List.getElem_map, List.getElem_range, List.mem_append,
      List.mem_singleton]
    by_cases hn : x.val = n <;> simp [hn, Ne.symm]
  · wp_ok (by rw [hs, vals_take_eq_self listed hlt])
  · refine ⟨by simp, rfl, ?_⟩
    rw [hout]; apply List.ext_getElem (by simp); intro n _ _; simp

/-- `assign_r2r_kind_indices` on all inputs: `InvalidKinds` first, then `InvalidAxisIndex`, both
with `out_kind_index` unchanged; on `Ok` every listed axis at position `j` takes index `0` for
one shared kind and `j` otherwise, and every other axis `None`. -/
theorem assign_r2r_kind_indices_spec (listed : Slice Std.Usize) (kinds_len : Std.Usize)
    (out : Slice (Option Std.Usize)) :
    ∃ r out', assign_r2r_kind_indices listed kinds_len out = ok (r, out') ∧
      if kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length then
        r = .Err (.InvalidKinds (Slice.len listed) kinds_len) ∧ out' = out
      else if ∃ a ∈ vals listed, out.length ≤ a then r = .Err .InvalidAxisIndex ∧ out' = out
      else r = .Ok () ∧ out'.length = out.length ∧ ((vals listed).Nodup →
        (∀ j (hj : j < listed.length), (kvals out')[(vals listed)[j]'(by simpa using hj)]? =
          some (some (if kinds_len.val = 1 then 0 else j))) ∧
        ∀ a < out.length, a ∉ vals listed → (kvals out')[a]? = some none) := by
  apply wp_spec_to_exists2
  unfold assign_r2r_kind_indices
  have hbody : ∀ (single : Bool), (single = true ↔ kinds_len.val = 1) →
      (do
        let b ← all_below listed (Slice.len out)
        if b then
          let out1 ← clear_option_usize out
          let out2 ← bind_kind_indices listed single out1
          ok (core.result.Result.Ok (), out2)
        else ok (core.result.Result.Err RouteKernelError.InvalidAxisIndex, out)) ⦃ v =>
        if ∃ a ∈ vals listed, out.length ≤ a then v.1 = .Err .InvalidAxisIndex ∧ v.2 = out
        else v.1 = .Ok () ∧ v.2.length = out.length ∧ ((vals listed).Nodup →
          (∀ j (hj : j < listed.length), (kvals v.2)[(vals listed)[j]'(by simpa using hj)]? =
            some (some (if kinds_len.val = 1 then 0 else j))) ∧
          ∀ a < out.length, a ∉ vals listed → (kvals v.2)[a]? = some none) ⦄ := by
    intro single hsingle
    refine all_below_cases listed (Slice.len out) _ _ (fun hall hex => ?_) (fun hex => ?_)
    · simp only [Slice.len_val] at hall hex
      have hex' : ¬ ∃ a ∈ vals listed, out.length ≤ a := hex
      simp only [↓reduceIte, hex']
      wp_bind (clear_option_usize_spec out) => s hs
      have hsl : s.length = out.length := by simp [Slice.length, hs]
      wp_bind (bind_kind_indices_spec listed single s (by rw [hsl]; exact hall)) as s2 ⟨hl2, hset, hrest⟩
      wp_ok; refine ⟨rfl, by rw [hl2, hsl], fun hnd => ⟨fun j hj => ?_, fun a ha hna => ?_⟩⟩
      · rw [hset hnd j hj]
        by_cases h1 : single = true <;> simp [h1, hsingle.1, mt hsingle.2]
      · rw [hrest a hna, kvals, hs, List.map_replicate]
        simp [show a < out.val.length from ha]
    · simp only [Slice.len_val] at hex
      have hex' : ∃ a ∈ vals listed, out.length ≤ a := hex
      simp only [Bool.false_eq_true, ↓reduceIte, hex', WP.spec_ok, and_self]
  by_cases h1 : kinds_len.val = 1
  · simp only [usize_bne_false (x := kinds_len) (y := 1#usize) h1, Bool.false_eq_true,
      ↓reduceIte, show ¬ (kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length) by omega]
    exact hbody _ (by simp [UScalar.eq_equiv, h1])
  · simp only [usize_bne_true (x := kinds_len) (y := 1#usize) h1, ↓reduceIte]
    by_cases h2 : kinds_len.val = listed.length
    · simp only [usize_bne_false (x := kinds_len) (y := Slice.len listed) (by simpa using h2),
        Bool.false_eq_true, ↓reduceIte, show ¬ (kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length) by omega]
      exact hbody _ (by simp [h1])
    · simp only [usize_bne_true (x := kinds_len) (y := Slice.len listed) (by simpa using h2),
        ↓reduceIte, WP.spec_ok, ne_eq, h1, not_false_eq_true, h2, and_self]

/-- `assign_dht_axes` on all inputs: `InvalidAxisIndex` with `out_selected` unchanged, or
exactly the listed axes flagged. -/
theorem assign_dht_axes_spec (listed : Slice Std.Usize) (out : Slice Bool) :
    ∃ r out', assign_dht_axes listed out = ok (r, out') ∧
      if ∃ a ∈ vals listed, out.length ≤ a then r = .Err .InvalidAxisIndex ∧ out' = out
      else r = .Ok () ∧
        out'.val = (List.range out.length).map (fun a => decide (a ∈ vals listed)) := by
  apply wp_spec_to_exists2
  unfold assign_dht_axes
  refine all_below_cases listed (Slice.len out) _ _ (fun hall hex => ?_) (fun hex => ?_)
  · simp only [Slice.len_val] at hall hex
    have hex' : ¬ ∃ a ∈ vals listed, out.length ≤ a := hex
    simp only [↓reduceIte, hex']
    wp_bind (clear_flags_spec out) => s hs
    have hsl : s.length = out.length := by simp [Slice.length, hs]
    wp_bind (set_listed_flags_spec listed s (by rw [hsl]; exact hall) (by rw [hs, hsl])) => s2 hs2
    wp_ok ⟨rfl, by rw [hs2, hsl]⟩
  · simp only [Slice.len_val] at hex
    have hex' : ∃ a ∈ vals listed, out.length ≤ a := hex
    simp only [Bool.false_eq_true, ↓reduceIte, hex', WP.spec_ok, and_self]

private lemma vals_resolved {N : ℕ} {listed : Slice Std.Usize} {resolved : List (Fin N)}
    (hl : vals listed = resolved.map (·.val)) (hnd : resolved.Nodup) :
    (vals listed).Nodup ∧ listed.length = resolved.length ∧ ∀ a ∈ vals listed, a < N := by
  refine ⟨hl ▸ hnd.map Fin.val_injective, by rw [← vals_length, hl, List.length_map], ?_⟩
  intro a ha
  rw [hl] at ha
  obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha
  exact x.isLt

/-- With resolved axes and no shape, the kernel plus `r2r_request`'s `kinds[index]` lookup is
`Algorithm.Fft.R2rRequest.r2rRequestValidate`: `InvalidKinds` exactly when it rejects the kind count
(`out_kind_index` unchanged), and otherwise index `0` for one shared kind and `j` at listed
position `j`, `None` elsewhere, so every axis gets the kind
`Algorithm.Fft.DistributedFftRoute.RouteExecution.bindKinds` binds to it. -/
theorem assign_r2r_kind_indices_refines_r2rRequest {N : ℕ} (rawAxes : List ℤ)
    (kinds : List PencilSpec.Spec.Fft.Dft.R2rKind) (resolved : List (Fin N)) (listed : Slice Std.Usize)
    (kinds_len : Std.Usize) (out : Slice (Option Std.Usize))
    (hres : PencilSpec.Spec.Fft.FftApi.resolveAxes N rawAxes = some resolved)
    (hl : vals listed = resolved.map (·.val)) (hk : kinds_len.val = kinds.length)
    (hN : out.length = N) :
    ∃ r out', assign_r2r_kind_indices listed kinds_len out = ok (r, out') ∧
      match PencilSpec.Algorithm.Fft.R2rRequest.r2rRequestValidate N rawAxes none kinds with
      | .error e => e = .invalidKinds ∧
          r = .Err (.InvalidKinds (Slice.len listed) kinds_len) ∧ out' = out
      | .ok (_, bound) => r = .Ok () ∧ out'.length = N ∧
          (∀ j (hj : j < listed.length), (kvals out')[(vals listed)[j]'(by simpa using hj)]? =
            some (some (if kinds_len.val = 1 then 0 else j))) ∧
          (∀ a < N, a ∉ vals listed → (kvals out')[a]? = some none) ∧
          ∀ a : Fin N, (((kvals out')[a.val]?).getD none).bind (kinds[·]?) = bound a := by
  have hnd := PencilSpec.Spec.Fft.FftApi.resolveAxes_nodup N rawAxes resolved hres
  obtain ⟨hlnd, hlen, hin⟩ := vals_resolved hl hnd
  obtain ⟨r, out', he, hs⟩ := assign_r2r_kind_indices_spec listed kinds_len out
  refine ⟨r, out', he, ?_⟩
  have hex : ¬ ∃ a ∈ vals listed, out.length ≤ a := by
    rintro ⟨a, ha, hle⟩
    exact absurd (hin a ha) (by omega)
  unfold PencilSpec.Algorithm.Fft.R2rRequest.r2rRequestValidate
  simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte, hres]
  by_cases hbad : kinds.length ≠ 1 ∧ kinds.length ≠ resolved.length
  · have hbad' : kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length := by omega
    rw [ite_eq_left hbad'] at hs
    rw [ite_eq_left hbad]
    exact ⟨rfl, hs⟩
  · have hgood : ¬ (kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length) := by omega
    rw [ite_eq_right hgood, ite_eq_right hex] at hs
    obtain ⟨hr, hol, hcontent⟩ := hs
    obtain ⟨hset, hrest⟩ := hcontent hlnd
    rw [ite_eq_right hbad]
    refine ⟨hr, hol.trans hN, hset, fun a ha hna => hrest a (hN ▸ ha) hna, fun a => ?_⟩
    have hlen' : kinds.length = 1 ∨ kinds.length = resolved.length := by omega
    by_cases ha : a ∈ resolved
    · obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp ha
      have hj' : j < listed.length := by omega
      have hv : (vals listed)[j]'(by simpa using hj') = resolved[j].val := by simp [hl]
      rw [PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution.bindKinds_getElem resolved hnd kinds hlen' j hj, ← hv,
        hset j hj', hk]
      rfl
    · have hna : a.val ∉ vals listed := by
        rw [hl]
        intro h
        obtain ⟨b, hb, hba⟩ := List.mem_map.1 h
        exact ha (Fin.ext hba ▸ hb)
      rw [hrest a.val (hN ▸ a.isLt) hna]
      simp only [Option.getD_some, Option.bind_none,
        PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution.bindKinds]
      rw [List.idxOf?_eq_none_iff.mpr ha, Option.bind_none]

/-- With resolved axes and no shape, `assign_dht_axes` succeeds and flags exactly the axes
`Algorithm.Fft.R2rRequest.dhtRequestValidate` selects. -/
theorem assign_dht_axes_refines_dhtRequest {N : ℕ} (rawAxes : List ℤ) (resolved : List (Fin N))
    (listed : Slice Std.Usize) (out : Slice Bool)
    (hres : PencilSpec.Spec.Fft.FftApi.resolveAxes N rawAxes = some resolved)
    (hl : vals listed = resolved.map (·.val)) (hN : out.length = N) :
    ∃ out', assign_dht_axes listed out = ok (.Ok (), out') ∧
      (∀ a < out.length, out'.val[a]? = some true ↔ a ∈ vals listed) ∧
      ∃ sel, PencilSpec.Algorithm.Fft.R2rRequest.dhtRequestValidate N rawAxes none = .ok sel ∧
        ∀ a : Fin N, out'.val[a.val]? = some (sel a) := by
  have hnd := PencilSpec.Spec.Fft.FftApi.resolveAxes_nodup N rawAxes resolved hres
  obtain ⟨-, -, hin⟩ := vals_resolved hl hnd
  obtain ⟨r, out', he, hs⟩ := assign_dht_axes_spec listed out
  have hex : ¬ ∃ a ∈ vals listed, out.length ≤ a := by
    rintro ⟨a, ha, hle⟩
    exact absurd (hin a ha) (by omega)
  simp only [hex, ↓reduceIte] at hs
  obtain ⟨rfl, hv⟩ := hs
  refine ⟨out', he, fun a ha => by simp [hv, ha], fun a => decide (a ∈ resolved), ?_, fun a => ?_⟩
  · simp [PencilSpec.Algorithm.Fft.R2rRequest.dhtRequestValidate, hres]
  · have hmem : a.val ∈ vals listed ↔ a ∈ resolved := by
      rw [hl, List.mem_map]
      exact ⟨fun ⟨b, hb, hba⟩ => Fin.ext hba ▸ hb, fun h => ⟨a, h, rfl⟩⟩
    simp only [hv, hN, List.getElem?_map, List.getElem?_range a.isLt, Option.map_some, hmem]

/-! ## Coverage finals (#445) -/

/-- `assign_r2r_kind_indices` on distinct listed axes below `N` (as `r2rn` passes the resolved
axes), with `r2rn`'s `kinds[index]` lookup: `InvalidKinds` with the output unchanged, else every
axis gets the kind `bindKinds` binds to it. -/
theorem assign_r2r_kind_indices_bindKinds_final {N : ℕ} (kinds : List PencilSpec.Spec.Fft.Dft.R2rKind)
    (resolved : List (Fin N)) (listed : Slice Std.Usize) (kinds_len : Std.Usize)
    (out : Slice (Option Std.Usize)) (hnd : resolved.Nodup)
    (hl : vals listed = resolved.map (·.val)) (hk : kinds_len.val = kinds.length)
    (hN : out.length = N) :
    ∃ r out', assign_r2r_kind_indices listed kinds_len out = ok (r, out') ∧
      if kinds.length ≠ 1 ∧ kinds.length ≠ resolved.length then
        r = .Err (.InvalidKinds (Slice.len listed) kinds_len) ∧ out' = out
      else r = .Ok () ∧ out'.length = N ∧ ∀ a : Fin N,
        (((kvals out')[a.val]?).getD none).bind (kinds[·]?) =
          PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution.bindKinds resolved kinds a := by
  obtain ⟨hlnd, hlen, hin⟩ := vals_resolved hl hnd
  obtain ⟨r, out', he, hs⟩ := assign_r2r_kind_indices_spec listed kinds_len out
  refine ⟨r, out', he, ?_⟩
  have hex : ¬ ∃ a ∈ vals listed, out.length ≤ a := by
    rintro ⟨a, ha, hle⟩
    exact absurd (hin a ha) (by omega)
  by_cases hbad : kinds.length ≠ 1 ∧ kinds.length ≠ resolved.length
  · rw [ite_eq_left (show kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length by omega)] at hs
    rw [ite_eq_left hbad]
    exact hs
  · rw [ite_eq_right (show ¬ (kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length) by omega),
      ite_eq_right hex] at hs
    obtain ⟨hr, hol, hcontent⟩ := hs
    obtain ⟨hset, hrest⟩ := hcontent hlnd
    rw [ite_eq_right hbad]
    refine ⟨hr, hol.trans hN, fun a => ?_⟩
    have hlen' : kinds.length = 1 ∨ kinds.length = resolved.length := by omega
    by_cases ha : a ∈ resolved
    · obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp ha
      have hj' : j < listed.length := by omega
      have hv : (vals listed)[j]'(by simpa using hj') = resolved[j].val := by simp [hl]
      rw [PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution.bindKinds_getElem resolved hnd kinds
        hlen' j hj, ← hv, hset j hj', hk]
      rfl
    · have hna : a.val ∉ vals listed := by
        rw [hl]
        intro h
        obtain ⟨b, hb, hba⟩ := List.mem_map.1 h
        exact ha (Fin.ext hba ▸ hb)
      rw [hrest a.val (hN ▸ a.isLt) hna]
      simp only [Option.getD_some, Option.bind_none,
        PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution.bindKinds]
      rw [List.idxOf?_eq_none_iff.mpr ha, Option.bind_none]

end PencilSpec.Impl.Fft.FftRoute.R2rAndDht
