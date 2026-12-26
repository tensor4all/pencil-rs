import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Spec.Array.Transpose
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Algorithm.Array.TransposeDistributed
import PencilSpec.Algorithm.Array.TransposeExchange
import PencilSpec.Algorithm.Array.RegionWalk.Core
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared

/-! Refinement of `intersect_ranges` and `region_spatial_len` to `Region.inter`, `Region.size` and
`Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec`, and the exact checked arithmetic of
`peer_scaled`, `checked_mpi_count`, `checked_partition_count` and `plan_descriptor_len`. -/
namespace PencilSpec.Impl.Array.Transpose.Regions

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
  PencilSpec.Algorithm.Array.Transpose.FusedPlan PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open Transpose.Shared

/-! ## Regions and counts: `intersect_ranges`, `region_spatial_len`, `peer_scaled`,
`checked_mpi_count`, `checked_partition_count`, `plan_descriptor_len` -/

private lemma pb_starts_set (o : Slice AxisRange) (j : Std.Usize) (x : AxisRange) (a : ℕ) :
    (starts (o.set j x))[a]! =
      if a = j.val ∧ a < o.length then x.start.val else (starts o)[a]! := by
  simp only [starts, Slice.set_val_eq, List.map_set, List.getElem!_eq_getElem?_getD,
    List.getElem?_set]
  by_cases h1 : a = j.val <;> by_cases h2 : a < o.length <;>
    simp_all [Slice.length] <;> split_ifs <;> simp_all

private lemma pb_ends_set (o : Slice AxisRange) (j : Std.Usize) (x : AxisRange) (a : ℕ) :
    (ends (o.set j x))[a]! =
      if a = j.val ∧ a < o.length then x.«end».val else (ends o)[a]! := by
  simp only [ends, Slice.set_val_eq, List.map_set, List.getElem!_eq_getElem?_getD,
    List.getElem?_set]
  by_cases h1 : a = j.val <;> by_cases h2 : a < o.length <;>
    simp_all [Slice.length] <;> split_ifs <;> simp_all

/-- The `start` and `end` that `write_intersections` writes at axis `a`. -/
private def pb_cell (left right out : Slice AxisRange) (a : ℕ) : Prop :=
  (starts out)[a]! = max (starts left)[a]! (starts right)[a]! ∧
  (ends out)[a]! =
    if max (starts left)[a]! (starts right)[a]! < min (ends left)[a]! (ends right)[a]!
    then min (ends left)[a]! (ends right)[a]!
    else max (starts left)[a]! (starts right)[a]!

private lemma pb_write_intersections_spec (left right out : Slice AxisRange)
    (h1 : left.length = right.length) (h2 : out.length = left.length) :
    write_intersections left right out ⦃ o =>
      o.length = left.length ∧ ∀ a < left.length, pb_cell left right o a ⦄ := by
  wp_loop write_intersections write_intersections_loop
    measure (fun st : Slice AxisRange × Std.Usize => left.length - st.2.val)
    inv (fun st : Slice AxisRange × Std.Usize =>
      st.1.length = left.length ∧ st.2.val ≤ left.length ∧
        ∀ a < st.2.val, pb_cell left right st.1 a)
  · rintro ⟨o, j⟩ ⟨hlen, hj, hcell⟩
    dsimp only at hlen hj hcell
    unfold write_intersections_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_usize_spec left j hlt') as x rfl
      wp_bind (Slice.index_usize_spec right j (by omega)) as y rfl
      wp_bind (lift_spec _) as st rfl
      wp_bind (lift_spec _) as en rfl
      wp_bind (ite_spec _ _ _) as e1 rfl
      wp_bind (Slice.update_spec o j _ (by omega)) as o' rfl
      have := slice_len_le_max left
      wp_add_one j as j1 hj1'
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [Slice.length, hlen], by omega, fun a ha => ?_⟩, by omega⟩
      unfold pb_cell
      rw [pb_starts_set, pb_ends_set]
      by_cases haj : a = j.val
      · subst haj
        rw [starts_get left _ hlt', starts_get right _ (by omega), ends_get left _ hlt',
          ends_get right _ (by omega)]
        simp only [hlen, hlt', and_self, ↓reduceIte, core.cmp.impls.OrdUsize.max_val]
        refine ⟨trivial, ?_⟩
        split_ifs with hc1 hc2 hc2 <;> simp_all
      · have hc := hcell a (by omega)
        simp only [haj, false_and, ↓reduceIte]
        exact hc
    · simp only [WP.spec_ok]
      exact ⟨hlen, fun a ha => hcell a (by omega)⟩
  · exact ⟨h2, by simp, fun a ha => by simp at ha⟩

theorem intersect_ranges_length_mismatch (left right out : Slice AxisRange)
    (h : left.length ≠ right.length ∨ out.length ≠ left.length) :
    intersect_ranges left right out = ok (.Err .LengthMismatch, out) := by
  unfold intersect_ranges
  rcases h with h | h
  · simp [h]
  · simp [h]

theorem intersect_ranges_exact (left right out : Slice AxisRange)
    (h1 : left.length = right.length) (h2 : out.length = left.length) :
    ∃ out', intersect_ranges left right out = ok (.Ok (), out') ∧ out'.length = left.length ∧
      ∀ a < left.length,
        (starts out')[a]! = max (starts left)[a]! (starts right)[a]! ∧
        (ends out')[a]! =
          if max (starts left)[a]! (starts right)[a]! < min (ends left)[a]! (ends right)[a]!
          then min (ends left)[a]! (ends right)[a]!
          else max (starts left)[a]! (starts right)[a]! := by
  obtain ⟨o, ho, hlen, hc⟩ :=
    wp_spec_to_exists (pb_write_intersections_spec left right out h1 h2)
  refine ⟨o, ?_, hlen, hc⟩
  unfold intersect_ranges
  simp [h1, h2, ho]

private lemma pb_eq_ofFn {N : ℕ} (l : List ℕ) (hl : l.length = N) :
    l = List.ofFn (fun a : Fin N => l[a.val]!) := by
  apply List.ext_getElem (by simp [hl])
  intro i h1 h2
  simp [h1]

/-- The output region has the extents and coordinates of `Region.inter`; a disjoint axis is
normalized to `start..start`. -/
theorem intersect_ranges_refines_region {N : ℕ} (left right out : Slice AxisRange)
    (rl rr : Region N) (hls : starts left = List.ofFn rl.lo) (hle : ends left = List.ofFn rl.hi)
    (hrs : starts right = List.ofFn rr.lo) (hre : ends right = List.ofFn rr.hi)
    (ho : out.length = N) :
    ∃ out', intersect_ranges left right out = ok (.Ok (), out') ∧
      ∃ ro : Region N, starts out' = List.ofFn ro.lo ∧ ends out' = List.ofFn ro.hi ∧
        (∀ a, ro.lo a ≤ ro.hi a) ∧ (∀ a, ro.ext a = (rl.inter rr).ext a) ∧
        ro.toSet = (rl.inter rr).toSet := by
  have hl : left.length = N := by rw [← starts_length, hls, List.length_ofFn]
  have hr : right.length = N := by rw [← starts_length, hrs, List.length_ofFn]
  obtain ⟨o, hint, hlen, hc⟩ := intersect_ranges_exact left right out (by omega) (by omega)
  refine ⟨o, hint, ⟨fun a => (starts o)[a.val]!, fun a => (ends o)[a.val]!⟩,
    pb_eq_ofFn _ (by rw [starts_length]; omega), pb_eq_ofFn _ (by rw [ends_length]; omega),
    ?_⟩
  have hax : ∀ a : Fin N, (starts o)[a.val]! = max (rl.lo a) (rr.lo a) ∧
      (ends o)[a.val]! = if max (rl.lo a) (rr.lo a) < min (rl.hi a) (rr.hi a)
        then min (rl.hi a) (rr.hi a) else max (rl.lo a) (rr.lo a) := by
    intro a
    have h := hc a.val (by omega)
    rwa [hls, hle, hrs, hre, list_ofFn_get_fin, list_ofFn_get_fin, list_ofFn_get_fin,
      list_ofFn_get_fin] at h
  refine ⟨fun a => ?_, fun a => ?_, ?_⟩
  · obtain ⟨h1, h2⟩ := hax a
    dsimp only
    rw [h1, h2]
    split_ifs <;> omega
  · obtain ⟨h1, h2⟩ := hax a
    simp only [Region.ext, Region.inter]
    rw [h1, h2]
    split_ifs <;> omega
  · ext g
    simp only [Region.toSet, Region.inter, Set.mem_ofPred_eq]
    refine forall_congr' fun a => ?_
    obtain ⟨h1, h2⟩ := hax a
    rw [h1, h2]
    split_ifs <;> omega

/-- What `region_has_zero_loop` returns from axis `j` with accumulator `h`. -/
def pb_hz (region : Slice AxisRange) (h : Bool) (j : ℕ) :
    core.result.Result Bool TransposeKernelError :=
  if (region.val.drop j).any (fun x => decide (x.«end».val < x.start.val)) then
    .Err .PreparationFailed
  else .Ok (h || (region.val.drop j).any (fun x => decide (x.«end».val = x.start.val)))

private lemma pb_has_zero_loop_spec (region : Slice AxisRange) (h : Bool) (j : Std.Usize) :
    region_has_zero_loop region h j ⦃ r => r = pb_hz region h j.val ⦄ := by
  wp_loop region_has_zero_loop
    measure (fun st : Bool × Std.Usize => region.length - st.2.val)
    inv (fun st : Bool × Std.Usize => pb_hz region st.1 st.2.val = pb_hz region h j.val)
  · rintro ⟨h', k⟩ hk
    dsimp only at hk
    unfold region_has_zero_loop.body
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_usize_spec region k hlt') as x rfl
      have hdrop := List.drop_eq_getElem_cons (l := region.val) (i := k.val) hlt'
      by_cases hinv : region.val[k.val].«end» < region.val[k.val].start
      · simp only [hinv, ↓reduceIte, WP.spec_ok]
        rw [← hk]
        unfold pb_hz
        rw [hdrop, List.any_cons]
        have hinv' : region.val[k.val].«end».val < region.val[k.val].start.val := hinv
        simp [hinv']
      · simp only [hinv, ↓reduceIte]
        wp_bind (ite_spec _ _ _) as h1 rfl
        have := slice_len_le_max region
        wp_add_one k as k1 hk1'
        simp only [WP.spec_ok]
        refine ⟨?_, by omega⟩
        rw [← hk, hk1']
        unfold pb_hz
        rw [hdrop, List.any_cons, List.any_cons]
        have hinv' : ¬ region.val[k.val].«end».val < region.val[k.val].start.val := hinv
        by_cases heq : region.val[k.val].«end» = region.val[k.val].start
        · simp [heq]
        · have heq' : region.val[k.val].«end».val ≠ region.val[k.val].start.val :=
            fun e => heq (UScalar.eq_of_val_eq e)
          simp [heq', hinv']
    · simp only [WP.spec_ok]
      rw [← hk]
      unfold pb_hz
      rw [List.drop_of_length_le (by simpa [Slice.length] using hge)]
      simp
  · rfl

lemma pb_region_has_zero_spec (region : Slice AxisRange) :
    region_has_zero region = ok (pb_hz region false 0) := by
  obtain ⟨v, hv, rfl⟩ := wp_spec_to_exists (pb_has_zero_loop_spec region false 0#usize)
  exact hv

theorem region_spatial_len_inverted (region : Slice AxisRange)
    (h : ∃ a < region.length, (ends region)[a]! < (starts region)[a]!) :
    region_spatial_len region = ok (.Err .PreparationFailed) := by
  obtain ⟨a, ha, hlt⟩ := h
  rw [ends_get region a ha, starts_get region a ha] at hlt
  have hany : (region.val.drop 0).any (fun x => decide (x.«end».val < x.start.val)) = true :=
    List.any_eq_true.2 ⟨_, List.getElem_mem (by simpa [Slice.length] using ha), by simpa using hlt⟩
  unfold region_spatial_len
  rw [pb_region_has_zero_spec]
  unfold pb_hz
  rw [ite_eq_left hany]
  simp

/-- The extents `end - start` of an `AxisRange` slice. -/
def pb_exts (region : Slice AxisRange) : List ℕ :=
  region.val.map (fun x => x.«end».val - x.start.val)

private lemma pb_exts_no_zero (region : Slice AxisRange)
    (hall : ∀ a < region.length, (starts region)[a]! < (ends region)[a]!) :
    0 ∉ pb_exts region := by
  intro h
  obtain ⟨i, hi, he⟩ := List.mem_iff_getElem.1 h
  simp only [pb_exts, List.length_map, List.getElem_map] at hi he
  have := hall i hi
  rw [starts_get _ _ hi, ends_get _ _ hi] at this
  omega

lemma pb_product_spec (region : Slice AxisRange)
    (hle : ∀ a < region.length, (starts region)[a]! ≤ (ends region)[a]!) :
    region_product region ⦃ res =>
      match res with
      | .Ok v => v.val = (pb_exts region).prod
      | .Err e => e = .PreparationFailed ∧
          ((∀ a < region.length, (starts region)[a]! < (ends region)[a]!) →
            Usize.max < (pb_exts region).prod) ⦄ := by
  wp_loop region_product region_product_loop
    measure (fun st : Std.Usize × Std.Usize => region.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize => st.1.val = ((pb_exts region).take st.2.val).prod)
  · rintro ⟨q, j⟩ hq
    dsimp only at hq
    unfold region_product_loop.body
    wp_if_lt hlt hlt' | hge
    · have hlt2 : j.val < (pb_exts region).length := by simpa [pb_exts] using hlt'
      wp_bind (Slice.index_usize_spec region j hlt') as x rfl
      have hsub : (region.val[j.val]).start.val ≤ (region.val[j.val]).«end».val := by
        have := hle j.val hlt'; rwa [starts_get _ _ hlt', ends_get _ _ hlt'] at this
      wp_bind (Usize.sub_spec hsub) => d hd
      have htake : ((pb_exts region).take (j.val + 1)).prod = q.val * d.val := by
        rw [List.prod_take_succ _ _ hlt2, hq, hd.1]; simp [pb_exts]
      apply checked_mul_cases
      · intro hm
        refine (WP.spec_ok _).2 ⟨rfl, fun hall => ?_⟩
        have := prod_take_le_of_no_zero _ (pb_exts_no_zero region hall) (j.val + 1)
        omega
      intro z hz
      wp_bind (add_one_spec region j hlt') => j1 hj1
      simp only [WP.spec_ok]
      exact ⟨by rw [hj1, htake, hz], by omega⟩
    · simp only [WP.spec_ok]
      rw [hq, List.take_of_length_le (by simpa [pb_exts] using hge)]
  · simp

/-- After the inverted-range check, `region_spatial_len` is the zero-first checked product of
the extents, and its value is `Region.size`. -/
theorem region_spatial_len_refines_spec {N : ℕ} (region : Slice AxisRange) (r : Region N)
    (hs : starts region = List.ofFn r.lo) (he : ends region = List.ofFn r.hi)
    (hle : ∀ a, r.lo a ≤ r.hi a) :
    ∃ res, region_spatial_len region = ok res ∧
      PencilSpec.Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec Usize.max (List.ofFn r.ext)
        (match res with
         | .Ok v => some v.val
         | .Err _ => none) ∧
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      (∀ v, res = .Ok v → v.val = r.size) := by
  have hl : region.length = N := by rw [← starts_length, hs, List.length_ofFn]
  have hget : ∀ (i : ℕ) (hi : i < region.val.length),
      (region.val[i]).start.val = r.lo ⟨i, by simp [Slice.length] at hl; omega⟩ ∧
      (region.val[i]).«end».val = r.hi ⟨i, by simp [Slice.length] at hl; omega⟩ := by
    intro i hi
    have h1 := starts_get region i hi
    have h2 := ends_get region i hi
    have hN : i < N := hl ▸ hi
    rw [hs, list_ofFn_get! _ _ hN] at h1
    rw [he, list_ofFn_get! _ _ hN] at h2
    exact ⟨h1.symm, h2.symm⟩
  have hle' : ∀ x ∈ region.val, x.start.val ≤ x.«end».val := by
    intro x hx
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
    rw [(hget i hi).1, (hget i hi).2]
    exact hle _
  have hexts : pb_exts region = List.ofFn r.ext := by
    apply List.ext_getElem (by simp [pb_exts, ← hl, Slice.length])
    intro i h1 _
    have h1' : i < region.val.length := by simpa [pb_exts] using h1
    simp only [pb_exts, List.getElem_map, List.getElem_ofFn, Region.ext]
    rw [(hget i h1').1, (hget i h1').2]
  have hsize : r.size = (pb_exts region).prod := by
    rw [hexts, Fin.prod_ofFn]
    rfl
  have hnoinv : (region.val.drop 0).any (fun x => decide (x.«end».val < x.start.val)) = false := by
    simp only [List.drop_zero, List.any_eq_false, decide_eq_true_eq, not_lt]
    exact hle'
  have hzero : (region.val.drop 0).any (fun x => decide (x.«end».val = x.start.val)) =
      decide (0 ∈ pb_exts region) := by
    rw [Bool.eq_iff_iff]
    simp only [List.drop_zero, List.any_eq_true, decide_eq_true_eq, pb_exts, List.mem_map]
    constructor
    · rintro ⟨x, hx, he⟩
      exact ⟨x, hx, by omega⟩
    · rintro ⟨x, hx, he⟩
      exact ⟨x, hx, by have := hle' x hx; omega⟩
  unfold region_spatial_len
  rw [pb_region_has_zero_spec]
  unfold pb_hz
  rw [hnoinv, hzero]
  unfold PencilSpec.Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec
  rw [← hexts, hsize]
  by_cases hz : 0 ∈ pb_exts region
  · simp [hz, List.prod_eq_zero hz]
  · obtain ⟨v, hv, hpost⟩ := wp_spec_to_exists (pb_product_spec region fun a ha => by
      rw [starts_get _ _ ha, ends_get _ _ ha]; exact hle' _ (List.getElem_mem ha))
    simp only [hz, decide_false, Bool.false_eq_true, ↓reduceIte, Bool.false_or]
    refine ⟨v, by simpa using hv, ?_⟩
    cases v with
    | Ok p =>
      have h1 : (pb_exts region).prod ≤ Usize.max := hpost ▸ usize_val_le_max p
      simp [h1, hpost]
    | Err e =>
      have hlt : ∀ a < region.length, (starts region)[a]! < (ends region)[a]! := by
        intro a ha
        have hle_a := hle' _ (List.getElem_mem ha)
        have hne_a : (region.val[a]).«end».val - (region.val[a]).start.val ≠ 0 :=
          fun h0 => hz (List.mem_map.2 ⟨_, List.getElem_mem ha, h0⟩)
        rw [starts_get _ _ ha, ends_get _ _ ha]; omega
      simp [hpost.1, Nat.not_le.2 (hpost.2 hlt)]

theorem peer_scaled_spec (a b c d batch : Std.Usize) :
    ∃ res, peer_scaled a b c d batch = ok res ∧
      ((∃ v, res = .Ok v) ↔
        a.val * batch.val ≤ Usize.max ∧ b.val * batch.val ≤ Usize.max ∧
        c.val * batch.val ≤ Usize.max ∧ d.val * batch.val ≤ Usize.max) ∧
      (∀ w x y z, res = .Ok (w, x, y, z) →
        w.val = a.val * batch.val ∧ x.val = b.val * batch.val ∧
        y.val = c.val * batch.val ∧ z.val = d.val * batch.val) ∧
      (∀ e, res = .Err e → e = .CountOverflow) := by
  have ha := Usize.checked_mul_bv_spec a batch
  have hb := Usize.checked_mul_bv_spec b batch
  have hc := Usize.checked_mul_bv_spec c batch
  have hd := Usize.checked_mul_bv_spec d batch
  unfold peer_scaled
  cases h1 : Usize.checked_mul a batch <;> rw [h1] at ha <;>
  cases h2 : Usize.checked_mul b batch <;> rw [h2] at hb <;>
  cases h3 : Usize.checked_mul c batch <;> rw [h3] at hc <;>
  cases h4 : Usize.checked_mul d batch <;> rw [h4] at hd <;>
  simp only at ha hb hc hd <;> simp [lift] <;>
  first
  | omega
  | exact ⟨ha.1, hb.1, hc.1, hd.1, fun _ _ _ _ h1 h2 h3 h4 =>
      ⟨h1 ▸ ha.2.1, h2 ▸ hb.2.1, h3 ▸ hc.2.1, h4 ▸ hd.2.1⟩⟩

theorem checked_mpi_count_spec (count disp : Std.Usize) (chk : Bool) (cmax : Std.Usize) :
    checked_mpi_count count disp chk cmax =
      ok (if cmax.val < count.val ∨ (chk = true ∧ cmax.val < disp.val) ∨
            Usize.max < count.val + disp.val
          then .Err .CountOverflow else .Ok count) := by
  have hadd := Usize.checked_add_bv_spec count disp
  unfold checked_mpi_count
  cases h : Usize.checked_add count disp <;> rw [h] at hadd <;> cases chk <;>
    simp [lift, hadd] <;> split_ifs <;> simp_all <;> omega

theorem checked_partition_count_spec (count disp total : Std.Usize) (chk : Bool)
    (cmax : Std.Usize) :
    checked_partition_count count disp total chk cmax =
      ok (if cmax.val < count.val ∨ (chk = true ∧ cmax.val < disp.val) ∨
            Usize.max < count.val + disp.val
          then .Err .CountOverflow
          else if total.val < count.val + disp.val then .Err .PreparationFailed
          else .Ok count) := by
  have hadd := Usize.checked_add_bv_spec count disp
  unfold checked_partition_count
  rw [checked_mpi_count_spec]
  split_ifs with h1 h2
  · simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  · cases h : Usize.checked_add count disp <;> rw [h] at hadd <;>
      simp [core.result.Result.Insts.CoreOpsTry.branch, lift] <;> omega
  · cases h : Usize.checked_add count disp <;> rw [h] at hadd <;>
      simp [core.result.Result.Insts.CoreOpsTry.branch, lift] <;> omega

theorem plan_descriptor_len_spec (n m : Std.Usize) :
    ∃ res, plan_descriptor_len n m = ok res ∧
      (6 + 4 * m.val + 4 * n.val ≤ Usize.max →
        ∃ v : Std.Usize, res = .Ok v ∧ v.val = 6 + 4 * m.val + 4 * n.val) ∧
      (Usize.max < 6 + 4 * m.val + 4 * n.val → res = .Err .CountOverflow) := by
  have h4 : (4#usize : Std.Usize).val = 4 := rfl
  have h6 : (6#usize : Std.Usize).val = 6 := rfl
  have ha := Usize.checked_add_bv_spec n m
  unfold plan_descriptor_len
  cases h1 : Usize.checked_add n m with
  | none => rw [h1] at ha; simp only at ha; simp [lift]; omega
  | some z1 =>
    rw [h1] at ha; simp only at ha; obtain ⟨-, hz1, -⟩ := ha
    have hm := Usize.checked_mul_bv_spec z1 4#usize
    cases h2 : Usize.checked_mul z1 4#usize with
    | none => rw [h2] at hm; simp only [h4] at hm; simp [lift, h2]; omega
    | some z2 =>
      rw [h2] at hm; simp only [h4] at hm; obtain ⟨-, hz2, -⟩ := hm
      have hb := Usize.checked_add_bv_spec 6#usize z2
      cases h3 : Usize.checked_add 6#usize z2 <;> rw [h3] at hb <;> simp only [h6] at hb <;>
        simp [lift, h2, h3] <;> omega

end PencilSpec.Impl.Array.Transpose.Regions
