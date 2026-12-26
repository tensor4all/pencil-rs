import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal

/-! The axis-fused local transpose plan enumerates the same offset pairs as the raw axes. -/
namespace PencilSpec.Algorithm.Array.Transpose.FusedPlan

open PencilSpec.Algorithm.Array.ArrayLayout

open Finset
open Transpose.LayoutAndLocal

/-! ## Axis-fused local transpose plan (`FusedPlan`) -/
section FusedPlan

/-- One axis in a fused local transpose plan. -/
structure FusedAxis where
  ext : ℕ
  srcStride : ℕ
  dstStride : ℕ
  deriving DecidableEq, Inhabited

/-- One step of `fuse_transpose_axes`. -/
def fuseStep (acc : List FusedAxis) (ext ss ds : ℕ) : List FusedAxis :=
  if ext ≤ 1 then acc
  else match acc.reverse with
    | last :: revInit =>
      if ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext then
        revInit.reverse ++ [{ last with ext := last.ext * ext }]
      else
        acc ++ [{ ext := ext, srcStride := ss, dstStride := ds }]
    | [] => [{ ext := ext, srcStride := ss, dstStride := ds }]

/-- Raw axis triples `(ext, srcStride, dstStride)` in destination memory order. -/
def rawAxisTriples {N : ℕ} (Ls Ld : Layout N) : List (ℕ × ℕ × ℕ) :=
  List.ofFn fun p : Fin N =>
    let a := Ld.perm p
    (Ls.ext a, Ls.stride a, Ld.stride a)

/-- The fused axis list computed by `fuse_transpose_axes`. -/
def fuseAxes {N : ℕ} (Ls Ld : Layout N) : List FusedAxis :=
  (rawAxisTriples Ls Ld).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []

/-- First index in `axes` whose source stride is `1` (`find_unit_stride`). -/
def fusedSrcUnitAxis (axes : List FusedAxis) : Option ℕ :=
  (List.range axes.length).find? (fun k => decide (axes[k]!.srcStride = 1))

/-- Every `(srcOffset, dstOffset)` pair visited by iterating all coordinates in `0 ..< ext_k` for
each fused axis, in column-major order of the list. -/
def fusedOffsetPairs : List FusedAxis → List (ℕ × ℕ)
  | [] => [(0, 0)]
  | a :: rest =>
    (fusedOffsetPairs rest).flatMap fun (s, d) =>
      (List.range a.ext).map fun c => (s + c * a.srcStride, d + c * a.dstStride)

/-- Every `(srcOffset, dstOffset)` pair visited by iterating raw triples directly. -/
def rawOffsetPairs : List (ℕ × ℕ × ℕ) → List (ℕ × ℕ)
  | [] => [(0, 0)]
  | (e, ss, ds) :: rest =>
    (rawOffsetPairs rest).flatMap fun (s, d) =>
      (List.range e).map fun c => (s + c * ss, d + c * ds)

theorem fusedOffsetPairs_append (xs ys : List FusedAxis) :
    fusedOffsetPairs (xs ++ ys) =
      (fusedOffsetPairs ys).flatMap fun (sy, dy) =>
        (fusedOffsetPairs xs).map fun (sx, dx) => (sy + sx, dy + dx) := by
  induction xs with
  | nil =>
    simp [fusedOffsetPairs]
  | cons a xs ih =>
    simp only [List.cons_append, fusedOffsetPairs, ih, List.flatMap_assoc, List.flatMap_map,
      List.map_flatMap, List.map_map]
    congr 1; funext p; congr 1; funext q; congr 1; funext c
    ext <;> dsimp <;> omega

theorem rawOffsetPairs_append (xs ys : List (ℕ × ℕ × ℕ)) :
    rawOffsetPairs (xs ++ ys) =
      (rawOffsetPairs ys).flatMap fun (sy, dy) =>
        (rawOffsetPairs xs).map fun (sx, dx) => (sy + sx, dy + dx) := by
  induction xs with
  | nil =>
    simp [rawOffsetPairs]
  | cons t xs ih =>
    rcases t with ⟨e, ss, ds⟩
    simp only [List.cons_append, rawOffsetPairs, ih, List.flatMap_assoc, List.flatMap_map,
      List.map_flatMap, List.map_map]
    congr 1; funext p; congr 1; funext q; congr 1; funext c
    ext <;> dsimp <;> omega

theorem fusedOffsetPairs_singleton (a : FusedAxis) :
    fusedOffsetPairs [a] = (List.range a.ext).map fun c => (c * a.srcStride, c * a.dstStride) := by
  simp [fusedOffsetPairs]

/-- Fusing two contiguous axes `(e₁, s₁, d₁)` and `(e₂, s₁ * e₁, d₁ * e₁)` into `(e₁ * e₂, s₁,
d₁)` generates the exact same list of `(srcOff, dstOff)` pairs. -/
theorem fusedOffsetPairs_coalesce (e1 e2 s1 d1 : ℕ) :
    fusedOffsetPairs [⟨e1, s1, d1⟩, ⟨e2, s1 * e1, d1 * e1⟩] =
      fusedOffsetPairs [⟨e1 * e2, s1, d1⟩] := by
  simp only [fusedOffsetPairs, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    Nat.zero_add, List.flatMap_map]
  induction e2 with
  | zero => simp
  | succ k ih =>
    rw [Nat.mul_succ, List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, ih, List.range_add, List.map_append, List.map_map]
    congr 1
    congr 1; funext c
    ext <;> dsimp <;> rw [Nat.add_mul] <;>
      simp [Nat.mul_comm, Nat.mul_left_comm]

private lemma fuseStep_eq (acc : List FusedAxis) (ext ss ds : ℕ) :
    (ext ≤ 1 ∧ fuseStep acc ext ss ds = acc) ∨
    (1 < ext ∧ acc = [] ∧ fuseStep acc ext ss ds = [⟨ext, ss, ds⟩]) ∨
    (∃ p last, 1 < ext ∧ acc = p ++ [last] ∧
      ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext ∧
      fuseStep acc ext ss ds = p ++ [{ last with ext := last.ext * ext }]) ∨
    (∃ p last, 1 < ext ∧ acc = p ++ [last] ∧
      ¬(ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext) ∧
      fuseStep acc ext ss ds = acc ++ [⟨ext, ss, ds⟩]) := by
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · exact Or.inl ⟨hle, by simp [hle]⟩
  · have hext : 1 < ext := by omega
    cases hrev : acc.reverse with
    | nil =>
      exact Or.inr (Or.inl ⟨hext, List.reverse_eq_nil_iff.mp hrev, by simp [hle]⟩)
    | cons last revInit =>
      have hacc : acc = revInit.reverse ++ [last] := by
        simpa [List.reverse_cons] using congrArg List.reverse hrev
      by_cases hm : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · exact Or.inr (Or.inr (Or.inl ⟨revInit.reverse, last, hext, hacc, hm.1, hm.2,
          by simp [hle, hm.1, hm.2]⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨revInit.reverse, last, hext, hacc, hm,
          by simp [hle, hm]⟩))

/-- One `fuseStep` appends `(ext, ss, ds)` while preserving the exact list of `(srcOffset,
dstOffset)` pairs for any positive extent `ext > 0`. -/
theorem fusedOffsetPairs_fuseStep (acc : List FusedAxis) {ext ss ds : ℕ} (hext : 0 < ext) :
    fusedOffsetPairs (fuseStep acc ext ss ds) =
      (List.range ext).flatMap fun c =>
        (fusedOffsetPairs acc).map fun (sa, da) => (sa + c * ss, da + c * ds) := by
  have happEq (xs : List FusedAxis) :
      fusedOffsetPairs (xs ++ [⟨ext, ss, ds⟩]) =
        (List.range ext).flatMap fun c =>
          (fusedOffsetPairs xs).map fun (sa, da) => (sa + c * ss, da + c * ds) := by
    rw [fusedOffsetPairs_append, fusedOffsetPairs_singleton, List.flatMap_map]
    congr 1; funext c; dsimp; congr 1; funext ⟨sa, da⟩; ext <;> dsimp <;> omega
  rcases fuseStep_eq acc ext ss ds with
    ⟨hle, hstep⟩ | ⟨_, hacc, hstep⟩ | ⟨p, last, _, hacc, hss, hds, hstep⟩ | ⟨_, _, _, _, _, hstep⟩
  · obtain rfl : ext = 1 := by omega
    simp [hstep, List.range_one]
  · rw [hstep, hacc]; exact happEq []
  · rw [hstep, ← happEq acc, hacc, hss, hds, List.append_assoc,
      fusedOffsetPairs_append p, fusedOffsetPairs_append p,
      show [last] ++ [⟨ext, last.srcStride * last.ext, last.dstStride * last.ext⟩] =
        [⟨last.ext, last.srcStride, last.dstStride⟩,
          ⟨ext, last.srcStride * last.ext, last.dstStride * last.ext⟩] from rfl,
      fusedOffsetPairs_coalesce]
  · rw [hstep, happEq]

/-- **Semantic preservation of axis fusion.** For any layouts over the same non-empty box,
iterating the fused axes visits the exact same list of `(srcOffset, dstOffset)` pairs as
iterating the raw destination-order axes directly. -/
theorem fuseAxes_offsetPairs_eq {N : ℕ} (Ls Ld : Layout N) (hpos : 0 < Ls.localLen) :
    fusedOffsetPairs (fuseAxes Ls Ld) = rawOffsetPairs (rawAxisTriples Ls Ld) := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ t ∈ xs, 0 < t.1) →
      fusedOffsetPairs (xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc) =
        (rawOffsetPairs xs).flatMap fun (sx, dx) =>
          (fusedOffsetPairs acc).map fun (sa, da) => (sa + sx, da + dx) := by
    intro xs
    induction xs with
    | nil =>
      intro acc _
      simp [rawOffsetPairs]
    | cons t xs ih =>
      intro acc hxs
      rcases t with ⟨e, ss, ds⟩
      simp only [List.foldl_cons, rawOffsetPairs]
      rw [ih _ (fun u hu => hxs u (List.mem_cons_of_mem _ hu)),
        fusedOffsetPairs_fuseStep acc (hxs _ (List.mem_cons_self ..))]
      simp only [List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.map_map]
      congr 1; funext p; congr 1; funext c; congr 1; funext q
      ext <;> dsimp <;> omega
  unfold fuseAxes
  rw [go _ [] (by
    intro t ht
    simp only [rawAxisTriples, List.mem_ofFn] at ht
    rcases ht with ⟨p, rfl⟩
    exact hext _)]
  simp [fusedOffsetPairs]

/-- Evaluating `rawOffsetPairs` on `rawAxisTriples Ls Ld` lists `(Ls.off g, Ld.off g)` for every
in-box coordinate `g`, indexed directly by destination offset `k = Ld.off g`. -/
theorem rawOffsetPairs_length {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) :
    (rawOffsetPairs (rawAxisTriples Ls Ld)).length = Ls.localLen := by
  have go : ∀ xs : List (ℕ × ℕ × ℕ), (rawOffsetPairs xs).length = (xs.map (·.1)).prod := by
    intro xs
    induction xs with
    | nil => simp [rawOffsetPairs]
    | cons t xs ih =>
      rcases t with ⟨e, ss, ds⟩
      simp only [rawOffsetPairs, List.length_flatMap, List.map_cons, List.prod_cons]
      have hlen : ((rawOffsetPairs xs).map fun p => ((List.range e).map fun c =>
          (p.1 + c * ss, p.2 + c * ds)).length).sum = (rawOffsetPairs xs).length * e := by
        simp [List.map_const', List.sum_replicate, Nat.mul_comm]
      rw [hlen, ih, Nat.mul_comm]
  rw [go, rawAxisTriples, List.map_ofFn, List.prod_ofFn]
  simp only [Function.comp_def]
  have hEq : (∏ p : Fin N, Ls.ext (Ld.perm p)) = ∏ p : Fin N, Ld.memExt p :=
    Finset.prod_congr rfl fun p _ => hbox.ext_eq (Ld.perm p)
  rw [hEq, ← Layout.localLen_eq_memProd, ← hbox.localLen_eq]

private lemma flatMap_const_getElem {α β : Type} (xs : List α) (e : ℕ) (g : α → List β)
    (hg : ∀ p, (g p).length = e) {i j : ℕ} (hi : i < xs.length) (hj : j < e) :
    ∃ hlt : j + e * i < (xs.flatMap g).length,
      (xs.flatMap g)[j + e * i]'hlt = (g (xs[i]'hi))[j]'(by rw [hg]; exact hj) := by
  induction xs generalizing i with
  | nil => cases hi
  | cons x xs ih =>
    cases i with
    | zero =>
      simp only [List.flatMap_cons, Nat.mul_zero, Nat.add_zero]
      refine ⟨by rw [List.length_append, hg]; omega, ?_⟩
      rw [List.getElem_append_left (by rw [hg]; exact hj)]; rfl
    | succ i =>
      obtain ⟨hlt', hget⟩ := ih (Nat.lt_of_succ_lt_succ hi)
      have hidx : j + e * (i + 1) = e + (j + e * i) := by rw [Nat.mul_succ]; omega
      simp only [List.flatMap_cons, hidx]
      refine ⟨by rw [List.length_append, hg]; omega, ?_⟩
      rw [List.getElem_append_right (by rw [hg]; omega)]
      simpa [hg] using hget

private lemma rawOffsetPairs_getElem :
    ∀ (xs : List (ℕ × ℕ × ℕ)) (cs : List ℕ),
      List.Forall₂ (· < ·) cs (xs.map (·.1)) →
      ∃ hlt : colMajorOffset (xs.map (·.1)) cs < (rawOffsetPairs xs).length,
        (rawOffsetPairs xs)[colMajorOffset (xs.map (·.1)) cs]'hlt =
          ((List.zipWith (fun c t => c * t.2.1) cs xs).sum,
           (List.zipWith (fun c t => c * t.2.2) cs xs).sum)
  | [], [], _ => ⟨by simp [rawOffsetPairs, colMajorOffset], rfl⟩
  | (e, ss, ds) :: rest, c :: cs, h => by
    obtain ⟨hc, hcs⟩ := List.forall₂_cons.mp h
    obtain ⟨hlt', hget⟩ := rawOffsetPairs_getElem rest cs hcs
    change c < e at hc
    obtain ⟨hlt, hflat⟩ := flatMap_const_getElem (rawOffsetPairs rest) e
      (fun (s, d) => (List.range e).map fun ci => (s + ci * ss, d + ci * ds))
      (fun ⟨_, _⟩ => by simp) hlt' hc
    refine ⟨by simpa only [rawOffsetPairs, List.map_cons, colMajorOffset] using hlt, ?_⟩
    show (List.flatMap _ (rawOffsetPairs rest))[c + e * colMajorOffset (rest.map (·.1)) cs]'hlt =
      (c * ss + (List.zipWith (fun c t => c * t.2.1) cs rest).sum,
       c * ds + (List.zipWith (fun c t => c * t.2.2) cs rest).sum)
    rw [hflat, hget]; simp [Nat.add_comm]

private lemma sum_zipWith_ofFn {n : ℕ} {α β : Type} (f : α → β → ℕ) (u : Fin n → α) (v : Fin n → β) :
    (List.zipWith f (List.ofFn u) (List.ofFn v)).sum = ∑ p, f (u p) (v p) := by
  induction n with
  | zero => simp
  | succ n ih => simp [List.ofFn_succ, Fin.sum_univ_succ, ih]

/-- For every in-box coordinate `g`, the `(Ld.off g)`-th entry of `fusedOffsetPairs (fuseAxes Ls
Ld)` is `(Ls.off g, Ld.off g)`. -/
theorem fuseAxes_offsetPairs_getElem {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (g : Fin N → ℕ) (hg : Ls.inBox g) :
    ∃ hlt : Ld.off g < (fusedOffsetPairs (fuseAxes Ls Ld)).length,
      (fusedOffsetPairs (fuseAxes Ls Ld))[Ld.off g]'hlt = (Ls.off g, Ld.off g) := by
  have hgD : Ld.inBox g := (hbox.inBox_iff g).mp hg
  have hpos : 0 < Ls.localLen := by
    rw [hbox.localLen_eq]; exact (Nat.zero_le _).trans_lt (Layout.off_lt_localLen Ld g hgD)
  rw [fuseAxes_offsetPairs_eq Ls Ld hpos]
  have hmap : (rawAxisTriples Ls Ld).map (·.1) = List.ofFn Ld.memExt := by
    unfold Layout.memExt; simp [rawAxisTriples, Function.comp_def, hbox.ext_eq]
  have hb : List.Forall₂ (· < ·) (List.ofFn (Ld.memIdx g)) ((rawAxisTriples Ls Ld).map (·.1)) := by
    rw [hmap, forall₂_ofFn]
    intro p; have := hgD (Ld.perm p); simp only [Layout.memIdx, Layout.memExt, Layout.ext]; omega
  obtain ⟨hlt, hget⟩ := rawOffsetPairs_getElem (rawAxisTriples Ls Ld) (List.ofFn (Ld.memIdx g)) hb
  have hidx : colMajorOffset ((rawAxisTriples Ls Ld).map (·.1)) (List.ofFn (Ld.memIdx g)) =
      Ld.off g := by
    rw [hmap, ← finColOff_eq_colMajorOffset, finColOff_eq_finColMajor, ← Layout.off_eq_finColMajor_mem]
  have hzip (L : Layout N) (f : ℕ × ℕ × ℕ → ℕ)
      (hf : ∀ p, f (Ls.ext (Ld.perm p), Ls.stride (Ld.perm p), Ld.stride (Ld.perm p)) =
        L.stride (Ld.perm p)) (hlo : ∀ a, Ld.lo a = L.lo a) :
      (List.zipWith (fun c t => c * f t) (List.ofFn (Ld.memIdx g)) (rawAxisTriples Ls Ld)).sum =
        L.off g := by
    rw [rawAxisTriples, sum_zipWith_ofFn]
    unfold Layout.off
    rw [← Equiv.sum_comp Ld.perm (fun a => (g a - L.lo a) * L.stride a)]
    exact Finset.sum_congr rfl fun p _ => by simp [Layout.memIdx, hf, hlo]
  refine ⟨hidx ▸ hlt, ?_⟩
  have hget' : (rawOffsetPairs (rawAxisTriples Ls Ld))[Ld.off g]'(hidx ▸ hlt) =
      ((List.zipWith (fun c t => c * t.2.1) (List.ofFn (Ld.memIdx g)) (rawAxisTriples Ls Ld)).sum,
       (List.zipWith (fun c t => c * t.2.2) (List.ofFn (Ld.memIdx g)) (rawAxisTriples Ls Ld)).sum) := by
    simpa [hidx] using hget
  simpa [hzip Ls (·.2.1) (fun _ => rfl) (fun a => (hbox.1 a).symm),
    hzip Ld (·.2.2) (fun _ => rfl) (fun _ => rfl)] using hget'

theorem fuseStep_ext_gt_one {acc : List FusedAxis} {ext ss ds : ℕ}
    (hacc : ∀ a ∈ acc, 1 < a.ext) :
    ∀ a ∈ fuseStep acc ext ss ds, 1 < a.ext := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨hext, _, h⟩ | ⟨p, last, hext, haccEq, _, _, h⟩ | ⟨_, _, hext, _, _, h⟩ <;> rw [h]
  · exact hacc
  · intro a ha; obtain rfl := List.mem_singleton.mp ha; exact hext
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a (haccEq ▸ List.mem_append_left _ ha)
    · obtain rfl := List.mem_singleton.mp ha
      exact lt_of_lt_of_le (hacc last (by simp [haccEq])) (Nat.le_mul_of_pos_right _ (by omega))
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a ha
    · obtain rfl := List.mem_singleton.mp ha; exact hext

theorem fuseStep_prod (acc : List FusedAxis) {ext ss ds : ℕ} (hext : 0 < ext) :
    ((fuseStep acc ext ss ds).map (·.ext)).prod = (acc.map (·.ext)).prod * ext := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨hle, h⟩ | ⟨_, hacc, h⟩ | ⟨_, _, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ <;> rw [h]
  · obtain rfl : ext = 1 := by omega
    simp
  · simp [hacc]
  · simp [hacc, List.map_append, List.prod_append, Nat.mul_assoc]
  · simp [List.map_append, List.prod_append]

theorem fuseStep_length_le (acc : List FusedAxis) (ext ss ds : ℕ) :
    (fuseStep acc ext ss ds).length ≤ acc.length + 1 := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ <;> rw [h]
  · omega
  · simp
  · simp [hacc]
  · simp

theorem fuseStep_preserves_head_strides {acc : List FusedAxis} (hne : acc ≠ [])
    (ext ss ds : ℕ) :
    ∃ hne' : fuseStep acc ext ss ds ≠ [],
      ((fuseStep acc ext ss ds).head hne').srcStride = (acc.head hne).srcStride ∧
      ((fuseStep acc ext ss ds).head hne').dstStride = (acc.head hne).dstStride := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, hacc, _⟩ | ⟨p, last, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
  · rw [h]; exact ⟨hne, rfl, rfl⟩
  · exact absurd hacc hne
  · rw [h]; cases p <;> subst hacc <;> exact ⟨by simp, rfl, rfl⟩
  · rw [h]; cases acc with
    | nil => exact absurd rfl hne
    | cons _ _ => exact ⟨by simp, rfl, rfl⟩

theorem fuseStep_preserves_srcStride_mem {acc : List FusedAxis} {s : ℕ}
    (hmem : ∃ a ∈ acc, a.srcStride = s) (ext ss ds : ℕ) :
    ∃ a ∈ fuseStep acc ext ss ds, a.srcStride = s := by
  rcases hmem with ⟨a, ha, hs⟩
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, hacc, _⟩ | ⟨p, last, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
  · rw [h]; exact ⟨a, ha, hs⟩
  · simp [hacc] at ha
  · rw [h]
    rcases List.mem_append.mp (hacc ▸ ha) with ha' | ha'
    · exact ⟨a, List.mem_append_left _ ha', hs⟩
    · obtain rfl := List.mem_singleton.mp ha'
      exact ⟨{ a with ext := a.ext * ext }, by simp, hs⟩
  · rw [h]; exact ⟨a, List.mem_append_left _ ha, hs⟩

theorem fuseStep_inserts_srcStride_one {acc : List FusedAxis}
    (hgt : ∀ a ∈ acc, 1 < a.ext) (hpos : ∀ a ∈ acc, 0 < a.srcStride)
    {ext ds : ℕ} (hext : 1 < ext) :
    ∃ a ∈ fuseStep acc ext 1 ds, a.srcStride = 1 := by
  rcases fuseStep_eq acc ext 1 ds with
    ⟨hle, _⟩ | ⟨_, _, h⟩ | ⟨_, last, _, hacc, h1, _, _⟩ | ⟨_, _, _, _, _, h⟩
  · omega
  · exact ⟨⟨ext, 1, ds⟩, by simp [h], rfl⟩
  · have := Nat.mul_le_mul (hpos last (by simp [hacc])) (hgt last (by simp [hacc])); omega
  · exact ⟨⟨ext, 1, ds⟩, by simp [h], rfl⟩

private lemma fuseStep_srcStride_pos {acc : List FusedAxis} {ext ss ds : ℕ}
    (hacc : ∀ a ∈ acc, 0 < a.srcStride) (hss : 0 < ss) :
    ∀ a ∈ fuseStep acc ext ss ds, 0 < a.srcStride := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, last, _, haccEq, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ <;> rw [h]
  · exact hacc
  · intro a ha; obtain rfl := List.mem_singleton.mp ha; exact hss
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a (haccEq ▸ List.mem_append_left _ ha)
    · obtain rfl := List.mem_singleton.mp ha; exact hacc last (by simp [haccEq])
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a ha
    · obtain rfl := List.mem_singleton.mp ha; exact hss

private lemma fuseStep_foldl_empty (xs : List (ℕ × ℕ × ℕ)) (hxs : ∀ t ∈ xs, t.1 ≤ 1) :
    xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = [] := by
  induction xs with
  | nil => rfl
  | cons t xs ih =>
    simp only [List.foldl_cons, fuseStep, hxs t (List.mem_cons_self ..), ↓reduceIte]
    exact ih (fun u hu => hxs u (List.mem_cons_of_mem _ hu))

private lemma fuseStep_foldl_ext_gt_one (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis)
    (hacc : ∀ a ∈ acc, 1 < a.ext) :
    ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 1 < a.ext := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons t xs ih => exact ih _ (fuseStep_ext_gt_one hacc)

private lemma fuseStep_foldl_srcStride_pos (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis)
    (hacc : ∀ a ∈ acc, 0 < a.srcStride) (hxs : ∀ t ∈ xs, 0 < t.2.1) :
    ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 0 < a.srcStride := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons t xs ih =>
    exact ih _ (fuseStep_srcStride_pos hacc (hxs t (List.mem_cons_self ..)))
      (fun u hu => hxs u (List.mem_cons_of_mem _ hu))

/-- Every fused axis has extent strictly greater than `1`. -/
theorem fuseAxes_ext_gt_one {N : ℕ} (Ls Ld : Layout N) :
    ∀ a ∈ fuseAxes Ls Ld, 1 < a.ext :=
  fuseStep_foldl_ext_gt_one _ [] (by simp)

/-- The product of the fused extents equals `Ls.localLen`. -/
theorem fuseAxes_prod {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) :
    ((fuseAxes Ls Ld).map (·.ext)).prod = Ls.localLen := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ t ∈ xs, 0 < t.1) →
      ((xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).map (·.ext)).prod =
        (acc.map (·.ext)).prod * (xs.map (·.1)).prod := by
    intro xs
    induction xs with
    | nil => intro acc _; simp
    | cons t xs ih =>
      intro acc hxs
      simp only [List.foldl_cons, List.map_cons, List.prod_cons]
      rw [ih _ (fun u hu => hxs u (List.mem_cons_of_mem _ hu)),
        fuseStep_prod acc (hxs t (List.mem_cons_self ..)), Nat.mul_assoc]
  unfold fuseAxes
  rw [go _ [] (by
    intro t ht; simp only [rawAxisTriples, List.mem_ofFn] at ht; rcases ht with ⟨p, rfl⟩; exact hext _)]
  simp only [List.map_nil, List.prod_nil, Nat.one_mul, rawAxisTriples, List.map_ofFn,
    List.prod_ofFn, Function.comp_def]
  have hEq : (∏ p : Fin N, Ls.ext (Ld.perm p)) = ∏ p : Fin N, Ld.memExt p :=
    Finset.prod_congr rfl fun p _ => hbox.ext_eq (Ld.perm p)
  rw [hEq, ← Layout.localLen_eq_memProd, ← hbox.localLen_eq]

/-- Every axis in `fuseAxes Ls Ld` has positive `srcStride` when `0 < Ls.localLen`. -/
theorem fuseAxes_srcStride_pos {N : ℕ} (Ls Ld : Layout N) (hpos : 0 < Ls.localLen) :
    ∀ a ∈ fuseAxes Ls Ld, 0 < a.srcStride := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hstridePos : ∀ a : Fin N, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => Nat.ne_of_gt (hext (Ls.perm q)))
  exact fuseStep_foldl_srcStride_pos _ [] (by simp) (by
    intro t ht; simp only [rawAxisTriples, List.mem_ofFn] at ht; rcases ht with ⟨p, rfl⟩; exact hstridePos _)

private lemma first_nonunit_axis {N : ℕ} (L Ls Ld : Layout N) (hext : ∀ a, 0 < L.ext a)
    (hne : fuseAxes Ls Ld ≠ []) (hL : ∀ a, Ls.ext a = L.ext a) :
    ∃ p0 : Fin N, 1 < L.ext (L.perm p0) ∧ (∀ q < p0, L.ext (L.perm q) = 1) ∧
      L.stride (L.perm p0) = 1 := by
  have hex : ∃ p : Fin N, 1 < L.ext (L.perm p) := by
    by_contra hall; push Not at hall
    exact hne (fuseStep_foldl_empty (rawAxisTriples Ls Ld) fun t ht => by
      obtain ⟨p, rfl⟩ := List.mem_ofFn.mp ht
      simpa [hL] using hall (L.perm.symm (Ld.perm p)))
  let p0 : Fin N := Fin.find (p := fun p : Fin N => 1 < L.ext (L.perm p)) hex
  have hmin : ∀ q < p0, L.ext (L.perm q) = 1 := fun q hq => by
    have := Fin.find_min hex hq; have := hext (L.perm q); omega
  refine ⟨p0, Fin.find_spec hex, hmin, ?_⟩
  rw [Layout.stride_perm]
  exact Finset.prod_eq_one fun q hq => hmin q (Finset.mem_filter.mp hq).2

private lemma fuseAxes_split_at {N : ℕ} (Ls Ld : Layout N) (p : Fin N) :
    fuseAxes Ls Ld = ((rawAxisTriples Ls Ld).drop (p.val + 1)).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2)
      (fuseStep (((rawAxisTriples Ls Ld).take p.val).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])
        (Ls.ext (Ld.perm p)) (Ls.stride (Ld.perm p)) (Ld.stride (Ld.perm p))) := by
  unfold fuseAxes
  conv_lhs => rw [← List.take_append_drop p.val (rawAxisTriples Ls Ld), List.foldl_append]
  rw [List.drop_eq_getElem_cons (by simp [rawAxisTriples]), List.foldl_cons]
  simp [rawAxisTriples]

/-- If the fused plan is non-empty, its leading axis (`index 0`) has `dstStride = 1`. -/
theorem fuseAxes_head_dstStride_one {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ((fuseAxes Ls Ld).head hne).dstStride = 1 := by
  have hextD : ∀ a, 0 < Ld.ext a := fun a => hbox.ext_eq a ▸ Layout.ext_pos Ls hpos a
  obtain ⟨p0, hp0_gt, hp0_min, hd1⟩ := first_nonunit_axis Ld Ls Ld hextD hne hbox.ext_eq
  have hlen : (rawAxisTriples Ls Ld).length = N := by simp [rawAxisTriples]
  have htake : ((rawAxisTriples Ls Ld).take p0.val).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = [] :=
    fuseStep_foldl_empty _ fun t ht => by
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ht
      rw [List.length_take] at hi; rw [List.getElem_take]
      have hiN : i < N := lt_of_lt_of_le (lt_of_lt_of_le hi (min_le_left _ _)) (le_of_lt p0.isLt)
      have hip : (⟨i, hiN⟩ : Fin N) < p0 := Fin.lt_def.mpr (lt_of_lt_of_le hi (min_le_left _ _))
      simpa [rawAxisTriples, hbox.ext_eq] using le_of_eq (hp0_min ⟨i, hiN⟩ hip)
  have hEq : fuseAxes Ls Ld = ((rawAxisTriples Ls Ld).drop (p0.val + 1)).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [⟨Ls.ext (Ld.perm p0), Ls.stride (Ld.perm p0), 1⟩] := by
    rw [fuseAxes_split_at Ls Ld p0, htake]
    simp [fuseStep, show ¬ Ls.ext (Ld.perm p0) ≤ 1 by rw [hbox.ext_eq]; omega, hd1]
  have hFold : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis) (h0 : acc ≠ []),
      ∃ hne' : xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc ≠ [],
        ((xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).head hne').dstStride =
          (acc.head h0).dstStride := by
    intro xs; induction xs with
    | nil => intro acc h0; exact ⟨h0, rfl⟩
    | cons t xs ih =>
      intro acc h0
      obtain ⟨h1, -, hd⟩ := fuseStep_preserves_head_strides h0 t.1 t.2.1 t.2.2
      obtain ⟨h2, hd'⟩ := ih _ h1
      exact ⟨h2, hd'.trans hd⟩
  obtain ⟨_, hhead⟩ := hFold ((rawAxisTriples Ls Ld).drop (p0.val + 1)) _ (List.cons_ne_nil _ _)
  simpa [hEq] using hhead

/-- Whenever the fused plan is non-empty, some fused axis has `srcStride = 1`. -/
theorem fuseAxes_exists_srcStride_one {N : ℕ} (Ls Ld : Layout N)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ∃ a ∈ fuseAxes Ls Ld, a.srcStride = 1 := by
  have hext : ∀ a, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hsPos : ∀ a, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => (hext (Ls.perm q)).ne')
  obtain ⟨q0, hq0_gt, -, hs1⟩ := first_nonunit_axis Ls Ls Ld hext hne (fun _ => rfl)
  let pT : Fin N := Ld.perm.symm (Ls.perm q0)
  have hpT : Ld.perm pT = Ls.perm q0 := Equiv.apply_symm_apply _ _
  have hFold : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∃ a ∈ acc, a.srcStride = 1) →
      ∃ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, a.srcStride = 1 := by
    intro xs; induction xs with
    | nil => intro _ h; exact h
    | cons _ xs ih => intro _ h; exact ih _ (fuseStep_preserves_srcStride_mem h _ _ _)
  rw [fuseAxes_split_at Ls Ld pT, hpT, hs1]
  exact hFold _ _ (fuseStep_inserts_srcStride_one
    (fuseStep_foldl_ext_gt_one _ [] (by simp))
    (fuseStep_foldl_srcStride_pos _ [] (by simp) fun t ht => by
      obtain ⟨p, rfl⟩ := List.mem_ofFn.mp (List.mem_of_mem_take ht); exact hsPos _)
    hq0_gt)

/-- `fusedSrcUnitAxis` succeeds (`isSome = true`) whenever `fuseAxes Ls Ld` is non-empty. -/
theorem fusedSrcUnitAxis_isSome {N : ℕ} (Ls Ld : Layout N)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ∃ k < (fuseAxes Ls Ld).length, fusedSrcUnitAxis (fuseAxes Ls Ld) = some k ∧
      (fuseAxes Ls Ld)[k]!.srcStride = 1 := by
  obtain ⟨a, ha, hs⟩ := fuseAxes_exists_srcStride_one Ls Ld hpos hne
  obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ha
  have hsome : (fusedSrcUnitAxis (fuseAxes Ls Ld)).isSome = true := by
    unfold fusedSrcUnitAxis
    rw [List.find?_isSome]
    refine ⟨idx, List.mem_range.mpr hidx, ?_⟩
    rw [getElem!_pos (fuseAxes Ls Ld) idx hidx, hs]
    rfl
  obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp hsome
  have hmem := List.mem_of_find?_eq_some hk
  have hpred := List.find?_some hk
  exact ⟨k, List.mem_range.mp hmem, hk, of_decide_eq_true hpred⟩

end FusedPlan

end PencilSpec.Algorithm.Array.Transpose.FusedPlan
