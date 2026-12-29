import Aeneas
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared
import PencilSpec.Impl.Array.Transpose.RegionWalk
import PencilSpec.Impl.Array.Transpose.RegionBounds

/-! Refinement of `build_fused_transpose_plan` to `fuseAxes`, `fusedSrcUnitAxis`,
`dst_strides[0] = 1`, `src_unit_axis.isSome` and `fusedOffsetPairs`. -/
namespace PencilSpec.Impl.Array.Transpose.FusedPlan

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
  PencilSpec.Algorithm.Array.Transpose.FusedPlan

open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open Transpose.Shared

/-! ## `build_fused_transpose_plan` -/

/-- For any layout with `0 < L.localLen`, `L.stride a * L.ext a ≤ L.localLen`. -/
private lemma pf_stride_mul_ext_le {N : ℕ} (L : Layout N) (hpos : 0 < L.localLen) (a : Fin N) :
    L.stride a * L.ext a ≤ L.localLen := by
  have hext : ∀ b : Fin N, 0 < L.ext b := Layout.ext_pos L hpos
  let p : Fin N := L.perm.symm a
  have ha : L.perm p = a := Equiv.apply_symm_apply _ _
  rw [← ha, Layout.stride_perm, Layout.localLen_eq_memProd]
  let S : Finset (Fin N) := Finset.univ.filter (fun q : Fin N => q < p)
  have hp_not_mem : p ∉ S := by simp [S]
  have hsub : insert p S ⊆ Finset.univ := Finset.subset_univ _
  have hprod_le : ∏ q ∈ insert p S, L.memExt q ≤ ∏ q ∈ Finset.univ, L.memExt q := by
    rw [← Finset.prod_sdiff hsub]
    have hge1 : 1 ≤ ∏ q ∈ Finset.univ \ insert p S, L.memExt q :=
      Finset.one_le_prod fun q _ => hext (L.perm q)
    exact Nat.le_mul_of_pos_left _ hge1
  rw [Finset.prod_insert hp_not_mem, Nat.mul_comm] at hprod_le
  exact hprod_le

private lemma pf_take_prod_eq_stride {N : ℕ} (L : Layout N) (shape : Slice Std.Usize)
    (hshape : vals shape = List.ofFn L.memExt) (p : Fin N) :
    ((vals shape).take p.val).prod = L.stride (L.perm p) := by
  rw [hshape, Layout.stride_perm]
  have htake : (List.ofFn L.memExt).take p.val =
      List.ofFn (fun q : Fin p.val => L.memExt ⟨q.val, lt_trans q.isLt p.isLt⟩) := by
    apply List.ext_getElem
    · simp
    · intro i hi1 hi2
      simp only [List.getElem_take, List.getElem_ofFn]
  rw [htake, List.prod_ofFn]
  refine Finset.prod_bij (fun (q : Fin p.val) _ => (⟨q.val, lt_trans q.isLt p.isLt⟩ : Fin N))
    (fun q _ => by simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def]; exact q.isLt)
    (fun q1 _ q2 _ h => Fin.ext (by simpa using congrArg Fin.val h))
    (fun q hq => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def] at hq
      exact ⟨⟨q.val, hq⟩, Finset.mem_univ _, rfl⟩)
    (fun _ _ => rfl)

private lemma pf_take_prod_le_localLen {N : ℕ} (L : Layout N) (hpos : 0 < L.localLen)
    (shape : Slice Std.Usize) (hshape : vals shape = List.ofFn L.memExt)
    (p : ℕ) (hp : p + 1 < N) :
    ((vals shape).take (p + 1)).prod ≤ L.localLen := by
  have htake := pf_take_prod_eq_stride L shape hshape ⟨p + 1, hp⟩
  rw [htake]
  have h1 := pf_stride_mul_ext_le L hpos (L.perm ⟨p + 1, hp⟩)
  have he : 0 < L.ext (L.perm ⟨p + 1, hp⟩) := Layout.ext_pos L hpos _
  exact Nat.le_trans (Nat.le_mul_of_pos_right _ he) h1

/-- `write_logical_strides` is panic-free on equal-length slices and preserves `out.length`. -/
private lemma pf_wls_total (mem_shape perm out : Slice Std.Usize)
    (hm : mem_shape.length = perm.length) (ho : out.length = perm.length) :
    write_logical_strides mem_shape perm out ⦃ res out' =>
      out'.length = perm.length ∧
      (res = .Ok () → ∀ j < perm.length, (vals perm)[j]! < perm.length) ∧
      ∀ e, res = .Err e → e = .PreparationFailed ⦄ := by
  wp_slice_loop' write_logical_strides write_logical_strides_loop
    body write_logical_strides_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => perm.length - st.2.2.val)
    inv (fun st => st.1.length = perm.length ∧ st.2.2.val ≤ perm.length ∧
      ∀ j < st.2.2.val, (vals perm)[j]! < perm.length)
    as ⟨o, stride, pos⟩ ⟨hol, hpos, hprev⟩ if hlt | hlt
  · wp_idx perm pos as ax rfl
    by_cases hge : perm.val[pos.val] >= Slice.len perm
    · simp only [hge, ↓reduceIte]
      exact (WP.spec_ok _).2 ⟨hol, (fun h => by cases h), fun _ h => by cases h; rfl⟩
    · have haxp : (perm.val[pos.val]).val < perm.length := by
        have h1 : ¬ (Slice.len perm).val ≤ (perm.val[pos.val]).val := hge
        rw [Slice.len_val] at h1; omega
      have hax : (perm.val[pos.val]).val < o.length := by omega
      simp only [hge, ↓reduceIte]
      wp_idx_mut o (perm.val[pos.val]) as ⟨_, back⟩ ⟨-, rfl⟩
      have := slice_len_le_max perm
      wp_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega)) => p1 hp1
      have hp1' : p1.val = pos.val + 1 := by simpa using hp1
      have hsetLen : (o.set (perm.val[pos.val]) stride).length = perm.length := by
        simpa using hol
      have hprev' : ∀ j < p1.val, (vals perm)[j]! < perm.length := fun j hj => by
        rw [hp1'] at hj
        rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
        · exact hprev j hj
        · rw [vals_get perm pos.val hlt]; exact haxp
      wp_if_lt hnx _hlt | _hge
      · wp_idx mem_shape pos as d _
        wp_bind (lift_spec _) as c rfl
        cases Usize.checked_mul stride d with
        | none =>
          exact (WP.spec_ok _).2 ⟨hsetLen, (fun h => by cases h), fun _ h => by cases h; rfl⟩
        | some next =>
          apply (WP.spec_ok _).2; dsimp only
          exact ⟨⟨hsetLen, by omega, hprev'⟩, by omega⟩
      · apply (WP.spec_ok _).2; dsimp only
        exact ⟨⟨hsetLen, by omega, hprev'⟩, by omega⟩
  · exact (WP.spec_ok _).2 ⟨hol, fun _ j hj => hprev j (by omega), fun _ h => by cases h⟩
  · exact ⟨ho, by simp, fun _ h => absurd h (Nat.not_lt_zero _)⟩

/-- Exact refinement of `write_logical_strides` against `Layout.stride`. -/
private lemma pf_wls_exact {N : ℕ} (L : Layout N) (mem_shape perm out : Slice Std.Usize)
    (hpos : 0 < L.localLen) (hmax : L.localLen ≤ Usize.max)
    (hshape : vals mem_shape = List.ofFn L.memExt)
    (hperm : vals perm = permVals L.perm)
    (hout : out.length = N) :
    write_logical_strides mem_shape perm out ⦃ res out' =>
      res = .Ok () ∧ out'.length = N ∧
      ∀ a : Fin N, (vals out')[a.val]! = L.stride a ⦄ := by
  have hpl : perm.length = N := by rw [← vals_length, hperm]; simp [permVals]
  have hml : mem_shape.length = N := by rw [← vals_length, hshape]; simp
  have hpv : ∀ p : Fin N, (vals perm)[p.val]! = (L.perm p).val := fun p => by
    rw [hperm, permVals, list_ofFn_get! _ _ p.isLt]
  wp_slice_loop' write_logical_strides write_logical_strides_loop
    body write_logical_strides_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => N - st.2.2.val)
    inv (fun st => st.1.length = N ∧ st.2.2.val ≤ N ∧
      (st.2.2.val < N → st.2.1.val = ((vals mem_shape).take st.2.2.val).prod) ∧
      ∀ a : Fin N, (L.perm.symm a).val < st.2.2.val → (vals st.1)[a.val]! = L.stride a)
    as ⟨o, stride, pos⟩ ⟨hol, hposLe, hstr, hent⟩ if hlt' | hlt
  · have hlt : pos.val < N := by omega
    have hlt' : pos.val < perm.length := by omega
    wp_idx perm pos as ax rfl
    have hax : (perm.val[pos.val]).val = (L.perm ⟨pos.val, hlt⟩).val := by
      rw [← vals_get perm pos.val hlt']
      exact hpv ⟨pos.val, hlt⟩
    have haxl : (perm.val[pos.val]).val < o.length := by
      rw [hax, hol]; exact (L.perm _).isLt
    have hnotge : ¬ (perm.val[pos.val] >= Slice.len perm) := by
      intro hge
      have h1 : (Slice.len perm).val ≤ (perm.val[pos.val]).val := hge
      rw [Slice.len_val] at h1
      omega
    simp only [hnotge, ↓reduceIte]
    wp_idx_mut o (perm.val[pos.val]) as ⟨_, back⟩ ⟨-, rfl⟩
    have hent' : ∀ a : Fin N, (L.perm.symm a).val < pos.val + 1 →
        (vals (o.set (perm.val[pos.val]) stride))[a.val]! = L.stride a := by
      intro a ha
      rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; exact haxl), hax]
      by_cases heq : a = L.perm ⟨pos.val, hlt⟩
      · subst heq
        simp only [↓reduceIte, hstr hlt]
        exact pf_take_prod_eq_stride L mem_shape hshape ⟨pos.val, hlt⟩
      · have hne : (L.perm ⟨pos.val, hlt⟩).val ≠ a.val := fun h => heq (Fin.ext h.symm)
        have hne' : (L.perm.symm a).val ≠ pos.val := fun h =>
          heq (by rw [← L.perm.apply_symm_apply a]; exact congrArg L.perm (Fin.ext h))
        rw [ite_eq_right hne]
        exact hent a (by omega)
    have := slice_len_le_max perm
    wp_add_one pos as p1 hp1'
    wp_if_lt hnx _hlt | _hge
    · have hnx' : pos.val + 1 < N := by rw [lt_slice_len_iff] at hnx; omega
      have hps : pos.val < mem_shape.length := by omega
      wp_idx mem_shape pos as d rfl
      have htake : ((vals mem_shape).take (pos.val + 1)).prod =
          stride.val * (mem_shape.val[pos.val]).val := by
        rw [List.prod_take_succ _ _ (by rw [vals_length]; exact hps), hstr hlt, vals_getElem]
      have hfit := Nat.le_trans (pf_take_prod_le_localLen L hpos mem_shape hshape pos.val hnx') hmax
      wp_checked_mul hck | next hnext
      · omega
      · wp_ok ⟨⟨by simpa using hol, by omega, fun _ => by rw [hp1', htake, hnext], hp1' ▸ hent'⟩,
          by omega⟩
    · have hnx' : ¬ pos.val + 1 < N := by rw [lt_slice_len_iff] at hnx; omega
      wp_ok ⟨⟨by simpa using hol, by omega, fun h => absurd h (by omega), hp1' ▸ hent'⟩, by omega⟩
  · refine (WP.spec_ok _).2 ⟨rfl, hol, fun a => hent a (by have := (L.perm.symm a).isLt; omega)⟩
  · exact ⟨hout, by simp, fun _ => by simp, fun _ h => absurd h (Nat.not_lt_zero _)⟩

private abbrev pf_FuseSt :=
  Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Std.Usize × Std.Usize

private abbrev pf_FuseOut :=
  core.result.Result Std.Usize TransposeKernelError × Slice Std.Usize ×
    Slice Std.Usize × Slice Std.Usize

private lemma pf_push_wp
    (ext ss ds : Slice Std.Usize) (rank pos extv ssv dsv : Std.Usize)
    (hr : rank.val < ext.length) (hs : rank.val < ss.length) (hd : rank.val < ds.length)
    (hrm : rank.val < Usize.max) (hpm : pos.val < Usize.max) :
    (do
      let s ← Slice.update ext rank extv
      let s1 ← Slice.update ss rank ssv
      let s2 ← Slice.update ds rank dsv
      let rank1 ← rank + 1#usize
      let pos1 ← pos + 1#usize
      ok (ControlFlow.cont (s, s1, s2, rank1, pos1) : ControlFlow pf_FuseSt pf_FuseOut)) ⦃ cf =>
      ∃ r1 p1 : Std.Usize, r1.val = rank.val + 1 ∧ p1.val = pos.val + 1 ∧
        cf = .cont (ext.set rank extv, ss.set rank ssv, ds.set rank dsv, r1, p1) ⦄ := by
  wp_upd ext rank extv as _ rfl
  wp_upd ss rank ssv as _ rfl
  wp_upd ds rank dsv as _ rfl
  wp_add_one rank as r1 hr1
  wp_add_one pos as p1 hp1
  exact (WP.spec_ok _).2 ⟨r1, p1, hr1, hp1, rfl⟩

private lemma pf_fuse_total (logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides :
    Slice Std.Usize)
    (h1 : logical_shape.length = dst_perm.length) (h2 : src_ls.length = dst_perm.length)
    (h3 : dst_ls.length = dst_perm.length) (h4 : extents.length = dst_perm.length)
    (h5 : src_strides.length = dst_perm.length) (h6 : dst_strides.length = dst_perm.length)
    (hdp : ∀ p < dst_perm.length, (vals dst_perm)[p]! < dst_perm.length) :
    fuse_transpose_axes logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides ⦃
      res ext' src' dst' =>
        ext'.length = dst_perm.length ∧ src'.length = dst_perm.length ∧
        dst'.length = dst_perm.length ∧
        (∀ r, res = .Ok r → r.val ≤ dst_perm.length) ∧
        (∀ e, res = .Err e → e = .PreparationFailed) ⦄ := by
  wp_slice_loop' fuse_transpose_axes fuse_transpose_axes_loop body fuse_transpose_axes_loop.body
    measure (fun st : Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Std.Usize × Std.Usize =>
      dst_perm.length - st.2.2.2.2.val)
    inv (fun st =>
      st.1.length = dst_perm.length ∧ st.2.1.length = dst_perm.length ∧
      st.2.2.1.length = dst_perm.length ∧ st.2.2.2.1.val ≤ st.2.2.2.2.val ∧
      st.2.2.2.2.val ≤ dst_perm.length)
    as ⟨ext, ss, ds, rank, pos⟩ ⟨he, hs, hd, hrp, hpn⟩ if hlt | hlt
  · wp_idx dst_perm pos as ax rfl
    have hax : (dst_perm.val[pos.val]).val < dst_perm.length := by
      rw [← vals_get dst_perm pos.val hlt]; exact hdp pos.val hlt
    wp_idx logical_shape (dst_perm.val[pos.val]) as extv _
    by_cases h0 : extv = 0#usize
    · simp only [h0, ↓reduceIte]
      exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
    · rw [ite_eq_right h0]
      have := slice_len_le_max dst_perm
      by_cases hgt1 : extv > 1#usize
      · simp only [hgt1, ↓reduceIte]
        wp_bind (Slice.index_usize_spec src_ls (dst_perm.val[pos.val]) (by omega)) => ssv _
        wp_bind (Slice.index_usize_spec dst_ls (dst_perm.val[pos.val]) (by omega)) => dsv _
        have push_step := WP.spec_mono
          (pf_push_wp ext ss ds rank pos extv ssv dsv
            (by omega) (by omega) (by omega) (by omega) (by omega))
          (P₁ := fun cf : ControlFlow pf_FuseSt pf_FuseOut => match cf with
            | .cont st' =>
              (st'.1.length = dst_perm.length ∧ st'.2.1.length = dst_perm.length ∧
               st'.2.2.1.length = dst_perm.length ∧ st'.2.2.2.1.val ≤ st'.2.2.2.2.val ∧
               st'.2.2.2.2.val ≤ dst_perm.length) ∧
              dst_perm.length - st'.2.2.2.2.val < dst_perm.length - pos.val
            | .done _ => False)
          fun _ ⟨_, _, hr1', hp1', hcf⟩ => by
            subst hcf; dsimp only
            exact ⟨⟨by simpa using he, by simpa using hs, by simpa using hd,
              by omega, by omega⟩, by omega⟩
        by_cases hrpos : rank > 0#usize
        · simp only [hrpos, ↓reduceIte]
          have hrgt0 : 0 < rank.val := by simpa using hrpos
          wp_bind (Usize.sub_spec (x := rank) (y := 1#usize) (by simp; omega)) => prev hprev
          have hprev' : prev.val = rank.val - 1 := by simpa using hprev.1
          wp_bind (Slice.index_usize_spec ext prev (by omega)) => pext _
          wp_bind (Slice.index_usize_spec ss prev (by omega)) => pss _
          wp_checked_mul _h1 | v _hv
          · exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
          · wp_bind (Slice.index_usize_spec ds prev (by omega)) => pds _
            wp_checked_mul _h2 | v1 _hv1
            · exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
            · dsimp only
              by_cases hsm : ssv = v
              · rw [ite_eq_left hsm]
                by_cases hdm : dsv = v1
                · rw [ite_eq_left hdm]
                  wp_checked_mul _h3 | v2 _hv2
                  · exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun _ h => by cases h), (fun _ h => by cases h; rfl)⟩
                  · wp_bind (Slice.update_spec ext prev v2 (by omega)) as s1 rfl
                    wp_add_one pos as p1 hp1'
                    wp_ok ⟨⟨by simpa using he, hs, hd, by omega, by omega⟩, by omega⟩
                · rw [ite_eq_right hdm]
                  exact WP.spec_mono push_step (by rintro (_ | _) h; exact h; exact h.elim)
              · rw [ite_eq_right hsm]
                exact WP.spec_mono push_step (by rintro (_ | _) h; exact h; exact h.elim)
        · simp only [hrpos, ↓reduceIte]
          exact WP.spec_mono push_step (by rintro (_ | _) h; exact h; exact h.elim)
      · simp only [hgt1, ↓reduceIte]
        wp_add_one pos as p1 hp1'
        wp_ok ⟨⟨he, hs, hd, by omega, by omega⟩, by omega⟩
  · exact (WP.spec_ok _).2 ⟨he, hs, hd, (fun r h => by cases h; omega), (fun _ h => by cases h)⟩
  · exact ⟨h4, h5, h6, by simp, by simp⟩

/-- One iteration of `fuse_transpose_axes`'s loop at position `pos`: from a state that holds the
fold of `fuseStep` over the first `pos` raw triples it reaches the state that holds the fold over
the first `pos + 1`. -/
private lemma pf_fuse_body {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (logical_shape dst_perm src_ls dst_ls : Slice Std.Usize)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls_len : src_ls.length = N) (hdls_len : dst_ls.length = N)
    (hsls : ∀ a : Fin N, (vals src_ls)[a.val]! = Ls.stride a)
    (hdls : ∀ a : Fin N, (vals dst_ls)[a.val]! = Ld.stride a)
    (ext ss ds : Slice Std.Usize) (rank pos : Std.Usize) (hlt0 : pos.val < N)
    (he : ext.length = N) (hs : ss.length = N) (hd : ds.length = N)
    (hrank : rank.val = (((rawAxisTriples Ls Ld).take pos.val).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length)
    (hent : ∀ k < (((rawAxisTriples Ls Ld).take pos.val).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length,
      (vals ext)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.ext ∧
      (vals ss)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.srcStride ∧
      (vals ds)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.dstStride) :
    fuse_transpose_axes_loop.body logical_shape dst_perm src_ls dst_ls (Slice.len dst_perm) ext ss ds rank
      pos ⦃ cf =>
      match cf with
      | .done _ => False
      | .cont st' => (st'.1.length = N ∧ st'.2.1.length = N ∧ st'.2.2.1.length = N ∧
          st'.2.2.2.2.val ≤ N ∧
          st'.2.2.2.1.val = (((rawAxisTriples Ls Ld).take st'.2.2.2.2.val).foldl
            (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length ∧
          ∀ k < (((rawAxisTriples Ls Ld).take st'.2.2.2.2.val).foldl
              (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length,
            (vals st'.1)[k]! = (((rawAxisTriples Ls Ld).take st'.2.2.2.2.val).foldl
              (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.ext ∧
            (vals st'.2.1)[k]! = (((rawAxisTriples Ls Ld).take st'.2.2.2.2.val).foldl
              (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.srcStride ∧
            (vals st'.2.2.1)[k]! = (((rawAxisTriples Ls Ld).take st'.2.2.2.2.val).foldl
              (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.dstStride) ∧ st'.2.2.2.2.val = pos.val + 1 ⦄ := by
  have hextPos : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hshLen : logical_shape.length = N := by rw [← vals_length, hshape]; simp
  have hdpLen : dst_perm.length = N := by rw [← vals_length, hdp]; simp [permVals]
  have hposD : 0 < Ld.localLen := by rwa [← hbox.localLen_eq]
  have hssPos : ∀ a : Fin N, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => Nat.ne_of_gt (hextPos (Ls.perm q)))
  have hSbound : ∀ a : Fin N, Ls.stride a * Ls.ext a ≤ Ls.localLen :=
    fun a => pf_stride_mul_ext_le Ls hpos a
  have hDbound : ∀ a : Fin N, Ld.stride a * Ls.ext a ≤ Ls.localLen := fun a => by
    rw [hbox.ext_eq a, hbox.localLen_eq]
    exact pf_stride_mul_ext_le Ld hposD a
  let accAt : ℕ → List FusedAxis := fun k =>
    ((rawAxisTriples Ls Ld).take k).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []
  have haccStep : ∀ (k : ℕ) (hk : k < N),
      accAt (k + 1) = fuseStep (accAt k) (Ls.ext (Ld.perm ⟨k, hk⟩))
        (Ls.stride (Ld.perm ⟨k, hk⟩)) (Ld.stride (Ld.perm ⟨k, hk⟩)) := by
    intro k hk
    simp only [accAt]
    rw [List.take_succ_eq_append_getElem (by simp [rawAxisTriples]; omega), List.foldl_append]
    simp [rawAxisTriples]
  have haccBound : ∀ k ≤ N,
      ∀ a ∈ accAt k, 0 < a.srcStride ∧ a.srcStride * a.ext ≤ Ls.localLen ∧
        a.dstStride * a.ext ≤ Ls.localLen := by
    intro k
    induction k with
    | zero => intro _ a ha; simp [accAt] at ha
    | succ k ih =>
      intro hk
      rw [haccStep k (by omega)]
      have hprev := ih (by omega)
      set ax := Ld.perm ⟨k, by omega⟩
      unfold fuseStep
      by_cases hle : Ls.ext ax ≤ 1
      · simp only [hle, ↓reduceIte]; exact hprev
      · simp only [hle, ↓reduceIte]
        cases hrev : (accAt k).reverse with
        | nil =>
          intro a ha; simp only [List.mem_singleton] at ha; subst ha
          exact ⟨hssPos ax, hSbound ax, hDbound ax⟩
        | cons last revInit =>
          have haccEq : accAt k = revInit.reverse ++ [last] := by
            have := congrArg List.reverse hrev; simpa [List.reverse_cons] using this
          by_cases hm : Ls.stride ax = last.srcStride * last.ext ∧
              Ld.stride ax = last.dstStride * last.ext
          · simp only [hm.1, hm.2, and_self, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hprev a (by rw [haccEq]; exact List.mem_append_left _ ha)
            · have hl := hprev last (by rw [haccEq]; simp)
              refine ⟨hl.1, ?_, ?_⟩
              · rw [← Nat.mul_assoc, ← hm.1]; exact hSbound ax
              · rw [← Nat.mul_assoc, ← hm.2]; exact hDbound ax
          · simp only [hm, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hprev a ha
            · exact ⟨hssPos ax, hSbound ax, hDbound ax⟩
  have haccLen : ∀ k ≤ N, (accAt k).length ≤ k := by
    intro k
    induction k with
    | zero => intro _; simp [accAt]
    | succ k ih =>
      intro hk
      rw [haccStep k (by omega)]
      exact Nat.le_trans (fuseStep_length_le _ _ _ _) (Nat.add_le_add_right (ih (by omega)) 1)
  change rank.val = (accAt pos.val).length at hrank
  change ∀ k < (accAt pos.val).length,
      (vals ext)[k]! = (accAt pos.val)[k]!.ext ∧
      (vals ss)[k]! = (accAt pos.val)[k]!.srcStride ∧
      (vals ds)[k]! = (accAt pos.val)[k]!.dstStride at hent
  show fuse_transpose_axes_loop.body logical_shape dst_perm src_ls dst_ls (Slice.len dst_perm) ext ss
      ds rank pos ⦃ cf =>
      match cf with
      | .done _ => False
      | .cont st' => (st'.1.length = N ∧ st'.2.1.length = N ∧ st'.2.2.1.length = N ∧
          st'.2.2.2.2.val ≤ N ∧ st'.2.2.2.1.val = (accAt st'.2.2.2.2.val).length ∧
          ∀ k < (accAt st'.2.2.2.2.val).length,
            (vals st'.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.ext ∧
            (vals st'.2.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.srcStride ∧
            (vals st'.2.2.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.dstStride) ∧
          st'.2.2.2.2.val = pos.val + 1 ⦄
  have hpn : pos.val ≤ N := by omega
  unfold fuse_transpose_axes_loop.body
  have hdpL : dst_perm.length = N := by rw [← vals_length, hdp]; simp [permVals]
  rw [if_pos (show pos < Slice.len dst_perm by simp only [lt_slice_len_iff]; omega)]
  have hlt : pos.val < N := by omega
  have hlt' : pos.val < dst_perm.length := by omega
  wp_idx dst_perm pos as ax rfl
  let axFin : Fin N := Ld.perm ⟨pos.val, hlt⟩
  have haxVal : (dst_perm.val[pos.val]).val = axFin.val := by
    rw [← vals_get dst_perm pos.val hlt', hdp, permVals, list_ofFn_get! _ _ hlt]
  have haxSh : (dst_perm.val[pos.val]).val < logical_shape.length := by
    rw [haxVal, hshLen]; exact axFin.isLt
  wp_idx logical_shape (dst_perm.val[pos.val]) as extv hextv
  have hextVal : extv.val = Ls.ext axFin := by
    rw [hextv, ← vals_get logical_shape _ haxSh, haxVal, hshape, list_ofFn_get! _ _ axFin.isLt]
  have hnot0 : extv ≠ 0#usize := by
    intro h0
    have h1 := congrArg UScalar.val h0
    have h2 := hextPos axFin
    simp at h1
    omega
  rw [ite_eq_right hnot0]
  have haccNext : accAt (pos.val + 1) =
      fuseStep (accAt pos.val) (Ls.ext axFin) (Ls.stride axFin) (Ld.stride axFin) :=
    haccStep pos.val hlt
  have hrankLe : rank.val ≤ pos.val := by rw [hrank]; exact haccLen pos.val (by omega)
  have := slice_len_le_max dst_perm
  by_cases hgt1 : 1 < Ls.ext axFin
  · have hgt1' : extv > 1#usize := by
      change 1 < extv.val; omega
    rw [ite_eq_left hgt1']
    have haxS : (dst_perm.val[pos.val]).val < src_ls.length := by
      rw [haxVal, hsls_len]; exact axFin.isLt
    have haxD : (dst_perm.val[pos.val]).val < dst_ls.length := by
      rw [haxVal, hdls_len]; exact axFin.isLt
    wp_idx src_ls (dst_perm.val[pos.val]) as ssv hssv
    wp_idx dst_ls (dst_perm.val[pos.val]) as dsv hdsv
    have hssVal : ssv.val = Ls.stride axFin := by
      rw [hssv, ← vals_get src_ls _ haxS, haxVal]; exact hsls axFin
    have hdsVal : dsv.val = Ld.stride axFin := by
      rw [hdsv, ← vals_get dst_ls _ haxD, haxVal]; exact hdls axFin
    have hr1 : rank.val < ext.length := by omega
    have hr2 : rank.val < ss.length := by omega
    have hr3 : rank.val < ds.length := by omega
    have hr4 : rank.val < Usize.max := by omega
    have hr5 : pos.val < Usize.max := by omega
    have push_ok (hpush : accAt (pos.val + 1) =
        accAt pos.val ++ [⟨Ls.ext axFin, Ls.stride axFin, Ld.stride axFin⟩]) :=
      WP.spec_mono
        (pf_push_wp ext ss ds rank pos extv ssv dsv hr1 hr2 hr3 hr4 hr5)
        (P₁ := fun cf : ControlFlow pf_FuseSt pf_FuseOut => match cf with
          | .cont st' =>
            (st'.1.length = N ∧ st'.2.1.length = N ∧ st'.2.2.1.length = N ∧
             st'.2.2.2.2.val ≤ N ∧ st'.2.2.2.1.val = (accAt st'.2.2.2.2.val).length ∧
             ∀ k < (accAt st'.2.2.2.2.val).length,
               (vals st'.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.ext ∧
               (vals st'.2.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.srcStride ∧
               (vals st'.2.2.1)[k]! = (accAt st'.2.2.2.2.val)[k]!.dstStride) ∧
            st'.2.2.2.2.val = pos.val + 1
          | .done _ => False)
        fun _ ⟨_, _, hr1', hp1', hcf⟩ => by
          subst hcf; dsimp only
          refine ⟨⟨by simpa using he, by simpa using hs, by simpa using hd, by omega, ?_, ?_⟩,
            by omega⟩
          · rw [hr1', hp1', hpush, List.length_append, List.length_singleton, hrank]
          · intro k hk
            rw [hp1', hpush] at hk ⊢
            rw [vals_set, vals_set, vals_set,
              getElem!_set_eq _ _ _ _ (by rw [vals_length]; omega),
              getElem!_set_eq _ _ _ _ (by rw [vals_length]; omega),
              getElem!_set_eq _ _ _ _ (by rw [vals_length]; omega)]
            by_cases hkr : k = rank.val
            · subst hkr
              rw [getElem!_pos (accAt pos.val ++ _) rank.val hk,
                List.getElem_append_right (by omega)]
              simp [hrank, hextVal, hssVal, hdsVal]
            · have hklt : k < (accAt pos.val).length := by
                simp only [List.length_append, List.length_singleton] at hk; omega
              rw [ite_eq_right (Ne.symm hkr), ite_eq_right (Ne.symm hkr), ite_eq_right (Ne.symm hkr),
                getElem!_pos (accAt pos.val ++ _) k hk, List.getElem_append_left hklt,
                ← getElem!_pos (accAt pos.val) k hklt]
              exact hent k hklt
    by_cases hrpos : 0 < rank.val
    · have hrpos' : rank > 0#usize := by simpa using hrpos
      simp only [hrpos', ↓reduceIte]
      wp_bind (Usize.sub_spec (x := rank) (y := 1#usize) (by simp; omega)) => prev hprev
      have hprev' : prev.val = rank.val - 1 := by simpa using hprev.1
      have hprevLt : prev.val < (accAt pos.val).length := by omega
      wp_idx ext prev as pext hpext
      wp_idx ss prev as pss hpss
      have haccNe : accAt pos.val ≠ [] := by intro hn; rw [hn] at hrank; simp at hrank; omega
      cases hrev : (accAt pos.val).reverse with
      | nil => exact absurd (List.reverse_eq_nil_iff.mp hrev) haccNe
      | cons last revInit =>
        have haccEq : accAt pos.val = revInit.reverse ++ [last] := by
          have := congrArg List.reverse hrev; simpa [List.reverse_cons] using this
        have hrevLen : revInit.length = prev.val := by
          have := congrArg List.length haccEq
          simp only [List.length_append, List.length_reverse, List.length_singleton] at this
          omega
        have hlastAt : (accAt pos.val)[prev.val]! = last := by
          rw [getElem!_pos (accAt pos.val) prev.val hprevLt]
          simp only [haccEq]
          rw [List.getElem_append_right (by simp; omega)]
          simp [hrevLen]
        have hprevEnt := hent prev.val hprevLt
        rw [hlastAt] at hprevEnt
        have hpextVal : pext.val = last.ext := by
          rw [hpext, ← vals_get ext prev.val (by omega)]; exact hprevEnt.1
        have hpssVal : pss.val = last.srcStride := by
          rw [hpss, ← vals_get ss prev.val (by omega)]; exact hprevEnt.2.1
        have hlastB := haccBound pos.val (by omega) last (by rw [haccEq]; simp)
        wp_checked_mul hck1 | v hv
        · rw [hpssVal, hpextVal] at hck1; omega
        · have hvVal : v.val = last.srcStride * last.ext := by rw [hv, hpssVal, hpextVal]
          wp_idx ds prev as pds hpds
          have hpdsVal : pds.val = last.dstStride := by
            rw [hpds, ← vals_get ds prev.val (by omega)]; exact hprevEnt.2.2
          wp_checked_mul hck2 | v1 hv1
          · rw [hpdsVal, hpextVal] at hck2; omega
          · have hv1Val : v1.val = last.dstStride * last.ext := by rw [hv1, hpdsVal, hpextVal]
            dsimp only
            by_cases hsm : Ls.stride axFin = last.srcStride * last.ext
            · rw [ite_eq_left (UScalar.eq_of_val_eq (by omega) : ssv = v)]
              by_cases hdm : Ld.stride axFin = last.dstStride * last.ext
              · rw [ite_eq_left (UScalar.eq_of_val_eq (by omega) : dsv = v1)]
                have hmulLe : last.ext * Ls.ext axFin ≤ Usize.max := by
                  have h1' : last.srcStride * (last.ext * Ls.ext axFin) ≤ Ls.localLen := by
                    rw [← Nat.mul_assoc, ← hsm]; exact hSbound axFin
                  have h2' := Nat.le_mul_of_pos_left (last.ext * Ls.ext axFin) hlastB.1
                  omega
                wp_checked_mul hck3 | v2 hv2
                · rw [hpextVal, hextVal] at hck3; omega
                · have hv2Val : v2.val = last.ext * Ls.ext axFin := by
                    rw [hv2, hpextVal, hextVal]
                  wp_bind (Slice.update_spec ext prev v2 (by omega)) as s1 rfl
                  wp_add_one pos as p1 hp1'
                  have hcoalEq : accAt (pos.val + 1) =
                      revInit.reverse ++ [{ last with ext := last.ext * Ls.ext axFin }] := by
                    rw [haccNext]; unfold fuseStep
                    simp only [show ¬ Ls.ext axFin ≤ 1 by omega, ↓reduceIte, hrev, hsm, hdm,
                      and_self]
                  wp_ok
                  refine ⟨⟨by simpa using he, hs, hd, by omega, ?_, ?_⟩, by omega⟩
                  · rw [hp1', hcoalEq, List.length_append, List.length_reverse,
                      List.length_singleton]; omega
                  · intro k hk
                    rw [hp1', hcoalEq] at hk ⊢
                    rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length]; omega)]
                    by_cases hkp : k = prev.val
                    · subst hkp
                      rw [ite_eq_left rfl, getElem!_pos (revInit.reverse ++ _) prev.val hk,
                        List.getElem_append_right (by simp; omega)]
                      simp only [List.length_reverse, hrevLen, Nat.sub_self,
                        List.getElem_singleton, hv2Val]
                      exact ⟨trivial, hprevEnt.2.1, hprevEnt.2.2⟩
                    · have hlenAcc : (accAt pos.val).length = revInit.length + 1 := by
                        rw [haccEq, List.length_append, List.length_reverse, List.length_singleton]
                      have hklt : k < revInit.reverse.length := by
                        rw [List.length_reverse]
                        simp only [List.length_append, List.length_reverse,
                          List.length_singleton] at hk; omega
                      have hkAcc : k < (accAt pos.val).length := by
                        rw [List.length_reverse] at hklt; omega
                      have hkeq : (accAt pos.val)[k]! = (revInit.reverse ++
                          [{ last with ext := last.ext * Ls.ext axFin }])[k]! := by
                        rw [getElem!_pos (accAt pos.val) k hkAcc,
                          getElem!_pos (revInit.reverse ++ _) k hk]
                        simp only [haccEq]
                        rw [List.getElem_append_left hklt, List.getElem_append_left hklt]
                      rw [ite_eq_right (Ne.symm hkp), ← hkeq]; exact hent k hkAcc
              · rw [ite_eq_right fun eq => hdm (by have := congrArg UScalar.val eq; omega)]
                exact WP.spec_mono (push_ok (by
                  rw [haccNext]; unfold fuseStep
                  simp only [show ¬ Ls.ext axFin ≤ 1 by omega, ↓reduceIte, hrev, hdm, and_false]))
                  (by rintro (_ | _) h; exact h; exact h.elim)
            · rw [ite_eq_right fun eq => hsm (by have := congrArg UScalar.val eq; omega)]
              exact WP.spec_mono (push_ok (by
                rw [haccNext]; unfold fuseStep
                simp only [show ¬ Ls.ext axFin ≤ 1 by omega, ↓reduceIte, hrev, hsm, false_and]))
                (by rintro (_ | _) h; exact h; exact h.elim)
    · have hrpos' : ¬ (rank > 0#usize) := by intro h; simp at h; omega
      simp only [hrpos', ↓reduceIte]
      have haccNil : accAt pos.val = [] := List.eq_nil_of_length_eq_zero (by omega)
      exact WP.spec_mono (push_ok (by
        rw [haccNext, haccNil]; unfold fuseStep; simp [show ¬ Ls.ext axFin ≤ 1 by omega]))
        (by rintro (_ | _) h; exact h; exact h.elim)
  · have hgt1' : ¬ (extv > 1#usize) := fun h => by change 1 < extv.val at h; omega
    simp only [hgt1', ↓reduceIte]
    wp_add_one pos as p1 hp1'
    have hstay : accAt (pos.val + 1) = accAt pos.val := by
      rw [haccNext]; unfold fuseStep; rw [ite_eq_left (by omega)]
    wp_ok ⟨⟨he, hs, hd, by omega, by rw [hp1', hstay, hrank],
      by rw [hp1', hstay]; exact hent⟩, by omega⟩

/-- Exact refinement of `fuse_transpose_axes` against `Algorithm.Array.Transpose.FusedPlan.fuseAxes`. -/
private lemma pf_fuse_exact {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides : Slice Std.Usize)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls_len : src_ls.length = N) (hdls_len : dst_ls.length = N)
    (hsls : ∀ a : Fin N, (vals src_ls)[a.val]! = Ls.stride a)
    (hdls : ∀ a : Fin N, (vals dst_ls)[a.val]! = Ld.stride a)
    (hext_len : extents.length = N) (hss_len : src_strides.length = N)
    (hds_len : dst_strides.length = N) :
    fuse_transpose_axes logical_shape dst_perm src_ls dst_ls extents src_strides dst_strides ⦃
      res ext' src' dst' =>
        ∃ rank, res = .Ok rank ∧ rank.val = (fuseAxes Ls Ld).length ∧
          ext'.length = N ∧ src'.length = N ∧ dst'.length = N ∧
          ∀ k < (fuseAxes Ls Ld).length,
            (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
            (vals src')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
            (vals dst')[k]! = (fuseAxes Ls Ld)[k]!.dstStride ⦄ := by
  have hextPos : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hshLen : logical_shape.length = N := by rw [← vals_length, hshape]; simp
  have hdpLen : dst_perm.length = N := by rw [← vals_length, hdp]; simp [permVals]
  have hposD : 0 < Ld.localLen := by rwa [← hbox.localLen_eq]
  have hssPos : ∀ a : Fin N, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => Nat.ne_of_gt (hextPos (Ls.perm q)))
  have hSbound : ∀ a : Fin N, Ls.stride a * Ls.ext a ≤ Ls.localLen :=
    fun a => pf_stride_mul_ext_le Ls hpos a
  have hDbound : ∀ a : Fin N, Ld.stride a * Ls.ext a ≤ Ls.localLen := fun a => by
    rw [hbox.ext_eq a, hbox.localLen_eq]
    exact pf_stride_mul_ext_le Ld hposD a
  let accAt : ℕ → List FusedAxis := fun k =>
    ((rawAxisTriples Ls Ld).take k).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []
  have haccStep : ∀ (k : ℕ) (hk : k < N),
      accAt (k + 1) = fuseStep (accAt k) (Ls.ext (Ld.perm ⟨k, hk⟩))
        (Ls.stride (Ld.perm ⟨k, hk⟩)) (Ld.stride (Ld.perm ⟨k, hk⟩)) := by
    intro k hk
    simp only [accAt]
    rw [List.take_succ_eq_append_getElem (by simp [rawAxisTriples]; omega), List.foldl_append]
    simp [rawAxisTriples]
  have haccBound : ∀ k ≤ N,
      ∀ a ∈ accAt k, 0 < a.srcStride ∧ a.srcStride * a.ext ≤ Ls.localLen ∧
        a.dstStride * a.ext ≤ Ls.localLen := by
    intro k
    induction k with
    | zero => intro _ a ha; simp [accAt] at ha
    | succ k ih =>
      intro hk
      rw [haccStep k (by omega)]
      have hprev := ih (by omega)
      set ax := Ld.perm ⟨k, by omega⟩
      unfold fuseStep
      by_cases hle : Ls.ext ax ≤ 1
      · simp only [hle, ↓reduceIte]; exact hprev
      · simp only [hle, ↓reduceIte]
        cases hrev : (accAt k).reverse with
        | nil =>
          intro a ha; simp only [List.mem_singleton] at ha; subst ha
          exact ⟨hssPos ax, hSbound ax, hDbound ax⟩
        | cons last revInit =>
          have haccEq : accAt k = revInit.reverse ++ [last] := by
            have := congrArg List.reverse hrev; simpa [List.reverse_cons] using this
          by_cases hm : Ls.stride ax = last.srcStride * last.ext ∧
              Ld.stride ax = last.dstStride * last.ext
          · simp only [hm.1, hm.2, and_self, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hprev a (by rw [haccEq]; exact List.mem_append_left _ ha)
            · have hl := hprev last (by rw [haccEq]; simp)
              refine ⟨hl.1, ?_, ?_⟩
              · rw [← Nat.mul_assoc, ← hm.1]; exact hSbound ax
              · rw [← Nat.mul_assoc, ← hm.2]; exact hDbound ax
          · simp only [hm, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hprev a ha
            · exact ⟨hssPos ax, hSbound ax, hDbound ax⟩
  have haccLen : ∀ k ≤ N, (accAt k).length ≤ k := by
    intro k
    induction k with
    | zero => intro _; simp [accAt]
    | succ k ih =>
      intro hk
      rw [haccStep k (by omega)]
      exact Nat.le_trans (fuseStep_length_le _ _ _ _) (Nat.add_le_add_right (ih (by omega)) 1)
  wp_loop fuse_transpose_axes fuse_transpose_axes_loop
    measure (fun st : Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Std.Usize × Std.Usize =>
      N - st.2.2.2.2.val)
    inv (fun st =>
      st.1.length = N ∧ st.2.1.length = N ∧ st.2.2.1.length = N ∧
      st.2.2.2.2.val ≤ N ∧
      st.2.2.2.1.val = (accAt st.2.2.2.2.val).length ∧
      ∀ k < (accAt st.2.2.2.2.val).length,
        (vals st.1)[k]! = (accAt st.2.2.2.2.val)[k]!.ext ∧
        (vals st.2.1)[k]! = (accAt st.2.2.2.2.val)[k]!.srcStride ∧
        (vals st.2.2.1)[k]! = (accAt st.2.2.2.2.val)[k]!.dstStride)
  · rintro ⟨ext, ss, ds, rank, pos⟩ ⟨he, hs, hd, hpn, hrank, hent⟩
    dsimp only at he hs hd hpn hrank hent ⊢
    by_cases hlt0 : pos.val < N
    · exact WP.spec_mono (pf_fuse_body Ls Ld hbox hpos hmax logical_shape dst_perm src_ls dst_ls
        hshape hdp hsls_len hdls_len hsls hdls ext ss ds rank pos hlt0 he hs hd hrank hent)
        (by rintro (_ | _) h; exact ⟨h.1, by omega⟩; exact h.elim)
    unfold fuse_transpose_axes_loop.body
    have hdpL : dst_perm.length = N := by rw [← vals_length, hdp]; simp [permVals]
    rw [if_neg (show ¬ pos < Slice.len dst_perm by simp only [lt_slice_len_iff]; omega)]
    have hposN : pos.val = N := by omega
    have haccFull : accAt pos.val = fuseAxes Ls Ld := by
      simp only [accAt, fuseAxes, hposN]
      rw [List.take_of_length_le (by simp [rawAxisTriples])]
    rw [haccFull] at hrank hent
    exact (WP.spec_ok _).2 ⟨rank, rfl, hrank, he, hs, hd, hent⟩
  · exact ⟨hext_len, hss_len, hds_len, Nat.zero_le N, by simp [accAt],
      fun k hk => by simp [accAt] at hk⟩

/-- Exact refinement of `find_unit_stride`. -/
private lemma pf_find_unit_spec (strides : Slice Std.Usize) (rank : Std.Usize) :
    find_unit_stride strides rank ⦃ o =>
      o.map (·.val) =
        (List.range (min rank.val strides.length)).find? (fun k => decide ((vals strides)[k]! = 1)) ⦄ := by
  let bound : ℕ := min rank.val strides.length
  wp_loop find_unit_stride find_unit_stride_loop
    measure (fun k : Std.Usize => bound - k.val)
    inv (fun k => k.val ≤ bound ∧
      ∀ j < k.val, (vals strides)[j]! ≠ 1)
  · intro k ⟨hk, hprev⟩
    unfold find_unit_stride_loop.body
    by_cases hlt : k.val < bound
    · have hkr : k < rank := by change k.val < rank.val; omega
      have hks : k < Slice.len strides := by rw [lt_slice_len_iff]; omega
      simp only [hkr, hks, ↓reduceIte]
      wp_idx strides k as v hv
      by_cases h1 : v = 1#usize
      · simp only [h1, ↓reduceIte]
        wp_ok
        have hv1 : (vals strides)[k.val]! = 1 := by
          rw [vals_get strides k.val (by omega), ← hv, h1]; rfl
        have hfind : (List.range bound).find? (fun i => decide ((vals strides)[i]! = 1)) = some k.val := by
          rw [List.find?_eq_some_iff_append]
          refine ⟨by simp [hv1], List.range k.val, (List.range (bound - (k.val + 1))).map (· + (k.val + 1)), ?_, ?_⟩
          · have hsplit := List.range_add (n := k.val) (m := bound - k.val)
            rw [Nat.add_sub_of_le (by omega)] at hsplit
            rw [hsplit]
            have hsub : bound - k.val = 1 + (bound - (k.val + 1)) := by omega
            rw [hsub, List.range_add, List.map_append, List.range_one, List.map_singleton,
              Nat.add_zero, List.map_map]
            simp only [List.singleton_append]
            congr 1; congr 1
            refine List.map_congr_left fun x _ => by dsimp; omega
          · intro j hj
            simp only [List.mem_range] at hj
            rw [decide_eq_false (hprev j hj)]
            rfl
        simpa [Option.map] using hfind.symm
      · simp only [h1, ↓reduceIte]
        have hne1 : (vals strides)[k.val]! ≠ 1 := by
          rw [vals_get strides k.val (by omega), ← hv]
          intro eq; exact h1 (UScalar.eq_of_val_eq (by simpa using eq))
        have := slice_len_le_max strides
        wp_bind (Usize.add_spec (x := k) (y := 1#usize) (by simp; omega)) => k1 hk1
        have hk1' : k1.val = k.val + 1 := by simpa using hk1
        exact (WP.spec_ok _).2 ⟨⟨by omega, fun j hj => by
          by_cases hjk : j = k.val
          · subst hjk; exact hne1
          · exact hprev j (by omega)⟩, by omega⟩
    · have hkEq : k.val = bound := by omega
      have hnone : (List.range bound).find? (fun i => decide ((vals strides)[i]! = 1)) = none := by
        rw [List.find?_eq_none]
        intro j hj
        simp only [List.mem_range] at hj
        exact Bool.false_ne_true ∘ (Eq.trans (decide_eq_false (hprev j (by omega))).symm)
      by_cases hkr : k < rank
      · have hks : ¬ (k < Slice.len strides) := by
          rw [lt_slice_len_iff]; change k.val < rank.val at hkr; omega
        simp only [hkr, hks, ↓reduceIte]
        exact (WP.spec_ok _).2 hnone.symm
      · simp only [hkr, ↓reduceIte]
        exact (WP.spec_ok _).2 hnone.symm
  · exact ⟨Nat.zero_le _, fun _ h => absurd h (Nat.not_lt_zero _)⟩

/-- `build_fused_transpose_plan` rejects any slice length mismatch before modifying slices. -/
theorem build_fused_transpose_plan_length_mismatch (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (h : ¬ (src_mem_shape.length = logical_shape.length ∧
      src_perm.length = logical_shape.length ∧
      dst_mem_shape.length = logical_shape.length ∧
      dst_perm.length = logical_shape.length ∧
      src_logical_strides.length = logical_shape.length ∧
      dst_logical_strides.length = logical_shape.length ∧
      extents.length = logical_shape.length ∧
      src_strides.length = logical_shape.length ∧
      dst_strides.length = logical_shape.length)) :
    build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides =
        ok (.Err .LengthMismatch, src_logical_strides, dst_logical_strides,
          extents, src_strides, dst_strides) := by
  have step {α β γ} {a : Slice α} {b : Slice β} {x y : γ} (hp : a.length = b.length → y = x) :
      (if (Slice.len a != Slice.len b) = true then x else y) = x := by
    by_cases heq : a.length = b.length
    · rw [ite_eq_right (by rw [slice_len_eq_false heq]; decide)]; exact hp heq
    · exact ite_eq_left (slice_len_ne_true heq)
  unfold build_fused_transpose_plan; dsimp only
  exact step fun h1 => step fun h2 => step fun h3 => step fun h4 => step fun h5 =>
    step fun h6 => step fun h7 => step fun h8 => step fun h9 =>
    (h ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩).elim

/-- Empty local box (`local_len = 0`) returns rank 0 and `src_unit_axis = none`. -/
theorem build_fused_transpose_plan_empty
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (h1 : src_mem_shape.length = logical_shape.length)
    (h2 : src_perm.length = logical_shape.length)
    (h3 : dst_mem_shape.length = logical_shape.length)
    (h4 : dst_perm.length = logical_shape.length)
    (h5 : src_logical_strides.length = logical_shape.length)
    (h6 : dst_logical_strides.length = logical_shape.length)
    (h7 : extents.length = logical_shape.length)
    (h8 : src_strides.length = logical_shape.length)
    (h9 : dst_strides.length = logical_shape.length) :
    build_fused_transpose_plan 0#usize logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides =
        ok (.Ok { rank := 0#usize, src_unit_axis := none },
          src_logical_strides, dst_logical_strides, extents, src_strides, dst_strides) := by
  unfold build_fused_transpose_plan
  simp [bne_iff_ne, ne_eq, slice_len_eq_iff, h1, h2, h3, h4, h5, h6, h7, h8, h9]

/-- Panic freedom on every input: `build_fused_transpose_plan` returns an outer `ok`,
preserves every mutable slice length, and only ever reports `LengthMismatch` or
`PreparationFailed`. -/
theorem build_fused_transpose_plan_total (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize) :
    ∃ res sls' dls' ext' ss' ds',
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
        dst_mem_shape dst_perm src_logical_strides dst_logical_strides
        extents src_strides dst_strides = ok (res, sls', dls', ext', ss', ds') ∧
      sls'.length = src_logical_strides.length ∧
      dls'.length = dst_logical_strides.length ∧
      ext'.length = extents.length ∧
      ss'.length = src_strides.length ∧
      ds'.length = dst_strides.length ∧
      (∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed) := by
  by_cases hlen : src_mem_shape.length = logical_shape.length ∧
      src_perm.length = logical_shape.length ∧
      dst_mem_shape.length = logical_shape.length ∧
      dst_perm.length = logical_shape.length ∧
      src_logical_strides.length = logical_shape.length ∧
      dst_logical_strides.length = logical_shape.length ∧
      extents.length = logical_shape.length ∧
      src_strides.length = logical_shape.length ∧
      dst_strides.length = logical_shape.length
  · obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := hlen
    by_cases h0 : local_len = 0#usize
    · subst h0
      exact ⟨_, _, _, _, _, _, build_fused_transpose_plan_empty _ _ _ _ _ _ _ _ _ _
        h1 h2 h3 h4 h5 h6 h7 h8 h9, rfl, rfl, rfl, rfl, rfl, fun _ h => by cases h⟩
    · have hwp : build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
          dst_mem_shape dst_perm src_logical_strides dst_logical_strides
          extents src_strides dst_strides ⦃ res sls' dls' ext' ss' ds' =>
            sls'.length = src_logical_strides.length ∧
            dls'.length = dst_logical_strides.length ∧
            ext'.length = extents.length ∧
            ss'.length = src_strides.length ∧
            ds'.length = dst_strides.length ∧
            (∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed) ⦄ := by
        unfold build_fused_transpose_plan
        simp only [bne_iff_ne, ne_eq, slice_len_eq_iff, h1, h2, h3, h4, h5, h6, h7, h8, h9, h0,
          not_true_eq_false, ↓reduceIte]
        wp_bind
          (pf_wls_total src_mem_shape src_perm src_logical_strides
          (by omega) (by omega))
          as ⟨r1, sls1⟩ ⟨hsls1, -, herr1⟩
        cases r1 with
        | Err e =>
          wp_try_err FusedPlanSummary TransposeKernelError e
          exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
            fun err he => by cases he; exact Or.inr (herr1 _ rfl)⟩
        | Ok u1 =>
          wp_try_ok u1
          wp_bind
            (pf_wls_total dst_mem_shape dst_perm dst_logical_strides
            (by omega) (by omega))
            as ⟨r2, dls1⟩ ⟨hdls1, hdp2, herr2⟩
          cases r2 with
          | Err e =>
            wp_try_err FusedPlanSummary TransposeKernelError e
            exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
              fun err he => by cases he; exact Or.inr (herr2 _ rfl)⟩
          | Ok u2 =>
            wp_try_ok u2
            wp_bind
              (pf_fuse_total logical_shape dst_perm sls1 dls1 extents
              src_strides dst_strides (by omega) (by omega) (by omega) (by omega)
              (by omega) (by omega) (hdp2 rfl))
              as ⟨r3, ext1, ss1, ds1⟩ ⟨he1, hs1, hd1, -, herr3⟩
            cases r3 with
            | Err e =>
              wp_try_err FusedPlanSummary TransposeKernelError e
              exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
                fun err he => by cases he; exact Or.inr (herr3 _ rfl)⟩
            | Ok rank =>
              wp_try_ok rank
              wp_bind (pf_find_unit_spec ss1 rank) as unit _
              exact (WP.spec_ok _).2 ⟨by omega, by omega, by omega, by omega, by omega,
                fun _ h => by cases h⟩
      obtain ⟨⟨res, sls', dls', ext', ss', ds'⟩, hrun, hpost⟩ := wp_spec_to_exists hwp
      exact ⟨res, sls', dls', ext', ss', ds', hrun, hpost⟩
  · exact ⟨_, _, _, _, _, _, build_fused_transpose_plan_length_mismatch local_len _ _ _ _ _ _ _ _ _ _
      hlen, rfl, rfl, rfl, rfl, rfl, fun _ h => by cases h; exact Or.inl rfl⟩

/-- **Exact refinement of `build_fused_transpose_plan`.** Under the layout invariants of two
layouts over the same non-empty box fitting `usize`, the extracted Rust kernel succeeds,
computes `Algorithm.Array.Transpose.FusedPlan.fuseAxes Ls Ld` and `fusedSrcUnitAxis`, guarantees
`dst_strides[0] = 1` and `src_unit_axis = some u` with `src_strides[u] = 1` whenever the
fused rank is non-zero, and its mathematical offset enumeration `fusedOffsetPairs`
visits `(Ls.off g, Ld.off g)` for every in-box coordinate `g`. (The Rust copy loops
`FusedPlan::copy` / `copy_leading_contiguous` / `copy_tiled_general` /
`copy_2d_oblivious_clone` themselves remain outside Aeneas extraction.) -/
theorem build_fused_transpose_plan_refines_spec {N : ℕ} (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (hlen : local_len.val = Ls.localLen)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hsm : vals src_mem_shape = List.ofFn Ls.memExt)
    (hsp : vals src_perm = permVals Ls.perm)
    (hdm : vals dst_mem_shape = List.ofFn Ld.memExt)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls : src_logical_strides.length = N) (hdls : dst_logical_strides.length = N)
    (hext : extents.length = N) (hss : src_strides.length = N) (hds : dst_strides.length = N) :
    ∃ summary sls' dls' ext' ss' ds',
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
        dst_mem_shape dst_perm src_logical_strides dst_logical_strides
        extents src_strides dst_strides = ok (.Ok summary, sls', dls', ext', ss', ds') ∧
      summary.rank.val = (fuseAxes Ls Ld).length ∧
      summary.src_unit_axis.map (·.val) = fusedSrcUnitAxis (fuseAxes Ls Ld) ∧
      (∀ k < (fuseAxes Ls Ld).length,
        (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
        (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
        (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride) ∧
      (0 < summary.rank.val →
        (vals ds')[0]! = 1 ∧
        ∃ u : Std.Usize, summary.src_unit_axis = some u ∧ u.val < summary.rank.val ∧
          (vals ss')[u.val]! = 1) ∧
      (∀ g, Ls.inBox g →
        ∃ hlt : Ld.off g < (fusedOffsetPairs (fuseAxes Ls Ld)).length,
          (fusedOffsetPairs (fuseAxes Ls Ld))[Ld.off g]'hlt = (Ls.off g, Ld.off g)) := by
  have hN : logical_shape.length = N := by rw [← vals_length, hshape]; simp
  have h1 : src_mem_shape.length = logical_shape.length := by
    rw [← vals_length, hsm, hN]; simp
  have h2 : src_perm.length = logical_shape.length := by
    rw [← vals_length, hsp, hN]; simp [permVals]
  have h3 : dst_mem_shape.length = logical_shape.length := by
    rw [← vals_length, hdm, hN]; simp
  have h4 : dst_perm.length = logical_shape.length := by
    rw [← vals_length, hdp, hN]; simp [permVals]
  have h5 : src_logical_strides.length = logical_shape.length := by omega
  have h6 : dst_logical_strides.length = logical_shape.length := by omega
  have h7 : extents.length = logical_shape.length := by omega
  have h8 : src_strides.length = logical_shape.length := by omega
  have h9 : dst_strides.length = logical_shape.length := by omega
  have hnot0 : local_len ≠ 0#usize := by
    intro h0; have := congrArg UScalar.val h0; simp [hlen] at this; omega
  have hposD : 0 < Ld.localLen := by rwa [← hbox.localLen_eq]
  have hmaxD : Ld.localLen ≤ Usize.max := by rwa [← hbox.localLen_eq]
  have hwp : build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
      dst_mem_shape dst_perm src_logical_strides dst_logical_strides
      extents src_strides dst_strides ⦃ res sls' dls' ext' ss' ds' =>
        ∃ summary, res = .Ok summary ∧
          summary.rank.val = (fuseAxes Ls Ld).length ∧
          summary.src_unit_axis.map (·.val) = fusedSrcUnitAxis (fuseAxes Ls Ld) ∧
          ∀ k < (fuseAxes Ls Ld).length,
            (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
            (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
            (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride ⦄ := by
    unfold build_fused_transpose_plan
    simp only [bne_iff_ne, ne_eq, slice_len_eq_iff, h1, h2, h3, h4, h5, h6, h7, h8, h9, hnot0,
      not_true_eq_false, ↓reduceIte]
    wp_bind
      (pf_wls_exact Ls src_mem_shape src_perm src_logical_strides hpos hmax
      hsm hsp hsls)
      as ⟨r1, sls1⟩ ⟨rfl, hsls1_len, hsls1⟩
    wp_try_ok ()
    wp_bind
      (pf_wls_exact Ld dst_mem_shape dst_perm dst_logical_strides hposD hmaxD
      hdm hdp hdls)
      as ⟨r2, dls1⟩ ⟨rfl, hdls1_len, hdls1⟩
    wp_try_ok ()
    wp_bind
      (pf_fuse_exact Ls Ld hbox hpos hmax logical_shape dst_perm sls1 dls1
      extents src_strides dst_strides hshape hdp hsls1_len hdls1_len hsls1 hdls1 hext hss hds)
      as ⟨r3, ext1, ss1, ds1⟩ ⟨rank, rfl, hrankEq, hext1, hss1, hds1, hent1⟩
    wp_try_ok rank
    wp_bind (pf_find_unit_spec ss1 rank) as unit hunit
    wp_ok
    refine ⟨{ rank := rank, src_unit_axis := unit }, rfl, hrankEq, ?_, hent1⟩
    have hrankLeN : (fuseAxes Ls Ld).length ≤ N := by
      have hlenRaw : (rawAxisTriples Ls Ld).length = N := by simp [rawAxisTriples]
      have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
          (xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).length ≤
            acc.length + xs.length := by
        intro xs
        induction xs with
        | nil => intro acc; simp
        | cons t xs ih =>
          intro acc
          have h1' := ih (fuseStep acc t.1 t.2.1 t.2.2)
          have h2' := fuseStep_length_le acc t.1 t.2.1 t.2.2
          simp only [List.foldl_cons, List.length_cons]; omega
      simpa [fuseAxes, hlenRaw] using go (rawAxisTriples Ls Ld) []
    have hmin : min rank.val ss1.length = (fuseAxes Ls Ld).length := by omega
    rw [hunit, hmin]
    unfold fusedSrcUnitAxis
    refine List.find?_congr ?_
    intro k hk
    simp only [List.mem_range] at hk
    rw [(hent1 k hk).2.1]
  obtain ⟨⟨res, sls', dls', ext', ss', ds'⟩, hrun, summary, hok, hrankEq, hunitEq, hent⟩ :=
    wp_spec_to_exists hwp
  subst hok
  refine ⟨summary, sls', dls', ext', ss', ds', hrun, hrankEq, hunitEq, hent, ?_,
    fun g hg => fuseAxes_offsetPairs_getElem Ls Ld hbox g hg⟩
  intro hrpos
  have hne : fuseAxes Ls Ld ≠ [] := by intro hn; rw [hn] at hrankEq; simp at hrankEq; omega
  have h0lt : 0 < (fuseAxes Ls Ld).length := by omega
  have hhead : ((fuseAxes Ls Ld).head hne).dstStride = 1 :=
    fuseAxes_head_dstStride_one Ls Ld hbox hpos hne
  have hd0 : (vals ds')[0]! = 1 := by
    rw [(hent 0 h0lt).2.2, getElem!_pos (fuseAxes Ls Ld) 0 h0lt, ← List.head_eq_getElem_zero hne, hhead]
  obtain ⟨k, hklt, hfind, hsk⟩ := fusedSrcUnitAxis_isSome Ls Ld hpos hne
  rw [hfind] at hunitEq
  cases hu : summary.src_unit_axis with
  | none => simp [hu] at hunitEq
  | some u =>
    have huVal : u.val = k := by simpa [hu] using hunitEq
    refine ⟨hd0, u, rfl, by omega, ?_⟩
    rw [huVal, (hent k hklt).2.1, hsk]

/-! ## Coverage finals (#445) -/

open PencilSpec.Algorithm.Array.Transpose in
/-- `build_fused_transpose_plan` for two layouts of one nonempty local box
(`FusedPlan::from_parts` from `LocalTransposePlan::new`): `build_fused_transpose_plan_refines_spec`,
with `fuseAxes` the fold of `fuseStep` over `rawAxisTriples`. -/
theorem build_fused_transpose_plan_final {N : ℕ} (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (hlen : local_len.val = Ls.localLen)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hsm : vals src_mem_shape = List.ofFn Ls.memExt)
    (hsp : vals src_perm = permVals Ls.perm)
    (hdm : vals dst_mem_shape = List.ofFn Ld.memExt)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls : src_logical_strides.length = N) (hdls : dst_logical_strides.length = N)
    (hext : extents.length = N) (hss : src_strides.length = N) (hds : dst_strides.length = N) :
    fuseAxes Ls Ld = (rawAxisTriples Ls Ld).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] ∧
    ∃ summary sls' dls' ext' ss' ds',
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
        dst_mem_shape dst_perm src_logical_strides dst_logical_strides
        extents src_strides dst_strides = ok (.Ok summary, sls', dls', ext', ss', ds') ∧
      summary.rank.val = (fuseAxes Ls Ld).length ∧
      summary.src_unit_axis.map (·.val) = fusedSrcUnitAxis (fuseAxes Ls Ld) ∧
      (∀ k < (fuseAxes Ls Ld).length,
        (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
        (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
        (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride) ∧
      (0 < summary.rank.val →
        (vals ds')[0]! = 1 ∧
        ∃ u : Std.Usize, summary.src_unit_axis = some u ∧ u.val < summary.rank.val ∧
          (vals ss')[u.val]! = 1) ∧
      (∀ g, Ls.inBox g →
        ∃ hlt : Ld.off g < (fusedOffsetPairs (fuseAxes Ls Ld)).length,
          (fusedOffsetPairs (fuseAxes Ls Ld))[Ld.off g]'hlt = (Ls.off g, Ld.off g)) :=
  ⟨rfl, build_fused_transpose_plan_refines_spec local_len logical_shape src_mem_shape src_perm
    dst_mem_shape dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides
    Ls Ld hbox hpos hmax hlen hshape hsm hsp hdm hdp hsls hdls hext hss hds⟩

open PencilSpec.Algorithm.Array.Transpose in
/-- `build_fused_transpose_plan` as `LocalTransposePlan::new` calls it (`FusedPlan::from_parts`) on
every pair of layouts of one box: an empty box gives the empty plan (rank `0`, no unit-stride
axis; `FusedPlan::copy` returns before reading it), a nonempty box the axes `fuseAxes` (the fold
of `fuseStep` over `rawAxisTriples`) with `fusedSrcUnitAxis`, `dst_strides[0] = 1`, a unit-stride
source axis, and the offset pairs `fusedOffsetPairs`. -/
theorem build_fused_transpose_plan_new_final {N : ℕ} (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max)
    (hlen : local_len.val = Ls.localLen)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hsm : vals src_mem_shape = List.ofFn Ls.memExt)
    (hsp : vals src_perm = permVals Ls.perm)
    (hdm : vals dst_mem_shape = List.ofFn Ld.memExt)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls : src_logical_strides.length = N) (hdls : dst_logical_strides.length = N)
    (hext : extents.length = N) (hss : src_strides.length = N) (hds : dst_strides.length = N) :
    ∃ summary sls' dls' ext' ss' ds',
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
        dst_mem_shape dst_perm src_logical_strides dst_logical_strides
        extents src_strides dst_strides = ok (.Ok summary, sls', dls', ext', ss', ds') ∧
      (Ls.localLen = 0 → summary.rank.val = 0 ∧ summary.src_unit_axis = none) ∧
      (0 < Ls.localLen →
        fuseAxes Ls Ld = (rawAxisTriples Ls Ld).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] ∧
        summary.rank.val = (fuseAxes Ls Ld).length ∧
        summary.src_unit_axis.map (·.val) = fusedSrcUnitAxis (fuseAxes Ls Ld) ∧
        (∀ k < (fuseAxes Ls Ld).length,
          (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
          (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
          (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride) ∧
        (0 < summary.rank.val →
          (vals ds')[0]! = 1 ∧
          ∃ u : Std.Usize, summary.src_unit_axis = some u ∧ u.val < summary.rank.val ∧
            (vals ss')[u.val]! = 1) ∧
        (∀ g, Ls.inBox g →
          ∃ hlt : Ld.off g < (fusedOffsetPairs (fuseAxes Ls Ld)).length,
            (fusedOffsetPairs (fuseAxes Ls Ld))[Ld.off g]'hlt = (Ls.off g, Ld.off g))) := by
  rcases Nat.eq_zero_or_pos Ls.localLen with h0 | hpos
  · have hN : logical_shape.length = N := by rw [← vals_length, hshape]; simp
    have h0' : local_len = 0#usize := by rw [usize_eq_iff]; simp [hlen, h0]
    subst h0'
    refine ⟨_, _, _, _, _, _, build_fused_transpose_plan_empty _ _ _ _ _ _ _ _ _ _
      (by rw [← vals_length, hsm, hN]; simp) (by rw [← vals_length, hsp, hN]; simp [permVals])
      (by rw [← vals_length, hdm, hN]; simp) (by rw [← vals_length, hdp, hN]; simp [permVals])
      (by omega) (by omega) (by omega) (by omega) (by omega),
      fun _ => ⟨rfl, rfl⟩, fun h => absurd h (by omega)⟩
  · obtain ⟨summary, sls', dls', ext', ss', ds', hrun, h1, h2, h3, h4, h5⟩ :=
      build_fused_transpose_plan_refines_spec local_len logical_shape src_mem_shape src_perm
        dst_mem_shape dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides
        Ls Ld hbox hpos hmax hlen hshape hsm hsp hdm hdp hsls hdls hext hss hds
    exact ⟨summary, sls', dls', ext', ss', ds', hrun, fun h => absurd h (by omega),
      fun _ => ⟨rfl, h1, h2, h3, h4, h5⟩⟩

open PencilSpec.Algorithm.Array.Transpose in
/-- One iteration of `fuse_transpose_axes` on logical stride tables of `Ls` and `Ld` is one
`fuseStep` on the raw triple it loads. -/
private lemma fuse_step_spec {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hmax : Ls.localLen ≤ Usize.max)
    (logical_shape dst_perm src_ls dst_ls : Slice Std.Usize)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls_len : src_ls.length = N) (hdls_len : dst_ls.length = N)
    (hsls : ∀ a : Fin N, (vals src_ls)[a.val]! = Ls.stride a)
    (hdls : ∀ a : Fin N, (vals dst_ls)[a.val]! = Ld.stride a) :
    (∀ (ext ss ds : Slice Std.Usize) (rank pos : Std.Usize), pos.val < N →
      ext.length = N → ss.length = N → ds.length = N →
      rank.val = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length →
      (∀ k < (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length,
        (vals ext)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.ext ∧
        (vals ss)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.srcStride ∧
        (vals ds)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.dstStride) →
      fuse_transpose_axes_loop.body logical_shape dst_perm src_ls dst_ls (Slice.len dst_perm) ext ss
        ds rank pos ⦃ cf =>
        ∃ ext' ss' ds' rank' pos', cf = .cont (ext', ss', ds', rank', pos') ∧
          pos'.val = pos.val + 1 ∧ ext'.length = N ∧ ss'.length = N ∧ ds'.length = N ∧
          rank'.val = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2).length ∧
          ∀ k < (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2).length,
            (vals ext')[k]! = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2)[k]!.ext ∧
            (vals ss')[k]! = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2)[k]!.srcStride ∧
            (vals ds')[k]! = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2)[k]!.dstStride ⦄) := by
  intro ext ss ds rank pos hlt he hs hd hrank hent
  have hstep : ((rawAxisTriples Ls Ld).take (pos.val + 1)).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2) := by
    rw [List.take_succ_eq_append_getElem (by simp [rawAxisTriples]; omega), List.foldl_append,
      getElem!_pos (rawAxisTriples Ls Ld) pos.val (by simp [rawAxisTriples]; omega)]
    rfl
  apply WP.spec_mono (pf_fuse_body Ls Ld hbox hpos hmax logical_shape dst_perm src_ls dst_ls hshape
    hdp hsls_len hdls_len hsls hdls ext ss ds rank pos hlt he hs hd hrank hent)
  rintro (⟨ext', ss', ds', rank', pos'⟩ | _) h
  · obtain ⟨⟨he', hs', hd', -, hrank', hent'⟩, hp'⟩ := h
    dsimp only at he' hs' hd' hrank' hent' hp'
    rw [hp', hstep] at hrank' hent'
    exact ⟨ext', ss', ds', rank', pos', rfl, hp', he', hs', hd', hrank', hent'⟩
  · exact h.elim

open PencilSpec.Algorithm.Array.Transpose in
/-- **`LocalTransposePlan::new` builds `fuseAxes` one `fuseStep` per raw triple.**
`build_fused_transpose_plan` (`FusedPlan::from_parts` of `LocalTransposePlan::new`) returns the
empty plan on an empty local box, before it writes a logical stride or runs
`fuse_transpose_axes`. On a nonempty box it writes the layouts' logical stride tables `sls` and
`dls` with `write_logical_strides` and returns what `fuse_transpose_axes` computes on them: each
loop iteration takes the fold of `fuseStep` over the first `pos` triples of `rawAxisTriples` to
the fold over the first `pos + 1`, and the loop ends at `fuseAxes`. -/
theorem fuse_transpose_axes_step_final {N : ℕ} (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max)
    (hlen : local_len.val = Ls.localLen)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hsm : vals src_mem_shape = List.ofFn Ls.memExt)
    (hsp : vals src_perm = permVals Ls.perm)
    (hdm : vals dst_mem_shape = List.ofFn Ld.memExt)
    (hdp : vals dst_perm = permVals Ld.perm)
    (hsls : src_logical_strides.length = N) (hdls : dst_logical_strides.length = N)
    (hext : extents.length = N) (hss : src_strides.length = N) (hds : dst_strides.length = N) :
    (Ls.localLen = 0 →
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm dst_mem_shape
        dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides =
        ok (.Ok { rank := 0#usize, src_unit_axis := none }, src_logical_strides,
          dst_logical_strides, extents, src_strides, dst_strides)) ∧
    (0 < Ls.localLen → ∃ (sls dls ext' ss' ds' : Slice Std.Usize) (summary : FusedPlanSummary),
      write_logical_strides src_mem_shape src_perm src_logical_strides = ok (.Ok (), sls) ∧
      write_logical_strides dst_mem_shape dst_perm dst_logical_strides = ok (.Ok (), dls) ∧
      fuse_transpose_axes logical_shape dst_perm sls dls extents src_strides dst_strides =
        ok (.Ok summary.rank, ext', ss', ds') ∧
      build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm dst_mem_shape
        dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides =
        ok (.Ok summary, sls, dls, ext', ss', ds') ∧
      fuseAxes Ls Ld = (rawAxisTriples Ls Ld).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] ∧
      summary.rank.val = (fuseAxes Ls Ld).length ∧
      (∀ k < (fuseAxes Ls Ld).length,
        (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
        (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
        (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride) ∧
      (∀ (ext ss ds : Slice Std.Usize) (rank pos : Std.Usize), pos.val < N →
      ext.length = N → ss.length = N → ds.length = N →
      rank.val = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length →
      (∀ k < (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []).length,
        (vals ext)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.ext ∧
        (vals ss)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.srcStride ∧
        (vals ds)[k]! = (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])[k]!.dstStride) →
      fuse_transpose_axes_loop.body logical_shape dst_perm sls dls (Slice.len dst_perm) ext ss
        ds rank pos ⦃ cf =>
        ∃ ext' ss' ds' rank' pos', cf = .cont (ext', ss', ds', rank', pos') ∧
          pos'.val = pos.val + 1 ∧ ext'.length = N ∧ ss'.length = N ∧ ds'.length = N ∧
          rank'.val = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2).length ∧
          ∀ k < (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2).length,
            (vals ext')[k]! = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2)[k]!.ext ∧
            (vals ss')[k]! = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2)[k]!.srcStride ∧
            (vals ds')[k]! = (fuseStep (((rawAxisTriples Ls Ld).take pos.val).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []) (rawAxisTriples Ls Ld)[pos.val]!.1 (rawAxisTriples Ls Ld)[pos.val]!.2.1
          (rawAxisTriples Ls Ld)[pos.val]!.2.2)[k]!.dstStride ⦄)) := by
  have hN : logical_shape.length = N := by rw [← vals_length, hshape]; simp
  have h1 : src_mem_shape.length = logical_shape.length := by rw [← vals_length, hsm, hN]; simp
  have h2 : src_perm.length = logical_shape.length := by
    rw [← vals_length, hsp, hN]; simp [permVals]
  have h3 : dst_mem_shape.length = logical_shape.length := by rw [← vals_length, hdm, hN]; simp
  have h4 : dst_perm.length = logical_shape.length := by
    rw [← vals_length, hdp, hN]; simp [permVals]
  refine ⟨fun h0 => ?_, fun hpos => ?_⟩
  · have h0' : local_len = 0#usize := by rw [usize_eq_iff]; simp [hlen, h0]
    subst h0'
    exact build_fused_transpose_plan_empty _ _ _ _ _ _ _ _ _ _ h1 h2 h3 h4 (by omega) (by omega)
      (by omega) (by omega) (by omega)
  have hnot0 : local_len ≠ 0#usize := by
    intro h0; have := congrArg UScalar.val h0; simp [hlen] at this; omega
  have hposD : 0 < Ld.localLen := by rwa [← hbox.localLen_eq]
  have hmaxD : Ld.localLen ≤ Usize.max := by rwa [← hbox.localLen_eq]
  obtain ⟨⟨r1, sls⟩, hw1, hp1⟩ :=
    wp_spec_to_exists (pf_wls_exact Ls src_mem_shape src_perm src_logical_strides hpos hmax hsm hsp hsls)
  obtain ⟨rfl, hsl, hsv⟩ := hp1
  obtain ⟨⟨r2, dls⟩, hw2, hp2⟩ :=
    wp_spec_to_exists (pf_wls_exact Ld dst_mem_shape dst_perm dst_logical_strides hposD hmaxD hdm hdp hdls)
  obtain ⟨rfl, hdl, hdv⟩ := hp2
  obtain ⟨⟨r3, e1, s1, d1⟩, hf, hp3⟩ :=
    wp_spec_to_exists (pf_fuse_exact Ls Ld hbox hpos hmax logical_shape dst_perm sls dls extents
      src_strides dst_strides hshape hdp hsl hdl hsv hdv hext hss hds)
  obtain ⟨rank, rfl, hrank, -, -, -, hent⟩ := hp3
  obtain ⟨unit, hu, -⟩ := wp_spec_to_exists (pf_find_unit_spec s1 rank)
  have hb : build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm dst_mem_shape
      dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides =
      ok (.Ok { rank := rank, src_unit_axis := unit }, sls, dls, e1, s1, d1) := by
    unfold build_fused_transpose_plan
    simp only [bne_iff_ne, ne_eq, slice_len_eq_iff, h1, h2, h3, h4,
      show src_logical_strides.length = logical_shape.length by omega,
      show dst_logical_strides.length = logical_shape.length by omega,
      show extents.length = logical_shape.length by omega,
      show src_strides.length = logical_shape.length by omega,
      show dst_strides.length = logical_shape.length by omega, hnot0,
      not_true_eq_false, not_false_eq_true, ↓reduceIte]
    simp [hw1, hw2, hf, hu, core.result.Result.Insts.CoreOpsTry.branch]
  exact ⟨sls, dls, e1, s1, d1, { rank := rank, src_unit_axis := unit }, hw1, hw2, hf, hb, rfl,
    hrank, hent, fuse_step_spec Ls Ld hbox hpos hmax logical_shape dst_perm sls dls hshape hdp hsl
      hdl hsv hdv⟩

end PencilSpec.Impl.Array.Transpose.FusedPlan
