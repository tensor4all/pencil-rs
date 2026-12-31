import Aeneas
import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Impl.Io.ChunkedHeaderWords

/-! Refinement of `chunked_header_table` (`crates/pencil-io/src/mpi_protocol_kernel.rs`), the
kernel that `chunked.rs::header` calls to write a chunked header, against the rank counts, offsets,
axis lengths and layout words of `Algorithm.Io.IoChunkedRaw` (#445, 8c). -/
namespace PencilSpec.Impl.Io.ChunkedHeaderRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoChunkedRaw
open PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Algorithm.Io.Agreement
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.Io.IoCommon PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Io.ChunkedHeaderWords

/-! ## `chunked_header_table` -/

/-- Every word `chunked_header_table` writes: the twelve fixed words, the `global`, `extra`,
`grid`, `decomp` and `perm` words, and the rank records with counts `cnts` and their offsets. -/
def headerWords (code width : ℕ) (global extra grid decomp perm coords parts : List ℕ)
    (ranks headerLen endv : ℕ) (cnts : List ℕ) : List ℕ :=
  [leValue ChunkedRefinement.chunkedMagic, 4, headerLen, endv, code, width, global.length,
      extra.length, grid.length, ranks, 1, 0] ++
    (global ++ (extra ++ (grid ++ (decomp ++ (perm ++
      recordsWords global decomp coords parts decomp.length cnts
        (chunkedRankOffsets headerLen width cnts))))))

private theorem get_append_right {A B : List ℕ} (i : ℕ) : (A ++ B)[A.length + i]! = B[i]! := by
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_append_right]

private theorem get_append_left {A B : List ℕ} {i : ℕ} (h : i < A.length) :
    (A ++ B)[i]! = A[i]! := by
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_append_left h]

theorem chunked_header_table_spec (bytes : Slice Std.U8) (type_code : Std.U64) (width : Std.Usize)
    (global extra grid decomp perm coords parts : Slice Std.Usize) (endv : Std.Usize)
    (counts offsets : Slice Std.Usize) (cnts : List ℕ) (X : ℕ)
    (hdl : decomp.length = grid.length) (hpl : perm.length = global.length)
    (hcl : coords.length = counts.length * decomp.length)
    (hpa : parts.length = 2 * coords.length) (hol : offsets.length = counts.length)
    (hcnl : cnts.length = counts.length)
    (hx : PencilSpec.Algorithm.Io.IoFormat.elementCountImpl Usize.max (vals extra) = some X)
    (H : ∀ r < counts.length, checkedPrefixProduct Usize.max X
      (rangeLens (vals global) (vals decomp) (vals parts) (2 * r * decomp.length)) = some cnts[r]!)
    (hlen : bytes.length = 8 * (headerWords type_code.val width.val (vals global) (vals extra)
      (vals grid) (vals decomp) (vals perm) (vals coords) (vals parts) counts.length bytes.length
      endv.val cnts).length) :
    chunked_header_table bytes type_code width global extra grid decomp perm coords parts endv
      counts offsets ⦃ r =>
        (r.1 = .Ok () ↔ chunkedFinalOffset bytes.length width.val cnts = endv.val) ∧
        (r.1 = .Ok () →
          toBytes r.2.1 = ((headerWords type_code.val width.val (vals global) (vals extra)
            (vals grid) (vals decomp) (vals perm) (vals coords) (vals parts) counts.length
            bytes.length endv.val cnts).map le64).flatten ∧
          vals r.2.2.1 = cnts ∧ vals r.2.2.2 = chunkedRankOffsets bytes.length width.val cnts) ⦄ := by
  set W := headerWords type_code.val width.val (vals global) (vals extra) (vals grid)
    (vals decomp) (vals perm) (vals coords) (vals parts) counts.length bytes.length endv.val cnts
    with hWdef
  set n := global.length with hn
  set e := extra.length with he
  set m := grid.length with hm
  have hrl := recordsWords_length (vals global) (vals decomp) (vals coords) (vals parts)
    decomp.length cnts (chunkedRankOffsets bytes.length width.val cnts) (by simp [hcnl, hcl])
  simp only [vals_length] at hrl
  have hWl : W.length = 12 + (2 * n + e + 2 * m) + counts.length * (m + 2 * n + 2) := by
    simp only [hWdef, headerWords, List.length_append, vals_length, hrl, hcnl, List.length_cons,
      List.length_nil]
    rw [hdl, hpl]; ring
  have hbl : bytes.length ≤ Usize.max := slice_len_le_max bytes
  have hw0 : Wrote bytes W 0 := wrote_zero bytes W hlen
  have hfix : ∀ i < 12, W[i]! = [leValue ChunkedRefinement.chunkedMagic, 4, bytes.length, endv.val,
      type_code.val, width.val, n, e, m, counts.length, 1, 0][i]! := by
    intro i hi; rw [hWdef, headerWords, get_append_left (by simp; omega)]; simp [vals_length, hn, he, hm]
  have hseg : ∀ (A : List ℕ) (i : ℕ), i < A.length → ∀ B : List ℕ,
      (A ++ B)[i]! = A[i]! := fun A i h B => get_append_left h
  have hW12 : ∀ i, W[12 + i]! = ((vals global) ++ ((vals extra) ++ ((vals grid) ++
      ((vals decomp) ++ ((vals perm) ++ recordsWords (vals global) (vals decomp) (vals coords)
        (vals parts) decomp.length cnts (chunkedRankOffsets bytes.length width.val cnts))))))[i]! :=
    fun i => by
      rw [hWdef, headerWords, List.getElem!_eq_getElem?_getD, List.getElem!_eq_getElem?_getD,
        List.getElem?_append_right (by simp)]
      simp [vals_length]
  unfold chunked_header_table
  simp only [lift, bind_ok]
  apply WP.spec_bind (put_word_wrote bytes 0#usize _ W 0 hw0 (by omega) rfl (by
    rw [hfix 0 (by omega)]; exact ChunkedRefinement.chunked_magic_val))
  intro b1 hb1
  apply WP.spec_bind (put_word_wrote b1 8#usize _ W 1 hb1 (by omega) rfl (by
    rw [hfix 1 (by omega), ChunkedRefinement.chunked_version_eq]; rfl))
  intro b2 hb2
  apply WP.spec_bind (put_word_wrote b2 16#usize _ W 2 hb2 (by omega) rfl (by
    rw [hfix 2 (by omega), cast_u64_val, Slice.len_val]; rfl))
  intro b3 hb3
  apply WP.spec_bind (put_word_wrote b3 24#usize _ W 3 hb3 (by omega) rfl (by
    rw [hfix 3 (by omega), cast_u64_val]; rfl))
  intro b4 hb4
  apply WP.spec_bind (put_word_wrote b4 32#usize _ W 4 hb4 (by omega) rfl (by
    rw [hfix 4 (by omega)]; rfl))
  intro b5 hb5
  apply WP.spec_bind (put_word_wrote b5 40#usize _ W 5 hb5 (by omega) rfl (by
    rw [hfix 5 (by omega), cast_u64_val]; rfl))
  intro b6 hb6
  apply WP.spec_bind (put_word_wrote b6 48#usize _ W 6 hb6 (by omega) rfl (by
    rw [hfix 6 (by omega), cast_u64_val, Slice.len_val]; rfl))
  intro b7 hb7
  apply WP.spec_bind (put_word_wrote b7 56#usize _ W 7 hb7 (by omega) rfl (by
    rw [hfix 7 (by omega), cast_u64_val, Slice.len_val]; rfl))
  intro b8 hb8
  apply WP.spec_bind (put_word_wrote b8 64#usize _ W 8 hb8 (by omega) rfl (by
    rw [hfix 8 (by omega), cast_u64_val, Slice.len_val]; rfl))
  intro b9 hb9
  apply WP.spec_bind (put_word_wrote b9 72#usize _ W 9 hb9 (by omega) rfl (by
    rw [hfix 9 (by omega), cast_u64_val, Slice.len_val]; rfl))
  intro b10 hb10
  apply WP.spec_bind (put_word_wrote b10 80#usize _ W 10 hb10 (by omega) rfl (by
    rw [hfix 10 (by omega)]; rfl))
  intro b11 hb11
  apply WP.spec_bind (put_word_wrote b11 88#usize _ W 11 hb11 (by omega) rfl (by
    rw [hfix 11 (by omega)]; rfl))
  intro b12 hb12
  set rec := recordsWords (vals global) (vals decomp) (vals coords) (vals parts)
    decomp.length cnts (chunkedRankOffsets bytes.length width.val cnts) with hrec
  have hnl : (vals global).length = n := vals_length _
  have hel : (vals extra).length = e := vals_length _
  have hml : (vals grid).length = m := vals_length _
  have hdl' : (vals decomp).length = m := by rw [vals_length, hdl]
  have hpl' : (vals perm).length = n := by rw [vals_length, hpl]
  have hget : ∀ (A B : List ℕ) (i : ℕ), (A ++ B)[A.length + i]! = B[i]! :=
    fun A B i => get_append_right i
  have hglob : ∀ i < n, W[12 + i]! = (vals global)[0 + i]! := by
    intro i hi; rw [hW12, get_append_left (by omega), zero_add]
  have hext : ∀ i < e, W[12 + n + i]! = (vals extra)[0 + i]! := by
    intro i hi
    rw [add_assoc, hW12, ← hnl, hget, get_append_left (by omega), zero_add]
  have hgrd : ∀ i < m, W[12 + (n + e) + i]! = (vals grid)[0 + i]! := by
    intro i hi
    rw [add_assoc, hW12, ← hnl, ← hel, add_assoc, hget, hget, get_append_left (by omega), zero_add]
  have hdcp : ∀ i < m, W[12 + (n + e + m) + i]! = (vals decomp)[0 + i]! := by
    intro i hi
    rw [add_assoc, hW12, ← hnl, ← hel, ← hml, add_assoc, add_assoc, hget, hget, hget,
      get_append_left (by omega), zero_add]
  have hprm : ∀ i < n, W[12 + (n + e + 2 * m) + i]! = (vals perm)[0 + i]! := by
    intro i hi
    rw [add_assoc, hW12, show n + e + 2 * m + i = (vals global).length + ((vals extra).length +
      ((vals grid).length + ((vals decomp).length + i))) by rw [hnl, hel, hml, hdl']; ring,
      hget, hget, hget, hget, get_append_left (by omega), zero_add]
  have hrecs : ∀ i < counts.length * (m + 2 * n + 2),
      W[12 + (2 * n + e + 2 * m) + i]! = rec[i]! := by
    intro i hi
    rw [add_assoc, hW12, show 2 * n + e + 2 * m + i = (vals global).length + ((vals extra).length +
      ((vals grid).length + ((vals decomp).length + ((vals perm).length + i)))) by
      rw [hnl, hel, hml, hdl', hpl']; ring, hget, hget, hget, hget, hget]
  have hbytes : 8 * (12 + (2 * n + e + 2 * m)) ≤ bytes.length := by rw [hlen, hWl]; omega
  have hWk : 12 + (2 * n + e + 2 * m) + counts.length * (m + 2 * n + 2) ≤ W.length := by omega
  apply WP.spec_bind (put_usize_words_wrote b12 96#usize global 0#usize (Slice.len global) W 12
    hb12 rfl (by simp) (by simp only [Slice.len_val]; omega) (by simpa using hglob))
  intro b13 hb13
  simp only [Slice.len_val] at hb13
  step as ⟨i9, i9_post⟩
  step as ⟨i10, i10_post⟩
  apply WP.spec_bind (put_usize_words_wrote b13 i10 extra 0#usize (Slice.len extra) W (12 + n)
    hb13 (by rw [i10_post, i9_post]; simp; ring) (by simp)
    (by simp only [Slice.len_val]; omega) (by simpa using hext))
  intro b14 hb14
  simp only [Slice.len_val] at hb14
  step as ⟨i11, i11_post⟩
  step as ⟨i12, i12_post⟩
  step as ⟨i13, i13_post⟩
  apply WP.spec_bind (put_usize_words_wrote b14 i13 grid 0#usize (Slice.len grid) W (12 + (n + e))
    (by rwa [← add_assoc]) (by rw [i13_post, i12_post, i11_post]; simp; ring)
    (by simp) (by simp only [Slice.len_val]; omega) (by simpa using hgrd))
  intro b15 hb15
  simp only [Slice.len_val] at hb15
  step as ⟨i14, i14_post⟩
  step as ⟨i15, i15_post⟩
  step as ⟨i16, i16_post⟩
  apply WP.spec_bind (put_usize_words_wrote b15 i16 decomp 0#usize (Slice.len grid) W
    (12 + (n + e + m)) (by rwa [← add_assoc]) (by
      rw [i16_post, i15_post, i14_post, i11_post]; simp; ring)
    (by have := Slice.len_val grid; have : (0#usize).val = 0 := rfl; omega)
    (by have := Slice.len_val grid; omega) (by simpa using hdcp))
  intro b16 hb16
  simp only [Slice.len_val] at hb16
  step as ⟨i17, i17_post⟩
  step as ⟨i18, i18_post⟩
  step as ⟨i19, i19_post⟩
  step as ⟨i20, i20_post⟩
  apply WP.spec_bind (put_usize_words_wrote b16 i20 perm 0#usize (Slice.len global) W
    (12 + (n + e + 2 * m)) (by rw [show 12 + (n + e + 2 * m) = 12 + (n + e + m) + m by ring]; exact hb16)
    (by rw [i20_post, i19_post, i18_post, i17_post, i11_post]; simp; ring)
    (by have := Slice.len_val global; have : (0#usize).val = 0 := rfl; omega)
    (by have := Slice.len_val global; omega) (by simpa using hprm))
  intro b17 hb17
  simp only [Slice.len_val] at hb17
  apply WP.spec_bind (ChunkedRefinement.product_zero_first_spec extra)
  intro o ho
  rw [show extra.val.map (·.val) = vals extra from rfl, hx] at ho
  cases o with
  | none => simp at ho
  | some x =>
    simp only [Option.map_some, Option.some.injEq] at ho
    dsimp only
    step as ⟨i21, i21_post⟩
    step as ⟨i22, i22_post⟩
    step as ⟨i23, i23_post⟩
    step as ⟨i24, i24_post⟩
    step as ⟨i25, i25_post⟩
    have hR : decomp.length + 2 * global.length + 2 = m + 2 * n + 2 := by rw [hdl]
    apply WP.spec_bind (chunked_rank_records_wrote b17 i25 global decomp coords parts x width
      (Slice.len bytes) counts offsets cnts W (12 + (2 * n + e + 2 * m)) hcl hpa hol hcnl
      (by rw [ho]; exact H)
      (by rw [show 12 + (2 * n + e + 2 * m) = 12 + (n + e + 2 * m) + n by ring]; exact hb17)
      (by rw [i25_post, i24_post, i23_post, i22_post, i21_post, i17_post]; simp; ring)
      (by rw [hR]; omega)
      (by rw [hR]; intro i hi; rw [hrecs i hi, hrec, Slice.len_val]))
    rintro ⟨o1, b18, c1, of1⟩ ⟨ho1, hrest⟩
    simp only [Slice.len_val] at ho1 hrest
    have hev : endv.val ≤ Usize.max := usize_val_le_max endv
    cases o1 with
    | none =>
      apply (WP.spec_ok _).2
      simp only [reduceCtorEq, false_iff, false_implies, and_true]
      intro hF
      rw [hF, ite_eq_left hev] at ho1
      simp at ho1
    | some last =>
      have hF : chunkedFinalOffset bytes.length width.val cnts ≤ Usize.max := by
        by_contra hc; rw [ite_eq_right hc] at ho1; simp at ho1
      rw [ite_eq_left hF] at ho1
      simp only [Option.map_some, Option.some.injEq] at ho1
      obtain ⟨hb18, hc1, hof1⟩ := hrest rfl
      by_cases hne : (last != endv) = true
      · simp only [uncurry_apply_pair, hne, ↓reduceIte, WP.spec_ok, reduceCtorEq, false_iff,
          false_implies, and_true]
        intro h; exact (usize_bne_iff _ _).1 hne (by rw [ho1, h])
      · simp only [uncurry_apply_pair, hne, Bool.false_eq_true, ↓reduceIte, WP.spec_ok, true_iff,
          forall_const]
        refine ⟨?_, ?_, hc1, hof1⟩
        · have := (usize_bne_iff last endv).not.1 hne
          rw [← ho1]; omega
        · apply wrote_all
          rw [hWl, show 12 + (2 * n + e + 2 * m) + counts.length * (m + 2 * n + 2) =
            12 + (2 * n + e + 2 * m) + counts.length * (decomp.length + 2 * global.length + 2) by
            rw [hR]]
          exact hb18

/-! ## The header against `Algorithm.Io.IoChunkedRaw` -/

private theorem cpp_some (cap acc : ℕ) (ds : List ℕ)
    (h : ∀ k ≤ ds.length, acc * (ds.take k).prod ≤ cap) :
    checkedPrefixProduct cap acc ds = some (acc * ds.prod) := by
  induction ds generalizing acc with
  | nil => simp [checkedPrefixProduct]
  | cons d ds ih =>
    have h1 := h 1 (by simp)
    simp only [List.take_succ_cons, List.take_zero, List.prod_cons, List.prod_nil, mul_one] at h1
    rw [checkedPrefixProduct, ite_eq_left h1, ih (acc * d) (fun k hk => by
      have := h (k + 1) (by simp; omega)
      simpa [List.take_succ_cons, mul_assoc] using this)]
    simp [mul_assoc]

private theorem list_prod_range' (f : ℕ → ℕ) (n : ℕ) :
    ((List.range n).map f).prod = ∏ i ∈ Finset.range n, f i := by
  induction n with
  | zero => simp
  | succ n ih => rw [List.range_succ, List.map_append, List.prod_append, ih, Finset.prod_range_succ]; simp

private theorem prefix_prod_le (f g : ℕ → ℕ) (n k : ℕ) (hfg : ∀ i < n, f i ≤ g i) :
    (((List.range n).map f).take k).prod ≤ (((List.range n).map g).take k).prod := by
  rw [← List.map_take, ← List.map_take, List.take_range, list_prod_range', list_prod_range']
  exact Finset.prod_le_prod (fun i hi => hfg i (by simp at hi; omega))

private theorem map_range_getElem (l : List ℕ) : (List.range l.length).map (fun a => l[a]!) = l := by
  apply List.ext_getElem (by simp)
  intro i h1 h2
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h2]

/-- The facts `chunked.rs::header` has once `chunked_header_geometry` accepts. -/
theorem geometry_facts (global extra grid decomp perm : Slice Std.Usize) (ranks width : Std.Usize)
    (g : ChunkedHeaderGeometry)
    (h : chunked_header_geometry global extra grid decomp perm ranks width = ok (.Ok g)) :
    ChunkedRefinement.layoutValidSpec (vals global) (vals extra) (vals grid) (vals decomp)
        (vals perm) ranks.val ∧
      g.header_len.val = chunkedHeaderBytes global.length extra.length grid.length ranks.val ∧
      g.end.val = g.header_len.val + (vals global).prod * (vals extra).prod * width.val ∧
      (vals global).prod * (vals extra).prod ≤ Usize.max ∧
      (0 ∈ vals extra ∨ (vals extra).prod ≤ Usize.max) := by
  obtain ⟨r, hr, hv⟩ := ChunkedRefinement.chunked_header_geometry_refines_algorithm global extra
    grid decomp perm ranks width
  rw [h, ok.injEq] at hr
  subst hr
  unfold ChunkedRefinement.headerGeometrySpec ChunkedRefinement.payloadEndSpec at hv
  simp only [List.length_map] at hv
  split_ifs at hv with h1 h2
  · simp only [Option.map_some, ChunkedRefinement.toResult, resultVal,
      core.result.Result.Ok.injEq, Prod.mk.injEq] at hv
    exact ⟨h1.1, hv.1, by rw [hv.2, hv.1]; rfl, h2.2.2.1, h2.2.1⟩
  all_goals simp [ChunkedRefinement.toResult, resultVal] at hv

/-- The first word of the range of `axis`: the `partition_range` start of a decomposed axis, else
zero. -/
def axisStart (global grid decomp coords : List ℕ) (axis : ℕ) : ℕ :=
  if axis ∈ decomp then partStart global[axis]! grid[decomp.idxOf axis]! coords[decomp.idxOf axis]!
  else 0

/-- The identifying words of a header word image with `n`, `e`, `m` and `ranks`: the commit and
`e` words, the shape, grid and axis words, and each rank's coordinates. -/
def identWords (W : List ℕ) (n e m ranks : ℕ) : List ℕ :=
  W[10]! :: W[7]! :: ((W.drop 12).take (2 * n + e + 2 * m) ++
    ((List.range ranks).map fun r =>
      (W.drop (12 + (2 * n + e + 2 * m) + r * (m + 2 * n + 2))).take m).flatten)

private theorem ofFn_eq_map_range (n : ℕ) (g : ℕ → List ℕ) :
    List.ofFn (fun r : Fin n => g r) = (List.range n).map g := by
  apply List.ext_getElem (by simp)
  intro i h1 h2
  simp

private theorem take_drop_eq_of_get {W X : List ℕ} {k m : ℕ} (hk : k + m ≤ W.length)
    (hX : X.length = m) (h : ∀ i < m, W[k + i]! = X[i]!) : (W.drop k).take m = X := by
  apply List.ext_getElem (by simp; omega)
  intro i h1 h2
  have := h i (by omega)
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (show k + i < W.length by
    omega), List.getElem?_eq_getElem (show i < X.length by omega), Option.getD_some] at this
  simp [this]

/-- The identifying words of the header image are the commit word 1, the `extra` rank, the shape,
grid and axis words and every rank's coordinates. -/
theorem identWords_headerWords (code width : ℕ) (global extra grid decomp perm coords parts : List ℕ)
    (ranks headerLen endv : ℕ) (cnts : List ℕ) (hdl : decomp.length = grid.length)
    (hpl : perm.length = global.length) (hcl : ranks * grid.length ≤ coords.length)
    (hcnl : cnts.length = ranks) :
    identWords (headerWords code width global extra grid decomp perm coords parts ranks headerLen
        endv cnts) global.length extra.length grid.length ranks =
      1 :: extra.length :: (global ++ (extra ++ (grid ++ (decomp ++ (perm ++
        ((List.range ranks).map fun r => (coords.drop (r * grid.length)).take grid.length).flatten))))) := by
  set rec := recordsWords global decomp coords parts decomp.length cnts
    (chunkedRankOffsets headerLen width cnts) with hrec
  have hrl : rec.length = ranks * (grid.length + 2 * global.length + 2) := by
    rw [hrec, recordsWords_length _ _ _ _ _ _ _ (by rw [hcnl, hdl]; exact hcl), hcnl, hdl]
  set A := [leValue ChunkedRefinement.chunkedMagic, 4, headerLen, endv, code, width, global.length,
    extra.length, grid.length, ranks, 1, 0] with hA
  set B := global ++ (extra ++ (grid ++ (decomp ++ perm))) with hB
  have hBl : B.length = 2 * global.length + extra.length + 2 * grid.length := by
    simp only [hB, List.length_append, hdl, hpl]; ring
  have hW : headerWords code width global extra grid decomp perm coords parts ranks headerLen endv
      cnts = A ++ (B ++ rec) := by
    simp only [headerWords, hA, hB, hrec, List.append_assoc]
  have hWl : (A ++ (B ++ rec)).length = 12 + (2 * global.length + extra.length + 2 * grid.length) +
      ranks * (grid.length + 2 * global.length + 2) := by
    simp only [List.length_append, hBl, hrl, hA, List.length_cons, List.length_nil]
    ring
  rw [hW]
  unfold identWords
  congr 2
  rw [show global ++ (extra ++ (grid ++ (decomp ++ (perm ++ ((List.range ranks).map fun r =>
    (coords.drop (r * grid.length)).take grid.length).flatten)))) = B ++ ((List.range ranks).map
      fun r => (coords.drop (r * grid.length)).take grid.length).flatten by
    simp only [hB, List.append_assoc]]
  congr 1
  · apply take_drop_eq_of_get (by omega) hBl
    intro i hi
    rw [show 12 + i = A.length + i by simp [hA], get_append_right, get_append_left (by omega)]
  · congr 1
    apply List.map_congr_left
    intro r hr
    have hr' := List.mem_range.1 hr
    have hRle : (r + 1) * (grid.length + 2 * global.length + 2) ≤
        ranks * (grid.length + 2 * global.length + 2) := Nat.mul_le_mul_right _ (by omega)
    have hcm : (r + 1) * grid.length ≤ coords.length :=
      le_trans (Nat.mul_le_mul_right _ (by omega)) hcl
    rw [add_mul, one_mul] at hRle hcm
    have hcs : ((coords.drop (r * grid.length)).take grid.length).length = grid.length := by
      rw [List.length_take, List.length_drop]; omega
    apply take_drop_eq_of_get (by omega) hcs
    intro i hi
    rw [show 12 + (2 * global.length + extra.length + 2 * grid.length) +
        r * (grid.length + 2 * global.length + 2) + i = A.length + (B.length +
          (r * (decomp.length + 2 * global.length + 2) + i)) by simp [hA, hBl, hdl]; ring,
      get_append_right, get_append_right, hrec,
      recordsWords_get _ _ _ _ _ _ _ _ _ (by rw [hcnl, hdl]; exact hcl) (by omega)
        (by rw [hdl]; omega),
      recordWords, List.append_assoc, get_append_left (by rw [hdl, hcs]; exact hi), hdl]

/-- `chunked_header_table` on the slices `chunked.rs::header` passes once the geometry is accepted
and the buffers are reserved. -/
private theorem chunked_header_table_ok (bytes : Slice Std.U8) (type_code : Std.U64)
    (width : Std.Usize) (global extra grid decomp perm coords parts : Slice Std.Usize)
    (counts offsets : Slice Std.Usize) (g : ChunkedHeaderGeometry)
    (hgeom : chunked_header_geometry global extra grid decomp perm (Slice.len counts) width =
      ok (.Ok g))
    (hlen : bytes.length = g.header_len.val)
    (hcl : coords.length = counts.length * grid.length) (hpa : parts.length = 2 * coords.length)
    (hol : offsets.length = counts.length)
    (hpart : ∀ r < counts.length, ∀ j < grid.length,
      (vals coords)[r * grid.length + j]! < (vals grid)[j]! ∧
      (vals parts)[2 * (r * grid.length + j)]! = partStart (vals global)[(vals decomp)[j]!]!
        (vals grid)[j]! (vals coords)[r * grid.length + j]! ∧
      (vals parts)[2 * (r * grid.length + j) + 1]! = partEnd (vals global)[(vals decomp)[j]!]!
        (vals grid)[j]! (vals coords)[r * grid.length + j]!) :
    let coordsOf := fun r => ((vals coords).drop (r * grid.length)).take grid.length
    let cnts := (List.range counts.length).map fun r =>
      chunkedRankCount (vals global) (vals extra) (vals grid) (vals decomp) (coordsOf r)
    let W := headerWords type_code.val width.val (vals global) (vals extra) (vals grid)
      (vals decomp) (vals perm) (vals coords) (vals parts) counts.length g.header_len.val
      g.end.val cnts
    ∃ res b' c' o', chunked_header_table bytes type_code width global extra grid decomp perm
        coords parts g.end counts offsets = ok (res, b', c', o') ∧
      (res = .Ok () ↔ chunkedFinalOffset g.header_len.val width.val cnts = g.end.val) ∧
      (res = .Ok () → toBytes b' = (W.map le64).flatten ∧ vals c' = cnts ∧
        vals o' = chunkedRankOffsets g.header_len.val width.val cnts) ∧
      (∀ r < counts.length, ∀ a < global.length,
        axisRange (vals global) (vals decomp) (vals parts) (2 * r * grid.length) a =
          (axisStart (vals global) (vals grid) (vals decomp) (coordsOf r) a,
            axisStart (vals global) (vals grid) (vals decomp) (coordsOf r) a +
              chunkedAxisLen (vals global) (vals grid) (vals decomp) (coordsOf r) a)) ∧
      (∀ L : ChunkedLayout global.length grid.length counts.length,
        List.ofFn L.globalShape = vals global → L.extra = vals extra →
        List.ofFn L.grid = vals grid → List.ofFn (fun t => (L.decomp t : ℕ)) = vals decomp →
        List.ofFn (fun i => (L.perm i : ℕ)) = vals perm →
        (∀ r : Fin counts.length, List.ofFn (L.rankCoord r) = coordsOf r) →
        identWords W global.length extra.length grid.length counts.length =
          chunkedLayoutWords L 1) := by
  intro coordsOf cnts W
  obtain ⟨⟨hn0, hne, hm0, hmn, hdl, hpl, hg0, hgr0, -, hnd, hdr, -, -⟩, hhl, hend, hGE, hE⟩ :=
    geometry_facts global extra grid decomp perm (Slice.len counts) width g hgeom
  simp only [vals_length] at hn0 hne hm0 hmn hdl hpl
  simp only [Slice.len_val] at hhl
  have hcoordsOf : ∀ r < counts.length, ∀ j < grid.length,
      (coordsOf r)[j]! = (vals coords)[r * grid.length + j]! := by
    intro r hr j hj
    simp only [coordsOf, List.getElem!_eq_getElem?_getD, List.getElem?_take, ite_eq_left hj,
      List.getElem?_drop]
  have haxis : ∀ r < counts.length, ∀ a < global.length,
      axisRange (vals global) (vals decomp) (vals parts) (2 * r * grid.length) a =
        (axisStart (vals global) (vals grid) (vals decomp) (coordsOf r) a,
          axisStart (vals global) (vals grid) (vals decomp) (coordsOf r) a +
            chunkedAxisLen (vals global) (vals grid) (vals decomp) (coordsOf r) a) := by
    intro r hr a ha
    unfold axisRange axisStart chunkedAxisLen
    by_cases hd : a ∈ vals decomp
    · have hj : (vals decomp).idxOf a < grid.length := by
        rw [← hdl, ← vals_length decomp]; exact List.idxOf_lt_length_of_mem hd
      have hdj : (vals decomp)[(vals decomp).idxOf a]! = a := by
        rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem
          (List.idxOf_lt_length_of_mem hd), Option.getD_some, List.getElem_idxOf]
      obtain ⟨-, hs, he⟩ := hpart r hr _ hj
      rw [hdj] at hs he
      simp only [hd, ↓reduceIte, Prod.mk.injEq]
      rw [show 2 * r * grid.length + 2 * (vals decomp).idxOf a =
        2 * (r * grid.length + (vals decomp).idxOf a) by ring, hs, he, hcoordsOf r hr _ hj]
      refine ⟨rfl, ?_⟩
      have := partStart_le_partEnd (vals global)[a]! (vals grid)[(vals decomp).idxOf a]!
        (vals coords)[r * grid.length + (vals decomp).idxOf a]!
      unfold partLen; omega
    · simp [hd]
  have hlens : ∀ r < counts.length,
      rangeLens (vals global) (vals decomp) (vals parts) (2 * r * decomp.length) =
        (List.range global.length).map
          (chunkedAxisLen (vals global) (vals grid) (vals decomp) (coordsOf r)) := by
    intro r hr
    unfold rangeLens
    rw [vals_length, hdl]
    apply List.map_congr_left
    intro a ha
    rw [haxis r hr a (List.mem_range.1 ha)]
    simp
  have hlenle : ∀ r < counts.length, ∀ a < global.length,
      chunkedAxisLen (vals global) (vals grid) (vals decomp) (coordsOf r) a ≤ (vals global)[a]! := by
    intro r hr a ha
    unfold chunkedAxisLen
    split_ifs with hd
    · have hj : (vals decomp).idxOf a < grid.length := by
        rw [← hdl, ← vals_length decomp]; exact List.idxOf_lt_length_of_mem hd
      obtain ⟨hc, -, -⟩ := hpart r hr _ hj
      rw [← hcoordsOf r hr _ hj] at hc
      unfold partLen
      have := partEnd_le_length (vals global)[a]! _ _ (by omega) hc
      omega
    · exact le_rfl
  have hX : PencilSpec.Algorithm.Io.IoFormat.elementCountImpl Usize.max (vals extra) =
      some (vals extra).prod := by
    rw [ChunkedRefinement.elementCount_eq]
    split_ifs with h0 hp
    · rw [List.prod_eq_zero h0]
    · rfl
    · exfalso; rcases hE with h | h
      · exact h0 h
      · exact hp h
  have hcnt : ∀ r < counts.length, cnts[r]! =
      (vals extra).prod * ((List.range global.length).map
        (chunkedAxisLen (vals global) (vals grid) (vals decomp) (coordsOf r))).prod := by
    intro r hr
    simp only [cnts, chunkedRankCount, List.getElem!_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range hr, Option.map_some, Option.getD_some, vals_length]
  have H : ∀ r < counts.length, checkedPrefixProduct Usize.max (vals extra).prod
      (rangeLens (vals global) (vals decomp) (vals parts) (2 * r * decomp.length)) =
        some cnts[r]! := by
    intro r hr
    rw [hlens r hr, hcnt r hr]
    apply cpp_some
    intro k _
    calc (vals extra).prod * (((List.range global.length).map
            (chunkedAxisLen (vals global) (vals grid) (vals decomp) (coordsOf r))).take k).prod
        ≤ (vals extra).prod * (((List.range global.length).map
            (fun a => (vals global)[a]!)).take k).prod :=
          Nat.mul_le_mul_left _ (prefix_prod_le _ _ _ _ (hlenle r hr))
      _ ≤ (vals extra).prod * (vals global).prod := by
          apply Nat.mul_le_mul_left
          rw [← vals_length global, map_range_getElem]
          exact prod_take_le_of_no_zero _ hg0 _
      _ ≤ Usize.max := by rw [mul_comm]; exact hGE
  have hcnl : cnts.length = counts.length := by simp [cnts]
  have hWl : ∀ hl, (headerWords type_code.val width.val (vals global) (vals extra) (vals grid)
      (vals decomp) (vals perm) (vals coords) (vals parts) counts.length hl g.end.val cnts).length =
        chunkedHeaderWords global.length extra.length grid.length counts.length := by
    intro hl
    have := recordsWords_length (vals global) (vals decomp) (vals coords) (vals parts)
      decomp.length cnts (chunkedRankOffsets hl width.val cnts) (by simp [hcnl, hcl, hdl])
    simp only [hdl, hcnl, vals_length] at this
    simp only [headerWords, List.length_append, vals_length, hdl, this, List.length_cons,
      List.length_nil, chunkedHeaderWords, hpl]
    ring
  have hspec := chunked_header_table_spec bytes type_code width global extra grid decomp perm
    coords parts g.end counts offsets cnts (vals extra).prod hdl hpl (by rw [hcl, hdl]) hpa hol
    hcnl hX H (by rw [hWl, hlen, hhl, chunkedHeaderBytes])
  obtain ⟨⟨res, b', c', o'⟩, hr, hres⟩ := wp_spec_to_exists hspec
  rw [hlen] at hres
  refine ⟨res, b', c', o', hr, hres.1, hres.2, haxis, ?_⟩
  intro L hg he hgr hd hp hc
  have hid := identWords_headerWords type_code.val width.val (vals global) (vals extra) (vals grid)
    (vals decomp) (vals perm) (vals coords) (vals parts) counts.length g.header_len.val g.end.val
    cnts (by rw [vals_length, vals_length, hdl]) (by rw [vals_length, vals_length, hpl])
    (by rw [vals_length, vals_length, hcl]) hcnl
  simp only [vals_length] at hid
  rw [hid]
  unfold chunkedLayoutWords
  rw [hg, he, hgr, hd, hp, vals_length]
  congr
  rw [show (List.ofFn fun r => List.ofFn (L.rankCoord r)) = List.ofFn fun r : Fin counts.length =>
    coordsOf r from congrArg List.ofFn (funext hc), ofFn_eq_map_range]

/-- `chunked.rs::header` from `chunked_header_geometry` on: the geometry kernel's result is
`ChunkedRefinement.headerGeometrySpec` (its `Err` is returned as `invalid()`), and only on its `Ok`
does Rust reserve `bytes` (its `header_len`), the `counts`, `offsets`, `coords` and `parts` table
and fill `coords` and `parts` with each rank's coordinates (rank-major) and the
`pencil_array::partition_range` bounds of its grid axes. `chunked_header_table` then succeeds
exactly when the payload of the rank counts `chunkedRankCount` ends at the geometry's `end`
(`chunkedFinalOffset`); it fills `counts` and `offsets` with `chunkedRankCount` and
`chunkedRankOffsets` and writes the header words, whose axis ranges have length `chunkedAxisLen`
and whose identifying words are `chunkedLayoutWords` of the layout with commit word 1. -/
theorem chunked_header_table_final (type_code : Std.U64) (width ranks : Std.Usize)
    (global extra grid decomp perm : Slice Std.Usize) :
    ∃ gr, chunked_header_geometry global extra grid decomp perm ranks width = ok gr ∧
      resultVal (fun g => (g.header_len.val, g.end.val)) gr =
        ChunkedRefinement.toResult (ChunkedRefinement.headerGeometrySpec (vals global)
          (vals extra) (vals grid) (vals decomp) (vals perm) ranks.val width.val) ∧
      ∀ g, gr = .Ok g →
      ∀ (bytes : Slice Std.U8) (counts offsets coords parts : Slice Std.Usize),
        bytes.length = g.header_len.val → counts.length = ranks.val →
        offsets.length = ranks.val → coords.length = ranks.val * grid.length →
        parts.length = 2 * coords.length →
        (∀ r < ranks.val, ∀ j < grid.length,
          (vals coords)[r * grid.length + j]! < (vals grid)[j]! ∧
          (vals parts)[2 * (r * grid.length + j)]! = partStart (vals global)[(vals decomp)[j]!]!
            (vals grid)[j]! (vals coords)[r * grid.length + j]! ∧
          (vals parts)[2 * (r * grid.length + j) + 1]! = partEnd (vals global)[(vals decomp)[j]!]!
            (vals grid)[j]! (vals coords)[r * grid.length + j]!) →
        let coordsOf := fun r => ((vals coords).drop (r * grid.length)).take grid.length
        let cnts := (List.range counts.length).map fun r =>
          chunkedRankCount (vals global) (vals extra) (vals grid) (vals decomp) (coordsOf r)
        let W := headerWords type_code.val width.val (vals global) (vals extra) (vals grid)
          (vals decomp) (vals perm) (vals coords) (vals parts) counts.length g.header_len.val
          g.end.val cnts
        ∃ res b' c' o', chunked_header_table bytes type_code width global extra grid decomp perm
            coords parts g.end counts offsets = ok (res, b', c', o') ∧
          (res = .Ok () ↔ chunkedFinalOffset g.header_len.val width.val cnts = g.end.val) ∧
          (res = .Ok () → toBytes b' = (W.map le64).flatten ∧ vals c' = cnts ∧
            vals o' = chunkedRankOffsets g.header_len.val width.val cnts) ∧
          (∀ r < counts.length, ∀ a < global.length,
            axisRange (vals global) (vals decomp) (vals parts) (2 * r * grid.length) a =
              (axisStart (vals global) (vals grid) (vals decomp) (coordsOf r) a,
                axisStart (vals global) (vals grid) (vals decomp) (coordsOf r) a +
                  chunkedAxisLen (vals global) (vals grid) (vals decomp) (coordsOf r) a)) ∧
          (∀ L : ChunkedLayout global.length grid.length counts.length,
            List.ofFn L.globalShape = vals global → L.extra = vals extra →
            List.ofFn L.grid = vals grid → List.ofFn (fun t => (L.decomp t : ℕ)) = vals decomp →
            List.ofFn (fun i => (L.perm i : ℕ)) = vals perm →
            (∀ r : Fin counts.length, List.ofFn (L.rankCoord r) = coordsOf r) →
            identWords W global.length extra.length grid.length counts.length =
              chunkedLayoutWords L 1) := by
  obtain ⟨gr, hgr, hv⟩ := ChunkedRefinement.chunked_header_geometry_refines_algorithm global extra
    grid decomp perm ranks width
  refine ⟨gr, hgr, hv, ?_⟩
  rintro g rfl bytes counts offsets coords parts hlen hcn hol hcl hpa hpart
  have hr : Slice.len counts = ranks := UScalar.eq_of_val_eq (by simp [hcn])
  rw [← hr] at hgr
  rw [← hcn] at hol hcl hpart
  exact chunked_header_table_ok bytes type_code width global extra grid decomp perm coords parts
    counts offsets g hgr hlen hcl hpa hol hpart

end PencilSpec.Impl.Io.ChunkedHeaderRefinement
