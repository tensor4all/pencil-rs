import Aeneas
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Algorithm.Array.RegionWalk.Oblivious
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared
import PencilSpec.Impl.Array.Transpose.FusedPlan
import PencilSpec.Impl.Array.Transpose.LocalCopy
import PencilSpec.Impl.Array.Transpose.LocalOdometer

/-! `fused_copy` (`FusedPlan::copy` of `LocalTransposePlan::execute_views` and
`execute_in_place`) writes every slot of the local transpose exactly as
`Algorithm.Array.Transpose.LayoutAndLocal.localTransposeAt` prescribes, along the trace of
`fusedOffsetPairs` and, in the tile branch, `obliviousVisit` with `strided2dOffsets`. -/
namespace PencilSpec.Impl.Array.Transpose.LocalTranspose

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.Transpose.FusedPlan
open PencilSpec.Algorithm.Array.RegionWalk.Oblivious
open PencilSpec.Impl.Array.Transpose.LocalCopy
open PencilSpec.Impl.Array.Transpose.LocalOdometer

/-! ## Positions of `fusedOffsetPairs` and the plan's axes -/

section Axes

lemma fop_mem_iff : ∀ (A : List FusedAxis) (w : ℕ × ℕ),
    w ∈ fusedOffsetPairs A ↔ ∃ cs, Valid A cs ∧ offs A cs = w
  | [], w => by
    simp only [fusedOffsetPairs, List.mem_singleton]
    constructor
    · rintro rfl; exact ⟨[], trivial, rfl⟩
    · rintro ⟨cs, hv, rfl⟩
      cases cs with
      | nil => rfl
      | cons _ _ => exact hv.elim
  | a :: A, w => by
    simp only [fusedOffsetPairs, List.mem_flatMap, List.mem_map, List.mem_range]
    constructor
    · rintro ⟨p, hp, c, hc, rfl⟩
      obtain ⟨cs, hv, rfl⟩ := (fop_mem_iff A p).1 hp
      exact ⟨c :: cs, ⟨hc, hv⟩, rfl⟩
    · rintro ⟨cs, hv, rfl⟩
      cases cs with
      | nil => exact hv.elim
      | cons c cs => exact ⟨offs A cs, (fop_mem_iff A _).2 ⟨cs, hv.2, rfl⟩, c, hv.1, rfl⟩

/-- The plan axes at positions `k ..< k + n`. -/
def axesOf (E S D : List ℕ) (k n : ℕ) : List FusedAxis :=
  (List.range' k n).map fun p => ⟨E[p]!, S[p]!, D[p]!⟩

lemma axesOf_succ (E S D : List ℕ) (k n : ℕ) :
    axesOf E S D k (n + 1) = ⟨E[k]!, S[k]!, D[k]!⟩ :: axesOf E S D (k + 1) n := by
  simp [axesOf, List.range'_succ]

lemma odoAxes_eq_axesOf (E S D : List ℕ) (skip k n : ℕ) (h : skip < k) :
    odoAxes E S D skip k n = axesOf E S D k n := by
  simp only [odoAxes, axesOf]
  refine List.map_congr_left fun p hp => ?_
  have := (List.mem_range'_1.mp hp).1
  rw [if_neg (by omega)]

lemma offs_odo (E S D : List ℕ) (skip : ℕ) : ∀ (k n : ℕ) (cs : List ℕ),
    offs (odoAxes E S D skip k n) cs = offs (axesOf E S D k n) cs
  | _, 0, _ => by simp [odoAxes, axesOf, offs]
  | k, n + 1, [] => by simp [odoAxes_succ, axesOf_succ, offs]
  | k, n + 1, c :: cs => by
    rw [odoAxes_succ, axesOf_succ]
    simp only [offs, offs_odo E S D skip (k + 1) n cs]

lemma valid_odo_skip (E S D : List ℕ) (skip : ℕ) : ∀ (k n : ℕ) (cs : List ℕ),
    k ≤ skip → skip < k + n → Valid (odoAxes E S D skip k n) cs → cs[skip - k]! = 0
  | _, 0, _, _, h, _ => by omega
  | k, n + 1, [], _, _, hv => by rw [odoAxes_succ] at hv; exact hv.elim
  | k, n + 1, c :: cs, h1, h2, hv => by
    rw [odoAxes_succ] at hv
    by_cases hk : k = skip
    · subst hk
      have := hv.1
      simp at this ⊢; omega
    · rw [show skip - k = (skip - (k + 1)) + 1 by omega]
      simpa using valid_odo_skip E S D skip (k + 1) n cs (by omega) (by omega) hv.2

lemma valid_axes_set (E S D : List ℕ) (skip x : ℕ) : ∀ (k n : ℕ) (cs : List ℕ),
    k ≤ skip → skip < k + n → x < E[skip]! → Valid (odoAxes E S D skip k n) cs →
    Valid (axesOf E S D k n) (cs.set (skip - k) x)
  | _, 0, _, _, h, _, _ => by omega
  | k, n + 1, [], _, _, _, hv => by rw [odoAxes_succ] at hv; exact hv.elim
  | k, n + 1, c :: cs, h1, h2, hx, hv => by
    rw [odoAxes_succ] at hv
    rw [axesOf_succ]
    by_cases hk : k = skip
    · subst hk
      simp only [Nat.sub_self, List.set_cons_zero]
      refine ⟨hx, ?_⟩
      rw [← odoAxes_eq_axesOf E S D k (k + 1) n (by omega)]
      exact hv.2
    · rw [show skip - k = (skip - (k + 1)) + 1 by omega, List.set_cons_succ]
      simp only [hk, if_false] at hv
      exact ⟨hv.1, valid_axes_set E S D skip x (k + 1) n cs (by omega) (by omega) hx hv.2⟩

lemma valid_odo_set (E S D : List ℕ) (skip : ℕ) : ∀ (k n : ℕ) (cs : List ℕ),
    k ≤ skip → skip < k + n → Valid (axesOf E S D k n) cs →
    Valid (odoAxes E S D skip k n) (cs.set (skip - k) 0)
  | _, 0, _, _, h, _ => by omega
  | k, n + 1, [], _, _, hv => by rw [axesOf_succ] at hv; exact hv.elim
  | k, n + 1, c :: cs, h1, h2, hv => by
    rw [axesOf_succ] at hv
    rw [odoAxes_succ]
    by_cases hk : k = skip
    · subst hk
      simp only [Nat.sub_self, List.set_cons_zero, if_true]
      refine ⟨Nat.one_pos, ?_⟩
      rw [odoAxes_eq_axesOf E S D k (k + 1) n (by omega)]
      exact hv.2
    · rw [show skip - k = (skip - (k + 1)) + 1 by omega, List.set_cons_succ]
      simp only [hk, if_false]
      exact ⟨hv.1, valid_odo_set E S D skip (k + 1) n cs (by omega) (by omega) hv.2⟩

lemma offs_axes_set (E S D : List ℕ) (skip x : ℕ) : ∀ (k n : ℕ) (cs : List ℕ),
    k ≤ skip → skip < k + n → cs.length = n → cs[skip - k]! = 0 →
    offs (axesOf E S D k n) (cs.set (skip - k) x) =
      ((offs (axesOf E S D k n) cs).1 + x * S[skip]!, (offs (axesOf E S D k n) cs).2 + x * D[skip]!)
  | _, 0, _, _, h, _, _ => by omega
  | k, n + 1, [], _, _, h, _ => by simp at h
  | k, n + 1, c :: cs, h1, h2, hl, h0 => by
    rw [axesOf_succ]
    by_cases hk : k = skip
    · subst hk
      simp only [Nat.sub_self, List.set_cons_zero, offs] at h0 ⊢
      simp at h0; subst h0
      simp only [Prod.mk.injEq]; constructor <;> ring
    · rw [show skip - k = (skip - (k + 1)) + 1 by omega, List.set_cons_succ]
      rw [show skip - k = (skip - (k + 1)) + 1 by omega] at h0
      simp only [offs]
      rw [offs_axes_set E S D skip x (k + 1) n cs (by omega) (by omega) (by simpa using hl)
        (by simpa using h0)]
      simp only [Prod.mk.injEq]; constructor <;> ring

lemma valid_axes_get (E S D : List ℕ) : ∀ (k n : ℕ) (cs : List ℕ) (j : ℕ),
    Valid (axesOf E S D k n) cs → j < n → cs[j]! < E[k + j]!
  | _, 0, _, _, _, h => by omega
  | k, n + 1, [], _, hv, _ => by rw [axesOf_succ] at hv; exact hv.elim
  | k, n + 1, c :: cs, j, hv, hj => by
    rw [axesOf_succ] at hv
    cases j with
    | zero => simpa using hv.1
    | succ j =>
      have := valid_axes_get E S D (k + 1) n cs j hv.2 (by omega)
      simpa [show k + (j + 1) = k + 1 + j by omega] using this

/-- Shifting offset pairs by a block offset. -/
def shiftPairs (base : ℕ) (ws : List (ℕ × ℕ)) : List (ℕ × ℕ) := ws.map fun w => (base + w.1, base + w.2)

lemma fop_ext_one (s d : ℕ) (R : List FusedAxis) :
    fusedOffsetPairs (⟨1, s, d⟩ :: R) = fusedOffsetPairs R := by
  simp [fusedOffsetPairs]

/-- With a contiguous leading axis, the runs of `copy_runs` are `fusedOffsetPairs` in order. -/
lemma runs_trace_eq (E S D : List ℕ) (rank base : ℕ) (h2 : 2 ≤ rank) (hs0 : S[0]! = 1)
    (hd0 : D[0]! = 1) :
    (fusedOffsetPairs (odoAxes E S D 1 1 (rank - 1))).flatMap
        (fun p => runsAt E[0]! E[1]! S[1]! D[1]! (base + p.1) (base + p.2)) =
      shiftPairs base (fusedOffsetPairs (axesOf E S D 0 rank)) := by
  obtain ⟨n, rfl⟩ : ∃ n, rank = n + 2 := ⟨rank - 2, by omega⟩
  rw [show n + 2 - 1 = n + 1 by omega, odoAxes_succ, if_pos rfl, odoAxes_eq_axesOf _ _ _ _ _ _ (by omega),
    fop_ext_one, axesOf_succ, axesOf_succ]
  simp only [fusedOffsetPairs, shiftPairs, hs0, hd0, Nat.mul_one, List.flatMap_assoc, List.map_flatMap,
    List.flatMap_map, List.map_map]
  congr 1
  funext p
  simp only [runsAt, runWrites, Function.comp_def, List.flatMap_map, List.map_map]
  congr 1; funext c; congr 1; funext k
  ext <;> simp only <;> ring

/-- Each tile write of `copy_tiles` is a position of `fusedOffsetPairs`, and each position is
written by some tile. -/
lemma tiles_trace_mem (E S D : List ℕ) (rank unit base : ℕ) (hu1 : 1 ≤ unit) (hu : unit < rank)
    (hsu : S[unit]! = 1) (hd0 : D[0]! = 1) (w : ℕ × ℕ) :
    w ∈ (fusedOffsetPairs (odoAxes E S D unit 1 (rank - 1))).flatMap
        (fun p => tilesAt S[0]! D[unit]! E[unit]! E[0]! (base + p.1) (base + p.2)) ↔
      w ∈ shiftPairs base (fusedOffsetPairs (axesOf E S D 0 rank)) := by
  obtain ⟨n, rfl⟩ : ∃ n, rank = n + 1 := ⟨rank - 1, by omega⟩
  rw [show n + 1 - 1 = n by omega, axesOf_succ, Nat.zero_add]
  simp only [List.mem_flatMap, tilesAt, tileWrites, List.mem_map, shiftPairs, Prod.exists]
  constructor
  · rintro ⟨ps, pd, hp, r, c, hrc, rfl⟩
    rw [obliviousVisit_mem_iff] at hrc
    obtain ⟨-, hr, -, hc⟩ := hrc
    obtain ⟨cs, hv, hcs⟩ := (fop_mem_iff _ _).1 hp
    have h0 := valid_odo_skip E S D unit 1 n cs (by omega) (by omega) hv
    have hset := offs_axes_set E S D unit r 1 n cs (by omega) (by omega)
      (by rw [valid_length _ _ hv]; simp [odoAxes]) h0
    rw [← offs_odo E S D unit 1 n cs, hcs] at hset
    refine ⟨(offs (axesOf E S D 1 n) (cs.set (unit - 1) r)).1 + c * S[0]!,
      (offs (axesOf E S D 1 n) (cs.set (unit - 1) r)).2 + c * D[0]!,
      (fop_mem_iff _ _).2 ⟨c :: cs.set (unit - 1) r, ?_, rfl⟩, ?_⟩
    · exact ⟨by simpa using hc, valid_axes_set E S D unit r 1 n cs (by omega) (by omega)
        (by simpa using hr) hv⟩
    · simp only [hset, strided2dOffsets, hsu, hd0, Nat.mul_one, Prod.mk.injEq]
      constructor <;> ring
  · rintro ⟨ws, wd, hw, rfl⟩
    obtain ⟨cs', hv', hcs'⟩ := (fop_mem_iff _ _).1 hw
    cases cs' with
    | nil => exact hv'.elim
    | cons c cs1 =>
      obtain ⟨hc, hv1⟩ := hv'
      have hlen1 : cs1.length = n := by rw [valid_length _ _ hv1]; simp [axesOf]
      have hr_lt : cs1[unit - 1]! < E[unit]! := by
        have := valid_axes_get E S D 1 n cs1 (unit - 1) hv1 (by omega)
        rwa [show 1 + (unit - 1) = unit by omega] at this
      have hvA := valid_odo_set E S D unit 1 n cs1 (by omega) (by omega) hv1
      have h0 : (cs1.set (unit - 1) 0)[unit - 1]! = 0 := by
        rw [getElem!_set_eq _ _ _ _ (by omega), if_pos rfl]
      have hset := offs_axes_set E S D unit (cs1[unit - 1]!) 1 n (cs1.set (unit - 1) 0) (by omega)
        (by omega) (by simp [hlen1]) h0
      have hself : cs1.set (unit - 1) cs1[unit - 1]! = cs1 := by
        rw [getElem!_pos cs1 (unit - 1) (by omega)]; exact List.set_getElem_self _
      rw [List.set_set, hself] at hset
      rw [← offs_odo E S D unit 1 n (cs1.set (unit - 1) 0)] at hset
      refine ⟨(offs (odoAxes E S D unit 1 n) (cs1.set (unit - 1) 0)).1,
        (offs (odoAxes E S D unit 1 n) (cs1.set (unit - 1) 0)).2,
        (fop_mem_iff _ _).2 ⟨_, hvA, rfl⟩, cs1[unit - 1]!, c, ?_, ?_⟩
      · rw [obliviousVisit_mem_iff]; exact ⟨Nat.zero_le _, by simpa using hr_lt, Nat.zero_le _, by simpa using hc⟩
      · simp only [offs, Prod.mk.injEq] at hcs'
        obtain ⟨rfl, rfl⟩ := hcs'
        simp only [hset, strided2dOffsets, hsu, hd0, Nat.mul_one, Prod.mk.injEq]
        constructor <;> ring

end Axes

/-! ## The fused axes of two layouts of one box -/

section Plan

open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal

variable {N : ℕ}

/-- The source offset that `fusedOffsetPairs (fuseAxes Ls Ld)` pairs with destination offset
`d` of one block. -/
def srcOf (Ls Ld : Layout N) (d : ℕ) : ℕ := ((fusedOffsetPairs (fuseAxes Ls Ld))[d]!).1

lemma length_fop_fuse (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hpos : 0 < Ls.localLen) :
    (fusedOffsetPairs (fuseAxes Ls Ld)).length = Ls.localLen := by
  rw [length_fusedOffsetPairs, total, fuseAxes_prod Ls Ld hbox hpos]

lemma fop_fuse_at (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hpos : 0 < Ls.localLen) (k : ℕ)
    (hk : k < Ls.localLen) :
    ∃ g, Ls.inBox g ∧ Ld.off g = k ∧
      (fusedOffsetPairs (fuseAxes Ls Ld))[k]? = some (Ls.off g, k) := by
  have hextD : ∀ a, 0 < Ld.ext a := fun a => hbox.ext_eq a ▸ Layout.ext_pos Ls hpos a
  obtain ⟨g, hgD, hoff⟩ := Layout.off_exists Ld hextD k (by rw [← hbox.localLen_eq]; exact hk)
  have hg : Ls.inBox g := (hbox.inBox_iff g).mpr hgD
  obtain ⟨hlt, hget⟩ := fuseAxes_offsetPairs_getElem Ls Ld hbox g hg
  refine ⟨g, hg, hoff, ?_⟩
  rw [← hoff, List.getElem?_eq_getElem hlt, hget]

/-- Every pair of the fused enumeration lies inside one block, and its source offset is
`srcOf` of its destination offset. -/
lemma fop_fuse_mem (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hpos : 0 < Ls.localLen)
    (w : ℕ × ℕ) (hw : w ∈ fusedOffsetPairs (fuseAxes Ls Ld)) :
    w.2 < Ls.localLen ∧ w.1 < Ls.localLen ∧ srcOf Ls Ld w.2 = w.1 := by
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hw
  have hk' : k < Ls.localLen := by rwa [length_fop_fuse Ls Ld hbox hpos] at hk
  obtain ⟨g, hg, -, hget⟩ := fop_fuse_at Ls Ld hbox hpos k hk'
  rw [List.getElem?_eq_getElem hk] at hget
  have hw' := Option.some.inj hget
  rw [hw']
  refine ⟨hk', Layout.off_lt_localLen Ls g hg, ?_⟩
  show ((fusedOffsetPairs (fuseAxes Ls Ld))[k]!).1 = Ls.off g
  rw [getElem!_pos (fusedOffsetPairs (fuseAxes Ls Ld)) k hk, hw']

lemma fop_fuse_cover (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hpos : 0 < Ls.localLen) (k : ℕ)
    (hk : k < Ls.localLen) : (srcOf Ls Ld k, k) ∈ fusedOffsetPairs (fuseAxes Ls Ld) := by
  obtain ⟨g, -, -, hget⟩ := fop_fuse_at Ls Ld hbox hpos k hk
  have hmem := List.mem_of_getElem? hget
  have := (fop_fuse_mem Ls Ld hbox hpos _ hmem).2.2
  simp only at this
  rwa [this]

lemma srcOf_off (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (g : Fin N → ℕ) (hg : Ls.inBox g) :
    srcOf Ls Ld (Ld.off g) = Ls.off g := by
  obtain ⟨hlt, hget⟩ := fuseAxes_offsetPairs_getElem Ls Ld hbox g hg
  rw [srcOf, getElem!_pos (fusedOffsetPairs (fuseAxes Ls Ld)) _ hlt, hget]

lemma fuseAxes_length_le (Ls Ld : Layout N) : (fuseAxes Ls Ld).length ≤ N := by
  have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).length ≤ acc.length + xs.length := by
    intro xs
    induction xs with
    | nil => intro acc; simp
    | cons t xs ih =>
      intro acc
      have h1 := ih (fuseStep acc t.1 t.2.1 t.2.2)
      have h2 := fuseStep_length_le acc t.1 t.2.1 t.2.2
      simp only [List.foldl_cons, List.length_cons]; omega
  simpa [fuseAxes, rawAxisTriples] using go (rawAxisTriples Ls Ld) []

/-- The writes of `fused_copy` for the fused plan of `Ls` and `Ld`: each lands in the written
range and reads the source slot that `srcOf` pairs with it, and every slot of the range is
written. -/
lemma copyWrites_spec (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hpos : 0 < Ls.localLen)
    (E S D : List ℕ) (rank unit extra : ℕ)
    (hF : axesOf E S D 0 rank = fuseAxes Ls Ld) (hd0 : 0 < rank → D[0]! = 1)
    (hunit : 2 ≤ rank → S[0]! ≠ 1 → 1 ≤ unit ∧ unit < rank ∧ S[unit]! = 1)
    (hdiag : rank ≤ 1 → ∀ w ∈ fusedOffsetPairs (fuseAxes Ls Ld), w.1 = w.2) :
    (∀ w ∈ copyWrites E S D Ls.localLen rank unit (Ls.localLen * extra),
      w.2 < Ls.localLen * extra ∧
        w.1 = w.2 / Ls.localLen * Ls.localLen + srcOf Ls Ld (w.2 % Ls.localLen)) ∧
    ∀ x < Ls.localLen * extra, x ∈ (copyWrites E S D Ls.localLen rank unit
      (Ls.localLen * extra)).map Prod.snd := by
  set L := Ls.localLen with hL
  have hblock : ∀ b < extra, ∀ d < L, (b * L + d) / L = b ∧ (b * L + d) % L = d := fun b _ d hd => by
    refine ⟨?_, ?_⟩
    · rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hd, Nat.add_zero]
    · rw [Nat.mul_comm, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hd]
  have hbl : ∀ b < extra, ∀ d < L, b * L + d < L * extra := fun b hb d hd => by
    have := Nat.mul_le_mul_right L (Nat.succ_le_of_lt hb)
    rw [Nat.succ_mul, Nat.mul_comm L extra] at *; omega
  by_cases hz : L * extra = 0 ∨ L = 0
  · simp only [copyWrites, if_pos hz, List.not_mem_nil, false_imp_iff, implies_true, true_and,
      List.map_nil]
    intro x hx; omega
  have hext : 0 < extra := by
    rcases Nat.eq_zero_or_pos extra with h | h
    · simp [h] at hz
    · exact h
  by_cases hr1 : rank ≤ 1
  · simp only [copyWrites, if_neg hz, if_pos hr1, runWrites, List.mem_map, List.mem_range,
      List.map_map]
    refine ⟨?_, fun x hx => ⟨x, hx, by simp⟩⟩
    rintro w ⟨k, hk, rfl⟩
    refine ⟨by simpa using hk, ?_⟩
    simp only [Nat.zero_add]
    have hd : k % L < L := Nat.mod_lt _ hpos
    have hmem := fop_fuse_cover Ls Ld hbox hpos (k % L) hd
    have := hdiag hr1 _ hmem
    simp only at this
    rw [this, Nat.div_add_mod']
  have h2 : 2 ≤ rank := by omega
  have hblockMem : ∀ b, ∀ w, w ∈ blockWrites E S D rank unit (b * L) ↔
      w ∈ shiftPairs (b * L) (fusedOffsetPairs (fuseAxes Ls Ld)) := by
    intro b w
    simp only [blockWrites]
    split_ifs with hs0
    · rw [runs_trace_eq E S D rank (b * L) h2 hs0 (hd0 (by omega)), hF]
    · obtain ⟨hu1, hu, hsu⟩ := hunit h2 hs0
      rw [tiles_trace_mem E S D rank unit (b * L) hu1 hu hsu (hd0 (by omega)), hF]
  simp only [copyWrites, if_neg hz, if_neg hr1, List.mem_flatMap, List.mem_range, List.mem_map]
  have hdiv : L * extra / L = extra := by rw [Nat.mul_comm, Nat.mul_div_cancel _ hpos]
  rw [hdiv]
  refine ⟨?_, fun x hx => ?_⟩
  · rintro w ⟨b, hb, hw⟩
    rw [hblockMem] at hw
    simp only [shiftPairs, List.mem_map] at hw
    obtain ⟨v, hv, rfl⟩ := hw
    obtain ⟨hv2, hv1, hsrc⟩ := fop_fuse_mem Ls Ld hbox hpos v hv
    obtain ⟨hq, hr⟩ := hblock b hb v.2 hv2
    exact ⟨hbl b hb v.2 hv2, by simp only [hq, hr, hsrc]⟩
  · have hb : x / L < extra := by
      rw [Nat.div_lt_iff_lt_mul hpos]; rw [Nat.mul_comm] at hx; exact hx
    have hd : x % L < L := Nat.mod_lt _ hpos
    refine ⟨(x / L * L + srcOf Ls Ld (x % L), x), ⟨x / L, hb, ?_⟩, rfl⟩
    rw [hblockMem]
    simp only [shiftPairs, List.mem_map]
    refine ⟨(srcOf Ls Ld (x % L), x % L), fop_fuse_cover Ls Ld hbox hpos _ hd, ?_⟩
    simp only [Prod.mk.injEq, true_and]
    exact Nat.div_add_mod' x L

end Plan

/-! ## `fused_copy` on a plan from `build_fused_transpose_plan` -/

section Copy

open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal

variable {T : Type} {inst : core.clone.Clone T} {N : ℕ}

/-- The fused plan that `LocalTransposePlan::new` stores for two layouts of one box
(`FusedPlan` keeps `[usize; N]` arrays and the summary of `build_fused_transpose_plan`): on a
nonempty box its first `rank` axes are `fuseAxes Ls Ld`, `dst_strides[0] = 1` and the source has
a unit-stride axis. `FusedPlan.build_fused_transpose_plan_new_final` establishes it. -/
def FusedPlanOf (Ls Ld : Layout N) (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize) :
    Prop :=
  ext'.length = N ∧ ss'.length = N ∧ ds'.length = N ∧
  (0 < Ls.localLen →
    summary.rank.val = (fuseAxes Ls Ld).length ∧
    (∀ k < (fuseAxes Ls Ld).length,
      (vals ext')[k]! = (fuseAxes Ls Ld)[k]!.ext ∧
      (vals ss')[k]! = (fuseAxes Ls Ld)[k]!.srcStride ∧
      (vals ds')[k]! = (fuseAxes Ls Ld)[k]!.dstStride) ∧
    (0 < summary.rank.val →
      (vals ds')[0]! = 1 ∧
      ∃ u : Std.Usize, summary.src_unit_axis = some u ∧ u.val < summary.rank.val ∧
        (vals ss')[u.val]! = 1))

/-- `LocalTransposePlan::new` stores a `FusedPlanOf` plan. -/
theorem fusedPlanOf_new (local_len : Std.Usize)
    (logical_shape src_mem_shape src_perm dst_mem_shape dst_perm
      src_logical_strides dst_logical_strides extents src_strides dst_strides : Slice Std.Usize)
    (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max)
    (hlen : local_len.val = Ls.localLen)
    (hshape : vals logical_shape = List.ofFn Ls.ext)
    (hsm : vals src_mem_shape = List.ofFn Ls.memExt)
    (hsp : vals src_perm = Transpose.Shared.permVals Ls.perm)
    (hdm : vals dst_mem_shape = List.ofFn Ld.memExt)
    (hdp : vals dst_perm = Transpose.Shared.permVals Ld.perm)
    (hsls : src_logical_strides.length = N) (hdls : dst_logical_strides.length = N)
    (hext : extents.length = N) (hss : src_strides.length = N) (hds : dst_strides.length = N)
    (summary : FusedPlanSummary) (sls' dls' ext' ss' ds' : Slice Std.Usize)
    (hrun : build_fused_transpose_plan local_len logical_shape src_mem_shape src_perm
      dst_mem_shape dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides =
        ok (.Ok summary, sls', dls', ext', ss', ds')) :
    FusedPlanOf Ls Ld summary ext' ss' ds' := by
  obtain ⟨res, a1, a2, a3, a4, a5, htot, -, -, hl3, hl4, hl5, -⟩ :=
    FusedPlan.build_fused_transpose_plan_total local_len logical_shape src_mem_shape src_perm
      dst_mem_shape dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides
  rw [hrun] at htot
  simp only [Result.ok.injEq, Prod.mk.injEq] at htot
  obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := htot
  refine ⟨by rw [hl3, hext], by rw [hl4, hss], by rw [hl5, hds], fun hpos => ?_⟩
  obtain ⟨summary', sls'', dls'', ext'', ss'', ds'', hrun', hrank, -, hent, hpos0, -⟩ :=
    FusedPlan.build_fused_transpose_plan_refines_spec local_len logical_shape src_mem_shape src_perm
      dst_mem_shape dst_perm src_logical_strides dst_logical_strides extents src_strides dst_strides
      Ls Ld hbox hpos hmax hlen hshape hsm hsp hdm hdp hsls hdls hext hss hds
  rw [hrun] at hrun'
  simp only [Result.ok.injEq, Prod.mk.injEq, core.result.Result.Ok.injEq] at hrun'
  obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := hrun'
  exact ⟨hrank, hent, hpos0⟩

lemma ext_mul_le_prod (F : List FusedAxis) (hF : ∀ a ∈ F, 1 < a.ext) (u : ℕ) (hu1 : 1 ≤ u)
    (hu : u < F.length) : F[u]!.ext * F[0]!.ext ≤ (F.map (·.ext)).prod := by
  cases F with
  | nil => simp at hu
  | cons a F =>
    simp only [List.map_cons, List.prod_cons]
    rw [getElem!_pos (a :: F) 0 (by simp), getElem!_pos (a :: F) u hu]
    simp only [List.getElem_cons_zero]
    obtain ⟨v, rfl⟩ : ∃ v, u = v + 1 := ⟨u - 1, by omega⟩
    simp only [List.getElem_cons_succ]
    have hv : v < F.length := by simp at hu; omega
    have hmem : (F[v]'hv).ext ∈ F.map (·.ext) := List.mem_map.mpr ⟨_, List.getElem_mem hv, rfl⟩
    have := Nat.le_of_dvd (List.prod_pos fun x hx => by
      obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hx
      have := hF b (List.mem_cons_of_mem _ hb); omega) (List.dvd_prod hmem)
    rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ this

lemma writeAll_getElem?_opt (f : ℕ → Option T) (src dst : List T) (ws : List (ℕ × ℕ))
    (h : ∀ w ∈ ws, src[w.1]? = f w.2 ∧ w.1 < src.length) (x : ℕ) :
    (writeAll src dst ws)[x]? =
      if x ∈ ws.map Prod.snd ∧ x < dst.length then f x else dst[x]? := by
  induction ws generalizing dst with
  | nil => simp
  | cons w ws ih =>
    rw [writeAll_cons, ih _ fun v hv => h v (List.mem_cons_of_mem _ hv), length_writeOne]
    obtain ⟨hw, hwl⟩ := h w List.mem_cons_self
    rw [writeOne_of_lt _ _ _ _ hwl]
    rw [List.getElem?_eq_getElem hwl] at hw
    simp only [List.map_cons, List.mem_cons, List.getElem?_set, List.length_set]
    by_cases hx : x ∈ ws.map Prod.snd <;> by_cases hd : x = w.2 <;> by_cases hl : x < dst.length <;>
      simp_all [eq_comm]

/-- **`fused_copy` refines the local transpose.** With the plan that `build_fused_transpose_plan`
computes for two layouts of one box, `fused_copy` returns, at every slot `x` of the written
range `localLen * extra`, the source slot `x / localLen * localLen + srcOf (x % localLen)` of
the same block, and leaves every other slot untouched. -/
theorem fused_copy_refines (hclone : CloneFromValid inst) (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hmax : Ls.localLen ≤ Usize.max) (local_len : Std.Usize) (hlen : local_len.val = Ls.localLen)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (counter : Slice Std.Usize) (hcounter : counter.length = N)
    (hcz : ∀ p < counter.length, (vals counter)[p]! = 0) (src dst : Slice T) (extra : ℕ)
    (required : Std.Usize) (hreq : required.val = Ls.localLen * extra)
    (hsrc : required.val ≤ src.length) (hdst : required.val ≤ dst.length) :
    ∃ counter' dst', fused_copy inst local_len summary.rank ext' ss' ds' summary.src_unit_axis
        counter src dst required = ok (counter', dst') ∧
      dst'.length = dst.length ∧
      dst'.val = writeAll src.val dst.val (copyWrites (vals ext') (vals ss') (vals ds') Ls.localLen
        summary.rank.val (summary.src_unit_axis.getD 0#usize).val required.val) ∧
      ∀ x, dst'.val[x]? = if x < required.val then
        src.val[x / Ls.localLen * Ls.localLen + srcOf Ls Ld (x % Ls.localLen)]? else dst.val[x]? := by
  rcases Nat.eq_zero_or_pos Ls.localLen with h0 | hpos
  · have hr0 : required = 0#usize := by rw [usize_eq_iff]; simp [hreq, h0]
    refine ⟨counter, dst, ?_, rfl, by simp [copyWrites, hreq, h0], fun x => by simp [hreq, h0]⟩
    unfold fused_copy
    rw [if_pos (by simp [hr0])]
  have hnot0 : 0 < local_len.val := by omega
  obtain ⟨hl3, hl4, hl5, hfacts⟩ := hplan
  obtain ⟨hrank, hent, hpos0⟩ := hfacts hpos
  set F := fuseAxes Ls Ld with hFdef
  set r := summary.rank.val with hr
  set E := vals ext' with hE
  set S := vals ss' with hS
  set D := vals ds' with hD
  have hrN : r ≤ N := by rw [hrank]; exact fuseAxes_length_le Ls Ld
  have hFext := fuseAxes_ext_gt_one Ls Ld
  have hF : axesOf E S D 0 r = F := by
    apply List.ext_getElem (by simp [axesOf, hrank])
    intro k h1 h2
    obtain ⟨he, hs, hd⟩ := hent k h2
    simp only [axesOf, List.getElem_map, List.getElem_range', Nat.zero_add, Nat.one_mul]
    rw [he, hs, hd, ← getElem!_pos F k h2]
  have hEk : ∀ p < r, E[p]! = F[p]!.ext := fun p hp => (hent p (by omega)).1
  obtain ⟨unit, hsomeU⟩ : ∃ unit : Std.Usize, 0 < r →
      summary.src_unit_axis = some unit ∧ unit.val < r ∧ S[unit.val]! = 1 := by
    rcases Nat.eq_zero_or_pos r with hr0 | hr0
    · exact ⟨0#usize, fun h => absurd h (by omega)⟩
    · obtain ⟨-, u, hu, hul, hus⟩ := hpos0 hr0
      exact ⟨u, fun _ => ⟨hu, hul, hus⟩⟩
  have hd0 : 0 < r → D[0]! = 1 := fun h => (hpos0 h).1
  have hunitC : 2 ≤ r → S[0]! ≠ 1 → 1 ≤ unit.val ∧ unit.val < r ∧ S[unit.val]! = 1 := by
    intro h2 hs0
    obtain ⟨-, hul, hus⟩ := hsomeU (by omega)
    refine ⟨?_, hul, hus⟩
    by_contra h; rw [show unit.val = 0 by omega] at hus; exact hs0 hus
  have hdiag : r ≤ 1 → ∀ w ∈ fusedOffsetPairs F, w.1 = w.2 := by
    intro hr1 w hw
    rcases Nat.eq_zero_or_pos r with hr0 | hr0
    · have : F = [] := List.eq_nil_of_length_eq_zero (by omega)
      rw [this] at hw; simp [fusedOffsetPairs] at hw; rw [hw]
    · obtain ⟨-, hul, hus⟩ := hsomeU hr0
      have hu0 : unit.val = 0 := by omega
      rw [hu0] at hus
      obtain ⟨a, ha⟩ := List.length_eq_one_iff.mp (show F.length = 1 by omega)
      obtain ⟨-, hs0', hd0'⟩ := hent 0 (by rw [ha]; simp)
      rw [ha] at hs0' hd0'
      simp only [List.getElem!_cons_zero] at hs0' hd0'
      rw [ha] at hw
      simp only [fusedOffsetPairs, List.flatMap_cons, List.flatMap_nil, List.append_nil,
        List.mem_map, List.mem_range] at hw
      obtain ⟨c, -, rfl⟩ := hw
      rw [← hs0', ← hd0', hus, hd0 hr0]
  have hFmem : ∀ p < r, F[p]! ∈ F := fun p hp => by
    rw [getElem!_pos F p (by omega)]; exact List.getElem_mem _
  have hextp : ∀ p < r, 1 ≤ E[p]! := fun p hp => by
    rw [hEk p hp]; have := hFext _ (hFmem p hp); omega
  have hLmax : Ls.localLen ≤ Usize.max := hmax
  have hunitF : 2 ≤ r → S[0]! ≠ 1 →
      1 ≤ unit.val ∧ unit.val < r ∧ E[unit.val]! * E[0]! ≤ Usize.max := by
    intro h2 hs0
    obtain ⟨hu1, hul, -⟩ := hunitC h2 hs0
    refine ⟨hu1, hul, ?_⟩
    rw [hEk _ hul, hEk 0 (by omega)]
    have := ext_mul_le_prod F hFext unit.val hu1 (by omega)
    rw [fuseAxes_prod Ls Ld hbox hpos] at this
    omega
  have hreqL : required.val / Ls.localLen = extra := by rw [hreq, Nat.mul_comm, Nat.mul_div_cancel _ hpos]
  have hblockLt : ∀ b < extra, ∀ v < Ls.localLen, b * Ls.localLen + v < Ls.localLen * extra := fun b hb v hv => by
    have := Nat.mul_le_mul_right Ls.localLen (Nat.succ_le_of_lt hb)
    rw [Nat.succ_mul, Nat.mul_comm Ls.localLen extra] at *; omega
  have hsrcL : Ls.localLen * extra ≤ src.val.length := hreq ▸ hsrc
  have hdstL : Ls.localLen * extra ≤ dst.val.length := hreq ▸ hdst
  have hblocks : 2 ≤ r → ∀ b < required.val / local_len.val,
      BlockBounds E S D r unit.val (b * local_len.val) src.length dst.length := by
    intro h2 b hb
    rw [hlen, hreqL] at hb
    rw [hlen]
    refine ⟨fun hs0 p hp c hc k hk => ?_, fun hs0 p hp rr hrr c hc => ?_⟩
    · have hm : (b * Ls.localLen + p.1 + c * S[1]! + k, b * Ls.localLen + p.2 + c * D[1]! + k) ∈
          (fusedOffsetPairs (odoAxes E S D 1 1 (r - 1))).flatMap
            (fun p => runsAt E[0]! E[1]! S[1]! D[1]! (b * Ls.localLen + p.1) (b * Ls.localLen + p.2)) := by
        simp only [List.mem_flatMap, runsAt, runWrites, List.mem_map, List.mem_range]
        exact ⟨p, hp, c, hc, k, hk, by simp only [Prod.mk.injEq]; try (constructor <;> ring)⟩
      rw [runs_trace_eq E S D r (b * Ls.localLen) h2 hs0 (hd0 (by omega)), hF] at hm
      simp only [shiftPairs, List.mem_map, Prod.mk.injEq] at hm
      obtain ⟨v, hv, h1, h2'⟩ := hm
      obtain ⟨hv2, hv1, -⟩ := fop_fuse_mem Ls Ld hbox hpos v hv
      have := hblockLt b hb v.1 hv1
      have := hblockLt b hb v.2 hv2
      omega
    · obtain ⟨hu1, hul, hsu⟩ := hunitC h2 hs0
      have hm : strided2dOffsets (b * Ls.localLen + p.1) (b * Ls.localLen + p.2) S[0]! D[unit.val]! rr c ∈
          (fusedOffsetPairs (odoAxes E S D unit.val 1 (r - 1))).flatMap
            (fun p => tilesAt S[0]! D[unit.val]! E[unit.val]! E[0]! (b * Ls.localLen + p.1) (b * Ls.localLen + p.2)) := by
        simp only [List.mem_flatMap, tilesAt, tileWrites, List.mem_map]
        exact ⟨p, hp, (rr, c), (obliviousVisit_mem_iff _ _ _ _ _ _).2
          ⟨Nat.zero_le _, by simpa using hrr, Nat.zero_le _, by simpa using hc⟩, rfl⟩
      rw [tiles_trace_mem E S D r unit.val (b * Ls.localLen) hu1 hul hsu (hd0 (by omega)), hF] at hm
      simp only [shiftPairs, List.mem_map, strided2dOffsets, Prod.mk.injEq] at hm
      obtain ⟨v, hv, h1, h2'⟩ := hm
      obtain ⟨hv2, hv1, -⟩ := fop_fuse_mem Ls Ld hbox hpos v hv
      have := hblockLt b hb v.1 hv1
      have := hblockLt b hb v.2 hv2
      omega
  have hsome : 2 ≤ r → summary.src_unit_axis = some unit := fun h => (hsomeU (by omega)).1
  obtain ⟨⟨counter', dst'⟩, hcall, hdst', hdlen⟩ := wp_spec_to_exists
    (fused_copy_spec hclone local_len summary.rank unit summary.src_unit_axis hsome ext' ss' ds'
      counter src dst required (by rw [hl3]; omega) (by rw [hl4]; omega)
      (by rw [hl5]; omega) (by rw [hcounter]; omega) hcz hextp (fun h2 hs0 => hunitF h2 hs0)
      (fun _ => ⟨hsrc, hdst⟩) hblocks)
  have hunitGet : copyWrites E S D local_len.val r unit.val required.val =
      copyWrites E S D Ls.localLen r (summary.src_unit_axis.getD 0#usize).val required.val := by
    rw [hlen]
    by_cases h2 : 2 ≤ r
    · rw [hsome h2]; rfl
    · simp only [copyWrites]; split_ifs <;> first | rfl | omega
  refine ⟨counter', dst', hcall, hdlen, by rw [hdst', hunitGet], fun x => ?_⟩
  obtain ⟨hw, hcov⟩ := copyWrites_spec Ls Ld hbox hpos E S D r unit.val extra hF hd0
    (fun h2 hs0 => hunitC h2 hs0) hdiag
  rw [hdst', hlen, hreq]
  rw [writeAll_getElem?_opt (fun x => src.val[x / Ls.localLen * Ls.localLen + srcOf Ls Ld (x % Ls.localLen)]?) _ _ _ (fun w hwm => by
    obtain ⟨hw2, hw1⟩ := hw w hwm
    have hd : w.2 % Ls.localLen < Ls.localLen := Nat.mod_lt _ hpos
    have hsl := (fop_fuse_mem Ls Ld hbox hpos _ (fop_fuse_cover Ls Ld hbox hpos _ hd)).2.1
    have hb : w.2 / Ls.localLen < extra := by rw [Nat.div_lt_iff_lt_mul hpos]; rw [Nat.mul_comm] at hw2; exact hw2
    have := hblockLt _ hb _ hsl
    refine ⟨by rw [hw1], ?_⟩
    rw [hw1]; simp only at this ⊢; omega)]
  by_cases hx : x < Ls.localLen * extra
  · rw [if_pos ⟨hcov x hx, by omega⟩, if_pos hx]
  · rw [if_neg (fun h => hx (by
      obtain ⟨w, hwm, rfl⟩ := List.mem_map.mp h.1
      exact (hw w hwm).1)), if_neg hx]

/-! ## Coverage finals (#445, 6a) -/

/-- **`LocalTransposePlan::execute_views` / `execute_in_place` write `localTransposeAt`.**
For the plan that `build_fused_transpose_plan` computes in `LocalTransposePlan::new` and source
values `f` (`src[i] = f i` on the written range), `fused_copy` leaves `localTransposeAt` at every
slot of the written range `localLen * extra` and every other slot untouched. -/
theorem fused_copy_localTransposeAt_final (hclone : CloneFromValid inst) (Ls Ld : Layout N)
    (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max) (local_len : Std.Usize)
    (hlen : local_len.val = Ls.localLen)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (counter : Slice Std.Usize) (hcounter : counter.length = N)
    (hcz : ∀ p < counter.length, (vals counter)[p]! = 0) (src dst : Slice T) (extra : ℕ)
    (required : Std.Usize) (hreq : required.val = Ls.localLen * extra)
    (hsrc : required.val ≤ src.length) (hdst : required.val ≤ dst.length)
    (f : ℕ → T) (hf : ∀ i < required.val, src.val[i]? = some (f i)) :
    ∃ counter' dst', fused_copy inst local_len summary.rank ext' ss' ds' summary.src_unit_axis
        counter src dst required = ok (counter', dst') ∧
      dst'.length = dst.length ∧
      (∀ k (hk : k < Ld.localLen * extra),
        dst'.val[k]? = some (localTransposeAt Ls Ld hbox extra f ⟨k, hk⟩)) ∧
      ∀ x, Ld.localLen * extra ≤ x → dst'.val[x]? = dst.val[x]? := by
  obtain ⟨counter', dst', hcall, hdlen, -, hpt⟩ := fused_copy_refines hclone Ls Ld hbox hmax local_len
    hlen summary ext' ss' ds' hplan counter hcounter hcz src dst extra required hreq hsrc hdst
  have hLL := hbox.localLen_eq
  refine ⟨counter', dst', hcall, hdlen, fun k hk => ?_, fun x hx => ?_⟩
  · have hpos : 0 < Ls.localLen := by
      rw [hLL]; exact Nat.pos_of_ne_zero fun h => by simp [h] at hk
    have hd : k % Ls.localLen < Ls.localLen := Nat.mod_lt _ hpos
    have hextD : ∀ a, 0 < Ld.ext a := fun a => hbox.ext_eq a ▸ Layout.ext_pos Ls hpos a
    obtain ⟨g, hgD, hoff⟩ := Layout.off_exists Ld hextD (k % Ls.localLen) (by rw [← hLL]; exact hd)
    have hg : Ls.inBox g := (hbox.inBox_iff g).mpr hgD
    have he : k / Ls.localLen < extra := by
      rw [Nat.div_lt_iff_lt_mul hpos, Nat.mul_comm]; rw [← hLL] at hk; exact hk
    have hk' : k = k / Ls.localLen * Ld.localLen + Ld.off g := by
      rw [hoff, ← hLL, Nat.div_add_mod']
    have hval := localTranspose_value Ls Ld hbox extra f g (k / Ls.localLen) hg he (hk' ▸ hk)
    have hfi := hf (k / Ls.localLen * Ls.localLen + Ls.off g) (by
      rw [hreq]
      have := Layout.off_lt_localLen Ls g hg
      have := Nat.mul_le_mul_right Ls.localLen (Nat.succ_le_of_lt he)
      rw [Nat.succ_mul, Nat.mul_comm Ls.localLen extra] at *; omega)
    rw [hpt, if_pos (by rw [hreq, ← hLL] at *; omega), ← hoff, srcOf_off Ls Ld hbox g hg, hfi]
    congr 1
    rw [← hval]
    congr 1
    exact Fin.ext hk'.symm
  · rw [hpt, if_neg (by rw [hreq, hLL]; omega)]

/-- **`LocalTransposePlan::execute_views` places logical element `k` at `localIndex`.**
`fused_copy` copies the source slot `localIndex Ls Ls extra k` to the destination slot
`localIndex Ls Ld extra k` for every `k` of the written range, keeps the destination length and
leaves every slot past the written range untouched. -/
theorem fused_copy_localIndex_final (hclone : CloneFromValid inst) (Ls Ld : Layout N)
    (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max) (local_len : Std.Usize)
    (hlen : local_len.val = Ls.localLen)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (counter : Slice Std.Usize) (hcounter : counter.length = N)
    (hcz : ∀ p < counter.length, (vals counter)[p]! = 0) (src dst : Slice T) (extra : ℕ)
    (required : Std.Usize) (hreq : required.val = Ls.localLen * extra)
    (hsrc : required.val ≤ src.length) (hdst : required.val ≤ dst.length) :
    ∃ counter' dst', fused_copy inst local_len summary.rank ext' ss' ds' summary.src_unit_axis
        counter src dst required = ok (counter', dst') ∧
      dst'.length = dst.length ∧
      (∀ k < Ld.localLen * extra,
        dst'.val[localIndex Ls Ld extra k]? = src.val[localIndex Ls Ls extra k]?) ∧
      ∀ x, Ld.localLen * extra ≤ x → dst'.val[x]? = dst.val[x]? := by
  rcases Nat.eq_zero_or_pos required.val with h0 | hpos
  · obtain ⟨counter', dst', hcall, hdlen, -, hpt⟩ := fused_copy_refines hclone Ls Ld hbox hmax
      local_len hlen summary ext' ss' ds' hplan counter hcounter hcz src dst extra required hreq
      hsrc hdst
    refine ⟨counter', dst', hcall, hdlen, fun k hk => ?_, fun x hx => ?_⟩
    · rw [← hbox.localLen_eq] at hk; omega
    · rw [hpt, if_neg (by omega)]
  have hs0 : 0 < src.val.length := by have : required.val ≤ src.val.length := hsrc; omega
  let d0 : T := src.val[0]'hs0
  obtain ⟨counter', dst', hcall, hdlen, hval, htail⟩ := fused_copy_localTransposeAt_final hclone Ls
    Ld hbox hmax local_len hlen summary ext' ss' ds' hplan counter hcounter hcz src dst extra
    required hreq hsrc hdst (fun i => src.val[i]?.getD d0) (fun i hi => by
      rw [List.getElem?_eq_getElem (by have : required.val ≤ src.val.length := hsrc; omega)]; rfl)
  refine ⟨counter', dst', hcall, hdlen, fun k hk => ?_, htail⟩
  have hlt := localIndex_lt Ls Ld hbox extra k hk
  rw [hval _ hlt]
  have hsymm : (localDstEquiv Ls Ld hbox extra).symm ⟨localIndex Ls Ld extra k, hlt⟩ = ⟨k, hk⟩ := by
    rw [Equiv.symm_apply_eq]; rfl
  simp only [localTransposeAt, hsymm]
  have hsl := localIndex_lt Ls Ls ⟨fun _ => rfl, fun _ => rfl⟩ extra k (by rw [hbox.localLen_eq]; exact hk)
  rw [List.getElem?_eq_getElem (by
    have : required.val ≤ src.val.length := hsrc
    rw [hreq] at this; omega)]
  simp

/-- **`LocalTransposePlan::execute_views` copies along `fusedOffsetPairs`.** On a nonempty box,
each block `e` of the destination receives `dst[e * localLen + d] = src[e * localLen + s]` for
every pair `(s, d)` of `fusedOffsetPairs (fuseAxes Ls Ld)`; on an empty box nothing is
written. Slots past the written range are untouched. -/
theorem fused_copy_fusedOffsetPairs_final (hclone : CloneFromValid inst) (Ls Ld : Layout N)
    (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max) (local_len : Std.Usize)
    (hlen : local_len.val = Ls.localLen)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (counter : Slice Std.Usize) (hcounter : counter.length = N)
    (hcz : ∀ p < counter.length, (vals counter)[p]! = 0) (src dst : Slice T) (extra : ℕ)
    (required : Std.Usize) (hreq : required.val = Ls.localLen * extra)
    (hsrc : required.val ≤ src.length) (hdst : required.val ≤ dst.length) :
    ∃ counter' dst', fused_copy inst local_len summary.rank ext' ss' ds' summary.src_unit_axis
        counter src dst required = ok (counter', dst') ∧
      dst'.length = dst.length ∧
      (0 < Ls.localLen → ∀ e < extra, ∀ w ∈ fusedOffsetPairs (fuseAxes Ls Ld),
        dst'.val[e * Ls.localLen + w.2]? = src.val[e * Ls.localLen + w.1]?) ∧
      (Ls.localLen = 0 → dst' = dst) ∧
      ∀ x, Ls.localLen * extra ≤ x → dst'.val[x]? = dst.val[x]? := by
  obtain ⟨counter', dst', hcall, hdlen, hw, hpt⟩ := fused_copy_refines hclone Ls Ld hbox hmax local_len
      hlen summary ext' ss' ds' hplan counter hcounter hcz src dst extra required hreq hsrc hdst
  refine ⟨counter', dst', hcall, hdlen, fun hpos e he w hwm => ?_, fun h0 => ?_, fun x hx => ?_⟩
  · obtain ⟨hw2, hw1, hsrc'⟩ := fop_fuse_mem Ls Ld hbox hpos w hwm
    have hlt : e * Ls.localLen + w.2 < Ls.localLen * extra := by
      have := Nat.mul_le_mul_right Ls.localLen (Nat.succ_le_of_lt he)
      rw [Nat.succ_mul, Nat.mul_comm Ls.localLen extra] at *; omega
    rw [hpt, if_pos (by rw [hreq]; exact hlt), Nat.mul_comm e, Nat.mul_add_div hpos,
      Nat.div_eq_of_lt hw2, Nat.add_zero, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hw2, hsrc',
      Nat.mul_comm]
  · apply Slice.ext
    rw [hw]
    simp [copyWrites, hreq, h0]
  · rw [hpt, if_neg (by rw [hreq]; omega)]

/-- **The cell order of the tiles of `LocalTransposePlan::execute_views` (`obliviousVisit`).**
`fused_copy` returns the destination after these writes `dst[d] = src[s]`, in order: for
`rank <= 1` one run over the written range; otherwise, block by block and position by position of
the odometer, runs of the leading axis when it is contiguous in the source, and otherwise the cells
of the `rows x cols` tile of the leading axis and the source's unit-stride axis in
`obliviousVisit` order, each at its `strided2dOffsets` offsets. The tile order is the order of the
extracted copy's own steps: `copy_tile` copies a tile of at most 16 columns as one row-major leaf,
which is `obliviousVisit` order there, and a wider tile with `copy_oblivious`; `copy_oblivious`
starts its loop with the one rectangle `(0, rows, 0, cols)`, whose cells are
`obliviousVisit 0 rows 0 cols`; `next_oblivious_tile` pops the leaf that comes next in that order;
and after every step of the loop the destination holds the writes of a prefix of
`obliviousVisit 0 rows 0 cols`. -/
theorem fused_copy_obliviousVisit_final (hclone : CloneFromValid inst) (Ls Ld : Layout N)
    (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max) (local_len : Std.Usize)
    (hlen : local_len.val = Ls.localLen)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (counter : Slice Std.Usize) (hcounter : counter.length = N)
    (hcz : ∀ p < counter.length, (vals counter)[p]! = 0) (src dst : Slice T) (extra : ℕ)
    (required : Std.Usize) (hreq : required.val = Ls.localLen * extra)
    (hsrc : required.val ≤ src.length) (hdst : required.val ≤ dst.length) :
    (∃ counter' dst', fused_copy inst local_len summary.rank ext' ss' ds' summary.src_unit_axis
        counter src dst required = ok (counter', dst') ∧
      dst'.val = writeAll src.val dst.val
        (if required.val = 0 ∨ Ls.localLen = 0 then []
        else if summary.rank.val ≤ 1 then runWrites 0 0 required.val
        else (List.range (required.val / Ls.localLen)).flatMap fun b =>
          if (vals ss')[0]! = 1 then
            (fusedOffsetPairs (odoAxes (vals ext') (vals ss') (vals ds') 1 1
              (summary.rank.val - 1))).flatMap fun p =>
              runsAt (vals ext')[0]! (vals ext')[1]! (vals ss')[1]! (vals ds')[1]!
                (b * Ls.localLen + p.1) (b * Ls.localLen + p.2)
          else
            (fusedOffsetPairs (odoAxes (vals ext') (vals ss') (vals ds')
              (summary.src_unit_axis.getD 0#usize).val 1 (summary.rank.val - 1))).flatMap fun p =>
              (obliviousVisit 0 (vals ext')[(summary.src_unit_axis.getD 0#usize).val]! 0
                (vals ext')[0]!).map fun rc =>
                  strided2dOffsets (b * Ls.localLen + p.1) (b * Ls.localLen + p.2) (vals ss')[0]!
                    (vals ds')[(summary.src_unit_axis.getD 0#usize).val]! rc.1 rc.2)) ∧
    (∀ (src dst : Slice T) (sb db scs drs rows cols : Std.Usize) (stack : Slice Std.Usize),
      cols.val ≤ 16 →
      copy_tile inst src dst sb db scs drs rows cols stack = (do
        let d ← copy_leaf inst src dst sb db scs drs 0#usize rows 0#usize cols
        ok (d, stack)) ∧
      obliviousVisit 0 rows.val 0 cols.val = rectCoords 0 rows.val 0 cols.val) ∧
    (∀ (src dst : Slice T) (sb db scs drs rows cols : Std.Usize) (stack : Slice Std.Usize),
      16 < cols.val →
      copy_tile inst src dst sb db scs drs rows cols stack =
        copy_oblivious inst src dst sb db scs drs rows cols stack ∧
      copy_oblivious inst src dst sb db scs drs rows cols stack = (do
        let stack1 ← Slice.update stack 0#usize 0#usize
        let stack2 ← Slice.update stack1 1#usize rows
        let stack3 ← Slice.update stack2 2#usize 0#usize
        let s ← Slice.update stack3 3#usize cols
        copy_oblivious_loop inst src dst sb db scs drs s 1#usize) ∧
      (1 ≤ rows.val → rows.val * cols.val ≤ Usize.max → 4 ≤ stack.length →
        pendingCells (pending (push4 (vals stack) 0 0 rows.val 0 cols.val) 1) =
          obliviousVisit 0 rows.val 0 cols.val)) ∧
    (∀ (rows cols : ℕ) (stack : Slice Std.Usize) (top : Std.Usize), rows ≤ Usize.max →
      cols ≤ Usize.max → 240 ≤ stack.length → 1 ≤ top.val →
      StackOk rows cols (pending (vals stack) top.val) →
      next_oblivious_tile stack top ⦃ res =>
        res.2.length = stack.length ∧ res.1.2.2.1.val ≤ 16 ∧ res.1.2.2.2.2.val ≤ 16 ∧
        StackOk rows cols (pending (vals res.2) res.1.1.val) ∧
        pendingCells (pending (vals stack) top.val) =
          rectCoords res.1.2.1.val res.1.2.2.1.val res.1.2.2.2.1.val res.1.2.2.2.2.val ++
            pendingCells (pending (vals res.2) res.1.1.val) ⦄) ∧
    (∀ (src dst d : Slice T) (sb db scs drs rows cols : Std.Usize) (st : Slice Std.Usize)
      (t : Std.Usize) (done : List (ℕ × ℕ)), 240 ≤ st.length →
      (∀ r < rows.val, ∀ c < cols.val,
        sb.val + r + c * scs.val < src.length ∧ db.val + r * drs.val + c < dst.length) →
      d.length = dst.length → StackOk rows.val cols.val (pending (vals st) t.val) →
      obliviousVisit 0 rows.val 0 cols.val = done ++ pendingCells (pending (vals st) t.val) →
      d.val = writeAll src.val dst.val (tileWrites sb.val db.val scs.val drs.val done) →
      copy_oblivious_loop.body inst src sb db scs drs d st t ⦃ cf => match cf with
        | .cont (d', st', t') => ∃ done', obliviousVisit 0 rows.val 0 cols.val =
              done' ++ pendingCells (pending (vals st') t'.val) ∧ done.length < done'.length ∧
            st'.length = st.length ∧ d'.length = dst.length ∧
            StackOk rows.val cols.val (pending (vals st') t'.val) ∧
            d'.val = writeAll src.val dst.val (tileWrites sb.val db.val scs.val drs.val done')
        | .done (d', st') => t.val = 0 ∧ d' = d ∧ st' = st ⦄) := by
  have hleafv := oblivious_leaf_val
  obtain ⟨counter', dst', hcall, -, hw, -⟩ := fused_copy_refines hclone Ls Ld hbox hmax local_len
      hlen summary ext' ss' ds' hplan counter hcounter hcz src dst extra required hreq hsrc hdst
  refine ⟨⟨counter', dst', hcall, hw⟩, fun src dst sb db scs drs rows cols stack hleaf => ?_,
    fun src dst sb db scs drs rows cols stack hwide => ?_,
    fun rows cols stack top hr hc hlen' ht hok => ?_,
    fun src dst d sb db scs drs rows cols st t done hlen' hin hl hok hV hv =>
      copy_oblivious_leaf_step hclone src dst d sb db scs drs rows cols st t done hlen' hin hl hok hV hv⟩
  · refine ⟨?_, obliviousVisit_narrow 0 rows.val 0 cols.val hleaf⟩
    unfold copy_tile
    rw [if_pos (by simp [hleafv]; omega)]
  · refine ⟨?_, rfl, fun hrows hprod hst => (oblivious_root rows.val cols.val (vals stack) hrows
      (by omega) hprod (by rw [vals_length]; exact hst)).2⟩
    unfold copy_tile
    rw [if_neg (by simp [hleafv]; omega)]
  · apply WP.spec_mono (next_oblivious_tile_spec rows cols hr hc stack top hlen' ht hok)
    rintro ⟨⟨nt, r0, dr, c0, dc⟩, st1⟩ ⟨hl1, hdr, hdc, hok1, -, hcells⟩
    exact ⟨hl1, hdr, hdc, hok1, hcells⟩

/-- **The per-cell offsets of the tiles of `LocalTransposePlan::execute_views`
(`strided2dOffsets`).** `fused_copy` returns the destination after the writes of the trace (as in
`fused_copy_obliviousVisit_final`), each cell of a tile at its `strided2dOffsets` offsets. The
extracted leaf copy writes them in this order: `copy_leaf` runs its row loop from `r0`; each step of
the row loop copies the next row `r` of the leaf (its cells at their `strided2dOffsets`); each step
`k` of the cell loop copies cell `k` of the row from source offset `ss + k * scs`; and with the row's
offsets `ss = sb + r + c0 * scs`, `db + r * drs + c0` that cell is `strided2dOffsets sb db scs drs r
(c0 + k)`. -/
theorem fused_copy_strided2dOffsets_final (hclone : CloneFromValid inst) (Ls Ld : Layout N)
    (hbox : SameBox Ls Ld) (hmax : Ls.localLen ≤ Usize.max) (local_len : Std.Usize)
    (hlen : local_len.val = Ls.localLen)
    (summary : FusedPlanSummary) (ext' ss' ds' : Slice Std.Usize)
    (hplan : FusedPlanOf Ls Ld summary ext' ss' ds')
    (counter : Slice Std.Usize) (hcounter : counter.length = N)
    (hcz : ∀ p < counter.length, (vals counter)[p]! = 0) (src dst : Slice T) (extra : ℕ)
    (required : Std.Usize) (hreq : required.val = Ls.localLen * extra)
    (hsrc : required.val ≤ src.length) (hdst : required.val ≤ dst.length) :
    (∃ counter' dst', fused_copy inst local_len summary.rank ext' ss' ds' summary.src_unit_axis
        counter src dst required = ok (counter', dst') ∧
      dst'.val = writeAll src.val dst.val
        (if required.val = 0 ∨ Ls.localLen = 0 then []
        else if summary.rank.val ≤ 1 then runWrites 0 0 required.val
        else (List.range (required.val / Ls.localLen)).flatMap fun b =>
          if (vals ss')[0]! = 1 then
            (fusedOffsetPairs (odoAxes (vals ext') (vals ss') (vals ds') 1 1
              (summary.rank.val - 1))).flatMap fun p =>
              runsAt (vals ext')[0]! (vals ext')[1]! (vals ss')[1]! (vals ds')[1]!
                (b * Ls.localLen + p.1) (b * Ls.localLen + p.2)
          else
            (fusedOffsetPairs (odoAxes (vals ext') (vals ss') (vals ds')
              (summary.src_unit_axis.getD 0#usize).val 1 (summary.rank.val - 1))).flatMap fun p =>
              (obliviousVisit 0 (vals ext')[(summary.src_unit_axis.getD 0#usize).val]! 0
                (vals ext')[0]!).map fun rc =>
                  strided2dOffsets (b * Ls.localLen + p.1) (b * Ls.localLen + p.2) (vals ss')[0]!
                    (vals ds')[(summary.src_unit_axis.getD 0#usize).val]! rc.1 rc.2)) ∧
    (∀ (src dst : Slice T) (sb db scs drs r0 dr c0 dc : Std.Usize),
      copy_leaf inst src dst sb db scs drs r0 dr c0 dc =
        copy_leaf_loop0 inst src dst sb db scs drs r0 dr c0 dc r0) ∧
    (∀ (src dst d : Slice T) (sb db scs drs r0 dr c0 dc r : Std.Usize), 0 < dc.val →
      (∀ i < dr.val, ∀ j < dc.val,
        sb.val + (r0.val + i) + (c0.val + j) * scs.val < src.length ∧
          db.val + (r0.val + i) * drs.val + (c0.val + j) < dst.length) →
      d.length = dst.length → r0.val ≤ r.val → r.val ≤ r0.val + dr.val →
      d.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val (rectCoords r0.val (r.val - r0.val) c0.val dc.val)) →
      copy_leaf_loop0.body inst src sb db scs drs r0 dr c0 dc d r ⦃ cf => match cf with
        | .cont (d', r') => r.val < r0.val + dr.val ∧ r'.val = r.val + 1 ∧ d'.length = dst.length ∧
            d'.val = writeAll src.val dst.val
              (tileWrites sb.val db.val scs.val drs.val
                (rectCoords r0.val (r'.val - r0.val) c0.val dc.val))
        | .done d' => r.val = r0.val + dr.val ∧ d' = d ⦄) ∧
    (∀ (src row0 row : Slice T) (scs dc ss k : Std.Usize), dc.val ≤ row0.length →
      (∀ j < dc.val, ss.val + j * scs.val < src.length) → row.length = row0.length →
      k.val ≤ dc.val →
      row.val = writeAll src.val row0.val
        ((List.range k.val).map fun j => (ss.val + j * scs.val, j)) →
      copy_leaf_loop0_loop0.body inst src scs dc ss row k ⦃ cf => match cf with
        | .cont (row', k') => k.val < dc.val ∧ k'.val = k.val + 1 ∧ row'.length = row0.length ∧
            row'.val = writeAll src.val row0.val
              ((List.range k'.val).map fun j => (ss.val + j * scs.val, j))
        | .done row' => k.val = dc.val ∧ row' = row ⦄) ∧
    (∀ sb db scs drs r c0 k : ℕ,
      (sb + r + c0 * scs + k * scs, db + r * drs + c0 + k) =
        strided2dOffsets sb db scs drs r (c0 + k)) := by
  obtain ⟨counter', dst', hcall, -, hw, -⟩ := fused_copy_refines hclone Ls Ld hbox hmax local_len
      hlen summary ext' ss' ds' hplan counter hcounter hcz src dst extra required hreq hsrc hdst
  refine ⟨⟨counter', dst', hcall, hw⟩, fun _ _ _ _ _ _ _ _ _ _ => rfl,
    fun src dst d sb db scs drs r0 dr c0 dc r hdc hin hl hr0 hr1 hv =>
      copy_leaf_row_step hclone src dst d sb db scs drs r0 dr c0 dc r hdc hin hl hr0 hr1 hv,
    fun src row0 row scs dc ss k hdc hsrc hl hk hv =>
      copy_leaf_cell_step hclone src scs dc ss row0 row k hdc hsrc hl hk hv,
    fun sb db scs drs r c0 k => ?_⟩
  simp only [strided2dOffsets, Nat.add_mul, Prod.mk.injEq]
  omega

end Copy

end PencilSpec.Impl.Array.Transpose.LocalTranspose
