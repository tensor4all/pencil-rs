import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.Group.Nat
import Mathlib.Data.List.Forall2
import Mathlib.Data.Nat.Find
import Mathlib.Tactic.Ring
import PencilSpec.Spec.Array.Distribution

/-! Spatial layout contracts of `pencil-array`. Formalizes, independently of the Rust
implementation, the layout arithmetic that `crates/pencil-array` relies on. -/

namespace PencilSpec.Algorithm.Array.ArrayLayout

open Finset

/-! ## Floor-rule partitioning -/

/-- Start of the local range of rank `coord`; the end is `partEnd`, exclusive. -/
def partStart (length parts coord : ℕ) : ℕ := (length * coord) / parts

/-- Exclusive end of the local range of rank `coord`. -/
def partEnd (length parts coord : ℕ) : ℕ := (length * (coord + 1)) / parts

/-- Number of indices owned by rank `coord`; some ranks have length `0` when `length < parts`. -/
def partLen (length parts coord : ℕ) : ℕ := partEnd length parts coord - partStart length parts coord

/-- Floor-rule start boundaries are monotone in the rank. -/
theorem partStart_mono {length parts c c' : ℕ} (h : c ≤ c') :
    partStart length parts c ≤ partStart length parts c' :=
  Nat.div_le_div_right (Nat.mul_le_mul_left length h)

theorem partStart_le_partEnd (length parts coord : ℕ) :
    partStart length parts coord ≤ partEnd length parts coord :=
  partStart_mono (Nat.le_succ coord)

theorem partEnd_le_length (length parts coord : ℕ) (hparts : 0 < parts) (hcoord : coord < parts) :
    partEnd length parts coord ≤ length := by
  unfold partEnd
  refine le_trans (Nat.div_le_div_right (Nat.mul_le_mul_left length ?_))
    (le_of_eq (Nat.mul_div_cancel length hparts))
  exact Nat.succ_le_of_lt hcoord

theorem partStart_zero (length parts : ℕ) : partStart length parts 0 = 0 := by
  unfold partStart
  simp

theorem partEnd_last (length parts : ℕ) (hparts : 0 < parts) :
    partEnd length parts (parts - 1) = length := by
  unfold partEnd
  rw [Nat.sub_one_add_one (Nat.ne_of_gt hparts), Nat.mul_div_cancel length hparts]

/-- Every index below `length` is owned by exactly one rank, including when `length < parts` and
most ranges are empty. -/
theorem partition_unique_owner (length parts i : ℕ) (hparts : 0 < parts) (hi : i < length) :
    ∃! c, c < parts ∧ partStart length parts c ≤ i ∧ i < partEnd length parts c := by
  have hparts_boundary : length * parts / parts = length := Nat.mul_div_cancel length hparts
  have hex : ∃ c, i < length * c / parts := ⟨parts, by rw [hparts_boundary]; exact hi⟩
  have hspec : i < length * Nat.find hex / parts := Nat.find_spec hex
  have hmin : ∀ m, i < length * m / parts → Nat.find hex ≤ m := fun m hm =>
    Nat.find_min' hex hm
  have hfind_le : Nat.find hex ≤ parts := hmin parts (by rw [hparts_boundary]; exact hi)
  have hpos : 0 < Nat.find hex := by
    rcases Nat.eq_zero_or_pos (Nat.find hex) with h | h
    · rw [h] at hspec
      simp at hspec
    · exact h
  have hpred : Nat.find hex - 1 + 1 = Nat.find hex := Nat.sub_one_add_one (Nat.ne_of_gt hpos)
  have hstart : partStart length parts (Nat.find hex - 1) ≤ i := by
    by_contra hlt
    have hle : i < length * (Nat.find hex - 1) / parts := by
      unfold partStart at hlt
      omega
    have := hmin (Nat.find hex - 1) hle
    omega
  have hend : i < partEnd length parts (Nat.find hex - 1) := by
    unfold partEnd
    rw [hpred]
    exact hspec
  refine ⟨Nat.find hex - 1, ⟨by omega, hstart, hend⟩, ?_⟩
  intro c hc
  obtain ⟨hclt, hcs, hce⟩ := hc
  rcases lt_trichotomy c (Nat.find hex - 1) with hlt | heq | hgt
  · have hle : partEnd length parts c ≤ partStart length parts (Nat.find hex - 1) :=
      partStart_mono (Nat.succ_le_of_lt hlt)
    omega
  · exact heq
  · have hle : partEnd length parts (Nat.find hex - 1) ≤ partStart length parts c :=
      partStart_mono (Nat.succ_le_of_lt hgt)
    omega

theorem partition_sum_lengths (length parts : ℕ) (hparts : 0 < parts) :
    ∑ c ∈ Finset.range parts, partLen length parts c = length := by
  have h := Finset.sum_range_tsub (f := partStart length parts) (fun _ _ => partStart_mono) parts
  rwa [partStart_zero, Nat.sub_zero, partStart, Nat.mul_div_cancel length hparts] at h

/-! ## Column-major flat offsets (first axis fastest) -/

/-- Flat offset of `coords` in a column-major array of extents `shape`. -/
def colMajorOffset : List ℕ → List ℕ → ℕ
  | [], [] => 0
  | d :: ds, i :: is => i + d * colMajorOffset ds is
  | _, _ => 0

/-- Inverse of `colMajorOffset`, by repeated radix division. -/
def colMajorDecode : List ℕ → ℕ → List ℕ
  | [], _ => []
  | d :: ds, flat => (flat % d) :: colMajorDecode ds (flat / d)

theorem colMajorOffset_lt_prod (shape coords : List ℕ)
    (hb : List.Forall₂ (· < ·) coords shape) : colMajorOffset shape coords < shape.prod := by
  induction shape generalizing coords with
  | nil =>
    cases coords with
    | nil => simp [colMajorOffset]
    | cons i is => cases hb
  | cons d ds ih =>
    cases coords with
    | nil => cases hb
    | cons i is =>
      rw [List.forall₂_cons] at hb
      obtain ⟨hid, hb⟩ := hb
      have hrec := ih is hb
      simp only [colMajorOffset, List.prod_cons]
      calc i + d * colMajorOffset ds is < d + d * colMajorOffset ds is :=
            Nat.add_lt_add_right hid _
        _ = d * (colMajorOffset ds is + 1) := by rw [Nat.add_comm, Nat.mul_succ]
        _ ≤ d * ds.prod := Nat.mul_le_mul_left d (Nat.succ_le_of_lt hrec)

theorem colMajorOffset_append (s c : List ℕ) (d i : ℕ) (h : s.length = c.length) :
    colMajorOffset (s ++ [d]) (c ++ [i]) = colMajorOffset s c + i * s.prod := by
  induction s generalizing c with
  | nil => cases c with | nil => simp [colMajorOffset] | cons _ _ => simp at h
  | cons d' s ih =>
    cases c with
    | nil => simp at h
    | cons i' c =>
      simp only [List.cons_append, colMajorOffset, List.prod_cons]
      rw [ih c (by simpa using h)]; ring

theorem colMajorOffset_take_le (s c : List ℕ) (k : ℕ) :
    colMajorOffset (s.take k) (c.take k) ≤ colMajorOffset s c := by
  induction s generalizing c k with
  | nil => cases c <;> cases k <;> simp [colMajorOffset]
  | cons d s ih =>
    cases c with
    | nil => cases k <;> simp [colMajorOffset]
    | cons i c =>
      cases k with
      | zero => simp [colMajorOffset]
      | succ k =>
        simp only [List.take_succ_cons, colMajorOffset]
        exact Nat.add_le_add_left (Nat.mul_le_mul_left d (ih c k)) i

theorem colMajorDecode_inBounds (shape : List ℕ) (flat : ℕ) (hflat : flat < shape.prod) :
    List.Forall₂ (· < ·) (colMajorDecode shape flat) shape := by
  induction shape generalizing flat with
  | nil => simp [colMajorDecode]
  | cons d ds ih =>
    simp only [List.prod_cons] at hflat
    have hd : 0 < d := Nat.pos_of_ne_zero (by rintro rfl; simp at hflat)
    show List.Forall₂ (· < ·) ((flat % d) :: colMajorDecode ds (flat / d)) (d :: ds)
    rw [List.forall₂_cons]
    exact ⟨Nat.mod_lt _ hd, ih _ (Nat.div_lt_of_lt_mul hflat)⟩

theorem colMajorDecode_offset (shape coords : List ℕ)
    (hb : List.Forall₂ (· < ·) coords shape) :
    colMajorDecode shape (colMajorOffset shape coords) = coords := by
  induction shape generalizing coords with
  | nil =>
    cases coords with
    | nil => simp [colMajorDecode]
    | cons i is => cases hb
  | cons d ds ih =>
    cases coords with
    | nil => cases hb
    | cons i is =>
      rw [List.forall₂_cons] at hb
      obtain ⟨hid, hb⟩ := hb
      have hd : 0 < d := Nat.lt_of_le_of_lt (Nat.zero_le i) hid
      show (colMajorOffset (d :: ds) (i :: is) % d) ::
          colMajorDecode ds (colMajorOffset (d :: ds) (i :: is) / d) = i :: is
      rw [show colMajorOffset (d :: ds) (i :: is) = i + d * colMajorOffset ds is from rfl,
        Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hid, Nat.add_mul_div_left _ _ hd,
        Nat.div_eq_of_lt hid, Nat.zero_add, ih is hb]

theorem colMajorOffset_decode (shape : List ℕ) (flat : ℕ) (hflat : flat < shape.prod) :
    colMajorOffset shape (colMajorDecode shape flat) = flat := by
  induction shape generalizing flat with
  | nil =>
    have hzero : flat = 0 := by simpa using hflat
    subst hzero
    rfl
  | cons d ds ih =>
    simp only [List.prod_cons] at hflat
    have hd : 0 < d := Nat.pos_of_ne_zero (by rintro rfl; simp at hflat)
    have hrec : colMajorOffset ds (colMajorDecode ds (flat / d)) = flat / d :=
      ih _ (Nat.div_lt_of_lt_mul hflat)
    show colMajorOffset (d :: ds) ((flat % d) :: colMajorDecode ds (flat / d)) = flat
    rw [show colMajorOffset (d :: ds) ((flat % d) :: colMajorDecode ds (flat / d)) =
        flat % d + d * colMajorOffset ds (colMajorDecode ds (flat / d)) from rfl, hrec,
      Nat.mod_add_div]

/-! ## Transpose routing by interval intersection -/

/-- First index shared by a source range and a destination range. -/
def interStart (length p₁ c₁ p₂ c₂ : ℕ) : ℕ :=
  max (partStart length p₁ c₁) (partStart length p₂ c₂)

/-- Exclusive end of the shared index range. -/
def interEnd (length p₁ c₁ p₂ c₂ : ℕ) : ℕ :=
  min (partEnd length p₁ c₁) (partEnd length p₂ c₂)

/-- Number of indices a source range sends to one destination range. -/
def interLen (length p₁ c₁ p₂ c₂ : ℕ) : ℕ :=
  interEnd length p₁ c₁ p₂ c₂ - interStart length p₁ c₁ p₂ c₂

/-- Clamping both endpoints of an interval to `[a, b]` leaves the intersection length unchanged;
this is the step that makes the send sums telescope. -/
private lemma min_max_clamp (a b x y : ℕ) (hxy : x ≤ y) :
    min b y - max a x = max a (min b y) - max a (min b x) := by
  omega

/-- A source range sends all of its indices, split over the destination ranges. -/
private lemma sum_interLen_eq (L p q c : ℕ) (hp : 0 < p) (hq : 0 < q) (hc : c < p) :
    ∑ d ∈ Finset.range q,
        (min (partEnd L p c) (partEnd L q d) - max (partStart L p c) (partStart L q d)) =
      partLen L p c := by
  have hab : partStart L p c ≤ partEnd L p c := partStart_le_partEnd L p c
  have hbL : partEnd L p c ≤ L := partEnd_le_length L p c hp hc
  let g : ℕ → ℕ := fun d => max (partStart L p c) (min (partEnd L p c) (partStart L q d))
  have hg : Monotone g := fun a b h =>
    max_le_max_left _ (min_le_min_left _ (partStart_mono h))
  calc _ = ∑ d ∈ Finset.range q, (g (d + 1) - g d) := Finset.sum_congr rfl fun d _ =>
        min_max_clamp _ _ _ _ (partStart_le_partEnd L q d)
    _ = g q - g 0 := Finset.sum_range_tsub hg q
    _ = partLen L p c := by
      simp only [g, partStart_zero, partLen]
      rw [show partStart L q q = L from Nat.mul_div_cancel L hq]
      omega

theorem transpose_unique_route (length p₁ p₂ i : ℕ) (hp₁ : 0 < p₁) (hp₂ : 0 < p₂)
    (hi : i < length) :
    ∃! pair : ℕ × ℕ, pair.1 < p₁ ∧ pair.2 < p₂ ∧
      interStart length p₁ pair.1 p₂ pair.2 ≤ i ∧ i < interEnd length p₁ pair.1 p₂ pair.2 := by
  obtain ⟨c₁, ⟨hc₁, hs₁, he₁⟩, huniq₁⟩ := partition_unique_owner length p₁ i hp₁ hi
  obtain ⟨c₂, ⟨hc₂, hs₂, he₂⟩, huniq₂⟩ := partition_unique_owner length p₂ i hp₂ hi
  refine ⟨(c₁, c₂), ⟨hc₁, hc₂, max_le hs₁ hs₂, lt_min he₁ he₂⟩, ?_⟩
  rintro ⟨d₁, d₂⟩ ⟨hd₁, hd₂, hs, he⟩
  have hd₁' : d₁ = c₁ := huniq₁ d₁
    ⟨hd₁, le_trans (le_max_left _ _) hs, lt_of_lt_of_le he (min_le_left _ _)⟩
  have hd₂' : d₂ = c₂ := huniq₂ d₂
    ⟨hd₂, le_trans (le_max_right _ _) hs, lt_of_lt_of_le he (min_le_right _ _)⟩
  rw [hd₁', hd₂']

theorem transpose_send_sum (length p₁ p₂ c₁ : ℕ) (hp₁ : 0 < p₁) (hp₂ : 0 < p₂)
    (hc₁ : c₁ < p₁) :
    ∑ c₂ ∈ Finset.range p₂, interLen length p₁ c₁ p₂ c₂ = partLen length p₁ c₁ :=
  sum_interLen_eq length p₁ p₂ c₁ hp₁ hp₂ hc₁

theorem transpose_recv_sum (length p₁ p₂ c₂ : ℕ) (hp₁ : 0 < p₁) (hp₂ : 0 < p₂)
    (hc₂ : c₂ < p₂) :
    ∑ c₁ ∈ Finset.range p₁, interLen length p₁ c₁ p₂ c₂ = partLen length p₂ c₂ := by
  rw [show (∑ c₁ ∈ Finset.range p₁, interLen length p₁ c₁ p₂ c₂) =
      ∑ c₁ ∈ Finset.range p₁, interLen length p₂ c₂ p₁ c₁ from
    Finset.sum_congr rfl (fun c₁ _ => by
      unfold interLen interStart interEnd
      rw [Nat.min_comm, Nat.max_comm])]
  exact sum_interLen_eq length p₂ p₁ c₂ hp₂ hp₁ hc₂

theorem transpose_total_conservation (length p₁ p₂ : ℕ) (hp₁ : 0 < p₁) (hp₂ : 0 < p₂) :
    ∑ c₁ ∈ Finset.range p₁, ∑ c₂ ∈ Finset.range p₂, interLen length p₁ c₁ p₂ c₂ =
      length := by
  rw [show (∑ c₁ ∈ Finset.range p₁, ∑ c₂ ∈ Finset.range p₂, interLen length p₁ c₁ p₂ c₂) =
      ∑ c₁ ∈ Finset.range p₁, partLen length p₁ c₁ from
    Finset.sum_congr rfl (fun c₁ hc₁ =>
      transpose_send_sum length p₁ p₂ c₁ hp₁ hp₂ (Finset.mem_range.mp hc₁))]
  exact partition_sum_lengths length p₁ hp₁

/-! ## Refinement to `PencilSpec.Spec.Array.Distribution` -/

/-- The floor-rule partition instantiates the abstract `Spec.Array.Distribution.Partition1D` contract. -/
def floorPartition1D (length parts : ℕ) (hparts : 0 < parts) :
    PencilSpec.Spec.Array.Distribution.Partition1D length parts where
  lo := partStart length parts
  hi := partEnd length parts
  lo_le_hi c _ := partStart_le_partEnd length parts c
  hi_le_length c hc := partEnd_le_length length parts c hparts hc
  unique_owner i hi := partition_unique_owner length parts i hparts hi

private theorem partLen_bounds (length parts c : ℕ) (hparts : 0 < parts) :
    length / parts ≤ partLen length parts c ∧ partLen length parts c ≤ length / parts + 1 := by
  unfold partLen partEnd partStart
  have hsplit : ∀ k, length * k / parts = length / parts * k + length % parts * k / parts := by
    intro k
    conv_lhs => rw [← Nat.div_add_mod length parts, Nat.add_mul, Nat.mul_assoc]
    rw [Nat.mul_add_div hparts]
  have hmod := Nat.mod_lt length hparts
  have hlo : length % parts * c / parts ≤ length % parts * (c + 1) / parts :=
    Nat.div_le_div_right (Nat.mul_le_mul_left _ (Nat.le_succ c))
  have hhi : length % parts * (c + 1) / parts ≤ length % parts * c / parts + 1 := by
    rw [← Nat.add_div_right _ hparts, Nat.mul_succ]
    exact Nat.div_le_div_right (by omega)
  rw [hsplit c, hsplit (c + 1), Nat.mul_succ]
  generalize length / parts = q
  omega

/-- The floor-rule partition additionally satisfies the optional `Balanced` property (`|len c₁ -
len c₂| ≤ 1`). -/
theorem floorPartition1D_balanced (length parts : ℕ) (hparts : 0 < parts) :
    (floorPartition1D length parts hparts).Balanced := by
  intro c₁ _ c₂ _
  have h₁ := partLen_bounds length parts c₁ hparts
  have h₂ := partLen_bounds length parts c₂ hparts
  change partLen length parts c₁ ≤ partLen length parts c₂ + 1
  omega

/-- The floor-rule partition satisfies the concrete public floor-rule contract. -/
theorem floorPartition1D_public (length parts : ℕ) :
    PencilSpec.Spec.Array.Distribution.PublicFloorRule length parts
      (partStart length parts) (partEnd length parts) := by
  intro c _
  exact ⟨rfl, rfl⟩

/-- `colMajorOffset` satisfies the concrete public column-major storage contract. -/
theorem colMajorOffset_public (shape : List ℕ) :
    PencilSpec.Spec.Array.Distribution.PublicColMajorContract shape (colMajorOffset shape) := by
  intro coords h
  induction h with
  | nil => rfl
  | cons _ _ ih =>
      simp only [colMajorOffset, List.zipWith_cons_cons, List.foldr_cons]
      rw [ih]

end PencilSpec.Algorithm.Array.ArrayLayout
