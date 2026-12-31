import Aeneas
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.Arithmetic
import PencilSpec.Impl.Fft.FftRoute.Axis
import PencilSpec.Impl.Fft.FftRoute.Fold

/-! Refinement of the storage of one stage: the strided fold view of a stage (`fold_strides`) and
a rank's local length (`checked_product` in `Pencil::new_permuted`). -/
namespace PencilSpec.Impl.Fft.FftRoute.Storage

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open FftRoute.Axis FftRoute.Fold
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun (foldStage rankLen)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)

/-! ## The strided view of a stage -/

private lemma fold_index (lead m p k q : ℕ) (hp : p < lead) (hk : k < m) :
    (p + k * lead + q * (lead * m)) % lead = p ∧
      (p + k * lead + q * (lead * m)) / lead % m = k ∧
      (p + k * lead + q * (lead * m)) / lead / m = q := by
  have hl : 0 < lead := by omega
  have hdiv : (p + k * lead + q * (lead * m)) / lead = k + q * m := by
    rw [show p + k * lead + q * (lead * m) = p + (k + q * m) * lead by ring,
      Nat.add_mul_div_right _ _ hl, Nat.div_eq_of_lt hp, Nat.zero_add]
  refine ⟨?_, ?_, ?_⟩
  · rw [show p + k * lead + q * (lead * m) = p + (k + q * m) * lead by ring,
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp]
  · rw [hdiv, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
  · rw [hdiv, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hk, Nat.zero_add]

private lemma fold_cover (lead m trail i : ℕ) (hi : i < lead * m * trail) :
    ∃ p k q, p < lead ∧ k < m ∧ q < trail ∧ i = p + k * lead + q * (lead * m) := by
  have hl : 0 < lead := by
    rcases Nat.eq_zero_or_pos lead with h | h
    · simp [h] at hi
    · exact h
  have hm : 0 < m := by
    rcases Nat.eq_zero_or_pos m with h | h
    · simp [h] at hi
    · exact h
  refine ⟨i % lead, i / lead % m, i / lead / m, Nat.mod_lt _ hl, Nat.mod_lt _ hm, ?_, ?_⟩
  · rw [Nat.div_div_eq_div_mul, Nat.div_lt_iff_lt_mul (Nat.mul_pos hl hm)]
    simpa [Nat.mul_comm, Nat.mul_assoc, Nat.mul_left_comm] using hi
  · have h1 := Nat.div_add_mod i lead
    have h2 := Nat.div_add_mod (i / lead) m
    nlinarith [h1, h2]

/-- **`foldStage`** (`Fold::strides`, `fold_strides`): a stage reads a source fold `[lead, n,
trail]` and writes a destination fold `[lead, m, trail]` (`n = m` except at a real boundary)
through tensor views with the kernel's strides `[1, lead, lead * n]` and `[1, lead, lead * m]`
(a fold whose `lead` or `lead * line` exceeds `isize::MAX` is `PreparationFailed` instead). The
destination slots `p + k * lead + q * (lead * m)` (`p < lead`, `k < m`, `q < trail`) cover the
destination fold, and the line transform along view axis 1 that writes slot `(p, k, q)` from the
source line `(p, ·, q)` writes `foldStage` there. -/
theorem fold_strides_foldStage_final (src dst : Array Std.Usize 3#usize) (lead n m trail : ℕ)
    (hs : avals src = [lead, n, trail]) (hd : avals dst = [lead, m, trail]) :
    ∃ rs rd, fold_strides src = ok rs ∧ fold_strides dst = ok rd ∧
      ((Isize.max < (lead : ℤ) ∨ Isize.max < (n : ℤ) ∨ Isize.max < (lead * n : ℤ)) →
        rs = .Err .PreparationFailed) ∧
      ((Isize.max < (lead : ℤ) ∨ Isize.max < (m : ℤ) ∨ Isize.max < (lead * m : ℤ)) →
        rd = .Err .PreparationFailed) ∧
      ∀ s t, rs = .Ok s → rd = .Ok t →
        s.val.map (fun x : Std.Isize => x.val) = [1, (lead : ℤ), (lead * n : ℤ)] ∧
        t.val.map (fun x : Std.Isize => x.val) = [1, (lead : ℤ), (lead * m : ℤ)] ∧
        (∀ i < lead * m * trail,
          ∃ p k q, p < lead ∧ k < m ∧ q < trail ∧ i = p + k * lead + q * (lead * m)) ∧
        ∀ (line : (ℕ → ℂ) → ℕ → ℂ) (b : ℕ → ℂ) (p k q : ℕ), p < lead → k < m → q < trail →
          foldStage lead n m line b (p + k * lead + q * (lead * m)) =
            line (fun j => b (p + j * lead + q * (lead * n))) k := by
  obtain ⟨rs, hrs, ps⟩ := fold_strides_spec src
  obtain ⟨rd, hrd, pd⟩ := fold_strides_spec dst
  rw [hs] at ps
  rw [hd] at pd
  simp only [List.getElem!_cons_zero, List.getElem!_cons_succ] at ps pd
  refine ⟨rs, rd, hrs, hrd, fun h => by rw [ite_eq_left h] at ps; exact ps,
    fun h => by rw [ite_eq_left h] at pd; exact pd, fun s t hs' ht' => ?_⟩
  split_ifs at ps with h1
  · rw [ps] at hs'; cases hs'
  split_ifs at pd with h2
  · rw [pd] at ht'; cases ht'
  obtain ⟨s', rfl, hsv⟩ := ps
  obtain ⟨t', rfl, htv⟩ := pd
  cases hs'
  cases ht'
  refine ⟨hsv, htv, fold_cover lead m trail, fun line b p k q hp hk hq => ?_⟩
  obtain ⟨h1, h2, h3⟩ := fold_index lead m p k q hp hk
  unfold foldStage
  rw [h1, h2, h3]
  congr 1
  funext j
  congr 1
  ring

/-! ## A rank's local length -/

/-- **`rankLen`** (`Pencil::new_permuted`, stored and returned by `Pencil::local_len`): the
constructor's second `checked_product`, over the logical local shape, which `local_ranges` wrote
as the layout's extents on a valid coordinate (`pencilNew_final`), returns `rankLen`, or
`SizeOverflow` when it exceeds `usize::MAX`. -/
theorem new_permuted_rankLen_final {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ)
    (shape : Slice Std.Usize) (hv : P.Valid c) (hs : vals shape = List.ofFn (P.layout c).ext) :
    ∃ r, LayoutKernel.checked_product shape = ok r ∧
      match r with
      | .Ok len => len.val = rankLen P c
      | .Err e => e = .SizeOverflow ∧ Usize.max < rankLen P c := by
  obtain ⟨r, hr, hpost⟩ := PencilSpec.Impl.Array.Layout.Arithmetic.checked_product_final shape
  refine ⟨r, hr, ?_⟩
  have hlen : rankLen P c = (vals shape).prod := by
    classical
    rw [rankLen, ite_eq_left hv, hs, List.prod_ofFn]
    rfl
  rw [PencilSpec.Algorithm.Array.Construction.checkedProduct_eq _ usize_max_pos] at hpost
  rw [hlen]
  rcases r with len | e
  · dsimp only at hpost ⊢
    split_ifs at hpost
    exact (Option.some.inj hpost).symm
  · dsimp only at hpost ⊢
    obtain ⟨rfl, h⟩ := hpost
    split_ifs at h with hlt
    exact ⟨rfl, hlt⟩

end PencilSpec.Impl.Fft.FftRoute.Storage
