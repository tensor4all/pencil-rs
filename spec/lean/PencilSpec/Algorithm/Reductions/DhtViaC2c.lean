import PencilSpec.Spec.Fft

/-!
# Conformance proof: DHT via one complex forward DFT + mirror extraction

Proves that extracting even/odd combinations of `Z[k]` and `Z[n - k]` from a
single length-`n` forward complex DFT `Z` computes `PencilSpec.dht`
independently on the real and imaginary components simultaneously, for every
`n ≥ 1` and `k < n`.
-/

namespace PencilSpec.Algorithm.Reductions.DhtViaC2c

open PencilSpec.Spec.Fft

open Complex Real Finset

/-- Single complex DFT + mirror-pair extraction for the DHT. -/
noncomputable def dhtViaC2c (n : ℕ) (z : ℕ → ℂ) (k : ℕ) : ℂ :=
  let Z := dft n z
  if k = 0 ∨ (2 ∣ n ∧ k = n / 2) then
    Z k
  else
    let value := Z k
    let mirror := Z (n - k)
    let re := (value.re + mirror.re) / 2 + (mirror.im - value.im) / 2
    let im := (value.im + mirror.im) / 2 + (value.re - mirror.re) / 2
    ⟨re, im⟩

private lemma dft_re (n : ℕ) (z : ℕ → ℂ) (k : ℕ) :
    (dft n z k).re =
      ∑ j ∈ Finset.range n,
        ((z j).re * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) +
         (z j).im * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) := by
  simp only [dft, Complex.re_sum, dftKernel_eq_cos_sub_sin]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Complex.mul_re, Complex.sub_re, Complex.sub_im, Complex.mul_im,
    Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
  ring

private lemma dft_im (n : ℕ) (z : ℕ → ℂ) (k : ℕ) :
    (dft n z k).im =
      ∑ j ∈ Finset.range n,
        ((z j).im * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) -
         (z j).re * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) := by
  simp only [dft, Complex.im_sum, dftKernel_eq_cos_sub_sin]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Complex.mul_im, Complex.sub_re, Complex.sub_im, Complex.mul_re,
    Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
  ring

private lemma dft_mirror_re (n : ℕ) (z : ℕ → ℂ) (k : ℕ) (hn : 0 < n) (hk : k ≤ n) :
    (dft n z (n - k)).re =
      ∑ j ∈ Finset.range n,
        ((z j).re * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) -
         (z j).im * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) := by
  rw [dft_re]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  have hcast : ((n - k : ℕ) : ℝ) = (n : ℝ) - (k : ℝ) := Nat.cast_sub hk
  have hangle :
      2 * Real.pi * ((j : ℝ) * ((n - k : ℕ) : ℝ)) / (n : ℝ) =
        -(2 * Real.pi * ((j : ℝ) * (k : ℝ)) / (n : ℝ)) + (j : ℤ) * (2 * Real.pi) := by
    rw [hcast]
    field_simp [hn0]
    push_cast
    ring
  rw [hangle, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi, Real.cos_neg, Real.sin_neg]
  ring

private lemma dft_mirror_im (n : ℕ) (z : ℕ → ℂ) (k : ℕ) (hn : 0 < n) (hk : k ≤ n) :
    (dft n z (n - k)).im =
      ∑ j ∈ Finset.range n,
        ((z j).im * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) +
         (z j).re * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) := by
  rw [dft_im]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  have hcast : ((n - k : ℕ) : ℝ) = (n : ℝ) - (k : ℝ) := Nat.cast_sub hk
  have hangle :
      2 * Real.pi * ((j : ℝ) * ((n - k : ℕ) : ℝ)) / (n : ℝ) =
        -(2 * Real.pi * ((j : ℝ) * (k : ℝ)) / (n : ℝ)) + (j : ℤ) * (2 * Real.pi) := by
    rw [hcast]
    field_simp [hn0]
    push_cast
    ring
  rw [hangle, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi, Real.cos_neg, Real.sin_neg]
  ring

private lemma sin_zero_of_dc_or_nyquist (n j k : ℕ) (h : k = 0 ∨ (2 ∣ n ∧ k = n / 2)) :
    Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) = 0 := by
  rcases h with rfl | ⟨⟨m, rfl⟩, rfl⟩
  · simp
  · by_cases hm : m = 0
    · subst hm; simp
    · have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm
      have hdiv : (2 * m) / 2 = m := Nat.mul_div_right m (by decide)
      rw [hdiv]
      have hangle :
          2 * Real.pi * ((j : ℝ) * (m : ℝ)) / ((2 * m : ℕ) : ℝ) = (j : ℝ) * Real.pi := by
        push_cast
        field_simp [hm']
      rw [hangle]
      exact Real.sin_nat_mul_pi j

/-- `dhtViaC2c` satisfies `PencilSpec.dht` independently on `Re z` and `Im z`
for every `n ≥ 1` and every bin `k < n`. -/
theorem dhtViaC2c_eq_spec (n : ℕ) (z : ℕ → ℂ) (k : ℕ) (hn : 0 < n) (hk : k < n) :
    dhtViaC2c n z k = ⟨dht n (fun j => (z j).re) k, dht n (fun j => (z j).im) k⟩ := by
  unfold dhtViaC2c
  split_ifs with hspec
  · apply Complex.ext
    · rw [dft_re, dht]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [sin_zero_of_dc_or_nyquist n j k hspec]
      ring
    · rw [dft_im, dht]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [sin_zero_of_dc_or_nyquist n j k hspec]
      ring
  · have hle : k ≤ n := Nat.le_of_lt hk
    apply Complex.ext
    · simp only
      rw [dft_mirror_re n z k hn hle, dft_mirror_im n z k hn hle, dft_re, dft_im, dht]
      simp only [div_eq_mul_inv, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib,
        Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    · simp only
      rw [dft_mirror_re n z k hn hle, dft_mirror_im n z k hn hle, dft_re, dft_im, dht]
      simp only [div_eq_mul_inv, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib,
        Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring

end PencilSpec.Algorithm.Reductions.DhtViaC2c
