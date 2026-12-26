import PencilSpec.Spec.Fft.Dft

/-! Conformance proof: DHT via one complex forward DFT + mirror extraction. Proves that extracting
even/odd combinations of `Z[k]` and `Z[n - k]` from a single length-`n` forward complex DFT
`Z` computes `PencilSpec.dht` independently on the real and imaginary components
simultaneously, for every `n ≥ 1` and `k < n`. -/

namespace PencilSpec.Algorithm.Fft.Reductions.DhtViaC2c

open PencilSpec.Spec.Fft.Dft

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

private lemma dft_re_im (n : ℕ) (z : ℕ → ℂ) (k : ℕ) :
    (dft n z k).re = ∑ j ∈ Finset.range n,
        ((z j).re * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) +
         (z j).im * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) ∧
    (dft n z k).im = ∑ j ∈ Finset.range n,
        ((z j).im * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) -
         (z j).re * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) := by
  constructor <;> simp only [dft, Complex.re_sum, Complex.im_sum, dftKernel_eq_cos_sub_sin] <;>
    refine Finset.sum_congr rfl fun j _ => ?_ <;>
    simp only [Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im,
      Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im] <;> ring

private lemma mirror_trig (n j k : ℕ) (hn : 0 < n) (hk : k ≤ n) :
    Real.cos (2 * Real.pi * ((j : ℝ) * ((n - k : ℕ) : ℝ)) / (n : ℝ)) =
      Real.cos (2 * Real.pi * ((j : ℝ) * (k : ℝ)) / (n : ℝ)) ∧
    Real.sin (2 * Real.pi * ((j : ℝ) * ((n - k : ℕ) : ℝ)) / (n : ℝ)) =
      -Real.sin (2 * Real.pi * ((j : ℝ) * (k : ℝ)) / (n : ℝ)) := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hangle : 2 * Real.pi * ((j : ℝ) * ((n - k : ℕ) : ℝ)) / (n : ℝ) =
      -(2 * Real.pi * ((j : ℝ) * (k : ℝ)) / (n : ℝ)) + (j : ℤ) * (2 * Real.pi) := by
    rw [Nat.cast_sub hk]; field_simp [hn0]; push_cast; ring
  rw [hangle, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi, Real.cos_neg, Real.sin_neg]
  exact ⟨rfl, rfl⟩

private lemma sin_zero_of_dc_or_nyquist (n j k : ℕ) (h : k = 0 ∨ (2 ∣ n ∧ k = n / 2)) :
    Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) = 0 := by
  rcases h with rfl | ⟨⟨m, rfl⟩, rfl⟩
  · simp
  · rcases eq_or_ne m 0 with rfl | hm
    · simp
    · rw [Nat.mul_div_right m (by decide), show 2 * Real.pi * ((j : ℝ) * (m : ℝ)) / ((2 * m : ℕ) : ℝ) =
        (j : ℝ) * Real.pi by push_cast; field_simp [Nat.cast_ne_zero.mpr hm]]
      exact Real.sin_nat_mul_pi j

/-- `dhtViaC2c` satisfies `PencilSpec.dht` independently on `Re z` and `Im z` for every `n ≥ 1`
and every bin `k < n`. -/
theorem dhtViaC2c_eq_spec (n : ℕ) (z : ℕ → ℂ) (k : ℕ) (hn : 0 < n) (hk : k < n) :
    dhtViaC2c n z k = ⟨dht n (fun j => (z j).re) k, dht n (fun j => (z j).im) k⟩ := by
  unfold dhtViaC2c
  split_ifs with hspec
  · apply Complex.ext
    · rw [(dft_re_im n z k).1, dht]
      exact Finset.sum_congr rfl fun j _ => by rw [sin_zero_of_dc_or_nyquist n j k hspec]; ring
    · rw [(dft_re_im n z k).2, dht]
      exact Finset.sum_congr rfl fun j _ => by rw [sin_zero_of_dc_or_nyquist n j k hspec]; ring
  · have hle := hk.le
    have hmr : (dft n z (n - k)).re = ∑ j ∈ Finset.range n,
        ((z j).re * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) -
         (z j).im * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) :=
      (dft_re_im n z (n - k)).1.trans <| Finset.sum_congr rfl fun j _ => by
        rw [(mirror_trig n j k hn hle).1, (mirror_trig n j k hn hle).2]; ring
    have hmi : (dft n z (n - k)).im = ∑ j ∈ Finset.range n,
        ((z j).im * Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) +
         (z j).re * Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) :=
      (dft_re_im n z (n - k)).2.trans <| Finset.sum_congr rfl fun j _ => by
        rw [(mirror_trig n j k hn hle).1, (mirror_trig n j k hn hle).2]; ring
    apply Complex.ext <;>
      (simp only [hmr, hmi, (dft_re_im n z k).1, (dft_re_im n z k).2, dht, div_eq_mul_inv,
        ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, Finset.sum_mul];
       exact Finset.sum_congr rfl fun _ _ => by ring)

end PencilSpec.Algorithm.Fft.Reductions.DhtViaC2c
