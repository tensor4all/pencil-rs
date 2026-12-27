import PencilSpec.Spec.Fft.DistributedFft

/-! Lists of axis transforms and the orthogonality of their one-dimensional kernels. -/
namespace PencilSpec.Spec.Fft.TransformLaws.Kernels

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Spec.Fft.DistributedFft
open Finset

variable {N : ℕ}

/-! ## Axis lists -/

lemma applyAxisList_linear (s : Coord N) (l : List (Fin N)) (K : Fin N → ℕ → ℕ → ℂ) (a b : ℂ)
    (x y : Field N) : applyAxisList s l K (fun g => a * x g + b * y g) =
      fun g => a * applyAxisList s l K x g + b * applyAxisList s l K y g := by
  induction l with
  | nil => rfl
  | cons c l ih =>
    funext g
    simp only [applyAxisList_cons, ih, applyAxis, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring

lemma applyAxisList_smul (s : Coord N) (l : List (Fin N)) (K : Fin N → ℕ → ℕ → ℂ) (a : ℂ)
    (x : Field N) : applyAxisList s l K (fun g => a * x g) =
      fun g => a * applyAxisList s l K x g := by
  simpa using applyAxisList_linear s l K a 0 x x

/-- Only in-range values on the listed axes matter. -/
lemma applyAxisList_congr (s : Coord N) (l : List (Fin N)) (K : Fin N → ℕ → ℕ → ℂ) (x y : Field N)
    (g : Coord N) (hg : ∀ a ∈ l, g a < s a)
    (h : ∀ g', (∀ a ∈ l, g' a < s a) → (∀ a ∉ l, g' a = g a) → x g' = y g') :
    applyAxisList s l K x g = applyAxisList s l K y g := by
  induction l generalizing g with
  | nil => exact h g (by simp) (by simp)
  | cons c l ih =>
    simp only [applyAxisList_cons, applyAxis]
    refine sum_congr rfl fun j hj => ?_
    congr 1
    refine ih _ (fun a ha => ?_) fun g' h1 h2 => h g' (fun a ha => ?_) fun a ha => ?_
    · by_cases e : a = c
      · subst e; simpa using hj
      · simpa [e] using hg a (by simp [ha])
    · by_cases m : a ∈ l
      · exact h1 a m
      · obtain rfl : a = c := by simpa [m] using ha
        rw [h2 a m]; simpa using hj
    · have ha : a ≠ c ∧ a ∉ l := by simpa using ha
      rw [h2 a ha.2]; simp [ha.1]

/-- A coordinate outside the list is a parameter. -/
lemma applyAxisList_update (s : Coord N) (l : List (Fin N)) (K : Fin N → ℕ → ℕ → ℂ) (x : Field N)
    (a : Fin N) (ha : a ∉ l) (j : ℕ) (g : Coord N) :
    applyAxisList s l K x (Function.update g a j) =
      applyAxisList s l K (fun g => x (Function.update g a j)) g := by
  induction l generalizing g with
  | nil => rfl
  | cons c l ih =>
    have h : a ≠ c ∧ a ∉ l := by simpa using ha
    simp only [applyAxisList_cons, applyAxis]
    refine sum_congr rfl fun k _ => ?_
    rw [Function.update_comm h.1, ih h.2, Function.update_of_ne h.1.symm]

lemma applyAxisList_sum {ι : Type} (s : Coord N) (l : List (Fin N)) (K : Fin N → ℕ → ℕ → ℂ)
    (R : Finset ι) (x : ι → Field N) : applyAxisList s l K (fun g => ∑ i ∈ R, x i g) =
      fun g => ∑ i ∈ R, applyAxisList s l K (x i) g := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    funext g
    simp only [applyAxisList_cons, ih, applyAxis, sum_mul]
    exact sum_comm

/-! ## One-dimensional kernels -/

lemma conj_dftKernel (n j k : ℕ) : starRingEnd ℂ (dftKernel n j k) =
    Complex.exp (((2 * Real.pi * (j * k : ℝ) / (n : ℝ) : ℝ) : ℂ) * Complex.I) := by
  rw [dftKernel, ← Complex.exp_conj]
  congr 1
  rw [map_mul, map_neg, Complex.conj_ofReal, Complex.conj_I, neg_mul_neg]

lemma dft_rows (n j m : ℕ) (hj : j < n) (hm : m < n) :
    ∑ k ∈ range n, dftKernel n j k * starRingEnd ℂ (dftKernel n m k) =
      if j = m then (n : ℂ) else 0 := by
  have e : ∀ k, dftKernel n j k * starRingEnd ℂ (dftKernel n m k) =
      Complex.exp (((2 * Real.pi * (((m : ℤ) - (j : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ) : ℝ) : ℂ) *
        Complex.I) := fun k => by
    rw [conj_dftKernel, dftKernel, ← Complex.exp_add]
    congr 1; push_cast; ring
  simp_rw [e]
  rw [sum_exp_two_pi_div n (by omega)]
  exact if_congr ((dvd_sub_iff_eq_of_lt hm hj).trans eq_comm) rfl rfl

lemma dftKernel_comm (n j k : ℕ) : dftKernel n j k = dftKernel n k j := by
  unfold dftKernel; rw [mul_comm (j : ℝ)]

lemma conj_rows (n j m : ℕ) (hj : j < n) (hm : m < n) :
    ∑ k ∈ range n, starRingEnd ℂ (dftKernel n j k) * dftKernel n m k =
      if j = m then (n : ℂ) else 0 := by
  simp_rw [mul_comm (starRingEnd ℂ _)]
  rw [dft_rows n m j hm hj]; exact if_congr eq_comm rfl rfl

lemma fourier_orthogonal (d : MathDir) (s : Coord N) (a : Fin N) (j m : ℕ) (hj : j < s a)
    (hm : m < s a) : ∑ k ∈ range (s a),
      fourierKernel d s a j k * fourierKernel d.flip s a k m =
        if j = m then (s a : ℂ) else 0 := by
  cases d <;> simp only [fourierKernel, MathDir.flip]
  · simp_rw [dftKernel_comm (s a) _ m]; exact dft_rows _ _ _ hj hm
  · simp_rw [dftKernel_comm (s a) _ m]; exact conj_rows _ _ _ hj hm

lemma fourier_rows (d : MathDir) (s : Coord N) (a : Fin N) (j m : ℕ) (hj : j < s a)
    (hm : m < s a) : ∑ k ∈ range (s a),
      fourierKernel d s a j k * starRingEnd ℂ (fourierKernel d s a m k) =
        if j = m then ((s a : ℝ) : ℂ) else 0 := by
  cases d <;> simp only [fourierKernel, Complex.conj_conj, Complex.ofReal_natCast]
  · exact dft_rows _ _ _ hj hm
  · exact conj_rows _ _ _ hj hm

/-- `cos + sin` written with the DFT kernel. -/
noncomputable def hartley (n j k : ℕ) : ℝ := (dftKernel n j k).re - (dftKernel n j k).im

private lemma hartley_eq (n j k : ℕ) : hartley n j k =
    Real.cos (2 * Real.pi * (j * k : ℝ) / n) + Real.sin (2 * Real.pi * (j * k : ℝ) / n) := by
  rw [hartley, dftKernel_eq_cos_sub_sin]
  simp only [Complex.sub_re, Complex.sub_im, Complex.re_ofReal_mul, Complex.im_ofReal_mul,
    Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
  ring

lemma hartley_rows (n j m : ℕ) (hj : j < n) (hm : m < n) :
    ∑ k ∈ range n, hartley n j k * hartley n k m = if j = m then (n : ℝ) else 0 := by
  have h := dht_involutive n (fun i => if i = j then 1 else 0) m hm
  simp only [dht, ← hartley_eq, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_range, hj,
    ite_true] at h
  rw [h]; simp [eq_comm]

end PencilSpec.Spec.Fft.TransformLaws.Kernels
