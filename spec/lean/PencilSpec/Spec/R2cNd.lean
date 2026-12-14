import PencilSpec.Spec.Fft

/-!
# R2C / C2R half-spectrum and N-dimensional axis separability

Extends `PencilSpec` with the parts of the FFTW contract that the 1-D C2C / R2R
specification does not state.

- Hermitian structure of the forward DFT of a real sequence
  (`dft_real_hermitian`, `dft_real_dc_im_zero`, `dft_real_nyquist_im_zero`) and
  the resulting exact inversion of the FFTW real transform pair
  (`c2r_r2c`), which holds for both even and odd lengths.
- Axis separability of a multidimensional transform built from arbitrary 1-D
  kernels: perpendicular axes commute (`applyAxis_comm`), a pair of axes is a
  tensor product (`applyAxis_eq_tensor_2d`), a single axis inverted against
  itself scales by the kernel orthogonality constant
  (`applyAxis_backward_forward`), and the same holds for a list of distinct
  axes (`applyAxis_list_backward_forward`).
-/

namespace PencilSpec.Spec.R2cNd

open PencilSpec.Spec.Fft

open Complex Real Finset

/-! ### R2C / C2R half-spectrum (FFTW conventions) -/

/-- Unnormalized real-to-complex transform of a real sequence of length `n`. -/
noncomputable def r2c (n : ℕ) (x : ℕ → ℝ) (k : ℕ) : ℂ :=
  dft n (fun j => (x j : ℂ)) k

/-- Hermitian extension of a reduced half-spectrum of length `n / 2 + 1` to
length `n`. Leaves DC (`k = 0`) and even-length Nyquist (`k = n / 2`)
untouched, so the result is conjugate-symmetric whenever those bins are real
(as for `r2c n x`). -/
noncomputable def c2rExtend (n : ℕ) (X : ℕ → ℂ) (k : ℕ) : ℂ :=
  if k < n / 2 + 1 then X k else starRingEnd ℂ (X (n - k))

/-- Backward (unnormalized inverse) transform kernel `exp(+2πi j k / n)`. -/
private noncomputable def c2rKernel (n j k : ℕ) : ℂ :=
  Complex.exp (((2 * Real.pi * (j * k : ℝ) / (n : ℝ) : ℝ) : ℂ) * Complex.I)

/-- Unnormalized complex-to-real transform: the real part of the inverse DFT of
the Hermitian extension of a reduced half-spectrum. -/
noncomputable def c2r (n : ℕ) (X : ℕ → ℂ) (j : ℕ) : ℝ :=
  (∑ k ∈ Finset.range n,
    c2rExtend n X k *
      Complex.exp (((2 * Real.pi * (j * k : ℝ) / (n : ℝ) : ℝ) : ℂ) * Complex.I)).re

/-! #### Hermitian structure of the real-input spectrum -/

/-- Conjugating the forward kernel is the same as replacing the frequency `k` by
`n - k`. -/
private lemma dftKernel_conj (n p k : ℕ) (hn : 0 < n) (hk : k ≤ n) :
    dftKernel n p (n - k) = starRingEnd ℂ (dftKernel n p k) := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  rw [dftKernel_eq_cos_sub_sin, dftKernel_eq_cos_sub_sin]
  have hcast : ((n - k : ℕ) : ℝ) = (n : ℝ) - (k : ℝ) := Nat.cast_sub hk
  have hangle :
      2 * Real.pi * ((p : ℝ) * ((n - k : ℕ) : ℝ)) / (n : ℝ) =
        -(2 * Real.pi * ((p : ℝ) * (k : ℝ)) / (n : ℝ)) + (p : ℤ) * (2 * Real.pi) := by
    rw [hcast]
    field_simp [hn0]
    push_cast
    ring
  rw [hangle, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi, Real.cos_neg,
    Real.sin_neg]
  simp only [map_sub, map_mul, Complex.conj_ofReal, Complex.conj_I, Complex.ofReal_neg]
  ring

set_option linter.unusedVariables false in
/-- The forward DFT of a real sequence is Hermitian: the coefficient at `n - k`
is the conjugate of the coefficient at `k`. -/
theorem dft_real_hermitian (n : ℕ) (x : ℕ → ℝ) (k : ℕ) (hn : 0 < n) (hk0 : 0 < k)
    (hkn : k < n) :
    dft n (fun j => (x j : ℂ)) (n - k) = starRingEnd ℂ (dft n (fun j => (x j : ℂ)) k) := by
  simp only [dft]
  rw [map_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [dftKernel_conj n p k hn (le_of_lt hkn), map_mul, Complex.conj_ofReal]

/-- The DC coefficient of the forward DFT of a real sequence is real. -/
theorem dft_real_dc_im_zero (n : ℕ) (x : ℕ → ℝ) :
    (dft n (fun j => (x j : ℂ)) 0).im = 0 := by
  have hk : ∀ p : ℕ, dftKernel n p 0 = 1 := by
    intro p
    simp [dftKernel]
  have h : dft n (fun j => (x j : ℂ)) 0 = ((∑ j ∈ Finset.range n, x j : ℝ) : ℂ) := by
    simp only [dft, hk, mul_one]
    push_cast
    rfl
  rw [h, Complex.ofReal_im]

/-- The Nyquist coefficient of the forward DFT of a real sequence of even length
is real. -/
theorem dft_real_nyquist_im_zero (n : ℕ) (x : ℕ → ℝ) (heven : 2 ∣ n) :
    (dft n (fun j => (x j : ℂ)) (n / 2)).im = 0 := by
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · subst h0
    simp [dft]
  · have h2 : 2 ≤ n := by omega
    have hk0 : 0 < n / 2 := by omega
    have hkn : n / 2 < n := by omega
    have h := dft_real_hermitian n x (n / 2) hpos hk0 hkn
    rw [show n - n / 2 = n / 2 by omega] at h
    have him := congr_arg Complex.im h
    simp only [Complex.conj_im] at him
    linarith

/-! #### Exact inversion of the real transform pair -/

/-- Orthogonality of the backward kernel over a full length-`n` period. -/
private lemma sum_exp_two_pi_div (N : ℕ) (hN : 0 < N) (d : ℤ) :
    ∑ k ∈ Finset.range N,
        Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
      if (N : ℤ) ∣ d then (N : ℂ) else 0 := by
  set ω : ℂ := Complex.exp (((2 * Real.pi * (d : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I)
  have hterm : ∀ k : ℕ,
      Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
        ω ^ k := by
    intro k
    rw [← Complex.exp_natCast_mul]
    congr 1
    push_cast
    ring
  simp_rw [hterm]
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  by_cases hdvd : (N : ℤ) ∣ d
  · simp only [hdvd, ↓reduceIte]
    rcases hdvd with ⟨q, rfl⟩
    have hω : ω = 1 := by
      dsimp [ω]
      have harg :
          ((2 * Real.pi * ((N * q : ℤ) : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I =
            (q : ℤ) * (2 * Real.pi * Complex.I) := by
        push_cast
        have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
        field_simp [hNc]
      rw [harg, Complex.exp_int_mul_two_pi_mul_I]
    simp [hω]
  · simp only [hdvd, ↓reduceIte]
    have hω_ne : ω ≠ 1 := by
      intro hEq
      rw [Complex.exp_eq_one_iff] at hEq
      rcases hEq with ⟨q, hq⟩
      have hre : 2 * Real.pi * (d : ℝ) / (N : ℝ) = (q : ℝ) * (2 * Real.pi) := by
        have him := congr_arg Complex.im hq
        simp only [Complex.mul_im, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
          Complex.I_re, Complex.I_im, Complex.intCast_re, Complex.intCast_im,
          Complex.re_ofNat, Complex.im_ofNat] at him
        linarith
      have hpi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
      have hd_eq : (d : ℝ) = ((N : ℤ) * q : ℤ) := by
        have h1 : (d : ℝ) / (N : ℝ) = (q : ℝ) := by
          have h2 : (2 * Real.pi) * ((d : ℝ) / (N : ℝ)) = (2 * Real.pi) * (q : ℝ) := by
            rw [← mul_div_assoc]; linarith
          exact mul_left_cancel₀ hpi h2
        push_cast
        field_simp [hN0] at h1
        linarith
      exact hdvd ⟨q, Int.cast_injective (α := ℝ) hd_eq⟩
    have hpow : ω ^ N = 1 := by
      dsimp [ω]
      rw [← Complex.exp_natCast_mul]
      have harg :
          (N : ℂ) * (((2 * Real.pi * (d : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
            (d : ℤ) * (2 * Real.pi * Complex.I) := by
        push_cast
        have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
        field_simp [hNc]
      rw [harg, Complex.exp_int_mul_two_pi_mul_I]
    have hgeom : (∑ k ∈ Finset.range N, ω ^ k) * (ω - 1) = ω ^ N - 1 := geom_sum_mul ω N
    rw [hpow, sub_self] at hgeom
    exact (mul_eq_zero.mp hgeom).resolve_right (sub_ne_zero.mpr hω_ne)

/-- `n` divides the difference of two coefficients in `[0, n)` only when they
coincide. -/
private lemma dvd_iff_eq_of_lt {n j p : ℕ} (hj : j < n) (hp : p < n) :
    ((n : ℤ) ∣ ((j : ℤ) - (p : ℤ))) ↔ j = p := by
  constructor
  · rintro ⟨q, hq⟩
    have hq0 : q = 0 := by nlinarith
    subst hq0
    simp at hq
    omega
  · rintro rfl
    simp

/-- Combining a forward kernel with a backward kernel gives the backward kernel
of the difference frequency. -/
private lemma dftKernel_mul_c2rKernel (n p j k : ℕ) (hn : 0 < n) :
    dftKernel n p k * c2rKernel n j k =
      Complex.exp
        (((2 * Real.pi * (((j : ℤ) - (p : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ) : ℝ) : ℂ) *
          Complex.I) := by
  rw [dftKernel, c2rKernel, ← Complex.exp_add]
  congr 1
  have hn0 : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  push_cast
  field_simp [hn0]
  ring

/-- The backward transform inverts the unnormalized forward DFT up to the
factor `n`. -/
private lemma dft_backward (n : ℕ) (hn : 0 < n) (e : ℕ → ℂ) (j : ℕ) (hj : j < n) :
    ∑ k ∈ Finset.range n, dft n e k * c2rKernel n j k = (n : ℂ) * e j := by
  calc ∑ k ∈ Finset.range n, dft n e k * c2rKernel n j k
      = ∑ k ∈ Finset.range n,
          (∑ p ∈ Finset.range n, e p * dftKernel n p k) * c2rKernel n j k := rfl
    _ = ∑ k ∈ Finset.range n, ∑ p ∈ Finset.range n,
          e p * (dftKernel n p k * c2rKernel n j k) := by
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun p _ => by ring
    _ = ∑ p ∈ Finset.range n, ∑ k ∈ Finset.range n,
          e p * (dftKernel n p k * c2rKernel n j k) := Finset.sum_comm
    _ = ∑ p ∈ Finset.range n, e p * (if j = p then (n : ℂ) else 0) := by
        refine Finset.sum_congr rfl fun p hp => ?_
        rw [← Finset.mul_sum]
        congr 1
        simp_rw [dftKernel_mul_c2rKernel n p j _ hn]
        rw [sum_exp_two_pi_div n hn ((j : ℤ) - (p : ℤ))]
        exact if_congr (dvd_iff_eq_of_lt (n := n) hj (Finset.mem_range.mp hp)) rfl rfl
    _ = (n : ℂ) * e j := by
        simp only [mul_ite, mul_zero]
        rw [Finset.sum_ite_eq]
        simp [hj]
        ring

/-- The Hermitian extension of the reduced spectrum of a real sequence reproduces
the full forward spectrum. -/
private lemma c2rExtend_r2c (n : ℕ) (x : ℕ → ℝ) (hn : 0 < n) {k : ℕ} (hk : k < n) :
    c2rExtend n (r2c n x) k = dft n (fun j => (x j : ℂ)) k := by
  unfold c2rExtend r2c
  split_ifs with hlt
  · rfl
  · have hpos : 0 < n - k := by omega
    have hlt' : n - k < n := by omega
    rw [← dft_real_hermitian n x (n - k) hn hpos hlt']
    rw [show n - (n - k) = k by omega]

/-- Exact inversion of the FFTW real transform pair for every length `n > 0`
(even or odd) and every in-range output index. -/
theorem c2r_r2c (n : ℕ) (x : ℕ → ℝ) (j : ℕ) (hn : 0 < n) (hj : j < n) :
    c2r n (r2c n x) j = (n : ℝ) * x j := by
  unfold c2r
  show (∑ k ∈ Finset.range n, c2rExtend n (r2c n x) k * c2rKernel n j k).re = (n : ℝ) * x j
  rw [Finset.sum_congr rfl fun k hk => by
    rw [c2rExtend_r2c n x hn (Finset.mem_range.mp hk)]]
  rw [dft_backward n hn (fun p => (x p : ℂ)) j hj]
  simp only [Complex.mul_re, Complex.natCast_re, Complex.natCast_im, Complex.ofReal_re,
    Complex.ofReal_im, mul_zero, sub_zero]

/-! ### N-dimensional axis separability -/

/-- Apply a single 1-D transform along axis `a`, using the 1-D kernel `K`. -/
noncomputable def applyAxis {N : ℕ} (s : Fin N → ℕ) (a : Fin N) (K : ℕ → ℕ → ℂ)
    (f : (Fin N → ℕ) → ℂ) (coord : Fin N → ℕ) : ℂ :=
  ∑ j ∈ Finset.range (s a), f (Function.update coord a j) * K j (coord a)

/-- Two perpendicular axes form a tensor product of their 1-D kernels. -/
theorem applyAxis_eq_tensor_2d {N : ℕ} (s : Fin N → ℕ) (a b : Fin N) (hab : a ≠ b)
    (K₁ K₂ : ℕ → ℕ → ℂ) (f : (Fin N → ℕ) → ℂ) (coord : Fin N → ℕ) :
    applyAxis s a K₁ (applyAxis s b K₂ f) coord =
      ∑ j₁ ∈ Finset.range (s a), ∑ j₂ ∈ Finset.range (s b),
        f (Function.update (Function.update coord a j₁) b j₂) *
          (K₁ j₁ (coord a) * K₂ j₂ (coord b)) := by
  unfold applyAxis
  refine Finset.sum_congr rfl fun j₁ _ => ?_
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j₂ _ => ?_
  rw [Function.update_of_ne (Ne.symm hab) j₁ coord]
  ring

/-- Perpendicular axes commute. -/
theorem applyAxis_comm {N : ℕ} (s : Fin N → ℕ) (a b : Fin N) (hab : a ≠ b)
    (K₁ K₂ : ℕ → ℕ → ℂ) (f : (Fin N → ℕ) → ℂ) (coord : Fin N → ℕ) :
    applyAxis s a K₁ (applyAxis s b K₂ f) coord =
      applyAxis s b K₂ (applyAxis s a K₁ f) coord := by
  rw [applyAxis_eq_tensor_2d s a b hab, applyAxis_eq_tensor_2d s b a (Ne.symm hab)]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j₂ _ => Finset.sum_congr rfl fun j₁ _ => ?_
  rw [Function.update_comm hab j₁ j₂ coord]
  ring

/-- A single axis, transformed forward and then backward with a kernel pair that
is orthogonal up to the constant `c`, scales the input by `c`. -/
theorem applyAxis_backward_forward {N : ℕ} (s : Fin N → ℕ) (a : Fin N)
    (Kf Kb : ℕ → ℕ → ℂ) (c : ℂ)
    (horth : ∀ j m, j < s a → m < s a →
      ∑ k ∈ Finset.range (s a), Kf j k * Kb k m = if j = m then c else 0)
    (f : (Fin N → ℕ) → ℂ) (coord : Fin N → ℕ) (hcoord : coord a < s a) :
    applyAxis s a Kb (applyAxis s a Kf f) coord = c * f coord := by
  unfold applyAxis
  simp only [Function.update_self, Function.update_idem]
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  have hstep : ∀ j ∈ Finset.range (s a),
      ∑ m ∈ Finset.range (s a),
          f (Function.update coord a j) * Kf j m * Kb m (coord a) =
        f (Function.update coord a j) * (if j = coord a then c else 0) := by
    intro j hj
    have horth' :
        ∑ m ∈ Finset.range (s a), Kf j m * Kb m (coord a) =
          if j = coord a then c else 0 :=
      horth j (coord a) (Finset.mem_range.mp hj) hcoord
    calc ∑ m ∈ Finset.range (s a),
          f (Function.update coord a j) * Kf j m * Kb m (coord a)
        = f (Function.update coord a j) *
            ∑ m ∈ Finset.range (s a), Kf j m * Kb m (coord a) := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun m _ => by ring
      _ = f (Function.update coord a j) * (if j = coord a then c else 0) := by rw [horth']
  rw [Finset.sum_congr rfl hstep]
  simp only [mul_ite, mul_zero]
  rw [Finset.sum_ite_eq']
  simp [hcoord]
  ring

/-- Apply a per-axis kernel `K a` along every axis of `axes`, first axis outermost. -/
noncomputable def applyAxisList {N : ℕ} (s : Fin N → ℕ) (axes : List (Fin N))
    (K : Fin N → ℕ → ℕ → ℂ) (f : (Fin N → ℕ) → ℂ) : (Fin N → ℕ) → ℂ :=
  axes.foldr (fun a g => applyAxis s a (K a) g) f

/-- Unfold one axis of a per-axis transform list. -/
private lemma applyAxisList_cons {N : ℕ} (s : Fin N → ℕ) (a : Fin N) (rest : List (Fin N))
    (K : Fin N → ℕ → ℕ → ℂ) (g : (Fin N → ℕ) → ℂ) :
    applyAxisList s (a :: rest) K g = applyAxis s a (K a) (applyAxisList s rest K g) := rfl

/-- A transform along an axis outside a list commutes with the whole list. -/
private lemma applyAxisList_applyAxis_comm {N : ℕ} (s : Fin N → ℕ) (axes : List (Fin N))
    (a : Fin N) (ha : a ∉ axes) (Kf : ℕ → ℕ → ℂ) (K : Fin N → ℕ → ℕ → ℂ)
    (g : (Fin N → ℕ) → ℂ) :
    applyAxisList s axes K (applyAxis s a Kf g) =
      applyAxis s a Kf (applyAxisList s axes K g) := by
  induction axes with
  | nil => rfl
  | cons b rest ih =>
    have hane : a ≠ b := by
      intro h
      exact ha (h ▸ List.mem_cons_self ..)
    have har : a ∉ rest := fun h => ha (List.mem_cons_of_mem b h)
    rw [applyAxisList_cons, applyAxisList_cons, ih har]
    funext coord
    exact applyAxis_comm s b a (Ne.symm hane) (K b) Kf (applyAxisList s rest K g) coord

/-- A forward transform along a list of distinct axes, followed by the matching
backward transform in the same order, scales the input by the product of the
per-axis orthogonality constants. -/
theorem applyAxis_list_backward_forward {N : ℕ} (s : Fin N → ℕ) (axes : List (Fin N))
    (hnd : axes.Nodup) (Kf Kb : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℂ)
    (horth : ∀ a ∈ axes, ∀ j m, j < s a → m < s a →
      ∑ k ∈ Finset.range (s a), Kf a j k * Kb a k m = if j = m then c a else 0)
    (f : (Fin N → ℕ) → ℂ) (coord : Fin N → ℕ) (hcoord : ∀ a ∈ axes, coord a < s a) :
    applyAxisList s axes Kb (applyAxisList s axes Kf f) coord =
      (axes.map c).prod * f coord := by
  induction axes with
  | nil => simp [applyAxisList]
  | cons a rest ih =>
    obtain ⟨ha, hnd'⟩ := List.nodup_cons.mp hnd
    rw [applyAxisList_cons, applyAxisList_cons, List.map_cons, List.prod_cons]
    rw [applyAxisList_applyAxis_comm s rest a ha (Kf a) Kb]
    have horth_a : ∀ j m, j < s a → m < s a →
        ∑ k ∈ Finset.range (s a), Kf a j k * Kb a k m = if j = m then c a else 0 :=
      horth a (List.mem_cons_self ..)
    rw [applyAxis_backward_forward s a (Kf a) (Kb a) (c a) horth_a _ coord
      (hcoord a (List.mem_cons_self ..))]
    rw [ih hnd' (fun b hb => horth b (List.mem_cons_of_mem a hb))
      (fun b hb => hcoord b (List.mem_cons_of_mem a hb))]
    ring

end PencilSpec.Spec.R2cNd
