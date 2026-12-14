import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle

/-!
# Implementation-independent FFT / R2R / DHT specification

Defines the exact mathematical contracts (FFTW conventions):
- Unnormalized forward complex DFT (`dft`)
- Unnormalized Discrete Hartley Transform (`dht`) and its self-inversion
  (`dht_involutive`)
- The 8 unnormalized real-to-real transforms DCT-I..IV and DST-I..IV (`r2r`,
  `r2rReal`), their valid lengths (`R2rKind.ValidLen`), paired backward kinds
  (`R2rKind.backwardKind`), forward/backward composition factors
  (`R2rKind.normalizationFactor`), real/imaginary independence (`r2r_re`,
  `r2r_im`), and paired inversion (`r2rReal_backward_forward`,
  `r2r_backward_forward`).

This module knows nothing about any Rust crate, FFT backend, or reduction
algorithm. Algorithm-specific conformance proofs live under
`PencilSpec/Reductions/`.
-/

namespace PencilSpec.Spec.Fft


open Complex Real Finset

/-- Forward complex DFT kernel `exp(-2π i p m / L)`. -/
noncomputable def dftKernel (L p m : ℕ) : ℂ :=
  Complex.exp (-((2 * Real.pi * (p * m : ℝ) / (L : ℝ) : ℝ) : ℂ) * Complex.I)

/-- Unnormalized forward complex DFT of length `L`. -/
noncomputable def dft (L : ℕ) (e : ℕ → ℂ) (m : ℕ) : ℂ :=
  ∑ p ∈ Finset.range L, e p * dftKernel L p m

lemma dftKernel_eq_cos_sub_sin (L p m : ℕ) :
    dftKernel L p m =
      ↑(Real.cos (2 * Real.pi * (p * m : ℝ) / (L : ℝ))) -
        ↑(Real.sin (2 * Real.pi * (p * m : ℝ) / (L : ℝ))) * Complex.I := by
  unfold dftKernel
  have h :
      -((2 * Real.pi * (p * m : ℝ) / (L : ℝ) : ℝ) : ℂ) * Complex.I =
        ((-(2 * Real.pi * (p * m : ℝ) / (L : ℝ)) : ℝ) : ℂ) * Complex.I := by
    simp
  rw [h, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin,
      Real.cos_neg, Real.sin_neg, Complex.ofReal_neg]
  ring

/-- Unnormalized FFTW-compatible Discrete Hartley Transform of a real sequence. -/
noncomputable def dht (n : ℕ) (x : ℕ → ℝ) (k : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n,
    x j * (Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) +
           Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ)))

/-- The eight FFTW-compatible one-dimensional real-to-real transform kinds. -/
inductive R2rKind
  | dctI | dctII | dctIII | dctIV
  | dstI | dstII | dstIII | dstIV
  deriving DecidableEq, Repr

/-- Valid line-length precondition (`n ≥ 2` for DCT-I, `n ≥ 1` otherwise). -/
def R2rKind.ValidLen : R2rKind → ℕ → Prop
  | .dctI, n => 2 ≤ n
  | _, n => 1 ≤ n

/-- Paired backward transform kind (FFTW convention). -/
def R2rKind.backwardKind : R2rKind → R2rKind
  | .dctI => .dctI
  | .dctII => .dctIII
  | .dctIII => .dctII
  | .dctIV => .dctIV
  | .dstI => .dstI
  | .dstII => .dstIII
  | .dstIII => .dstII
  | .dstIV => .dstIV

/-- Logical forward/backward composition factor (FFTW convention). -/
def R2rKind.normalizationFactor : R2rKind → ℕ → ℕ
  | .dctI, n => 2 * (n - 1)
  | .dstI, n => 2 * (n + 1)
  | _, n => 2 * n

lemma R2rKind.backwardKind_involutive (kind : R2rKind) :
    kind.backwardKind.backwardKind = kind := by
  cases kind <;> rfl

lemma R2rKind.normalizationFactor_backwardKind (kind : R2rKind) (n : ℕ) :
    kind.backwardKind.normalizationFactor n = kind.normalizationFactor n := by
  cases kind <;> rfl

/-- Real kernel coefficient for each FFTW-compatible R2R transform kind. -/
noncomputable def r2rCoeff (kind : R2rKind) (n j k : ℕ) : ℝ :=
  match kind with
  | .dctI =>
      if j = 0 then 1
      else if j = n - 1 then (-1 : ℝ) ^ k
      else 2 * Real.cos (Real.pi * (j : ℝ) * (k : ℝ) / ((n - 1 : ℕ) : ℝ))
  | .dctII =>
      2 * Real.cos (Real.pi * ((j : ℝ) + 1 / 2) * (k : ℝ) / (n : ℝ))
  | .dctIII =>
      if j = 0 then 1
      else 2 * Real.cos (Real.pi * (j : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ))
  | .dctIV =>
      2 * Real.cos (Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ))
  | .dstI =>
      2 * Real.sin (Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1) / ((n + 1 : ℕ) : ℝ))
  | .dstII =>
      2 * Real.sin (Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1) / (n : ℝ))
  | .dstIII =>
      if j = n - 1 then (-1 : ℝ) ^ k
      else 2 * Real.sin (Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ))
  | .dstIV =>
      2 * Real.sin (Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ))

/-- Unnormalized FFTW-compatible R2R transform on a real sequence. -/
noncomputable def r2rReal (kind : R2rKind) (n : ℕ) (x : ℕ → ℝ) (k : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, x j * r2rCoeff kind n j k

/-- Unnormalized FFTW-compatible R2R transform on a complex sequence
(transforming real and imaginary components independently). -/
noncomputable def r2r (kind : R2rKind) (n : ℕ) (x : ℕ → ℂ) (k : ℕ) : ℂ :=
  ∑ j ∈ Finset.range n, x j * ↑(r2rCoeff kind n j k)

lemma r2r_re (kind : R2rKind) (n : ℕ) (x : ℕ → ℂ) (k : ℕ) :
    (r2r kind n x k).re = r2rReal kind n (fun j => (x j).re) k := by
  simp only [r2r, r2rReal, Complex.re_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, mul_zero, sub_zero]

lemma r2r_im (kind : R2rKind) (n : ℕ) (x : ℕ → ℂ) (k : ℕ) :
    (r2r kind n x k).im = r2rReal kind n (fun j => (x j).im) k := by
  simp only [r2r, r2rReal, Complex.im_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, mul_zero, zero_add]

/-! ### Orthogonality primitives for inversion theorems -/

private lemma exp_ofReal_mul_I_re (θ : ℝ) :
    (Complex.exp ((θ : ℂ) * Complex.I)).re = Real.cos θ := by
  rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
  simp only [Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
    Complex.I_re, Complex.I_im]
  ring

private lemma exp_ofReal_mul_I_im (θ : ℝ) :
    (Complex.exp ((θ : ℂ) * Complex.I)).im = Real.sin θ := by
  rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
  simp only [Complex.add_im, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
    Complex.I_re, Complex.I_im]
  ring

private lemma sum_exp_two_pi_div (N : ℕ) (hN : 0 < N) (d : ℤ) :
    ∑ k ∈ Finset.range N,
        Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
      if (N : ℤ) ∣ d then (N : ℂ) else 0 := by
  set ω : ℂ := Complex.exp (((2 * Real.pi * (d : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I)
  have hterm : ∀ k : ℕ,
      Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) = ω ^ k := by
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

private lemma sum_cos_two_pi_div (N : ℕ) (hN : 0 < N) (d : ℤ) :
    ∑ k ∈ Finset.range N, Real.cos (2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ)) =
      if (N : ℤ) ∣ d then (N : ℝ) else 0 := by
  have h := congr_arg Complex.re (sum_exp_two_pi_div N hN d)
  rw [Complex.re_sum] at h
  simp_rw [exp_ofReal_mul_I_re] at h
  rw [h]
  split_ifs <;> simp

private lemma sum_sin_two_pi_div (N : ℕ) (hN : 0 < N) (d : ℤ) :
    ∑ k ∈ Finset.range N, Real.sin (2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ)) = 0 := by
  have h := congr_arg Complex.im (sum_exp_two_pi_div N hN d)
  rw [Complex.im_sum] at h
  simp_rw [exp_ofReal_mul_I_im] at h
  rw [h]
  split_ifs <;> simp

/-- Closed-form orthogonality identity 1:
`1 + (-1)^d + 2 * ∑_{k=1}^{N-1} cos(π d k / N) = if 2N ∣ d then 2N else 0`. -/
private lemma sum_cos_pi_div_closed (N : ℕ) (hN : 0 < N) (d : ℤ) :
    1 + (-1 : ℝ) ^ d +
        2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ)) =
      if ((2 * N : ℕ) : ℤ) ∣ d then ((2 * N : ℕ) : ℝ) else 0 := by
  have hfull := sum_cos_two_pi_div (2 * N) (by omega) d
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hsimp : ∀ k : ℕ,
      Real.cos (2 * Real.pi * (d : ℝ) * (k : ℝ) / ((2 * N : ℕ) : ℝ)) =
        Real.cos (Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ)) := by
    intro k
    congr 1
    push_cast
    field_simp [hN0]
  simp_rw [hsimp] at hfull
  rw [← hfull]
  have hsplit :
      Finset.range (2 * N) =
        insert 0 (insert N (Finset.Ico 1 N ∪ Finset.Ico (N + 1) (2 * N))) := by
    ext k
    simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_union, Finset.mem_Ico]
    omega
  rw [hsplit, Finset.sum_insert, Finset.sum_insert, Finset.sum_union]
  · have hzero : Real.cos (Real.pi * (d : ℝ) * ((0 : ℕ) : ℝ) / (N : ℝ)) = 1 := by simp
    have hmid : Real.cos (Real.pi * (d : ℝ) * (N : ℝ) / (N : ℝ)) = (-1 : ℝ) ^ d := by
      have harg : Real.pi * (d : ℝ) * (N : ℝ) / (N : ℝ) = (d : ℝ) * Real.pi := by
        field_simp [hN0]
      rw [harg, Real.cos_int_mul_pi]
    have hmir :
        ∑ k ∈ Finset.Ico (N + 1) (2 * N), Real.cos (Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ)) =
          ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ)) := by
      refine Finset.sum_nbij (fun k => 2 * N - k) ?_ ?_ ?_ ?_
      · intro k hk; simp only [Finset.mem_Ico] at hk ⊢; omega
      · intro a ha b hb hEq; simp only [Finset.mem_coe, Finset.mem_Ico] at ha hb; dsimp only at hEq; omega
      · intro k hk
        simp only [Finset.mem_coe, Finset.mem_Ico] at hk
        refine ⟨2 * N - k, ?_, ?_⟩
        · simp only [Finset.mem_coe, Finset.mem_Ico]; omega
        · dsimp only; omega
      · intro k hk
        simp only [Finset.mem_Ico] at hk
        have hcast : ((2 * N - k : ℕ) : ℝ) = 2 * (N : ℝ) - (k : ℝ) := by
          rw [Nat.cast_sub (by omega)]
          push_cast
          ring
        have harg :
            Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ) =
              -(Real.pi * (d : ℝ) * ((2 * N - k : ℕ) : ℝ) / (N : ℝ)) + d * (2 * Real.pi) := by
          rw [hcast]
          field_simp [hN0]
          ring
        rw [harg, Real.cos_add_int_mul_two_pi, Real.cos_neg]
    rw [hzero, hmid, hmir]
    ring
  · rw [Finset.disjoint_left]
    intro k hk1 hk2
    simp only [Finset.mem_Ico] at hk1 hk2
    omega
  · simp only [Finset.mem_union, Finset.mem_Ico]; omega
  · simp only [Finset.mem_insert, Finset.mem_union, Finset.mem_Ico]; omega

/-- Closed-form orthogonality identity 2 (half-integer grid `k + 1/2`):
for `|d| < 2N`, `2 * ∑_{k=0}^{N-1} cos(π d (k + 1/2) / N) = if d = 0 then 2N else 0`. -/
private lemma two_mul_sum_cos_half_small (N : ℕ) (hN : 0 < N) (d : ℤ)
    (hlo : -(2 * (N : ℤ)) < d) (hhi : d < 2 * (N : ℤ)) :
    2 * ∑ k ∈ Finset.range N, Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) =
      if d = 0 then ((2 * N : ℕ) : ℝ) else 0 := by
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  by_cases hd0 : d = 0
  · subst hd0; simp
  · simp only [hd0, ↓reduceIte]
    have hndvd : ¬ ((2 * N : ℕ) : ℤ) ∣ d := by
      rintro ⟨q, hq⟩
      push_cast at hq
      have : q = 0 := by nlinarith
      subst this
      simp at hq
      exact hd0 hq
    have hexp := sum_exp_two_pi_div (2 * N) (by omega) d
    simp only [hndvd, ↓reduceIte] at hexp
    have hshift :
        Complex.exp (((Real.pi * (d : ℝ) / (2 * (N : ℝ)) : ℝ) : ℂ) * Complex.I) *
          ∑ k ∈ Finset.range (2 * N),
            Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / ((2 * N : ℕ) : ℝ) : ℝ) : ℂ) *
              Complex.I) = 0 := by
      rw [hexp, mul_zero]
    rw [Finset.mul_sum] at hshift
    have hre := congr_arg Complex.re hshift
    rw [Complex.re_sum, Complex.zero_re] at hre
    have hterm : ∀ k : ℕ,
        (Complex.exp (((Real.pi * (d : ℝ) / (2 * (N : ℝ)) : ℝ) : ℂ) * Complex.I) *
          Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / ((2 * N : ℕ) : ℝ) : ℝ) : ℂ) *
            Complex.I)).re =
          Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) := by
      intro k
      rw [← Complex.exp_add]
      have harg :
          ((Real.pi * (d : ℝ) / (2 * (N : ℝ)) : ℝ) : ℂ) * Complex.I +
            ((2 * Real.pi * (d : ℝ) * (k : ℝ) / ((2 * N : ℕ) : ℝ) : ℝ) : ℂ) * Complex.I =
              ((Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ) : ℝ) : ℂ) * Complex.I := by
        push_cast
        have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
        field_simp [hNc]
        ring
      rw [harg, exp_ofReal_mul_I_re]
    simp_rw [hterm] at hre
    have hsplit : Finset.range (2 * N) = Finset.range N ∪ Finset.Ico N (2 * N) := by
      ext k; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
    rw [hsplit, Finset.sum_union] at hre
    · have hmir :
          ∑ k ∈ Finset.Ico N (2 * N),
              Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) =
            ∑ k ∈ Finset.range N,
              Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) := by
        refine Finset.sum_nbij (fun k => 2 * N - 1 - k) ?_ ?_ ?_ ?_
        · intro k hk; simp only [Finset.mem_Ico, Finset.mem_range] at hk ⊢; omega
        · intro a ha b hb hEq; simp only [Finset.mem_coe, Finset.mem_Ico] at ha hb; dsimp only at hEq; omega
        · intro k hk
          simp only [Finset.mem_coe, Finset.mem_range] at hk
          refine ⟨2 * N - 1 - k, ?_, ?_⟩
          · simp only [Finset.mem_coe, Finset.mem_Ico]; omega
          · dsimp only; omega
        · intro k hk
          simp only [Finset.mem_Ico] at hk
          have hcast : ((2 * N - 1 - k : ℕ) : ℝ) = 2 * (N : ℝ) - 1 - (k : ℝ) := by
            rw [Nat.cast_sub (by omega), Nat.cast_sub (by omega)]
            push_cast
            ring
          have harg :
              Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ) =
                -(Real.pi * (d : ℝ) * (((2 * N - 1 - k : ℕ) : ℝ) + 1 / 2) / (N : ℝ)) +
                  d * (2 * Real.pi) := by
            rw [hcast]
            field_simp [hN0]
            ring
          rw [harg, Real.cos_add_int_mul_two_pi, Real.cos_neg]
      linarith
    · rw [Finset.disjoint_left]
      intro k hk1 hk2
      simp only [Finset.mem_range, Finset.mem_Ico] at hk1 hk2
      omega

/-- Special `d = 2N` boundary case of the half-integer cosine sum (used by DST-II ∘ DST-III). -/
private lemma two_mul_sum_cos_half_two_N (N : ℕ) (hN : 0 < N) :
    2 * ∑ k ∈ Finset.range N,
        Real.cos (Real.pi * ((2 * N : ℕ) : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) =
      -((2 * N : ℕ) : ℝ) := by
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hterm : ∀ k : ℕ,
      Real.cos (Real.pi * ((2 * N : ℕ) : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) = -1 := by
    intro k
    have harg :
        Real.pi * ((2 * N : ℕ) : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ) =
          Real.pi + (k : ℤ) * (2 * Real.pi) := by
      push_cast
      field_simp [hN0]
      ring
    rw [harg, Real.cos_add_int_mul_two_pi, Real.cos_pi]
  simp_rw [hterm]
  simp

/-! ### DHT self-inversion -/

/-- The FFTW-compatible Discrete Hartley Transform is self-paired with factor `n`:
`dht n (dht n x) m = n * x m` for all `m < n`. -/
theorem dht_involutive (n : ℕ) (x : ℕ → ℝ) (m : ℕ) (hm : m < n) :
    dht n (dht n x) m = (n : ℝ) * x m := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le m) hm
  unfold dht
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  have hinner : ∀ j ∈ Finset.range n,
      ∑ k ∈ Finset.range n,
          x j * (Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) +
                 Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) *
                (Real.cos (2 * Real.pi * (k * m : ℝ) / (n : ℝ)) +
                 Real.sin (2 * Real.pi * (k * m : ℝ) / (n : ℝ))) =
        if j = m then (n : ℝ) * x j else 0 := by
    intro j hj
    rw [Finset.mem_range] at hj
    have hmul : ∀ k : ℕ,
        x j * (Real.cos (2 * Real.pi * (j * k : ℝ) / (n : ℝ)) +
               Real.sin (2 * Real.pi * (j * k : ℝ) / (n : ℝ))) *
              (Real.cos (2 * Real.pi * (k * m : ℝ) / (n : ℝ)) +
               Real.sin (2 * Real.pi * (k * m : ℝ) / (n : ℝ))) =
          x j * (Real.cos (2 * Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) +
                 Real.sin (2 * Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ))) := by
      intro k
      have hsub :
          2 * Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ) =
            2 * Real.pi * (j * k : ℝ) / (n : ℝ) - 2 * Real.pi * (k * m : ℝ) / (n : ℝ) := by
        push_cast; ring
      have hadd :
          2 * Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ) =
            2 * Real.pi * (j * k : ℝ) / (n : ℝ) + 2 * Real.pi * (k * m : ℝ) / (n : ℝ) := by
        push_cast; ring
      rw [hsub, hadd, Real.cos_sub, Real.sin_add]
      ring
    simp_rw [hmul, ← Finset.mul_sum, Finset.sum_add_distrib]
    rw [sum_cos_two_pi_div n hn ((j : ℤ) - (m : ℤ)),
        sum_sin_two_pi_div n hn ((j : ℤ) + (m : ℤ)), add_zero]
    have hdvd_iff : ((n : ℤ) ∣ ((j : ℤ) - (m : ℤ))) ↔ j = m := by
      constructor
      · rintro ⟨q, hq⟩
        have hq0 : q = 0 := by nlinarith
        subst hq0
        simp at hq
        omega
      · rintro rfl; simp
    by_cases hjm : j = m
    · subst hjm; simp; ring
    · simp only [mt hdvd_iff.mp hjm, hjm, ↓reduceIte, mul_zero]
  rw [Finset.sum_congr rfl hinner, Finset.sum_ite_eq']
  simp [hm]

/-! ### R2R paired inversion theorems (all 8 kinds) -/

private lemma two_cos_mul_cos (a b : ℝ) :
    2 * Real.cos a * (2 * Real.cos b) = 2 * Real.cos (a - b) + 2 * Real.cos (a + b) := by
  rw [Real.cos_sub, Real.cos_add]
  ring

private lemma two_sin_mul_sin (a b : ℝ) :
    2 * Real.sin a * (2 * Real.sin b) = 2 * Real.cos (a - b) - 2 * Real.cos (a + b) := by
  rw [Real.cos_sub, Real.cos_add]
  ring

private lemma zpow_neg_one_eq (a b : ℤ) (h : 2 ∣ (a - b)) :
    (-1 : ℝ) ^ a = (-1 : ℝ) ^ b := by
  rcases h with ⟨t, ht⟩
  have ha : a = b + 2 * t := by omega
  rw [ha, zpow_add₀ (by norm_num), zpow_mul]
  norm_num

private lemma zpow_neg_one_add_cancel (a b : ℤ) (h : 2 ∣ (a - b - 1)) :
    (-1 : ℝ) ^ a + (-1 : ℝ) ^ b = 0 := by
  rcases h with ⟨t, ht⟩
  have ha : a = b + 1 + 2 * t := by omega
  rw [ha, zpow_add₀ (by norm_num), zpow_add₀ (by norm_num), zpow_mul]
  norm_num

private lemma dvd_two_mul_iff_eq_of_lt {N j m : ℕ} (hj : j < N) (hm : m < N) :
    ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) - (m : ℤ)) ↔ j = m := by
  constructor
  · rintro ⟨q, hq⟩
    push_cast at hq
    have hq0 : q = 0 := by nlinarith
    subst hq0
    simp at hq
    omega
  · rintro rfl; simp

private lemma not_dvd_two_mul_of_pos_lt {N : ℕ} {d : ℤ} (hpos : 0 < d) (hlt : d < 2 * (N : ℤ)) :
    ¬ ((2 * N : ℕ) : ℤ) ∣ d := by
  rintro ⟨q, hq⟩
  push_cast at hq
  have : q ≤ 0 ∨ 1 ≤ q := by omega
  rcases this with h1 | h2 <;> nlinarith

private lemma r2r_kernel_dctI (n j m : ℕ) (hn : 2 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctI n j k * r2rCoeff .dctI n k m =
      if j = m then ((2 * (n - 1) : ℕ) : ℝ) else 0 := by
  set N := n - 1
  have hN : 0 < N := by omega
  have hsplit : Finset.range n = insert 0 (insert N (Finset.Ico 1 N)) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
  rw [hsplit, Finset.sum_insert, Finset.sum_insert]
  · have hN0 : N ≠ 0 := by omega
    by_cases hj0 : j = 0
    · subst hj0
      have h0 : r2rCoeff .dctI n 0 0 * r2rCoeff .dctI n 0 m = 1 := by simp [r2rCoeff]
      have hNterm : r2rCoeff .dctI n 0 N * r2rCoeff .dctI n N m = (-1 : ℝ) ^ (m : ℤ) := by
        simp [r2rCoeff, N, hN0]
      have hmid :
          ∑ k ∈ Finset.Ico 1 N, r2rCoeff .dctI n 0 k * r2rCoeff .dctI n k m =
            2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * ((m : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k hk => ?_
        rw [Finset.mem_Ico] at hk
        have hk0 : k ≠ 0 := by omega
        have hkN : k ≠ N := by omega
        simp only [r2rCoeff, ↓reduceIte, hk0, hkN, N, one_mul]
        congr 2; push_cast; ring
      rw [h0, hNterm, hmid, ← add_assoc, sum_cos_pi_div_closed N hN (m : ℤ)]
      by_cases hm0 : m = 0
      · subst hm0; simp
      · have hndvd : ¬ ((2 * N : ℕ) : ℤ) ∣ (m : ℤ) :=
          not_dvd_two_mul_of_pos_lt (by omega) (by omega)
        simp only [hndvd, Ne.symm hm0, ↓reduceIte]
    · by_cases hjN : j = N
      · subst hjN
        have h0 : r2rCoeff .dctI n N 0 * r2rCoeff .dctI n 0 m = 1 := by
          simp [r2rCoeff, N, hN0]
        have hNterm :
            r2rCoeff .dctI n N N * r2rCoeff .dctI n N m = (-1 : ℝ) ^ ((N : ℤ) - (m : ℤ)) := by
          simp only [r2rCoeff, hN0, ↓reduceIte, N]
          rw [← zpow_natCast (-1 : ℝ) N, ← zpow_natCast (-1 : ℝ) m, ← zpow_add₀ (by norm_num)]
          exact zpow_neg_one_eq _ _ ⟨m, by omega⟩
        have hmid :
            ∑ k ∈ Finset.Ico 1 N, r2rCoeff .dctI n N k * r2rCoeff .dctI n k m =
              2 * ∑ k ∈ Finset.Ico 1 N,
                Real.cos (Real.pi * (((N : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k hk => ?_
          rw [Finset.mem_Ico] at hk
          have hk0 : k ≠ 0 := by omega
          have hkN : k ≠ N := by omega
          simp only [r2rCoeff, hN0, ↓reduceIte, hk0, hkN, N]
          have hNreal : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
          have harg :
              Real.pi * (((N : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ) =
                -(Real.pi * (k : ℝ) * (m : ℝ) / (N : ℝ)) + (k : ℝ) * Real.pi := by
            push_cast; field_simp [hNreal]; ring
          rw [harg, Real.cos_add_nat_mul_pi, Real.cos_neg]
          ring
        rw [h0, hNterm, hmid, ← add_assoc, sum_cos_pi_div_closed N hN ((N : ℤ) - (m : ℤ))]
        by_cases hmN : m = N
        · subst hmN; simp
        · have hndvd : ¬ ((2 * N : ℕ) : ℤ) ∣ ((N : ℤ) - (m : ℤ)) :=
            not_dvd_two_mul_of_pos_lt (by omega) (by omega)
          simp only [hndvd, Ne.symm hmN, ↓reduceIte]
      · have h0 : r2rCoeff .dctI n j 0 * r2rCoeff .dctI n 0 m = 2 := by
          simp [r2rCoeff, hj0, hjN, N]
        have hNterm :
            r2rCoeff .dctI n j N * r2rCoeff .dctI n N m =
              (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) + (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ)) := by
          simp only [r2rCoeff, hj0, hjN, hN0, ↓reduceIte, N]
          have hNreal : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
          have harg : Real.pi * (j : ℝ) * (N : ℝ) / (N : ℝ) = (j : ℝ) * Real.pi := by
            field_simp [hNreal]
          rw [harg, Real.cos_nat_mul_pi, ← zpow_natCast (-1 : ℝ) j, ← zpow_natCast (-1 : ℝ) m]
          have h1 : (-1 : ℝ) ^ (j : ℤ) * (-1 : ℝ) ^ (m : ℤ) = (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ)) :=
            (zpow_add₀ (by norm_num) (j : ℤ) (m : ℤ)).symm
          have h2 : (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) = (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ)) :=
            zpow_neg_one_eq _ _ ⟨-m, by omega⟩
          linarith
        have hmid :
            ∑ k ∈ Finset.Ico 1 N, r2rCoeff .dctI n j k * r2rCoeff .dctI n k m =
              2 * ∑ k ∈ Finset.Ico 1 N,
                  Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) +
              2 * ∑ k ∈ Finset.Ico 1 N,
                  Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) := by
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun k hk => ?_
          rw [Finset.mem_Ico] at hk
          have hk0 : k ≠ 0 := by omega
          have hkN : k ≠ N := by omega
          simp only [r2rCoeff, hj0, hjN, hk0, hkN, ↓reduceIte, N]
          rw [two_cos_mul_cos]
          have hsub :
              Real.pi * (j : ℝ) * (k : ℝ) / (N : ℝ) - Real.pi * (k : ℝ) * (m : ℝ) / (N : ℝ) =
                Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ) := by push_cast; ring
          have hadd :
              Real.pi * (j : ℝ) * (k : ℝ) / (N : ℝ) + Real.pi * (k : ℝ) * (m : ℝ) / (N : ℝ) =
                Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ) := by push_cast; ring
          rw [hsub, hadd]
        have hcl1 := sum_cos_pi_div_closed N hN ((j : ℤ) - (m : ℤ))
        have hcl2 := sum_cos_pi_div_closed N hN ((j : ℤ) + (m : ℤ))
        have hndvd2 : ¬ ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) + (m : ℤ)) :=
          not_dvd_two_mul_of_pos_lt (by omega) (by omega)
        simp only [hndvd2, ↓reduceIte] at hcl2
        have hsum_eq :
            r2rCoeff .dctI n j 0 * r2rCoeff .dctI n 0 m +
              (r2rCoeff .dctI n j N * r2rCoeff .dctI n N m +
                ∑ k ∈ Finset.Ico 1 N, r2rCoeff .dctI n j k * r2rCoeff .dctI n k m) =
              if ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) - (m : ℤ)) then ((2 * N : ℕ) : ℝ) else 0 := by
          rw [h0, hNterm, hmid]
          linarith
        rw [hsum_eq]
        by_cases hjm : j = m
        · subst hjm; simp
        · have hndvd1 : ¬ ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) - (m : ℤ)) := by
            rintro ⟨q, hq⟩
            push_cast at hq
            have hjN_lt : j < N := by omega
            have hmN_le : m ≤ N := by omega
            have hq0 : q = 0 := by nlinarith
            subst hq0
            simp at hq
            omega
          simp only [hndvd1, hjm, ↓reduceIte]
  · simp only [Finset.mem_Ico]; omega
  · simp only [Finset.mem_insert, Finset.mem_Ico]; omega

private lemma r2r_kernel_dstI (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstI n j k * r2rCoeff .dstI n k m =
      if j = m then ((2 * (n + 1) : ℕ) : ℝ) else 0 := by
  set N := n + 1
  have hN : 0 < N := by omega
  have hshift :
      ∑ k ∈ Finset.range n, r2rCoeff .dstI n j k * r2rCoeff .dstI n k m =
        2 * ∑ k ∈ Finset.Ico 1 N,
            Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) -
        2 * ∑ k ∈ Finset.Ico 1 N,
            Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 2 : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_nbij (· + 1) ?_ ?_ ?_ ?_
    · intro k hk; simp only [Finset.mem_range, Finset.mem_Ico] at hk ⊢; omega
    · intro a _ b _ hEq; dsimp only at hEq; omega
    · intro k hk
      simp only [Finset.mem_coe, Finset.mem_Ico] at hk
      refine ⟨k - 1, ?_, ?_⟩
      · simp only [Finset.mem_coe, Finset.mem_range]; omega
      · dsimp only; omega
    · intro k _
      simp only [r2rCoeff, N]
      rw [two_sin_mul_sin]
      have hsub :
          Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1) / ((n + 1 : ℕ) : ℝ) -
            Real.pi * ((k : ℝ) + 1) * ((m : ℝ) + 1) / ((n + 1 : ℕ) : ℝ) =
              Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k + 1 : ℕ) : ℝ) / ((n + 1 : ℕ) : ℝ) := by
        push_cast; ring
      have hadd :
          Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1) / ((n + 1 : ℕ) : ℝ) +
            Real.pi * ((k : ℝ) + 1) * ((m : ℝ) + 1) / ((n + 1 : ℕ) : ℝ) =
              Real.pi * (((j : ℤ) + (m : ℤ) + 2 : ℤ) : ℝ) * ((k + 1 : ℕ) : ℝ) / ((n + 1 : ℕ) : ℝ) := by
        push_cast; ring
      rw [hsub, hadd]
  rw [hshift]
  have hcl1 := sum_cos_pi_div_closed N hN ((j : ℤ) - (m : ℤ))
  have hcl2 := sum_cos_pi_div_closed N hN ((j : ℤ) + (m : ℤ) + 2)
  have hz : (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) = (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ) + 2) :=
    zpow_neg_one_eq _ _ ⟨-(m + 1), by omega⟩
  have hndvd2 : ¬ ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) + (m : ℤ) + 2) :=
    not_dvd_two_mul_of_pos_lt (by omega) (by omega)
  simp only [hndvd2, ↓reduceIte] at hcl2
  have hdvd1 := dvd_two_mul_iff_eq_of_lt (N := N) (j := j) (m := m) (by omega) (by omega)
  simp only [hdvd1] at hcl1
  linarith

private lemma r2r_kernel_dctII_dctIII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctII n j k * r2rCoeff .dctIII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hsplit : Finset.range n = insert 0 (Finset.Ico 1 n) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
  rw [hsplit, Finset.sum_insert (by simp)]
  have h0 : r2rCoeff .dctII n j 0 * r2rCoeff .dctIII n 0 m = 2 := by simp [r2rCoeff]
  have hmid :
      ∑ k ∈ Finset.Ico 1 n, r2rCoeff .dctII n j k * r2rCoeff .dctIII n k m =
        2 * ∑ k ∈ Finset.Ico 1 n,
            Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) +
        2 * ∑ k ∈ Finset.Ico 1 n,
            Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [Finset.mem_Ico] at hk
    have hk0 : k ≠ 0 := by omega
    simp only [r2rCoeff, hk0, ↓reduceIte]
    rw [two_cos_mul_cos]
    have hsub :
        Real.pi * ((j : ℝ) + 1 / 2) * (k : ℝ) / (n : ℝ) -
          Real.pi * (k : ℝ) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
            Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ) := by push_cast; ring
    have hadd :
        Real.pi * ((j : ℝ) + 1 / 2) * (k : ℝ) / (n : ℝ) +
          Real.pi * (k : ℝ) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
            Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * (k : ℝ) / (n : ℝ) := by push_cast; ring
    rw [hsub, hadd]
  have hcl1 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) - (m : ℤ))
  have hcl2 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) + (m : ℤ) + 1)
  have hcancel :
      (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) + (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ) + 1) = 0 :=
    zpow_neg_one_add_cancel _ _ ⟨-(m + 1), by omega⟩
  have hndvd2 : ¬ ((2 * n : ℕ) : ℤ) ∣ ((j : ℤ) + (m : ℤ) + 1) :=
    not_dvd_two_mul_of_pos_lt (by omega) (by omega)
  simp only [hndvd2, ↓reduceIte] at hcl2
  have hdvd1 := dvd_two_mul_iff_eq_of_lt (N := n) hj hm
  simp only [hdvd1] at hcl1
  rw [h0, hmid]
  linarith

private lemma r2r_kernel_dctIII_dctII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctIII n j k * r2rCoeff .dctII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  by_cases hj0 : j = 0
  · subst hj0
    have hsum :
        ∑ k ∈ Finset.range n, r2rCoeff .dctIII n 0 k * r2rCoeff .dctII n k m =
          2 * ∑ k ∈ Finset.range n,
              Real.cos (Real.pi * ((m : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp only [r2rCoeff, ↓reduceIte, one_mul]
      congr 2; push_cast; ring
    rw [hsum, two_mul_sum_cos_half_small n (by omega) (m : ℤ) (by omega) (by omega)]
    by_cases hm0 : m = 0
    · subst hm0; simp
    · simp [hm0, Ne.symm hm0]
  · have hsum :
        ∑ k ∈ Finset.range n, r2rCoeff .dctIII n j k * r2rCoeff .dctII n k m =
          2 * ∑ k ∈ Finset.range n,
              Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) +
          2 * ∑ k ∈ Finset.range n,
              Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp only [r2rCoeff, hj0, ↓reduceIte]
      rw [two_cos_mul_cos]
      have hsub :
          Real.pi * (j : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) -
            Real.pi * ((k : ℝ) + 1 / 2) * (m : ℝ) / (n : ℝ) =
              Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
        push_cast; ring
      have hadd :
          Real.pi * (j : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) +
            Real.pi * ((k : ℝ) + 1 / 2) * (m : ℝ) / (n : ℝ) =
              Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
        push_cast; ring
      rw [hsub, hadd]
    rw [hsum,
        two_mul_sum_cos_half_small n (by omega) ((j : ℤ) - (m : ℤ)) (by omega) (by omega),
        two_mul_sum_cos_half_small n (by omega) ((j : ℤ) + (m : ℤ)) (by omega) (by omega)]
    have hne2 : ((j : ℤ) + (m : ℤ)) ≠ 0 := by omega
    have hiff : ((j : ℤ) - (m : ℤ) = 0) ↔ j = m := by omega
    simp only [hne2, hiff, ↓reduceIte, add_zero]

private lemma r2r_kernel_dctIV (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctIV n j k * r2rCoeff .dctIV n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hsum :
      ∑ k ∈ Finset.range n, r2rCoeff .dctIV n j k * r2rCoeff .dctIV n k m =
        2 * ∑ k ∈ Finset.range n,
            Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) +
        2 * ∑ k ∈ Finset.range n,
            Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [r2rCoeff]
    rw [two_cos_mul_cos]
    have hsub :
        Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ) -
          Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
            Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
      push_cast; ring
    have hadd :
        Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ) +
          Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
            Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
      push_cast; ring
    rw [hsub, hadd]
  rw [hsum,
      two_mul_sum_cos_half_small n (by omega) ((j : ℤ) - (m : ℤ)) (by omega) (by omega),
      two_mul_sum_cos_half_small n (by omega) ((j : ℤ) + (m : ℤ) + 1) (by omega) (by omega)]
  have hne2 : ((j : ℤ) + (m : ℤ) + 1) ≠ 0 := by omega
  have hiff : ((j : ℤ) - (m : ℤ) = 0) ↔ j = m := by omega
  simp only [hne2, hiff, ↓reduceIte, add_zero]

private lemma r2r_kernel_dstIV (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstIV n j k * r2rCoeff .dstIV n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hsum :
      ∑ k ∈ Finset.range n, r2rCoeff .dstIV n j k * r2rCoeff .dstIV n k m =
        2 * ∑ k ∈ Finset.range n,
            Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) -
        2 * ∑ k ∈ Finset.range n,
            Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [r2rCoeff]
    rw [two_sin_mul_sin]
    have hsub :
        Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ) -
          Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
            Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
      push_cast; ring
    have hadd :
        Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ) +
          Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
            Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
      push_cast; ring
    rw [hsub, hadd]
  rw [hsum,
      two_mul_sum_cos_half_small n (by omega) ((j : ℤ) - (m : ℤ)) (by omega) (by omega),
      two_mul_sum_cos_half_small n (by omega) ((j : ℤ) + (m : ℤ) + 1) (by omega) (by omega)]
  have hne2 : ((j : ℤ) + (m : ℤ) + 1) ≠ 0 := by omega
  have hiff : ((j : ℤ) - (m : ℤ) = 0) ↔ j = m := by omega
  simp only [hne2, hiff, ↓reduceIte, sub_zero]

private lemma r2r_kernel_dstII_dstIII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstII n j k * r2rCoeff .dstIII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hsplit : Finset.range n = insert (n - 1) (Finset.range (n - 1)) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert]; omega
  rw [hsplit, Finset.sum_insert (by simp)]
  have hlast :
      r2rCoeff .dstII n j (n - 1) * r2rCoeff .dstIII n (n - 1) m =
        2 * (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) := by
    simp only [r2rCoeff, ↓reduceIte]
    have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    have hcast : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by
      rw [Nat.cast_sub hn]; push_cast; ring
    have harg :
        Real.pi * ((j : ℝ) + 1 / 2) * (((n - 1 : ℕ) : ℝ) + 1) / (n : ℝ) =
          Real.pi / 2 + (j : ℝ) * Real.pi := by
      rw [hcast]; field_simp [hn0]; ring
    rw [harg, Real.sin_add_nat_mul_pi, Real.sin_pi_div_two, mul_one,
        ← zpow_natCast (-1 : ℝ) j, ← zpow_natCast (-1 : ℝ) m, mul_assoc,
        ← zpow_add₀ (by norm_num)]
    have hz : (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ)) = (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) :=
      zpow_neg_one_eq _ _ ⟨m, by omega⟩
    rw [hz]
  have hmid :
      ∑ k ∈ Finset.range (n - 1), r2rCoeff .dstII n j k * r2rCoeff .dstIII n k m =
        2 * ∑ k ∈ Finset.Ico 1 n,
            Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) -
        2 * ∑ k ∈ Finset.Ico 1 n,
            Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_nbij (· + 1) ?_ ?_ ?_ ?_
    · intro k hk; simp only [Finset.mem_range, Finset.mem_Ico] at hk ⊢; omega
    · intro a _ b _ hEq; dsimp only at hEq; omega
    · intro k hk
      simp only [Finset.mem_coe, Finset.mem_Ico] at hk
      refine ⟨k - 1, ?_, ?_⟩
      · simp only [Finset.mem_coe, Finset.mem_range]; omega
      · dsimp only; omega
    · intro k hk
      rw [Finset.mem_range] at hk
      have hne : k ≠ n - 1 := by omega
      simp only [r2rCoeff, hne, ↓reduceIte]
      rw [two_sin_mul_sin]
      have hsub :
          Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1) / (n : ℝ) -
            Real.pi * ((k : ℝ) + 1) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
              Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k + 1 : ℕ) : ℝ) / (n : ℝ) := by
        push_cast; ring
      have hadd :
          Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1) / (n : ℝ) +
            Real.pi * ((k : ℝ) + 1) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
              Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k + 1 : ℕ) : ℝ) / (n : ℝ) := by
        push_cast; ring
      rw [hsub, hadd]
  have hcl1 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) - (m : ℤ))
  have hcl2 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) + (m : ℤ) + 1)
  have hcancel :
      (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) + (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ) + 1) = 0 :=
    zpow_neg_one_add_cancel _ _ ⟨-(m + 1), by omega⟩
  have hndvd2 : ¬ ((2 * n : ℕ) : ℤ) ∣ ((j : ℤ) + (m : ℤ) + 1) :=
    not_dvd_two_mul_of_pos_lt (by omega) (by omega)
  simp only [hndvd2, ↓reduceIte] at hcl2
  have hdvd1 := dvd_two_mul_iff_eq_of_lt (N := n) hj hm
  simp only [hdvd1] at hcl1
  rw [hlast, hmid]
  linarith

private lemma r2r_kernel_dstIII_dstII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstIII n j k * r2rCoeff .dstII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  by_cases hjlast : j = n - 1
  · subst hjlast
    have hsum :
        ∑ k ∈ Finset.range n, r2rCoeff .dstIII n (n - 1) k * r2rCoeff .dstII n k m =
          (1 / 2 : ℝ) *
            (2 * ∑ k ∈ Finset.range n,
                Real.cos (Real.pi * (((n : ℤ) - (m : ℤ) - 1 : ℤ) : ℝ) *
                  ((k : ℝ) + 1 / 2) / (n : ℝ)) -
             2 * ∑ k ∈ Finset.range n,
                Real.cos (Real.pi * (((n : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) *
                  ((k : ℝ) + 1 / 2) / (n : ℝ))) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp only [r2rCoeff, ↓reduceIte]
      have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      have hpow : (-1 : ℝ) ^ k = Real.sin (Real.pi * (n : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
        have harg :
            Real.pi * (n : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) =
              Real.pi / 2 + (k : ℝ) * Real.pi := by
          field_simp [hn0]; ring
        rw [harg, Real.sin_add_nat_mul_pi, Real.sin_pi_div_two, mul_one]
      have hprod := two_sin_mul_sin
        (Real.pi * (n : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ))
        (Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1) / (n : ℝ))
      have hsub :
          Real.pi * (n : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) -
            Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1) / (n : ℝ) =
              Real.pi * (((n : ℤ) - (m : ℤ) - 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
        push_cast; ring
      have hadd :
          Real.pi * (n : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) +
            Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1) / (n : ℝ) =
              Real.pi * (((n : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
        push_cast; ring
      rw [hsub, hadd] at hprod
      rw [hpow]
      linarith
    rw [hsum, two_mul_sum_cos_half_small n (by omega) ((n : ℤ) - (m : ℤ) - 1) (by omega) (by omega)]
    by_cases hmlast : m = n - 1
    · subst hmlast
      have hz : ((n : ℤ) - ((n - 1 : ℕ) : ℤ) - 1) = 0 := by omega
      have h2n : (((n : ℤ) + ((n - 1 : ℕ) : ℤ) + 1 : ℤ) : ℝ) = ((2 * n : ℕ) : ℝ) := by
        have h2nz : ((n : ℤ) + ((n - 1 : ℕ) : ℤ) + 1) = ((2 * n : ℕ) : ℤ) := by omega
        exact_mod_cast h2nz
      simp_rw [h2n]
      rw [two_mul_sum_cos_half_two_N n (by omega)]
      simp only [hz, ↓reduceIte]
      ring
    · rw [two_mul_sum_cos_half_small n (by omega) ((n : ℤ) + (m : ℤ) + 1) (by omega) (by omega)]
      have hne1 : ((n : ℤ) - (m : ℤ) - 1) ≠ 0 := by omega
      have hne2 : ((n : ℤ) + (m : ℤ) + 1) ≠ 0 := by omega
      simp only [hne1, hne2, Ne.symm hmlast, ↓reduceIte]
      ring
  · have hsum :
        ∑ k ∈ Finset.range n, r2rCoeff .dstIII n j k * r2rCoeff .dstII n k m =
          2 * ∑ k ∈ Finset.range n,
              Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) -
          2 * ∑ k ∈ Finset.range n,
              Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 2 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp only [r2rCoeff, hjlast, ↓reduceIte]
      rw [two_sin_mul_sin]
      have hsub :
          Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ) -
            Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1) / (n : ℝ) =
              Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
        push_cast; ring
      have hadd :
          Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ) +
            Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1) / (n : ℝ) =
              Real.pi * (((j : ℤ) + (m : ℤ) + 2 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ) := by
        push_cast; ring
      rw [hsub, hadd]
    rw [hsum,
        two_mul_sum_cos_half_small n (by omega) ((j : ℤ) - (m : ℤ)) (by omega) (by omega),
        two_mul_sum_cos_half_small n (by omega) ((j : ℤ) + (m : ℤ) + 2) (by omega) (by omega)]
    have hne2 : ((j : ℤ) + (m : ℤ) + 2) ≠ 0 := by omega
    have hiff : ((j : ℤ) - (m : ℤ) = 0) ↔ j = m := by omega
    simp only [hne2, hiff, ↓reduceIte, sub_zero]

private lemma r2r_kernel_orthogonal (kind : R2rKind) (n j m : ℕ)
    (hn : kind.ValidLen n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff kind n j k * r2rCoeff kind.backwardKind n k m =
      if j = m then (kind.normalizationFactor n : ℝ) else 0 := by
  cases kind with
  | dctI => exact r2r_kernel_dctI n j m hn hj hm
  | dctII => exact r2r_kernel_dctII_dctIII n j m hn hj hm
  | dctIII => exact r2r_kernel_dctIII_dctII n j m hn hj hm
  | dctIV => exact r2r_kernel_dctIV n j m hn hj hm
  | dstI => exact r2r_kernel_dstI n j m hn hj hm
  | dstII => exact r2r_kernel_dstII_dstIII n j m hn hj hm
  | dstIII => exact r2r_kernel_dstIII_dstII n j m hn hj hm
  | dstIV => exact r2r_kernel_dstIV n j m hn hj hm

/-- Paired inversion theorem for all 8 FFTW-compatible R2R transforms on real sequences:
`backward(forward(x))[m] = normalizationFactor * x[m]` for all `m < n`. -/
theorem r2rReal_backward_forward (kind : R2rKind) (n : ℕ) (x : ℕ → ℝ) (m : ℕ)
    (hn : kind.ValidLen n) (hm : m < n) :
    r2rReal kind.backwardKind n (r2rReal kind n x) m =
      (kind.normalizationFactor n : ℝ) * x m := by
  unfold r2rReal
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  have hinner : ∀ j ∈ Finset.range n,
      ∑ k ∈ Finset.range n, x j * r2rCoeff kind n j k * r2rCoeff kind.backwardKind n k m =
        if j = m then (kind.normalizationFactor n : ℝ) * x j else 0 := by
    intro j hj
    rw [Finset.mem_range] at hj
    simp_rw [mul_assoc, ← Finset.mul_sum]
    rw [r2r_kernel_orthogonal kind n j m hn hj hm]
    split_ifs <;> ring
  rw [Finset.sum_congr rfl hinner, Finset.sum_ite_eq']
  simp [hm]

/-- Paired inversion theorem for all 8 FFTW-compatible R2R transforms on complex sequences:
`backward(forward(x))[m] = normalizationFactor * x[m]` for all `m < n`. -/
theorem r2r_backward_forward (kind : R2rKind) (n : ℕ) (x : ℕ → ℂ) (m : ℕ)
    (hn : kind.ValidLen n) (hm : m < n) :
    r2r kind.backwardKind n (r2r kind n x) m =
      ((kind.normalizationFactor n : ℝ) : ℂ) * x m := by
  apply Complex.ext
  · rw [r2r_re]
    have hfun : (fun k => (r2r kind n x k).re) = r2rReal kind n (fun j => (x j).re) := by
      ext k; exact r2r_re kind n x k
    rw [hfun, r2rReal_backward_forward kind n _ m hn hm]
    simp
  · rw [r2r_im]
    have hfun : (fun k => (r2r kind n x k).im) = r2rReal kind n (fun j => (x j).im) := by
      ext k; exact r2r_im kind n x k
    rw [hfun, r2rReal_backward_forward kind n _ m hn hm]
    simp

end PencilSpec.Spec.Fft
