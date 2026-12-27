import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle

/-! Implementation-independent FFT / R2R / DHT specification. Defines the exact mathematical
contracts (FFTW conventions): - Unnormalized forward complex DFT (`dft`) - Unnormalized
Discrete Hartley Transform (`dht`) and its self-inversion (`dht_involutive`) - The 8
unnormalized real-to-real transforms DCT-I..IV and DST-I..IV (`r2r`, `r2rReal`), their valid
lengths (`R2rKind.ValidLen`), paired backward kinds (`R2rKind.backwardKind`), forward/backward
composition factors (`R2rKind.normalizationFactor`), real/imaginary independence (`r2r_re`,
`r2r_im`), and paired inversion (`r2rReal_backward_forward`, `r2r_backward_forward`). -/

namespace PencilSpec.Spec.Fft.Dft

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

/-- Replacing the index `k` by `n - k` keeps the cosine and negates the sine. -/
lemma dftMirror_trig (n j k : ℕ) (hn : 0 < n) (hk : k ≤ n) :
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

/-- Unnormalized FFTW-compatible R2R transform on a complex sequence (transforming real and
imaginary components independently). -/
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

lemma sum_exp_two_pi_div (N : ℕ) (hN : 0 < N) (d : ℤ) :
    ∑ k ∈ Finset.range N,
        Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
      if (N : ℤ) ∣ d then (N : ℂ) else 0 := by
  set ω : ℂ := Complex.exp (((2 * Real.pi * (d : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I)
  have hterm : ∀ k : ℕ,
      Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) = ω ^ k := by
    intro k
    rw [← Complex.exp_nat_mul]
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
      rw [← Complex.exp_nat_mul]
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

/-- `n` divides the difference of two indices in `[0, n)` only when they coincide. -/
lemma dvd_sub_iff_eq_of_lt {n j p : ℕ} (hj : j < n) (hp : p < n) :
    (n : ℤ) ∣ (j : ℤ) - (p : ℤ) ↔ j = p := by
  rw [← Int.modEq_iff_dvd, Int.natCast_modEq_iff]
  exact ⟨fun h => (h.eq_of_lt_of_lt hp hj).symm, fun h => h ▸ rfl⟩

/-- The backward transform inverts the unnormalized forward DFT up to the factor `n`. -/
theorem dft_backward (n : ℕ) (e : ℕ → ℂ) (j : ℕ) (hj : j < n) :
    ∑ k ∈ Finset.range n, dft n e k *
        Complex.exp (((2 * Real.pi * (j * k : ℝ) / (n : ℝ) : ℝ) : ℂ) * Complex.I) =
      (n : ℂ) * e j := by
  have hker : ∀ p k : ℕ, dftKernel n p k *
      Complex.exp (((2 * Real.pi * (j * k : ℝ) / (n : ℝ) : ℝ) : ℂ) * Complex.I) =
      Complex.exp (((2 * Real.pi * (((j : ℤ) - (p : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ) : ℝ) : ℂ) *
        Complex.I) := by
    intro p k
    rw [dftKernel, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  simp_rw [dft, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp_rw [mul_assoc (_ : ℂ), ← Finset.mul_sum, hker, sum_exp_two_pi_div n (by omega)]
  rw [Finset.sum_congr rfl fun p hp => by
    rw [if_congr (dvd_sub_iff_eq_of_lt hj (Finset.mem_range.mp hp)) rfl rfl]]
  simp [hj, mul_comm]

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

/-- Closed-form orthogonality identity 1: `1 + (-1)^d + 2 * ∑_{k=1}^{N-1} cos(π d k / N) = if 2N ∣
d then 2N else 0`. -/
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
  have hmid : Real.cos (Real.pi * (d : ℝ) * (N : ℝ) / (N : ℝ)) = (-1 : ℝ) ^ d := by
    rw [mul_div_cancel_right₀ _ hN0, mul_comm, Real.cos_int_mul_pi]
  have hmir : ∀ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (d : ℝ) * ((2 * N - k : ℕ) : ℝ) / (N : ℝ)) =
      Real.cos (Real.pi * (d : ℝ) * (k : ℝ) / (N : ℝ)) := by
    intro k hk
    rw [Finset.mem_Ico] at hk
    rw [Nat.cast_sub (by omega), show Real.pi * (d : ℝ) * (((2 * N : ℕ) : ℝ) - k) / N =
      -(Real.pi * d * k / N) + d * (2 * Real.pi) by push_cast; field_simp [hN0]; ring,
      Real.cos_add_int_mul_two_pi, Real.cos_neg]
  rw [← hfull, Finset.range_eq_Ico, ← Finset.sum_Ico_consecutive _ (Nat.zero_le N) (by omega),
    Finset.sum_eq_sum_Ico_succ_bot hN, Finset.sum_eq_sum_Ico_succ_bot (by omega : N < 2 * N), hmid,
    show Finset.Ico (N + 1) (2 * N) = Finset.Ico (2 * N + 1 - N) (2 * N + 1 - 1) by congr 1; omega,
    ← Finset.sum_Ico_reflect _ 1 (by omega), Finset.sum_congr rfl hmir]
  simp
  ring

/-- Closed-form orthogonality identity 2 (half-integer grid `k + 1/2`): for `-2N < d ≤ 2N`, `2 *
∑_{k=0}^{N-1} cos(π d (k + 1/2) / N)` is `2N` at `d = 0`, `-2N` at `d = 2N` and `0` otherwise. -/
private lemma two_mul_sum_cos_half (N : ℕ) (hN : 0 < N) (d : ℤ)
    (hlo : -(2 * (N : ℤ)) < d) (hhi : d ≤ 2 * (N : ℤ)) :
    2 * ∑ k ∈ Finset.range N, Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) =
      if d = 0 then ((2 * N : ℕ) : ℝ) else if d = 2 * N then -((2 * N : ℕ) : ℝ) else 0 := by
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  split_ifs with hd0 hd2
  · simp [hd0]
  · have hterm : ∀ k : ℕ, Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) = -1 := by
      intro k
      rw [show Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ) =
        Real.pi + (k : ℤ) * (2 * Real.pi) by rw [hd2]; push_cast; field_simp [hN0]; ring,
        Real.cos_add_int_mul_two_pi, Real.cos_pi]
    simp_rw [hterm]
    simp
  · have hndvd : ¬ ((2 * N : ℕ) : ℤ) ∣ d := by
      rintro ⟨q, rfl⟩
      push_cast at *
      obtain rfl | rfl : q = 0 ∨ q = 1 := by
        have : -1 < q := by nlinarith
        have : q ≤ 1 := by nlinarith
        omega
      · exact hd0 (mul_zero _)
      · exact hd2 (mul_one _)
    have hre := congr_arg Complex.re (congr_arg
      (Complex.exp (((Real.pi * (d : ℝ) / (2 * (N : ℝ)) : ℝ) : ℂ) * Complex.I) * ·)
      (sum_exp_two_pi_div (2 * N) (by omega) d))
    simp only [hndvd, ↓reduceIte, mul_zero, Complex.zero_re, Finset.mul_sum, Complex.re_sum] at hre
    have hterm : ∀ k : ℕ,
        (Complex.exp (((Real.pi * (d : ℝ) / (2 * (N : ℝ)) : ℝ) : ℂ) * Complex.I) *
          Complex.exp (((2 * Real.pi * (d : ℝ) * (k : ℝ) / ((2 * N : ℕ) : ℝ) : ℝ) : ℂ) *
            Complex.I)).re =
          Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) := by
      intro k
      rw [← Complex.exp_add, ← add_mul, ← Complex.ofReal_add, exp_ofReal_mul_I_re]
      congr 1
      push_cast
      field_simp [hN0]
      ring
    have hmir : ∀ k ∈ Finset.Ico 0 N,
        Real.cos (Real.pi * (d : ℝ) * (((2 * N - 1 - k : ℕ) : ℝ) + 1 / 2) / (N : ℝ)) =
          Real.cos (Real.pi * (d : ℝ) * ((k : ℝ) + 1 / 2) / (N : ℝ)) := by
      intro k hk
      rw [Finset.mem_Ico] at hk
      have hcast : ((2 * N - 1 - k : ℕ) : ℝ) = 2 * (N : ℝ) - 1 - (k : ℝ) := by
        rw [Nat.cast_sub (by omega), Nat.cast_sub (by omega)]
        push_cast
        ring
      rw [hcast, show Real.pi * (d : ℝ) * (2 * (N : ℝ) - 1 - k + 1 / 2) / N =
        -(Real.pi * d * (k + 1 / 2) / N) + d * (2 * Real.pi) by field_simp [hN0]; ring,
        Real.cos_add_int_mul_two_pi, Real.cos_neg]
    simp_rw [hterm] at hre
    rw [Finset.range_eq_Ico, ← Finset.sum_Ico_consecutive _ (Nat.zero_le N) (by omega),
      show Finset.Ico N (2 * N) = Finset.Ico (2 * N - 1 + 1 - N) (2 * N - 1 + 1 - 0) by
        congr 1 <;> omega,
      ← Finset.sum_Ico_reflect _ 0 (by omega), Finset.sum_congr rfl hmir] at hre
    rw [Finset.range_eq_Ico]
    linarith

/-! ### DHT self-inversion -/

/-- The FFTW-compatible Discrete Hartley Transform is self-paired with factor `n`: `dht n (dht n
x) m = n * x m` for all `m < n`. -/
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
    by_cases hjm : j = m
    · subst hjm; simp; ring
    · simp only [mt (dvd_sub_iff_eq_of_lt hj hm).mp hjm, hjm, ↓reduceIte, mul_zero]
  rw [Finset.sum_congr rfl hinner, Finset.sum_ite_eq']
  simp [hm]

/-! ### R2R paired inversion theorems (all 8 kinds) -/

private lemma two_cos_mul_cos (a b : ℝ) :
    2 * Real.cos a * (2 * Real.cos b) = 2 * Real.cos (a - b) + 2 * Real.cos (a + b) := by
  rw [Real.cos_sub, Real.cos_add]; ring

private lemma two_sin_mul_sin (a b : ℝ) :
    2 * Real.sin a * (2 * Real.sin b) = 2 * Real.cos (a - b) - 2 * Real.cos (a + b) := by
  rw [Real.cos_sub, Real.cos_add]; ring

private lemma zpow_neg_one_eq (a b : ℤ) (h : 2 ∣ (a - b)) : (-1 : ℝ) ^ a = (-1 : ℝ) ^ b := by
  rcases h with ⟨t, ht⟩
  rw [show a = b + 2 * t by omega, zpow_add₀ (by norm_num), zpow_mul]; norm_num

private lemma zpow_neg_one_add_cancel (a b : ℤ) (h : 2 ∣ (a - b - 1)) :
    (-1 : ℝ) ^ a + (-1 : ℝ) ^ b = 0 := by
  rcases h with ⟨t, ht⟩
  rw [show a = b + 1 + 2 * t by omega, zpow_add₀ (by norm_num), zpow_add₀ (by norm_num), zpow_mul]
  norm_num

private lemma not_dvd_two_mul_of_pos_lt {N : ℕ} {d : ℤ} (hpos : 0 < d) (hlt : d < 2 * (N : ℤ)) :
    ¬ ((2 * N : ℕ) : ℤ) ∣ d := by
  rintro ⟨q, hq⟩; push_cast at hq
  rcases (by omega : q ≤ 0 ∨ 1 ≤ q) with h | h <;> nlinarith

private lemma sum_range_succ_eq_Ico (f : ℕ → ℝ) (m : ℕ) :
    ∑ k ∈ Finset.range m, f (k + 1) = ∑ k ∈ Finset.Ico 1 (m + 1), f k := by
  simpa [add_comm, Nat.add_sub_cancel_right] using (Finset.sum_Ico_eq_sum_range f 1 (m + 1)).symm

private lemma two_cos_pair_congr {a₁ a₂ b₁ b₂ : ℝ} (ha : a₁ = a₂) (hb : b₁ = b₂) :
    (2 * Real.cos a₁ + 2 * Real.cos b₁ = 2 * Real.cos a₂ + 2 * Real.cos b₂) ∧
    (2 * Real.cos a₁ - 2 * Real.cos b₁ = 2 * Real.cos a₂ - 2 * Real.cos b₂) := by
  subst ha hb; exact ⟨rfl, rfl⟩

private lemma r2rCoeff_dctI_eq {n j k : ℕ} (_hn : 2 ≤ n) :
    r2rCoeff .dctI n j k = (if j = 0 ∨ j = n - 1 then (1 / 2 : ℝ) else 1) *
      (2 * Real.cos (Real.pi * (j : ℝ) * (k : ℝ) / ((n - 1 : ℕ) : ℝ))) := by
  by_cases hj0 : j = 0
  · subst hj0; simp [r2rCoeff]
  by_cases hjN : j = n - 1
  · subst hjN
    have hN0 : n - 1 ≠ 0 := by omega
    have hNr : ((n - 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN0
    simp only [r2rCoeff, hN0, ↓reduceIte, or_true]
    rw [show Real.pi * ((n - 1 : ℕ) : ℝ) * (k : ℝ) / ((n - 1 : ℕ) : ℝ) = (k : ℝ) * Real.pi by
      field_simp [hNr], Real.cos_nat_mul_pi]; ring
  · simp [r2rCoeff, hj0, hjN]

private lemma r2rCoeff_dctIII_eq (n j k : ℕ) :
    r2rCoeff .dctIII n j k = (if j = 0 then (1 / 2 : ℝ) else 1) *
      (2 * Real.cos (Real.pi * (j : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ))) := by
  by_cases hj0 : j = 0 <;> simp [r2rCoeff, hj0]

private lemma r2rCoeff_dstIII_eq {n j k : ℕ} (hn : 1 ≤ n) :
    r2rCoeff .dstIII n j k = (if j = n - 1 then (1 / 2 : ℝ) else 1) *
      (2 * Real.sin (Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ))) := by
  by_cases hj : j = n - 1
  · subst hj; simp only [r2rCoeff, ↓reduceIte]
    have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    have hcast : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by exact_mod_cast Nat.sub_add_cancel hn
    rw [show Real.pi * (((n - 1 : ℕ) : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ) =
      Real.pi / 2 + (k : ℝ) * Real.pi by rw [hcast]; field_simp [hn0]; ring,
      Real.sin_add_nat_mul_pi, Real.sin_pi_div_two]; ring
  · simp [r2rCoeff, hj]

private lemma r2r_kernel_dctI (n j m : ℕ) (hn : 2 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctI n j k * r2rCoeff .dctI n k m =
      if j = m then ((2 * (n - 1) : ℕ) : ℝ) else 0 := by
  set N := n - 1
  have hN : 0 < N := by omega
  have hN0 : N ≠ 0 := by omega
  have hNr : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN0
  have hfac : ∑ k ∈ Finset.range n, r2rCoeff .dctI n j k * r2rCoeff .dctI n k m =
      (if j = 0 ∨ j = n - 1 then (1 / 2 : ℝ) else 1) *
        ∑ k ∈ Finset.range n, 2 * Real.cos (Real.pi * (j : ℝ) * (k : ℝ) / (N : ℝ)) * r2rCoeff .dctI n k m := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => ?_; rw [r2rCoeff_dctI_eq hn, mul_assoc]
  rw [hfac]
  have hsplit : Finset.range n = insert 0 (insert N (Finset.Ico 1 N)) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
  rw [hsplit, Finset.sum_insert (by simp [Finset.mem_Ico]; omega),
      Finset.sum_insert (by simp [Finset.mem_Ico])]
  have h0 : 2 * Real.cos (Real.pi * (j : ℝ) * ((0 : ℕ) : ℝ) / (N : ℝ)) * r2rCoeff .dctI n 0 m = 2 := by
    simp [r2rCoeff]
  have hNterm : 2 * Real.cos (Real.pi * (j : ℝ) * (N : ℝ) / (N : ℝ)) * r2rCoeff .dctI n N m =
      (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) + (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ)) := by
    simp only [r2rCoeff, hN0, ↓reduceIte, N]
    rw [show Real.pi * (j : ℝ) * (N : ℝ) / (N : ℝ) = (j : ℝ) * Real.pi by field_simp [hNr],
        Real.cos_nat_mul_pi, ← zpow_natCast (-1 : ℝ) j, ← zpow_natCast (-1 : ℝ) m]
    have h1 := (zpow_add₀ (by norm_num : (-1 : ℝ) ≠ 0) (j : ℤ) (m : ℤ)).symm
    have h2 := zpow_neg_one_eq ((j : ℤ) - (m : ℤ)) ((j : ℤ) + (m : ℤ)) ⟨-m, by omega⟩
    linarith
  have hmid : ∑ k ∈ Finset.Ico 1 N,
      2 * Real.cos (Real.pi * (j : ℝ) * (k : ℝ) / (N : ℝ)) * r2rCoeff .dctI n k m =
      2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) +
      2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [Finset.mem_Ico] at hk
    simp only [r2rCoeff, show k ≠ 0 by omega, show k ≠ N by omega, ↓reduceIte, N]
    rw [two_cos_mul_cos]; exact (two_cos_pair_congr (by push_cast; ring) (by push_cast; ring)).1
  have hcl1 := sum_cos_pi_div_closed N hN ((j : ℤ) - (m : ℤ))
  have hcl2 := sum_cos_pi_div_closed N hN ((j : ℤ) + (m : ℤ))
  rw [h0, hNterm, hmid, show 2 + ((-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) + (-1 : ℝ) ^ ((j : ℤ) + (m : ℤ)) +
    (2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) +
     2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)))) =
    (if ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) - (m : ℤ)) then ((2 * N : ℕ) : ℝ) else 0) +
    (if ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) + (m : ℤ)) then ((2 * N : ℕ) : ℝ) else 0) by linarith]
  by_cases hjm : j = m
  · subst hjm; simp only [sub_self, dvd_zero, ↓reduceIte]
    by_cases hbd : j = 0 ∨ j = N
    · rcases hbd with rfl | rfl
      · simp; ring
      · have hdvd : ((2 * N : ℕ) : ℤ) ∣ ((N : ℤ) + (N : ℤ)) := ⟨1, by push_cast; ring⟩
        simp only [hdvd, show (N = 0 ∨ N = n - 1) from .inr rfl, ↓reduceIte]; ring
    · have hnd : ¬ ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) + (j : ℤ)) :=
        not_dvd_two_mul_of_pos_lt (d := (j : ℤ) + (j : ℤ)) (by omega) (by omega)
      simp only [show ¬(j = 0 ∨ j = n - 1) from hbd, hnd, ↓reduceIte]; ring
  · have hnd1 : ¬ ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) - (m : ℤ)) := by
      rcases (by omega : m < j ∨ j < m) with hlt | hlt
      · exact not_dvd_two_mul_of_pos_lt (d := (j : ℤ) - (m : ℤ)) (by omega) (by omega)
      · rw [← dvd_neg]; simpa using not_dvd_two_mul_of_pos_lt (N := N) (d := (m : ℤ) - (j : ℤ)) (by omega) (by omega)
    have hnd2 : ¬ ((2 * N : ℕ) : ℤ) ∣ ((j : ℤ) + (m : ℤ)) :=
      not_dvd_two_mul_of_pos_lt (d := (j : ℤ) + (m : ℤ)) (by omega) (by omega)
    simp only [hjm, hnd1, hnd2, ↓reduceIte, add_zero, mul_zero]

private lemma r2r_kernel_dstI (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstI n j k * r2rCoeff .dstI n k m =
      if j = m then ((2 * (n + 1) : ℕ) : ℝ) else 0 := by
  set N := n + 1
  have hshift : ∑ k ∈ Finset.range n, r2rCoeff .dstI n j k * r2rCoeff .dstI n k m =
      2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) -
      2 * ∑ k ∈ Finset.Ico 1 N, Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 2 : ℤ) : ℝ) * (k : ℝ) / (N : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
        ← sum_range_succ_eq_Ico _ n]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [r2rCoeff, N]; rw [two_sin_mul_sin]
    exact (two_cos_pair_congr (by push_cast; ring) (by push_cast; ring)).2
  have hcl1 := sum_cos_pi_div_closed N (by omega) ((j : ℤ) - (m : ℤ))
  have hcl2 := sum_cos_pi_div_closed N (by omega) ((j : ℤ) + (m : ℤ) + 2)
  have hz := zpow_neg_one_eq ((j : ℤ) - (m : ℤ)) ((j : ℤ) + (m : ℤ) + 2) ⟨-(m + 1), by omega⟩
  have hnd2 := not_dvd_two_mul_of_pos_lt (N := N) (d := (j : ℤ) + (m : ℤ) + 2) (by omega) (by omega)
  simp only [hnd2, ↓reduceIte] at hcl2
  simp only [dvd_sub_iff_eq_of_lt (n := 2 * N) (j := j) (p := m) (by omega) (by omega)] at hcl1
  rw [hshift]; linarith

private lemma r2r_kernel_dctII_dctIII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctII n j k * r2rCoeff .dctIII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hsplit : Finset.range n = insert 0 (Finset.Ico 1 n) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
  rw [hsplit, Finset.sum_insert (by simp)]
  have h0 : r2rCoeff .dctII n j 0 * r2rCoeff .dctIII n 0 m = 2 := by simp [r2rCoeff]
  have hmid : ∑ k ∈ Finset.Ico 1 n, r2rCoeff .dctII n j k * r2rCoeff .dctIII n k m =
      2 * ∑ k ∈ Finset.Ico 1 n, Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) +
      2 * ∑ k ∈ Finset.Ico 1 n, Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [Finset.mem_Ico] at hk; simp only [r2rCoeff, show k ≠ 0 by omega, ↓reduceIte]
    rw [two_cos_mul_cos]; exact (two_cos_pair_congr (by push_cast; ring) (by push_cast; ring)).1
  have hcl1 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) - (m : ℤ))
  have hcl2 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) + (m : ℤ) + 1)
  have hcancel := zpow_neg_one_add_cancel ((j : ℤ) - (m : ℤ)) ((j : ℤ) + (m : ℤ) + 1) ⟨-(m + 1), by omega⟩
  have hnd2 := not_dvd_two_mul_of_pos_lt (N := n) (d := (j : ℤ) + (m : ℤ) + 1) (by omega) (by omega)
  simp only [hnd2, ↓reduceIte] at hcl2
  simp only [dvd_sub_iff_eq_of_lt (n := 2 * n) (j := j) (p := m) (by omega) (by omega)] at hcl1
  rw [h0, hmid]; linarith

private lemma r2r_kernel_dctIII_dctII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctIII n j k * r2rCoeff .dctII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hfac : ∑ k ∈ Finset.range n, r2rCoeff .dctIII n j k * r2rCoeff .dctII n k m =
      (if j = 0 then (1 / 2 : ℝ) else 1) *
        ∑ k ∈ Finset.range n, 2 * Real.cos (Real.pi * (j : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) * r2rCoeff .dctII n k m := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => ?_; rw [r2rCoeff_dctIII_eq, mul_assoc]
  rw [hfac]
  have hsum : ∑ k ∈ Finset.range n,
      2 * Real.cos (Real.pi * (j : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) * r2rCoeff .dctII n k m =
      2 * ∑ k ∈ Finset.range n, Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) +
      2 * ∑ k ∈ Finset.range n, Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [r2rCoeff]; rw [two_cos_mul_cos]
    exact (two_cos_pair_congr (by push_cast; ring) (by push_cast; ring)).1
  rw [hsum, two_mul_sum_cos_half n (by omega) ((j : ℤ) - (m : ℤ)) (by omega) (by omega),
      two_mul_sum_cos_half n (by omega) ((j : ℤ) + (m : ℤ)) (by omega) (by omega)]
  split_ifs <;> first | omega | (push_cast; ring)

private lemma r2r_kernel_iv_eval (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    (2 * ∑ k ∈ Finset.range n,
        Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) =
      if j = m then ((2 * n : ℕ) : ℝ) else 0) ∧
    (2 * ∑ k ∈ Finset.range n,
        Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) = 0) := by
  constructor <;> rw [two_mul_sum_cos_half n (by omega) _ (by omega) (by omega)] <;>
    split_ifs <;> first | omega | rfl

private lemma r2r_iv_angle (n j m k : ℕ) :
    (Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ) -
      Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
        Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) ∧
    (Real.pi * ((j : ℝ) + 1 / 2) * ((k : ℝ) + 1 / 2) / (n : ℝ) +
      Real.pi * ((k : ℝ) + 1 / 2) * ((m : ℝ) + 1 / 2) / (n : ℝ) =
        Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) :=
  ⟨by push_cast; ring, by push_cast; ring⟩

private lemma r2r_kernel_dctIV (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dctIV n j k * r2rCoeff .dctIV n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  obtain ⟨h1, h2⟩ := r2r_kernel_iv_eval n j m hn hj hm
  rw [← add_zero (if j = m then ((2 * n : ℕ) : ℝ) else 0), ← h1, ← h2,
      Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [r2rCoeff]; rw [two_cos_mul_cos, (r2r_iv_angle n j m k).1, (r2r_iv_angle n j m k).2]

private lemma r2r_kernel_dstIV (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstIV n j k * r2rCoeff .dstIV n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  obtain ⟨h1, h2⟩ := r2r_kernel_iv_eval n j m hn hj hm
  rw [← sub_zero (if j = m then ((2 * n : ℕ) : ℝ) else 0), ← h1, ← h2,
      Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [r2rCoeff]; rw [two_sin_mul_sin, (r2r_iv_angle n j m k).1, (r2r_iv_angle n j m k).2]

private lemma r2r_kernel_dstII_dstIII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstII n j k * r2rCoeff .dstIII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hsplit : Finset.range n = insert (n - 1) (Finset.range (n - 1)) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert]; omega
  rw [hsplit, Finset.sum_insert (by simp)]
  have hlast : r2rCoeff .dstII n j (n - 1) * r2rCoeff .dstIII n (n - 1) m =
      2 * (-1 : ℝ) ^ ((j : ℤ) - (m : ℤ)) := by
    simp only [r2rCoeff, ↓reduceIte]
    have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    have hcast : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by exact_mod_cast Nat.sub_add_cancel hn
    rw [show Real.pi * ((j : ℝ) + 1 / 2) * (((n - 1 : ℕ) : ℝ) + 1) / (n : ℝ) =
      Real.pi / 2 + (j : ℝ) * Real.pi by rw [hcast]; field_simp [hn0]; ring,
      Real.sin_add_nat_mul_pi, Real.sin_pi_div_two, mul_one,
      ← zpow_natCast (-1 : ℝ) j, ← zpow_natCast (-1 : ℝ) m, mul_assoc, ← zpow_add₀ (by norm_num),
      zpow_neg_one_eq ((j : ℤ) + (m : ℤ)) ((j : ℤ) - (m : ℤ)) ⟨m, by omega⟩]
  have hmid : ∑ k ∈ Finset.range (n - 1), r2rCoeff .dstII n j k * r2rCoeff .dstIII n k m =
      2 * ∑ k ∈ Finset.Ico 1 n, Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) -
      2 * ∑ k ∈ Finset.Ico 1 n, Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 1 : ℤ) : ℝ) * (k : ℝ) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
        show n = n - 1 + 1 by omega, ← sum_range_succ_eq_Ico _ (n - 1)]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [Finset.mem_range] at hk
    have hsub : n - 1 + 1 - 1 = n - 1 := by omega
    simp only [r2rCoeff, hsub, show k ≠ n - 1 by omega, ↓reduceIte]
    rw [two_sin_mul_sin]; exact (two_cos_pair_congr (by push_cast; ring) (by push_cast; ring)).2
  have hcl1 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) - (m : ℤ))
  have hcl2 := sum_cos_pi_div_closed n (by omega) ((j : ℤ) + (m : ℤ) + 1)
  have hcancel := zpow_neg_one_add_cancel ((j : ℤ) - (m : ℤ)) ((j : ℤ) + (m : ℤ) + 1) ⟨-(m + 1), by omega⟩
  have hnd2 := not_dvd_two_mul_of_pos_lt (N := n) (d := (j : ℤ) + (m : ℤ) + 1) (by omega) (by omega)
  simp only [hnd2, ↓reduceIte] at hcl2
  simp only [dvd_sub_iff_eq_of_lt (n := 2 * n) (j := j) (p := m) (by omega) (by omega)] at hcl1
  rw [hlast, hmid]; linarith

private lemma r2r_kernel_dstIII_dstII (n j m : ℕ) (hn : 1 ≤ n) (hj : j < n) (hm : m < n) :
    ∑ k ∈ Finset.range n, r2rCoeff .dstIII n j k * r2rCoeff .dstII n k m =
      if j = m then ((2 * n : ℕ) : ℝ) else 0 := by
  have hfac : ∑ k ∈ Finset.range n, r2rCoeff .dstIII n j k * r2rCoeff .dstII n k m =
      (if j = n - 1 then (1 / 2 : ℝ) else 1) *
        ∑ k ∈ Finset.range n, 2 * Real.sin (Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ)) * r2rCoeff .dstII n k m := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => ?_; rw [r2rCoeff_dstIII_eq hn, mul_assoc]
  rw [hfac]
  have hsum : ∑ k ∈ Finset.range n,
      2 * Real.sin (Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ)) * r2rCoeff .dstII n k m =
      2 * ∑ k ∈ Finset.range n, Real.cos (Real.pi * (((j : ℤ) - (m : ℤ) : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) -
      2 * ∑ k ∈ Finset.range n, Real.cos (Real.pi * (((j : ℤ) + (m : ℤ) + 2 : ℤ) : ℝ) * ((k : ℝ) + 1 / 2) / (n : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [r2rCoeff]; rw [two_sin_mul_sin]
    exact (two_cos_pair_congr (by push_cast; ring) (by push_cast; ring)).2
  rw [hsum, two_mul_sum_cos_half n (by omega) _ (by omega) (by omega),
    two_mul_sum_cos_half n (by omega) _ (by omega) (by omega)]
  split_ifs <;> first | omega | (push_cast; ring)

/-- The rows of a kind and the columns of its backward kind are orthogonal. -/
lemma r2r_kernel_orthogonal (kind : R2rKind) (n j m : ℕ)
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
  · simp_rw [r2r_re, r2rReal_backward_forward kind n _ m hn hm]
    simp
  · simp_rw [r2r_im, r2rReal_backward_forward kind n _ m hn hm]
    simp

end PencilSpec.Spec.Fft.Dft
