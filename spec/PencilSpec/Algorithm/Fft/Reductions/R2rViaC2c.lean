import PencilSpec.Spec.Fft.Dft

/-! Conformance proof: 8 R2R transforms via symmetric embedding + complex forward DFT. Proves that
the symmetric/antisymmetric embedding reduction (lengths `2(n - 1)`, `2(n + 1)`, `4n`, `8n`)
satisfies `PencilSpec.r2r` for all 8 `R2rKind` variants, that the separately enumerated write
slots (`writtenIndices`) are pairwise disjoint and strictly within `0 ..< embeddingLen kind
n`, and that every output read index (`outputBin`) is strictly within `0 ..< embeddingLen kind
n`. -/

namespace PencilSpec.Algorithm.Fft.Reductions.R2rViaC2c

open PencilSpec.Spec.Fft.Dft

open Complex Real Finset

private lemma dftKernel_zero_left (L m : ℕ) : dftKernel L 0 m = 1 := by
  simp [dftKernel]

private lemma dftKernel_mirror (L p m : ℕ) (hL : 0 < L) (hp : p ≤ L) :
    dftKernel L (L - p) m =
      ↑(Real.cos (2 * Real.pi * (p * m : ℝ) / (L : ℝ))) +
        ↑(Real.sin (2 * Real.pi * (p * m : ℝ) / (L : ℝ))) * Complex.I := by
  rw [dftKernel_eq_cos_sub_sin]
  have hL0 : (L : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hL)
  have hcast : ((L - p : ℕ) : ℝ) = (L : ℝ) - (p : ℝ) := Nat.cast_sub hp
  have hangle :
      2 * Real.pi * (((L - p : ℕ) : ℝ) * (m : ℝ)) / (L : ℝ) =
        -(2 * Real.pi * ((p : ℝ) * (m : ℝ)) / (L : ℝ)) + (m : ℤ) * (2 * Real.pi) := by
    rw [hcast]
    field_simp [hL0]
    push_cast
    ring
  rw [hangle, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi,
      Real.cos_neg, Real.sin_neg, Complex.ofReal_neg]
  ring

private lemma dftKernel_add_mirror (L p m : ℕ) (hL : 0 < L) (hp : p ≤ L) :
    dftKernel L p m + dftKernel L (L - p) m =
      ↑(2 * Real.cos (2 * Real.pi * (p * m : ℝ) / (L : ℝ))) := by
  rw [dftKernel_eq_cos_sub_sin, dftKernel_mirror L p m hL hp]
  simp only [Complex.ofReal_mul, Complex.ofReal_ofNat]
  ring

private lemma I_mul_dftKernel_sub_mirror (L p m : ℕ) (hL : 0 < L) (hp : p ≤ L) :
    Complex.I * (dftKernel L p m - dftKernel L (L - p) m) =
      ↑(2 * Real.sin (2 * Real.pi * (p * m : ℝ) / (L : ℝ))) := by
  rw [dftKernel_eq_cos_sub_sin, dftKernel_mirror L p m hL hp]
  have hI : Complex.I * Complex.I = -1 := Complex.I_mul_I
  simp only [Complex.ofReal_mul, Complex.ofReal_ofNat]
  linear_combination -2 * ↑(Real.sin (2 * Real.pi * (p * m : ℝ) / (L : ℝ))) * hI

private lemma dft_add (L : ℕ) (e₁ e₂ : ℕ → ℂ) (m : ℕ) :
    dft L (fun p => e₁ p + e₂ p) m = dft L e₁ m + dft L e₂ m := by
  simp [dft, add_mul, Finset.sum_add_distrib]

private lemma dft_sum {ι : Type*} (s : Finset ι) (L : ℕ) (f : ι → ℕ → ℂ) (m : ℕ) :
    dft L (fun p => ∑ j ∈ s, f j p) m = ∑ j ∈ s, dft L (f j) m := by
  simp only [dft, Finset.sum_mul]
  rw [Finset.sum_comm]

private lemma dft_single (L p₀ m : ℕ) (v : ℂ) (hp₀ : p₀ < L) :
    dft L (fun p => if p = p₀ then v else 0) m = v * dftKernel L p₀ m := by
  unfold dft
  rw [Finset.sum_eq_single p₀]
  · simp
  · intro p _ hne
    simp [hne]
  · intro hnot
    exact False.elim (hnot (Finset.mem_range.mpr hp₀))

/-- Whether `kind` is a discrete sine transform. -/
def isDst : R2rKind → Bool
  | .dstI | .dstII | .dstIII | .dstIV => true
  | _ => false

/-- Complex FFT embedding length for the symmetric-embedding reduction. -/
def embeddingLen : R2rKind → ℕ → ℕ
  | .dctI, n => 2 * (n - 1)
  | .dstI, n => 2 * (n + 1)
  | .dctII, n | .dctIII, n | .dstII, n | .dstIII, n => 4 * n
  | .dctIV, n | .dstIV, n => 8 * n

/-- Output DFT bin index read by the symmetric-embedding reduction. -/
def outputBin : R2rKind → ℕ → ℕ
  | .dctI, k | .dctII, k => k
  | .dctIII, k | .dctIV, k | .dstIII, k | .dstIV, k => 2 * k + 1
  | .dstI, k | .dstII, k => k + 1

/-- Single mirror-pair write at `(p₀, L - p₀)`. -/
def putPair (L p₀ : ℕ) (v : ℂ) (dst : Bool) : ℕ → ℂ := fun p =>
  (if p = p₀ then v else 0) + (if p = L - p₀ then (if dst then -v else v) else 0)

private lemma dft_putPair_false (L p₀ m : ℕ) (v : ℂ) (hp₀_pos : 0 < p₀) (hp₀_lt : p₀ < L) :
    dft L (putPair L p₀ v false) m =
      v * ↑(2 * Real.cos (2 * Real.pi * (p₀ * m : ℝ) / (L : ℝ))) := by
  have hL : 0 < L := lt_trans hp₀_pos hp₀_lt
  have hmir : L - p₀ < L := Nat.sub_lt hL hp₀_pos
  unfold putPair
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [dft_add, dft_single L p₀ m v hp₀_lt, dft_single L (L - p₀) m v hmir, ← mul_add,
      dftKernel_add_mirror L p₀ m hL (Nat.le_of_lt hp₀_lt)]

private lemma I_mul_dft_putPair_true (L p₀ m : ℕ) (v : ℂ) (hp₀_pos : 0 < p₀) (hp₀_lt : p₀ < L) :
    Complex.I * dft L (putPair L p₀ v true) m =
      v * ↑(2 * Real.sin (2 * Real.pi * (p₀ * m : ℝ) / (L : ℝ))) := by
  have hL : 0 < L := lt_trans hp₀_pos hp₀_lt
  have hmir : L - p₀ < L := Nat.sub_lt hL hp₀_pos
  unfold putPair
  simp only [↓reduceIte]
  rw [dft_add, dft_single L p₀ m v hp₀_lt, dft_single L (L - p₀) m (-v) hmir]
  calc
    Complex.I * (v * dftKernel L p₀ m + -v * dftKernel L (L - p₀) m)
        = v * (Complex.I * (dftKernel L p₀ m - dftKernel L (L - p₀) m)) := by ring
    _ = v * ↑(2 * Real.sin (2 * Real.pi * (p₀ * m : ℝ) / (L : ℝ))) := by
        rw [I_mul_dftKernel_sub_mirror L p₀ m hL (Nat.le_of_lt hp₀_lt)]

/-- Symmetric/antisymmetric complex embedding of `x` into `0 ..< embeddingLen kind n`. -/
def buildEmbedding (kind : R2rKind) (n : ℕ) (x : ℕ → ℂ) : ℕ → ℂ :=
  let L := embeddingLen kind n
  match kind with
  | .dctI => fun p =>
      (if p = 0 then x 0 else 0) +
      (if p = n - 1 then x (n - 1) else 0) +
      ∑ j ∈ Finset.Ico 1 (n - 1), putPair L j (x j) false p
  | .dctII => fun p =>
      ∑ j ∈ Finset.range n, putPair L (2 * j + 1) (x j) false p
  | .dctIII => fun p =>
      (if p = 0 then x 0 else 0) +
      ∑ j ∈ Finset.Ico 1 n, putPair L j (x j) false p
  | .dctIV => fun p =>
      ∑ j ∈ Finset.range n, putPair L (2 * j + 1) (x j) false p
  | .dstI => fun p =>
      ∑ j ∈ Finset.range n, putPair L (j + 1) (x j) true p
  | .dstII => fun p =>
      ∑ j ∈ Finset.range n, putPair L (2 * j + 1) (x j) true p
  | .dstIII => fun p =>
      (∑ j ∈ Finset.range (n - 1), putPair L (j + 1) (x j) true p) +
      (if p = n then x (n - 1) else 0)
  | .dstIV => fun p =>
      ∑ j ∈ Finset.range n, putPair L (2 * j + 1) (x j) true p

/-- Unnormalized R2R computed via `buildEmbedding` + forward DFT + `outputBin` (+ `(-im, re)`
rotation for DST). -/
noncomputable def r2rViaC2c (kind : R2rKind) (n : ℕ) (x : ℕ → ℂ) (k : ℕ) : ℂ :=
  let v := dft (embeddingLen kind n) (buildEmbedding kind n x) (outputBin kind k)
  if isDst kind then ⟨-v.im, v.re⟩ else v

private lemma neg_im_re_eq_I_mul (z : ℂ) : (⟨-z.im, z.re⟩ : ℂ) = Complex.I * z := by
  apply Complex.ext <;> simp

private lemma dftKernel_half_pi_nat (n k : ℕ) (hn : 1 ≤ n) :
    dftKernel (2 * n) n k = ↑((-1 : ℝ) ^ k) := by
  rw [dftKernel_eq_cos_sub_sin]
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hangle : 2 * Real.pi * ((n : ℝ) * (k : ℝ)) / ((2 * n : ℕ) : ℝ) = (k : ℝ) * Real.pi := by
    push_cast
    field_simp [hn0]
  rw [hangle, Real.cos_nat_mul_pi, Real.sin_nat_mul_pi]
  simp only [Complex.ofReal_zero]
  ring

private lemma I_mul_dftKernel_quarter_odd (n k : ℕ) (hn : 1 ≤ n) :
    Complex.I * dftKernel (4 * n) n (2 * k + 1) = ↑((-1 : ℝ) ^ k) := by
  rw [dftKernel_eq_cos_sub_sin]
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hangle :
      2 * Real.pi * ((n : ℝ) * ((2 * k + 1 : ℕ) : ℝ)) / ((4 * n : ℕ) : ℝ) =
        Real.pi / 2 + (k : ℝ) * Real.pi := by
    push_cast
    field_simp [hn0]
    ring
  rw [hangle, Real.cos_add_nat_mul_pi, Real.sin_add_nat_mul_pi,
      Real.cos_pi_div_two, Real.sin_pi_div_two]
  have hI : Complex.I * Complex.I = -1 := Complex.I_mul_I
  simp only [mul_zero, mul_one, Complex.ofReal_zero]
  calc
    Complex.I * (0 - ↑((-1 : ℝ) ^ k) * Complex.I)
        = -(Complex.I * Complex.I) * ↑((-1 : ℝ) ^ k) := by ring
    _ = ↑((-1 : ℝ) ^ k) := by rw [hI]; ring

private lemma sum_dft_putPair_false {s : Finset ℕ} (L m : ℕ) (p : ℕ → ℕ) (x : ℕ → ℂ)
    (θ : ℕ → ℝ) (hp : ∀ j ∈ s, 0 < p j ∧ p j < L)
    (ha : ∀ j ∈ s, 2 * Real.pi * ((p j : ℝ) * (m : ℝ)) / (L : ℝ) = θ j) :
    dft L (fun q => ∑ j ∈ s, putPair L (p j) (x j) false q) m =
      ∑ j ∈ s, x j * ↑(2 * Real.cos (θ j)) := by
  rw [dft_sum]
  exact Finset.sum_congr rfl fun j hj => by
    rw [dft_putPair_false L (p j) m (x j) (hp j hj).1 (hp j hj).2, ha j hj]

private lemma sum_I_mul_dft_putPair_true {s : Finset ℕ} (L m : ℕ) (p : ℕ → ℕ) (x : ℕ → ℂ)
    (θ : ℕ → ℝ) (hp : ∀ j ∈ s, 0 < p j ∧ p j < L)
    (ha : ∀ j ∈ s, 2 * Real.pi * ((p j : ℝ) * (m : ℝ)) / (L : ℝ) = θ j) :
    Complex.I * dft L (fun q => ∑ j ∈ s, putPair L (p j) (x j) true q) m =
      ∑ j ∈ s, x j * ↑(2 * Real.sin (θ j)) := by
  rw [dft_sum, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j hj => by
    rw [I_mul_dft_putPair_true L (p j) m (x j) (hp j hj).1 (hp j hj).2, ha j hj]

private lemma r2r_dctI (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 2 ≤ n) :
    r2rViaC2c .dctI n x k = r2r .dctI n x k := by
  have hnm1 : ((n - 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, Bool.false_eq_true, ↓reduceIte,
    embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  rw [dft_add, dft_add, dft_single _ 0 k _ (by omega), dft_single _ (n - 1) k _ (by omega),
      dftKernel_zero_left, dftKernel_half_pi_nat (n - 1) k (by omega),
      sum_dft_putPair_false _ _ (fun j => j) x (fun j => Real.pi * j * k / (n - 1 : ℕ))
        (fun j hj => by rw [Finset.mem_Ico] at hj; exact ⟨by omega, by omega⟩)
        (fun j _ => by push_cast; field_simp [hnm1])]
  have hsplit : Finset.range n = insert 0 (insert (n - 1) (Finset.Ico 1 (n - 1))) := by
    ext j; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
  rw [hsplit, Finset.sum_insert (by simp only [Finset.mem_insert, Finset.mem_Ico]; omega),
    Finset.sum_insert (by simp)]
  simp only [↓reduceIte, Complex.ofReal_one, show n - 1 ≠ 0 by omega]
  have hc : ∑ j ∈ Finset.Ico 1 (n - 1),
      x j * ↑(if j = 0 then (1 : ℝ) else if j = n - 1 then (-1 : ℝ) ^ k
              else 2 * Real.cos (Real.pi * (j : ℝ) * (k : ℝ) / ((n - 1 : ℕ) : ℝ))) =
      ∑ j ∈ Finset.Ico 1 (n - 1),
        x j * ↑(2 * Real.cos (Real.pi * (j : ℝ) * (k : ℝ) / ((n - 1 : ℕ) : ℝ))) :=
    Finset.sum_congr rfl fun j hj => by
      rw [Finset.mem_Ico] at hj; simp only [show j ≠ 0 by omega, show j ≠ n - 1 by omega, ↓reduceIte]
  rw [hc]; ring

private lemma r2r_dctII (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 1 ≤ n) :
    r2rViaC2c .dctII n x k = r2r .dctII n x k := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, Bool.false_eq_true, ↓reduceIte,
    embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  exact sum_dft_putPair_false _ _ (2 * · + 1) x (fun j => Real.pi * (j + 1 / 2) * k / n)
    (fun j hj => by rw [Finset.mem_range] at hj; omega)
    (fun j _ => by push_cast; field_simp [hn0]; ring)

private lemma r2r_dctIII (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 1 ≤ n) :
    r2rViaC2c .dctIII n x k = r2r .dctIII n x k := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, Bool.false_eq_true, ↓reduceIte,
    embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  rw [dft_add, dft_single _ 0 _ _ (by omega), dftKernel_zero_left,
      sum_dft_putPair_false _ _ (fun j => j) x (fun j => Real.pi * j * (k + 1 / 2) / n)
        (fun j hj => by rw [Finset.mem_Ico] at hj; exact ⟨by omega, by omega⟩)
        (fun j _ => by push_cast; field_simp [hn0]; ring)]
  have hsplit : Finset.range n = insert 0 (Finset.Ico 1 n) := by
    ext j; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
  rw [hsplit, Finset.sum_insert (by simp)]
  simp only [↓reduceIte, Complex.ofReal_one]
  exact congrArg (x 0 * 1 + ·) (Finset.sum_congr rfl fun j hj => by
    rw [Finset.mem_Ico] at hj; simp [show j ≠ 0 by omega])

private lemma r2r_dctIV (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 1 ≤ n) :
    r2rViaC2c .dctIV n x k = r2r .dctIV n x k := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, Bool.false_eq_true, ↓reduceIte,
    embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  exact sum_dft_putPair_false _ _ (2 * · + 1) x (fun j => Real.pi * (j + 1 / 2) * (k + 1 / 2) / n)
    (fun j hj => by rw [Finset.mem_range] at hj; omega)
    (fun j _ => by push_cast; field_simp [hn0]; ring)

private lemma r2r_dstI (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 1 ≤ n) :
    r2rViaC2c .dstI n x k = r2r .dstI n x k := by
  have hnp1 : ((n + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, ↓reduceIte, embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  rw [neg_im_re_eq_I_mul]
  exact sum_I_mul_dft_putPair_true _ _ (· + 1) x (fun j => Real.pi * (j + 1) * (k + 1) / (n + 1 : ℕ))
    (fun j hj => by rw [Finset.mem_range] at hj; omega)
    (fun j _ => by push_cast; field_simp [hnp1])

private lemma r2r_dstII (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 1 ≤ n) :
    r2rViaC2c .dstII n x k = r2r .dstII n x k := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, ↓reduceIte, embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  rw [neg_im_re_eq_I_mul]
  exact sum_I_mul_dft_putPair_true _ _ (2 * · + 1) x (fun j => Real.pi * (j + 1 / 2) * (k + 1) / n)
    (fun j hj => by rw [Finset.mem_range] at hj; omega)
    (fun j _ => by push_cast; field_simp [hn0]; ring)

private lemma r2r_dstIII (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 1 ≤ n) :
    r2rViaC2c .dstIII n x k = r2r .dstIII n x k := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, ↓reduceIte, embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  rw [neg_im_re_eq_I_mul, dft_add, mul_add, dft_single _ n _ _ (by omega),
      show Complex.I * (x (n - 1) * dftKernel (4 * n) n (2 * k + 1)) = x (n - 1) * ↑((-1 : ℝ) ^ k) by
        rw [← mul_left_comm, I_mul_dftKernel_quarter_odd n k hn],
      sum_I_mul_dft_putPair_true _ _ (· + 1) x (fun j => Real.pi * (j + 1) * (k + 1 / 2) / n)
        (fun j hj => by rw [Finset.mem_range] at hj; omega)
        (fun j _ => by push_cast; field_simp [hn0]; ring)]
  have hsplit : Finset.range n = insert (n - 1) (Finset.range (n - 1)) := by
    ext j; simp only [Finset.mem_range, Finset.mem_insert]; omega
  rw [hsplit, Finset.sum_insert (by simp)]
  simp only [↓reduceIte]
  have hc : ∑ j ∈ Finset.range (n - 1),
      x j * ↑(if j = n - 1 then (-1 : ℝ) ^ k
              else 2 * Real.sin (Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ))) =
      ∑ j ∈ Finset.range (n - 1),
        x j * ↑(2 * Real.sin (Real.pi * ((j : ℝ) + 1) * ((k : ℝ) + 1 / 2) / (n : ℝ))) :=
    Finset.sum_congr rfl fun j hj => by
      rw [Finset.mem_range] at hj; simp only [show j ≠ n - 1 by omega, ↓reduceIte]
  rw [hc]; ring

private lemma r2r_dstIV (n : ℕ) (x : ℕ → ℂ) (k : ℕ) (hn : 1 ≤ n) :
    r2rViaC2c .dstIV n x k = r2r .dstIV n x k := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  simp only [r2rViaC2c, isDst, ↓reduceIte, embeddingLen, outputBin, buildEmbedding, r2r, r2rCoeff]
  rw [neg_im_re_eq_I_mul]
  exact sum_I_mul_dft_putPair_true _ _ (2 * · + 1) x
    (fun j => Real.pi * (j + 1 / 2) * (k + 1 / 2) / n)
    (fun j hj => by rw [Finset.mem_range] at hj; omega)
    (fun j _ => by push_cast; field_simp [hn0]; ring)

/-- `r2rViaC2c` satisfies `PencilSpec.r2r` for all 8 kinds, every valid length, every complex
input `x`, and every output index `k`. -/
theorem r2rViaC2c_eq_spec (kind : R2rKind) (n : ℕ) (x : ℕ → ℂ) (k : ℕ)
    (hn : kind.ValidLen n) :
    r2rViaC2c kind n x k = r2r kind n x k := by
  cases kind with
  | dctI => exact r2r_dctI n x k hn
  | dctII => exact r2r_dctII n x k hn
  | dctIII => exact r2r_dctIII n x k hn
  | dctIV => exact r2r_dctIV n x k hn
  | dstI => exact r2r_dstI n x k hn
  | dstII => exact r2r_dstII n x k hn
  | dstIII => exact r2r_dstIII n x k hn
  | dstIV => exact r2r_dstIV n x k hn

/-- Explicitly enumerated list of array slots mirroring `buildEmbedding`'s write positions
(maintained alongside `buildEmbedding`, not derived from it). -/
def writtenIndices (kind : R2rKind) (n : ℕ) : List ℕ :=
  let L := embeddingLen kind n
  let pairs (ps : List ℕ) := ps.flatMap fun p => [p, L - p]
  match kind with
  | .dctI => 0 :: (n - 1) :: pairs ((List.range (n - 2)).map (· + 1))
  | .dctII | .dctIV | .dstII | .dstIV => pairs ((List.range n).map fun j => 2 * j + 1)
  | .dctIII => 0 :: pairs ((List.range (n - 1)).map (· + 1))
  | .dstI => pairs ((List.range n).map (· + 1))
  | .dstIII => n :: pairs ((List.range (n - 1)).map (· + 1))

private lemma pairs_nodup_and_lt {L : ℕ} {ps : List ℕ}
    (hnd : ps.Nodup) (hpos : ∀ p ∈ ps, 0 < p) (hhalf : ∀ p ∈ ps, 2 * p < L) :
    (ps.flatMap fun p => [p, L - p]).Nodup ∧
      ∀ q ∈ (ps.flatMap fun p => [p, L - p]), q < L := by
  constructor
  · induction ps with
    | nil => simp
    | cons a t ih =>
      rw [List.nodup_cons] at hnd
      simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.nodup_cons,
        List.mem_cons, List.mem_flatMap, not_or]
      have ha_pos : 0 < a := hpos a (by simp)
      have ha_half : 2 * a < L := hhalf a (by simp)
      refine ⟨⟨by omega, ?_⟩, ?_, ih hnd.2 (fun p hp => hpos p (by simp [hp]))
          (fun p hp => hhalf p (by simp [hp]))⟩
      · rintro ⟨p, hp, hq⟩
        have hp_half : 2 * p < L := hhalf p (by simp [hp])
        simp only [List.not_mem_nil, or_false] at hq
        rcases hq with rfl | hEq
        · exact hnd.1 hp
        · omega
      · rintro ⟨p, hp, hq⟩
        have hp_half : 2 * p < L := hhalf p (by simp [hp])
        simp only [List.not_mem_nil, or_false] at hq
        rcases hq with hEq | hEq
        · omega
        · have : a = p := by omega
          subst this
          exact hnd.1 hp
  · intro q hq
    simp only [List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with ⟨p, hp, hq | hq⟩
    · have := hhalf p hp; omega
    · have := hpos p hp; have := hhalf p hp; omega

/-- Every slot enumerated in `writtenIndices kind n` is strictly below `embeddingLen kind n` and
appears at most once. -/
theorem writtenIndices_nodup_and_in_bounds (kind : R2rKind) (n : ℕ) (hn : kind.ValidLen n) :
    (writtenIndices kind n).Nodup ∧ ∀ q ∈ writtenIndices kind n, q < embeddingLen kind n := by
  cases kind with
  | dctI =>
    have hn2 : 2 ≤ n := hn
    have hps := pairs_nodup_and_lt (L := 2 * (n - 1))
      (ps := (List.range (n - 2)).map (· + 1))
      (List.Nodup.map (fun _ _ h => by omega) List.nodup_range)
      (by intro p hp; simp only [List.mem_map, List.mem_range] at hp; omega)
      (by intro p hp; simp only [List.mem_map, List.mem_range] at hp; omega)
    simp only [writtenIndices, embeddingLen]
    refine ⟨?_, fun q hq => by
      simp only [List.mem_cons] at hq
      rcases hq with rfl | rfl | hq
      · omega
      · omega
      · exact hps.2 q hq⟩
    rw [List.nodup_cons, List.nodup_cons]
    refine ⟨?_, ?_, hps.1⟩
    · simp only [List.mem_cons, List.mem_flatMap, List.mem_map, List.mem_range, not_or]
      refine ⟨by omega, fun ⟨p, ⟨j, hj, hp⟩, hq⟩ => by
        simp only [List.not_mem_nil, or_false] at hq; omega⟩
    · simp only [List.mem_flatMap, List.mem_map, List.mem_range]
      rintro ⟨p, ⟨j, hj, rfl⟩, hq⟩
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hq; omega
  | dctII | dctIV | dstI | dstII | dstIV =>
    have hn1 : 1 ≤ n := hn
    simp only [writtenIndices, embeddingLen]
    exact pairs_nodup_and_lt
      (List.Nodup.map (fun _ _ h => by omega) List.nodup_range)
      (by intro p hp; simp only [List.mem_map, List.mem_range] at hp; omega)
      (by intro p hp; simp only [List.mem_map, List.mem_range] at hp; omega)
  | dctIII | dstIII =>
    have hn1 : 1 ≤ n := hn
    have hps := pairs_nodup_and_lt (L := 4 * n)
      (ps := (List.range (n - 1)).map (· + 1))
      (List.Nodup.map (fun _ _ h => by omega) List.nodup_range)
      (by intro p hp; simp only [List.mem_map, List.mem_range] at hp; omega)
      (by intro p hp; simp only [List.mem_map, List.mem_range] at hp; omega)
    simp only [writtenIndices, embeddingLen]
    refine ⟨?_, fun q hq => by
      simp only [List.mem_cons] at hq
      rcases hq with rfl | hq
      · omega
      · exact hps.2 q hq⟩
    rw [List.nodup_cons]
    refine ⟨?_, hps.1⟩
    simp only [List.mem_flatMap, List.mem_map, List.mem_range]
    rintro ⟨p, ⟨j, hj, rfl⟩, hq⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hq; omega

/-- Every output bin read by `r2rViaC2c` is strictly within `0 ..< embeddingLen kind n`. -/
theorem outputBin_lt_embeddingLen (kind : R2rKind) (n k : ℕ)
    (hn : kind.ValidLen n) (hk : k < n) :
    outputBin kind k < embeddingLen kind n := by
  cases kind <;> simp only [R2rKind.ValidLen, outputBin, embeddingLen] at hn ⊢ <;> omega

end PencilSpec.Algorithm.Fft.Reductions.R2rViaC2c
