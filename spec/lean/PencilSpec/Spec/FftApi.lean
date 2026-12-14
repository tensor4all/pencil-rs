import PencilSpec.Spec.Fft
import PencilSpec.Spec.R2cNd

/-!
# First-principles `pencil-fft` public API contracts

Complements the unnormalized exact kernel contracts (`Spec.Fft`, `Spec.R2cNd`)
with the user-visible API contracts of `crates/pencil-fft`:

- **Axis resolution** (`resolveAxis`, `resolveAxes`): empty selects `0 ..< N`
  in ascending order, negative indices count from `N`, out-of-range and
  duplicate axes are rejected, and extra axes are never selected.
- **Real-plan shape and parity** (`halfSpectrumLen`, `RfftnRequestValid`,
  `IrfftnRequestValid`): in `rfftn` / `irfftn` the real axis is the last listed
  axis, the half-spectrum extent is `n / 2 + 1`, `rfftn` requires `shape = none`,
  and `irfftn` requires an explicit positive real length `n` because `2k` and
  `2k + 1` share the same half-spectrum length (`halfSpectrum_ambiguous`).
- **Normalization** (`FftNorm`, `R2rNorm`): `FftNorm` forward and backward
  scaling factors multiply to `1 / L` (canceling the unnormalized `L * x` of
  `Spec.Fft` and `Spec.R2cNd`), whereas `R2rNorm.none` scales by `1` and
  `R2rNorm.inverse` divides both forward and inverse transforms by `L`.
- **R2R valid lengths**: DCT-I rejects length 1 (`R2rKind.ValidLen`).
- **C2R endpoint spectrum acceptance**: constrained endpoint bins are DC
  (`k = 0`) and, for even `n > 0`, Nyquist (`k = n / 2`); odd `n > 1` has only
  DC. Exact Hermitian symmetry (`im = 0` from `Spec.R2cNd`) is cleanly
  separated from the tolerance-bounded acceptance predicate
  `SpectrumPlaneAccepted`, and `exactHermitian_accepted` proves every exact
  real-input spectrum satisfies `SpectrumPlaneAccepted` for any nonnegative
  tolerances.

This module imports only `Spec.Fft` and `Spec.R2cNd`.
-/

namespace PencilSpec.Spec.FftApi

open Complex Real PencilSpec.Spec.Fft PencilSpec.Spec.R2cNd

/-! ## Axis resolution -/

/-- Resolve one signed axis index against `N` logical spatial axes.
Negative indices count from `N`; indices outside `[-N, N)` fail. -/
def resolveAxis (N : ℕ) (a : ℤ) : Option (Fin N) :=
  let resolved : ℤ := if a < 0 then (N : ℤ) + a else a
  if h : 0 ≤ resolved ∧ resolved < N then
    some ⟨resolved.toNat, by omega⟩
  else
    none

/-- Resolve a list of signed spatial axes: empty selects `[0, 1, ..., N - 1]`;
otherwise resolves in listed order and rejects out-of-bounds or duplicate axes. -/
def resolveAxes (N : ℕ) (axes : List ℤ) : Option (List (Fin N)) :=
  if axes.isEmpty then
    some (List.finRange N)
  else
    axes.foldlM
      (fun acc a =>
        match resolveAxis N a with
        | none => none
        | some idx => if idx ∈ acc then none else some (acc ++ [idx]))
      []

theorem resolveAxes_empty (N : ℕ) :
    resolveAxes N [] = some (List.finRange N) := by
  simp [resolveAxes]

private theorem foldlM_resolve_nodup (N : ℕ) (axes : List ℤ) :
    ∀ acc out, acc.Nodup →
      axes.foldlM
        (fun acc a =>
          match resolveAxis N a with
          | none => none
          | some idx => if idx ∈ acc then none else some (acc ++ [idx]))
        acc = some out →
      out.Nodup := by
  induction axes with
  | nil =>
      intro acc out hnd h
      simp only [List.foldlM_nil, Option.pure_def, Option.some.injEq] at h
      exact h ▸ hnd
  | cons a rest ih =>
      intro acc out hnd h
      simp only [List.foldlM_cons, Option.bind_eq_bind] at h
      cases hres : resolveAxis N a with
      | none => simp [hres] at h
      | some idx =>
          simp only [hres] at h
          by_cases hmem : idx ∈ acc
          · simp [hmem] at h
          · simp only [hmem, ↓reduceIte, Option.bind_some] at h
            have hnd' : (acc ++ [idx]).Nodup := by
              rw [List.nodup_append]
              refine ⟨hnd, List.nodup_singleton idx, ?_⟩
              intro x hx y hy
              simp only [List.mem_singleton] at hy
              subst hy
              intro hEq
              exact hmem (hEq ▸ hx)
            exact ih (acc ++ [idx]) out hnd' h

/-- Every accepted resolved axis list has no duplicate axes. -/
theorem resolveAxes_nodup (N : ℕ) (axes : List ℤ) (out : List (Fin N))
    (h : resolveAxes N axes = some out) : out.Nodup := by
  unfold resolveAxes at h
  by_cases hemp : axes.isEmpty
  · simp only [hemp, ↓reduceIte, Option.some.injEq] at h
    exact h ▸ List.nodup_finRange N
  · simp only [hemp, Bool.false_eq_true, ↓reduceIte] at h
    exact foldlM_resolve_nodup N axes [] out List.nodup_nil h

/-! ## Real-plan half-spectrum shape and parity -/

/-- Half-spectrum extent along a real transform axis of length `n`. -/
def halfSpectrumLen (n : ℕ) : ℕ := n / 2 + 1

/-- Even length `2 * (k + 1)` and odd length `2 * (k + 1) + 1` share the same
half-spectrum extent `k + 2`, so `irfftn` cannot infer `n` from the spectrum
shape alone and must take an explicit real length. -/
theorem halfSpectrum_ambiguous (k : ℕ) :
    halfSpectrumLen (2 * (k + 1)) = halfSpectrumLen (2 * (k + 1) + 1) ∧
    2 * (k + 1) ≠ 2 * (k + 1) + 1 := by
  unfold halfSpectrumLen
  omega

/-- Valid `rfftn` plan contract: `shape` must be `none`, axes must be nonempty
and valid, the plan's real axis is the **last** resolved axis (`resolved.getLast`),
its extent is positive, and `outputShape` halves only `realAxis` to
`halfSpectrumLen (inputShape realAxis)` while leaving every other axis unchanged. -/
def RfftnRequestValid (N : ℕ) (inputShape : Fin N → ℕ)
    (axes : List ℤ) (shapeOpt : Option (List ℕ))
    (realAxis : Fin N) (outputShape : Fin N → ℕ) : Prop :=
  shapeOpt = none ∧
  ∃ resolved, ∃ (hne : resolved ≠ []),
    resolveAxes N axes = some resolved ∧
    realAxis = resolved.getLast hne ∧
    0 < inputShape realAxis ∧
    ∀ a, outputShape a =
      if a = realAxis then halfSpectrumLen (inputShape a) else inputShape a

/-- Valid `irfftn` plan contract: `shape` supplies one length per listed axis,
the real axis is the **last** resolved axis (`resolved.getLast`), the input
extent on `realAxis` matches `halfSpectrumLen reqLen` with `0 < reqLen`,
transverse listed axes match `inputShape` (no padding/cropping), and
`outputShape` restores `reqLen` on `realAxis` while preserving all other axes. -/
def IrfftnRequestValid (N : ℕ) (inputShape : Fin N → ℕ)
    (axes : List ℤ) (shapeOpt : Option (List ℕ))
    (realAxis : Fin N) (outputShape : Fin N → ℕ) : Prop :=
  ∃ resolved lengths, ∃ (hne : resolved ≠ []),
    resolveAxes N axes = some resolved ∧
    realAxis = resolved.getLast hne ∧
    shapeOpt = some lengths ∧
    ∃ (hLen : lengths.length = resolved.length),
      (∀ (i : ℕ) (hi : i < resolved.length),
        let axis := resolved[i]
        let reqLen := lengths[i]'(hLen.symm ▸ hi)
        if i + 1 = resolved.length then
          0 < reqLen ∧ inputShape axis = halfSpectrumLen reqLen
        else
          reqLen = inputShape axis) ∧
      (∀ a, outputShape a =
        if a = realAxis then
          lengths[resolved.length - 1]'(by
            have hpos : 0 < resolved.length := List.length_pos_of_ne_nil hne
            omega)
        else
          inputShape a)

/-! ## Normalization scaling -/

/-- Complex / real FFT normalization modes matching `FftNorm`. -/
inductive FftNorm where
  | backward
  | forward
  | ortho
  deriving DecidableEq, Repr

/-- Forward-direction scaling factor for total transform length `L > 0`. -/
noncomputable def FftNorm.forwardScale (norm : FftNorm) (L : ℕ) : ℝ :=
  match norm with
  | .backward => 1
  | .forward => (L : ℝ)⁻¹
  | .ortho => (Real.sqrt (L : ℝ))⁻¹

/-- Backward-direction scaling factor for total transform length `L > 0`. -/
noncomputable def FftNorm.backwardScale (norm : FftNorm) (L : ℕ) : ℝ :=
  match norm with
  | .backward => (L : ℝ)⁻¹
  | .forward => 1
  | .ortho => (Real.sqrt (L : ℝ))⁻¹

/-- For every `FftNorm` mode and `L > 0`, the forward and backward scaling
factors multiply to `L⁻¹`, canceling the unnormalized `L * x` factor. -/
theorem FftNorm.forward_mul_backward (norm : FftNorm) (L : ℕ) (hL : 0 < L) :
    norm.forwardScale L * norm.backwardScale L = (L : ℝ)⁻¹ := by
  have hpos : (0 : ℝ) < L := by exact_mod_cast hL
  cases norm with
  | backward => simp [forwardScale, backwardScale]
  | forward => simp [forwardScale, backwardScale]
  | ortho =>
      simp only [forwardScale, backwardScale]
      rw [← mul_inv, Real.mul_self_sqrt (le_of_lt hpos)]

/-- R2R / DHT normalization modes matching `R2rNorm`. -/
inductive R2rNorm where
  | none
  | inverse
  deriving DecidableEq, Repr

/-- R2R / DHT scaling factor for logical transform product `L > 0`. -/
noncomputable def R2rNorm.scale (norm : R2rNorm) (L : ℕ) : ℝ :=
  match norm with
  | .none => 1
  | .inverse => (L : ℝ)⁻¹

/-- DCT-I rejects length 1; all other R2R kinds accept any `n ≥ 1`. -/
theorem dct1_rejects_len_one : ¬ R2rKind.ValidLen .dctI 1 := by
  simp [R2rKind.ValidLen]

/-! ## C2R endpoint constraints and spectrum acceptance -/

/-- Constrained frequency bins on a length-`n` C2R real axis:
DC (`k = 0`) is always constrained (for `n > 0`); Nyquist (`k = n / 2`) is
constrained iff `n` is even and positive. Odd `n > 1` has no constrained final
bin. -/
def IsConstrainedEndpoint (n k : ℕ) : Prop :=
  (0 < n ∧ k = 0) ∨ (0 < n ∧ 2 ∣ n ∧ k = n / 2)

theorem odd_gt_one_only_dc (n k : ℕ) (hodd : ¬ 2 ∣ n) :
    IsConstrainedEndpoint n k ↔ 0 < n ∧ k = 0 := by
  unfold IsConstrainedEndpoint
  constructor
  · rintro (h | ⟨_, heven, _⟩)
    · exact h
    · exact absurd heven hodd
  · exact Or.inl

/-- Tolerance-bounded acceptance for one constrained endpoint plane (modeling
`spectrum.rs`'s `absolute_ok || relative_ok`, separated from exact Hermitian
symmetry). -/
def SpectrumPlaneAccepted (absTol relTol maxIm normRe normIm : ℝ) : Prop :=
  0 ≤ absTol ∧ 0 ≤ relTol ∧ 0 ≤ maxIm ∧ 0 ≤ normRe ∧ 0 ≤ normIm ∧
    (maxIm ≤ absTol ∨ normIm ≤ relTol * normRe)

/-- Any exact Hermitian endpoint plane (`maxIm = 0`, `normIm = 0`, as guaranteed
for real inputs by `Spec.R2cNd.dft_real_dc_im_zero` and
`Spec.R2cNd.dft_real_nyquist_im_zero`) is accepted for every nonnegative
tolerance pair. -/
theorem exactHermitian_accepted (absTol relTol normRe : ℝ)
    (habs : 0 ≤ absTol) (hrel : 0 ≤ relTol) (hre : 0 ≤ normRe) :
    SpectrumPlaneAccepted absTol relTol 0 normRe 0 :=
  ⟨habs, hrel, le_refl 0, hre, le_refl 0, Or.inl habs⟩

end PencilSpec.Spec.FftApi
