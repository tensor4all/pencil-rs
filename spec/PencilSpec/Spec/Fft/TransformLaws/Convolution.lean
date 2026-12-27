import PencilSpec.Spec.Fft.TransformLaws.Inversion

/-! Circular convolution and pointwise products of spectra. -/
namespace PencilSpec.Spec.Fft.TransformLaws.Convolution

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Spec.Fft.DistributedFft
open TransformLaws.Kernels TransformLaws.Inversion
open Finset

variable {N : ℕ}

private lemma r2cNd_eq_list (p : Plan N) (a : Fin N) (ha : a = p.axes.getLast p.nonempty)
    (x : Coord N → ℝ) : r2cNd p a x =
      applyAxisList p.full p.axes (fourierKernel .forward p.full) fun g => (x g : ℂ) := by
  conv_rhs => rw [← List.dropLast_append_getLast p.nonempty, ← ha]
  simp only [applyAxisList, List.foldr_append]
  rfl

/-- Circular convolution along each listed axis; unlisted (batch) axes multiply pointwise. -/
noncomputable def circConv (s : Coord N) : List (Fin N) → Field N → Field N → Field N
  | [], x, y => fun g => x g * y g
  | a :: l, x, y => fun g => ∑ j ∈ range (s a), circConv s l
      (fun g => x (Function.update g a j))
      (fun g => y (Function.update g a ((g a + (s a - j)) % s a))) g

private lemma circConv_cons (s : Coord N) (a : Fin N) (l : List (Fin N)) (x y : Field N)
    (g : Coord N) : circConv s (a :: l) x y g = ∑ j ∈ range (s a), circConv s l
      (fun g => x (Function.update g a j))
      (fun g => y (Function.update g a ((g a + (s a - j)) % s a))) g := rfl

private lemma circConv_update (s : Coord N) (l : List (Fin N)) (x y : Field N) (a : Fin N)
    (ha : a ∉ l) (k : ℕ) (g : Coord N) : circConv s l x y (Function.update g a k) =
      circConv s l (fun g => x (Function.update g a k)) (fun g => y (Function.update g a k)) g := by
  induction l generalizing x y with
  | nil => rfl
  | cons b l ih =>
    have h : a ≠ b ∧ a ∉ l := by simpa using ha
    simp only [circConv_cons]
    refine sum_congr rfl fun j _ => ?_
    rw [ih _ _ h.2]
    simp only [Function.update_comm h.1, Function.update_of_ne h.1.symm]

/-- The kernels are characters of `ℤ / n`. -/
private lemma fourier_character (d : MathDir) (s : Coord N) (a : Fin N) (j m k q : ℕ)
    (h : (j + m) % s a = k % s a) (hs : 0 < s a) :
    fourierKernel d s a k q = fourierKernel d s a j q * fourierKernel d s a m q := by
  have key : dftKernel (s a) k q = dftKernel (s a) j q * dftKernel (s a) m q := by
    obtain ⟨t, ht⟩ : ∃ t : ℤ, (j : ℤ) + m - k = s a * t := by
      have : (k : ℤ) ≡ (j + m : ℕ) [ZMOD s a] := (Int.natCast_modEq_iff.mpr h.symm)
      obtain ⟨t, ht⟩ := this.dvd
      exact ⟨t, by push_cast at ht; exact ht⟩
    have hs0 : (s a : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
    have ht : (j : ℂ) + m = k + s a * t := by
      have := congrArg (Int.cast (R := ℂ)) ht
      push_cast at this; linear_combination this
    rw [dftKernel, dftKernel, dftKernel, ← Complex.exp_add, Complex.exp_eq_exp_iff_exists_int]
    refine ⟨t * q, ?_⟩
    push_cast; field_simp
    linear_combination (q : ℂ) * ht
  cases d <;> simp only [fourierKernel, key, map_mul]

/-- The transform of a circular convolution is the pointwise product. -/
private lemma applyAxisList_circConv (d : MathDir) (s : Coord N) (l : List (Fin N)) (hl : l.Nodup)
    (x y : Field N) (g : Coord N) :
    applyAxisList s l (fourierKernel d s) (circConv s l x y) g =
      applyAxisList s l (fourierKernel d s) x g * applyAxisList s l (fourierKernel d s) y g := by
  induction l generalizing x y g with
  | nil => rfl
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.mp hl
    set F := fourierKernel d s
    have line (k) : applyAxisList s l F (circConv s (a :: l) x y) (Function.update g a k) =
        ∑ j ∈ range (s a), applyAxisList s l F x (Function.update g a j) *
          applyAxisList s l F y (Function.update g a ((k + (s a - j)) % s a)) := by
      rw [applyAxisList_update s l F _ a ha]
      simp only [circConv_cons, circConv_update s l _ _ a ha, Function.update_self,
        Function.update_idem]
      rw [applyAxisList_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [ih hl, applyAxisList_update s l F x a ha, applyAxisList_update s l F y a ha]
    simp only [applyAxisList_cons, applyAxis, line]
    simp only [sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun j hj => ?_
    have hj := mem_range.mp hj
    have hs : 0 < s a := by omega
    rw [mul_sum]
    refine sum_nbij' (fun k => (k + (s a - j)) % s a) (fun m => (m + j) % s a)
      (fun k _ => mem_range.mpr (Nat.mod_lt _ hs)) (fun m _ => mem_range.mpr (Nat.mod_lt _ hs))
      (fun k hk => ?_) (fun m hm => ?_) (fun k hk => ?_)
    · have hk := mem_range.mp hk
      rw [Nat.mod_add_mod, show k + (s a - j) + j = k + s a by omega, Nat.add_mod_right,
        Nat.mod_eq_of_lt hk]
    · have hm := mem_range.mp hm
      rw [Nat.mod_add_mod, show m + j + (s a - j) = m + s a by omega, Nat.add_mod_right,
        Nat.mod_eq_of_lt hm]
    · have := fourier_character d s a j ((k + (s a - j)) % s a) k (g a)
        (by rw [Nat.add_mod_mod, show j + (k + (s a - j)) = k + s a by omega, Nat.add_mod_right]) hs
      simp only [F, this]; ring

theorem c2c_convolution (p : Plan N) (d : ApiDir) (norm : FftNorm) (ht : p.transform = .c2c norm)
    (x y : Field N) (g : Coord N) :
    p.scale d * globalTransform p d (circConv p.full p.axes x y) g =
      globalTransform p d x g * globalTransform p d y g := by
  simp only [globalTransform, ht, applyAxisList_circConv _ p.full p.axes p.distinct]; ring

private lemma circConv_real (s : Coord N) (l : List (Fin N)) (x y : Coord N → ℝ) (g : Coord N) :
    (circConv s l (fun g => (x g : ℂ)) (fun g => (y g : ℂ)) g).im = 0 := by
  induction l generalizing x y g with
  | nil => simp [circConv]
  | cons a l ih =>
    rw [circConv_cons, Complex.im_sum]
    refine sum_eq_zero fun j _ => ?_
    exact ih (fun g => x (Function.update g a j))
      (fun g => y (Function.update g a ((g a + (s a - j)) % s a))) g

theorem circConv_congr (s : Coord N) (l : List (Fin N)) (x x' y y' : Field N)
    (g : Coord N)
    (hx : ∀ g', (∀ a ∈ l, g' a < s a) → (∀ a ∉ l, g' a = g a) → x g' = x' g')
    (hy : ∀ g', (∀ a ∈ l, g' a < s a) → (∀ a ∉ l, g' a = g a) → y g' = y' g') :
    circConv s l x y g = circConv s l x' y' g := by
  induction l generalizing x x' y y' g with
  | nil => simp [circConv, hx g (by simp) (by simp), hy g (by simp) (by simp)]
  | cons a l ih =>
    simp only [circConv_cons]
    refine sum_congr rfl fun j hj => ?_
    have hj' : j < s a := mem_range.mp hj
    have hs : 0 < s a := by omega
    refine ih _ _ _ _ g (fun g' h1 h2 => hx _ (fun b hb => ?_) fun b hb => ?_)
      (fun g' h1 h2 => hy _ (fun b hb => ?_) fun b hb => ?_)
    · by_cases e : b = a
      · subst e; simp [hj']
      · simp [e, h1 b (by simpa [e] using hb)]
    · have : b ≠ a ∧ b ∉ l := by simpa using hb
      simp [this.1, h2 b this.2]
    · by_cases e : b = a
      · subst e; simp [Nat.mod_lt _ hs]
      · simp [e, h1 b (by simpa [e] using hb)]
    · have : b ≠ a ∧ b ∉ l := by simpa using hb
      simp [this.1, h2 b this.2]

/-- The convolution of stored real fields is real, up to values outside the box. -/
private lemma circConv_re {p : Plan N} {d : ApiDir} {a : Fin N} (hr : p.transform.realAxis = some a)
    (hd : p.transform.direction d = .forward) {x y : Field N} (hx : Recoverable p d x)
    (hy : Recoverable p d y) (g : Coord N) (hg : ∀ i, g i < p.full i) :
    circConv p.full p.axes x y g =
      circConv p.full p.axes (fun g => ((x g).re : ℂ)) (fun g => ((y g).re : ℂ)) g := by
  have inside (g' : Coord N) (h1 : ∀ b ∈ p.axes, g' b < p.full b) (h2 : ∀ b ∉ p.axes, g' b = g b)
      (b : Fin N) : g' b < p.full b := by
    by_cases m : b ∈ p.axes
    · exact h1 b m
    · rw [h2 b m]; exact hg b
  exact circConv_congr _ _ _ _ _ _ g
    (fun g' h1 h2 => recoverable_re hr hd hx g' (inside g' h1 h2))
    (fun g' h1 h2 => recoverable_re hr hd hy g' (inside g' h1 h2))

/-- Real inputs in either API orientation of the real-to-half-spectrum call. -/
theorem r2c_convolution (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .forward)
    (x y : Field N) (hx : Recoverable p d x) (hy : Recoverable p d y) (g : Coord N)
    (hg : ∀ i, g i < p.endpoint d.flip i) :
    p.scale d * globalTransform p d (circConv p.full p.axes x y) g =
      globalTransform p d x g * globalTransform p d y g := by
  have ha := realAxis_last hp hr
  rw [globalTransform_congr p hp d _ _ (fun g hg => circConv_re hr hd hx hy g
    (by rwa [endpoint_real hd] at hg)) g hg, transform_re hr hd x, transform_re hr hd y]
  have re : (fun g => ((circConv p.full p.axes (fun g => ((x g).re : ℂ))
      (fun g => ((y g).re : ℂ)) g).re : ℂ)) = circConv p.full p.axes (fun g => ((x g).re : ℂ))
      fun g => ((y g).re : ℂ) :=
    funext fun g => Complex.ext rfl (circConv_real p.full p.axes _ _ g).symm
  simp only [transform_forward hr hd, r2cNd_eq_list p a ha, re]
  rw [applyAxisList_circConv _ p.full p.axes p.distinct]
  simp only [Complex.ofReal_re]; ring

/-- Multiplying spectra and transforming back computes the circular convolution. -/
private lemma convolution_by_spectrum (p : Plan N) (hp : ValidTransform p) (d : ApiDir)
    (x y : Field N) (conv : ∀ g, (∀ i, g i < p.endpoint d.flip i) →
      p.scale d * globalTransform p d (circConv p.full p.axes x y) g =
        globalTransform p d x g * globalTransform p d y g)
    (rec : Recoverable p d (circConv p.full p.axes x y))
    (g : Coord N) (hg : ∀ a, g a < p.endpoint d a) :
    globalTransform p d.flip (fun k => globalTransform p d x k * globalTransform p d y k) g =
      p.scale d * roundTripScale p * circConv p.full p.axes x y g := by
  have flip : d.flip.flip = d := by cases d <;> rfl
  rw [globalTransform_congr p hp d.flip _ (fun k =>
      ((p.scale d : ℝ) : ℂ) * globalTransform p d (circConv p.full p.axes x y) k +
        ((0 : ℝ) : ℂ) * (0 : Field N) k) (fun k hk => by rw [← conv k hk]; simp) g
      (by rwa [flip]), globalTransform_linear]
  dsimp only
  rw [globalTransform_round_trip p hp d _ rec g hg]
  simp [mul_assoc]

theorem c2c_convolution_by_spectrum (p : Plan N) (hp : ValidTransform p) (d : ApiDir)
    (norm : FftNorm) (ht : p.transform = .c2c norm) (x y : Field N) (g : Coord N)
    (hg : ∀ a, g a < p.full a) :
    globalTransform p d.flip (fun k => globalTransform p d x k * globalTransform p d y k) g =
      p.scale d * circConv p.full p.axes x y g := by
  have hr : p.transform.realAxis = none := by rw [ht]; rfl
  rw [convolution_by_spectrum p hp d x y (fun g _ => c2c_convolution p d norm ht x y g)
    (by unfold Recoverable; rw [hr]; trivial) g (by rwa [endpoint_none hr])]
  simp [roundTripScale, ht]

theorem r2c_convolution_by_spectrum (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .forward)
    (x y : Field N) (hx : Recoverable p d x) (hy : Recoverable p d y) (g : Coord N)
    (hg : ∀ a, g a < p.full a) :
    globalTransform p d.flip (fun k => globalTransform p d x k * globalTransform p d y k) g =
      p.scale d * circConv p.full p.axes x y g := by
  rw [convolution_by_spectrum p hp d x y (r2c_convolution p hp d a hr hd x y hx hy)
    (by
      unfold Recoverable
      rw [hr, hd]
      intro g hg
      rw [circConv_re hr hd hx hy g hg]
      exact circConv_real p.full p.axes _ _ g) g
    (by rwa [endpoint_real hd])]
  have one : roundTripScale p = 1 := by
    unfold roundTripScale; cases ht : p.transform <;> simp_all [Transform.realAxis]
  simp [one]

end PencilSpec.Spec.Fft.TransformLaws.Convolution
