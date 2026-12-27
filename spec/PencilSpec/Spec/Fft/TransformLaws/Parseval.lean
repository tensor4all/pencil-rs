import PencilSpec.Spec.Fft.TransformLaws.Inversion

/-! Energy of `globalTransform`, with the weights of stored endpoint terms. -/
namespace PencilSpec.Spec.Fft.TransformLaws.Parseval

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Spec.Fft.DistributedFft
open TransformLaws.Kernels TransformLaws.Inversion
open Finset

variable {N : ℕ}

/-! ## Energy -/

def box (s : Coord N) : Finset (Coord N) := Fintype.piFinset fun a => range (s a)

private lemma mem_box {s g : Coord N} : g ∈ box s ↔ ∀ a, g a < s a := by simp [box]

private lemma sum_box_axis {β : Type} [AddCommMonoid β] (s : Coord N) (a : Fin N)
    (F : Coord N → β) :
    ∑ g ∈ box s, ∑ k ∈ range (s a), F (Function.update g a k) = s a • ∑ g ∈ box s, F g := by
  rw [← card_range (s a), ← sum_const, card_range, ← sum_product', sum_comm, ← sum_product']
  have up {g k} (hg : g ∈ box s) (hk : k < s a) : Function.update g a k ∈ box s := by
    rw [mem_box] at hg ⊢; intro b
    by_cases e : b = a
    · subst e; simpa
    · simpa [e] using hg b
  refine sum_nbij' (fun q => (Function.update q.1 a q.2, q.1 a))
    (fun q => (Function.update q.1 a q.2, q.1 a)) ?_ ?_ ?_ ?_ ?_ <;>
    rintro ⟨g, k⟩ h <;> simp only [mem_product, mem_range] at h ⊢
  · exact ⟨up h.1 h.2, mem_box.mp h.1 a⟩
  · exact ⟨up h.1 h.2, mem_box.mp h.1 a⟩
  · simp
  · simp

/-- Orthogonal rows preserve the energy of one line up to `c`. -/
private lemma line_energy (n : ℕ) (K : ℕ → ℕ → ℂ) (c : ℝ)
    (h : ∀ j m, j < n → m < n →
      ∑ k ∈ range n, K j k * starRingEnd ℂ (K m k) = if j = m then (c : ℂ) else 0) (x : ℕ → ℂ) :
    ∑ k ∈ range n, ‖∑ j ∈ range n, x j * K j k‖ ^ 2 = c * ∑ j ∈ range n, ‖x j‖ ^ 2 := by
  apply Complex.ofReal_injective
  push_cast
  calc _ = ∑ k ∈ range n, ∑ j ∈ range n, ∑ m ∈ range n,
        x j * starRingEnd ℂ (x m) * (K j k * starRingEnd ℂ (K m k)) := by
        refine sum_congr rfl fun k _ => ?_
        rw [← Complex.mul_conj', map_sum, sum_mul_sum]
        exact sum_congr rfl fun j _ => sum_congr rfl fun m _ => by rw [map_mul]; ring
    _ = ∑ j ∈ range n, ∑ m ∈ range n,
        x j * starRingEnd ℂ (x m) * ∑ k ∈ range n, K j k * starRingEnd ℂ (K m k) := by
        rw [sum_comm]
        refine sum_congr rfl fun j _ => ?_
        rw [sum_comm]
        exact sum_congr rfl fun m _ => (mul_sum _ _ _).symm
    _ = ∑ j ∈ range n, ∑ m ∈ range n,
        x j * starRingEnd ℂ (x m) * (if j = m then (c : ℂ) else 0) :=
        sum_congr rfl fun j hj => sum_congr rfl fun m hm => by
          rw [h j m (mem_range.mp hj) (mem_range.mp hm)]
    _ = _ := by
        rw [mul_sum]
        refine sum_congr rfl fun j hj => ?_
        rw [← Complex.mul_conj']
        simp only [mul_ite, mul_zero, sum_ite_eq, hj, ite_true]
        ring

/-- Per-axis line identities with output weights `u` and input weights `v` tensor up. -/
private lemma applyAxisList_energy (s : Coord N) (l : List (Fin N)) (hl : l.Nodup)
    (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ) (u v : Fin N → ℕ → ℝ)
    (h : ∀ a ∈ l, ∀ x : ℕ → ℂ, ∑ k ∈ range (s a), u a k * ‖∑ j ∈ range (s a), x j * K a j k‖ ^ 2 =
      c a * ∑ j ∈ range (s a), v a j * ‖x j‖ ^ 2)
    (w : Coord N → ℝ) (hw : ∀ a ∈ l, ∀ g k, w (Function.update g a k) = w g)
    (B : Coord N) (hB : ∀ a ∈ l, B a = s a) (x : Field N) :
    ∑ g ∈ box B, w g * (l.map fun a => u a (g a)).prod * ‖applyAxisList s l K x g‖ ^ 2 =
      (l.map c).prod * ∑ g ∈ box B, w g * (l.map fun a => v a (g a)).prod * ‖x g‖ ^ 2 := by
  induction l generalizing w with
  | nil => simp [applyAxisList]
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.mp hl
    have ne {b} (hb : b ∈ l) : b ≠ a := ne_of_mem_of_not_mem hb ha
    have ih := ih hl (fun b hb => h b (by simp [hb])) (fun g => w g * v a (g a))
      (fun b hb g k => by rw [hw b (by simp [hb]), Function.update_of_ne (ne hb).symm])
      fun b hb => hB b (by simp [hb])
    rw [applyAxisList_cons]
    generalize applyAxisList s l K x = y at *
    let W : Coord N → ℝ := fun g => w g * (l.map fun b => u b (g b)).prod
    have hW (g k) : W (Function.update g a k) = W g := by
      have : (l.map fun b => u b (Function.update g a k b)) = l.map fun b => u b (g b) :=
        List.map_congr_left fun b hb => by rw [Function.update_of_ne (ne hb)]
      simp only [W, hw a (by simp), this]
    have step : ∑ g ∈ box B, W g * (u a (g a) * ‖applyAxis s a (K a) y g‖ ^ 2) =
        c a * ∑ g ∈ box B, W g * (v a (g a) * ‖y g‖ ^ 2) := by
      by_cases h0 : B a = 0
      · have : box B = ∅ := by
          rw [eq_empty_iff_forall_notMem]; intro g hg; have := mem_box.mp hg a; omega
        simp [this]
      have key := sum_box_axis B a fun g => W g * (u a (g a) * ‖applyAxis s a (K a) y g‖ ^ 2)
      have key' := sum_box_axis B a fun g => W g * (v a (g a) * ‖y g‖ ^ 2)
      simp only [nsmul_eq_mul, hW, Function.update_self, ← mul_sum] at key key'
      have hn : (B a : ℝ) ≠ 0 := by exact_mod_cast h0
      apply mul_left_cancel₀ hn
      rw [← key, mul_left_comm, ← key', mul_sum]
      refine sum_congr rfl fun g _ => ?_
      rw [mul_left_comm, hB a (by simp), ← h a (by simp)]
      simp only [applyAxis, Function.update_idem, Function.update_self]
    calc _ = ∑ g ∈ box B, W g * (u a (g a) * ‖applyAxis s a (K a) y g‖ ^ 2) :=
          sum_congr rfl fun g _ => by simp only [W, List.map_cons, List.prod_cons]; ring
      _ = c a * ∑ g ∈ box B, w g * v a (g a) * (l.map fun b => u b (g b)).prod * ‖y g‖ ^ 2 := by
          rw [step]; congr 1; exact sum_congr rfl fun g _ => by simp only [W]; ring
      _ = _ := by
          rw [ih, List.map_cons, List.prod_cons, mul_assoc]
          congr 2
          exact sum_congr rfl fun g _ => by simp only [List.map_cons, List.prod_cons]; ring

/-- Unweighted form for orthogonal rows. -/
private lemma applyAxisList_energy_one (s : Coord N) (l : List (Fin N)) (hl : l.Nodup)
    (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ) (h : ∀ a ∈ l, ∀ j m, j < s a → m < s a →
      ∑ k ∈ range (s a), K a j k * starRingEnd ℂ (K a m k) = if j = m then (c a : ℂ) else 0)
    (w : Coord N → ℝ) (hw : ∀ a ∈ l, ∀ g k, w (Function.update g a k) = w g)
    (B : Coord N) (hB : ∀ a ∈ l, B a = s a) (x : Field N) :
    ∑ g ∈ box B, w g * ‖applyAxisList s l K x g‖ ^ 2 =
      (l.map c).prod * ∑ g ∈ box B, w g * ‖x g‖ ^ 2 := by
  simpa using applyAxisList_energy s l hl K c (fun _ _ => 1) (fun _ _ => 1)
    (fun a ha x => by simpa using line_energy (s a) (K a) (c a) (h a ha) x) w hw B hB x

private lemma sum_box_split {β : Type} [AddCommMonoid β] (s : Coord N) (a : Fin N) (n : ℕ)
    (F : Coord N → β) : ∑ g ∈ box (Function.update s a n), F g =
      ∑ g ∈ box (Function.update s a 1), ∑ k ∈ range n, F (Function.update g a k) := by
  rw [← sum_product']
  refine sum_nbij' (fun g => (Function.update g a 0, g a)) (fun q => Function.update q.1 a q.2)
    ?_ ?_ ?_ ?_ ?_
  · intro g hg
    rw [mem_box] at hg
    simp only [mem_product, mem_range, mem_box]
    refine ⟨fun b => ?_, by simpa using hg a⟩
    by_cases e : b = a
    · subst e; simp
    · simpa [e] using hg b
  · rintro ⟨g, k⟩ h
    simp only [mem_product, mem_range, mem_box] at h ⊢
    intro b
    by_cases e : b = a
    · subst e; simpa using h.2
    · simpa [e] using h.1 b
  · intro g _; simp
  · rintro ⟨g, k⟩ h
    simp only [mem_product, mem_range, mem_box] at h
    have : g a = 0 := by simpa using h.1 a
    simp [← this]
  · intro g _; simp

private lemma norm_scaled (c : ℝ) (z : ℂ) : ‖(c : ℂ) * z‖ ^ 2 = c ^ 2 * ‖z‖ ^ 2 := by
  rw [norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]

open Classical in
/-- Interior bins of the stored half spectrum stand for two conjugate bins. -/
noncomputable def halfWeight (n k : ℕ) : ℝ := if IsConstrainedEndpoint n k then 1 else 2

private lemma half_energy (n : ℕ) (hn : 0 < n) (y : ℕ → ℝ) :
    ∑ k ∈ range (halfSpectrumLen n), halfWeight n k * ‖r2c n y k‖ ^ 2 =
      n * ∑ j ∈ range n, y j ^ 2 := by
  classical
  have full := line_energy n (dftKernel n) n (fun j m hj hm => by
    simpa using dft_rows n j m hj hm) fun j => (y j : ℂ)
  simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs] at full
  rw [← full]
  change _ = ∑ k ∈ range n, ‖r2c n y k‖ ^ 2
  have refl (k) (h0 : 0 < k) (hk : k < n) : ‖r2c n y (n - k)‖ = ‖r2c n y k‖ := by
    rw [r2c, dft_real_hermitian n y k hn h0 hk, Complex.norm_conj]; rfl
  have w (k) : halfWeight n k * ‖r2c n y k‖ ^ 2 = ‖r2c n y k‖ ^ 2 +
      if ¬ IsConstrainedEndpoint n k then ‖r2c n y k‖ ^ 2 else 0 := by
    unfold halfWeight; by_cases h : IsConstrainedEndpoint n k
    · simp [h]
    · simp [h]; ring
  simp only [w, sum_add_distrib, ← sum_filter]
  have le : halfSpectrumLen n ≤ n := by unfold halfSpectrumLen; omega
  rw [← sum_range_add_sum_Ico _ le]
  congr 1
  have interior (k) : (k ∈ range (halfSpectrumLen n) ∧ ¬ IsConstrainedEndpoint n k) ↔
      0 < k ∧ 2 * k < n := by
    rw [mem_range]; unfold IsConstrainedEndpoint halfSpectrumLen; omega
  have upper (k) : k ∈ Ico (halfSpectrumLen n) n ↔ n < 2 * k ∧ k < n := by
    rw [mem_Ico]; unfold halfSpectrumLen; omega
  refine sum_nbij' (fun k => n - k) (fun k => n - k) (fun k hk => ?_) (fun k hk => ?_)
    (fun k hk => ?_) (fun k hk => ?_) (fun k hk => ?_)
  all_goals simp only [mem_filter, interior, upper] at hk ⊢
  any_goals omega
  rw [refl k hk.1 (by omega)]

/-- Input weight of the endpoint terms that the FFTW convention does not double. The output weight
is the input weight of `backwardKind`. -/
noncomputable def r2rInWeight (kind : R2rKind) (n j : ℕ) : ℝ :=
  match kind with
  | .dctI => if j = 0 ∨ j = n - 1 then 1 / 2 else 1
  | .dctIII => if j = 0 then 1 / 2 else 1
  | .dstIII => if j = n - 1 then 1 / 2 else 1
  | _ => 1

private lemma r2rWeight_adj (kind : R2rKind) (n j k : ℕ) (hn : kind.ValidLen n) (hj : j < n)
    (hk : k < n) :
    r2rInWeight kind.backwardKind n k * r2rCoeff kind n j k =
      r2rInWeight kind n j * r2rCoeff kind.backwardKind n k j := by
  have h1 : 1 ≤ n := by cases kind <;> simp [R2rKind.ValidLen] at hn <;> omega
  cases kind
  · simp only [R2rKind.ValidLen] at hn
    have hn1 : n - 1 ≠ 0 := by omega
    have hn1R : ((n - 1 : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn1
    have cos_end (m : ℕ) :
        Real.cos (Real.pi * (m : ℝ) * ((n - 1 : ℕ) : ℝ) / ((n - 1 : ℕ) : ℝ)) = (-1 : ℝ) ^ m := by
      rw [mul_div_cancel_right₀ _ hn1R, mul_comm Real.pi, Real.cos_nat_mul_pi]
    simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]
    by_cases hj0 : j = 0 <;> by_cases hk0 : k = 0 <;>
      by_cases hjn : j = n - 1 <;> by_cases hkn : k = n - 1
    all_goals try omega
    all_goals simp only [hj0, hk0, hjn, hkn, hn1, true_or, or_true, or_self, ↓reduceIte,
      Nat.cast_zero, mul_zero, zero_div, Real.cos_zero, pow_zero, cos_end]
    all_goals ring_nf
  · simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]
    split_ifs with hk0
    · subst hk0; simp
    · ring_nf
  · simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]
    split_ifs with hj0
    · subst hj0; simp
    · ring_nf
  · simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]; ring_nf
  · simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]; ring_nf
  · simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]
    split_ifs with hkn
    · subst hkn
      have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
      have hcast : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by
        exact_mod_cast (show n - 1 + 1 = n by omega)
      rw [hcast, mul_div_cancel_right₀ _ hn0,
        show Real.pi * ((j : ℝ) + 1 / 2) = (j : ℝ) * Real.pi + Real.pi / 2 by ring,
        Real.sin_add_pi_div_two, Real.cos_nat_mul_pi]; ring
    · ring_nf
  · simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]
    split_ifs with hjn
    · subst hjn
      have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
      have hcast : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by
        exact_mod_cast (show n - 1 + 1 = n by omega)
      rw [hcast, mul_div_cancel_right₀ _ hn0,
        show Real.pi * ((k : ℝ) + 1 / 2) = (k : ℝ) * Real.pi + Real.pi / 2 by ring,
        Real.sin_add_pi_div_two, Real.cos_nat_mul_pi]; ring
    · ring_nf
  · simp only [R2rKind.backwardKind, r2rInWeight, r2rCoeff]; ring_nf

private lemma r2r_line_energy (kind : R2rKind) (n : ℕ) (hn : kind.ValidLen n) (x : ℕ → ℂ) :
    ∑ k ∈ range n, r2rInWeight kind.backwardKind n k * ‖r2r kind n x k‖ ^ 2 =
      (kind.normalizationFactor n : ℝ) * ∑ j ∈ range n, r2rInWeight kind n j * ‖x j‖ ^ 2 := by
  apply Complex.ofReal_injective
  push_cast
  calc _ = ∑ k ∈ range n, ∑ j ∈ range n, ∑ m ∈ range n,
        x j * starRingEnd ℂ (x m) *
          (((r2rInWeight kind.backwardKind n k * r2rCoeff kind n m k : ℝ) : ℂ) *
            r2rCoeff kind n j k) := by
        refine sum_congr rfl fun k _ => ?_
        rw [r2r, ← Complex.mul_conj', map_sum, sum_mul_sum, mul_sum]
        refine sum_congr rfl fun j _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun m _ => ?_
        simp only [map_mul, Complex.conj_ofReal]; push_cast; ring
    _ = ∑ j ∈ range n, ∑ m ∈ range n, x j * starRingEnd ℂ (x m) * ((r2rInWeight kind n m : ℝ) : ℂ) *
          ∑ k ∈ range n, (r2rCoeff kind n j k : ℂ) * r2rCoeff kind.backwardKind n k m := by
        rw [sum_comm]
        refine sum_congr rfl fun j _ => ?_
        rw [sum_comm]
        refine sum_congr rfl fun m hm => ?_
        rw [mul_sum]
        refine sum_congr rfl fun k hk => ?_
        rw [r2rWeight_adj kind n m k hn (mem_range.mp hm) (mem_range.mp hk)]
        push_cast; ring
    _ = _ := by
        rw [mul_sum]
        refine sum_congr rfl fun j hj => ?_
        have hrow (m) (hm : m < n) :
            ∑ k ∈ range n, (r2rCoeff kind n j k : ℂ) * r2rCoeff kind.backwardKind n k m =
              if j = m then (kind.normalizationFactor n : ℂ) else 0 := by
          have := congrArg Complex.ofReal (r2r_kernel_orthogonal kind n j m hn (mem_range.mp hj) hm)
          push_cast at this; rw [this]; split_ifs <;> simp
        rw [sum_congr rfl fun m hm => by rw [hrow m (mem_range.mp hm)]]
        simp only [mul_ite, mul_zero, sum_ite_eq, hj, ↓reduceIte, ← Complex.mul_conj']
        ring

private lemma same_parseval (p : Plan N) (d : ApiDir) (h : p.transform.realAxis = none)
    (u v : Fin N → ℕ → ℝ)
    (line : ∀ a ∈ p.axes, ∀ x : ℕ → ℂ,
      ∑ k ∈ range (p.full a), u a k * ‖∑ j ∈ range (p.full a), x j * sameKernel p d a j k‖ ^ 2 =
        (p.factor a : ℝ) * ∑ j ∈ range (p.full a), v a j * ‖x j‖ ^ 2) (x : Field N) :
    ∑ g ∈ box p.full, (p.axes.map fun a => u a (g a)).prod * ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.factor).prod : ℕ) *
        ∑ g ∈ box p.full, (p.axes.map fun a => v a (g a)).prod * ‖x g‖ ^ 2 := by
  have := applyAxisList_energy p.full p.axes p.distinct (sameKernel p d)
    (fun a => (p.factor a : ℝ)) u v line (fun _ => 1) (fun _ _ _ _ => rfl) p.full (fun _ _ => rfl) x
  simp only [one_mul] at this
  simp only [transform_same h, norm_scaled, mul_left_comm _ (p.scale d ^ 2), ← mul_sum]
  rw [this, mul_assoc, Nat.cast_list_prod, List.map_map]; rfl

theorem c2c_parseval (p : Plan N) (d : ApiDir) (norm : FftNorm) (ht : p.transform = .c2c norm)
    (x : Field N) : ∑ g ∈ box p.full, ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.factor).prod : ℕ) * ∑ g ∈ box p.full, ‖x g‖ ^ 2 := by
  simpa using same_parseval p d (by rw [ht]; rfl) (fun _ _ => 1) (fun _ _ => 1) (fun a _ x => by
    simpa [sameKernel, Plan.factor, ht] using
      line_energy (p.full a) _ (p.full a) (fourier_rows _ p.full a) x) x

theorem dht_parseval (p : Plan N) (d : ApiDir) (norm : R2rNorm) (ht : p.transform = .dht norm)
    (x : Field N) : ∑ g ∈ box p.full, ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.factor).prod : ℕ) * ∑ g ∈ box p.full, ‖x g‖ ^ 2 := by
  simpa using same_parseval p d (by rw [ht]; rfl) (fun _ _ => 1) (fun _ _ => 1) (fun a _ x => by
    simpa [sameKernel, Plan.factor, ht] using
      line_energy (p.full a) (fun j k => (hartley (p.full a) j k : ℂ)) (p.full a)
        (fun j m hj hm => by
        have h := congrArg Complex.ofReal (hartley_rows (p.full a) j m hj hm)
        have sym (k) : hartley (p.full a) k m = hartley (p.full a) m k := by
          unfold hartley; rw [dftKernel_comm]
        simp only [sym] at h
        simp only [Complex.conj_ofReal, ← Complex.ofReal_mul, ← Complex.ofReal_sum]
        refine h.trans ?_
        split_ifs <;> simp) x) x

/-- All eight R2R kinds, with the endpoint weights of the kind that runs in direction `d`. -/
theorem r2r_parseval (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (kind : Fin N → R2rKind)
    (norm : R2rNorm) (ht : p.transform = .r2r kind norm) (x : Field N) :
    let k := fun a => effectiveKind d (kind a)
    ∑ g ∈ box p.full, (p.axes.map fun a => r2rInWeight (k a).backwardKind (p.full a) (g a)).prod *
        ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.factor).prod : ℕ) *
        ∑ g ∈ box p.full, (p.axes.map fun a => r2rInWeight (k a) (p.full a) (g a)).prod *
          ‖x g‖ ^ 2 := by
  intro k
  refine same_parseval p d (by rw [ht]; rfl) (fun a => r2rInWeight (k a).backwardKind (p.full a))
    (fun a => r2rInWeight (k a) (p.full a)) (fun a ha x => ?_) x
  have valid : (k a).ValidLen (p.full a) := by
    have := kinds_valid hp ht a ha
    cases d
    · exact this
    · revert this; simp only [k, effectiveKind]; cases kind a <;> exact id
  have fac : p.factor a = (k a).normalizationFactor (p.full a) := by
    simp only [Plan.factor, ht, k]
    cases d
    · rfl
    · exact ((kind a).normalizationFactor_backwardKind _).symm
  have := r2r_line_energy (k a) (p.full a) valid x
  simpa only [sameKernel, ht, fac, r2r, k] using this

private lemma r2cNd_energy (p : Plan N) (a : Fin N) (ha : a = p.axes.getLast p.nonempty)
    (pos : 0 < p.full a) (x : Coord N → ℝ) :
    ∑ g ∈ box (Function.update p.full a (halfSpectrumLen (p.full a))),
        halfWeight (p.full a) (g a) * ‖r2cNd p a x g‖ ^ 2 =
      ((p.axes.map p.full).prod : ℕ) * ∑ g ∈ box p.full, x g ^ 2 := by
  have ne {b} (hb : b ∈ p.axes.dropLast) : b ≠ a := ne_of_mem_of_not_mem hb (last_notMem ha)
  simp only [r2cNd]
  rw [applyAxisList_energy_one p.full p.axes.dropLast
    (p.distinct.sublist (List.dropLast_sublist _)) _
    (fun b => (p.full b : ℝ)) (fun b _ j m hj hm => fourier_rows _ p.full b j m hj hm)
    (fun g => halfWeight (p.full a) (g a))
    (fun b hb g k => by rw [Function.update_of_ne (ne hb).symm]) _
    (fun b hb => by rw [Function.update_of_ne (ne hb)])]
  rw [sum_box_split]
  conv_rhs => rw [← Function.update_eq_self a p.full, sum_box_split]
  simp only [Function.update_idem, Function.update_self, Function.update_eq_self]
  rw [sum_congr rfl fun g _ => half_energy (p.full a) pos fun j => x (Function.update g a j),
    ← mul_sum, prod_split p ha, Nat.cast_mul, Nat.cast_list_prod, List.map_map]
  simp only [Function.comp_def]; ring

/-- Real to half spectrum: `.r2c` forward or `.c2r` inverse. Interior bins count twice. -/
theorem r2c_parseval (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .forward)
    (x : Field N) (hx : Recoverable p d x) :
    ∑ g ∈ box (p.endpoint d.flip), halfWeight (p.full a) (g a) * ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.full).prod : ℕ) * ∑ g ∈ box p.full, ‖x g‖ ^ 2 := by
  have flip := direction_flip p.transform d
  rw [hd] at flip
  simp only [endpoint_half hr flip, transform_forward hr hd, norm_scaled,
    mul_left_comm (halfWeight _ _), ← mul_sum]
  rw [r2cNd_energy p a (realAxis_last hp hr) (hp.1 a), mul_assoc]
  congr 2
  refine sum_congr rfl fun g hg => ?_
  rw [recoverable_re hr hd hx g (mem_box.mp hg), Complex.norm_real, Real.norm_eq_abs, sq_abs,
    Complex.ofReal_re]

/-- Half spectrum to real: `.c2r` forward or `.r2c` inverse. -/
theorem c2r_parseval (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (a : Fin N)
    (hr : p.transform.realAxis = some a) (hd : p.transform.direction d = .backward)
    (x : Field N) (hx : Recoverable p d x) :
    ∑ g ∈ box p.full, ‖globalTransform p d x g‖ ^ 2 =
      p.scale d ^ 2 * ((p.axes.map p.full).prod : ℕ) *
        ∑ g ∈ box (p.endpoint d), halfWeight (p.full a) (g a) * ‖x g‖ ^ 2 := by
  have ha := realAxis_last hp hr
  unfold Recoverable at hx
  rw [hr, hd] at hx
  have key := r2cNd_energy p a ha (hp.1 a) fun i => 1 * c2rNd p a x i
  have L : (((p.axes.map p.full).prod : ℕ) : ℝ) ≠ 0 := by
    have := total_pos hp; rw [factor_real hr] at this; exact_mod_cast this.ne'
  rw [endpoint_half hr hd]
  rw [sum_congr rfl fun g hg => by
    have hg := mem_box.mp hg
    rw [r2cNd_c2rNd p a ha 1 (hp.1 a) x hx g (by simpa using hg a)
      fun b hb => by simpa [hb] using hg b, norm_scaled, mul_left_comm], ← mul_sum] at key
  simp only [one_mul, sq (((p.axes.map p.full).prod : ℕ) : ℝ), mul_assoc] at key
  have key := mul_left_cancel₀ L key
  simp only [transform_backward hr hd, Complex.ofReal_mul, norm_scaled, ← mul_sum,
    Complex.norm_real, Real.norm_eq_abs, sq_abs]
  rw [mul_assoc, key]

end PencilSpec.Spec.Fft.TransformLaws.Parseval
