import PencilSpec.Spec.Fft.TransformLaws.Kernels

/-! Linearity, locality and inversion of `globalTransform`. -/
namespace PencilSpec.Spec.Fft.TransformLaws.Inversion

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Spec.Fft.DistributedFft
open TransformLaws.Kernels
open Finset

variable {N : ℕ}

/-! ## Linearity -/

private lemma c2r_linear (n : ℕ) (a b : ℝ) (X Y : ℕ → ℂ) (j : ℕ) :
    c2r n (fun k => a * X k + b * Y k) j = a * c2r n X j + b * c2r n Y j := by
  simp only [c2r, c2rExtend, ← Complex.re_ofReal_mul, ← Complex.add_re, mul_sum, ← sum_add_distrib]
  congr 1
  refine sum_congr rfl fun k _ => ?_
  split_ifs
  · ring
  · simp only [map_add, map_mul, Complex.conj_ofReal]; ring

/-- Every transform is real-linear. -/
theorem globalTransform_linear (p : Plan N) (d : ApiDir) (a b : ℝ) (x y : Field N) :
    globalTransform p d (fun g => a * x g + b * y g) =
      fun g => a * globalTransform p d x g + b * globalTransform p d y g := by
  funext g
  have real (c) : r2cNd p c (fun i => ((a : ℂ) * x i + b * y i).re) g =
      a * r2cNd p c (fun i => (x i).re) g + b * r2cNd p c (fun i => (y i).re) g := by
    unfold r2cNd
    rw [← congrFun (applyAxisList_linear _ _ _ a b _ _) g]
    congr 1; funext g
    simp only [r2c, dft, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by simp; ring
  have cplx (c) : c2rNd p c (fun g => a * x g + b * y g) g =
      a * c2rNd p c x g + b * c2rNd p c y g := by
    simp only [c2rNd, transverseInverse, applyAxisList_linear, c2r_linear]
  unfold globalTransform
  cases ht : p.transform <;> cases d <;>
    simp only [Transform.direction, applyAxisList_linear, real, cplx] <;> push_cast <;> ring

/-- Same-type transforms are complex-linear. -/
theorem globalTransform_linear_complex (p : Plan N) (d : ApiDir) (h : p.transform.realAxis = none)
    (a b : ℂ) (x y : Field N) :
    globalTransform p d (fun g => a * x g + b * y g) =
      fun g => a * globalTransform p d x g + b * globalTransform p d y g := by
  funext g
  unfold globalTransform
  cases ht : p.transform <;> rw [ht] at h <;>
    first | exact absurd h (Option.some_ne_none _) | (simp only [applyAxisList_linear]; ring)

/-! ## Inversion -/

/-- `R2rNorm` has no direction, so an R2R or DHT pair composes to `L` or `L⁻¹`, where
`L` is the product of `Plan.factor` (the logical DFT lengths) over the transformed axes. -/
noncomputable def roundTripScale (p : Plan N) : ℝ :=
  let total : ℝ := ((p.axes.map p.factor).prod : ℕ)
  match p.transform with
  | .r2r _ .none | .dht .none => total
  | .r2r _ .inverse | .dht .inverse => total⁻¹
  | _ => 1

private theorem scale_round_trip_forward (p : Plan N) (h : 0 < (p.axes.map p.factor).prod) :
    p.scale .inverse * p.scale .forward * ((p.axes.map p.factor).prod : ℕ) = roundTripScale p := by
  have h0 : (((p.axes.map p.factor).prod : ℕ) : ℝ) ≠ 0 := by exact_mod_cast h.ne'
  unfold Plan.scale roundTripScale
  cases ht : p.transform with
  | c2c norm | r2c a norm | c2r a norm =>
    simp only [Transform.direction]
    first
    | rw [mul_comm (norm.backwardScale _), norm.forward_mul_backward _ h, inv_mul_cancel₀ h0]
    | rw [norm.forward_mul_backward _ h, inv_mul_cancel₀ h0]
  | r2r kind norm | dht norm =>
    cases norm <;> simp only [R2rNorm.scale, one_mul, mul_assoc, inv_mul_cancel₀ h0, mul_one]

lemma c2r_smul (n : ℕ) (a : ℝ) (X : ℕ → ℂ) (j : ℕ) :
    c2r n (fun k => a * X k) j = a * c2r n X j := by
  simpa using c2r_linear n a 0 X X j

/-- The bins of a length-`n` real spectrum that are real: DC, and Nyquist for even `n`. -/
def IsConstrainedEndpoint (n k : ℕ) : Prop :=
  (0 < n ∧ k = 0) ∨ (0 < n ∧ 2 ∣ n ∧ k = n / 2)

/-- C2R followed by R2C recovers a half spectrum whose constrained endpoints are real. -/
private lemma r2c_c2r (n : ℕ) (Y : ℕ → ℂ) (k : ℕ) (hn : 0 < n) (hk : k < halfSpectrumLen n)
    (hY : ∀ k, IsConstrainedEndpoint n k → (Y k).im = 0) :
    r2c n (c2r n Y) k = n * Y k := by
  have hk : k < n / 2 + 1 := hk
  set E := c2rExtend n Y with hE
  let u : ℕ → ℂ := fun j => ∑ m ∈ range n, E m * starRingEnd ℂ (dftKernel n j m)
  have hu (j) : ((c2r n Y j : ℝ) : ℂ) = (u j + starRingEnd ℂ (u j)) / 2 := by
    rw [← Complex.re_eq_add_conj]; simp only [u, c2r, conj_dftKernel, hE]
  have kn : k < n := by omega
  let q := if k = 0 then 0 else n - k
  have hq : q < n := by dsimp only [q]; split_ifs <;> omega
  have refl : ∀ j < n, dftKernel n j k = starRingEnd ℂ (dftKernel n j q) := fun j hj => by
    dsimp only [q]; split_ifs with h0
    · subst h0; simp [dftKernel]
    · rw [dftKernel_conj n j k hn kn.le, Complex.conj_conj]
  have cols (a b : ℕ) (ha : a < n) (hb : b < n) :
      ∑ j ∈ range n, starRingEnd ℂ (dftKernel n j a) * dftKernel n j b =
        if a = b then (n : ℂ) else 0 := by
    simp_rw [dftKernel_comm n _ a, dftKernel_comm n _ b]; exact conj_rows n a b ha hb
  have first : ∑ j ∈ range n, u j * dftKernel n j k = n * E k := by
    simp only [u, sum_mul, mul_assoc]
    rw [sum_comm]
    simp only [← mul_sum]
    rw [sum_congr rfl fun m hm => by rw [cols m k (mem_range.mp hm) kn]]
    simp [kn, mul_comm]
  have second : ∑ j ∈ range n, starRingEnd ℂ (u j) * dftKernel n j k = n * starRingEnd ℂ (E q) := by
    have : ∑ j ∈ range n, u j * dftKernel n j q = n * E q := by
      simp only [u, sum_mul, mul_assoc]
      rw [sum_comm]
      simp only [← mul_sum]
      rw [sum_congr rfl fun m hm => by rw [cols m q (mem_range.mp hm) hq]]
      simp [hq, mul_comm]
    have := congrArg (starRingEnd ℂ) this
    rw [map_sum, map_mul, Complex.conj_natCast] at this
    rw [← this]
    exact sum_congr rfl fun j hj => by rw [map_mul, refl j (mem_range.mp hj)]
  have Ek : E k = Y k := ite_eq_left hk
  have Eq : starRingEnd ℂ (E q) = Y k := by
    have real (i) (h : IsConstrainedEndpoint n i) : starRingEnd ℂ (Y i) = Y i :=
      Complex.conj_eq_iff_im.mpr (hY i h)
    dsimp only [q]; split_ifs with h0
    · subst h0
      rw [hE, c2rExtend, ite_eq_left (by omega)]; exact real 0 (.inl ⟨hn, rfl⟩)
    · rw [hE, c2rExtend]
      split_ifs with h
      · have : n - k = k := by omega
        rw [this]; exact real k (.inr ⟨hn, by omega, by omega⟩)
      · rw [Complex.conj_conj, show n - (n - k) = k by omega]
  have half : r2c n (c2r n Y) k = (∑ j ∈ range n, u j * dftKernel n j k +
      ∑ j ∈ range n, starRingEnd ℂ (u j) * dftKernel n j k) / 2 := by
    rw [← sum_add_distrib, div_eq_mul_inv, sum_mul, r2c, dft]
    exact sum_congr rfl fun j _ => by rw [hu]; ring
  rw [half, first, second, Ek, Eq]; ring

lemma realAxis_last {p : Plan N} (h : ValidTransform p) {a : Fin N}
    (ha : p.transform.realAxis = some a) : a = p.axes.getLast p.nonempty := by
  obtain ⟨-, listed, shape, kinds, hr, h⟩ := h
  cases ht : p.transform <;> rw [ht] at h ha <;>
    simp only [Transform.realAxis, reduceCtorEq, Option.some.injEq] at ha
  · subst ha; obtain ⟨-, l, hne, hl, e, -⟩ := h
    have : l = p.axes := Option.some.inj (hl.symm.trans hr)
    subst this; exact e
  · subst ha; obtain ⟨l, -, hne, hl, e, -⟩ := h
    have : l = p.axes := Option.some.inj (hl.symm.trans hr)
    subst this; exact e

lemma kinds_valid {p : Plan N} (h : ValidTransform p) {kind norm}
    (ht : p.transform = .r2r kind norm) : ∀ a ∈ p.axes, (kind a).ValidLen (p.full a) := by
  obtain ⟨-, _, _, _, -, h⟩ := h
  rw [ht] at h; exact h.2.2.2

lemma total_pos {p : Plan N} (h : ValidTransform p) : 0 < (p.axes.map p.factor).prod := by
  apply List.prod_pos
  simp only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
  intro a ha
  have pos := h.1 a
  unfold Plan.factor
  split
  · rename_i kind norm ht
    have := kinds_valid h ht a ha
    revert this; cases kind a <;>
      simp only [R2rKind.ValidLen, R2rKind.normalizationFactor] <;> omega
  · exact pos

private lemma cast_prod (l : List (Fin N)) (f : Fin N → ℕ) :
    (l.map fun a => (f a : ℂ)).prod = ((l.map f).prod : ℕ) := by
  induction l <;> simp_all

private lemma applyAxisList_inverse (s : Coord N) (l : List (Fin N)) (hl : l.Nodup) (d : MathDir)
    (x : Field N) (g : Coord N) (hg : ∀ a ∈ l, g a < s a) :
    applyAxisList s l (fourierKernel d.flip s)
      (applyAxisList s l (fourierKernel d s) x) g = ((l.map s).prod : ℕ) * x g := by
  rw [← cast_prod]
  exact applyAxis_list_backward_forward s l hl _ _ (fun a => (s a : ℂ))
    (fun a _ j m hj hm => fourier_orthogonal d s a j m hj hm) x g hg

lemma last_notMem {p : Plan N} {a : Fin N} (ha : a = p.axes.getLast p.nonempty) :
    a ∉ p.axes.dropLast := by
  have nd := p.distinct
  rw [← List.dropLast_append_getLast p.nonempty, ← ha] at nd
  exact fun h => (List.nodup_append.mp nd).2.2 a h a (by simp) rfl

/-- The transverse stages read only the values that share the last coordinate and lie inside the box
on every other axis. -/
private lemma transverse_congr {p : Plan N} {a : Fin N} (ha : a = p.axes.getLast p.nonempty)
    (K : Fin N → ℕ → ℕ → ℂ) (x y : Field N) (g : Coord N) (hg : ∀ b ≠ a, g b < p.full b)
    (h : ∀ g', g' a = g a → (∀ b ≠ a, g' b < p.full b) → x g' = y g') :
    applyAxisList p.full p.axes.dropLast K x g = applyAxisList p.full p.axes.dropLast K y g :=
  applyAxisList_congr _ _ _ _ _ g (fun b hb => hg b (ne_of_mem_of_not_mem hb (last_notMem ha)))
    fun g' h1 h2 => h g' (h2 a (last_notMem ha)) fun b hb => by
      by_cases m : b ∈ p.axes.dropLast
      · exact h1 b m
      · rw [h2 b m]; exact hg b hb

lemma prod_split (p : Plan N) {a : Fin N} (ha : a = p.axes.getLast p.nonempty) :
    (p.axes.map p.full).prod = (p.axes.dropLast.map p.full).prod * p.full a := by
  conv_lhs => rw [← List.dropLast_append_getLast p.nonempty, ← ha]
  simp

/-! ### Directions -/

lemma direction_flip (t : Transform N) (d : ApiDir) :
    t.direction d.flip = (t.direction d).flip := by cases t <;> cases d <;> rfl

lemma endpoint_none {p : Plan N} (h : p.transform.realAxis = none) (d : ApiDir) :
    p.endpoint d = p.full := by simp [Plan.endpoint, h]

lemma endpoint_real {p : Plan N} {d : ApiDir} (h : p.transform.direction d = .forward) :
    p.endpoint d = p.full := by unfold Plan.endpoint; rw [h]; split <;> simp_all

lemma endpoint_half {p : Plan N} {d : ApiDir} {a : Fin N} (ha : p.transform.realAxis = some a)
    (h : p.transform.direction d = .backward) :
    p.endpoint d = Function.update p.full a (halfSpectrumLen (p.full a)) := by
  simp [Plan.endpoint, ha, h]

lemma transform_forward {p : Plan N} {d : ApiDir} {a : Fin N}
    (ha : p.transform.realAxis = some a) (h : p.transform.direction d = .forward) (x : Field N) :
    globalTransform p d x = fun g => (p.scale d : ℂ) * r2cNd p a (fun i => (x i).re) g := by
  funext g
  unfold globalTransform
  cases ht : p.transform <;> rw [ht] at ha h <;> cases ha <;> simp [h]

lemma transform_backward {p : Plan N} {d : ApiDir} {a : Fin N}
    (ha : p.transform.realAxis = some a) (h : p.transform.direction d = .backward) (x : Field N) :
    globalTransform p d x = fun g => ((p.scale d * c2rNd p a x g : ℝ) : ℂ) := by
  funext g
  unfold globalTransform
  cases ht : p.transform <;> rw [ht] at ha h <;> cases ha <;> simp [h]

/-- The kernels of a same-type transform. -/
noncomputable def sameKernel (p : Plan N) (d : ApiDir) (a : Fin N) : ℕ → ℕ → ℂ :=
  match p.transform with
  | .r2r kind _ => fun j k => ↑(r2rCoeff (effectiveKind d (kind a)) (p.full a) j k)
  | .dht _ => fun j k => ((hartley (p.full a) j k : ℝ) : ℂ)
  | _ => fourierKernel (p.transform.direction d) p.full a

lemma transform_same {p : Plan N} (h : p.transform.realAxis = none) (d : ApiDir) (x : Field N) :
    globalTransform p d x =
      fun g => (p.scale d : ℂ) * applyAxisList p.full p.axes (sameKernel p d) x g := by
  funext g
  unfold globalTransform sameKernel
  cases ht : p.transform <;> rw [ht] at h <;>
    first | exact absurd h (Option.some_ne_none _) | rfl

private lemma scale_round_trip (p : Plan N) (h : 0 < (p.axes.map p.factor).prod) (d : ApiDir) :
    p.scale d.flip * p.scale d * ((p.axes.map p.factor).prod : ℕ) = roundTripScale p := by
  cases d
  · exact scale_round_trip_forward p h
  · rw [mul_comm (p.scale _)]; exact scale_round_trip_forward p h

lemma factor_real {p : Plan N} {a : Fin N} (ha : p.transform.realAxis = some a) :
    p.factor = p.full := by
  funext b; unfold Plan.factor; cases ht : p.transform <;> simp_all [Transform.realAxis]

/-! ### The real pair -/

private lemma transverseInverse_r2cNd (p : Plan N) (a : Fin N) (ha : a = p.axes.getLast p.nonempty)
    (c : ℝ) (x : Coord N → ℝ) (g : Coord N) (hg : ∀ b ≠ a, g b < p.full b) :
    transverseInverse p (fun g => (c : ℂ) * r2cNd p a x g) g =
      ((c * ((p.axes.dropLast.map p.full).prod : ℕ) : ℝ) : ℂ) *
        r2c (p.full a) (fun j => x (Function.update g a j)) (g a) := by
  unfold transverseInverse r2cNd
  rw [applyAxisList_smul]
  dsimp only
  rw [show MathDir.backward = MathDir.flip .forward from rfl,
    applyAxisList_inverse p.full _ (p.distinct.sublist (List.dropLast_sublist _)) .forward _ _
      fun b hb => hg b (ne_of_mem_of_not_mem hb (last_notMem ha))]
  simp only [Complex.ofReal_mul, Complex.ofReal_natCast]; ring

private lemma c2rNd_r2cNd (p : Plan N) (a : Fin N) (ha : a = p.axes.getLast p.nonempty) (c : ℝ)
    (x : Coord N → ℝ) (g : Coord N) (hg : ∀ b, g b < p.full b) :
    c2rNd p a (fun g => (c : ℂ) * r2cNd p a x g) g =
      c * ((p.axes.map p.full).prod : ℕ) * x g := by
  have inner (k) := transverseInverse_r2cNd p a ha c x (Function.update g a k)
    fun b hb => by rw [Function.update_of_ne hb]; exact hg b
  simp only [Function.update_idem, Function.update_self] at inner
  simp only [c2rNd, inner, c2r_smul]
  rw [c2r_r2c _ _ _ ((Nat.zero_le _).trans_lt (hg a)) (hg a), Function.update_eq_self,
    prod_split p ha]
  push_cast; ring

/-- The imaginary part vanishes on the constrained endpoint planes after the transverse inverse. -/
def RealEndpoints (p : Plan N) (a : Fin N) (x : Field N) : Prop :=
  ∀ g, (∀ b ≠ a, g b < p.full b) → IsConstrainedEndpoint (p.full a) (g a) →
    (transverseInverse p x g).im = 0

lemma r2cNd_c2rNd (p : Plan N) (a : Fin N) (ha : a = p.axes.getLast p.nonempty) (c : ℝ)
    (pos : 0 < p.full a) (x : Field N) (hx : RealEndpoints p a x) (g : Coord N)
    (ga : g a < halfSpectrumLen (p.full a)) (gb : ∀ b ≠ a, g b < p.full b) :
    r2cNd p a (fun i => c * c2rNd p a x i) g =
      ((c * ((p.axes.map p.full).prod : ℕ) : ℝ) : ℂ) * x g := by
  have last := last_notMem ha
  have step : r2cNd p a (fun i => c * c2rNd p a x i) g =
      applyAxisList p.full p.axes.dropLast (fourierKernel .forward p.full)
        (fun g => ((c * p.full a : ℝ) : ℂ) * transverseInverse p x g) g := by
    unfold r2cNd
    refine transverse_congr ha _ _ _ g gb fun g' g'a g'b => ?_
    have := r2c_c2r (p.full a) (fun k => transverseInverse p x (Function.update g' a k)) (g' a)
      pos (g'a ▸ ga) fun k hk => hx _ (fun b hb => by rw [Function.update_of_ne hb]; exact g'b b hb)
        (by simpa using hk)
    rw [Function.update_eq_self] at this
    push_cast
    rw [mul_assoc, ← this]
    simp only [r2c, dft, c2rNd, Function.update_idem, Function.update_self, mul_sum]
    exact sum_congr rfl fun _ _ => by push_cast; ring
  rw [step, applyAxisList_smul]
  dsimp only
  unfold transverseInverse
  rw [show MathDir.forward = MathDir.flip .backward from rfl,
    applyAxisList_inverse p.full _ (p.distinct.sublist (List.dropLast_sublist _)) .backward _ _
      fun b hb => gb b (ne_of_mem_of_not_mem hb last), prod_split p ha]
  simp only [Complex.ofReal_mul, Complex.ofReal_natCast, Nat.cast_mul]; ring

/-! ### The whole transform -/

/-- Inputs that the opposite call can restore. Every same-type input is one. A half-spectrum call
accepts other inputs too, but it discards the imaginary part of the constrained bins. -/
def Recoverable (p : Plan N) (d : ApiDir) (x : Field N) : Prop :=
  match p.transform.realAxis, p.transform.direction d with
  | some _, .forward => ∀ g, (∀ i, g i < p.full i) → (x g).im = 0
  | some a, .backward => RealEndpoints p a x
  | none, _ => True

private lemma effectiveKind_flip (d : ApiDir) (k : R2rKind) :
    effectiveKind d.flip k = (effectiveKind d k).backwardKind := by
  cases d
  · rfl
  · exact k.backwardKind_involutive.symm

private lemma same_orthogonal {p : Plan N} (hp : ValidTransform p) (h : p.transform.realAxis = none)
    (d : ApiDir) (a : Fin N) (ha : a ∈ p.axes) (j m : ℕ) (hj : j < p.full a) (hm : m < p.full a) :
    ∑ k ∈ range (p.full a), sameKernel p d a j k * sameKernel p d.flip a k m =
      if j = m then (p.factor a : ℂ) else 0 := by
  unfold sameKernel Plan.factor
  cases ht : p.transform with
  | c2c norm =>
    simp only [direction_flip]; exact fourier_orthogonal _ p.full a j m hj hm
  | r2r kind norm =>
    have valid : (effectiveKind d (kind a)).ValidLen (p.full a) := by
      have := kinds_valid hp ht a ha
      cases d
      · exact this
      · revert this; cases kind a <;> exact id
    have := congrArg Complex.ofReal (r2r_kernel_orthogonal _ (p.full a) j m valid hj hm)
    rw [← effectiveKind_flip] at this
    have fac : (effectiveKind d (kind a)).normalizationFactor (p.full a) =
        (kind a).normalizationFactor (p.full a) := by
      cases d
      · rfl
      · exact (kind a).normalizationFactor_backwardKind _
    rw [fac] at this
    push_cast at this
    rw [this]; split_ifs <;> simp
  | dht norm =>
    have := congrArg Complex.ofReal (hartley_rows (p.full a) j m hj hm)
    push_cast at this
    rw [this]; split_ifs <;> simp
  | r2c | c2r => rw [ht] at h; exact absurd h (Option.some_ne_none _)

/-- A call followed by the MathDir.flip call on the same plan, in either order. -/
theorem globalTransform_round_trip (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (x : Field N)
    (hx : Recoverable p d x) (g : Coord N) (hg : ∀ a, g a < p.endpoint d a) :
    globalTransform p d.flip (globalTransform p d x) g = roundTripScale p * x g := by
  rw [← scale_round_trip p (total_pos hp) d]
  cases hr : p.transform.realAxis with
  | none =>
    rw [endpoint_none hr] at hg
    rw [transform_same hr d, transform_same hr d.flip, applyAxisList_smul]
    dsimp only
    rw [applyAxis_list_backward_forward p.full p.axes p.distinct _ _ (fun a => (p.factor a : ℂ))
      (same_orthogonal hp hr d) x g fun a _ => hg a, cast_prod]
    simp only [Complex.ofReal_mul, Complex.ofReal_natCast]; ring
  | some a =>
    have ha := realAxis_last hp hr
    have fac := factor_real hr
    have flip := direction_flip p.transform d
    unfold Recoverable at hx
    rw [hr] at hx
    cases hd : p.transform.direction d <;> rw [hd] at hx flip
    · rw [endpoint_real hd] at hg
      rw [transform_forward hr hd, transform_backward hr flip]
      dsimp only
      have im : (((x g).re : ℝ) : ℂ) = x g := Complex.ext rfl (hx g hg).symm
      rw [c2rNd_r2cNd p a ha _ _ g hg, fac]
      conv_rhs => rw [← im]
      push_cast; ring
    · rw [endpoint_half hr hd] at hg
      rw [transform_backward hr hd, transform_forward hr flip]
      simp only [Complex.ofReal_re]
      rw [r2cNd_c2rNd p a ha _ (hp.1 a) x hx g (by simpa using hg a)
        (fun b hb => by simpa [hb] using hg b), fac]
      push_cast; ring

/-- Every output is a recoverable input of the MathDir.flip call. -/
theorem recoverable_globalTransform (p : Plan N) (hp : ValidTransform p) (d : ApiDir)
    (x : Field N) : Recoverable p d.flip (globalTransform p d x) := by
  unfold Recoverable
  rw [direction_flip]
  cases hr : p.transform.realAxis with
  | none => trivial
  | some a =>
    cases hd : p.transform.direction d <;> simp only [MathDir.flip]
    · intro g hg hk
      rw [transform_forward hr hd, transverseInverse_r2cNd p a (realAxis_last hp hr) _ _ g hg,
        Complex.im_ofReal_mul]
      refine mul_eq_zero_of_right _ ?_
      rcases hk with ⟨_, h⟩ | ⟨_, even, h⟩ <;> rw [h]
      · exact dft_real_dc_im_zero _ _
      · exact dft_real_nyquist_im_zero _ _ even
    · intro g _
      rw [transform_backward hr hd]; exact Complex.ofReal_im _

/-- Values outside the stored input box do not matter, so the laws apply to `Represents`. -/
theorem globalTransform_congr (p : Plan N) (hp : ValidTransform p) (d : ApiDir) (x y : Field N)
    (h : ∀ g, (∀ a, g a < p.endpoint d a) → x g = y g) (g : Coord N)
    (hg : ∀ a, g a < p.endpoint d.flip a) : globalTransform p d x g = globalTransform p d y g := by
  cases hr : p.transform.realAxis with
  | none =>
    simp only [endpoint_none hr] at h hg
    simp only [transform_same hr]
    congr 1
    refine applyAxisList_congr _ _ _ _ _ g (fun a _ => hg a) fun g' h1 h2 => h g' fun a => ?_
    by_cases m : a ∈ p.axes
    · exact h1 a m
    · rw [h2 a m]; exact hg a
  | some a =>
    have ha := realAxis_last hp hr
    have flip := direction_flip p.transform d
    cases hd : p.transform.direction d <;> rw [hd] at flip
    · rw [endpoint_real hd] at h
      rw [endpoint_half hr flip] at hg
      simp only [transform_forward hr hd, r2cNd]
      congr 1
      refine transverse_congr ha _ _ _ g (fun b hb => by simpa [hb] using hg b) fun g' _ gb => ?_
      simp only [r2c, dft]
      refine sum_congr rfl fun j hj => ?_
      rw [h (Function.update g' a j) fun b => ?_]
      by_cases e : b = a
      · subst e; simpa using hj
      · simpa [e] using gb b e
    · rw [endpoint_half hr hd] at h
      rw [endpoint_real flip] at hg
      simp only [transform_backward hr hd]
      have half (k) (hk : k < halfSpectrumLen (p.full a)) :
          transverseInverse p x (Function.update g a k) =
            transverseInverse p y (Function.update g a k) := by
        refine transverse_congr ha _ _ _ _ (fun b hb => by simpa [hb] using hg b)
          fun g' ga gb => h g' fun b => ?_
        by_cases e : b = a
        · subst e; rw [ga]; simpa using hk
        · simpa [e] using gb b e
      congr 2
      unfold c2rNd c2r c2rExtend
      congr 1
      refine sum_congr rfl fun k hk => ?_
      congr 1
      have := mem_range.mp hk
      split_ifs with e
      · exact half k e
      · dsimp only; rw [half (p.full a - k) (by unfold halfSpectrumLen; omega)]

/-- `Recoverable` is a condition on the stored values only. -/
theorem recoverable_congr (p : Plan N) (hp : ValidTransform p) (d : ApiDir)
    (x y : Field N) (h : ∀ g, (∀ a, g a < p.endpoint d a) → x g = y g) :
    Recoverable p d x ↔ Recoverable p d y := by
  suffices one : ∀ x y : Field N, (∀ g, (∀ a, g a < p.endpoint d a) → x g = y g) →
      Recoverable p d x → Recoverable p d y from
    ⟨one x y h, one y x fun g hg => (h g hg).symm⟩
  intro x y hxy hx
  unfold Recoverable at hx ⊢
  cases hr : p.transform.realAxis with
  | none => trivial
  | some a =>
    rw [hr] at hx
    cases hd : p.transform.direction d <;> rw [hd] at hx
    · intro g hg
      rw [← hxy g (by rwa [endpoint_real hd])]
      exact hx g hg
    · intro g hgb hk
      have ha := realAxis_last hp hr
      have hka : g a < halfSpectrumLen (p.full a) := by
        unfold IsConstrainedEndpoint at hk; unfold halfSpectrumLen; omega
      have eq : transverseInverse p x g = transverseInverse p y g :=
        transverse_congr ha _ _ _ g hgb fun g' ga gb => hxy g' fun b => by
          rw [endpoint_half hr hd]
          by_cases e : b = a
          · subst e; simp [ga, hka]
          · simpa [e] using gb b e
      rw [← eq]
      exact hx g hgb hk

/-- A real-input call reads the real part only. -/
lemma transform_re {p : Plan N} {d : ApiDir} {a : Fin N} (hr : p.transform.realAxis = some a)
    (hd : p.transform.direction d = .forward) (x : Field N) :
    globalTransform p d x = globalTransform p d fun g => ((x g).re : ℂ) := by
  simp only [transform_forward hr hd, Complex.ofReal_re]

lemma recoverable_re {p : Plan N} {d : ApiDir} {a : Fin N} (hr : p.transform.realAxis = some a)
    (hd : p.transform.direction d = .forward) {x : Field N} (hx : Recoverable p d x) (g : Coord N)
    (hg : ∀ i, g i < p.full i) : x g = ((x g).re : ℂ) := by
  unfold Recoverable at hx
  rw [hr, hd] at hx
  exact Complex.ext rfl (hx g hg)

end PencilSpec.Spec.Fft.TransformLaws.Inversion
