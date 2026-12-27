import PencilSpec.Spec.Fft.TransformLaws.Parseval
import PencilSpec.Spec.Fft.TransformLaws.Convolution

namespace PencilSpecTests.TransformLaws

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Spec.Fft.DistributedFft
open PencilSpec.Spec.Fft.TransformLaws.Kernels PencilSpec.Spec.Fft.TransformLaws.Inversion
open PencilSpec.Spec.Fft.TransformLaws.Parseval PencilSpec.Spec.Fft.TransformLaws.Convolution

/-! ## One point: the hypotheses of the laws are needed -/

private def point (t : Transform 1) : Plan 1 := ⟨fun _ => 1, [0], by decide, by decide, t, []⟩
private def origin : Coord 1 := fun _ => 0

private theorem valid_c2r_point : ValidTransform (point (.c2r 0 .backward)) := by
  refine ⟨fun _ => Nat.zero_lt_succ _, [], some [1], [], by decide, [0], [1], by decide,
    by decide, rfl, rfl, rfl, fun i hi => ?_, fun a => by fin_cases a; decide⟩
  obtain rfl : i = 0 := by simpa using hi
  norm_num [point, Plan.endpoint, Transform.realAxis, Transform.direction, halfSpectrumLen]

private theorem r2c_point (x : Field 1) :
    globalTransform (point (.r2c 0 .backward)) .forward x origin = (x origin).re := by
  simp [globalTransform, point, Plan.scale, Transform.direction, FftNorm.forwardScale,
    r2cNd, applyAxisList, r2c, dft, dftKernel, show Function.update origin 0 0 = origin from
      Function.update_eq_self 0 origin]

private theorem c2r_point (x : Field 1) (d : ApiDir) :
    globalTransform (point (.c2r 0 .backward)) d x origin = (x origin).re := by
  cases d <;>
    simp [globalTransform, point, Plan.scale, Plan.factor, Transform.direction,
      FftNorm.backwardScale, FftNorm.forwardScale, c2rNd, transverseInverse, applyAxisList, c2r,
      c2rExtend, r2cNd, r2c, dft, dftKernel, show Function.update origin 0 0 = origin from
        Function.update_eq_self 0 origin, show origin 0 = 0 from rfl]

theorem r2c_not_complex_linear :
    globalTransform (point (.r2c 0 .backward)) .forward (fun _ => Complex.I) origin ≠
      Complex.I * globalTransform (point (.r2c 0 .backward)) .forward (fun _ => 1) origin := by
  simp [r2c_point, Complex.I_ne_zero, Ne.symm]

theorem c2r_not_complex_linear :
    globalTransform (point (.c2r 0 .backward)) .forward (fun _ => Complex.I) origin ≠
      Complex.I * globalTransform (point (.c2r 0 .backward)) .forward (fun _ => 1) origin := by
  simp [c2r_point, Complex.I_ne_zero, Ne.symm]

/-- A valid C2R call accepts `X[0] = i`, but the round trip returns 0. -/
theorem round_trip_needs_recoverable :
    let p := point (.c2r 0 .backward)
    let x : Field 1 := fun _ => Complex.I
    ValidTransform p ∧ ¬ Recoverable p .forward x ∧
      globalTransform p .inverse (globalTransform p .forward x) origin ≠
        roundTripScale p * x origin := by
  refine ⟨valid_c2r_point, fun h => ?_, ?_⟩
  · have := h origin (fun _ _ => Nat.zero_lt_succ _) (Or.inl ⟨Nat.zero_lt_succ 0, rfl⟩)
    norm_num [point, transverseInverse, applyAxisList] at this
  · rw [show ApiDir.inverse = ApiDir.flip .forward from rfl, c2r_point, c2r_point]
    simp [roundTripScale, point, Complex.I_ne_zero, Ne.symm]

/-- DCT-II needs the output weight 1/2 at bin 0. -/
theorem dctII_parseval_needs_weights :
    ‖globalTransform (point (.r2r (fun _ => .dctII) .none)) .forward (fun _ => 1) origin‖ ^ 2 ≠
      ((R2rKind.dctII.normalizationFactor 1 : ℕ) : ℝ) * ‖(1 : ℂ)‖ ^ 2 := by
  norm_num [globalTransform, point, Plan.scale, R2rNorm.scale, applyAxisList, applyAxis,
    effectiveKind, r2rCoeff, origin, Complex.norm_real, R2rKind.normalizationFactor]

theorem endpoint_weights :
    (halfWeight 1 0 = 1 ∧ halfWeight 2 0 = 1 ∧ halfWeight 2 1 = 1 ∧ halfWeight 3 1 = 2) ∧
    (r2rInWeight .dctI 3 0 = 1 / 2 ∧ r2rInWeight .dctI 3 1 = 1 ∧ r2rInWeight .dctI 3 2 = 1 / 2) ∧
    (r2rInWeight .dctIII 2 0 = 1 / 2 ∧ r2rInWeight .dctIII 2 1 = 1) ∧
    (r2rInWeight .dstIII 2 0 = 1 ∧ r2rInWeight .dstIII 2 1 = 1 / 2) ∧
    ∀ j, r2rInWeight .dctII 2 j = 1 := by
  norm_num [halfWeight, IsConstrainedEndpoint, r2rInWeight]

/-- `R2rNorm` scales both directions, so a pair composes to `L` or `1 / L`, not to 1. -/
theorem dht_round_trip_scale :
    let p (norm) : Plan 1 := ⟨fun _ => 3, [0], by decide, by decide, .dht norm, []⟩
    roundTripScale (p .none) = 3 ∧ roundTripScale (p .inverse) = 3⁻¹ := by
  simp [roundTripScale, Plan.factor]

private def sine : Plan 2 :=
  ⟨![2, 3], [1, 0], by decide, by decide, .r2r (fun _ => .dstIII) .inverse, []⟩

/-- DST-III runs back as DST-II. `.inverse` scales both calls by `1 / 24`, so the pair leaves
`1 / 24`. -/
theorem r2r_round_trip (x : Field 2) (g : Coord 2) (hg : ∀ a, g a < sine.full a) :
    globalTransform sine .inverse (globalTransform sine .forward x) g = (24 : ℂ)⁻¹ * x g := by
  have valid : ValidTransform sine :=
    ⟨fun a => by fin_cases a <;> decide, [1, 0], none, [.dstIII], by decide, rfl, .inl rfl,
      fun i => by simp, fun a _ => by fin_cases a <;> simp [sine, R2rKind.ValidLen]⟩
  have h := globalTransform_round_trip sine valid .forward x trivial g hg
  have scale : roundTripScale sine = 24⁻¹ := by
    norm_num [roundTripScale, sine, Plan.factor, R2rKind.normalizationFactor]
  rw [scale] at h
  push_cast at h
  exact h

theorem dht_parseval_instance (x : Field 1) :
    let p : Plan 1 := ⟨fun _ => 3, [0], by decide, by decide, .dht .none, []⟩
    ∑ g ∈ box p.full, ‖globalTransform p .inverse x g‖ ^ 2 = 3 * ∑ g ∈ box p.full, ‖x g‖ ^ 2 := by
  intro p
  have h := dht_parseval p .inverse .none rfl x
  norm_num [p, Plan.scale, Plan.factor, R2rNorm.scale] at h ⊢
  exact h

/-! ## A transverse axis, an untransformed axis and two batches -/

private def mixed : Plan 3 :=
  ⟨![2, 3, 4], [0, 2], by decide, by decide, .r2c 2 .ortho, [2]⟩

private theorem valid_mixed : ValidTransform mixed := by
  refine ⟨fun a => by fin_cases a <;> decide, [0, 2], none, [], by decide, rfl, [0, 2], by decide,
    by decide, rfl, by decide, fun a => by fin_cases a <;> decide⟩

theorem mixed_round_trip (x : Fin mixed.extra.prod → Coord 3 → ℝ) (e : Fin mixed.extra.prod)
    (g : Coord 3) (hg : ∀ a, g a < mixed.full a) :
    globalTransform mixed .inverse (globalTransform mixed .forward fun i => x e i) g = x e g := by
  have h := globalTransform_round_trip mixed valid_mixed .forward (fun i => (x e i : ℂ))
    (fun _ _ => Complex.ofReal_im _) g hg
  rw [show roundTripScale mixed = 1 from rfl, Complex.ofReal_one, one_mul] at h
  exact h

theorem mixed_parseval (x : Fin mixed.extra.prod → Coord 3 → ℝ) (e : Fin mixed.extra.prod) :
    ∑ g ∈ box ![2, 3, 3], halfWeight 4 (g 2) *
        ‖globalTransform mixed .forward (fun i => x e i) g‖ ^ 2 =
      ∑ g ∈ box ![2, 3, 4], x e g ^ 2 := by
  have h := r2c_parseval mixed valid_mixed .forward 2 rfl rfl (fun i => (x e i : ℂ))
    fun _ _ => Complex.ofReal_im _
  have half : mixed.endpoint ApiDir.forward.flip = ![2, 3, 3] := by decide
  have scale : mixed.scale .forward ^ 2 * ((mixed.axes.map mixed.full).prod : ℕ) = 1 := by
    norm_num [Plan.scale, mixed, Transform.direction, FftNorm.forwardScale, Plan.factor]
  rw [half, scale, one_mul] at h
  simpa [mixed] using h

/-- The half-to-real direction, on the spectrum of a real field. -/
theorem mixed_half_to_real_parseval (y : Coord 3 → ℝ) :
    let X := globalTransform mixed .forward fun i => y i
    ∑ g ∈ box ![2, 3, 4], ‖globalTransform mixed .inverse X g‖ ^ 2 =
      ∑ g ∈ box ![2, 3, 3], halfWeight 4 (g 2) * ‖X g‖ ^ 2 := by
  intro X
  have h := c2r_parseval mixed valid_mixed .inverse 2 rfl rfl X
    (recoverable_globalTransform mixed valid_mixed .forward _)
  have half : mixed.endpoint .inverse = ![2, 3, 3] := by decide
  have scale : mixed.scale .inverse ^ 2 * ((mixed.axes.map mixed.full).prod : ℕ) = 1 := by
    norm_num [Plan.scale, mixed, Transform.direction, FftNorm.backwardScale, Plan.factor]
  rw [half, scale, one_mul] at h
  simpa [mixed] using h

/-- Convolution wraps along the listed axes and stays separate for each index of axis 1. -/
theorem mixed_convolution :
    let delta (c : Coord 3) : Field 3 := fun g => if g = c then 1 else 0
    circConv mixed.full mixed.axes (delta ![1, 2, 3]) (delta ![1, 2, 2]) ![0, 2, 1] = 1 ∧
    circConv mixed.full mixed.axes (delta ![1, 2, 3]) (delta ![1, 1, 2]) ![0, 2, 1] = 0 ∧
    ∀ (x y : Coord 3 → ℝ) (g : Coord 3), (∀ a, g a < mixed.full a) →
      globalTransform mixed .inverse (fun k => globalTransform mixed .forward (fun i => x i) k *
        globalTransform mixed .forward (fun i => y i) k) g =
      mixed.scale .forward * circConv mixed.full mixed.axes (fun i => x i) (fun i => y i) g := by
  refine ⟨?_, ?_, fun x y g hg => r2c_convolution_by_spectrum mixed valid_mixed .forward 2 rfl rfl
    _ _ (fun _ _ => Complex.ofReal_im _) (fun _ _ => Complex.ofReal_im _) g hg⟩ <;>
    simp [mixed, circConv, funext_iff, Fin.forall_fin_succ, Function.update, Finset.sum_range_succ]

end PencilSpecTests.TransformLaws
