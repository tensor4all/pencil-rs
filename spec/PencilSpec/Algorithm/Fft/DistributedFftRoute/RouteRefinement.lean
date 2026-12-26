import PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution

/-! Route execution computes `Spec.Fft.DistributedFft.globalTransform`. -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteRefinement

open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)

variable {N M : ℕ}

open PencilSpec.Spec.Fft.DistributedFft (ApiDir Transform Plan ValidRequest StageOrder)
open PencilSpec.Spec.Fft.DistributedFft (MathDir Field Coord fourierKernel r2cNd c2rNd
  transverseInverse globalTransform scale_by_axis)
open DistributedFftRoute.UnifiedBuildRoute DistributedFftRoute.RouteExecution

private lemma applyAxisList_smul (s : Coord N) (K : Fin N → ℕ → ℕ → ℂ) (z : ℂ) (f : Field N) :
    ∀ l : List (Fin N), applyAxisList s l K (fun g => z * f g) = fun g => z * applyAxisList s l K f g
  | [] => rfl
  | a :: l => by
    funext g
    show applyAxis s a (K a) (applyAxisList s l K _) g = z * applyAxis s a (K a) (applyAxisList s l K f) g
    rw [applyAxisList_smul s K z f l]
    simp only [applyAxis, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring

private lemma applyAxisList_perm (s : Coord N) (K : Fin N → ℕ → ℕ → ℂ) (f : Field N)
    {l₁ l₂ : List (Fin N)} (h : l₁.Perm l₂) : applyAxisList s l₁ K f = applyAxisList s l₂ K f := by
  unfold applyAxisList
  refine h.foldr_eq' (fun a _ b _ z => ?_) f
  by_cases hab : b = a
  · rw [hab]
  · funext g
    exact applyAxis_comm s b a hab (K b) (K a) z g

private lemma applyAxisList_congr (s : Coord N) (f : Field N) {K K' : Fin N → ℕ → ℕ → ℂ} :
    ∀ l : List (Fin N), (∀ a ∈ l, K a = K' a) → applyAxisList s l K f = applyAxisList s l K' f
  | [], _ => rfl
  | a :: l, h => by
    show applyAxis s a (K a) (applyAxisList s l K f) = applyAxis s a (K' a) (applyAxisList s l K' f)
    rw [h a (List.mem_cons_self ..), applyAxisList_congr s f l fun b hb => h b (List.mem_cons_of_mem _ hb)]

private lemma c2r_smul (n : ℕ) (z : ℝ) (X : ℕ → ℂ) (j : ℕ) :
    c2r n (fun k => (z : ℂ) * X k) j = z * c2r n X j := by
  have hext : ∀ k, c2rExtend n (fun k => (z : ℂ) * X k) k = (z : ℂ) * c2rExtend n X k := by
    intro k
    unfold c2rExtend
    split_ifs <;> simp [Complex.conj_ofReal]
  simp only [c2r, hext, mul_assoc, ← Finset.mul_sum, Complex.re_ofReal_mul]

/-- Line stages run in order `L` act as `applyAxisList` over `L.reverse`. -/
private lemma executeStages_lines (s : Coord N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (st : Fin N → ExecStage N) :
    ∀ L : List (Fin N), (∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩) → ∀ x : Field N,
      executeStages s (L.map st) x =
        fun g => (((L.map c).prod : ℝ) : ℂ) * applyAxisList s L.reverse K x g
  | [], _, x => by
    funext g
    simp [executeStages, applyAxisList]
  | a :: L, h, x => by
    funext g
    rw [List.map_cons, executeStages_cons, executeStages_lines s K c st L
      (fun b hb => h b (List.mem_cons_of_mem _ hb)), h a (List.mem_cons_self ..), run_line,
      applyAxisList_smul]
    simp only [applyAxisList, List.reverse_cons, List.foldr_append, List.foldr_cons,
      List.foldr_nil, List.map_cons, List.prod_cons, Complex.ofReal_mul]
    ring

private lemma exec_lines (s : Coord N) (axes L : List (Fin N)) (hL : L.reverse.Perm axes)
    (st : Fin N → ExecStage N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (hst : ∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩) (x : Field N) (g : Coord N) :
    executeStages s (L.map st) x g = (((axes.map c).prod : ℝ) : ℂ) * applyAxisList s axes K x g := by
  rw [executeStages_lines s K c st L hst x, applyAxisList_perm s K x hL,
    (((List.reverse_perm L).symm.trans hL).map c).prod_eq]

/-- Real-axis R2C stage first, then forward line stages over `L`. -/
private lemma exec_r2c_first (s : Coord N) (D L : List (Fin N)) (hL : L.reverse.Perm D) (r : Fin N)
    (st : Fin N → ExecStage N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (hr : st r = ⟨r, .r2c, c r⟩) (hst : ∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩)
    (x : Field N) (g : Coord N) :
    executeStages s ((r :: L).map st) x g = ((c r * (D.map c).prod : ℝ) : ℂ) *
      applyAxisList s D K (fun g => r2c (s r) (fun j => (x (Function.update g r j)).re) (g r)) g := by
  have h0 : (st r).run s x = fun g =>
      (c r : ℂ) * r2c (s r) (fun j => (x (Function.update g r j)).re) (g r) := by
    rw [hr]; rfl
  rw [List.map_cons, executeStages_cons, exec_lines s D L hL st K c hst, h0, applyAxisList_smul, Complex.ofReal_mul]
  ring

/-- Backward line stages over `L`, then the real-axis C2R stage. -/
private lemma exec_c2r_last (s : Coord N) (D L : List (Fin N)) (hL : L.reverse.Perm D) (r : Fin N)
    (st : Fin N → ExecStage N) (K : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ)
    (hr : st r = ⟨r, .c2r, c r⟩) (hst : ∀ a ∈ L, st a = ⟨a, .line (K a), c a⟩)
    (x : Field N) (g : Coord N) :
    executeStages s ((L ++ [r]).map st) x g = ((c r * (D.map c).prod : ℝ) : ℂ) *
      ((c2r (s r) (fun k => applyAxisList s D K x (Function.update g r k)) (g r) : ℝ) : ℂ) := by
  have hY : executeStages s (L.map st) x = fun g =>
      (((D.map c).prod : ℝ) : ℂ) * applyAxisList s D K x g := funext (exec_lines s D L hL st K c hst x)
  rw [List.map_append, executeStages_append, hY, List.map_cons, List.map_nil, executeStages_cons, hr,
    run_c2r]
  show ((c r * c2r (s r) (fun k => _) (g r) : ℝ) : ℂ) = _
  rw [c2r_smul]
  push_cast
  ring

private lemma exec_transverse_none (p : Plan N) (d : ApiDir) (st : Fin N → ExecStage N)
    (K K' : Fin N → ℕ → ℕ → ℂ) (c : Fin N → ℝ) (hscale : (p.axes.map c).prod = p.scale d)
    (hst : ∀ a, st a = ⟨a, .line (K a), c a⟩) (hK : ∀ a ∈ p.axes, K a = K' a)
    (x : Field N) (g : Coord N) :
    executeStages p.full ((match d with
      | .forward => transverse p.axes none
      | .inverse => (transverse p.axes none).reverse).map st) x g =
      ((p.scale d : ℝ) : ℂ) * applyAxisList p.full p.axes K' x g := by
  have hR := transverse_perm_none p.axes p.distinct
  cases d <;>
    rw [exec_lines p.full p.axes _ (by first | exact (List.reverse_perm _).trans hR | simpa using hR)
      st K c (fun a _ => hst a), hscale, applyAxisList_congr _ _ _ hK]

/-- Running one 1-D transform per stage in route order (reverse order for `inverse_into`), with
the stage's kind, direction and per-axis scale, computes `Spec.Fft.DistributedFft.globalTransform`
for every transform family. -/
theorem executeRoute_refines_distributedFft (p : Plan N) (listed : List ℤ)
    (shape : Option (List ℕ)) (kinds : List R2rKind) (hreq : ValidRequest p listed shape kinds)
    (d : ApiDir) (x : Field N) :
    executeRoute p (bindKinds p.axes kinds) d x = globalTransform p d x := by
  funext g
  have hbound : ∀ kind norm, p.transform = .r2r kind norm → ∀ a ∈ p.axes,
      bindKinds p.axes kinds a = some (kind a) := fun kind norm ht => by
    have h := hreq.2; simp only [ht] at h
    exact bindKinds_eq p.axes p.distinct kinds kind h.2.1 h.2.2.1
  let c : Fin N → ℝ := fun a => (stageFor p (bindKinds p.axes kinds) d a).scale
  have hscale : (p.axes.map c).prod = p.scale d :=
    stageScale_prod_eq_planScale p (bindKinds p.axes kinds) d hbound
  have hreal_facts (r : Fin N) (hr : r = p.axes.getLast p.nonempty) :
      (transverse p.axes (some r)).Perm p.axes.dropLast ∧
        (∀ a ∈ transverse p.axes (some r), a ≠ r) ∧
        c r * (p.axes.dropLast.map c).prod = p.scale d := by
    refine ⟨hr ▸ transverse_perm_dropLast p.axes p.nonempty p.distinct,
      fun a ha h => (mem_transverse.mp ha).2 (h ▸ rfl), ?_⟩
    have := congrArg (fun l => (l.map c).prod) (hr ▸ List.dropLast_append_getLast p.nonempty)
    simp only [List.map_append, List.prod_append, List.map_cons, List.map_nil, List.prod_cons,
      List.prod_nil, mul_one] at this
    rw [← hscale, ← this, mul_comm]
  unfold executeRoute planRoute globalTransform
  cases ht : p.transform with
  | c2c norm =>
    have h := exec_transverse_none p d (stageFor p (bindKinds p.axes kinds) d)
      (fourierKernel (p.transform.direction d) p.full)
      (fourierKernel (p.transform.direction d) p.full) c hscale
      (fun a => by simp [stageFor, ht, c]) (fun _ _ => rfl) x g
    cases d <;> simpa [orientationOf, routeAxes, ht] using h
  | dht norm =>
    have h := exec_transverse_none p d (stageFor p (bindKinds p.axes kinds) d)
      (fun a j m => let z := dftKernel (p.full a) j m; ((z.re - z.im : ℝ) : ℂ))
      (fun a j m => let z := dftKernel (p.full a) j m; ((z.re - z.im : ℝ) : ℂ)) c hscale
      (fun a => by simp [stageFor, ht, c]) (fun _ _ => rfl) x g
    cases d <;> simpa [orientationOf, routeAxes] using h
  | r2r kind norm =>
    have h := exec_transverse_none p d (stageFor p (bindKinds p.axes kinds) d)
      (fun a j m => ↑(r2rCoeff (effectiveKind d ((bindKinds p.axes kinds a).getD .dctI)) (p.full a) j m))
      (fun a j m => ↑(r2rCoeff (Spec.Fft.DistributedFft.effectiveKind d (kind a)) (p.full a) j m)) c hscale
      (fun a => by simp [stageFor, ht, c])
      (fun a ha => by simp [hbound kind norm ht a ha, effectiveKind_eq_spec]) x g
    cases d <;> simpa [orientationOf, routeAxes] using h
  | r2c r norm =>
    have hr := realAxis_eq_getLast hreq r (by simp [ht, Transform.realAxis])
    obtain ⟨hD, hT, hprod⟩ := hreal_facts r hr
    simp only [orientationOf, routeAxes, ← hr]
    cases d
    · rw [exec_r2c_first p.full p.axes.dropLast _ ((List.reverse_perm _).trans hD) r _
        (fourierKernel .forward p.full) c (by simp [stageFor, ht, c, Transform.direction])
        (fun a ha => by simp [stageFor, ht, c, hT a ha, Transform.direction]), hprod]; rfl
    · rw [List.reverse_cons, exec_c2r_last p.full p.axes.dropLast _ (by simpa using hD) r _
        (fourierKernel .backward p.full) c (by simp [stageFor, ht, c, Transform.direction])
        (fun a ha => by simp [stageFor, ht, c, hT a (List.mem_reverse.mp ha), Transform.direction]),
        hprod]; rfl
  | c2r r norm =>
    have hr := realAxis_eq_getLast hreq r (by simp [ht, Transform.realAxis])
    obtain ⟨hD, hT, hprod⟩ := hreal_facts r hr
    simp only [orientationOf, routeAxes, ← hr]
    cases d
    · rw [exec_c2r_last p.full p.axes.dropLast _ (by simpa using hD) r _
        (fourierKernel .backward p.full) c (by simp [stageFor, ht, c, Transform.direction])
        (fun a ha => by simp [stageFor, ht, c, hT a (List.mem_reverse.mp ha), Transform.direction]),
        hprod]; rfl
    · rw [List.reverse_append, List.reverse_reverse, List.reverse_singleton, List.singleton_append,
        exec_r2c_first p.full p.axes.dropLast _ ((List.reverse_perm _).trans hD) r _
        (fourierKernel .forward p.full) c (by simp [stageFor, ht, c, Transform.direction])
        (fun a ha => by simp [stageFor, ht, c, hT a ha, Transform.direction]), hprod]; rfl

end PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteRefinement
