import PencilSpec.Algorithm.Fft.SpectrumValidation.Check

/-! The ranks' walks cover the global endpoint plane. -/
namespace PencilSpec.Algorithm.Fft.SpectrumValidation.Cover

open PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft

variable {ι : Type} {R : Finset ι} (H : R.Nonempty)
open SpectrumValidation.Boundary SpectrumValidation.Stats SpectrumValidation.Check

/-! ## The ranks' walks cover the global endpoint plane -/

section Cover

variable {T : Type} [DecidableEq T]

/-- Every point of `S` occurs in exactly one rank's list, once, and no other point occurs. -/
def Partitions (pts : ι → List T) (S : Finset T) : Prop :=
  ∀ t, ∑ r ∈ R, (pts r).count t = if t ∈ S then 1 else 0

theorem foldr_max_cases (l : List ℝ) : l.foldr max 0 = 0 ∨ ∃ x ∈ l, l.foldr max 0 = x := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.foldr_cons]
    rcases le_total a (l.foldr max 0) with h | h
    · rw [max_eq_right h]
      rcases ih with h0 | ⟨x, hx, hx'⟩
      · exact Or.inl h0
      · exact Or.inr ⟨x, List.mem_cons_of_mem _ hx, hx'⟩
    · exact Or.inr ⟨a, List.mem_cons_self, max_eq_left h⟩

theorem sum_map_eq_sum_count (l : List T) (h : T → ℝ) {U : Finset T} (hU : ∀ t ∈ l, t ∈ U) :
    (l.map h).sum = ∑ t ∈ U, (l.count t : ℝ) * h t := by
  rw [Finset.sum_list_map_count]
  simp only [nsmul_eq_mul]
  exact Finset.sum_subset (fun t ht => hU t (List.mem_toFinset.1 ht)) fun t _ ht => by
    simp [List.count_eq_zero.2 (fun hm => ht (List.mem_toFinset.2 hm))]

/-- A partition turns the SUM all-reduce of per-rank list sums into one sum over the plane. -/
theorem partition_sum {pts : ι → List T} {S : Finset T} (hp : Partitions (R := R) pts S)
    (h : T → ℝ) : ∑ r ∈ R, ((pts r).map h).sum = ∑ t ∈ S, h t := by
  let U := S ∪ R.biUnion fun r => (pts r).toFinset
  have hU : ∀ r ∈ R, ∀ t ∈ pts r, t ∈ U := fun r hr t ht =>
    Finset.mem_union_right _ (Finset.mem_biUnion.2 ⟨r, hr, List.mem_toFinset.2 ht⟩)
  rw [Finset.sum_congr rfl fun r hr => sum_map_eq_sum_count (pts r) h (hU r hr), Finset.sum_comm]
  unfold Partitions at hp
  simp only [← Finset.sum_mul, ← Nat.cast_sum, hp]
  simp only [Nat.cast_ite, Nat.cast_one, Nat.cast_zero, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_ite_mem, Finset.union_inter_cancel_left]

theorem partition_mem {pts : ι → List T} {S : Finset T} (hp : Partitions (R := R) pts S) {t : T} :
    t ∈ S ↔ ∃ r ∈ R, t ∈ pts r := by
  constructor
  · intro ht
    have h1 := hp t
    simp only [ht, ↓reduceIte] at h1
    obtain ⟨r, hr, hc⟩ := Finset.exists_ne_zero_of_sum_ne_zero (h1 ▸ one_ne_zero)
    exact ⟨r, hr, List.count_pos_iff.1 (Nat.pos_of_ne_zero hc)⟩
  · rintro ⟨r, hr, ht⟩
    by_contra hS
    have h1 := hp t
    simp only [hS, ↓reduceIte] at h1
    have := Finset.single_le_sum (f := fun r => (pts r).count t) (fun _ _ => Nat.zero_le _) hr
    have := List.count_pos_iff.2 ht
    omega

/-- A partition turns the MAX all-reduce of per-rank maxima (each from `0`) into the maximum over
the plane, attained when the plane is nonempty. -/
theorem partition_max {pts : ι → List T} {S : Finset T} (hp : Partitions (R := R) pts S)
    (h : T → ℝ) (hnn : ∀ t, 0 ≤ h t) :
    (∀ t ∈ S, h t ≤ R.sup' H fun r => ((pts r).map h).foldr max 0) ∧
      (S.Nonempty → ∃ t ∈ S, h t = R.sup' H fun r => ((pts r).map h).foldr max 0) := by
  refine ⟨fun t ht => ?_, fun ⟨t₀, ht₀⟩ => ?_⟩
  · obtain ⟨r, hr, htr⟩ := (partition_mem hp).1 ht
    exact (le_foldr_max (List.mem_map_of_mem htr)).trans
      (Finset.le_sup' (fun r => ((pts r).map h).foldr max 0) hr)
  · obtain ⟨r, hr, hmax⟩ := Finset.exists_mem_eq_sup' H fun r => ((pts r).map h).foldr max 0
    rw [hmax]
    rcases foldr_max_cases ((pts r).map h) with h0 | ⟨x, hx, hx'⟩
    · rw [h0]
      refine ⟨t₀, ht₀, le_antisymm ?_ (hnn t₀)⟩
      have := (le_foldr_max (List.mem_map_of_mem ((partition_mem hp).1 ht₀).choose_spec.2)).trans
        (Finset.le_sup' (fun r => ((pts r).map h).foldr max 0) ((partition_mem hp).1 ht₀).choose_spec.1)
      rwa [hmax, h0] at this
    · obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hx
      exact ⟨t, (partition_mem hp).2 ⟨r, hr, ht⟩, hx'.symm⟩

/-- The points a rank visits at bin `k`: every transverse `(outer, inner)`, mapped to a global
point by `tr`, when the rank owns `k`. -/
def ownedPoints (localAxisLen gas outerCount stride : ℕ) (tr : ℕ → ℕ → T) (k : ℕ) : List T :=
  if gas ≤ k ∧ k < gas + localAxisLen then
    (List.range outerCount).flatMap fun o => (List.range stride).map (tr o)
  else []

theorem endpointBin_planeOfBin {realLen k : ℕ} (hk : IsConstrainedEndpoint realLen k) :
    planeOfBin k < planeCount realLen ∧ endpointBin (realLen / 2 + 1) (planeOfBin k) = k := by
  have hr : 0 < realLen := by unfold IsConstrainedEndpoint at hk; omega
  obtain ⟨q, hq, rfl⟩ := (isConstrainedEndpoint_iff hr).1 hk
  rw [planeOfBin_endpointBin hr hq]
  exact ⟨hq, rfl⟩

theorem flatMap_range_ite {α : Type} (n q₀ : ℕ) (f : ℕ → List α) :
    (List.range n).flatMap (fun q => if q = q₀ then f q else []) = if q₀ < n then f q₀ else [] := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, ih, List.flatMap_singleton]
    by_cases h : n = q₀
    · subst h; simp
    · by_cases h' : q₀ < n
      · simp [h, h', show q₀ < n + 1 by omega]
      · simp [h, h', show ¬ q₀ < n + 1 by omega]

omit [DecidableEq T] in
/-- The values one rank reports for plane `planeOfBin k` are its owned points' values, in walk
order. -/
theorem sliceWalk_plane_values {x : RankInput} {A gas realLen k b : ℕ} {l : Layout}
    (tr : ℕ → ℕ → T) (val : T → Value)
    (h : parseBoundaryEndpointLayout x.localLen x.localLen A gas x.stride realLen = .ok (some l))
    (hk : IsConstrainedEndpoint realLen k)
    (hdata : gas ≤ k → k < gas + A → ∀ o < x.localLen / (A * x.stride), ∀ i < x.stride,
      x.data (b * x.localLen + (o * (A * x.stride) + (k - gas) * x.stride + i)) = val (tr o i)) :
    ((sliceWalk A gas realLen x b).filter fun e => e.plane = planeOfBin k).map (·.value) =
      (ownedPoints A gas (x.localLen / (A * x.stride)) x.stride tr k).map val := by
  obtain ⟨hq, hbin⟩ := endpointBin_planeOfBin hk
  rw [sliceWalk, forEach_eq_candidates h]
  obtain ⟨-, hl, -, -, -, -, -, -, rfl⟩ := parse_eq_some h
  simp only [candidateVisits, sliceVisits, outerVisits, layoutOf, Nat.div_self hl, List.range_one,
    List.flatMap_singleton, zero_mul, zero_add, List.map_flatMap, List.filter_flatMap]
  rw [show (ownedPoints A gas (x.localLen / (A * x.stride)) x.stride tr k).map val =
      (List.range (x.localLen / (A * x.stride))).flatMap fun o =>
        if gas ≤ k ∧ k < gas + A then (List.range x.stride).map (val ∘ tr o) else [] by
    unfold ownedPoints; split_ifs <;> simp [List.map_flatMap, List.map_map]]
  refine List.flatMap_congr fun o ho => ?_
  rw [List.flatMap_congr (g := fun q => if q = planeOfBin k then
      (if gas ≤ k ∧ k < gas + A then (List.range x.stride).map (val ∘ tr o) else []) else []),
    flatMap_range_ite]
  · simp [hq]
  · intro q _
    by_cases hqk : q = planeOfBin k
    · subst hqk
      by_cases hown : gas ≤ k ∧ k < gas + A
      · have hc : ¬(k < gas ∨ gas + A ≤ k) := by omega
        simp only [hbin, hc, hown, and_self, ↓reduceIte, List.map_map, List.filter_map,
          Function.comp_def, decide_true, List.filter_true]
        exact List.map_congr_left fun i hi =>
          hdata hown.1 hown.2 o (List.mem_range.1 ho) i (List.mem_range.1 hi)
      · have hc : k < gas ∨ gas + A ≤ k := by omega
        simp [hbin, hc, hown]
    · split_ifs <;> simp [List.filter_map, Function.comp_def, hqk]

omit [DecidableEq T] in
theorem finiteAt_of_plane_values {es : List Entry} {p : ℕ} {pts : List T} {val : T → Value}
    (hfin : ∀ t, (val t).finite = true)
    (h : ((es.filter fun e => e.plane = p).map (·.value)) = pts.map val) : finiteAt es p = pts.map val := by
  rw [← h, finiteAt, show es.filter (fun e => decide (e.plane = p ∧ e.value.finite = true)) =
      (es.filter fun e => e.plane = p).filter (·.value.finite) by
    rw [List.filter_filter]; congr 1; funext e; cases e.value.finite <;> simp]
  rw [List.filter_eq_self.2 fun e he => by
    obtain ⟨t, -, ht⟩ := List.mem_map.1 (h ▸ List.mem_map_of_mem he); exact ht ▸ hfin t]

/-- Rank `r` owns `[gas r, gas r + A r)` of the reduced axis and maps its transverse coordinate
`(outer, inner)` at bin `k` to the global point `tr r k outer inner`; `hdata` says its buffer
holds the global value `val b` of that point. -/
theorem rankWalks_cover_plane (inputs : ι → RankInput) (A gas : ι → ℕ) (realLen : ℕ)
    (tr : ι → ℕ → ℕ → ℕ → T) (S : ℕ → Finset T) (val : ℕ → T → Value) (tolFinite : Bool)
    (hparse : ∀ r ∈ R, ∃ l, parseBoundaryEndpointLayout (inputs r).localLen (inputs r).localLen
      (A r) (gas r) (inputs r).stride realLen = .ok (some l))
    (hdata : ∀ r ∈ R, ∀ b k, IsConstrainedEndpoint realLen k → gas r ≤ k → k < gas r + A r →
      ∀ o < (inputs r).localLen / (A r * (inputs r).stride), ∀ i < (inputs r).stride,
        (inputs r).data (b * (inputs r).localLen +
          (o * (A r * (inputs r).stride) + (k - gas r) * (inputs r).stride + i)) = val b (tr r k o i))
    (hpart : ∀ k, IsConstrainedEndpoint realLen k → Partitions (R := R) (fun r =>
      ownedPoints (A r) (gas r) ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride
        (tr r k) k) (S k))
    {b k : ℕ} (hk : IsConstrainedEndpoint realLen k) (hfin : ∀ t, (val b t).finite = true) :
    let stats := globalPlane H (fun r => sliceWalk (A r) (gas r) realLen (inputs r)) tolFinite b k
    (∀ t ∈ S k, |(val b t).im| ≤ stats.maxIm) ∧
      ((S k).Nonempty → ∃ t ∈ S k, |(val b t).im| = stats.maxIm) ∧
      stats.normRe = √(∑ t ∈ S k, (val b t).re ^ 2) ∧
      stats.normIm = √(∑ t ∈ S k, (val b t).im ^ 2) := by
  intro stats
  have hfa : ∀ r ∈ R, finiteAt (sliceWalk (A r) (gas r) realLen (inputs r) b) (planeOfBin k) =
      (ownedPoints (A r) (gas r) ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride
        (tr r k) k).map (val b) := fun r hr =>
    finiteAt_of_plane_values hfin <| sliceWalk_plane_values (tr r k) (val b)
      (hparse r hr).choose_spec hk fun h1 h2 => hdata r hr b k hk h1 h2
  have hmax : stats.maxIm = R.sup' H fun r => ((ownedPoints (A r) (gas r)
      ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride (tr r k) k).map
        fun t => |(val b t).im|).foldr max 0 := by
    simp only [stats, globalPlane, globalMaxIm, localMaxIm]
    exact Finset.sup'_congr H rfl fun r hr => by rw [hfa r hr, List.map_map]; rfl
  have hsum : ∀ f : Value → ℝ, sumSq (R := R) f (fun r => sliceWalk (A r) (gas r) realLen (inputs r))
      b (planeOfBin k) = ∑ t ∈ S k, f (val b t) ^ 2 := fun f => by
    rw [sumSq, ← partition_sum (hpart k hk) fun t => f (val b t) ^ 2]
    exact Finset.sum_congr rfl fun r hr => by rw [hfa r hr, List.map_map]; rfl
  obtain ⟨h1, h2⟩ := partition_max H (hpart k hk) (fun t => |(val b t).im|) fun t => abs_nonneg _
  refine ⟨hmax ▸ h1, hmax ▸ h2, ?_, ?_⟩
  · simp only [stats, globalPlane, hsum]
  · simp only [stats, globalPlane, hsum]

/-- The ranks' reduced-axis ranges partition `[0, real_len / 2 + 1)` and they share one transverse
layout (`outerCount = oc`, `stride = s`), as in the Rust partial-axis test. -/
theorem axisSplit_partitions (inputs : ι → RankInput) (A gas : ι → ℕ) {realLen oc s k : ℕ}
    (hoc : ∀ r ∈ R, (inputs r).localLen / (A r * (inputs r).stride) = oc)
    (hs : ∀ r ∈ R, (inputs r).stride = s)
    (hax : ∀ k < realLen / 2 + 1, (R.filter fun r => gas r ≤ k ∧ k < gas r + A r).card = 1)
    (hk : IsConstrainedEndpoint realLen k) :
    Partitions (R := R) (fun r => ownedPoints (A r) (gas r)
      ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride (fun o i => (k, o, i)) k)
      ({k} ×ˢ (Finset.range oc ×ˢ Finset.range s)) := by
  intro t
  have hkl : k < realLen / 2 + 1 := by unfold IsConstrainedEndpoint at hk; omega
  let L := (List.range oc ×ˢ List.range s).map (Prod.mk k)
  have hL : L.count t = if t ∈ {k} ×ˢ (Finset.range oc ×ˢ Finset.range s) then 1 else 0 := by
    refine count_eq_ite_of_nodup
      ((List.Nodup.product List.nodup_range List.nodup_range).map (Prod.mk_right_injective k)) ?_
    rcases t with ⟨k', o, i⟩
    simp [L, List.mem_product]
  have hLeq : ((List.range oc).flatMap fun o => (List.range s).map fun i => (k, o, i)) = L := by
    show _ = List.map (Prod.mk k) (List.product _ _)
    rw [List.product, List.map_flatMap]; simp [List.map_map, Function.comp_def]
  rw [Finset.sum_congr rfl fun r hr => show (ownedPoints (A r) (gas r)
      ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride (fun o i => (k, o, i)) k).count t
      = if gas r ≤ k ∧ k < gas r + A r then L.count t else 0 by
    unfold ownedPoints; rw [hoc r hr, hs r hr]; split_ifs <;> simp [hLeq]]
  rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const_zero, hax k hkl, one_smul, add_zero, hL]

/-- `rankWalks_cover_plane` for ranks that split the reduced axis: the reduced statistics of bin
`k` are those of all `oc * s` transverse points of the bin. -/
theorem axisSplit_cover_plane (inputs : ι → RankInput) (A gas : ι → ℕ) {realLen oc s : ℕ}
    (val : ℕ → ℕ × ℕ × ℕ → Value) (tolFinite : Bool)
    (hoc : ∀ r ∈ R, (inputs r).localLen / (A r * (inputs r).stride) = oc)
    (hs : ∀ r ∈ R, (inputs r).stride = s)
    (hax : ∀ k < realLen / 2 + 1, (R.filter fun r => gas r ≤ k ∧ k < gas r + A r).card = 1)
    (hparse : ∀ r ∈ R, ∃ l, parseBoundaryEndpointLayout (inputs r).localLen (inputs r).localLen
      (A r) (gas r) (inputs r).stride realLen = .ok (some l))
    (hdata : ∀ r ∈ R, ∀ b k, IsConstrainedEndpoint realLen k → gas r ≤ k → k < gas r + A r →
      ∀ o < (inputs r).localLen / (A r * (inputs r).stride), ∀ i < (inputs r).stride,
        (inputs r).data (b * (inputs r).localLen +
          (o * (A r * (inputs r).stride) + (k - gas r) * (inputs r).stride + i)) = val b (k, o, i))
    {b k : ℕ} (hk : IsConstrainedEndpoint realLen k) (hfin : ∀ t, (val b t).finite = true) :
    let stats := globalPlane H (fun r => sliceWalk (A r) (gas r) realLen (inputs r)) tolFinite b k
    (∀ o < oc, ∀ i < s, |(val b (k, o, i)).im| ≤ stats.maxIm) ∧
      (0 < oc → 0 < s → ∃ o < oc, ∃ i < s, |(val b (k, o, i)).im| = stats.maxIm) ∧
      stats.normRe = √(∑ o ∈ Finset.range oc, ∑ i ∈ Finset.range s, (val b (k, o, i)).re ^ 2) ∧
      stats.normIm = √(∑ o ∈ Finset.range oc, ∑ i ∈ Finset.range s, (val b (k, o, i)).im ^ 2) := by
  obtain ⟨h1, h2, h3, h4⟩ := rankWalks_cover_plane H inputs A gas realLen (fun _ k o i => (k, o, i))
    (fun k => {k} ×ˢ (Finset.range oc ×ˢ Finset.range s)) val tolFinite hparse hdata
    (fun _ hk => axisSplit_partitions inputs A gas hoc hs hax hk) hk hfin
  refine ⟨fun o ho i hi => h1 _ (by simp [ho, hi]), fun hoc hs => ?_, ?_, ?_⟩
  · obtain ⟨⟨k', o, i⟩, ht, he⟩ := h2 ⟨(k, 0, 0), by simp [hoc, hs]⟩
    simp only [Finset.mem_product, Finset.mem_singleton, Finset.mem_range] at ht
    obtain ⟨rfl, ho, hi⟩ := ht
    exact ⟨o, ho, i, hi, he⟩
  · rw [h3, Finset.sum_product, Finset.sum_singleton, Finset.sum_product]
  · rw [h4, Finset.sum_product, Finset.sum_singleton, Finset.sum_product]

/-- The two-rank split of the Rust partial-axis test satisfies the axis partition hypothesis. -/
theorem axisSplit_witness :
    ∀ k < 6 / 2 + 1, (Finset.univ.filter fun r : Fin 2 => ![0, 2] r ≤ k ∧ k < ![0, 2] r + ![2, 2] r).card = 1 := by
  decide

/-- The hypotheses of `axisSplit_cover_plane` hold for the two-rank split of `real_len = 6` (rank
0 owns DC, rank 1 Nyquist, every value `i`): both constrained bins reduce to `max |im| = 1`
and `‖im‖ = √2`, although each rank sees only one of them. -/
theorem axisSplit_cover_witness :
    let inputs : Fin 2 → RankInput := fun _ => ⟨true, fun _ => ⟨true, 0, 1⟩, 4, 4, 2⟩
    let gas : Fin 2 → ℕ := ![0, 2]
    ∀ k, IsConstrainedEndpoint 6 k →
      (globalPlane (R := Finset.univ) Finset.univ_nonempty
        (fun r => sliceWalk 2 (gas r) 6 (inputs r)) true 0 k).maxIm = 1 ∧
      (globalPlane (R := Finset.univ) Finset.univ_nonempty
        (fun r => sliceWalk 2 (gas r) 6 (inputs r)) true 0 k).normIm = √2 := by
  intro inputs gas k hk
  obtain ⟨-, h2, -, h4⟩ := axisSplit_cover_plane (R := Finset.univ) Finset.univ_nonempty inputs
    (fun _ => 2) gas (realLen := 6) (oc := 1) (s := 2) (fun _ _ => ⟨true, 0, 1⟩) true
    (fun _ _ => by decide) (fun _ _ => rfl) (by decide)
    (fun r _ => ⟨layoutOf 4 4 2 (gas r) 2 6, by fin_cases r <;> decide⟩)
    (fun _ _ _ _ _ _ _ _ _ _ _ => rfl) (b := 0) hk fun _ => rfl
  obtain ⟨o, -, i, -, he⟩ := h2 one_pos two_pos
  refine ⟨by simpa using he.symm, ?_⟩
  rw [h4]
  norm_num

/-- The Spec's global plane of bin `k` on axis `a`. -/
def planePoints {N : ℕ} (full : Coord N) (a : Fin N) (k : ℕ) : Finset (Coord N) :=
  (Fintype.piFinset fun i => Finset.range (full i)).filter fun g => g a = k

/-- Refinement of `Spec.Fft.DistributedFft.BoundaryStatistics`: when the ranks' buffers hold the
post-transverse boundary values (`hval`, `hdata`) and their owned points partition every
constrained global plane (`hpart`), the reduced statistics of `reduce_chunks` are the Spec's
per-plane statistics, so `reduceEndpointChunks_accepted_iff` decides `SpectrumAccepted` of the
Spec's planes. -/
theorem rankWalks_boundaryStatistics {N : ℕ} (p : Plan N) (a : Fin N) (norm : FftNorm)
    (input : Fin p.extra.prod → Field N) (inputs : ι → RankInput) (A gas : ι → ℕ)
    (tr : ι → ℕ → ℕ → ℕ → Coord N) (val : ℕ → Coord N → Value) (tolFinite : Bool)
    (hfull : ∀ i, 0 < p.full i)
    (hval : ∀ (b : Fin p.extra.prod) g,
      val b g = ⟨true, (boundaryValues p norm (input b) g).re, (boundaryValues p norm (input b) g).im⟩)
    (hparse : ∀ r ∈ R, ∃ l, parseBoundaryEndpointLayout (inputs r).localLen (inputs r).localLen
      (A r) (gas r) (inputs r).stride (p.full a) = .ok (some l))
    (hdata : ∀ r ∈ R, ∀ b k, IsConstrainedEndpoint (p.full a) k → gas r ≤ k → k < gas r + A r →
      ∀ o < (inputs r).localLen / (A r * (inputs r).stride), ∀ i < (inputs r).stride,
        (inputs r).data (b * (inputs r).localLen +
          (o * (A r * (inputs r).stride) + (k - gas r) * (inputs r).stride + i)) = val b (tr r k o i))
    (hpart : ∀ k, IsConstrainedEndpoint (p.full a) k → Partitions (R := R) (fun r =>
      ownedPoints (A r) (gas r) ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride
        (tr r k) k) (planePoints p.full a k)) :
    BoundaryStatistics p a norm input fun b k =>
      globalPlane H (fun r => sliceWalk (A r) (gas r) (p.full a) (inputs r)) tolFinite b k := by
  intro b k hk _
  obtain ⟨h1, h2, h3, h4⟩ := rankWalks_cover_plane H inputs A gas (p.full a) tr (planePoints p.full a)
    val tolFinite hparse hdata hpart (b := b.val) hk fun t => by rw [hval]
  have hka : k < p.full a := by unfold IsConstrainedEndpoint at hk; omega
  have hmem : ∀ g, g ∈ planePoints p.full a k ↔ g a = k ∧ ∀ i, g i < p.full i := fun g => by
    simp [planePoints, Fintype.mem_piFinset, and_comm]
  have hne : (planePoints p.full a k).Nonempty :=
    ⟨fun i => if i = a then k else 0, (hmem _).2 ⟨by simp, fun i => by split_ifs with h <;> simp [h, hka, hfull]⟩⟩
  refine ⟨planePoints p.full a k, hmem, fun g hg => ?_, ?_, ?_, ?_⟩
  · simpa [hval] using h1 g hg
  · obtain ⟨g, hg, he⟩ := h2 hne
    exact ⟨g, hg, by simpa [hval] using he⟩
  · simpa [hval] using h3
  · simpa [hval] using h4

end Cover

end PencilSpec.Algorithm.Fft.SpectrumValidation.Cover
