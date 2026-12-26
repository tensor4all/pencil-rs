import PencilSpec.Algorithm.Fft.SpectrumValidation.Stats

/-! `check_spectrum` of `crates/pencil-fft/src/distributed/unified/spectrum.rs` as
`unified/real.rs` calls it, with the visits it makes. -/
namespace PencilSpec.Algorithm.Fft.SpectrumValidation.Check

open PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft PencilSpec.Algorithm.Array.Preflight

variable {ι : Type} {R : Finset ι} (H : R.Nonempty)
open SpectrumValidation.Boundary SpectrumValidation.Stats

/-! ## `check_spectrum` -/

/-- What one rank brings to `check_spectrum`. -/
structure RankInput where
  stageOk : Bool
  data : ℕ → Value
  dataLen : ℕ
  localLen : ℕ
  stride : ℕ

/-- `prepared`: `batch_count * local_len == data.len()`, then the layout of one batch slice, with
`values_len = local_len` and `global_axis_start = 0`. -/
def prepared (B line realLen : ℕ) (x : RankInput) : Bool :=
  decide (B * x.localLen = x.dataLen) &&
    (parseBoundaryEndpointLayout x.localLen x.localLen line 0 x.stride realLen).isOk

/-- The endpoint visits of batch `b`'s slice as `(plane, value)`, for a rank owning `[gas, gas +
localAxisLen)` of the reduced axis. -/
def sliceWalk (localAxisLen gas realLen : ℕ) (x : RankInput) (b : ℕ) : List Entry :=
  (forEachBoundaryEndpointOffset x.localLen x.localLen localAxisLen gas x.stride realLen).1.map
    fun v => ⟨v.plane, x.data (b * x.localLen + v.offset)⟩

/-- The `walk` closure of `check_spectrum`, which owns the whole reduced axis. -/
def checkWalk (line realLen : ℕ) (x : RankInput) : ℕ → List Entry := sliceWalk line 0 realLen x

inductive Failure where
  | stage | preparation | invalidSpectrum
  deriving DecidableEq

/-- `check_spectrum` on rank `r`: stage-outcome agreement, preparation agreement, then
`reduce_chunks` and `accepted`. -/
noncomputable def checkSpectrum (inputs : ι → RankInput) (B line realLen : ℕ) (absTol relTol : ℝ)
    (tolFinite : Bool) (r : ι) : Option Failure × List Event :=
  if collectiveValid (R := R) H fun s => (inputs s).stageOk then
    if collectiveValid (R := R) H fun s => prepared B line realLen (inputs s) then
      let walk : Walk ι := fun s => checkWalk line realLen (inputs s)
      (if accepted H walk B realLen absTol relTol tolFinite then none else some .invalidSpectrum,
        [.outcomeAgreement, .prepareAgreement] ++
          (reduceEndpointChunks H walk B realLen absTol relTol tolFinite r).trace ++ [.finalAgreement])
    else (some .preparation, [.outcomeAgreement, .prepareAgreement])
  else (some .stage, [.outcomeAgreement])

theorem mem_forEach_plane {valuesLen localLen localAxisLen gas stride realLen : ℕ} {v : Visit}
    (hv : v ∈ (forEachBoundaryEndpointOffset valuesLen localLen localAxisLen gas stride realLen).1) :
    v.plane < planeCount realLen := by
  unfold forEachBoundaryEndpointOffset at hv
  split at hv
  · simp at hv
  · simp at hv
  · next l h =>
    have hc : v ∈ candidateVisits localLen gas stride l := by
      dsimp only at hv
      split_ifs at hv
      · exact hv
      · exact (List.takeWhile_sublist _).subset hv
    obtain ⟨-, -, -, -, -, -, -, -, rfl⟩ := parse_eq_some h
    obtain ⟨_, -, _, -, plane, hp, _, -, -, -, rfl⟩ := mem_candidateVisits.1 hc
    exact hp

/-- After both entry agreements every rank runs the same `2 * ⌈B / 1024⌉ + 3` collectives, and the
result is `SpectrumAccepted` of the global statistics. -/
theorem checkSpectrum_agreed {inputs : ι → RankInput} {B line realLen : ℕ} {absTol relTol : ℝ}
    {tolFinite : Bool} (r : ι)
    (hstage : collectiveValid (R := R) H (fun s => (inputs s).stageOk) = true)
    (hprep : collectiveValid (R := R) H (fun s => prepared B line realLen (inputs s)) = true) :
    (checkSpectrum H inputs B line realLen absTol relTol tolFinite r).2 =
        [.outcomeAgreement, .prepareAgreement] ++ endpointTrace B ∧
      (0 < realLen → 0 < absTol → 0 ≤ relTol → tolFinite = true →
        ((checkSpectrum H inputs B line realLen absTol relTol tolFinite r).1 = none ↔
          SpectrumAccepted realLen B absTol relTol fun b k =>
            globalPlane H (fun s => checkWalk line realLen (inputs s)) tolFinite b k)) := by
  simp only [checkSpectrum, hstage, hprep, ↓reduceIte]
  refine ⟨?_, fun hreal habs hrel htol => ?_⟩
  · rw [List.append_assoc, (reduceEndpointChunks_collective_trace H _ _ _ _ _ _ r).1]
  · rw [← reduceEndpointChunks_accepted_iff H hreal habs hrel htol]
    · split_ifs with h <;> simp [h]
    · intro s _ b _ e he
      obtain ⟨v, hv, rfl⟩ := List.mem_map.1 he
      exact mem_forEach_plane hv

/-- A rank whose shard is empty (`local_len = 0`, hence `values_len = 0`) parses to `none`, passes
preparation, visits nothing, and still runs every collective: `2 * ⌈B / 1024⌉ + 1` in the
reduction and final agreement, which is more than the single final agreement of `B = 0`
(`endpointTrace_zero`) when `B > 0`. -/
theorem forEachBoundaryEndpointOffset_empty_shard {inputs : ι → RankInput}
    {B line realLen : ℕ} {absTol relTol : ℝ} {tolFinite : Bool} (r : ι)
    (hlen : (inputs r).localLen = 0) (hdata : (inputs r).dataLen = 0)
    (hstage : collectiveValid (R := R) H (fun s => (inputs s).stageOk) = true)
    (hprep : collectiveValid (R := R) H (fun s => prepared B line realLen (inputs s)) = true) :
    parseBoundaryEndpointLayout 0 0 line 0 (inputs r).stride realLen = .ok none ∧
      forEachBoundaryEndpointOffset 0 0 line 0 (inputs r).stride realLen = ([], true) ∧
      prepared B line realLen (inputs r) = true ∧
      (∀ b, checkWalk line realLen (inputs r) b = []) ∧
      (checkSpectrum H inputs B line realLen absTol relTol tolFinite r).2 =
        [.outcomeAgreement, .prepareAgreement] ++ endpointTrace B ∧
      (endpointTrace B).length = 2 * chunkCount endpointBatchChunk B + 1 := by
  have hparse : parseBoundaryEndpointLayout 0 0 line 0 (inputs r).stride realLen = .ok none := by
    simp [parseBoundaryEndpointLayout]
  have hwalk : forEachBoundaryEndpointOffset 0 0 line 0 (inputs r).stride realLen = ([], true) := by
    simp [forEachBoundaryEndpointOffset, hparse]
  refine ⟨hparse, hwalk, ?_, fun b => ?_, (checkSpectrum_agreed H r hstage hprep).1,
    (reduceEndpointChunks_collective_trace H (fun _ _ => []) B realLen absTol relTol tolFinite r).2⟩
  · simp [prepared, hlen, hdata, hparse, Except.isOk, Except.toBool]
  · simp [checkWalk, sliceWalk, hlen, hwalk]

/-! ## Visit coverage of `check_spectrum` -/

inductive Pass where
  | max | sum
  deriving DecidableEq, Repr

/-- One rank's visits in `reduce_chunks` call order: per chunk the MAX pass, then the SUM pass,
each walking the slice of every batch in the chunk. -/
def checkVisitTrace (line realLen B localLen stride : ℕ) : List (Pass × Visit) :=
  let slice := fun b => (forEachBoundaryEndpointOffset localLen localLen line 0 stride realLen).1.map
    fun v => { v with offset := b * localLen + v.offset }
  (List.range (chunkCount endpointBatchChunk B)).flatMap fun c =>
    ((chunkBatches B c).flatMap fun b => (slice b).map (.max, ·)) ++
      ((chunkBatches B c).flatMap fun b => (slice b).map (.sum, ·))

theorem count_map_pair {α : Type} [DecidableEq α] (p q : Pass) (v : α) (L : List α) :
    (L.map (q, ·)).count (p, v) = if q = p then L.count v else 0 := by
  split_ifs with h
  · subst h
    exact List.count_map_of_injective _ _ (fun a b h => (Prod.mk.inj h).2) v
  · refine List.count_eq_zero.2 fun hm => ?_
    obtain ⟨w, -, hw⟩ := List.mem_map.1 hm
    exact h (Prod.mk.inj hw).1

theorem count_map_snd {α : Type} [DecidableEq α] (t : List (Pass × α)) (v : α) :
    (t.map Prod.snd).count v = t.count (.max, v) + t.count (.sum, v) := by
  induction t with
  | nil => simp
  | cons e t ih =>
    obtain ⟨q, w⟩ := e
    cases q <;> by_cases h : w = v <;> simp [ih, h] <;> omega

/-- Each pass visits what one walk of the whole buffer would. -/
theorem checkVisitTrace_count (line realLen B localLen stride : ℕ) (p : Pass) (v : Visit) :
    (checkVisitTrace line realLen B localLen stride).count (p, v) =
      ((List.range B).flatMap fun b =>
        (forEachBoundaryEndpointOffset localLen localLen line 0 stride realLen).1.map
          fun w => { w with offset := b * localLen + w.offset }).count v := by
  unfold checkVisitTrace
  rw [List.count_flatMap, ← chunks_partition_batches B, List.flatMap_assoc, List.count_flatMap]
  congr 1
  refine List.map_congr_left fun c _ => ?_
  simp only [Function.comp, List.count_append, ← List.map_flatMap, count_map_pair]
  cases p <;> simp

theorem parse_mul {localLen A gas stride realLen B : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout localLen localLen A gas stride realLen = .ok (some l))
    (hB : 0 < B) :
    parseBoundaryEndpointLayout (B * localLen) localLen A gas stride realLen =
      .ok (some (layoutOf (B * localLen) localLen A gas stride realLen)) := by
  obtain ⟨-, hl, hA, hs, hr, -, hax, hm, -⟩ := parse_eq_some h
  have hBl : B * localLen ≠ 0 := Nat.mul_ne_zero (by omega) (by omega)
  simp [parseBoundaryEndpointLayout, hBl, hm, Nat.mul_mod_left, not_lt.2 hax]
  omega

/-- The per-slice walks of `check_spectrum`, concatenated, are one walk of the whole `B *
local_len` buffer. -/
theorem forEach_slices {localLen A gas stride realLen B : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout localLen localLen A gas stride realLen = .ok (some l))
    (hB : 0 < B) :
    ((List.range B).flatMap fun b =>
      (forEachBoundaryEndpointOffset localLen localLen A gas stride realLen).1.map
        fun w => { w with offset := b * localLen + w.offset }) =
      (forEachBoundaryEndpointOffset (B * localLen) localLen A gas stride realLen).1 := by
  obtain ⟨-, hl, -, -, -, -, -, -, rfl⟩ := parse_eq_some h
  rw [forEach_eq_candidates h, forEach_eq_candidates (parse_mul h hB)]
  simp only [candidateVisits, layoutOf, Nat.div_self hl, Nat.mul_div_cancel _ hl, sliceVisits]
  simp
  rfl

private theorem prepared_parse_some {B A realLen : ℕ} {x : RankInput}
    (hlen : 0 < x.localLen) (hprep : prepared B A realLen x = true) :
    ∃ l, parseBoundaryEndpointLayout x.localLen x.localLen A 0 x.stride realLen = .ok (some l) := by
  have hok := (Bool.and_eq_true_iff.1 hprep).2
  cases hpar : parseBoundaryEndpointLayout x.localLen x.localLen A 0 x.stride realLen with
  | error _ => simp [hpar, Except.isOk, Except.toBool] at hok
  | ok o =>
    rcases o with _ | l
    · unfold parseBoundaryEndpointLayout at hpar
      split_ifs at hpar <;> first | omega | cases hpar
    · exact ⟨l, rfl⟩

/-- `check_spectrum` covers the whole reduced axis (`global_axis_start = 0`, `local_axis_len =
real_len / 2 + 1`): every batch, transverse coordinate and constrained bin is visited once in
the MAX pass, once in the SUM pass, hence twice in total, and every visit is a constrained bin
at its own offset. -/
theorem checkSpectrum_full_axis_coverage {B realLen : ℕ} {x : RankInput}
    (hlen : 0 < x.localLen) (hprep : prepared B (realLen / 2 + 1) realLen x = true)
    {b outer inner k : ℕ} (hb : b < B)
    (houter : outer < x.localLen / ((realLen / 2 + 1) * x.stride)) (hinner : inner < x.stride)
    (hk : IsConstrainedEndpoint realLen k) :
    let t := checkVisitTrace (realLen / 2 + 1) realLen B x.localLen x.stride
    let v : Visit :=
      ⟨b * x.localLen + (outer * ((realLen / 2 + 1) * x.stride) + k * x.stride + inner), k,
        planeOfBin k⟩
    t.count (.max, v) = 1 ∧ t.count (.sum, v) = 1 ∧ (t.map Prod.snd).count v = 2 ∧
      ∀ e ∈ t, IsConstrainedEndpoint realLen e.2.k ∧ e.2.plane = planeOfBin e.2.k ∧
        ∃ b' < B, ∃ o < x.localLen / ((realLen / 2 + 1) * x.stride), ∃ i < x.stride,
          e.2.offset = b' * x.localLen + (o * ((realLen / 2 + 1) * x.stride) + e.2.k * x.stride + i) := by
  intro t v
  have hB : 0 < B := by omega
  obtain ⟨l, hl⟩ := prepared_parse_some hlen hprep
  have hcount (p) (w) : t.count (p, w) =
      (forEachBoundaryEndpointOffset (B * x.localLen) x.localLen (realLen / 2 + 1) 0 x.stride
        realLen).1.count w := by rw [checkVisitTrace_count, forEach_slices hl hB]
  obtain ⟨-, -, -, -, -, hmem, hexact⟩ := forEachBoundaryEndpointOffset_nonempty_exact (parse_mul hl hB)
  have hkle : k < realLen / 2 + 1 := by unfold IsConstrainedEndpoint at hk; omega
  have hv : (forEachBoundaryEndpointOffset (B * x.localLen) x.localLen (realLen / 2 + 1) 0 x.stride
      realLen).1.count v = 1 := by
    simpa [layoutOf, hkle] using
      hexact b (by simp [layoutOf, Nat.mul_div_cancel _ hlen, hb]) outer houter inner hinner k hk
  refine ⟨by rw [hcount, hv], by rw [hcount, hv], by rw [count_map_snd, hcount, hcount, hv],
    fun e he => ?_⟩
  have hpos := hcount e.1 e.2 ▸ List.count_pos_iff.2 he
  obtain ⟨-, hc, -, -, hpl, b', hb', o, ho, i, hi, hoff⟩ := hmem e.2 (List.count_pos_iff.1 hpos)
  simp only [layoutOf, Nat.mul_div_cancel _ hlen, Nat.sub_zero] at hb' ho hoff
  exact ⟨hc, hpl, b', hb', o, ho, i, hi, hoff⟩

/-- `check_spectrum`'s own layout (the whole reduced axis, any transverse layout that tiles the
slice) is prepared, so the hypotheses of `checkSpectrum_full_axis_coverage` hold in
production. -/
theorem prepared_full_axis {B realLen : ℕ} {x : RankInput} (hdata : B * x.localLen = x.dataLen)
    (hlen : 0 < x.localLen) (hs : 0 < x.stride) (hr : 0 < realLen)
    (hdvd : (realLen / 2 + 1) * x.stride ∣ x.localLen) :
    prepared B (realLen / 2 + 1) realLen x = true := by
  have hm := Nat.mod_eq_zero_of_dvd hdvd
  simp [prepared, hdata, parseBoundaryEndpointLayout, hm, Except.isOk, Except.toBool,
    Nat.pos_iff_ne_zero.1 hlen, Nat.pos_iff_ne_zero.1 hs, Nat.pos_iff_ne_zero.1 hr]

/-- `B = 0` or `local_len = 0`: nothing is visited. -/
theorem checkVisitTrace_eq_nil {line realLen B localLen stride : ℕ} (h : B = 0 ∨ localLen = 0) :
    checkVisitTrace line realLen B localLen stride = [] := by
  rcases h with rfl | rfl
  · simp [checkVisitTrace, chunkCount, endpointBatchChunk]
  · simp [checkVisitTrace, forEachBoundaryEndpointOffset, parseBoundaryEndpointLayout]

/-- `real_len = 1`, one batch, one transverse point: offset `0` is visited by the MAX pass and
again by the SUM pass. -/
theorem checkVisitTrace_witness :
    checkVisitTrace 1 1 1 1 1 = [(.max, ⟨0, 0, 0⟩), (.sum, ⟨0, 0, 0⟩)] := by decide

end PencilSpec.Algorithm.Fft.SpectrumValidation.Check
