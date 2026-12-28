import PencilSpec.Algorithm.Array.CollectiveProtocol.Observation

namespace PencilSpec.Algorithm.Array.CollectiveProtocol.Safety

open PencilSpec.Algorithm.Array.CollectiveProtocol.Plan PencilSpec.Algorithm.Array.CollectiveProtocol.Model
open PencilSpec.Algorithm.Array.CollectiveProtocol.Refinement PencilSpec.Algorithm.Array.CollectiveProtocol.Observation

variable {n : ℕ} [NeZero n] (p : Inputs n) {s : Stage n}

theorem shape_and_phase (hr : (protocol p).Reachable s) (r : Fin n) :
    observe p s r = observe p s 0 ∧
    ((snapshot p s).round = 1 → mixed p = true → (snapshot p s).pc ≤ 1) := by
  have safe := (reachable_safe p hr).2
  cases s with
  | check i =>
    change i < checks p at safe
    by_cases h : mixed p = true
    · simp [checks, mismatch_eq, h] at safe
      subst i; simp [observe, trace, snapshot]
    · have eq : p.api r = p.api 0 := by
        simp [mixed] at h
        exact h r
      simp [observe, eq, h]
  | rejected | retry => simp [observe, snapshot]
  | summed =>
    simp [observe, snapshot]
    intro h
    simp_all
  | _ => simp [Safe, Success] at safe; simp [observe, snapshot, safe.1]

private theorem check_bound (i : ℕ) (h : i < checks p) : i < (trace p.shape (p.api 0) p.fault).length := by
  unfold checks at h
  split at h
  · simp [show i = 0 by omega, trace]
  split at h
  · rename_i hf
    simp only [failed, decide_eq_true_eq] at hf
    omega
  · omega

theorem all_waiting (hr : (protocol p).Reachable s) :
    (∃ c, ∀ r, observe p s r = some c) ∨
    ((∀ r, observe p s r = none) ∧ ∀ t, (protocol p).next s t →
      (Action.join, t) ∉ successors p s) := by
  have safe := (reachable_safe p hr).2
  cases s with
  | check i =>
    have h := check_bound p i safe
    left
    refine ⟨_, fun r => (shape_and_phase p hr r).1.trans (List.getElem?_eq_getElem h)⟩
  | retry i =>
    left
    exact ⟨_, fun _ => List.getElem?_eq_getElem (l := trace p.shape .sum "none") (by simpa [sumLength] using safe.2)⟩
  | packing => exact Or.inl ⟨values, fun _ => rfl⟩
  | blocks | rejected => right; simp [observe, successors]; split <;> simp
  | _ => right; simp [observe, successors]

/-- For the wire plans, each exchange uses the count matrix after `counts` (prepare) or the
matrix supplied by the prepared plan (apply). -/
private theorem exchange_has_counts (shape : WireShape) (a : Api) (f : String) (i : ℕ) (c : Call)
    (obs : (trace shape a f)[i]? = some c) (exchange : c.phase = "indices" ∨ c.phase = "values") :
    a = .apply ∨ (a = .prepare ∧
      (trace shape .prepare f).findIdx (fun x => x.phase == "counts") < i) := by
  have member := List.mem_of_getElem? obs
  cases a with
  | apply => exact Or.inl rfl
  | prepare =>
    right
    refine ⟨rfl, ?_⟩
    let counts : Call := ⟨"counts", ⟨"Alltoall", "-", "Count", some 1, "cart"⟩⟩
    let before : List Call := header :: (
      chunked shape.chunk "u64" "signChunk" "signWords" shape.n ++
      [gate "signs", gate "topology", gate "shape", gate "gridWidth"] ++
      (if shape.m = 0 then [] else compareWords "grid" "u64" shape.m) ++
      compareWords "size" "u64" 1 ++ [gate "shapeWidth"] ++
      (if shape.n = 0 then [] else compareWords "extents" "u64" shape.n) ++
      [gate "descriptorLength", gate "lengthWord"] ++ compareWords "length" "u64" 1 ++
      [gate "buildDescriptor"] ++ descriptor shape.chunk shape.descriptorWords ++
      [gate "routes", gate "peerCounts"])
    have split : trace shape .prepare f = (before ++ [counts]) ++ [gate "receiveLayout",
        gate "requests", ⟨"indices", ⟨"Alltoallv", "-", "u64", none, "cart"⟩⟩, gate "offsets",
        gate "payloadLayout", gate "buffers", gate "datatype"] := by
      simp [before, counts, trace]
    have clean : (before ++ [counts]).any (fun x => x.phase == "indices" || x.phase == "values") =
        false ∧ before.any (fun x => x.phase == "counts") = false := by
      by_cases hg : shape.m = 0 <;> by_cases he : shape.n = 0 <;>
        simp [before, counts, descriptor, any_chunked, compareWords, gate, reduce, header, hg, he]
    have first :
        (trace shape .prepare f).findIdx (fun x => x.phase == "counts") = before.length := by
      rw [split, List.append_assoc, List.findIdx_append,
        List.findIdx_eq_length.mpr fun x hx => by simpa using List.any_eq_false.mp clean.2 x hx]
      simp [counts, List.findIdx_cons]
    rw [first]
    by_contra le
    rw [split, List.getElem?_append_left (by simp; omega)] at obs
    have := List.any_eq_false.mp clean.1 c (List.mem_of_getElem? obs)
    rcases exchange with h | h <;> simp [h] at this
  | gather =>
    have h : (trace shape .gather f).all
        (fun call => call.phase != "indices" && call.phase != "values") := by
      by_cases hf : f = "zst"
      · subst f
        simp [trace, layout, compareWords, reduce, gate, header]
      · simp [trace, layout, compareWords, reduce, gate, header, hf]
    have := List.all_eq_true.mp h c member
    simp at this; tauto
  | sum =>
    have h : (trace shape .sum f).all
        (fun call => call.phase != "indices" && call.phase != "values") := by
      by_cases hf : f = "localSum"
      · subst f
        cases hs : shape.scalar <;>
          simp [trace, sumTrace, layout, compareWords, reduce, gate, header]
      · cases hs : shape.scalar <;>
          simp [trace, sumTrace, layout, compareWords, reduce, gate, header, hs, hf]
    have := List.all_eq_true.mp h c member
    simp at this; tauto

theorem alltoallv_count (hr : (protocol p).Reachable s) (a b : Fin n) (c : Call)
    (obs : observe p s 0 = some c) (exchange : c.phase = "indices" ∨ c.phase = "values") :
    let counts := transfer p (snapshot p s) c.phase a b
    counts.1 = counts.2 := by
  have ht : (snapshot p s).transposed = true := by
    cases s with
    | check i =>
      have h := exchange_has_counts p.shape (p.api 0) p.fault i c obs exchange
      simpa [snapshot, received] using h
    | retry i =>
      have h := exchange_has_counts p.shape .sum "none" i c obs exchange
      simp at h
    | packing => rfl
    | _ => contradiction
  simp [transfer, incoming, ht]; split <;> rfl

theorem no_payload_on_failure (hr : (protocol p).Reachable s)
    (h : (snapshot p s).rejected = true ∨ p.fault ≠ "none" ∨
        ((snapshot p s).round = 1 ∧ mixed p = true)) : payload (snapshot p s) = false := by
  obtain ⟨v, safe⟩ := reachable_safe p hr
  cases s with
  | check | retry | summed | rejected | prepared => simp [snapshot, payload]
  | _ =>
    have bad := failure_iff p v
    simp [snapshot, gatherData] at h
    simp [Safe, Success] at safe
    grind

theorem rejection_iff (hr : (protocol p).Reachable s) (hf : finished p s = true) :
    (snapshot p s).rejected = true ↔ p.fault ≠ "none" := by
  obtain ⟨v, safe⟩ := reachable_safe p hr
  rw [← failure_iff p v]
  cases s with
  | rejected => simp [finished] at hf; simp [Safe, hf] at safe; simp [snapshot, safe]
  | summed =>
    rcases safe with h | h
    · simpa [snapshot, cross_clean p v h] using failure_iff p v
    · simp [snapshot, h.2.1]
  | prepared | applied => simp [snapshot, safe.2.1]
  | blocks => simp [snapshot, gatherData, safe.1.2.1]
  | _ => contradiction

theorem done_agreement (hr : (protocol p).Reachable s)
    (done : ∀ i, (snapshot p s).outcome i ≠ .pending) (r : Fin n) :
    (snapshot p s).outcome r = (if (snapshot p s).rejected then
      if allocation p r then .allocErr else .err else .ok) ∧
    (mixed p = true → (snapshot p s).round = 1 → (snapshot p s).rejected = true) := by
  have safe := (reachable_safe p hr).2
  have h := done r
  cases s <;> simp [snapshot, gatherData, Safe, Success] at h safe ⊢ <;> grind

theorem successful_exchange (hr : (protocol p).Reachable s) (hf : finished p s = true)
    (accepted : (snapshot p s).rejected = false) (firstRound : (snapshot p s).round = 1) :
    (p.api 0 = .apply → (snapshot p s).packed = Finset.univ ∧
      ((snapshot p s).wrote = true ↔ p.batches > 0)) ∧
    (p.api 0 = .prepare → ∀ src dst, incoming (snapshot p s) src dst = requests dst src) := by
  have safe := (reachable_safe p hr).2
  cases s <;> simp [snapshot, gatherData, Safe, Success, finished, incoming] at * <;> grind

omit [NeZero n] in
private theorem writes_positive (k : ℕ) :
    0 < writesBefore p.nonempty k ↔ ∃ i ∈ p.nonempty, i.val < k := by
  induction k with
  | zero => simp [writesBefore]
  | succ k ih =>
    rw [writesBefore]
    split
    · rename_i h
      obtain ⟨i, hi, eq⟩ := h
      exact iff_of_true (by omega) ⟨i, hi, by omega⟩
    · rename_i h
      rw [Nat.add_zero, ih]
      exact exists_congr fun i => and_congr_right fun hi => by
        have : i.val ≠ k := fun eq => h ⟨i, hi, eq⟩
        omega

theorem gather_safety (hr : (protocol p).Reachable s) :
    let x := snapshot p s
    (x.seedSent = true → needSeed p = true ∧ x.duplicated = true) ∧
    x.payloads ⊆ Finset.univ.erase p.root ∧
    (x.duplicated = true → (∀ i, x.outcome i ≠ .pending) →
      x.payloads = Finset.univ.erase p.root ∧ x.seedSent = needSeed p ∧ x.cursor = n) ∧
    ((∀ i, x.outcome i ≠ .pending) → x.rejected = false → x.round = 1 → p.api 0 = .gather →
      x.duplicated = true ∧ (x.wrote = true ↔ p.nonempty.Nonempty)) := by
  have safe := (reachable_safe p hr).2
  have done (k : ℕ) (h : ∀ i, (gatherData p k).outcome i ≠ .pending) : k = n := by
    simpa [gatherData, served] using h p.root
  have sub (k) : delivered p k ⊆ Finset.univ.erase p.root := by
    intro i hi
    exact Finset.mem_erase.mpr ⟨(Finset.mem_filter.mp hi).2.1, Finset.mem_univ i⟩
  cases s with
  | blocks k =>
    refine ⟨fun h => ⟨h, rfl⟩, sub k, fun _ h => ?_, fun h _ _ _ => ?_⟩
    · rw [done k h]; exact ⟨delivered_all p, rfl, rfl⟩
    · rw [done k h]
      refine ⟨rfl, ?_⟩
      simp [snapshot, gatherData, writes_positive, Finset.Nonempty]
  | seed =>
    have no : ¬ ∀ i, (gatherData p 0).outcome i ≠ .pending := fun h => NeZero.ne' n (done 0 h)
    exact ⟨by simp [snapshot], sub 0, fun _ h => (no h).elim, fun h => (no h).elim⟩
  | prepared | applied => simp [snapshot, safe.2.2]
  | summed =>
    rcases safe with h | h
    · simp [snapshot, h]
    · simp [snapshot, h.2.2]
  | _ => simp [snapshot]

omit [NeZero n] in
theorem matched (x : Data n) (a b : Message n) (h : rendezvous p x = some (a,b)) : a = b := by
  unfold rendezvous at h
  split_ifs at h <;> simp_all [send, receive] <;> grind

end PencilSpec.Algorithm.Array.CollectiveProtocol.Safety
