import PencilSpec.Impl.Array.Transpose.P2pExchange

namespace PencilSpec.Impl.Array.Transpose.P2pOverlapOrder

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Algorithm.Array.TransposeExecution (plan RankIsCoord)
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Impl.TransposeKernel (PeerSegment peer_transfer_slice)
open P2pExchange

/-- The admitted continuation of the shared exchange core: one checked peer table and one local
coordinate per rank. The geometry premises are those of `P2pExchange.plan_final`. -/
structure Tables (n M k : ℕ) (PS PD : Pencil (n + 1) M) (t : Fin M) where
  fibres : Fibres k (PS.parts t)
  coords : Fin k → Fin M → ℕ
  extra : Std.Usize
  preflight : Fin k → Bool
  reserved : Fin k → Bool
  peers : Fin k → Fin (PS.parts t) → PeerSegment
  selfCoord : Fin k → Std.Usize
  embeds : ∀ r j, coords (fibres.peer r j) = Function.update (coords r) t j.val
  peerTable : ∀ r j,
    (peers r j).send_len.val = sendSize PS PD t (coords r) j.val ∧
    (peers r j).send_displacement.val = sendDisp PS PD t (coords r) j.val ∧
    (peers r j).receive_len.val = recvSize PS PD t (coords r) j.val ∧
    (peers r j).receive_displacement.val = recvDisp PS PD t (coords r) j.val ∧
    ((peers r j).coordinate = selfCoord r ↔ j.val = coords r t)
  sendFit : ∀ r, sendLen PS PD t (coords r) extra.val ≤ Usize.max
  recvFit : ∀ r, recvLen PS PD t (coords r) extra.val ≤ Usize.max

variable {n M k : ℕ} {PS PD : Pencil (n + 1) M} {t : Fin M}

def Tables.plan (w : Tables n M k PS PD t) : Plan k (PS.parts t) :=
  PencilSpec.Algorithm.Array.TransposeExecution.plan PS PD t w.extra.val w.fibres w.coords
    (fun j => j.val) w.preflight w.reserved

noncomputable def Tables.receives (w : Tables n M k PS PD t) (r : Fin k) :
    List (Fin (PS.parts t)) :=
  (orderedRecvPosts (w.peers r) (w.selfCoord r) w.extra).map Prod.fst

noncomputable def Tables.sends (w : Tables n M k PS PD t) (r : Fin k) :
    List (Fin (PS.parts t)) :=
  (orderedSendPosts (w.peers r) (w.fibres.index r).val (w.selfCoord r) w.extra).map Prod.fst

private theorem map_post_order {α : Type} (l : List α) (keep : α → Bool) (start stop : α → ℕ) :
    (l.filterMap (fun j => if keep j then some (j, start j, stop j) else none)).map Prod.fst =
      l.filter keep := by
  induction l with
  | nil => rfl
  | cons x xs ih => cases e : keep x <;> simp [e, ih]

/-- Exact receive-post membership and order, with the extracted receive predicate. -/
theorem incoming_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) :
    (∀ j, (j ∈ incoming w.plan r) ↔
      ∃ sl, peer_transfer_slice (w.peers r j) false none (some (w.selfCoord r)) w.extra =
        ok (.Ok (some sl)) ∧ sl.use_send_source = false) ∧
    w.receives r = (List.finRange (PS.parts t)).filter (fun j => decide (j ∈ incoming w.plan r)) := by
  have h := (plan_final PS PD t sem w.fibres w.coords (fun j => j.val) (fun _ => rfl)
    w.preflight w.reserved r w.extra (w.peers r) (w.selfCoord r) (w.peerTable r)
    (w.sendFit r) (w.recvFit r)).2.2.2.2 (w.embeds r)
  refine ⟨fun j => ?_, ?_⟩
  · have hj := h.1 j
    change (if w.plan.edge (w.plan.peer r j) (w.plan.index r) = true then _ else _) at hj
    rw [incoming, Finset.mem_filter_univ]
    cases e : w.plan.edge (w.plan.peer r j) (w.plan.index r) <;> simp only [e, Bool.false_eq_true,
      ↓reduceIte, true_iff, false_iff] at hj ⊢
    · rintro ⟨sl, hs, hskip⟩
      rcases hj with hn | ⟨other, ho, hou⟩
      · rw [hs] at hn
        have hfalse := congrArg (fun r : Result _ => r ⦃ (· = .Ok none) ⦄) hn
        simp at hfalse
      · rw [hs] at ho
        have eq := congrArg (fun r : Result _ => r ⦃ (· = .Ok (some other)) ⦄) ho
        simp only [WP.spec_ok, core.result.Result.Ok.injEq, Option.some.injEq, eq_iff_iff,
          iff_true] at eq
        subst other
        exact Bool.false_ne_true (hskip.symm.trans hou)
    · obtain ⟨sl, hs, hu, _⟩ := hj
      exact ⟨sl, hs, hu⟩
  · unfold Tables.receives
    rw [h.2, map_post_order]
    congr 1
    funext j
    change w.plan.edge (w.plan.peer r j) (w.plan.index r) = _
    simp [incoming]

/-- Exact send membership and order, with the extracted send predicate. -/
theorem outgoing_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) :
    (∀ j, (j ∈ outgoing w.plan r) ↔
      ∃ sl, peer_transfer_slice (w.peers r j) true (some (w.selfCoord r)) none w.extra =
        ok (.Ok (some sl))) ∧
    w.sends r = (rotatedPeerOrder (PS.parts t) (w.plan.index r).val).filter
      (fun j => decide (j ∈ outgoing w.plan r)) := by
  have h := plan_final PS PD t sem w.fibres w.coords (fun j => j.val) (fun _ => rfl)
    w.preflight w.reserved r w.extra (w.peers r) (w.selfCoord r) (w.peerTable r)
    (w.sendFit r) (w.recvFit r)
  refine ⟨fun j => ?_, ?_⟩
  · have hj := h.1 j
    change (if w.plan.edge r j = true then _ else _) at hj
    rw [outgoing, Finset.mem_filter_univ]
    cases e : w.plan.edge r j <;> simp only [e, Bool.false_eq_true, ↓reduceIte, true_iff, false_iff] at hj ⊢
    · rintro ⟨sl, hs⟩
      rw [hs] at hj
      have hfalse := congrArg (fun r : Result _ => r ⦃ (· = .Ok none) ⦄) hj
      simp at hfalse
    · obtain ⟨sl, hs, _⟩ := hj
      exact ⟨sl, hs⟩
  · unfold Tables.sends
    rw [h.2.1, map_post_order]
    congr 1
    funext j
    change w.plan.edge r j = _
    simp [outgoing]

private theorem sub_val_of_le {m : ℕ} (i j : Fin m) (h : i ≤ j) :
    (j - i).val = j.val - i.val := by
  rw [Fin.val_sub, show m - i.val + j.val = (j.val - i.val) + m by omega, Nat.add_mod_right,
    Nat.mod_eq_of_lt (by have := j.isLt; omega)]

private theorem sub_val_of_lt {m : ℕ} (i j : Fin m) (h : j < i) :
    (j - i).val = m - i.val + j.val := by
  rw [Fin.val_sub, Nat.mod_eq_of_lt (by have := i.isLt; omega)]

theorem rotated_sorted {m : ℕ} (i : Fin m) :
    (rotatedPeerOrder m i.val).Pairwise (fun a b => a - i < b - i) := by
  unfold rotatedPeerOrder
  rw [List.pairwise_append]
  refine ⟨?_, ?_, ?_⟩
  · rw [List.pairwise_iff_getElem]
    intro a b ha hb hab
    simp only [List.getElem_drop, List.getElem_finRange]
    change ((⟨i.val + a, _⟩ : Fin m) - i).val < ((⟨i.val + b, _⟩ : Fin m) - i).val
    rw [sub_val_of_le, sub_val_of_le]
    · change i.val + a - i.val < i.val + b - i.val
      omega
    · change i.val ≤ i.val + b
      omega
    · change i.val ≤ i.val + a
      omega
  · rw [List.pairwise_iff_getElem]
    intro a b ha hb hab
    simp only [List.getElem_take, List.getElem_finRange]
    change ((⟨a, _⟩ : Fin m) - i).val < ((⟨b, _⟩ : Fin m) - i).val
    simp only [List.length_take, List.length_finRange] at ha hb
    rw [sub_val_of_lt, sub_val_of_lt]
    · change m - i.val + a < m - i.val + b
      omega
    · change b < i.val
      omega
    · change a < i.val
      omega
  · intro a ha b hb
    obtain ⟨a', ha', rfl⟩ := List.mem_iff_getElem.mp ha
    obtain ⟨b', hb', rfl⟩ := List.mem_iff_getElem.mp hb
    simp only [List.getElem_take, List.getElem_drop, List.getElem_finRange]
    change ((⟨i.val + a', _⟩ : Fin m) - i).val < ((⟨b', _⟩ : Fin m) - i).val
    simp only [List.length_drop, List.length_take, List.length_finRange] at ha' hb'
    rw [sub_val_of_le, sub_val_of_lt]
    · change i.val + a' - i.val < m - i.val + b'
      omega
    · change b' < i.val
      omega
    · change i.val ≤ i.val + a'
      omega

theorem rotated_mem {m : ℕ} (i j : Fin m) : j ∈ rotatedPeerOrder m i.val := by
  rw [rotatedPeerOrder, List.mem_append, or_comm, ← List.mem_append, List.take_append_drop]
  exact List.mem_finRange _

private theorem sendPeer_eq_head {m : ℕ} (i j : Fin m) (tail : List (Fin m))
    (sorted : (j :: tail).Pairwise (fun a b => a - i < b - i)) :
    sendPeer i (j :: tail).toFinset (by simp) = j := by
  let l := (j :: tail).toFinset
  have hj : j ∈ l := by simp [l]
  have h := sendPeer_first i (h := ⟨j, hj⟩) hj
  have hmem := sendPeer_mem i (h := (show l.Nonempty from ⟨j, hj⟩))
  have : sendPeer i l ⟨j, hj⟩ ∈ j :: tail := List.mem_toFinset.mp hmem
  rcases List.mem_cons.mp this with eq | ht
  · exact eq
  · exact (not_lt_of_ge h ((List.pairwise_cons.mp sorted).1 _ ht)).elim

noncomputable def Tables.sendHead (w : Tables n M k PS PD t) (r : Fin k) (consumed : ℕ) :
    Option (Fin (PS.parts t)) :=
  ((w.sends r).drop consumed).head?

/-- The rotated post iterator and the FIFO send waits both use this head. Filtering self and
empty edges preserves strictly increasing distance from `local.rank`, including after wrap. -/
theorem sendPeer_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) :
    (∀ j, (j ∈ outgoing w.plan r) ↔
      ∃ sl, peer_transfer_slice (w.peers r j) true (some (w.selfCoord r)) none w.extra =
        ok (.Ok (some sl))) ∧
    ∀ (consumed : ℕ) (j : Fin (PS.parts t)) tail, (w.sends r).drop consumed = j :: tail →
      sendPeer (w.plan.index r) (j :: tail).toFinset (by simp) = j ∧
      w.sendHead r consumed = some j := by
  obtain ⟨hker, hout⟩ := outgoing_final sem w r
  refine ⟨hker, fun consumed j tail h => ⟨sendPeer_eq_head _ _ _ ?_, by simp [Tables.sendHead, h]⟩⟩
  rw [← h, hout]
  exact ((rotated_sorted _).filter _).drop

end PencilSpec.Impl.Array.Transpose.P2pOverlapOrder
