import PencilSpec.Impl.Array.Transpose.P2pOverlapGate
import PencilSpec.Impl.Array.Transpose.P2pOverlapOrder

namespace PencilSpec.Impl.Array.Transpose.P2pOverlapProtocol

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Array.P2pOverlap.Model
open PencilSpec.Spec.Protocol (System)
open PencilSpec.Spec.Array.P2pTransposeContract (Callback)
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Impl.TransposeKernel (peer_transfer_slice)
open P2pOverlapOrder

variable {k m n M : ℕ} {PS PD : Pencil (n + 1) M} {t : Fin M}

inductive Pc where
  | postRecv (i : ℕ)
  | postSend (i : ℕ)
  | waitRecv (i : ℕ)
  | callback
  | waitSend (o : Callback) (i : ℕ)
  | status (o : Callback)
  deriving DecidableEq

def Pc.initial : Pc := .postRecv 0

/-- A rank has FIFO receive and send handles. An index is the number of iterations of the
corresponding post loop or `drain(..)` already executed. -/
structure Orders (k m : ℕ) where
  receives : Fin k → List (Fin m)
  sends : Fin k → List (Fin m)

noncomputable def orders (w : Tables n M k PS PD t) : Orders k (PS.parts t) :=
  ⟨w.receives, w.sends⟩

def Orders.phase (q : Orders k m) (r : Fin k) : Pc → Phase m
  | .postRecv i => .postRecv ((q.receives r).drop i).toFinset
  | .postSend i => .postSend ((q.sends r).drop i).toFinset
  | .waitRecv i => .waitRecv ((q.receives r).drop i).toFinset
  | .callback => .run
  | .waitSend o i => .waitSend o ((q.sends r).drop i).toFinset
  | .status o => .barrier o

def Orders.project (q : Orders k m) (pcs : Fin k → Pc) : Ranks k m :=
  fun r => q.phase r (pcs r)

def Orders.posted (q : Orders k m) (r : Fin k) : Pc → List (Fin m)
  | .postRecv _ => []
  | .postSend i => (q.sends r).take i
  | _ => q.sends r

/-- The head completion is the only wait the caller issues. The readiness bit is a native
hypothesis; failure to complete this wait is not a transition to a later request. -/
def visitHead (left : List (Fin m)) (ready : Fin m → Bool)
    (event : Option (Fin m) → Action k m) (next advance : Pc) : List (Action k m × Pc) :=
  match left with
  | [] => [(event none, advance)]
  | j :: _ => if ready j then [(event (some j), next)] else []

theorem visitHead_refines {left : List (Fin m)} (hn : left.Nodup)
    (ready : Fin m → Bool) (event : Option (Fin m) → Action k m)
    (advance : Pc) (next : Pc) (project : Pc → Phase m) (stay : Finset (Fin m) → Phase m)
    (pick : left.toFinset.Nonempty → Fin m)
    (hhead : ∀ j xs, (h : left = j :: xs) → pick (by rw [h]; simp) = j)
    (hnext : ∀ j xs, left = j :: xs → project next = stay xs.toFinset) :
    (visitHead left ready event next advance).map (fun (e, pc) => (e, project pc)) =
      visit left.toFinset ready event stay (project advance) pick := by
  cases left with
  | nil => simp [visitHead, visit]
  | cons j xs =>
    have hne : (j :: xs).toFinset.Nonempty := by simp
    have hnot : j ∉ xs.toFinset := by simpa using (List.nodup_cons.mp hn).1
    unfold visit
    rw [dite_eq_left hne, hhead j xs rfl]
    simp only [visitHead, List.toFinset_cons, Finset.erase_insert hnot]
    split <;> simp [hnext j xs rfl]

private theorem head_min {j : Fin m} {xs : List (Fin m)}
    (sorted : (j :: xs).Pairwise (· < ·)) :
    (j :: xs).toFinset.min' (by simp) = j := by
  apply le_antisymm
  · exact Finset.min'_le _ _ (by simp)
  · refine Finset.le_min' _ _ _ ?_
    intro b hb
    rcases List.mem_cons.mp (List.mem_toFinset.mp hb) with rfl | h
    · exact le_rfl
    · exact ((List.pairwise_cons.mp sorted).1 b h).le

private theorem recv_order [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) :
    (w.receives r).Pairwise (· < ·) := by
  rw [(incoming_final sem w r).2]
  exact (List.sortedLT_finRange _).pairwise.filter _

private theorem recv_set [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) :
    (w.receives r).toFinset = incoming w.plan r := by
  rw [(incoming_final sem w r).2]
  ext j
  simp

private theorem send_set [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) :
    (w.sends r).toFinset = outgoing w.plan r := by
  rw [(outgoing_final sem w r).2]
  ext j
  simp [rotated_mem]

/-- Initial receive loop, only constructed after admission, starts at the full kernel-selected
roster, even on ranks with no incoming edges. -/
theorem first_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) :
    (∀ r j, j ∈ incoming w.plan r ↔ ∃ sl,
      peer_transfer_slice (w.peers r j) false none (some (w.selfCoord r)) w.extra =
        ok (.Ok (some sl)) ∧ sl.use_send_source = false) ∧
    (orders w).project (fun _ => Pc.initial) = first w.plan := by
  refine ⟨fun r => (incoming_final sem w r).1, ?_⟩
  funext r
  simp [Pc.initial, orders, Orders.project, Orders.phase, first, recv_set sem w r]

/-- `MPI_Irecv` has completed only after its matching `MPI_Isend` was posted. Only this
one origin rank's already-posted prefix is consulted. -/
def Orders.receiveReady (q : Orders k m) (f : Fibres k m) (pcs : Fin k → Pc)
    (r : Fin k) (j : Fin m) : Bool :=
  (q.posted (f.peer r j) (pcs (f.peer r j))).contains (f.index r)

def Orders.choices (q : Orders k m) (p : Plan k m) (sendReady : SendReady k m)
    (pcs : Fin k → Pc) (r : Fin k) : List (Action k m × Pc) :=
  match pcs r with
  | .postRecv i => visitHead ((q.receives r).drop i) (fun _ => true) (.postRecv r) (.postRecv (i + 1)) (.postSend 0)
  | .postSend i => visitHead ((q.sends r).drop i) (fun _ => true) (.postSend r) (.postSend (i + 1)) (.waitRecv 0)
  | .waitRecv i => visitHead ((q.receives r).drop i) (q.receiveReady p.toFibres pcs r)
      (.waitRecv r) (.waitRecv (i + 1)) .callback
  | .callback => [Callback.ok, .err, .panic].map fun o => (.run r o, .waitSend o 0)
  | .waitSend o i => visitHead ((q.sends r).drop i) (sendReady (q.project pcs) r)
      (.waitSend r) (.waitSend o (i + 1)) (.status o)
  | .status _ => []

private theorem nodup_of_order {α : Type} {f : α → ℕ} {l : List α}
    (h : l.Pairwise fun a b => f a < f b) : l.Nodup :=
  List.Pairwise.imp (S := (· ≠ ·)) (fun {a b} hlt eq => by subst b; exact lt_irrefl _ hlt) h

private theorem recv_nodup [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) : (w.receives r).Nodup :=
  nodup_of_order (f := Fin.val) (recv_order sem w r)

private theorem send_nodup [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) : (w.sends r).Nodup := by
  rw [(outgoing_final sem w r).2]
  exact nodup_of_order (f := fun j => (j - w.plan.index r).val) ((rotated_sorted _).filter _)

private theorem prefix_eq_sdiff {α : Type} [DecidableEq α] {l : List α} (h : l.Nodup) (i : ℕ) :
    (l.take i).toFinset = l.toFinset \ (l.drop i).toFinset := by
  have hd : List.Disjoint (l.take i) (l.drop i) := by
    have hn : (l.take i ++ l.drop i).Nodup := by simpa
    intro a ha hb
    exact (List.nodup_append.mp hn).2.2 a ha a hb rfl
  ext a
  simp only [List.mem_toFinset, Finset.mem_sdiff]
  refine ⟨fun ha => ⟨List.mem_of_mem_take ha, fun hb => hd ha hb⟩, fun ⟨ha, hb⟩ => ?_⟩
  rw [← List.take_append_drop i l, List.mem_append] at ha
  exact ha.resolve_right hb

private theorem posted_eq [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) (pc : Pc) :
    ((orders w).posted r pc).toFinset = (requests w.plan r ((orders w).phase r pc)).postedSend := by
  cases pc <;> simp [Orders.posted, Orders.phase, orders, requests, send_set sem w r]
  rw [prefix_eq_sdiff (send_nodup sem w r), send_set sem w r]

private theorem ready_eq [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (pcs : Fin k → Pc) (r : Fin k) (j : Fin (PS.parts t)) :
    (orders w).receiveReady w.plan.toFibres pcs r j =
      decide (w.plan.index r ∈ (requests w.plan (w.plan.peer r j) ((orders w).project pcs (w.plan.peer r j))).postedSend) := by
  unfold Orders.project
  rw [← posted_eq sem w]
  simp [Orders.receiveReady]

private theorem drop_succ_eq_tail {α : Type} (l : List α) (i : ℕ) (j : α) xs
    (h : l.drop i = j :: xs) : l.drop (i + 1) = xs := by
  rw [List.drop_add_one_eq_tail_drop, h]
  rfl

def Orders.remaining (q : Orders k m) (r : Fin k) (i : ℕ) (sending : Bool) : List (Fin m) :=
  (if sending then q.sends r else q.receives r).drop i

/-- Blocking at the head is preserved for both the rank-ordered receive list and the rotated
send list, for every prefix consumed by the corresponding native loop. -/
theorem visit_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (r : Fin k) (i : ℕ) (sending : Bool)
    (ready : Fin (PS.parts t) → Bool) (event : Option (Fin (PS.parts t)) → Action k (PS.parts t))
    (project : Pc → Phase (PS.parts t)) (stay : Finset (Fin (PS.parts t)) → Phase (PS.parts t))
    (next advance : Pc)
    (hnext : project next = stay (((if sending then w.sends r else w.receives r).drop (i + 1)).toFinset)) :
    let left := (orders w).remaining r i sending
    (∀ j, j ∈ (if sending then outgoing w.plan r else incoming w.plan r) ↔
      ∃ sl, peer_transfer_slice (w.peers r j) sending
        (if sending then some (w.selfCoord r) else none)
        (if sending then none else some (w.selfCoord r)) w.extra = ok (.Ok (some sl)) ∧
        (sending = false → sl.use_send_source = false)) ∧
    (visitHead left ready event next advance).map (fun (e, pc) => (e, project pc)) =
      visit left.toFinset ready event stay (project advance)
        (fun h => if sending then sendPeer (w.plan.index r) left.toFinset h else left.toFinset.min' h) := by
  unfold Orders.remaining
  cases sending with
  | false =>
    refine ⟨fun j => by simpa using (incoming_final sem w r).1 j, ?_⟩
    apply visitHead_refines (recv_nodup sem w r).drop
    · intro j xs eq
      simp only [Bool.false_eq_true, ↓reduceIte]
      have head (l : List (Fin (PS.parts t))) (hl : l = j :: xs) (hs : l.Pairwise (· < ·)) :
          l.toFinset.min' (by rw [hl]; simp) = j := by subst l; exact head_min hs
      exact head _ eq (recv_order sem w r).drop
    · intro j xs eq
      simp only [Bool.false_eq_true, ↓reduceIte] at hnext eq
      rw [hnext, drop_succ_eq_tail _ _ _ _ eq]
  | true =>
    refine ⟨fun j => by simpa using (outgoing_final sem w r).1 j, ?_⟩
    apply visitHead_refines (send_nodup sem w r).drop
    · intro j xs eq
      simp only [↓reduceIte]
      have head (l : List (Fin (PS.parts t))) (hl : l = j :: xs) :
          sendPeer (w.plan.index r) l.toFinset (by rw [hl]; simp) = j := by
        subst l
        exact ((sendPeer_final sem w r).2 i j xs eq).1
      exact head _ eq
    · intro j xs eq
      simp only [↓reduceIte] at hnext eq
      rw [hnext, drop_succ_eq_tail _ _ _ _ eq]

/-- List-cursor steps of the four Rust request loops agree with `choices`. The local
callback is invoked once, between the receive and send drains. -/
theorem choices_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (sendReady : SendReady k (PS.parts t))
    (pcs : Fin k → Pc) (r : Fin k) :
    (∀ j, (j ∈ outgoing w.plan r) ↔ ∃ sl,
      peer_transfer_slice (w.peers r j) true (some (w.selfCoord r)) none w.extra = ok (.Ok (some sl))) ∧
    ((orders w).choices w.plan sendReady pcs r).map (fun (e, pc) => (e, (orders w).phase r pc)) =
      choices w.plan sendReady ((orders w).project pcs) r ((orders w).project pcs r) := by
  refine ⟨(outgoing_final sem w r).1, ?_⟩
  cases h : pcs r with
  | postRecv i =>
    have hv := (visit_final sem w r i false (fun _ => true) (.postRecv r) ((orders w).phase r)
      .postRecv (.postRecv (i + 1)) (.postSend 0) rfl).2
    simpa [Orders.choices, Orders.remaining, Orders.project, Orders.phase, orders, h, choices, send_set sem w r] using hv
  | postSend i =>
    have hv := (visit_final sem w r i true (fun _ => true) (.postSend r) ((orders w).phase r)
      .postSend (.postSend (i + 1)) (.waitRecv 0) rfl).2
    simpa [Orders.choices, Orders.remaining, Orders.project, Orders.phase, orders, h, choices, recv_set sem w r] using hv
  | waitRecv i =>
    have hv := (visit_final sem w r i false ((orders w).receiveReady w.plan.toFibres pcs r)
      (.waitRecv r) ((orders w).phase r) .waitRecv (.waitRecv (i + 1)) .callback rfl).2
    have hr : (orders w).receiveReady w.plan.toFibres pcs r = fun j =>
        decide (w.plan.index r ∈ (requests w.plan (w.plan.peer r j)
          ((orders w).project pcs (w.plan.peer r j))).postedSend) := funext (ready_eq sem w pcs r)
    simp only [Orders.choices, h, hr]
    rw [hr] at hv
    simpa [Orders.remaining, Orders.project, Orders.phase, orders, h, choices] using hv
  | callback => simp [Orders.choices, Orders.project, Orders.phase, orders, h, choices, send_set sem w r]
  | waitSend o i =>
    have hv := (visit_final sem w r i true (sendReady ((orders w).project pcs) r) (.waitSend r)
      ((orders w).phase r) (.waitSend o) (.waitSend o (i + 1)) (.status o) rfl).2
    simpa [Orders.choices, Orders.remaining, Orders.project, Orders.phase, orders, h, choices] using hv
  | status o => simp [Orders.choices, Orders.project, Orders.phase, h, choices]

inductive Run (k : ℕ) where
  | enter
  | rejected
  | active (pcs : Fin k → Pc)
  | done (results : Fin k → Callback)

def Orders.view (q : Orders k m) : Run k → Machine k m
  | .enter => .enter
  | .rejected => .rejected
  | .active pcs => .active (q.project pcs)
  | .done rs => .done rs

def Pc.atStatus : Pc → Bool
  | .status _ => true
  | _ => false

def Pc.result : Pc → Callback
  | .status o => o
  | _ => .ok

open P2pOverlapGate (AgreementStage)
open PencilSpec.Impl.PreflightKernel (PreflightOutcome preflight_outcome)

def startAfterFlags (o : PreflightOutcome) : Run k :=
  match o with
  | .Proceed => .active (fun _ => Pc.initial)
  | _ => .rejected

/-- The outer descriptor gate can reject without initializing `Model`. Once it has agreed,
rejection needs only the two flag lanes. The actual request tables are used only on admission. -/
def checked (p : Plan k m) (stage : AgreementStage) (o : PreflightOutcome) : Option (Machine k m) :=
  match stage, o with
  | .agreed, .Proceed => some (.active (first p))
  | .agreed, _ => some .rejected
  | _, _ => none

open Finset Aeneas.Std PencilSpec.Impl.TransposeKernel in
theorem afterCheck_final [NeZero k] [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (p : Plan k (PS.parts t)) (stage : AgreementStage) (r : Fin k) :
    match stage with
    | .headerMismatch => checked p stage .DescriptorMismatch = none
    | .agreed | .tailMismatch =>
      ∀ (vf rf : Std.U64),
        vf.val = univ.sup' univ_nonempty (fun s =>
          PencilSpec.Algorithm.Array.Preflight.indicator (!p.preflight s)) →
        rf.val = univ.sup' univ_nonempty (fun s =>
          PencilSpec.Algorithm.Array.Preflight.indicator (!(p.preflight s && p.reserved s))) →
        ∃ failed o, local_reservation_failed (p.preflight r) (p.reserved r) = ok failed ∧
          preflight_outcome (stage == .agreed)
            (if stage == .agreed then vf else 0#u64)
            (if stage == .agreed then rf else 0#u64) (p.preflight r && !failed) = ok o ∧
          checked p stage o = (if stage = .agreed then some (afterCheck p) else none) ∧
          (stage = .agreed → o = .Proceed → ∀ w : Tables n M k PS PD t,
            w.plan = p → (orders w).view (startAfterFlags o) = afterCheck w.plan) := by
  have h := P2pOverlapGate.passed_final p r stage
  cases stage with
  | headerMismatch => rfl
  | tailMismatch =>
    intro vf rf hv hr
    obtain ⟨failed, o, hf, ho, _⟩ := h vf rf hv hr
    exact ⟨failed, o, hf, ho, rfl, fun he => by cases he⟩
  | agreed =>
    intro vf rf hv hr
    obtain ⟨failed, o, hf, ho, hp⟩ := h vf rf hv hr
    refine ⟨failed, o, hf, ho, ?_, ?_⟩
    · by_cases eq : o = .Proceed
      · rw [eq] at hp
        simp [eq, checked, afterCheck, (hp.mp rfl).2]
      · have hp' : passed p ≠ true := fun pass => eq (hp.mpr ⟨rfl, pass⟩)
        cases o <;> simp_all [checked, afterCheck]
    · intro _ eq w hpw
      subst o
      have hpass := (hp.mp rfl).2
      simp only [startAfterFlags, Orders.view, (first_final sem w).2, afterCheck, hpw, hpass, ↓reduceIte]

/-- This layer's status event is the one Cartesian `Allreduce(MAX)`; ranks that only finished
the receive drain are not yet taking part. The `done` snapshot retains each local callback result
for the subsequent public result selection. -/
def Orders.successors (q : Orders k m) (p : Plan k m) (o : PencilSpec.Impl.PreflightKernel.PreflightOutcome)
    (sendReady : SendReady k m) : Run k → List (Action k m × Run k)
  | .enter => [(.preflight, startAfterFlags o)]
  | .rejected => [(.terminated, .rejected)]
  | .active pcs =>
    if ∀ r, (pcs r).atStatus = true then [(.status, .done fun r => (pcs r).result)]
    else (List.finRange k).flatMap fun r =>
      (q.choices p sendReady pcs r).map fun (label, pc) => (label, .active (Function.update pcs r pc))
  | .done rs => [(.terminated, .done rs)]

private theorem at_status {m : ℕ} {q : Orders k m} (r : Fin k) (pc : Pc) :
    atBarrier (q.phase r pc) = pc.atStatus := by cases pc <;> rfl

private theorem project_update {q : Orders k m} (pcs : Fin k → Pc) (r : Fin k) (pc : Pc) :
    q.project (Function.update pcs r pc) = Function.update (q.project pcs) r (q.phase r pc) := by
  funext j
  by_cases eq : j = r <;> simp [Orders.project, eq]

/-- Matching rank-local steps and the status collective produce an exact successor list.
Here the descriptor gate is already agreed; early exits are covered by `P2pOverlapGate`. -/
theorem successors_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (sendReady : SendReady k (PS.parts t))
    (pcs : Fin k → Pc) (o : PencilSpec.Impl.PreflightKernel.PreflightOutcome) :
    (∀ r j, (j ∈ outgoing w.plan r) ↔ ∃ sl,
      peer_transfer_slice (w.peers r j) true (some (w.selfCoord r)) none w.extra = ok (.Ok (some sl))) ∧
    ((orders w).successors w.plan o sendReady (.active pcs)).map
      (fun (event, s) => (event, (orders w).view s)) =
      successors w.plan sendReady (.active ((orders w).project pcs)) := by
  refine ⟨fun r => (outgoing_final sem w r).1, ?_⟩
  simp only [Orders.successors, successors, Orders.project, at_status]
  split
  · rename_i ha
    have hr (r : Fin k) : outcomes ((orders w).project pcs) r = (pcs r).result := by
      have h := ha r
      cases e : pcs r <;> simp_all [Pc.atStatus, Pc.result, outcomes, Orders.project, Orders.phase, callback]
    simp only [List.map_cons, List.map_nil, Orders.view, funext hr]
  · simp only [List.map_flatMap]
    congr 1
    funext r
    have hc := (choices_final sem w sendReady pcs r).2
    change _ = (choices w.plan sendReady ((orders w).project pcs) r ((orders w).project pcs r)).map _
    rw [← hc]
    simp only [List.map_map, Function.comp_def, Orders.view, project_update]

def Orders.system (q : Orders k m) (p : Plan k m) (o : PencilSpec.Impl.PreflightKernel.PreflightOutcome)
    (sendReady : SendReady k m) : System (Run k) where
  init := (· = .enter)
  next s t := ∃ event, (event, t) ∈ q.successors p o sendReady s

/-- Match each step on the admitted-descriptor branch plus the bit-rejected terminal branch.
The premise is the preceding `afterCheck_final` result, not a premise about any payload step. -/
theorem protocol_final [NeZero (PS.parts t)] (sem : MpiSemantics (PS.parts t))
    (w : Tables n M k PS PD t) (o : PencilSpec.Impl.PreflightKernel.PreflightOutcome)
    (sendReady : SendReady k (PS.parts t)) (hag : (orders w).view (startAfterFlags o) = afterCheck w.plan) :
    (∀ r j, (j ∈ outgoing w.plan r) ↔ ∃ sl,
      peer_transfer_slice (w.peers r j) true (some (w.selfCoord r)) none w.extra = ok (.Ok (some sl))) ∧
    ((orders w).system w.plan o sendReady).Refines (protocol w.plan sendReady) (orders w).view := by
  refine ⟨fun r => (outgoing_final sem w r).1, ⟨?_, ?_⟩⟩
  · intro _ eq
    cases eq
    rfl
  · intro s t _ h
    obtain ⟨e, he⟩ := h
    refine Or.inl ⟨e, ?_⟩
    have hmap := List.mem_map_of_mem (f := fun (e, s) => (e, (orders w).view s)) he
    cases s with
    | enter =>
      simp only [Orders.successors, List.map_cons, List.map_nil] at hmap
      rw [hag] at hmap
      exact hmap
    | rejected => exact hmap
    | done cb => exact hmap
    | active pcs => rwa [(successors_final sem w sendReady pcs o).2] at hmap

end PencilSpec.Impl.Array.Transpose.P2pOverlapProtocol
