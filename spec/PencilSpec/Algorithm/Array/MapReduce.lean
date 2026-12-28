import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Algorithm.Array.ArrayOps.Pointwise

/-! `map_reduce2`, `map_reduce3` and `map_reduce_many` (`collectives.rs`). -/
namespace PencilSpec.Algorithm.Array.MapReduce

open Finset
open PencilSpec.Spec.Array.ArrayOps PencilSpec.Spec.Array.Collectives
open PencilSpec.Algorithm.Array.LayoutPreflight PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.ArrayOps.Pointwise ArrayLayout

variable {k : ℕ} {α β : Type}

/-! ## One rank -/

/-- One input view: what its descriptor reads, and its local storage. The inputs of `map_reduce2`
and `map_reduce3` may have different element types; `α` is then their sum. -/
structure Input (α : Type) where
  call : Call
  src : ℕ → α

/-- One rank's call. `related` holds when the inputs share their topology and
`MPI_Comm_compare` accepts their communicators. -/
structure Rank (α β : Type) where
  operation : ℕ
  /-- The const generics `N` and `M`. -/
  dims : ℕ × ℕ
  inputs : List (Input α)
  spatial : ℕ
  neutral : β
  related : Bool

/-- Allocations that a rank attempts and that fail, with their error: the `lengths` vector, the
combined descriptor, the broadcast shape, stride table `i` (the inputs in order, then the output)
and the rank partials. `buffers` says whether the two reduction buffers of `collective_descriptor`
are allocated. -/
structure Resources (k : ℕ) where
  usizeMax : ℕ
  usize_lt : usizeMax < 2 ^ 64
  lengths : Fin k → Option Error
  descriptor : Fin k → Option Error
  buffers : Fin k → Bool
  shape : Fin k → Option Error
  strides : Fin k → ℕ → Option Error
  partials : Fin k → Option Error

/-- `broadcast_shape_dims`. -/
def broadcastShape : List ℕ → List ℕ → Option (List ℕ)
  | [], [] => some []
  | a :: as, b :: bs =>
    if a = b ∨ b = 1 then (broadcastShape as bs).map (a :: ·)
    else if a = 1 then (broadcastShape as bs).map (b :: ·)
    else none
  | _, _ => none

/-- `write_strides`: every running product must fit. -/
def stridesError (usizeMax : ℕ) (dims : List ℕ) : Option Error :=
  if ∀ i ≤ dims.length, (dims.take i).prod ≤ usizeMax then none else some .countOverflow

namespace Rank

variable (c : Rank α β)

def extents : List (List ℕ) := c.inputs.map fun i => i.call.extra

/-- The broadcast shape of all inputs. -/
def shape? : Option (List ℕ) :=
  match c.extents with
  | [] => none
  | d :: ds => ds.foldlM broadcastShape d

def shape : List ℕ := c.shape?.getD []

/-- `global_len` of the first input. -/
def globalLen : ℕ := (c.inputs.head?.map fun i => i.call.shape.prod).getD 0

/-- `same_layout` with the first input, and related communicators. -/
def aligned : Bool :=
  c.related && c.inputs.all fun i => c.inputs.head?.all fun h =>
    i.call.shape == h.call.shape && i.call.decomp == h.call.decomp && i.call.perm == h.call.perm &&
      i.call.grid == h.call.grid

/-- `combine_descriptors`: the descriptors of the inputs, built with the operation of this call and
root word 0, then the bytes of the neutral value. -/
def words (bits : β → List ℕ) : List ℕ :=
  (c.inputs.map fun i => { i.call with operation := c.operation, root := 0 }.words).flatten ++
    bits c.neutral

def expected (bits : β → List ℕ) (usizeMax : ℕ) : Option ℕ :=
  if 2 * (c.words bits).length ≤ usizeMax then some (2 * (c.words bits).length) else none

def Bounded : Prop := c.operation < 2 ^ 64 ∧ c.dims.1 < 2 ^ 64 ∧ c.dims.2 < 2 ^ 64 ∧
  c.inputs.length < 2 ^ 64

/-- The first failing stride table: the inputs in order, then the output. -/
def firstStrides (usizeMax : ℕ) (fault : ℕ → Option Error) : Except Error Unit :=
  match (c.extents ++ [c.shape]).zipIdx.findSome? fun (dims, i) =>
      (fault i).or (stridesError usizeMax dims) with
  | some e => .error e
  | none => .ok ()

/-- The local and global counts of the plan. -/
def counts (usizeMax : ℕ) : Except Error Unit :=
  if c.shape.prod ≤ usizeMax ∧ c.spatial * c.shape.prod ≤ usizeMax ∧
      c.globalLen * c.shape.prod ≤ usizeMax then .ok () else .error .countOverflow

end Rank

/-! ## Preparation -/

/-- `Result::map_err(|_| e)`. -/
def withError {γ : Type} (e : Error) (x : Except Error γ) : Except Error γ :=
  match x with
  | .error _ => .error e
  | .ok v => .ok v

/-- A step that a resource may fail. -/
def unlessFault {γ : Type} (fault : Option Error) (x : Except Error γ) : Except Error γ :=
  match fault with
  | some e => .error e
  | none => x

/-- The shape step of `prepare_map_reduce_fixed`. Two inputs report a mismatch as `Ok(None)`, three
as an error when the first pair already mismatches. -/
def fixedShape : List (List ℕ) → Except Error (Option (List ℕ))
  | [a, b] => .ok (broadcastShape a b)
  | [a, b, d] => match broadcastShape a b with
    | none => .error .preconditionFailed
    | some s => .ok (broadcastShape s d)
  | _ => .error .preconditionFailed

section Prepare
variable [NeZero k] (bits : β → List ℕ) (ranks : Fin k → Rank α β) (m : Resources k)

/-- `reserve_agreed_vec` for the rank partials. -/
def reservePartials (r : Fin k) : Except Error Unit :=
  agree .preconditionFailed (fun s => unlessFault (m.partials s) (.ok ())) r

/-- `prepare_map_reduce_fixed`, `prepare_broadcast_plan` and the partials of `run_map_reduce`.
`common` is `map_err_to_common`: false for `map_reduce2`, true for `map_reduce3`. -/
def prepareFixed (common : Bool) (r : Fin k) : Except Error Unit :=
  (agreeDescriptor (fun s => ![4, (ranks s).operation, (ranks s).dims.1, (ranks s).dims.2,
      ((ranks s).expected bits m.usizeMax).getD (2 ^ 64 - 1)])
    (fun s => descriptorReady ((ranks s).expected bits m.usizeMax) (halves ((ranks s).words bits))
      ((m.descriptor s).isNone && m.buffers s))
    (fun s => halves ((ranks s).words bits)) r).bind fun _ =>
  (agree .preconditionFailed (fun s =>
    let shape := unlessFault (m.shape s) (fixedShape (ranks s).extents)
    if common then withError .preconditionFailed shape else shape) r).bind fun _ =>
  (agree .preconditionFailed (fun s =>
    match (ranks s).aligned, fixedShape (ranks s).extents with
    | true, .ok (some _) => Except.ok ()
    | _, _ => .error .preconditionFailed) r).bind fun _ =>
  (agree (if common then .preparationFailed else .preconditionFailed) (fun s =>
    let strides := (ranks s).firstStrides m.usizeMax (m.strides s)
    if (ranks s).shape.prod = 0 then .ok ()
    else if common then
      if (ranks s).shape.prod ≤ m.usizeMax then withError .preparationFailed strides
      else .error .preparationFailed
    else strides) r).bind fun _ =>
  (agree .countOverflow (fun s => (ranks s).counts m.usizeMax) r).bind fun _ =>
  reservePartials m r

/-- The local preparation of `prepare_map_reduce_many`, in its order. -/
def manyLocal (s : Fin k) : Except Error ℕ :=
  let c := ranks s
  if c.inputs = [] then .error .preconditionFailed
  else unlessFault (m.lengths s) <| match c.expected bits m.usizeMax with
    | none => .error .countOverflow
    | some expected =>
      unlessFault (m.descriptor s) <| unlessFault (m.shape s) <|
        match c.shape? with
        | none => .error .preconditionFailed
        | some shape =>
          if ¬ shape.prod ≤ m.usizeMax then .error .countOverflow
          else ((if shape.prod = 0 then .ok () else c.firstStrides m.usizeMax (m.strides s)) :
              Except Error Unit).bind fun _ =>
            (c.counts m.usizeMax).map fun _ => expected

/-- `prepare_map_reduce_many` and `reserve_partials_and_refs`. One reduction agrees on success and
on the descriptor length. -/
def prepareMany (r : Fin k) : Except Error Unit :=
  if ¬ headersEqual (fun s => ![4, (ranks s).operation, (ranks s).dims.1, (ranks s).dims.2,
      (ranks s).inputs.length]) then .error .descriptorMismatch
  else (agree .preconditionFailed (manyLocal bits ranks m) r).bind fun _ =>
    if univ.inf' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0) ≠
        univ.sup' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0) then
      .error .descriptorMismatch
    else (collectiveDescriptor
        (fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
          (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s))
        (fun s => halves ((ranks s).words bits)) r).bind fun _ =>
      (agree .preconditionFailed (fun s => if (ranks s).aligned then Except.ok ()
        else .error .preconditionFailed) r).bind fun _ =>
      reservePartials m r

end Prepare

/-! ## Traversal and fold -/

/-- The slot that output position `n` reads in the extra dimensions of one input. -/
def inputSlot (input output : List ℕ) (n : ℕ) : ℕ :=
  if h : input.length = output.length then broadcastSlot input output h n else 0

/-- `for_each_fixed_plan!` and `for_each_many`: the extra positions outside, the local spatial slots
inside. -/
def visits (c : Rank α β) : List (List α) :=
  (List.range c.shape.prod).flatMap fun n => (List.range c.spatial).map fun j =>
    c.inputs.map fun i => i.src (inputSlot i.call.extra c.shape n * c.spatial + j)

/-- The same walk with the specification's broadcast index. -/
def specVisits (c : Rank α β) : List (List α) :=
  (List.range c.shape.prod).flatMap fun n => (List.range c.spatial).map fun j =>
    c.inputs.map fun i => i.src (colMajorOffset i.call.extra
      (broadcastIndex i.call.extra (colMajorDecode c.shape n)) * c.spatial + j)

/-- `run_map_reduce` after a preparation: each rank folds its values from its neutral value, all
partials are gathered, and every rank folds them in rank order. -/
def mapReduce (prepare : Fin k → Except Error Unit) (ranks : Fin k → Rank α β) (f : List α → β)
    (op : β → β → β) (r : Fin k) : Except Error β :=
  (prepare r).map fun _ =>
    let partials := List.ofFn fun s =>
      (visits (ranks s)).foldl (fun acc values => op acc (f values)) (ranks s).neutral
    partials.foldl op (ranks r).neutral

/-! ## Broadcasting -/

lemma compatible_refl (d : List ℕ) : BroadcastCompatible d d :=
  List.forall₂_same.mpr fun _ _ => .inl rfl

lemma compatible_trans {a b c : List ℕ} (h : BroadcastCompatible a b)
    (g : BroadcastCompatible b c) : BroadcastCompatible a c := by
  induction h generalizing c with
  | nil => cases g; exact .nil
  | cons h _ ih =>
    cases g with
    | cons g gs => exact .cons (by rcases h with rfl | rfl <;> tauto) (ih gs)

lemma broadcastShape_compatible {a b s : List ℕ} (h : broadcastShape a b = some s) :
    BroadcastCompatible a s ∧ BroadcastCompatible b s := by
  induction a generalizing b s with
  | nil => cases b with
    | nil => cases h; exact ⟨.nil, .nil⟩
    | cons => cases h
  | cons x xs ih => cases b with
    | nil => cases h
    | cons y ys =>
      unfold broadcastShape at h
      split_ifs at h with h1 h2
      · obtain ⟨t, ht, rfl⟩ := Option.map_eq_some_iff.mp h
        exact ⟨.cons (.inl rfl) (ih ht).1, .cons (by tauto) (ih ht).2⟩
      · obtain ⟨t, ht, rfl⟩ := Option.map_eq_some_iff.mp h
        exact ⟨.cons (.inr h2) (ih ht).1, .cons (.inl rfl) (ih ht).2⟩

lemma foldShape_compatible (ds : List (List ℕ)) (d s : List ℕ)
    (h : ds.foldlM broadcastShape d = some s) :
    BroadcastCompatible d s ∧ ∀ e ∈ ds, BroadcastCompatible e s := by
  induction ds generalizing d with
  | nil => cases h; exact ⟨compatible_refl _, by simp⟩
  | cons e es ih =>
    simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨t, h1, h2⟩ := h
    obtain ⟨g1, g2⟩ := ih t h2
    obtain ⟨h1, h3⟩ := broadcastShape_compatible h1
    refine ⟨compatible_trans h1 g1, fun x hx => ?_⟩
    rcases List.mem_cons.mp hx with rfl | hx
    · exact compatible_trans h3 g1
    · exact g2 x hx

lemma shape_compatible (c : Rank α β) (ok : c.shape?.isSome) :
    ∀ i ∈ c.inputs, BroadcastCompatible i.call.extra c.shape := by
  obtain ⟨s, hs⟩ := Option.isSome_iff_exists.mp ok
  have shape : c.shape = s := by simp [Rank.shape, hs]
  intro i hi
  have mem : i.call.extra ∈ c.extents := List.mem_map.mpr ⟨i, hi, rfl⟩
  rw [shape]
  unfold Rank.shape? at hs
  split at hs
  · cases hs
  · rename_i d ds he
    obtain ⟨h1, h2⟩ := foldShape_compatible ds d s hs
    rw [he] at mem
    rcases List.mem_cons.mp mem with h | h
    · rw [h]; exact h1
    · exact h2 _ h

/-- The walk reads what the specification's broadcast index names. -/
theorem visits_eq (c : Rank α β) (ok : c.shape?.isSome) : visits c = specVisits c := by
  unfold visits specVisits
  refine List.flatMap_congr fun n hn => List.map_congr_left fun j _ =>
    List.map_congr_left fun i hi => ?_
  have h := shape_compatible c ok i hi
  rw [inputSlot, dite_eq_left h.length_eq,
    (broadcastLinearRust_eq_colMajorOffset h (List.mem_range.mp hn)).1]

/-! ## Agreement of a preparation -/

/-- All ranks succeed or all fail. -/
def Uniform {γ : Type} (x : Fin k → Except Error γ) : Prop := ∀ r s, (x r).isOk = (x s).isOk

lemma isOk_iff {γ : Type} (x : Except Error γ) : x.isOk = true ↔ ∃ v, x = .ok v := by
  cases x <;> simp [Except.isOk, Except.toBool]

lemma bind_eq_ok {γ δ : Type} (x : Except Error γ) (f : γ → Except Error δ) (v : δ) :
    x.bind f = .ok v ↔ ∃ u, x = .ok u ∧ f u = .ok v := by
  cases x <;> simp [Except.bind]

section Agreement
variable [NeZero k]

lemma agree_uniform {γ : Type} (peer : Error) (x : Fin k → Except Error γ) :
    Uniform (agree peer x) := fun r s => by
  rcases asymmetricPreflight_all_ok_or_all_err (agree_contract peer x) with h | h <;> rw [h r, h s]

lemma agree_ok {γ : Type} {peer : Error} {x : Fin k → Except Error γ} {r : Fin k} {v : γ}
    (h : agree peer x r = .ok v) : x r = .ok v ∧ ∀ s, ∃ u, x s = .ok u := by
  unfold agree at h
  split_ifs at h with all
  · exact ⟨h, fun s => (isOk_iff _).mp ((collectiveValid_iff _ _).mp all s (mem_univ s))⟩
  · split at h <;> cases h

omit [NeZero k] in
lemma bind_uniform {γ δ : Type} {x : Fin k → Except Error γ} {y : Fin k → Except Error δ}
    (first : Uniform x) (second : (∀ s, (x s).isOk = true) → Uniform y) :
    Uniform fun r => (x r).bind fun _ => y r := by
  intro r s
  by_cases h : (x r).isOk = true
  · have all (t : Fin k) : (x t).isOk = true := (first t r).trans h
    obtain ⟨u, hu⟩ := (isOk_iff _).mp (all r)
    obtain ⟨v, hv⟩ := (isOk_iff _).mp (all s)
    simp only [hu, hv, Except.bind]
    exact second all r s
  · have none (t : Fin k) : ((x t).bind fun _ => y t).isOk = false := by
      have : ¬ (x t).isOk = true := fun ht => h ((first r t).trans ht)
      cases hx : x t with
      | error => rfl
      | ok => rw [hx] at this; exact absurd rfl this
    rw [none r, none s]

/-- `collective_descriptor` ends alike on all ranks, and success means equal words. -/
lemma collectiveDescriptor_uniform (ready : Fin k → Bool) (payload : Fin k → List ℕ)
    (lengths : (∀ s, ready s = true) → ∀ s r, (payload s).length = (payload r).length) :
    Uniform (collectiveDescriptor ready payload) ∧
      ∀ r, (collectiveDescriptor ready payload r).isOk = true → ∀ s, payload s = payload 0 := by
  constructor
  · intro r s; simp only [collectiveDescriptor_spec _ _ lengths]
  · intro r h
    rw [collectiveDescriptor_spec _ _ lengths] at h
    split_ifs at h with h1 h2
    · exact h2
    · cases h
    · cases h

lemma agreeDescriptor_uniform (header : Fin k → Fin 5 → ℕ) (bound : ∀ r i, header r i < 2 ^ 64)
    (ready : Fin k → Bool) (payload : Fin k → List ℕ)
    (lengths : (∀ s r, header s = header r) → (∀ s, ready s = true) →
      ∀ s r, (payload s).length = (payload r).length) :
    Uniform (agreeDescriptor header ready payload) ∧
      ∀ r, (agreeDescriptor header ready payload r).isOk = true → ∀ s, payload s = payload 0 := by
  by_cases same : headersEqual header
  · have eq := (headersEqual_iff header bound).mp same
    have := collectiveDescriptor_uniform ready payload
      (lengths fun s r => eq.mp rfl s (mem_univ s) r (mem_univ r))
    simpa only [Uniform, agreeDescriptor, ite_eq_right (not_not.mpr same)] using this
  · constructor
    · intro r s; simp only [agreeDescriptor, ite_eq_left same]
    · intro r h; simp only [agreeDescriptor, ite_eq_left same] at h; cases h

end Agreement

/-- What a preparation gives to the fold. -/
structure Prepared (prepare : Fin k → Except Error Unit) (ranks : Fin k → Rank α β) : Prop where
  uniform : Uniform prepare
  neutral : ∀ r, prepare r = .ok () → ∀ s t, (ranks s).neutral = (ranks t).neutral
  shape : ∀ r, prepare r = .ok () → ∀ s, (ranks s).shape?.isSome

lemma neutral_of_payload {bits : β → List ℕ} (faithful : Function.Injective bits)
    (width : ∀ a b, (bits a).length = (bits b).length) {c d : Rank α β}
    (h : halves (c.words bits) = halves (d.words bits)) : c.neutral = d.neutral :=
  faithful (List.append_inj' (halves_injective h) (width _ _)).2

lemma fixedShape_some (c : Rank α β) (s : List ℕ) (h : fixedShape c.extents = .ok (some s)) :
    c.shape?.isSome := by
  unfold Rank.shape?
  unfold fixedShape at h
  split at h
  · rename_i a b he; rw [he]; simp [Except.ok.inj h]
  · rename_i a b d he
    split at h
    · cases h
    · rename_i t ht
      rw [he]; simp [ht, Except.ok.inj h]
  · cases h

section Sound
variable [NeZero k] {bits : β → List ℕ} (faithful : Function.Injective bits)
  (width : ∀ a b, (bits a).length = (bits b).length) (ranks : Fin k → Rank α β) (m : Resources k)
  (bounded : ∀ s, (ranks s).Bounded)
include faithful width bounded

theorem prepareFixed_sound (common : Bool) : Prepared (prepareFixed bits ranks m common) ranks := by
  have small (s : Fin k) : ((ranks s).expected bits m.usizeMax).getD (2 ^ 64 - 1) < 2 ^ 64 := by
    have := m.usize_lt
    unfold Rank.expected; split_ifs <;> simp; omega
  obtain ⟨first, same⟩ := agreeDescriptor_uniform
    (fun s => ![4, (ranks s).operation, (ranks s).dims.1, (ranks s).dims.2,
      ((ranks s).expected bits m.usizeMax).getD (2 ^ 64 - 1)])
    (fun s i => by
      obtain ⟨h1, h2, h3, -⟩ := bounded s
      fin_cases i <;> [norm_num; exact h1; exact h2; exact h3; exact small s])
    (fun s => descriptorReady ((ranks s).expected bits m.usizeMax) (halves ((ranks s).words bits))
      ((m.descriptor s).isNone && m.buffers s))
    (fun s => halves ((ranks s).words bits))
    fun header ready s r => ready_length (ready s) (ready r) (congrFun (header s r) 4)
  refine ⟨?_, fun r ok => ?_, fun r ok s => ?_⟩
  · unfold prepareFixed
    exact bind_uniform first fun _ => bind_uniform (agree_uniform _ _) fun _ =>
      bind_uniform (agree_uniform _ _) fun _ => bind_uniform (agree_uniform _ _) fun _ =>
      bind_uniform (agree_uniform _ _) fun _ => agree_uniform _ _
  · obtain ⟨_, h, -⟩ := (bind_eq_ok _ _ _).mp ok
    have eq := same r ((isOk_iff _).mpr ⟨_, h⟩)
    exact fun s t => neutral_of_payload faithful width ((eq s).trans (eq t).symm)
  · obtain ⟨_, -, ok⟩ := (bind_eq_ok _ _ _).mp ok
    obtain ⟨_, -, ok⟩ := (bind_eq_ok _ _ _).mp ok
    obtain ⟨_, h, -⟩ := (bind_eq_ok _ _ _).mp ok
    obtain ⟨_, hs⟩ := (agree_ok h).2 s
    split at hs
    · rename_i shape _ found; exact fixedShape_some _ _ found
    · cases hs

theorem prepareMany_sound : Prepared (prepareMany bits ranks m) ranks := by
  have headers := headersEqual_iff (fun s => ![4, (ranks s).operation, (ranks s).dims.1,
      (ranks s).dims.2, (ranks s).inputs.length]) fun s i => by
    obtain ⟨h1, h2, h3, h4⟩ := bounded s
    fin_cases i <;> [norm_num; exact h1; exact h2; exact h3; exact h4]
  by_cases header : headersEqual (fun s => ![4, (ranks s).operation, (ranks s).dims.1,
      (ranks s).dims.2, (ranks s).inputs.length])
  swap
  · have bad (r) : prepareMany bits ranks m r = .error .descriptorMismatch := by
      unfold prepareMany; exact ite_eq_left header
    exact ⟨fun r s => by rw [bad, bad], fun r h => (by rw [bad] at h; cases h),
      fun r h => (by rw [bad] at h; cases h)⟩
  by_cases lens : univ.inf' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0) =
      univ.sup' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0)
  swap
  · have eq (r) : prepareMany bits ranks m r =
        (agree .preconditionFailed (manyLocal bits ranks m) r).bind fun _ =>
          .error .descriptorMismatch := by
      unfold prepareMany; rw [ite_eq_right (not_not.mpr header)]; simp only [ite_eq_left lens]
    have bad (r) : prepareMany bits ranks m r ≠ .ok () := fun h => by
      rw [eq] at h; obtain ⟨_, -, h⟩ := (bind_eq_ok _ _ _).mp h; cases h
    exact ⟨fun r s => by
      rw [eq, eq]
      exact bind_uniform (y := fun _ => (.error .descriptorMismatch : Except Error Unit))
        (agree_uniform _ _) (fun _ _ _ => rfl) r s,
      fun r h => absurd h (bad r), fun r h => absurd h (bad r)⟩
  have eq (r) : prepareMany bits ranks m r =
      (agree .preconditionFailed (manyLocal bits ranks m) r).bind fun _ =>
      (collectiveDescriptor
        (fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
          (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s))
        (fun s => halves ((ranks s).words bits)) r).bind fun _ =>
      (agree .preconditionFailed (fun s => if (ranks s).aligned then Except.ok ()
        else .error .preconditionFailed) r).bind fun _ => reservePartials m r := by
    unfold prepareMany; rw [ite_eq_right (not_not.mpr header)]
    simp only [ite_eq_right (not_not.mpr lens)]
  obtain ⟨second, same⟩ := collectiveDescriptor_uniform
    (fun s => descriptorReady ((ranks s).expected bits m.usizeMax) (halves ((ranks s).words bits))
      ((m.descriptor s).isNone && m.buffers s))
    (fun s => halves ((ranks s).words bits)) fun ready s r => by
      have h := (inf'_eq_sup'_iff univ_nonempty _).mp lens s (mem_univ s) r (mem_univ r)
      have hs := ready s
      have hr := ready r
      refine ready_length hs hr ?_
      unfold descriptorReady at hs hr
      cases es : (ranks s).expected bits m.usizeMax <;>
        cases er : (ranks r).expected bits m.usizeMax <;> simp_all
  refine ⟨fun r s => ?_, fun r ok => ?_, fun r ok s => ?_⟩
  · rw [eq, eq]
    exact bind_uniform (agree_uniform _ _) (fun _ => bind_uniform second fun _ =>
      bind_uniform (agree_uniform _ _) fun _ => agree_uniform _ _) r s
  · rw [eq] at ok
    obtain ⟨_, -, ok⟩ := (bind_eq_ok _ _ _).mp ok
    obtain ⟨_, h, -⟩ := (bind_eq_ok _ _ _).mp ok
    have eq := same r ((isOk_iff _).mpr ⟨_, h⟩)
    exact fun s t => neutral_of_payload faithful width ((eq s).trans (eq t).symm)
  · rw [eq] at ok
    obtain ⟨_, h, -⟩ := (bind_eq_ok _ _ _).mp ok
    obtain ⟨_, hs⟩ := (agree_ok h).2 s
    by_contra bad
    have none : (ranks s).shape? = Option.none := Option.not_isSome_iff_eq_none.mp bad
    unfold manyLocal unlessFault at hs
    simp only [none] at hs
    repeat' split at hs
    all_goals cases hs

end Sound

/-! ## The contract -/

/-- **`AsymmetricMapReduceContract`** for every preparation that ends alike on all ranks and fixes
the neutral value and the shape. Empty ranks contribute the neutral value. -/
theorem mapReduce_contract [NeZero k] {prepare : Fin k → Except Error Unit}
    {ranks : Fin k → Rank α β} (prepared : Prepared prepare ranks) (f : List α → β)
    (op : β → β → β) :
    AsymmetricMapReduceContract f op (ranks 0).neutral (List.ofFn fun s => specVisits (ranks s))
      (fun r => prepare (r.cast List.length_ofFn))
      (fun r => mapReduce prepare ranks f op (r.cast List.length_ofFn)) := by
  refine ⟨fun r s => prepared.uniform _ _, fun r => ?_⟩
  dsimp only
  generalize r.cast List.length_ofFn = r
  unfold mapReduce
  cases ok : prepare r with
  | error => rfl
  | ok u =>
    refine congrArg Except.ok ?_
    unfold foldShards foldMonoid
    dsimp only
    rw [prepared.neutral r ok r 0]
    simp only [List.map_ofFn]
    congr 2
    funext s
    simp only [Function.comp_apply]
    rw [List.foldl_map, visits_eq _ (prepared.shape r ok s), prepared.neutral r ok s 0]

/-- The uniform contract, when all ranks leave the preparation with the same result. -/
theorem mapReduce_contract_uniform [NeZero k] {prepare : Fin k → Except Error Unit}
    {ranks : Fin k → Rank α β} (prepared : Prepared prepare ranks) (f : List α → β)
    (op : β → β → β) (preflight : Except Error Unit) (uniform : ∀ r, prepare r = preflight) :
    MapReduceContract preflight f op (ranks 0).neutral
      (List.ofFn fun s => specVisits (ranks s))
      (fun r => mapReduce prepare ranks f op (r.cast List.length_ofFn)) := by
  intro r
  refine ((mapReduce_contract prepared f op).2 r).trans ?_
  dsimp only
  rw [uniform]

end PencilSpec.Algorithm.Array.MapReduce
