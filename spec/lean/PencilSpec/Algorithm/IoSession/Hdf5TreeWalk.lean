import PencilSpec.Spec.IoSession
import PencilSpec.Algorithm.IoFormat

/-! A finite unfolding of the links seen by a depth-first walk. Back links
refer to earlier identities; no recursive expansion of an alias is required.
Each rank compares its own object identities, never native file numbers across ranks. -/
namespace PencilSpec.Algorithm.IoSession.Hdf5TreeWalk

open PencilSpec.Spec.IoSession PencilSpec.Spec.IoPersistence
open IoFormat (scalarStatusImpl isPermutationImpl)

variable {n : ℕ} [NeZero n] {α β : Type}

inductive Result (α : Type) where
  | ok (value : α) | err | aborted
  deriving DecidableEq

def Result.bind (x : Result α) (f : α → Result β) : Result β :=
  match x with | .ok a => f a | .err => .err | .aborted => .aborted

def Result.close (x : Result α) (failed : Bool) := if failed then Result.aborted else x

inductive Handle where
  | opened | failed | wrapperAbort
  deriving DecidableEq

def acquire (handles : Fin n → Handle) : Result Unit :=
  if ∀ r, handles r = .opened then .ok ()
  else if ∀ r, handles r = .failed then .err else .aborted

def validPathImpl (p : Path) : Bool :=
  !p.isEmpty && decide (p.length ≤ 32 ∧ (String.intercalate "/" p).utf8ByteSize ≤ 4096) &&
    p.all (fun c => decide (c ≠ "" ∧ c.utf8ByteSize ≤ 255 ∧ '\x00' ∉ c.toList ∧
      c ≠ "." ∧ c ≠ ".." ∧ '/' ∉ c.toList))

theorem validPathImpl_iff (p : Path) : validPathImpl p = true ↔ ValidPath PublicHdf5PathLimits p := by
  simp [validPathImpl, ValidPath, ValidKey, PublicHdf5PathLimits, and_assoc]

structure Metadata where
  version : ℕ
  committed : Bool
  typ : ℕ
  width : ℕ
  global : List ℕ
  extra : List ℕ
  extraAttribute : Bool
  grid : List ℕ
  permutation : List ℕ
  nativeShape : List ℕ
  typeMatches : Bool
  value : ℕ
  deriving DecidableEq

def Metadata.record (m : Metadata) : Rec :=
  ⟨m.value, m.global.length, m.extra.length, (m.grid.length + m.permutation.length) * 8⟩

def ValidLeafMetadata (m : Metadata) : Prop :=
  m.version = 4 ∧ m.committed = true ∧ scalarStatusImpl .parallelHdf5 m.typ m.width = .supported ∧
  m.global ≠ [] ∧ m.global.length + m.extra.length ≤ 1024 ∧
  m.extraAttribute = !m.extra.isEmpty ∧ m.global.prod < 2^64 ∧
  (m.global ++ m.extra).prod * m.width < 2^64 ∧
  m.grid ≠ [] ∧ m.grid.length ≤ m.global.length ∧ 0 ∉ m.grid ∧ m.grid.prod < 2^64 ∧
  isPermutationImpl m.global.length m.permutation = true ∧
  m.nativeShape = (m.global ++ m.extra).reverse ∧ m.typeMatches = true

instance (m : Metadata) : Decidable (ValidLeafMetadata m) := by unfold ValidLeafMetadata; infer_instance

/-- Faults are observations of the calls actually reached. Attribute resources
are closed on both normal and error paths. Compound cleanup is internal to
`type_matches`, not an ordinary type mismatch. -/
structure Leaf where
  metadata : Metadata
  attributesOk : Bool := true
  attrCloseFailed : Bool := false
  typeCloseFailed : Bool := false
  spaceCloseFailed : Bool := false
  freeMemoryFailed : Bool := false
  compoundCloseFailed : Bool := false
  deriving DecidableEq

def readLeafMetadata (l : Leaf) : Result Rec :=
  if l.attrCloseFailed || l.typeCloseFailed || l.spaceCloseFailed ||
      l.freeMemoryFailed || l.compoundCloseFailed then .aborted
  else if l.attributesOk ∧ ValidLeafMetadata l.metadata then .ok l.metadata.record else .err

inductive Kind where
  | group | dataset (leaf : Leaf) | other
  deriving DecidableEq

/-- The name, link class, object kind and child count are the common values
after agreement. A disagreement fails before a collective child open. -/
structure Visit (n : ℕ) where
  path : Path
  ids : Fin n → ObjId
  kind : Kind
  hard : Bool := true
  agreed : Bool := true
  opened : Fin n → Handle := fun _ => .opened
  childCount : ℕ := 0
  closeFailed : Bool := false

inductive Tree (n : ℕ) where
  | node (visit : Visit n) (children : List (Tree n))

inductive Event (n : ℕ) where
  | enter (link : Visit n)
  | leave

mutual
  def dfs : Tree n → List (Event n)
    | .node v children => .enter { v with childCount := children.length } ::
        (forest children ++ [.leave])
  def forest : List (Tree n) → List (Event n)
    | [] => []
    | t :: ts => dfs t ++ forest ts
end

structure Cursor (n : ℕ) where
  seen : Fin n → List ObjId
  used : ℕ
  entries : Entries Path
  stack : List (Path × Bool)

def initial (root : Fin n → ObjId) : Cursor n := ⟨fun r => [root r], 0, [], []⟩

def missingFresh (s : Cursor n) (v : Visit n) : Prop := ∃ r, v.ids r ∈ s.seen r

instance (s : Cursor n) (v : Visit n) : Decidable (missingFresh s v) := by
  unfold missingFresh; infer_instance

def parentPath (s : Cursor n) := (s.stack.head?.map Prod.fst).getD []

def enter (lim : TreeLimits) (s : Cursor n) (v : Visit n) : Result (Cursor n) :=
  let paths := s.used + (String.intercalate "/" v.path).utf8ByteSize
  let seen := fun r => v.ids r :: s.seen r
  let next := { s with seen, used := paths, stack := (v.path, v.closeFailed) :: s.stack }
  if !v.agreed || !v.hard || !validPathImpl v.path || v.path.dropLast != parentPath s then .err
  else if paths > lim.bytes ∨ missingFresh s v ∨ lim.objects ≤ (s.seen 0).length then .err
  else match v.kind with
    | .other => .err
    | .group => (acquire v.opened).bind fun _ =>
        if v.childCount ≤ lim.objects - (seen 0).length then .ok next
        else Result.close .err v.closeFailed
    | .dataset leaf => (acquire v.opened).bind fun _ =>
        match readLeafMetadata leaf with
        | .aborted => .aborted
        | .err => Result.close .err v.closeFailed
        | .ok info =>
          let cost := paths + (info.spatialRank + info.extraRank) * 8 + info.provenanceBytes
          if cost ≤ lim.bytes ∧ v.childCount = 0 then
            .ok { next with used := cost, entries := s.entries ++ [(v.path, info.metadata)] }
          else Result.close .err v.closeFailed

def tick (lim : TreeLimits) (s : Cursor n) : Event n → Result (Cursor n)
  | .enter v => enter lim s v
  | .leave => match s.stack with
    | [] => .err
    | (_, failed) :: rest => Result.close (.ok { s with stack := rest }) failed

def unwind (s : Cursor n) : Result (Cursor n) :=
  Result.close .err (s.stack.any Prod.snd)

def walkDfs (lim : TreeLimits) : Cursor n → List (Event n) → Result (Cursor n)
  | s, [] => .ok s
  | s, e :: es => match tick lim s e with
    | .ok t => walkDfs lim t es
    | .err => unwind s
    | .aborted => .aborted

structure Input (n : ℕ) where
  root : Fin n → ObjId
  links : List (Tree n)
  rootCloseFailed : Bool := false
  rootOpened : Fin n → Handle := fun _ => .opened
  countsAgree : Bool := true

def inspectTree (lim : TreeLimits) (tree : Input n) : Result (Entries Path) :=
  (acquire tree.rootOpened).bind fun _ => Result.close
    (if tree.countsAgree ∧ 1 + tree.links.length ≤ lim.objects then
      (walkDfs lim (initial tree.root) (forest tree.links)).bind fun s => .ok s.entries
     else .err) tree.rootCloseFailed

/-- A successful traversal reaches every event. At the first failing event
normal rejection may turn into fail-stop during cleanup of the ancestor stack. -/
inductive Reaches (lim : TreeLimits) : Cursor n → List (Event n) → Cursor n → Prop where
  | start {s} : Reaches lim s [] s
  | step {s t u e es} (ok : tick lim s e = .ok t) (rest : Reaches lim t es u) :
      Reaches lim s (e :: es) u

theorem walkDfs_terminates (lim : TreeLimits) (s : Cursor n) (es : List (Event n)) :
    (∃ t, Reaches lim s es t ∧ walkDfs lim s es = .ok t) ∨
    ∃ front e rest t, es = front ++ e :: rest ∧ front.length < es.length ∧
      Reaches lim s front t ∧ ((tick lim t e = .err ∧ walkDfs lim s es = unwind t) ∨
        (tick lim t e = .aborted ∧ walkDfs lim s es = .aborted)) := by
  induction es generalizing s with
  | nil => exact .inl ⟨s, .start, rfl⟩
  | cons e es ih =>
    rw [walkDfs]
    cases h : tick lim s e with
    | aborted => exact .inr ⟨[], e, es, s, rfl, by simp, .start, .inr ⟨h, rfl⟩⟩
    | err => exact .inr ⟨[], e, es, s, rfl, by simp, .start, .inl ⟨h, rfl⟩⟩
    | ok t =>
      rcases ih t with ⟨u, path, eq⟩ | ⟨front, x, rest, u, eq, le, reach, exit⟩
      · exact .inl ⟨u, .step h path, eq⟩
      · exact .inr ⟨e :: front, x, rest, u, by rw [eq]; rfl, Nat.succ_lt_succ le, .step h reach, exit⟩

theorem walkDfs_append {lim : TreeLimits} {s t : Cursor n} {es}
    (reach : Reaches lim s es t) (rest : List (Event n)) :
    walkDfs lim s (es ++ rest) = walkDfs lim t rest := by
  induction reach with
  | start => rfl
  | step ok _ ih => rw [List.cons_append, walkDfs, ok]; exact ih

section Walk
variable {lim : TreeLimits} {s t : Cursor n} {front : List (Event n)} {v : Visit n}

private theorem no_success (reach : Reaches lim s front t) (rest : List (Event n))
    (bad : ∀ u, enter lim t v ≠ .ok u) (u : Cursor n) :
    walkDfs lim s (front ++ .enter v :: rest) ≠ .ok u := by
  rw [walkDfs_append reach, walkDfs, tick]
  cases eq : enter lim t v with
  | ok a => exact (bad a eq).elim
  | err => simp only [unwind, Result.close]; split_ifs <;> simp
  | aborted => simp

/-- A returning rejection unwinds the open ancestors. It stays an ordinary
error unless closing one of them fails. -/
theorem walkDfs_error_unwinds (reach : Reaches lim s front t) (rest : List (Event n)) {e : Event n}
    (bad : tick lim t e = .err) :
    walkDfs lim s (front ++ e :: rest) = if t.stack.any Prod.snd then .aborted else .err := by
  rw [walkDfs_append reach, walkDfs, bad, unwind, Result.close]

theorem walkDfs_fail_stop (reach : Reaches lim s front t) (rest : List (Event n)) {e : Event n}
    (stop : tick lim t e = .aborted) : walkDfs lim s (front ++ e :: rest) = .aborted := by
  rw [walkDfs_append reach, walkDfs, stop]

/-- The link passes every check before the leaf is opened. -/
def Admitted (lim : TreeLimits) (t : Cursor n) (v : Visit n) : Prop :=
  v.agreed = true ∧ v.hard = true ∧ validPathImpl v.path = true ∧ v.path.dropLast = parentPath t ∧
  t.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes ∧ ¬ missingFresh t v ∧
  (t.seen 0).length < lim.objects

/-- A failed attribute, type or compound cleanup in an admitted leaf is
fail-stop, never a returning error. -/
theorem walkDfs_leaf_cleanup_fail_stop (reach : Reaches lim s front t) (rest : List (Event n))
    {l : Leaf} (kind : v.kind = .dataset l) (ok : Admitted lim t v)
    (opened : acquire v.opened = .ok ())
    (cleanup : l.attrCloseFailed || l.typeCloseFailed || l.spaceCloseFailed ||
      l.freeMemoryFailed || l.compoundCloseFailed) :
    walkDfs lim s (front ++ .enter v :: rest) = .aborted := by
  obtain ⟨agreed, hard, path, parent, bytes, fresh, room⟩ := ok
  apply walkDfs_fail_stop reach
  simp [tick, enter, agreed, hard, path, parent, bytes, fresh, room, kind, opened, Result.bind,
    readLeafMetadata, cleanup]

private theorem bind_ok {α : Type} {r : Result Unit} {k : Unit → Result α} {a : α}
    (h : r.bind k = .ok a) : k () = .ok a := by
  cases r <;> first | contradiction | exact h

private theorem close_err_ne_ok {α : Type} {b : Bool} {a : α} : Result.close .err b ≠ .ok a := by
  cases b <;> rintro ⟨⟩

private theorem enter_guards {a : Cursor n} (eq : enter lim t v = .ok a) :
    (!v.agreed || !v.hard || !validPathImpl v.path || v.path.dropLast != parentPath t) = false ∧
    ¬(t.used + (String.intercalate "/" v.path).utf8ByteSize > lim.bytes ∨
      missingFresh t v ∨ lim.objects ≤ (t.seen 0).length) := by
  unfold enter at eq; dsimp only at eq
  split at eq; · contradiction
  split at eq; · contradiction
  rename_i h1 h2; exact ⟨Bool.eq_false_iff.mpr h1, h2⟩

theorem walkDfs_rejects_alias_or_cycle (reach : Reaches lim s front t) (rest : List (Event n))
    (repeatId : missingFresh t v) (u : Cursor n) :
    walkDfs lim s (front ++ .enter v :: rest) ≠ .ok u := by
  apply no_success reach; exact fun _ eq => (enter_guards eq).2 (.inr (.inl repeatId))

theorem walkDfs_rejects_nonhard_or_incomplete (reach : Reaches lim s front t)
    (rest : List (Event n)) (bad : v.hard = false ∨ v.kind = .other ∨
      ∃ l, v.kind = .dataset l ∧ l.metadata.committed = false) (u : Cursor n) :
    walkDfs lim s (front ++ .enter v :: rest) ≠ .ok u := by
  apply no_success reach; intro _ eq
  have ⟨hv, h2⟩ := enter_guards eq
  simp only [enter, hv, Bool.false_eq_true, h2, ↓reduceIte] at eq
  rcases bad with h | h | ⟨l, h, inc⟩
  · simp [h] at hv
  · rw [h] at eq; contradiction
  · rw [h] at eq; dsimp only at eq; have eq := bind_ok eq
    have inv : ¬ ValidLeafMetadata l.metadata := fun ok => Bool.noConfusion (inc.symm.trans ok.2.1)
    simp only [readLeafMetadata, inv, and_false, ↓reduceIte] at eq
    split_ifs at eq; exact close_err_ne_ok eq

theorem walkDfs_rejects_limits (reach : Reaches lim s front t) (rest : List (Event n))
    (bad : lim.objects ≤ (t.seen 0).length ∨
      lim.bytes < t.used + (String.intercalate "/" v.path).utf8ByteSize) (u : Cursor n) :
    walkDfs lim s (front ++ .enter v :: rest) ≠ .ok u := by
  apply no_success reach; exact fun _ eq => (enter_guards eq).2 (by tauto)

/-- Declarative traversal certificate: the edge and leaf checks apply to the
current ancestor path, seen sets and cumulative byte count, not to the result
of running `tick`. All native operations in this certificate succeed. -/
inductive ValidWalk (lim : TreeLimits) : Cursor n → List (Event n) → Cursor n → Prop where
  | done {s : Cursor n} : ValidWalk lim s [] s
  | leave {s : Cursor n} {p stack es u} (top : s.stack = (p, false) :: stack)
      (rest : ValidWalk lim {s with stack} es u) : ValidWalk lim s (.leave :: es) u
  | visit {s : Cursor n} {v : Visit n} {es u additions bytes}
      (path : ValidPath PublicHdf5PathLimits v.path) (parent : v.path.dropLast = parentPath s)
      (link : v.hard = true) (agreed : v.agreed = true) (fresh : ¬ missingFresh s v)
      (space : (s.seen 0).length < lim.objects) (handles : ∀ r, v.opened r = .opened)
      (clean : v.closeFailed = false)
      (kind : (v.kind = .group ∧ v.childCount + ((s.seen 0).length + 1) ≤ lim.objects ∧
          additions = [] ∧ bytes = 0) ∨
        ∃ l, v.kind = .dataset l ∧ v.childCount = 0 ∧ ValidLeafMetadata l.metadata ∧
          l.attributesOk = true ∧ l.attrCloseFailed = false ∧ l.typeCloseFailed = false ∧
          l.spaceCloseFailed = false ∧ l.freeMemoryFailed = false ∧ l.compoundCloseFailed = false ∧
          additions = [(v.path, l.metadata.record.metadata)] ∧
          bytes = (l.metadata.record.spatialRank + l.metadata.record.extraRank) * 8 +
            l.metadata.record.provenanceBytes)
      (budget : s.used + (String.intercalate "/" v.path).utf8ByteSize + bytes ≤ lim.bytes)
      (rest : ValidWalk lim ⟨fun r => v.ids r :: s.seen r,
        s.used + (String.intercalate "/" v.path).utf8ByteSize + bytes,
        s.entries ++ additions, (v.path, false) :: s.stack⟩ es u) :
      ValidWalk lim s (.enter v :: es) u

theorem walkDfs_complete_on_valid_tree (valid : ValidWalk lim s front t) :
    walkDfs lim s front = .ok t := by
  induction valid with
  | done => rfl
  | leave top _ ih => simp [walkDfs, tick, top, Result.close, ih]
  | @visit s v es u additions bytes path parent link agreed fresh space handles clean kind budget _ ih =>
    have pathOk := (validPathImpl_iff _).mpr path
    have fits : ¬ s.used + (String.intercalate "/" v.path).utf8ByteSize > lim.bytes := by omega
    have opened : acquire v.opened = .ok () := ite_eq_left handles
    rw [walkDfs, tick]
    simp only [enter, parent, pathOk, agreed, link, clean, bne_self_eq_false, Bool.not_true,
      Bool.false_or, Bool.false_eq_true, fits, fresh, not_le.mpr space, or_self, ↓reduceIte]
    rcases kind with ⟨group, room, rfl, rfl⟩ | ⟨l, leaf, empty, metaOk, attr, h1, h2, h3, h4, h5, rfl, rfl⟩
    · have enough : v.childCount ≤ lim.objects - (s.seen 0).length.succ := by omega
      simpa [group, opened, Result.bind, enough] using ih
    · rw [← add_assoc] at budget
      simp only [leaf, opened, Result.bind, readLeafMetadata, attr, h1, h2, h3, h4, h5,
        metaOk, Bool.false_or, Bool.false_eq_true, true_and, ↓reduceIte, empty, budget]
      simpa only [add_assoc] using ih

theorem walkDfs_rejects_child_overflow (reach : Reaches lim s front t) (rest : List (Event n))
    (group : v.kind = .group) (bad : lim.objects < (t.seen 0).length + 1 + v.childCount)
    (u : Cursor n) : walkDfs lim s (front ++ .enter v :: rest) ≠ .ok u := by
  apply no_success reach; intro _ eq
  have ⟨hv, h2⟩ := enter_guards eq
  simp only [enter, hv, Bool.false_eq_true, h2, ↓reduceIte, group, List.length_cons] at eq
  have eq := bind_ok eq
  rw [ite_eq_right (by omega)] at eq; exact close_err_ne_ok eq

theorem walkDfs_rejects_leaf_budget (reach : Reaches lim s front t) (rest : List (Event n))
    {l : Leaf} (kind : v.kind = .dataset l)
    (bad : lim.bytes < t.used + (String.intercalate "/" v.path).utf8ByteSize +
      (l.metadata.record.spatialRank + l.metadata.record.extraRank) * 8 + l.metadata.record.provenanceBytes)
    (u : Cursor n) : walkDfs lim s (front ++ .enter v :: rest) ≠ .ok u := by
  apply no_success reach; intro _ eq
  have ⟨hv, h2⟩ := enter_guards eq
  simp only [enter, hv, Bool.false_eq_true, h2, ↓reduceIte, kind] at eq
  have eq := bind_ok eq; unfold readLeafMetadata at eq
  split_ifs at eq <;> simp only [not_le.mpr bad, false_and, ↓reduceIte] at eq <;>
    exact close_err_ne_ok eq

end Walk

/-! ## Projection of a successful native traversal -/

def linkOf (v : Visit n) : Link :=
  ⟨v.path, match v.kind with
    | .group => .group (v.ids 0)
    | .other => .unknown (v.ids 0)
    | .dataset leaf => if leaf.metadata.committed then
        .committedDataset (v.ids 0) leaf.metadata.record else .incompleteDatasetLeaf (v.ids 0)⟩

def eventLinks (e : Event n) : List Link :=
  match e with | .enter v => [linkOf v] | .leave => []

def project (tree : Input n) : Hdf5Store :=
  ⟨tree.root 0, (forest tree.links).flatMap eventLinks⟩

def datasets (l : Link) : Option (Path × ℕ × ℕ × ℕ) :=
  match l.target with | .committedDataset _ r => some (l.path, r.metadata) | _ => none

/-- Native enumeration supplies each path once with its actual parent group.
Aliases are allowed here: this does not assume unique object identities. -/
def Directory (s : Hdf5Store) : Prop :=
  (s.links.map Link.path).Nodup ∧ ∀ l ∈ s.links, HasParent s l.path

def Accepted (l : Link) : Prop := ValidPath PublicHdf5PathLimits l.path ∧
  ∀ id, l.target ≠ .incompleteDatasetLeaf id ∧ l.target ≠ .unknown id

structure Summary (lim : TreeLimits) (s t : Cursor n) (links : List Link) : Prop where
  seen : t.seen 0 = (links.map (fun l => l.target.id)).reverse ++ s.seen 0
  unique : (s.seen 0).Nodup → (t.seen 0).Nodup
  objects : (s.seen 0).length ≤ lim.objects → (t.seen 0).length ≤ lim.objects
  used : t.used = s.used + (links.map Link.cost).sum
  budget : s.used ≤ lim.bytes → t.used ≤ lim.bytes
  catalog : t.entries = s.entries ++ links.filterMap datasets
  accepted : ∀ l ∈ links, Accepted l

private theorem summary_empty {lim : TreeLimits} {s t : Cursor n} (seen : t.seen = s.seen)
    (used : t.used = s.used) (entries : t.entries = s.entries) : Summary lim s t [] := by
  constructor <;> simp [seen, used, entries]

private theorem enter_summary {lim : TreeLimits} {s t : Cursor n} {v : Visit n}
    (ok : enter lim s v = .ok t) : Summary lim s t [linkOf v] := by
  unfold enter at ok; dsimp only at ok
  split at ok; · contradiction
  rename_i valid
  have path : ValidPath PublicHdf5PathLimits v.path := (validPathImpl_iff _).mp (by
    by_contra bad; simp [bad] at valid)
  split at ok; · contradiction
  rename_i bounds
  have fresh : v.ids 0 ∉ s.seen 0 := fun h => bounds (.inr (.inl ⟨0, h⟩))
  have space : (s.seen 0).length + 1 ≤ lim.objects := Nat.lt_of_not_ge fun h => bounds (.inr (.inr h))
  have paths : s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes := by omega
  cases kind : v.kind <;> rw [kind] at ok
  case other => contradiction
  case group =>
    cases h : acquire v.opened <;> simp only [h, Result.bind] at ok <;> try contradiction
    split at ok
    · cases ok
      constructor <;> simp [linkOf, kind, Node.id, Link.cost, fresh, space, paths, datasets, Accepted, path]
    · unfold Result.close at ok; split_ifs at ok
  case dataset l =>
    cases h : acquire v.opened <;> simp only [h, Result.bind] at ok <;> try contradiction
    cases read : readLeafMetadata l <;> rw [read] at ok
    case aborted => contradiction
    case err => simp only [Result.close] at ok; split_ifs at ok
    case ok r =>
      unfold readLeafMetadata at read
      split_ifs at read
      rename_i clean leaf
      cases read
      have committed := leaf.2.2.1
      simp only at ok
      split at ok
      · rename_i fits
        cases ok
        constructor <;> simp [linkOf, kind, committed, Node.id, Link.cost, fresh, space,
          datasets, Accepted, path] <;> (try intro _) <;> omega
      · unfold Result.close at ok; split_ifs at ok

private theorem summary_trans {lim : TreeLimits} {s t u : Cursor n} {l r}
    (a : Summary lim s t l) (b : Summary lim t u r) : Summary lim s u (l ++ r) := by
  refine ⟨?_, b.unique ∘ a.unique, b.objects ∘ a.objects, ?_, b.budget ∘ a.budget, ?_, ?_⟩
  · simp [a.seen, b.seen]
  · simp [a.used, b.used, add_assoc]
  · simp [a.catalog, b.catalog]
  · intro x hx; exact (List.mem_append.mp hx).elim (a.accepted x) (b.accepted x)

theorem walk_summary {lim : TreeLimits} {s t : Cursor n} {es}
    (h : Reaches lim s es t) : Summary lim s t (es.flatMap eventLinks) := by
  induction h with
  | start => exact summary_empty rfl rfl rfl
  | @step s t u e es ok _ ih =>
    rw [List.flatMap_cons]
    apply summary_trans _ ih
    cases e with
    | enter v => exact enter_summary ok
    | leave =>
      simp only [tick] at ok
      split at ok; · contradiction
      unfold Result.close at ok
      split at ok; · contradiction
      cases ok; exact summary_empty rfl rfl rfl

theorem inspectTree_refines_spec {tree : Input n} (dir : Directory (project tree)) {ds}
    (ok : inspectTree PublicHdf5TreeLimits tree = .ok ds) :
    InspectTree PublicHdf5PathLimits PublicHdf5TreeLimits (project tree) ∧ Hdf5Catalog (project tree) ds := by
  unfold inspectTree at ok
  cases h : acquire tree.rootOpened <;> simp only [h, Result.bind, Result.close] at ok <;> try contradiction
  split_ifs at ok
  rcases walkDfs_terminates PublicHdf5TreeLimits (initial tree.root) (forest tree.links) with
    ⟨t, reach, eq⟩ | ⟨_, _, _, s, _, _, _, ⟨_, eq⟩ | ⟨_, eq⟩⟩
  · rw [eq] at ok; cases ok
    have sum := walk_summary reach
    have seen : t.seen 0 = (project tree).ids.reverse := by
      simp only [Hdf5Store.ids, project, List.reverse_cons]; exact sum.seen
    have uniq := sum.unique (by simp [initial])
    have bound := sum.objects (by simp [initial, PublicHdf5TreeLimits])
    rw [seen] at uniq bound
    have used := sum.budget (Nat.zero_le _)
    rw [sum.used] at used
    exact ⟨⟨by simpa using uniq, dir.1, by simpa using bound, by simpa [initial, project] using used,
      fun l hl => ⟨(sum.accepted l hl).1, dir.2 l hl, (sum.accepted l hl).2⟩⟩,
      by rw [sum.catalog]; exact List.Perm.refl _⟩
  · rw [eq] at ok
    unfold unwind Result.close at ok; split_ifs at ok
  · rw [eq] at ok; contradiction

end PencilSpec.Algorithm.IoSession.Hdf5TreeWalk
