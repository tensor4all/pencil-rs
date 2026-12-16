import PencilSpec.Spec.Protocol
import PencilSpec.Spec.IoPersistence

/-! Session safety at collectively agreed call boundaries. A store represents
observable persistent content, not a rollback log or a native handle. -/
namespace PencilSpec.Spec.IoSession

open PencilSpec.Spec.IoPersistence

inductive OpenMode where
  | create | read | append
  deriving DecidableEq

inductive SessionPhase (Store : Type) where
  | open_ (mode : OpenMode) (store : Store)
  | poisoned (store : Store)
  | closed (store : Store)
  | aborted

inductive Operation (D : Type) where
  | data (op : D)
  | close | drop | nativeCleanup

inductive Outcome (A : Type) where
  | data (result : A)
  | closePreflightErr | closeOk | closeIdempotent | closeUnrecoverable
  | dropActive | dropClosed | opUnrecoverable

section Lifecycle
variable {S D A : Type}

inductive Active : SessionPhase S → S → Prop where
  | live {m s} : Active (.open_ m s) s
  | poisoned {s} : Active (.poisoned s) s

/-- Data operations start only on open sessions. Close and drop retain their
labels even if the state does not change. Constructor errors precede this system. -/
inductive Step (effect : D → A → OpenMode → S → SessionPhase S → Prop) :
    Operation D → Outcome A → SessionPhase S → SessionPhase S → Prop where
  | data {op out m s t} (h : effect op out m s t) :
      Step effect (.data op) (.data out) (.open_ m s) t
  | opUnrecoverable {m s} : Step effect .nativeCleanup .opUnrecoverable (.open_ m s) .aborted
  | closePreflightErr {p} (live : p ≠ .aborted) : Step effect .close .closePreflightErr p p
  | closeOk {p s} (live : Active p s) : Step effect .close .closeOk p (.closed s)
  | closeIdempotent {s} : Step effect .close .closeIdempotent (.closed s) (.closed s)
  | closeUnrecoverable {p s} (live : Active p s) : Step effect .close .closeUnrecoverable p .aborted
  | dropActive {p s} (live : Active p s) : Step effect .drop .dropActive p .aborted
  | dropClosed {s} : Step effect .drop .dropClosed (.closed s) (.closed s)

variable (init : OpenMode → S → Prop) (effect : D → A → OpenMode → S → SessionPhase S → Prop)

def system : Protocol.System (SessionPhase S) where
  init p := ∃ m s, init m s ∧ p = .open_ m s
  next s t := ∃ op out, Step effect op out s t

theorem aborted_terminal (t) : ¬ (system init effect).next .aborted t := by
  rintro ⟨_, _, step⟩
  cases step with
  | closePreflightErr h => exact h rfl
  | closeOk h | closeUnrecoverable h | dropActive h => cases h

theorem poisoned_never_reopens (m s s') :
    ¬ (system init effect).Allowed (.poisoned s) (.open_ m s') := by
  rintro (⟨_, _, step⟩ | eq)
  · cases step
  · cases eq

theorem poisoned_rejects_data_ops (op out s t) :
    ¬ Step effect (.data op) out (.poisoned s) t := by intro step; cases step

theorem poisoned_only_close_or_drop {op out s t}
    (step : Step effect op out (.poisoned s) t) : op = .close ∨ op = .drop := by
  cases step <;> simp

def ReachesAbort (m : OpenMode) (s : S) (op : Operation D) (out : Outcome A) : Prop :=
  (system init effect).Reachable (.open_ m s) ∧ Step effect op out (.open_ m s) .aborted

theorem abort_routes {m s} (h : init m s) :
    ReachesAbort init effect m s .drop .dropActive ∧
    ReachesAbort init effect m s .close .closeUnrecoverable ∧
    ReachesAbort init effect m s .nativeCleanup .opUnrecoverable ∧
    (system init effect).Reachable .aborted := by
  have start : (system init effect).Reachable (.open_ m s) :=
    (system init effect).initial ⟨m, s, h, rfl⟩
  exact ⟨⟨start, .dropActive .live⟩, ⟨start, .closeUnrecoverable .live⟩, ⟨start, .opUnrecoverable⟩,
    (system init effect).advance start ⟨_, _, .dropActive .live⟩⟩

def contents : SessionPhase S → Option S
  | .open_ _ s | .poisoned s | .closed s => some s
  | .aborted => none

/-- An invariant on all finite paths, including failed writes and close. -/
theorem committed_monotone {R : S → S → Prop} (refl : ∀ s, R s s)
    (trans : ∀ {a b c}, R a b → R b c → R a c)
    (preserve : ∀ {op out m s t s'}, effect op out m s t → contents t = some s' → R s s')
    {p q : SessionPhase S} {a b : S} (path : Relation.ReflTransGen (system init effect).next p q)
    (hp : contents p = some a) (hq : contents q = some b) : R a b := by
  induction path generalizing b with
  | refl => cases Option.some.inj (hp.symm.trans hq); exact refl _
  | @tail u v _ step ih =>
    obtain ⟨op, out, step⟩ := step
    cases step with
    | data h => exact trans (ih rfl) (preserve h hq)
    | closeOk h => cases h <;> exact ih hq
    | closePreflightErr | closeIdempotent | dropClosed => exact ih hq
    | dropActive | closeUnrecoverable | opUnrecoverable => cases hq

end Lifecycle

/-! ## Options, identity and flat MPI keys -/

inductive Transfer where
  | independent | collective
  deriving DecidableEq

structure Options where
  transfer : Transfer
  hints : List (String × String)
  deriving DecidableEq

/-- MPI operations take no per-call overrides. The stored options include both
transfer mode and the sequence of hints. -/
def MpiOptions (opening current : Options) : Prop := current = opening

def Hdf5Options (opening current : Options) : Prop :=
  current.hints = [] ∨ current.hints = opening.hints

inductive OpenError where
  | idExhausted | invalid (reason : String)
  deriving DecidableEq

inductive Backend where
  | mpi | hdf5

def IdentityCheck (backend : Backend) (available : Bool) (error : Option OpenError) : Prop :=
  error = if available then none else match backend with
    | .mpi => some .idExhausted
    | .hdf5 => some (.invalid "open identity exhausted")

def PublicNamedKeyMax := 1024
def PublicMpiMaxRecords := 65536

def ValidKey (limit : ℕ) (key : String) : Prop :=
  key ≠ "" ∧ key.utf8ByteSize ≤ limit ∧ '\x00' ∉ key.toList

/-- Metadata lengths count entries, not bytes. `value` abstracts the payload. -/
structure Rec where
  value : ℕ
  spatialRank : ℕ := 0
  extraRank : ℕ := 0
  provenanceBytes : ℕ := 0
  deriving DecidableEq

structure MpiNamedStore where
  committed : List (String × Rec)
  incompleteTail : Bool := false
  trailingBytesAfterLimit : Bool := false
  deriving DecidableEq

inductive Scan where
  | openRead | openAppend | sessionRead | sessionWrite | sessionCatalog | pathCatalog
  | pathRead | pathAppend
  deriving DecidableEq

inductive ScanError where
  | catalogDatasetCount | sessionRecords | invalidTail | duplicateName
  deriving DecidableEq

def ScanError.sizeLimitTag : ScanError → Option String
  | .catalogDatasetCount => some "catalog dataset count"
  | .sessionRecords => some "session records"
  | .invalidTail | .duplicateName => none

/-- The bound is checked before reading even the first byte of the next
record. The one-shot read and append operations do not use this bound. -/
def scanError (limit : ℕ) (action : Scan) (s : MpiNamedStore) : Option ScanError :=
  let n := s.committed.length
  let tail := s.incompleteTail || s.trailingBytesAfterLimit
  let bounded := action != .pathRead && action != .pathAppend
  let strict := action != .openRead && action != .sessionRead && action != .pathRead
  if bounded && (n > limit || (n == limit && tail)) then
    some .catalogDatasetCount
  else if (strict && tail) || (action == .pathCatalog && n == 0) then some .invalidTail
  else none

def appendError (limit : ℕ) (session : Bool) (s : MpiNamedStore) (key : String) : Option ScanError :=
  (scanError limit (if session then .sessionWrite else .pathAppend) s).or <|
    if key ∈ s.committed.map Prod.fst then some .duplicateName
    else if session && s.committed.length == limit then some .sessionRecords else none

def MpiOpen (limit : ℕ) (m : OpenMode) (s : MpiNamedStore) : Prop :=
  (s.trailingBytesAfterLimit = true → s.committed.length = limit) ∧
  (s.committed.map Prod.fst).Nodup ∧
  (∀ entry ∈ s.committed, ValidKey PublicNamedKeyMax entry.1) ∧
  match m with
  | .create => s = ⟨[], false, false⟩
  | .read => scanError limit .openRead s = none
  | .append => scanError limit .openAppend s = none

def Readable (limit : ℕ) (session : Bool) (s : MpiNamedStore) (key : String) (r : Rec) : Prop :=
  scanError limit (if session then .sessionRead else .pathRead) s = none ∧ (key, r) ∈ s.committed

/-- Only the metadata relevant to this model is observable in a catalog. -/
def Rec.metadata (r : Rec) : ℕ × ℕ × ℕ := (r.spatialRank, r.extraRank, r.provenanceBytes)

abbrev Entries (Key : Type) := List (Key × ℕ × ℕ × ℕ)

def Catalog (limit : ℕ) (session : Bool) (s : MpiNamedStore)
    (result : Except ScanError (Entries String)) : Prop :=
  result = match scanError limit (if session then .sessionCatalog else .pathCatalog) s with
    | some e => .error e
    | none => .ok (s.committed.map fun entry => (entry.1, entry.2.metadata))

def appendRecord (s : MpiNamedStore) (key : String) (r : Rec) : MpiNamedStore :=
  { s with committed := s.committed ++ [(key, r)] }

def UncertainAppend (s : MpiNamedStore) (key : String) (r : Rec) (t : MpiNamedStore) : Prop :=
  t = s ∨ t = { s with incompleteTail := true } ∨ t = appendRecord s key r

inductive MpiOp where
  | read (key : String) (destination : ℕ)
  | write (key : String) (record : Rec)
  | catalog | flush

inductive MpiResult where
  | readOk (value : ℕ)
  | normalReadErr (destination : ℕ)
  | cleanupResetErr (destination : Option ℕ)
  | writeCommit | preMutationWriteErr | postMutationWriteErr
  | preflightOrLimitOrDupReject (error : ScanError)
  | preflightErr | flushOk | flushErr
  | catalog (result : Except ScanError (Entries String))

def CanAppend (limit : ℕ) (m : OpenMode) (s : MpiNamedStore) (key : String) : Prop :=
  m ≠ .read ∧ ValidKey PublicNamedKeyMax key ∧ appendError limit true s key = none

inductive MpiEffect (limit : ℕ) : MpiOp → MpiResult → OpenMode → MpiNamedStore →
    SessionPhase MpiNamedStore → Prop where
  | preflightErr {op m s} : MpiEffect limit op .preflightErr m s (.open_ m s)
  | rejected {key r m s e} (writable : m ≠ .read) (valid : ValidKey PublicNamedKeyMax key)
      (err : appendError limit true s key = some e) :
      MpiEffect limit (.write key r) (.preflightOrLimitOrDupReject e) m s (.open_ m s)
  | preMutationWriteErr {key r m s} (ready : CanAppend limit m s key) :
      MpiEffect limit (.write key r) .preMutationWriteErr m s (.open_ m s)
  | writeCommit {key r m s} (ready : CanAppend limit m s key) :
      MpiEffect limit (.write key r) .writeCommit m s (.open_ m (appendRecord s key r))
  | writeFailure {key r m s t out} (ready : CanAppend limit m s key)
      (failure : out = .postMutationWriteErr ∨ out = .cleanupResetErr none)
      (possible : UncertainAppend s key r t) :
      MpiEffect limit (.write key r) out m s (.poisoned t)
  | readOk {key b m s r} (valid : ValidKey PublicNamedKeyMax key)
      (found : Readable limit true s key r) :
      MpiEffect limit (.read key b) (.readOk r.value) m s (.open_ m s)
  | normalReadErr {key b m s} :
      MpiEffect limit (.read key b) (.normalReadErr b) m s (.open_ m s)
  | resetRead {key b m s r} (valid : ValidKey PublicNamedKeyMax key)
      (found : Readable limit true s key r) :
      MpiEffect limit (.read key b) (.cleanupResetErr (some b)) m s (.poisoned s)
  | catalog {m s result} (h : Catalog limit true s result) :
      MpiEffect limit .catalog (.catalog result) m s (.open_ m s)
  | flushOk {m s} : MpiEffect limit .flush .flushOk m s (.open_ m s)
  | flushErr {m s} : MpiEffect limit .flush .flushErr m s (.open_ m s)

abbrev MpiSessionStep (limit : ℕ) := Step (MpiEffect limit)
abbrev mpiSystem (limit : ℕ) := system (MpiOpen limit) (MpiEffect limit)

theorem mpi_committed_monotone (limit : ℕ) {p q a b}
    (path : Relation.ReflTransGen (mpiSystem limit).next p q)
    (hp : contents p = some a) (hq : contents q = some b) :
    a.committed <+: b.committed := by
  apply committed_monotone (MpiOpen limit) (MpiEffect limit)
    (R := fun x y => x.committed <+: y.committed) (fun _ => List.prefix_refl _)
    (fun x y => x.trans y) _ path hp hq
  intro op out m s t s' step ht
  cases step <;> simp only [contents, Option.some.injEq] at ht <;> subst s'
  all_goals try exact List.prefix_refl _
  all_goals try exact List.prefix_append _ _
  case writeFailure =>
    rcases ‹UncertainAppend _ _ _ _› with rfl | rfl | rfl
    · exact List.prefix_refl _
    · exact List.prefix_refl _
    · exact List.prefix_append _ _

/-! ## HDF5 namespace and catalog -/

abbrev ObjId := ℕ
abbrev Path := List String

structure PathLimits where
  depth : ℕ
  componentBytes : ℕ
  pathBytes : ℕ

def PublicHdf5PathLimits : PathLimits := ⟨32, 255, 4096⟩

def ValidPath (limits : PathLimits) (path : Path) : Prop :=
  path ≠ [] ∧ path.length ≤ limits.depth ∧
  (String.intercalate "/" path).utf8ByteSize ≤ limits.pathBytes ∧
  ∀ c ∈ path, ValidKey limits.componentBytes c ∧ c ≠ "." ∧ c ≠ ".." ∧ '/' ∉ c.toList

inductive Node where
  | group (id : ObjId)
  | committedDataset (id : ObjId) (record : Rec)
  | incompleteDatasetLeaf (id : ObjId)
  | unknown (id : ObjId)
  deriving DecidableEq

def Node.id : Node → ObjId
  | .group i | .committedDataset i _ | .incompleteDatasetLeaf i | .unknown i => i

/-- A link's source is the group at `path.dropLast`. Its target may be any
object, including the root or an ancestor. Root identity is local to the file. -/
structure Link where
  path : Path
  target : Node
  deriving DecidableEq

structure Hdf5Store where
  root : ObjId
  links : List Link
  deriving DecidableEq

def Hdf5Store.ids (s : Hdf5Store) := s.root :: s.links.map (fun l => l.target.id)

def HasParent (s : Hdf5Store) (path : Path) : Prop :=
  path.dropLast = [] ∨ ∃ id, ⟨path.dropLast, .group id⟩ ∈ s.links

/-- Resolve the source group of a stored link. A group can have more than one
name on a read-only handle. The empty path identifies the root. -/
def parentId (s : Hdf5Store) (l : Link) : Option ObjId :=
  let parent := l.path.dropLast
  if parent.isEmpty then some s.root else
    match s.links.find? (fun e => e.path == parent) with
    | some ⟨_, .group id⟩ => some id
    | _ => none

/-- Follow each requested component from the root by object identity. Unlike
catalog inspection, this does not visit unrelated links or reject aliases. -/
def resolve (s : Hdf5Store) (path : Path) : Option Node :=
  path.foldlM (fun node component => match node with
    | .group id => (s.links.find? fun l =>
        parentId s l == some id && l.path.getLast? == some component).map Link.target
    | _ => none) (.group s.root)

def Link.cost (link : Link) : ℕ :=
  (String.intercalate "/" link.path).utf8ByteSize + match link.target with
    | .committedDataset _ r => (r.spatialRank + r.extraRank) * 8 + r.provenanceBytes
    | _ => 0

structure TreeLimits where
  objects : ℕ
  bytes : ℕ

def PublicHdf5TreeLimits : TreeLimits := ⟨65536, 16 * 1024 * 1024⟩

/-- The root participates in the identity set, but not in the byte budget.
Full paths include separators. A back edge repeats an ancestor's identity. -/
def InspectTree (paths : PathLimits) (limits : TreeLimits) (s : Hdf5Store) : Prop :=
  s.ids.Nodup ∧ (s.links.map Link.path).Nodup ∧ s.ids.length ≤ limits.objects ∧
  (s.links.map Link.cost).sum ≤ limits.bytes ∧
  ∀ l ∈ s.links, ValidPath paths l.path ∧ HasParent s l.path ∧
    ∀ id, l.target ≠ .incompleteDatasetLeaf id ∧ l.target ≠ .unknown id

/-- The store already contains a validated root group. Read-only opening does
not recursively inspect its descendants. -/
def Hdf5Open (paths : PathLimits) (limits : TreeLimits) (mode : OpenMode) (s : Hdf5Store) : Prop :=
  match mode with
  | .create => s.links = []
  | .read => True
  | .append => InspectTree paths limits s

def Hdf5Store.insert (s : Hdf5Store) (link : Link) : Hdf5Store :=
  { s with links := s.links ++ [link] }

def Fresh (limits : PathLimits) (m : OpenMode) (s : Hdf5Store) (link : Link) : Prop :=
  m ≠ .read ∧ ValidPath limits link.path ∧ HasParent s link.path ∧
    link.path ∉ s.links.map Link.path ∧ link.target.id ∉ s.ids

inductive Hdf5Op where
  | createGroup (path : Path) (id : ObjId)
  | writeDataset (path : Path) (id : ObjId) (r : Rec) (opts : Options)
  | read (path : Path) (destination : ℕ) (opts : Options)
  | catalog

inductive Hdf5Result where
  | preMutationErr | postMutationErr | inserted
  | readOk (value : ℕ) | readErr (destination : ℕ)
  | catalog (datasets : Entries Path) | inspectionErr

/-- The catalog specifies membership, not the order of a traversal. -/
def Hdf5Catalog (s : Hdf5Store) (datasets : Entries Path) : Prop :=
  datasets.Perm (s.links.filterMap fun link => match link.target with
    | .committedDataset _ r => some (link.path, r.metadata)
    | _ => none)

inductive Insertion (opening : Options) : Hdf5Op → Link → Prop where
  | group {p i} : Insertion opening (.createGroup p i) ⟨p, .group i⟩
  | dataset {p i r opts} (allowed : Hdf5Options opening opts) :
      Insertion opening (.writeDataset p i r opts) ⟨p, .committedDataset i r⟩

def UncertainInsert (s : Hdf5Store) (l : Link) (t : Hdf5Store) : Prop :=
  t = s ∨ t = s.insert l ∨ ∃ id r, l.target = .committedDataset id r ∧
    t = s.insert ⟨l.path, .incompleteDatasetLeaf id⟩

inductive Hdf5Effect (paths : PathLimits) (limits : TreeLimits) (opening : Options) :
    Hdf5Op → Hdf5Result → OpenMode → Hdf5Store → SessionPhase Hdf5Store → Prop where
  | preMutationErr {op m s} : Hdf5Effect paths limits opening op .preMutationErr m s (.open_ m s)
  | inserted {op m s l} (kind : Insertion opening op l) (fresh : Fresh paths m s l) :
      Hdf5Effect paths limits opening op .inserted m s (.open_ m (s.insert l))
  | postMutationErr {op m s l t} (kind : Insertion opening op l) (fresh : Fresh paths m s l)
      (possible : UncertainInsert s l t) :
      Hdf5Effect paths limits opening op .postMutationErr m s (.poisoned t)
  | readOk {path b opts m s i r} (allowed : Hdf5Options opening opts)
      (valid : ValidPath paths path) (found : resolve s path = some (.committedDataset i r)) :
      Hdf5Effect paths limits opening (.read path b opts) (.readOk r.value) m s (.open_ m s)
  | readErr {path b opts m s} :
      Hdf5Effect paths limits opening (.read path b opts) (.readErr b) m s (.open_ m s)
  | catalog {m s ds} (inspected : InspectTree paths limits s) (values : Hdf5Catalog s ds) :
      Hdf5Effect paths limits opening .catalog (.catalog ds) m s (.open_ m s)
  | inspectionErr {m s} (bad : ¬ InspectTree paths limits s) :
      Hdf5Effect paths limits opening .catalog .inspectionErr m s (.open_ m s)

abbrev Hdf5SessionStep (paths : PathLimits) (limits : TreeLimits) (opts : Options) :=
  Step (Hdf5Effect paths limits opts)

abbrev hdf5System (paths : PathLimits) (limits : TreeLimits) (opts : Options) :=
  system (Hdf5Open paths limits) (Hdf5Effect paths limits opts)

theorem hdf5_committed_monotone (paths limits opts) {p q a b}
    (path : Relation.ReflTransGen (hdf5System paths limits opts).next p q)
    (hp : contents p = some a) (hq : contents q = some b) :
    a.root = b.root ∧ a.links <+: b.links := by
  apply committed_monotone (Hdf5Open paths limits) (Hdf5Effect paths limits opts)
    (R := fun x y => x.root = y.root ∧ x.links <+: y.links)
    (fun _ => ⟨rfl, List.prefix_refl _⟩) (fun x y => ⟨x.1.trans y.1, x.2.trans y.2⟩) _ path hp hq
  intro op out m s t s' step ht
  cases step <;> simp only [contents, Option.some.injEq] at ht <;> subst s'
  all_goals try exact ⟨rfl, List.prefix_refl _⟩
  all_goals try exact ⟨rfl, List.prefix_append _ _⟩
  case postMutationErr =>
    rcases ‹UncertainInsert _ _ _› with rfl | rfl | ⟨_, _, _, rfl⟩
    · exact ⟨rfl, List.prefix_refl _⟩
    · exact ⟨rfl, List.prefix_append _ _⟩
    · exact ⟨rfl, List.prefix_append _ _⟩

/-! ## Collections after agreement on operation and member count -/

structure Member (N M : ℕ) where
  layout : ArrayOps.Layout N M
  communicator : ℕ
  extra : List ℕ
  localLen : ℕ

def Compatible {N M : ℕ} (comm : ℕ) (first member : Member N M) : Prop :=
  member.communicator = comm ∧ ArrayOps.SameLayout first.layout member.layout ∧
  first.extra = member.extra ∧ first.localLen = member.localLen

inductive CollectionResult where
  | empty | incompatible (index : ℕ) | combined (extra : List ℕ)

/-- The first incompatible index is the minimum across ranks, not the first
rank to fail. Local lengths and communicator handles need only match locally.
Descriptor agreement between ranks is a separate `IoPersistence` gate. -/
def CollectionCheck {N M ranks count : ℕ} (comm : Fin ranks → ℕ)
    (members : Fin ranks → Fin count → Member N M) (result : CollectionResult) : Prop :=
  if h : 0 < count then
    let first := fun r => members r ⟨0, h⟩
    let good := fun i => ∀ r, Compatible (comm r) (first r) (members r i)
    match result with
    | .empty => False
    | .incompatible i => ∃ j : Fin count, j.val = i ∧ ¬ good j ∧ ∀ k < j, good k
    | .combined extra => (∀ i, good i) ∧ ∀ r, extra = (first r).extra ++ [count]
  else result = .empty

/-- A read publishes the whole collection only after operation cleanup. -/
def CollectionRead {α Err : Type} {count : ℕ} (before after : Fin count → List α)
    (result : Except Err (Fin count → List α)) : Prop :=
  match result with
  | .error e => ReadErrorPreservesDestination (.error e) before after
  | .ok values => after = values

/-- Both named collection backends use flat keys, not HDF5 session paths.
`none` denotes a missing file. An append is a fresh record, not a resize. -/
def NamedCollection {α : Type} (mode : OpenMode) (key : String) (value : α)
    (before after : Option (List (String × α))) : Prop :=
  ValidKey PublicNamedKeyMax key ∧ match mode with
    | .create => before = none ∧ after = some [(key, value)]
    | .append => ∃ entries, before = some entries ∧ key ∉ entries.map Prod.fst ∧
        after = some (entries ++ [(key, value)])
    | .read => before = after ∧ ∃ entries, before = some entries ∧ (key, value) ∈ entries

end PencilSpec.Spec.IoSession
