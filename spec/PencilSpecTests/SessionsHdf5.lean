import PencilSpecTests.Fixtures

namespace PencilSpecTests.SessionsHdf5

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

section Sessions
open PencilSpec.Spec.Io.IoSession
private def collective : PencilSpec.Spec.Io.IoSession.Options := ⟨.collective, [("k", "v")]⟩
private def independent : PencilSpec.Spec.Io.IoSession.Options := ⟨.independent, []⟩
private def emptyTree : Hdf5Store := ⟨0, []⟩
private def groupA : Link := ⟨["a"], .group 1⟩
private def treeA := emptyTree.insert groupA
private def leaf : Link := ⟨["a", "b"], .committedDataset 2 oldRec⟩
private def treeAB := treeA.insert leaf
private def incomplete := treeA.insert ⟨["a", "b"], .incompleteDatasetLeaf 2⟩
private abbrev h5 := Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits collective
private abbrev inspect := InspectTree PublicHdf5PathLimits PublicHdf5TreeLimits

theorem options_and_identity :
    MpiOptions collective collective ∧ ¬ MpiOptions collective independent ∧
    Hdf5Options collective independent ∧ Hdf5Options collective { collective with transfer := .independent } ∧
    ¬ Hdf5Options collective ⟨.collective, [("k", "other")]⟩ ∧
    IdentityCheck .mpi false (some .idExhausted) ∧
    IdentityCheck .hdf5 false (some (.invalid "open identity exhausted")) ∧
    ¬ IdentityCheck .mpi false none := by
  unfold MpiOptions Hdf5Options IdentityCheck; decide

theorem public_tree_limits :
    PublicHdf5PathLimits.depth = 32 ∧ PublicHdf5PathLimits.componentBytes = 255 ∧
    PublicHdf5PathLimits.pathBytes = 4096 ∧ PublicHdf5TreeLimits.objects = 65536 ∧
    PublicHdf5TreeLimits.bytes = 16777216 := ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem path_rules :
    ValidPath PublicHdf5PathLimits ["a", "é"] ∧
    ¬ ValidPath PublicHdf5PathLimits ["a", ".."] ∧
    ¬ ValidPath PublicHdf5PathLimits ["", "a"] ∧
    ¬ ValidPath PublicHdf5PathLimits ["a", "."] ∧
    ¬ ValidPath PublicHdf5PathLimits ["a\x00"] ∧
    ¬ ValidPath ⟨2, 1, 4⟩ ["a", "é"] ∧
    ¬ ValidPath ⟨1, 2, 4⟩ ["a", "é"] ∧
    ¬ ValidPath ⟨2, 2, 3⟩ ["a", "é"] ∧
    ¬ HasParent emptyTree ["a", "b"] := by
  simp only [ValidPath, ValidKey, List.forall_mem_cons, List.not_mem_nil, false_implies,
    implies_true, and_true, HasParent, emptyTree, exists_const_iff, and_false, or_false]
  repeat' first | decide | constructor

theorem graph_rejection :
    let aliasTree := treeA.insert ⟨["second"], .group 1⟩
    let cycleTree := treeA.insert ⟨["a", "back"], .group 0⟩
    HasParent cycleTree ["a", "back"] ∧
    ¬ inspect aliasTree ∧ ¬ inspect cycleTree ∧ ¬ inspect incomplete ∧
    Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits .read incomplete ∧
    ¬ Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits .append incomplete := by
  intro aliasTree cycleTree
  have bad : ¬ inspect incomplete := fun h => h.2.2.2.2 _
    (show (⟨["a", "b"], .incompleteDatasetLeaf 2⟩ : Link) ∈ incomplete.links from
      List.mem_cons_of_mem _ List.mem_cons_self) |>.2.2 2 |>.1 rfl
  exact ⟨.inr ⟨1, List.mem_cons_self⟩, fun h => absurd h.1 (by decide),
    fun h => absurd h.1 (by decide), bad, trivial, bad⟩

private theorem validTree : InspectTree PublicHdf5PathLimits ⟨3, 12⟩ treeAB := by
  refine ⟨by decide, by decide, by decide, by decide, fun l hl => ?_⟩
  rcases (by simpa [treeAB, treeA, emptyTree, Hdf5Store.insert] using hl : l = groupA ∨ l = leaf) with rfl | rfl
  · exact ⟨by simp only [groupA, ValidPath, ValidKey, List.forall_mem_cons]; decide,
      .inl rfl, fun _ => ⟨(by intro h; cases h), (by intro h; cases h)⟩⟩
  · exact ⟨by simp only [leaf, ValidPath, ValidKey, List.forall_mem_cons]; decide,
      .inr ⟨1, List.mem_cons_self⟩, fun _ => ⟨(by intro h; cases h), (by intro h; cases h)⟩⟩

theorem tree_bounds :
    InspectTree PublicHdf5PathLimits ⟨3, 12⟩ treeAB ∧
    ¬ InspectTree PublicHdf5PathLimits ⟨2, 12⟩ treeAB ∧
    ¬ InspectTree PublicHdf5PathLimits ⟨3, 11⟩ treeAB ∧
    Hdf5Catalog treeAB [(["a", "b"], 1, 0, 0)] ∧ ¬ Hdf5Catalog treeAB [] := by
  refine ⟨validTree, fun h => absurd h.2.2.1 (by decide),
    fun h => absurd h.2.2.2.1 (by decide), List.Perm.refl _, ?_⟩
  intro h; exact Nat.zero_ne_one h.length_eq

private theorem freshLeaf : Fresh PublicHdf5PathLimits .create treeA leaf := by
  refine ⟨by decide, ?_, .inr ⟨1, List.mem_cons_self⟩, by decide, by decide⟩
  exact (validTree.2.2.2.2 leaf (List.mem_cons_of_mem _ List.mem_cons_self)).1

private def put := Operation.data (Hdf5Op.writeDataset ["a", "b"] 2 oldRec independent)

theorem hdf5_insert :
    h5 (.data (.createGroup ["a"] 1)) (.data .inserted) (.open_ .create emptyTree)
      (.open_ .create treeA) ∧
    h5 put (.data .inserted) (.open_ .create treeA) (.open_ .create treeAB) ∧
    h5 (.data (.read ["a", "b"] 0 collective)) (.data (.readOk 7))
      (.open_ .create treeAB) (.open_ .create treeAB) ∧
    Hdf5SessionStep PublicHdf5PathLimits ⟨1, 0⟩ collective put (.data .inserted)
      (.open_ .create treeA) (.open_ .create treeAB) ∧
    ¬ Fresh PublicHdf5PathLimits .create treeAB ⟨["a", "b"], .committedDataset 3 newRec⟩ := by
  have ready : Fresh PublicHdf5PathLimits .create emptyTree groupA :=
    ⟨by decide, (validTree.2.2.2.2 _ List.mem_cons_self).1, .inl rfl, by decide, by decide⟩
  have entry := validTree.2.2.2.2 leaf (List.mem_cons_of_mem _ List.mem_cons_self)
  exact ⟨.data (.inserted .group ready), .data (.inserted (.dataset (.inl rfl)) freshLeaf),
    .data (.readOk (r := oldRec) (i := 2) (.inr rfl) entry.1 (by decide)),
    .data (.inserted (.dataset (.inl rfl)) freshLeaf), fun h => h.2.2.2.1 (by decide)⟩

theorem read_alias_not_orphan :
    let aliases := treeAB.insert ⟨["s"], .group 1⟩
    let orphan : Hdf5Store := ⟨0, [⟨["x", "y"], .group 1⟩,
      ⟨["x", "y", "z"], .committedDataset 2 oldRec⟩]⟩
    let path := ["x", "y", "z"]
    ¬ inspect aliases ∧
    h5 (.data (.read ["s", "b"] 0 collective)) (.data (.readOk 7))
      (.open_ .read aliases) (.open_ .read aliases) ∧
    resolve orphan path = none ∧
    ∀ value, ¬ h5 (.data (.read path 0 collective)) (.data (.readOk value))
      (.open_ .read orphan) (.open_ .read orphan) := by
  intro aliases orphan path
  have missing : resolve orphan path = none := by decide
  refine ⟨fun h => absurd h.1 (by decide),
    .data (.readOk (r := oldRec) (i := 2) (.inr rfl) ?_ (by decide)), missing, ?_⟩
  · simp only [ValidPath, ValidKey, List.forall_mem_cons]; decide
  · intro value step
    cases step with | data h =>
      cases h with | readOk _ _ found => rw [missing] at found; contradiction

theorem unknown_object :
    ¬ inspect (emptyTree.insert ⟨["other"], .unknown 1⟩) := by
  intro h
  exact (h.2.2.2.2 _ List.mem_cons_self).2.2 1 |>.2 rfl

theorem hdf5_inspection_scope :
    let opened := SessionPhase.open_ .read incomplete
    h5 (.data .catalog) (.data .inspectionErr) opened opened ∧
    ¬ h5 (.data .catalog) (.data (.catalog [])) opened opened ∧
    h5 (.data (.read ["a", "b"] 5 independent)) (.data (.readErr 5)) opened opened ∧
    ¬ h5 (.data (.read ["a", "b"] 5 independent)) (.data (.readErr 0)) opened opened ∧
    ¬ h5 put (.data .inserted) (.open_ .read treeA) (.open_ .read treeAB) := by
  dsimp only
  have bad : ¬ inspect incomplete := graph_rejection.2.2.2.1
  refine ⟨.data (.inspectionErr bad), ?_, .data .readErr, ?_, ?_⟩
  · intro step; cases step with | data h => cases h with | catalog valid _ => exact bad valid
  · intro step; cases step with | data h => cases h
  · intro step; cases step with | data h => cases h with | inserted _ ready => exact ready.1 rfl

theorem hdf5_failure :
    let start := SessionPhase.open_ .create treeA
    h5 put (.data .preMutationErr) start start ∧
    h5 put (.data .postMutationErr) start (.poisoned treeA) ∧
    h5 put (.data .postMutationErr) start (.poisoned incomplete) ∧
    h5 put (.data .postMutationErr) start (.poisoned treeAB) ∧
    ¬ h5 put (.data .postMutationErr) start (.poisoned emptyTree) ∧
    ¬ h5 put (.data .inserted) (.poisoned treeA) (.open_ .create treeAB) := by
  intro start
  have ready : Insertion collective (.writeDataset ["a", "b"] 2 oldRec independent) leaf :=
    .dataset (.inl rfl)
  refine ⟨.data .preMutationErr, .data (.postMutationErr ready freshLeaf (.inl rfl)),
    .data (.postMutationErr ready freshLeaf (.inr (.inr ⟨2, oldRec, rfl, rfl⟩))),
    .data (.postMutationErr ready freshLeaf (.inr (.inl rfl))), ?_,
    poisoned_rejects_data_ops _ _ _ _ _⟩
  intro step
  have kept := hdf5_committed_monotone PublicHdf5PathLimits PublicHdf5TreeLimits collective
    (Relation.ReflTransGen.single (show (hdf5System PublicHdf5PathLimits PublicHdf5TreeLimits
      collective).next start (.poisoned emptyTree) from ⟨_, _, step⟩))
    (a := treeA) (b := emptyTree) rfl rfl
  exact List.not_mem_nil (kept.2.subset (show groupA ∈ treeA.links from List.mem_cons_self))

theorem hdf5_no_unrelated_insert :
    ¬ h5 put (.data .postMutationErr) (.open_ .create treeA)
      (.poisoned (treeA.insert ⟨["other"], .committedDataset 2 oldRec⟩)) ∧
    ¬ h5 (.data (.createGroup ["a"] 1)) (.data .postMutationErr) (.open_ .create emptyTree)
      (.poisoned (emptyTree.insert ⟨["a"], .incompleteDatasetLeaf 1⟩)) := by
  constructor
  · intro step
    cases step with | data h =>
      cases h with | postMutationErr kind _ possible =>
        cases kind
        rcases possible with same | added | ⟨_, _, _, added⟩
        · exact absurd same (by decide)
        · exact absurd added (by decide)
        · have bad : [["a"], ["other"]] = [["a"], ["a", "b"]] :=
            congrArg (fun s => s.links.map Link.path) added
          exact absurd bad (by decide)
  · intro step
    cases step with | data h =>
      cases h with | postMutationErr kind _ possible =>
        cases kind
        rcases possible with same | added | ⟨_, _, eq, _⟩
        · exact absurd same (by decide)
        · exact absurd added (by decide)
        · cases eq

theorem hdf5_shutdown :
    let sys := hdf5System PublicHdf5PathLimits PublicHdf5TreeLimits collective
    sys.Reachable .aborted ∧ ¬ sys.next .aborted .aborted ∧
    ¬ sys.Allowed (.poisoned treeA) (.open_ .append treeA) ∧
    h5 .close .closeUnrecoverable (.open_ .create emptyTree) .aborted ∧
    h5 .nativeCleanup .opUnrecoverable (.open_ .create emptyTree) .aborted ∧
    h5 .drop .dropActive (.poisoned treeA) .aborted ∧
    ¬ h5 .drop .dropActive (.poisoned treeA) (.closed treeA) ∧
    h5 .close .closeIdempotent (.closed treeA) (.closed treeA) := by
  intro sys
  have start : Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits .create emptyTree := rfl
  obtain ⟨_, close, cleanup, reaches⟩ := abort_routes _ (Hdf5Effect _ _ collective) start
  exact ⟨reaches, aborted_terminal _ _ _, poisoned_never_reopens _ _ _ _ _, close.2,
    cleanup.2, .dropActive .poisoned, (by intro step; cases step), .closeIdempotent⟩

private def member : Member 2 1 := ⟨⟨0, square, Equiv.refl _⟩, 3, [2], 8⟩

private def badMembers (r : Fin 2) (i : Fin 3) : Member 2 1 :=
  if r = 0 ∧ i = 2 then { member with localLen := 4 }
  else if r = 1 ∧ i = 1 then { member with extra := [1, 2] } else member

theorem collection_first_error :
    CollectionCheck (fun _ : Fin 2 => 3) badMembers (.incompatible 1) ∧
    ¬ CollectionCheck (fun _ : Fin 2 => 3) badMembers (.incompatible 2) ∧
    ¬ CollectionCheck (fun _ : Fin 2 => 3) badMembers (.combined [2, 3]) := by
  have bad : ¬ Compatible 3 member (badMembers 1 1) :=
    fun h => absurd h.2.2.1 (by decide)
  simp only [CollectionCheck, show 0 < 3 by decide, ↓reduceDIte]
  refine ⟨⟨1, rfl, fun h => bad (h 1), ?_⟩, ?_, fun h => bad (h.1 1 1)⟩
  · intro j hj r
    have eq : j = 0 := Fin.ext (by change j.val < 1 at hj; omega)
    subst j; fin_cases r <;> exact ⟨rfl, ⟨rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl⟩
  · rintro ⟨j, hj, _, prior⟩
    exact bad (prior 1 (by change 1 < j.val; omega) 1)

theorem collection_shape :
    CollectionCheck (fun _ : Fin 1 => 3) (fun _ (_ : Fin 3) => member) (.combined [2, 3]) ∧
    ¬ CollectionCheck (fun _ : Fin 1 => 3) (fun _ (_ : Fin 3) => member) (.combined [3, 2]) ∧
    CollectionCheck (N := 2) (M := 1) (count := 0) (fun _ : Fin 1 => 3)
      (fun _ => Fin.elim0) .empty ∧
    ¬ CollectionCheck (fun _ : Fin 1 => 4) (fun _ (_ : Fin 1) => member) (.combined [2, 1]) := by
  simp [CollectionCheck, Compatible, member, PencilSpec.Spec.Array.ArrayOps.SameLayout]

theorem collection_atomic :
    let before := fun i : Fin 2 => [i.val]
    let changed := fun _ : Fin 2 => [0]
    CollectionRead (Err := Unit) before changed (.ok changed) ∧
    CollectionRead before before (.error 4) ∧ ¬ CollectionRead before changed (.error 4) := by
  intro before changed
  refine ⟨rfl, fun _ _ => rfl, ?_⟩
  intro h
  exact absurd (congrFun (h 4 rfl) 1) (by decide)

theorem named_collection :
    NamedCollection .create "a/b" 3 none (some [("a/b", 3)]) ∧
    NamedCollection .append "b" 2 (some [("a", 1)]) (some [("a", 1), ("b", 2)]) ∧
    NamedCollection .read "a" 1 (some [("a", 1)]) (some [("a", 1)]) ∧
    ¬ NamedCollection .append "a" 2 (some [("a", 1)]) (some [("a", 2)]) ∧
    ¬ NamedCollection .append "a" 2 (some [("a", 1)]) (some [("a", 1), ("a", 2)]) ∧
    ¬ NamedCollection .create "a" 2 (some [("a", 1)]) (some [("a", 2)]) := by
  simp [NamedCollection, ValidKey, PublicNamedKeyMax]
  decide

end Sessions

end PencilSpecTests.SessionsHdf5
