import Mathlib
import PencilSpec.Spec.IoPersistence
import PencilSpec.Spec.IoSession
import PencilSpec.Algorithm.IoSession.Hdf5TreeWalk
import PencilSpec.Algorithm.IoSession.NamedScan

/-!
# I/O control checks

Models the control checks of `crates/pencil-io` on natural numbers and byte lists. The integer
checks are in `serial_layout_kernel.rs`, `hdf5_control_kernel.rs` and `mpi_protocol_kernel.rs`,
refined in `Impl.IoControlsRefinement`.

- Serial HDF5 layout (`serial_hdf5.rs::layout`): `serialHdf5Layout` gives the exact error
  order. The global count is checked before a zero extra extent can hide it
  (`serialHdf5Layout_global_overflow_first`); `serialHdf5Layout_ok_iff` states the accepted
  layouts as `serialHdf5LayoutValid`.
- HDF5 chunk and filter controls (`hdf5_io.rs::validate_controls`): `hdf5ControlsValid` is the
  backend's acceptance predicate for `Spec.IoPersistence.Hdf5Filters`, and
  `encodeHdf5ControlWords` the words every rank agrees on. They are injective on accepted
  configurations of positive rank (`encodeHdf5ControlWords_injective`, inhabited by
  `hdf5ControlsValid_filtered_witness`); at rank zero `none`
  and `some []` share their words (`encodeHdf5ControlWords_rank_zero_collision`).
- HDF5 session paths (`hdf5_io/session.rs::valid_path`): `validPathBytes` splits at the `/`
  byte. On valid UTF-8 it is `Hdf5TreeWalk.validPathImpl` of the decoded string split at
  `"/"` (`validPathBytes_fromUTF8`), hence `Spec.IoSession.ValidPath`.
- MPI-IO options (`options.rs::agree_controls`): `optionsDescriptorSize` and `mpiHintValid`.
  Accepted hint lists have strictly increasing, hence distinct, keys
  (`hintsValid_strict_order`).
- Named MPI catalogs and statuses (`named_mpi.rs`): `catalogEntryBytes` is the length of
  `NamedScan.wire` (`wire_length`), so `NamedScan.encodeCatalog` succeeds exactly when the summed
  entry lengths fit a word (`encodeCatalog_ok_iff`). `decodeNamedStatus` decodes every status
  word; it inverts `encodeNamedStatus` on its canonical image
  (`decodeNamedStatus_encodeNamedStatus`, `encodeNamedStatus_decodeNamedStatus`), and
  `namedStatusToScanStatus` projects the five statuses `NamedScan.ScanStatus` represents.
-/

namespace PencilSpec.Algorithm.IoControls

open PencilSpec.Spec.IoPersistence PencilSpec.Spec.IoSession
open PencilSpec.Algorithm.IoSession PencilSpec.Algorithm.IoFormat

/-! ## Serial HDF5 layout -/

inductive SerialLayoutError where
  | invalidRank | elementCount | globalElementLimit | sliceLengthMismatch | serialPayloadBytes
  deriving DecidableEq

/-- `format::element_count` against a `usize` cap `cap`. -/
def zeroFirstProduct (cap : ℕ) (dims : List ℕ) : Option ℕ :=
  if 0 ∈ dims then some 0 else if dims.prod ≤ cap then some dims.prod else none

theorem zeroFirstProduct_spec (cap : ℕ) (dims : List ℕ) :
    ZeroFirstCheckedProductSpec cap dims (zeroFirstProduct cap dims) := rfl

/-- `serial_hdf5.rs::layout` with `usize::MAX = usizeMax` and `isize::MAX = isizeMax`: the rank
bounds, the global count, a zero short-circuit, the extra count and their product, the slice
length and the payload bytes, in this order. -/
def serialHdf5Layout (usizeMax isizeMax : ℕ) (global extra : List ℕ) (len width : ℕ) :
    Except SerialLayoutError ℕ := do
  if global.length = 0 ∨ 32 < global.length + extra.length then throw .invalidRank
  let some g := zeroFirstProduct usizeMax global | throw .elementCount
  let elements ← if g = 0 ∨ 0 ∈ extra then pure 0 else
    match zeroFirstProduct usizeMax extra with
    | none => throw .elementCount
    | some e => if g * e ≤ usizeMax then pure (g * e) else throw .globalElementLimit
  if elements ≠ len then throw .sliceLengthMismatch
  if len * width ≤ isizeMax then pure (len * width) else throw .serialPayloadBytes

/-- The accepted serial layouts. -/
def serialHdf5LayoutValid (usizeMax isizeMax : ℕ) (global extra : List ℕ) (len width : ℕ) :
    Prop :=
  1 ≤ global.length ∧ global.length + extra.length ≤ 32 ∧
    ∃ g, ZeroFirstCheckedProductSpec usizeMax global (some g) ∧
      (if g = 0 ∨ 0 ∈ extra then 0 else g * extra.prod) = len ∧
      (g = 0 ∨ 0 ∈ extra ∨ g * extra.prod ≤ usizeMax) ∧ len * width ≤ isizeMax

private theorem serial_tail (elements len width isizeMax bytes : ℕ) :
    (if elements ≠ len then do
        throw SerialLayoutError.sliceLengthMismatch
        if len * width ≤ isizeMax then pure (len * width) else throw .serialPayloadBytes
      else if len * width ≤ isizeMax then pure (len * width)
        else throw SerialLayoutError.serialPayloadBytes : Except SerialLayoutError ℕ) =
      .ok bytes ↔ (elements = len ∧ len * width ≤ isizeMax) ∧ bytes = len * width := by
  by_cases hl : elements = len <;> by_cases hb : len * width ≤ isizeMax <;>
    simp [hl, hb, pure, Except.pure, bind, Except.bind, throw, throwThe, MonadExceptOf.throw,
      eq_comm]

theorem serialHdf5Layout_ok_iff (usizeMax isizeMax : ℕ) (global extra : List ℕ)
    (len width bytes : ℕ) :
    serialHdf5Layout usizeMax isizeMax global extra len width = .ok bytes ↔
      serialHdf5LayoutValid usizeMax isizeMax global extra len width ∧ bytes = len * width := by
  unfold serialHdf5Layout serialHdf5LayoutValid
  by_cases hr : global.length = 0 ∨ 32 < global.length + extra.length
  · simp only [hr, ite_true]
    constructor
    · intro h; cases h
    · rintro ⟨⟨h1, h2, -⟩, -⟩; omega
  have hr' : 1 ≤ global.length ∧ global.length + extra.length ≤ 32 := by omega
  simp only [hr, ite_false, hr', true_and]
  cases hg : zeroFirstProduct usizeMax global with
  | none =>
    constructor
    · intro h; cases h
    · rintro ⟨⟨g, hg', -⟩, -⟩
      exact absurd (hg'.trans hg) (by simp)
  | some g =>
    have key : ∀ g', ZeroFirstCheckedProductSpec usizeMax global (some g') ↔ g' = g := by
      intro g'
      change some g' = zeroFirstProduct usizeMax global ↔ _
      rw [hg]; simp
    simp only [key, exists_eq_left]
    by_cases hz : g = 0 ∨ 0 ∈ extra
    · have hz' : g = 0 ∨ 0 ∈ extra ∨ g * extra.prod ≤ usizeMax := by tauto
      simp only [hz, hz', ite_true, true_and, pure_bind]
      exact serial_tail 0 len width isizeMax bytes
    · have hg0 : g ≠ 0 := by tauto
      have he0 : 0 ∉ extra := by tauto
      have hep : zeroFirstProduct usizeMax extra =
          if extra.prod ≤ usizeMax then some extra.prod else none := by
        simp [zeroFirstProduct, he0]
      simp only [ite_false, hep, hg0, he0, false_or]
      by_cases hm : g * extra.prod ≤ usizeMax
      · have hp : extra.prod ≤ usizeMax := by
          have : 1 ≤ g := Nat.one_le_iff_ne_zero.2 hg0
          nlinarith
        simp only [hp, ite_true, hm, true_and, pure_bind]
        exact serial_tail _ len width isizeMax bytes
      · by_cases hp : extra.prod ≤ usizeMax <;>
          simp [hp, hm, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- An overflowing global count is reported even when an extra extent is zero. -/
theorem serialHdf5Layout_global_overflow_first (usizeMax isizeMax : ℕ) (global extra : List ℕ)
    (len width : ℕ) (rank : 1 ≤ global.length ∧ global.length + extra.length ≤ 32)
    (nz : 0 ∉ global) (big : usizeMax < global.prod) :
    serialHdf5Layout usizeMax isizeMax global extra len width = .error .elementCount := by
  have hr : ¬(global.length = 0 ∨ 32 < global.length + extra.length) := by omega
  have hg : zeroFirstProduct usizeMax global = none := by
    simp [zeroFirstProduct, nz, not_le.2 big]
  simp only [serialHdf5Layout, hr, ite_false, hg]
  rfl

/-! ## HDF5 chunk and filter controls -/

/-- `hdf5_io.rs::validate_controls` for explicit settings: chunk rank and extents, one chunk
below 4 GiB, filters only on chunked datasets, a deflate level up to 9, and no filtered
independent chunked writes. -/
def hdf5ControlsValid (cfg : Hdf5Filters) (rank width : ℕ) (collective : Bool) : Bool :=
  let filtered := cfg.shuffle || cfg.deflate.isSome
  (match cfg.chunks with
    | none => true
    | some cs => decide (cs.length = rank ∧ cs.length ≤ 32 ∧ (∀ c ∈ cs, 0 < c ∧ c ≤ 2 ^ 32 - 1) ∧
        width * cs.prod < 2 ^ 32)) &&
    (!filtered || cfg.chunks.isSome) &&
    (match cfg.deflate with
      | none => true
      | some level => decide (level ≤ 9)) &&
    !(filtered && !collective && cfg.chunks.isSome)

/-- The words `[2, shuffle, deflate + 1 or 0, chunks.length, chunks...]` that every rank agrees
on; an absent chunk list encodes as empty. -/
def encodeHdf5ControlWords (cfg : Hdf5Filters) : List ℕ :=
  [2, if cfg.shuffle then 1 else 0, (cfg.deflate.map (· + 1)).getD 0, (cfg.chunks.getD []).length]
    ++ cfg.chunks.getD []

private theorem hdf5_chunks_ne_nil {cfg : Hdf5Filters} {rank width : ℕ} {collective : Bool}
    (pos : 0 < rank) (valid : hdf5ControlsValid cfg rank width collective = true) :
    ∀ cs, cfg.chunks = some cs → cs ≠ [] := by
  intro cs hcs hnil
  subst hnil
  simp only [hdf5ControlsValid, hcs, Bool.and_eq_true, decide_eq_true_eq] at valid
  simp at valid
  omega

theorem encodeHdf5ControlWords_injective {a b : Hdf5Filters} {rankA rankB widthA widthB : ℕ}
    {collectiveA collectiveB : Bool} (posA : 0 < rankA) (posB : 0 < rankB)
    (validA : hdf5ControlsValid a rankA widthA collectiveA = true)
    (validB : hdf5ControlsValid b rankB widthB collectiveB = true)
    (same : encodeHdf5ControlWords a = encodeHdf5ControlWords b) : a = b := by
  have na := hdf5_chunks_ne_nil posA validA
  have nb := hdf5_chunks_ne_nil posB validB
  obtain ⟨ca, sa, da⟩ := a
  obtain ⟨cb, sb, db⟩ := b
  simp only [encodeHdf5ControlWords, List.cons_append, List.nil_append, List.cons.injEq] at same
  obtain ⟨-, hs, hd, -, hc⟩ := same
  simp only at na nb
  have hs' : sa = sb := by cases sa <;> cases sb <;> simp_all
  have hd' : da = db := by cases da <;> cases db <;> simp_all
  have hc' : ca = cb := by
    cases ca <;> cases cb <;> simp_all
  subst hs' hd' hc'
  rfl

/-- A filtered collective configuration of positive rank satisfies the hypotheses of
`encodeHdf5ControlWords_injective`. -/
theorem hdf5ControlsValid_filtered_witness :
    hdf5ControlsValid ⟨some [4], true, some 6⟩ 1 8 true = true := by decide

/-- Without `0 < rank` the words cannot tell an absent chunk list from an empty one. -/
theorem encodeHdf5ControlWords_rank_zero_collision :
    let a : Hdf5Filters := ⟨none, false, none⟩
    let b : Hdf5Filters := ⟨some [], false, none⟩
    hdf5ControlsValid a 0 1 true = true ∧ hdf5ControlsValid b 0 1 true = true ∧
      encodeHdf5ControlWords a = encodeHdf5ControlWords b ∧ a ≠ b :=
  ⟨by decide, by decide, rfl, fun h => by cases h⟩

/-! ## HDF5 session paths -/

/-- One component: `1..=255` bytes, neither `.` nor `..`. -/
def validComponentBytes (c : Bytes) : Bool :=
  !c.isEmpty && decide (c.length ≤ 255) && c != [46] && c != [46, 46]

/-- `hdf5_io/session.rs::valid_path` on bytes: non-empty, at most 4096 bytes, no NUL, and at
most 32 valid components between `/` bytes. -/
def validPathBytes (p : Bytes) : Bool :=
  !p.isEmpty && decide (p.length ≤ 4096) && !p.contains 0 &&
    decide ((p.splitOn 47).length ≤ 32) && (p.splitOn 47).all validComponentBytes

section Paths

open String

private theorem paths_splitOnAux (l m r : List Char) (acc : List String) :
    splitOnAux (ofList (l ++ m ++ r)) "/" ⟨utf8Len l⟩ ⟨utf8Len l + utf8Len m⟩ 0 acc =
      acc.reverse ++ (List.splitOnPPrepend (· == '/') r m.reverse).map ofList := by
  unfold splitOnAux
  simp only [List.append_assoc, atEnd_iff, rawEndPos_ofList, utf8Len_append, Pos.Raw.mk_le_mk,
    Nat.add_le_add_iff_left, (by omega : utf8Len m + utf8Len r ≤ utf8Len m ↔ utf8Len r = 0),
    utf8Len_eq_zero, List.reverse_cons]
  split
  · subst r
    simpa using extract_of_valid l m []
  · obtain ⟨c, r, rfl⟩ := r.exists_cons_of_ne_nil ‹_›
    have get0 : Pos.Raw.get "/" 0 = '/' := rfl
    have next0 : Pos.Raw.next "/" 0 = ⟨1⟩ := rfl
    have end0 : "/".rawEndPos = ⟨1⟩ := rfl
    have unoff (p : Pos.Raw) : p.unoffsetBy 0 = p := by simp [Pos.Raw.unoffsetBy]
    have slash : '/'.utf8Size = 1 := rfl
    simp only [get0, next0, end0, unoff, Pos.Raw.mk_le_mk, Nat.le_refl, ↓reduceIte]
    simp only [by
      simpa [-ofList_append] using
        (⟨get_of_valid (l ++ m) (c :: r), next_of_valid (l ++ m) c r,
            extract_of_valid l m (c :: r)⟩ : _ ∧ _ ∧ _)]
    split <;> rename_i h
    · have hc : c = '/' := by simpa using h
      subst hc
      have unoff1 : (⟨utf8Len l + utf8Len m + '/'.utf8Size⟩ : Pos.Raw).unoffsetBy ⟨1⟩ =
          ⟨utf8Len l + utf8Len m⟩ := by simp [Pos.Raw.unoffsetBy, slash]
      have ex : Pos.Raw.extract (ofList (l ++ (m ++ '/' :: r))) ⟨utf8Len l⟩
          ⟨utf8Len l + utf8Len m⟩ = ofList m := by
        simpa [-ofList_append] using extract_of_valid l m ('/' :: r)
      rw [unoff1, ex]
      simpa [Nat.add_assoc, List.splitOnPPrepend_cons_eq_ite] using
        paths_splitOnAux (l ++ m ++ ['/']) [] r (ofList m :: acc)
    · simpa [List.splitOnPPrepend_cons_eq_ite, h, Nat.add_assoc] using
        paths_splitOnAux l (m ++ [c]) r acc

private theorem paths_splitOn_slash (cs : List Char) :
    (ofList cs).splitOn "/" = (cs.splitOn '/').map ofList := by
  simpa [String.splitOn, List.splitOn_eq_splitOnP] using paths_splitOnAux [] [] cs []

private theorem paths_mem_encode (c : Char) (x : UInt8) (hx : x.toNat < 128) :
    x ∈ String.utf8EncodeChar c ↔ c.toNat = x.toNat := by
  have hc : c.toNat = c.val.toNat := rfl
  simp only [String.utf8EncodeChar]
  split_ifs <;> simp only [List.mem_cons, List.not_mem_nil, or_false, ← UInt8.toNat_inj,
    UInt8.toNat_ofNat'] <;> omega

private theorem paths_mem_splitOn {α : Type} [DecidableEq α] (a x : α) (xs : List α) :
    (∃ l ∈ xs.splitOn a, x ∈ l) ↔ x ∈ xs ∧ x ≠ a := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    rw [List.splitOn_cons_eq_ite_modifyHead]
    split <;> rename_i hy
    · simp only [beq_iff_eq] at hy
      subst hy
      simp only [List.mem_cons, exists_eq_or_imp, List.not_mem_nil, false_or, ih]
      tauto
    · simp only [beq_iff_eq] at hy
      obtain ⟨h, t, ht⟩ := List.exists_cons_of_ne_nil (List.splitOn_ne_nil a ys)
      rw [ht] at ih ⊢
      simp only [List.modifyHead_cons, List.mem_cons, exists_eq_or_imp] at ih ⊢
      constructor
      · rintro ((rfl | hx) | hx)
        · exact ⟨Or.inl rfl, hy⟩
        · exact ⟨Or.inr (ih.1 (Or.inl hx)).1, (ih.1 (Or.inl hx)).2⟩
        · exact ⟨Or.inr (ih.1 (Or.inr hx)).1, (ih.1 (Or.inr hx)).2⟩
      · rintro ⟨rfl | hx, hxa⟩
        · exact Or.inl (Or.inl rfl)
        · rcases ih.2 ⟨hx, hxa⟩ with h' | h'
          · exact Or.inl (Or.inr h')
          · exact Or.inr h'

private theorem paths_bytes (l : List Char) :
    (ofList l).toByteArray.data.toList = l.flatMap utf8EncodeChar := by
  rw [toByteArray_ofList]
  exact List.toList_data_toByteArray

private theorem paths_size (l : List Char) :
    (ofList l).utf8ByteSize = (l.flatMap utf8EncodeChar).length := by
  rw [← size_toByteArray, ← paths_bytes, Array.length_toList]
  rfl

private theorem paths_encode_inj {l m : List Char}
    (h : l.flatMap utf8EncodeChar = m.flatMap utf8EncodeChar) : l = m := by
  have hl := @List.utf8Decode?_utf8Encode l
  have hm := @List.utf8Decode?_utf8Encode m
  change (l.flatMap utf8EncodeChar).toByteArray.utf8Decode? = _ at hl
  change (m.flatMap utf8EncodeChar).toByteArray.utf8Decode? = _ at hm
  rw [h, hm] at hl
  exact (congrArg Array.toList (Option.some.inj hl)).symm

private theorem paths_mem_encode_iff (c d : Char) (hd : d.toNat < 128) :
    UInt8.ofNat d.toNat ∈ utf8EncodeChar c ↔ c = d := by
  rw [paths_mem_encode c _ (by rw [UInt8.toNat_ofNat']; omega), UInt8.toNat_ofNat',
    Nat.mod_eq_of_lt (by omega), Char.toNat_inj]

private theorem paths_splitOn_append {α : Type} [DecidableEq α] (a : α) (xs ys : List α)
    (h : a ∉ xs) : (xs ++ ys).splitOn a = (ys.splitOn a).modifyHead (xs ++ ·) := by
  induction xs with
  | nil =>
    obtain ⟨h, t, ht⟩ := List.exists_cons_of_ne_nil (List.splitOn_ne_nil a ys)
    simp [ht]
  | cons x xs ih =>
    simp only [List.mem_cons, not_or] at h
    obtain ⟨hd, t, ht⟩ := List.exists_cons_of_ne_nil (List.splitOn_ne_nil a ys)
    rw [List.cons_append, List.splitOn_cons_eq_ite_modifyHead, ih h.2, ht]
    simp [Ne.symm h.1]

private theorem paths_splitOn_bytes (cs : List Char) :
    (cs.flatMap utf8EncodeChar).splitOn 47 = (cs.splitOn '/').map (·.flatMap utf8EncodeChar) := by
  induction cs with
  | nil => simp
  | cons c cs ih =>
    rw [List.flatMap_cons, List.splitOn_cons_eq_ite_modifyHead]
    by_cases hc : c = '/'
    · subst hc
      simp [show utf8EncodeChar '/' = [47] from rfl, List.splitOn_cons_eq_ite_modifyHead, ih]
    · have h47 : (47 : UInt8) ∉ utf8EncodeChar c := by
        simpa using (paths_mem_encode_iff c '/' (by decide)).not.mpr hc
      obtain ⟨hd, t, ht⟩ := List.exists_cons_of_ne_nil (List.splitOn_ne_nil '/' cs)
      rw [paths_splitOn_append _ _ _ h47, ih, ht]
      simp [hc]

private theorem paths_encode_eq (l m : List Char) :
    l.flatMap utf8EncodeChar = m.flatMap utf8EncodeChar ↔ l = m :=
  ⟨paths_encode_inj, congrArg _⟩

private theorem paths_encode_nil (l : List Char) : l.flatMap utf8EncodeChar = [] ↔ l = [] := by
  simpa using paths_encode_eq l []

private theorem paths_component (l : List Char) :
    validComponentBytes (l.flatMap utf8EncodeChar) = true ↔
      l ≠ [] ∧ (l.flatMap utf8EncodeChar).length ≤ 255 ∧ l ≠ ['.'] ∧ l ≠ ['.', '.'] := by
  simp only [ne_eq]
  rw [← paths_encode_eq l ['.'], ← paths_encode_eq l ['.', '.'], ← paths_encode_nil]
  simp [validComponentBytes, show ['.'].flatMap utf8EncodeChar = [46] from rfl,
    show ['.', '.'].flatMap utf8EncodeChar = [46, 46] from rfl, and_assoc]

/-- UTF-8 never encodes `/` inside another character, so splitting the bytes at `/` splits the
decoded string at `"/"`. -/
theorem validPathBytes_fromUTF8 (b : ByteArray) (h : b.IsValidUTF8) :
    validPathBytes b.data.toList =
      Hdf5TreeWalk.validPathImpl ((String.fromUTF8 b h).splitOn "/") := by
  change validPathBytes (String.fromUTF8 b h).toByteArray.data.toList = _
  generalize String.fromUTF8 b h = s
  obtain ⟨cs, rfl⟩ := s.exists_eq_ofList
  have join : String.intercalate "/" ((cs.splitOn '/').map ofList) = ofList cs := by
    simp [String.ext_iff, toList_intercalate, Function.comp_def]
  rw [paths_bytes, paths_splitOn_slash]
  simp only [validPathBytes, paths_splitOn_bytes, Hdf5TreeWalk.validPathImpl, join, List.all_map,
    List.length_map]
  have str (x m : List Char) (t : String) (ht : t = ofList m) : ofList x = t ↔ x = m := by
    rw [ht, ofList_inj]
  have nul : (cs.flatMap utf8EncodeChar).contains 0 = false ↔
      ∀ x ∈ cs.splitOn '/', '\x00' ∉ x := by
    have h0 (c : Char) : (0 : UInt8) ∈ utf8EncodeChar c ↔ c = '\x00' :=
      paths_mem_encode_iff c '\x00' (by decide)
    have := paths_mem_splitOn '/' '\x00' cs
    simp only [Bool.eq_false_iff, ne_eq, List.contains_iff_mem, List.mem_flatMap, h0,
      exists_eq_right] at this ⊢
    refine ⟨fun hn x hx hm => hn (this.1 ⟨x, hx, hm⟩).1, fun hall hm => ?_⟩
    obtain ⟨x, hx, hm'⟩ := this.2 ⟨hm, by decide⟩
    exact hall x hx hm'
  have slash : ∀ x ∈ cs.splitOn '/', '/' ∉ x :=
    fun x hx hm => ((paths_mem_splitOn '/' '/' cs).1 ⟨x, hx, hm⟩).2 rfl
  rw [Bool.eq_iff_iff]
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, decide_eq_true_eq,
    List.all_eq_true, Function.comp_apply, paths_component, paths_size, toList_ofList,
    str _ [] "" (by simp), str _ ['.'] "." (by simp), str _ ['.', '.'] ".." (by simp), nul,
    ne_eq, paths_encode_nil, List.map_eq_nil_iff, List.splitOn_ne_nil]
  constructor
  · rintro ⟨⟨⟨⟨-, hlen⟩, hnul⟩, h32⟩, hc⟩
    exact ⟨⟨not_false, h32, hlen⟩, fun x hx =>
      ⟨(hc x hx).1, (hc x hx).2.1, hnul x hx, (hc x hx).2.2.1, (hc x hx).2.2.2, slash x hx⟩⟩
  · rintro ⟨⟨-, h32, hlen⟩, hc⟩
    refine ⟨⟨⟨⟨?_, hlen⟩, fun x hx => (hc x hx).2.2.1⟩, h32⟩, fun x hx =>
      ⟨(hc x hx).1, (hc x hx).2.1, (hc x hx).2.2.2.1, (hc x hx).2.2.2.2.1⟩⟩
    rintro rfl
    exact (hc [] (by simp)).1 rfl

end Paths

theorem validPathBytes_fromUTF8_iff (b : ByteArray) (h : b.IsValidUTF8) :
    validPathBytes b.data.toList = true ↔
      ValidPath PublicHdf5PathLimits ((String.fromUTF8 b h).splitOn "/") := by
  rw [validPathBytes_fromUTF8, Hdf5TreeWalk.validPathImpl_iff]

/-! ## MPI-IO options -/

def maxOptionsDescriptorBytes : ℕ := 64 * 1024

/-- The mode and hint-count words, one word per extra value, and per hint two length words and
the key and value bytes. -/
def optionsDescriptorSize (extraLen : ℕ) (hints : List (ℕ × ℕ)) : ℕ :=
  16 + 8 * extraLen + (hints.map fun kv => 16 + kv.1 + kv.2).sum

def optionsControlSize (extraLen : ℕ) (hints : List (ℕ × ℕ)) : Option ℕ :=
  let size := optionsDescriptorSize extraLen hints
  if size ≤ maxOptionsDescriptorBytes then some size else none

def optionsControlInput (extraLen : ℕ) (hints : List (ℕ × ℕ))
    (localAllocOk hintsValidAndSorted : Bool) (payload : α) (gatherAllocOk : Bool) :
    OptionsControlInput α :=
  ⟨optionsControlSize extraLen hints, localAllocOk, hintsValidAndSorted, payload, gatherAllocOk⟩

theorem maxOptionsDescriptorBytes_eq_public :
    maxOptionsDescriptorBytes = PublicPerRankDescriptorMax := rfl

/-- One hint: a non-empty key and value below the native limits `maxKey` and `maxVal`, without
NUL, and a key byte-lexicographically after the previous one. -/
def mpiHintValid (maxKey maxVal : ℕ) (prev : Option Bytes) (key value : Bytes) : Bool :=
  !key.isEmpty && !value.isEmpty && decide (key.length < maxKey) &&
    decide (value.length < maxVal) && !key.contains 0 && !value.contains 0 &&
    prev.all (fun p => decide (p < key))

/-- Every hint passes `mpiHintValid` against its predecessor. -/
def hintsValid (maxKey maxVal : ℕ) (hints : List (Bytes × Bytes)) : Prop :=
  ∀ i (hi : i < hints.length),
    mpiHintValid maxKey maxVal (if i = 0 then none else some (hints[i - 1]'(by omega)).1)
      (hints[i]'hi).1 (hints[i]'hi).2 = true

private instance options_listLtTrans :
    Trans (fun a b : Bytes => a < b) (fun a b : Bytes => a < b) (fun a b : Bytes => a < b) :=
  ⟨List.lt_trans⟩

theorem hintsValid_strict_order {maxKey maxVal : ℕ} {hints : List (Bytes × Bytes)}
    (valid : hintsValid maxKey maxVal hints) :
    (hints.map Prod.fst).Pairwise (· < ·) ∧ (hints.map Prod.fst).Nodup := by
  have hp : (hints.map Prod.fst).Pairwise (· < ·) := by
    refine List.isChain_iff_pairwise.mp (List.isChain_iff_getElem.mpr fun i hi => ?_)
    simp only [List.length_map] at hi
    have h := valid (i + 1) hi
    simp only [mpiHintValid, Bool.and_eq_true, Nat.add_one_ne_zero, ↓reduceIte,
      Option.all_some, decide_eq_true_eq] at h
    simpa using h.2
  exact ⟨hp, hp.imp fun {a b} (h : a < b) (heq : a = b) => List.lt_irrefl b (heq ▸ h)⟩

/-! ## Named MPI catalogs -/

/-- Six header words, the name, and one word per axis. -/
def catalogEntryBytes (nameLen spatial extraRank : ℕ) : ℕ :=
  48 + nameLen + 8 * (spatial + extraRank)

open private PencilSpec.Algorithm.IoSession.NamedScan.words
  PencilSpec.Algorithm.IoSession.NamedScan.put from PencilSpec.Algorithm.IoSession.NamedScan

private theorem catalog_put_length (n x : ℕ) :
    (PencilSpec.Algorithm.IoSession.NamedScan.put n x).length = n := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => simp [PencilSpec.Algorithm.IoSession.NamedScan.put, ih]

private theorem catalog_words_length (xs : List ℕ) :
    (PencilSpec.Algorithm.IoSession.NamedScan.words xs).length = 8 * xs.length := by
  rw [show PencilSpec.Algorithm.IoSession.NamedScan.words xs =
    xs.flatMap (PencilSpec.Algorithm.IoSession.NamedScan.put 8) from rfl]
  simp [List.length_flatMap, catalog_put_length, List.map_const']
  ring

theorem wire_length (r : NamedScan.Record) :
    (NamedScan.wire r).length =
      catalogEntryBytes r.fields.name.length r.fields.global.length r.fields.extra.length := by
  simp [NamedScan.wire, catalog_words_length, NamedScan.headerWords, catalogEntryBytes]
  ring

theorem encodeCatalog_ok_iff (rs : List NamedScan.Record)
    (fits : ∀ r ∈ rs, NamedScan.Encodable r) :
    (∃ bytes, NamedScan.encodeCatalog rs = .ok bytes) ↔
      (rs.map fun r => catalogEntryBytes r.fields.name.length r.fields.global.length
        r.fields.extra.length).sum ≤ NamedScan.wordMax := by
  have len : (rs.flatMap NamedScan.wire).length = (rs.map fun r => catalogEntryBytes
      r.fields.name.length r.fields.global.length r.fields.extra.length).sum := by
    simp [List.length_flatMap, wire_length]
  unfold NamedScan.encodeCatalog
  dsimp only
  rw [len]
  split_ifs with h
  · simp [h.2]
  · simp only [exists_false, false_iff]
    exact fun le => h ⟨fits, le⟩

/-! ## Named MPI failure statuses -/

inductive NamedStatusTag where
  | unsupportedScalar (code : ℕ)
  | containerHeader | containerSize | recordLimit | metadataRead | allocation
  | dimensionsAllocation | indexAllocation | catalogBytes | catalogEncoding
  deriving DecidableEq

/-- `named_mpi.rs` writes an unsupported scalar as bit 32 with the code in the low 32 bits and
every other failure as `1..=9`. -/
def encodeNamedStatus : NamedStatusTag → ℕ
  | .unsupportedScalar code => (1 <<< 32) ||| code
  | .containerHeader => 1
  | .containerSize => 2
  | .recordLimit => 3
  | .metadataRead => 4
  | .allocation => 5
  | .dimensionsAllocation => 6
  | .indexAllocation => 7
  | .catalogBytes => 8
  | .catalogEncoding => 9

/-- `named_mpi.rs::failure_status`: bit 32 marks an unsupported scalar whatever bits 33 and up
hold; otherwise only `1..=9` are failures. -/
def decodeNamedStatus (status : ℕ) : Option NamedStatusTag :=
  if status &&& (1 <<< 32) = 1 <<< 32 then some (.unsupportedScalar (status &&& (2 ^ 32 - 1)))
  else match status with
    | 1 => some .containerHeader
    | 2 => some .containerSize
    | 3 => some .recordLimit
    | 4 => some .metadataRead
    | 5 => some .allocation
    | 6 => some .dimensionsAllocation
    | 7 => some .indexAllocation
    | 8 => some .catalogBytes
    | 9 => some .catalogEncoding
    | _ => none

/-- The image of `encodeNamedStatus` on codes below `2^32`. -/
def CanonicalNamedStatus (status : ℕ) : Prop :=
  (1 ≤ status ∧ status ≤ 9) ∨ ∃ code < 2 ^ 32, status = (1 <<< 32) ||| code

def NamedStatusTag.CodeFits : NamedStatusTag → Prop
  | .unsupportedScalar code => code < 2 ^ 32
  | _ => True

private theorem catalog_and_bit (code : ℕ) :
    ((1 <<< 32) ||| code) &&& (1 <<< 32) = 1 <<< 32 := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and, Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow]
  by_cases hi : 32 = i
  · simp [hi]
  · simp [hi]

private theorem catalog_low_bits (code : ℕ) (h : code < 2 ^ 32) :
    ((1 <<< 32) ||| code) &&& (2 ^ 32 - 1) = code := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_mod_two_pow, Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow]
  by_cases hi : i < 32
  · simp [hi, show 32 ≠ i by omega]
  · simp [hi, Nat.testBit_lt_two_pow (lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide)
      (not_lt.mp hi)))]

theorem decodeNamedStatus_encodeNamedStatus (tag : NamedStatusTag) (fits : tag.CodeFits) :
    decodeNamedStatus (encodeNamedStatus tag) = some tag := by
  cases tag with
  | unsupportedScalar code =>
    simp only [NamedStatusTag.CodeFits] at fits
    simp only [encodeNamedStatus, decodeNamedStatus, catalog_and_bit code, ite_true,
      catalog_low_bits code fits]
  | _ => decide

theorem encodeNamedStatus_canonical (tag : NamedStatusTag) (fits : tag.CodeFits) :
    CanonicalNamedStatus (encodeNamedStatus tag) := by
  cases tag with
  | unsupportedScalar code => exact .inr ⟨code, fits, rfl⟩
  | _ => left; decide

theorem encodeNamedStatus_decodeNamedStatus (status : ℕ) (canonical : CanonicalNamedStatus status) :
    (decodeNamedStatus status).map encodeNamedStatus = some status := by
  rcases canonical with ⟨_, _⟩ | ⟨code, fits, rfl⟩
  · interval_cases status <;> decide
  · have := decodeNamedStatus_encodeNamedStatus (.unsupportedScalar code) fits
    simp only [encodeNamedStatus] at this
    rw [this]
    rfl

/-- Only the low 32 bits and bit 32 decide an unsupported scalar status. -/
theorem decodeNamedStatus_upper_bits (status : ℕ) (h : status &&& (1 <<< 32) = 1 <<< 32) :
    decodeNamedStatus status = some (.unsupportedScalar (status % 2 ^ 32)) := by
  simp only [decodeNamedStatus, h, ite_true, Nat.and_two_pow_sub_one_eq_mod]

/-- `NamedScan.ScanStatus` represents the container header, record limit, metadata read,
catalog bytes and unsupported scalar failures. The container size, allocation, dimensions
allocation, index allocation and catalog encoding failures are allocator and size failures
outside it. -/
def namedStatusToScanStatus : NamedStatusTag → Option NamedScan.ScanStatus
  | .unsupportedScalar code => some (.unsupportedScalar code)
  | .containerHeader => some .containerHeader
  | .recordLimit => some .recordLimit
  | .metadataRead => some .metadataRead
  | .catalogBytes => some .catalogBytes
  | .containerSize | .allocation | .dimensionsAllocation | .indexAllocation | .catalogEncoding =>
    none

end PencilSpec.Algorithm.IoControls
