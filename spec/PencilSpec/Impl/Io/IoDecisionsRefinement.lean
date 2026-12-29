import Aeneas
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoSession.ScanContracts
import PencilSpec.Algorithm.Io.NamedCollections
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.IndexDecodeKernel
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.RawMpiRefinement
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon

/-!
# Refinements of the small I/O decisions (#445, PR 5)

Each `*_final` theorem states the result of the extracted kernels that a production entry calls
for one `Algorithm.Io` declaration, on every input: the commit-marker check, the HDF5 retired
scalar check, the canonical and logical dims, the collection compatibility scan, the named catalog
chunk count and writer product, the session id, entry, finish and append checks, and the raw
big-endian staging. A wrapper `match` from a kernel enum to a public error is written out as a Lean
function next to its theorem.
-/

namespace PencilSpec.Impl.Io.IoDecisionsRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io

/-! ## Commit marker -/

/-- The wrapper match on a commit state: `accept_commit` returns `Ok`, `IncompleteFile` and
`InvalidFile`, `v1_check_identity` returns `Ok`, `Incomplete` and `Invalid("commit marker")`. -/
def acceptOf : SchemaKernel.CommitStateKernel → HeaderDecisions.Check
  | .Complete => .ok ()
  | .Incomplete => .error (.failed .incompleteFile)
  | .Invalid => .error (.failed .invalidFile)

private theorem acceptCommit_of_state (commit : Std.U64) :
    ∃ s, SchemaKernel.commit_state commit = ok s ∧
      HeaderDecisions.acceptCommit commit.val = acceptOf s := by
  obtain ⟨s, hs, hm⟩ := SchemaKernelRefinement.commit_state_refines_commitState commit
  refine ⟨s, hs, ?_⟩
  unfold HeaderDecisions.acceptCommit
  rw [← hm]
  cases s <;> rfl

/-- `hdf5_schema::accept_commit` (serial and parallel HDF5) is `HeaderDecisions.acceptCommit` of
the stored commit word. -/
theorem acceptCommit_hdf5_final (commit : Std.U64) :
    ∃ s, SchemaKernel.commit_state commit = ok s ∧
      HeaderDecisions.acceptCommit commit.val = acceptOf s :=
  acceptCommit_of_state commit

/-- The commit branch of `mpi_io::v1_check_identity`: the little-endian word at byte 24 of the
v1 prefix, classified by `commit_state`. -/
theorem acceptCommit_v1_final (pfx : Array Std.U8 96#usize) :
    ∃ w s, MpiProtocolKernel.read_v1_commit_word pfx = ok w ∧
      w.val = IoCommon.wordAt pfx.val 24 ∧ SchemaKernel.commit_state w = ok s ∧
      HeaderDecisions.acceptCommit w.val = acceptOf s := by
  obtain ⟨w, hw, hv⟩ := MpiProtocolKernelRefinement.read_v1_commit_word_spec pfx
  obtain ⟨s, hs, ha⟩ := acceptCommit_of_state w
  exact ⟨w, s, hw, hv, hs, ha⟩

/-! ## HDF5 retired scalars -/

private theorem check_retired_scalar_eq (version : Slice Std.U64) (retired : Bool) :
    SerialLayoutKernel.check_retired_scalar version retired = ok (match version.val with
      | [v] => if v.val = 4 ∧ retired = true then .Err .RetiredScalar else .Ok (v.val == 4)
      | _ => .Ok false) := by
  have h4 : SerialLayoutKernel.FORMAT_VERSION.val = 4 := by
    unfold SerialLayoutKernel.FORMAT_VERSION; rfl
  unfold SerialLayoutKernel.check_retired_scalar
  rcases hv : version.val with _ | ⟨v, _ | ⟨b, rest⟩⟩
  · have hlen : ¬ Slice.len version = 1#usize := by
      intro h; have := congrArg UScalar.val h; simp [hv] at this
    simp [hlen]
  · have hlen : Slice.len version = 1#usize := UScalar.eq_of_val_eq (by simp [hv])
    have hidx : Slice.index_usize version 0#usize = ok v := by
      rw [slice_index_ok version 0#usize (by simp [hv])]; simp [hv]
    have hv4 : (v = SerialLayoutKernel.FORMAT_VERSION) ↔ v.val = 4 := by
      rw [u64_eq_iff, h4]
    simp only [hlen, ↓reduceIte, hidx, bind_ok]
    by_cases h : v.val = 4 <;> cases retired <;> simp [hv4, h]
  · have hlen : ¬ Slice.len version = 1#usize := by
      intro h; have := congrArg UScalar.val h; simp [hv] at this
    simp [hlen]

/-- `Metadata::check_retired_scalar`: the stored version attribute and the retired table entry of
the stored type code give `IoFormat.hdf5Retired` (rejected with `UnsupportedScalar`), and otherwise
whether the version is the current one; a version attribute of another length is not current. -/
theorem hdf5Retired_final (version : Slice Std.U64) (code : Std.U64) :
    ∃ r k, FormatKernel.retired_scalar_width code = ok r ∧
      SerialLayoutKernel.check_retired_scalar version r.isSome = ok k ∧
      k = match version.val with
        | [v] => if IoFormat.hdf5Retired v.val code.val then .Err .RetiredScalar
            else .Ok (v.val == 4)
        | _ => .Ok false := by
  obtain ⟨-, r, -, hr, -, hrv, -⟩ := FormatKernelRefinement.scalar_tables_refines_public.1 code
  refine ⟨r, _, hr, check_retired_scalar_eq version r.isSome, ?_⟩
  have hs : r.isSome = (IoFormat.retired.lookup code.val).isSome := by
    rw [← hrv]; cases r <;> rfl
  split
  · simp only [IoFormat.hdf5Retired, Bool.and_eq_true, beq_iff_eq, hs]
  · rfl

/-! ## Canonical and logical dims -/

private theorem logical_rank_spec (a b : Std.Usize) :
    ∃ r, IndexDecodeKernel.logical_rank a b = ok r ∧
      IoCommon.resultVal (·.val) r = if a.val + b.val = 0 ∨ 1024 < a.val + b.val
        then .Err .RankLimit else .Ok (a.val + b.val) := by
  have hmax : IndexDecodeKernel.MAX_LOGICAL_RANK.val = 1024 := by
    unfold IndexDecodeKernel.MAX_LOGICAL_RANK; rfl
  have hge := usize_max_ge
  apply wp_spec_to_exists
  unfold IndexDecodeKernel.logical_rank
  wp_checked_add' hn | z hz hle
  · wp_ok (by rw [ite_eq_left (Or.inr (by omega))]; rfl)
  · by_cases h0 : a.val + b.val = 0
    · have : z = 0#usize := UScalar.eq_of_val_eq (by simp; omega)
      simp only [this, ↓reduceIte]
      wp_ok (by rw [ite_eq_left (Or.inl h0)]; rfl)
    · have hz0 : ¬ z = 0#usize := fun h => h0 (by rw [← hz, h]; rfl)
      simp only [hz0, ↓reduceIte]
      by_cases hbig : 1024 < a.val + b.val
      · have : z > IndexDecodeKernel.MAX_LOGICAL_RANK := by
          show IndexDecodeKernel.MAX_LOGICAL_RANK.val < z.val; omega
        simp only [this, ↓reduceIte]
        wp_ok (by rw [ite_eq_left (Or.inr hbig)]; rfl)
      · have : ¬ z > IndexDecodeKernel.MAX_LOGICAL_RANK := by
          show ¬ IndexDecodeKernel.MAX_LOGICAL_RANK.val < z.val; omega
        simp only [this, ↓reduceIte]
        wp_ok (by rw [ite_eq_right (by omega)]; simp [IoCommon.resultVal, hz])

private theorem concat_loop0_spec (first out : Slice Std.Usize)
    (h : first.val.length ≤ out.val.length) :
    IndexDecodeKernel.concat_dims_loop0 first out 0#usize ⦃ out' =>
      out'.val.length = out.val.length ∧ (vals out').take first.val.length = vals first ⦄ := by
  have hfm := Slice.length_ineq first
  wp_slice_loop' IndexDecodeKernel.concat_dims_loop0 body IndexDecodeKernel.concat_dims_loop0.body
    measure (fun st : Slice Std.Usize × Std.Usize => first.val.length - st.2.val)
    inv (fun st => st.1.val.length = out.val.length ∧ st.2.val ≤ first.val.length ∧
      (vals st.1).take st.2.val = (vals first).take st.2.val)
    as ⟨o, i⟩ ⟨hlen, hi, hpre⟩ if hlt | hge
  · have hlt' : i.val < first.val.length := hlt
    have hlo : i.val < o.val.length := by omega
    rw [slice_index_ok first i hlt', bind_ok, slice_update_ok o i _ hlo, bind_ok]
    wp_bind (add_one_val_spec i (by omega)) => i1 hi1
    refine (WP.spec_ok _).2 ?_
    dsimp only
    refine ⟨⟨by simp [Slice.set, hlen], by omega, ?_⟩, by omega⟩
    rw [hi1, vals_set, list_take_set _ _ _ (by simp; omega), hpre,
      vals_take_succ first i.val hlt']
  · have hge' : first.val.length ≤ i.val := hge
    have hie : i.val = first.val.length := by omega
    refine (WP.spec_ok _).2 ⟨hlen, ?_⟩
    rw [← hie, hpre, hie]
    exact vals_take_eq_self first (le_refl _)
  · exact ⟨rfl, by simp, by simp⟩

private theorem concat_loop1_spec (first second out : Slice Std.Usize)
    (h : out.val.length = first.val.length + second.val.length)
    (hpre : (vals out).take first.val.length = vals first) :
    IndexDecodeKernel.concat_dims_loop1 first second out 0#usize ⦃ out' =>
      vals out' = vals first ++ vals second ⦄ := by
  have hom := Slice.length_ineq out
  wp_slice_loop' IndexDecodeKernel.concat_dims_loop1 body IndexDecodeKernel.concat_dims_loop1.body
    measure (fun st : Slice Std.Usize × Std.Usize => second.val.length - st.2.val)
    inv (fun st => st.1.val.length = out.val.length ∧ st.2.val ≤ second.val.length ∧
      (vals st.1).take (first.val.length + st.2.val) = vals first ++ (vals second).take st.2.val)
    as ⟨o, j⟩ ⟨hlen, hj, hp⟩ if hlt | hge
  · have hlt' : j.val < second.val.length := hlt
    rw [slice_index_ok second j hlt', bind_ok]
    wp_bind (Usize.add_spec (x := Slice.len first) (y := j) (by simp; omega)) => k hk
    have hkv : k.val = first.val.length + j.val := by simpa using hk
    have hko : k.val < o.val.length := by omega
    rw [slice_update_ok o k _ hko, bind_ok]
    wp_bind (add_one_val_spec j (by omega)) => j1 hj1
    refine (WP.spec_ok _).2 ?_
    dsimp only
    refine ⟨⟨by simp [Slice.set, hlen], by omega, ?_⟩, by omega⟩
    rw [hj1, vals_set, hkv, ← Nat.add_assoc, list_take_set _ _ _ (by simp; omega), hp,
      vals_take_succ second j.val hlt', List.append_assoc]
  · have hge' : second.val.length ≤ j.val := hge
    have hje : j.val = second.val.length := by omega
    refine (WP.spec_ok _).2 ?_
    dsimp only
    rw [← vals_take_eq_self o (n := first.val.length + j.val) (by simp; omega), hp, hje,
      vals_take_eq_self second (le_refl _)]
  · exact ⟨rfl, by simp, by simpa using hpre⟩

private theorem concat_dims_spec (first second out : Slice Std.Usize)
    (h : out.val.length = first.val.length + second.val.length) :
    ∃ out', IndexDecodeKernel.concat_dims first second out = ok (.Ok (), out') ∧
      vals out' = vals first ++ vals second := by
  have hspec : IndexDecodeKernel.concat_dims first second out ⦃ v =>
      v.1 = .Ok () ∧ vals v.2 = vals first ++ vals second ⦄ := by
    unfold IndexDecodeKernel.concat_dims
    have hgt : ¬ Slice.len first > Slice.len out := by
      show ¬ (Slice.len out).val < (Slice.len first).val; simp; omega
    simp only [hgt, ↓reduceIte]
    wp_bind (Usize.sub_spec (x := Slice.len out) (y := Slice.len first) (by simp; omega)) => d hd
    have hdv : d.val = second.val.length := by simp at hd; omega
    have hne : (d != Slice.len second) = false := by
      simp [UScalar.eq_of_val_eq (hdv.trans (by simp) : d.val = (Slice.len second).val)]
    simp only [hne, Bool.false_eq_true, ↓reduceIte]
    wp_bind (concat_loop0_spec first out (by omega)) as o1 ⟨hl1, hp1⟩
    wp_bind (concat_loop1_spec first second o1 (by omega) hp1) => o2 ho2
    exact (WP.spec_ok _).2 ⟨rfl, ho2⟩
  obtain ⟨⟨r, out'⟩, hm, hr, hv⟩ := wp_spec_to_exists hspec
  subst hr
  exact ⟨out', hm, hv⟩

/-- `format::canonical_dims_with` through `format::dims_with(extra, spatial)`: `logical_rank`
rejects exactly the ranks `IoFormat.canonicalDimsWith` rejects; on an accepted rank, `concat_dims`
fills the `rank` zeroed words that `try_vec_zeroed` allocated with the canonical dims. -/
theorem canonicalDimsWith_final (extra spatial : Slice Std.Usize) :
    ∃ r, IndexDecodeKernel.logical_rank (Slice.len extra) (Slice.len spatial) = ok r ∧
      match r with
      | .Err _ => IoFormat.canonicalDimsWith (vals extra) (vals spatial) = none
      | .Ok rank => ∀ out : Slice Std.Usize, out.length = rank.val →
          ∃ out', IndexDecodeKernel.concat_dims extra spatial out = ok (.Ok (), out') ∧
            IoFormat.canonicalDimsWith (vals extra) (vals spatial) = some (vals out') := by
  obtain ⟨r, hr, hv⟩ := logical_rank_spec (Slice.len extra) (Slice.len spatial)
  refine ⟨r, hr, ?_⟩
  simp only [Slice.len_val] at hv
  unfold IoFormat.canonicalDimsWith
  simp only [vals_length]
  cases r with
  | Err e =>
    split_ifs at hv with hbad
    · exact ite_eq_left hbad
    · simp [IoCommon.resultVal] at hv
  | Ok rank =>
    split_ifs at hv with hbad
    · simp [IoCommon.resultVal] at hv
    · simp only [IoCommon.resultVal, core.result.Result.Ok.injEq] at hv
      intro out hout
      obtain ⟨out', hc, hvals⟩ := concat_dims_spec extra spatial out (by simp only [Slice.length] at *; omega)
      exact ⟨out', hc, by rw [ite_eq_right hbad, hvals]⟩

/-- `format::prepare_physical_decode_with` through `format::logical_dims_with` and
`format::dims_with(spatial, extra)`: the same rank check, and `concat_dims` writes the logical
`[spatial..., extra...]` dims that `IoFormat.logicalDims` rotates the canonical dims to. -/
theorem logicalDims_final (extra spatial : Slice Std.Usize) :
    ∃ r, IndexDecodeKernel.logical_rank (Slice.len spatial) (Slice.len extra) = ok r ∧
      match r with
      | .Err _ => IoFormat.logicalDims (vals extra) (vals spatial) = none
      | .Ok rank => ∀ out : Slice Std.Usize, out.length = rank.val →
          ∃ out', IndexDecodeKernel.concat_dims spatial extra out = ok (.Ok (), out') ∧
            IoFormat.logicalDims (vals extra) (vals spatial) = some (vals out') := by
  obtain ⟨r, hr, hv⟩ := logical_rank_spec (Slice.len spatial) (Slice.len extra)
  refine ⟨r, hr, ?_⟩
  simp only [Slice.len_val] at hv
  unfold IoFormat.logicalDims IoFormat.canonicalDimsWith
  simp only [vals_length]
  cases r with
  | Err e =>
    split_ifs at hv with hbad
    · rw [ite_eq_left (by omega)]; rfl
    · simp [IoCommon.resultVal] at hv
  | Ok rank =>
    split_ifs at hv with hbad
    · simp [IoCommon.resultVal] at hv
    · simp only [IoCommon.resultVal, core.result.Result.Ok.injEq] at hv
      intro out hout
      obtain ⟨out', hc, hvals⟩ := concat_dims_spec spatial extra out (by simp only [Slice.length] at *; omega)
      refine ⟨out', hc, ?_⟩
      rw [ite_eq_right (by omega), Option.map_some, show extra.length = (vals extra).length by simp,
        IoFormat.rotateLeft_canonicalDims, hvals]

/-! ## Collection compatibility -/

/-- `prepare_metadata`'s scan with `first_incompatible`: given that the wrapper's
`MemberCompatibility` instance answers member `i`'s comparison with member zero as `compatible i`
(the `callback` glue), the kernel returns `IoFormat.firstBad compatible`, `u64::MAX` included. -/
theorem firstBad_final {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : C)
    (count : Std.Usize) (compatible : Fin count.val → Bool)
    (hcall : ∀ (i : Std.Usize) (h : i.val < count.val),
      inst.compatible members i = ok (compatible ⟨i.val, h⟩)) :
    ∃ r, MpiProtocolKernel.first_incompatible inst members count = ok r ∧
      r.val = IoFormat.firstBad compatible := by
  have hcmax := usize_val_le_max count
  apply wp_spec_to_exists
  wp_usize_loop MpiProtocolKernel.first_incompatible MpiProtocolKernel.first_incompatible_loop
    body MpiProtocolKernel.first_incompatible_loop.body
    measure (fun i : Std.Usize => count.val - i.val)
    inv (fun i => i.val ≤ count.val ∧ ∀ k (hk : k < count.val), k < i.val → compatible ⟨k, hk⟩ = true)
    as i ⟨hi, hpre⟩ if hlt | hge
  · rw [hcall i hlt, bind_ok]
    cases hc : compatible ⟨i.val, hlt⟩
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hcast : (UScalar.cast .U64 i : Std.U64).val = i.val := cast_u64_val i
      simp only [lift, bind_ok, WP.spec_ok]
      rw [hcast]
      unfold IoFormat.firstBad
      have hidx : (List.finRange count.val).findIdx? (fun j => !compatible j) = some i.val := by
        rw [List.findIdx?_eq_some_iff_getElem]
        refine ⟨by simpa using hlt, by simp [hc], fun k hk => ?_⟩
        simpa using hpre k (by omega) hk
      rw [hidx]; rfl
    · simp only [↓reduceIte]
      wp_add_one i as i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      refine ⟨⟨by omega, fun k hk hki => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 (show k < i.val + 1 by omega) with hk' | hk'
      · exact hpre k hk hk'
      · subst hk'; exact hc
  · simp only [WP.spec_ok]
    unfold IoFormat.firstBad
    have hnone : (List.finRange count.val).findIdx? (fun j => !compatible j) = none := by
      rw [List.findIdx?_eq_none_iff]
      intro j _
      simpa using hpre j.val j.isLt (by omega)
    rw [hnone]
    simp [core.num.U64.MAX, U64.rMax]
  · exact ⟨by simp, fun k _ hk => absurd hk (by simp)⟩

/-! ## Named catalog -/

/-- `scan_file_bounded` broadcasts `catalog_chunk_count(catalog_len, chunk)` chunks:
`NamedScan.chunks` for a positive chunk size. -/
theorem chunks_final (len chunk : Std.Usize) (hchunk : 0 < chunk.val) :
    ∃ c, MpiProtocolKernel.catalog_chunk_count len chunk = ok c ∧
      c.val = IoSession.NamedScan.chunks len.val chunk.val := by
  apply wp_spec_to_exists
  unfold MpiProtocolKernel.catalog_chunk_count IoSession.NamedScan.chunks
  have hmax := usize_val_le_max len
  by_cases h0 : len.val = 0
  · have : len = 0#usize := UScalar.eq_of_val_eq (by simpa using h0)
    simp [this]
  · have : ¬ len = 0#usize := fun h => h0 (by rw [h]; rfl)
    simp only [this, ↓reduceIte, h0]
    wp_bind (Usize.sub_spec (x := len) (y := 1#usize) (by simp; omega)) => a ha
    wp_bind (Usize.div_spec a (y := chunk) (by omega)) => q hq
    have hq' : q.val = (len.val - 1) / chunk.val := by simp at ha hq; rw [hq, ha.1]
    have hle : q.val + 1 ≤ Usize.max := by
      rw [hq']
      have := Nat.div_le_self (len.val - 1) chunk.val
      omega
    apply WP.spec_mono (Usize.add_spec (x := q) (y := 1#usize) (by simpa using hle))
    intro c hc
    simp at hc
    rw [hc, hq']

private theorem checkedPrefixProduct_append (cap a : ℕ) (xs ys : List ℕ) :
    checkedPrefixProduct cap a (xs ++ ys) =
      (checkedPrefixProduct cap a xs).bind (fun b => checkedPrefixProduct cap b ys) := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, checkedPrefixProduct]
    split_ifs
    · exact ih _
    · rfl

private theorem checkedPrefixProduct_zero (cap : ℕ) (ds : List ℕ) :
    checkedPrefixProduct cap 0 ds = some 0 := by
  induction ds with
  | nil => rfl
  | cons d ds ih => simp [checkedPrefixProduct, ih]

private theorem checkedPrefixProduct_map_zero {cap a : ℕ} {ds : List ℕ} (h : 0 ∈ ds) :
    (checkedPrefixProduct cap a ds).map (fun _ => 0) = checkedPrefixProduct cap a ds := by
  induction ds generalizing a with
  | nil => simp at h
  | cons d ds ih =>
    simp only [checkedPrefixProduct]
    by_cases hd : d = 0
    · subst hd
      simp [checkedPrefixProduct_zero]
    · have : 0 ∈ ds := by simpa [Ne.symm hd] using h
      split_ifs
      · exact ih this
      · rfl

/-- A zero count from `elementCountImpl` means a zero extent. -/
private theorem zero_mem_of_count {cap : ℕ} {global extra : List ℕ} {g e : ℕ}
    (hg : some g = IoFormat.elementCountImpl cap global)
    (he : some e = IoFormat.elementCountImpl cap extra) (hz : g = 0 ∨ e = 0) :
    0 ∈ global ++ extra := by
  have key : ∀ {ds : List ℕ} {x : ℕ}, some x = IoFormat.elementCountImpl cap ds → x = 0 → 0 ∈ ds := by
    intro ds x hx h0
    by_contra hnz
    unfold IoFormat.elementCountImpl at hx
    rw [ite_eq_right hnz] at hx
    have hpos : 0 < ds.prod := List.prod_pos fun a ha => Nat.pos_of_ne_zero fun h => hnz (h ▸ ha)
    by_cases hc : 1 ≤ cap
    · rw [IoFormat.checkedPrefix_eq hc hnz] at hx
      split_ifs at hx with hle
      · simp at hx; omega
    · cases ds with
      | nil => simp at hpos; simp [checkedPrefixProduct] at hx; omega
      | cons d ds =>
        simp only [checkedPrefixProduct] at hx
        have hd : d ≠ 0 := fun h => hnz (h ▸ List.mem_cons_self)
        rw [ite_eq_right (by omega)] at hx
        cases hx
  rcases hz with hz | hz
  · exact List.mem_append_left _ (key hg hz)
  · exact List.mem_append_right _ (key he hz)

/-- `NamedScan.writerCheckedProduct` at the cap `cap` instead of `NamedScan.wordMax`. -/
def writerProductAt (cap : ℕ) (global extra : List ℕ) : Option ℕ := do
  let x ← IoFormat.elementCountImpl cap global
  let y ← IoFormat.elementCountImpl cap extra
  guard (x * y ≤ cap)
  if x * y = 0 then checkedPrefixProduct cap 1 (global ++ extra) else some (x * y)

/-- The value of a `writer_checked_product` result. -/
def writerVal : core.result.Result Std.Usize MpiProtocolKernel.WriterProductError → Option ℕ
  | .Ok n => some n.val
  | .Err _ => none

private theorem checked_product_spec (start : Std.Usize) (values : Slice Std.Usize) :
    ∃ r, MpiProtocolKernel.checked_product start values = ok r ∧
      r.map (·.val) = checkedPrefixProduct Usize.max start.val (vals values) := by
  apply wp_spec_to_exists
  unfold MpiProtocolKernel.checked_product
  exact IoCommon.checked_product_loop_spec values start

private theorem writer_checked_product_spec (global extra : Slice Std.Usize) (g e : Std.Usize) :
    ∃ r, MpiProtocolKernel.writer_checked_product global extra g e = ok r ∧
      writerVal r = (do
        guard (g.val * e.val ≤ Usize.max)
        if g.val * e.val = 0 then
          (checkedPrefixProduct Usize.max 1 (vals global ++ vals extra)).map fun _ => 0
        else some (g.val * e.val)) := by
  apply wp_spec_to_exists
  unfold MpiProtocolKernel.writer_checked_product
  wp_checked_mul' hn | z hz hle
  · wp_ok (by simp [writerVal, guard, not_le.2 hn])
  · by_cases h0 : g.val * e.val = 0
    · have hz0 : z = 0#usize := UScalar.eq_of_val_eq (by simp; omega)
      simp only [hz0, ↓reduceIte]
      obtain ⟨p, hp, hpv⟩ := checked_product_spec 1#usize global
      have h1 : (1#usize : Std.Usize).val = 1 := rfl
      rw [h1] at hpv
      rw [hp, bind_ok, checkedPrefixProduct_append]
      cases p with
      | none =>
        simp only [Option.map_none] at hpv
        dsimp only
        rw [bind_ok]
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        wp_ok (by simp [writerVal, guard, h0, ← hpv])
      | some p =>
        simp only [Option.map_some] at hpv
        obtain ⟨q, hq, hqv⟩ := checked_product_spec p extra
        dsimp only
        rw [hq, bind_ok]
        cases q with
        | none =>
          simp only [Option.map_none] at hqv
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          wp_ok (by simp [writerVal, guard, h0, ← hpv, ← hqv])
        | some q =>
          simp only [Option.map_some] at hqv
          simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
          wp_ok (by simp [writerVal, guard, h0, ← hpv, ← hqv])
    · have hz0 : ¬ z = 0#usize := fun h => h0 (by rw [← hz, h]; rfl)
      simp only [hz0, ↓reduceIte]
      wp_ok (by simp [writerVal, guard, hle, h0, hz])

/-- `named_mpi::record`'s payload element count: the two zero-first `element_count`s (their
overflow is `SizeLimit "element count"`), then `writer_checked_product` (`"global elements"`,
`"global element count"`) computes `writerProductAt usize::MAX`, which is
`NamedScan.writerCheckedProduct` on a 64-bit `usize`. -/
theorem writerCheckedProduct_final (global extra : Slice Std.Usize) :
    ∃ rg re, FormatKernel.element_count global = ok rg ∧ FormatKernel.element_count extra = ok re ∧
      (match rg, re with
       | .Ok g, .Ok e => ∃ r, MpiProtocolKernel.writer_checked_product global extra g e = ok r ∧
           writerVal r = writerProductAt Usize.max (vals global) (vals extra)
       | _, _ => writerProductAt Usize.max (vals global) (vals extra) = none) ∧
      (System.Platform.numBits = 64 → writerProductAt Usize.max (vals global) (vals extra) =
        IoSession.NamedScan.writerCheckedProduct (vals global) (vals extra)) := by
  obtain ⟨rg, hrg, hvg⟩ := wp_spec_to_exists (FormatKernelRefinement.element_count_spec global)
  obtain ⟨re, hre, hve⟩ := wp_spec_to_exists (FormatKernelRefinement.element_count_spec extra)
  refine ⟨rg, re, hrg, hre, ?_, fun h64 => ?_⟩
  · unfold writerProductAt
    cases rg with
    | Err _ =>
      simp only [FormatKernelRefinement.okVal] at hvg
      simp [vals, ← hvg]
    | Ok g =>
      simp only [FormatKernelRefinement.okVal] at hvg
      cases re with
      | Err _ =>
        simp only [FormatKernelRefinement.okVal] at hve
        simp [vals, ← hvg, ← hve]
      | Ok e =>
        simp only [FormatKernelRefinement.okVal] at hve
        obtain ⟨r, hr, hv⟩ := writer_checked_product_spec global extra g e
        refine ⟨r, hr, ?_⟩
        rw [hv]
        have hzero : g.val = 0 ∨ e.val = 0 →
            (checkedPrefixProduct Usize.max 1 (vals global ++ vals extra)).map (fun _ => 0) =
              checkedPrefixProduct Usize.max 1 (vals global ++ vals extra) := fun hz =>
          checkedPrefixProduct_map_zero (zero_mem_of_count hvg hve hz)
        simp only [vals] at hzero
        simp [vals, ← hvg, ← hve]
        congr 1
        funext _
        split_ifs with hz
        · exact hzero hz
        · rfl
  · have : Usize.max = IoSession.NamedScan.wordMax := by
      simp [Usize.max, Usize.numBits, h64, IoSession.NamedScan.wordMax]
    rw [this]; rfl

/-! ## Sessions -/

/-- `session_id::next_session_id`: root advances the counter with `next_session_counter` through
`AtomicU64::try_update`, which yields the previous counter when the kernel returns `Some` and `0`
otherwise, and every rank decodes the broadcast word with `agreed_session_id`. -/
theorem nextSessionId_final (counter : Std.U64) :
    ∃ next id, MpiProtocolKernel.next_session_counter counter = ok next ∧
      MpiProtocolKernel.agreed_session_id (if next.isSome then counter else 0#u64) = ok id ∧
      id.map (·.val) = IoSession.Protocol.nextSessionId counter.val := by
  have hc := U64.checked_add_bv_spec counter 1#u64
  unfold MpiProtocolKernel.next_session_counter MpiProtocolKernel.agreed_session_id
    IoSession.Protocol.nextSessionId
  have hmax : U64.max = IoSession.NamedScan.wordMax := by
    simp [U64.max, U64.numBits, IoSession.NamedScan.wordMax]
  cases ho : U64.checked_add counter 1#u64 with
  | none =>
    rw [ho] at hc
    refine ⟨none, none, rfl, by simp, ?_⟩
    simp at hc
    rw [ite_eq_right (by rw [← hmax]; omega)]; rfl
  | some z =>
    rw [ho] at hc
    obtain ⟨hle, -, -⟩ := hc
    simp at hle
    by_cases h0 : counter.val = 0
    · have : counter = 0#u64 := UScalar.eq_of_val_eq (by simpa using h0)
      refine ⟨some z, none, rfl, by simp [this], ?_⟩
      rw [ite_eq_right (by omega)]; rfl
    · have hne : ¬ counter = 0#u64 := fun h => h0 (by rw [h]; rfl)
      refine ⟨some z, some counter, rfl, by simp [hne], ?_⟩
      rw [ite_eq_left ⟨by omega, by rw [← hmax]; omega⟩]; rfl

/-- The MPI session's errors for each entry outcome (`MpiFileSession::begin`). -/
def mpiEntryError : MpiProtocolKernel.SessionEntry → Option IoSession.Protocol.ErrorClass
  | .Proceed => none
  | .Closed => some .closed
  | .Poisoned => some .poisoned

/-- The HDF5 session's error for each entry outcome (`Hdf5FileSession::entry_without_path`):
both rejections are `Invalid("closed or poisoned")`. -/
def hdf5EntryError : MpiProtocolKernel.SessionEntry → Option IoSession.Protocol.ErrorClass
  | .Proceed => none
  | .Closed | .Poisoned => some .closedOrPoisoned

/-- The session phase of a session whose resources are released (`closed`) or that is
`poisoned`; release wins, as in `close`. -/
def phaseOf {S : Type} (closed poisoned : Bool) (m : OpenMode) (s : S) : SessionPhase S :=
  if closed then .closed s else if poisoned then .poisoned s else .open_ m s

private theorem session_entry_eq (close closed poisoned : Bool) :
    MpiProtocolKernel.session_entry close closed poisoned = ok (if close then .Proceed
      else if closed then .Closed else if poisoned then .Poisoned else .Proceed) := by
  cases close <;> cases closed <;> cases poisoned <;> rfl

/-- `MpiFileSession::begin` after its agreement: `close` proceeds, any other operation gets
`IoSession.Protocol.entryError .mpi` of its phase. -/
theorem entryError_mpi_final {S : Type} (close closed poisoned : Bool) (m : OpenMode) (s : S) :
    ∃ e, MpiProtocolKernel.session_entry close closed poisoned = ok e ∧
      if close then e = .Proceed
      else mpiEntryError e = IoSession.Protocol.entryError .mpi (phaseOf closed poisoned m s) := by
  refine ⟨_, session_entry_eq close closed poisoned, ?_⟩
  cases close <;> cases closed <;> cases poisoned <;> rfl

/-- `Hdf5FileSession::entry_without_path` after its agreements: `close` (`0x708`) proceeds, any
other operation gets `IoSession.Protocol.entryError .hdf5` of its phase. -/
theorem entryError_hdf5_final {S : Type} (close closed poisoned : Bool) (m : OpenMode) (s : S) :
    ∃ e, MpiProtocolKernel.session_entry close closed poisoned = ok e ∧
      if close then e = .Proceed
      else hdf5EntryError e = IoSession.Protocol.entryError .hdf5 (phaseOf closed poisoned m s) := by
  refine ⟨_, session_entry_eq close closed poisoned, ?_⟩
  cases close <;> cases closed <;> cases poisoned <;> rfl

/-- `MpiFileSession::finish_operation` poisons the session exactly when
`IoSession.Protocol.Finish.poison` holds (the type-free and marker fields do not enter it). -/
theorem finishPoison_final (primary reset mutated typeFree marker : Bool) :
    MpiProtocolKernel.session_finish_poison primary reset mutated =
      ok (IoSession.Protocol.Finish.poison ⟨primary, reset, typeFree, mutated, marker⟩) := by
  cases primary <;> cases reset <;> cases mutated <;> rfl

/-- The rank outcome of each `record_commit_outcome` case in `finish_record_commit`. -/
def resultOf : MpiProtocolKernel.RecordCommitOutcome → IoSession.Protocol.RankOutcome
  | .Committed => .ok
  | .Primary => .error .primary
  | .Cleanup => .error .cleanup
  | .CommitUncertain => .error .commitUncertain

/-- `finish_record_commit` is `IoSession.Protocol.Finish.result` of a finish whose datatype was
freed (a failed `MPI_Type_free` aborts in `close_agreed` before it is reached). -/
theorem finishResult_final (primary cleanup marker mutated : Bool) :
    ∃ o, MpiProtocolKernel.record_commit_outcome primary cleanup marker = ok o ∧
      resultOf o = IoSession.Protocol.Finish.result ⟨primary, cleanup, false, mutated, marker⟩ := by
  cases primary <;> cases cleanup <;> cases marker <;> exact ⟨_, rfl, rfl⟩

/-! ## Append checks -/

/-- `named_mpi::ensure_complete_tail` is `ScanContracts.ensureCompleteTail` of `complete_tail`. -/
theorem ensureCompleteTail_final (tail size : Std.Usize) :
    ∃ b, MpiProtocolKernel.complete_tail tail size = ok b ∧
      IoSession.ScanContracts.ensureCompleteTail tail.val size.val =
        if b then none else some .invalidTail := by
  refine ⟨_, rfl, ?_⟩
  unfold IoSession.ScanContracts.ensureCompleteTail
  by_cases h : tail.val = size.val
  · simp [UScalar.eq_of_val_eq h]
  · have : ¬ tail = size := fun e => h (by rw [e])
    simp [h, this]

/-- The public error of each `check_append_target` rejection. -/
def appendErrorOf : MpiProtocolKernel.AppendTargetError → IoSession.ScanContracts.AppendError
  | .InvalidTail => .invalidTail
  | .DuplicateName => .duplicateName
  | .RecordLimit => .sizeLimit "session records"

private theorem any_name_matches_spec {N : Type} (inst : MpiProtocolKernel.RecordNames N) (names : N)
    (count : Std.Usize) (flags : Fin count.val → Bool)
    (hcall : ∀ (i : Std.Usize) (h : i.val < count.val), inst.matches names i = ok (flags ⟨i.val, h⟩)) :
    MpiProtocolKernel.any_name_matches inst names count = ok (decide (∃ i, flags i = true)) := by
  have hcmax := usize_val_le_max count
  apply eq_ok_of_spec
  wp_usize_loop MpiProtocolKernel.any_name_matches MpiProtocolKernel.any_name_matches_loop
    body MpiProtocolKernel.any_name_matches_loop.body
    measure (fun i : Std.Usize => count.val - i.val)
    inv (fun i => i.val ≤ count.val ∧ ∀ k (hk : k < count.val), k < i.val → flags ⟨k, hk⟩ = false)
    as i ⟨hi, hpre⟩ if hlt | hge
  · rw [hcall i hlt, bind_ok]
    cases hc : flags ⟨i.val, hlt⟩
    · simp only [Bool.false_eq_true, ↓reduceIte]
      wp_add_one i as i1 hi1
      apply (WP.spec_ok _).2
      dsimp only
      refine ⟨⟨by omega, fun k hk hki => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 (show k < i.val + 1 by omega) with hk' | hk'
      · exact hpre k hk hk'
      · subst hk'; exact hc
    · simp only [↓reduceIte, WP.spec_ok]
      exact (decide_eq_true ⟨_, hc⟩).symm
  · simp only [WP.spec_ok]
    refine (decide_eq_false ?_).symm
    rintro ⟨⟨k, hk⟩, hf⟩
    rw [hpre k hk (by omega)] at hf
    exact Bool.false_ne_true hf
  · exact ⟨by simp, fun k _ hk => absurd hk (by simp)⟩

/-- `named_mpi::check_append_target` (session writes pass `Some(MAX_RECORDS)`, one-shot appends
`None`): with the wrapper's `RecordNames` instance comparing record `i`'s name with the key (the
`callback` glue) over the scanned records, `check_append_target` returns
`ScanContracts.checkAppendTarget`. -/
theorem checkAppendTarget_final {N : Type} (inst : MpiProtocolKernel.RecordNames N) (names : N)
    (records : List IoSession.NamedScan.Record) (key : IoFormat.Bytes)
    (tail size count : Std.Usize) (max : Option Std.Usize) (hcount : count.val = records.length)
    (hname : ∀ (i : Std.Usize) (h : i.val < records.length),
      inst.matches names i = ok (records[i.val].fields.name == key)) :
    ∃ r, MpiProtocolKernel.check_append_target inst tail size names count max = ok r ∧
      (match r with
       | .Ok () => none
       | .Err e => some (appendErrorOf e)) =
        IoSession.ScanContracts.checkAppendTarget records tail.val size.val key
          (max.map (·.val)) := by
  have hany := any_name_matches_spec inst names count
    (fun i => records[i.val].fields.name == key) (fun i h => hname i (by omega))
  have hdup : decide (∃ i : Fin count.val, (records[i.val].fields.name == key) = true) =
      records.any (fun r => r.fields.name == key) := by
    rw [Bool.eq_iff_iff, decide_eq_true_eq, List.any_eq_true]
    constructor
    · rintro ⟨i, hi⟩; exact ⟨_, List.getElem_mem _, hi⟩
    · rintro ⟨r, hr, hn⟩
      obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hr
      exact ⟨⟨k, by omega⟩, hn⟩
  unfold MpiProtocolKernel.check_append_target IoSession.ScanContracts.checkAppendTarget
    IoSession.ScanContracts.ensureCompleteTail
  simp only [MpiProtocolKernel.complete_tail, bind_ok]
  by_cases ht : tail.val = size.val
  · simp only [UScalar.eq_of_val_eq ht, decide_true, ↓reduceIte, hany, bind_ok]
    rw [hdup]
    cases hd : records.any (fun r => r.fields.name == key)
    · simp only [Bool.false_eq_true, ↓reduceIte, Option.none_or]
      cases max with
      | none => exact ⟨_, rfl, by simp⟩
      | some mx =>
        by_cases hm : count = mx
        · refine ⟨.Err .RecordLimit, by simp [hm], ?_⟩
          simp [appendErrorOf, ← hcount, hm]
        · refine ⟨.Ok (), by simp [hm], ?_⟩
          have : ¬ records.length = mx.val := fun e => hm (UScalar.eq_of_val_eq (by omega))
          simp [this]
    · exact ⟨.Err .DuplicateName, by simp, by simp [appendErrorOf]⟩
  · have hne : ¬ tail = size := fun e => ht (by rw [e])
    refine ⟨.Err .InvalidTail, by simp [hne], ?_⟩
    simp [ht, appendErrorOf]

/-- The append branch of `named_mpi::write_named` (`check_append_target(scan_file(..), name,
None)`; a non-append write checks nothing): with the scanned records standing for the file's
entries and its tail (`file.tail` iff `tail ≠ size`), the kernel result is
`NamedCollections.MpiFile.checkTarget`, and the record limit cannot fail without a limit. -/
theorem mpiFileCheckTarget_final {α N : Type} (inst : MpiProtocolKernel.RecordNames N) (names : N)
    (file : NamedCollections.MpiFile α) (key : String) (tail size count : Std.Usize)
    (htail : file.tail = decide (tail.val ≠ size.val)) (hcount : count.val = file.entries.length)
    (hname : ∀ (i : Std.Usize) (h : i.val < file.entries.length),
      inst.matches names i = ok (file.entries[i.val].1 == key)) :
    NamedCollections.MpiFile.checkTarget file false key = .ok () ∧
    ∃ r, MpiProtocolKernel.check_append_target inst tail size names count none = ok r ∧
      match r with
      | .Ok () => NamedCollections.MpiFile.checkTarget file true key = .ok ()
      | .Err .InvalidTail => NamedCollections.MpiFile.checkTarget file true key = .error .invalidTail
      | .Err .DuplicateName =>
        NamedCollections.MpiFile.checkTarget file true key = .error .duplicateName
      | .Err .RecordLimit => False := by
  refine ⟨rfl, ?_⟩
  have hany := any_name_matches_spec inst names count
    (fun i => file.entries[i.val].1 == key) (fun i h => hname i (by omega))
  have hdup : decide (∃ i : Fin count.val, (file.entries[i.val].1 == key) = true) =
      file.entries.any (fun e => e.1 == key) := by
    rw [Bool.eq_iff_iff, decide_eq_true_eq, List.any_eq_true]
    constructor
    · rintro ⟨i, hi⟩; exact ⟨_, List.getElem_mem _, hi⟩
    · rintro ⟨e, he, hn⟩
      obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem he
      exact ⟨⟨k, by omega⟩, hn⟩
  unfold MpiProtocolKernel.check_append_target NamedCollections.MpiFile.checkTarget
  simp only [MpiProtocolKernel.complete_tail, bind_ok]
  by_cases ht : tail.val = size.val
  · have hft : file.tail = false := by simp [htail, ht]
    simp only [UScalar.eq_of_val_eq ht, decide_true, ↓reduceIte, hany, bind_ok]
    rw [hdup]
    cases hd : file.entries.any (fun e => e.1 == key)
    · exact ⟨_, rfl, by simp [hft]⟩
    · exact ⟨_, rfl, by simp [hft]⟩
  · have hne : ¬ tail = size := fun e => ht (by rw [e])
    have hft : file.tail = true := by simp [htail, ht]
    exact ⟨.Err .InvalidTail, by simp [hne], by simp [hft]⟩

/-! ## Raw staging -/

/-- `raw::read_raw_inner`'s staging with `stage_raw_payload`: a little-endian read keeps the bytes
(`IoChunkedRaw.rawStage .little`); a big-endian read rejects a zero or odd complex width and a
length that is not a multiple of the component width, leaving the bytes, and otherwise is
`IoChunkedRaw.rawStage .big` with `IoChunkedRaw.rawComponentWidth`. -/
theorem rawStage_final (bytes : Slice Std.U8) (big : Bool) (code : Std.U64) (width : Std.Usize) :
    ∃ r out, MpiProtocolKernel.stage_raw_payload bytes big code width = ok (r, out) ∧
      if big = false then r = .Ok () ∧
        out.val = IoChunkedRaw.rawStage .little (IoChunkedRaw.rawComponentWidth code.val width.val)
          bytes.val
      else if width.val = 0 ∨ ((code.val = 11 ∨ code.val = 12) ∧ width.val % 2 ≠ 0) then
        r = .Err .InvalidComponentWidth ∧ out = bytes
      else if bytes.length % IoChunkedRaw.rawComponentWidth code.val width.val ≠ 0 then
        r = .Err .LengthNotMultiple ∧ out = bytes
      else r = .Ok () ∧
        out.val = IoChunkedRaw.rawStage .big (IoChunkedRaw.rawComponentWidth code.val width.val)
          bytes.val := by
  unfold MpiProtocolKernel.stage_raw_payload
  cases big with
  | false => exact ⟨_, _, rfl, rfl, rfl⟩
  | true =>
    simp only [↓reduceIte, Bool.true_eq_false]
    obtain ⟨r, hr, hv⟩ := RawMpiRefinement.raw_component_width_spec code width
    rw [hr, bind_ok]
    split_ifs at hv with hbad
    · cases r with
      | Ok _ => simp [IoCommon.resultVal] at hv
      | Err e =>
        simp only [IoCommon.resultVal, core.result.Result.Err.injEq] at hv
        subst hv
        refine ⟨_, _, rfl, ?_⟩
        rw [ite_eq_left hbad]
        exact ⟨rfl, rfl⟩
    · cases r with
      | Err _ => simp [IoCommon.resultVal] at hv
      | Ok cw =>
        simp only [IoCommon.resultVal, core.result.Result.Ok.injEq] at hv
        obtain ⟨r2, out, hs, hsv⟩ :=
          RawMpiRefinement.swap_component_endianness_refines_reverseChunks bytes cw
        refine ⟨r2, out, hs, ?_⟩
        have hpos : cw.val ≠ 0 := by
          rw [hv]; unfold IoChunkedRaw.rawComponentWidth
          split_ifs with hc <;> omega
        rw [hv] at hpos hsv
        simp only [hpos, ↓reduceIte] at hsv
        rw [ite_eq_right hbad]
        exact hsv

end PencilSpec.Impl.Io.IoDecisionsRefinement
