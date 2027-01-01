import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.AgreementEntry
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.ScalarCodeKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.ScalarStatusRefinement
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.ChunkedRefinement
import PencilSpec.Impl.Io.ChunkedHeaderWords
import PencilSpec.Impl.Io.ChunkedHeaderRefinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement
import PencilSpec.Impl.Io.AgreementEntryRefinement
import PencilSpec.Impl.Io.V1ProtocolRefinement

/-!
# Chunked MPI scan and read protocols under `MpiSemantics` (#445, PR 11g)

Finals for the three chunked MPI protocol rows:
- `chunkedHeader_read_final` (`chunked.rs::scan`, `HeaderDecisions.ChunkedHeader.read`, `domain=all`)
- `chunkedScan_final` (`chunked.rs::scan`, `IoChunkedRaw.chunkedScan`, `domain=all`)
- `chunkedRead_final` (`chunked.rs::read_inner`, `IoChunkedRaw.chunkedRead`, `domain=all`)

Every final stages its kernel checks, `agree_local` / `agree_phase` / `agree_prepared` /
`root_read_broadcast` / `aggregate_cleanup_result` collectives, allocation gates, and byte
comparisons strictly in Rust execution order:
- `scan` runs with per-rank converted sizes `sizeOpt : Fin k → Option Std.Usize`, threads both
  `agree_local` gates (`chunked_validate_prefix` and `parse`), handles both observed short-file
  `< 96B` routes (prefix read failure → `CollectivePrecondition("chunked metadata read")`, and
  OMPIO zero-padded count=96 → `chunked_validate_prefix` failure → `InvalidFile`), feeds the
  actual `read_u64_le` + `usize::try_from` decoded words (including OOB and 32-bit overflow exits)
  into `chunked_header_geometry` and `chunked_header_table`, models the canonical-buffer
  `try_vec_zeroed` reservation inside `header`, and DERIVES `ChunkedFileView` (`framingOk`,
  `writer`, `marker`) directly from the header bytes (retaining `UnsupportedScalar { code }`).
- `read_inner` stages `view_header` (`checked_local_byte_count` + `header` + `agree_prepared`,
  binding exact read length `n = rrk.count * width` and offset `h.offset = rrk.offset`), composes
  `chunkedScan_final` directly, allows independent writer/reader spatial ranks `N_w` vs `N_r` and
  independent writer/reader partitions `partsOf_w` vs `partsOf_r`, exposes layout, rank, and
  cross-scalar mismatches (`CollectivePrecondition("chunked writer layout")`, `dst = before`), and
  models `post_cleanup_gate` (`aggregate_cleanup_result`) via `sem.allreduceMax` of failure bits
  after every `action` result (both `Ok` and `Err`).
-/

namespace PencilSpec.Impl.Io.ChunkedProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Algorithm.Io PencilSpec.Algorithm.Io.HeaderDecisions PencilSpec.Algorithm.Io.IoChunkedRaw
open PencilSpec.Algorithm.Io.Agreement (le64 le64_length)
open PencilSpec.Impl PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.ScalarStatusRefinement (widthU64 checkType_mpiV1_final)
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement (read_u64_le_spec checked_local_byte_count_spec)
open PencilSpec.Impl.Io.ChunkedRefinement (chunkedMagic toResult validatePrefixSpec
  parseScalarHeaderSpec parseRanksSpec headerGeometrySpec layoutValidSpec
  chunked_validate_prefix_refines_spec chunked_parse_scalar_header_refines_spec
  chunked_parse_ranks_refines_spec chunked_header_geometry_refines_algorithm)
open PencilSpec.Impl.Io.ChunkedHeaderWords (ValidRankSource rangeLens axisRange rangeWords recordsWords)
open PencilSpec.Impl.Io.ChunkedHeaderRefinement (headerWords identWords identWords_headerWords
  chunked_header_table_final geometry_facts)
open PencilSpec.Impl.Io.AgreementProtocolRefinement (wireU8 phase_final)
open PencilSpec.Impl.Io.AgreementEntryRefinement (preparationLocalOf preparationStateNat
  preparation_state_word_spec preparation_outcome_spec)

variable {k : ℕ} [NeZero k]

/-! ## 1. Helper lemmas: byte encoding, word-image injectivity, and phase/cleanup agreements -/

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

private lemma u8_ofNat_mod (n : ℕ) : (UInt8.ofNat (n % 256)).toNat = n % 256 := by
  change (n % 256) % 256 = n % 256
  exact Nat.mod_eq_of_lt (Nat.mod_lt n (by decide))

private lemma leValue_le64 {a : ℕ} (ha : a < 2 ^ 64) :
    leValue ((le64 a).map UInt8.toNat) = a := by
  simp only [le64, List.range_succ, List.range_zero, List.nil_append,
    List.map_cons, List.map_nil, List.cons_append, leValue, u8_ofNat_mod]
  omega

private lemma le64_inj {a b : ℕ} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) (h : le64 a = le64 b) :
    a = b := by
  have hval := congrArg (fun l : List UInt8 => leValue (l.map UInt8.toNat)) h
  rw [leValue_le64 ha, leValue_le64 hb] at hval
  exact hval

private lemma le64_of_u8_list (l : List UInt8) (hl : l.length = 8) :
    le64 (leValue (l.map UInt8.toNat)) = l := by
  match l, hl with
  | [b0, b1, b2, b3, b4, b5, b6, b7], _ =>
    have h0 := b0.toNat_lt; have h1 := b1.toNat_lt; have h2 := b2.toNat_lt; have h3 := b3.toNat_lt
    have h4 := b4.toNat_lt; have h5 := b5.toNat_lt; have h6 := b6.toNat_lt; have h7 := b7.toNat_lt
    simp only [le64, leValue, List.range_succ, List.range_zero, List.nil_append,
      List.map_cons, List.map_nil, List.cons_append, List.cons.injEq, and_true]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      apply UInt8.toNat_inj.mp <;> rw [u8_ofNat_mod] <;> omega

private lemma flatten_le64_inj :
    ∀ {W₁ W₂ : List ℕ},
      (∀ w ∈ W₁, w < 2 ^ 64) → (∀ w ∈ W₂, w < 2 ^ 64) →
      (W₁.map le64).flatten = (W₂.map le64).flatten → W₁ = W₂
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h => by simp [le64] at h
  | _ :: _, [], _, _, h => by simp [le64] at h
  | a :: xs, b :: ys, h1, h2, h => by
    simp only [List.map_cons, List.flatten_cons] at h
    obtain ⟨hab, hrest⟩ := List.append_inj h (by rw [le64_length, le64_length])
    have heq := le64_inj (h1 a (List.mem_cons_self ..)) (h2 b (List.mem_cons_self ..)) hab
    rw [heq, flatten_le64_inj (fun w hw => h1 w (List.mem_cons_of_mem _ hw))
      (fun w hw => h2 w (List.mem_cons_of_mem _ hw)) hrest]

private lemma flatten_le64_length (W : List ℕ) : ((W.map le64).flatten).length = 8 * W.length := by
  induction W with
  | nil => rfl
  | cons w W ih => simp only [List.map_cons, List.flatten_cons, List.length_append, le64_length,
      ih, List.length_cons]; ring

private lemma flatten_le64_get_word (W : List ℕ) (i : ℕ) (hi : i < W.length) :
    (((W.map le64).flatten).drop (8 * i)).take 8 = le64 W[i]! := by
  induction W generalizing i with
  | nil => simp at hi
  | cons w ws ih =>
    cases i with
    | zero =>
      simp only [Nat.mul_zero, List.drop_zero, List.map_cons, List.flatten_cons,
        List.getElem!_cons_zero]
      exact List.take_left' (le64_length w)
    | succ i =>
      simp only [List.map_cons, List.flatten_cons, List.getElem!_cons_succ]
      rw [show 8 * (i + 1) = (le64 w).length + 8 * i by rw [le64_length]; ring,
        List.drop_append, List.drop_of_length_le (Nat.le_add_right _ _), List.nil_append,
        Nat.add_sub_cancel_left]
      exact ih i (by simpa using hi)

private lemma flatten_le64_commit_word (W : List ℕ) (h12 : 12 ≤ W.length) (h10 : W[10]! = 1) :
    (((W.map le64).flatten).drop 80).take 8 = le64 1 := by
  have := flatten_le64_get_word W 10 (by omega)
  simpa [h10] using this

private lemma u8_take8_map_eq_wordAt_bytes (bs : List Std.U8) (off : ℕ) (hle : off + 8 ≤ bs.length) :
    (((bs.map fun b => UInt8.ofNat b.val).drop off).take 8).map UInt8.toNat =
      (List.range 8).map fun k => (bs[off + k]!).val := by
  apply List.ext_getElem
  · simp; omega
  · intro k hk1 hk2
    have hk : k < 8 := by simpa using hk2
    have hlt : off + k < bs.length := by omega
    simp only [List.getElem_map, List.getElem_take, List.getElem_drop, List.getElem_range]
    have hget : bs[off + k]! = bs[off + k]'hlt := by
      simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hlt]
    rw [hget]
    have hb := (bs[off + k]'hlt).hBounds
    change (bs[off + k]'hlt).val % 256 = (bs[off + k]'hlt).val
    exact Nat.mod_eq_of_lt (by simpa using hb)

private lemma chunked_marker_word_iff (hdr : Slice Std.U8) (h88 : 88 ≤ hdr.val.length) :
    ((toBytes hdr).drop 80).take 8 = le64 1 ↔ wordAt hdr.val 80 = 1 := by
  have hchLen : (((toBytes hdr).drop 80).take 8).length = 8 := by
    rw [List.length_take, List.length_drop, toBytes_length]
    change min 8 (hdr.val.length - 80) = 8; omega
  have hval : leValue ((((toBytes hdr).drop 80).take 8).map UInt8.toNat) = wordAt hdr.val 80 := by
    unfold toBytes wordAt
    rw [u8_take8_map_eq_wordAt_bytes hdr.val 80 (by omega)]
  constructor
  · intro h; rw [← hval, h]; exact leValue_le64 (by decide)
  · intro h; rw [← h, ← hval]; exact (le64_of_u8_list _ hchLen).symm

private lemma cast_layout_grid {n₁ n₂ m₁ m₂ k : ℕ} (hn : n₁ = n₂) (hm : m₁ = m₂)
    (L : ChunkedLayout n₁ m₁ k) :
    List.ofFn (hn ▸ hm ▸ L).grid = List.ofFn L.grid := by
  subst hn hm; rfl

private lemma supported_lookup_pos {c w : ℕ} (h : supported.lookup c = some w) : 0 < w := by
  have go : ∀ l : List (ℕ × ℕ), (∀ p ∈ l, 0 < p.2) → l.lookup c = some w → 0 < w := by
    intro l hl
    induction l with
    | nil => simp
    | cons x xs ih =>
      simp only [List.lookup]
      split
      · intro h'; injection h' with h'; subst h'; exact hl x (List.mem_cons_self ..)
      · exact ih (fun p hp => hl p (List.mem_cons_of_mem _ hp))
  exact go supported (by decide) h

omit [NeZero k] in
private lemma chunkedScan_ne_none_eq_invalid {N M : ℕ} (f : ChunkedFileView N M k)
    (commGrid : Fin M → ℕ) (commRankCoord : Fin k → Fin M → ℕ)
    (hsz : 96 ≤ f.available) (hne : chunkedScan f commGrid commRankCoord ≠ none) :
    chunkedScan f commGrid commRankCoord = some Failure.invalidFile := by
  unfold chunkedScan at hne ⊢
  have hnotlt : ¬ f.available < PublicChunkedPrefixBytes := by
    change ¬ f.available < 96; omega
  simp only [hnotlt, ↓reduceIte] at hne ⊢
  split_ifs at hne ⊢ <;> first | exact absurd rfl hne | rfl

private lemma bytes_eq_flatten_le64_iff (bs : List Std.U8) (W : List ℕ)
    (hW : ∀ w ∈ W, w < 2 ^ 64) :
    (bs.map fun b => UInt8.ofNat b.val) = (W.map le64).flatten ↔
      bs.length = 8 * W.length ∧ ∀ i < W.length, wordAt bs (8 * i) = W[i]! := by
  set ubs := bs.map fun b => UInt8.ofNat b.val
  have huLen : ubs.length = bs.length := by simp [ubs]
  have hwordChunk : ∀ i, 8 * i + 8 ≤ bs.length →
      (ubs.drop (8 * i)).take 8 = le64 (wordAt bs (8 * i)) := by
    intro i hle
    have hchLen : ((ubs.drop (8 * i)).take 8).length = 8 := by
      rw [List.length_take, List.length_drop, huLen]; omega
    have hval : leValue (((ubs.drop (8 * i)).take 8).map UInt8.toNat) = wordAt bs (8 * i) := by
      unfold wordAt; rw [u8_take8_map_eq_wordAt_bytes bs (8 * i) hle]
    rw [← hval, le64_of_u8_list _ hchLen]
  constructor
  · intro heq
    have hlen : bs.length = 8 * W.length := by
      have := congrArg List.length heq
      rw [huLen, flatten_le64_length] at this; exact this
    refine ⟨hlen, fun i hi => ?_⟩
    have hch := congrArg (fun l => (l.drop (8 * i)).take 8) heq
    rw [hwordChunk i (by omega), flatten_le64_get_word W i hi] at hch
    have hwi : W[i]! < 2 ^ 64 := by
      rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
      exact hW _ (List.getElem_mem hi)
    have hwa : wordAt bs (8 * i) < 2 ^ 64 := by
      have h8len : ((ubs.drop (8 * i)).take 8).length = 8 := by
        rw [List.length_take, List.length_drop, huLen]; omega
      have h1 : wordAt bs (8 * i) = leValue (((ubs.drop (8 * i)).take 8).map UInt8.toNat) := by
        unfold wordAt; rw [u8_take8_map_eq_wordAt_bytes bs (8 * i) (by omega)]
      rw [h1]
      match h8 : (ubs.drop (8 * i)).take 8, h8len with
      | [b0, b1, b2, b3, b4, b5, b6, b7], _ =>
        have := b0.toNat_lt; have := b1.toNat_lt; have := b2.toNat_lt; have := b3.toNat_lt
        have := b4.toNat_lt; have := b5.toNat_lt; have := b6.toNat_lt; have := b7.toNat_lt
        simp [leValue]; omega
    exact le64_inj hwa hwi hch
  · rintro ⟨hlen, hwords⟩
    have htotLen : ubs.length = ((W.map le64).flatten).length := by
      rw [huLen, flatten_le64_length, hlen]
    apply List.ext_getElem htotLen
    intro idx hi1 hi2
    have hq : idx / 8 < W.length := by rw [huLen, hlen] at hi1; omega
    have hr : idx % 8 < 8 := Nat.mod_lt idx (by decide)
    have hch : (ubs.drop (8 * (idx / 8))).take 8 =
        (((W.map le64).flatten).drop (8 * (idx / 8))).take 8 := by
      rw [hwordChunk (idx / 8) (by omega), hwords (idx / 8) hq, flatten_le64_get_word W (idx / 8) hq]
    have hget := congrArg (fun l => l[idx % 8]?) hch
    have hidx : 8 * (idx / 8) + idx % 8 = idx := by omega
    simp only [List.getElem?_take, hr, ↓reduceIte, List.getElem?_drop, hidx,
      List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2, Option.some.injEq] at hget
    exact hget

private lemma bytes_eq_iff_nonMarker_and_marker (canon file : List UInt8)
    (_h96 : 96 ≤ canon.length) (hmk : (canon.drop 80).take 8 = le64 1) :
    canon = file ↔
      (canon.length = file.length ∧
       canon.take 80 = file.take 80 ∧
       canon.drop 88 = file.drop 88) ∧
      (file.drop 80).take 8 = le64 1 := by
  constructor
  · intro h; subst h; exact ⟨⟨rfl, rfl, rfl⟩, hmk⟩
  · rintro ⟨⟨hlen, hpre, hsuf⟩, hfmk⟩
    apply List.ext_getElem hlen
    intro i hi1 hi2
    by_cases h1 : i < 80
    · have h := congrArg (fun l => l[i]?) hpre
      simpa [List.getElem?_take, h1, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using h
    · by_cases h2 : i < 88
      · have h := congrArg (fun l => l[i - 80]?) (hmk.trans hfmk.symm)
        have hlt : i - 80 < 8 := by omega
        have heq : 80 + (i - 80) = i := by omega
        simpa [List.getElem?_take, hlt, List.getElem?_drop, heq,
          List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using h
      · have h := congrArg (fun l => l[i - 88]?) hsuf
        have heq : 88 + (i - 88) = i := by omega
        simpa [List.getElem?_drop, heq,
          List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using h

private lemma wireU8_eq_map_toBytes (s : Slice Std.U8) :
    wireU8 s = (toBytes s).map fun b => (b.toNat : ℤ) := by
  unfold wireU8 toBytes
  rw [List.map_map]; congr 1; funext x; simp

private lemma wireU8_eq_iff_toBytes (a b : Slice Std.U8) :
    wireU8 a = wireU8 b ↔ toBytes a = toBytes b := by
  rw [wireU8_eq_map_toBytes, wireU8_eq_map_toBytes]
  exact (List.map_injective_iff.mpr fun x y h => UInt8.toNat_inj.mp (Int.ofNat.inj h)).eq_iff

private lemma toBytes_eq_iff_val (a b : Slice Std.U8) :
    toBytes a = toBytes b ↔ a.val = b.val := by
  unfold toBytes
  refine ⟨fun h => ?_, fun h => by rw [h]⟩
  have hlen : a.val.length = b.val.length := by have := congrArg List.length h; simpa using this
  apply List.ext_getElem hlen
  intro i hi1 hi2
  have hi := congrArg (fun l => l[i]?) h
  simp only [List.getElem?_map, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2,
    Option.map_some, Option.some.injEq] at hi
  apply UScalar.eq_of_val_eq
  have := congrArg UInt8.toNat hi
  simpa using this

private lemma phase_step (sem : MpiSemantics k) (flags : Fin k → Bool) (r : Fin k) :
    ∃ w : Fin k → Std.I32, (∀ s, phase_word (flags s) = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ (okB = true ↔ ∀ s, flags s = true) := by
  obtain ⟨w, hw, hrest⟩ := phase_final sem flags r
  exact ⟨w, hw, fun red hred => ⟨Agreement.phase flags, hrest red hred, Agreement.phase_iff flags⟩⟩

private lemma bcast_slice_val_eq (sem : MpiSemantics k) (root : Fin k) (len : ℕ)
    (src dst : Fin k → Slice Std.U8) (hlen : ∀ t, (src t).length = len)
    (hb : ∀ s, wireU8 (dst s) = sem.bcast root (fun t => wireU8 (src t)) s) :
    ∀ s, (dst s).val = (src root).val := by
  intro s
  have hl : ∀ t, (wireU8 (src t)).length = len := fun t => by
    rw [wireU8, List.length_map]; exact hlen t
  have h1 := hb s
  rw [sem.bcast_root len root _ hl s] at h1
  exact (toBytes_eq_iff_val _ _).mp ((wireU8_eq_iff_toBytes _ _).mp h1)

private lemma wordAt_take96 (pfx hdr : List Std.U8) (_hp : pfx.length = 96)
    (ht : hdr.take 96 = pfx) (off : ℕ) (hoff : off + 8 ≤ 96) :
    wordAt hdr off = wordAt pfx off := by
  unfold wordAt
  rw [← ht]
  congr 1
  apply List.map_congr_left
  intro i hi
  have hi8 : i < 8 := List.mem_range.mp hi
  have hlt : off + i < 96 := by omega
  simp [List.getElem!_eq_getElem?_getD, hlt]

private lemma allreduceMax_failbit (sem : MpiSemantics k) (failed : Fin k → Bool) (r : Fin k) :
    let out := sem.allreduceMax (fun s => [if failed s then (1 : ℤ) else 0]) r
    out = [if ∃ s, failed s = true then (1 : ℤ) else 0] := by
  intro out
  change sem.allreduceMax (fun s => [if failed s then (1 : ℤ) else 0]) r = _
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r]
  simp only [List.ofFn_succ, List.ofFn_zero, Fin.val_zero, List.getD_cons_zero, List.cons.injEq, and_true]
  by_cases h : ∃ s, failed s = true
  · rw [ite_eq_left h]
    obtain ⟨s₀, hs₀⟩ := h
    apply le_antisymm
    · exact Finset.sup'_le _ _ fun s _ => by cases failed s <;> decide
    · have hle := Finset.le_sup' (fun s => if failed s = true then (1 : ℤ) else 0) (Finset.mem_univ s₀)
      rw [hs₀] at hle
      exact hle
  · rw [ite_eq_right h]
    have hall : ∀ s, failed s = false := fun s =>
      Bool.eq_false_iff.mpr fun ht => h ⟨s, ht⟩
    have hfn : (fun s => if failed s = true then (1 : ℤ) else 0) = fun _ => 0 := by
      funext s; simp [hall s]
    rw [hfn]; simp

/-! ## 2. Separating writer/reader partitions and spatial ranks (`headerWords` congruence & injectivity) -/

private lemma rangeWords_congr (global decomp : List ℕ) (p1 p2 : ℕ → ℕ × ℕ)
    (h : ∀ j < decomp.length, p1 j = p2 j) :
    rangeWords global decomp p1 = rangeWords global decomp p2 := by
  unfold rangeWords
  apply List.flatMap_congr
  intro a _
  unfold axisRange
  by_cases hm : a ∈ decomp
  · simp only [hm, ↓reduceIte, h _ (List.idxOf_lt_length_of_mem hm)]
  · simp [hm]

private lemma recordsWords_congr (global decomp : List ℕ) (coordsOf : ℕ → List ℕ)
    (p1 p2 : ℕ → ℕ → ℕ × ℕ) (m : ℕ) (cnts offs : List ℕ)
    (h : ∀ rk < cnts.length, ∀ j < decomp.length, p1 rk j = p2 rk j) :
    recordsWords global decomp coordsOf p1 m cnts offs =
      recordsWords global decomp coordsOf p2 m cnts offs := by
  unfold recordsWords ChunkedHeaderWords.recordWords
  apply List.flatMap_congr
  intro rk hrk
  have hrlt : rk < cnts.length := List.mem_range.mp hrk
  rw [rangeWords_congr global decomp (p1 rk) (p2 rk) (h rk hrlt)]

private lemma headerWords_words_lt_u64 (code width : ℕ) (global extra grid decomp perm : List ℕ)
    (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ) (ranks headerLen endv : ℕ)
    (cnts : List ℕ)
    (hcode : code < 2 ^ 64) (hwidth : width < 2 ^ 64)
    (hlen : headerLen < 2 ^ 64) (hend : endv < 2 ^ 64)
    (hgl : global.length < 2 ^ 64) (hex : extra.length < 2 ^ 64) (hgr : grid.length < 2 ^ 64)
    (hrk : ranks < 2 ^ 64)
    (hg : ∀ x ∈ global, x < 2 ^ 64) (he : ∀ x ∈ extra, x < 2 ^ 64)
    (hgrid : ∀ x ∈ grid, x < 2 ^ 64) (hd : ∀ x ∈ decomp, x < 2 ^ 64)
    (hp : ∀ x ∈ perm, x < 2 ^ 64)
    (hc : ∀ r < ranks, ∀ x ∈ (coordsOf r).take decomp.length, x < 2 ^ 64)
    (hpart : ∀ r < ranks, ∀ j < decomp.length, (partsOf r j).1 < 2 ^ 64 ∧ (partsOf r j).2 < 2 ^ 64)
    (hcntLen : cnts.length = ranks)
    (hcntLe : ∀ c ∈ cnts, c < 2 ^ 64)
    (hfinal : chunkedFinalOffset headerLen width cnts = endv) :
    ∀ w ∈ headerWords code width global extra grid decomp perm coordsOf partsOf ranks headerLen endv cnts,
      w < 2 ^ 64 := by
  intro w hw
  unfold headerWords at hw
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hw
  rcases hw with (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) |
      hw | hw | hw | hw | hw | hw
  · decide
  · decide
  · exact hlen
  · exact hend
  · exact hcode
  · exact hwidth
  · exact hgl
  · exact hex
  · exact hgr
  · exact hrk
  · decide
  · decide
  · exact hg w hw
  · exact he w hw
  · exact hgrid w hw
  · exact hd w hw
  · exact hp w hw
  · unfold ChunkedHeaderWords.recordsWords ChunkedHeaderWords.recordWords at hw
    rw [List.mem_flatMap] at hw
    obtain ⟨r, hr, hwr⟩ := hw
    rw [List.mem_range, hcntLen] at hr
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hwr
    rcases hwr with (hcoord | hrange) | rfl | rfl
    · exact hc r hr w hcoord
    · unfold ChunkedHeaderWords.rangeWords at hrange
      rw [List.mem_flatMap] at hrange
      obtain ⟨a, ha, hwa⟩ := hrange
      rw [List.mem_range] at ha
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hwa
      unfold axisRange at hwa
      split_ifs at hwa with hmem
      · have hj : decomp.idxOf a < decomp.length := List.idxOf_lt_length_of_mem hmem
        rcases hwa with rfl | rfl
        · exact (hpart r hr _ hj).1
        · exact (hpart r hr _ hj).2
      · rcases hwa with rfl | rfl
        · simp
        · have : global[a]! = global[a]'ha := by
            simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem ha]
          rw [this]; exact hg _ (List.getElem_mem ha)
    · have : cnts[r]! = cnts[r]'(by omega) := by
        simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (show r < cnts.length by omega)]
      rw [this]; exact hcntLe _ (List.getElem_mem (by omega))
    · rw [chunkedRankOffsets_getElem headerLen width cnts r (by omega)]
      have htake : (cnts.take r).sum ≤ cnts.sum := by
        have e := List.sum_take_add_sum_drop cnts r; omega
      have hfe := chunkedFinalOffset_eq headerLen width cnts
      rw [hfinal] at hfe
      have hmul : (cnts.take r).sum * width ≤ cnts.sum * width := Nat.mul_le_mul_right width htake
      omega

/-- Two canonical chunked headers with DIFFERENT spatial ranks (`N₁ ≠ N₂`, e.g. rank-1 writer vs
rank-2 reader) ALWAYS have distinct byte images (`found.bytes ≠ h.bytes`), because word 6 stores
the spatial rank `N`. -/
theorem chunked_header_bytes_ne_of_rank_ne
    (code₁ width₁ code₂ width₂ : ℕ)
    (g₁ x₁ gr₁ d₁ p₁ g₂ x₂ gr₂ d₂ p₂ : List ℕ)
    (coords₁ coords₂ : ℕ → List ℕ) (parts₁ parts₂ : ℕ → ℕ → ℕ × ℕ)
    (ranks len₁ end₁ len₂ end₂ : ℕ) (cnts₁ cnts₂ : List ℕ)
    (hlt₁ : ∀ w ∈ headerWords code₁ width₁ g₁ x₁ gr₁ d₁ p₁ coords₁ parts₁ ranks len₁ end₁ cnts₁, w < 2 ^ 64)
    (hlt₂ : ∀ w ∈ headerWords code₂ width₂ g₂ x₂ gr₂ d₂ p₂ coords₂ parts₂ ranks len₂ end₂ cnts₂, w < 2 ^ 64)
    (hne : g₁.length ≠ g₂.length) :
    ((headerWords code₁ width₁ g₁ x₁ gr₁ d₁ p₁ coords₁ parts₁ ranks len₁ end₁ cnts₁).map le64).flatten ≠
      ((headerWords code₂ width₂ g₂ x₂ gr₂ d₂ p₂ coords₂ parts₂ ranks len₂ end₂ cnts₂).map le64).flatten := by
  intro hflat
  have hW := flatten_le64_inj hlt₁ hlt₂ hflat
  have h6 := congrArg (fun l => l[6]!) hW
  simp [headerWords] at h6
  exact hne h6

/-- Exact byte-equality characterization for two canonical chunked headers of the same spatial
rank `N` and grid rank `M` on the SAME communicator (`coordsOf`), with **INDEPENDENT** partition
callbacks `partsOf₁` and `partsOf₂` (e.g. writer `[4]` with `0..2` vs reader `[6]` with `0..3`):
byte equality holds iff `code₁ = code₂ ∧ width₁ = width₂ ∧ chunkedLayoutWords L₁ 1 = chunkedLayoutWords L₂ 1`. -/
theorem chunked_header_bytes_eq_iff_sep {N M ranks : ℕ}
    (code₁ width₁ code₂ width₂ : ℕ)
    (L₁ L₂ : ChunkedLayout N M ranks)
    (coordsOf : ℕ → List ℕ) (partsOf₁ partsOf₂ : ℕ → ℕ → ℕ × ℕ)
    (len₁ end₁ len₂ end₂ : ℕ) (cnts₁ cnts₂ : List ℕ)
    (hcode₁ : code₁ < 2 ^ 64) (hwidth₁ : width₁ < 2 ^ 64)
    (hcode₂ : code₂ < 2 ^ 64) (hwidth₂ : width₂ < 2 ^ 64)
    (hlen₁_lt : len₁ < 2 ^ 64) (hend₁_lt : end₁ < 2 ^ 64)
    (hlen₂_lt : len₂ < 2 ^ 64) (hend₂_lt : end₂ < 2 ^ 64)
    (hN_lt : N < 2 ^ 64) (hM_lt : M < 2 ^ 64) (hrk_lt : ranks < 2 ^ 64)
    (he₁_lt : L₁.extra.length < 2 ^ 64) (he₂_lt : L₂.extra.length < 2 ^ 64)
    (hgl₁ : ∀ x ∈ List.ofFn L₁.globalShape, x < 2 ^ 64)
    (hex₁ : ∀ x ∈ L₁.extra, x < 2 ^ 64)
    (hgr₁ : ∀ x ∈ List.ofFn L₁.grid, x < 2 ^ 64)
    (hd₁ : ∀ x ∈ List.ofFn (fun t => (L₁.decomp t : ℕ)), x < 2 ^ 64)
    (hp₁ : ∀ x ∈ List.ofFn (fun i => (L₁.perm i : ℕ)), x < 2 ^ 64)
    (hgl₂ : ∀ x ∈ List.ofFn L₂.globalShape, x < 2 ^ 64)
    (hex₂ : ∀ x ∈ L₂.extra, x < 2 ^ 64)
    (hgr₂ : ∀ x ∈ List.ofFn L₂.grid, x < 2 ^ 64)
    (hd₂ : ∀ x ∈ List.ofFn (fun t => (L₂.decomp t : ℕ)), x < 2 ^ 64)
    (hp₂ : ∀ x ∈ List.ofFn (fun i => (L₂.perm i : ℕ)), x < 2 ^ 64)
    (hc_len : ∀ r < ranks, (coordsOf r).length = M)
    (hc_lt : ∀ r < ranks, ∀ x ∈ (coordsOf r).take M, x < 2 ^ 64)
    (hc₁ : ∀ r : Fin ranks, List.ofFn (L₁.rankCoord r) = coordsOf r)
    (hc₂ : ∀ r : Fin ranks, List.ofFn (L₂.rankCoord r) = coordsOf r)
    (hpart₁ : ∀ r < ranks, ∀ j < M,
      partsOf₁ r j = (partStart (List.ofFn L₁.globalShape)[(List.ofFn fun t => (L₁.decomp t : ℕ))[j]!]!
          (List.ofFn L₁.grid)[j]! (coordsOf r)[j]!,
        partEnd (List.ofFn L₁.globalShape)[(List.ofFn fun t => (L₁.decomp t : ℕ))[j]!]!
          (List.ofFn L₁.grid)[j]! (coordsOf r)[j]!))
    (hpart₂ : ∀ r < ranks, ∀ j < M,
      partsOf₂ r j = (partStart (List.ofFn L₂.globalShape)[(List.ofFn fun t => (L₂.decomp t : ℕ))[j]!]!
          (List.ofFn L₂.grid)[j]! (coordsOf r)[j]!,
        partEnd (List.ofFn L₂.globalShape)[(List.ofFn fun t => (L₂.decomp t : ℕ))[j]!]!
          (List.ofFn L₂.grid)[j]! (coordsOf r)[j]!))
    (hpart₁_lt : ∀ r < ranks, ∀ j < M, (partsOf₁ r j).1 < 2 ^ 64 ∧ (partsOf₁ r j).2 < 2 ^ 64)
    (hpart₂_lt : ∀ r < ranks, ∀ j < M, (partsOf₂ r j).1 < 2 ^ 64 ∧ (partsOf₂ r j).2 < 2 ^ 64)
    (hcnts₁_def : cnts₁ = (List.range ranks).map fun r =>
      chunkedRankCount (List.ofFn L₁.globalShape) L₁.extra (List.ofFn L₁.grid)
        (List.ofFn fun t => (L₁.decomp t : ℕ)) (coordsOf r))
    (hcnts₂_def : cnts₂ = (List.range ranks).map fun r =>
      chunkedRankCount (List.ofFn L₂.globalShape) L₂.extra (List.ofFn L₂.grid)
        (List.ofFn fun t => (L₂.decomp t : ℕ)) (coordsOf r))
    (hcntLe₁ : ∀ c ∈ cnts₁, c < 2 ^ 64) (hcntLe₂ : ∀ c ∈ cnts₂, c < 2 ^ 64)
    (hlen₁_def : len₁ = chunkedHeaderBytes N L₁.extra.length M ranks)
    (hlen₂_def : len₂ = chunkedHeaderBytes N L₂.extra.length M ranks)
    (hend₁_def : chunkedFinalOffset len₁ width₁ cnts₁ = end₁)
    (hend₂_def : chunkedFinalOffset len₂ width₂ cnts₂ = end₂) :
    let W₁ := headerWords code₁ width₁ (List.ofFn L₁.globalShape) L₁.extra (List.ofFn L₁.grid)
      (List.ofFn fun t => (L₁.decomp t : ℕ)) (List.ofFn fun i => (L₁.perm i : ℕ))
      coordsOf partsOf₁ ranks len₁ end₁ cnts₁
    let W₂ := headerWords code₂ width₂ (List.ofFn L₂.globalShape) L₂.extra (List.ofFn L₂.grid)
      (List.ofFn fun t => (L₂.decomp t : ℕ)) (List.ofFn fun i => (L₂.perm i : ℕ))
      coordsOf partsOf₂ ranks len₂ end₂ cnts₂
    (W₁.map le64).flatten = (W₂.map le64).flatten ↔
      code₁ = code₂ ∧ width₁ = width₂ ∧ chunkedLayoutWords L₁ 1 = chunkedLayoutWords L₂ 1 := by
  intro W₁ W₂
  have hlt₁ : ∀ w ∈ W₁, w < 2 ^ 64 :=
    headerWords_words_lt_u64 _ _ _ _ _ _ _ _ _ _ _ _ _ hcode₁ hwidth₁ hlen₁_lt hend₁_lt
      (by simpa using hN_lt) he₁_lt (by simpa using hM_lt) hrk_lt hgl₁ hex₁ hgr₁ hd₁ hp₁
      (by simpa using hc_lt) (by simpa using hpart₁_lt) (by simp [hcnts₁_def]) hcntLe₁ hend₁_def
  have hlt₂ : ∀ w ∈ W₂, w < 2 ^ 64 :=
    headerWords_words_lt_u64 _ _ _ _ _ _ _ _ _ _ _ _ _ hcode₂ hwidth₂ hlen₂_lt hend₂_lt
      (by simpa using hN_lt) he₂_lt (by simpa using hM_lt) hrk_lt hgl₂ hex₂ hgr₂ hd₂ hp₂
      (by simpa using hc_lt) (by simpa using hpart₂_lt) (by simp [hcnts₂_def]) hcntLe₂ hend₂_def
  have hid₁ : identWords W₁ N L₁.extra.length M ranks = chunkedLayoutWords L₁ 1 := by
    have h := identWords_headerWords code₁ width₁ (List.ofFn L₁.globalShape) L₁.extra
      (List.ofFn L₁.grid) (List.ofFn fun t => (L₁.decomp t : ℕ)) (List.ofFn fun i => (L₁.perm i : ℕ))
      coordsOf partsOf₁ ranks len₁ end₁ cnts₁ (by simp) (by simp) (by simpa using hc_len)
      (by simp [hcnts₁_def])
    simp only [List.length_ofFn] at h
    rw [h]; unfold chunkedLayoutWords; congr
    have hof : (List.ofFn fun r : Fin ranks => List.ofFn (L₁.rankCoord r)) =
        (List.range ranks).map coordsOf := by
      apply List.ext_getElem (by simp)
      intro i hi1 hi2
      simp only [List.getElem_ofFn, List.getElem_map, List.getElem_range]
      exact hc₁ ⟨i, by simpa using hi1⟩
    rw [hof]
  have hid₂ : identWords W₂ N L₂.extra.length M ranks = chunkedLayoutWords L₂ 1 := by
    have h := identWords_headerWords code₂ width₂ (List.ofFn L₂.globalShape) L₂.extra
      (List.ofFn L₂.grid) (List.ofFn fun t => (L₂.decomp t : ℕ)) (List.ofFn fun i => (L₂.perm i : ℕ))
      coordsOf partsOf₂ ranks len₂ end₂ cnts₂ (by simp) (by simp) (by simpa using hc_len)
      (by simp [hcnts₂_def])
    simp only [List.length_ofFn] at h
    rw [h]; unfold chunkedLayoutWords; congr
    have hof : (List.ofFn fun r : Fin ranks => List.ofFn (L₂.rankCoord r)) =
        (List.range ranks).map coordsOf := by
      apply List.ext_getElem (by simp)
      intro i hi1 hi2
      simp only [List.getElem_ofFn, List.getElem_map, List.getElem_range]
      exact hc₂ ⟨i, by simpa using hi1⟩
    rw [hof]
  constructor
  · intro hflat
    have hW : W₁ = W₂ := flatten_le64_inj hlt₁ hlt₂ hflat
    have hcEq : code₁ = code₂ := by
      have := congrArg (fun l => l[4]!) hW; simpa [W₁, W₂, headerWords] using this
    have hwEq : width₁ = width₂ := by
      have := congrArg (fun l => l[5]!) hW; simpa [W₁, W₂, headerWords] using this
    have heEq : L₁.extra.length = L₂.extra.length := by
      have := congrArg (fun l => l[7]!) hW; simpa [W₁, W₂, headerWords] using this
    refine ⟨hcEq, hwEq, ?_⟩
    rw [← hid₁, ← hid₂, hW, heEq]
  · rintro ⟨rfl, rfl, hlay⟩
    have hLeq : L₁ = L₂ := ((chunkedLayoutWords_inj L₁ L₂ 1 1).mp hlay).1
    subst hLeq
    have hcEq : cnts₁ = cnts₂ := hcnts₁_def.trans hcnts₂_def.symm
    have hlEq : len₁ = len₂ := hlen₁_def.trans hlen₂_def.symm
    have heEq : end₁ = end₂ := by rw [← hend₁_def, ← hend₂_def, hlEq, hcEq]
    have hpEq : ∀ rk < cnts₁.length, ∀ j < (List.ofFn fun t => (L₁.decomp t : ℕ)).length,
        partsOf₁ rk j = partsOf₂ rk j := by
      intro rk hrk j hj
      rw [hcnts₁_def, List.length_map, List.length_range] at hrk
      rw [List.length_ofFn] at hj
      rw [hpart₁ rk hrk j hj, hpart₂ rk hrk j hj]
    have hrec : recordsWords (List.ofFn L₁.globalShape) (List.ofFn fun t => (L₁.decomp t : ℕ))
        coordsOf partsOf₁ (List.ofFn fun t => (L₁.decomp t : ℕ)).length cnts₂
        (chunkedRankOffsets len₂ width₁ cnts₂) =
        recordsWords (List.ofFn L₁.globalShape) (List.ofFn fun t => (L₁.decomp t : ℕ))
        coordsOf partsOf₂ (List.ofFn fun t => (L₁.decomp t : ℕ)).length cnts₂
        (chunkedRankOffsets len₂ width₁ cnts₂) :=
      recordsWords_congr _ _ _ partsOf₁ partsOf₂ _ cnts₂ _ (by simpa [hcEq] using hpEq)
    simp only [W₁, W₂, headerWords, hlEq, heEq, hcEq, hrec]

/-! ## 3. Deriving `ChunkedLayout` and `ChunkedFileView` directly from header bytes -/

/-- Build an `Equiv.Perm (Fin n)` directly from a validated permutation list `p` (`p.length = n`,
`p.Nodup`, `∀ x ∈ p, x < n`). -/
noncomputable def permOfValidList (p : List ℕ) (hnd : p.Nodup)
    (hlt : ∀ x ∈ p, x < p.length) : Equiv.Perm (Fin p.length) :=
  let f : Fin p.length → Fin p.length := fun i => ⟨p[i.val]'i.isLt, hlt _ (List.getElem_mem i.isLt)⟩
  have hinj : Function.Injective f := by
    intro i j hij
    have hval : p[i.val]'i.isLt = p[j.val]'j.isLt := congrArg Fin.val hij
    exact (List.nodup_iff_injective_getElem.mp hnd) hval
  Equiv.ofBijective f (Finite.injective_iff_bijective.mp hinj)

private lemma permOfValidList_listOfFn (p : List ℕ) (hnd : p.Nodup)
    (hlt : ∀ x ∈ p, x < p.length) :
    List.ofFn (fun i : Fin p.length => (permOfValidList p hnd hlt i : ℕ)) = p := by
  apply List.ext_getElem (by simp)
  intro i hi1 hi2
  simp [permOfValidList]

/-- Byte offset of rank `rk`'s `j`-th coordinate word in a chunked header with ranks `(n, e, m)`. -/
def rankCoordWordIdx (n e m rk j : ℕ) : ℕ :=
  12 + 2 * n + e + 2 * m + rk * (m + 2 * n + 2) + j

/-- Construct the writer's `ChunkedLayout` directly from the decoded slices `(g, x, grid, d, p)`
and the rank coordinate words read out of `hdr`. -/
noncomputable def writerLayoutOf (hdr : List Std.U8) (g x grid d p : List ℕ) (ranks : ℕ)
    (hvalid : layoutValidSpec g x grid d p ranks) :
    ChunkedLayout g.length grid.length ranks where
  globalShape := fun i => g[i.val]'i.isLt
  extra := x
  grid := fun j => grid[j.val]'j.isLt
  rankCoord := fun rk j => wordAt hdr (8 * rankCoordWordIdx g.length x.length grid.length rk.val j.val)
  decomp := fun j =>
    have hj : j.val < d.length := by rw [hvalid.2.2.2.2.1]; exact j.isLt
    ⟨d[j.val]'hj, hvalid.2.2.2.2.2.2.2.2.2.2.1 _ (List.getElem_mem hj)⟩
  perm :=
    have hpl : p.length = g.length := hvalid.2.2.2.2.2.1
    let e := permOfValidList p hvalid.2.2.2.2.2.2.2.2.2.2.2.1
      (fun a ha => hpl.symm ▸ hvalid.2.2.2.2.2.2.2.2.2.2.2.2 a ha)
    (Equiv.cast (congrArg Fin hpl.symm)).trans (e.trans (Equiv.cast (congrArg Fin hpl)))

private lemma writerLayoutOf_fields (hdr : List Std.U8) (g x grid d p : List ℕ) (ranks : ℕ)
    (hvalid : layoutValidSpec g x grid d p ranks) :
    let L := writerLayoutOf hdr g x grid d p ranks hvalid
    List.ofFn L.globalShape = g ∧
    L.extra = x ∧
    List.ofFn L.grid = grid ∧
    List.ofFn (fun t => (L.decomp t : ℕ)) = d ∧
    List.ofFn (fun i => (L.perm i : ℕ)) = p := by
  refine ⟨?_, rfl, ?_, ?_, ?_⟩
  · apply List.ext_getElem (by simp); intro i _ _; simp [writerLayoutOf]
  · apply List.ext_getElem (by simp); intro i _ _; simp [writerLayoutOf]
  · apply List.ext_getElem (by simp [hvalid.2.2.2.2.1])
    intro i _ _; simp [writerLayoutOf]
  · have hpl : p.length = g.length := hvalid.2.2.2.2.2.1
    apply List.ext_getElem (by simp [hpl])
    intro i hi1 hi2
    have hcast : ∀ {a b : ℕ} (h : a = b) (x : Fin a), (cast (congrArg Fin h) x).val = x.val := by
      intro a b h x; subst h; rfl
    rw [List.getElem_ofFn]
    dsimp only [writerLayoutOf, Equiv.trans_apply, Equiv.cast_apply]
    rw [hcast hpl]
    dsimp only [permOfValidList, Equiv.ofBijective_apply]
    congr 1
    exact hcast hpl.symm ⟨i, by simpa using hi1⟩

/-- Whether word index `i` is a rank-coordinate word in `headerWords` (the words that belong to
`writerLayout.rankCoord` rather than the non-identifying framing words). -/
def isRankCoordIdx (n e m ranks i : ℕ) : Bool :=
  let base := 12 + 2 * n + e + 2 * m
  let stride := m + 2 * n + 2
  decide (base ≤ i ∧ (i - base) / stride < ranks ∧ (i - base) % stride < m)

/-- Framing predicate DERIVED directly from the header bytes `hdr` and canonical word table `W`:
every byte-length and non-marker, non-rank-coordinate word of `hdr` matches `W` (so any
difference between `hdr` and `W` can ONLY be the commit marker word 10 or a rank-coordinate word). -/
def nonLayoutBytesOk (hdr : List Std.U8) (W : List ℕ) (n e m ranks : ℕ) : Bool :=
  decide (hdr.length = 8 * W.length ∧
    ∀ i < W.length, i ≠ 10 → isRankCoordIdx n e m ranks i = false → wordAt hdr (8 * i) = W[i]!)

private lemma headerWords_get_coord (code width : ℕ) (g x gr d p : List ℕ)
    (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ) (ranks len endv : ℕ) (cnts : List ℕ)
    (hdl : d.length = gr.length) (hpl : p.length = g.length)
    (hcl : ∀ rk < ranks, (coordsOf rk).length = gr.length) (hcnl : cnts.length = ranks)
    (rk j : ℕ) (hrk : rk < ranks) (hj : j < gr.length) :
    (headerWords code width g x gr d p coordsOf partsOf ranks len endv cnts)[
      rankCoordWordIdx g.length x.length gr.length rk j]! = (coordsOf rk)[j]! := by
  set W := headerWords code width g x gr d p coordsOf partsOf ranks len endv cnts
  set n := g.length; set e := x.length; set m := gr.length
  set base := 12 + 2 * n + e + 2 * m
  set stride := m + 2 * n + 2
  have hpref : ([leValue chunkedMagic, 4, len, endv, code, width, n, e, m, ranks, 1, 0] ++
      (g ++ (x ++ (gr ++ (d ++ p))))).length = base := by
    simp only [List.length_append, List.length_cons, List.length_nil, hdl, hpl, n, e, m, base]; ring
  have hW_eq : W = ([leValue chunkedMagic, 4, len, endv, code, width, n, e, m, ranks, 1, 0] ++
      (g ++ (x ++ (gr ++ (d ++ p))))) ++
      recordsWords g d coordsOf partsOf d.length cnts (chunkedRankOffsets len width cnts) := by
    simp only [W, headerWords, List.append_assoc, n, e, m]
  rw [hW_eq]
  have hidx : rankCoordWordIdx n e m rk j = base + (rk * stride + j) := by
    unfold rankCoordWordIdx; simp only [base, stride]; ring
  rw [hidx, List.getElem!_eq_getElem?_getD, List.getElem?_append_right (by omega), hpref,
    Nat.add_sub_cancel_left]
  have hrecLen : ∀ r' < ranks,
      ((coordsOf r').take d.length ++ rangeWords g d (partsOf r') ++
        [cnts[r']!, (chunkedRankOffsets len width cnts)[r']!]).length = stride := by
    intro r' hr'
    simp only [List.length_append, List.length_take, hcl r' hr', hdl,
      ChunkedHeaderWords.rangeWords_length, List.length_cons, List.length_nil, stride, n, m]
    omega
  have hflat : ∀ (N' : ℕ), N' ≤ ranks →
      ∀ (r' : ℕ), r' < N' →
      ((List.range N').flatMap fun r0 =>
        (coordsOf r0).take d.length ++ rangeWords g d (partsOf r0) ++
          [cnts[r0]!, (chunkedRankOffsets len width cnts)[r0]!])[r' * stride + j]? =
      some ((coordsOf r')[j]!) := by
    intro N' hN'
    induction N' with
    | zero => intro r' hr'; omega
    | succ N' ih =>
      intro r' hr'
      rw [List.range_succ, List.flatMap_append, List.flatMap_singleton]
      have hlenPrev : ((List.range N').flatMap fun r0 =>
          (coordsOf r0).take d.length ++ rangeWords g d (partsOf r0) ++
            [cnts[r0]!, (chunkedRankOffsets len width cnts)[r0]!]).length = N' * stride := by
        clear ih hr'
        induction N' with
        | zero => simp
        | succ t iht =>
          rw [List.range_succ, List.flatMap_append, List.flatMap_singleton, List.length_append,
            iht (by omega), hrecLen t (by omega)]; ring
      by_cases hlt : r' < N'
      · have hpos : r' * stride + j < N' * stride := by
          have hjS : j < stride := by simp only [stride]; omega
          have hmul : (r' + 1) * stride ≤ N' * stride := Nat.mul_le_mul_right stride (by omega)
          nlinarith
        rw [List.getElem?_append_left (by omega)]
        exact ih (by omega) r' hlt
      · have heq : r' = N' := by omega
        subst heq
        rw [List.getElem?_append_right (by omega), hlenPrev, Nat.add_sub_cancel_left]
        have htakeLen : ((coordsOf r').take d.length).length = m := by
          rw [List.length_take, hcl r' (by omega), hdl]; exact Nat.min_self _
        rw [List.append_assoc, List.getElem?_append_left (by omega), List.getElem?_take,
          ite_eq_left (by omega), List.getElem!_eq_getElem?_getD,
          List.getElem?_eq_getElem (by rw [hcl r' (by omega)]; exact hj)]
        rfl
  unfold recordsWords ChunkedHeaderWords.recordWords
  rw [hcnl, hflat ranks le_rfl rk hrk]
  rfl

omit [NeZero k] in
/-- Core derivation theorem (Finding 1): when `chunked_header_table` succeeds with canonical word
table `W` and `commGrid = vals grid_s`, byte equality `toBytes b' = toBytes hdr` is **PROVABLY
EQUIVALENT** (never assumed!) to `chunkedScan f commGrid commRankCoord = none` for the
`ChunkedFileView` derived directly from `hdr`! -/
private lemma bytes_eq_iff_derived_chunkedScan {N E M : ℕ}
    (hdr : Slice Std.U8) (b' : Slice Std.U8) (size : ℕ) (hsize : 96 ≤ size)
    (code width : ℕ) (g x gr d p : List ℕ) (hvalid : layoutValidSpec g x gr d p k)
    (hN : g.length = N) (hE : x.length = E) (hM : gr.length = M)
    (commGrid : Fin M → ℕ) (commRankCoord : Fin k → Fin M → ℕ)
    (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ) (len endv : ℕ) (cnts : List ℕ)
    (hcommGrid : List.ofFn commGrid = gr)
    (hcommCoords : ∀ rk : Fin k, List.ofFn (commRankCoord rk) = coordsOf rk.val)
    (hcl : ∀ rk < k, (coordsOf rk).length = M)
    (hcnl : cnts.length = k)
    (W : List ℕ)
    (hWdef : W = headerWords code width g x gr d p coordsOf partsOf k len endv cnts)
    (hWlt : ∀ w ∈ W, w < 2 ^ 64)
    (hWlen : W.length = 12 + 2 * N + E + 2 * M + k * (M + 2 * N + 2))
    (hb' : toBytes b' = (W.map le64).flatten) :
    let L0 := writerLayoutOf hdr.val g x gr d p k hvalid
    let L : ChunkedLayout N M k := hN ▸ hM ▸ L0
    let framing := nonLayoutBytesOk hdr.val W N E M k
    let f : ChunkedFileView N M k := ⟨size, framing, L, wordAt hdr.val 80⟩
    toBytes b' = toBytes hdr ↔ chunkedScan f commGrid commRankCoord = none := by
  subst hN hE hM
  intro L0 L framing f
  have hL_grid : L.grid = commGrid := by
    apply List.ofFn_inj.mp
    rw [hcommGrid]
    exact (writerLayoutOf_fields hdr.val g x gr d p k hvalid).2.2.1
  have hW10 : W[10]! = 1 := by simp [hWdef, headerWords]
  have hW12 : 12 ≤ W.length := by omega
  have hscan : chunkedScan f commGrid commRankCoord = none ↔
      framing = true ∧ L.rankCoord = commRankCoord ∧ wordAt hdr.val 80 = 1 := by
    unfold chunkedScan
    dsimp only [f]
    have hnotlt : ¬ size < PublicChunkedPrefixBytes := by
      change ¬ size < 96; omega
    simp only [hnotlt, ↓reduceIte, hL_grid, ne_eq, not_true_eq_false]
    cases hfr : framing with
    | false => simp
    | true =>
      have hwith : L = withRankCoord L commRankCoord ↔ L.rankCoord = commRankCoord := by
        cases L; simp [withRankCoord]
      simp only [Bool.true_eq_false, ↓reduceIte, chunkedLayoutWords_inj, hwith]
      split_ifs with h
      · exact Iff.intro (fun _ => ⟨trivial, h⟩) (fun _ => rfl)
      · exact Iff.intro (fun hc => nomatch hc) (fun ⟨_, hc⟩ => absurd hc h)
  rw [hscan, hb', eq_comm]
  change (hdr.val.map fun b => UInt8.ofNat b.val) = (W.map le64).flatten ↔ _
  rw [bytes_eq_flatten_le64_iff hdr.val W hWlt]
  have hbase : ∀ i < W.length, isRankCoordIdx g.length x.length gr.length k i = true ↔
      ∃ (rk : Fin k) (j : Fin gr.length), i = rankCoordWordIdx g.length x.length gr.length rk.val j.val := by
    intro i _
    set base := 12 + 2 * g.length + x.length + 2 * gr.length
    set stride := gr.length + 2 * g.length + 2
    have hstrPos : 0 < stride := by omega
    unfold isRankCoordIdx
    simp only [decide_eq_true_eq]
    constructor
    · rintro ⟨hge, hq, hrem⟩
      refine ⟨⟨(i - base) / stride, hq⟩, ⟨(i - base) % stride, hrem⟩, ?_⟩
      unfold rankCoordWordIdx
      have hdiv := Nat.div_add_mod (i - base) stride
      rw [Nat.mul_comm] at hdiv
      simp only [base, stride] at hdiv hge ⊢
      omega
    · rintro ⟨rk, j, rfl⟩
      unfold rankCoordWordIdx
      have hsub : 12 + 2 * g.length + x.length + 2 * gr.length +
          rk.val * (gr.length + 2 * g.length + 2) + j.val - base = rk.val * stride + j.val := by
        simp only [base, stride]; omega
      have hjLt : j.val < stride := by simp only [stride]; omega
      rw [hsub, Nat.mul_comm rk.val stride, Nat.mul_add_div hstrPos, Nat.mul_add_mod,
        Nat.div_eq_of_lt hjLt, Nat.mod_eq_of_lt hjLt, Nat.add_zero]
      exact ⟨by omega, rk.isLt, j.isLt⟩
  have hcoordVal : ∀ (rk : Fin k) (j : Fin gr.length),
      W[rankCoordWordIdx g.length x.length gr.length rk.val j.val]! = commRankCoord rk j := by
    intro rk j
    rw [hWdef, headerWords_get_coord _ _ _ _ _ _ _ _ _ _ _ _ _ hvalid.2.2.2.2.1 hvalid.2.2.2.2.2.1
      hcl hcnl rk.val j.val rk.isLt j.isLt]
    rw [← hcommCoords rk, List.getElem!_eq_getElem?_getD,
      List.getElem?_eq_getElem (by rw [List.length_ofFn]; exact j.isLt),
      Option.getD_some, List.getElem_ofFn]
  have hcoordLt : ∀ (rk : Fin k) (j : Fin gr.length),
      rankCoordWordIdx g.length x.length gr.length rk.val j.val < W.length := by
    intro rk j
    unfold rankCoordWordIdx
    rw [hWlen]
    have h1 : (rk.val + 1) * (gr.length + 2 * g.length + 2) ≤ k * (gr.length + 2 * g.length + 2) :=
      Nat.mul_le_mul_right _ (by omega)
    nlinarith [j.isLt]
  constructor
  · rintro ⟨hlen, hwords⟩
    refine ⟨?_, ?_, ?_⟩
    · unfold framing nonLayoutBytesOk
      exact decide_eq_true ⟨hlen, fun i hi _ _ => hwords i hi⟩
    · funext rk j
      change wordAt hdr.val (8 * rankCoordWordIdx g.length x.length gr.length rk.val j.val) = commRankCoord rk j
      rw [hwords _ (hcoordLt rk j), hcoordVal rk j]
    · have := hwords 10 (by omega)
      simpa [hW10] using this
  · rintro ⟨hfr, hrc, hmk⟩
    unfold framing nonLayoutBytesOk at hfr
    obtain ⟨hlen, hnon⟩ := of_decide_eq_true hfr
    refine ⟨hlen, fun i hi => ?_⟩
    by_cases h10 : i = 10
    · subst h10; simpa [hW10] using hmk
    · cases hci : isRankCoordIdx g.length x.length gr.length k i with
      | false => exact hnon i hi h10 hci
      | true =>
        obtain ⟨rk, j, rfl⟩ := (hbase i hi).mp hci
        rw [hcoordVal rk j]
        exact congrFun (congrFun hrc rk) j

/-! ## 4. Exact runtime outcome types for `chunked::scan` and `chunked::read_inner` -/

/-- Collective phase names of `chunked::scan`. -/
inductive ChunkedScanPhase where
  | preparation
  | metadataRead
  deriving DecidableEq

/-- Exact per-rank runtime outcome of `chunked.rs::scan`: preserves `UnsupportedScalar { code }`
(retired scalar types), `AllocationFailed { requested }`, `CollectivePrecondition("chunked preparation" |
"chunked metadata read")`, `InvalidFile`, and success (code, width, header bytes, rank count/offset/end). -/
inductive ChunkedScanOutcome where
  | ok (code width : ℕ) (headerBytes : List UInt8) (count offset end_ : ℕ)
  | invalidFile
  | unsupportedScalar (code : ℕ)
  | allocFailed (requested : ℕ)
  | precondition (phase : ChunkedScanPhase)
  deriving DecidableEq

def ChunkedScanOutcome.isOk : ChunkedScanOutcome → Bool
  | .ok _ _ _ _ _ _ => true
  | _ => false

/-- `prepared(c, r) = agree_local(c, r, "chunked preparation")` (`chunked.rs:34-36`, `mpi_io.rs:1347-1356`). -/
def agreeScanLocal (localOut : Fin k → ChunkedScanOutcome) (phaseOk : Bool) (r : Fin k) :
    ChunkedScanOutcome :=
  if phaseOk then localOut r
  else if (localOut r).isOk then .precondition .preparation
  else localOut r

/-- Projection of `ChunkedScanOutcome` to `HeaderDecisions.Check` (`ChunkedHeader.read`). -/
def ChunkedScanOutcome.toHeaderCheck : ChunkedScanOutcome → Option Check
  | .ok _ _ _ _ _ _ => some (.ok ())
  | .unsupportedScalar c => some (.error (.unsupportedScalar c))
  | .invalidFile => some (.error (.failed .invalidFile))
  | .allocFailed _ | .precondition _ => none

/-- Projection of `ChunkedScanOutcome` to `IoChunkedRaw.chunkedScan`'s `Option Failure`. -/
def ChunkedScanOutcome.toModelFailure : ChunkedScanOutcome → Option Failure
  | .ok _ _ _ _ _ _ => none
  | .invalidFile | .unsupportedScalar _ => some .invalidFile
  | .precondition _ | .allocFailed _ => some .collectivePrecondition

/-- `ScalarStatus` of `parse`: maps `StoredScalarStatus` to `Check`. -/
def chunkedScalarCheck (code : ℕ) : StoredScalarStatus → Check
  | .Supported => .ok ()
  | .Retired => .error (.unsupportedScalar code)
  | .Unknown => .error (.failed .invalidFile)

private lemma scalar_status_chunked_eq (code width : Std.U64) :
    ∃ sw rw st,
      ScalarCodeKernel.scalar_width code = ok sw ∧
      FormatKernel.retired_scalar_width code = ok rw ∧
      scalar_status (widthU64 sw) (widthU64 rw) width false = ok st ∧
      chunkedScalarCheck code.val st = checkType code.val width.val := by
  obtain ⟨sw, rw, st, hsw, hrw, hst, -, hchk⟩ := checkType_mpiV1_final code width
  refine ⟨sw, rw, st, hsw, hrw, hst, ?_⟩
  rw [hchk]
  cases st <;> rfl

/-- Constructive `HeaderDecisions.ChunkedHeader` from the broadcast prefix/header bytes and the
rank-table/geometry verdict `ranksOk` and non-marker byte equality `tableOk`. -/
def chunkedHeaderOf (pfx hdr : List Std.U8) (size : ℕ) (ranksOk tableOk : Bool) : ChunkedHeader where
  magicOk := decide (wordAt pfx 0 = leValue chunkedMagic)
  version := wordAt pfx 8
  lengthsOk := decide (96 ≤ wordAt pfx 16 ∧ wordAt pfx 16 ≤ 1048576 ∧ wordAt pfx 16 ≤ size ∧
    wordAt hdr 24 = size ∧ wordAt hdr 32 ≤ Usize.max ∧ wordAt hdr 40 ≤ Usize.max)
  code := wordAt hdr 32
  width := wordAt hdr 40
  ranksOk := ranksOk
  marker := wordAt hdr 80
  tableOk := tableOk

private lemma usize_max_lt_pow : Usize.max < 2 ^ UScalarTy.Usize.numBits := by
  have h : Usize.max = 2 ^ System.Platform.numBits - 1 := usize_max_eq
  have hpos : 0 < 2 ^ System.Platform.numBits := Nat.pos_of_ne_zero (by positivity)
  change Usize.max < 2 ^ System.Platform.numBits
  omega

private lemma chunkedHeader_read_false_head (h : ChunkedHeader)
    (hbad : (h.magicOk && (h.version == 4)) = false) :
    h.read = .error (.failed .invalidFile) := by
  unfold ChunkedHeader.read
  rw [hbad]; rfl

private lemma chunkedHeader_read_false_len (h : ChunkedHeader)
    (hhead : (h.magicOk && (h.version == 4)) = true) (hlen : h.lengthsOk = false) :
    h.read = .error (.failed .invalidFile) := by
  unfold ChunkedHeader.read
  rw [hhead, require_true, hlen]; rfl

/-- Exact helper for `word(b, i)` = `read_u64_le(b, i*8)` + `usize::try_from`:
handles BOTH out-of-bounds (`96 + 8 * totalWords > b.length` → `read_u64_le = ok none` → `InvalidFile`,
e.g. a 96-byte prefix declaring `N=1` with no array words) AND 32-bit `usize::try_from` overflow
(`wordAt b ((12 + j) * 8) > Usize.max` → `InvalidFile`), and when all words are in-bounds and fit
in `usize`, returns the exact decoded `usize` words! -/
private lemma chunked_read_array_words (b : Slice Std.U8) (hb : 96 ≤ b.length) (n e m : ℕ)
    (hn : n ≤ 1024) (he : e ≤ 1024) (hm : m ≤ 1024) :
    let totalWords := 2 * n + e + 2 * m
    (96 + 8 * totalWords > b.length →
      ∃ j, ∃ hj : j < totalWords,
        let off : Std.Usize := UScalar.ofNatCore ((12 + j) * 8)
          (Nat.lt_of_le_of_lt (by have := usize_max_ge; omega) usize_max_lt_pow)
        read_u64_le b off = ok none) ∧
    (96 + 8 * totalWords ≤ b.length →
      (∀ j (hj : j < totalWords),
        let off : Std.Usize := UScalar.ofNatCore ((12 + j) * 8)
          (Nat.lt_of_le_of_lt (by have := usize_max_ge; omega) usize_max_lt_pow)
        ∃ w : Std.U64, read_u64_le b off = ok (some w) ∧ w.val = wordAt b.val ((12 + j) * 8))) := by
  intro totalWords
  have humax := usize_max_ge
  refine ⟨?_, ?_⟩
  · intro hoob
    have hpos : 0 < totalWords := by omega
    refine ⟨totalWords - 1, by omega, ?_⟩
    set off : Std.Usize := UScalar.ofNatCore ((12 + (totalWords - 1)) * 8)
      (Nat.lt_of_le_of_lt (by omega) usize_max_lt_pow)
    obtain ⟨wv, hwv, hval⟩ := read_u64_le_spec b off
    have hgt : ¬ off.val + 8 ≤ b.length := by
      have hoff : off.val = (12 + (totalWords - 1)) * 8 := rfl
      omega
    rw [ite_eq_right hgt] at hval
    cases wv with
    | none => exact hwv
    | some _ => cases hval
  · intro hin j hj
    set off : Std.Usize := UScalar.ofNatCore ((12 + j) * 8)
      (Nat.lt_of_le_of_lt (by omega) usize_max_lt_pow)
    obtain ⟨wv, hwv, hval⟩ := read_u64_le_spec b off
    have hle : off.val + 8 ≤ b.length := by
      have hoff : off.val = (12 + j) * 8 := rfl
      omega
    rw [ite_eq_left hle] at hval
    cases wv with
    | none => cases hval
    | some w =>
      simp only [Option.map_some, Option.some.injEq] at hval
      exact ⟨w, hwv, hval⟩

/-- Whether all `2*n + e + 2*m` array words starting at byte 96 of `hdr` are in-bounds and fit in
`usize` (`word(b, i)` succeeds for every `i ∈ [12, 12 + 2*n + e + 2*m)`). -/
def wordsFitUsize (hdr : List Std.U8) (n e m : ℕ) : Prop :=
  96 + 8 * (2 * n + e + 2 * m) ≤ hdr.length ∧
    ∀ j < 2 * n + e + 2 * m, wordAt hdr ((12 + j) * 8) ≤ Usize.max

/-- Decoded slices `(g, x, grid, d, p)` match the exact `read_u64_le` words of `hdr`. -/
def SlicesMatchWords (hdr : List Std.U8) (n e m : ℕ)
    (g_s x_s grid_s d_s p_s : Slice Std.Usize) : Prop :=
  vals g_s = (List.range n).map (fun j => wordAt hdr ((12 + j) * 8)) ∧
  vals x_s = (List.range e).map (fun j => wordAt hdr ((12 + n + j) * 8)) ∧
  vals grid_s = (List.range m).map (fun j => wordAt hdr ((12 + n + e + j) * 8)) ∧
  vals d_s = (List.range m).map (fun j => wordAt hdr ((12 + n + e + m + j) * 8)) ∧
  vals p_s = (List.range n).map (fun j => wordAt hdr ((12 + n + e + 2 * m + j) * 8))

private lemma decodedWordSlice (hdr : List Std.U8) (first len : ℕ) (hlen : len ≤ Usize.max)
    (hfit : ∀ j < len, wordAt hdr ((first + j) * 8) ≤ Usize.max) :
    ∃ decoded : Slice Std.Usize, vals decoded = (List.range len).map (fun j => wordAt hdr ((first + j) * 8)) := by
  let words : List ℕ := List.range len
  let converted : List Std.Usize := words.attach.map fun j =>
    UScalar.ofNatCore (wordAt hdr ((first + j.val) * 8))
      (Nat.lt_of_le_of_lt (hfit _ (List.mem_range.mp j.property)) usize_max_lt_pow)
  have hbound : converted.length ≤ Usize.max := by simpa [converted, words] using hlen
  refine ⟨Slice.from converted hbound, ?_⟩
  unfold vals
  rw [Slice.from_val, List.map_map]
  change words.attach.map (fun j => wordAt hdr ((first + j.val) * 8)) = _
  exact List.attach_map_val (l := words) (f := fun j => wordAt hdr ((first + j) * 8))

private lemma decodedChunkedSlices (hdr : List Std.U8) (n e m : ℕ)
    (hn : n ≤ 1024) (he : e ≤ 1024) (hm : m ≤ 1024) (hfit : wordsFitUsize hdr n e m) :
    ∃ g x grid d p, SlicesMatchWords hdr n e m g x grid d p := by
  have := usize_max_ge
  obtain ⟨g, hg⟩ := decodedWordSlice hdr 12 n (by omega) (fun j hj => hfit.2 j (by omega))
  obtain ⟨x, hx⟩ := decodedWordSlice hdr (12 + n) e (by omega) (fun j hj => by
    rw [Nat.add_assoc]; exact hfit.2 (n + j) (by omega))
  obtain ⟨grid, hgrid⟩ := decodedWordSlice hdr (12 + n + e) m (by omega) (fun j hj => by
    rw [show 12 + n + e + j = 12 + (n + e + j) by omega]
    exact hfit.2 (n + e + j) (by omega))
  obtain ⟨d, hd⟩ := decodedWordSlice hdr (12 + n + e + m) m (by omega) (fun j hj => by
    rw [show 12 + n + e + m + j = 12 + (n + e + m + j) by omega]
    exact hfit.2 (n + e + m + j) (by omega))
  obtain ⟨p, hp⟩ := decodedWordSlice hdr (12 + n + e + 2 * m) n (by omega) (fun j hj => by
    rw [show 12 + n + e + 2 * m + j = 12 + (n + e + 2 * m + j) by omega]
    exact hfit.2 (n + e + 2 * m + j) (by omega))
  exact ⟨g, x, grid, d, p, hg, hx, hgrid, hd, hp⟩

private lemma slicesMatchWords_lengths {hdr : List Std.U8} {n e m : ℕ}
    {g_s x_s grid_s d_s p_s : Slice Std.Usize}
    (h : SlicesMatchWords hdr n e m g_s x_s grid_s d_s p_s) :
    g_s.length = n ∧ x_s.length = e ∧ grid_s.length = m ∧ d_s.length = m ∧ p_s.length = n := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have := congrArg List.length h1; simpa [vals] using this
  · have := congrArg List.length h2; simpa [vals] using this
  · have := congrArg List.length h3; simpa [vals] using this
  · have := congrArg List.length h4; simpa [vals] using this
  · have := congrArg List.length h5; simpa [vals] using this

/-! ## 5. `HeaderDecisions.ChunkedHeader.read` at `chunked::scan` (Row 1) -/

/-- **`HeaderDecisions.ChunkedHeader.read`** at `chunked::scan` (`domain=all`):
Stages ALL five collective steps of `chunked.rs::scan` under `MpiSemantics` with per-rank
converted sizes `sizeOpt : Fin k → Option Std.Usize`:
1. `prepared(c, sizeOpt)`: failing rank → `.invalidFile`, ok peer → `.precondition .preparation`.
2. `metadata(0, 96)`: `prepared(c, try_vec_zeroed 96)` + `root_read_broadcast(0, 96)`:
   - prefix read failure (`prOk = false`) → `.precondition .metadataRead` on EVERY rank (short-file
     `< 96B` route A, observed on Open MPI at `n=1,2`).
   - prefix read success (`prOk = true`) with all `(size s).val < 96` (short-file `< 96B` route B,
     observed under OMPIO two-phase zero-padding at `n=4`) → `chunked_validate_prefix` fails on
     every rank, yielding `.invalidFile`!
3. `prepared(c, chunked_validate_prefix(&prefix, size s))` (`agree_local`): failing rank →
   `.invalidFile` (matching `ChunkedHeader.read = .error (.failed .invalidFile)`), ok peer →
   `.precondition .preparation`; when all pass, `len` is proved equal across all ranks (`wordAt pfx 16`).
4. `metadata(0, len)`: `prepared(c, try_vec_zeroed len)` + `root_read_broadcast(0, len)` (every
   allocation/read failure yields its exact `ChunkedScanOutcome`).
5. `prepared(c, parse(c, &b, size s))` (`agree_local`): `chunked_parse_scalar_header`,
   `scalar_width`/`retired_scalar_width`/`scalar_status` (`Retired → .unsupportedScalar code`,
   `Unknown → .invalidFile`), `chunked_parse_ranks`, ALL `2*n + e + 2*m` `read_u64_le` +
   `usize::try_from` word reads (explicitly covering OOB like 96B `N=1` and 32-bit overflow, and
   feeding the decoded words into `g_s, x_s, grid_s, d_s, p_s`), `chunked_header_geometry`,
   comm-grid match, canonical buffer reservation `try_vec_zeroed(geom.header_len)`,
   `chunked_header_table`, and `toBytes b' = toBytes (hdrOut r)` (split via
   `bytes_eq_iff_nonMarker_and_marker` to match `ChunkedHeader.read`!). -/
theorem chunkedHeader_read_final (sem : MpiSemantics k)
    (ranks : Std.Usize) (_hranks : ranks.val = k)
    (sizeOpt : Fin k → Option Std.Usize) (r : Fin k) :
    -- Stage 1: prepared(c, file_get_size -> usize)
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word (sizeOpt s).isSome = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szOk, phase_passed redSz = ok szOk ∧
          (szOk = true ↔ ∀ s, (sizeOpt s).isSome = true) ∧
          (szOk = false →
            (∃ s, sizeOpt s = none) ∧
            agreeScanLocal (fun s => if (sizeOpt s).isSome then .ok 0 0 [] 0 0 0 else .invalidFile) szOk r =
              if (sizeOpt r).isSome then .precondition .preparation else .invalidFile) ∧
          -- Stage 2a: metadata(0, 96) -> prepared(c, try_vec_zeroed(96))
          (szOk = true →
            ∀ size : Fin k → Std.Usize, (∀ s, sizeOpt s = some (size s)) →
            ∀ allocPfx : Fin k → Bool,
              ∃ wAP : Fin k → Std.I32,
                (∀ s, phase_word (allocPfx s) = ok (wAP s)) ∧
                ∀ redAP : Std.I32,
                  [redAP.val] = sem.allreduceMin (fun s => [(wAP s).val]) r →
                  ∃ apOk, phase_passed redAP = ok apOk ∧
                    (apOk = true ↔ ∀ s, allocPfx s = true) ∧
                    (apOk = false →
                      (∃ s, allocPfx s = false) ∧
                      agreeScanLocal (fun s => if allocPfx s then .ok 0 0 [] 0 0 0 else .allocFailed 96) apOk r =
                        if allocPfx r then .precondition .preparation else .allocFailed 96) ∧
                    -- Stage 2b: root_read_broadcast(0, 96)
                    (apOk = true →
                      ∀ pfxReadOk : Fin k → Bool,
                        ∃ wPR : Fin k → Std.I32,
                          (∀ s, phase_word (pfxReadOk s) = ok (wPR s)) ∧
                          ∀ redPR : Std.I32,
                            [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                            ∃ prOk, phase_passed redPR = ok prOk ∧
                              (prOk = true ↔ ∀ s, pfxReadOk s = true) ∧
                              -- Short-file route A / native prefix read failure
                              (prOk = false →
                                (∃ s, pfxReadOk s = false) ∧
                                (if prOk then ChunkedScanOutcome.invalidFile else .precondition .metadataRead) =
                                  .precondition .metadataRead) ∧
                              -- Stage 3: bcast 0 prefix + prepared(c, chunked_validate_prefix(&prefix, size s))
                              (prOk = true →
                                ∀ (pfxIn pfxOut : Fin k → Slice Std.U8),
                                  (∀ s, (pfxIn s).length = 96) →
                                  (∀ s, wireU8 (pfxOut s) = sem.bcast 0 (fun t => wireU8 (pfxIn t)) s) →
                                  (∀ s, (pfxOut s).val = (pfxIn 0).val) ∧
                                  ∃ vp : Fin k → core.result.Result Std.Usize MpiProtocolKernelError,
                                    (∀ s, chunked_validate_prefix (pfxOut s) (size s) = ok (vp s) ∧
                                      resultVal (·.val) (vp s) = toResult (validatePrefixSpec (pfxIn 0).val (size s).val)) ∧
                                    let vpLocal : Fin k → ChunkedScanOutcome := fun s =>
                                      match vp s with | .Ok _ => .ok 0 0 [] 0 0 0 | .Err _ => .invalidFile
                                    ∃ wVP : Fin k → Std.I32,
                                      (∀ s, phase_word (vpLocal s).isOk = ok (wVP s)) ∧
                                      ∀ redVP : Std.I32,
                                        [redVP.val] = sem.allreduceMin (fun s => [(wVP s).val]) r →
                                        ∃ vpOk, phase_passed redVP = ok vpOk ∧
                                          (vpOk = true ↔ ∀ s, ∃ l, vp s = .Ok l) ∧
                                          -- Short-file route B (OMPIO n>=4 zero-padded prefix with size < 96):
                                          ((∀ s, (size s).val < 96) →
                                            vpOk = false ∧
                                            agreeScanLocal vpLocal vpOk r = .invalidFile) ∧
                                          -- Prefix validation failed on at least one rank
                                          (vpOk = false →
                                            agreeScanLocal vpLocal vpOk r =
                                              (match vp r with | .Ok _ => .precondition .preparation | .Err _ => .invalidFile) ∧
                                            (∀ e, vp r = .Err e →
                                              ∀ hdr ranksOk tableOk,
                                                (chunkedHeaderOf (pfxIn 0).val hdr (size r).val ranksOk tableOk).read =
                                                  .error (.failed .invalidFile))) ∧
                                          -- All ranks passed prefix validation -> common len = wordAt pfx 16
                                          (vpOk = true →
                                            ∃ len : Std.Usize,
                                              (∀ s, vp s = .Ok len) ∧
                                              len.val = wordAt (pfxIn 0).val 16 ∧
                                              96 ≤ len.val ∧ len.val ≤ 1048576 ∧
                                              (∀ s, len.val ≤ (size s).val) ∧
                                              -- Stage 4a: metadata(0, len) -> prepared(c, try_vec_zeroed(len))
                                              ∀ allocHdr : Fin k → Bool,
                                                ∃ wAH : Fin k → Std.I32,
                                                  (∀ s, phase_word (allocHdr s) = ok (wAH s)) ∧
                                                  ∀ redAH : Std.I32,
                                                    [redAH.val] = sem.allreduceMin (fun s => [(wAH s).val]) r →
                                                    ∃ ahOk, phase_passed redAH = ok ahOk ∧
                                                      (ahOk = true ↔ ∀ s, allocHdr s = true) ∧
                                                      (ahOk = false →
                                                        (∃ s, allocHdr s = false) ∧
                                                        agreeScanLocal (fun s => if allocHdr s then .ok 0 0 [] 0 0 0 else .allocFailed len.val) ahOk r =
                                                          if allocHdr r then .precondition .preparation else .allocFailed len.val) ∧
                                                      -- Stage 4b: root_read_broadcast(0, len)
                                                      (ahOk = true →
                                                        ∀ hdrReadOk : Fin k → Bool,
                                                          ∃ wHR : Fin k → Std.I32,
                                                            (∀ s, phase_word (hdrReadOk s) = ok (wHR s)) ∧
                                                            ∀ redHR : Std.I32,
                                                              [redHR.val] = sem.allreduceMin (fun s => [(wHR s).val]) r →
                                                              ∃ hrOk, phase_passed redHR = ok hrOk ∧
                                                                (hrOk = true ↔ ∀ s, hdrReadOk s = true) ∧
                                                                (hrOk = false →
                                                                  (∃ s, hdrReadOk s = false) ∧
                                                                  (if hrOk then ChunkedScanOutcome.invalidFile else .precondition .metadataRead) =
                                                                    .precondition .metadataRead) ∧
                                                                -- Stage 5: bcast 0 full header + prepared(c, parse(c, &b, size s))
                                                                (hrOk = true →
                                                                  ∀ (hdrIn hdrOut : Fin k → Slice Std.U8),
                                                                    (∀ s, (hdrIn s).length = len.val) →
                                                                    (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                                                    (∀ s, wireU8 (hdrOut s) = sem.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                                                    (∀ s, (hdrOut s).val = (hdrIn 0).val) ∧
                                                                    ∃ sh : Fin k → core.result.Result (Std.U64 × Std.U64) MpiProtocolKernelError,
                                                                      (∀ s, chunked_parse_scalar_header (hdrOut s) (size s) = ok (sh s) ∧
                                                                        resultVal (fun p => (p.1.val, p.2.val)) (sh s) =
                                                                          toResult (parseScalarHeaderSpec (hdrIn 0).val (size s).val)) ∧
                                                                      -- Branch 5a: rank r fails scalar header check
                                                                      (∀ e, sh r = .Err e →
                                                                        ∀ ranksOk tableOk,
                                                                          (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val ranksOk tableOk).read =
                                                                            .error (.failed .invalidFile)) ∧
                                                                      -- Branch 5b: rank r passes scalar header check -> scalar_status
                                                                      (∀ code width, sh r = .Ok (code, width) →
                                                                        code.val = wordAt (hdrIn 0).val 32 ∧
                                                                        width.val = wordAt (hdrIn 0).val 40 ∧
                                                                        ∃ sw rw st,
                                                                          ScalarCodeKernel.scalar_width code = ok sw ∧
                                                                          FormatKernel.retired_scalar_width code = ok rw ∧
                                                                          scalar_status (widthU64 sw) (widthU64 rw) width false = ok st ∧
                                                                          (st ≠ .Supported →
                                                                            ∀ ranksOk tableOk,
                                                                              (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val ranksOk tableOk).read =
                                                                                chunkedScalarCheck code.val st) ∧
                                                                          (st = .Supported →
                                                                            ∃ pr, chunked_parse_ranks (hdrOut r) = ok pr ∧
                                                                              resultVal (fun p => (p.1.val, p.2.1.val, p.2.2.val)) pr =
                                                                                toResult (parseRanksSpec (hdrIn 0).val) ∧
                                                                              (∀ e, pr = .Err e →
                                                                                ∀ tableOk,
                                                                                  (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val false tableOk).read =
                                                                                    .error (.failed .invalidFile)) ∧
                                                                              (∀ n e_r m, pr = .Ok (n, e_r, m) →
                                                                                ∃ (hnB : n.val ≤ 1024) (heB : e_r.val ≤ 1024) (hmB : m.val ≤ 1024),
                                                                                -- Word reads: OOB exit (e.g. 96B N=1) + in-bounds read_u64_le
                                                                                (96 + 8 * (2 * n.val + e_r.val + 2 * m.val) > len.val →
                                                                                  ∃ j, ∃ hj : j < 2 * n.val + e_r.val + 2 * m.val,
                                                                                    let off : Std.Usize := UScalar.ofNatCore ((12 + j) * 8)
                                                                                      (Nat.lt_of_le_of_lt (by have := usize_max_ge; omega) usize_max_lt_pow)
                                                                                    read_u64_le (hdrOut r) off = ok none ∧
                                                                                    ∀ tableOk,
                                                                                      (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val false tableOk).read =
                                                                                        .error (.failed .invalidFile)) ∧
                                                                                (96 + 8 * (2 * n.val + e_r.val + 2 * m.val) ≤ len.val →
                                                                                  (∀ j (hj : j < 2 * n.val + e_r.val + 2 * m.val),
                                                                                    let off : Std.Usize := UScalar.ofNatCore ((12 + j) * 8)
                                                                                      (Nat.lt_of_le_of_lt (by have := usize_max_ge; omega) usize_max_lt_pow)
                                                                                    ∃ w : Std.U64, read_u64_le (hdrOut r) off = ok (some w) ∧
                                                                                      w.val = wordAt (hdrIn 0).val ((12 + j) * 8)) ∧
                                                                                  -- 32-bit word-conversion overflow exit
                                                                                  ((∃ j < 2 * n.val + e_r.val + 2 * m.val, Usize.max < wordAt (hdrIn 0).val ((12 + j) * 8)) →
                                                                                    ∀ tableOk,
                                                                                      (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val false tableOk).read =
                                                                                        .error (.failed .invalidFile)) ∧
                                                                                  -- Decoded slices feed chunked_header_geometry + comm grid + canonical alloc + table
                                                                                  (∀ (g_s x_s grid_s d_s p_s : Slice Std.Usize) (width_u : Std.Usize),
                                                                                    SlicesMatchWords (hdrIn 0).val n.val e_r.val m.val g_s x_s grid_s d_s p_s →
                                                                                    width_u.val = width.val →
                                                                                    ∃ gr, chunked_header_geometry g_s x_s grid_s d_s p_s ranks width_u = ok gr ∧
                                                                                      (∀ err, gr = .Err err →
                                                                                        ∀ tableOk,
                                                                                          (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val false tableOk).read =
                                                                                            .error (.failed .invalidFile)) ∧
                                                                                      (∀ geom, gr = .Ok geom →
                                                                                        ∀ commGrid : List ℕ,
                                                                                          (commGrid ≠ vals grid_s →
                                                                                            ∀ tableOk,
                                                                                              (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val false tableOk).read =
                                                                                                .error (.failed .invalidFile)) ∧
                                                                                          (commGrid = vals grid_s →
                                                                                            -- Canonical buffer reservation inside header()
                                                                                            ∀ allocCanon : Fin k → Bool,
                                                                                              (allocCanon r = false →
                                                                                                ∀ parseLocal : Fin k → ChunkedScanOutcome,
                                                                                                  parseLocal r = .allocFailed geom.header_len.val →
                                                                                                  ∃ wP : Fin k → Std.I32,
                                                                                                    (∀ s, phase_word (parseLocal s).isOk = ok (wP s)) ∧
                                                                                                    ∀ redP : Std.I32,
                                                                                                      [redP.val] = sem.allreduceMin (fun s => [(wP s).val]) r →
                                                                                                      ∃ pOk, phase_passed redP = ok pOk ∧ pOk = false ∧
                                                                                                      agreeScanLocal parseLocal pOk r = .allocFailed geom.header_len.val) ∧
                                                                                              (allocCanon r = true →
                                                                                                ∀ {R : Type} (inst : ChunkedRanks R) (source : R)
                                                                                                  (canonBuf : Slice Std.U8) (my_rank : Std.Usize)
                                                                                                  (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ),
                                                                                                  canonBuf.length = geom.header_len.val →
                                                                                                  my_rank.val < ranks.val →
                                                                                                  ValidRankSource inst ranks.val grid_s.length coordsOf partsOf →
                                                                                                  (∀ rk < ranks.val, (coordsOf rk).length = grid_s.length ∧
                                                                                                    ∀ j < grid_s.length, (coordsOf rk)[j]! < (vals grid_s)[j]! ∧
                                                                                                      partsOf rk j = (partStart (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf rk)[j]!,
                                                                                                        partEnd (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf rk)[j]!)) →
                                                                                                  ∃ res b' s',
                                                                                                    chunked_header_table inst canonBuf code width_u g_s x_s grid_s d_s p_s
                                                                                                      ranks my_rank geom.end source = ok (res, b', s') ∧
                                                                                                    (∀ err, res = .Err err →
                                                                                                      ∀ tableOk,
                                                                                                        (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val false tableOk).read =
                                                                                                          .error (.failed .invalidFile)) ∧
                                                                                                    (∀ rk, res = .Ok rk →
                                                                                                      let nonMarkerOk := decide ((toBytes b').length = (toBytes (hdrOut r)).length ∧
                                                                                                        (toBytes b').take 80 = (toBytes (hdrOut r)).take 80 ∧
                                                                                                        (toBytes b').drop 88 = (toBytes (hdrOut r)).drop 88)
                                                                                                      (toBytes b' = toBytes (hdrOut r) ↔
                                                                                                        nonMarkerOk = true ∧ wordAt (hdrIn 0).val 80 = 1) ∧
                                                                                                      let localOutcome : ChunkedScanOutcome :=
                                                                                                        if decide (toBytes b' = toBytes (hdrOut r))
                                                                                                        then .ok code.val width.val (toBytes b') rk.count.val rk.offset.val geom.end.val
                                                                                                        else .invalidFile
                                                                                                      localOutcome.toHeaderCheck =
                                                                                                        some (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val true nonMarkerOk).read ∧
                                                                                                      -- Final agree_local(c, parse(c, &b, size), "chunked preparation")
                                                                                                      ∀ parseLocal : Fin k → ChunkedScanOutcome,
                                                                                                        parseLocal r = localOutcome →
                                                                                                        ∃ wP : Fin k → Std.I32,
                                                                                                          (∀ s, phase_word (parseLocal s).isOk = ok (wP s)) ∧
                                                                                                          ∀ redP : Std.I32,
                                                                                                            [redP.val] = sem.allreduceMin (fun s => [(wP s).val]) r →
                                                                                                            ∃ pOk, phase_passed redP = ok pOk ∧
                                                                                                              (pOk = true ↔ ∀ s, (parseLocal s).isOk = true) ∧
                                                                                                              agreeScanLocal parseLocal pOk r =
                                                                                                                if pOk then localOutcome
                                                                                                                else if localOutcome.isOk then .precondition .preparation
                                                                                                                else localOutcome))))))))))))))) := by
  obtain ⟨wSz, hwSz, hSz⟩ := phase_step sem (fun s => (sizeOpt s).isSome) r
  refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
  obtain ⟨szOk, hszOk, hszIff⟩ := hSz redSz hredSz
  refine ⟨szOk, hszOk, hszIff, ?_, ?_⟩
  · intro hszF
    refine ⟨?_, ?_⟩
    · by_contra hno
      have hall : ∀ s, (sizeOpt s).isSome = true := fun s =>
        Option.isSome_iff_ne_none.mpr fun hn => hno ⟨s, hn⟩
      have := hszIff.mpr hall; rw [hszF] at this; cases this
    · unfold agreeScanLocal; rw [hszF]; cases h : sizeOpt r <;> simp [h, ChunkedScanOutcome.isOk]
  · intro _ size _ allocPfx
    obtain ⟨wAP, hwAP, hAP⟩ := phase_step sem allocPfx r
    refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
    obtain ⟨apOk, hapOk, hapIff⟩ := hAP redAP hredAP
    refine ⟨apOk, hapOk, hapIff, ?_, ?_⟩
    · intro hapF
      refine ⟨?_, ?_⟩
      · by_contra hno
        have hall : ∀ s, allocPfx s = true := fun s =>
          Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
        have := hapIff.mpr hall; rw [hapF] at this; cases this
      · unfold agreeScanLocal; rw [hapF]; cases h : allocPfx r <;> simp [h, ChunkedScanOutcome.isOk]
    · intro _ pfxReadOk
      obtain ⟨wPR, hwPR, hPR⟩ := phase_step sem pfxReadOk r
      refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
      obtain ⟨prOk, hprOk, hprIff⟩ := hPR redPR hredPR
      refine ⟨prOk, hprOk, hprIff, ?_, ?_⟩
      · intro hprF
        refine ⟨?_, by simp [hprF]⟩
        by_contra hno
        have hall : ∀ s, pfxReadOk s = true := fun s =>
          Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
        have := hprIff.mpr hall; rw [hprF] at this; cases this
      · intro _ pfxIn pfxOut hpfxLen hbpfx
        have hpfxEq := bcast_slice_val_eq sem 0 96 pfxIn pfxOut hpfxLen hbpfx
        choose vp hvp hvpv using fun s => chunked_validate_prefix_refines_spec (pfxOut s) (size s)
        have hvpv0 : ∀ s, resultVal (·.val) (vp s) = toResult (validatePrefixSpec (pfxIn 0).val (size s).val) :=
          fun s => by have := hvpv s; rwa [hpfxEq s] at this
        set vpLocal : Fin k → ChunkedScanOutcome := fun s =>
          match vp s with | .Ok _ => .ok 0 0 [] 0 0 0 | .Err _ => .invalidFile
        obtain ⟨wVP, hwVP, hVP⟩ := phase_step sem (fun s => (vpLocal s).isOk) r
        refine ⟨hpfxEq, vp, fun s => ⟨hvp s, hvpv0 s⟩, wVP, hwVP, fun redVP hredVP => ?_⟩
        obtain ⟨vpOk, hvpOk, hvpIff⟩ := hVP redVP hredVP
        have hvpIff' : vpOk = true ↔ ∀ s, ∃ l, vp s = .Ok l := by
          rw [hvpIff]
          constructor
          · intro h s; have hs := h s
            cases hvs : vp s with
            | Ok l => exact ⟨l, rfl⟩
            | Err _ => simp [vpLocal, hvs, ChunkedScanOutcome.isOk] at hs
          · intro h s; obtain ⟨l, hl⟩ := h s; simp [vpLocal, hl, ChunkedScanOutcome.isOk]
        refine ⟨vpOk, hvpOk, hvpIff', ?_, ?_, ?_⟩
        · intro hlt96
          have hallErr : ∀ s, vp s = .Err .InvalidChunkedMetadata := fun s => by
            have hspec := hvpv0 s
            unfold validatePrefixSpec toResult at hspec
            have hnot : ¬ ((pfxIn 0).val.length = PublicChunkedPrefixBytes ∧
                wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧ wordAt (pfxIn 0).val 8 = 4 ∧
                PublicChunkedPrefixBytes ≤ wordAt (pfxIn 0).val 16 ∧ wordAt (pfxIn 0).val 16 ≤ 1048576 ∧
                wordAt (pfxIn 0).val 16 ≤ (size s).val) := by
              intro h; have := hlt96 s; simp only [PublicChunkedPrefixBytes] at h; omega
            rw [ite_eq_right hnot] at hspec
            cases hvps : vp s with
            | Ok _ => rw [hvps] at hspec; cases hspec
            | Err e => rw [hvps] at hspec; simp [resultVal] at hspec; subst hspec; rfl
          have hvpF : vpOk = false := Bool.eq_false_iff.mpr fun ht => by
            obtain ⟨l, hl⟩ := hvpIff'.mp ht r; rw [hallErr r] at hl; cases hl
          refine ⟨hvpF, ?_⟩
          unfold agreeScanLocal; rw [hvpF]; simp [hallErr r, ChunkedScanOutcome.isOk]
        · intro hvpF
          refine ⟨?_, ?_⟩
          · unfold agreeScanLocal; rw [hvpF]
            cases hvr : vp r <;> simp [hvr, ChunkedScanOutcome.isOk]
          · intro e hve hdr ranksOk tableOk
            have hspec := hvpv0 r
            rw [hve] at hspec
            unfold validatePrefixSpec toResult at hspec
            by_cases hv : (pfxIn 0).val.length = PublicChunkedPrefixBytes ∧
                wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧
                wordAt (pfxIn 0).val 8 = 4 ∧ PublicChunkedPrefixBytes ≤ wordAt (pfxIn 0).val 16 ∧
                wordAt (pfxIn 0).val 16 ≤ 1048576 ∧ wordAt (pfxIn 0).val 16 ≤ (size r).val
            · rw [ite_eq_left hv] at hspec; cases hspec
            · by_cases hmv : wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧ wordAt (pfxIn 0).val 8 = 4
              · have hfail : ¬ (96 ≤ wordAt (pfxIn 0).val 16 ∧ wordAt (pfxIn 0).val 16 ≤ 1048576 ∧
                    wordAt (pfxIn 0).val 16 ≤ (size r).val) := fun h3 =>
                  hv ⟨by simpa [PublicChunkedPrefixBytes] using hpfxLen 0, hmv.1, hmv.2, h3.1, h3.2.1, h3.2.2⟩
                apply chunkedHeader_read_false_len
                · simp only [chunkedHeaderOf, decide_eq_true hmv.1, beq_iff_eq.mpr hmv.2, Bool.and_self]
                · exact decide_eq_false fun h => hfail ⟨h.1, h.2.1, h.2.2.1⟩
              · apply chunkedHeader_read_false_head
                simp only [chunkedHeaderOf, Bool.and_eq_false_iff, decide_eq_false_iff_not, beq_eq_false_iff_ne]
                by_cases hm : wordAt (pfxIn 0).val 0 = leValue chunkedMagic
                · exact Or.inr fun hev => hmv ⟨hm, hev⟩
                · exact Or.inl hm
        · intro hvpT
          have hallOk := hvpIff'.mp hvpT
          obtain ⟨len, hlenR⟩ := hallOk r
          have hspecS : ∀ s, ∃ l, vp s = .Ok l ∧ l.val = wordAt (pfxIn 0).val 16 ∧
              wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧ wordAt (pfxIn 0).val 8 = 4 ∧
              96 ≤ wordAt (pfxIn 0).val 16 ∧ wordAt (pfxIn 0).val 16 ≤ 1048576 ∧
              wordAt (pfxIn 0).val 16 ≤ (size s).val := fun s => by
            obtain ⟨l, hl⟩ := hallOk s
            have hs := hvpv0 s
            rw [hl] at hs
            unfold validatePrefixSpec toResult at hs
            by_cases hv : (pfxIn 0).val.length = PublicChunkedPrefixBytes ∧
                wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧
                wordAt (pfxIn 0).val 8 = 4 ∧ PublicChunkedPrefixBytes ≤ wordAt (pfxIn 0).val 16 ∧
                wordAt (pfxIn 0).val 16 ≤ 1048576 ∧ wordAt (pfxIn 0).val 16 ≤ (size s).val
            · rw [ite_eq_left hv] at hs
              simp only [resultVal, core.result.Result.Ok.injEq] at hs
              exact ⟨l, hl, hs, hv.2.1, hv.2.2.1, hv.2.2.2.1, hv.2.2.2.2.1, hv.2.2.2.2.2⟩
            · rw [ite_eq_right hv] at hs; cases hs
          obtain ⟨len', hlenR', hlenEq, hmag, hver, h96, hmax, hleR⟩ := hspecS r
          rw [hlenR, core.result.Result.Ok.injEq] at hlenR'; subst hlenR'
          have hallSame : ∀ s, vp s = .Ok len := fun s => by
            obtain ⟨l, hl, hlv, -⟩ := hspecS s
            have : l = len := UScalar.eq_of_val_eq (hlv.trans hlenEq.symm)
            rwa [← this]
          have h96' : 96 ≤ len.val := by omega
          have hmax' : len.val ≤ 1048576 := by omega
          have hleAll : ∀ s, len.val ≤ (size s).val := fun s => by
            obtain ⟨_, _, _, _, _, _, _, hleS⟩ := hspecS s; omega
          refine ⟨len, hallSame, hlenEq, h96', hmax', hleAll, fun allocHdr => ?_⟩
          obtain ⟨wAH, hwAH, hAH⟩ := phase_step sem allocHdr r
          refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
          obtain ⟨ahOk, hahOk, hahIff⟩ := hAH redAH hredAH
          refine ⟨ahOk, hahOk, hahIff, ?_, ?_⟩
          · intro hahF
            refine ⟨?_, ?_⟩
            · by_contra hno
              have hall : ∀ s, allocHdr s = true := fun s =>
                Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
              have := hahIff.mpr hall; rw [hahF] at this; cases this
            · unfold agreeScanLocal; rw [hahF]; cases h : allocHdr r <;> simp [h, ChunkedScanOutcome.isOk]
          · intro _ hdrReadOk
            obtain ⟨wHR, hwHR, hHR⟩ := phase_step sem hdrReadOk r
            refine ⟨wHR, hwHR, fun redHR hredHR => ?_⟩
            obtain ⟨hrOk, hhrOk, hhrIff⟩ := hHR redHR hredHR
            refine ⟨hrOk, hhrOk, hhrIff, ?_, ?_⟩
            · intro hhrF
              refine ⟨?_, by simp [hhrF]⟩
              by_contra hno
              have hall : ∀ s, hdrReadOk s = true := fun s =>
                Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
              have := hhrIff.mpr hall; rw [hhrF] at this; cases this
            · intro _ hdrIn hdrOut hhdrLen hhdrTake hbhdr
              have hhdrEq := bcast_slice_val_eq sem 0 len.val hdrIn hdrOut hhdrLen hbhdr
              choose sh hsh hshv using fun s => chunked_parse_scalar_header_refines_spec (hdrOut s) (size s)
              have hshv0 : ∀ s, resultVal (fun p => (p.1.val, p.2.val)) (sh s) =
                  toResult (parseScalarHeaderSpec (hdrIn 0).val (size s).val) :=
                fun s => by have := hshv s; rwa [hhdrEq s] at this
              have hmagH : wordAt (hdrIn 0).val 0 = leValue chunkedMagic := by
                rw [wordAt_take96 _ _ (hpfxLen 0) hhdrTake 0 (by decide)]; exact hmag
              have hverH : wordAt (hdrIn 0).val 8 = 4 := by
                rw [wordAt_take96 _ _ (hpfxLen 0) hhdrTake 8 (by decide)]; exact hver
              have hlenH : wordAt (hdrIn 0).val 16 = (hdrIn 0).val.length := by
                rw [wordAt_take96 _ _ (hpfxLen 0) hhdrTake 16 (by decide), ← hlenEq]; exact (hhdrLen 0).symm
              refine ⟨hhdrEq, sh, fun s => ⟨hsh s, hshv0 s⟩, ?_, ?_⟩
              · intro e hse ranksOk tableOk
                have hspec := hshv0 r
                rw [hse] at hspec
                unfold parseScalarHeaderSpec toResult at hspec
                by_cases hps : PublicChunkedPrefixBytes ≤ (hdrIn 0).val.length ∧
                    wordAt (hdrIn 0).val 0 = leValue chunkedMagic ∧
                    wordAt (hdrIn 0).val 8 = 4 ∧ wordAt (hdrIn 0).val 16 = (hdrIn 0).val.length ∧
                    wordAt (hdrIn 0).val 24 = (size r).val ∧ wordAt (hdrIn 0).val 32 ≤ Usize.max ∧
                    wordAt (hdrIn 0).val 40 ≤ Usize.max
                · rw [ite_eq_left hps] at hspec; cases hspec
                · have hfail : ¬ (wordAt (hdrIn 0).val 24 = (size r).val ∧ wordAt (hdrIn 0).val 32 ≤ Usize.max ∧
                      wordAt (hdrIn 0).val 40 ≤ Usize.max) := fun h3 =>
                    hps ⟨by rw [show (hdrIn 0).val.length = len.val from hhdrLen 0]; exact h96',
                      hmagH, hverH, hlenH, h3.1, h3.2.1, h3.2.2⟩
                  apply chunkedHeader_read_false_len
                  · simp only [chunkedHeaderOf, decide_eq_true hmag, beq_iff_eq.mpr hver, Bool.and_self]
                  · exact decide_eq_false fun h => hfail ⟨h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩
              · intro code width hshOk
                have hspec := hshv0 r
                rw [hshOk] at hspec
                unfold parseScalarHeaderSpec toResult at hspec
                by_cases hps : PublicChunkedPrefixBytes ≤ (hdrIn 0).val.length ∧
                    wordAt (hdrIn 0).val 0 = leValue chunkedMagic ∧
                    wordAt (hdrIn 0).val 8 = 4 ∧ wordAt (hdrIn 0).val 16 = (hdrIn 0).val.length ∧
                    wordAt (hdrIn 0).val 24 = (size r).val ∧ wordAt (hdrIn 0).val 32 ≤ Usize.max ∧
                    wordAt (hdrIn 0).val 40 ≤ Usize.max
                swap
                · rw [ite_eq_right hps] at hspec; cases hspec
                rw [ite_eq_left hps] at hspec
                simp only [resultVal, core.result.Result.Ok.injEq, Prod.mk.injEq] at hspec
                obtain ⟨hcodeEq, hwidthEq⟩ := hspec
                obtain ⟨sw, rw_, st, hsw, hrw, hst, hsc⟩ := scalar_status_chunked_eq code width
                have hheadOk : ∀ ranksOk tableOk : Bool,
                    (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val ranksOk tableOk).read =
                      (checkType code.val width.val >>= fun _ =>
                        require ranksOk (.failed .invalidFile) >>= fun _ =>
                        require (tableOk && (wordAt (hdrIn 0).val 80 == 1)) (.failed .invalidFile)) := by
                  intro ranksOk tableOk
                  unfold ChunkedHeader.read chunkedHeaderOf
                  dsimp only
                  rw [decide_eq_true hmag, beq_iff_eq.mpr hver, Bool.and_self, require_true,
                    decide_eq_true ⟨h96, hmax, hleR, hps.2.2.2.2.1, hps.2.2.2.2.2.1, hps.2.2.2.2.2.2⟩,
                    require_true, ← hcodeEq, ← hwidthEq]
                  rfl
                refine ⟨hcodeEq, hwidthEq, sw, rw_, st, hsw, hrw, hst, ?_, ?_⟩
                · intro hne ranksOk tableOk
                  rw [hheadOk, ← hsc]
                  cases st with
                  | Supported => exact absurd rfl hne
                  | Retired => rfl
                  | Unknown => rfl
                · intro hsup
                  subst hsup
                  have hchkOk : checkType code.val width.val = .ok () := by rw [← hsc]; rfl
                  obtain ⟨pr, hpr, hprv⟩ := chunked_parse_ranks_refines_spec (hdrOut r)
                  have hprv0 : resultVal (fun p => (p.1.val, p.2.1.val, p.2.2.val)) pr =
                      toResult (parseRanksSpec (hdrIn 0).val) := by rwa [hhdrEq r] at hprv
                  refine ⟨pr, hpr, hprv0, ?_, ?_⟩
                  · intro e _ tableOk; rw [hheadOk, hchkOk]; rfl
                  · intro n e_r m hprOk
                    rw [hprOk] at hprv0
                    unfold parseRanksSpec toResult at hprv0
                    by_cases hrp : PublicChunkedPrefixBytes ≤ (hdrIn 0).val.length ∧
                        wordAt (hdrIn 0).val 48 ≤ 1024 ∧ wordAt (hdrIn 0).val 56 ≤ 1024 ∧
                        wordAt (hdrIn 0).val 64 ≤ 1024
                    swap
                    · rw [ite_eq_right hrp] at hprv0; cases hprv0
                    rw [ite_eq_left hrp] at hprv0
                    simp only [resultVal, core.result.Result.Ok.injEq, Prod.mk.injEq] at hprv0
                    have hnB : n.val ≤ 1024 := by omega
                    have heB : e_r.val ≤ 1024 := by omega
                    have hmB : m.val ≤ 1024 := by omega
                    have hhdrOutLen : (hdrOut r).length = len.val := by
                      change (hdrOut r).val.length = len.val
                      rw [hhdrEq r]; exact hhdrLen 0
                    obtain ⟨hoob, hinb⟩ := chunked_read_array_words (hdrOut r) (by omega) n.val e_r.val m.val hnB heB hmB
                    refine ⟨hnB, heB, hmB, ?_, ?_⟩
                    · intro hgt
                      obtain ⟨j, hj, hjNone⟩ := hoob (by rw [hhdrOutLen]; exact hgt)
                      exact ⟨j, hj, hjNone, fun _ => by rw [hheadOk, hchkOk]; rfl⟩
                    · intro hle
                      have hinb' := hinb (by rw [hhdrOutLen]; exact hle)
                      refine ⟨fun j hj => ?_, fun _ _ => by rw [hheadOk, hchkOk]; rfl, ?_⟩
                      · obtain ⟨w, hw, hwv⟩ := hinb' j hj
                        exact ⟨w, hw, by rwa [hhdrEq r] at hwv⟩
                      · intro g_s x_s grid_s d_s p_s width_u _ _
                        obtain ⟨gr, hgr, _, htbl⟩ := chunked_header_table_final code width_u ranks g_s x_s grid_s d_s p_s
                        refine ⟨gr, hgr, fun _ _ _ => by rw [hheadOk, hchkOk]; rfl, ?_⟩
                        intro geom hgrok commGrid
                        refine ⟨fun _ _ => by rw [hheadOk, hchkOk]; rfl, fun _ allocCanon => ⟨?_, ?_⟩⟩
                        · intro _ parseLocal hloc
                          obtain ⟨wP, hwP, hP⟩ := phase_step sem (fun s => (parseLocal s).isOk) r
                          refine ⟨wP, hwP, fun redP hredP => ?_⟩
                          obtain ⟨pOk, hpOk, hpIff⟩ := hP redP hredP
                          have hpF : pOk = false := Bool.eq_false_iff.mpr fun ht => by
                            have := hpIff.mp ht r; rw [hloc] at this; simp [ChunkedScanOutcome.isOk] at this
                          refine ⟨pOk, hpOk, hpF, ?_⟩
                          unfold agreeScanLocal; rw [hpF, hloc]; rfl
                        · intro _ R inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
                          obtain ⟨res, b', s', hres, _, hokb, -, -⟩ :=
                            htbl geom hgrok inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
                          refine ⟨res, b', s', hres, fun _ _ _ => by rw [hheadOk, hchkOk]; rfl, fun rk hrok => ?_⟩
                          obtain ⟨hb'eq, -, -⟩ := hokb rk hrok
                          set W := headerWords code.val width_u.val (vals g_s) (vals x_s) (vals grid_s)
                            (vals d_s) (vals p_s) coordsOf partsOf ranks.val geom.header_len.val geom.end.val
                            ((List.range ranks.val).map fun r =>
                              chunkedRankCount (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (coordsOf r))
                          have hW12 : 12 ≤ W.length := by
                            simp only [W, headerWords, List.length_append, List.length_cons, List.length_nil]; omega
                          have hW10 : W[10]! = 1 := by simp [W, headerWords]
                          have hb96 : 96 ≤ (toBytes b').length := by
                            rw [hb'eq, flatten_le64_length]; omega
                          have hbmk : ((toBytes b').drop 80).take 8 = le64 1 := by
                            rw [hb'eq]; exact flatten_le64_commit_word W hW12 hW10
                          have hsplit := bytes_eq_iff_nonMarker_and_marker (toBytes b') (toBytes (hdrOut r)) hb96 hbmk
                          have hmkIff : ((toBytes (hdrOut r)).drop 80).take 8 = le64 1 ↔
                              wordAt (hdrIn 0).val 80 = 1 := by
                            have h88 : 88 ≤ (hdrOut r).val.length := by
                              have h0 := hhdrLen 0; rw [hhdrEq r]; simp only [Slice.length] at h0; omega
                            simpa [hhdrEq r] using chunked_marker_word_iff (hdrOut r) h88
                          have heqIff : toBytes b' = toBytes (hdrOut r) ↔
                              decide ((toBytes b').length = (toBytes (hdrOut r)).length ∧
                                (toBytes b').take 80 = (toBytes (hdrOut r)).take 80 ∧
                                (toBytes b').drop 88 = (toBytes (hdrOut r)).drop 88) = true ∧
                              wordAt (hdrIn 0).val 80 = 1 := by
                            rw [hsplit, decide_eq_true_eq, hmkIff]
                          refine ⟨heqIff, ?_, ?_⟩
                          · rw [hheadOk, hchkOk]
                            set nonM := decide ((toBytes b').length = (toBytes (hdrOut r)).length ∧
                              (toBytes b').take 80 = (toBytes (hdrOut r)).take 80 ∧
                              (toBytes b').drop 88 = (toBytes (hdrOut r)).drop 88)
                            by_cases hbm : toBytes b' = toBytes (hdrOut r)
                            · have hpair := heqIff.mp hbm
                              simp only [hbm, decide_true, ↓reduceIte, ChunkedScanOutcome.toHeaderCheck,
                                hpair.1, hpair.2, beq_self_eq_true, Bool.and_self, require_true]
                              rfl
                            · have hnot : ¬ (nonM = true ∧ wordAt (hdrIn 0).val 80 = 1) :=
                                fun h => hbm (heqIff.mpr h)
                              have hcond : (nonM && (wordAt (hdrIn 0).val 80 == 1)) = false := by
                                rw [Bool.and_eq_false_iff]; by_cases h1 : nonM = true
                                · right; exact beq_false_of_ne fun h2 => hnot ⟨h1, h2⟩
                                · left; exact Bool.eq_false_iff.mpr h1
                              simp only [hbm, decide_false, Bool.false_eq_true, ↓reduceIte,
                                ChunkedScanOutcome.toHeaderCheck, hcond, require_true]
                              rfl
                          · intro parseLocal hloc
                            obtain ⟨wP, hwP, hP⟩ := phase_step sem (fun s => (parseLocal s).isOk) r
                            refine ⟨wP, hwP, fun redP hredP => ?_⟩
                            obtain ⟨pOk, hpOk, hpIff⟩ := hP redP hredP
                            refine ⟨pOk, hpOk, hpIff, ?_⟩
                            unfold agreeScanLocal; rw [hloc]

/-! ## 6. `IoChunkedRaw.chunkedScan` at `chunked::scan` (Row 8) -/

/-- **`IoChunkedRaw.chunkedScan`** at `chunked::scan` (`domain=all`):
Refines `chunked::scan` completely under `MpiSemantics`, deriving `ChunkedFileView` (`framingOk`,
`writer`, `marker`) directly from the broadcast header bytes instead of assuming any byte/layout
equivalence or `f.framingOk = false`:
- Models BOTH observed `< 96B` short-file routes:
  - Route A (prefix read fails `agree_phase`, e.g. Open MPI `n=1,2`): returns
    `.precondition .metadataRead`, projecting via `toModelFailure` to `some .collectivePrecondition`
    (`= chunkedScan f ...` when `available < 96`).
  - Route B (OMPIO `n>=4` zero-padded EOF count=96 with `size < 96`): `chunked_validate_prefix`
    rejects on every rank, returning `.invalidFile`.
- Retains `ChunkedScanOutcome.unsupportedScalar code` on retired scalar codes (deriving
  `framingOk = false` from `checkType code width ≠ .ok ()`, projecting to `some .invalidFile`).
- Threads ALL `2*n + e + 2*m` `read_u64_le` + `usize::try_from` word reads (including OOB like
  96B `N=1` and 32-bit overflow) into `chunked_header_geometry`, canonical buffer reservation,
  `chunked_header_table`, and final `agree_local`.
- When `chunked_header_geometry` succeeds with `m = M_comm`, constructs `writerLayout` and
  `f := ⟨(size r).val, framingOk, writerLayout, wordAt hdr 80⟩` directly from `hdr` and PROVES
  `toBytes b' = toBytes hdr ↔ chunkedScan f commGrid commRankCoord = none`! -/
theorem chunkedScan_final (sem : MpiSemantics k) {M_comm : ℕ}
    (ranks : Std.Usize) (hranks : ranks.val = k)
    (commGrid : Fin M_comm → ℕ) (commRankCoord : Fin k → Fin M_comm → ℕ)
    (sizeOpt : Fin k → Option Std.Usize) (r : Fin k) :
    -- Stage 1: prepared(c, file_get_size -> usize)
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word (sizeOpt s).isSome = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szOk, phase_passed redSz = ok szOk ∧
          (szOk = true ↔ ∀ s, (sizeOpt s).isSome = true) ∧
          (szOk = false →
            (∃ s, sizeOpt s = none) ∧
            agreeScanLocal (fun s => if (sizeOpt s).isSome then .ok 0 0 [] 0 0 0 else .invalidFile) szOk r =
              if (sizeOpt r).isSome then .precondition .preparation else .invalidFile) ∧
          -- Stage 2a: metadata(0, 96) alloc
          (szOk = true →
            ∀ size : Fin k → Std.Usize, (∀ s, sizeOpt s = some (size s)) →
            ∀ allocPfx : Fin k → Bool,
              ∃ wAP : Fin k → Std.I32,
                (∀ s, phase_word (allocPfx s) = ok (wAP s)) ∧
                ∀ redAP : Std.I32,
                  [redAP.val] = sem.allreduceMin (fun s => [(wAP s).val]) r →
                  ∃ apOk, phase_passed redAP = ok apOk ∧
                    (apOk = true ↔ ∀ s, allocPfx s = true) ∧
                    (apOk = false →
                      (∃ s, allocPfx s = false) ∧
                      agreeScanLocal (fun s => if allocPfx s then .ok 0 0 [] 0 0 0 else .allocFailed 96) apOk r =
                        if allocPfx r then .precondition .preparation else .allocFailed 96) ∧
                    -- Stage 2b: root_read_broadcast(0, 96)
                    (apOk = true →
                      ∀ pfxReadOk : Fin k → Bool,
                        ∃ wPR : Fin k → Std.I32,
                          (∀ s, phase_word (pfxReadOk s) = ok (wPR s)) ∧
                          ∀ redPR : Std.I32,
                            [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                            ∃ prOk, phase_passed redPR = ok prOk ∧
                              (prOk = true ↔ ∀ s, pfxReadOk s = true) ∧
                              -- Short-file Route A (pfxReadOk fails): CollectivePrecondition("chunked metadata read")
                              (prOk = false →
                                (∃ s, pfxReadOk s = false) ∧
                                (∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (fr : Bool) (mk : ℕ),
                                  (size r).val < 96 →
                                  (ChunkedScanOutcome.precondition .metadataRead).toModelFailure =
                                    chunkedScan ⟨(size r).val, fr, L, mk⟩ commGrid commRankCoord)) ∧
                              -- Stage 3: bcast 0 prefix + prepared(c, chunked_validate_prefix(&prefix, size s))
                              (prOk = true →
                                ∀ (pfxIn pfxOut : Fin k → Slice Std.U8),
                                  (∀ s, (pfxIn s).length = 96) →
                                  (∀ s, wireU8 (pfxOut s) = sem.bcast 0 (fun t => wireU8 (pfxIn t)) s) →
                                  (∀ s, (pfxOut s).val = (pfxIn 0).val) ∧
                                  ∃ vp : Fin k → core.result.Result Std.Usize MpiProtocolKernelError,
                                    (∀ s, chunked_validate_prefix (pfxOut s) (size s) = ok (vp s) ∧
                                      resultVal (·.val) (vp s) = toResult (validatePrefixSpec (pfxIn 0).val (size s).val)) ∧
                                    let vpLocal : Fin k → ChunkedScanOutcome := fun s =>
                                      match vp s with | .Ok _ => .ok 0 0 [] 0 0 0 | .Err _ => .invalidFile
                                    ∃ wVP : Fin k → Std.I32,
                                      (∀ s, phase_word (vpLocal s).isOk = ok (wVP s)) ∧
                                      ∀ redVP : Std.I32,
                                        [redVP.val] = sem.allreduceMin (fun s => [(wVP s).val]) r →
                                        ∃ vpOk, phase_passed redVP = ok vpOk ∧
                                          (vpOk = true ↔ ∀ s, ∃ l, vp s = .Ok l) ∧
                                          -- A native full prefix count on a short file reaches prefix validation.
                                          ((∀ s, (size s).val < 96) →
                                            vpOk = false ∧ agreeScanLocal vpLocal vpOk r = .invalidFile ∧
                                            (∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (fr : Bool) (mk : ℕ),
                                              chunkedScan ⟨(size r).val, fr, L, mk⟩ commGrid commRankCoord =
                                                some .collectivePrecondition ∧
                                              (agreeScanLocal vpLocal vpOk r).toModelFailure ≠
                                                chunkedScan ⟨(size r).val, fr, L, mk⟩ commGrid commRankCoord)) ∧
                                          (vpOk = false →
                                            agreeScanLocal vpLocal vpOk r =
                                              (match vp r with | .Ok _ => .precondition .preparation | .Err _ => .invalidFile) ∧
                                            (∀ e, vp r = .Err e → 96 ≤ (size r).val →
                                              ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                ChunkedScanOutcome.invalidFile.toModelFailure =
                                                  chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord)) ∧
                                          -- Stage 4: metadata(0, len)
                                          (vpOk = true →
                                            ∃ len : Std.Usize,
                                              (∀ s, vp s = .Ok len) ∧
                                              len.val = wordAt (pfxIn 0).val 16 ∧
                                              96 ≤ len.val ∧ len.val ≤ 1048576 ∧
                                              (∀ s, len.val ≤ (size s).val) ∧
                                              ∀ allocHdr : Fin k → Bool,
                                                ∃ wAH : Fin k → Std.I32,
                                                  (∀ s, phase_word (allocHdr s) = ok (wAH s)) ∧
                                                  ∀ redAH : Std.I32,
                                                    [redAH.val] = sem.allreduceMin (fun s => [(wAH s).val]) r →
                                                    ∃ ahOk, phase_passed redAH = ok ahOk ∧
                                                      (ahOk = true ↔ ∀ s, allocHdr s = true) ∧
                                                      (ahOk = false →
                                                        (∃ s, allocHdr s = false) ∧
                                                        agreeScanLocal (fun s => if allocHdr s then .ok 0 0 [] 0 0 0 else .allocFailed len.val) ahOk r =
                                                          if allocHdr r then .precondition .preparation else .allocFailed len.val) ∧
                                                      (ahOk = true →
                                                        ∀ hdrReadOk : Fin k → Bool,
                                                          ∃ wHR : Fin k → Std.I32,
                                                            (∀ s, phase_word (hdrReadOk s) = ok (wHR s)) ∧
                                                            ∀ redHR : Std.I32,
                                                              [redHR.val] = sem.allreduceMin (fun s => [(wHR s).val]) r →
                                                              ∃ hrOk, phase_passed redHR = ok hrOk ∧
                                                                (hrOk = true ↔ ∀ s, hdrReadOk s = true) ∧
                                                                (hrOk = false →
                                                                  (∃ s, hdrReadOk s = false) ∧
                                                                  (if hrOk then ChunkedScanOutcome.invalidFile else .precondition .metadataRead) =
                                                                    .precondition .metadataRead) ∧
                                                                -- Stage 5: bcast 0 full header + prepared(c, parse)
                                                                (hrOk = true →
                                                                  ∀ (hdrIn hdrOut : Fin k → Slice Std.U8),
                                                                    (∀ s, (hdrIn s).length = len.val) →
                                                                    (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                                                    (∀ s, wireU8 (hdrOut s) = sem.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                                                    (∀ s, (hdrOut s).val = (hdrIn 0).val) ∧
                                                                    ∃ sh : Fin k → core.result.Result (Std.U64 × Std.U64) MpiProtocolKernelError,
                                                                      (∀ s, chunked_parse_scalar_header (hdrOut s) (size s) = ok (sh s) ∧
                                                                        resultVal (fun p => (p.1.val, p.2.val)) (sh s) =
                                                                          toResult (parseScalarHeaderSpec (hdrIn 0).val (size s).val)) ∧
                                                                      (∀ e, sh r = .Err e →
                                                                        ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                          ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                            chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord) ∧
                                                                      (∀ code width, sh r = .Ok (code, width) →
                                                                        ∃ sw rw st,
                                                                          ScalarCodeKernel.scalar_width code = ok sw ∧
                                                                          FormatKernel.retired_scalar_width code = ok rw ∧
                                                                          scalar_status (widthU64 sw) (widthU64 rw) width false = ok st ∧
                                                                          -- Retired scalar: retains UnsupportedScalar { code } and DERIVES checkType ≠ ok (framingOk = false)
                                                                          (st = .Retired →
                                                                            checkType code.val width.val = .error (.unsupportedScalar code.val) ∧
                                                                            ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                              (ChunkedScanOutcome.unsupportedScalar code.val).toModelFailure =
                                                                                chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord) ∧
                                                                          (st = .Unknown →
                                                                            checkType code.val width.val = .error (.failed .invalidFile) ∧
                                                                            ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                              ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord) ∧
                                                                          (st = .Supported →
                                                                            ∃ pr, chunked_parse_ranks (hdrOut r) = ok pr ∧
                                                                              resultVal (fun p => (p.1.val, p.2.1.val, p.2.2.val)) pr =
                                                                                toResult (parseRanksSpec (hdrIn 0).val) ∧
                                                                              (∀ e, pr = .Err e →
                                                                                ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                                  ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                    chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord) ∧
                                                                              (∀ n e_r m, pr = .Ok (n, e_r, m) →
                                                                                ∃ (hnB : n.val ≤ 1024) (heB : e_r.val ≤ 1024) (hmB : m.val ≤ 1024),
                                                                                -- Word reads: OOB exit (e.g. 96B N=1) + in-bounds + 32-bit overflow exit
                                                                                (96 + 8 * (2 * n.val + e_r.val + 2 * m.val) > len.val →
                                                                                  ∃ j, ∃ hj : j < 2 * n.val + e_r.val + 2 * m.val,
                                                                                    let off : Std.Usize := UScalar.ofNatCore ((12 + j) * 8)
                                                                                      (Nat.lt_of_le_of_lt (by have := usize_max_ge; omega) usize_max_lt_pow)
                                                                                    read_u64_le (hdrOut r) off = ok none ∧
                                                                                    ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                                      ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                        chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord) ∧
                                                                                (96 + 8 * (2 * n.val + e_r.val + 2 * m.val) ≤ len.val →
                                                                                  (∀ j (hj : j < 2 * n.val + e_r.val + 2 * m.val),
                                                                                    let off : Std.Usize := UScalar.ofNatCore ((12 + j) * 8)
                                                                                      (Nat.lt_of_le_of_lt (by have := usize_max_ge; omega) usize_max_lt_pow)
                                                                                    ∃ w : Std.U64, read_u64_le (hdrOut r) off = ok (some w) ∧
                                                                                      w.val = wordAt (hdrIn 0).val ((12 + j) * 8)) ∧
                                                                                  ((∃ j < 2 * n.val + e_r.val + 2 * m.val,
                                                                                    Usize.max < wordAt (hdrIn 0).val ((12 + j) * 8)) →
                                                                                    (∀ tableOk,
                                                                                      (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val false tableOk).read =
                                                                                        .error (.failed .invalidFile)) ∧
                                                                                    (∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                                      ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                        chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord)) ∧
                                                                                  (wordsFitUsize (hdrIn 0).val n.val e_r.val m.val →
                                                                                    ∃ g x grid d p, SlicesMatchWords (hdrIn 0).val n.val e_r.val m.val g x grid d p) ∧
                                                                                  (∀ (g_s x_s grid_s d_s p_s : Slice Std.Usize) (width_u : Std.Usize),
                                                                                    ∀ (hmatch : SlicesMatchWords (hdrIn 0).val n.val e_r.val m.val g_s x_s grid_s d_s p_s),
                                                                                    width_u.val = width.val →
                                                                                    ∃ gr, chunked_header_geometry g_s x_s grid_s d_s p_s ranks width_u = ok gr ∧
                                                                                      (∀ err, gr = .Err err →
                                                                                        ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                                          ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                            chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord) ∧
                                                                                      (∀ geom, gr = .Ok geom →
                                                                                        -- Comm grid dimension or extent mismatch
                                                                                        (List.ofFn commGrid ≠ vals grid_s →
                                                                                          ∀ (hM : m.val = M_comm),
                                                                                            ∀ hval : layoutValidSpec (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k,
                                                                                            let L : ChunkedLayout n.val M_comm k :=
                                                                                              ((vals_length g_s).trans (slicesMatchWords_lengths hmatch).1) ▸
                                                                                              ((vals_length grid_s).trans ((slicesMatchWords_lengths hmatch).2.2.1.trans hM)) ▸
                                                                                              writerLayoutOf (hdrOut r).val (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k hval
                                                                                            ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                              chunkedScan ⟨(size r).val, true, L, wordAt (hdrIn 0).val 80⟩ commGrid commRankCoord) ∧
                                                                                        -- Comm grid matches -> canonical buffer reservation -> chunked_header_table -> DERIVED ChunkedFileView!
                                                                                        (List.ofFn commGrid = vals grid_s →
                                                                                          ∃ hM : grid_s.length = M_comm,
                                                                                          ∀ allocCanon : Fin k → Bool,
                                                                                            (allocCanon r = false →
                                                                                              ∀ parseLocal : Fin k → ChunkedScanOutcome,
                                                                                                parseLocal r = .allocFailed geom.header_len.val →
                                                                                                ∃ wP : Fin k → Std.I32,
                                                                                                  (∀ s, phase_word (parseLocal s).isOk = ok (wP s)) ∧
                                                                                                  ∀ redP : Std.I32,
                                                                                                    [redP.val] = sem.allreduceMin (fun s => [(wP s).val]) r →
                                                                                                    ∃ pOk, phase_passed redP = ok pOk ∧ pOk = false ∧
                                                                                                    agreeScanLocal parseLocal pOk r = .allocFailed geom.header_len.val) ∧
                                                                                            (allocCanon r = true →
                                                                                              ∀ {R : Type} (inst : ChunkedRanks R) (source : R)
                                                                                                (canonBuf : Slice Std.U8) (my_rank : Std.Usize)
                                                                                                (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ),
                                                                                                canonBuf.length = geom.header_len.val →
                                                                                                my_rank.val < ranks.val →
                                                                                                ValidRankSource inst ranks.val grid_s.length coordsOf partsOf →
                                                                                                (∀ rk : Fin k, List.ofFn (commRankCoord rk) = coordsOf rk.val) →
                                                                                                (∀ rk < ranks.val, (coordsOf rk).length = grid_s.length ∧
                                                                                                  ∀ j < grid_s.length, (coordsOf rk)[j]! < (vals grid_s)[j]! ∧
                                                                                                    partsOf rk j = (partStart (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf rk)[j]!,
                                                                                                      partEnd (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf rk)[j]!)) →
                                                                                                ∃ res b' s',
                                                                                                  chunked_header_table inst canonBuf code width_u g_s x_s grid_s d_s p_s
                                                                                                    ranks my_rank geom.end source = ok (res, b', s') ∧
                                                                                                  (∀ err, res = .Err err →
                                                                                                    ∀ {N : ℕ} (L : ChunkedLayout N M_comm k) (mk : ℕ),
                                                                                                      ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                                        chunkedScan ⟨(size r).val, false, L, mk⟩ commGrid commRankCoord) ∧
                                                                                                  (∀ rk, res = .Ok rk →
                                                                                                    ∃ (hvalid : layoutValidSpec (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k),
                                                                                                    let cnts := (List.range k).map fun i =>
                                                                                                      chunkedRankCount (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (coordsOf i)
                                                                                                    let W := headerWords code.val width_u.val (vals g_s) (vals x_s) (vals grid_s)
                                                                                                      (vals d_s) (vals p_s) coordsOf partsOf k geom.header_len.val geom.end.val cnts
                                                                                                    let L : ChunkedLayout g_s.length M_comm k :=
                                                                                                      (vals_length g_s) ▸ ((vals_length grid_s).trans hM) ▸
                                                                                                        writerLayoutOf (hdrOut r).val (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k hvalid
                                                                                                    let f : ChunkedFileView g_s.length M_comm k :=
                                                                                                      ⟨(size r).val, nonLayoutBytesOk (hdrOut r).val W g_s.length x_s.length M_comm k,
                                                                                                        L, wordAt (hdrOut r).val 80⟩
                                                                                                    toBytes b' = (W.map le64).flatten ∧
                                                                                                    rk.count.val = cnts[my_rank.val]! ∧
                                                                                                    rk.offset.val = (chunkedRankOffsets geom.header_len.val width_u.val cnts)[my_rank.val]! ∧
                                                                                                    (toBytes b' = toBytes (hdrOut r) ↔
                                                                                                      chunkedScan f commGrid commRankCoord = none) ∧
                                                                                                    let localOut : ChunkedScanOutcome :=
                                                                                                      if decide (toBytes b' = toBytes (hdrOut r))
                                                                                                      then .ok code.val width.val (toBytes b') rk.count.val rk.offset.val geom.end.val
                                                                                                      else .invalidFile
                                                                                                    localOut.toModelFailure = chunkedScan f commGrid commRankCoord ∧
                                                                                                    ∀ parseLocal : Fin k → ChunkedScanOutcome,
                                                                                                      parseLocal r = localOut →
                                                                                                      ∃ wP : Fin k → Std.I32,
                                                                                                        (∀ s, phase_word (parseLocal s).isOk = ok (wP s)) ∧
                                                                                                        ∀ redP : Std.I32,
                                                                                                          [redP.val] = sem.allreduceMin (fun s => [(wP s).val]) r →
                                                                                                          ∃ pOk, phase_passed redP = ok pOk ∧
                                                                                                            (pOk = true ↔ ∀ s, (parseLocal s).isOk = true) ∧
                                                                                                            agreeScanLocal parseLocal pOk r =
                                                                                                              if pOk then localOut
                                                                                                              else if localOut.isOk then .precondition .preparation
                                                                                                              else localOut))))))))))))))) := by
  have hscanFalse : ∀ {N : ℕ} (sz : ℕ) (L : ChunkedLayout N M_comm k) (mk : ℕ), 96 ≤ sz →
      chunkedScan ⟨sz, false, L, mk⟩ commGrid commRankCoord = some .invalidFile := by
    intro N sz L mk h96
    unfold chunkedScan
    have : ¬ sz < PublicChunkedPrefixBytes := by change ¬ sz < 96; omega
    simp [this]
  have usize_lt : ∀ x : Std.Usize, x.val < 2 ^ 64 := fun x => by
    have := usize_val_le_max x; have := usize_max_le; omega
  have vals_lt : ∀ s : Slice Std.Usize, ∀ x ∈ vals s, x < 2 ^ 64 := by
    intro s x hx; unfold vals at hx; rw [List.mem_map] at hx
    obtain ⟨u, _, rfl⟩ := hx; exact usize_lt u
  obtain ⟨wSz, hwSz, hSz⟩ := chunkedHeader_read_final sem ranks hranks sizeOpt r
  refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
  obtain ⟨szOk, hszOk, hszIff, hszF, hszT⟩ := hSz redSz hredSz
  refine ⟨szOk, hszOk, hszIff, hszF, fun hszOkT size hszSome allocPfx => ?_⟩
  obtain ⟨wAP, hwAP, hAP⟩ := hszT hszOkT size hszSome allocPfx
  refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
  obtain ⟨apOk, hapOk, hapIff, hapF, hapT⟩ := hAP redAP hredAP
  refine ⟨apOk, hapOk, hapIff, hapF, fun hapOkT pfxReadOk => ?_⟩
  obtain ⟨wPR, hwPR, hPR⟩ := hapT hapOkT pfxReadOk
  refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
  obtain ⟨prOk, hprOk, hprIff, hprF, hprT⟩ := hPR redPR hredPR
  refine ⟨prOk, hprOk, hprIff, ?_, ?_⟩
  · intro hprf
    refine ⟨(hprF hprf).1, fun L fr mk hlt => ?_⟩
    unfold chunkedScan; rw [ite_eq_left (show (size r).val < PublicChunkedPrefixBytes from hlt)]; rfl
  · intro hprt pfxIn pfxOut hpfxLen hbpfx
    obtain ⟨hpfxEq, vp, hvp, wVP, hwVP, hVP⟩ := hprT hprt pfxIn pfxOut hpfxLen hbpfx
    refine ⟨hpfxEq, vp, hvp, wVP, hwVP, fun redVP hredVP => ?_⟩
    obtain ⟨vpOk, hvpOk, hvpIff, hvpShort, hvpF, hvpT⟩ := hVP redVP hredVP
    refine ⟨vpOk, hvpOk, hvpIff, ?_, ?_, ?_⟩
    · intro hshort
      obtain ⟨hbad, hout⟩ := hvpShort hshort
      refine ⟨hbad, hout, fun L fr mk => ?_⟩
      have hm : chunkedScan ⟨(size r).val, fr, L, mk⟩ commGrid commRankCoord =
          some .collectivePrecondition := by
        unfold chunkedScan
        rw [ite_eq_left (show (size r).val < PublicChunkedPrefixBytes from hshort r)]
      exact ⟨hm, by rw [hout, hm]; decide⟩
    · intro hvpf
      refine ⟨(hvpF hvpf).1, fun _ _ h96 _ _ _ => (hscanFalse _ _ _ h96).symm⟩
    · intro hvpt
      obtain ⟨len, hlenAll, hlenEq, h96, hmax, hleAll, hHdr⟩ := hvpT hvpt
      have hsz96 : 96 ≤ (size r).val := le_trans h96 (hleAll r)
      refine ⟨len, hlenAll, hlenEq, h96, hmax, hleAll, fun allocHdr => ?_⟩
      obtain ⟨wAH, hwAH, hAH⟩ := hHdr allocHdr
      refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
      obtain ⟨ahOk, hahOk, hahIff, hahF, hahT⟩ := hAH redAH hredAH
      refine ⟨ahOk, hahOk, hahIff, hahF, fun hahOkT hdrReadOk => ?_⟩
      obtain ⟨wHR, hwHR, hHR⟩ := hahT hahOkT hdrReadOk
      refine ⟨wHR, hwHR, fun redHR hredHR => ?_⟩
      obtain ⟨hrOk, hhrOk, hhrIff, hhrF, hhrT⟩ := hHR redHR hredHR
      refine ⟨hrOk, hhrOk, hhrIff, hhrF, fun hhrOkT hdrIn hdrOut hhdrLen hhdrTake hbhdr => ?_⟩
      obtain ⟨hhdrEq, sh, hsh, _, hshOk⟩ := hhrT hhrOkT hdrIn hdrOut hhdrLen hhdrTake hbhdr
      refine ⟨hhdrEq, sh, hsh, fun _ _ _ _ _ => (hscanFalse _ _ _ hsz96).symm, fun code width hshR => ?_⟩
      obtain ⟨_, _, sw, rw_, st, hsw, hrw, hst, _, hsup⟩ := hshOk code width hshR
      obtain ⟨sw', rw', st', hsw', hrw', hst', hchk⟩ := scalar_status_chunked_eq code width
      rw [hsw, ok.injEq] at hsw'; subst hsw'
      rw [hrw, ok.injEq] at hrw'; subst hrw'
      rw [hst, ok.injEq] at hst'; subst hst'
      refine ⟨sw, rw_, st, hsw, hrw, hst, ?_, ?_, ?_⟩
      · intro hret; subst hret
        exact ⟨hchk.symm, fun _ _ => (hscanFalse _ _ _ hsz96).symm⟩
      · intro hunk; subst hunk
        exact ⟨hchk.symm, fun _ _ => (hscanFalse _ _ _ hsz96).symm⟩
      · intro hsupEq
        obtain ⟨pr, hpr, hprv0, _, hprOk⟩ := hsup hsupEq
        refine ⟨pr, hpr, hprv0, fun _ _ _ _ _ => (hscanFalse _ _ _ hsz96).symm, fun n e_r m hprEq => ?_⟩
        obtain ⟨hnB, heB, hmB, hoob, hinb⟩ := hprOk n e_r m hprEq
        refine ⟨hnB, heB, hmB, ?_, ?_⟩
        · intro hgt
          obtain ⟨j, hj, hjNone, _⟩ := hoob hgt
          exact ⟨j, hj, hjNone, fun _ _ => (hscanFalse _ _ _ hsz96).symm⟩
        · intro hle
          obtain ⟨hwords, hoverflow, hgeom⟩ := hinb hle
          refine ⟨hwords, fun h => ⟨hoverflow h, fun _ _ => (hscanFalse _ _ _ hsz96).symm⟩,
            decodedChunkedSlices _ _ _ _ hnB heB hmB,
            fun g_s x_s grid_s d_s p_s width_u hmatch hwu => ?_⟩
          obtain ⟨gr, hgr, _, hgrok⟩ := hgeom g_s x_s grid_s d_s p_s width_u hmatch hwu
          refine ⟨gr, hgr, fun _ _ _ _ _ => (hscanFalse _ _ _ hsz96).symm, fun geom hgrEq => ?_⟩
          obtain ⟨_, hcgEq⟩ := hgrok geom hgrEq (List.ofFn commGrid)
          refine ⟨?_, ?_⟩
          · intro hcgNe hM hval
            have hLgrid : (((vals_length g_s).trans (slicesMatchWords_lengths hmatch).1) ▸
                ((vals_length grid_s).trans ((slicesMatchWords_lengths hmatch).2.2.1.trans hM)) ▸
                writerLayoutOf (hdrOut r).val (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k hval).grid ≠ commGrid := by
              intro heq
              have hof := congrArg List.ofFn heq
              have hl : List.ofFn (writerLayoutOf (hdrOut r).val (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k hval).grid =
                  vals grid_s := (writerLayoutOf_fields _ _ _ _ _ _ _ hval).2.2.1
              have heq' : List.ofFn (((vals_length g_s).trans (slicesMatchWords_lengths hmatch).1) ▸
                  ((vals_length grid_s).trans ((slicesMatchWords_lengths hmatch).2.2.1.trans hM)) ▸
                  writerLayoutOf (hdrOut r).val (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k hval).grid =
                  vals grid_s :=
                (cast_layout_grid _ _ _).trans hl
              exact hcgNe (hof.symm.trans heq')
            unfold chunkedScan
            have hnotlt : ¬ (size r).val < PublicChunkedPrefixBytes := by
              change ¬ (size r).val < 96; omega
            simp [hnotlt, hLgrid, ChunkedScanOutcome.toModelFailure]
          · intro hcgMatch
            have hM : grid_s.length = M_comm := by
              have := congrArg List.length hcgMatch; simpa [vals] using this.symm
            refine ⟨hM, fun allocCanon => ?_⟩
            obtain ⟨hallocF, hallocT⟩ := hcgEq hcgMatch allocCanon
            refine ⟨hallocF, fun hacT R inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hcommC hpart => ?_⟩
            obtain ⟨res, b', s', hres, _, hrok⟩ :=
              hallocT hacT inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
            refine ⟨res, b', s', hres, fun _ _ _ _ _ => (hscanFalse _ _ _ hsz96).symm, fun rk hresOk => ?_⟩
            obtain ⟨_, _, hagreeP⟩ := hrok rk hresOk
            obtain ⟨gr', hgr', _, htbl'⟩ := chunked_header_table_final code width_u ranks g_s x_s grid_s d_s p_s
            rw [hgr, ok.injEq] at hgr'; subst hgr'
            obtain ⟨res', b'', s'', hres', hfinIff, hokb', -, -⟩ :=
              htbl' geom hgrEq inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
            rw [hres, ok.injEq] at hres'
            injection hres' with h1' h2'; injection h2' with h3' _; subst h1'; subst h3'
            obtain ⟨hb'eq, hcntR, hoffR⟩ := hokb' rk hresOk
            have hgeomOk := ChunkedRefinement.chunked_header_geometry_ok_iff g_s x_s grid_s d_s p_s ranks width_u geom (hgr.trans (congrArg ok hgrEq))
            have hvalid : layoutValidSpec (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) k := by
              simpa [vals, hranks] using hgeomOk.1
            have hfinalEq : chunkedFinalOffset geom.header_len.val width_u.val
                ((List.range k).map fun i => chunkedRankCount (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (coordsOf i)) =
                geom.end.val := by
              have := hfinIff.mp ⟨rk, hresOk⟩; simpa [hranks] using this
            set cnts := (List.range k).map fun i =>
              chunkedRankCount (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (coordsOf i)
            set W := headerWords code.val width_u.val (vals g_s) (vals x_s) (vals grid_s)
              (vals d_s) (vals p_s) coordsOf partsOf k geom.header_len.val geom.end.val cnts
            have hWlt : ∀ w ∈ W, w < 2 ^ 64 := by
              apply headerWords_words_lt_u64 _ _ _ _ _ _ _ _ _ _ _ _ _
                code.hBounds (usize_lt width_u) (usize_lt geom.header_len) (usize_lt geom.end)
                (by rw [vals_length]; have := slice_len_le_max g_s; have := usize_max_le; omega)
                (by rw [vals_length]; have := slice_len_le_max x_s; have := usize_max_le; omega)
                (by rw [vals_length]; have := slice_len_le_max grid_s; have := usize_max_le; omega)
                (by rw [← hranks]; exact usize_lt ranks)
                (vals_lt g_s) (vals_lt x_s) (vals_lt grid_s) (vals_lt d_s) (vals_lt p_s)
              · intro i hi c hc
                have hj := List.mem_of_mem_take hc
                have hci := (hpart i (by omega)).1
                rw [List.mem_iff_getElem] at hj
                obtain ⟨j, hjlt, rfl⟩ := hj
                have hlt1 := ((hpart i (by omega)).2 j (by omega)).1
                have hlt2 : (vals grid_s)[j]! < 2 ^ 64 := by
                  have hjl : j < (vals grid_s).length := by rw [vals_length]; omega
                  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
                  exact vals_lt grid_s _ (List.getElem_mem hjl)
                have : (coordsOf i)[j]! = (coordsOf i)[j]'hjlt := by
                  simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjlt]
                omega
              · intro i hi j hj
                rw [hvalid.2.2.2.2.1, vals_length] at hj
                have hp := ((hpart i (by omega)).2 j hj).2
                have hcl' := ((hpart i (by omega)).2 j hj).1
                have hdj : (vals d_s)[j]! < (vals g_s).length := by
                  have hdl : j < (vals d_s).length := by rw [hvalid.2.2.2.2.1, vals_length]; exact hj
                  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdl, Option.getD_some]
                  exact hvalid.2.2.2.2.2.2.2.2.2.2.1 _ (List.getElem_mem hdl)
                have hglt : (vals g_s)[(vals d_s)[j]!]! < 2 ^ 64 := by
                  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdj, Option.getD_some]
                  exact vals_lt g_s _ (List.getElem_mem hdj)
                have hgrPos : 0 < (vals grid_s)[j]! := by
                  have hjl : j < (vals grid_s).length := by rw [vals_length]; exact hj
                  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
                  by_contra h0
                  exact hvalid.2.2.2.2.2.2.2.1 (by
                    have hgj : (vals grid_s)[j] = 0 := by omega
                    have hmem' : (vals grid_s)[j] ∈ vals grid_s := List.getElem_mem hjl
                    rw [hgj] at hmem'; exact hmem')
                rw [hp]
                have hle1 := partStart_le_partEnd (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf i)[j]!
                have hle2 := partEnd_le_length (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf i)[j]! hgrPos hcl'
                exact ⟨by omega, by omega⟩
              · simp [cnts]
              · intro c hc
                have hfe := chunkedFinalOffset_eq geom.header_len.val width_u.val cnts
                rw [hfinalEq] at hfe
                have hcle : c ≤ cnts.sum := List.le_sum_of_mem hc
                have hwp : 0 < width_u.val := by
                  have hct : checkType code.val width.val = .ok () := by rw [← hchk, hsupEq]; rfl
                  unfold checkType at hct
                  split_ifs at hct with hs
                  exact hwu ▸ supported_lookup_pos hs
                have hendLt := usize_lt geom.end
                nlinarith
              · exact hfinalEq
            have hWlen : W.length = 12 + 2 * g_s.length + x_s.length + 2 * M_comm + k * (M_comm + 2 * g_s.length + 2) := by
              have hrl := ChunkedHeaderWords.recordsWords_length (vals g_s) (vals d_s) coordsOf partsOf (vals d_s).length cnts
                (chunkedRankOffsets geom.header_len.val width_u.val cnts)
                (fun i hi => by
                  rw [List.length_map, List.length_range] at hi
                  rw [hvalid.2.2.2.2.1, vals_length, (hpart i (by omega)).1])
              have hdl : d_s.length = M_comm := by
                have := hvalid.2.2.2.2.1; simp only [vals_length] at this; omega
              have hpl : p_s.length = g_s.length := by
                have := hvalid.2.2.2.2.2.1; simp only [vals_length] at this; exact this
              simp only [W, headerWords, List.length_append, List.length_cons, List.length_nil]
              rw [hrl]
              simp only [vals_length, cnts, List.length_map, List.length_range, hM, hdl, hpl]
              ring
            have hbe : toBytes b' = (W.map le64).flatten := by simpa [W, cnts, hranks] using hb'eq
            have hiff := bytes_eq_iff_derived_chunkedScan (hdrOut r) b' (size r).val hsz96
              code.val width_u.val (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (vals p_s) hvalid
              (vals_length g_s) (vals_length x_s) ((vals_length grid_s).trans hM)
              commGrid commRankCoord coordsOf partsOf geom.header_len.val geom.end.val cnts
              hcgMatch hcommC (fun rk hrk => by rw [(hpart rk (by omega)).1, hM]) (by simp [cnts])
              W rfl hWlt hWlen hbe
            refine ⟨hvalid, hbe, by simpa [cnts, hranks] using hcntR, by simpa [cnts, hranks] using hoffR, hiff, ?_, hagreeP⟩
            · by_cases hbm : toBytes b' = toBytes (hdrOut r)
              · rw [decide_eq_true hbm, hiff.mp hbm]; rfl
              · rw [decide_eq_false hbm]
                exact (chunkedScan_ne_none_eq_invalid _ _ _ hsz96 (fun h => hbm (hiff.mpr h))).symm

/-! ## 7. `IoChunkedRaw.chunkedRead` at `chunked::read_inner` (Row 7) -/

/-- Exact per-rank error of `chunked.rs::read_inner` (non-`Ok` outcomes only, making `some .ok`
unrepresentable in `Option ChunkedReadError`!). -/
inductive ChunkedReadError where
  | prepSizeLimit
  | prepInvalid
  | prepAllocFailed (requested : ℕ)
  | prepPrecondition
  | scanErr (err : ChunkedScanOutcome)
  | writerLayoutMismatch
  | payloadAllocFailed (requested : ℕ)
  | payloadAllocPrecondition
  | payloadReadPrecondition
  | postCleanupNative
  | postCleanupPrecondition
  deriving DecidableEq

/-- Exact per-rank runtime outcome of `chunked.rs::read_inner`: either `.ok` (the ONLY branch
where `view` is written with `src`) or `.err e`. -/
inductive ChunkedReadOutcome where
  | ok
  | err (e : ChunkedReadError)
  deriving DecidableEq

/-- Projection of `ChunkedReadError` to `IoChunkedRaw.chunkedRead`'s `Option Failure`. -/
def ChunkedReadError.toModelFailure : ChunkedReadError → Option Failure
  | .scanErr e => e.toModelFailure
  | .prepSizeLimit | .prepInvalid | .prepAllocFailed _ | .prepPrecondition
  | .writerLayoutMismatch | .payloadAllocFailed _ | .payloadAllocPrecondition
  | .payloadReadPrecondition | .postCleanupNative | .postCleanupPrecondition =>
      some .collectivePrecondition

/-- Projection of `ChunkedReadOutcome` to `IoChunkedRaw.chunkedRead`'s `Option Failure`. -/
def ChunkedReadOutcome.toModelFailure : ChunkedReadOutcome → Option Failure
  | .ok => none
  | .err e => e.toModelFailure

/-- Destination update rule of `chunked::read_inner`: `view` is mutated ONLY when `outcome = .ok`
(after `view_header`, `scan`, `found.bytes == h.bytes`, payload allocation, payload read, and
`post_cleanup_gate` all succeed); on EVERY error, `view` remains `before`. -/
def chunkedReadDst {α : Type} (outcome : ChunkedReadOutcome) (before src : List α) : List α :=
  match outcome with
  | .ok => src
  | .err _ => before

/-- `post_cleanup_gate` local error input (`chunked.rs:220-230`, `mpi_io.rs:1031-1055`):
```rust
let error = (inject && comm.rank() == ROOT_RANK).then_some(injected_error).or(local);
```
Runs AFTER `run_with_handler` even when `action` returned `Err`. -/
def postCleanupLocal (inject : Bool) (actionErr : Fin k → Option ChunkedReadError) (s : Fin k) :
    Option ChunkedReadError :=
  if inject && s.val == 0 then some .postCleanupNative else actionErr s

/-- `aggregate_cleanup_result` (`mpi_io.rs:1031-1043`): `MAX` of failure bits (`i32::from(local.is_some())`);
returns `.ok` iff `anyFailed = [0]`, else `.err (local.getD .postCleanupPrecondition)`. -/
def postCleanupOutcome (inject : Bool) (actionErr : Fin k → Option ChunkedReadError)
    (anyFailed : List ℤ) (r : Fin k) : ChunkedReadOutcome :=
  if anyFailed = [0] then .ok
  else .err ((postCleanupLocal inject actionErr r).getD .postCleanupPrecondition)

/-- Local error classification of `view_header`'s `agree_prepared` (`chunked.rs:241-263`). -/
def viewHeaderPrepErr (byteLimOk hdrOk allocOk countOk : Bool) (hdrLen : ℕ) :
    Option ChunkedReadError :=
  if !byteLimOk then some .prepSizeLimit
  else if !hdrOk then some .prepInvalid
  else if !allocOk then some (.prepAllocFailed hdrLen)
  else if !countOk then some .prepInvalid
  else none

def viewHeaderToLocalError : Option ChunkedReadError → Option AgreementEntry.LocalError
  | none => none
  | some .prepSizeLimit => some .byteLimit
  | some _ => some (.other .invalidInput)

/-- Exact outcome of `view_header`'s `agree_prepared` (`mpi_io.rs:1289-1305, 1358-1365`):
a `SizeLimit` on ANY rank wins over every other error (`PriorityLimit`); otherwise a failing rank
keeps its own local error and an ok peer gets `.prepPrecondition`. -/
def agreeViewHeaderOutcome (localErr : Fin k → Option ChunkedReadError)
    (outcome : PreparationOutcome) (r : Fin k) : ChunkedReadOutcome :=
  match outcome with
  | .Ok => .ok
  | .PriorityLimit => .err .prepSizeLimit
  | .Precondition => .err ((localErr r).getD .prepPrecondition)

/-- **`IoChunkedRaw.chunkedRead`** at `chunked::read_inner` (`domain=all`):
Composes `view_header`, `chunkedScan_final`, writer-layout agreement (`found.bytes == h.bytes`),
payload allocation, payload read, and `post_cleanup_gate` (`MAX` failure-bit reduction after
BOTH `Ok` and `Err` action outcomes) under `MpiSemantics`:
1. **Stage 0 (`view_header` preparation)**: checks `checked_local_byte_count(localElems, readerWidth, byteLimit)`,
   `chunked_header_geometry`, `chunked_header_table` with reader's OWN `partsOf_r` and spatial rank `N_r`,
   and `localElems == rrk.count`, agreed via `agree_prepared` (`preparation_state_word` + `allreduceMax`
   + `preparation_outcome`). Any preparation failure exits BEFORE file open with `dst = before`. On
   success, binds the exact read byte count `n_bytes = rrk.count.val * readerWidth.val` and exact
   payload offset `h_offset = rrk.offset.val`.
2. **Stage 1 (`with_file` → `scan`)**: directly composes `chunkedScan_final` (no assumed `scanOut`!).
   Any `scan` error enters Stage 4 (`post_cleanup_gate` via `MAX` failure reduction) with `dst = before`.
3. **Stage 2 (`agree_phase(c, found.bytes == h.bytes, "chunked writer layout")`)**:
   - Supports **SEPARATE** writer spatial rank `N_w` vs reader spatial rank `N_r`: when `N_w ≠ N_r`
     (e.g. rank-1 writer `[4]` vs rank-2 reader `[2, 2]`), proves `toBytes fb' ≠ toBytes rb'` and
     returns `.writerLayoutMismatch` with `dst = before`!
   - Supports **SEPARATE** writer/reader partitions `partsOf_w` vs `partsOf_r` when `N_w = N_r`
     (e.g. writer `[4]` with `0..2` vs reader `[6]` with `0..3`): proves
     `bytesMatch = true ↔ foundCode = readerCode ∧ foundWidth = readerWidth ∧ chunkedLayoutWords (withRankCoord writerLayout reader.rankCoord) 1 = chunkedLayoutWords reader 1`,
     exposing exact `.writerLayoutMismatch` and `dst = before` on BOTH layout mismatch AND
     cross-scalar mismatch (`wrong_f64`: `i64` vs `f64`).
4. **Stage 3 (payload allocation & read)**: `prepared(c, try_vec_zeroed n_bytes)` (exact size
   `rrk.count * readerWidth`) and `agree_phase(c, payReadOk, "chunked payload read")` (at exact
   offset `rrk.offset` for `rrk.count * readerWidth` bytes).
5. **Stage 4 (`post_cleanup_gate` = `aggregate_cleanup_result`)**: runs `sem.allreduceMax` on
   failure bits `[if (postCleanupLocal inject actionErr s).isSome then 1 else 0]` after EVERY
   `action` result (including errors AND `inject = true` on rank 0). `view` is written with `src`
   IFF `anyFailed = [0]` (`inject = false` and every rank's `actionErr = none`); on EVERY failure,
   `chunkedReadDst = before r`! -/
theorem chunkedRead_final (sem : MpiSemantics k) {α : Type} {N_r M_comm : ℕ}
    (ranks : Std.Usize) (hranks : ranks.val = k)
    (reader : ChunkedLayout N_r M_comm k)
    (readerCode : Std.U64) (readerWidth : Std.Usize)
    (r_g r_x r_grid r_d r_p : Slice Std.Usize)
    (hr_g : vals r_g = List.ofFn reader.globalShape)
    (hr_x : vals r_x = reader.extra)
    (hr_grid : vals r_grid = List.ofFn reader.grid)
    (hr_d : vals r_d = List.ofFn fun t => (reader.decomp t : ℕ))
    (hr_p : vals r_p = List.ofFn fun i => (reader.perm i : ℕ))
    (localElems : Fin k → Std.Usize) (byteLimit : Std.Usize)
    (before src : Fin k → List α) (r : Fin k) :
    -- Stage 0a: checked_local_byte_count per rank + reader's header geometry
    (∃ byteRes : Fin k → core.result.Result Std.Usize MpiProtocolKernelError,
      (∀ s, checked_local_byte_count (localElems s) readerWidth byteLimit = ok (byteRes s) ∧
        ((∃ nb, byteRes s = .Ok nb ∧ nb.val = (localElems s).val * readerWidth.val ∧ nb.val ≤ byteLimit.val) ∨
         (byteRes s = .Err .LocalByteLimit ∧ byteLimit.val < (localElems s).val * readerWidth.val)))) ∧
    ∃ rgr, chunked_header_geometry r_g r_x r_grid r_d r_p ranks readerWidth = ok rgr ∧
      -- Stage 0b: agree_prepared over view_header local result
      (∀ (prepErr : Fin k → Option ChunkedReadError),
        ∃ wPrep : Fin k → Std.I32,
          (∀ s, preparation_state_word (preparationLocalOf (viewHeaderToLocalError (prepErr s))) = ok (wPrep s)) ∧
          ∀ redPrep : Std.I32,
            [redPrep.val] = sem.allreduceMax (fun s => [(wPrep s).val]) r →
            ∃ prepOut, preparation_outcome redPrep = ok prepOut ∧
              (prepOut = .Ok ↔ ∀ s, prepErr s = none) ∧
              (prepOut ≠ .Ok →
                chunkedReadDst (agreeViewHeaderOutcome prepErr prepOut r) (before r) (src r) = before r)) ∧
      -- Stage 0c: when view_header succeeds -> exact read length & offset bound to reader's view
      ∀ rgeom, rgr = .Ok rgeom →
      ∀ {R : Type} (inst : ChunkedRanks R) (rsrc : R)
        (rBuf : Slice Std.U8) (my_rank : Std.Usize)
        (coordsOf : ℕ → List ℕ) (partsOf_r : ℕ → ℕ → ℕ × ℕ),
        rBuf.length = rgeom.header_len.val →
        my_rank.val < ranks.val →
        ValidRankSource inst ranks.val r_grid.length coordsOf partsOf_r →
        (∀ rk : Fin k, List.ofFn (reader.rankCoord rk) = coordsOf rk.val) →
        (∀ rk < ranks.val, (coordsOf rk).length = r_grid.length ∧
          ∀ j < r_grid.length, (coordsOf rk)[j]! < (vals r_grid)[j]! ∧
            partsOf_r rk j = (partStart (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf rk)[j]!,
              partEnd (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf rk)[j]!)) →
        ∃ rres rb' rs',
          chunked_header_table inst rBuf readerCode readerWidth r_g r_x r_grid r_d r_p
            ranks my_rank rgeom.end rsrc = ok (rres, rb', rs') ∧
          ∀ rrk, rres = .Ok rrk →
          (localElems r).val = rrk.count.val →
          let rCnts := (List.range k).map fun i =>
            chunkedRankCount (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (coordsOf i)
          let readLen : ℕ := rrk.count.val * readerWidth.val
          let readOff : ℕ := rrk.offset.val
          readLen = (localElems r).val * readerWidth.val ∧
          readOff = (chunkedRankOffsets rgeom.header_len.val readerWidth.val rCnts)[my_rank.val]! ∧
          -- Stage 1: with_file composes chunkedScan_final directly (no assumed scanOut!)
          ∀ (sizeOpt : Fin k → Option Std.Usize),
            -- (1a) Full staged scan conclusion from chunkedScan_final
            (∃ wSz : Fin k → Std.I32,
              (∀ s, phase_word (sizeOpt s).isSome = ok (wSz s)) ∧
              ∀ redSz : Std.I32,
                [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
                ∃ szOk, phase_passed redSz = ok szOk ∧
                  (szOk = true ↔ ∀ s, (sizeOpt s).isSome = true)) ∧
            -- (1b) Post-cleanup MAX-failure-bit gate for ANY actionErr (including scan errors,
            --      layout/rank/scalar mismatches, payload alloc/read errors, or Ok + inject)
            (∀ (inject : Bool) (actionErr : Fin k → Option ChunkedReadError),
              let anyFailed := sem.allreduceMax (fun s => [if (postCleanupLocal inject actionErr s).isSome then (1 : ℤ) else 0]) r
              let finalOut := postCleanupOutcome inject actionErr anyFailed r
              (anyFailed = [0] ↔ inject = false ∧ ∀ s, actionErr s = none) ∧
              (anyFailed ≠ [0] → chunkedReadDst finalOut (before r) (src r) = before r) ∧
              (inject = true → r.val = 0 → finalOut = .err .postCleanupNative ∧
                chunkedReadDst finalOut (before r) (src r) = before r) ∧
              (inject = false → ∀ err, actionErr r = some err →
                finalOut = .err err ∧ chunkedReadDst finalOut (before r) (src r) = before r)) ∧
            -- (1c) When scan succeeds with decoded header (N_w, foundCode, foundWidth, fb') using
            --      writer's OWN spatial rank N_w and writer's OWN partition partsOf_w:
            ∀ {N_w : ℕ} (foundCode : Std.U64) (foundWidth : Std.Usize)
              (f_g f_x f_grid f_d f_p : Slice Std.Usize),
              f_g.length = N_w → f_grid.length = M_comm →
              ∀ (fgeom : ChunkedHeaderGeometry),
              chunked_header_geometry f_g f_x f_grid f_d f_p ranks foundWidth = ok (.Ok fgeom) →
              ∀ (fsrc : R) (fBuf fb' : Slice Std.U8) (fs' : R) (frk : ChunkedHeaderRank)
                (partsOf_w : ℕ → ℕ → ℕ × ℕ),
              fBuf.length = fgeom.header_len.val →
              vals f_grid = List.ofFn reader.grid →
              ValidRankSource inst ranks.val f_grid.length coordsOf partsOf_w →
              (∀ rk < ranks.val, ∀ j < f_grid.length,
                partsOf_w rk j = (partStart (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!,
                  partEnd (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!)) →
              chunked_header_table inst fBuf foundCode foundWidth f_g f_x f_grid f_d f_p
                ranks my_rank fgeom.end fsrc = ok (.Ok frk, fb', fs') →
              -- Stage 2: agree_phase(c, found.bytes == h.bytes, "chunked writer layout")
              let bytesMatch := decide (toBytes fb' = toBytes rb')
              -- Case 2-rank-mismatch: N_w ≠ N_r (e.g. rank-1 writer vs rank-2 reader) -> bytesMatch = false!
              (N_w ≠ N_r → bytesMatch = false) ∧
              -- Case 2-same-rank: N_w = N_r with SEPARATE partsOf_w vs partsOf_r (e.g. [4] vs [6])!
              (N_w = N_r → ∀ (writerLayout : ChunkedLayout N_r M_comm k),
                vals f_g = List.ofFn writerLayout.globalShape →
                vals f_x = writerLayout.extra →
                vals f_grid = List.ofFn writerLayout.grid →
                vals f_d = List.ofFn (fun t => (writerLayout.decomp t : ℕ)) →
                vals f_p = List.ofFn (fun i => (writerLayout.perm i : ℕ)) →
                (bytesMatch = true ↔
                  foundCode.val = readerCode.val ∧ foundWidth.val = readerWidth.val ∧
                  chunkedLayoutWords (withRankCoord writerLayout reader.rankCoord) 1 =
                    chunkedLayoutWords reader 1)) ∧
              ∃ wLay : Fin k → Std.I32,
                (∀ s, phase_word bytesMatch = ok (wLay s)) ∧
                ∀ redLay : Std.I32,
                  [redLay.val] = sem.allreduceMin (fun s => [(wLay s).val]) r →
                  ∃ layOk, phase_passed redLay = ok layOk ∧
                    layOk = bytesMatch ∧
                    -- Branch 2a: layout, rank, or cross-scalar mismatch -> post_cleanup_gate -> dst = before
                    (layOk = false →
                      ∀ inject : Bool,
                        let anyF := sem.allreduceMax (fun s => [if (postCleanupLocal inject (fun _ => some .writerLayoutMismatch) s).isSome then (1 : ℤ) else 0]) r
                        let out := postCleanupOutcome inject (fun _ => some .writerLayoutMismatch) anyF r
                        anyF = [1] ∧
                        (inject = false → out = .err .writerLayoutMismatch) ∧
                        chunkedReadDst out (before r) (src r) = before r ∧
                        (∀ (f : ChunkedFileView N_r M_comm k),
                          chunkedScan f reader.grid reader.rankCoord = none →
                          (foundCode.val = readerCode.val ∧ foundWidth.val = readerWidth.val ∧
                            chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 ≠ chunkedLayoutWords reader 1) →
                          out.toModelFailure = (chunkedRead f reader before src).1 ∧
                          chunkedReadDst out (before r) (src r) = (chunkedRead f reader before src).2 r)) ∧
                    -- Branch 2b: bytesMatch = true -> payload alloc (exact readLen) -> payload read (exact readOff, readLen) -> post_cleanup_gate (MAX)
                    (layOk = true →
                      ∀ allocPay : Fin k → Bool,
                        ∃ wAP : Fin k → Std.I32,
                          (∀ s, phase_word (allocPay s) = ok (wAP s)) ∧
                          ∀ redAP : Std.I32,
                            [redAP.val] = sem.allreduceMin (fun s => [(wAP s).val]) r →
                            ∃ apOk, phase_passed redAP = ok apOk ∧
                              (apOk = true ↔ ∀ s, allocPay s = true) ∧
                              (apOk = false →
                                let actErr : Fin k → Option ChunkedReadError := fun s =>
                                  some (if allocPay s then .payloadAllocPrecondition else .payloadAllocFailed readLen)
                                ∀ inject : Bool,
                                  let anyF := sem.allreduceMax (fun s => [if (postCleanupLocal inject actErr s).isSome then (1 : ℤ) else 0]) r
                                  let out := postCleanupOutcome inject actErr anyF r
                                  anyF = [1] ∧ chunkedReadDst out (before r) (src r) = before r) ∧
                              (apOk = true →
                                ∀ payReadOk : Fin k → Bool,
                                  ∃ wPR : Fin k → Std.I32,
                                    (∀ s, phase_word (payReadOk s) = ok (wPR s)) ∧
                                    ∀ redPR : Std.I32,
                                      [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                                      ∃ prOk, phase_passed redPR = ok prOk ∧
                                        (prOk = true ↔ ∀ s, payReadOk s = true) ∧
                                        (prOk = false →
                                          ∀ inject : Bool,
                                            let anyF := sem.allreduceMax (fun s => [if (postCleanupLocal inject (fun _ => some .payloadReadPrecondition) s).isSome then (1 : ℤ) else 0]) r
                                            let out := postCleanupOutcome inject (fun _ => some .payloadReadPrecondition) anyF r
                                            anyF = [1] ∧ chunkedReadDst out (before r) (src r) = before r) ∧
                                        (prOk = true →
                                          ∀ inject : Bool,
                                            let anyF := sem.allreduceMax (fun s => [if (postCleanupLocal inject (fun _ => none) s).isSome then (1 : ℤ) else 0]) r
                                            let out := postCleanupOutcome inject (fun _ => none) anyF r
                                            (inject = true →
                                              anyF = [1] ∧
                                              out = .err (if r.val = 0 then .postCleanupNative else .postCleanupPrecondition) ∧
                                              chunkedReadDst out (before r) (src r) = before r) ∧
                                            (inject = false →
                                              anyF = [0] ∧ out = .ok ∧
                                              chunkedReadDst out (before r) (src r) = src r ∧
                                              (∀ (f : ChunkedFileView N_r M_comm k),
                                                chunkedScan f reader.grid reader.rankCoord = none →
                                                chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 = chunkedLayoutWords reader 1 →
                                                out.toModelFailure = (chunkedRead f reader before src).1 ∧
                                                chunkedReadDst out (before r) (src r) = (chunkedRead f reader before src).2 r))))) := by
  have u64_lt : ∀ x : Std.U64, x.val < 2 ^ 64 := fun x => x.hBounds
  have usize_lt : ∀ x : Std.Usize, x.val < 2 ^ 64 := fun x => by
    have := usize_val_le_max x; have := usize_max_le; omega
  have vals_lt : ∀ s : Slice Std.Usize, ∀ x ∈ vals s, x < 2 ^ 64 := by
    intro s x hx; unfold vals at hx; rw [List.mem_map] at hx
    obtain ⟨u, _, rfl⟩ := hx; exact usize_lt u
  have slice_len_lt : ∀ s : Slice Std.Usize, s.length < 2 ^ 64 := fun s => by
    have := slice_len_le_max s; have := usize_max_le; omega
  have hbyteCheck : ∃ byteRes : Fin k → core.result.Result Std.Usize MpiProtocolKernelError,
      (∀ s, checked_local_byte_count (localElems s) readerWidth byteLimit = ok (byteRes s) ∧
        ((∃ nb, byteRes s = .Ok nb ∧ nb.val = (localElems s).val * readerWidth.val ∧ nb.val ≤ byteLimit.val) ∨
         (byteRes s = .Err .LocalByteLimit ∧ byteLimit.val < (localElems s).val * readerWidth.val))) := by
    choose br hbr hspec using fun s => checked_local_byte_count_spec (localElems s) readerWidth byteLimit
    refine ⟨br, fun s => ⟨hbr s, ?_⟩⟩
    have hs := hspec s
    by_cases hle : (localElems s).val * readerWidth.val ≤ byteLimit.val
    · rw [ite_eq_left hle] at hs
      cases hbrs : br s with
      | Err _ => rw [hbrs] at hs; cases hs
      | Ok nb =>
        rw [hbrs] at hs; simp [resultVal] at hs
        exact Or.inl ⟨nb, rfl, hs, by omega⟩
    · rw [ite_eq_right hle] at hs
      cases hbrs : br s with
      | Ok _ => rw [hbrs] at hs; cases hs
      | Err e =>
        rw [hbrs] at hs; simp [resultVal] at hs; subst hs
        exact Or.inr ⟨rfl, by omega⟩
  obtain ⟨rgr, hrgr, _, hrtbl⟩ := chunked_header_table_final readerCode readerWidth ranks r_g r_x r_grid r_d r_p
  refine ⟨hbyteCheck, rgr, hrgr, ?_, ?_⟩
  · -- Stage 0b: agree_prepared
    intro prepErr
    choose wPrep hwPrep hwVal using fun s => preparation_state_word_spec (viewHeaderToLocalError (prepErr s))
    refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
    have hredVal : redPrep.val = univ.sup' univ_nonempty fun s => (wPrep s).val := by
      rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hredPrep
      simpa using hredPrep
    refine ⟨_, preparation_outcome_spec redPrep, ?_, ?_⟩
    · have h0iff : redPrep.val = 0 ↔ ∀ s, prepErr s = none := by
        rw [hredVal]
        constructor
        · intro h0 s
          have hle : (wPrep s).val ≤ 0 := h0 ▸ Finset.le_sup' (fun s => (wPrep s).val) (Finset.mem_univ s)
          rw [hwVal s] at hle
          cases hps : prepErr s with
          | none => rfl
          | some e => cases e <;> simp [hps, viewHeaderToLocalError, preparationStateNat] at hle
        · intro hall
          have hfn : (fun s => (wPrep s).val) = fun _ => 0 := by
            funext s; rw [hwVal s, hall s]; rfl
          rw [hfn]; simp
      split_ifs with h0 h2
      · exact Iff.intro (fun _ => h0iff.mp h0) (fun _ => rfl)
      · exact Iff.intro (fun hc => nomatch hc) (fun hall => absurd (h0iff.mpr hall) h0)
      · exact Iff.intro (fun hc => nomatch hc) (fun hall => absurd (h0iff.mpr hall) h0)
    · intro hne
      cases ho : (if redPrep.val = 0 then PreparationOutcome.Ok
          else if redPrep.val = 2 then .PriorityLimit else .Precondition) with
      | Ok => exact absurd ho hne
      | PriorityLimit => rfl
      | Precondition => rfl
  · intro rgeom hrgrEq R inst rsrc rBuf my_rank coordsOf partsOf_r hrlen hmy hsrc hrc hpartR
    obtain ⟨rres, rb', rs', hrres, hrfIff, hrokB, -, -⟩ :=
      hrtbl rgeom hrgrEq inst rsrc rBuf my_rank coordsOf partsOf_r hrlen hmy hsrc hpartR
    refine ⟨rres, rb', rs', hrres, fun rrk hrresOk hlocEq => ?_⟩
    obtain ⟨hrb'eq, hrcntR, hroffR⟩ := hrokB rrk hrresOk
    have hreadLen : rrk.count.val * readerWidth.val = (localElems r).val * readerWidth.val := by rw [hlocEq]
    have hreadOff : rrk.offset.val = (chunkedRankOffsets rgeom.header_len.val readerWidth.val
        ((List.range k).map fun i => chunkedRankCount (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (coordsOf i)))[my_rank.val]! := by
      simpa [hranks] using hroffR
    refine ⟨hreadLen, hreadOff, fun sizeOpt => ⟨?_, ?_, ?_⟩⟩
    · -- Stage 1a: direct composition with chunkedScan_final!
      obtain ⟨wSz, hwSz, hSz⟩ := chunkedScan_final sem ranks hranks reader.grid reader.rankCoord sizeOpt r
      refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
      obtain ⟨szOk, hszOk, hszIff, -⟩ := hSz redSz hredSz
      exact ⟨szOk, hszOk, hszIff⟩
    · -- Stage 1b: post_cleanup_gate MAX failure-bit reduction for ANY actionErr
      intro inject actionErr
      have hmax := allreduceMax_failbit sem (fun s => (postCleanupLocal inject actionErr s).isSome) r
      dsimp only
      rw [hmax]
      refine ⟨?_, ?_, ?_, ?_⟩
      · constructor
        · intro h0
          have hno : ¬ ∃ s, (postCleanupLocal inject actionErr s).isSome = true := by
            intro hex; rw [ite_eq_left hex] at h0; cases h0
          have hallNone : ∀ s, postCleanupLocal inject actionErr s = none := fun s =>
            Option.not_isSome_iff_eq_none.mp fun hs => hno ⟨s, hs⟩
          have hinjF : inject = false := by
            by_contra ht
            have ht' : inject = true := Bool.eq_true_of_not_eq_false ht
            have h0s := hallNone ⟨0, Nat.pos_of_ne_zero (NeZero.ne k)⟩
            simp [postCleanupLocal, ht'] at h0s
          refine ⟨hinjF, fun s => ?_⟩
          have hs := hallNone s; simpa [postCleanupLocal, hinjF] using hs
        · rintro ⟨hinjF, hall⟩
          have hno : ¬ ∃ s, (postCleanupLocal inject actionErr s).isSome = true := by
            rintro ⟨s, hs⟩; simp [postCleanupLocal, hinjF, hall s] at hs
          rw [ite_eq_right hno]
      · intro hne
        have hex : ∃ s, (postCleanupLocal inject actionErr s).isSome = true := by
          by_contra hno; rw [ite_eq_right hno] at hne; exact hne rfl
        rw [ite_eq_left hex]
        unfold postCleanupOutcome
        simp only [List.cons.injEq, and_true, show (1 : ℤ) ≠ 0 by decide, ↓reduceIte]
        rfl
      · intro hinjT hr0
        have hex : ∃ s, (postCleanupLocal inject actionErr s).isSome = true :=
          ⟨r, by simp [postCleanupLocal, hinjT, hr0]⟩
        rw [ite_eq_left hex]
        unfold postCleanupOutcome
        simp [postCleanupLocal, hinjT, hr0, chunkedReadDst]
      · intro hinjF err herr
        have hex : ∃ s, (postCleanupLocal inject actionErr s).isSome = true :=
          ⟨r, by simp [postCleanupLocal, hinjF, herr]⟩
        rw [ite_eq_left hex]
        unfold postCleanupOutcome
        simp [postCleanupLocal, hinjF, herr, chunkedReadDst]
    · -- Stage 1c + Stage 2 + Stage 3 + Stage 4
      intro N_w foundCode foundWidth f_g f_x f_grid f_d f_p hfgLen hfgridLen fgeom hfgeom
        fsrc fBuf fb' fs' frk partsOf_w hflen hfgrid hsrcW hpartW hfres
      obtain ⟨fgr', hfgr', _, hftbl⟩ := chunked_header_table_final foundCode foundWidth ranks f_g f_x f_grid f_d f_p
      rw [hfgeom, ok.injEq] at hfgr'; subst hfgr'
      have hpartW_full : ∀ rk < ranks.val, (coordsOf rk).length = f_grid.length ∧
          ∀ j < f_grid.length, (coordsOf rk)[j]! < (vals f_grid)[j]! ∧
            partsOf_w rk j = (partStart (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!,
              partEnd (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!) := by
        intro rk hrk
        have hr_g' : r_grid.length = f_grid.length := by
          have hrl : r_grid.length = M_comm := by
            have := congrArg List.length hr_grid; simpa [vals, Slice.length] using this
          omega
        refine ⟨by rw [← hr_g']; exact (hpartR rk hrk).1, fun j hj => ⟨?_, hpartW rk hrk j hj⟩⟩
        rw [hfgrid, ← hr_grid]
        exact ((hpartR rk hrk).2 j (by omega)).1
      obtain ⟨fres', fb'', fs'', hfres', hffIff, hfokB, -, -⟩ :=
        hftbl fgeom rfl inst fsrc fBuf my_rank coordsOf partsOf_w hflen hmy hsrcW hpartW_full
      rw [hfres, ok.injEq] at hfres'
      injection hfres' with h1' h2'; injection h2' with h3' _; subst h1'; subst h3'
      obtain ⟨hfb'eq, -, -⟩ := hfokB frk rfl
      have hrfEq : chunkedFinalOffset rgeom.header_len.val readerWidth.val
          ((List.range ranks.val).map fun i => chunkedRankCount (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (coordsOf i)) =
          rgeom.end.val := hrfIff.mp ⟨rrk, hrresOk⟩
      have hffEq : chunkedFinalOffset fgeom.header_len.val foundWidth.val
          ((List.range ranks.val).map fun i => chunkedRankCount (vals f_g) (vals f_x) (vals f_grid) (vals f_d) (coordsOf i)) =
          fgeom.end.val := hffIff.mp ⟨frk, rfl⟩
      have hmkLt : ∀ (code : Std.U64) (width : Std.Usize) (g x gr d p : Slice Std.Usize)
          (geom : ChunkedHeaderGeometry) (parts : ℕ → ℕ → ℕ × ℕ) (cnts : List ℕ),
          chunked_header_geometry g x gr d p ranks width = ok (.Ok geom) →
          cnts = (List.range ranks.val).map (fun i => chunkedRankCount (vals g) (vals x) (vals gr) (vals d) (coordsOf i)) →
          chunkedFinalOffset geom.header_len.val width.val cnts = geom.end.val →
          (∀ rk < ranks.val, (coordsOf rk).length = gr.length ∧
            ∀ j < gr.length, (coordsOf rk)[j]! < (vals gr)[j]! ∧
              parts rk j = (partStart (vals g)[(vals d)[j]!]! (vals gr)[j]! (coordsOf rk)[j]!,
                partEnd (vals g)[(vals d)[j]!]! (vals gr)[j]! (coordsOf rk)[j]!)) →
          ∀ w ∈ headerWords code.val width.val (vals g) (vals x) (vals gr) (vals d) (vals p)
            coordsOf parts ranks.val geom.header_len.val geom.end.val cnts, w < 2 ^ 64 := by
        intro code width g x gr d p geom parts cnts hge hcnts hfin hp
        have hgo := ChunkedRefinement.chunked_header_geometry_ok_iff g x gr d p ranks width geom hge
        have hval : layoutValidSpec (vals g) (vals x) (vals gr) (vals d) (vals p) ranks.val := by
          simpa [vals] using hgo.1
        apply headerWords_words_lt_u64 _ _ _ _ _ _ _ _ _ _ _ _ _
          (u64_lt code) (usize_lt width) (usize_lt geom.header_len) (usize_lt geom.end)
          (by rw [vals_length]; exact slice_len_lt g) (by rw [vals_length]; exact slice_len_lt x)
          (by rw [vals_length]; exact slice_len_lt gr) (usize_lt ranks)
          (vals_lt g) (vals_lt x) (vals_lt gr) (vals_lt d) (vals_lt p)
        · intro i hi c hc
          have hj := List.mem_of_mem_take hc
          rw [List.mem_iff_getElem] at hj
          obtain ⟨j, hjlt, rfl⟩ := hj
          have hci := (hp i hi).1
          have hlt1 := ((hp i hi).2 j (by omega)).1
          have hlt2 : (vals gr)[j]! < 2 ^ 64 := by
            have hjl : j < (vals gr).length := by rw [vals_length]; omega
            rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
            exact vals_lt gr _ (List.getElem_mem hjl)
          have : (coordsOf i)[j]! = (coordsOf i)[j]'hjlt := by
            simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjlt]
          omega
        · intro i hi j hj
          rw [hval.2.2.2.2.1, vals_length] at hj
          have hp' := ((hp i hi).2 j hj).2
          have hcl' := ((hp i hi).2 j hj).1
          have hdj : (vals d)[j]! < (vals g).length := by
            have hdl : j < (vals d).length := by rw [hval.2.2.2.2.1, vals_length]; exact hj
            rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdl, Option.getD_some]
            exact hval.2.2.2.2.2.2.2.2.2.2.1 _ (List.getElem_mem hdl)
          have hglt : (vals g)[(vals d)[j]!]! < 2 ^ 64 := by
            rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdj, Option.getD_some]
            exact vals_lt g _ (List.getElem_mem hdj)
          have hgrPos : 0 < (vals gr)[j]! := by
            have hjl : j < (vals gr).length := by rw [vals_length]; exact hj
            rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
            by_contra h0
            exact hval.2.2.2.2.2.2.2.1 (by
              have hgj : (vals gr)[j] = 0 := by omega
              have hmem' : (vals gr)[j] ∈ vals gr := List.getElem_mem hjl
              rw [hgj] at hmem'; exact hmem')
          rw [hp']
          have hle1 := partStart_le_partEnd (vals g)[(vals d)[j]!]! (vals gr)[j]! (coordsOf i)[j]!
          have hle2 := partEnd_le_length (vals g)[(vals d)[j]!]! (vals gr)[j]! (coordsOf i)[j]! hgrPos hcl'
          exact ⟨by omega, by omega⟩
        · simp [hcnts]
        · intro c hc
          have hfe := chunkedFinalOffset_eq geom.header_len.val width.val cnts
          rw [hfin] at hfe
          have hcle : c ≤ cnts.sum := List.le_sum_of_mem hc
          have hendLt := usize_lt geom.end
          by_cases hw0 : width.val = 0
          · -- Even if width = 0, cnts elements are bounded by global.prod * extra.prod ≤ Usize.max < 2^64
            rw [hcnts, List.mem_map] at hc
            obtain ⟨i, hi, rfl⟩ := hc
            rw [List.mem_range] at hi
            have hgeomFacts := geometry_facts g x gr d p ranks width geom hge
            have hGE := hgeomFacts.2.2.2.1
            have haxisLe : ∀ a < (vals g).length, chunkedAxisLen (vals g) (vals gr) (vals d) (coordsOf i) a ≤ (vals g)[a]! := by
              intro a ha
              unfold chunkedAxisLen
              split_ifs with hmem
              · have hj : (vals d).idxOf a < gr.length := by
                  have := List.idxOf_lt_length_of_mem hmem
                  rw [hval.2.2.2.2.1, vals_length] at this; exact this
                have hdj : (vals d)[(vals d).idxOf a]! = a := by
                  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (List.idxOf_lt_length_of_mem hmem),
                    Option.getD_some, List.getElem_idxOf]
                have hcl' := ((hp i hi).2 _ hj).1
                have hgrPos : 0 < (vals gr)[(vals d).idxOf a]! := by
                  have hjl : (vals d).idxOf a < (vals gr).length := by rw [vals_length]; exact hj
                  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
                  by_contra h0
                  exact hval.2.2.2.2.2.2.2.1 (by
                    have hgj : (vals gr)[(vals d).idxOf a] = 0 := by omega
                    have hmem' : (vals gr)[(vals d).idxOf a] ∈ vals gr := List.getElem_mem hjl
                    rw [hgj] at hmem'; exact hmem')
                unfold partLen
                have := partEnd_le_length (vals g)[a]! (vals gr)[(vals d).idxOf a]! (coordsOf i)[(vals d).idxOf a]! hgrPos hcl'
                omega
              · exact le_rfl
            have hprodLe : ((List.range (vals g).length).map (chunkedAxisLen (vals g) (vals gr) (vals d) (coordsOf i))).prod ≤ (vals g).prod := by
              have hgEq : (vals g) = (List.range (vals g).length).map (fun a => (vals g)[a]!) := by
                apply List.ext_getElem (by simp)
                intro a ha1 ha2; simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem ha1]
              conv_rhs => rw [hgEq]
              clear hgEq
              suffices ∀ l : List ℕ, (∀ a ∈ l, a < (vals g).length) →
                  (l.map (chunkedAxisLen (vals g) (vals gr) (vals d) (coordsOf i))).prod ≤ (l.map fun a => (vals g)[a]!).prod from
                this (List.range (vals g).length) (fun a ha => List.mem_range.mp ha)
              intro l hl
              induction l with
              | nil => simp
              | cons a xs ihl =>
                simp only [List.map_cons, List.prod_cons]
                exact Nat.mul_le_mul (haxisLe a (hl a (List.mem_cons_self ..)))
                  (ihl fun b hb => hl b (List.mem_cons_of_mem _ hb))
            unfold chunkedRankCount
            have hmul := Nat.mul_le_mul_left (vals x).prod hprodLe
            have hge' : (vals x).prod * (vals g).prod ≤ Usize.max := by rw [Nat.mul_comm]; exact hGE
            have := usize_max_le
            omega
          · have hmul : cnts.sum ≤ cnts.sum * width.val := Nat.le_mul_of_pos_right cnts.sum (by omega)
            omega
        · exact hfin
      set bytesMatch := decide (toBytes fb' = toBytes rb')
      refine ⟨?_, ?_, ?_⟩
      · -- Case N_w ≠ N_r
        intro hne
        have hlenNe : (vals f_g).length ≠ (vals r_g).length := by
          have hrlen' : (vals r_g).length = N_r := by rw [hr_g, List.length_ofFn]
          rw [vals_length, hfgLen, hrlen']; exact hne
        have hneBytes := chunked_header_bytes_ne_of_rank_ne foundCode.val foundWidth.val
          readerCode.val readerWidth.val (vals f_g) (vals f_x) (vals f_grid) (vals f_d) (vals f_p)
          (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (vals r_p)
          coordsOf coordsOf partsOf_w partsOf_r ranks.val fgeom.header_len.val fgeom.end.val
          rgeom.header_len.val rgeom.end.val _ _
          (hmkLt _ _ _ _ _ _ _ _ _ _ hfgeom rfl hffEq hpartW_full)
          (hmkLt _ _ _ _ _ _ _ _ _ _ (hrgr.trans (congrArg ok hrgrEq)) rfl hrfEq hpartR)
          hlenNe
        rw [← hfb'eq, ← hrb'eq] at hneBytes
        exact decide_eq_false hneBytes
      · -- Case N_w = N_r with SEPARATE partsOf_w and partsOf_r!
        intro hN writerLayout hfg hfx hfgr hfd hfp
        have hr_gLen : r_g.length = N_r := by
          have := congrArg List.length hr_g; simpa [vals] using this
        have hr_grLen : r_grid.length = M_comm := by
          have := congrArg List.length hr_grid; simpa [vals] using this
        have hfgeomOk := ChunkedRefinement.chunked_header_geometry_ok f_g f_x f_grid f_d f_p ranks foundWidth fgeom hfgeom
        have hrgeomOk := ChunkedRefinement.chunked_header_geometry_ok r_g r_x r_grid r_d r_p ranks readerWidth rgeom (hrgr.trans (congrArg ok hrgrEq))
        have hiff := chunked_header_bytes_eq_iff_sep foundCode.val foundWidth.val readerCode.val readerWidth.val
          (withRankCoord writerLayout reader.rankCoord) reader coordsOf partsOf_w partsOf_r
          fgeom.header_len.val fgeom.end.val rgeom.header_len.val rgeom.end.val
          ((List.range k).map fun i => chunkedRankCount (vals f_g) (vals f_x) (vals f_grid) (vals f_d) (coordsOf i))
          ((List.range k).map fun i => chunkedRankCount (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (coordsOf i))
          (u64_lt foundCode) (usize_lt foundWidth) (u64_lt readerCode) (usize_lt readerWidth)
          (usize_lt fgeom.header_len) (usize_lt fgeom.end) (usize_lt rgeom.header_len) (usize_lt rgeom.end)
          (by rw [← hr_gLen]; exact slice_len_lt r_g) (by rw [← hr_grLen]; exact slice_len_lt r_grid)
          (by rw [← hranks]; exact usize_lt ranks)
          (by dsimp only [withRankCoord]; have := congrArg List.length hfx; simp only [vals_length] at this; rw [← this]; exact slice_len_lt f_x)
          (by have := congrArg List.length hr_x; simp only [vals_length] at this; rw [← this]; exact slice_len_lt r_x)
          (by dsimp only [withRankCoord]; rw [← hfg]; exact vals_lt f_g)
          (by dsimp only [withRankCoord]; rw [← hfx]; exact vals_lt f_x)
          (by dsimp only [withRankCoord]; rw [← hfgr]; exact vals_lt f_grid)
          (by dsimp only [withRankCoord]; rw [← hfd]; exact vals_lt f_d)
          (by dsimp only [withRankCoord]; rw [← hfp]; exact vals_lt f_p)
          (by rw [← hr_g]; exact vals_lt r_g) (by rw [← hr_x]; exact vals_lt r_x)
          (by rw [← hr_grid]; exact vals_lt r_grid) (by rw [← hr_d]; exact vals_lt r_d) (by rw [← hr_p]; exact vals_lt r_p)
          (fun i hi => by rw [(hpartR i (by omega)).1, hr_grLen])
          (fun i hi x hx => by
            have hj := List.mem_of_mem_take hx
            rw [List.mem_iff_getElem] at hj
            obtain ⟨j, hjlt, rfl⟩ := hj
            have hci := (hpartR i (by omega)).1
            have hlt1 := ((hpartR i (by omega)).2 j (by omega)).1
            have hlt2 : (vals r_grid)[j]! < 2 ^ 64 := by
              have hjl : j < (vals r_grid).length := by rw [vals_length]; omega
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
              exact vals_lt r_grid _ (List.getElem_mem hjl)
            have : (coordsOf i)[j]! = (coordsOf i)[j]'hjlt := by
              simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjlt]
            omega)
          hrc hrc
          (fun i hi j hj => by
            have := hpartW i (by omega) j (by omega)
            simpa [withRankCoord, hfg, hfgr, hfd] using this)
          (fun i hi j hj => by
            have := ((hpartR i (by omega)).2 j (by omega)).2
            simpa [hr_g, hr_grid, hr_d] using this)
          (fun i hi j hj => by
            have hp := hpartW i (by omega) j (by omega)
            have hcl' := ((hpartW_full i (by omega)).2 j (by omega)).1
            have hval := ChunkedRefinement.chunked_header_geometry_ok_iff f_g f_x f_grid f_d f_p ranks foundWidth fgeom hfgeom
            have hval' : layoutValidSpec (vals f_g) (vals f_x) (vals f_grid) (vals f_d) (vals f_p) ranks.val := by simpa [vals] using hval.1
            have hdj : (vals f_d)[j]! < (vals f_g).length := by
              have hdl : j < (vals f_d).length := by rw [hval'.2.2.2.2.1, vals_length]; omega
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdl, Option.getD_some]
              exact hval'.2.2.2.2.2.2.2.2.2.2.1 _ (List.getElem_mem hdl)
            have hglt : (vals f_g)[(vals f_d)[j]!]! < 2 ^ 64 := by
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdj, Option.getD_some]
              exact vals_lt f_g _ (List.getElem_mem hdj)
            have hgrPos : 0 < (vals f_grid)[j]! := by
              have hjl : j < (vals f_grid).length := by rw [vals_length]; omega
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
              by_contra h0
              exact hval'.2.2.2.2.2.2.2.1 (by
                have hgj : (vals f_grid)[j] = 0 := by omega
                have hmem : (vals f_grid)[j] ∈ vals f_grid := List.getElem_mem hjl
                rw [hgj] at hmem; exact hmem)
            rw [hp]
            have hle1 := partStart_le_partEnd (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf i)[j]!
            have hle2 := partEnd_le_length (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf i)[j]! hgrPos hcl'
            exact ⟨by omega, by omega⟩)
          (fun i hi j hj => by
            have hp := ((hpartR i (by omega)).2 j (by omega)).2
            have hcl' := ((hpartR i (by omega)).2 j (by omega)).1
            have hval := ChunkedRefinement.chunked_header_geometry_ok_iff r_g r_x r_grid r_d r_p ranks readerWidth rgeom (hrgr.trans (congrArg ok hrgrEq))
            have hval' : layoutValidSpec (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (vals r_p) ranks.val := by simpa [vals] using hval.1
            have hdj : (vals r_d)[j]! < (vals r_g).length := by
              have hdl : j < (vals r_d).length := by rw [hval'.2.2.2.2.1, vals_length]; omega
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdl, Option.getD_some]
              exact hval'.2.2.2.2.2.2.2.2.2.2.1 _ (List.getElem_mem hdl)
            have hglt : (vals r_g)[(vals r_d)[j]!]! < 2 ^ 64 := by
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdj, Option.getD_some]
              exact vals_lt r_g _ (List.getElem_mem hdj)
            have hgrPos : 0 < (vals r_grid)[j]! := by
              have hjl : j < (vals r_grid).length := by rw [vals_length]; omega
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjl, Option.getD_some]
              by_contra h0
              exact hval'.2.2.2.2.2.2.2.1 (by
                have hgj : (vals r_grid)[j] = 0 := by omega
                have hmem : (vals r_grid)[j] ∈ vals r_grid := List.getElem_mem hjl
                rw [hgj] at hmem; exact hmem)
            rw [hp]
            have hle1 := partStart_le_partEnd (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf i)[j]!
            have hle2 := partEnd_le_length (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf i)[j]! hgrPos hcl'
            exact ⟨by omega, by omega⟩)
          (by simp [withRankCoord, hfg, hfx, hfgr, hfd])
          (by simp [hr_g, hr_x, hr_grid, hr_d])
          (fun c hc => by
            have := hmkLt foundCode foundWidth f_g f_x f_grid f_d f_p fgeom partsOf_w _ hfgeom rfl hffEq hpartW_full c
            rw [List.mem_map] at hc; obtain ⟨i, hi, rfl⟩ := hc; rw [List.mem_range] at hi
            apply this
            unfold headerWords; simp only [List.mem_append]; right; right; right; right; right; right
            unfold recordsWords; rw [List.mem_flatMap]
            refine ⟨i, by simp [hranks, hi], ?_⟩
            unfold ChunkedHeaderWords.recordWords
            simp [List.getElem!_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega : i < ranks.val)])
          (fun c hc => by
            have := hmkLt readerCode readerWidth r_g r_x r_grid r_d r_p rgeom partsOf_r _ (hrgr.trans (congrArg ok hrgrEq)) rfl hrfEq hpartR c
            rw [List.mem_map] at hc; obtain ⟨i, hi, rfl⟩ := hc; rw [List.mem_range] at hi
            apply this
            unfold headerWords; simp only [List.mem_append]; right; right; right; right; right; right
            unfold recordsWords; rw [List.mem_flatMap]
            refine ⟨i, by simp [hranks, hi], ?_⟩
            unfold ChunkedHeaderWords.recordWords
            simp [List.getElem!_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega : i < ranks.val)])
          (by rw [hfgeomOk.1,
              show f_g.val.length = N_r by simpa [Slice.length] using hfgLen.trans hN,
              show f_x.val.length = writerLayout.extra.length by
                have := congrArg List.length hfx; simpa [vals] using this,
              show f_grid.val.length = M_comm by simpa [Slice.length] using hfgridLen, hranks]
              rfl)
          (by rw [hrgeomOk.1,
              show r_g.val.length = N_r by simpa [Slice.length] using hr_gLen,
              show r_x.val.length = reader.extra.length by
                have := congrArg List.length hr_x; simpa [vals] using this,
              show r_grid.val.length = M_comm by simpa [Slice.length] using hr_grLen, hranks])
          (by simpa [hranks] using hffEq)
          (by simpa [hranks] using hrfEq)
        simp only [bytesMatch, decide_eq_true_eq]
        rw [hfb'eq, hrb'eq]
        simpa [withRankCoord, hfg, hfx, hfgr, hfd, hfp, hr_g, hr_x, hr_grid, hr_d, hr_p, hranks] using hiff
      · -- Stage 2 agree_phase + Stage 3 payload + Stage 4 post_cleanup_gate
        obtain ⟨wLay, hwLay, hLay⟩ := phase_step sem (fun _ => bytesMatch) r
        refine ⟨wLay, hwLay, fun redLay hredLay => ?_⟩
        obtain ⟨layOk, hlayOk, hlayIff⟩ := hLay redLay hredLay
        have hlayEq : layOk = bytesMatch := by
          cases hbm : bytesMatch
          · exact Bool.eq_false_iff.mpr fun ht => absurd (hlayIff.mp ht r) (by simp [hbm])
          · exact hlayIff.mpr fun _ => hbm
        refine ⟨layOk, hlayOk, hlayEq, ?_, ?_⟩
        · intro hlayF inject
          have hmax := allreduceMax_failbit sem (fun s => (postCleanupLocal inject (fun _ => some .writerLayoutMismatch) s).isSome) r
          have hex : ∃ s, (postCleanupLocal inject (fun _ => some .writerLayoutMismatch) s).isSome = true :=
            ⟨r, by unfold postCleanupLocal; split_ifs <;> rfl⟩
          dsimp only
          rw [hmax, ite_eq_left hex]
          have hdst : chunkedReadDst (postCleanupOutcome inject (fun _ => some .writerLayoutMismatch) [1] r) (before r) (src r) = before r := by
            simp only [postCleanupOutcome, postCleanupLocal, show ([1] : List ℤ) ≠ [0] by decide, ↓reduceIte]
            split_ifs <;> rfl
          refine ⟨rfl, fun hinjF => by simp [postCleanupOutcome, postCleanupLocal, hinjF], hdst,
            fun f hscanOk ⟨_, _, hlayNe⟩ => ?_⟩
          unfold chunkedRead
          simp only [hscanOk, ite_eq_right hlayNe, show (some Failure.collectivePrecondition = none) = false by decide,
            Bool.false_eq_true, ↓reduceIte]
          refine ⟨?_, hdst⟩
          simp only [postCleanupOutcome, postCleanupLocal, show ([1] : List ℤ) ≠ [0] by decide, ↓reduceIte]
          split_ifs <;> rfl
        · intro _ allocPay
          obtain ⟨wAP, hwAP, hAP⟩ := phase_step sem allocPay r
          refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
          obtain ⟨apOk, hapOk, hapIff⟩ := hAP redAP hredAP
          refine ⟨apOk, hapOk, hapIff, ?_, ?_⟩
          · intro _ _ inject
            set actErr : Fin k → Option ChunkedReadError := fun s =>
              some (if allocPay s then .payloadAllocPrecondition else .payloadAllocFailed (rrk.count.val * readerWidth.val))
            have hmax := allreduceMax_failbit sem (fun s => (postCleanupLocal inject actErr s).isSome) r
            have hex : ∃ s, (postCleanupLocal inject actErr s).isSome = true :=
              ⟨r, by unfold postCleanupLocal; split_ifs <;> rfl⟩
            dsimp only
            rw [hmax, ite_eq_left hex]
            refine ⟨rfl, ?_⟩
            simp only [postCleanupOutcome, postCleanupLocal, show ([1] : List ℤ) ≠ [0] by decide, ↓reduceIte]
            split_ifs <;> cases allocPay r <;> rfl
          · intro _ payReadOk
            obtain ⟨wPR, hwPR, hPR⟩ := phase_step sem payReadOk r
            refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
            obtain ⟨prOk, hprOk, hprIff⟩ := hPR redPR hredPR
            refine ⟨prOk, hprOk, hprIff, ?_, ?_⟩
            · intro _ inject
              have hmax := allreduceMax_failbit sem (fun s => (postCleanupLocal inject (fun _ => some .payloadReadPrecondition) s).isSome) r
              have hex : ∃ s, (postCleanupLocal inject (fun _ => some .payloadReadPrecondition) s).isSome = true :=
                ⟨r, by unfold postCleanupLocal; split_ifs <;> rfl⟩
              dsimp only
              rw [hmax, ite_eq_left hex]
              refine ⟨rfl, ?_⟩
              simp only [postCleanupOutcome, postCleanupLocal, show ([1] : List ℤ) ≠ [0] by decide, ↓reduceIte]
              split_ifs <;> rfl
            · intro _ inject
              have hmax := allreduceMax_failbit sem (fun s => (postCleanupLocal inject (fun _ => none) s).isSome) r
              dsimp only
              rw [hmax]
              refine ⟨?_, ?_⟩
              · intro hinjT
                have hex : ∃ s, (postCleanupLocal inject (fun _ => none) s).isSome = true :=
                  ⟨⟨0, Nat.pos_of_ne_zero (NeZero.ne k)⟩, by simp [postCleanupLocal, hinjT]⟩
                rw [ite_eq_left hex]
                refine ⟨rfl, ?_, ?_⟩
                · unfold postCleanupOutcome postCleanupLocal
                  by_cases hr0 : r.val = 0 <;> simp [hinjT, hr0]
                · unfold postCleanupOutcome postCleanupLocal
                  by_cases hr0 : r.val = 0 <;> simp [hinjT, hr0, chunkedReadDst]
              · intro hinjF
                have hno : ¬ ∃ s : Fin k, (postCleanupLocal inject (fun _ => none) s).isSome = true := by
                  rintro ⟨s, hs⟩; simp [postCleanupLocal, hinjF] at hs
                rw [ite_eq_right hno]
                refine ⟨rfl, rfl, rfl, fun f hscanOk hlayEq' => ?_⟩
                unfold chunkedRead
                simp [hscanOk, hlayEq', postCleanupOutcome, ChunkedReadOutcome.toModelFailure, chunkedReadDst]

end PencilSpec.Impl.Io.ChunkedProtocolRefinement
