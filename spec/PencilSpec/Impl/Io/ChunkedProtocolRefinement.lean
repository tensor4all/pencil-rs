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

/-!
# Chunked MPI scan and read protocols under `MpiSemantics` (#445, PR 11g)

Finals for the three chunked MPI protocol rows:
- `chunkedHeader_read_final` (`chunked.rs::scan`, `HeaderDecisions.ChunkedHeader.read`, `domain=all`)
- `chunkedScan_final` (`chunked.rs::scan`, `IoChunkedRaw.chunkedScan`, `domain=all`)
- `chunkedRead_final` (`chunked.rs::read_inner`, `IoChunkedRaw.chunkedRead`, `domain=all`)

The scan finals cover the native count checks, both short-file routes, the extracted
framing, scalar, and word checks, and the final MIN over every parse result.
A conformant short prefix count disagrees with `ChunkedHeader.read`. A padded full
count on a short file instead disagrees with `IoChunkedRaw.chunkedScan`.

`chunkedRead_final` consumes the scan's returned headers or errors. It derives the
file view from the bytes read and the reader layout from the prepared header.
Canonical byte equality tests both spatial rank and scalar/layout identity, using
partition ranges for each header's own shape. Payload counts and the cleanup MAX
vote gate publication. On every error the destination stays unchanged.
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

/-- The final parse MIN applies to every local result, including errors. -/
def ParseAgreement (sem : MpiSemantics k) (localOut : Fin k → ChunkedScanOutcome) (r : Fin k) : Prop :=
  ∃ words : Fin k → Std.I32,
    (∀ s, phase_word (localOut s).isOk = ok (words s)) ∧
    ∀ red : Std.I32,
      [red.val] = sem.allreduceMin (fun s => [(words s).val]) r →
      ∃ passed, phase_passed red = ok passed ∧
        (passed = true ↔ ∀ s, (localOut s).isOk = true) ∧
        agreeScanLocal localOut passed r =
          if passed then localOut r else if (localOut r).isOk then .precondition .preparation else localOut r

private lemma parseAgreement (sem : MpiSemantics k) (localOut : Fin k → ChunkedScanOutcome) (r : Fin k) :
    ParseAgreement sem localOut r := phase_step sem (fun s => (localOut s).isOk) r |>.imp fun _ h =>
  ⟨h.1, fun red hr => (h.2 red hr).imp fun _ hp => ⟨hp.1, hp.2, rfl⟩⟩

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
theorem chunkedHeader_kernel_stages (sem : MpiSemantics k)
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
                                ((size r).val < 96 → ∀ pfx hdr ranksOk tableOk,
                                  let model := (chunkedHeaderOf pfx hdr (size r).val ranksOk tableOk).read
                                  model = .error (.failed .invalidFile) ∧
                                  (ChunkedScanOutcome.precondition .metadataRead).toHeaderCheck ≠ some model)) ∧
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
                                                                    (∀ parseLocal, ParseAgreement sem parseLocal r) ∧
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
                                                                                                        some (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val (size r).val true nonMarkerOk).read))))))))))))))) := by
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
        refine ⟨?_, ?_⟩
        swap
        · intro hshort pfx hdr ranksOk tableOk
          have hlen : (chunkedHeaderOf pfx hdr (size r).val ranksOk tableOk).lengthsOk = false :=
            decide_eq_false fun h => by have := h.1; have := h.2.2.1; omega
          have hmodel : (chunkedHeaderOf pfx hdr (size r).val ranksOk tableOk).read =
              .error (.failed .invalidFile) := by
            unfold ChunkedHeader.read
            rw [hlen]
            cases (chunkedHeaderOf pfx hdr (size r).val ranksOk tableOk).magicOk <;>
              cases ((chunkedHeaderOf pfx hdr (size r).val ranksOk tableOk).version == 4) <;> rfl
          exact ⟨hmodel, by simp [ChunkedScanOutcome.toHeaderCheck]⟩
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
              refine ⟨hhdrEq, (fun parseLocal => parseAgreement sem parseLocal r), sh, fun s => ⟨hsh s, hshv0 s⟩, ?_, ?_⟩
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
                        refine ⟨fun _ _ => by rw [hheadOk, hchkOk]; rfl, ?_⟩
                        intro _ allocCanon _ R inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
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
                        dsimp only
                        refine ⟨heqIff, ?_⟩
                        rw [hheadOk, hchkOk]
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
theorem chunkedScan_kernel_stages (sem : MpiSemantics k) {M_comm : ℕ}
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
                                                                    (∀ parseLocal, ParseAgreement sem parseLocal r) ∧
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
                                                                                                    localOut.toModelFailure = chunkedScan f commGrid commRankCoord))))))))))))))) := by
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
  obtain ⟨wSz, hwSz, hSz⟩ := chunkedHeader_kernel_stages sem ranks hranks sizeOpt r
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
      obtain ⟨hhdrEq, hparse, sh, hsh, _, hshOk⟩ := hhrT hhrOkT hdrIn hdrOut hhdrLen hhdrTake hbhdr
      refine ⟨hhdrEq, hparse, sh, hsh, fun _ _ _ _ _ => (hscanFalse _ _ _ hsz96).symm, fun code width hshR => ?_⟩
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
            have hallocT := hcgEq hcgMatch allocCanon
            intro hacT R inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hcommC hpart
            obtain ⟨res, b', s', hres, _, _⟩ :=
              hallocT hacT inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
            refine ⟨res, b', s', hres, fun _ _ _ _ _ => (hscanFalse _ _ _ hsz96).symm, fun rk hresOk => ?_⟩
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
            refine ⟨hvalid, hbe, by simpa [cnts, hranks] using hcntR, by simpa [cnts, hranks] using hoffR, hiff, ?_⟩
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


/-! ## Executable stage composition -/

set_option Aeneas.customDoElab false

private def rankResults {α : Type} : (n : ℕ) → (Fin n → Result α) → Result (Fin n → α)
  | 0, _ => ok Fin.elim0
  | n + 1, f => do
    let x ← f 0
    let xs ← rankResults n (fun r => f r.succ)
    ok (Fin.cases x xs)

private theorem rankResults_ok {α : Type} {n : ℕ} (f : Fin n → Result α) (xs : Fin n → α)
    (h : ∀ r, f r = ok (xs r)) : rankResults n f = ok xs := by
  induction n with
  | zero => exact congrArg ok (funext fun i => i.elim0)
  | succ n ih =>
    rw [rankResults, h 0, ih (fun r => f r.succ) (fun r => xs r.succ) (fun r => h r.succ)]
    simp only [bind_tc_eq, bind_ok]
    exact congrArg ok (funext fun r => Fin.cases rfl (fun _ => rfl) r)

private def stageMin (sem : MpiSemantics k) (flags : Fin k → Bool) : Result Bool := do
  let words ← rankResults k (fun r => phase_word (flags r))
  let reduced := sem.allreduceMin (fun r => [(words r).val]) 0
  phase_passed (if reduced = [1] then 1#i32 else 0#i32)

private theorem stageMin_eq (sem : MpiSemantics k) (flags : Fin k → Bool) :
    stageMin sem flags = ok (Agreement.phase flags) := by
  unfold stageMin
  obtain ⟨w, hw, h⟩ := phase_final sem flags 0
  rw [rankResults_ok _ _ hw]
  simp only [bind_tc_eq, bind_ok]
  have hw' : ∀ s, (w s).val = if flags s then 1 else 0 := by
    intro s
    have he := hw s
    cases hs : flags s <;> simp [phase_word, hs, core.convert.num.FromI32Bool.from] at he ⊢ <;>
      rw [← he] <;> rfl
  have hwire : sem.allreduceMin (fun r => [(w r).val]) 0 = [0] ∨
      sem.allreduceMin (fun r => [(w r).val]) 0 = [1] := by
    rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) 0]
    simp only [List.ofFn_succ, List.ofFn_zero, Fin.val_zero, List.getD_cons_zero,
      List.cons.injEq, and_true]
    by_cases hall : ∀ s, flags s = true
    · right; simp [hw', hall]
    · push Not at hall
      obtain ⟨s, hs⟩ := hall
      left
      apply le_antisymm
      · calc
          _ ≤ (w s).val := Finset.inf'_le (fun t => (w t).val) (mem_univ s)
          _ = 0 := by simp [hw', hs]
      · exact Finset.le_inf' _ _ fun t _ => by rw [hw']; split <;> omega
  rcases hwire with h0 | h1
  · rw [ite_eq_right (show sem.allreduceMin (fun r => [(w r).val]) 0 ≠ [1] by rw [h0]; decide)]
    exact h 0#i32 h0.symm
  · rw [ite_eq_left h1]
    exact h 1#i32 h1.symm

private def boundedUsize (n : ℕ) : Option Std.Usize :=
  if h : n ≤ Usize.max then some (UScalar.ofNatCore n (Nat.lt_of_le_of_lt h usize_max_lt_pow))
  else none

private def boundedSlice {α : Type} (xs : List α) : Result (Slice α) :=
  if h : xs.length ≤ Usize.max then ok (Slice.from xs h) else fail .integerOverflow

private def kernelResult {α : Type} (f : Result (core.result.Result α MpiProtocolKernelError)) :
    ExceptT ChunkedScanOutcome Result α := ExceptT.mk (do
  match ← f with
  | .Ok v => ok (.ok v)
  | .Err _ => ok (.error .invalidFile))

private def optionalScan {α : Type} (o : Option α) : ExceptT ChunkedScanOutcome Result α :=
  match o with
  | some a => pure a
  | none => throw .invalidFile

private def scanWords (b : Slice Std.U8) (first len : ℕ) :
    ExceptT ChunkedScanOutcome Result (Slice Std.Usize) := do
  let words ← (List.range len).mapM fun j => do
    let off ← optionalScan (boundedUsize ((first + j) * 8))
    let w ← optionalScan (← liftM (read_u64_le b off))
    optionalScan (boundedUsize w.val)
  liftM (boundedSlice words)

structure ChunkedArrays where
  global : Slice Std.Usize
  extra : Slice Std.Usize
  grid : Slice Std.Usize
  decomp : Slice Std.Usize
  perm : Slice Std.Usize

private def scanArrays (b : Slice Std.U8) : ExceptT ChunkedScanOutcome Result ChunkedArrays := do
  let (n, e, m) ← kernelResult (chunked_parse_ranks b)
  let g ← scanWords b 12 n.val
  let x ← scanWords b (12 + n.val) e.val
  let gr ← scanWords b (12 + n.val + e.val) m.val
  let d ← scanWords b (12 + n.val + e.val + m.val) m.val
  let p ← scanWords b (12 + n.val + e.val + 2 * m.val) n.val
  pure ⟨g, x, gr, d, p⟩

structure ProducedHeader where
  code : Std.U64
  width : Std.Usize
  bytes : Slice Std.U8
  rank : ChunkedHeaderRank
  end_ : Std.Usize

private def ProducedHeader.scanOutcome (h : ProducedHeader) : ChunkedScanOutcome :=
  .ok h.code.val h.width.val (toBytes h.bytes) h.rank.count.val h.rank.offset.val h.end_.val

/-- Allocation and the rank-coordinate source are queried only at the call sites in `header`. -/
private def buildChunked {R : Type} (inst : ChunkedArrays → ChunkedRanks R) (source : ChunkedArrays → R)
    (commGrid : List ℕ) (ranks myRank : Std.Usize) (reserve : ℕ → Bool)
    (code : Std.U64) (width : Std.Usize) (a : ChunkedArrays) :
    ExceptT ChunkedScanOutcome Result ProducedHeader := ExceptT.mk (do
  match ← chunked_header_geometry a.global a.extra a.grid a.decomp a.perm ranks width with
  | .Err _ => ok (.error .invalidFile)
  | .Ok geom =>
    if commGrid ≠ vals a.grid then ok (.error .invalidFile)
    else if !reserve geom.header_len.val then ok (.error (.allocFailed geom.header_len.val))
    else
      let buf ← boundedSlice (List.replicate geom.header_len.val 0#u8)
      let (rank, bytes, _) ← chunked_header_table (inst a) buf code width a.global a.extra a.grid
        a.decomp a.perm ranks myRank geom.end (source a)
      match rank with
      | .Err _ => ok (.error .invalidFile)
      | .Ok rank => ok (.ok ⟨code, width, bytes, rank, geom.end⟩))


/-- MPI supplies the communicator coordinates and the partition for the arrays passed to
`header`. In particular the writer and reader use different partitions when their shapes differ. -/
private def nativeCoords {M : ℕ} (coords : Fin k → Fin M → ℕ) (s : ℕ) : List ℕ :=
  if hs : s < k then List.ofFn (coords ⟨s, hs⟩) else []

private def nativeParts (a : ChunkedArrays) (coordsOf : ℕ → List ℕ) (s j : ℕ) : ℕ × ℕ :=
  let n := (vals a.global)[(vals a.decomp)[j]!]!
  let p := (vals a.grid)[j]!
  let c := (coordsOf s)[j]!
  (partStart n p c, partEnd n p c)

/-- The callback boundary only constrains arrays whose grid matches the communicator. -/
def ChunkedRankSourceSpec {R : Type} {M : ℕ} (inst : ChunkedArrays → ChunkedRanks R)
    (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ) : Prop :=
  (∀ s j, coords s j < grid j) ∧
  ∀ a, List.ofFn grid = vals a.grid →
    ValidRankSource (inst a) k a.grid.length (nativeCoords coords) (nativeParts a (nativeCoords coords))

private def headerCounts (a : ChunkedArrays) (coordsOf : ℕ → List ℕ) (k : ℕ) : List ℕ :=
  (List.range k).map fun s => chunkedRankCount (vals a.global) (vals a.extra) (vals a.grid)
    (vals a.decomp) (coordsOf s)

private def canonicalWords (a : ChunkedArrays) (code width : ℕ) (coordsOf : ℕ → List ℕ) (k : ℕ) : List ℕ :=
  let len := chunkedHeaderBytes a.global.length a.extra.length a.grid.length k
  headerWords code width (vals a.global) (vals a.extra) (vals a.grid) (vals a.decomp) (vals a.perm)
    coordsOf (nativeParts a coordsOf) k len (len + (vals a.global).prod * (vals a.extra).prod * width)
    (headerCounts a coordsOf k)

omit [NeZero k] in
private theorem nativeRankFacts {R : Type} {M : ℕ} (inst : ChunkedArrays → ChunkedRanks R)
    (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ) (native : ChunkedRankSourceSpec inst grid coords)
    (a : ChunkedArrays) (hg : List.ofFn grid = vals a.grid) :
    ∀ s < k, (nativeCoords coords s).length = a.grid.length ∧
      ∀ j < a.grid.length, (nativeCoords coords s)[j]! < (vals a.grid)[j]! ∧
        nativeParts a (nativeCoords coords) s j =
          (partStart (vals a.global)[(vals a.decomp)[j]!]! (vals a.grid)[j]! (nativeCoords coords s)[j]!,
           partEnd (vals a.global)[(vals a.decomp)[j]!]! (vals a.grid)[j]! (nativeCoords coords s)[j]!) := by
  have hm : M = a.grid.length := by simpa [vals_length] using congrArg List.length hg
  intro s hs
  refine ⟨by simp [nativeCoords, hs, hm], fun j hj => ⟨?_, rfl⟩⟩
  have hj' : j < M := by omega
  simpa [nativeCoords, hs, ← hg, List.getElem!_eq_getElem?_getD,
    List.getElem?_eq_getElem (by simpa using hj' : j < (List.ofFn grid).length),
    List.getElem?_eq_getElem (by simpa using hj' : j < (List.ofFn (coords ⟨s, hs⟩)).length)]
    using native.1 ⟨s, hs⟩ ⟨j, hj'⟩

private def CanonicalHeader {M : ℕ} (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ)
    (a : ChunkedArrays) (h : ProducedHeader) : Prop :=
  List.ofFn grid = vals a.grid ∧ layoutValidSpec (vals a.global) (vals a.extra) (vals a.grid)
    (vals a.decomp) (vals a.perm) k ∧
  let W := canonicalWords a h.code.val h.width.val (nativeCoords coords) k
  toBytes h.bytes = (W.map le64).flatten ∧ (∀ w ∈ W, w < 2 ^ 64) ∧
    W.length = 12 + 2 * a.global.length + a.extra.length + 2 * M + k * (M + 2 * a.global.length + 2)

omit [NeZero k] in
set_option maxHeartbeats 1200000 in
private theorem buildChunked_canonical {R : Type} {M : ℕ} (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ)
    (native : ChunkedRankSourceSpec inst grid coords) (ranks myRank : Std.Usize)
    (hranks : ranks.val = k) (hmy : myRank.val < k) (reserve : ℕ → Bool)
    (code : Std.U64) (width : Std.Usize) (hwidth : 0 < width.val) (a : ChunkedArrays) (h : ProducedHeader)
    (hb : (buildChunked inst source (List.ofFn grid) ranks myRank reserve code width a).run = ok (.ok h)) :
    h.code = code ∧ h.width = width ∧ CanonicalHeader grid coords a h := by
  obtain ⟨gres, hg, _, htable⟩ := chunked_header_table_final code width ranks a.global a.extra a.grid a.decomp a.perm
  simp only [buildChunked, ExceptT.mk, ExceptT.run] at hb
  cases gres with
  | Err e => simp only [hg, bind_tc_eq, bind_ok] at hb
             cases ok_inj hb
  | Ok geom =>
    simp only [hg, bind_tc_eq, bind_ok] at hb
    split at hb
    · cases ok_inj hb
    rename_i hg'
    have hgrid : List.ofFn grid = vals a.grid := not_not.mp hg'
    split at hb
    · cases ok_inj hb
    have hlim : (List.replicate geom.header_len.val (0#u8)).length ≤ Usize.max := by
      simpa using usize_val_le_max geom.header_len
    let buf := Slice.from (List.replicate geom.header_len.val (0#u8)) hlim
    have hbl : buf.length = geom.header_len.val := by simp [buf, Slice.length]
    let cs := nativeCoords coords
    have hpart := nativeRankFacts inst grid coords native a hgrid
    obtain ⟨res, bytes, st, ht, hfin, himage, _, _⟩ := htable geom rfl (inst a) (source a) buf myRank
      cs (nativeParts a cs) hbl (hranks ▸ hmy) (by rw [hranks]; exact native.2 a hgrid)
      (by rw [hranks]; exact hpart)
    simp only [boundedSlice, dite_eq_left hlim, show Slice.from _ hlim = buf from rfl,
      bind_ok, ht] at hb
    cases res with
    | Err e => cases ok_inj hb
    | Ok rk =>
      have hh : h = ⟨code, width, bytes, rk, geom.end⟩ := (Except.ok.inj (ok_inj hb)).symm
      subst h
      obtain ⟨hvalid, hlen, hend, _, _⟩ := geometry_facts a.global a.extra a.grid a.decomp a.perm ranks width geom hg
      rw [hranks] at hvalid hlen
      have hfinal : chunkedFinalOffset geom.header_len.val width.val (headerCounts a cs k) = geom.end.val := by
        simpa [headerCounts, hranks] using (hfin.mp ⟨rk, rfl⟩)
      have hbytes : toBytes bytes = (List.map le64 (canonicalWords a code.val width.val cs k)).flatten := by
        have := (himage rk rfl).1
        simpa [canonicalWords, headerCounts, ← hlen, ← hend, hranks] using this
      refine ⟨rfl, rfl, hgrid, hvalid, hbytes, ?_, ?_⟩
      · change ∀ w ∈ canonicalWords a code.val width.val cs k, w < 2^64
        unfold canonicalWords
        dsimp only
        rw [← hlen, ← hend]
        have ul (x : Std.Usize) : x.val < 2 ^ 64 := Nat.lt_of_le_of_lt (usize_val_le_max x) (Nat.lt_succ_of_le usize_max_le)
        have sl (b : Slice Std.Usize) : (vals b).length < 2 ^ 64 := by
          rw [vals_length]; exact ul (Slice.len b)
        have vl (b : Slice Std.Usize) (x : ℕ) (hx : x ∈ vals b) : x < 2 ^ 64 := by
          obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx; exact ul y
        apply headerWords_words_lt_u64 _ _ _ _ _ _ _ _ _ _ _ _ _ code.hBounds (ul width)
          (ul geom.header_len) (ul geom.end) (sl _) (sl _) (sl _) (hranks ▸ ul ranks)
          (vl _) (vl _) (vl _) (vl _) (vl _)
        · intro s hs x hx
          have hx' := List.mem_of_mem_take hx
          rw [List.mem_iff_getElem] at hx'
          obtain ⟨j, hj, rfl⟩ := hx'
          change j < (nativeCoords coords s).length at hj
          have hj' : j < a.grid.length := by rwa [(hpart s hs).1] at hj
          have hcoord := ((hpart s hs).2 j hj').1
          rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some] at hcoord
          have hgj : j < (vals a.grid).length := by rwa [vals_length]
          rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hgj, Option.getD_some] at hcoord
          exact hcoord.trans (vl _ _ (List.getElem_mem hgj))
        · intro s hs j hj
          have hj' : j < a.grid.length := by rwa [hvalid.2.2.2.2.1, vals_length] at hj
          obtain ⟨hc, hp⟩ := (hpart s hs).2 j hj'
          have hd : (vals a.decomp)[j]! < (vals a.global).length := by
            rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
            exact hvalid.2.2.2.2.2.2.2.2.2.2.1 _ (List.getElem_mem hj)
          have hn : (vals a.global)[(vals a.decomp)[j]!]! < 2 ^ 64 := by
            rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hd, Option.getD_some]
            exact vl _ _ (List.getElem_mem hd)
          have hst := partStart_le_partEnd (vals a.global)[(vals a.decomp)[j]!]! (vals a.grid)[j]! (cs s)[j]!
          have hen := partEnd_le_length (vals a.global)[(vals a.decomp)[j]!]! (vals a.grid)[j]! (cs s)[j]!
            (by omega) hc
          rw [hp]; exact ⟨lt_of_le_of_lt (hst.trans hen) hn, lt_of_le_of_lt hen hn⟩
        · simp [headerCounts]
        · intro c hc
          have he := chunkedFinalOffset_eq geom.header_len.val width.val (headerCounts a cs k)
          rw [hfinal] at he
          have := List.le_sum_of_mem hc
          have := ul geom.end
          nlinarith
        · exact hfinal
      · change (canonicalWords a code.val width.val cs k).length = _
        have geq : a.grid.length = M := by simpa [vals_length] using (congrArg List.length hgrid).symm
        have hd : (vals a.decomp).length = a.grid.length := hvalid.2.2.2.2.1.trans (vals_length _)
        have hp : (vals a.perm).length = a.global.length := hvalid.2.2.2.2.2.1.trans (vals_length _)
        simp only [canonicalWords, headerWords, List.length_append, List.length_cons, List.length_nil]
        rw [ChunkedHeaderWords.recordsWords_length _ _ _ _ _ _ _ (fun s hs => by
          simp only [headerCounts, List.length_map, List.length_range] at hs
          rw [hd]; exact (hpart s hs).1.ge)]
        simp only [vals_length, hd, hp,
          headerCounts, List.length_map, List.length_range, geq]
        ring


private lemma layout_grid_length {M : ℕ} (a : ChunkedArrays) (grid : Fin M → ℕ)
    (h : List.ofFn grid = vals a.grid) : (vals a.grid).length = M := by rw [← h, List.length_ofFn]

private noncomputable def headerLayout {M : ℕ} (grid : Fin M → ℕ) (a : ChunkedArrays) (b : Slice Std.U8)
    (hg : List.ofFn grid = vals a.grid)
    (hv : layoutValidSpec (vals a.global) (vals a.extra) (vals a.grid) (vals a.decomp) (vals a.perm) k) :
    ChunkedLayout (vals a.global).length M k :=
  layout_grid_length a grid hg ▸ writerLayoutOf b.val (vals a.global) (vals a.extra)
    (vals a.grid) (vals a.decomp) (vals a.perm) k hv

omit [NeZero k] in
private lemma headerLayout_fields {M : ℕ} (grid : Fin M → ℕ) (a : ChunkedArrays) (b : Slice Std.U8)
    (hg : List.ofFn grid = vals a.grid) (hv : layoutValidSpec (vals a.global) (vals a.extra)
      (vals a.grid) (vals a.decomp) (vals a.perm) k) :
    let L := headerLayout grid a b hg hv
    List.ofFn L.globalShape = vals a.global ∧ L.extra = vals a.extra ∧ List.ofFn L.grid = vals a.grid ∧
      List.ofFn (fun t => (L.decomp t : ℕ)) = vals a.decomp ∧ List.ofFn (fun i => (L.perm i : ℕ)) = vals a.perm := by
  have inner {m : ℕ} (hm : (vals a.grid).length = m) :
      let L : ChunkedLayout (vals a.global).length m k := hm ▸ writerLayoutOf b.val (vals a.global)
        (vals a.extra) (vals a.grid) (vals a.decomp) (vals a.perm) k hv
      List.ofFn L.globalShape = vals a.global ∧ L.extra = vals a.extra ∧ List.ofFn L.grid = vals a.grid ∧
        List.ofFn (fun t => (L.decomp t : ℕ)) = vals a.decomp ∧ List.ofFn (fun i => (L.perm i : ℕ)) = vals a.perm := by
    subst m
    exact writerLayoutOf_fields ..
  exact inner (layout_grid_length a grid hg)

private noncomputable def headerView {M : ℕ} (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ)
    (a : ChunkedArrays) (h : ProducedHeader) (b : Slice Std.U8) (size : ℕ)
    (hc : CanonicalHeader grid coords a h) : ChunkedFileView (vals a.global).length M k :=
  ⟨size, nonLayoutBytesOk b.val (canonicalWords a h.code.val h.width.val (nativeCoords coords) k)
      (vals a.global).length (vals a.extra).length M k,
    headerLayout grid a b hc.1 hc.2.1, wordAt b.val 80⟩

private theorem toBytes_inj {a b : Slice Std.U8} (h : toBytes a = toBytes b) : a.val = b.val := by
  apply List.map_injective_iff.mpr _ h
  intro a b he
  apply UScalar.eq_of_val_eq
  simpa [Nat.mod_eq_of_lt a.hBounds, Nat.mod_eq_of_lt b.hBounds] using congrArg UInt8.toNat he

omit [NeZero k] in
private theorem scanView_agrees {M : ℕ} (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ)
    (a : ChunkedArrays) (h : ProducedHeader) (b : Slice Std.U8) (size : ℕ)
    (hsize : 96 ≤ size) (hc : CanonicalHeader grid coords a h) :
    h.bytes.val = b.val ↔ chunkedScan (headerView grid coords a h b size hc) grid coords = none := by
  let cs := nativeCoords coords
  let W := canonicalWords a h.code.val h.width.val cs k
  have hm := layout_grid_length a grid hc.1
  have hc' : ∀ r : Fin k, List.ofFn (coords r) = cs r.val := by intro r; simp [cs, nativeCoords, r.isLt]
  have hcl : ∀ r < k, (cs r).length = M := by intro r hr; simp [cs, nativeCoords, hr]
  have heq : h.bytes.val = b.val ↔ toBytes h.bytes = toBytes b :=
    ⟨fun e => by simp [toBytes, e], toBytes_inj⟩
  rw [heq]
  exact bytes_eq_iff_derived_chunkedScan b h.bytes size hsize h.code.val h.width.val
    (vals a.global) (vals a.extra) (vals a.grid) (vals a.decomp) (vals a.perm) hc.2.1 rfl rfl hm
    grid coords cs (nativeParts a cs) _ _ (headerCounts a cs k) hc.1 hc' hcl (by simp [headerCounts])
    W rfl hc.2.2.2.1 (by simpa only [vals_length] using hc.2.2.2.2) hc.2.2.1

omit [NeZero k] in
private theorem canonicalScalar {M : ℕ} {grid : Fin M → ℕ} {coords : Fin k → Fin M → ℕ}
    {a : ChunkedArrays} {h : ProducedHeader} (hc : CanonicalHeader grid coords a h) :
    (wordAt h.bytes.val 32, wordAt h.bytes.val 40) = (h.code.val, h.width.val) := by
  have hp := (bytes_eq_flatten_le64_iff _ _ hc.2.2.2.1).mp hc.2.2.1 |>.2
  have hl := hc.2.2.2.2
  exact Prod.ext (by simpa [canonicalWords, headerWords] using hp 4 (by omega))
    (by simpa [canonicalWords, headerWords] using hp 5 (by omega))

omit [NeZero k] in
private lemma canonicalIdent {M : ℕ} {grid : Fin M → ℕ} {coords : Fin k → Fin M → ℕ}
    {a : ChunkedArrays} {h : ProducedHeader} (hc : CanonicalHeader grid coords a h) :
    let W := canonicalWords a h.code.val h.width.val (nativeCoords coords) k
    identWords W (vals a.global).length (vals a.extra).length M k =
      chunkedLayoutWords (withRankCoord (headerLayout grid a h.bytes hc.1 hc.2.1) coords) 1 := by
  have hm := layout_grid_length a grid hc.1
  have hcoord : ∀ s < k, (nativeCoords coords s).length = (vals a.grid).length := by
    intro s hs; simp [nativeCoords, hs, hm]
  have hlist : (List.range k).map (nativeCoords coords) = List.ofFn (fun s => List.ofFn (coords s)) := by
    apply List.ext_getElem (by simp)
    intro j hj _
    simp [nativeCoords, show j < k by simpa using hj]
  obtain ⟨hg, hx, hgr, hd, hp⟩ := headerLayout_fields grid a h.bytes hc.1 hc.2.1
  unfold canonicalWords
  let len := chunkedHeaderBytes a.global.length a.extra.length a.grid.length k
  have hi := identWords_headerWords h.code.val h.width.val (vals a.global) (vals a.extra)
    (vals a.grid) (vals a.decomp) (vals a.perm) (nativeCoords coords) (nativeParts a (nativeCoords coords)) k
    len (len + (vals a.global).prod * (vals a.extra).prod * h.width.val) (headerCounts a (nativeCoords coords) k)
    hc.2.1.2.2.2.2.1 hc.2.1.2.2.2.2.2.1 hcoord (by simp [headerCounts])
  rw [hm] at hi
  dsimp only
  rw [hi]
  -- Keep the communicator dimension in the layout while replacing the untyped fields.
  simp only [chunkedLayoutWords, withRankCoord, hg, hx, hgr, hd, hp, hlist]

omit [NeZero k] in
private theorem canonicalCompare {M : ℕ} {grid : Fin M → ℕ} {coords : Fin k → Fin M → ℕ}
    {a b : ChunkedArrays} {h p : ProducedHeader} (hc : CanonicalHeader grid coords a h)
    (pc : CanonicalHeader grid coords b p) :
    h.bytes.val = p.bytes.val ↔
      (wordAt h.bytes.val 32, wordAt h.bytes.val 40) = (wordAt p.bytes.val 32, wordAt p.bytes.val 40) ∧
      (vals a.global).length :: chunkedLayoutWords (withRankCoord (headerLayout grid a h.bytes hc.1 hc.2.1) coords) 1 =
        (vals b.global).length :: chunkedLayoutWords (withRankCoord (headerLayout grid b p.bytes pc.1 pc.2.1) coords) 1 := by
  let Wa := canonicalWords a h.code.val h.width.val (nativeCoords coords) k
  let Wb := canonicalWords b p.code.val p.width.val (nativeCoords coords) k
  have hb : h.bytes.val = p.bytes.val ↔ Wa = Wb := by
    constructor
    · intro eq
      apply flatten_le64_inj hc.2.2.2.1 pc.2.2.2.1
      rw [← hc.2.2.1, ← pc.2.2.1]; simp [toBytes, eq]
    · intro eq
      apply toBytes_inj
      rw [hc.2.2.1, pc.2.2.1]
      exact congrArg (fun W => (W.map le64).flatten) eq
  rw [hb]
  constructor
  · intro he
    have hn : (vals a.global).length = (vals b.global).length := by
      simpa [Wa, Wb, canonicalWords, headerWords] using congrArg (·[6]!) he
    have hx : (vals a.extra).length = (vals b.extra).length := by
      simpa [Wa, Wb, canonicalWords, headerWords] using congrArg (·[7]!) he
    rw [← canonicalIdent hc, ← canonicalIdent pc]
    refine ⟨by rw [show h.bytes.val = p.bytes.val from hb.mpr he], ?_⟩
    rw [hn, hx]
    exact congrArg (fun W => (vals b.global).length :: identWords W (vals b.global).length
      (vals b.extra).length M k) he
  · rw [canonicalScalar hc, canonicalScalar pc, Prod.mk.injEq, List.cons.injEq]
    rintro ⟨⟨hcode, hwidth⟩, hn, hw⟩
    let La := withRankCoord (headerLayout grid a h.bytes hc.1 hc.2.1) coords
    let Lb := withRankCoord (headerLayout grid b p.bytes pc.1 pc.2.1) coords
    have fieldsA := headerLayout_fields grid a h.bytes hc.1 hc.2.1
    have fieldsB := headerLayout_fields grid b p.bytes pc.1 pc.2.1
    have agree {n₁ n₂ : ℕ} (e : n₁ = n₂) (A : ChunkedLayout n₁ M k) (B : ChunkedLayout n₂ M k)
        (he : chunkedLayoutWords A 1 = chunkedLayoutWords B 1) :
        List.ofFn A.globalShape = List.ofFn B.globalShape ∧ A.extra = B.extra ∧
          List.ofFn A.grid = List.ofFn B.grid ∧ List.ofFn (fun t => (A.decomp t : ℕ)) = List.ofFn (fun t => (B.decomp t : ℕ)) ∧
          List.ofFn (fun i => (A.perm i : ℕ)) = List.ofFn (fun i => (B.perm i : ℕ)) := by
      subst n₂
      obtain ⟨rfl, _⟩ := (chunkedLayoutWords_inj A B 1 1).mp he
      exact ⟨rfl, rfl, rfl, rfl, rfl⟩
    obtain ⟨hg, hx, hgr, hd, hp⟩ := agree hn La Lb hw
    have hg' : vals a.global = vals b.global := fieldsA.1.symm.trans (hg.trans fieldsB.1)
    have hx' : vals a.extra = vals b.extra := fieldsA.2.1.symm.trans (hx.trans fieldsB.2.1)
    have hgr' : vals a.grid = vals b.grid := hc.1.symm.trans pc.1
    have hd' : vals a.decomp = vals b.decomp := fieldsA.2.2.2.1.symm.trans (hd.trans fieldsB.2.2.2.1)
    have hp' : vals a.perm = vals b.perm := fieldsA.2.2.2.2.symm.trans (hp.trans fieldsB.2.2.2.2)
    have hlen (x y : Slice Std.Usize) (e : vals x = vals y) : x.length = y.length := by
      simpa only [vals_length] using congrArg List.length e
    have hparts : nativeParts a (nativeCoords coords) = nativeParts b (nativeCoords coords) := by
      funext s j; simp [nativeParts, hg', hgr', hd']
    simp only [Wa, Wb, canonicalWords, headerCounts, hparts, hcode, hwidth, hg', hx', hgr', hd', hp',
      hlen _ _ hg', hlen _ _ hx', hlen _ _ hgr']

private def decodeChunked (b : Slice Std.U8) (size : Std.Usize) :
    ExceptT ChunkedScanOutcome Result (Std.U64 × Std.Usize × ChunkedArrays) := ExceptT.mk (do
  match ← chunked_parse_scalar_header b size with
  | .Err _ => ok (.error .invalidFile)
  | .Ok (code, width) =>
    let sw ← ScalarCodeKernel.scalar_width code
    let rw ← FormatKernel.retired_scalar_width code
    match ← scalar_status (widthU64 sw) (widthU64 rw) width false with
    | .Retired => ok (.error (.unsupportedScalar code.val))
    | .Unknown => ok (.error .invalidFile)
    | .Supported =>
      match ← (scanArrays b).run with
      | .error e => ok (.error e)
      | .ok a => ok ((boundedUsize width.val).elim (.error .invalidFile) (fun w => .ok (code, w, a))))

private def parseChunked {R : Type} (inst : ChunkedArrays → ChunkedRanks R) (source : ChunkedArrays → R)
    (commGrid : List ℕ) (ranks myRank : Std.Usize) (reserve : ℕ → Bool)
    (b : Slice Std.U8) (size : Std.Usize) : ExceptT ChunkedScanOutcome Result ProducedHeader := ExceptT.mk (do
  match ← (decodeChunked b size).run with
  | .error e => ok (.error e)
  | .ok (code, width, a) =>
    match ← (buildChunked inst source commGrid ranks myRank reserve code width a).run with
    | .error e => ok (.error e)
    | .ok h => ok (if h.bytes.val = b.val then .ok h else .error .invalidFile))

private def voteScan {α : Type} (sem : MpiSemantics k) (f : Fin k → Except ChunkedScanOutcome α) :
    Result (Fin k → Except ChunkedScanOutcome α) := do
  let passed ← stageMin sem (fun s => (f s).isOk)
  ok fun s => if passed then f s else
    match f s with
    | .ok _ => .error (.precondition .preparation)
    | .error e => .error e

private def stopRanks {α β : Type} (f : Fin k → Except ChunkedScanOutcome α) :
    Result (Fin k → Except ChunkedScanOutcome β) :=
  rankResults k fun s => match f s with
  | .error e => ok (.error e)
  | .ok _ => fail .panic

/-- Native `file_get_size` after its checked conversion, metadata allocation, and actual
transfer counts/buffer contents from `MPI_File_read_at_all`. A peer requests zero bytes;
its reserved buffer is still broadcast-sized. `read` includes zero padding if MPI reports it. -/
structure ChunkedScanInputs (k : ℕ) where
  size : Fin k → Option Std.Usize
  allocPrefix : Fin k → Bool
  readPrefix : Fin k → Option (ℕ × Slice Std.U8)
  allocHeader : Fin k → ℕ → Bool
  readHeader : Fin k → ℕ → Option (ℕ × Slice Std.U8)
  allocCanonical : Fin k → ℕ → Bool

private def scanMetadata (sem : MpiSemantics k) (len : ℕ) (alloc : Fin k → Bool)
    (read : Fin k → Option (ℕ × Slice Std.U8)) :
    Result (Fin k → Except ChunkedScanOutcome (Slice Std.U8)) := do
  let allocOut ← voteScan sem (fun s => if alloc s then .ok () else .error (.allocFailed len))
  if (allocOut 0).isOk then
    let passed ← stageMin sem fun s => match read s with
      | some (count, b) => decide (count = (if s = 0 then len else 0) ∧ b.length = len)
      | none => false
    if passed then
      let wire := fun s => (read s).elim [] (fun (_, b) => b.val)
      let bytes ← rankResults k (fun s => boundedSlice (sem.bcast 0 wire s))
      ok fun s => .ok (bytes s)
    else ok fun _ => .error (.precondition .metadataRead)
  else stopRanks allocOut

private def scanBeforeParse (sem : MpiSemantics k) (i : ChunkedScanInputs k) :
    Result (Fin k → Except ChunkedScanOutcome (Slice Std.U8 × Std.Usize)) := do
  let sizes ← voteScan sem (fun s => (i.size s).elim (.error .invalidFile) Except.ok)
  match sizes 0 with
  | .error _ => stopRanks sizes
  | .ok _ =>
    let pfx ← scanMetadata sem 96 i.allocPrefix i.readPrefix
    match pfx 0 with
    | .error _ => stopRanks pfx
    | .ok _ =>
      let lengths ← rankResults k fun s => (do
        let b ← ExceptT.mk (ok (pfx s))
        let size ← ExceptT.mk (ok (sizes s))
        kernelResult (chunked_validate_prefix b size)).run
      let agreed ← voteScan sem lengths
      match agreed 0 with
      | .error _ => stopRanks agreed
      | .ok len =>
        let header ← scanMetadata sem len.val (fun s => i.allocHeader s len.val)
          (fun s => i.readHeader s len.val)
        ok fun s => (header s).bind fun b => (sizes s).map fun sz => (b, sz)

private def scanParse {R : Type} (inst : ChunkedArrays → ChunkedRanks R) (source : ChunkedArrays → R)
    (commGrid : List ℕ) (ranks : Std.Usize) (rank : Fin k → Std.Usize) (i : ChunkedScanInputs k)
    (header : Fin k → Except ChunkedScanOutcome (Slice Std.U8 × Std.Usize)) :
    Result (Fin k → Except ChunkedScanOutcome ProducedHeader) :=
  rankResults k fun s => match header s with
    | .error e => ok (.error e)
    | .ok (b, sz) => (parseChunked inst source commGrid ranks (rank s) (i.allocCanonical s) b sz).run

/-- `scan` from native results; every exit from `parseChunked` enters one final MIN vote. -/
def runChunkedScan {R : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (commGrid : List ℕ) (ranks : Std.Usize)
    (rank : Fin k → Std.Usize) (i : ChunkedScanInputs k) :
    Result (Fin k → Except ChunkedScanOutcome ProducedHeader) := do
  let header ← scanBeforeParse sem i
  match header 0 with
  | .error _ => stopRanks header
  | .ok _ =>
    let parsed ← scanParse inst source commGrid ranks rank i header
    voteScan sem parsed

structure PreparedChunkedRead where
  header : ProducedHeader
  len : Std.Usize

private def prepChunked {R : Type} (inst : ChunkedArrays → ChunkedRanks R) (source : ChunkedArrays → R)
    (commGrid : List ℕ) (ranks myRank : Std.Usize) (reserve : ℕ → Bool)
    (code : Std.U64) (width : Std.Usize) (a : ChunkedArrays) (elems limit : Std.Usize) :
    Result (Except ChunkedReadError PreparedChunkedRead) := do
  match ← checked_local_byte_count elems width limit with
  | .Err _ => ok (.error ((viewHeaderPrepErr false false false false 0).getD .prepInvalid))
  | .Ok len =>
    let sw ← ScalarCodeKernel.scalar_width code
    if sw ≠ some width then ok (.error .prepInvalid) else
      match ← (buildChunked inst source commGrid ranks myRank reserve code width a).run with
      | .ok h => ok (match viewHeaderPrepErr true true true (elems == h.rank.count) h.bytes.length with
        | none => .ok ⟨h, len⟩
        | some e => .error e)
      | .error (.allocFailed requested) =>
        ok (.error ((viewHeaderPrepErr true true false false requested).getD .prepInvalid))
      | .error _ => ok (.error ((viewHeaderPrepErr true false false false 0).getD .prepInvalid))

private def prepError {α : Type} : Except ChunkedReadError α → Option ChunkedReadError
  | .ok _ => none
  | .error e => some e

private def prepareChunkedRead {α : Type} (sem : MpiSemantics k) (localRes : Fin k → Except ChunkedReadError α) :
    Result PreparationOutcome := do
  let words ← rankResults k fun s =>
    preparation_state_word (preparationLocalOf (viewHeaderToLocalError (prepError (localRes s))))
  let reduced := sem.allreduceMax (fun s => [(words s).val]) 0
  preparation_outcome (if reduced = [0] then 0#i32 else if reduced = [2] then 2#i32 else 1#i32)

structure ChunkedReadInputs (k : ℕ) (α : Type) where
  scan : ChunkedScanInputs k
  allocReader : Fin k → ℕ → Bool
  allocPayload : Fin k → ℕ → Bool
  /-- Count and decoded elements from the native read and scalar codec. -/
  readPayload : Fin k → ℕ → ℕ → Option (ℕ × List α)
  injectCleanup : Bool

private def chunkedReadAction {α : Type} (sem : MpiSemantics k) (i : ChunkedReadInputs k α)
    (prepared : Fin k → Except ChunkedReadError PreparedChunkedRead)
    (found : Fin k → Except ChunkedScanOutcome ProducedHeader) :
    Result (Fin k → Except ChunkedReadError (List α)) := do
  match found 0 with
  | .error _ => rankResults k fun s => match found s with
    | .error e => ok (.error (.scanErr e))
    | .ok _ => fail .panic
  | .ok _ =>
    let readers ← rankResults k fun s => match prepared s with
      | .ok h => ok h
      | .error _ => fail .panic
    let same ← stageMin sem fun s => match found s with
      | .ok h => decide (h.bytes.val = (readers s).header.bytes.val)
      | .error _ => false
    if !same then ok fun _ => .error .writerLayoutMismatch else
      let alloc := fun s => i.allocPayload s (readers s).len.val
      let allocated ← stageMin sem alloc
      if !allocated then
        ok (fun s => .error (if alloc s then .payloadAllocPrecondition
          else .payloadAllocFailed (readers s).len.val))
      else
        let payload := fun s => i.readPayload s (readers s).header.rank.offset.val (readers s).len.val
        let readOk ← stageMin sem fun s => match payload s with
          | some (n, _) => decide (n = (readers s).len.val)
          | none => false
        if !readOk then ok fun _ => .error .payloadReadPrecondition else
          rankResults k fun s => match payload s with
            | some (_, src) => ok (.ok src)
            | none => fail .panic

private def finishChunkedRead {α : Type} (sem : MpiSemantics k) (inject : Bool)
    (action : Fin k → Except ChunkedReadError (List α)) (before : Fin k → List α)
    (r : Fin k) : ChunkedReadOutcome × List α :=
  let errors := fun s => prepError (action s)
  let anyFailed := sem.allreduceMax (fun s => [if (postCleanupLocal inject errors s).isSome then 1 else 0]) r
  let out := postCleanupOutcome inject errors anyFailed r
  (out, chunkedReadDst out (before r) ((action r).toOption.getD (before r)))

/-- The reader's prepared header and byte length flow into the file action. The action consumes
`runChunkedScan` directly and only its result is sent to the post-cleanup vote. -/
def runChunkedRead {R : Type} {α : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (commGrid : List ℕ) (ranks : Std.Usize)
    (rank : Fin k → Std.Usize) (i : ChunkedReadInputs k α)
    (code : Std.U64) (width : Std.Usize) (layout : ChunkedArrays) (elems limit : Fin k → Std.Usize)
    (before : Fin k → List α) : Result (Fin k → ChunkedReadOutcome × List α) := do
  let prepared ← rankResults k fun s => prepChunked inst source commGrid ranks (rank s)
    (i.allocReader s) code width layout (elems s) (limit s)
  match ← prepareChunkedRead sem prepared with
  | .PriorityLimit => ok fun s => (.err .prepSizeLimit, before s)
  | .Precondition => ok fun s => (.err ((prepError (prepared s)).getD .prepPrecondition), before s)
  | .Ok =>
    let found ← runChunkedScan sem inst source commGrid ranks rank i.scan
    let action ← chunkedReadAction sem i prepared found
    ok (finishChunkedRead sem i.injectCleanup action before)

private lemma voteScan_eq {α : Type} (sem : MpiSemantics k)
    (results : Fin k → Except ChunkedScanOutcome α) :
    voteScan sem results = ok (fun r =>
      if Agreement.phase (fun s => (results s).isOk) then results r else
      match results r with
      | .ok _ => .error (.precondition .preparation)
      | .error e => .error e) := by
  simp only [voteScan, stageMin_eq, bind_tc_eq, bind_ok]

private lemma voteScan_ok {α : Type} (sem : MpiSemantics k) (x : Fin k → α) :
    voteScan sem (fun r => .ok (x r)) = ok (fun r => .ok (x r)) := by
  rw [voteScan_eq]
  have h : Agreement.phase (fun s => (Except.ok (x s) : Except ChunkedScanOutcome α).isOk) = true :=
    (Agreement.phase_iff _).mpr fun _ => rfl
  simp only [h, ite_true]

private lemma voteScan_errors {α : Type} (sem : MpiSemantics k) (e : Fin k → ChunkedScanOutcome) :
    voteScan sem (fun r : Fin k => (.error (e r) : Except ChunkedScanOutcome α)) =
      ok (fun r => .error (e r)) := by
  rw [voteScan_eq]
  congr 1; funext s; split <;> rfl

omit [NeZero k] in
private lemma stopRanks_errors {α β : Type} (e : Fin k → ChunkedScanOutcome) :
    stopRanks (β := β) (fun r => (.error (e r) : Except ChunkedScanOutcome α)) =
      ok (fun r => .error (e r)) :=
  rankResults_ok _ _ (fun _ => rfl)

private lemma boundedSlice_ok {α : Type} (b : Slice α) : boundedSlice b.val = ok b := by
  unfold boundedSlice
  rw [dite_eq_left b.property, Slice.val_from]

/-- The native metadata stage uses the actual count conditions for root and peers. -/
private def metadataReadFlags (len : ℕ) (read : Fin k → Option (ℕ × Slice Std.U8)) (s : Fin k) : Bool :=
  match read s with
  | some (count, b) => decide (count = (if s = 0 then len else 0) ∧ b.length = len)
  | none => false

private lemma scanMetadata_allocated (sem : MpiSemantics k) (len : ℕ)
    (read : Fin k → Option (ℕ × Slice Std.U8)) :
    scanMetadata sem len (fun _ => true) read =
      if Agreement.phase (metadataReadFlags len read) then
        ok (fun _ => (read 0).elim (.error (.precondition .metadataRead)) (fun (_, b) => .ok b))
      else ok (fun _ => .error (.precondition .metadataRead)) := by
  unfold scanMetadata
  simp only [ite_true, voteScan_ok, bind_tc_eq, bind_ok, Except.isOk, Except.toBool]
  rw [show (fun s => match read s with
    | some (count, b) => decide (count = (if s = 0 then len else 0) ∧ b.length = len)
    | none => false) = metadataReadFlags len read from rfl, stageMin_eq, bind_ok]
  split_ifs with h
  · have hs := (Agreement.phase_iff _).mp h
    have hr : ∀ s, ∃ count b, read s = some (count, b) ∧ b.length = len := by
      intro s
      specialize hs s
      cases hh : read s with
      | none => simp [metadataReadFlags, hh] at hs
      | some v =>
        rcases v with ⟨n, b⟩
        have hcount : n = (if s = 0 then len else 0) ∧ b.length = len := by
          simpa [metadataReadFlags, hh] using hs
        exact ⟨n, b, rfl, hcount.2⟩
    obtain ⟨count, b, hb, _⟩ := hr 0
    rw [hb]; simp only [Option.elim_some]
    have hw : ∀ s, ((read s).elim [] fun (_, b) => b.val).length = len := by
      intro s; obtain ⟨n, bs, he, hl⟩ := hr s
      simpa [he, Slice.length] using hl
    rw [rankResults_ok _ (fun _ => b)]
    · rw [bind_ok]
    · intro s
      rw [sem.bcast_root len 0 _ hw s, hb]
      exact boundedSlice_ok b
  · rfl

private lemma prefixTooShort (pfx : Slice Std.U8) (sz : Std.Usize) (h : sz.val < 96) :
    chunked_validate_prefix pfx sz = ok (.Err .InvalidChunkedMetadata) := by
  obtain ⟨o, ho, hspec⟩ := chunked_validate_prefix_refines_spec pfx sz
  have hn : validatePrefixSpec pfx.val sz.val = none := by
    unfold validatePrefixSpec
    split_ifs with hp
    · have hlo : 96 ≤ wordAt pfx.val 16 := hp.2.2.2.1
      have hhi := hp.2.2.2.2.2
      omega
    · rfl
  rw [hn] at hspec
  cases o with
  | Ok _ => cases hspec
  | Err err => cases hspec; exact ho

/-- Exact returned scan result for both short-read behaviors, including a full native count
on a padded prefix. The latter result is `InvalidFile`, not the Algorithm's short-file error. -/
theorem runChunkedScan_short {R : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize) (rank : Fin k → Std.Usize)
    (i : ChunkedScanInputs k) (sizes : Fin k → Std.Usize)
    (hsize : i.size = fun s => some (sizes s)) (hshort : ∀ s, (sizes s).val < 96)
    (ha : i.allocPrefix = fun _ => true) :
    runChunkedScan sem inst source grid ranks rank i =
      ok (fun _ => .error (if Agreement.phase (metadataReadFlags 96 i.readPrefix)
        then .invalidFile else .precondition .metadataRead)) := by
  unfold runChunkedScan scanBeforeParse
  simp only [hsize, Option.elim_some, voteScan_ok, bind_tc_eq, bind_ok, ha, scanMetadata_allocated]
  split_ifs with passed
  · have hs := (Agreement.phase_iff _).mp passed 0
    cases he : i.readPrefix 0 with
    | none => simp [metadataReadFlags, he] at hs
    | some v =>
      obtain ⟨n, pfx⟩ := v
      simp only [Option.elim_some, bind_ok]
      rw [rankResults_ok _ (fun _ => .error .invalidFile)]
      · simp only [bind_ok, voteScan_errors, stopRanks_errors]
      · intro s
        change (Std.bind (ok (Except.ok pfx)) (ExceptT.bindCont fun b =>
          ExceptT.bind (ExceptT.mk (ok (Except.ok (sizes s)))) fun size =>
            kernelResult (chunked_validate_prefix b size))) = _
        simp only [bind_ok, ExceptT.bindCont, ExceptT.bind, ExceptT.mk, bind_tc_eq, kernelResult,
          prefixTooShort pfx (sizes s) (hshort s)]
  · simp only [bind_ok, stopRanks_errors]

/-- `ChunkedHeader.read` agrees on canonical framing. Its short-file result does not model
failure of the native prefix count vote, which exits before parsing or broadcasting. -/
theorem chunkedHeader_read_final {R : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize) (hranks : ranks.val = k)
    (rank : Fin k → Std.Usize) (i : ChunkedScanInputs k) :
    (∀ r, type_of% (chunkedHeader_kernel_stages sem ranks hranks i.size r)) ∧
    (∀ sizes : Fin k → Std.Usize, i.size = (fun s => some (sizes s)) →
      (∀ s, (sizes s).val < 96) → i.allocPrefix = (fun _ => true) →
      Agreement.phase (metadataReadFlags 96 i.readPrefix) = false →
      runChunkedScan sem inst source grid ranks rank i = ok (fun _ => .error (.precondition .metadataRead)) ∧
      ∀ r pfx hdr ranksOk tableOk,
        let model := (chunkedHeaderOf pfx hdr (sizes r).val ranksOk tableOk).read
        model = .error (.failed .invalidFile) ∧
        (ChunkedScanOutcome.precondition .metadataRead).toHeaderCheck ≠ some model) := by
  refine ⟨fun r => chunkedHeader_kernel_stages sem ranks hranks i.size r, ?_⟩
  intro sizes hs hshort ha hcount
  refine ⟨by rw [runChunkedScan_short sem inst source grid ranks rank i sizes hs hshort ha, hcount]; rfl, ?_⟩
  intro r pfx hdr ranksOk tableOk
  let H := chunkedHeaderOf pfx hdr (sizes r).val ranksOk tableOk
  have short := hshort r
  have hlen : H.lengthsOk = false := decide_eq_false fun h => by have := h.1; have := h.2.2.1; omega
  have hm : H.read = .error (.failed .invalidFile) := by
    unfold ChunkedHeader.read
    rw [hlen]
    cases (H.magicOk && (H.version == 4)) <;> rfl
  exact ⟨hm, nofun⟩

private lemma finishChunkedRead_error {α : Type} (sem : MpiSemantics k) (inject : Bool)
    (action : Fin k → Except ChunkedReadError (List α)) (before : Fin k → List α) (r : Fin k)
    (err : ChunkedReadError) (h : action r = .error err) :
    finishChunkedRead sem inject action before r =
      (.err (if inject && r.val == 0 then .postCleanupNative else err), before r) := by
  have hex : ∃ s, (postCleanupLocal inject (fun t => prepError (action t)) s).isSome = true := by
    refine ⟨r, ?_⟩; simp [postCleanupLocal, h, prepError]; split <;> rfl
  unfold finishChunkedRead
  dsimp only
  rw [allreduceMax_failbit, ite_eq_left hex]
  simp [postCleanupOutcome, postCleanupLocal, h, prepError, chunkedReadDst]
  split <;> rfl

private lemma finishChunkedRead_keeps {α : Type} (sem : MpiSemantics k) (inject : Bool)
    (action : Fin k → Except ChunkedReadError (List α)) (before : Fin k → List α) (r : Fin k)
    (e : ChunkedReadError) (h : (finishChunkedRead sem inject action before r).1 = .err e) :
    (finishChunkedRead sem inject action before r).2 = before r := by
  unfold finishChunkedRead at h ⊢
  dsimp only at h ⊢
  rw [h]; rfl

private def agreedParse {α : Type} (localRes : Fin k → Except ChunkedScanOutcome α) (s : Fin k) :
    Except ChunkedScanOutcome α :=
  match localRes s with
  | .error e => .error e
  | .ok h => if Agreement.phase (fun t => (localRes t).isOk) then .ok h
    else .error (.precondition .preparation)

private theorem voteScan_agreed {α : Type} (sem : MpiSemantics k)
    (localRes : Fin k → Except ChunkedScanOutcome α) :
    voteScan sem localRes = ok (agreedParse localRes) := by
  rw [voteScan_eq]
  congr 1
  funext s
  unfold agreedParse
  cases localRes s <;> split <;> rfl

/-- The terminal scan computes the local parse from the broadcast bytes and votes once,
including local errors. A failed native or prefix stage never enters the parse. -/
theorem runChunkedScan_stages {R : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize)
    (rank : Fin k → Std.Usize) (i : ChunkedScanInputs k) :
    runChunkedScan sem inst source grid ranks rank i = (do
      let header ← scanBeforeParse sem i
      match header 0 with
      | .error _ => stopRanks header
      | .ok _ =>
        let parsed ← scanParse inst source grid ranks rank i header
        ok (agreedParse parsed)) := by
  unfold runChunkedScan
  congr 1
  funext header
  split
  · rfl
  · congr 1
    funext parsed
    exact voteScan_agreed sem parsed


private theorem bind_ok_inv {X Y : Type} {x : Result X} {f : X → Result Y} {y : Y}
    (h : Std.bind x f = ok y) : ∃ a, x = ok a ∧ f a = ok y := by
  cases x with
  | ret a => exact ⟨a, rfl, by simpa using h⟩
  | vis e g => simp at h
  | div => simp at h

private theorem rankResults_inv {X : Type} {n : ℕ} {calls : Fin n → Result X} {out : Fin n → X}
    (h : rankResults n calls = ok out) : ∀ s, calls s = ok (out s) := by
  induction n with
  | zero => intro s; exact s.elim0
  | succ n ih =>
    simp only [rankResults, bind_tc_eq] at h
    obtain ⟨a, ha, h⟩ := bind_ok_inv h
    obtain ⟨rest, hr, h⟩ := bind_ok_inv h
    have eq := ok_inj h
    subst out
    exact Fin.cases ha (ih hr)

private theorem resultRan_local {R : Type} {M : ℕ} (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : Fin M → ℕ) (ranks myRank : Std.Usize) (reserve : ℕ → Bool)
    (raw : Slice Std.U8) (size : Std.Usize) (h : ProducedHeader)
    (hp : (parseChunked inst source (List.ofFn grid) ranks myRank reserve raw size).run = ok (.ok h)) :
    ∃ (c : Std.U64) (w : Std.Usize) (a : ChunkedArrays),
      (decodeChunked raw size).run = ok (.ok (c, w, a)) ∧
      (buildChunked inst source (List.ofFn grid) ranks myRank reserve c w a).run = ok (.ok h) ∧
      h.bytes.val = raw.val := by
  simp only [parseChunked, ExceptT.mk, ExceptT.run, bind_tc_eq] at hp
  obtain ⟨head, hh, hp⟩ := bind_ok_inv hp
  cases head with
  | error e => cases ok_inj hp
  | ok triple =>
    obtain ⟨c, w, a⟩ := triple
    obtain ⟨built, hb, hp⟩ := bind_ok_inv hp
    cases built with
    | error e => cases ok_inj hp
    | ok b =>
      change ok (if b.bytes.val = raw.val then Except.ok b else Except.error ChunkedScanOutcome.invalidFile) =
        ok (Except.ok h) at hp
      by_cases e : b.bytes.val = raw.val
      · rw [ite_eq_left e] at hp
        obtain rfl := Except.ok.inj (ok_inj hp)
        exact ⟨c, w, a, hh, hb, e⟩
      · rw [ite_eq_right e] at hp; cases ok_inj hp

private theorem decodeChunked_width (b : Slice Std.U8) (size : Std.Usize) (code : Std.U64)
    (width : Std.Usize) (a : ChunkedArrays) (h : (decodeChunked b size).run = ok (.ok (code, width, a))) :
    0 < width.val ∧ wordAt b.val 24 = size.val := by
  obtain ⟨sc, hsc, hs⟩ := chunked_parse_scalar_header_refines_spec b size
  simp only [decodeChunked, hsc, ExceptT.mk, ExceptT.run, bind_tc_eq, bind_ok] at h
  cases sc with
  | Err e => cases ok_inj h
  | Ok cw =>
    obtain ⟨c, w⟩ := cw
    obtain ⟨sw, rw, status, hsw, hrw, hst, hcheck⟩ := scalar_status_chunked_eq c w
    simp only [hsw, hrw, hst, bind_ok] at h
    have hsize : wordAt b.val 24 = size.val := by
      unfold parseScalarHeaderSpec at hs
      by_cases hfields : PublicChunkedPrefixBytes ≤ b.val.length ∧ wordAt b.val 0 = leValue chunkedMagic ∧
        wordAt b.val 8 = 4 ∧ wordAt b.val 16 = b.val.length ∧ wordAt b.val 24 = size.val ∧
        wordAt b.val 32 ≤ Usize.max ∧ wordAt b.val 40 ≤ Usize.max
      · exact hfields.2.2.2.2.1
      · rw [ite_eq_right hfields] at hs; cases hs
    cases status with
    | Retired => cases ok_inj h
    | Unknown => cases ok_inj h
    | Supported =>
      obtain ⟨arrays, _, h⟩ := bind_ok_inv h
      cases arrays with
      | error e => cases ok_inj h
      | ok ar =>
        dsimp only at h
        unfold boundedUsize at h
        split at h
        · have ew := congrArg (fun p : Std.U64 × Std.Usize × ChunkedArrays => p.2.1.val) (Except.ok.inj (ok_inj h))
          have hw : 0 < w.val := by
            have hc : checkType c.val w.val = .ok () := hcheck.symm
            unfold checkType at hc
            split at hc
            · exact supported_lookup_pos (by assumption)
            · split at hc <;> cases hc
          exact ⟨ew ▸ hw, hsize⟩
        · cases ok_inj h

omit [NeZero k] in
/-- A successful per-rank result is tied to the native buffer and size in that rank's trace.
The final agreement below can keep a local error or replace a local success, never manufacture
another header. -/
private theorem localScanView {R : Type} {M : ℕ} (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ)
    (native : ChunkedRankSourceSpec inst grid coords) (ranks myRank : Std.Usize)
    (hranks : ranks.val = k) (hmy : myRank.val < k) (reserve : ℕ → Bool)
    (raw : Slice Std.U8) (size : Std.Usize) (h : ProducedHeader)
    (hp : (parseChunked inst source (List.ofFn grid) ranks myRank reserve raw size).run = ok (.ok h)) :
    ∃ (a : ChunkedArrays) (hc : CanonicalHeader grid coords a h),
      h.bytes.val = raw.val ∧ chunkedScan (headerView grid coords a h raw size.val hc) grid coords = none := by
  obtain ⟨c, w, a, hd, hb, hbytes⟩ := resultRan_local inst source grid ranks myRank reserve raw size h hp
  obtain ⟨hw, hsz⟩ := decodeChunked_width raw size c w a hd
  obtain ⟨_, _, hc⟩ := buildChunked_canonical inst source grid coords native ranks myRank hranks hmy reserve c w hw a h hb
  have hsize : 96 ≤ size.val := by
    let W := canonicalWords a h.code.val h.width.val (nativeCoords coords) k
    have hlen := hc.2.2.2.2
    change W.length = _ at hlen
    have hword := (bytes_eq_flatten_le64_iff _ W hc.2.2.2.1).mp hc.2.2.1 |>.2 3 (by omega)
    rw [hbytes, show 8 * 3 = 24 by decide, hsz] at hword
    have hv : size.val = chunkedHeaderBytes a.global.length a.extra.length a.grid.length k +
        (vals a.global).prod * (vals a.extra).prod * h.width.val := by
      simpa [W, canonicalWords, headerWords] using hword
    unfold chunkedHeaderBytes chunkedHeaderWords at hv
    omega
  exact ⟨a, hc, hbytes, (scanView_agrees grid coords a h raw size.val hsize hc).mp hbytes⟩

private lemma agreedParse_shape {X : Type} (localRes : Fin k → Except ChunkedScanOutcome X) :
    (∃ errors : Fin k → ChunkedScanOutcome, agreedParse localRes = fun s => .error (errors s)) ∨
    (∃ headers : Fin k → X, agreedParse localRes = fun s => .ok (headers s)) := by
  by_cases h : Agreement.phase (fun s => (localRes s).isOk) = true
  · have hs := (Agreement.phase_iff _).mp h
    have hx (s) : ∃ x, localRes s = .ok x := by
      specialize hs s
      cases hlocal : localRes s with
      | ok x => exact ⟨x, rfl⟩
      | error e => rw [hlocal] at hs; cases hs
    choose headers hh using hx
    right; exact ⟨headers, funext fun s => by simp [agreedParse, hh s, h]⟩
  · left
    let e := fun s => match localRes s with | .error e => e | .ok _ => .precondition .preparation
    exact ⟨e, funext fun s => by cases hs : localRes s <;> simp [agreedParse, e, hs, h]⟩

omit [NeZero k] in
private theorem stopRanks_only_errors {X Y : Type} (xs : Fin k → Except ChunkedScanOutcome X)
    (out : Fin k → Except ChunkedScanOutcome Y) (h : stopRanks xs = ok out) (s : Fin k) :
    ∃ e, out s = .error e := by
  have hs := rankResults_inv h s
  cases hx : xs s with
  | error e => exact ⟨e, (ok_inj (by simpa only [hx] using hs)).symm⟩
  | ok x => simp [hx, Result.fail_eq_vis] at hs

/-- The result returned by the executable scan, with its final MIN agreement on the very local
results that it consumes. Successful headers carry a view of the bytes actually read. -/
private theorem scanReturned {R : Type} {M : ℕ} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ)
    (native : ChunkedRankSourceSpec inst grid coords) (ranks : Std.Usize) (hranks : ranks.val = k)
    (rank : Fin k → Std.Usize) (hmy : ∀ s, (rank s).val < k) (i : ChunkedScanInputs k)
    (out : Fin k → Except ChunkedScanOutcome ProducedHeader)
    (h : runChunkedScan sem inst source (List.ofFn grid) ranks rank i = ok out) :
    (∃ errors : Fin k → ChunkedScanOutcome, out = fun s => .error (errors s)) ∨
    ∃ (found : Fin k → ProducedHeader) (header : Fin k → Except ChunkedScanOutcome (Slice Std.U8 × Std.Usize)),
      out = (fun s => .ok (found s)) ∧ scanBeforeParse sem i = ok header ∧
      ∀ s, ∃ (raw : Slice Std.U8) (size : Std.Usize) (a : ChunkedArrays) (hc : CanonicalHeader grid coords a (found s)),
        header s = .ok (raw, size) ∧ (found s).bytes.val = raw.val ∧
        chunkedScan (headerView grid coords a (found s) raw size.val hc) grid coords = none := by
  rw [runChunkedScan_stages] at h
  simp only [bind_tc_eq] at h
  obtain ⟨header, hh, hp⟩ := bind_ok_inv h
  cases hz : header 0 with
  | error e =>
    rw [hz] at hp
    have hf := stopRanks_only_errors header out hp
    choose errors he using hf
    exact Or.inl ⟨errors, funext he⟩
  | ok hdr =>
    rw [hz] at hp
    obtain ⟨parsed, hlocal, hout⟩ := bind_ok_inv hp
    have eq : agreedParse parsed = out := ok_inj hout
    rw [← eq]
    rcases agreedParse_shape parsed with ⟨es, he⟩ | ⟨found, he⟩
    · exact Or.inl ⟨es, he⟩
    · refine Or.inr ⟨found, header, he, hh, ?_⟩
      intro s
      have hs := congrFun he s
      have hps : parsed s = .ok (found s) := by
        unfold agreedParse at hs
        cases ht : parsed s with
        | error e => simp [ht] at hs
        | ok x =>
          rw [ht] at hs
          dsimp only at hs
          by_cases hv : Agreement.phase (fun t => (parsed t).isOk) = true
          · rw [ite_eq_left hv] at hs; exact hs
          · rw [ite_eq_right hv] at hs; cases hs
      have hl := rankResults_inv hlocal s
      rw [hps] at hl
      cases ht : header s with
      | error e => simp only [ht] at hl; cases ok_inj hl
      | ok pair =>
        obtain ⟨raw, size⟩ := pair
        simp only [ht] at hl
        obtain ⟨a, hc, hbytes, hv⟩ := localScanView inst source grid coords native ranks (rank s)
          hranks (hmy s) (i.allocCanonical s) raw size (found s) hl
        exact ⟨raw, size, a, hc, rfl, hbytes, hv⟩

private theorem readAction_scan_error {α : Type} (sem : MpiSemantics k) (i : ChunkedReadInputs k α)
    (prepared : Fin k → Except ChunkedReadError PreparedChunkedRead) (e : Fin k → ChunkedScanOutcome) :
    chunkedReadAction sem i prepared (fun s => .error (e s)) =
      ok (fun s => .error (.scanErr (e s))) := by
  unfold chunkedReadAction
  exact rankResults_ok _ _ (fun _ => rfl)

private theorem readAction_layout_error {α : Type} (sem : MpiSemantics k) (i : ChunkedReadInputs k α)
    (prepared : Fin k → PreparedChunkedRead) (found : Fin k → ProducedHeader)
    (h : ∃ s, (found s).bytes.val ≠ (prepared s).header.bytes.val) :
    chunkedReadAction sem i (fun s => .ok (prepared s)) (fun s => .ok (found s)) =
      ok (fun _ => .error .writerLayoutMismatch) := by
  unfold chunkedReadAction
  rw [rankResults_ok _ prepared (fun _ => rfl)]
  simp only [bind_tc_eq, bind_ok, stageMin_eq]
  have hne : Agreement.phase (fun s => decide ((found s).bytes.val = (prepared s).header.bytes.val)) = false := by
    obtain ⟨s, hs⟩ := h
    apply Bool.eq_false_iff.mpr
    intro h
    exact hs (of_decide_eq_true ((Agreement.phase_iff _).mp h s))
  simp [hne]


private def payloadAt {α : Type} (i : ChunkedReadInputs k α) (prepared : Fin k → PreparedChunkedRead)
    (s : Fin k) : Option (ℕ × List α) :=
  i.readPayload s (prepared s).header.rank.offset.val (prepared s).len.val

private def payloadCountOk {α : Type} (i : ChunkedReadInputs k α)
    (prepared : Fin k → PreparedChunkedRead) (s : Fin k) : Prop :=
  ∃ src, payloadAt i prepared s = some ((prepared s).len.val, src)

/-- The data is observed at the native offset and count, but published only after cleanup. -/
private noncomputable def expectedPayload {α : Type} (i : ChunkedReadInputs k α)
    (prepared : Fin k → PreparedChunkedRead) (r : Fin k) : Except ChunkedReadError (List α) := by
  classical
  exact if ∀ s, i.allocPayload s (prepared s).len.val = true then
    if ∀ s, payloadCountOk i prepared s then .ok ((payloadAt i prepared r).map Prod.snd |>.getD [])
    else .error .payloadReadPrecondition
  else .error (if i.allocPayload r (prepared r).len.val then .payloadAllocPrecondition
    else .payloadAllocFailed (prepared r).len.val)

private theorem readAction_payload {α : Type} (sem : MpiSemantics k) (i : ChunkedReadInputs k α)
    (prepared : Fin k → PreparedChunkedRead) (found : Fin k → ProducedHeader)
    (hsame : ∀ s, (found s).bytes.val = (prepared s).header.bytes.val) :
    chunkedReadAction sem i (fun s => .ok (prepared s)) (fun s => .ok (found s)) =
      ok (expectedPayload i prepared) := by
  classical
  have hall := (Agreement.phase_iff _).mpr (fun s => decide_eq_true (hsame s))
  unfold chunkedReadAction
  simp only [rankResults_ok _ prepared (fun _ => rfl), bind_tc_eq, bind_ok, stageMin_eq, hall,
    Bool.not_true, Bool.false_eq_true, ite_false]
  by_cases ha : ∀ s, i.allocPayload s (prepared s).len.val = true
  · have ha' := (Agreement.phase_iff _).mpr ha
    simp only [ha', Bool.not_true, Bool.false_eq_true, ite_false]
    let flags := fun s => match payloadAt i prepared s with
      | some (n, _) => decide (n = (prepared s).len.val)
      | none => false
    have hflag : ∀ s, flags s = true ↔ payloadCountOk i prepared s := by
      intro s
      unfold flags payloadCountOk
      cases h : payloadAt i prepared s with
      | none => simp
      | some p => cases p; simp
    change (if !Agreement.phase flags then _ else _) = _
    by_cases hp : ∀ s, payloadCountOk i prepared s
    · have hv := (Agreement.phase_iff flags).mpr fun s => (hflag s).mpr (hp s)
      simp only [hv, Bool.not_true, Bool.false_eq_true, ite_false]
      apply rankResults_ok
      intro s
      obtain ⟨x, hx⟩ := hp s
      change (match payloadAt i prepared s with | some (_, src) => ok (Except.ok src) | none => fail .panic) = _
      simp [expectedPayload, ha, hp, hx]
    · have hv : Agreement.phase flags = false := Bool.eq_false_iff.mpr fun h =>
        hp (fun s => (hflag s).mp ((Agreement.phase_iff flags).mp h s))
      simp only [hv, Bool.not_false, ite_true]
      congr 1; funext s; simp [expectedPayload, ha, hp]
  · have ha' : Agreement.phase (fun s => i.allocPayload s (prepared s).len.val) = false :=
      Bool.eq_false_iff.mpr fun h => ha ((Agreement.phase_iff _).mp h)
    simp only [ha', Bool.not_false, ite_true]
    congr 1; funext s; simp [expectedPayload, ha]

/-- Exact native override of the Algorithm result. Allocation and native count failures do not
invent a malformed header. Cleanup takes precedence over the action only on its failing rank. -/
private noncomputable def concludeRead {α : Type} (inject : Bool)
    (action : Fin k → Except ChunkedReadError (List α)) (before : Fin k → List α) (r : Fin k) :
    ChunkedReadOutcome × List α := by
  classical
  exact if inject ∧ r.val = 0 then (.err .postCleanupNative, before r)
    else match action r with
      | .error e => (.err e, before r)
      | .ok src => if inject ∨ ∃ s, (action s).isOk = false then (.err .postCleanupPrecondition, before r)
        else (.ok, src)

private theorem finishChunkedRead_agrees {α : Type} (sem : MpiSemantics k) (inject : Bool)
    (action : Fin k → Except ChunkedReadError (List α)) (before : Fin k → List α) (r : Fin k) :
    finishChunkedRead sem inject action before r = concludeRead inject action before r := by
  classical
  cases he : action r with
  | error e =>
    rw [finishChunkedRead_error _ _ _ _ _ _ he]
    cases inject <;> by_cases hr : r.val = 0 <;> simp [concludeRead, hr, he]
  | ok src =>
    have hex : (∃ s, (postCleanupLocal inject (fun t => prepError (action t)) s).isSome = true) ↔
        inject = true ∨ ∃ s, (action s).isOk = false := by
      constructor
      · rintro ⟨s, hs⟩
        cases hi : inject
        · right; refine ⟨s, ?_⟩; cases ha : action s <;> simp_all [postCleanupLocal, prepError, Except.isOk, Except.toBool]
        · exact Or.inl rfl
      · rintro (hi | ⟨s, hs⟩)
        · exact ⟨0, by simp [postCleanupLocal, hi]⟩
        · refine ⟨s, ?_⟩
          cases ha : action s <;> simp_all [postCleanupLocal, prepError, Except.isOk, Except.toBool]
          split <;> rfl
    unfold finishChunkedRead concludeRead
    dsimp only
    rw [allreduceMax_failbit, he]
    by_cases hf : inject = true ∨ ∃ s, (action s).isOk = false
    · rw [ite_eq_left (hex.mpr hf)]
      have hz : r.val = 0 ↔ r = 0 := ⟨fun h => Fin.ext h, fun h => by rw [h]; rfl⟩
      by_cases hr : inject = true ∧ r = 0 <;>
        simp [hz, hr, hf, postCleanupOutcome, postCleanupLocal, he, prepError, chunkedReadDst]
    · rw [ite_eq_right (fun h => hf (hex.mp h))]
      have hi : inject = false := Bool.eq_false_iff.mpr fun h => hf (Or.inl h)
      have hall : ∀ s, (action s).isOk = true := fun s => Bool.eq_true_of_not_eq_false
        (fun h => hf (Or.inr ⟨s, h⟩))
      simp [hi, hall, postCleanupOutcome, chunkedReadDst, Except.toOption]

/-- On a prepared read, the exact scan result is passed to the file action. The only
cleanup input is the action's result, including scan and writer-layout failures. -/
private theorem runChunkedRead_stages {R α : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize) (rank : Fin k → Std.Usize)
    (i : ChunkedReadInputs k α) (code : Std.U64) (width : Std.Usize) (layout : ChunkedArrays)
    (elems limit : Fin k → Std.Usize) (before : Fin k → List α) :
    runChunkedRead sem inst source grid ranks rank i code width layout elems limit before = (do
      let prepared ← rankResults k fun s => prepChunked inst source grid ranks (rank s)
        (i.allocReader s) code width layout (elems s) (limit s)
      match ← prepareChunkedRead sem prepared with
      | .PriorityLimit => ok fun s => (.err .prepSizeLimit, before s)
      | .Precondition => ok fun s => (.err ((prepError (prepared s)).getD .prepPrecondition), before s)
      | .Ok =>
        let found ← (do
          let header ← scanBeforeParse sem i.scan
          match header 0 with
          | .error _ => stopRanks header
          | .ok _ =>
            let parsed ← scanParse inst source grid ranks rank i.scan header
            ok (agreedParse parsed))
        let action ← chunkedReadAction sem i prepared found
        ok (finishChunkedRead sem i.injectCleanup action before)) := by
  unfold runChunkedRead
  rw [runChunkedScan_stages]

theorem chunkedScan_reaches_parse {R : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize)
    (rank : Fin k → Std.Usize) (i : ChunkedScanInputs k)
    (sizes : Fin k → Std.Usize) (pfx hdr : Slice Std.U8) (len : Std.Usize)
    (hsize : i.size = fun s => some (sizes s))
    (hap : i.allocPrefix = fun _ => true)
    (hpr : Agreement.phase (metadataReadFlags 96 i.readPrefix) = true)
    (hpfx : i.readPrefix 0 = some (96, pfx))
    (hvp : ∀ s, chunked_validate_prefix pfx (sizes s) = ok (.Ok len))
    (hah : (fun s => i.allocHeader s len.val) = fun _ => true)
    (hhr : Agreement.phase (metadataReadFlags len.val (fun s => i.readHeader s len.val)) = true)
    (hhdr : i.readHeader 0 len.val = some (len.val, hdr)) :
    runChunkedScan sem inst source grid ranks rank i = (do
      let parsed ← rankResults k fun s =>
        (parseChunked inst source grid ranks (rank s) (i.allocCanonical s) hdr (sizes s)).run
      ok (agreedParse parsed)) := by
  rw [runChunkedScan_stages]
  unfold scanBeforeParse
  simp only [hsize, Option.elim_some, voteScan_ok, bind_tc_eq, bind_ok, hap, scanMetadata_allocated,
    hpr, hpfx, ite_true, Option.elim_some]
  rw [rankResults_ok _ (fun _ => .ok len)]
  · simp only [bind_ok, voteScan_ok, hah, scanMetadata_allocated, hhr, hhdr, ite_true,
      Option.elim_some, Except.bind, Except.map, scanParse]
  · intro s
    change (Std.bind (ok (Except.ok pfx)) (ExceptT.bindCont fun b =>
      ExceptT.bind (ExceptT.mk (ok (Except.ok (sizes s)))) fun size =>
        kernelResult (chunked_validate_prefix b size))) = _
    simp only [bind_ok, ExceptT.bindCont, ExceptT.bind, ExceptT.mk, bind_tc_eq, kernelResult, hvp]

private theorem prepChunked_success {R : Type} (inst : ChunkedArrays → ChunkedRanks R) (source : ChunkedArrays → R)
    (grid : List ℕ) (ranks rank : Std.Usize) (reserve : ℕ → Bool)
    (code : Std.U64) (width : Std.Usize) (layout : ChunkedArrays) (elems limit : Std.Usize)
    (p : PreparedChunkedRead)
    (h : prepChunked inst source grid ranks rank reserve code width layout elems limit = ok (.ok p)) :
    checked_local_byte_count elems width limit = ok (.Ok p.len) ∧
    (buildChunked inst source grid ranks rank reserve code width layout).run = ok (.ok p.header) ∧
    p.len.val = p.header.rank.count.val * width.val ∧ elems = p.header.rank.count := by
  obtain ⟨v, hv, hspec⟩ := checked_local_byte_count_spec elems width limit
  unfold prepChunked at h
  rw [hv] at h
  simp only [bind_tc_eq, bind_ok] at h
  cases v with
  | Err _ => simp [viewHeaderPrepErr] at h
  | Ok len =>
    generalize hw : ScalarCodeKernel.scalar_width code = sw at h
    cases sw <;> simp [bind_ok] at h
    split at h
    · generalize (buildChunked inst source grid ranks rank reserve code width layout).run = b at h
      cases b <;> simp [bind_ok] at h
      rename_i b
      cases b with
      | error e => cases e <;> simp [viewHeaderPrepErr] at h
      | ok header =>
        by_cases he : elems = header.rank.count
        · simp [viewHeaderPrepErr, he] at h
          subst p
          refine ⟨hv, rfl, ?_, he⟩
          by_cases hlim : elems.val * width.val ≤ limit.val
          · rw [ite_eq_left hlim] at hspec
            exact (core.result.Result.Ok.inj hspec).trans (by rw [he])
          · rw [ite_eq_right hlim] at hspec
            cases hspec
        · simp [viewHeaderPrepErr, he] at h
    · cases Result.ok_injective h

private theorem prepareChunkedRead_ok {α : Type} (sem : MpiSemantics k) (prepared : Fin k → α) :
    prepareChunkedRead sem (fun s => .ok (prepared s)) = ok .Ok := by
  unfold prepareChunkedRead
  have hword : ∀ s : Fin k, preparation_state_word
      (preparationLocalOf (viewHeaderToLocalError (prepError (.ok (prepared s))))) = ok 0#i32 := by
    intro s
    rfl
  rw [rankResults_ok _ (fun _ => 0#i32) hword]
  simp only [bind_tc_eq, bind_ok]
  have hmax := sem.allreduceMax_lanes 1 (fun _ => [(0#i32).val]) (fun _ => rfl) 0
  rw [hmax]
  simp only [List.ofFn_succ, List.ofFn_zero, Fin.val_zero, List.getD_cons_zero]
  have h0 : (0#i32).val = 0 := rfl
  rw [h0, Finset.sup'_const]
  rfl

private theorem read_scan_failed {R α : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize) (rank : Fin k → Std.Usize)
    (i : ChunkedReadInputs k α) (code : Std.U64) (width : Std.Usize) (layout : ChunkedArrays)
    (elems limit : Fin k → Std.Usize) (before : Fin k → List α)
    (prepared : Fin k → PreparedChunkedRead)
    (hp : ∀ s, prepChunked inst source grid ranks (rank s) (i.allocReader s) code width layout
      (elems s) (limit s) = ok (.ok (prepared s)))
    (err : Fin k → ChunkedScanOutcome)
    (hs : runChunkedScan sem inst source grid ranks rank i.scan = ok (fun s => .error (err s))) :
    runChunkedRead sem inst source grid ranks rank i code width layout elems limit before =
      ok (fun s => (.err (if i.injectCleanup && s.val == 0 then .postCleanupNative else .scanErr (err s)), before s)) := by
  have hsteps := runChunkedScan_stages sem inst source grid ranks rank i.scan
  simp only [bind_tc_eq] at hsteps
  simp only [runChunkedRead_stages, rankResults_ok _ _ hp, bind_tc_eq, bind_ok, prepareChunkedRead_ok]
  rw [← hsteps, hs, bind_ok, readAction_scan_error, bind_ok]
  congr 1
  funext s
  exact finishChunkedRead_error _ _ _ _ _ _ rfl

private theorem read_layout_failed {R α : Type} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize) (rank : Fin k → Std.Usize)
    (i : ChunkedReadInputs k α) (code : Std.U64) (width : Std.Usize) (layout : ChunkedArrays)
    (elems limit : Fin k → Std.Usize) (before : Fin k → List α)
    (prepared : Fin k → PreparedChunkedRead)
    (hp : ∀ s, prepChunked inst source grid ranks (rank s) (i.allocReader s) code width layout
      (elems s) (limit s) = ok (.ok (prepared s)))
    (found : Fin k → ProducedHeader)
    (hs : runChunkedScan sem inst source grid ranks rank i.scan = ok (fun s => .ok (found s)))
    (hne : ∃ s, (found s).bytes.val ≠ (prepared s).header.bytes.val) :
    runChunkedRead sem inst source grid ranks rank i code width layout elems limit before =
      ok (fun s => (.err (if i.injectCleanup && s.val == 0 then .postCleanupNative else .writerLayoutMismatch), before s)) := by
  have hsteps := runChunkedScan_stages sem inst source grid ranks rank i.scan
  simp only [bind_tc_eq] at hsteps
  simp only [runChunkedRead_stages, rankResults_ok _ _ hp, bind_tc_eq, bind_ok, prepareChunkedRead_ok]
  rw [← hsteps, hs, bind_ok, readAction_layout_error _ _ _ _ hne, bind_ok]
  congr 1
  funext s
  exact finishChunkedRead_error _ _ _ _ _ _ rfl

def ProducedHeader.scalarWords (h : ProducedHeader) : ℕ × ℕ :=
  (wordAt h.bytes.val 32, wordAt h.bytes.val 40)

private lemma scalarWords_ne_bytes {found expected : ProducedHeader}
    (h : found.scalarWords ≠ expected.scalarWords) : found.bytes.val ≠ expected.bytes.val := by
  intro he
  exact h (by unfold ProducedHeader.scalarWords; rw [he])

/-- With a successful scan and prepared reader, different scalar words in the actual headers
fail writer-layout agreement. The typed Algorithm likewise returns a precondition and keeps
`before`, even if the layouts match. -/
theorem chunkedRead_rejects_scalar {R α : Type} {N M : ℕ}
    (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : List ℕ) (ranks : Std.Usize) (rank : Fin k → Std.Usize)
    (i : ChunkedReadInputs k α) (code : Std.U64) (width : Std.Usize) (layout : ChunkedArrays)
    (elems limit : Fin k → Std.Usize) (before src : Fin k → List α)
    (prepared : Fin k → PreparedChunkedRead)
    (hp : ∀ s, prepChunked inst source grid ranks (rank s) (i.allocReader s) code width layout
      (elems s) (limit s) = ok (.ok (prepared s)))
    (found : Fin k → ProducedHeader)
    (hs : runChunkedScan sem inst source grid ranks rank i.scan = ok (fun s => .ok (found s)))
    (r : Fin k) (hne : (found r).scalarWords ≠ (prepared r).header.scalarWords)
    (f : ChunkedFileView N M k) (reader : ChunkedLayout N M k)
    (hscan : chunkedScan f reader.grid reader.rankCoord = none) (hinject : i.injectCleanup = false) :
    ∃ returned, runChunkedRead sem inst source grid ranks rank i code width layout elems limit before = ok returned ∧
      returned r = (.err .writerLayoutMismatch, before r) ∧
      let model := chunkedRead f reader (found r).scalarWords (prepared r).header.scalarWords before src
      ((returned r).1.toModelFailure, (returned r).2) = (model.1, model.2 r) := by
  refine ⟨_, read_layout_failed sem inst source grid ranks rank i code width layout elems limit before
    prepared hp found hs ⟨r, scalarWords_ne_bytes hne⟩, ?_, ?_⟩
  · simp [hinject]
  · simp [hinject, chunkedRead, hscan, hne, ChunkedReadOutcome.toModelFailure, ChunkedReadError.toModelFailure]


private theorem prepChunked_projection {R : Type} (inst : ChunkedArrays → ChunkedRanks R) (source : ChunkedArrays → R)
    (grid : List ℕ) (ranks rank : Std.Usize) (reserve : ℕ → Bool) (code : Std.U64) (width : Std.Usize)
    (layout : ChunkedArrays) (elems limit : Std.Usize) {e : ChunkedReadError}
    (h : prepChunked inst source grid ranks rank reserve code width layout elems limit = ok (.error e)) :
    e.toModelFailure = some .collectivePrecondition := by
  unfold prepChunked at h
  simp only [bind_tc_eq] at h
  obtain ⟨count, _, h⟩ := bind_ok_inv h
  cases count with
  | Err _ => cases ok_inj h; rfl
  | Ok len =>
    obtain ⟨sw, _, h⟩ := bind_ok_inv h
    by_cases hn : sw ≠ some width
    · rw [ite_eq_left hn] at h; cases ok_inj h; rfl
    · rw [ite_eq_right hn] at h
      obtain ⟨built, _, h⟩ := bind_ok_inv h
      cases built with
      | error err => cases err <;> cases ok_inj h <;> rfl
      | ok header =>
        by_cases he : elems = header.rank.count
        · simp [viewHeaderPrepErr, he] at h
        · have eq : e = .prepInvalid := by simpa [viewHeaderPrepErr, he] using (ok_inj h).symm
          rw [eq]; rfl

/-- The scan used by `read_inner`, with the actual native inputs and the returned headers.
The local-kernel theorem supplies the framing and conversion decisions. The executable outcome
uses the same parse results for the final MIN on every parse exit. -/
theorem chunkedScan_final {R : Type} {M : ℕ} (sem : MpiSemantics k) (inst : ChunkedArrays → ChunkedRanks R)
    (source : ChunkedArrays → R) (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ)
    (native : ChunkedRankSourceSpec inst grid coords) (ranks : Std.Usize) (hranks : ranks.val = k)
    (rank : Fin k → Std.Usize) (hmy : ∀ s, (rank s).val < k) (i : ChunkedScanInputs k) :
    (type_of% (runChunkedScan_stages sem inst source (List.ofFn grid) ranks rank i)) ∧
    (∀ header, scanBeforeParse sem i = ok header → (header 0).isOk = true →
      ∀ localRes, scanParse inst source (List.ofFn grid) ranks rank i header = ok localRes →
        runChunkedScan sem inst source (List.ofFn grid) ranks rank i = ok (agreedParse localRes) ∧
        ∀ r, ParseAgreement sem (fun s => match localRes s with | .ok h => h.scanOutcome | .error e => e) r) ∧
    (∀ out, runChunkedScan sem inst source (List.ofFn grid) ranks rank i = ok out →
      (∃ errors : Fin k → ChunkedScanOutcome, out = fun s => .error (errors s)) ∨
      ∃ (found : Fin k → ProducedHeader) (header : Fin k → Except ChunkedScanOutcome (Slice Std.U8 × Std.Usize)),
        out = (fun s => .ok (found s)) ∧ scanBeforeParse sem i = ok header ∧
        ∀ s, ∃ (raw : Slice Std.U8) (size : Std.Usize) (a : ChunkedArrays)
          (hc : CanonicalHeader grid coords a (found s)),
          header s = .ok (raw, size) ∧ (found s).bytes.val = raw.val ∧
          chunkedScan (headerView grid coords a (found s) raw size.val hc) grid coords = none) ∧
    (∀ r, type_of% (chunkedScan_kernel_stages sem ranks hranks grid coords i.size r)) := by
  refine ⟨runChunkedScan_stages .., ?_, scanReturned sem inst source grid coords native ranks hranks rank hmy i,
    fun r => chunkedScan_kernel_stages sem ranks hranks grid coords i.size r⟩
  intro header hh hroot localRes hl
  refine ⟨?_, fun r => parseAgreement sem _ r⟩
  rw [runChunkedScan_stages, hh, bind_tc_ok]
  cases he : header 0 with
  | error e => rw [he] at hroot; cases hroot
  | ok b => rw [hl, bind_tc_ok]

private theorem prepareChunkedRead_all {X : Type} (sem : MpiSemantics k)
    (localRes : Fin k → Except ChunkedReadError X) (h : prepareChunkedRead sem localRes = ok .Ok) :
    ∃ prepared : Fin k → X, localRes = fun s => .ok (prepared s) := by
  let errors := fun s => viewHeaderToLocalError (prepError (localRes s))
  choose words hw hv using fun s => preparation_state_word_spec (errors s)
  unfold prepareChunkedRead at h
  rw [rankResults_ok _ words hw] at h
  simp only [bind_tc_eq, bind_ok] at h
  let red := sem.allreduceMax (fun s => [(words s).val]) 0
  change preparation_outcome (if red = [0] then 0#i32 else if red = [2] then 2#i32 else 1#i32) = ok .Ok at h
  have hz : red = [0] := by
    by_contra hn
    rw [ite_eq_right hn] at h
    by_cases he : red = [2]
    · rw [ite_eq_left he] at h; cases ok_inj h
    · rw [ite_eq_right he] at h; cases ok_inj h
  have hc : ∀ s, ∃ x, localRes s = .ok x := by
    intro s
    have hle : (words s).val ≤ 0 := by
      have hmax := sem.allreduceMax_lanes 1 (fun s => [(words s).val]) (fun _ => rfl) 0
      change red = _ at hmax
      rw [hz] at hmax
      simp only [List.ofFn_succ, List.ofFn_zero, Fin.val_zero, List.getD_cons_zero, List.cons.injEq, and_true] at hmax
      rw [hmax]; exact Finset.le_sup' (fun r => (words r).val) (Finset.mem_univ s)
    cases he : localRes s with
    | ok x => exact ⟨x, rfl⟩
    | error e =>
      have hs := hv s
      cases e <;> simp [errors, he, prepError, preparationStateNat, viewHeaderToLocalError] at hs <;> omega
  choose prepared hp using hc
  exact ⟨prepared, funext hp⟩

private def preconditionDst (before : Fin k → List α) (r : Fin k) : Option Failure × List α :=
  (some .collectivePrecondition, before r)

private def projectRead (ret : ChunkedReadOutcome × List α) : Option Failure × List α :=
  (ret.1.toModelFailure, ret.2)

omit [NeZero k] in
private theorem modelRead_after_scan {M NW NR : ℕ} (f : ChunkedFileView NW M k)
    (reader : ChunkedLayout NR M k) (stored requested : ℕ × ℕ) (before src : Fin k → List α)
    (hs : chunkedScan f reader.grid reader.rankCoord = none) :
    chunkedRead f reader stored requested before src =
      if stored = requested ∧ NW :: chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 =
          NR :: chunkedLayoutWords reader 1 then (none, src) else (some .collectivePrecondition, before) := by
  unfold chunkedRead
  rw [hs]
  dsimp only
  split_ifs <;> simp_all

omit [NeZero k] in
private theorem scanRead_modelEq {M : ℕ} {grid : Fin M → ℕ} {coords : Fin k → Fin M → ℕ}
    {a b : ChunkedArrays} {h p : ProducedHeader} (hc : CanonicalHeader grid coords a h)
    (pc : CanonicalHeader grid coords b p) (raw : Slice Std.U8) (size : Std.Usize)
    (hbytes : h.bytes.val = raw.val) (hscan : chunkedScan (headerView grid coords a h raw size.val hc) grid coords = none)
    (before src : Fin k → List α) :
    let f := headerView grid coords a h raw size.val hc
    let reader := withRankCoord (headerLayout grid b p.bytes pc.1 pc.2.1) coords
    chunkedRead f reader (wordAt raw.val 32, wordAt raw.val 40) p.scalarWords before src =
      if h.bytes.val = p.bytes.val then (none, src) else (some .collectivePrecondition, before) := by
  have hg : (headerLayout grid b p.bytes pc.1 pc.2.1).grid = grid := List.ofFn_inj.mp
    ((headerLayout_fields grid b p.bytes pc.1 pc.2.1).2.2.1.trans pc.1.symm)
  dsimp only
  rw [modelRead_after_scan _ _ _ _ _ _ (by simpa only [withRankCoord, hg] using hscan)]
  have he := canonicalCompare hc pc
  have lay_eq : headerLayout grid a raw hc.1 hc.2.1 = headerLayout grid a h.bytes hc.1 hc.2.1 := by
    unfold headerLayout; rw [← hbytes]
  simp only [headerView, ProducedHeader.scalarWords, lay_eq, withRankCoord] at he ⊢
  rw [← hbytes]
  exact if_congr he.symm rfl rfl

open scoped Classical in
private theorem expectedRead_project {α : Type} (i : ChunkedReadInputs k α)
    (prepared : Fin k → PreparedChunkedRead) (found : Fin k → ProducedHeader)
    (before : Fin k → List α) (r : Fin k) :
    let action := if ∀ s, (found s).bytes.val = (prepared s).header.bytes.val then expectedPayload i prepared
      else fun _ => Except.error .writerLayoutMismatch
    projectRead (concludeRead i.injectCleanup action before r) =
      if i.injectCleanup = false ∧ (∀ s, (found s).bytes.val = (prepared s).header.bytes.val) ∧
          (∀ s, i.allocPayload s (prepared s).len.val = true) ∧ (∀ s, payloadCountOk i prepared s) then
        (none, (payloadAt i prepared r).map Prod.snd |>.getD [])
      else preconditionDst before r := by
  classical
  dsimp only
  by_cases he : ∀ s, (found s).bytes.val = (prepared s).header.bytes.val
  · simp only [he]
    by_cases ha : ∀ s, i.allocPayload s (prepared s).len.val = true
    · by_cases hp : ∀ s, payloadCountOk i prepared s <;>
        cases i.injectCleanup <;> by_cases hr : r.val = 0 <;>
        simp [ha, hp, hr, concludeRead, expectedPayload, projectRead, preconditionDst,
          ChunkedReadOutcome.toModelFailure, ChunkedReadError.toModelFailure, Except.isOk, Except.toBool]
    · cases i.injectCleanup <;> by_cases hr : r.val = 0 <;>
        cases halloc : i.allocPayload r (prepared r).len.val <;>
        simp [ha, hr, halloc, concludeRead, expectedPayload, projectRead, preconditionDst,
          ChunkedReadOutcome.toModelFailure, ChunkedReadError.toModelFailure]
  · simp only [he, ite_false, false_and, and_false]
    cases i.injectCleanup <;> by_cases hr : r.val = 0 <;>
      simp [hr, concludeRead, projectRead, preconditionDst,
        ChunkedReadOutcome.toModelFailure, ChunkedReadError.toModelFailure]

set_option maxHeartbeats 1200000 in
open scoped Classical in
/-- Refines the returned read, not just the layout vote. The model reads only a view derived
from the scan bytes and the layout built by preparation. MPI and allocation errors have no
`chunkedRead` payload result: they return the indicated failure with the original destination. -/
theorem chunkedRead_final {R α : Type} {M : ℕ} (sem : MpiSemantics k)
    (inst : ChunkedArrays → ChunkedRanks R) (source : ChunkedArrays → R)
    (grid : Fin M → ℕ) (coords : Fin k → Fin M → ℕ) (native : ChunkedRankSourceSpec inst grid coords)
    (ranks : Std.Usize) (hranks : ranks.val = k) (rank : Fin k → Std.Usize) (hmy : ∀ s, (rank s).val < k)
    (i : ChunkedReadInputs k α) (code : Std.U64) (width : Std.Usize) (hwidth : 0 < width.val)
    (layout : ChunkedArrays) (elems limit : Fin k → Std.Usize) (before : Fin k → List α)
    (returned : Fin k → ChunkedReadOutcome × List α)
    (hrun : runChunkedRead sem inst source (List.ofFn grid) ranks rank i code width layout elems limit before = ok returned) :
    (∀ r, ReadErrorPreservesDestination (resultOf (projectRead (returned r)).1) (before r) (returned r).2) ∧
    (∀ s, type_of% (checked_local_byte_count_spec (elems s) width (limit s))) ∧
    (type_of% (chunkedScan_final sem inst source grid coords native ranks hranks rank hmy i.scan)) ∧
    ∃ (localPrep : Fin k → Except ChunkedReadError PreparedChunkedRead) (gate : PreparationOutcome),
      (∀ s, prepChunked inst source (List.ofFn grid) ranks (rank s) (i.allocReader s) code width layout
        (elems s) (limit s) = ok (localPrep s)) ∧ prepareChunkedRead sem localPrep = ok gate ∧
      prepareChunkedRead sem localPrep = (do
        let words ← rankResults k fun s =>
          preparation_state_word (preparationLocalOf (viewHeaderToLocalError (prepError (localPrep s))))
        let reduced := sem.allreduceMax (fun s => [(words s).val]) 0
        preparation_outcome (if reduced = [0] then 0#i32 else if reduced = [2] then 2#i32 else 1#i32)) ∧
      match gate with
      | .PriorityLimit | .Precondition => ∀ r,
        returned r = (agreeViewHeaderOutcome (fun s => prepError (localPrep s)) gate r, before r) ∧
        projectRead (returned r) = preconditionDst before r
      | .Ok => ∃ (prepared : Fin k → PreparedChunkedRead) (scan : Fin k → Except ChunkedScanOutcome ProducedHeader),
        localPrep = (fun s => .ok (prepared s)) ∧ runChunkedScan sem inst source (List.ofFn grid) ranks rank i.scan = ok scan ∧
        (∀ s, (prepared s).len.val = (prepared s).header.rank.count.val * width.val) ∧
        ((∃ errors : Fin k → ChunkedScanOutcome, scan = (fun s => .error (errors s)) ∧ ∀ r,
          returned r = (.err (if i.injectCleanup && r.val == 0 then .postCleanupNative else .scanErr (errors r)), before r) ∧
          projectRead (returned r) = (if i.injectCleanup && r.val == 0 then preconditionDst before r
            else ((errors r).toModelFailure, before r))) ∨
        ∃ (found : Fin k → ProducedHeader) (header : Fin k → Except ChunkedScanOutcome (Slice Std.U8 × Std.Usize)),
          scan = (fun s => .ok (found s)) ∧ scanBeforeParse sem i.scan = ok header ∧
          ∃ (pc : ∀ s, CanonicalHeader grid coords layout (prepared s).header),
          ∃ raw : Fin k → Slice Std.U8, ∃ size : Fin k → Std.Usize, ∃ arrays : Fin k → ChunkedArrays,
          ∃ (hc : ∀ s, CanonicalHeader grid coords (arrays s) (found s)),
            (∀ s, header s = .ok (raw s, size s) ∧ (found s).bytes.val = (raw s).val) ∧
            let model := fun s (src : Fin k → List α) =>
              chunkedRead (headerView grid coords (arrays s) (found s) (raw s) (size s).val (hc s))
                (withRankCoord (headerLayout grid layout (prepared s).header.bytes (pc s).1 (pc s).2.1) coords)
                (wordAt (raw s).val 32, wordAt (raw s).val 40) (prepared s).header.scalarWords before src
            let layoutOk := ∀ s, (model s before).1 = none
            let action := if layoutOk then expectedPayload i prepared else fun _ => Except.error .writerLayoutMismatch
            (∀ s src, model s src = if (found s).bytes.val = (prepared s).header.bytes.val then (none, src)
              else (some .collectivePrecondition, before)) ∧
            ∀ r, returned r = concludeRead i.injectCleanup action before r ∧
              projectRead (returned r) =
                if i.injectCleanup = false ∧ layoutOk ∧ (∀ s, i.allocPayload s (prepared s).len.val = true) ∧
                    (∀ s, payloadCountOk i prepared s) then
                  let src := fun s => (payloadAt i prepared s).map Prod.snd |>.getD []
                  ((model r src).1, (model r src).2 r)
                else preconditionDst before r) := by
  classical
  simp only [runChunkedRead, bind_tc_eq] at hrun
  obtain ⟨localPrep, hprep, hrun⟩ := bind_ok_inv hrun
  obtain ⟨gate, hgate, hrun⟩ := bind_ok_inv hrun
  have hl := rankResults_inv hprep
  refine ⟨?_, fun s => checked_local_byte_count_spec ..,
    chunkedScan_final sem inst source grid coords native ranks hranks rank hmy i.scan, ?_⟩
  · cases gate with
    | PriorityLimit | Precondition =>
      rw [← ok_inj hrun]
      intro r err he
      rfl
    | Ok =>
      obtain ⟨_, _, hrun⟩ := bind_ok_inv hrun
      obtain ⟨act, _, hrun⟩ := bind_ok_inv hrun
      rw [← ok_inj hrun]
      intro r err he
      cases ho : (finishChunkedRead sem i.injectCleanup act before r).1 with
      | ok => simp [projectRead, ho, ChunkedReadOutcome.toModelFailure, resultOf] at he
      | err e => exact finishChunkedRead_keeps _ _ _ _ _ _ ho
  cases gate with
  | PriorityLimit =>
    have eq := (ok_inj hrun).symm
    subst returned
    exact ⟨localPrep, .PriorityLimit, hl, hgate, rfl, fun _ => ⟨rfl, rfl⟩⟩
  | Precondition =>
    have eq := (ok_inj hrun).symm
    subst returned
    refine ⟨localPrep, .Precondition, hl, hgate, rfl, fun r => ⟨rfl, ?_⟩⟩
    cases hlocal : localPrep r with
    | ok x => simp only [hlocal]; rfl
    | error e =>
      simp only [hlocal]
      change (e.toModelFailure, before r) = _
      have he := hl r
      rw [hlocal] at he
      rw [prepChunked_projection _ _ _ _ _ _ _ _ _ _ _ he]
      rfl
  | Ok =>
    obtain ⟨prepared, eprep⟩ := prepareChunkedRead_all sem localPrep hgate
    subst localPrep
    obtain ⟨scan, hscan, hrun⟩ := bind_ok_inv hrun
    obtain ⟨act, hact, hrun⟩ := bind_ok_inv hrun
    have eret := (ok_inj hrun).symm
    subst returned
    refine ⟨(fun s => .ok (prepared s)), .Ok, hl, hgate, rfl, prepared, scan, rfl, hscan, ?_, ?_⟩
    · intro s; exact (prepChunked_success _ _ _ _ _ _ _ _ _ _ _ _ (hl s)).2.2.1
    · rcases (chunkedScan_final sem inst source grid coords native ranks hranks rank hmy i.scan).2.2.1 scan hscan with
        ⟨errors, es⟩ | ⟨found, header, es, hhead, hview⟩
      · subst scan
        rw [readAction_scan_error] at hact
        have eq := ok_inj hact
        subst act
        refine Or.inl ⟨errors, rfl, fun r => ?_⟩
        rw [finishChunkedRead_error _ _ _ _ _ _ rfl]
        exact ⟨rfl, by cases i.injectCleanup <;> by_cases hr : r.val = 0 <;>
          simp [hr, projectRead, preconditionDst, ChunkedReadOutcome.toModelFailure, ChunkedReadError.toModelFailure]⟩
      · subst scan
        have pc (s : Fin k) : CanonicalHeader grid coords layout (prepared s).header :=
          (buildChunked_canonical inst source grid coords native ranks (rank s) hranks (hmy s)
            (i.allocReader s) code width hwidth layout (prepared s).header
            (prepChunked_success _ _ _ _ _ _ _ _ _ _ _ _ (hl s)).2.1).2.2
        choose raw size a hc hheadAt hbytes hmodelScan using hview
        refine Or.inr ⟨found, header, rfl, hhead, pc, raw, size, a, hc, fun s => ⟨hheadAt s, hbytes s⟩, ?_⟩
        intro model layoutOk action
        have hm s src := scanRead_modelEq (hc s) (pc s) (raw s) (size s) (hbytes s) (hmodelScan s) before src
        refine ⟨hm, fun r => ?_⟩
        have hlayout : layoutOk ↔ ∀ s, (found s).bytes.val = (prepared s).header.bytes.val := by
          change (∀ s, (model s before).1 = none) ↔ _
          exact forall_congr' fun s => by
            change (chunkedRead _ _ _ _ before before).1 = none ↔ _
            rw [hm s before]
            by_cases hsame : (found s).bytes.val = (prepared s).header.bytes.val
            · simp [hsame]
            · simp [hsame]
        have hhact : act = action := by
          unfold action
          rw [if_congr hlayout rfl rfl]
          by_cases hsame : ∀ s, (found s).bytes.val = (prepared s).header.bytes.val
          · rw [readAction_payload _ _ _ _ hsame] at hact
            exact (ite_eq_left hsame).symm ▸ (ok_inj hact).symm
          · push Not at hsame
            rw [readAction_layout_error _ _ _ _ hsame] at hact
            rw [ite_eq_right (by simpa using hsame)]
            exact (ok_inj hact).symm
        rw [hhact, finishChunkedRead_agrees]
        refine ⟨rfl, ?_⟩
        have hproj := expectedRead_project i prepared found before r
        unfold action
        rw [if_congr hlayout rfl rfl, hproj]
        simp only [hlayout]
        split_ifs with h
        · rw [show model r (fun s => ((payloadAt i prepared s).map Prod.snd).getD []) = _ from
              hm r _]
          rw [ite_eq_left (h.2.1 r)]
        · rfl

end PencilSpec.Impl.Io.ChunkedProtocolRefinement
