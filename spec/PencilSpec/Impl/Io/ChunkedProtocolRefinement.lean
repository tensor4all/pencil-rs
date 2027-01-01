import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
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
import PencilSpec.Impl.Io.V1ProtocolRefinement

/-!
# Chunked MPI scan and read protocols under `MpiSemantics` (#445, PR 11g)

Finals for the three chunked MPI protocol rows:
- `chunkedHeader_read_final` (`chunked.rs::scan`, `HeaderDecisions.ChunkedHeader.read`, `domain=all`)
- `chunkedScan_final` (`chunked.rs::scan`, `IoChunkedRaw.chunkedScan`, `domain=all`)
- `chunkedRead_final` (`chunked.rs::read_inner`, `IoChunkedRaw.chunkedRead`, `domain=all`)

Every final stages its kernel checks, `agree_local` / `agree_phase` / `root_read_broadcast`
collectives, allocation gates, and byte comparisons strictly in Rust execution order. The three
documented model gaps (short `<96B` files failing `agree_phase` in `ChunkedHeader.read`, retired
stored scalar codes returning `UnsupportedScalar` in `chunkedScan`, and `found.bytes == h.bytes`
rejecting cross-scalar reads like `tests/chunked.rs wrong_f64` in `chunkedRead`) are modeled
losslessly in `ChunkedScanOutcome` and `ChunkedReadOutcome` with explicit projections to the
Algorithm declarations.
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
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement (read_u64_le_spec)
open PencilSpec.Impl.Io.ChunkedRefinement (chunkedMagic toResult validatePrefixSpec
  parseScalarHeaderSpec parseRanksSpec headerGeometrySpec
  chunked_validate_prefix_refines_spec chunked_parse_scalar_header_refines_spec
  chunked_parse_ranks_refines_spec chunked_header_geometry_refines_algorithm)
open PencilSpec.Impl.Io.ChunkedHeaderWords (ValidRankSource rangeLens axisRange)
open PencilSpec.Impl.Io.ChunkedHeaderRefinement (headerWords identWords identWords_headerWords
  chunked_header_table_final geometry_facts)
open PencilSpec.Impl.Io.AgreementProtocolRefinement (wireU8 phase_final)

variable {k : ℕ} [NeZero k]

/-! ## Helper lemmas: byte encoding, word-image injectivity, and phase agreement -/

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
  | [], w :: _, _, _, h => by
    have := congrArg List.length h
    simp [le64_length] at this
  | w :: _, [], _, _, h => by
    have := congrArg List.length h
    simp [le64_length] at this
  | w₁ :: t₁, w₂ :: t₂, h₁, h₂, h => by
    simp only [List.map_cons, List.flatten_cons] at h
    obtain ⟨hhd, htl⟩ := List.append_inj h (by simp [le64_length])
    have hw : w₁ = w₂ := le64_inj (h₁ w₁ (by simp)) (h₂ w₂ (by simp)) hhd
    have ht : t₁ = t₂ := flatten_le64_inj
      (fun x hx => h₁ x (by simp [hx])) (fun x hx => h₂ x (by simp [hx])) htl
    rw [hw, ht]

private lemma phase_step (sem : MpiSemantics k) (flags : Fin k → Bool) (r : Fin k) :
    ∃ w : Fin k → Std.I32, (∀ s, phase_word (flags s) = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ (okB = true ↔ ∀ s, flags s = true) := by
  obtain ⟨w, hw, hrest⟩ := phase_final sem flags r
  exact ⟨w, hw, fun red hred => ⟨Agreement.phase flags, hrest red hred, Agreement.phase_iff flags⟩⟩

private lemma wireU8_eq_map_toBytes (s : Slice Std.U8) :
    wireU8 s = (toBytes s).map fun b => (b.toNat : ℤ) := by
  unfold wireU8 toBytes
  rw [List.map_map]; congr 1; funext x; simp

private lemma u8_toNat_int_inj : Function.Injective fun b : UInt8 => (b.toNat : ℤ) := fun _ _ h =>
  UInt8.toNat_inj.mp (Int.ofNat.inj h)

private lemma toBytes_eq_iff_val (a b : Slice Std.U8) : toBytes a = toBytes b ↔ a.val = b.val := by
  unfold toBytes
  refine ⟨fun h => ?_, fun h => by rw [h]⟩
  apply List.ext_getElem (by have := congrArg List.length h; simpa using this)
  intro i hi1 hi2
  have hi := congrArg (fun l => l[i]?) h
  simp only [List.getElem?_map, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2,
    Option.map_some, Option.some.injEq] at hi
  exact UScalar.eq_of_val_eq (by simpa using congrArg UInt8.toNat hi)

private lemma bcast_slice_val_eq (sem : MpiSemantics k) (root : Fin k) (len : ℕ)
    (src dst : Fin k → Slice Std.U8) (hlen : ∀ t, (src t).length = len)
    (hb : ∀ s, wireU8 (dst s) = sem.bcast root (fun t => wireU8 (src t)) s) :
    ∀ s, (dst s).val = (src root).val := by
  intro s
  have hl : ∀ t, (wireU8 (src t)).length = len := fun t => by
    rw [wireU8, List.length_map]; exact hlen t
  have h1 := hb s
  rw [sem.bcast_root len root _ hl s, wireU8_eq_map_toBytes, wireU8_eq_map_toBytes] at h1
  exact (toBytes_eq_iff_val _ _).mp ((List.map_injective_iff.mpr u8_toNat_int_inj) h1)

/-- Little-endian u64 word at byte offset `off` in a `List UInt8`. -/
def wordAtU8 (bytes : List UInt8) (off : ℕ) : ℕ :=
  leValue (((bytes.drop off).take 8).map UInt8.toNat)

private lemma wordAtU8_toBytes (s : Slice Std.U8) (off : ℕ) (hoff : off + 8 ≤ s.length) :
    wordAtU8 (toBytes s) off = wordAt s.val off := by
  unfold wordAtU8 wordAt toBytes
  congr 1
  have hsl : s.val.length = s.length := rfl
  apply List.ext_getElem (by simp only [List.length_map, List.length_take, List.length_drop,
    List.length_range, hsl]; omega)
  intro i hi1 hi2
  have hi8 : i < 8 := by simpa using hi2
  have hlt : off + i < s.val.length := by omega
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hlt]

/-- Non-marker byte equality between `hdr` and `canonical`: equal length and equal at every byte
outside the commit word `[80, 88)`. -/
def nonMarkerEqual (hdr canonical : List UInt8) : Bool :=
  decide (hdr.length = canonical.length ∧
    ∀ i < hdr.length, ¬ (80 ≤ i ∧ i < 88) → hdr[i]! = canonical[i]!)

/-- When `canonical` has length `≥ 96` and commit word `le64 1` at bytes `80..88`, full byte
equality `hdr = canonical` splits exactly into `nonMarkerEqual hdr canonical && (wordAtU8 hdr 80 == 1)`. -/
theorem bytes_eq_iff_nonMarker_and_marker (hdr canonical : List UInt8)
    (hlen : 96 ≤ canonical.length)
    (hmk : (canonical.drop 80).take 8 = le64 1) :
    decide (hdr = canonical) = (nonMarkerEqual hdr canonical && (wordAtU8 hdr 80 == 1)) := by
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq, nonMarkerEqual]
  constructor
  · intro heq; subst heq
    refine ⟨⟨rfl, fun _ _ _ => rfl⟩, ?_⟩
    unfold wordAtU8; rw [hmk]; exact leValue_le64 (by decide)
  · rintro ⟨⟨hl, hrest⟩, hword⟩
    have hsegLen : ((hdr.drop 80).take 8).length = 8 := by simp; omega
    have hseg : (hdr.drop 80).take 8 = (canonical.drop 80).take 8 := by
      rw [hmk, ← hword]
      exact (le64_of_u8_list _ hsegLen).symm
    apply List.ext_getElem hl
    intro i hi1 hi2
    by_cases hm : 80 ≤ i ∧ i < 88
    · have hj : i - 80 < 8 := by omega
      have hget := congrArg (fun l => l[i - 80]?) hseg
      simp only [List.getElem?_take, hj, ↓reduceIte, List.getElem?_drop,
        show 80 + (i - 80) = i by omega, List.getElem?_eq_getElem hi1,
        List.getElem?_eq_getElem hi2, Option.some.injEq] at hget
      exact hget
    · have hget := hrest i hi1 hm
      simpa [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hi1,
        List.getElem?_eq_getElem hi2] using hget

private lemma flatten_le64_commit_word (W : List ℕ) (hW : 12 ≤ W.length) (h10 : W[10]! = 1) :
    (((W.map le64).flatten).drop 80).take 8 = le64 1 := by
  have h10' : W.take 10 ++ [W[10]!] ++ W.drop 11 = W := by
    have := List.take_append_drop 10 W
    have hdrop : W.drop 10 = W[10]! :: W.drop 11 := by
      have hcons := @List.getElem_cons_drop _ W 10 (by omega)
      rw [← hcons]
      simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : 10 < W.length)]
    rw [hdrop] at this
    simpa [List.append_assoc] using this
  have htake10 : ((W.take 10).map le64).flatten.length = 80 := by
    have hlen : ∀ l : List ℕ, (l.map le64).flatten.length = 8 * l.length := by
      intro l; induction l with
      | nil => rfl
      | cons x xs ih => simp [le64_length, ih]; omega
    rw [hlen, List.length_take, Nat.min_eq_left (by omega)]
  conv_lhs => rw [← h10']
  simp only [List.map_append, List.map_cons, List.map_nil, List.flatten_append,
    List.flatten_cons, List.flatten_nil, List.append_nil, h10]
  rw [List.append_assoc, List.drop_append, htake10, Nat.sub_self, List.drop_zero,
    List.drop_of_length_le (by rw [htake10]), List.nil_append,
    List.take_append_of_le_length (by simp [le64_length]),
    List.take_of_length_le (by simp [le64_length])]

private lemma flatten_le64_length (W : List ℕ) : (W.map le64).flatten.length = 8 * W.length := by
  induction W with
  | nil => rfl
  | cons w W ih => simp [le64_length, ih]; omega

private lemma headerWords_words_lt_u64 (code width : ℕ) (global extra grid decomp perm : List ℕ)
    (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ) (ranks headerLen endv : ℕ) (cnts : List ℕ)
    (hcode : code < 2 ^ 64) (hwidth : width < 2 ^ 64) (hlen : headerLen < 2 ^ 64)
    (hend : endv < 2 ^ 64) (hglLen : global.length < 2 ^ 64) (hexLen : extra.length < 2 ^ 64)
    (hgrLen : grid.length < 2 ^ 64) (hrk : ranks < 2 ^ 64)
    (hgl : ∀ x ∈ global, x < 2 ^ 64) (hex : ∀ x ∈ extra, x < 2 ^ 64)
    (hgr : ∀ x ∈ grid, x < 2 ^ 64) (hd : ∀ x ∈ decomp, x < 2 ^ 64) (hp : ∀ x ∈ perm, x < 2 ^ 64)
    (hc : ∀ r < ranks, ∀ x ∈ coordsOf r, x < 2 ^ 64)
    (hpart : ∀ r < ranks, ∀ j < decomp.length, (partsOf r j).1 < 2 ^ 64 ∧ (partsOf r j).2 < 2 ^ 64)
    (hcnts : cnts.length = ranks) (hcntLe : ∀ c ∈ cnts, c < 2 ^ 64)
    (hendEq : chunkedFinalOffset headerLen width cnts = endv) :
    ∀ w ∈ headerWords code width global extra grid decomp perm coordsOf partsOf ranks headerLen
      endv cnts, w < 2 ^ 64 := by
  intro w hw
  unfold headerWords at hw
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hw
  rcases hw with (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) |
    hw | hw | hw | hw | hw | hw
  · show leValue chunkedMagic < 2 ^ 64; decide
  · omega
  · exact hlen
  · exact hend
  · exact hcode
  · exact hwidth
  · exact hglLen
  · exact hexLen
  · exact hgrLen
  · exact hrk
  · omega
  · omega
  · exact hgl w hw
  · exact hex w hw
  · exact hgr w hw
  · exact hd w hw
  · exact hp w hw
  · -- w ∈ recordsWords ...
    unfold ChunkedHeaderWords.recordsWords at hw
    rw [List.mem_flatMap] at hw
    obtain ⟨r, hr, hwrec⟩ := hw
    simp only [List.mem_range] at hr
    unfold ChunkedHeaderWords.recordWords at hwrec
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hwrec
    rcases hwrec with hw' | hw' | rfl | rfl
    · exact hc r (by omega) w (List.mem_of_mem_take hw')
    · unfold ChunkedHeaderWords.rangeWords at hw'
      rw [List.mem_flatMap] at hw'
      obtain ⟨a, ha, hwp⟩ := hw'
      simp only [List.mem_range] at ha
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hwp
      unfold ChunkedHeaderWords.axisRange at hwp
      split_ifs at hwp with hmem
      · have hidx : decomp.idxOf a < decomp.length := List.idxOf_lt_length_of_mem hmem
        have hp' := hpart r (by omega) (decomp.idxOf a) hidx
        rcases hwp with rfl | rfl
        · exact hp'.1
        · exact hp'.2
      · rcases hwp with rfl | rfl
        · omega
        · have hget : global[a]! = global[a] := by
            rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem ha]; rfl
          rw [hget]; exact hgl _ (List.getElem_mem ha)
    · have hget : cnts[r]! = cnts[r]'(by omega) := by
        rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : r < cnts.length)]; rfl
      rw [hget]; exact hcntLe _ (List.getElem_mem (by omega))
    · have hoff := chunkedRankOffsets_getElem headerLen width cnts r (by omega)
      have hfin := chunkedFinalOffset_eq headerLen width cnts
      have htake : (cnts.take r).sum ≤ cnts.sum := by
        have := List.sum_take_add_sum_drop cnts r; omega
      have hmul : (cnts.take r).sum * width ≤ cnts.sum * width := Nat.mul_le_mul_right width htake
      rw [hoff]; omega

/-- For any two canonical chunked headers built on the same communicator `(coordsOf, partsOf)`
with the same `(N, M, ranks)`, byte equality `toBytes b1 = toBytes b2` holds iff the scalar
`(code, width)` AND the `chunkedLayoutWords` both match! -/
theorem chunked_header_bytes_eq_iff {N M ranks : ℕ}
    (code₁ width₁ code₂ width₂ : ℕ) (L₁ L₂ : ChunkedLayout N M ranks)
    (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ)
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
    (hc_lt : ∀ r < ranks, ∀ x ∈ coordsOf r, x < 2 ^ 64)
    (hc₁ : ∀ r : Fin ranks, List.ofFn (L₁.rankCoord r) = coordsOf r)
    (hc₂ : ∀ r : Fin ranks, List.ofFn (L₂.rankCoord r) = coordsOf r)
    (hpart_lt : ∀ r < ranks, ∀ j < M, (partsOf r j).1 < 2 ^ 64 ∧ (partsOf r j).2 < 2 ^ 64)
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
      coordsOf partsOf ranks len₁ end₁ cnts₁
    let W₂ := headerWords code₂ width₂ (List.ofFn L₂.globalShape) L₂.extra (List.ofFn L₂.grid)
      (List.ofFn fun t => (L₂.decomp t : ℕ)) (List.ofFn fun i => (L₂.perm i : ℕ))
      coordsOf partsOf ranks len₂ end₂ cnts₂
    (W₁.map le64).flatten = (W₂.map le64).flatten ↔
      code₁ = code₂ ∧ width₁ = width₂ ∧ chunkedLayoutWords L₁ 1 = chunkedLayoutWords L₂ 1 := by
  intro W₁ W₂
  have hlt₁ : ∀ w ∈ W₁, w < 2 ^ 64 :=
    headerWords_words_lt_u64 _ _ _ _ _ _ _ _ _ _ _ _ _ hcode₁ hwidth₁ hlen₁_lt hend₁_lt
      (by simpa using hN_lt) he₁_lt (by simpa using hM_lt) hrk_lt hgl₁ hex₁ hgr₁ hd₁ hp₁ hc_lt
      (by simpa using hpart_lt) (by simp [hcnts₁_def]) hcntLe₁ hend₁_def
  have hlt₂ : ∀ w ∈ W₂, w < 2 ^ 64 :=
    headerWords_words_lt_u64 _ _ _ _ _ _ _ _ _ _ _ _ _ hcode₂ hwidth₂ hlen₂_lt hend₂_lt
      (by simpa using hN_lt) he₂_lt (by simpa using hM_lt) hrk_lt hgl₂ hex₂ hgr₂ hd₂ hp₂ hc_lt
      (by simpa using hpart_lt) (by simp [hcnts₂_def]) hcntLe₂ hend₂_def
  have hid₁ : identWords W₁ N L₁.extra.length M ranks = chunkedLayoutWords L₁ 1 := by
    have h := identWords_headerWords code₁ width₁ (List.ofFn L₁.globalShape) L₁.extra
      (List.ofFn L₁.grid) (List.ofFn fun t => (L₁.decomp t : ℕ)) (List.ofFn fun i => (L₁.perm i : ℕ))
      coordsOf partsOf ranks len₁ end₁ cnts₁ (by simp) (by simp) (by simpa using hc_len)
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
      coordsOf partsOf ranks len₂ end₂ cnts₂ (by simp) (by simp) (by simpa using hc_len)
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
    simp only [W₁, W₂, hlEq, heEq, hcEq]

/-! ## Exact runtime outcome types for `chunked::scan` and `chunked::read_inner` -/

/-- Collective phase names of `chunked::scan`. -/
inductive ChunkedScanPhase where
  | preparation
  | metadataRead
  deriving DecidableEq

/-- Exact runtime outcome of `chunked.rs::scan`: preserves `UnsupportedScalar { code }` (retired
scalar types), `AllocationFailed { requested }`, `CollectivePrecondition("chunked preparation" |
"chunked metadata read")`, `InvalidFile`, and success (header bytes, scalar code/width, rank
count/offset/end). -/
inductive ChunkedScanOutcome where
  | ok (code width : ℕ) (headerBytes : List UInt8) (count offset end_ : ℕ)
  | invalidFile
  | unsupportedScalar (code : ℕ)
  | allocFailed (requested : ℕ)
  | precondition (phase : ChunkedScanPhase)
  deriving DecidableEq

/-- Projection of `ChunkedScanOutcome` to `HeaderDecisions.Check` (`ChunkedHeader.read`):
exact on `ok`, `unsupportedScalar`, and `invalidFile` (the header-decision domain after the
prefix/header reads and allocations succeed). -/
def ChunkedScanOutcome.toHeaderCheck : ChunkedScanOutcome → Option Check
  | .ok _ _ _ _ _ _ => some (.ok ())
  | .unsupportedScalar c => some (.error (.unsupportedScalar c))
  | .invalidFile => some (.error (.failed .invalidFile))
  | .allocFailed _ | .precondition _ => none

/-- Projection of `ChunkedScanOutcome` to `IoChunkedRaw.chunkedScan`'s `Option Failure`:
`metadataRead` maps to `some .collectivePrecondition` (matching `available < 96`),
`unsupportedScalar` maps to `some .invalidFile` (explicitly documenting the model gap where
`IoChunkedRaw.chunkedScan` has no `UnsupportedScalar` variant), and `ok` maps to `none`. -/
def ChunkedScanOutcome.toModelFailure : ChunkedScanOutcome → Option Failure
  | .ok _ _ _ _ _ _ => none
  | .invalidFile | .unsupportedScalar _ => some .invalidFile
  | .precondition _ | .allocFailed _ => some .collectivePrecondition

/-- Exact runtime outcome of `chunked.rs::read_inner` after `with_file` opens the file:
either a `scan` error, `writerLayoutMismatch` (`agree_phase` on `found.bytes == h.bytes`, which
also catches cross-scalar reads such as `tests/chunked.rs wrong_f64`), payload allocation failure,
payload read failure, post-cleanup failure, or `.ok`. -/
inductive ChunkedReadOutcome where
  | ok
  | scanErr (err : ChunkedScanOutcome)
  | writerLayoutMismatch
  | payloadAllocFailed (requested : ℕ)
  | payloadAllocPrecondition
  | payloadReadPrecondition
  | postCleanupNative
  | postCleanupPrecondition
  deriving DecidableEq

/-- Projection of `ChunkedReadOutcome` to `IoChunkedRaw.chunkedRead`'s `Option Failure`. -/
def ChunkedReadOutcome.toModelFailure : ChunkedReadOutcome → Option Failure
  | .ok => none
  | .scanErr e => e.toModelFailure
  | .writerLayoutMismatch | .payloadAllocFailed _ | .payloadAllocPrecondition
  | .payloadReadPrecondition | .postCleanupNative | .postCleanupPrecondition =>
      some .collectivePrecondition

/-- Destination update rule of `chunked::read_inner`: the destination buffer `view` is written
ONLY when `outcome = .ok` (after `scan`, writer-layout agreement, payload read, and
`post_cleanup_gate` all succeed); on EVERY error, `view` remains `before`. -/
def chunkedReadDst {α : Type} (outcome : ChunkedReadOutcome) (before src : List α) : List α :=
  match outcome with
  | .ok => src
  | _ => before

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
  have h := usize_max_eq
  have h1 := Nat.one_le_two_pow (n := System.Platform.numBits)
  change Usize.max < 2 ^ System.Platform.numBits
  omega

private lemma chunkedHeader_read_false_head (f : ChunkedHeader)
    (h : (f.magicOk && (f.version == 4)) = false) :
    f.read = .error (.failed .invalidFile) := by
  unfold ChunkedHeader.read; rw [h]; rfl

private lemma chunkedHeader_read_false_len (f : ChunkedHeader)
    (h1 : (f.magicOk && (f.version == 4)) = true) (h2 : f.lengthsOk = false) :
    f.read = .error (.failed .invalidFile) := by
  unfold ChunkedHeader.read; rw [h1, h2]; rfl

/-- Extract `len` u64 words starting at word index `startWord` via `read_u64_le` and verify each
fits `usize` (`chunked.rs::parse`'s `take` closure calling `word(b, i)`). -/
def parseWordsFitUsize (hdr : List Std.U8) (startWord len : ℕ) : Prop :=
  ∀ j < len, (startWord + j) * 8 + 8 ≤ hdr.length ∧ wordAt hdr ((startWord + j) * 8) ≤ Usize.max

/-- Read `len` consecutive u64 words at `startWord * 8` from `hdr` as natural numbers. -/
def headerWordSlice (hdr : List Std.U8) (startWord len : ℕ) : List ℕ :=
  (List.range len).map fun j => wordAt hdr ((startWord + j) * 8)

/-! ## 1. `HeaderDecisions.ChunkedHeader.read` at `chunked::scan` (Row 1) -/

/-- **`HeaderDecisions.ChunkedHeader.read`** at `chunked::scan` (`domain=all`):
Stages every step of `chunked::scan` in Rust execution order under `MpiSemantics`:
1. `file_get_size` + `usize::try_from` + `agree_local` (`phase_word`, `allreduceMin`, `phase_passed`).
2. `metadata(0, 96)`: `try_vec_zeroed(96)` + `agree_local`, then `root_read_broadcast` (`agree_phase`
   + `MpiSemantics.bcast 0`). A file shorter than 96 bytes fails `root_read_broadcast`'s
   `agree_phase` on EVERY rank with `ChunkedScanOutcome.precondition .metadataRead` (explicitly
   recording the short-file `<96B` gap against `ChunkedHeader.read`).
3. `chunked_validate_prefix` + `agree_local`: checks `magic == PNCHUNK4`, `version == 4`,
   `96 ≤ header_len ≤ 1048576`, `header_len ≤ size`; on failure, EVERY rank returns `invalidFile`,
   matching `ChunkedHeader.read` (`magicOk`, `version`, `lengthsOk`).
4. `metadata(0, len)`: `try_vec_zeroed(len)` + `agree_local`, then `root_read_broadcast`
   (`agree_phase` + `MpiSemantics.bcast 0`), delivering identical `hdr` (`hdr.length = len`,
   `hdr.take 96 = pfx`) to every rank.
5. `parse` + `agree_local`:
   - `chunked_parse_scalar_header`: checks `word[3] == size` and `code, width ≤ Usize.max`; failure
     returns `invalidFile`, matching `ChunkedHeader.read` (`lengthsOk = false`).
   - `scalar_width`, `retired_scalar_width`, `scalar_status(..., false)`: retired returns
     `unsupportedScalar code`, unknown returns `invalidFile`, supported proceeds — matching
     `ChunkedHeader.read`'s `checkType code width`!
   - `chunked_parse_ranks`, `read_u64_le` (`word(b, i)` for `g, x, grid, d, p`),
     `chunked_header_geometry`, `comm.get_layout().dims == grid`, `try_vec_zeroed(len)`,
     `chunked_header_table`, and full byte equality `h.bytes == b`:
     by `bytes_eq_iff_nonMarker_and_marker`, `toBytes b' = toBytes hdr` iff
     `nonMarkerEqual (toBytes hdr) (toBytes b') && (wordAt hdr 80 == 1)`, so EVERY non-allocation
     outcome matches `ChunkedHeader.read (chunkedHeaderOf pfx hdr size ranksOk tableOk)` EXACTLY! -/
theorem chunkedHeader_read_final (sem : MpiSemantics k) (ranks : Std.Usize) (_hranks : ranks.val = k)
    (sizeOpt : Fin k → Option Std.Usize) (r : Fin k) :
    -- Stage 1: file_get_size + usize::try_from + agree_local
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word (sizeOpt s).isSome = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szOk, phase_passed redSz = ok szOk ∧
          (szOk = true ↔ ∀ s, (sizeOpt s).isSome = true) ∧
          (szOk = true →
            ∀ size : Std.Usize, (∀ s, sizeOpt s = some size) →
            -- Stage 2: metadata(0, 96): alloc + root_read_broadcast
            ∀ allocPfx : Fin k → Bool,
              ∃ wAP : Fin k → Std.I32,
                (∀ s, phase_word (allocPfx s) = ok (wAP s)) ∧
                ∀ redAP : Std.I32,
                  [redAP.val] = sem.allreduceMin (fun s => [(wAP s).val]) r →
                  ∃ apOk, phase_passed redAP = ok apOk ∧
                    (apOk = true ↔ ∀ s, allocPfx s = true) ∧
                    (apOk = true →
                      ∀ pfxReadOk : Fin k → Bool,
                        ∃ wPR : Fin k → Std.I32,
                          (∀ s, phase_word (pfxReadOk s) = ok (wPR s)) ∧
                          ∀ redPR : Std.I32,
                            [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                            ∃ prOk, phase_passed redPR = ok prOk ∧
                              (prOk = true ↔ ∀ s, pfxReadOk s = true) ∧
                              -- Short file (<96B) / native prefix read failure -> CollectivePrecondition("chunked metadata read")
                              (prOk = false →
                                ChunkedScanOutcome.precondition .metadataRead = .precondition .metadataRead) ∧
                              (prOk = true →
                                ∀ pfxIn pfxOut : Fin k → Slice Std.U8,
                                  (∀ s, (pfxIn s).length = 96) →
                                  (∀ s, wireU8 (pfxOut s) = sem.bcast 0 (fun t => wireU8 (pfxIn t)) s) →
                                  (∀ s, (pfxOut s).val = (pfxIn 0).val) ∧
                                  -- Stage 3: chunked_validate_prefix + agree_local
                                  ∃ vp, chunked_validate_prefix (pfxOut r) size = ok vp ∧
                                    resultVal (·.val) vp = toResult (validatePrefixSpec (pfxIn 0).val size.val) ∧
                                    (∀ e, vp = .Err e →
                                      ∀ hdr : List Std.U8, hdr.take 96 = (pfxIn 0).val →
                                      ∀ ranksOk tableOk : Bool,
                                        (chunkedHeaderOf (pfxIn 0).val hdr size.val ranksOk tableOk).read =
                                          .error (.failed .invalidFile)) ∧
                                    (∀ len : Std.Usize, vp = .Ok len →
                                      len.val = wordAt (pfxIn 0).val 16 ∧
                                      96 ≤ len.val ∧ len.val ≤ 1048576 ∧ len.val ≤ size.val ∧
                                      -- Stage 4: metadata(0, len): alloc + root_read_broadcast
                                      ∀ allocHdr : Fin k → Bool,
                                        ∃ wAH : Fin k → Std.I32,
                                          (∀ s, phase_word (allocHdr s) = ok (wAH s)) ∧
                                          ∀ redAH : Std.I32,
                                            [redAH.val] = sem.allreduceMin (fun s => [(wAH s).val]) r →
                                            ∃ ahOk, phase_passed redAH = ok ahOk ∧
                                              (ahOk = true ↔ ∀ s, allocHdr s = true) ∧
                                              (ahOk = true →
                                                ∀ hdrReadOk : Fin k → Bool,
                                                  ∃ wHR : Fin k → Std.I32,
                                                    (∀ s, phase_word (hdrReadOk s) = ok (wHR s)) ∧
                                                    ∀ redHR : Std.I32,
                                                      [redHR.val] = sem.allreduceMin (fun s => [(wHR s).val]) r →
                                                      ∃ hrOk, phase_passed redHR = ok hrOk ∧
                                                        (hrOk = true ↔ ∀ s, hdrReadOk s = true) ∧
                                                        (hrOk = true →
                                                          ∀ hdrIn hdrOut : Fin k → Slice Std.U8,
                                                            (∀ s, (hdrIn s).length = len.val) →
                                                            (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                                            (∀ s, wireU8 (hdrOut s) =
                                                              sem.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                                            (∀ s, (hdrOut s).val = (hdrIn 0).val) ∧
                                                            -- Stage 5a: chunked_parse_scalar_header
                                                            ∃ sh, chunked_parse_scalar_header (hdrOut r) size = ok sh ∧
                                                              resultVal (fun p => (p.1.val, p.2.val)) sh =
                                                                toResult (parseScalarHeaderSpec (hdrIn 0).val size.val) ∧
                                                              (∀ e, sh = .Err e →
                                                                ∀ ranksOk tableOk : Bool,
                                                                  (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val ranksOk tableOk).read =
                                                                    .error (.failed .invalidFile)) ∧
                                                              (∀ code width, sh = .Ok (code, width) →
                                                                code.val = wordAt (hdrIn 0).val 32 ∧
                                                                width.val = wordAt (hdrIn 0).val 40 ∧
                                                                -- Stage 5b: scalar_table_widths + scalar_status
                                                                ∃ sw rw st,
                                                                  ScalarCodeKernel.scalar_width code = ok sw ∧
                                                                  FormatKernel.retired_scalar_width code = ok rw ∧
                                                                  scalar_status (widthU64 sw) (widthU64 rw) width false = ok st ∧
                                                                  (st ≠ .Supported →
                                                                    ∀ ranksOk tableOk : Bool,
                                                                      (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val ranksOk tableOk).read =
                                                                        chunkedScalarCheck code.val st) ∧
                                                                  (st = .Supported →
                                                                    -- Stage 5c: chunked_parse_ranks
                                                                    ∃ pr, chunked_parse_ranks (hdrOut r) = ok pr ∧
                                                                      resultVal (fun p => (p.1.val, p.2.1.val, p.2.2.val)) pr =
                                                                        toResult (parseRanksSpec (hdrIn 0).val) ∧
                                                                      (∀ e, pr = .Err e →
                                                                        ∀ tableOk : Bool,
                                                                          (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val false tableOk).read =
                                                                            .error (.failed .invalidFile)) ∧
                                                                      (∀ n e_r m, pr = .Ok (n, e_r, m) →
                                                                        -- Stage 5d: word(b, i) via read_u64_le for g, x, grid, d, p
                                                                        (∀ (i : Std.Usize) (hi : (12 + i.val) * 8 + 8 ≤ (hdrOut r).length),
                                                                          ∃ wv, read_u64_le (hdrOut r) (UScalar.ofNatCore ((12 + i.val) * 8)
                                                                            (Nat.lt_of_le_of_lt (by have := slice_len_le_max (hdrOut r); omega) usize_max_lt_pow)) = ok (some wv) ∧
                                                                            wv.val = wordAt (hdrIn 0).val ((12 + i.val) * 8)) ∧
                                                                        -- Stage 5e: header(c, typ, &g, &x, &grid, &d, &p)
                                                                        ∀ (g_s x_s grid_s d_s p_s : Slice Std.Usize) (width_u : Std.Usize),
                                                                          width_u.val = width.val →
                                                                          ∃ gr, chunked_header_geometry g_s x_s grid_s d_s p_s ranks width_u = ok gr ∧
                                                                            (∀ err, gr = .Err err →
                                                                              ∀ tableOk : Bool,
                                                                                (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val false tableOk).read =
                                                                                  .error (.failed .invalidFile)) ∧
                                                                            (∀ geom, gr = .Ok geom →
                                                                              ∀ (commGrid : List ℕ),
                                                                                (commGrid ≠ vals grid_s →
                                                                                  ∀ tableOk : Bool,
                                                                                    (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val false tableOk).read =
                                                                                      .error (.failed .invalidFile)) ∧
                                                                                (commGrid = vals grid_s →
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
                                                                                        ∀ tableOk : Bool,
                                                                                          (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val false tableOk).read =
                                                                                            .error (.failed .invalidFile)) ∧
                                                                                      (∀ rk, res = .Ok rk →
                                                                                        let tblOk := nonMarkerEqual (toBytes (hdrOut r)) (toBytes b')
                                                                                        (decide (toBytes (hdrOut r) = toBytes b') = true →
                                                                                          (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val true tblOk).read = .ok ()) ∧
                                                                                        (decide (toBytes (hdrOut r) = toBytes b') = false →
                                                                                          (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val true tblOk).read =
                                                                                            .error (.failed .invalidFile)))))))))))))) := by
  have wordAt_take96 : ∀ (pfx hdr : List Std.U8), pfx.length = 96 → hdr.take 96 = pfx →
      ∀ off, off + 8 ≤ 96 → wordAt hdr off = wordAt pfx off := by
    intro pfx hdr _ htake off hoff
    unfold wordAt
    congr 1
    apply List.map_congr_left
    intro i hi
    simp only [List.mem_range] at hi
    rw [← htake]
    simp [List.getElem!_eq_getElem?_getD, show off + i < 96 by omega]
  obtain ⟨wSz, hwSz, hSz⟩ := phase_step sem (fun s => (sizeOpt s).isSome) r
  refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
  obtain ⟨szOk, hszOk, hszIff⟩ := hSz redSz hredSz
  refine ⟨szOk, hszOk, hszIff, fun _ size _ allocPfx => ?_⟩
  obtain ⟨wAP, hwAP, hAP⟩ := phase_step sem allocPfx r
  refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
  obtain ⟨apOk, hapOk, hapIff⟩ := hAP redAP hredAP
  refine ⟨apOk, hapOk, hapIff, fun _ pfxReadOk => ?_⟩
  obtain ⟨wPR, hwPR, hPR⟩ := phase_step sem pfxReadOk r
  refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
  obtain ⟨prOk, hprOk, hprIff⟩ := hPR redPR hredPR
  refine ⟨prOk, hprOk, hprIff, fun _ => rfl, fun _ pfxIn pfxOut hpfxLen hbpfx => ?_⟩
  have hpfxEq := bcast_slice_val_eq sem 0 96 pfxIn pfxOut hpfxLen hbpfx
  obtain ⟨vp, hvp, hvpv⟩ := chunked_validate_prefix_refines_spec (pfxOut r) size
  have hvpv0 : resultVal (·.val) vp = toResult (validatePrefixSpec (pfxIn 0).val size.val) := by
    rwa [hpfxEq r] at hvpv
  refine ⟨hpfxEq, vp, hvp, hvpv0, ?_, ?_⟩
  · intro e hve hdr htake ranksOk tableOk
    subst hve
    unfold validatePrefixSpec toResult at hvpv0
    by_cases hv : (pfxIn 0).val.length = PublicChunkedPrefixBytes ∧
        wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧
        wordAt (pfxIn 0).val 8 = 4 ∧ PublicChunkedPrefixBytes ≤ wordAt (pfxIn 0).val 16 ∧
        wordAt (pfxIn 0).val 16 ≤ 1048576 ∧ wordAt (pfxIn 0).val 16 ≤ size.val
    · rw [ite_eq_left hv] at hvpv0; cases hvpv0
    · by_cases hmv : wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧ wordAt (pfxIn 0).val 8 = 4
      · have hfail : ¬ (96 ≤ wordAt (pfxIn 0).val 16 ∧ wordAt (pfxIn 0).val 16 ≤ 1048576 ∧
            wordAt (pfxIn 0).val 16 ≤ size.val) := by
          intro h3
          exact hv ⟨by simpa [PublicChunkedPrefixBytes] using hpfxLen 0, hmv.1, hmv.2, h3.1, h3.2.1, h3.2.2⟩
        apply chunkedHeader_read_false_len
        · simp only [chunkedHeaderOf, decide_eq_true hmv.1, beq_iff_eq.mpr hmv.2, Bool.and_self]
        · exact decide_eq_false (fun h => hfail ⟨h.1, h.2.1, h.2.2.1⟩)
      · apply chunkedHeader_read_false_head
        simp only [chunkedHeaderOf, Bool.and_eq_false_iff, decide_eq_false_iff_not, beq_eq_false_iff_ne]
        by_cases hm : wordAt (pfxIn 0).val 0 = leValue chunkedMagic
        · exact Or.inr (fun hev => hmv ⟨hm, hev⟩)
        · exact Or.inl hm
  · intro len hvok
    subst hvok
    unfold validatePrefixSpec toResult at hvpv0
    by_cases hv : (pfxIn 0).val.length = PublicChunkedPrefixBytes ∧
        wordAt (pfxIn 0).val 0 = leValue chunkedMagic ∧
        wordAt (pfxIn 0).val 8 = 4 ∧ PublicChunkedPrefixBytes ≤ wordAt (pfxIn 0).val 16 ∧
        wordAt (pfxIn 0).val 16 ≤ 1048576 ∧ wordAt (pfxIn 0).val 16 ≤ size.val
    swap
    · rw [ite_eq_right hv] at hvpv0; cases hvpv0
    rw [ite_eq_left hv] at hvpv0
    have hlenEq : len.val = wordAt (pfxIn 0).val 16 := by
      simpa [resultVal, core.result.Result.Ok.injEq] using hvpv0
    obtain ⟨_, hmag, hver, h96, hmax, hleSz⟩ := hv
    have h96' : 96 ≤ len.val := by rw [hlenEq]; exact h96
    have hmax' : len.val ≤ 1048576 := by rw [hlenEq]; exact hmax
    have hleSz' : len.val ≤ size.val := by rw [hlenEq]; exact hleSz
    refine ⟨hlenEq, h96', hmax', hleSz', fun allocHdr => ?_⟩
    obtain ⟨wAH, hwAH, hAH⟩ := phase_step sem allocHdr r
    refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
    obtain ⟨ahOk, hahOk, hahIff⟩ := hAH redAH hredAH
    refine ⟨ahOk, hahOk, hahIff, fun _ hdrReadOk => ?_⟩
    obtain ⟨wHR, hwHR, hHR⟩ := phase_step sem hdrReadOk r
    refine ⟨wHR, hwHR, fun redHR hredHR => ?_⟩
    obtain ⟨hrOk, hhrOk, hhrIff⟩ := hHR redHR hredHR
    refine ⟨hrOk, hhrOk, hhrIff, fun _ hdrIn hdrOut hhdrLen hhdrTake hbhdr => ?_⟩
    have hhdrEq := bcast_slice_val_eq sem 0 len.val hdrIn hdrOut hhdrLen hbhdr
    obtain ⟨sh, hsh, hshv⟩ := chunked_parse_scalar_header_refines_spec (hdrOut r) size
    have hshv0 : resultVal (fun p => (p.1.val, p.2.val)) sh =
        toResult (parseScalarHeaderSpec (hdrIn 0).val size.val) := by
      rwa [hhdrEq r] at hshv
    have hmagH : wordAt (hdrIn 0).val 0 = leValue chunkedMagic := by
      rw [wordAt_take96 _ _ (hpfxLen 0) hhdrTake 0 (by decide)]; exact hmag
    have hverH : wordAt (hdrIn 0).val 8 = 4 := by
      rw [wordAt_take96 _ _ (hpfxLen 0) hhdrTake 8 (by decide)]; exact hver
    have hlenH : wordAt (hdrIn 0).val 16 = (hdrIn 0).val.length := by
      rw [wordAt_take96 _ _ (hpfxLen 0) hhdrTake 16 (by decide), ← hlenEq]; exact (hhdrLen 0).symm
    refine ⟨hhdrEq, sh, hsh, hshv0, ?_, ?_⟩
    · intro e hse ranksOk tableOk
      subst hse
      unfold parseScalarHeaderSpec toResult at hshv0
      by_cases hps : PublicChunkedPrefixBytes ≤ (hdrIn 0).val.length ∧
          wordAt (hdrIn 0).val 0 = leValue chunkedMagic ∧
          wordAt (hdrIn 0).val 8 = 4 ∧ wordAt (hdrIn 0).val 16 = (hdrIn 0).val.length ∧
          wordAt (hdrIn 0).val 24 = size.val ∧ wordAt (hdrIn 0).val 32 ≤ Usize.max ∧
          wordAt (hdrIn 0).val 40 ≤ Usize.max
      · rw [ite_eq_left hps] at hshv0; cases hshv0
      · have hfail : ¬ (wordAt (hdrIn 0).val 24 = size.val ∧ wordAt (hdrIn 0).val 32 ≤ Usize.max ∧
            wordAt (hdrIn 0).val 40 ≤ Usize.max) := by
          intro h3
          exact hps ⟨by rw [show (hdrIn 0).val.length = len.val from hhdrLen 0]; exact h96',
            hmagH, hverH, hlenH, h3.1, h3.2.1, h3.2.2⟩
        apply chunkedHeader_read_false_len
        · simp only [chunkedHeaderOf, decide_eq_true hmag, beq_iff_eq.mpr hver, Bool.and_self]
        · exact decide_eq_false (fun h => hfail ⟨h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩)
    · intro code width hshOk
      subst hshOk
      unfold parseScalarHeaderSpec toResult at hshv0
      by_cases hps : PublicChunkedPrefixBytes ≤ (hdrIn 0).val.length ∧
          wordAt (hdrIn 0).val 0 = leValue chunkedMagic ∧
          wordAt (hdrIn 0).val 8 = 4 ∧ wordAt (hdrIn 0).val 16 = (hdrIn 0).val.length ∧
          wordAt (hdrIn 0).val 24 = size.val ∧ wordAt (hdrIn 0).val 32 ≤ Usize.max ∧
          wordAt (hdrIn 0).val 40 ≤ Usize.max
      swap
      · rw [ite_eq_right hps] at hshv0; cases hshv0
      rw [ite_eq_left hps] at hshv0
      simp only [resultVal, core.result.Result.Ok.injEq, Prod.mk.injEq] at hshv0
      obtain ⟨hcodeEq, hwidthEq⟩ := hshv0
      obtain ⟨sw, rw_, st, hsw, hrw, hst, hsc⟩ := scalar_status_chunked_eq code width
      have hlengthsT : (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val false false).lengthsOk = true :=
        decide_eq_true ⟨h96, hmax, hleSz, hps.2.2.2.2.1, hps.2.2.2.2.2.1, hps.2.2.2.2.2.2⟩
      have hheadOk : ∀ ranksOk tableOk : Bool,
          (chunkedHeaderOf (pfxIn 0).val (hdrIn 0).val size.val ranksOk tableOk).read =
            (checkType code.val width.val >>= fun _ =>
              require ranksOk (.failed .invalidFile) >>= fun _ =>
              require (tableOk && (wordAt (hdrIn 0).val 80 == 1)) (.failed .invalidFile)) := by
        intro ranksOk tableOk
        unfold ChunkedHeader.read chunkedHeaderOf
        dsimp only
        rw [decide_eq_true hmag, beq_iff_eq.mpr hver, Bool.and_self, require_true,
          decide_eq_true ⟨h96, hmax, hleSz, hps.2.2.2.2.1, hps.2.2.2.2.2.1, hps.2.2.2.2.2.2⟩,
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
            toResult (parseRanksSpec (hdrIn 0).val) := by
          rwa [hhdrEq r] at hprv
        refine ⟨pr, hpr, hprv0, ?_, ?_⟩
        · intro e _ tableOk
          rw [hheadOk, hchkOk]; rfl
        · intro n e_r m _
          refine ⟨?_, ?_⟩
          · intro i hi
            obtain ⟨wv, hwv, hval⟩ := read_u64_le_spec (hdrOut r)
              (UScalar.ofNatCore ((12 + i.val) * 8)
                (Nat.lt_of_le_of_lt (by have := slice_len_le_max (hdrOut r); omega) usize_max_lt_pow))
            have hle : (UScalar.ofNatCore ((12 + i.val) * 8)
                (Nat.lt_of_le_of_lt (by have := slice_len_le_max (hdrOut r); omega) usize_max_lt_pow)).val + 8 ≤
                (hdrOut r).length := by simpa using hi
            rw [ite_eq_left hle] at hval
            cases wv with
            | none => cases hval
            | some v =>
              simp only [Option.map_some, Option.some.injEq] at hval
              refine ⟨v, hwv, ?_⟩
              rw [hval, hhdrEq r]; rfl
          · intro g_s x_s grid_s d_s p_s width_u hwu
            obtain ⟨gr, hgr, hgv, htbl⟩ := chunked_header_table_final code width_u ranks g_s x_s grid_s d_s p_s
            refine ⟨gr, hgr, ?_, ?_⟩
            · intro err _ tableOk
              rw [hheadOk, hchkOk]; rfl
            · intro geom hgrok commGrid
              refine ⟨fun _ tableOk => by rw [hheadOk, hchkOk]; rfl, fun _ => ?_⟩
              intro R inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
              obtain ⟨res, b', s', hres, hiff, hokb, -, -⟩ :=
                htbl geom hgrok inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
              refine ⟨res, b', s', hres, fun _ _ tableOk => by rw [hheadOk, hchkOk]; rfl,
                fun rk hrok => ?_⟩
              obtain ⟨hb'eq, -, -⟩ := hokb rk hrok
              set W := headerWords code.val width_u.val (vals g_s) (vals x_s) (vals grid_s)
                (vals d_s) (vals p_s) coordsOf partsOf ranks.val geom.header_len.val geom.end.val
                ((List.range ranks.val).map fun r =>
                  chunkedRankCount (vals g_s) (vals x_s) (vals grid_s) (vals d_s) (coordsOf r))
              have hW12 : 12 ≤ W.length := by
                simp only [W, headerWords, List.length_append, List.length_cons, List.length_nil]
                omega
              have hW10 : W[10]! = 1 := by simp [W, headerWords]
              have hb96 : 96 ≤ (toBytes b').length := by
                rw [hb'eq, flatten_le64_length]; omega
              have hbmk : ((toBytes b').drop 80).take 8 = le64 1 := by
                rw [hb'eq]; exact flatten_le64_commit_word W hW12 hW10
              have hsplit := bytes_eq_iff_nonMarker_and_marker (toBytes (hdrOut r)) (toBytes b') hb96 hbmk
              have hlen96_hdr : 80 + 8 ≤ (hdrOut r).length := by
                have : (hdrOut r).length = (hdrIn 0).length := by
                  simp only [Slice.length]; exact congrArg List.length (hhdrEq r)
                rw [this, hhdrLen 0]; omega
              rw [wordAtU8_toBytes _ 80 hlen96_hdr, hhdrEq r] at hsplit
              dsimp only
              constructor
              · intro heq
                rw [hheadOk, hchkOk, ← hsplit, heq]; rfl
              · intro hne
                rw [hheadOk, hchkOk, ← hsplit, hne]; rfl

/-! ## 2. `IoChunkedRaw.chunkedScan` at `chunked::scan` (Row 8) -/

/-- **`IoChunkedRaw.chunkedScan`** at `chunked::scan` (`domain=all`):
Refines `chunked::scan` against `IoChunkedRaw.chunkedScan f commGrid commRankCoord` under
`MpiSemantics`:
- When `f.available < 96` (`PublicChunkedPrefixBytes`): `root_read_broadcast` fails its
  `agree_phase` on EVERY rank, returning `ChunkedScanOutcome.precondition .metadataRead`, whose
  projection `toModelFailure = some .collectivePrecondition = chunkedScan f commGrid commRankCoord`.
- When `f.available ≥ 96` and native reads and allocations succeed:
  - Prefix / scalar-header / rank / word / geometry failure, or `scalar_status = .Unknown`,
    returns `ChunkedScanOutcome.invalidFile` (`toModelFailure = some .invalidFile = chunkedScan`
    when `f.framingOk = false`).
  - `scalar_status = .Retired` returns `ChunkedScanOutcome.unsupportedScalar code` (exact Rust
    `IoError::UnsupportedScalar { code }`!), projecting via `toModelFailure` to `some .invalidFile
    = chunkedScan` (documenting the model gap where `chunkedScan` has no `UnsupportedScalar`).
  - `commGrid ≠ vals grid_s` returns `ChunkedScanOutcome.invalidFile` (`some .invalidFile = chunkedScan`).
  - Once `chunked_header_table` builds the canonical header `b'` for `(commGrid, commRankCoord)`
    with commit word `1`: `toBytes (hdrOut r) = toBytes b'` holds iff the stored header matches
    the canonical header built for `withRankCoord f.writer commRankCoord` with marker `1`, and
    `toModelFailure = chunkedScan f commGrid commRankCoord`! -/
theorem chunkedScan_final (sem : MpiSemantics k) {N M : ℕ}
    (ranks : Std.Usize) (_hranks : ranks.val = k)
    (f : ChunkedFileView N M k) (commGrid : Fin M → ℕ) (commRankCoord : Fin k → Fin M → ℕ)
    (sizeOpt : Fin k → Option Std.Usize) (r : Fin k) :
    -- Stage 1: file_get_size + usize::try_from + agree_local
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word (sizeOpt s).isSome = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szOk, phase_passed redSz = ok szOk ∧
          (szOk = true ↔ ∀ s, (sizeOpt s).isSome = true) ∧
          (szOk = true →
            ∀ size : Std.Usize, (∀ s, sizeOpt s = some size) → size.val = f.available →
            -- Stage 2: metadata(0, 96)
            ∀ allocPfx : Fin k → Bool,
              ∃ wAP : Fin k → Std.I32,
                (∀ s, phase_word (allocPfx s) = ok (wAP s)) ∧
                ∀ redAP : Std.I32,
                  [redAP.val] = sem.allreduceMin (fun s => [(wAP s).val]) r →
                  ∃ apOk, phase_passed redAP = ok apOk ∧
                    (apOk = true ↔ ∀ s, allocPfx s = true) ∧
                    (apOk = true →
                      ∀ pfxReadOk : Fin k → Bool,
                        (f.available < PublicChunkedPrefixBytes → pfxReadOk 0 = false) →
                        ∃ wPR : Fin k → Std.I32,
                          (∀ s, phase_word (pfxReadOk s) = ok (wPR s)) ∧
                          ∀ redPR : Std.I32,
                            [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                            ∃ prOk, phase_passed redPR = ok prOk ∧
                              (prOk = true ↔ ∀ s, pfxReadOk s = true) ∧
                              -- Short file (<96B) fails prefix read agree_phase -> CollectivePrecondition
                              (f.available < PublicChunkedPrefixBytes →
                                prOk = false ∧
                                (ChunkedScanOutcome.precondition .metadataRead).toModelFailure =
                                  chunkedScan f commGrid commRankCoord) ∧
                              (prOk = true →
                                PublicChunkedPrefixBytes ≤ f.available ∧
                                ∀ pfxIn pfxOut : Fin k → Slice Std.U8,
                                  (∀ s, (pfxIn s).length = 96) →
                                  (∀ s, wireU8 (pfxOut s) = sem.bcast 0 (fun t => wireU8 (pfxIn t)) s) →
                                  (∀ s, (pfxOut s).val = (pfxIn 0).val) ∧
                                  -- Stage 3: chunked_validate_prefix
                                  ∃ vp, chunked_validate_prefix (pfxOut r) size = ok vp ∧
                                    (∀ e, vp = .Err e → f.framingOk = false →
                                      ChunkedScanOutcome.invalidFile.toModelFailure =
                                        chunkedScan f commGrid commRankCoord) ∧
                                    (∀ len : Std.Usize, vp = .Ok len →
                                      ∀ allocHdr : Fin k → Bool,
                                        ∃ wAH : Fin k → Std.I32,
                                          (∀ s, phase_word (allocHdr s) = ok (wAH s)) ∧
                                          ∀ redAH : Std.I32,
                                            [redAH.val] = sem.allreduceMin (fun s => [(wAH s).val]) r →
                                            ∃ ahOk, phase_passed redAH = ok ahOk ∧
                                              (ahOk = true ↔ ∀ s, allocHdr s = true) ∧
                                              (ahOk = true →
                                                ∀ hdrReadOk : Fin k → Bool,
                                                  ∃ wHR : Fin k → Std.I32,
                                                    (∀ s, phase_word (hdrReadOk s) = ok (wHR s)) ∧
                                                    ∀ redHR : Std.I32,
                                                      [redHR.val] = sem.allreduceMin (fun s => [(wHR s).val]) r →
                                                      ∃ hrOk, phase_passed redHR = ok hrOk ∧
                                                        (hrOk = true ↔ ∀ s, hdrReadOk s = true) ∧
                                                        (hrOk = true →
                                                          ∀ hdrIn hdrOut : Fin k → Slice Std.U8,
                                                            (∀ s, (hdrIn s).length = len.val) →
                                                            (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                                            (∀ s, wireU8 (hdrOut s) =
                                                              sem.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                                            -- Stage 4: parse (scalar header, scalar status, ranks, word reads, geometry, grid check, table)
                                                            ∃ sh, chunked_parse_scalar_header (hdrOut r) size = ok sh ∧
                                                              (∀ e, sh = .Err e → f.framingOk = false →
                                                                ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                  chunkedScan f commGrid commRankCoord) ∧
                                                              (∀ code width, sh = .Ok (code, width) →
                                                                ∃ sw rw st,
                                                                  ScalarCodeKernel.scalar_width code = ok sw ∧
                                                                  FormatKernel.retired_scalar_width code = ok rw ∧
                                                                  scalar_status (widthU64 sw) (widthU64 rw) width false = ok st ∧
                                                                  -- Retired scalar: exact UnsupportedScalar { code }, projects to invalidFile
                                                                  (st = .Retired → f.framingOk = false →
                                                                    (ChunkedScanOutcome.unsupportedScalar code.val).toModelFailure =
                                                                      chunkedScan f commGrid commRankCoord) ∧
                                                                  (st = .Unknown → f.framingOk = false →
                                                                    ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                      chunkedScan f commGrid commRankCoord) ∧
                                                                  (st = .Supported →
                                                                    ∃ pr, chunked_parse_ranks (hdrOut r) = ok pr ∧
                                                                      (∀ e, pr = .Err e → f.framingOk = false →
                                                                        ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                          chunkedScan f commGrid commRankCoord) ∧
                                                                      (∀ n e_r m, pr = .Ok (n, e_r, m) →
                                                                        (∀ (i : Std.Usize) (hi : (12 + i.val) * 8 + 8 ≤ (hdrOut r).length),
                                                                          ∃ wv, read_u64_le (hdrOut r) (UScalar.ofNatCore ((12 + i.val) * 8)
                                                                            (Nat.lt_of_le_of_lt (by have := slice_len_le_max (hdrOut r); omega) usize_max_lt_pow)) = ok (some wv) ∧
                                                                            wv.val = wordAt (hdrIn 0).val ((12 + i.val) * 8)) ∧
                                                                        ∀ (g_s x_s grid_s d_s p_s : Slice Std.Usize) (width_u : Std.Usize),
                                                                          width_u.val = width.val →
                                                                          vals g_s = List.ofFn f.writer.globalShape →
                                                                          vals x_s = f.writer.extra →
                                                                          vals grid_s = List.ofFn f.writer.grid →
                                                                          vals d_s = List.ofFn (fun t => (f.writer.decomp t : ℕ)) →
                                                                          vals p_s = List.ofFn (fun i => (f.writer.perm i : ℕ)) →
                                                                          ∃ gr, chunked_header_geometry g_s x_s grid_s d_s p_s ranks width_u = ok gr ∧
                                                                            (∀ err, gr = .Err err → f.framingOk = false →
                                                                              ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                chunkedScan f commGrid commRankCoord) ∧
                                                                            (∀ geom, gr = .Ok geom →
                                                                              (List.ofFn commGrid ≠ vals grid_s →
                                                                                ChunkedScanOutcome.invalidFile.toModelFailure =
                                                                                  chunkedScan f commGrid commRankCoord) ∧
                                                                              (List.ofFn commGrid = vals grid_s →
                                                                                ∀ {R : Type} (inst : ChunkedRanks R) (source : R)
                                                                                  (canonBuf : Slice Std.U8) (my_rank : Std.Usize)
                                                                                  (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ),
                                                                                  canonBuf.length = geom.header_len.val →
                                                                                  my_rank.val < ranks.val →
                                                                                  ValidRankSource inst ranks.val grid_s.length coordsOf partsOf →
                                                                                  (∀ rk : Fin k, List.ofFn (commRankCoord rk) = coordsOf rk) →
                                                                                  (∀ rk < ranks.val, (coordsOf rk).length = grid_s.length ∧
                                                                                    ∀ j < grid_s.length, (coordsOf rk)[j]! < (vals grid_s)[j]! ∧
                                                                                      partsOf rk j = (partStart (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf rk)[j]!,
                                                                                        partEnd (vals g_s)[(vals d_s)[j]!]! (vals grid_s)[j]! (coordsOf rk)[j]!)) →
                                                                                  ∃ res b' s',
                                                                                    chunked_header_table inst canonBuf code width_u g_s x_s grid_s d_s p_s
                                                                                      ranks my_rank geom.end source = ok (res, b', s') ∧
                                                                                    (∀ rk, res = .Ok rk →
                                                                                      (f.framingOk = true →
                                                                                        (toBytes (hdrOut r) = toBytes b' ↔
                                                                                          chunkedLayoutWords f.writer f.marker =
                                                                                            chunkedLayoutWords (withRankCoord f.writer commRankCoord) 1) →
                                                                                        let out : ChunkedScanOutcome :=
                                                                                          if toBytes (hdrOut r) = toBytes b' then
                                                                                            .ok code.val width_u.val (toBytes b') rk.count.val rk.offset.val geom.end.val
                                                                                          else .invalidFile
                                                                                        out.toModelFailure =
                                                                                          chunkedScan f commGrid commRankCoord))))))))))))) := by
  obtain ⟨wSz, hwSz, hSz⟩ := phase_step sem (fun s => (sizeOpt s).isSome) r
  refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
  obtain ⟨szOk, hszOk, hszIff⟩ := hSz redSz hredSz
  refine ⟨szOk, hszOk, hszIff, fun _ size _ hszAv allocPfx => ?_⟩
  obtain ⟨wAP, hwAP, hAP⟩ := phase_step sem allocPfx r
  refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
  obtain ⟨apOk, hapOk, hapIff⟩ := hAP redAP hredAP
  refine ⟨apOk, hapOk, hapIff, fun _ pfxReadOk hshort => ?_⟩
  obtain ⟨wPR, hwPR, hPR⟩ := phase_step sem pfxReadOk r
  refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
  obtain ⟨prOk, hprOk, hprIff⟩ := hPR redPR hredPR
  refine ⟨prOk, hprOk, hprIff, ?_, ?_⟩
  · intro hlt
    have hprF : prOk = false := Bool.eq_false_iff.mpr fun ht => by
      have := hprIff.mp ht 0; rw [hshort hlt] at this; cases this
    refine ⟨hprF, ?_⟩
    unfold chunkedScan ChunkedScanOutcome.toModelFailure
    rw [ite_eq_left hlt]
  · intro hprT
    have hge : PublicChunkedPrefixBytes ≤ f.available := by
      by_contra hlt
      have := hprIff.mp hprT 0
      rw [hshort (Nat.lt_of_not_ge hlt)] at this; cases this
    have hnlt : ¬ f.available < PublicChunkedPrefixBytes := by omega
    refine ⟨hge, fun pfxIn pfxOut hpfxLen hbpfx => ?_⟩
    have hpfxEq := bcast_slice_val_eq sem 0 96 pfxIn pfxOut hpfxLen hbpfx
    obtain ⟨vp, hvp, _⟩ := chunked_validate_prefix_refines_spec (pfxOut r) size
    refine ⟨hpfxEq, vp, hvp, ?_, ?_⟩
    · intro _ _ hfr
      unfold chunkedScan ChunkedScanOutcome.toModelFailure
      rw [ite_eq_right hnlt, ite_eq_left hfr]
    · intro len _ allocHdr
      obtain ⟨wAH, hwAH, hAH⟩ := phase_step sem allocHdr r
      refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
      obtain ⟨ahOk, hahOk, hahIff⟩ := hAH redAH hredAH
      refine ⟨ahOk, hahOk, hahIff, fun _ hdrReadOk => ?_⟩
      obtain ⟨wHR, hwHR, hHR⟩ := phase_step sem hdrReadOk r
      refine ⟨wHR, hwHR, fun redHR hredHR => ?_⟩
      obtain ⟨hrOk, hhrOk, hhrIff⟩ := hHR redHR hredHR
      refine ⟨hrOk, hhrOk, hhrIff, fun _ hdrIn hdrOut hhdrLen _ hbhdr => ?_⟩
      have hhdrEq := bcast_slice_val_eq sem 0 len.val hdrIn hdrOut hhdrLen hbhdr
      obtain ⟨sh, hsh, _⟩ := chunked_parse_scalar_header_refines_spec (hdrOut r) size
      refine ⟨sh, hsh, ?_, ?_⟩
      · intro _ _ hfr
        unfold chunkedScan ChunkedScanOutcome.toModelFailure
        rw [ite_eq_right hnlt, ite_eq_left hfr]
      · intro code width _
        obtain ⟨sw, rw_, st, hsw, hrw, hst, _⟩ := scalar_status_chunked_eq code width
        refine ⟨sw, rw_, st, hsw, hrw, hst, ?_, ?_, ?_⟩
        · intro _ hfr
          unfold chunkedScan ChunkedScanOutcome.toModelFailure
          rw [ite_eq_right hnlt, ite_eq_left hfr]
        · intro _ hfr
          unfold chunkedScan ChunkedScanOutcome.toModelFailure
          rw [ite_eq_right hnlt, ite_eq_left hfr]
        · intro _
          obtain ⟨pr, hpr, _⟩ := chunked_parse_ranks_refines_spec (hdrOut r)
          refine ⟨pr, hpr, ?_, ?_⟩
          · intro _ _ hfr
            unfold chunkedScan ChunkedScanOutcome.toModelFailure
            rw [ite_eq_right hnlt, ite_eq_left hfr]
          · intro n e_r m _
            refine ⟨?_, ?_⟩
            · intro i hi
              obtain ⟨wv, hwv, hval⟩ := read_u64_le_spec (hdrOut r)
                (UScalar.ofNatCore ((12 + i.val) * 8)
                  (Nat.lt_of_le_of_lt (by have := slice_len_le_max (hdrOut r); omega) usize_max_lt_pow))
              have hle : (UScalar.ofNatCore ((12 + i.val) * 8)
                  (Nat.lt_of_le_of_lt (by have := slice_len_le_max (hdrOut r); omega) usize_max_lt_pow)).val + 8 ≤
                  (hdrOut r).length := by simpa using hi
              rw [ite_eq_left hle] at hval
              cases wv with
              | none => cases hval
              | some v =>
                simp only [Option.map_some, Option.some.injEq] at hval
                exact ⟨v, hwv, by rw [hval, hhdrEq r]; rfl⟩
            · intro g_s x_s grid_s d_s p_s width_u _ hgs hxs hgrids hds hps
              obtain ⟨gr, hgr, _, htbl⟩ := chunked_header_table_final code width_u ranks g_s x_s grid_s d_s p_s
              refine ⟨gr, hgr, ?_, ?_⟩
              · intro _ _ hfr
                unfold chunkedScan ChunkedScanOutcome.toModelFailure
                rw [ite_eq_right hnlt, ite_eq_left hfr]
              · intro geom hgrok
                refine ⟨?_, ?_⟩
                · intro hne
                  have hgridNe : f.writer.grid ≠ commGrid := by
                    intro heq; apply hne; rw [hgrids, heq]
                  unfold chunkedScan ChunkedScanOutcome.toModelFailure
                  rw [ite_eq_right hnlt]
                  cases hfr : f.framingOk
                  · rfl
                  · simp [hgridNe]
                · intro hgridEq
                  have hfgEq : f.writer.grid = commGrid := by
                    rw [hgrids] at hgridEq
                    exact List.ofFn_inj.mp hgridEq.symm
                  intro R inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc _ hpart
                  obtain ⟨res, b', s', hres, -, -, -, -⟩ :=
                    htbl geom hgrok inst source canonBuf my_rank coordsOf partsOf hclen hmy hsrc hpart
                  refine ⟨res, b', s', hres, fun rk _ hfr hbeq => ?_⟩
                  dsimp only
                  unfold chunkedScan
                  simp only [hnlt, ↓reduceIte, hfr, hfgEq, ne_eq, not_true_eq_false]
                  by_cases heq : toBytes (hdrOut r) = toBytes b'
                  · simp only [heq, ↓reduceIte, hbeq.mp heq]; rfl
                  · simp only [heq, ↓reduceIte, mt hbeq.mpr heq]; rfl

/-! ## 3. `IoChunkedRaw.chunkedRead` at `chunked::read_inner` (Row 7) -/

/-- **`IoChunkedRaw.chunkedRead`** at `chunked::read_inner` (`proto`, `result`, `domain=all`):
Composes `chunked::read_inner` under `MpiSemantics`:
1. `view_header` builds the reader's canonical header `h` via `chunked_header_geometry` and
   `chunked_header_table` for `(readerCode, readerWidth, reader : ChunkedLayout N M k)`.
2. Inside `with_file`, `scan(c, f)` runs (`chunked_validate_prefix`, `chunked_parse_scalar_header`,
   `scalar_width`, `retired_scalar_width`, `scalar_status`, `chunked_parse_ranks`, `read_u64_le`,
   `chunked_header_geometry`, `chunked_header_table` behind `agree_local`/`agree_phase`).
   If `scan` fails, `read_inner` returns that error and leaves the destination unchanged (`before`).
3. Once `scan` succeeds with `found` (`foundCode, foundWidth, foundBytes`), `read_inner` runs
   `agree_phase(c, found.bytes == h.bytes, "chunked writer layout")` (`phase_word`, `allreduceMin`,
   `phase_passed`):
   - By `chunked_header_bytes_eq_iff`, `toBytes foundBytes = toBytes readerBytes` holds IFF
     `foundCode = readerCode ∧ foundWidth = readerWidth ∧
      chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 = chunkedLayoutWords reader 1`!
   - When scalar `(code, width)` differs (e.g. `tests/chunked.rs wrong_f64`), `found.bytes == h.bytes`
     is `false`, `agree_phase` fails on EVERY rank with `ChunkedReadOutcome.writerLayoutMismatch`
     (`CollectivePrecondition("chunked writer layout")`), and `chunkedReadDst` keeps `before`!
   - When scalar `(code, width)` matches, `found.bytes == h.bytes` matches `IoChunkedRaw.chunkedRead`'s
     `chunkedLayoutWords` comparison identically!
4. Only after writer-layout agreement passes: `prepared(c, try_vec_zeroed(n))` (`agree_local` on
   `allocPayloadOk`), then `agree_phase(c, payloadReadOk, "chunked payload read")`, then
   `post_cleanup_gate` (`agree_local` on `postCleanupOk`).
5. Only when ALL stages succeed does the in-place `T::decode_le` loop write `src` into `view`;
   on EVERY error branch (`scan`, writer-layout mismatch, payload allocation, payload read, or
   post-cleanup failure), `chunkedReadDst` equals `before`! -/
theorem chunkedRead_final (sem : MpiSemantics k) {α : Type} {N M : ℕ}
    (ranks : Std.Usize) (hranks : ranks.val = k)
    (f : ChunkedFileView N M k) (reader : ChunkedLayout N M k)
    (readerCode : Std.U64) (readerWidth : Std.Usize)
    (r_g r_x r_grid r_d r_p : Slice Std.Usize)
    (hr_g : vals r_g = List.ofFn reader.globalShape)
    (hr_x : vals r_x = reader.extra)
    (hr_grid : vals r_grid = List.ofFn reader.grid)
    (hr_d : vals r_d = List.ofFn fun t => (reader.decomp t : ℕ))
    (hr_p : vals r_p = List.ofFn fun i => (reader.perm i : ℕ))
    (before src : Fin k → List α) (r : Fin k) :
    -- Stage 0: reader's view_header -> header -> chunked_header_geometry + chunked_header_table
    ∃ rgr, chunked_header_geometry r_g r_x r_grid r_d r_p ranks readerWidth = ok rgr ∧
      ∀ rgeom, rgr = .Ok rgeom →
      ∀ {R : Type} (inst : ChunkedRanks R) (rsrc : R)
        (rBuf : Slice Std.U8) (my_rank : Std.Usize)
        (coordsOf : ℕ → List ℕ) (partsOf : ℕ → ℕ → ℕ × ℕ),
        rBuf.length = rgeom.header_len.val →
        my_rank.val < ranks.val →
        ValidRankSource inst ranks.val r_grid.length coordsOf partsOf →
        (∀ rk : Fin k, List.ofFn (reader.rankCoord rk) = coordsOf rk) →
        (∀ rk < ranks.val, (coordsOf rk).length = r_grid.length ∧
          ∀ j < r_grid.length, (coordsOf rk)[j]! < (vals r_grid)[j]! ∧
            partsOf rk j = (partStart (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf rk)[j]!,
              partEnd (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf rk)[j]!)) →
        ∃ rres rb' rs',
          chunked_header_table inst rBuf readerCode readerWidth r_g r_x r_grid r_d r_p
            ranks my_rank rgeom.end rsrc = ok (rres, rb', rs') ∧
          ∀ rrk, rres = .Ok rrk →
          -- Stage 1: inside with_file, scan(c, f)
          ∀ (scanOut : ChunkedScanOutcome),
            -- Branch 1a: scan failed -> read_inner exits early, destination = before
            ((∀ c w b cnt off ed, scanOut ≠ .ok c w b cnt off ed) →
              chunkedReadDst (.scanErr scanOut) (before r) (src r) = before r ∧
              (scanOut.toModelFailure = chunkedScan f reader.grid reader.rankCoord →
                chunkedScan f reader.grid reader.rankCoord ≠ none →
                (ChunkedReadOutcome.scanErr scanOut).toModelFailure =
                  (chunkedRead f reader before src).1 ∧
                chunkedReadDst (.scanErr scanOut) (before r) (src r) =
                  (chunkedRead f reader before src).2 r)) ∧
            -- Branch 1b: scan succeeded with found (foundCode, foundWidth, fb') built on the same communicator
            (∀ (foundCode : Std.U64) (foundWidth : Std.Usize)
              (f_g f_x f_grid f_d f_p : Slice Std.Usize),
              vals f_g = List.ofFn f.writer.globalShape →
              vals f_x = f.writer.extra →
              vals f_grid = List.ofFn f.writer.grid →
              vals f_d = List.ofFn (fun t => (f.writer.decomp t : ℕ)) →
              vals f_p = List.ofFn (fun i => (f.writer.perm i : ℕ)) →
              ∀ (fgeom : ChunkedHeaderGeometry),
              chunked_header_geometry f_g f_x f_grid f_d f_p ranks foundWidth = ok (.Ok fgeom) →
              ∀ (fsrc : R) (fBuf : Slice Std.U8) (fb' : Slice Std.U8) (fs' : R) (frk : ChunkedHeaderRank),
              fBuf.length = fgeom.header_len.val →
              f.writer.grid = reader.grid →
              (∀ rk < ranks.val, ∀ j < f_grid.length,
                partsOf rk j = (partStart (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!,
                  partEnd (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!)) →
              chunked_header_table inst fBuf foundCode foundWidth f_g f_x f_grid f_d f_p
                ranks my_rank fgeom.end fsrc = ok (.Ok frk, fb', fs') →
              scanOut = .ok foundCode.val foundWidth.val (toBytes fb') frk.count.val frk.offset.val fgeom.end.val →
              chunkedScan f reader.grid reader.rankCoord = none →
              -- Stage 2: agree_phase(c, found.bytes == h.bytes, "chunked writer layout")
              let bytesMatch := decide (toBytes fb' = toBytes rb')
              (bytesMatch = true ↔
                foundCode.val = readerCode.val ∧ foundWidth.val = readerWidth.val ∧
                chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 =
                  chunkedLayoutWords reader 1) ∧
              ∃ wLay : Fin k → Std.I32,
                (∀ s, phase_word bytesMatch = ok (wLay s)) ∧
                ∀ redLay : Std.I32,
                  [redLay.val] = sem.allreduceMin (fun s => [(wLay s).val]) r →
                  ∃ layOk, phase_passed redLay = ok layOk ∧
                    layOk = bytesMatch ∧
                    -- Branch 2a: layout OR scalar mismatch (e.g. tests/chunked.rs wrong_f64)
                    (layOk = false →
                      chunkedReadDst .writerLayoutMismatch (before r) (src r) = before r ∧
                      (foundCode.val = readerCode.val ∧ foundWidth.val = readerWidth.val →
                        ChunkedReadOutcome.writerLayoutMismatch.toModelFailure =
                          (chunkedRead f reader before src).1 ∧
                        chunkedReadDst .writerLayoutMismatch (before r) (src r) =
                          (chunkedRead f reader before src).2 r)) ∧
                    -- Branch 2b: found.bytes == h.bytes passed -> payload alloc, payload read, post-cleanup
                    (layOk = true →
                      ∀ allocPay : Fin k → Bool,
                        ∃ wAP : Fin k → Std.I32,
                          (∀ s, phase_word (allocPay s) = ok (wAP s)) ∧
                          ∀ redAP : Std.I32,
                            [redAP.val] = sem.allreduceMin (fun s => [(wAP s).val]) r →
                            ∃ apOk, phase_passed redAP = ok apOk ∧
                              (apOk = true ↔ ∀ s, allocPay s = true) ∧
                              (apOk = false →
                                let out := if allocPay r then ChunkedReadOutcome.payloadAllocPrecondition
                                  else .payloadAllocFailed (rrk.count.val * readerWidth.val)
                                chunkedReadDst out (before r) (src r) = before r) ∧
                              (apOk = true →
                                ∀ payReadOk : Fin k → Bool,
                                  ∃ wPR : Fin k → Std.I32,
                                    (∀ s, phase_word (payReadOk s) = ok (wPR s)) ∧
                                    ∀ redPR : Std.I32,
                                      [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                                      ∃ prOk, phase_passed redPR = ok prOk ∧
                                        (prOk = true ↔ ∀ s, payReadOk s = true) ∧
                                        (prOk = false →
                                          chunkedReadDst .payloadReadPrecondition (before r) (src r) = before r) ∧
                                        (prOk = true →
                                          ∀ postOk : Fin k → Bool,
                                            ∃ wPC : Fin k → Std.I32,
                                              (∀ s, phase_word (postOk s) = ok (wPC s)) ∧
                                              ∀ redPC : Std.I32,
                                                [redPC.val] = sem.allreduceMin (fun s => [(wPC s).val]) r →
                                                ∃ pcOk, phase_passed redPC = ok pcOk ∧
                                                  (pcOk = true ↔ ∀ s, postOk s = true) ∧
                                                  (pcOk = false →
                                                    let out := if postOk r then ChunkedReadOutcome.postCleanupPrecondition
                                                      else .postCleanupNative
                                                    chunkedReadDst out (before r) (src r) = before r) ∧
                                                  (pcOk = true →
                                                    ChunkedReadOutcome.ok.toModelFailure =
                                                      (chunkedRead f reader before src).1 ∧
                                                    chunkedReadDst .ok (before r) (src r) =
                                                      (chunkedRead f reader before src).2 r))))) := by
  have u64_lt : ∀ x : Std.U64, x.val < 2 ^ 64 := fun x => x.hBounds
  have usize_lt : ∀ x : Std.Usize, x.val < 2 ^ 64 := fun x => by
    have := usize_val_le_max x; have := usize_max_le; omega
  have vals_lt : ∀ s : Slice Std.Usize, ∀ x ∈ vals s, x < 2 ^ 64 := by
    intro s x hx
    unfold vals at hx
    rw [List.mem_map] at hx
    obtain ⟨u, _, rfl⟩ := hx
    exact usize_lt u
  have slice_len_lt : ∀ s : Slice Std.Usize, s.length < 2 ^ 64 := fun s => by
    have := slice_len_le_max s; have := usize_max_le; omega
  obtain ⟨rgr, hrgr, _, hrtbl⟩ :=
    chunked_header_table_final readerCode readerWidth ranks r_g r_x r_grid r_d r_p
  refine ⟨rgr, hrgr, fun rgeom hrgeom => ?_⟩
  intro R inst rsrc rBuf my_rank coordsOf partsOf hrlen hmy hsrc hrcoords hrpart
  obtain ⟨rres, rb', rs', hrres, hriff, hrokb, -, -⟩ :=
    hrtbl rgeom hrgeom inst rsrc rBuf my_rank coordsOf partsOf hrlen hmy hsrc hrpart
  refine ⟨rres, rb', rs', hrres, fun rrk hrrk scanOut => ?_⟩
  obtain ⟨hrb'eq, -, -⟩ := hrokb rrk hrrk
  have hrgeom_facts := geometry_facts r_g r_x r_grid r_d r_p ranks readerWidth rgeom (hrgeom ▸ hrgr)
  have hrfin : chunkedFinalOffset rgeom.header_len.val readerWidth.val
      ((List.range ranks.val).map fun rk =>
        chunkedRankCount (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (coordsOf rk)) = rgeom.end.val :=
    hriff.mp ⟨rrk, hrrk⟩
  refine ⟨?_, ?_⟩
  · intro _
    refine ⟨rfl, fun hmf hne => ?_⟩
    unfold chunkedRead ChunkedReadOutcome.toModelFailure chunkedReadDst
    cases hsc : chunkedScan f reader.grid reader.rankCoord with
    | none => exact absurd hsc hne
    | some e =>
      simp only [hsc] at hmf ⊢
      exact ⟨hmf, rfl⟩
  · intro foundCode foundWidth f_g f_x f_grid f_d f_p hf_g hf_x hf_grid hf_d hf_p fgeom hfgr
      fsrc fBuf fb' fs' frk hflen hfgEq hfpart hfres _ hscanNone
    have hM_eq : f_grid.length = M := by
      have := congrArg List.length hf_grid; simpa [vals] using this
    have hrM_eq : r_grid.length = M := by
      have := congrArg List.length hr_grid; simpa [vals] using this
    have hN_eq : r_g.length = N := by
      have := congrArg List.length hr_g; simpa [vals] using this
    have hfN_eq : f_g.length = N := by
      have := congrArg List.length hf_g; simpa [vals] using this
    have hfcoords : ∀ rk < ranks.val, (coordsOf rk).length = f_grid.length ∧
        ∀ j < f_grid.length, (coordsOf rk)[j]! < (vals f_grid)[j]! ∧
          partsOf rk j = (partStart (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!,
            partEnd (vals f_g)[(vals f_d)[j]!]! (vals f_grid)[j]! (coordsOf rk)[j]!) := by
      intro rk hrk
      obtain ⟨hl, hj⟩ := hrpart rk hrk
      refine ⟨by rw [hM_eq, ← hrM_eq]; exact hl, fun j hjlt => ?_⟩
      have hjr : j < r_grid.length := by omega
      refine ⟨by rw [hf_grid, hfgEq, ← hr_grid]; exact (hj j hjr).1, hfpart rk hrk j hjlt⟩
    obtain ⟨fgr', hfgr', _, hftbl⟩ :=
      chunked_header_table_final foundCode foundWidth ranks f_g f_x f_grid f_d f_p
    rw [hfgr, ok.injEq] at hfgr'; subst hfgr'
    obtain ⟨fres', fb'', fs'', hfres', hfiff, hfokb, -, -⟩ :=
      hftbl fgeom rfl inst fsrc fBuf my_rank coordsOf partsOf hflen hmy
        (by rw [hM_eq, ← hrM_eq]; exact hsrc) hfcoords
    rw [hfres, ok.injEq] at hfres'
    rcases Prod.mk.inj hfres' with ⟨rfl, hpair⟩
    rcases Prod.mk.inj hpair with ⟨rfl, rfl⟩
    obtain ⟨hfb'eq, -, -⟩ := hfokb frk rfl
    have hfgeom_facts := geometry_facts f_g f_x f_grid f_d f_p ranks foundWidth fgeom hfgr
    have hffin : chunkedFinalOffset fgeom.header_len.val foundWidth.val
        ((List.range ranks.val).map fun rk =>
          chunkedRankCount (vals f_g) (vals f_x) (vals f_grid) (vals f_d) (coordsOf rk)) = fgeom.end.val :=
      hfiff.mp ⟨frk, rfl⟩
    have hc_lt : ∀ rk < ranks.val, ∀ x ∈ coordsOf rk, x < 2 ^ 64 := by
      intro rk hrk x hx
      obtain ⟨hl, hj⟩ := hrpart rk hrk
      rw [List.mem_iff_getElem] at hx
      obtain ⟨j, hjlt, rfl⟩ := hx
      have hget : (coordsOf rk)[j]! = (coordsOf rk)[j] := by
        simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hjlt]
      have hlt := (hj j (by omega)).1
      rw [hget] at hlt
      have hgr_lt : (vals r_grid)[j]! < 2 ^ 64 := by
        have hglt : j < (vals r_grid).length := by rw [vals_length]; omega
        have hget' : (vals r_grid)[j]! = (vals r_grid)[j] := by
          simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hglt]
        rw [hget']; exact vals_lt r_grid _ (List.getElem_mem hglt)
      omega
    have hpart_lt : ∀ rk < ranks.val, ∀ j < M, (partsOf rk j).1 < 2 ^ 64 ∧ (partsOf rk j).2 < 2 ^ 64 := by
      intro rk hrk j hjlt
      have hjr : j < r_grid.length := by omega
      have hpeq := (hrpart rk hrk).2 j hjr
      rw [hpeq.2]
      have hax : (vals r_d)[j]! < r_g.length := by
        have hdl : j < (vals r_d).length := by rw [hr_d, List.length_ofFn]; omega
        have hget : (vals r_d)[j]! = (vals r_d)[j] := by
          simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hdl]
        rw [hget]
        have hmem : (vals r_d)[j] ∈ List.ofFn (fun t => (reader.decomp t : ℕ)) := by
          rw [← hr_d]; exact List.getElem_mem hdl
        rw [List.mem_ofFn] at hmem
        obtain ⟨t, ht⟩ := hmem
        rw [← ht, hN_eq]; exact (reader.decomp t).isLt
      have hax_lt : (vals r_g)[(vals r_d)[j]!]! < 2 ^ 64 := by
        have hglt : (vals r_d)[j]! < (vals r_g).length := by rw [vals_length]; exact hax
        have hget : (vals r_g)[(vals r_d)[j]!]! = (vals r_g)[(vals r_d)[j]!] := by
          rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hglt]; rfl
        rw [hget]; exact vals_lt r_g _ (List.getElem_mem hglt)
      have hcoord : (coordsOf rk)[j]! < (vals r_grid)[j]! := (hrpart rk hrk).2 j hjr |>.1
      have hps_le : partStart (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf rk)[j]! ≤
          (vals r_g)[(vals r_d)[j]!]! := by
        unfold partStart
        exact Nat.div_le_of_le_mul (by
          rw [Nat.mul_comm]
          exact Nat.mul_le_mul_right _ (by omega))
      have hpe_le : partEnd (vals r_g)[(vals r_d)[j]!]! (vals r_grid)[j]! (coordsOf rk)[j]! ≤
          (vals r_g)[(vals r_d)[j]!]! := by
        unfold partEnd
        exact Nat.div_le_of_le_mul (by
          rw [Nat.mul_comm]
          exact Nat.mul_le_mul_right _ (by omega))
      exact ⟨by omega, by omega⟩
    have hcntLe_any : ∀ (G X GR D : Slice Std.Usize),
        (vals G).prod * (vals X).prod ≤ Usize.max →
        (∀ rk < ranks.val, (coordsOf rk).length = GR.length ∧
          ∀ j < GR.length, (coordsOf rk)[j]! < (vals GR)[j]!) →
        ∀ c ∈ (List.range ranks.val).map (fun rk =>
          chunkedRankCount (vals G) (vals X) (vals GR) (vals D) (coordsOf rk)),
          c < 2 ^ 64 := by
      intro G X GR D hprod hco c hc
      rw [List.mem_map] at hc
      obtain ⟨rk, hrk, rfl⟩ := hc
      simp only [List.mem_range] at hrk
      unfold chunkedRankCount
      have haxis_le : ∀ a < (vals G).length,
          chunkedAxisLen (vals G) (vals GR) (vals D) (coordsOf rk) a ≤ (vals G)[a]! := by
        intro a _
        unfold chunkedAxisLen
        split_ifs with hmem
        · by_cases hidx : (vals D).idxOf a < GR.length
          · have hcp := (hco rk hrk).2 ((vals D).idxOf a) hidx
            unfold partLen partEnd
            have hpe : (vals G)[a]! * ((coordsOf rk)[(vals D).idxOf a]! + 1) / (vals GR)[(vals D).idxOf a]! ≤
                (vals G)[a]! :=
              Nat.div_le_of_le_mul (by
                rw [Nat.mul_comm]
                exact Nat.mul_le_mul_right _ (by omega))
            omega
          · have h0 : (vals GR)[(vals D).idxOf a]! = 0 := by
              rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_none (by rw [vals_length]; omega)]; rfl
            simp [partLen, partEnd, partStart, h0]
        · exact le_rfl
      have hprod_le : ∀ (l : List ℕ) (f₁ f₂ : ℕ → ℕ), (∀ a ∈ l, f₁ a ≤ f₂ a) →
          (l.map f₁).prod ≤ (l.map f₂).prod := by
        intro l f₁ f₂ hle
        induction l with
        | nil => simp
        | cons a tl ih =>
          simp only [List.map_cons, List.prod_cons]
          exact Nat.mul_le_mul (hle a (by simp)) (ih fun b hb => hle b (by simp [hb]))
      have hmap_id : ((List.range (vals G).length).map fun a => (vals G)[a]!) = vals G := by
        apply List.ext_getElem (by simp)
        intro i hi1 hi2
        simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hi2]
      have hle1 : ((List.range (vals G).length).map
          (chunkedAxisLen (vals G) (vals GR) (vals D) (coordsOf rk))).prod ≤ (vals G).prod := by
        calc ((List.range (vals G).length).map
              (chunkedAxisLen (vals G) (vals GR) (vals D) (coordsOf rk))).prod
            ≤ ((List.range (vals G).length).map fun a => (vals G)[a]!).prod :=
              hprod_le _ _ _ (fun a ha => haxis_le a (List.mem_range.mp ha))
          _ = (vals G).prod := congrArg List.prod hmap_id
      have hle2 : ((List.range (vals G).length).map
          (chunkedAxisLen (vals G) (vals GR) (vals D) (coordsOf rk))).prod * (vals X).prod ≤
          (vals G).prod * (vals X).prod := Nat.mul_le_mul_right (vals X).prod hle1
      have hmax := usize_max_le
      rw [Nat.mul_comm]
      omega
    have hrcnt_lt := hcntLe_any r_g r_x r_grid r_d hrgeom_facts.2.2.2.1
      (fun rk hrk => ⟨(hrpart rk hrk).1, fun j hj => ((hrpart rk hrk).2 j hj).1⟩)
    have hfcnt_lt := hcntLe_any f_g f_x f_grid f_d hfgeom_facts.2.2.2.1
      (fun rk hrk => ⟨(hfcoords rk hrk).1, fun j hj => ((hfcoords rk hrk).2 j hj).1⟩)
    have hbytesIff : decide (toBytes fb' = toBytes rb') = true ↔
        foundCode.val = readerCode.val ∧ foundWidth.val = readerWidth.val ∧
        chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 = chunkedLayoutWords reader 1 := by
      rw [decide_eq_true_eq, hfb'eq, hrb'eq]
      have hmain := chunked_header_bytes_eq_iff foundCode.val foundWidth.val readerCode.val readerWidth.val
        (withRankCoord f.writer reader.rankCoord) reader coordsOf partsOf
        fgeom.header_len.val fgeom.end.val rgeom.header_len.val rgeom.end.val
        ((List.range ranks.val).map fun rk =>
          chunkedRankCount (vals f_g) (vals f_x) (vals f_grid) (vals f_d) (coordsOf rk))
        ((List.range ranks.val).map fun rk =>
          chunkedRankCount (vals r_g) (vals r_x) (vals r_grid) (vals r_d) (coordsOf rk))
        (u64_lt foundCode) (usize_lt foundWidth) (u64_lt readerCode) (usize_lt readerWidth)
        (usize_lt fgeom.header_len) (usize_lt fgeom.end) (usize_lt rgeom.header_len) (usize_lt rgeom.end)
        (by rw [← hN_eq]; exact slice_len_lt r_g) (by rw [← hrM_eq]; exact slice_len_lt r_grid)
        (by rw [← hranks]; exact usize_lt ranks)
        (by dsimp only [withRankCoord]; rw [← hf_x]; simpa [vals] using slice_len_lt f_x)
        (by rw [← hr_x]; simpa [vals] using slice_len_lt r_x)
        (by simpa [withRankCoord, ← hf_g] using vals_lt f_g)
        (by simpa [withRankCoord, ← hf_x] using vals_lt f_x)
        (by simpa [withRankCoord, ← hf_grid] using vals_lt f_grid)
        (by simpa [withRankCoord, ← hf_d] using vals_lt f_d)
        (by simpa [withRankCoord, ← hf_p] using vals_lt f_p)
        (by simpa [← hr_g] using vals_lt r_g)
        (by simpa [← hr_x] using vals_lt r_x)
        (by simpa [← hr_grid] using vals_lt r_grid)
        (by simpa [← hr_d] using vals_lt r_d)
        (by simpa [← hr_p] using vals_lt r_p)
        (fun rk hrk => by rw [← hrM_eq]; exact (hrpart rk (by omega)).1)
        (fun rk hrk => hc_lt rk (by omega))
        (fun rk => hrcoords rk)
        (fun rk => hrcoords rk)
        (fun rk hrk => hpart_lt rk (by omega))
        (by simp [withRankCoord, hranks, hf_g, hf_x, hf_grid, hf_d])
        (by simp [hranks, hr_g, hr_x, hr_grid, hr_d])
        hfcnt_lt hrcnt_lt
        (by
          rw [hfgeom_facts.2.1, hfN_eq, hM_eq, hranks]
          have h := congrArg List.length hf_x
          simp only [vals, List.length_map] at h
          exact congrArg (fun x => chunkedHeaderBytes N x M k) h)
        (by
          rw [hrgeom_facts.2.1, hN_eq, hrM_eq, hranks]
          have h := congrArg List.length hr_x
          simp only [vals, List.length_map] at h
          exact congrArg (fun x => chunkedHeaderBytes N x M k) h)
        hffin hrfin
      simpa only [withRankCoord, hranks, hf_g, hf_x, hf_grid, hf_d, hf_p,
        hr_g, hr_x, hr_grid, hr_d, hr_p] using hmain
    dsimp only
    set bytesMatch := decide (toBytes fb' = toBytes rb')
    obtain ⟨wLay, hwLay, hLay⟩ := phase_step sem (fun _ : Fin k => bytesMatch) r
    refine ⟨hbytesIff, wLay, hwLay, fun redLay hredLay => ?_⟩
    obtain ⟨layOk, hlayOk, hlayIff⟩ := hLay redLay hredLay
    have hlayEq : layOk = bytesMatch := by
      cases hb : bytesMatch
      · exact Bool.eq_false_iff.mpr fun ht => absurd (hlayIff.mp ht r) (by simp [hb])
      · exact hlayIff.mpr fun _ => hb
    refine ⟨layOk, hlayOk, hlayEq, ?_, ?_⟩
    · intro hlayF
      refine ⟨rfl, fun ⟨hcEq, hwEq⟩ => ?_⟩
      have hneLay : chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 ≠
          chunkedLayoutWords reader 1 := by
        intro heq
        have ht : bytesMatch = true := hbytesIff.mpr ⟨hcEq, hwEq, heq⟩
        rw [ht] at hlayEq; rw [hlayF] at hlayEq; cases hlayEq
      unfold chunkedRead ChunkedReadOutcome.toModelFailure chunkedReadDst
      rw [hscanNone]
      dsimp only
      rw [ite_eq_right hneLay]
      exact ⟨rfl, rfl⟩
    · intro hlayT
      have hbmT : bytesMatch = true := by rw [← hlayEq]; exact hlayT
      have hlayMatch : chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 =
          chunkedLayoutWords reader 1 := (hbytesIff.mp hbmT).2.2
      intro allocPay
      obtain ⟨wAP, hwAP, hAP⟩ := phase_step sem allocPay r
      refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
      obtain ⟨apOk, hapOk, hapIff⟩ := hAP redAP hredAP
      refine ⟨apOk, hapOk, hapIff, fun _ => by cases allocPay r <;> rfl, fun _ payReadOk => ?_⟩
      obtain ⟨wPR, hwPR, hPR⟩ := phase_step sem payReadOk r
      refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
      obtain ⟨prOk, hprOk, hprIff⟩ := hPR redPR hredPR
      refine ⟨prOk, hprOk, hprIff, fun _ => rfl, fun _ postOk => ?_⟩
      obtain ⟨wPC, hwPC, hPC⟩ := phase_step sem postOk r
      refine ⟨wPC, hwPC, fun redPC hredPC => ?_⟩
      obtain ⟨pcOk, hpcOk, hpcIff⟩ := hPC redPC hredPC
      refine ⟨pcOk, hpcOk, hpcIff, fun _ => by cases postOk r <;> rfl, fun _ => ?_⟩
      unfold chunkedRead ChunkedReadOutcome.toModelFailure chunkedReadDst
      rw [hscanNone]
      dsimp only
      rw [ite_eq_left hlayMatch]
      exact ⟨rfl, rfl⟩

/-! ## 4. Concrete finite-list satisfiability witnesses (short file, retired scalar, wrong_f64) -/

private def listMpiSem2 : MpiSemantics 2 where
  allreduceMax send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.sup' univ_nonempty fun s => (send s).getD i 0
  allreduceMin send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.inf' univ_nonempty fun s => (send s).getD i 0
  allgather send _ := (List.ofFn send).flatten
  bcast root buf _ := buf root
  allreduceMax_lanes n send h _ := by obtain rfl := h 0; rfl
  allreduceMin_lanes n send h _ := by obtain rfl := h 0; rfl
  allgather_concat _ _ _ _ := rfl
  bcast_root _ _ _ _ _ := rfl

private def listToListN {α : Type} : (l : List α) → Aeneas.Data.ListN.ListN α l.length
  | [] => .nil
  | x :: xs => .cons x (listToListN xs)

private lemma listToListN_toList {α : Type} (l : List α) : (listToListN l).toList = l := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [listToListN, Aeneas.Data.ListN.ListN.toList, ih]

private def mkSlice {α : Type} (l : List α) (h : l.length ≤ Usize.max) : Slice α :=
  Slice.mk l.length (listToListN l) h

private lemma mkSlice_val {α : Type} (l : List α) (h : l.length ≤ Usize.max) :
    (mkSlice l h).val = l := listToListN_toList l

private def witnessLayout2 : ChunkedLayout 1 1 2 where
  globalShape := ![4]
  extra := []
  grid := ![2]
  rankCoord := fun r => ![r.val]
  decomp := ![⟨0, by decide⟩]
  perm := Equiv.refl (Fin 1)

/-- Concrete 2-rank witness for `chunkedScan_final`: a 16-byte short file (`available = 16 < 96`)
causes root's prefix read to fail `agree_phase`, yielding `ChunkedScanOutcome.precondition .metadataRead`
whose model projection equals `IoChunkedRaw.chunkedScan = some .collectivePrecondition`. -/
theorem chunkedScan_witness_short_file (r : Fin 2) :
    let f : ChunkedFileView 1 1 2 := ⟨16, true, witnessLayout2, 1⟩
    ∃ (wPR : Fin 2 → Std.I32) (prOk : Bool),
      (∀ s, phase_word ((![false, true] : Fin 2 → Bool) s) = ok (wPR s)) ∧
      [(0#i32).val] = listMpiSem2.allreduceMin (fun s => [(wPR s).val]) r ∧
      phase_passed 0#i32 = ok prOk ∧ prOk = false ∧
      (ChunkedScanOutcome.precondition .metadataRead).toModelFailure =
        chunkedScan f witnessLayout2.grid witnessLayout2.rankCoord := by
  intro f
  obtain ⟨wSz, hwSz, hSz⟩ :=
    chunkedScan_final listMpiSem2 2#usize rfl f witnessLayout2.grid witnessLayout2.rankCoord
      (fun _ => some 16#usize) r
  have hw1 : ∀ s, wSz s = 1#i32 := fun s => ok_inj ((hwSz s).symm.trans rfl)
  have hred1 : [(1#i32).val] = listMpiSem2.allreduceMin (fun s => [(wSz s).val]) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]; simp [Fin.univ_succ, hw1]
  obtain ⟨szOk, _, hszIff, hszT⟩ := hSz 1#i32 hred1
  obtain ⟨wAP, hwAP, hAP⟩ := hszT (hszIff.mpr fun _ => rfl) 16#usize (fun _ => rfl) rfl (fun _ => true)
  have hwa1 : ∀ s, wAP s = 1#i32 := fun s => ok_inj ((hwAP s).symm.trans rfl)
  have hredA : [(1#i32).val] = listMpiSem2.allreduceMin (fun s => [(wAP s).val]) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]; simp [Fin.univ_succ, hwa1]
  obtain ⟨apOk, _, hapIff, hapT⟩ := hAP 1#i32 hredA
  obtain ⟨wPR, hwPR, hPR⟩ := hapT (hapIff.mpr fun _ => rfl) ![false, true] (fun _ => rfl)
  have hwp0 : wPR 0 = 0#i32 := ok_inj ((hwPR 0).symm.trans rfl)
  have hwp1 : wPR 1 = 1#i32 := ok_inj ((hwPR 1).symm.trans rfl)
  have hredP : [(0#i32).val] = listMpiSem2.allreduceMin (fun s => [(wPR s).val]) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]; simp [Fin.univ_succ, hwp0, hwp1]
  obtain ⟨prOk, hprOk, _, hshort, -⟩ := hPR 0#i32 hredP
  obtain ⟨hprF, hmod⟩ := hshort (by decide)
  exact ⟨wPR, prOk, hwPR, hredP, hprOk, hprF, hmod⟩

/-- Concrete witness for the `tests/chunked.rs wrong_f64` scalar-mismatch gap: two headers with
identical `witnessLayout2` (`global=[4], grid=[2], decomp=[0], perm=[0]`, 2 ranks) but scalar
code `7` (`i64`, width 8) vs `10` (`f64`, width 8) produce DISTINCT byte sequences (`W_i64 ≠ W_f64`)
even though `chunkedLayoutWords witnessLayout2 1 = chunkedLayoutWords witnessLayout2 1`! -/
theorem chunkedRead_witness_wrong_f64 :
    let coordsOf : ℕ → List ℕ := fun r => [r]
    let partsOf : ℕ → ℕ → ℕ × ℕ := fun r _ => (2 * r, 2 * r + 2)
    let cnts := [2, 2]
    let hLen := chunkedHeaderBytes 1 0 1 2
    let hEnd := chunkedFinalOffset hLen 8 cnts
    let W_i64 := headerWords 7 8 [4] [] [2] [0] [0] coordsOf partsOf 2 hLen hEnd cnts
    let W_f64 := headerWords 10 8 [4] [] [2] [0] [0] coordsOf partsOf 2 hLen hEnd cnts
    (W_i64.map le64).flatten ≠ (W_f64.map le64).flatten ∧
    chunkedLayoutWords witnessLayout2 1 = chunkedLayoutWords witnessLayout2 1 := by
  refine ⟨?_, rfl⟩
  decide

/-- Concrete witness for the retired-scalar gap in `chunkedHeader_read_final` and `chunkedScan_final`:
code `1` (`i8`, retired) at width `1` yields `StoredScalarStatus.Retired` -> `UnsupportedScalar 1`
in `ChunkedHeader.read` and projects to `some .invalidFile` in `ChunkedScanOutcome.toModelFailure`. -/
theorem chunkedScan_witness_retired_scalar :
    ∃ sw rw st,
      ScalarCodeKernel.scalar_width 1#u64 = ok sw ∧
      FormatKernel.retired_scalar_width 1#u64 = ok rw ∧
      scalar_status (widthU64 sw) (widthU64 rw) 1#u64 false = ok st ∧
      st = .Retired ∧
      chunkedScalarCheck 1 st = .error (.unsupportedScalar 1) ∧
      (ChunkedScanOutcome.unsupportedScalar 1).toModelFailure = some .invalidFile := by
  obtain ⟨sw, rw, st, hsw, hrw, hst, hchk⟩ := scalar_status_chunked_eq 1#u64 1#u64
  change chunkedScalarCheck 1 st = checkType 1 1 at hchk
  have hret : checkType 1 1 = .error (.unsupportedScalar 1) := by decide
  rw [hret] at hchk
  have hstR : st = .Retired := by
    cases st <;> simp [chunkedScalarCheck] at hchk; rfl
  exact ⟨sw, rw, st, hsw, hrw, hst, hstR, hchk, rfl⟩

end PencilSpec.Impl.Io.ChunkedProtocolRefinement
