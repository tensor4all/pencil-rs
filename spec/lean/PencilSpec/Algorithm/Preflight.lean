import Mathlib.Data.BitVec
import Mathlib.Data.Finset.Lattice.Fold
import PencilSpec.Spec.Collectives

/-!
# Collective preflight agreement of `pencil-array`

Formalizes the agreement primitives of `crates/pencil-array/src/preflight.rs` and
the claim every caller rests on: a complemented-MAX reduction detects exactly the
runs in which all ranks supplied identical words.

- `complement w x = 2 ^ w - 1 - x` is the arithmetic form of the crate's
  `!value` on a `w`-wide word. It reverses the order and is involutive on
  `x < 2 ^ w` (`complement_antitone`, `complement_le_complement_iff`,
  `complement_involutive`), and `complement_eq_toNat_not` plus
  `toNat_add_toNat_not` bridge it to the bitwise inversion the crate really
  runs, `BitVec.not`, so it is not a bare arithmetic convention. The `u64` case
  `toNat_add_toNat_not_64` is the one every header word uses.
- `complement_max_eq_min`: complementing the maximum of the complemented words
  recovers the minimum of the words. That is why `split_min_max` may read the
  second half of a complemented-MAX reduction as a minimum.
- `agreeHeader_iff_all_eq`: `agree_header`'s `min == max` test holds iff every
  rank supplied identical header words.
- `agreeWords_iff_all_eq`: `agree_words::<CHUNK>`'s per-chunk MIN/MAX pairs hold
  iff every rank agrees on every word. `chunkTrace_length` says the chunk trace
  has `chunkCount CHUNK n` entries whatever the words are, so an early mismatch
  never shortens the collective sequence, and `mem_some_chunk` says those chunks
  cover every word, so no word escapes the test. `chunkCount_zero` and
  `agreeWords_zero` give the empty slice: zero chunks, hence zero MIN/MAX pairs,
  and agreement.
- `collectiveValid_iff` says `collective_valid` reports whether every rank
  passed `true`, and `collectiveValid_false_of_false` says any single `false`
  makes the result `false`. `collectiveValid_all_false` and
  `agreePreflight_failure` cover `gather_layout`'s zero-sized-type rejection
  and the `peer_error` branch of `agree_preflight`, which both rest on a `false`
  rank never producing a success. `ready_is_length_blind` records the matching
  limit: every rank being ready says nothing about the descriptor length a rank
  is about to send, so no general guarantee follows, and a variable-length
  exchange needs the fixed header agreement first.

## Agreement sites in `pencil-array` and what fixes each reduction length

Every row is a reduction whose word count and call order must match on all
ranks. The last column names the prior agreement that fixes the count.

| site | reduction | count fixed by |
|---|---|---|
| `preflight.rs` `agree_header` | one MAX over `2 * HEADER_WORDS = 10` `u64` words, `[header, !header]` | `HEADER_WORDS`, a crate constant |
| `preflight.rs` `agree_words::<CHUNK>` | one MIN and one MAX per `CHUNK`-word chunk | the caller's word count, agreed by an earlier header or fixed by a const generic that every rank instantiates identically |
| `preflight.rs` `agree_preflight`, `transpose.rs` `collective_valid` | one MIN over one `i32` | constant |
| `spatial_remap.rs` `prepare` (8 `agree_stage` sites) and `apply_views` | one MIN over one `i32` each | constant, after descriptor agreement, including the view check of `apply_views` |
| `spatial_remap.rs` `agree_signs` | MIN/MAX per `WORD_CHUNK` chunk over `N` sign words | `N`, which 1-based header word 3 also carries |
| `spatial_remap.rs` `agree_pencil_metadata` | MIN/MAX over the `M`-word process grid and the `N`-word global shape, plus one size word | `M` and `N`, which 1-based header words 4 and 3 also carry |
| `spatial_remap.rs` `agree_plan_descriptor` | readiness MINs, scalar length MIN/MAX, then per-chunk MIN/MAX | the scalar length agreement fixes every chunk; the readiness checks do not fix lengths |
| `spatial_remap.rs` `apply_views` descriptor | per-chunk MIN/MAX | the descriptor length carried by the fixed header |
| `spatial_remap.rs` zero-sized `T` local return | no reduction; every rank returns a local `Err` | the agreed descriptor, which encodes `size_of::<T>()` and `type_name::<T>()` |
| `collectives.rs` `prepare_layout` via `agree_descriptor` and `collective_descriptor` | readiness MIN, then MIN and MAX over `u32` words | the header's expected descriptor length |
| `collectives.rs` `prepare_map_reduce_many` via `collective_descriptor` | fixed MAX over 4 `u64` words for readiness and length, then descriptor agreement | the header fixes input count, not descriptor length; the fixed MAX explicitly agrees lengths |
| `transpose.rs` `agree_descriptor_words` | one MAX over `[chunk, !chunk]` per `WORD_CHUNK` chunk; plan construction first agrees descriptor readiness with `collective_valid` | the header's descriptor length word |
| `point_to_point_transpose.rs` `agree_preflight_and_reservation` | one MAX over the paired final descriptor chunk and two failure flags | agreed length fixes the final chunk and the positions of the two flags |

Out of scope here: `topology.rs`'s constructor MIN/MAX, which agrees the process
grid before any topology exists, and `pencil-fft`'s private copy of
`agree_header`.

This module knows nothing about MPI ranks, communicators, or Rust: a rank is any
element of a nonempty finset.
-/

namespace PencilSpec.Algorithm.Preflight

open Finset
open PencilSpec.Spec.Collectives

/-! ## Bit-width-parametric order-reversing complement -/

/-- `complement w x = 2 ^ w - 1 - x`, the arithmetic form of `expand_for_max`'s
`!value` on a `w`-wide word. It is the intended complement only for
`x < 2 ^ w`, which every theorem below assumes. -/
def complement (w x : ℕ) : ℕ := 2 ^ w - 1 - x

theorem complement_lt (w x : ℕ) (hx : x < 2 ^ w) : complement w x < 2 ^ w := by
  have := Nat.two_pow_pos w
  unfold complement
  omega

/-- The complement reverses the order, which is what turns a MAX into a MIN. -/
theorem complement_antitone (w : ℕ) : Antitone (complement w) := by
  intro a b hab
  unfold complement
  omega

theorem complement_le_complement_iff (w : ℕ) {x y : ℕ} (hx : x < 2 ^ w) (hy : y < 2 ^ w) :
    complement w x ≤ complement w y ↔ y ≤ x := by
  have := Nat.two_pow_pos w
  unfold complement
  omega

theorem complement_involutive (w x : ℕ) (hx : x < 2 ^ w) : complement w (complement w x) = x := by
  have := Nat.two_pow_pos w
  unfold complement
  omega

/-- The arithmetic complement is the value of the bitwise inversion the crate
performs on a `w`-bit word. -/
theorem complement_eq_toNat_not {w : ℕ} (x : BitVec w) : complement w x.toNat = (~~~x).toNat := by
  rw [BitVec.toNat_not]
  rfl

/-- A word plus its bitwise inversion fills the word, the identity
`expand_for_max` relies on. -/
theorem toNat_add_toNat_not {w : ℕ} (x : BitVec w) : x.toNat + (~~~x).toNat = 2 ^ w - 1 := by
  have hx : x.toNat < 2 ^ w := x.isLt
  rw [BitVec.toNat_not]
  omega

/-- The `u64` case used by the fixed header. -/
theorem toNat_add_toNat_not_64 (x : BitVec 64) : x.toNat + (~~~x).toNat = 2 ^ 64 - 1 :=
  toNat_add_toNat_not x

/-! ## Minimum and maximum over a nonempty rank set -/

variable {ι : Type} {R : Finset ι}

/-- MIN and MAX agree on a word exactly when all ranks supplied the same value. -/
theorem inf'_eq_sup'_iff {α : Type} [LinearOrder α] (H : R.Nonempty) (f : ι → α) :
    R.inf' H f = R.sup' H f ↔ ∀ r ∈ R, ∀ s ∈ R, f r = f s := by
  constructor
  · intro h r hr s hs
    exact le_antisymm
      ((h.symm ▸ Finset.le_sup' f hr : f r ≤ R.inf' H f).trans (Finset.inf'_le f hs))
      ((h.symm ▸ Finset.le_sup' f hs : f s ≤ R.inf' H f).trans (Finset.inf'_le f hr))
  · intro h
    obtain ⟨r₀, hr₀, hmin⟩ := Finset.exists_mem_eq_inf' H f
    obtain ⟨s₀, hs₀, hmax⟩ := Finset.exists_mem_eq_sup' H f
    rw [hmin, hmax]
    exact h r₀ hr₀ s₀ hs₀

/-- `split_min_max`'s recovery step: complementing the complemented maximum
yields the minimum, so the second half of a complemented-MAX reduction is a true
MIN. Every word of `f` must be a valid `w`-bit value. -/
theorem complement_max_eq_min (w : ℕ) (H : R.Nonempty) (f : ι → ℕ)
    (hf : ∀ r ∈ R, f r < 2 ^ w) :
    complement w (R.sup' H fun r => complement w (f r)) = R.inf' H f := by
  have hinf_lt : R.inf' H f < 2 ^ w :=
    lt_of_le_of_lt (Finset.inf'_le f H.choose_spec) (hf _ H.choose_spec)
  obtain ⟨r₀, hr₀, hmin⟩ := Finset.exists_mem_eq_inf' H f
  have hsup : R.sup' H (fun r => complement w (f r)) = complement w (R.inf' H f) := by
    refine le_antisymm ?_ ?_
    · refine Finset.sup'_le H _ fun r hr => ?_
      rw [hmin]
      exact (complement_le_complement_iff w (hf r hr) (hf r₀ hr₀)).2 (by
        rw [← hmin]; exact Finset.inf'_le f hr)
    · rw [hmin]
      exact Finset.le_sup' (fun r => complement w (f r)) hr₀
  rw [hsup]
  exact complement_involutive w _ hinf_lt

/-! ## `agree_header` -/

/-- The test `agree_header` performs, word by word: the minimum recovered from
the complemented-MAX reduction equals the maximum. -/
def headerAgrees (H : R.Nonempty) (k : ℕ) (word : ι → Fin k → ℕ) : Prop :=
  ∀ i, R.inf' H (fun r => word r i) = R.sup' H (fun r => word r i)

/-- `agree_header` succeeds iff every rank supplies identical header words. -/
theorem agreeHeader_iff_all_eq (H : R.Nonempty) (k : ℕ) (word : ι → Fin k → ℕ) :
    headerAgrees (R := R) H k word ↔ ∀ r ∈ R, ∀ s ∈ R, word r = word s := by
  constructor
  · intro h r hr s hs
    funext i
    exact (inf'_eq_sup'_iff H _).1 (h i) r hr s hs
  · intro h i
    exact (inf'_eq_sup'_iff H _).2 fun r hr s hs => congrFun (h r hr s hs) i

/-- The same claim in the form `agree_header` runs it: the complemented maximum,
complemented back, equals the reduced maximum. -/
theorem agreeHeader_complement_iff (w : ℕ) (H : R.Nonempty) (k : ℕ)
    (word : ι → Fin k → ℕ) (hword : ∀ r ∈ R, ∀ i, word r i < 2 ^ w) :
    (∀ i, complement w (R.sup' H fun r => complement w (word r i))
        = R.sup' H fun r => word r i)
      ↔ ∀ r ∈ R, ∀ s ∈ R, word r = word s := by
  rw [← agreeHeader_iff_all_eq H k word]
  exact forall_congr' fun i => by
    rw [complement_max_eq_min w H (fun r => word r i) fun r hr => hword r hr i]

/-! ## `agree_words` -/

/-- `words.chunks(CHUNK)` visits `⌈n / CHUNK⌉` chunks. -/
def chunkCount (CHUNK n : ℕ) : ℕ := (n + CHUNK - 1) / CHUNK

/-- Chunk `c`: the words `c * CHUNK ..< (c + 1) * CHUNK`, cut off by `n`. Mirrors
`chunks`'s slice, including a short final chunk. -/
def chunkSet (CHUNK n c : ℕ) : Finset (Fin n) :=
  Finset.univ.filter fun i => i.val / CHUNK = c

/-- The chunks `agree_words` walks, in order, so this list's length is the number
of MIN/MAX pairs it issues. -/
def chunkTrace (CHUNK n : ℕ) : List (Finset (Fin n)) :=
  (List.range (chunkCount CHUNK n)).map (chunkSet CHUNK n)

/-- One chunk agrees when every rank matches on every word of the chunk, which
is what the Rust side's MIN and MAX comparison of that chunk decides. -/
def chunkAgrees (H : R.Nonempty) {n : ℕ} (word : ι → Fin n → ℕ) (s : Finset (Fin n)) : Prop :=
  ∀ i ∈ s, R.inf' H (fun r => word r i) = R.sup' H (fun r => word r i)

/-- `agree_words`'s return value `equal`, read as a predicate: every chunk of the
trace agreed. `equal &= ...` has no `break`, so this is a conjunction over the
whole trace and not a search that stops early. -/
def agreeWords (H : R.Nonempty) {n : ℕ} (CHUNK : ℕ) (word : ι → Fin n → ℕ) : Prop :=
  ∀ s ∈ chunkTrace CHUNK n, chunkAgrees (R := R) H word s

theorem chunkTrace_length (CHUNK n : ℕ) : (chunkTrace CHUNK n).length = chunkCount CHUNK n := by
  simp [chunkTrace]

/-- An empty word slice visits no chunk. -/
theorem chunkCount_zero {CHUNK : ℕ} (hCHUNK : 0 < CHUNK) : chunkCount CHUNK 0 = 0 := by
  unfold chunkCount
  obtain ⟨k, rfl⟩ : ∃ k, CHUNK = k + 1 := ⟨CHUNK - 1, by omega⟩
  simp

/-- An empty word slice issues no MIN/MAX pair and reports agreement, so an empty
descriptor adds nothing to any rank's collective count. -/
theorem agreeWords_zero (H : R.Nonempty) {CHUNK : ℕ} (hCHUNK : 0 < CHUNK)
    (word : ι → Fin 0 → ℕ) : agreeWords (R := R) H CHUNK word := by
  simp [agreeWords, chunkTrace, chunkCount_zero hCHUNK]

/-- Membership in a chunk is `i / CHUNK = c`, so the trace's chunks cover the
words. -/
theorem mem_chunkSet {CHUNK n c : ℕ} {i : Fin n} :
    i ∈ chunkSet CHUNK n c ↔ i.val / CHUNK = c := by
  simp [chunkSet]

/-- Every word index falls in some chunk of the trace. -/
theorem mem_some_chunk {CHUNK n : ℕ} (hCHUNK : 0 < CHUNK) (i : Fin n) :
    ∃ s ∈ chunkTrace CHUNK n, i ∈ s := by
  refine ⟨chunkSet CHUNK n (i.val / CHUNK), ?_, (mem_chunkSet).2 rfl⟩
  refine List.mem_map.2 ⟨i.val / CHUNK, List.mem_range.2 ?_, rfl⟩
  have hi : i.val < n := i.isLt
  rw [chunkCount, Nat.div_lt_iff_lt_mul hCHUNK]
  have hdecomp : n + CHUNK - 1
      = (n + CHUNK - 1) / CHUNK * CHUNK + (n + CHUNK - 1) % CHUNK := by
    rw [Nat.mul_comm, Nat.div_add_mod]
  have hrem : (n + CHUNK - 1) % CHUNK < CHUNK := Nat.mod_lt _ hCHUNK
  omega

/-- `agree_words` succeeds iff every rank agrees on every word. -/
theorem agreeWords_iff_all_eq (H : R.Nonempty) {n : ℕ} (CHUNK : ℕ) (hCHUNK : 0 < CHUNK)
    (word : ι → Fin n → ℕ) :
    agreeWords (R := R) H CHUNK word ↔ ∀ r ∈ R, ∀ s ∈ R, ∀ i : Fin n, word r i = word s i := by
  constructor
  · intro h r hr s hs i
    obtain ⟨c, hc, hic⟩ := mem_some_chunk hCHUNK i
    exact (inf'_eq_sup'_iff H (fun t => word t i)).1 (h c hc i hic) r hr s hs
  · intro h c _
    exact fun i _ => (inf'_eq_sup'_iff H _).2 fun r hr t ht => h r hr t ht i

/-! ## `collective_valid` and `agree_preflight` -/

/-- `i32::from(local_valid)`, the word `collective_valid` reduces. -/
def indicator (b : Bool) : ℕ := if b then 1 else 0

/-- `collective_valid`: one MIN all-reduce over the per-rank flags, nonzero iff
every rank passed `true`. The Rust side compares the reduced `i32` with zero. -/
def collectiveValid (H : R.Nonempty) (flags : ι → Bool) : Bool :=
  decide (0 < R.inf' H fun r => indicator (flags r))

theorem collectiveValid_lt (H : R.Nonempty) (flags : ι → Bool) :
    collectiveValid (R := R) H flags = true → 0 < R.inf' H fun r => indicator (flags r) :=
  of_decide_eq_true

/-- `collective_valid` reports whether every rank accepted its local
precondition. -/
theorem collectiveValid_iff (H : R.Nonempty) (flags : ι → Bool) :
    collectiveValid (R := R) H flags = true ↔ ∀ r ∈ R, flags r = true := by
  constructor
  · intro h r hr
    have hpos := collectiveValid_lt H flags h
    have hle := Finset.inf'_le (s := R) (fun t => indicator (flags t)) hr
    have hflag : 0 < indicator (flags r) := lt_of_lt_of_le hpos hle
    cases hb : flags r with
    | false => simp [indicator, hb] at hflag
    | true => rfl
  · intro h
    refine decide_eq_true ?_
    have hinf : R.inf' H (fun r => indicator (flags r)) = 1 :=
      Finset.inf'_eq_of_forall H _ fun r hr => by simp [indicator, h r hr]
    simp [hinf]

/-- The premise of the zero-sized-type check in `gather_layout`: an agreement
every rank enters with `false` cannot come back as success. -/
theorem collectiveValid_all_false (H : R.Nonempty) (flags : ι → Bool)
    (h : ∀ r ∈ R, flags r = false) : collectiveValid (R := R) H flags = false := by
  rw [Bool.eq_false_iff]
  intro htrue
  have hpos := collectiveValid_lt H flags htrue
  have hle := Finset.inf'_le (s := R) (fun t => indicator (flags t)) H.choose_spec
  have hflag : 0 < indicator (flags H.choose) := lt_of_lt_of_le hpos hle
  rw [h H.choose H.choose_spec] at hflag
  simp [indicator] at hflag

/-- A single rank that rejected its precondition makes the agreement fail, which
is what `agree_preflight`'s `peer_error` branch reports on the other ranks. -/
theorem collectiveValid_false_of_false (H : R.Nonempty) (flags : ι → Bool) (r : ι)
    (hr : r ∈ R) (hfalse : flags r = false) : collectiveValid (R := R) H flags = false := by
  rw [Bool.eq_false_iff]
  intro htrue
  have hpos := collectiveValid_lt H flags htrue
  have hle := Finset.inf'_le (s := R) (fun t => indicator (flags t)) hr
  have hflag : 0 < indicator (flags r) := lt_of_lt_of_le hpos hle
  rw [hfalse] at hflag
  simp [indicator] at hflag

/-- `agree_preflight`'s outcome. The error value differs per rank (`local.err()` or
`peer_error`); this model records only whether the call fails, since the choice
carries no cross-rank claim. -/
inductive Agreement (V : Type) where
  | success (value : V)
  | failure
  deriving DecidableEq

/-- `agree_preflight`: on agreement, this rank's own result; otherwise a failure
that every rank reports. -/
def agreePreflight (H : R.Nonempty) (results : ι → Option V) (self : ι) : Agreement V :=
  if collectiveValid (R := R) H fun r => (results r).isSome then
    match results self with
    | some value => .success value
    | none => .failure
  else .failure

/-- Agreement never reports success when this rank rejected its precondition, so
this rank's `Err` branch of `agree_preflight` and the `unreachable!` after a failed
agreement are sound. -/
theorem agreePreflight_failure (H : R.Nonempty) (results : ι → Option V) (self : ι)
    (h : ¬ ∀ r ∈ R, (results r).isSome) :
    agreePreflight (R := R) H results self = .failure := by
  have hvalid : collectiveValid (R := R) H (fun r => (results r).isSome) = false := by
    rw [Bool.eq_false_iff]
    intro htrue
    exact h ((collectiveValid_iff H _).1 htrue)
  unfold agreePreflight
  rw [hvalid]
  rfl

/-- A peer's failure is reported as failure on every rank, never as this rank's
value. This is the `peer_error` branch of `agree_preflight`. -/
theorem agreePreflight_peer_failure (H : R.Nonempty) (results : ι → Option V) (self : ι)
    (h : ∃ r ∈ R, results r = none) : agreePreflight (R := R) H results self = .failure := by
  refine agreePreflight_failure H results self ?_
  obtain ⟨r, hr, hnone⟩ := h
  intro hall
  have hsome := hall r hr
  rw [hnone] at hsome
  exact Bool.false_ne_true hsome

/-- On agreement every rank returns its own value. -/
theorem agreePreflight_success (H : R.Nonempty) (results : ι → Option V) (self : ι) (value : V)
    (hself : results self = some value) (h : ∀ r ∈ R, (results r).isSome) :
    agreePreflight (R := R) H results self = .success value := by
  have hvalid : collectiveValid (R := R) H (fun r => (results r).isSome) = true :=
    (collectiveValid_iff H _).2 h
  simp [agreePreflight, hvalid, hself]

def exceptToOption {Err alpha : Type} : Except Err alpha → Option alpha
  | .error _ => none
  | .ok value => some value

def eraseExceptError {Err alpha : Type} : Except Err alpha → Agreement alpha
  | .error _ => .failure
  | .ok value => .success value

private theorem exceptToOption_isSome {Err alpha : Type} (result : Except Err alpha) :
    (exceptToOption result).isSome = result.isOk := by
  cases result <;> rfl

theorem agreePreflightWithPeer_projects_to_agreement {k : Nat} [NeZero k]
    {Err alpha : Type} (peerError : Err) (localRes : Fin k → Except Err alpha)
    (rank : Fin k) :
    eraseExceptError (PencilSpec.Spec.Collectives.agreePreflightWithPeer
      Finset.univ peerError localRes rank) =
      agreePreflight (Finset.univ_nonempty (α := Fin k))
        (fun peer => exceptToOption (localRes peer)) rank := by
  classical
  by_cases hall : ∀ peer, (localRes peer).isOk = true
  · have hAll : ∀ peer ∈ Finset.univ, (localRes peer).isOk = true :=
      fun peer _ => hall peer
    have hvalid : collectiveValid (Finset.univ_nonempty (α := Fin k))
        (fun peer => (exceptToOption (localRes peer)).isSome) = true := by
      apply (collectiveValid_iff _ _).2
      intro peer _
      rw [exceptToOption_isSome]
      exact hall peer
    cases hresult : localRes rank with
    | error error =>
      have hself := hall rank
      rw [hresult] at hself
      simp [Except.isOk, Except.toBool] at hself
    | ok value =>
      unfold PencilSpec.Spec.Collectives.agreePreflightWithPeer
      rw [ite_eq_left hAll]
      unfold eraseExceptError agreePreflight
      rw [hvalid]
      simp [hresult, exceptToOption]
  · have hnotAll : ¬ ∀ peer ∈ Finset.univ, (localRes peer).isOk = true := by
      intro h
      apply hall
      intro peer
      exact h peer (Finset.mem_univ peer)
    have hvalid : collectiveValid (Finset.univ_nonempty (α := Fin k))
        (fun peer => (exceptToOption (localRes peer)).isSome) = false := by
      cases hflag : collectiveValid (Finset.univ_nonempty (α := Fin k))
          (fun peer => (exceptToOption (localRes peer)).isSome) with
      | false => rfl
      | true =>
        have hAllOptions := (collectiveValid_iff _ _).mp hflag
        have hAllLocal : ∀ peer, (localRes peer).isOk = true := by
          intro peer
          rw [← exceptToOption_isSome]
          exact hAllOptions peer (Finset.mem_univ peer)
        exact False.elim (hall hAllLocal)
    unfold PencilSpec.Spec.Collectives.agreePreflightWithPeer
    rw [ite_eq_right hnotAll]
    unfold eraseExceptError agreePreflight
    rw [hvalid]
    cases localRes rank <;> rfl

/-- "Every rank is ready" is not "every rank agrees on a length": two ranks can
both pass their local precondition, so `collective_valid` reports success, while
the descriptor lengths they are about to send differ. Nothing in the primitive
can see that difference. Each variable-length call needs a separate reason
its counts match. -/
theorem ready_is_length_blind :
    ∃ (flags : Fin 2 → Bool) (len : Fin 2 → ℕ),
      collectiveValid (R := (Finset.univ : Finset (Fin 2))) Finset.univ_nonempty flags = true ∧
      ∃ r s, len r ≠ len s :=
  ⟨fun _ => true, fun r => (r : ℕ) + 1,
    (collectiveValid_iff Finset.univ_nonempty _).2 fun _ _ => rfl,
    ⟨0, 1, by decide⟩⟩

/-! ## Negative examples -/

/-- The plain-MAX design the crate did not choose cannot detect a two-rank
mismatch: ranks holding `1` and `2` both reduce to `2`, so comparing a plain
maximum with itself accepts them, while the complemented maximum pins their
minimum at `1`. -/
theorem plainMax_misses_mismatch :
    let word : Fin 2 → Fin 1 → ℕ := fun r _ => if (r : ℕ) = 0 then 1 else 2
    ((Finset.univ : Finset (Fin 2)).sup' Finset.univ_nonempty (fun r => word r 0) = 2
        ∧ complement 64 ((Finset.univ : Finset (Fin 2)).sup' Finset.univ_nonempty
            (fun r => complement 64 (word r 0))) = 1
        ∧ ¬ ∀ r ∈ (Finset.univ : Finset (Fin 2)), ∀ s ∈ (Finset.univ : Finset (Fin 2)),
            word r = word s) := by
  refine ⟨by decide, by decide, ?_⟩
  intro h
  have hfun := congrFun (h 0 (Finset.mem_univ _) 1 (Finset.mem_univ _)) 0
  simp at hfun

/-- Dropping the word bound breaks the complement: `5` is not a `1`-bit word, and
complementing it twice does not return it. Every theorem above carries the bound
for this reason. -/
theorem complement_needs_word_bound : complement 1 (complement 1 5) ≠ 5 := by decide

/-! ## Refinement to `PencilSpec.Spec.Collectives` -/

/-- `headerAgrees` satisfies the first-principles `CollectiveAgree` contract. -/
theorem headerAgrees_refines_collectiveAgree (H : R.Nonempty) (k : ℕ)
    (word : ι → Fin k → ℕ) [Decidable (headerAgrees H k word)] :
    PencilSpec.Spec.Collectives.CollectiveAgree R word
      (decide (headerAgrees H k word)) := by
  rw [PencilSpec.Spec.Collectives.CollectiveAgree, decide_eq_true_eq]
  exact agreeHeader_iff_all_eq H k word

/-- `agreeWords` satisfies the first-principles `CollectiveAgree` contract. -/
theorem agreeWords_refines_collectiveAgree (H : R.Nonempty) {n : ℕ} (CHUNK : ℕ)
    (hCHUNK : 0 < CHUNK) (word : ι → Fin n → ℕ) [Decidable (agreeWords H CHUNK word)] :
    PencilSpec.Spec.Collectives.CollectiveAgree R word
      (decide (agreeWords H CHUNK word)) := by
  rw [PencilSpec.Spec.Collectives.CollectiveAgree, decide_eq_true_eq]
  exact (agreeWords_iff_all_eq H CHUNK hCHUNK word).trans
    ⟨fun h r₁ hr₁ r₂ hr₂ => funext (h r₁ hr₁ r₂ hr₂),
     fun h r₁ hr₁ r₂ hr₂ i => congrFun (h r₁ hr₁ r₂ hr₂) i⟩

/-- `collectiveValid` satisfies the first-principles `CollectiveAllValid` contract. -/
theorem collectiveValid_refines_collectiveAllValid (H : R.Nonempty) (flags : ι → Bool) :
    PencilSpec.Spec.Collectives.CollectiveAllValid R flags (collectiveValid H flags) :=
  collectiveValid_iff H flags

/-! ## P2P final-chunk agreement

With the same nonempty descriptor length on every rank, all full prefix
chunks precede one final MAX. The two additional lanes reduce failure bits,
not equality flags: all ranks failing is still a failure. -/

def flagPass (H : R.Nonempty) (ok : ι → Bool) : Bool :=
  decide ((R.sup' H fun r => indicator (!ok r)) = 0)

theorem flagPass_eq (H : R.Nonempty) (ok : ι → Bool) :
    flagPass H ok = collectiveValid H ok := by
  apply Bool.eq_iff_iff.mpr
  rw [collectiveValid_iff, flagPass, decide_eq_true_eq]
  constructor
  · intro zero r hr
    have le := Finset.le_sup' (fun i => indicator (!ok i)) hr
    rw [zero] at le
    cases h : ok r <;> simp [h, indicator] at le ⊢
  · intro h
    exact Finset.sup'_eq_of_forall H _ fun r hr => by simp [indicator, h r hr]

theorem flagPass_eq_collectiveAllValid {k : Nat} [NeZero k] (flags : Fin k → Bool) :
    flagPass (Finset.univ_nonempty (α := Fin k)) flags = true ↔
      CollectiveAllValid Finset.univ flags true := by
  rw [flagPass_eq]
  constructor
  · intro h
    constructor
    · intro _ r hr
      exact (collectiveValid_iff _ _).mp h r hr
    · intro _
      rfl
  · intro h
    apply (collectiveValid_iff _ _).mpr
    intro r hr
    exact (h.mp rfl) r hr

theorem flagPass_false_of_collectiveAllValid_false {k : Nat} [NeZero k]
    (flags : Fin k → Bool)
    (h : CollectiveAllValid Finset.univ flags false) :
    flagPass (Finset.univ_nonempty (α := Fin k)) flags = false := by
  cases hp : flagPass (Finset.univ_nonempty (α := Fin k)) flags with
  | false => rfl
  | true =>
    have hvalid := (flagPass_eq_collectiveAllValid flags).mp hp
    exact Bool.noConfusion (h.mpr (hvalid.mp rfl))

private theorem collectiveAllValid_true_or_false {k : Nat} (flags : Fin k → Bool) :
    CollectiveAllValid Finset.univ flags true ∨ CollectiveAllValid Finset.univ flags false := by
  classical
  by_cases hall : ∀ r, flags r = true
  · left
    constructor
    · intro _ r _
      exact hall r
    · intro _
      rfl
  · right
    constructor
    · intro h
      cases h
    · intro h
      exact False.elim (hall fun r => h r (Finset.mem_univ r))

theorem asymmetricPreflight_all_ok_or_all_err {k : Nat} {Err alpha : Type}
    {peerError : Err} {localRes : Fin k → Except Err alpha}
    {agreed : Fin k → Except Err alpha}
    (h : PencilSpec.Spec.Collectives.AsymmetricPreflightContract peerError localRes agreed) :
    (∀ r, (agreed r).isOk = true) ∨ (∀ r, (agreed r).isOk = false) := by
  classical
  by_cases hall : ∀ r, (localRes r).isOk = true
  · left
    have hvalid : CollectiveAllValid Finset.univ (fun r => (localRes r).isOk) true := by
      constructor
      · intro _ r _
        exact hall r
      · intro _
        rfl
    intro r
    rw [h.1 hvalid r]
    exact hall r
  · right
    have hinvalid : CollectiveAllValid Finset.univ (fun r => (localRes r).isOk) false := by
      constructor
      · intro h
        cases h
      · intro h
        exact False.elim (hall fun r => h r (Finset.mem_univ r))
    intro r
    rw [h.2 hinvalid r]
    cases localRes r <;> rfl

theorem collectivePreflight_all_ok_or_all_err {k : Nat} {Hdr Desc Err alpha : Type}
    {mismatchError preparationError peerError : Err}
    {header : Fin k → Hdr} {descReady : Fin k → Bool} {desc : Fin k → Desc}
    {localRes agreed : Fin k → Except Err alpha}
    (h : PencilSpec.Spec.Collectives.CollectivePreflightContract mismatchError
      preparationError peerError header descReady desc localRes agreed) :
    (∀ r, (agreed r).isOk = true) ∨ (∀ r, (agreed r).isOk = false) := by
  classical
  rcases h with ⟨hHeader, hReady, hDesc, hPreflight⟩
  by_cases hheader : CollectiveAgree Finset.univ header true
  · rcases collectiveAllValid_true_or_false descReady with hready | hready
    · by_cases hdesc : CollectiveAgree Finset.univ desc true
      · exact asymmetricPreflight_all_ok_or_all_err (hPreflight hheader hready hdesc)
      · right
        intro r
        rw [hDesc hheader hready hdesc r]
        rfl
    · right
      intro r
      rw [hReady hheader hready r]
      rfl
  · right
    intro r
    rw [hHeader hheader r]
    rfl

theorem asymmetricCollective_uniform_ok {k : Nat} {Err beta : Type}
    {agreed : Fin k → Except Err Unit} {answer : beta}
    {result : Fin k → Except Err beta}
    (h : (∀ r s, (agreed r).isOk = (agreed s).isOk) ∧
      ∀ r, result r = (agreed r).map (fun _ => answer)) :
    (∀ r s, (result r).isOk = (result s).isOk) ∧
      (∀ r, (agreed r).isOk = true → result r = .ok answer) := by
  constructor
  · intro r s
    have hstatus := h.1 r s
    rw [h.2 r, h.2 s]
    cases hr : agreed r <;> cases hs : agreed s <;>
      simp [Except.isOk, Except.toBool, Except.map, hr, hs] at hstatus ⊢
  · intro r hok
    rw [h.2 r]
    cases hresult : agreed r with
    | error error => simp [Except.isOk, Except.toBool, hresult] at hok
    | ok value => rfl

theorem collectivePreflight_reduces_to_uniform {k : Nat} {Err beta : Type}
    {preflight : Except Err Unit} {answer : beta}
    {agreed : Fin k → Except Err Unit} {result : Fin k → Except Err beta}
    (h : ∀ r, result r = (agreed r).map (fun _ => answer))
    (huniform : ∀ r, agreed r = preflight) :
    ∀ r, result r = preflight.map (fun _ => answer) := by
  intro r
  rw [h r, huniform r]

def p2pReservationResult {k : Nat} {Err alpha : Type}
    (localReserveError : Err) (localRes : Fin k → Except Err alpha)
    (reserved : Fin k → Bool) : Fin k → Except Err alpha := fun r =>
  match localRes r with
  | .error e => .error e
  | .ok v => if reserved r then .ok v else .error localReserveError

noncomputable def p2pFlagPassOutcome {k : Nat} [NeZero k] {Hdr Desc Err alpha : Type} [DecidableEq Hdr]
    [DecidableEq Desc] (mismatchError preparationError localReserveError peerError : Err)
    (header : Fin k → Hdr) (descReady : Fin k → Bool) (desc : Fin k → Desc)
    (localRes : Fin k → Except Err alpha) (reserved : Fin k → Bool) :
    Fin k → Except Err alpha := by
  classical
  exact fun r =>
    if CollectiveAgree Finset.univ header true then
      if CollectiveAllValid Finset.univ descReady true then
        if CollectiveAgree Finset.univ desc true then
          if flagPass (Finset.univ_nonempty (α := Fin k)) (fun s => (localRes s).isOk) then
            if flagPass (Finset.univ_nonempty (α := Fin k))
                (fun s => (localRes s).isOk && reserved s) then
              p2pReservationResult localReserveError localRes reserved r
            else match p2pReservationResult localReserveError localRes reserved r with
              | .error e => .error e
              | .ok _ => .error peerError
          else agreePreflightWithPeer Finset.univ peerError localRes r
        else .error mismatchError
      else .error preparationError
    else .error mismatchError

theorem p2p_flagPass_refines_p2pExecutionPreflight {k : Nat} [NeZero k]
    {Hdr Desc Err alpha : Type} [DecidableEq Hdr] [DecidableEq Desc]
    (mismatchError preparationError localReserveError peerError : Err)
    (header : Fin k → Hdr) (descReady : Fin k → Bool) (desc : Fin k → Desc)
    (localRes : Fin k → Except Err alpha) (reserved : Fin k → Bool) :
    PencilSpec.Spec.Collectives.P2pExecutionPreflightContract mismatchError preparationError
      localReserveError peerError header descReady desc localRes reserved
      (p2pFlagPassOutcome mismatchError preparationError localReserveError peerError
        header descReady desc localRes reserved) := by
  classical
  unfold PencilSpec.Spec.Collectives.P2pExecutionPreflightContract
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hheader r
    simp [p2pFlagPassOutcome, hheader]
  · intro hheader hready r
    have hreadyNot : ¬ CollectiveAllValid Finset.univ descReady true := by
      intro hall
      exact Bool.noConfusion (hready.mpr (hall.mp rfl))
    simp [p2pFlagPassOutcome, hheader, hreadyNot]
  · intro hheader hready hdesc r
    simp [p2pFlagPassOutcome, hheader, hready, hdesc]
  · intro hheader hready hdesc hlocal
    have hflag := flagPass_false_of_collectiveAllValid_false
      (fun s => (localRes s).isOk) hlocal
    change PencilSpec.Spec.Collectives.AsymmetricPreflightContract peerError localRes
      (p2pFlagPassOutcome mismatchError preparationError localReserveError peerError
        header descReady desc localRes reserved)
    rw [show p2pFlagPassOutcome mismatchError preparationError localReserveError peerError
        header descReady desc localRes reserved =
        (fun r => agreePreflightWithPeer Finset.univ peerError localRes r) by
          funext r
          simp [p2pFlagPassOutcome, hheader, hready, hdesc, hflag]]
    exact PencilSpec.Spec.Collectives.agreePreflightWithPeer_satisfies_contract peerError localRes
  · intro hheader hready hdesc hlocal
    have hflag : flagPass (Finset.univ_nonempty (α := Fin k))
        (fun s => (localRes s).isOk) = true :=
      (flagPass_eq_collectiveAllValid (fun s => (localRes s).isOk)).mpr hlocal
    let stage4 := p2pReservationResult localReserveError localRes reserved
    have hstageOk : ∀ s, (stage4 s).isOk = ((localRes s).isOk && reserved s) := by
      intro s
      cases hres : localRes s <;> cases hreserved : reserved s <;>
        simp [stage4, p2pReservationResult, hres, hreserved, Except.isOk, Except.toBool]
    have hstageAgreement :
        (fun r => if flagPass (Finset.univ_nonempty (α := Fin k))
            (fun s => (localRes s).isOk && reserved s) then stage4 r
          else match stage4 r with
            | .error e => .error e
            | .ok _ => .error peerError) =
          (fun r => agreePreflightWithPeer Finset.univ peerError stage4 r) := by
      funext r
      have hflags : (fun s => (localRes s).isOk && reserved s) =
          (fun s => (stage4 s).isOk) := by
        funext s
        exact (hstageOk s).symm
      rw [hflags]
      unfold agreePreflightWithPeer
      cases hpass : flagPass (Finset.univ_nonempty (α := Fin k))
          (fun s => (stage4 s).isOk) with
      | true =>
        have hvalid := (flagPass_eq_collectiveAllValid (fun s => (stage4 s).isOk)).mp hpass
        have hall : ∀ s, (stage4 s).isOk = true :=
          fun s => hvalid.mp rfl s (Finset.mem_univ s)
        simp [hall]
      | false =>
        have hnot : ¬ ∀ s, (stage4 s).isOk = true := by
          intro hall
          have hvalid : CollectiveAllValid Finset.univ (fun s => (stage4 s).isOk) true := by
            constructor
            · intro _ t _
              exact hall t
            · intro _
              rfl
          have htrue := (flagPass_eq_collectiveAllValid (fun s => (stage4 s).isOk)).mpr hvalid
          rw [hpass] at htrue
          cases htrue
        simp [hnot]
        rfl
    change PencilSpec.Spec.Collectives.AsymmetricPreflightContract peerError stage4
      (p2pFlagPassOutcome mismatchError preparationError localReserveError peerError
        header descReady desc localRes reserved)
    rw [show p2pFlagPassOutcome mismatchError preparationError localReserveError peerError
        header descReady desc localRes reserved =
        (fun r => if flagPass (Finset.univ_nonempty (α := Fin k))
            (fun s => (localRes s).isOk && reserved s) then stage4 r
          else match stage4 r with
            | .error e => .error e
            | .ok _ => .error peerError) by
          funext r
          simp [p2pFlagPassOutcome, hheader, hready, hdesc, hflag, stage4]]
    rw [hstageAgreement]
    exact PencilSpec.Spec.Collectives.agreePreflightWithPeer_satisfies_contract peerError stage4

def pairedChunks (H : R.Nonempty) {n : ℕ} (word : ι → Fin n → ℕ) : Prop :=
  ∀ s ∈ chunkTrace 64 n, ∀ i ∈ s,
    complement 64 (R.sup' H fun r => complement 64 (word r i)) = R.sup' H fun r => word r i

theorem pairedChunks_eq (H : R.Nonempty) {n : ℕ} (word : ι → Fin n → ℕ)
    (bound : ∀ r ∈ R, ∀ i, word r i < 2 ^ 64) :
    pairedChunks H word ↔ ∀ r ∈ R, ∀ t ∈ R, word r = word t := by
  have eq : pairedChunks H word ↔ agreeWords H 64 word := by
    unfold pairedChunks agreeWords chunkAgrees
    refine forall_congr' fun s => forall_congr' fun _ => forall_congr' fun i => forall_congr' fun _ => ?_
    rw [complement_max_eq_min 64 H (fun r => word r i) (fun r hr => bound r hr i)]
  rw [eq, agreeWords_iff_all_eq H 64 (by decide)]
  exact forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ =>
    forall_congr' fun _ => funext_iff.symm

/-- The last reduction contains all remaining words, even when the last chunk
is full. Its payload length including the two flags is in `[4,130]`. -/
theorem tail_shape (n : ℕ) (h : 0 < n) :
    let pre := (n - 1) / 64 * 64
    let tail := n - pre
    pre + tail = n ∧ 1 ≤ tail ∧ tail ≤ 64 ∧
    (chunkTrace 64 n).length = pre / 64 + 1 ∧
    ∀ i : Fin n, (i.val < pre ↔ i.val / 64 < pre / 64) ∧
      (pre ≤ i.val ↔ i ∈ chunkSet 64 n (pre / 64)) := by
  simp only [chunkTrace_length, chunkCount, mem_chunkSet]
  refine ⟨by omega, by omega, by omega, by omega, fun i => ?_⟩
  omega

end PencilSpec.Algorithm.Preflight
