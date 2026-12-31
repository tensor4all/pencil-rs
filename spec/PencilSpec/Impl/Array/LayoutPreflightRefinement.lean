import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.Layout.Descriptor

/-!
# Layout preflight protocol composed under `MpiSemantics`

Refines the four collective protocol definitions of `Algorithm.Array.LayoutPreflight`:
- `reductionsEqual_final`: `collective_descriptor`'s `MPI_Allreduce(MIN/MAX, u32, len)` followed by
  `PreflightKernel.slices_equal_u32`.
- `collectiveDescriptor_final`: `descriptor_ready`, `agree_preflight` (`gate_word` ->
  `MPI_Allreduce(MIN, i32, 1)` -> `gate_outcome`), and on `Proceed` the `u32` MIN/MAX reductions
  with `slices_equal_u32`.
- `agreeDescriptor_final`: `descriptor_header` -> `agree_header` (`expand_for_max` ->
  `MPI_Allreduce(MAX, u64, 10)` -> `paired_max_agrees`), then on agreement `collectiveDescriptor`.
- `prepareLayout_final`: `layout_descriptor_len` -> `agree_descriptor` (with
  `fill_layout_descriptor` on the agreed-header branch) -> `global_count` -> `agree_preflight`.
-/

namespace PencilSpec.Impl.Array.LayoutPreflightRefinement

open Aeneas Aeneas.Std Result ControlFlow
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.Layout.Descriptor

variable {k : ℕ} [NeZero k]

/-- The integers an `MPI_UINT32_T` buffer carries. -/
def wireU32 (s : Slice Std.U32) : List ℤ := s.val.map fun x => (x.val : ℤ)

lemma wireU32_length (s : Slice Std.U32) : (wireU32 s).length = s.length := by
  simp [wireU32, Slice.length]

lemma wireU32_getD (s : Slice Std.U32) (i : ℕ) : (wireU32 s).getD i 0 = ((s.val[i]!).val : ℤ) := by
  unfold wireU32
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
  cases s.val[i]? <;> rfl

private lemma u32_or_xor_eq_zero_iff (d x y : Std.U32) :
    (d ||| (x ^^^ y)) = 0#u32 ↔ d = 0#u32 ∧ x = y := by
  have hb (a b : Std.U32) : a = b ↔ a.bv = b.bv :=
    ⟨fun h => by rw [h], fun h => UScalar.eq_of_val_eq (by rw [← UScalar.bv_toNat, ← UScalar.bv_toNat]; exact congrArg BitVec.toNat h)⟩
  simp only [hb, UScalar.bv_or, UScalar.bv_xor]
  change (d.bv ||| (x.bv ^^^ y.bv)) = 0#32 ↔ d.bv = 0#32 ∧ x.bv = y.bv
  rw [BitVec.or_eq_zero_iff, BitVec.xor_eq_zero_iff]

private lemma slices_equal_u32_loop_spec (left right : Slice Std.U32)
    (hlen : left.length = right.length) :
    slices_equal_u32_loop left right 0#u32 0#usize ⦃ d =>
      (d = 0#u32) ↔ ∀ j < left.length, left.val[j]! = right.val[j]! ⦄ := by
  wp_slice_loop' slices_equal_u32_loop body slices_equal_u32_loop.body
    measure (fun st : Std.U32 × Std.Usize => left.length - st.2.val)
    inv (fun st : Std.U32 × Std.Usize => st.2.val ≤ left.length ∧
      ((st.1 = 0#u32) ↔ ∀ t < st.2.val, left.val[t]! = right.val[t]!))
    as st ⟨hj, hpre⟩ if hlt' | hge
  · wp_idx left st.2 as x rfl
    wp_idx right st.2 as y rfl
    have hjr : st.2.val < right.val.length := by simp only [Slice.length] at hlen hlt' ⊢; omega
    rw [getElem_eq_getElem! _ _ hlt', getElem_eq_getElem! _ _ hjr]
    simp only [lift, bind_ok]
    have := slice_len_le_max left
    wp_add_one st.2 as j1 hj1
    wp_ok
    refine ⟨⟨by omega, ?_⟩, by omega⟩
    rw [u32_or_xor_eq_zero_iff, hpre]
    constructor
    · rintro ⟨hall, heq⟩ t ht
      rcases Nat.lt_succ_iff_lt_or_eq.mp (hj1 ▸ ht) with ht | rfl
      · exact hall t ht
      · exact heq
    · intro hall
      exact ⟨fun t ht => hall t (by omega), hall st.2.val (by omega)⟩
  · wp_ok
    have hlen_eq : st.2.val = left.length := by omega
    simpa [hlen_eq] using hpre
  · exact ⟨Nat.zero_le _, by simp⟩

/-- `slices_equal_u32` decides lane-wise equality of two `u32` slices. -/
theorem slices_equal_u32_spec (left right : Slice Std.U32) :
    slices_equal_u32 left right = ok (decide (left.val = right.val)) := by
  unfold slices_equal_u32
  by_cases hlen : left.length = right.length
  · have hbne : (Slice.len left != Slice.len right) = false := by
      rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq hlen
    simp only [hbne, Bool.false_eq_true, ↓reduceIte]
    obtain ⟨d, hd, hdp⟩ := wp_spec_to_exists (slices_equal_u32_loop_spec left right hlen)
    rw [hd, bind_ok]; congr 1
    apply decide_eq_decide.mpr
    rw [hdp]
    constructor
    · intro h
      apply List.ext_getElem hlen
      intro i hi hi'
      have := h i hi
      rwa [← getElem_eq_getElem! _ _ hi, ← getElem_eq_getElem! _ _ hi'] at this
    · intro h j hj; rw [h]
  · have hbne : (Slice.len left != Slice.len right) = true := by
      rw [bne_iff_ne]; intro h; exact hlen (congrArg UScalar.val h)
    simp only [hbne, ↓reduceIte]
    congr 1
    symm
    rw [decide_eq_false_iff_not]
    exact fun h => hlen (congrArg List.length h)

/-- **`LayoutPreflight.reductionsEqual`** (`collective_descriptor`): on equal-length `u32` buffers
reduced by `MPI_Allreduce(MIN)` and `MPI_Allreduce(MAX)`, `slices_equal_u32` decides
`reductionsEqual`. -/
theorem reductionsEqual_final (sem : MpiSemantics k) (len : ℕ) (send : Fin k → Slice Std.U32)
    (hlen : ∀ s, (send s).length = len) (r : Fin k) :
    ∀ (minimum maximum : Slice Std.U32),
      wireU32 minimum = sem.allreduceMin (fun s => wireU32 (send s)) r →
      wireU32 maximum = sem.allreduceMax (fun s => wireU32 (send s)) r →
      slices_equal_u32 minimum maximum =
        ok (decide (reductionsEqual (fun s => hvals (send s)) len)) := by
  intro minimum maximum hmin hmax
  have hwlen : ∀ s, (wireU32 (send s)).length = len := fun s => by rw [wireU32_length, hlen s]
  rw [sem.allreduceMin_lanes len _ hwlen] at hmin
  rw [sem.allreduceMax_lanes len _ hwlen] at hmax
  have hminLen : minimum.length = len := by
    have := congrArg List.length hmin
    rwa [wireU32_length, List.length_ofFn] at this
  have hmaxLen : maximum.length = len := by
    have := congrArg List.length hmax
    rwa [wireU32_length, List.length_ofFn] at this
  rw [slices_equal_u32_spec]
  congr 1
  apply decide_eq_decide.mpr
  have hlane : ∀ j (hj : j < len),
      ((minimum.val[j]!).val : ℤ) =
        ((univ.inf' univ_nonempty fun s => (hvals (send s)).getD j 0 : ℕ) : ℤ) ∧
      ((maximum.val[j]!).val : ℤ) =
        ((univ.sup' univ_nonempty fun s => (hvals (send s)).getD j 0 : ℕ) : ℤ) := by
    intro j hj
    have hfun : (fun s => (((send s).val[j]!).val : ℤ)) =
        fun s => (((hvals (send s)).getD j 0 : ℕ) : ℤ) := by
      funext s
      have hjs : j < (send s).val.length := by simpa [Slice.length, hlen s] using hj
      simp only [hvals, List.getD, List.getElem?_map, List.getElem?_eq_getElem hjs,
        Option.map_some, Option.getD_some, ← getElem_eq_getElem! _ _ hjs]
    have h1 := congrArg (fun l => l.getD j 0) hmin
    have h2 := congrArg (fun l => l.getD j 0) hmax
    simp only [wireU32_getD] at h1 h2
    rw [h1, List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hj, Option.getD_some,
      Fin.val_mk, hfun, inf'_cast]
    rw [h2, List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hj, Option.getD_some,
      Fin.val_mk, hfun, sup'_cast]
    exact ⟨rfl, rfl⟩
  constructor
  · intro heq j hj
    have ⟨h1, h2⟩ := hlane j hj
    have hv : ((minimum.val[j]!).val : ℤ) = ((maximum.val[j]!).val : ℤ) := by rw [heq]
    rw [h1, h2] at hv
    exact Nat.cast_inj.mp hv
  · intro hred
    apply List.ext_getElem (hminLen.trans hmaxLen.symm)
    intro j hj1 hj2
    have hj : j < len := hminLen ▸ hj1
    have ⟨h1, h2⟩ := hlane j hj
    apply UScalar.eq_of_val_eq
    have hv : ((minimum.val[j]!).val : ℤ) = ((maximum.val[j]!).val : ℤ) := by
      rw [h1, h2, hred j hj]
    rw [getElem_eq_getElem! _ _ hj1, getElem_eq_getElem! _ _ hj2]
    exact Nat.cast_inj.mp hv

/-- **`LayoutPreflight.collectiveDescriptor`** (`collective_descriptor`):
each rank checks `descriptor_ready` on its built descriptor (when present) and reserves the two
reduction buffers, agrees readiness via `gate_word` -> `MPI_Allreduce(MIN, i32, 1)` ->
`gate_outcome` (returning `PreparationFailed` before any `u32` reduction if any rank failed), and
on `Proceed` reduces the descriptor via `MPI_Allreduce(MIN/MAX, u32)` and decides agreement with
`slices_equal_u32`. -/
theorem collectiveDescriptor_final (sem : MpiSemantics k)
    (expected : Fin k → Option Std.Usize) (payload : Fin k → List ℕ)
    (built : Fin k → Option (Slice Std.U32))
    (hbuilt : ∀ s words, built s = some words → hvals words = payload s)
    (zeros : Fin k → Bool)
    (heqlen : (∀ s, descriptorReady ((expected s).map (·.val)) (payload s)
        ((built s).isSome && zeros s) = true) → ∀ s t, (payload s).length = (payload t).length)
    (r : Fin k) :
    let ready := fun s => descriptorReady ((expected s).map (·.val)) (payload s)
      ((built s).isSome && zeros s)
    (∀ s, match built s with
      | none => ready s = false
      | some words => ∃ rd, descriptor_ready (Slice.len words) (expected s) = ok rd ∧
          ready s = (rd && zeros s)) ∧
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (ready s) = ok (word s)) ∧
      ∀ reducedGate : Std.I32,
        [reducedGate.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ go, gate_outcome (ready r) reducedGate = ok go ∧
          match go with
          | .LocalFailed | .PeerFailed =>
            collectiveDescriptor ready payload r = .error .preparationFailed
          | .Proceed =>
            ∃ (send : Fin k → Slice Std.U32),
              (∀ s, built s = some (send s) ∧ (send s).length = (payload r).length) ∧
              ∀ (minimum maximum : Slice Std.U32),
                wireU32 minimum = sem.allreduceMin (fun s => wireU32 (send s)) r →
                wireU32 maximum = sem.allreduceMax (fun s => wireU32 (send s)) r →
                ∃ eq, slices_equal_u32 minimum maximum = ok eq ∧
                  collectiveDescriptor ready payload r =
                    if eq then .ok () else .error .descriptorMismatch := by
  intro ready
  have hready : ∀ s, match built s with
      | none => ready s = false
      | some words => ∃ rd, descriptor_ready (Slice.len words) (expected s) = ok rd ∧
          ready s = (rd && zeros s) := by
    intro s
    cases hb : built s with
    | none =>
      have := descriptor_ready_final none (expected s) (payload s) (fun _ h => by cases h) (zeros s)
      simpa [ready, hb] using this
    | some words =>
      have hlen : (Slice.len words).val = (payload s).length := by
        rw [Slice.len_val, ← hbuilt s words hb]; simp [hvals, Slice.length]
      have := descriptor_ready_final (some (Slice.len words)) (expected s) (payload s)
        (fun w hw => by cases hw; exact hlen) (zeros s)
      simpa [ready, hb] using this
  obtain ⟨word, hword, hgate⟩ := gate_composed sem ready r
  refine ⟨hready, word, hword, fun reducedGate hredGate => ⟨_, hgate reducedGate hredGate, ?_⟩⟩
  by_cases hcv : collectiveValid (R := univ) univ_nonempty ready = true
  · simp only [hcv, ↓reduceIte]
    have hall : ∀ s, ready s = true := fun s =>
      (collectiveValid_iff univ_nonempty ready).mp hcv s (mem_univ s)
    have hsome : ∀ s, ∃ w, built s = some w ∧ w.length = (payload r).length := by
      intro s
      cases hb : built s with
      | none =>
        have h1 := hready s
        rw [hb] at h1
        exact absurd (hall s) (by simp [h1])
      | some w =>
        refine ⟨w, rfl, ?_⟩
        have h1 : w.length = (payload s).length := by
          rw [← hbuilt s w hb]; simp [hvals, Slice.length]
        exact h1.trans (heqlen hall s r)
    choose send hsend using hsome
    refine ⟨send, hsend, fun minimum maximum hmin hmax => ?_⟩
    have hredEq := reductionsEqual_final sem (payload r).length send (fun s => (hsend s).2) r
      minimum maximum hmin hmax
    have hpay : (fun s => hvals (send s)) = payload := funext fun s => hbuilt s (send s) (hsend s).1
    rw [hpay] at hredEq
    refine ⟨_, hredEq, ?_⟩
    unfold collectiveDescriptor agree
    have hisOk : (fun s => (if ready s then Except.ok (payload s)
        else .error Error.preparationFailed).isOk) = ready := by
      funext s; cases ready s <;> rfl
    simp only [hisOk, hcv, hall r, ↓reduceIte, Except.bind]
    by_cases hre : reductionsEqual payload (payload r).length <;> simp [hre]
  · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
    have herr : collectiveDescriptor ready payload r = .error .preparationFailed := by
      unfold collectiveDescriptor agree
      have hisOk : (fun s => (if ready s then Except.ok (payload s)
          else .error Error.preparationFailed).isOk) = ready := by
        funext s; cases ready s <;> rfl
      simp only [hisOk, Bool.eq_false_iff.mpr hcv, Bool.false_eq_true, ↓reduceIte]
      cases ready r <;> rfl
    cases ready r <;> exact herr

/-- **`LayoutPreflight.agreeDescriptor`** (`agree_descriptor`):
each rank builds its 5-word header with `descriptor_header`, expands it with `expand_for_max`,
runs `MPI_Allreduce(MAX, u64, 10)` and checks `paired_max_agrees`. Mismatch returns
`CollectiveDescriptorMismatch` before building the descriptor or entering `collective_descriptor`;
agreement proceeds into `collectiveDescriptor_final` (`descriptor_ready`, readiness gate, and on
`Proceed` the `u32` MIN/MAX reductions with `slices_equal_u32`). -/
theorem agreeDescriptor_final (sem : MpiSemantics k)
    (operation : Fin k → Std.U64) (n m : Fin k → Std.Usize)
    (expected : Fin k → Option Std.Usize) (paired : Fin k → Slice Std.U64)
    (hpaired : ∀ s, (paired s).length = 10)
    (payload : Fin k → List ℕ) (zeros : Fin k → Bool)
    (built : Fin k → Option (Slice Std.U32))
    (hbuilt : ∀ s words, built s = some words → hvals words = payload s) (r : Fin k) :
    let headerFn := fun s => ![4, (operation s).val, (n s).val, (m s).val,
      ((expected s).map (·.val)).getD (2 ^ 64 - 1)]
    let ready := fun s => descriptorReady ((expected s).map (·.val)) (payload s)
      ((built s).isSome && zeros s)
    ∃ (hdr : Fin k → Std.Array Std.U64 5#usize) (sent : Fin k → Slice Std.U64),
      (∀ s, descriptor_header (operation s) (n s) (m s) (expected s) = ok (hdr s) ∧
        expand_for_max (Array.to_slice (hdr s)) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ reducedHdr : Slice Std.U64,
        wire reducedHdr = sem.allreduceMax (fun s => wire (sent s)) r →
        ∃ hdrOk, paired_max_agrees reducedHdr 5#usize = ok (.Ok hdrOk) ∧
          match hdrOk with
          | false => agreeDescriptor headerFn ready payload r = .error .descriptorMismatch
          | true =>
            (∀ s, match built s with
              | none => ready s = false
              | some words => ∃ rd, descriptor_ready (Slice.len words) (expected s) = ok rd ∧
                  ready s = (rd && zeros s)) ∧
            ∃ word : Fin k → Std.I32, (∀ s, gate_word (ready s) = ok (word s)) ∧
              ∀ reducedGate : Std.I32,
                [reducedGate.val] = sem.allreduceMin (fun s => [(word s).val]) r →
                ∃ go, gate_outcome (ready r) reducedGate = ok go ∧
                  match go with
                  | .LocalFailed | .PeerFailed =>
                    agreeDescriptor headerFn ready payload r = .error .preparationFailed
                  | .Proceed =>
                    ∃ (send : Fin k → Slice Std.U32),
                      (∀ s, built s = some (send s) ∧ (send s).length = (payload r).length) ∧
                      ∀ (minimum maximum : Slice Std.U32),
                        wireU32 minimum = sem.allreduceMin (fun s => wireU32 (send s)) r →
                        wireU32 maximum = sem.allreduceMax (fun s => wireU32 (send s)) r →
                        ∃ eq, slices_equal_u32 minimum maximum = ok eq ∧
                          agreeDescriptor headerFn ready payload r =
                            if eq then .ok () else .error .descriptorMismatch := by
  intro headerFn ready
  have hhdr : ∀ s, ∃ h : Std.Array Std.U64 5#usize,
      descriptor_header (operation s) (n s) (m s) (expected s) = ok h ∧
      ∀ i : Fin 5, ((Array.to_slice h).val[i.val]!).val = headerFn s i := by
    intro s
    have hu : core.num.U64.MAX.val = 2 ^ 64 - 1 := rfl
    cases he : expected s with
    | none =>
      refine ⟨Array.make 5#usize [COLLECTIVE_SCHEMA, operation s, UScalar.cast .U64 (n s),
        UScalar.cast .U64 (m s), core.num.U64.MAX] (by simp),
        by simp [descriptor_header, lift], fun i => ?_⟩
      fin_cases i <;> simp [headerFn, COLLECTIVE_SCHEMA, Array.to_slice, Array.make, he, hu]
    | some len =>
      refine ⟨Array.make 5#usize [COLLECTIVE_SCHEMA, operation s, UScalar.cast .U64 (n s),
        UScalar.cast .U64 (m s), UScalar.cast .U64 len] (by simp),
        by simp [descriptor_header, lift], fun i => ?_⟩
      fin_cases i <;> simp [headerFn, COLLECTIVE_SCHEMA, Array.to_slice, Array.make, he]
  choose hdr hhdrOk hhdrVal using hhdr
  obtain ⟨sent, hexp, hhe⟩ := headersEqual_composed_final sem (fun s => Array.to_slice (hdr s))
    paired (fun s => by simp [Array.to_slice, Slice.length]) hpaired r
  refine ⟨hdr, sent, fun s => ⟨hhdrOk s, hexp s⟩, fun reducedHdr hredHdr => ?_⟩
  have hpm := hhe reducedHdr hredHdr
  have hfunEq : (fun s (i : Fin 5) => ((Array.to_slice (hdr s)).val[i.val]!).val) = headerFn :=
    funext fun s => funext fun i => hhdrVal s i
  rw [hfunEq] at hpm
  refine ⟨decide (headersEqual headerFn), hpm, ?_⟩
  by_cases hh : headersEqual headerFn
  · simp only [hh, decide_true]
    have hagree : agreeDescriptor headerFn ready payload r = collectiveDescriptor ready payload r := by
      unfold agreeDescriptor; rw [ite_eq_right (not_not.mpr hh)]
    rw [hagree]
    have hbound : ∀ s (i : Fin 5), headerFn s i < 2 ^ 64 := fun s i => by
      rw [← hhdrVal s i]; exact ((Array.to_slice (hdr s)).val[i.val]!).hBounds
    have heqlen : (∀ s, ready s = true) → ∀ s t, (payload s).length = (payload t).length := by
      intro hall s t
      have hsame := (headersEqual_iff headerFn hbound).mp hh
      have h4 : headerFn s 4 = headerFn t 4 :=
        congrFun (hsame.mp rfl s (mem_univ s) t (mem_univ t)) 4
      exact ready_length (hall s) (hall t) h4
    exact collectiveDescriptor_final sem expected payload built hbuilt zeros heqlen r
  · simp only [hh, decide_false]
    unfold agreeDescriptor; rw [ite_eq_left hh]

/-- **`LayoutPreflight.prepareLayout`** (`prepare_layout`):
composes `layout_descriptor_len`, `agree_descriptor` (header via `descriptor_header` +
`expand_for_max` + `MPI_Allreduce(MAX, u64, 10)` + `paired_max_agrees`, then descriptor build via
`fill_layout_descriptor` on ranks with a known length and successful allocation, then
`descriptor_ready` + readiness gate + `u32` MIN/MAX reductions + `slices_equal_u32`), and on
descriptor agreement `global_count` gated by `agree_preflight` (`gate_word` ->
`MPI_Allreduce(MIN, i32, 1)` -> `gate_outcome`). Every stage exits cleanly without binding later
buffers or collective outputs. -/
theorem prepareLayout_final (sem : MpiSemantics k) (calls : Fin k → Call) (m : Machine k)
    (hmax : m.usizeMax = Usize.max)
    (lenArgs : Fin k → LenArgs) (hlenArgs : ∀ s, (lenArgs s).Describes (calls s))
    (fillArgs : Fin k → FillArgs) (hfillArgs : ∀ s, (fillArgs s).Describes (calls s))
    (operation : Fin k → Std.U64) (n dim : Fin k → Std.Usize)
    (hop : ∀ s, (operation s).val = (calls s).operation)
    (hn : ∀ s, (n s).val = (calls s).shape.length)
    (hdim : ∀ s, (dim s).val = (calls s).decomp.length)
    (paired : Fin k → Slice Std.U64) (hpaired : ∀ s, (paired s).length = 10)
    (extraCount globalLen : Fin k → Std.Usize)
    (hextra : ∀ s, (extraCount s).val = (calls s).extra.prod)
    (hglobal : ∀ s, (globalLen s).val = (calls s).shape.prod)
    (r : Fin k) :
    ∃ (expected : Fin k → Option Std.Usize)
      (hdr : Fin k → Std.Array Std.U64 5#usize)
      (sent : Fin k → Slice Std.U64),
      (∀ s,
        layout_descriptor_len (lenArgs s).shape (lenArgs s).decomposition
          (lenArgs s).permutation (lenArgs s).extra (lenArgs s).grid (lenArgs s).names =
            ok (expected s) ∧
        descriptor_header (operation s) (n s) (dim s) (expected s) = ok (hdr s) ∧
        expand_for_max (Array.to_slice (hdr s)) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ reducedHdr : Slice Std.U64,
        wire reducedHdr = sem.allreduceMax (fun s => wire (sent s)) r →
        ∃ hdrOk, paired_max_agrees reducedHdr 5#usize = ok (.Ok hdrOk) ∧
          match hdrOk with
          | false => prepareLayout calls m r = .error .descriptorMismatch
          | true =>
            ∀ (descBuf : Fin k → Slice Std.U32),
              (∀ s len, expected s = some len → m.allocates s = true →
                (descBuf s).length = len.val) →
              ∃ (built : Fin k → Option (Slice Std.U32))
                (ready : Fin k → Bool)
                (wordReady : Fin k → Std.I32),
                (∀ s, match expected s, m.allocates s with
                  | some _, true => ∃ words rd,
                      fill_layout_descriptor (fillArgs s).shape (fillArgs s).decomposition
                        (fillArgs s).permutation (fillArgs s).extra (fillArgs s).grid
                        (fillArgs s).operation (fillArgs s).root (fillArgs s).layouts
                        (fillArgs s).element (fillArgs s).result (fillArgs s).callback
                        (descBuf s) = ok (.Ok (), words) ∧
                      built s = some words ∧
                      descriptor_ready (Slice.len words) (expected s) = ok rd ∧
                      ready s = rd
                  | _, _ => built s = none ∧ ready s = false) ∧
                (∀ s, gate_word (ready s) = ok (wordReady s)) ∧
                ∀ reducedReady : Std.I32,
                  [reducedReady.val] = sem.allreduceMin (fun s => [(wordReady s).val]) r →
                  ∃ goReady, gate_outcome (ready r) reducedReady = ok goReady ∧
                    match goReady with
                    | .LocalFailed | .PeerFailed =>
                      prepareLayout calls m r = .error .preparationFailed
                    | .Proceed =>
                      ∃ (send : Fin k → Slice Std.U32),
                        (∀ s, built s = some (send s) ∧
                          (send s).length = (calls r).payload.length) ∧
                        ∀ (minimum maximum : Slice Std.U32),
                          wireU32 minimum = sem.allreduceMin (fun s => wireU32 (send s)) r →
                          wireU32 maximum = sem.allreduceMax (fun s => wireU32 (send s)) r →
                          ∃ eq, slices_equal_u32 minimum maximum = ok eq ∧
                            match eq with
                            | false => prepareLayout calls m r = .error .descriptorMismatch
                            | true =>
                              ∃ (gc : Fin k → Option Std.Usize) (wordCnt : Fin k → Std.I32),
                                (∀ s, global_count (extraCount s) (globalLen s) = ok (gc s) ∧
                                  gate_word (gc s).isSome = ok (wordCnt s)) ∧
                                ∀ reducedCnt : Std.I32,
                                  [reducedCnt.val] =
                                    sem.allreduceMin (fun s => [(wordCnt s).val]) r →
                                  ∃ goCnt, gate_outcome (gc r).isSome reducedCnt = ok goCnt ∧
                                    match goCnt with
                                    | .Proceed => ∃ cnt, gc r = some cnt ∧
                                        prepareLayout calls m r = .ok cnt.val
                                    | .LocalFailed =>
                                        prepareLayout calls m r = .error .countOverflow
                                    | .PeerFailed =>
                                        prepareLayout calls m r = .error .preconditionFailed := by
  have hexp : ∀ s, ∃ e,
      layout_descriptor_len (lenArgs s).shape (lenArgs s).decomposition
        (lenArgs s).permutation (lenArgs s).extra (lenArgs s).grid (lenArgs s).names = ok e ∧
      e.map (·.val) = (calls s).expected Usize.max := fun s =>
    layout_descriptor_len_final (lenArgs s) (calls s) (hlenArgs s)
  choose expected hexpOk hexpVal using hexp
  have hhdrFn : (fun s => ![4, (operation s).val, (n s).val, (dim s).val,
      ((expected s).map (·.val)).getD (2 ^ 64 - 1)]) = fun s => (calls s).header m.usizeMax := by
    funext s; simp only [Call.header, hmax, hop s, hn s, hdim s, hexpVal s]
  -- Header stage
  have hhdr : ∀ s, ∃ h : Std.Array Std.U64 5#usize,
      descriptor_header (operation s) (n s) (dim s) (expected s) = ok h ∧
      ∀ i : Fin 5, ((Array.to_slice h).val[i.val]!).val = (calls s).header m.usizeMax i := by
    intro s
    have hu : core.num.U64.MAX.val = 2 ^ 64 - 1 := rfl
    cases he : expected s with
    | none =>
      refine ⟨Array.make 5#usize [COLLECTIVE_SCHEMA, operation s, UScalar.cast .U64 (n s),
        UScalar.cast .U64 (dim s), core.num.U64.MAX] (by simp),
        by simp [descriptor_header, lift], fun i => ?_⟩
      have hce : (calls s).expected m.usizeMax = none := by rw [hmax, ← hexpVal s, he]; rfl
      fin_cases i <;>
        simp [Call.header, COLLECTIVE_SCHEMA, Array.to_slice, Array.make, hop s, hn s, hdim s,
          hce, hu]
    | some len =>
      refine ⟨Array.make 5#usize [COLLECTIVE_SCHEMA, operation s, UScalar.cast .U64 (n s),
        UScalar.cast .U64 (dim s), UScalar.cast .U64 len] (by simp),
        by simp [descriptor_header, lift], fun i => ?_⟩
      have hce : (calls s).expected m.usizeMax = some len.val := by
        rw [hmax, ← hexpVal s, he]; rfl
      fin_cases i <;>
        simp [Call.header, COLLECTIVE_SCHEMA, Array.to_slice, Array.make, hop s, hn s, hdim s, hce]
  choose hdr hhdrOk hhdrVal using hhdr
  obtain ⟨sent, hexpMax, hhe⟩ := headersEqual_composed_final sem (fun s => Array.to_slice (hdr s))
    paired (fun s => by simp [Array.to_slice, Slice.length]) hpaired r
  refine ⟨expected, hdr, sent, fun s => ⟨hexpOk s, hhdrOk s, hexpMax s⟩,
    fun reducedHdr hredHdr => ?_⟩
  have hpm := hhe reducedHdr hredHdr
  have hfunEq : (fun s (i : Fin 5) => ((Array.to_slice (hdr s)).val[i.val]!).val) =
      fun s => (calls s).header m.usizeMax := funext fun s => funext fun i => hhdrVal s i
  rw [hfunEq] at hpm
  refine ⟨decide (headersEqual fun s => (calls s).header m.usizeMax), hpm, ?_⟩
  by_cases hh : headersEqual (fun s => (calls s).header m.usizeMax)
  · simp only [hh, decide_true]
    intro descBuf hdescBuf
    -- Build descriptor on each rank with expected = some _ and allocates = true
    have hbuild : ∀ s, ∃ (b : Option (Slice Std.U32)) (rd : Bool),
        (match expected s, m.allocates s with
          | some _, true => ∃ words dr,
              fill_layout_descriptor (fillArgs s).shape (fillArgs s).decomposition
                (fillArgs s).permutation (fillArgs s).extra (fillArgs s).grid
                (fillArgs s).operation (fillArgs s).root (fillArgs s).layouts
                (fillArgs s).element (fillArgs s).result (fillArgs s).callback
                (descBuf s) = ok (.Ok (), words) ∧
              b = some words ∧
              descriptor_ready (Slice.len words) (expected s) = ok dr ∧
              rd = dr
          | _, _ => b = none ∧ rd = false) ∧
        (∀ w, b = some w → hvals w = (calls s).payload) ∧
        rd = (calls s).ready m.usizeMax (m.allocates s) ∧
        b.isSome = ((expected s).isSome && m.allocates s) := by
      intro s
      cases he : expected s with
      | none =>
        have hce : (calls s).expected m.usizeMax = none := by rw [hmax, ← hexpVal s, he]; rfl
        refine ⟨none, false, ?_, (fun _ h => by cases h), ?_, rfl⟩
        · cases m.allocates s <;> exact ⟨rfl, rfl⟩
        · simp [Call.ready, descriptorReady, hce]
      | some len =>
        have hce : (calls s).expected m.usizeMax = some len.val := by
          rw [hmax, ← hexpVal s, he]; rfl
        have hpayLen : (calls s).payload.length = len.val := by
          unfold Call.expected at hce
          split_ifs at hce with hle
          injection hce with hce
          rw [Call.payload, halves_length, hce]
        cases ha : m.allocates s with
        | false =>
          refine ⟨none, false, ⟨rfl, rfl⟩, (fun _ h => by cases h), ?_, by simp⟩
          simp [Call.ready, descriptorReady, hce]
        | true =>
          have hblen : (descBuf s).length = (calls s).payload.length := by
            rw [hdescBuf s len he ha, hpayLen]
          obtain ⟨words, hfill, hpay⟩ :=
            fill_layout_descriptor_payload_final (fillArgs s) (calls s) (hfillArgs s) (descBuf s)
              hblen
          have hlenw : (Slice.len words).val = (calls s).payload.length := by
            rw [Slice.len_val, ← hpay]; simp [hvals, Slice.length]
          have hdr := descriptor_ready_final (some (Slice.len words)) (expected s) (calls s).payload
            (fun w hw => by cases hw; exact hlenw) true
          obtain ⟨dr, hdrOk, hdrEq⟩ := hdr
          simp only [Bool.and_true] at hdrEq
          rw [he] at hdrOk
          refine ⟨some words, dr, ⟨words, dr, hfill, rfl, hdrOk, rfl⟩,
            (fun w hw => by cases hw; exact hpay), ?_, rfl⟩
          rw [Call.ready, hmax, ← hexpVal s, hdrEq]
    choose built ready hbuildSpec hbuiltPay hreadyEq hbuiltSome using hbuild
    have hreadyFn : ready = fun s => (calls s).ready m.usizeMax (m.allocates s) :=
      funext hreadyEq
    have hbound : ∀ s (i : Fin 5), (calls s).header m.usizeMax i < 2 ^ 64 := fun s i => by
      rw [← hhdrVal s i]; exact ((Array.to_slice (hdr s)).val[i.val]!).hBounds
    have heqlen : (∀ s, descriptorReady ((expected s).map (·.val)) (calls s).payload
        ((built s).isSome && true) = true) →
        ∀ s t, (calls s).payload.length = (calls t).payload.length := by
      intro hall s t
      have hsame := (headersEqual_iff (fun u => (calls u).header m.usizeMax) hbound).mp hh
      have h4 : (calls s).header m.usizeMax 4 = (calls t).header m.usizeMax 4 :=
        congrFun (hsame.mp rfl s (mem_univ s) t (mem_univ t)) 4
      simp only [Call.header, hmax, ← hexpVal] at h4
      exact ready_length (hall s) (hall t) h4
    have hcdReady : (fun s => descriptorReady ((expected s).map (·.val)) (calls s).payload
        ((built s).isSome && true)) = ready := by
      funext s
      rw [hreadyEq s, Call.ready, hmax, ← hexpVal s, hbuiltSome s, Bool.and_true]
      cases he : expected s <;> cases m.allocates s <;> simp [descriptorReady]
    obtain ⟨-, wordReady, hwordReady, hcd⟩ :=
      collectiveDescriptor_final sem expected (fun s => (calls s).payload) built hbuiltPay
        (fun _ => true) heqlen r
    rw [hcdReady] at hwordReady hcd
    refine ⟨built, ready, wordReady, hbuildSpec, hwordReady, fun reducedReady hredReady => ?_⟩
    obtain ⟨goReady, hgoReady, hcdBranch⟩ := hcd reducedReady hredReady
    refine ⟨goReady, hgoReady, ?_⟩
    have hprepEq : prepareLayout calls m r =
        (collectiveDescriptor ready (fun s => (calls s).payload) r).bind fun _ =>
          agree .preconditionFailed (fun s => (calls s).count m.usizeMax) r := by
      unfold prepareLayout agreeDescriptor
      rw [ite_eq_right (not_not.mpr hh), hreadyFn]
    cases goReady with
    | LocalFailed =>
      rw [hprepEq, hcdBranch]; rfl
    | PeerFailed =>
      rw [hprepEq, hcdBranch]; rfl
    | Proceed =>
      obtain ⟨send, hsend, hdesc⟩ := hcdBranch
      refine ⟨send, hsend, fun minimum maximum hminRed hmaxRed => ?_⟩
      obtain ⟨eq, heq, hcdRes⟩ := hdesc minimum maximum hminRed hmaxRed
      refine ⟨eq, heq, ?_⟩
      cases eq with
      | false =>
        rw [hprepEq, hcdRes]; rfl
      | true =>
        have hgc : ∀ s, ∃ g, global_count (extraCount s) (globalLen s) = ok g ∧
            (calls s).count m.usizeMax = match g with
              | some n => .ok n.val
              | none => .error .countOverflow := fun s => by
          rw [hmax]; exact global_count_final (extraCount s) (globalLen s) (calls s)
            (hextra s) (hglobal s)
        choose gc hgcOk hgcVal using hgc
        have hcntOk : ∀ s, ((calls s).count m.usizeMax).isOk = (gc s).isSome := fun s => by
          rw [hgcVal s]; cases gc s <;> rfl
        obtain ⟨wordCnt, hwordCnt, hgateCnt⟩ :=
          gate_composed sem (fun s => (gc s).isSome) r
        refine ⟨gc, wordCnt, fun s => ⟨hgcOk s, hwordCnt s⟩, fun reducedCnt hredCnt => ?_⟩
        refine ⟨_, hgateCnt reducedCnt hredCnt, ?_⟩
        rw [hprepEq, hcdRes]
        simp only [Except.bind]
        unfold agree
        have hfn : (fun s => ((calls s).count m.usizeMax).isOk) = fun s => (gc s).isSome :=
          funext hcntOk
        rw [hfn]
        by_cases hcv : collectiveValid (R := univ) univ_nonempty (fun s => (gc s).isSome) = true
        · simp only [hcv, ↓reduceIte]
          have hgr : (gc r).isSome = true :=
            (collectiveValid_iff univ_nonempty _).mp hcv r (mem_univ r)
          cases hg : gc r with
          | none => simp [hg] at hgr
          | some cnt => exact ⟨cnt, rfl, by rw [hgcVal r, hg]⟩
        · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
          cases hg : gc r with
          | none => simp [hgcVal r, hg]
          | some cnt => simp [hgcVal r, hg]
  · simp only [hh, decide_false]
    unfold prepareLayout agreeDescriptor
    rw [ite_eq_left hh]; rfl

end PencilSpec.Impl.Array.LayoutPreflightRefinement
