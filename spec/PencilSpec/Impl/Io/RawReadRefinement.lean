import Aeneas
import PencilSpec.Algorithm.Io.IoChunkedRaw
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Impl.Io.RawMpiRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.IndexDecodeRefinement

/-! Refinement of the raw MPI read `raw.rs::read_raw_inner` against
`Algorithm.Io.IoChunkedRaw.rawRead` (#445, 8c; F10): the payload bounds and file size kernels, the
native read through the subarray view (`Algorithm.Io.IoFormat.stage`, trusted MPI), the component
byte swap and the decode of the staged bytes into the caller's destination. -/
namespace PencilSpec.Impl.Io.RawReadRefinement

open Aeneas Aeneas.Std Result
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Array.ArrayOps PencilSpec.Spec.Array.Distribution
open PencilSpec.Algorithm.Io.IoChunkedRaw PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.IndexDecodeKernel PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IndexDecodeRefinement
open PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.Io.IntegerCodecRefinement

variable {α : Type}

/-! ## The model's component decoder -/

/-- A component decoder built from a whole-element decoder: byte `b` of component `c` is element
byte `c * cw + b` (`IoElement::decode_le` reads the components in order). -/
def decodeLEOf (decode : Bytes → α) (code width : ℕ)
    (f : Fin (rawComponents code) → Fin (rawComponentWidth code width) → UInt8) : α :=
  decode ((List.range width).map fun i =>
    if h : i / rawComponentWidth code width < rawComponents code ∧
        i % rawComponentWidth code width < rawComponentWidth code width
    then f ⟨_, h.1⟩ ⟨_, h.2⟩ else 0)

private theorem components_mul (code width : ℕ) (hc : code = 11 ∨ code = 12 → 2 ∣ width) :
    rawComponents code * rawComponentWidth code width = width := by
  unfold rawComponents rawComponentWidth
  split_ifs with h
  · exact Nat.mul_div_cancel' (hc h)
  · exact one_mul width

private theorem slice_ext {l : List UInt8} {k w : ℕ} (hk : k + w ≤ l.length) :
    (l.drop k).take w = (List.range w).map fun i => l[k + i]! := by
  apply List.ext_getElem (by simp; omega)
  intro i h1 h2
  simp only [List.length_take, List.length_drop] at h1
  simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (show k + i < l.length by omega)]

/-- With accepted bounds and file size, the model decodes the `width` staged payload bytes of its
element. -/
theorem rawRead_decodeLEOf (global extra : List ℕ) (offset : ℕ) (order : ByteOrder)
    (code width : ℕ) (decode : Bytes → α) (file : List UInt8) (hw : 0 < width)
    (hc : code = 11 ∨ code = 12 → 2 ∣ width)
    (hfile : offset + (global ++ extra).prod * width ≤ file.length) (p : Extra (global ++ extra)) :
    rawRead global extra offset order code width (decodeLEOf decode code width) file p =
      decode (((rawStage order (rawComponentWidth code width)
        ((file.drop offset).take ((global ++ extra).prod * width))).drop
          (width * (extraEquiv (global ++ extra) p).val)).take width) := by
  have hkw := components_mul code width hc
  have hk : 0 < rawComponents code := by unfold rawComponents; split_ifs <;> omega
  have hcw : 0 < rawComponentWidth code width :=
    Nat.pos_of_ne_zero fun h => by rw [h, mul_zero] at hkw; omega
  set cw := rawComponentWidth code width
  set staged := rawStage order cw ((file.drop offset).take ((global ++ extra).prod * width))
  have hsl : staged.length = (global ++ extra).prod * width := by
    simp only [staged]
    cases order <;> simp only [rawStage, reverseChunks_length, List.length_take, List.length_drop] <;>
      omega
  have hidx := (extraEquiv (global ++ extra) p).isLt
  have hbound : width * (extraEquiv (global ++ extra) p).val + width ≤ staged.length := by
    rw [hsl]; nlinarith
  unfold rawRead decodeLEOf
  dsimp only
  rw [slice_ext hbound]
  congr 1
  apply List.map_congr_left
  intro i hi
  have hi' := List.mem_range.1 hi
  have hq : i / cw < rawComponents code :=
    Nat.div_lt_of_lt_mul (by rw [mul_comm]; simp only [cw]; rw [hkw]; exact hi')
  rw [dite_eq_left ⟨hq, Nat.mod_lt _ hcw⟩]
  congr 1
  have : ((extraEquiv (global ++ extra) p).val * rawComponents code + i / cw) * cw + i % cw =
      width * (extraEquiv (global ++ extra) p).val + i := by
    rw [add_mul, mul_assoc, hkw, mul_comm, Nat.add_assoc, Nat.div_add_mod' i cw]
  rw [this]

/-! ## The staged bytes of one element -/

private theorem rawStage_get (order : ByteOrder) {cw : ℕ} (hcw : 0 < cw) (l : List UInt8)
    (hd : cw ∣ l.length) (j : ℕ) :
    (rawStage order cw l)[j]! = l[match order with
      | .little => j
      | .big => j / cw * cw + (cw - 1 - j % cw)]! := by
  cases order with
  | little => rfl
  | big => exact reverseChunks_getElem hcw l hd j

private theorem mirror_block (order : ByteOrder) {cw w q b : ℕ} (hcw : 0 < cw) (hd : cw ∣ w)
    (hb : b < w) :
    (match order with
      | .little => w * q + b
      | .big => (w * q + b) / cw * cw + (cw - 1 - (w * q + b) % cw)) =
      w * q + (match order with
        | .little => b
        | .big => b / cw * cw + (cw - 1 - b % cw)) ∧
    (match order with
      | .little => b
      | .big => b / cw * cw + (cw - 1 - b % cw)) < w := by
  cases order with
  | little => exact ⟨rfl, hb⟩
  | big =>
    obtain ⟨k, rfl⟩ := hd
    have hq : cw * k * q = cw * (k * q) := by ring
    simp only
    rw [hq, Nat.add_comm (cw * (k * q)) b, Nat.add_mul_div_left _ _ hcw, Nat.add_mul_mod_self_left]
    have h1 : b / cw < k := Nat.div_lt_of_lt_mul hb
    have h2 := Nat.div_add_mod b cw
    have h3 := Nat.mod_lt b hcw
    refine ⟨by rw [add_mul, mul_comm (k * q) cw]; omega, ?_⟩
    have : (b / cw + 1) * cw ≤ k * cw := Nat.mul_le_mul_right _ h1
    rw [add_mul, one_mul] at this
    rw [mul_comm cw k]; omega

section AcrossGrids

variable {N M : ℕ} (P : PencilDist N M) (perm : Equiv.Perm (Fin N)) (extra : List ℕ)

private theorem stage_get (c : Fin M → ℕ) (w : ℕ) (F : ℕ → UInt8) (j : ℕ)
    (hj : j < w * (localPlan P perm extra c).logical.prod) :
    (stage P perm extra c w F)[j]! = F (fileOffset P perm extra c w j) := by
  simp [stage, hj]

/-- The staged bytes of an owned element, read through the subarray view and swapped per
component, are its bytes of the globally staged payload. -/
theorem staged_slice (c : Fin M → ℕ) (order : ByteOrder) {cw w : ℕ} (hcw : 0 < cw)
    (hd : cw ∣ w) (file : List UInt8) (offset : ℕ)
    (hfile : offset + (List.ofFn P.globalShape ++ extra).prod * w ≤ file.length)
    {g : Fin N → ℕ} (own : P.Owns c g) {e : List ℕ} (he : ValidExtra extra e) :
    ((rawStage order cw (stage P perm extra c w (fun k => file[offset + k]!))).drop
        (w * colMajorOffset (localPlan P perm extra c).logical
          (List.ofFn (relative P perm c g) ++ e))).take w =
      ((rawStage order cw ((file.drop offset).take
        ((List.ofFn P.globalShape ++ extra).prod * w))).drop
          (w * colMajorOffset (List.ofFn P.globalShape ++ extra) (List.ofFn g ++ e))).take w := by
  set lp := localPlan P perm extra c
  set li := colMajorOffset lp.logical (List.ofFn (relative P perm c g) ++ e)
  set gi := colMajorOffset (List.ofFn P.globalShape ++ extra) (List.ofFn g ++ e)
  have hli : li < lp.logical.prod := colMajorOffset_lt_prod _ _
    (logical_bounds lp (fun a => (relative_spec P perm own a).1) he)
  have hgi : gi < (List.ofFn P.globalShape ++ extra).prod :=
    colMajorOffset_lt_prod _ _ (bounds_append (spatial_bounds own.2.1) he)
  have hstl : (stage P perm extra c w (fun k => file[offset + k]!)).length = w * lp.logical.prod := by
    simp [stage, lp]
  have hpl : ((file.drop offset).take ((List.ofFn P.globalShape ++ extra).prod * w)).length =
      (List.ofFn P.globalShape ++ extra).prod * w := by
    simp only [List.length_take, List.length_drop]; omega
  have hrsl : ∀ l : List UInt8, (rawStage order cw l).length = l.length := by
    intro l; cases order <;> simp [rawStage, reverseChunks_length]
  rcases Nat.eq_zero_or_pos w with hw0 | hw
  · subst hw0; simp
  have hli' : w * li + w ≤ w * lp.logical.prod := by nlinarith
  have hgi' : w * gi + w ≤ (List.ofFn P.globalShape ++ extra).prod * w := by nlinarith
  rw [slice_ext (by rw [hrsl, hstl]; exact hli'), slice_ext (by rw [hrsl, hpl]; exact hgi')]
  apply List.map_congr_left
  intro b hb
  have hb' := List.mem_range.1 hb
  obtain ⟨hm1, hm2⟩ := mirror_block order (q := li) hcw hd hb'
  obtain ⟨hn1, -⟩ := mirror_block order (q := gi) hcw hd hb'
  rw [rawStage_get order hcw _ (by rw [hstl]; exact Dvd.dvd.mul_right hd _),
    rawStage_get order hcw _ (by rw [hpl]; exact Dvd.dvd.mul_left hd _), hm1, hn1,
    stage_get P perm extra c w _ _ (by nlinarith),
    show fileOffset P perm extra c w (w * li + _) = _ from fileOffset_at P perm extra own he hm2]
  simp only [List.getElem!_eq_getElem?_getD]
  rw [List.getElem?_take, ite_eq_left (by nlinarith), List.getElem?_drop]

end AcrossGrids

/-! ## The destination after the decode -/

private theorem reorder_ofFn {N : ℕ} (perm : Equiv.Perm (Fin N)) (x : Fin N → ℕ) (e : List ℕ) :
    reorder perm (List.ofFn x ++ e) = List.ofFn (x ∘ perm) ++ e := by
  have drop : (List.ofFn x ++ e).drop N = e := by simp
  rw [reorder, drop]
  congr 2
  funext i
  rw [List.getElem?_append_left (by simp), List.getElem?_ofFn, dite_eq_left (perm i).isLt]
  rfl

/-- The destination slot of `(x, e)` holds the decode of its `width` staged bytes. -/
theorem decodeInto_slot {N : ℕ} (p : PhysicalDecodePlan N) (decode : Bytes → α) (bytes : Bytes)
    (w : ℕ) {x : Fin N → ℕ} {e : List ℕ} (hx : ∀ i, x i < p.spatial i)
    (he : ValidExtra p.extra e) :
    (p.decodeInto decode bytes w)[p.slot x e]? =
      some (decode ((bytes.drop (w * colMajorOffset p.logical (List.ofFn x ++ e))).take w)) := by
  have hpb : ValidExtra p.physical (List.ofFn (x ∘ p.perm) ++ e) :=
    bounds_append (spatial_bounds (fun i => hx (p.perm i))) he
  have lt : p.slot x e < p.physical.prod := colMajorOffset_lt_prod _ _ hpb
  simp only [PhysicalDecodePlan.decodeInto, List.getElem?_map, List.getElem?_range lt,
    Option.map_some, Option.some.injEq]
  simp only [PhysicalDecodePlan.decodeAt, PhysicalDecodePlan.slot, colMajorDecode_offset _ _ hpb,
    reorder_ofFn]
  have unpermute : (x ∘ p.perm) ∘ p.perm.symm = x := by funext i; simp
  rw [unpermute]

private theorem reverseChunks_map {cw : ℕ} (hcw : 0 < cw) (f : Std.U8 → UInt8) (l : List Std.U8)
    (hd : cw ∣ l.length) : reverseChunks cw (l.map f) = (reverseChunks cw l).map f := by
  apply List.ext_getElem (by simp [reverseChunks_length])
  intro j h1 h2
  have hj : j < l.length := by simpa [reverseChunks_length] using h1
  have a := reverseChunks_getElem hcw (l.map f) (by simpa using hd) j
  have b := reverseChunks_getElem hcw l hd j
  have hm : j / cw * cw + (cw - 1 - j % cw) < l.length := by
    obtain ⟨k, hk⟩ := hd
    have h3 := Nat.mod_lt j hcw
    have h4 := Nat.div_add_mod j cw
    have : j / cw < k := Nat.div_lt_of_lt_mul (by rw [← hk]; exact hj)
    have : (j / cw + 1) * cw ≤ k * cw := Nat.mul_le_mul_right _ this
    rw [add_mul, one_mul, mul_comm k cw, ← hk] at this
    omega
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h1,
    List.getElem?_eq_getElem (show j < (reverseChunks cw l).length by simpa [reverseChunks_length]
      using hj), List.getElem?_map, List.getElem?_eq_getElem hm, Option.getD_some,
    Option.map_some, List.getElem_map] at a b ⊢
  rw [a, b]

/-- `read_raw_inner`'s writes to its destination, in Rust's order: the raw preparation agreement
`agree_prepared` (whose closure ends with `raw_payload_bounds`), the gate of the open,
`file_get_size`, `raw_file_size_sufficient` and the staging reservation, the subarray view and
native read into the staging, the decode plan and the cleanup gate each return before the only
write, `plan.decode_into`, which publishes `decoded`. -/
def readRawInto {E : Type} (agreed sized staged planned cleanup : Except E Unit)
    (decoded : List α) : ExceptT E (StateM (List α)) Unit := do
  ExceptT.mk (pure agreed)
  ExceptT.mk (pure sized)
  ExceptT.mk (pure staged)
  ExceptT.mk (pure planned)
  ExceptT.mk (pure cleanup)
  ExceptT.lift (set decoded)

theorem readRawInto_run {E : Type} (agreed sized staged planned cleanup : Except E Unit)
    (decoded before : List α) :
    ((readRawInto agreed sized staged planned cleanup decoded).run before).2 =
      if agreed.isOk ∧ sized.isOk ∧ staged.isOk ∧ planned.isOk ∧ cleanup.isOk then decoded
      else before := by
  cases agreed <;> cases sized <;> cases staged <;> cases planned <;> cases cleanup <;>
    simp [readRawInto, Except.isOk, Except.toBool] <;> rfl

/-- `raw.rs::read_raw_inner` on the destination, staged as Rust runs it. `raw_payload_bounds` (the
last step of the raw preparation closure, `u64`/`i64` arithmetic) is `rawPayloadBounds`, on both
outcomes. Any `Err` of the preparation agreement `agree_prepared` (including a step before
`raw_payload_bounds`, or another rank's failure) leaves the destination unchanged. The agreement's
`Ok` implies this rank's `raw_payload_bounds` returned `Ok b`; on it, a failing open, file size,
staging reservation, native read, plan or cleanup gate leaves the destination unchanged;
`raw_file_size_sufficient` on the file size is
`rawFileSizeSufficient`, and only when it holds does the native read through the subarray view at
the payload start fill `staging` with `Algorithm.Io.IoFormat.stage` (trusted MPI);
`stage_raw_payload` then succeeds and swaps each component of a big-endian file. On the plan of the
view's pencil, after the cleanup gate, `decode_run` (`PhysicalDecodePlan::decode_into`) publishes
the staged bytes: every owned element of the destination is `Algorithm.Io.IoChunkedRaw.rawRead` of
the file, with the element decoder of `decode_le`. -/
theorem rawRead_final {T E : Type} {N M : ℕ} (inst : LeDecode T) (decode : Bytes → T)
    (P : PencilDist N M) (perm : Equiv.Perm (Fin N)) (extra : List ℕ) (c : Fin M → ℕ)
    (global_elements extra_elements width : Std.Usize) (byte_offset : Std.U64)
    (code : Std.U64) (big : Bool) (destination : Slice T)
    (hcodec : DecodeValid inst decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8))
    (hge : global_elements.val = (List.ofFn P.globalShape).prod)
    (hee : extra_elements.val = extra.prod)
    (hw : 0 < width.val) (hc : code.val = 11 ∨ code.val = 12 → 2 ∣ width.val)
    (hdst : destination.length = (localPlan P perm extra c).physical.prod) :
    ∃ r, raw_payload_bounds global_elements extra_elements width byte_offset = ok r ∧
      resultVal (fun b => (b.offset.val, b.end.val)) r =
        (match rawPayloadBounds global_elements.val extra_elements.val width.val
            byte_offset.val with
        | .ok payloadEnd => .Ok ((byte_offset.val : ℤ), payloadEnd)
        | .error limit => .Err (RawMpiRefinement.rawLimitError limit)) ∧
      (∀ (err : E) (sized staged planned cleanup : Except E Unit) (decoded : List T),
        ((readRawInto (.error err) sized staged planned cleanup decoded).run
          destination.val).2 = destination.val) ∧
      ∀ b, r = .Ok b →
      (∀ (err : E) (staged planned cleanup : Except E Unit) (decoded : List T),
        ((readRawInto (.ok ()) (.error err) staged planned cleanup decoded).run
          destination.val).2 = destination.val) ∧
      ∀ file_size : Std.I64,
        raw_file_size_sufficient file_size b.end =
          ok (rawFileSizeSufficient file_size.val b.end.val) ∧
        (rawFileSizeSufficient file_size.val b.end.val = true →
        ∀ file : List UInt8, file_size.val = file.length →
        (∀ (err : E) (planned cleanup : Except E Unit) (decoded : List T),
          ((readRawInto (.ok ()) (.ok ()) (.error err) planned cleanup decoded).run
            destination.val).2 = destination.val) ∧
        ∀ staging : Slice Std.U8, toBytes staging =
            stage P perm extra c width.val (fun k => file[b.offset.val.toNat + k]!) →
        ∃ staged, stage_raw_payload staging big code width = ok (.Ok (), staged) ∧
        (∀ (err : E) (cleanup : Except E Unit) (decoded : List T),
          ((readRawInto (.ok ()) (.ok ()) (.ok ()) (.error err) cleanup decoded).run
            destination.val).2 = destination.val) ∧
        ∀ (physical_dims logical_dims memory_to_logical physical_indices logical_spatial :
            Slice Std.Usize),
          PlanSlices (localPlan P perm extra c) physical_dims logical_dims memory_to_logical →
          (localPlan P perm extra c).logical.prod ≤ Usize.max →
          physical_indices.length = physical_dims.length → logical_spatial.length = N →
        (∀ (err : E) (decoded : List T),
          ((readRawInto (.ok ()) (.ok ()) (.ok ()) (.ok ()) (.error err) decoded).run
            destination.val).2 = destination.val) ∧
        ∃ pi' ls' dst', decode_run inst physical_dims logical_dims memory_to_logical
            physical_indices logical_spatial width staged 0#usize destination =
              ok (.Ok (), pi', ls', dst') ∧
          ((readRawInto (E := E) (.ok ()) (.ok ()) (.ok ()) (.ok ()) (.ok ()) dst'.val).run
            destination.val).2 = dst'.val ∧
          ∀ (g : Fin N → ℕ) (own : P.Owns c g) (e : List ℕ) (he : ValidExtra extra e),
            dst'.val[(localPlan P perm extra c).slot (relative P perm c g) e]? =
              some (rawRead (List.ofFn P.globalShape) extra byte_offset.val
                (if big then .big else .little) code.val width.val
                (decodeLEOf decode code.val width.val) file
                ⟨List.ofFn g ++ e, bounds_append (spatial_bounds own.2.1) he⟩)) := by
  set lp := localPlan P perm extra c
  set cw := rawComponentWidth code.val width.val
  set order : ByteOrder := if big then .big else .little
  have hkw : rawComponents code.val * cw = width.val := components_mul code.val width.val hc
  have hcw : 0 < cw := Nat.pos_of_ne_zero fun h => by rw [h, mul_zero] at hkw; omega
  have hdw : cw ∣ width.val := ⟨rawComponents code.val, by rw [mul_comm]; exact hkw.symm⟩
  have hfail : ∀ (agreed sized staged planned cleanup : Except E Unit) (decoded : List T),
      ¬ (agreed.isOk ∧ sized.isOk ∧ staged.isOk ∧ planned.isOk ∧ cleanup.isOk) →
      ((readRawInto agreed sized staged planned cleanup decoded).run destination.val).2 =
        destination.val := by
    intro agreed sized staged planned cleanup decoded h
    rw [readRawInto_run, if_neg h]
  obtain ⟨r, hr, hrv⟩ := RawMpiRefinement.raw_payload_bounds_refines_spec global_elements
    extra_elements width byte_offset
  refine ⟨r, hr, hrv, fun err _ _ _ _ _ => hfail _ _ _ _ _ _ (by simp [Except.isOk,
    Except.toBool]), fun b hb => ?_⟩
  subst hb
  obtain ⟨hoff, hend, -⟩ := RawMpiRefinement.raw_payload_bounds_ok _ _ _ _ b hr
  refine ⟨fun err _ _ _ _ => hfail _ _ _ _ _ _ (by simp [Except.isOk, Except.toBool]),
    fun file_size => ⟨RawMpiRefinement.raw_file_size_sufficient_spec file_size b.end,
      fun hs file hsize => ?_⟩⟩
  refine ⟨fun err _ _ _ => hfail _ _ _ _ _ _ (by simp [Except.isOk, Except.toBool]),
    fun staging hst => ?_⟩
  simp only [rawFileSizeSufficient, decide_eq_true_eq] at hs
  have hto : b.offset.val.toNat = byte_offset.val := by rw [hoff]; simp
  have hfile : byte_offset.val + (List.ofFn P.globalShape ++ extra).prod * width.val ≤
      file.length := by
    rw [List.prod_append, ← hge, ← hee, ← hend]; rw [hsize] at hs; omega
  rw [hto] at hst
  have hstl : staging.length = width.val * lp.logical.prod := by
    rw [← toBytes_length, hst]; simp [stage, lp]
  have hdl : cw ∣ staging.val.length := by
    simp only [Slice.length] at hstl; rw [hstl]; exact Dvd.dvd.mul_right hdw _
  obtain ⟨rs, out, hrs, hout⟩ := IoDecisionsRefinement.rawStage_final staging big code width
  have hstaged : rs = .Ok () ∧ out.val = rawStage order cw staging.val := by
    cases big with
    | false => simpa [order] using hout
    | true =>
      have h1 : ¬ (width.val = 0 ∨ ((code.val = 11 ∨ code.val = 12) ∧ width.val % 2 ≠ 0)) := by
        rintro (h | ⟨h1, h2⟩)
        · omega
        · exact h2 (Nat.mod_eq_zero_of_dvd (hc h1))
      have h2 : staging.val.length % rawComponentWidth code.val width.val = 0 :=
        Nat.mod_eq_zero_of_dvd hdl
      simp only [Bool.true_eq_false, ↓reduceIte, h1, h2] at hout
      simpa [order] using hout
  obtain ⟨hrs', hout'⟩ := hstaged
  subst hrs'
  refine ⟨out, hrs, fun err _ _ => hfail _ _ _ _ _ _ (by simp [Except.isOk, Except.toBool]),
    fun physical_dims logical_dims memory_to_logical physical_indices logical_spatial hplan hprod
      hpi hls => ⟨fun err _ => hfail _ _ _ _ _ _ (by simp [Except.isOk, Except.toBool]), ?_⟩⟩
  have hbytes : toBytes out = rawStage order cw (toBytes staging) := by
    rw [toBytes, hout', toBytes]
    cases order with
    | little => rfl
    | big => exact (reverseChunks_map hcw _ _ hdl).symm
  have houtl : out.length = lp.logical.prod * width.val := by
    rw [← toBytes_length, hbytes]
    cases order <;> simp [rawStage, reverseChunks_length, toBytes_length, hstl, mul_comm]
  obtain ⟨pi', ls', dst', hrun, hdst'⟩ := decodeInto_final inst decode width physical_dims
    logical_dims memory_to_logical physical_indices logical_spatial out hcodec lp hplan hprod hpi
    hls houtl destination hdst
  refine ⟨pi', ls', dst', hrun, by rw [readRawInto_run]; simp [Except.isOk, Except.toBool],
    fun g own e he => ?_⟩
  rw [hdst', decodeInto_slot lp decode _ _ (fun a => (relative_spec P perm own a).1) he, hbytes, hst,
    staged_slice P perm extra c order hcw hdw file byte_offset.val hfile own he,
    rawRead_decodeLEOf _ _ _ _ _ _ _ _ hw hc hfile, extraEquiv_val,
    show extraColMajor (List.ofFn P.globalShape ++ extra) (List.ofFn g ++ e) =
      colMajorOffset (List.ofFn P.globalShape ++ extra) (List.ofFn g ++ e) from
      (colMajorOffset_public _ _ (bounds_append (spatial_bounds own.2.1) he)).symm]

end PencilSpec.Impl.Io.RawReadRefinement
