import Aeneas
import PencilSpec.Algorithm.Io.NamedCollections
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.IntegerCodecRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement

/-!
# Parallel HDF5 named datasets (`hdf5_io.rs`) against `Algorithm.Io.NamedCollections`

`named_link_component`: `hdf5_control_kernel::push_hex_link` appends the two lowercase hexadecimal
digits (`hex_digit`) of every byte of the name, which is `NamedCollections.hexLink`.
-/

namespace PencilSpec.Impl.Io.Hdf5NamedRefinement

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Io.NamedCollections
open PencilSpec.Algorithm.Io.IoFormat (Bytes)
open PencilSpec.Impl.Hdf5ControlKernel PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Io.IoCommon (toBytes toBytes_length)
open PencilSpec.Impl.Io.IntegerCodecRefinement (vecBytes)

/-! ## Hexadecimal link -/

/-- Two digits of one byte, high nibble first. -/
def hexPair (b : UInt8) : Bytes := [hexDigit (b.toNat / 16), hexDigit (b.toNat % 16)]

theorem hex_digit_spec (nibble : Std.U8) (h : nibble.val < 16) :
    ∃ d : Std.U8, hex_digit nibble = ok d ∧ UInt8.ofNat d.val = hexDigit nibble.val := by
  unfold hex_digit hexDigit
  by_cases hl : nibble.val < 10
  · have hlt : nibble < 10#u8 := by scalar_tac
    simp only [hlt, ↓reduceIte, hl]
    obtain ⟨d, hd, hv⟩ := wp_spec_to_exists (U8.add_spec (x := 48#u8) (y := nibble)
      (by scalar_tac))
    exact ⟨d, hd, by rw [hv]; simp⟩
  · have hlt : ¬ nibble < 10#u8 := by scalar_tac
    simp only [hlt, ↓reduceIte, hl]
    have h97 : (97#u8 - 10#u8 : Result Std.U8) = ok 87#u8 := by rfl
    rw [h97, bind_ok]
    obtain ⟨d, hd, hv⟩ := wp_spec_to_exists (U8.add_spec (x := 87#u8) (y := nibble)
      (by scalar_tac))
    exact ⟨d, hd, by rw [hv]; simp⟩

private theorem shift4 (x : Std.U8) : ∃ y : Std.U8, x >>> 4#i32 = ok y ∧ y.val = x.val / 16 := by
  obtain ⟨y, hy, hv⟩ := wp_spec_to_exists (U8.ShiftRight_IScalar_spec (x := x) (y := 4#i32)
    (by scalar_tac) (by scalar_tac))
  exact ⟨y, hy, by rw [hv.1]; simp [Nat.shiftRight_eq_div_pow]⟩

private theorem mask15 (x : Std.U8) : (x &&& 15#u8).val = x.val % 16 := by
  rw [UScalar.val_and]
  have : (15#u8).val = 2 ^ 4 - 1 := rfl
  rw [this, Nat.and_two_pow_sub_one_eq_mod]

private theorem push_hex_link_wp (nm : Slice Std.U8) (out : alloc.vec.Vec Std.U8)
    (hroom : out.length + 2 * nm.length ≤ Usize.max) :
    push_hex_link nm out ⦃ out' =>
      out'.length = out.length + 2 * nm.length ∧
      vecBytes out' = vecBytes out ++ (toBytes nm).flatMap hexPair ⦄ := by
  unfold push_hex_link push_hex_link_loop
  refine loop.spec_decr_nat
    (fun st : alloc.vec.Vec Std.U8 × Std.Usize => nm.length - st.2.val)
    (fun st => st.2.val ≤ nm.length ∧ st.1.length = out.length + 2 * st.2.val ∧
      vecBytes st.1 = vecBytes out ++ ((toBytes nm).take st.2.val).flatMap hexPair) _ _ _ ?_ ?_
  · rintro ⟨o, k⟩ ⟨hk, hol, hob⟩
    dsimp only at *
    unfold push_hex_link_loop.body
    wp_if_lt hlt | hge
    · have hoe : o.length = o.val.length := rfl
      have hne : nm.length = nm.val.length := rfl
      wp_idx nm k as b hb
      obtain ⟨hi, hhi, hiv⟩ := shift4 b
      rw [hhi, bind_ok]
      obtain ⟨d1, hd1, hd1v⟩ := hex_digit_spec hi (by have := b.hBounds; scalar_tac)
      rw [hd1, bind_ok]
      wp_bind (alloc.vec.Vec.push_spec o d1 (by omega)) => o1 ho1
      have ho1l : o1.val.length = o.val.length + 1 := by simp [ho1]
      simp only [lift, bind_ok]
      obtain ⟨d2, hd2, hd2v⟩ := hex_digit_spec (b &&& 15#u8) (by rw [mask15]; omega)
      rw [hd2, bind_ok]
      wp_bind (alloc.vec.Vec.push_spec o1 d2 (by omega)) => o2 ho2
      have ho2l : o2.val.length = o.val.length + 2 := by simp [ho2, ho1l]
      wp_step_i nm k as k1 hk1
      wp_ok
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · show o2.val.length = _
        rw [ho2l, ← hoe, hol, hk1]; ring
      · have hbt : (toBytes nm)[k.val]? = some (UInt8.ofNat b.val) := by
          simp [toBytes, hb, List.getElem?_eq_getElem (show k.val < nm.val.length by omega)]
        have hbn : (UInt8.ofNat b.val).toNat = b.val := by
          have := b.hBounds; simp
        rw [hk1, List.take_add_one, hbt]
        simp only [vecBytes, ho2, ho1, List.map_append, List.map_cons, List.map_nil,
          Option.toList_some, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
          List.append_nil] at hob ⊢
        rw [hob, hexPair, hbn, hd1v, hd2v, mask15, hiv]
        simp
    · have hkv : k.val = nm.length := by omega
      wp_ok ⟨by rw [hol, hkv], by
        rw [hob, hkv, List.take_of_length_le (by rw [toBytes_length])]⟩
  · exact ⟨by simp, by simp, by simp⟩

/-- No digit is NUL, so `CString::from_vec_with_nul` accepts the link with its terminator. -/
theorem hexDigit_ne_zero (n : ℕ) (h : n < 16) : hexDigit n ≠ 0 := by
  interval_cases n <;> decide

theorem hexLink_ne_zero (key : String) : 0 ∉ hexLink key := by
  unfold hexLink
  simp only [List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false, not_exists, not_and]
  intro b _ h
  rcases h with h | h
  · exact hexDigit_ne_zero _ (by have := b.toNat_lt; omega) h.symm
  · exact hexDigit_ne_zero _ (Nat.mod_lt _ (by decide)) h.symm

/-- `named_link_component`'s allocation gate after a valid name: when `reserve_cap_agreed` fails
(`allocOk = false`), `none` abstracts either error returned before `push_hex_link`
(`AllocationFailed` on a rank whose local `try_reserve_exact` failed, or `CollectivePrecondition`
on a rank whose local reservation succeeded while a peer failed); only on success (`allocOk = true`)
does `push` run. -/
def linkAllocStage (allocOk : Bool) (push : Result (alloc.vec.Vec Std.U8)) :
    Result (Option (alloc.vec.Vec Std.U8)) :=
  if allocOk then do
    let out' ← push
    ok (some out')
  else ok none

private theorem valid_name_bounds (key : String) (nm : Slice Std.U8)
    (hname : toBytes nm = key.toUTF8.data.toList) :
    ∃ okName, MpiProtocolKernel.valid_named_key_structure nm = ok okName ∧
      (okName = false → checkName key = .error .invalidName) ∧
      (okName = true → checkName key = .ok () ∧ nm.length ≤ 1024 ∧ nm.length * 2 + 1 ≤ Usize.max) := by
  obtain ⟨okName, hk, hchk⟩ :=
    MpiOptionsAndCatalogRefinement.valid_named_key_structure_checkName_final key nm hname
  refine ⟨okName, hk, fun hf => ?_, fun ht => ?_⟩
  · have hne : checkName key ≠ .ok () := fun h => by rw [hchk.mpr h] at hf; cases hf
    unfold checkName at hne ⊢
    split_ifs at hne ⊢ with h
    · exact absurd rfl hne
    · rfl
  · have hck : checkName key = .ok () := hchk.mp ht
    have hv : PencilSpec.Algorithm.Io.IoSession.NamedScan.validName key.toUTF8.data.toList = true := by
      unfold checkName at hck
      split_ifs at hck with h
      exact h
    unfold PencilSpec.Algorithm.Io.IoSession.NamedScan.validName at hv
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hv
    have hle : nm.length ≤ 1024 := by
      rw [← toBytes_length nm, hname]; exact hv.1.1.2
    have hmax := usize_max_ge
    exact ⟨hck, hle, by omega⟩

/-- `hex_digit` on every nibble is `NamedCollections.hexDigit`, and `named_link_component`'s call
to `push_hex_link` (the only caller, on `byte >> 4` and `byte & 15`) is staged behind
`valid_named_key_structure` (`InvalidName` on `false`, `nm.length ≤ 1024` discharging `2 * len + 1 ≤ Usize.max`
on `true`) and `reserve_cap_agreed` (`allocOk = false` yields `none`, abstracting both local
`AllocationFailed` and peer `CollectivePrecondition`, before `push_hex_link`): only on success does
`push_hex_link` run on the empty reserved vector and append `hexDigit (b / 16), hexDigit (b % 16)`
for every byte. -/
theorem hexDigit_final (nibble : Std.U8) (h : nibble.val < 16) (key : String) (nm : Slice Std.U8)
    (hname : toBytes nm = key.toUTF8.data.toList) (allocOk : Bool) :
    (∃ d : Std.U8, hex_digit nibble = ok d ∧ UInt8.ofNat d.val = hexDigit nibble.val) ∧
    ∃ okName, MpiProtocolKernel.valid_named_key_structure nm = ok okName ∧
      (okName = false → checkName key = .error .invalidName) ∧
      (okName = true →
        checkName key = .ok () ∧ nm.length ≤ 1024 ∧ nm.length * 2 + 1 ≤ Usize.max ∧
        (allocOk = false → ∀ push, linkAllocStage false push = ok none) ∧
        (allocOk = true → ∀ out : alloc.vec.Vec Std.U8, out.length = 0 →
          ∃ out', push_hex_link nm out = ok out' ∧
            linkAllocStage true (push_hex_link nm out) = ok (some out') ∧
            out'.length = 2 * nm.length ∧
            vecBytes out' = (toBytes nm).flatMap fun b =>
              [hexDigit (b.toNat / 16), hexDigit (b.toNat % 16)])) := by
  refine ⟨hex_digit_spec nibble h, ?_⟩
  obtain ⟨okName, hk, hf, ht⟩ := valid_name_bounds key nm hname
  refine ⟨okName, hk, hf, fun hok => ?_⟩
  obtain ⟨hck, hle, hfit⟩ := ht hok
  refine ⟨hck, hle, hfit, fun _ _ => rfl, fun _ out hout => ?_⟩
  obtain ⟨out', h', hl, hb⟩ := wp_spec_to_exists (push_hex_link_wp nm out (by omega))
  have he : vecBytes out = [] := by simp [vecBytes, List.length_eq_zero_iff.mp hout]
  refine ⟨out', h', by simp [linkAllocStage, h'], by omega, ?_⟩
  rw [hb, he, List.nil_append]; rfl

/-- `named_link_component` staged on every `&str` key: `valid_named_key_structure` runs first
(`false` returns `InvalidName` matching `checkName key = .error .invalidName`; `true` establishes
`checkName key = .ok ()` and `nm.length ≤ 1024`, discharging `2 * nm.length + 1 ≤ Usize.max` on
32- and 64-bit `usize`), then `reserve_cap_agreed` (`allocOk = false` yields `none`, abstracting
both local `AllocationFailed` and peer `CollectivePrecondition`, before `push_hex_link`); only on
success does `push_hex_link` write `NamedCollections.hexLink key` (`2 * nm.length` non-NUL bytes)
into the empty reserved vector. -/
theorem hexLink_final (key : String) (nm : Slice Std.U8)
    (hname : toBytes nm = key.toUTF8.data.toList) (allocOk : Bool) :
    ∃ okName, MpiProtocolKernel.valid_named_key_structure nm = ok okName ∧
      (okName = false → checkName key = .error .invalidName) ∧
      (okName = true →
        checkName key = .ok () ∧ nm.length ≤ 1024 ∧ nm.length * 2 + 1 ≤ Usize.max ∧
        (allocOk = false → ∀ push, linkAllocStage false push = ok none) ∧
        (allocOk = true → ∀ out : alloc.vec.Vec Std.U8, out.length = 0 →
          ∃ out', push_hex_link nm out = ok out' ∧
            linkAllocStage true (push_hex_link nm out) = ok (some out') ∧
            out'.length = 2 * nm.length ∧ vecBytes out' = hexLink key ∧ 0 ∉ vecBytes out')) := by
  obtain ⟨okName, hk, hf, ht⟩ := valid_name_bounds key nm hname
  refine ⟨okName, hk, hf, fun hok => ?_⟩
  obtain ⟨hck, hle, hfit⟩ := ht hok
  refine ⟨hck, hle, hfit, fun _ _ => rfl, fun _ out hout => ?_⟩
  obtain ⟨out', h', hl, hb⟩ := wp_spec_to_exists (push_hex_link_wp nm out (by omega))
  have he : vecBytes out = [] := by simp [vecBytes, List.length_eq_zero_iff.mp hout]
  have hx : vecBytes out' = hexLink key := by
    rw [hb, he, List.nil_append, hname]; rfl
  exact ⟨out', h', by simp [linkAllocStage, h'], by rw [hl, hout, zero_add], hx,
    hx ▸ hexLink_ne_zero key⟩

end PencilSpec.Impl.Io.Hdf5NamedRefinement
