import Aeneas
import PencilSpec.Spec.Distribution
import PencilSpec.Spec.Remap
import PencilSpec.Algorithm.ArrayLayout
import PencilSpec.Algorithm.SpatialRemap
import PencilSpec.Impl.ScalarKernel

/-!
# End-to-end Rust-to-Algorithm-to-Spec refinement for `scalar_kernel.rs`

Connects the Aeneas-extracted Rust functions in `PencilSpec.Impl.ScalarKernel`
directly to the algorithmic models in `PencilSpec.Algorithm.ArrayLayout` and
`PencilSpec.Algorithm.SpatialRemap`, and transitively to the first-principles
contracts in `PencilSpec.Spec.Distribution` and `PencilSpec.Spec.Remap`.

Proves, with standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`):
- `partition_range_bounds`: error completeness, panic-freedom across all supported
  `usize` widths (<= 64 bits), exact equality with `partStart`/`partEnd`, and
  refinement into `Spec.Distribution.Partition1D`, `PublicFloorRule`, and `Balanced`.
- `rem_euclid_pos`: error completeness (`modulus <= 0 -> Err InvalidExtent`,
  covering `(i128::MIN, -1)` and `0`), panic-freedom, and exact equality with
  Lean's Euclidean `Int.emod` for every positive `i128` modulus.
- `affine_coordinate_axis`: error completeness, total panic- and overflow-freedom
  for all `destination : Usize` and all `offset : I128`, and exact equality with
  `Algorithm.SpatialRemap.affineAxis` and `Spec.Remap.affineAxis`.
- `partition_owner`: error completeness, binary-search termination and panic-freedom,
  exact agreement with `Algorithm.SpatialRemap.partitionOwner`, and unique ownership
  in `Spec.Distribution.Partition1D`.
-/

namespace PencilSpec.Impl.ScalarKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.ArrayLayout
open PencilSpec.Algorithm.SpatialRemap
open PencilSpec.Impl.ScalarKernel

/-! ## WP and platform-width helpers -/

private lemma wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma usize_val_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma usize_val_le_u64_max (x : Std.Usize) : x.val ≤ U64.max := by
  have h1 : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [U64.max, U64.numBits, UScalarTy.U64_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h32 => rw [h32] at h1; omega
  | inr h64 => rw [h64] at h1; omega

private lemma usize_val_le_u128_max (x : Std.Usize) : x.val ≤ UScalar.max .U128 := by
  have h := usize_val_le_u64_max x
  simp only [UScalar.max, U64.max, U64.numBits, UScalarTy.U64_numBits_eq,
    UScalarTy.U128_numBits_eq] at h ⊢
  omega

private lemma usize_val_le_i128_max (x : Std.Usize) : (x.val : ℤ) ≤ IScalar.max .I128 := by
  have h := usize_val_le_u64_max x
  simp only [IScalar.max, U64.max, U64.numBits, UScalarTy.U64_numBits_eq,
    IScalarTy.I128_numBits_eq] at h ⊢
  omega

private lemma usize_mul_le_u128_max (a b : ℕ) (ha : a ≤ U64.max) (hb : b ≤ U64.max) :
    a * b ≤ U128.max := by
  have hmul : a * b ≤ U64.max * U64.max := Nat.mul_le_mul ha hb
  have hbound : U64.max * U64.max ≤ U128.max := by
    simp only [U64.max, U128.max, U64.numBits, U128.numBits]
    norm_num
  exact le_trans hmul hbound

private lemma div_le_self_of_le (length parts pos : ℕ) (hparts : 0 < parts) (hpos : pos ≤ parts) :
    length * pos / parts ≤ length := by
  calc
    length * pos / parts ≤ length * parts / parts :=
      Nat.div_le_div_right (Nat.mul_le_mul_left length hpos)
    _ = length := Nat.mul_div_cancel length hparts

/-! ## `partition_range_bounds` refinement -/

theorem partition_range_bounds_zero_parts
    (length parts coordinate : Std.Usize) (hparts : parts.val = 0) :
    partition_range_bounds length parts coordinate =
      ok (core.result.Result.Err PartitionKernelError.ZeroPartitions) := by
  have hp : parts = 0#usize := by
    apply UScalar.eq_of_val_eq
    simpa using hparts
  simp [partition_range_bounds, hp]

theorem partition_range_bounds_oob
    (length parts coordinate : Std.Usize) (hparts : 0 < parts.val)
    (hoob : parts.val ≤ coordinate.val) :
    partition_range_bounds length parts coordinate =
      ok (core.result.Result.Err PartitionKernelError.CoordinateOutOfBounds) := by
  have hp : parts ≠ 0#usize := by
    intro h
    have : parts.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have hge : coordinate ≥ parts := hoob
  simp [partition_range_bounds, hp, hge]

theorem partition_range_bounds_spec
    (length parts coordinate : Std.Usize)
    (hparts : 0 < parts.val) (hcoord : coordinate.val < parts.val) :
    ∃ start «end» : Std.Usize,
      partition_range_bounds length parts coordinate =
        ok (core.result.Result.Ok (start, «end»)) ∧
      start.val = partStart length.val parts.val coordinate.val ∧
      «end».val = partEnd length.val parts.val coordinate.val := by
  have hp : parts ≠ 0#usize := by
    intro h
    have : parts.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have hlt : ¬ coordinate ≥ parts := by
    change ¬ parts.val ≤ coordinate.val
    omega
  have hspec :
      partition_range_bounds length parts coordinate ⦃ res =>
        ∃ start «end» : Std.Usize,
          res = core.result.Result.Ok (start, «end») ∧
          start.val = partStart length.val parts.val coordinate.val ∧
          «end».val = partEnd length.val parts.val coordinate.val ⦄ := by
    unfold partition_range_bounds
    simp only [hp, hlt, ↓reduceIte]
    have hlen64 := usize_val_le_u64_max length
    have hcoord64 := usize_val_le_u64_max coordinate
    have hparts64 := usize_val_le_u64_max parts
    have hlen128 := usize_val_le_u128_max length
    have hcoord128 := usize_val_le_u128_max coordinate
    have hparts128 := usize_val_le_u128_max parts
    have hsucc_le : coordinate.val + 1 ≤ parts.val := hcoord
    have hsucc_max : coordinate.val + 1 ≤ Usize.max := le_trans hsucc_le (usize_val_le_max parts)
    have hsucc64 : coordinate.val + 1 ≤ U64.max := le_trans hsucc_le hparts64
    apply WP.spec_bind (UScalar.cast_inBounds_spec .U128 length hlen128)
    intro i hi
    apply WP.spec_bind (UScalar.cast_inBounds_spec .U128 coordinate hcoord128)
    intro i1 hi1
    have hmul1 : i.val * i1.val ≤ U128.max := by
      rw [hi, hi1]
      exact usize_mul_le_u128_max length.val coordinate.val hlen64 hcoord64
    apply WP.spec_bind (U128.mul_spec (x := i) (y := i1) hmul1)
    intro i2 hi2
    apply WP.spec_bind (UScalar.cast_inBounds_spec .U128 parts hparts128)
    intro i3 hi3
    have hnz3 : i3.val ≠ 0 := by omega
    apply WP.spec_bind (U128.div_spec i2 (y := i3) hnz3)
    intro i4 hi4
    have hi4_eq : i4.val = partStart length.val parts.val coordinate.val := by
      unfold partStart
      rw [hi4, hi2, hi, hi1, hi3]
    have hi4_le : i4.val ≤ UScalar.max .Usize := by
      rw [UScalar.max_USize_eq, hi4_eq]
      exact le_trans
        (div_le_self_of_le length.val parts.val coordinate.val hparts (Nat.le_of_lt hcoord))
        (usize_val_le_max length)
    apply WP.spec_bind (UScalar.cast_inBounds_spec .Usize i4 hi4_le)
    intro start hstart
    apply WP.spec_bind (UScalar.cast_inBounds_spec .U128 length hlen128)
    intro i5 hi5
    apply WP.spec_bind (Usize.add_spec (x := coordinate) (y := 1#usize) (by simpa using hsucc_max))
    intro i6 hi6
    have hi6_val : i6.val = coordinate.val + 1 := by simpa using hi6
    apply WP.spec_bind (UScalar.cast_inBounds_spec .U128 i6 (usize_val_le_u128_max i6))
    intro i7 hi7
    have hmul2 : i5.val * i7.val ≤ U128.max := by
      rw [hi5, hi7, hi6_val]
      exact usize_mul_le_u128_max length.val (coordinate.val + 1) hlen64 hsucc64
    apply WP.spec_bind (U128.mul_spec (x := i5) (y := i7) hmul2)
    intro i8 hi8
    apply WP.spec_bind (UScalar.cast_inBounds_spec .U128 parts hparts128)
    intro i9 hi9
    have hnz9 : i9.val ≠ 0 := by omega
    apply WP.spec_bind (U128.div_spec i8 (y := i9) hnz9)
    intro i10 hi10
    have hi10_eq : i10.val = partEnd length.val parts.val coordinate.val := by
      unfold partEnd
      rw [hi10, hi8, hi5, hi7, hi6_val, hi9]
    have hi10_le : i10.val ≤ UScalar.max .Usize := by
      rw [UScalar.max_USize_eq, hi10_eq]
      exact le_trans
        (div_le_self_of_le length.val parts.val (coordinate.val + 1) hparts hsucc_le)
        (usize_val_le_max length)
    apply WP.spec_bind (UScalar.cast_inBounds_spec .Usize i10 hi10_le)
    intro «end» hend
    simp only [WP.spec_ok]
    exact ⟨start, «end», rfl, by rw [hstart, hi4_eq], by rw [hend, hi10_eq]⟩
  obtain ⟨res, hres, start, «end», rfl, hs, he⟩ := wp_spec_to_exists hspec
  exact ⟨start, «end», hres, hs, he⟩

/-- End-to-end refinement: `partition_range_bounds` agrees with the first-principles
`Spec.Distribution.Partition1D` (`floorPartition1D`), which is `Balanced` and
satisfies `PublicFloorRule`. -/
theorem partition_range_bounds_refines_spec
    (length parts coordinate : Std.Usize)
    (hparts : 0 < parts.val) (hcoord : coordinate.val < parts.val) :
    ∃ start «end» : Std.Usize,
      partition_range_bounds length parts coordinate =
        ok (core.result.Result.Ok (start, «end»)) ∧
      start.val = (floorPartition1D length.val parts.val hparts).lo coordinate.val ∧
      «end».val = (floorPartition1D length.val parts.val hparts).hi coordinate.val ∧
      (floorPartition1D length.val parts.val hparts).Balanced ∧
      PencilSpec.Spec.Distribution.PublicFloorRule length.val parts.val
        (floorPartition1D length.val parts.val hparts).lo
        (floorPartition1D length.val parts.val hparts).hi := by
  obtain ⟨start, «end», hok, hs, he⟩ :=
    partition_range_bounds_spec length parts coordinate hparts hcoord
  exact ⟨start, «end», hok, hs, he,
    floorPartition1D_balanced length.val parts.val hparts,
    floorPartition1D_public length.val parts.val⟩

/-! ## `rem_euclid_pos` and `affine_coordinate_axis` refinement -/

private lemma neg_lt_tmod_of_pos (a m : ℤ) (hm : 0 < m) : -m < a.tmod m := by
  have h1 : (-a).tmod m < m := Int.tmod_lt_of_pos (-a) hm
  rw [Int.neg_tmod] at h1
  omega

private lemma tmod_to_emod_of_pos (a m : ℤ) (hm : 0 < m) :
    (if a.tmod m < 0 then a.tmod m + m else a.tmod m) = a % m := by
  have hdiv : m * a.tdiv m + a.tmod m = a := Int.mul_tdiv_add_tmod a m
  have hlt : a.tmod m < m := Int.tmod_lt_of_pos a hm
  have hgt : -m < a.tmod m := neg_lt_tmod_of_pos a m hm
  split_ifs with hneg
  · have hpos : 0 ≤ a.tmod m + m := by omega
    have hlt' : a.tmod m + m < m := by omega
    have heq : a = m * (a.tdiv m - 1) + (a.tmod m + m) := by linarith
    calc
      a.tmod m + m = (m * (a.tdiv m - 1) + (a.tmod m + m)) % m := by
        rw [Int.mul_add_emod_self_left, Int.emod_eq_of_lt hpos hlt']
      _ = a % m := by rw [← heq]
  · have hnonneg : 0 ≤ a.tmod m := by omega
    calc
      a.tmod m = (m * a.tdiv m + a.tmod m) % m := by
        rw [Int.mul_add_emod_self_left, Int.emod_eq_of_lt hnonneg hlt]
      _ = a % m := by rw [hdiv]

theorem rem_euclid_pos_nonpos
    (value modulus : Std.I128) (hmod : modulus.val ≤ 0) :
    rem_euclid_pos value modulus =
      ok (core.result.Result.Err AffineKernelError.InvalidExtent) := by
  have hle : modulus <= 0#i128 := hmod
  simp [rem_euclid_pos, hle]

theorem rem_euclid_pos_spec
    (value modulus : Std.I128) (hmod : 0 < modulus.val) :
    ∃ res : Std.I128,
      rem_euclid_pos value modulus = ok (core.result.Result.Ok res) ∧
      res.val = value.val % modulus.val := by
  have hnotle : ¬ modulus <= 0#i128 := by
    change ¬ modulus.val ≤ 0
    omega
  have hspec :
      rem_euclid_pos value modulus ⦃ r =>
        ∃ res : Std.I128, r = core.result.Result.Ok res ∧ res.val = value.val % modulus.val ⦄ := by
    unfold rem_euclid_pos
    simp only [hnotle, ↓reduceIte]
    have hnz : modulus.val ≠ 0 := ne_of_gt hmod
    apply WP.spec_bind (I128.rem_spec value hnz)
    intro rem hrem
    have hrem_eq : rem.val = value.val.tmod modulus.val := hrem
    have hmod_le : modulus.val ≤ I128.max := by
      have h := modulus.hBounds.2
      simp only [I128.max, I128.numBits, IScalarTy.I128_numBits_eq] at h ⊢
      omega
    have hrem_lt : rem.val < modulus.val := by
      rw [hrem_eq]; exact Int.tmod_lt_of_pos value.val hmod
    have hrem_gt : -modulus.val < rem.val := by
      rw [hrem_eq]; exact neg_lt_tmod_of_pos value.val modulus.val hmod
    by_cases hneg : rem < 0#i128
    · simp only [hneg, ↓reduceIte]
      have hneg_val : rem.val < 0 := hneg
      have hmin : I128.min ≤ 0 := by
        simp only [I128.min, I128.numBits]; norm_num
      have hlo : I128.min ≤ rem.val + modulus.val := by omega
      have hhi : rem.val + modulus.val ≤ I128.max := by omega
      apply WP.spec_bind (I128.add_spec (x := rem) (y := modulus) hlo hhi)
      intro res hres
      simp only [WP.spec_ok]
      refine ⟨res, rfl, ?_⟩
      rw [hres, hrem_eq]
      have ht := tmod_to_emod_of_pos value.val modulus.val hmod
      have hneg' : value.val.tmod modulus.val < 0 := by omega
      simpa [hneg'] using ht
    · simp only [hneg, ↓reduceIte, WP.spec_ok]
      refine ⟨rem, rfl, ?_⟩
      have hnonneg : ¬ value.val.tmod modulus.val < 0 := by
        have : ¬ rem.val < 0 := hneg
        omega
      have ht := tmod_to_emod_of_pos value.val modulus.val hmod
      rw [hrem_eq]
      simpa [hnonneg] using ht
  obtain ⟨r, hr, res, rfl, hval⟩ := wp_spec_to_exists hspec
  exact ⟨res, hr, hval⟩

theorem affine_coordinate_axis_zero_extent
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : extent.val = 0) :
    affine_coordinate_axis destination extent sign offset =
      ok (core.result.Result.Err AffineKernelError.InvalidExtent) := by
  have he : extent = 0#usize := by
    apply UScalar.eq_of_val_eq
    simpa using hextent
  simp [affine_coordinate_axis, he]

theorem affine_coordinate_axis_invalid_sign
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : 0 < extent.val) (hpos : sign.val ≠ 1) (hneg : sign.val ≠ -1) :
    affine_coordinate_axis destination extent sign offset =
      ok (core.result.Result.Err AffineKernelError.InvalidSign) := by
  have he : extent ≠ 0#usize := by
    intro h
    have : extent.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have hs1 : sign ≠ 1#i8 := by
    intro h
    have : sign.val = 1 := by simpa using congrArg IScalar.val h
    exact hpos this
  have hsm1 : sign ≠ (-1)#i8 := by
    intro h
    have : sign.val = -1 := by simpa using congrArg IScalar.val h
    exact hneg this
  have hspec :
      affine_coordinate_axis destination extent sign offset ⦃ res =>
        res = core.result.Result.Err AffineKernelError.InvalidSign ⦄ := by
    unfold affine_coordinate_axis
    simp only [he, ↓reduceIte]
    apply WP.spec_bind (UScalar.hcast_inBounds_spec .I128 extent (usize_val_le_i128_max extent))
    intro _ _
    apply WP.spec_bind
      (UScalar.hcast_inBounds_spec .I128 destination (usize_val_le_i128_max destination))
    intro _ _
    simp only [hs1, hsm1, ↓reduceIte, WP.spec_ok]
  obtain ⟨res, hres, rfl⟩ := wp_spec_to_exists hspec
  exact hres

/-- Helper: finish the `checked_add` + `rem_euclid_pos` + `hcast .Usize` tail of
`affine_coordinate_axis` for a signed coordinate in `[-(2^64 - 1), 2^64 - 1]`. -/
private lemma affine_axis_tail_spec
    (extent : Std.Usize) (extent_i128 signed offset : Std.I128)
    (hextent : 0 < extent.val)
    (hext_val : extent_i128.val = (extent.val : ℤ))
    (hsigned_lo : -(U64.max : ℤ) ≤ signed.val)
    (hsigned_hi : signed.val ≤ (U64.max : ℤ)) :
    (do
      let r ← rem_euclid_pos offset extent_i128
      let cf ← core.result.Result.Insts.CoreOpsTry.branch r
      match cf with
      | core.ops.control_flow.ControlFlow.Continue val =>
        let o ← lift (I128.checked_add signed val)
        match o with
        | none => ok (core.result.Result.Err AffineKernelError.SizeOverflow)
        | some value =>
          let r1 ← rem_euclid_pos value extent_i128
          let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
          match cf1 with
          | core.ops.control_flow.ControlFlow.Continue val1 =>
            let i ← lift (IScalar.hcast .Usize val1)
            ok (core.result.Result.Ok i)
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              Std.Usize (core.convert.FromSame AffineKernelError) residual
      | core.ops.control_flow.ControlFlow.Break residual =>
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
          Std.Usize (core.convert.FromSame AffineKernelError) residual) ⦃ res =>
      ∃ src : Std.Usize,
        res = core.result.Result.Ok src ∧
        (src.val : ℤ) = (signed.val + offset.val) % (extent.val : ℤ) ⦄ := by
  have hext_pos : 0 < extent_i128.val := by omega
  obtain ⟨red, hred_ok, hred_val⟩ := rem_euclid_pos_spec offset extent_i128 hext_pos
  have hred_wp : rem_euclid_pos offset extent_i128 ⦃ r => core.result.Result.Ok red = r ⦄ := by
    rw [hred_ok]; simp [WP.spec_ok]
  apply WP.spec_bind hred_wp
  rintro r rfl
  have hbr_wp :
      core.result.Result.Insts.CoreOpsTry.branch
        (core.result.Result.Ok (E := AffineKernelError) red)
      ⦃ cf => core.ops.control_flow.ControlFlow.Continue red = cf ⦄ := by
    simp [core.result.Result.Insts.CoreOpsTry.branch, WP.spec_ok]
  apply WP.spec_bind hbr_wp
  rintro cf rfl
  dsimp only
  have hext64 : (extent.val : ℤ) ≤ (U64.max : ℤ) := by exact_mod_cast usize_val_le_u64_max extent
  have hred_lo : 0 ≤ red.val := by
    rw [hred_val]; exact Int.emod_nonneg _ (ne_of_gt hext_pos)
  have hred_lt : red.val < extent_i128.val := by
    rw [hred_val]; exact Int.emod_lt_of_pos _ hext_pos
  have hsum_inBounds :
      I128.min ≤ signed.val + red.val ∧
      signed.val + red.val ≤ I128.max := by
    simp only [I128.min, I128.max, U64.max, I128.numBits, U64.numBits,
      IScalarTy.I128_numBits_eq, UScalarTy.U64_numBits_eq] at *
    omega
  have hchk := I128.checked_add_bv_spec signed red
  have hlift_wp :
      lift (I128.checked_add signed red) ⦃ o => I128.checked_add signed red = o ⦄ := by
    simp [lift, WP.spec_ok]
  apply WP.spec_bind hlift_wp
  rintro o rfl
  cases ho : I128.checked_add signed red with
  | none =>
    simp only [I128.checked_add] at ho
    rw [ho] at hchk
    exact absurd hsum_inBounds hchk
  | some value =>
    simp only [I128.checked_add] at ho
    rw [ho] at hchk
    obtain ⟨_, _, hval_eq, _⟩ := hchk
    obtain ⟨source, hsrc_ok, hsrc_val⟩ := rem_euclid_pos_spec value extent_i128 hext_pos
    have hsrc_wp : rem_euclid_pos value extent_i128 ⦃ s => core.result.Result.Ok source = s ⦄ := by
      rw [hsrc_ok]; simp [WP.spec_ok]
    apply WP.spec_bind hsrc_wp
    rintro s rfl
    have hbr1_wp :
        core.result.Result.Insts.CoreOpsTry.branch
          (core.result.Result.Ok (E := AffineKernelError) source)
        ⦃ cf1 => core.ops.control_flow.ControlFlow.Continue source = cf1 ⦄ := by
      simp [core.result.Result.Insts.CoreOpsTry.branch, WP.spec_ok]
    apply WP.spec_bind hbr1_wp
    rintro cf1 rfl
    dsimp only
    have hsrc_lo : 0 ≤ source.val := by
      rw [hsrc_val]; exact Int.emod_nonneg _ (ne_of_gt hext_pos)
    have hsrc_lt : source.val < (extent.val : ℤ) := by
      rw [hsrc_val, hext_val]; exact Int.emod_lt_of_pos _ (by exact_mod_cast hextent)
    have hsrc_le_usize : source.val ≤ (UScalar.max .Usize : ℤ) := by
      rw [UScalar.max_USize_eq]
      have : (extent.val : ℤ) ≤ (Usize.max : ℤ) := by exact_mod_cast usize_val_le_max extent
      omega
    apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize source ⟨hsrc_lo, hsrc_le_usize⟩)
    intro src hsrc_cast
    simp only [WP.spec_ok]
    refine ⟨src, rfl, ?_⟩
    have hcast_z : (src.val : ℤ) = source.val := by omega
    rw [hcast_z, hsrc_val, hval_eq, hred_val, hext_val]
    rw [Int.add_comm signed.val, Int.add_comm signed.val, Int.emod_add_emod]

theorem affine_coordinate_axis_spec
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : 0 < extent.val) (hsign : sign.val = 1 ∨ sign.val = -1) :
    ∃ src : Std.Usize,
      affine_coordinate_axis destination extent sign offset =
        ok (core.result.Result.Ok src) ∧
      src.val = affineAxis destination.val extent.val sign.val offset.val := by
  have he : extent ≠ 0#usize := by
    intro h
    have : extent.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have hdest64 : (destination.val : ℤ) ≤ (U64.max : ℤ) := by
    exact_mod_cast usize_val_le_u64_max destination
  have hspec :
      affine_coordinate_axis destination extent sign offset ⦃ res =>
        ∃ src : Std.Usize,
          res = core.result.Result.Ok src ∧
          src.val = affineAxis destination.val extent.val sign.val offset.val ⦄ := by
    unfold affine_coordinate_axis
    simp only [he, ↓reduceIte]
    apply WP.spec_bind (UScalar.hcast_inBounds_spec .I128 extent (usize_val_le_i128_max extent))
    intro extent_i128 hext_val
    apply WP.spec_bind
      (UScalar.hcast_inBounds_spec .I128 destination (usize_val_le_i128_max destination))
    intro destination_i128 hdest_val
    rcases hsign with hs1 | hsm1
    · have hs_eq : sign = 1#i8 := by
        apply IScalar.eq_of_val_eq
        simpa using hs1
      simp only [hs_eq, ↓reduceIte]
      apply WP.spec_mono
        (affine_axis_tail_spec extent extent_i128 destination_i128 offset hextent hext_val
          (by omega) (by omega))
      rintro res ⟨src, rfl, hsrc_z⟩
      refine ⟨src, rfl, ?_⟩
      have hval := affineAxis_value destination.val extent.val 1 offset.val hextent
      rw [Int.one_mul] at hval
      rw [hdest_val] at hsrc_z
      have hsign_val : (1#i8 : Std.I8).val = 1 := rfl
      rw [hsign_val]
      omega
    · have hs_eq : sign = (-1)#i8 := by
        apply IScalar.eq_of_val_eq
        simpa using hsm1
      simp only [hs_eq, ↓reduceIte]
      have hne_min : destination_i128 ≠ IScalar.min .I128 := by
        intro h
        simp only [IScalar.min, IScalarTy.I128_numBits_eq] at h
        omega
      apply WP.spec_bind (IScalar.neg_step destination_i128 hne_min)
      intro signed hsigned_val
      apply WP.spec_mono
        (affine_axis_tail_spec extent extent_i128 signed offset hextent hext_val
          (by omega) (by omega))
      rintro res ⟨src, rfl, hsrc_z⟩
      refine ⟨src, rfl, ?_⟩
      have hval := affineAxis_value destination.val extent.val (-1) offset.val hextent
      rw [Int.neg_mul, Int.one_mul] at hval
      rw [hsigned_val, hdest_val] at hsrc_z
      have hsign_val : ((-1)#i8 : Std.I8).val = -1 := rfl
      rw [hsign_val]
      omega
  obtain ⟨res, hres, src, rfl, hsrc⟩ := wp_spec_to_exists hspec
  exact ⟨src, hres, hsrc⟩

/-- End-to-end refinement: `affine_coordinate_axis` agrees with the first-principles
`Spec.Remap.affineAxis` and stays strictly below `extent`. -/
theorem affine_coordinate_axis_refines_spec
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : 0 < extent.val) (hsign : sign.val = 1 ∨ sign.val = -1) :
    ∃ src : Std.Usize,
      affine_coordinate_axis destination extent sign offset =
        ok (core.result.Result.Ok src) ∧
      src.val = PencilSpec.Spec.Remap.affineAxis destination.val extent.val sign.val offset.val ∧
      src.val < extent.val := by
  obtain ⟨src, hok, hval⟩ :=
    affine_coordinate_axis_spec destination extent sign offset hextent hsign
  exact ⟨src, hok, hval,
    by rw [hval]; exact affineAxis_lt destination.val extent.val sign.val offset.val hextent⟩

/-! ## `partition_owner` refinement -/

theorem partition_owner_zero_parts
    (index extent parts : Std.Usize) (hparts : parts.val = 0) :
    partition_owner index extent parts =
      ok (core.result.Result.Err PartitionKernelError.ZeroPartitions) := by
  have hp : parts = 0#usize := by
    apply UScalar.eq_of_val_eq
    simpa using hparts
  simp [partition_owner, hp]

theorem partition_owner_zero_extent
    (index extent parts : Std.Usize) (hparts : 0 < parts.val) (hextent : extent.val = 0) :
    partition_owner index extent parts =
      ok (core.result.Result.Err PartitionKernelError.CoordinateOutOfBounds) := by
  have hp : parts ≠ 0#usize := by
    intro h
    have : parts.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have he : extent = 0#usize := by
    apply UScalar.eq_of_val_eq
    simpa using hextent
  simp [partition_owner, hp, he]

theorem partition_owner_oob
    (index extent parts : Std.Usize) (hparts : 0 < parts.val)
    (hextent : 0 < extent.val) (hoob : extent.val ≤ index.val) :
    partition_owner index extent parts =
      ok (core.result.Result.Err PartitionKernelError.CoordinateOutOfBounds) := by
  have hp : parts ≠ 0#usize := by
    intro h
    have : parts.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have he : extent ≠ 0#usize := by
    intro h
    have : extent.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have hge : index ≥ extent := hoob
  simp [partition_owner, hp, he, hge]

private lemma partition_owner_loop_spec
    (index extent parts low high : Std.Usize)
    (hparts : 0 < parts.val)
    (hlow_le_high : low.val ≤ high.val) (hhigh_le_parts : high.val ≤ parts.val)
    (hlo_bound : partStart extent.val parts.val low.val ≤ index.val)
    (hhi_bound : index.val < extent.val * high.val / parts.val) :
    partition_owner_loop index extent parts low high ⦃ res =>
      ∃ owner : Std.Usize,
        res = core.result.Result.Ok owner ∧
        owner.val < parts.val ∧
        partStart extent.val parts.val owner.val ≤ index.val ∧
        index.val < partEnd extent.val parts.val owner.val ⦄ := by
  unfold partition_owner_loop
  apply loop.spec_decr_nat
    (measure := fun st => st.2.val - st.1.val)
    (inv := fun st =>
      st.1.val ≤ st.2.val ∧
      st.2.val ≤ parts.val ∧
      partStart extent.val parts.val st.1.val ≤ index.val ∧
      index.val < extent.val * st.2.val / parts.val)
  · rintro ⟨l, h⟩ ⟨hl_le_h, hh_le_p, hlo, hhi⟩
    dsimp only at hl_le_h hh_le_p hlo hhi
    have hl_lt_h : l.val < h.val := by
      by_contra hge
      have heq : l.val = h.val := by omega
      unfold partStart at hlo
      rw [heq] at hlo
      omega
    have hl_lt_h_cmp : l < h := hl_lt_h
    unfold partition_owner_loop.body
    simp only [hl_lt_h_cmp, ↓reduceIte]
    apply WP.spec_bind (Usize.sub_spec (x := h) (y := l) hl_le_h)
    intro diff hdiff
    have hnz2 : (2#usize : Std.Usize).val ≠ 0 := by decide
    apply WP.spec_bind (Usize.div_spec diff (y := 2#usize) hnz2)
    intro half hhalf
    have hhalf_val : half.val = (h.val - l.val) / 2 := by
      have h2 : (2#usize : Std.Usize).val = 2 := rfl
      rw [hhalf, hdiff.1, h2]
    have hmid_le : l.val + half.val ≤ Usize.max := by
      have : l.val + half.val < h.val := by omega
      exact le_trans (Nat.le_of_lt this) (usize_val_le_max h)
    apply WP.spec_bind (Usize.add_spec (x := l) (y := half) hmid_le)
    intro middle hmid
    have hmid_val : middle.val = l.val + (h.val - l.val) / 2 := by omega
    have hmid_lt_h : middle.val < h.val := by omega
    have hmid_lt_p : middle.val < parts.val := lt_of_lt_of_le hmid_lt_h hh_le_p
    obtain ⟨start, «end», hpr_ok, hstart_val, hend_val⟩ :=
      partition_range_bounds_spec extent parts middle hparts hmid_lt_p
    have hpr_wp : partition_range_bounds extent parts middle ⦃ r =>
        core.result.Result.Ok (start, «end») = r ⦄ := by
      rw [hpr_ok]; simp [WP.spec_ok]
    apply WP.spec_bind hpr_wp
    rintro r rfl
    have hbr_wp :
        core.result.Result.Insts.CoreOpsTry.branch
          (core.result.Result.Ok (E := PartitionKernelError) (start, «end»))
        ⦃ cf => core.ops.control_flow.ControlFlow.Continue (start, «end») = cf ⦄ := by
      simp [core.result.Result.Insts.CoreOpsTry.branch, WP.spec_ok]
    apply WP.spec_bind hbr_wp
    rintro cf rfl
    change (if index < start then ok (cont (l, middle))
      else if index ≥ «end» then do let low1 ← middle + 1#usize; ok (cont (low1, h))
      else ok (done (core.result.Result.Ok middle))) ⦃ _ ⦄
    by_cases hlt_start : index < start
    · simp only [hlt_start, ↓reduceIte, WP.spec_ok]
      have hidx_lt_start : index.val < start.val := hlt_start
      refine ⟨⟨by omega, le_trans (Nat.le_of_lt hmid_lt_h) hh_le_p, hlo, ?_⟩, by omega⟩
      unfold partStart at hstart_val
      omega
    · simp only [hlt_start, ↓reduceIte]
      have hstart_le_idx : start.val ≤ index.val := by
        have : ¬ index.val < start.val := hlt_start
        omega
      by_cases hge_end : index ≥ «end»
      · simp only [hge_end, ↓reduceIte]
        have hend_le_idx : «end».val ≤ index.val := hge_end
        have hmid1_le : middle.val + 1 ≤ Usize.max :=
          le_trans hmid_lt_h (usize_val_le_max h)
        apply WP.spec_bind (Usize.add_spec (x := middle) (y := 1#usize) (by simpa using hmid1_le))
        intro low1 hlow1
        simp only [WP.spec_ok]
        have hlow1_val : low1.val = middle.val + 1 := by simpa using hlow1
        refine ⟨⟨by omega, hh_le_p, ?_, hhi⟩, by omega⟩
        unfold partStart
        unfold partEnd at hend_val
        rw [hlow1_val]
        omega
      · simp only [hge_end, ↓reduceIte, WP.spec_ok]
        have hidx_lt_end : index.val < «end».val := by
          have : ¬ «end».val ≤ index.val := hge_end
          omega
        exact ⟨middle, rfl, hmid_lt_p, by omega, by omega⟩
  · exact ⟨hlow_le_high, hhigh_le_parts, hlo_bound, hhi_bound⟩

theorem partition_owner_spec
    (index extent parts : Std.Usize)
    (hparts : 0 < parts.val) (hextent : 0 < extent.val) (hidx : index.val < extent.val) :
    ∃ owner : Std.Usize,
      partition_owner index extent parts = ok (core.result.Result.Ok owner) ∧
      owner.val < parts.val ∧
      partStart extent.val parts.val owner.val ≤ index.val ∧
      index.val < partEnd extent.val parts.val owner.val := by
  have hp : parts ≠ 0#usize := by
    intro h
    have : parts.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have he : extent ≠ 0#usize := by
    intro h
    have : extent.val = 0 := by simpa using congrArg UScalar.val h
    omega
  have hlt : ¬ index ≥ extent := by
    change ¬ extent.val ≤ index.val
    omega
  have hspec :
      partition_owner index extent parts ⦃ res =>
        ∃ owner : Std.Usize,
          res = core.result.Result.Ok owner ∧
          owner.val < parts.val ∧
          partStart extent.val parts.val owner.val ≤ index.val ∧
          index.val < partEnd extent.val parts.val owner.val ⦄ := by
    unfold partition_owner
    simp only [hp, he, hlt, ↓reduceIte]
    apply partition_owner_loop_spec index extent parts 0#usize parts hparts
    · simp
    · exact le_rfl
    · simp [partStart]
    · rwa [Nat.mul_div_cancel extent.val hparts]
  obtain ⟨res, hres, owner, rfl, hlt_p, hlo, hhi⟩ := wp_spec_to_exists hspec
  exact ⟨owner, hres, hlt_p, hlo, hhi⟩

/-- Exact agreement between the Aeneas-extracted Rust binary search
`Impl.ScalarKernel.partition_owner` and the algorithmic model
`Algorithm.SpatialRemap.partitionOwner`. -/
theorem partition_owner_eq_algorithm
    (index extent parts : Std.Usize)
    (hparts : 0 < parts.val) (hextent : 0 < extent.val) (hidx : index.val < extent.val) :
    ∃ owner : Std.Usize,
      partition_owner index extent parts = ok (core.result.Result.Ok owner) ∧
      partitionOwner index.val extent.val parts.val = some owner.val := by
  obtain ⟨owner, hok, hlt_p, hlo, hhi⟩ := partition_owner_spec index extent parts hparts hextent hidx
  have halg : partitionOwner index.val extent.val parts.val = some owner.val :=
    (partitionOwner_eq_some_iff index.val extent.val parts.val owner.val hparts hidx).2
      ⟨hlt_p, hlo, hhi⟩
  exact ⟨owner, hok, halg⟩

/-- End-to-end refinement: `partition_owner` returns the unique owner in the
first-principles `Spec.Distribution.Partition1D` (`floorPartition1D`). -/
theorem partition_owner_refines_spec
    (index extent parts : Std.Usize)
    (hparts : 0 < parts.val) (hextent : 0 < extent.val) (hidx : index.val < extent.val) :
    ∃ owner : Std.Usize,
      partition_owner index extent parts = ok (core.result.Result.Ok owner) ∧
      owner.val < parts.val ∧
      (floorPartition1D extent.val parts.val hparts).lo owner.val ≤ index.val ∧
      index.val < (floorPartition1D extent.val parts.val hparts).hi owner.val ∧
      ∀ c, c < parts.val →
        (floorPartition1D extent.val parts.val hparts).lo c ≤ index.val →
        index.val < (floorPartition1D extent.val parts.val hparts).hi c →
        c = owner.val := by
  obtain ⟨owner, hok, hlt_p, hlo, hhi⟩ := partition_owner_spec index extent parts hparts hextent hidx
  refine ⟨owner, hok, hlt_p, hlo, hhi, ?_⟩
  intro c hc hclo hchi
  obtain ⟨u, _, huniq⟩ := (floorPartition1D extent.val parts.val hparts).unique_owner index.val hidx
  have hc_eq : c = u := huniq c ⟨hc, hclo, hchi⟩
  have ho_eq : owner.val = u := huniq owner.val ⟨hlt_p, hlo, hhi⟩
  exact hc_eq.trans ho_eq.symm

end PencilSpec.Impl.ScalarKernelRefinement
