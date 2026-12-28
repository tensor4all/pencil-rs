import Aeneas
import PencilSpec.Spec.Array.Distribution
import PencilSpec.Spec.Array.Remap
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.RefinementCommon

/-!
# End-to-end Rust-to-Algorithm-to-Spec refinement for `scalar_kernel.rs`

Connects the Aeneas-extracted Rust functions in `PencilSpec.Impl.ScalarKernel`
directly to the algorithmic models in `PencilSpec.Algorithm.Array.ArrayLayout` and
`PencilSpec.Algorithm.Array.SpatialRemap`, and transitively to the first-principles
contracts in `PencilSpec.Spec.Array.Distribution` and `PencilSpec.Spec.Array.Remap`.

Proves, with standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`):
- `partition_range_bounds`: error completeness, panic-freedom across all supported
  `usize` widths (<= 64 bits), exact equality with `partStart`/`partEnd`, and
  refinement into `Spec.Array.Distribution.Partition1D`, `PublicFloorRule`, and `Balanced`.
- `rem_euclid_pos`: error completeness (`modulus <= 0 -> Err InvalidExtent`,
  covering `(i128::MIN, -1)` and `0`), panic-freedom, and exact equality with
  Lean's Euclidean `Int.emod` for every positive `i128` modulus.
- `affine_coordinate_axis`: error completeness, total panic- and overflow-freedom
  for all `destination : Usize` and all `offset : I128`, and exact equality with
  `Algorithm.Array.SpatialRemap.AffineAndOwner.affineAxis` and `Spec.Array.Remap.affineAxis`.
- `partition_owner`: error completeness, binary-search termination and panic-freedom,
  exact agreement with `Algorithm.Array.SpatialRemap.AffineAndOwner.partitionOwner`, and unique ownership
  in `Spec.Array.Distribution.Partition1D`.
-/

namespace PencilSpec.Impl.Array.ScalarKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner
open PencilSpec.Impl.ScalarKernel
open PencilSpec.Impl.RefinementCommon

/-! ## WP and platform-width helpers -/

private lemma div_le_self_of_le (length parts pos : ℕ) (hparts : 0 < parts) (hpos : pos ≤ parts) :
    length * pos / parts ≤ length := by
  calc
    length * pos / parts ≤ length * parts / parts :=
      Nat.div_le_div_right (Nat.mul_le_mul_left length hpos)
    _ = length := Nat.mul_div_cancel length hparts

/-! ## `partition_range_bounds` refinement -/

private lemma u128_mul_div_usize_spec {β : Type} {length pos parts : Std.Usize} {a b : Std.U128}
    (ha : a.val = length.val) (hb : b.val = pos.val)
    (hparts : 0 < parts.val) (hpos : pos.val ≤ parts.val)
    (k : Std.Usize → Result β) (P : β → Prop)
    (hk : ∀ out : Std.Usize, out.val = length.val * pos.val / parts.val → k out ⦃ P ⦄) :
    (do
      let ab ← a * b
      let p ← lift (UScalar.cast .U128 parts)
      let q ← ab / p
      let out ← lift (UScalar.cast .Usize q)
      k out) ⦃ P ⦄ := by
  have hmul : a.val * b.val ≤ U128.max := by
    rw [ha, hb]; exact usize_mul_le_u128_max _ _ (usize_val_le_u64_max length) (usize_val_le_u64_max pos)
  wp_bind (U128.mul_spec (x := a) (y := b) hmul) => ab hab
  wp_bind (UScalar.cast_inBounds_spec .U128 parts (usize_val_le_u128_max parts)) => p hp
  wp_bind (U128.div_spec ab (y := p) (by omega)) => q hq
  have hqe : q.val = length.val * pos.val / parts.val := by rw [hq, hab, ha, hb, hp]
  have hql : q.val ≤ UScalar.max .Usize := by
    rw [UScalar.max_USize_eq, hqe]
    exact le_trans (div_le_self_of_le _ _ _ hparts hpos) (usize_val_le_max length)
  wp_bind (UScalar.cast_inBounds_spec .Usize q hql) => out hout
  exact hk out (hout.trans hqe)

theorem partition_range_bounds_zero_parts
    (length parts coordinate : Std.Usize) (hparts : parts.val = 0) :
    partition_range_bounds length parts coordinate =
      ok (core.result.Result.Err PartitionKernelError.ZeroPartitions) := by
  simp [partition_range_bounds, (usize_eq_zero_iff parts).2 hparts]

theorem partition_range_bounds_oob
    (length parts coordinate : Std.Usize) (hparts : 0 < parts.val)
    (hoob : parts.val ≤ coordinate.val) :
    partition_range_bounds length parts coordinate =
      ok (core.result.Result.Err PartitionKernelError.CoordinateOutOfBounds) := by
  have hp : parts ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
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
  have hp : parts ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
  have hlt : ¬ coordinate ≥ parts := by change ¬ parts.val ≤ coordinate.val; omega
  have hspec :
      partition_range_bounds length parts coordinate ⦃ res =>
        ∃ start «end» : Std.Usize,
          res = core.result.Result.Ok (start, «end») ∧
          start.val = partStart length.val parts.val coordinate.val ∧
          «end».val = partEnd length.val parts.val coordinate.val ⦄ := by
    unfold partition_range_bounds
    simp only [hp, hlt, ↓reduceIte]
    have hmax := usize_val_le_max parts
    wp_bind (UScalar.cast_inBounds_spec .U128 length (usize_val_le_u128_max length)) => a ha
    wp_bind (UScalar.cast_inBounds_spec .U128 coordinate (usize_val_le_u128_max coordinate)) => b hb
    refine u128_mul_div_usize_spec ha hb hparts hcoord.le _ _ fun start hs => ?_
    wp_bind (UScalar.cast_inBounds_spec .U128 length (usize_val_le_u128_max length)) => a ha
    wp_add_one coordinate as next hnext
    wp_bind (UScalar.cast_inBounds_spec .U128 next (usize_val_le_u128_max next)) => b hb
    refine u128_mul_div_usize_spec ha hb hparts (by omega) _ _ fun «end» he => ?_
    wp_ok ⟨start, «end», rfl, hs, by rw [he, hnext]; rfl⟩
  obtain ⟨res, hres, start, «end», rfl, hs, he⟩ := wp_spec_to_exists hspec
  exact ⟨start, «end», hres, hs, he⟩

/-- End-to-end refinement: `partition_range_bounds` agrees with the first-principles
`Spec.Array.Distribution.Partition1D` (`floorPartition1D`), which is `Balanced` and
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
      PencilSpec.Spec.Array.Distribution.PublicFloorRule length.val parts.val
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
  have hnotle : ¬ modulus <= 0#i128 := by change ¬ modulus.val ≤ 0; omega
  have hspec : rem_euclid_pos value modulus ⦃ r =>
      ∃ res : Std.I128, r = .Ok res ∧ res.val = value.val % modulus.val ⦄ := by
    unfold rem_euclid_pos; simp only [hnotle, ↓reduceIte]
    wp_bind (I128.rem_spec value (ne_of_gt hmod)) => rem hrem
    have hmod_le : modulus.val ≤ I128.max := by
      have h := modulus.hBounds.2
      simp only [I128.max, I128.numBits, IScalarTy.I128_numBits_eq] at h ⊢; omega
    have hrem_lt := hrem ▸ Int.tmod_lt_of_pos value.val hmod
    have hrem_gt := hrem ▸ neg_lt_tmod_of_pos value.val modulus.val hmod
    have ht := tmod_to_emod_of_pos value.val modulus.val hmod
    have hmin : I128.min ≤ 0 := by simp only [I128.min, I128.numBits]; norm_num
    by_cases hneg : rem < 0#i128
    · simp only [hneg, ↓reduceIte]
      have : rem.val < 0 := hneg
      wp_bind (I128.add_spec (x := rem) (y := modulus) (by omega) (by omega)) => res hres
      wp_ok ⟨res, rfl, by rw [hres, hrem]; simpa [show value.val.tmod modulus.val < 0 by omega] using ht⟩
    · simp only [hneg, ↓reduceIte]
      wp_ok ⟨rem, rfl, by rw [hrem]; simpa [show ¬ value.val.tmod modulus.val < 0 by change ¬ rem.val < 0 at hneg; omega] using ht⟩
  obtain ⟨_, hr, res, rfl, hv⟩ := wp_spec_to_exists hspec
  exact ⟨res, hr, hv⟩

theorem affine_coordinate_axis_zero_extent
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : extent.val = 0) :
    affine_coordinate_axis destination extent sign offset =
      ok (core.result.Result.Err AffineKernelError.InvalidExtent) := by
  simp [affine_coordinate_axis, (usize_eq_zero_iff extent).2 hextent]

theorem affine_coordinate_axis_invalid_sign
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : 0 < extent.val) (hpos : sign.val ≠ 1) (hneg : sign.val ≠ -1) :
    affine_coordinate_axis destination extent sign offset =
      ok (core.result.Result.Err AffineKernelError.InvalidSign) := by
  have he : extent ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
  have hs1 : sign ≠ 1#i8 := fun h => hpos (by simpa using congrArg IScalar.val h)
  have hsm1 : sign ≠ (-1)#i8 := fun h => hneg (by simpa using congrArg IScalar.val h)
  apply eq_ok_of_spec; unfold affine_coordinate_axis; simp only [he, ↓reduceIte]
  wp_bind (UScalar.hcast_inBounds_spec .I128 extent (usize_val_le_i128_max extent)) => _ _
  wp_bind (UScalar.hcast_inBounds_spec .I128 destination (usize_val_le_i128_max destination)) => _ _
  simp only [hs1, hsm1, ↓reduceIte, WP.spec_ok]

private lemma affine_tail (extent : Std.Usize) (e signed offset : Std.I128)
    (hextent : 0 < extent.val) (hev : e.val = (extent.val : ℤ))
    (hlo : -(U64.max : ℤ) ≤ signed.val) (hhi : signed.val ≤ (U64.max : ℤ)) :
    (do
      let r ← rem_euclid_pos offset e
      let cf ← core.result.Result.Insts.CoreOpsTry.branch r
      match cf with
      | core.ops.control_flow.ControlFlow.Continue val =>
        let i ← signed + val
        let r1 ← rem_euclid_pos i e
        let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
        match cf1 with
        | core.ops.control_flow.ControlFlow.Continue val1 =>
          let i1 ← lift (IScalar.hcast .Usize val1)
          ok (core.result.Result.Ok i1)
        | core.ops.control_flow.ControlFlow.Break residual =>
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            Std.Usize (core.convert.FromSame AffineKernelError) residual
      | core.ops.control_flow.ControlFlow.Break residual =>
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
          Std.Usize (core.convert.FromSame AffineKernelError) residual) ⦃ res =>
      ∃ src : Std.Usize, res = .Ok src ∧ (src.val : ℤ) = (signed.val + offset.val) % (extent.val : ℤ) ⦄ := by
  have hep : 0 < e.val := by omega
  obtain ⟨r0, hr0, hv0⟩ := rem_euclid_pos_spec offset e hep
  simp only [hr0, core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
  have he64 : (extent.val : ℤ) ≤ (U64.max : ℤ) := by exact_mod_cast usize_val_le_u64_max extent
  have hr0_lo := hv0 ▸ Int.emod_nonneg _ (ne_of_gt hep)
  have hr0_lt := hv0 ▸ Int.emod_lt_of_pos _ hep
  have hb : I128.min ≤ signed.val + r0.val ∧ signed.val + r0.val ≤ I128.max := by
    simp only [I128.min, I128.max, U64.max, I128.numBits, U64.numBits,
      IScalarTy.I128_numBits_eq, UScalarTy.U64_numBits_eq] at *; omega
  wp_bind (I128.add_spec (x := signed) (y := r0) hb.1 hb.2) => s hs
  obtain ⟨r1, hr1, hv1⟩ := rem_euclid_pos_spec s e hep
  simp only [hr1, bind_ok]
  have hr1_lo := hv1 ▸ Int.emod_nonneg _ (ne_of_gt hep)
  have hr1_lt : r1.val < (extent.val : ℤ) := by rw [hv1, hev]; exact Int.emod_lt_of_pos _ (by exact_mod_cast hextent)
  have hr1_le : r1.val ≤ (UScalar.max .Usize : ℤ) := by
    rw [UScalar.max_USize_eq]; have : (extent.val : ℤ) ≤ (Usize.max : ℤ) := by exact_mod_cast usize_val_le_max extent
    omega
  wp_bind (IScalar.hcast_inBounds_spec .Usize r1 ⟨hr1_lo, hr1_le⟩) => src hsrc
  wp_ok ⟨src, rfl, by
    rw [show (src.val : ℤ) = r1.val by omega, hv1, hs, hv0, hev, Int.add_comm signed.val,
      Int.add_comm signed.val, Int.emod_add_emod]⟩

theorem affine_coordinate_axis_spec
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : 0 < extent.val) (hsign : sign.val = 1 ∨ sign.val = -1) :
    ∃ src : Std.Usize,
      affine_coordinate_axis destination extent sign offset =
        ok (core.result.Result.Ok src) ∧
      src.val = affineAxis destination.val extent.val sign.val offset.val := by
  have he : extent ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
  have hdest64 : (destination.val : ℤ) ≤ (U64.max : ℤ) := by exact_mod_cast usize_val_le_u64_max destination
  have hspec : affine_coordinate_axis destination extent sign offset ⦃ res =>
      ∃ src : Std.Usize, res = .Ok src ∧
        src.val = affineAxis destination.val extent.val sign.val offset.val ⦄ := by
    unfold affine_coordinate_axis; simp only [he, ↓reduceIte]
    wp_bind (UScalar.hcast_inBounds_spec .I128 extent (usize_val_le_i128_max extent)) => e hev
    wp_bind (UScalar.hcast_inBounds_spec .I128 destination (usize_val_le_i128_max destination)) => d hdv
    rcases hsign with hs1 | hsm1
    · simp only [IScalar.eq_of_val_eq (j := 1#i8) (by simpa using hs1), ↓reduceIte]
      apply WP.spec_mono (affine_tail extent e d offset hextent hev (by omega) (by omega))
      rintro _ ⟨src, rfl, hz⟩
      have hv := affineAxis_value destination.val extent.val 1 offset.val hextent
      rw [Int.one_mul] at hv; rw [hdv] at hz; exact ⟨src, rfl, by change _ = affineAxis _ _ 1 _; omega⟩
    · simp only [IScalar.eq_of_val_eq (j := (-1)#i8) (by simpa using hsm1), ↓reduceIte]
      have hne : d ≠ IScalar.min .I128 := fun h => by
        simp only [IScalar.min, IScalarTy.I128_numBits_eq] at h; omega
      wp_bind (IScalar.neg_step d hne) => signed hsv
      apply WP.spec_mono (affine_tail extent e signed offset hextent hev (by omega) (by omega))
      rintro _ ⟨src, rfl, hz⟩
      have hv := affineAxis_value destination.val extent.val (-1) offset.val hextent
      rw [Int.neg_mul, Int.one_mul] at hv; rw [hsv, hdv] at hz
      exact ⟨src, rfl, by change _ = affineAxis _ _ (-1) _; omega⟩
  obtain ⟨_, hr, src, rfl, hs⟩ := wp_spec_to_exists hspec
  exact ⟨src, hr, hs⟩

/-- End-to-end refinement: `affine_coordinate_axis` agrees with the first-principles
`Spec.Array.Remap.affineAxis` and stays strictly below `extent`. -/
theorem affine_coordinate_axis_refines_spec
    (destination extent : Std.Usize) (sign : Std.I8) (offset : Std.I128)
    (hextent : 0 < extent.val) (hsign : sign.val = 1 ∨ sign.val = -1) :
    ∃ src : Std.Usize,
      affine_coordinate_axis destination extent sign offset =
        ok (core.result.Result.Ok src) ∧
      src.val = PencilSpec.Spec.Array.Remap.affineAxis destination.val extent.val sign.val offset.val ∧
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
  simp [partition_owner, (usize_eq_zero_iff parts).2 hparts]

theorem partition_owner_zero_extent
    (index extent parts : Std.Usize) (hparts : 0 < parts.val) (hextent : extent.val = 0) :
    partition_owner index extent parts =
      ok (core.result.Result.Err PartitionKernelError.CoordinateOutOfBounds) := by
  have hp : parts ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
  simp [partition_owner, hp, (usize_eq_zero_iff extent).2 hextent]

theorem partition_owner_oob
    (index extent parts : Std.Usize) (hparts : 0 < parts.val)
    (hextent : 0 < extent.val) (hoob : extent.val ≤ index.val) :
    partition_owner index extent parts =
      ok (core.result.Result.Err PartitionKernelError.CoordinateOutOfBounds) := by
  have hp : parts ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
  have he : extent ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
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
  wp_loop partition_owner_loop measure (fun st => st.2.val - st.1.val)
    inv (fun st => st.1.val ≤ st.2.val ∧ st.2.val ≤ parts.val ∧
      partStart extent.val parts.val st.1.val ≤ index.val ∧
      index.val < extent.val * st.2.val / parts.val)
  · rintro ⟨l, h⟩ ⟨hl_le_h, hh_le_p, hlo, hhi⟩
    dsimp only at hl_le_h hh_le_p hlo hhi
    have hl_lt_h : l.val < h.val := by
      by_contra hge; unfold partStart at hlo; rw [show l.val = h.val by omega] at hlo; omega
    have hl_lt_h_cmp : l < h := hl_lt_h
    unfold partition_owner_loop.body
    simp only [hl_lt_h_cmp, ↓reduceIte]
    wp_bind (Usize.sub_spec (x := h) (y := l) hl_le_h) => diff hdiff
    wp_bind (Usize.div_spec diff (y := 2#usize) (by decide)) => half hhalf
    have hhalf_val : half.val = (h.val - l.val) / 2 := by rw [hhalf, hdiff.1]; rfl
    have hmid_le : l.val + half.val ≤ Usize.max :=
      le_trans (by omega : l.val + half.val ≤ h.val) (usize_val_le_max h)
    wp_bind (Usize.add_spec (x := l) (y := half) hmid_le) => middle hmid
    have hmid_lt_h : middle.val < h.val := by omega
    have hmid_lt_p : middle.val < parts.val := lt_of_lt_of_le hmid_lt_h hh_le_p
    obtain ⟨start, «end», hpr_ok, hstart_val, hend_val⟩ :=
      partition_range_bounds_spec extent parts middle hparts hmid_lt_p
    simp only [hpr_ok, core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    wp_if_ult hlt_start hidx_lt_start | hstart_le_idx
    · wp_ok ⟨⟨by omega, hmid_lt_h.le.trans hh_le_p, hlo, by unfold partStart at hstart_val; omega⟩, by omega⟩
    · by_cases hge_end : index ≥ «end»
      · simp only [hge_end, ↓reduceIte]
        have hend_le_idx : «end».val ≤ index.val := hge_end
        have := usize_val_le_max h
        wp_add_one middle as low1 hlow1_val
        wp_ok ⟨⟨by omega, hh_le_p, by unfold partStart; unfold partEnd at hend_val; rw [hlow1_val]; omega, hhi⟩, by omega⟩
      · simp only [hge_end, ↓reduceIte]
        have : ¬ «end».val ≤ index.val := hge_end
        wp_ok ⟨middle, rfl, hmid_lt_p, by omega, by omega⟩
  · exact ⟨hlow_le_high, hhigh_le_parts, hlo_bound, hhi_bound⟩

theorem partition_owner_spec
    (index extent parts : Std.Usize)
    (hparts : 0 < parts.val) (hextent : 0 < extent.val) (hidx : index.val < extent.val) :
    ∃ owner : Std.Usize,
      partition_owner index extent parts = ok (core.result.Result.Ok owner) ∧
      owner.val < parts.val ∧
      partStart extent.val parts.val owner.val ≤ index.val ∧
      index.val < partEnd extent.val parts.val owner.val := by
  have hp : parts ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
  have he : extent ≠ 0#usize := by rw [ne_eq, usize_eq_zero_iff]; omega
  have hlt : ¬ index ≥ extent := by change ¬ extent.val ≤ index.val; omega
  have hspec :
      partition_owner index extent parts ⦃ res =>
        ∃ owner : Std.Usize,
          res = core.result.Result.Ok owner ∧
          owner.val < parts.val ∧
          partStart extent.val parts.val owner.val ≤ index.val ∧
          index.val < partEnd extent.val parts.val owner.val ⦄ := by
    unfold partition_owner
    simp only [hp, he, hlt, ↓reduceIte]
    exact partition_owner_loop_spec index extent parts 0#usize parts hparts (by simp) le_rfl
      (by simp [partStart]) (by rwa [Nat.mul_div_cancel extent.val hparts])
  obtain ⟨res, hres, owner, rfl, hlt_p, hlo, hhi⟩ := wp_spec_to_exists hspec
  exact ⟨owner, hres, hlt_p, hlo, hhi⟩

/-- Exact agreement between the Aeneas-extracted Rust binary search
`Impl.ScalarKernel.partition_owner` and the algorithmic model
`Algorithm.Array.SpatialRemap.AffineAndOwner.partitionOwner`. -/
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
first-principles `Spec.Array.Distribution.Partition1D` (`floorPartition1D`). -/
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

/-! ## Coverage finals (#445): one theorem per kernel over every input -/

/-- `partition_range_bounds` on every input: the two rejections, else `partStart`/`partEnd`. -/
theorem partition_range_bounds_final (length parts coordinate : Std.Usize) :
    ∃ r, partition_range_bounds length parts coordinate = ok r ∧
      if parts.val = 0 then r = .Err PartitionKernelError.ZeroPartitions
      else if parts.val ≤ coordinate.val then r = .Err PartitionKernelError.CoordinateOutOfBounds
      else ∃ start «end» : Std.Usize, r = .Ok (start, «end») ∧
        start.val = partStart length.val parts.val coordinate.val ∧
        «end».val = partEnd length.val parts.val coordinate.val := by
  by_cases h0 : parts.val = 0
  · exact ⟨_, partition_range_bounds_zero_parts length parts coordinate h0, by simp [h0]⟩
  by_cases hoob : parts.val ≤ coordinate.val
  · exact ⟨_, partition_range_bounds_oob length parts coordinate (by omega) hoob, by simp [h0, hoob]⟩
  obtain ⟨s, e, hok, hs, he⟩ := partition_range_bounds_spec length parts coordinate (by omega) (by omega)
  exact ⟨_, hok, by simp only [h0, hoob, if_false]; exact ⟨s, e, rfl, hs, he⟩⟩

/-- `affine_coordinate_axis` on every input: the extent check, then the sign check, else
`affineAxis`. -/
theorem affine_coordinate_axis_final (destination extent : Std.Usize) (sign : Std.I8)
    (offset : Std.I128) :
    ∃ r, affine_coordinate_axis destination extent sign offset = ok r ∧
      if extent.val = 0 then r = .Err AffineKernelError.InvalidExtent
      else if sign.val = 1 ∨ sign.val = -1 then ∃ src : Std.Usize, r = .Ok src ∧
        src.val = affineAxis destination.val extent.val sign.val offset.val
      else r = .Err AffineKernelError.InvalidSign := by
  by_cases h0 : extent.val = 0
  · exact ⟨_, affine_coordinate_axis_zero_extent destination extent sign offset h0, by simp [h0]⟩
  by_cases hs : sign.val = 1 ∨ sign.val = -1
  · obtain ⟨src, hok, hv⟩ := affine_coordinate_axis_spec destination extent sign offset
      (by omega) hs
    exact ⟨_, hok, by rw [ite_eq_right h0, ite_eq_left hs]; exact ⟨src, rfl, hv⟩⟩
  · obtain ⟨h1, h2⟩ := not_or.1 hs
    exact ⟨_, affine_coordinate_axis_invalid_sign destination extent sign offset (by omega) h1 h2,
      by rw [ite_eq_right h0, ite_eq_right hs]⟩

/-- `partition_owner` on every input: `ZeroPartitions`, then `CoordinateOutOfBounds` for an empty
axis or an index past it, else the owner that `partitionOwner` (its search
`partitionOwnerAux` over `0..parts`) finds. -/
theorem partition_owner_final (index extent parts : Std.Usize) :
    ∃ r, partition_owner index extent parts = ok r ∧
      if parts.val = 0 then r = .Err PartitionKernelError.ZeroPartitions
      else if extent.val = 0 ∨ extent.val ≤ index.val then
        r = .Err PartitionKernelError.CoordinateOutOfBounds
      else ∃ owner : Std.Usize, r = .Ok owner ∧
        partitionOwner index.val extent.val parts.val = some owner.val ∧
        partitionOwnerAux index.val extent.val parts.val 0 parts.val = some owner.val := by
  by_cases hp : parts.val = 0
  · exact ⟨_, partition_owner_zero_parts index extent parts hp, by simp [hp]⟩
  by_cases he : extent.val = 0
  · exact ⟨_, partition_owner_zero_extent index extent parts (by omega) he, by simp [hp, he]⟩
  by_cases hi : extent.val ≤ index.val
  · exact ⟨_, partition_owner_oob index extent parts (by omega) (by omega) hi, by simp [hp, hi]⟩
  obtain ⟨owner, hok, hown⟩ := partition_owner_eq_algorithm index extent parts (by omega)
    (by omega) (by omega)
  refine ⟨_, hok, ?_⟩
  rw [ite_eq_right hp, ite_eq_right (by omega)]
  refine ⟨owner, rfl, hown, ?_⟩
  rw [partitionOwner, ite_eq_right (by omega)] at hown
  exact hown

end PencilSpec.Impl.Array.ScalarKernelRefinement
