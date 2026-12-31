import Aeneas
import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Impl.Io.IndexDecodeRefinement

/-! Refinement of the collection reads (`mpi_io.rs::read_mpi_inner`, `hdf5_io.rs::read_hdf5_inner`,
`named_mpi.rs::read_named_target`) against `Algorithm.Io.Collections.readCollection` (#445, 8c):
each entry agrees, reads the payload, prepares the decode plan and passes the cleanup gate in that
order, and only then calls `ReadTarget::commit`, whose `decode_members` kernel decodes the staged
payload into every member. -/
namespace PencilSpec.Impl.Io.CollectionReadRefinement

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Io.IoFormat PencilSpec.Algorithm.Io.Collections
open PencilSpec.Impl.IndexDecodeKernel PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.Io.IntegerCodecRefinement
open PencilSpec.Impl.Io.IndexDecodeRefinement
open PencilSpec.Impl.Io.IoCommon (toBytes)

/-- A collection read over the members of `collections::prepare_read`, staged as each entry runs
it: a failing agreement, native read, plan check or cleanup gate leaves every member as it was.
Only after the agreements does the native read stage `packed`; only after the plan check do the
decode plan's slices exist; only after the cleanup gate does `ReadTarget::commit` reach the member
slices, where `decode_members` succeeds and `readCollection` publishes exactly its members. -/
theorem readCollection_final {N : ℕ} {T E : Type} (inst : LeDecode T) (decode : Bytes → T)
    (width : Std.Usize)
    (hcodec : DecodeValid inst decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8))
    (p : PhysicalDecodePlan N) (count perMember : Std.Usize)
    (hprod : (p.combined count.val).logical.prod ≤ Usize.max)
    (htotal : perMember.val * count.val = (p.combined count.val).physical.prod)
    (before : Fin count.val → List T)
    (hlen : ∀ i : Fin count.val, (before i).length = perMember.val)
    (agreed : Except E Unit) (payload : Except E Bytes) (checked cleanup : Except E Unit) :
    (¬ (agreed.isOk ∧ payload.isOk ∧ checked.isOk ∧ cleanup.isOk) →
      ((readCollection p decode width.val perMember.val agreed payload checked cleanup).run
        before).2 = before) ∧
    (agreed.isOk → ∀ packed : Slice Std.U8, payload = .ok (toBytes packed) →
      checked.isOk →
      ∀ (physical_dims logical_dims memory_to_logical physical_indices logical_spatial :
        Slice Std.Usize),
        PlanSlices (p.combined count.val) physical_dims logical_dims memory_to_logical →
        physical_indices.length = physical_dims.length → logical_spatial.length = N →
        packed.length = (p.combined count.val).logical.prod * width.val →
      cleanup.isOk →
      ∀ {S : Type} (minst : MemberSlicesMut S T) (view : S → ℕ → List T),
        MembersMut minst view count.val → ∀ members : S,
        (∀ i : Fin count.val, view members i.val = before i) →
        ∃ (pi' ls' : Slice Std.Usize) (members' : S),
          decode_members inst minst physical_dims logical_dims memory_to_logical physical_indices
              logical_spatial width packed members count perMember =
            ok (.Ok (), pi', ls', members') ∧
          ∀ i : Fin count.val,
            ((readCollection p decode width.val perMember.val agreed payload checked cleanup).run
              before).2 i = view members' i.val) := by
  refine ⟨fun h => ?_, fun ha packed hpay hc physical_dims logical_dims memory_to_logical
    physical_indices logical_spatial hplan hpi hls hpacked hcl S minst view hview members
    hbefore => ?_⟩
  · unfold readCollection
    cases agreed <;> cases payload <;> cases checked <;> cases cleanup <;>
      first | rfl | (exfalso; exact h (by simp [Except.isOk, Except.toBool]))
  · obtain ⟨pi', ls', m', hd, hm⟩ := commitMembers_final inst decode width physical_dims
      logical_dims memory_to_logical physical_indices logical_spatial packed hcodec p count
      perMember hplan hprod hpi hls hpacked htotal minst view hview members before hbefore hlen
    refine ⟨pi', ls', m', hd, fun i => ?_⟩
    subst hpay
    unfold readCollection
    cases agreed <;> cases checked <;> cases cleanup <;>
      simp_all [hm, Except.isOk, Except.toBool] <;> rfl

end PencilSpec.Impl.Io.CollectionReadRefinement
