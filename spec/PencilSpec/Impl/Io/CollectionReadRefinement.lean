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

/-- A collection read with staged payload `packed`: `decode_members` succeeds on the validated
plan, and `readCollection` publishes exactly its members when the agreement, plan check and cleanup
gates pass, and otherwise (or when the native read failed) leaves every member as it was, as Rust,
which calls the commit only after all of them. -/
theorem readCollection_final {N : ℕ} {T E : Type} (inst : LeDecode T) (decode : Bytes → T)
    (width : Std.Usize)
    (physical_dims logical_dims memory_to_logical physical_indices logical_spatial :
      Slice Std.Usize) (packed : Slice Std.U8)
    (hcodec : DecodeValid inst decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8))
    (p : PhysicalDecodePlan N) (count perMember : Std.Usize)
    (hplan : PlanSlices (p.combined count.val) physical_dims logical_dims memory_to_logical)
    (hprod : (p.combined count.val).logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = (p.combined count.val).logical.prod * width.val)
    (htotal : perMember.val * count.val = (p.combined count.val).physical.prod)
    {S : Type} (minst : MemberSlicesMut S T) (view : S → ℕ → List T)
    (hview : MembersMut minst view count.val) (members : S) (before : Fin count.val → List T)
    (hbefore : ∀ i : Fin count.val, view members i.val = before i)
    (hlen : ∀ i : Fin count.val, (before i).length = perMember.val) :
    ∃ (pi' ls' : Slice Std.Usize) (members' : S),
      decode_members inst minst physical_dims logical_dims memory_to_logical physical_indices
          logical_spatial width packed members count perMember = ok (.Ok (), pi', ls', members') ∧
      (∀ (agreed checked cleanup : Except E Unit) (i : Fin count.val),
        ((readCollection p decode width.val perMember.val agreed (.ok (toBytes packed)) checked
          cleanup).run before).2 i =
            if agreed.isOk ∧ checked.isOk ∧ cleanup.isOk then view members' i.val else before i) ∧
      (∀ (agreed checked cleanup : Except E Unit) (err : E),
        ((readCollection p decode width.val perMember.val agreed (.error err) checked
          cleanup).run before).2 = before) := by
  obtain ⟨pi', ls', m', h, hm⟩ := commitMembers_final inst decode width physical_dims logical_dims
    memory_to_logical physical_indices logical_spatial packed hcodec p count perMember hplan hprod
    hpi hls hpacked htotal minst view hview members before hbefore hlen
  refine ⟨pi', ls', m', h, fun agreed checked cleanup i => ?_, fun agreed checked cleanup err => ?_⟩
  · unfold readCollection
    cases agreed <;> cases checked <;> cases cleanup <;> simp [hm, Except.isOk, Except.toBool] <;> rfl
  · unfold readCollection
    cases agreed <;> rfl

end PencilSpec.Impl.Io.CollectionReadRefinement
