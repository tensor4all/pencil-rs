import PencilSpec.Spec.Distribution

/-!
# First-principles local and distributed transpose contracts

Defines what any valid local or distributed transpose must satisfy
independently of packed peer buffers (`PeerSlot`), `skip_self` shortcuts, or
strided loop cursors (`RegionWalk`):

- `LocalTransposePreservesValues`: every owned logical point `(g, e)` keeps its
  value across a change of local storage layout on the same box.
- `DistributedTransposePreservesValues`: every global `(g, e)` owned by source
  rank `cs` and destination rank `cd` lands at `cd`'s slot for `(g, e)` with
  `cs`'s source value, and every destination slot originates from a unique
  `(g, e)` (`UniqueValueOrigin`).
- API state-preservation boundaries: ordinary preflight rejection leaves
  caller buffers unchanged (`PreflightFailurePreservesState`), successful
  in-place execution preserves the excess registered tail
  (`InPlaceSuccessPreservesTail`), and callback value guarantees hold at the
  pre-callback boundary (`PreCallbackValueBoundary`); MPI failure and
  arbitrary panic rollback are explicitly outside this contract.

This module imports only `Spec.Distribution`.
-/

namespace PencilSpec.Spec.Transpose

open PencilSpec.Spec.Distribution

/-- Logical value preservation for a local transpose (same owned spatial box,
changed local memory layout). -/
def LocalTransposePreservesValues {Point α : Type}
    (srcSlot dstSlot : Point → ℕ) (srcBuf dstBuf : ℕ → α) : Prop :=
  ∀ p, dstBuf (dstSlot p) = srcBuf (srcSlot p)

/-- Logical value preservation for a distributed transpose between two
distributions over the same global spatial shape (explicitly requiring
`PS.globalShape = PD.globalShape` so dropping trailing elements is rejected). -/
def DistributedTransposePreservesValues {N M : ℕ} {α : Type}
    (PS PD : PencilDist N M)
    (srcSlot dstSlot : (Fin M → ℕ) → (Fin N → ℕ) → ℕ → ℕ)
    (srcBuf dstBuf : (Fin M → ℕ) → ℕ → α)
    (extra : ℕ) : Prop :=
  PS.globalShape = PD.globalShape ∧
  ∀ g, PS.ValidGlobal g →
    ∀ cs cd, PS.Owns cs g → PD.Owns cd g →
      ∀ e < extra, dstBuf cd (dstSlot cd g e) = srcBuf cs (srcSlot cs g e)

/-- Every occupied destination slot corresponds to at most one `(g, e)` pair
(unique value origin). -/
def UniqueValueOrigin {N M : ℕ}
    (PD : PencilDist N M) (cd : Fin M → ℕ) (extra : ℕ)
    (dstSlot : (Fin N → ℕ) → ℕ → ℕ) : Prop :=
  ∀ g₁ g₂, PD.Owns cd g₁ → PD.Owns cd g₂ →
    ∀ e₁ < extra, ∀ e₂ < extra,
      dstSlot g₁ e₁ = dstSlot g₂ e₂ → g₁ = g₂ ∧ e₁ = e₂

/-- Ordinary preflight failure leaves destination storage and active state
unchanged. -/
def PreflightFailurePreservesState {State : Type}
    (before after : State) : Prop :=
  after = before

/-- Successful in-place execution writes the active region `0 ..< activeLen`
and preserves any excess registered tail `activeLen ≤ i < cap`. -/
def InPlaceSuccessPreservesTail {α : Type}
    (activeLen cap : ℕ) (before after expected : ℕ → α) : Prop :=
  (∀ i < activeLen, after i = expected i) ∧
  (∀ i, activeLen ≤ i → i < cap → after i = before i)

/-- Pre-callback boundary: the destination buffer visible at callback entry
holds the transposed values; post-callback mutations or poisoned state after
a callback error are governed by the callback protocol rather than this
predicate. -/
def PreCallbackValueBoundary {α : Type}
    (activeLen : ℕ) (preCallbackBuf expected : ℕ → α) : Prop :=
  ∀ i < activeLen, preCallbackBuf i = expected i

end PencilSpec.Spec.Transpose
