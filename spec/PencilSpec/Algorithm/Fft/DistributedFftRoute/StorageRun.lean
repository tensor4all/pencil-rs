import PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold

/-! Rank-local runs on flat buffers: folded 1-D stages and transitions between pencils. -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun

open PencilSpec.Algorithm.Array
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)
open PencilSpec.Spec.Fft.Dft PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.R2cNd
open PencilSpec.Spec.Fft.DistributedFft (Field Coord Storage Represents)
open PencilSpec.Spec.Array.ArrayOps (Point extraEquiv)
open DistributedFftRoute.StageFold DistributedFftRoute.RouteExecution

variable {N M : ℕ}

/-- Rank `c` stores batch `e` of the logical fields `x` at its column-major slots. -/
def Holds (P : Pencil N M) (E : ℕ) (b : (Fin M → ℕ) → ℕ → ℂ) (x : ℕ → Field N) : Prop :=
  ∀ c g e, P.Owns g c → e < E → b c (e * (P.layout c).localLen + (P.layout c).off g) = x e g

/-- Two pencils that differ only in the extent of the undivided axis `a`. -/
structure LineShape (a : Fin N) (P Q : Pencil N M) : Prop where
  parts : P.parts = Q.parts
  dec : P.dec = Q.dec
  perm : P.perm = Q.perm
  shape : ∀ b ≠ a, P.globalShape b = Q.globalShape b
  undivided : ∀ t, P.dec t ≠ a

/-- One stage from a buffer folded as `[lead, n, trail]` to one folded as `[lead, m, trail]`. -/
def foldStage (lead n m : ℕ) (line : (ℕ → ℂ) → ℕ → ℂ) (b : ℕ → ℂ) (i : ℕ) : ℂ :=
  line (fun j => b ((i / lead / m * n + j) * lead + i % lead)) (i / lead % m)

variable {a : Fin N} {P Q : Pencil N M}

lemma LineShape.symm (h : LineShape a P Q) : LineShape a Q P :=
  ⟨h.parts.symm, h.dec.symm, h.perm.symm, fun b hb => (h.shape b hb).symm, h.dec ▸ h.undivided⟩

private lemma LineShape.box (h : LineShape a P Q) (c : Fin M → ℕ) (b : Fin N) (hb : b ≠ a) :
    (P.layout c).lo b = (Q.layout c).lo b ∧ (P.layout c).hi b = (Q.layout c).hi b := by
  simp [Pencil.layout, TransposeDistributed.Region.layout, Pencil.box, Pencil.axisParts,
    Pencil.axisCoord, h.parts, h.dec, h.shape b hb]

theorem foldStage_holds (h : LineShape a P Q) (E : ℕ) (line : (ℕ → ℂ) → ℕ → ℂ)
    (loc : ∀ f f' k, k < Q.globalShape a → (∀ j < P.globalShape a, f j = f' j) →
      line f k = line f' k)
    (b : (Fin M → ℕ) → ℕ → ℂ) (x : ℕ → Field N) (hb : Holds P E b x) :
    Holds Q E (fun c => let d := stageFold (Q.layout c) a E
        foldStage d.1 (P.globalShape a) d.2.1 line (b c))
      fun e g => line (fun j => x e (Function.update g a j)) (g a) := by
  intro c g e hg he
  have hlocQ : ∀ t, Q.dec t ≠ a := h.dec ▸ h.undivided
  have loP := Pencil.box_lo_of_notMem P c a h.undivided
  have hiP := Pencil.box_hi_of_notMem P c a h.undivided
  have loQ := Pencil.box_lo_of_notMem Q c a hlocQ
  have hiQ := Pencil.box_hi_of_notMem Q c a hlocQ
  have bx := h.box c
  have pp : (P.layout c).perm = (Q.layout c).perm := h.perm
  set K := P.layout c with hK
  set L := Q.layout c with hL
  have loK : K.lo a = 0 := loP
  have hiK : K.hi a = P.globalShape a := hiP
  have loL : L.lo a = 0 := loQ
  have hiL : L.hi a = Q.globalShape a := hiQ
  set p := L.perm.symm a with hp
  have Lp : L.perm p = a := by rw [hp, Equiv.apply_symm_apply]
  have ne (q) (hq : q ≠ p) : L.perm q ≠ a := fun e => hq (by rw [hp, ← e, Equiv.symm_apply_apply])
  have ext (q) (hq : q ≠ p) : K.memExt q = L.memExt q := by
    simp only [Transpose.LayoutAndLocal.Layout.memExt, Transpose.LayoutAndLocal.Layout.ext, pp,
      (bx _ (ne q hq)).1, (bx _ (ne q hq)).2]
  have idx (j) (q) (hq : q ≠ p) : K.memIdx (Function.update g a j) q = L.memIdx g q := by
    simp only [Transpose.LayoutAndLocal.Layout.memIdx, pp, Function.update_of_ne (ne q hq),
      (bx _ (ne q hq)).1]
  have mask {u v : Fin N → ℕ} (f : ℕ) (huv : ∀ q ≠ p, u q = v q) :
      maskBelow p u f = maskBelow p v f ∧ maskAbove p u f = maskAbove p v f := by
    constructor <;> funext q
    · unfold maskBelow; split_ifs with hq <;> [exact huv q hq.ne; rfl]
    · unfold maskAbove; split_ifs with hq <;> [exact huv q hq.ne'; rfl]
  have Ka : K.memExt p = P.globalShape a := by
    simp [Transpose.LayoutAndLocal.Layout.memExt, Transpose.LayoutAndLocal.Layout.ext, pp, Lp, loK, hiK]
  have La : L.memExt p = Q.globalShape a := by
    simp [Transpose.LayoutAndLocal.Layout.memExt, Transpose.LayoutAndLocal.Layout.ext, Lp, loL, hiL]
  obtain ⟨pos, hin, hk, hout, heq⟩ := foldedView_offset_eq L p E g hg.2 e he
  have kL : L.memIdx g p = g a := by simp [Transpose.LayoutAndLocal.Layout.memIdx, Lp, loL]
  have ka : g a < Q.globalShape a := by have := hg.2 a; rw [hiQ] at this; exact this.2
  have dims : stageFold L a E = (∏ q, maskBelow p L.memExt 1 q, Q.globalShape a,
      (∏ q, maskAbove p L.memExt 1 q) * E) := by simp only [stageFold, foldDims, ← hp, La]
  simp only [foldDims, La, kL] at pos hin hk hout heq
  dsimp only
  rw [dims, ← heq]
  unfold foldStage
  have dm : ∀ u i m : ℕ, i < m → (u * m + i) % m = i ∧ (u * m + i) / m = u := fun u i m hi => by
    rw [mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi, Nat.mul_add_div (by omega),
      Nat.div_eq_of_lt hi]; simp
  dsimp only
  rw [(dm _ _ _ hin).1, (dm _ _ _ hin).2, (dm _ _ _ hk).1, (dm _ _ _ hk).2]
  refine loc _ _ _ ka fun j hj => ?_
  have inK : K.inBox (Function.update g a j) := fun q => by
    by_cases e : q = a
    · subst e; rw [Function.update_self, loK, hiK]; omega
    · rw [Function.update_of_ne e, (bx q e).1, (bx q e).2]; exact hg.2 q
  obtain ⟨-, -, -, -, heq'⟩ := foldedView_offset_eq K p E _ inK e he
  have kK : K.memIdx (Function.update g a j) p = j := by
    simp [Transpose.LayoutAndLocal.Layout.memIdx, pp, Lp, loK]
  simp only [foldDims, Ka, kK, (mask 1 ext).1, (mask 1 ext).2, (mask 0 (idx j)).1,
    (mask 0 (idx j)).2] at heq'
  rw [heq']
  exact hb c _ e ⟨fun t => h.parts ▸ hg.1 t, inK⟩ he

open Classical in
/-- Input buffers exist for all logical fields. -/
theorem holds_exists (P : Pencil N M) (E : ℕ) (x : ℕ → Field N) : ∃ b, Holds P E b x := by
  let at_ (c : Fin M → ℕ) (k : ℕ) (v : (Fin N → ℕ) × ℕ) : Prop :=
    P.Owns v.1 c ∧ TransposeDistributed.dstSlot P c v.2 v.1 = k
  refine ⟨fun c k => if h : ∃ v, at_ c k v then x h.choose.2 h.choose.1 else 0, fun c g e hg _ => ?_⟩
  have h : ∃ v, at_ c (e * (P.layout c).localLen + (P.layout c).off g) v := ⟨(g, e), hg, rfl⟩
  dsimp only
  rw [dite_eq_left h]
  obtain ⟨own, slot⟩ := h.choose_spec
  obtain ⟨he, hg'⟩ := TransposeExchange.dstSlot_inj P c own.2 hg.2 slot
  rw [he, hg']

/-! ## Transitions -/

private lemma sameBox (shape : P.globalShape = Q.globalShape) (parts : P.parts = Q.parts)
    (dec : P.dec = Q.dec) (c : Fin M → ℕ) :
    Transpose.LayoutAndLocal.SameBox (P.layout c) (Q.layout c) := by
  refine ⟨fun a => ?_, fun a => ?_⟩ <;>
    simp [Pencil.layout, TransposeDistributed.Region.layout, Pencil.box, Pencil.axisParts,
      Pencil.axisCoord, shape, parts, dec]

/-- Two pencils that one transition connects. -/
def Moves (P Q : Pencil N M) : Prop :=
  P = Q ∨ (P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec) ∨
    ∃ t, DecompChange P Q t

lemma Moves.symm (h : Moves P Q) : Moves Q P := by
  rcases h with h | ⟨h1, h2, h3⟩ | ⟨t, h⟩
  · exact .inl h.symm
  · exact .inr (.inl ⟨h1.symm, h2.symm, h3.symm⟩)
  · exact .inr (.inr ⟨t, h.shape.symm, h.parts.symm, fun t' ht => (h.off t' ht).symm, h.changed.symm⟩)

open Classical in
/-- `run_transition`: keep the buffers, reorder each rank's box, or pack, exchange and unpack. A
slot that no element maps to becomes 0. -/
noncomputable def moveBuf (E : ℕ) (P Q : Pencil N M) (b : (Fin M → ℕ) → ℕ → ℂ) :
    (Fin M → ℕ) → ℕ → ℂ :=
  if P = Q then b
  else if h : P.globalShape = Q.globalShape ∧ P.parts = Q.parts ∧ P.dec = Q.dec then
    fun c slot => if hs : slot < (Q.layout c).localLen * E then
      Transpose.LayoutAndLocal.localTransposeAt (P.layout c) (Q.layout c)
        (sameBox h.1 h.2.1 h.2.2 c) E (b c) ⟨slot, hs⟩ else 0
  else if h : ∃ t, DecompChange P Q t then
    TransposeExchange.distributedDstBuf P Q h.choose h.choose_spec E b 0
  else fun _ _ => 0

theorem moveBuf_holds (m : Moves P Q) (E : ℕ) (b : (Fin M → ℕ) → ℕ → ℂ) (x : ℕ → Field N)
    (hb : Holds P E b x) : Holds Q E (moveBuf E P Q b) x := by
  intro c g e hg he
  unfold moveBuf
  split_ifs with h1 h2 h3
  · subst h1; exact hb c g e hg he
  · have same := sameBox h2.1 h2.2.1 h2.2.2 c
    have inP : (P.layout c).inBox g := fun a => by rw [same.1 a, same.2 a]; exact hg.2 a
    have := Transpose.LayoutAndLocal.localTranspose_refines_spec (P.layout c) (Q.layout c) same E
      (b c) 0 ⟨(g, e), inP, he⟩
    exact this.trans (hb c g e ⟨fun t => h2.2.1 ▸ hg.1 t, inP⟩ he)
  · have inside : ∀ a, g a < P.globalShape a := fun a => by
      rw [h3.choose_spec.shape]; exact ((Pencil.toPencilDist_owns_iff Q c g).mpr hg).2.1 a
    obtain ⟨cs, own, -⟩ := Pencil.owns_existsUnique P g inside
    exact ((TransposeExchange.distributedTranspose_refines_spec P Q _ h3.choose_spec E b 0).2 g
      inside cs c ((Pencil.toPencilDist_owns_iff P cs g).mpr own)
      ((Pencil.toPencilDist_owns_iff Q c g).mpr hg) e he).trans (hb cs g e own he)
  · rcases m with m | m | m
    exacts [absurd m h1, absurd m h2, absurd m h3]

/-! ## Stages -/

/-- The 1-D transform of one line. -/
noncomputable def lineOp (n : ℕ) (op : StageOp) (scale : ℝ) (f : ℕ → ℂ) (k : ℕ) : ℂ :=
  match op with
  | .line K => (scale : ℂ) * ∑ j ∈ Finset.range n, f j * K j k
  | .r2c => (scale : ℂ) * r2c n (fun j => (f j).re) k
  | .c2r => ((scale * c2r n f k : ℝ) : ℂ)

/-- Stored line lengths before and after a stage of logical length `n`. -/
def lineLens (n : ℕ) : StageOp → ℕ × ℕ
  | .line _ => (n, n)
  | .r2c => (n, halfSpectrumLen n)
  | .c2r => (halfSpectrumLen n, n)

private lemma run_eq_lineOp (full : Coord N) (s : ExecStage N) (x : Field N) : s.run full x =
    fun g => lineOp (full s.axis) s.op s.scale (fun j => x (Function.update g s.axis j)) (g s.axis) := by
  funext g; rcases s with ⟨a, _ | _ | _, c⟩ <;> rfl

private lemma lineOp_congr (n : ℕ) (op : StageOp) (c : ℝ) (f f' : ℕ → ℂ) (k : ℕ)
    (h : ∀ j < (lineLens n op).1, f j = f' j) : lineOp n op c f k = lineOp n op c f' k := by
  cases op with
  | line K =>
    simp only [lineOp]
    rw [Finset.sum_congr rfl fun j hj => by rw [h j (Finset.mem_range.mp hj)]]
  | r2c =>
    simp only [lineOp, r2c, dft]
    rw [Finset.sum_congr rfl fun j hj => by rw [h j (Finset.mem_range.mp hj)]]
  | c2r =>
    have ext (j) (hj : j ∈ Finset.range n) : c2rExtend n f j = c2rExtend n f' j := by
      have hj := Finset.mem_range.mp hj
      unfold c2rExtend
      split_ifs with e
      · exact h j e
      · rw [h (n - j) (by simp only [lineLens, halfSpectrumLen]; omega)]
    simp only [lineOp, c2r]
    rw [Finset.sum_congr rfl fun j hj => by rw [ext j hj]]

/-! ## Runs -/

/-- One action of a rank-local run and the pencil that its result is stored on. -/
inductive RankOp (N M : ℕ)
  | move (dst : Pencil N M)
  | stage (dst : Pencil N M) (s : ExecStage N)

noncomputable def runActions (full : Coord N) (E : ℕ) :
    Pencil N M → List (RankOp N M) → ((Fin M → ℕ) → ℕ → ℂ) → (Fin M → ℕ) → ℕ → ℂ
  | _, [], b => b
  | P, .move Q :: l, b => runActions full E Q l (moveBuf E P Q b)
  | P, .stage Q s :: l, b => runActions full E Q l fun c =>
      let d := stageFold (Q.layout c) s.axis E
      foldStage d.1 (P.globalShape s.axis) d.2.1 (lineOp (full s.axis) s.op s.scale) (b c)

def finalPencil : Pencil N M → List (RankOp N M) → Pencil N M
  | P, [] => P
  | _, .move Q :: l | _, .stage Q _ :: l => finalPencil Q l

def stagesOf : List (RankOp N M) → List (ExecStage N)
  | [] => []
  | .move _ :: l => stagesOf l
  | .stage _ s :: l => s :: stagesOf l

/-- Every move is one transition and every stage reads and writes whole lines. -/
def ActionsOk (full : Coord N) : Pencil N M → List (RankOp N M) → Prop
  | _, [] => True
  | P, .move Q :: l => Moves P Q ∧ ActionsOk full Q l
  | P, .stage Q s :: l => LineShape s.axis P Q ∧
      (P.globalShape s.axis, Q.globalShape s.axis) = lineLens (full s.axis) s.op ∧ ActionsOk full Q l

theorem runActions_holds (full : Coord N) (E : ℕ) (l : List (RankOp N M)) (P : Pencil N M)
    (ok : ActionsOk full P l) (b : (Fin M → ℕ) → ℕ → ℂ) (x : ℕ → Field N) (hb : Holds P E b x) :
    Holds (finalPencil P l) E (runActions full E P l b)
      fun e => executeStages full (stagesOf l) (x e) := by
  induction l generalizing P b x with
  | nil => exact hb
  | cons a l ih =>
    cases a with
    | move Q => exact ih Q ok.2 _ x (moveBuf_holds ok.1 E b x hb)
    | stage Q s =>
      refine ih Q ok.2.2 _ (fun e => s.run full (x e)) ?_
      simp only [run_eq_lineOp]
      exact foldStage_holds ok.1 E (lineOp (full s.axis) s.op s.scale) (fun f f' k _ h =>
        lineOp_congr _ _ _ _ _ k fun j hj => h j (by have := ok.2.1; rw [← this] at hj; exact hj)) b x hb

lemma finalPencil_append (l₁ l₂ : List (RankOp N M)) (P : Pencil N M) :
    finalPencil P (l₁ ++ l₂) = finalPencil (finalPencil P l₁) l₂ := by
  induction l₁ generalizing P with
  | nil => rfl
  | cons a l ih => cases a <;> exact ih _

lemma actionsOk_append (full : Coord N) (l₁ l₂ : List (RankOp N M)) (P : Pencil N M) :
    ActionsOk full P (l₁ ++ l₂) ↔ ActionsOk full P l₁ ∧ ActionsOk full (finalPencil P l₁) l₂ := by
  induction l₁ generalizing P with
  | nil => simp [ActionsOk, finalPencil]
  | cons a l ih => cases a <;> simp [ActionsOk, finalPencil, ih, and_assoc]

lemma stagesOf_append (l₁ l₂ : List (RankOp N M)) :
    stagesOf (l₁ ++ l₂) = stagesOf l₁ ++ stagesOf l₂ := by
  induction l₁ with
  | nil => rfl
  | cons a l ih => cases a <;> simp [stagesOf, ih]

/-! ## Storage of the specification -/
/-- The slot of a stored point: batch, then column-major offset in memory order. -/
def slotOf (P : Pencil N M) (extra : List ℕ) (c : Fin M → ℕ) (i : Point P.toPencilDist c extra) : ℕ :=
  (extraEquiv extra ⟨i.val.2, i.property.2⟩).val * (P.layout c).localLen + (P.layout c).off i.val.1

open Classical in
/-- `Pencil::local_len`; a coordinate outside the process grid stores nothing. -/
noncomputable def rankLen (P : Pencil N M) (c : Fin M → ℕ) : ℕ :=
  if P.Valid c then (P.layout c).localLen else 0

private lemma slotOf_bijective (P : Pencil N M) (extra : List ℕ) (c : Fin M → ℕ) :
    ∃ lt : ∀ i, slotOf P extra c i < rankLen P c * extra.prod,
      Function.Bijective fun i => (⟨slotOf P extra c i, lt i⟩ : Fin (rankLen P c * extra.prod)) := by
  have own (i : Point P.toPencilDist c extra) := (Pencil.toPencilDist_owns_iff P c i.val.1).mp i.property.1
  refine ⟨fun i => ?_, fun i j h => ?_, fun k => ?_⟩
  · rw [rankLen, ite_eq_left (own i).1]
    exact TransposeDistributed.dstSlot_lt P c (own i).2 (extraEquiv extra ⟨i.val.2, i.property.2⟩).isLt
  · obtain ⟨he, hg⟩ := TransposeExchange.dstSlot_inj P c (own i).2 (own j).2 (congrArg Fin.val h)
    have := congrArg Subtype.val ((extraEquiv extra).injective (Fin.ext he))
    exact Subtype.ext (Prod.ext hg this)
  · obtain ⟨k, hk⟩ := k
    by_cases valid : P.Valid c
    · rw [rankLen, ite_eq_left valid] at hk
      set L := P.layout c with hL
      have pos : 0 < L.localLen := Nat.pos_of_ne_zero fun h => by simp [h] at hk
      have ext : ∀ a, 0 < L.ext a := fun a => Nat.pos_of_ne_zero fun h =>
        pos.ne' (Finset.prod_eq_zero (Finset.mem_univ a) h)
      obtain ⟨g, hg, hoff⟩ := L.off_exists ext (k % L.localLen) (Nat.mod_lt _ pos)
      let e : Fin extra.prod := ⟨k / L.localLen, Nat.div_lt_of_lt_mul hk⟩
      let v := (extraEquiv extra).symm e
      refine ⟨⟨(g, v.val), (Pencil.toPencilDist_owns_iff P c g).mpr ⟨valid, hg⟩, v.property⟩,
        Fin.ext ?_⟩
      show (extraEquiv extra v).val * L.localLen + L.off g = k
      rw [show extraEquiv extra v = e from Equiv.apply_symm_apply _ _, hoff]
      exact Nat.div_add_mod' k L.localLen
    · simp [rankLen, valid] at hk

/-- The buffers `b` as storage of the specification. -/
noncomputable def storageOf (P : Pencil N M) (extra : List ℕ) (b : (Fin M → ℕ) → ℕ → ℂ) :
    Storage P.toPencilDist extra where
  len := rankLen P
  layout c := ⟨Equiv.ofBijective _ (slotOf_bijective P extra c).2⟩
  buf c k := b c k

theorem represents_iff (P : Pencil N M) (extra : List ℕ) (b : (Fin M → ℕ) → ℕ → ℂ)
    (x : ℕ → Field N) : Represents (storageOf P extra b) (fun e => x e) ↔ Holds P extra.prod b x := by
  constructor
  · intro h c g e hg he
    let v := (extraEquiv extra).symm ⟨e, he⟩
    have := h c ⟨(g, v.val), (Pencil.toPencilDist_owns_iff P c g).mpr hg, v.property⟩
    change b c ((extraEquiv extra v).val * (P.layout c).localLen + (P.layout c).off g) =
      x (extraEquiv extra v).val g at this
    rwa [show extraEquiv extra v = ⟨e, he⟩ from Equiv.apply_symm_apply _ _] at this
  · intro h c i
    exact h c i.val.1 _ ((Pencil.toPencilDist_owns_iff P c i.val.1).mp i.property.1)
      (extraEquiv extra ⟨i.val.2, i.property.2⟩).isLt

end PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun
