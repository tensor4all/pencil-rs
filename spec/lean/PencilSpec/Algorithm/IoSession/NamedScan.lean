import PencilSpec.Spec.IoSession
import PencilSpec.Algorithm.IoFormat

/-! Named MPI records. Native reads supply header fields and byte slices. A
failed read is distinct from a successful read of malformed metadata. -/
namespace PencilSpec.Algorithm.IoSession.NamedScan

open PencilSpec.Spec.IoSession PencilSpec.Spec.IoPersistence IoFormat

def wordMax : ℕ := 2^64 - 1

def recordLayout (n e metadata : ℕ) : Bool :=
  decide (0 < n ∧ n + e ≤ 1024 ∧ metadata = 16 + (n + e) * 8)

structure Fields where
  name : Bytes
  typ : ℕ
  width : ℕ
  global : List ℕ
  extra : List ℕ
  deriving DecidableEq

def Fields.meta (f : Fields) := 16 + (f.global.length + f.extra.length) * 8

def validName (name : Bytes) : Bool :=
  !name.isEmpty && decide (name.length ≤ PublicNamedKeyMax) && !name.contains 0 &&
    (String.fromUTF8? ⟨name.toArray⟩).isSome

private def checkedScalar (f : Fields) : Option (ℕ × Bool) := do
  guard (validName f.name)
  guard (f.typ ≤ wordMax ∧ f.width ≤ wordMax)
  guard ((f.global ++ f.extra).all (· ≤ wordMax))
  let elements ← checkedPrefix wordMax 1 (f.global ++ f.extra)
  let status := scalarStatusImpl .namedMpi f.typ f.width
  guard (status ≠ .unknown)
  let bytes := elements * f.width
  guard (bytes ≤ wordMax)
  return (bytes, status == .supported)

def checkRecord (f : Fields) (metadata : ℕ) (payload : Option ℕ) : Option (ℕ × Bool) := do
  guard (recordLayout f.global.length f.extra.length metadata)
  let pair ← checkedScalar f
  guard (payload = none ∨ payload = some pair.1)
  return pair

def acceptRecord (f : Fields) : Option ℕ := do
  let (bytes, supported) ← checkRecord f f.meta none
  guard supported
  return bytes

/-- After the two separate zero-first counts, the writer rechecks the wire
prefixes only if the combined count is zero. -/
def writerCheckedProduct (global extra : List ℕ) : Option ℕ := do
  let x ← elementCountImpl wordMax global
  let y ← elementCountImpl wordMax extra
  guard (x * y ≤ wordMax)
  if x * y = 0 then checkedPrefix wordMax 1 (global ++ extra) else some (x * y)

private theorem count_eq (ds : List ℕ) : elementCountImpl wordMax ds =
    if ds.prod ≤ wordMax then some ds.prod else none := by
  rw [show elementCountImpl wordMax ds = _ from elementCountImpl_refines_spec (by decide) ds]
  split
  · rename_i hz; rw [List.prod_eq_zero hz]; simp
  · rfl

private theorem prefix_nonzero (ds : List ℕ) (nz : ds.prod ≠ 0) :
    checkedPrefix wordMax 1 ds = if ds.prod ≤ wordMax then some ds.prod else none := by
  rw [← count_eq, elementCountImpl, ite_eq_right (fun h => nz (List.prod_eq_zero h))]

theorem writer_product_iff (global extra : List ℕ) (hg : global.prod ≤ wordMax)
    (he : extra.prod ≤ wordMax) :
    writerCheckedProduct global extra = checkedPrefix wordMax 1 (global ++ extra) := by
  rw [writerCheckedProduct, count_eq, count_eq, ite_eq_left hg, ite_eq_left he]
  by_cases z : global.prod * extra.prod = 0
  · simp only [Option.bind_eq_bind, Option.bind, z]; simp
  · rw [prefix_nonzero _ (by rwa [List.prod_append]), List.prod_append]
    by_cases fits : global.prod * extra.prod ≤ wordMax <;> simp [fits]

def writerAccepts (f : Fields) (offset : ℕ) : Prop :=
  validName f.name = true ∧ recordLayout f.global.length f.extra.length f.meta = true ∧
  scalarStatusImpl .namedMpi f.typ f.width = .supported ∧
  ∃ n, writerCheckedProduct f.global f.extra = some n ∧
    offset + 72 + f.name.length + f.meta + n * f.width + 8 < 2^63

theorem writer_implies_scanner_checkedProduct {f : Fields} {offset : ℕ}
    (h : writerAccepts f offset) : ∃ n, checkedPrefix wordMax 1 (f.global ++ f.extra) = some n := by
  obtain ⟨_, _, _, n, ok, _⟩ := h
  refine ⟨n, ?_⟩
  have hg : f.global.prod ≤ wordMax := by
    by_contra bad; simp [writerCheckedProduct, count_eq, bad] at ok
  have he : f.extra.prod ≤ wordMax := by
    by_contra bad; simp [writerCheckedProduct, count_eq, hg, bad] at ok
  rwa [← writer_product_iff _ _ hg he]

structure Record where
  fields : Fields
  payloadOffset : ℕ
  deriving DecidableEq

structure Candidate where
  fields : Fields
  magicVersionOk : Bool := true
  reserved : ℕ := 0
  metadataLen : ℕ
  payload : ℕ
  total : ℕ
  headerRead : Bool := true
  bodyRead : Bool := true
  markerRead : Bool := true
  committed : Bool := true

structure Container where
  size : ℕ
  fits : size < 2^63
  headerRead : Bool := true
  headerValid : Bool := true
  atOffset : ℕ → Candidate

inductive ScanStatus where
  | containerHeader | metadataRead | recordLimit | unsupportedScalar (code : ℕ)
  | catalogBytes | decode | agreement
  deriving DecidableEq

def validHeader (size p : ℕ) (a : Candidate) : Prop :=
  a.magicVersionOk = true ∧ a.reserved = 0 ∧ 0 < a.fields.name.length ∧
  a.fields.name.length ≤ PublicNamedKeyMax ∧ a.metadataLen ≤ 1024 * 1024 ∧
  p + a.total ≤ size ∧ p + a.total < 2^63 ∧
  a.total = 72 + a.fields.name.length + a.metadataLen + a.payload + 8

instance (size p : ℕ) (a : Candidate) : Decidable (validHeader size p a) := by
  unfold validHeader; infer_instance

def Candidate.record (a : Candidate) (p : ℕ) : Record :=
  ⟨a.fields, p + 72 + a.fields.name.length + a.metadataLen⟩

/-- A structural check on a catalog entry, without a second name set. -/
def nextOffset (size p : ℕ) (r : Record) : Option ℕ := do
  let f := r.fields
  guard (r.payloadOffset = p + 72 + f.name.length + f.meta)
  let bytes ← acceptRecord f
  let stop := r.payloadOffset + bytes + 8
  guard (stop ≤ size ∧ stop < 2^63)
  return stop

inductive Decision where
  | stop | fail (status : ScanStatus) | advance (record : Record) (next : ℕ)

def Decision.toCatalogScalarOutcome : Decision → Option CatalogScalarOutcome
  | .advance _ _ => some .accept
  | .fail (.unsupportedScalar _) => some .unsupportedScalar
  | .stop => some .invalidTail
  | .fail _ => none

theorem Decision.toCatalogScalarOutcome_stop :
    Decision.stop.toCatalogScalarOutcome = some .invalidTail := rfl

def inspect (c : Container) (seen : List Bytes) (p : ℕ) : Decision :=
  let a := c.atOffset p
  if c.size - p < 72 then .stop
  else if !a.headerRead then .fail .metadataRead
  else if ¬ validHeader c.size p a then .stop
  else if !a.bodyRead then .fail .metadataRead
  else if a.fields.name ∈ seen then .stop
  else match checkRecord a.fields a.metadataLen (some a.payload) with
    | none => .stop
    | some (_, supported) =>
      if !a.markerRead then .fail .metadataRead
      else if !a.committed then .stop
      else if !supported then .fail (.unsupportedScalar a.fields.typ)
      else .advance (a.record p) (p + a.total)

theorem advance_valid {c : Container} {seen p r q}
    (h : inspect c seen p = .advance r q) :
    p + 105 ≤ q ∧ q ≤ c.size ∧ r.fields.name ∉ seen ∧ nextOffset c.size p r = some q := by
  generalize ha : c.atOffset p = a at *
  unfold inspect at h
  rw [ha] at h
  dsimp only at h
  iterate 5
    split at h
    · contradiction
  cases check : checkRecord a.fields a.metadataLen (some a.payload) with
  | none => rw [check] at h; contradiction
  | some pair =>
    obtain ⟨bytes, supported⟩ := pair
    rw [check] at h
    cases supported <;> simp only [Bool.not_false, Bool.not_true] at h <;> split_ifs at h
    cases h
    exact finish bytes check (not_not.mp ‹¬¬validHeader c.size p a›) ‹a.fields.name ∉ seen›
where
  finish {a : Candidate} (bytes : ℕ)
      (check : checkRecord a.fields a.metadataLen (some a.payload) = some (bytes, true))
      (header : validHeader c.size p a) (fresh : a.fields.name ∉ seen) :
      p + 105 ≤ p + a.total ∧ p + a.total ≤ c.size ∧ (a.record p).fields.name ∉ seen ∧
      nextOffset c.size p (a.record p) = some (p + a.total) := by
    obtain ⟨_, _, namePos, _, _, fits, repr, total⟩ := header
    have layout : a.metadataLen = a.fields.meta ∧ 24 ≤ a.metadataLen := by
      by_cases valid : recordLayout a.fields.global.length a.fields.extra.length a.metadataLen = true
      · simp only [recordLayout, decide_eq_true_eq] at valid
        unfold Fields.meta; exact ⟨valid.2.2, by omega⟩
      · simp [checkRecord, valid] at check
    have payload : checkRecord a.fields a.fields.meta none = some (a.payload, true) := by
      rw [layout.1] at check
      cases eq : checkedScalar a.fields with
      | none => simp [checkRecord, eq] at check
      | some pair =>
        by_cases ok : recordLayout a.fields.global.length a.fields.extra.length a.fields.meta = true
        · by_cases right : a.payload = pair.1
          · simp [checkRecord, eq, ok, right] at check ⊢
            rw [check]
          · simp [checkRecord, eq, ok, right] at check
        · simp [checkRecord, eq, ok] at check
    refine ⟨by omega, fits, fresh, ?_⟩
    simp only [nextOffset, Candidate.record, acceptRecord, payload, layout.1]
    simp only [layout.1] at total
    have eq : p + 72 + a.fields.name.length + a.fields.meta + a.payload + 8 = p + a.total := by omega
    norm_num at repr
    simp [eq, fits, repr]

private theorem checkRecord_some_facts (f : Fields) (metadata payload bytes : ℕ)
    (supported : Bool) (h : checkRecord f metadata (some payload) = some (bytes, supported)) :
    recordLayout f.global.length f.extra.length metadata = true ∧
    validName f.name = true ∧ f.typ ≤ wordMax ∧ f.width ≤ wordMax ∧
    (∀ d ∈ f.global ++ f.extra, d ≤ wordMax) ∧
    ∃ elems, checkedPrefix wordMax 1 (f.global ++ f.extra) = some elems ∧
      elems * f.width = bytes ∧ payload = bytes ∧ bytes ≤ wordMax ∧
      scalarStatusImpl .namedMpi f.typ f.width ≠ .unknown ∧
      supported = (scalarStatusImpl .namedMpi f.typ f.width == .supported) := by
  unfold checkRecord at h
  simp only [bind, Option.bind_eq_some_iff] at h
  rcases h with ⟨_, hLayout, pair, hScalar, _, hPayload, hOutput⟩
  simp [guard] at hLayout hPayload
  cases pair with
  | mk elems scalarSupported =>
    unfold checkedScalar at hScalar
    simp only [bind, Option.bind_eq_some_iff, guard, pure, Option.failure_eq_none,
      Option.some.injEq] at hScalar
    rcases hScalar with ⟨_, hName, _, hBound, _, hDims, product, hProduct, _, hKnown,
      _, hByteBound, hValue⟩
    simp at hName hBound hDims hKnown hByteBound hValue hOutput hPayload
    have hDimsAll : ∀ d ∈ f.global ++ f.extra, d ≤ wordMax := by
      intro d hd
      rcases List.mem_append.mp hd with hg | he
      · exact hDims.1 d hg
      · exact hDims.2 d he
    have hprodBytes : product * f.width = bytes := hValue.1.trans hOutput.1
    have hpayload : payload = bytes := hPayload.trans hOutput.1
    have hbytes : bytes ≤ wordMax := hprodBytes ▸ hByteBound
    exact ⟨hLayout, hName, hBound.1, hBound.2, hDimsAll,
      ⟨product, hProduct, hprodBytes, hpayload, hbytes, hKnown, (hValue.2.trans hOutput.2).symm⟩⟩

private theorem namedRecordValid_true_checkRecord (f : Fields) (headerFramed : Bool)
    (seen : List Bytes) (metadata payload : ℕ) (committed : Bool)
    (hvalid : namedCatalogRecordValid wordMax headerFramed (validName f.name) seen f.name
      f.global f.extra metadata payload f.typ f.width committed = true)
    (hknown : scalarStatusImpl .namedMpi f.typ f.width ≠ .unknown) :
    ∃ bytes supported, checkRecord f metadata (some payload) = some (bytes, supported) := by
  cases hp : checkedPrefixProduct wordMax 1 (f.global ++ f.extra) with
  | none => simp [namedCatalogRecordValid, hp] at hvalid
  | some elems =>
    simp only [namedCatalogRecordValid, hp, Bool.and_eq_true, decide_eq_true_eq] at hvalid
    rcases hvalid with ⟨hrest, _⟩
    rcases hrest with ⟨hrest, hpayload⟩
    rcases hrest with ⟨hrest, hbounds⟩
    rcases hrest with ⟨hrest, hlayout⟩
    rcases hrest with ⟨hrest, _⟩
    rcases hrest with ⟨_, hname⟩
    have hprefix : checkedPrefix wordMax 1 (f.global ++ f.extra) = some elems := by
      rw [checkedPrefix_refines_checkedPrefixProduct, hp]
    have hDimsCheck : (f.global ++ f.extra).all (· ≤ wordMax) = true := by
      apply List.all_eq_true.mpr
      intro d hd
      exact decide_eq_true_eq.mpr (hbounds.2.2 d hd)
    refine ⟨elems * f.width, scalarStatusImpl .namedMpi f.typ f.width == .supported, ?_⟩
    simp [checkRecord, checkedScalar, recordLayout, hname, hbounds, hDimsCheck, hprefix,
      hknown, hpayload.1, hpayload.2, hlayout]

private theorem checkRecord_none_invalid_or_unknown (f : Fields) (headerFramed : Bool)
    (seen : List Bytes) (metadata payload : ℕ) (committed : Bool)
    (hcheck : checkRecord f metadata (some payload) = none) :
    namedCatalogRecordValid wordMax headerFramed (validName f.name) seen f.name
      f.global f.extra metadata payload f.typ f.width committed = false ∨
    scalarStatusImpl .namedMpi f.typ f.width = .unknown := by
  cases hvalid : namedCatalogRecordValid wordMax headerFramed (validName f.name) seen f.name
      f.global f.extra metadata payload f.typ f.width committed with
  | false => exact Or.inl rfl
  | true =>
    by_cases hunknown : scalarStatusImpl .namedMpi f.typ f.width = .unknown
    · exact Or.inr hunknown
    · obtain ⟨bytes, supported, hsuccess⟩ :=
        namedRecordValid_true_checkRecord f headerFramed seen metadata payload committed hvalid hunknown
      rw [hcheck] at hsuccess
      cases hsuccess

private theorem checkRecord_some_namedValid (f : Fields) (headerFramed : Bool)
    (seen : List Bytes) (metadata payload bytes : ℕ) (supported : Bool) (committed : Bool)
    (hframe : headerFramed = true) (hcommit : committed = true) (hfresh : f.name ∉ seen)
    (hcheck : checkRecord f metadata (some payload) = some (bytes, supported)) :
    namedCatalogRecordValid wordMax headerFramed (validName f.name) seen f.name
      f.global f.extra metadata payload f.typ f.width committed = true := by
  obtain ⟨hlayout, hname, hcode, hwidth, hdims, elems, hprefix, hproduct, hpayload,
      hbytes, _, _⟩ := checkRecord_some_facts f metadata payload bytes supported hcheck
  have hproductSpec : checkedPrefixProduct wordMax 1 (f.global ++ f.extra) = some elems := by
    exact (checkedPrefix_refines_checkedPrefixProduct wordMax 1 _).symm.trans hprefix
  have hLayoutProp : 0 < f.global.length ∧ f.global.length + f.extra.length ≤ 1024 ∧
      metadata = 16 + (f.global.length + f.extra.length) * 8 := by
    unfold recordLayout at hlayout
    exact of_decide_eq_true hlayout
  have hDimsAppend : ∀ d, d ∈ f.global ∨ d ∈ f.extra → d ≤ wordMax := by
    intro d hd
    apply hdims d
    simpa only [List.mem_append] using hd
  have hproductLe : elems * f.width ≤ wordMax := by rw [hproduct]; exact hbytes
  have hproductPayload : payload = elems * f.width := by rw [hproduct]; exact hpayload
  simp [namedCatalogRecordValid, hframe, hcommit, hname, hfresh, hLayoutProp, hcode,
    hwidth, hproductSpec, hproductLe, hproductPayload]
  exact hDimsAppend

private theorem named_contract_invalid (kind : CatalogKind)
    (hkind : kind = .namedMpiPath ∨ kind = .namedMpiSession)
    (headerFramed nameValid : Bool) (seen : List Bytes) (name : Bytes)
    (global extra : List ℕ) (metadata payload code width : ℕ) (committed : Bool)
    (hvalid : namedCatalogRecordValid wordMax headerFramed nameValid seen name global extra
      metadata payload code width committed = false) :
    NamedCatalogRecordContract kind wordMax headerFramed nameValid seen name global extra
      metadata payload code width committed .invalidTail := by
  rcases hkind with hkind | hkind <;> subst kind <;>
    simp [NamedCatalogRecordContract, CatalogScalarContract, hvalid]

private theorem named_contract_unknown (kind : CatalogKind)
    (hkind : kind = .namedMpiPath ∨ kind = .namedMpiSession)
    (headerFramed nameValid : Bool) (seen : List Bytes) (name : Bytes)
    (global extra : List ℕ) (metadata payload code width : ℕ) (committed : Bool)
    (hstatus : scalarStatusImpl .namedMpi code width = .unknown) :
    NamedCatalogRecordContract kind wordMax headerFramed nameValid seen name global extra
      metadata payload code width committed .invalidTail := by
  have hspec : PublicScalarCodes .namedMpi code width = .unknown := by
    rw [← scalarStatus_refines_spec]
    exact hstatus
  rcases hkind with hkind | hkind <;> subst kind <;>
    simp [NamedCatalogRecordContract, CatalogScalarContract, CatalogKind.format, hspec]

private theorem named_contract_supported (kind : CatalogKind)
    (hkind : kind = .namedMpiPath ∨ kind = .namedMpiSession)
    (headerFramed nameValid : Bool) (seen : List Bytes) (name : Bytes)
    (global extra : List ℕ) (metadata payload code width : ℕ) (committed : Bool)
    (hvalid : namedCatalogRecordValid wordMax headerFramed nameValid seen name global extra
      metadata payload code width committed = true)
    (hstatus : scalarStatusImpl .namedMpi code width = .supported) :
    NamedCatalogRecordContract kind wordMax headerFramed nameValid seen name global extra
      metadata payload code width committed .accept := by
  have hspec : PublicScalarCodes .namedMpi code width = .supported := by
    rw [← scalarStatus_refines_spec]
    exact hstatus
  rcases hkind with hkind | hkind <;> subst kind <;>
    simp [NamedCatalogRecordContract, CatalogScalarContract, CatalogKind.format, hvalid, hspec]

private theorem named_contract_retired (kind : CatalogKind)
    (hkind : kind = .namedMpiPath ∨ kind = .namedMpiSession)
    (headerFramed nameValid : Bool) (seen : List Bytes) (name : Bytes)
    (global extra : List ℕ) (metadata payload code width : ℕ) (committed : Bool)
    (hvalid : namedCatalogRecordValid wordMax headerFramed nameValid seen name global extra
      metadata payload code width committed = true)
    (hstatus : scalarStatusImpl .namedMpi code width = .retired) :
    NamedCatalogRecordContract kind wordMax headerFramed nameValid seen name global extra
      metadata payload code width committed .unsupportedScalar := by
  have hspec : PublicScalarCodes .namedMpi code width = .retired := by
    rw [← scalarStatus_refines_spec]
    exact hstatus
  rcases hkind with hkind | hkind <;> subst kind <;>
    simp [NamedCatalogRecordContract, CatalogScalarContract, CatalogKind.format, hvalid, hspec]

private theorem validHeader_has_room {size p : ℕ} {a : Candidate}
    (h : validHeader size p a) : 72 ≤ size - p := by
  obtain ⟨_, _, _, _, _, hfits, _, htotal⟩ := h
  omega

theorem inspect_refines_namedCatalogRecordContract (kind : CatalogKind)
    (hkind : kind = .namedMpiPath ∨ kind = .namedMpiSession)
    (c : Container) (seen : List Bytes) (p : ℕ)
    (hread : (c.atOffset p).headerRead = true ∧ (c.atOffset p).bodyRead = true ∧
      (c.atOffset p).markerRead = true) :
    ∃ o, (inspect c seen p).toCatalogScalarOutcome = some o ∧
      NamedCatalogRecordContract kind wordMax
        (decide (validHeader c.size p (c.atOffset p))) (validName (c.atOffset p).fields.name)
        seen (c.atOffset p).fields.name (c.atOffset p).fields.global (c.atOffset p).fields.extra
        (c.atOffset p).metadataLen (c.atOffset p).payload
        (c.atOffset p).fields.typ (c.atOffset p).fields.width (c.atOffset p).committed o := by
  rcases hread with ⟨hheaderRead, hbodyRead, hmarkerRead⟩
  generalize ha : c.atOffset p = a at *
  unfold inspect
  rw [ha]
  dsimp only
  by_cases hshort : c.size - p < 72
  · have hnot : ¬ validHeader c.size p a := by
      intro hvalid
      have hroom := validHeader_has_room hvalid
      omega
    have hframeFalse : decide (validHeader c.size p a) = false := by
      cases hdec : decide (validHeader c.size p a) <;> simp_all
    have hrecord : namedCatalogRecordValid wordMax (decide (validHeader c.size p a))
        (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra a.metadataLen
        a.payload a.fields.typ a.fields.width a.committed = false := by
      simp [namedCatalogRecordValid, hframeFalse]
    refine ⟨.invalidTail, ?_, named_contract_invalid kind hkind
      (decide (validHeader c.size p a)) (validName a.fields.name) seen a.fields.name
      a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ a.fields.width
      a.committed hrecord⟩
    simp [hshort, Decision.toCatalogScalarOutcome]
  · by_cases hvalid : validHeader c.size p a
    · have hframeTrue : decide (validHeader c.size p a) = true := decide_eq_true_eq.mpr hvalid
      by_cases hdup : a.fields.name ∈ seen
      · have hrecord : namedCatalogRecordValid wordMax (decide (validHeader c.size p a))
            (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra
            a.metadataLen a.payload a.fields.typ a.fields.width a.committed = false := by
          simp [namedCatalogRecordValid, hframeTrue, hdup]
        refine ⟨.invalidTail, ?_, named_contract_invalid kind hkind
          (decide (validHeader c.size p a)) (validName a.fields.name) seen a.fields.name
          a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ a.fields.width
          a.committed hrecord⟩
        simp [hshort, hheaderRead, hvalid, hbodyRead, hdup, Decision.toCatalogScalarOutcome]
      · cases hcheck : checkRecord a.fields a.metadataLen (some a.payload) with
        | none =>
          have hcontract : NamedCatalogRecordContract kind wordMax
              (decide (validHeader c.size p a)) (validName a.fields.name) seen a.fields.name
              a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ a.fields.width
              a.committed .invalidTail := by
            have hbad := checkRecord_none_invalid_or_unknown a.fields
              (decide (validHeader c.size p a)) seen a.metadataLen a.payload a.committed hcheck
            rcases hbad with hbad | hunknown
            · exact named_contract_invalid kind hkind (decide (validHeader c.size p a))
                (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra
                a.metadataLen a.payload a.fields.typ a.fields.width a.committed hbad
            · exact named_contract_unknown kind hkind (decide (validHeader c.size p a))
                (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra
                a.metadataLen a.payload a.fields.typ a.fields.width a.committed hunknown
          refine ⟨.invalidTail, ?_, hcontract⟩
          simp [hshort, hheaderRead, hvalid, hbodyRead, hdup, Decision.toCatalogScalarOutcome]
        | some pair =>
          obtain ⟨bytes, supported⟩ := pair
          cases hcommit : a.committed with
          | false =>
            have hrecord : namedCatalogRecordValid wordMax (decide (validHeader c.size p a))
                (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra
                a.metadataLen a.payload a.fields.typ a.fields.width a.committed = false := by
              simp [namedCatalogRecordValid, hframeTrue, hcommit]
            have hrecordFalse : namedCatalogRecordValid wordMax (decide (validHeader c.size p a))
                (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra
                a.metadataLen a.payload a.fields.typ a.fields.width false = false := by
              simpa [hcommit] using hrecord
            refine ⟨.invalidTail, ?_, named_contract_invalid kind hkind
              (decide (validHeader c.size p a)) (validName a.fields.name) seen a.fields.name
              a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ a.fields.width
              false hrecordFalse⟩
            simp [hshort, hheaderRead, hvalid, hbodyRead, hdup, hmarkerRead,
              Decision.toCatalogScalarOutcome]
          | true =>
            have hrecord : namedCatalogRecordValid wordMax (decide (validHeader c.size p a))
                (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra
                a.metadataLen a.payload a.fields.typ a.fields.width true = true := by
              simpa [hcommit] using checkRecord_some_namedValid a.fields
                (decide (validHeader c.size p a)) seen a.metadataLen a.payload bytes supported
                a.committed hframeTrue hcommit hdup hcheck
            obtain ⟨_, _, _, _, _, ⟨_, _, _, _, _, hknown, hsupported⟩⟩ :=
              checkRecord_some_facts a.fields a.metadataLen a.payload bytes supported hcheck
            cases hs : supported with
            | true =>
              have hbool : (scalarStatusImpl .namedMpi a.fields.typ a.fields.width == .supported) = true := by
                rw [← hsupported]
                exact hs
              have hstatus : scalarStatusImpl .namedMpi a.fields.typ a.fields.width = .supported := by
                cases hstatus : scalarStatusImpl .namedMpi a.fields.typ a.fields.width with
                | supported => rfl
                | retired => simp [hstatus] at hbool
                | unknown => simp [hstatus] at hbool
              refine ⟨.accept, ?_, named_contract_supported kind hkind
                (decide (validHeader c.size p a)) (validName a.fields.name) seen a.fields.name
                a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ a.fields.width
                true hrecord hstatus⟩
              simp [hshort, hheaderRead, hvalid, hbodyRead, hdup, hmarkerRead,
                Decision.toCatalogScalarOutcome]
            | false =>
              have hbool : (scalarStatusImpl .namedMpi a.fields.typ a.fields.width == .supported) = false := by
                rw [← hsupported]
                exact hs
              have hstatus : scalarStatusImpl .namedMpi a.fields.typ a.fields.width = .retired := by
                cases hstatus : scalarStatusImpl .namedMpi a.fields.typ a.fields.width with
                | supported => simp [hstatus] at hbool
                | retired => rfl
                | unknown => exact False.elim (hknown (by simp [hstatus]))
              refine ⟨.unsupportedScalar, ?_, named_contract_retired kind hkind
                (decide (validHeader c.size p a)) (validName a.fields.name) seen a.fields.name
                a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ a.fields.width
                true hrecord hstatus⟩
              simp [hshort, hheaderRead, hvalid, hbodyRead, hdup, hmarkerRead,
                Decision.toCatalogScalarOutcome]
    · have hframeFalse : decide (validHeader c.size p a) = false := by
        cases hdec : decide (validHeader c.size p a) <;> simp_all
      have hrecord : namedCatalogRecordValid wordMax (decide (validHeader c.size p a))
          (validName a.fields.name) seen a.fields.name a.fields.global a.fields.extra a.metadataLen
          a.payload a.fields.typ a.fields.width a.committed = false := by
        simp [namedCatalogRecordValid, hframeFalse]
      refine ⟨.invalidTail, ?_, named_contract_invalid kind hkind
        (decide (validHeader c.size p a)) (validName a.fields.name) seen a.fields.name
        a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ a.fields.width
        a.committed hrecord⟩
      simp [hshort, hheaderRead, hvalid, Decision.toCatalogScalarOutcome]

def scan (c : Container) : ℕ → ℕ → List Bytes → Except ScanStatus (List Record × ℕ)
  | 0, p, _ => if p < c.size then .error .recordLimit else .ok ([], p)
  | left + 1, p, seen =>
    if p < c.size then match inspect c seen p with
      | .stop => .ok ([], p)
      | .fail e => .error e
      | .advance r q => (scan c left q (r.fields.name :: seen)).map (fun t => (r :: t.1, t.2))
    else .ok ([], p)

def scanRoot (c : Container) (limit : ℕ) : Except ScanStatus (List Record × ℕ) :=
  if c.size < 32 then .error .containerHeader
  else if !c.headerRead then .error .metadataRead
  else if !c.headerValid then .error .containerHeader
  else scan c limit 32 []

inductive Chain (size : ℕ) : ℕ → List Record → ℕ → Prop where
  | nil {p} (bound : p ≤ size) : Chain size p [] p
  | cons {p q r rs tail} (advance : p + 105 ≤ q) (valid : nextOffset size p r = some q)
      (rest : Chain size q rs tail) : Chain size p (r :: rs) tail

private theorem scanned {c : Container} {left p seen rs tail} (bound : p ≤ c.size)
    (ok : scan c left p seen = .ok (rs, tail)) : Chain c.size p rs tail ∧ rs.length ≤ left := by
  induction left generalizing p seen rs tail with
  | zero =>
    rw [scan] at ok; split at ok; · contradiction
    cases ok; exact ⟨.nil bound, le_rfl⟩
  | succ left ih =>
    rw [scan] at ok
    split at ok
    · split at ok
      · cases ok; exact ⟨.nil bound, Nat.zero_le _⟩
      · contradiction
      · rename_i r q step
        obtain ⟨adv, fits, _, good⟩ := advance_valid step
        cases recursed : scan c left q (r.fields.name :: seen) with
        | error => rw [recursed] at ok; contradiction
        | ok result =>
          obtain ⟨rest, stop⟩ := result
          rw [recursed] at ok; cases ok
          obtain ⟨chain, len⟩ := ih fits recursed
          exact ⟨.cons adv good chain, Nat.succ_le_succ len⟩
    · cases ok; exact ⟨.nil bound, Nat.zero_le _⟩

theorem scanRoot_terminates {c : Container} {limit rs tail}
    (ok : scanRoot c limit = .ok (rs, tail)) :
    Chain c.size 32 rs tail ∧ rs.length ≤ limit ∧ 32 + 105 * rs.length ≤ tail ∧ tail ≤ c.size := by
  unfold scanRoot at ok
  split_ifs at ok
  obtain ⟨chain, len⟩ := scanned (by omega) ok
  refine ⟨chain, len, ?_⟩
  suffices ∀ {p rs tail}, Chain c.size p rs tail → p + 105 * rs.length ≤ tail ∧ tail ≤ c.size from
    this chain
  intro p entries endPos h
  induction h with
  | nil h => simp [h]
  | cons adv _ _ ih => simp only [List.length_cons]; omega

/-- Each prefix step must pass the real scanner, including fresh-name checks. -/
inductive Prefix (c : Container) : ℕ → ℕ → List Bytes → Prop where
  | start (size : 32 ≤ c.size) (read : c.headerRead = true) (valid : c.headerValid = true) :
      Prefix c 0 32 []
  | next {n p seen r q} (prior : Prefix c n p seen) (step : inspect c seen p = .advance r q) :
      Prefix c (n+1) q (r.fields.name :: seen)

private theorem prefix_error {c : Container} {n p seen status}
    (reach : Prefix c n p seen) (left : ℕ) (failed : scan c left p seen = .error status) :
    scanRoot c (n + left) = .error status := by
  induction reach generalizing left with
  | start size read valid => simpa [scanRoot, read, valid, not_lt.mpr size]
  | @next n p seen r q _ step ih =>
    rw [Nat.succ_add]
    have room : p < c.size := by have := advance_valid step; omega
    apply ih (left + 1)
    rw [scan, ite_eq_left room, step]
    simp [failed, Except.map]

private theorem prefix_ok {c : Container} {n p seen rs q}
    (reach : Prefix c n p seen) (left : ℕ) (ok : scan c left p seen = .ok (rs, q)) :
    ∃ pre, scanRoot c (n + left) = .ok (pre ++ rs, q) := by
  induction reach generalizing left rs with
  | start size read valid => exact ⟨[], by simpa [scanRoot, read, valid, not_lt.mpr size]⟩
  | @next n p seen r q' _ step ih =>
    rw [Nat.succ_add]
    have room : p < c.size := by have := advance_valid step; omega
    obtain ⟨pre, eq⟩ := ih (left + 1) (rs := r :: rs)
      (by rw [scan, ite_eq_left room, step]; simp [ok, Except.map])
    exact ⟨pre ++ [r], by rw [← Nat.add_assoc] at eq; simpa using eq⟩

theorem scanRoot_limit_precedes_tail {c : Container} {limit p seen}
    (reach : Prefix c limit p seen) (more : p < c.size) : scanRoot c limit = .error .recordLimit :=
  prefix_error reach 0 (by simp [scan, more])

theorem scanRoot_retired_scalar_not_tail {c : Container} {n p seen limit bytes}
    (reach : Prefix c n p seen) (room : n < limit) (long : 72 ≤ c.size - p)
    (valid : validHeader c.size p (c.atOffset p))
    (header : (c.atOffset p).headerRead = true) (body : (c.atOffset p).bodyRead = true)
    (fresh : (c.atOffset p).fields.name ∉ seen)
    (check : checkRecord (c.atOffset p).fields (c.atOffset p).metadataLen
      (some (c.atOffset p).payload) = some (bytes, false))
    (marker : (c.atOffset p).markerRead = true) (commit : (c.atOffset p).committed = true) :
    scanRoot c limit = .error (.unsupportedScalar (c.atOffset p).fields.typ) := by
  obtain ⟨left, eq⟩ := Nat.exists_eq_add_of_le room
  rw [eq, Nat.succ_add]
  apply prefix_error reach (left + 1)
  have more : p < c.size := by omega
  simp [scan, more, inspect, not_lt.mpr long, valid, header, body, fresh, check, marker, commit]

/-- The commit marker is checked before support: an uncommitted retired
record ends the scan as a tail instead of failing. -/
theorem scanRoot_uncommitted_retired_is_tail {c : Container} {n p seen limit bytes}
    (reach : Prefix c n p seen) (room : n < limit) (long : 72 ≤ c.size - p)
    (valid : validHeader c.size p (c.atOffset p))
    (header : (c.atOffset p).headerRead = true) (body : (c.atOffset p).bodyRead = true)
    (fresh : (c.atOffset p).fields.name ∉ seen)
    (check : checkRecord (c.atOffset p).fields (c.atOffset p).metadataLen
      (some (c.atOffset p).payload) = some (bytes, false))
    (marker : (c.atOffset p).markerRead = true) (uncommitted : (c.atOffset p).committed = false) :
    ∃ rs, scanRoot c limit = .ok (rs, p) := by
  obtain ⟨left, eq⟩ := Nat.exists_eq_add_of_le room
  rw [eq, Nat.succ_add]
  have more : p < c.size := by omega
  obtain ⟨pre, ok⟩ := prefix_ok reach (left + 1) (rs := []) (q := p)
    (by simp [scan, more, inspect, not_lt.mpr long, valid, header, body, fresh, check, marker,
      uncommitted])
  exact ⟨pre ++ [], ok⟩

/-! ## Catalog wire encoding -/

private def put : ℕ → ℕ → Bytes
  | 0, _ => []
  | n+1, x => UInt8.ofNat x :: put n (x / 256)

private def get : ℕ → Bytes → Option (ℕ × Bytes)
  | 0, bs => some (0, bs)
  | _+1, [] => none
  | n+1, b :: bs => (get n bs).map fun (x, rest) => (b.toNat + 256 * x, rest)

private theorem get_put (n x : ℕ) (bs : Bytes) (bound : x < 256^n) :
    get n (put n x ++ bs) = some (x, bs) := by
  induction n generalizing x with
  | zero => have : x = 0 := by simpa using bound
            subst x; rfl
  | succ n ih =>
    rw [pow_succ'] at bound
    rw [put, List.cons_append, get, ih _ (Nat.div_lt_of_lt_mul bound)]
    simp only [Option.map_some, UInt8.toNat_ofNat']
    rw [show 2^8 = 256 by decide, Nat.mod_add_div]

private def words (xs : List ℕ) : Bytes := xs.flatMap (put 8)

private def readWords : ℕ → Bytes → Option (List ℕ × Bytes)
  | 0, bs => some ([], bs)
  | n+1, bs => do
    let (x, rest) ← get 8 bs
    let (xs, tail) ← readWords n rest
    return (x :: xs, tail)

private theorem read_words (xs : List ℕ) (bs : Bytes) (fits : ∀ x ∈ xs, x ≤ wordMax) :
    readWords xs.length (words xs ++ bs) = some (xs, bs) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx : x < 256^8 := Nat.lt_succ_of_le (fits x List.mem_cons_self)
    rw [List.length_cons, readWords, show words (x :: xs) = put 8 x ++ words xs from rfl,
      List.append_assoc, get_put _ _ _ hx]
    simp [ih (fun y hy => fits y (List.mem_cons_of_mem x hy))]

def headerWords (r : Record) :=
  [r.fields.name.length, r.fields.typ, r.fields.width, r.fields.global.length,
    r.fields.extra.length, r.payloadOffset]

def wire (r : Record) :=
  words (headerWords r) ++ (r.fields.name ++ (words r.fields.global ++ words r.fields.extra))

def Encodable (r : Record) : Prop :=
  ∀ x ∈ headerWords r ++ r.fields.global ++ r.fields.extra, x ≤ wordMax

instance (r : Record) : Decidable (Encodable r) := by unfold Encodable; infer_instance

def encodeCatalog (rs : List Record) : Except ScanStatus Bytes :=
  let bytes := rs.flatMap wire
  if (∀ r ∈ rs, Encodable r) ∧ bytes.length ≤ wordMax then .ok bytes else .error .catalogBytes

def readEntry (bs : Bytes) : Option (Record × Bytes) := do
  let ([nl, typ, width, n, e, off], rest) ← readWords 6 bs | none
  guard (nl ≤ rest.length)
  let (global, rest') ← readWords n (rest.drop nl)
  let (extra, tail) ← readWords e rest'
  return (⟨⟨rest.take nl, typ, width, global, extra⟩, off⟩, tail)

private theorem read_wire (r : Record) (bs : Bytes) (fits : Encodable r) :
    readEntry (wire r ++ bs) = some (r, bs) := by
  have hh : ∀ x ∈ headerWords r, x ≤ wordMax := fun x hx =>
    fits x (List.mem_append_left _ (List.mem_append_left _ hx))
  have hg : ∀ x ∈ r.fields.global, x ≤ wordMax := fun x hx =>
    fits x (List.mem_append_left _ (List.mem_append_right _ hx))
  have he : ∀ x ∈ r.fields.extra, x ≤ wordMax := fun x hx => fits x (List.mem_append_right _ hx)
  rw [readEntry, wire, List.append_assoc, show 6 = (headerWords r).length from rfl,
    read_words _ _ hh]
  simp [headerWords, List.append_assoc, read_words _ _ hg, read_words _ _ he]

def decodeFrom (size tail : ℕ) : ℕ → ℕ → Bytes → Option (List Record)
  | 0, p, bs => if p = tail ∧ bs.isEmpty then some [] else none
  | count+1, p, bs => do
    let (r, rest) ← readEntry bs
    let q ← nextOffset size p r
    let rs ← decodeFrom size tail count q rest
    return r :: rs

def decodeCatalog (bs : Bytes) (count tail size : ℕ) := decodeFrom size tail count 32 bs

private theorem decode_chain {size p tail rs} (chain : Chain size p rs tail)
    (fits : ∀ r ∈ rs, Encodable r) :
    decodeFrom size tail rs.length p (rs.flatMap wire) = some rs := by
  induction chain with
  | nil => simp [decodeFrom]
  | cons _ valid _ ih =>
    rw [List.length_cons, List.flatMap_cons, decodeFrom, read_wire _ _ (fits _ List.mem_cons_self)]
    simp [valid, ih (fun _ h => fits _ (List.mem_cons_of_mem _ h))]

theorem decodeCatalog_encodeCatalog_of_scanRoot {c : Container} {limit rs tail bytes}
    (ok : scanRoot c limit = .ok (rs, tail)) (encoded : encodeCatalog rs = .ok bytes) :
    decodeCatalog bytes rs.length tail c.size = some rs := by
  unfold encodeCatalog at encoded
  dsimp only at encoded
  split at encoded
  · rename_i h; cases encoded
    exact decode_chain (scanRoot_terminates ok).1 h.1
  · contradiction

/-! ## Collective report, chunks and decode -/

inductive Event where
  | sizeOk | minimum | maximum | report | reportOk | prepared | chunk (index : ℕ) | chunkOk | decoded
  deriving DecidableEq

def chunks (len chunk : ℕ) := if len = 0 then 1 else (len - 1) / chunk + 1

def trace (len chunk : ℕ) : List Event :=
  [.sizeOk, .minimum, .maximum, .report, .reportOk, .prepared] ++
    (List.range (chunks len chunk)).flatMap (fun i => [.chunk i, .chunkOk]) ++ [.decoded]

structure Report where
  records : List Record
  tail : ℕ
  size : ℕ
  events : List Event

/-- Successful transport supplies the same bytes on non-root ranks. The root
keeps the original scan; all peers reconstruct their own record lists. -/
def scanFileBounded {n : ℕ} [NeZero n] (c : Container) (limit chunk : ℕ)
    (sizes : Fin n → ℕ) : Except ScanStatus (Fin n → Report) := do
  if ¬ (∀ r, sizes r = c.size) then throw .agreement
  let (rs, tail) ← scanRoot c limit
  let bytes ← encodeCatalog rs
  if chunk = 0 ∨ tail < 32 ∨ c.size < tail ∨ limit < rs.length ∨ bytes.length < rs.length * 48 then
    throw .agreement
  let some decoded := decodeCatalog bytes rs.length tail c.size | throw .decode
  return fun r => ⟨if r = 0 then rs else decoded, tail, c.size, trace bytes.length chunk⟩

theorem scanFileBounded_collective_count {n : ℕ} [NeZero n] {c : Container} {limit chunk : ℕ}
    {sizes : Fin n → ℕ} {reports} (ok : scanFileBounded c limit chunk sizes = .ok reports) :
    0 < chunk ∧ ∃ rs tail bytes, scanRoot c limit = .ok (rs, tail) ∧ encodeCatalog rs = .ok bytes ∧
      ∀ r, reports r = ⟨rs, tail, c.size, trace bytes.length chunk⟩ ∧
        (reports r).events.length = 7 + 2 * chunks bytes.length chunk := by
  unfold scanFileBounded at ok
  split at ok
  · contradiction
  cases scanEq : scanRoot c limit with
  | error => rw [scanEq] at ok; contradiction
  | ok result =>
    obtain ⟨rs, tail⟩ := result
    cases enc : encodeCatalog rs with
    | error => simp only [scanEq, bind, Except.bind, enc] at ok; contradiction
    | ok bytes =>
      have dec := decodeCatalog_encodeCatalog_of_scanRoot scanEq enc
      simp only [scanEq, enc, dec, bind, Except.bind, pure, Except.pure] at ok
      split at ok
      · contradiction
      cases ok
      refine ⟨by omega, rs, tail, bytes, rfl, enc, fun r => ?_⟩
      simp [trace, List.length_flatMap, List.map_const']
      omega

theorem empty_container :
    let c : Container := {
      size := 32
      fits := by decide
      atOffset := fun _ => ⟨⟨[], 0, 0, [], []⟩, false, 0, 0, 0, 0, false, false, false, false⟩ }
    scanRoot c 0 = .ok ([], 32) ∧ (trace 0 (2^30)).length = 9 := by
  exact ⟨rfl, rfl⟩

end PencilSpec.Algorithm.IoSession.NamedScan
