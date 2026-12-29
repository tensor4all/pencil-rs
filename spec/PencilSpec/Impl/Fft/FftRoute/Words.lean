import Aeneas
import PencilSpec.Algorithm.Fft.PlanBuild
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Axis

/-! Refinement of the agreed words, run options, method and backend words and engine
classification of `crates/pencil-fft/src/route_kernel.rs` to `WireEntry` and `PlanBuild`. -/
namespace PencilSpec.Impl.Fft.FftRoute.Words

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Spec.Fft.DistributedFft (ApiDir Method Provider Engine Error EngineAdmissible
  executionEngineError)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry

/-! ## Counts and headers -/

lemma count_word_eq (c : Std.Usize) : count_word c = ok (UScalar.cast .U64 c) := by
  have hc := usize_lt_two_pow_64 c
  have hle : UScalar.cast .U128 c ≤ UScalar.cast .U128 core.num.U64.MAX := by
    rw [UScalar.le_equiv, UScalar.cast_val_eq, UScalar.cast_val_eq]
    have hm : core.num.U64.MAX.val = 2 ^ 64 - 1 := by simp [core.num.U64.MAX, U64.rMax]
    rw [hm, Nat.mod_eq_of_lt (by simp; omega), Nat.mod_eq_of_lt (by simp)]
    omega
  unfold count_word
  simp only [lift, bind_ok, hle, ↓reduceIte]

theorem count_word_countWord_final (c : Std.Usize) :
    ∃ w, count_word c = ok w ∧ w.val = countWord c.val := by
  refine ⟨_, count_word_eq c, ?_⟩
  rw [cast_u64_val]
  simp only [countWord, usize_lt_two_pow_64 c, ite_true]

@[simp] lemma countWord_usize (c : Std.Usize) : countWord c.val = c.val := by
  simp only [countWord, usize_lt_two_pow_64 c, ite_true]

lemma schema_val : DESCRIPTOR_SCHEMA.val = 6 := by simp [DESCRIPTOR_SCHEMA]

/-- The header of a single call (`agree_plan_header`): `[6, operation, N, M, length]` with every
count saturated, and `u64::MAX` for an unknown length. The execution callers
(`agree_execution_descriptor_ref`, `agree_execution_descriptor_and_preflight`) pass the call's
operation word, and `Some` of its descriptor length, so their header is `RankCall.planWords`;
`build_core`'s plan and preparation headers (`138`, `139`) are not calls of a run. -/
theorem plan_header_words_planWords_final (op : Std.U64) (n m : Std.Usize) (len : Option Std.Usize) :
    ∃ h, plan_header_words op n m len = ok h ∧
      h.val.map (·.val) = [6, op.val, countWord n.val, countWord m.val,
        (len.map fun l => countWord l.val).getD (2 ^ 64 - 1)] ∧
      ∀ c : RankCall, op.val = c.opWord → n.val = c.desc.shape.length →
        m.val = c.desc.grid.length → len.map (·.val) = some c.desc.words.length →
        h.val.map (·.val) = List.ofFn c.planWords := by
  have hraw : ∃ h, plan_header_words op n m len = ok h ∧
      h.val.map (·.val) = [6, op.val, countWord n.val, countWord m.val,
        (len.map fun l => countWord l.val).getD (2 ^ 64 - 1)] := by
    unfold plan_header_words
    cases len with
    | none =>
      simp only [count_word_eq, bind_ok]
      refine ⟨_, rfl, ?_⟩
      simp [Array.make, schema_val, core.num.U64.MAX, U64.rMax]
    | some l =>
      simp only [count_word_eq, bind_ok]
      refine ⟨_, rfl, ?_⟩
      simp [Array.make, schema_val]
  obtain ⟨h, hh, hv⟩ := hraw
  refine ⟨h, hh, hv, fun c hop hn hm hl => ?_⟩
  obtain ⟨l, rfl, hlv⟩ : ∃ l, len = some l ∧ l.val = c.desc.words.length := by
    cases len with
    | none => simp at hl
    | some l => exact ⟨l, rfl, by simpa using hl⟩
  rw [hv]
  simp [RankCall.planWords, List.ofFn_succ, ← hop, ← hn, ← hm, ← hlv]

/-- The header of a collection call (`run_members`): `[6, operation, sources, destinations,
family]` with saturated counts, which is `RankCall.headerWords` of a collection call. -/
theorem collection_header_words_headerWords_final (op : Std.U64) (sources destinations : Std.Usize)
    (family : Std.U64) :
    ∃ h, collection_header_words op sources destinations family = ok h ∧
      h.val.map (·.val) = [6, op.val, countWord sources.val, countWord destinations.val,
        family.val] ∧
      ∀ c : RankCall, c.collection = true → op.val = c.opWord → sources.val = c.sources →
        destinations.val = c.destinations → family.val = c.family.toNat →
        h.val.map (·.val) = List.ofFn c.headerWords := by
  unfold collection_header_words
  simp only [count_word_eq, bind_ok]
  refine ⟨_, rfl, by simp [Array.make, schema_val], fun c hc hop hs hd hf => ?_⟩
  simp [Array.make, schema_val, RankCall.headerWords, hc, List.ofFn_succ, ← hop, ← hs, ← hd,
    ← hf]

/-! ## Operations and run options -/

/-- `RunDirection::operation` (`collection = false`) and `collection_operation`
(`collection = true`) pass `inverse = (self == RunDirection::Inverse)`. -/
theorem operation_code_opcode_final (collection inPlace : Bool) (dir : ApiDir) :
    ∃ w, operation_code collection inPlace (decide (dir = .inverse)) = ok w ∧
      w.bv = opcode collection inPlace dir := by
  cases collection <;> cases inPlace <;> cases dir <;> simp [operation_code, opcode]

/-- The operation word of a call: its operation, then `operation_word` with the timing and
overlap flags. `begin_run` uses `RunDirection::operation` and `run_members`
`collection_operation`. -/
theorem opWord_final (c : RankCall) :
    ∃ op w, operation_code c.collection c.inPlace (decide (c.dir = .inverse)) = ok op ∧
      operation_word op c.timing c.overlap = ok w ∧ w.val = c.opWord := by
  obtain ⟨op, hop, hbv⟩ := operation_code_opcode_final c.collection c.inPlace c.dir
  obtain ⟨w, hw, hwbv⟩ := FftRoute.Axis.operation_word_refines_spec op c.timing c.overlap
  refine ⟨op, w, hop, hw, ?_⟩
  rw [RankCall.opWord, ← hbv, ← hwbv]
  rfl

/-- `MpiFftRunOptions::validate` with `point_to_point = (method == PointToPoint)`: overlap first
rejects an in-place run, then a method other than point-to-point; both errors are
`MpiFftError::Unsupported`. -/
theorem validate_run_validateErr_final (c : RankCall) :
    ∃ r, validate_run c.overlap c.inPlace (decide (c.desc.method = .pointToPoint)) = ok r ∧
      (r = .Ok () ↔ c.validateErr = none) ∧
      (r = .Err .InPlaceOverlap ↔ c.overlap = true ∧ c.inPlace = true) ∧
      (r = .Err .OverlapWithoutPointToPoint ↔
        c.overlap = true ∧ c.inPlace = false ∧ c.desc.method ≠ .pointToPoint) ∧
      ∀ e, r = .Err e → c.validateErr = some .unsupported := by
  unfold validate_run RankCall.validateErr
  cases c.overlap <;> cases c.inPlace <;> cases c.desc.method <;> simp

/-! ## Descriptor method and backend words -/

/-- `TransposeMethod::descriptor_word` passes `point_to_point = (self == PointToPoint)`. -/
theorem method_word_methodWord_final (m : Method) :
    ∃ w, method_word (decide (m = .pointToPoint)) = ok w ∧ w.val = methodWord m := by
  cases m <;> simp [method_word, methodWord]

/-- `s` records provider `p`: the CPU spec `classify_backend` returns, or FFTW with its planning
and thread count. -/
def SpecOf (s : BackendSpec) : Provider → Prop
  | .cpu => s = ⟨false, false, 0#usize⟩
  | .fftw rigor threads _ => s.fftw = true ∧ s.measure = rigor ∧ s.threads.val = threads

/-- `BackendSpec::words`: zeros for the CPU, `[1, measure, threads]` for FFTW, which are the
model's `backendWords` of the recorded provider. -/
theorem backend_words_backendWords_final (s : BackendSpec) :
    ∃ w, backend_words s = ok w ∧
      w.val.map (·.val) =
        (if s.fftw then [1, if s.measure then 1 else 0, s.threads.val] else [0, 0, 0]) ∧
      ∀ p, SpecOf s p → w.val.map (·.val) = backendWords p := by
  obtain ⟨fftw, rigor, threads⟩ := s
  unfold backend_words
  cases fftw
  · refine ⟨_, rfl, by simp [Array.repeat], fun p hp => ?_⟩
    cases p with
    | cpu => simp [Array.repeat, backendWords]
    | fftw => simp [SpecOf] at hp
  · cases rigor <;>
    · simp only [count_word_eq, bind_ok, ite_true, Bool.false_eq_true, ite_false]
      refine ⟨_, rfl, by simp [Array.make], fun p hp => ?_⟩
      cases p with
      | cpu => simp [SpecOf] at hp
      | fftw m t _ =>
        obtain ⟨-, hm, ht⟩ := hp
        simp_all [Array.make, backendWords]

/-! ## Engine classification -/

/-- `classify_engine` passes `engine.is_broken()`, `installed_backend(engine)`,
`engine.num_threads()` and `engine.fft_provider().is_some()`. A provider that is not an installed
FFTW is outside the model's `Provider`: it is the `.cpu` engine with `hasProvider`, which the
kernel rejects as unknown. Otherwise the kernel decides as `classifyEngine` and returns the
installed provider or the CPU. -/
theorem classify_backend_classifyEngine_final (e : Engine) (installed : Option BackendSpec)
    (engineThreads : Std.Usize) (hasProvider : Bool)
    (hinst : match e.provider with
      | .cpu => installed = none
      | .fftw .. => ∃ s, installed = some s ∧ SpecOf s e.provider)
    (hthreads : engineThreads.val = e.cpuThreads) (hpos : 0 < e.cpuThreads) :
    ∃ r, classify_backend e.broken installed engineThreads hasProvider = ok r ∧
      if e.broken = false ∧ installed = none ∧ hasProvider = true then
        r = .Err .UnknownProvider
      else match PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine e with
        | .ok p => r = .Ok (installed.getD ⟨false, false, 0#usize⟩) ∧
          SpecOf (installed.getD ⟨false, false, 0#usize⟩) p
        | .error err => (r = .Err .Broken ∧ err = .otherPreflight) ∨
          (r = .Err .MultiThreadedFftw ∧ err = .unsupported) := by
  obtain ⟨cpuThreads, provider, broken⟩ := e
  simp only at hinst hthreads hpos ⊢
  unfold classify_backend PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine
  cases broken
  · cases provider with
    | cpu =>
      subst hinst
      cases hasProvider <;> simp [EngineAdmissible, hpos, SpecOf]
    | fftw rigor threads positive =>
      obtain ⟨s, rfl, hs⟩ := hinst
      obtain ⟨hf, hm, ht⟩ := hs
      by_cases hmulti : 1 < threads ∧ cpuThreads ≠ 1
      · have h1 : s.threads > 1#usize := by scalar_tac
        have h2 : engineThreads > 1#usize := by scalar_tac
        simp [h1, h2, EngineAdmissible, hpos, hmulti.1, hmulti.2]
      · have hadm : EngineAdmissible ⟨cpuThreads, .fftw rigor threads positive, false⟩ := by
          exact ⟨hpos, rfl, fun h => by by_contra hc; exact hmulti ⟨h, hc⟩⟩
        have hres : classify_backend false (some s) engineThreads hasProvider = ok (.Ok s) := by
          unfold classify_backend
          by_cases h1 : s.threads > 1#usize
          · have h2 : ¬ engineThreads > 1#usize := by scalar_tac
            simp [h1, h2]
          · simp [h1]
        unfold classify_backend at hres
        rw [hres]
        simp [hadm, SpecOf, hf, hm, ht]
  · cases provider <;> simp

/-- `check_execution_engine` after `classify_engine(engine)?`: a kernel error returns first
(`Broken` as `BrokenEngine`, the others as `Unsupported`); otherwise the derived `PartialEq`
compares the returned spec with the plan's, and a difference is `Unsupported`. -/
def checkEngine (r : core.result.Result BackendSpec EngineKernelError) (expected : BackendSpec) :
    Result (Option PencilSpec.Spec.Fft.DistributedFft.Error) :=
  match r with
  | .Ok s => do
    let same ← BackendSpec.Insts.CoreCmpPartialEqBackendSpec.eq s expected
    ok (if same then none else some .unsupported)
  | .Err .Broken => ok (some .otherPreflight)
  | .Err _ => ok (some .unsupported)

open Classical in
lemma backendSpec_eq_ok (s t : BackendSpec) :
    BackendSpec.Insts.CoreCmpPartialEqBackendSpec.eq s t = ok (decide (s = t)) := by
  obtain ⟨f, m, n⟩ := s
  obtain ⟨f', m', n'⟩ := t
  unfold BackendSpec.Insts.CoreCmpPartialEqBackendSpec.eq
  by_cases hf : f = f' <;> by_cases hm : m = m' <;> simp [hf, hm]

lemma specOf_eq_iff {s t : BackendSpec} {p q : Provider} (hs : SpecOf s p) (ht : SpecOf t q) :
    s = t ↔ p = q := by
  cases p with
  | cpu =>
    cases q with
    | cpu => simp only [SpecOf] at hs ht; simp [hs, ht]
    | fftw =>
      simp only [SpecOf] at hs ht
      subst hs
      simp only [reduceCtorEq, iff_false]
      intro h; rw [← h] at ht; simp at ht
  | fftw r k hk =>
    cases q with
    | cpu =>
      simp only [SpecOf] at hs ht
      subst ht
      simp only [reduceCtorEq, iff_false]
      intro h; rw [h] at hs; simp at hs
    | fftw r' k' hk' =>
      obtain ⟨f, m, n⟩ := s
      obtain ⟨f', m', n'⟩ := t
      obtain ⟨hf, hm, hn⟩ := hs
      obtain ⟨hf', hm', hn'⟩ := ht
      simp only at hf hm hn hf' hm' hn'
      subst hf hm hf' hm' hn hn'
      simp [UScalar.eq_equiv]

/-- `check_execution_engine engine expected` for a plan whose recorded provider is `backend`:
`classify_backend` decides first (a broken engine, then two thread pools, then an unknown
provider), as `classifyEngine`; only an accepted engine is compared with the plan's spec. The
result is `executionEngineError`, except that an unknown provider is `Unsupported` even for a CPU
plan. -/
theorem check_execution_engine_executionEngineError_final (e : Engine)
    (installed : Option BackendSpec) (engineThreads : Std.Usize) (hasProvider : Bool)
    (expected : BackendSpec) (backend : Provider)
    (hinst : match e.provider with
      | .cpu => installed = none
      | .fftw .. => ∃ s, installed = some s ∧ SpecOf s e.provider)
    (hthreads : engineThreads.val = e.cpuThreads) (hpos : 0 < e.cpuThreads)
    (hexp : SpecOf expected backend) :
    ∃ r out, classify_backend e.broken installed engineThreads hasProvider = ok r ∧
      checkEngine r expected = ok out ∧
      out = (if e.broken = false ∧ installed = none ∧ hasProvider = true then some .unsupported
        else match PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine e with
          | .ok p => if p = backend then none else some .unsupported
          | .error err => some err) ∧
      out = (if e.broken = false ∧ installed = none ∧ hasProvider = true then some .unsupported
        else executionEngineError backend e) := by
  obtain ⟨r, hr, hspec⟩ :=
    classify_backend_classifyEngine_final e installed engineThreads hasProvider hinst hthreads hpos
  have hmodel : (match PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine e with
      | .ok p => if p = backend then none else some .unsupported
      | .error err => some err) = executionEngineError backend e := by
    unfold PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine executionEngineError
    by_cases hb : e.broken <;> by_cases ha : EngineAdmissible e <;> simp [hb, ha, eq_comm]
  suffices h : checkEngine r expected =
      ok (if e.broken = false ∧ installed = none ∧ hasProvider = true then some .unsupported
        else match PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine e with
          | .ok p => if p = backend then none else some .unsupported
          | .error err => some err) by
    exact ⟨r, _, hr, h, rfl, by rw [hmodel]⟩
  split_ifs at hspec ⊢ with hu
  · simp [hspec, checkEngine]
  · cases hc : PencilSpec.Algorithm.Fft.PlanBuild.classifyEngine e with
    | ok p =>
      rw [hc] at hspec
      obtain ⟨rfl, hs⟩ := hspec
      simp [checkEngine, backendSpec_eq_ok, specOf_eq_iff hs hexp]
    | error err =>
      rw [hc] at hspec
      rcases hspec with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp [checkEngine]

end PencilSpec.Impl.Fft.FftRoute.Words
