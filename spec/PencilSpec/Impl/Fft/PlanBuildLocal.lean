import PencilSpec.Impl.Fft.FftRoute.Plan
import PencilSpec.Impl.Fft.FftRoute.Stage
import PencilSpec.Impl.Fft.PlanBuildAgreement

/-! Rank-local route and preparation within the constructor. An early rejection
requires no route/prepare buffers, even as hypotheses. -/
namespace PencilSpec.Impl.Fft.PlanBuildLocal

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Impl.Fft.PlanBuildAgreement (agreeViaMin agreeViaMin_eq)
open PencilSpec.Algorithm.Fft.PlanBuild
open PencilSpec.Algorithm.Fft.PlanRequest (Request)
open PencilSpec.Algorithm.Fft.DistributedFftRoute
open UnifiedBuildRoute (RouteParts unifiedBuildRoute routeAxes)
open RouteExecution (orientationOf)
open StorageRoute (layoutOf)
open PencilSpec.Spec.Fft.DistributedFft (Provider)
open PencilSpec.Algorithm.Fft.R2rRequest (checkedLogicalDftLen)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.Fft.FftRoute.Plan (decompRow permRow StageRows build_route_route_final)
open PencilSpec.Impl.Fft.FftRoute.Stage (dvals lvals prepareList build_core_prepare_final)
open PencilSpec.Impl.Fft.FftRoute.Route (kernelOrientation route_axes_routeAxes_final)
open PencilSpec.Impl.RefinementCommon (vals)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error

variable {n N M : Nat} [NeZero N]

lemma rankRoute_eq {calls : Fin n → Call N M} {res : Resources n} {s : Fin n}
    {q : Request N} {provider : Provider} (resolved : (calls s).resolve = .ok (q, provider)) :
    rankRoute calls res s = (calls s).route q (res.route s) := by
  simp [rankRoute, resolved, Except.bind]

lemma rankPrepare_eq {calls : Fin n → Call N M} {res : Resources n} {s : Fin n}
    {q : Request N} {b : Provider} (resolved : (calls s).resolve = .ok (q, b)) :
    rankPrepare calls res s = (rankRoute calls res s).bind fun parts =>
      (calls s).prepare q parts res.usizeMax (res.prepareSetup s) (res.prepareWarm s) := by
  rw [rankRoute_eq resolved]
  simp [rankPrepare, resolved, Except.bind]

/-- `build_core` does not call `build_route` on a failed resolution. On success the
constructor takes the route from `route_geometry`, `route_axes`, `route_len` and
`route_plan`; later scratch is only needed when the earlier step passes. -/
theorem rankRoute_final [NeZero n] (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (res : Resources n) (s : Fin n) :
    (∀ e, (calls s).resolve = .error e → rankRoute calls res s = .error e) ∧
    ((∀ r, ∃ qb, (calls r).resolve = .ok qb) →
      agreeViaMin sem (rankRoute calls res) s = ok (agreeResult (rankRoute calls res) s)) ∧
    ∀ q b, (calls s).resolve = .ok (q, b) →
      let c := calls s
      ∀ (mask : Slice Bool) (realAxis : Std.Usize) (axesOut global decomp perm : Slice Std.Usize),
      mask.val = List.ofFn (fun a : Fin N => decide (a ∈ q.listed)) →
      (∀ ne : q.listed ≠ [], orientationOf q.transform ≠ none →
        realAxis.val = (q.listed.getLast ne).val) → axesOut.length = N →
      vals global = List.ofFn (layoutOf c.input).shape →
      vals decomp = decompRow (layoutOf c.input) → vals perm = permRow (layoutOf c.input) →
      ∃ rg, route_geometry global decomp perm true = ok rg ∧
        match rankRoute calls res s with
        | .error e => (∃ ke, rg = .Err ke ∧ FftRoute.Request.kernelError ke = e) ∨
            (rg = .Ok () ∧ res.route s = some e)
        | .ok parts => rg = .Ok () ∧ res.route s = none ∧ ∃ ne : q.listed ≠ [],
            (∃ count ra, route_axes mask (kernelOrientation (orientationOf q.transform)) realAxis
                axesOut = ok (.Ok count, ra) ∧
              count.val = (routeAxes q.listed ne (orientationOf q.transform)).length ∧
              count.val ≤ N ∧ ra.length = N ∧
              (vals ra).take count.val = (routeAxes q.listed ne (orientationOf q.transform)).map (·.val)) ∧
            unifiedBuildRoute (layoutOf c.input) q.listed ne (orientationOf q.transform)
              (q.full (q.listed.getLast ne)) c.permuteDims = some parts ∧
            ∀ (axesS : Slice Std.Usize) (seen : Slice Bool),
              vals axesS = (routeAxes q.listed ne (orientationOf q.transform)).map (·.val) →
              seen.length = N →
              ∃ rows seen', route_len axesS seen = ok (.Ok rows, seen') ∧
              ∀ (dc pm nx dcs pms : Slice Std.Usize) (ds : Slice Bool),
                dc.length = M → pm.length = N → nx.length = N →
                dcs.length = rows.val * M → pms.length = rows.val * N → ds.length = rows.val →
                ∃ out, route_plan decomp perm axesS c.permuteDims dc pm nx dcs pms ds = ok out ∧
                  StageRows parts.stages out ∧ parts.stages.length = rows.val := by
  refine ⟨fun e rejected => by simp [rankRoute, rejected, Except.bind],
    fun _ => agreeViaMin_eq sem _ s, ?_⟩
  intro q b resolved
  dsimp only
  intro mask realAxis axesOut global decomp perm hmask hreal hout hg hd hp
  have hrequest : PencilSpec.Algorithm.Fft.PlanRequest.resolveRequest (calls s).input.globalShape
      (calls s).axes (calls s).shape (calls s).family = .ok q := by
    obtain ⟨a, ha, h⟩ := (PencilSpec.Algorithm.Fft.PlanBuild.bind_ok _ _ _).mp resolved
    cases he : (calls s).engine with
    | error e => simp [he, Except.bind] at h
    | ok e =>
      rw [he] at h
      obtain ⟨p, _, hp⟩ := (map_ok _ _ _).mp h
      obtain rfl := (Prod.mk.inj hp).1
      exact ha
  rw [rankRoute_eq resolved]
  obtain ⟨rg, hrg, result⟩ := build_route_route_final (calls s) q (res.route s)
    (fun _ => listed_ne_nil (NeZero.pos N) _ _ _ _ _ hrequest)
    mask realAxis axesOut hmask hreal hout global decomp perm hg hd hp
  refine ⟨rg, hrg, ?_⟩
  cases hroute : (calls s).route q (res.route s) with
  | error e => rw [hroute] at result; exact result
  | ok parts =>
    rw [hroute] at result
    obtain ⟨geom, noFault, ne, _, route, rows⟩ := result
    obtain ⟨out, hw, count, hc, hs, hb, hn, hv⟩ := route_axes_routeAxes_final q.listed
      ne (orientationOf q.transform) mask realAxis axesOut hmask (hreal ne) hout
    refine ⟨geom, noFault, ne, ⟨count, out.2, ?_, hn, hb, hs, hv⟩, route, rows⟩
    rw [hw, ← hc]

/-- Only after route construction and stage/boundary setup succeed does
`check_stage_lengths` read the generated folds. Its largest length is what the
warm-up receives, and a check error prevents warm-up altogether. -/
theorem rankPrepare_final [NeZero n] (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (res : Resources n) (s : Fin n) (width : res.usizeMax = Usize.max) :
    (∀ e, rankRoute calls res s = .error e → rankPrepare calls res s = .error e) ∧
    ((∀ r, ∃ p, rankRoute calls res r = .ok p) → HeaderAgreesOp calls 139 →
      agreeViaMin sem (rankPrepare calls res) s = ok (agreeResult (rankPrepare calls res) s)) ∧
    ∀ q b parts, (calls s).resolve = .ok (q, b) → rankRoute calls res s = .ok parts →
      (∀ e, res.prepareSetup s = some e → rankPrepare calls res s = .error e) ∧
      (res.prepareSetup s = none → ∀ (logical : Slice (Option (Option Std.Usize)))
          (dims : Slice (Aeneas.Std.Array Std.Usize 3#usize)),
        dvals dims = (prepareList (calls s) q parts).map
          (fun t => [t.1.1, t.1.2.1, t.1.2.2]) →
        lvals logical = (prepareList (calls s) q parts).map
          (fun t => t.2.map fun k => checkedLogicalDftLen Usize.max k t.1.2.1) →
        ∃ out, stage_lengths logical dims = ok out ∧
          match out with
          | .Ok req => req.val = (prepareList (calls s) q parts).foldl
                (fun m t => max m (t.1.1 * t.1.2.1 * t.1.2.2)) 0 ∧
              rankPrepare calls res s = (match res.prepareWarm s with
                | some e => .error e
                | none => .ok ())
          | .Err .InvalidShape => rankPrepare calls res s = .error .invalidShape
          | .Err .PreparationFailed => rankPrepare calls res s = .error .otherPreflight
          | .Err _ => False) := by
  refine ⟨?_, fun _ _ => agreeViaMin_eq sem _ s, ?_⟩
  · intro err rejected
    cases h : (calls s).resolve with
    | ok qb => rw [rankPrepare_eq h, rejected]; rfl
    | error err' => simpa [rankRoute, rankPrepare, h, Except.bind] using rejected
  · intro q b parts resolved route
    rw [rankPrepare_eq resolved, route]
    simp only [Except.bind, width]
    obtain ⟨setup, stages⟩ := build_core_prepare_final (calls s) q parts
      (res.prepareSetup s) (res.prepareWarm s)
    refine ⟨setup, fun hs logical dims hd hl => ?_⟩
    obtain ⟨out, hrun, h⟩ := stages hs logical dims hd hl
    refine ⟨out, hrun, ?_⟩
    cases out with
    | Ok req => cases hw : res.prepareWarm s <;> simpa only [hw] using h
    | Err err => cases err <;> exact h

end PencilSpec.Impl.Fft.PlanBuildLocal
