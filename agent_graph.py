"""Fault-tolerant LangGraph state machine orchestrating Phase 1 & Phase 2 EUDR monitoring.

Implements the deterministic Phase 3 state graph with:
  - Typed `MonitoringState` tracked via LangGraph `MemorySaver` or `SqliteSaver` checkpoints
  - Node 1: `validate_and_ingest` (Pydantic geometry + COG streaming + ocean/urban guard)
  - Conditional edge: `route_sensor_modality` (HYBRID vs SAR_FALLBACK vs HITL abstention)
  - Node 2: `run_perception_and_driver` (Tier 1 + Tier 2 inside sandboxed MCP_WORKSPACE_ROOT)
  - Node 3: `cross_modal_visual_audit` (4-panel PNG + non-blank variance check + VLM BinaryContent)
  - Node 4: `verify_atomic_claims_and_report` (AtomicClaim verification + EUDR JSON audit record)
  - `hitl_abstention_node` using LangGraph `interrupt()` for pause/resume human review
  - `budget_aborted_node` enforcing `max_steps = 20` + cumulative token & EECU cost ceilings
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sqlite3
from collections.abc import Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from ingestion import QuotaCircuitBreakerError
from schemas import AlignedChipBundle, PlotSubmission, TimeWindow
from tier1_perception import ConsensusTier
from tools import (
    AtomicClaim,
    EUDRAuditReport,
    FinalVerificationJudgeReport,
    MonitoringToolDeps,
    OceanUrbanMaskRejectionError,
    PerceptionOutputs,
    SandboxPathViolationError,
    SARQualityCheck,
    SensorRoute,
    VisualArtifactBlankError,
    VisualAuditResult,
    assess_sar_backscatter_quality,
    decompose_and_verify_atomic_claims,
    evaluate_final_verification_judge,
    run_cross_modal_visual_audit,
    run_ingest_and_mask_check,
    run_perception_pipeline,
)

DEFAULT_MAX_STEPS: int = 20
DEFAULT_MAX_TOKEN_COST_USD: float = 0.50
DEFAULT_MAX_EECU_SECONDS: float = 3600.0

GraphStatus = Literal[
    "RUNNING",
    "VERIFIED",
    "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW",
    "ABORTED_BUDGET",
    "FAILED_VALIDATION",
]


class MonitoringState(TypedDict, total=False):
    """Typed LangGraph state for deterministic forest monitoring & EUDR verification."""

    # Required / core prompt-specified state contract fields
    plot_submission: PlotSubmission | None
    chip_bundle: AlignedChipBundle | None
    cloud_cover_pct: float
    sensor_route: SensorRoute
    sar_quality: SARQualityCheck | None
    perception_outputs: PerceptionOutputs | dict[str, Any] | None
    visual_audit_artifact_path: str | None
    visual_audit_verdict: VisualAuditResult | None
    atomic_claims: list[AtomicClaim]
    step_count: int
    status: GraphStatus

    # Input / execution / guardrail metadata
    raw_submission: dict[str, Any] | PlotSubmission
    t1_window: TimeWindow
    t2_window: TimeWindow
    prefer_cdse_optical: bool
    include_ee_baseline: bool

    max_steps: int
    max_token_cost_usd: float
    max_eecu_seconds: float
    token_cost_usd: float
    eecu_seconds_used: float

    hitl_reason: str | None
    human_decision: dict[str, Any] | None
    error_message: str | None
    final_audit_report: EUDRAuditReport | None
    final_judge_report: FinalVerificationJudgeReport | None


def _run_coro_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async coroutine safely from synchronous LangGraph nodes."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Inside an already-running loop (e.g., pytest-asyncio), run in a dedicated thread
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


def _is_budget_or_step_exceeded(state: MonitoringState) -> str | None:
    """Return abort reason if step_count, token cost, or EECU budget is exceeded."""
    steps = int(state.get("step_count", 0))
    max_steps = int(state.get("max_steps", DEFAULT_MAX_STEPS))
    if steps >= max_steps:
        return f"Step circuit breaker tripped: step_count={steps} >= max_steps={max_steps}."

    token_cost = float(state.get("token_cost_usd", 0.0))
    max_token_cost = float(state.get("max_token_cost_usd", DEFAULT_MAX_TOKEN_COST_USD))
    if token_cost > max_token_cost:
        return (
            f"Token cost circuit breaker tripped: "
            f"token_cost_usd=${token_cost:.4f} > max_token_cost_usd=${max_token_cost:.4f}."
        )

    eecu_used = float(state.get("eecu_seconds_used", 0.0))
    max_eecu = float(state.get("max_eecu_seconds", DEFAULT_MAX_EECU_SECONDS))
    if eecu_used > max_eecu:
        return (
            f"EECU circuit breaker tripped: "
            f"eecu_seconds_used={eecu_used:.2f}s > max_eecu_seconds={max_eecu:.2f}s."
        )
    return None


def _has_confirmed_or_corroborated_sar(
    deps: MonitoringToolDeps,
    plot: PlotSubmission,
    bundle: AlignedChipBundle,
) -> tuple[bool, bool]:
    """Inspect operational SAR alerts & backscatter to distinguish single unconfirmed SAR obs.

    Returns (sar_confirmed_or_corroborated, single_unconfirmed_observation).
    """
    signals = deps.alert_signals_provider(plot, bundle) if deps.alert_signals_provider else None
    if signals is not None:
        radd_px = signals.radd_alert_pixels
        radd_conf = signals.radd_max_confidence_pct
        ldacs_px = signals.ldacs_dist_pixels
        ldacs_obs = signals.ldacs_observation_count
        glad_px = signals.glad_s2_alert_pixels
    elif bundle.provenance.baseline_and_alerts is not None:
        op = bundle.provenance.baseline_and_alerts.operational_alerts
        radd_px = op.radd_alert_pixel_count
        radd_conf = 98.0 if op.radd_alert_detected else 0.0
        ldacs_px = op.opera_dist_pixel_count
        ldacs_obs = 2 if op.opera_dist_alert_detected else 0
        glad_px = op.glad_s2_alert_pixel_count
    else:
        return True, False

    has_sar = bundle.t1_sar is not None and bundle.t2_sar is not None
    radd_confirmed = radd_px > 0 and radd_conf >= 97.5
    ldacs_confirmed = ldacs_px > 0 and ldacs_obs >= 2
    radd_unconfirmed_only = (
        radd_px > 0
        and radd_conf < 97.5
        and glad_px == 0
        and not ldacs_confirmed
    )

    if radd_unconfirmed_only:
        return False, True
    if radd_confirmed or ldacs_confirmed:
        return True, False
    # No unconfirmed alert present and SAR imagery available for SAU-MTF fallback
    if has_sar and radd_px == 0 and ldacs_px == 0:
        return True, False
    return False, True


_ALLOWED_CHECKPOINT_MODULES: list[tuple[str, str]] = [
    ("schemas", "TimeWindow"),
    ("schemas", "PlotSubmission"),
    ("schemas", "AlignedChipBundle"),
    ("schemas", "DatasetProvenance"),
    ("schemas", "SourceSceneMetadata"),
    ("schemas", "BaselineAndAlertSummary"),
    ("schemas", "ForestTypologySummary"),
    ("schemas", "HansenGFCSummary"),
    ("schemas", "OperationalAlertSummary"),
    ("tier1_perception", "EUDRBaselineEligibility"),
    ("tier1_perception", "AlertConsensusResult"),
    ("tier1_perception", "AlphaEarthProbeResult"),
    ("tier1_perception", "Tier1PerceptionReport"),
    ("tier1_perception", "ConsensusTier"),
    ("tier1_perception", "LandCoverTransitionClass"),
    ("tier2_models", "Tier2ToolInferenceOutput"),
    ("tools", "PerceptionOutputs"),
    ("tools", "PhotoInterpreterAuditOutput"),
    ("tools", "SARQualityCheck"),
    ("tools", "VisualAuditResult"),
    ("tools", "AtomicClaim"),
    ("tools", "VerifiedClaimRecord"),
    ("tools", "DatasetProvenanceSummary"),
    ("tools", "FinalVerificationJudgeReport"),
    ("tools", "EUDRAuditReport"),
]


def _build_checkpoint_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(
        pickle_fallback=True,
        allowed_msgpack_modules=_ALLOWED_CHECKPOINT_MODULES,
    )


def create_sqlite_checkpointer(db_path: str | Path) -> SqliteSaver:
    """Create a thread-safe SQLite checkpointer supporting NumPy/Pydantic MonitoringState."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(conn, serde=_build_checkpoint_serde())


def create_memory_checkpointer() -> MemorySaver:
    """Create an in-memory LangGraph checkpointer for fast unit testing."""
    return MemorySaver(serde=_build_checkpoint_serde())


def configure_langsmith_env(
    *,
    project_name: str = "forest-monitoring-eudr",
    enabled: bool = False,
) -> dict[str, str]:
    """Optionally configure LangSmith tracing environment variables without requiring secrets."""
    updates: dict[str, str] = {}
    if enabled and os.environ.get("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", project_name)
        updates = {
            "LANGSMITH_TRACING": os.environ["LANGSMITH_TRACING"],
            "LANGSMITH_PROJECT": os.environ["LANGSMITH_PROJECT"],
        }
    return updates


def _build_audit_report(
    state: MonitoringState,
    *,
    status: Literal[
        "VERIFIED",
        "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW",
        "ABORTED_BUDGET",
        "FAILED_VALIDATION",
    ],
    compliance_verdict: str,
) -> EUDRAuditReport:
    plot = state.get("plot_submission")
    plot_id = plot.plot_id if plot is not None else str(
        (state.get("raw_submission") or {}).get("plot_id", "unknown-plot")
        if isinstance(state.get("raw_submission"), dict)
        else "unknown-plot"
    )
    perc = state.get("perception_outputs")
    if isinstance(perc, PerceptionOutputs):
        t1 = perc.tier1_report
        t2 = perc.tier2_output
        baseline_eligible: bool | None = t1.baseline_eligibility.baseline_eligible
        natural_ha = t1.baseline_eligibility.natural_forest_ha
        plantation_ha = t1.baseline_eligibility.plantation_ha
        defor_ha = 0.0 if compliance_verdict == "AGRICULTURAL_PLANTATION_EXCLUDED" else perc.change_mask_ha
        consensus_tier: str | None = t1.alert_consensus.consensus_tier.value
        driver_class: str | None = t2.driver_class
        driver_probs = dict(t2.driver_probabilities)
    else:
        baseline_eligible = None
        natural_ha = 0.0
        plantation_ha = 0.0
        defor_ha = 0.0
        consensus_tier = None
        driver_class = None
        driver_probs = {}

    return EUDRAuditReport(
        plot_id=plot_id,
        status=status,
        sensor_route=state.get("sensor_route"),
        compliance_verdict=compliance_verdict,
        baseline_eligible=baseline_eligible,
        natural_forest_ha=natural_ha,
        plantation_ha=plantation_ha,
        deforestation_ha=defor_ha,
        consensus_tier=consensus_tier,
        driver_class=driver_class,
        driver_probabilities=driver_probs,
        visual_audit_artifact_path=state.get("visual_audit_artifact_path"),
        visual_audit_verdict=state.get("visual_audit_verdict"),
        atomic_claims=list(state.get("atomic_claims") or []),
        final_judge_report=state.get("final_judge_report"),
        step_count=int(state.get("step_count", 0)),
        token_cost_usd=round(float(state.get("token_cost_usd", 0.0)), 6),
        eecu_seconds_used=round(float(state.get("eecu_seconds_used", 0.0)), 4),
        human_review_reason=state.get("hitl_reason"),
        human_decision=state.get("human_decision"),
        error_message=state.get("error_message"),
    )


def build_monitoring_graph(
    deps: MonitoringToolDeps,
    *,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the deterministic Phase 3 LangGraph StateGraph with checkpointing."""

    # ------------------------------------------------------------------
    # Node 1: validate_and_ingest
    # ------------------------------------------------------------------
    def validate_and_ingest(state: MonitoringState) -> dict[str, Any]:
        next_step = int(state.get("step_count", 0)) + 1
        abort_reason = _is_budget_or_step_exceeded(state)
        if abort_reason:
            return {
                "step_count": next_step,
                "status": "ABORTED_BUDGET",
                "error_message": abort_reason,
            }

        raw_sub = state.get("raw_submission") or state.get("plot_submission")
        if raw_sub is None:
            err = "Missing raw_submission or plot_submission in initial MonitoringState."
            return {
                "step_count": next_step,
                "status": "FAILED_VALIDATION",
                "error_message": err,
                "final_audit_report": _build_audit_report(
                    {**state, "step_count": next_step, "error_message": err},
                    status="FAILED_VALIDATION",
                    compliance_verdict="VALIDATION_ERROR",
                ),
            }

        t1_win = state.get("t1_window") or TimeWindow(
            start=datetime(2020, 6, 1, tzinfo=UTC),
            end=datetime(2020, 9, 30, tzinfo=UTC),
        )
        t2_win = state.get("t2_window") or TimeWindow(
            start=datetime(2026, 6, 1, tzinfo=UTC),
            end=datetime(2026, 9, 30, tzinfo=UTC),
        )

        try:
            plot, bundle, _ = _run_coro_sync(
                run_ingest_and_mask_check(
                    deps,
                    raw_submission=raw_sub,
                    t1_window=t1_win,
                    t2_window=t2_win,
                    prefer_cdse_optical=bool(state.get("prefer_cdse_optical", False)),
                    include_ee_baseline=bool(state.get("include_ee_baseline", True)),
                )
            )
        except (ValidationError, ValueError, TypeError, OceanUrbanMaskRejectionError) as exc:
            err = f"{type(exc).__name__}: {exc}"
            next_state: MonitoringState = {
                **state,
                "step_count": next_step,
                "status": "FAILED_VALIDATION",
                "error_message": err,
            }
            return {
                "step_count": next_step,
                "status": "FAILED_VALIDATION",
                "error_message": err,
                "final_audit_report": _build_audit_report(
                    next_state,
                    status="FAILED_VALIDATION",
                    compliance_verdict="REJECTED_SCHEMA_OR_MASK",
                ),
            }
        except QuotaCircuitBreakerError as exc:
            return {
                "step_count": next_step,
                "status": "ABORTED_BUDGET",
                "error_message": str(exc),
                "eecu_seconds_used": deps.budget_tracker.used_eecu_sec,
            }

        eecu_used = float(state.get("eecu_seconds_used", 0.0)) + (
            bundle.provenance.baseline_and_alerts.eecu_seconds_consumed
            if bundle.provenance.baseline_and_alerts is not None
            else 0.0
        )

        cloud_pct = float(bundle.cloud_cover_pct)
        sar_quality = assess_sar_backscatter_quality(plot, bundle)
        deps.chip_cache[plot.plot_id] = (plot, bundle)
        if cloud_pct > 20.0:
            route: SensorRoute = "SAR_FALLBACK"
            if not sar_quality.is_sar_usable:
                hitl_reason = (
                    f"Optical occluded ({cloud_pct:.1f}% cloud) and SAR backscatter is ambiguous "
                    f"or corrupted ({sar_quality.corruption_reason})."
                )
            else:
                sar_ok, unconfirmed_only = _has_confirmed_or_corroborated_sar(deps, plot, bundle)
                hitl_reason = (
                    "Optical occluded (>20% cloud) and SAR shows only a single unconfirmed alert observation."
                    if (not sar_ok or unconfirmed_only)
                    else None
                )
        else:
            route = "HYBRID" if (bundle.t1_sar is not None and bundle.t2_sar is not None) else "OPTICAL_PRIMARY"
            hitl_reason = None

        updates: dict[str, Any] = {
            "plot_submission": plot,
            "chip_bundle": bundle,
            "cloud_cover_pct": cloud_pct,
            "sensor_route": route,
            "sar_quality": sar_quality,
            "perception_outputs": state.get("perception_outputs"),
            "visual_audit_artifact_path": state.get("visual_audit_artifact_path"),
            "visual_audit_verdict": state.get("visual_audit_verdict"),
            "atomic_claims": list(state.get("atomic_claims") or []),
            "step_count": next_step,
            "eecu_seconds_used": eecu_used,
            "status": "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW" if hitl_reason else "RUNNING",
            "hitl_reason": hitl_reason,
            "error_message": None,
        }
        return updates

    def route_after_ingest(state: MonitoringState) -> str:
        if state.get("status") == "FAILED_VALIDATION" or state.get("error_message"):
            if state.get("status") == "ABORTED_BUDGET":
                return "budget_aborted_node"
            return END
        if _is_budget_or_step_exceeded(state) or state.get("status") == "ABORTED_BUDGET":
            return "budget_aborted_node"

        cloud_pct = float(state.get("cloud_cover_pct", 0.0))
        if cloud_pct > 20.0 and state.get("hitl_reason"):
            return "hitl_abstention_node"
        if cloud_pct > 20.0:
            # Explicit SAR_FALLBACK route
            return "run_perception_and_driver"
        # HYBRID or OPTICAL_PRIMARY route
        return "run_perception_and_driver"

    # ------------------------------------------------------------------
    # Node 2: run_perception_and_driver
    # ------------------------------------------------------------------
    def run_perception_and_driver(state: MonitoringState) -> dict[str, Any]:
        next_step = int(state.get("step_count", 0)) + 1
        abort_reason = _is_budget_or_step_exceeded(state)
        if abort_reason:
            return {
                "step_count": next_step,
                "status": "ABORTED_BUDGET",
                "error_message": abort_reason,
            }

        plot = state["plot_submission"]
        bundle = state["chip_bundle"]
        assert plot is not None and bundle is not None
        sensor_route = state.get("sensor_route", "HYBRID")

        try:
            perception = run_perception_pipeline(
                deps,
                plot=plot,
                bundle=bundle,
                sensor_route=sensor_route,
            )
        except QuotaCircuitBreakerError as exc:
            return {
                "step_count": next_step,
                "status": "ABORTED_BUDGET",
                "error_message": str(exc),
                "eecu_seconds_used": deps.budget_tracker.used_eecu_sec,
            }
        except SandboxPathViolationError as exc:
            return {
                "step_count": next_step,
                "status": "FAILED_VALIDATION",
                "error_message": f"Sandbox security violation: {exc}",
            }

        eecu_used = float(state.get("eecu_seconds_used", 0.0)) + perception.eecu_seconds_consumed
        deps.perception_cache[plot.plot_id] = perception
        hitl_reason: str | None = None
        if perception.plantation_boundary_ambiguous:
            hitl_reason = (
                f"Plantation boundary overlap ambiguity: {perception.plantation_overlap_pct:.1f}% "
                f"plantation/tree-crop overlap alongside {perception.tier1_report.baseline_eligibility.natural_forest_ha:.2f} ha natural forest."
            )
        elif perception.tier1_report.final_compliance_status == "AGRICULTURAL_PLANTATION_EXCLUDED":
            # Commercial agricultural tree crops / rotational plantation harvests are explicitly
            # excluded under EUDR and proceed directly to VLM audit + verified reporting.
            hitl_reason = None
        elif (
            perception.tier1_report.alert_consensus.abstain
            or perception.tier1_report.alert_consensus.consensus_tier == ConsensusTier.LOW_CONFIDENCE_UNCONFIRMED
        ):
            hitl_reason = (
                "Tier 1 alert consensus returned LOW_CONFIDENCE_UNCONFIRMED (single unconfirmed observation)."
            )

        return {
            "perception_outputs": perception,
            "step_count": next_step,
            "eecu_seconds_used": eecu_used,
            "hitl_reason": hitl_reason,
            "status": "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW" if hitl_reason else "RUNNING",
        }

    def route_after_perception(state: MonitoringState) -> str:
        if state.get("status") == "FAILED_VALIDATION":
            return END
        if _is_budget_or_step_exceeded(state) or state.get("status") == "ABORTED_BUDGET":
            return "budget_aborted_node"
        if state.get("hitl_reason"):
            return "hitl_abstention_node"
        return "cross_modal_visual_audit"

    # ------------------------------------------------------------------
    # Node 3: cross_modal_visual_audit
    # ------------------------------------------------------------------
    def cross_modal_visual_audit(state: MonitoringState) -> dict[str, Any]:
        next_step = int(state.get("step_count", 0)) + 1
        abort_reason = _is_budget_or_step_exceeded(state)
        if abort_reason:
            return {
                "step_count": next_step,
                "status": "ABORTED_BUDGET",
                "error_message": abort_reason,
            }

        plot = state["plot_submission"]
        bundle = state["chip_bundle"]
        perception = state["perception_outputs"]
        assert plot is not None and bundle is not None and isinstance(perception, PerceptionOutputs)

        try:
            png_path, verdict = _run_coro_sync(
                run_cross_modal_visual_audit(
                    deps,
                    plot=plot,
                    bundle=bundle,
                    perception=perception,
                )
            )
        except VisualArtifactBlankError as exc:
            return {
                "step_count": next_step,
                "status": "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW",
                "hitl_reason": f"Visual artifact failed non-blank variance check: {exc}",
            }

        token_cost = float(state.get("token_cost_usd", 0.0)) + verdict.estimated_cost_usd

        hitl_reason: str | None = None
        if not verdict.render_valid:
            hitl_reason = verdict.discrepancy_notes or (
                "Visual sanity audit detected blank, black, or NaN-corrupted composite panel."
            )
        elif verdict.cloud_shadow_contamination:
            hitl_reason = verdict.discrepancy_notes or (
                "Visual sanity audit detected red clearing polygon overlapping unmasked clouds/shadows in Panel 2."
            )
        elif not verdict.agrees_with_numeric_masks or verdict.alignment_verdict != "CONFIRMED":
            hitl_reason = (
                verdict.disagreement_reason
                or verdict.discrepancy_notes
                or "Cross-modal VLM visual audit disagreed with numeric deforestation mask outputs."
            )
        elif verdict.plantation_boundary_ambiguity:
            hitl_reason = "Visual audit flagged plantation boundary ambiguity requiring HITL review."
        elif bundle.cloud_cover_pct > 20.0 and not perception.tier1_report.alert_consensus.sar_corroborated and not verdict.visual_deforestation_confirmed:
            hitl_reason = "Optical occlusion >20% cloud without strong SAR/visual confirmation."

        return {
            "visual_audit_artifact_path": str(png_path),
            "visual_audit_verdict": verdict,
            "step_count": next_step,
            "token_cost_usd": token_cost,
            "hitl_reason": hitl_reason,
            "status": "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW" if hitl_reason else "RUNNING",
        }

    def route_after_visual_audit(state: MonitoringState) -> str:
        if _is_budget_or_step_exceeded(state) or state.get("status") == "ABORTED_BUDGET":
            return "budget_aborted_node"
        if state.get("hitl_reason"):
            return "hitl_abstention_node"
        return "verify_atomic_claims_and_report"

    # ------------------------------------------------------------------
    # Node 4: verify_atomic_claims_and_report
    # ------------------------------------------------------------------
    def verify_atomic_claims_and_report(state: MonitoringState) -> dict[str, Any]:
        next_step = int(state.get("step_count", 0)) + 1
        abort_reason = _is_budget_or_step_exceeded(state)
        if abort_reason:
            return {
                "step_count": next_step,
                "status": "ABORTED_BUDGET",
                "error_message": abort_reason,
            }

        plot = state["plot_submission"]
        bundle = state["chip_bundle"]
        perception = state["perception_outputs"]
        verdict = state["visual_audit_verdict"]
        assert (
            plot is not None
            and bundle is not None
            and isinstance(perception, PerceptionOutputs)
            and verdict is not None
        )

        claims, all_verified = decompose_and_verify_atomic_claims(
            plot=plot,
            bundle=bundle,
            perception=perception,
            visual_audit=verdict,
        )

        judge_report = evaluate_final_verification_judge(
            plot=plot,
            bundle=bundle,
            perception=perception,
            visual_audit=verdict,
        )

        if not all_verified:
            failed_notes = "; ".join(c.verification_note for c in claims if not c.verified)
            return {
                "atomic_claims": claims,
                "final_judge_report": judge_report,
                "step_count": next_step,
                "hitl_reason": f"Atomic claim verification failed: {failed_notes}",
                "status": "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW",
            }

        compliance_verdict = perception.tier1_report.final_compliance_status
        next_state: MonitoringState = {
            **state,
            "atomic_claims": claims,
            "final_judge_report": judge_report,
            "step_count": next_step,
            "status": "VERIFIED",
        }
        report = _build_audit_report(
            next_state,
            status="VERIFIED",
            compliance_verdict=compliance_verdict,
        )
        return {
            "atomic_claims": claims,
            "final_judge_report": judge_report,
            "step_count": next_step,
            "status": "VERIFIED",
            "final_audit_report": report,
        }

    def route_after_claims(state: MonitoringState) -> str:
        if _is_budget_or_step_exceeded(state) or state.get("status") == "ABORTED_BUDGET":
            return "budget_aborted_node"
        if state.get("hitl_reason") and state.get("status") != "VERIFIED":
            return "hitl_abstention_node"
        return END

    # ------------------------------------------------------------------
    # HITL Abstention Node (LangGraph interrupt pause/resume)
    # ------------------------------------------------------------------
    def hitl_abstention_node(state: MonitoringState) -> dict[str, Any]:
        next_step = int(state.get("step_count", 0)) + 1
        plot = state.get("plot_submission")
        reason = state.get("hitl_reason") or "Insufficient satellite evidence; analyst review required."

        review_payload = {
            "plot_id": plot.plot_id if plot is not None else "unknown",
            "status": "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW",
            "reason": reason,
            "cloud_cover_pct": float(state.get("cloud_cover_pct", 0.0)),
            "sensor_route": state.get("sensor_route"),
            "visual_audit_artifact_path": state.get("visual_audit_artifact_path"),
        }

        human_decision = interrupt(review_payload)
        decision_dict = (
            human_decision
            if isinstance(human_decision, dict)
            else {"decision": str(human_decision)}
        )

        action = str(decision_dict.get("action", decision_dict.get("decision", "HOLD_ABSTAIN"))).upper()
        approved = bool(decision_dict.get("approved", False)) or action in {
            "APPROVE",
            "APPROVE_VERIFIED",
            "APPROVE_COMPLIANT",
            "CONFIRM_DEFORESTATION",
            "OVERRIDE_VERIFIED",
        }
        rejected_invalid = action == "REJECT_INVALID_PLOT"

        if rejected_invalid:
            final_status: GraphStatus = "FAILED_VALIDATION"
            verdict_label = str(decision_dict.get("override_verdict", "REJECTED_INVALID_PLOT"))
        elif approved:
            final_status = "VERIFIED"
            verdict_label = str(
                decision_dict.get(
                    "override_verdict",
                    "NON_COMPLIANT_DEFORESTATION"
                    if action == "CONFIRM_DEFORESTATION"
                    else "COMPLIANT_NO_DEFORESTATION"
                    if action == "APPROVE_COMPLIANT"
                    else "HUMAN_APPROVED_COMPLIANCE_RECORD",
                )
            )
        else:
            final_status = "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW"
            verdict_label = "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW"

        next_state: MonitoringState = {
            **state,
            "step_count": next_step,
            "status": final_status,
            "human_decision": decision_dict,
            "hitl_reason": reason,
        }
        report = _build_audit_report(
            next_state,
            status=final_status,
            compliance_verdict=verdict_label,
        )
        return {
            "step_count": next_step,
            "status": final_status,
            "human_decision": decision_dict,
            "final_audit_report": report,
        }

    # ------------------------------------------------------------------
    # Budget Circuit Breaker Node
    # ------------------------------------------------------------------
    def budget_aborted_node(state: MonitoringState) -> dict[str, Any]:
        reason = state.get("error_message") or _is_budget_or_step_exceeded(state) or "Budget ceiling exceeded."
        next_state: MonitoringState = {
            **state,
            "status": "ABORTED_BUDGET",
            "error_message": reason,
        }
        report = _build_audit_report(
            next_state,
            status="ABORTED_BUDGET",
            compliance_verdict="ABORTED_BUDGET",
        )
        return {
            "status": "ABORTED_BUDGET",
            "error_message": reason,
            "final_audit_report": report,
        }

    # ------------------------------------------------------------------
    # Assemble & Compile StateGraph
    # ------------------------------------------------------------------
    builder: StateGraph[MonitoringState] = StateGraph(MonitoringState)
    builder.add_node("validate_and_ingest", validate_and_ingest)
    builder.add_node("run_perception_and_driver", run_perception_and_driver)
    builder.add_node("cross_modal_visual_audit", cross_modal_visual_audit)
    builder.add_node("verify_atomic_claims_and_report", verify_atomic_claims_and_report)
    builder.add_node("hitl_abstention_node", hitl_abstention_node)
    builder.add_node("budget_aborted_node", budget_aborted_node)

    builder.add_edge(START, "validate_and_ingest")
    builder.add_conditional_edges(
        "validate_and_ingest",
        route_after_ingest,
        {
            "run_perception_and_driver": "run_perception_and_driver",
            "hitl_abstention_node": "hitl_abstention_node",
            "budget_aborted_node": "budget_aborted_node",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "run_perception_and_driver",
        route_after_perception,
        {
            "cross_modal_visual_audit": "cross_modal_visual_audit",
            "hitl_abstention_node": "hitl_abstention_node",
            "budget_aborted_node": "budget_aborted_node",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "cross_modal_visual_audit",
        route_after_visual_audit,
        {
            "verify_atomic_claims_and_report": "verify_atomic_claims_and_report",
            "hitl_abstention_node": "hitl_abstention_node",
            "budget_aborted_node": "budget_aborted_node",
        },
    )
    builder.add_conditional_edges(
        "verify_atomic_claims_and_report",
        route_after_claims,
        {
            "hitl_abstention_node": "hitl_abstention_node",
            "budget_aborted_node": "budget_aborted_node",
            END: END,
        },
    )
    builder.add_edge("hitl_abstention_node", END)
    builder.add_edge("budget_aborted_node", END)

    active_cp = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_cp)


__all__ = [
    "DEFAULT_MAX_EECU_SECONDS",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_MAX_TOKEN_COST_USD",
    "GraphStatus",
    "MonitoringState",
    "build_monitoring_graph",
    "configure_langsmith_env",
    "create_memory_checkpointer",
    "create_sqlite_checkpointer",
]
