"""End-to-end dry-run script exercising Phase 3 LangGraph + PydanticAI monitoring.

Supports:
  --mode mock       Offline deterministic STAC/COG fixtures + PydanticAI FunctionModel VLM + SQLite checkpoints
  --mode live-stac  Queries live Microsoft Planetary Computer STAC for a tropical forest plot and runs ingestion/graph
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.types import Command

from agent_graph import (
    build_monitoring_graph,
    configure_langsmith_env,
    create_sqlite_checkpointer,
)
from ingestion import EECUBudgetTracker, SpatialIngestionPipeline
from schemas import AlignedChipBundle, PlotSubmission, TimeWindow
from tier1_perception import (
    EUDRBaselineEvaluator,
    EUDRBaselineRasterInputs,
    OperationalAlertSignals,
    Tier1VerificationEngine,
)
from tier2_models import (
    ForestChatMCINet,
    ForestNetDriverClassifier,
    MultiEarthSAROpticalFusionNet,
    Tier2InferenceService,
    set_deterministic_seed,
)
from tools import (
    MonitoringToolDeps,
    build_offline_visual_audit_model,
    create_mock_synthetic_bundle_helper,
)


class _StubMockIngestionPipeline(SpatialIngestionPipeline):
    """Offline SpatialIngestionPipeline serving deterministic aligned bundles without network calls."""

    def __init__(self, bundle_factory: Any) -> None:
        super().__init__()
        self._bundle_factory = bundle_factory

    async def ingest_plot(
        self,
        plot: PlotSubmission,
        *,
        t1_window: TimeWindow,
        t2_window: TimeWindow,
        prefer_cdse_optical: bool = False,
        include_ee_baseline: bool = True,
    ) -> AlignedChipBundle:
        bundle, _ = self._bundle_factory(plot)
        return bundle


def _build_lightweight_tier2_service() -> Tier2InferenceService:
    set_deterministic_seed(42)
    return Tier2InferenceService(
        forestchat_model=ForestChatMCINet(
            embed_dims=(16, 32, 64, 128),
            depths=(1, 1, 1, 1),
            num_heads=(1, 2, 2, 4),
            decoder_dim=32,
        ),
        sar_fusion_model=MultiEarthSAROpticalFusionNet(base_channels=16),
        driver_model=ForestNetDriverClassifier(
            stage_channels=(16, 24, 32, 48),
            fpn_dim=32,
        ),
        checkpoint_version="dryrun-tier2-v1",
        use_bf16=False,
    )


def _build_deps(
    workspace_root: Path,
    *,
    cloud_cover_pct: float = 5.0,
    deforested: bool = True,
    ocean_only: bool = False,
    plantation_fraction: float = 0.0,
    alert_signals: OperationalAlertSignals | None = None,
    force_vlm_disagree: bool = False,
    live_stac: bool = False,
) -> MonitoringToolDeps:
    tracker = EECUBudgetTracker(daily_limit_eecu_sec=100.0)
    raster_cache: dict[str, EUDRBaselineRasterInputs] = {}

    def _bundle_factory(plot: PlotSubmission) -> tuple[AlignedChipBundle, EUDRBaselineRasterInputs]:
        bundle, rasters = create_mock_synthetic_bundle_helper(
            plot,
            cloud_cover_pct=cloud_cover_pct,
            deforested=deforested,
            ocean_only=ocean_only,
            plantation_fraction=plantation_fraction,
        )
        raster_cache[plot.plot_id] = rasters
        return bundle, rasters

    pipeline: SpatialIngestionPipeline
    if live_stac:
        pipeline = SpatialIngestionPipeline()
    else:
        pipeline = _StubMockIngestionPipeline(_bundle_factory)

    tier1 = Tier1VerificationEngine(
        baseline_evaluator=EUDRBaselineEvaluator(budget_tracker=tracker)
    )
    tier2 = _build_lightweight_tier2_service()

    return MonitoringToolDeps(
        mcp_workspace_root=workspace_root,
        ingestion_pipeline=pipeline,
        tier1_engine=tier1,
        tier2_service=tier2,
        budget_tracker=tracker,
        baseline_rasters_provider=lambda p, _b: raster_cache.get(p.plot_id),
        alert_signals_provider=(lambda _p, _b: alert_signals) if alert_signals is not None else None,
        vlm_model=build_offline_visual_audit_model(force_disagreement=force_vlm_disagree),
    )


def run_mock_dry_run() -> dict[str, Any]:
    """Run all Phase 3 graph pathways against deterministic offline fixtures + SQLite checkpointer."""
    configure_langsmith_env(enabled=False)
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="forest_dryrun_") as tmp:
        root = Path(tmp)
        workspace = root / "mcp_workspace"
        db_path = root / "checkpoints.sqlite"
        checkpointer = create_sqlite_checkpointer(db_path)

        base_plot = {
            "plot_id": "dryrun-amazon-001",
            "geometry": {"type": "Point", "coordinates": [-60.0217, -3.1190]},
            "declared_area_ha": 2.5,
        }
        t1_win = TimeWindow(start=datetime(2020, 6, 1, tzinfo=UTC), end=datetime(2020, 9, 30, tzinfo=UTC))
        t2_win = TimeWindow(start=datetime(2026, 6, 1, tzinfo=UTC), end=datetime(2026, 9, 30, tzinfo=UTC))

        # 1. Clear-sky HYBRID verified run
        deps_hybrid = _build_deps(
            workspace / "hybrid",
            cloud_cover_pct=4.0,
            alert_signals=OperationalAlertSignals(
                radd_max_confidence_pct=98.5,
                radd_alert_pixels=14,
                glad_s2_alert_pixels=10,
                glad_s2_observation_count=2,
                spatial_overlap_override=True,
            ),
        )
        graph_hybrid = build_monitoring_graph(deps_hybrid, checkpointer=checkpointer)
        out_hybrid = graph_hybrid.invoke(
            {
                "raw_submission": base_plot,
                "t1_window": t1_win,
                "t2_window": t2_win,
                "step_count": 0,
                "status": "RUNNING",
            },
            config={"configurable": {"thread_id": "dryrun-hybrid"}},
        )
        results["hybrid_verified"] = {
            "status": out_hybrid["status"],
            "sensor_route": out_hybrid["sensor_route"],
            "cloud_cover_pct": out_hybrid["cloud_cover_pct"],
            "claims_count": len(out_hybrid["atomic_claims"]),
            "artifact_exists": Path(out_hybrid["visual_audit_artifact_path"]).exists(),
        }

        # 2. Cloudy >20% SAR_FALLBACK with confirmed RADD
        deps_sar = _build_deps(
            workspace / "sar_fallback",
            cloud_cover_pct=65.0,
            alert_signals=OperationalAlertSignals(
                radd_max_confidence_pct=98.8,
                radd_alert_pixels=18,
                ldacs_dist_pixels=6,
                ldacs_observation_count=2,
            ),
        )
        graph_sar = build_monitoring_graph(deps_sar, checkpointer=checkpointer)
        out_sar = graph_sar.invoke(
            {
                "raw_submission": {**base_plot, "plot_id": "dryrun-sar-002"},
                "t1_window": t1_win,
                "t2_window": t2_win,
                "step_count": 0,
                "status": "RUNNING",
            },
            config={"configurable": {"thread_id": "dryrun-sar"}},
        )
        results["sar_fallback_verified"] = {
            "status": out_sar["status"],
            "sensor_route": out_sar["sensor_route"],
            "cloud_cover_pct": out_sar["cloud_cover_pct"],
        }

        # 3. HITL pause + SQLite resume via Command(resume=...)
        deps_hitl = _build_deps(
            workspace / "hitl",
            cloud_cover_pct=70.0,
            alert_signals=OperationalAlertSignals(
                radd_max_confidence_pct=86.0,
                radd_alert_pixels=4,
            ),
        )
        graph_hitl = build_monitoring_graph(deps_hitl, checkpointer=checkpointer)
        hitl_cfg = {"configurable": {"thread_id": "dryrun-hitl-pause"}}
        paused = graph_hitl.invoke(
            {
                "raw_submission": {**base_plot, "plot_id": "dryrun-hitl-003"},
                "t1_window": t1_win,
                "t2_window": t2_win,
                "step_count": 0,
                "status": "RUNNING",
            },
            config=hitl_cfg,
        )
        resumed = graph_hitl.invoke(
            Command(resume={"action": "CONFIRM_ABSTAIN", "approved": False, "reviewer": "analyst-1"}),
            config=hitl_cfg,
        )
        results["hitl_pause_resume"] = {
            "paused_has_interrupt": "__interrupt__" in paused,
            "paused_status": paused["status"],
            "resumed_status": resumed["status"],
            "human_decision": resumed["human_decision"],
        }

        # 4. Budget circuit breaker
        out_budget = graph_hybrid.invoke(
            {
                "raw_submission": {**base_plot, "plot_id": "dryrun-budget-004"},
                "t1_window": t1_win,
                "t2_window": t2_win,
                "step_count": 20,
                "max_steps": 20,
                "status": "RUNNING",
            },
            config={"configurable": {"thread_id": "dryrun-budget"}},
        )
        results["budget_circuit_breaker"] = {
            "status": out_budget["status"],
            "error_message": out_budget["error_message"],
        }

    return results


def run_live_stac_dry_run() -> dict[str, Any]:
    """Query live Microsoft Planetary Computer STAC metadata for Sentinel-2 & Sentinel-1."""
    from ingestion import PlanetaryComputerClient

    pc = PlanetaryComputerClient()
    bbox = (-60.03, -3.13, -60.01, -3.11)
    t2_win = TimeWindow(start=datetime(2024, 7, 1, tzinfo=UTC), end=datetime(2024, 9, 30, tzinfo=UTC))
    s2_items = pc.search_items(collection="sentinel-2-l2a", bbox=bbox, time_window=t2_win, limit=5)
    s1_items = pc.search_items(collection="sentinel-1-rtc", bbox=bbox, time_window=t2_win, limit=5)
    return {
        "mode": "live-stac",
        "s2_items_found": len(s2_items),
        "s1_items_found": len(s1_items),
        "sample_s2_id": s2_items[0].id if s2_items else None,
        "sample_s1_id": s1_items[0].id if s1_items else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run Phase 3 Agentic Forest Monitoring Graph.")
    parser.add_argument(
        "--mode",
        choices=("mock", "live-stac"),
        default="mock",
        help="Execution mode: deterministic offline mock fixtures or live Planetary Computer STAC.",
    )
    args = parser.parse_args()

    if args.mode == "mock":
        summary = run_mock_dry_run()
    else:
        summary = run_live_stac_dry_run()

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
