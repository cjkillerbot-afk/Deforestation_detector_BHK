"""FastAPI backend bridge exposing the LangGraph Agentic Forest Monitoring workflow.

Provides REST + Server-Sent Events (SSE) endpoints for:
  - Health & active MOCK/LIVE provider status (`GET /api/health`)
  - EUDR GeoJSON geometry & ocean/bound validation (`POST /api/validate-geometry`)
  - Real-time LangGraph state-machine node streaming via SSE (`POST /api/analyze/stream`)
  - SQLite checkpoint HITL pause/resume override (`POST /api/analyze/{thread_id}/resume`)
  - Sandboxed 4-panel audit PNG & composite serving (`GET /api/artifacts/{filename}`)

Startup command:
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import threading
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langgraph.types import Command
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pyproj import Geod
from shapely.geometry import Polygon

from agent_graph import (
    DEFAULT_MAX_EECU_SECONDS,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_TOKEN_COST_USD,
    build_monitoring_graph,
    create_sqlite_checkpointer,
)
from ingestion import (
    CDSEStacClient,
    EarthEngineBaselineFetcher,
    EECUBudgetTracker,
    PlanetaryComputerClient,
    SpatialIngestionPipeline,
)
from schemas import OPTICAL_BANDS, AlignedChipBundle, PlotSubmission, TimeWindow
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
    EUDRAuditReport,
    FinalVerificationJudgeReport,
    MonitoringToolDeps,
    PerceptionOutputs,
    VisualAuditResult,
    build_offline_visual_audit_model,
    create_mock_synthetic_bundle_helper,
)

_WGS84_GEOD = Geod(ellps="WGS84")
_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ALLOWED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"})
_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {"", "MY_GEMINI_API_KEY", "MY_APP_URL", "CHANGEME", "REPLACE_ME"}
)

MockScenario = Literal[
    "deforested_hybrid",
    "cloudy_sar_fallback",
    "hitl_unconfirmed_sar",
    "compliant_intact",
    "plantation_excluded",
    "vlm_disagree",
]

AnalystOverrideDecision = Literal[
    "APPROVE_COMPLIANT",
    "CONFIRM_DEFORESTATION",
    "REJECT_INVALID_PLOT",
]


def _is_configured_secret(value: str | None) -> bool:
    if value is None:
        return False
    cleaned = value.strip()
    return bool(cleaned) and cleaned not in _PLACEHOLDER_VALUES


def _is_pelagic_ocean_coordinate(lon: float, lat: float) -> bool:
    """Fast deterministic screen rejecting Null Island and deep open-ocean coordinates."""
    # Null Island / Gulf of Guinea deep pelagic zone
    if -10.0 <= lon <= 7.0 and -15.0 <= lat <= 3.5:
        return True
    # Central North Atlantic (west of Cape Verde / Canary / Azores)
    if -48.0 <= lon <= -32.0 and 10.0 <= lat <= 35.0:
        return True
    # Central South Atlantic
    if -35.0 <= lon <= 8.0 and -45.0 <= lat <= -18.0:
        return True
    # Central Pacific pelagic zone (south of Hawaii, well away from Polynesia/Americas)
    if -170.0 <= lon <= -110.0 and -15.0 <= lat <= 15.0:
        return True
    # Central Indian Ocean pelagic zone (east of Madagascar, west of Indonesia)
    if 55.0 <= lon <= 92.0 and -38.0 <= lat <= -12.0:
        return True
    # Southern Ocean south of Tierra del Fuego & Stewart Island
    return lat < -56.0


# ---------------------------------------------------------------------------
# Environment Configuration (pydantic-settings)
# ---------------------------------------------------------------------------


class MonitoringSettings(BaseSettings):
    """Typed environment settings loaded from `.env` and process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    gee_project_id: str | None = None
    pc_sdk_subscription_key: str | None = None
    cdse_client_id: str | None = None
    cdse_client_secret: str | None = None
    gemini_api_key: str | None = None

    mock_mode: bool | None = None
    app_url: str | None = None
    mcp_workspace_root: Path = Path("./artifacts/mcp_workspace")

    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1, le=100)
    max_token_cost_usd: float = Field(default=DEFAULT_MAX_TOKEN_COST_USD, gt=0.0)
    max_eecu_seconds: float = Field(default=DEFAULT_MAX_EECU_SECONDS, gt=0.0)
    daily_eecu_limit_sec: float = Field(default=3600.0, gt=0.0)

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    @property
    def configured_providers(self) -> dict[str, bool]:
        """Boolean provider status indicators (never returns raw key values)."""
        return {
            "gee_project_id": _is_configured_secret(self.gee_project_id),
            "pc_sdk_subscription_key": _is_configured_secret(self.pc_sdk_subscription_key),
            "cdse_oauth": (
                _is_configured_secret(self.cdse_client_id)
                and _is_configured_secret(self.cdse_client_secret)
            ),
            "gemini_api_key": _is_configured_secret(self.gemini_api_key),
        }

    @property
    def has_live_eo_credentials(self) -> bool:
        """True when at least one Earth Observation provider credential is configured."""
        status_map = self.configured_providers
        return (
            status_map["gee_project_id"]
            or status_map["pc_sdk_subscription_key"]
            or status_map["cdse_oauth"]
        )

    @property
    def effective_mock_mode(self) -> bool:
        """Respect explicit MOCK_MODE; default to True whenever live EO keys are missing."""
        if self.mock_mode is not None:
            return self.mock_mode
        return not self.has_live_eo_credentials

    @property
    def active_mode(self) -> Literal["MOCK", "LIVE"]:
        return "MOCK" if self.effective_mock_mode else "LIVE"

    @property
    def artifacts_dir(self) -> Path:
        return (self.mcp_workspace_root.resolve() / "artifacts").resolve()

    @property
    def checkpoint_db_path(self) -> Path:
        return (self.mcp_workspace_root.resolve() / "checkpoints.sqlite").resolve()

    def build_allowed_cors_origins(self) -> list[str]:
        origins = list(self.cors_origins)
        if _is_configured_secret(self.app_url):
            cleaned = self.app_url.strip().rstrip("/")  # type: ignore[union-attr]
            if cleaned.startswith(("http://", "https://")) and cleaned not in origins:
                origins.append(cleaned)
        return origins


# ---------------------------------------------------------------------------
# API Pydantic v2 Request & Response Contracts
# ---------------------------------------------------------------------------


class BudgetLimitsSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_steps: int
    max_token_cost_usd: float
    max_eecu_seconds: float
    daily_eecu_limit_sec: float
    used_eecu_sec: float
    remaining_eecu_sec: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    mode: Literal["MOCK", "LIVE"]
    mock_mode: bool
    configured_providers: dict[str, bool]
    budget_limits: BudgetLimitsSummary
    artifacts_root_ready: bool
    timestamp_utc: str


class CentroidPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    lon: float
    lat: float


class ValidatedPlotSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    plot_id: str
    geometry_type: Literal["Point", "Polygon"]
    declared_area_ha: float
    calculated_area_ha: float
    centroid: CentroidPoint
    target_utm_epsg: str
    equivalent_radius_m: float | None = None
    effective_geojson: dict[str, Any]
    plot_submission: dict[str, Any]


class ValidateGeometryResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    valid: bool
    plot_id: str
    geometry_type: Literal["Point", "Polygon"]
    declared_area_ha: float
    calculated_area_ha: float
    centroid: CentroidPoint
    target_utm_epsg: str
    equivalent_radius_m: float | None = None
    effective_geojson: dict[str, Any]
    plot_submission: dict[str, Any]
    features: list[ValidatedPlotSummary] = Field(default_factory=list)


class AnalyzeStreamRequest(BaseModel):
    """Accepts either a flat PlotSubmission payload or a wrapped submission + window options."""

    model_config = ConfigDict(extra="ignore")

    plot_submission: PlotSubmission | None = None
    plot_id: str | None = None
    geometry: dict[str, Any] | None = None
    declared_area_ha: float | None = Field(default=None, gt=0.0)
    max_area_ha: float = Field(default=500.0, gt=0.0)
    crs: Literal["EPSG:4326"] = "EPSG:4326"

    thread_id: str | None = None
    t1_window: TimeWindow | None = None
    t2_window: TimeWindow | None = None
    prefer_cdse_optical: bool = False
    include_ee_baseline: bool = True

    max_steps: int | None = Field(default=None, ge=1, le=100)
    max_token_cost_usd: float | None = Field(default=None, gt=0.0)
    max_eecu_seconds: float | None = Field(default=None, gt=0.0)

    mock_scenario: MockScenario | None = None

    @model_validator(mode="after")
    def _resolve_plot_submission(self) -> AnalyzeStreamRequest:
        if self.plot_submission is None:
            if self.geometry is None or self.declared_area_ha is None:
                raise ValueError(
                    "Provide either 'plot_submission' or flat PlotSubmission fields ('geometry' and 'declared_area_ha')."
                )
            payload: dict[str, Any] = {
                "geometry": self.geometry,
                "declared_area_ha": self.declared_area_ha,
                "max_area_ha": self.max_area_ha,
                "crs": self.crs,
            }
            if self.plot_id is not None:
                payload["plot_id"] = self.plot_id
            self.plot_submission = PlotSubmission.model_validate(payload)
        if self.thread_id is not None and not _THREAD_ID_RE.match(self.thread_id):
            raise ValueError("Invalid thread_id format; use alphanumeric, '.', '_', or '-' characters only.")
        return self


class ResumeAnalysisRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision: AnalystOverrideDecision
    reviewer_notes: str = Field(..., min_length=1, max_length=2000)
    analyst_id: str = Field(default="eudr-analyst", min_length=1, max_length=128)


class ResumeAnalysisResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    thread_id: str
    plot_id: str
    status: str
    compliance_verdict: str
    human_decision: dict[str, Any]
    final_audit_report: dict[str, Any] | None = None
    final_judge_report: dict[str, Any] | None = None
    artifact_urls: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Composite Image Helpers & Deterministic Mock Ingestion Bridge
# ---------------------------------------------------------------------------


def _stretch_panel_rgb(optical_7ch: np.ndarray) -> np.ndarray:
    b04 = optical_7ch[OPTICAL_BANDS.index("B04")].astype(np.float32)
    b03 = optical_7ch[OPTICAL_BANDS.index("B03")].astype(np.float32)
    b02 = optical_7ch[OPTICAL_BANDS.index("B02")].astype(np.float32)
    rgb = np.clip(np.stack([b04, b03, b02], axis=-1) / 3000.0, 0.0, 1.0)
    out = np.zeros_like(rgb, dtype=np.uint8)
    for ch_idx in range(3):
        ch = rgb[..., ch_idx]
        p2, p98 = np.percentile(ch, [2.0, 98.0])
        norm = np.clip((ch - p2) / (p98 - p2), 0.0, 1.0) if (p98 - p2) > 1e-4 else ch
        out[..., ch_idx] = np.rint(norm * 255.0).astype(np.uint8)
    return out


def _render_sar_false_color(sar_2ch: np.ndarray) -> np.ndarray:
    vv = np.nan_to_num(sar_2ch[0].astype(np.float32), nan=-18.0)
    vh = np.nan_to_num(sar_2ch[1].astype(np.float32), nan=-24.0)
    ratio = vv - vh
    r = np.clip((vv + 22.0) / 18.0, 0.0, 1.0)
    g = np.clip((vh + 28.0) / 18.0, 0.0, 1.0)
    b = np.clip((ratio + 2.0) / 12.0, 0.0, 1.0)
    return np.rint(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _write_composite_artifacts(
    bundle: AlignedChipBundle,
    artifacts_dir: Path,
) -> dict[str, str]:
    """Save pre/post Sentinel-2 RGB and Sentinel-1 SAR composites into artifacts_dir."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = artifacts_dir / bundle.plot_id
    plot_dir.mkdir(parents=True, exist_ok=True)

    urls: dict[str, str] = {}
    t1_rgb = _stretch_panel_rgb(bundle.t1_optical)
    t1_path = plot_dir / "t1_optical.png"
    Image.fromarray(t1_rgb, mode="RGB").save(t1_path, format="PNG")
    urls["t1_optical"] = f"/api/artifacts/{bundle.plot_id}/t1_optical.png"

    t2_rgb = _stretch_panel_rgb(bundle.t2_optical)
    t2_path = plot_dir / "t2_optical.png"
    Image.fromarray(t2_rgb, mode="RGB").save(t2_path, format="PNG")
    urls["t2_optical"] = f"/api/artifacts/{bundle.plot_id}/t2_optical.png"

    if bundle.t2_sar is not None:
        t2_sar_rgb = _render_sar_false_color(bundle.t2_sar)
        sar_path = plot_dir / "t2_sar.png"
        Image.fromarray(t2_sar_rgb, mode="RGB").save(sar_path, format="PNG")
        urls["t2_sar"] = f"/api/artifacts/{bundle.plot_id}/t2_sar.png"

    return urls


def _artifact_urls_from_state(
    state: dict[str, Any],
    artifacts_dir: Path,
) -> dict[str, str]:
    urls: dict[str, str] = {}
    plot = state.get("plot_submission")
    plot_id = plot.plot_id if isinstance(plot, PlotSubmission) else None
    if plot_id:
        plot_dir = artifacts_dir / plot_id
        for key, fname in (
            ("t1_optical", "t1_optical.png"),
            ("t2_optical", "t2_optical.png"),
            ("t2_sar", "t2_sar.png"),
            ("visual_audit_4panel", "visual_audit_4panel.png"),
        ):
            candidate = plot_dir / fname
            if candidate.is_file():
                urls[key] = f"/api/artifacts/{plot_id}/{fname}"

    audit_path_raw = state.get("visual_audit_artifact_path")
    if isinstance(audit_path_raw, str) and audit_path_raw:
        try:
            rel = Path(audit_path_raw).resolve().relative_to(artifacts_dir.resolve())
            urls["visual_audit_4panel"] = f"/api/artifacts/{rel.as_posix()}"
        except ValueError:
            pass
    return urls


class _MockBridgeIngestionPipeline(SpatialIngestionPipeline):
    """Offline ingestion pipeline for MOCK_MODE generating realistic chip & composite artifacts."""

    def __init__(
        self,
        *,
        artifacts_dir: Path,
        raster_cache: dict[str, EUDRBaselineRasterInputs],
        cloud_cover_pct: float = 4.0,
        deforested: bool = True,
        ocean_only: bool = False,
        plantation_fraction: float = 0.0,
    ) -> None:
        super().__init__()
        self._artifacts_dir = artifacts_dir
        self._raster_cache = raster_cache
        self._cloud_cover_pct = cloud_cover_pct
        self._deforested = deforested
        self._ocean_only = ocean_only
        self._plantation_fraction = plantation_fraction

    async def ingest_plot(
        self,
        plot: PlotSubmission,
        *,
        t1_window: TimeWindow,
        t2_window: TimeWindow,
        prefer_cdse_optical: bool = False,
        include_ee_baseline: bool = True,
    ) -> AlignedChipBundle:
        bundle, rasters = create_mock_synthetic_bundle_helper(
            plot,
            cloud_cover_pct=self._cloud_cover_pct,
            deforested=self._deforested,
            ocean_only=self._ocean_only,
            plantation_fraction=self._plantation_fraction,
        )
        self._raster_cache[plot.plot_id] = rasters
        _write_composite_artifacts(bundle, self._artifacts_dir)
        return bundle


def _infer_mock_scenario(plot: PlotSubmission, explicit: MockScenario | None) -> MockScenario:
    if explicit is not None:
        return explicit
    pid = plot.plot_id.lower()
    if "hitl" in pid or "unconfirmed" in pid or "review" in pid:
        return "hitl_unconfirmed_sar"
    if "sar" in pid or "cloudy" in pid:
        return "cloudy_sar_fallback"
    if "plant" in pid or "palm" in pid or "rubber" in pid:
        return "plantation_excluded"
    if "intact" in pid or "compliant" in pid:
        return "compliant_intact"
    if "disagree" in pid or "mismatch" in pid:
        return "vlm_disagree"
    return "deforested_hybrid"


def _scenario_parameters(
    scenario: MockScenario,
) -> tuple[float, bool, float, OperationalAlertSignals, bool]:
    """Return (cloud_pct, deforested, plantation_fraction, alert_signals, force_vlm_disagree)."""
    if scenario == "cloudy_sar_fallback":
        return (
            62.0,
            True,
            0.0,
            OperationalAlertSignals(
                radd_max_confidence_pct=98.8,
                radd_alert_pixels=20,
                ldacs_dist_pixels=8,
                ldacs_observation_count=2,
            ),
            False,
        )
    if scenario == "hitl_unconfirmed_sar":
        return (
            74.0,
            True,
            0.0,
            OperationalAlertSignals(
                radd_max_confidence_pct=86.5,
                radd_alert_pixels=3,
            ),
            False,
        )
    if scenario == "compliant_intact":
        return (
            3.0,
            False,
            0.0,
            OperationalAlertSignals(),
            False,
        )
    if scenario == "plantation_excluded":
        return (
            4.0,
            True,
            1.0,
            OperationalAlertSignals(),
            False,
        )
    if scenario == "vlm_disagree":
        return (
            5.0,
            True,
            0.0,
            OperationalAlertSignals(
                radd_max_confidence_pct=98.3,
                radd_alert_pixels=12,
                glad_s2_alert_pixels=10,
                glad_s2_observation_count=2,
                spatial_overlap_override=True,
            ),
            True,
        )
    # Default: deforested_hybrid
    return (
        4.5,
        True,
        0.0,
        OperationalAlertSignals(
            radd_max_confidence_pct=98.6,
            radd_alert_pixels=16,
            glad_s2_alert_pixels=12,
            glad_s2_observation_count=2,
            spatial_overlap_override=True,
        ),
        False,
    )


# ---------------------------------------------------------------------------
# Runtime Manager & Safe Path Resolution
# ---------------------------------------------------------------------------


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
        checkpoint_version="api-tier2-v1",
        use_bf16=False,
    )


class MonitoringBridgeRuntime:
    """Thread-safe lifecycle container holding SQLite checkpointer, Tier 2 models, and budget tracker."""

    def __init__(self, settings: MonitoringSettings) -> None:
        self.settings = settings
        self.settings.mcp_workspace_root.mkdir(parents=True, exist_ok=True)
        self.settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.budget_tracker = EECUBudgetTracker(daily_limit_eecu_sec=settings.daily_eecu_limit_sec)
        self.checkpointer = create_sqlite_checkpointer(settings.checkpoint_db_path)
        self._tier2_lock = threading.Lock()
        self._tier2_service: Tier2InferenceService | None = None
        self._thread_meta: dict[str, dict[str, Any]] = {}
        self._meta_lock = threading.Lock()

    def get_tier2_service(self) -> Tier2InferenceService:
        with self._tier2_lock:
            if self._tier2_service is None:
                self._tier2_service = _build_lightweight_tier2_service()
            return self._tier2_service

    def register_thread(self, thread_id: str, meta: dict[str, Any]) -> None:
        with self._meta_lock:
            self._thread_meta[thread_id] = dict(meta)

    def get_thread_meta(self, thread_id: str) -> dict[str, Any]:
        with self._meta_lock:
            return dict(self._thread_meta.get(thread_id, {}))

    def build_deps(self, *, scenario: MockScenario = "deforested_hybrid") -> MonitoringToolDeps:
        artifacts_dir = self.settings.artifacts_dir
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        raster_cache: dict[str, EUDRBaselineRasterInputs] = {}
        gee_project_id = (
            self.settings.gee_project_id
            if _is_configured_secret(self.settings.gee_project_id)
            else None
        )
        tier1 = Tier1VerificationEngine(
            baseline_evaluator=EUDRBaselineEvaluator(
                budget_tracker=self.budget_tracker,
                gee_project_id=gee_project_id,
            )
        )
        tier2 = self.get_tier2_service()

        if self.settings.effective_mock_mode:
            cloud_pct, deforested, plant_frac, signals, force_vlm_disagree = _scenario_parameters(scenario)
            pipeline: SpatialIngestionPipeline = _MockBridgeIngestionPipeline(
                artifacts_dir=artifacts_dir,
                raster_cache=raster_cache,
                cloud_cover_pct=cloud_pct,
                deforested=deforested,
                plantation_fraction=plant_frac,
            )
            return MonitoringToolDeps(
                mcp_workspace_root=artifacts_dir,
                ingestion_pipeline=pipeline,
                tier1_engine=tier1,
                tier2_service=tier2,
                budget_tracker=self.budget_tracker,
                baseline_rasters_provider=lambda p, _b: raster_cache.get(p.plot_id),
                alert_signals_provider=lambda _p, _b: signals,
                vlm_model=build_offline_visual_audit_model(force_disagreement=force_vlm_disagree),
            )

        # LIVE mode wiring with configured STAC / CDSE / Earth Engine providers
        pc_client = PlanetaryComputerClient()
        cdse_client = CDSEStacClient()
        ee_fetcher = EarthEngineBaselineFetcher(
            budget_tracker=self.budget_tracker,
            gee_project_id=gee_project_id,
        )
        live_pipeline = SpatialIngestionPipeline(
            pc_client=pc_client,
            cdse_client=cdse_client,
            ee_fetcher=ee_fetcher,
        )
        return MonitoringToolDeps(
            mcp_workspace_root=artifacts_dir,
            ingestion_pipeline=live_pipeline,
            tier1_engine=tier1,
            tier2_service=tier2,
            budget_tracker=self.budget_tracker,
            vlm_model=build_offline_visual_audit_model(),
        )


def resolve_safe_artifact_file(artifacts_dir: Path, raw_filename: str) -> Path:
    """Resolve an artifact path strictly inside MCP_WORKSPACE_ROOT/artifacts."""
    if not raw_filename or "\x00" in raw_filename or "\\" in raw_filename:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden artifact path.",
        )

    cleaned = raw_filename.lstrip("/")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(part in (".", "..") for part in parts):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Path traversal is not permitted.",
        )

    base_dir = artifacts_dir.resolve()
    candidate = (base_dir / Path(*parts)).resolve()
    base_prefix = str(base_dir) + os.sep
    if not str(candidate).startswith(base_prefix) or not candidate.is_relative_to(base_dir):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Artifact path escapes sandboxed artifacts directory.",
        )

    if candidate.suffix.lower() not in _ALLOWED_ARTIFACT_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unsupported artifact file type.",
        )

    if not candidate.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact {cleaned!r} not found.",
        )
    return candidate


def _serialize_partial_state(
    state_dict: dict[str, Any],
    *,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Convert LangGraph MonitoringState fields into a compact JSON-safe SSE payload."""
    out: dict[str, Any] = {}
    if isinstance(state_dict.get("plot_submission"), PlotSubmission):
        plot = state_dict["plot_submission"]
        out["plot_id"] = plot.plot_id
        out["geometry_type"] = plot.geometry_type
        out["geodesic_area_ha"] = round(plot.geodesic_area_ha, 4)
        out["centroid"] = {"lon": plot.centroid_lon, "lat": plot.centroid_lat}
        out["target_utm_epsg"] = plot.target_utm_epsg

    for scalar_key in (
        "cloud_cover_pct",
        "sensor_route",
        "step_count",
        "status",
        "eecu_seconds_used",
        "token_cost_usd",
        "hitl_reason",
        "error_message",
    ):
        if scalar_key in state_dict and state_dict[scalar_key] is not None:
            out[scalar_key] = state_dict[scalar_key]

    if state_dict.get("sar_quality") is not None:
        sq = state_dict["sar_quality"]
        out["sar_quality"] = sq.model_dump(mode="json") if hasattr(sq, "model_dump") else sq

    perc = state_dict.get("perception_outputs")
    if isinstance(perc, PerceptionOutputs):
        out["perception_summary"] = {
            "sensor_route": perc.sensor_route,
            "baseline_eligible": perc.tier1_report.baseline_eligibility.baseline_eligible,
            "natural_forest_ha": perc.tier1_report.baseline_eligibility.natural_forest_ha,
            "plantation_ha": perc.tier1_report.baseline_eligibility.plantation_ha,
            "change_mask_ha": perc.change_mask_ha,
            "change_mask_pixels": perc.change_mask_pixels,
            "consensus_tier": perc.tier1_report.alert_consensus.consensus_tier.value,
            "compliance_status": perc.tier1_report.final_compliance_status,
            "driver_class": perc.tier2_output.driver_class,
            "driver_probabilities": perc.tier2_output.driver_probabilities,
            "plantation_boundary_ambiguous": perc.plantation_boundary_ambiguous,
        }

    vlm = state_dict.get("visual_audit_verdict")
    if isinstance(vlm, VisualAuditResult):
        out["visual_audit_verdict"] = vlm.model_dump(mode="json")

    claims = state_dict.get("atomic_claims")
    if isinstance(claims, list) and claims:
        out["atomic_claims"] = [
            c.model_dump(mode="json") if hasattr(c, "model_dump") else c for c in claims
        ]

    judge = state_dict.get("final_judge_report")
    if isinstance(judge, FinalVerificationJudgeReport):
        out["final_judge_report"] = judge.model_dump(mode="json")

    report = state_dict.get("final_audit_report")
    if isinstance(report, EUDRAuditReport):
        out["final_audit_report"] = report.model_dump(mode="json")

    if state_dict.get("human_decision") is not None:
        out["human_decision"] = state_dict["human_decision"]

    urls = _artifact_urls_from_state(state_dict, artifacts_dir)
    if urls:
        out["artifact_urls"] = urls

    return out


# ---------------------------------------------------------------------------
# FastAPI App Factory & Endpoint Definitions
# ---------------------------------------------------------------------------


def create_app(settings: MonitoringSettings | None = None) -> FastAPI:
    cfg = settings or MonitoringSettings()
    runtime = MonitoringBridgeRuntime(cfg)

    app = FastAPI(
        title="Agentic Forest & Deforestation Monitoring API",
        version="1.0.0",
        description="FastAPI SSE bridge over the Phase 3 LangGraph + PydanticAI EUDR compliance graph.",
    )
    app.state.settings = cfg
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.build_allowed_cors_origins(),
        allow_origin_regex=r"^https://[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.run\.app$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Requested-With"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "valid": False,
                "detail": "Request validation failed.",
                "errors": [str(err.get("msg", err)) for err in exc.errors()],
            },
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        tracker = runtime.budget_tracker
        return HealthResponse(
            mode=cfg.active_mode,
            mock_mode=cfg.effective_mock_mode,
            configured_providers=cfg.configured_providers,
            budget_limits=BudgetLimitsSummary(
                max_steps=cfg.max_steps,
                max_token_cost_usd=cfg.max_token_cost_usd,
                max_eecu_seconds=cfg.max_eecu_seconds,
                daily_eecu_limit_sec=tracker.daily_limit_eecu_sec,
                used_eecu_sec=round(tracker.used_eecu_sec, 4),
                remaining_eecu_sec=round(tracker.remaining_eecu_sec, 4),
            ),
            artifacts_root_ready=cfg.artifacts_dir.exists(),
            timestamp_utc=datetime.now(UTC).isoformat(),
        )

    def _validate_single_geojson_feature(
        feature_obj: dict[str, Any],
        *,
        idx: int = 0,
    ) -> ValidatedPlotSummary:
        if "geometry" in feature_obj and isinstance(feature_obj.get("geometry"), dict):
            geom = feature_obj["geometry"]
            props = feature_obj.get("properties") if isinstance(feature_obj.get("properties"), dict) else {}
        elif "type" in feature_obj and "coordinates" in feature_obj:
            geom = {"type": feature_obj["type"], "coordinates": feature_obj["coordinates"]}
            props = feature_obj.get("properties") if isinstance(feature_obj.get("properties"), dict) else {}
        else:
            raise ValueError(f"Feature {idx}: malformed GeoJSON object; expected 'geometry' or 'coordinates'.")

        if bool(props.get("ocean_only", False)):
            raise ValueError(f"Feature {idx}: ocean_only marine coordinate rejected under terrestrial EUDR rules.")

        plot_id = str(
            feature_obj.get("id")
            or feature_obj.get("plot_id")
            or props.get("plot_id")
            or props.get("id")
            or f"plot-{uuid4().hex[:8]}"
        )
        max_area_ha = float(props.get("max_area_ha", feature_obj.get("max_area_ha", 500.0)))

        raw_declared = (
            feature_obj.get("declared_area_ha")
            if feature_obj.get("declared_area_ha") is not None
            else props.get("declared_area_ha", props.get("area_ha"))
        )

        if raw_declared is None:
            if geom.get("type") == "Polygon":
                coords = geom.get("coordinates")
                if not isinstance(coords, list) or not coords or not isinstance(coords[0], list):
                    raise ValueError(f"Feature {idx}: malformed Polygon coordinates.")
                shell = [(float(c[0]), float(c[1])) for c in coords[0]]
                holes = [[(float(c[0]), float(c[1])) for c in r] for r in coords[1:]]
                poly = Polygon(shell=shell, holes=holes if holes else None)
                area_m2, _ = _WGS84_GEOD.geometry_area_perimeter(poly)
                declared_area_ha = abs(area_m2) / 10_000.0
            else:
                raise ValueError(
                    f"Feature {idx}: 'declared_area_ha' is required for Point geometries to enforce the 4.0 ha EUDR ceiling."
                )
        else:
            declared_area_ha = float(raw_declared)

        plot = PlotSubmission.model_validate(
            {
                "plot_id": plot_id,
                "geometry": geom,
                "declared_area_ha": declared_area_ha,
                "max_area_ha": max_area_ha,
            }
        )

        if _is_pelagic_ocean_coordinate(plot.centroid_lon, plot.centroid_lat):
            raise ValueError(
                f"Ocean/marine coordinate rejection: centroid ({plot.centroid_lon:.4f}, {plot.centroid_lat:.4f}) "
                "falls over open ocean outside terrestrial forest domains."
            )

        return ValidatedPlotSummary(
            plot_id=plot.plot_id,
            geometry_type=plot.geometry_type,
            declared_area_ha=round(plot.declared_area_ha, 4),
            calculated_area_ha=round(plot.geodesic_area_ha, 4),
            centroid=CentroidPoint(lon=round(plot.centroid_lon, 6), lat=round(plot.centroid_lat, 6)),
            target_utm_epsg=plot.target_utm_epsg,
            equivalent_radius_m=(
                round(plot.equivalent_radius_m, 3) if plot.equivalent_radius_m is not None else None
            ),
            effective_geojson=plot.to_effective_geojson(),
            plot_submission=plot.model_dump(mode="json"),
        )

    @app.post("/api/validate-geometry", response_model=ValidateGeometryResponse)
    async def validate_geometry(payload: dict[str, Any]) -> ValidateGeometryResponse | JSONResponse:
        errors: list[str] = []
        validated_features: list[ValidatedPlotSummary] = []

        try:
            geojson_type = payload.get("type")
            if geojson_type == "FeatureCollection":
                raw_features = payload.get("features")
                if not isinstance(raw_features, list) or len(raw_features) == 0:
                    raise ValueError("GeoJSON FeatureCollection must contain at least one Feature.")
                for idx, feat in enumerate(raw_features):
                    if not isinstance(feat, dict):
                        raise TypeError(f"Feature {idx} must be a JSON object.")
                    validated_features.append(_validate_single_geojson_feature(feat, idx=idx))
            else:
                validated_features.append(_validate_single_geojson_feature(payload, idx=0))
        except (ValidationError, ValueError, TypeError) as exc:
            errors.append(str(exc))
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "valid": False,
                    "detail": errors[0],
                    "errors": errors,
                },
            )

        primary = validated_features[0]
        return ValidateGeometryResponse(
            valid=True,
            plot_id=primary.plot_id,
            geometry_type=primary.geometry_type,
            declared_area_ha=primary.declared_area_ha,
            calculated_area_ha=primary.calculated_area_ha,
            centroid=primary.centroid,
            target_utm_epsg=primary.target_utm_epsg,
            equivalent_radius_m=primary.equivalent_radius_m,
            effective_geojson=primary.effective_geojson,
            plot_submission=primary.plot_submission,
            features=validated_features,
        )

    @app.post("/api/analyze/stream")
    async def analyze_stream(req: AnalyzeStreamRequest) -> StreamingResponse:
        assert req.plot_submission is not None
        plot = req.plot_submission
        thread_id = req.thread_id or f"eudr-{plot.plot_id}-{uuid4().hex[:8]}"
        scenario = _infer_mock_scenario(plot, req.mock_scenario)

        t1_win = req.t1_window or TimeWindow(
            start=datetime(2020, 6, 1, tzinfo=UTC),
            end=datetime(2020, 9, 30, tzinfo=UTC),
        )
        t2_win = req.t2_window or TimeWindow(
            start=datetime(2026, 6, 1, tzinfo=UTC),
            end=datetime(2026, 9, 30, tzinfo=UTC),
        )

        deps = runtime.build_deps(scenario=scenario)
        graph = build_monitoring_graph(deps, checkpointer=runtime.checkpointer)
        runtime.register_thread(
            thread_id,
            {"plot_id": plot.plot_id, "scenario": scenario, "mock_mode": cfg.effective_mock_mode},
        )

        initial_state: dict[str, Any] = {
            "raw_submission": plot,
            "t1_window": t1_win,
            "t2_window": t2_win,
            "prefer_cdse_optical": req.prefer_cdse_optical,
            "include_ee_baseline": req.include_ee_baseline,
            "max_steps": req.max_steps or cfg.max_steps,
            "max_token_cost_usd": req.max_token_cost_usd or cfg.max_token_cost_usd,
            "max_eecu_seconds": req.max_eecu_seconds or cfg.max_eecu_seconds,
            "step_count": 0,
            "status": "RUNNING",
        }
        config = {"configurable": {"thread_id": thread_id}}

        async def _event_generator() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            event_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
            accumulated_state: dict[str, Any] = dict(initial_state)

            def _worker() -> None:
                try:
                    for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
                        if not isinstance(chunk, dict):
                            continue
                        for node_name, node_payload in chunk.items():
                            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            if node_name == "__interrupt__":
                                interrupt_list = (
                                    [getattr(item, "value", item) for item in node_payload]
                                    if isinstance(node_payload, (list, tuple))
                                    else [getattr(node_payload, "value", node_payload)]
                                )
                                event_q.put(
                                    {
                                        "event_type": "interrupt",
                                        "thread_id": thread_id,
                                        "node_name": "hitl_abstention_node",
                                        "status": "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW",
                                        "sensor_route": accumulated_state.get("sensor_route"),
                                        "cloud_cover_pct": accumulated_state.get("cloud_cover_pct"),
                                        "step_count": int(accumulated_state.get("step_count", 0)),
                                        "elapsed_ms": elapsed_ms,
                                        "partial_state": {
                                            **_serialize_partial_state(
                                                accumulated_state,
                                                artifacts_dir=cfg.artifacts_dir,
                                            ),
                                            "interrupt_payload": interrupt_list,
                                        },
                                    }
                                )
                                continue

                            if isinstance(node_payload, dict):
                                accumulated_state.update(node_payload)

                            event_q.put(
                                {
                                    "event_type": "node_update",
                                    "thread_id": thread_id,
                                    "node_name": node_name,
                                    "status": str(accumulated_state.get("status", "RUNNING")),
                                    "sensor_route": accumulated_state.get("sensor_route"),
                                    "cloud_cover_pct": accumulated_state.get("cloud_cover_pct"),
                                    "step_count": int(accumulated_state.get("step_count", 0)),
                                    "elapsed_ms": elapsed_ms,
                                    "partial_state": _serialize_partial_state(
                                        accumulated_state,
                                        artifacts_dir=cfg.artifacts_dir,
                                    ),
                                }
                            )

                    snapshot = graph.get_state(config)
                    final_values = dict(snapshot.values) if snapshot and snapshot.values else accumulated_state
                    is_interrupted = bool(snapshot and snapshot.next)
                    event_q.put(
                        {
                            "event_type": "interrupt" if is_interrupted else "complete",
                            "thread_id": thread_id,
                            "node_name": "__end__",
                            "status": str(final_values.get("status", "VERIFIED")),
                            "sensor_route": final_values.get("sensor_route"),
                            "cloud_cover_pct": final_values.get("cloud_cover_pct"),
                            "step_count": int(final_values.get("step_count", 0)),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "partial_state": _serialize_partial_state(
                                final_values,
                                artifacts_dir=cfg.artifacts_dir,
                            ),
                        }
                    )
                except (ValidationError, ValueError, TypeError, RuntimeError, OSError) as exc:  # pragma: no cover - defensive runtime safeguard
                    event_q.put(
                        {
                            "event_type": "error",
                            "thread_id": thread_id,
                            "node_name": "__error__",
                            "status": "FAILED_VALIDATION",
                            "sensor_route": accumulated_state.get("sensor_route"),
                            "cloud_cover_pct": accumulated_state.get("cloud_cover_pct"),
                            "step_count": int(accumulated_state.get("step_count", 0)),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "partial_state": {"error_message": str(exc)},
                        }
                    )
                finally:
                    event_q.put(None)

            worker_thread = threading.Thread(target=_worker, daemon=True)
            worker_thread.start()

            while True:
                item = await asyncio.to_thread(event_q.get)
                if item is None:
                    break
                yield f"data: {json.dumps(item, default=str)}\n\n"

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/analyze/{thread_id}/resume", response_model=ResumeAnalysisResponse)
    async def resume_analysis(
        thread_id: str,
        req: ResumeAnalysisRequest,
    ) -> ResumeAnalysisResponse:
        if not _THREAD_ID_RE.match(thread_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid thread_id format.",
            )

        meta = runtime.get_thread_meta(thread_id)
        scenario: MockScenario = meta.get("scenario", "hitl_unconfirmed_sar")
        deps = runtime.build_deps(scenario=scenario)
        graph = build_monitoring_graph(deps, checkpointer=runtime.checkpointer)
        config = {"configurable": {"thread_id": thread_id}}

        snapshot = graph.get_state(config)
        if snapshot is None or not snapshot.values:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Checkpoint thread {thread_id!r} not found.",
            )
        if not snapshot.next:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Thread {thread_id!r} is not paused awaiting human review.",
            )

        resume_payload = {
            "action": req.decision,
            "decision": req.decision,
            "approved": req.decision in ("APPROVE_COMPLIANT", "CONFIRM_DEFORESTATION"),
            "override_verdict": (
                "COMPLIANT_NO_DEFORESTATION"
                if req.decision == "APPROVE_COMPLIANT"
                else "NON_COMPLIANT_DEFORESTATION"
                if req.decision == "CONFIRM_DEFORESTATION"
                else "REJECTED_INVALID_PLOT"
            ),
            "reviewer_notes": req.reviewer_notes,
            "analyst": req.analyst_id,
            "reviewed_at_utc": datetime.now(UTC).isoformat(),
        }

        resumed = await asyncio.to_thread(graph.invoke, Command(resume=resume_payload), config)
        report = resumed.get("final_audit_report")
        judge = resumed.get("final_judge_report")
        plot = resumed.get("plot_submission")
        plot_id = (
            plot.plot_id
            if isinstance(plot, PlotSubmission)
            else meta.get("plot_id", "unknown-plot")
        )
        verdict = (
            report.compliance_verdict
            if isinstance(report, EUDRAuditReport)
            else str(resume_payload["override_verdict"])
        )

        return ResumeAnalysisResponse(
            thread_id=thread_id,
            plot_id=plot_id,
            status=str(resumed.get("status", "INSUFFICIENT_EVIDENCE_HUMAN_REVIEW")),
            compliance_verdict=verdict,
            human_decision=dict(resumed.get("human_decision") or resume_payload),
            final_audit_report=report.model_dump(mode="json") if isinstance(report, EUDRAuditReport) else None,
            final_judge_report=(
                judge.model_dump(mode="json")
                if isinstance(judge, FinalVerificationJudgeReport)
                else None
            ),
            artifact_urls=_artifact_urls_from_state(resumed, cfg.artifacts_dir),
        )

    @app.get("/api/artifacts/{filename:path}")
    async def get_artifact(filename: str) -> FileResponse:
        safe_path = resolve_safe_artifact_file(cfg.artifacts_dir, filename)
        return FileResponse(
            path=safe_path,
            headers={"X-Content-Type-Options": "nosniff"},
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
