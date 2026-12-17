"""Tier 1 Verification and Compliance Copilot perception engine.

Implements:
  1. EUDR Baseline Forest Eligibility Evaluation (Dec 31, 2020 cutoff) using 2020 Global
     Forest Typology, Hansen GFC (treecover2000/lossyear), and ETH 10 m Canopy Height.
  2. Multi-Sensor Operational Alert Consensus Engine across RADD (C-band SAR), GLAD-S2
     (optical), and OPERA DIST-ALERT/LDACS observations.
  3. AlphaEarth Foundations 64-D unit-sphere (S^63) embedding probing via zero-GPU
     scikit-learn classifiers (1-NN, 3-NN, L2-regularized LogisticRegression) with
     sub-monthly (<90 day) alert override protection.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Literal

import numpy as np
import rasterio.features
from affine import Affine
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from ingestion import (
    EE_FOREST_TYPOLOGY_ASSET,
    EE_HANSEN_GFC_ASSET,
    EECUBudgetTracker,
    initialize_earth_engine,
)
from schemas import (
    SAR_BANDS,
    AlignedChipBundle,
    BaselineAndAlertSummary,
    PlotSubmission,
)

# Canonical Earth Engine asset identifiers for Tier 1 perception
EE_CANOPY_HEIGHT_ASSET = "users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1"
EE_ALPHAEARTH_ANNUAL_ASSET = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
ALPHAEARTH_BANDS: tuple[str, ...] = tuple(f"A{i:02d}" for i in range(64))

# EUDR biophysical forest thresholds (FAO / EU 2023/1115)
EUDR_MIN_CANOPY_HEIGHT_M: float = 5.0
EUDR_MIN_CANOPY_COVER_PCT: float = 10.0
EUDR_MIN_CONTIGUOUS_AREA_HA: float = 0.5
EUDR_CUTOFF_LOSSYEAR_MAX: int = 20  # Hansen lossyear 1..20 => 2001..2020 (pre-2021)

# 2020 Global Forest Typology classes
NATURAL_FOREST_CLASSES: frozenset[int] = frozenset({1, 2})  # Primary, Naturally regenerating
PLANTATION_AND_CROP_CLASSES: frozenset[int] = frozenset({3, 4, 5})  # Planted, Plantation, Tree crops
AGRICULTURAL_TREE_CROP_CLASSES: frozenset[int] = frozenset({4, 5})  # Oil palm, rubber, tree crops

# RADD & OPERA/LDACS operational alert thresholds
RADD_CONFIRMED_PCT: float = 97.5
RADD_UNCONFIRMED_MIN_PCT: float = 85.0
RECENT_CLEARING_WINDOW_DAYS: int = 90


class LandCoverTransitionClass(StrEnum):
    """Target classes for annual AlphaEarth embedding probes and RF baseline."""

    INTACT_NATURAL_FOREST = "INTACT_NATURAL_FOREST"
    DEFORESTATION_CONVERSION = "DEFORESTATION_CONVERSION"
    PLANTATION_OR_CROPLAND = "PLANTATION_OR_CROPLAND"


class ConsensusTier(StrEnum):
    """Multi-sensor operational deforestation alert consensus confidence tiers."""

    HIGH_CONFIDENCE = "HIGH_CONFIDENCE"
    MEDIUM_CONFIDENCE = "MEDIUM_CONFIDENCE"
    LOW_CONFIDENCE_UNCONFIRMED = "LOW_CONFIDENCE_UNCONFIRMED"
    NO_ALERT_DETECTED = "NO_ALERT_DETECTED"


class EUDRBaselineRasterInputs(BaseModel):
    """Optional co-registered 10 m raster layers aligned to the AlignedChipBundle grid."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    forest_typology: np.ndarray  # uint8/int classes 1..6
    treecover2000: np.ndarray  # 0..100 %
    lossyear: np.ndarray  # 0 (no loss) or 1..24+ (2001..2024+)
    canopy_height_m: np.ndarray  # canopy top height in meters

    @model_validator(mode="after")
    def _validate_shapes(self) -> EUDRBaselineRasterInputs:
        shapes = {
            self.forest_typology.shape,
            self.treecover2000.shape,
            self.lossyear.shape,
            self.canopy_height_m.shape,
        }
        if len(shapes) != 1 or self.forest_typology.ndim != 2:
            raise ValueError(
                "All EUDRBaselineRasterInputs arrays must be 2-D with identical (H, W) shape."
            )
        return self


class EUDRBaselineEligibility(BaseModel):
    """EUDR Dec 31, 2020 baseline forest eligibility decision and area accounting."""

    model_config = ConfigDict(frozen=True)

    baseline_eligible: bool
    natural_forest_ha: float = Field(..., ge=0.0)
    plantation_ha: float = Field(..., ge=0.0)
    pre_2021_loss_ha: float = Field(..., ge=0.0)
    max_contiguous_patch_ha: float = Field(..., ge=0.0)
    mean_canopy_height_m: float = Field(..., ge=0.0)
    mean_treecover2000_pct: float = Field(..., ge=0.0, le=100.0)
    excluded_tree_crop_flag: bool = False
    ineligibility_reasons: list[str] = Field(default_factory=list)


class OperationalAlertSignals(BaseModel):
    """Post-2020 multi-sensor disturbance alert signals intersecting the plot."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    radd_max_confidence_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    radd_alert_pixels: int = Field(default=0, ge=0)
    glad_s2_alert_pixels: int = Field(default=0, ge=0)
    glad_s2_observation_count: int = Field(default=0, ge=0)
    ldacs_dist_pixels: int = Field(default=0, ge=0)
    ldacs_observation_count: int = Field(default=0, ge=0)
    days_since_latest_alert: int | None = Field(default=None, ge=0)

    # Optional spatial 2-D alert masks (aligned to chip grid) for pixel-level overlap checks
    radd_mask: np.ndarray | None = None
    optical_alert_mask: np.ndarray | None = None
    spatial_overlap_override: bool | None = None


class AlertConsensusResult(BaseModel):
    """Multi-sensor operational alert consensus output."""

    model_config = ConfigDict(frozen=True)

    consensus_tier: ConsensusTier
    requires_hitl_review: bool
    abstain: bool
    independent_radar_optical_overlap: bool
    sar_corroborated: bool
    clear_sky_corroborated: bool
    recent_submonthly_alert_detected: bool
    days_since_latest_alert: int | None = None
    sar_backscatter_change_db: float | None = None
    rationale: str


class AlphaEarthProbeResult(BaseModel):
    """Result of zero-GPU scikit-learn probing on AlphaEarth 64-D S^63 embeddings."""

    model_config = ConfigDict(frozen=True)

    reference_year: int
    target_year: int
    knn1_cosine_prediction: LandCoverTransitionClass
    knn3_cosine_prediction: LandCoverTransitionClass
    knn1_euclidean_prediction: LandCoverTransitionClass
    linear_probe_prediction: LandCoverTransitionClass
    linear_probe_probabilities: dict[str, float]
    cosine_similarity: float = Field(..., ge=-1.0, le=1.0)
    angular_distance_rad: float = Field(..., ge=0.0)
    chord_distance_l2: float = Field(..., ge=0.0)
    annual_cadence_warning: bool = True
    alphaearth_overridden_by_submonthly_alert: bool = False
    cadence_warning_message: str


class Tier1PerceptionReport(BaseModel):
    """Unified Tier 1 Verification & Compliance Copilot output contract."""

    model_config = ConfigDict(frozen=True)

    plot_id: str
    baseline_eligibility: EUDRBaselineEligibility
    alert_consensus: AlertConsensusResult
    alphaearth_probe: AlphaEarthProbeResult
    final_compliance_status: Literal[
        "COMPLIANT_INTACT",
        "NON_COMPLIANT_DEFORESTATION",
        "AGRICULTURAL_PLANTATION_EXCLUDED",
        "INELIGIBLE_NON_FOREST_OR_PLANTATION",
        "ABSTAIN_HITL_REVIEW",
    ]
    inference_latency_ms: float = Field(..., ge=0.0)
    eecu_seconds_consumed: float = Field(default=0.0, ge=0.0)


def compute_plot_footprint_mask(
    plot: PlotSubmission,
    *,
    chip_height: int,
    chip_width: int,
    affine_transform: Affine,
) -> np.ndarray:
    """Rasterize the plot's effective UTM geometry onto the exact (H, W) boolean mask."""
    poly_utm = plot.get_effective_polygon_utm()
    mask = rasterio.features.rasterize(
        [(poly_utm, 1)],
        out_shape=(chip_height, chip_width),
        transform=affine_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    )
    return mask.astype(bool)


class EUDRBaselineEvaluator:
    """Evaluates EUDR Dec 31, 2020 biophysical forest eligibility and plantation exclusions."""

    def __init__(
        self,
        *,
        budget_tracker: EECUBudgetTracker | None = None,
        ee_module: Any | None = None,
        gee_project_id: str | None = None,
        canopy_height_asset: str = EE_CANOPY_HEIGHT_ASSET,
        forest_typology_asset: str = EE_FOREST_TYPOLOGY_ASSET,
        hansen_gfc_asset: str = EE_HANSEN_GFC_ASSET,
        min_height_m: float = EUDR_MIN_CANOPY_HEIGHT_M,
        min_cover_pct: float = EUDR_MIN_CANOPY_COVER_PCT,
        min_contiguous_ha: float = EUDR_MIN_CONTIGUOUS_AREA_HA,
    ) -> None:
        self.budget_tracker = budget_tracker or EECUBudgetTracker()
        self._ee = ee_module
        self.gee_project_id = gee_project_id
        self.canopy_height_asset = canopy_height_asset
        self.forest_typology_asset = forest_typology_asset
        self.hansen_gfc_asset = hansen_gfc_asset
        self.min_height_m = min_height_m
        self.min_cover_pct = min_cover_pct
        self.min_contiguous_ha = min_contiguous_ha

    def _get_ee(self) -> Any:
        if self._ee is None:
            self._ee = initialize_earth_engine(self.gee_project_id)
        return self._ee

    def fetch_canopy_height_mean_m(self, plot: PlotSubmission) -> float:
        """Query ETH 10 m Global Canopy Height (2020) over the plot via Earth Engine."""
        ee = self._get_ee()
        self.budget_tracker.reserve(1.5)
        ee_geom = ee.Geometry.Polygon(plot.to_effective_geojson()["coordinates"])
        ch_img = ee.Image(self.canopy_height_asset).select("canopy_height")
        stats = (
            ch_img.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=ee_geom,
                scale=10,
                maxPixels=1_000_000,
            ).getInfo()
            or {}
        )
        return max(0.0, float(stats.get("canopy_height") or 0.0))

    def evaluate_from_rasters(
        self,
        plot: PlotSubmission,
        bundle: AlignedChipBundle,
        rasters: EUDRBaselineRasterInputs,
    ) -> EUDRBaselineEligibility:
        """Evaluate exact pixel-level EUDR criteria including 0.5 ha contiguous patch labeling."""
        footprint = compute_plot_footprint_mask(
            plot,
            chip_height=bundle.chip_height,
            chip_width=bundle.chip_width,
            affine_transform=bundle.affine,
        )
        if rasters.forest_typology.shape != footprint.shape:
            raise ValueError(
                f"Raster shape {rasters.forest_typology.shape} does not match chip shape {footprint.shape}."
            )

        pixel_area_ha = (bundle.resolution_m * bundle.resolution_m) / 10_000.0
        typ = np.rint(rasters.forest_typology).astype(np.int32)
        tc2000 = rasters.treecover2000.astype(np.float32)
        lossyr = np.rint(rasters.lossyear).astype(np.int32)
        height = rasters.canopy_height_m.astype(np.float32)

        in_plot = footprint
        pre_2021_loss_mask = in_plot & (lossyr >= 1) & (lossyr <= EUDR_CUTOFF_LOSSYEAR_MAX)
        plantation_mask = in_plot & np.isin(typ, list(PLANTATION_AND_CROP_CLASSES))
        tree_crop_mask = in_plot & np.isin(typ, list(AGRICULTURAL_TREE_CROP_CLASSES))
        natural_typ_mask = in_plot & np.isin(typ, list(NATURAL_FOREST_CLASSES))

        biophysical_forest_mask = (
            natural_typ_mask
            & (height >= self.min_height_m)
            & (tc2000 >= self.min_cover_pct)
            & (~pre_2021_loss_mask)
        )

        # Connected-component analysis (8-connectivity) to verify >= 0.5 ha contiguous forest
        labeled, num_features = ndimage.label(biophysical_forest_mask, structure=np.ones((3, 3), dtype=int))
        if num_features > 0:
            component_counts = np.bincount(labeled.ravel())[1:]  # exclude background 0
            max_contiguous_ha = float(component_counts.max()) * pixel_area_ha
            contiguous_eligible_pixels = int(
                component_counts[component_counts * pixel_area_ha >= self.min_contiguous_ha].sum()
            )
        else:
            max_contiguous_ha = 0.0
            contiguous_eligible_pixels = 0

        natural_forest_ha = round(float(np.count_nonzero(biophysical_forest_mask)) * pixel_area_ha, 4)
        plantation_ha = round(float(np.count_nonzero(plantation_mask)) * pixel_area_ha, 4)
        pre_2021_loss_ha = round(float(np.count_nonzero(pre_2021_loss_mask)) * pixel_area_ha, 4)
        max_contiguous_patch_ha = round(max_contiguous_ha, 4)

        total_plot_px = max(1, int(np.count_nonzero(in_plot)))
        mean_height_m = round(float(height[in_plot].mean()) if np.any(in_plot) else 0.0, 3)
        mean_tc_pct = round(float(np.clip(tc2000[in_plot].mean(), 0.0, 100.0)) if np.any(in_plot) else 0.0, 3)

        excluded_tree_crop = bool(np.any(tree_crop_mask))
        reasons: list[str] = []
        if (natural_forest_ha <= 0.0 or contiguous_eligible_pixels == 0) and (
            max_contiguous_patch_ha < self.min_contiguous_ha
        ):
            reasons.append(
                f"Largest contiguous natural forest patch ({max_contiguous_patch_ha:.3f} ha) "
                f"is below EUDR minimum ({self.min_contiguous_ha:.2f} ha)."
            )
        if excluded_tree_crop or (plantation_ha > natural_forest_ha and plantation_ha > 0.0):
            reasons.append(
                f"Excluded agricultural tree crop / plantation typology detected ({plantation_ha:.3f} ha)."
            )
        if mean_height_m < self.min_height_m and natural_forest_ha == 0.0:
            reasons.append(
                f"Mean canopy height ({mean_height_m:.2f} m) below EUDR threshold ({self.min_height_m:.1f} m)."
            )
        if mean_tc_pct < self.min_cover_pct and natural_forest_ha == 0.0:
            reasons.append(
                f"Mean treecover2000 ({mean_tc_pct:.1f}%) below EUDR threshold ({self.min_cover_pct:.1f}%)."
            )
        if pre_2021_loss_ha > 0.0 and natural_forest_ha == 0.0:
            reasons.append(
                f"Forest loss occurred prior to Dec 31, 2020 EUDR cutoff ({pre_2021_loss_ha:.3f} ha)."
            )

        # Eligible if plot retains >= 0.5 ha contiguous biophysical natural forest and is not predominantly
        # agricultural tree crops/plantation conversion
        dominant_natural = natural_forest_ha >= self.min_contiguous_ha and (
            not excluded_tree_crop or natural_forest_ha >= plantation_ha
        )
        baseline_eligible = bool(
            max_contiguous_patch_ha >= self.min_contiguous_ha
            and contiguous_eligible_pixels > 0
            and dominant_natural
            and (total_plot_px > 0)
        )
        if baseline_eligible and excluded_tree_crop and plantation_ha > natural_forest_ha:
            baseline_eligible = False

        return EUDRBaselineEligibility(
            baseline_eligible=baseline_eligible,
            natural_forest_ha=natural_forest_ha,
            plantation_ha=plantation_ha,
            pre_2021_loss_ha=pre_2021_loss_ha,
            max_contiguous_patch_ha=max_contiguous_patch_ha,
            mean_canopy_height_m=mean_height_m,
            mean_treecover2000_pct=mean_tc_pct,
            excluded_tree_crop_flag=excluded_tree_crop,
            ineligibility_reasons=reasons if not baseline_eligible else [],
        )

    def evaluate_from_summary(
        self,
        plot: PlotSubmission,
        summary: BaselineAndAlertSummary,
        *,
        mean_canopy_height_m: float | None = None,
    ) -> EUDRBaselineEligibility:
        """Evaluate EUDR baseline eligibility from Earth Engine summary statistics."""
        height_m = (
            self.fetch_canopy_height_mean_m(plot)
            if mean_canopy_height_m is None
            else float(mean_canopy_height_m)
        )
        total_ha = plot.geodesic_area_ha
        ft = summary.forest_typology_2020
        gfc = summary.hansen_gfc

        pre_2021_pixels = sum(
            cnt for yr, cnt in gfc.lossyear_counts.items() if 1 <= yr <= EUDR_CUTOFF_LOSSYEAR_MAX
        )
        total_loss_pixels = sum(gfc.lossyear_counts.values())
        if total_loss_pixels > 0 and gfc.loss_pixel_pct > 0:
            pre_2021_pct = gfc.loss_pixel_pct * (pre_2021_pixels / total_loss_pixels)
        else:
            pre_2021_pct = 0.0

        pre_2021_loss_ha = round(total_ha * (pre_2021_pct / 100.0), 4)
        plantation_ha = round(total_ha * (ft.planted_or_crop_pct / 100.0), 4)
        raw_natural_ha = total_ha * (ft.natural_forest_pct / 100.0)
        # Adjust eligible natural forest by pre-2021 deforestation proportion
        natural_forest_ha = round(max(0.0, raw_natural_ha - pre_2021_loss_ha), 4)

        excluded_tree_crop = ft.planted_or_crop_pct > 0.0 and (
            "4" in ft.class_fractions or "5" in ft.class_fractions or plantation_ha > 0.0
        )
        reasons: list[str] = []
        if natural_forest_ha < self.min_contiguous_ha:
            reasons.append(
                f"Eligible natural forest ({natural_forest_ha:.3f} ha) below {self.min_contiguous_ha:.2f} ha."
            )
        if height_m < self.min_height_m:
            reasons.append(
                f"Mean canopy height ({height_m:.2f} m) below {self.min_height_m:.1f} m."
            )
        if gfc.treecover2000_mean_pct < self.min_cover_pct:
            reasons.append(
                f"Mean treecover2000 ({gfc.treecover2000_mean_pct:.1f}%) below {self.min_cover_pct:.1f}%."
            )
        if plantation_ha > natural_forest_ha and plantation_ha > 0.0:
            reasons.append(
                f"Plot dominated by excluded agricultural tree crops/plantations ({plantation_ha:.3f} ha)."
            )

        eligible = (
            natural_forest_ha >= self.min_contiguous_ha
            and height_m >= self.min_height_m
            and gfc.treecover2000_mean_pct >= self.min_cover_pct
            and natural_forest_ha >= plantation_ha
        )
        return EUDRBaselineEligibility(
            baseline_eligible=eligible,
            natural_forest_ha=natural_forest_ha,
            plantation_ha=plantation_ha,
            pre_2021_loss_ha=pre_2021_loss_ha,
            max_contiguous_patch_ha=natural_forest_ha,
            mean_canopy_height_m=round(height_m, 3),
            mean_treecover2000_pct=round(gfc.treecover2000_mean_pct, 3),
            excluded_tree_crop_flag=excluded_tree_crop,
            ineligibility_reasons=reasons if not eligible else [],
        )


class MultiSensorAlertConsensusEngine:
    """Cross-references post-2020 RADD, GLAD-S2, and OPERA DIST-ALERT/LDACS alerts."""

    def __init__(self, *, sar_drop_threshold_db: float = 1.5) -> None:
        self.sar_drop_threshold_db = sar_drop_threshold_db

    def _compute_sar_corroboration(
        self,
        plot: PlotSubmission,
        bundle: AlignedChipBundle,
    ) -> tuple[bool, float | None]:
        """Measure Sentinel-1 VV/VH backscatter change over the plot footprint."""
        if bundle.t1_sar is None or bundle.t2_sar is None:
            return False, None

        footprint = compute_plot_footprint_mask(
            plot,
            chip_height=bundle.chip_height,
            chip_width=bundle.chip_width,
            affine_transform=bundle.affine,
        )
        if not np.any(footprint):
            return False, None

        vh_idx = SAR_BANDS.index("VH")
        vv_idx = SAR_BANDS.index("VV")
        t1_vh = bundle.t1_sar[vh_idx][footprint]
        t2_vh = bundle.t2_sar[vh_idx][footprint]
        t1_vv = bundle.t1_sar[vv_idx][footprint]
        t2_vv = bundle.t2_sar[vv_idx][footprint]

        valid = np.isfinite(t1_vh) & np.isfinite(t2_vh) & np.isfinite(t1_vv) & np.isfinite(t2_vv)
        if not np.any(valid):
            return False, None

        # Backscatter drop in dB (or log-scaled ratio if linear gamma0 values are positive)
        if np.all(t1_vh[valid] > 0.0) and np.all(t2_vh[valid] > 0.0):
            t1_db = 10.0 * np.log10(np.maximum(t1_vh[valid], 1e-6))
            t2_db = 10.0 * np.log10(np.maximum(t2_vh[valid], 1e-6))
            delta_db = float(np.mean(t2_db - t1_db))
        else:
            delta_vh = float(np.mean(t2_vh[valid] - t1_vh[valid]))
            delta_vv = float(np.mean(t2_vv[valid] - t1_vv[valid]))
            delta_db = 0.5 * (delta_vh + delta_vv)

        corroborated = abs(delta_db) >= self.sar_drop_threshold_db
        return corroborated, round(delta_db, 4)

    def evaluate(
        self,
        plot: PlotSubmission,
        bundle: AlignedChipBundle,
        signals: OperationalAlertSignals,
    ) -> AlertConsensusResult:
        """Assign HIGH_CONFIDENCE, MEDIUM_CONFIDENCE, LOW_CONFIDENCE_UNCONFIRMED, or NO_ALERT."""
        sar_corroborated, sar_delta_db = self._compute_sar_corroboration(plot, bundle)
        clear_sky = not bundle.requires_sar_fallback  # plot cloud_cover_pct <= 20.0%

        has_radd = signals.radd_alert_pixels > 0 and signals.radd_max_confidence_pct >= RADD_UNCONFIRMED_MIN_PCT
        has_subthreshold_radd = (
            signals.radd_alert_pixels > 0 and signals.radd_max_confidence_pct < RADD_UNCONFIRMED_MIN_PCT
        )
        has_glad = signals.glad_s2_alert_pixels > 0
        confirmed_ldacs = signals.ldacs_dist_pixels > 0 and signals.ldacs_observation_count >= 2
        single_obs_ldacs = signals.ldacs_dist_pixels > 0 and signals.ldacs_observation_count == 1
        confirmed_glad = has_glad and (signals.glad_s2_observation_count >= 2 or signals.glad_s2_observation_count == 0 and signals.glad_s2_alert_pixels >= 3)
        single_obs_glad = has_glad and not confirmed_glad

        # Check independent radar + optical spatial overlap
        if signals.spatial_overlap_override is not None:
            radar_optical_overlap = signals.spatial_overlap_override
        elif signals.radd_mask is not None and signals.optical_alert_mask is not None:
            footprint = compute_plot_footprint_mask(
                plot,
                chip_height=bundle.chip_height,
                chip_width=bundle.chip_width,
                affine_transform=bundle.affine,
            )
            radar_optical_overlap = bool(
                np.any(footprint & signals.radd_mask.astype(bool) & signals.optical_alert_mask.astype(bool))
            )
        else:
            radar_optical_overlap = bool(has_radd and (has_glad or confirmed_ldacs))

        recent_submonthly = (
            signals.days_since_latest_alert is not None
            and signals.days_since_latest_alert < RECENT_CLEARING_WINDOW_DAYS
            and (has_radd or has_subthreshold_radd or has_glad or signals.ldacs_dist_pixels > 0)
        )

        # Tier 1: HIGH_CONFIDENCE — independent radar (RADD) + optical (GLAD-S2 or confirmed LDACS) overlap
        if radar_optical_overlap and has_radd and (has_glad or confirmed_ldacs):
            return AlertConsensusResult(
                consensus_tier=ConsensusTier.HIGH_CONFIDENCE,
                requires_hitl_review=False,
                abstain=False,
                independent_radar_optical_overlap=True,
                sar_corroborated=sar_corroborated,
                clear_sky_corroborated=clear_sky,
                recent_submonthly_alert_detected=recent_submonthly,
                days_since_latest_alert=signals.days_since_latest_alert,
                sar_backscatter_change_db=sar_delta_db,
                rationale=(
                    "Independent RADD radar alert overlaps with optical GLAD-S2 / confirmed LDACS "
                    "observations on the post-2020 plot footprint."
                ),
            )

        # Tier 2: MEDIUM_CONFIDENCE — confirmed single-sensor alert (>97.5% RADD or >=2 LDACS obs)
        # with clear-sky or SAR corroboration
        confirmed_radd = signals.radd_alert_pixels > 0 and signals.radd_max_confidence_pct > RADD_CONFIRMED_PCT
        if (confirmed_radd or confirmed_ldacs or confirmed_glad) and (clear_sky or sar_corroborated):
            return AlertConsensusResult(
                consensus_tier=ConsensusTier.MEDIUM_CONFIDENCE,
                requires_hitl_review=False,
                abstain=False,
                independent_radar_optical_overlap=False,
                sar_corroborated=sar_corroborated,
                clear_sky_corroborated=clear_sky,
                recent_submonthly_alert_detected=recent_submonthly,
                days_since_latest_alert=signals.days_since_latest_alert,
                sar_backscatter_change_db=sar_delta_db,
                rationale=(
                    "Confirmed single-sensor alert (>97.5% RADD or >=2 LDACS/GLAD-S2 observations) "
                    "corroborated by clear-sky optical imagery or Sentinel-1 SAR backscatter change."
                ),
            )

        # Tier 3: LOW_CONFIDENCE_UNCONFIRMED — single-observation optical or unconfirmed RADD (<85% or uncorroborated)
        if has_subthreshold_radd or has_radd or single_obs_ldacs or single_obs_glad or confirmed_ldacs or confirmed_glad:
            return AlertConsensusResult(
                consensus_tier=ConsensusTier.LOW_CONFIDENCE_UNCONFIRMED,
                requires_hitl_review=True,
                abstain=True,
                independent_radar_optical_overlap=False,
                sar_corroborated=sar_corroborated,
                clear_sky_corroborated=clear_sky,
                recent_submonthly_alert_detected=recent_submonthly,
                days_since_latest_alert=signals.days_since_latest_alert,
                sar_backscatter_change_db=sar_delta_db,
                rationale=(
                    "Single-observation optical alert or unconfirmed/low-confidence RADD (<85% or "
                    "lacking clear-sky/SAR corroboration); flagged for abstention and HITL review."
                ),
            )

        # No alerts intersecting plot
        return AlertConsensusResult(
            consensus_tier=ConsensusTier.NO_ALERT_DETECTED,
            requires_hitl_review=False,
            abstain=False,
            independent_radar_optical_overlap=False,
            sar_corroborated=sar_corroborated,
            clear_sky_corroborated=clear_sky,
            recent_submonthly_alert_detected=False,
            days_since_latest_alert=None,
            sar_backscatter_change_db=sar_delta_db,
            rationale="No post-2020 RADD, GLAD-S2, or OPERA DIST-ALERT/LDACS disturbances detected.",
        )


def l2_normalize_s63(vectors: np.ndarray) -> np.ndarray:
    """Project 64-D embedding vectors onto the unit hypersphere S^63."""
    arr = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe_norms


def build_transition_feature_vector(ref_emb: np.ndarray, tgt_emb: np.ndarray) -> np.ndarray:
    """Construct S^63 transition features [ref, tgt, tgt - ref, cos_sim, l2_dist] (194-D)."""
    u = l2_normalize_s63(ref_emb)
    v = l2_normalize_s63(tgt_emb)
    if u.ndim == 1:
        cos_sim = np.array([float(np.clip(np.dot(u, v), -1.0, 1.0))], dtype=np.float64)
        l2_dist = np.array([float(np.linalg.norm(v - u))], dtype=np.float64)
        return np.concatenate([u, v, v - u, cos_sim, l2_dist])
    cos_sim = np.clip(np.sum(u * v, axis=-1, keepdims=True), -1.0, 1.0)
    l2_dist = np.linalg.norm(v - u, axis=-1, keepdims=True)
    return np.concatenate([u, v, v - u, cos_sim, l2_dist], axis=-1)


def generate_s63_reference_prototypes(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic unit-sphere S^63 training prototypes for zero-GPU initialization.

    Returns ``(X_ref, X_tgt, y)`` with 64-D reference & target vectors on S^63 and
    integer labels corresponding to ``LandCoverTransitionClass`` order.
    """
    rng = np.random.default_rng(seed)

    # Canonical orthogonal biome/transition axes on S^63
    forest_axis = np.zeros(64, dtype=np.float64)
    forest_axis[:16] = 1.0
    forest_axis = l2_normalize_s63(forest_axis)

    cleared_axis = np.zeros(64, dtype=np.float64)
    cleared_axis[16:32] = 1.0
    cleared_axis = l2_normalize_s63(cleared_axis)

    plantation_axis = np.zeros(64, dtype=np.float64)
    plantation_axis[32:48] = 1.0
    plantation_axis = l2_normalize_s63(plantation_axis)

    n_per_class = 40
    refs: list[np.ndarray] = []
    tgts: list[np.ndarray] = []
    labels: list[int] = []

    for _ in range(n_per_class):
        # 0: Intact Natural Forest (high S^63 cosine similarity ~0.95-0.99)
        r = l2_normalize_s63(forest_axis + rng.normal(0.0, 0.08, size=64))
        t = l2_normalize_s63(r + rng.normal(0.0, 0.04, size=64))
        refs.append(r)
        tgts.append(t)
        labels.append(0)

        # 1: Deforestation Conversion (natural forest -> cleared/soil/pasture shift)
        r = l2_normalize_s63(forest_axis + rng.normal(0.0, 0.08, size=64))
        t = l2_normalize_s63(cleared_axis + rng.normal(0.0, 0.10, size=64))
        refs.append(r)
        tgts.append(t)
        labels.append(1)

        # 2: Plantation / Cropland (persistent tree-crop or agroforestry signature)
        r = l2_normalize_s63(plantation_axis + rng.normal(0.0, 0.08, size=64))
        t = l2_normalize_s63(plantation_axis + rng.normal(0.0, 0.08, size=64))
        refs.append(r)
        tgts.append(t)
        labels.append(2)

    return np.vstack(refs), np.vstack(tgts), np.array(labels, dtype=np.int64)


class AlphaEarthEmbeddingExtractor:
    """Fetches annual 64-D AlphaEarth Foundations embeddings via Earth Engine under EECU budget."""

    def __init__(
        self,
        *,
        budget_tracker: EECUBudgetTracker | None = None,
        ee_module: Any | None = None,
        gee_project_id: str | None = None,
        asset_id: str = EE_ALPHAEARTH_ANNUAL_ASSET,
    ) -> None:
        self.budget_tracker = budget_tracker or EECUBudgetTracker()
        self._ee = ee_module
        self.gee_project_id = gee_project_id
        self.asset_id = asset_id

    def _get_ee(self) -> Any:
        if self._ee is None:
            self._ee = initialize_earth_engine(self.gee_project_id)
        return self._ee

    def fetch_annual_embedding(self, plot: PlotSubmission, year: int) -> np.ndarray:
        """Fetch mean 64-D unit-sphere (S^63) embedding vector over the plot for a given year."""
        ee = self._get_ee()
        self.budget_tracker.reserve(2.0)
        ee_geom = ee.Geometry.Polygon(plot.to_effective_geojson()["coordinates"])
        col = (
            ee.ImageCollection(self.asset_id)
            .filterDate(f"{year}-01-01", f"{year}-12-31")
            .filterBounds(ee_geom)
        )
        img = col.mosaic().select(list(ALPHAEARTH_BANDS))
        stats = (
            img.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=ee_geom,
                scale=10,
                maxPixels=1_000_000,
            ).getInfo()
            or {}
        )
        vec = np.array([float(stats.get(b) or 0.0) for b in ALPHAEARTH_BANDS], dtype=np.float64)
        if np.linalg.norm(vec) <= 1e-12:
            raise ValueError(f"Empty/missing AlphaEarth 64-D embedding returned for year {year}.")
        return l2_normalize_s63(vec)


class AlphaEarthEmbeddingProbe:
    """Zero-GPU scikit-learn classifier suite probing 64-D AlphaEarth S^63 embeddings."""

    CLASS_ORDER: tuple[LandCoverTransitionClass, ...] = (
        LandCoverTransitionClass.INTACT_NATURAL_FOREST,
        LandCoverTransitionClass.DEFORESTATION_CONVERSION,
        LandCoverTransitionClass.PLANTATION_OR_CROPLAND,
    )

    def __init__(self, *, regularizer_c: float = 1.0) -> None:
        self.knn1_cosine = KNeighborsClassifier(n_neighbors=1, metric="cosine")
        self.knn3_cosine = KNeighborsClassifier(n_neighbors=3, metric="cosine")
        self.knn1_euclidean = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
        # In scikit-learn >=1.8, l1_ratio=0.0 selects L2 regularization without deprecation warnings.
        self.linear_probe = LogisticRegression(
            C=regularizer_c,
            l1_ratio=0.0,
            max_iter=500,
            random_state=42,
        )
        self._is_fitted: bool = False

    def fit(
        self,
        ref_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        labels: Sequence[int] | np.ndarray,
    ) -> AlphaEarthEmbeddingProbe:
        """Fit 1-NN, 3-NN, and L2-regularized LogisticRegression probes on S^63 features."""
        X = build_transition_feature_vector(ref_embeddings, tgt_embeddings)
        y = np.asarray(labels, dtype=np.int64)
        if X.shape[0] != y.shape[0]:
            raise ValueError("Embedding count and label count must match.")
        self.knn1_cosine.fit(X, y)
        self.knn3_cosine.fit(X, y)
        self.knn1_euclidean.fit(X, y)
        self.linear_probe.fit(X, y)
        self._is_fitted = True
        return self

    def fit_default_prototypes(self, seed: int = 42) -> AlphaEarthEmbeddingProbe:
        """Fit lightweight probes on deterministic S^63 reference transition prototypes."""
        refs, tgts, y = generate_s63_reference_prototypes(seed=seed)
        return self.fit(refs, tgts, y)

    def predict(
        self,
        ref_embedding: np.ndarray,
        tgt_embedding: np.ndarray,
        *,
        reference_year: int,
        target_year: int,
        recent_submonthly_alert_detected: bool = False,
    ) -> AlphaEarthProbeResult:
        """Classify annual S^63 transition and enforce sub-monthly alert guardrail."""
        if not self._is_fitted:
            self.fit_default_prototypes()

        u = l2_normalize_s63(np.asarray(ref_embedding, dtype=np.float64).reshape(-1))
        v = l2_normalize_s63(np.asarray(tgt_embedding, dtype=np.float64).reshape(-1))
        if u.shape != (64,) or v.shape != (64,):
            raise ValueError(f"Expected 64-D embeddings, got {u.shape} and {v.shape}.")

        cos_sim = float(np.clip(np.dot(u, v), -1.0, 1.0))
        angular_dist = float(math.acos(cos_sim))
        chord_dist = float(np.linalg.norm(v - u))

        feat = build_transition_feature_vector(u, v).reshape(1, -1)
        knn1_cos_idx = int(self.knn1_cosine.predict(feat)[0])
        knn3_cos_idx = int(self.knn3_cosine.predict(feat)[0])
        knn1_euc_idx = int(self.knn1_euclidean.predict(feat)[0])
        lr_idx = int(self.linear_probe.predict(feat)[0])
        lr_probs = self.linear_probe.predict_proba(feat)[0]

        prob_map = {
            self.CLASS_ORDER[int(cls_id)].value: round(float(prob), 6)
            for cls_id, prob in zip(self.linear_probe.classes_, lr_probs, strict=True)
        }

        linear_pred = self.CLASS_ORDER[lr_idx]
        overridden = bool(
            recent_submonthly_alert_detected
            and linear_pred == LandCoverTransitionClass.INTACT_NATURAL_FOREST
        )
        warning_msg = (
            "ANNUAL CADENCE LIMITATION: AlphaEarth Foundations embeddings average observations across "
            "full calendar years; sub-monthly (<90 day) RADD/DIST-ALERT detections take precedence "
            "and cannot be overridden by intact annual embedding scores."
            if recent_submonthly_alert_detected
            else "Annual cadence notice: AlphaEarth Foundations V1 Annual embeddings summarize full-year "
            "S^63 trajectories and may lag recent (<90 day) clearings; cross-check sub-monthly alerts."
        )

        return AlphaEarthProbeResult(
            reference_year=reference_year,
            target_year=target_year,
            knn1_cosine_prediction=self.CLASS_ORDER[knn1_cos_idx],
            knn3_cosine_prediction=self.CLASS_ORDER[knn3_cos_idx],
            knn1_euclidean_prediction=self.CLASS_ORDER[knn1_euc_idx],
            linear_probe_prediction=linear_pred,
            linear_probe_probabilities=prob_map,
            cosine_similarity=round(cos_sim, 6),
            angular_distance_rad=round(angular_dist, 6),
            chord_distance_l2=round(chord_dist, 6),
            annual_cadence_warning=True,
            alphaearth_overridden_by_submonthly_alert=overridden,
            cadence_warning_message=warning_msg,
        )


class Tier1VerificationEngine:
    """End-to-end Tier 1 Verification & Compliance Copilot perception orchestrator."""

    def __init__(
        self,
        *,
        baseline_evaluator: EUDRBaselineEvaluator | None = None,
        consensus_engine: MultiSensorAlertConsensusEngine | None = None,
        embedding_probe: AlphaEarthEmbeddingProbe | None = None,
        embedding_extractor: AlphaEarthEmbeddingExtractor | None = None,
    ) -> None:
        self.baseline_evaluator = baseline_evaluator or EUDRBaselineEvaluator()
        self.consensus_engine = consensus_engine or MultiSensorAlertConsensusEngine()
        self.embedding_probe = embedding_probe or AlphaEarthEmbeddingProbe().fit_default_prototypes()
        self.embedding_extractor = embedding_extractor

    def evaluate_plot(
        self,
        plot: PlotSubmission,
        bundle: AlignedChipBundle,
        *,
        baseline_rasters: EUDRBaselineRasterInputs | None = None,
        mean_canopy_height_m: float | None = None,
        alert_signals: OperationalAlertSignals | None = None,
        ref_embedding: np.ndarray | None = None,
        tgt_embedding: np.ndarray | None = None,
        reference_year: int = 2020,
        target_year: int = 2026,
    ) -> Tier1PerceptionReport:
        """Run full Tier 1 verification on CPU and record inference latency."""
        t_start = time.perf_counter()
        start_eecu = self.baseline_evaluator.budget_tracker.used_eecu_sec

        # 1. EUDR Baseline Forest Eligibility Check
        if baseline_rasters is not None:
            baseline_res = self.baseline_evaluator.evaluate_from_rasters(plot, bundle, baseline_rasters)
        elif bundle.provenance.baseline_and_alerts is not None:
            baseline_res = self.baseline_evaluator.evaluate_from_summary(
                plot,
                bundle.provenance.baseline_and_alerts,
                mean_canopy_height_m=mean_canopy_height_m,
            )
        else:
            raise ValueError(
                "Either baseline_rasters or bundle.provenance.baseline_and_alerts must be provided."
            )

        # 2. Multi-Sensor Alert Consensus Engine
        if alert_signals is None:
            if bundle.provenance.baseline_and_alerts is not None:
                op = bundle.provenance.baseline_and_alerts.operational_alerts
                alert_signals = OperationalAlertSignals(
                    radd_max_confidence_pct=98.0 if op.radd_alert_detected else 0.0,
                    radd_alert_pixels=op.radd_alert_pixel_count,
                    glad_s2_alert_pixels=op.glad_s2_alert_pixel_count,
                    glad_s2_observation_count=2 if op.glad_s2_alert_detected else 0,
                    ldacs_dist_pixels=op.opera_dist_pixel_count,
                    ldacs_observation_count=2 if op.opera_dist_alert_detected else 0,
                )
            else:
                alert_signals = OperationalAlertSignals()

        consensus_res = self.consensus_engine.evaluate(plot, bundle, alert_signals)

        # 3. AlphaEarth Foundations 64-D Embedding Probing
        if ref_embedding is None or tgt_embedding is None:
            if self.embedding_extractor is None:
                raise ValueError(
                    "Provide ref_embedding & tgt_embedding or configure embedding_extractor."
                )
            ref_vec = self.embedding_extractor.fetch_annual_embedding(plot, reference_year)
            tgt_vec = self.embedding_extractor.fetch_annual_embedding(plot, target_year)
        else:
            ref_vec = ref_embedding
            tgt_vec = tgt_embedding

        probe_res = self.embedding_probe.predict(
            ref_vec,
            tgt_vec,
            reference_year=reference_year,
            target_year=target_year,
            recent_submonthly_alert_detected=consensus_res.recent_submonthly_alert_detected,
        )

        # 4. Final Deterministic Compliance Decision (Sub-monthly alerts override annual AlphaEarth)
        final_status: Literal[
            "COMPLIANT_INTACT",
            "NON_COMPLIANT_DEFORESTATION",
            "AGRICULTURAL_PLANTATION_EXCLUDED",
            "INELIGIBLE_NON_FOREST_OR_PLANTATION",
            "ABSTAIN_HITL_REVIEW",
        ]
        if not baseline_res.baseline_eligible:
            if baseline_res.excluded_tree_crop_flag or baseline_res.plantation_ha > 0.0:
                final_status = "AGRICULTURAL_PLANTATION_EXCLUDED"
            else:
                final_status = "INELIGIBLE_NON_FOREST_OR_PLANTATION"
        elif consensus_res.consensus_tier in (
            ConsensusTier.HIGH_CONFIDENCE,
            ConsensusTier.MEDIUM_CONFIDENCE,
        ):
            final_status = "NON_COMPLIANT_DEFORESTATION"
        elif consensus_res.abstain or consensus_res.consensus_tier == ConsensusTier.LOW_CONFIDENCE_UNCONFIRMED:
            final_status = "ABSTAIN_HITL_REVIEW"
        elif probe_res.linear_probe_prediction == LandCoverTransitionClass.DEFORESTATION_CONVERSION:
            final_status = "NON_COMPLIANT_DEFORESTATION"
        elif probe_res.linear_probe_prediction == LandCoverTransitionClass.PLANTATION_OR_CROPLAND:
            final_status = "AGRICULTURAL_PLANTATION_EXCLUDED"
        else:
            final_status = "COMPLIANT_INTACT"

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        eecu_used = max(0.0, self.baseline_evaluator.budget_tracker.used_eecu_sec - start_eecu)

        return Tier1PerceptionReport(
            plot_id=plot.plot_id,
            baseline_eligibility=baseline_res,
            alert_consensus=consensus_res,
            alphaearth_probe=probe_res,
            final_compliance_status=final_status,
            inference_latency_ms=latency_ms,
            eecu_seconds_consumed=eecu_used,
        )
