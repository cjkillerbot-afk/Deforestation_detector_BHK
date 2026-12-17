"""CLI evaluation script for Tier 1 Verification Copilot vs. Random Forest baseline.

Verifies end-to-end CPU inference latency (< 2.0 seconds per plot) and outputs a
benchmark comparison across representative EUDR compliance scenarios.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from pyproj import CRS, Transformer

from baselines.rf_baseline import RandomForestBaseline
from schemas import (
    OPTICAL_BANDS,
    SAR_BANDS,
    AlignedChipBundle,
    DatasetProvenance,
    PlotSubmission,
    SourceSceneMetadata,
)
from tier1_perception import (
    EUDRBaselineRasterInputs,
    OperationalAlertSignals,
    Tier1VerificationEngine,
    l2_normalize_s63,
)

MAX_ALLOWED_LATENCY_MS: float = 2000.0


def _square_polygon_wgs84(lon: float, lat: float, area_ha: float) -> dict[str, Any]:
    utm_epsg = (32600 if lat >= 0 else 32700) + int((lon + 180.0) / 6.0) + 1
    utm_crs = CRS.from_epsg(utm_epsg)
    wgs84 = CRS.from_epsg(4326)
    to_utm = Transformer.from_crs(wgs84, utm_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(utm_crs, wgs84, always_xy=True)
    cx, cy = to_utm.transform(lon, lat)
    half = math.sqrt(area_ha * 10_000.0) / 2.0
    pts_utm = [
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
        (cx - half, cy - half),
    ]
    return {"type": "Polygon", "coordinates": [[list(to_wgs84.transform(x, y)) for x, y in pts_utm]]}


def _make_synthetic_bundle(
    plot: PlotSubmission,
    *,
    t1_optical_vals: tuple[float, float, float, float, float, float, float],
    t2_optical_vals: tuple[float, float, float, float, float, float, float],
    t1_sar_vals: tuple[float, float],
    t2_sar_vals: tuple[float, float],
    cloud_cover_pct: float = 0.0,
) -> AlignedChipBundle:
    crs, aff = plot.compute_chip_grid(chip_size=256, resolution_m=10.0)
    t1_opt = np.stack([np.full((256, 256), v, dtype=np.float32) for v in t1_optical_vals], axis=0)
    t2_opt = np.stack([np.full((256, 256), v, dtype=np.float32) for v in t2_optical_vals], axis=0)
    t1_sar = np.stack([np.full((256, 256), v, dtype=np.float32) for v in t1_sar_vals], axis=0)
    t2_sar = np.stack([np.full((256, 256), v, dtype=np.float32) for v in t2_sar_vals], axis=0)

    now = datetime(2026, 6, 1, tzinfo=UTC)
    prov = DatasetProvenance(
        t1_optical_scene=SourceSceneMetadata(
            provider="planetary_computer",
            collection="sentinel-2-l2a",
            item_id=f"{plot.plot_id}_s2_t1",
            acquisition_datetime=datetime(2020, 8, 1, tzinfo=UTC),
            assets_used={b: f"memory://{b}" for b in OPTICAL_BANDS},
        ),
        t2_optical_scene=SourceSceneMetadata(
            provider="planetary_computer",
            collection="sentinel-2-l2a",
            item_id=f"{plot.plot_id}_s2_t2",
            acquisition_datetime=now,
            assets_used={b: f"memory://{b}" for b in OPTICAL_BANDS},
        ),
        t1_sar_scene=SourceSceneMetadata(
            provider="planetary_computer",
            collection="sentinel-1-rtc",
            item_id=f"{plot.plot_id}_s1_t1",
            acquisition_datetime=datetime(2020, 8, 2, tzinfo=UTC),
            assets_used={b: f"memory://{b}" for b in SAR_BANDS},
        ),
        t2_sar_scene=SourceSceneMetadata(
            provider="planetary_computer",
            collection="sentinel-1-rtc",
            item_id=f"{plot.plot_id}_s1_t2",
            acquisition_datetime=now,
            assets_used={b: f"memory://{b}" for b in SAR_BANDS},
        ),
    )

    return AlignedChipBundle(
        plot_id=plot.plot_id,
        t1_optical=t1_opt,
        t2_optical=t2_opt,
        t1_sar=t1_sar,
        t2_sar=t2_sar,
        affine_transform=aff,
        crs=f"EPSG:{crs.to_epsg()}",
        t1_cloud_cover_pct=0.0,
        t2_cloud_cover_pct=cloud_cover_pct,
        cloud_cover_pct=cloud_cover_pct,
        requires_sar_fallback=cloud_cover_pct > 20.0,
        provenance=prov,
    )


def build_benchmark_scenarios() -> list[dict[str, Any]]:
    """Build representative EUDR Tier 1 evaluation scenarios."""
    forest_axis = np.zeros(64, dtype=np.float64)
    forest_axis[:16] = 1.0
    forest_vec = l2_normalize_s63(forest_axis)

    cleared_axis = np.zeros(64, dtype=np.float64)
    cleared_axis[16:32] = 1.0
    cleared_vec = l2_normalize_s63(cleared_axis)

    plantation_axis = np.zeros(64, dtype=np.float64)
    plantation_axis[32:48] = 1.0
    plantation_vec = l2_normalize_s63(plantation_axis)

    # 1. Intact Natural Forest (2.5 ha Point)
    p1 = PlotSubmission(
        plot_id="scenario_intact_natural_forest",
        geometry={"type": "Point", "coordinates": [-54.5, -3.2]},
        declared_area_ha=2.5,
    )
    b1 = _make_synthetic_bundle(
        p1,
        t1_optical_vals=(300, 520, 360, 3200, 1350, 650, 4),
        t2_optical_vals=(310, 525, 365, 3180, 1360, 655, 4),
        t1_sar_vals=(-7.5, -13.2),
        t2_sar_vals=(-7.6, -13.3),
    )
    r1 = EUDRBaselineRasterInputs(
        forest_typology=np.full((256, 256), 1, dtype=np.uint8),
        treecover2000=np.full((256, 256), 92.0, dtype=np.float32),
        lossyear=np.zeros((256, 256), dtype=np.uint8),
        canopy_height_m=np.full((256, 256), 28.0, dtype=np.float32),
    )

    # 2. Recent (<90d) Deforestation with High-Confidence RADD + GLAD-S2 Overlap (15 ha Polygon)
    p2 = PlotSubmission(
        plot_id="scenario_recent_clearing_high_conf",
        geometry=_square_polygon_wgs84(-54.6, -3.3, 15.0),
        declared_area_ha=15.0,
    )
    b2 = _make_synthetic_bundle(
        p2,
        t1_optical_vals=(300, 520, 360, 3200, 1350, 650, 4),
        t2_optical_vals=(550, 810, 1180, 1480, 2600, 1950, 5),
        t1_sar_vals=(-7.4, -13.1),
        t2_sar_vals=(-11.2, -17.9),
    )
    r2 = r1
    # Note: tgt_embedding intentionally still resembles intact forest (annual cadence lag)
    a2 = OperationalAlertSignals(
        radd_max_confidence_pct=98.4,
        radd_alert_pixels=48,
        glad_s2_alert_pixels=36,
        glad_s2_observation_count=3,
        ldacs_dist_pixels=20,
        ldacs_observation_count=2,
        days_since_latest_alert=21,
        spatial_overlap_override=True,
    )

    # 3. Oil Palm / Rubber Plantation Exclusion (10 ha Polygon)
    p3 = PlotSubmission(
        plot_id="scenario_oil_palm_plantation_excluded",
        geometry=_square_polygon_wgs84(102.2, 1.5, 10.0),
        declared_area_ha=10.0,
    )
    b3 = _make_synthetic_bundle(
        p3,
        t1_optical_vals=(450, 740, 760, 2600, 1850, 1120, 4),
        t2_optical_vals=(460, 760, 790, 2560, 1890, 1145, 4),
        t1_sar_vals=(-9.2, -16.4),
        t2_sar_vals=(-9.4, -16.6),
    )
    r3 = EUDRBaselineRasterInputs(
        forest_typology=np.full((256, 256), 5, dtype=np.uint8),  # Tree Crops / Agroforestry
        treecover2000=np.full((256, 256), 65.0, dtype=np.float32),
        lossyear=np.zeros((256, 256), dtype=np.uint8),
        canopy_height_m=np.full((256, 256), 11.0, dtype=np.float32),
    )

    # 4. Low-Confidence Unconfirmed Alert -> HITL Abstention (3.2 ha Point)
    p4 = PlotSubmission(
        plot_id="scenario_unconfirmed_hitl_abstain",
        geometry={"type": "Point", "coordinates": [-55.1, -4.1]},
        declared_area_ha=3.2,
    )
    b4 = _make_synthetic_bundle(
        p4,
        t1_optical_vals=(300, 520, 360, 3200, 1350, 650, 4),
        t2_optical_vals=(320, 540, 390, 3050, 1410, 700, 4),
        t1_sar_vals=(-7.5, -13.2),
        t2_sar_vals=(-7.9, -13.6),
        cloud_cover_pct=35.0,
    )
    a4 = OperationalAlertSignals(
        radd_max_confidence_pct=78.0,  # < 85% unconfirmed
        radd_alert_pixels=4,
        days_since_latest_alert=14,
    )

    # 5. Established Annual Deforestation Conversion (20 ha Polygon)
    p5 = PlotSubmission(
        plot_id="scenario_annual_deforestation",
        geometry=_square_polygon_wgs84(-54.8, -3.5, 20.0),
        declared_area_ha=20.0,
    )
    b5 = _make_synthetic_bundle(
        p5,
        t1_optical_vals=(300, 520, 360, 3200, 1350, 650, 4),
        t2_optical_vals=(560, 820, 1210, 1420, 2650, 2010, 5),
        t1_sar_vals=(-7.4, -13.1),
        t2_sar_vals=(-11.5, -18.2),
    )
    a5 = OperationalAlertSignals(
        radd_max_confidence_pct=99.1,
        radd_alert_pixels=60,
        ldacs_dist_pixels=40,
        ldacs_observation_count=3,
        days_since_latest_alert=120,
    )

    return [
        {
            "plot": p1,
            "bundle": b1,
            "rasters": r1,
            "alerts": OperationalAlertSignals(),
            "ref_emb": forest_vec,
            "tgt_emb": forest_vec,
        },
        {
            "plot": p2,
            "bundle": b2,
            "rasters": r2,
            "alerts": a2,
            "ref_emb": forest_vec,
            "tgt_emb": forest_vec,  # tests sub-monthly alert guardrail!
        },
        {
            "plot": p3,
            "bundle": b3,
            "rasters": r3,
            "alerts": OperationalAlertSignals(),
            "ref_emb": plantation_vec,
            "tgt_emb": plantation_vec,
        },
        {
            "plot": p4,
            "bundle": b4,
            "rasters": r1,
            "alerts": a4,
            "ref_emb": forest_vec,
            "tgt_emb": forest_vec,
        },
        {
            "plot": p5,
            "bundle": b5,
            "rasters": r1,
            "alerts": a5,
            "ref_emb": forest_vec,
            "tgt_emb": cleared_vec,
        },
    ]


def run_evaluation(max_latency_ms: float = MAX_ALLOWED_LATENCY_MS) -> dict[str, Any]:
    """Run Tier 1 vs. RF baseline evaluation and verify CPU latency budget."""
    t_init_start = time.perf_counter()
    tier1_engine = Tier1VerificationEngine()
    rf_baseline = RandomForestBaseline().fit_default_spectral_prototypes()
    init_ms = round((time.perf_counter() - t_init_start) * 1000.0, 3)

    scenarios = build_benchmark_scenarios()
    results: list[dict[str, Any]] = []
    max_tier1_ms = 0.0
    max_rf_ms = 0.0

    for sc in scenarios:
        plot = sc["plot"]
        bundle = sc["bundle"]

        tier1_report = tier1_engine.evaluate_plot(
            plot,
            bundle,
            baseline_rasters=sc["rasters"],
            alert_signals=sc["alerts"],
            ref_embedding=sc["ref_emb"],
            tgt_embedding=sc["tgt_emb"],
        )
        rf_res = rf_baseline.predict_plot(plot, bundle)

        total_plot_ms = round(tier1_report.inference_latency_ms + rf_res.inference_latency_ms, 3)
        max_tier1_ms = max(max_tier1_ms, tier1_report.inference_latency_ms)
        max_rf_ms = max(max_rf_ms, rf_res.inference_latency_ms)

        results.append(
            {
                "plot_id": plot.plot_id,
                "baseline_eligible": tier1_report.baseline_eligibility.baseline_eligible,
                "consensus_tier": tier1_report.alert_consensus.consensus_tier.value,
                "alphaearth_linear_probe": tier1_report.alphaearth_probe.linear_probe_prediction.value,
                "alphaearth_overridden": tier1_report.alphaearth_probe.alphaearth_overridden_by_submonthly_alert,
                "tier1_final_status": tier1_report.final_compliance_status,
                "rf_baseline_prediction": rf_res.predicted_class.value,
                "tier1_latency_ms": tier1_report.inference_latency_ms,
                "rf_latency_ms": rf_res.inference_latency_ms,
                "combined_latency_ms": total_plot_ms,
            }
        )

    latency_passed = max_tier1_ms < max_latency_ms and max_rf_ms < max_latency_ms
    return {
        "model_init_ms": init_ms,
        "max_allowed_latency_ms": max_latency_ms,
        "max_tier1_latency_ms": max_tier1_ms,
        "max_rf_latency_ms": max_rf_ms,
        "latency_gate_passed": latency_passed,
        "scenarios": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Tier 1 Verification Copilot vs. Random Forest Baseline on CPU."
    )
    parser.add_argument(
        "--max-latency-ms",
        type=float,
        default=MAX_ALLOWED_LATENCY_MS,
        help="Maximum permitted per-plot CPU inference latency in milliseconds (default: 2000.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON benchmark report.",
    )
    args = parser.parse_args(argv)

    summary = run_evaluation(max_latency_ms=args.max_latency_ms)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Tier 1 CPU Benchmark (init={summary['model_init_ms']:.2f} ms, "
            f"budget<{summary['max_allowed_latency_ms']:.0f} ms/plot)"
        )
        print("-" * 108)
        for row in summary["scenarios"]:
            print(
                f"{row['plot_id']:<38} | "
                f"status={row['tier1_final_status']:<36} | "
                f"tier={row['consensus_tier']:<26} | "
                f"RF={row['rf_baseline_prediction']:<24} | "
                f"t1={row['tier1_latency_ms']:.2f}ms rf={row['rf_latency_ms']:.2f}ms"
            )
        print("-" * 108)
        print(
            f"Max Tier1 Latency: {summary['max_tier1_latency_ms']:.2f} ms | "
            f"Max RF Latency: {summary['max_rf_latency_ms']:.2f} ms | "
            f"PASS={summary['latency_gate_passed']}"
        )

    return 0 if summary["latency_gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
