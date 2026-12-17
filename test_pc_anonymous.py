"""Live smoke test for 100% anonymous Microsoft Planetary Computer satellite ingestion.

Verifies:
  1. Dummy ``PC_SDK_SUBSCRIPTION_KEY="none"`` env var is sanitized cleanly without errors.
  2. Real pre/post Sentinel-2 L2A and Sentinel-1 RTC chips stream headlessly over an Amazon AOI.
  3. Signed HREFs carry Azure SAS parameters (``sig=`` / ``se=``).
  4. Optical and SAR arrays share identical CRS, shape, and affine transform.
  5. Pixel arrays contain valid finite values (no all-NaN / all-zero) and ``cloud_cover_pct``
     lies in ``[0.0, 100.0]``, plus linear-to-dB conversion preserves finite backscatter.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np

from pc_anonymous_ingest import (
    ChipBundle,
    fetch_sentinel1_rtc_chip,
    fetch_sentinel2_chip,
    get_anonymous_pc_client,
    has_sas_query_params,
)


def _assert_signed_hrefs(hrefs: dict[str, str], label: str) -> None:
    assert hrefs, f"{label}: expected at least one signed asset HREF"
    for asset_key, href in hrefs.items():
        assert has_sas_query_params(href), (
            f"{label} asset '{asset_key}' HREF missing SAS query params (sig=/se=): {href}"
        )


def main() -> None:
    t_start = time.perf_counter()

    # 1. Simulate dummy subscription key coming from UI / .env placeholder
    os.environ["PC_SDK_SUBSCRIPTION_KEY"] = "none"
    client = get_anonymous_pc_client()
    assert "PC_SDK_SUBSCRIPTION_KEY" not in os.environ, (
        "Dummy PC_SDK_SUBSCRIPTION_KEY should have been stripped before SDK calls"
    )

    # Small Amazon AOI in Rondônia, Brazil (128x128 fast headless smoke check)
    amazon_bbox = (-62.30, -9.80, -62.25, -9.75)

    # 2. Fetch Pre (2020) Sentinel-2 + Sentinel-1 and Post (2024) Sentinel-2 + Sentinel-1
    t_pre0 = time.perf_counter()
    s2_pre = fetch_sentinel2_chip(
        amazon_bbox,
        "2020-07-01",
        "2020-09-30",
        max_scene_cloud=40.0,
        size=(128, 128),
        client=client,
    )
    s1_pre = fetch_sentinel1_rtc_chip(
        amazon_bbox,
        "2020-07-01",
        "2020-09-30",
        s2_pre.grid_meta,
        client=client,
    )
    pre_bundle = ChipBundle(s2=s2_pre, s1=s1_pre)
    t_pre_elapsed = time.perf_counter() - t_pre0

    t_post0 = time.perf_counter()
    s2_post = fetch_sentinel2_chip(
        amazon_bbox,
        "2024-07-01",
        "2024-09-30",
        max_scene_cloud=40.0,
        target_crs=s2_pre.grid_meta.crs,
        size=(128, 128),
        client=client,
    )
    s1_post = fetch_sentinel1_rtc_chip(
        amazon_bbox,
        "2024-07-01",
        "2024-09-30",
        s2_post.grid_meta,
        client=client,
    )
    post_bundle = ChipBundle(s2=s2_post, s1=s1_post)
    t_post_elapsed = time.perf_counter() - t_post0

    # 3. Validate SAS signatures, CRS/shape/affine alignment, and finite pixel content
    for name, bundle in (("PRE_2020", pre_bundle), ("POST_2024", post_bundle)):
        assert bundle.auth_mode == "ANONYMOUS"
        assert "Microsoft Planetary Computer" in bundle.attribution
        assert bundle.s1 is not None

        _assert_signed_hrefs(bundle.s2.signed_asset_hrefs, f"{name}.S2")
        _assert_signed_hrefs(bundle.s1.signed_asset_hrefs, f"{name}.S1")

        # Co-registration assertions between S2 and S1
        assert bundle.s2.grid_meta.crs == bundle.s1.grid_meta.crs
        assert bundle.s2.grid_meta.transform == bundle.s1.grid_meta.transform
        assert bundle.s2.grid_meta.shape == bundle.s1.grid_meta.shape

        opt = bundle.optical_stack
        sar_lin = bundle.sar_linear
        sar_db = bundle.sar_to_db()
        assert sar_lin is not None and sar_db is not None
        assert opt.shape == (6, 128, 128)
        assert bundle.s2.scl.shape == (128, 128)
        assert sar_lin.shape == (2, 128, 128)
        assert sar_db.shape == (2, 128, 128)

        # Finite & non-all-zero checks
        assert np.any(np.isfinite(opt)) and np.any(opt > 0.0), f"{name}: optical stack empty"
        assert np.any(np.isfinite(sar_lin)) and np.any(sar_lin > 0.0), f"{name}: SAR linear empty"
        assert np.any(np.isfinite(sar_db)), f"{name}: SAR dB conversion failed"
        assert 0.0 <= bundle.s2.cloud_cover_pct <= 100.0

    # Verify .npz persistence round-trip in a temporary file
    with tempfile.TemporaryDirectory() as tmpdir:
        npz_path = post_bundle.save_npz(Path(tmpdir) / "post_chip.npz")
        assert npz_path.is_file() and npz_path.stat().st_size > 1000

    total_elapsed = time.perf_counter() - t_start
    print("=== Planetary Computer Anonymous Ingestion Smoke Test: PASS ===")
    print(f"Auth Mode          : {post_bundle.auth_mode}")
    print(f"Target Grid        : {post_bundle.crs} | shape={post_bundle.shape}")
    print(f"Pre  2020 Scenes   : S2={pre_bundle.s2.scene_id} | S1={pre_bundle.s1.scene_ids}")
    print(
        f"Pre  Cloud / SAR   : cloud_cover_pct={pre_bundle.s2.cloud_cover_pct:.2f}% | "
        f"requires_sar_fallback={pre_bundle.s2.requires_sar_fallback} | fetch={t_pre_elapsed:.2f}s"
    )
    print(f"Post 2024 Scenes   : S2={post_bundle.s2.scene_id} | S1={post_bundle.s1.scene_ids}")
    print(
        f"Post Cloud / SAR   : cloud_cover_pct={post_bundle.s2.cloud_cover_pct:.2f}% | "
        f"requires_sar_fallback={post_bundle.s2.requires_sar_fallback} | fetch={t_post_elapsed:.2f}s"
    )
    print(f"Total Elapsed      : {total_elapsed:.2f}s")


if __name__ == "__main__":
    main()
