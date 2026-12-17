"""Phase 1 deterministic, cloud-native spatial data ingestion module.

Streams Cloud-Optimized GeoTIFFs (COGs) headlessly via ``async_geotiff``, ``obstore``,
and ``rasterio`` windowed/WarpedVRT reads; queries Microsoft Planetary Computer STAC
with container-level SAS caching and jittered backoff; queries Copernicus Data Space
Ecosystem (CDSE) STAC bypassing the March 2026 limit=200 pagination cap; and fetches
Earth Engine forest typology, Hansen GFC, and operational disturbance alert layers
under a strict local EECU-time circuit breaker.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import httpx
import numpy as np
import planetary_computer.sas as pc_sas
import pystac
import pystac_client
import rasterio
import rasterio.features
from affine import Affine
from async_geotiff import GeoTIFF, Window
from obstore.store import AzureStore, HTTPStore, LocalStore, ObjectStore, S3Store
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT

from schemas import (
    DEFAULT_CHIP_SIZE,
    DEFAULT_RESOLUTION_M,
    OPTICAL_BANDS,
    SAR_BANDS,
    AlignedChipBundle,
    BaselineAndAlertSummary,
    DatasetProvenance,
    ForestTypologySummary,
    HansenGFCSummary,
    OperationalAlertSummary,
    PlotSubmission,
    SourceSceneMetadata,
    TimeWindow,
)

logger = logging.getLogger(__name__)

PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
CDSE_STAC_URL = "https://stac.dataspace.copernicus.eu/v1"

# Sentinel-2 L2A Scene Classification Layer (SCL) obscured classes:
# 0 = No Data, 1 = Saturated/Defective, 3 = Cloud Shadows,
# 8 = Cloud Medium Probability, 9 = Cloud High Probability, 10 = Thin Cirrus
SCL_OBSCURED_CLASSES: frozenset[int] = frozenset({0, 1, 3, 8, 9, 10})
CLOUD_FALLBACK_THRESHOLD_PCT: float = 20.0

# Canonical Earth Engine asset identifiers
EE_FOREST_TYPOLOGY_ASSET = (
    "projects/nature-trace/assets/forest_typology/forest_typology_2020_v1_0_collection"
)
EE_HANSEN_GFC_ASSET = "UMD/hansen/global_forest_change_2024_v1_12"
EE_RADD_ALERT_ASSET = "projects/radar-wur/raddalert/v1"
EE_GLAD_S2_ALERT_ASSET = "projects/glad/S2_alert"
EE_OPERA_DIST_ASSET = "OPERA/DIST/L3_DIST-ANN-HLS/V1"

RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})


class QuotaCircuitBreakerError(RuntimeError):
    """Raised before a Google Earth Engine query exceeds the daily EECU-second project limit."""


class IngestionUpstreamError(RuntimeError):
    """Raised when an upstream STAC/COG/SAS service fails after exhausting retries."""


class TransientHTTPStatusError(RuntimeError):
    """Internal marker error carrying an HTTP status code for retry handling."""

    def __init__(self, status_code: int, message: str = "") -> None:
        self.status_code = status_code
        super().__init__(message or f"Transient HTTP status {status_code}")


def _extract_http_status(exc: BaseException) -> int | None:
    """Extract an HTTP status code from httpx, requests, pystac_client, or custom errors."""
    if isinstance(exc, TransientHTTPStatusError):
        return exc.status_code
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "status_code"):
        return int(resp.status_code)
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def _is_retryable_exception(exc: BaseException) -> bool:
    """Return True for HTTP 503/504 (and 429/502) or transient transport timeouts."""
    status = _extract_http_status(exc)
    if status is not None:
        return status in RETRYABLE_HTTP_STATUS_CODES
    return isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, TimeoutError, ConnectionError))


def retry_with_backoff[T](
    func: Callable[[], T],
    *,
    max_retries: int = 4,
    base_delay_s: float = 0.5,
    max_delay_s: float = 16.0,
    sleep_fn: Callable[[float], None] | None = None,
    rng: random.Random | None = None,
) -> T:
    """Execute a synchronous callable with exponential backoff + full jitter on 503/504 errors."""
    import time

    sleeper = sleep_fn or time.sleep
    rand = rng or random
    attempt = 0
    while True:
        try:
            return func()
        except Exception as exc:
            if not _is_retryable_exception(exc) or attempt >= max_retries:
                raise
            cap = min(max_delay_s, base_delay_s * (2**attempt))
            delay = rand.uniform(0.0, cap)
            logger.warning(
                "Transient upstream error (%s); retry %d/%d after %.3fs",
                exc,
                attempt + 1,
                max_retries,
                delay,
            )
            sleeper(delay)
            attempt += 1


async def async_retry_with_backoff[T](
    coro_factory: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 4,
    base_delay_s: float = 0.5,
    max_delay_s: float = 16.0,
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    rng: random.Random | None = None,
) -> T:
    """Execute an async callable factory with exponential backoff + full jitter on 503/504."""
    sleeper = sleep_fn or asyncio.sleep
    rand = rng or random
    attempt = 0
    while True:
        try:
            return await coro_factory()
        except Exception as exc:
            if not _is_retryable_exception(exc) or attempt >= max_retries:
                raise
            cap = min(max_delay_s, base_delay_s * (2**attempt))
            delay = rand.uniform(0.0, cap)
            logger.warning(
                "Transient async upstream error (%s); retry %d/%d after %.3fs",
                exc,
                attempt + 1,
                max_retries,
                delay,
            )
            await sleeper(delay)
            attempt += 1


def parse_azure_blob_url(url: str) -> tuple[str, str, str] | None:
    """Parse ``https://{account}.blob.core.windows.net/{container}/{blob_path}``.

    Returns ``(account_name, container_name, blob_path)`` or ``None`` if not an Azure blob URL.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if not host.endswith(".blob.core.windows.net"):
        return None
    account_name = host.split(".")[0]
    parts = parsed.path.lstrip("/").split("/", 1)
    if len(parts) < 2 or not parts[0]:
        return None
    return account_name, parts[0], parts[1]


class ContainerSASTokenManager:
    """Container-level SAS token cache for Microsoft Planetary Computer.

    Fetches SAS tokens at the ``(account_name, container_name)`` level via
    ``planetary_computer.sas.get_token`` (never per-blob signing) and caches them
    until close to expiration.
    """

    def __init__(
        self,
        *,
        token_fetcher: Callable[[str, str], pc_sas.SASToken] | None = None,
        expiry_buffer: timedelta = timedelta(minutes=5),
        max_retries: int = 4,
        base_delay_s: float = 0.5,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._token_fetcher = token_fetcher or pc_sas.get_token
        self._expiry_buffer = expiry_buffer
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._sleep_fn = sleep_fn
        self._cache: dict[tuple[str, str], pc_sas.SASToken] = {}
        self._lock = threading.Lock()
        self.sas_fetch_count: int = 0

    def get_container_token(self, account_name: str, container_name: str) -> pc_sas.SASToken:
        """Return a valid cached container-level SAS token, refreshing only when expired."""
        key = (account_name, container_name)
        now = datetime.now(UTC)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                expiry = cached.expiry
                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=UTC)
                if expiry - now > self._expiry_buffer:
                    return cached

            token = retry_with_backoff(
                lambda: self._token_fetcher(account_name, container_name),
                max_retries=self._max_retries,
                base_delay_s=self._base_delay_s,
                sleep_fn=self._sleep_fn,
            )
            self._cache[key] = token
            self.sas_fetch_count += 1
            return token

    def sign_blob_url_with_container_sas(self, url: str) -> str:
        """Append the cached container-level SAS token to an Azure blob URL."""
        parsed_azure = parse_azure_blob_url(url)
        if parsed_azure is None:
            return url
        account_name, container_name, _ = parsed_azure
        sas_token = self.get_container_token(account_name, container_name)
        parsed = urlparse(url)
        existing_qs = parse_qs(parsed.query, keep_blank_values=True)
        token_qs = parse_qs(sas_token.token.lstrip("?"), keep_blank_values=True)
        merged = {**existing_qs, **token_qs}
        new_query = urlencode(merged, doseq=True)
        return urlunparse(parsed._replace(query=new_query))


class PlanetaryComputerClient:
    """Headless STAC client for Microsoft Planetary Computer with container-level SAS."""

    def __init__(
        self,
        *,
        stac_url: str = PLANETARY_COMPUTER_STAC_URL,
        sas_manager: ContainerSASTokenManager | None = None,
        client_factory: Callable[[str], pystac_client.Client] | None = None,
        max_retries: int = 4,
        base_delay_s: float = 0.5,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.stac_url = stac_url
        self.sas_manager = sas_manager or ContainerSASTokenManager(
            max_retries=max_retries,
            base_delay_s=base_delay_s,
            sleep_fn=sleep_fn,
        )
        self._client_factory = client_factory or (lambda url: pystac_client.Client.open(url))
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._sleep_fn = sleep_fn
        self._client: pystac_client.Client | None = None

    def _get_client(self) -> pystac_client.Client:
        if self._client is None:
            # Open without per-item/per-blob sign_inplace; we apply container-level SAS explicitly.
            self._client = retry_with_backoff(
                lambda: self._client_factory(self.stac_url),
                max_retries=self._max_retries,
                base_delay_s=self._base_delay_s,
                sleep_fn=self._sleep_fn,
            )
        return self._client

    def search_items(
        self,
        *,
        collection: str,
        bbox: tuple[float, float, float, float],
        time_window: TimeWindow,
        query: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> list[pystac.Item]:
        """Search Planetary Computer STAC with jittered exponential backoff on 503/504."""
        dt_str = (
            f"{time_window.start.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}/"
            f"{time_window.end.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        )

        def _do_search() -> list[pystac.Item]:
            client = self._get_client()
            search = client.search(
                collections=[collection],
                bbox=list(bbox),
                datetime=dt_str,
                query=query,
                max_items=limit,
            )
            return list(search.items())

        return retry_with_backoff(
            _do_search,
            max_retries=self._max_retries,
            base_delay_s=self._base_delay_s,
            sleep_fn=self._sleep_fn,
        )

    def resolve_asset_hrefs(
        self,
        item: pystac.Item,
        asset_keys: Sequence[str],
    ) -> dict[str, str]:
        """Resolve asset HREFs using container-level SAS caching (never per-blob signing)."""
        resolved: dict[str, str] = {}
        for key in asset_keys:
            if key not in item.assets:
                raise KeyError(
                    f"Required asset {key!r} missing from STAC item {item.id!r} "
                    f"(available: {sorted(item.assets.keys())})"
                )
            href = item.assets[key].href
            resolved[key] = self.sas_manager.sign_blob_url_with_container_sas(href)
        return resolved


class CDSEStacClient:
    """Copernicus Data Space Ecosystem (CDSE) STAC client.

    Explicitly passes ``"fields": {"exclude": ["assets", "links"]}`` on
    ``sentinel-2-l2a`` search requests to bypass the March 2026 ``limit=200``
    pagination cap and unlock ``limit=1000``.
    """

    CDSE_ASSET_ALIASES: ClassVar[dict[str, tuple[str, ...]]] = {
        "B02": ("B02", "B02_10m"),
        "B03": ("B03", "B03_10m"),
        "B04": ("B04", "B04_10m"),
        "B08": ("B08", "B08_10m"),
        "B11": ("B11", "B11_20m"),
        "B12": ("B12", "B12_20m"),
        "SCL": ("SCL", "SCL_20m"),
    }

    def __init__(
        self,
        *,
        stac_url: str = CDSE_STAC_URL,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 4,
        base_delay_s: float = 0.5,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.stac_url = stac_url.rstrip("/")
        self._external_client = http_client
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._sleep_fn = sleep_fn

    def build_search_payload(
        self,
        *,
        bbox: tuple[float, float, float, float],
        time_window: TimeWindow,
        collection: str = "sentinel-2-l2a",
        limit: int = 1000,
        max_cloud_cover: float | None = None,
    ) -> dict[str, Any]:
        """Build a CDSE STAC search payload unlocking ``limit=1000`` for sentinel-2-l2a."""
        if limit < 1 or limit > 1000:
            raise ValueError(f"CDSE STAC limit must be in [1, 1000], got {limit}.")
        dt_str = (
            f"{time_window.start.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}/"
            f"{time_window.end.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        )
        payload: dict[str, Any] = {
            "collections": [collection],
            "bbox": [float(v) for v in bbox],
            "datetime": dt_str,
            "limit": limit,
            "fields": {"exclude": ["assets", "links"]},
        }
        if max_cloud_cover is not None:
            payload["filter"] = {
                "op": "<=",
                "args": [{"property": "eo:cloud_cover"}, float(max_cloud_cover)],
            }
            payload["filter-lang"] = "cql2-json"
        return payload

    async def search_sentinel2_l2a(
        self,
        *,
        bbox: tuple[float, float, float, float],
        time_window: TimeWindow,
        limit: int = 1000,
        max_cloud_cover: float | None = None,
    ) -> list[dict[str, Any]]:
        """Query CDSE ``sentinel-2-l2a`` with ``limit=1000`` and excluded heavy fields."""
        payload = self.build_search_payload(
            bbox=bbox,
            time_window=time_window,
            collection="sentinel-2-l2a",
            limit=limit,
            max_cloud_cover=max_cloud_cover,
        )
        # Defensive guard: never allow sentinel-2-l2a limit > 200 without fields exclusion
        if payload["limit"] > 200 and payload.get("fields", {}).get("exclude") != ["assets", "links"]:
            raise ValueError("CDSE sentinel-2-l2a limit > 200 requires excluding assets and links.")

        async def _post_search() -> list[dict[str, Any]]:
            owns_client = self._external_client is None
            client = self._external_client or httpx.AsyncClient(timeout=30.0)
            try:
                resp = await client.post(f"{self.stac_url}/search", json=payload)
                if resp.status_code in RETRYABLE_HTTP_STATUS_CODES:
                    raise TransientHTTPStatusError(resp.status_code, resp.text)
                resp.raise_for_status()
                body = resp.json()
                return list(body.get("features", []))
            finally:
                if owns_client:
                    await client.aclose()

        return await async_retry_with_backoff(
            _post_search,
            max_retries=self._max_retries,
            base_delay_s=self._base_delay_s,
            sleep_fn=self._sleep_fn,
        )

    async def fetch_item(self, item_id: str, collection: str = "sentinel-2-l2a") -> pystac.Item:
        """Hydrate full STAC Item assets for a selected lightweight search result."""

        async def _get_item() -> pystac.Item:
            owns_client = self._external_client is None
            client = self._external_client or httpx.AsyncClient(timeout=30.0)
            try:
                resp = await client.get(f"{self.stac_url}/collections/{collection}/items/{item_id}")
                if resp.status_code in RETRYABLE_HTTP_STATUS_CODES:
                    raise TransientHTTPStatusError(resp.status_code, resp.text)
                resp.raise_for_status()
                return pystac.Item.from_dict(resp.json())
            finally:
                if owns_client:
                    await client.aclose()

        return await async_retry_with_backoff(
            _get_item,
            max_retries=self._max_retries,
            base_delay_s=self._base_delay_s,
            sleep_fn=self._sleep_fn,
        )

    @classmethod
    def resolve_band_hrefs(cls, item: pystac.Item, bands: Sequence[str] = OPTICAL_BANDS) -> dict[str, str]:
        """Resolve CDSE Sentinel-2 L2A asset HREFs supporting both plain and resolution-suffixed keys."""
        resolved: dict[str, str] = {}
        for band in bands:
            candidates = cls.CDSE_ASSET_ALIASES.get(band, (band,))
            matched = next((item.assets[c].href for c in candidates if c in item.assets), None)
            if matched is None:
                raise KeyError(
                    f"CDSE item {item.id!r} missing band {band!r}; available={sorted(item.assets.keys())}"
                )
            resolved[band] = matched
        return resolved


def _open_obstore_and_path(
    uri: str,
    sas_manager: ContainerSASTokenManager | None = None,
) -> tuple[ObjectStore, str]:
    """Instantiate an ``obstore`` ObjectStore and relative key path for a COG URI."""
    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()

    if scheme in ("", "file"):
        fs_path = parsed.path if scheme == "file" else uri
        resolved = Path(fs_path).resolve()
        return LocalStore("/"), str(resolved).lstrip("/")

    if scheme == "s3":
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        return S3Store(bucket=bucket, skip_signature=True), key

    if scheme in ("http", "https"):
        azure_parts = parse_azure_blob_url(uri)
        if azure_parts is not None:
            account_name, container_name, blob_path = azure_parts
            sas_query = parsed.query
            if not sas_query and sas_manager is not None:
                sas_query = sas_manager.get_container_token(account_name, container_name).token
            if sas_query:
                store = AzureStore(
                    container_name=container_name,
                    account_name=account_name,
                    sas_key=sas_query.lstrip("?"),
                )
                return store, blob_path

        base_url = f"{parsed.scheme}://{parsed.netloc}"
        rel_path = parsed.path.lstrip("/")
        if parsed.query:
            rel_path = f"{rel_path}?{parsed.query}"
        return HTTPStore(base_url), rel_path

    raise ValueError(f"Unsupported COG URI scheme {scheme!r} for {uri!r}")


def _transforms_grid_aligned(
    src_crs: CRS | None,
    src_transform: Affine,
    target_crs: CRS,
    target_transform: Affine,
    tol: float = 1e-5,
) -> bool:
    """Return True if source and target grids share CRS, scale, rotation, and pixel phase."""
    if src_crs is None or src_crs != target_crs:
        return False
    if not (math.isclose(src_transform.b, 0.0, abs_tol=tol) and math.isclose(src_transform.d, 0.0, abs_tol=tol)):
        return False
    if not (
        math.isclose(src_transform.a, target_transform.a, rel_tol=tol, abs_tol=tol)
        and math.isclose(src_transform.e, target_transform.e, rel_tol=tol, abs_tol=tol)
    ):
        return False
    col_shift = (target_transform.c - src_transform.c) / src_transform.a
    row_shift = (target_transform.f - src_transform.f) / src_transform.e
    return (
        abs(col_shift - round(col_shift)) <= tol
        and abs(row_shift - round(row_shift)) <= tol
    )


class COGStreamReader:
    """Headless, disk-light COG reader using ``async_geotiff``, ``obstore``, and ``rasterio``."""

    def __init__(self, sas_manager: ContainerSASTokenManager | None = None) -> None:
        self.sas_manager = sas_manager

    async def read_aligned_chip(
        self,
        uri: str,
        *,
        target_crs: CRS,
        target_transform: Affine,
        chip_height: int = DEFAULT_CHIP_SIZE,
        chip_width: int = DEFAULT_CHIP_SIZE,
        resampling: Resampling = Resampling.bilinear,
        out_dtype: type[np.floating[Any] | np.integer[Any]] | np.dtype[Any] = np.float32,
        fill_value: float = 0.0,
    ) -> np.ndarray:
        """Stream only intersecting COG tiles and co-register onto the target grid.

        1. Opens the COG header asynchronously via ``async_geotiff.GeoTIFF.open(..., store=...)``.
        2. If the source grid already matches ``target_crs`` and ``target_transform`` pixel phase,
           reads the exact ``Window`` directly via ``await gtiff.read(window=...)``.
        3. Otherwise reads only the intersecting padded source window via ``async_geotiff``
           and reprojects/resamples onto the exact ``(chip_height, chip_width)`` target grid
           using ``rasterio.vrt.WarpedVRT`` in memory.
        """
        store, rel_path = _open_obstore_and_path(uri, sas_manager=self.sas_manager)
        gtiff = await GeoTIFF.open(rel_path, store=store)

        src_crs = gtiff.crs
        src_transform = gtiff.transform
        src_nodata = gtiff.nodata

        # Fast path: 1:1 grid-aligned window read directly from async_geotiff
        if _transforms_grid_aligned(src_crs, src_transform, target_crs, target_transform):
            col_off = round((target_transform.c - src_transform.c) / src_transform.a)
            row_off = round((target_transform.f - src_transform.f) / src_transform.e)
            if (
                col_off >= 0
                and row_off >= 0
                and col_off + chip_width <= gtiff.width
                and row_off + chip_height <= gtiff.height
            ):
                window = Window(col_off=col_off, row_off=row_off, width=chip_width, height=chip_height)
                raster_arr = await gtiff.read(window=window)
                band_data = raster_arr.data[0].astype(out_dtype, copy=False)
                if src_nodata is not None and not np.isnan(src_nodata):
                    band_data = np.where(band_data == src_nodata, fill_value, band_data)
                return band_data.astype(out_dtype, copy=False)

        # Reprojection / resampling path (e.g., 20m bands B11/B12/SCL or Sentinel-1 SAR)
        if src_crs is None:
            raise ValueError(f"COG {uri!r} has no embedded CRS.")

        target_left = target_transform.c
        target_top = target_transform.f
        target_right = target_left + chip_width * target_transform.a
        target_bottom = target_top + chip_height * target_transform.e

        to_src = Transformer.from_crs(target_crs, src_crs, always_xy=True)
        src_left, src_bottom, src_right, src_top = to_src.transform_bounds(
            min(target_left, target_right),
            min(target_bottom, target_top),
            max(target_left, target_right),
            max(target_bottom, target_top),
            densify_pts=21,
        )

        inv_src = ~src_transform
        corners = [
            inv_src @ (src_left, src_top),
            inv_src @ (src_right, src_top),
            inv_src @ (src_left, src_bottom),
            inv_src @ (src_right, src_bottom),
        ]
        cols = [c for c, _ in corners]
        rows = [r for _, r in corners]

        pad_px = 4
        c0 = max(0, math.floor(min(cols)) - pad_px)
        r0 = max(0, math.floor(min(rows)) - pad_px)
        c1 = min(gtiff.width, math.ceil(max(cols)) + pad_px)
        r1 = min(gtiff.height, math.ceil(max(rows)) + pad_px)

        if c1 <= c0 or r1 <= r0:
            return np.full((chip_height, chip_width), fill_value, dtype=out_dtype)

        src_window = Window(col_off=c0, row_off=r0, width=c1 - c0, height=r1 - r0)
        raster_arr = await gtiff.read(window=src_window)
        src_band = raster_arr.data[0]
        win_transform = raster_arr.transform

        return _warp_window_to_target(
            src_band=src_band,
            src_crs=src_crs,
            src_transform=win_transform,
            src_nodata=src_nodata,
            target_crs=target_crs,
            target_transform=target_transform,
            chip_height=chip_height,
            chip_width=chip_width,
            resampling=resampling,
            out_dtype=out_dtype,
            fill_value=fill_value,
        )


def _warp_window_to_target(
    *,
    src_band: np.ndarray,
    src_crs: CRS,
    src_transform: Affine,
    src_nodata: float | None,
    target_crs: CRS,
    target_transform: Affine,
    chip_height: int,
    chip_width: int,
    resampling: Resampling,
    out_dtype: type[np.floating[Any] | np.integer[Any]] | np.dtype[Any],
    fill_value: float,
) -> np.ndarray:
    """Warp an in-memory source window onto the exact target affine grid via WarpedVRT."""
    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=src_band.shape[0],
            width=src_band.shape[1],
            count=1,
            dtype=src_band.dtype,
            crs=src_crs.to_wkt(),
            transform=src_transform,
            nodata=src_nodata,
        ) as dst_ds:
            dst_ds.write(src_band, 1)

        with (
            memfile.open(driver="GTiff") as src_ds,
            WarpedVRT(
                src_ds,
                crs=target_crs.to_wkt(),
                transform=target_transform,
                width=chip_width,
                height=chip_height,
                resampling=resampling,
                src_nodata=src_nodata,
                nodata=fill_value,
            ) as vrt,
        ):
            warped = vrt.read(1)
            return warped.astype(out_dtype, copy=False)


def compute_plot_cloud_cover_pct(
    plot: PlotSubmission,
    scl_band: np.ndarray,
    target_transform: Affine,
    *,
    obscured_classes: Iterable[int] = SCL_OBSCURED_CLASSES,
) -> float:
    """Compute cloud/shadow/nodata percentage strictly over the plot footprint."""
    height, width = scl_band.shape
    plot_poly_utm = plot.get_effective_polygon_utm()
    footprint_mask = rasterio.features.rasterize(
        [(plot_poly_utm, 1)],
        out_shape=(height, width),
        transform=target_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    ).astype(bool)

    total_pixels = int(np.count_nonzero(footprint_mask))
    if total_pixels == 0:
        return 100.0

    scl_int = np.rint(scl_band).astype(np.int32)
    obscured = np.isin(scl_int, list(obscured_classes))
    obscured_in_plot = int(np.count_nonzero(obscured & footprint_mask))
    return round((100.0 * obscured_in_plot) / total_pixels, 4)


@dataclass
class EECUBudgetTracker:
    """Thread-safe local Google Earth Engine EECU-seconds budget circuit breaker."""

    daily_limit_eecu_sec: float = 3600.0
    used_eecu_sec: float = 0.0
    budget_date: date = field(default_factory=lambda: datetime.now(UTC).date())
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _reset_if_new_day(self) -> None:
        today = datetime.now(UTC).date()
        if today != self.budget_date:
            self.budget_date = today
            self.used_eecu_sec = 0.0

    @property
    def remaining_eecu_sec(self) -> float:
        with self._lock:
            self._reset_if_new_day()
            return max(0.0, self.daily_limit_eecu_sec - self.used_eecu_sec)

    def reserve(self, estimated_eecu_sec: float) -> None:
        """Reserve EECU-seconds before an EE call; raise QuotaCircuitBreakerError if exceeded."""
        if estimated_eecu_sec < 0:
            raise ValueError("estimated_eecu_sec must be non-negative.")
        with self._lock:
            self._reset_if_new_day()
            projected = self.used_eecu_sec + estimated_eecu_sec
            if projected > self.daily_limit_eecu_sec:
                raise QuotaCircuitBreakerError(
                    f"Earth Engine daily EECU budget circuit breaker tripped: "
                    f"used={self.used_eecu_sec:.2f}s + requested={estimated_eecu_sec:.2f}s "
                    f"> daily_limit={self.daily_limit_eecu_sec:.2f}s."
                )
            self.used_eecu_sec = projected

    def reconcile(self, estimated_eecu_sec: float, actual_eecu_sec: float) -> None:
        """Adjust reserved EECU-seconds with actual reported usage after query completion."""
        with self._lock:
            self._reset_if_new_day()
            self.used_eecu_sec = max(0.0, self.used_eecu_sec - estimated_eecu_sec + actual_eecu_sec)


_EE_INIT_LOCK = threading.Lock()
_INITIALIZED_EE_PROJECT: str | None = None


def resolve_gee_project_id(
    project_id: str | None = None,
    *,
    env_file: str | Path = ".env",
) -> str:
    """Resolve ``GEE_PROJECT_ID`` from explicit arg, process env, or ``.env`` file."""
    candidate = (project_id or "").strip()
    if candidate:
        return candidate

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_file, override=False)
    except ImportError:
        env_path = Path(env_file)
        if env_path.is_file():
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "GEE_PROJECT_ID":
                    os.environ.setdefault("GEE_PROJECT_ID", v.strip().strip('"').strip("'"))

    resolved = (os.environ.get("GEE_PROJECT_ID") or "").strip()
    if not resolved:
        raise ValueError(
            "GEE_PROJECT_ID is not configured. Set GEE_PROJECT_ID in .env or the environment "
            "before initializing Google Earth Engine."
        )
    return resolved


def diagnose_ee_init_error(exc: BaseException, project_id: str | None = None) -> str:
    """Return an actionable diagnostic fix for common Earth Engine initialization failures."""
    msg = str(exc)
    lowered = msg.lower()
    proj_label = project_id or "<GEE_PROJECT_ID>"

    if (
        "has not been used in project" in lowered
        or "it is disabled" in lowered
        or "service_disabled" in lowered
        or ("earthengine.googleapis.com" in lowered and "disabled" in lowered)
    ):
        return (
            f"Earth Engine API is disabled for project '{proj_label}'. "
            "Enable it in Google Cloud Console: APIs & Services -> Library -> Google Earth Engine API."
        )

    if (
        "not registered" in lowered
        or "noncommercial" in lowered
        or "code.earthengine.google.com/register" in lowered
        or ("project" in lowered and "register" in lowered)
    ):
        return (
            f"Cloud project '{proj_label}' is not registered for Earth Engine access. "
            "Register it for noncommercial access at https://code.earthengine.google.com/register."
        )

    if (
        "serviceusage.services.use" in lowered
        or "serviceusageconsumer" in lowered
        or "does not have required permission to use project" in lowered
    ):
        return (
            f"Active ADC/runtime identity lacks permission on project '{proj_label}' "
            "(missing roles/serviceusage.serviceUsageConsumer). Run `earthengine authenticate` "
            f"(and `earthengine set_project {proj_label}`) locally, set GOOGLE_APPLICATION_CREDENTIALS "
            f"to a service account key with Service Usage Consumer + Earth Engine access, or grant "
            f"roles/serviceusage.serviceUsageConsumer in IAM for '{proj_label}'."
        )

    if (
        "credentials" in lowered
        or "authenticate" in lowered
        or "please authorize" in lowered
        or "default credentials" in lowered
        or "refresherror" in lowered
    ):
        return (
            "Missing Earth Engine credentials in this environment. "
            "Run `earthengine authenticate` interactively (and `earthengine set_project "
            f"{proj_label}`), or set `GOOGLE_APPLICATION_CREDENTIALS` to a service account JSON key."
        )

    return f"Earth Engine initialization failed for project '{proj_label}': {msg}"


def initialize_earth_engine(
    project_id: str | None = None,
    *,
    ee_module: Any | None = None,
    env_file: str | Path = ".env",
) -> Any:
    """Initialize Earth Engine with explicit ``ee.Initialize(project=GEE_PROJECT_ID)``."""
    global _INITIALIZED_EE_PROJECT
    resolved_project = resolve_gee_project_id(project_id, env_file=env_file)

    if ee_module is None:
        import ee as imported_ee

        ee_mod = imported_ee
    else:
        ee_mod = ee_module

    with _EE_INIT_LOCK:
        if _INITIALIZED_EE_PROJECT == resolved_project and ee_module is None:
            return ee_mod
        try:
            ee_mod.Initialize(project=resolved_project)
        except Exception as exc:
            raise RuntimeError(diagnose_ee_init_error(exc, project_id=resolved_project)) from exc
        if ee_module is None:
            _INITIALIZED_EE_PROJECT = resolved_project
    return ee_mod


class EarthEngineBaselineFetcher:
    """Queries 2020 Global Forest Typology, Hansen GFC, and operational alert layers via ``ee``."""

    def __init__(
        self,
        *,
        budget_tracker: EECUBudgetTracker | None = None,
        ee_module: Any | None = None,
        gee_project_id: str | None = None,
        forest_typology_asset: str = EE_FOREST_TYPOLOGY_ASSET,
        hansen_gfc_asset: str = EE_HANSEN_GFC_ASSET,
        radd_asset: str = EE_RADD_ALERT_ASSET,
        glad_s2_asset: str = EE_GLAD_S2_ALERT_ASSET,
        opera_dist_asset: str = EE_OPERA_DIST_ASSET,
        estimated_cost_per_query_eecu: float = 2.0,
    ) -> None:
        self.budget_tracker = budget_tracker or EECUBudgetTracker()
        self._ee = ee_module
        self.gee_project_id = gee_project_id
        self.forest_typology_asset = forest_typology_asset
        self.hansen_gfc_asset = hansen_gfc_asset
        self.radd_asset = radd_asset
        self.glad_s2_asset = glad_s2_asset
        self.opera_dist_asset = opera_dist_asset
        self.estimated_cost_per_query_eecu = estimated_cost_per_query_eecu

    def _get_ee(self) -> Any:
        if self._ee is None:
            self._ee = initialize_earth_engine(self.gee_project_id)
        return self._ee

    def _execute_ee_info(self, ee_obj: Any, estimated_eecu_sec: float | None = None) -> Any:
        """Reserve EECU budget before executing ``.getInfo()`` on an Earth Engine object."""
        cost = self.estimated_cost_per_query_eecu if estimated_eecu_sec is None else estimated_eecu_sec
        self.budget_tracker.reserve(cost)
        return ee_obj.getInfo()

    def fetch_baseline_and_alerts(
        self,
        plot: PlotSubmission,
        *,
        t2_window: TimeWindow | None = None,
    ) -> BaselineAndAlertSummary:
        """Fetch Forest Typology 2020, Hansen GFC, and RADD/GLAD-S2/OPERA DIST-ALERT layers."""
        ee = self._get_ee()
        effective_geojson = plot.to_effective_geojson()
        ee_geom = ee.Geometry.Polygon(effective_geojson["coordinates"])
        start_used = self.budget_tracker.used_eecu_sec

        # 1. 2020 Global Forest Typology (10 m natural forest vs. planted/tree crop mask)
        typology_col = ee.ImageCollection(self.forest_typology_asset).filterBounds(ee_geom)
        typology_img = typology_col.mosaic().select([0], ["classification"])
        typology_stats: dict[str, Any] = (
            self._execute_ee_info(
                typology_img.reduceRegion(
                    reducer=ee.Reducer.frequencyHistogram(),
                    geometry=ee_geom,
                    scale=10,
                    maxPixels=1_000_000,
                )
            )
            or {}
        )
        raw_hist = typology_stats.get("classification", {}) or {}
        total_typ_px = sum(float(v) for v in raw_hist.values()) or 1.0
        class_fractions = {str(k): round((100.0 * float(v)) / total_typ_px, 4) for k, v in raw_hist.items()}
        natural_pct = round(sum(class_fractions.get(c, 0.0) for c in ("1", "2")), 4)
        planted_pct = round(sum(class_fractions.get(c, 0.0) for c in ("3", "4", "5")), 4)
        other_pct = round(max(0.0, 100.0 - natural_pct - planted_pct), 4)

        forest_typology = ForestTypologySummary(
            asset_id=self.forest_typology_asset,
            natural_forest_pct=min(100.0, natural_pct),
            planted_or_crop_pct=min(100.0, planted_pct),
            other_land_pct=min(100.0, other_pct),
            class_fractions=class_fractions,
        )

        # 2. Hansen Global Forest Change (treecover2000 + lossyear)
        hansen_img = ee.Image(self.hansen_gfc_asset).select(["treecover2000", "lossyear"])
        tc_stats: dict[str, Any] = (
            self._execute_ee_info(
                hansen_img.select("treecover2000").reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geom,
                    scale=30,
                    maxPixels=1_000_000,
                )
            )
            or {}
        )
        loss_stats: dict[str, Any] = (
            self._execute_ee_info(
                hansen_img.select("lossyear").reduceRegion(
                    reducer=ee.Reducer.frequencyHistogram(),
                    geometry=ee_geom,
                    scale=30,
                    maxPixels=1_000_000,
                )
            )
            or {}
        )
        loss_hist_raw = loss_stats.get("lossyear", {}) or {}
        total_hansen_px = sum(float(v) for v in loss_hist_raw.values()) or 1.0
        lossyear_counts = {
            int(float(k)): round(float(v))
            for k, v in loss_hist_raw.items()
            if int(float(k)) > 0
        }
        loss_pixels = sum(lossyear_counts.values())
        hansen_gfc = HansenGFCSummary(
            asset_id=self.hansen_gfc_asset,
            treecover2000_mean_pct=min(100.0, max(0.0, float(tc_stats.get("treecover2000") or 0.0))),
            loss_pixel_pct=min(100.0, round((100.0 * loss_pixels) / total_hansen_px, 4)),
            lossyear_counts=lossyear_counts,
        )

        # 3. Operational Alert Intersections (RADD, GLAD-S2, OPERA DIST-ALERT / LDACS)
        radd_img = ee.ImageCollection(self.radd_asset).filterBounds(ee_geom).mosaic()
        radd_res = (
            self._execute_ee_info(
                radd_img.select("Alert").gte(2).reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=ee_geom,
                    scale=10,
                    maxPixels=1_000_000,
                )
            )
            or {}
        )
        radd_px = round(float(radd_res.get("Alert") or 0))

        glad_img = ee.ImageCollection(self.glad_s2_asset).filterBounds(ee_geom).mosaic()
        glad_res = (
            self._execute_ee_info(
                glad_img.select("alert").gte(1).reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=ee_geom,
                    scale=10,
                    maxPixels=1_000_000,
                )
            )
            or {}
        )
        glad_px = round(float(glad_res.get("alert") or 0))

        opera_col = ee.ImageCollection(self.opera_dist_asset).filterBounds(ee_geom)
        if t2_window is not None:
            opera_col = opera_col.filterDate(
                t2_window.start.strftime("%Y-%m-%d"),
                t2_window.end.strftime("%Y-%m-%d"),
            )
        opera_img = opera_col.mosaic()
        opera_res = (
            self._execute_ee_info(
                opera_img.select("VEG_DIST_STATUS").gte(1).reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=ee_geom,
                    scale=30,
                    maxPixels=1_000_000,
                )
            )
            or {}
        )
        opera_px = round(float(opera_res.get("VEG_DIST_STATUS") or 0))

        alerts = OperationalAlertSummary(
            radd_alert_detected=radd_px > 0,
            radd_alert_pixel_count=max(0, radd_px),
            glad_s2_alert_detected=glad_px > 0,
            glad_s2_alert_pixel_count=max(0, glad_px),
            opera_dist_alert_detected=opera_px > 0,
            opera_dist_pixel_count=max(0, opera_px),
            latest_alert_date=(
                t2_window.end.strftime("%Y-%m-%d")
                if t2_window is not None and (radd_px > 0 or glad_px > 0 or opera_px > 0)
                else None
            ),
        )

        consumed = max(0.0, self.budget_tracker.used_eecu_sec - start_used)
        return BaselineAndAlertSummary(
            forest_typology_2020=forest_typology,
            hansen_gfc=hansen_gfc,
            operational_alerts=alerts,
            eecu_seconds_consumed=consumed,
        )


def _select_lowest_cloud_pc_item(items: Sequence[pystac.Item]) -> pystac.Item:
    """Deterministically pick the item with lowest eo:cloud_cover, breaking ties by ID."""
    if not items:
        raise IngestionUpstreamError("No Planetary Computer STAC items matched query.")
    return min(
        items,
        key=lambda it: (float(it.properties.get("eo:cloud_cover", 100.0)), it.id),
    )


def _select_latest_sar_item(items: Sequence[pystac.Item]) -> pystac.Item:
    """Deterministically pick the most recent Sentinel-1 RTC item, breaking ties by ID."""
    if not items:
        raise IngestionUpstreamError("No Sentinel-1 RTC STAC items matched query.")
    return max(
        items,
        key=lambda it: (str(it.properties.get("datetime", "")), it.id),
    )


class SpatialIngestionPipeline:
    """Deterministic orchestrator building co-registered ``AlignedChipBundle`` objects."""

    def __init__(
        self,
        *,
        pc_client: PlanetaryComputerClient | None = None,
        cdse_client: CDSEStacClient | None = None,
        cog_reader: COGStreamReader | None = None,
        ee_fetcher: EarthEngineBaselineFetcher | None = None,
        chip_size: int = DEFAULT_CHIP_SIZE,
        resolution_m: float = DEFAULT_RESOLUTION_M,
    ) -> None:
        self.pc_client = pc_client or PlanetaryComputerClient()
        self.cdse_client = cdse_client or CDSEStacClient()
        self.cog_reader = cog_reader or COGStreamReader(sas_manager=self.pc_client.sas_manager)
        self.ee_fetcher = ee_fetcher
        self.chip_size = chip_size
        self.resolution_m = resolution_m

    async def _fetch_optical_stack(
        self,
        band_hrefs: Mapping[str, str],
        *,
        target_crs: CRS,
        target_transform: Affine,
    ) -> np.ndarray:
        """Stream all 7 Sentinel-2 L2A bands concurrently onto the identical 256x256 grid."""
        tasks = [
            self.cog_reader.read_aligned_chip(
                band_hrefs[band],
                target_crs=target_crs,
                target_transform=target_transform,
                chip_height=self.chip_size,
                chip_width=self.chip_size,
                resampling=Resampling.nearest if band == "SCL" else Resampling.bilinear,
                out_dtype=np.float32,
                fill_value=0.0,
            )
            for band in OPTICAL_BANDS
        ]
        bands = await asyncio.gather(*tasks)
        return np.stack(bands, axis=0).astype(np.float32, copy=False)

    async def _fetch_sar_stack(
        self,
        band_hrefs: Mapping[str, str],
        *,
        target_crs: CRS,
        target_transform: Affine,
    ) -> np.ndarray:
        """Stream Sentinel-1 RTC VV and VH bands concurrently onto the identical 256x256 grid."""
        tasks = [
            self.cog_reader.read_aligned_chip(
                band_hrefs[band],
                target_crs=target_crs,
                target_transform=target_transform,
                chip_height=self.chip_size,
                chip_width=self.chip_size,
                resampling=Resampling.bilinear,
                out_dtype=np.float32,
                fill_value=np.nan,
            )
            for band in SAR_BANDS
        ]
        bands = await asyncio.gather(*tasks)
        return np.stack(bands, axis=0).astype(np.float32, copy=False)

    @staticmethod
    def _parse_item_dt(item: pystac.Item) -> datetime:
        if item.datetime is not None:
            return item.datetime if item.datetime.tzinfo else item.datetime.replace(tzinfo=UTC)
        raw = item.properties.get("datetime")
        if isinstance(raw, str):
            dt = datetime.fromisoformat(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        return datetime.now(UTC)

    async def ingest_from_stac_items(
        self,
        plot: PlotSubmission,
        *,
        t1_optical_item: pystac.Item,
        t2_optical_item: pystac.Item,
        t1_sar_item: pystac.Item | None = None,
        t2_sar_item: pystac.Item | None = None,
        optical_provider: str = "planetary_computer",
        t2_window: TimeWindow | None = None,
        include_ee_baseline: bool = True,
    ) -> AlignedChipBundle:
        """Ingest and co-register explicit STAC items onto a single 256x256 10 m UTM grid."""
        target_crs, target_transform = plot.compute_chip_grid(
            chip_size=self.chip_size,
            resolution_m=self.resolution_m,
        )

        if optical_provider == "cdse":
            t1_opt_hrefs = self.cdse_client.resolve_band_hrefs(t1_optical_item, OPTICAL_BANDS)
            t2_opt_hrefs = self.cdse_client.resolve_band_hrefs(t2_optical_item, OPTICAL_BANDS)
            container_sas_used = False
            cdse_excluded = ["assets", "links"]
        else:
            t1_opt_hrefs = self.pc_client.resolve_asset_hrefs(t1_optical_item, OPTICAL_BANDS)
            t2_opt_hrefs = self.pc_client.resolve_asset_hrefs(t2_optical_item, OPTICAL_BANDS)
            container_sas_used = True
            cdse_excluded = []

        t1_sar_hrefs = (
            self.pc_client.resolve_asset_hrefs(t1_sar_item, SAR_BANDS)
            if t1_sar_item is not None
            else None
        )
        t2_sar_hrefs = (
            self.pc_client.resolve_asset_hrefs(t2_sar_item, SAR_BANDS)
            if t2_sar_item is not None
            else None
        )

        coros: list[Awaitable[np.ndarray]] = [
            self._fetch_optical_stack(t1_opt_hrefs, target_crs=target_crs, target_transform=target_transform),
            self._fetch_optical_stack(t2_opt_hrefs, target_crs=target_crs, target_transform=target_transform),
        ]
        if t1_sar_hrefs is not None:
            coros.append(
                self._fetch_sar_stack(t1_sar_hrefs, target_crs=target_crs, target_transform=target_transform)
            )
        if t2_sar_hrefs is not None:
            coros.append(
                self._fetch_sar_stack(t2_sar_hrefs, target_crs=target_crs, target_transform=target_transform)
            )

        arrays = await asyncio.gather(*coros)
        t1_optical = arrays[0]
        t2_optical = arrays[1]
        idx = 2
        t1_sar = arrays[idx] if t1_sar_hrefs is not None else None
        if t1_sar_hrefs is not None:
            idx += 1
        t2_sar = arrays[idx] if t2_sar_hrefs is not None else None

        scl_idx = OPTICAL_BANDS.index("SCL")
        t1_cloud_pct = compute_plot_cloud_cover_pct(plot, t1_optical[scl_idx], target_transform)
        t2_cloud_pct = compute_plot_cloud_cover_pct(plot, t2_optical[scl_idx], target_transform)
        cloud_cover_pct = max(t1_cloud_pct, t2_cloud_pct)
        requires_sar_fallback = cloud_cover_pct > CLOUD_FALLBACK_THRESHOLD_PCT

        baseline_summary: BaselineAndAlertSummary | None = None
        if include_ee_baseline and self.ee_fetcher is not None:
            baseline_summary = self.ee_fetcher.fetch_baseline_and_alerts(plot, t2_window=t2_window)

        provenance = DatasetProvenance(
            t1_optical_scene=SourceSceneMetadata(
                provider=optical_provider,  # type: ignore[arg-type]
                collection=t1_optical_item.collection_id or "sentinel-2-l2a",
                item_id=t1_optical_item.id,
                acquisition_datetime=self._parse_item_dt(t1_optical_item),
                scene_cloud_cover=t1_optical_item.properties.get("eo:cloud_cover"),
                assets_used=dict(t1_opt_hrefs),
                container_sas_used=container_sas_used,
                cdse_fields_excluded=cdse_excluded,
            ),
            t2_optical_scene=SourceSceneMetadata(
                provider=optical_provider,  # type: ignore[arg-type]
                collection=t2_optical_item.collection_id or "sentinel-2-l2a",
                item_id=t2_optical_item.id,
                acquisition_datetime=self._parse_item_dt(t2_optical_item),
                scene_cloud_cover=t2_optical_item.properties.get("eo:cloud_cover"),
                assets_used=dict(t2_opt_hrefs),
                container_sas_used=container_sas_used,
                cdse_fields_excluded=cdse_excluded,
            ),
            t1_sar_scene=(
                SourceSceneMetadata(
                    provider="planetary_computer",
                    collection=t1_sar_item.collection_id or "sentinel-1-rtc",
                    item_id=t1_sar_item.id,
                    acquisition_datetime=self._parse_item_dt(t1_sar_item),
                    assets_used=dict(t1_sar_hrefs or {}),
                    container_sas_used=True,
                )
                if t1_sar_item is not None
                else None
            ),
            t2_sar_scene=(
                SourceSceneMetadata(
                    provider="planetary_computer",
                    collection=t2_sar_item.collection_id or "sentinel-1-rtc",
                    item_id=t2_sar_item.id,
                    acquisition_datetime=self._parse_item_dt(t2_sar_item),
                    assets_used=dict(t2_sar_hrefs or {}),
                    container_sas_used=True,
                )
                if t2_sar_item is not None
                else None
            ),
            baseline_and_alerts=baseline_summary,
        )

        return AlignedChipBundle(
            plot_id=plot.plot_id,
            t1_optical=t1_optical,
            t2_optical=t2_optical,
            t1_sar=t1_sar,
            t2_sar=t2_sar,
            affine_transform=(
                target_transform.a,
                target_transform.b,
                target_transform.c,
                target_transform.d,
                target_transform.e,
                target_transform.f,
            ),
            crs=f"EPSG:{target_crs.to_epsg()}",
            chip_height=self.chip_size,
            chip_width=self.chip_size,
            resolution_m=self.resolution_m,
            t1_cloud_cover_pct=t1_cloud_pct,
            t2_cloud_cover_pct=t2_cloud_pct,
            cloud_cover_pct=cloud_cover_pct,
            requires_sar_fallback=requires_sar_fallback,
            provenance=provenance,
        )

    async def ingest_plot(
        self,
        plot: PlotSubmission,
        *,
        t1_window: TimeWindow,
        t2_window: TimeWindow,
        prefer_cdse_optical: bool = False,
        include_ee_baseline: bool = True,
    ) -> AlignedChipBundle:
        """Full end-to-end cloud-native STAC search, COG streaming, and EE baseline ingestion."""
        poly_wgs84 = plot.get_effective_polygon_wgs84()
        bbox = tuple(float(v) for v in poly_wgs84.bounds)
        bbox4: tuple[float, float, float, float] = (bbox[0], bbox[1], bbox[2], bbox[3])

        if prefer_cdse_optical:
            t1_features = await self.cdse_client.search_sentinel2_l2a(bbox=bbox4, time_window=t1_window)
            t2_features = await self.cdse_client.search_sentinel2_l2a(bbox=bbox4, time_window=t2_window)
            if not t1_features or not t2_features:
                raise IngestionUpstreamError("CDSE STAC returned no sentinel-2-l2a items.")
            t1_best = min(
                t1_features,
                key=lambda f: (float(f.get("properties", {}).get("eo:cloud_cover", 100.0)), f["id"]),
            )
            t2_best = min(
                t2_features,
                key=lambda f: (float(f.get("properties", {}).get("eo:cloud_cover", 100.0)), f["id"]),
            )
            t1_opt_item, t2_opt_item = await asyncio.gather(
                self.cdse_client.fetch_item(t1_best["id"]),
                self.cdse_client.fetch_item(t2_best["id"]),
            )
            optical_provider = "cdse"
        else:
            t1_items = self.pc_client.search_items(
                collection="sentinel-2-l2a",
                bbox=bbox4,
                time_window=t1_window,
            )
            t2_items = self.pc_client.search_items(
                collection="sentinel-2-l2a",
                bbox=bbox4,
                time_window=t2_window,
            )
            t1_opt_item = _select_lowest_cloud_pc_item(t1_items)
            t2_opt_item = _select_lowest_cloud_pc_item(t2_items)
            optical_provider = "planetary_computer"

        t1_sar_items = self.pc_client.search_items(
            collection="sentinel-1-rtc",
            bbox=bbox4,
            time_window=t1_window,
        )
        t2_sar_items = self.pc_client.search_items(
            collection="sentinel-1-rtc",
            bbox=bbox4,
            time_window=t2_window,
        )
        t1_sar_item = _select_latest_sar_item(t1_sar_items)
        t2_sar_item = _select_latest_sar_item(t2_sar_items)

        return await self.ingest_from_stac_items(
            plot,
            t1_optical_item=t1_opt_item,
            t2_optical_item=t2_opt_item,
            t1_sar_item=t1_sar_item,
            t2_sar_item=t2_sar_item,
            optical_provider=optical_provider,
            t2_window=t2_window,
            include_ee_baseline=include_ee_baseline,
        )
