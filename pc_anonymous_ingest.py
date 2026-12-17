"""Standalone anonymous ingestion module for Microsoft Planetary Computer.

Fetches co-registered Sentinel-2 L2A (optical + SCL) and Sentinel-1 RTC (VV/VH SAR)
image chips via ``pystac-client``, ``planetary-computer``, and ``rasterio.vrt.WarpedVRT``
using 100% anonymous access—no account, no API key, and no full-tile local downloads.

Key design guarantees:
  - Sanitizes ``PC_SDK_SUBSCRIPTION_KEY`` (ignoring unset, blank, ``"none"``, or ``"null"``)
    and never assigns or overrides Planetary Computer subscription key settings.
  - Caches read-only collection-level SAS tokens from ``/api/sas/v1/token/<collection_id>``
    and container-level SAS tokens via ``planetary_computer.sas.get_token(...)``.
  - Automatically strips expired SAS tokens, re-signs, and retries once on HTTP ``403``.
  - Configures ``StacApiIO`` with ``urllib3.util.retry.Retry(allowed_methods=None)`` so
    ``POST /api/stac/v1/search`` retries cleanly on 429/502/503/504 and surfaces clear
    diagnostics (plus an optional Element 84 Earth Search fallback endpoint hook).
"""

from __future__ import annotations

import logging
import math
import os
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import numpy as np
import planetary_computer
import planetary_computer.sas as pc_sas
import planetary_computer.settings as pc_settings
import pystac
import pystac_client
import rasterio
import requests
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pystac_client.stac_api_io import StacApiIO
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine, from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
PLANETARY_COMPUTER_SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1"

# Fallback STAC endpoint hook for transient Planetary Computer search outages.
# Note: Element 84 Earth Search hosts AWS COG Sentinel-2 L2A (`sentinel-2-l2a`) and
# GRD/RTC-adjacent assets without Planetary Computer SAS signing.
ELEMENT84_EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1"

SENTINEL2_OPTICAL_ASSETS: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12")
SENTINEL2_ALL_ASSETS: tuple[str, ...] = (*SENTINEL2_OPTICAL_ASSETS, "SCL")
SENTINEL1_SAR_ASSETS: tuple[str, ...] = ("vv", "vh")

# Sentinel-2 Scene Classification Layer (SCL) obscured classes:
#   3 = Cloud Shadows, 8 = Cloud Medium Probability,
#   9 = Cloud High Probability, 10 = Thin Cirrus
SCL_CLOUD_CLASSES: frozenset[int] = frozenset({3, 8, 9, 10})
SCL_NODATA_CLASSES: frozenset[int] = frozenset({0, 1})
CLOUD_FALLBACK_THRESHOLD_PCT: float = 20.0

DEFAULT_ATTRIBUTION = (
    "Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0)"
)

_DUMMY_KEY_TOKENS: frozenset[str] = frozenset({"", "none", "null"})
_SAS_QUERY_PARAMS: frozenset[str] = frozenset(
    {"st", "se", "sp", "sv", "sr", "sig", "skoid", "sktid", "skt", "ske", "sks", "skv"}
)
_DEFAULT_REQUEST_TIMEOUT: tuple[float, float] = (10.0, 30.0)


class PlanetaryComputerSTACError(RuntimeError):
    """Raised when Planetary Computer STAC search fails after exhausting retries/timeouts."""


class AnonymousSASTokenError(RuntimeError):
    """Raised when anonymous Planetary Computer SAS token acquisition fails."""


# ---------------------------------------------------------------------------
# Environment Sanitization & Resilient STAC Session
# ---------------------------------------------------------------------------


def sanitize_pc_subscription_key() -> None:
    """Ensure ``PC_SDK_SUBSCRIPTION_KEY`` is unset if blank or dummy (``none``/``null``).

    Never configures any subscription key and clears the SDK's cached ``Settings.get()``
    singleton if it previously captured a dummy value so that no invalid
    ``Ocp-Apim-Subscription-Key`` header is ever transmitted.
    """
    raw_val = os.environ.get("PC_SDK_SUBSCRIPTION_KEY")
    if raw_val is None or raw_val.strip().lower() in _DUMMY_KEY_TOKENS:
        os.environ.pop("PC_SDK_SUBSCRIPTION_KEY", None)

    # Clear cached Settings object if an earlier import captured a dummy value.
    current = pc_settings.Settings.get()
    cached_key = getattr(current, "subscription_key", None)
    if isinstance(cached_key, str) and cached_key.strip().lower() in _DUMMY_KEY_TOKENS:
        pc_settings.Settings.get.cache_clear()


class TimeoutHTTPAdapter(HTTPAdapter):
    """``requests`` HTTPAdapter enforcing an explicit default (connect, read) timeout."""

    def __init__(self, *args: Any, timeout: float | tuple[float, float] = _DEFAULT_REQUEST_TIMEOUT, **kwargs: Any) -> None:
        self._timeout = timeout
        super().__init__(*args, **kwargs)

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        kwargs.setdefault("timeout", self._timeout)
        return super().send(request, **kwargs)


def build_retry_strategy() -> Retry:
    """Build a urllib3 ``Retry`` allowing safe retries across GET and POST STAC searches."""
    return Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1.0,
        status_forcelist=[429, 502, 503, 504],
        allowed_methods=None,  # Retry POST /api/stac/v1/search safely on transient load/429/5xx
        raise_on_status=False,
    )


def build_retry_stac_api_io(
    *,
    timeout: float | tuple[float, float] = _DEFAULT_REQUEST_TIMEOUT,
) -> StacApiIO:
    """Construct a ``StacApiIO`` configured with retries and explicit request timeouts."""
    retry_cfg = build_retry_strategy()
    stac_io = StacApiIO(timeout=timeout, max_retries=retry_cfg)
    adapter = TimeoutHTTPAdapter(max_retries=retry_cfg, timeout=timeout)
    stac_io.session.mount("http://", adapter)
    stac_io.session.mount("https://", adapter)
    return stac_io


def get_anonymous_pc_client(
    *,
    stac_url: str = PLANETARY_COMPUTER_STAC_URL,
    timeout: float | tuple[float, float] = _DEFAULT_REQUEST_TIMEOUT,
    use_earth_search_fallback: bool = False,
) -> pystac_client.Client:
    """Return an anonymous, SAS-signing ``pystac_client.Client`` for Planetary Computer.

    Sanitizes ``PC_SDK_SUBSCRIPTION_KEY`` (treating empty, whitespace, ``"none"``, and
    ``"null"`` as unset/anonymous), mounts retry + timeout resilient ``StacApiIO``, and
    configures ``planetary_computer.sign_inplace`` without requiring any API key.

    Args:
        stac_url: Base STAC API URL (defaults to Planetary Computer v1 STAC endpoint).
        timeout: Explicit ``(connect_s, read_s)`` or scalar timeout for STAC HTTP calls.
        use_earth_search_fallback: If ``True``, open Element 84 Earth Search STAC directly
            without Planetary Computer SAS signing (fallback path if PC STAC is degraded).
    """
    sanitize_pc_subscription_key()
    stac_io = build_retry_stac_api_io(timeout=timeout)
    if use_earth_search_fallback:
        return pystac_client.Client.open(
            ELEMENT84_EARTH_SEARCH_URL,
            stac_io=stac_io,
        )
    try:
        return pystac_client.Client.open(
            stac_url,
            modifier=planetary_computer.sign_inplace,
            stac_io=stac_io,
        )
    except Exception as exc:
        raise PlanetaryComputerSTACError(
            f"Failed to connect to Planetary Computer STAC at {stac_url}: {exc}. "
            f"To fall back to AWS open COGs, call get_anonymous_pc_client(use_earth_search_fallback=True) "
            f"targeting {ELEMENT84_EARTH_SEARCH_URL}."
        ) from exc


# ---------------------------------------------------------------------------
# Collection & Container Anonymous SAS Token Cache + 403 Auto-Resign
# ---------------------------------------------------------------------------


class CollectionSASTokenCache:
    """Thread-safe anonymous SAS token cache avoiding redundant signing calls.

    Caches collection-level tokens fetched from ``/api/sas/v1/token/<collection_id>``
    and delegates container-level signing cleanly via ``planetary_computer.sas.get_token``.
    """

    def __init__(
        self,
        *,
        sas_base_url: str = PLANETARY_COMPUTER_SAS_URL,
        expiry_buffer: timedelta = timedelta(minutes=5),
        timeout: float | tuple[float, float] = _DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self._sas_base_url = sas_base_url.rstrip("/")
        self._expiry_buffer = expiry_buffer
        self._timeout = timeout
        self._collection_tokens: dict[str, pc_sas.SASToken] = {}
        self._lock = threading.Lock()
        self._session = requests.Session()
        adapter = TimeoutHTTPAdapter(max_retries=build_retry_strategy(), timeout=timeout)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

    def get_collection_token(self, collection_id: str, *, force_refresh: bool = False) -> pc_sas.SASToken:
        """Fetch and cache a read-only anonymous SAS token for ``collection_id``."""
        sanitize_pc_subscription_key()
        now = datetime.now(UTC)
        with self._lock:
            cached = None if force_refresh else self._collection_tokens.get(collection_id)
            if cached is not None:
                expiry = cached.expiry if cached.expiry.tzinfo else cached.expiry.replace(tzinfo=UTC)
                if expiry - now > self._expiry_buffer:
                    return cached

            url = f"{self._sas_base_url}/token/{collection_id}"
            try:
                resp = self._session.get(url, timeout=self._timeout)
                resp.raise_for_status()
                token = pc_sas.SASToken(**resp.json())
            except Exception as exc:
                raise AnonymousSASTokenError(
                    f"Anonymous SAS token fetch failed for collection '{collection_id}' at {url}: {exc}"
                ) from exc

            self._collection_tokens[collection_id] = token
            return token

    def invalidate_url(self, href: str, collection_id: str | None = None) -> None:
        """Purge cached collection and SDK container SAS tokens after an HTTP 403 expiry."""
        with self._lock:
            if collection_id:
                self._collection_tokens.pop(collection_id, None)
            parsed = urlparse(href)
            if parsed.netloc.endswith(".blob.core.windows.net"):
                try:
                    account, container = pc_sas.parse_blob_url(parsed)
                    sas_root = (pc_settings.Settings.get().sas_url or self._sas_base_url).rstrip("/")
                    pc_sas.TOKEN_CACHE.pop(f"{sas_root}/{account}/{container}", None)
                except ValueError:
                    pc_sas.TOKEN_CACHE.clear()


_DEFAULT_SAS_CACHE = CollectionSASTokenCache()


def strip_sas_query_params(url: str) -> str:
    """Remove Azure SAS query parameters from ``url`` so it can be cleanly re-signed."""
    parsed = urlparse(url)
    if not parsed.query:
        return url
    filtered = {
        k: v
        for k, v in parse_qs(parsed.query, keep_blank_values=True).items()
        if k.lower() not in _SAS_QUERY_PARAMS
    }
    return urlunparse(parsed._replace(query=urlencode(filtered, doseq=True)))


def has_sas_query_params(url: str) -> bool:
    """Return True if ``url`` contains Azure SAS signature query parameters (``sig``/``se``)."""
    parsed = urlparse(url)
    qs = {k.lower() for k in parse_qs(parsed.query)}
    return bool(qs & {"sig", "se", "st"})


def sign_asset_href_anonymous(
    href: str,
    *,
    collection_id: str | None = None,
    force_refresh: bool = False,
    sas_cache: CollectionSASTokenCache | None = None,
) -> str:
    """Sign an Azure Blob asset HREF anonymously, reusing cached collection/container tokens."""
    sanitize_pc_subscription_key()
    cache = sas_cache or _DEFAULT_SAS_CACHE
    target_href = strip_sas_query_params(href) if force_refresh else href

    if force_refresh:
        cache.invalidate_url(target_href, collection_id=collection_id)

    parsed = urlparse(target_href)
    if not parsed.netloc.endswith(".blob.core.windows.net"):
        return target_href
    if parsed.netloc == "ai4edatasetspublicassets.blob.core.windows.net":
        return target_href

    if not force_refresh and has_sas_query_params(target_href):
        return target_href

    if collection_id:
        token = cache.get_collection_token(collection_id, force_refresh=force_refresh)
        return token.sign(target_href).href

    account, container = pc_sas.parse_blob_url(parsed)
    token = pc_sas.get_token(account, container)
    return token.sign(target_href).href


# ---------------------------------------------------------------------------
# Pydantic v2 Output Schemas & Geospatial Grid Helpers
# ---------------------------------------------------------------------------


def _infer_utm_epsg(bbox_wgs84: tuple[float, float, float, float]) -> str:
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    center_lon = 0.5 * (min_lon + max_lon)
    center_lat = 0.5 * (min_lat + max_lat)
    zone = min(60, max(1, int(math.floor((center_lon + 180.0) / 6.0) + 1)))
    prefix = "326" if center_lat >= 0.0 else "327"
    return f"EPSG:{prefix}{zone:02d}"


def _normalize_date_str(value: str | date | datetime) -> str:
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, date):
        return value.isoformat()
    return str(value).strip()


def _validate_bbox_wgs84(bbox_wgs84: tuple[float, float, float, float] | list[float]) -> tuple[float, float, float, float]:
    if len(bbox_wgs84) != 4:
        raise ValueError(f"bbox_wgs84 must have 4 elements (minx, miny, maxx, maxy); got {len(bbox_wgs84)}.")
    min_lon, min_lat, max_lon, max_lat = (float(x) for x in bbox_wgs84)
    if not (-180.0 <= min_lon < max_lon <= 180.0 and -90.0 <= min_lat < max_lat <= 90.0):
        raise ValueError(f"Invalid WGS84 bounding box coordinates: {bbox_wgs84}.")
    return (min_lon, min_lat, max_lon, max_lat)


def linear_to_db(linear_power: np.ndarray) -> np.ndarray:
    """Convert Sentinel-1 linear backscatter power to decibels (``10 * log10(val)``).

    Preserves ``np.nan`` for nodata/border pixels and suppresses non-positive values cleanly
    by converting any ``<= 0`` entries to ``np.nan`` prior to logarithmic conversion.
    """
    arr = np.asarray(linear_power, dtype=np.float32)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0.0) & (arr != -32768.0)
    out[valid] = (10.0 * np.log10(arr[valid])).astype(np.float32)
    return out


class TargetGridMeta(BaseModel):
    """Exact spatial reference grid shared between Sentinel-2 optical and Sentinel-1 SAR chips."""

    model_config = ConfigDict(frozen=True)

    crs: str
    transform: tuple[float, float, float, float, float, float]
    height: int = Field(..., ge=1)
    width: int = Field(..., ge=1)
    bbox_wgs84: tuple[float, float, float, float]

    @property
    def affine(self) -> Affine:
        return Affine(*self.transform)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


class Sentinel2ChipResult(BaseModel):
    """Typed output returned by ``fetch_sentinel2_chip``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bands: dict[str, np.ndarray]
    scl: np.ndarray
    grid_meta: TargetGridMeta
    scene_id: str
    acquisition_datetime: datetime
    scene_cloud_cover_pct: float = Field(..., ge=0.0, le=100.0)
    cloud_cover_pct: float = Field(..., ge=0.0, le=100.0)
    requires_sar_fallback: bool
    signed_asset_hrefs: dict[str, str]
    auth_mode: Literal["ANONYMOUS"] = "ANONYMOUS"
    attribution: str = DEFAULT_ATTRIBUTION

    @field_validator("scl")
    @classmethod
    def _validate_scl_array(cls, v: np.ndarray) -> np.ndarray:
        if v.ndim != 2:
            raise ValueError(f"SCL array must be 2D (H, W); got shape {v.shape}.")
        return v


class Sentinel1RTCChipResult(BaseModel):
    """Typed output returned by ``fetch_sentinel1_rtc_chip`` co-registered to ``target_grid_meta``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vv_linear: np.ndarray
    vh_linear: np.ndarray
    grid_meta: TargetGridMeta
    scene_ids: list[str]
    acquisition_datetimes: list[datetime]
    signed_asset_hrefs: dict[str, str]
    auth_mode: Literal["ANONYMOUS"] = "ANONYMOUS"
    attribution: str = DEFAULT_ATTRIBUTION

    def to_db(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(vv_db, vh_db)`` converted via ``10 * log10(val)`` with NaNs preserved."""
        return linear_to_db(self.vv_linear), linear_to_db(self.vh_linear)


class ChipBundle(BaseModel):
    """Unified multi-sensor chip bundle for downstream Phase 2 perception & verification."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    s2: Sentinel2ChipResult
    s1: Sentinel1RTCChipResult | None = None
    auth_mode: Literal["ANONYMOUS"] = "ANONYMOUS"
    attribution: str = DEFAULT_ATTRIBUTION

    @property
    def crs(self) -> str:
        return self.s2.grid_meta.crs

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        return self.s2.grid_meta.transform

    @property
    def shape(self) -> tuple[int, int]:
        return self.s2.grid_meta.shape

    @property
    def optical_stack(self) -> np.ndarray:
        """Return stacked ``(6, H, W)`` float32 optical array in ``B02,B03,B04,B08,B11,B12`` order."""
        return np.stack([self.s2.bands[b] for b in SENTINEL2_OPTICAL_ASSETS], axis=0).astype(np.float32)

    @property
    def sar_linear(self) -> np.ndarray | None:
        """Return stacked ``(2, H, W)`` linear SAR power array ``[vv, vh]`` if present."""
        if self.s1 is None:
            return None
        return np.stack([self.s1.vv_linear, self.s1.vh_linear], axis=0).astype(np.float32)

    def sar_to_db(self) -> np.ndarray | None:
        """Return stacked ``(2, H, W)`` decibel SAR backscatter ``[vv_db, vh_db]`` if present."""
        if self.s1 is None:
            return None
        vv_db, vh_db = self.s1.to_db()
        return np.stack([vv_db, vh_db], axis=0).astype(np.float32)

    def save_npz(self, output_path: str | Path) -> Path:
        """Persist multi-sensor arrays and grid metadata into a compressed ``.npz`` archive."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "optical": self.optical_stack,
            "optical_bands": np.array(SENTINEL2_OPTICAL_ASSETS),
            "scl": self.s2.scl,
            "crs": np.array(self.crs),
            "transform": np.array(self.transform, dtype=np.float64),
            "cloud_cover_pct": np.array(self.s2.cloud_cover_pct, dtype=np.float32),
            "requires_sar_fallback": np.array(self.s2.requires_sar_fallback),
            "s2_scene_id": np.array(self.s2.scene_id),
            "attribution": np.array(self.attribution),
        }
        if self.s1 is not None:
            payload["sar_linear"] = self.sar_linear
            payload["sar_db"] = self.sar_to_db()
            payload["s1_scene_ids"] = np.array(self.s1.scene_ids)
        np.savez_compressed(target, **payload)
        return target


# ---------------------------------------------------------------------------
# AOI Windowed WarpedVRT Reader with HTTP 403 Auto-Resign
# ---------------------------------------------------------------------------


def build_target_grid_meta(
    bbox_wgs84: tuple[float, float, float, float],
    *,
    target_crs: str | None = None,
    size: tuple[int, int] = (256, 256),
) -> TargetGridMeta:
    """Compute exact projected target CRS and affine grid for ``bbox_wgs84`` and ``size``."""
    bbox = _validate_bbox_wgs84(bbox_wgs84)
    height, width = int(size[0]), int(size[1])
    if height < 1 or width < 1:
        raise ValueError(f"size=(height, width) must be positive integers; got {size}.")

    dst_crs = target_crs or _infer_utm_epsg(bbox)
    left, bottom, right, top = transform_bounds("EPSG:4326", dst_crs, *bbox, densify_pts=21)
    affine = from_bounds(left, bottom, right, top, width, height)
    transform_tuple = (
        float(affine.a),
        float(affine.b),
        float(affine.c),
        float(affine.d),
        float(affine.e),
        float(affine.f),
    )
    return TargetGridMeta(
        crs=dst_crs,
        transform=transform_tuple,
        height=height,
        width=width,
        bbox_wgs84=bbox,
    )


def _is_http_403_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "403" in msg or "forbidden" in msg or "authentication" in msg


def _read_warped_vrt_band(
    href: str,
    *,
    grid_meta: TargetGridMeta,
    resampling: Resampling,
    out_dtype: str,
    collection_id: str,
    nodata_override: float | None = None,
    sas_cache: CollectionSASTokenCache | None = None,
) -> tuple[np.ndarray, str]:
    """Stream only the AOI window from a remote COG via ``WarpedVRT``, retrying once on HTTP 403."""
    signed_href = sign_asset_href_anonymous(
        href,
        collection_id=collection_id,
        force_refresh=False,
        sas_cache=sas_cache,
    )
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.vrt",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
    }

    for attempt in range(2):
        try:
            with rasterio.Env(**gdal_env), rasterio.open(signed_href) as src:
                src_nodata = src.nodata if nodata_override is None else nodata_override
                dst_nodata = np.nan if out_dtype.startswith("float") else (src_nodata or 0)
                with WarpedVRT(
                    src,
                    crs=grid_meta.crs,
                    transform=grid_meta.affine,
                    width=grid_meta.width,
                    height=grid_meta.height,
                    resampling=resampling,
                    src_nodata=src_nodata,
                    nodata=dst_nodata,
                    dtype=out_dtype,
                ) as vrt:
                    data = vrt.read(1, out_dtype=out_dtype)
            return data, signed_href
        except RasterioIOError as exc:
            if attempt == 0 and _is_http_403_error(exc):
                logger.warning(
                    "Azure Blob returned HTTP 403 for %s asset; refreshing anonymous SAS token and retrying once.",
                    collection_id,
                )
                signed_href = sign_asset_href_anonymous(
                    href,
                    collection_id=collection_id,
                    force_refresh=True,
                    sas_cache=sas_cache,
                )
                continue
            raise


# ---------------------------------------------------------------------------
# Public Sentinel-2 L2A & Sentinel-1 RTC Chip Fetchers
# ---------------------------------------------------------------------------


def _search_items_with_diagnostics(
    client: pystac_client.Client,
    *,
    collection_id: str,
    bbox_wgs84: tuple[float, float, float, float],
    datetime_range: str,
    query: dict[str, Any] | None = None,
    max_items: int = 25,
) -> list[pystac.Item]:
    try:
        search = client.search(
            collections=[collection_id],
            bbox=list(bbox_wgs84),
            datetime=datetime_range,
            query=query,
            max_items=max_items,
        )
        return list(search.items())
    except Exception as exc:
        raise PlanetaryComputerSTACError(
            f"STAC search failed for collection '{collection_id}' over bbox={bbox_wgs84} "
            f"({datetime_range}) after retries: {exc}. If Planetary Computer STAC search is "
            f"experiencing load timeouts, fall back to Element 84 Earth Search ({ELEMENT84_EARTH_SEARCH_URL})."
        ) from exc


def fetch_sentinel2_chip(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str | date | datetime,
    end_date: str | date | datetime,
    *,
    max_scene_cloud: float = 40.0,
    target_crs: str | None = None,
    size: tuple[int, int] = (256, 256),
    client: pystac_client.Client | None = None,
    sas_cache: CollectionSASTokenCache | None = None,
) -> Sentinel2ChipResult:
    """Fetch a co-registered Sentinel-2 L2A chip over ``bbox_wgs84`` using anonymous PC access.

    Selects the least-cloudy scene matching ``eo:cloud_cover < max_scene_cloud``, reads only
    the cropped AOI via ``rasterio.vrt.WarpedVRT`` (bilinear for spectral bands, nearest-neighbor
    for 20 m ``SCL``), and computes exact plot-footprint ``cloud_cover_pct`` from ``SCL``
    cloud/shadow/cirrus classes.
    """
    bbox = _validate_bbox_wgs84(bbox_wgs84)
    pc_client = client or get_anonymous_pc_client()
    dt_range = f"{_normalize_date_str(start_date)}/{_normalize_date_str(end_date)}"

    items = _search_items_with_diagnostics(
        pc_client,
        collection_id="sentinel-2-l2a",
        bbox_wgs84=bbox,
        datetime_range=dt_range,
        query={"eo:cloud_cover": {"lt": float(max_scene_cloud)}},
        max_items=25,
    )
    if not items:
        raise ValueError(
            f"No sentinel-2-l2a items found for bbox={bbox} in {dt_range} "
            f"with eo:cloud_cover < {max_scene_cloud}."
        )

    best_item = min(items, key=lambda it: float(it.properties.get("eo:cloud_cover", 100.0)))
    grid_meta = build_target_grid_meta(bbox, target_crs=target_crs, size=size)

    bands: dict[str, np.ndarray] = {}
    signed_hrefs: dict[str, str] = {}

    for band_name in SENTINEL2_OPTICAL_ASSETS:
        asset = best_item.assets.get(band_name)
        if asset is None:
            raise KeyError(f"Asset '{band_name}' missing on Sentinel-2 item '{best_item.id}'.")
        arr, used_href = _read_warped_vrt_band(
            asset.href,
            grid_meta=grid_meta,
            resampling=Resampling.bilinear,
            out_dtype="float32",
            collection_id="sentinel-2-l2a",
            sas_cache=sas_cache,
        )
        bands[band_name] = arr
        signed_hrefs[band_name] = used_href

    scl_asset = best_item.assets.get("SCL")
    if scl_asset is None:
        raise KeyError(f"Asset 'SCL' missing on Sentinel-2 item '{best_item.id}'.")
    scl_arr, scl_href = _read_warped_vrt_band(
        scl_asset.href,
        grid_meta=grid_meta,
        resampling=Resampling.nearest,
        out_dtype="uint8",
        collection_id="sentinel-2-l2a",
        sas_cache=sas_cache,
    )
    signed_hrefs["SCL"] = scl_href

    # Compute exact AOI footprint cloud percentage from SCL cloud/shadow/cirrus classes.
    valid_mask = ~np.isin(scl_arr, list(SCL_NODATA_CLASSES))
    cloud_mask = np.isin(scl_arr, list(SCL_CLOUD_CLASSES))
    if np.any(valid_mask):
        cloud_cover_pct = float(np.mean(cloud_mask[valid_mask]) * 100.0)
    else:
        cloud_cover_pct = 100.0
    cloud_cover_pct = round(min(100.0, max(0.0, cloud_cover_pct)), 4)

    acq_dt = best_item.datetime or datetime.now(UTC)
    if acq_dt.tzinfo is None:
        acq_dt = acq_dt.replace(tzinfo=UTC)

    return Sentinel2ChipResult(
        bands=bands,
        scl=scl_arr,
        grid_meta=grid_meta,
        scene_id=best_item.id,
        acquisition_datetime=acq_dt,
        scene_cloud_cover_pct=float(best_item.properties.get("eo:cloud_cover", 0.0)),
        cloud_cover_pct=cloud_cover_pct,
        requires_sar_fallback=cloud_cover_pct > CLOUD_FALLBACK_THRESHOLD_PCT,
        signed_asset_hrefs=signed_hrefs,
    )


def _group_same_pass_items(items: list[pystac.Item]) -> list[list[pystac.Item]]:
    """Group Sentinel-1 IW items by ``(acquisition_date, relative_orbit)`` newest-first."""
    iw_items = [
        it
        for it in items
        if str(it.properties.get("sar:instrument_mode", "IW")).upper() == "IW"
        and "vv" in it.assets
        and "vh" in it.assets
    ]
    if not iw_items:
        iw_items = [it for it in items if "vv" in it.assets and "vh" in it.assets]

    buckets: dict[tuple[str, Any], list[pystac.Item]] = {}
    for item in iw_items:
        dt = item.datetime or datetime.now(UTC)
        pass_date = dt.astimezone(UTC).date().isoformat() if dt.tzinfo else dt.date().isoformat()
        orbit = item.properties.get("sat:relative_orbit", item.properties.get("sat:orbit_state", "unknown"))
        buckets.setdefault((pass_date, orbit), []).append(item)

    sorted_groups = sorted(
        buckets.values(),
        key=lambda grp: max((it.datetime or datetime.min.replace(tzinfo=UTC)) for it in grp),
        reverse=True,
    )
    return sorted_groups


def fetch_sentinel1_rtc_chip(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str | date | datetime,
    end_date: str | date | datetime,
    target_grid_meta: TargetGridMeta,
    *,
    client: pystac_client.Client | None = None,
    sas_cache: CollectionSASTokenCache | None = None,
) -> Sentinel1RTCChipResult:
    """Fetch a Sentinel-1 RTC (IW, 10 m) ``vv``/``vh`` chip co-registered to ``target_grid_meta``.

    Reads assets via ``WarpedVRT`` with bilinear resampling, masks ``-32768`` nodata and
    ``<= 0`` border zero pixels to ``np.nan`` before any logarithmic conversion, and mosaics
    overlapping frames from the same satellite pass (filling only remaining ``NaN`` pixels).
    """
    bbox = _validate_bbox_wgs84(bbox_wgs84)
    pc_client = client or get_anonymous_pc_client()
    dt_range = f"{_normalize_date_str(start_date)}/{_normalize_date_str(end_date)}"

    items = _search_items_with_diagnostics(
        pc_client,
        collection_id="sentinel-1-rtc",
        bbox_wgs84=bbox,
        datetime_range=dt_range,
        query={"sar:instrument_mode": {"eq": "IW"}},
        max_items=30,
    )
    if not items:
        raise ValueError(f"No sentinel-1-rtc (IW) items found for bbox={bbox} in {dt_range}.")

    pass_groups = _group_same_pass_items(items)
    if not pass_groups:
        raise ValueError(f"No sentinel-1-rtc items with 'vv' and 'vh' assets found in {dt_range}.")

    h, w = target_grid_meta.shape
    selected_vv = np.full((h, w), np.nan, dtype=np.float32)
    selected_vh = np.full((h, w), np.nan, dtype=np.float32)
    used_scene_ids: list[str] = []
    used_datetimes: list[datetime] = []
    signed_hrefs: dict[str, str] = {}

    for group in pass_groups:
        vv_mosaic = np.full((h, w), np.nan, dtype=np.float32)
        vh_mosaic = np.full((h, w), np.nan, dtype=np.float32)
        group_ids: list[str] = []
        group_dts: list[datetime] = []
        group_hrefs: dict[str, str] = {}

        for item in group:
            vv_raw, vv_href = _read_warped_vrt_band(
                item.assets["vv"].href,
                grid_meta=target_grid_meta,
                resampling=Resampling.bilinear,
                out_dtype="float32",
                collection_id="sentinel-1-rtc",
                sas_cache=sas_cache,
            )
            vh_raw, vh_href = _read_warped_vrt_band(
                item.assets["vh"].href,
                grid_meta=target_grid_meta,
                resampling=Resampling.bilinear,
                out_dtype="float32",
                collection_id="sentinel-1-rtc",
                sas_cache=sas_cache,
            )

            # Replace nodata (-32768) and border zero/non-positive pixels with NaN BEFORE log10.
            vv_clean = np.where(
                ~np.isfinite(vv_raw) | (vv_raw == -32768.0) | (vv_raw <= 0.0),
                np.nan,
                vv_raw,
            ).astype(np.float32)
            vh_clean = np.where(
                ~np.isfinite(vh_raw) | (vh_raw == -32768.0) | (vh_raw <= 0.0),
                np.nan,
                vh_raw,
            ).astype(np.float32)

            if not (np.any(np.isfinite(vv_clean)) or np.any(np.isfinite(vh_clean))):
                continue

            # Mosaic overlapping same-pass frames by filling only remaining NaN pixels.
            vv_mosaic = np.where(np.isnan(vv_mosaic), vv_clean, vv_mosaic).astype(np.float32)
            vh_mosaic = np.where(np.isnan(vh_mosaic), vh_clean, vh_mosaic).astype(np.float32)

            group_ids.append(item.id)
            dt = item.datetime or datetime.now(UTC)
            group_dts.append(dt if dt.tzinfo else dt.replace(tzinfo=UTC))
            group_hrefs[f"{item.id}:vv"] = vv_href
            group_hrefs[f"{item.id}:vh"] = vh_href

            if not np.any(np.isnan(vv_mosaic)) and not np.any(np.isnan(vh_mosaic)):
                break

        if np.any(np.isfinite(vv_mosaic)) and np.any(np.isfinite(vh_mosaic)):
            selected_vv = vv_mosaic
            selected_vh = vh_mosaic
            used_scene_ids = group_ids
            used_datetimes = group_dts
            signed_hrefs = group_hrefs
            break

    if not used_scene_ids:
        raise ValueError(
            f"All matched sentinel-1-rtc frames over bbox={bbox} contained only nodata/border-zero pixels."
        )

    return Sentinel1RTCChipResult(
        vv_linear=selected_vv,
        vh_linear=selected_vh,
        grid_meta=target_grid_meta,
        scene_ids=used_scene_ids,
        acquisition_datetimes=used_datetimes,
        signed_asset_hrefs=signed_hrefs,
    )


def fetch_aligned_chip_bundle(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str | date | datetime,
    end_date: str | date | datetime,
    *,
    max_scene_cloud: float = 40.0,
    target_crs: str | None = None,
    size: tuple[int, int] = (256, 256),
    client: pystac_client.Client | None = None,
    sas_cache: CollectionSASTokenCache | None = None,
) -> ChipBundle:
    """Fetch co-registered Sentinel-2 L2A and Sentinel-1 RTC chips into a unified ``ChipBundle``."""
    pc_client = client or get_anonymous_pc_client()
    s2 = fetch_sentinel2_chip(
        bbox_wgs84,
        start_date,
        end_date,
        max_scene_cloud=max_scene_cloud,
        target_crs=target_crs,
        size=size,
        client=pc_client,
        sas_cache=sas_cache,
    )
    s1 = fetch_sentinel1_rtc_chip(
        bbox_wgs84,
        start_date,
        end_date,
        s2.grid_meta,
        client=pc_client,
        sas_cache=sas_cache,
    )
    return ChipBundle(s2=s2, s1=s1)
