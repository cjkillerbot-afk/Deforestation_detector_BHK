"""Pydantic v2 spatial data contracts for Phase 1 forest monitoring ingestion.

Enforces EUDR geometry compliance, coordinate/topological validity, equivalent-area
Point buffering, and pixel-grid co-registration invariants for optical and SAR tensors.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import shapely
import xarray as xr
from affine import Affine
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pyproj import CRS, Geod, Transformer
from shapely.geometry import Point, Polygon, mapping
from shapely.validation import explain_validity

# Valid terrestrial bounds covering global forest biomes and Sentinel-2 / UTM extent
VALID_LON_MIN: float = -180.0
VALID_LON_MAX: float = 180.0
VALID_LAT_MIN: float = -60.0
VALID_LAT_MAX: float = 84.0

EUDR_POINT_MAX_HA: float = 4.0
DEFAULT_MAX_AREA_HA: float = 500.0
DEFAULT_CHIP_SIZE: int = 256
DEFAULT_RESOLUTION_M: float = 10.0

OPTICAL_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12", "SCL")
SAR_BANDS: tuple[str, ...] = ("VV", "VH")

_WGS84_GEOD = Geod(ellps="WGS84")
_WGS84_CRS = CRS.from_epsg(4326)


def _is_finite_number(val: Any) -> bool:
    """Return True if val is an int or float (excluding bool) and finite."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _validate_coord_pair(coord: Any) -> tuple[float, float]:
    """Validate a single [lon, lat] or [lon, lat, alt] coordinate against terrestrial bounds."""
    if not isinstance(coord, (list, tuple)) or len(coord) not in (2, 3):
        raise ValueError(f"Malformed GeoJSON coordinate: expected [lon, lat] or [lon, lat, z], got {coord!r}")
    if not all(_is_finite_number(c) for c in coord):
        raise ValueError(f"Non-finite or non-numeric coordinate values in {coord!r}")
    lon = float(coord[0])
    lat = float(coord[1])
    if not (VALID_LON_MIN <= lon <= VALID_LON_MAX):
        raise ValueError(
            f"Longitude {lon} is outside valid terrestrial bounds [{VALID_LON_MIN}, {VALID_LON_MAX}]."
        )
    if not (VALID_LAT_MIN <= lat <= VALID_LAT_MAX):
        raise ValueError(
            f"Latitude {lat} is outside valid terrestrial bounds [{VALID_LAT_MIN}, {VALID_LAT_MAX}]."
        )
    return lon, lat


def utm_crs_from_lonlat(lon: float, lat: float) -> CRS:
    """Determine the local WGS84 UTM EPSG CRS for a given longitude and latitude."""
    zone_number = min(max(int((lon + 180.0) / 6.0) + 1, 1), 60)
    # Handle Norway / Svalbard special UTM zones for exactness
    if 56.0 <= lat < 64.0 and 3.0 <= lon < 12.0:
        zone_number = 32
    elif 72.0 <= lat < 84.0:
        if 0.0 <= lon < 9.0:
            zone_number = 31
        elif 9.0 <= lon < 21.0:
            zone_number = 33
        elif 21.0 <= lon < 33.0:
            zone_number = 35
        elif 33.0 <= lon < 42.0:
            zone_number = 37
    epsg_code = (32600 if lat >= 0.0 else 32700) + zone_number
    return CRS.from_epsg(epsg_code)


class TimeWindow(BaseModel):
    """Inclusive UTC acquisition time window for temporal compositing/selection."""

    model_config = ConfigDict(frozen=True)

    start: datetime
    end: datetime

    @model_validator(mode="after")
    def _check_order(self) -> TimeWindow:
        if self.end <= self.start:
            raise ValueError("TimeWindow.end must be strictly after TimeWindow.start.")
        return self


class PlotSubmission(BaseModel):
    """EUDR-compliant spatial plot submission contract in EPSG:4326.

    Rules enforced:
      1. Geometry must be valid GeoJSON (`Point` or `Polygon`) in EPSG:4326.
      2. `Point` is allowed ONLY if `declared_area_ha <= 4.0` and is auto-buffered
         to an equal-area circle in local UTM CRS for chip extraction.
      3. `Polygon` is required if `declared_area_ha > 4.0`.
      4. Rejects self-intersecting polygons, unclosed rings, areas exceeding
         `max_area_ha`, and coordinates outside valid terrestrial bounds.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    plot_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    geometry: dict[str, Any]
    declared_area_ha: float = Field(..., gt=0.0, description="Declared plot area in hectares.")
    max_area_ha: float = Field(
        default=DEFAULT_MAX_AREA_HA,
        gt=0.0,
        description="Configurable upper area ceiling in hectares.",
    )
    crs: Literal["EPSG:4326"] = "EPSG:4326"

    # Computed spatial attributes populated during validation
    geometry_type: Literal["Point", "Polygon"] = "Point"
    centroid_lon: float = 0.0
    centroid_lat: float = 0.0
    geodesic_area_ha: float = 0.0
    equivalent_radius_m: float | None = None
    target_utm_epsg: str = ""

    @field_validator("geometry")
    @classmethod
    def _validate_geojson_structure(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise TypeError("GeoJSON geometry must be a JSON object/dictionary.")
        geom_type = value.get("type")
        coords = value.get("coordinates")
        if geom_type not in ("Point", "Polygon"):
            raise ValueError(
                f"Unsupported or malformed GeoJSON type {geom_type!r}; expected 'Point' or 'Polygon'."
            )
        if coords is None:
            raise ValueError("Malformed GeoJSON geometry: missing 'coordinates' field.")

        if geom_type == "Point":
            _validate_coord_pair(coords)
        else:
            if not isinstance(coords, (list, tuple)) or len(coords) == 0:
                raise ValueError("Malformed GeoJSON Polygon: 'coordinates' must be a non-empty list of rings.")
            for ring_idx, ring in enumerate(coords):
                if not isinstance(ring, (list, tuple)) or len(ring) < 4:
                    raise ValueError(
                        f"Malformed GeoJSON Polygon ring {ring_idx}: must contain at least 4 coordinates."
                    )
                parsed_ring = [_validate_coord_pair(pt) for pt in ring]
                if parsed_ring[0] != parsed_ring[-1]:
                    raise ValueError(
                        f"Malformed GeoJSON Polygon ring {ring_idx}: ring is not closed "
                        f"(first={parsed_ring[0]}, last={parsed_ring[-1]})."
                    )
        return value

    @model_validator(mode="after")
    def _validate_eudr_and_topology(self) -> PlotSubmission:
        geom_type = self.geometry["type"]
        coords = self.geometry["coordinates"]

        if self.declared_area_ha > self.max_area_ha:
            raise ValueError(
                f"declared_area_ha ({self.declared_area_ha:.4f} ha) exceeds "
                f"max_area_ha ceiling ({self.max_area_ha:.4f} ha)."
            )

        if geom_type == "Point":
            if self.declared_area_ha > EUDR_POINT_MAX_HA:
                raise ValueError(
                    f"EUDR geometry violation: 'Point' geometry is only allowed when "
                    f"declared_area_ha <= {EUDR_POINT_MAX_HA} ha (got {self.declared_area_ha:.2f} ha). "
                    "A 'Polygon' geometry is required."
                )
            lon, lat = float(coords[0]), float(coords[1])
            pt = Point(lon, lat)
            if pt.is_empty or not pt.is_valid:
                raise ValueError(f"Invalid Point geometry: {explain_validity(pt)}")
            self.geometry_type = "Point"
            self.centroid_lon = lon
            self.centroid_lat = lat
            self.geodesic_area_ha = self.declared_area_ha
            self.equivalent_radius_m = math.sqrt((self.declared_area_ha * 10_000.0) / math.pi)
        else:
            shell = [(float(c[0]), float(c[1])) for c in coords[0]]
            holes = [[(float(c[0]), float(c[1])) for c in r] for r in coords[1:]]
            poly = Polygon(shell=shell, holes=holes if holes else None)

            if poly.is_empty:
                raise ValueError("Polygon geometry is empty.")
            if not poly.is_valid:
                raise ValueError(
                    f"Invalid/self-intersecting Polygon geometry: {explain_validity(poly)}"
                )

            area_m2, _ = _WGS84_GEOD.geometry_area_perimeter(poly)
            geodesic_area_ha = abs(area_m2) / 10_000.0
            if geodesic_area_ha <= 0.0:
                raise ValueError("Polygon geometry has zero geodesic area.")
            if geodesic_area_ha > self.max_area_ha:
                raise ValueError(
                    f"Polygon geodesic area ({geodesic_area_ha:.4f} ha) exceeds "
                    f"max_area_ha ceiling ({self.max_area_ha:.4f} ha)."
                )

            centroid = poly.centroid
            self.geometry_type = "Polygon"
            self.centroid_lon = float(centroid.x)
            self.centroid_lat = float(centroid.y)
            self.geodesic_area_ha = geodesic_area_ha
            self.equivalent_radius_m = None

        utm_crs = utm_crs_from_lonlat(self.centroid_lon, self.centroid_lat)
        self.target_utm_epsg = f"EPSG:{utm_crs.to_epsg()}"
        return self

    def get_utm_crs(self) -> CRS:
        """Return the local WGS84 UTM CRS for metric buffering and chip alignment."""
        return CRS.from_user_input(self.target_utm_epsg)

    def get_effective_polygon_utm(self) -> Polygon:
        """Return the plot polygon in local UTM meters (buffering Points to equal-area circle)."""
        utm_crs = self.get_utm_crs()
        to_utm = Transformer.from_crs(_WGS84_CRS, utm_crs, always_xy=True)

        if self.geometry_type == "Point":
            cx, cy = to_utm.transform(self.centroid_lon, self.centroid_lat)
            assert self.equivalent_radius_m is not None
            return Point(cx, cy).buffer(self.equivalent_radius_m, quad_segs=32)

        coords = self.geometry["coordinates"]
        shell = [(float(c[0]), float(c[1])) for c in coords[0]]
        holes = [[(float(c[0]), float(c[1])) for c in r] for r in coords[1:]]
        poly_wgs84 = Polygon(shell=shell, holes=holes if holes else None)
        return shapely.transform(
            poly_wgs84,
            lambda coords: np.column_stack(to_utm.transform(coords[:, 0], coords[:, 1])),
        )

    def get_effective_polygon_wgs84(self) -> Polygon:
        """Return the effective plot polygon in EPSG:4326 (buffered circle for Points)."""
        if self.geometry_type == "Polygon":
            coords = self.geometry["coordinates"]
            shell = [(float(c[0]), float(c[1])) for c in coords[0]]
            holes = [[(float(c[0]), float(c[1])) for c in r] for r in coords[1:]]
            return Polygon(shell=shell, holes=holes if holes else None)

        utm_poly = self.get_effective_polygon_utm()
        to_wgs84 = Transformer.from_crs(self.get_utm_crs(), _WGS84_CRS, always_xy=True)
        return shapely.transform(
            utm_poly,
            lambda coords: np.column_stack(to_wgs84.transform(coords[:, 0], coords[:, 1])),
        )

    def to_effective_geojson(self) -> dict[str, Any]:
        """Return the effective Polygon GeoJSON mapping in EPSG:4326."""
        return mapping(self.get_effective_polygon_wgs84())

    def compute_chip_grid(
        self,
        chip_size: int = DEFAULT_CHIP_SIZE,
        resolution_m: float = DEFAULT_RESOLUTION_M,
    ) -> tuple[CRS, Affine]:
        """Compute a deterministic, grid-snapped UTM Affine transform centered on the plot."""
        utm_crs = self.get_utm_crs()
        to_utm = Transformer.from_crs(_WGS84_CRS, utm_crs, always_xy=True)
        cx, cy = to_utm.transform(self.centroid_lon, self.centroid_lat)

        half_span_m = (chip_size * resolution_m) / 2.0
        # Snap top-left corner to exact resolution_m grid coordinates for deterministic alignment
        origin_x = round((cx - half_span_m) / resolution_m) * resolution_m
        origin_y = round((cy + half_span_m) / resolution_m) * resolution_m
        transform = Affine(resolution_m, 0.0, origin_x, 0.0, -resolution_m, origin_y)
        return utm_crs, transform


class SourceSceneMetadata(BaseModel):
    """Provenance record for a single STAC scene used in chip extraction."""

    model_config = ConfigDict(frozen=True)

    provider: Literal["planetary_computer", "cdse", "local"]
    collection: str
    item_id: str
    acquisition_datetime: datetime
    scene_cloud_cover: float | None = None
    assets_used: dict[str, str] = Field(default_factory=dict)
    container_sas_used: bool = False
    cdse_fields_excluded: list[str] = Field(default_factory=list)


class ForestTypologySummary(BaseModel):
    """2020 Global Forest Typology (10 m) breakdown over the plot footprint."""

    model_config = ConfigDict(frozen=True)

    asset_id: str = "projects/nature-trace/assets/forest_typology/forest_typology_2020_v1_0_collection"
    natural_forest_pct: float = Field(..., ge=0.0, le=100.0)
    planted_or_crop_pct: float = Field(..., ge=0.0, le=100.0)
    other_land_pct: float = Field(..., ge=0.0, le=100.0)
    class_fractions: dict[str, float] = Field(default_factory=dict)


class HansenGFCSummary(BaseModel):
    """Hansen Global Forest Change baseline summary over the plot footprint."""

    model_config = ConfigDict(frozen=True)

    asset_id: str = "UMD/hansen/global_forest_change_2024_v1_12"
    treecover2000_mean_pct: float = Field(..., ge=0.0, le=100.0)
    loss_pixel_pct: float = Field(..., ge=0.0, le=100.0)
    lossyear_counts: dict[int, int] = Field(default_factory=dict)


class OperationalAlertSummary(BaseModel):
    """Near-real-time operational deforestation/disturbance alert intersections."""

    model_config = ConfigDict(frozen=True)

    radd_alert_detected: bool = False
    radd_alert_pixel_count: int = Field(default=0, ge=0)
    glad_s2_alert_detected: bool = False
    glad_s2_alert_pixel_count: int = Field(default=0, ge=0)
    opera_dist_alert_detected: bool = False
    opera_dist_pixel_count: int = Field(default=0, ge=0)
    latest_alert_date: str | None = None


class BaselineAndAlertSummary(BaseModel):
    """Combined Earth Engine baseline forest and operational alert layers."""

    model_config = ConfigDict(frozen=True)

    forest_typology_2020: ForestTypologySummary
    hansen_gfc: HansenGFCSummary
    operational_alerts: OperationalAlertSummary
    eecu_seconds_consumed: float = Field(default=0.0, ge=0.0)


class DatasetProvenance(BaseModel):
    """Full dataset provenance and processing audit metadata for an AlignedChipBundle."""

    model_config = ConfigDict(frozen=True)

    ingested_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    t1_optical_scene: SourceSceneMetadata
    t2_optical_scene: SourceSceneMetadata
    t1_sar_scene: SourceSceneMetadata | None = None
    t2_sar_scene: SourceSceneMetadata | None = None
    baseline_and_alerts: BaselineAndAlertSummary | None = None


class AlignedChipBundle(BaseModel):
    """Co-registered pre-disturbance (t1) and post-disturbance (t2) chip bundle.

    Guarantees identical pixel dimensions, affine geotransform, and projected CRS
    across t1 optical, t2 optical, and Sentinel-1 RTC SAR tensors.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    plot_id: str
    t1_optical: np.ndarray
    t2_optical: np.ndarray
    t1_sar: np.ndarray | None = None
    t2_sar: np.ndarray | None = None

    optical_bands: tuple[str, ...] = OPTICAL_BANDS
    sar_bands: tuple[str, ...] = SAR_BANDS

    affine_transform: tuple[float, float, float, float, float, float]
    crs: str
    chip_height: int = DEFAULT_CHIP_SIZE
    chip_width: int = DEFAULT_CHIP_SIZE
    resolution_m: float = DEFAULT_RESOLUTION_M

    t1_cloud_cover_pct: float = Field(..., ge=0.0, le=100.0)
    t2_cloud_cover_pct: float = Field(..., ge=0.0, le=100.0)
    cloud_cover_pct: float = Field(..., ge=0.0, le=100.0)
    requires_sar_fallback: bool

    provenance: DatasetProvenance

    @field_validator("affine_transform", mode="before")
    @classmethod
    def _coerce_affine(cls, value: Any) -> tuple[float, float, float, float, float, float]:
        if isinstance(value, Affine):
            return (value.a, value.b, value.c, value.d, value.e, value.f)
        if isinstance(value, (list, tuple)):
            if len(value) == 6:
                return tuple(float(v) for v in value)  # type: ignore[return-value]
            if len(value) == 9:
                return tuple(float(v) for v in value[:6])  # type: ignore[return-value]
        raise ValueError(f"affine_transform must be an Affine or 6-tuple, got {value!r}")

    @field_validator("t1_optical", "t2_optical", "t1_sar", "t2_sar", mode="before")
    @classmethod
    def _coerce_ndarray(cls, value: Any) -> np.ndarray | None:
        if value is None:
            return None
        if isinstance(value, xr.DataArray):
            return np.asarray(value.values)
        if isinstance(value, np.ndarray):
            return value
        raise ValueError(f"Expected numpy.ndarray or xarray.DataArray, got {type(value).__name__}")

    @model_validator(mode="after")
    def _validate_coregistration_and_flags(self) -> AlignedChipBundle:
        # Validate CRS
        parsed_crs = CRS.from_user_input(self.crs)
        if parsed_crs is None:
            raise ValueError(f"Invalid CRS: {self.crs!r}")

        expected_opt_shape = (len(self.optical_bands), self.chip_height, self.chip_width)
        if self.t1_optical.shape != expected_opt_shape:
            raise ValueError(
                f"t1_optical shape {self.t1_optical.shape} does not match expected {expected_opt_shape}."
            )
        if self.t2_optical.shape != expected_opt_shape:
            raise ValueError(
                f"t2_optical shape {self.t2_optical.shape} does not match expected {expected_opt_shape}."
            )

        expected_sar_shape = (len(self.sar_bands), self.chip_height, self.chip_width)
        if self.t1_sar is not None and self.t1_sar.shape != expected_sar_shape:
            raise ValueError(
                f"t1_sar shape {self.t1_sar.shape} does not match expected {expected_sar_shape}."
            )
        if self.t2_sar is not None and self.t2_sar.shape != expected_sar_shape:
            raise ValueError(
                f"t2_sar shape {self.t2_sar.shape} does not match expected {expected_sar_shape}."
            )

        a, _, _, _, e, _ = self.affine_transform
        if not (math.isclose(abs(a), self.resolution_m, rel_tol=1e-6) and math.isclose(abs(e), self.resolution_m, rel_tol=1e-6)):
            raise ValueError(
                f"Affine pixel scale ({a}, {e}) does not match resolution_m={self.resolution_m}."
            )

        expected_fallback = self.cloud_cover_pct > 20.0
        if self.requires_sar_fallback != expected_fallback:
            raise ValueError(
                f"requires_sar_fallback={self.requires_sar_fallback} is inconsistent with "
                f"cloud_cover_pct={self.cloud_cover_pct:.2f}% (threshold > 20.0%)."
            )

        return self

    @property
    def affine(self) -> Affine:
        """Return the exact affine.Affine transform for this co-registered chip grid."""
        return Affine(*self.affine_transform)

    def to_xarray(self) -> xr.Dataset:
        """Materialize the co-registered multi-sensor bundle as an xarray.Dataset."""
        aff = self.affine
        xs = aff.c + (np.arange(self.chip_width) + 0.5) * aff.a
        ys = aff.f + (np.arange(self.chip_height) + 0.5) * aff.e

        data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
            "t1_optical": (("optical_band", "y", "x"), self.t1_optical),
            "t2_optical": (("optical_band", "y", "x"), self.t2_optical),
        }
        if self.t1_sar is not None:
            data_vars["t1_sar"] = (("sar_band", "y", "x"), self.t1_sar)
        if self.t2_sar is not None:
            data_vars["t2_sar"] = (("sar_band", "y", "x"), self.t2_sar)

        coords: dict[str, Any] = {
            "optical_band": list(self.optical_bands),
            "sar_band": list(self.sar_bands),
            "y": ys,
            "x": xs,
        }
        return xr.Dataset(
            data_vars=data_vars,
            coords=coords,
            attrs={
                "plot_id": self.plot_id,
                "crs": self.crs,
                "affine_transform": self.affine_transform,
                "resolution_m": self.resolution_m,
                "cloud_cover_pct": self.cloud_cover_pct,
                "t1_cloud_cover_pct": self.t1_cloud_cover_pct,
                "t2_cloud_cover_pct": self.t2_cloud_cover_pct,
                "requires_sar_fallback": int(self.requires_sar_fallback),
            },
        )
