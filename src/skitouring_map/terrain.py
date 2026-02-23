from __future__ import annotations

import base64
import io
import json
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from pyproj import Transformer

SWITZERLAND_CENTER = {"lat": 46.8182, "lon": 8.2275}
SWITZERLAND_BBOX = {
    "min_lon": 5.9,
    "max_lon": 10.6,
    "min_lat": 45.8,
    "max_lat": 47.9,
}
SWISSTOPO_WMTS = "https://wmts.geo.admin.ch/1.0.0/{layer}/default/current/3857/{z}/{x}/{y}.{ext}"
SWISSTOPO_PROFILE_URL = "https://api3.geo.admin.ch/rest/services/profile.json"

# Broad area supported by the profile service in LV95.
LV95_BOUNDS = {
    "min_easting": 2420000.0,
    "max_easting": 2900000.0,
    "min_northing": 1020000.0,
    "max_northing": 1360000.0,
}

WGS84_TO_LV95 = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
LV95_TO_WGS84 = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)


def wmts_url(layer: str, ext: str = "png") -> str:
    return SWISSTOPO_WMTS.format(layer=layer, z="{z}", x="{x}", y="{y}", ext=ext)


def _clamp_bbox_wgs84(bbox: dict[str, float]) -> dict[str, float]:
    min_lon = max(-180.0, min(180.0, bbox["min_lon"]))
    max_lon = max(-180.0, min(180.0, bbox["max_lon"]))
    min_lat = max(-85.0, min(85.0, bbox["min_lat"]))
    max_lat = max(-85.0, min(85.0, bbox["max_lat"]))
    if min_lon > max_lon:
        min_lon, max_lon = max_lon, min_lon
    if min_lat > max_lat:
        min_lat, max_lat = max_lat, min_lat
    return {"min_lon": min_lon, "max_lon": max_lon, "min_lat": min_lat, "max_lat": max_lat}


def _bbox_wgs84_to_lv95(bbox: dict[str, float]) -> dict[str, float]:
    min_lon, max_lon, min_lat, max_lat = (
        bbox["min_lon"],
        bbox["max_lon"],
        bbox["min_lat"],
        bbox["max_lat"],
    )
    xs: list[float] = []
    ys: list[float] = []
    for lon in (min_lon, max_lon):
        for lat in (min_lat, max_lat):
            x, y = WGS84_TO_LV95.transform(lon, lat)
            xs.append(float(x))
            ys.append(float(y))

    return {
        "min_easting": min(xs),
        "max_easting": max(xs),
        "min_northing": min(ys),
        "max_northing": max(ys),
    }


def _bbox_lv95_to_wgs84(bbox: dict[str, float]) -> tuple[float, float, float, float]:
    minx = bbox["min_easting"]
    maxx = bbox["max_easting"]
    miny = bbox["min_northing"]
    maxy = bbox["max_northing"]

    lons: list[float] = []
    lats: list[float] = []
    for x in (minx, maxx):
        for y in (miny, maxy):
            lon, lat = LV95_TO_WGS84.transform(x, y)
            lons.append(float(lon))
            lats.append(float(lat))

    return min(lons), max(lats), max(lons), min(lats)


def _clamp_bbox_lv95(bbox: dict[str, float]) -> dict[str, float]:
    min_easting = max(LV95_BOUNDS["min_easting"], min(LV95_BOUNDS["max_easting"], bbox["min_easting"]))
    max_easting = max(LV95_BOUNDS["min_easting"], min(LV95_BOUNDS["max_easting"], bbox["max_easting"]))
    min_northing = max(LV95_BOUNDS["min_northing"], min(LV95_BOUNDS["max_northing"], bbox["min_northing"]))
    max_northing = max(LV95_BOUNDS["min_northing"], min(LV95_BOUNDS["max_northing"], bbox["max_northing"]))

    if min_easting > max_easting:
        min_easting, max_easting = max_easting, min_easting
    if min_northing > max_northing:
        min_northing, max_northing = max_northing, min_northing

    # Avoid zero-size extents which break gradient spacing.
    if abs(max_easting - min_easting) < 5.0:
        max_easting += 5.0
    if abs(max_northing - min_northing) < 5.0:
        max_northing += 5.0

    return {
        "min_easting": min_easting,
        "max_easting": max_easting,
        "min_northing": min_northing,
        "max_northing": max_northing,
    }


def choose_grid_size(map_zoom: float) -> int:
    if map_zoom < 7:
        return 64
    if map_zoom < 8.5:
        return 96
    if map_zoom < 10:
        return 128
    if map_zoom < 11.5:
        return 160
    return 192


@lru_cache(maxsize=4096)
def _profile_sample_row(
    min_easting: float,
    max_easting: float,
    northing: float,
    cols: int,
) -> np.ndarray:
    geom = {
        "type": "LineString",
        "coordinates": [[min_easting, northing], [max_easting, northing]],
    }
    params = {
        "geom": json.dumps(geom, separators=(",", ":")),
        "sr": "2056",
        "nb_points": str(cols),
    }
    request_url = f"{SWISSTOPO_PROFILE_URL}?{urlencode(params)}"
    request = Request(request_url, headers={"User-Agent": "skitouring-map/0.1"})

    with urlopen(request, timeout=60) as response:
        samples = json.loads(response.read().decode("utf-8"))

    if not samples:
        return np.zeros(cols, dtype=np.float32)

    distances: list[float] = []
    elevations: list[float] = []
    for sample in samples:
        altitudes = sample.get("alts", {})
        elevation = altitudes.get("DTM2")
        if elevation is None:
            elevation = altitudes.get("COMB")
        if elevation is None:
            elevation = altitudes.get("DTM25")
        if elevation is None:
            continue

        distances.append(float(sample.get("dist", len(distances))))
        elevations.append(float(elevation))

    if not elevations:
        return np.zeros(cols, dtype=np.float32)

    if len(elevations) == cols:
        return np.asarray(elevations, dtype=np.float32)

    # Resample to exact width if API returns a different sample count.
    src_x = np.asarray(distances, dtype=np.float32)
    dst_x = np.linspace(src_x.min(), src_x.max(), cols, dtype=np.float32)
    return np.interp(dst_x, src_x, np.asarray(elevations, dtype=np.float32)).astype(np.float32)


def _elevation_grid_from_profile(lv95_bbox: dict[str, float], grid_size: int) -> np.ndarray:
    min_easting = lv95_bbox["min_easting"]
    max_easting = lv95_bbox["max_easting"]
    min_northing = lv95_bbox["min_northing"]
    max_northing = lv95_bbox["max_northing"]

    northings = np.linspace(max_northing, min_northing, grid_size, dtype=np.float32)
    rows = [
        _profile_sample_row(
            round(min_easting, 2),
            round(max_easting, 2),
            round(float(northing), 2),
            grid_size,
        )
        for northing in northings
    ]
    return np.vstack(rows).astype(np.float32)


def _compute_slope_deg(elevation: np.ndarray, lv95_bbox: dict[str, float]) -> np.ndarray:
    cols = elevation.shape[1]
    rows = elevation.shape[0]
    x_res_m = (lv95_bbox["max_easting"] - lv95_bbox["min_easting"]) / max(cols - 1, 1)
    y_res_m = (lv95_bbox["max_northing"] - lv95_bbox["min_northing"]) / max(rows - 1, 1)

    dzdy, dzdx = np.gradient(elevation, y_res_m, x_res_m)
    slope_rad = np.arctan(np.hypot(dzdx, dzdy))
    return np.degrees(slope_rad)


def _slope_color_rgba(slope_deg: np.ndarray) -> np.ndarray:
    degree_stops = np.array([0, 5, 15, 25, 35, 45, 60, 90], dtype=np.float32)
    color_stops = np.array(
        [
            [42, 123, 57],
            [111, 171, 71],
            [191, 197, 80],
            [230, 170, 73],
            [220, 117, 63],
            [188, 71, 55],
            [132, 47, 47],
            [78, 26, 26],
        ],
        dtype=np.float32,
    )

    clamped = np.clip(slope_deg, degree_stops[0], degree_stops[-1])
    r = np.interp(clamped, degree_stops, color_stops[:, 0])
    g = np.interp(clamped, degree_stops, color_stops[:, 1])
    b = np.interp(clamped, degree_stops, color_stops[:, 2])

    rgba = np.zeros((*clamped.shape, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 190
    return rgba


def _rgba_to_data_url(rgba: np.ndarray) -> str:
    image = Image.fromarray(rgba, mode="RGBA")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _quantize_bbox(bbox: dict[str, float]) -> tuple[float, float, float, float]:
    # Quantization increases cache hits while panning.
    return (
        round(bbox["min_lon"], 3),
        round(bbox["max_lon"], 3),
        round(bbox["min_lat"], 3),
        round(bbox["max_lat"], 3),
    )


@lru_cache(maxsize=128)
def _render_overlay_cached(
    min_lon: float,
    max_lon: float,
    min_lat: float,
    max_lat: float,
    grid_size: int,
) -> tuple[str, tuple[float, float, float, float]]:
    wgs84_bbox = _clamp_bbox_wgs84(
        {
            "min_lon": min_lon,
            "max_lon": max_lon,
            "min_lat": min_lat,
            "max_lat": max_lat,
        }
    )
    lv95_bbox = _clamp_bbox_lv95(_bbox_wgs84_to_lv95(wgs84_bbox))

    elevation = _elevation_grid_from_profile(lv95_bbox, grid_size)
    slope_deg = _compute_slope_deg(elevation, lv95_bbox)
    overlay_rgba = _slope_color_rgba(slope_deg)
    overlay_url = _rgba_to_data_url(overlay_rgba)

    bounds = _bbox_lv95_to_wgs84(lv95_bbox)
    return overlay_url, bounds


def overlay_for_bbox(
    bbox: dict[str, float], map_zoom: float
) -> tuple[str, tuple[float, float, float, float], int, dict[str, object]]:
    grid_size = choose_grid_size(map_zoom)
    min_lon, max_lon, min_lat, max_lat = _quantize_bbox(bbox)
    overlay_url, bounds = _render_overlay_cached(min_lon, max_lon, min_lat, max_lat, grid_size)

    wgs84_bbox = _clamp_bbox_wgs84(
        {"min_lon": min_lon, "max_lon": max_lon, "min_lat": min_lat, "max_lat": max_lat}
    )
    lv95_bbox = _clamp_bbox_lv95(_bbox_wgs84_to_lv95(wgs84_bbox))
    x_res_m = (lv95_bbox["max_easting"] - lv95_bbox["min_easting"]) / max(grid_size - 1, 1)
    y_res_m = (lv95_bbox["max_northing"] - lv95_bbox["min_northing"]) / max(grid_size - 1, 1)

    stats: dict[str, object] = {
        "grid_size": grid_size,
        "x_res_m": x_res_m,
        "y_res_m": y_res_m,
        "wgs84_bbox": wgs84_bbox,
        "lv95_bbox": lv95_bbox,
    }
    return overlay_url, bounds, grid_size, stats


def approx_bbox_from_center_zoom(center: dict[str, float], zoom: float) -> dict[str, float]:
    # Fallback approximation for relayout payloads that don't include viewport bounds.
    lon_span = max(0.03, 5.2 / (2 ** max(zoom - 6.0, 0.0)))
    lat_span = max(0.02, 3.6 / (2 ** max(zoom - 6.0, 0.0)))
    return _clamp_bbox_wgs84(
        {
            "min_lon": center["lon"] - lon_span / 2,
            "max_lon": center["lon"] + lon_span / 2,
            "min_lat": center["lat"] - lat_span / 2,
            "max_lat": center["lat"] + lat_span / 2,
        }
    )


def clamp_bbox(bbox: dict[str, float]) -> dict[str, float]:
    return _clamp_bbox_wgs84(bbox)
