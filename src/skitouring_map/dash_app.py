from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import dash
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, no_update

from .terrain import (
    SWITZERLAND_BBOX,
    SWITZERLAND_CENTER,
    approx_bbox_from_center_zoom,
    overlay_for_bbox,
    wmts_url,
)

MAX_BASEMAP_ZOOM = 19.0
MIN_BASEMAP_ZOOM = 6.0
MAP_BOUNDS = {"west": 5.7, "east": 10.9, "south": 45.6, "north": 48.1}


def _figure_with_overlay(
    center: dict[str, float],
    zoom: float,
    overlay_url: str,
    bounds: tuple[float, float, float, float],
) -> go.Figure:
    lon_left, lat_top, lon_right, lat_bottom = bounds
    base_layer = wmts_url("ch.swisstopo.pixelkarte-farbe", ext="jpeg")
    fig = go.Figure(
        go.Scattermapbox(
            lat=[center["lat"]],
            lon=[center["lon"]],
            mode="markers",
            marker={"size": 1, "opacity": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_layout(
        title="Switzerland steepness map (SwissTopo DEM, viewport recompute)",
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        mapbox={
            "style": "white-bg",
            "center": center,
            "zoom": max(MIN_BASEMAP_ZOOM, min(MAX_BASEMAP_ZOOM, zoom)),
            "layers": [
                {
                    "below": "traces",
                    "sourcetype": "raster",
                    "source": [base_layer],
                    "sourceattribution": "Base map: SwissTopo",
                },
                {
                    "below": "traces",
                    "sourcetype": "image",
                    "source": overlay_url,
                    "coordinates": [
                        [lon_left, lat_top],
                        [lon_right, lat_top],
                        [lon_right, lat_bottom],
                        [lon_left, lat_bottom],
                    ],
                    "opacity": 0.86,
                },
            ],
        },
        uirevision="keep",
    )
    return fig


def _extract_view(relayout_data: dict[str, Any] | None, current_center: dict[str, float], current_zoom: float):
    if not relayout_data:
        return current_center, current_zoom, approx_bbox_from_center_zoom(current_center, current_zoom)

    center = current_center.copy()
    zoom = current_zoom

    if "mapbox.center" in relayout_data:
        center = relayout_data["mapbox.center"]
    elif "mapbox.center.lon" in relayout_data and "mapbox.center.lat" in relayout_data:
        center = {"lon": relayout_data["mapbox.center.lon"], "lat": relayout_data["mapbox.center.lat"]}

    if "mapbox.zoom" in relayout_data:
        zoom = max(MIN_BASEMAP_ZOOM, min(MAX_BASEMAP_ZOOM, float(relayout_data["mapbox.zoom"])))

    derived = relayout_data.get("mapbox._derived", {})
    if isinstance(derived, dict):
        if all(key in derived for key in ("west", "east", "south", "north")):
            bbox = {
                "min_lon": float(derived["west"]),
                "max_lon": float(derived["east"]),
                "min_lat": float(derived["south"]),
                "max_lat": float(derived["north"]),
            }
            return center, zoom, bbox
        coordinates = derived.get("coordinates")
        if isinstance(coordinates, list) and coordinates:
            lons = [point[0] for point in coordinates]
            lats = [point[1] for point in coordinates]
            bbox = {
                "min_lon": float(min(lons)),
                "max_lon": float(max(lons)),
                "min_lat": float(min(lats)),
                "max_lat": float(max(lats)),
            }
            return center, zoom, bbox

    center = {
        "lon": min(MAP_BOUNDS["east"], max(MAP_BOUNDS["west"], center["lon"])),
        "lat": min(MAP_BOUNDS["north"], max(MAP_BOUNDS["south"], center["lat"])),
    }
    return center, max(MIN_BASEMAP_ZOOM, min(MAX_BASEMAP_ZOOM, zoom)), approx_bbox_from_center_zoom(center, zoom)


def create_app() -> dash.Dash:
    initial_overlay_url, initial_bounds, grid_size, stats = overlay_for_bbox(SWITZERLAND_BBOX, 6.6)
    initial_fig = _figure_with_overlay(SWITZERLAND_CENTER, 6.6, initial_overlay_url, initial_bounds)

    app = dash.Dash(__name__)
    app.layout = html.Div(
        [
            dcc.Loading(
                dcc.Graph(
                    id="skitouring-map",
                    figure=initial_fig,
                    config={"scrollZoom": True, "displaylogo": False},
                    style={"height": "90vh"},
                )
            ),
            html.Button(
                "Recompute steepness",
                id="recompute-btn",
                n_clicks=0,
                style={"margin": "0.5rem 0.75rem 0 0.75rem", "padding": "0.35rem 0.75rem"},
            ),
            html.Div(
                f"Initial sample grid: {grid_size}x{grid_size}",
                id="status",
                style={"padding": "0.5rem 0.75rem", "fontFamily": "sans-serif", "fontSize": "0.9rem"},
            ),
        ]
    )

    @app.callback(
        Output("skitouring-map", "figure"),
        Output("status", "children"),
        Input("skitouring-map", "relayoutData"),
        Input("recompute-btn", "n_clicks"),
        State("skitouring-map", "figure"),
        prevent_initial_call=True,
    )
    def recompute_view(relayout_data: dict[str, Any], _n_clicks: int, figure_state: dict[str, Any]):
        mapbox = figure_state.get("layout", {}).get("mapbox", {})
        current_center = mapbox.get("center", SWITZERLAND_CENTER)
        current_zoom = float(mapbox.get("zoom", 6.6))
        trigger = dash.ctx.triggered_id if dash.ctx else "unknown"

        center, zoom, bbox = _extract_view(relayout_data, current_center, current_zoom)
        try:
            overlay_url, bounds, grid_size, stats = overlay_for_bbox(bbox, zoom)
        except Exception as exc:  # pragma: no cover
            print(f"[steepness-debug] trigger={trigger} recompute_failed error={exc}", flush=True)
            return no_update, f"Recompute failed: {exc}"

        wgs84_bbox = stats["wgs84_bbox"]
        lv95_bbox = stats["lv95_bbox"]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(
            "[steepness-debug] "
            f"trigger={trigger} "
            f"time={now} "
            f"zoom={zoom:.2f} "
            f"grid={grid_size}x{grid_size} "
            f"res_m=({stats['x_res_m']:.2f},{stats['y_res_m']:.2f}) "
            f"bbox_wgs84=({wgs84_bbox['min_lon']:.5f},{wgs84_bbox['min_lat']:.5f})-"
            f"({wgs84_bbox['max_lon']:.5f},{wgs84_bbox['max_lat']:.5f}) "
            f"bbox_lv95=({lv95_bbox['min_easting']:.1f},{lv95_bbox['min_northing']:.1f})-"
            f"({lv95_bbox['max_easting']:.1f},{lv95_bbox['max_northing']:.1f})",
            flush=True,
        )

        fig = _figure_with_overlay(center, zoom, overlay_url, bounds)
        status = (
            f"Grid: {grid_size}x{grid_size} | "
            f"res: {stats['x_res_m']:.1f}m x {stats['y_res_m']:.1f}m | "
            f"bbox: {bbox['min_lon']:.3f},{bbox['min_lat']:.3f} to {bbox['max_lon']:.3f},{bbox['max_lat']:.3f}"
        )
        return fig, status

    print(
        "[steepness-debug] "
        f"initial_grid={grid_size}x{grid_size} "
        f"initial_res_m=({stats['x_res_m']:.2f},{stats['y_res_m']:.2f})",
        flush=True,
    )

    return app


def main() -> None:
    app = create_app()
    app.run(debug=False)


if __name__ == "__main__":
    main()
