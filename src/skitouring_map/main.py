from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

from .terrain import SWITZERLAND_BBOX, SWITZERLAND_CENTER, overlay_for_bbox, wmts_url


def make_steepness_map() -> go.Figure:
    overlay_url, bounds, _grid_size, _stats = overlay_for_bbox(SWITZERLAND_BBOX, 6.6)
    lon_left, lat_top, lon_right, lat_bottom = bounds
    base_layer = wmts_url("ch.swisstopo.pixelkarte-farbe", ext="jpeg")

    fig = go.Figure(
        go.Scattermapbox(
            lat=[SWITZERLAND_CENTER["lat"]],
            lon=[SWITZERLAND_CENTER["lon"]],
            mode="markers",
            marker={"size": 1, "opacity": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.update_layout(
        title="Switzerland steepness map (SwissTopo DEM, computed in Python)",
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        mapbox={
            "style": "white-bg",
            "center": SWITZERLAND_CENTER,
            "zoom": 6.6,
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
    )
    return fig


def main() -> None:
    output_path = Path("switzerland_steepness_map.html")
    fig = make_steepness_map()
    config = {"scrollZoom": True, "displaylogo": False}
    fig.write_html(output_path, include_plotlyjs="cdn", config=config)
    fig.show(config=config)
    print(f"Map written to {output_path.resolve()}")


if __name__ == "__main__":
    main()
