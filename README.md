## Switzerland Steepness Map (SwissTopo DEM + Plotly)

This project computes a terrain steepness map in Python using SwissTopo elevation data:
- queries SwissTopo elevation profiles (`api3.geo.admin.ch/rest/services/profile.json`)
- builds a DEM grid for the current map viewport
- computes slope in degrees (`numpy.gradient`)
- colors slope by degree classes
- overlays the computed raster in Plotly on top of SwissTopo base tiles

## Run Static Export

```bash
uv sync
uv run skitouring-map
```

Or:

```bash
uv run python main.py
```

Output:
- `switzerland_steepness_map.html`

## Run Dash (Recompute on Zoom/Pan)

```bash
uv sync
uv run skitouring-map-dash
```

Then open `http://127.0.0.1:8050`.

What this does:
- listens to map `relayoutData` (zoom/pan)
- recomputes steepness only for the current viewport
- increases sample grid with zoom (finer steepness at higher zoom)
- caches rows and overlays to avoid recomputing identical views

## Notes

- Base map is SwissTopo (`ch.swisstopo.pixelkarte-farbe`).
- Steepness is computed from SwissTopo elevation API values (not pre-rendered steepness layers).
- Coordinate transforms are done with `pyproj` (WGS84 <-> LV95).
