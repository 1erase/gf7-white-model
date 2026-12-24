# LOD1 buildings from stereo elevation grids

Extract footprints, roof heights and untextured 3D models from aligned DSM and DTM grids. The inputs can come from stereo satellite imagery, aerial photogrammetry or lidar. Process the image pair in photogrammetry software first. This Python CLI starts with Esri ASCII elevation grids and exports GeoJSON, OBJ, DXF and CSV.

[View the synthetic benchmark](https://1erase.github.io/geo3d-quick-viewer/) by selecting **DSM benchmark** and locating **B0001**. The original package and command names remain unchanged.

## Reproduce the calibration case

After installing the CLI, run these commands from the repository root.

~~~sh
python examples/make_synthetic.py out --with-36p5
gf7white extract --dsm out/dsm.asc --dtm out/dtm.asc --out-geojson out/buildings.geojson
~~~

Expect four buildings including the 36.5 m calibration block. [Grok Geo Inspector](https://github.com/1erase/grok-geo-inspector) can check this export offline. All inputs in this example are generated locally.

## Where It Fits in the Photogrammetry Pipeline
```
Stereo Satellite / Aerial Imagery Pairs
  -> Photogrammetry Suite: RPC orientation, epipolar resampling, dense matching -> DSM / DTM
  -> GIS Preprocessing: Co-register DSM & DTM to identical projected extent/resolution -> Esri ASCII Grid (.asc)
  -> gf7-white-model: nDSM = DSM - DTM -> height thresholding -> connected components
                      -> contour tracing (with interior courtyard holes) -> percentile roof height -> LOD1 extrusion
  -> Downstream QA & Visualization:
       * grok-geo-inspector (deterministic + xAI Grok spatial QA)
       * geo3d-quick-viewer / QGIS / AutoCAD overlay inspection
```
This tool intentionally focuses on making the post-DSM **extraction, measurement, and watertight LOD1 meshing** stage deterministic, inspectable, and reproducible without heavy GDAL/deep-learning runtime dependencies. Elevated non-building objects (tree canopies, cranes, temporary structures) above the height threshold should be filtered via `--exclude-mask` (e.g., an NDVI vegetation mask), `--min-area`, or downstream QA.
## Installation
```bash
uv tool install .
# Or run directly from source:
PYTHONPATH=src python3 -m gf7_white_model.cli --help
```
## Quick Start (Synthetic Benchmark Scene)
```bash
python3 examples/make_synthetic.py out
gf7white inspect --dsm out/dsm.asc --dtm out/dtm.asc
gf7white extract --dsm out/dsm.asc --dtm out/dtm.asc \
  --out-geojson out/buildings.geojson \
  --out-model out/white_model.obj \
  --out-csv out/report.csv
```
The synthetic benchmark scene contains a 33m tower, a 15m L-shaped block, an 8m warehouse, and scattered tree canopies — `gf7white` extracts the 3 buildings cleanly while filtering out canopy clusters below the minimum area threshold.
## Production Raster Usage
```bash
# DSM and DTM must share the same projected CRS (meters), extent, and cell size
gf7white extract --dsm tile_dsm.asc --dtm tile_dtm.asc \
  --min-height 2.5 --min-area 50 \
  --exclude-mask vegetation_ndvi_mask.asc \
  --out-geojson buildings.geojson \
  --out-model white_model.dxf \
  --out-csv report.csv
```
### Key Parameters
- `--min-height`: nDSM elevation threshold in meters (default: `2.5`).
- `--min-area`: Minimum building footprint area in $\text{m}^2$ (default: `30.0`) to reject canopy and DSM speckle noise.
- `--height-percentile`: Roof height percentile across component pixels (default: `90.0`), robust against edge drop-offs and rooftop HVAC clutter.
- `--regularize-fill`: Replace high-fill-ratio footprints (e.g., `>= 0.85`) with their bounding rectangle for clean industrial blocks.
- `--simplify`: Topology-preserving Douglas-Peucker simplification tolerance in meters to reduce stair-step raster vertices without introducing self-intersections or courtyard collisions.
- `--base-mode`: `zero` (default, places bases at $Z=0$ for CAD assembly) or `ground` (places bases at local terrain elevation).
- Omit `--dtm` in flat terrain to estimate ground elevation automatically from a low DSM percentile (`--ground-percentile`).
## Direct Extrusion from Existing GeoJSON Footprints
Already have footprints from manual digitization, segmentation models, or OpenStreetMap with height attributes (`height_m`, `height`, or `floors`)?
```bash
gf7white extrude footprints.geojson -o white_model.obj
```
WGS84 lon/lat coordinates are automatically projected to local meters; planar projected coordinates are used directly.
## Outputs
- **GeoJSON**: Polygon features enriched with `height_m`, `base_elev_m`, `roof_elev_m`, `area_m2`, `floors_est`, `fill_ratio`, and heuristic `confidence` (interior courtyard holes preserved).
- **OBJ / DXF**: Per-building grouped/layered LOD1 solids verified for closed manifold integrity prior to export.
- **CSV**: Per-building tabular QA summary.
## Testing
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
## License
Released under the [MIT License](LICENSE).
