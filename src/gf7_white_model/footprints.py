"""Extrude existing building footprints (GeoJSON) into a white model.

Use this when footprints come from elsewhere (manual digitising on an
orthophoto, a segmentation model, OSM, ...) and heights are in properties.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .geometry import Point2, prism_with_holes
from .mesh import Mesh

HEIGHT_KEYS = ("height_m", "building_height", "height", "HEIGHT", "Height", "h")
BASE_KEYS = ("base_elev_m", "base_elev", "ground_elev_m", "base_z")
FLOOR_KEYS = ("floors", "FLOORS", "levels", "building:levels", "floor", "floors_est")


def _first_finite_number(props: dict, keys: tuple[str, ...], positive_only: bool = False) -> float | None:
    for key in keys:
        value = props.get(key)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        if positive_only and num <= 0:
            continue
        return num
    return None


def _xy(coord: object) -> Point2:
    if not isinstance(coord, (list, tuple)) or len(coord) < 2:
        raise ValueError("GeoJSON coordinate position must contain at least [x, y]")
    for comp in coord:
        if isinstance(comp, bool) or not isinstance(comp, (int, float)) or not math.isfinite(float(comp)):
            raise ValueError("GeoJSON coordinate values must be finite numbers")
    return (float(coord[0]), float(coord[1]))


def _format_feature_id(raw: object) -> str | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        return str(int(raw)) if raw.is_integer() else str(raw)
    text = str(raw).strip()
    return text if text else None


def _rings(geometry: dict) -> list[tuple[list[Point2], list[list[Point2]]]]:
    """Return [(outer ring, hole rings), ...] for Polygon/MultiPolygon (supports 2D and 3D positions)."""
    if not isinstance(geometry, dict):
        raise ValueError("Feature geometry must be a JSON object or null")
    kind = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if coords is None:
        return []
    if kind in ("Polygon", "MultiPolygon") and not isinstance(coords, (list, tuple)):
        raise ValueError(f"{kind} coordinates must be an array")
    polygons = (
        [coords] if kind == "Polygon" and coords else (coords if kind == "MultiPolygon" else [])
    )
    result = []
    for poly in polygons:
        if not poly:
            continue
        if not isinstance(poly, (list, tuple)) or not isinstance(poly[0], (list, tuple)):
            raise ValueError("Polygon rings must be arrays of coordinate positions")
        if len(poly[0]) == 0:
            continue
        outer = [_xy(pt) for pt in poly[0]]
        holes: list[list[Point2]] = []
        for ring in poly[1:]:
            if not isinstance(ring, (list, tuple)):
                raise ValueError("Polygon interior hole ring must be an array of positions")
            if len(ring) == 0:
                continue
            holes.append([_xy(pt) for pt in ring])
        result.append((outer, holes))
    return result


def _looks_like_lonlat(rings: list[list[Point2]]) -> bool:
    points = [p for ring in rings for p in ring]
    if not points:
        return False
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    max_ring_span = 0.0
    for ring in rings:
        if len(ring) >= 2:
            rxs = [p[0] for p in ring]
            rys = [p[1] for p in ring]
            max_ring_span = max(max_ring_span, max(rxs) - min(rxs), max(rys) - min(rys))
    return (
        all(-180 <= x <= 180 for x in xs)
        and all(-90 <= y <= 90 for y in ys)
        and max_ring_span < 0.5
        and max(xs) - min(xs) < 5
        and max(ys) - min(ys) < 5
    )


def extrude_geojson(
    data: dict,
    default_height: float | None = None,
    floor_height: float = 3.0,
    coord_mode: str = "auto",
    base_mode: str = "zero",
) -> tuple[list[Mesh], dict]:
    if coord_mode not in ("auto", "projected", "lonlat"):
        raise ValueError(f"coord_mode must be 'auto', 'projected', or 'lonlat', got {coord_mode!r}")
    if base_mode not in ("ground", "zero"):
        raise ValueError(f"base_mode must be 'ground' or 'zero', got {base_mode!r}")
    if not isinstance(data, dict):
        raise ValueError("GeoJSON root must be a JSON object")
    features = data.get("features")
    if data.get("type") == "Feature":
        features = [data]
    elif data.get("type") in ("Polygon", "MultiPolygon"):
        features = [{"type": "Feature", "properties": {}, "geometry": data}]
    if not isinstance(features, list) or not features or not all(isinstance(f, dict) for f in features):
        raise ValueError("GeoJSON must be a FeatureCollection with Feature objects")
    if floor_height is None or isinstance(floor_height, bool) or not math.isfinite(float(floor_height)) or floor_height <= 0:
        raise ValueError("floor_height must be a positive finite number")
    if default_height is not None and (
        isinstance(default_height, bool) or not math.isfinite(float(default_height)) or default_height <= 0
    ):
        raise ValueError("default_height must be a positive finite number")
    parsed: list[tuple[str, list[Point2], list[list[Point2]], float, float]] = []
    skipped = 0
    holes_preserved = 0
    all_rings: list[list[Point2]] = []
    for i, feature in enumerate(features):
        raw_geom = feature.get("geometry")
        if raw_geom is None:
            skipped += 1
            continue
        rings = _rings(raw_geom)
        if not rings:
            skipped += 1
            continue
        raw_props = feature.get("properties")
        props = raw_props if isinstance(raw_props, dict) else {}
        height = _first_finite_number(props, HEIGHT_KEYS, positive_only=True)
        if height is None:
            floors = _first_finite_number(props, FLOOR_KEYS, positive_only=True)
            height = floors * floor_height if floors is not None else default_height
        if height is None or height <= 0:
            skipped += 1
            continue
        base_val = _first_finite_number(props, BASE_KEYS, positive_only=False)
        base = base_val if base_val is not None else 0.0
        resolved_id = (
            _format_feature_id(feature.get("id"))
            or _format_feature_id(props.get("id"))
            or _format_feature_id(props.get("feature_id"))
            or _format_feature_id(props.get("name"))
            or f"B{i + 1:04d}"
        )
        name = resolved_id
        for j, (ring, holes) in enumerate(rings):
            holes_preserved += len(holes)
            parsed.append(
                (name if len(rings) == 1 else f"{name}_{j + 1}", ring, holes, height, base)
            )
            all_rings.append(ring)
            all_rings.extend(holes)
    if not parsed:
        raise ValueError(
            "no usable footprints: need Polygon geometry and a height "
            f"({HEIGHT_KEYS}) or floors ({FLOOR_KEYS}), or pass a default height"
        )
    lonlat = coord_mode == "lonlat" or (coord_mode == "auto" and _looks_like_lonlat(all_rings))
    origin = None
    if lonlat:
        points = [p for ring in all_rings for p in ring]
        if not points:
            raise ValueError("GeoJSON footprints contain no coordinates")
        lon0 = sum(p[0] for p in points) / len(points)
        lat0 = sum(p[1] for p in points) / len(points)
        origin = (lon0, lat0)
        kx = 111_320.0 * math.cos(math.radians(lat0))
        ky = 110_540.0

        def convert(ring: list[Point2]) -> list[Point2]:
            return [((x - lon0) * kx, (y - lat0) * ky) for x, y in ring]

    else:

        def convert(ring: list[Point2]) -> list[Point2]:
            return ring

    meshes = []
    for name, ring, holes, height, base in parsed:
        base_z = base if base_mode == "ground" else 0.0
        try:
            meshes.append(
                prism_with_holes(convert(ring), [convert(h) for h in holes], height, base_z, name)
            )
        except ValueError as exc:
            raise ValueError(f"feature {name!r}: {exc}") from exc
    report = {
        "buildings": len(meshes),
        "skipped_features": skipped,
        "holes_preserved": holes_preserved,
        "coordinate_mode": "lonlat->local metres" if lonlat else "projected metres (assumed)",
        "origin_lonlat": origin,
        "total_volume_m3": round(sum(m.signed_volume() for m in meshes), 1),
    }
    return meshes, report


def load_geojson(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("GeoJSON root must be a JSON object")
    return data
