"""Extract LOD1 white-model buildings from a DSM (e.g. GF-7 stereo DSM).

Pipeline: nDSM = DSM - DTM -> height threshold -> connected components ->
rectilinear footprint tracing -> robust roof-height estimate -> extrusion.
This is a classical, inspectable pipeline; it does not replace footprint
segmentation/deep learning or manual QC against the orthophoto.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .geometry import Point2, prism_with_holes, signed_area
from .grid import AsciiGrid, percentile
from .mesh import Mesh


@dataclass
class Building:
    id: str
    footprint: list[Point2]  # outer ring, CCW, CRS metres, not closed
    holes: list[list[Point2]] = field(default_factory=list)
    height_m: float = 0.0
    base_elev_m: float = 0.0
    area_m2: float = 0.0
    cell_count: int = 0
    fill_ratio: float = 1.0
    height_median_m: float = 0.0
    height_max_m: float = 0.0
    height_std_m: float = 0.0
    confidence: str = "medium"

    @property
    def roof_elev_m(self) -> float:
        return self.base_elev_m + self.height_m

    @property
    def floors_est(self) -> int:
        return max(1, round(self.height_m / 3.0))

    def properties(self) -> dict:
        return {
            "id": self.id,
            "height_m": round(self.height_m, 2),
            "base_elev_m": round(self.base_elev_m, 2),
            "roof_elev_m": round(self.roof_elev_m, 2),
            "area_m2": round(self.area_m2, 1),
            "floors_est": self.floors_est,
            "fill_ratio": round(self.fill_ratio, 3),
            "height_median_m": round(self.height_median_m, 2),
            "height_max_m": round(self.height_max_m, 2),
            "height_std_m": round(self.height_std_m, 2),
            "confidence": self.confidence,
            "lod": "LOD1 white model",
        }

    def to_mesh(self, base_mode: str = "ground") -> Mesh:
        base_z = self.base_elev_m if base_mode == "ground" else 0.0
        return prism_with_holes(self.footprint, self.holes, self.height_m, base_z, self.id)


def compute_ndsm(
    dsm: AsciiGrid,
    dtm: AsciiGrid | None = None,
    ground_percentile: float = 5.0,
) -> tuple[list[list[float | None]], float]:
    """Return (nDSM grid, assumed ground elevation when no DTM is given)."""
    if dtm is not None:
        dsm.check_compatible(dtm, "DTM")
        ndsm = [
            [
                None
                if dsm.values[r][c] is None or dtm.values[r][c] is None
                else dsm.values[r][c] - dtm.values[r][c]  # type: ignore[operator]
                for c in range(dsm.ncols)
            ]
            for r in range(dsm.nrows)
        ]
        return ndsm, 0.0
    ground = percentile(sorted(dsm.valid_values()), ground_percentile)
    ndsm = [[None if v is None else v - ground for v in row] for row in dsm.values]
    return ndsm, ground


def _components(mask: list[list[bool]]) -> list[list[tuple[int, int]]]:
    nrows, ncols = len(mask), len(mask[0]) if mask else 0
    seen = [[False] * ncols for _ in range(nrows)]
    components: list[list[tuple[int, int]]] = []
    for r in range(nrows):
        for c in range(ncols):
            if not mask[r][c] or seen[r][c]:
                continue
            cells: list[tuple[int, int]] = []
            queue = deque([(r, c)])
            seen[r][c] = True
            while queue:
                cr, cc = queue.popleft()
                cells.append((cr, cc))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < nrows and 0 <= nc < ncols and mask[nr][nc] and not seen[nr][nc]:
                        seen[nr][nc] = True
                        queue.append((nr, nc))
            components.append(cells)
    return components


def trace_footprint(
    grid: AsciiGrid, cells: list[tuple[int, int]]
) -> tuple[list[Point2], list[list[Point2]]]:
    """Trace rectilinear boundary loops of a set of cells.

    Returns (outer ring CCW, hole rings CW), collinear points removed.
    """
    cell_set = set(cells)
    edges: dict[Point2, list[Point2]] = defaultdict(list)
    for r, c in cells:
        x0, y0, x1, y1 = grid.cell_bounds(r, c)
        if (r + 1, c) not in cell_set:  # south neighbour absent
            edges[(x0, y0)].append((x1, y0))
        if (r, c + 1) not in cell_set:  # east
            edges[(x1, y0)].append((x1, y1))
        if (r - 1, c) not in cell_set:  # north
            edges[(x1, y1)].append((x0, y1))
        if (r, c - 1) not in cell_set:  # west
            edges[(x0, y1)].append((x0, y0))
    loops: list[list[Point2]] = []
    while edges:
        start = next(iter(edges))
        loop = [start]
        current = start
        while True:
            nxt_list = edges.get(current)
            if not nxt_list:
                break
            nxt = nxt_list.pop()
            if not nxt_list:
                del edges[current]
            if nxt == start:
                break
            loop.append(nxt)
            current = nxt
        if len(loop) >= 4:
            loops.append(_remove_collinear(loop))
    if not loops:
        raise ValueError("could not trace footprint")
    loops.sort(key=lambda ring: abs(signed_area(ring)), reverse=True)
    outer = loops[0]
    if signed_area(outer) < 0:
        outer.reverse()
    holes = [ring for ring in loops[1:] if abs(signed_area(ring)) > grid.cellsize**2]
    return outer, holes


def _remove_collinear(ring: list[Point2]) -> list[Point2]:
    changed = True
    pts = list(ring)
    while changed and len(pts) > 4:
        changed = False
        kept: list[Point2] = []
        n = len(pts)
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cross) < 1e-12:
                changed = True
                continue
            kept.append(b)
        pts = kept
    return pts


def simplify_ring(ring: list[Point2], tolerance: float) -> list[Point2]:
    """Douglas-Peucker simplification of a closed ring (tolerance in metres)."""
    if tolerance <= 0 or len(ring) <= 4:
        return ring
    pts = ring + [ring[0]]

    def dp(points: list[Point2]) -> list[Point2]:
        if len(points) <= 2:
            return points
        a, b = points[0], points[-1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        worst, worst_i = -1.0, 0
        for i in range(1, len(points) - 1):
            p = points[i]
            dist = (
                abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / length
                if length > 0
                else math.hypot(p[0] - a[0], p[1] - a[1])
            )
            if dist > worst:
                worst, worst_i = dist, i
        if worst <= tolerance:
            return [a, b]
        left = dp(points[: worst_i + 1])
        right = dp(points[worst_i:])
        return left[:-1] + right

    simplified = dp(pts)
    if simplified and simplified[0] == simplified[-1]:
        simplified.pop()
    return simplified if len(simplified) >= 3 else ring


def extract_buildings(
    dsm: AsciiGrid,
    dtm: AsciiGrid | None = None,
    exclude_mask: AsciiGrid | None = None,
    min_height: float = 2.5,
    max_height: float = 250.0,
    min_area: float = 30.0,
    ground_percentile: float = 5.0,
    height_percentile: float = 90.0,
    simplify_tolerance: float = 0.0,
    regularize_fill: float = 0.0,
) -> tuple[list[Building], dict]:
    """Extract buildings; returns (buildings, run report)."""
    if min_height <= 0 or max_height <= min_height:
        raise ValueError("require 0 < min_height < max_height")
    if exclude_mask is not None:
        dsm.check_compatible(exclude_mask, "exclude mask")
    ndsm, ground = compute_ndsm(dsm, dtm, ground_percentile)
    mask = [
        [
            ndsm[r][c] is not None
            and min_height <= ndsm[r][c] <= max_height  # type: ignore[operator]
            and not (
                exclude_mask is not None
                and exclude_mask.values[r][c] is not None
                and exclude_mask.values[r][c] > 0  # type: ignore[operator]
            )
            for c in range(dsm.ncols)
        ]
        for r in range(dsm.nrows)
    ]
    cell_area = dsm.cellsize**2
    buildings: list[Building] = []
    rejected_small = 0
    for cells in _components(mask):
        area = len(cells) * cell_area
        if area < min_area:
            rejected_small += 1
            continue
        heights = sorted(ndsm[r][c] for r, c in cells)  # type: ignore[type-var]
        height = percentile(heights, height_percentile)
        mean_h = sum(heights) / len(heights)
        std_h = math.sqrt(sum((h - mean_h) ** 2 for h in heights) / len(heights))
        if dtm is not None:
            bases = sorted(dtm.values[r][c] for r, c in cells if dtm.values[r][c] is not None)
            base = percentile(bases, 50) if bases else 0.0
        else:
            base = ground
        outer, holes = trace_footprint(dsm, cells)
        rows = [r for r, _ in cells]
        cols = [c for _, c in cells]
        bbox_area = (max(cols) - min(cols) + 1) * (max(rows) - min(rows) + 1) * cell_area
        fill = area / bbox_area if bbox_area else 0.0
        footprint = outer
        if regularize_fill and fill >= regularize_fill:
            x0, y0, _, _ = dsm.cell_bounds(max(rows), min(cols))
            _, _, x1, y1 = dsm.cell_bounds(min(rows), max(cols))
            footprint = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            holes = []
        footprint = simplify_ring(footprint, simplify_tolerance)
        cv = std_h / mean_h if mean_h else 1.0
        confidence = (
            "high"
            if fill >= 0.7 and cv <= 0.25
            else ("medium" if fill >= 0.45 and cv <= 0.5 else "low")
        )
        buildings.append(
            Building(
                id=f"B{len(buildings) + 1:04d}",
                footprint=footprint,
                holes=holes,
                height_m=height,
                base_elev_m=base,
                area_m2=area,
                cell_count=len(cells),
                fill_ratio=fill,
                height_median_m=percentile(heights, 50),
                height_max_m=heights[-1],
                height_std_m=std_h,
                confidence=confidence,
            )
        )
    buildings.sort(key=lambda b: -b.area_m2)
    for i, building in enumerate(buildings, 1):
        building.id = f"B{i:04d}"
    report = {
        "buildings": len(buildings),
        "rejected_small_components": rejected_small,
        "min_height_m": min_height,
        "min_area_m2": min_area,
        "height_percentile": height_percentile,
        "ground_elev_m_assumed": None if dtm is not None else round(ground, 3),
        "cellsize_m": dsm.cellsize,
        "total_footprint_area_m2": round(sum(b.area_m2 for b in buildings), 1),
    }
    return buildings, report


def buildings_to_geojson(buildings: list[Building]) -> dict:
    features = []
    for b in buildings:
        rings = [b.footprint, *b.holes]
        coords = [[list(p) for p in ring] + [list(ring[0])] for ring in rings]
        features.append(
            {
                "type": "Feature",
                "id": b.id,
                "properties": b.properties(),
                "geometry": {"type": "Polygon", "coordinates": coords},
            }
        )
    return {"type": "FeatureCollection", "features": features}
