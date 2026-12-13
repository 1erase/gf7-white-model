"""Footprint extrusion and white-model export (OBJ / DXF)."""

from __future__ import annotations

import math
from pathlib import Path

from .mesh import Mesh

Point2 = tuple[float, float]


def _positive(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive number, got {value}")
    return value


def signed_area(points: list[Point2]) -> float:
    return (
        sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )
        / 2.0
    )


def clean_polygon(points: list[Point2]) -> list[Point2]:
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts.pop()
    deduped: list[Point2] = []
    for p in pts:
        if not deduped or p != deduped[-1]:
            deduped.append(p)
    if len(deduped) < 3:
        raise ValueError("polygon needs at least 3 distinct points")
    if abs(signed_area(deduped)) < 1e-12:
        raise ValueError("polygon area is zero (points may be collinear)")
    if signed_area(deduped) < 0:
        deduped.reverse()
    return deduped


def _point_in_triangle(p: Point2, a: Point2, b: Point2, c: Point2) -> bool:
    def sign(p1: Point2, p2: Point2, p3: Point2) -> float:
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    # Strict interior only: a vertex lying on the ear edge (common with
    # stair-step profiles) must not block clipping that ear.
    return (d1 > 1e-12 and d2 > 1e-12 and d3 > 1e-12) or (
        d1 < -1e-12 and d2 < -1e-12 and d3 < -1e-12
    )


def _segments_cross(p1: Point2, p2: Point2, p3: Point2, p4: Point2) -> bool:
    def orient(a: Point2, b: Point2, c: Point2) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a: Point2, b: Point2, c: Point2) -> bool:
        return (
            min(a[0], c[0]) - 1e-12 <= b[0] <= max(a[0], c[0]) + 1e-12
            and min(a[1], c[1]) - 1e-12 <= b[1] <= max(a[1], c[1]) + 1e-12
        )

    o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
    o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
    if o1 * o2 < -1e-24 and o3 * o4 < -1e-24:
        return True
    # Touching at interior points also makes a diagonal unsafe.
    for o, pt, a, b in ((o1, p3, p1, p2), (o2, p4, p1, p2), (o3, p1, p3, p4), (o4, p2, p3, p4)):
        if abs(o) <= 1e-12 and on_segment(a, pt, b) and pt not in (a, b):
            return True
    return False


def prism(points: list[Point2], height: float, base_z: float = 0.0, name: str = "prism") -> Mesh:
    """Extrude a footprint polygon vertically. The workhorse for buildings."""
    height = _positive(height, "height")
    pts = clean_polygon(points)
    mesh = Mesh(name=name)
    bottom = [mesh.add_vertex((x, y, base_z)) for x, y in pts]
    top = [mesh.add_vertex((x, y, base_z + height)) for x, y in pts]
    for a, b, c in triangulate(pts):
        mesh.add_face(bottom[a], bottom[c], bottom[b])  # facing down
        mesh.add_face(top[a], top[b], top[c])  # facing up
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        mesh.add_quad(bottom[i], bottom[j], top[j], top[i])
    return mesh


def triangulate(pts: list[Point2]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation; input must be CCW (see clean_polygon)."""
    remaining = list(range(len(pts)))
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(remaining) > 3:
        guard += 1
        if guard > 10000:
            raise ValueError("polygon triangulation failed (self-intersecting polygon?)")
        clipped = False
        for pos in range(len(remaining)):
            i_prev, i_cur = remaining[pos - 1], remaining[pos]
            i_next = remaining[(pos + 1) % len(remaining)]
            a, b, c = pts[i_prev], pts[i_cur], pts[i_next]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12 or area2 <= 1e-12:
                continue
            others = [pts[j] for j in remaining if j not in (i_prev, i_cur, i_next)]
            if any(_point_in_triangle(p, a, b, c) for p in others):
                continue
            # The ear diagonal a-c must stay inside the remaining polygon:
            # reject ears whose diagonal crosses or touches another edge.
            edges = [
                (pts[remaining[k]], pts[remaining[(k + 1) % len(remaining)]])
                for k in range(len(remaining))
            ]
            if any(
                _segments_cross(a, c, e1, e2)
                for e1, e2 in edges
                if e1 not in (a, b, c) and e2 not in (a, b, c)
            ):
                continue
            triangles.append((i_prev, i_cur, i_next))
            remaining.pop(pos)
            clipped = True
            break
        if not clipped:
            raise ValueError("polygon triangulation failed (self-intersecting polygon?)")
    triangles.append((remaining[0], remaining[1], remaining[2]))
    return triangles


def _point_in_ring(p: Point2, ring: list[Point2]) -> bool:
    inside = False
    for k in range(len(ring)):
        x1, y1 = ring[k]
        x2, y2 = ring[(k + 1) % len(ring)]
        if (y1 > p[1]) != (y2 > p[1]):
            x_in = x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1)
            if p[0] < x_in:
                inside = not inside
    return inside


def _bridge_holes(outer: list[Point2], holes: list[list[Point2]]) -> list[Point2]:
    """Merge hole rings into the outer ring with bridge edges for triangulation."""
    combined = list(outer)
    for hole in holes:
        hi = max(range(len(hole)), key=lambda i: hole[i][0])
        h = hole[hi]
        hole_rot = hole[hi:] + hole[:hi]
        best: tuple[float, int] | None = None
        for vi, v in enumerate(combined):
            blocked = False
            for ring, anchor in ((combined, v), (hole, h)):
                n = len(ring)
                for k in range(n):
                    e1, e2 = ring[k], ring[(k + 1) % n]
                    if anchor in (e1, e2):
                        continue
                    if _segments_cross(h, v, e1, e2):
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue
            mid = ((h[0] + v[0]) / 2, (h[1] + v[1]) / 2)
            if not _point_in_ring(mid, outer) or _point_in_ring(mid, hole):
                continue
            dist = (h[0] - v[0]) ** 2 + (h[1] - v[1]) ** 2
            if best is None or dist < best[0]:
                best = (dist, vi)
        if best is None:
            raise ValueError("could not bridge courtyard hole to outer footprint")
        vi = best[1]
        combined = combined[: vi + 1] + hole_rot + [h, combined[vi]] + combined[vi + 1 :]
    return combined


def prism_with_holes(
    outer: list[Point2],
    holes: list[list[Point2]],
    height: float,
    base_z: float = 0.0,
    name: str = "prism",
) -> Mesh:
    """Extrude a footprint with courtyard holes into a closed solid."""
    if not holes:
        return prism(outer, height, base_z, name)
    height = _positive(height, "height")
    outer_pts = clean_polygon(outer)
    hole_pts: list[list[Point2]] = []
    for hole in holes:
        pts = [(float(x), float(y)) for x, y in hole]
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts.pop()
        if len(pts) < 3 or abs(signed_area(pts)) < 1e-12:
            raise ValueError("hole ring needs at least 3 points with non-zero area")
        if signed_area(pts) > 0:
            pts.reverse()  # holes are CW
        hole_pts.append(pts)
    combined = _bridge_holes(outer_pts, hole_pts)
    mesh = Mesh(name=name)
    bottom: dict[Point2, int] = {}
    top: dict[Point2, int] = {}

    def vertex(store: dict[Point2, int], p: Point2, z: float) -> int:
        if p not in store:
            store[p] = mesh.add_vertex((p[0], p[1], z))
        return store[p]

    for a, b, c in triangulate(combined):
        pa, pb, pc = combined[a], combined[b], combined[c]
        mesh.add_face(
            vertex(bottom, pa, base_z), vertex(bottom, pc, base_z), vertex(bottom, pb, base_z)
        )
        mesh.add_face(
            vertex(top, pa, base_z + height),
            vertex(top, pb, base_z + height),
            vertex(top, pc, base_z + height),
        )
    for ring in [outer_pts, *hole_pts]:
        n = len(ring)
        for i in range(n):
            p, q = ring[i], ring[(i + 1) % n]
            mesh.add_quad(
                vertex(bottom, p, base_z),
                vertex(bottom, q, base_z),
                vertex(top, q, base_z + height),
                vertex(top, p, base_z + height),
            )
    return mesh


def _fmt(v: float) -> str:
    return f"{v:.6f}".rstrip("0").rstrip(".") or "0"


def write_obj(meshes: list[Mesh], path: str | Path) -> None:
    lines = ["# gf7 white model (LOD1), units: metres"]
    offset = 0
    for mesh in meshes:
        lines.append(f"g {mesh.name}")
        lines.extend(f"v {_fmt(x)} {_fmt(y)} {_fmt(z)}" for x, y, z in mesh.vertices)
        lines.extend(
            f"f {a + 1 + offset} {b + 1 + offset} {c + 1 + offset}" for a, b, c in mesh.faces
        )
        offset += len(mesh.vertices)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dxf(meshes: list[Mesh], path: str | Path) -> None:
    """Minimal DXF with one 3DFACE per triangle, layer = building id."""
    out: list[str] = []

    def pair(code: int, value: object) -> None:
        out.extend([str(code), str(value)])

    pair(0, "SECTION")
    pair(2, "ENTITIES")
    for mesh in meshes:
        layer = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in mesh.name)[:31]
        for face in mesh.faces:
            pair(0, "3DFACE")
            pair(8, layer or "WHITE_MODEL")
            for corner, idx in enumerate(face):
                x, y, z = mesh.vertices[idx]
                pair(10 + corner, _fmt(x))
                pair(20 + corner, _fmt(y))
                pair(30 + corner, _fmt(z))
            x, y, z = mesh.vertices[face[2]]
            pair(13, _fmt(x))
            pair(23, _fmt(y))
            pair(33, _fmt(z))
    pair(0, "ENDSEC")
    pair(0, "EOF")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def write_model(meshes: list[Mesh], path: str | Path) -> None:
    suffix = Path(path).suffix.lower()
    if suffix == ".obj":
        write_obj(meshes, path)
    elif suffix == ".dxf":
        write_dxf(meshes, path)
    else:
        raise ValueError(f"unsupported output format {suffix!r}; use .obj or .dxf")
