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


def _orient(a: Point2, b: Point2, c: Point2) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def signed_area(points: list[Point2]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    x0, y0 = points[0]
    total = 0.0
    for i in range(n):
        ax, ay = points[i][0] - x0, points[i][1] - y0
        bx, by = points[(i + 1) % n][0] - x0, points[(i + 1) % n][1] - y0
        total += ax * by - bx * ay
    return total / 2.0


def _segments_intersect_any(p1: Point2, p2: Point2, p3: Point2, p4: Point2, eps: float = 1e-7) -> bool:
    """Return True if closed segments p1-p2 and p3-p4 share any point (crossing, touch, or overlap)."""
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0]) - eps
        or max(p3[0], p4[0]) < min(p1[0], p2[0]) - eps
        or max(p1[1], p2[1]) < min(p3[1], p4[1]) - eps
        or max(p3[1], p4[1]) < min(p1[1], p2[1]) - eps
    ):
        return False

    len12 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    len34 = math.hypot(p4[0] - p3[0], p4[1] - p3[1])

    def on_seg(a: Point2, b: Point2, c: Point2) -> bool:
        return (
            min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
        )

    if len12 <= eps and len34 <= eps:
        return math.hypot(p3[0] - p1[0], p3[1] - p1[1]) <= eps
    if len12 <= eps:
        return abs(_orient(p3, p4, p1)) <= eps * len34 and on_seg(p3, p4, p1)
    if len34 <= eps:
        return abs(_orient(p1, p2, p3)) <= eps * len12 and on_seg(p1, p2, p3)

    def ori(a: Point2, b: Point2, c: Point2, seg_len: float) -> int:
        v = _orient(a, b, c)
        tol = eps * seg_len
        if abs(v) <= tol:
            return 0
        return 1 if v > tol else -1

    o1, o2 = ori(p1, p2, p3, len12), ori(p1, p2, p4, len12)
    o3, o4 = ori(p3, p4, p1, len34), ori(p3, p4, p2, len34)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if o1 == 0 and on_seg(p1, p2, p3):
        return True
    if o2 == 0 and on_seg(p1, p2, p4):
        return True
    if o3 == 0 and on_seg(p3, p4, p1):
        return True
    if o4 == 0 and on_seg(p3, p4, p2):
        return True
    return False


def ring_self_intersects(points: list[Point2], eps: float = 1e-7) -> bool:
    """Return True if a closed ring (without repeated closing vertex) self-intersects or folds back."""
    n = len(points)
    if n < 3:
        return False
    x0, y0 = points[0]
    local = [(p[0] - x0, p[1] - y0) for p in points]

    # 1. Adjacent 180-degree collinear fold-backs (zero-angle spikes)
    for i in range(n):
        a, b, c = local[(i - 1) % n], local[i], local[(i + 1) % n]
        ux, uy = b[0] - a[0], b[1] - a[1]
        vx, vy = c[0] - b[0], c[1] - b[1]
        lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
        if lu <= eps or lv <= eps:
            return True
        if ux * vx + uy * vy < 0.0:
            cross_abs = abs(ux * vy - uy * vx)
            if min(cross_abs / lu, cross_abs / lv) <= eps:
                return True

    if n < 4:
        return False

    # 2. Non-adjacent edge intersections via X-sorted sweep
    records = []
    for i in range(n):
        p1, p2 = local[i], local[(i + 1) % n]
        records.append((min(p1[0], p2[0]), max(p1[0], p2[0]), i, p1, p2))
    records.sort(key=lambda r: r[0])

    for a_pos in range(n):
        _, max_xa, i, a1, a2 = records[a_pos]
        for b_pos in range(a_pos + 1, n):
            min_xb, _, j, b1, b2 = records[b_pos]
            if min_xb > max_xa + eps:
                break
            diff = abs(i - j)
            if diff <= 1 or diff == n - 1:
                continue
            if _segments_intersect_any(a1, a2, b1, b2, eps):
                return True
    return False


def rings_intersect(ring_a: list[Point2], ring_b: list[Point2], eps: float = 1e-7) -> bool:
    """Return True if any edge of ring_a touches or crosses any edge of ring_b."""
    if not ring_a or not ring_b:
        return False
    x0, y0 = ring_a[0]
    la = [(p[0] - x0, p[1] - y0) for p in ring_a]
    lb = [(p[0] - x0, p[1] - y0) for p in ring_b]
    na, nb = len(la), len(lb)
    for i in range(na):
        a1, a2 = la[i], la[(i + 1) % na]
        for j in range(nb):
            b1, b2 = lb[j], lb[(j + 1) % nb]
            if _segments_intersect_any(a1, a2, b1, b2, eps):
                return True
    return False


def clean_ring(points: list[Point2], *, ccw: bool = True, eps: float = 1e-7) -> list[Point2]:
    """Validate finite coordinates, strip zero-length duplicate edges, check topology, and orient winding."""
    pts: list[Point2] = []
    for raw in points:
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            raise ValueError("polygon vertex must have at least 2 coordinates")
        rx, ry = raw[0], raw[1]
        if isinstance(rx, bool) or isinstance(ry, bool):
            raise ValueError("polygon coordinates must be numeric")
        x, y = float(rx), float(ry)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("polygon coordinates must be finite numbers")
        if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > eps:
            pts.append((x, y))
    while len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= eps:
        pts.pop()
    if len(pts) < 3:
        raise ValueError("polygon needs at least 3 distinct points")
    area = signed_area(pts)
    if abs(area) < 1e-9:
        raise ValueError("polygon area is zero (points may be collinear)")
    if ring_self_intersects(pts, eps=eps):
        raise ValueError("polygon ring self-intersects")
    if (ccw and area < 0) or (not ccw and area > 0):
        pts.reverse()
    return pts


def clean_polygon(points: list[Point2]) -> list[Point2]:
    return clean_ring(points, ccw=True)


def _point_in_or_on_triangle(p: Point2, a: Point2, b: Point2, c: Point2, eps: float = 1e-8) -> bool:
    lab = max(1e-8, math.hypot(b[0] - a[0], b[1] - a[1]))
    lbc = max(1e-8, math.hypot(c[0] - b[0], c[1] - b[1]))
    lca = max(1e-8, math.hypot(a[0] - c[0], a[1] - c[1]))
    d1 = _orient(a, b, p) / lab
    d2 = _orient(b, c, p) / lbc
    d3 = _orient(c, a, p) / lca
    return (d1 >= -eps and d2 >= -eps and d3 >= -eps) or (d1 <= eps and d2 <= eps and d3 <= eps)


def _segments_cross(p1: Point2, p2: Point2, p3: Point2, p4: Point2, eps: float = 1e-8) -> bool:
    len12 = max(1e-8, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    len34 = max(1e-8, math.hypot(p4[0] - p3[0], p4[1] - p3[1]))

    def on_segment(a: Point2, b: Point2, c: Point2) -> bool:
        return (
            min(a[0], c[0]) - eps <= b[0] <= max(a[0], c[0]) + eps
            and min(a[1], c[1]) - eps <= b[1] <= max(a[1], c[1]) + eps
        )

    o1 = _orient(p1, p2, p3) / len12
    o2 = _orient(p1, p2, p4) / len12
    o3 = _orient(p3, p4, p1) / len34
    o4 = _orient(p3, p4, p2) / len34
    if o1 * o2 < -(eps * eps) and o3 * o4 < -(eps * eps):
        return True
    # Touching at interior points also makes a diagonal unsafe.
    for o, pt, a, b in ((o1, p3, p1, p2), (o2, p4, p1, p2), (o3, p1, p3, p4), (o4, p2, p3, p4)):
        if abs(o) <= eps and on_segment(a, pt, b) and math.hypot(pt[0] - a[0], pt[1] - a[1]) > eps and math.hypot(pt[0] - b[0], pt[1] - b[1]) > eps:
            return True
    return False


def prism(points: list[Point2], height: float, base_z: float = 0.0, name: str = "prism") -> Mesh:
    """Extrude a footprint polygon vertically. The workhorse for buildings."""
    height = _positive(height, "height")
    base_z = float(base_z)
    if not math.isfinite(base_z):
        raise ValueError("base_z must be finite")
    pts = clean_polygon(points)
    x0, y0 = pts[0]
    local_pts = [(x - x0, y - y0) for x, y in pts]
    mesh = Mesh(name=name)
    bottom = [mesh.add_vertex((x, y, base_z)) for x, y in pts]
    top = [mesh.add_vertex((x, y, base_z + height)) for x, y in pts]
    for a, b, c in triangulate(local_pts):
        mesh.add_face(bottom[a], bottom[c], bottom[b])  # facing down
        mesh.add_face(top[a], top[b], top[c])  # facing up
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        mesh.add_quad(bottom[i], bottom[j], top[j], top[i])
    return mesh


def triangulate(pts: list[Point2]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation; input must be CCW in local coordinates."""
    remaining = list(range(len(pts)))
    triangles: list[tuple[int, int, int]] = []
    eps = 1e-8
    guard = 0
    while len(remaining) > 3:
        guard += 1
        if guard > 10000:
            raise ValueError("polygon triangulation failed (self-intersecting polygon?)")
        clipped = False
        m = len(remaining)
        for pos in range(m):
            pos_prev = (pos - 1) % m
            pos_next = (pos + 1) % m
            i_prev, i_cur, i_next = remaining[pos_prev], remaining[pos], remaining[pos_next]
            a, b, c = pts[i_prev], pts[i_cur], pts[i_next]
            area2 = _orient(a, b, c)
            if area2 <= 1e-8:
                continue
            # Reject if any distinct coordinate lies inside or on the boundary of ear triangle a-b-c
            has_intruder = False
            for j in remaining:
                if j in (i_prev, i_cur, i_next):
                    continue
                p = pts[j]
                if (
                    math.hypot(p[0] - a[0], p[1] - a[1]) <= eps
                    or math.hypot(p[0] - b[0], p[1] - b[1]) <= eps
                    or math.hypot(p[0] - c[0], p[1] - c[1]) <= eps
                ):
                    continue
                if _point_in_or_on_triangle(p, a, b, c, eps=eps):
                    has_intruder = True
                    break
            if has_intruder:
                continue
            # Check diagonal a-c against all non-ear boundary edges by ring position index
            diag_blocked = False
            for k in range(m):
                if k in (pos_prev, pos):
                    continue
                e1 = pts[remaining[k]]
                e2 = pts[remaining[(k + 1) % m]]
                shares_a = math.hypot(e1[0] - a[0], e1[1] - a[1]) <= eps or math.hypot(e2[0] - a[0], e2[1] - a[1]) <= eps
                shares_c = math.hypot(e1[0] - c[0], e1[1] - c[1]) <= eps or math.hypot(e2[0] - c[0], e2[1] - c[1]) <= eps
                if shares_a and shares_c:
                    diag_blocked = True
                    break
                if shares_a or shares_c:
                    if _segments_cross(a, c, e1, e2, eps=eps):
                        diag_blocked = True
                        break
                else:
                    if _segments_intersect_any(a, c, e1, e2, eps=eps):
                        diag_blocked = True
                        break
            if diag_blocked:
                continue
            triangles.append((i_prev, i_cur, i_next))
            remaining.pop(pos)
            clipped = True
            break
        if not clipped:
            raise ValueError("polygon triangulation failed (self-intersecting polygon?)")
    r0, r1, r2 = remaining[0], remaining[1], remaining[2]
    if _orient(pts[r0], pts[r1], pts[r2]) <= 1e-8:
        raise ValueError("polygon triangulation ended in degenerate final triangle")
    triangles.append((r0, r1, r2))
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


def _in_cone(a: Point2, b: Point2, c: Point2, target: Point2, eps: float = 1e-8) -> bool:
    """Return True if segment b->target points strictly into the CCW interior cone at vertex a-b-c."""
    lab = max(1e-8, math.hypot(b[0] - a[0], b[1] - a[1]))
    lbc = max(1e-8, math.hypot(c[0] - b[0], c[1] - b[1]))
    lbt = max(1e-8, math.hypot(target[0] - b[0], target[1] - b[1]))
    turn = _orient(a, b, c) / (lab * lbc)
    o_in = _orient(a, b, target) / (lab * lbt)
    o_out = _orient(b, c, target) / (lbc * lbt)
    if turn >= -eps:
        return o_in > eps and o_out > eps
    return o_in > eps or o_out > eps


def _bridge_holes(outer: list[Point2], holes: list[list[Point2]]) -> list[Point2]:
    """Merge hole rings into the outer ring with bridge edges for triangulation."""
    combined = list(outer)
    ordered_holes = sorted(holes, key=lambda ring: max(p[0] for p in ring), reverse=True)
    for hole in ordered_holes:
        hi = max(range(len(hole)), key=lambda i: (hole[i][0], hole[i][1]))
        h = hole[hi]
        hole_rot = hole[hi:] + hole[:hi]
        h_prev = hole[(hi - 1) % len(hole)]
        h_next = hole[(hi + 1) % len(hole)]
        best: tuple[float, int] | None = None
        m = len(combined)
        for vi, v in enumerate(combined):
            if v == h:
                continue
            v_prev = combined[(vi - 1) % m]
            v_next = combined[(vi + 1) % m]
            if not _in_cone(v_prev, v, v_next, h):
                continue
            if not _in_cone(h_prev, h, h_next, v):
                continue
            blocked = False
            for ring in (combined, *ordered_holes):
                n = len(ring)
                for k in range(n):
                    e1, e2 = ring[k], ring[(k + 1) % n]
                    if e1 in (h, v) or e2 in (h, v):
                        if e1 in (h, v) and e2 in (h, v):
                            blocked = True
                            break
                        continue
                    if _segments_cross(h, v, e1, e2):
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue
            mid = ((h[0] + v[0]) / 2.0, (h[1] + v[1]) / 2.0)
            if not _point_in_ring(mid, outer) or any(_point_in_ring(mid, oh) for oh in ordered_holes):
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
    base_z = float(base_z)
    if not math.isfinite(base_z):
        raise ValueError("base_z must be finite")
    outer_pts = clean_ring(outer, ccw=True)
    hole_pts: list[list[Point2]] = []
    for hole in holes:
        cleaned_hole = clean_ring(hole, ccw=False)
        if rings_intersect(outer_pts, cleaned_hole) or not all(_point_in_ring(p, outer_pts) for p in cleaned_hole):
            raise ValueError("courtyard hole must lie strictly inside outer footprint")
        for existing in hole_pts:
            if rings_intersect(existing, cleaned_hole) or _point_in_ring(cleaned_hole[0], existing) or _point_in_ring(existing[0], cleaned_hole):
                raise ValueError("courtyard holes must not overlap or intersect each other")
        hole_pts.append(cleaned_hole)

    # Shift to local coordinates relative to outer_pts[0] to preserve full float64 precision at UTM scale
    x0, y0 = outer_pts[0]
    local_outer = [(x - x0, y - y0) for x, y in outer_pts]
    local_holes = [[(x - x0, y - y0) for x, y in h] for h in hole_pts]
    combined = _bridge_holes(local_outer, local_holes)
    mesh = Mesh(name=name)
    bottom: dict[Point2, int] = {}
    top: dict[Point2, int] = {}

    def vertex(store: dict[Point2, int], lp: Point2, z: float) -> int:
        if lp not in store:
            store[lp] = mesh.add_vertex((lp[0] + x0, lp[1] + y0, z))
        return store[lp]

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
    for ring in [local_outer, *local_holes]:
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
    if abs(v) < 5e-7:
        return "0"
    return f"{v:.6f}".rstrip("0").rstrip(".") or "0"


def write_obj(meshes: list[Mesh], path: str | Path) -> None:
    lines = ["# gf7 white model (LOD1), units: metres"]
    offset = 0
    for mesh in meshes:
        safe_group = "".join(ch if (ch.isprintable() and not ch.isspace()) else "_" for ch in mesh.name) or "part"
        lines.append(f"g {safe_group}")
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
