"""Minimal triangle-mesh kernel: validation, transforms, measurements."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

Vec3 = tuple[float, float, float]
Face = tuple[int, int, int]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@dataclass
class Mesh:
    vertices: list[Vec3] = field(default_factory=list)
    faces: list[Face] = field(default_factory=list)
    name: str = "part"

    def add_vertex(self, v: Vec3) -> int:
        self.vertices.append((float(v[0]), float(v[1]), float(v[2])))
        return len(self.vertices) - 1

    def add_face(self, a: int, b: int, c: int) -> None:
        if len({a, b, c}) != 3:
            raise ValueError("degenerate face: repeated vertex index")
        self.faces.append((a, b, c))

    def add_quad(self, a: int, b: int, c: int, d: int) -> None:
        """Add quad a-b-c-d (in order) as two triangles."""
        self.add_face(a, b, c)
        self.add_face(a, c, d)

    # -- measurements -----------------------------------------------------
    def bbox(self) -> tuple[Vec3, Vec3]:
        if not self.vertices:
            raise ValueError("empty mesh")
        lo = tuple(min(v[i] for v in self.vertices) for i in range(3))
        hi = tuple(max(v[i] for v in self.vertices) for i in range(3))
        return lo, hi  # type: ignore[return-value]

    def signed_volume(self) -> float:
        if not self.faces or not self.vertices:
            return 0.0
        ref = self.vertices[0]
        total = 0.0
        for a, b, c in self.faces:
            va = _sub(self.vertices[a], ref)
            vb = _sub(self.vertices[b], ref)
            vc = _sub(self.vertices[c], ref)
            total += _dot(va, _cross(vb, vc)) / 6.0
        return total

    def surface_area(self) -> float:
        total = 0.0
        for a, b, c in self.faces:
            va, vb, vc = self.vertices[a], self.vertices[b], self.vertices[c]
            n = _cross(_sub(vb, va), _sub(vc, va))
            total += math.sqrt(_dot(n, n)) / 2.0
        return total

    def face_normal(self, face: Face) -> Vec3:
        a, b, c = (self.vertices[i] for i in face)
        n = _cross(_sub(b, a), _sub(c, a))
        length = math.sqrt(_dot(n, n))
        if length == 0:
            return (0.0, 0.0, 0.0)
        return (n[0] / length, n[1] / length, n[2] / length)

    # -- validation -------------------------------------------------------
    def check(self) -> dict:
        """Return a QA report; ``ok`` is True for a closed, outward mesh."""
        directed: Counter = Counter()
        undirected: Counter = Counter()
        degenerate = 0
        for a, b, c in self.faces:
            for e in ((a, b), (b, c), (c, a)):
                directed[e] += 1
                undirected[tuple(sorted(e))] += 1
            va, vb, vc = self.vertices[a], self.vertices[b], self.vertices[c]
            n = _cross(_sub(vb, va), _sub(vc, va))
            if _dot(n, n) < 1e-18:
                degenerate += 1
        open_edges = sum(1 for n in undirected.values() if n != 2)
        flipped = sum(1 for (a, b), n in directed.items() if directed[(b, a)] != n)
        volume = self.signed_volume()
        lo, hi = self.bbox()
        return {
            "name": self.name,
            "vertices": len(self.vertices),
            "triangles": len(self.faces),
            "bbox_min": [round(v, 6) for v in lo],
            "bbox_max": [round(v, 6) for v in hi],
            "size": [round(hi[i] - lo[i], 6) for i in range(3)],
            "volume": volume,
            "surface_area": self.surface_area(),
            "open_or_nonmanifold_edges": open_edges,
            "inconsistent_winding_edges": flipped,
            "degenerate_faces": degenerate,
            "closed_manifold": open_edges == 0 and flipped == 0,
            "ok": open_edges == 0 and flipped == 0 and degenerate == 0 and volume > 0,
        }

    # -- transforms -------------------------------------------------------
    def transformed(
        self,
        translate: Vec3 = (0.0, 0.0, 0.0),
        rotate_deg: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = 1.0,
    ) -> Mesh:
        sx, sy, sz = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
        if sx == 0 or sy == 0 or sz == 0:
            raise ValueError("scale must be non-zero")
        rx, ry, rz = (math.radians(a) for a in rotate_deg)
        cx, sxr = math.cos(rx), math.sin(rx)
        cy, syr = math.cos(ry), math.sin(ry)
        cz, szr = math.cos(rz), math.sin(rz)

        def apply(v: Vec3) -> Vec3:
            x, y, z = v[0] * sx, v[1] * sy, v[2] * sz
            y, z = y * cx - z * sxr, y * sxr + z * cx  # rotate X
            x, z = x * cy + z * syr, -x * syr + z * cy  # rotate Y
            x, y = x * cz - y * szr, x * szr + y * cz  # rotate Z
            return (x + translate[0], y + translate[1], z + translate[2])

        flip = sx * sy * sz < 0
        faces = [(a, c, b) if flip else (a, b, c) for a, b, c in self.faces]
        return Mesh([apply(v) for v in self.vertices], faces, self.name)


def merge(meshes: list[Mesh], name: str = "model") -> Mesh:
    out = Mesh(name=name)
    for mesh in meshes:
        offset = len(out.vertices)
        out.vertices.extend(mesh.vertices)
        out.faces.extend((a + offset, b + offset, c + offset) for a, b, c in mesh.faces)
    return out
