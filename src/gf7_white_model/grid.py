"""ESRI ASCII grid I/O — the interchange format every GIS can export.

Stereo workflow: produce DSM/DTM in your photogrammetry/GIS software, export
both as ASCII grid (.asc) in a projected CRS (metres), then run this tool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AsciiGrid:
    ncols: int
    nrows: int
    xll: float  # west edge (corner), CRS units (metres expected)
    yll: float  # south edge (corner)
    cellsize: float
    nodata: float = -9999.0
    values: list[list[float | None]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.values is None:
            self.values = [[None] * self.ncols for _ in range(self.nrows)]
        if len(self.values) != self.nrows or any(len(r) != self.ncols for r in self.values):
            raise ValueError("grid values shape does not match nrows/ncols")
        if self.cellsize <= 0:
            raise ValueError("cellsize must be positive")

    @property
    def width_m(self) -> float:
        return self.ncols * self.cellsize

    @property
    def height_m(self) -> float:
        return self.nrows * self.cellsize

    def cell_bounds(self, row: int, col: int) -> tuple[float, float, float, float]:
        """(x_min, y_min, x_max, y_max) of a cell. Row 0 is the north edge."""
        x_min = self.xll + col * self.cellsize
        y_max = self.yll + (self.nrows - row) * self.cellsize
        return x_min, y_max - self.cellsize, x_min + self.cellsize, y_max

    def valid_values(self) -> list[float]:
        return [v for row in self.values for v in row if v is not None]

    def stats(self) -> dict:
        vals = sorted(self.valid_values())
        if not vals:
            raise ValueError("grid has no valid cells")
        return {
            "ncols": self.ncols,
            "nrows": self.nrows,
            "cellsize": self.cellsize,
            "extent": [self.xll, self.yll, self.xll + self.width_m, self.yll + self.height_m],
            "valid_cells": len(vals),
            "nodata_cells": self.ncols * self.nrows - len(vals),
            "min": vals[0],
            "max": vals[-1],
            "mean": sum(vals) / len(vals),
            "p05": percentile(vals, 5),
            "p50": percentile(vals, 50),
            "p95": percentile(vals, 95),
        }

    def check_compatible(self, other: AsciiGrid, label: str) -> None:
        if (self.ncols, self.nrows) != (other.ncols, other.nrows):
            raise ValueError(
                f"{label} shape {other.ncols}x{other.nrows} != DSM {self.ncols}x{self.nrows}; "
                "resample both grids to the same extent/resolution first"
            )
        if abs(self.cellsize - other.cellsize) > 1e-9:
            raise ValueError(f"{label} cellsize {other.cellsize} != DSM {self.cellsize}")
        if abs(self.xll - other.xll) > self.cellsize / 2 or abs(self.yll - other.yll) > (
            self.cellsize / 2
        ):
            raise ValueError(f"{label} origin does not align with DSM origin")


def percentile(sorted_values: list[float], pct: float) -> float:
    if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
        raise ValueError(f"percentile must be within [0, 100], got {pct}")
    if not sorted_values:
        raise ValueError("percentile of empty list")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[int(rank)]
    frac = rank - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def read_ascii_grid(path: str | Path) -> AsciiGrid:
    tokens_header: dict[str, float] = {}
    rows: list[list[float]] = []
    with Path(path).open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            key = parts[0].lower()
            if (
                key
                in {
                    "ncols",
                    "nrows",
                    "xllcorner",
                    "yllcorner",
                    "xllcenter",
                    "yllcenter",
                    "cellsize",
                    "nodata_value",
                }
                and len(parts) == 2
                and not rows
            ):
                tokens_header[key] = float(parts[1])
            else:
                rows.append([float(p) for p in parts])
    missing = {"ncols", "nrows", "cellsize"} - tokens_header.keys()
    if missing:
        raise ValueError(f"{path}: missing ASCII grid header keys {sorted(missing)}")
    ncols, nrows = int(tokens_header["ncols"]), int(tokens_header["nrows"])
    cellsize = tokens_header["cellsize"]
    nodata = tokens_header.get("nodata_value", -9999.0)
    if "xllcorner" in tokens_header:
        xll, yll = tokens_header["xllcorner"], tokens_header["yllcorner"]
    elif "xllcenter" in tokens_header:
        xll = tokens_header["xllcenter"] - cellsize / 2
        yll = tokens_header["yllcenter"] - cellsize / 2
    else:
        raise ValueError(f"{path}: missing xllcorner/yllcorner (or center) header")
    if len(rows) != nrows:
        raise ValueError(f"{path}: expected {nrows} data rows, found {len(rows)}")
    values: list[list[float | None]] = []
    for r, row in enumerate(rows):
        if len(row) != ncols:
            raise ValueError(f"{path}: row {r} has {len(row)} values, expected {ncols}")
        values.append([None if v == nodata else v for v in row])
    return AsciiGrid(ncols, nrows, xll, yll, cellsize, nodata, values)


def write_ascii_grid(grid: AsciiGrid, path: str | Path) -> None:
    lines = [
        f"ncols {grid.ncols}",
        f"nrows {grid.nrows}",
        f"xllcorner {grid.xll}",
        f"yllcorner {grid.yll}",
        f"cellsize {grid.cellsize}",
        f"NODATA_value {grid.nodata}",
    ]
    for row in grid.values:
        lines.append(" ".join(str(grid.nodata) if v is None else f"{v:.3f}" for v in row))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
