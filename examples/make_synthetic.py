"""Generate a synthetic GF-7-like DSM/DTM pair for trying the pipeline.

Scene (1 m cells, 90 x 60 m, ground ~100 m with a gentle slope):
  - tower block 24 x 14 m, 33 m tall
  - L-shaped building, 15 m tall
  - warehouse 30 x 12 m, 8 m tall
  - a few tree crowns (small, should be filtered by --min-area / mask)
  - roof clutter and edge pixels with lower heights (real DSM behaviour)
Usage: python3 make_synthetic.py [output-dir]
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gf7_white_model.grid import AsciiGrid, write_ascii_grid

NCOLS, NROWS, CELL = 90, 60, 1.0
XLL, YLL = 512000.0, 3456000.0  # fake projected coordinates (metres)


def build() -> tuple[AsciiGrid, AsciiGrid]:
    rng = random.Random(42)
    dtm_values = []
    dsm_values = []
    for r in range(NROWS):
        dtm_row, dsm_row = [], []
        for c in range(NCOLS):
            ground = 100.0 + 0.02 * c + 0.01 * (NROWS - r)
            height = 0.0
            # tower: cols 8..31, rows 8..21
            if 8 <= c < 32 and 8 <= r < 22:
                height = 33.0
            # L building: two wings
            if (45 <= c < 65 and 10 <= r < 20) or (45 <= c < 55 and 20 <= r < 34):
                height = 15.0
            # warehouse
            if 10 <= c < 40 and 38 <= r < 50:
                height = 8.0
            # tree crowns: 3x3 blobs, 6-9 m
            for tc, tr, th in ((72, 40, 8.0), (78, 46, 6.5), (70, 14, 9.0)):
                if abs(c - tc) <= 1 and abs(r - tr) <= 1:
                    height = max(height, th)
            if height > 0:
                # edge pixels lower + roof noise, like a real stereo DSM
                height += rng.uniform(-0.4, 0.4)
            dtm_row.append(round(ground, 3))
            dsm_row.append(round(ground + height + rng.uniform(-0.15, 0.15), 3))
        dtm_values.append(dtm_row)
        dsm_values.append(dsm_row)
    # a nodata patch (cloud / matching failure)
    for r in range(52, 56):
        for c in range(70, 78):
            dsm_values[r][c] = None
    dtm = AsciiGrid(NCOLS, NROWS, XLL, YLL, CELL, -9999.0, dtm_values)
    dsm = AsciiGrid(NCOLS, NROWS, XLL, YLL, CELL, -9999.0, dsm_values)
    return dsm, dtm


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    dsm, dtm = build()
    write_ascii_grid(dsm, out / "dsm.asc")
    write_ascii_grid(dtm, out / "dtm.asc")
    print(f"wrote {out / 'dsm.asc'} and {out / 'dtm.asc'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
