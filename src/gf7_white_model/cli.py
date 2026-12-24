"""gf7white command line: inspect, extract, extrude."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .extract import buildings_to_geojson, extract_buildings
from .footprints import extrude_geojson, load_geojson
from .geometry import write_model
from .grid import read_ascii_grid


def _validate_out_path(raw: str, forbidden: set[Path], label: str, *, model_ext: bool = False) -> Path:
    if not raw or not raw.strip():
        raise ValueError(f"{label} path cannot be empty")
    target = Path(raw).resolve()
    if target in forbidden:
        raise ValueError(f"refusing to overwrite input file with {label}")
    if target.exists() and target.is_dir():
        raise ValueError(f"{label} path {raw!r} is an existing directory")
    if model_ext and target.suffix.lower() not in (".obj", ".dxf"):
        raise ValueError(f"unsupported output format {target.suffix!r}; use .obj or .dxf")
    return target


def _add_extract_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dsm", required=True, help="DSM ASCII grid (.asc), projected CRS in metres")
    p.add_argument("--dtm", help="DTM ASCII grid, same extent/resolution as DSM")
    p.add_argument("--exclude-mask", help="mask grid; cells > 0 are excluded (e.g. vegetation)")
    p.add_argument("--min-height", type=float, default=2.5, help="nDSM threshold, metres")
    p.add_argument("--max-height", type=float, default=250.0)
    p.add_argument("--min-area", type=float, default=30.0, help="minimum footprint, m2")
    p.add_argument("--height-percentile", type=float, default=90.0)
    p.add_argument(
        "--ground-percentile", type=float, default=5.0, help="ground estimate when no DTM is given"
    )
    p.add_argument("--simplify", type=float, default=0.0, help="footprint simplification, metres")
    p.add_argument(
        "--regularize-fill",
        type=float,
        default=0.0,
        help="if fill ratio >= this (e.g. 0.85), replace footprint by its bbox",
    )
    p.add_argument("--base-mode", choices=("ground", "zero"), default="zero")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gf7white",
        description="LOD1 3D building white-model extraction from stereo photogrammetry DSM/DTM grids",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="grid statistics / sanity check before extraction")
    p.add_argument("--dsm", required=True)
    p.add_argument("--dtm")

    p = sub.add_parser("extract", help="extract white model from DSM (+DTM)")
    _add_extract_args(p)
    p.add_argument("--out-geojson", help="footprints with height properties")
    p.add_argument("--out-model", help="white model .obj or .dxf")
    p.add_argument("--out-csv", help="per-building report CSV")

    p = sub.add_parser("extrude", help="extrude GeoJSON footprints into a white model")
    p.add_argument("geojson")
    p.add_argument("-o", "--output", required=True, help=".obj or .dxf")
    p.add_argument("--default-height", type=float)
    p.add_argument("--floor-height", type=float, default=3.0)
    p.add_argument("--coord-mode", choices=("auto", "projected", "lonlat"), default="auto")
    p.add_argument("--base-mode", choices=("ground", "zero"), default="zero")

    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            dsm = read_ascii_grid(args.dsm)
            print(json.dumps({"dsm": dsm.stats()}, ensure_ascii=False, indent=2))
            if args.dtm:
                dtm = read_ascii_grid(args.dtm)
                dsm.check_compatible(dtm, "DTM")
                print(json.dumps({"dtm": dtm.stats()}, ensure_ascii=False, indent=2))
                print("DSM/DTM grids are compatible.")
            return 0

        if args.command == "extract":
            if not (args.out_geojson or args.out_model or args.out_csv):
                print(
                    "error: give at least one of --out-geojson/--out-model/--out-csv",
                    file=sys.stderr,
                )
                return 1
            input_paths = {Path(args.dsm).resolve()}
            if args.dtm:
                input_paths.add(Path(args.dtm).resolve())
            if args.exclude_mask:
                input_paths.add(Path(args.exclude_mask).resolve())
            out_geo = _validate_out_path(args.out_geojson, input_paths, "--out-geojson") if args.out_geojson else None
            out_mod = (
                _validate_out_path(args.out_model, input_paths, "--out-model", model_ext=True)
                if args.out_model
                else None
            )
            out_csv = _validate_out_path(args.out_csv, input_paths, "--out-csv") if args.out_csv else None
            chosen = [p for p in (out_geo, out_mod, out_csv) if p is not None]
            if len(chosen) != len(set(chosen)):
                raise ValueError("output paths (--out-geojson/--out-model/--out-csv) must be distinct")

            dsm = read_ascii_grid(args.dsm)
            dtm = read_ascii_grid(args.dtm) if args.dtm else None
            mask = read_ascii_grid(args.exclude_mask) if args.exclude_mask else None
            buildings, report = extract_buildings(
                dsm,
                dtm,
                mask,
                min_height=args.min_height,
                max_height=args.max_height,
                min_area=args.min_area,
                ground_percentile=args.ground_percentile,
                height_percentile=args.height_percentile,
                simplify_tolerance=args.simplify,
                regularize_fill=args.regularize_fill,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if not buildings:
                print("no buildings extracted; check threshold/DTM alignment", file=sys.stderr)
                return 1
            meshes = None
            if out_mod is not None:
                meshes = [b.to_mesh(args.base_mode) for b in buildings]
                bad = [m.name for m in meshes if not m.check()["ok"]]
                if bad:
                    print(f"mesh QA failed for {bad}, not writing model", file=sys.stderr)
                    return 1
            if out_geo is not None:
                out_geo.parent.mkdir(parents=True, exist_ok=True)
                out_geo.write_text(
                    json.dumps(buildings_to_geojson(buildings), ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
                print(f"wrote {args.out_geojson}")
            if out_mod is not None and meshes is not None:
                out_mod.parent.mkdir(parents=True, exist_ok=True)
                write_model(meshes, out_mod)
                print(f"wrote {args.out_model}")
            if out_csv is not None:
                out_csv.parent.mkdir(parents=True, exist_ok=True)
                rows = [b.properties() for b in buildings]
                with out_csv.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                print(f"wrote {args.out_csv}")
            return 0

        # extrude
        in_geo = Path(args.geojson).resolve()
        out_model_path = _validate_out_path(args.output, {in_geo}, "--output", model_ext=True)
        meshes, report = extrude_geojson(
            load_geojson(in_geo),
            default_height=args.default_height,
            floor_height=args.floor_height,
            coord_mode=args.coord_mode,
            base_mode=args.base_mode,
        )
        bad = [m.name for m in meshes if not m.check()["ok"]]
        if bad:
            print(f"mesh QA failed for {bad}, not writing model", file=sys.stderr)
            return 1
        out_model_path.parent.mkdir(parents=True, exist_ok=True)
        write_model(meshes, out_model_path)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"wrote {args.output}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
