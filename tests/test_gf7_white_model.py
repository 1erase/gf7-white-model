import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from make_synthetic import build

from gf7_white_model.cli import main
from gf7_white_model.extract import buildings_to_geojson, extract_buildings
from gf7_white_model.footprints import extrude_geojson
from gf7_white_model.geometry import signed_area
from gf7_white_model.grid import read_ascii_grid, write_ascii_grid


class ExtractTest(unittest.TestCase):
    def setUp(self):
        self.dsm, self.dtm = build()
        self.buildings, self.report = extract_buildings(self.dsm, self.dtm)

    def test_finds_three_buildings_not_trees(self):
        self.assertEqual(len(self.buildings), 3, self.report)
        heights = sorted(b.height_m for b in self.buildings)
        self.assertAlmostEqual(heights[0], 8.0, delta=0.6)
        self.assertAlmostEqual(heights[1], 15.0, delta=0.6)
        self.assertAlmostEqual(heights[2], 33.0, delta=0.6)

    def test_areas_and_footprint_polygon_match_cells(self):
        areas = sorted(b.area_m2 for b in self.buildings)
        # warehouse 30x12=360, L building 20x10+10x14=340, tower 24x14=336
        self.assertEqual(areas, [336.0, 340.0, 360.0])
        for b in self.buildings:
            self.assertAlmostEqual(abs(signed_area(b.footprint)), b.area_m2, delta=1.0)
            self.assertGreater(b.base_elev_m, 99.0)
            self.assertLess(b.base_elev_m, 103.0)

    def test_white_model_meshes_are_solid(self):
        for b in self.buildings:
            mesh = b.to_mesh("zero")
            info = mesh.check()
            self.assertTrue(info["ok"], info)
            self.assertAlmostEqual(info["volume"], b.area_m2 * b.height_m, delta=b.area_m2)

    def test_geojson_output_shape(self):
        data = buildings_to_geojson(self.buildings)
        self.assertEqual(len(data["features"]), 3)
        feat0 = data["features"][0]
        ring = feat0["geometry"]["coordinates"][0]
        self.assertEqual(ring[0], ring[-1])  # closed ring
        props = feat0["properties"]
        self.assertEqual(feat0["id"], props["id"])
        self.assertIn("height_m", props)
        self.assertIn("floors_est", props)
        self.assertIn("confidence", props)

    def test_calibration_36p5_building_extraction(self):
        dsm, dtm = build(include_calibration_36p5=True)
        buildings, _ = extract_buildings(dsm, dtm)
        self.assertEqual(len(buildings), 4)
        b_cal = buildings[0]  # largest footprint: 20 x 19 = 380 m2 -> B0001
        self.assertEqual(b_cal.id, "B0001")
        self.assertEqual(b_cal.area_m2, 380.0)
        self.assertAlmostEqual(b_cal.height_m, 36.5, places=2)
        self.assertEqual(b_cal.floors_est, 12)

    def test_courtyard_hole_is_preserved_in_model(self):
        from gf7_white_model.grid import AsciiGrid

        n = 30
        dsm_v = [[100.0] * n for _ in range(n)]
        dtm_v = [[100.0] * n for _ in range(n)]
        for r in range(5, 25):
            for c in range(5, 25):
                if not (11 <= r < 19 and 11 <= c < 19):
                    dsm_v[r][c] = 112.0
        dsm = AsciiGrid(n, n, 0, 0, 1.0, -9999.0, dsm_v)
        dtm = AsciiGrid(n, n, 0, 0, 1.0, -9999.0, dtm_v)
        buildings, _ = extract_buildings(dsm, dtm)
        self.assertEqual(len(buildings), 1)
        self.assertEqual(len(buildings[0].holes), 1)
        mesh = buildings[0].to_mesh("zero")
        self.assertTrue(mesh.check()["ok"], mesh.check())
        self.assertAlmostEqual(mesh.signed_volume(), 336 * 12, places=4)

    def test_without_dtm_uses_ground_percentile(self):
        buildings, report = extract_buildings(self.dsm, None)
        self.assertEqual(len(buildings), 3)
        self.assertIsNotNone(report["ground_elev_m_assumed"])

    def test_min_area_filters_everything(self):
        buildings, _ = extract_buildings(self.dsm, self.dtm, min_area=10000)
        self.assertEqual(buildings, [])

    def test_exclude_mask_removes_building(self):
        from gf7_white_model.grid import AsciiGrid

        mask_values = [[0.0] * self.dsm.ncols for _ in range(self.dsm.nrows)]
        for r in range(8, 22):
            for c in range(8, 32):
                mask_values[r][c] = 1.0  # mask out the tower
        mask = AsciiGrid(
            self.dsm.ncols, self.dsm.nrows, self.dsm.xll, self.dsm.yll, 1.0, -9999.0, mask_values
        )
        buildings, _ = extract_buildings(self.dsm, self.dtm, exclude_mask=mask)
        self.assertEqual(len(buildings), 2)

    def test_mismatched_dtm_is_rejected(self):
        from gf7_white_model.grid import AsciiGrid

        bad = AsciiGrid(10, 10, self.dsm.xll, self.dsm.yll, 1.0)
        with self.assertRaises(ValueError):
            extract_buildings(self.dsm, bad)


class GridAndCliTest(unittest.TestCase):
    def test_ascii_grid_roundtrip_with_nodata(self):
        dsm, _ = build()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dsm.asc"
            write_ascii_grid(dsm, path)
            back = read_ascii_grid(path)
            self.assertEqual((back.ncols, back.nrows), (dsm.ncols, dsm.nrows))
            self.assertIsNone(back.values[53][72])  # nodata patch
            stats = back.stats()
            self.assertGreater(stats["max"], 130.0)

    def test_cli_extract_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dsm, dtm = build()
            write_ascii_grid(dsm, tmp_path / "dsm.asc")
            write_ascii_grid(dtm, tmp_path / "dtm.asc")
            code = main(
                [
                    "extract",
                    "--dsm",
                    str(tmp_path / "dsm.asc"),
                    "--dtm",
                    str(tmp_path / "dtm.asc"),
                    "--out-geojson",
                    str(tmp_path / "b.geojson"),
                    "--out-model",
                    str(tmp_path / "white.obj"),
                    "--out-csv",
                    str(tmp_path / "report.csv"),
                ]
            )
            self.assertEqual(code, 0)
            data = json.loads((tmp_path / "b.geojson").read_text())
            self.assertEqual(len(data["features"]), 3)
            obj = (tmp_path / "white.obj").read_text()
            self.assertEqual(obj.count("\ng "), 3)
            self.assertIn("height_m", (tmp_path / "report.csv").read_text())


class FootprintExtrudeTest(unittest.TestCase):
    def test_projected_footprint(self):
        data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"id": "A1", "height_m": 18},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 0], [20, 0], [20, 12], [0, 12], [0, 0]]],
                    },
                }
            ],
        }
        meshes, report = extrude_geojson(data)
        self.assertEqual(report["buildings"], 1)
        self.assertAlmostEqual(meshes[0].signed_volume(), 20 * 12 * 18, places=4)

    def test_lonlat_footprint_converts_to_metres(self):
        # ~100 m x 100 m square near 31N: dlon ~0.00105, dlat ~0.0009
        lon, lat = 121.0, 31.0
        ring = [
            [lon, lat],
            [lon + 0.00105, lat],
            [lon + 0.00105, lat + 0.0009],
            [lon, lat + 0.0009],
            [lon, lat],
        ]
        data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"floors": 5},
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            ],
        }
        meshes, report = extrude_geojson(data)
        self.assertIn("lonlat", report["coordinate_mode"])
        info = meshes[0].check()
        self.assertTrue(info["ok"], info)
        self.assertAlmostEqual(info["size"][0], 100, delta=3)
        self.assertAlmostEqual(info["size"][1], 100, delta=3)
        self.assertAlmostEqual(info["size"][2], 15, delta=0.01)

    def test_missing_height_is_an_error_without_default(self):
        data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]],
                    },
                }
            ],
        }
        with self.assertRaises(ValueError):
            extrude_geojson(data)
        meshes, _ = extrude_geojson(data, default_height=9)
        self.assertEqual(len(meshes), 1)

    def test_top_level_id_invalid_alias_fallthrough_and_small_planar_tile(self):
        data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "TOP_365",
                    "properties": {"height_m": "N/A", "height": 36.5},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]]],
                    },
                }
            ],
        }
        meshes, report = extrude_geojson(data)
        self.assertEqual(report["coordinate_mode"], "projected metres (assumed)")
        self.assertEqual(meshes[0].name, "TOP_365")
        self.assertAlmostEqual(meshes[0].signed_volume(), 4 * 4 * 36.5, places=3)

    def test_double_closed_rings_duplicate_hole_vertices_and_3d_coords(self):
        # Double-closed outer ring with 3D [x, y, z] coords + courtyard hole with duplicate consecutive vertex
        outer_3d = [
            [0, 0, 102.5],
            [20, 0, 102.5],
            [20, 0, 102.5],
            [20, 20, 102.5],
            [0, 20, 102.5],
            [0, 0, 102.5],
            [0, 0, 102.5],
        ]
        hole_3d = [
            [6, 6, 102.5],
            [14, 6, 102.5],
            [14, 6, 102.5],
            [14, 14, 102.5],
            [6, 14, 102.5],
            [6, 6, 102.5],
        ]
        data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": 101.0,
                    "properties": {"height_m": 10.0},
                    "geometry": {"type": "Polygon", "coordinates": [outer_3d, hole_3d]},
                }
            ],
        }
        meshes, report = extrude_geojson(data)
        self.assertEqual(meshes[0].name, "101")
        self.assertEqual(report["holes_preserved"], 1)
        qa = meshes[0].check()
        self.assertTrue(qa["ok"], qa)
        # (20*20 - 8*8) * 10 = (400 - 64) * 10 = 3360 m^3
        self.assertAlmostEqual(qa["volume"], 3360.0, places=3)

    def test_self_intersecting_bowtie_and_invalid_holes_are_rejected(self):
        from gf7_white_model.geometry import prism, prism_with_holes

        # 4-vertex asymmetric bow-tie must be caught before ear-clipping
        bowtie = [(0, 0), (20, 20), (20, 0), (0, 10)]
        with self.assertRaises(ValueError):
            prism(bowtie, height=12.0)

        outer = [(0, 0), (20, 0), (20, 20), (0, 20)]
        bowtie_hole = [(5, 5), (15, 15), (15, 5), (5, 15)]
        with self.assertRaises(ValueError):
            prism_with_holes(outer, [bowtie_hole], height=12.0)

        escaping_hole = [(15, 5), (25, 5), (25, 15), (15, 15)]
        with self.assertRaises(ValueError):
            prism_with_holes(outer, [escaping_hole], height=12.0)

    def test_dual_courtyard_extraction_and_shared_vertex_bridging(self):
        from gf7_white_model.grid import AsciiGrid

        # 30x24 building block with two side-by-side courtyards along the same Y band
        # (left hole at cols 7..12, right hole at cols 17..22; naive left-first bridging would cross right hole)
        ncols, nrows = 34, 28
        dsm_v = [[100.0] * ncols for _ in range(nrows)]
        dtm_v = [[100.0] * ncols for _ in range(nrows)]
        for r in range(3, 25):
            for c in range(3, 31):
                in_left_hole = 9 <= r < 19 and 7 <= c < 13
                in_right_hole = 9 <= r < 19 and 18 <= c < 24
                if not (in_left_hole or in_right_hole):
                    dsm_v[r][c] = 115.0
        dsm = AsciiGrid(ncols, nrows, 0.0, 0.0, 1.0, -9999.0, dsm_v)
        dtm = AsciiGrid(ncols, nrows, 0.0, 0.0, 1.0, -9999.0, dtm_v)

        buildings, _ = extract_buildings(dsm, dtm, simplify_tolerance=5.0)
        self.assertEqual(len(buildings), 1)
        self.assertEqual(len(buildings[0].holes), 2)
        mesh = buildings[0].to_mesh("zero")
        qa = mesh.check()
        self.assertTrue(qa["ok"], qa)
        # Outer 28x22 = 616, minus two 6x10 holes = 120 -> 496 m^2 * 15 m = 7440 m^3
        self.assertAlmostEqual(qa["volume"], 496.0 * 15.0, places=3)

    def test_topology_safe_simplify_preserves_narrow_neck_and_cli_overwrite_guard(self):
        from gf7_white_model.geometry import ring_self_intersects
        from gf7_white_model.extract import simplify_ring

        # Stair-stepped narrow-neck C-polygon where huge tolerance (10 m) would pinch/cross if unguarded
        c_ring = [
            (0, 0),
            (24, 0),
            (24, 8),
            (6, 8),
            (6, 9),
            (5, 9),
            (5, 15),
            (6, 15),
            (6, 16),
            (24, 16),
            (24, 24),
            (0, 24),
        ]
        simp = simplify_ring(c_ring, tolerance=10.0)
        self.assertFalse(ring_self_intersects(simp))
        self.assertGreater(signed_area(simp), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            geo_path = Path(tmp) / "in.geojson"
            geo_path.write_bytes(
                b"\xef\xbb\xbf"
                + json.dumps(
                    {
                        "type": "Feature",
                        "properties": {"height_m": 12},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]],
                        },
                    }
                ).encode("utf-8")
            )
            # Refuses overwriting input file
            self.assertEqual(main(["extrude", str(geo_path), "-o", str(geo_path)]), 1)
            # Failed validation (unsupported .stl suffix) must not prematurely create parent directories
            bad_dir_target = Path(tmp) / "should_not_exist" / "model.stl"
            self.assertEqual(main(["extrude", str(geo_path), "-o", str(bad_dir_target)]), 1)
            self.assertFalse(bad_dir_target.parent.exists())

            out_obj = Path(tmp) / "nested" / "out.obj"
            self.assertEqual(main(["extrude", str(geo_path), "-o", str(out_obj)]), 0)
            self.assertTrue(out_obj.exists())

    def test_utm_large_coord_rotated_multi_hole_and_collinear_wall_triangulation(self):
        import math
        from gf7_white_model.geometry import _fmt, prism, prism_with_holes, ring_self_intersects, write_obj

        # 1. Triangle with 0-degree collinear midpoint (5, 0) on base edge must produce 0 degenerate faces
        collinear_tri = [(5.0, 10.0), (0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]
        tri_mesh = prism(collinear_tri, height=8.0)
        tri_qa = tri_mesh.check()
        self.assertTrue(tri_qa["ok"], tri_qa)
        self.assertAlmostEqual(tri_qa["volume"], 50.0 * 8.0, places=4)

        # 2. Rotated pentagon + dual diamond holes shifted to UTM (512000.13, 3456000.27)
        ang = math.radians(37.0)
        ca, sa = math.cos(ang), math.sin(ang)

        def xform(ring):
            return [
                (512000.13 + x * ca - y * sa, 3456000.27 + x * sa + y * ca)
                for x, y in ring
            ]

        outer = xform([(0, 0), (40, 0), (41, 10), (40, 20), (0, 20)])
        h1 = xform([(30, 10), (25, 5), (20, 10), (25, 15)])
        h2 = xform([(15, 10), (10, 5), (5, 10), (10, 15)])
        utm_mesh = prism_with_holes(outer, [h1, h2], height=14.0, name="Tower A1\n Wing")
        utm_qa = utm_mesh.check()
        self.assertTrue(utm_qa["ok"], utm_qa)
        # Pentagon area = 40*20 + 0.5*20*1 = 810; each diamond = 0.5*10*10 = 50 -> (810 - 100) * 14 = 9940
        self.assertAlmostEqual(utm_qa["volume"], 710.0 * 14.0, places=2)

        # 3. Sub-meter orthogonal crossing detection, _fmt(-0), and OBJ group sanitization
        micro_bowtie = [(0.0, -0.05), (0.0, 0.05), (-9e-7, 0.0), (9e-7, 0.0)]
        self.assertTrue(ring_self_intersects(micro_bowtie))
        self.assertEqual(_fmt(-1e-9), "0")
        with tempfile.TemporaryDirectory() as tmp:
            obj_p = Path(tmp) / "sanitized.obj"
            write_obj([utm_mesh], obj_p)
            first_group = next(line for line in obj_p.read_text(encoding="utf-8").splitlines() if line.startswith("g "))
            self.assertEqual(first_group, "g Tower_A1__Wing")

    def test_non_dyadic_cellsize_and_diagonal_pinch_points_in_trace_footprint(self):
        from gf7_white_model.geometry import ring_self_intersects
        from gf7_white_model.grid import AsciiGrid

        # GF-7 native 0.65 m cellsize at UTM offset + diagonal roof noise + corner-pinched cavity
        ncols, nrows = 24, 24
        dsm_v = [[100.0] * ncols for _ in range(nrows)]
        dtm_v = [[100.0] * ncols for _ in range(nrows)]
        for r in range(3, 21):
            for c in range(3, 21):
                dsm_v[r][c] = 116.0
        # Two diagonal single-pixel low spots inside roof: (7, 7) and (8, 8)
        dsm_v[7][7] = 100.0
        dsm_v[8][8] = 100.0
        # Exterior corner cut (3, 20) diagonally touching an interior 2x2 low cavity (4..5, 18..19)
        dsm_v[3][20] = 100.0
        for r in (4, 5):
            for c in (18, 19):
                dsm_v[r][c] = 100.0

        dsm = AsciiGrid(ncols, nrows, 512000.15, 3456000.35, 0.65, -9999.0, dsm_v)
        dtm = AsciiGrid(ncols, nrows, 512000.15, 3456000.35, 0.65, -9999.0, dtm_v)
        buildings, _ = extract_buildings(dsm, dtm, min_area=10.0)
        self.assertEqual(len(buildings), 1)
        b = buildings[0]
        self.assertFalse(ring_self_intersects(b.footprint))
        for h in b.holes:
            self.assertFalse(ring_self_intersects(h))
        qa = b.to_mesh("zero").check()
        self.assertTrue(qa["ok"], qa)

    def test_empty_rings_and_invalid_parameters_raise_clean_value_error(self):
        # Empty ring under coord_mode='lonlat' must raise ValueError, not ZeroDivisionError
        empty_ring_geo = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"height_m": 10},
                    "geometry": {"type": "Polygon", "coordinates": [[]]},
                }
            ],
        }
        with self.assertRaises(ValueError):
            extrude_geojson(empty_ring_geo, coord_mode="lonlat")
        with self.assertRaises(ValueError):
            extrude_geojson(empty_ring_geo, coord_mode="wgs84")
        with self.assertRaises(ValueError):
            extract_buildings(build()[0], None, height_percentile=150.0)
        with self.assertRaises(ValueError):
            extract_buildings(build()[0], None, min_height=float("nan"))
        with self.assertRaises(ValueError):
            extract_buildings(build()[0], None, regularize_fill=-0.2)

    def test_randomized_utm_stairstep_grids_produce_watertight_manifolds(self):
        import random
        from gf7_white_model.grid import AsciiGrid

        rng = random.Random(20261224)
        checked = 0
        for _ in range(40):
            n = 18
            dtm_v = [[100.0] * n for _ in range(n)]
            dsm_v = [
                [114.0 if (2 <= r < 16 and 2 <= c < 16 and rng.random() > 0.28) else 100.0 for c in range(n)]
                for r in range(n)
            ]
            dsm = AsciiGrid(n, n, 512000.15, 3456000.35, 0.65, -9999.0, dsm_v)
            dtm = AsciiGrid(n, n, 512000.15, 3456000.35, 0.65, -9999.0, dtm_v)
            buildings, _ = extract_buildings(dsm, dtm, min_area=5.0, simplify_tolerance=0.8)
            for b in buildings:
                qa = b.to_mesh("ground").check()
                self.assertTrue(qa["ok"], qa)
                checked += 1
        self.assertGreater(checked, 30)


if __name__ == "__main__":
    unittest.main()
