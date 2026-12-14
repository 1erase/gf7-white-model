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


if __name__ == "__main__":
    unittest.main()
