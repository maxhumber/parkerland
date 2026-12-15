import json
import math
import unittest
from collections import defaultdict

import build_atlas
from parkerland import checks

DOCS = build_atlas.OUT_FILE.parent
ATLAS = json.loads(build_atlas.OUT_FILE.read_text().removeprefix("const atlasData = "))
NODES = ATLAS["nodes"]
COORDS = ATLAS["coords"]
LAND = [checks.polygon(path) for path in ATLAS["land_paths"]]


class AtlasTests(unittest.TestCase):
    def test_land_and_water(self):
        for name, node in NODES.items():
            rings = sum(checks.contains(COORDS[name], poly) for poly in LAND)
            expected = 2 if node["kind"] == "lake" else int(node["terrain"] != "water")
            self.assertEqual(rings, expected, name)

    def test_islands(self):
        for name, node in NODES.items():
            if node["terrain"] == "island":
                shore = next(p for p in LAND if checks.contains(COORDS[name], p))
                for other, point in COORDS.items():
                    if other != name and checks.contains(point, shore):
                        self.assertNotIn(NODES[other]["terrain"], {"island", "water"}, name)

    def test_ports(self):
        for name, node in NODES.items():
            if node["kind"] != "port":
                continue
            point = COORDS[name]
            coast = next(p for p in LAND if checks.contains(point, p))
            self.assertLessEqual(min(math.dist(point, p) for p in coast), 3.1, name)
            for x, y, radius in ATLAS["highlands"]:
                self.assertGreaterEqual(math.dist(point, (x, y)), radius, name)

    def test_borders(self):
        territories = ATLAS["territories"]
        realms = {name for name, node in NODES.items() if node["kind"] == "realm"}
        self.assertEqual(realms, {t["id"] for t in territories})
        x, y, width, height = ATLAS["bounds"]
        borders = defaultdict(list)
        for realm in territories:
            for path in realm["paths"]:
                points = checks.polygon(path)
                for a, b in zip(points, points[1:] + points[:1]):
                    if a[0] == b[0] and a[0] in (x, x + width):
                        continue
                    if a[1] == b[1] and a[1] in (y, y + height):
                        continue
                    borders[realm["land"], tuple(sorted((a, b)))].append(realm["id"])
        for owners in borders.values():
            self.assertEqual(len(owners), 2)
            self.assertNotEqual(*owners)

    def test_rivers_reach_coast_without_doubling_back(self):
        shore = {p for path in ATLAS["land_paths"] for p in path.split()}
        for river in ATLAS["rivers"]:
            pts = river["points"]
            x, y = pts[0]
            mx, my = pts[-1]
            progress = [(a - x) * (mx - x) + (b - y) * (my - y) for a, b in pts]
            self.assertTrue(all(a < b for a, b in zip(progress, progress[1:])), river["name"])
            self.assertIn(f"{mx:.1f},{my:.1f}", shore)

    def test_sources(self):
        self.assertEqual(set(NODES), set(COORDS))
        for edge in ATLAS["edges"]:
            self.assertIn(edge["source"], NODES)
            self.assertIn(edge["target"], NODES)
            self.assertTrue(edge["book"] and edge["chapter"])

    def test_viewer(self):
        html = (DOCS / "index.html").read_text()
        for name in ("atlas.js", "llms.txt", "favicon.svg", "og-map.png"):
            self.assertIn(name, html)
            self.assertGreater((DOCS / name).stat().st_size, 0)

    def test_compass_bearings(self):
        errors = []
        for edge in ATLAS["edges"]:
            direction = build_atlas.DIR_VECTORS.get(edge.get("direction"))
            if not direction:
                continue
            x, y = COORDS[edge["source"]]
            u, v = COORDS[edge["target"]]
            dx, dy = u - x, v - y
            dot = dx * direction[0] + dy * direction[1]
            cross = dx * direction[1] - dy * direction[0]
            errors.append(abs(math.atan2(cross, dot)))
        self.assertGreaterEqual(sum(e <= math.pi / 4 for e in errors) / len(errors), 0.94)

    @unittest.skipUnless(build_atlas.EXTRACTED_DIR.is_dir(), "Local extractions absent")
    def test_reproducible_build(self):
        records = build_atlas.load_extractions()
        atlas = build_atlas.build_atlas(records)
        self.assertEqual(build_atlas.atlas_script(atlas), build_atlas.OUT_FILE.read_text())
        self.assertEqual(build_atlas.place_index(atlas), (DOCS / "llms.txt").read_text())

    @unittest.skipUnless(build_atlas.EXTRACTED_DIR.is_dir() and (build_atlas.ROOT / "chapters").is_dir(),
                         "Local extractions or chapters absent")
    def test_quotes(self):
        records = build_atlas.load_extractions()
        self.assertTrue(records)
        checks.validate_extractions(records, build_atlas.ROOT)
