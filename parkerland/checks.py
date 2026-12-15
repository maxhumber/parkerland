"""Validate chapter quotes and check spatial claims against the solved map."""

from collections import Counter, defaultdict
import math
from pathlib import Path

from parkerland.geography import LAND_MODES, contains, faces_sea
from parkerland.layout import DIR_VECTORS


def polygon(path):
    return [tuple(map(float, point.split(","))) for point in path.split()[1:-1]]


def geography(atlas, norm_key):
    land = [polygon(path) for path in atlas["land_paths"]]
    coords = atlas["coords"]
    rings = {name: [i for i, poly in enumerate(land) if contains(point, poly)]
             for name, point in coords.items()}
    regions = defaultdict(list)
    for region in atlas["territories"]:
        shapes = [polygon(path) for path in region["paths"]]
        regions[region["id"]].append((region["land"], shapes))
    rivers = {river["id"]: river["points"] for river in atlas["rivers"]}
    lookup = {}
    for nid, node in atlas["nodes"].items():
        lookup[nid] = nid
        for alias in [node["name"], *node.get("aliases", [])]:
            key = norm_key(alias)
            if key:
                lookup.setdefault(key, nid)
    return dict(coords=coords, nodes=atlas["nodes"], land=land, rings=rings, regions=regions, rivers=rivers, lookup=lookup)


def membership(place, owner, geo):
    rings = geo["rings"][place]
    if geo["nodes"][owner]["terrain"] == "island":
        return bool(rings) and rings == geo["rings"][owner]
    if owner not in geo["regions"]:
        return None
    point = geo["coords"][place]
    return any(index in rings and sum(contains(point, p) for p in shapes) % 2 == 1
               for index, shapes in geo["regions"][owner])


def shore_points(name, geo):
    if name in geo["regions"]:
        for index, shapes in geo["regions"][name]:
            coast = geo["land"][index]
            for point in coast[::3]:
                if sum(contains(point, shape) for shape in shapes) % 2:
                    yield point, coast
        return
    rings = geo["rings"][name]
    if len(rings) != 1:
        return
    coast = geo["land"][rings[0]]
    if geo["nodes"][name]["terrain"] == "island":
        for point in coast:
            yield point, coast
    else:
        pos = geo["coords"][name]
        nearest = min(coast, key=lambda p: math.dist(p, pos))
        if math.dist(nearest, pos) <= 3.1:
            yield nearest, coast


def coast_check(name, sea, geo):
    if geo["nodes"][sea]["terrain"] != "water":
        return None
    if geo["nodes"][sea]["kind"] == "lake":
        if not geo["rings"][sea]:
            return False
        lake = geo["land"][geo["rings"][sea][-1]]
        if name in geo["regions"]:
            return any(any(contains(p, shape) for shape in shapes)
                       for _, shapes in geo["regions"][name] for p in lake)
        return min(math.dist(geo["coords"][name], p) for p in lake) <= 3.1
    if name not in geo["regions"] and geo["nodes"][name]["kind"] == "realm":
        return None
    return any(faces_sea(point, geo["coords"][sea], coast) for point, coast in shore_points(name, geo))


def crossing(a, b, water, geo):
    if water:
        if water not in geo["coords"]:
            return None
        if geo["rings"][water]:
            return coast_check(a, water, geo) and coast_check(b, water, geo)
    for name in (a, b):
        if geo["nodes"][name]["terrain"] == "water":
            if geo["rings"][name]:
                return False
        elif not any(shore_points(name, geo)):
            return None if geo["nodes"][name]["kind"] != "port" else False
    return True


def shared_border(a, b, geo):
    regions = geo["regions"]
    if a not in regions or b not in regions:
        return None
    for i, shapes in regions[a]:
        vertices = {p for shape in shapes for p in shape}
        for j, neighbors in regions[b]:
            if i != j:
                continue
            for path in neighbors:
                for left, right in zip(path, path[1:] + path[:1]):
                    if left in vertices and right in vertices and contains(left, geo["land"][i]):
                        return True
    return False


def checks(edge, geo, norm_key):
    def lookup(name):
        key = norm_key(name)
        return geo["lookup"].get(key, key)

    a, b = lookup(edge["source"]), lookup(edge["target"])
    if a not in geo["coords"] or b not in geo["coords"]:
        yield "unmapped"
        return
    if a == b:
        yield None
        return

    kind = edge["relation_type"]
    mode = edge.get("travel_mode")
    start, end = geo["coords"][a], geo["coords"][b]
    if direction := edge.get("direction"):
        dx, dy = DIR_VECTORS[direction]
        x, y = end[0] - start[0], end[1] - start[1]
        yield bool(x or y) and abs(x * dy - y * dx) <= x * dx + y * dy
    if mode in LAND_MODES:
        rings = geo["rings"][a]
        yield len(rings) == 1 and rings == geo["rings"][b]
    if kind == "across_water" or mode == "ship" or edge.get("via_water"):
        yield crossing(a, b, lookup(edge.get("via_water")), geo)
    if kind == "in_region":
        yield membership(a, b, geo)
    elif kind == "on_coast_of":
        yield coast_check(a, b, geo)
    elif kind == "island_in":
        yield geo["nodes"][a]["terrain"] == "island" and geo["rings"][a] != geo["rings"][b]
    elif kind == "borders":
        yield shared_border(a, b, geo)
    elif kind == "on_river":
        path = geo["rivers"].get(b)
        yield min(math.dist(start, p) for p in path) < 10 if path else None
    elif kind in ("near", "strait_between"):
        yield None
    if kind == "distance" or edge.get("distance_raw"):
        yield None


def validate_extractions(records, root: Path):
    chapters_dir = root / "chapters"
    if not chapters_dir.is_dir():
        return
    for record in records:
        path = chapters_dir / record["book_id"] / f"ch{record['chapter_index']:02d}.txt"
        text = path.read_text(encoding="utf-8")
        data = record["extraction"]
        names = {p["name"] for p in data["places"]}
        for item in data["places"] + data["relations"]:
            if not item["quote"].strip() or item["quote"] not in text:
                raise ValueError(f"Unmatched quote in {path}")
        for edge in data["relations"]:
            if edge["source"] not in names or edge["target"] not in names:
                raise ValueError(f"Missing endpoint in {path}")


def consistency(records, atlas, norm_key):
    geo = geography(atlas, norm_key)
    reconciled = {
        (e["source"], e["target"], e["relation_type"], e["book"], e["chapter"])
        for e in atlas.get("edges", []) if e.get("conflict")
    }
    labels = {True: "pass", False: "conflict", None: "review", "unmapped": "unmapped"}
    counts = Counter()
    for record in records:
        book, chapter = record["book_id"], record["chapter_index"]
        for edge in record["extraction"]["relations"]:
            src = geo["lookup"].get(norm_key(edge["source"]), norm_key(edge["source"]))
            tgt = geo["lookup"].get(norm_key(edge["target"]), norm_key(edge["target"]))
            if (src, tgt, edge["relation_type"], book, chapter) in reconciled:
                counts["reconciled"] += 1
                continue
            results = list(checks(edge, geo, norm_key)) or [None]
            counts.update(labels[result] for result in results)
    return counts
