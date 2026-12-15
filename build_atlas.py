"""Build docs/ and verify consistency from extracted chapter JSON."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from parkerland.checks import consistency, validate_extractions
from parkerland.geography import generate_geography
from parkerland.layout import DIR_VECTORS, Layout

ROOT = Path(__file__).parent
EXTRACTED_DIR = ROOT / "extracted"
OUT_FILE = ROOT / "docs" / "atlas.js"
SITE_URL = "https://maxhumber.github.io/parkerland"

PREFIXES = (
    "island republic of ", "principality of ", "kingdom of ", "empire of ",
    "island of ", "village called ", "river ",
)
SUFFIXES = (
    " empire", " confederacy", " nation", " territory", " river", " valley", " abbey", " peninsula",
)

GENERIC = {
    "bay", "west", "east", "north", "south", "empire", "city", "coast", "sea", "river",
    "island", "principate", "friendly coast", "known world", "mainland", "old country",
    "capital", "border", "mountains", "harbour", "harbor", "strait", "straits", "gulf",
    "lake", "lakes", "ocean", "peninsula", "gates", "republic",
}
KM_PER_DAY = {"foot": 30.0, "horse": 55.0, "wagon": 25.0, "ship": 120.0, "army": 20.0, None: 40.0}


def book_to_series(book_id: str) -> str:
    return "Loyal Opposition" if "svangerd" in book_id else ("Corax" if "corax" in book_id else "Siege")


def norm_key(name: str | None, aliases: dict[str, str] | None = None) -> str:
    s = re.sub(r"^(the|a|an)\s+", "", (name or "").strip().lower())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    for prefix in PREFIXES:
        if s.startswith(prefix) and len(s) > len(prefix) + 2:
            s = s[len(prefix):]
    for suffix in SUFFIXES:
        if s.endswith(suffix) and len(s) > len(suffix) + 2:
            s = s[:-len(suffix)]
    return aliases.get(s, s) if aliases else s


def coarse_kind(kind: str) -> str:
    if kind in {"open_sea", "inland_sea", "gulf", "lake"}:
        return "water"
    if kind in {"mountain", "river", "forest"}:
        return kind
    return "land"


def adjacency(pairs):
    neighbors = defaultdict(set)
    for a, b in pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def connected_groups(names, neighbors):
    remaining = set(names)
    while remaining:
        group = {min(remaining)}
        pending = list(group)
        while pending:
            new = (neighbors[pending.pop()] & remaining) - group
            pending.extend(new)
            group.update(new)
        remaining -= group
        yield group


def build_alias_map(records: list[dict]) -> dict[str, str]:
    kinds: dict[str, Counter[str]] = defaultdict(Counter)
    pairs = []
    for rec in records:
        for p in rec["extraction"].get("places", []):
            name = norm_key(p.get("name"))
            if not name or name in GENERIC:
                continue
            kinds[name][coarse_kind(p.get("kind", ""))] += 1
            for alias in p.get("aliases", []):
                an = norm_key(alias)
                if an and an != name and an not in GENERIC:
                    pairs.append((an, name))

    dominant = {n: c.most_common(1)[0][0] for n, c in kinds.items()}
    spellings = {}
    for name in sorted(kinds):
        key = re.sub(r"([a-z])\1+", r"\1", name)
        if key in spellings:
            pairs.append((spellings[key], name))
        else:
            spellings[key] = name

    def rank(name):
        return kinds[name].total(), -len(name), name

    aliases = {}
    compatible = ((a, b) for a, b in pairs if a in kinds and dominant[a] == dominant[b])
    for group in connected_groups(kinds, adjacency(compatible)):
        aliases.update(dict.fromkeys(group, max(group, key=rank)))

    targets = defaultdict(set)
    for a, b in pairs:
        if a not in kinds:
            targets[a].add(aliases[b])
    for name, matches in targets.items():
        if len(matches) == 1:
            aliases[name] = matches.pop()
    return aliases


def estimate_km(r: dict) -> float | None:
    phrase = (r.get("distance_raw") or "").lower()
    if r.get("to_border") or "border" in phrase or phrase.startswith("many hundreds"):
        return None
    val, unit = r.get("distance_value"), r.get("distance_unit")
    if not isinstance(val, (int, float)) or val <= 0:
        return None
    d = KM_PER_DAY.get(r.get("travel_mode"), 40.0)
    f = {"miles": 1.609, "leagues": 4.828, "days": d, "weeks": 7 * d, "months": 30 * d, "hours": d / 8}
    return float(val) * f[unit] if unit in f else None


def load_extractions() -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(EXTRACTED_DIR.glob("*/*.json"))]


def resolve_kind(nid: str, votes: Counter, edges: list[dict]) -> str:
    total = sum(votes.values()) or 1
    if votes["lake"] > total * 0.4 or "lake" in nid:
        return "lake"
    if votes["gulf"] > total * 0.4 or "gulf" in nid or nid.startswith("bay of "):
        return "gulf"
    if votes["open_sea"] + votes["inland_sea"] >= max(1, total // 2) or nid.endswith(" sea") or "ocean" in nid:
        return "open_sea" if (votes["open_sea"] >= votes["inland_sea"] or "ocean" in nid) else "inland_sea"
    if votes["island"] >= 2 or any(e["source"] == nid and e["relation_type"] == "island_in" for e in edges) or (
        votes["island"] >= 1 and votes["island"] >= total * 0.3
    ):
        return "island"
    for feat in ("river", "mountain", "forest"):
        if votes[feat] > total * 0.45:
            return feat
    if votes["realm"] >= 9 or (votes["realm"] > total * 0.5 and votes["port"] <= votes["realm"]):
        return "realm"
    if votes["port"] and any(
        e["relation_type"] in {"across_water", "on_coast_of"} and nid in (e["source"], e["target"])
        for e in edges
    ):
        return "port"
    if (votes["port"] >= 2 and votes["port"] >= votes["settlement"] * 0.35) or any(
        e["source"] == nid and e["relation_type"] == "on_coast_of" and e.get("direction") for e in edges
    ):
        return "port"
    if votes["monastery"] >= max(1, votes["settlement"]):
        return "monastery"
    if votes["fortress"] >= max(1, votes["settlement"]):
        return "fortress"
    if votes["plain_or_desert"] > total * 0.5:
        return "plain_or_desert"
    return "realm" if votes["realm"] > votes["settlement"] else "settlement"


def collect_edges(records, places, aliases):
    for rec in records:
        book = rec["book_id"]
        citation = {"book": book, "series": book_to_series(book), "chapter": rec["chapter_index"]}
        for relation in rec["extraction"]["relations"]:
            src = norm_key(relation["source"], aliases)
            tgt = norm_key(relation["target"], aliases)
            if src == tgt or src not in places or tgt not in places:
                continue
            km = estimate_km(relation)
            water = norm_key(relation.get("via_water"), aliases)
            if water in GENERIC:
                water = None
            edge = {
                **relation, **citation, "source": src, "target": tgt, "via_water": water,
                "km": round(km, 1) if km else None, "contextual": relation.get("evidence") == "contextual",
                "quote": (relation.get("quote") or "").strip(),
            }
            if edge.get("distance_raw") in ("null", "None"):
                edge["distance_raw"] = None
            yield edge
            if water in places and water not in (src, tgt):
                for a, b in ((src, water), (water, tgt)):
                    yield {
                        **citation, "source": a, "target": b, "relation_type": "across_water",
                        "derived": True, "quote": edge["quote"],
                    }


def load_reconciliations() -> dict:
    path = ROOT / "reconciliations.json"
    if not path.is_file():
        return {"notes": {}, "ignored_edges": []}
    return json.loads(path.read_text(encoding="utf-8"))


def edge_conflict_reason(edge: dict, ignored: dict[tuple, str]) -> str | None:
    if edge.get("derived"):
        return None
    key = (edge["source"], edge["target"], edge["relation_type"], edge["book"], edge["chapter"])
    return ignored.get(key)


def build_graph(records):
    series = ["Siege", "Corax", "Loyal Opposition"]
    notes = json.loads((ROOT / "places.json").read_text())
    reconciliations = load_reconciliations()
    conflict_notes = reconciliations.get("notes", {})
    ignored = {
        (item["source"], item["target"], item["relation_type"], item["book"], item["chapter"]): item.get("reason", "")
        for item in reconciliations.get("ignored_edges", [])
    }
    aliases = build_alias_map(records)
    places = defaultdict(list)
    for rec in records:
        book = rec["book_id"]
        for place in rec["extraction"]["places"]:
            nid = norm_key(place["name"], aliases)
            if nid and nid not in GENERIC:
                places[nid].append((book, rec["chapter_index"], place))

    edges = list(collect_edges(records, places, aliases))
    for edge in edges:
        if (reason := edge_conflict_reason(edge, ignored)) is not None:
            edge["conflict"] = True
            if reason:
                edge["conflict_reason"] = reason
    degree = Counter(e[key] for e in edges for key in ("source", "target"))
    nodes = {}
    for nid, entries in places.items():
        names = Counter(p["name"].strip() for _, _, p in entries)
        name = max(names, key=lambda key: (names[key], -len(key)))
        other = {a.strip() for _, _, p in entries for a in p["aliases"] if a and len(a.split()) <= 4}
        kind = resolve_kind(nid, Counter(p["kind"] for _, _, p in entries), edges)
        terrain = {"island": "island", "port": "coastal"}.get(kind, coarse_kind(kind))
        mentions = [{"book": b, "series": book_to_series(b), "chapter": ch, "quote": p["quote"].strip()}
                    for b, ch, p in entries if p["quote"].strip()]
        mentions.sort(key=lambda m: (series.index(m["series"]), m["book"], m["chapter"]))
        nodes[nid] = {
            "id": nid, "name": name, "kind": kind, "terrain": terrain, "summary": notes.get(nid, ""),
            "conflict_note": conflict_notes.get(nid, ""),
            "aliases": sorted((other | set(names)) - {name}),
            "books": list(dict.fromkeys(m["book"] for m in mentions)),
            "series": list(dict.fromkeys(m["series"] for m in mentions)),
            "mention_count": len(mentions), "degree": degree[nid], "mentions": mentions,
        }
    return nodes, edges, series


def compute_confidence(nid: str, edges: list[dict], coords: dict[str, tuple[float, float]], sigma: float) -> tuple[str, str]:
    books, neighbors = set(), set()
    for e in edges:
        a, b = e["source"], e["target"]
        if nid not in (a, b):
            continue
        if e.get("derived") or e.get("contextual"):
            continue
        if dvec := DIR_VECTORS.get(e.get("direction") or ""):
            dx, dy = coords[b][0] - coords[a][0], coords[b][1] - coords[a][1]
            if (mag := math.hypot(dx, dy)) > 1e-3 and (dx * dvec[0] + dy * dvec[1]) / mag >= math.cos(math.radians(30.0)):
                books.add(e["book"])
                neighbors.add(b if nid == a else a)
    if len(books) >= 2 and len(neighbors) >= 2 and sigma <= 75.0:
        return "High", "Bearings from several books agree."
    if books:
        return "Medium", "Direction is clearer than distance."
    return "Low", "Distance or indirect clues only."


def select_places(all_nodes, edges):
    def eligible(node):
        if node["terrain"] == "water":
            return node["degree"] >= 2
        mentions, books = (5, 3) if node["terrain"] == "island" else (3, 2)
        return node["mention_count"] >= mentions or len(node["books"]) >= books

    places = {key for key, node in all_nodes.items() if eligible(node)}
    neighbors = adjacency((e["source"], e["target"]) for e in edges)
    bridges = {k for k, near in neighbors.items()
               if all_nodes[k]["terrain"] in {"mountain", "river"} and len(near & places) >= 2}
    groups = connected_groups(places | bridges, neighbors)
    largest = max(groups, key=lambda g: (len(g), sum(all_nodes[k]["mention_count"] for k in g)))
    nodes = [all_nodes[k] for k in sorted(largest)]
    return nodes, [e for e in edges if e["source"] in largest and e["target"] in largest]


def build_atlas(records):
    nodes, edges, series = build_graph(records)
    map_nodes, map_edges = select_places(nodes, edges)
    active_edges = [e for e in map_edges if not e.get("conflict")]
    layout = Layout(map_nodes, active_edges)
    coords, all_sigmas = layout.solve()
    islands = {name for name, on_island in zip(layout.ids, layout.on_island) if on_island}
    coords, geo = generate_geography(map_nodes, coords, islands, active_edges)
    for n in map_nodes:
        n["uncertainty"] = all_sigmas[n["id"]]
        n["confidence"], n["location_note"] = compute_confidence(n["id"], active_edges, coords, all_sigmas[n["id"]])

    edge_fields = ("source", "target", "relation_type", "direction", "via_water",
                   "distance_raw", "book", "series", "chapter", "derived", "contextual",
                   "to_border", "quote", "conflict", "conflict_reason")
    return {
        "series": series,
        "nodes": {n["id"]: n for n in map_nodes},
        "node_ids": [n["id"] for n in map_nodes],
        "coords": coords,
        "edges": [{key: e[key] for key in edge_fields if e.get(key)} for e in map_edges],
        **geo,
    }


def place_index(atlas):
    lines = [
        f"# [Parkerland]({SITE_URL}/)", "",
        "Places in K. J. Parker’s Siege, Corax, and Loyal Opposition trilogies.",
        "Each link opens the map at that place and shows the passages from the books.", "",
    ]
    for node in sorted(atlas["nodes"].values(), key=lambda n: n["name"].lower()):
        slug = node["id"].replace(" ", "-")
        lines.append(f"- [{node['name']}]({SITE_URL}/#{slug}) {node['summary']}".rstrip())
    return "\n".join(lines) + "\n"


def atlas_script(atlas):
    data = json.dumps(atlas, separators=(",", ":"), ensure_ascii=False)
    return f"const atlasData = {data}\n"


def main():
    records = load_extractions()
    if not records:
        raise SystemExit(f"No chapter records found in {EXTRACTED_DIR}")
    validate_extractions(records, ROOT)
    atlas = build_atlas(records)
    OUT_FILE.write_text(atlas_script(atlas))
    OUT_FILE.with_name("llms.txt").write_text(place_index(atlas))
    print(f"{len(atlas['nodes'])} places", dict(consistency(records, atlas, norm_key)))


if __name__ == "__main__":
    main()
