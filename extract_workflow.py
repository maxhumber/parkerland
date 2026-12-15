"""Extract chapter geography with run_workflow."""

import json
from pathlib import Path


def objects(**fields):
    item = {"type": "object", "properties": fields, "required": list(fields)}
    return {"type": "array", "items": item}


def choice(*values):
    return {"type": ["string", "null"] if None in values else "string", "enum": list(values)}


text_field = {"type": "string"}
places = objects(
    name=text_field,
    kind=choice("port", "settlement", "fortress", "monastery", "island", "realm", "open_sea",
                "inland_sea", "gulf", "lake", "river", "mountain", "forest", "plain_or_desert"),
    aliases={"type": "array", "items": text_field},
    quote=text_field,
)
relations = objects(
    source=text_field, target=text_field, evidence=choice("direct", "contextual"),
    relation_type=choice("direction", "distance", "on_coast_of", "island_in", "in_region",
                         "borders", "on_river", "across_water", "strait_between", "near"),
    direction=choice("N", "NE", "E", "SE", "S", "SW", "W", "NW", None),
    distance_value={"type": ["number", "null"]},
    distance_unit=choice("miles", "leagues", "days", "weeks", "months", "hours", None),
    distance_raw={"type": ["string", "null"]},
    travel_mode=choice("foot", "horse", "wagon", "ship", "army", None),
    via_water={"type": ["string", "null"]}, to_border={"type": "boolean"}, quote=text_field,
)
SCHEMA = {
    "type": "object", "properties": {"places": places, "relations": relations},
    "required": ["places", "relations"],
}

INSTRUCTIONS = """Extract named places and spatial relationships from this chapter.
Copy a short continuous quote exactly for each place and relation. Use null for missing details.
Include both endpoints and any named water crossing in places. Exclude local landmarks and
generic nouns. Preserve spelling (Ancola and Angkola are distinct). Keep aliases under five words.
Use port for coastal settlements, settlement for inland towns. A river ferry alone is insufficient.
Classify bays as gulfs, seas reached through straits as inland seas, and the Golden Sea as a lake.

Resolve “here” from the scene. Mark evidence contextual if the relation or either endpoint
depends on context. Omit guesses, hypothetical routes and journeys with unknown origins.
Use in_region for explicit containment, on_coast_of for an identified coast, across_water
for voyages and near for consecutive nearby land stops. Record each leg and travel mode
separately. Set via_water only for a named crossing.

Direction runs from source to target. If X is west of Y, X → Y is E. Never infer direction
from travel order. Copy the distance phrase into distance_raw. Use the midpoint for a range,
null for vague quantities. Set to_border only for distances to the target realm’s border.
Call finish with the JSON. Do not call other tools."""

root = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
options = args if isinstance(args, dict) else {}
model = options.get("model") or "flash"
batch_size = int(options.get("batch_size", 16))
max_retries = int(options.get("max_retries", 3))
jobs = []
for path in sorted((root / "chapters").glob("*/manifest.json")):
    if options.get("book_id") and path.parent.name != options["book_id"]:
        continue
    book = json.loads(path.read_text())
    out = root / (options.get("output_dir") or "extracted") / book["book_id"]
    out.mkdir(parents=True, exist_ok=True)
    for chapter in book["chapters"]:
        source = path.parent / chapter["file"]
        target = out / source.with_suffix(".json").name
        if options.get("force") or not target.exists():
            jobs.append((book["book_id"], chapter, source, target))


def validation_errors(result, text):
    names = {place["name"] for place in result["places"]}
    for item in result["places"] + result["relations"]:
        if not item["quote"].strip() or item["quote"] not in text:
            yield f"Copy this quote exactly: {item['quote']!r}"
    for edge in result["relations"]:
        a, b = edge["source"], edge["target"]
        if a == b or not {a, b} <= names:
            yield f"Check endpoints in places: {a} → {b}"
        if edge["via_water"] and edge["via_water"] not in names:
            yield f"Missing crossing in places: {edge['via_water']}"


async def extract_one(job):
    book, chapter, source, target = job
    text = source.read_text()
    index = chapter["index"]
    prompt = f"{INSTRUCTIONS}\n\n{book}, chapter {index}: {chapter['title']}\n\n{text}"
    extractor = agent(role=f"{book[:18]} ch{index:02d}", model=model)
    for attempt in range(max_retries + 1):
        result = await extractor(prompt, schema=SCHEMA)
        errors = list(validation_errors(result, text))
        if not errors:
            payload = {"book_id": book, "chapter_index": index, "model": model, "extraction": result}
            target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            return True
        log(f"{source}, attempt {attempt + 1}: {errors[0]}")
        prompt = "Return the full corrected JSON via finish.\n" + "\n".join(errors)
    return False


saved = 0
for start in range(0, len(jobs), batch_size):
    results = await parallel(jobs[start:start + batch_size], extract_one)
    saved += sum(results)
    log(f"Saved {saved}/{len(jobs)} chapters")
if saved != len(jobs):
    raise ValueError("Rerun to retry missing chapters.")
