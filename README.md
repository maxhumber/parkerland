# Parkerland

[Parkerland](https://maxhumber.github.io/parkerland/) is an unofficial map of K. J. Parker’s *Siege*, *Corax*, and *Loyal Opposition* trilogies.

Select a place like [Olbia](https://maxhumber.github.io/parkerland/#olbia) to read the passages that put it there.

[![Map of Parkerland](docs/og-map.png)](https://maxhumber.github.io/parkerland/)

## How the map works

A language model pulled directions, distances, and travel times from all nine books. A solver fits the places together, then draws the coastline, rivers, and borders. The map isn’t to scale.

## Run locally

Open [docs/index.html](docs/index.html) in a browser. No server needed.

The map uses the place descriptions in [places.json](places.json). To update them, edit the file and rebuild with the local chapter extractions.

For a fresh extraction, put EPUB or MOBI files in `books/` and run `uv run python ingest.py`. Then run `extract_workflow.py` in a `run_workflow` environment. The books, chapters, and extractions aren’t included.

```sh
uv run python build_atlas.py
uv run python -m unittest
```

Quotes © K. J. Parker.
