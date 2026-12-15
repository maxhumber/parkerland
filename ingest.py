"""Ingest .epub and .mobi books from books/ into clean chapter text files in chapters/."""

import json
from pathlib import Path
import re
import shutil
import sys

from bs4 import BeautifulSoup
import ebooklib
from ebooklib import epub
import mobi

ROOT = Path(__file__).parent
BOOKS_DIR = ROOT / "books"
CHAPTERS_DIR = ROOT / "chapters"


def slugify(name: str) -> str:
    base = re.sub(r"\s*\([^)]*$", "", name)
    base = re.sub(r"\s*-\s*K\.?\s*J\.?\s*Parker.*$", "", base, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-") or "book"


def chapter_text(soup):
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    blocks = []
    tags = ["h1", "h2", "h3", "h4", "p", "div", "blockquote"]
    for el in soup.find_all(tags):
        if el.name == "div" and el.find(tags):
            continue
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if text:
            blocks.append(text)
    return "\n\n".join(blocks) if blocks else re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()


def collect_chapters(parts):
    chapters = []
    for raw in parts:
        soup = BeautifulSoup(raw, "lxml")
        text = chapter_text(soup)
        head = text[:800].lower()
        if chapters and (head.startswith("extras ") or ("if you enjoyed" in head and "look out for" in head)):
            break
        if len(text.split()) < 500 or any(m in head[:600] for m in ("copyright ©", "all rights reserved", "also by k.")):
            continue
        heading = soup.find(["h1", "h2", "h3"])
        title = heading.get_text(" ", strip=True) if heading else ""
        first = text.partition("\n")[0].strip()
        fallback = first if first and len(first) <= 60 else f"Chapter {len(chapters) + 1}"
        chapters.append((title or fallback, text))
    return chapters


def extract_chapters_from_epub(epub_path: Path) -> list[tuple[str, str]]:
    book = epub.read_epub(str(epub_path))
    parts = [item.get_content().decode("utf-8", errors="ignore")
             for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)]
    return collect_chapters(parts)


def read_book(path):
    if path.suffix.lower() == ".epub":
        return extract_chapters_from_epub(path)
    tempdir, extracted = mobi.extract(str(path))
    try:
        source = Path(extracted)
        if source.suffix.lower() == ".epub":
            return extract_chapters_from_epub(source)
        raw = source.read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"<mbp:pagebreak\s*/?>", raw, flags=re.I)
        if len(parts) <= 2:
            parts = re.split(r"(?=<h[12]\b)", raw, flags=re.I)
        return collect_chapters(parts)
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)


def ingest_book(book_path):
    chapters = read_book(book_path)
    slug = slugify(book_path.stem)
    out_dir = CHAPTERS_DIR / slug
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    manifest = {"book_id": slug, "source_file": book_path.name, "chapters": []}
    for idx, (title, text) in enumerate(chapters, start=1):
        ch_file = f"ch{idx:02d}.txt"
        (out_dir / ch_file).write_text(text + "\n", encoding="utf-8")
        manifest["chapters"].append({"index": idx, "file": ch_file, "title": title, "words": len(text.split())})

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{slug}: {len(chapters)} chapters")


def main():
    targets = map(Path, sys.argv[1:]) if sys.argv[1:] else sorted(BOOKS_DIR.glob("*"))
    for path in targets:
        if path.is_file() and path.suffix.lower() in {".epub", ".mobi", ".azw", ".azw3"}:
            ingest_book(path)


if __name__ == "__main__":
    main()
