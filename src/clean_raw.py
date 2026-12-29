"""Clean raw Project Gutenberg novels into chapter files and metadata.json."""

import json
import re
from pathlib import Path

RAW_DIR = Path("raw")
OUT_DIR = Path("clean")

PAGE_MARKER = re.compile(r"^\d{4,6}[a-zA-Z]?$")
VOLUME_LINE = re.compile(r"^VOLUME\s+[A-Z0-9]+$", re.IGNORECASE)
CHAPTER_LINE = re.compile(r"^Chapter\s+(\d+)\.?\s*(.*)$", re.IGNORECASE)
ITALIC = re.compile(r"(?<!\w)_(.+?)_(?!\w)")


def get_header(text: str, key: str, default: str = "") -> str:
    match = re.search(rf"^{key}:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
    return match.group(1).strip() if match else default


def clean_paragraph(lines: list[str]) -> str:
    text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return ITALIC.sub(r"\1", text)


def parse_chapters(text: str) -> list[dict]:
    lines = [l.strip() for l in text.splitlines() if not PAGE_MARKER.match(l.strip())]

    # Skip table of contents: start at the first Chapter followed by prose (not another Chapter/VOLUME).
    start = 0
    volume = None
    for i, line in enumerate(lines):
        if VOLUME_LINE.match(line):
            volume = line.upper()
        elif CHAPTER_LINE.match(line):
            nxt = next((l for l in lines[i + 1 :] if l), "")
            if nxt and not CHAPTER_LINE.match(nxt) and not VOLUME_LINE.match(nxt):
                # Ignore wrapped second line of a long chapter title (e.g., Chapter 61).
                if lines[i + 1]:
                    nxt = next((l for l in lines[i + 2 :] if l), "")
                if not CHAPTER_LINE.match(nxt) and not VOLUME_LINE.match(nxt):
                    start = i
                    break

    chapters: list[dict] = []
    para: list[str] = []

    def flush() -> None:
        if chapters and para:
            chapters[-1]["paragraphs"].append(clean_paragraph(para))
        para.clear()

    i = start
    while i < len(lines):
        line = lines[i]
        if not line:
            flush()
        elif VOLUME_LINE.match(line):
            flush()
            volume = line.upper()
        elif m := CHAPTER_LINE.match(line):
            flush()
            title_parts = [m.group(2)] if m.group(2) else []
            while i + 1 < len(lines) and lines[i + 1] and not CHAPTER_LINE.match(lines[i + 1]):
                i += 1
                title_parts.append(lines[i])
            title = ITALIC.sub(r"\1", " ".join(title_parts)).strip().rstrip(".")
            chapters.append({"chapter": int(m.group(1)), "volume": volume, "title": title, "paragraphs": []})
        else:
            para.append(line)
        i += 1

    flush()
    return chapters


def clean_book(path: Path) -> None:
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")

    start = re.search(r"\*\*\* START OF .*? \*\*\*", raw)
    end = re.search(r"\*\*\* END OF .*? \*\*\*", raw)
    header = raw[: start.start()] if start else ""
    body = raw[start.end() : end.start()] if start and end else raw
    body = re.split(r"\nFOOTNOTES:\s*\n", body, maxsplit=1)[0]

    title = get_header(header, "Title", path.stem)
    author = get_header(header, "Author", "Unknown")
    chapters = parse_chapters(body)

    book_dir = OUT_DIR / title
    chap_dir = book_dir / "chapters"
    chap_dir.mkdir(parents=True, exist_ok=True)
    for old in chap_dir.glob("ch_*.txt"):
        old.unlink()

    meta_chapters = []
    for ch in chapters:
        rel_file = f"chapters/ch_{ch['chapter']:03d}.txt"
        content = f"Chapter {ch['chapter']}. {ch['title']}\n\n" + "\n\n".join(ch["paragraphs"]) + "\n"
        (book_dir / rel_file).write_text(content, encoding="utf-8")
        meta_chapters.append({
            "chapter": ch["chapter"],
            "volume": ch["volume"],
            "title": ch["title"],
            "file": rel_file,
            "words": len(content.split()),
        })

    metadata = {"title": title, "author": author, "total_chapters": len(meta_chapters), "chapters": meta_chapters}
    (book_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {title} — {len(meta_chapters)} chapters -> {book_dir}")


if __name__ == "__main__":
    for txt_file in sorted(RAW_DIR.glob("*.txt")):
        clean_book(txt_file)
