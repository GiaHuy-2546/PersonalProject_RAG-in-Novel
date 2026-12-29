"""Split cleaned novel chapters into overlapping paragraph-based chunks (chunks.jsonl)."""

import json
import re
from pathlib import Path

CLEAN_DIR = Path("clean")
CHUNK_WORDS = 500
OVERLAP_WORDS = 80

SENTENCE_SPLIT = re.compile(r"(?<=[.!?][”’\"])\s+|(?<=[.!?])\s+")


def split_long_paragraph(para: str, max_words: int) -> list[str]:
    """Fallback: split a single oversized paragraph by sentence boundaries."""
    sentences = SENTENCE_SPLIT.split(para)
    parts: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for sent in sentences:
        w = len(sent.split())
        if buf and buf_words + w > max_words:
            parts.append(" ".join(buf))
            buf, buf_words = [], 0
        buf.append(sent)
        buf_words += w

    if buf:
        parts.append(" ".join(buf))
    return parts


def build_overlap(current: list[str], overlap_words: int) -> tuple[list[str], int]:
    """Take trailing paragraphs up to overlap_words; fall back to trailing sentences if needed."""
    overlap: list[str] = []
    ov_words = 0

    for prev in reversed(current):
        pw = len(prev.split())
        if ov_words + pw <= overlap_words:
            overlap.append(prev)
            ov_words += pw
            continue

        # Last paragraph is too long and nothing kept yet -> take its trailing sentences.
        if not overlap:
            tail: list[str] = []
            for sent in reversed(SENTENCE_SPLIT.split(prev)):
                sw = len(sent.split())
                if tail and ov_words + sw > overlap_words:
                    break
                tail.append(sent)
                ov_words += sw
            overlap.append(" ".join(reversed(tail)))
        break

    return list(reversed(overlap)), ov_words


def chunk_paragraphs(paragraphs: list[str], chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP_WORDS) -> list[str]:
    # Expand any single paragraph that exceeds chunk_words.
    units: list[str] = []
    for p in paragraphs:
        units.extend(split_long_paragraph(p, chunk_words) if len(p.split()) > chunk_words else [p])

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for unit in units:
        w = len(unit.split())
        if current and current_words + w > chunk_words:
            chunks.append("\n\n".join(current))
            current, current_words = build_overlap(current, overlap_words)

        current.append(unit)
        current_words += w

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_book(book_dir: Path) -> None:
    meta = json.loads((book_dir / "metadata.json").read_text(encoding="utf-8"))
    book_id = re.sub(r"[^a-z0-9]+", "_", meta["title"].lower()).strip("_")
    out_path = book_dir / "chunks.jsonl"

    records: list[dict] = []
    for ch in meta["chapters"]:
        raw = (book_dir / ch["file"]).read_text(encoding="utf-8").strip()
        blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
        # Skip the "Chapter N. Title" heading line (stored in metadata instead).
        paragraphs = blocks[1:] if len(blocks) > 1 and blocks[0].startswith("Chapter ") else blocks

        for idx, text in enumerate(chunk_paragraphs(paragraphs)):
            records.append({
                "id": f"{book_id}_ch{ch['chapter']:03d}_{idx:03d}",
                "text": text,
                "metadata": {
                    "book": meta["title"],
                    "volume": ch["volume"],
                    "chapter": ch["chapter"],
                    "chapter_title": ch["title"],
                    "chunk_index": idx,
                    "words": len(text.split()),
                },
            })

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    sizes = [r["metadata"]["words"] for r in records]
    avg = sum(sizes) / len(sizes) if sizes else 0
    print(f"Done: {meta['title']} — {len(records)} chunks (min={min(sizes)}, avg={avg:.0f}, max={max(sizes)} words) -> {out_path}")


if __name__ == "__main__":
    for meta_file in sorted(CLEAN_DIR.glob("*/metadata.json")):
        chunk_book(meta_file.parent)
