"""Embed chunks.jsonl with a multilingual model and store them in ChromaDB."""

import json
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer

CLEAN_DIR = Path("clean")
DB_DIR = Path("data/basic_rag/chroma")
COLLECTION_NAME = "novels"
EMBED_MODEL = "BAAI/bge-m3"
BATCH_SIZE = 16


def pick_device() -> str:
    """Use CUDA only if the installed PyTorch build includes kernels for this GPU."""
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        if f"sm_{major}{minor}" in torch.cuda.get_arch_list():
            return "cuda"
    return "cpu"


def load_chunks(clean_dir: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(clean_dir.glob("*/chunks.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def format_for_embedding(rec: dict) -> str:
    m = rec["metadata"]
    header = f"[{m['book']} | {m['volume']} | Chapter {m['chapter']}. {m['chapter_title']}]"
    return f"{header}\n\n{rec['text']}"


def build_index() -> None:
    chunks = load_chunks(CLEAN_DIR)
    if not chunks:
        raise SystemExit(f"No chunks.jsonl found in {CLEAN_DIR}. Run src/chunk.py first.")

    device = pick_device()
    print(f"Loading model '{EMBED_MODEL}' on {device}...")
    model = SentenceTransformer(EMBED_MODEL, device=device)

    texts = [format_for_embedding(c) for c in chunks]
    print(f"Embedding {len(chunks)} chunks (batch_size={BATCH_SIZE})...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Recreate collection so re-running never leaves stale chunks behind.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
    )

    # ChromaDB handles batched inserts cleanly.
    insert_batch = 250
    for i in range(0, len(chunks), insert_batch):
        batch = chunks[i : i + insert_batch]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings[i : i + insert_batch].tolist(),
        )

    print(f"Done: indexed {collection.count()} chunks into {DB_DIR} (collection='{COLLECTION_NAME}').")


if __name__ == "__main__":
    build_index()
