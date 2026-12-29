"""Simple CLI Q&A over indexed novels using ChromaDB + Groq API."""

import os
import sys
from pathlib import Path

import chromadb
import torch
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

DB_DIR = Path("data/basic_rag/chroma")
COLLECTION_NAME = "novels"
TOP_K = 6

SYSTEM_PROMPT = """You are a helpful literary Q&A assistant.
Answer the user's question strictly using ONLY the provided excerpts from the novel.
- Reply in the same language as the user's question (Vietnamese or English).
- Cite supporting excerpts inline like [1], [2].
- Do NOT rely on outside knowledge of the novel. If the excerpts do not contain enough information, say so clearly."""


def pick_device() -> str:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        if f"sm_{major}{minor}" in torch.cuda.get_arch_list():
            return "cuda"
    return "cpu"


def build_context(docs: list[str], metas: list[dict]) -> str:
    blocks = []
    for i, (doc, m) in enumerate(zip(docs, metas), 1):
        label = f"{m['volume']} | Chapter {m['chapter']}. {m['chapter_title']}"
        blocks.append(f"[{i}] ({label})\n{doc}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str, col, embedder: SentenceTransformer, groq_client: Groq, model_name: str, top_k: int = TOP_K) -> None:
    q_emb = embedder.encode([question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q_emb, n_results=top_k)

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    context = build_context(docs, metas)
    user_prompt = f"Excerpts:\n{context}\n\nQuestion: {question}"

    chat = groq_client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    print("\n" + chat.choices[0].message.content.strip())
    print("\nSources:")
    for i, (m, d) in enumerate(zip(metas, dists), 1):
        print(f"  [{i}] {m['volume']} | Ch {m['chapter']}. {m['chapter_title']} (dist={d:.3f})")


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")
    if not api_key or not model_name:
        raise SystemExit("Missing GROQ_API_KEY or GROQ_MODEL in .env")

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    col = chroma_client.get_collection(COLLECTION_NAME)
    embed_model = (col.metadata or {}).get("embed_model", "BAAI/bge-m3")

    device = pick_device()
    print(f"Loading '{embed_model}' on {device} (Groq model: {model_name})...")
    embedder = SentenceTransformer(embed_model, device=device)
    groq_client = Groq(api_key=api_key)

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:]).strip()
        answer_question(question, col, embedder, groq_client, model_name)
        return

    print("Ready! Enter a question (type 'exit' to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        answer_question(question, col, embedder, groq_client, model_name)


if __name__ == "__main__":
    main()
