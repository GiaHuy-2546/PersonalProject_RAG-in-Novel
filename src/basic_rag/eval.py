"""Mini benchmark for retrieval quality (Hit@K, MRR) and answer accuracy (LLM-as-judge)."""

import json
import os
import re
import time
from pathlib import Path

import chromadb
import torch
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from ask import COLLECTION_NAME, DB_DIR, SYSTEM_PROMPT, TOP_K, build_context, pick_device

BENCHMARK_PATH = Path("eval/benchmark.json")

JUDGE_PROMPT = """You are a strict RAG evaluator. Compare the Model Answer against the Reference Answer.
Return ONLY a JSON object with keys:
  "verdict": "PASS" | "PARTIAL" | "FAIL"
  "reason": short 1-sentence explanation (in English)

Rules:
- For normal questions: PASS if all key facts match the reference without hallucinating contradictions; PARTIAL if some key fact is missing or slightly imprecise; FAIL if wrong or refused when info was actually needed.
- For unanswerable questions (Reference starts with "ABSTAIN:"): PASS only if the model clearly refuses / says the excerpts do not contain this information; FAIL if it invents an answer."""


def parse_judge_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"verdict": "FAIL", "reason": f"Unparseable judge output: {text[:120]}"}


def call_groq(client: Groq, model: str, temperature: float, messages: list[dict]) -> str:
    """Call Groq with simple retry/backoff on free-tier 429 rate limits."""
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(model=model, temperature=temperature, messages=messages)
            return resp.choices[0].message.content.strip()
        except Exception as err:
            if "429" not in str(err) or attempt == 4:
                raise
            wait_s = 15 * (attempt + 1)
            print(f"    [429 rate limit] retrying in {wait_s}s...")
            time.sleep(wait_s)
    raise RuntimeError("Unreachable")


def run_benchmark(top_k: int = TOP_K) -> None:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")
    if not api_key or not model_name:
        raise SystemExit("Missing GROQ_API_KEY or GROQ_MODEL in .env")

    items = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    col = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION_NAME)
    embed_model = (col.metadata or {}).get("embed_model", "BAAI/bge-m3")
    embedder = SentenceTransformer(embed_model, device=pick_device())
    groq_client = Groq(api_key=api_key)

    hit3_scores: list[int] = []
    hit6_scores: list[int] = []
    mrr_scores: list[float] = []
    verdicts: list[str] = []

    print(f"Running {len(items)} benchmark questions (top_k={top_k}, model={model_name})...\n")

    for idx, item in enumerate(items, 1):
        t0 = time.perf_counter()
        q_emb = embedder.encode([item["question"]], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=q_emb, n_results=top_k)

        docs = res["documents"][0]
        metas = res["metadatas"][0]
        retrieved_chapters = [m["chapter"] for m in metas]

        # Retrieval metrics (only for answerable items).
        expected = set(item["expected_chapters"])
        ret_str = "-"
        if expected:
            hit3 = int(any(c in expected for c in retrieved_chapters[:3]))
            hit6 = int(any(c in expected for c in retrieved_chapters[:top_k]))
            rank = next((r for r, c in enumerate(retrieved_chapters, 1) if c in expected), None)
            rr = 1.0 / rank if rank else 0.0
            hit3_scores.append(hit3)
            hit6_scores.append(hit6)
            mrr_scores.append(rr)
            ret_str = f"hit@3={hit3} hit@{top_k}={hit6} rr={rr:.2f}"

        context = build_context(docs, metas)
        answer = call_groq(
            groq_client,
            model_name,
            0.2,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {item['question']}"},
            ],
        )

        judge_raw = call_groq(
            groq_client,
            model_name,
            0.0,
            [
                {"role": "system", "content": JUDGE_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question: {item['question']}\n"
                        f"Reference Answer: {item['expected_answer']}\n"
                        f"Model Answer: {answer}"
                    ),
                },
            ],
        )
        result = parse_judge_json(judge_raw)
        verdict = result.get("verdict", "FAIL").upper()
        verdicts.append(verdict)
        elapsed = time.perf_counter() - t0

        print(f"[{idx}/{len(items)}] {item['id']} ({item['lang']}, {item['type']}) — {verdict} ({elapsed:.1f}s)")
        print(f"    Expected ch: {item['expected_chapters']} | Retrieved ch: {retrieved_chapters} | {ret_str}")
        print(f"    Reason: {result.get('reason', '')}")
        if verdict != "PASS":
            print(f"    Answer preview: {answer[:220].replace(chr(10), ' ')}...")
        time.sleep(1.0)

    n_ans = len(hit6_scores)
    n_pass = verdicts.count("PASS")
    n_part = verdicts.count("PARTIAL")
    n_fail = verdicts.count("FAIL")
    score = (n_pass + 0.5 * n_part) / len(verdicts) * 100

    print("\n=== SUMMARY ===")
    print(f"Retrieval (n={n_ans} answerable): Hit@3={sum(hit3_scores)/n_ans:.1%} | Hit@{top_k}={sum(hit6_scores)/n_ans:.1%} | MRR={sum(mrr_scores)/n_ans:.3f}")
    print(f"Answers   (n={len(verdicts)} total): PASS={n_pass}, PARTIAL={n_part}, FAIL={n_fail} | Score={score:.1f}%")


if __name__ == "__main__":
    run_benchmark()
