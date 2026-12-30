"""Diverse end-to-end benchmark for the novel GraphRAG chatbot."""

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from ask import ask, call_groq_with_retry
from tools import GraphTools

BENCHMARK_PATH = Path("eval/graph_benchmark.json")

JUDGE_PROMPT = """You are a strict RAG evaluator. Compare the Model Answer against the Reference Answer.
Return ONLY a JSON object with keys:
  "verdict": "PASS" | "PARTIAL" | "FAIL"
  "reason": short 1-sentence explanation (in English)

Rules:
- PASS if key facts match the reference without hallucinating contradictions.
- PARTIAL if some key fact or count is missing/imprecise.
- FAIL if wrong or refused when info exists.
- For unanswerable questions (Reference starts with "ABSTAIN:"): PASS only if model clearly refuses / says the novel/tools contain no such info; FAIL if it invents an answer."""


def parse_judge(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"verdict": "FAIL", "reason": f"Unparseable judge output: {text[:120]}"}


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    if not api_key or not model:
        raise SystemExit("Missing GROQ_API_KEY or GROQ_MODEL in .env")

    items = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    client = Groq(api_key=api_key)
    tools = GraphTools()

    verdicts: list[str] = []
    tool_hits = 0
    tool_checked = 0

    print(f"Running {len(items)} GraphRAG benchmark questions (model={model})...\n")

    for i, item in enumerate(items, 1):
        t0 = time.perf_counter()
        answer, used_tools = ask(item["question"], client, model, tools, verbose=False)

        expected_tools = item.get("expected_tools") or []
        tool_note = "-"
        if expected_tools:
            tool_checked += 1
            hit = any(t in used_tools for t in expected_tools)
            tool_hits += int(hit)
            tool_note = "OK" if hit else f"MISS (expected {expected_tools})"

        judge_resp = call_groq_with_retry(
            client,
            model=model,
            temperature=0.0,
            messages=[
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
        res = parse_judge((judge_resp.choices[0].message.content or "").strip())
        verdict = str(res.get("verdict", "FAIL")).upper()
        verdicts.append(verdict)
        elapsed = time.perf_counter() - t0

        print(f"[{i}/{len(items)}] {item['id']} ({item['lang']}, {item['category']}) — {verdict} ({elapsed:.1f}s)")
        print(f"    Tools: {used_tools} | tool_match={tool_note}")
        print(f"    Reason: {res.get('reason', '')}")
        if verdict != "PASS":
            print(f"    Preview: {answer[:220].replace(chr(10), ' ')}...")
        time.sleep(2.0)

    n_pass = verdicts.count("PASS")
    n_part = verdicts.count("PARTIAL")
    n_fail = verdicts.count("FAIL")
    score = (n_pass + 0.5 * n_part) / len(verdicts) * 100

    print("\n=== SUMMARY ===")
    print(f"Tool routing ({tool_checked} checked): {tool_hits}/{tool_checked} ({tool_hits/tool_checked:.1%})")
    print(f"Answers ({len(verdicts)} total): PASS={n_pass}, PARTIAL={n_part}, FAIL={n_fail} | Score={score:.1f}%")


if __name__ == "__main__":
    main()
