"""Simple GraphRAG CLI chatbot using Groq tool-calling over SQLite + ChromaDB."""

import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from tools import GRAPH_DB_PATH, TOOL_SCHEMAS, GraphTools

MAX_TOOL_STEPS = 5

SYSTEM_PROMPT = """You are a helpful literary Q&A assistant for a novel.
Use the provided tools to gather facts before answering:
- For summaries of chapters/arcs: use get_chapter_summary.
- For counting or listing entities: use list_entities.
- For a character/location/item profile, aliases, or relationships: use get_entity_profile.
- For chronological events: use get_timeline.
- For how two entities are connected: use find_connections.
- For exact details, quotes, or scenes not covered by the graph: use search_passages (with a concise English query).

Rules:
- Reply in the same language as the user's question (Vietnamese or English).
- Rely ONLY on tool outputs. Do NOT invent details from outside knowledge.
- Do NOT repeat `search_passages` more than twice if results still lack the answer — stop and state clearly that the novel excerpts do not contain that information.
- Cite chapter numbers clearly when stating facts or counts."""


def call_groq_with_retry(client: Groq, **kwargs):
    for attempt in range(5):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as err:
            msg = str(err)
            if "429" not in msg or attempt == 4:
                raise
            m = re.search(r"try again in ([0-9.]+)(ms|s)", msg)
            wait_s = 20.0
            if m:
                val = float(m.group(1))
                wait_s = (val / 1000.0 if m.group(2) == "ms" else val) + 2.0
            wait_s = max(5.0, min(wait_s, 65.0))
            print(f"  [429] waiting {wait_s:.1f}s...")
            time.sleep(wait_s)
    raise RuntimeError("Unreachable")


def trim_messages(messages: list[dict], max_chars: int = 18000) -> list[dict]:
    """Keep total conversation compact for Groq free-tier TPM (8,000 TPM)."""
    total = sum(len(str(m.get("content", ""))) for m in messages)
    if total <= max_chars:
        return messages
    trimmed = [dict(m) for m in messages]
    for m in trimmed:
        if m.get("role") == "tool" and total > max_chars:
            old = str(m.get("content", ""))
            if len(old) > 1200:
                m["content"] = old[:1200] + " ...[trimmed]"
                total -= len(old) - len(m["content"])
    return trimmed


def ask(question: str, client: Groq, model: str, tools: GraphTools, verbose: bool = True) -> tuple[str, list[str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_log: list[str] = []

    for _ in range(MAX_TOOL_STEPS):
        resp = call_groq_with_retry(
            client,
            model=model,
            temperature=0.2,
            messages=trim_messages(messages),
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            answer = (msg.content or "").strip()
            if verbose:
                print("\n" + answer)
            return answer, tool_log

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_log.append(tc.function.name)
            if verbose:
                print(f"  [tool] {tc.function.name}({args})")
            try:
                result = tools.call(tc.function.name, args)
            except Exception as err:
                result = {"error": str(err)}
            content = json.dumps(result, ensure_ascii=False)
            if len(content) > 6500:
                content = content[:6500] + ' ...[truncated]'
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": content,
            })

    # Final forced answer with a tool-free system prompt (prevents Groq 400 tool_use_failed).
    gathered = "\n\n".join(
        str(m.get("content", ""))[:1800] for m in messages if m.get("role") == "tool"
    )
    final_messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful literary Q&A assistant. "
                "Reply in the same language as the user's question (Vietnamese or English). "
                "Answer ONLY using the excerpts provided below. "
                "If the excerpts do not contain the requested information, state that clearly. "
                "Do NOT call any tools."
            ),
        },
        {
            "role": "user",
            "content": f"Excerpts:\n{gathered[:14000]}\n\nQuestion: {question}",
        },
    ]
    final = call_groq_with_retry(
        client,
        model=model,
        temperature=0.2,
        messages=final_messages,
    )
    msg_out = (final.choices[0].message.content or "").strip() or "Không tìm thấy đủ thông tin trong dữ liệu."
    if verbose:
        print("\n" + msg_out)
    return msg_out, tool_log


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    if not api_key or not model:
        raise SystemExit("Missing GROQ_API_KEY or GROQ_MODEL in .env")

    if not GRAPH_DB_PATH.exists():
        raise SystemExit(
            f"Chưa thấy {GRAPH_DB_PATH}.\n"
            f"Hãy tải graph.db từ Kaggle về đặt tại: {Path(GRAPH_DB_PATH).resolve()}"
        )

    client = Groq(api_key=api_key)
    tools = GraphTools()

    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]).strip(), client, model, tools)
        return

    print(f"GraphRAG ready (model: {model}). Type 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        ask(question, client, model, tools)


if __name__ == "__main__":
    main()
