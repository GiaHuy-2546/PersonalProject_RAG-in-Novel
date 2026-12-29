"""Simple GraphRAG CLI chatbot using Groq tool-calling over SQLite + ChromaDB."""

import json
import os
import sys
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
- Cite chapter numbers clearly when stating facts or counts."""


def ask(question: str, client: Groq, model: str, tools: GraphTools) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(MAX_TOOL_STEPS):
        resp = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            print("\n" + (msg.content or "").strip())
            return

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
            print(f"  [tool] {tc.function.name}({args})")
            try:
                result = tools.call(tc.function.name, args)
            except Exception as err:
                result = {"error": str(err)}
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    print("\nĐã vượt quá số bước gọi tool tối đa mà chưa chốt câu trả lời.")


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
