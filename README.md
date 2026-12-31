# Novel RAG & GraphRAG Chatbot (*The Count of Monte Cristo*)

Hệ thống hỏi đáp trên tiểu thuyết dài (**117 chương, ~459k từ**) hỗ trợ cả **tiếng Việt lẫn tiếng Anh**, dùng **Groq API** làm LLM và chạy song song 2 kiến trúc để so sánh:

1. **`basic_rag`** — Vector RAG thuần (ChromaDB + `BAAI/bge-m3`).
2. **`graph_rag`** — Agentic Hybrid GraphRAG kết hợp **SQLite Knowledge Graph (LightRAG-style)** + **Hybrid Search (Vector + BM25 RRF)** + **Groq tool-calling** (6 tools).

---

## Kiến trúc & cấu trúc thư mục

```text
├── raw/
│   └── pg1184.txt                        # Văn bản gốc (Project Gutenberg)
├── clean/The Count of Monte Cristo/
│   ├── metadata.json                     # Danh mục 117 chương
│   ├── chapters/ch_001.txt ... ch_117.txt
│   └── chunks.jsonl                      # 1.171 chunks (~444 từ/chunk, 100% có overlap)
├── notebook/
│   └── build_graph_kaggle.ipynb          # Pipeline 2-pass build graph.db trên Kaggle (vLLM + Qwen2.5-14B-AWQ)
├── src/
│   ├── clean_raw.py                      # Tiền xử lý văn bản gốc
│   ├── chunk.py                          # Chia chunk theo đoạn văn + fallback theo câu
│   ├── basic_rag/
│   │   ├── index.py                      # Embedding BAAI/bge-m3 -> data/basic_rag/chroma/
│   │   ├── ask.py                        # CLI hỏi đáp RAG thuần
│   │   └── eval.py                       # Benchmark 8 câu cho basic_rag
│   └── graph_rag/
│       ├── tools.py                      # 6 tools (SQLite + BFS + Hybrid Vector/BM25 RRF)
│       ├── ask.py                        # CLI chatbot dùng Groq tool-calling
│       └── eval.py                       # Benchmark 10 câu đa dạng cho graph_rag
├── eval/
│   ├── benchmark.json                    # Bộ câu hỏi cho basic_rag
│   └── graph_benchmark.json              # Bộ câu hỏi đa dạng cho graph_rag
└── data/                                 # (gitignore)
    ├── basic_rag/chroma/                 # Vector DB đã index (1.171 chunks)
    └── graph_rag/graph.db                # SQLite Knowledge Graph tải từ Kaggle
```

### Quy mô Knowledge Graph (`graph.db`)
- **117/117** chương phủ đủ `chapter_summaries`, `character`, `location`, `event` (0 lỗi toàn vẹn: `orphan_edges = 0`, `self_loops = 0`, `empty_ev = 0`).
- **2.154 nút**: `1.019` events · `650` locations · `237` characters · `248` items.
- **4.372 cạnh**: `PARTICIPATED_IN`, `HAPPENED_AT`, `INVOLVED_ITEM`, `NEXT_EVENT`, và các quan hệ mô tả tự do ngắn (kiểu **LightRAG / MS GraphRAG**).
- Hỗ trợ gom bí danh qua bảng `node_aliases` (vd `Edmond Dantès`, `Count of Monte Cristo`, `Abbé Busoni`, `Lord Wilmore`, `Sinbad the Sailor`, `Zaccone`, `Giacomo Busoni` → `char_edmond_dantes`, 97 chương, 385 sự kiện).

---

## Cài đặt & chạy

Yêu cầu: Python ≥ 3.11 và [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync
```

Tạo file `.env` ở thư mục gốc:
```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

### 1. Chuẩn bị dữ liệu (đã có sẵn kết quả trong `clean/`)
```bash
python3 src/clean_raw.py
python3 src/chunk.py
```

### 2. Chạy `basic_rag`
```bash
uv run python src/basic_rag/index.py      # Chỉ chạy 1 lần
uv run python src/basic_rag/ask.py        # Chat liên tục
uv run python src/basic_rag/eval.py       # Chạy benchmark
```

### 3. Build & chạy `graph_rag`
1. Mở [notebook/build_graph_kaggle.ipynb](notebook/build_graph_kaggle.ipynb) trên **Kaggle** (`GPU T4 x2`, `Internet: On`), chạy `MAX_CHAPTERS = None` để tạo `graph_out/graph.db`.
2. Đặt file vào `data/graph_rag/graph.db`.
3. Chạy chatbot:
```bash
uv run python src/graph_rag/ask.py        # Chat liên tục
uv run python src/graph_rag/ask.py "Liệt kê 5 địa điểm xuất hiện nhiều chương nhất"
uv run python src/graph_rag/eval.py       # Chạy benchmark 10 câu
```

### 6 Tools của GraphRAG
| Tool | Chức năng |
|---|---|
| `get_chapter_summary` | Tóm tắt 1 chương hoặc khoảng chương |
| `list_entities` | Đếm & liệt kê chính xác từ SQLite (`character`, `location`, `item`, `event`) |
| `get_entity_profile` | Tra hồ sơ, danh sách bí danh và quan hệ (kèm bằng chứng) |
| `get_timeline` | Liệt kê sự kiện theo trình tự chương |
| `find_connections` | Tìm đường nối ngắn nhất giữa 2 nhân vật (BFS thuần) |
| `search_passages` | Hybrid Search (**Vector `bge-m3` + BM25 RRF**, lazy-load model khi cần) |

---

## Kết quả Benchmark

Model LLM đánh giá: `openai/gpt-oss-120b` (Groq free tier, `8.000 TPM`).

- **`basic_rag`** (8 câu — `eval/benchmark.json`):
  - Retrieval: **Hit@3 = 85,7%** · **Hit@6 = 85,7%** · **MRR = 0,786**
  - Answers: **5 PASS · 2 PARTIAL · 1 FAIL** (**75,0%**)
- **`graph_rag`** (10 câu đa dạng — `eval/graph_benchmark.json`):
  - Tool routing: **9/9 (100%)**
  - Answers: **8 PASS · 1 PARTIAL · 1 FAIL** (**85,0%**)
  - *Ghi chú:* câu `g08` (số buồng giam `34`/`27`) đã được Hybrid Search tìm trúng `Ch 15. Number 34 and Number 27` ở hạng #1; model chỉ bị tráo ngược `27`/`34` khi fallback cắt gọn text làm mất câu thoại `"I am—I am No. 27"`.
