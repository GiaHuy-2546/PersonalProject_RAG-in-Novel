"""Simple SQLite + ChromaDB tools for the novel GraphRAG chatbot."""

import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter, deque
from pathlib import Path

GRAPH_DB_PATH = Path("data/graph_rag/graph.db")
CHROMA_DIR = Path("data/basic_rag/chroma")
CLEAN_DIR = Path("clean")
COLLECTION_NAME = "novels"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii").lower()
    return TOKEN_RE.findall(norm)


class SimpleBM25:
    """Tiny zero-dependency BM25 index over chunks.jsonl (includes chapter titles)."""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tfs: list[Counter] = []
        self.lens: list[int] = []
        df: Counter = Counter()

        for d in docs:
            m = d["metadata"]
            searchable = f"{m['volume']} Chapter {m['chapter']} {m['chapter_title']} {d['text']}"
            tokens = _tokenize(searchable)
            tf = Counter(tokens)
            self.tfs.append(tf)
            self.lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n = len(docs)
        self.avgdl = (sum(self.lens) / n) if n else 1.0
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    def search(self, query: str, top_k: int = 12, start_ch: int | None = None, end_ch: int | None = None) -> list[dict]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        scored: list[tuple[float, dict]] = []
        for doc, tf, dl in zip(self.docs, self.tfs, self.lens):
            ch = doc["metadata"]["chapter"]
            if start_ch is not None and ch < start_ch:
                continue
            if end_ch is not None and ch > end_ch:
                continue
            score = 0.0
            for term in q_tokens:
                f = tf.get(term, 0)
                if f:
                    denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                    score += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / denom
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_k]]


def normalize_alias(name: str) -> str:
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _resolve_node(conn: sqlite3.Connection, name: str, start_ch: int | None = None, end_ch: int | None = None) -> list[dict]:
    """Resolve an entity name or alias to matching canonical node(s)."""
    norm = normalize_alias(name)
    if not norm:
        return []

    rows = conn.execute(
        """
        SELECT DISTINCT n.id, n.type, n.canonical_name, n.description, n.first_chapter, n.last_chapter
        FROM node_aliases a
        JOIN nodes n ON n.id = a.node_id
        WHERE a.alias_norm = ?
        """,
        (norm,),
    ).fetchall()

    # Fallback: partial match on canonical name or alias
    if not rows:
        rows = conn.execute(
            """
            SELECT DISTINCT n.id, n.type, n.canonical_name, n.description, n.first_chapter, n.last_chapter
            FROM node_aliases a
            JOIN nodes n ON n.id = a.node_id
            WHERE a.alias_norm LIKE ?
            LIMIT 5
            """,
            (f"%{norm}%",),
        ).fetchall()

    results = [dict(r) for r in rows]
    if start_ch is not None or end_ch is not None:
        lo = start_ch if start_ch is not None else 0
        hi = end_ch if end_ch is not None else 9999
        filtered = [r for r in results if (r["last_chapter"] or 0) >= lo and (r["first_chapter"] or 0) <= hi]
        if filtered:
            results = filtered
    return results


def _chapter_filter(col_name: str, start_ch: int | None, end_ch: int | None) -> tuple[str, list]:
    clauses, params = [], []
    if start_ch is not None:
        clauses.append(f"{col_name} >= ?")
        params.append(int(start_ch))
    if end_ch is not None:
        clauses.append(f"{col_name} <= ?")
        params.append(int(end_ch))
    return (" AND ".join(clauses), params)


class GraphTools:
    """Wraps graph SQLite queries + lazy ChromaDB passage search."""

    def __init__(self, graph_db: Path = GRAPH_DB_PATH, chroma_dir: Path = CHROMA_DIR, clean_dir: Path = CLEAN_DIR):
        self.graph_db = graph_db
        self.chroma_dir = chroma_dir
        self.clean_dir = clean_dir
        self._embedder = None
        self._chroma_col = None
        self._bm25: SimpleBM25 | None = None

    def _ensure_bm25(self) -> SimpleBM25:
        if self._bm25 is None:
            docs: list[dict] = []
            for path in sorted(self.clean_dir.glob("*/chunks.jsonl")):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        docs.append(json.loads(line))
            self._bm25 = SimpleBM25(docs)
        return self._bm25

    def _open_db(self) -> sqlite3.Connection:
        if not self.graph_db.exists():
            raise FileNotFoundError(
                f"Chưa có {self.graph_db}. Hãy đặt graph.db tải từ Kaggle vào thư mục data/graph_rag/."
            )
        conn = sqlite3.connect(self.graph_db)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_vector(self):
        if self._chroma_col is None:
            import chromadb
            import torch
            from sentence_transformers import SentenceTransformer

            self._chroma_col = chromadb.PersistentClient(path=str(self.chroma_dir)).get_collection(COLLECTION_NAME)
            embed_model = (self._chroma_col.metadata or {}).get("embed_model", "BAAI/bge-m3")
            device = "cpu"
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                if f"sm_{major}{minor}" in torch.cuda.get_arch_list():
                    device = "cuda"
            self._embedder = SentenceTransformer(embed_model, device=device)

    def search_passages(self, query: str, start_ch: int | None = None, end_ch: int | None = None, top_k: int = 4) -> dict:
        """Hybrid search (Vector + BM25 fused with Reciprocal Rank Fusion)."""
        self._ensure_vector()
        bm25 = self._ensure_bm25()

        where = None
        conds = []
        if start_ch is not None:
            conds.append({"chapter": {"$gte": int(start_ch)}})
        if end_ch is not None:
            conds.append({"chapter": {"$lte": int(end_ch)}})
        if len(conds) == 1:
            where = conds[0]
        elif len(conds) > 1:
            where = {"$and": conds}

        fetch_k = max(12, int(top_k) * 3)
        emb = self._embedder.encode([query], normalize_embeddings=True).tolist()
        res = self._chroma_col.query(query_embeddings=emb, n_results=fetch_k, where=where)

        # Build Reciprocal Rank Fusion (RRF) map keyed by chunk id
        rrf_scores: dict[str, float] = {}
        payload: dict[str, dict] = {}
        k_rrf = 60.0

        for rank, (cid, doc, m, d) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), 1
        ):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + rank)
            payload[cid] = {
                "volume": m["volume"],
                "chapter": m["chapter"],
                "chapter_title": m["chapter_title"],
                "vec_dist": round(d, 3),
                "text": doc,
            }

        bm25_hits = bm25.search(
            query,
            top_k=fetch_k,
            start_ch=int(start_ch) if start_ch is not None else None,
            end_ch=int(end_ch) if end_ch is not None else None,
        )
        for rank, doc in enumerate(bm25_hits, 1):
            cid = doc["id"]
            m = doc["metadata"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + rank)
            if cid not in payload:
                payload[cid] = {
                    "volume": m["volume"],
                    "chapter": m["chapter"],
                    "chapter_title": m["chapter_title"],
                    "vec_dist": None,
                    "text": doc["text"],
                }

        top_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[: int(top_k)]
        items = [{**payload[cid], "rrf": round(rrf_scores[cid], 4)} for cid in top_ids]
        return {"query": query, "mode": "hybrid_vector_bm25", "results": items}

    def get_chapter_summary(self, start_ch: int, end_ch: int | None = None) -> dict:
        end = end_ch if end_ch is not None else start_ch
        with self._open_db() as conn:
            rows = conn.execute(
                """
                SELECT chapter, volume, title, summary, time_anchor
                FROM chapter_summaries
                WHERE chapter BETWEEN ? AND ?
                ORDER BY chapter
                """,
                (int(start_ch), int(end)),
            ).fetchall()
        return {"range": [int(start_ch), int(end)], "count": len(rows), "summaries": [dict(r) for r in rows]}

    def list_entities(
        self,
        entity_type: str,
        start_ch: int | None = None,
        end_ch: int | None = None,
        keyword: str | None = None,
        limit: int = 25,
    ) -> dict:
        etype = entity_type.lower().strip()
        conds, params = ["n.type = ?"], [etype]
        ch_sql, ch_params = _chapter_filter("a.chapter", start_ch, end_ch)
        if ch_sql:
            conds.append(ch_sql)
            params.extend(ch_params)
        if keyword:
            kw = f"%{normalize_alias(keyword)}%"
            conds.append("EXISTS (SELECT 1 FROM node_aliases al WHERE al.node_id = n.id AND al.alias_norm LIKE ?)")
            params.append(kw)
        where_sql = " AND ".join(conds)

        with self._open_db() as conn:
            total = conn.execute(
                f"SELECT COUNT(DISTINCT n.id) FROM nodes n JOIN node_appearances a ON a.node_id = n.id WHERE {where_sql}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT n.id, n.canonical_name, n.description,
                       COUNT(DISTINCT a.chapter) AS chapter_count,
                       SUM(a.mention_count) AS mentions,
                       MIN(a.chapter) AS first_ch,
                       MAX(a.chapter) AS last_ch
                FROM nodes n
                JOIN node_appearances a ON a.node_id = n.id
                WHERE {where_sql}
                GROUP BY n.id
                ORDER BY chapter_count DESC, mentions DESC, n.canonical_name
                LIMIT ?
                """,
                params + [int(limit)],
            ).fetchall()
        return {"type": etype, "total_matching": total, "shown": len(rows), "entities": [dict(r) for r in rows]}

    def get_entity_profile(self, name: str, start_ch: int | None = None, end_ch: int | None = None, limit: int = 15) -> dict:
        with self._open_db() as conn:
            matches = _resolve_node(conn, name, start_ch, end_ch)
            if not matches:
                return {"found": False, "query": name}

            node = matches[0]
            nid = node["id"]
            aliases = [
                {"name": r["alias_display"], "first_ch": r["first_chapter"]}
                for r in conn.execute("SELECT alias_display, first_chapter FROM node_aliases WHERE node_id = ? ORDER BY first_chapter", (nid,)).fetchall()
            ]
            ch_sql, ch_params = _chapter_filter("chapter", start_ch, end_ch)
            ch_extra = f" AND {ch_sql}" if ch_sql else ""
            chapters = [
                r["chapter"]
                for r in conn.execute(f"SELECT chapter FROM node_appearances WHERE node_id = ?{ch_extra} ORDER BY chapter", [nid] + ch_params).fetchall()
            ]
            e_sql, e_params = _chapter_filter("e.chapter", start_ch, end_ch)
            e_extra = f" AND {e_sql}" if e_sql else ""
            rels = conn.execute(
                f"""
                SELECT e.chapter, s.canonical_name AS src, e.relation, t.canonical_name AS tgt, e.evidence
                FROM edges e
                JOIN nodes s ON s.id = e.source_id
                JOIN nodes t ON t.id = e.target_id
                WHERE (e.source_id = ? OR e.target_id = ?)
                  AND e.relation NOT IN ('NEXT_EVENT', 'PARTICIPATED_IN', 'HAPPENED_AT', 'INVOLVED_ITEM'){e_extra}
                ORDER BY e.chapter
                LIMIT ?
                """,
                [nid, nid] + e_params + [int(limit)],
            ).fetchall()
            compact_rels = [
                {
                    "ch": r["chapter"],
                    "src": r["src"],
                    "rel": r["relation"],
                    "tgt": r["tgt"],
                    "ev": (r["evidence"] or "")[:120],
                }
                for r in rels
            ]
            return {
                "found": True,
                "id": node["id"],
                "type": node["type"],
                "canonical_name": node["canonical_name"],
                "description": node["description"],
                "other_matches": [m["id"] for m in matches[1:]],
                "alias_count": len(aliases),
                "aliases": aliases,
                "chapter_count": len(chapters),
                "chapter_span": [chapters[0], chapters[-1]] if chapters else [],
                "sample_chapters": chapters[:15],
                "relations": compact_rels,
            }

    def get_timeline(
        self,
        entity: str | None = None,
        location: str | None = None,
        start_ch: int | None = None,
        end_ch: int | None = None,
        limit: int = 20,
    ) -> dict:
        with self._open_db() as conn:
            conds = ["n.type = 'event'"]
            params: list = []

            ch_sql, ch_params = _chapter_filter("n.first_chapter", start_ch, end_ch)
            if ch_sql:
                conds.append(ch_sql)
                params.extend(ch_params)

            if entity:
                matches = _resolve_node(conn, entity, start_ch, end_ch)
                if not matches:
                    return {"count": 0, "events": [], "note": f"Không tìm thấy thực thể: {entity}"}
                nid = matches[0]["id"]
                conds.append("EXISTS (SELECT 1 FROM edges e WHERE e.target_id = n.id AND e.source_id = ? AND e.relation = 'PARTICIPATED_IN')")
                params.append(nid)

            if location:
                matches = _resolve_node(conn, location, start_ch, end_ch)
                if not matches:
                    return {"count": 0, "events": [], "note": f"Không tìm thấy địa điểm: {location}"}
                lid = matches[0]["id"]
                conds.append("EXISTS (SELECT 1 FROM edges e WHERE e.source_id = n.id AND e.target_id = ? AND e.relation = 'HAPPENED_AT')")
                params.append(lid)

            where_sql = " AND ".join(conds)
            total = conn.execute(f"SELECT COUNT(*) FROM nodes n WHERE {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT n.id, n.first_chapter AS chapter, n.canonical_name AS title, n.description AS summary, n.props_json
                FROM nodes n
                WHERE {where_sql}
                ORDER BY n.first_chapter, n.id
                LIMIT ?
                """,
                params + [int(limit)],
            ).fetchall()

            events = []
            for r in rows:
                props = json.loads(r["props_json"] or "{}")
                events.append({
                    "id": r["id"],
                    "chapter": r["chapter"],
                    "title": r["title"],
                    "summary": r["summary"],
                    "time_anchor": props.get("time_anchor", ""),
                })
            return {"total_matching": total, "shown": len(events), "events": events}

    def find_connections(self, entity_a: str, entity_b: str, max_hops: int = 3) -> dict:
        """Shortest undirected path (BFS) between two entities over SQLite edges."""
        with self._open_db() as conn:
            ma = _resolve_node(conn, entity_a)
            mb = _resolve_node(conn, entity_b)
            if not ma or not mb:
                return {"found": False, "note": "Không tìm thấy 1 hoặc cả 2 thực thể."}

            src_id, tgt_id = ma[0]["id"], mb[0]["id"]
            if src_id == tgt_id:
                return {"found": True, "hops": 0, "path": [ma[0]["canonical_name"]]}

            adj: dict[str, list[tuple[str, str, int]]] = {}
            for r in conn.execute("SELECT source_id, target_id, relation, chapter FROM edges WHERE relation != 'NEXT_EVENT'"):
                adj.setdefault(r["source_id"], []).append((r["target_id"], r["relation"], r["chapter"]))
                adj.setdefault(r["target_id"], []).append((r["source_id"], r["relation"], r["chapter"]))

            queue = deque([(src_id, [])])
            visited = {src_id}
            while queue:
                cur, path = queue.popleft()
                if len(path) >= max_hops:
                    continue
                for nxt, rel, ch in adj.get(cur, []):
                    if nxt in visited:
                        continue
                    step = {"from": cur, "relation": rel, "to": nxt, "chapter": ch}
                    new_path = path + [step]
                    if nxt == tgt_id:
                        names = {
                            r["id"]: r["canonical_name"]
                            for r in conn.execute("SELECT id, canonical_name FROM nodes")
                        }
                        pretty = [
                            {**s, "from_name": names.get(s["from"], s["from"]), "to_name": names.get(s["to"], s["to"])}
                            for s in new_path
                        ]
                        return {"found": True, "hops": len(pretty), "path": pretty}
                    visited.add(nxt)
                    queue.append((nxt, new_path))

            return {"found": False, "note": f"Không thấy đường nối trong {max_hops} bước."}

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "call":
            return {"error": f"Unknown tool: {name}"}
        return fn(**args)


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_passages",
            "description": "Search raw novel excerpts by semantic similarity (best for exact details, quotes, dialogues). Prefer English queries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Short English search query"},
                    "start_ch": {"type": "integer"},
                    "end_ch": {"type": "integer"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_chapter_summary",
            "description": "Get chapter summaries for a chapter or range of chapters (best for summarizing arcs/volumes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_ch": {"type": "integer"},
                    "end_ch": {"type": "integer"},
                },
                "required": ["start_ch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_entities",
            "description": "Count and list entities from the knowledge graph (character, location, item, event), optionally filtered by chapter range or keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_type": {"type": "string", "enum": ["character", "location", "item", "event"]},
                    "start_ch": {"type": "integer"},
                    "end_ch": {"type": "integer"},
                    "keyword": {"type": "string"},
                    "limit": {"type": "integer", "default": 25},
                },
                "required": ["entity_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity_profile",
            "description": "Look up a character/location/item by name or alias, returning canonical name, aliases, chapters appeared, and relations with evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "start_ch": {"type": "integer"},
                    "end_ch": {"type": "integer"},
                    "limit": {"type": "integer", "default": 15},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_timeline",
            "description": "List events in chronological chapter order, optionally filtered by entity, location, or chapter range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "location": {"type": "string"},
                    "start_ch": {"type": "integer"},
                    "end_ch": {"type": "integer"},
                    "limit": {"type": "integer", "default": 20},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_connections",
            "description": "Find shortest connection path between two entities in the knowledge graph.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_a": {"type": "string"},
                    "entity_b": {"type": "string"},
                    "max_hops": {"type": "integer", "default": 3},
                },
                "required": ["entity_a", "entity_b"],
            },
        },
    },
]
