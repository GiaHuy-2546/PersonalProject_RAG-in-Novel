"""Apply verified manual alias merges directly to data/graph_rag/graph.db.

Creates a backup at data/graph_rag/graph.db.bak before modifying anything.
"""

import shutil
import sqlite3
from pathlib import Path

DB_PATH = Path("data/graph_rag/graph.db")
BACKUP_PATH = Path("data/graph_rag/graph.db.bak")

# Confirmed duplicate / disguise merges: old_id -> canonical_id
MERGES = {
    # Edmond Dantès & his confirmed disguises/aliases
    "char_dantes": "char_edmond_dantes",
    "char_count_of_monte_cristo": "char_edmond_dantes",
    "char_monte_cristo": "char_edmond_dantes",
    "char_the_count_of_monte_cristo": "char_edmond_dantes",
    "char_the_mysterious_inhabitant_of_monte_crist": "char_edmond_dantes",
    "char_abbe_busoni": "char_edmond_dantes",
    "char_giacomo_busoni": "char_edmond_dantes",
    "char_lord_wilmore": "char_edmond_dantes",
    "char_sinbad_the_sailor": "char_edmond_dantes",
    "char_zaccone": "char_edmond_dantes",
    # Albert de Morcerf
    "char_albert": "char_albert_de_morcerf",
    "char_albert_morcerf": "char_albert_de_morcerf",
    # Franz d'Épinay
    "char_franz": "char_franz_d_epinay",
    "char_franz_depinay": "char_franz_d_epinay",
    "char_franz_de_quesnel": "char_franz_d_epinay",
    # Eugénie Danglars
    "char_mlle_eugenie_danglars": "char_eugenie_danglars",
}

RENAMES = {
    "char_bertuccio_s_brother": "Bertuccio",
}


def merge_pair(conn: sqlite3.Connection, old_id: str, target_id: str) -> bool:
    old_row = conn.execute("SELECT first_chapter, last_chapter, description FROM nodes WHERE id=?", (old_id,)).fetchone()
    tgt_row = conn.execute("SELECT first_chapter, last_chapter, description FROM nodes WHERE id=?", (target_id,)).fetchone()
    if not old_row or not tgt_row:
        return False

    # 1. Expand target chapter span & keep non-empty description
    first_ch = min(c for c in (old_row[0], tgt_row[0]) if c is not None)
    last_ch = max(c for c in (old_row[1], tgt_row[1]) if c is not None)
    desc = tgt_row[2] or old_row[2] or ""
    conn.execute(
        "UPDATE nodes SET first_chapter=?, last_chapter=?, description=? WHERE id=?",
        (first_ch, last_ch, desc, target_id),
    )

    # 2. Move aliases (ignore duplicates on (alias_norm, node_id))
    for alias_norm, alias_display, fch in conn.execute(
        "SELECT alias_norm, alias_display, first_chapter FROM node_aliases WHERE node_id=?", (old_id,)
    ).fetchall():
        conn.execute(
            "INSERT OR IGNORE INTO node_aliases (alias_norm, alias_display, node_id, first_chapter) VALUES (?, ?, ?, ?)",
            (alias_norm, alias_display, target_id, fch),
        )
    conn.execute("DELETE FROM node_aliases WHERE node_id=?", (old_id,))

    # 3. Merge chapter appearances (sum mention counts)
    for ch, cnt in conn.execute("SELECT chapter, mention_count FROM node_appearances WHERE node_id=?", (old_id,)).fetchall():
        existing = conn.execute(
            "SELECT mention_count FROM node_appearances WHERE node_id=? AND chapter=?", (target_id, ch)
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE node_appearances SET mention_count=? WHERE node_id=? AND chapter=?",
                (existing[0] + cnt, target_id, ch),
            )
        else:
            conn.execute(
                "INSERT INTO node_appearances (node_id, chapter, mention_count) VALUES (?, ?, ?)",
                (target_id, ch, cnt),
            )
    conn.execute("DELETE FROM node_appearances WHERE node_id=?", (old_id,))

    # 4. Repoint edges (keep surface_src/surface_tgt intact!)
    conn.execute("UPDATE edges SET source_id=? WHERE source_id=?", (target_id, old_id))
    conn.execute("UPDATE edges SET target_id=? WHERE target_id=?", (target_id, old_id))

    # 5. Remove old node
    conn.execute("DELETE FROM nodes WHERE id=?", (old_id,))
    return True


def main() -> None:
    if not BACKUP_PATH.exists():
        shutil.copy2(DB_PATH, BACKUP_PATH)
        print(f"Created backup: {BACKUP_PATH}")

    conn = sqlite3.connect(DB_PATH)
    applied = 0
    for old_id, target_id in MERGES.items():
        if merge_pair(conn, old_id, target_id):
            print(f"  Merged: {old_id} -> {target_id}")
            applied += 1

    for nid, new_name in RENAMES.items():
        cur = conn.execute("UPDATE nodes SET canonical_name=? WHERE id=?", (new_name, nid))
        if cur.rowcount:
            print(f"  Renamed: {nid} -> '{new_name}'")

    # Clean self-loops and exact duplicate edges introduced by merging
    self_del = conn.execute("DELETE FROM edges WHERE source_id = target_id").rowcount
    dup_del = conn.execute("""
        DELETE FROM edges
        WHERE id NOT IN (
            SELECT MIN(id) FROM edges GROUP BY source_id, target_id, relation, chapter
        )
    """).rowcount
    conn.commit()

    # Print verification summary
    print(f"\nDone: {applied} merged | removed {self_del} self-loops, {dup_del} duplicate edges.")
    print("Remaining nodes:", conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
    print("Remaining edges:", conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
    print("\n=== UPDATED EDMOND DANTÈS ALIASES ===")
    for r in conn.execute(
        "SELECT alias_display, first_chapter FROM node_aliases WHERE node_id='char_edmond_dantes' ORDER BY first_chapter, alias_display"
    ):
        print(f"  Ch {r[1]:3d}: {r[0]}")
    print("\n=== TOP 10 CHARACTERS ===")
    for r in conn.execute("""
        SELECT n.id, n.canonical_name, COUNT(DISTINCT a.chapter) AS chs, n.first_chapter, n.last_chapter
        FROM nodes n JOIN node_appearances a ON a.node_id=n.id
        WHERE n.type='character' GROUP BY n.id ORDER BY chs DESC LIMIT 10
    """):
        print(f"  {r[0]:30s} | {r[1]:24s} | ch {r[3]:3d}-{r[4]:3d} ({r[2]:3d} ch)")
    conn.close()


if __name__ == "__main__":
    main()
