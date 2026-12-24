"""Time local lookup on the bundled snapshot. The test only checks for hits."""

import json
import math
import sqlite3
import statistics
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter_ns

CATALOG = Path(__file__).resolve().parents[2] / "ai_stackfinder/resources/catalog"
PAIRS = {
    "база данных": "database",
    "мониторинг": "monitoring",
    "фреймворк": "framework",
    "авторизация": "authorization",
    "очередь": "queue",
    "тестирование": "testing",
    "поиск": "search",
    "хранилище": "storage",
    "аналитика": "analytics",
    "автоматизация": "automation",
    "контейнеры": "containers",
    "перевод": "translation",
}
SEARCH = """
    SELECT items.key FROM idx JOIN items ON idx.rowid = items.rowid
    WHERE idx MATCH ? AND active = 1 ORDER BY bm25(idx, 8, 2, 1) LIMIT 10
"""


def build(db, cards):
    db.executescript("""
        CREATE TABLE items(key TEXT UNIQUE, name TEXT, label TEXT, info TEXT,
                           kind TEXT, active INTEGER, folded TEXT);
        CREATE INDEX by_name ON items(folded);
        CREATE VIRTUAL TABLE idx USING fts5(name,label,info,content='items',tokenize='unicode61');
    """)
    db.executemany(
        "INSERT INTO items VALUES (?,?,?,?,?,?,?)",
        (
            (
                card["id"],
                card["name"],
                " ".join(card["tags"] + card["areas"]),
                card["summary"],
                card["kind"],
                not card.get("archived") and not card.get("listing_only"),
                card["name"].casefold(),
            )
            for card in cards
        ),
    )
    db.execute("INSERT INTO idx(idx) VALUES('rebuild')")
    db.commit()


def probe(db):
    def hits(text):
        phrase = '"' + text.replace('"', '""') + '"'
        return [row[0] for row in db.execute(SEARCH, (phrase,))]

    for language, words in (("ru", PAIRS.keys()), ("en", PAIRS.values())):
        print(language, {q: len(hits(q)) for q in words})
    # Explicit aliases on the same words are a positive control, not a held-out test.
    print("ru with supplied translations", sum(bool(hits(PAIRS[q])) for q in PAIRS))
    for q in ("C", "C++", "C#"):
        exact = db.execute("SELECT key FROM items WHERE active=1 AND folded=?", (q.casefold(),))
        print(q, "FTS top 3", hits(q)[:3], "exact", [row[0] for row in exact])
    times = []
    for _ in range(25):
        for word in PAIRS.values():
            start = perf_counter_ns()
            hits(word)
            times.append((perf_counter_ns() - start) / 1e6)
    print(
        "English queries",
        len(times),
        "median/p95 ms",
        statistics.median(times),
        sorted(times)[math.ceil(0.95 * len(times)) - 1],
    )


def main():
    cards = []
    for path in sorted(CATALOG.glob("*.jsonl")):
        with path.open(encoding="utf-8") as file:
            cards.extend(json.loads(line) for line in file)
    if not cards:
        raise ValueError(f"No records in {CATALOG}")
    print(
        "SQLite",
        sqlite3.sqlite_version,
        "cards",
        len(cards),
        "cost",
        Counter(card["cost"] for card in cards),
    )
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "index.sqlite"
        with closing(sqlite3.connect(path)) as db:
            build(db, cards)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            probe(db)


if __name__ == "__main__":
    main()
