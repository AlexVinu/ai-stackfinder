"""Rebuildable local search index shared by the CLI and the stdio server."""

import json
import re
import sqlite3
from contextlib import closing
from itertools import chain
from pathlib import Path

from . import personal
from .updates import effective

ROOT = Path(__file__).parent / "resources"


def public_cards(root=ROOT):
    identities = json.loads((root / "identities.json").read_text(encoding="utf-8"))
    for path in sorted((root / "catalog").glob("*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line in file:
                card = json.loads(line)
                key = card["id"]
                variant = identities.get(key, key)
                if variant.startswith("private:"):
                    raise ValueError("Reserved namespace")
                yield dict(card, id=variant, source_key=key)


def synonyms(path):
    mapping = {}
    groups = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or len(groups) > 10000:
        raise ValueError("Expected synonym groups")
    for term, translations in groups.items():
        if not isinstance(translations, list) or len(translations) > 30:
            raise ValueError("Expected a list of synonyms")
        words = [term, *translations]
        if any(
            not isinstance(s, str) or not s.strip() or "\x00" in s or len(s) > 160 for s in words
        ):
            raise ValueError("Invalid synonym")
        for word in words:
            mapping[word.casefold()] = words
    return mapping


def check_query(query, limit):
    if not isinstance(query, str) or not query.strip() or len(query) > 160 or "\x00" in query:
        raise ValueError("Provide 1 to 160 characters")
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("limit must be 1..50")


class Catalog:
    def __init__(self, records, dictionary=None):
        self.dictionary = synonyms(dictionary or ROOT / "synonyms.json")
        self.cards = {}
        self.db = sqlite3.connect(":memory:")
        try:
            self._build(records)
        except Exception:
            self.close()
            raise

    def close(self):
        self.db.close()

    def _build(self, records):
        self.db.executescript("""
            CREATE TABLE names(folded TEXT, id TEXT, priority INTEGER);
            CREATE INDEX exact ON names(folded);
            CREATE VIRTUAL TABLE idx USING fts5(id UNINDEXED, name, labels, summary);
        """)
        for row in records:
            key = row["id"]
            if key in self.cards:
                raise ValueError(f"Duplicate variant {key}")
            self.cards[key] = row
            if row.get("archived") or row.get("listing_only"):
                continue
            aliases = list(row.get("aliases", []))
            if row["kind"] in ("language", "format"):
                aliases.extend(
                    t for t in row["tags"] if t not in {"programming", "markup", "prose", "data"}
                )
            self.db.executemany(
                "INSERT INTO names VALUES (?,?,?)",
                (
                    (name.casefold(), key, int(i > 0))
                    for i, name in enumerate([row["name"], *aliases])
                ),
            )
            self.db.execute(
                "INSERT INTO idx VALUES (?,?,?,?)",
                (
                    key,
                    row["name"],
                    " ".join([*row["tags"], *row["areas"], row["kind"], *aliases]),
                    row["summary"],
                ),
            )
        self.db.commit()

    def matches(self, query):
        """Keep exact queries precise even when tokenization would erase punctuation."""
        check_query(query, 1)
        folded = query.strip().casefold()
        exact = self.db.execute(
            "SELECT id FROM names WHERE folded=? GROUP BY id ORDER BY min(priority),id", (folded,)
        ).fetchall()
        if exact:
            for (key,) in exact:
                yield self.cards[key], "exact"
            return
        phrases = self.dictionary.get(folded, [folded])
        expression = " OR ".join('"' + s.replace('"', '""') + '"' for s in phrases)
        sql = "SELECT id FROM idx WHERE idx MATCH ? ORDER BY bm25(idx,0,8,2,1), id"
        for (key,) in self.db.execute(sql, (expression,)):
            yield self.cards[key], "bm25"

    def terms(self, query):
        """BM25 with dictionary expansion per term. Keep punctuation-sensitive exact hits."""
        check_query(query, 1)
        folded = query.strip().casefold()
        if self.db.execute("SELECT 1 FROM names WHERE folded=?", (folded,)).fetchone():
            yield from self.matches(query)
            return
        words = re.findall(r"\w+", folded)[:24]
        phrases = dict.fromkeys(
            [
                *self.dictionary.get(folded, [folded]),
                *(phrase for word in words for phrase in self.dictionary.get(word, [word])),
            ]
        )
        expression = " OR ".join('"' + s.replace('"', '""') + '"' for s in list(phrases)[:64])
        sql = "SELECT id FROM idx WHERE idx MATCH ? ORDER BY bm25(idx,0,8,2,1), id LIMIT 100"
        for (key,) in self.db.execute(sql, (expression,)):
            yield self.cards[key], "terms"

    def search(self, query, limit=10, fuzzy=False, terms=False):
        check_query(query, limit)
        if type(fuzzy) is not bool:
            raise ValueError("fuzzy must be boolean")
        hits = []
        for card, match in self.terms(query) if terms else self.matches(query):
            hits.append(dict(card, match=match))
            if len(hits) == limit:
                break
        hints = []
        if fuzzy and not hits:
            from rapidfuzz import fuzz, process

            choices = sorted(
                {name for (name,) in self.db.execute("SELECT DISTINCT folded FROM names")}
            )
            hints = [
                name
                for name, _, _ in process.extract(
                    query.strip().casefold(), choices, scorer=fuzz.ratio, score_cutoff=75, limit=3
                )
            ]
        return {"results": hits, "suggestions": hints}


def open_catalog(personal_path=None, dictionary=None):
    return closing(
        Catalog(
            effective(personal_path, chain(public_cards(), personal.cards(personal_path))),
            dictionary,
        )
    )
