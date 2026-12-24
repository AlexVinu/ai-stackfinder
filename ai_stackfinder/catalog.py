"""Rebuildable local search index shared by the CLI and the stdio server."""

import json
import re
import sqlite3
from contextlib import closing
from itertools import chain
from pathlib import Path

from . import personal
from .retrieval import grouped, inferred_kinds, phrases_for
from .updates import effective

ROOT = Path(__file__).parent / "resources"


def public_cards(root=ROOT):
    identities = json.loads((root / "identities.json").read_text(encoding="utf-8"))
    overlay = root / "components.json"
    components = json.loads(overlay.read_text(encoding="utf-8")) if overlay.exists() else {}
    for path in sorted((root / "catalog").glob("*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line in file:
                card = json.loads(line)
                key = card["id"]
                variant = identities.get(key, key)
                if variant.startswith("private:"):
                    raise ValueError("Reserved namespace")
                profile = components.get(key)
                if profile and card["name"] == profile["name"]:
                    card.update(
                        kind=profile["kind"],
                        tags=list(dict.fromkeys(card["tags"] + profile["tags"])),
                        classification=profile,
                    )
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
        self.encoder = None
        self.fallback = None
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

    def terms(self, query, *, exact=True):
        """BM25 with dictionary expansion per term. Keep punctuation-sensitive exact hits."""
        check_query(query, 1)
        folded = query.strip().casefold()
        if exact and self.db.execute("SELECT 1 FROM names WHERE folded=?", (folded,)).fetchone():
            yield from self.matches(query)
            return
        phrases = phrases_for(folded, self.dictionary)
        expression = " OR ".join('"' + s.replace('"', '""') + '"' for s in phrases)
        sql = "SELECT id FROM idx WHERE idx MATCH ? ORDER BY bm25(idx,0,8,2,1), id"
        for (key,) in self.db.execute(sql, (expression,)):
            yield self.cards[key], "terms"

    def candidates(self, query, *, kind=None, area=None, terms=False):
        check_query(query, 1)
        for value in (kind, area):
            if value is not None:
                check_query(value, 1)
        if type(terms) is not bool:
            raise ValueError("terms must be boolean")
        phrase = list(self.matches(query))
        exact = bool(phrase and phrase[0][1] == "exact")
        kinds = {kind} if kind else inferred_kinds(query.casefold()) if not exact else set()
        # A true name always wins. A generic role alias in an optional profile may
        # describe a server builder, even when the caller wants a ready server.
        if exact and not any(c["name"].casefold() == query.strip().casefold() for c, _ in phrase):
            kinds = {kind} if kind else inferred_kinds(query.casefold())
            if kinds and not any(c["kind"] in kinds for c, _ in phrase):
                phrase = []
                exact = False
        mcp = not exact and re.search(r"\bmcp\b", query.casefold())

        def applies(card):
            if kinds and card["kind"] not in kinds or area and area not in card["areas"]:
                return False
            if mcp:
                text = " ".join([card["name"], card["summary"], *card["tags"]]).casefold()
                return bool(re.search(r"\bmcp\b", text))
            return True

        rows = phrase
        accepted = [(c, m) for c, m in rows if applies(c)]
        hybrid = self.encoder is not None and not terms
        if not exact and (
            terms
            or hybrid
            or self.fallback
            or (not accepted and '"' not in query and len(query.split()) > 1)
        ):
            rows = list(self.terms(query, exact=False))
            accepted = [(c, m) for c, m in rows if applies(c)]
        filtered = len(rows) - len(accepted)
        mode = "exact" if exact else "bm25"
        if hybrid and not exact:
            from .semantic import fuse

            try:
                dense = self.encoder.order(query)
            except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError):
                self.encoder = None
                self.fallback = "encoding_failed"
            else:
                from itertools import islice

                words = [c["id"] for c, _ in accepted]
                dense = list(islice((k for k in dense if applies(self.cards[k])), 100))
                ranked = fuse(words[:100], dense)
                tail = [k for k in words[100:] if k not in ranked]
                accepted = [(self.cards[k], "rrf") for k in ranked + tail]
                mode = "rrf"
        info = {"mode": mode}
        if self.fallback:
            info["fallback"] = self.fallback
        return accepted, filtered, info

    def search(self, query, limit=10, fuzzy=False, terms=False, *, kind=None, area=None):
        check_query(query, limit)
        if type(fuzzy) is not bool:
            raise ValueError("fuzzy must be boolean")
        rows, _, info = self.candidates(query, kind=kind, area=area, terms=terms)
        hits = []
        for card, match in grouped(rows):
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
        return {"results": hits, "suggestions": hints, "retrieval": info}


def open_catalog(personal_path=None, dictionary=None):
    return closing(
        Catalog(
            effective(personal_path, chain(public_cards(), personal.cards(personal_path))),
            dictionary,
        )
    )
