"""Private cards and append-only observations. Never touched by public imports."""

import json
import sqlite3
from contextlib import closing, contextmanager


@contextmanager
def database(path, *, write=False):
    if write:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            path.touch(mode=0o600, exist_ok=False)
    uri = path.resolve().as_uri() + ("?mode=rw" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if write:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS revisions(
                    seq INTEGER PRIMARY KEY, source TEXT NOT NULL, payload TEXT NOT NULL,
                    delta TEXT NOT NULL, recorded TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS revisions_source ON revisions(source,seq);
                CREATE TABLE IF NOT EXISTS edits(variant TEXT PRIMARY KEY,patch TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS drafts(
                    seq INTEGER PRIMARY KEY, payload TEXT NOT NULL,
                    state TEXT DEFAULT 'pending',reason TEXT
                );
                CREATE TABLE IF NOT EXISTS cards(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS observations(
                    variant TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL,
                    recorded TEXT DEFAULT CURRENT_TIMESTAMP
                );
            """)
        with db:
            yield db


def add(path, cards):
    if not cards or any(not c["id"].startswith("private:") for c in cards):
        raise ValueError("Provide private:<key> cards only")
    with database(path, write=True) as db:
        before = db.total_changes
        for card in cards:
            payload = json.dumps(card, sort_keys=True, ensure_ascii=False)
            db.execute("INSERT OR IGNORE INTO cards VALUES (?,?)", (card["id"], payload))
            old = db.execute("SELECT payload FROM cards WHERE id=?", (card["id"],)).fetchone()
            if old and old[0] != payload:
                raise ValueError(f"Existing private card differs: {card['id']}")
        return {"added": db.total_changes - before}


def observe(path, variant, kind, body):
    if kind not in ("note", "test", "decision") or not body.strip():
        raise ValueError("Expected a non-empty observation")
    with database(path, write=True) as db:
        db.execute(
            "INSERT INTO observations(variant,kind,body) VALUES (?,?,?)", (variant, kind, body)
        )
    return {"recorded": variant}


def cards(path):
    if path and path.exists():
        with database(path) as db:
            for (payload,) in db.execute("SELECT payload FROM cards ORDER BY id"):
                yield json.loads(payload)


def export(path):
    with database(path) as db:
        for (payload,) in db.execute("SELECT payload FROM cards ORDER BY id"):
            yield {"card": json.loads(payload)}
        for row in db.execute("SELECT variant,kind,body,recorded FROM observations ORDER BY rowid"):
            yield {"observation": dict(zip(("id", "kind", "body", "recorded"), row, strict=True))}
