"""Version 1 of the personal database. Never replace an existing destination."""

import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from functools import cache
from pathlib import Path

from .formats import read_json

VERSION = 1
APP_ID = 0x41534631
EDITABLE = frozenset({"name", "summary", "tags", "aliases"})
DDL = (
    "CREATE TABLE IF NOT EXISTS cards(id TEXT PRIMARY KEY,payload TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS observations(
        variant TEXT NOT NULL,kind TEXT NOT NULL,body TEXT NOT NULL,
        recorded TEXT DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS revisions(
        seq INTEGER PRIMARY KEY,source TEXT NOT NULL,payload TEXT NOT NULL,
        delta TEXT NOT NULL,recorded TEXT DEFAULT CURRENT_TIMESTAMP)""",
    "CREATE INDEX IF NOT EXISTS revisions_source ON revisions(source,seq)",
    "CREATE TABLE IF NOT EXISTS edits(variant TEXT PRIMARY KEY,patch TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS drafts(
        seq INTEGER PRIMARY KEY,payload TEXT NOT NULL,state TEXT DEFAULT 'pending',reason TEXT)""",
)


@cache
def layouts():
    """Derive column types, keys, defaults and nullability from the release schema."""
    with closing(sqlite3.connect(":memory:")) as db:
        for statement in DDL:
            db.execute(statement)
        return {
            name: db.execute(f"PRAGMA table_xinfo({name})").fetchall()
            for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }


def inspect(db, allow_empty=False):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    app = db.execute("PRAGMA application_id").fetchone()[0]
    if version not in (0, VERSION) or app != (APP_ID if version else 0):
        raise ValueError("Unsupported database version or application")
    objects = db.execute("SELECT type,name FROM sqlite_master WHERE type!='index'").fetchall()
    tables = {name for kind, name in objects if kind == "table"}
    expected = [set(layouts())]
    if not version:
        expected.append({"cards", "observations"})
        if allow_empty:
            expected.append(set())
    if tables not in expected or len(tables) != len(objects):
        raise ValueError("Unexpected personal database schema")
    for table in tables:
        if db.execute(f"PRAGMA table_xinfo({table})").fetchall() != layouts()[table]:
            raise ValueError("Unexpected column layout")
    return version


def upgrade(db):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not inspect(db, allow_empty=True):
            for statement in DDL:
                db.execute(statement)
            db.execute(f"PRAGMA application_id={APP_ID}")
            db.execute(f"PRAGMA user_version={VERSION}")
        inspect(db)


@contextmanager
def database(path, *, write=False):
    if write:
        if path.is_symlink():
            raise ValueError("Refusing to modify a symbolic link")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            path.touch(mode=0o600, exist_ok=False)
    uri = path.resolve().as_uri() + ("?mode=rw" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        if write:
            upgrade(db)
        else:
            db.execute("PRAGMA query_only=ON")
            inspect(db)
        with db:
            yield db


def stored_object(raw):
    value = read_json(raw) if isinstance(raw, str) else None
    if not isinstance(value, dict):
        raise ValueError("Invalid stored object")  # noqa: TRY004 - malformed serialized data
    return value


def stored_patch(raw):
    patch = stored_object(raw)
    if not patch or patch.keys() - EDITABLE:
        raise ValueError("Invalid local override")
    return patch


def check(db):
    version = inspect(db)
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("Integrity check failed")
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for key, payload in db.execute("SELECT id,payload FROM cards"):
        card = stored_object(payload)
        if not isinstance(key, str) or not key.startswith("private:") or card.get("id") != key:
            raise ValueError("Invalid private card identity")
        if not {"name", "summary", "kind", "areas", "tags", "mode", "cost"} <= card.keys():
            raise ValueError("Incomplete stored card")
    if "revisions" in tables:
        for payload, delta in db.execute("SELECT payload,delta FROM revisions"):
            stored_object(payload)
            stored_object(delta)
        for (payload,) in db.execute("SELECT payload FROM drafts"):
            stored_object(payload)
        for (patch,) in db.execute("SELECT patch FROM edits"):
            stored_patch(patch)
    return {
        "schema": version,
        "counts": {
            t: db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in sorted(tables)
        },
    }


def copy_database(source, destination, *, restore=False):
    """SQLite online backup, verification and atomic create-only publication."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a new output file")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with database(source) as src, tempfile.TemporaryDirectory(dir=destination.parent) as work:
        path = Path(work) / "snapshot.sqlite"
        path.touch(mode=0o600)
        with closing(sqlite3.connect(path)) as target:
            target.execute("PRAGMA trusted_schema=OFF")
            src.backup(target)
            inspect(target)
            if restore:
                upgrade(target)
            result = check(target)
        os.link(path, destination)
    return result
