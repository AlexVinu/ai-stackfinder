"""Optional local E5 retrieval. Only public cards are cached by the CLI."""

import hashlib
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .catalog import check_query

SCHEMA = "e5-v1:name-summary-tags-areas"


def passage(card):
    return "passage: " + " ".join([card["name"], card["summary"], *card["tags"], *card["areas"]])


def load_model(folder, device="cpu"):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    folder = Path(folder).resolve(strict=True)
    if not (folder / "model.safetensors").is_file():
        raise ValueError("Provide a local multilingual-e5-small SafeTensors directory")
    from sentence_transformers import SentenceTransformer

    fingerprint = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.suffix not in (".safetensors", ".model", ".json") or not path.is_file():
            continue
        fingerprint.update(str(path.relative_to(folder)).encode())
        with path.open("rb") as stream:
            fingerprint.update(hashlib.file_digest(stream, "sha256").digest())
    model = SentenceTransformer(
        str(folder),
        device=device,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    return model, fingerprint.hexdigest()


def prepare_cache(db):
    """Keep vector data out of personal and unrelated SQLite databases."""
    db.execute("PRAGMA trusted_schema=OFF")
    with db:
        db.execute("BEGIN IMMEDIATE")
        objects = db.execute("SELECT type,name FROM sqlite_master WHERE type!='index'").fetchall()
        if (
            db.execute("PRAGMA application_id").fetchone()[0]
            or db.execute("PRAGMA user_version").fetchone()[0]
            or objects not in ([], [("table", "embeddings")])
        ):
            raise ValueError("Use a separate SQLite file for the E5 cache")
        if objects:
            columns = [(r[1], r[2], r[5]) for r in db.execute("PRAGMA table_xinfo(embeddings)")]
            if columns != [
                ("namespace", "TEXT", 1),
                ("id", "TEXT", 2),
                ("digest", "TEXT", 0),
                ("vector", "BLOB", 0),
            ]:
                raise ValueError("Unexpected E5 cache layout")
        else:
            db.execute("""CREATE TABLE embeddings(
                namespace TEXT, id TEXT, digest TEXT, vector BLOB, PRIMARY KEY(namespace,id))""")


def index(cards, cache, model, revision):
    import numpy as np

    keys = sorted(
        k for k, c in cards.items() if not c.get("archived") and not c.get("listing_only")
    )
    if not keys:
        raise ValueError("No searchable cards")
    namespace = revision + ":" + SCHEMA
    vectors = {}
    pending = []
    if Path(cache).is_symlink():
        raise ValueError("Refusing to modify a symbolic link")
    with closing(sqlite3.connect(cache)) as db:
        prepare_cache(db)
        for key in keys:
            text = passage(cards[key])
            digest = hashlib.sha256(text.encode()).hexdigest()
            row = db.execute(
                "SELECT vector FROM embeddings WHERE namespace=? AND id=? AND digest=?",
                (namespace, key, digest),
            ).fetchone()
            if row:
                vectors[key] = np.frombuffer(row[0], dtype="<f4")
            else:
                pending.append((key, digest, text))
        for start in range(0, len(pending), 256):
            batch = pending[start : start + 256]
            encoded = model.encode(
                [item[2] for item in batch],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            with db:
                for (key, digest, _), vector in zip(batch, encoded, strict=True):
                    vectors[key] = np.asarray(vector, dtype="<f4")
                    db.execute(
                        "INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?)",
                        (namespace, key, digest, vectors[key].tobytes()),
                    )
    return keys, np.stack([vectors[k] for k in keys]), len(pending)


def fuse(*lists):
    scores = {}
    for items in lists:
        for i, key in enumerate(items, 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + i)
    return sorted(scores, key=lambda key: (-scores[key], key))


def dense_order(model, indexed, query):
    import numpy as np

    check_query(query, 1)
    keys, matrix, _ = indexed
    vector = model.encode(["query: " + query], normalize_embeddings=True, show_progress_bar=False)[
        0
    ]
    scores = matrix @ vector
    if not np.isfinite(scores).all():
        raise ValueError("Invalid E5 scores")
    return [keys[i] for i in np.argsort(-scores, kind="stable")]


def retrieve(catalog, model, indexed, query):
    dense = dense_order(model, indexed, query)[:100]
    lexical = [c["id"] for c, _ in catalog.matches(query)][:100]
    words = [c["id"] for c, _ in catalog.terms(query)][:100]
    return {"phrase": lexical, "bm25": words, "e5": dense, "rrf": fuse(words, dense)}


class LocalEncoder:
    """One trusted model per server. Never store private embeddings in the public cache."""

    def __init__(self, model, revision, cache):
        self.model = model
        self.revision = revision
        self.cache = cache
        self.private = {}

    def refresh(self, cards):
        import numpy as np

        public = {k: c for k, c in cards.items() if not k.startswith("private:")}
        keys, matrix, count = index(public, self.cache, self.model, self.revision)
        private = {}
        for key, card in sorted(cards.items()):
            if not key.startswith("private:") or card.get("archived") or card.get("listing_only"):
                continue
            text = passage(card)
            cached = self.private.get(key)
            if cached is None or cached[0] != text:
                vector = self.model.encode(
                    [text], normalize_embeddings=True, show_progress_bar=False
                )[0]
                cached = (text, vector)
                count += 1
            private[key] = cached
        if private:
            matrix = np.vstack([matrix, *(row[1] for row in private.values())])
            keys.extend(private)
        self.indexed = keys, matrix, count
        self.private = private
        return count

    def order(self, query):
        return dense_order(self.model, self.indexed, query)


def configure(catalog, folder, cache):
    """Startup paths are supplied by the local operator. Never return paths in responses."""
    if folder is None and cache is None:
        return
    if folder is None or cache is None:
        raise ValueError("Supply both --model and --cache")
    try:
        model, revision = load_model(folder)
        encoder = LocalEncoder(model, revision, cache)
        encoder.refresh(catalog.cards)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, sqlite3.Error):
        catalog.fallback = "encoder_unavailable"
    else:
        catalog.encoder = encoder
