"""Private cards and append-only observations. Never touched by public imports."""

import json

from .storage import database, stored_object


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
                yield stored_object(payload)


def export(path):
    with database(path) as db:
        for (payload,) in db.execute("SELECT payload FROM cards ORDER BY id"):
            yield {"card": stored_object(payload)}
        for row in db.execute("SELECT variant,kind,body,recorded FROM observations ORDER BY rowid"):
            yield {"observation": dict(zip(("id", "kind", "body", "recorded"), row, strict=True))}


def observations(path, ids, limit=20):
    """Only on explicit request. Match stable IDs and never feed notes into eligibility."""
    if not ids:
        return []
    with database(path) as db:
        data = []
        for variant, kind, body, stamp in db.execute(
            "SELECT variant,kind,body,recorded FROM observations ORDER BY rowid DESC"
        ):
            if variant in ids:
                data.append({"id": variant, "kind": kind, "body": body, "recorded": stamp})
                if len(data) == limit:
                    break
        return data


def visible_ids(response):
    ids = {c["id"] for c in response.get("results", [])}
    for role in response.get("roles", {}).values():
        if role["selected"]:
            ids.add(role["selected"]["id"])
        ids.update(c["id"] for c in role.get("alternatives", []))
        ids.update(item["card"]["id"] for item in role["owner_review"])
    return ids
