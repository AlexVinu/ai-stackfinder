"""Local version history for complete, single-source snapshots. Never publish changes."""

from __future__ import annotations

import json
import re
from datetime import date

from . import personal
from .storage import EDITABLE, stored_object, stored_patch


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def quality(card, today=None, days=180):
    issues = []
    evidence = card.get("evidence")
    if not evidence:
        issues.append("unverified")
    elif ((today or date.today()) - date.fromisoformat(evidence["checked"])).days > days:
        issues.append("stale")
    hint = card.get("pricing_hint", "").casefold()
    if (hint in {"paid", "freemium", "trial"} and card["cost"] == "free") or (
        hint == "free" and card["cost"] == "paid"
    ):
        issues.append("contradictory_price")
    if card.get("license_hint") and card.get("license") and card["license_hint"] != card["license"]:
        issues.append("contradictory_license")
    return issues


def effective(path, base):
    """Apply local snapshots and separate manual fields at read time, including on 0.1 DBs."""
    if not path or not path.exists():
        yield from base
        return
    with personal.database(path) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='revisions'").fetchone():
            yield from base
            return
        versions = {
            source: stored_object(payload)
            for source, payload in db.execute(
                "SELECT source,payload FROM revisions WHERE seq IN (SELECT max(seq) FROM revisions GROUP BY source)"
            )
        }
        edits = {
            key: stored_patch(patch) for key, patch in db.execute("SELECT variant,patch FROM edits")
        }
    for card in base:
        source = card.get("source_key", card["id"]).split(":")[0]
        if source not in versions:
            yield card | edits.get(card["id"], {})
    for snapshot in versions.values():
        for card in snapshot.values():
            yield card | edits.get(card["id"], {})


def prior(path, source):
    from .catalog import public_cards

    if not re.fullmatch("[a-z]+", source) or source == "private":
        raise ValueError("Invalid source")
    if path.exists():
        with personal.database(path) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='revisions'").fetchone():
                row = db.execute(
                    "SELECT seq,payload FROM revisions WHERE source=? ORDER BY seq DESC LIMIT 1",
                    (source,),
                ).fetchone()
                if row:
                    return row[0], stored_object(row[1])
    return 0, {
        c["source_key"]: c for c in public_cards() if c["source_key"].startswith(source + ":")
    }


def compare(old, records, source):
    from rapidfuzz import fuzz, process

    from .validation import validated

    new = {}
    for card in validated(records):
        key = card["id"]
        if not key.startswith(source + ":"):
            raise ValueError("A snapshot must contain exactly one public source")
        new[key] = dict(card, source_key=key, id=old.get(key, card)["id"])
    removed = sorted(old.keys() - new.keys())
    added = sorted(new.keys() - old.keys())
    changed = {
        k: sorted(f for f in old[k].keys() | new[k].keys() if old[k].get(f) != new[k].get(f))
        for k in sorted(old.keys() & new.keys())
        if old[k] != new[k]
    }
    candidates = {}
    names = {k: r["name"].casefold() for k, r in old.items()}
    for key in added:
        matches = process.extract(
            new[key]["name"].casefold(), names, scorer=fuzz.ratio, score_cutoff=80, limit=5
        )
        possible = {k for _, _, k in matches}
        possible.update(
            k for k in removed if old[k]["url"] == new[key]["url"] or old[k]["id"] == key
        )
        if possible:
            candidates[key] = sorted(possible)
    return new, {
        "added": added,
        "removed": removed,
        "changed": changed,
        "possible_matches": candidates,
        "warnings": {k: issues for k in [*added, *changed] if (issues := quality(new[k]))},
    }


def record(path, source, base, old, new, delta):
    if old == new:
        return {"version": base, "unchanged": True}
    if len({card["id"] for card in new.values()}) != len(new):
        raise ValueError("Two source keys would share a variant")
    with personal.database(path, write=True) as db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute(
            "SELECT coalesce(max(seq),0) FROM revisions WHERE source=?", (source,)
        ).fetchone()[0]
        if current != base:
            raise ValueError("Snapshot changed during review. Review again")
        if not current:
            db.execute(
                "INSERT INTO revisions(source,payload,delta) VALUES (?,?,?)",
                (source, encode(old), '{"baseline":true}'),
            )
        cursor = db.execute(
            "INSERT INTO revisions(source,payload,delta) VALUES (?,?,?)",
            (source, encode(new), encode(delta)),
        )
        return {"version": cursor.lastrowid, "changes": delta}


def review(path, source, records, ask=None):
    base, old = prior(path, source)
    new, delta = compare(old, records, source)
    if new == old:
        return {"version": base, "unchanged": True}
    if not ask:
        return delta
    merges = {}
    for key in delta["added"]:
        candidates = delta["possible_matches"].get(key, [])
        if not candidates and not delta["removed"]:
            if (
                new[key]["cost"] == "free"
                and ask(encode(new[key]) + "\nConfirm conditions for this free variant (yes): ")
                != "yes"
            ):
                raise ValueError("Cancelled")
            continue
        preview = {k: old[k] for k in candidates}
        decision = ask(
            encode({"incoming": new[key], "matches": preview, "removed": delta["removed"]})
            + "\nEnter removed source key to keep its identity, 'new' to separate, or cancel: "
        )
        if decision == "new":
            continue
        if decision not in delta["removed"] or decision in merges.values():
            raise ValueError("Cancelled or invalid identity choice")
        new[key]["id"] = old[decision]["id"]
        merges[key] = decision
    delta["merges"] = merges
    for key, fields in delta["changed"].items():
        diff = {f: [old[key].get(f), new[key].get(f)] for f in fields}
        if ask(encode({key: diff}) + "\nConfirm changes to this variant (yes): ") != "yes":
            raise ValueError("Cancelled")
    if ask(encode(delta) + "\nApply complete snapshot (yes): ") != "yes":
        raise ValueError("Cancelled")
    return record(path, source, base, old, new, delta)


def rollback(path, source, version):
    base, old = prior(path, source)
    with personal.database(path) as db:
        row = db.execute(
            "SELECT payload FROM revisions WHERE seq=? AND source=?", (version, source)
        ).fetchone()
    if not row:
        raise ValueError("Unknown version for this source")
    new = stored_object(row[0])
    return record(
        path,
        source,
        base,
        old,
        new,
        {
            "rollback": version,
            "removed": sorted(old.keys() - new.keys()),
            "added": sorted(new.keys() - old.keys()),
        },
    )


def history(path):
    with personal.database(path) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='revisions'").fetchone():
            return []
        return [
            {"version": seq, "source": source, "recorded": stamp, "changes": stored_object(delta)}
            for seq, source, stamp, delta in db.execute(
                "SELECT seq,source,recorded,delta FROM revisions ORDER BY seq"
            )
        ]


def edit(path, variant, patch):
    from .catalog import open_catalog
    from .validation import validated

    if not isinstance(patch, dict) or not patch or patch.keys() - EDITABLE:
        raise ValueError("Allowed manual fields: name, summary, tags, aliases")
    with open_catalog(path) as catalog:
        if variant not in catalog.cards:
            raise ValueError("Unknown variant")
        card = catalog.cards[variant].copy()
    card.pop("source_key", None)
    card.pop("classification", None)
    validated([card | patch])
    with personal.database(path, write=True) as db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT patch FROM edits WHERE variant=?", (variant,)).fetchone()
        data = (stored_patch(old[0]) if old else {}) | patch
        db.execute("INSERT OR REPLACE INTO edits VALUES (?,?)", (variant, encode(data)))
    return {"updated": variant}


def validate_draft(raw):
    from .validation import validated

    if not isinstance(raw, dict) or not str(raw.get("id", "")).startswith("private:"):
        raise ValueError("Drafts require private:<key>")
    return validated([raw])[0]


def insert_draft(db, card):
    return db.execute("INSERT INTO drafts(payload) VALUES (?)", (encode(card),)).lastrowid


def draft(path, raw):
    card = validate_draft(raw)
    with personal.database(path, write=True) as db:
        return {"draft": insert_draft(db, card)}


def queue(path):
    with personal.database(path) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='drafts'").fetchone():
            return []
        return [
            {"draft": seq, "card": stored_object(payload), "state": state, "reason": reason}
            for seq, payload, state, reason in db.execute(
                "SELECT seq,payload,state,reason FROM drafts ORDER BY seq"
            )
        ]


def decide(path, seq, accept, reason):
    if not reason.strip():
        raise ValueError("Provide the reason for this decision")
    with personal.database(path, write=True) as db:
        db.execute("BEGIN IMMEDIATE")
        return resolve_draft(db, seq, accept, reason)


def resolve_draft(db, seq, accept, reason):
    row = db.execute(
        "SELECT payload FROM drafts WHERE seq=? AND state='pending'", (seq,)
    ).fetchone()
    if not row:
        raise ValueError("No pending draft")
    card = stored_object(row[0])
    if accept:
        db.execute(
            "INSERT INTO cards VALUES (?,?)",
            (card["id"], json.dumps(card, sort_keys=True, ensure_ascii=False)),
        )
    state = "accepted" if accept else "rejected"
    db.execute("UPDATE drafts SET state=?,reason=? WHERE seq=?", (state, reason, seq))
    return {"draft": seq, "state": state}
