"""Owner-operated recording of one reviewed, anonymous task. No automatic logging."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .catalog import check_query
from .planner import Requirements
from .updates import encode

# Defense in depth. The operator must still review all free text in the preview.
SENSITIVE = re.compile(
    r"[@/\\=:\n\r\x00-\x1f]|\b(?:token|bearer|password|secret|api[_-]?key|пароль)\s+\S+"
    r"|(?:\d+\.){3}\d+|\d{7,}|[A-Za-z0-9_-]{32,}",
    re.IGNORECASE,
)
MISSES = {"absent", "wrong_kind", "missing_alias", "missing_evidence", "low_rank", "filtered"}
REASONS = {
    "fit",
    "reuse",
    "cost",
    "license",
    "offline",
    "compatibility",
    "version",
    "resources",
    "quality",
    "maintenance",
    "test",
    "unsupported",
    "incompatible",
    "other",
}


def fields(obj, allowed, required=()):
    if not isinstance(obj, dict) or obj.keys() - set(allowed) or set(required) - obj.keys():
        raise ValueError("Missing or unexpected example fields")


def anonymous(text):
    check_query(text, 1)
    if SENSITIVE.search(text):
        raise ValueError("Remove personal identifiers, URLs and secrets before preview")
    return text


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def catalog_version(catalog):
    if any(key.startswith("private:") for key in catalog.cards):
        raise ValueError("Only a public snapshot can be recorded")
    return digest([catalog.dictionary, [catalog.cards[key] for key in sorted(catalog.cards)]])


def prepare(catalog, raw):
    fields(
        raw,
        {
            "project",
            "task",
            "query",
            "kind",
            "area",
            "requirements",
            "limit",
            "terms",
            "order",
            "external",
            "agent",
            "owner",
            "tests",
        },
        ("project", "task", "query"),
    )
    if any(type(raw[k]) is not int or not 1 <= raw[k] <= 999999 for k in ("project", "task")):
        raise ValueError("Use anonymous positive project and task numbers")
    query = anonymous(raw["query"])
    filters = {k: anonymous(raw[k]) for k in ("kind", "area") if k in raw}
    requirements = raw.get("requirements", {})
    req = Requirements.parse(requirements)
    for value in (req.platform, req.license):
        if value is not None:
            anonymous(value)
    if any(key not in catalog.cards for key in req.exclude):
        raise ValueError("Only public exclusions are supported")

    response = catalog.search(
        query, limit=raw.get("limit", 10), terms=raw.get("terms", False), **filters
    )
    order = [c["id"] for c in response["results"]]
    if "order" in raw and raw["order"] != order:
        raise ValueError("Current candidate order differs from reviewed search")
    known = {
        key
        for c in response["results"]
        for key in [c["id"], *(s["id"] for s in c.get("sources", []))]
    }
    external = raw.get("external", [])
    if not isinstance(external, list) or len(external) > 20:
        raise ValueError("Expected up to 20 public discoveries")
    for item in external:
        fields(item, ["id", "miss"], ["id", "miss"])
        key = item["id"]
        if (
            not isinstance(key, str)
            or key in known
            or not (key in catalog.cards or re.fullmatch(r"external:[A-Za-z0-9._-]{1,60}", key))
            or not isinstance(item["miss"], str)
            or item["miss"] not in MISSES
            or (key in catalog.cards) == (item["miss"] == "absent")
        ):
            raise ValueError("Invalid public discovery or reason")
        known.add(key)

    stages = {}
    for stage, statuses in (
        ("agent", ("proposed", "rejected")),
        ("owner", ("selected", "declined")),
        ("tests", ("passed", "failed", "incompatible")),
    ):
        rows = raw.get(stage, [])
        if not isinstance(rows, list) or len(rows) > 70:
            raise ValueError("Expected an array of judgements")
        seen = set()
        for item in rows:
            fields(item, ["id", "status", "reason"], ["id", "status", "reason"])
            key = item["id"]
            if (
                not isinstance(key, str)
                or key not in known
                or key in seen
                or item["status"] not in statuses
                or not isinstance(item["reason"], str)
                or item["reason"] not in REASONS
            ):
                raise ValueError("Invalid judgement or candidate")
            seen.add(key)
        stages[stage] = rows
    tested = {item["id"]: item["status"] for item in stages["tests"]}
    return {
        "format": 1,
        "project": raw["project"],
        "task": raw["task"],
        "query": query,
        "filters": filters,
        "limit": raw.get("limit", 10),
        "terms": raw.get("terms", False),
        "requirements": requirements,
        "catalog": catalog_version(catalog),
        "retrieval": response["retrieval"],
        "order": order,
        "external": external,
        **stages,
        "outcomes": {key: tested.get(key, "unknown") for key in sorted(known)},
    }


def record(catalog, raw, directory, confirmation=None):
    """Atomic create-only files. The digest covers the resolved destination and exact output."""
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("Choose a local directory, not a symlink")
    directory = directory.resolve()
    data = prepare(catalog, raw)
    name = digest(data) + ".json"
    expected = digest([str(directory), data])
    if confirmation is None:
        return {"saved": False, "preview": data, "confirm": expected}
    if confirmation != expected:
        raise ValueError("Preview changed. Review the current example")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = directory / name
    payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.TemporaryDirectory(dir=directory) as work:
        source = Path(work) / name
        source.touch(mode=0o600)
        source.write_text(payload, encoding="utf-8")
        try:
            os.link(source, target)
        except FileExistsError:
            if (
                target.is_symlink()
                or not target.is_file()
                or target.read_text(encoding="utf-8") != payload
            ):
                raise ValueError("Conflicting local file") from None
            return {"saved": False, "unchanged": True, "file": name}
    return {"saved": True, "file": name}
