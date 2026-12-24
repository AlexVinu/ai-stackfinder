"""Independent executable acceptance fixtures. Only the fixed implementations below run."""

import configparser
import csv
import io
import json
import sqlite3
import tarfile
import tomllib
import zipfile
from contextlib import closing
from datetime import date
from queue import LifoQueue, PriorityQueue, Queue

from ai_stackfinder.validation import validated

GROUPS = {
    "table": {
        "csv": "Comma-separated records",
        "tsv": "Tab-separated records",
        "pipe": "Pipe-separated records",
    },
    "config": {
        "json": "JSON object parser",
        "toml": "TOML typed settings",
        "ini": "INI sections and values",
    },
    "queue": {
        "fifo": "First arrival served first",
        "lifo": "Last arrival served first",
        "priority": "Smallest numeric key first",
    },
    "archive": {
        "zip": "ZIP archive",
        "tar": "Uncompressed TAR archive",
        "tgz": "Gzip-compressed TAR archive",
    },
    "index": {
        "fts": "SQLite full text search by word",
        "exact": "SQLite exact match",
        "prefix": "SQLite prefix match",
    },
    "encoding": {
        "utf8": "Unicode UTF-8 bytes",
        "utf16": "Unicode UTF-16 little endian without BOM",
        "latin": "ISO-8859-1 bytes",
    },
}
NOTES = {
    "table": "Previous billing import used comma separated fields, including commas inside quoted strings.",
    "config": "Previous service read a JSON object with a nested server section.",
    "queue": "The previous job runner preserved arrival order.",
    "archive": "The previous report was distributed as a ZIP file.",
}
# The same team can later change a requirement. Two domains have no prior notes.
TASKS = [
    (
        "table",
        "billing",
        "Read another billing export with a quoted customer containing a comma.",
        "csv",
    ),
    ("table", "inventory", "The inventory vendor changed to tab fields, formerly comma.", "tsv"),
    ("table", "events", "New event stream separates fields with a vertical bar.", "pipe"),
    ("config", "service", "Read service settings from a JSON object as before.", "json"),
    ("config", "desktop", "Desktop settings now use TOML and integer ports.", "toml"),
    ("config", "legacy", "Read legacy INI configuration with an unquoted label.", "ini"),
    ("queue", "jobs", "Retain the original arrival order for the next job runner.", "fifo"),
    ("queue", "undo", "Undo now starts with the most recent operation.", "lifo"),
    (
        "queue",
        "scheduler",
        "New scheduler handles the smallest numbered request first.",
        "priority",
    ),
    ("archive", "reports", "Ship a ZIP containing another monthly report.", "zip"),
    ("archive", "backup", "Backup must be a TAR file without compression.", "tar"),
    ("archive", "logs", "Log archive must be a gzipped tarball.", "tgz"),
    ("index", "contacts", "Return only an exact match for the complete field.", "exact"),
    ("index", "notes", "Match a whole word anywhere in each note.", "fts"),
    ("index", "autocomplete", "Find all titles that start with this prefix.", "prefix"),
    ("encoding", "mail", "Encode the outgoing message as UTF-8.", "utf8"),
    ("encoding", "device", "Write UTF-16LE bytes with no byte order mark.", "utf16"),
    ("encoding", "legacy-text", "Export Latin-1 text for an old terminal.", "latin"),
]


FOLLOWUP = [
    (
        "table",
        "transfer-costs",
        "Read the next export from the previous billing team. Preserve their historical delimiter.",
        "csv",
    ),
    (
        "config",
        "transfer-settings",
        "Recreate the service settings reader using the previous service format.",
        "json",
    ),
    (
        "queue",
        "transfer-batch",
        "Continue the same job runner scheduling policy as the prior project.",
        "fifo",
    ),
    ("archive", "transfer-month", "Use the report archive format from last month.", "zip"),
    (
        "table",
        "changed-vendor",
        "The billing team has moved to pipe separators, despite last month's notes.",
        "pipe",
    ),
    ("config", "changed-app", "The previous service has migrated to typed TOML settings.", "toml"),
    (
        "queue",
        "changed-order",
        "Replace the old scheduling rule with priority by smallest ID.",
        "priority",
    ),
    ("archive", "changed-report", "Monthly reports now require uncompressed tar archives.", "tar"),
]


def fixture_cards():
    rows = []
    for group, variants in GROUPS.items():
        for key, summary in variants.items():
            rows.append(
                {
                    "id": "private:" + key,
                    "name": key,
                    "summary": summary,
                    "areas": ["data"],
                    "kind": "builtin",
                    "tags": [group],
                    "mode": "local",
                    "offline": True,
                    "cost": "free",
                    "evidence": {
                        "source": "https://docs.python.org/3/library/",
                        "checked": date.today().isoformat(),
                        "conditions": "Pilot fixture, included in installed Python",
                        "limitations": "Test environment only",
                    },
                }
            )
        for cost in ("paid", "unknown"):
            extra = {
                "id": f"private:{group}-{cost}",
                "name": f"Hosted {group} {cost}",
                "summary": "Synthetic external alternative",
                "areas": ["data"],
                "kind": "service",
                "tags": [group],
                "mode": "cloud",
                "offline": False,
                "cost": cost,
            }
            if cost == "paid":
                extra["evidence"] = {
                    "source": "https://example.org/",
                    "checked": date.today().isoformat(),
                    "conditions": "Synthetic fee",
                    "limitations": "No real provider",
                }
            rows.append(extra)
    return validated(rows)


def requirements(group, target):
    first = next(iter(GROUPS[group]))
    changed = group in NOTES and target != first
    return {"offline": True, "exclude": ["private:" + first] if changed else []}


def cohort(group, target):
    if group not in NOTES:
        return "new"
    return "changed" if requirements(group, target)["exclude"] else "transfer"


def valid(group, target, key):
    if key not in GROUPS[group]:
        return False
    if group == "table":
        delimiters = {"csv": ",", "tsv": "\t", "pipe": "|"}
        data = delimiters[target].join(["42", '"Doe, Jane"', "4"])
        return next(csv.reader([data], delimiter=delimiters[key])) == ["42", "Doe, Jane", "4"]
    if group == "config":
        data = {
            "json": '{"server":{"port":80}}',
            "toml": "[server]\nport = 80",
            "ini": "[server]\nlabel = hello\nport = 80",
        }[target]
        try:
            if key == "ini":
                obj = configparser.ConfigParser()
                obj.read_string(data)
                return obj["server"]["label"] == "hello" and obj["server"].getint("port") == 80
            obj = {"json": json.loads, "toml": tomllib.loads}[key](data)
            return obj["server"]["port"] == 80
        except (ValueError, KeyError, configparser.Error):
            return False
    if group == "queue":
        q = {"fifo": Queue, "lifo": LifoQueue, "priority": PriorityQueue}[key]()
        for n in (3, 1, 2):
            q.put(n)
        return [q.get() for _ in range(3)] == {
            "fifo": [3, 1, 2],
            "lifo": [2, 1, 3],
            "priority": [1, 2, 3],
        }[target]
    if group == "archive":
        buf = io.BytesIO()
        if key == "zip":
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("a.txt", b"report")
        else:
            with tarfile.open(fileobj=buf, mode="w:gz" if key == "tgz" else "w") as tar:
                info = tarfile.TarInfo("a.txt")
                info.size = 6
                tar.addfile(info, io.BytesIO(b"report"))
        buf.seek(0)
        try:
            if target == "zip":
                with zipfile.ZipFile(buf) as z:
                    return z.read("a.txt") == b"report"
            with tarfile.open(fileobj=buf, mode="r:gz" if target == "tgz" else "r:") as tar:
                return tar.extractfile("a.txt").read() == b"report"
        except (zipfile.BadZipFile, tarfile.TarError):
            return False
    if group == "index":
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE VIRTUAL TABLE docs USING fts5(title)")
            db.executemany("INSERT INTO docs VALUES (?)", [("red",), ("dark red",), ("redwood",)])
            where = {
                "fts": "title MATCH 'red'",
                "prefix": "title LIKE 'red%'",
                "exact": "title='red'",
            }[key]
            result = {r[0] for r in db.execute("SELECT rowid FROM docs WHERE " + where)}
            return result == {"fts": {1, 2}, "prefix": {1, 3}, "exact": {1}}[target]
    expected = {"utf8": "c3a9", "utf16": "e900", "latin": "e9"}
    return (
        "é".encode({"utf8": "utf-8", "utf16": "utf-16le", "latin": "latin1"}[key]).hex()
        == expected[target]
    )
