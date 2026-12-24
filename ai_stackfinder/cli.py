"""Offline local catalogue and stack planning."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import personal, review_cli
from .catalog import open_catalog
from .planner import plan


def parser():
    root = argparse.ArgumentParser(prog="ai-stackfinder", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Find public or explicitly included private cards")
    search.add_argument("query")
    search.add_argument("--fuzzy", action="store_true")
    build = commands.add_parser("plan", help="Check a JSON object mapping role names to queries")
    build.add_argument("roles", type=json.loads)
    build.add_argument("--requirements", type=json.loads, default={})
    for cmd in (search, build):
        cmd.add_argument("--limit", type=int, default=10 if cmd is search else 5)
        cmd.add_argument("--dictionary", type=Path)
        cmd.add_argument("--personal", type=Path)
    commands.add_parser("mcp", help="Serve public data over stdio")
    add = commands.add_parser("add", help="Import private JSONL or YAML cards")
    add.add_argument("file", type=Path)
    note = commands.add_parser("note", help="Record a private observation")
    note.add_argument("variant")
    note.add_argument("body")
    note.add_argument("--kind", choices=["note", "test", "decision"], default="note")
    export = commands.add_parser("export", help="Write personal records to stdout as JSONL")
    for cmd in (add, note, export):
        cmd.add_argument("--personal", type=Path, required=True)
    review_cli.register(commands)
    return root


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def run(args):
    if args.command == "mcp":
        from .server import serve

        serve()
    elif args.command == "add":
        from .validation import read_cards

        emit(personal.add(args.personal, read_cards(args.file)))
    elif args.command == "export":
        for row in personal.export(args.personal):
            emit(row)
    elif args.command == "note":
        with open_catalog(args.personal) as catalog:
            if args.variant not in catalog.cards:
                raise ValueError("Unknown variant")
            emit(personal.observe(args.personal, args.variant, args.kind, args.body))
    elif args.command not in ("search", "plan"):
        emit(review_cli.run(args))
    else:
        with open_catalog(args.personal, args.dictionary) as catalog:
            if args.command == "search":
                emit(catalog.search(args.query, args.limit, args.fuzzy))
            else:
                emit(plan(catalog, args.roles, args.requirements, args.limit))


def main():
    args = parser().parse_args()
    try:
        run(args)
    except (ValueError, OSError, sqlite3.Error, ImportError) as exc:
        message = str(exc)
        if "no such module: fts5" in message:
            message = "SQLite with FTS5 is required"
        if isinstance(exc, ImportError):
            message += ". Check optional dependencies: importers, fuzzy, mcp"
        print(json.dumps({"error": message}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from None
