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
    search.add_argument("--terms", action="store_true")
    build = commands.add_parser("plan", help="Check a JSON object mapping role names to queries")
    build.add_argument("roles", type=json.loads)
    build.add_argument("--requirements", type=json.loads, default={})
    build.add_argument("--existing", type=json.loads)
    build.add_argument("--costs", type=json.loads)
    brief = commands.add_parser(
        "brief", help="Preview a local model interpretation of a specification"
    )
    brief.add_argument("file", type=Path)
    brief.add_argument("--requirements", type=json.loads, default={})
    group = brief.add_mutually_exclusive_group(required=True)
    group.add_argument("--response", type=Path)
    group.add_argument("--model", type=Path)
    semantic = commands.add_parser(
        "semantic", help="Experimental public search with a local E5 directory"
    )
    semantic.add_argument("query")
    semantic.add_argument("--model", type=Path, required=True)
    semantic.add_argument("--cache", type=Path, required=True)
    semantic.add_argument("--limit", type=int, default=10)
    semantic.add_argument("--method", choices=["rrf", "e5", "bm25"], default="rrf")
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
    elif args.command == "semantic":
        from .catalog import check_query
        from .semantic import index, load_model, retrieve

        check_query(args.query, args.limit)
        with open_catalog() as catalog:
            model, revision = load_model(args.model)
            data = index(catalog.cards, args.cache, model, revision)
            ranked = retrieve(catalog, model, data, args.query)[args.method]
            emit({"results": [catalog.cards[k] for k in ranked[: args.limit]], "encoded": data[2]})
    elif args.command == "brief":
        from .brief import mlx_adapter, propose

        adapter = (
            mlx_adapter(args.model)
            if args.model
            else lambda _: args.response.read_text(encoding="utf-8")
        )
        with open_catalog() as catalog:
            emit(
                propose(catalog, args.file.read_text(encoding="utf-8"), adapter, args.requirements)
            )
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
                emit(catalog.search(args.query, args.limit, args.fuzzy, args.terms))
            else:
                emit(
                    plan(
                        catalog,
                        args.roles,
                        args.requirements,
                        args.limit,
                        args.existing,
                        args.costs,
                    )
                )


def main():
    args = parser().parse_args()
    try:
        run(args)
    except (ValueError, OSError, sqlite3.Error, ImportError) as exc:
        message = str(exc)
        if "no such module: fts5" in message:
            message = "SQLite with FTS5 is required"
        if isinstance(exc, ImportError):
            message += (
                ". Check optional dependencies: importers, fuzzy, mcp, planning, semantic, mlx"
            )
        print(json.dumps({"error": message}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from None
