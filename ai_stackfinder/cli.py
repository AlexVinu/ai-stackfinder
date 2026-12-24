"""Offline local catalogue and stack planning."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import __version__, personal, review_cli
from .catalog import open_catalog
from .formats import read_json
from .planner import plan


def parser():
    root = argparse.ArgumentParser(prog="ai-stackfinder", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Find public or explicitly included private cards")
    search.add_argument("query")
    search.add_argument("--fuzzy", action="store_true")
    search.add_argument("--terms", action="store_true")
    search.add_argument("--kind")
    search.add_argument("--area")
    search.add_argument("--requirements", type=read_json)
    search.add_argument("--needs", type=read_json)
    search.add_argument("--python-version")
    search.add_argument("--resolution", type=read_json)
    assess = commands.add_parser("assess", help="Assess explicit shortlists by role")
    assess.add_argument("roles", type=read_json)
    assess.add_argument("--requirements", type=read_json)
    assess.add_argument("--personal", type=Path)
    assess.add_argument("--existing", type=read_json)
    assess.add_argument("--only-existing", action="store_true")
    assess.add_argument("--criteria", type=read_json)
    assess.add_argument("--migration", type=read_json)
    assess.add_argument("--limit", type=int, default=3)
    build = commands.add_parser("plan", help="Check a JSON object mapping role names to queries")
    build.add_argument("roles", type=read_json)
    build.add_argument("--requirements", type=read_json, default={})
    build.add_argument("--existing", type=read_json)
    build.add_argument("--costs", type=read_json)
    brief = commands.add_parser(
        "brief", help="Preview a local model interpretation of a specification"
    )
    brief.add_argument("file", type=Path)
    brief.add_argument("--requirements", type=read_json, default={})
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
        cmd.add_argument(
            "--with-notes",
            action="store_true",
            help="Include local observations for visible variants",
        )
        cmd.add_argument("--personal", type=Path)
    server = commands.add_parser("mcp", help="Serve public data over stdio")
    server.add_argument("--model", type=Path)
    server.add_argument("--cache", type=Path)
    server.add_argument("--profile", type=Path)
    server.add_argument("--approval", type=Path)
    example = commands.add_parser(
        "example", help="Review a single anonymized example before saving locally"
    )
    example.add_argument("file", type=Path)
    example.add_argument("--directory", type=Path, required=True)
    example.add_argument("--confirm")
    add = commands.add_parser("add", help="Import private JSONL or YAML cards")
    add.add_argument("file", type=Path)
    add.add_argument("--preview", action="store_true")
    note = commands.add_parser("note", help="Record a private observation")
    note.add_argument("variant")
    note.add_argument("body")
    note.add_argument("--kind", choices=["note", "test", "decision"], default="note")
    export = commands.add_parser("export", help="Write personal records to stdout as JSONL")
    for cmd in (add, note, export):
        cmd.add_argument("--personal", type=Path, required=True)
    for action in ("backup", "restore"):
        cmd = commands.add_parser(action, help="Copy a personal database to a new file")
        cmd.add_argument("source", type=Path)
        cmd.add_argument("destination", type=Path)
    cmd = commands.add_parser("check-db", help="Check a personal database without writing")
    cmd.add_argument("source", type=Path)
    commands.add_parser("schema", help="Print the v1 JSON Schema for imported cards")
    review_cli.register(commands)
    return root


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def run(args):
    if args.command == "schema":
        emit(
            json.loads(
                (Path(__file__).parent / "resources/card-v1.schema.json").read_text(
                    encoding="utf-8"
                )
            )
        )
    elif args.command == "check-db":
        from .storage import check, database

        with database(args.source) as db:
            emit(check(db))
    elif args.command in ("backup", "restore"):
        from .storage import copy_database

        emit(copy_database(args.source, args.destination, restore=args.command == "restore"))
    elif args.command == "mcp":
        from .server import serve

        serve(args.model, args.cache, args.profile, args.approval)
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
    elif args.command == "assess":
        from .assessment import assessment

        with open_catalog(args.personal) as catalog:
            emit(
                assessment(
                    catalog,
                    args.roles,
                    args.requirements,
                    args.existing,
                    args.only_existing,
                    args.criteria,
                    args.limit,
                    args.migration,
                )
            )
    elif args.command == "example":
        from .examples import record

        with open_catalog() as catalog:
            emit(
                record(
                    catalog,
                    read_json(args.file.read_text(encoding="utf-8")),
                    args.directory,
                    args.confirm,
                )
            )
    elif args.command == "add":
        from .validation import read_cards

        rows = read_cards(args.file)
        if args.preview:
            from .identity import inspect_cards

            with open_catalog(args.personal) as catalog:
                emit({"rows": inspect_cards(catalog.cards, rows), "saved": False})
        else:
            emit(personal.add(args.personal, rows))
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
        if args.with_notes and not args.personal:
            raise ValueError("--with-notes requires --personal")
        with open_catalog(args.personal, args.dictionary) as catalog:
            if args.command == "search":
                result = catalog.search(
                    args.query,
                    args.limit,
                    args.fuzzy,
                    args.terms,
                    kind=args.kind,
                    area=args.area,
                    requirements=args.requirements,
                    needs=args.needs,
                    python_version=args.python_version,
                    resolution=args.resolution,
                )
            else:
                result = plan(
                    catalog, args.roles, args.requirements, args.limit, args.existing, args.costs
                )
        if args.with_notes:
            result["observations"] = personal.observations(
                args.personal, personal.visible_ids(result)
            )
        emit(result)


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
