"""Explicit human-facing maintenance. These commands are never offered over MCP."""

import sys
from pathlib import Path

from . import updates
from .formats import read_json


def register(commands):
    snapshot = commands.add_parser(
        "snapshot", help="Preview a complete single-source JSONL/YAML snapshot"
    )
    snapshot.add_argument("source")
    snapshot.add_argument("file", type=Path)
    snapshot.add_argument("--review", action="store_true")
    history = commands.add_parser("history", help="List snapshot revisions")
    rollback = commands.add_parser("rollback", help="Restore a snapshot as a new revision")
    rollback.add_argument("source")
    rollback.add_argument("version", type=int)
    edit = commands.add_parser("edit", help="Keep a private override across snapshot updates")
    edit.add_argument("variant")
    edit.add_argument("patch", type=read_json)
    draft = commands.add_parser("draft", help="Propose a local card as JSON")
    draft.add_argument("card", type=read_json)
    queue = commands.add_parser("queue", help="Review local draft decisions")
    decision = commands.add_parser("decide", help="Accept locally or reject a proposal")
    decision.add_argument("number", type=int)
    decision.add_argument("choice", choices=["accept", "reject"])
    decision.add_argument("reason")
    for cmd in (snapshot, history, rollback, edit, draft, queue, decision):
        cmd.add_argument("--personal", type=Path, required=True)
    lookup = commands.add_parser("lookup", help="Send only an explicit public package name to PyPI")
    lookup.add_argument("package")
    verify = commands.add_parser("verify", help="Read reviewed official pages for a verified: ID")
    verify.add_argument("variant")
    for cmd in (lookup, verify):
        cmd.add_argument("--online", action="store_true", required=True)


def prompt(message):
    print(message, file=sys.stderr, flush=True)
    try:
        return input().strip()
    except EOFError:
        raise ValueError("Cancelled") from None


def run(args):
    match args.command:
        case "snapshot":
            from .validation import read_cards

            return updates.review(
                args.personal, args.source, read_cards(args.file), prompt if args.review else None
            )
        case "history":
            return updates.history(args.personal)
        case "rollback":
            return updates.rollback(args.personal, args.source, args.version)
        case "edit":
            return updates.edit(args.personal, args.variant, args.patch)
        case "draft":
            return updates.draft(args.personal, args.card)
        case "queue":
            return updates.queue(args.personal)
        case "decide":
            return updates.decide(args.personal, args.number, args.choice == "accept", args.reason)
        case "lookup":
            from .sources import lookup

            return lookup(args.package)
        case "verify":
            from .catalog import open_catalog
            from .sources import verify

            with open_catalog() as catalog:
                if args.variant not in catalog.cards:
                    raise ValueError("Unknown ID")
                return verify(catalog.cards[args.variant])
        case _:
            raise ValueError("Unknown command")
