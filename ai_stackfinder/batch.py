"""Transactional additions in an operator-selected profile. No path is a tool argument."""

import hashlib
import os
import secrets
import sqlite3
import stat
import time
from contextlib import closing
from itertools import chain
from pathlib import Path

from . import personal, updates
from .catalog import Catalog, public_cards
from .identity import inspect_cards
from .storage import database, stored_object

ALLOWED = {
    "id",
    "name",
    "summary",
    "kind",
    "areas",
    "tags",
    "aliases",
    "url",
    "repo",
    "evidence",
    "ecosystem",
    "version",
    "mode",
    "cost",
}
TTL = 600


def profile_catalog(path):
    # Profiles share *cards* only, not edits, drafts, observations or imported snapshots.
    return closing(Catalog(chain(public_cards(), personal.cards(path))))


def parse(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
        raise ValueError("Provide 1 to 50 cards")
    cards = []
    errors = {}
    for i, row in enumerate(rows):
        try:
            if (
                not isinstance(row, dict)
                or row.keys() - ALLOWED
                or len(updates.encode(row)) > 16384
            ):
                raise ValueError("Unsupported card fields or size")
            card = updates.validate_draft(row)
            if card["cost"] != "unknown" or card["mode"] != "unknown":
                raise ValueError("Unverified properties")
            if (card.get("url") or card.get("repo")) and not card.get("evidence"):
                raise ValueError("Dated source required")
        except (ValueError, TypeError):
            errors[i] = "invalid_card"
        else:
            cards.append(card)
    return cards, errors


def allowed(path, token):
    if path is None or os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        return False
    try:
        # Never follow a final symlink or block on a FIFO. A regular, owner-only
        # file contains just the token that the operator copied from this session.
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            meta = os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
                return False
            return meta.st_size <= 66 and stream.read(67).strip() == token.encode()
    except OSError:
        return False


class Batch:
    def __init__(self, catalog, path, approval=None):
        self.catalog = catalog
        self.path = Path(path).absolute()
        self.approval = Path(approval).absolute() if approval is not None else None
        if self.path.is_symlink() or self.path.resolve() == (
            self.approval.resolve() if self.approval else None
        ):
            raise ValueError("Use separate owner-selected paths without symlinks")
        self.pending = None
        self.confirmed = None

    def _active(self, token):
        return bool(
            self.pending
            and self.pending[0] == token
            and time.monotonic() < self.pending[1]
            and allowed(self.approval, token)
        )

    def submit(self, rows, confirm=None):
        cards, errors = parse(rows)
        if errors:
            return {
                "saved": False,
                "status": "invalid",
                "rows": [
                    {
                        "row": i,
                        "id": r.get("id")
                        if isinstance(r, dict) and isinstance(r.get("id"), str)
                        else None,
                        "status": errors.get(i, "cancelled"),
                    }
                    for i, r in enumerate(rows)
                ],
            }
        fingerprint = hashlib.sha256(updates.encode(cards).encode()).hexdigest()
        summary = inspect_cards(self.catalog.cards, cards)
        if not all(item["status"] in ("new", "unchanged") for item in summary):
            return self._failure("conflict", summary)
        if confirm is None:
            token = secrets.token_hex(32) if self.approval else None
            self.pending = (token, time.monotonic() + TTL, fingerprint) if token else None
            return {
                "saved": False,
                "status": "preview",
                "rows": summary,
                "cards": cards,
                "token": token,
                "expires_in": TTL if token else None,
                "owner_permission_required": True,
            }
        if not isinstance(confirm, str):
            return self._failure("not_authorized", summary)
        if self.confirmed == (confirm, fingerprint):
            # A lost response must not authorize insertion again, even after a restore.
            self._refresh()
            actual = inspect_cards(self.catalog.cards, cards)
            state = (
                "unchanged"
                if all(row["status"] == "unchanged" for row in actual)
                else "review_again"
            )
            return self._failure(state, actual)
        if not self._active(confirm) or self.pending[2] != fingerprint:
            return self._failure("not_authorized", summary)
        active_row = None
        try:
            with database(self.path, write=True) as db:
                db.execute("BEGIN IMMEDIATE")
                existing = {
                    k: c for k, c in self.catalog.cards.items() if not k.startswith("private:")
                }
                existing.update(
                    (k, stored_object(v)) for k, v in db.execute("SELECT id,payload FROM cards")
                )
                summary = inspect_cards(existing, cards)
                if any(item["status"] not in ("new", "unchanged") for item in summary):
                    return self._failure("conflict", summary)
                for card, item in zip(cards, summary, strict=True):
                    if item["status"] == "new":
                        active_row = item
                        seq = updates.insert_draft(db, card)
                        updates.resolve_draft(db, seq, True, "owner approved batch")
                        item["status"] = "added"
                        active_row = None
                if not self._active(confirm):
                    raise PermissionError("Approval revoked")
        except (ValueError, OSError, sqlite3.Error):
            if active_row is not None:
                active_row["error"] = "write_failed"
            return self._failure("rolled_back", summary)
        self.confirmed = (confirm, fingerprint)
        self.pending = None
        try:
            self._refresh()
        except (ValueError, OSError, sqlite3.Error):
            return {"saved": True, "status": "committed_refresh_required", "rows": summary}
        added = sum(item["status"] == "added" for item in summary)
        return {
            "saved": bool(added),
            "status": "saved" if added else "unchanged",
            "added": added,
            "rows": summary,
        }

    @staticmethod
    def _failure(status, summary):
        for row in summary:
            if row["status"] in ("new", "added"):
                row["status"] = "cancelled"
        return {"saved": False, "status": status, "rows": summary}

    def _refresh(self):
        target = self.catalog
        # Keep the public snapshot of this session, including any selection
        # of sources. A private write must never introduce other public cards.
        public = (c for k, c in target.cards.items() if not k.startswith("private:"))
        fresh = Catalog(chain(public, personal.cards(self.path)))
        if target.encoder:
            try:
                target.encoder.refresh(fresh.cards)
            except (OSError, ValueError, TypeError, RuntimeError, ImportError, sqlite3.Error):
                target.encoder = None
                target.fallback = "refresh_failed"
        target.db.close()
        target.db, target.cards = fresh.db, fresh.cards
