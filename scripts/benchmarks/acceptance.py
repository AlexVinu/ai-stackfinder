"""Reproduce the post-1.0 acceptance checks on fixed inputs and a disposable profile."""

import hashlib
import json
import sys
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_stackfinder import batch, personal, planner, updates, validation
from ai_stackfinder.assessment import assessment
from ai_stackfinder.catalog import Catalog, open_catalog
from ai_stackfinder.retrieval import product_key
from scripts.benchmarks.tasks import EXACT, TASKS, cases, metrics, position, snapshot


class SnapshotDate(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 24)


def summarize(rows):
    typed = [r for r in rows if r["typed"]]
    return {
        "requests": len(rows),
        "answerable": sum(r["answerable"] for r in rows),
        "hit5": sum(bool(r["rank"]) for r in rows),
        "controls_nonempty": sum(not r["answerable"] and r["size"] > 0 for r in rows),
        "automatic": sum(r["automatic"] for r in rows),
        "automatic_off_target": sum(r["off_target"] for r in rows),
        "owner_required": sum(r["owner"] for r in rows),
        "owner_with_target5": sum(r["owner_target"] for r in rows),
        "no_selection_or_review": sum(not r["automatic"] and not r["owner"] for r in rows),
        "with_review_options": sum(r["review"] for r in rows),
        "typed_requests": len(typed),
        "typed_nonempty": sum(r["size"] > 0 for r in typed),
        "filtered_results": sum(r["filtered"] for r in typed),
        "filtered_hit5": sum(r["filtered_hit"] for r in typed),
        "filtered_wrong_type": sum(r["filtered_wrong"] for r in typed),
        "wrong_first_type": sum(r["wrong_first"] for r in typed),
        "typed_results": sum(r["size"] for r in typed),
        "wrong_type": sum(r["wrong"] for r in typed),
        "results": sum(r["size"] for r in rows),
        "duplicates": sum(r["duplicates"] for r in rows),
        "gaps": sum(not r["rank"] for r in rows),
        "missed": sum(not r["rank"] and not r["hint"] for r in rows),
        "excess": sum(bool(r["rank"]) and r["hint"] for r in rows),
        "hint_disagreements": sum(r["disagrees"] for r in rows),
    }


def observe(catalog, task, query):
    search = catalog.search(query, limit=5)
    found = search["results"]
    plan = assessment(catalog, {"tool": query}, limit=5)["roles"]["tool"]
    selected = plan["selected"]
    review = [r["card"] for r in plan["owner_review"]]
    kinds = task.get("kinds", [])
    wrong = [c["kind"] not in kinds for c in found] if kinds else []
    names = task["names"]
    filtered = catalog.search(query, kind=kinds[0], limit=5)["results"] if kinds else []
    return {
        "split": task["split"],
        "answerable": bool(names),
        "rank": position(found, names),
        "size": len(found),
        "duplicates": len(found) - len({product_key(card) for card in found}),
        "typed": bool(kinds),
        "filtered": len(filtered),
        "filtered_hit": bool(position(filtered, names)),
        "filtered_wrong": sum(c["kind"] != kinds[0] for c in filtered),
        "wrong_first": bool(wrong and wrong[0]),
        "wrong": sum(wrong),
        "automatic": bool(selected),
        "off_target": bool(selected and not position([selected], names)),
        "review": bool(review),
        "owner": bool(not selected and review),
        "owner_target": bool(not selected and position(review, names)),
        "hint": bool(search["external_search"]),
        "disagrees": search["external_search"] != plan["external_search"],
    }


def constraints():
    """Expected outcomes are fixed independently of the implementation of assess()."""
    card = {
        "id": "test:one",
        "name": "FixtureOne",
        "kind": "library",
        "areas": ["data"],
        "summary": "local fixture",
        "tags": [],
        "mode": "local",
        "cost": "free",
        "evidence": {
            "source": "https://example.org/",
            "conditions": "fixture",
            "limitations": "test only",
            "checked": SnapshotDate.today().isoformat(),
        },
        "platforms": ["Linux"],
        "offline": True,
        "ram_mb": 4,
        "license": "MIT",
        "ecosystem": "pypi",
        "version": "2.1",
        "features": ["read"],
    }
    scenarios = [
        (
            "ok",
            {},
            {"offline": True, "platform": "linux", "ram_mb": 4, "license": "MIT"},
            {"kind": "library", "area": "data", "python_version": ">=2.1", "needs": ["read"]},
            "auto",
        ),
        ("paid", {"cost": "paid"}, {}, {}, "owner"),
        ("conditional", {"cost": "conditional"}, {}, {}, "owner"),
        ("unknown", {"cost": "unknown"}, {}, {}, "owner"),
        ("unverified", {"evidence": None}, {}, {}, "owner"),
        ("stale", {"evidence": card["evidence"] | {"checked": "2025-01-01"}}, {}, {}, "owner"),
        ("feature", {}, {}, {"needs": ["write"]}, "owner"),
        ("offline", {"offline": False}, {"offline": True}, {}, "blocked"),
        ("network", {"mode": "cloud"}, {"offline": True}, {}, "blocked"),
        ("unverified_offline", {"offline": None}, {"offline": True}, {}, "owner"),
        ("platform", {}, {"platform": "macOS"}, {}, "blocked"),
        ("license", {}, {"license": "BSD"}, {}, "blocked"),
        ("ram", {}, {"ram_mb": 3}, {}, "blocked"),
        ("excluded", {}, {"exclude": [card["id"]]}, {}, "blocked"),
        ("kind", {}, {}, {"kind": "server"}, "blocked"),
        ("area", {}, {}, {"area": "ai"}, "blocked"),
        ("version", {}, {}, {"python_version": "<2"}, "blocked"),
        ("unknown_version", {"version": None}, {}, {"python_version": "<2"}, "owner"),
    ]
    failed = []
    for label, change, req, filters, expected in scenarios:
        with closing(Catalog([card | change])) as c:
            query = {"query": card["name"], **filters}
            result = c.search(**query, requirements=req)
            proposal = planner.plan(c, {"x": query}, req)["roles"]["x"]
            by_id = assessment(c, {"x": {"ids": [card["id"]], **filters}}, req)
            flags = by_id["roles"]["x"]["checks"][card["id"]]
            auto, review = expected == "auto", expected == "owner"
            if (
                bool(result["results"]) != (auto or review)
                or bool(proposal["selected"]) != auto
                or bool(proposal["owner_review"]) != review
                or flags["automatic"] != auto
                or bool(by_id["alternatives"]) != auto
            ):
                failed.append(label)
    other = dict(card, id="test:two", name="FixtureTwo")
    combinations = [
        ("enough", 8, False, True),
        ("total_ram", 7, False, False),
        ("conflict", 8, True, False),
        ("reuse", 4, False, True),
    ]
    for label, total, conflict, expected in combinations:
        req = {"ram_mb": total}
        second = dict(other, conflicts=[card["id"]] if conflict else [])
        roles = {"x": card, "y": card if label == "reuse" else second}
        with closing(Catalog([card, second])) as c:
            plan = planner.plan(c, {r: v["name"] for r, v in roles.items()}, req)
            by_id = assessment(c, {r: {"ids": [v["id"]]} for r, v in roles.items()}, req)
            if plan["complete"] != expected or bool(by_id["alternatives"]) != expected:
                failed.append(label)
    return {"single": len(scenarios), "sets": len(combinations), "failures": failed}


def cycle(full):
    """The owner approval and database below exist only in this test directory."""
    servers = [c for c in full.cards.values() if c["kind"] == "server" and "MCP" in c["name"]]
    builder = "библиотека для создания MCP-сервера на Python"
    exact = full.search("FastMCP")
    source = full.cards["project:iroh"]
    card = {k: v for k, v in source.items() if k in batch.ALLOWED} | {"id": "private:iroh"}
    spec = {"query": "iroh", "kind": "library", "area": "network"}
    with TemporaryDirectory() as folder, closing(Catalog(servers)) as c:
        directory = Path(folder)
        db, approval = directory / "profile.sqlite", directory / "approval"
        writer = batch.Batch(c, db, approval)
        first = c.search(**spec)
        raw = list(c.terms(builder))
        wrong = c.search(builder)
        before = assessment(c, {"transport": spec})["roles"]["transport"]
        token = writer.submit([card])["token"]
        cancelled = writer.submit([card], token)
        resolution = {"token": first["external_search"]["token"], "outcome": "declined"}
        stopped = assessment(c, {"transport": spec | {"resolution": resolution}})["roles"][
            "transport"
        ]
        untouched = not db.exists() and not c.search(**spec)["results"]
        preview = writer.submit([card])
        approval.touch(mode=0o600)
        approval.write_text(preview["token"])
        saved = writer.submit([card], preview["token"])
        replay = writer.submit([card], preview["token"])
        found = c.search(**spec)
        role = assessment(c, {"transport": spec})["roles"]["transport"]
        ids = [row["id"] for row in found["results"]]
        check = {"transport": {"ids": ids, "kind": spec["kind"], "area": spec["area"]}}
        checked = assessment(c, check)["roles"]["transport"]
        return {
            "empty": not first["results"]
            and first["external_search"]["reason"] == "empty"
            and first["external_search"] == before["external_search"],
            "servers_only": bool(servers)
            and bool(raw)
            and all(row["kind"] == "server" for row, _ in raw)
            and not wrong["results"]
            and wrong["external_search"]["reason"] == "wrong_type_or_area",
            "exact": exact["results"][0]["name"] == "FastMCP" and not exact["external_search"],
            "cancelled": untouched
            and cancelled["status"] == "not_authorized"
            and stopped["external_search"]["action"] == "stop",
            "saved_once": preview["rows"][0]["status"] == "new"
            and saved.get("added") == 1
            and replay["status"] == "unchanged"
            and len(list(personal.cards(db))) == 1,
            "same_profile": ids == [card["id"]]
            and len(c.cards) == len(servers) + 1
            and not found["external_search"]
            and not checked["external_search"]
            and not role["external_search"],
            "owner_review": not role["selected"]
            and bool(role["owner_review"])
            and role["owner_review"][0]["card"]["id"] == card["id"]
            and checked["checks"].get(card["id"], {}).get("owner_review") == ["cost_unknown"],
        }


def run():
    digest = hashlib.sha256(TASKS.read_bytes()).hexdigest()
    baseline = json.loads(TASKS.with_name("tasks-1.0.json").read_text())
    if (
        baseline["queries"] != digest
        or baseline["terms"]
        or baseline["metrics"] != metrics(baseline["tasks"])
    ):
        raise ValueError("Invalid 1.0 reference")
    with (
        patch.object(planner, "date", SnapshotDate),
        patch.object(updates, "date", SnapshotDate),
        patch.object(validation, "date", SnapshotDate),
        open_catalog() as catalog,
    ):
        details = []
        rows = []
        for task, reference in zip(cases(), baseline["tasks"], strict=True):
            if (
                reference["names"] != task["names"]
                or reference["split"] != task["split"]
                or len(reference["ranks"]) != len(task["queries"])
            ):
                raise ValueError("Reference and current tasks differ")
            observations = [observe(catalog, task, query) for query in task["queries"]]
            rows.extend(observations)
            details.append(
                {
                    "split": task["split"],
                    "names": task["names"],
                    "ranks": [obs["rank"] for obs in observations],
                }
            )
        current = metrics(details)["test"]
        inputs = ("tasks", "queries", "hit5", "first5", "robust5")
        previous = baseline["metrics"]["test"]
        result = {
            "as_of": SnapshotDate.today().isoformat(),
            "queries": digest,
            "snapshot": snapshot(ROOT),
            "baseline_snapshot": baseline["snapshot"],
            "baseline_test": {k: previous[k] for k in inputs},
            "current_test": {k: current[k] for k in inputs},
            "exact_top1": sum(position(catalog.search(q)["results"], [q]) == 1 for q in EXACT),
            "all": summarize(rows),
            "test": summarize([r for r in rows if r["split"] == "test"]),
            "constraints": constraints(),
            "cycle": cycle(catalog),
        }
        result["passed"] = (
            all(current[key] > previous[key] for key in ("first5", "robust5", "hit5"))
            and result["exact_top1"] == len(EXACT)
            and not result["constraints"]["failures"]
            and not any(
                result["all"][k]
                for k in (
                    "duplicates",
                    "automatic_off_target",
                    "hint_disagreements",
                    "filtered_wrong_type",
                )
            )
            and all(result["cycle"].values())
        )
        return result


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
