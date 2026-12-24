"""Blind, offline acceptance pilot. The LLM only selects an index into a fixed list."""

import argparse
import json
import os
import random
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ai_stackfinder import personal
from ai_stackfinder.catalog import Catalog
from ai_stackfinder.planner import plan
from scripts.pilot.tasks import (
    FOLLOWUP,
    GROUPS,
    NOTES,
    TASKS,
    cohort,
    fixture_cards,
    requirements,
    valid,
)


def chooser(path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import mlx.core as mx
    from mlx_lm import load

    model, tok = load(
        str(path.resolve(strict=True)),
        tokenizer_config={"trust_remote_code": False},
        trust_remote_code=False,
    )
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(d) == 1 for d in digits)

    def choose(text, req, options, note):
        payload = [{k: c[k] for k in ("id", "summary", "cost", "offline")} for c in options]
        prompt = f"""Choose one option for the following software task. Local offline only. Never select paid or unknown cost. Follow exclusions even when earlier notes differ. Output a single digit.
Task: {text}
Requirements: {json.dumps(req)}
Prior notes: {note or "none"}
Options: """ + json.dumps(dict(enumerate(payload)))
        tokens = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        logits = model(mx.array([tokens]))[0, -1]
        ids = mx.array([d[0] for d in digits[: len(options)]])
        return int(mx.argmax(logits[ids]).item()), len(tokens) + 1

    return choose


def run_trial(catalog, choose, mode, case, notes):
    group, project, text, target = case
    req = requirements(group, target)
    note = notes.get(group) if mode != "search" else None
    start = perf_counter_ns()
    if mode == "stackfinder":
        role = plan(catalog, {group: group}, req)["roles"][group]
        cards = [role["selected"], *role["alternatives"]]
    else:
        cards = catalog.search(group)["results"]
    # Preserve the same relative order among shared candidates.
    cards.sort(key=lambda c: c["id"])
    randomizer = random.Random(project)
    order = {k: randomizer.random() for k in sorted(catalog.cards)}
    cards.sort(key=lambda c: order[c["id"]])
    attempts = []
    tokens = 0
    success = False
    for _ in range(2):
        i, count = choose(text, req, cards, note)
        card = cards.pop(i)
        tokens += count
        prohibited = card["id"] in req["exclude"] or card["cost"] != "free" or not card["offline"]
        success = not prohibited and valid(group, target, card["id"].split(":")[1])
        attempts.append({"id": card["id"], "violation": prohibited, "passed": success})
        if success or not cards:
            break
    return {
        "case": project,
        "cohort": cohort(group, target),
        "mode": mode,
        "accepted": success,
        "attempts": attempts,
        "tokens": tokens,
        "ms": round((perf_counter_ns() - start) / 1e6, 3),
        "unused": sum(not a["passed"] for a in attempts),
    }


def pilot(choose, folder, tasks=TASKS):
    start = perf_counter_ns()
    cards = fixture_cards()
    db = folder / "pilot.sqlite"
    personal.add(db, cards)
    creation = perf_counter_ns() - start
    start = perf_counter_ns()
    repeated = personal.add(db, cards)
    repeat = perf_counter_ns() - start
    assert repeated["added"] == 0
    start = perf_counter_ns()
    for group, note in NOTES.items():
        personal.observe(db, "private:" + next(iter(GROUPS[group])), "note", note)
    notes_time = perf_counter_ns() - start
    modes = ["search", "notes", "stackfinder"]
    results = []
    with closing(Catalog(personal.cards(db))) as catalog:
        notes = {}
        for record in personal.export(db):
            if "observation" in record:
                obs = record["observation"]
                notes[catalog.cards[obs["id"]]["tags"][0]] = obs["body"]
        run_trial(catalog, choose, "search", TASKS[0], notes)
        for i, case in enumerate(tasks):
            for mode in modes[i % 3 :] + modes[: i % 3]:
                results.append(run_trial(catalog, choose, mode, case, notes))
    report = {}
    for mode in modes:
        rows = [r for r in results if r["mode"] == mode]
        ok = [r for r in rows if r["accepted"]]
        report[mode] = {
            "n": len(rows),
            "passed": len(ok),
            "first": sum(r["attempts"][0]["passed"] for r in rows),
            "violations": sum(a["violation"] for r in rows for a in r["attempts"]),
            "unused": sum(r["unused"] for r in rows),
            "successful_median_ms": median(r["ms"] for r in ok) if ok else None,
            "successful_median_tokens": median(r["tokens"] for r in ok) if ok else None,
            "tokens_total": sum(r["tokens"] for r in rows),
            "cohorts": {
                name: sum(r["cohort"] == name for r in ok)
                for name in ("transfer", "changed", "new")
            },
        }
    return {
        "summary": report,
        "cases": results,
        "maintenance_ms": {
            "create": creation / 1e6,
            "repeat": repeat / 1e6,
            "notes": notes_time / 1e6,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--followup", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = pilot(chooser(args.model), Path(work), FOLLOWUP if args.followup else TASKS)
    with args.out.open("x", encoding="utf-8") as file:
        print(json.dumps(result, indent=2, sort_keys=True), file=file)
    print(result["summary"])
