"""Recompute the acceptance gate without importing a model runtime."""

import json
from pathlib import Path

EVAL = Path(__file__).resolve().parents[2] / "data/evaluation"


def gate(report, protocol, baselines):
    limits = protocol["gates"]
    references = [r["metrics"]["test"] for r in baselines if r["method"] in {"p0", "rrf"}]
    if len(references) != 2 or [r["seed"] for r in report["runs"]] != protocol["seeds"]:
        raise ValueError("Incomplete comparison")
    return {
        "robust5": all(
            r["test"]["robust5"] > max(b["robust5"] for b in references) for r in report["runs"]
        ),
        "hit5": all(
            r["test"]["hit5"] >= max(b["hit5"] for b in references) for r in report["runs"]
        ),
        "exact": all(r["exact_top1"] == limits["exact_top1"] for r in report["runs"]),
        "constraints": all(
            r["checked"] and r["constraint_violations"] == limits["constraint_violations"]
            for r in report["runs"]
        ),
        "startup": report["startup_s"] <= limits["max_startup_s"],
        "latency": report["p95_ms"] <= limits["max_p95_ms"],
        "memory": report["peak_mib"] <= limits["max_process_mib"],
    }


def decision(report):
    result = gate(
        report,
        json.loads((EVAL / "task-rank-protocol.json").read_text()),
        json.loads((EVAL / "hybrid.json").read_text()),
    )
    return {"gates": result, "eligible": all(result.values())}
