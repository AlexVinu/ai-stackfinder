"""Measure repeatability on one host. Never rank mixed workloads or missing results."""

import argparse
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve()
VALIDATORS = ("pydantic", "jsonschema")
SEARCH = ("p0", "bm25", "e5", "rrf")
ROUNDS = 3
BATCHES = 30


def workload():
    """Each batch contains 128 valid and 128 invalid decoded JSON objects."""
    for i in range(128):
        job = {"name": f"job-{i}", "workers": i % 8 + 1, "local": bool(i % 2)}
        yield job, True
        bad = [
            {**job, "workers": 0},
            {**job, "workers": 9},
            {**job, "workers": True},
            {**job, "workers": "1"},
            {**job, "local": 1},
            {**job, "name": ""},
            {**job, "extra": None},
            {"workers": 1, "local": True},
        ]
        yield bad[i % len(bad)], False


def validator(method):
    if method == "pydantic":
        from pydantic import BaseModel, ConfigDict, Field, ValidationError

        class Job(BaseModel):
            model_config = ConfigDict(strict=True, extra="forbid")
            name: str = Field(min_length=1)
            workers: int = Field(ge=1, le=8)
            local: bool

        def valid(job):
            try:
                Job.model_validate(job)
            except ValidationError:
                return False
            return True

        return valid
    from jsonschema import Draft202012Validator

    schema = {
        "type": "object",
        "required": ["name", "workers", "local"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "workers": {"type": "integer", "minimum": 1, "maximum": 8},
            "local": {"type": "boolean"},
        },
    }
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema).is_valid


def validate_jobs(method):
    jobs = list(workload())
    start = time.perf_counter()
    valid = validator(method)
    startup = time.perf_counter() - start
    expected = [ok for _, ok in jobs]
    actual = [valid(job) for job, _ in jobs]
    latency = []
    for _ in range(BATCHES):
        start = time.perf_counter()
        answers = [valid(job) for job, _ in jobs]
        latency.append((time.perf_counter() - start) * 1000)
        if answers != actual:
            raise ValueError("Non-deterministic answers")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "method": method,
        "version": version(method),
        "queries": hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest(),
        "runtime": [
            platform.system(),
            platform.release(),
            platform.machine(),
            platform.python_version(),
        ],
        "quality": {
            "cases": len(jobs),
            "correct": sum(a == b for a, b in zip(actual, expected, strict=True)),
        },
        "startup_s": round(startup, 4),
        "median_ms": round(statistics.median(latency), 3),
        "p95_ms": round(sorted(latency)[int(len(latency) * 0.95)], 3),
        "peak_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
    }


def summarize(runs, methods):
    results = {}
    for method in methods:
        trials = [r for r in runs if r["method"] == method]
        if len(trials) != ROUNDS:
            raise ValueError("Incomplete comparison")
        stats = ("startup_s", "median_ms", "p95_ms", "peak_mib")
        if any(r.get("encoded", 0) for r in trials):
            raise ValueError("Prepare the same warm index before measuring")
        for r in trials:
            if any(r.get(k) != runs[0].get(k) for k in ("runtime", "queries", "snapshot")):
                raise ValueError("Incomparable workload, runtime or snapshot")
            if {k: v for k, v in r.items() if k not in stats} != {
                k: v for k, v in trials[0].items() if k not in stats
            }:
                raise ValueError("Quality, software version or configuration changed across runs")
        first = trials[0]
        if method in VALIDATORS:
            quality = first["quality"]
            if quality["correct"] != quality["cases"]:
                raise ValueError("Incorrect validation. Do not compare latency")
            info = {"version": first["version"], "quality": quality}
        else:
            info = {
                "quality": {**first["metrics"]["test"], "exact_top1": first["exact_top1"]},
                "requests": len(first["exact"]) + sum(map(len, first["positions"])),
            }
            if "model" in first:
                info.update(model=first["model"], versions=first["versions"])
        results[method] = {**info, **{k: [r[k] for r in trials] for k in stats}}
    return {
        "queries": runs[0]["queries"],
        "runtime": runs[0]["runtime"],
        **({"snapshot": runs[0]["snapshot"]} if methods == SEARCH else {"batches": BATCHES}),
        "results": results,
    }


def measure(args):
    methods = SEARCH if args.task == "retrieval" else VALIDATORS
    runs = []
    for i in range(ROUNDS):
        for method in methods if i % 2 == 0 else reversed(methods):
            if methods == SEARCH:
                worker = [
                    HERE.with_name("hybrid.py"),
                    method,
                    "--model",
                    args.model,
                    "--cache",
                    args.cache,
                ]
            else:
                worker = [HERE, "--worker", method]
            raw = subprocess.check_output([sys.executable, *worker], text=True)
            runs.append(json.loads(raw))
    source = hashlib.sha256()
    for path in [
        HERE,
        HERE.with_name("hybrid.py"),
        *sorted((HERE.parents[2] / "ai_stackfinder").glob("*.py")),
    ]:
        source.update(path.name.encode())
        source.update(path.read_bytes())
    return {"cpu": args.cpu, "code": source.hexdigest(), **summarize(runs, methods)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("validators", "retrieval"), nargs="?")
    p.add_argument("--cpu", help="Local CPU model for this run")
    p.add_argument("--model", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--worker", choices=VALIDATORS, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        report = validate_jobs(args.worker)
    else:
        if not args.cpu or not args.task:
            p.error("Supply task and CPU model")
        if args.task == "retrieval" and not (args.model and args.cache):
            p.error("Supply --model and a prepared --cache")
        report = measure(args)
    print(json.dumps(report, indent=2))
