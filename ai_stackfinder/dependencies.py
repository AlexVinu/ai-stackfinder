"""Experimental next-PyPI-dependency ranking. No network, imports or installs."""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

MODEL = Path(__file__).parent / "resources/model"
FEATURES = (
    "popularity",
    "max_cosine",
    "cosine_sum",
    "shared_context",
    "max_confidence",
    "max_lift",
    "joint_support",
    "context_size",
)
POOL = 100


def normalize(package: str) -> str:
    if (
        not isinstance(package, str)
        or len(package) > 160
        or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", package)
    ):
        raise ValueError("Expected a bare Python package name")
    return re.sub("[-_.]+", "-", package.lower())


def counts(projects):
    """The graph contains observed unordered co-occurrences, not dependency edges."""
    totals = Counter()
    pairs = {}
    for packages in projects:
        totals.update(packages)
        for package in packages:
            pairs.setdefault(package, Counter()).update(packages)
    for p, row in pairs.items():
        del row[p]
    return dict(totals), {k: dict(v) for k, v in pairs.items()}


def retrieve(known, freq, graph, popular):
    """Combine content-independent collaborative candidates and a popularity backstop."""
    context = sorted(set(known) & freq.keys())
    if not context:
        return {}
    shared = {}
    for base in context:
        for cand, co in graph[base].items():
            if cand not in known:
                shared.setdefault(cand, []).append((co, freq[base]))
    cosine = {}
    for name, edges in shared.items():
        cosine[name] = sum(v / math.sqrt(freq[name] * f) for v, f in edges)
    shortlist = sorted(cosine, key=lambda x: (-cosine[x], x))[:POOL]
    shortlist += [p for p in popular if p not in known][:40]
    result = {}
    for name in dict.fromkeys(shortlist):
        n = freq[name]
        edges = shared.get(name, ())
        score = cosine.get(name, 0)
        result[name] = (
            math.log1p(n) / 8,
            max((v / math.sqrt(n * f) for v, f in edges), default=0),
            math.log1p(score),
            len(edges) / len(context),
            max((v / f for v, f in edges), default=0),
            max((v / (n * f) for v, f in edges), default=0),
            math.log1p(sum(v for v, _ in edges)) / 9,
            math.log1p(len(context)) / 4,
        )
    return result


def predict(x, weights):
    """Portable MLP inference. The output is a relative score, not a probability."""
    hidden = [
        math.tanh(b + sum(a * v for a, v in zip(x, row, strict=True)))
        for row, b in zip(weights["hidden"], weights["bias"], strict=True)
    ]
    return sum(h * w for h, w in zip(hidden, weights["out"], strict=True))


@lru_cache(maxsize=1)
def assets():
    with gzip.open(MODEL / "graph.json.gz", "rt", encoding="utf-8") as f:
        graph = json.load(f)
    weights = json.loads((MODEL / "ranker.json").read_text(encoding="utf-8"))
    if weights["features"] != list(FEATURES):
        raise ValueError("Unexpected feature schema")
    return graph["frequency"], graph["links"], weights


def suggest(packages: list[str], limit: int = 5):
    if not isinstance(packages, list) or not 1 <= len(packages) <= 64:
        raise ValueError("Provide 1 to 64 package names")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("limit must be 1..20")
    freq, graph, net = assets()
    known = {normalize(x) for x in packages}
    pool = retrieve(known, freq, graph, sorted(freq, key=lambda p: (-freq[p], p)))
    ranked = sorted(
        ((predict(x, net), name) for name, x in pool.items()), key=lambda t: (-t[0], t[1])
    )
    return {
        "scope": "Historical Python co-use only. Check availability, maintenance, "
        "cost and compatibility independently. Never auto-install.",
        "snapshot": net["snapshot"],
        "unknown": sorted(known - freq.keys()),
        "candidates": [
            {
                "package": p,
                "relative_score": round(value, 5),
                "co_used_with": sorted(x for x in known if p in graph.get(x, {})),
            }
            for value, p in ranked[:limit]
        ],
    }
