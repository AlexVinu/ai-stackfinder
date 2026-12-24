"""Reproducible small multi-role instances with asymmetric conflicts and shared RAM."""

import random
import sys
from datetime import date
from pathlib import Path
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ai_stackfinder.planner import Requirements, assemble
from ai_stackfinder.stacks import cp_sat, validate_selection


def cases():
    rng = random.Random(582)
    for count in range(2, 7):
        for _ in range(10):
            cards = [
                {
                    "id": str(i),
                    "ram_mb": rng.randint(2, 16),
                    "cost": "free",
                    "evidence": {
                        "conditions": "fixture",
                        "limitations": "fixture",
                        "source": "https://example.org",
                        "checked": date.today().isoformat(),
                    },
                    "conflicts": [str(j) for j in range(i) if rng.random() < 0.2],
                }
                for i in range(4 * count)
            ]
            yield (
                {str(i): cards[4 * i : 4 * i + 4] for i in range(count)},
                Requirements(ram_mb=count * 5),
            )


def main():
    for name in ("rules", "cp-sat"):
        cover = []
        times = []
        for options, req in cases():
            start = perf_counter()
            if name == "rules":
                result, _ = assemble(options, req.ram_mb)
            else:
                result = cp_sat(options, req)
            times.append((perf_counter() - start) * 1000)
            validate_selection(options, result, req)
            cover.append(len(result))
        print(name, len(cover), sum(cover), round(median(times), 4), "ms")
        if name == "rules":
            reference = cover
        else:
            print("different coverage", sum(a != b for a, b in zip(reference, cover, strict=True)))


if __name__ == "__main__":
    main()
