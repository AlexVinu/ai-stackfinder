"""Experimental, stand-alone inference for the recorded Python source transfer task only."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.experiments.collect import candidates


def recommend(size, entropy, speed, new=False):
    if not (16384 <= size <= 131072 and 0 <= entropy <= 8 and 0.1 <= speed <= 2048):
        return {"choice": None, "reason": "outside_experiment"}
    artifact = json.loads((ROOT / "data/evaluation/transfer.json").read_text())
    weights = artifact["weights"]
    keys = list(candidates(new))

    def tower(name, values):
        def linear(n, x):
            return x @ np.array(weights[f"{name}.{n}.weight"], dtype="float32").T + np.array(
                weights[f"{name}.{n}.bias"], dtype="float32"
            )

        return linear(2, np.tanh(linear(0, np.array(values, dtype="float32"))))

    q = tower("query", [np.log2(size) / 16, entropy / 8, np.log2(speed) / 10])
    rows = []
    for key in keys:
        codec, level = key.split("-")
        algo = "zlib" if codec == "gzip" else codec
        rows.append([*(int(algo == a) for a in ("raw", "zlib", "bz2", "lzma")), int(level) / 9])
    scores = tower("item", rows) @ q
    a, b = np.argsort(scores)[:2]
    calibration = artifact["calibration"]
    probability = float(np.interp(scores[b] - scores[a], calibration["x"], calibration["y"]))
    return {
        "choice": keys[a] if probability >= 0.8 else None,
        "confidence": probability,
        "reason": "estimated" if probability >= 0.8 else "low_confidence",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int)
    p.add_argument("entropy", type=float)
    p.add_argument("speed", type=float)
    p.add_argument("--new", action="store_true")
    args = p.parse_args()
    print(json.dumps(recommend(args.size, args.entropy, args.speed, args.new)))
