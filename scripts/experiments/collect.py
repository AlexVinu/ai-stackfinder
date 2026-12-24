"""Measure lossless round trips on public, locked package sources without importing them."""

import argparse
import bz2
import gzip
import hashlib
import json
import lzma
import random
import zlib
from collections import Counter
from importlib.metadata import distribution
from math import log2
from pathlib import Path
from statistics import median
from time import perf_counter_ns

SPLITS = {
    "train": "PyJWT PyYAML Pygments RapidFuzz anyio attrs beartype cachetools cffi click cyclopts dnspython docstring-parser email-validator fastmcp-slim griffelib h11 hypothesis idna joserfc jsonschema markdown-it-py numpy packaging platformdirs pluggy pycparser pydantic rich sortedcontainers starlette uvicorn",
    "validation": "typing-extensions python-multipart referencing truststore aiofile pyperclip",
    "test": "caio exceptiongroup jsonref jsonschema-path mcp mdurl openapi-pydantic opentelemetry-api pathable pydantic-settings pytest python-dotenv setuptools sse-starlette typing-inspection watchfiles websockets",
}
LEVELS = {"raw": [0], "zlib": [1, 6, 9], "bz2": [1, 6, 9], "lzma": [0, 3, 6]}
UNSEEN = {"gzip": [1, 6, 9], "zlib": [4, 8], "lzma": [1, 5], "bz2": [5]}
BANDWIDTH = [0.1, 0.5, 2, 8, 32, 128, 512, 2048]


def candidates(extra=False):
    for codec, levels in (UNSEEN if extra else LEVELS).items():
        for level in levels:
            yield f"{codec}-{level}"


def pack(data, key):
    codec, level = key.split("-")
    n = int(level)
    match codec:
        case "raw":
            return data
        case "zlib":
            return zlib.compress(data, n)
        case "gzip":
            return gzip.compress(data, compresslevel=n, mtime=0)
        case "bz2":
            return bz2.compress(data, n)
        case "lzma":
            return lzma.compress(data, preset=n)
        case _:
            raise ValueError("Unknown format")


def unpack(data, key):
    codec = key.split("-")[0]
    if codec == "raw":
        return data
    return {"zlib": zlib, "gzip": gzip, "bz2": bz2, "lzma": lzma}[codec].decompress(data)


def payload(name):
    dist = distribution(name)
    data = bytearray()
    for path in sorted(dist.files or [], key=str):
        if path.suffix == ".py" and ".." not in path.parts and not path.is_absolute():
            data.extend(path.read_binary())
            if len(data) >= 131072:
                break
    if not data:
        raise ValueError(name)
    return bytes(data[:131072]), dist.version


def measure(data, key):
    packed = pack(data, key)
    assert unpack(packed, key) == data
    times = []
    for _ in range(7):
        start = perf_counter_ns()
        packed = pack(data, key)
        mid = perf_counter_ns()
        restored = unpack(packed, key)
        end = perf_counter_ns()
        if restored != data:
            raise ValueError("Round trip failed")
        times.append((mid - start, end - mid))
    return {
        "bytes": len(packed),
        "encode_ns": median(t[0] for t in times),
        "decode_ns": median(t[1] for t in times),
        "restored": True,
    }


def loss(stats, speed):
    return (stats["encode_ns"] + stats["decode_ns"]) / 1e6 + 1000 * stats["bytes"] / (speed * 2**20)


def collect():
    rng = random.Random(437)
    seen = set()
    for split, names in SPLITS.items():
        for name in names.split():
            data, version = payload(name)
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                raise ValueError("Duplicate payload")
            seen.add(digest)
            prob = [n / len(data) for n in Counter(data).values()]
            keys = list(candidates())
            if split == "test":
                keys.extend(candidates(True))
            rng.shuffle(keys)
            results = {key: measure(data, key) for key in keys}
            row = {
                "project": name,
                "version": version,
                "sha256": digest,
                "split": split,
                "bytes": len(data),
                "entropy": round(-sum(p * log2(p) for p in prob), 6),
                "observations": results,
                "origin": {
                    "observations": "measured",
                    "requirements": "synthetic",
                    "expert": False,
                },
                "objective": "minimize encode + transfer + decode after byte-exact restoration",
                "choices": [],
            }
            for pool in ["known", "new"] if split == "test" else ["known"]:
                available = list(candidates(pool == "new"))
                for speed in BANDWIDTH:
                    winner = min(available, key=lambda key: loss(results[key], speed))
                    row["choices"].append(
                        {
                            "mib_s": speed,
                            "pool": pool,
                            "selected": winner,
                            "time_ms": round(loss(results[winner], speed), 8),
                        }
                    )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x", encoding="utf-8") as file:
        for record in collect():
            print(json.dumps(record, sort_keys=True, separators=(",", ":")), file=file, flush=True)
