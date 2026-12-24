"""Bipartite graph: observed exact round trips versus a shared-algorithm heuristic."""

import json
import lzma
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.experiments.collect import candidates, pack, unpack


def graph():
    data = b"AI StackFinder\n" * 256
    encoders = [*candidates(), *candidates(True)]
    decoders = ["raw", "zlib", "gzip", "bz2", "lzma"]
    edges = {key: [] for key in encoders}
    guesses = []
    for key in encoders:
        blob = pack(data, key)
        source = key.split("-")[0]
        for decoder in decoders:
            if source == decoder or {source, decoder} == {"gzip", "zlib"}:
                guesses.append((key, decoder))
            try:
                restored = unpack(blob, decoder + "-0")
            except (OSError, zlib.error, lzma.LZMAError, EOFError):
                continue
            if restored == data:
                edges[key].append(decoder)
    return {
        "pairs": len(encoders) * len(decoders),
        "edges": edges,
        "shared_algorithm_false_positives": [[key, d] for key, d in guesses if d not in edges[key]],
    }


if __name__ == "__main__":
    print(json.dumps(graph(), indent=2))
