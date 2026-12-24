"""Generate blind baseline selections using an existing local model. No raw sources."""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ai_stackfinder.brief import mlx_adapter
from scripts.experiments.collect import BANDWIDTH, candidates


def predict(llm, row, new):
    pool = list(candidates(new))
    prompt = f"""Select lossless compression options to minimize encoding time + transfer time + decoding time for Python source text of {row["bytes"]} bytes with byte entropy {row["entropy"]:.2f} on an Apple Silicon CPU.
Each choice is format-level. raw-0 means no compression. Use only these choices: {json.dumps(pool)}.
Speeds in MiB/s, in order: {json.dumps(BANDWIDTH)}.
Output only a JSON array with exactly eight strings, one option per speed. Do not output reasoning, comments or code fences."""
    raw = llm(prompt).strip()
    if raw.startswith("```json") and raw.endswith("```"):
        raw = raw[7:-3].strip()
    try:
        labels = json.loads(raw)
    except ValueError:
        labels = []
    if not isinstance(labels, list) or len(labels) != len(BANDWIDTH):
        return [None] * len(BANDWIDTH)
    return [s if s in pool else None for s in labels]


def single(llm, row, new):
    pool = list(candidates(new))
    labels = []
    for bandwidth in BANDWIDTH:
        random.Random(f"{bandwidth}-{row['project']}").shuffle(pool)
        options = " ".join(f"{i}={key}" for i, key in enumerate(pool))
        prompt = f"""Python source, {row["bytes"]} bytes, byte entropy {row["entropy"]:.2f}. Choose one compression format-level minimizing CPU encoding + transfer at {bandwidth} MiB/s + CPU decoding on Apple Silicon. raw means no compression. Options: {options}. Answer one digit only."""
        answer = llm(prompt).strip()
        labels.append(
            pool[int(answer)] if answer in list("0123456789") and int(answer) < len(pool) else None
        )
    return labels


def forced_digit(directory):
    """Choose the most likely valid single digit from the local model."""
    import mlx.core as mx
    from mlx_lm import load

    directory = directory.resolve(strict=True)
    model, tokenizer = load(
        str(directory), tokenizer_config={"trust_remote_code": False}, trust_remote_code=False
    )
    digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    if not all(len(d) == 1 for d in digits):
        raise ValueError("This tokenizer requires multi-token scoring")

    def score(prompt):
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        logits = model(mx.array([tokens]))[0, -1]
        count = 10 if "9=" in prompt else 8
        ids = mx.array([d[0] for d in digits[:count]])
        return str(mx.argmax(logits[ids]).item())

    return score


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--single", action="store_true")
    p.add_argument("--forced", action="store_true")
    args = p.parse_args()
    llm = (
        forced_digit(args.model)
        if args.forced
        else mlx_adapter(args.model, max_tokens=5 if args.single else 900)
    )
    method = single if args.single or args.forced else predict
    with args.out.open("x", encoding="utf-8") as file:
        for line in (ROOT / "data/evaluation/choices.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["split"] != "test":
                continue
            data = {
                "project": row["project"],
                "known": method(llm, row, False),
                "new": method(llm, row, True),
            }
            print(json.dumps(data), file=file, flush=True)
