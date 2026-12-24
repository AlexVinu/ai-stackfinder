"""Reproducible, group-separated evaluation of a narrow choice task. No production model."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostRanker
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.experiments.collect import BANDWIDTH, candidates, loss
from scripts.experiments.compatibility import graph

SEED = 1037
DATA = ROOT / "data/evaluation"


def features(row, task, key):
    name, level = key.split("-")
    # gzip and zlib use the same compression algorithm with different wrappers.
    algo = "zlib" if name == "gzip" else name
    return [
        np.log2(row["bytes"]) / 16,
        row["entropy"] / 8,
        np.log2(task["mib_s"]) / 10,
        *(float(algo == a) for a in ("raw", "zlib", "bz2", "lzma")),
        int(level) / 9,
    ]


def samples(rows, split, pool="known"):
    keys = list(candidates(pool == "new"))
    x, y, projects = [], [], []
    for row in rows:
        if row["split"] != split:
            continue
        for task in row["choices"]:
            if task["pool"] != pool:
                continue
            x.append([features(row, task, k) for k in keys])
            times = np.array([loss(row["observations"][k], task["mib_s"]) for k in keys])
            y.append(np.log(times / times.min()))
            projects.append(row["project"])
    return np.array(x, dtype="float32"), np.array(y, dtype="float32"), projects, keys


class Towers(nn.Module):
    """Learn query-specific priorities and candidate properties in a shared latent space."""

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 8))
        self.item = nn.Sequential(nn.Linear(5, 24), nn.Tanh(), nn.Linear(24, 8))

    def forward(self, x):
        return (self.query(x[..., :3]) * self.item(x[..., 3:])).sum(-1)


class Reranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit(model_type, x, y, device):
    torch.manual_seed(SEED)
    model = model_type().to(device)
    inputs = torch.from_numpy(x).to(device)
    target = torch.from_numpy(y).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.02, foreach=False)
    if device == "mps":
        torch.mps.synchronize()
    start = time.perf_counter()
    for _ in range(500):
        scores = model(inputs)
        # Regress within-task log regret and match a soft distribution over all observations.
        objective = nn.functional.smooth_l1_loss(scores, target)
        objective -= (
            0.1
            * (torch.softmax(-target * 10, dim=-1) * torch.log_softmax(-scores * 10, dim=-1))
            .sum(-1)
            .mean()
        )
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    if device == "mps":
        torch.mps.synchronize()
    seconds = time.perf_counter() - start

    @torch.no_grad()
    def predict(batch):
        return model(torch.from_numpy(batch).to(device)).cpu().numpy()

    if model_type is Towers and device == "cpu":
        predict.weights = {k: v.detach().numpy().tolist() for k, v in model.state_dict().items()}
    return predict, round(seconds, 4)


def resolve(scores, y):
    idx = scores.argmin(axis=1)
    return y[np.arange(len(y)), idx]


def metrics(regret, mask=None):
    if mask is not None:
        regret = regret[mask]
    if not len(regret):
        return {"n": 0}
    return {
        "n": len(regret),
        "exact": round(float((regret == 0).mean()), 4),
        "within10": round(float((regret <= np.log(1.1)).mean()), 4),
        "median_excess": round(float(np.expm1(np.median(regret))), 5),
        "mean_log": round(float(regret.mean()), 5),
    }


def margin(scores):
    ordered = np.sort(scores, axis=1)
    return ordered[:, 1] - ordered[:, 0]


def interval(reference, other):
    diff = (
        ((reference <= np.log(1.1)).astype(float) - (other <= np.log(1.1)).astype(float))
        .reshape(-1, len(BANDWIDTH))
        .mean(axis=1)
    )
    boot = np.random.default_rng(SEED).choice(diff, (5000, len(diff))).mean(axis=1)
    return np.quantile(boot, [0.025, 0.975]).round(4).tolist()


def train(rows):
    x, y, _, keys = samples(rows, "train")
    flat = x.reshape(-1, x.shape[-1])
    models = {}
    elapsed = {}
    for name, cls, device in [
        ("towers", Towers, "cpu"),
        ("reranker", Reranker, "cpu"),
        ("towers_mps", Towers, "mps"),
    ]:
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        models[name], elapsed[name] = fit(cls, x, y, device)
    ridge = Ridge(alpha=1).fit(flat, y.ravel())
    trees = ExtraTreesRegressor(n_estimators=80, random_state=SEED, n_jobs=1).fit(flat, y.ravel())
    cat = CatBoostRanker(
        loss_function="QueryRMSE",
        iterations=140,
        depth=5,
        learning_rate=0.1,
        verbose=False,
        allow_writing_files=False,
        random_seed=SEED,
        thread_count=1,
    )
    cat.fit(flat, y.ravel(), group_id=np.repeat(np.arange(len(y)), len(keys)))
    for name, model in [("ridge", ridge), ("trees", trees), ("catboost", cat)]:
        models[name] = lambda batch, m=model: np.asarray(m.predict(batch.reshape(-1, 8))).reshape(
            batch.shape[:2]
        )
    return models, elapsed, Counter(keys[i] for i in y.argmin(axis=1))


def decision(scores, calibrator):
    confidence = calibrator.predict(margin(scores))
    return np.where(confidence >= 0.8, scores.argmin(axis=1), -1), confidence


def evaluate(rows, export=None):
    torch.set_num_threads(1)
    models, times, popularity = train(rows)
    vx, vy, _, _ = samples(rows, "validation")
    vs = models["towers"](vx)
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        margin(vs), resolve(vs, vy) <= np.log(1.1)
    )
    exact = IsotonicRegression(out_of_bounds="clip").fit(margin(vs), resolve(vs, vy) == 0)
    if export:
        export.write_text(
            json.dumps(
                {
                    "weights": models["towers"].weights,
                    "calibration": {
                        "x": exact.X_thresholds_.tolist(),
                        "y": exact.y_thresholds_.tolist(),
                    },
                },
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
    result = {
        "seed": SEED,
        "times_s": times,
        "training_wins": dict(popularity),
        "compatibility": graph(),
    }
    for pool in ("known", "new"):
        x, y, projects, keys = samples(rows, "test", pool)

        def rule(speed, pool=pool):
            if pool == "known":
                return (
                    "lzma-6"
                    if speed < 1
                    else "zlib-6"
                    if speed < 10
                    else "zlib-1"
                    if speed < 100
                    else "raw-0"
                )
            return "lzma-5" if speed < 1 else "gzip-6" if speed < 10 else "gzip-1"

        guesses = np.array([keys.index(rule(BANDWIDTH[i % len(BANDWIDTH)])) for i in range(len(x))])
        errors = {"rule": y[np.arange(len(y)), guesses]}
        if pool == "known":
            errors["popular"] = y[:, keys.index(popularity.most_common(1)[0][0])]
            training = samples(rows, "train")[1].reshape(-1, len(BANDWIDTH), len(keys))
            per_speed = training.mean(axis=0).argmin(axis=1)
            errors["speed_lookup"] = y[
                np.arange(len(y)), np.tile(per_speed, len(y) // len(BANDWIDTH))
            ]
        for name, model in models.items():
            errors[name] = resolve(model(x), y)
        rare = np.array(
            [popularity[keys[i]] < sum(popularity.values()) * 0.1 for i in y.argmin(axis=1)]
        )
        report = {name: metrics(values) for name, values in errors.items()}
        for name in ("llm_choices", "llm_single", "llm_forced"):
            llm = {
                r["project"]: r[pool]
                for r in map(json.loads, (DATA / (name + ".jsonl")).read_text().splitlines())
            }
            labels = [llm[p][i % len(BANDWIDTH)] for i, p in enumerate(projects)]
            values = [y[i, keys.index(k)] for i, k in enumerate(labels) if k in keys]
            report[name] = metrics(np.array(values)) | {"abstained": len(labels) - len(values)}
        report["rare"] = {name: metrics(values, rare) for name, values in errors.items()}
        report["paired_95"] = {
            name: interval(errors["towers"], values)
            for name, values in errors.items()
            if name != "towers"
        }
        choices, confidence = decision(models["towers"](x), calibrator)
        report["selective"] = metrics(errors["towers"], choices >= 0) | {
            "abstained": int(sum(choices < 0)),
            "brier": round(
                float(np.mean((confidence - (errors["towers"] <= np.log(1.1))) ** 2)), 5
            ),
        }
        precise, prob = decision(models["towers"](x), exact)
        report["exact_selective"] = metrics(errors["towers"], precise >= 0) | {
            "abstained": int(sum(precise < 0)),
            "brier": round(float(np.mean((prob - (errors["towers"] == 0)) ** 2)), 5),
        }
        result[pool] = report
    return result


if __name__ == "__main__":
    rows = list(map(json.loads, (DATA / "choices.jsonl").read_text().splitlines()))
    export = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    print(json.dumps(evaluate(rows, export), indent=2, sort_keys=True))
