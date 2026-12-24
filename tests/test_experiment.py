import json
from pathlib import Path

import pytest

from scripts.experiments.collect import BANDWIDTH, candidates, loss
from scripts.experiments.compatibility import graph
from scripts.experiments.portable import recommend

DATA = Path(__file__).resolve().parents[1] / "data/evaluation"


def test_replay_measurements():
    rows = list(map(json.loads, (DATA / "choices.jsonl").read_text().splitlines()))
    assert len({r["project"] for r in rows}) == len(rows) == len({r["sha256"] for r in rows}) == 55
    assert not set(candidates()) & set(candidates(True))
    for row in rows:
        obs = row["observations"]
        assert all(m["restored"] for m in obs.values())
        if row["split"] != "test":
            assert not set(obs) & set(candidates(True))
        for task in row["choices"]:
            speed = task["mib_s"]
            times = {k: loss(obs[k], speed) for k in candidates(task["pool"] == "new")}
            assert times[task["selected"]] == min(times.values())
            assert task["time_ms"] == pytest.approx(min(times.values()), abs=1e-8)


def test_graph_and_abstention():
    report = json.loads((DATA / "ranking.json").read_text())
    assert graph() == report["compatibility"]
    assert recommend(0, 0, 1)["choice"] is None
    samples = list(map(json.loads, (DATA / "choices.jsonl").read_text().splitlines()))
    for pool in ["known", "new"]:
        predicted = []
        for row in samples:
            if row["split"] == "test":
                for speed in BANDWIDTH:
                    predicted.append(
                        recommend(row["bytes"], row["entropy"], speed, pool == "new")["choice"]
                    )
        assert predicted.count(None) == report[pool]["exact_selective"]["abstained"]
        assert set(predicted) - {None} <= set(candidates(pool == "new"))
