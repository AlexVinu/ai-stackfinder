import json
from pathlib import Path

import pytest

from scripts.pilot.tasks import FOLLOWUP, GROUPS, TASKS, cohort, requirements, valid


@pytest.mark.parametrize(("name", "tasks"), [("pilot", TASKS), ("followup", FOLLOWUP)])
def test_acceptance_replay(name, tasks):
    result = json.loads(
        (Path(__file__).resolve().parents[1] / "data/evaluation" / f"{name}.json").read_text()
    )
    for group, case, _, expected in tasks:
        assert [k for k in GROUPS[group] if valid(group, expected, k)] == [expected]
        trials = [r for r in result["cases"] if r["case"] == case]
        assert len(trials) == 3 and {t["mode"] for t in trials} == {
            "stackfinder",
            "notes",
            "search",
        }
        for trial in trials:
            assert trial["cohort"] == cohort(group, expected)
            assert 1 <= len(trial["attempts"]) <= 2
            for attempt in trial["attempts"]:
                key = attempt["id"].removeprefix("private:")
                assert attempt["passed"] == valid(group, expected, key)
                if trial["mode"] == "stackfinder":
                    assert (
                        key in GROUPS[group]
                        and attempt["id"] not in requirements(group, expected)["exclude"]
                    )
            assert trial["accepted"] == trial["attempts"][-1]["passed"]
    for mode, summary in result["summary"].items():
        rows = [r for r in result["cases"] if r["mode"] == mode]
        assert sum(r["accepted"] for r in rows) == summary["passed"]
        assert sum(r["tokens"] for r in rows) == summary["tokens_total"]
