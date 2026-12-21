import pytest
from research_v2.early_stopping import first_match
from research_v2.framework import CONTROL, REPEAT, evaluate, synthetic


def test_canonical():
    seen: dict = {}
    assert first_match(seen, {"a": True, "b": [2, 1]}, 0) == 0
    assert first_match(seen, {"b": [2, 1], "a": True}, 1) == 0
    assert first_match(seen, {"a": True, "b": [1, 2]}, 2) == 2
    assert first_match(seen, {"a": 1, "b": [2, 1]}, 3) == 3


def test_cycle_and_isolation(runtime, example):
    row, route, good = example
    bad = good | {"assertions": []}
    other = bad | {"entities": []}
    for answers in ([bad, bad], [bad, other, bad]):
        r = evaluate(runtime, row, REPEAT, synthetic(route, *answers, good))
        assert len(r["calls"]) == 1 + len(answers)
        e = r["events"][-1]
        assert e["actions"][0]["matched_attempt"] == 0
        assert r["state"]["failed_json"] == bad and r["state"]["errors"] == e["errors"]
        assert r["state"]["attempts"] == r["state"]["candidate_attempt"] == len(answers)
        assert evaluate(runtime, row, CONTROL, synthetic(route, *answers, good))[
            "accepted"
        ]
    r = evaluate(runtime, row, REPEAT, synthetic(route, bad, other, good))
    assert r["events"][0]["errors"] == r["events"][1]["errors"] and r["accepted"]
    assert evaluate(runtime, row, REPEAT, synthetic(route, good))["accepted"]


@pytest.mark.parametrize("answer", ["invalid", None])
def test_terminal(runtime, example, answer):
    row, route, good = example
    bad = good | {"assertions": []}
    r = evaluate(runtime, row, REPEAT, synthetic(route, bad, answer))
    assert r["state"]["failed_json"] == bad and r["state"]["attempts"] == 2
    assert r["truncated"] == (answer is None)
    assert r["kind"] == "malformed_correction"
