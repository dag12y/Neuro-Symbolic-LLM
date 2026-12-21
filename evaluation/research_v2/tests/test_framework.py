from research_v2.framework import CONTROL, MATRIX, ZERO, configure, evaluate, synthetic


def test_control(runtime, example):
    row, route, good = example
    bad: dict = {"assertions": [], "entities": []}
    assert len({configure(a)["fingerprint"] for a in MATRIX}) == len(MATRIX)
    for name in (CONTROL, ZERO):
        res = evaluate(runtime, row, name, synthetic(route, bad, good))
        assert bool(res["accepted"]) == (name == CONTROL)
        assert res["events"][0]["raw"] == bad and res["events"][0]["errors"]
        assert all(not e["actions"] for e in res["events"])
        assert res["route"] == route
        assert len(res["calls"]) == (3 if name == CONTROL else 2)
