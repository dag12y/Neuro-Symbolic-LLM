import json
from copy import deepcopy

import pytest
from research_v2.framework import (
    COMBINED,
    CONTROL,
    MATRIX,
    UPSTREAM,
    ZERO,
    evaluate,
    synthetic,
)


def test_compose(runtime, example):
    row, route, good = example
    row["source_text"] = "Rain  fell."
    first = deepcopy(good)
    first["assertions"][0]["arguments"][0]["role"] = "action"
    second = deepcopy(good)
    second["entities"][0]["entity_type"] = "Entity"
    requests = []
    send = synthetic(route, first, second, good)

    def provide(i, request):
        requests.append(request)
        return send(i, request)

    res = evaluate(runtime, row, COMBINED, provide)
    assert len(requests) == 4 and res["accepted"]
    assert [[a["strategy"] for a in e["actions"]] for e in res["events"]] == [
        ["quote", "role"],
        ["quote", "type"],
        ["quote"],
    ]
    for i in range(2):
        e = res["events"][i]
        prompt = requests[i + 2]["prompt"]
        assert e["original_errors"] != e["errors"] and e["errors"][0] in prompt
        assert prompt.endswith(json.dumps(e["candidate"], indent=2))
    assert res["events"][2]["actions"][0]["resolved"]
    assert (
        sum(
            x["kind"] == "model_correction"
            for x in res["accepted"]["provenance"]["repairs"]
        )
        == 1
    )
    assert res["accepted"]["document"]["source_text"] == row["source_text"]
    res = evaluate(runtime, row, COMBINED, synthetic(route, first, first, good))
    assert [a["strategy"] for a in res["events"][1]["actions"]] == ["quote", "repeat"]
    assert res["state"]["failed_json"] == res["events"][1]["candidate"]
    assert res["state"]["errors"] == res["events"][1]["errors"]


def test_isolation():
    assert len(MATRIX) == 8
    for k, (_, flags) in MATRIX.items():
        assert len(flags) == (
            0 if k in (CONTROL, UPSTREAM, ZERO) else 4 if k == COMBINED else 1
        )
    assert set(MATRIX[COMBINED][1]) == {f[0] for _, f in MATRIX.values() if len(f) == 1}


@pytest.mark.parametrize("terminal", [None, "not json"])
def test_no_extra_retry(runtime, example, terminal):
    row, route, good = example
    raw = good | {"assertions": []}
    r = evaluate(runtime, row, COMBINED, synthetic(route, raw, terminal))
    assert r["state"]["attempts"] == 2 and r["kind"] == "malformed_correction"
