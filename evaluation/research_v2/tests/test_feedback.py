import json
from copy import deepcopy
from types import SimpleNamespace as Item

from research_v2.framework import CONTROL, TYPE, evaluate, synthetic
from research_v2.type_aware import type_hints


def mismatch(good):
    raw = deepcopy(good)
    raw["entities"][0]["entity_type"] = "Entity"
    return raw


def capture(runtime, row, name, *answers):
    requests = []
    supply = synthetic(*answers)

    def provide(i, request):
        requests.append(request)
        return supply(i, request)

    return evaluate(runtime, row, name, provide), requests


def test_type(runtime, example):
    row, route, good = example
    raw = mismatch(good)
    res, requests = capture(runtime, row, TYPE, route, raw, good)
    base, clean = capture(runtime, row, CONTROL, route, raw, good)
    assert res["accepted"] == base["accepted"]
    prompt = requests[2]["prompt"]
    assert prompt.startswith(requests[1]["prompt"])
    assert requests[2]["format"] == clean[2]["format"]
    assert prompt.endswith(json.dumps(raw, ensure_ascii=False, indent=2))
    assert [
        line for line in prompt.splitlines() if not line.startswith("Grounding checks")
    ] == clean[2]["prompt"].splitlines()
    hint = res["events"][0]["actions"][0]["guidance"][0]
    assert (
        hint["role"],
        hint["reference"],
        hint["actual"],
        hint["expected"],
        hint["compatible"],
    ) == ("event_id", "rain", "Entity", ["Event"], {})
    assert hint["path"] == "assertions[0].arguments[0]" and hint["evidence"] == [
        "Rain fell."
    ]
    raw["entities"].append(good["entities"][0] | {"id": "other"})
    raw["entities"][0]["entity_type"] = "Absent"
    r, _ = capture(runtime, row, TYPE, route, raw, good)
    assert r["events"][0]["actions"][0]["guidance"][0]["declared_types"] == sorted(
        runtime[2].types
    )


def test_nested_types(runtime):
    a = Item(
        predicate="Requires",
        arguments=[
            Item(role=r, entity_id="clause")
            for r in ["entity_or_process", "requirement"]
        ],
        evidence=[],
    )
    hints = type_hints(
        runtime[2],
        {
            "path": "rules[0].antecedents[1]",
            "scope": {"clause": "Clause", "x": "Event", "y": "Entity"},
            "assertion": a,
        },
    )
    assert len(hints) == 2 and hints[1]["expected"] == ["Entity", "Event"]
    assert hints[0]["compatible"] == {"x": "Event", "y": "Entity"}
    assert hints[1]["path"] == "rules[0].antecedents[1].arguments[1]"


def test_unrelated(runtime, example):
    row, route, good = example
    bad = good | {"assertions": []}
    args = (route, bad, good)
    assert (
        capture(runtime, row, TYPE, *args)[1]
        == capture(runtime, row, CONTROL, *args)[1]
    )
