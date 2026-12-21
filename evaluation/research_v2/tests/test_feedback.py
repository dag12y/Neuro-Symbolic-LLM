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


def test_role(runtime, example):
    from research_v2.framework import ROLE

    row, route, good = example
    raw = mismatch(good)
    raw["assertions"][0]["arguments"][0]["role"] = "actor"
    res, req = capture(runtime, row, ROLE, route, raw, good)
    base, clean = capture(runtime, row, CONTROL, route, raw, good)
    assert capture(runtime, row, TYPE, route, raw, good)[1] == clean
    assert (
        req[2]["prompt"].split("\nGrounding checks")[0]
        == clean[2]["prompt"].split("\n\nPrevious JSON")[0]
    )
    assert req[2]["prompt"].endswith(json.dumps(raw, indent=2))
    assert (
        req[2]["format"] == clean[2]["format"] and res["accepted"] == base["accepted"]
    )
    hint = res["events"][0]["actions"][0]["guidance"][0]
    assert (
        hint["invalid"] == ["actor"]
        and hint["missing"] == ["event_id"]
        and hint["arity"] == 1
    )
    assert hint["allowed"] == {"event_id": ["Event"]} and not hint["optional"]
    raw = mismatch(good)
    assert (
        capture(runtime, row, ROLE, route, raw, good)[1]
        == capture(runtime, row, CONTROL, route, raw, good)[1]
    )


def test_arity_and_order(runtime):
    from research_v2.role_aware import role_hints

    for names in [
        [],
        ["actor"],
        ["actor", "action"],
        ["action", "actor", "actor", "bad"],
    ]:
        a = Item(predicate="Agent", arguments=[Item(role=r) for r in names])
        hint = role_hints(
            runtime[2], {"path": "rules[1].consequents[0]", "assertion": a}
        )[0]
        assert hint["path"] == "rules[1].consequents[0].arguments"
        assert hint["supplied"] == names and hint["required_in_order"] == [
            "action",
            "actor",
        ]
        assert hint["arity"] == 2
        if len(names) > 2:
            assert hint["duplicated"] == ["actor"] and hint["invalid"] == ["bad"]
