from copy import deepcopy

import pytest
from research_v2.framework import QUOTE, evaluate, synthetic
from research_v2.quote_repair import restore


@pytest.mark.parametrize(
    "source,text",
    [("A  B", "A B"), ("don’t", "don't"), ("café", "cafe\u0301"), ("“yes”", '"yes"')],
)
def test_unique(source, text):
    change = restore(source, {"text": text})
    assert change["replacement"]["text"] == source
    assert change["span"] == [0, len(source)]


@pytest.mark.parametrize(
    "source,text",
    [
        ("no rain", "rain"),
        ("10,000", "10000"),
        ("100%", "10,000%"),
        ("did not go", "did go"),
        ("a, b", "a b"),
        ("a  b a b", "a b"),
        ("a\nb", "a b"),
        ("a  bc", "a b"),
        ("−3", "-3"),
    ],
)
def test_unsafe(source, text):
    assert restore(source, {"text": text}) is None


def test_occurrence():
    assert restore("a a", {"text": "a", "occurrence": 3}) is None
    assert (
        restore("Rain", {"text": "Rain", "occurrence": 1})["replacement"]["occurrence"]
        == 0
    )


def test_production_first(runtime, example):
    row, route, good = example
    good["entities"][0]["mention"]["text"] = "rain"
    res = evaluate(runtime, row, QUOTE, synthetic(route, good))
    assert not res["events"][0]["actions"]
    assert res["accepted"]["provenance"]["repairs"][0]["kind"] == "quote_case"
    row["source_text"] = "Rain  fell."
    snapshot = deepcopy(good)
    res = evaluate(runtime, row, QUOTE, synthetic(route, good))
    assert len(res["calls"]) == 2 and res["accepted"]
    event = res["events"][0]
    assert event["raw"] == snapshot and event["actions"][0]["resolved"]
    assert (
        event["candidate"]["assertions"][0]["evidence"][0]["text"] == row["source_text"]
    )
    assert (
        event["candidate"]["assertions"][0]["arguments"]
        == snapshot["assertions"][0]["arguments"]
    )


def test_archived_terminal_spans():
    import json

    from common import ROOT
    from research_v2.quote_repair import repair

    docs = json.loads(
        (ROOT / ".local/phase2/internal/unresolved_evidence.json").read_bytes()
    )
    cases = [d for d in docs if d["summary"]["terminal_failure"] == "quote_absent"]
    assert len(cases) == 12
    for case in cases:
        final = case["attempts"][-1]
        assert repair(final["raw"], case["source"]["source_text"], final["errors"]) == (
            final["raw"],
            [],
        )
