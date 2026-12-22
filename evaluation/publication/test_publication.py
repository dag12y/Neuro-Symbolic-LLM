"""Regression checks for the public aggregate release."""

import json
from xml.etree import ElementTree

import pytest

from .render import HERE, figures
from .verify import HELD, aggregate, first_failure

DATA = json.loads((HERE / "aggregates.json").read_text())


@pytest.mark.parametrize(
    "entities,expected", [([], "fully empty"), ([{}], "entities only")]
)
def test_sparse_is_decoded(entities, expected):
    event = {
        "errors": ["Extraction must contain at least one assertion or rule"],
        "raw": {"entities": entities, "assertions": [], "rules": []},
    }
    rec = {"truncated": False, "calls": [{}, {}], "events": [event]}
    assert first_failure(rec) == expected
    assert first_failure(dict(rec, truncated=True)) == "truncated"
    assert first_failure(dict(rec, events=[])) == "undecoded"


def test_denominators_and_logical_costs():
    held = DATA["heldout"]
    c, b = held["accepted"]
    assert [sum(d.values()) for d in held["primary_failures"]] == [550 - c, 550 - b]
    assert [
        d["fully empty"] + d["entities only"] for d in held["primary_failures"]
    ] == [56, 57]
    assert b - c == held["paired"]["gain"] - held["paired"]["loss"] == 21
    assert sum(held["correction_calls"]) + 2200 - held["shared"] == held["physical"][0]
    assert held["physical"][1] < sum(held["total_tokens"])
    assert held["stops"] == [[87, 160], [16, 21]]
    assert held["depth"][-1] == held["accepted"]
    assert held["informative"] == 22 and held["family_p"] == 388 / 2**22
    assert round(held["parent_p"], 7) == 0.0003498


def test_figures_and_report():
    charts = dict(figures(DATA))
    assert len(charts) == 10
    for name, svg in charts.items():
        assert ElementTree.fromstring(svg).tag.endswith("svg")
        assert "href=" not in svg
        if (HERE / "figures" / f"{name}.svg").exists():
            assert (HERE / "figures" / f"{name}.svg").read_text() == svg + "\n"
    text = (HERE / "research-report.md").read_text()
    h = DATA["heldout"]
    for key in ["correction_calls", "correction_total_tokens", "total_tokens"]:
        x, y = h[key]
        assert f"{x:,}" in text and f"{y:,}" in text and f"{1-y/x:.2%}" in text
    assert f'{h["family_p"]:.8f}' in text and "22 families" in text
    assert "independent public timestamp" in text


@pytest.mark.skipif(
    not (HELD / "original").exists(), reason="Private result archives required"
)
def test_reconstruct_aggregate():
    assert aggregate() == DATA
