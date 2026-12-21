"""Offline invariants and an optional integration test against the private archive."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from .content import category, modifications, quote_problem, relation
from .contrasts import attributed
from .evidence import ARCHIVE, prefix_check, validate_pairs, verify
from .measure import action_counts, audit_documents, budget_and_cost, overlap, stops
from .statistics import adjust, bootstrap, paired, ratio, usage


@pytest.mark.parametrize(
    "ids,rows", [(["a", "a"], ["a"]), (["a", "b"], ["a"]), (["a"], ["a", "a"])]
)
def test_invalid_inventory(ids, rows):
    with pytest.raises(ValueError, match="Missing or duplicate"):
        validate_pairs(
            [{"document_id": i, "configuration": "arm"} for i in rows], ids, ["arm"]
        )


def test_exact_pairs():
    p = paired([1] * 66 + [0] * 34, [1] * 65 + [0] + [1] * 5 + [0] * 29)
    assert [p[k] for k in ("both", "gained", "lost", "neither")] == [65, 5, 1, 29]
    assert p["p_exact"] == 0.21875 and p["ci_low"] < 0 < p["ci_high"]
    assert paired([0], [0])["p_exact"] == 1
    assert ratio(5, 0) is None
    assert adjust({"a": 0.02, "b": 0.01, "c": 0.021}) == {
        "a": 0.04,
        "b": 0.03,
        "c": 0.04,
    }


def test_paired_draws():
    x = bootstrap([[0, 0], [3, 6], [5, 10]], reps=500)
    assert np.array_equal(x, bootstrap([[0, 0], [3, 6], [5, 10]], reps=500))
    assert np.all(x[:, 0] * 2 == x[:, 1])


def test_receipt_reuse():
    c = {
        "response": {
            "prompt_eval_count": 8,
            "eval_count": 4,
            "eval_duration": 10**9,
            "prompt_eval_duration": 10**9,
        }
    }
    assert usage([c])["tokens"] == 12
    assert usage([c, c])["tokens"] == 24 and usage([c, c])["seconds"] == 4


def test_attribution():
    assert overlap({"C2": False, "B3": True, "B4": False, "B5": True}) == ("B3", "B5")
    assert (
        attributed(
            {"correction_calls": 3},
            {"correction_calls": 1, "accepted": False, "stopped": 1},
        )
        == "earlier repeat termination"
    )
    counts = action_counts(
        [{"actions": [{"strategy": "type"}, {"strategy": "repeat", "stopped": False}]}]
    )
    assert counts["repeat"] == counts["type"] == 1 and not counts["stopped"]
    assert counts["role"] == 0


def test_prefix_and_cycle():
    events = [{"raw": x, "errors": ["error"]} for x in [1, 2, 1]]
    assert stops(events) == (2, 0)
    full: dict = {
        "events": events,
        "calls": [{"identity": i} for i in range(4)],
        "accepted": None,
    }
    view = {"events": events[:2], "calls": full["calls"][:3], "accepted": None}
    prefix_check(view, full, 1)
    with pytest.raises(ValueError, match="Prefix validation"):
        prefix_check(view | {"events": events[1:]}, full, 1)
    with pytest.raises(ValueError, match="Prefix events"):
        prefix_check(view | {"events": []}, full, 1)


def test_payload_and_flags():
    p: dict = {
        "entities": [
            {"id": "a", "entity_type": "Person", "mention": {"text": "you"}},
            {"id": "b", "entity_type": "Person", "mention": {"text": "me"}},
        ],
        "assertions": [
            {
                "predicate": "Act",
                "polarity": "negative",
                "arguments": [{"role": "agent", "entity_id": "a"}],
            }
        ],
        "rules": [],
    }
    q = deepcopy(p)
    q["entities"].reverse()
    q["entities"][1]["id"] = "c"
    q["assertions"][0]["arguments"][0]["entity_id"] = "c"
    assert relation({"extraction": p}, {"extraction": q}) == "identical_normalized"
    q["assertions"][0]["polarity"] = "positive"
    assert "matched_polarity_changed" in modifications(p, q)[0]
    assert relation({"extraction": p}, {"extraction": q}) == "changed_uncertain"
    q["assertions"].clear()
    assert "assertions_reduced" in modifications(p, q)[0]
    assert "matched_polarity_changed" not in modifications(p, q)[0]


def test_diagnostics():
    assert category(["x: expected Event, got Entity"]) == "type"
    assert category(["unknown entity e1"]) == "reference"
    assert (
        quote_problem("The red car", {"text": "The car"})
        == "omitted words / disjoint spans"
    )


@pytest.mark.skipif(not ARCHIVE.exists(), reason="Private execution archive required")
def test_complete_reconstruction(tmp_path):
    docs, meta = verify()
    assert len(docs) == 100 and meta["verified"] == 1593
    groups, _, pairs, receipts, failed = audit_documents(docs, tmp_path)
    arms, cost, *_ = budget_and_cost(docs, groups, receipts, tmp_path)
    assert sum(r["calls"] for r in arms) == 2437 and cost["calls"] == 470
    assert cost["tokens"] == 4798985 and sum(r["tokens"] for r in arms) == 21143331
    assert len(failed) == 30
    transitions = Counter(
        (r["from"], r["to"]) for r in pairs if r["left"] == "C2" and r["right"] == "B5"
    )
    assert transitions["quote", "type"] == 2 and transitions["accepted", "arity"] == 1
    assert all(
        r["same_requests"] and r["same_errors"] and r["same_terminal_candidate"]
        for r in pairs
        if r["left"] == "C2" and r["right"] == "B2"
    )
