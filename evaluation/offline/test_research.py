"""Offline evidence checks and synthetic rating tests. Never rate real examples."""

import json
import os
import re
import subprocess
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import annotations
import pytest
from annotations import DEFAULT, agreement, analyze, read_file, score, validate
from archive import ARMS, OUT, verify
from diagnostics import inspect_payload
from packets import (
    CORE,
    DIMS,
    FIXED,
    VERSION,
    anonymous,
    inventory,
    packet,
    projection,
    select,
)
from trajectories import costs, load, paired, simulate, stop


def test_integrity():
    assert len(verify()) == 100


def test_shared_prefixes_and_tables():
    docs = load()
    flags = [
        (
            d["arms"]["B0"]["accepted"] is not None,
            d["arms"]["B1"]["accepted"] is not None,
            d["arms"]["B2"]["accepted"] is not None,
        )
        for d in docs
    ]
    outcomes = [
        paired(x)
        for x in [
            [(a and not v, b and not v) for v, a, b in flags],
            [(a, b) for v, a, b in flags if not v],
            [(a, b) for v, a, b in flags],
        ]
    ]
    assert [
        (r["n"], r["both"], r["left_only"], r["right_only"], r["neither"])
        for r in outcomes
    ] == [(100, 21, 2, 4, 73), (65, 21, 2, 4, 38), (100, 56, 2, 4, 38)]
    assert all(r["p"] == 0.6875 for r in outcomes)
    assert paired([(True, True)] * 4)["p"] == 1
    plans = simulate(docs)
    assert len(plans) == 36
    assert [(r["avoided"], r["tokens_saved"], r["lost_count"]) for r in plans[-9:]] == [
        (0, 0, 0),
        (111, 1439157, 6),
        (71, 919898, 3),
        (34, 440481, 0),
        (60, 759593, 0),
        (33, 414067, 0),
        (60, 759593, 0),
        (63, 801100, 0),
        (62, 782310, 0),
    ]
    data, pool, extra = inventory(docs)
    assert (len(data), len(pool), len(extra)) == (100, 78, 9)
    assert len(select(data, "fixed")) == 29 and select(data, "fixed") == select(
        deepcopy(data), "fixed"
    )
    assert all(
        v["pilot"]
        for v in data.values()
        if set(v["tags"]) & {"late", "discordant", "reduction"}
    )
    assert sum(not any(v["arms"].values()) for v in data.values()) == 33


def seq(values, errors):
    return [
        (
            {
                "decoded": v,
                "response": {
                    "prompt_eval_count": 3,
                    "eval_count": 1,
                    "eval_duration": 20,
                    "prompt_eval_duration": 10,
                },
            },
            e,
        )
        for v, e in zip(values, errors, strict=True)
    ]


@pytest.mark.parametrize(
    "p,when", [(0, 3), (1, 1), (2, 2), (3, 3), (4, 1), (5, 2), (6, 2), (7, 1), (8, 2)]
)
def test_observable_stop(p, when):
    path = seq(["x", "x", "x", "y"], [["a"], ["b"], ["b"], []])
    assert stop(path, 4, p)[:2] == (when, when == 3)
    assert costs(c for c, e in path[when + 1 :]) == tuple(
        (3 - when) * v for v in (3, 1, 30)
    )


def test_no_lookahead():
    def stream():
        yield from seq([{"b": 2, "a": 1}, {"a": 1, "b": 2}], [["a"], ["a"]])
        pytest.fail("read after trigger")

    assert stop(stream(), 4, 4) == (1, False, "repeat")
    assert stop(seq("abac", [["x"], ["y"], ["z"], []]), 4, 7) == (2, False, "repeat")
    assert stop(seq("abac", [["x"], ["y"], ["z"], []]), 4, 4) == (3, True, "accepted")
    assert stop(seq("ab", [["x"], ["x"]]), 4, 8) == (1, False, "repeat")
    assert stop(seq(["x", None], [["x"], None]), 4, 7) == (1, False, "terminal")
    assert stop(seq("xx", [["x"], []]), 4, 4) == (1, True, "accepted")


def test_occurrence_and_scope():
    obj = {
        "entities": [],
        "rules": [
            {
                "variables": [{"id": "$x", "entity_type": "Entity"}],
                "antecedents": [
                    {
                        "predicate": "Evaluation",
                        "arguments": [{"role": "actor", "entity_id": "$x"}],
                    }
                ],
                "consequents": [],
                "evidence": [{"text": "tea", "occurrence": 1}],
            }
        ],
    }
    assert inspect_payload(obj, "tea", {}) == [
        ("quote_occurrence", "rules[0].evidence[0]")
    ]
    obj["rules"][0]["variables"] = []
    assert ("rule_scope", "rules[0].antecedents[0].arguments[0]") in inspect_payload(
        obj, "tea tea", {}
    )


def fake():
    data = {
        k: {"source": {"source_text": "Synthetic </script><img src=x> " + k}}
        for k in ["one", "two"]
    }
    pool = {
        k: (
            k,
            {
                "entities": [],
                "assertions": [
                    {"predicate": "Event", "arguments": [], "factuality": "asserted"}
                ],
            },
        )
        for k in data
    }
    cards, refs = anonymous(data, pool, "sample")
    return cards, {"ids": refs, "rubric": VERSION}


def ratings():
    cards, refs = fake()
    rows = [
        {k: c[k] for k in FIXED}
        | dict.fromkeys(DIMS, "2")
        | {
            "critical": "no",
            "certainty": "high",
            "facts": "invented test",
            "unsupported": "none",
            "missing": "none",
            "notes": "",
            "S1": "2",
        }
        for c in cards
    ]
    return rows, refs


def test_annotation_errors():
    rows, m = ratings()
    validate(rows, m)
    with pytest.raises(ValueError):
        validate(rows[:1], m)
    assert len(validate(rows[:1], m, True)[1]) == 1
    for bad in [
        {"S1": ""},
        {"S1": "5"},
        {"critical": "yes"},
        {"document": "wrong"},
        {"revision": "old"},
        {"missing": ""},
        {"S2": "2"},
    ]:
        with pytest.raises(ValueError):
            validate([rows[0] | bad, rows[1]], m)
    with pytest.raises(ValueError):
        validate(rows + rows, m)


def test_metrics():
    rows, m = ratings()
    first, _ = validate(rows, m)
    rows[0] = rows[0] | {
        "binding": "0",
        "critical": "yes",
        "usefulness": "0",
        "S1": "0",
    }
    second, _ = validate(rows, m)
    assert (
        agreement(first, second, {"one": "one", "two": "two"})["critical"]["agreement"]
        == 0.5
    )
    assert score(rows[1] | {"binding": "Unsure"}, DEFAULT)["useful"] is None
    assert score(rows[1] | {"binding": "N/A"}, DEFAULT)["exact_binding"] is None
    arms = {a: {"id": "two" if a == "B1" else "one", "depth": 1} for a in ARMS}
    data = {
        k: {"arms": arms if k == "a" else dict.fromkeys(ARMS), "loss": ["B2"]}
        for k in ("a", "b")
    }
    result = analyze(data, {"a": first, "b": second})
    expected = (
        0.5
        if rows[0]["candidate"]
        == next(k for k, v in m["ids"].items() if v["id"] == "one")
        else 1
    )
    assert result["arms"]["B2"]["yield_rate"] == expected / 2
    assert result["arms"]["B2"]["conditional"]["assertion_correct"]["mean"] == expected
    assert result["matched"]["B1 vs B2 joint"]["quality"]["n"] == 1
    assert result["arms"]["B2"]["strata"]["reduced"]["useful"]["mean"] == expected
    assert analyze(data, {"a": {}})["arms"]["B2"]["yield_bounds"] == [0, 0.5]


def test_blinding_and_dedup():
    assert projection({"confidence": 0.6, "items": [1]}) == projection(
        {"confidence": 0.8, "items": [1]}
    )
    seed = (OUT / "private/seed").read_text().strip()
    data = read_file(OUT / "private/inventory.json")
    orders = []
    for reader in ["reader-1", "reader-2"]:
        packets = {}
        for label in ["pilot", "complete", "supplement"]:
            root = OUT / "readers" / reader / label
            assert {p.name for p in root.iterdir()} == {
                "review.html",
                "instructions.txt",
                "cards.txt",
                "ratings.csv",
            }
            with ZipFile(OUT / "handoff" / reader / label / "review.zip") as z:
                assert sorted(z.namelist()) == sorted(p.name for p in root.iterdir())
                assert all(z.read(p.name) == p.read_bytes() for p in root.iterdir())
            text = (root / "review.html").read_text()
            text += "".join(
                p.read_text() for p in root.iterdir() if p.suffix != ".html"
            )
            assert seed not in text and not any(did in text for did in data)
            assert not re.search(
                r"\b(B[0-5]|upstream|engineering|qwen3|model_correction|content_dropped|provenance|failed_json|attempts|semantic_checker|repair_history)\b",
                text,
                re.I,
            )
            rows = read_file(root / "ratings.csv")
            assert all(not row[k] for row in rows for k in row if k not in FIXED)
            ids = read_file(OUT / "private" / f"{reader}-{label}.json")["ids"]
            assert len(rows) == len(ids) == len({x["id"] for x in ids.values()})
            assert all(
                set(CORE) <= row.keys()
                and all(row[k] == ids[row["candidate"]][k] for k in FIXED)
                for row in rows
            )
            packets[label] = ids
        assert packets["pilot"].items() <= packets["complete"].items()
        orders.append(list(packets["complete"].values()))
    assert not {x["candidate"] for x in orders[0]} & {x["candidate"] for x in orders[1]}
    assert [x["id"] for x in orders[0]] != [x["id"] for x in orders[1]]


def test_browser(tmp_path):
    cards, m = fake()
    packet(tmp_path / "part", cards[:1], [])
    packet(tmp_path / "all", cards, [])
    assert "<img" not in (tmp_path / "part/review.html").read_text()
    subprocess.run(
        ["node", str(Path(__file__).with_name("browser_check.cjs")), str(tmp_path)],
        check=True,
        env=os.environ | {"TMPDIR": f"/proc/{os.getpid()}/cwd/.local"},
        timeout=45,
    )
    csv_rows = read_file(tmp_path / "done.csv")
    assert csv_rows == read_file(tmp_path / "partial.json")
    assert csv_rows[0]["notes"] == 'test, "quoted"\ntext'
    assert len(validate(read_file(tmp_path / "done.json"), m)[0]) == 2


def test_locked_synthetic_exports(tmp_path, monkeypatch):
    root = tmp_path / "private"
    root.mkdir()
    rows, m = ratings()
    arms = {a: {"id": "one", "depth": 0} for a in ARMS}
    data = {
        "one": {"arms": arms, "loss": []},
        "two": {"arms": {a: {"id": "two", "depth": 0} for a in ARMS}, "loss": []},
    }
    (root / "inventory.json").write_text(json.dumps(data))
    monkeypatch.setattr(annotations, "OUT", tmp_path)
    cmd = ["annotations.py", "complete"]
    for reader in ("reader-1", "reader-2"):
        (root / (reader + "-complete.json")).write_text(json.dumps(m))
        export = tmp_path / (reader + ".json")
        export.write_text(json.dumps(rows))
        cmd.append(reader + "=" + str(export))
    out = root / "metrics.json"
    monkeypatch.setattr("sys.argv", cmd + ["--out", str(out)])
    annotations.main()
    metrics = read_file(out)
    assert metrics["arms"]["B0"]["yield_rate"] == 1
    assert metrics["matched"]["B1 vs B2 joint"]["quality"]["document_bootstrap_95"] == [
        0,
        0,
    ]
    assert metrics["agreement"]["reader-1 vs reader-2"]["binding"]["agreement"] == 1
    with pytest.raises(ValueError, match="fresh"):
        annotations.main()
    export.write_text('[{"S1":"2","S1":"0"}]')
    with pytest.raises(ValueError, match="Repeated JSON"):
        read_file(export)


def test_savings_reconcile_decisions():
    docs = load()
    plans = simulate(docs)
    for cap in range(1, 5):
        lane = "B" + str(cap + 1)
        for plan in plans[(cap - 1) * 9 : cap * 9]:
            assert plan["accepted"] + plan["rejected"] == len(docs)
            assert plan["calls"] + plan["avoided"] == sum(
                len(d["arms"][lane]["calls"]) - 2 for d in docs
            )
            assert plan["accepted"] + plan["lost_count"] == sum(
                d["arms"][lane]["accepted"] is not None for d in docs
            )
            assert (
                plan["tokens_saved"] == plan["prompt_saved"] + plan["generated_saved"]
            )
    assert plans[-2]["seconds_saved"] == 2019.872281998
