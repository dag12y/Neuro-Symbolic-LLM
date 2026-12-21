"""Test the protocol without connecting to model or accelerator services."""

import csv
import json
from collections import Counter
from zipfile import ZipFile

import pytest
from common import read, sha, write
from research_v2.execute import package, restore
from research_v2.framework import MATRIX, configure
from research_v2.journal import Journal, seal
from research_v2.report import paired

from . import execute, report
from .build import BINARY, HERE, build
from .paired import ARMS, EXPECTED, alias, compare_prefix, indices, inputs, register
from .screen import BASE, GENRES

local = pytest.mark.skipif(
    not (BASE / "input" / BINARY).exists(), reason="Requires frozen private input"
)


def test_configuration_aliases(monkeypatch):
    import heldout_v1.paired as module

    monkeypatch.setattr(module, "MATRIX", MATRIX.copy())
    register()
    assert [configure(a)["fingerprint"] for a in ARMS] == EXPECTED
    for arm in ARMS:
        for budget in [1, 2]:
            assert module.MATRIX[alias(arm, budget)] == (budget, MATRIX[arm][1])


def test_exact_cluster_signs():
    assert report.sign_test([0] * 20) == 1
    assert report.sign_test([1] * 5 + [-1]) == 0.21875
    assert report.sign_test([3, 3]) == 0.5
    assert paired([False, False], [False, False], 1)["p_exact"] == 1
    assert report.ratio(1, 0) is None


def test_family_bootstrap():
    rows = [
        {
            "genre": "x",
            "family": x,
            "gain": g,
            "calls_saved": 2 * g,
            "tokens_saved": None,
            "seconds_saved": 0,
        }
        for x, g in [("a", 1), ("a", -1), ("b", 0)]
    ]
    result = report.inference(rows, reps=100)
    assert result == report.inference(rows, reps=100)
    assert result["families"] == 2 and result["intervals"]["gain"] == [0.0, 0.0]
    assert "tokens_saved" not in result["intervals"]


def test_no_future_success():
    first: dict = {
        "route": {},
        "events": [],
        "calls": [{"receipt": str(i)} for i in range(3)],
        "accepted": None,
    }
    full = first | {"calls": [*first["calls"], {"receipt": "4"}], "accepted": {"a": 1}}
    compare_prefix(full, first, 1)
    with pytest.raises(ValueError, match="Future"):
        compare_prefix(full, first | {"accepted": full["accepted"]}, 1)


def test_occurrence_recovery(tmp_path):
    calls = []

    def synthetic(i, q):
        calls.append(i)
        return {"model": "qwen3:8b", "done": True, "response": str(len(calls))}

    request = {"prompt": "test", "format": {"one": 1}}
    c2 = Journal(tmp_path, "abc", ARMS[0], synthetic)
    c2(2, request)
    resumed = Journal(tmp_path, "abc", ARMS[0], synthetic)
    assert resumed(2, request)[1]["origin"] == "resumed"
    resumed(3, request)
    b5 = Journal(tmp_path, "abc", ARMS[1], synthetic)
    assert b5(2, request)[1]["origin"] == "shared"
    assert b5(3, request)[0]["response"] == "2"
    b5(4, request | {"format": {"other": 2}})
    assert calls == [2, 3, 4]
    with pytest.raises(ValueError, match="Missing"):
        Journal(tmp_path, "abc", "view", None, readonly=True)(
            2, request | {"prompt": "unknown"}
        )


def test_checkpoints_and_corruption(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    d = {"scope": "0", "mode": "mock"}
    write(root / "definition.json", d)
    write(root / "status.json", {"status": "partial_time_limit"})
    seal(root / "initial.json", {"example": 1})
    path = tmp_path / "state.zip"
    package(root, path, True)
    execute.start(tmp_path / "loaded", d, path)
    assert read(tmp_path / "loaded/initial.json") == read(root / "initial.json")
    with pytest.raises(ValueError, match="identity"):
        execute.start(tmp_path / "wrong", d | {"scope": "1"}, path)
    with ZipFile(path, "a") as z:
        z.writestr("extra", "bad")
    with pytest.raises(ValueError, match="inventory"):
        restore(path, tmp_path / "bad")


def test_duplicate_merge(tmp_path, monkeypatch):
    manifest = {"fixture": True}
    monkeypatch.setattr(execute, "inputs", lambda: (manifest, [{}], [{"shard": 0}]))
    monkeypatch.setattr(report, "collect", lambda *_: ({0: []}, {}))
    root = tmp_path / "records"
    root.mkdir()
    write(root / "status.json", {"status": "complete", "cumulative_seconds": 1})
    write(
        root / "definition.json", {"scope": "0", "mode": "mock", "manifest": manifest}
    )
    p = tmp_path / "mock.zip"
    package(root, p)
    with pytest.raises(ValueError, match="duplicate"):
        execute.merge([p, p], tmp_path / "bad")


@local
def test_package(tmp_path):
    digest = sha(BASE / "input" / BINARY)
    assert build(tmp_path / "rebuilt")[1] == digest
    with ZipFile(BASE / "input" / BINARY) as z:
        z.extractall(tmp_path)
    _, rows, docs = inputs(tmp_path)
    assert len(rows) == 550
    assert set(indices(docs, "0")).isdisjoint(indices(docs, "1"))
    for k in ["0", "1"]:
        ix = indices(docs, k)
        assert Counter(docs[i]["genre"] for i in ix) == dict.fromkeys(GENRES, 55)
        assert abs(sum(1 if i % 2 else -1 for i in ix)) == 1
    (tmp_path / "sentences.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="sentences"):
        inputs(tmp_path)
    kernel = HERE / "kernel"
    meta = read(kernel / "kernel-metadata.json")
    assert (
        meta["machine_shape"] == "NvidiaTeslaT4"
        and meta["is_private"]
        and meta["enable_gpu"]
    )
    assert read(BASE / "input/dataset-metadata.json")["isPrivate"] is True
    cell = read(kernel / meta["code_file"])["cells"][0]
    code = "".join(cell["source"])
    assert digest in code and cell["outputs"] == []
    compile(code, "notebook", "exec")


@pytest.mark.skipif(
    not (BASE / "merged").exists(), reason="Complete synthetic run required"
)
def test_synthetic_end_to_end():
    for name, count in [("primary", 1100), ("prefixes", 2200)]:

        def records(path, name=name, count=count):
            with (path / (name + ".csv")).open() as f:
                seq = list(csv.DictReader(f))
            assert (
                len({(r["document_id"], r["configuration"]) for r in seq})
                == len(seq)
                == count
            )
            for r in seq:
                # Only locally measured wall clocks vary between independent simulations.
                for k in ("processing_seconds", "client_seconds"):
                    assert float(r.pop(k)) >= 0
            return seq

        assert records(BASE / "full/records") == records(BASE / "merged")
    for name in ["full", "interrupt", "shard0", "shard1"]:
        with ZipFile(BASE / name / "heldout-results.zip") as z:
            entries = {
                x[66:]: x[:64] for x in z.read("SHA256SUMS").decode().splitlines()
            }
            assert sorted(z.namelist()) == sorted([*entries, "SHA256SUMS"])
            assert all(sha(z.read(k)) == v for k, v in entries.items())
            assert json.loads(z.read("definition.json"))["mode"] == "mock"
    for path in (BASE / "interrupt/records").glob("gpu-*/*/*.json"):
        assert (
            path.read_bytes()
            == (
                BASE / "shard0/records" / path.relative_to(BASE / "interrupt/records")
            ).read_bytes()
        )
