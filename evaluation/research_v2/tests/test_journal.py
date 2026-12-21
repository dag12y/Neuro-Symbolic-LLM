import json
from time import time

import pytest
from research_v2.build import heldout
from research_v2.execute import package, restore
from research_v2.framework import CONTROL, REPEAT, UPSTREAM, ZERO
from research_v2.journal import Journal, run_arm, seal
from research_v2.preflight import distribution
from research_v2.report import holm, merge, paired
from research_v2.workers import address, execute, verify_document


def test_occurrence(tmp_path):
    requests = []

    def physical(i, q):
        requests.append(q)
        return {"model": "qwen3:8b", "done": True, "response": str(len(requests))}

    request = {"prompt": "x", "format": {"description": "abc"}}
    first = Journal(tmp_path, "one", CONTROL, physical)
    second = Journal(tmp_path, "one", REPEAT, physical)
    for i in range(2, 4):
        result, tag = first(i, request)
        assert tag["origin"] == "physical" and result["response"] == str(i - 1)
        cached, ref = second(i, request)
        assert cached == result and ref["origin"] == "shared"
    second(4, request | {"prompt": "other"})
    second(5, request | {"format": {"description": "different"}})
    assert len(requests) == 4
    with pytest.raises(ValueError, match="Wrong receipt"):
        Journal(tmp_path, "other", REPEAT, physical)(2, request)


def test_virtual_schema_guard(tmp_path):
    def fake(i, q):
        return {"model": "qwen3:8b", "done": True, "response": "x"}

    def req(desc, field):
        return {
            "format": {
                "$defs": {"SourceQuote": {"description": desc, "constraint": field}}
            }
        }

    Journal(tmp_path, "key", ZERO, fake)(1, req("a", 1))
    _, meta = Journal(tmp_path, "key", UPSTREAM, fake)(1, req("b", 1))
    assert meta["origin"] == "controlled_initial"
    with pytest.raises(ValueError, match="drift"):
        Journal(tmp_path, "key", UPSTREAM, fake)(1, req("b", 2))


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_resume(runtime, example, tmp_path, monkeypatch, cut):
    from research_v2 import journal

    row = example[0] | {"document_id": "x5"}
    saved = journal.mock

    def interrupt(row, i):
        if i == cut:
            raise ConnectionError("offline interruption")
        return saved(row, i)

    monkeypatch.setattr(journal, "mock", interrupt)
    args = (runtime, row, CONTROL, tmp_path, "key", 0, "mock", time() + 100)
    with pytest.raises(runtime[0].ModelGenerationError):
        run_arm(*args)
    assert not list(tmp_path.glob("*.result"))
    monkeypatch.setattr(journal, "mock", saved)
    result = run_arm(*args)
    assert len(result["calls"]) == 5 and all(
        c["origin"] == "resumed" for c in result["calls"][:cut]
    )
    assert run_arm(*args) == result
    p = tmp_path / "routing.json"
    damaged = json.loads(p.read_text())
    damaged["data"]["owner"] = "other"
    p.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="Corrupt"):
        run_arm(*args)


def test_partial_reconstruction(runtime, example, tmp_path):
    rows = [example[0]]
    out = tmp_path / "stage"
    key = execute(rows, out, "a", "mock", 0, [ZERO])
    assert not merge(rows, out, key, 0)[0]["complete"]
    with pytest.raises(ValueError, match="Incompatible"):
        execute(rows, out, "b", "mock", 0, [ZERO])
    folder, stamp = address(out, key, 0, rows[0])
    run_arm(runtime, rows[0], ZERO, folder, stamp, 0, "mock", time() + 10)
    assert not merge(rows, out, key, 0)[0]["complete"]
    seal(folder / "complete", verify_document(folder, stamp, rows[0], [ZERO]))
    result = merge(rows, out, key, 1)[0]
    assert result["complete"] and result["outcomes"] == 1
    archive = tmp_path / "stage.zip"
    package(out, archive)
    copy = tmp_path / "copy"
    restore(archive, copy)
    assert merge(rows, copy, key, 1)[0] == result
    (folder / (ZERO + ".result")).unlink()
    with pytest.raises(FileNotFoundError):
        merge(rows, out, key, 1)


def test_paired():
    r = paired([True] * 2 + [False] * 4, [False] * 2 + [True] * 4)
    assert r["p_exact"] == 0.6875 and r["regressed"] == 2 and r["improved"] == 4
    assert r["lower_pp"] < 0 < r["upper_pp"]
    table = [{"p_exact": v} for v in [0.02, 0.001, 0.15, 0.8, 1.0]]
    holm(table)
    assert table[1]["p_holm"] == 0.005 and table[0]["p_holm"] == 0.08


def test_inventory():
    assert distribution().exists()
    with pytest.raises(ValueError):
        heldout([], [])


def test_snapshot_recovery_between_configurations(runtime, example, tmp_path):
    row = example[0]
    stage = tmp_path / "partial"
    stage.mkdir()
    run_arm(runtime, row, ZERO, stage, "stamp", 0, "mock", time() + 15)
    package(stage, tmp_path / "progress.zip", partial=True)
    restore(tmp_path / "progress.zip", tmp_path / "next")
    result = run_arm(
        runtime, row, ZERO, tmp_path / "next", "stamp", 0, "mock", time() + 15
    )
    assert [c["origin"] for c in result["calls"]] == ["resumed", "resumed"]
    assert (
        result["accepted"]
        == run_arm(runtime, row, ZERO, stage, "stamp", 0, "mock", time() + 15)[
            "accepted"
        ]
    )


def test_no_resume_on_corrupt_package(tmp_path):
    from zipfile import ZipFile

    with ZipFile(tmp_path / "bad.zip", "w") as z:
        z.writestr("SHA256SUMS", "0" * 64 + "  entry\n")
        z.writestr("entry", "changed")
    with pytest.raises(ValueError, match="damaged"):
        restore(tmp_path / "bad.zip", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_near_duplicate_exclusion():
    from zipfile import ZipFile

    from research_v2.build import BASE, BUNDLE

    with ZipFile(BASE / "input" / BUNDLE) as z:
        rows = [json.loads(x) for x in z.read("sources100.jsonl").splitlines()]
    variant = [
        r
        | {
            "document_id": r["document_id"] + "new",
            "source_text": r["source_text"] + "!",
        }
        for r in rows
    ]
    with pytest.raises(ValueError, match="near-duplicate"):
        heldout(variant, rows)
