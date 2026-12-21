"""Exercise rejection and cost reporting with actual parser and journal records."""

import csv
from time import time

import pytest
from common import MODEL, read
from research_v2.execute import package, restore
from research_v2.framework import CONTROL, MATRIX, REPEAT, ZERO, evaluate, synthetic
from research_v2.journal import Journal, run_arm, seal
from research_v2.report import compare, merge, statistical_note, stats, summarize
from research_v2.workers import address, execute, verify_document


def record(runtime, row, folder, *answers):
    provide = synthetic(*answers)

    def generate(i, request):
        return provide(i, request)[0] | {"model": MODEL, "done": True}

    return evaluate(runtime, row, CONTROL, Journal(folder, "stamp", CONTROL, generate))


@pytest.mark.parametrize(
    ("answers", "terminal"),
    [
        (["not json"], "routing_malformed"),
        ([{}], "routing_malformed"),
        ([None], "routing_truncation"),
        ([{"run_discourse": False}, "invalid"], "initial_malformed"),
        ([{"run_discourse": False}, None], "initial_truncation"),
    ],
)
def test_failure_before_validation(runtime, example, tmp_path, answers, terminal):
    outcome = record(runtime, example[0], tmp_path, *answers)
    assert outcome["events"] == [] and outcome["error"]
    summary = summarize(outcome, tmp_path)
    assert summary["terminal"] == summary["first_category"] == terminal
    assert summary["rejection_reason"] == outcome["error"]
    assert not any(summary[k] for k in ("eligible", "accepted", "rescued"))
    assert summary["route_calls"] == 1
    assert summary["initial_calls"] == len(answers) - 1
    assert summary["correction_calls"] == 0
    assert summary["total_tokens"] == 14 * len(answers)
    assert summary["assertions_initial"] is None
    if terminal == "routing_malformed":
        assert "Invalid router response" in outcome["error"]


def test_routing_archive_resume(runtime, example, tmp_path, monkeypatch):
    from research_v2 import journal

    rows = [example[0] | {"document_id": n} for n in ("x0", "y0")]
    stage = tmp_path / "primary"
    names = [ZERO, CONTROL, REPEAT]
    key = execute(rows, stage, "test", "mock", 0, names)
    folder, stamp = address(stage, key, 0, rows[0])
    original = journal.mock
    with monkeypatch.context() as m:
        m.setattr(journal, "mock", lambda row, i: original(row, i) | {"response": "{}"})
        run_arm(runtime, rows[0], ZERO, folder, stamp, 0, "mock", time() + 30)
    receipt = (folder / "routing.json").read_bytes()
    assert not merge(rows, stage, key, 0)[0]["complete"]
    package(stage, tmp_path / "interrupted.zip")
    resumed = tmp_path / "restored" / "primary"
    restore(tmp_path / "interrupted.zip", resumed)
    for i, row in enumerate(rows):
        folder, stamp = address(resumed, key, i, row)
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            run_arm(runtime, row, name, folder, stamp, i, "mock", time() + 30)
            if name == CONTROL:
                for prefix in [1, 2]:
                    run_arm(
                        runtime,
                        row,
                        name,
                        folder,
                        stamp,
                        i,
                        "mock",
                        time() + 30,
                        prefix=prefix,
                    )
        seal(folder / "complete", verify_document(folder, stamp, row, names))
    assert (resumed / "gpu-0/000/routing.json").read_bytes() == receipt
    header, _ = merge(rows, resumed, key, 1)
    assert header["complete"] and header["outcomes"] == 6
    assert header["logical_calls_completed"] == 9 and header["physical_calls"] == 3
    assert header["shared_calls_completed"] == 6
    assert header["physical_cost"]["total_tokens"] == 360
    assert all(
        (s["accepted"], s["rejected"]) == (1, 1) for s in header["configurations"]
    )
    package(resumed, tmp_path / "complete.zip")
    final = tmp_path / "final"
    restore(tmp_path / "complete.zip", final)
    assert read(final / "summary.json") == header
    with (final / "document_metrics.csv").open() as stream:
        failed = [
            r for r in csv.DictReader(stream) if r["terminal"] == "routing_malformed"
        ]
    assert len(failed) == 3 and all(
        "Invalid router response" in r["rejection_reason"] for r in failed
    )
    assert "no Holm adjustment" in (final / "report.md").read_text()


@pytest.mark.parametrize(
    "names",
    [list(MATRIX), [CONTROL, REPEAT], [ZERO, CONTROL], [REPEAT], list(MATRIX)[:-1]],
)
def test_comparison_family_zero_discordance(names):
    row = {
        "document_id": "sample",
        "accepted": True,
        "accepted_hash": "same",
        "terminal": "accepted",
        "correction_calls": 0,
    }
    comparisons, _ = compare({name: [row] for name in names})
    assert len(comparisons) == (len(names) - 1 if CONTROL in names else 0)
    for r in comparisons:
        assert r["p_exact"] == 1.0 and r["delta_pp"] == 0
        assert r["p_holm"] == (
            1.0 if len(names) == 8 and r["configuration"].startswith("b") else None
        )
    assert ("use Holm adjustment" in statistical_note(comparisons)) == (len(names) == 8)


def test_rescue_costs_include_failed_work(runtime, example, tmp_path):
    row, route, good = example
    bad = good | {"assertions": []}

    def summarize_one(label, *responses):
        folder = tmp_path / label
        folder.mkdir()
        return summarize(record(runtime, row, folder, route, bad, *responses), folder)

    success = summarize_one("successful", good)
    failed = summarize_one("failed", bad, bad, bad)
    result = stats(CONTROL, [success, failed])
    assert result["all_correction_calls_per_rescue"] == 4
    assert result["successful_correction_calls_per_rescue"] == 1
    assert result["all_correction_total_tokens_per_rescue"] == 56
    assert result["successful_correction_total_tokens_per_rescue"] == 14
    assert result["total_tokens_per_accepted"] == 112
    assert stats(CONTROL, [failed])["all_correction_calls_per_rescue"] is None
