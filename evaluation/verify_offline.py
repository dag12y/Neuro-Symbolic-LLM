"""Synthetic model replies, actual production parsers."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".local/payload"))
from common import read, verify
from runner import run


def reply(obj, reason="stop"):
    return {
        "response": obj if isinstance(obj, str) else json.dumps(obj),
        "done_reason": reason,
        "prompt_eval_count": 3,
        "eval_count": 2,
        "total_duration": 1000000000,
        "prompt_eval_duration": 100000000,
        "eval_duration": 800000000,
    }


def setup():
    rows = verify()[:14]
    mocks = []
    for i, row in enumerate(rows):
        text = row["source_text"]
        target = {
            "entities": [
                {"id": "e1", "entity_type": "Event", "mention": {"text": text}}
            ],
            "assertions": [
                {
                    "predicate": "Event",
                    "arguments": [{"entity_id": "e1", "role": "event_id"}],
                    "factuality": "asserted",
                    "confidence": 0.95,
                    "evidence": [{"text": text}],
                }
            ],
            "rules": [],
        }
        good = reply(target)
        bad = reply(
            target | {"assertions": [target["assertions"][0] | {"confidence": 2.0}]}
        )
        invalid = reply(
            target
            | {
                "assertions": [
                    target["assertions"][0]
                    | {"arguments": [{"entity_id": "missing", "role": "event_id"}]}
                ]
            }
        )
        stop = reply("{", "length")
        broken = reply("{")
        route = reply({"run_discourse": bool(i % 2)})
        extra = reply(
            target
            | {
                "assertions": [
                    *target["assertions"],
                    target["assertions"][0] | {"confidence": 2.0},
                ]
            }
        )
        if i == 8:
            route = broken
        trajectory = [
            [good],
            [bad, good],
            [bad, invalid, good],
            [bad] * 5,
            [broken],
            [stop],
            [bad, stop],
            [bad, broken],
            [],
            [bad, bad, invalid, good],
            [bad, invalid, bad, invalid, good],
            [extra, good],
            [bad, invalid, stop],
            [bad, invalid, broken],
        ][i]
        mocks.append(
            {"B5": [route, *trajectory], "B1": [good] if i == 2 else [invalid]}
        )
    return rows, mocks


def verify_mock_run(out):
    import csv
    import subprocess
    import zipfile

    from common import BUDGETS, NAME, ROOT, sha
    from launch import evidence, package

    from metrics import categories, costs, merge

    kernel = ROOT.parents[1] / "kernel"
    meta = read(kernel / "kernel-metadata.json")
    assert (
        meta["is_private"]
        and meta["id"] == NAME
        and meta["machine_shape"] == "NvidiaTeslaT4"
    )
    assert (
        meta["enable_gpu"]
        and meta["enable_internet"]
        and meta["dataset_sources"] == [NAME + "-inputs"]
    )
    source = "".join(read(kernel / meta["code_file"])["cells"][0]["source"])
    compile(source, "evaluate.ipynb", "exec")
    assert sha(ROOT.parent / "input/paired-qwen.zip.bin") in source
    assert read(ROOT.parent / "input/dataset-metadata.json")["isPrivate"]
    rows, mocks = setup()
    run(rows, out, mocks=mocks)
    full = merge(rows, out, 1, False)
    assert full["complete"] and full["mocked"] and full["documents"] == 14
    assert full["initial_disagreements"] == 0 and full["initial_request_deltas"] == 13
    assert full["common_eligible"] == 10
    assert [full["arms"][a]["accepted"] for a in BUDGETS] == [1, 2, 3, 4, 5, 6]
    assert [full["arms"][a]["correction_calls"] for a in BUDGETS] == [
        0,
        10,
        10,
        16,
        19,
        21,
    ]
    assert full["arms"]["B5"]["content_dropped"] == 1
    assert full["arms"]["B5"]["recovery_eligible"] == 0.5
    assert full["arms"]["B5"]["recovery_rejected"] == 5 / 13
    assert full["arms"]["B5"]["tokens_per_rescue"] == 21
    assert full["arms"]["B5"]["total_tokens_per_marginal_rescue"] == 10
    assert (
        full["physical"]["total_calls"] == 58
        and full["physical"]["total_tokens"] == 290
    )
    assert (
        costs([{"phase": "route", "response": {}, "elapsed": 0}])["total_tokens"]
        is None
    )
    assert categories(["unknown entity 'foo'"]) == ["unknown_entity_reference"]
    assert categories(["assertions[0].arguments[1] expected Place, got Person"]) == [
        "argument_type_mismatch"
    ]
    records = [
        json.loads(line)
        for line in (out / "per_document_results.jsonl").read_text().splitlines()
    ]
    assert len(records) == 14 * 6
    assert {d["terminal"][0] for d in records if d["terminal"]} == {
        "routing_failure",
        "malformed_initial",
        "initial_truncation",
        "truncated_correction",
        "malformed_correction",
        "exhausted_budget",
    }
    assert all(
        read(p)["prefix_verified"]
        for p in out.glob("gpu-*/*/B*.result")
        if p.name != "B1.result"
    )
    assert "unknown entity" in read(out / "gpu-0/002/B3.result")["validation"][1][0]
    assert read(out / "gpu-0/002/B0.result")["state"]["failed_json"] == json.loads(
        mocks[2]["B5"][1]["response"]
    )
    assert read(out / "gpu-0/012/B5.result")["state"]["candidate_attempt"] == 2
    assert read(out / "gpu-0/012/B5.result")["state"]["attempts"] == 3
    # Simulate interrupted finalization and recover without a single new request.
    marker = out / "gpu-0/002/complete"
    journal = {p: sha(p) for p in out.glob("gpu-*/*/B*-*.json")}
    marker.unlink()
    assert not merge(rows, out, 1, False)["complete"]
    run(rows, out, mocks=[{} for _ in rows])
    assert journal == {p: sha(p) for p in out.glob("gpu-*/*/B*-*.json")}
    assert merge(rows, out, 1, False)["physical"] == full["physical"]
    with (out / "gpu_samples.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "gpu", "utilization_pct"])
        for gpu in [0, 1]:
            w.writerow(
                [read(out / f"gpu-{gpu}/{gpu:03}/B5-0.json")["started"], gpu, 42]
            )
    evidence(out)
    package(out)
    with zipfile.ZipFile(out.parent / "paired-results.zip") as z:
        assert z.testzip() is None
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=out, check=True)
    print(
        "Offline only. Verified 14 documents, 84 outcomes, 58 simulated requests, recovery, package and checksums."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".local") as temp:
        out = Path(temp).resolve() / "paired"
        out.mkdir()
        verify_mock_run(out)
