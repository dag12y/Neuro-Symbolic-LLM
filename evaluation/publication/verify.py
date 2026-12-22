"""Check the aggregate publication against private receipts without exporting examples."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from heldout_v1.freeze import corpus
from heldout_v1.report import sign_test
from research_v2.analysis.content import category

HERE = Path(__file__).parent
LOCAL = HERE.parent / ".local"
HELD = LOCAL / "heldout-execution-fdf3d439/results-v1"
DEV = LOCAL / "research_v2"
ARMS = ("control_engineering", "b5_combined_correction")
ARCHIVES = (
    "e08a933027278ed246a7e2136ff211fde2224c41ffd00002f11f93b4b971b8d0",
    "978a21380e1bf2bc7d294373179409cbb33da7bc4a6c790c30655e61406c48ec",
    "5df96b27e455b8256a5ad785af1c219ebcc2db26bcd04e1ff321726f0b19e1a2",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_archive(path, expected):
    assert digest(path.read_bytes()) == expected
    with ZipFile(path) as z:
        files = {}
        for line in z.read("SHA256SUMS").decode().splitlines():
            value, name = line.split("  ", 1)
            assert name not in files and digest(z.read(name)) == value
            files[name] = value
        assert sorted(z.namelist()) == sorted([*files, "SHA256SUMS"])
        return len(files)


def first_failure(record):
    """Split sparse decoded objects only for the missing assertion or rule diagnostic."""
    if record["truncated"]:
        return "truncated"
    if not record["events"] or len(record["events"]) != len(record["calls"]) - 1:
        return "undecoded"
    event = record["events"][-1]
    result = category(event["errors"])
    if result == "empty":
        obj = event["raw"]
        assert not obj["assertions"] and not obj["rules"]
        return "entities only" if obj["entities"] else "fully empty"
    return result


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def aggregate():
    """Return only the numeric aggregates and fixed categories needed for publication."""
    root = LOCAL / "heldout_v1"
    merged = HELD / "merged"
    summary = json.loads((merged / "summary.json").read_text())
    assert summary["mode"] == "gpu" and summary["full"]
    bundle = root / "input/heldout-comparison.zip.bin"
    assert (
        digest(bundle.read_bytes())
        == "f5246ae993b9b53baf4dbf7e280861987ee60c17a2677f334b8156933a75e6b2"
    )
    with ZipFile(bundle) as z:
        manifest = json.loads(z.read("run_manifest.json"))
        for key, value in manifest["files"].items():
            assert digest(z.read(key)) == value
        docs = json.loads(z.read("dataset_manifest.json"))["documents"]
        assert (
            z.read("sentences.jsonl") == (root / "frozen/sentences.jsonl").read_bytes()
        )
        assert (
            z.read("heldout_v1/PROTOCOL.md")
            == (HERE.parent / "heldout_v1/PROTOCOL.md").read_bytes()
        )
    assert manifest["run_id"] == "heldout_v1-fdf3d439947e835504bc"
    primary = rows(merged / "primary.csv")
    all_rows = primary + rows(merged / "prefixes.csv")
    ids = {d["document_id"] for d in docs}
    assert len(ids) == 550 and len(primary) == 1100 and len(all_rows) == 3300
    assert {(x["document_id"], x["configuration"]) for x in all_rows} == {
        (doc, arm) for doc in ids for arm in summary["views"]
    }
    by_id = {(x["document_id"], x["configuration"]): x for x in primary}
    failures = [Counter(), Counter()]
    signs = [Counter(), Counter()]
    counts = Counter()
    sizes = []
    for k in range(2):
        path = HELD / f"original/{k}/heldout-results.zip"
        sizes.append(verify_archive(path, ARCHIVES[k]))
        with ZipFile(path) as z:
            assert json.loads(z.read("definition.json"))["manifest"] == manifest
            for idx, d in enumerate(docs):
                if d["shard"] != k:
                    continue
                a, b = (by_id[d["document_id"], arm] for arm in ARMS)
                gain = int(b["accepted"] == "True") - int(a["accepted"] == "True")
                for freq, key in zip(signs, ["family", "parent"], strict=False):
                    freq[d["genre"], d[key]] += gain
                counts["gain"] += gain == 1
                counts["loss"] += gain == -1
                counts["gain_reduced"] += (
                    gain == 1 and "assertions" in b["content_loss"]
                )
                if a["initially_accepted"] == "True":
                    assert (
                        a["accepted_hash"] and a["accepted_hash"] == b["accepted_hash"]
                    )
                if a["rescued"] == b["rescued"] == "True":
                    counts["joint"] += 1
                    counts["changed"] += a["accepted_hash"] != b["accepted_hash"]
                for j, row in enumerate((a, b)):
                    name = f"gpu-{idx%2}/{idx:03}/{ARMS[j]}.result"
                    rec = json.loads(z.read(name))["data"]
                    assert rec["config_hash"] == manifest["arms"][j]["fingerprint"]
                    assert rec["document_id"] == d["document_id"]
                    assert bool(rec["accepted"]) == (row["accepted"] == "True")
                    if not rec["accepted"]:
                        failures[j][first_failure(rec)] += 1
    assert sum(sizes) == 5813
    assert sign_test(list(signs[0].values())) == summary["comparison"]["p_cluster"]
    assert len(signs[0]) == 297 and len(signs[1]) == 332
    names = [
        "accepted",
        "rescued",
        "correction_calls",
        "correction_total_tokens",
        "total_tokens",
        "inference_seconds",
        "accepted_reduction",
        "stopped",
        "type_feedback",
        "role_feedback",
        "quote_edits",
        "quote_success",
    ]
    views = summary["views"]
    held = {k: [views[a][k] for a in ARMS] for k in names}
    for j, arm in enumerate(ARMS):
        assert sum(failures[j].values()) == 550 - held["accepted"][j]
        for metric in ("correction_calls", "total_tokens", "correction_total_tokens"):
            assert (
                sum(int(x[metric]) for x in primary if x["configuration"] == arm)
                == held[metric][j]
            )
    held["depth"] = [[248, 248]] + [
        [views[a + suffix]["accepted"] for a in ARMS]
        for suffix in ("_budget_1", "_budget_2", "")
    ]
    held["genres"] = {
        g: [v[a]["accepted"] for a in ARMS] for g, v in summary["genres"].items()
    }
    held["primary_failures"] = failures
    held["paired"] = counts
    held["family_p"] = summary["comparison"]["p_cluster"]
    held["parent_p"] = sign_test(list(signs[1].values()))
    held["interval_pp"] = [v * 100 for v in summary["comparison"]["intervals"]["gain"]]
    held["informative"] = sum(bool(v) for v in signs[0].values())
    held["physical"] = [summary["physical"][k] for k in ("total_calls", "total_tokens")]
    held["shared"] = summary["shared_calls"]
    calls = {x["id"]: int(x["calls_saved"]) for x in rows(merged / "pairs.csv")}
    stops = rows(merged / "early_stops.csv")
    held["stops"] = []
    for matched in ("True", "False"):
        group = [x for x in stops if x["matched_prefix"] == matched]
        held["stops"].append([len(group), sum(calls[x["id"]] for x in group)])
    path = DEV / "results-v1/research-v2-results.zip"
    assert verify_archive(path, ARCHIVES[2]) == 1593
    with ZipFile(path) as z:
        old = {
            json.loads(x)["document_id"]
            for x in z.read("sources100.jsonl").splitlines()
        }
    prior = [x for x in corpus(root / "corpus") if x["document_id"] in old]
    assert len(prior) == 100 and not ids.intersection(old)
    for key in ("parent", "family"):
        assert not {d[key] for d in docs}.intersection(x[key] for x in prior)
    folder = DEV / "phase5/final"
    bench = rows(folder / "benchmark.csv")
    dev = {
        key: [int(x[key]) for x in bench]
        for key in (
            "accepted",
            "correction_calls",
            "correction_tokens",
            "tokens",
            "accepted_reductions",
        )
    }
    dev["arms"] = [x["arm"] for x in bench]
    dev["depth"] = [
        [int(x["cumulative"]) for x in rows(folder / "depth.csv") if x["arm"] == arm]
        for arm in ("C2", "B5")
    ]
    dev["sources"] = [len({x[key] for x in prior}) for key in ("parent", "family")]
    return {"development": dev, "heldout": held}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print(json.dumps(aggregate(), indent=2))
