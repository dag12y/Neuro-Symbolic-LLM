"""Validate the private distribution and reconcile the completed synthetic record set."""

import csv
import io
import json
import re
from zipfile import ZipFile

from common import HOSTS, check, read, sha

from research_v2.build import BASE, BUNDLE, KERNEL, SLUG
from research_v2.framework import COMBINED, CONTROL, MATRIX, QUOTE, REPEAT, ROLE, TYPE
from research_v2.journal import open_record


def distribution():
    bundle = BASE / "input" / BUNDLE
    kernel = read(KERNEL / "kernel-metadata.json")
    meta = read(bundle.parent / "dataset-metadata.json")
    check(
        kernel["id"] == SLUG
        and kernel["is_private"] is True
        and meta["isPrivate"] is True
        and kernel["dataset_sources"] == [meta["id"]],
        "Visibility or linkage",
    )
    check(
        kernel["enable_gpu"]
        and kernel["machine_shape"] == "NvidiaTeslaT4"
        and len(set(HOSTS)) == 2,
        "Accelerator settings",
    )
    nb = read(KERNEL / kernel["code_file"])
    check(
        nb["nbformat"] == 4 and len(nb["cells"]) == 1 and not nb["cells"][0]["outputs"],
        "Notebook format",
    )
    source = "".join(nb["cells"][0]["source"])
    compile(source, kernel["code_file"], "exec")
    check(
        BUNDLE in source and sha(bundle) in source and "--gpu" in source, "Notebook pin"
    )
    with ZipFile(bundle) as z:
        m = json.loads(z.read("run_manifest.json"))
        check(
            sorted(z.namelist()) == sorted([*m["files"], "run_manifest.json"]),
            "Bundle inventory",
        )
        for name, h in m["files"].items():
            content = z.read(name)
            check(
                sha(content) == h
                and not any(
                    x in name
                    for x in [
                        ".git/",
                        ".env",
                        "private/",
                        "phase2/",
                        "history.json",
                        "annotations",
                        "secret",
                        "token.txt",
                    ]
                ),
                "Unexpected file " + name,
            )
            check(
                not re.search(rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----", content)
                and not any(
                    t in content
                    for t in [
                        b"github_pat_",
                        b"KAGGLE_KEY=",
                        b"HF_TOKEN=",
                    ]
                ),
                "Credential material",
            )
            if name.endswith(".py"):
                compile(content, name, "exec")
    return bundle


def inspect(dest):
    with ZipFile(dest / "research-v2-results.zip") as z:
        entries = {s[66:]: s[:64] for s in z.read("SHA256SUMS").decode().splitlines()}
        check(
            sorted(z.namelist()) == sorted([*entries, "SHA256SUMS"])
            and all(sha(z.read(n)) == h for n, h in entries.items()),
            "Archive integrity",
        )
        status = json.loads(z.read("status.json"))
        check(status["status"] == "complete", "Incomplete")
        outcomes = [
            json.loads(line) for line in z.read("primary/outcomes.jsonl").splitlines()
        ]
        sources = [
            json.loads(line)["document_id"]
            for line in z.read("sources100.jsonl").splitlines()
        ]
        expected = {(d, a) for d in sources for a in MATRIX}
        check(
            len(expected) == len(outcomes) == 800
            and {(r["document_id"], r["configuration"]) for r in outcomes} == expected,
            "Pair inventory",
        )
        prefixes = list(
            csv.DictReader(
                io.StringIO(z.read("primary/secondary_prefixes.csv").decode())
            )
        )
        check(
            len(prefixes) == 200
            and {(r["document_id"], r["configuration"]) for r in prefixes}
            == {(d, f"engineering_prefix_{i}") for d in sources for i in (1, 2)},
            "Prefix inventory",
        )
        summary = json.loads(z.read("primary/summary.json"))
        check(
            sum(r["p_holm"] is not None for r in summary["comparisons"]) == 5
            and all(
                s["accepted"] + s["rejected"] == 100 for s in summary["configurations"]
            ),
            "Comparison family or document totals",
        )
        check(
            summary["mode"] == "mock" and summary["complete"], "Expected mock results"
        )
        for i, doc in enumerate(sources):
            folder = dest / "records/primary" / f"gpu-{i%2}" / f"{i:03}"
            check(
                len(open_record(folder / "complete")["records"]) == 10,
                "Expected primary and two secondary views",
            )
            group = [r for r in outcomes if r["document_id"] == doc]
            check(
                len({tuple(x["response_hash"] for x in r["calls"][:2]) for r in group})
                == 1,
                "Different shared start",
            )
            for r in group:
                check(
                    len({x["receipt"] for x in r["calls"]}) == len(r["calls"]),
                    "Duplicate physical occurrence",
                )
        logical = sum(len(r["calls"]) for r in outcomes)
        physical = len(
            [
                n
                for n in entries
                if n.startswith("primary/gpu-")
                and n.endswith(".json")
                and n.count("/") == 3
            ]
        )
        check(
            logical == summary["logical_calls_completed"]
            and physical == summary["physical_calls"]
            and logical - physical == summary["shared_calls_completed"]
            and summary["physical_cost"]["total_tokens"] == physical * 120,
            "Call accounting",
        )
        configs = {d["configuration"]: d for d in summary["configurations"]}
        for a, k in [
            (REPEAT, "stopped"),
            (QUOTE, "quote_success"),
            (TYPE, "type_feedback"),
            (ROLE, "role_feedback"),
        ]:
            check(
                configs[a][k] > 0
                and configs[COMBINED][k] > 0
                and configs[CONTROL][k] == 0,
                "Isolation",
            )
        print(
            "Mock verification",
            status,
            len(entries),
            "checksums,",
            logical,
            "logical calls,",
            physical,
            "physical mocks",
        )


if __name__ == "__main__":
    b = distribution()
    inspect(BASE / ("check-" + sha(b)[:9]) / "mock")
