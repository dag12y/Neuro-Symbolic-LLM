"""Verify the submitted package, join durable receipts and replay without a backend."""

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from common import (
    DIGEST,
    DIST,
    GGUF,
    MODEL,
    ROOT,
    RUNTIME,
    SAMPLE,
    check,
    read,
    sha,
    write,
)
from common import fingerprint as fp

from research_v2.framework import (
    MATRIX,
    SETTINGS,
    UPSTREAM,
    configure,
    evaluate,
    identity,
    production,
)
from research_v2.journal import same_initial
from research_v2.pins import PINS

BASE = ROOT / ".local/research_v2"
ARCHIVE = BASE / "results-v1/research-v2-results.zip"
BUNDLE = BASE / "input/correction-research-v2.zip.bin"
NOTEBOOK = ROOT / "research_v2/kernel/correction_research.ipynb"
VERSION = "8d88ea560a9020309e647ecf2d716aa825c89665"
RUN = "research_v2-27e90f8da1640f44480e"
HASHES = {
    ARCHIVE: "5df96b27e455b8256a5ad785af1c219ebcc2db26bcd04e1ff321726f0b19e1a2",
    BUNDLE: "4e2345ee9ad65bd185ad4f7658cc9c6f5df8496e6ee83b268eb7cf344163f29d",
    NOTEBOOK: "5ac6044466a8917c52db07ee47a69aa82e5dbd931b2c1c034d9c025b21a202a7",
}
ARMS = dict(zip("C0 C1 C2 B1 B2 B3 B4 B5".split(), MATRIX, strict=True))
LABELS = dict(
    zip(
        ARMS,
        [
            "No correction",
            "Upstream",
            "Engineering",
            "Stop on repeat",
            "Quote repair",
            "Type feedback",
            "Role feedback",
            "Combined",
        ],
        strict=True,
    )
)
EXPERIMENTS = list(ARMS)[3:]
PREFIX = ["engineering_prefix_1", "engineering_prefix_2"]
COMBOS = {
    "stop_type": ("repeat", "type"),
    "stop_role": ("repeat", "role"),
    "type_role": ("type", "role"),
    "without_quote": ("repeat", "type", "role"),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def validate_pairs(records, ids, names):
    pairs = [(r["document_id"], r["configuration"]) for r in records]
    check(
        len(ids) == len(set(ids))
        and len(pairs) == len(set(pairs))
        and set(pairs) == {(d, n) for d in ids for n in names},
        "Missing or duplicate pairs",
    )


def inventory(z, hashes, extra):
    check(sorted(z.namelist()) == sorted([*hashes, extra]), "Archive membership")
    for n, h in hashes.items():
        check(sha(z.read(n)) == h, n)


def verify():
    for p, h in HASHES.items():
        check(sha(p) == h, str(p))
    with ZipFile(ARCHIVE) as z, ZipFile(BUNDLE) as b:
        checks = {s[66:]: s[:64] for s in z.read("SHA256SUMS").decode().splitlines()}
        inventory(z, checks, "SHA256SUMS")
        run = json.loads(z.read("run_manifest.json"))
        manifest = json.loads(b.read("run_manifest.json"))
        inventory(b, manifest["files"], "run_manifest.json")
        check(
            run["manifest"] == manifest
            and run["bundle"] == HASHES[BUNDLE]
            and manifest["run_id"] == RUN
            and run["mode"] == "gpu"
            and run["stages"] == ["primary"],
            "Execution identity",
        )
        check(
            [
                run[x]
                for x in (
                    "model",
                    "digest",
                    "gguf",
                    "runtime",
                    "runtime_sha",
                    "settings",
                )
            ]
            == [MODEL, DIGEST, GGUF, RUNTIME, DIST, SETTINGS],
            "Model or runtime",
        )
        configs = [configure(n) for n in MATRIX]
        check(
            run["names"] == list(MATRIX)
            and manifest["configurations"] == configs
            and run["configuration_hash"] == fp(configs),
            "Arms",
        )
        for label, pin in PINS.items():
            info = manifest["sources"][label]
            check(
                info["commit"] == pin
                and info["tree"] == git("rev-parse", pin + "^{tree}").decode().strip(),
                label,
            )
            files = {
                k.split("/", 1)[1]: v
                for k, v in manifest["files"].items()
                if k.startswith(label + "/")
            }
            check(
                fp(files) == info["sha256"]
                and all(
                    sha(git("show", pin + ":" + rel)) == v for rel, v in files.items()
                ),
                label,
            )
        for n in b.namelist():
            if n.endswith(".py") and not n.startswith(("engineering/", "upstream/")):
                check(
                    b.read(n)
                    == git("show", VERSION + ":evaluation/" + n)
                    == (ROOT / n).read_bytes(),
                    n,
                )
        data = z.read("sources100.jsonl")
        rows = [json.loads(line) for line in data.splitlines()]
        ds = json.loads(z.read("dataset_manifest.json"))
        check(
            sha(data) == SAMPLE == ds["sample_sha256"]
            and data == b.read("sources100.jsonl")
            and ds == json.loads(b.read("dataset_manifest.json")),
            "Sample",
        )
        for r, ref in zip(rows, ds["documents"], strict=True):
            check(
                r["document_id"] == ref["document_id"]
                and sha(r["source_text"]) == ref["sha256"],
                "Source order",
            )
        ids = [r["document_id"] for r in rows]
        check(
            len(ids) == 100
            and sorted(Counter(d.split("-")[0] for d in ids).values()) == [20] * 5,
            "Genres",
        )
        status = json.loads(z.read("status.json"))
        check(
            status == read(ARCHIVE.with_name("research-v2-status.json"))
            and status["status"] == "complete"
            and status["stages"]["primary"]["complete"],
            "Incomplete",
        )
        env = json.loads(
            z.read(next(n for n in z.namelist() if n.endswith("/environment.json")))
        )
        check(
            env["phase"] == "ready"
            and len(env["placement"]) == 2
            and all(
                p["digest"] == DIGEST
                and p["details"]["quantization_level"] == "Q4_K_M"
                and p["size_vram"] >= p["size"] > 0
                and p["context_length"] == 32768
                for p in env["placement"]
            ),
            "Placement",
        )
        gpu = json.loads(z.read("primary/gpu_evidence.json"))
        check(
            len({x["first"]["uuid"] for x in gpu}) == 2
            and all(
                x["samples"]
                and x["peak"] > 0
                and env["devices"][x["gpu"]][1] == "Tesla T4"
                for x in gpu
            ),
            "GPU evidence",
        )
        outcomes = [
            json.loads(x) for x in z.read("primary/outcomes.jsonl").splitlines()
        ]
        validate_pairs(outcomes, ids, list(MATRIX))
        secondary = list(
            csv.DictReader(
                io.StringIO(z.read("primary/secondary_prefixes.csv").decode())
            )
        )
        validate_pairs(secondary, ids, PREFIX)

        def sealed(path):
            record = json.loads(z.read("primary/" + path))
            check(record["hash"] == fp(record["data"]), path)
            return record["data"]

        key = sealed("stage.json")
        check(
            key
            == {"run": fp(run), "rows": fp(rows), "names": list(MATRIX), "mode": "gpu"},
            "Stage",
        )
        for worker in range(2):
            progress = json.loads(z.read(f"primary/gpu-{worker}/progress.json"))
            check(
                progress["last"] == 98 + worker and progress["newly_completed"] == 50,
                "Worker",
            )
        documents = []
        for i, row in enumerate(rows):
            folder = f"gpu-{i%2}/{i:03}/"
            stamp = fp([key, i, row])
            links = {}
            physical = {}
            arms = {}
            for name in [*MATRIX, *PREFIX]:
                r = sealed(folder + name + ".result")
                links[name] = fp(r)
                prefix = name in PREFIX
                expected = ARMS["C2"] if prefix else name
                check(
                    r["stamp"] == stamp
                    and r["source_hash"] == fp(row)
                    and r["document_id"] == ids[i]
                    and r["config_hash"] == configure(expected)["fingerprint"],
                    "Checkpoint",
                )
                if prefix:
                    [view] = [
                        x
                        for x in secondary
                        if x["document_id"] == ids[i] and x["configuration"] == name
                    ]
                    check(
                        view["accepted"] == str(bool(r["accepted"]))
                        and int(view["total_calls"]) == len(r["calls"]),
                        "Secondary result",
                    )
                else:
                    check(
                        outcomes[i * 8 + list(MATRIX).index(name)] == r,
                        "Merged outcome",
                    )
                seen: Counter = Counter()
                for j, link in enumerate(r["calls"]):
                    file = link["receipt"]
                    if file not in physical:
                        physical[file] = sealed(folder + file)
                    c = physical[file]
                    q = link.get("virtual_request", c["request"])
                    resp = c["response"]
                    if "virtual_request" in link:
                        check(
                            expected == UPSTREAM and j == 1,
                            "Unexpected shared extraction",
                        )
                        same_initial(q, c["request"])
                    phase = ("routing", "initial")[j] if j < 2 else "correction"
                    occ = seen[phase, identity(q)]
                    seen[phase, identity(q)] += 1
                    check(
                        c["stamp"] == stamp
                        and phase == c["index_phase"] == link["phase"]
                        and link["index"] == j
                        and c["occurrence"] == link["occurrence"] == occ,
                        "Occurrence",
                    )
                    check(
                        file
                        == (
                            phase + ".json"
                            if j < 2
                            else f"correction-{identity(q)}-{occ}.json"
                        ),
                        "Receipt identity",
                    )
                    check(
                        identity(q) == link["identity"]
                        and fp(resp) == link["response_hash"]
                        and sha(q["prompt"]) == link["prompt_hash"]
                        and fp(q["format"]) == link["schema_hash"],
                        "Link",
                    )
                    check(
                        resp["done"]
                        and resp["model"] == q["model"] == MODEL
                        and q["options"] == SETTINGS["options"]
                        and not q["think"]
                        and not q["stream"]
                        and c["ended"] >= c["started"],
                        "Generation",
                    )
                arms[name] = r
            check(
                sealed(folder + "complete") == {"stamp": stamp, "records": links},
                "Commit marker",
            )
            check(
                set(physical)
                == {
                    p.split("/")[-1]
                    for p in z.namelist()
                    if p.startswith("primary/" + folder) and p.endswith(".json")
                },
                "Orphan receipt",
            )
            documents.append((row, arms, physical))
        samples = list(
            csv.DictReader(
                io.StringIO(
                    z.read(
                        next(n for n in z.namelist() if n.endswith("gpu_samples.csv"))
                    ).decode()
                )
            )
        )
        for worker in range(2):
            intervals = [
                (c["started"], c["ended"])
                for _, _, calls in documents[worker::2]
                for c in calls.values()
            ]
            hits = [
                s
                for s in samples
                if s["uuid"] == env["devices"][worker][2]
                and int(s["utilization_pct"]) > 0
                and any(start <= float(s["epoch"]) <= end for start, end in intervals)
            ]
            check(len(hits) == gpu[worker]["samples"], "GPU samples")
        return documents, {
            "status": status,
            "run": run,
            "environment": env,
            "gpus": gpu,
            "verified": len(checks),
        }


class MissingResponseError(Exception):
    pass


def trial(runtime, row, physical, name):
    seen: Counter = Counter()
    missing = []

    def provide(j, q):
        occurrence = seen[identity(q)]
        seen[identity(q)] += 1
        file = (
            ("routing.json", "initial.json")[j]
            if j < 2
            else f"correction-{identity(q)}-{occurrence}.json"
        )
        if file not in physical:
            missing.append(
                {"index": j, "request_hash": identity(q), "occurrence": occurrence}
            )
            raise MissingResponseError
        c = physical[file]
        if j == 1 and name == UPSTREAM:
            same_initial(q, c["request"])
        else:
            check(q == c["request"], "Divergent request")
        return c["response"], {"receipt": file, "occurrence": occurrence}

    try:
        r = evaluate(runtime, row, name, provide)
    except runtime[0].ModelGenerationError:
        if not missing:
            raise
        return {"missing": missing[0]}
    if name == UPSTREAM:
        for j, event in enumerate(r["events"]):
            answer = physical[r["calls"][j + 1]["receipt"]]["response"]["response"]
            event["raw"] = json.loads(runtime[0].clean_model_output(answer))
    return r


def prefix_check(r, full, budget):
    check(
        "missing" not in r and len(r["calls"]) == min(len(full["calls"]), 2 + budget),
        "Prefix length",
    )
    check(
        r["accepted"]
        == (full["accepted"] if len(full["calls"]) <= 2 + budget else None),
        "Prefix acceptance",
    )
    check(len(r["events"]) == min(len(full["events"]), 1 + budget), "Prefix events")
    for x, y in zip(r["events"], full["events"][: 1 + budget], strict=True):
        check((x["raw"], x["errors"]) == (y["raw"], y["errors"]), "Prefix validation")
    check(
        [x["identity"] for x in r["calls"]]
        == [x["identity"] for x in full["calls"][: 2 + budget]],
        "Prefix requests",
    )


def replay(label, output):
    """Run each source pin in a separate interpreter with receipt-only transport."""
    docs, _ = verify()
    with tempfile.TemporaryDirectory(dir=output) as tmp, ZipFile(BUNDLE) as z:
        for n in z.namelist():
            if n.startswith(label + "/"):
                z.extract(n, tmp)
        runtime = production(Path(tmp) / label)
        results = []
        for row, arms, calls in docs:
            for code, name in ARMS.items():
                if (name == UPSTREAM) != (label == "upstream"):
                    continue
                r = trial(runtime, row, calls, name)
                stored = arms[name]
                check(
                    "missing" not in r
                    and all(
                        r[k] == stored[k] for k in r if k not in ("elapsed", "calls")
                    ),
                    "Parser replay " + row["document_id"] + code,
                )
                check(len(r["calls"]) == len(stored["calls"]), "Replay count")
                if code in EXPERIMENTS + ["C2"]:
                    for budget in (1, 2):
                        alias = f"{code}_budget{budget}"
                        with patch.dict(MATRIX, {alias: (budget, MATRIX[name][1])}):
                            p = trial(runtime, row, calls, alias)
                        prefix_check(p, stored, budget)
                        if code == "C2":
                            check(
                                all(
                                    p[k] == arms[PREFIX[budget - 1]][k]
                                    for k in (
                                        "accepted",
                                        "events",
                                        "error",
                                        "state",
                                        "route",
                                    )
                                ),
                                "Secondary replay",
                            )
                        results.append(compact(row, alias, p))
            if label == "engineering":
                for alias, features in COMBOS.items():
                    with patch.dict(MATRIX, {alias: (3, features)}):
                        results.append(
                            compact(row, alias, trial(runtime, row, calls, alias))
                        )
        write(
            output / (label + "_replay.json"),
            {"verified": 100 if label == "upstream" else 700, "views": results},
        )


def compact(row, name, r):
    meta = {"id": row["document_id"], "view": name}
    if "missing" in r:
        return meta | r
    return meta | {
        "accepted": bool(r["accepted"]),
        "extraction": fp(r["accepted"]["extraction"]) if r["accepted"] else None,
        "receipts": [x["receipt"] for x in r["calls"]],
    }


def run_replay(output):
    for label in ["upstream", "engineering"]:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "research_v2.analysis.evidence",
                label,
                str(output),
            ],
            cwd=ROOT,
            env=os.environ | {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
            check=True,
        )


if __name__ == "__main__":
    replay(sys.argv[1], Path(sys.argv[2]))
