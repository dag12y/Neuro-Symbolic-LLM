"""Run frozen correction paths and verify lower budgets using read-only receipts."""

import argparse
import json
import time
from collections import Counter

from common import ROOT, check, fingerprint, read, sha, write
from research_v2.framework import (
    COMBINED,
    CONTROL,
    MATRIX,
    configure,
    evaluate,
    production,
)
from research_v2.journal import (
    Journal,
    StageDeadlineError,
    open_record,
    run_arm,
    seal,
    verify_outcome,
)

ARMS = (CONTROL, COMBINED)
EXPECTED = [
    "3d12b56b1d5a3119a9de828c2f1e34b514dc7ecca13a8d3d84ebddde1e57aee0",
    "9cc59491df625d3f152b116c5ea5edf74695ea1a73fe1f57f6b954d9156b2de5",
]
SAMPLE = "2c9ec9c844a14b6169c15cfc23888a8f66a8063ecab12d1b469013b526173bd8"
MANIFEST = "e72184de7a7b41e84e3bc5242ea2ea30d714123919356cf2f461d0e3ac830c40"
PROTOCOL = "7a7bf3e61b61b092870923d4a53adfc95749bdb98d60dfe3234423e3788b99a2"
SCOPE = ("all", "0", "1")


def inputs(root=ROOT):
    m = read(root / "run_manifest.json")
    for p, h in m["files"].items():
        check(sha(root / p) == h, p)
    check(m["run_id"] == "heldout_v1-" + fingerprint(m["files"])[:20], "Run ID")
    check(
        sha(root / "sentences.jsonl") == SAMPLE
        and sha(root / "dataset_manifest.json") == MANIFEST
        and sha(root / "heldout_v1/PROTOCOL.md") == PROTOCOL,
        "Freeze",
    )
    check(
        [configure(a)["fingerprint"] for a in ARMS] == EXPECTED
        and m["arms"] == [configure(a) for a in ARMS],
        "Arm drift",
    )
    docs = read(root / "dataset_manifest.json")["documents"]
    rows = [json.loads(s) for s in (root / "sentences.jsonl").read_bytes().splitlines()]
    check(len(rows) == len({r["document_id"] for r in rows}) == 550, "Rows")
    for row, meta in zip(rows, docs, strict=True):
        check(
            set(row) == {"document_id", "corpus_id", "source_text"}
            and row["document_id"] == meta["document_id"]
            and sha(row["source_text"]) == meta["sha256"],
            "Source",
        )
    return m, rows, docs


def indices(docs, scope):
    check(scope in SCOPE, "Scope")
    return [i for i, x in enumerate(docs) if scope == "all" or str(x["shard"]) == scope]


def address(out, definition, i, row):
    return out / f"gpu-{i%2}" / f"{i:03}", fingerprint([definition, i, row])


def alias(arm, budget):
    return f"{arm}_budget_{budget}"


def register():
    # Process-local names select the same features with only the budget changed.
    for arm in ARMS:
        for n in (1, 2):
            MATRIX[alias(arm, n)] = (n, MATRIX[arm][1])


def compare_prefix(base, p, budget):
    def links(r):
        return [x["receipt"] for x in r["calls"]]

    def events(r):
        return [(x["raw"], x["errors"], x.get("candidate")) for x in r["events"]]

    check(
        links(p) == links(base)[: budget + 2]
        and events(p) == events(base)[: budget + 1]
        and p["route"] == base["route"],
        "Invalid prefix",
    )
    check(
        p["accepted"]
        == (base["accepted"] if len(base["calls"]) <= budget + 2 else None),
        "Future information",
    )


def document(runtime, folder, stamp, row, gpu, mode, deadline):
    for arm in ARMS:
        base = run_arm(runtime, row, arm, folder, stamp, gpu, mode, deadline)
        for n in (1, 2):
            name = alias(arm, n)
            path = folder / (name + ".result")
            if path.exists():
                continue
            p = evaluate(
                runtime, row, name, Journal(folder, stamp, name, None, readonly=True)
            )
            p["stamp"] = stamp
            compare_prefix(base, p, n)
            seal(path, p)
    seal(folder / "complete", verify(folder, stamp, row))


def verify(folder, stamp, row):
    hashes = {}
    initial = []
    for arm in ARMS:
        base = open_record(folder / (arm + ".result"))
        initial.append([c["receipt"] for c in base["calls"][:2]])
        for n in (3, 1, 2):
            name = arm if n == 3 else alias(arm, n)
            r = base if n == 3 else open_record(folder / (name + ".result"))
            calls = verify_outcome(folder, stamp, row, name, r)
            seen: Counter = Counter()
            for j, c in enumerate(r["calls"]):
                phase = c["phase"]
                key = (phase, c["identity"])
                index = seen[key]
                seen[key] += 1
                expected = (
                    ["routing.json", "initial.json"][j]
                    if j < 2
                    else f"correction-{key[1]}-{index}.json"
                )
                check(
                    c["receipt"] == expected
                    and c["occurrence"] == index
                    and calls[expected]["owner"] in ARMS,
                    "Occurrence mismatch",
                )
            if n != 3:
                compare_prefix(base, r, n)
            hashes[name] = fingerprint(r)
    check(initial[0] == initial[1], "Unpaired start")
    return hashes


def worker(out, gpu, deadline):
    register()
    _, rows, docs = inputs()
    definition = read(out / "definition.json")
    runtime = production(ROOT / "engineering")
    count = 0
    start = time.time()
    for i in indices(docs, definition["scope"]):
        if i % 2 != gpu:
            continue
        folder, stamp = address(out, definition, i, rows[i])
        folder.mkdir(exist_ok=True, parents=True)
        if (folder / "complete").exists():
            check(
                open_record(folder / "complete") == verify(folder, stamp, rows[i]),
                "Checkpoint",
            )
            continue
        if time.time() >= deadline:
            return
        try:
            document(runtime, folder, stamp, rows[i], gpu, definition["mode"], deadline)
        except runtime[0].ModelGenerationError as exc:
            if isinstance(exc.__cause__, StageDeadlineError):
                return
            raise
        count += 1
        write(folder.parent / "progress.json", {"newly_completed": count, "last": i})
        if count % 10 == 0 or count == 1:
            print(
                f"Worker {gpu} completed {count} new pairs in {time.time()-start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    from pathlib import Path

    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("gpu", type=int, choices=(0, 1))
    cli.add_argument("deadline", type=float)
    worker(**vars(cli.parse_args()))
