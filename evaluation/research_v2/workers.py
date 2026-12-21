"""Pinned processes for each implementation, sequential arms per document and worker."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from common import ROOT, check, fingerprint, write

from research_v2.framework import CONTROL, MATRIX, UPSTREAM, ZERO, production
from research_v2.journal import (
    StageDeadlineError,
    open_record,
    run_arm,
    seal,
    verify_outcome,
)


def service(label, gpu):
    runtime = production(ROOT / label)
    print("ready", flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        folder = Path(job.pop("folder"))
        names = job.pop("names")
        try:
            for name in names:
                if time.time() >= job["deadline"]:
                    print("paused", flush=True)
                    break
                run_arm(runtime, name=name, folder=folder, gpu=gpu, **job)
                if name == CONTROL:
                    for n in [1, 2]:
                        run_arm(
                            runtime, name=name, folder=folder, gpu=gpu, prefix=n, **job
                        )
            else:
                print("ok", flush=True)
        except runtime[0].ModelGenerationError as exc:
            if not isinstance(exc.__cause__, StageDeadlineError):
                raise
            print("paused", flush=True)


@contextmanager
def process(label, gpu, mode):
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(gpu) if mode == "gpu" else "",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    with subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", "research_v2.workers", label, str(gpu)],
        env=env,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        assert proc.stdout and proc.stdin
        check(proc.stdout.readline().strip() == "ready", label + " startup")
        try:
            yield proc
        finally:
            proc.stdin.close()
            proc.wait()


def address(out, run, index, row):
    return out / f"gpu-{index%2}" / f"{index:03}", fingerprint([run, index, row])


def verify_document(folder, stamp, row, names):
    links = {}
    initial = None
    accepted = None
    for name in names:
        for stem in [name] + (
            ["engineering_prefix_1", "engineering_prefix_2"] if name == CONTROL else []
        ):
            result = open_record(folder / (stem + ".result"))
            verify_outcome(folder, stamp, row, name, result)
            start = [c["response_hash"] for c in result["calls"][:2]]
            if initial is None:
                initial = start
            check(start == initial, "Shared start mismatch")
            if name == ZERO and result["accepted"]:
                accepted = result["accepted"]["extraction"]
            if accepted and name != UPSTREAM:
                check(
                    result["accepted"]
                    and result["accepted"]["extraction"] == accepted
                    and len(result["calls"]) == 2,
                    "Initially valid extraction changed",
                )
            links[stem] = fingerprint(result)
    return {"stamp": stamp, "records": links}


def shard(gpu, rows, out, run, names, mode, deadline, snapshot):
    root = out / f"gpu-{gpu}"
    root.mkdir(exist_ok=True)
    start = time.time()
    newly = 0
    groups = {
        "engineering": [a for a in names if a != UPSTREAM] or [ZERO],
        "upstream": [UPSTREAM] if UPSTREAM in names else [],
    }
    with ExitStack() as stack:
        engines = {}
        for i in range(gpu, len(rows), 2):
            row = rows[i]
            folder, stamp = address(out, run, i, row)
            folder.mkdir(exist_ok=True)
            marker = folder / "complete"
            if marker.exists():
                check(
                    open_record(marker) == verify_document(folder, stamp, row, names),
                    "Broken checkpoint",
                )
                continue
            if time.time() >= deadline:
                return
            for label, arms in groups.items():
                if not arms:
                    continue
                if label not in engines:
                    engines[label] = stack.enter_context(process(label, gpu, mode))
                proc = engines[label]
                job = {
                    "row": row,
                    "folder": str(folder),
                    "stamp": stamp,
                    "names": arms,
                    "mode": mode,
                    "deadline": deadline,
                }
                proc.stdin.write(json.dumps(job) + "\n")
                proc.stdin.flush()
                status = proc.stdout.readline().strip()
                if status == "paused":
                    return
                check(status == "ok", f"Worker {gpu} {label} failed at {i}")
            seal(marker, verify_document(folder, stamp, row, names))
            newly += 1
            elapsed = time.time() - start
            write(
                root / "progress.json",
                {"last": i, "newly_completed": newly, "elapsed": elapsed},
            )
            if newly == 1 or newly % 5 == 0:
                print(
                    f"Worker {gpu} through {i}, {newly} new, {elapsed:.1f}s, {3600*newly/elapsed:.1f} docs/h, ETA {elapsed/newly*((len(rows)-1-i)//2)/60:.1f} min",
                    flush=True,
                )
            if newly % 10 == 0 and snapshot:
                snapshot()


def execute(rows, out, run, mode, deadline, names=None, snapshot=None):
    names = list(MATRIX) if names is None else names
    check(
        names and len(names) == len(set(names)) and set(names) <= set(MATRIX),
        "Configuration selection",
    )
    out.mkdir(parents=True, exist_ok=True)
    key = {"run": run, "rows": fingerprint(rows), "names": names, "mode": mode}
    header = out / "stage.json"
    if header.exists():
        check(open_record(header) == key, "Incompatible stage")
    else:
        check(not list(out.iterdir()), "Unidentified output")
        seal(header, key)
    with ThreadPoolExecutor(2) as pool:
        tasks = [
            pool.submit(shard, g, rows, out, key, names, mode, deadline, snapshot)
            for g in [0, 1]
        ]
        for t in tasks:
            t.result()
    return key


if __name__ == "__main__":
    service(sys.argv[1], int(sys.argv[2]))
