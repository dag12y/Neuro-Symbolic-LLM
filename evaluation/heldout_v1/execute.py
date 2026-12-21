"""Run or merge predefined samples with independent workers and immutable receipts."""

import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

from common import ROOT, check, read, sha, write
from research_v2.execute import activity, gpu_setup, package, restore

from .paired import SCOPE, indices, inputs


def workers(folder, mode, deadline, snapshot):
    procs = []
    try:
        for gpu in (0, 1):
            env = os.environ | {
                "CUDA_VISIBLE_DEVICES": str(gpu) if mode == "gpu" else "",
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
            }
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "heldout_v1.paired",
                        str(folder),
                        str(gpu),
                        str(deadline),
                    ],
                    cwd=ROOT,
                    env=env,
                )
            )
        next_save = time.time() + 1800
        while True:
            status = [p.poll() for p in procs]
            check(all(s in (None, 0) for s in status), f"Worker failure {status}")
            if status == [0, 0]:
                return
            if time.time() >= next_save:
                snapshot()
                next_save = time.time() + 1800
            time.sleep(2)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
            p.wait()


def start(folder, definition, resume):
    if resume:
        restore(resume, folder)
        check(read(folder / "definition.json") == definition, "Resume identity")
        check(read(folder / "status.json")["status"] != "complete", "Already complete")
    else:
        folder.mkdir()
        write(folder / "definition.json", definition)


def main(args):
    stamp = time.time()
    manifest, rows, docs = inputs()
    mode = "gpu" if args.gpu else "mock"
    dest = Path("/kaggle/working") if args.gpu else args.out.resolve()
    if args.gpu:
        check(dest.is_dir() and args.bundle, "Expected Kaggle and a verified input")
    dest.mkdir(exist_ok=True, parents=True)
    out = ROOT / "active-output" if args.gpu else dest / "records"
    progress = dest / "heldout-progress.zip"
    final = dest / "heldout-results.zip"
    check(
        all(
            not p.exists() for p in (progress, final, out, dest / "heldout-status.json")
        ),
        "Use fresh output",
    )
    definition = {
        "manifest": manifest,
        "bundle": args.bundle,
        "mode": mode,
        "scope": args.scope,
    }
    start(out, definition, args.resume)
    previous = read(out / "status.json") if args.resume else {}
    status = {
        "status": "incomplete",
        "started": stamp,
        "prior_seconds": previous.get("cumulative_seconds", 0),
    }
    write(out / "status.json", status)
    stop = threading.Event()
    servers: list = []
    monitor = None

    def snapshot():
        status["cumulative_seconds"] = status["prior_seconds"] + time.time() - stamp
        write(out / "status.json", status)
        package(out, progress, partial=True)

    try:
        if args.gpu:
            monitor = gpu_setup(out, servers, stop)
        from .report import collect, export

        workers(out, mode, stamp + args.hours * 3600, snapshot)
        results, windows = collect(out, definition, rows, docs)
        status.update(pairs=len(results), expected=len(indices(docs, args.scope)))
        if args.gpu:
            check(monitor and monitor.is_alive(), "GPU monitoring failed")
            for gpu in (0, 1):
                log = (ROOT / f"server-{gpu}.log").read_text(errors="replace").lower()
                check(
                    "truncating input prompt" not in log
                    and "shifting context" not in log,
                    "Context overflow",
                )
        if status["pairs"] == status["expected"]:
            if args.gpu:
                write(out / "gpu_evidence.json", activity(out, windows))
            export(out, results, docs, mode, args.scope == "all")
            status["status"] = "complete"
        else:
            status["status"] = "partial_time_limit"
    except Exception as exc:
        status.update(
            status="failed",
            reason=str(exc)[:512],
            trace=traceback.format_tb(exc.__traceback__),
        )
        if not args.gpu:
            raise
    finally:
        stop.set()
        if monitor:
            monitor.join(timeout=10)
        for proc in servers:
            proc.terminate()
        status["elapsed_seconds"] = time.time() - stamp
        status["cumulative_seconds"] = (
            status["prior_seconds"] + status["elapsed_seconds"]
        )
        write(out / "status.json", status)
        package(out, final)
        write(dest / "heldout-status.json", status)
        print(status, sha(final), flush=True)


def merge(paths, dest):
    from .report import collect, export

    manifest, rows, docs = inputs()
    results: dict = {}
    definitions = []
    wall = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)
        for n, path in enumerate(paths):
            folder = root / str(n)
            restore(path, folder)
            status = read(folder / "status.json")
            d = read(folder / "definition.json")
            check(
                status["status"] == "complete"
                and d["manifest"] == manifest
                and d["scope"] in ("0", "1"),
                "Wrong or partial run",
            )
            if d["mode"] == "gpu":
                check(
                    len(read(folder / "gpu_evidence.json")) == 2, "Missing GPU evidence"
                )
            part, _ = collect(folder, d, rows, docs)
            check(
                set(part) == set(indices(docs, d["scope"]))
                and not results.keys() & part.keys(),
                "Incomplete or duplicate shard",
            )
            results.update(part)
            wall.append(status["cumulative_seconds"])
            definitions.append(d)
        check(
            len(results) == len(rows)
            and definitions[0] | {"scope": definitions[1]["scope"]} == definitions[1],
            "Incompatible shards",
        )
        merged = root / "merged"
        merged.mkdir()
        export(merged, results, docs, definitions[0]["mode"], True)
        write(
            merged / "merge.json",
            {
                "archives": [sha(p) for p in paths],
                "sessions_seconds": wall,
                "definitions": definitions,
            },
        )
        check(not dest.exists(), "Existing destination")
        merged.rename(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    kinds = cli.add_mutually_exclusive_group(required=True)
    kinds.add_argument("--gpu", action="store_true")
    kinds.add_argument("--mock", action="store_true")
    kinds.add_argument("--merge", nargs=2, type=Path)
    cli.add_argument("--scope", choices=SCOPE, default="0")
    cli.add_argument("--out", type=Path, default=ROOT / "mock")
    cli.add_argument("--hours", type=float, default=10.5)
    cli.add_argument("--bundle")
    cli.add_argument("--resume", type=Path)
    args = cli.parse_args()
    check(0 <= args.hours <= 10.5, "Deadline")
    if args.merge:
        merge(args.merge, args.out)
    else:
        main(args)
