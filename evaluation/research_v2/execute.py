"""Run a verified local simulation or an explicitly selected private GPU session."""

import argparse
import csv
import json
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import launch
from common import (
    DIGEST,
    DIST,
    GGUF,
    HOSTS,
    MODEL,
    ROOT,
    RUNTIME,
    check,
    endpoint,
    fingerprint,
    read,
    sha,
    verify,
    write,
)

from research_v2.framework import MATRIX, SETTINGS, configure
from research_v2.report import merge
from research_v2.workers import execute


def package(out, target, partial=False):
    """Package immutable receipts and retain only verified completion boundaries."""
    tmp = target.with_suffix(".pending")
    hashes = []
    paths = [p for p in out.rglob("*") if p.is_file() and p.suffix != ".pending"]
    # Concurrent progress snapshots can rebuild outcomes from immutable receipts.
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for p in sorted(paths):
            if partial and (p.name == "complete" or p.suffix == ".result"):
                continue
            rel = p.relative_to(out).as_posix()
            data = p.read_bytes()
            archive.writestr(rel, data)
            hashes.append(sha(data) + "  " + rel)
        archive.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
    with ZipFile(tmp) as archive:
        check(archive.testzip() is None, "Archive verification")
    tmp.replace(target)


def restore(archive, out):
    check(not out.exists(), "Fresh destination required")
    with ZipFile(archive) as z:
        entries = {s[66:]: s[:64] for s in z.read("SHA256SUMS").decode().splitlines()}
        check(
            sorted(z.namelist()) == sorted([*entries, "SHA256SUMS"]),
            "Archive inventory",
        )
        for name, digest in entries.items():
            check(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and sha(z.read(name)) == digest,
                "Unsafe or damaged snapshot",
            )
        for name in entries:
            z.extract(name, out)


def activity(out, windows):
    samples: list[dict] = []
    for file in out.glob("samples-*/gpu_samples.csv"):
        with file.open() as stream:
            samples.extend(csv.DictReader(stream))
    proof: list[dict] = []
    for gpu in (0, 1):
        live = [
            r
            for r in samples
            if r["gpu"] == str(gpu)
            and float(r["utilization_pct"]) > 0
            and any(a <= float(r["epoch"]) <= b for a, b in windows[gpu])
        ]
        check(live, "No active inference samples for worker " + str(gpu))
        proof.append(
            {
                "gpu": gpu,
                "samples": len(live),
                "peak": max(int(r["utilization_pct"]) for r in live),
                "first": live[0],
            }
        )
    check(
        proof[0]["first"]["uuid"] != proof[1]["first"]["uuid"],
        "Expected separate devices",
    )
    return proof


def gpu_setup(out, servers, stop):
    inventory = launch.capture(
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.free,driver_version",
        "--format=csv,noheader",
    )
    check(
        len(inventory.splitlines()) == 2 and inventory.count("Tesla T4") == 2,
        "Requires two T4s",
    )
    print(inventory, flush=True)
    versions = launch.install()
    placement = [launch.load(i, servers) for i in (0, 1)]
    folder = out / ("samples-" + str(time.time_ns()))
    folder.mkdir()
    write(
        folder / "environment.json",
        {
            "python": sys.version,
            "devices": inventory,
            "versions": versions,
            "placement": placement,
        },
    )
    write(folder / "model.json", endpoint(HOSTS[0], "show", {"model": MODEL}))
    launch.OUT = folder
    thread = threading.Thread(target=launch.sample, args=(stop,), daemon=True)
    thread.start()
    return thread


def main(args):
    start = time.time()
    rows = verify()
    manifest = read(ROOT / "run_manifest.json")
    check(
        manifest["configurations"] == [configure(k) for k in MATRIX],
        "Configuration drift",
    )
    mode = "gpu" if args.gpu else "mock"
    if mode == "gpu":
        check(
            Path("/kaggle/working").is_dir() and args.bundle,
            "GPU mode requires a verified Kaggle bundle",
        )
    dest = Path("/kaggle/working") if args.gpu else args.out
    dest.mkdir(parents=True, exist_ok=True)
    out = ROOT / "active-output" if args.gpu else dest / "records"
    final = dest / "research-v2-results.zip"
    partial = dest / "research-v2-progress.zip"
    check(
        not out.exists() and not final.exists() and not partial.exists(),
        "Choose fresh output paths",
    )
    stages = {"primary": rows}
    if args.heldout:
        check("heldout.jsonl" in manifest["files"], "No frozen held-out dataset")
        stages["heldout"] = [
            json.loads(x) for x in (ROOT / "heldout.jsonl").read_bytes().splitlines()
        ]
    names = args.configuration or list(MATRIX)
    definition = {
        "manifest": manifest,
        "bundle": args.bundle,
        "mode": mode,
        "names": names,
        "stages": list(stages),
        "settings": SETTINGS,
        "configuration_hash": fingerprint([configure(n) for n in names]),
        "model": MODEL,
        "digest": DIGEST,
        "gguf": GGUF,
        "runtime": RUNTIME,
        "runtime_sha": DIST,
        "ports": HOSTS,
        "tokenizer": "embedded Qwen3 GGUF",
    }
    if args.resume:
        restore(args.resume, out)
        check(
            read(out / "run_manifest.json") == definition, "Resume fingerprint mismatch"
        )
        check(read(out / "status.json")["status"] != "complete", "Run already complete")
    else:
        out.mkdir()
        write(out / "run_manifest.json", definition)
        for name in [
            "sources100.jsonl",
            "dataset_manifest.json",
            "NOTICE.txt",
            "LICENSE-EWT.txt",
        ] + (["heldout.jsonl"] if args.heldout else []):
            shutil.copy(ROOT / name, out / name)
    status: dict = {"status": "incomplete", "started": start, "stages": {}}
    write(out / "status.json", status)
    deadline = start + args.hours * 3600
    stop = threading.Event()
    monitor = None
    servers: list = []
    lock = threading.Lock()

    def snapshot():
        if lock.acquire(blocking=False):
            try:
                package(out, partial, True)
            finally:
                lock.release()

    try:
        if args.gpu:
            monitor = gpu_setup(out, servers, stop)
        for stage, data in stages.items():
            current = out / stage
            t = time.time()
            key = execute(
                data, current, fingerprint(definition), mode, deadline, names, snapshot
            )
            result, windows = merge(data, current, key, time.time() - t)
            status["stages"][stage] = {
                k: result[k]
                for k in [
                    "complete",
                    "documents",
                    "outcomes",
                    "physical_calls",
                    "logical_calls_completed",
                    "wall_seconds",
                ]
            }
            if not result["complete"]:
                status["status"] = "partial_time_limit"
                break
            if args.gpu:
                check(monitor and monitor.is_alive(), "GPU monitor stopped")
                write(current / "gpu_evidence.json", activity(out, windows))
                for i in (0, 1):
                    log = (ROOT / f"server-{i}.log").read_text(errors="replace").lower()
                    check(
                        "truncating input prompt" not in log
                        and "shifting context" not in log,
                        "Context overflow",
                    )
            write(out / "status.json", status)
            package(out, partial)
        else:
            status["status"] = "complete"
    except Exception as exc:
        status.update(
            status="failed",
            failure=str(exc)[:512],
            frames=traceback.format_tb(exc.__traceback__),
        )
        if not args.gpu:
            raise
    finally:
        stop.set()
        if monitor:
            monitor.join(timeout=10)
        for proc in servers:
            proc.terminate()
        status["elapsed_seconds"] = time.time() - start
        write(out / "status.json", status)
        package(out, final)
        write(dest / "research-v2-status.json", status)
        print(status, sha(final), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    kind = cli.add_mutually_exclusive_group(required=True)
    kind.add_argument("--gpu", action="store_true")
    kind.add_argument("--mock", action="store_true")
    cli.add_argument("--configuration", choices=list(MATRIX), action="append")
    cli.add_argument("--out", type=Path, default=ROOT / "dry-run")
    cli.add_argument("--bundle")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--heldout", action="store_true")
    cli.add_argument("--hours", type=float, default=10.5)
    main(cli.parse_args())
