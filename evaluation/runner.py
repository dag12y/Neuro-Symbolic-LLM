"""Two independent shards. Never send GPU jobs from an offline replay."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from common import BUDGETS, ROOT, check, fingerprint, read, write


@contextmanager
def engine(label, gpu):
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
    }
    with subprocess.Popen(
        [sys.executable, "-B", "-u", str(ROOT / "engine.py"), label, str(gpu)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            check(proc.stdout.readline().strip() == "ready", label + " import failed")
            yield proc
        finally:
            proc.stdin.close()
            proc.wait()


def shard(gpu, rows, out, deadline, mocks):
    folder = out / f"gpu-{gpu}"
    folder.mkdir(exist_ok=True)
    assigned = list(range(gpu, len(rows), 2))
    with ExitStack() as stack:
        engines = [
            stack.enter_context(engine(label, gpu))
            for label in ["engineering", "upstream"]
        ]
        start = time.time()
        done = 0
        for index in assigned:
            row = rows[index]
            directory = folder / f"{index:03}"
            directory.mkdir(exist_ok=True)
            marker = directory / "complete"
            identity = fingerprint(
                [row, read(ROOT / "run_manifest.json")["run_id"], bool(mocks)]
            )
            if marker.exists():
                check(read(marker) == identity, "Incompatible checkpoint")
                continue
            if time.time() >= deadline:
                break
            job = {
                "directory": str(directory),
                "row": row,
                "mock": mocks[index] if mocks else None,
            }
            for proc in engines:
                proc.stdin.write(json.dumps(job) + "\n")
                proc.stdin.flush()
                check(
                    proc.stdout.readline().strip() == "ok",
                    f"Parser failure on GPU {gpu} row {index}",
                )
            check(
                all((directory / (arm + ".result")).exists() for arm in BUDGETS),
                "Incomplete record",
            )
            write(marker, identity)
            done += 1
            if done == 1:
                print(
                    f"GPU {gpu} first document passed production replay checks",
                    flush=True,
                )
            elapsed = time.time() - start
            remain = len(assigned) - assigned.index(index) - 1
            print(
                f"GPU {gpu} line {index+1} complete, {elapsed:.1f}s elapsed", flush=True
            )
            if done == 5 or done % 10 == 0:
                print(
                    f"GPU {gpu} {done*3600/elapsed:.2f} docs/h, ETA {remain*elapsed/done/60:.1f} min",
                    flush=True,
                )


def run(rows, out, deadline=float("inf"), mocks=None):
    check(mocks or len(rows) == 100, "Live run requires 100 rows")
    with ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(shard, gpu, rows, out, deadline, mocks) for gpu in range(2)
        ]
        for future in futures:
            future.result()
