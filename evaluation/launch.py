"""Kaggle coordinator. Archive verified records even after partial execution."""

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from common import (
    CONFIG,
    DIGEST,
    DIST,
    GGUF,
    HOSTS,
    MODEL,
    PACKAGES,
    ROOT,
    RUNTIME,
    check,
    endpoint,
    read,
    sha,
    verify,
    write,
)
from runner import run

from metrics import checksums, merge

WORK = Path("/kaggle/working")
OUT = WORK / "paired"
START = time.time()


def capture(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def install():
    deps = ROOT / "deps"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            str(deps),
            "-q",
            "--disable-pip-version-check",
            *[f"{k}=={v}" for k, v in PACKAGES.items()],
        ],
        check=True,
        timeout=900,
    )
    os.environ["PYTHONPATH"] = str(deps)
    versions = json.loads(
        capture(
            sys.executable,
            "-c",
            "import importlib.metadata as m,json;print(json.dumps({k:m.version(k) for k in "
            + repr([*PACKAGES, "torch", "numpy", "tokenizers"])
            + "}))",
        )
    )
    check(all(versions[k] == v for k, v in PACKAGES.items()), "Dependency mismatch")
    if not shutil.which("zstd"):
        sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]
        for args in [["update"], ["install", "-y", "zstd"]]:
            subprocess.run([*sudo, "apt-get", "-qq", *args], check=True, timeout=300)
    archive = ROOT / "ollama.tar.zst"
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-all-errors",
            "-C",
            "-",
            "-o",
            str(archive),
            f"https://github.com/ollama/ollama/releases/download/v{RUNTIME}/ollama-linux-amd64.tar.zst",
        ],
        check=True,
        timeout=1800,
    )
    check(sha(archive) == DIST, "Runtime checksum mismatch")
    (ROOT / "runtime").mkdir()
    subprocess.run(
        ["tar", "--zstd", "-xf", str(archive), "-C", str(ROOT / "runtime")], check=True
    )
    archive.unlink()
    return versions


def load(gpu, servers):
    host = HOSTS[gpu]
    binary = ROOT / "runtime/bin/ollama"
    env = os.environ | {
        "OLLAMA_MODELS": str(ROOT / "models"),
        "OLLAMA_HOST": host,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_KEEP_ALIVE": "30m",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_NO_CLOUD": "1",
    }
    with (ROOT / f"server-{gpu}.log").open("w") as log:
        proc = subprocess.Popen(
            [binary, "serve"], env=env, stdout=log, stderr=subprocess.STDOUT
        )
        servers.append(proc)
    for _ in range(90):
        check(proc.poll() is None, "Server exited")
        try:
            check(endpoint(host, "version")["version"] == RUNTIME, "Wrong Ollama")
            break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("Server startup")
    if gpu == 0:
        with (ROOT / "download.log").open("w") as log:
            subprocess.run(
                [binary, "pull", MODEL],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=2400,
            )
        check(
            sha(ROOT / "models/blobs" / ("sha256-" + GGUF)) == GGUF, "Weights mismatch"
        )
    check(
        any(
            m["name"] == MODEL and m["digest"] == DIGEST
            for m in endpoint(host, "tags")["models"]
        ),
        "Wrong model",
    )
    endpoint(
        host,
        "generate",
        {
            "model": MODEL,
            "prompt": "",
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {"num_ctx": 32768},
        },
    )
    [model] = endpoint(host, "ps")["models"]
    check(
        model["digest"] == DIGEST
        and model["size_vram"] >= model["size"] > 0
        and model["context_length"] == 32768
        and model["details"]["quantization_level"] == "Q4_K_M",
        "Invalid accelerator placement",
    )
    print(
        f"GPU {gpu} on {host} verified full residency {model['size_vram']} bytes",
        flush=True,
    )
    return model


def sample(stop):
    with (OUT / "gpu_samples.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["epoch", "gpu", "uuid", "utilization_pct", "used_mib", "free_mib"]
        )
        while not stop.is_set():
            lines = capture(
                "nvidia-smi",
                "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            )
            for line in lines.splitlines():
                writer.writerow([time.time(), *map(str.strip, line.split(","))])
            file.flush()
            stop.wait(2)


def evidence(out):
    with (out / "gpu_samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    stats = []
    for i in (0, 1):
        intervals = []
        for path in (out / f"gpu-{i}").glob("*/B*-*.json"):
            call = read(path)
            intervals.append((call["started"], call["ended"]))
        active = [
            s
            for s in samples
            if int(s["gpu"]) == i
            and int(s["utilization_pct"]) > 0
            and any(a <= float(s["epoch"]) <= b for a, b in intervals)
        ]
        check(active, f"Missing GPU {i} inference evidence")
        stats.append(
            {
                "gpu": i,
                "active_samples": len(active),
                "peak_pct": max(int(s["utilization_pct"]) for s in active),
                "first": active[0],
            }
        )
    write(out / "gpu_evidence.json", stats)
    print("GPU samples during requests", stats, flush=True)


def package(out):
    checksums(out)
    archive = out.parent / "paired-results.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out))
    with ZipFile(archive) as z:
        check(z.testzip() is None, "Damaged result package")
    print(archive.name, sha(archive), flush=True)


def main(bundle):
    OUT.mkdir()
    status = {"status": "incomplete", "started": START, "phase": "integrity"}
    stop = threading.Event()
    servers = []
    monitor = None
    try:
        rows = verify()
        for name in ("dataset_manifest.json", "NOTICE.txt", "LICENSE-EWT.txt"):
            shutil.copy(ROOT / name, OUT / name)
        manifest = read(ROOT / "run_manifest.json")
        write(OUT / "run_manifest.json", manifest | {"bundle_sha256": bundle})
        write(OUT / "configuration.json", CONFIG)
        print(
            manifest["run_id"],
            "verified 100 sources and pinned parser bundles",
            flush=True,
        )
        status["phase"] = "runtime"
        inventory = capture(
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,memory.free,driver_version",
            "--format=csv,noheader",
        )
        print(inventory, flush=True)
        check(
            len(inventory.splitlines()) == 2
            and all("Tesla T4" in line for line in inventory.splitlines()),
            "Requires two Tesla T4 GPUs",
        )
        versions = install()
        write(
            OUT / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "gpus": inventory,
                "versions": versions,
            },
        )
        status["phase"] = "load"
        placement = [load(gpu, servers) for gpu in (0, 1)]
        meta = endpoint(HOSTS[0], "show", {"model": MODEL})
        write(
            OUT / "model_manifest.json",
            {
                "model": MODEL,
                "digest": DIGEST,
                "gguf": GGUF,
                "tokenizer": "embedded Qwen3 GGUF",
                "runtime": RUNTIME,
                "runtime_sha256": DIST,
                "ports": HOSTS,
                "placement": placement,
                "parameters": meta.get("parameters"),
                "template": meta.get("template"),
                "info": meta.get("model_info"),
                "settings": CONFIG,
            },
        )
        status["phase"] = "evaluation"
        monitor = threading.Thread(target=sample, args=(stop,), daemon=True)
        monitor.start()
        run(rows, OUT, START + 10.5 * 3600)
        status["phase"] = "merge"
        summary = merge(rows, OUT, time.time() - START)
        evidence(OUT)
        for gpu in range(2):
            log = (ROOT / f"server-{gpu}.log").read_text(errors="replace").lower()
            check(
                "truncating input prompt" not in log and "shifting context" not in log,
                "Context overflow",
            )
        status.update(
            status="complete" if summary["complete"] else "partial_time_limit",
            phase="finalized",
        )
    except Exception as error:
        # Return a downloadable failure report even on workers where failed sessions discard outputs.
        status.update(
            error=type(error).__name__,
            message=str(error)[:500],
            frames=traceback.format_tb(error.__traceback__),
        )
        print("INCOMPLETE", status, flush=True)
    finally:
        stop.set()
        if monitor:
            monitor.join(timeout=15)
        for proc in servers:
            proc.terminate()
        status.update(
            elapsed_seconds=time.time() - START,
            completed_docs=len(list(OUT.glob("gpu-*/*/complete"))),
        )
        write(OUT / "status.json", status)
        package(OUT)
        # Leave only the archive and top-level reports in the notebook output.
        # Thousands of individual request files can exceed notebook file limits.
        shutil.move(OUT, ROOT / "archived")
        shutil.copy(ROOT / "archived/status.json", WORK / "status.json")
        if (ROOT / "archived/experiment_summary.md").exists():
            shutil.copy(
                ROOT / "archived/experiment_summary.md", WORK / "experiment_summary.md"
            )
        print(
            "Final evaluation status",
            status["status"],
            status["completed_docs"],
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
