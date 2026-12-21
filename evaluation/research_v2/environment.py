"""Check the Kaggle coordinator and isolated parser processes before evaluation."""

import csv
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import launch
from common import HOSTS, ROOT, RUNTIME, check, write


def probe_statistics():
    """Exercise both statistical functions in the reporting interpreter."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="A NumPy version.*")
        import numpy
        import scipy
        from scipy.stats import beta, binomtest

        check(
            binomtest(4, 6).pvalue == 0.6875
            and numpy.isclose(beta.ppf(0.5, 2, 2), 0.5),
            "Invalid SciPy statistics",
        )
    return {"numpy": numpy.__version__, "scipy": scipy.__version__}


def statistics():
    # Probe in a fresh process so a broken binary import cannot poison the coordinator.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from research_v2.environment import probe_statistics; probe_statistics()",
        ],
        timeout=90,
    )
    if result.returncode:
        print("Installing isolated NumPy/SciPy wheels for reporting", flush=True)
        target = ROOT / "statistics-deps"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                "--target",
                str(target),
                "numpy==2.5.5",
                "scipy==1.18.1",
            ],
            check=True,
            timeout=600,
        )
        sys.path.insert(0, str(target))
    return {**probe_statistics(), "isolated_fallback": bool(result.returncode)}


def devices():
    inventory = launch.capture(
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    )
    rows = list(csv.reader(inventory.splitlines(), skipinitialspace=True))
    check(
        len(rows) == 2
        and [r[0] for r in rows] == ["0", "1"]
        and all(r[1] == "Tesla T4" for r in rows)
        and rows[0][2] != rows[1][2],
        f"Expected two distinct Tesla T4s, found {inventory}",
    )
    return rows


def resources():
    """Require headroom over the observed 9.3 GiB footprint on each T4."""
    check(sys.version_info >= (3, 12), "Requires Python 3.12 or later")
    work = Path("/kaggle/working")
    with tempfile.TemporaryFile(dir=work) as probe:
        probe.write(b"ok")
        probe.flush()
    free = shutil.disk_usage(ROOT).free
    check(free >= 12 * 2**30, f"Need 12 GiB of temporary storage, found {free} bytes")
    check(shutil.disk_usage(work).free >= 2**30, "Need 1 GiB free in /kaggle/working")
    rows = devices()
    check(
        all(int(r[4]) >= 10240 for r in rows), f"Need 10 GiB free per T4, found {rows}"
    )
    check(len(set(HOSTS)) == 2, "Separate server endpoints required")
    return {"temporary_bytes_free": free, "devices": rows}


def downloads():
    """Probe only the services used by the pinned installation."""
    for url in [
        "https://pypi.org/simple/transformers/",
        f"https://github.com/ollama/ollama/releases/download/v{RUNTIME}/ollama-linux-amd64.tar.zst",
        "https://registry.ollama.ai/v2/library/qwen3/manifests/8b",
    ]:
        subprocess.run(
            [
                "curl",
                "-fsSIL" if url.endswith(".zst") else "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "30",
                "-o",
                os.devnull,
                url,
            ],
            check=True,
            timeout=130,
        )


def check_parsers():
    # Use the same dependency path as the workers, one interpreter per source pin.
    for pin in ("engineering", "upstream"):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from common import ROOT; from research_v2.framework import production; "
                f"sp, _, _ = production(ROOT / '{pin}'); sp.SourceDocument.model_json_schema()",
            ],
            env=os.environ | {"HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""},
            check=True,
            timeout=120,
        )


def prepare(folder, servers):
    """Persist the current startup step even if a dependency or server fails."""
    evidence: dict = {"python": sys.version, "manifest_verified": True}

    def phase(label):
        print("Preflight", label, flush=True)
        evidence["phase"] = label
        write(folder / "environment.json", evidence)

    phase("local resources")
    evidence.update(resources())
    phase("download connectivity")
    downloads()
    phase("statistical functions")
    evidence["reporting"] = statistics()
    phase("parser dependencies and Ollama distribution")
    evidence["versions"] = launch.install()
    phase("parser imports and schemas")
    check_parsers()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    evidence["placement"] = []
    before = devices()
    for i, host in enumerate(HOSTS):
        phase(f"Ollama worker {i} on {host}")
        model = launch.load(i, servers)
        after = devices()
        # load() verifies the exact weights and full VRAM placement. Check which
        # device actually acquired the model before starting the next server.
        check(
            int(before[i][4]) - int(after[i][4]) >= model["size_vram"] / 2**20 * 0.8,
            f"Worker {i} did not load on its assigned GPU",
        )
        evidence["placement"].append(model)
        evidence["devices_after_load"] = after
        before = after
    check(
        len(servers) == 2 and all(p.poll() is None for p in servers),
        "Ollama worker exited",
    )
    phase("ready")
