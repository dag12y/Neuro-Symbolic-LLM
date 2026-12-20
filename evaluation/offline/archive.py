"""Read and authenticate the frozen receipts without invoking a model."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
OUT = LOCAL / "phase2"
REPORT = OUT / "internal"
RESULT = LOCAL / "archive-v1/paired-results.zip"
INPUT = LOCAL / "input/paired-qwen.zip.bin"
PINS = [
    "60dbd8b844246dc5e158289d4d3f75a0c073f646031021e73172fd56a764d51e",
    "5eb6a0feb85e843fda1d90fc59ad71ad43e5701dae286c33968cec3e1010099c",
    "2db67ecb394c7b9de65794fba3c8222a50c1ce561bbe990839f5ea62763d7c43",
]
ARMS = ["B0", "B1", "B2", "B3", "B4", "B5"]
BUDGET = dict(zip(ARMS, [0, 1, 1, 2, 3, 4], strict=True))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fp(obj):
    return sha(key(obj).encode())


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    for p, pin in zip([RESULT, INPUT], PINS[:2], strict=True):
        require(sha(p.read_bytes()) == pin, str(p))
    with ZipFile(RESULT) as z, ZipFile(INPUT) as b:
        checks = {
            line.split("  ", 1)[1]: line[:64]
            for line in z.read("SHA256SUMS").decode().splitlines()
        }
        run = json.loads(z.read("run_manifest.json"))
        require(
            run.pop("bundle_sha256") == PINS[1]
            and run == json.loads(b.read("run_manifest.json")),
            "run identity",
        )
        for stream, pins, extra in [
            (z, checks, "SHA256SUMS"),
            (b, run["files"], "run_manifest.json"),
        ]:
            require(
                sorted(stream.namelist()) == sorted([*pins, extra]), "unexpected files"
            )
            for n, h in pins.items():
                require(sha(stream.read(n)) == h, n)
        for label, meta in run["sources"].items():
            tree = subprocess.check_output(
                ["git", "rev-parse", meta["commit"] + "^{tree}"], cwd=ROOT, text=True
            ).strip()
            require(tree == meta["tree"], "source tree")
            files = {
                n.split("/", 1)[1]: h
                for n, h in run["files"].items()
                if n.startswith(label + "/")
            }
            require(fp(files) == meta["sha256"], label)
            for rel, h in files.items():
                require(
                    sha(
                        subprocess.check_output(
                            ["git", "show", meta["commit"] + ":" + rel], cwd=ROOT
                        )
                    )
                    == h,
                    rel,
                )
        data = b.read("sources100.jsonl")
        ds = json.loads(b.read("dataset_manifest.json"))
        rows = [json.loads(line) for line in data.splitlines()]
        require(
            sha(data) == PINS[2] == ds["sample_sha256"]
            and ds == json.loads(z.read("dataset_manifest.json")),
            "dataset",
        )
        require(
            len(rows) == len({r["document_id"] for r in rows}) == 100,
            "source population",
        )
        for r, d in zip(rows, ds["documents"], strict=True):
            require(
                r["document_id"] == d["document_id"]
                and sha(r["source_text"].encode()) == d["sha256"],
                "source identity",
            )
        print(
            "Verified",
            len(checks),
            "result files,",
            len(run["files"]),
            "input manifest entries, pinned sources and 100 ordered documents.",
            flush=True,
        )
        return rows


def folder(i):
    return f"gpu-{i%2}/{i:03}/"


def replay(rows):
    """Replay only authenticated receipt copies. Empty fake queues fail on cache miss."""
    with (
        tempfile.TemporaryDirectory(dir=OUT) as tmp,
        ZipFile(RESULT) as z,
        ZipFile(INPUT) as b,
    ):
        work = Path(tmp)
        b.extractall(work)
        for name in z.namelist():
            if name.startswith("gpu-") and "/B" in name and name.endswith(".json"):
                z.extract(name, work / "copies")
        code = """from pathlib import Path
from common import verify
from runner import run
run(verify(),Path('copies').resolve(),mocks=[{} for _ in range(100)])"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=work,
            check=True,
            env=os.environ
            | {
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        for i in range(len(rows)):
            for f in [a + ".result" for a in ARMS] + ["request_difference.json"]:
                name = folder(i) + f
                lhs = json.loads(z.read(name))
                rhs = json.loads((work / "copies" / name).read_text())
                for v in [lhs, rhs]:
                    v.pop("parse_elapsed", None)
                require(lhs == rhs, name)
        print(
            "All 600 production results and 100 initial request deltas match, excluding elapsed time."
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    source = verify()
    if "--replay" in sys.argv:
        replay(source)
