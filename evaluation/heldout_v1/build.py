"""Create a local allowlisted, private package with the original evaluation modules."""

import json
import tempfile
import zipfile
from pathlib import Path

from common import (
    DIGEST,
    GGUF,
    IMAGE,
    MODEL,
    ROOT,
    RUNTIME,
    check,
    fingerprint,
    sha,
    write,
)
from prepare import git
from research_v2.framework import configure
from research_v2.pins import extract

from .freeze import FROZEN
from .paired import ARMS, inputs
from .screen import BASE

VERSION = "8d88ea560a9020309e647ecf2d716aa825c89665"
NAME = "dagmyibabe/qwen3-8b-heldout-correction"
BINARY = "heldout-comparison.zip.bin"
HERE = Path(__file__).parent


def build(dest):
    dest.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        sources = extract(root)
        files = {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        }
    for module in [
        "common",
        "launch",
        "runner",
        "metrics",
        *[
            "research_v2/" + k
            for k in "__init__ framework early_stopping quote_repair type_aware role_aware journal environment workers report execute".split()
        ],
    ]:
        name = module + ".py"
        files[name] = git("show", VERSION + ":evaluation/" + name)
        check(files[name] == (ROOT / name).read_bytes(), name)
    for name in ["__init__.py", "paired.py", "execute.py", "report.py", "PROTOCOL.md"]:
        files["heldout_v1/" + name] = (HERE / name).read_bytes()
    for name in [
        "sentences.jsonl",
        "dataset_manifest.json",
        "LICENSE-EWT.txt",
        "NOTICE.txt",
    ]:
        files[name] = (FROZEN / name).read_bytes()
    pins = {k: sha(v) for k, v in files.items()}
    manifest = {
        "run_id": "heldout_v1-" + fingerprint(pins)[:20],
        "files": pins,
        "sources": sources,
        "harness": VERSION,
        "arms": [configure(a) for a in ARMS],
        "model": MODEL,
        "digest": DIGEST,
        "gguf": GGUF,
        "runtime": RUNTIME,
        "image": IMAGE,
    }
    files["run_manifest.json"] = json.dumps(manifest, indent=1).encode()
    with zipfile.ZipFile(dest / BINARY, "w") as z:
        for name, data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    write(
        dest / "dataset-metadata.json",
        {
            "id": NAME + "-inputs",
            "title": "Qwen3 8B Heldout Correction Inputs",
            "isPrivate": True,
            "licenses": [{"name": "other"}],
        },
    )
    with (
        zipfile.ZipFile(dest / BINARY) as z,
        tempfile.TemporaryDirectory(dir=dest) as td,
    ):
        check(set(z.namelist()) == set(files), "Inventory")
        z.extractall(td)
        inputs(Path(td))
    return manifest["run_id"], sha(dest / BINARY)


def notebook(digest):
    folder = HERE / "kernel"
    folder.mkdir(exist_ok=True)
    code = f"""import hashlib, subprocess, sys, tempfile, zipfile
from pathlib import Path
scope = "0"  # Choose "1" for the other fixed shard or "all" for the full design.
resume = None  # Optional path to a verified partial archive for this same scope.
[bundle] = Path("/kaggle/input").rglob("{BINARY}")
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
if digest != "{digest}":
    raise ValueError("Input digest mismatch")
work = Path(tempfile.mkdtemp(prefix="heldout-"))
with zipfile.ZipFile(bundle) as z:
    z.extractall(work)
cmd = [sys.executable, "-B", "-u", "-m", "heldout_v1.execute", "--gpu", "--scope", scope, "--bundle", digest]
if resume:
    cmd.extend(["--resume", str(resume)])
subprocess.run(cmd, cwd=work, check=True)
"""
    compile(code, "cell", "exec")
    write(
        folder / "comparison.ipynb",
        {
            "nbformat": 4,
            "nbformat_minor": 4,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                }
            },
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": code.splitlines(True),
                }
            ],
        },
    )
    write(
        folder / "kernel-metadata.json",
        {
            "id": NAME,
            "title": "Qwen3 8B Heldout Correction",
            "code_file": "comparison.ipynb",
            "kernel_type": "notebook",
            "language": "python",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "docker_image": IMAGE,
            "dataset_sources": [NAME + "-inputs"],
            "kernel_sources": [],
            "model_sources": [],
            "competition_sources": [],
        },
    )


if __name__ == "__main__":
    run, digest = build(BASE / "input")
    notebook(digest)
    print(run, digest)
