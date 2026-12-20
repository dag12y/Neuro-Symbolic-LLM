"""Rebuild only the allowlisted input and private notebook. Never submit."""

import json
import subprocess
import zipfile

from common import (
    COMMITS,
    DATA,
    IMAGE,
    NAME,
    ROOT,
    check,
    fingerprint,
    sha,
    verify,
    write,
)

BUILD = ROOT / ".local"
INPUT = BUILD / "input"
KERNEL = ROOT / "kernel"
SOURCE = (
    """
parser/__init__.py parser/grammar/__init__.py parser/grammar/atomese.py
parser/ontology/__init__.py parser/ontology/catalog.py
parser/ontology/bundles/semantic-extraction-v1.yaml
parser/semantic/__init__.py parser/semantic/semantic_parser.py parser/semantic/backends.py
parser/semantic/catalog_prompt.py parser/semantic/normalization.py parser/semantic/schema.py
parser/semantic/output_cleanup.py parser/semantic/metta_renderer.py
""".split()
    + [
        f"parser/ontology/{x}.yaml"
        for x in "general discourse upper lexical program proof narrative".split()
    ]
    + [
        f"configs/parser_config/{x}.yaml"
        for x in "parser_prompt general_prompt discourse_prompt atomese_grammar".split()
    ]
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT.parent)


def build():
    INPUT.mkdir(parents=True, exist_ok=True)
    KERNEL.mkdir(exist_ok=True)
    files = {
        name: (ROOT / name).read_bytes()
        for name in ("common.py", "engine.py", "runner.py", "metrics.py", "launch.py")
    }
    sources = {}
    for label, commit in COMMITS.items():
        selected = {name: git("show", commit + ":" + name) for name in SOURCE}
        sources[label] = {
            "commit": commit,
            "tree": git("rev-parse", commit + "^{tree}").decode().strip(),
            "sha256": fingerprint({n: sha(b) for n, b in selected.items()}),
        }
        files.update({label + "/" + name: b for name, b in selected.items()})
    for name in ("manifest.json", "sources100.jsonl", "LICENSE-EWT.txt"):
        files["dataset_manifest.json" if name == "manifest.json" else name] = git(
            "show", DATA + ":data/semantic_evaluation/" + name
        )
    files["NOTICE.txt"] = (
        b"English Web Treebank, Universal Dependencies UD_English-EWT contributors. CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/\nSampled text fields from revision 4dc8e10cf32352e11ab2c46e024b19853b91546e. See dataset_manifest.json and LICENSE-EWT.txt. Project source for private evaluation only.\n"
    )
    pins = {name: sha(data) for name, data in files.items()}
    manifest = {
        "run_id": "qwen3-8b-" + fingerprint(pins)[:16],
        "sources": sources,
        "dataset_commit": DATA,
        "files": pins,
        "image": IMAGE,
    }
    files["run_manifest.json"] = json.dumps(manifest, indent=2).encode()
    bundle = INPUT / "paired-qwen.zip.bin"
    with zipfile.ZipFile(bundle, "w") as z:
        for name, data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    unpack = BUILD / "payload"
    with zipfile.ZipFile(bundle) as z:
        z.extractall(unpack)
    check(
        {p.relative_to(unpack).as_posix() for p in unpack.rglob("*") if p.is_file()}
        == set(files),
        "Unlisted files",
    )
    verify(unpack)
    write(
        INPUT / "dataset-metadata.json",
        {
            "id": NAME + "-inputs",
            "title": "Qwen3 8B Correction Evaluation Inputs",
            "licenses": [{"name": "other"}],
            "isPrivate": True,
        },
    )
    write(
        KERNEL / "kernel-metadata.json",
        {
            "id": NAME,
            "title": "Qwen3 8B Correction Evaluation",
            "code_file": "evaluate.ipynb",
            "kernel_type": "notebook",
            "language": "python",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "enable_tpu": False,
            "machine_shape": "NvidiaTeslaT4",
            "docker_image": IMAGE,
            "dataset_sources": [NAME + "-inputs"],
            "kernel_sources": [],
            "competition_sources": [],
            "model_sources": [],
        },
    )
    code = f"""import hashlib, subprocess, sys, tempfile, zipfile
from pathlib import Path
[bundle] = Path("/kaggle/input").rglob("paired-qwen.zip.bin")
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
if digest != "{sha(bundle)}":
    raise ValueError("Evaluation bundle mismatch")
work = Path(tempfile.mkdtemp(prefix="qwen-paired-"))
with zipfile.ZipFile(bundle) as archive:
    archive.extractall(work)
subprocess.run([sys.executable, "-B", "-u", "launch.py", digest], cwd=work, check=True)
"""
    compile(code, "evaluate.ipynb", "exec")
    write(
        KERNEL / "evaluate.ipynb",
        {
            "nbformat": 4,
            "nbformat_minor": 4,
            "metadata": {
                "kernelspec": {
                    "name": "python3",
                    "language": "python",
                    "display_name": "Python 3",
                }
            },
            "cells": [
                {
                    "cell_type": "code",
                    "metadata": {},
                    "source": code.splitlines(True),
                    "execution_count": None,
                    "outputs": [],
                }
            ],
        },
    )
    for folder, names in [
        (INPUT, {bundle.name, "dataset-metadata.json"}),
        (KERNEL, {"kernel-metadata.json", "evaluate.ipynb"}),
    ]:
        check({p.name for p in folder.iterdir()} == names, "Unexpected upload content")
    print(manifest["run_id"], sha(bundle), sources, len(files))


if __name__ == "__main__":
    build()
