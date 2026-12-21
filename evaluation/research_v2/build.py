"""Freeze allowlisted benchmark inputs and a private notebook. No remote operations."""

import argparse
import json
import tempfile
import zipfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from common import DATA, IMAGE, NAME, ROOT, check, fingerprint, read, sha, verify, write
from prepare import git

from research_v2.framework import MATRIX, configure
from research_v2.pins import extract

BASE = ROOT / ".local/research_v2"
SLUG = NAME.split("/")[0] + "/qwen3-8b-correction-research-v2"
DIR = ROOT / "research_v2"
KERNEL = DIR / "kernel"
BUNDLE = "correction-research-v2.zip.bin"
MODULES = "__init__ framework early_stopping quote_repair type_aware role_aware journal workers report environment execute".split()


def heldout(rows, development):
    check(
        len(rows) == 100
        and Counter(r["document_id"].split("-")[0] for r in rows)
        == Counter(
            {g: 20 for g in ["answers", "email", "reviews", "weblog", "newsgroup"]}
        ),
        "Need 20 sources per genre",
    )
    ids = {r["document_id"] for r in development}

    def clean(x):
        return " ".join(x["source_text"].casefold().split())

    texts = [clean(r) for r in development]
    for r in rows:
        text = clean(r)
        check(
            set(r) == {"document_id", "corpus_id", "source_text"}
            and r["corpus_id"] == "universal_dependencies_en_ewt"
            and r["document_id"] not in ids
            and text,
            "Overlapping or invalid held-out row",
        )
        for other in texts:
            m = SequenceMatcher(None, text, other, autojunk=False)
            check(
                m.quick_ratio() < 0.90 or m.ratio() < 0.90,
                "Duplicate or near-duplicate text",
            )
        texts.append(text)
        ids.add(r["document_id"])


def freeze(root, extra=None):
    sources = extract(root)
    for name in ["common", "launch", "runner", "metrics"]:
        (root / (name + ".py")).write_bytes((ROOT / (name + ".py")).read_bytes())
    (root / "research_v2").mkdir(exist_ok=True)
    for name in MODULES:
        rel = Path("research_v2") / (name + ".py")
        (root / rel).write_bytes((ROOT / rel).read_bytes())
    for name in ("manifest.json", "sources100.jsonl", "LICENSE-EWT.txt"):
        (
            root / ("dataset_manifest.json" if name == "manifest.json" else name)
        ).write_bytes(git("show", DATA + ":data/semantic_evaluation/" + name))
    (root / "NOTICE.txt").write_text(
        "English Web Treebank, UD_English-EWT contributors, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ . See dataset_manifest.json and LICENSE-EWT.txt. Private project source.\n"
    )
    if extra:
        rows = [json.loads(line) for line in extra.read_bytes().splitlines()]
        heldout(
            rows,
            [
                json.loads(line)
                for line in (root / "sources100.jsonl").read_bytes().splitlines()
            ],
        )
        (root / "heldout.jsonl").write_bytes(extra.read_bytes())
    files = {
        p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()
    }
    manifest = {
        "run_id": "research_v2-" + fingerprint(files)[:20],
        "sources": sources,
        "dataset_commit": DATA,
        "files": files,
        "image": IMAGE,
        "configurations": [configure(k) for k in MATRIX],
    }
    write(root / "run_manifest.json", manifest)
    verify(root)
    return manifest


def build(extra=None):
    dest = BASE / "input"
    dest.mkdir(exist_ok=True, parents=True)
    KERNEL.mkdir(exist_ok=True)
    bundle = dest / BUNDLE
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        root = Path(tmp)
        manifest = freeze(root, extra)
        with zipfile.ZipFile(bundle, "w") as z:
            for name in sorted([*manifest["files"], "run_manifest.json"]):
                z.writestr(
                    zipfile.ZipInfo(name),
                    (root / name).read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
    write(
        dest / "dataset-metadata.json",
        {
            "id": SLUG + "-inputs",
            "title": "Qwen3 8B Correction Research V2 Inputs",
            "licenses": [{"name": "other"}],
            "isPrivate": True,
        },
    )
    meta = read(ROOT / "kernel/kernel-metadata.json")
    meta.update(
        id=SLUG,
        title="Qwen3 8B Correction Research V2",
        code_file="correction_research.ipynb",
        dataset_sources=[SLUG + "-inputs"],
        is_private=True,
    )
    write(KERNEL / "kernel-metadata.json", meta)
    code = f"""import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

if sys.version_info < (3, 12):
    raise RuntimeError("Expected Python 3.12 or later")
INCLUDE_HELDOUT = False
# Optional path to a private snapshot with the same execution identity.
RESUME_ZIP = None
[bundle] = Path("/kaggle/input").rglob("{BUNDLE}")
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
if digest != "{sha(bundle)}":
    raise ValueError("Input bundle mismatch")
root = Path(tempfile.mkdtemp(prefix="correction-research-"))
with zipfile.ZipFile(bundle) as archive:
    archive.extractall(root)
options = ["--heldout"] if INCLUDE_HELDOUT else []
if RESUME_ZIP:
    options.extend(["--resume", str(RESUME_ZIP)])
subprocess.run(
    [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "research_v2.execute",
        "--gpu",
        "--bundle",
        digest,
        *options,
    ],
    cwd=root,
    check=True,
)
status = Path("/kaggle/working/research-v2-status.json")
print(status.read_text())
"""
    nb = read(ROOT / "kernel/evaluate.ipynb")
    nb["cells"] = [
        {
            "cell_type": "code",
            "metadata": {},
            "source": code.splitlines(True),
            "execution_count": None,
            "outputs": [],
        }
    ]
    compile(code, "correction_research.ipynb", "exec")
    write(KERNEL / meta["code_file"], nb)
    check(
        {p.name for p in KERNEL.iterdir()}
        == {"kernel-metadata.json", meta["code_file"]}
        and {p.name for p in dest.iterdir()} == {BUNDLE, "dataset-metadata.json"},
        "Unexpected upload inventory",
    )
    print(manifest["run_id"], sha(bundle), len(manifest["files"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--heldout", type=Path)
    build(cli.parse_args().heldout)
