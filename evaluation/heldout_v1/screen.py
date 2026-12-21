"""Collect historical identifiers and normalization keys locally. No model access."""

import io
import json
import os
import re
import tarfile
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

from common import DATA, ROOT, SAMPLE, check, sha, write
from prepare import git

BASE = ROOT / ".local/heldout_v1"
GENRES = ("answers", "email", "newsgroup", "reviews", "weblog")
SEED = 6190321
ID = re.compile(r"(?:answers|email|newsgroup|reviews|weblog)-[\w.%-]+?-\d{4}(?!\d)")
TEXT = re.compile(
    r"""["'](?:source_text|sentence|sourceText|source_sentence)["']\s*:\s*("(?:[^"\\]|\\.)*")"""
)
TYPES = {
    ".json",
    ".jsonl",
    ".csv",
    ".txt",
    ".md",
    ".log",
    ".yaml",
    ".yml",
    ".tsv",
    ".py",
    ".html",
    ".ipynb",
    ".result",
    ".conllu",
}
LIMIT = 64 * 1024**2


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def group(parent):
    if parent.startswith("newsgroup-"):
        match = re.search(r"_([\da-f]{16})_ENG_", parent, re.I)
        if match:
            return "thread-" + match[1].lower()
    return parent.removesuffix("_ans") if parent.startswith("answers-") else parent


def historical():
    """Screen identified project data, prompts, tests, research branches and archives."""
    raw = git("show", DATA + ":data/semantic_evaluation/sources100.jsonl")
    check(sha(raw) == SAMPLE, "Development sample")
    dev = [json.loads(x) for x in raw.splitlines()]
    ids = {x["document_id"] for x in dev}
    texts = {x["source_text"] for x in dev}
    inventory = []
    skipped = []
    seen = set()

    def consume(label, data, depth=0):
        digest = sha(data)
        if digest in seen:
            return
        seen.add(digest)
        path = Path(label)
        if data.startswith(b"PK\x03\x04") and depth < 2:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for item in z.infolist():
                    if item.file_size <= LIMIT and Path(
                        item.filename
                    ).suffix in TYPES | {".zip", ".bin"}:
                        consume(label + "!" + item.filename, z.read(item), depth + 1)
            return
        if path.suffix not in TYPES:
            return
        s = data.decode(errors="replace")
        found = set(ID.findall(s))
        sources = set()
        for m in TEXT.finditer(s):
            try:
                sources.add(json.loads(m[1]))
            except json.JSONDecodeError:
                continue
        if path.suffix == ".conllu":
            sources.update(
                line[9:] for line in s.splitlines() if line.startswith("# text = ")
            )
        if path.suffix == ".csv" and "source_text" in s.partition("\n")[0]:
            import csv

            for record in csv.DictReader(io.StringIO(s)):
                if record.get("source_text"):
                    sources.add(record["source_text"])
        if path.suffix in (".py", ".yaml", ".md") and any(
            x in label.lower() for x in ("parser", "prompt", "semantic", "test_")
        ):
            sources.update(
                re.findall(
                    r"""(?:source_text\s*=\s*|source_text:\s*|text:\s*)["']([^"'\n]{20,600})["']""",
                    s,
                )
            )
        if found or sources:
            inventory.append([label, digest, len(found), len(sources)])
        ids.update(found)
        texts.update(sources)

    home = Path.home()
    inputs = [
        *(home / "Work").glob("Neuro-Symbolic-LLM*"),
        *(home / "Downloads").glob("semantic*"),
        *(home / "Downloads").glob("m5*.zip"),
    ]
    for root in sorted(inputs):
        for parent, dirs, files in (
            os.walk(root) if root.is_dir() else [(str(root.parent), [], [root.name])]
        ):
            dirs[:] = [
                k
                for k in dirs
                if k
                not in {
                    ".git",
                    ".venv",
                    "node_modules",
                    "__pycache__",
                    ".mypy_cache",
                    "deps",
                    "llama.cpp-b12973",
                    "site-packages",
                    "heldout_v1",
                    ".pytest_cache",
                    ".ruff_cache",
                    "target",
                    "venv",
                }
            ]
            for name in sorted(files):
                p = Path(parent) / name
                if p.suffix not in TYPES | {".zip", ".bin"} or p.is_symlink():
                    continue
                if p.stat().st_size > LIMIT:
                    skipped.append(str(p))
                else:
                    consume(str(p), p.read_bytes())
    for p in sorted((home / "Backups").glob("Neuro-Symbolic-LLM-*/artifacts.tar.gz")):
        with tarfile.open(p, "r|gz") as archive:
            for item in archive:
                if (
                    item.isfile()
                    and Path(item.name).suffix in TYPES | {".zip", ".bin"}
                    and item.size <= LIMIT
                ):
                    stream = archive.extractfile(item)
                    if stream:
                        consume(str(p) + "!" + item.name, stream.read())
    # Include data snapshots visible only on other local refs.
    branches = (
        git("for-each-ref", "--format=%(refname:short)", "refs/heads")
        .decode()
        .splitlines()
    )
    blobs = set()
    for ref in branches:
        for line in (
            git("ls-tree", "-r", ref, "data", "tests", "configs", "scripts", "parser")
            .decode()
            .splitlines()
        ):
            info, name = line.split("\t", 1)
            blob = info.split()[-1]
            if blob not in blobs and Path(name).suffix in TYPES:
                blobs.add(blob)
                consume(ref + ":" + name, git("cat-file", "blob", blob))
    return {
        "ids": sorted(ids),
        "texts": sorted(t for t in texts if t),
        "inventory": inventory,
        "scanned_unique": len(seen),
        "skipped": skipped,
        "branches": branches,
        "development": dev,
    }


class Similarity:
    """Exact Jaccard threshold search using prefix filtering on sorted features."""

    def __init__(self):
        self.index: dict = defaultdict(list)

    @staticmethod
    def keys(text):
        words = re.findall(r"\w+", normalize(text))
        lexical = " ".join(words)
        yield "chars", {lexical[i : i + 4] for i in range(len(lexical) - 3)}
        if len(words) >= 5:
            yield "words", set(words)

    def matches(self, text, *, add=False):
        for kind, features in self.keys(text):
            if not features:
                continue
            # A Jaccard overlap >= 0.8 requires at least ceil(0.8*n) hits.
            prefix = sorted(features)[: len(features) // 5 + 1]
            if add:
                for k in prefix:
                    self.index[kind, k].append(features)
            else:
                seen = set()
                for k in prefix:
                    for other in self.index.get((kind, k), []):
                        if id(other) in seen:
                            continue
                        seen.add(id(other))
                        if 5 * min(len(other), len(features)) < 4 * max(
                            len(other), len(features)
                        ):
                            continue
                        if 9 * len(other & features) >= 4 * (
                            len(other) + len(features)
                        ):
                            return True
        return False


if __name__ == "__main__":
    BASE.mkdir(parents=True, exist_ok=True)
    snapshot = historical()
    write(BASE / "history.json", snapshot)
    print({k: len(v) if isinstance(v, list) else v for k, v in snapshot.items()})
