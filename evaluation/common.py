"""Frozen identities, integrity checks and durable records."""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMITS = {
    "engineering": "342aca4218f71c9e9caa87d646b9fdf0a4540587",
    "upstream": "7ed8dae48c216693e8d96986e8b4ffc1f0eefbdc",
}
DATA = "515fe6b1b677403472bc88b1941ece79959dbb10"
SAMPLE = "2db67ecb394c7b9de65794fba3c8222a50c1ce561bbe990839f5ea62763d7c43"
MODEL = "qwen3:8b"
DIGEST = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
GGUF = "a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"
RUNTIME = "0.40.21"
DIST = "cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b"
BUDGETS = {"B0": 0, "B1": 1, "B2": 1, "B3": 2, "B4": 3, "B5": 4}
CONFIG = {
    "budgets": BUDGETS,
    "upstream": ["B1"],
    "routing": True,
    "structured": True,
    "semantic_checker": False,
    "options": {"num_ctx": 32768, "num_predict": 10000, "temperature": 0.0},
    "seed": None,
    "think": False,
    "other_sampling": "pinned model and runtime defaults",
    "partition": "zero-based line modulo 2",
}
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
PACKAGES = {"transformers": "5.26.0", "pydantic": "2.14.4", "PyYAML": "6.0.4"}
NAME = "dagmyibabe/qwen3-8b-correction-evaluation"
HOSTS = ["http://127.0.0.1:11435", "http://127.0.0.1:11436"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    if isinstance(data, Path):
        with data.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    )


def write(path, value):
    tmp = path.with_suffix(".pending")
    with tmp.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def endpoint(host, path, body=None):
    req = urllib.request.Request(
        host + "/api/" + path,
        None if body is None else json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1200 if body else 10) as response:
        payload = json.load(response)
    check("error" not in payload, "Ollama API error")
    return payload


def verify(root=ROOT):
    manifest = read(root / "run_manifest.json")
    for name, digest in manifest["files"].items():
        check(sha(root / name) == digest, name)
    sample = root / "sources100.jsonl"
    meta = read(root / "dataset_manifest.json")
    rows = [json.loads(line) for line in sample.read_text().splitlines()]
    check(
        sha(sample) == meta["sample_sha256"] == SAMPLE
        and meta["license"] == "CC BY-SA 4.0",
        "Incorrect sample",
    )
    check(
        len(rows) == len({r["document_id"] for r in rows}) == 100,
        "Expected 100 distinct documents",
    )
    for row, pin in zip(rows, meta["documents"], strict=True):
        check(
            set(row) == {"source_text", "document_id", "corpus_id"}
            and row["corpus_id"] == "universal_dependencies_en_ewt",
            "Unexpected source fields",
        )
        check(
            row["document_id"] == pin["document_id"]
            and sha(row["source_text"]) == pin["sha256"],
            "Order/text mismatch",
        )
    return rows
