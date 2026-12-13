"""Archive validation and single-request journaling for E5 evaluation only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

from parser.semantic.backends import OllamaBackend, OutputTruncatedError
from parser.semantic.catalog_document_export import _file_digest, _read_rejection
from parser.semantic.semantic_parser import CorrectionState
from scripts.benchmark_parser_corrections import _json_hash, _save_json

OLLAMA_VERSION = "0.40.21"
ARCHIVE_SHA256 = "b95f6dc62b0e3049b99f936a39eae983ea39a33adb3b027f71cc3005f3ea01ef"
E2_ARCHIVE_SHA256 = "f7b8036e13a56148c3004004b6798bcc0208b027b958aefbed44e52e03788f12"


@dataclass(frozen=True)
class Case:
    shard: int
    line_number: int
    state: CorrectionState

    @property
    def key(self) -> str:
        return f"gpu-{self.shard}-line-{self.line_number:03}"


def load_cases(path: Path) -> tuple[dict[str, Any], list[Case]]:
    """Verify all frozen initial validation failures."""
    if _file_digest(path) != ARCHIVE_SHA256:
        raise ValueError("Expected the intact M5C.4 full Qwen results archive")
    with ZipFile(path) as archive:
        contract = json.loads(archive.read("generation-contract.json"))
        selected: list[Case] = []
        for shard in range(2):
            member = f"gpu-{shard}/baseline/run/budget-0.rejected.jsonl"
            data = archive.read(member)
            shard_rows = list(
                map(
                    json.loads, archive.read(f"shards/shard-{shard}.jsonl").splitlines()
                )
            )
            if any(
                data != archive.read(member.replace("/baseline/", f"/{arm}/"))
                for arm in ("current", "improved")
            ):
                raise ValueError(
                    f"Historical budget-zero candidates disagree for shard {shard}"
                )
            for index, line in enumerate(data.decode().splitlines(), 1):
                row, state = _read_rejection(line, index)
                if (
                    state is None
                    or row["kind"] != "validation"
                    or state.candidate_attempt != 1
                    or state.attempts != 1
                    or state.ontology_versions != contract["ontology_versions"]
                    or json.loads(row["raw_line"]) != shard_rows[row["line_number"] - 1]
                    or state.document.document_id
                    != shard_rows[row["line_number"] - 1]["document_id"]
                ):
                    raise ValueError(
                        f"Invalid archived candidate on shard {shard}, row {index}"
                    )
                selected.append(Case(shard, row["line_number"], state))
        if len(selected) != 65 or len({case.key for case in selected}) != 65:
            raise ValueError(
                "Archived replay selection does not have the expected size"
            )
    return contract, selected


def _endpoint(host: str, path: str) -> dict[str, Any]:
    with urlopen(host.rstrip("/") + path, timeout=20) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object from Ollama at {path}")
    return result


def verify_endpoint(host: str, contract: dict[str, Any]) -> dict[str, Any]:
    version = _endpoint(host, "/api/version")["version"]
    if version != OLLAMA_VERSION:
        raise ValueError(f"Expected Ollama {OLLAMA_VERSION}, got {version}")
    models = _endpoint(host, "/api/tags")["models"]
    matches = [item for item in models if item["name"] == contract["model"]]
    if len(matches) != 1 or matches[0]["digest"] != contract["model_revision"]:
        raise ValueError("The local model tag does not match the archived Qwen digest")
    return {
        "ollama_version": version,
        "model": {key: matches[0][key] for key in ("name", "digest")},
    }


class RecordingBackend:
    """Capture one structural generation, including its raw output and latency."""

    provider_name = "ollama"

    def __init__(self, backend: OllamaBackend):
        self.backend = backend
        self.calls = 0
        self.text: str | None = None
        self.prompt_sha256: str | None = None
        self.latency_seconds: float | None = None
        self.truncated = False

    def generate(self, *, prompt: str, model: str) -> str:
        raise AssertionError("E2 only calls the structured correction path")

    def generate_json(self, *, prompt: str, model: str, schema: dict[str, Any]) -> str:
        if self.calls or not prompt.startswith("## VALIDATION CORRECTION\n"):
            raise AssertionError(
                "E2 allows one structural correction per arm and document"
            )
        self.calls += 1
        self.prompt_sha256 = sha256(prompt.encode()).hexdigest()
        start = perf_counter()
        try:
            self.text = self.backend.generate_json(
                prompt=prompt, model=model, schema=schema
            )
            return self.text
        except OutputTruncatedError:
            self.truncated = True
            raise
        finally:
            self.latency_seconds = perf_counter() - start


class MeteredClient:
    """Record native Ollama counters alongside each single structured request."""

    def __init__(self, client: Any):
        self.client = client
        self.calls = 0
        self.receipt: dict[str, Any] = {}

    def generate(self, **kwargs: Any) -> Any:
        if self.calls:
            raise AssertionError("E5 permits at most one request per candidate")
        self.calls += 1
        start = perf_counter()
        try:
            result = self.client.generate(**kwargs)
        finally:
            self.receipt["latency_seconds"] = perf_counter() - start
        self.receipt.update(
            input_tokens=result.prompt_eval_count,
            output_tokens=result.eval_count,
            server_seconds=(
                result.total_duration / 1e9
                if result.total_duration is not None
                else None
            ),
            done_reason=result.done_reason,
            response=result.response,
        )
        return result


class InterruptedRequestError(RuntimeError):
    """A started request has no response receipt and must not be repeated."""


class CheckpointClient:
    """Journal a single native response before passing it to a stage."""

    def __init__(self, client: Any, path: Path):
        self.client = client
        self.path = path
        self.started = path.with_suffix(".pending")

    def receipt(self) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        row: dict[str, Any] = json.loads(self.path.read_text())
        return row

    def generate(self, **kwargs: Any) -> Any:
        request_hash = _json_hash(kwargs)
        row = self.receipt()
        if row is None:
            if self.started.exists():
                if self.started.read_text().strip() != request_hash:
                    raise ValueError(f"Pending request identity differs at {self.path}")
                raise InterruptedRequestError(f"No saved response for {self.path.name}")
            if self.client is None:
                raise ValueError(
                    f"Offline audit requires the native receipt {self.path}"
                )
            with self.started.open("x") as marker:
                marker.write(request_hash + "\n")
            meter = MeteredClient(self.client)
            meter.generate(**kwargs)
            row = meter.receipt | {"request_sha256": request_hash}
            _save_json(self.path, row)
        if row["request_sha256"] != request_hash:
            raise ValueError(f"Request identity differs at {self.path}")
        self.started.unlink(missing_ok=True)
        return SimpleNamespace(
            response=row["response"],
            prompt_eval_count=row["input_tokens"],
            eval_count=row["output_tokens"],
            total_duration=(
                round(row["server_seconds"] * 1e9)
                if row["server_seconds"] is not None
                else None
            ),
            done_reason=row["done_reason"],
        )
