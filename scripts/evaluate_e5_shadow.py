"""Offline E5 prefix audit or explicitly requested live shadow evaluation."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from parser.ontology.catalog import DEFAULT_BUNDLE_MANIFEST, load_manifest_catalog
from parser.semantic.backends import OllamaBackend
from parser.semantic.e5_shadow import E5Shadow, ShadowDecision
from parser.semantic.model_config import default_model_config_path
from parser.semantic.semantic_parser import ModelGenerationError, SemanticParserConfig
from scripts.benchmark_parser_corrections import _file_digest, _json_hash, _save_json
from scripts.e5_evaluation_support import (
    Case,
    CheckpointClient,
    InterruptedRequestError,
    RecordingBackend,
    load_cases,
    verify_endpoint,
)

REFERENCE = "c8bd469c7f44e0ede3249396c7c5296b2d2861e469b5ff205038b515c321b6c3"


def compare(
    case: Case, decision: ShadowDecision, backend: RecordingBackend, row: dict[str, Any]
) -> None:
    stages = row["stages"]
    second = stages.get("E2")
    stage = second or stages["E1"]
    terminal = (
        ("E2" if second else "E1") if stage["kind"] == "accepted" else stage["kind"]
    )
    result = decision.result.model_dump(mode="json") if decision.result else None
    if (
        row["case"] != case.key
        or row["original_candidate_sha256"] != _json_hash(case.state.failed_json)
        or row["original_state"] != case.state.model_dump(mode="json")
        or decision.terminal != terminal
        or result != (second["validated_result"] if second else row["validated_result"])
        or backend.calls != stage["model_calls"]
        or backend.prompt_sha256 != stage.get("prompt_sha256")
    ):
        raise ValueError(f"E5 reference mismatch for {case.key}")
    if terminal == "validation" and (
        decision.unresolved is None
        or decision.unresolved.errors != stage["errors"]
        or decision.unresolved.failed_json != json.loads(stage["raw_response"])
    ):
        raise ValueError(f"E2 rejection differs for {case.key}")


def _compatible_config(archived: str, current: str) -> bool:
    # These two snapshots differ only by explicit teacher budgets of one.
    # Keep rejecting all other drift, including changes to generation settings.
    return archived == current or (
        archived == "728c370ae1f275b1618d251be89d2156682864af22b65bcfaab4ba3aae36658e"
        and current
        == "9f94d31a0e1d89230640e05f9d733ae42613a9a6f0a6afb4d92f12979d33422b"
    )


def evaluate(
    archive: Path, output: Path, reference: ZipFile | None, host: str | None
) -> dict[str, Any]:
    if (reference is not None) == bool(host):
        raise ValueError("Choose either a reference or a live endpoint")
    if reference is not None and (
        not reference.filename or _file_digest(Path(reference.filename)) != REFERENCE
    ):
        raise ValueError("Expected the verified E9 ZIP")
    contract, cases = load_cases(archive)
    catalog, _ = load_manifest_catalog(DEFAULT_BUNDLE_MANIFEST)
    if (
        contract["semantic_check"] != "off"
        or contract["ontology_bundle_sha256"] != _file_digest(DEFAULT_BUNDLE_MANIFEST)
        or not _compatible_config(
            contract["config_sha256"], _file_digest(default_model_config_path())
        )
        or contract["ontology_versions"] != list(catalog.versions)
    ):
        raise ValueError("E5 requires the archived parser configuration")
    client = None
    if host:
        from ollama import Client

        verify_endpoint(host, contract)
        client = Client(host=host, timeout=900)
    output.mkdir(parents=True, exist_ok=True)
    identity = output / "e5-identity.json"
    expected = {
        "policy": "e5-shadow-v1",
        "reference": REFERENCE if reference else None,
        "contract": contract,
    }
    if identity.exists():
        if json.loads(identity.read_text()) != expected:
            raise ValueError("Different E5 run in output directory")
    elif any(output.iterdir()):
        raise ValueError("Use a dedicated empty E5 output directory")
    else:
        _save_json(identity, expected)

    with ZipFile(archive) as z:
        baseline = b"".join(
            z.read(f"gpu-{i}/baseline/run/budget-0.accepted.jsonl") for i in range(2)
        )
    if reference and not reference.read("full-accepted.jsonl").startswith(baseline):
        raise ValueError("Baseline accepted bytes differ")
    accepted = [
        json.loads(line)["document"]["document_id"] for line in baseline.splitlines()
    ]
    initial = len(accepted)
    counts: Counter[str] = Counter()
    calls = 0
    settings = {
        k: contract["generation_settings"][k]
        for k in ("max_output_tokens", "num_ctx", "think", "temperature", "seed")
    }
    for case in cases:
        folder = output / case.key
        folder.mkdir(exist_ok=True)
        path = folder / "E2.json"
        prefix = f"shard-{case.shard}/{case.key}"
        if reference:
            row = json.loads(reference.read(prefix + ".json"))
            if "E2" in row["stages"]:
                saved = reference.read(prefix + "/E2.json")
                if path.exists() and path.read_bytes() != saved:
                    raise ValueError(f"Receipt differs from reference for {case.key}")
                if not path.exists():
                    path.write_bytes(saved)
        decision_path = folder / "decision.json"
        # Never dispatch another request for a completed or uncertain decision.
        checkpoint = CheckpointClient(None if decision_path.exists() else client, path)
        backend = RecordingBackend(OllamaBackend(client=checkpoint, **settings))
        shadow = E5Shadow(
            backend=backend,
            catalog=catalog,
            model_revision=contract["model_revision"],
            config=SemanticParserConfig(model_name=contract["model"]),
        )
        try:
            decision = shadow.replay(case.state)
        except ModelGenerationError as error:
            if not isinstance(error.__cause__, InterruptedRequestError):
                raise
            decision = ShadowDecision(
                terminal="interrupted",
                original=case.state,
                unresolved=case.state,
                diagnostic=str(error.__cause__),
            )
        if decision_path.exists():
            previous = json.loads(decision_path.read_text())
            if previous["prompt_sha256"] != backend.prompt_sha256:
                raise ValueError(f"Saved prompt identity differs for {case.key}")
        if reference:
            compare(case, decision, backend, row)
        recorded = int(path.exists())
        if recorded != backend.calls and decision.terminal != "interrupted":
            raise ValueError(f"Missing or unexpected receipt for {case.key}")
        calls += recorded
        counts[decision.terminal] += 1
        if decision.result:
            accepted.append(case.state.document.document_id)
        _save_json(
            decision_path,
            decision.model_dump(mode="json")
            | {
                "prompt_sha256": backend.prompt_sha256,
                "recorded_calls": recorded,
            },
        )
    summary = {
        "documents": initial + len(cases),
        "initial": initial,
        "decisions": dict(counts),
        "accepted": len(accepted),
        "accepted_ids": sorted(accepted),
        "unresolved": initial + len(cases) - len(accepted),
        "recorded_calls": calls,
        "reference_checked": reference is not None,
    }
    _save_json(output / "summary.json", summary)
    return summary


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--live-host")
    args = cli.parse_args()
    if args.reference:
        with ZipFile(args.reference) as reference:
            summary = evaluate(args.archive, args.output, reference, None)
    else:
        summary = evaluate(args.archive, args.output, None, args.live_host)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
