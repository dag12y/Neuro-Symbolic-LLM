"""Measure structural correction budgets on one shared set of generations."""

import argparse
import json
import shutil
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

from parser.ontology.catalog import DEFAULT_BUNDLE_MANIFEST, load_manifest_catalog
from parser.semantic.catalog_document_export import (
    _file_digest,
    export_catalog_documents,
)
from parser.semantic.catalog_prompt import (
    build_routed_extraction_prompt,
    build_router_prompt,
)
from parser.semantic.model_config import (
    build_reference_semantic_parser,
    default_model_config_path,
)
from parser.semantic.schema import SemanticParseResult, SourceDocument
from parser.semantic.semantic_parser import ReferenceSemanticParser


class CountingBackend:
    """Count generation calls while preserving optional schema decoding."""

    def __init__(self, backend: Any):
        self.backend = backend
        self.journal: Path | None = None

    def __getattr__(self, name):
        value = getattr(self.backend, name)
        if name not in {"generate", "generate_json"}:
            return value

        def generate(**kwargs):
            if self.journal is not None:
                with self.journal.open("a", encoding="utf-8") as journal:
                    journal.write(sha256(kwargs["prompt"].encode()).hexdigest() + "\n")
            return value(**kwargs)

        return generate


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _json_hash(value: Any) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _save_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _failure_diagnostics(
    failures: list[dict[str, Any]], previous: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    candidates = []
    repeated_candidates = repeated_errors = 0
    for row in failures:
        if "failed_json" not in row:
            continue
        number = row["line_number"]
        prior = previous.get(number)
        candidate_hash = _json_hash(row["failed_json"])
        errors = row["errors"]
        same_candidate = False
        matched_errors: list[str] = []
        if prior is not None and row["candidate_attempt"] > prior["candidate_attempt"]:
            same_candidate = candidate_hash == _json_hash(prior["failed_json"])
            matched_errors = sorted(set(errors) & set(prior["errors"]))
        repeated_candidates += int(same_candidate)
        repeated_errors += len(matched_errors)
        candidates.append(
            {
                "line_number": number,
                "candidate_attempt": row["candidate_attempt"],
                "candidate_sha256": candidate_hash,
                "repeated_candidate": same_candidate,
                "repeated_errors": matched_errors,
                "validation_stage": row.get("validation_stage") or "unspecified",
            }
        )
    return {
        "repeated_candidates": repeated_candidates,
        "repeated_error_messages": repeated_errors,
        "failure_stages": dict(
            Counter(
                (
                    (row.get("validation_stage") or "validation")
                    if row["kind"] == "validation"
                    else row["kind"]
                )
                for row in failures
            )
        ),
        "failed_candidates": candidates,
    }


def _validation_categories(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count affected documents per category, once per category per document."""
    categories: Counter[str] = Counter()
    for row in rows:
        if row["kind"] != "validation":
            continue
        present: set[str] = set()
        for error in row["errors"]:
            line = error.lower()
            if "explicit entities" in line:
                category = "explicit_entity"
            elif "unknown entity" in line or "unknown variable" in line:
                category = "undeclared_reference"
            elif "unknown semantic predicate" in line or "unknown predicate" in line:
                category = "unknown_predicate"
            elif "symbolic_content" in line or "symbolic content" in line:
                category = "symbolic_content"
            elif "implicit proposition" in line:
                category = "implicit_proposition"
            elif "at least one assertion or rule" in line:
                category = "empty_extraction"
            elif ".arguments" in line or "ordered roles/types" in line:
                category = "argument_signature"
            elif "source text" in line or "quote" in line:
                category = "source_grounding"
            else:
                category = "other_validation"
            present.add(category)
        categories.update(sorted(present))
    return dict(categories)


def benchmark(
    parser: ReferenceSemanticParser,
    source: Path,
    output_dir: Path,
    *,
    sample: str,
    metadata: dict[str, Any],
    probe_malformed: bool = False,
    baseline_from: Path | None = None,
    max_budget: int = 3,
    resume: bool = False,
    describe: bool = False,
) -> dict[str, Any]:
    """Export a baseline, then correct each eligible rejection at most once per round."""
    if not 0 <= max_budget <= 3:
        raise ValueError("max_budget must be between 0 and 3")
    if parser.meaning_checker is not None:
        raise ValueError("Structural benchmarking requires semantic checking disabled")
    original_config, original_backend = parser._config, parser._backend
    backend = CountingBackend(original_backend)
    report: dict[str, Any] = {
        "sample": sample,
        "source": str(source.resolve()),
        "source_sha256": _file_digest(source),
        "provider": parser.provider_name,
        "model": parser.model_name,
        "model_revision": parser._model_revision,
        "ontology_versions": list(parser._catalog.versions),
        "require_structured_output": parser._require_structured_output,
        "routing": original_config.enable_routing,
        "semantic_check": "off",
        "generation_settings": {
            name: getattr(backend, "_" + name, None)
            for name in (
                "max_output_tokens",
                "max_new_tokens",
                "max_tokens",
                "think",
                "temperature",
                "seed",
                "num_ctx",
                "add_special_tokens",
            )
        },
        **metadata,
    }

    # Compare the generation contract before borrowing another run's baseline.
    catalog = parser._catalog
    routes = (
        (False, True)
        if any(
            relation.ontology == "discourse" for relation in catalog.relations.values()
        )
        else (False,)
    )
    report["extraction_schema_sha256"] = _json_hash(
        parser._build_extraction_output_schema()
    )
    report["initial_prompt_sha256"] = [
        sha256(build_router_prompt("benchmark identity").text.encode()).hexdigest(),
        *(
            sha256(
                build_routed_extraction_prompt(
                    "benchmark identity", catalog=catalog, run_discourse=route
                ).text.encode()
            ).hexdigest()
            for route in routes
        ),
    ]
    if describe:
        return report
    output_dir.mkdir(parents=True, exist_ok=resume)
    identity = {
        "report": report.copy(),
        "max_budget": max_budget,
        "probe_malformed": probe_malformed,
        "baseline_metrics_sha256": (
            _file_digest(baseline_from / "metrics.json")
            if baseline_from is not None
            else None
        ),
    }
    receipt = output_dir / "benchmark-identity.json"
    if receipt.exists():
        if json.loads(receipt.read_text(encoding="utf-8")) != identity:
            raise ValueError("Benchmark settings differ from the saved run")
    else:
        if any(output_dir.iterdir()):
            raise ValueError("Cannot resume a directory without benchmark identity")
        _save_json(receipt, identity)

    if baseline_from is not None:
        baseline = json.loads(
            (baseline_from / "metrics.json").read_text(encoding="utf-8")
        )
        for key in (
            "source_sha256",
            "sample",
            "profile",
            "provider",
            "model",
            "model_revision",
            "ontology_versions",
            "ontology_bundle_sha256",
            "require_structured_output",
            "routing",
            "generation_settings",
            "config_sha256",
            "extraction_schema_sha256",
            "initial_prompt_sha256",
        ):
            if baseline.get(key) != report.get(key):
                raise ValueError(f"Baseline mismatch for {key}")
        report["baseline_from"] = str(baseline_from.resolve())

    def run_round(
        name: str, *, input_path: Path | None = None, retry_rejected: Path | None = None
    ):
        accepted_path = output_dir / f"{name}.accepted.jsonl"
        rejected_path = output_dir / f"{name}.rejected.jsonl"
        paths = (
            accepted_path,
            rejected_path,
            accepted_path.with_suffix(".metadata.jsonl"),
        )
        round_receipt = output_dir / f"{name}.round.json"
        if round_receipt.exists():
            saved = json.loads(round_receipt.read_text(encoding="utf-8"))
            if saved["sha256"] != {path.name: _file_digest(path) for path in paths}:
                raise ValueError(f"Completed benchmark round artifacts changed: {name}")
            seconds, calls, hashes = saved["seconds"], saved["calls"], saved["hashes"]
        else:
            if baseline_from is not None and name == "budget-0":
                for path in paths:
                    source_artifact = baseline_from / path.name
                    if not path.exists():
                        shutil.copyfile(source_artifact, path)
                    if _file_digest(path) != _file_digest(source_artifact):
                        raise ValueError(f"Copied baseline differs: {path}")
                seconds = baseline["budgets"][0]["incremental_seconds"]
                calls = baseline["baseline_generation_calls"]
                hashes = baseline["budgets"][0]["diagnostics"]["prompt_sha256"]
            else:
                checkpoint = accepted_path.with_name(
                    accepted_path.name + ".checkpoint.json"
                )
                journal = output_dir / f"{name}.prompts.log"
                timing = output_dir / f"{name}.elapsed.json"
                seconds = json.loads(timing.read_text()) if timing.exists() else 0.0
                backend.journal = journal
                start = perf_counter()
                try:
                    if checkpoint.exists() or not all(path.exists() for path in paths):
                        export_catalog_documents(
                            parser,
                            input_path=input_path,
                            retry_rejected=retry_rejected,
                            output_path=accepted_path,
                            rejected_path=rejected_path,
                            resume=checkpoint.exists(),
                            progress_every=1 if resume else 100,
                        )
                finally:
                    backend.journal = None
                    seconds += perf_counter() - start
                    _save_json(timing, seconds)
                hashes = journal.read_text().splitlines() if journal.exists() else []
                calls = len(hashes)
            _save_json(
                round_receipt,
                {
                    "seconds": seconds,
                    "calls": calls,
                    "hashes": hashes,
                    "sha256": {path.name: _file_digest(path) for path in paths},
                },
            )
        with accepted_path.open(encoding="utf-8") as accepted:
            results = [
                SemanticParseResult.model_validate_json(line) for line in accepted
            ]
        with rejected_path.open(encoding="utf-8") as rejected:
            failures = [json.loads(line) for line in rejected]
        return results, failures, calls, seconds, hashes

    budgets = []
    terminal: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    prompt_versions: set[str] = set()
    total = accepted_count = dropped = correction_calls = 0
    elapsed = 0.0
    seen_prompts: set[str] = set()
    parser._backend = backend
    try:
        for budget in range(max_budget + 1):
            parser._config = replace(original_config, max_corrections=min(budget, 1))
            if budget == 0:
                options = {"input_path": source}
            else:
                if budget == 1 and baseline_from is not None:
                    for row in eligible:
                        checked = parser._check_candidate(
                            SourceDocument.model_validate(row["document"]),
                            row["failed_json"],
                            prompt_version=row["prompt_version"],
                            aliases=None,
                        )
                        if isinstance(checked, SemanticParseResult):
                            raise ValueError(
                                "The baseline rejected a candidate accepted by this parser"
                            )
                        if isinstance(checked, list):
                            # The legacy parser exposes error lines without a stage.
                            row["errors"] = checked
                        else:
                            row.update(
                                errors=checked.errors, validation_stage=checked.stage
                            )
                replay_path = output_dir / f"budget-{budget}.input.jsonl"
                replay_text = "".join(
                    json.dumps(row, ensure_ascii=False) + "\n" for row in eligible
                )
                if replay_path.exists():
                    if replay_path.read_text(encoding="utf-8") != replay_text:
                        raise ValueError(
                            f"Replay input differs from checkpoint: {replay_path}"
                        )
                else:
                    temporary = replay_path.with_suffix(".tmp")
                    temporary.write_text(replay_text, encoding="utf-8")
                    temporary.replace(replay_path)
                options = {"retry_rejected": replay_path}
            previous = {row["line_number"]: row for row in eligible}
            results, failures, calls, seconds, hashes = run_round(
                f"budget-{budget}", **options
            )
            diagnostics = _failure_diagnostics(failures, previous)
            diagnostics.update(
                prompt_sha256=hashes,
                repeated_prompts=sum(digest in seen_prompts for digest in hashes),
            )
            seen_prompts.update(hashes)
            prompt_versions.update(
                result.provenance.prompt_version for result in results
            )
            prompt_versions.update(
                row["prompt_version"] for row in failures if "prompt_version" in row
            )
            if budget == 0:
                total = len(results) + len(failures)
                report["baseline_generation_calls"] = calls
            else:
                correction_calls += calls
            accepted_count += len(results)
            dropped += sum(
                any(
                    repair.kind == "content_dropped"
                    for repair in result.provenance.repairs
                )
                for result in results
            )
            eligible = []
            for row in failures:
                # A fresh loop stops on malformed responses even when an older object exists.
                if row["kind"] == "validation" and "replay_reason" not in row:
                    eligible.append(row)
                else:
                    terminal.append(row)
            elapsed += seconds
            remaining = terminal + eligible
            budgets.append(
                {
                    "max_corrections": budget,
                    "total_documents": total,
                    "accepted_documents": accepted_count,
                    "acceptance_rate": _rate(accepted_count, total),
                    "newly_rescued_documents": len(results) if budget else 0,
                    "incremental_model_calls": calls if budget else 0,
                    "additional_model_calls": correction_calls,
                    "incremental_seconds": seconds,
                    "total_seconds": elapsed,
                    "content_dropped_documents": dropped,
                    "content_dropped_frequency": _rate(dropped, accepted_count),
                    "diagnostics": diagnostics,
                    "validation_categories": _validation_categories(remaining),
                    "remaining_failures": dict(
                        Counter(row["kind"] for row in remaining)
                    ),
                }
            )
        report.update(budgets=budgets, prompt_versions=sorted(prompt_versions))
        if probe_malformed:
            rows = [row for row in terminal if row["kind"] == "malformed_correction"]
            path = output_dir / "malformed-probe.input.jsonl"
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            rescued, failures, calls, seconds, _ = run_round(
                "malformed-probe", retry_rejected=path
            )
            report["malformed_probe"] = {
                "eligible_documents": len(rows),
                "rescued_documents": len(rescued),
                "recovery_rate": _rate(len(rescued), len(rows)),
                "model_calls": calls,
                "seconds": seconds,
                "remaining_failures": dict(Counter(row["kind"] for row in failures)),
            }
        _save_json(output_dir / "metrics.json", report)
        return report
    finally:
        parser._config, parser._backend = original_config, original_backend


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--output-dir", required=True, type=Path)
    cli.add_argument(
        "--sample", required=True, choices=("representative", "failure-focused")
    )
    cli.add_argument("--profile", required=True)
    cli.add_argument("--config", type=Path, default=default_model_config_path())
    cli.add_argument("--ontology-bundle", type=Path, default=DEFAULT_BUNDLE_MANIFEST)
    cli.add_argument("--model-revision")
    cli.add_argument("--require-structured-output", action="store_true")
    cli.add_argument("--probe-malformed", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--describe",
        action="store_true",
        help="print generation identity without inference",
    )
    cli.add_argument("--max-budget", type=int, choices=range(4), default=3)
    cli.add_argument(
        "--baseline-from",
        type=Path,
        help="reuse budget 0 from a compatible benchmark directory",
    )
    args = cli.parse_args()
    catalog, bundle = load_manifest_catalog(args.ontology_bundle)
    parser = build_reference_semantic_parser(
        args.config,
        profile_name=args.profile,
        catalog=catalog,
        model_revision=args.model_revision,
        require_structured_output=args.require_structured_output,
    )
    report = benchmark(
        parser,
        args.input,
        args.output_dir,
        sample=args.sample,
        metadata={
            "profile": args.profile,
            "ontology_bundle": bundle.bundle_id,
            "ontology_bundle_version": bundle.bundle_version,
            "ontology_bundle_sha256": _file_digest(args.ontology_bundle),
            "config": str(args.config.resolve()),
            "config_sha256": _file_digest(args.config),
            "catalog_prompt_version": parser.prompt_version,
        },
        probe_malformed=args.probe_malformed,
        baseline_from=args.baseline_from,
        max_budget=args.max_budget,
        resume=args.resume,
        describe=args.describe,
    )
    print(json.dumps(report) if args.describe else args.output_dir / "metrics.json")


if __name__ == "__main__":
    main()
