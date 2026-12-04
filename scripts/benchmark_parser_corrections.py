"""Measure structural correction budgets on one shared set of generations."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from parser.ontology.catalog import DEFAULT_BUNDLE_MANIFEST, load_manifest_catalog
from parser.semantic.catalog_document_export import (
    _file_digest,
    export_catalog_documents,
)
from parser.semantic.model_config import (
    build_reference_semantic_parser,
    default_model_config_path,
)
from parser.semantic.schema import SemanticParseResult
from parser.semantic.semantic_parser import ReferenceSemanticParser


class CountingBackend:
    """Count generation calls while preserving optional schema decoding."""

    def __init__(self, backend):
        self.backend = backend
        self.calls = 0

    def __getattr__(self, name):
        value = getattr(self.backend, name)
        if name not in {"generate", "generate_json"}:
            return value

        def generate(**kwargs):
            self.calls += 1
            return value(**kwargs)

        return generate


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def benchmark(
    parser: ReferenceSemanticParser,
    source: Path,
    output_dir: Path,
    *,
    sample: str,
    metadata: dict[str, Any],
    probe_malformed: bool = False,
) -> dict[str, Any]:
    """Export a baseline, then correct each eligible rejection at most once per round."""
    if parser.meaning_checker is not None:
        raise ValueError("Structural benchmarking requires semantic checking disabled")
    output_dir.mkdir(parents=True)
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

    def run_round(
        name: str, *, input_path: Path | None = None, retry_rejected: Path | None = None
    ):
        start, calls_before = perf_counter(), backend.calls
        result = export_catalog_documents(
            parser,
            input_path=input_path,
            retry_rejected=retry_rejected,
            output_path=output_dir / f"{name}.accepted.jsonl",
            rejected_path=output_dir / f"{name}.rejected.jsonl",
        )
        seconds = perf_counter() - start
        with result.output_path.open(encoding="utf-8") as accepted:
            results = [
                SemanticParseResult.model_validate_json(line) for line in accepted
            ]
        with result.rejected_path.open(encoding="utf-8") as rejected:
            failures = [json.loads(line) for line in rejected]
        return results, failures, backend.calls - calls_before, seconds

    budgets = []
    terminal: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    prompt_versions: set[str] = set()
    total = accepted_count = dropped = correction_calls = 0
    elapsed = 0.0
    parser._backend = backend
    try:
        for budget in range(4):
            parser._config = replace(original_config, max_corrections=min(budget, 1))
            if budget == 0:
                options = {"input_path": source}
            else:
                replay_path = output_dir / f"budget-{budget}.input.jsonl"
                replay_path.write_text(
                    "".join(
                        json.dumps(row, ensure_ascii=False) + "\n" for row in eligible
                    ),
                    encoding="utf-8",
                )
                options = {"retry_rejected": replay_path}
            results, failures, calls, seconds = run_round(f"budget-{budget}", **options)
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
            rescued, failures, calls, seconds = run_round(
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
        (output_dir / "metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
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
    args = cli.parse_args()
    catalog, bundle = load_manifest_catalog(args.ontology_bundle)
    parser = build_reference_semantic_parser(
        args.config,
        profile_name=args.profile,
        catalog=catalog,
        model_revision=args.model_revision,
        require_structured_output=args.require_structured_output,
    )
    benchmark(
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
    )
    print(args.output_dir / "metrics.json")


if __name__ == "__main__":
    main()
