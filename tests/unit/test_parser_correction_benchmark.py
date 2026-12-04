"""Verify shared correction rounds against fresh exports with a scripted teacher."""

import json
from collections import Counter

from parser.semantic.backends import CallableBackend
from parser.semantic.catalog_document_export import export_catalog_documents
from parser.semantic.semantic_parser import (
    ReferenceSemanticParser,
    SemanticParserConfig,
)
from scripts.benchmark_parser_corrections import benchmark
from tests.semantic_fixtures import target


class SchemaBackend(CallableBackend):
    def generate_json(self, *, prompt, model, schema):
        assert schema["type"] == "object"
        return self.generate(prompt=prompt, model=model)


def test_incremental_budgets_match_fresh_stopping_policy(tmp_path):
    source = tmp_path / "source.jsonl"
    names = [
        "Accepted.",
        "Rescue one.",
        "Rescue two.",
        "Rescue three.",
        "Malformed.",
        "Undecodable.",
    ]
    source.write_text(
        "".join(json.dumps({"text": name}) + "\n" for name in names)
        + "bad source row\n",
        encoding="utf-8",
    )

    def teacher(budget):
        corrections = Counter()

        def generate(*, prompt, model):
            if "routing component" in prompt.lower():
                return '{"run_discourse": false}'
            name = next(name for name in names if name in prompt)
            valid = target(name)
            if "Previous JSON:" not in prompt:
                if name == "Accepted.":
                    return json.dumps(valid)
                if name == "Undecodable.":
                    return "["
                valid["assertions"] *= 2
                valid["entities"][0]["entity_type"] = "Entity"
                return json.dumps(valid)
            corrections[name] += 1
            if name == "Malformed." and corrections[name] == 1:
                return "{"
            if corrections[name] >= {"Rescue two.": 2, "Rescue three.": 3}.get(name, 1):
                return json.dumps(valid)
            return "{}"

        return ReferenceSemanticParser(
            backend=SchemaBackend(generate),
            config=SemanticParserConfig("fake", max_corrections=budget),
            require_structured_output=True,
        )

    run = tmp_path / "benchmark"
    report = benchmark(
        teacher(1),
        source,
        run,
        sample="representative",
        metadata={},
        probe_malformed=True,
    )
    assert report == json.loads((run / "metrics.json").read_text())
    assert report["baseline_generation_calls"] == 12
    for budget, row in enumerate(report["budgets"]):
        fresh = export_catalog_documents(
            teacher(budget),
            input_path=source,
            output_path=tmp_path / f"fresh-{budget}.jsonl",
            rejected_path=tmp_path / f"fresh-{budget}.rejected.jsonl",
        )
        assert row["total_documents"] == fresh.accepted + fresh.rejected == 7
        assert row["accepted_documents"] == fresh.accepted == 1 + budget
        assert row["acceptance_rate"] == (1 + budget) / 7
        assert row["newly_rescued_documents"] == min(budget, 1)
        assert row["incremental_model_calls"] == [0, 4, 2, 1][budget]
        assert row["additional_model_calls"] == [0, 4, 6, 7][budget]
        assert row["content_dropped_documents"] == budget
        assert row["content_dropped_frequency"] == budget / (budget + 1)
        assert row["total_seconds"] >= row["incremental_seconds"] >= 0
        assert sum(row["remaining_failures"].values()) == fresh.rejected
    assert report["budgets"][-1]["remaining_failures"] == {
        "malformed_correction": 1,
        "initial_response": 1,
        "invalid_source": 1,
    }
    (state,) = map(
        json.loads, (run / "budget-1.rejected.jsonl").read_text().splitlines()[-1:]
    )
    assert state["attempts"] == 2
    assert report["malformed_probe"]["rescued_documents"] == 1
    assert report["malformed_probe"]["model_calls"] == 1


def test_benchmark_reuses_baseline_and_records_repetition(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("Mira left.\n", encoding="utf-8")
    calls = []

    def generate(*, prompt, model):
        calls.append(prompt)
        return "{}"

    def teacher():
        return ReferenceSemanticParser(
            backend=CallableBackend(generate),
            config=SemanticParserConfig("fake", enable_routing=False),
        )

    baseline = tmp_path / "baseline"
    original = benchmark(
        teacher(), source, baseline, sample="representative", metadata={}
    )
    baseline_bytes = (baseline / "budget-0.rejected.jsonl").read_bytes()
    assert len(calls) == 4
    calls.clear()
    output = tmp_path / "replayed"
    report = benchmark(
        teacher(),
        source,
        output,
        sample="representative",
        metadata={},
        baseline_from=baseline,
    )
    assert len(calls) == 3 and all(
        call.startswith("## VALIDATION CORRECTION") for call in calls
    )
    assert (output / "budget-0.rejected.jsonl").read_bytes() == baseline_bytes
    assert (baseline / "budget-0.rejected.jsonl").read_bytes() == baseline_bytes
    assert report["budgets"][0] == original["budgets"][0]
    for index, entry in enumerate(report["budgets"][1:]):
        diagnostics = entry["diagnostics"]
        assert (
            diagnostics["repeated_candidates"]
            == diagnostics["repeated_error_messages"]
            == 1
        )
        assert diagnostics["repeated_prompts"] == int(index > 0)
        stages = original["budgets"][0]["diagnostics"]["failure_stages"]
        assert stages in ({"validation": 1}, {"extraction_schema": 1})
        assert diagnostics["failure_stages"] == stages
        assert diagnostics["failed_candidates"][0]["candidate_attempt"] == index + 2


def test_resume_preserves_completed_round_and_documents(tmp_path):
    import pytest

    from parser.semantic.semantic_parser import ModelGenerationError

    source = tmp_path / "source.txt"
    source.write_text("Mira left.\nSol arrived.\n")
    calls = []
    interrupted = False

    def generate(*, prompt, model):
        nonlocal interrupted
        correction = prompt.startswith("## VALIDATION CORRECTION")
        document = "Sol" if "Sol arrived." in prompt else "Mira"
        calls.append((correction, document))
        if correction and document == "Sol" and not interrupted:
            interrupted = True
            raise ConnectionError("temporary failure")
        return "{}"

    parser = ReferenceSemanticParser(
        backend=CallableBackend(generate),
        config=SemanticParserConfig("fake", enable_routing=False),
    )
    output = tmp_path / "run"
    options = {
        "sample": "representative",
        "metadata": {},
        "resume": True,
        "max_budget": 1,
    }
    with pytest.raises(ModelGenerationError):
        benchmark(parser, source, output, **options)
    assert (output / "budget-0.round.json").is_file()
    assert (output / "budget-1.accepted.jsonl.checkpoint.json").is_file()
    result = benchmark(parser, source, output, **options)
    assert calls == [
        (False, "Mira"),
        (False, "Sol"),
        (True, "Mira"),
        (True, "Sol"),
        (True, "Sol"),
    ]
    assert result["baseline_generation_calls"] == 2
    assert result["budgets"][1]["additional_model_calls"] == 3
    assert result["budgets"][1]["validation_categories"] == {"empty_extraction": 2}
