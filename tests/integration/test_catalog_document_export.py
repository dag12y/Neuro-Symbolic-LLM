"""Integration tests for the export of parse results and the miner hand-off."""

# ruff: noqa: E402

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("hybrid_miner.contracts.semantic_document")

from hybrid_miner.contracts.semantic_document import SemanticDocument

from parser.ontology.catalog import load_ontology_catalog
from parser.semantic import catalog_document_cli, cli, model_config
from parser.semantic.backends import CallableBackend
from parser.semantic.catalog_document_export import export_catalog_documents
from parser.semantic.catalog_student import validate_catalog_student_pair
from parser.semantic.schema import SEMANTIC_CONTRACT_VERSION, SemanticParseResult
from parser.semantic.semantic_parser import (
    ModelGenerationError,
    ReferenceSemanticParser,
    SemanticParserConfig,
)
from symbolic_pipeline.document_export import export_semantic_documents
from symbolic_pipeline.miner_bundle import load_catalog_bundle
from tests.semantic_fixtures import target


def _source_line(
    document_id: str, source_text: str, corpus_id: str = "corpus-1"
) -> str:
    return json.dumps(
        {
            "document_id": document_id,
            "corpus_id": corpus_id,
            "source_text": source_text,
        },
        ensure_ascii=False,
    )


def _source_text(prompt: str) -> str:
    marker = "Source text:\n"

    if marker not in prompt:
        raise AssertionError(
            "Current parser prompt does not contain the source-text section"
        )

    return prompt.rsplit(marker, 1)[1]


def _answer(*, prompt: str, model: str) -> str:
    """Answer every prompt with a valid extraction of its own source text."""
    return json.dumps(target(_source_text(prompt)))


def _parser(generate=_answer, catalog=None, model_name="teacher-model"):
    return ReferenceSemanticParser(
        backend=CallableBackend(generate, provider_name="test-provider"),
        config=SemanticParserConfig(
            model_name=model_name,
            enable_routing=False,
        ),
        catalog=catalog,
    )


@pytest.fixture(autouse=True)
def disable_routing_for_export_tests(monkeypatch):
    """Keep export tests focused on exporting, not router generation."""

    original_builder = catalog_document_cli.build_reference_semantic_parser

    def build_parser(*args, **kwargs):
        parser = original_builder(*args, **kwargs)

        parser._config = replace(
            parser._config,
            enable_routing=False,
        )

        return parser

    monkeypatch.setattr(
        catalog_document_cli,
        "build_reference_semantic_parser",
        build_parser,
    )


def test_exports_parse_results_and_auditable_rejections(tmp_path: Path) -> None:
    input_path = tmp_path / "source.jsonl"
    output_path = tmp_path / "parsed.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    student_pairs_path = tmp_path / "student-pairs.jsonl"
    source_text = "  Mira left. 🙂  "
    input_path.write_text(
        "\n".join(
            [
                _source_line("doc-1", source_text),
                "not-json",
                _source_line("doc-1", "A duplicate."),
                _source_line("bad id", "An invalid identifier."),
                _source_line("doc-2", "Sol arrived."),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    calls: list[str] = []

    def generate(*, prompt: str, model: str) -> str:
        calls.append(prompt)
        return _answer(prompt=prompt, model=model)

    result = export_catalog_documents(
        _parser(generate, catalog=load_ontology_catalog(modules=("upper",))),
        input_path=input_path,
        output_path=output_path,
        rejected_path=rejected_path,
        student_pairs_path=student_pairs_path,
    )

    assert (result.accepted, result.rejected) == (2, 3)
    assert len(calls) == 2
    accepted_lines = output_path.read_text(encoding="utf-8").splitlines()
    results = [SemanticParseResult.model_validate_json(line) for line in accepted_lines]
    assert [item.document.document_id for item in results] == ["doc-1", "doc-2"]
    assert results[0].document.source_text == source_text
    assert results[0].provenance.ontology_versions == ["upper-v1"]
    assert accepted_lines == [item.model_dump_json() for item in results]
    rejections = [
        json.loads(line)
        for line in rejected_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [rejection["line_number"] for rejection in rejections] == [2, 3, 4]
    assert "Duplicate source document" in rejections[1]["error"]
    assert rejections[0]["raw_line"] == "not-json"
    pairs = [
        json.loads(line)
        for line in student_pairs_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [pair["document_id"] for pair in pairs] == ["doc-1", "doc-2"]
    assert pairs[0]["contract_version"] == SEMANTIC_CONTRACT_VERSION
    assert json.loads(pairs[0]["label"]) == results[0].extraction.model_dump(
        mode="json"
    )
    assert pairs[0]["parser"] == results[0].provenance.model_dump(mode="json")


def test_rejects_colliding_paths_and_existing_outputs(tmp_path: Path) -> None:
    input_path = tmp_path / "source.jsonl"
    input_path.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    parser = _parser()
    rejected_path = tmp_path / "rejected.jsonl"

    with pytest.raises(ValueError, match="must all differ"):
        export_catalog_documents(
            parser,
            input_path=input_path,
            output_path=input_path,
            rejected_path=rejected_path,
        )
    assert input_path.read_text(encoding="utf-8").startswith('{"document_id"')

    output_path = tmp_path / "parsed.jsonl"
    output_path.write_text("existing\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Output already exists"):
        export_catalog_documents(
            parser,
            input_path=input_path,
            output_path=output_path,
            rejected_path=rejected_path,
        )
    assert output_path.read_text(encoding="utf-8") == "existing\n"


@pytest.mark.parametrize("during_correction", [False, True])
def test_backend_failure_stops_export_without_partial_output(
    tmp_path: Path, during_correction: bool
) -> None:
    input_path = tmp_path / "source.jsonl"
    output_path = tmp_path / "parsed.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    input_path.write_text(
        _source_line("doc-1", "Mira left.")
        + "\n"
        + _source_line("doc-2", "Sol arrived.")
        + "\n",
        encoding="utf-8",
    )

    def generate(*, prompt: str, model: str) -> str:
        if "Sol arrived." in prompt:
            if during_correction and "Previous JSON:" not in prompt:
                return "{}"
            raise ConnectionError("model server unavailable")
        return _answer(prompt=prompt, model=model)

    with pytest.raises(ModelGenerationError, match="parser failed"):
        export_catalog_documents(
            _parser(generate),
            input_path=input_path,
            output_path=output_path,
            rejected_path=rejected_path,
        )

    assert not output_path.exists()
    assert not rejected_path.exists()
    assert output_path.with_name(output_path.name + ".partial").exists()
    assert output_path.with_name(output_path.name + ".checkpoint.json").exists()
    assert input_path.read_text(encoding="utf-8").count("\n") == 2


def test_cli_uses_selected_catalog_and_reports_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "source.jsonl"
    output_path = tmp_path / "parsed.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    input_path.write_text(
        _source_line("doc-1", "Mira left.") + "\n" + "not-json\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(_answer)
    )

    exit_code = catalog_document_cli.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--rejected-output",
            str(rejected_path),
            "--ontology-module",
            "upper",
        ]
    )

    assert exit_code == 2
    result = SemanticParseResult.model_validate_json(
        output_path.read_text(encoding="utf-8").strip()
    )
    assert result.provenance.ontology_versions == ["upper-v1"]
    assert len(rejected_path.read_text(encoding="utf-8").splitlines()) == 1


def test_cli_exports_results_with_the_selected_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    selected = []
    responses = iter(["{}", "{}", json.dumps(target("Mira left."))])

    def backend(profile):
        selected.append(profile.name)
        return CallableBackend(lambda **_: next(responses))

    monkeypatch.setattr(model_config, "create_backend", backend)
    status = cli.main(
        [
            "--profile",
            "ollama_catalog",
            "export-documents",
            "--max-corrections",
            "2",
            "--input",
            str(source),
            "--output",
            str(tmp_path / "results.jsonl"),
            "--rejected-output",
            str(tmp_path / "rejected.jsonl"),
            "--student-pairs-output",
            str(tmp_path / "pairs.jsonl"),
        ]
    )
    assert status == 0
    assert selected == ["ollama_catalog"]
    assert (tmp_path / "pairs.jsonl").read_text(encoding="utf-8")


def test_miner_export_includes_the_same_bundle_used_to_validate_documents(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    catalog, bundle = load_catalog_bundle()
    export_catalog_documents(
        _parser(catalog=catalog),
        input_path=source,
        output_path=tmp_path / "results.jsonl",
        rejected_path=tmp_path / "rejected.jsonl",
    )
    result = export_semantic_documents(
        tmp_path / "results.jsonl",
        tmp_path / "documents.jsonl",
        tmp_path / "documents.rejected.jsonl",
        bundle=bundle,
        bundle_path=tmp_path / "bundle.json",
    )
    assert result.bundle_path is not None
    assert (
        result.bundle_path.read_text(encoding="utf-8") == bundle.canonical_json() + "\n"
    )


def test_build_dataset_label_matches_export_and_student_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    draft = {
        "entities": [
            {"id": "Departure", "entity_type": " Event ", "mention": {"text": "left"}}
        ],
        "assertions": [
            {
                "predicate": " Event ",
                "arguments": [{"entity_id": "Departure", "role": "Event ID"}],
                "factuality": " Asserted ",
                "confidence": 0.9,
                "evidence": [{"text": "left"}],
            }
        ],
    }
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return json.dumps(draft)

    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )
    pairs = tmp_path / "pairs.jsonl"
    results = tmp_path / "results.jsonl"
    status = cli.main(
        [
            "build-dataset",
            "--target",
            SEMANTIC_CONTRACT_VERSION,
            "--input",
            str(source),
            "--output",
            str(results),
            "--student-pairs-output",
            str(pairs),
            "--rejected-output",
            str(tmp_path / "rejected.jsonl"),
            "--ontology-module",
            "upper",
        ]
    )
    assert status == 0
    assert len(calls) == 1
    pair = json.loads(pairs.read_text(encoding="utf-8"))
    _, label, rebuilt = validate_catalog_student_pair(
        pair, catalog=load_ontology_catalog(modules=("upper",))
    )
    assert rebuilt.model_dump_json() + "\n" == results.read_text(encoding="utf-8")
    assert json.loads(label) == json.loads(pair["label"])
    assertion = json.loads(label)["assertions"][0]
    assert assertion["predicate"] == "Event"
    assert assertion["factuality"] == "asserted"
    assert assertion["arguments"] == [{"entity_id": "departure", "role": "event_id"}]


def test_dataset_keeps_complete_results_with_a_filtered_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = target("Mira left.")
    payload["assertions"][0]["factuality"] = "speculative"
    monkeypatch.setattr(
        model_config,
        "create_backend",
        lambda _: CallableBackend(lambda **__: json.dumps(payload)),
    )
    (tmp_path / "source.jsonl").write_text(
        _source_line("one", "Mira left.") + "\n", encoding="utf-8"
    )
    assert (
        cli.main(
            [
                "build-dataset",
                "--input",
                str(tmp_path / "source.jsonl"),
                "--output",
                str(tmp_path / "results.jsonl"),
                "--rejected-output",
                str(tmp_path / "rejected.jsonl"),
                "--asserted-only",
            ]
        )
        == 0
    )
    result = SemanticParseResult.model_validate_json(
        (tmp_path / "results.jsonl").read_text(encoding="utf-8")
    )
    assert result.extraction.assertions[0].factuality == "speculative"
    metadata = json.loads(
        (tmp_path / "results.metadata.jsonl").read_text(encoding="utf-8")
    )
    assert metadata["metta"] == []
    assert metadata["metta_asserted_only"] is True


def test_resume_preserves_work_and_does_not_repeat_completed_calls(tmp_path):
    calls = []
    available = False

    def generate(*, prompt, model):
        text = _source_text(prompt)
        calls.append(text)
        if text == "Second." and not available:
            raise ConnectionError("offline")
        return json.dumps(target(text))

    parser = _parser(generate, model_name="resume-review")
    source = tmp_path / "source.txt"
    source.write_text("First.\nSecond.\n", encoding="utf-8")
    options = {
        "input_path": source,
        "output_path": tmp_path / "results.jsonl",
        "rejected_path": tmp_path / "rejected.jsonl",
        "student_pairs_path": tmp_path / "pairs.jsonl",
    }
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    checkpoint = tmp_path / "results.jsonl.checkpoint.json"
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["accepted"] == 1
    assert not options["output_path"].exists()
    available = True
    result = export_catalog_documents(parser, **options, resume=True)
    assert result.accepted == 2
    assert calls == ["First.", "Second.", "Second."]
    assert not checkpoint.exists()
    assert len(options["output_path"].read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize("changed", ["source", "artifact", "budget"])
def test_resume_rejects_changed_inputs_before_generation(tmp_path, changed):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        raise ConnectionError("offline")

    parser = _parser(generate, model_name="resume-review")
    source = tmp_path / "source.txt"
    source.write_text("First.\n", encoding="utf-8")
    options = {
        "input_path": source,
        "output_path": tmp_path / "results.jsonl",
        "rejected_path": tmp_path / "rejected.jsonl",
    }
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    if changed == "source":
        source.write_text("Changed.\n", encoding="utf-8")
    elif changed == "budget":
        parser._config = replace(parser._config, max_corrections=0)
    else:
        partial = tmp_path / "results.jsonl.partial"
        partial.write_text("corrupt", encoding="utf-8")
        state_path = tmp_path / "results.jsonl.checkpoint.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["files"]["documents"]["size"] = 7
        state_path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(parser, **options, resume=True)
    assert len(calls) == 1


def test_exported_results_convert_to_valid_miner_documents(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        _source_line("doc-1", "Mira left.")
        + "\n"
        + _source_line("doc-2", "Sol sang.")
        + "\n",
        encoding="utf-8",
    )
    catalog, bundle = load_catalog_bundle()
    export_catalog_documents(
        _parser(catalog=catalog),
        input_path=source,
        output_path=tmp_path / "results.jsonl",
        rejected_path=tmp_path / "rejected.jsonl",
    )

    converted = export_semantic_documents(
        tmp_path / "results.jsonl",
        tmp_path / "documents.jsonl",
        tmp_path / "documents.rejected.jsonl",
        bundle=bundle,
    )

    assert (converted.accepted, converted.rejected) == (2, 0)
    documents = [
        SemanticDocument.model_validate_json(line)
        for line in (tmp_path / "documents.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [document.document_id for document in documents] == ["doc-1", "doc-2"]
    assert documents[0].assertions[0].predicate == "Event"
    assert documents[0].parser.ontology_versions == catalog.versions


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _export_paths(root, name):
    return {
        "output_path": root / f"{name}.jsonl",
        "rejected_path": root / f"{name}.rejected.jsonl",
    }


def test_cli_replay_uses_latest_failure_and_normal_output_writers(
    tmp_path, monkeypatch
):
    source = tmp_path / "sources.jsonl"
    text = "Mira left."
    annotations = {"source_dataset": "pilot", "source_domain": "news"}
    manifest = json.dumps({"text": text, **annotations})
    source.write_text(manifest + "\n" + _source_line("doc-2", "Sol arrived.") + "\n")
    first = target(text)
    first["assertions"] *= 2
    first["entities"][0]["entity_type"] = "Entity"
    replies = iter(
        [{"run_discourse": True}, first, {}, {"run_discourse": False}, first, {}]
    )
    teacher = _parser(lambda **_: json.dumps(next(replies)))
    teacher._config = replace(teacher._config, enable_routing=True)
    original = _export_paths(tmp_path, "initial")
    export_catalog_documents(teacher, input_path=source, **original)
    rejects = original["rejected_path"]
    row1, row2 = _rows(rejects)
    assert (row1["line_number"], row1["raw_line"], row1["kind"]) == (
        1,
        manifest,
        "validation",
    )
    assert row1["attempts"] == row1["candidate_attempt"] == 2
    assert row1["failed_json"] == {}
    assert row1["errors"] == [
        "extraction: Extraction must contain at least one assertion or rule"
    ]
    assert (row1["original_assertion_count"], row1["original_entity_count"]) == (2, 1)
    assert row1["annotations"] == annotations
    assert row1["run_discourse"] and "discourse" in row1["prompt_version"]
    assert row2["attempts"] == 2
    # An experiment may supply optional diagnostics for the old candidate.
    row2["validation_stage"] = "previous_stage"
    rejects.write_text(json.dumps(row1) + "\n" + json.dumps(row2) + "\n")
    before = rejects.read_bytes()

    calls = []

    def correct(*, prompt, model):
        calls.append(prompt)
        assert prompt.startswith("## VALIDATION CORRECTION")
        saved = (row1, row2)[len(calls) - 1]
        assert json.loads(prompt.split("Previous JSON:\n")[1]) == saved["failed_json"]
        assert "\n".join(saved["errors"]) in prompt
        return json.dumps(target(text) if len(calls) == 1 else {"entities": []})

    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(correct)
    )
    pairs = tmp_path / "pairs.jsonl"
    assert (
        cli.main(
            [
                "export-documents",
                "--retry-rejected",
                str(rejects),
                "--output",
                str(tmp_path / "rescued.jsonl"),
                "--student-pairs-output",
                str(pairs),
                "--include-metta",
            ]
        )
        == 2
    )
    assert len(calls) == 2
    assert rejects.read_bytes() == before
    (accepted,) = _rows(tmp_path / "rescued.jsonl")
    assert accepted["provenance"]["repairs"] == [
        {"kind": "content_dropped", "detail": "assertions 2 -> 1, entities 1 -> 1"}
    ]
    assert accepted["document"] == row1["document"]
    assert accepted["provenance"]["prompt_version"] == row1["prompt_version"]
    for sidecar in (pairs, tmp_path / "rescued.metadata.jsonl"):
        (item,) = _rows(sidecar)
        assert item["document_id"] == row1["document"]["document_id"]
        assert all(item[k] == v for k, v in annotations.items())
    assert _rows(tmp_path / "rescued.metadata.jsonl")[0]["metta"]
    (still_failed,) = _rows(tmp_path / "rescued.rejected.jsonl")
    assert still_failed["attempts"] == still_failed["candidate_attempt"] == 3
    assert still_failed["failed_json"] == {"entities": []}
    assert still_failed.get("validation_stage") != "previous_stage"
    for field in (
        "line_number",
        "raw_line",
        "original_assertion_count",
        "original_entity_count",
        "document",
    ):
        assert still_failed[field] == row2[field]


def test_malformed_corrections_keep_last_object_and_its_own_errors(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(_source_line("doc-1", "Mira left.") + "\n")
    initial = _export_paths(tmp_path, "initial")
    replies = iter(["{}", "{bad"])
    export_catalog_documents(
        _parser(lambda **_: next(replies)), input_path=source, **initial
    )
    (original,) = _rows(initial["rejected_path"])
    assert original["kind"] == "malformed_correction"
    assert original["candidate_attempt"] == 1 and original["attempts"] == 2
    assert "invalid correction JSON" in original["error"]
    assert original["failed_json"] == {}
    assert original["errors"] == [
        "extraction: Extraction must contain at least one assertion or rule"
    ]

    calls = []

    def correct(*, prompt, model):
        calls.append(prompt)
        assert original["errors"][0] in prompt
        assert "invalid correction JSON" not in prompt
        return "[]" if len(calls) == 1 else json.dumps(target("Mira left."))

    teacher = _parser(correct)
    teacher._require_structured_output = True
    incompatible = _export_paths(tmp_path, "incompatible")
    export_catalog_documents(
        teacher, retry_rejected=initial["rejected_path"], **incompatible
    )
    (carried,) = _rows(incompatible["rejected_path"])
    assert all(carried[key] == value for key, value in original.items())
    assert "does not support JSON-schema decoding" in carried["replay_reason"]
    assert calls == []
    teacher._require_structured_output = False
    second = _export_paths(tmp_path, "second")
    export_catalog_documents(
        teacher, retry_rejected=incompatible["rejected_path"], **second
    )
    (latest,) = _rows(second["rejected_path"])
    assert latest["attempts"] == 3 and latest["candidate_attempt"] == 1
    assert "must be a JSON object" in latest["error"]
    assert latest["errors"] == original["errors"]
    result = export_catalog_documents(
        teacher,
        retry_rejected=second["rejected_path"],
        **_export_paths(tmp_path, "third"),
    )
    assert result.accepted == 1 and len(calls) == 2


def test_export_cli_requires_exactly_one_source():
    parser = cli.build_argument_parser()
    for args in ([], ["--input", "source.txt", "--retry-rejected", "rejects.jsonl"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["export-documents", "--output", "out.jsonl", *args])


def test_zero_budget_and_nonreplayable_records_make_no_calls(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        "\n".join(
            [
                "not-json",
                _source_line("a", "A."),
                _source_line("b", "B."),
                _source_line("c", "C."),
                _source_line("c", "Duplicate."),
            ]
        )
        + "\n"
    )
    replies = iter(
        ["{}", '{"run_discourse": false}', "[]", '{"run_discourse": false}', "{}"]
    )
    teacher = _parser(lambda **_: next(replies))
    teacher._config = replace(teacher._config, max_corrections=0, enable_routing=True)
    initial = _export_paths(tmp_path, "initial")
    export_catalog_documents(teacher, input_path=source, **initial)
    records = _rows(initial["rejected_path"])
    assert [r["kind"] for r in records] == [
        "invalid_source",
        "routing",
        "initial_response",
        "validation",
        "duplicate",
    ]
    assert [r["attempts"] for r in records] == [0, 0, 1, 1, 0]
    assert all("failed_json" not in records[i] for i in (0, 1, 2, 4))
    legacy = {"line_number": 81, "raw_line": "original", "error": "old error"}
    corrupt = {**records[3], "attempts": False}
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        "bad JSON\n" + "\n".join(map(json.dumps, [legacy, corrupt, *records])) + "\n"
    )
    before = mixed.read_bytes()

    def unexpected(**_):
        pytest.fail("Replay must make zero model calls")

    teacher = _parser(unexpected)
    teacher._config = replace(teacher._config, max_corrections=0)
    output = _export_paths(tmp_path, "retry")
    export_catalog_documents(teacher, retry_rejected=mixed, **output)
    rows = _rows(output["rejected_path"])
    assert [r["kind"] for r in rows] == [
        "invalid_rejection",
        "legacy",
        "invalid_rejection",
        *[r["kind"] for r in records],
    ]
    assert all(row["replay_reason"] for row in rows)
    assert all(rows[1][key] == value for key, value in legacy.items())
    assert all(rows[6][key] == value for key, value in records[3].items())
    assert mixed.read_bytes() == before
    teacher._config = replace(teacher._config, max_corrections=2)
    only_invalid = tmp_path / "no-candidates.jsonl"
    only_invalid.write_text(
        "\n".join(json.dumps(r) for r in rows if r["kind"] != "validation")
    )
    result = export_catalog_documents(
        teacher, retry_rejected=only_invalid, **_export_paths(tmp_path, "nonreplayable")
    )
    assert result.accepted == 0 and result.rejected == 7


def test_interrupted_replay_resumes_with_same_input_and_settings(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("First.\nSecond.\n")
    teacher = _parser(lambda **_: "{}")
    teacher._config = replace(teacher._config, max_corrections=0)
    initial = _export_paths(tmp_path, "initial")
    export_catalog_documents(teacher, input_path=source, **initial)
    rejects = initial["rejected_path"]
    rows = _rows(rejects)
    # Include a duplicate of a completed row after the interruption.
    with rejects.open("a") as handle:
        handle.write(json.dumps(rows[0]) + "\n")
    before = rejects.read_bytes()
    calls = []

    def correct(*, prompt, model):
        assert prompt.startswith("## VALIDATION CORRECTION")
        text = "First." if "First." in prompt else "Second."
        calls.append(text)
        if len(calls) == 2:
            raise ConnectionError("private provider detail")
        return json.dumps(target(text))

    teacher = _parser(correct)
    output = _export_paths(tmp_path, "retry")
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(teacher, retry_rejected=rejects, **output)
    checkpoint = json.loads((tmp_path / "retry.jsonl.checkpoint.json").read_text())
    assert (
        checkpoint["accepted"] == 1
        and checkpoint["identity"]["mode"] == "retry_rejected"
    )
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(teacher, input_path=rejects, resume=True, **output)
    # Even a byte-only change to the same input path invalidates the checkpoint.
    rejects.write_bytes(before + b"\n")
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(teacher, retry_rejected=rejects, resume=True, **output)
    rejects.write_bytes(before)
    teacher._config = replace(teacher._config, max_corrections=2)
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(teacher, retry_rejected=rejects, resume=True, **output)
    teacher._config = replace(teacher._config, max_corrections=1)
    result = export_catalog_documents(
        teacher, retry_rejected=rejects, resume=True, **output
    )
    assert calls == ["First.", "Second.", "Second."]
    assert result.accepted == 2 and result.rejected == 1
    assert _rows(output["rejected_path"])[0]["kind"] == "duplicate"
    assert rejects.read_bytes() == before


@pytest.mark.parametrize(
    "collision",
    ["output_path", "rejected_path", "metadata_output", "student_pairs_path"],
)
def test_replay_refuses_output_aliases(tmp_path, collision):
    rejects = tmp_path / "prior.jsonl"
    rejects.write_text("original rejected data\n")
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(rejects)
    outputs = _export_paths(tmp_path, "rescued")
    outputs[collision] = alias
    with pytest.raises(ValueError, match="must all differ"):
        export_catalog_documents(_parser(), retry_rejected=rejects, **outputs)
    assert rejects.read_text() == "original rejected data\n"


def test_replay_checkpoint_temp_cannot_overwrite_input_via_hardlink(tmp_path):
    rejects = tmp_path / "prior.jsonl"
    rejects.write_bytes(b"original data\n")
    (tmp_path / "rescued.jsonl.checkpoint.json.tmp").hardlink_to(rejects)
    with pytest.raises(ValueError, match="must all differ"):
        export_catalog_documents(
            _parser(), retry_rejected=rejects, **_export_paths(tmp_path, "rescued")
        )
    assert rejects.read_bytes() == b"original data\n"
