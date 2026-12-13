"""Revised teacher loop, including the payload/diagnostic pairing on replay."""

import json
from copy import deepcopy

import pytest

from parser.semantic.backends import OllamaBackend
from parser.semantic.catalog_document_export import export_catalog_documents
from parser.semantic.schema import SourceDocument
from parser.semantic.semantic_parser import (
    ReferenceSemanticParser,
    SemanticParseError,
    SemanticParserConfig,
)
from tests.semantic_fixtures import target

DOC = SourceDocument(
    document_id="example",
    corpus_id="fixture",
    source_text="Mira left.",
    context="Context marker 923.",
)


class Client:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, **request):
        self.requests.append(request)
        return {"response": json.dumps(next(self.responses)), "done_reason": "stop"}


def teacher(*responses, budget=1, route=False, strategy="revised"):
    client = Client(responses)
    parser = ReferenceSemanticParser(
        backend=OllamaBackend(client=client),
        config=SemanticParserConfig(
            model_name="qwen3:8b",
            max_corrections=budget,
            enable_routing=route,
            correction_strategy=strategy,
        ),
    )
    return parser, client.requests


def broken(ref):
    data = target(DOC.source_text)
    data["assertions"][0]["arguments"][0]["entity_id"] = ref
    return data


def fixable():
    data = target(DOC.source_text)
    data["assertions"][0]["arguments"][0]["role"] = "wrong"
    return data


@pytest.mark.parametrize("discourse", [False, True])
def test_original_guidance_and_one_input_block(discourse):
    parser, calls = teacher(
        {"run_discourse": discourse},
        broken("absent"),
        target(DOC.source_text),
        route=True,
    )
    parser.parse_document(DOC)
    route, initial, correction = calls
    guidance = initial["prompt"].split("## 14. INPUT")[0].rstrip()
    prompt = correction["prompt"]
    assert prompt.count(guidance) == 1
    assert ("STAGE 1: DISCOURSE ANALYSIS" in prompt) is discourse
    assert prompt.count(DOC.context) == 1
    assert prompt.split("Previous JSON:")[0].count(DOC.source_text) == 1
    assert correction["format"] != initial["format"]
    assert prompt.endswith(json.dumps(broken("absent")))


@pytest.mark.parametrize("budget", [0, 1, 2, 3])
def test_teacher_budget_pairs_each_replacement_with_its_own_errors(budget):
    failed = [broken(f"missing_{i}") for i in range(budget + 1)]
    parser, calls = teacher(*failed, budget=budget)
    with pytest.raises(SemanticParseError) as result:
        parser.parse_document(DOC)
    state = result.value.correction
    assert state.attempts == state.candidate_attempt == len(calls) == budget + 1
    assert state.failed_json == failed[-1]
    assert f"missing_{budget}" in str(state.errors)
    for i, call in enumerate(calls[1:]):
        feedback, payload = (
            call["prompt"]
            .split("Validation errors:\n")[-1]
            .split("\n\nPrevious JSON:\n")
        )
        assert json.loads(payload) == failed[i]
        assert f"missing_{i}" in feedback
        if i:
            assert f"missing_{i-1}" not in feedback
        assert call["format"] == calls[1]["format"]


def test_safe_repair_and_zero_budget():
    parser, calls = teacher(fixable())
    result = parser.parse_document(DOC)
    assert len(calls) == 1
    assert any(r.kind == "deterministic_repair" for r in result.provenance.repairs)
    parser, calls = teacher(fixable(), budget=0)
    with pytest.raises(SemanticParseError):
        parser.parse_document(DOC)
    assert len(calls) == 1


def test_partial_edits_discarded_and_count_loss_recorded():
    payload = fixable()
    payload["assertions"].extend(broken("still_missing")["assertions"])
    initial, _ = teacher(payload, budget=0)
    with pytest.raises(SemanticParseError) as exc:
        initial.parse_document(DOC)
    saved = exc.value.correction
    original = deepcopy(saved)
    parser, calls = teacher(target(DOC.source_text))
    with pytest.raises(ValueError, match="validation errors"):
        parser.retry_rejected(saved.model_copy(update={"errors": ["stale"]}))
    with pytest.raises(ValueError, match="guidance"):
        parser.retry_rejected(saved.model_copy(update={"run_discourse": True}))
    result = parser.retry_rejected(saved)
    assert saved == original and len(calls) == 1
    assert calls[0]["prompt"].endswith(
        "Validation errors:\n"
        + "\n".join(saved.errors)
        + "\n\nPrevious JSON:\n"
        + json.dumps(payload)
    )
    assert any(r.kind == "content_dropped" for r in result.provenance.repairs)


def test_export_persists_latest_failure_and_replay_uses_it(tmp_path):
    source = tmp_path / "docs.jsonl"
    source.write_text(
        json.dumps(
            {"document_id": "doc", "corpus_id": "test", "source_text": DOC.source_text}
        )
        + "\n"
    )
    parser, calls = teacher(broken("initial"), broken("later"))
    rejection = tmp_path / "failed.jsonl"
    export_catalog_documents(
        parser,
        input_path=source,
        output_path=tmp_path / "accepted",
        rejected_path=rejection,
    )
    row = json.loads(rejection.read_text())
    assert row["attempts"] == 2 and row["failed_json"] == broken("later")
    assert "later" in str(row["errors"])
    replay, requests = teacher(target(DOC.source_text))
    export_catalog_documents(
        replay,
        retry_rejected=rejection,
        output_path=tmp_path / "rescued",
        rejected_path=tmp_path / "remaining",
    )
    assert len(requests) == 1 and requests[0]["prompt"].endswith(
        json.dumps(broken("later"))
    )
    assert (
        json.loads((tmp_path / "rescued").read_text())["document"]["document_id"]
        == "doc"
    )


def test_standard_remains_default_and_strategy_is_validated():
    assert SemanticParserConfig(model_name="teacher").correction_strategy == "standard"
    with pytest.raises(ValueError, match="correction_strategy"):
        SemanticParserConfig(model_name="teacher", correction_strategy="unknown")
    parser, calls = teacher(fixable(), target(DOC.source_text), strategy="standard")
    parser.parse_document(DOC)
    assert calls[1]["prompt"].startswith("## VALIDATION CORRECTION")
    assert calls[0]["format"] == calls[1]["format"]


@pytest.mark.parametrize("strategy", ["standard", "revised"])
def test_cli_strategy_override_selects_generation_schema(
    strategy, tmp_path, monkeypatch, capsys
):
    import yaml

    from parser.semantic import cli, model_config

    other = "standard" if strategy == "revised" else "revised"
    config = tmp_path / "profiles.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "active": "chosen",
                "profiles": {
                    "chosen": {
                        "provider": "ollama",
                        "model": "qwen3:8b",
                        "correction_strategy": other,
                        "max_corrections": 0,
                    }
                },
            }
        )
    )
    client = Client(
        [{"run_discourse": False}, broken("missing"), target(DOC.source_text)]
    )
    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: OllamaBackend(client=client)
    )
    assert (
        model_config.build_reference_semantic_parser(config)._config.correction_strategy
        == other
    )
    assert (
        cli.main(
            [
                "--config",
                str(config),
                "parse",
                DOC.source_text,
                "--max-corrections",
                "1",
                "--correction-strategy",
                strategy,
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["document"]["source_text"]
        == DOC.source_text
    )
    _, initial, correction = client.requests
    assert (initial["format"] != correction["format"]) == (strategy == "revised")
    assert ("REFERENCE GUIDANCE" in correction["prompt"]) == (strategy == "revised")
