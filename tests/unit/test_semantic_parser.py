"""Unit tests for structured semantic-parser orchestration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import repeat
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from parser.ontology.catalog import load_ontology_catalog
from parser.semantic import (
    ModelGenerationError,
    ReferenceSemanticParser,
    SemanticParseError,
    SemanticParserConfig,
)
from parser.semantic.schema import (
    SEMANTIC_CONTRACT_VERSION,
    SemanticParseResult,
    SourceDocument,
)
from parser.semantic.semantic_parser import DistilledSemanticParser
from tests.semantic_fixtures import target, write_checkpoint_metadata


class FakeBackend:
    """Return fixed or scripted model output and record generation requests."""

    provider_name = "fake"

    def __init__(
        self, output: str | list[str], *, error: Exception | None = None
    ) -> None:
        self.outputs = repeat(output) if isinstance(output, str) else iter(output)
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, *, prompt: str, model: str) -> str:
        self.calls.append((prompt, model))
        if self.error is not None:
            raise self.error
        return next(self.outputs)


def _teacher(
    output: str | list[str],
    *,
    catalog=None,
    error: Exception | None = None,
    enable_routing=False,
    meaning_checker=None,
    **config,
) -> tuple[ReferenceSemanticParser, FakeBackend]:
    backend = FakeBackend(output, error=error)
    parser = ReferenceSemanticParser(
        backend=backend,
        config=SemanticParserConfig(
            model_name="teacher-model",
            enable_routing=enable_routing,
            **config,
        ),
        catalog=catalog,
        meaning_checker=meaning_checker,
    )
    return parser, backend


def _has_payload(source: str) -> dict[str, Any]:
    return {
        "entities": [
            {
                "id": "Mira",
                "entity_type": "Entity",
                "mention": {"text": "Mira"},
            },
            {
                "id": "car",
                "entity_type": "Entity",
                "mention": {"text": "car"},
            },
        ],
        "assertions": [
            {
                "predicate": "Has",
                "relation": " own ",
                "arguments": [
                    {"entity_id": "Mira", "role": " OWNER "},
                    {"entity_id": "car", "role": " possessed "},
                ],
                "fallback": True,
                "confidence": 0.95,
                "evidence": [{"text": source}],
            }
        ],
        "rules": [],
    }


def _specific_rule_payload(source: str, *, duplicate_antecedent: bool = False):
    entities = [
        {
            "id": "mira",
            "entity_type": "Entity",
            "mention": {"text": "Mira"},
        },
        {
            "id": "red",
            "entity_type": "Entity",
            "mention": {"text": "red"},
        },
        {
            "id": "nice",
            "entity_type": "Entity",
            "mention": {"text": "nice"},
        },
    ]
    antecedent = {
        "predicate": "PropertyOf",
        "arguments": [
            {"entity_id": "mira", "role": "entity"},
            {"entity_id": "red", "role": "property"},
        ],
        "factuality": "hypothetical",
        "confidence": 0.95,
        "evidence": [{"text": "Mira is red"}],
    }
    consequent = {
        "predicate": "PropertyOf",
        "arguments": [
            {"entity_id": "mira", "role": "entity"},
            {"entity_id": "nice", "role": "property"},
        ],
        "factuality": "hypothetical",
        "confidence": 0.95,
        "evidence": [{"text": "Mira is nice."}],
    }
    assertions = [antecedent] if duplicate_antecedent else []
    return {
        "entities": entities,
        "assertions": assertions,
        "rules": [
            {
                "scope": "specific",
                "antecedents": [antecedent],
                "consequents": [consequent],
                "evidence": [{"text": source}],
            }
        ],
    }


def test_parser_config_rejects_empty_model_name() -> None:
    with pytest.raises(ValueError, match="model_name cannot be empty"):
        SemanticParserConfig(
            model_name="   ",
            enable_routing=False,
        )


def test_prompt_contains_source_context_and_selected_catalog() -> None:
    catalog = load_ontology_catalog(modules=("upper",))
    parser, _ = _teacher(json.dumps(target("Mira left.")), catalog=catalog)

    prompt = parser.build_document_prompt("Mira left.", context="Earlier event.")

    assert "Ontology versions: upper-v1" in prompt.text
    assert "Background context:\nEarlier event." in prompt.text
    assert "Source text:\nMira left." in prompt.text
    assert prompt.version.startswith("general-v1+sha256.")
    assert prompt.version == parser.prompt_version


@pytest.mark.parametrize("value", [-1, True, 1.5, "2", None])
def test_invalid_correction_budget(value):
    with pytest.raises(ValueError, match="max_corrections"):
        SemanticParserConfig(model_name="teacher", max_corrections=value)


@pytest.mark.parametrize(
    "config,calls", [({"max_corrections": 0}, 1), ({}, 2), ({"max_corrections": 2}, 3)]
)
def test_exhausted_budget(config, calls):
    parser, backend = _teacher("{}", **config)
    with pytest.raises(SemanticParseError, match="at least one assertion or rule"):
        parser.parse("Mira left.")
    assert len(backend.calls) == calls


def test_corrections_follow_latest_candidate_and_route_only_once():
    source = "Mira left."
    first = target(source)
    first["assertions"][0]["confidence"] = 9
    second = target(source)
    second["entities"][0]["entity_type"] = "Entity"
    parser, backend = _teacher(
        [
            json.dumps(item)
            for item in ({"run_discourse": True}, first, second, target(source))
        ],
        enable_routing=True,
        max_corrections=2,
    )
    result = parser.parse(source, context="Earlier.")
    assert result.extraction.entities[0].entity_type == "Event"
    assert "discourse" in result.provenance.prompt_version
    assert len(backend.calls) == 4
    prompts = [prompt for prompt, _ in backend.calls]
    assert sum("routing component" in prompt.lower() for prompt in prompts) == 1
    for prompt, candidate in zip(prompts[2:], (first, second), strict=True):
        assert prompt.count("Source text:\n" + source) == 1
        assert prompt.count("Earlier.") == 1
        assert json.loads(prompt.split("Previous JSON:\n")[1]) == candidate
    first_feedback, second_feedback = (
        prompt.split("Validation errors:\n")[1].split("\n\nPrevious JSON:")[0]
        for prompt in prompts[2:]
    )
    assert (
        first_feedback
        == "assertions[0].confidence (Event): Input should be less than or equal to 1, got 9"
    )
    assert (
        second_feedback
        == "assertions[0].arguments[0] (Event): expected Event, got Entity 'e1'"
    )


def test_first_valid_correction_stops_loop():
    parser, backend = _teacher(
        ["{}", json.dumps(target("Mira left."))], max_corrections=2
    )
    assert parser.parse("Mira left.").extraction.assertions[0].predicate == "Event"
    assert len(backend.calls) == 2


def test_teacher_error_keeps_original_counts_and_latest_candidate():
    document = SourceDocument(
        document_id="doc-1", corpus_id="pilot", source_text="Mira left."
    )
    original = {"entities": "wrong shape", "assertions": [{}, {}]}
    parser, backend = _teacher([json.dumps(original), "{}"])
    with pytest.raises(SemanticParseError) as caught:
        parser.parse_document(document, annotations={"source_domain": "news"})
    error = caught.value
    assert error.document == document and error.annotations == {"source_domain": "news"}
    assert error.kind == "validation" and error.attempts == len(backend.calls) == 2
    state = error.correction
    assert state is not None and state.candidate_attempt == 2
    assert state.failed_json == {} and len(state.errors) == 1
    assert state.original_entity_count is None and state.original_assertion_count == 2


@pytest.mark.parametrize(
    "response,reason",
    [
        ("", "empty correction"),
        ("{broken", "invalid correction JSON"),
        ("[]", "must be a JSON object"),
    ],
)
def test_undecodable_correction_stops_without_reusing_previous_candidate(
    response, reason
):
    parser, backend = _teacher(["{}", response], max_corrections=2)
    with pytest.raises(SemanticParseError, match=reason) as caught:
        parser.parse("Mira left.")
    assert "at least one assertion" not in str(caught.value)
    assert len(backend.calls) == 2


def test_parse_returns_versioned_result_and_uses_one_backend_call() -> None:
    source = "Mira left."
    parser, backend = _teacher(json.dumps(target(source)))

    result = parser.parse(source)

    assert isinstance(result, SemanticParseResult)
    assert result.contract_version == SEMANTIC_CONTRACT_VERSION
    assert result.document.source_text == source
    assert result.provenance.provider == "fake"
    assert result.provenance.model == "teacher-model"
    assert result.provenance.prompt_version == parser.prompt_version
    assert len(backend.calls) == 1
    assert backend.calls[0][1] == "teacher-model"


def test_parse_normalizes_names_and_applies_only_explicit_aliases() -> None:
    source = "Mira owns a car."
    payload = _has_payload(source)
    payload["assertions"][0]["predicate"] = "Evaluation"
    parser, _ = _teacher(json.dumps(payload))

    result = parser.parse_document(
        SourceDocument(
            document_id="alias-test",
            corpus_id="unit-tests",
            source_text=source,
        ),
        aliases={"own": "possess"},
    )

    assertion = result.extraction.assertions[0]
    assert [entity.id for entity in result.extraction.entities] == ["mira", "car"]
    assert assertion.predicate == "Evaluation"
    assert assertion.relation == "possess"
    assert assertion.fallback is True
    assert assertion.arguments[0].role == "owner"
    assert assertion.arguments[1].role == "possessed"


def test_repairs_catalog_predicate_contract_and_records_repair() -> None:
    source = "Mira owns a car."
    parser, _ = _teacher(json.dumps(_has_payload(source)))

    result = parser.parse(source)
    assertion = result.extraction.assertions[0]

    assert assertion.predicate == "Has"
    assert assertion.relation is None
    assert assertion.fallback is False
    assert result.provenance.repairs[0].kind == "predicate_contract"


def test_rejects_unknown_predicate_and_catalog_role_order() -> None:
    unknown = target("Mira left.")
    unknown["assertions"][0]["predicate"] = "InventedPredicate"
    with pytest.raises(SemanticParseError, match="Unknown semantic predicate"):
        _teacher(json.dumps(unknown))[0].parse("Mira left.")

    wrong_roles = _has_payload("Mira owns a car.")
    wrong_roles["assertions"][0]["relation"] = None
    wrong_roles["assertions"][0]["fallback"] = False
    wrong_roles["assertions"][0]["arguments"].reverse()
    with pytest.raises(SemanticParseError, match="requires argument roles"):
        _teacher(json.dumps(wrong_roles))[0].parse("Mira owns a car.")


def test_context_is_not_a_source_for_entity_mentions_or_evidence() -> None:
    source = "She left."
    parser, backend = _teacher(json.dumps(target("Nora arrived yesterday.")))

    with pytest.raises(SemanticParseError, match="not in the source text"):
        parser.parse(source, context="Nora arrived yesterday.")
    assert "Background context:\nNora arrived yesterday." in backend.calls[0][0]
    assert "Source text:\nShe left." in backend.calls[0][0]


def test_preserves_specific_rule_and_renders_hypothetical_literals() -> None:
    source = "If Mira is red, Mira is nice."
    parser, _ = _teacher(json.dumps(_specific_rule_payload(source)))

    result = parser.parse(source)
    rule = result.extraction.rules[0]

    assert result.extraction.assertions == []
    assert rule.scope == "specific"
    assert rule.antecedents[0].factuality == "hypothetical"
    assert rule.consequents[0].factuality == "hypothetical"
    assert parser.render_metta(result) == [
        "(Implies (PropertyOf mira red) (PropertyOf mira nice))"
    ]


def test_removes_a_standalone_copy_of_a_rule_literal_and_records_repair() -> None:
    source = "If Mira is red, Mira is nice."
    parser, _ = _teacher(
        json.dumps(_specific_rule_payload(source, duplicate_antecedent=True))
    )

    result = parser.parse(source)

    assert result.extraction.assertions == []
    assert [repair.kind for repair in result.provenance.repairs] == ["rule_duplicate"]


@pytest.mark.parametrize("output", ["not JSON", "[]", "{}"])
def test_rejects_invalid_or_empty_extraction_output(output: str) -> None:
    with pytest.raises(SemanticParseError):
        _teacher(output)[0].parse("Mira left.")


@pytest.mark.parametrize("output", ["", "{broken", "[]"])
def test_initial_decode_failure_never_enters_correction_loop(output):
    parser, backend = _teacher(output, max_corrections=2)
    with pytest.raises(SemanticParseError):
        parser.parse("Mira left.")
    assert len(backend.calls) == 1


def test_wraps_backend_failures_and_rejects_empty_source() -> None:
    parser, backend = _teacher("", error=RuntimeError("private provider detail"))
    with pytest.raises(ModelGenerationError, match="backend raised RuntimeError"):
        parser.parse("Mira left.")
    assert len(backend.calls) == 1

    backend.calls.clear()
    with pytest.raises(ValueError, match="empty"):
        parser.parse("  ")
    assert backend.calls == []


@pytest.fixture
def distilled_student(monkeypatch, tmp_path):
    tokenizer = MagicMock()
    tokenizer.pad_token = "<pad>"
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 1
    encoding = {
        "input_ids": torch.tensor([[2, 3]]),
        "attention_mask": torch.ones(1, 2),
    }
    tokenizer.return_value.to.return_value = encoding
    tokenizer.decode.return_value = json.dumps(target("Mira left."))
    write_checkpoint_metadata(tmp_path)
    model = MagicMock()
    model.device = "cpu"
    model.generate.return_value = torch.tensor([[2, 3, 4]])
    monkeypatch.setattr(
        "parser.semantic.semantic_parser.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(
        "parser.semantic.semantic_parser.AutoModelForCausalLM.from_pretrained",
        lambda *args, **kwargs: model,
    )
    parser = DistilledSemanticParser.from_pretrained(
        str(tmp_path), max_new_tokens=42, num_beams=2
    )
    parser._config = SemanticParserConfig(
        model_name=parser.model_name,
        enable_routing=False,
    )
    return parser, tokenizer, model


def test_distilled_parser_uses_shared_prompt_and_returns_current_result(
    distilled_student,
) -> None:
    from parser.student.student_prompt import build_student_prompt

    parser, tokenizer, model = distilled_student
    result = parser.parse("Mira left.")

    assert result.contract_version == SEMANTIC_CONTRACT_VERSION
    tokenizer.assert_called_once_with(
        build_student_prompt("Mira left."),
        return_tensors="pt",
        add_special_tokens=False,
    )
    assert model.generate.call_args.kwargs["max_new_tokens"] == 42
    assert model.generate.call_args.kwargs["num_beams"] == 2
    model.generate.assert_called_once()


def test_student_validation_failure_still_generates_once(distilled_student):
    parser, tokenizer, model = distilled_student
    tokenizer.decode.return_value = "{}"
    with pytest.raises(SemanticParseError, match="at least one assertion"):
        parser.parse("Mira left.")
    model.generate.assert_called_once()


def test_distilled_parser_rejects_old_checkpoint_before_loading_weights(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "training_metadata.json").write_text(
        json.dumps({"target_contract_version": "semantic-document-v1"}),
        encoding="utf-8",
    )
    loader = MagicMock()
    monkeypatch.setattr(
        "parser.semantic.semantic_parser.AutoTokenizer.from_pretrained", loader
    )

    with pytest.raises(ValueError, match="wrong target contract"):
        DistilledSemanticParser.from_pretrained(str(tmp_path))
    loader.assert_not_called()


def test_distilled_precision_respects_requested_device(monkeypatch, tmp_path) -> None:
    write_checkpoint_metadata(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    tokenizer = MagicMock()
    monkeypatch.setattr(
        "parser.semantic.semantic_parser.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: tokenizer,
    )
    loader = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(
        "parser.semantic.semantic_parser.AutoModelForCausalLM.from_pretrained",
        loader,
    )

    DistilledSemanticParser.from_pretrained(str(tmp_path), device="cpu")

    assert loader.call_args.kwargs["torch_dtype"] == torch.float32
    assert loader.call_args.kwargs["device_map"] == "cpu"


def test_restores_quote_case_and_records_repair() -> None:
    source = "Students own a car."
    payload = _has_payload(source)
    payload["entities"][0] = {
        "id": "students",
        "entity_type": "Entity",
        "mention": {"text": "students"},
    }
    payload["assertions"][0]["arguments"][0]["entity_id"] = "students"
    parser, _ = _teacher(json.dumps(payload))

    result = parser.parse(source)

    mention = result.extraction.entities[0].mention
    assert mention is not None
    assert mention.text == "Students"
    assert result.locate(mention) == (0, 8)
    assert [repair.kind for repair in result.provenance.repairs] == [
        "quote_case",
        "predicate_contract",
    ]


def test_quote_with_other_words_is_still_rejected() -> None:
    source = "Students own a car."
    payload = _has_payload(source)
    payload["entities"][0]["mention"] = {"text": "pupils"}
    parser, _ = _teacher(json.dumps(payload))

    with pytest.raises(SemanticParseError, match="not in the source text"):
        parser.parse(source)


@pytest.mark.parametrize(
    "assertions,entities,expected",
    [
        (2, 2, "assertions 2 -> 1, entities 2 -> 2"),
        (1, 3, "assertions 1 -> 1, entities 3 -> 2"),
        (2, 3, "assertions 2 -> 1, entities 3 -> 2"),
        (1, 2, None),
        (0, 1, None),
        (None, 3, "assertions unknown -> 1, entities 3 -> 2"),
        (None, 2, None),
        (2, None, "assertions 2 -> 1, entities unknown -> 2"),
    ],
)
def test_accepted_correction_counts_raw_content(assertions, entities, expected):
    source = "Mira owns a car."
    original = {
        "assertions": [{}] * assertions if assertions is not None else "unknown",
        "entities": [{}] * entities if entities is not None else "unknown",
    }
    parser, backend = _teacher(
        [json.dumps(original), "{}", json.dumps(_has_payload(source))],
        max_corrections=2,
    )
    repairs = parser.parse(source).provenance.repairs
    assert len(backend.calls) == 3
    assert repairs[0].kind == "predicate_contract"
    assert [repair.model_dump() for repair in repairs[1:]] == (
        [{"kind": "content_dropped", "detail": expected}] if expected else []
    )


def test_accepted_correction_deduplication_does_not_count_as_model_loss():
    source = "If Mira is red, Mira is nice."
    corrected = _specific_rule_payload(source, duplicate_antecedent=True)
    invalid = {**corrected, "unexpected_field": True}
    parser, _ = _teacher([json.dumps(invalid), json.dumps(corrected)])
    result = parser.parse(source)
    assert result.extraction.assertions == []
    assert [repair.kind for repair in result.provenance.repairs] == ["rule_duplicate"]


@dataclass(frozen=True)
class FakeFinding:
    assertion_index: int | None
    category: str
    message: str
    score: float | None = None


@pytest.mark.parametrize("after,choose", [(0, True), (1, True), (2, False), (3, False)])
def test_semantic_selection_uses_strict_finding_count(after, choose):
    source = "Mira left."
    first = target(source)
    first["assertions"] *= 2
    original = [
        FakeFinding(1, "grounding", "Check the quoted evidence.", 0.98765),
        FakeFinding(None, "coverage", "Review the source."),
    ]
    checker = MagicMock(side_effect=[original, [original[0]] * after])
    parser, backend = _teacher(
        [json.dumps(first), json.dumps(target(source))],
        max_corrections=0,
        meaning_checker=checker,
    )
    result = parser.parse(source, context="Prior context")
    assert result is checker.call_args_list[int(choose)].args[0]
    assert checker.call_count == len(backend.calls) == 2
    assert [r.kind for r in result.provenance.repairs] == (
        ["content_dropped"] if choose else []
    )
    prompt = backend.calls[1][0]
    assert "assertions[1] (grounding): Check the quoted evidence." in prompt
    assert "document (coverage): Review the source." in prompt
    assert "Prior context" in prompt and source in prompt and "0.98765" not in prompt
    assert json.loads(prompt.split("Previous JSON:\n")[1]) == checker.call_args_list[
        0
    ].args[0].extraction.model_dump(mode="json")


@pytest.mark.parametrize("replacement", ["{bad", "{}", "[]"])
def test_invalid_semantic_candidate_keeps_accepted_result(replacement):
    source = "Mira left."
    checker = MagicMock(
        return_value=[FakeFinding(None, "coverage", "Review the source.")]
    )
    parser, backend = _teacher(
        [json.dumps(target(source)), replacement], meaning_checker=checker
    )
    assert parser.parse(source) is checker.call_args.args[0]
    assert checker.call_count == 1 and len(backend.calls) == 2


def test_semantic_checker_without_findings_uses_no_generation():
    checker = MagicMock(return_value=[])
    parser, backend = _teacher(
        json.dumps(target("Mira left.")), meaning_checker=checker
    )
    assert parser.parse("Mira left.") is checker.call_args.args[0]
    assert checker.call_count == len(backend.calls) == 1


def test_disabled_semantic_checker_is_never_called():
    checker = MagicMock()
    parser, backend = _teacher(
        json.dumps(target("Mira left.")), meaning_checker=checker
    )
    parser.meaning_checker = None
    assert parser.parse("Mira left.").provenance.repairs == []
    checker.assert_not_called()
    assert len(backend.calls) == 1


def test_replayed_semantic_winner_restores_original_count():
    source = "Mira left."
    full = target(source)
    full["assertions"] *= 2
    parser, _ = _teacher(json.dumps({**full, "extra": True}), max_corrections=0)
    with pytest.raises(SemanticParseError) as caught:
        parser.parse(source)
    saved = caught.value.correction
    assert saved is not None
    checker = MagicMock(
        side_effect=[[FakeFinding(None, "coverage", "Restore omitted content.")], []]
    )
    parser, backend = _teacher(
        [json.dumps(target(source)), json.dumps(full)], meaning_checker=checker
    )
    result = parser.retry_rejected(saved)
    structural = checker.call_args_list[0].args[0]
    assert [r.kind for r in structural.provenance.repairs] == ["content_dropped"]
    assert result.provenance.repairs == [] and len(result.extraction.assertions) == 2
    assert len(backend.calls) == 2


def test_semantic_infrastructure_failure_propagates():
    checker = MagicMock(side_effect=ValueError("checker unavailable"))
    parser, _ = _teacher(json.dumps(target("Mira left.")), meaning_checker=checker)
    with pytest.raises(RuntimeError, match="Semantic checker failed"):
        parser.parse("Mira left.")
    checker.side_effect = None
    checker.return_value = [FakeFinding(None, "coverage", "Review.")]
    parser, _ = _teacher([json.dumps(target("Mira left."))], meaning_checker=checker)
    # The scripted backend exhausts its responses during semantic generation.
    with pytest.raises(ModelGenerationError):
        parser.parse("Mira left.")


@pytest.mark.parametrize("invalid", [False, True])
def test_student_never_corrects_with_teacher_budget(
    distilled_student, monkeypatch, tmp_path, invalid
):
    from parser.semantic.catalog_document_export import export_catalog_documents

    parser, tokenizer, model = distilled_student
    parser._config = SemanticParserConfig(model_name="qwen3:8b", max_corrections=3)
    parser.meaning_checker = MagicMock(side_effect=AssertionError)
    monkeypatch.setattr(
        parser, "_apply_repairs", lambda *_: pytest.fail("student repair")
    )
    assert not hasattr(parser, "repair_extraction_payload")
    assert not hasattr(parser, "retry_rejected")
    if invalid:
        tokenizer.decode.return_value = json.dumps(target("Mira left.")).replace(
            "Mira", "MIRA"
        )
        with pytest.raises(SemanticParseError):
            parser.parse("Mira left.")
    else:
        assert not parser.parse("Mira left.").provenance.repairs
    for mode in ("input_path", "retry_rejected"):
        with pytest.raises(ValueError, match="teacher parser"):
            export_catalog_documents(
                parser,
                **{mode: tmp_path / "input"},
                output_path=tmp_path / "out",
                rejected_path=tmp_path / "bad",
            )
    model.generate.assert_called_once()
    parser.meaning_checker.assert_not_called()
