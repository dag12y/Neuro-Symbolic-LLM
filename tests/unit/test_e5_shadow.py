"""Exercise the standalone strategy with real parsing and stubbed model I/O."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from parser.ontology.catalog import DEFAULT_BUNDLE_MANIFEST, load_manifest_catalog
from parser.semantic.backends import OllamaBackend
from parser.semantic.e5_shadow import E5Shadow
from parser.semantic.schema import SemanticRepair, SourceDocument
from parser.semantic.semantic_parser import (
    ModelGenerationError,
    ReferenceSemanticParser,
    SemanticParseError,
    SemanticParserConfig,
)


class Client:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, **kwargs):
        self.requests.append(kwargs)
        response, reason = next(self.responses)
        return SimpleNamespace(
            response=json.dumps(response),
            done_reason=reason,
            prompt_eval_count=11,
            eval_count=7,
            total_duration=1000,
        )


def candidate(action, actor="mira"):
    return {
        "entities": [
            {"id": "mira", "entity_type": "Entity", "mention": {"text": "Mira"}},
            {"id": "nora", "entity_type": "Entity", "mention": {"text": "Nora"}},
            {"id": "run", "entity_type": "Event", "mention": {"text": "run"}},
        ],
        "assertions": [
            {
                "predicate": "Agent",
                "arguments": [
                    {"entity_id": action, "role": "action"},
                    {"entity_id": actor, "role": "actor"},
                ],
                "confidence": 0.9,
                "evidence": [{"text": "Mira saw Nora run."}],
            }
        ],
        "rules": [],
    }


DOC = SourceDocument(
    document_id="test", corpus_id="fixture", source_text="Mira saw Nora run."
)


@pytest.fixture(scope="module")
def catalog():
    return load_manifest_catalog(DEFAULT_BUNDLE_MANIFEST)[0]


def setup_shadow(catalog, *responses):
    client = Client(responses)
    return (
        E5Shadow(
            backend=OllamaBackend(client=client),
            config=SemanticParserConfig(
                model_name="qwen3:8b", enable_routing=False, max_corrections=3
            ),
            catalog=catalog,
        ),
        client,
    )


def wrong_role():
    data = candidate("run")
    data["assertions"][0]["arguments"][0]["role"] = "event"
    return data


def rejection(shadow):
    with pytest.raises(SemanticParseError) as exc:
        shadow.initial.parse_document(DOC)
    return exc.value.correction


def test_initial_unchanged(catalog):
    shadow, client = setup_shadow(catalog, (candidate("run"), "stop"))
    decision = shadow.parse_document(DOC)
    assert decision.terminal == "initial"
    assert len(client.requests) == 1
    other, _ = setup_shadow(catalog, (candidate("run"), "stop"))
    assert decision.result == other.initial.parse_document(DOC)


def test_e1_without_correction(catalog):
    shadow, client = setup_shadow(catalog, (wrong_role(), "stop"))
    decision = shadow.parse_document(DOC)
    assert decision.terminal == "E1" and decision.repairs
    assert len(client.requests) == 1


def test_abstain_and_correct_once(catalog):
    shadow, client = setup_shadow(
        catalog, (candidate("missing"), "stop"), (candidate("run"), "stop")
    )
    decision = shadow.parse_document(DOC)
    assert decision.terminal == "E2" and not decision.repairs
    assert len(client.requests) == 2
    assert client.requests[1]["format"] != client.requests[0]["format"]


def test_partial_repair_does_not_leak_into_prompt(catalog):
    original = wrong_role()
    original["assertions"].append(candidate("run")["assertions"][0])
    original["assertions"][1]["arguments"][0]["role"] = "wrong"
    original["assertions"][1]["arguments"][0]["entity_id"] = "mira"
    shadow, client = setup_shadow(
        catalog, (original, "stop"), (candidate("run"), "stop")
    )
    state = rejection(shadow)
    before = deepcopy(state)
    decision = shadow.replay(state)
    assert state == before
    assert (
        decision.repairs
        and decision.repair_errors
        and decision.repair_errors != state.errors
    )
    assert decision.terminal == "E2"
    prompt = client.requests[1]["prompt"]
    assert prompt.endswith(
        "Validation errors:\n"
        + "\n".join(state.errors)
        + "\n\nPrevious JSON:\n"
        + json.dumps(original)
    )
    assert any(r.kind == "content_dropped" for r in decision.result.provenance.repairs)


@pytest.mark.parametrize("kind", ["rule_duplicate", "pronoun_in_rule"])
def test_blocked_cleanup(catalog, monkeypatch, kind):
    shadow, client = setup_shadow(
        catalog, (wrong_role(), "stop"), (candidate("run"), "stop")
    )
    check = shadow.initial._check_candidate

    def guarded(*args, **kwargs):
        result = check(*args, **kwargs)
        if not isinstance(result, list):
            result.provenance.repairs.append(
                SemanticRepair(kind=kind, detail="fixture")
            )
        return result

    monkeypatch.setattr(shadow.initial, "_check_candidate", guarded)
    decision = shadow.parse_document(DOC)
    assert decision.blocked_cleanup == [kind]
    assert decision.terminal == "E2" and len(client.requests) == 2
    assert (
        json.loads(client.requests[1]["prompt"].split("Previous JSON:\n")[1])
        == wrong_role()
    )


@pytest.mark.parametrize(
    "response,reason,terminal",
    [
        (candidate("still_missing"), "stop", "validation"),
        ("not an object", "stop", "malformed_correction"),
        (candidate("run"), "length", "truncation"),
    ],
)
def test_unresolved_stops(catalog, response, reason, terminal):
    initial = candidate("missing")
    shadow, client = setup_shadow(catalog, (initial, "stop"), (response, reason))
    decision = shadow.parse_document(DOC)
    assert decision.terminal == terminal and decision.result is None
    assert decision.diagnostic and len(client.requests) == 2
    assert decision.original.failed_json == initial
    if terminal == "validation":
        assert decision.unresolved.failed_json == response
        assert decision.unresolved.errors != decision.original.errors
    else:
        assert decision.unresolved.failed_json == initial
        assert decision.unresolved.errors == decision.original.errors


def test_transport_error_propagates(catalog):
    def responses():
        yield candidate("missing"), "stop"
        raise TimeoutError()

    shadow, client = setup_shadow(catalog)
    client.responses = responses()
    with pytest.raises(ModelGenerationError) as exc:
        shadow.parse_document(DOC)
    assert isinstance(exc.value.__cause__, TimeoutError)
    assert len(client.requests) == 2


def test_nonretryable_initial(catalog):
    shadow, client = setup_shadow(catalog, ([], "stop"))
    with pytest.raises(SemanticParseError) as exc:
        shadow.parse_document(DOC)
    assert exc.value.kind == "initial_response"
    assert len(client.requests) == 1


def test_stale_errors(catalog):
    shadow, client = setup_shadow(catalog, (candidate("missing"), "stop"))
    state = rejection(shadow)
    state.errors = ["stale"]
    with pytest.raises(ValueError, match="validation errors"):
        shadow.replay(state)
    assert len(client.requests) == 1


def test_task_b_default_still_requests_unconstrained_replacement(catalog):
    client = Client([(wrong_role(), "stop"), (candidate("run"), "stop")])
    parser = ReferenceSemanticParser(
        backend=OllamaBackend(client=client),
        catalog=catalog,
        config=SemanticParserConfig(model_name="qwen3:8b", enable_routing=False),
    )
    parser.parse_document(DOC)
    assert len(client.requests) == 2
    assert client.requests[0]["format"] == client.requests[1]["format"]
