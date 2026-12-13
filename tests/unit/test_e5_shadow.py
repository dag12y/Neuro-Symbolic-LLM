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


def test_pending_request_cannot_be_resent(catalog, tmp_path):
    from scripts.e5_evaluation_support import CheckpointClient, InterruptedRequestError

    shadow, client = setup_shadow(catalog, (candidate("missing"), "stop"))
    state = rejection(shadow)
    checkpoint = CheckpointClient(client, tmp_path / "E2.json")
    replay = E5Shadow(
        backend=OllamaBackend(client=checkpoint),
        catalog=catalog,
        config=SemanticParserConfig(model_name="qwen3:8b"),
    )
    # The exhausted stub raises after dispatch, leaving an uncertain request.
    with pytest.raises(ModelGenerationError) as first:
        replay.replay(state)
    assert isinstance(first.value.__cause__, StopIteration)
    assert checkpoint.started.exists()
    with pytest.raises(ModelGenerationError) as second:
        replay.replay(state)
    assert isinstance(second.value.__cause__, InterruptedRequestError)
    assert len(client.requests) == 2


def test_historical_gate(catalog):
    """Optional local integration check against the original E2 response set."""
    import os
    from pathlib import Path
    from unittest.mock import Mock
    from zipfile import ZipFile

    from scripts.benchmark_parser_corrections import _file_digest
    from scripts.e5_evaluation_support import (
        E2_ARCHIVE_SHA256,
        RecordingBackend,
        load_cases,
    )

    if not os.getenv("E5_BASELINE") or not os.getenv("E5_E2"):
        pytest.skip("Set E5_BASELINE and E5_E2 to the frozen archives")
    contract, cases = load_cases(Path(os.environ["E5_BASELINE"]))
    archive = Path(os.environ["E5_E2"])
    assert _file_digest(archive) == E2_ARCHIVE_SHA256
    calls = 0
    stages = []
    with ZipFile(archive) as saved:
        for case in cases:
            row = json.loads(
                saved.read(f"shard-{case.shard}/{case.key}-constrained.json")
            )
            reason = "length" if row["kind"] == "truncation" else "stop"
            client = Mock()
            client.generate.return_value = {
                "response": row["raw_response"],
                "done_reason": reason,
            }
            backend = RecordingBackend(OllamaBackend(client=client))
            shadow = E5Shadow(
                backend=backend,
                catalog=catalog,
                config=SemanticParserConfig(model_name=contract["model"]),
                model_revision=contract["model_revision"],
            )
            decision = shadow.replay(case.state)
            stages.append(decision.terminal)
            assert row["document_id"] == case.state.document.document_id
            if decision.terminal == "E1":
                assert backend.calls == 0
            else:
                assert backend.calls == 1
                assert backend.prompt_sha256 == row["prompt_sha256"]
            calls += backend.calls
            if row["kind"] == "accepted":
                assert (
                    decision.result.model_dump(mode="json")["extraction"]
                    == row["validated_result"]["extraction"]
                )
            else:
                assert decision.terminal == row["kind"]
                if row["kind"] == "validation":
                    assert decision.unresolved.errors == row["errors"]
    assert calls == 60
    assert stages.count("E1") == 5
    assert stages.count("E2") == 11


def test_archive_identity_required(tmp_path):
    from scripts.e5_evaluation_support import load_cases

    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="intact"):
        load_cases(bad)


def test_mock_endpoint_replay_and_identity_guards(catalog, tmp_path, monkeypatch):
    import sys
    from zipfile import ZipFile

    from scripts import e5_evaluation_support as support
    from scripts import evaluate_e5_shadow as runner

    shadow, _ = setup_shadow(catalog, (candidate("missing"), "stop"))
    case = support.Case(0, 1, rejection(shadow))
    contract = {
        "model": "qwen3:8b",
        "model_revision": "fixture",
        "semantic_check": "off",
        "ontology_versions": list(catalog.versions),
        "ontology_bundle_sha256": runner._file_digest(DEFAULT_BUNDLE_MANIFEST),
        "config_sha256": runner._file_digest(runner.default_model_config_path()),
        "generation_settings": {
            "max_output_tokens": 10000,
            "num_ctx": 24576,
            "think": False,
            "temperature": 0.0,
            "seed": None,
        },
    }
    archive = tmp_path / "baseline.zip"
    with ZipFile(archive, "w") as z:
        for i in range(2):
            z.writestr(f"gpu-{i}/baseline/run/budget-0.accepted.jsonl", b"")
    monkeypatch.setattr(runner, "load_cases", lambda path: (contract, [case]))
    endpoints = {
        "/api/version": {"version": support.OLLAMA_VERSION},
        "/api/tags": {"models": [{"name": "qwen3:8b", "digest": "fixture"}]},
    }
    monkeypatch.setattr(support, "_endpoint", lambda host, path: endpoints[path])
    client = Client([(candidate("run"), "stop")])
    monkeypatch.setitem(
        sys.modules, "ollama", SimpleNamespace(Client=lambda **kw: client)
    )
    output = tmp_path / "shadow"

    def run():
        return runner.evaluate(archive, output, None, "mock")

    first = run()
    assert first["decisions"] == {"E2": 1}
    assert first["recorded_calls"] == 1
    assert run() == first
    folder = output / case.key
    receipt = json.loads((folder / "E2.json").read_text())
    assert (receipt["input_tokens"], receipt["output_tokens"]) == (11, 7)
    assert receipt["latency_seconds"] >= 0
    path = folder / "decision.json"
    decision = json.loads(path.read_text())
    runner._save_json(path, decision | {"prompt_sha256": "wrong"})
    with pytest.raises(ValueError, match="prompt identity"):
        run()
    runner._save_json(path, decision)
    runner._save_json(folder / "E2.json", receipt | {"request_sha256": "wrong"})
    with pytest.raises(ModelGenerationError) as exc:
        run()
    assert "Request identity differs" in str(exc.value.__cause__)
    endpoints["/api/tags"]["models"][0]["digest"] = "different"
    with pytest.raises(ValueError, match="digest"):
        run()
    assert len(client.requests) == 1
