"""Regression tests for the offline deterministic repair experiment."""

from copy import deepcopy
from typing import Any

import pytest

from parser.ontology.catalog import DEFAULT_BUNDLE_MANIFEST, load_manifest_catalog
from parser.semantic.deterministic_repair import repair_candidate
from parser.semantic.schema import SemanticParseResult, SourceDocument
from parser.semantic.semantic_parser import (
    ReferenceSemanticParser,
    SemanticParserConfig,
)


class OfflineBackend:
    """Carry the archived provider name and fail if generation is attempted."""

    def __init__(self, provider_name: str):
        self.provider_name = provider_name
        self.calls = 0

    def generate(self, *, prompt: str, model: str) -> str:
        self.calls += 1
        raise AssertionError("Deterministic replay cannot call a model")

    def generate_json(self, *, prompt: str, model: str, schema: dict[str, Any]) -> str:
        return self.generate(prompt=prompt, model=model)


CATALOG, _ = load_manifest_catalog(DEFAULT_BUNDLE_MANIFEST)
SOURCE = "Mira gave a gift to Sam. Mira left."


def _entity(entity_id, mention_text, entity_type="Entity", **extra):
    return {
        "id": entity_id,
        "entity_type": entity_type,
        "mention": {"text": mention_text},
        **extra,
    }


def _arg(role, entity_id):
    return {"role": role, "entity_id": entity_id}


def _assertion(predicate, arguments, evidence=SOURCE, **extra):
    return {
        "predicate": predicate,
        "arguments": arguments,
        "confidence": 0.9,
        "evidence": [{"text": evidence}],
        **extra,
    }


def _candidate():
    return {
        "entities": [
            _entity("person_a", "Mira"),
            _entity("gift", "gift"),
            _entity("sam", "Sam"),
            _entity("giving", "gave", "Event"),
        ],
        "assertions": [
            _assertion("Agent", [_arg("action", "giving"), _arg("actor", "person_a")])
        ],
        "rules": [],
    }


def _document(text=SOURCE, document_id="fixture"):
    return SourceDocument(document_id=document_id, corpus_id="test", source_text=text)


def _parser():
    backend = OfflineBackend("ollama")
    parser = ReferenceSemanticParser(
        backend=backend,
        config=SemanticParserConfig(model_name="fixture", max_corrections=0),
        catalog=CATALOG,
    )
    return parser, backend


def _checked(parser, candidate, document=None):
    return parser._check_candidate(
        document or _document(), candidate, prompt_version="test", aliases=None
    )


def _repair(candidate, document=None):
    document = document or _document()
    original = deepcopy(candidate)
    repaired, changes = repair_candidate(document, candidate, CATALOG)
    assert candidate == original
    assert candidate is not repaired
    assert repair_candidate(document, repaired, CATALOG) == (repaired, [])
    return repaired, changes


def test_catalog_role_rename_preserves_every_other_field():
    candidate = _candidate()
    assertion = candidate["assertions"][0]
    assertion["arguments"][1]["role"] = "participant"
    assertion["alternatives"] = ["alternate reading"]
    parser, backend = _parser()
    assert isinstance(_checked(parser, candidate), list)

    repaired, changes = _repair(candidate)
    assert len(changes) == 1
    change = changes[0]
    assert change.rule == "rename_argument_role"
    assert change.path == ("assertions", 0, "arguments", 1, "role")
    assert (change.before, change.after) == ("participant", "actor")
    assert change.reason
    expected = deepcopy(candidate)
    expected["assertions"][0]["arguments"][1]["role"] = "actor"
    assert repaired == expected
    assert isinstance(_checked(parser, repaired), SemanticParseResult)
    assert backend.calls == 0


def test_reorder_keeps_each_declared_role_attached_to_its_argument():
    candidate = _candidate()
    arguments = [_arg("possessed", "gift"), _arg("owner", "person_a")]
    candidate["assertions"][0] = _assertion("Has", arguments)

    repaired, changes = _repair(candidate)
    assert repaired["assertions"][0]["arguments"] == list(reversed(arguments))
    assert [(c.rule, c.before, c.after) for c in changes] == [
        ("order_arguments", arguments, list(reversed(arguments)))
    ]
    assert isinstance(_checked(_parser()[0], repaired), SemanticParseResult)


@pytest.mark.parametrize(
    "roles_and_ids",
    [
        [
            ("actor", "person_a"),
            ("action", "sam"),
        ],  # Reorder would expose a type mismatch.
        [
            ("action", "giving"),
            ("participant", "giving"),
        ],  # Rename into an incompatible slot.
        [("actor", "person_a"), ("actor", "giving")],  # Repeated recognized role.
        [("subject", "giving"), ("participant", "person_a")],  # No anchored role.
        [("actor", "person_a")],  # Missing argument.
        [
            ("action", "giving"),
            ("actor", "person_a"),
            ("actor", "person_a"),
        ],  # Extra argument.
    ],
)
def test_role_rules_abstain_when_alignment_or_arity_is_unsafe(roles_and_ids):
    candidate = _candidate()
    candidate["assertions"][0]["arguments"] = [_arg(*pair) for pair in roles_and_ids]
    assert _repair(candidate) == (candidate, [])


def test_catalog_roles_use_variables_from_their_own_rule_only():
    candidate = _candidate()
    candidate["assertions"] = []
    literal = _assertion(
        "Agent",
        [_arg("actor", "$author"), _arg("action", "giving")],
        factuality="hypothetical",
    )
    rule = {
        "scope": "universal",
        "variables": [{"id": "$author", "entity_type": "Entity"}],
        "antecedents": [literal],
        "consequents": [
            _assertion("Event", [_arg("event_id", "giving")], factuality="hypothetical")
        ],
        "evidence": [{"text": SOURCE}],
    }
    candidate["rules"] = [rule]
    repaired, changes = _repair(candidate)
    assert [(c.rule, c.path) for c in changes] == [
        ("order_arguments", ("rules", 0, "antecedents", 0, "arguments"))
    ]
    assert isinstance(_checked(_parser()[0], repaired), SemanticParseResult)

    candidate["rules"].append({**deepcopy(rule), "scope": "specific", "variables": []})
    repaired, changes = _repair(candidate)
    assert len(changes) == 1
    assert repaired["rules"][1] == candidate["rules"][1]
    assert isinstance(_checked(_parser()[0], repaired), list)


def test_resolve_exact_mention_inside_existing_evidence():
    candidate = _candidate()
    argument = candidate["assertions"][0]["arguments"][1]
    argument["entity_id"] = "mira"
    candidate["assertions"][0]["evidence"] = [{"text": "Mira gave a gift to Sam."}]
    repaired, changes = _repair(candidate)

    assert len(changes) == 1
    change = changes[0]
    assert change.rule == "resolve_exact_mention"
    assert change.path == ("assertions", 0, "arguments", 1, "entity_id")
    assert (change.before, change.after) == ("mira", "person_a")
    assert isinstance(_checked(_parser()[0], repaired), SemanticParseResult)


@pytest.mark.parametrize(
    "tracking_id,reference,mention,entity_type,occurrence,evidence,second_mention",
    [
        ("person_a", "mira", "Mira", "Entity", 0, "Mira gave a gift to Sam.", True),
        ("person_a", "mira", "Mira", "Entity", 1, "Mira gave a gift to Sam.", False),
        ("person_a", "mira", "Mira", "Entity", 0, "Mira gave Sam a gift.", False),
        ("person_a", "mira", "Mira", "Event", 0, "Mira gave a gift to Sam.", False),
        ("person_a", "mira", "Mira", "Entity", 0, "gave a gift to Sam.", False),
        ("person_a", "mir", "Mira", "Entity", 0, SOURCE, False),
        ("person_a", "mira!", "Mira", "Entity", 0, SOURCE, False),
        ("person_a", "mira", "Mira", "Entity", 2, "Mirabelle left.", False),
        ("person_a", "you", "you", "Entity", 0, "you left.", False),
        ("mira", "mira", "Mira", "Entity", 0, SOURCE, False),
        ("person_a", "$mira", "$mira", "Entity", 0, "$mira left.", False),
    ],
    ids=[
        "duplicate-declarations",
        "wrong-occurrence",
        "ungrounded-evidence",
        "wrong-type",
        "outside-evidence",
        "near-match",
        "punctuation-normalized",
        "substring-of-a-name",
        "pronoun",
        "already-declared",
        "rule-variable",
    ],
)
def test_reference_rule_abstains_without_unique_grounded_identity(
    tracking_id, reference, mention, entity_type, occurrence, evidence, second_mention
):
    candidate = _candidate()
    candidate["entities"][0] = _entity(
        tracking_id,
        mention,
        entity_type,
        mention={"text": mention, "occurrence": occurrence},
    )
    if second_mention:
        candidate["entities"].append(
            _entity("person_b", "Mira", mention={"text": "Mira", "occurrence": 1})
        )
    candidate["assertions"][0] = _assertion(
        "Agent", [_arg("action", "giving"), _arg("actor", reference)], evidence
    )
    assert _repair(
        candidate, _document(SOURCE + " you left. $mira left. Mirabelle left.")
    ) == (
        candidate,
        [],
    )


def test_reference_rule_will_not_collapse_arguments_onto_the_same_entity():
    candidate = _candidate()
    candidate["assertions"] = [
        _assertion(
            "Evaluation",
            [_arg("actor", "person_a"), _arg("recipient", "mira")],
            relation="give",
            fallback=True,
        )
    ]
    assert _repair(candidate) == (candidate, [])


def test_explicit_entity_only_clears_redundant_fields_and_keeps_assertion_evidence():
    candidate = _candidate()
    candidate["entities"][0].update(
        content="Mira", evidence=[{"text": SOURCE}, {"text": "Mira"}]
    )
    parser, backend = _parser()
    assert isinstance(_checked(parser, candidate), list)
    repaired, changes = _repair(candidate)
    assert [(c.rule, c.path, c.before, c.after) for c in changes] == [
        ("clear_redundant_explicit_field", ("entities", 0, "content"), "Mira", None),
        (
            "clear_redundant_explicit_field",
            ("entities", 0, "evidence"),
            [{"text": SOURCE}, {"text": "Mira"}],
            [],
        ),
    ]
    assert repaired["assertions"] == candidate["assertions"]
    assert isinstance(_checked(parser, repaired), SemanticParseResult)
    assert backend.calls == 0


@pytest.mark.parametrize(
    "extra",
    [
        {"content": "Mira left."},
        {"evidence": [{"text": "Mira left."}]},
        {"evidence": [{"text": "Mira", "occurrence": 1}]},
        {"evidence": [{"text": "ungrounded quote"}]},
        {
            "symbolic_content": {
                "predicate": "Event",
                "arguments": [_arg("event_id", "giving")],
            }
        },
    ],
)
def test_explicit_entity_preserves_unique_content_evidence_and_symbolic_content(extra):
    candidate = _candidate()
    candidate["entities"][0].update(extra)
    assert _repair(candidate) == (candidate, [])


def test_explicit_field_rule_composes_with_reference_resolution_in_one_pass():
    candidate = _candidate()
    candidate["entities"][0]["evidence"] = [{"text": SOURCE}]
    candidate["assertions"][0]["arguments"][1]["entity_id"] = "mira"
    repaired, changes = _repair(candidate)
    assert [change.rule for change in changes] == [
        "resolve_exact_mention",
        "clear_redundant_explicit_field",
    ]
    assert isinstance(_checked(_parser()[0], repaired), SemanticParseResult)
