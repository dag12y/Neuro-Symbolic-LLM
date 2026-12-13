"""Validate experimental schemas and the correction-only integration."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from parser.ontology.catalog import ArgumentSpec, load_ontology_catalog
from parser.semantic.ontology_generation_schema import OntologyConstrainedParser
from parser.semantic.schema import SemanticParseResult, SourceDocument
from parser.semantic.semantic_parser import (
    ReferenceSemanticParser,
    SemanticParserConfig,
)
from scripts.benchmark_parser_corrections import _json_hash

jsonschema = pytest.importorskip("jsonschema")
CATALOG = load_ontology_catalog()
SOURCE = "Mira left. They expected Mira to leave."
DOCUMENT = SourceDocument(document_id="test", corpus_id="fixture", source_text=SOURCE)


class Backend:
    provider_name = "test"

    def __init__(self):
        self.requests = []
        self.payload = {}

    def generate_json(self, *, prompt, model, schema):
        self.requests.append((prompt, schema))
        return json.dumps(self.payload)


def _parser(cls=OntologyConstrainedParser, catalog=CATALOG):
    return cls(
        backend=Backend(),
        config=SemanticParserConfig(model_name="model"),
        catalog=catalog,
        require_structured_output=True,
    )


def _quote(text):
    return {"text": text, "occurrence": 0}


def _arg(role, entity_id):
    return {"role": role, "entity_id": entity_id}


def _agent(*, hypothetical=False):
    return {
        "predicate": "Agent",
        "relation": None,
        "fallback": False,
        "arguments": [_arg("action", "new_event"), _arg("actor", "new_person")],
        "polarity": "positive",
        "modality": "none",
        "factuality": "hypothetical" if hypothetical else "asserted",
        "confidence": 0.9,
        "evidence": [_quote("Mira left.")],
    }


def _candidate():
    return {
        "entities": [
            {"id": "new_person", "entity_type": "Entity", "mention": _quote("Mira")},
            {"id": "new_event", "entity_type": "Event", "mention": _quote("left")},
        ],
        "assertions": [_agent()],
        "rules": [],
    }


def _with_rule(candidate):
    literal = _agent(hypothetical=True)
    literal["arguments"][1]["entity_id"] = "$actor"
    candidate["rules"] = [
        {
            "scope": "universal",
            "variables": [{"id": "$actor", "entity_type": "Entity"}],
            "antecedents": [literal],
            "consequents": [deepcopy(literal)],
            "evidence": [_quote("They expected Mira to leave.")],
        }
    ]


def _with_proposition(candidate):
    candidate["entities"].append(
        {
            "id": "expectation",
            "origin": "implicit",
            "entity_type": "Proposition",
            "evidence": [_quote("They expected Mira to leave.")],
            "content": "Mira leaves",
            "symbolic_content": {
                "predicate": "Agent",
                "arguments": _agent()["arguments"],
                "relation": "preserved_existing_field",
                "fallback": True,
            },
        }
    )


def _validate(parser, candidate):
    return parser._check_candidate(
        DOCUMENT, candidate, aliases=None, prompt_version="test"
    )


@pytest.fixture(scope="module")
def validator():
    parser = _parser()
    schema = parser._build_structural_correction_output_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def test_supported_replacements_include_new_ids_implicit_propositions_and_rule_variables(
    validator,
):
    candidate = _candidate()
    _with_rule(candidate)
    _with_proposition(candidate)
    validator.validate(candidate)
    assert isinstance(_validate(_parser(), candidate), SemanticParseResult)


@pytest.mark.parametrize(
    "location", ["assertion", "antecedent", "consequent", "symbolic"]
)
@pytest.mark.parametrize("violation", ["short", "long", "order", "role", "predicate"])
def test_predicate_arity_and_ordered_roles_at_each_site(validator, location, violation):
    candidate = _candidate()
    _with_rule(candidate)
    _with_proposition(candidate)
    block = {
        "assertion": candidate["assertions"][0],
        "antecedent": candidate["rules"][0]["antecedents"][0],
        "consequent": candidate["rules"][0]["consequents"][0],
        "symbolic": candidate["entities"][-1]["symbolic_content"],
    }[location]
    arguments = block["arguments"]
    if violation == "short":
        arguments.pop()
    elif violation == "long":
        arguments.append(_arg("actor", "new_person"))
    elif violation == "order":
        arguments.reverse()
    elif violation == "role":
        arguments[0]["role"] = "event"
    else:
        block["predicate"] = "InventedPredicate"
    assert not validator.is_valid(candidate)
    assert isinstance(_validate(_parser(), candidate), list)


@pytest.mark.parametrize(
    "entity_update",
    [
        {"entity_type": "InventedType"},
        {"origin": "explicit", "mention": None},
        {"origin": "explicit", "content": "Mira"},
        {"origin": "explicit", "evidence": [_quote("Mira")]},
        {"origin": "explicit", "symbolic_content": {"predicate": "Agent"}},
        {"origin": "implicit"},
    ],
)
def test_entity_branches(validator, entity_update):
    candidate = _candidate()
    candidate["entities"][0].update(entity_update)
    assert not validator.is_valid(candidate)
    assert isinstance(_validate(_parser(), candidate), list)


@pytest.mark.parametrize(
    "problem", ["type", "scope", "universal-empty", "literal-factuality"]
)
def test_rule_binding_shape(validator, problem):
    candidate = _candidate()
    _with_rule(candidate)
    rule = candidate["rules"][0]
    if problem == "type":
        rule["variables"][0]["entity_type"] = "InventedType"
    elif problem == "scope":
        rule["scope"] = "specific"
    elif problem == "universal-empty":
        rule["variables"] = []
    else:
        rule["antecedents"][0]["factuality"] = "asserted"
    assert not validator.is_valid(candidate)
    assert isinstance(_validate(_parser(), candidate), list)


@pytest.mark.parametrize(
    "problem", ["missing", "wrong_type", "duplicate", "out_of_scope"]
)
def test_reference_and_slot_type_cross_checks_remain_runtime_only(validator, problem):
    candidate = _candidate()
    if problem == "missing":
        candidate["assertions"][0]["arguments"][0]["entity_id"] = "new_undeclared"
    elif problem == "wrong_type":
        candidate["entities"][0]["entity_type"] = "Event"
    elif problem == "duplicate":
        candidate["entities"].append(deepcopy(candidate["entities"][0]))
    else:
        candidate["assertions"][0]["arguments"][0]["entity_id"] = "$undeclared"
    validator.validate(candidate)
    assert isinstance(_validate(_parser(), candidate), list)


def test_evaluation_fallback_keeps_free_form_roles_and_variable_arity(validator):
    candidate = _candidate()
    assertion = candidate["assertions"][0]
    assertion.update(
        predicate="Evaluation",
        relation="leave",
        fallback=True,
        arguments=[_arg("participant", "new_person")],
    )
    for args in (assertion["arguments"], []):
        assertion["arguments"] = args
        validator.validate(candidate)
        assert isinstance(_validate(_parser(), candidate), SemanticParseResult)
    assertion["fallback"] = False
    assert not validator.is_valid(candidate)


def test_schema_uses_the_active_catalog_and_preserves_initial_prompt_contract():
    agent = CATALOG.relations["Agent"]
    new_spec = replace(agent, arguments=(ArgumentSpec("new_role", ("Event",)),))
    parser = _parser(catalog=replace(CATALOG, relations={"Agent": new_spec}))
    candidate = _candidate()
    candidate["assertions"][0]["arguments"] = [_arg("new_role", "new_event")]
    validator = jsonschema.Draft202012Validator(
        parser._build_structural_correction_output_schema()
    )
    validator.validate(candidate)
    assert isinstance(_validate(parser, candidate), SemanticParseResult)
    candidate["assertions"][0]["predicate"] = "Has"
    assert not validator.is_valid(candidate)


def test_initial_and_semantic_generation_keep_the_current_schema_and_prompt():
    control, experiment = _parser(ReferenceSemanticParser), _parser()
    assert (
        experiment._build_extraction_output_schema()
        == control._build_extraction_output_schema()
    )
    assert _json_hash(experiment._build_extraction_output_schema()) == (
        "ce829a0c78fe3c01a9e57a31cf81185156b2923d816d6a02a59a0e445082b828"
    )
    for parser in (control, experiment):
        parser._backend.payload = _candidate()
        parser.generate_extraction_payload(DOCUMENT, catalog=CATALOG)
        parser.repair_extraction_payload(
            DOCUMENT,
            {"entities": [{"id": "earlier_id"}]},
            ["same error"],
            catalog=CATALOG,
            run_discourse=False,
        )
        parser.repair_extraction_payload(
            DOCUMENT,
            _candidate(),
            ["same finding"],
            catalog=CATALOG,
            run_discourse=False,
            semantic=True,
        )
    assert experiment._backend.requests[0] == control._backend.requests[0]
    assert experiment._backend.requests[2] == control._backend.requests[2]
    prompt, schema = experiment._backend.requests[1]
    assert prompt == control._backend.requests[1][0]
    assert schema != control._backend.requests[1][1]
    jsonschema.Draft202012Validator(schema).validate(_candidate())
