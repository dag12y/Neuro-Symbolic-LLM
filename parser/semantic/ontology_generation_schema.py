"""Build the opt-in ontology schema for full extraction replacements."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from parser.ontology.catalog import OntologyCatalog
from parser.semantic.semantic_parser import ReferenceSemanticParser

Schema = dict[str, Any]


def _variant(base: Schema, properties: Schema, required: Iterable[str] = ()) -> Schema:
    """Keep the base object contract and refine individual properties."""
    return {
        **base,
        "properties": {**base["properties"], **properties},
        "required": sorted(set(base.get("required", ())) | set(required)),
    }


def constrain_replacement_schema(schema: Schema, catalog: OntologyCatalog) -> Schema:
    """Refine a fresh extraction schema for correction generation.

    References remain strings. The generated replacement can declare new IDs,
    and the runtime validator resolves IDs and checks their slot types afterward.
    """
    definitions = schema["$defs"]
    argument = definitions["SemanticArgument"]
    assertion = definitions["SemanticAssertion"]
    literal = {
        key: value
        for key, value in definitions["SemanticRule"]["properties"]["antecedents"][
            "items"
        ].items()
        if key != "allOf"
    }
    assertion = {key: value for key, value in assertion.items() if key != "allOf"}
    symbolic = definitions["PropositionSymbolicContent"]
    predicates: dict[str, Schema] = {}
    for index, (predicate, relation) in enumerate(sorted(catalog.relations.items())):
        if predicate in {"Evaluation", "Proposition"}:
            continue
        key = f"OntologyArguments{index}"
        definitions[key] = {
            "type": "array",
            "minItems": relation.arity,
            "maxItems": relation.arity,
            # The pinned converter selects "items" over "prefixItems" if both
            # are present. Exact length also closes the tuple under Draft 2020-12.
            "prefixItems": [
                _variant(argument, {"role": {"const": slot.name}})
                for slot in relation.arguments
            ],
        }
        predicates[predicate] = {"$ref": f"#/$defs/{key}"}

    evaluation = {
        "predicate": {"const": "Evaluation"},
        "relation": {"type": "string", "minLength": 1, "pattern": "^[a-z][a-z0-9_]*$"},
        "fallback": {"const": True},
    }

    def branches(base: Schema, *, for_symbolic: bool = False) -> Schema:
        variants = [_variant(base, evaluation, ("predicate", "relation", "fallback"))]
        # The current validator applies relation/fallback restrictions to
        # assertions. For symbolic catalog predicates it checks the signature,
        # but preserves the existing relation/fallback field contract.
        known_assertion = (
            {}
            if for_symbolic
            else {
                "relation": {"type": "null"},
                "fallback": {"const": False},
            }
        )
        for predicate, arguments in predicates.items():
            variants.append(
                _variant(
                    base,
                    {
                        **known_assertion,
                        "predicate": {"const": predicate},
                        "arguments": arguments,
                    },
                    ("predicate", "arguments"),
                )
            )
        return {"anyOf": variants}

    definitions["SemanticAssertion"] = branches(assertion)
    definitions["OntologyRuleLiteral"] = branches(literal)
    definitions["PropositionSymbolicContent"] = branches(symbolic, for_symbolic=True)

    rule = definitions["SemanticRule"]
    for field in ("antecedents", "consequents"):
        rule["properties"][field]["items"] = {"$ref": "#/$defs/OntologyRuleLiteral"}
    # Use complete object alternatives so the generator sees the scope and
    # variable constraints together with the literal fields.
    rule = {key: value for key, value in rule.items() if key != "allOf"}
    definitions["SemanticRule"] = {
        "anyOf": [
            _variant(
                rule,
                {
                    "scope": {"const": scope},
                    "variables": {**rule["properties"]["variables"], **limits},
                },
            )
            for scope, limits in (
                ("specific", {"maxItems": 0}),
                ("universal", {"minItems": 1}),
            )
        ]
    }

    type_enum = {"type": "string", "enum": sorted(catalog.types)}
    variable = definitions["SemanticRuleVariable"]
    definitions["SemanticRuleVariable"] = _variant(variable, {"entity_type": type_enum})
    entity = definitions["SemanticEntity"]
    absent = {"type": "null"}
    explicit = _variant(
        entity,
        {
            "origin": {"const": "explicit"},
            "entity_type": type_enum,
            "mention": {"$ref": "#/$defs/SourceQuote"},
            "content": absent,
            "evidence": {**entity["properties"]["evidence"], "maxItems": 0},
            "symbolic_content": absent,
        },
        ("mention",),
    )
    entities = [explicit]
    if "Proposition" in catalog.types:
        entities.append(
            _variant(
                entity,
                {
                    "origin": {"const": "implicit"},
                    "entity_type": {"const": "Proposition"},
                    "mention": absent,
                    "content": {"type": "string", "minLength": 1},
                    "evidence": {**entity["properties"]["evidence"], "minItems": 1},
                    "symbolic_content": {"$ref": "#/$defs/PropositionSymbolicContent"},
                },
                ("origin", "content", "evidence", "symbolic_content"),
            )
        )
    definitions["SemanticEntity"] = {"anyOf": entities}
    return schema


class OntologyConstrainedParser(ReferenceSemanticParser):
    """Select the experimental schema only for structural correction calls."""

    def _build_structural_correction_output_schema(self) -> Schema:
        if not callable(getattr(self._backend, "generate_json", None)):
            raise ValueError(
                "Ontology-constrained correction requires a structured backend"
            )
        return constrain_replacement_schema(
            self._build_extraction_output_schema(), self._catalog
        )
