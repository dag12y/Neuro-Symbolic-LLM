"""Opt-in, source-preserving edits for saved teacher extraction candidates."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from parser.ontology.catalog import OntologyCatalog, RelationSpec
from parser.semantic.normalization import (
    SemanticNormalizationError,
    normalize_extraction_payload,
)
from parser.semantic.schema import (
    SemanticArgument,
    SemanticParseResult,
    SourceDocument,
    SourceQuote,
)

Path = tuple[str | int, ...]
Span = tuple[int, int]
Rule = Literal[
    "resolve_exact_mention",
    "rename_argument_role",
    "order_arguments",
    "clear_redundant_explicit_field",
]
RULES: tuple[Rule, ...] = (
    "resolve_exact_mention",
    "rename_argument_role",
    "order_arguments",
    "clear_redundant_explicit_field",
)
_NON_REFERENTIAL_LABELS = frozenset(
    "i me my mine you your yours he him his she her hers it its we us our ours "
    "they them their theirs self myself yourself himself herself itself "
    "ourselves themselves this that these those here there "
    "someone somebody something anyone anybody anything everyone everybody everything "
    "no_one nobody nothing".split()
)


@dataclass(frozen=True)
class Repair:
    rule: Rule
    path: Path
    reason: str
    before: Any
    after: Any


def _objects(value: Any) -> Iterator[tuple[int, dict[str, Any]]]:
    if isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, dict):
                yield index, item


def _value(payload: dict[str, Any], path: Path) -> Any:
    current: Any = payload
    for key in path:
        current = current[key]
    return current


def _span(source: str, value: Any) -> Span | None:
    try:
        return SourceQuote.model_validate(value, strict=True).locate(source)
    except ValueError:
        return None


def _evidence_spans(source: str, evidence: Any) -> set[Span]:
    if not isinstance(evidence, list):
        return set()
    return {span for quote in evidence if (span := _span(source, quote)) is not None}


def _mention_span(source: str, mention: dict[str, Any]) -> Span | None:
    span = _span(source, mention)
    if span is None:
        return None
    start, end = span
    adjacent = source[max(start - 1, 0) : start] + source[end : end + 1]
    if any(char.isalnum() or char == "_" for char in adjacent):
        return None
    return span


def _argument_blocks(
    payload: dict[str, Any], entity_types: dict[str, str]
) -> Iterator[tuple[Path, dict[str, Any], dict[str, str], Any]]:
    for index, assertion in _objects(payload.get("assertions")):
        yield ("assertions", index), assertion, entity_types, assertion.get("evidence")
    for index, entity in _objects(payload.get("entities")):
        symbolic = entity.get("symbolic_content")
        if entity.get("origin") == "implicit" and isinstance(symbolic, dict):
            yield (
                "entities",
                index,
                "symbolic_content",
            ), symbolic, entity_types, entity.get("evidence")
    for index, rule in _objects(payload.get("rules")):
        variables = list(_objects(rule.get("variables")))
        local = {
            variable["id"]: variable["entity_type"]
            for _, variable in variables
            if isinstance(variable.get("id"), str)
            and isinstance(variable.get("entity_type"), str)
        }
        if len(local) != len(variables) or local.keys() & entity_types.keys():
            continue
        for side in ("antecedents", "consequents"):
            for literal_index, literal in _objects(rule.get(side)):
                yield (
                    "rules",
                    index,
                    side,
                    literal_index,
                ), literal, entity_types | local, literal.get("evidence")


def _reference_targets(
    arguments: list[SemanticArgument],
    raw_arguments: list[dict[str, Any]],
    types: dict[str, str],
    relation: RelationSpec | None,
    mentions: dict[str, list[tuple[str, Span | None]]],
    evidence: set[Span],
) -> dict[int, str]:
    proposals: dict[int, str] = {}
    roles = Counter(argument.role for argument in arguments)
    for index, argument in enumerate(arguments):
        reference = argument.entity_id
        if (
            reference in types
            or reference in _NON_REFERENTIAL_LABELS
            or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", reference)
            or raw_arguments[index]["entity_id"].casefold() != reference
        ):
            continue
        choices = mentions.get(reference, [])
        if len(choices) != 1:
            continue
        entity_id, span = choices[0]
        if span is None or not any(
            start <= span[0] and span[1] <= end for start, end in evidence
        ):
            continue
        if relation is not None and (
            len(arguments) != relation.arity
            or roles[argument.role] != 1
            or not any(
                argument.role == slot.name and types[entity_id] in slot.allowed_types
                for slot in relation.arguments
            )
        ):
            continue
        proposals[index] = entity_id

    # A resolution must not collapse two distinct arguments onto the same entity.
    final_ids = Counter(
        proposals.get(index, argument.entity_id)
        for index, argument in enumerate(arguments)
    )
    return {
        index: target for index, target in proposals.items() if final_ids[target] == 1
    }


def _catalog_order(
    arguments: list[SemanticArgument], types: dict[str, str], relation: RelationSpec
) -> tuple[list[int], dict[int, str]] | None:
    slots = {slot.name: slot.allowed_types for slot in relation.arguments}
    roles = [argument.role for argument in arguments]
    if len(roles) != relation.arity or len(set(roles)) != len(roles):
        return None
    missing = slots.keys() - set(roles)
    if len(missing) > 1:
        return None
    replacements = {
        index: next(iter(missing))
        for index, role in enumerate(roles)
        if role not in slots
    }
    by_role = {replacements.get(index, role): index for index, role in enumerate(roles)}
    order = [by_role[role] for role in slots]
    if any(
        types.get(arguments[index].entity_id) not in allowed
        for index, allowed in zip(order, slots.values(), strict=True)
    ):
        return None
    return order, replacements


def repair_candidate(
    document: SourceDocument, candidate: dict[str, Any], catalog: OntologyCatalog
) -> tuple[dict[str, Any], list[Repair]]:
    """Edit a copy in one pass and return the exact raw JSON edits in order."""
    repaired = deepcopy(candidate)
    changes: list[Repair] = []
    try:
        normalized = normalize_extraction_payload(candidate)
    except SemanticNormalizationError:
        return repaired, changes

    def replace(path: Path, after: Any, rule: Rule, reason: str) -> None:
        parent = _value(repaired, path[:-1])
        key = path[-1]
        changes.append(
            Repair(rule, path, reason, deepcopy(parent[key]), deepcopy(after))
        )
        parent[key] = after

    source = document.source_text
    entities = list(_objects(normalized.get("entities")))
    entity_types = {
        entity["id"]: entity["entity_type"]
        for _, entity in entities
        if isinstance(entity.get("id"), str)
        and isinstance(entity.get("entity_type"), str)
    }
    if len(entity_types) != len(entities):
        return repaired, changes

    mentions: dict[str, list[tuple[str, Span | None]]] = defaultdict(list)
    for _, entity in entities:
        mention = entity.get("mention")
        if (
            entity.get("origin", "explicit") == "explicit"
            and isinstance(mention, dict)
            and isinstance(text := mention.get("text"), str)
        ):
            label = "_".join(text.casefold().split())
            mentions[label].append((entity["id"], _mention_span(source, mention)))

    participant_evidence: dict[str, set[Span]] = defaultdict(set)
    for path, block, types, evidence in _argument_blocks(normalized, entity_types):
        predicate = block.get("predicate")
        normalized_arguments = block.get("arguments")
        if not isinstance(predicate, str) or not isinstance(normalized_arguments, list):
            continue
        try:
            arguments = [
                SemanticArgument.model_validate(arg, strict=True)
                for arg in normalized_arguments
            ]
        except ValidationError:
            continue

        evidence_spans = _evidence_spans(source, evidence)
        relation = catalog.relations.get(predicate)
        if predicate == "Proposition" or (
            relation is None and predicate != "Evaluation"
        ):
            continue
        argument_path = (*path, "arguments")
        raw_arguments = _value(repaired, argument_path)
        for index, target in _reference_targets(
            arguments, raw_arguments, types, relation, mentions, evidence_spans
        ).items():
            replace(
                (*argument_path, index, "entity_id"),
                target,
                "resolve_exact_mention",
                "Exactly one declared source mention matches the reference label and is inside existing evidence.",
            )
            arguments[index].entity_id = target

        if path[0] != "entities":
            for argument in arguments:
                participant_evidence[argument.entity_id].update(evidence_spans)

        if (
            relation is None
            or (ordered := _catalog_order(arguments, types, relation)) is None
        ):
            continue
        order, replacements = ordered
        for index, role in replacements.items():
            replace(
                (*argument_path, index, "role"),
                role,
                "rename_argument_role",
                f"{predicate} has one unfilled role and all arguments match their slot types.",
            )
        if order != list(range(len(arguments))):
            replace(
                argument_path,
                [raw_arguments[index] for index in order],
                "order_arguments",
                f"{predicate} requires catalog order for its role-labelled, type-compatible arguments.",
            )

    for index, entity in entities:
        if entity.get("origin", "explicit") != "explicit":
            continue
        mention = entity.get("mention")
        if (
            not isinstance(mention, dict)
            or (mention_span := _span(source, mention)) is None
        ):
            continue
        if entity.get("content") == mention["text"]:
            replace(
                ("entities", index, "content"),
                None,
                "clear_redundant_explicit_field",
                "Prohibited content duplicates the grounded explicit mention verbatim.",
            )
        evidence = entity.get("evidence")
        retained = participant_evidence[entity["id"]] | {mention_span}
        if (
            isinstance(evidence, list)
            and evidence
            and all(_span(source, quote) in retained for quote in evidence)
        ):
            replace(
                ("entities", index, "evidence"),
                [],
                "clear_redundant_explicit_field",
                "Prohibited evidence duplicates the mention or grounded evidence on an existing linked assertion.",
            )

    return repaired, changes


@dataclass
class RepairOutcome:
    repairs: list[Repair]
    result: SemanticParseResult | None = None
    errors: list[str] | None = None
    blocked_cleanup: list[str] | None = None


def validate_repair(
    document: SourceDocument,
    candidate: dict[str, Any],
    catalog: OntologyCatalog,
    check: Callable[[dict[str, Any]], SemanticParseResult | list[str]],
) -> RepairOutcome:
    """Accept edits only after full validation without destructive cleanup."""
    edited, repairs = repair_candidate(document, candidate, catalog)
    if not repairs:
        return RepairOutcome(repairs)
    result = check(edited)
    if isinstance(result, list):
        return RepairOutcome(repairs, errors=result)
    blocked: list[str] = [
        r.kind
        for r in result.provenance.repairs
        if r.kind in {"rule_duplicate", "pronoun_in_rule"}
    ]
    if blocked:
        return RepairOutcome(repairs, blocked_cleanup=blocked)
    return RepairOutcome(repairs, result=result)
