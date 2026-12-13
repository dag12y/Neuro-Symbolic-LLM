"""Explicit E5 shadow evaluation. No export or publication side effects."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, Field

from parser.ontology.catalog import OntologyCatalog
from parser.semantic.backends import ModelBackend, OutputTruncatedError
from parser.semantic.deterministic_repair import Repair, repair_candidate
from parser.semantic.ontology_generation_schema import OntologyConstrainedParser
from parser.semantic.schema import SemanticParseResult, SourceDocument
from parser.semantic.semantic_parser import (
    CorrectionState,
    ModelGenerationError,
    ReferenceSemanticParser,
    SemanticParseError,
    SemanticParserConfig,
)


class ShadowDecision(BaseModel):
    terminal: str
    result: SemanticParseResult | None = None
    original: CorrectionState | None = None
    repairs: list[Repair] = Field(default_factory=list)
    repair_errors: list[str] = Field(default_factory=list)
    blocked_cleanup: list[str] = Field(default_factory=list)
    unresolved: CorrectionState | None = None
    diagnostic: str | None = None


class E5Shadow:
    """Run ordinary extraction without retries, then E1 and at most one E2."""

    def __init__(
        self,
        *,
        backend: ModelBackend,
        config: SemanticParserConfig,
        catalog: OntologyCatalog,
        model_revision: str | None = None,
    ):
        self.initial = ReferenceSemanticParser(
            backend=backend,
            config=replace(config, max_corrections=0),
            catalog=catalog,
            model_revision=model_revision,
            require_structured_output=True,
        )
        self.constrained = OntologyConstrainedParser(
            backend=backend,
            config=replace(config, max_corrections=1),
            catalog=catalog,
            model_revision=model_revision,
            require_structured_output=True,
        )
        self.catalog = catalog

    def parse_document(
        self,
        document: SourceDocument,
        *,
        aliases: Mapping[str, str] | None = None,
        annotations: dict[str, str] | None = None,
    ) -> ShadowDecision:
        try:
            result = self.initial.parse_document(
                document, aliases=aliases, annotations=annotations
            )
        except SemanticParseError as error:
            if error.kind != "validation" or error.correction is None:
                raise
            return self.replay(error.correction, aliases=aliases)
        return ShadowDecision(terminal="initial", result=result)

    def replay(
        self, state: CorrectionState, *, aliases: Mapping[str, str] | None = None
    ) -> ShadowDecision:
        """Accept only an initial rejection with matching runtime diagnostics."""
        if (
            state.attempts != 1
            or state.candidate_attempt != 1
            or state.ontology_versions != list(self.catalog.versions)
        ):
            raise ValueError(
                "E5 requires an initial rejection under the active ontology"
            )

        def check(payload: dict[str, Any]) -> SemanticParseResult | list[str]:
            return self.initial._check_candidate(
                state.document,
                payload,
                aliases=aliases,
                prompt_version=state.prompt_version,
            )

        if check(state.failed_json) != state.errors:
            raise ValueError("Original validation errors differ")
        edited, repairs = repair_candidate(
            state.document, state.failed_json, self.catalog
        )
        trace = ShadowDecision(terminal="E1", original=state, repairs=repairs)
        if repairs:
            first = check(edited)
            if isinstance(first, SemanticParseResult):
                trace.blocked_cleanup = [
                    r.kind
                    for r in first.provenance.repairs
                    if r.kind in {"rule_duplicate", "pronoun_in_rule"}
                ]
                if not trace.blocked_cleanup:
                    trace.result = first
                    return trace
            else:
                trace.repair_errors = first

        # Never pair a partial edit or its diagnostics with the original rejection.
        try:
            trace.result = self.constrained.retry_rejected(state, aliases=aliases)
            trace.terminal = "E2"
        except SemanticParseError as error:
            if error.correction is None:
                raise
            trace.terminal = error.kind
            trace.unresolved = error.correction
            trace.diagnostic = str(error)
        except ModelGenerationError as error:
            if not isinstance(error.__cause__, OutputTruncatedError):
                raise
            trace.terminal = "truncation"
            trace.unresolved = state
            trace.diagnostic = str(error)
        return trace
