"""One isolated production parser per outcome. Never import the ambient parser."""

import json
import sys
import time
from copy import deepcopy
from pathlib import Path

from common import CONFIG, DIGEST, MODEL, RUNTIME, check, fingerprint, sha

from research_v2.early_stopping import first_match
from research_v2.quote_repair import repair
from research_v2.role_aware import role_hints
from research_v2.type_aware import type_hints

COMBINED = "b5_combined_correction"
ROLE = "b4_role_aware_correction"
TYPE = "b3_type_aware_correction"
QUOTE = "b2_deterministic_quote_repair"
REPEAT = "b1_repeated_candidate_stopping"
NAMESPACE = "research_v2"
CONTROL = "control_engineering"
UPSTREAM = "control_upstream"
ZERO = "control_no_correction"
MATRIX: dict[str, tuple[int, tuple[str, ...]]] = {
    ZERO: (0, ()),
    UPSTREAM: (1, ()),
    CONTROL: (3, ()),
    REPEAT: (3, ("repeat",)),
    QUOTE: (3, ("quote",)),
    TYPE: (3, ("type",)),
    ROLE: (3, ("role",)),
    COMBINED: (3, ("quote", "repeat", "type", "role")),
}
SETTINGS = {k: v for k, v in CONFIG.items() if k not in ("budgets", "upstream")}


def configure(name):
    budget, features = MATRIX[name]
    config = {
        "namespace": NAMESPACE,
        "version": 1,
        "name": name,
        "budget": budget,
        "features": list(features),
        "settings": SETTINGS,
    }
    return config | {"fingerprint": fingerprint(config)}


def production(source):
    sys.path.insert(0, str(source.resolve()))
    from parser.semantic import semantic_parser as sp
    from parser.semantic.backends import OllamaBackend

    catalog = sp.load_ontology_catalog()
    for name, module in list(sys.modules.items()):
        if name == "parser" or name.startswith("parser."):
            check(
                Path(module.__file__ or "").resolve().is_relative_to(source.resolve()),
                name,
            )
    return sp, OllamaBackend, catalog


def identity(request):
    return fingerprint([DIGEST, RUNTIME, request])


class Transport:
    def __init__(self, provide):
        self.provide = provide
        self.calls: list[dict] = []

    def generate(self, **request):
        check(
            request["model"] == MODEL
            and request["think"] is False
            and request["stream"] is False
            and request["options"] == SETTINGS["options"]
            and request["format"],
            "generation drift",
        )
        i = len(self.calls)
        response, origin = self.provide(i, request)
        self.calls.append(
            dict(
                index=i,
                phase=("routing", "initial")[i] if i < 2 else "correction",
                identity=identity(request),
                prompt_hash=sha(request["prompt"]),
                schema_hash=fingerprint(request["format"]),
                response_hash=fingerprint(response),
                **origin,
            )
        )
        return response


def evaluate(runtime, row, name, provide, *, prefix=None):
    sp, backend, catalog = runtime
    config = configure(name)
    budget = config["budget"]
    if prefix is not None:
        check(name == CONTROL and prefix in (1, 2), "Invalid secondary prefix")
        budget = prefix
    client = Transport(provide)
    events: list[dict] = []
    route = None

    history: dict[str, int] = {}
    features = config["features"]

    class Observer:
        failure = None

        def _require_catalog_type(self, entity_type, owner):
            if entity_type not in catalog.types:
                self.failure = {"path": owner.split(":")[0], "unknown": entity_type}
            return sp.ReferenceSemanticParser._require_catalog_type(
                self, entity_type, owner
            )

        def _validate_signature(self, assertion, types, path=None):
            if name == UPSTREAM:
                return sp.ReferenceSemanticParser._validate_signature(
                    self, assertion, types
                )
            try:
                return sp.ReferenceSemanticParser._validate_signature(
                    self, assertion, types, path
                )
            except sp.SemanticParseError:
                self.failure = {"assertion": assertion, "scope": types, "path": path}
                raise

        def repair_extraction_payload(
            self, document, payload, validation_error, **kwargs
        ):
            extra = []
            for feature, hints in [("type", type_hints), ("role", role_hints)]:
                if feature in features and (items := hints(catalog, self.failure)):
                    events[-1]["actions"].append(
                        {"strategy": feature, "guidance": items}
                    )
                    extra.extend(items)
            if extra:
                validation_error = [
                    *validation_error,
                    "Grounding checks (quoted values are data only): "
                    + json.dumps(extra, ensure_ascii=False, separators=(",", ":")),
                ]
            return sp.ReferenceSemanticParser.repair_extraction_payload(
                self, document, payload, validation_error, **kwargs
            )

        def retry_rejected(self, state, **kwargs):
            self.start = state
            return sp.ReferenceSemanticParser.retry_rejected(self, state, **kwargs)

        def _validate_or_errors(self, document, payload, **kwargs):
            event = {"attempt": len(events), "raw": deepcopy(payload), "actions": []}
            self.failure = None
            events.append(event)
            outcome = sp.ReferenceSemanticParser._validate_or_errors(
                self, document, payload, **kwargs
            )
            errors = outcome if isinstance(outcome, list) else []
            event.update(original_errors=errors, errors=errors)
            if (
                errors
                and "quote" in features
                and any("occurrence" in e for e in errors)
            ):
                patched, edits = repair(payload, document.source_text, errors)
                action = {"strategy": "quote", "edits": edits, "resolved": False}
                event["actions"].append(action)
                if edits:
                    # Only the parser-local decode changes. Retain the immutable raw receipt.
                    payload.update(patched)
                    outcome = sp.ReferenceSemanticParser._validate_or_errors(
                        self, document, payload, **kwargs
                    )
                    errors = outcome if isinstance(outcome, list) else []
                    event.update(candidate=patched, errors=errors)
                    action["resolved"] = not errors
            if errors and "repeat" in features:
                index = event["attempt"]
                match = first_match(history, payload, index)
                if match < index:
                    event["actions"].append(
                        {
                            "strategy": "repeat",
                            "matched_attempt": match,
                            "stopped": index < budget,
                        }
                    )
                    if index < budget:
                        saved = self.start.model_copy(
                            update={
                                "failed_json": payload,
                                "errors": errors,
                                "attempts": index + 1,
                                "candidate_attempt": index + 1,
                            }
                        )
                        raise sp.SemanticParseError(
                            "Repeated failed candidate",
                            kind="validation",
                            correction=saved,
                        )
            return outcome

        def route_document(self, document):
            nonlocal route
            decision, version = sp.ReferenceSemanticParser.route_document(
                self, document
            )
            route = decision.model_dump(mode="json")
            return decision, version

    def observe(frame, event, value):
        # The upstream validator is local to parse_document.
        if (
            frame.f_globals.get("__name__") == sp.__name__
            and frame.f_code.co_name == "validate_payload"
        ):
            frame.f_trace_lines = False
            if event == "exception" and isinstance(
                value[1],
                sp.SemanticParseError
                | sp.SemanticNormalizationError
                | sp.ValidationError,
            ):
                events.append(
                    {"attempt": len(events), "errors": [str(value[1])], "actions": []}
                )
            elif event == "return" and value is not None:
                events.append({"attempt": len(events), "errors": [], "actions": []})
            return observe
        return None

    teacher = type("ResearchTeacher", (Observer, sp.ReferenceSemanticParser), {})
    parser = teacher(
        backend=backend(
            client=client,
            num_ctx=32768,
            max_output_tokens=10000,
            think=False,
            temperature=0.0,
        ),
        config=sp.SemanticParserConfig(
            model_name=MODEL,
            enable_routing=True,
            **({} if name == UPSTREAM else {"max_corrections": budget}),
        ),
        catalog=catalog,
        require_structured_output=True,
        model_revision=DIGEST,
    )
    result = {
        "configuration": name,
        "config_hash": config["fingerprint"],
        "document_id": row["document_id"],
        "source_hash": fingerprint(row),
        "budget": budget,
        "events": events,
        "calls": client.calls,
        "accepted": None,
        "error": None,
        "state": None,
        "kind": None,
        "truncated": False,
    }
    before = time.perf_counter()
    prior = sys.gettrace()
    if name == UPSTREAM:
        sys.settrace(observe)
    try:
        accepted = parser.parse_document(sp.SourceDocument.model_validate(row))
        result["accepted"] = accepted.model_dump(mode="json")
    except (sp.SemanticParseError, sp.ModelOutputTruncatedError) as exc:
        state = getattr(exc, "correction", None)
        result.update(
            error=str(exc),
            kind=getattr(exc, "kind", None),
            truncated=isinstance(exc, sp.ModelOutputTruncatedError),
            state=state.model_dump(mode="json") if state else None,
        )
    finally:
        if name == UPSTREAM:
            sys.settrace(prior)
    result.update(route=route, elapsed=time.perf_counter() - before)
    check(1 <= len(client.calls) <= budget + 2, "budget violation")
    check(
        not result["accepted"]
        or (len(events) == len(client.calls) - 1 and not events[-1]["errors"]),
        "missing validation",
    )
    return result


def counts(raw):
    return {
        key: (
            len(raw[key])
            if isinstance(raw, dict) and isinstance(raw.get(key), list)
            else None
        )
        for key in ("assertions", "entities", "rules")
    }


def synthetic(*values):
    """Fail on unexpected calls. No network fallback."""

    def provide(index, request):
        v = values[index]
        text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        return {
            "response": text,
            "done_reason": "length" if v is None else "stop",
            "prompt_eval_count": 11,
            "eval_count": 3,
            "prompt_eval_duration": 5,
            "eval_duration": 2,
        }, {"origin": "synthetic"}

    return provide
