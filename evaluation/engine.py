"""One pinned production parser per process. Only the Ollama transport is injected."""

import copy
import json
import sys
import time
from pathlib import Path

from common import (
    BUDGETS,
    CONFIG,
    DIGEST,
    HOSTS,
    MODEL,
    ROOT,
    RUNTIME,
    check,
    endpoint,
    fingerprint,
    read,
    sha,
    write,
)


class PrefixMismatchError(Exception):
    pass


class Transport:
    def __init__(self, directory, lane, replay, offline, mock):
        self.directory = directory
        self.lane = lane
        self.replay = replay
        self.offline = offline
        self.mock = mock
        self.calls = []
        self.mismatch = None

    def generate(self, **request):
        i = len(self.calls)
        phase = "route" if i == 0 else "initial" if i == 1 else "correction"
        check(
            request["model"] == MODEL
            and request["options"] == CONFIG["options"]
            and request["think"] is False
            and request["format"]
            and request["stream"] is False,
            "Unexpected production settings",
        )
        identity = fingerprint([DIGEST, RUNTIME, request])
        name = self.replay[i] if i < len(self.replay) else f"{self.lane}-{i}.json"
        path = self.directory / name
        if self.offline and i >= len(self.replay):
            self.mismatch = "extra prefix request"
            raise PrefixMismatchError()
        if path.exists():
            call = read(path)
            if call["identity"] != identity or call["request"] != request:
                if i >= 2 and self.offline:
                    self.mismatch = "different correction request"
                    raise PrefixMismatchError()
                write(
                    self.directory / "request_difference.json",
                    {
                        "saved": name,
                        "actual": request,
                        "actual_identity": identity,
                        "actual_schema_sha256": fingerprint(request["format"]),
                        "expected": call["identity"],
                    },
                )
                # Upstream includes a different descriptive sentence in SourceQuote.
                # Retain both original schemas and require identical constraints.
                check(self.lane == "B1" and i == 1, "Unexpected replay drift")
                saved, current = copy.deepcopy((call["request"], request))
                for version in (saved, current):
                    version["format"]["$defs"]["SourceQuote"].pop("description")
                check(saved == current, "Initial constraints or prompt differ")
            check(
                fingerprint(call["response"]) == call["response_sha256"],
                "Damaged journal",
            )
        else:
            check(
                not self.offline
                and i >= len(self.replay)
                and (self.lane == "B5" or i >= 2),
                "Missing shared response",
            )
            started = time.time()
            if self.mock is None:
                response = endpoint(HOSTS[int(sys.argv[2])], "generate", request)
                check(
                    response["model"] == MODEL
                    and response["done"]
                    and not response.get("thinking"),
                    "Unexpected generation",
                )
            else:
                response = self.mock[self.lane][i if self.lane == "B5" else i - 2]
            ended = time.time()
            try:
                decoded = json.loads(sp.clean_model_output(response["response"]))
            except json.JSONDecodeError:
                decoded = None
            call = {
                "phase": phase,
                "attempt": max(0, i - 1),
                "identity": identity,
                "request": request,
                "prompt_sha256": sha(request["prompt"]),
                "schema_sha256": fingerprint(request["format"]),
                "response": response,
                "response_sha256": fingerprint(response),
                "decoded": decoded,
                "started": started,
                "ended": ended,
                "elapsed": ended - started,
            }
            write(path, call)
        self.calls.append(name)
        return call["response"]


def parse(doc, directory, arm, replay, offline, mock):
    transport = Transport(directory, arm, replay, offline, mock)
    backend = OllamaBackend(
        client=transport,
        num_ctx=32768,
        max_output_tokens=10000,
        think=False,
        temperature=0.0,
    )
    config = {} if arm == "B1" else {"max_corrections": BUDGETS[arm]}
    parser = sp.ReferenceSemanticParser(
        backend=backend,
        config=sp.SemanticParserConfig(model_name=MODEL, enable_routing=True, **config),
        catalog=catalog,
        require_structured_output=True,
        model_revision=DIGEST,
    )
    events = []
    route = None

    # Observe existing validation boundaries, including upstream's nested validator.
    def observe(frame, event, value):
        nonlocal route
        name = frame.f_code.co_name
        if frame.f_globals.get("__name__") != sp.__name__ or name not in {
            "route_document",
            "validate_payload",
            "_validate_or_errors",
        }:
            return None
        frame.f_trace_lines = False
        if name == "route_document":
            if event == "return" and value:
                route = value[0].model_dump(mode="json")
        elif name == "validate_payload" and event == "exception":
            if isinstance(
                value[1],
                sp.SemanticParseError
                | sp.SemanticNormalizationError
                | sp.ValidationError,
            ):
                events.append([str(value[1])])
        elif event == "return" and value is not None:
            events.append(value if isinstance(value, list) else [])
        return observe

    out = {
        "arm": arm,
        "calls": transport.calls,
        "validation": events,
        "accepted": None,
        "error": None,
        "truncated": False,
    }
    start = time.monotonic()
    sys.settrace(observe)
    try:
        result = parser.parse_document(doc)
        out["accepted"] = result.model_dump(mode="json")
    except (sp.SemanticParseError, sp.ModelOutputTruncatedError) as exc:
        state = getattr(exc, "correction", None)
        out.update(
            error=str(exc),
            kind=getattr(exc, "kind", None),
            truncated=isinstance(exc, sp.ModelOutputTruncatedError),
            state=state.model_dump(mode="json") if state else None,
        )
    except sp.ModelGenerationError:
        if transport.mismatch:
            raise PrefixMismatchError(transport.mismatch) from None
        raise
    finally:
        sys.settrace(None)
    out.update(route=route, parse_elapsed=time.monotonic() - start)
    check(len(events) <= len(transport.calls) - 1, "Unpaired validation")
    if out["route"] is not None:
        check(len(transport.calls) >= 2, "Missing routed extraction")
    if out["accepted"]:
        check(
            len(events) == len(transport.calls) - 1 and events[-1] == [],
            "Missing acceptance event",
        )
    return out


def evaluate(job):
    directory = Path(job["directory"])
    doc = sp.SourceDocument.model_validate(job["row"])
    mock = job.get("mock")
    if sys.argv[1] == "upstream":
        initial = read(directory / "B0.result")["calls"]
        out = parse(doc, directory, "B1", initial, False, mock)
        check(out["calls"][:2] == initial, "Initial request count differs")
        write(directory / "B1.result", out)
        return
    live = parse(doc, directory, "B5", [], False, mock)
    calls = live["calls"]
    for arm in ("B0", "B2", "B3", "B4", "B5"):
        prefix = calls[: 2 + BUDGETS[arm]]
        try:
            out = parse(doc, directory, arm, prefix, True, mock)
            if (
                out["calls"] != prefix
                or out["validation"] != live["validation"][: len(prefix) - 1]
                or out["route"] != live["route"]
            ):
                raise PrefixMismatchError("Divergent validation")
            if prefix == calls:
                if any(
                    out.get(k) != live.get(k)
                    for k in ("accepted", "error", "state", "truncated")
                ):
                    raise PrefixMismatchError("Divergent terminal outcome")
            elif (
                out["kind"] != "validation"
                or out["state"]["errors"] != out["validation"][-1]
            ):
                raise PrefixMismatchError("Divergent stopping point")
            out["prefix_verified"] = True
        except PrefixMismatchError as exc:
            check(arm in ("B2", "B3", "B4"), "Initial or full replay failed")
            out = parse(doc, directory, arm, calls[:2], False, mock)
            out.update(prefix_verified=False, reason=str(exc))
        write(directory / (arm + ".result"), out)


if __name__ == "__main__":
    source = ROOT / sys.argv[1]
    sys.path.insert(0, str(source))
    from parser.semantic import semantic_parser as sp
    from parser.semantic.backends import OllamaBackend

    catalog = sp.load_ontology_catalog()
    for name, module in list(sys.modules.items()):
        if name == "parser" or name.startswith("parser."):
            check(Path(module.__file__).resolve().is_relative_to(source), name)
    print("ready", flush=True)
    for line in sys.stdin:
        evaluate(json.loads(line))
        print("ok", flush=True)
