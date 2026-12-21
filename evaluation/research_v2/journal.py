"""A document-local journal. Only equal request occurrences can share inference."""

import json
import time
from collections import Counter
from copy import deepcopy

from common import HOSTS, MODEL, check, endpoint, fingerprint, read, write

from research_v2.framework import CONTROL, UPSTREAM, configure, evaluate, identity


class StageDeadlineError(TimeoutError):
    pass


def seal(path, value):
    write(path, {"hash": fingerprint(value), "data": value})


def open_record(path):
    record = read(path)
    check(record["hash"] == fingerprint(record["data"]), "Corrupt " + path.name)
    return record["data"]


def same_initial(actual, original):
    left, right = deepcopy((actual, original))
    for x in (left, right):
        x["format"]["$defs"]["SourceQuote"].pop("description")
    check(left == right, "Initial drift beyond description")


def mock(row, i):
    """Use synthetic responses with real source substrings for packaging tests."""
    text = row["source_text"]
    valid: dict = {
        "entities": [{"id": "evt", "entity_type": "Event", "mention": {"text": text}}],
        "assertions": [
            {
                "predicate": "Event",
                "confidence": 1.0,
                "arguments": [{"role": "event_id", "entity_id": "evt"}],
                "evidence": [{"text": text}],
            }
        ],
        "rules": [],
    }
    mode = row["document_id"].encode()[-1] % 6
    raw = deepcopy(valid)
    if i == 0:
        raw = {"run_discourse": mode % 2 == 0}
    elif mode == 1 and i == 1:
        raw["entities"][0]["entity_type"] = "Entity"
    elif mode == 2 and i == 1:
        raw["assertions"][0]["arguments"][0]["role"] = "object"
    elif mode == 3:
        raw["assertions"] = []
    elif mode == 4 and i == 1:
        raw["entities"][0]["mention"]["occurrence"] = 99
    elif mode == 5 and i < 4:
        raw["assertions"][0]["confidence"] = i + 1
    return {
        "response": json.dumps(raw, ensure_ascii=False),
        "model": MODEL,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 100,
        "eval_count": 20,
        "prompt_eval_duration": 300,
        "eval_duration": 80,
    }


class Journal:
    def __init__(self, folder, stamp, name, generate, *, readonly=False):
        self.folder = folder
        self.stamp = stamp
        self.name = name
        self.generate = generate
        self.seen: Counter = Counter()
        self.readonly = readonly

    def __call__(self, index, request):
        key = identity(request)
        phase = ["routing", "initial"][index] if index < 2 else "correction"
        occurrence = self.seen[phase, key]
        self.seen[phase, key] += 1
        filename = f"{phase}-{key}-{occurrence}.json" if index >= 2 else phase + ".json"
        path = self.folder / filename
        tags = {"receipt": filename, "occurrence": occurrence}
        if path.exists():
            call = open_record(path)
            check(
                call["stamp"] == self.stamp
                and call["occurrence"] == occurrence
                and call["index_phase"] == phase,
                "Wrong receipt",
            )
            if index == 1 and self.name == UPSTREAM and call["request"] != request:
                same_initial(request, call["request"])
                tags.update(virtual_request=request, origin="controlled_initial")
            else:
                check(call["request"] == request, "Request mismatch")
                tags.update(
                    origin="resumed" if call["owner"] == self.name else "shared"
                )
        else:
            check(
                not self.readonly and (self.name != UPSTREAM or index >= 2),
                "Missing shared response",
            )
            start = time.time()
            response = self.generate(index, request)
            check(
                response["model"] == MODEL
                and response["done"]
                and not response.get("thinking"),
                "Invalid response",
            )
            call = {
                "stamp": self.stamp,
                "owner": self.name,
                "occurrence": occurrence,
                "index_phase": phase,
                "request": request,
                "response": response,
                "started": start,
                "ended": time.time(),
            }
            seal(path, call)
            tags.update(origin="physical")
        return call["response"], tags


def verify_outcome(folder, stamp, row, name, r):
    check(
        r["configuration"] == name
        and r["source_hash"] == fingerprint(row)
        and r["document_id"] == row["document_id"]
        and r["config_hash"] == configure(name)["fingerprint"]
        and r["stamp"] == stamp,
        "Incompatible outcome",
    )
    check(
        len(r["calls"]) <= 2 + r["budget"] and bool(r["accepted"]) != bool(r["error"]),
        "Invalid terminal",
    )
    receipts = {}
    for i, link in enumerate(r["calls"]):
        f = link["receipt"]
        check(
            f not in receipts and "/" not in f and f.endswith(".json"),
            "Reused occurrence",
        )
        call = open_record(folder / f)
        request = link.get("virtual_request", call["request"])
        if "virtual_request" in link:
            check(i == 1 and name == UPSTREAM, "Unexpected virtual request")
            same_initial(request, call["request"])
        check(
            call["stamp"] == stamp
            and identity(request) == link["identity"]
            and fingerprint(call["response"]) == link["response_hash"]
            and link["index"] == i
            and link["occurrence"] == call["occurrence"],
            "Broken link",
        )
        receipts[f] = call
    return receipts


def run_arm(runtime, row, name, folder, stamp, gpu, mode, deadline, *, prefix=None):
    stem = name if prefix is None else f"engineering_prefix_{prefix}"
    target = folder / (stem + ".result")
    if target.exists():
        result = open_record(target)
        verify_outcome(folder, stamp, row, name, result)
        return result

    def generate(i, request):
        if time.time() >= deadline:
            raise StageDeadlineError("Stage deadline")
        if mode == "mock":
            return mock(row, i)
        check(mode == "gpu", "Unknown mode")
        return endpoint(HOSTS[gpu], "generate", request)

    journal = Journal(folder, stamp, name, generate, readonly=prefix is not None)
    result = evaluate(runtime, row, name, journal, prefix=prefix)
    result["stamp"] = stamp
    for j, event in enumerate(result["events"]):
        if "raw" not in event:
            call = open_record(folder / result["calls"][j + 1]["receipt"])
            event["raw"] = json.loads(
                runtime[0].clean_model_output(call["response"]["response"])
            )
    if prefix:
        base = open_record(folder / (CONTROL + ".result"))
        check(
            [x["receipt"] for x in result["calls"]]
            == [x["receipt"] for x in base["calls"][: 2 + prefix]]
            and result["events"] == base["events"][: 1 + prefix]
            and result["accepted"]
            == (base["accepted"] if len(base["calls"]) <= 2 + prefix else None),
            "Invalid prefix",
        )
    verify_outcome(folder, stamp, row, name, result)
    seal(target, result)
    return result
