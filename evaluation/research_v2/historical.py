"""Authenticate archived requests. Stop BEFORE using any divergent response."""

import json
from zipfile import ZipFile

from common import ROOT, check, fingerprint, write

from research_v2.framework import (
    CONTROL,
    MATRIX,
    UPSTREAM,
    ZERO,
    evaluate,
    identity,
    production,
)
from research_v2.pins import extract

BASE = ROOT / ".local/research_v2"


class DivergenceError(Exception):
    pass


def replay():
    source = BASE / "replay"
    extract(source)
    runtime = production(source / "engineering")
    import sys

    sys.path.insert(0, str(ROOT / "offline"))
    from archive import RESULT, folder, verify

    rows = verify()
    report: dict[str, list] = {a: [] for a in MATRIX if a != UPSTREAM}
    with ZipFile(RESULT) as z:
        for i, row in enumerate(rows):

            def get(file, index=i):
                return json.loads(z.read(folder(index) + file))

            receipts = [get(name) for name in get("B4.result")["calls"]]
            for name, records in report.items():
                calls: list = []
                divergence: list = []

                def provide(
                    index,
                    request,
                    receipts=receipts,
                    divergence=divergence,
                    calls=calls,
                ):
                    if index >= len(receipts) or receipts[index]["request"] != request:
                        divergence.append(
                            {
                                "index": index,
                                "request": identity(request),
                                "prompt": request["prompt"],
                            }
                        )
                        raise DivergenceError()
                    call = receipts[index]
                    check(
                        identity(request) == call["identity"]
                        and fingerprint(call["response"]) == call["response_sha256"],
                        "historical identity",
                    )
                    calls.append(call)
                    return call["response"], {"origin": "authenticated"}

                try:
                    outcome = evaluate(runtime, row, name, provide)
                except (DivergenceError, runtime[0].ModelGenerationError):
                    if not divergence:
                        raise
                    outcome = None
                if name in (ZERO, CONTROL):
                    expected = get(("B0" if name == ZERO else "B4") + ".result")
                    check(
                        outcome
                        and outcome["accepted"] == expected["accepted"]
                        and outcome["error"] == expected["error"]
                        and outcome["state"] == expected.get("state")
                        and outcome["route"] == expected["route"]
                        and [e["errors"] for e in outcome["events"]]
                        == expected["validation"],
                        "baseline mismatch",
                    )
                records.append(
                    {
                        "line": i + 1,
                        "outcome": outcome,
                        "divergence": divergence,
                        "corrections": len(calls) - 2,
                        "tokens": sum(
                            c["response"]["prompt_eval_count"]
                            + c["response"]["eval_count"]
                            for c in calls[2:]
                        ),
                    }
                )
    write(BASE / "history.json", report)
    for a, s in report.items():
        print(
            a,
            "accepted on verified prefixes",
            sum(bool(x["outcome"] and x["outcome"]["accepted"]) for x in s),
            "unobserved",
            sum(bool(x["divergence"]) for x in s),
            "corrections",
            sum(x["corrections"] for x in s),
            "tokens",
            sum(x["tokens"] for x in s),
        )


if __name__ == "__main__":
    replay()
