"""Cross-check upstream replay, historical divergence, and prospective planning assumptions."""

import json
from collections import Counter
from zipfile import ZipFile

from common import check, fingerprint, read, write

from offline.archive import RESULT, folder, verify
from research_v2.framework import (
    COMBINED,
    CONTROL,
    QUOTE,
    REPEAT,
    ROLE,
    TYPE,
    UPSTREAM,
    ZERO,
    evaluate,
    identity,
    production,
)
from research_v2.historical import BASE
from research_v2.pins import extract


def upstream(runtime, row, z, index):
    def fetch(name):
        return json.loads(z.read(folder(index) + name))

    expected = fetch("B1.result")

    def supply(i, request):
        previous = fetch(expected["calls"][i])
        if i == 1:
            delta = fetch("request_difference.json")
            check(
                delta["saved"] == expected["calls"][i]
                and delta["actual"] == request
                and delta["actual_identity"] == identity(request),
                "Unexpected upstream request",
            )
        else:
            check(
                request == previous["request"]
                and identity(request) == previous["identity"],
                "Request differs",
            )
        check(
            fingerprint(previous["response"]) == previous["response_sha256"],
            "Receipt mismatch",
        )
        return previous["response"], {"origin": "authenticated"}

    result = evaluate(runtime, row, UPSTREAM, supply)
    check(
        result["accepted"] == expected["accepted"]
        and result["error"] == expected["error"]
        and result["route"] == expected["route"]
        and [e["errors"] for e in result["events"]] == expected["validation"],
        "Upstream drift",
    )
    return len(result["calls"]), bool(result["accepted"])


def forecast(data):
    # Assume the same shared starts and unchanged request prefixes up to divergence.
    branch = {}
    tail = 0
    prefix = 0
    divergences = 0
    for group in (TYPE, ROLE, COMBINED):
        for row in data[group]:
            prefix += row["corrections"]
            for d in row["divergence"]:
                divergences += 1
                slots = 5 - d["index"]
                tail += slots
                branch[row["line"], d["request"]] = slots
    # The original physical trajectory less fourth attempts is 407 calls.
    known = (
        8 * 200
        + 65
        + sum(sum(r["corrections"] for r in data[a]) for a in [CONTROL, REPEAT, QUOTE])
        + prefix
    )
    unique = sum(branch.values()) - len(branch)
    shared = tail - divergences - unique
    estimates = []
    for label, survival, split, slow in [
        ("optimistic", 0.0, 0.0, 1.0),
        ("planning", 0.75, 0.3, 1.1),
        ("conservative", 1.0, 1.0, 1.4),
    ]:
        added = len(branch) + round(survival * (unique + shared * split))
        logical = known + divergences + round(survival * (tail - divergences))
        # Allow 160 extra prompt tokens on each new request over prior means.
        inputs = 3727868 + round(added * (2529562 / 207 + 160))
        outputs = 247036 + round(added * 176543 / 207)
        minutes = (
            111.19
            * (453.732209 * inputs / 4138507 + 10607.232229 * outputs / 276878)
            / 11060.964438
            * slow
        )
        estimates.append(
            {
                "scenario": label,
                "physical": 407 + added,
                "logical": logical,
                "shared": logical - 407 - added,
                "input_tokens": inputs,
                "generated_tokens": outputs,
                "minutes": round(minutes, 1),
                "two_stages_minutes": round(2 * minutes, 1),
            }
        )
    return {
        "distinct_first_divergences": len(branch),
        "changed_trajectories": divergences,
        "remaining_slots_including_divergences": tail,
        "estimates": estimates,
    }


def main():
    rows = verify()
    root = BASE / "upstream-check"
    extract(root)
    runtime = production(root / "upstream")
    with ZipFile(RESULT) as z:
        actual = [upstream(runtime, row, z, i) for i, row in enumerate(rows)]
    print(
        "Upstream replay",
        len(actual),
        sum(n for n, _ in actual),
        "calls",
        sum(v for _, v in actual),
        "accepted",
    )
    data = read(BASE / "history.json")
    info = {}
    for name, items in data.items():
        changed: Counter[int] = Counter()
        shared_valid = 0
        actions: Counter[str] = Counter()
        for i, r in enumerate(items):
            out = r["outcome"]
            base = data[CONTROL][i]["outcome"]
            if data[ZERO][i]["outcome"]["accepted"]:
                check(
                    out and out["accepted"] == base["accepted"], "Changed valid control"
                )
                shared_valid += 1
            if out:
                if name in (QUOTE, REPEAT):
                    check(
                        out["accepted"] == base["accepted"],
                        "Observed accepted output changed",
                    )
                for event in out["events"]:
                    for a in event["actions"]:
                        actions[a["strategy"]] += 1
                        if a.get("edits"):
                            actions["edits"] += len(a["edits"])
            else:
                d = r["divergence"][0]
                step = d["index"] - 1
                changed[step] += 1
                e = base["events"][step - 1]
                prompt = d["prompt"]
                check(
                    prompt.endswith(json.dumps(e["raw"], ensure_ascii=False, indent=2))
                    and all(err in prompt for err in e["errors"])
                    and "Grounding checks" in prompt,
                    "Unexpected prompt drift",
                )
        info[name] = {
            "first_changed_request": changed,
            "unchanged_initial_passes": shared_valid,
            "verified_prefix_actions": actions,
        }
    costs = forecast(data)
    write(BASE / "audit.json", {"historical": info, "planning": costs})
    print(info, costs)


if __name__ == "__main__":
    main()
