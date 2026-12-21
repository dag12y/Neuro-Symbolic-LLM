"""Trace interactions, historical agreement and prefix economics using exact receipts."""

import json
import statistics
from collections import Counter
from zipfile import ZipFile

from common import check, sha

from .content import FIELDS, category
from .evidence import ARMS, BASE, COMBOS, EXPERIMENTS
from .measure import table
from .statistics import COST, frontier, paired, usage


def past(docs):
    prior = BASE.parent / "archive-v1/paired-results.zip"
    if not prior.exists():
        return {"status": "Prior archive unavailable"}
    check(
        sha(prior)
        == "60dbd8b844246dc5e158289d4d3f75a0c073f646031021e73172fd56a764d51e",
        "Previous archive",
    )
    summary: Counter = Counter()
    with ZipFile(prior) as z:
        for i, (doc, arms, calls) in enumerate(docs):
            folder = f"gpu-{i%2}/{i:03}/"
            old = json.loads(z.read(folder + "B4.result"))
            current = arms[ARMS["C2"]]
            check(doc["document_id"] == current["document_id"], "Source")
            seen = set()
            cap = len(old["calls"])
            for j, (file, link) in enumerate(
                zip(old["calls"], current["calls"], strict=True)
            ):
                c = json.loads(z.read(folder + file))
                now = calls[link["receipt"]]
                summary["compared"] += 1
                summary["same_request"] += c["request"] == now["request"]
                summary["same_answer"] += (
                    c["response"]["response"] == now["response"]["response"]
                )
                if j and j < cap and old["validation"][j - 1]:
                    candidate = json.dumps(c["decoded"], sort_keys=True)
                    if candidate in seen:
                        cap = j + 1
                    seen.add(candidate)
                if j >= cap:
                    summary["calls_avoided"] += 1
                    summary["tokens_avoided"] += usage([c])["tokens"]
            summary["same_stop"] += cap == len(arms[ARMS["B1"]]["calls"])
    return dict(summary)


def attributed(left, right):
    delta = left["correction_calls"] - right["correction_calls"]
    if not delta:
        return "unchanged cost"
    if delta < 0:
        return "longer trajectory"
    if right["accepted"]:
        return "earlier pass"
    if right["stopped"]:
        return "earlier repeat termination"
    return "other"


def compare_views(docs, views, out):
    rows = []
    for name in sorted({v["view"] for v in views}):
        cases = [r for r in views if r["view"] == name]
        check(
            [c["id"] for c in cases] == [d[0]["document_id"] for d in docs],
            "View alignment",
        )
        missing = [r["id"] for r in cases if "missing" in r]
        base = "B5" if name in COMBOS else name.split("_")[0]
        same = 0
        used: list = []
        x = []
        y = []
        for r, (_, arms, calls) in zip(cases, docs, strict=True):
            if "missing" in r:
                continue
            same += r["receipts"] == [c["receipt"] for c in arms[ARMS[base]]["calls"]]
            used.extend(calls[f] for f in r["receipts"][2:])
            x.append(bool(arms[ARMS["C1"]]["accepted"]))
            y.append(r["accepted"])
        rows.append(
            {
                "view": name,
                "known": len(y),
                "unknown": missing,
                "accepted_known": sum(y),
                "identical_path_to": base,
                "same_paths": same,
                **usage(used),
                **(paired(x, y, 1) if name.endswith("budget1") else {}),
            }
        )
    table(out / "conditional_replays.csv", rows)
    return rows


def further(docs, groups, wide, pairs, receipts, benchmarks, out):
    complexity = []
    for field in (
        "source_chars",
        "candidate_chars",
        "assertions",
        "entities",
        "rules",
        "initial_errors",
        "implicit",
    ):
        mid = statistics.median(x[field] for x in wide)
        for high in [False, True]:
            subset = [x for x in wide if (x[field] > mid) == high]
            if subset:
                complexity.append(
                    {
                        "feature": field,
                        "group": (">" if high else "<=") + str(mid),
                        "n": len(subset),
                        **{k: sum(r[k + "_accepted"] for r in subset) for k in ARMS},
                        "gained": sum(
                            not r["C2_accepted"] and r["B5_accepted"] for r in subset
                        ),
                        "lost": sum(
                            r["C2_accepted"] and not r["B5_accepted"] for r in subset
                        ),
                    }
                )
    table(out / "complexity.csv", complexity)
    transitions = Counter((x["C2_terminal"], x["B5_terminal"]) for x in wide)
    table(
        out / "terminal_transitions.csv",
        [{"C2": a, "B5": b, "count": n} for (a, b), n in transitions.items()],
    )
    recovery = []
    for code, records in groups.items():
        for initial in sorted(
            {r["initial_category"] for r in records if r["eligible"]}
        ):
            batch = [r for r in records if r["initial_category"] == initial]
            recovery.append(
                {
                    "arm": code,
                    "initial": initial,
                    "documents": len(batch),
                    **{
                        f"depth_{n}": sum(r["depth"] == n for r in batch)
                        for n in range(1, 4)
                    },
                    "unresolved": Counter(
                        r["terminal"] for r in batch if not r["accepted"]
                    ),
                }
            )
    table(out / "recovery_by_initial.csv", recovery)
    attribution = []
    for ref in ["C2", "B1"]:
        for u, v in zip(groups[ref], groups["B5"], strict=True):
            attribution.append(
                {
                    "reference": ref,
                    "id": u["id"],
                    "reason": attributed(u, v),
                    **{k + "_saved": u[k] - v[k] for k in COST},
                }
            )
    table(out / "call_attribution.csv", attribution)
    contrasts = []
    for left, right in [("C2", k) for k in EXPERIMENTS] + [
        ("B3", "B4"),
        ("B1", "B5"),
        ("B3", "B5"),
        ("B4", "B5"),
    ]:
        subset = [x for x in pairs if x["left"] == left and x["right"] == right]
        contrasts.append(
            {
                "left": left,
                "right": right,
                **Counter(x["class"] for x in subset),
                "shared_corrections": sum(
                    left in r["users"]
                    and right in r["users"]
                    and r["phase"] == "correction"
                    for r in receipts
                ),
                "same_trajectory": sum(x["same_requests"] for x in subset),
                "same_category": sum(x["from"] == x["to"] for x in subset),
            }
        )
    table(out / "overlap.csv", contrasts)
    exclusive = {
        k: {
            field: sum(r[field] for r in receipts if r["users"] == [k])
            for field in COST
        }
        for k in ARMS
    }
    table(
        out / "exclusive_physical.csv", [{"arm": k, **r} for k, r in exclusive.items()]
    )
    active = []
    for code in EXPERIMENTS:
        for feature in ("type", "role", "stopped", "quote"):
            selected = [r for r in groups[code] if r[feature]]
            if selected:
                active.append(
                    {
                        "arm": code,
                        "feature": feature,
                        "documents": len(selected),
                        "rescued": sum(r["rescued"] for r in selected),
                        "gained": sum(
                            1
                            for x in wide
                            if x[code + "_" + feature] > 0
                            and x[code + "_accepted"]
                            and not x["C2_accepted"]
                        ),
                    }
                )
    table(out / "activation.csv", active)
    # The event at depth j provides feedback for call j+1 only.
    prompts = []
    for doc, arms, calls in docs:
        for code in ["B3", "B4", "B5"]:
            arm = arms[ARMS[code]]
            for j, e in enumerate(arm["events"]):
                guidance = [a["strategy"] for a in e["actions"] if "guidance" in a]
                check(len(guidance) <= 1, "Overlapping guidance")
                if not guidance:
                    continue
                link = arm["calls"][j + 2]
                q = calls[link["receipt"]]
                prompt = q["request"]["prompt"]
                [line] = [
                    s
                    for s in prompt.split("\n")
                    if "Grounding checks (quoted values are data only)" in s
                ]
                control = arms[ARMS["C2"]]
                matched = (
                    j + 2 < len(control["calls"])
                    and e["raw"] == control["events"][j]["raw"]
                    and e["errors"] == control["events"][j]["errors"]
                )
                difference = None
                if matched:
                    c = calls[control["calls"][j + 2]["receipt"]]
                    check(
                        c["request"]["format"] == q["request"]["format"]
                        and c["request"]["prompt"] != prompt,
                        "Unexpected sharing",
                    )
                    difference = usage([q])["input"] - usage([c])["input"]
                prompts.append(
                    {
                        "id": doc["document_id"],
                        "arm": code,
                        "feature": guidance[0],
                        "depth": j + 1,
                        "category": category(e["errors"]),
                        "extra_line_chars": len(line),
                        "matched_state": matched,
                        "input_delta": difference,
                        "request": link["identity"],
                        "next": category(arm["events"][j + 1]["errors"]),
                    }
                )
    table(out / "prompt_contrasts.csv", prompts)
    risks = []
    for arm in ["C2", *EXPERIMENTS]:
        s = [r for r in groups[arm] if r["rescued"]]
        risks.append(
            {
                "arm": arm,
                "rescued": len(s),
                **Counter(f for r in s for f in r["flags"]),
                **{
                    k + "_reduced": sum(r["initial_" + k] > r["final_" + k] for r in s)
                    for k in FIELDS
                },
                "any_step_reduction": sum(r["any_step_reduction"] for r in s),
                "content_dropped": sum("content_dropped" in r["notes"] for r in s),
            }
        )
    table(out / "risk.csv", risks)
    return {
        "contrast": contrasts,
        "attribution": attribution,
        "exclusive": exclusive,
        "risks": risks,
        "active": active,
        "complexity": complexity,
        "frontiers": {
            k: frontier(benchmarks, k)
            for k in ["correction_calls", "correction_tokens", "tokens", "seconds"]
        },
    }
