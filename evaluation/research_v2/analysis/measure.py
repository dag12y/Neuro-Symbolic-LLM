"""Build document, attempt, cost and comparison tables directly from linked calls."""

import csv
import json
from collections import Counter
from itertools import combinations
from math import isclose
from zipfile import ZipFile

import numpy as np
from common import check, sha, write
from common import fingerprint as fp

from .content import (
    DIAGNOSES,
    FIELDS,
    catalog,
    category,
    diagnosed_quote,
    features,
    key,
    modifications,
    quote_problem,
    relation,
    secondary,
)
from .evidence import ARCHIVE, ARMS, EXPERIMENTS
from .statistics import (
    COST,
    MEASURES,
    comparisons,
    design,
    ratio,
    usage,
)


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        out = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        out.writeheader()
        for r in rows:
            out.writerow(
                {
                    k: key(v) if isinstance(v, dict | list | tuple) else v
                    for k, v in r.items()
                }
            )


def inventory(r, calls):
    return [calls[c["receipt"]] for c in r["calls"]]


def action_counts(events):
    actions = [a for e in events for a in e["actions"]]
    return {
        **{
            k: sum(a["strategy"] == k for a in actions)
            for k in ("type", "role", "quote", "repeat")
        },
        "stopped": int(any(a.get("stopped") for a in actions)),
        "edits": sum(len(a.get("edits", [])) for a in actions),
        "fixed": sum(bool(a.get("resolved")) for a in actions),
    }


def stops(events):
    seen: dict[str, int] = {}
    for i, e in enumerate(events):
        if not e["errors"]:
            break
        h = fp(e.get("candidate", e["raw"]))
        if h in seen:
            return i, seen[h]
        seen[h] = i
    return None


def summarize(code, r, calls):
    events = r["events"]
    actions = action_counts(events)
    billed = inventory(r, calls)
    count = len(billed) - 2
    check(len(events) == count + 1 and not r["truncated"], "Unexpected undecoded event")
    accepted = bool(r["accepted"])
    first, last = events[0]["raw"], events[-1]["raw"]
    valid = r["accepted"]["extraction"] if accepted else None
    initial = not events[0].get("original_errors", events[0]["errors"])
    flags, delta = modifications(first, last)
    previous = [
        modifications(x["raw"], y["raw"])
        for x, y in zip(events, events[1:], strict=False)
    ]
    record = {
        "id": r["document_id"],
        "genre": r["document_id"].split("-")[0],
        "arm": code,
        "initial": initial,
        "accepted": accepted,
        "rescued": accepted and not initial,
        "eligible": not initial,
        "model_rescue": accepted and not initial and not actions["fixed"],
        "deterministic_rescue": bool(actions["fixed"]),
        "depth": count if accepted else None,
        "initial_category": category(events[0]["errors"]),
        "terminal": category(events[-1]["errors"]),
        "actions": [[a["strategy"] for a in e["actions"]] for e in events],
        **actions,
        "flags": flags,
        "reduced": any(f.endswith("_reduced") for f in flags),
        "any_step_reduction": any(
            f.endswith("_reduced") for step, _ in previous for f in step
        ),
        "output_hash": fp(valid) if valid else None,
        "accepted_serialization": (
            sha(json.dumps(r["accepted"], ensure_ascii=False)) if accepted else None
        ),
        "raw_last_hash": fp(last),
        "error_hash": fp(events[-1]["errors"]),
        "notes": (
            [n["kind"] for n in r["accepted"]["provenance"]["repairs"]]
            if accepted
            else []
        ),
        **usage(billed),
        **{"correction_" + k: v for k, v in usage(billed[2:]).items()},
        "shared": sum(c["owner"] != r["configuration"] for c in billed),
    }
    for field in FIELDS:
        record["initial_" + field] = len(first[field])
        record["final_" + field] = len(last[field])
        record["validated_" + field] = len(valid[field]) if valid else None
    return record, {
        "steps": previous,
        "net": delta,
        "validated_vs_last": modifications(last, valid) if valid else None,
    }


def aggregate(code, s, calls):
    n = len(s)
    t = {
        k: sum(x[k] for x in s)
        for k in [
            *MEASURES,
            "initial",
            "eligible",
            "accepted",
            "model_rescue",
            "deterministic_rescue",
            "rescued",
            "stopped",
            "repeat",
            "quote",
            "edits",
            "fixed",
            "role",
            "type",
            "shared",
        ]
    }
    check(
        t["calls"] == len(calls)
        and t["accepted"] == t["initial"] + t["rescued"]
        and t["rescued"] == t["model_rescue"] + t["deterministic_rescue"],
        "Conservation",
    )
    latency = [
        (c["response"]["prompt_eval_duration"] + c["response"]["eval_duration"]) / 1e9
        for c in calls
    ]
    t.update(
        arm=code,
        documents=n,
        initial_rejections=n - t["initial"],
        rejected=n - t["accepted"],
        acceptance_pct=100 * t["accepted"] / n,
        rejection_pct=100 * (n - t["accepted"]) / n,
        rescue_rate=ratio(t["rescued"], n - t["initial"]),
        routing=n,
        extractions=n,
        calls_per_document=t["calls"] / n,
        calls_per_acceptance=ratio(t["calls"], t["accepted"]),
        tokens_per_acceptance=ratio(t["tokens"], t["accepted"]),
        mean_prompt=t["input"] / len(calls),
        mean_output=t["output"] / len(calls),
        accepted_reductions=sum(r["accepted"] and r["reduced"] for r in s),
        mean_corrections=t["correction_calls"] / n,
        mean_tokens=t["tokens"] / n,
        terminal_categories=Counter(r["terminal"] for r in s if not r["accepted"]),
    )
    for q in [50, 90, 95, 99]:
        t[f"inference_p{q}_seconds"] = float(np.percentile(latency, q))
    for k in ["type", "role", "quote", "repeat"]:
        t[k + "_documents"] = sum(bool(r[k]) for r in s)
    for k in MEASURES:
        t["rescued_" + k] = sum(x[k] for x in s if x["rescued"])
        t["failed_" + k] = sum(x[k] for x in s if not x["accepted"])
        if k.startswith("correction_"):
            t[k + "_per_rescue"] = ratio(t[k], t["rescued"])
            t["successful_" + k + "_per_rescue"] = ratio(
                t["rescued_" + k], t["rescued"]
            )
    return {"arm": code, **t}


def comparison(a, b, x, y):
    label = relation(a["accepted"], b["accepted"])
    return {
        "id": x["id"],
        "left": x["arm"],
        "right": y["arm"],
        "class": label,
        "same_serialized_acceptance": (
            x["accepted_serialization"] == y["accepted_serialization"]
            if x["accepted"] and y["accepted"]
            else None
        ),
        "same_terminal_candidate": x["raw_last_hash"] == y["raw_last_hash"],
        "same_errors": x["error_hash"] == y["error_hash"],
        "from": x["terminal"],
        "to": y["terminal"],
        "same_requests": [q["receipt"] for q in a["calls"]]
        == [q["receipt"] for q in b["calls"]],
        **{k + "_saved": x[k] - y[k] for k in COST},
        "accepted_change": (
            modifications(a["accepted"]["extraction"], b["accepted"]["extraction"])[0]
            if label == "changed_uncertain"
            else []
        ),
    }


def overlap(status):
    return tuple(k for k in ("B3", "B4", "B5") if status[k] and not status["C2"])


def audit_documents(docs, out):
    groups: dict[str, list] = {k: [] for k in ARMS}
    traces = {}
    receipt_usage = []
    quotes = []
    pairs = []
    stops_table = []
    opportunities = []
    failures = []
    wide = []
    changes = []
    catalogs = catalog()
    for index, (doc, records, calls) in enumerate(docs):
        did = doc["document_id"]
        source = doc["source_text"]
        arms = {k: records[name] for k, name in ARMS.items()}
        initial = arms["C0"]["events"][0]
        x = {
            "id": did,
            "genre": did.split("-")[0],
            "source_chars": len(source),
            "candidate_chars": len(key(initial["raw"])),
            "initial_errors": len(initial["errors"]),
            "implicit": int(bool(features(initial["raw"])["implicit"])),
            "first": category(initial["errors"]),
            **{k: len(initial["raw"][k]) for k in FIELDS},
        }
        summary = {}
        trace = {}
        for k, r in arms.items():
            stats, delta = summarize(k, r, calls)
            summary[k] = stats
            groups[k].append(stats)
            x.update(
                {
                    k + "_" + field: v
                    for field, v in stats.items()
                    if field not in ("id", "genre")
                }
            )
            if k in EXPERIMENTS + ["C2"]:
                changes.append(
                    {
                        "id": did,
                        "arm": k,
                        "accepted": stats["accepted"],
                        "flags": stats["flags"],
                        **delta,
                    }
                )
            check(
                arms["C0"]["route"] == r["route"]
                and initial["raw"] == r["events"][0]["raw"]
                and bool(arms["C0"]["accepted"]) == stats["initial"],
                "Different starting candidate",
            )
            if stats["initial"] and k != "C1":
                check(r["accepted"] == arms["C0"]["accepted"], "Initial output changed")
            trajectory = []
            for j, e in enumerate(r["events"]):
                link = r["calls"][j + 1]
                c = calls[link["receipt"]]
                base = arms["C2"]["calls"]
                trajectory.append(
                    {
                        "attempt": j,
                        "category": category(e["errors"]),
                        **e,
                        "request": link["identity"],
                        "prompt": link["prompt_hash"],
                        "response": link["response_hash"],
                        "receipt": link["receipt"],
                        "same_as_engineering": j + 1 < len(base)
                        and base[j + 1]["receipt"] == link["receipt"],
                        **usage([c]),
                    }
                )
                if k in ("B1", "B5"):
                    for action in e["actions"]:
                        if action["strategy"] == "repeat":
                            check(
                                stops(r["events"]) == (j, action["matched_attempt"]),
                                "Wrong repeat",
                            )
                            future = arms["C2"]["events"][j + 1 :]
                            stops_table.append(
                                {
                                    "id": did,
                                    "arm": k,
                                    "trigger": j,
                                    "match": action["matched_attempt"],
                                    "consecutive": j - action["matched_attempt"] == 1,
                                    "effective": action["stopped"],
                                    "c2_accepted": bool(arms["C2"]["accepted"]),
                                    "c2_continuation": [
                                        category(ee["errors"]) for ee in future
                                    ],
                                    "c2_same_again": any(
                                        ee["raw"] == e["raw"] for ee in future
                                    ),
                                    "category_changed": any(
                                        category(ee["errors"]) != category(e["errors"])
                                        for ee in future
                                    ),
                                    "identical_prefix": [
                                        v["receipt"] for v in r["calls"][: j + 2]
                                    ]
                                    == [v["receipt"] for v in base[: j + 2]],
                                }
                            )
                for action in e["actions"]:
                    feature = action["strategy"]
                    if feature == "quote":
                        msg = next(m for m in e["errors"] if "occurrence" in m)
                        q = diagnosed_quote(e["raw"], msg)
                        quotes.append(
                            {
                                "id": did,
                                "arm": k,
                                "attempt": j,
                                "source": source,
                                "quote": q,
                                "observed": quote_problem(source, q),
                                "diagnostic": msg,
                                "edited": bool(action["edits"]),
                                "resolved": action["resolved"],
                                "terminal": j == len(r["events"]) - 1,
                            }
                        )
                    if feature in ("type", "role"):
                        following = r["events"][j + 1]
                        request = calls[r["calls"][j + 2]["receipt"]]["request"]
                        guidance = json.dumps(
                            action["guidance"],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        check(guidance in request["prompt"], "Guidance missing")
                        opportunities.append(
                            {
                                "id": did,
                                "arm": k,
                                "feature": feature,
                                "attempt": j + 1,
                                "error": category(e["errors"]),
                                "following": category(following["errors"]),
                                "accepted": stats["accepted"],
                                "gain": stats["accepted"]
                                and not summary["C2"]["accepted"],
                                "guidance_chars": len(guidance),
                                "guidance": action["guidance"],
                            }
                        )
            trace[k] = {
                "summary": stats,
                "trajectory": trajectory,
                "accepted": r["accepted"],
                "rejection": r["error"],
            }
        x["gain_overlap"] = overlap({k: v["accepted"] for k, v in summary.items()})
        wide.append(x)
        for left, right in combinations(ARMS, 2):
            pairs.append(
                comparison(arms[left], arms[right], summary[left], summary[right])
            )
        for file, c in calls.items():
            users = [
                k for k, r in arms.items() if file in [v["receipt"] for v in r["calls"]]
            ]
            check(c["owner"] in [ARMS[k] for k in users], "Orphan generation")
            receipt_usage.append(
                {
                    "id": did,
                    "receipt": file,
                    "phase": c["index_phase"],
                    "occurrence": c["occurrence"],
                    "users": users,
                    "logical": len(users),
                    "owner": c["owner"],
                    **usage([c]),
                }
            )
        if not summary["B5"]["accepted"]:
            r = arms["B5"]
            cat = summary["B5"]["terminal"]
            cause, idea = DIAGNOSES[cat]
            issues = secondary(r["events"][-1]["raw"], catalogs, source)
            failures.append(
                {
                    "id": did,
                    "genre": x["genre"],
                    "initial": x["first"],
                    "C2": summary["C2"]["terminal"],
                    "primary": cat,
                    "secondary": sorted({a for a, _ in issues if a != cat}),
                    "raw_flags": issues,
                    "repeat": stops(r["events"]),
                    "termination": "repeat" if summary["B5"]["stopped"] else "budget",
                    "cause_hypothesis": cause,
                    "future_check": idea,
                    "source": source,
                    **{k: summary["B5"][k] for k in COST},
                }
            )
        if (
            summary["B5"]["any_step_reduction"]
            or not summary["B5"]["accepted"]
            or any(
                summary[k][v] for k in EXPERIMENTS for v in ("type", "role", "quote")
            )
        ):
            traces[did] = {
                "source": source,
                "arms": trace,
                "source_index": index,
                "calls": {
                    f: {
                        "prompt": c["request"]["prompt"],
                        "response": c["response"]["response"],
                    }
                    for f, c in calls.items()
                    if f.startswith("correction")
                },
            }
    for filename, data in [
        ("document_matrix", wide),
        ("pair_inventory", pairs),
        ("physical_receipts", receipt_usage),
        ("quote_diagnostics", quotes),
        ("feedback", opportunities),
        ("repeat_events", stops_table),
        ("unresolved", failures),
    ]:
        table(out / (filename + ".csv"), data)
    write(out / "trajectories.json", traces)
    write(out / "content_deltas.json", changes)
    return groups, wide, pairs, receipt_usage, failures


def budget_and_cost(docs, groups, receipts, out):
    benchmarks = []
    genre = []
    depths = []
    physical = usage([c for _, _, calls in docs for c in calls.values()])
    for code, arm in ARMS.items():
        all_calls = [inventory(records[arm], calls) for _, records, calls in docs]
        rows = groups[code]
        benchmarks.append(
            aggregate(code, rows, [c for calls in all_calls for c in calls])
        )
        for g in sorted({r["genre"] for r in rows}):
            subset = [i for i, r in enumerate(rows) if r["genre"] == g]
            genre.append(
                {
                    "genre": g,
                    **aggregate(
                        code,
                        [rows[i] for i in subset],
                        [c for i in subset for c in all_calls[i]],
                    ),
                }
            )
        for j in range(1 + max(r["correction_calls"] for r in rows)):
            batch = [c[j + 1] for c in all_calls if len(c) > j + 1]
            passed = sum(r["depth"] == j for r in rows)
            cost = usage(batch)
            depths.append(
                {
                    "arm": code,
                    "depth": j,
                    "passed": passed,
                    "cumulative": sum(r["accepted"] and r["depth"] <= j for r in rows),
                    "repeat_ends": sum(
                        r["stopped"] for r in rows if r["correction_calls"] == j
                    ),
                    "exhausted": sum(
                        not r["accepted"]
                        and not r["stopped"]
                        and r["correction_calls"] == j
                        for r in rows
                    ),
                    "tokens_per_pass": ratio(cost["tokens"], passed),
                    **cost,
                }
            )
    stat = comparisons(groups)
    with ZipFile(ARCHIVE) as z:
        ref = json.loads(z.read("primary/summary.json"))
    columns = {
        "calls": "total_calls",
        "input": "prompt_tokens",
        "output": "generated_tokens",
        "tokens": "total_tokens",
        "seconds": "inference_seconds",
    }
    for k, v in columns.items():
        check(
            isclose(physical[k], ref["physical_cost"][v], abs_tol=1e-8, rel_tol=1e-12),
            "Physical cost",
        )
        check(
            isclose(
                sum(r[k] * r["logical"] for r in receipts),
                sum(r[k] for r in benchmarks),
                abs_tol=1e-8,
                rel_tol=1e-12,
            ),
            "Shared work",
        )
    for r, s in zip(benchmarks, ref["configurations"], strict=True):
        for k, v in {
            **columns,
            "correction_tokens": "correction_total_tokens",
            "correction_seconds": "correction_inference_seconds",
            "accepted": "accepted",
            "rescued": "rescued",
            "correction_calls": "correction_calls",
            "shared": "shared_calls",
        }.items():
            check(isclose(r[k], s[v], rel_tol=1e-12, abs_tol=1e-8), k)
    for p, s in zip(stat[:5], ref["comparisons"][-5:], strict=True):
        for k, v in [
            ("p_exact", "p_exact"),
            ("p_holm", "p_holm"),
            ("ci_low", "lower_pp"),
            ("ci_high", "upper_pp"),
        ]:
            check(isclose(p[k], s[v], abs_tol=1e-9), "Statistical discrepancy")
    table(out / "benchmark.csv", benchmarks)
    table(out / "depth.csv", depths)
    table(out / "paired.csv", stat)
    table(out / "genres.csv", genre)
    table(out / "power.csv", design())
    return benchmarks, physical, stat, depths, genre
