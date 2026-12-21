"""Pair structural outcomes by document, keeping actual and logical costs separate."""

import csv
import json
from collections import Counter

from common import check, fingerprint, write

from metrics import categories, costs, ratio, total
from research_v2.framework import CONTROL, MATRIX, UPSTREAM, counts
from research_v2.journal import open_record
from research_v2.workers import address, verify_document


def paired(base, arm, family=5):
    # The GPU coordinator checks the statistics environment before importing SciPy.
    from scipy.stats import beta, binomtest

    check(len(base) == len(arm) > 0, "Missing pairs")
    n = len(base)
    b = sum(x and not y for x, y in zip(base, arm, strict=True))
    c = sum(y and not x for x, y in zip(base, arm, strict=True))
    m = b + c

    # Simultaneous exact bounds on discordance and conditional win probability.
    def bounds(k, t):
        q = 0.05 / (4 * family)
        return (
            float(beta.ppf(q, k, t - k + 1)) if k else 0.0,
            float(beta.ppf(1 - q, k + 1, t - k)) if k < t else 1.0,
        )

    extrema = [100 * q * (2 * p - 1) for q in bounds(m, n) for p in bounds(c, m)]
    return {
        "n": n,
        "improved": c,
        "regressed": b,
        "both_accepted": sum(base) - b,
        "both_rejected": n - sum(base) - c,
        "delta_pp": 100 * (c - b) / n,
        "lower_pp": min(extrema),
        "upper_pp": max(extrema),
        "p_exact": binomtest(c, m).pvalue if m else 1.0,
        "interval_family": family,
    }


def holm(rows):
    floor = 0.0
    for i, r in enumerate(sorted(rows, key=lambda x: x["p_exact"])):
        floor = max(floor, min(1.0, r["p_exact"] * (len(rows) - i)))
        r["p_holm"] = floor


def table(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def billed(call):
    return costs(
        [
            call
            | {
                "elapsed": call["ended"] - call["started"],
                "phase": (
                    "route" if call["index_phase"] == "routing" else call["index_phase"]
                ),
            }
        ]
    )


def summarize(r, folder):
    calls = [open_record(folder / c["receipt"]) for c in r["calls"]]
    events = r["events"]
    original = events[0] if events else {}
    initial = bool(events and not original.get("original_errors", original["errors"]))
    accepted = r["accepted"] is not None
    actions = [a for e in events for a in e["actions"]]
    attempts = [
        fingerprint(e["raw"]) for e in events if e.get("original_errors", e["errors"])
    ]

    def activated(label):
        return sum(a["strategy"] == label for a in actions)

    def category(e):
        return "|".join(categories(e)) if e else "accepted"

    status = "accepted"
    if not accepted:
        status = calls[-1]["index_phase"]
        if r["truncated"]:
            status += "_truncation"
        elif status == "routing" or not events or len(events) != len(calls) - 1:
            status += "_malformed"
        else:
            status = category(events[-1]["errors"])
    before = counts(original.get("raw"))
    last = counts(events[-1]["raw"] if events else None)
    reduced = [
        k for k in before if None not in (before[k], last[k]) and last[k] < before[k]
    ]
    parsed = r["accepted"]["extraction"] if accepted else None
    bill = [billed(c) for c in calls]
    return {
        "document_id": r["document_id"],
        "configuration": r["configuration"],
        "initially_accepted": initial,
        "accepted": accepted,
        "rescued": accepted and not initial,
        "eligible": bool(events and not initial),
        "first_category": (
            category(original.get("original_errors", original.get("errors")))
            if events
            else status
        ),
        "terminal": status,
        "rejection_reason": r["error"],
        "repeats": len(attempts) - len(set(attempts)),
        "stopped": int(any(a.get("stopped") for a in actions)),
        "quote_checked": activated("quote"),
        "quote_edits": sum(len(a.get("edits", [])) for a in actions),
        "quote_success": sum(bool(a.get("resolved")) for a in actions),
        "type_feedback": activated("type"),
        "role_feedback": activated("role"),
        "content_loss": "|".join(reduced),
        "accepted_hash": fingerprint(parsed) if parsed else "",
        "processing_seconds": r["elapsed"],
        **{
            f"{k}_{field}": v
            for field, obj in [
                ("initial", before),
                ("last_decoded", last),
                ("validated", counts(parsed)),
            ]
            for k, v in obj.items()
        },
        **{k: total(x[k] for x in bill) for k in bill[0]},
        **{
            "correction_" + k: total(x[k] for x in bill[2:])
            for k in ["total_tokens", "inference_seconds"]
        },
        "shared_calls": sum(c["owner"] != r["configuration"] for c in calls),
    }


def stats(name, s):
    n = len(s)
    fields = "initially_accepted accepted rescued eligible repeats stopped quote_checked quote_edits quote_success type_feedback role_feedback total_calls shared_calls correction_calls prompt_tokens generated_tokens total_tokens inference_seconds correction_total_tokens correction_inference_seconds processing_seconds".split()
    t = {k: total(d[k] for d in s) for k in fields}
    t.update(
        configuration=name,
        documents=n,
        rejected=n - t["accepted"],
        initially_rejected=n - t["initially_accepted"],
        acceptance=t["accepted"] / n,
        rescue_rate=t["rescued"] / t["eligible"] if t["eligible"] else None,
        raw_reduction=sum(bool(d["content_loss"]) for d in s),
        accepted_reduction=sum(bool(d["content_loss"]) and d["accepted"] for d in s),
    )
    for metric in ["total_tokens", "inference_seconds", "total_calls"]:
        t[metric + "_per_accepted"] = ratio(t[metric], t["accepted"])
    for key in [
        "correction_calls",
        "correction_total_tokens",
        "correction_inference_seconds",
    ]:
        t["all_" + key + "_per_rescue"] = ratio(t[key], t["rescued"])
        successful = total(d[key] for d in s if d["rescued"])
        t["successful_" + key + "_per_rescue"] = ratio(successful, t["rescued"])
    return t


def compare(groups):
    rows: list[dict] = []
    diffs: list[dict] = []
    if CONTROL not in groups:
        return rows, diffs
    for name, group in groups.items():
        if name == CONTROL:
            continue
        base = groups[CONTROL]
        family = 5 if name.startswith("b") else 1
        p = paired(
            [r["accepted"] for r in base], [r["accepted"] for r in group], family
        )
        changed = 0
        for left, right in zip(base, group, strict=True):
            check(left["document_id"] == right["document_id"], "Wrong pair")
            if left["accepted"] and right["accepted"]:
                same = left["accepted_hash"] == right["accepted_hash"]
                changed += int(not same)
                label = "unchanged_accepted" if same else "changed_accepted"
            elif left["accepted"]:
                label = "regressed"
            else:
                label = "improved" if right["accepted"] else "unchanged_rejected"
            diffs.append(
                {
                    "configuration": name,
                    "document_id": left["document_id"],
                    "outcome": label,
                    "baseline": left["terminal"],
                    "terminal": right["terminal"],
                }
            )
        rows.append(
            {
                "configuration": name,
                **p,
                "logical_correction_calls_saved": sum(
                    x["correction_calls"] for x in base
                )
                - sum(x["correction_calls"] for x in group),
                "changed_accepted": changed,
                "unchanged_accepted": p["both_accepted"] - changed,
                "p_holm": None,
            }
        )
    if sum(r["interval_family"] == 5 for r in rows) == 5:
        holm([r for r in rows if r["interval_family"] == 5])
    return rows, diffs


def statistical_note(comparisons):
    if sum(r["p_holm"] is not None for r in comparisons) == 5:
        return "Five paired engineering contrasts use Holm adjustment and simultaneous conservative 95% bounds. Other comparisons are descriptive."
    if comparisons:
        return "Descriptive comparisons only. The planned five contrasts are incomplete, so no Holm adjustment was applied."
    return "No paired comparisons were available. No Holm adjustment was applied."


def merge(rows, out, key, elapsed):
    names = key["names"]
    groups: dict[str, list] = {n: [] for n in names}
    secondary: dict[str, list] = {}
    physical = []
    windows: dict[int, list] = {0: [], 1: []}
    records = []
    outcomes = []
    for i, row in enumerate(rows):
        folder, stamp = address(out, key, i, row)
        complete = folder / "complete"
        if complete.exists():
            check(
                open_record(complete) == verify_document(folder, stamp, row, names),
                "Incomplete committed document",
            )
            for name in [
                *names,
                *(
                    ["engineering_prefix_1", "engineering_prefix_2"]
                    if CONTROL in names
                    else []
                ),
            ]:
                r = open_record(folder / (name + ".result"))
                s = summarize(r, folder)
                if name in names:
                    groups[name].append(s)
                    outcomes.append(r)
                else:
                    secondary.setdefault(name, []).append(s | {"configuration": name})
        for p in sorted(folder.glob("*.json")):
            c = open_record(p)
            check(c["stamp"] == stamp, "Misplaced call")
            physical.append(billed(c))
            windows[i % 2].append((c["started"], c["ended"]))
            records.append(
                {
                    "document_id": row["document_id"],
                    "worker": i % 2,
                    "receipt": p.name,
                    "owner": c["owner"],
                    **physical[-1],
                }
            )
    n = len(groups[names[0]])
    flat = [r for items in groups.values() for r in items]
    check(
        len({(s["configuration"], s["document_id"]) for s in flat})
        == len(flat)
        == n * len(names),
        "Duplicate or missing pairs",
    )
    final = n == len(rows)
    if final:
        check(
            len(list(out.glob("gpu-*/*/complete"))) == n,
            "Unexpected completed documents",
        )
    logical = sum(r["total_calls"] for r in flat)
    header = {
        "complete": final,
        "mode": key["mode"],
        "documents": n,
        "outcomes": len(flat),
        "expected": len(rows) * len(names),
        "wall_seconds": elapsed,
        "avoided_by_sharing": logical - len(physical) if final else None,
        "physical_calls": len(physical),
        "logical_calls_completed": logical,
        "shared_calls_completed": sum(r["shared_calls"] for r in flat),
        "physical_cost": (
            {k: total(r[k] for r in physical) for k in physical[0]} if physical else {}
        ),
    }
    if final and len(names) == len(MATRIX):
        check(
            logical - header["shared_calls_completed"] == len(physical),
            "Cost reconciliation",
        )
    table(out / "physical_cost.csv", records)
    table(out / "document_metrics.csv", flat)
    with (out / "outcomes.jsonl").open("w") as f:
        for item in outcomes:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    if n:
        summary = [stats(k, v) for k, v in groups.items()]
        comparisons, changes = compare(groups)
        table(out / "paired_comparisons.csv", comparisons)
        table(out / "document_changes.csv", changes)
        table(out / "configuration_costs.csv", summary)
        transitions = Counter(
            (x["configuration"], x["first_category"], x["terminal"]) for x in flat
        )
        table(
            out / "failure_transitions.csv",
            [
                {"configuration": a, "initial": b, "terminal": c, "documents": v}
                for (a, b, c), v in transitions.items()
            ],
        )
        header.update(
            configurations=summary,
            comparisons=comparisons,
            statistical_note=statistical_note(comparisons),
        )
        if secondary:
            table(
                out / "secondary_prefixes.csv",
                [d for g in secondary.values() for d in g],
            )
            header["secondary"] = [stats(k, v) for k, v in secondary.items()]
            if UPSTREAM in groups:
                header["equal_budget"] = paired(
                    [d["accepted"] for d in groups[UPSTREAM]],
                    [d["accepted"] for d in secondary["engineering_prefix_1"]],
                    1,
                )
        sample_note = (
            "The primary sample reuses historical development documents. This stage has no independent held-out evaluation."
            if out.name == "primary"
            else "This stage is reported separately from the primary development sample."
        )
        lines = [
            "# Structural outcomes · "
            + key["mode"]
            + (" · complete" if final else " · INCOMPLETE"),
            "",
            "Routing and initial extraction responses are shared from engineering. When included, upstream uses its native correction implementation and schema. Only SourceQuote.description wording differs in the initial schema. This measures conditional correction effectiveness and cannot estimate independent upstream extraction performance.",
            "Where available, the secondary one- and two-correction views replay verified engineering prefixes. Generation is unseeded even at temperature zero. Independent reruns may differ.",
            sample_note,
            "Structural acceptance does not establish semantic quality.",
            "",
            "Configuration totals reconstruct standalone logical work including shared calls. Per accepted costs include routing and extraction. `all_correction_*_per_rescue` includes correction costs on unresolved documents. `successful_correction_*_per_rescue` includes only rescued trajectories. Both divide by rescued documents.",
            "physical_cost.csv counts each persisted generation once, including partial work. Shared calls reuse existing receipts. logical_correction_calls_saved measures the difference from control_engineering. B1 early stopping can reduce standalone work. It cannot save physical calls already required by C2 when both run together.",
            "",
            f"{n} sources, {logical} completed logical calls and {len(physical)} physical calls.",
            "",
            "|Configuration|Accepted|Rescued|Correction calls|Tokens|",
            "|---|---:|---:|---:|---:|",
        ]
        lines.extend(
            "|{configuration}|{accepted}|{rescued}|{correction_calls}|{total_tokens}|".format(
                **s
            )
            for s in summary
        )
        lines += [
            "",
            header["statistical_note"],
        ]
        (out / "report.md").write_text("\n".join(lines) + "\n")
    write(out / "summary.json", header)
    return header, windows
