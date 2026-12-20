"""Aggregate verified per-document records, separating shared and physical work."""

import csv
import json
from collections import Counter
from itertools import chain

from common import BUDGETS, check, fingerprint, read, sha, write


def ratio(n, d, factor=1):
    return n * factor / d if d and n is not None else None


def categories(errors):
    text = "\n".join(errors).lower()
    labels = []
    for label, terms in {
        "invalid_confidence": ["confidence"],
        "unknown_entity_reference": [
            "unknown entity",
            "unknown variable",
            "undeclared variable",
        ],
        "argument_role_mismatch": ["argument roles", "role mismatch", ".role:"],
        "predicate_contract": [
            "unknown semantic predicate",
            "unknown predicate",
            "catalog predicate",
            "relation=null",
            "arity",
            " arguments, got",
            "fallback=",
        ],
        "quote_grounding": ["source text", "occurrence", "source quote"],
        "rule_validation": [
            "rules[",
            "rules.",
            "rule must",
            "antecedent",
            "consequent",
        ],
    }.items():
        if any(t in text for t in terms):
            labels.append(label)
    if (
        "argument" in text
        and ("expected " in text or "must be " in text)
        and "got " in text
        and "argument_role_mismatch" not in labels
    ) or "expects type" in text:
        labels.append("argument_type_mismatch")
    return labels or ["other_validation"]


def total(values):
    values = list(values)
    return None if None in values else sum(values)


def costs(calls):
    calls = list(calls)
    result = {
        phase + "_calls": sum(c["phase"] == phase for c in calls)
        for phase in ["route", "initial", "correction"]
    }
    result.update(
        total_calls=len(calls), client_seconds=sum(c["elapsed"] for c in calls)
    )
    for key, field in [
        ("prompt_tokens", "prompt_eval_count"),
        ("generated_tokens", "eval_count"),
        ("server_seconds", "total_duration"),
        ("prefill_seconds", "prompt_eval_duration"),
        ("decode_seconds", "eval_duration"),
    ]:
        value = total(c["response"].get(field) for c in calls)
        result[key] = value if key.endswith("tokens") or value is None else value / 1e9
    result["total_tokens"] = total(
        [result["prompt_tokens"], result["generated_tokens"]]
    )
    result["inference_seconds"] = total(
        [result["prefill_seconds"], result["decode_seconds"]]
    )
    return result


def counts(obj):
    return {
        k: len(obj[k])
        if isinstance(obj, dict) and isinstance(obj.get(k), list)
        else None
        for k in ["entities", "assertions"]
    }


def repeated(values):
    return len(values) - len(set(map(fingerprint, values)))


def describe(result, calls):
    events = result["validation"]
    final = result["accepted"]
    attempts = max(len(calls) - 2, 0)
    initial_ok = bool(events and events[0] == [])
    eligible = bool(events and events[0])
    accepted = final is not None
    check(
        (not attempts or eligible) and (not accepted or initial_ok or attempts),
        "Inconsistent attempts",
    )
    failed = [
        (calls[i + 1]["decoded"], errors) for i, errors in enumerate(events) if errors
    ]
    terminal = []
    if not accepted:
        if len(calls) == 1:
            terminal = ["routing_failure"]
        elif result["truncated"]:
            terminal = ["truncated_correction" if attempts else "initial_truncation"]
        elif len(events) < len(calls) - 1:
            terminal = ["malformed_correction" if attempts else "malformed_initial"]
        else:
            terminal = ["exhausted_budget", *categories(events[-1])]
    before = counts(calls[1]["decoded"] if len(calls) > 1 else None)
    after = counts(calls[-1]["decoded"] if len(calls) > 1 else None)
    validated = counts(final["extraction"] if accepted else None)
    repairs = [r["kind"] for r in final["provenance"]["repairs"]] if final else []
    loss = [
        k
        for k in before
        if accepted
        and attempts
        and None not in (before[k], after[k])
        and after[k] < before[k]
    ]
    return {
        "initial_accepted": initial_ok,
        "eligible": eligible,
        "rescued": accepted and attempts > 0,
        "accepted": accepted,
        "attempts": attempts,
        "terminal": terminal,
        "initial_categories": categories(events[0]) if eligible else [],
        "repeated_candidates": repeated([v for v, e in failed]),
        "repeated_findings": repeated([e for v, e in failed]),
        "original_raw": before,
        "last_raw": after,
        "accepted_counts": validated,
        "raw_reductions": loss,
        "repairs": repairs,
        "empty": accepted
        and not any(
            final["extraction"][k] for k in ("entities", "assertions", "rules")
        ),
        "no_standalone_assertions": accepted and not validated["assertions"],
        "cost": costs(calls),
        "correction_cost": costs(calls[2:]),
        "reconstructed_seconds": sum(c["elapsed"] for c in calls)
        + (
            result["parse_elapsed"]
            if result.get("prefix_verified")
            else max(0, result["parse_elapsed"] - sum(c["elapsed"] for c in calls[2:]))
        ),
    }


def table(out, name, rows, fields=None):
    with (out / (name + ".csv")).open("w", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def lines(out, name, rows):
    with (out / (name + ".jsonl")).open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def summarize(arm, docs):
    n = len(docs)

    def count(key):
        return sum(d[key] for d in docs)

    wins = count("rescued")
    rejected = n - count("initial_accepted")
    rescued_at = Counter(d["attempts"] for d in docs if d["rescued"])
    check(count("accepted") == n - rejected + wins and wins <= count("eligible"), arm)
    cost = {k: total(d["cost"][k] for d in docs) for k in docs[0]["cost"]}
    extra = {k: total(d["correction_cost"][k] for d in docs) for k in cost}
    return dict(
        arm=arm,
        budget=BUDGETS[arm],
        documents=n,
        initial_accepted=n - rejected,
        initial_rejected=rejected,
        eligible=count("eligible"),
        rescued=wins,
        accepted=count("accepted"),
        unresolved=n - count("accepted"),
        acceptance_pct=ratio(count("accepted"), n, 100),
        gain_pp=ratio(wins, n, 100),
        recovery_rejected=ratio(wins, rejected),
        recovery_eligible=ratio(wins, count("eligible")),
        **{f"rescued_at_{i}": rescued_at[i] for i in range(1, 5)},
        attempts_per_doc=ratio(count("attempts"), n),
        attempts_per_rescued_doc=ratio(sum(i * v for i, v in rescued_at.items()), wins),
        correction_calls_per_rescue=ratio(count("attempts"), wins),
        repeated_candidates=count("repeated_candidates"),
        repeated_findings=count("repeated_findings"),
        content_dropped=sum("content_dropped" in d["repairs"] for d in docs),
        reduced_assertions=sum("assertions" in d["raw_reductions"] for d in docs),
        reduced_entities=sum("entities" in d["raw_reductions"] for d in docs),
        any_reduction=sum(bool(d["raw_reductions"]) for d in docs),
        empty=count("empty"),
        no_assertions=count("no_standalone_assertions"),
        tokens_per_rescue=ratio(extra["total_tokens"], wins),
        inference_seconds_per_rescue=ratio(extra["inference_seconds"], wins),
        **cost,
        reconstructed_seconds=count("reconstructed_seconds"),
    )


def merge(rows, out, wall, live=True):
    docs = []
    records = []
    initial = []
    corrections = []
    physical = []
    paired = []
    seen = set()
    expected = {out / f"gpu-{i%2}" / f"{i:03}" / "complete" for i in range(len(rows))}
    check(set(out.glob("gpu-*/*/complete")) <= expected, "Invalid shard")
    for i, row in enumerate(rows):
        folder = out / f"gpu-{i%2}" / f"{i:03}"
        key = {"document_id": row["document_id"], "line": i + 1, "gpu": i % 2}
        journal = {p.name: read(p) for p in sorted(folder.glob("B*-*.json"))}
        for c in journal.values():
            check(
                c["response_sha256"] == fingerprint(c["response"]), "Response mismatch"
            )
            physical.append(c)
        if not (folder / "complete").exists():
            continue
        check(key["document_id"] not in seen, "Duplicate document")
        seen.add(key["document_id"])
        arms = {}
        used = set()
        outcomes = {}
        for arm in BUDGETS:
            r = read(folder / (arm + ".result"))
            calls = [journal[name] for name in r["calls"]]
            used.update(r["calls"])
            check(
                r["arm"] == arm
                and len(calls) <= 2 + BUDGETS[arm]
                and r["calls"][:2] == (arms["B0"]["calls"] if arms else r["calls"]),
                "Unexpected trajectory",
            )
            check(
                not r["accepted"]
                or r["accepted"]["document"]["document_id"] == row["document_id"],
                "Wrong output",
            )
            arms[arm] = r
            d = key | {"arm": arm} | describe(r, calls)
            outcomes[arm] = d
            docs.append(d)
            records.append(key | r)
        check(used == set(journal), "Unaccounted physical call")
        base = arms["B0"]
        diff = folder / "request_difference.json"
        initial.append(
            key
            | {
                "document": row,
                "context": row.get("context", ""),
                "route": base["route"],
                "raw_counts": counts(journal[base["calls"][1]]["decoded"])
                if len(base["calls"]) == 2
                else None,
                "same_initial_extraction": (
                    base["accepted"]["extraction"]
                    == arms["B1"]["accepted"]["extraction"]
                )
                if base["accepted"]
                and not outcomes["B1"]["attempts"]
                and arms["B1"]["accepted"]
                else None,
                "calls": [journal[k] for k in base["calls"]],
                "engineering": base["validation"][:1],
                "upstream": arms["B1"]["validation"][:1],
                "engineering_error": base["error"],
                "upstream_request_delta": read(diff) if diff.exists() else None,
            }
        )
        for name, c in journal.items():
            if c["phase"] != "correction":
                continue
            r = arms[name.split("-")[0]]
            attempt = c["attempt"]
            corrections.append(
                key
                | {
                    "lane": r["arm"],
                    "call": name,
                    "used_by": [a for a, s in arms.items() if name in s["calls"]],
                    "input_errors": r["validation"][attempt - 1],
                    "validation": r["validation"][attempt]
                    if attempt < len(r["validation"])
                    else None,
                    "raw_counts": counts(c["decoded"]),
                    "failure_categories": (
                        categories(r["validation"][attempt])
                        if r["validation"][attempt]
                        else []
                    )
                    if attempt < len(r["validation"])
                    else outcomes[r["arm"]]["terminal"],
                    "terminal_error": r["error"] if name == r["calls"][-1] else None,
                }
                | c
            )
        u, e = outcomes["B1"], outcomes["B2"]
        paired.append(
            key
            | dict(
                exact_initial_request=not diff.exists(),
                same_initial_acceptance=u["initial_accepted"] == e["initial_accepted"],
                upstream_eligible=u["eligible"],
                engineering_eligible=e["eligible"],
                both_eligible=u["eligible"] and e["eligible"],
                **{a: d["rescued"] for a, d in outcomes.items()},
            )
        )
    complete = len(seen) == len(rows)
    if live:
        check(len(rows) == 100, "Incomplete source population")
    for name, values in [
        ("initial_extractions", initial),
        ("correction_attempts", corrections),
        ("per_document_results", docs),
        ("accepted_results", [r for r in records if r["accepted"]]),
        ("rejected_results", [r for r in records if not r["accepted"]]),
        ("content_loss_report", [d for d in docs if d["rescued"]]),
    ]:
        lines(out, name, values)
    summary = {
        "complete": complete,
        "documents": len(seen),
        "wall_seconds": wall,
        "physical": costs(physical),
        "mocked": not live,
    }
    if docs:
        by_arm = {a: [d for d in docs if d["arm"] == a] for a in BUDGETS}
        for group in by_arm.values():
            check(
                len(group) == len(seen) and {d["document_id"] for d in group} == seen,
                "Missing arm records",
            )
        totals = {a: summarize(a, group) for a, group in by_arm.items()}
        for arm, t in totals.items():
            prev = totals[{"B3": "B2", "B4": "B3", "B5": "B4"}.get(arm, "B0")]
            delta = t["rescued"] - prev["rescued"]
            t["marginal_rescues"] = delta
            for k in ["total_tokens", "inference_seconds", "total_calls"]:
                diff = t[k] - prev[k] if None not in (t[k], prev[k]) else None
                t["additional_" + k] = diff
                t[k + "_per_marginal_rescue"] = (
                    ratio(diff, delta) if delta > 0 else None
                )
        matched = [p for p in paired if p["both_eligible"]]
        summary.update(
            arms=totals,
            common_eligible=len(matched),
            paired_rescues={a: sum(p[a] for p in matched) for a in BUDGETS},
            paired_one_call=dict(
                Counter(f"upstream={p['B1']},engineering={p['B2']}" for p in matched)
            ),
            initial_disagreements=sum(not p["same_initial_acceptance"] for p in paired),
            initial_request_deltas=sum(not p["exact_initial_request"] for p in paired),
            repairs={
                a: dict(Counter(chain.from_iterable(d["repairs"] for d in group)))
                for a, group in by_arm.items()
            },
        )
        table(out, "budget_comparison", list(totals.values()))
        table(out, "paired_comparison", paired)
        table(
            out,
            "token_and_timing_summary",
            [
                dict(
                    arm=a,
                    **{k: t[k] for k in summary["physical"]},
                    elapsed_seconds=t["reconstructed_seconds"],
                )
                for a, t in totals.items()
            ]
            + [dict(arm="physical", **summary["physical"], elapsed_seconds=wall)],
        )
        table(
            out,
            "failure_categories",
            [
                {"arm": a, "stage": stage, "category": k, "documents": v}
                for a, group in by_arm.items()
                for stage in ("initial_categories", "terminal")
                for k, v in Counter(
                    chain.from_iterable(d[stage] for d in group)
                ).items()
            ],
            ["arm", "stage", "category", "documents"],
        )
    write(out / "experiment_summary.json", summary)
    with (out / "experiment_summary.md").open("w") as f:
        print(
            "# Structural evaluation",
            "complete" if complete else "partial",
            len(seen),
            "documents\n",
            file=f,
        )
        print(
            "Structural acceptance does not establish semantic correctness. Missing metrics are null or blank. Arm costs include shared prefixes. Physical totals count each generation once.\n",
            file=f,
        )
        for a, t in summary.get("arms", {}).items():
            print(
                f"- {a} accepted {t['accepted']}/{len(seen)}, rescued {t['rescued']}, marginal {t['marginal_rescues']}, calls {t['total_calls']}, tokens {t['total_tokens']}",
                file=f,
            )
    return summary


def checksums(out):
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files)
    )
