"""Summarize both arms and preserve pairing across genres and source groups."""

from collections import Counter, defaultdict

import numpy as np
from common import check, fingerprint, write
from research_v2.journal import open_record
from research_v2.report import billed, paired, stats, summarize, table

from metrics import ratio, total

from .paired import ARMS, address, alias, indices, register, verify


def sign_test(differences):
    """Exact two-sided conditional distribution from whole-group sign flips."""
    counts = Counter({0: 1})
    for n in differences:
        if n:
            new: Counter = Counter()
            for s, v in counts.items():
                new[s + n] += v
                new[s - n] += v
            counts = new
    observed = abs(sum(differences))
    return sum(v for s, v in counts.items() if abs(s) >= observed) / sum(
        counts.values()
    )


def inference(rows, seed=6190322, reps=20000):
    groups: dict = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["genre"]][row["family"]].append(row)
    keys: tuple[str, ...] = ("gain", "calls_saved", "tokens_saved", "seconds_saved")
    keys = tuple(k for k in keys if all(r[k] is not None for r in rows))
    rng = np.random.default_rng(seed)
    sampled = np.zeros((reps, len(keys)))
    diffs = []
    for families in groups.values():
        sums = []
        for family in families.values():
            values = [sum(r[k] for r in family) for k in keys]
            sums.append([len(family), *values])
            diffs.append(values[0])
        n = len(sums)
        draws = rng.multinomial(n, [1 / n] * n, size=reps) @ np.array(sums)
        sampled += draws[:, 1:] / draws[:, 0:1] / len(groups)
    bounds = np.quantile(sampled, [0.025, 0.975], axis=0)
    return {
        "families": len(diffs),
        "p_cluster": sign_test(diffs),
        "seed": seed,
        "reps": reps,
        "intervals": {k: bounds[:, i].tolist() for i, k in enumerate(keys)},
        "degenerate": [k for i, k in enumerate(keys) if bounds[0, i] == bounds[1, i]],
    }


def flags(events):
    if not events:
        return {}

    def signature(p):
        out: dict = defaultdict(list)
        for item in p["assertions"] if isinstance(p.get("assertions"), list) else []:
            if isinstance(item, dict):
                for k in [
                    "predicate",
                    "relation",
                    "arguments",
                    "evidence",
                    "polarity",
                    "modality",
                    "factuality",
                ]:
                    out[k].append(fingerprint(item.get(k)))
        return {k: sorted(v) for k, v in out.items()}

    first, last = events[0]["raw"], events[-1]["raw"]
    x, y = signature(first), signature(last)
    return {k: int(x.get(k) != y.get(k)) for k in sorted(x.keys() | y.keys())}


def logical(folder, result):
    entry = summarize(result, folder)
    actions = [a for e in result["events"] for a in e["actions"]]
    effective = [
        (e["attempt"], a["matched_attempt"])
        for e in result["events"]
        for a in e["actions"]
        if a["strategy"] == "repeat"
    ]
    receipts = [open_record(folder / c["receipt"]) for c in result["calls"]]
    for key in ("prompt_tokens", "generated_tokens"):
        entry["correction_" + key] = total(billed(c)[key] for c in receipts[2:])
    entry["changed"] = flags(result["events"])
    entry["simultaneous_features"] = sorted({a["strategy"] for a in actions})
    entry["repeat_type"] = ["adjacent" if i - j == 1 else "cycle" for i, j in effective]
    entry["correction_receipts"] = [x["receipt"] for x in result["calls"][2:]]
    return entry


def collect(out, definition, rows, docs):
    register()
    records = {}
    windows: dict = {0: [], 1: []}
    for i in indices(docs, definition["scope"]):
        row = rows[i]
        folder, stamp = address(out, definition, i, row)
        if not (folder / "complete").exists():
            continue
        check(
            open_record(folder / "complete") == verify(folder, stamp, row),
            "Invalid completion marker",
        )
        paths = {}
        names = [arm if n == 3 else alias(arm, n) for n in (3, 1, 2) for arm in ARMS]
        entries = {}
        for name in names:
            r = open_record(folder / (name + ".result"))
            entries[name] = logical(folder, r)
            if name in ARMS:
                for c in r["calls"]:
                    paths[c["receipt"]] = open_record(folder / c["receipt"])
        check(set(paths) == {p.name for p in folder.glob("*.json")}, "Orphan receipt")
        check(
            entries[ARMS[0]]["initially_accepted"]
            == entries[ARMS[1]]["initially_accepted"],
            "Initial status mismatch",
        )
        for c in paths.values():
            windows[i % 2].append((c["started"], c["ended"]))
        records[i] = (entries, [billed(v) for v in paths.values()])
    return records, windows


def summary(name, records):
    s = stats(name, records)
    for k in ("prompt_tokens", "generated_tokens"):
        s["correction_" + k] = total(r["correction_" + k] for r in records)
    for k in ("correction_total_tokens", "correction_calls", "total_tokens"):
        s[k + "_per_sentence"] = ratio(s[k], len(records))
    s["rescue_all_rejected"] = ratio(s["rescued"], s["initially_rejected"])
    s["failures"] = Counter(r["terminal"] for r in records if not r["accepted"])
    s["depth"] = Counter(r["correction_calls"] for r in records if r["rescued"])
    s["correction_tokens_per_rejected"] = (
        ratio(s["correction_total_tokens"], s["initially_rejected"])
        if s["correction_total_tokens"] is not None
        else None
    )
    s["activations"] = Counter("+".join(r["simultaneous_features"]) for r in records)
    s["repeat_types"] = Counter(k for r in records for k in r["repeat_type"])
    s["flags_on_rescues"] = Counter(
        k for r in records if r["rescued"] for k, v in r["changed"].items() if v
    )
    for key in ("assertions", "entities", "rules"):
        s[key + "_reduced"] = sum(
            r["rescued"] and key in r["content_loss"] for r in records
        )
    return s


def export(out, records, docs, mode, full):
    ordered = sorted(records)
    if full:
        check(ordered == list(range(len(docs))), "Missing outcomes")
    outcomes = [r for i in ordered for r in records[i][0].values()]
    physical = [r for i in ordered for r in records[i][1]]
    primary = [x for x in outcomes if x["configuration"] in ARMS]
    secondary = [x for x in outcomes if x["configuration"] not in ARMS]
    check(
        len(primary) == 2 * len(records)
        and len(secondary) == 4 * len(records)
        and len({(r["document_id"], r["configuration"]) for r in outcomes})
        == len(outcomes),
        "Pair coverage",
    )
    table(out / "primary.csv", primary)
    table(out / "prefixes.csv", secondary)
    results = {
        "mode": mode,
        "full": full,
        "physical": {k: total(c[k] for c in physical) for k in physical[0]},
        "views": {},
    }
    groups = results["views"]
    for name in records[ordered[0]][0]:
        groups[name] = summary(name, [records[i][0][name] for i in ordered])
    logical_calls = sum(groups[k]["total_calls"] for k in ARMS)
    results["shared_calls"] = logical_calls - len(physical)
    check(
        results["shared_calls"] == sum(groups[k]["shared_calls"] for k in ARMS),
        "Physical accounting",
    )
    results["shared_corrections"] = (
        sum(groups[k]["correction_calls"] for k in ARMS)
        - results["physical"]["correction_calls"]
    )
    results["independent_corrections"] = (
        results["physical"]["correction_calls"] - results["shared_corrections"]
    )

    def savings(a, b, k):
        return a[k] - b[k] if a[k] is not None and b[k] is not None else None

    pairs = []
    for i in ordered:
        a, b = (records[i][0][k] for k in ARMS)
        pairs.append(
            {
                "id": a["document_id"],
                "genre": docs[i]["genre"],
                "family": docs[i]["family"],
                "gain": int(b["accepted"]) - int(a["accepted"]),
                "calls_saved": a["correction_calls"] - b["correction_calls"],
                "tokens_saved": savings(a, b, "correction_total_tokens"),
                "seconds_saved": savings(a, b, "inference_seconds"),
                "transition": a["terminal"] + " -> " + b["terminal"],
                "changed_acceptance": a["accepted"]
                and b["accepted"]
                and a["accepted_hash"] != b["accepted_hash"],
            }
        )
    table(out / "pairs.csv", pairs)
    stop_review = []
    for i in ordered:
        a, b = (records[i][0][k] for k in ARMS)
        if b["stopped"]:
            n = b["correction_calls"]
            same = b["correction_receipts"] == a["correction_receipts"][:n]
            stop_review.append(
                {
                    "id": a["document_id"],
                    "depth": n,
                    "matched_prefix": same,
                    "c2_followup": a["correction_calls"] - n if same else None,
                    "c2_passed": a["accepted"],
                }
            )
    table(out / "early_stops.csv", stop_review)
    results["repeat_matched_continuations"] = sum(
        x["matched_prefix"] for x in stop_review
    )
    results["matched_stops_with_c2_recovery"] = sum(
        x["matched_prefix"] and x["c2_passed"] for x in stop_review
    )
    results["transitions"] = Counter(x["transition"] for x in pairs)
    results["genres"] = {
        g: {
            k: summary(k, [records[i][0][k] for i in ordered if docs[i]["genre"] == g])
            for k in ARMS
        }
        for g in sorted({x["genre"] for x in pairs})
    }
    if full:
        results["comparison"] = inference(pairs)
        results["independence_sensitivity"] = {}
        for n in (3, 1, 2):
            x, y = (
                [
                    records[i][0][arm if n == 3 else alias(arm, n)]["accepted"]
                    for i in ordered
                ]
                for arm in ARMS
            )
            results["independence_sensitivity"][n] = paired(x, y, 1)
        results["savings"] = {
            k: total(x[k] for x in pairs)
            for k in ["calls_saved", "tokens_saved", "seconds_saved"]
        }
        results["mean_savings"] = {
            k: ratio(v, len(pairs)) for k, v in results["savings"].items()
        }
        results["acceptance_delta_pp"] = results["independence_sensitivity"][3][
            "delta_pp"
        ]
        if mode == "gpu":
            comparison(out, results)
    write(out / "summary.json", results)


def comparison(out, r):
    p = r["independence_sensitivity"][3]
    x, y = (r["views"][k] for k in ARMS)
    diff = r["savings"]
    direction = (
        "higher" if p["delta_pp"] > 0 else "lower" if p["delta_pp"] < 0 else "equal"
    )
    text = f"""# Structural results for the frozen comparison

| Measure | Development (100) | Held out (550) |
|---|---:|---:|
| Initial acceptance | 35% | {x['initially_accepted']/550:.2%} |
| C2 acceptance | 66% | {x['acceptance']:.2%} |
| B5 acceptance | 70% | {y['acceptance']:.2%} |
| B5 minus C2 | +4 pp | {p['delta_pp']:+.2f} pp |
| Gross gains / regressions | 5 / 1 | {p['improved']} / {p['regressed']} |
| C2 / B5 rescues | 31 / 35 | {x['rescued']} / {y['rescued']} |
| Correction calls saved | 36 | {diff['calls_saved']} |
| Correction tokens saved | 437764 | {diff['tokens_saved']} |
| Accepted raw reductions | 6 / 6 | {x['accepted_reduction']} / {y['accepted_reduction']} |

B5 acceptance was {direction} relative to C2. The difference in measured gains between held-out and development sets is {p['delta_pp']-4:+.2f} percentage points. This is a descriptive comparison across differently sampled sources.

Family sign-flip p = {r['comparison']['p_cluster']}. Intervals for paired acceptance fractions and per-sentence savings are in summary.json. Development results are descriptive and separate. Positive changes denote improved structural acceptance or lower cost. Meaning preservation remains unknown.

Development C2 and B5 failures by quote, type, role, reference, arity, empty and unsupported were 12/7/5/4/3/2/1 and 10/9/2/4/2/2/1. Held-out diagnostic labels can overlap.

C2 failures {dict(x['failures'])}

B5 failures {dict(y['failures'])}
"""
    (out / "comparison.md").write_text(text)
