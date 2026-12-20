"""Reconstruct paired structural outcomes and simulate stopping on observed prefixes."""

import csv
import json
from collections import Counter
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
from archive import ARMS, BUDGET, REPORT, RESULT, folder, fp, require, save, sha, verify
from scipy.stats import beta, binomtest

NAMES = [
    "Shared extraction",
    "Upstream single correction",
    "Engineering single correction",
    "Engineering two corrections",
    "Engineering three corrections",
    "Engineering four corrections",
]
POLICIES = [
    "Production cap",
    "Cap at one",
    "Cap at two",
    "Cap at three",
    "Adjacent candidate",
    "Two adjacent repeat events",
    "Adjacent candidate and errors",
    "Any prior candidate",
    "Adjacent diagnostics (exploratory)",
]


def table(name, rows):
    with (REPORT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(pairs):
    """Exact conditional test and conservative paired difference interval."""
    counts = Counter(pairs)
    n = sum(counts.values())
    if not n:
        return {"n": 0}
    b, c = counts[True, False], counts[False, True]
    m = b + c

    def bound(x, t):
        return (
            float(beta.ppf(0.0125, x, t - x + 1)) if x else 0.0,
            float(beta.ppf(0.9875, x + 1, t - x)) if x < t else 1.0,
        )

    ends = [100 * q * (2 * p - 1) for q in bound(m, n) for p in bound(c, m)]
    return {
        "n": n,
        "both": counts[True, True],
        "left_only": b,
        "right_only": c,
        "neither": counts[False, False],
        "delta_pp": 100 * (c - b) / n,
        "ci95_pp": [min(ends), max(ends)],
        "discordant_odds": c / b if b else None,
        "p": binomtest(c, m).pvalue if m else 1.0,
    }


def costs(calls):
    x = y = t = 0
    for call in calls:
        r = call["response"]
        x += r["prompt_eval_count"]
        y += r["eval_count"]
        t += r["eval_duration"] + r["prompt_eval_duration"]
    return x, y, t


def load():
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = verify()
    documents = []
    trace = []
    with ZipFile(RESULT) as z:

        def get(name):
            return json.loads(z.read(name))

        model = get("model_manifest.json")
        require(
            model["model"] == "qwen3:8b"
            and model["runtime"] == "0.40.21"
            and model["digest"]
            == "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41",
            "model",
        )
        require(
            get("configuration.json")["semantic_checker"] is False
            and len(model["placement"]) == 2
            and all(
                m["details"]["quantization_level"] == "Q4_K_M"
                and m["size_vram"] == m["size"]
                and m["context_length"] == 32768
                for m in model["placement"]
            ),
            "placement",
        )
        require(get("environment.json")["gpus"].count("Tesla T4") == 2, "hardware")
        records = [
            json.loads(s) for s in z.read("per_document_results.jsonl").splitlines()
        ]
        lookup = {(d["document_id"], d["arm"]): d for d in records}
        require(len(lookup) == len(records) == 600, "inventory")
        for i, row in enumerate(rows):
            path = folder(i)
            did = row["document_id"]
            results = {a: get(path + a + ".result") for a in ARMS}
            u, e = results["B1"], results["B5"]
            initial = ["B5-0.json", "B5-1.json"]
            require(
                u["calls"][:2] == initial == e["calls"][:2]
                and u["calls"][2:] == (["B1-2.json"] if u["validation"][0] else []),
                did,
            )
            names = e["calls"] + u["calls"][2:]
            require(
                len(set(names)) == len(names)
                and set(names)
                == {
                    n[len(path) :]
                    for n in z.namelist()
                    if n.startswith(path + "B") and n.endswith(".json")
                },
                did,
            )
            calls = {n: get(path + n) for n in names}
            drift = get(path + "request_difference.json")
            phys = calls[initial[1]]
            left, right = deepcopy(drift["actual"]), deepcopy(phys["request"])
            require(
                drift["saved"] == initial[1]
                and drift["expected"] == phys["identity"]
                and drift["actual_schema_sha256"] == fp(left["format"])
                and drift["actual_identity"]
                == fp([model["digest"], model["runtime"], left]),
                did,
            )
            desc = [
                v["format"]["$defs"]["SourceQuote"].pop("description")
                for v in (left, right)
            ]
            require(left == right and desc[0] != desc[1], did)
            for a, r in results.items():
                d = lookup[did, a]
                if a != "B1":
                    require(
                        r["prefix_verified"]
                        and r["calls"] == e["calls"][: 2 + BUDGET[a]]
                        and r["validation"] == e["validation"][: 1 + BUDGET[a]],
                        did,
                    )
                require(
                    r["route"] == calls[initial[0]]["decoded"]
                    and bool(r["validation"][0]) == bool(e["validation"][0]),
                    did,
                )
                require(
                    len(r["validation"]) == len(r["calls"]) - 1
                    and (r["accepted"] is not None)
                    == (not r["validation"][-1])
                    == d["accepted"]
                    and all(r["validation"][:-1]),
                    did,
                )
                require(
                    d["attempts"] == len(r["calls"]) - 2
                    and d["gpu"] == i % 2
                    and d["line"] == i + 1,
                    did,
                )
                if r["accepted"]:
                    require(r["accepted"]["document"] == dict(row, context=""), did)
                    if not e["validation"][0]:
                        require(
                            r["accepted"]["extraction"] == e["accepted"]["extraction"],
                            did,
                        )
                else:
                    require(r["error"] and not r["truncated"], did)
            for n, c in calls.items():
                req, response = c["request"], c["response"]
                require(
                    req["model"] == response["model"] == model["model"]
                    and req["think"] is False
                    and req["options"]
                    == {"num_ctx": 32768, "num_predict": 10000, "temperature": 0.0},
                    did,
                )
                require(
                    fp([model["digest"], model["runtime"], req]) == c["identity"]
                    and fp(response) == c["response_sha256"]
                    and sha(req["prompt"].encode()) == c["prompt_sha256"]
                    and fp(req["format"]) == c["schema_sha256"],
                    did,
                )
                require(
                    json.loads(response["response"]) == c["decoded"]
                    and response["done_reason"] == "stop",
                    did,
                )
                if n not in initial:
                    lane = results[n[:2]]
                    idx = lane["calls"].index(n)
                    errors = lane["validation"][idx - 2]
                    prev = calls[lane["calls"][idx - 1]]["decoded"]
                    require(
                        req["prompt"].startswith(
                            phys["request"]["prompt"] + "\n\n## VALIDATION CORRECTION"
                        )
                        and req["prompt"].endswith(
                            "Validation errors:\n"
                            + "\n".join(errors)
                            + "\n\nPrevious JSON:\n"
                            + json.dumps(prev, ensure_ascii=False, indent=2)
                        ),
                        did,
                    )
                    require(
                        req["format"]
                        == (drift["actual"] if n.startswith("B1") else phys["request"])[
                            "format"
                        ],
                        did,
                    )
                trace.append(
                    {
                        "line": i + 1,
                        "document_id": did,
                        "receipt": path + n,
                        "phase": c["phase"],
                        "identity": c["identity"],
                        "response": c["response_sha256"],
                        "raw_text": sha(response["response"].encode()),
                        "prompt": c["prompt_sha256"],
                        "schema": c["schema_sha256"],
                        "candidate": fp(c["decoded"]),
                        "upstream_virtual": (
                            drift["actual_identity"] if n == initial[1] else ""
                        ),
                        "upstream_virtual_schema": (
                            drift["actual_schema_sha256"] if n == initial[1] else ""
                        ),
                        "discourse": e["route"]["run_discourse"],
                        "initial_pass": not e["validation"][0],
                    }
                )
            documents.append(
                {
                    "row": row,
                    "index": i,
                    "genre": did.split("-")[0],
                    "arms": results,
                    "calls": calls,
                }
            )
        require(len(trace) == 441, "physical count")
        samples = list(csv.DictReader(z.read("gpu_samples.csv").decode().splitlines()))
        devices: set[str] = set()
        hardware = get("gpu_evidence.json")
        require([e["gpu"] for e in hardware] == [0, 1], "device inventory")
        for evidence in hardware:
            gpu = evidence["gpu"]
            windows = [
                (c["started"], c["ended"])
                for d in documents[gpu::2]
                for c in d["calls"].values()
            ]
            active = []
            for s in samples:
                t = float(s["epoch"])
                if (
                    int(s["gpu"]) == gpu
                    and int(s["utilization_pct"]) > 0
                    and any(a <= t <= b for a, b in windows)
                ):
                    active.append(s)
            devices.update(s["uuid"] for s in active)
            require(
                len(active) == evidence["active_samples"]
                and active[0] == evidence["first"]
                and max(int(s["utilization_pct"]) for s in active)
                == evidence["peak_pct"],
                "accelerator activity",
            )
        require(len(devices) == 2, "accelerator identity")
        save(
            REPORT / "descriptions.json", {"upstream": desc[0], "engineering": desc[1]}
        )
        table("request_trace", trace)
        return documents


def steps(doc, a="B5"):
    r = doc["arms"][a]
    return [
        (doc["calls"][name], err)
        for name, err in zip(r["calls"][1:], r["validation"], strict=True)
    ]


def stop(seq, cap, policy):
    """Each item contains a receipt and either diagnostics, [] for success or None for a terminal error."""
    limit = min(cap, policy) if policy in (1, 2, 3) else cap
    seen = set()
    last = errors = None
    streak = 0
    for i, (call, err) in enumerate(seq):
        if err is None or call["decoded"] is None:
            return i, False, "terminal"
        if not err:
            return i, True, "accepted"
        value = fp(call["decoded"])
        repeated = value == last
        streak = streak + 1 if repeated else 0
        trigger = {
            4: repeated,
            5: streak >= 2,
            6: repeated and err == errors,
            7: value in seen,
            8: err == errors,
        }
        if trigger.get(policy):
            return i, False, "repeat"
        if i >= limit:
            return i, False, "cap"
        seen.add(value)
        last, errors = value, err
    raise ValueError("Unobserved suffix")


def simulate(docs):
    totals = []
    detail = []
    for cap in range(1, 5):
        plans = []
        for p, name in enumerate(POLICIES):
            saved = []
            base = []
            lost = []
            triggers = []
            used = accepted = rescues = 0
            durations = np.zeros((2, 2))
            for d in docs:
                path = steps(d)[: cap + 1]
                k, ok, why = stop(path, cap, p)
                calls = [x[0] for x in path]
                omitted = calls[k + 1 :]
                if why == "repeat" and omitted:
                    triggers.append(k)
                accepted += int(ok)
                rescues += int(ok and k > 0)
                used += k
                if path[-1][1] == [] and not ok:
                    lost.append(d["row"]["document_id"])
                saved.extend(omitted)
                base.extend(calls[1:])
                t = d["index"] % 2
                route = d["calls"]["B5-0.json"]
                durations[0, t] += sum(x["elapsed"] for x in [route, *calls])
                durations[1, t] += sum(x["elapsed"] for x in [route, *calls[: k + 1]])
                detail.append(
                    {
                        "budget": cap,
                        "policy": "P" + str(p),
                        "document_id": d["row"]["document_id"],
                        "stop": k,
                        "reason": why,
                        "avoided": len(omitted),
                        "lost": path[-1][1] == [] and not ok,
                    }
                )
            x, y, t_ns = costs(saved)
            bx, by, bt = costs(base)
            plans.append(
                {
                    "budget": cap,
                    "policy": "P" + str(p),
                    "name": name,
                    "accepted": accepted,
                    "rejected": len(docs) - accepted,
                    "rescues": rescues,
                    "calls": used,
                    "avoided": len(saved),
                    "prompt_saved": x,
                    "generated_saved": y,
                    "tokens_saved": x + y,
                    "token_pct": 100 * (x + y) / (bx + by),
                    "seconds_saved": t_ns / 1e9,
                    "inference_pct": 100 * t_ns / bt,
                    "estimated_parallel_seconds_saved": durations[0].max()
                    - durations[1].max(),
                    "lost_count": len(lost),
                    "lost_ids": "|".join(lost),
                    "first_effective_repeat": min(triggers, default=""),
                }
            )
        for r in plans:

            def dominates(q, r=r):
                return (
                    q["accepted"] >= r["accepted"]
                    and q["calls"] <= r["calls"]
                    and q["tokens_saved"] >= r["tokens_saved"]
                    and q["seconds_saved"] >= r["seconds_saved"]
                    and any(
                        q[k] != r[k]
                        for k in ("accepted", "calls", "tokens_saved", "seconds_saved")
                    )
                )

            r["dominated_by"] = "|".join(q["policy"] for q in plans if dominates(q))
        totals.extend(plans)
    table("stopping_policies", totals)
    table("stopping_decisions", detail)
    return totals


def benchmark(docs):
    def ok(d, a):
        return bool(d["arms"][a]["accepted"])

    eligible = [d for d in docs if not ok(d, "B0")]
    comparisons = {}
    for title, pop in [
        ("rescue_all", docs),
        ("rescue_eligible", eligible),
        ("acceptance_all", docs),
    ]:
        comparisons[title] = paired(
            [
                (
                    ok(d, "B1") and (title == "acceptance_all" or not ok(d, "B0")),
                    ok(d, "B2") and (title == "acceptance_all" or not ok(d, "B0")),
                )
                for d in pop
            ]
        )
    save(REPORT / "paired_statistics.json", comparisons)
    records = []
    for a, name in [*zip(ARMS, NAMES, strict=True), ("physical", "Physical execution")]:
        calls = [
            d["calls"][n]
            for d in docs
            for n in (d["calls"] if a == "physical" else d["arms"][a]["calls"])
        ]
        x, y, t = costs(calls)
        count = sum(ok(d, a) for d in docs) if a != "physical" else None
        records.append(
            {
                "arm": a,
                "name": name,
                "accepted": count,
                "rescued": (
                    count - (len(docs) - len(eligible)) if count is not None else None
                ),
                "eligible": len(eligible),
                "calls": len(calls),
                "correction_calls": sum(c["phase"] == "correction" for c in calls),
                "prompt_tokens": x,
                "output_tokens": y,
                "tokens": x + y,
                "inference_seconds": t / 1e9,
            }
        )
    table("structural", records)
    series = [steps(d) for d in eligible]
    stats = {
        "at_least_one_adjacent_repeat": sum(
            any(s[i][0]["decoded"] == s[i - 1][0]["decoded"] for i in range(1, len(s)))
            for s in series
        ),
        "identical_errors_including_initial": sum(
            all(e == s[0][1] for _, e in s) for s in series
        ),
        "identical_errors_corrections_only_unresolved": sum(
            bool(s[-1][1]) and all(e == s[1][1] for _, e in s[1:]) for s in series
        ),
        "adjacent_by_attempt": [
            sum(
                len(s) > k and s[k][0]["decoded"] == s[k - 1][0]["decoded"]
                for s in series
            )
            for k in range(1, 5)
        ],
    }
    print(records, comparisons, stats)
    save(REPORT / "repeats.json", stats)


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True, parents=True)
    population = load()
    benchmark(population)
    simulate(population)
