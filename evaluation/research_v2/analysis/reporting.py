"""Assemble the run-specific interpretation and a separate private evidence index."""

from collections import Counter
from html import escape
from pathlib import Path

from common import read

from .evidence import EXPERIMENTS, LABELS


def md_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, r)) + " |"
        for r in [headers, ["---"] * len(headers), *rows]
    )


def private_cases(out, pairs, failed, wide):
    source = read(out / "trajectories.json")
    lines = [
        "# Private case index",
        "Contains source data and configuration identities. Keep outside evaluator materials.",
        "## Outcome changes versus C2",
    ]
    for k in EXPERIMENTS:
        lines.append("### " + k + " · " + LABELS[k])
        for label in ["experiment_only", "baseline_only", "changed_uncertain"]:
            names = [
                r["id"]
                for r in pairs
                if r["left"] == "C2" and r["right"] == k and r["class"] == label
            ]
            lines.append(
                f"- {label} ({len(names)}) " + ", ".join(f"`{x}`" for x in names)
            )
    lines.extend(
        [
            "## Changes, activations and failures",
            "Each path starts with extraction at depth 0. Counts show top-level assertions, entities and rules. Actions belong to the current failed candidate. Prompt and response identifiers are abbreviated here. The complete messages, hashes, sources and candidates are in trajectories.json, indexed by document, arm and receipt. Cost changes are relative to C2, with positive values denoting extra effort. Secondary flags refer to raw fields before normalization.",
        ]
    )
    for w in wide:
        did = w["id"]
        if did not in source:
            continue
        case = source[did]
        rows = []
        lines.extend(
            ["### " + did, "> " + escape(case["source"]).replace("\n", "\n> ")]
        )
        problem = next((f for f in failed if f["id"] == did), None)
        if problem:
            lines.append(
                f"B5 ended by {problem['termination']}. First error **{problem['primary']}**. Other raw flags {', '.join(problem['secondary']) or 'none'}. Possible mechanism — {problem['cause_hypothesis']}. Follow-up — {problem['future_check']}."
            )
        for k in ("C2", "B1", "B2", "B3", "B4", "B5"):
            arm = case["arms"][k]
            s = arm["summary"]
            rows.append(
                [
                    k,
                    " → ".join(e["category"] for e in arm["trajectory"]),
                    s["correction_calls"] - w["C2_correction_calls"],
                    s["tokens"] - w["C2_tokens"],
                    ", ".join(s["flags"]) or "—",
                ]
            )
        lines.append(
            md_table(["Arm", "Sequence", "Δ calls", "Δ tokens", "Raw changes"], rows)
        )
        detail = []
        for k in ("C2", "B3", "B4", "B5"):
            for x in case["arms"][k]["trajectory"]:
                counts = "/".join(
                    str(len(x["raw"][f])) for f in ("assertions", "entities", "rules")
                )
                actions = ", ".join(a["strategy"] for a in x["actions"])
                err = (
                    escape(" / ".join(x["errors"]))
                    .replace("|", "&#124;")
                    .replace("\n", " ")
                )
                detail.append(
                    [
                        k,
                        x["attempt"],
                        counts,
                        actions or "—",
                        x["prompt"][:10],
                        x["response"][:10],
                        err or "pass",
                    ]
                )
        lines.append(
            md_table(
                [
                    "Arm",
                    "Depth",
                    "A/E/R",
                    "Actions",
                    "Prompt",
                    "Response",
                    "Diagnostics",
                ],
                detail,
            )
        )
    (out / "casebook.md").write_text("\n\n".join(lines) + "\n")


def report(out, arms, stats, wide, pairs, failed, extra, depth):
    src = Path(__file__).parent
    result = (src / "findings.md").read_text()
    benchmark = md_table(
        [
            "Arm",
            "Pass",
            "Fail",
            "Rescued / 65",
            "Corrections",
            "All calls",
            "Input",
            "Output",
            "Correction tokens",
            "All tokens",
            "Inference s",
        ],
        [
            [
                x["arm"] + " " + LABELS[x["arm"]],
                x["accepted"],
                x["rejected"],
                f'{x["rescued"]} ({x["rescue_rate"]:.1%})',
                x["correction_calls"],
                x["calls"],
                *[
                    f"{x[k]:,}"
                    for k in ("input", "output", "correction_tokens", "tokens")
                ],
                f'{x["seconds"]:,.1f}',
            ]
            for x in arms
        ],
    )
    contrasts = md_table(
        [
            "vs C2",
            "Both",
            "Gained",
            "Lost",
            "Neither",
            "Δ pp",
            "Simultaneous interval (pp)",
            "Exact p",
            "Holm p",
            "Saved calls",
            "Saved tokens",
            "Saved seconds",
        ],
        [
            [
                r["arm"],
                *[r[k] for k in ("both", "gained", "lost", "neither", "delta_pp")],
                f'{r["ci_low"]:.2f} to {r["ci_high"]:.2f}',
                r["p_exact"],
                r["p_holm"],
                r["calls_saved"],
                f'{r["tokens_saved"]:,}',
                f'{r["seconds_saved"]:.2f}',
            ]
            for r in stats[:5]
        ],
    )
    budgets = md_table(
        ["Configuration", "No correction", "One", "Two", "Three"],
        [
            [
                k + " " + v,
                *[
                    next(
                        (
                            x["cumulative"]
                            for x in depth
                            if x["arm"] == k and x["depth"] == j
                        ),
                        "—",
                    )
                    for j in range(4)
                ],
            ]
            for k, v in LABELS.items()
        ],
    )
    patterns = Counter(tuple(w["gain_overlap"]) for w in wide if w["gain_overlap"])
    memberships = md_table(
        ["Gain over C2 in exactly these arms", "Documents"],
        [[", ".join(k), n] for k, n in sorted(patterns.items())],
    )
    previous = extra["historical_check"]
    old = "Prior archive unavailable. No cross-run comparison made."
    if "same_answer" in previous:
        old = f"""For methodological verification only, the authenticated earlier run matched {previous['same_request']} of {previous['compared']} baseline requests and {previous['same_answer']} response texts. Its repeat simulation predicted {previous['calls_avoided']} fewer calls and {previous['tokens_avoided']:,} fewer tokens. All {previous['same_stop']} stopping lengths matched. The current within-run pairing explicitly shared requests. Cross-run text agreement does not ensure future determinism."""
    for token, value in {
        "benchmark": benchmark,
        "paired": contrasts,
        "budgets": budgets,
        "membership": memberships,
        "history": old,
    }.items():
        result = result.replace("{{" + token + "}}", value)
    (out / "report.md").write_text(result)
    for name in ["mentor.md", "briefing.md", "compliance.md", "claims.md"]:
        (out / name).write_bytes((src / name).read_bytes())
    private_cases(out, pairs, failed, wide)
