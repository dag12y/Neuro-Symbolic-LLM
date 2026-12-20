"""Build the private offline analysis tables and document-level execution example."""

import csv

from diagnostics import audit
from trajectories import REPORT, benchmark, load, simulate


def markdown(title, columns, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", ", ") for v in values) + " |\n"

    return (
        f"## {title}\n\n"
        + line(columns)
        + line(["---"] * len(columns))
        + "".join(line(r[k] for k in columns) for r in rows)
        + "\n"
    )


def write_report(docs, plans):
    report = """# Retrospective correction policies

Exploratory only. Each cap includes the shared extraction and observes the same engineering
trajectory until its first stopping event. No model was sampled. An accepted result or a
terminal decode or truncation failure always ends processing. The initial failed extraction
participates as observation zero. Equality is a hash of canonical decoded JSON including
array order, multiplicity, confidence and all content. Diagnostic equality uses the complete
ordered list. No future observation informs a decision.

P0 exhausts the applicable cap. P1, P2 and P3 further limit it to one, two or three.
P4 stops at one adjacent repeat. P5 requires two repeat events in a row (three identical
candidates). P6 requires both candidate and diagnostics to repeat adjacently. P7 stops at
any return to a seen candidate. P8 stops when diagnostics alone repeat adjacently, even
with changing content. P8 can discard partial progress.

Calls count executed corrections only. Savings omit strictly later calls and include
all unsuccessful attempts that had to be made to discover repetition in the cost.
Percentages use the corresponding production correction totals, excluding routing and initial
generation. Seconds are summed prompt and decode times. Estimated parallel savings use
the difference of the two maximum shard loads from observed client durations including
shared requests, with static assignment, unchanged latency and no upstream lane or setup.
These are approximations. No wall-clock improvement was measured. Dominance requires at
least as many acceptances, no more calls, tokens or summed time and at least one strict
improvement within cap. Exact splits, times and lost source IDs are in stopping_policies.csv.
See stopping_decisions.csv for all observed stopping points and losses.

"""
    for cap in range(1, 5):
        block = []
        for plan in plans:
            if plan["budget"] != cap:
                continue
            selected = [d for d in docs if d["arms"]["B5"]["validation"][0]]
            base = sum(min(cap, len(d["arms"]["B5"]["calls"]) - 2) for d in selected)
            assert plan["avoided"] + plan["calls"] == base
            block.append(
                {k: round(v, 3) if isinstance(v, float) else v for k, v in plan.items()}
            )
        report += markdown(
            f"Budget {cap}",
            [k for k in block[0] if k not in ("budget", "lost_ids")],
            block,
        )
    (REPORT / "stopping.md").write_text(report)
    with (REPORT / "request_trace.csv").open() as f:
        lines = list(csv.DictReader(f))
    example = next(
        d
        for d in docs
        if len(d["arms"]["B5"]["calls"]) == 4 and d["arms"]["B5"]["accepted"]
    )
    output = "# Example trace for " + example["row"]["document_id"] + "\n\n"
    for r in lines:
        if r["document_id"] == example["row"]["document_id"]:
            output += "### " + r["receipt"] + "\n\n"
            output += "".join(f"- {k} `{v}`\n" for k, v in r.items() if v) + "\n"
    for arm in ["B1", "B2", "B5"]:
        r = example["arms"][arm]
        output += f"### {arm}\n\n"
        for name, diag in zip(r["calls"][1:], r["validation"], strict=True):
            output += f"- {name} — " + (" / ".join(diag) or "accepted") + "\n"
        output += "\n"
    (REPORT / "trace.md").write_text(output)


if __name__ == "__main__":
    docs = load()
    benchmark(docs)
    write_report(docs, simulate(docs))
    audit(docs)
