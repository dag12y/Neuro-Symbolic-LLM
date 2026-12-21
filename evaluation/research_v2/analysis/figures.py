"""Render aggregate vector charts and high-resolution copies without a browser."""

import subprocess
from collections import Counter
from html import escape

from .evidence import LABELS

INK = "#17324a"
GREY = "#475e72"
BLUE = "#3366bb"
GREEN = "#007668"


def color(k):
    return GREY if k.startswith("C") else GREEN if k == "B5" else BLUE


def text(x, y, s, size=20, shade=INK, align="start", bold=False):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{shade}" text-anchor="{align}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'


def rect(x, y, w, h, c, r=4):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'


def chart(directory, name, title, subtitle, elements):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="680" viewBox="0 0 1120 680" font-family="DejaVu Sans, sans-serif">',
        rect(0, 0, 1120, 680, "white"),
        rect(40, 28, 6, 75, GREEN, 1),
        text(64, 59, title, 32, bold=True),
        text(64, 97, subtitle, 19, GREY),
        *elements,
        rect(40, 606, 1040, 1, "#ccdce7"),
        text(40, 644, "Qwen3 8B   /   100 EWT documents", 17, GREY),
    ]
    for x, label, c in [
        (522, "Control", GREY),
        (665, "Single strategy", BLUE),
        (887, "Combined", GREEN),
    ]:
        parts.extend([rect(x, 630, 16, 16, c), text(x + 25, 644, label, 17)])
    path = directory / (name + ".svg")
    path.write_text("\n".join([*parts, "</svg>"]))
    subprocess.run(
        ["rsvg-convert", "-w", "2464", "-o", str(path.with_suffix(".png")), str(path)],
        check=True,
    )


def bars(out, name, title, subtitle, rows, maxval, percent=False):
    parts = []
    for i, (k, v) in enumerate(rows):
        y = 155 + i * 57
        parts.extend(
            [
                text(40, y + 7, k + "  " + LABELS[k], 20, color(k), bold=True),
                rect(320, y - 12, 608, 24, "#eef2f6"),
                rect(320, y - 12, 608 * v / maxval, 24, color(k)),
                text(
                    1070,
                    y + 7,
                    f"{v:.1f}%" if percent else f"{v:,}",
                    21,
                    INK,
                    "end",
                    True,
                ),
            ]
        )
    chart(out, name, title, subtitle, parts)


def grid(out, name, title, subtitle, columns, rows):
    parts = []
    w = 764 / len(columns)
    h = min(85, 409 / len(rows))
    mx = max(v for _, _, vs in rows for v in vs if v is not None)
    for j, col in enumerate(columns):
        parts.append(text(316 + w * (j + 0.5), 157, col, 17, INK, "middle", True))
    for i, (k, label, values) in enumerate(rows):
        y = 174 + i * h
        c = color(k)
        parts.append(text(40, y + h / 2 + 5, label, 18, c, bold=True))
        for j, v in enumerate(values):
            x = 316 + j * w
            fill = "#f6f8fb"
            if v:
                fill = "#dfebf5" if v < mx * 0.35 else "#b9d7e9"
                if v >= mx * 0.7:
                    fill = c
            parts.extend(
                [
                    rect(x, y, w - 5, h - 5, fill),
                    text(
                        x + w / 2 - 2,
                        y + h / 2 + 5,
                        "–" if v is None else v,
                        21,
                        "white" if fill == c else INK,
                        "middle",
                        True,
                    ),
                ]
            )
    chart(out, name, title, subtitle, parts)


def scatter(out, arms):
    parts = []

    def xy(x, y):
        return 103 + x * 5.65, 545 - (y - 30) * 9

    for y in range(30, 76, 10):
        _, v = xy(0, y)
        parts.extend(
            [text(88, v + 6, f"{y}%", 17, GREY, "end"), rect(103, v, 855, 1, "#c7d7e1")]
        )
    for j in range(0, 151, 30):
        u, v = xy(j, 30)
        parts.append(text(u, v + 28, j, 17, GREY, "middle"))
    parts.extend(
        [
            text(530, 598, "Logical correction calls", 17, GREY, "middle"),
            text(48, 133, "Accepted", 17, GREY),
        ]
    )
    offsets = [
        (18, -10),
        (-30, -28),
        (-25, 60),
        (-22, 15),
        (20, 90),
        (29, -39),
        (36, -9),
        (-25, -32),
    ]
    for r, (dx, dy) in zip(arms, offsets, strict=True):
        k = r["arm"]
        x, y = xy(r["correction_calls"], r["accepted"])
        c = color(k)
        parts.extend(
            [
                f'<path d="M{x} {y} l{dx} {dy}" stroke="{c}" stroke-width="1.6"/>',
                f'<circle cx="{x}" cy="{y}" r="{5 if k in ("B2","B4") else 10}" fill="{c}" stroke="white" stroke-width="1.5"/>',
                text(
                    x + dx + (-4 if dx < 0 else 5),
                    y + dy + 5,
                    k + " " + LABELS[k],
                    16,
                    c,
                    "end" if dx < 0 else "start",
                    True,
                ),
            ]
        )
    chart(
        out,
        "05_tradeoff",
        "Acceptance and correction effort",
        "Higher and farther left is better. Two pairs have identical coordinates.",
        parts,
    )


def figures(folder, arms, depth, genres, wide, extra):
    out = folder / "figures"
    out.mkdir()
    for name, title, sub, field, maximum in [
        (
            "01_acceptance",
            "Structural acceptance",
            "Percent passing validation across 100 documents",
            "acceptance_pct",
            100,
        ),
        (
            "02_recovery",
            "Recovery after initial rejection",
            "Percent recovered among 65 initially rejected documents",
            "rescue_rate",
            100,
        ),
        (
            "03_calls",
            "Correction model calls",
            "Logical calls across 100 documents, excluding routing and initial extraction",
            "correction_calls",
            150,
        ),
        (
            "04_tokens",
            "Correction token use",
            "Logical input and generated tokens across 100 documents",
            "correction_tokens",
            2000000,
        ),
    ]:
        bars(
            out,
            name,
            title,
            sub,
            [
                (r["arm"], r[field] * (100 if field == "rescue_rate" else 1))
                for r in arms
            ],
            maximum,
            maximum == 100,
        )
    scatter(out, arms)
    grid(
        out,
        "06_depth",
        "Additional acceptances at each step",
        "Counts from recorded trajectories. Dashes indicate unavailable attempts.",
        ["Initial", "First", "Second", "Third"],
        [
            (
                k,
                k + "  " + v,
                [
                    next(
                        (
                            r["passed"]
                            for r in depth
                            if r["arm"] == k and r["depth"] == n
                        ),
                        None,
                    )
                    for n in range(4)
                ],
            )
            for k, v in LABELS.items()
        ],
    )
    overlap = Counter(tuple(r["gain_overlap"]) for r in wide if r["gain_overlap"])
    grid(
        out,
        "07_overlap",
        "Where the additional recoveries overlap",
        "Among 34 engineering failures. 1 means recovered and 0 means unresolved.",
        ["B3 Type", "B4 Role", "B5 Combined", "Documents"],
        [
            (
                "B5" if "B5" in group else "B4",
                "Group " + str(i + 1),
                [int(k in group) for k in ["B3", "B4", "B5"]] + [count],
            )
            for i, (group, count) in enumerate(sorted(overlap.items()))
        ],
    )
    grid(
        out,
        "08_paired",
        "Engineering and combined outcomes",
        "Paired counts across 100 documents. Off-diagonal cells are discordant.",
        ["B5 Combined pass", "B5 Combined fail"],
        [
            (
                "C2",
                "C2 Engineering " + label,
                [
                    sum(x["C2_accepted"] == a and x["B5_accepted"] == b for x in wide)
                    for b in [True, False]
                ],
            )
            for a, label in [(True, "pass"), (False, "fail")]
        ],
    )
    grid(
        out,
        "09_failures",
        "Remaining validation failures",
        "First terminal diagnostic per rejected document. C2 has 34 failures and B5 has 30.",
        ["Quote", "Type", "Role", "Arity", "Ref.", "Empty", "Unknown"],
        [
            (
                r["arm"],
                r["arm"] + "  " + LABELS[r["arm"]],
                [
                    r["terminal_categories"].get(c, 0)
                    for c in [
                        "quote",
                        "type",
                        "role",
                        "arity",
                        "reference",
                        "empty",
                        "unsupported",
                    ]
                ],
            )
            for r in arms
            if r["arm"] in ("C2", "B5")
        ],
    )
    grid(
        out,
        "10_genres",
        "Structural acceptance by genre",
        "Accepted documents out of 20 per column",
        ["Answers", "Email", "Newsgroup", "Reviews", "Weblog"],
        [
            (k, k + "  " + v, [r["accepted"] for r in genres if r["arm"] == k])
            for k, v in LABELS.items()
        ],
    )
    grid(
        out,
        "11_risk",
        "Raw candidate changes among rescues",
        "Document counts from initial to last raw candidate. Flags can overlap.",
        ["Rescues", "Fewer claims", "Bindings", "Predicates", "Evidence"],
        [
            (
                r["arm"],
                r["arm"] + "  " + LABELS[r["arm"]],
                [
                    r[f]
                    for f in (
                        "rescued",
                        "assertions_reduced",
                        "binding_changed",
                        "predicate_changed",
                        "evidence_changed",
                    )
                ],
            )
            for r in extra["risks"]
        ],
    )
    grid(
        out,
        "12_activation",
        "Strategy use and eventual acceptance",
        "Document counts within 65 initial failures. Combined rows can overlap.",
        ["Activated", "Rescued", "Gain over C2"],
        [
            (
                r["arm"],
                r["arm"]
                + "  "
                + (
                    LABELS[r["arm"]]
                    if r["arm"] != "B5"
                    else "Combined / " + r["feature"]
                ),
                [r[f] for f in ("documents", "rescued", "gained")],
            )
            for r in extra["active"]
        ],
    )
