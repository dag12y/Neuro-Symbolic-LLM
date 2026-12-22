"""Build the offline reports and their aggregate figures without experimental data."""

import argparse
import base64
import json
import subprocess
import tempfile
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).parent
NAVY, TEAL, BLUE, RUST = "#234462", "#007765", "#4677a6", "#ad5028"
NAMES = [
    "C0   No correction",
    "C1   Upstream",
    "C2   Engineering",
    "B1   Repeat stop",
    "B2   Quote repair",
    "B3   Type guidance",
    "B4   Role guidance",
    "B5   Combined",
]


def bars(title, subtitle, labels, series, limit, unit="", note="", colors=None):
    """Horizontal bars share a visible zero baseline and show exact values."""
    elements = []
    dual = len(series) == 2
    stride = 72 if dual else 45
    last = 106 + stride * len(labels)
    height = last + 92

    def text(x, y, s, size=20, weight=400, anchor="start", color=NAVY):
        elements.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    rect(0, 0, 1100, height, "#f4f8fa")
    text(28, 40, title, 29, 700)
    text(28, 76, subtitle, 20)
    if dual:
        for j, n in enumerate(["C2   Engineering", "B5   Combined"]):
            rect(857, 25 + 31 * j, 17, 17, [NAVY, TEAL][j])
            text(886, 41 + j * 31, n, 20, 600)
    for j in range(5):
        x = 310 + 156 * j
        rect(x, 99, 1.5, last - 99, "#c4d5dd")
        text(
            x,
            last + 26,
            (f"{j*limit/4e6:g}M" if limit >= 1e6 else f"{j*limit/4:g}" + unit),
            18,
            anchor="middle",
        )
    for j, label in enumerate(labels):
        pos = 106 + stride * j
        text(28, pos + stride / 2 + 4, label, 21, 600)
        for k, values in enumerate(series):
            v = values[j]
            w = v * 624 / limit
            y = pos + 5 + k * 28
            color = colors[j] if colors else (NAVY, TEAL)[k]
            rect(310, y, w, 21 if dual else 27, color)
            text(
                323 + w, y + (18 if dual else 21), f"{v:,}" + unit, 20, 700, color=color
            )
    text(28, last + 66, note, 18)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 {height}" width="1100" height="{height}" font-family="DejaVu Sans,sans-serif">{"".join(elements)}</svg>'


def figures(data):
    d, h = data["development"], data["heldout"]
    label = "Held-out EWT   /   550 sentences"
    dual = [NAVY, TEAL]
    pair = ["C2   Engineering", "B5   Combined"]
    yield (
        "01-development",
        bars(
            "Development acceptance",
            "100 sentences   /   structural acceptance (%)",
            NAMES,
            [d["accepted"]],
            100,
            "%",
            "Controls in navy, single strategies in blue and the combination in green.",
            [NAVY] * 3 + [BLUE] * 4 + [TEAL],
        ),
    )
    yield (
        "02-heldout",
        bars(
            "Structural acceptance",
            label,
            pair,
            [[round(v / 5.5, 2) for v in h["accepted"]]],
            100,
            "%",
            "B5 − C2   +3.82 percentage points   ·   95% family bootstrap interval   +2.19 to +5.53",
            dual,
        ),
    )
    yield (
        "03-gain",
        bars(
            "Combined strategy compared with engineering",
            "Absolute difference in structural acceptance   /   percentage points",
            ["Development   n = 100", "Held out   n = 550"],
            [
                [
                    d["accepted"][-1] - d["accepted"][2],
                    round((h["accepted"][1] - h["accepted"][0]) / 5.5, 2),
                ]
            ],
            8,
            " pp",
            "Held-out 95% family interval   +2.19 to +5.53 pp. Development was exploratory.",
            [BLUE, TEAL],
        ),
    )
    yield (
        "04-calls",
        bars(
            "Logical correction calls",
            label,
            pair,
            [h["correction_calls"]],
            800,
            "",
            "Each strategy incurs its own logical cost even when requests are shared.",
            dual,
        ),
    )
    yield (
        "05-tokens",
        bars(
            "Logical correction tokens",
            label + "   /   input + generated",
            pair,
            [h["correction_total_tokens"]],
            10000000,
            "",
            "Standalone cost reconstructed from receipts. Physical execution shared 265 corrections.",
            dual,
        ),
    )
    yield (
        "06-budget",
        bars(
            "Acceptance by maximum corrections",
            label + "   /   accepted sentences",
            [
                "Initial response",
                "One correction",
                "Two corrections",
                "Three corrections",
            ],
            list(zip(*h["depth"], strict=False)),
            560,
            "",
            "One and two are replayed prefixes. The initial row precedes all correction.",
        ),
    )
    p = h["paired"]
    yield (
        "07-discordance",
        bars(
            "Where acceptance differed",
            label + "   /   29 discordant pairs",
            ["B5 only   ·   gains", "C2 only   ·   losses"],
            [[p["gain"], p["loss"]]],
            32,
            "",
            "Both accepted 378 sentences and both rejected 143. Net gain of 21 sentences.",
            [TEAL, RUST],
        ),
    )
    f = h["primary_failures"]
    keys = [
        "fully empty",
        "entities only",
        "reference",
        "type",
        "role",
        "quote",
        "truncated",
    ]
    yield (
        "08-failures",
        bars(
            "First terminal failure",
            label + "   /   C2 rejected 168, B5 rejected 147",
            [
                "Fully empty object",
                "Entities only",
                "Unknown reference",
                "Argument type",
                "Argument role",
                "Evidence quote",
                "Initial truncation",
                "Other",
            ],
            [
                [r[k] for k in keys] + [sum(v for k, v in r.items() if k not in keys)]
                for r in f
            ],
            60,
            "",
            "First two rows are decoded JSON missing an assertion or rule. Each rejection appears once.",
        ),
    )
    yield (
        "09-genres",
        bars(
            "Structural acceptance by genre",
            "Held-out EWT   /   accepted sentences out of 110 per genre",
            [n.capitalize() for n in h["genres"]],
            list(zip(*h["genres"].values(), strict=False)),
            112,
            "",
            "Descriptive comparisons only. The primary test uses all five genres together.",
        ),
    )
    yield (
        "10-content",
        bars(
            "Fewer raw items after rescue",
            label + "   /   C2 rescued 134, B5 rescued 155",
            ["Fewer assertions", "Fewer entities", "Fewer rules", "Any reduction"],
            [[7, 2, 0, 9], [13, 1, 0, 14]],
            16,
            "",
            "Counts compare decoded candidates before automatic repairs. They cannot establish semantic loss.",
        ),
    )


def render(source, dest):
    """Render self-contained HTML and print the same pages with Chromium."""
    md = MarkdownIt("commonmark").enable("table")
    name = source.stem
    raw = source.read_text()
    pages = raw.strip().split("\n---\n")
    body = ""
    for num, section in enumerate(pages, 1):
        article = md.render(section)
        for image in (dest / "figures").glob("*.svg"):
            src = f'src="figures/{image.name}"'
            if src in article:
                uri = base64.b64encode(image.read_bytes()).decode()
                article = article.replace(src, f'src="data:image/svg+xml;base64,{uri}"')
        body += f"<section><header>SEMANTIC PARSING <span>RESEARCH NOTE &nbsp; / &nbsp; DEC 2026</span></header>{article}<footer>Qwen3 8B &nbsp; · &nbsp; English Web Treebank <span>{num:02} &nbsp; / &nbsp; {len(pages):02}</span></footer></section>"
    html = dest / (name + ".html")
    html.write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{escape(raw.splitlines()[0][2:])}</title><style>{(HERE/"print.css").read_text()}</style><body>{body}</body></html>'
    )
    (dest / source.name).write_text(raw)
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                "chromium",
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--no-pdf-header-footer",
                "--host-resolver-rules=MAP * ~NOTFOUND",
                f"--user-data-dir={profile}",
                f"--print-to-pdf={dest/name}.pdf",
                html.as_uri(),
            ],
            check=True,
            timeout=60,
        )


def build(dest):
    out = dest / "figures"
    out.mkdir(exist_ok=True, parents=True)
    for name, svg in figures(json.loads((HERE / "aggregates.json").read_text())):
        path = out / (name + ".svg")
        path.write_text(svg + "\n")
        subprocess.run(
            [
                "rsvg-convert",
                "-w",
                "2640",
                "-o",
                str(path.with_suffix(".png")),
                str(path),
            ],
            check=True,
        )
    for name in ["research-report", "executive-summary"]:
        render(HERE / (name + ".md"), dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out.resolve())
