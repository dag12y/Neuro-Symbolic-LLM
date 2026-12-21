"""Build a portable aggregate-only reader after verification of a completed analysis."""

import argparse
import base64
from pathlib import Path

from common import check, sha
from markdown_it import MarkdownIt

from .evidence import BASE


def render(root):
    checks = {
        line[66:]: line[:64] for line in (root / "SHA256SUMS").read_text().splitlines()
    }

    def verified(name):
        path = root / name
        check(sha(path) == checks[name], name)
        return path.read_bytes()

    md = MarkdownIt("commonmark", {"html": False}).enable("table")

    def article(name):
        html = md.render(verified(name + ".md").decode())
        return html.replace("<table>", '<div class="scroll"><table>').replace(
            "</table>", "</table></div>"
        )

    body = article("report")
    cards: list[str] = []
    charts = sorted(
        x for x in checks if x.startswith("figures/") and x.endswith(".svg")
    )
    check(len(charts) == 12, "Expected 12 charts")
    for n in charts:
        url = "data:image/svg+xml;base64," + base64.b64encode(verified(n)).decode()
        body = body.replace(n.replace(".svg", ".png"), url)
        cards.append(f'<img alt="Aggregate chart {len(cards)+1}" src="{url}">')

    pages = [
        ("Summary", article("mentor")),
        ("Report", body),
        ("Figures", "".join(cards)),
        ("Briefing", article("briefing")),
        ("Claims", article("claims")),
        ("Requirements", article("compliance")),
    ]
    tabs = "".join(
        f'<input name="page" type="radio" id="tab{i}" {"checked" if i==0 else ""}><label for="tab{i}">{title}</label><article>{part}</article>'
        for i, (title, part) in enumerate(pages)
    )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Qwen3 8B · Teacher correction</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f5fa;color:#183348;font:17px/1.58 system-ui,sans-serif}
main{display:flex;flex-wrap:wrap;margin:auto;max-width:1150px;padding:2vw}
header{width:100%;font-size:.8em;font-weight:bold;letter-spacing:2px;color:#007668;padding:15px}
input{position:absolute;opacity:0}label{cursor:pointer;padding:10px 14px;border-radius:8px;font-weight:600}
input:focus-visible+label{outline:3px solid #3686c9}input:checked+label{background:#007668;color:white}
article{display:none;width:100%;order:1;margin-top:14px;background:white;border-radius:12px;padding:clamp(14px,4vw,55px)}
input:checked+label+article{display:block}h1,h2{line-height:1.2;letter-spacing:-.02em;text-wrap:balance}
h1{margin-top:0;font-size:clamp(27px,4vw,42px)}h2{margin-top:2em;color:#007668}
img{width:100%;break-inside:avoid}.scroll{overflow:auto}table{border-collapse:collapse;font-size:.85em;width:100%}
th,td{padding:9px;text-align:left;border-bottom:1px solid #cee0e6}th{background:#193950;color:white}
tr:nth-child(even){background:#f2f7f9}li{margin-bottom:.65em}p,li{max-width:86ch}
@media print{label,header{display:none}body{font-size:12px;background:white}article{padding:0}.scroll{overflow:visible}table{font-size:9px}tr,h2{break-inside:avoid}}
</style><main><header>RESEARCH V2　 /　 OFFLINE ANALYSIS</header>"""
        + tabs
        + "</main></html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="final")
    name = parser.parse_args().name
    check(
        name and name == Path(name).name and name not in (".", ".."),
        "Use a folder name",
    )
    root = BASE / "phase5" / name
    page = render(root)
    output = root.parent / (root.name + ".html")
    with output.open("x") as stream:
        stream.write(page)
    print(sha(output), output)
