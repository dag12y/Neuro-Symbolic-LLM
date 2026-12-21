"""Create a new, private analysis directory from the original signed-off package."""

import argparse
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from common import check, read, sha, write

from .contrasts import compare_views, further, past
from .evidence import ARMS, BASE, HASHES, VERSION, git, run_replay, verify
from .figures import figures
from .measure import audit_documents, budget_and_cost
from .reporting import report
from .statistics import REPS, SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", default="final", help="New folder under .local/research_v2/phase5"
    )
    name = parser.parse_args().name
    check(
        name and name == Path(name).name and name not in (".", ".."),
        "Use a single folder name",
    )
    os.umask(0o077)
    root = BASE / "phase5"
    root.mkdir(exist_ok=True)
    dest = root / name
    check(
        not dest.exists() and not dest.is_symlink(),
        "Output already exists. Use --name to choose a new folder.",
    )
    src = Path(__file__).parent
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "derived"
        out.mkdir()
        print("Checking archive, source pins and receipts", flush=True)
        docs, meta = verify()
        groups, wide, pairs, receipts, failed = audit_documents(docs, out)
        arms, physical, stats, depth, genres = budget_and_cost(
            docs, groups, receipts, out
        )
        extra = further(docs, groups, wide, pairs, receipts, arms, out)
        extra["historical_check"] = past(docs)
        print("Replaying the pinned parsers with recorded responses only", flush=True)
        run_replay(out)
        views = read(out / "engineering_replay.json")["views"]
        extra["views"] = compare_views(docs, views, out)
        figures(out, arms, depth, genres, wide, extra)
        report(out, arms, stats, wide, pairs, failed, extra, depth)
        write(
            out / "analysis.json",
            {
                "analysis_commit": git("rev-parse", "HEAD").decode().strip(),
                "analysis_tree_changes": git(
                    "status", "--short", "--", "research_v2/analysis"
                ).decode(),
                "analysis_sources": {
                    p.name: sha(p) for p in sorted(src.iterdir()) if p.is_file()
                },
                "harness_commit": VERSION,
                "inputs": {p.name: h for p, h in HASHES.items()},
                "software": {
                    "python": platform.python_version(),
                    "rsvg": subprocess.check_output(
                        ["rsvg-convert", "--version"], text=True
                    ).strip(),
                    **{
                        n: version(n)
                        for n in [
                            "numpy",
                            "scipy",
                            "pydantic",
                            "transformers",
                            "PyYAML",
                        ]
                    },
                },
                "methods": {
                    "unit": "document",
                    "primary_family": 5,
                    "tests": "exact paired binomial, Holm",
                    "interval": "joint Bonferroni Clopper-Pearson bounds",
                    "cost_interval": "paired multinomial percentile bootstrap",
                    "draws": REPS,
                    "seed": SEED,
                },
                "execution": meta,
                "names": ARMS,
                "physical": physical,
                "arms": arms,
                "statistics": stats,
                **extra,
            },
        )
        for p, h in HASHES.items():
            check(sha(p) == h, "Input changed during verification")
        files = sorted(p for p in out.rglob("*") if p.is_file())
        (out / "SHA256SUMS").write_text(
            "".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files)
        )
        out.rename(dest)
    print(dest)


if __name__ == "__main__":
    main()
