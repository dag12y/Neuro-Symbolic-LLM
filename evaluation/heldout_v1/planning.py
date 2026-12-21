"""Design calculations from the locked sample and prior request-level receipts."""

import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
from common import check, read, sha, write
from research_v2.analysis.evidence import ARCHIVE, HASHES
from research_v2.analysis.measure import table
from research_v2.framework import COMBINED, CONTROL
from scipy.stats import binom

from .freeze import FROZEN
from .screen import BASE


def exact_power(delta, q, nmax=4000):
    # Integrate two rejection tails over the number of discordant pairs.
    m = np.arange(nmax + 1)
    upper = binom.isf(0.025, m, 0.5).astype(int) + 1
    upper -= binom.sf(upper - 2, m, 0.5) <= 0.025
    p = (1 + delta / q) / 2
    reject = binom.sf(upper - 1, m, p) + binom.cdf(m - upper, m, p)

    def at(n):
        return float(binom.pmf(m[: n + 1], n, q) @ reject[: n + 1])

    n = next(i for i in range(5, nmax + 1, 5) if at(i) >= 0.80)
    return n, at


def planning():
    docs = read(FROZEN / "dataset_manifest.json")["documents"]
    freq = Counter(r["family"] for r in docs)
    multiplier = sum(n * n for n in freq.values()) / len(docs) - 1
    power = []
    for effect in [0.02, 0.03, 0.04]:
        for discordance in [0.06, 0.10, 0.15]:
            n, at = exact_power(effect, discordance)
            for rho in [0, 0.05, 0.1, 0.2]:
                effective = round(len(docs) / (1 + rho * multiplier))
                power.append(
                    {
                        "effect": effect,
                        "discordance": discordance,
                        "independent_n_grid5": n,
                        "icc": rho,
                        "effective_n": effective,
                        "approx_power": at(effective),
                    }
                )
    table(BASE / "power.csv", power)
    check(sha(ARCHIVE) == HASHES[ARCHIVE], "Development archive")
    costs = []
    with ZipFile(ARCHIVE) as z:
        status = json.loads(z.read("status.json"))
        for i in range(100):
            folder = f"primary/gpu-{i%2}/{i:03}/"

            def entry(name, folder=folder):
                return json.loads(z.read(folder + name))["data"]

            arms = [
                {x["receipt"] for x in entry(k + ".result")["calls"]}
                for k in [CONTROL, COMBINED]
            ]
            for name in sorted(set.union(*arms)):
                c = entry(name)
                r = c["response"]
                costs.append(
                    {
                        "worker": i % 2,
                        "phase": c["index_phase"],
                        "shared": int(name in set.intersection(*arms)),
                        "input": r["prompt_eval_count"],
                        "output": r["eval_count"],
                        "seconds": c["ended"] - c["started"],
                        "compressed": z.getinfo(folder + name).compress_size,
                    }
                )
    elapsed = [sum(c["seconds"] for c in costs if c["worker"] == g) for g in range(2)]
    setup = status["elapsed_seconds"] - status["stages"]["primary"]["wall_seconds"]
    write(
        BASE / "calibration.json",
        {
            "worker_seconds": elapsed,
            "observed_nonstage_seconds": setup,
            "counts": Counter(c["phase"] for c in costs),
            "shared_corrections": sum(
                c["shared"] for c in costs if c["phase"] == "correction"
            ),
            "input": sum(c["input"] for c in costs),
            "output": sum(c["output"] for c in costs),
            "receipt_bytes": sum(c["compressed"] for c in costs),
        },
    )
    rows = []
    for size in [100, 200, 275, 300, 400, 500, 550]:
        for label, volume, speed, overhead in [
            ("optimistic", 0.80, 0.90, 10),
            ("central", 1.0, 1.0, 15),
            ("stress", 1.25, 1.25, 30),
        ]:
            factor = size / 100

            def total(key, volume=volume, factor=factor):
                return round(
                    factor
                    * sum(
                        c[key] * (volume if c["phase"] == "correction" else 1)
                        for c in costs
                    )
                )

            corr = [c for c in costs if c["phase"] == "correction"]
            # Preserve observed imbalance, with additional startup and packaging allowance.
            minutes = (
                overhead + total("seconds") * max(elapsed) / sum(elapsed) * speed / 60
            )
            rows.append(
                {
                    "n": size,
                    "scenario": label,
                    "physical_calls": 2 * size + round(factor * volume * len(corr)),
                    "input": total("input"),
                    "generated": total("output"),
                    "tokens": total("input") + total("output"),
                    "correction_tokens": round(
                        factor * volume * sum(c["input"] + c["output"] for c in corr)
                    ),
                    "minutes": round(minutes, 1),
                    "receipt_MiB": round(total("compressed") / 2**20, 1),
                }
            )
    table(BASE / "runtime.csv", rows)


if __name__ == "__main__":
    planning()
