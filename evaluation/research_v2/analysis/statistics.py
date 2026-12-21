"""Paired inference and receipt costs with source documents as sampling units."""

from math import comb

import numpy as np
from common import check
from scipy.stats import beta, binom

from .evidence import EXPERIMENTS

SEED = 270901
REPS = 20000
COST = ["calls", "input", "output", "tokens", "seconds"]
MEASURES = COST + ["correction_" + k for k in COST]


def ratio(x, y):
    return x / y if y else None


def usage(calls):
    raw = [c["response"] for c in calls]
    x = sum(r["prompt_eval_count"] for r in raw)
    y = sum(r["eval_count"] for r in raw)
    ns = sum(r["eval_duration"] + r["prompt_eval_duration"] for r in raw)
    return {
        "calls": len(raw),
        "input": x,
        "output": y,
        "tokens": x + y,
        "seconds": ns / 1e9,
    }


def paired(x, y, family=5):
    check(len(x) == len(y) > 0, "Pair alignment")
    n = len(x)
    a, b, c, d = (
        sum((int(i), int(j)) == pair for i, j in zip(x, y, strict=True))
        for pair in [(1, 1), (0, 1), (1, 0), (0, 0)]
    )
    m = b + c
    exact = min(1, 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2**m)

    def limits(k, t):
        tail = 0.05 / (4 * family)
        return [
            float(beta.ppf(tail, k, t - k + 1)) if k else 0.0,
            float(beta.isf(tail, k + 1, t - k)) if k < t else 1.0,
        ]

    bounds = [100 * p * (2 * q - 1) for p in limits(m, n) for q in limits(b, m)]
    return {
        "both": a,
        "gained": b,
        "lost": c,
        "neither": d,
        "delta_pp": 100 * (b - c) / n,
        "relative_change": ratio(b - c, a + c),
        "paired_odds_ratio": ratio(b, c),
        "discordant_win_share": ratio(b, m),
        "p_exact": exact,
        "ci_low": min(bounds),
        "ci_high": max(bounds),
    }


def adjust(p):
    sorted_keys = sorted(p, key=p.get)
    prev = 0.0
    out = {}
    for i, k in enumerate(sorted_keys):
        prev = max(prev, min(1.0, (len(p) - i) * p[k]))
        out[k] = prev
    return out


def bootstrap(diff, seed=SEED, reps=REPS):
    """Resample rows of the aligned matrix with identical draws across endpoints."""
    n = len(diff)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=reps)
    return np.quantile(draws @ np.asarray(diff, dtype=float), [0.025, 0.975], axis=0)


def comparisons(groups):
    pairs = [("C2", k) for k in EXPERIMENTS] + [
        ("B3", "B4"),
        ("B1", "B5"),
        ("B3", "B5"),
        ("B4", "B5"),
        ("C1", "C2"),
    ]
    out = []
    for lft, right in pairs:
        x, y = groups[lft], groups[right]
        check([r["id"] for r in x] == [r["id"] for r in y], "Misaligned")
        size = 5 if lft == "C2" else 1
        p = paired([r["accepted"] for r in x], [r["accepted"] for r in y], size)
        diff = [[i[k] - j[k] for k in MEASURES] for i, j in zip(x, y, strict=True)]
        low, high = bootstrap(diff)
        entry = {
            "reference": lft,
            "arm": right,
            "family": size,
            **p,
            "rescue_delta_pp": 100
            * (p["gained"] - p["lost"])
            / sum(not r["initial"] for r in x),
            "p_holm": None,
        }
        for col, k in enumerate(MEASURES):
            saved = sum(r[col] for r in diff)
            entry.update(
                {
                    k + "_saved": saved,
                    k + "_saving_fraction": ratio(saved, sum(r[k] for r in x)),
                    k + "_low": float(low[col]),
                    k + "_high": float(high[col]),
                }
            )
        out.append(entry)
    adjusted = adjust({x["arm"]: x["p_exact"] for x in out[:5]})
    for r in out[:5]:
        r["p_holm"] = adjusted[r["arm"]]
    return out


def power(n, delta, discord, alpha):
    """Exact unconditional power under iid discordance and directional probabilities."""
    m = np.arange(n + 1)
    p = 0.5 + delta / (2 * discord)
    k = binom.ppf(alpha / 2, m, 0.5)
    k -= binom.cdf(k, m, 0.5) > alpha / 2
    return float(
        binom.pmf(m, n, discord) @ (binom.cdf(k, m, p) + binom.sf(m - k - 1, m, p))
    )


def design():
    scenarios = []
    for alpha in (0.05, 0.01):
        for delta, discord in [(0.04, 0.06), (0.04, 0.10), (0.03, 0.10), (0.02, 0.10)]:
            n = 50
            while power(n, delta, discord, alpha) < 0.80:
                n += 50
            scenarios.append(
                {
                    "alpha": alpha,
                    "gain": delta,
                    "discordance": discord,
                    "n": n,
                    "power": power(n, delta, discord, alpha),
                }
            )
    return scenarios


def frontier(rows, metric):
    return [
        x["arm"]
        for x in rows
        if not any(
            y["accepted"] >= x["accepted"]
            and y[metric] <= x[metric]
            and (y["accepted"] > x["accepted"] or y[metric] < x[metric])
            for y in rows
        )
    ]
