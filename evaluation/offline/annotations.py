"""Validate locked ratings, then join by opaque ID and aggregate within sources."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
from archive import ARMS, OUT, require, save
from packets import CORE, DIMS, FIXED, VERSION

DEFAULT = {
    "usefulness": 2,
    "completeness": 2,
    "supported": 2,
    "binding": 2,
    "grounding": 2,
    "logic": 2,
    "entities": 1,
    "predicates": 1,
}


def unique(pairs):
    d = {}
    for k, v in pairs:
        require(k not in d, "Repeated JSON key")
        d[k] = v
    return d


def read_file(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            require(len(set(fields)) == len(fields), "Duplicate columns")
            return list(reader)
        return json.load(f, object_pairs_hook=unique)


def validate(rows, mapping, partial=False):
    require(
        isinstance(rows, list) and mapping["rubric"] == VERSION,
        "Wrong format or rubric",
    )
    records = {}
    seen = set()
    problems = []
    for row in rows:
        require(
            isinstance(row, dict) and all(isinstance(v, str) for v in row.values()),
            "Invalid row",
        )
        code = row.get("candidate")
        require(
            code in mapping["ids"] and code not in seen,
            "Wrong reader or repeated candidate",
        )
        seen.add(code)
        ref = mapping["ids"][code]
        require(
            all(row.get(k) == ref[k] for k in FIXED),
            "Wrong document, revision or rubric",
        )
        claims = [f"S{i+1}" for i in range(ref["count"])]
        require(set(CORE + claims) <= set(row), "Missing columns")
        for k, v in row.items():
            if k not in CORE + claims:
                require(
                    k.startswith("S") and k[1:].isdigit() and not v, "Unexpected column"
                )
        for k in DIMS + claims + ["critical", "certainty"]:
            val = row[k]
            if not val:
                continue
            choices = {
                "critical": ["yes", "no", "unsure"],
                "certainty": ["high", "medium", "low"],
            }.get(k, ["0", "1", "2", "Unsure"])
            if k in ("entities", "predicates", "binding", "grounding", "logic"):
                choices = choices + ["N/A"]
            require(val in choices, f"{code} invalid {k}")
        if any(not row[k].strip() for k in CORE + claims if k != "notes"):
            problems.append(code)
            continue
        require(
            not (row["critical"] == "yes" and row["usefulness"] == "2"),
            f"{code} critical error conflicts with full usefulness",
        )
        require(
            not (
                row["supported"] == "0" and row["unsupported"].strip().lower() == "none"
            ),
            f"{code} inconsistent unsupported information",
        )
        require(
            not (
                row["completeness"] == "0" and row["missing"].strip().lower() == "none"
            ),
            f"{code} inconsistent missing information",
        )
        records[ref["id"]] = row
    problems += sorted(set(mapping["ids"]) - seen)
    require(
        partial or not problems, f"Incomplete ratings for {len(problems)} candidates"
    )
    return records, problems


def numeric(v):
    return int(v) if v in ("0", "1", "2") else None


def average(values):
    valid = [x for x in values if x is not None]
    return mean(valid) if valid else None


def score(row, rule):
    parts = {k: numeric(row[k]) for k in DIMS}
    claim = [numeric(v) for k, v in row.items() if k.startswith("S") and v]
    applicable = [k for k in rule if row[k] != "N/A"]
    known = (
        all(parts[k] is not None for k in applicable)
        and row["critical"] != "unsure"
        and None not in claim
    )
    useful = (
        int(
            row["critical"] == "no"
            and all(parts[k] >= rule[k] for k in applicable)
            and 0 not in claim
        )
        if known
        else None
    )
    return parts | {
        "critical": {"yes": 1, "no": 0, "unsure": None}[row["critical"]],
        "useful": useful,
        "assertion_correct": average(int(x == 2) for x in claim if x is not None),
        "quality": average(parts.values()) if known else None,
        "exact_binding": (
            int(parts["binding"] == 2) if parts["binding"] is not None else None
        ),
    }


def summary(values):
    return (
        {
            k: {
                "n": sum(v[k] is not None for v in values),
                "mean": average(v[k] for v in values),
            }
            for k in values[0]
        }
        if values
        else {}
    )


def difference(pairs):
    delta = [y - x for x, y in pairs if x is not None and y is not None]
    if not delta:
        return {"n": 0}
    result = {"n": len(delta), "difference": mean(delta)}
    if len(delta) >= 2:
        sample = (
            np.random.default_rng(731)
            .choice(delta, size=(10000, len(delta)))
            .mean(axis=1)
        )
        result["document_bootstrap_95"] = np.quantile(sample, [0.025, 0.975]).tolist()
    return result


def agreement(a, b, lookup):
    result = {}
    for k in [*DIMS, "critical"]:
        valid = {"yes", "no"} if k == "critical" else {"0", "1", "2"}
        groups = defaultdict(list)
        for cid in sorted(a.keys() & b.keys()):
            if a[cid][k] in valid and b[cid][k] in valid:
                groups[lookup[cid]].append((a[cid][k], b[cid][k]))
        if not groups:
            continue
        joint: defaultdict[tuple[str, str], float] = defaultdict(float)
        for group in groups.values():
            for pair in group:
                joint[pair] += 1 / len(group) / len(groups)
        observed = sum(joint[x, x] for x in valid)
        expected = sum(
            sum(joint[x, y] for y in valid) * sum(joint[y, x] for y in valid)
            for x in valid
        )
        result[k] = {
            "documents": len(groups),
            "pairs": sum(map(len, groups.values())),
            "agreement": observed,
            "kappa": (
                (observed - expected) / (1 - expected)
                if expected < 1 - 1e-10 and len(groups) > 1
                else None
            ),
        }
    return result


def analyze(data, readers, rule=DEFAULT, pilot=False):
    pop = [d for d in data.values() if not pilot or d["pilot"]]
    ratings = {}
    for cid in sorted(set().union(*(set(r) for r in readers.values()))):
        ballots = [score(rows[cid], rule) for rows in readers.values() if cid in rows]
        ratings[cid] = {
            k: (
                average(v[k] for v in ballots)
                if len(ballots) == len(readers)
                and all(v[k] is not None for v in ballots)
                else None
            )
            for k in ballots[0]
        }
    result = {
        "documents": len(pop),
        "thresholds": rule,
        "arms": {},
        "matched": {},
        "agreement": {},
        "missing_by_reader": {},
        "scale_counts": {},
    }
    lookup = {r["id"]: did for did, d in data.items() for r in d["arms"].values() if r}
    for name, rows in readers.items():
        result["scale_counts"][name] = {
            k: Counter(v[k] for v in rows.values())
            for k in DIMS + ["critical", "certainty"]
        }
        result["scale_counts"][name]["assertions"] = Counter(
            v for r in rows.values() for k, v in r.items() if k.startswith("S") and v
        )
    for x, y in combinations(sorted(readers), 2):
        result["agreement"][x + " vs " + y] = agreement(readers[x], readers[y], lookup)

    def get(d, a):
        r = d["arms"][a]
        return ratings.get(r["id"], {}) if r else {}

    for a in ARMS:
        accepted = [d for d in pop if d["arms"][a]]
        rated = [get(d, a) for d in accepted if get(d, a)]
        resolved = [x["useful"] for x in rated if x["useful"] is not None]
        unknown = len(accepted) - len(resolved)
        groups = defaultdict(list)
        for d in accepted:
            if get(d, a):
                for group in [
                    "depth_" + str(d["arms"][a]["depth"]),
                    "reduced" if a in d["loss"] else "no_reduction",
                ]:
                    groups[group].append(get(d, a))
        result["arms"][a] = {
            "accepted": len(accepted),
            "availability": len(accepted) / len(pop),
            "rated": len(rated),
            "conditional": summary(rated),
            "unknown_useful": unknown,
            "yield_rate": sum(resolved) / len(pop) if not unknown else None,
            "yield_bounds": [
                sum(resolved) / len(pop),
                (sum(resolved) + unknown) / len(pop),
            ],
            "strata": {k: summary(v) for k, v in groups.items()},
        }
    for x, y in combinations(ARMS, 2):
        joint = [d for d in pop if d["arms"][x] and d["arms"][y]]
        for label, cohort in [
            ("joint", joint),
            ("joint_rescues", [d for d in joint if not d["arms"]["B0"]]),
        ]:
            result["matched"][x + " vs " + y + " " + label] = {
                k: difference([(get(d, x).get(k), get(d, y).get(k)) for d in cohort])
                for k in [
                    "quality",
                    "critical",
                    "assertion_correct",
                    "binding",
                    "grounding",
                    "completeness",
                    "useful",
                ]
            }
        result["matched"][x + " vs " + y + " yield"] = difference(
            [
                (
                    get(d, x).get("useful") if d["arms"][x] else 0,
                    get(d, y).get("useful") if d["arms"][y] else 0,
                )
                for d in pop
            ]
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package", choices=["pilot", "complete", "supplement"])
    parser.add_argument(
        "exports", nargs="+", help="reader-1=path.json or reader-2=path.csv"
    )
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    private = OUT / "private"
    require(
        args.out.resolve().is_relative_to(private.resolve()) and not args.out.exists(),
        "Supply a fresh private destination",
    )
    ballots = {}
    missing = {}
    for spec in args.exports:
        name, path = spec.split("=", 1)
        require(
            name not in ballots and name.startswith("reader-") and name[7:].isdigit(),
            "Reader must be unique",
        )
        mapping = read_file(private / f"{name}-{args.package}.json")
        ballots[name], missing[name] = validate(
            read_file(Path(path)), mapping, args.allow_partial
        )
    if args.package == "supplement":
        result = {"diagnostic_only": True, "readers": ballots}
    else:
        rule = read_file(args.thresholds) if args.thresholds else DEFAULT
        require(
            set(rule) == set(DIMS)
            and all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 2
                for v in rule.values()
            ),
            "Invalid thresholds",
        )
        result = analyze(
            read_file(private / "inventory.json"),
            ballots,
            rule,
            args.package == "pilot",
        )
    save(args.out, result | {"package": args.package, "missing_by_reader": missing})


if __name__ == "__main__":
    main()
