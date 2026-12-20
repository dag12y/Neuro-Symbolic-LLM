"""Private structural audit. Diagnostic labels are not human semantic ratings."""

from collections import Counter
from zipfile import ZipFile

import yaml
from archive import ARMS, INPUT, REPORT, fp, key, save
from trajectories import steps, table

GUIDANCE = {
    "quote_absent": (
        "Span differs from source",
        "Compare literal spans, punctuation and ellipses before considering alignment",
    ),
    "quote_occurrence": (
        "Requested copy is missing",
        "Inspect repeated mentions and occurrence indexing",
    ),
    "unsupported_type": (
        "Type outside the four active types",
        "Check ontology coverage and intended referent",
    ),
    "unsupported_predicate": (
        "Predicate outside the catalog",
        "Review whether a fallback relation can express the claim",
    ),
    "wrong_type": (
        "Bound entity conflicts with role signature",
        "Inspect mention identity, type and event reification",
    ),
    "wrong_role": (
        "Role sequence conflicts with signature",
        "Check whether named arguments can be reordered without rebinding",
    ),
    "arity": (
        "Number of arguments conflicts with signature",
        "Inspect coordination and separate logically distinct claims",
    ),
    "unknown_reference": (
        "Binding has no in-scope declaration",
        "Inspect identity, pronoun grounding and missing declarations",
    ),
    "rule_scope": (
        "Reference unresolved within rule",
        "Check local variables and antecedent binding",
    ),
    "empty": ("No assertion or rule", "Inspect extractability and possible omissions"),
    "other": ("No matching diagnostic rule", "Manual inspection needed"),
}


def ontology():
    with ZipFile(INPUT) as z:
        return {
            k: v
            for n in sorted(z.namelist())
            if n.startswith("engineering/parser/ontology/") and n.endswith("yaml")
            for k, v in yaml.safe_load(z.read(n)).get("relations", {}).items()
        }


def literals(obj):
    for i, a in enumerate(obj.get("assertions", [])):
        yield f"assertions[{i}]", a, []
    for i, r in enumerate(obj.get("rules", [])):
        for side in ["antecedents", "consequents"]:
            for j, a in enumerate(r[side]):
                yield f"rules[{i}].{side}[{j}]", a, r.get("variables", [])
    for i, e in enumerate(obj.get("entities", [])):
        if e.get("symbolic_content"):
            yield f"entities[{i}].symbolic_content", e["symbolic_content"], []


def inspect_payload(obj, source, catalog):
    """Check raw fields separately from the production validator's first failure."""
    flags = []

    def add(kind, path):
        flags.append((kind, path))

    def quotes(x, path):
        if isinstance(x, list):
            for i, item in enumerate(x):
                quotes(item, f"{path}[{i}]")
        if isinstance(x, dict):
            if "text" in x:
                q = x["text"]
                starts = [i for i in range(len(source)) if source.startswith(q, i)]
                if not starts:
                    add("quote_absent", path)
                elif len(starts) <= x.get("occurrence", 0):
                    add("quote_occurrence", path)
            for k, v in x.items():
                quotes(v, (path + "." + k).lstrip("."))

    quotes(obj, "")
    if not obj.get("assertions") and not obj.get("rules"):
        add("empty", "extraction")
    types = {e["id"]: e["entity_type"] for e in obj["entities"]}
    for name, t in types.items():
        if t not in ("Event", "Entity", "Clause", "Proposition"):
            add("unsupported_type", name)
    for path, a, variables in literals(obj):
        known = types | {v["id"]: v["entity_type"] for v in variables}
        args = a["arguments"]
        for i, v in enumerate(args):
            if v["entity_id"] not in known:
                add(
                    "rule_scope" if path.startswith("rules") else "unknown_reference",
                    f"{path}.arguments[{i}]",
                )
        if a["predicate"] == "Evaluation":
            continue
        spec = catalog.get(a["predicate"])
        if not spec:
            add("unsupported_predicate", path)
            continue
        roles = spec["arguments"]
        if len(args) != len(roles):
            add("arity", path)
        elif [x["role"] for x in args] != [x["name"] for x in roles]:
            add("wrong_role", path)
        by_name = {x["name"]: x["type"].split("|") for x in roles}
        for i, v in enumerate(args):
            if (
                v["role"] in by_name
                and v["entity_id"] in known
                and known[v["entity_id"]] not in by_name[v["role"]]
            ):
                add("wrong_type", f"{path}.arguments[{i}]")
    return flags


def primary(errors, flags):
    if not errors:
        return "accepted"
    msg = errors[0]
    if "occurrence" in msg:
        path = msg.split(":")[0].split(" ")[0]
        return next((k for k, p in flags if p == path), "quote_absent")
    if "unknown entity" in msg:
        return "rule_scope" if msg.startswith("rules") else "unknown_reference"
    for match, k in [
        ("unknown type", "unsupported_type"),
        ("Unknown semantic predicate", "unsupported_predicate"),
        ("argument roles", "wrong_role"),
        (" arguments, got", "arity"),
        (": expected ", "wrong_type"),
        ("at least one assertion", "empty"),
    ]:
        if match in msg:
            return k
    return "other"


def changes(before, after):
    """Retain occurrence multiplicity and compare bindings and status separately."""

    def summarize(obj):
        aa = [a for _, a, _ in literals(obj)]
        return {
            "entities": obj["entities"],
            "rules": obj["rules"],
            "assertions": obj["assertions"],
            "predicates": [[a["predicate"], a.get("relation")] for a in aa],
            "roles": [
                [a["predicate"], [v["role"] for v in a["arguments"]]] for a in aa
            ],
            "bindings": [
                [a["predicate"], a.get("relation"), a["arguments"]] for a in aa
            ],
            "evidence": [a.get("evidence") for a in aa],
            "scope": [
                [
                    a["predicate"],
                    a.get("relation"),
                    a.get("polarity"),
                    a.get("factuality"),
                    a.get("modality"),
                ]
                for a in aa
            ],
            "implicit": [
                e
                for e in obj["entities"]
                if e.get("symbolic_content") or e.get("origin") == "implicit"
            ],
        }

    left, right = summarize(before), summarize(after)
    out: dict[str, object] = {}
    for k, a in left.items():
        b = right[k]
        ac, bc = Counter(map(key, a)), Counter(map(key, b))
        if ac != bc:
            out[k] = {
                "removed": list((ac - bc).elements()),
                "added": list((bc - ac).elements()),
            }
    old = Counter(map(key, before["assertions"]))
    new = Counter(map(key, after["assertions"]))
    out["raw_duplicates_removed"] = sum(0 < new[item] < n for item, n in old.items())
    return out


def audit(docs):
    catalog = ontology()
    failures = []
    transitions: Counter[tuple[int, str, str]] = Counter()
    loss = []
    dossiers = []
    all_changes = []
    raw_flags: Counter[str] = Counter()
    for d in docs:
        row = d["row"]
        did = row["document_id"]
        seq = steps(d)
        base = seq[0][0]["decoded"]
        for a in ARMS[1:]:
            r = d["arms"][a]
            if not r["accepted"] or len(r["calls"]) <= 2:
                continue
            path = steps(d, a)
            end = path[-1][0]["decoded"]
            delta = changes(base, end)
            item = {
                "document_id": did,
                "line": d["index"] + 1,
                "arm": a,
                "depth": len(path) - 1,
                "assertion_delta": len(end["assertions"]) - len(base["assertions"]),
                "entity_delta": len(end["entities"]) - len(base["entities"]),
                "flagged": any(
                    x["kind"] == "content_dropped"
                    for x in r["accepted"]["provenance"]["repairs"]
                ),
                "changed": "|".join(k for k, v in delta.items() if v),
                "duplicate_groups_reduced": delta["raw_duplicates_removed"],
            }
            loss.append(item)
            if a in ["B1", "B5"]:
                all_changes.append(
                    {
                        "summary": item,
                        "source": row["source_text"],
                        "initial_to_final": delta,
                        "trajectory": [
                            {
                                "raw": c["decoded"],
                                "errors": err,
                                "receipt": c["identity"],
                                "change_from_previous": (
                                    changes(path[j - 1][0]["decoded"], c["decoded"])
                                    if j
                                    else {}
                                ),
                            }
                            for j, (c, err) in enumerate(path)
                        ],
                        "validated": r["accepted"]["extraction"],
                        "automatic_delta": changes(end, r["accepted"]["extraction"]),
                    }
                )
        if not seq[0][1]:
            continue
        trace = []
        seen: dict[str, int] = {}
        repeats = []
        cycle = False
        for i, (c, err) in enumerate(seq):
            obj = c["decoded"]
            flags = inspect_payload(obj, row["source_text"], catalog)
            label = primary(err, flags)
            h = fp(obj)
            if h in seen:
                repeats.append(i)
                cycle |= seen[h] != i - 1
            seen[h] = i
            trace.append(
                {
                    "index": i,
                    "raw": obj,
                    "errors": err,
                    "primary": label,
                    "raw_indicators": flags,
                    "change": changes(seq[i - 1][0]["decoded"], obj) if i else {},
                    "new_diagnostics": [e for e in err if i and e not in seq[i - 1][1]],
                }
            )
            if i:
                transitions[i, trace[-2]["primary"], label] += 1
        if not seq[-1][1]:
            continue
        labels = [v["primary"] for v in trace]
        final = labels[-1]
        flags = trace[-1]["raw_indicators"]
        mechanisms = {k for k, _ in flags}
        raw_flags.update(mechanisms)
        cause, direction = GUIDANCE[final]
        changes_in_content = [
            v["index"]
            for v in trace
            if v["change"].get("assertions", {}).get("removed")
        ]
        item = dict(
            document_id=did,
            line=d["index"] + 1,
            genre=d["genre"],
            initial_failure=labels[0],
            **{f"attempt_{i}_failure": labels[i] for i in range(1, 5)},
            terminal_failure=final,
            secondary_failures="|".join(sorted(mechanisms - {final})),
            candidate_repeat_count=len(repeats),
            first_repeat_attempt=min(repeats, default=""),
            cycle_detected=cycle,
            adjacent_unchanged=sum(
                seq[j][0]["decoded"] == seq[j - 1][0]["decoded"]
                for j in range(1, len(seq))
            ),
            possible_root_cause=cause,
            potential_research_direction=direction,
            confidence_in_classification="high" if final in mechanisms else "review",
            new_categories="|".join(sorted(set(labels[1:]) - {labels[0]})),
            assertions_removed_or_modified_at=",".join(map(str, changes_in_content)),
        )
        failures.append(item)
        dossiers.append({"summary": item, "source": row, "attempts": trace})
    table("unresolved", failures)
    table(
        "validation_transitions",
        [
            {"attempt": i, "previous": a, "current": b, "documents": n}
            for (i, a, b), n in sorted(transitions.items())
        ],
    )
    table("content_counts", loss)
    save(REPORT / "unresolved_evidence.json", dossiers)
    save(REPORT / "content_comparisons.json", all_changes)
    print(
        "primary",
        Counter(f["terminal_failure"] for f in failures),
        "secondary inclusive",
        raw_flags,
    )
    print(
        "cycles",
        sum(f["cycle_detected"] for f in failures),
        "persist",
        sum(
            all(f["initial_failure"] == f[f"attempt_{i}_failure"] for i in range(1, 5))
            for f in failures
        ),
    )
    print(
        "inspect",
        [f["line"] for f in failures if f["confidence_in_classification"] != "high"],
    )
