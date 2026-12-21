"""Compare observable extraction structure without scoring semantic fidelity."""

import json
import re
import unicodedata
from collections import Counter
from zipfile import ZipFile

import yaml

from research_v2.quote_repair import aligned

from .evidence import BUNDLE

FIELDS = ("assertions", "entities", "rules")
DIAGNOSES = {
    "quote": (
        "Span absent or occurrence mismatch",
        "Test explicit contiguous source offsets",
    ),
    "type": (
        "Declared participant outside allowed role types",
        "Check event vs entity and whether the catalog expresses this distinction",
    ),
    "role": (
        "Role names or order differ",
        "Inspect supported participant bindings against signature",
    ),
    "arity": (
        "Required number of arguments differs",
        "Check coordination and separate event instances",
    ),
    "reference": (
        "Reference lacks an in-scope declaration",
        "Trace antecedents and unresolved contextual pronouns",
    ),
    "empty": (
        "No extracted assertion or rule",
        "Separate fragments and missing context from omissions",
    ),
    "unsupported": (
        "Type outside the active ontology",
        "Review coverage and predicate versus type confusion",
    ),
    "predicate": (
        "Predicate outside the active catalog",
        "Review fallback representation",
    ),
    "other": ("Unclassified diagnostic", "Inspect original error and payload"),
}


def key(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def category(errors):
    if not errors:
        return "accepted"
    msg = errors[0].lower()
    for name, terms in [
        ("quote", ("occurrence", "source quote")),
        ("reference", ("unknown entity", "unknown variable", "undeclared variable")),
        ("unsupported", ("unknown type",)),
        ("role", ("argument roles", "role mismatch")),
        ("arity", (" arguments, got", "arity")),
        ("type", (": expected ", "must be ")),
        ("empty", ("at least one assertion",)),
        ("predicate", ("unknown semantic predicate",)),
    ]:
        if any(t in msg for t in terms):
            return name
    return "other"


def catalog():
    with ZipFile(BUNDLE) as z:
        relations = {}
        for n in z.namelist():
            if n.startswith("engineering/parser/ontology/") and n.endswith(".yaml"):
                relations.update(yaml.safe_load(z.read(n)).get("relations", {}))
        return relations


def literals(p):
    for i, a in enumerate(p["assertions"]):
        yield f"assertions[{i}]", a, []
    for i, r in enumerate(p["rules"]):
        for side in ("antecedents", "consequents"):
            for j, a in enumerate(r[side]):
                yield f"rules[{i}].{side}[{j}]", a, r.get("variables", [])
    for i, e in enumerate(p["entities"]):
        if e.get("symbolic_content"):
            yield f"entities[{i}].symbolic_content", e["symbolic_content"], []


def secondary(p, relations, source):
    """Flag raw signature and literal mismatches before parser normalization."""
    types = {x["id"]: x["entity_type"] for x in p["entities"]}
    issues = []
    for path, a, variables in literals(p):
        scope = types | {x["id"]: x["entity_type"] for x in variables}
        args = a["arguments"]
        if any(x["entity_id"] not in scope for x in args):
            issues.append(("reference", path))
        spec = relations.get(a["predicate"])
        if not spec or a["predicate"] == "Evaluation":
            continue
        roles = {v["name"]: v["type"].split("|") for v in spec["arguments"]}
        if len(args) != len(roles):
            issues.append(("arity", path))
        elif list(roles) != [x["role"] for x in args]:
            issues.append(("role", path))
        if any(
            v["role"] in roles
            and v["entity_id"] in scope
            and scope[v["entity_id"]] not in roles[v["role"]]
            for v in args
        ):
            issues.append(("type", path))
    for q in quotes(p):
        if source.count(q["text"]) <= q.get("occurrence", 0):
            issues.append(("quote", q["text"]))
    return issues


def quotes(x):
    if isinstance(x, list):
        for v in x:
            yield from quotes(v)
    elif isinstance(x, dict):
        if "text" in x:
            yield x
        for v in x.values():
            yield from quotes(v)


def quote_problem(source, q):
    text = q["text"]
    src = aligned(source)[0]
    needle = aligned(text)[0]
    occurrences = sum(src.startswith(needle, i) for i in range(len(src)))
    if occurrences > 1:
        return "ambiguous"
    if text in source:
        return "occurrence"
    if text.casefold() in source.casefold():
        return "case"
    if unicodedata.normalize("NFC", text) in unicodedata.normalize("NFC", source):
        return "unicode"
    if " ".join(text.split()) in " ".join(source.split()):
        return "whitespace"
    if occurrences:
        return "typography"
    if any(
        n not in re.findall(r"\d[\d,.]*", source)
        for n in re.findall(r"\d[\d,.]*", text)
    ):
        return "number changed"
    if "/no_think" in text:
        return "added control text"

    def strip(s):
        return re.sub(r"[^\w]", "", s.casefold())

    if "..." in text:
        return "inserted ellipsis"
    if strip(text) in strip(source):
        return "punctuation"
    words = iter(re.findall(r"\w+", source.casefold()))
    if all(t in words for t in re.findall(r"\w+", text.casefold())):
        return "omitted words / disjoint spans"
    return "added words or paraphrase / unsupported"


def diagnosed_quote(p, msg):
    node = p
    for part in re.findall(r"\w+", msg.split()[0]):
        node = node[int(part) if part.isdigit() else part]
    return node


def anchor(e):
    return key(e.get("mention") or [e.get("content"), e.get("evidence")])


def canonical(p):
    """Normalize unique grounded entity IDs and unordered top-level collections only."""
    ids = {e["id"]: anchor(e) for e in p["entities"]}
    if len(set(ids.values())) != len(p["entities"]) or any(
        r.get("variables") for r in p["rules"]
    ):
        return None

    def clean(x):
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, dict):
            return {
                k: ids.get(v, v) if k in ("id", "entity_id") else clean(v)
                for k, v in x.items()
            }
        return x

    data = clean(p)
    for field in FIELDS:
        data[field].sort(key=key)
    return data


def relation(left, right):
    if not left or not right:
        return (
            "experiment_only"
            if right
            else ("baseline_only" if left else "both_rejected")
        )
    a, b = left["extraction"], right["extraction"]
    if a == b:
        return "identical"
    norm = canonical(a)
    if norm is not None and norm == canonical(b):
        return "identical_normalized"
    return "changed_uncertain"


def features(p):
    names = {e["id"]: anchor(e) for e in p["entities"]}
    literals_list = [a for _, a, _ in literals(p)]

    def args(a):
        return [
            (x["role"], names.get(x["entity_id"], x["entity_id"]))
            for x in a["arguments"]
        ]

    def pred(a):
        return [a["predicate"], a.get("relation")]

    out = {
        "predicate": [pred(a) for a in literals_list],
        "roles": [[role for role, _ in args(a)] for a in literals_list],
        "participant": [x for a in literals_list for _, x in args(a)],
        "binding": [args(a) for a in literals_list],
        "relationship": [[pred(a), args(a)] for a in literals_list],
        "evidence": [a.get("evidence") for a in literals_list],
        "mentions": [anchor(e) for e in p["entities"]],
        "entity_type": [(anchor(e), e["entity_type"]) for e in p["entities"]],
        "implicit": [
            e
            for e in p["entities"]
            if e.get("origin") == "implicit"
            or e.get("symbolic_content")
            or e.get("content")
        ],
        "rule": p["rules"],
    }
    for k in ("polarity", "modality", "factuality"):
        out[k] = [a.get(k) for a in literals_list]
    return {k: Counter(map(key, v)) for k, v in out.items()}


def matched_fields(p):
    """Inspect attribute changes only for unique grounded entities or relations."""
    names = {e["id"]: anchor(e) for e in p["entities"]}
    fields = {}
    duplicates = set()
    for e in p["entities"]:
        label = ("entity", anchor(e))
        if label in fields:
            duplicates.add(label)
        fields[label] = {"entity_type": e["entity_type"]}
    for a in p["assertions"]:
        args = [(x["role"], names.get(x["entity_id"])) for x in a["arguments"]]
        if any(ref is None or ("entity", ref) in duplicates for _, ref in args):
            continue
        label = ("assertion", key([a["predicate"], a.get("relation"), args]))
        if label in fields:
            duplicates.add(label)
        fields[label] = {
            k: a.get(k) for k in ("polarity", "modality", "factuality", "evidence")
        }
    return {k: v for k, v in fields.items() if k not in duplicates}


def modifications(a, b):
    before, after = features(a), features(b)
    flags = [k + "_changed" for k in before if before[k] != after[k]]
    x, y = matched_fields(a), matched_fields(b)
    flags.extend(
        sorted(
            {
                "matched_" + field + "_changed"
                for k in x.keys() & y.keys()
                for field in x[k]
                if x[k][field] != y[k][field]
            }
        )
    )
    flags.extend(k + "_reduced" for k in FIELDS if len(a[k]) > len(b[k]))
    if len(a["assertions"]) and len(b["assertions"]) * 2 <= len(a["assertions"]):
        flags.append("at_least_half_fewer_assertions")
    if any(
        n > 1 and n > after["relationship"][k]
        for k, n in before["relationship"].items()
    ):
        flags.append("possible_duplicate_removal")
    delta = {}
    for k in before:
        if before[k] != after[k]:
            delta[k] = {
                "removed": list((before[k] - after[k]).elements()),
                "added": list((after[k] - before[k]).elements()),
            }
    return flags, delta
