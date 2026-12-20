"""Generate independent reader packets. Never distribute the private directory."""

import argparse
import csv
import json
import random
import secrets
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from archive import ARMS, OUT, REPORT, fp, require, save
from diagnostics import ontology
from trajectories import load, steps

HERE = Path(__file__).resolve().parent
VERSION = "Meaning-1.0"
DIMS = [
    "entities",
    "predicates",
    "binding",
    "grounding",
    "completeness",
    "supported",
    "logic",
    "usefulness",
]
NOTES = ["facts", "missing", "unsupported", "notes"]
FIXED = ["document", "candidate", "revision", "rubric"]
CORE = FIXED + DIMS + ["critical", "certainty"] + NOTES


def projection(value):
    """Hide generation confidence. Preserve multiplicity, order, bindings and logical context."""
    if isinstance(value, dict):
        return {k: projection(v) for k, v in value.items() if k != "confidence"}
    if isinstance(value, list):
        return [projection(x) for x in value]
    return value


def inventory(docs):
    data = {}
    outputs = {}
    diagnostics = {}
    for d in docs:
        did = d["row"]["document_id"]
        entry = {
            "source": d["row"],
            "genre": d["genre"],
            "arms": {},
            "loss": [],
            "tags": [],
        }
        data[did] = entry
        for a in ARMS:
            r = d["arms"][a]
            if not r["accepted"]:
                entry["arms"][a] = None
                continue
            ext = r["accepted"]["extraction"]
            obj = projection(ext)
            cid = fp([did, obj])
            outputs[cid] = (did, obj)
            seq = steps(d, a)
            raw = seq[-1][0]["decoded"]
            entry["arms"][a] = {"id": cid, "depth": len(seq) - 1, "exact": fp(ext)}
            if len(raw["assertions"]) < len(seq[0][0]["decoded"]["assertions"]):
                entry["loss"].append(a)
                for c, _ in seq[:-1]:
                    x = projection(c["decoded"])
                    token = fp([did, x])
                    diagnostics[token] = (did, x)
                    entry.setdefault("diagnostic", {}).setdefault(token, []).append(
                        [a, c["attempt"]]
                    )
        aa = entry["arms"]
        if aa["B0"]:
            entry["tags"].append("control")
        elif aa["B1"] and aa["B2"]:
            entry["tags"].append("joint")
        elif aa["B1"] or aa["B2"]:
            entry["tags"].append("discordant")
        if aa["B5"] and aa["B5"]["depth"] >= 2:
            entry["tags"].append("late")
        if entry["loss"]:
            entry["tags"].append("reduction")
    return data, outputs, diagnostics


def select(data, seed):
    rng = random.Random(seed)
    strata = defaultdict(list)
    for did, d in data.items():
        tags = set(d["tags"])
        group = (
            "priority"
            if tags & {"discordant", "reduction", "late"}
            else next(iter(sorted(tags)), "unavailable")
        )
        strata[group, d["genre"]].append(did)
    pilot = set()
    for (group, genre), ids in sorted(strata.items()):
        n = (
            len(ids)
            if group == "priority"
            else min(len(ids), {"joint": 1, "control": 2, "unavailable": 0}[group])
        )
        pilot.update(rng.sample(sorted(ids), n))
        for did in ids:
            data[did].update(
                stratum=[group, genre], inclusion=n / len(ids), pilot=did in pilot
            )
    return pilot


def quotes(items):
    return " · ".join(
        "“" + q["text"] + "” (copy " + str(q.get("occurrence", 0) + 1) + ")"
        for q in items
    )


def phrase(a, default_status="asserted"):
    relation = a.get("relation") or a["predicate"]
    if a["predicate"] == "Evaluation":
        relation += " [open relation]"
    bindings = ", ".join(v["role"] + " → " + v["entity_id"] for v in a["arguments"])
    status = " · ".join(
        [
            a.get("polarity", "positive"),
            a.get("factuality", default_status),
            a.get("modality", "none"),
        ]
    )
    return (
        f"{relation} ({bindings})\n{status}"
        + ("\nEvidence  " + quotes(a["evidence"]) if a.get("evidence") else "")
        + (
            "\nAlternatives  " + ", ".join(a["alternatives"])
            if a.get("alternatives")
            else ""
        )
    )


def render(doc, obj):
    entities = []
    claims = []
    rules = []
    for e in obj["entities"]:
        mention = (
            quotes([e["mention"]])
            if e.get("mention")
            else "implicit · "
            + str(e.get("content", ""))
            + " "
            + quotes(e.get("evidence", []))
        )
        entities.append(
            f"{e['id']} · {e['entity_type']}"
            + (" · " + e["kind"] if e.get("kind") else "")
            + "  "
            + mention
        )
        if e.get("symbolic_content"):
            claims.append(
                "Inside proposition "
                + e["id"]
                + "\n"
                + phrase(e["symbolic_content"], "hypothetical")
            )
    claims.extend(phrase(a) for a in obj["assertions"])
    for i, r in enumerate(obj.get("rules", []), 1):
        variables = ", ".join(
            v["id"] + " · " + v["entity_type"] for v in r.get("variables", [])
        )
        rules.append(
            f"Rule {i} · {r['scope']} " + variables + "\n" + quotes(r["evidence"])
        )
        for side, title in [("antecedents", "IF"), ("consequents", "THEN")]:
            claims.extend(f"Rule {i} · {title}\n" + phrase(a) for a in r[side])
    return {
        "text": doc["source_text"],
        "context": doc.get("context", ""),
        "entities": entities,
        "claims": claims,
        "rules": rules,
    }


def anonymous(data, pool, seed):
    rng = random.Random(seed)

    def token():
        return f"{rng.getrandbits(64):016x}"

    docs = {d: "D-" + token() for d in sorted(data)}
    cards = []
    answers = {}
    for cid, (did, obj) in sorted(pool.items()):
        view = render(data[did]["source"], obj)
        item = dict(
            document=docs[did],
            candidate="C-" + token(),
            rubric=VERSION,
            revision="V-" + fp([seed, VERSION, view])[:16],
            **view,
        )
        answers[item["candidate"]] = dict(
            **{k: item[k] for k in FIXED}, id=cid, did=did, count=len(item["claims"])
        )
        cards.append(item)
    rng.shuffle(cards)
    require(
        len(answers) == len(pool) and len(set(docs.values())) == len(data),
        "opaque ID collision",
    )
    return cards, answers


def human_text(c):
    return "\n\n".join(
        [
            c["document"] + "   " + c["candidate"],
            c["text"],
            c["context"],
            "Entities",
            *c["entities"],
            *c["rules"],
            *[f"S{i}  {x}" for i, x in enumerate(c["claims"], 1)],
        ]
    )


def packet(dest, cards, glossary):
    dest.mkdir(parents=True, exist_ok=True)
    guide = (HERE / "guide.txt").read_text()
    payload = (
        json.dumps(
            {"cards": cards, "guide": guide, "glossary": glossary}, ensure_ascii=True
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    html = (HERE / "review.html").read_text().replace("PACKET_JSON", payload)
    (dest / "review.html").write_text(html)
    (dest / "instructions.txt").write_text(
        guide + "\n\nGlossary\n" + "\n".join(glossary)
    )
    (dest / "cards.txt").write_text(
        "\n\n" + "\n\n────────────────────\n\n".join(map(human_text, cards))
    )
    fields = CORE + [
        "S" + str(i + 1) for i in range(max(len(c["claims"]) for c in cards))
    ]
    with (dest / "ratings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: c[k] for k in FIXED} for c in cards)


def build(docs, readers):
    data, pool, extra = inventory(docs)
    private = OUT / "private"
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    secret = private / "seed"
    if not secret.exists():
        secret.write_text(secrets.token_hex(32))
    seed = secret.read_text().strip()
    pilot = select(data, seed)
    save(private / "inventory.json", data)
    catalog = ontology()
    glossary = []
    for name, s in sorted(catalog.items()):
        roles = ", ".join(a["name"] + " → " + a["type"] for a in s["arguments"])
        glossary.append(
            f"{name} ({roles}) — " + " ".join(s["extraction_instruction"].split())
        )
    counts: dict[str, object] = {}
    for j in range(1, readers + 1):
        reader = f"reader-{j}"
        for kind, group in [("primary", pool), ("diagnostic", extra)]:
            cards, mapping = anonymous(data, group, seed + reader + kind)
            for label in ["pilot", "complete"] if kind == "primary" else ["supplement"]:
                batch = [
                    c
                    for c in cards
                    if label != "pilot" or mapping[c["candidate"]]["did"] in pilot
                ]
                random.Random(seed + reader + label).shuffle(batch)
                root = OUT / "readers" / reader / label
                packet(root, batch, glossary)
                handoff = OUT / "handoff" / reader / label
                handoff.mkdir(parents=True, exist_ok=True)
                with ZipFile(handoff / "review.zip", "w") as z:
                    for file in [
                        "review.html",
                        "instructions.txt",
                        "ratings.csv",
                        "cards.txt",
                    ]:
                        z.writestr(
                            ZipInfo(file),
                            (root / file).read_bytes(),
                            compress_type=ZIP_DEFLATED,
                        )
                save(
                    private / f"{reader}-{label}.json",
                    {
                        "rubric": VERSION,
                        "reader": reader,
                        "package": label,
                        "ids": {c["candidate"]: mapping[c["candidate"]] for c in batch},
                    },
                )
                selected = {mapping[c["candidate"]]["did"] for c in batch}
                counts[label] = {
                    "documents": len(selected),
                    "cards": len(batch),
                    "claims": sum(len(c["claims"]) for c in batch),
                    "genres": Counter(data[i]["genre"] for i in selected),
                    "tags": Counter(t for i in selected for t in data[i]["tags"]),
                }
    counts["full_sources"] = len(data)
    counts["accepted_rows"] = sum(
        bool(r) for d in data.values() for r in d["arms"].values()
    )
    counts["exact_distinct"] = sum(
        len({v["exact"] for v in d["arms"].values() if v}) for d in data.values()
    )
    counts["sampling"] = {
        "/".join(e["stratum"]): {
            "probability": e["inclusion"],
            "size": sum(v["stratum"] == e["stratum"] for v in data.values()),
        }
        for e in data.values()
    }
    save(REPORT / "workload.json", counts)
    print(counts)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--readers", type=int, default=2)
    build(load(), args.parse_args().readers)
