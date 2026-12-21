"""Freeze the stratified English Web Treebank sentence sample before generation."""

import argparse
import json
import random
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from common import check, fingerprint, read, sha, write

from .screen import BASE, GENRES, SEED, Similarity, group, normalize

REV = "6b021622f3ab7902730f313fa5955a8b8cdd52b8"
REPO = "UniversalDependencies/UD_English-EWT"
FILES = {
    "en_ewt-ud-train.conllu": "fa6b2c9fc048273ee52f9609bcdc5880df366b6b72847e01a353259ea78c2a37",
    "en_ewt-ud-dev.conllu": "ebd876f58675824910a380e1c28145739856a0d595fc44851d577d0e7047f356",
    "en_ewt-ud-test.conllu": "5b5df91ca23677345b941dc58d81617753e0d2d8bee12094e2a25cead3c18973",
    "LICENSE.txt": "b3d1b0f4c6ae151f7eb78738f46ebd5ee140f8a7f76501ba26af123140d35ae7",
    "README.md": "4827131e4a0653951a4a0bb8c32c28c5ddf76b1c7d04a9a5f317b641fa32f032",
}
FROZEN = BASE / "frozen"
CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"
)


def acquire(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists():
            with urlopen(
                f"https://raw.githubusercontent.com/{REPO}/{REV}/{name}", timeout=300
            ) as stream:
                raw = stream.read()
            check(sha(raw) == digest, name)
            path.write_bytes(raw)
        check(sha(path) == digest, name)


def family(parent):
    if parent.startswith("weblog-"):
        return parent.split("_", 2)[0] + "_" + parent.split("_", 2)[1]
    if parent.startswith("email-"):
        return parent.split("_")[0]
    if parent.startswith("newsgroup-"):
        return parent.rsplit("_", 4)[0].casefold()
    return group(parent)


def corpus(folder):
    records = []
    linked: dict = defaultdict(set)
    for name in FILES:
        if not name.endswith("conllu"):
            continue
        parent = ""
        for block in (folder / name).read_text().strip().split("\n\n"):
            fields = dict(
                s[2:].split(" = ", 1)
                for s in block.splitlines()
                if s.startswith("# ") and " = " in s
            )
            parent = fields.get("newdoc id", parent)
            did = fields["sent_id"]
            check(parent == did.rsplit("-", 1)[0], "Unrecognized parent")
            records.append(
                {
                    "document_id": did,
                    "source_text": fields["text"],
                    "genre": did.split("-")[0],
                    "split": name.split("-")[-1].split(".")[0],
                    "parent": parent,
                    "family": family(parent),
                }
            )
            if parent.startswith("newsgroup-"):
                linked[group(parent)].add(family(parent))
    # Coalesce forums containing the same thread identifier, including cross-posts.
    aliases = {r["family"]: r["family"] for r in records}
    for forums in linked.values():
        roots = {aliases[f] for f in forums}
        if len(roots) > 1:
            aliases = {k: min(roots) if v in roots else v for k, v in aliases.items()}
    for r in records:
        r["family"] = aliases[r["family"]]
    check(
        len(records) == len({r["document_id"] for r in records}) == 16622,
        "Corpus cardinality",
    )
    return records


def screen(rows, history):
    ids = set(history["ids"])
    prior = set(history["texts"])
    for r in rows:
        if r["document_id"] in ids:
            prior.add(r["source_text"])
    old = {normalize(t) for t in prior}
    near = Similarity()
    for t in sorted(prior):
        near.matches(t, add=True)
    parents = {k.rsplit("-", 1)[0] for k in ids}
    families = {
        r["family"]
        for r in rows
        if r["parent"] in parents or normalize(r["source_text"]) in old
    }
    pool = []
    exact: set = set()
    normalized: set = set()
    duplicates = Similarity()

    def reason(r):
        t = r["source_text"]
        if r["document_id"] in ids:
            return "prior_id"
        if t in prior:
            return "prior_exact"
        if normalize(t) in old:
            return "prior_normalized"
        if r["parent"] in parents:
            return "prior_parent"
        if r["family"] in families:
            return "prior_family"
        if not 20 <= len(t) <= 600 or not any(c.isalpha() for c in t):
            return "length_or_nonalpha"
        if CONTACT.search(t):
            return "contact_pattern"
        if near.matches(t):
            return "prior_near"
        if t in exact:
            return "pool_exact"
        if normalize(t) in normalized:
            return "pool_normalized"
        if duplicates.matches(t):
            return "pool_near"
        return None

    excluded: dict = defaultdict(Counter)
    for r in rows:
        why = reason(r)
        if why:
            excluded[r["genre"]][why] += 1
        else:
            t = r["source_text"]
            exact.add(t)
            normalized.add(normalize(t))
            duplicates.matches(t, add=True)
            pool.append(r)
    return pool, {
        "exclusive_in_order": excluded,
        "totals": sum(excluded.values(), Counter()),
        "prior_ids_in_corpus": len(ids.intersection(r["document_id"] for r in rows)),
        "prior_families": len(families),
        "eligible": len(pool),
        "eligible_by_genre": Counter(r["genre"] for r in pool),
    }


def choose(pool, quota=110):
    rng = random.Random(SEED)
    selected = []
    for genre in GENRES:
        buckets: dict = defaultdict(lambda: defaultdict(list))
        for row in pool:
            if row["genre"] == genre:
                buckets[row["family"]][row["parent"]].append(row)
        used: Counter = Counter()
        picked: list = []
        while len(picked) < quota:
            keys = sorted(k for k in buckets if any(buckets[k].values()))
            check(keys, "Insufficient eligible " + genre)
            rng.shuffle(keys)
            for family_id in keys[: quota - len(picked)]:
                by_parent = buckets[family_id]
                parents = sorted(k for k, v in by_parent.items() if v)
                rng.shuffle(parents)
                parent = min(parents, key=lambda k: used[k])
                used[parent] += 1
                picked.append(
                    by_parent[parent].pop(rng.randrange(len(by_parent[parent])))
                )
        # Match neighboring lengths, randomize orientation and pair order.
        picked.sort(key=lambda r: len(r["source_text"]))
        pairs = [picked[i : i + 2] for i in range(0, quota, 2)]
        rng.shuffle(pairs)
        for pair in pairs:
            rng.shuffle(pair)
            selected.append(pair)
    rng.shuffle(selected)
    return [r for pair in selected for r in pair]


def stats(rows):
    def lengths(s):
        values = [len(r["source_text"]) for r in s]
        return {
            "n": len(s),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "max": max(values),
        }

    return {
        k: lengths([r for r in rows if r["document_id"].startswith(k + "-")])
        for k in GENRES
    } | {"all": lengths(rows)}


def freeze(folder, history):
    acquire(folder)
    rows = corpus(folder)
    pool, report = screen(rows, history)
    chosen = choose(pool)
    model = [
        {
            "document_id": r["document_id"],
            "source_text": r["source_text"],
            "corpus_id": "universal_dependencies_en_ewt",
        }
        for r in chosen
    ]
    sample = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in model).encode()
    docs = [
        {k: v for k, v in r.items() if k != "source_text"}
        | {
            "sha256": sha(r["source_text"]),
            "normalized": sha(normalize(r["source_text"])),
            "worker": i % 2,
            "shard": (i // 2 + i % 2) % 2,
        }
        for i, r in enumerate(chosen)
    ]
    report.update(
        pool=len(rows),
        history_keys=fingerprint([history["ids"], history["texts"]]),
        development=stats(history["development"]),
        selected=stats(chosen),
        parents=len({x["parent"] for x in docs}),
        family_counts={
            g: len({r["family"] for r in docs if r["genre"] == g}) for g in GENRES
        },
        split=Counter(x["split"] for x in docs),
    )
    manifest = {
        "sample_sha256": sha(sample),
        "seed": SEED,
        "documents": docs,
        "source": REPO,
        "release": "r2.19",
        "commit": REV,
        "files": FILES,
        "license": "CC BY-SA 4.0",
    }
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        target = Path(tmp) / "frozen"
        target.mkdir()
        (target / "sentences.jsonl").write_bytes(sample)
        write(target / "dataset_manifest.json", manifest)
        write(target / "screening.json", report)
        (target / "LICENSE-EWT.txt").write_bytes((folder / "LICENSE.txt").read_bytes())
        (target / "NOTICE.txt").write_text(
            f"English Web Treebank · Universal Dependencies r2.19\nhttps://github.com/{REPO}/tree/{REV}\nSentence text selected from train, dev and test. Syntactic annotations omitted. Database selection under CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/\n"
            + (folder / "README.md")
            .read_text()
            .split("# License/Copyright")[1]
            .split("# Structure")[0]
        )
        if FROZEN.exists():
            check(
                all(
                    (FROZEN / p.name).read_bytes() == p.read_bytes()
                    for p in target.iterdir()
                ),
                "Frozen data drift",
            )
        else:
            target.rename(FROZEN)
    print(sha(sample), report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--acquire-only", action="store_true")
    args = cli.parse_args()
    if args.acquire_only:
        acquire(BASE / "corpus")
    else:
        freeze(BASE / "corpus", read(BASE / "history.json"))
