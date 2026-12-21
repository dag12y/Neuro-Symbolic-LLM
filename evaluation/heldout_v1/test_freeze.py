import pytest
from common import read, sha

from .freeze import FROZEN, GENRES, acquire, choose, family, screen
from .planning import exact_power
from .screen import Similarity, group


def test_refuse_corrupt_corpus(tmp_path):
    (tmp_path / "en_ewt-ud-train.conllu").write_text("wrong")
    with pytest.raises(ValueError, match="train"):
        acquire(tmp_path)


def test_near_and_parent():
    assert group("newsgroup-a_1234567890abcdef_ENG_1") == group(
        "newsgroup-b_1234567890abcdef_ENG_2"
    )
    assert family("email-enronsent17_01") == family("email-enronsent17_13")
    index = Similarity()
    index.matches(
        "The library opens at ten o'clock every morning except on Sundays.", add=True
    )
    assert index.matches(
        "The library opens at ten o'clock every morning except on Sunday."
    )
    assert not index.matches("Different places and times.")


def test_prior_and_internal_duplicates():
    text = "The brown fox ran away across the river."
    rows = [
        {
            "document_id": f"reviews-{p}-{i:04}",
            "source_text": t,
            "parent": f"reviews-{p}",
            "genre": "reviews",
            "family": str(p),
        }
        for i, (p, t) in enumerate(
            [
                (1, text),
                (1, "A completely new sentence in a prior document."),
                (2, text),
                (3, text.upper()),
                (4, "This sentence is new to the project."),
                (5, "This sentence is new to the project."),
            ]
        )
    ]
    pool, stats = screen(rows, {"ids": ["reviews-1-0000"], "texts": [text]})
    assert len(pool) == 1 and stats["totals"] == {
        "prior_id": 1,
        "prior_parent": 1,
        "prior_exact": 1,
        "prior_normalized": 1,
        "pool_exact": 1,
    }


def test_balanced_sampling():
    rows = [
        {"parent": str(j), "family": str(j), "genre": g, "source_text": str(i)}
        for g in GENRES
        for j in range(4)
        for i in range(4)
    ]
    assert choose(rows, 4) == choose(rows, 4)
    assert len({(x["genre"], x["family"]) for x in choose(rows, 4)}) == 20


def test_power():
    n, power = exact_power(0.04, 0.10)
    assert n == 520 and power(550) == pytest.approx(0.825960084)


@pytest.mark.skipif(not FROZEN.exists(), reason="Local frozen sample required")
def test_frozen():
    m = read(FROZEN / "dataset_manifest.json")
    assert (
        m["sample_sha256"]
        == sha(FROZEN / "sentences.jsonl")
        == "2c9ec9c844a14b6169c15cfc23888a8f66a8063ecab12d1b469013b526173bd8"
    )
    assert len({x["document_id"] for x in m["documents"]}) == 550
    assert len({x["family"] for x in m["documents"]}) == 297
