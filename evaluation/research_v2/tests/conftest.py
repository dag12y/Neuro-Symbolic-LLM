import sys

import pytest
from common import ROOT
from research_v2.framework import production
from research_v2.pins import extract

# Pytest adds the repository root, whose metrics package shadows the evaluation module.
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def runtime():
    base = ROOT / ".local/research_v2/test-sources"
    extract(base)
    return production(base / "engineering")


@pytest.fixture
def example():
    row = {
        "document_id": "sample",
        "source_text": "Rain fell.",
        "corpus_id": "synthetic",
    }
    raw = {
        "entities": [
            {"id": "rain", "entity_type": "Event", "mention": {"text": "Rain"}}
        ],
        "assertions": [
            {
                "predicate": "Event",
                "arguments": [{"role": "event_id", "entity_id": "rain"}],
                "confidence": 1.0,
                "evidence": [{"text": "Rain fell."}],
            }
        ],
        "rules": [],
    }
    return row, {"run_discourse": False}, raw
