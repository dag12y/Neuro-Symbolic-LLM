"""Optional offline regression against the private matched teacher study."""

import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from parser.ontology.catalog import load_manifest_catalog
from parser.semantic.backends import OllamaBackend
from parser.semantic.semantic_parser import (
    ReferenceSemanticParser,
    SemanticParseError,
    SemanticParserConfig,
)
from scripts.benchmark_parser_corrections import _file_digest, _json_hash
from scripts.e5_evaluation_support import load_cases


def test_revised_teacher_archive():
    if not os.getenv("TEACHER_BASELINE") or not os.getenv("REVISED_ARCHIVE"):
        pytest.skip(
            "Set TEACHER_BASELINE and REVISED_ARCHIVE to the private study ZIPs"
        )

    contract, cases = load_cases(Path(os.environ["TEACHER_BASELINE"]))
    archive = Path(os.environ["REVISED_ARCHIVE"])
    assert (
        _file_digest(archive)
        == "e775e061c9904d317c349563468288d4df986a7a57344d2eb0b3c78c32649a6b"
    )
    catalog, _ = load_manifest_catalog()
    counts: Counter[str] = Counter()
    with ZipFile(archive) as saved:
        manifest = json.loads(saved.read("manifest.json"))
        assert manifest["model"] == contract["model_revision"]
        for case in cases:
            client = Mock()
            parser = ReferenceSemanticParser(
                config=SemanticParserConfig(
                    model_name=contract["model"], correction_strategy="revised"
                ),
                backend=OllamaBackend(
                    client=client,
                    num_ctx=32768,
                    think=False,
                    temperature=0.0,
                    max_output_tokens=10000,
                ),
                model_revision=contract["model_revision"],
                catalog=catalog,
                require_structured_output=True,
            )
            if case.key in manifest["e1"]:
                result = parser.retry_rejected(case.state)
                client.generate.assert_not_called()
                assert result.document.document_id == manifest["e1"][case.key]
                assert any(
                    r.kind == "deterministic_repair" for r in result.provenance.repairs
                )
                counts["repaired"] += 1
                continue

            # The study used these directory names for the guided arm.
            folder = f"shard-{case.shard}/{case.key}/E10/"
            receipt = json.loads(saved.read(folder + "response.json"))
            decision = json.loads(saved.read(folder + "decision.json"))
            assert decision["original"] == case.state.model_dump(mode="json")
            client.generate.return_value = receipt
            if decision["accepted"]:
                result = parser.retry_rejected(case.state)
                assert result.model_dump(mode="json") == decision["result"]
                counts["corrected"] += 1
            else:
                with pytest.raises(SemanticParseError) as exc:
                    parser.retry_rejected(case.state)
                assert exc.value.kind == decision["terminal"]
                assert (
                    exc.value.correction.model_dump(mode="json")
                    == decision["unresolved"]
                )
                counts["unresolved"] += 1
            client.generate.assert_called_once()
            assert (
                _json_hash(client.generate.call_args.kwargs)
                == receipt["request_sha256"]
            )
            counts["calls"] += 1
    assert counts == {"repaired": 5, "calls": 60, "corrected": 17, "unresolved": 43}
