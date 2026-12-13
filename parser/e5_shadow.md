# Previous constrained teacher baseline

The standalone shadow API reproduces the historical control for the
[matched comparison](correction_experiment.md#matched-teacher-comparison).
It never writes production output. For teacher export with original extraction
guidance, use the [revised loop](README.md#revised-teacher-correction-loop).
The historical class and filenames remain stable for replay.

The control routes and extracts once with no semantic checker. For an
initial rejection it verifies both attempt counters, ontology versions
and matching validation errors. It validates deterministic edits on a copy
and rejects edits requiring rule deduplication or pronoun substitution in
a rule. On abstention or failure it makes one ontology-constrained request
with the original JSON and errors, using the shorter correction prompt.
A malformed or truncated response retains the preceding candidate.
Transport failures propagate. The evaluator journals pending requests
separately from completed receipts.

## Setup and use

Run from the repository root with Python 3.12 and Git access to the dependencies declared in pyproject.toml. A compatible CPU PyTorch build is sufficient for replay.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,ollama]'
python -m pytest -q tests/unit/test_deterministic_repair.py tests/unit/test_ontology_generation_schema.py tests/unit/test_e5_shadow.py -k 'not historical_gate'
```

For shadow evaluation, supply a structured backend and a SourceDocument. Calling the function below with a live backend invokes the model for initial generation and possibly correction.

```python
from parser.ontology.catalog import DEFAULT_BUNDLE_MANIFEST, load_manifest_catalog
from parser.semantic.e5_shadow import E5Shadow
from parser.semantic.semantic_parser import SemanticParserConfig

def evaluate_document(backend, document):
    catalog, _ = load_manifest_catalog(DEFAULT_BUNDLE_MANIFEST)
    shadow = E5Shadow(
        backend=backend,
        catalog=catalog,
        config=SemanticParserConfig(model_name="qwen3:8b"),
    )
    return shadow.parse_document(document)
```

For an initial rejection use `shadow.replay(state)` instead. Inspect `terminal`, `result`, `original`, `repairs`, `repair_errors`, `blocked_cleanup`, `unresolved` and `diagnostic`. Accepted replacements may carry a `content_dropped` repair in result provenance. The in-memory API has no persistent request journal.

## Reproduce the archived checks

The three original ZIPs are external research data. Obtain authorized access to the unmodified archives and set ARCHIVES to their directory. They contain source text and model responses. Keep inputs and outputs outside Git.

| Archive | SHA-256 |
|---|---|
| m5c4-results-full-qwen-100-artifacts.zip | `b95f6dc62b0e3049b99f936a39eae983ea39a33adb3b027f71cc3005f3ea01ef` |
| e2-full-artifacts.zip | `f7b8036e13a56148c3004004b6798bcc0208b027b958aefbed44e52e03788f12` |
| e9-full-artifacts.zip | `c8bd469c7f44e0ede3249396c7c5296b2d2861e469b5ff205038b515c321b6c3` |

```bash
export E5_BASELINE="${ARCHIVES:?Set ARCHIVES}/m5c4-results-full-qwen-100-artifacts.zip"
export E5_E2="$ARCHIVES/e2-full-artifacts.zip"
python -m pytest -q -rs tests/unit/test_e5_shadow.py::test_historical_gate
OUT=$(mktemp -d)
python -m scripts.evaluate_e5_shadow --archive "$E5_BASELINE" \
  --reference "$ARCHIVES/e9-full-artifacts.zip" --output "$OUT"
cat "$OUT/summary.json"
```

The historical test checks the earlier saved responses. The second command
verifies the later archive through the constrained replacement, including
prompt hashes, decisions and errors. Both reproduced 35 initial successes,
five deterministic recoveries and 11 further recoveries. The accepted IDs
matched. One accepted extraction differed in a temporal assertion. The
runner recognizes the exact configuration migration that made seven
implicit budgets explicit. Other configuration drift still fails verification.

## Optional live evaluation on Kaggle

Only run with approval for new inference. Mount the baseline ZIP, set E5_BASELINE to its path and use a dedicated output directory. Start one Ollama 0.40.21 server with qwen3:8b digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`. Provision a 24,576-token context. The saved contract supplies temperature zero, thinking disabled, no explicit seed and a 10,000-token output cap.

```bash
python -m scripts.evaluate_e5_shadow --archive "${E5_BASELINE:?}" \
  --live-host http://127.0.0.1:11434 --output /kaggle/working/e5-shadow
```

Both shards run sequentially. Initial extractions remain frozen. Use either --reference or --live-host. Preserve e5-identity.json, summary.json and each case's decision.json, E2.json and any E2.pending marker. Resume using the same directory and command. Completed receipts count toward recorded_calls even on replay. An interrupted dispatch without a receipt remains unresolved for manual investigation. Never share a journal between workers.

## Provenance and limits

The selected research sources were aa256ee (deterministic repair), 8be4157 (constrained schema), e01f8ad (historical composition), dcac3d5 (request metering) and c3c5082 (journal and live reference), with results documented at 7094959. These identify the separate research history. This branch contains the selected components and can run without that checkout.

Structural validity does not establish semantic correctness. Count checks miss changed roles and omissions with stable counts. Before production consideration, evaluate an independent held-out set with blinded review of predicates, participant identity, argument roles, types, negation, unsupported claims and lost information. Compare paired semantic outcomes and cost with Task B. No live deployment or generalization claim follows from this replay.
