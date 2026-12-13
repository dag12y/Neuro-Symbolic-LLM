# E5 Shadow Integration

E5 is an opt-in strategy for evaluating rejected teacher extractions. Task B remains the default. The shadow API returns a decision to its caller and has no exporter or production CLI integration.

## Why evaluate E5?

On 100 frozen English Web Treebank training documents, E5 retained the same accepted documents as constrained correction alone and saved five requests. The deterministic gate can resolve some errors without inference. E9 accepted more documents, but its later stages required 50 more requests than E5. E5 offers a simpler one-request limit for a controlled comparison.

| Historical strategy | Structurally accepted / 100 | Correction requests |
|---|---:|---:|
| Initial extraction | 35 | 0 |
| Task B, budget 1 | 46 | 65 |
| Task B, budget 3 | 49 | 173 |
| E2 constrained replacement alone | 51 | 65 |
| E5 deterministic gate then E2 | 51 | 60 |
| E9 including later research stages | 60 | 110 |

These counts exclude routing and initial extraction. See the [Task B evaluation](correction_experiment.md) for baseline methodology. The historical E5 comparison composed saved outcomes. A later live run also executed the E5 stages before testing other strategies. Only those first two stages are used in this integration.

## Decision path

```mermaid
flowchart TD
    A[Task B initial extraction] --> B{Valid?}
    B -->|Yes| C[Keep unchanged]
    B -->|Replayable rejection| D[E1 repair a copy]
    B -->|Other failure| H[Propagate failure]
    D --> E{Edited, valid and safe?}
    E -->|Yes| F[Accept E1]
    E -->|No| G[One E2 request with original JSON and errors]
    G --> I{Full validation passes?}
    I -->|Yes| J[Accept E2]
    I -->|No| K[Record unresolved]
```

1. [E5Shadow](semantic/e5_shadow.py) copies the supplied config. It gives the ordinary teacher zero structural retries and the constrained teacher one. Routing follows the config. Semantic checking stays off. Neither budget changes the caller's config.
2. A saved initial rejection must have both attempt counters equal to one, the active ontology versions and matching recomputed validation errors. Use the same aliases, source and routing context. Standalone replay assumes a trusted CorrectionState. The archive runner additionally verifies file and request identities.
3. [E1](semantic/deterministic_repair.py) edits a copy and fully validates changes. Cleanup marked `rule_duplicate` or `pronoun_in_rule` prevents E1 acceptance.
4. If E1 abstains, fails validation or triggers a guard, discard its candidate. [E2](semantic/ontology_generation_schema.py) uses the existing structural correction prompt with the **original failed JSON and its original errors**. Only the structural replacement schema is constrained. Runtime checks still resolve references, types, signatures, scope and source quotes.
5. Stop after this replacement. A validation failure retains the replacement and its errors. A malformed response or output-limit truncation retains the last usable candidate. Transport failures propagate. The evaluator journals dispatch and response separately so an uncertain request is never automatically resent.

## Setup and use

Run from the repository root with Python 3.12 and Git access to the dependencies declared in pyproject.toml. A compatible CPU PyTorch build is sufficient for replay.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,ollama]'
python -m pytest -q tests/unit/test_deterministic_repair.py tests/unit/test_ontology_generation_schema.py tests/unit/test_e5_shadow.py -k 'not historical_gate'
```

For application use, supply a structured backend and a SourceDocument. Calling the function below with a live backend invokes the model for initial generation and possibly correction.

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

The historical test uses the older E2 responses and checks accepted extraction objects, allowing different repair provenance for E1. It skips when the two environment variables are absent. The second command verifies the later run's initial accepted bytes, case states, native requests, prompt fingerprints, validated results, terminal decisions and errors through E2. It does not execute later stages.

**Integration verification.** Both archives reproduced 35 initial successes, 5 E1 recoveries and 11 further E2 recoveries. Of 60 correction requests represented by receipts, 48 failed validation and one truncated. The two response sets agreed on all 51 accepted IDs and all 60 prompt hashes. The validated extraction objects matched for 50 of 51 acceptances. In the Titanic question the later response omitted a temporal assertion, reducing the raw assertion count from five to four. The later receipts recorded 55,112 input and 52,947 output tokens. Replay made no fresh inference calls.

The focused E1, E2 and E5 selection passed 84 tests with archive access. The broader parser, catalog, correction and export selection passed 296 including the focused tests. Synthetic tests exercise endpoint identity, completed response replay, pending dispatch, mismatched hashes, malformed output and transport failure.

## Optional live evaluation on Kaggle

Only run with approval for new inference. Mount the baseline ZIP, set E5_BASELINE to its path and use a dedicated output directory. Start one Ollama 0.40.21 server with qwen3:8b digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`. Provision a 24,576-token context. The saved contract supplies temperature zero, thinking disabled, no explicit seed and a 10,000-token output cap.

```bash
python -m scripts.evaluate_e5_shadow --archive "${E5_BASELINE:?}" \
  --live-host http://127.0.0.1:11434 --output /kaggle/working/e5-shadow
```

Both shards run sequentially. Initial extractions remain frozen. Use either --reference or --live-host. Preserve e5-identity.json, summary.json and each case's decision.json, E2.json and any E2.pending marker. Resume using the same directory and command. Completed receipts count toward recorded_calls even on replay. An interrupted dispatch without a receipt remains unresolved for manual investigation. Never share a journal between workers.

## Provenance and limits

The selected research sources were aa256ee (E1), 8be4157 (E2), e01f8ad (historical E5 composition), dcac3d5 (request metering) and c3c5082 (journal and live reference), with results documented at 7094959. These identify the separate research history. This branch contains the selected components and can run without that checkout.

Structural validity does not establish semantic correctness. Count checks miss changed roles and omissions with stable counts. Before production consideration, evaluate an independent held-out set with blinded review of predicates, participant identity, argument roles, types, negation, unsupported claims and lost information. Compare paired semantic outcomes and cost with Task B. No live deployment or generalization claim follows from this replay.
