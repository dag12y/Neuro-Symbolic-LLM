# Shared-start structural correction experiment

All commands below run from the evaluation directory. This series uses the namespace `research_v2`. The older paired benchmark retains its original identifiers. Read the descriptive configuration field when joining tables. Pinning happens in pins.py via git show of an explicit parser and ontology allowlist. The checked-out production sources are never imported as the benchmark parser.

| Short code | Canonical name | Parser | Maximum corrections |
|---|---|---|---:|
| C0 | control_no_correction | Engineering | 0 |
| C1 | control_upstream | Upstream | 1 |
| C2 | control_engineering | Engineering | 3 |
| B1 | b1_repeated_candidate_stopping | Engineering | 3 |
| B2 | b2_deterministic_quote_repair | Engineering | 3 |
| B3 | b3_type_aware_correction | Engineering | 3 |
| B4 | b4_role_aware_correction | Engineering | 3 |
| B5 | b5_combined_correction | Engineering | 3 |

Each outcome creates a new production teacher and uses its own correction loop state. The evaluation subclass delegates generation, automatic repairs, schema and catalog checks, validation feedback and termination to the pinned implementation. No external semantic checker is connected. Upstream validation is observed at its nested validator. The two smaller engineering budgets replay C2 receipts in read-only mode and validate their exact prefixes. They are secondary views.

## Strategy decisions

- A repetition is a failed decoded object previously seen within the source and arm, including the initial failure (attempt zero). Canonical JSON sorts object keys and preserves lists and scalar representations. The triggering generation is always billed. The saved state counts initial extraction as attempt one. A recurrence at the cap is recorded but saves no call.
- Quote repair follows ordinary production repairs, including casing. Restrict edits to diagnosed mention or evidence fields with a unique contiguous source equivalent under NFC, horizontal whitespace or selected typographic equivalents. A unique occurrence can resolve an invalid copy index. Preserve the raw object and revalidate the patched copy in full. Record the source offsets, original, replacement and reason separately from automatic production repair notes. Ambiguous or non-equivalent spans receive no edit.
- Type feedback sees the actual in-scope ID and type map presented to the catalog validator. It lists compatible entities and rule variables for mismatches only when argument names and order match. Unknown types get the active catalog type list. Role feedback describes all required slots and types from the predicate signature. The validator enforces exact arity and order, so there are no optional slots for these signatures. Neither module rebinds arguments. Quoted data in feedback remain untrusted.
- Combined processing uses production validation, quote repair and revalidation, recurrence detection on the resulting failed candidate and relevant guidance for the next permitted generation. This allows a new deterministic fix before stopping. The raw and effective candidates, both diagnostic lists and activated features remain separate. A signature error takes precedence over an uncertain type binding. Only changed prompts add guidance before the previous JSON.

## Local verification

Use the existing environment with pinned benchmark dependencies in .local/deps. The historical run and Phase 2 evidence must already be present. No CLI submission is part of this procedure.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/.local/deps"
python -m research_v2.build
python -m research_v2.historical
python -m research_v2.audit
python -m pytest research_v2/tests -q
```

Historical replay authenticates both archives and matches the complete engineering request before returning any stored response. At divergence it records the proposed request and stops. Audit runs in a separate process for upstream. All local results, prompts and planning assumptions remain under ignored .local/research_v2. The forecast counts distinct first divergences by source and request, projecting subsequent calls using explicit survival, splitting and slowdown assumptions. Changing the initial cohort, output lengths or runtime can exceed any scenario.

To run the consolidated simulation from a freshly generated input, choose a fresh workspace. The preflight command expects the digest-specific path shown here.

```sh
base="$PWD/.local/research_v2"
bundle="$base/input/correction-research-v2.zip.bin"
digest=$(sha256sum "$bundle" | cut -d' ' -f1)
dest="$base/check-${digest:0:9}"
mkdir "$dest" && unzip -q "$bundle" -d "$dest/payload"
(cd "$dest/payload" && python -m research_v2.execute --mock --bundle "$digest" --out "$dest/mock")
python -m research_v2.preflight
```

Append `--configuration b3_type_aware_correction` or any canonical name to execute an individual strategy with its own fresh destination. A standalone upstream run uses an engineering zero-budget pass to generate its common start. The complete preflight expects all eight arms. Synthetic outputs exercise the validators on artificial claims. They have no research interpretation.

## Notebook and recovery

The kernel directory contains the single private notebook and its metadata. The private input directory contains the bundle and dataset metadata. The notebook authenticates the bundle before extracting it. Its dependencies and Ollama binary and weights need internet on Kaggle. The pinned runtime, model digest, GGUF, Q4_K_M placement and two T4s must verify. No fallback or generation seed is supplied. Temperature is zero, thinking is off, context is 32,768 and the output limit is 10,000. Runtime defaults govern the remaining sampling options. Independent reruns can still diverge.

Two workers process even and odd zero-based indices using separate GPU-pinned Ollama servers on ports 11435 and 11436. Every document has separate journals. Routing and initial responses are generated once under engineering. A virtual upstream initial request is recorded and must agree after dropping only SourceQuote.description from both copies. All corrections retain their native schemas. The full effective request, model digest, runtime and within-trajectory occurrence determine reuse in a document. This includes prompt bytes, source, errors, candidate, schema and generation controls. A second identical request requires a second physical response unless another arm already generated that occurrence. Cross-arm coupling is intentional. This measures conditional correction from shared starts.

The frozen English Web Treebank primary inventory uses only ID, corpus and source. The notebook defaults to this complete stage. A future independent, licensed, pre-screened 100-source JSONL can be supplied to the builder with --heldout. Check development and prompt-example exclusion, attribution and document-family leakage before use. The builder checks source keys, 20 per genre, IDs, whitespace/case-normalized equality and character similarity at 0.90 against primary and within the proposed set. Freeze before inference. Enabling INCLUDE_HELDOUT requires that new bundle and reruns all eight arms on the additional set only after primary completion. No such set ships here.

The coordinator reserves a 10.5-hour processing horizon. It packages progress after each ten new documents per worker. Concurrent snapshots omit completion markers and arm files so the same code reconstructs outcomes from sealed receipts. Final archives preserve arm and worker checkpoints. In a fresh destination use the same bundle, mode, stage selection and configuration order with --resume and a saved progress or incomplete archive. The notebook accepts RESUME_ZIP for this purpose. Keep the source archive outside the output directory. Temperature zero cannot guarantee recreation of an in-flight generation lost before durable write. Completed archives are refused as resume inputs. Inspect research-v2-status.json for complete, partial_time_limit or failed even if the notebook exits normally. Platform retention of failed-session outputs is uncertain. Each resumed session has its own wall time. Receipt timings cover persisted generations across sessions.

## Analysis

Inspect stage summary.json, report.md, outcomes.jsonl, configuration_costs.csv, document_metrics.csv, paired_comparisons.csv, document_changes.csv, secondary_prefixes.csv, physical_cost.csv, failure_transitions.csv and per-document journals. Only committed documents enter paired counts. Physical work includes persisted partial receipts. Missing usage stays unavailable. Raw content reductions are count signals measured before production automatic repairs. Changed extraction hashes include representation and confidence differences. Diagnostic categories are heuristic. Neither outcome determines semantic fidelity.

Five planned contrasts compare experimental arms with C2 on paired sources. Exact two-sided McNemar conditions on discordant pairs. Holm adjusts the five p-values. Simultaneous conservative 95% difference bounds combine exact binomial intervals for discordance and the conditional win fraction with Bonferroni allocation across both quantities and the family. Controls and equal-budget secondary views are descriptive. An incomplete sample is provisional. Reuse of this development corpus limits generalization. The combined arm measures joint behavior, without a full factorial decomposition. Deduplicate accepted extraction objects within source for a future independent blinded evaluation. Keep all intervention metadata and keys away from readers.

### Reading partial runs and costs

A failed router produces one billed call and no extraction or validation events. The terminal category distinguishes malformed from truncated responses. The original rejection reason stays in the outcome and document metrics. Every committed failure enters the rejected count. Subsets missing any planned contrast have descriptive comparisons only and blank adjusted p-values.

Configuration totals reconstruct standalone logical work, including shared receipts. Per accepted costs include routing and initial extraction. For each of calls, tokens and summed inference seconds, `all_correction_*_per_rescue` divides correction work on **all** trajectories by rescues. `successful_correction_*_per_rescue` uses only work on rescued trajectories with the same denominator. Missing measurements or zero denominators yield unavailable ratios. `logical_correction_calls_saved` is C2 minus the comparison arm. B1 may stop early while C2 still needs the same calls, so this difference cannot be attributed to physical GPU savings. Count physical work once in physical_cost.csv and use the recorded wall time for elapsed duration.

### Startup checks

Before the model download, the coordinator verifies the bundle manifest and sources, Python 3.12 or later, writable output, 1 GiB of output space and 12 GiB of temporary space, two distinct T4s with at least 10 GiB free each, and access to package, runtime and model hosts. It exercises SciPy's exact binomial test and beta quantile with NumPy. Only a failed probe triggers isolated reporting wheels (NumPy 2.5.5 and SciPy 1.18.1). Parser subprocesses separately check both pinned imports and schema generation with the installed Transformers and Pydantic versions. The two Ollama servers must verify the runtime, model and full GPU residency on their assigned devices. Inspect samples-*/environment.json and status.json in the results archive for startup progress and errors. A failed notebook bootstrap before archive creation is visible in the notebook log.
