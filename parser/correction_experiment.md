# Teacher correction evaluation and implementation review

## Matched teacher comparison

We recommend the [revised teacher correction loop](README.md#revised-teacher-correction-loop)
with **one** structural replacement for controlled teacher use. Select
`correction_strategy: revised` explicitly. Existing profiles retain standard
Task B correction by default.

The study reused a frozen sample of 100 English Web Treebank documents.
The same 35 initial extractions passed. Deterministic repair recovered five
more, leaving 60 failures. Both arms used the same failed JSON, validation
errors, source, context, ontology-constrained schema and runtime validation.
The revised arm added the original routed extraction instructions as
reference guidance. The control used the [previous constrained strategy](e5_shadow.md),
which differs from the standard Task B default.

| Measure | Previous constrained teacher | Revised teacher |
|---|---:|---:|
| Structural acceptance | 51/100 | 57/100 |
| Unresolved | 49 | 43 |
| LLM corrections recovered | 11/60 | 17/60 |
| General recoveries | 8/46 | 11/46 |
| Discourse recoveries | 3/14 | 6/14 |
| Correction calls | 60 | 60 |
| Input tokens | 55,112 | 737,852 |
| Output tokens | 52,830 | 52,843 |
| Summed prefill seconds | 115.56 | 199.85 |
| Summed decoding seconds | 2,512.19 | 2,981.64 |
| Summed server seconds | 2,664.99 | 3,222.74 |
| Summed client seconds | 2,665.68 | 3,225.24 |
| Accepted replacements flagged for raw count loss | 1 | 2 |
| Accepted replacements with fewer assertions after validation | 1 | 3 |
| Output-limit stops | 1 | 0 |

Eight pairs succeeded in both arms, nine only with guidance, three only
with the previous strategy and 40 in neither. The gain was six percentage
points overall, or ten points among eligible failures. The paired bootstrap
95% interval for the latter was −1.67 to +21.67 points. Exact two-sided
McNemar p = 0.146. The sample does not establish statistical significance.
The revised strategy spent 13.39 times as many input tokens and 21% more
summed client time. Each net extra structural acceptance cost about 93
additional client seconds on this sample.

The matched run used two Tesla T4 GPUs, Ollama 0.40.21 and Qwen3 8B
digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`.
Both arms used 32,768 context, a 10,000-token output limit, temperature zero
and thinking disabled. Semantic feedback was off. Each GPU ran both arms
for 30 documents, with balanced order. Ten pilot pairs counted toward the
120 requests. Total session wall time was 3,735.06 seconds including setup.
Peak sampled memory was 9,683 MiB per GPU. No context shifts were detected.
The decoder warned in both arms that it could not enforce the unanchored
`\S` pattern. Runtime validation remained active.

**Structural acceptance does not establish semantic correctness.** The raw
count flag compares top-level entities and assertions before cleanup.
Cleanup may remove assertions later. Incorrect roles, substitutions and
unsupported claims can survive with unchanged counts. Independent semantic
assessment remains necessary. Results cover one model revision, one sample
and one replacement budget.

### Offline verification

Obtain authorized copies of the frozen baseline and matched response ZIPs
outside the checkout. The optional test verifies the archive identities,
runs the revised parser on all 65 baseline rejections and compares complete
request fingerprints, validated results and remaining rejection states.
It uses a mock transport and skips if either path is missing.

```bash
export TEACHER_BASELINE="${ARCHIVES:?Set ARCHIVES}/m5c4-results-full-qwen-100-artifacts.zip"
export REVISED_ARCHIVE="$ARCHIVES/e10-full-artifacts.zip"
python -m pytest -q -rs tests/unit/test_revised_teacher_archive.py
```

| Archive | SHA-256 |
|---|---|
| Frozen baseline | `b95f6dc62b0e3049b99f936a39eae983ea39a33adb3b027f71cc3005f3ea01ef` |
| Matched responses | `e775e061c9904d317c349563468288d4df986a7a57344d2eb0b3c78c32649a6b` |

## Earlier feedback study

The rest of this report records the original Task B comparison. In those
historical tables, “revised feedback” denotes a separate wording experiment.
It predates the original-guidance strategy described above.

The original study retained the existing prompt and a budget of one.
That prompt includes the M1
field-specific error formatting, including assertion and argument positions,
predicate, and expected versus actual types where available. For example,
`assertions[0].arguments[0] (Event): expected Event, got Entity 'e1'`.
It sends the latest failed JSON and concise errors with the source and the
active catalog predicate list.

The benchmark's exact implementation is in `current/` in the archived
M5C.4 execution bundle. The bundled
`parser/semantic/{catalog_prompt,schema,semantic_parser}.py` files are
byte-identical to commit `4b8670a` at the time of that benchmark. The
M6A exporter only clears an optional validation stage when it belongs to
an older candidate. The newer M5C.2 wording and stage instrumentation
live in the bundle's `overlay/`, with source and regression changes in the
separate `revised-feedback.patch`. Apply it in an isolated checkout if
needed. The guided teacher uses the separate comparison above and does
not apply that patch.

The historical wording variant added specific replacement instructions for explicit-entity
fields, predicate signatures, unknown predicates, empty results, implicit
propositions, and symbolic content. It omitted the general catalog predicate
list from structural correction prompts. Since several changes were tested
together, the experiment cannot isolate the effect of individual changes.

## Methodology

- **Inputs.** The English Web Treebank train split was frozen at revision
  `4dc8e10cf32352e11ab2c46e024b19853b91546e`. The sample is 100 source
  records, 20 each from answers, email, newsgroups, reviews, and weblogs.
  The curator excluded prompt examples and normalized duplicates and used
  seed 42 for sampling. The 10-document pilot uses two records from each
  genre and is a subset of the 100, so it is an exploratory comparison.
- **Shared baseline.** Run routing and extraction once per source with
  structural budget 0. Start both arms from the same saved failed objects.
  The harness regenerates feedback locally for each arm from those objects.
  Budgets 1 through 3 use one additional correction per eligible failure.
  Accepted documents stop immediately. Invalid source rows and undecodable
  responses stay in the denominator. A malformed response ends that
  document's primary run even if manual replay can use an older object.
- **Controls.** The full run used Ollama `qwen3:8b`, profile
  `ollama_catalog`, on two independent Tesla T4 workers with non-overlapping
  50-document shards, each containing 10 from each genre. Both instances
  reported full GPU placement on distinct GPUs and the same model digest.
  Structured output and routing were enabled. Temperature was 0, context
  length 24,576, and output cap 10,000 tokens. Qwen thinking was disabled and
  no generation seed was set. Semantic checking was off. The paired Gemma
  pilot used `ollama_gemma3_4b` with the same temperature, context length
  and output cap.
- **Verification.** The exported execution manifest matches the archived
  bundle manifest. The dataset checksum and six worker metrics checksums
  match. Both arms' accepted, rejected and metadata baseline files match the
  baseline file bytes on each shard. For every budget, cumulative accepted
  and still-rejected IDs are disjoint and cover all 100 records.

Acceptance is the number of structurally accepted documents divided by all
source documents. Rescue rate divides total first-time correction acceptances
by baseline rejections. Correction calls exclude baseline routing and
extraction. Repeated candidates compare consecutive failed decoded JSON
objects for the same row using canonical JSON hashes. Repeated error lines
use exact text matches and depend on feedback wording. Repeated prompts
compare hashes against earlier budgets. Repetition counts are per round.
Content-drop frequency uses accepted documents as its denominator and checks
raw top-level assertion and entity counts against the first extraction.

Structural acceptance establishes that a parse passed the configured schema,
catalog and grounding checks. Semantic correctness and completeness require
separate evaluation against the source or a reviewed reference.

## Pilot results

The historical single-T4 Gemma pilot recorded 0/10 accepted at all four
budgets. Cumulative extra calls were 0, 10, 20 and 30, and cumulative times
were 144.6, 222.8, 303.1 and 383.6 seconds. All final failures were validation
failures. Those figures are the preserved historical summary. The original
per-document files were not available for this review.

| Paired pilot | Accepted at budgets 0 / 1 / 2 / 3 | Extra calls at budget 3 | Budget-3 seconds, including shared baseline |
| --- | --- | ---: | ---: |
| Gemma 3 4B, current | 0 / 0 / 0 / 0 | 30 | 402.2 |
| Gemma 3 4B, revised | 0 / 0 / 0 / 0 | 30 | 352.5 |
| Qwen3 8B, current | 6 / 7 / 7 / 7 | 10 | 527.7 |
| Qwen3 8B, revised | 6 / 6 / 6 / 6 | 12 | 576.2 |

The paired pilot took 859.0 seconds of coordinator wall time and recorded no
content-drop flags. Qwen3 8B proceeded to the full run based on the pilot's
structural acceptance. These pilot outcomes describe the two tested model
configurations on ten inputs.

## Full benchmark

All acceptance cells use a denominator of 100. Calls and worker minutes are
cumulative. Worker minutes are summed across the two GPUs and each arm
includes the shared baseline.

| Budget | Accepted, current / revised | Newly rescued, current / revised | Rescue rate, current / revised | Extra calls, current / revised | Worker minutes, current / revised | Repeated failed candidates, current / revised |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 35 / 35 | 0 / 0 | 0.0% / 0.0% | 0 / 0 | 49.8 / 49.8 | 0 / 0 |
| 1 | 46 / 44 | 11 / 9 | 16.9% / 13.8% | 65 / 65 | 77.1 / 77.3 | 21 / 29 |
| 2 | 46 / 46 | 0 / 2 | 16.9% / 16.9% | 119 / 121 | 100.5 / 102.0 | 38 / 45 |
| 3 | 49 / 46 | 3 / 0 | 21.5% / 16.9% | 173 / 175 | 123.6 / 125.5 | 39 / 48 |

At budget 3, **45** documents were accepted by both arms, **four** only by
current feedback, **one** only by revised feedback, and **50** by neither.
Both arms rescued ten of the same documents. The observed three-point
difference rests on five discordant pairs and does not establish statistical
superiority. The arms also accepted different documents at budget 2, despite
equal totals.

| Failure category | Budget 0, shared | Budget 3, current | Budget 3, revised |
| --- | ---: | ---: | ---: |
| Undeclared reference | 35 | 17 | 24 |
| Argument signature | 20 | 26 | 19 |
| Source grounding | 5 | 6 | 5 |
| Unknown predicate | 1 | 0 | 2 |
| Empty extraction | 2 | 0 | 1 |
| Symbolic content | 2 | 0 | 0 |
| Explicit entity | 0 | 1 | 0 |
| Other validation | 0 | 1 | 3 |
| Total rejected documents | 65 | 51 | 54 |

Category counts are affected-document counts and can overlap in general.
All final failures were validation rejections. At budget 3, current versus
revised feedback produced 41 versus 48 repeated error lines and 39 versus
45 repeated prompts. Validation stages are optional diagnostics. The
archived current arm uses the general validation category when no finer
stage is available.

Current feedback had one content-drop flag among 49 final acceptances (2.0%).
The correction reduced assertions from five to four and kept seven entities.
Revised feedback had zero flags among 46. The count heuristic can miss
replacements, omitted rules, or changed meaning at a fixed count. A count
reduction also needs manual interpretation.

### Computational cost

- The full run made 200 baseline calls, comprising 100 routes and 100
  extractions, and 348 correction calls across both arms. Those totals
  exclude smoke tests and backend-internal transport retries.
- The baseline cost 49.8 summed worker minutes. Corrections added 73.8
  minutes for current feedback and 75.7 minutes for revised feedback.
  Counting the baseline once gives 199.4 summed worker minutes of export
  processing. Rounding each component separately may change their sum.
- The coordinator took 6,907.2 seconds (1 h 55 min). This measures the
  concurrent worker workflow and excludes environment setup and model
  download. Worker processing time includes export and artifact I/O.

### Interpretation and recommendations

The original study recommended current feedback and budget 1 as the default. Its first
correction rescued 11 documents in 65 calls. The next two rounds made
108 calls for three more. Higher budgets remain available for offline
recovery. Review undeclared references and predicate signatures before
considering a separate generation-schema milestone. The earlier Gemma
explicit-entity error did not dominate the full Qwen run.

The single model revision, genre-balanced sample, lack of an independent
held-out pilot, and absence of semantic labels limit generalization.
Temperature zero without an explicit seed does not establish repeatability
across reruns or hardware. A later validation study could review a blinded
sample of paired disagreements and inspect assertions that disappear or
change meaning. This milestone ran no new GPU experiments.

## Historical audit against the original Task B acceptance criteria

| Criterion | Result and regression evidence |
| --- | --- |
| Configurable nonnegative budget, default 1 and explicit 0 | `SemanticParserConfig` validates the budget. `build_reference_semantic_parser` resolves CLI, profile, then default. `test_invalid_correction_budget`, `test_exhausted_budget` and `test_cli_profile_budget_precedence` cover the cases. |
| Teacher retries only | `ReferenceSemanticParser.parse_document` routes once, extracts once and delegates validation failure to `retry_rejected`. The student shares validation and has one inference call. Covered by `test_corrections_follow_latest_candidate_and_route_only_once` and `test_student_validation_failure_still_generates_once`. |
| Latest candidate and concise, actionable errors | `_validation_feedback` uses structured Pydantic paths. Catalog checks add expected and actual roles or types. The latest state replaces the previous errors and the loop stops at first acceptance. Covered by `test_corrections_follow_latest_candidate_and_route_only_once` and `test_first_valid_correction_stops_loop`. |
| Persist the failed JSON, errors and attempt count | `CorrectionState` retains the decoded candidate, matching errors, original counts and replay context. `attempts` includes undecodable responses and excludes routing. `candidate_attempt` identifies the saved object. Covered by `test_teacher_error_keeps_original_counts_and_latest_candidate` and `test_malformed_corrections_keep_last_object_and_its_own_errors`. |
| Replay via existing export command without new extraction | `export_catalog_documents` reads rejection rows through the same checkpoint and output writers, calls `retry_rejected`, and protects the input from path aliases. Covered by `test_cli_replay_uses_latest_failure_and_normal_output_writers`, `test_zero_budget_and_nonreplayable_records_make_no_calls`, `test_replay_refuses_output_aliases` and `test_interrupted_replay_resumes_with_same_input_and_settings`. |
| Record content loss on accepted corrections | `_content_dropped` compares raw top-level counts with the first output, skips unknown comparisons and adds one repair to the selected provenance. Covered by `test_accepted_correction_counts_raw_content`, `test_accepted_correction_deduplication_does_not_count_as_model_loss`, replay coverage and `test_replayed_semantic_winner_restores_original_count`. |
| One semantic correction, keep the valid candidate with fewer findings | Implemented through the optional injected checker in `_semantic_correction`. Fake-checker tests cover disabled mode, zero findings, fallback, strict comparison, replay and provider failure. Real Task A checker and CLI/profile modes remain an integration dependency. |
| Preserve default behavior | Budget 1, optional checker disabled, original initial routing and extraction behavior, same generation schema, and initial decode failures still terminate immediately. Tests cover default export, CLI/profile precedence, provider errors, initial malformed or empty responses, and student single-call behavior. |

### Review of recovery and compatibility

Fresh and replayed teacher correction use the same validation, prompt and
generation path. Replay keeps its source identity, mode, effective budget,
model settings and artifact fingerprints in the checkpoint. Completed
checkpoint work is reused. A hard stop can repeat work after the last
durable checkpoint. Keep the same paths and settings on resume and retain
the output volume. Provider failures propagate and leave the last completed
checkpoint available. A malformed correction ends the fresh loop and stores
the older decoded candidate with its own errors. Explicit replay can recover
from that candidate. Legacy or invalid rejection rows and duplicate rows
are carried forward without inference.

M6A keeps older and experimental records readable. If a replay generates a
new failed JSON object, the exporter discards an incoming experimental
validation-stage tag unless the new failure carries its own. If a response
cannot be decoded, the older tag can still describe the older candidate.

The upstream `main` tip checked with `git ls-remote` was
`eb8fc69f4f6616599ff74e018acf7abca376f97c`. Neither it nor this branch has
`parser/semantic/semantic_check.py`. Task A still needs to supply the checker,
wire mode selection into the teacher builder, record its effective mode and
identity in checkpoint provenance as appropriate, and define where selected
findings metadata lives. The current checkpoint records checker enablement
only. After integration, run the default-off, fresh/replay, fallback, and
metadata tests against the real checker. Task A edits to model configuration,
parser construction, schemas, or provenance are likely overlap points for
review when that change becomes available.

## Historical verification

| Check | Result |
| --- | --- |
| Affected parser, catalog, backend, export, student and benchmark tests | 362 passed, 2 skipped |
| Archived revised patch applied in an isolated checkout | 94 parser, export and benchmark tests passed |
| Full `pytest -q` | Same 11 collection errors on the feature branch and upstream, caused by missing `fabricpc` and `httpx`. Continuing past collection errors hit the same 150-second test-run cap on both checkouts. |
| `pytest -q --continue-on-collection-errors tests/unit tests/integration` | Feature branch 772 passed, upstream 708 passed. Both had the same 32 failed test IDs, 10 errors and 2 skips. The failures and errors are in symbolic retrieval, native bridge/storage and MORK tests that need dependencies including `faiss` and `httpx`. |
| Ruff, Black and `git diff --check eb8fc69` | Passed for the reviewed changes |
| `mypy --follow-imports=silent parser/semantic scripts/benchmark_parser_corrections.py scripts/kaggle_paired_feedback.py` | Passed for 18 files. With ordinary import following, both the feature branch and upstream reported the same three errors in `parser/student/train.py`. |

## Historical reproduction and PR contents

Keep private input and output archives outside the production diff. The
full-run output archive includes `global-metrics.json`,
`global-comparison.png`, the two shard directories, generation contract,
per-round data, the historical pilot and its own manifest. The Kaggle
notebooks and original bundles can reproduce the experiments separately using
the [benchmark guide](correction_benchmark.md). Use the stored model digests,
since model tags alone can move.

| Artifact under `artifacts/kaggle/` | SHA-256 |
| --- | --- |
| `m5c3/paired-feedback-results-20261204T155509801790Z-artifacts.zip` | `7cda77e9060d6ae965581d223c45ca2cc01d49d507c871c9e6f02eb222d686e6` |
| `m5c4/full-feedback-bundle.zip` | `c18111f6dd878c63f0dbf1ee6b65b6c8c65f556e4d6f4a1b6385c1626d6572ec` |
| `m5c4/m5c4-results-full-qwen-100-artifacts.zip` | `b95f6dc62b0e3049b99f936a39eae983ea39a33adb3b027f71cc3005f3ea01ef` |
| `m5c4/revised-feedback.patch` | `f5cace0d7a975506f78faacba8f663db2c130aced2d11b0bae865834b3bfc8a3` |

Full dataset SHA-256 is
`2db67ecb394c7b9de65794fba3c8222a50c1ce561bbe990839f5ea62763d7c43`.
Pilot dataset SHA-256 is
`772c507abc6057fe5eca3eaf3fd19edaecc104aacc35cf82d7b425971653224a`.
The full Qwen model digest is
`500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`.
The paired Gemma model digest is
`68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7`.
The archived extraction schema SHA-256 is
`ce829a0c78fe3c01a9e57a31cf81185156b2923d816d6a02a59a0e445082b828`.
The recorded ontology versions are `discourse-v1`, `general-v1`,
`lexical-v1`, `narrative-v1`, `program-v1`, `proof-v1` and `upper-v1`.
The prompt versions are `parser-router-v1`, `general-v1` and
`discourse-v1`. The hashed initial prompt variants, effective settings and
ontology bundle digest are in `generation-contract.json`. The worker metrics
record the prompt-version digests and per-round prompt hashes.

For the production PR, keep commits M1–M4 and the focused replay fix with
their regression tests. Include the general correction benchmark, its small
fake-backend regression, the usage guide and this report as a separate
reviewable benchmark/docs commit. Keep the dual-GPU coordinator, Kaggle
notebooks, packaging collateral, revised overlay, raw candidates, exported
ZIPs and logs in the private experiment package or a separate tooling PR.
