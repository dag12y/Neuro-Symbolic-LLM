# Structural correction benchmark

For the [matched teacher comparison](correction_experiment.md#matched-teacher-comparison),
use the archived replay test. The budget sweep below is a separate procedure.
It reads `correction_strategy` from the teacher profile. With `revised`, the
first positive round also tries deterministic repair. A recovery without an
LLM call counts toward acceptance, and consumes no correction call.

Run one experiment per teacher and dataset. Use the same saved baseline output
for budgets 0, 1, 2, and 3. Budget 0 runs ordinary export once. Each next round
feeds the previous round's eligible rejection rows through ordinary replay
with one additional correction per row. Accepted rows stop. Router failures,
source errors, invalid initial responses, and malformed corrections stay in
the denominator. A malformed correction ends that document's primary run
even when the exporter saved an older candidate. `--probe-malformed` spends
one extra call per eligible malformed-correction row and reports its recoveries
separately. The probe has no effect on the four primary budgets.

The harness writes the input and output of each replay round to a new run
directory. Successful outputs from budget 0 through budget N together form
budget N's accepted set. Rejected records retain their cumulative
`attempts` and `candidate_attempt`. The first acceptance round identifies
the correction count for each rescued document. An infrastructure failure
interrupts the run and leaves export artifacts for diagnosis. The harness
publishes metrics only after all requested rounds finish. Start a new run
directory for a clean repeat.

## Data and profiles

- **Representative pilot** uses the frozen 100-document English Web Treebank
  sample on `feature/semantic-parser-evaluation`. It contains 20 documents
  from each of five genres. Report it as a genre-balanced pilot. For an
  overall estimate on team traffic, use a frozen sample from that traffic.
- **Failure-focused** uses a separate source JSONL from earlier team teacher
  failures. Recover the source records by joining the old rejection rows
  to their original input, retaining the original document identity and
  text. Review duplicates and malformed sources before freezing the cohort.
  Run budget 0 on this cohort with the benchmark model. The resulting
  rates describe this deliberately difficult sample.
- **Local smoke** uses the scripted test below. The development host has an
  Ollama manifest for `qwen2.5:1.5b`. To try it, copy the model YAML, set
  the `model` field of `ollama_qwen05` to `qwen2.5:1.5b`, and pass the
  copy with `--config` and select that profile explicitly.
- **Kaggle** starts with `ollama_gemma3_4b`, then optionally
  `ollama_qwen3_8b`. **Team server** uses the deployed reference model,
  such as the configured `ollama_qwen3_8_27b` profile if it matches the
  deployment. Use a fixed model digest and configuration for each run.
  The hosted and OpenAI-compatible profiles require the corresponding
  service and credentials.

## Run

From a checkout containing this script, prepare the representative input.
If the evaluation branch is absent from the machine, transfer the frozen
file and manifest from the development checkout.

```bash
mkdir -p benchmark-inputs benchmark-runs
git show 515fe6b:data/semantic_evaluation/sources100.jsonl > benchmark-inputs/sources100.jsonl
git show 515fe6b:data/semantic_evaluation/manifest.json > benchmark-inputs/sources100.manifest.json
sha256sum benchmark-inputs/sources100.jsonl
```

Expected source SHA-256 is
`2db67ecb394c7b9de65794fba3c8222a50c1ce561bbe990839f5ea62763d7c43`.
Use a project Python environment with PyTorch, Transformers, PyYAML,
Pydantic, python-dotenv, and the chosen backend package. On a Kaggle GPU
session with a working PyTorch install, run the following from the checkout.
Supply the source files as notebook inputs or prepare them above.

```bash
python -m pip install 'transformers>=5' 'pydantic>=2.6' pyyaml python-dotenv ollama
```

With the Ollama executable installed, run `ollama serve` in a separate
terminal or background process. Use `ollama list` to verify the requested
model is present and copy its ID into `--model-revision`. Pull a model only
when its download and GPU use are authorized.

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
ollama list
MODEL_REVISION='replace-with-gemma3-model-id'
python -m scripts.benchmark_parser_corrections   --input benchmark-inputs/sources100.jsonl --sample representative   --profile ollama_gemma3_4b --model-revision "$MODEL_REVISION"   --require-structured-output --output-dir benchmark-runs/gemma3-ewt
```

On the team server, point `OLLAMA_HOST` to the deployed service and set
`MODEL_REVISION` to its model ID. Run both cohorts as separate invocations.

```bash
python -m scripts.benchmark_parser_corrections   --input benchmark-inputs/sources100.jsonl --sample representative   --profile ollama_qwen3_8_27b --model-revision "$MODEL_REVISION"   --require-structured-output --output-dir benchmark-runs/teacher-ewt

python -m scripts.benchmark_parser_corrections   --input benchmark-inputs/team-failures.jsonl --sample failure-focused   --profile ollama_qwen3_8_27b --model-revision "$MODEL_REVISION"   --require-structured-output --output-dir benchmark-runs/teacher-failures
```

Run budgets serially with no competing GPU workloads when comparing elapsed
time. Keep provider, model, ontology bundle, token limits, decoding mode,
and sampling settings fixed within a run. The named Ollama profiles above
use temperature zero. The harness shares actual responses across budgets
even if the backend is nondeterministic across runs.

## Metrics

`metrics.json` holds dataset and profile identity, actual backend generation
settings, ontology versions, observed prompt versions, baseline call count,
and a `budgets` array.

| Field | Definition |
|---|---|
| Total documents | All baseline rows, including duplicates and invalid source rows |
| Accepted documents and acceptance rate | Cumulative accepted rows divided by total documents |
| Newly rescued documents | Rows accepted for the first time in that correction round |
| Additional and incremental model calls | Cumulative and round-only correction requests. Baseline routing and extraction calls have their own field. Backend-internal transport retries are outside this count. |
| Total and incremental seconds | Cumulative and round-only wall time inside export, including artifact writes. Baseline time includes first model loading if the backend loads on demand. |
| Content dropped and frequency | Cumulative accepted documents with a `content_dropped` repair, divided by cumulative accepted documents |
| Remaining failures | Cumulative unresolved rows grouped by exporter rejection kind. The counts plus accepted rows sum to total documents. |

Rates with a zero denominator are JSON `null`. The optional
`malformed_probe` reports calls, time, and rescues divided by the number of
malformed-correction rows it retries. Use the fake-backend regression with
`python -m pytest -q tests/unit/test_parser_correction_benchmark.py`.

## Compute estimate

For N valid inputs with routing enabled, budget 0 costs up to 2N model
requests. The primary experiment adds at most 3N, with each round reducing
the next round's eligible set. For the 100-source pilot this is up to 200
baseline plus 300 correction requests. Estimate wall time after a 10-source
smoke pilot using observed route, extraction and correction latencies. The
model revision, quantization, context size and request lengths affect both
time and GPU memory. At four bits the weights alone are roughly 2 GB for
4B, 4 GB for 8B and 13.5 GB for 27B. Reserve additional memory for runtime
and the configured 24K–32K context. Use the team server for the 27B run.

## Paired feedback experiment on Kaggle

The [experimental report](correction_experiment.md) records the completed
pilot and full comparison and identifies the private execution archives.
Use the frozen M5C.4 bundle for an exact rerun. Its `current/` tree contains
the production feedback and shared harness. Its `overlay/` tree contains
the three revised parser files. Build the revised tree by copying
`current/` and applying `overlay/` at its root. The bundle manifest hashes
both trees. The saved notebook provisions two independently pinned Ollama
servers and verifies the generation contract before launching the workers.

In either tree, the following commands show the order for a single shard
after Ollama setup. Run the other shard concurrently with its own
`OLLAMA_HOST`, input, and output directory. Set absolute paths for
`SHARD`, `RUN`, and `REVISED_CODE`, and set `MODEL_REVISION` to the
verified Ollama digest. Run the first two commands from the bundle’s
`current/` directory.

```bash
common=(--input "$SHARD" --sample representative --profile ollama_catalog
        --model-revision "$MODEL_REVISION" --require-structured-output)

python -m scripts.benchmark_parser_corrections "${common[@]}" \
  --max-budget 0 --output-dir "$RUN/baseline"
python -m scripts.benchmark_parser_corrections "${common[@]}" \
  --baseline-from "$RUN/baseline" --output-dir "$RUN/current"
(cd "$REVISED_CODE" && python -m scripts.benchmark_parser_corrections "${common[@]}" \
  --baseline-from "$RUN/baseline" --output-dir "$RUN/revised")
```

The harness validates input, configuration, model, initial prompt, and
extraction schema identities before reuse. It copies the shared budget-0
artifacts and revalidates saved failures locally before the first
correction to render feedback for the active tree. The baseline’s measured
time and calls appear in both cumulative series. It is executed once per
shard.

Use `--resume` on an interrupted benchmark with the same arguments and
output directory. Completed rounds are fingerprinted. An interrupted round
recovers its export checkpoint. The prompt journal records generation
requests, including any attempts repeated during recovery.

Each budget records SHA-256 hashes of rendered generation prompts and
canonical failed JSON. Repeated prompts match a prompt from an earlier
round. Repeated candidates and exact repeated error lines compare consecutive
decoded failed attempts for a source row. A malformed response leaves the
last decoded candidate available and cannot increment the repeated-candidate
count. Validation stages use the rejection kind when a parser supplies no
finer diagnostic.
