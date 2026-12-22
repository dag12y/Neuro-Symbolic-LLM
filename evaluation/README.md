# Teacher correction research

**Completed studies** · [Held-out results](publication/RESULTS.md) · [Research report](publication/research-report.md) · [Reproduction](publication/README.md)

The [eight-arm development experiment](research_v2/README.md) used 100 EWT sentences. The [locally frozen protocol](heldout_v1/PROTOCOL.md) compared only clean engineering and combined correction on 550 held-out sentences. See [implementation](research_v2/framework.py) and [paired execution](heldout_v1/README.md). The research harness extracts the pinned engineering parser. Experimental strategies remain separate from the engineering contribution.

## Earlier six-arm benchmark

The instructions below describe the earlier benchmark. Its short identifiers have different meanings from the development matrix above. Use a separate private workspace for any historical reproduction.

Run from this directory using the engineering development Python with PyTorch,
Transformers, Pydantic and PyYAML. Keep data, logs and results under `.local/`.
The builder needs the local Git objects for all three revisions in `common.py`.

```bash
python -B prepare.py
python -B verify_offline.py
```

The first command exports the two exact parser subsets and the English Web
Treebank sample into one private bundle and binds its SHA-256 to the notebook.
The second uses synthetic responses with the two isolated production parsers.
It does not load weights. The 100 source records at 515fe6b have no additional
context or annotations. The UD English EWT database and annotations use CC BY-SA 4.0. Underlying texts have separate rights.
Attribution, sampling metadata and the license travel with the sample.

## Design

Worker 0 takes even zero-based rows and worker 1 takes odd rows. Both use
the same pinned Ollama 0.40.21 and Qwen3 8B Q4_K_M GGUF, including its
embedded tokenizer. The 32,768 context follows the later paired study,
up from the earlier full run's 24,576. Generation allows 10,000 output tokens
with thinking off, temperature zero and no explicit generation seed.
Temperature zero does not guarantee identical GPU executions.

B0 is the engineering parser with zero corrections. B1 uses the original
upstream parser with one. B2 through B5 use the engineering parser with
budgets one through four. The B5 trajectory generates the common router and
extraction replies once. B1 consumes those same replies and makes independent
correction calls. Its initial SourceQuote schema description differs. Both
schemas are retained and all constraints and prompts must match. This tests
upstream on shared initial generations rather than independent sampling.

Each engineering budget is replayed through the real parser. The recorder
checks the full request, validation events, route and stopping point, and
runs a divergent intermediate budget separately if needed. Receipt files
preserve the exact request and response. The production Ollama backend
uses a recording HTTP transport. Its model identity includes the pinned
manifest and runtime. No semantic checker is used.

Read `status.json` first. Only a complete evaluation with all 600 outcomes
supports full-sample comparisons. Compare B1 and B2 on the common eligible
cohort in `paired_comparison.csv` as well as the full population. Marginal
costs reference B0 for B1 and B2, then the preceding engineering budget.
Rescue costs include unsuccessful correction attempts. Per-arm time combines
request durations and replay overhead. Physical call sums count each receipt
once and may exceed wall time across workers. Null or blank means unavailable.
Failure tags are diagnostic heuristics and may overlap. Raw count decreases
do not detect substitutions. Structural acceptance does not measure meaning.

## Private execution

Check the two private inventories and inspect both upload directories before
a **new** submission. Never repeat a push to check its status. The following
creation commands are for a previously unused resource pair only.

```bash
kaggle datasets list --mine
kaggle kernels list --mine
kaggle datasets create -p .local/input
kaggle datasets status dagmyibabe/qwen3-8b-correction-evaluation-inputs
# After verifying private visibility and readiness
kaggle kernels push -p kernel --accelerator NvidiaTeslaT4
```

Internet is needed to install the pinned parser dependencies, fetch the
hash-checked Ollama distribution and pull the verified model. Two servers
on ports 11435 and 11436 each see one T4. Sampling records device activity
during generation. The first document on each shard is part of the study.
The worker estimates remaining time after five completed documents.

```bash
kaggle kernels status dagmyibabe/qwen3-8b-correction-evaluation
kaggle kernels output dagmyibabe/qwen3-8b-correction-evaluation/1 -p .local/results --file-pattern '^paired-results[.]zip$'
unzip -n .local/results/paired-results.zip -d .local/review
(cd .local/review && sha256sum -c --quiet SHA256SUMS && cat status.json)
```

The notebook stops taking new documents after 10.5 hours. Handled errors
return an incomplete package so Kaggle can retain the journal. A killed
session may lose all files. With a verified partial archive, retain both
GPU directories and the matching input bundle. For a separately authorized
continuation, restore the two directories into the runner's output directory
before calling `runner.run` with the same rows and settings. It skips matching
completion markers and reuses each saved response after identity checks.
Keep prior timing and GPU samples separate by session. Never combine a
different bundle or rerun a submitted job automatically.
