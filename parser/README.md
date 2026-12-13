# Semantic parser

The semantic parser turns natural-language text into a validated,
source-grounded semantic structure. Each result can also be rendered as a
deterministic [MeTTa view](#metta-view) and converted into documents for
[hybrid-miner](https://github.com/iCog-Labs-Dev/hybrid-miner) by the
[symbolic pipeline](../symbolic_pipeline/README.md).

For mentor review, select the [revised teacher correction loop](#revised-teacher-correction-loop).
The standard teacher remains the default. See the [matched comparison](correction_experiment.md#matched-teacher-comparison) for structural results and costs.

## Overview

```text
Input:        The Supplier shall deliver the Goods.
Model output: {"entities": [{"id": "supplier", "entity_type": "Entity",
                             "mention": {"text": "Supplier"}}, ...],
               "assertions": [{"predicate": "Evaluation", "relation": "deliver",
                               "modality": "obligation", "arguments": [...],
                               "evidence": [{"text": "The Supplier shall deliver the Goods"}]}]}
MeTTa view:   (Obligation (Evaluation deliver (List supplier goods)))
```

Both parsers return a `SemanticParseResult`.

- `ReferenceSemanticParser` uses a large teacher model for offline annotation.
- `DistilledSemanticParser` uses a small fine-tuned student model for
  deployment.

## Quick start

```bash
python -m pip install -e ".[miner,ollama]"
ollama serve          # in another terminal; the default model runs on Ollama
python -m parser.semantic parse "The Supplier shall deliver the Goods." --format metta
```

To use another model, see [Model backend](#model-backend).

## Architecture

### Teacher–student flow

```mermaid
flowchart TD
    subgraph offline["Offline annotation"]
        direction LR
        source["Source text"] --> teacher["Teacher parser"] --> checked["Validation<br/>and repairs"]
        checked --> results[("Parse results")] --> pairs[("Student pairs")]
        checked -. invalid .-> rejected[("Rejected")]
    end

    subgraph deployment["Deployment"]
        direction LR
        input["Source text"] --> student["Student parser"] --> shared["Validate once<br/>without repair"] --> output["Parse result"]
    end

    pairs -. "fine-tuning" .-> student
    results -. "symbolic pipeline" .-> miner[("hybrid-miner")]
```

### Revised teacher correction loop

Select `correction_strategy: revised` in the teacher profile, pass
`correction_strategy="revised"` to `SemanticParserConfig` or
`build_reference_semantic_parser`, or use the command below. The CLI overrides
the profile on `parse`, `export-documents`, `build-dataset` and the teacher
step of `e2e`. Use `standard` for the original Task B behavior.

```bash
python -m parser.semantic --profile ollama_qwen3_8b parse "A bird can fly." \
  --correction-strategy revised --max-corrections 1
```

```mermaid
flowchart TD
    teacher[Teacher routes and extracts once] --> initial{Valid extraction?}
    initial -->|Yes| accept[Structurally accepted]
    initial -->|Invalid object| budget{Positive budget?}
    initial -->|No decoded object| stop[Stop with diagnostic]
    budget -->|No| reject[Keep rejection and matching diagnostics]
    budget -->|Yes| edit[Repair a copy of the initial candidate]
    edit --> safe{Edited, fully valid and safe?}
    safe -->|Yes| accept
    safe -->|No| original[Discard edits and use original JSON and errors]
    original --> correct[Constrained replacement with original routed guidance]
    correct --> check{Full validation}
    check -->|Valid| accept
    check -->|Malformed| reject
    check -->|Invalid object| left{Budget left?}
    left -->|No| reject
    left -->|Yes| latest[Use latest replacement and matching errors]
    latest --> correct
```

The revised teacher tries source-grounded edits on a copy. A repair that
would require rule deduplication or pronoun substitution inside a rule
cannot pass this gate. Each LLM attempt includes the original general
instructions and any routed discourse guidance as reference material.
The builder removes the template's input block before appending the
correction request, so source and context appear once outside the failed JSON.
The constrained schema applies only to structural replacements. Use a
backend with structured generation such as Ollama. The source, validation
rules and initial extraction schema are unchanged.

A positive budget enables the deterministic step without charging an LLM
attempt. Zero disables both structural steps. The recommended budget is one.
With a larger budget, the teacher validates each replacement and retries only
the latest invalid object. A malformed correction stops the loop and retains
the last usable object. Truncation and provider errors propagate through the
existing generation error path. No fallback model is used.

Replay checks ontology versions, the saved extraction prompt version and
the original diagnostics before correction. Only initial candidates are
eligible for deterministic repair. Resume with the same strategy and budget.

### Standard teacher and student behavior

With the default settings the teacher makes up to three model calls per document:

1. **Route.** Decide whether the text needs discourse-aware extraction
   ("but", "because", "although").
2. **Extract.** Send the general prompt, alone or with the discourse extension.
3. **Correct.** If an extraction object fails validation, send its JSON and
   field-specific errors back for correction. Validate each replacement and stop
   at the first valid extraction. The router runs only once. An empty, malformed,
   or non-object response ends the attempt immediately, including during
   correction, because it provides no extraction object for the next attempt.

The distilled student makes a single combined extraction call, normalizes
names and validates the result. It never routes, repairs quotes, applies
teacher cleanup, retries or receives semantic feedback. Its model name and
any positive budget cannot enable correction. Teacher export and rejection
replay refuse student parsers. Use `distill` for a trained student.

Structural acceptance means the result passed extraction, catalog, and source
grounding checks. The extraction can still miss source facts or misrepresent
their meaning.

The reference parser accepts an optional `meaning_checker` callable with the
`check_meaning(result)` signature. When findings exist, the teacher gets one
semantic correction attempt after structural acceptance, including during
replay. The correction must pass structural validation and yield strictly fewer
findings to replace the accepted result. This call has its own budget. The
default is disabled. This branch exposes the Python integration hook.
Task A owns the production checker and the `off`, `text`, `embedding`, and
`nli` configuration modes. The hook currently has fake-checker coverage.

Set `max_corrections` in a teacher model profile, or override it with
`--max-corrections` on `parse`, `export-documents`, `build-dataset`, or the
teacher extraction step of `e2e`. The explicit CLI value takes precedence over
the selected profile, which takes precedence over the default of `1`.
Use a nonnegative integer. An explicit `0` disables structural corrections
and leaves teacher routing and extraction enabled.

For example, put `max_corrections: 2` alongside the model settings in a
profile and override it for one run:

```bash
python -m parser.semantic --profile ollama_catalog parse "A bird can fly." --max-corrections 0
```

A correction receives the source, the latest decoded candidate, and that
candidate's validation errors. For example,
`assertions[0].arguments[0] (Event): expected Event, got Entity 'e1'`.

The model writes only the extraction. Code adds document IDs, provenance, and
character offsets, so the model never produces numbers it cannot see.

### Output contract

A `SemanticParseResult` holds the source document, the provenance, and the
extraction:

- **Entities**: each has a document-local `id`, an ontology type, and a
  `mention` quoted from the source.
- **Assertions**: a catalog predicate such as `LocatedIn`, or `Evaluation` with
  a `relation` when no catalog predicate fits. Each carries polarity,
  factuality, modality, confidence, and quoted evidence.
- **Rules**: if-then rules, either `universal` (with variables such as
  `$party`) or `specific` (about entities in the text).

The relation vocabulary comes from the versioned ontology modules in
[`ontology/`](ontology/), selected by a bundle manifest.

### Repairs

The teacher records repairs in `provenance.repairs`.

| Kind | What the parser did |
| --- | --- |
| `deterministic_repair` | Accepted a source-grounded edit and recorded the rule, field path and reason. |
| `predicate_contract` | Cleared a stray `relation` or `fallback` on a catalog predicate |
| `pronoun_kind` | Cleared a pronoun used as an entity kind |
| `pronoun_in_rule` | Bound an unresolved pronoun in a universal rule to its only variable |
| `unresolved_pronoun` | Recorded a pronoun the model left unresolved |
| `content_dropped` | An accepted correction has fewer top-level assertions or entities than the first model output. The detail records both counts before deterministic repairs. |
| `rule_duplicate` | Removed a standalone copy of a rule part |
| `quote_case` | Restored the source spelling of a quote that differed only by letter case |

### MeTTa view

The MeTTa view is rendered deterministically from the JSON result. It is not a
second model output.

```text
The Supplier shall not deliver the Goods.
(Obligation (Not (Evaluation deliver (List supplier goods))))
```

### Miner adapter

The [symbolic pipeline](../symbolic_pipeline/README.md) converts parser results
into hybrid-miner documents. Negation and modality become signed and modal
facts, so neither looks like something that happened. See its
[conversion rules](../symbolic_pipeline/README.md#conversion-rules).

## Model backend

[Model profiles](../configs/parser_config/model_backend.yaml) select the provider
and generation settings. The active profile is `ollama_qwen3_8_27b`. Every
Qwen teacher profile explicitly sets `max_corrections: 1`. The training
base model in `student_config.yaml` has no teacher budget.

For the matched evaluation settings, use this example as a separate YAML file
and pass its path via `--config` before the command. The shipped profiles use
different context or output limits. Allow enough context for the complete
guidance, candidate and output.

```yaml
active: guided_teacher
profiles:
  guided_teacher:
    provider: ollama
    model: qwen3:8b
    host_env: OLLAMA_HOST
    temperature: 0.0
    think: false
    num_ctx: 32768
    max_output_tokens: 10000
    max_corrections: 1
    correction_strategy: revised
```

Start the local service with `ollama serve` and install the chosen model with
`ollama pull MODEL`. For reproducibility verify its digest against the
[benchmark record](correction_experiment.md#matched-teacher-comparison).

**Other models to choose.** The file has a ready profile for each provider:

- `openai`: OpenAI (API key in `.env`)
- `anthropic`: Anthropic (API key in `.env`)
- `gemini`: Google Gemini (API key in `.env`)
- `openai_compatible`: vLLM, Together, Groq, or any compatible server (server
  URL in `.env`)
- `ollama` and the other `ollama_*` profiles: local Ollama models
  (`ollama serve`)
- `transformers_local`: a local Hugging Face model

Install the provider's extra (for example `pip install -e ".[gemini]"`) and
copy [`.env.example`](../.env.example) to `.env` for the keys. Then pick the
profile for one command, or change `active` to make it the default:

```bash
python -m parser.semantic --profile gemini parse "A bird can fly."
```

## Usage

Parse one sentence:

```bash
python -m parser.semantic parse "A bird can fly." --format metta
```

Export a file of sentences:

```bash
python -m parser.semantic export-documents --input data/source.jsonl --output data/results.jsonl
```

To recover rejected documents, supply the previous rejection file and a fresh output path:

```bash
python -m parser.semantic export-documents \
  --retry-rejected data/results.rejected.jsonl --max-corrections 2 \
  --output data/rescued.jsonl --student-pairs-output data/rescued.pairs.jsonl
```

Each replay starts at correction using the saved document, routing decision,
failed JSON and validation errors. The budget grants additional corrections
per document. Rescued documents use the usual metadata and optional pair
writers. Outstanding rejections go to `data/rescued.rejected.jsonl`, and
the input rejection file remains available for further recovery or audit.
A completed export with any outstanding rejections returns exit code `2`.

After an interruption, reuse the same arguments and add `--resume`:

```bash
python -m parser.semantic export-documents \
  --retry-rejected data/results.rejected.jsonl --max-corrections 2 \
  --output data/rescued.jsonl --student-pairs-output data/rescued.pairs.jsonl --resume
```

Keep the source bytes, output paths, and effective settings fixed when you
resume. Rows saved in the checkpoint are skipped. A row whose work never
reached a checkpoint restarts from its input rejection record.

In a rejection row, `attempts` counts extraction and correction responses,
including malformed responses. Routing uses zero attempts. `failed_json` and
`errors` describe the object at `candidate_attempt`. If a later correction
was malformed, `kind` is `malformed_correction` and `error` explains that
response. Replay uses the saved object's validation errors. Original counts
refer to the first output's top-level lists. A missing list counts as zero
and a field with the wrong type has a null count.

Legacy rows, duplicate sources, and failures without a decoded candidate
are carried forward with a reason and use zero model calls. Use the same
ontology versions as the original export. A zero replay budget carries
candidates forward for a later run.

Run the teacher–student chain end to end (extraction, splits, student
training, evaluation):

```bash
python -m parser.semantic e2e --input data/source.jsonl --output-dir models/semantic_document_parser
```

Convert the results for the miner:

```bash
python -m symbolic_pipeline --input data/results.jsonl --output data/documents.jsonl
```

Every command has `--help` for its options.

## Testing

The [correction benchmark](correction_benchmark.md) compares budgets from zero
to three using a shared baseline extraction and incremental replay. The
[experimental report](correction_experiment.md) documents the controlled
Kaggle comparison and the production feedback choice.

```bash
python -m pytest tests/unit tests/integration -q
```
