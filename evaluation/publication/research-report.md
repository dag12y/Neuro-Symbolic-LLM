# Evaluating Structural Correction Strategies for a Neuro-Symbolic Semantic Parser

**Held-out evaluation · December 2026**

A teacher model converts a sentence into entities, assertions and rules. When validation fails, another generation can fix the structure, repeat the same error or remove difficult content. We asked whether more specific correction guidance and earlier stopping could recover more valid outputs at lower cost.

> **21 additional sentences passed validation** on a held-out sample of 550. The combined strategy gained 25 acceptances and lost four relative to clean engineering. It used 31.76% fewer logical correction calls and 29.68% fewer correction tokens.

![Acceptance in the paired held-out evaluation](figures/02-heldout.svg)

### What the result establishes

With the same initial Qwen3 8B responses and three corrections available, the combined policy improved structural acceptance by **3.82 percentage points**. The 95% interval was +2.19 to +5.53 points. The difference was statistically significant after accounting for related sentences.

### What still needs review

The validator checks structure, references, evidence and catalog constraints. An accepted extraction can still assign a participant incorrectly or omit a central fact. Three of the 25 additional acceptances had fewer assertions than their initial candidates. No semantic ground truth was collected.

**Recommendation.** Submit the engineering correction loop separately. Retain the combined strategy for research pending a blinded review of content and a separate server comparison.

---

## The engineering baseline and five experiments

The teacher first routes the input and generates structured JSON. Normalization and automatic repairs run before the final structural decision. For a decoded candidate that fails, the clean parser retains the entire routed extraction prompt, all six correction rules, the latest failed JSON and its own validation diagnostics. A malformed initial response has no candidate to correct.

### Three controls

- **C0 · No correction.** Keep production validation and automatic repairs. Stop after the initial extraction.
- **C1 · Original upstream.** Run upstream's single correction with its native prompt, schema and validation.
- **C2 · Clean engineering.** Allow up to three structural corrections. The normal teacher default remains one. The deployed student still generates once and retains automatic repairs.

### Four individual strategies and one combination

Each individual strategy changes one part of C2. Every candidate must pass the same engineering validator.

1. **B1 · Stop on repeated failure.** Remember decoded failed candidates, including the initial one. End the trajectory if an identical object returns, even after intervening changes. Charge the triggering call.
2. **B2 · Conservative quote repair.** After ordinary repairs fail, restore a quote only when it aligns unambiguously to a real source span under limited normalization. Revalidate the entire result.
3. **B3 · Type guidance.** Explain which role and reference violated a catalog type constraint. List compatible declared entities without choosing a participant automatically.
4. **B4 · Role guidance.** Compare supplied roles and arity with the predicate signature. Require the model to ground the bindings in the source.
5. **B5 · Combined correction.** Try applicable quote restoration and revalidate before checking for repeated failure. Add relevant type or role guidance to the next correction if budget remains.

### Separation of responsibilities

These strategies run in the evaluation harness. The engineering change provides bounded retries, state persistence and replay. Its optional semantic checker was disabled throughout. The held-out study tested C2 and B5 only.

---

## Sampling and experimental controls

Both studies used sentence text from Universal Dependencies English Web Treebank (EWT). One record is one sentence. The five genres are answers, email, newsgroup, reviews and weblog.

| Sample property | Development | Held out |
|---|---:|---:|
| Sentences per genre | 20 | 110 |
| Total sentences | 100 | 550 |
| Parent documents | 75 | 332 |
| Source-family groups | 68 | 297 |
| Mean characters | 109.89 | 85.48 |
| Median characters | 94.5 | 70 |

### A separate sample for confirmation

The development sample came from the training split of an earlier EWT revision. It was reused during development. For held-out evaluation we screened 16,622 sentences from EWT r2.19 across all three splits. We excluded identifiable prior examples, their parents and related families, duplicate and near-duplicate texts, contact patterns and unsuitable lengths. Of 8,776 eligible sentences, we selected 550 in randomized family-balanced rounds within genre.

Parent and family counts use the same grouping rules for comparison. Families approximate shared threads, sites, mail sources or review origins. Residual dependence and prior exposure during model pretraining cannot be excluded. Only source text entered the extraction task. No gold syntactic or semantic labels were supplied.

### A paired comparison

Each sentence received one routing call and one engineering-generated initial extraction. Each arm validated that response independently. Later calls were shared only for the same model, settings, prompt, schema and request occurrence. Repeated requests within a single trajectory required fresh generations.

C1's native initial schema differs in descriptive wording for `SourceQuote`. C1 consumed the shared initial answer and used its own native correction. The comparison measures correction policy given common initial responses. Independent runs of entire pipelines could produce different starting candidates.

### Fixed runtime

Qwen3 8B Q4_K_M ran under Ollama 0.40.21 with structured output, 32,768 context tokens and a 10,000-token generation ceiling. Temperature was zero, thinking was disabled and no generation seed was set. Exact GPU reproducibility is uncertain.

---

## Development benchmark

Each arm processed the same 100 sentences. The table shows logical correction calls and tokens, and full-pipeline summed inference seconds per arm. Shared requests count once in each consuming arm.

| Strategy | Passed | Calls | Correction tokens | Seconds |
|---|---:|---:|---:|---:|
| C0 · No correction | 35 | 0 | 0 | 3,622 |
| C1 · Upstream | 58 | 65 | 853,649 | 6,514 |
| C2 · Engineering | 66 | 142 | 1,852,456 | 9,800 |
| B1 · Stop on repeat | 66 | 108 | 1,426,518 | 8,504 |
| B2 · Quote repair | 66 | 142 | 1,852,456 | 9,800 |
| B3 · Type guidance | 69 | 137 | 1,798,105 | 9,716 |
| B4 · Role guidance | 69 | 137 | 1,795,063 | 9,813 |
| B5 · Combined | 70 | 106 | 1,414,692 | 8,616 |

### What changed on the development sample

B1 retained all C2 passes and their payloads with 34 fewer calls. B2 made no edit in 40 quote checks. B3 gained three passes with no losses. B4 gained four and lost one. Only one additional recovery overlapped between B3 and B4. They passed 66 sentences in common, including two with differing payloads.

B5 retained 65 of C2's 66 passes, changing two payloads. Its five gains covered all three B3 gains and three of B4's four. The one regression and five gains gave a net **+4.00 points**. Exact paired McNemar p = 0.21875, Holm-adjusted p = 1.00 across five comparisons with C2. This development result was inconclusive.

With one correction, C1 passed 58, C2 passed 60 and B5 passed 64. C2 and B5 are reconstructed trajectory prefixes. With two, C2 reached 63 and B5 reached 68. Replaying earlier budgets adds no independent samples.

### Costs and remaining risk

The run used 470 physical requests and 4,798,985 tokens across 800 primary outcomes. C2 and B5 each had six rescues with reduced raw counts. B5's 30 failures comprised ten quote, nine type, four reference, two role, two arity, two missing assertion or rule, and one unsupported type failure.

---

## Held-out evaluation

The protocol, dataset identity and configurations were frozen in local version control before inference. This was a local prospective plan without an independent public timestamp. Two disjoint shards each covered 275 sentences, with 55 per genre and two Tesla T4 workers per shard.

| Structural outcome | C2 engineering | B5 combined |
|---|---:|---:|
| Initially accepted | 248 | 248 |
| Rescued | 134 | 155 |
| Recovered among eligible failures | 45.12% | 52.19% |
| Final accepted | 382 (69.45%) | 403 (73.27%) |
| Rejected | 168 | 147 |

Of 302 initial failures, five were truncated and had no candidate. They count as rejections. The **297 eligible failures** are sentences with decoded candidates. The **297 source families** group the entire sample for statistical analysis. The equal counts are coincidental.

### Paired structural effect

Both arms accepted 378 sentences and both rejected 143. B5 alone accepted 25 and C2 alone accepted four. The net gain was 21/550, or **+3.82 percentage points**. Both shards gained acceptances, nine in the first and twelve in the second.

### Why account for source families?

Sentences from a thread can share wording and context. For the single confirmatory endpoint we summed paired differences inside each family, then considered every sign reversal of those sums. This assumes arm labels are exchangeable within families under the null and that families can be flipped independently.

Only **22 families** had nonzero sums, 20 positive and two negative. Of 4,194,304 assignments, 388 were at least as extreme in either direction. The exact **p = 0.00009251** is below the planned 0.05 threshold.

The 95% interval of **+2.19 to +5.53 points** resamples whole families within genres, averaging the five genres equally over 20,000 draws. This interval is conditional on the recorded generations. The grouping is an observable proxy for dependence.

The planned sentence-level McNemar sensitivity check gave p = 0.00010372 under independence. An additional exploratory parent-document sign-flip check gave p = 0.0003498. Neither replaces the family analysis.

---

## Correction budgets and computational cost

| Held-out resource | C2 engineering | B5 combined | Reduction |
|---|---:|---:|---:|
| Logical correction calls | 655 | 447 | 31.76% |
| Logical correction tokens | 8,081,128 | 5,682,431 | 29.68% |
| All logical calls | 1,755 | 1,547 | 11.85% |
| All logical tokens | 14,835,861 | 12,437,164 | 16.17% |
| Summed inference seconds | 37,888.60 | 34,070.62 | 10.08% |

Each arm's reconstructed standalone cost includes failed attempts. B5 saved **2,398,697 logical tokens**. The estimated saving per sentence was 0.378 corrections (95% family interval 0.316–0.443) and 4,361 tokens (3,628–5,123).

### What the hardware actually executed

The two arms shared 550 routing, 550 initial and 265 correction calls. Removing these 1,365 duplicate uses from 3,302 logical calls gives **1,937 physical requests** and **17,106,793 physical tokens**. The concurrent shards took about 3 h 31 min and 3 h 22 min. The 63.6-minute difference in summed inference duration adds individual request times. Wall-clock savings between separate arms were never measured.

![Held-out acceptance counts by budget](figures/06-budget.svg)

**B5 with two corrections passed 396/550 (72.00%)** using 401 corrections, exceeding C2's 382 with three. A third correction added three C2 and seven B5 passes. Earlier budgets are secondary views of stored trajectories. The initial row precedes deterministic repair. These findings leave the default teacher budget at one.

---

## Failures and observed strategy use

![Mutually exclusive failure counts](figures/08-failures.svg)

### Missing assertions or rules

The first two rows total **56 C2 and 57 B5** rejections. Each arm returned 53 decoded objects with no entities, assertions or rules. Three C2 and four B5 objects contained only entities. Validation requires at least one assertion or rule. These objects differ from malformed JSON, an empty response or generation cut short by the output limit.

This group averaged 36.8 characters against 85.5 overall. Short fragments, headers, signatures and interjections may offer little expressible content. The input mix and validator requirement may both contribute. Assigning every rejection to a model defect would overstate the evidence.

The chart uses one first terminal diagnostic per failure. The underlying validator may emit several messages. Secondary indicators can overlap, for example an unknown reference within a rule. Counting every indicator can exceed the number of rejected sentences.

### What happened along the correction paths

Of 25 B5 gains, 13 involved a final C2 type error and ten a role error. B5 used type guidance on 52 sentences and role guidance on 97, with 26 receiving both. Ten quote edits affected four sentences, yielding one direct deterministic rescue.

The 103 early-stopped sentences were associated with 181 of 208 fewer calls. For 87 matching prefixes, C2 never subsequently passed. The other 16 histories had diverged, including two regressions. We cannot observe their B5 continuations. The held-out design cannot isolate the effect of each component.

---

## Content preservation and conclusions

| Measure | Development | Held out |
|---|---:|---:|
| Sentence records | 100 | 550 |
| C2 acceptance | 66% | 69.45% |
| B5 acceptance | 70% | 73.27% |
| Absolute gain | +4.00 pp | +3.82 pp |
| Logical correction calls saved | 25.35% | 31.76% |
| Logical correction tokens saved | 23.63% | 29.68% |
| Gross gains / regressions | 5 / 1 | 25 / 4 |

The direction and approximate magnitude persisted. The held-out sample had shorter sentences, different family coverage and more missing-assertion or rule failures. B5 gained one, three, five, five and seven acceptances in answers, email, newsgroup, reviews and weblog respectively. These comparisons are descriptive. The samples were analyzed separately.

### What changed in the accepted content?

All 248 initially accepted payloads were preserved. Of 130 shared rescues, 17 had different extraction fingerprints. Raw counts fell on **9 of 134 C2 rescues** (seven assertion and two entity reductions) and **14 of 155 B5 rescues** (13 assertion and one entity reduction). Neither arm reduced rule counts on rescues. Three of B5's 25 exclusive passes had fewer assertions.

These changes can reflect removal of invalid or duplicate material, a different representation or loss of meaningful information. Equal counts cannot establish faithful bindings, evidence or polarity. Four C2 passes were lost under B5, two in email and two in weblog. A structural regression alone says nothing about the quality of the C2 output.

### Decision and next steps

Keep B5 experimental. Prioritize blinded review of the regressions, reductions, changed shared rescues and unchanged controls. Check participant identity, omitted facts, evidence and negation. Examine short fragments separately before proposing any change to validation.

The result applies to this balanced English sample and one shared-response run with one model and runtime. Other languages, models and independently generated initial candidates remain untested. The mentor's separate 27B server comparison and production checker integration remain open.

---

## Reproducibility and references

### Evidence preserved

| Evidence | Development | Held out |
|---|---:|---:|
| Primary outcomes | 800 | 1,100 |
| Stored lower-budget views | 200 | 2,200 |
| Verified result files | 1,593 | 5,813 |
| Physical requests | 470 | 1,937 |
| Physical tokens | 4,798,985 | 17,106,793 |

Both held-out shards passed internal completion, configuration, source, model and GPU checks. Every held-out sentence had both primary outcomes and four lower-budget views. On development, the 200 stored views covered C2. Experimental prefixes were independently reconstructed from recorded trajectories.

### Source and analysis record

- **Parser.** Neuro-Symbolic-LLM upstream revision `7ed8dae`, clean engineering `dd1e550`. The evaluation harness extracts pinned source files independently of its working tree.
- **Research.** Strategy implementation `8d88ea5`, local protocol `6c5d3cd`, held-out package `3355855`. The protocol fixes sampling seed 6190321 and bootstrap seed 6190322.
- **Runs.** Development `research_v2-27e90f8da1640f44480e` and held-out `heldout_v1-fdf3d439947e835504bc`. The original archived receipts support offline reconstruction without generating new model responses.
- **Runtime.** [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B) through [Ollama](https://github.com/ollama/ollama), quantization Q4_K_M. The model digest begins `500a1f067a9f7826`.

### Corpus and distribution

[UD English EWT r2.19](https://github.com/UniversalDependencies/UD_English-EWT/tree/6b021622f3ab7902730f313fa5955a8b8cdd52b8) supplied the held-out sentences. The development sample used the [earlier training split](https://github.com/UniversalDependencies/UD_English-EWT/tree/4dc8e10cf32352e11ab2c46e024b19853b91546e). UD English Web Treebank annotations and database rights © 2013–2021 Board of Trustees of The Leland Stanford Junior University, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Underlying texts have separate rights. This report distributes aggregate findings only.

The supplementary figures provide all ten charts. Their source data contain counts and summary statistics. Rebuilding the report from those aggregates is independent of access to the private receipts needed to audit individual generations.
