> Historical snapshot before held-out inference. See the [completed study](../../publication/RESULTS.md) for current findings.

# Teacher correction on 100 English Web Treebank documents

Research V2 · Offline reconstruction of research_v2-27e90f8da1640f44480e

**Decision.** Keep combined correction as the lead candidate for replication. It accepted 70 documents against 66 for clean engineering, using 36 fewer correction calls and 437,764 fewer tokens. The paired difference rests on just six documents, including one regression. Early stopping supplied most of the efficiency benefit. Type and role feedback each contributed distinct successes. Quote repair made no edit. There is insufficient evidence to change production defaults or claim better meaning preservation.

![Cost and acceptance](figures/05_tradeoff.svg)

## Study design and hypotheses

We asked whether repeated candidates predict wasted work, conservative span restoration can resolve quote errors, catalog-specific hints improve validation, and the combination preserves recoveries at lower cost. The targets are structural acceptance, calls and tokens per fixed corpus. Semantic fidelity remains unmeasured.

The same 100 historically used English Web Treebank sources were presented in fixed order, 20 each from answers, email, newsgroup, reviews and weblog. Only the primary stage ran. Workers split even and odd positions across two independent Tesla T4s. Qwen3 8B Q4_K_M ran under Ollama 0.40.21, 32,768 context, 10,000 maximum generated tokens, temperature zero, thinking disabled and no fixed seed. The checker was off. All arms kept automatic repairs, catalog constraints and structured output.

C0 takes the initial engineering result. C1 runs upstream with its native single correction. C2 runs clean engineering with up to three corrections. B1 through B4 each add one change to C2. B5 adds all four, checking deterministic repair before repeats and giving targeted hints only on applicable failures. All stop at acceptance. Neither malformed nor truncated responses occurred in these trajectories.

Each document had one physical route and one engineering-generated extraction. C1 consumed those responses through its own parser. The native initial schema differs in descriptive SourceQuote wording, with no change to the constraint. C1's correction still used its own schema, prompt and validation. This estimates correction effectiveness conditional on shared initial responses. It cannot estimate independent end-to-end upstream generation. Request identity covered settings, exact prompt and schema. Within each document, the same occurrence of an equivalent request could be reused across arms. Another occurrence within one trajectory required its own receipt.

## Reproduction and accounting

The local analysis verified package fingerprints, 1,593 archive entries, pinned Git trees and files, source hashes and order, GPU activity during requests, two worker journals, per-document commits and physical receipt links. All 800 primary and 200 secondary pairs were unique and complete. In isolated processes the two pinned parsers reproduced decisions, payloads, errors, state and strategy events using stored responses. The one- and two-correction engineering views matched their recorded outputs. Timing is read from receipts. The offline replay does not regenerate model text. The manifest and exact versions are in analysis.json. All published receipt aggregates checked by the reconstruction agree within floating-point tolerance.

{{benchmark}}

Every arm includes 100 routing and 100 initial calls. The initial 35 acceptances are common. All 65 other documents were eligible, even when the budget was zero. Every rescue required model correction. Full denominators, successful and failed costs, latencies, attempts, repairs and activations are in benchmark.csv. A blank ratio denotes an unavailable denominator.

The 2,437 logical calls total 21,143,331 tokens. Collapsing 1,967 shared uses gives **470 physical calls** including 270 corrections. Physical input was 4,497,494 tokens and generation 301,491, totaling 4,798,985. Summed prompt evaluation plus decoding took 15,493.20 seconds across workers. Primary elapsed time was 8,405.33 seconds, and overall elapsed time including setup was 8,662.76 seconds, about 2 h 24 min. These are three different clocks. Physical receipts can have several consumers. Only six calls and 85,924 tokens were exclusive to B5. B1 and B2 required no exclusive calls. No standalone GPU wall-time reduction was measured.

## Paired outcomes and uncertainty

{{paired}}

The unit is a document. The five primary tests use two-sided exact binomial McNemar on discordant pairs, with Holm correction. The simultaneous 95% bounds combine Bonferroni Clopper–Pearson intervals for discordance and the conditional probability of a gain, evaluating the product at all four corners. They are deliberately conservative. B5 gained four points, or 6.06% relative to 66, with a 6.15 point gain in rescue among 65 eligible failures. Its discordant win fraction was 5/6 and paired odds ratio 5. With five wins in six discordances the exact two-sided probability is 14/64. None of the five comparisons establishes improved population acceptance. Equal observed totals do not establish equivalence.

Costs use 20,000 paired multinomial document bootstrap samples with seed 270901, common draws across endpoints. Percentile intervals describe a resampled corpus of size 100, conditional on these generations. B5 savings intervals are 23–50 calls, approximately 282,749–605,739 tokens and 649–1,797 summed seconds. They are pointwise, exploratory and omit seed and hardware variability. paired.csv also gives absolute and fractional changes for every cost and additional exploratory comparisons.

## Where the savings came from

B5 saved 413,476 input and 24,288 generated tokens. Correction tokens fell 23.63%, full tokens 14.03%, correction calls 25.35% and full calls 10.53%. It saved 1,184.83 summed seconds, 19.18% of correction time and 12.09% of total inference. At the observed net gain of four, costs changed by −109,441 tokens and −9 calls per additional pass. This descriptive ratio is sensitive to even one discordant pair.

C2 spent 40 corrections and 532,612 tokens on recovered paths, 102 calls and 1,319,844 tokens on failures. B5 spent 43 and 573,056 on recovered paths, 63 and 841,636 on failures. Group membership changed. Counting differences once per paired document attributes nine fewer calls to earlier acceptance and 27 to earlier repeat termination on unresolved paths. The 19 effective B5 stops occurred eight times at depth one and eleven times at depth two. Five further repeats occurred at the cap. Fifteen effective stops shared the entire prefix with C2. None of the 19 stopped documents passed under C2. The one C2 regression consumed the full budget.

Compared to B1, six calls saved on earlier passes outweighed four extra calls along longer paths. Despite two fewer calls B5 used 111.58 more summed seconds. B5 added 51 targeted guidance lines totaling 23,598 characters. For 44 requests with matching preceding candidates and diagnostics versus C2, input usage increased by 4,386 tokens. Later candidate divergence prevents isolating a pure prompt surcharge for all calls.

**Pareto comparison.** Across the eight primary points, C0, C1 and B5 are efficient for acceptance against correction calls, correction tokens and full tokens. B1 also lies on the inference-time frontier. B5 dominates C2 and all single strategies in calls and tokens, and all except B1 in summed seconds. C1 retains a low-cost operating point with fewer accepted documents. This analysis gives no utility weights to semantic risk.

## Individual strategies

**B1 · stop on a repeated failed candidate.** Every C2 acceptance and serialized result was preserved. All 108 corrections reused C2 receipts. Of 29 first repeats, ten repeated the initial candidate immediately, thirteen repeated correction one at correction two and one cycled to the initial candidate at two. Those 24 stops avoided 34 requests. Four more matched correction two and one matched correction one at the final cap. Of 24 observable C2 continuations, 23 repeated the triggering candidate again, one changed failure category and none recovered. Savings were 399,538 prompt and 26,400 generated tokens, 425,938 total, and 1,296.41 summed seconds. The triggering request is always charged.

{{history}}

**B2 · conservative quote repair.** The strategy examined 40 diagnosed quote occurrences across 13 documents. No provable span matched, no ambiguous multi-match was encountered, and no modification, failed revalidation or rescue occurred. All 100 paths, terminal candidates, errors and accepted payloads matched C2. Among the 40 checks, 23 quote word sequences skipped source material, nine differed in punctuation or spacing around punctuation, four introduced an ellipsis, three changed a number and one added control text. Counts are by check, so they include repeated candidates. Twelve terminal failures divide into seven discontinuous spans, three punctuation differences, one numeric change and one ellipsis. No diagnosed case was a simple case-only, whitespace-only, Unicode-only or occurrence-only repair. The alignment audit compares visible spans and ordered words. It cannot certify a paraphrase or prove fabrication. A punctuation-insensitive match can cross a quoted boundary. Avoid unverified rewriting or deletion. Prioritize explicit contiguous span selection and targeted regeneration when numbers or scope change. Retain B2 as a negative control and deprioritize it as an active component.

**B3 and B4 · different routes to 69.** Of the 66 accepted by both, 64 payloads matched and two differed. Three passes were exclusive to each, with 28 joint failures. Their terminal categories agreed on 90 documents, their complete request sequences on 69. They shared 76 correction receipts. No differing requests shared a response by cache identity. B3 produced 20 type hints on 13 documents, seven eventually passed. B4 produced 29 signature hints on 22 documents, twelve eventually passed. For matched states, the original request changed exactly where hints applied. No cross-strategy hints appeared in the individual arms.

{{membership}}

B3 added three passes without losing one and changed one shared output. B4 added four, lost one and changed one shared output. They had one common additional recovery. B3 was the safer observed single intervention for acceptance retention and B4 the largest source of gross recoveries. Both added three net. A role hint can resolve a role violation before a type error arises. Eight B4 hinted calls exposed a type error next. Three B3 type hints exposed a role error next. These are changes in which validator fires first. There was no direct type hint on a role error or vice versa.

## Combined behavior and conditional replays

B5 retained 65 of 66 engineering passes, 63 with identical payloads and two changed. All 35 originally valid outputs remained identical. There were 29 joint rejections. It captured all three B3 gains and three of B4's four gains. No gain was exclusive to the combination. Against B3, B5 lost one document that C2 had passed. Against B4, B5 lost a different document where role feedback alone passed but subsequent type feedback led to a repeat. The missing continuation is unresolved.

B5 used 22 type hints on 17 documents and 29 role hints on 22. Eight documents received both sequentially, never on the same request. Only one of the eight passed, also under B4. The 23 quote checks on ten documents changed nothing. All activations and immediate next diagnostics are in feedback.csv and repeat_events.csv. An activation is neither a rescue nor a causal estimate.

Exact occurrence-matched offline replays give 69 accepted with stopping plus type (106 corrections, 1,405,892 correction tokens), 69 with stopping plus role (107, 1,424,585), and exactly the same 100 paths and acceptances as B5 with quote repair disabled. Type plus role without stopping could be reconstructed for 99 documents, 70 of which passed. The last required a new request. Its range is 70–71 overall. A suppressed recovery therefore cannot be ruled out. These conditional replays use observed responses only. The design cannot identify full factorial effects.

## Budgets and marginal value

{{budgets}}

Counts are cumulative. The two lower-budget views use exact validated prefixes, checked by rerunning parser control flow with recorded requests. The zero column is shared initial validation. B5 recovered 29, four and two documents from 65, 28 and 13 correction calls. These cost 855,672, 381,278 and 177,742 tokens respectively, about 29,506, 95,320 and 88,871 per marginal rescue. Its two-call view reached 68 on 93 corrections, retaining 64 of C2's 66. At one correction B5 beat C1 by six points with seven gains and one loss (exploratory p = 0.0703125). Clean engineering at one gained four and lost two against C1 (p = 0.6875). Keep one as a defensible low-cost default. A second deserves replication for initially missing references, arity and type failures. Both third-step B5 passes began with missing references. No fourth attempt can be inferred.

## The 30 remaining rejections

| First terminal diagnostic | C2 | B5 | Interpretation |
|---|---:|---:|---|
| Quote grounding | 12 | 10 | Seven discontinuities, two punctuation and one ellipsis remain |
| Argument type | 7 | 9 | Frequently exposed by signature changes |
| Argument role | 5 | 2 | Three moved to type, one passed and one remained |
| Reference | 4 | 4 | All four persisted |
| Arity | 3 | 2 | One persisted, one each became role and type, one newly failed |
| Empty | 2 | 2 | Both persisted |
| Unsupported type | 1 | 1 | Check catalog coverage |

Four C2 type failures passed under B5, three persisted and six arrived from other categories (two quote, three role, one arity). Neither departing quote failure became an acceptance. No new primary category appeared. Nineteen documents ended on an effective repeat and eleven exhausted the budget. Raw secondary checks identify additional possible issues in eleven cases. They check literal spans and declared signatures before automatic repairs and omit open Evaluation contracts. The primary error is authoritative for the actual rejection. Unsupported types can reflect ontology coverage, coordinated actors can exceed signature arity, and fragments or unresolved references can lack context. The evidence cannot assign all blame to generation. See unresolved.csv and the private casebook.

## Preserving content

From initial to last raw candidate among rescues, assertion counts fell for six of 31 in C2, six of 31 each in B1 and B2, seven of 34 in B3, five of 34 in B4 and six of 35 in B5. No net entity or rule decreases appeared in these groups. Eight B5 rescues had an intermediate or final count reduction. Six carried content loss notes, three lost at least half their assertions and two had possible duplicate removal. The six net reductions include a removed failing relationship, a document-creation participant substitution, consolidation of six event labels into three assertions, removal of an agent relation and two repeated-looking relations. A reduced count alone is an inadequate measure of lost information.

Within B5 rescues, 32 binding, 18 predicate, 12 evidence and ten polarity multiset changes were flagged. Additions and deletions can change those bags even without an aligned polarity reversal. The stricter unique, unchanged predicate-and-grounded-arguments comparison detected no polarity reversal. It cannot assess transformed predicates. Raw deltas, normalized accepted counts and final validation changes are separate. Identical payload comparisons ignore provenance. Unique grounded identifier renaming and top-level order are normalized conservatively. Unresolved differences are flagged for review without assigning semantic labels.

| Five incremental passes | Mechanically observed change | Why fidelity remains uncertain |
|---|---|---|
| Email, type | Dropped a failing Contains relationship, two assertions to one | Remaining actor appears to be the addressee in a first-person clause |
| Newsgroup, type | Negation became a negative Evaluation | Restrictive qualification may have changed scope |
| Review, sequential hints | Requires and PropertyOf became Evaluation relations | A participant was reused in a qualification claim |
| Review, role | Negated became a negative evaluation of hesitation | Participant and negative scope still matter |
| Weblog, role | A negated claim became two Evaluation assertions | Subject and polarity may be underspecified |

One incremental acceptance involved net assertion removal. Conversely, the regression failed a binary Agent contract with two actors, whereas engineering passed after shrinking three assertions to one. The two changed joint passes reverse UsedFor participant assignments in one case and omit two named participants relative to engineering in the other. Structural validation cannot decide which interpretation is faithful. These are review priorities, with no inferred semantic accuracy.

## Genre and complexity

![Genre comparison](figures/10_genres.svg)

C2 to B5 counts out of 20 were 15→15 answers, 12→12 email (one gain and one loss), 9→10 newsgroup, 17→19 reviews and 13→14 weblog. The shorter half passed 39 vs 31 for longer sources under B5, compared with 37 vs 29 under C2. Shorter serialized initial candidates contributed three net gains, longer one. Above three initial assertions, B5 passed 20/36 vs C2 18/36. At most three yielded 50/64 vs 48/64. Sources above three entities had 31/50 vs 29/50. No status difference appeared on seven rule-bearing candidates or thirteen with multiple initial diagnostics. No initial implicit proposition variation was available under the recorded definition. These correlated, median-split summaries are descriptive. Selection from 20 documents per genre precludes strong subgroup claims.

## Research decisions and threats

1. **Freeze a new held-out comparison.** Highest evidential value, substantial inference cost. Deduplicate by parent source and text similarity against development material. Sample independent parent documents across five prespecified strata, blind assessment to configuration, and preregister B5 versus C2 and a semantic non-degradation criterion. Retain shared candidate controls and report separate seeded repeats if generation variability is a target. Under independent pairs, 10% discordance and a true four-point gain, an exact two-sided 5% test reaches 80% power by 550 documents on a 50-document grid. At 1% use 800. At 5% use about 950 for three points or 2,050 for two. Increase for clustering and exclusions. These are planning assumptions, not expected results.
2. **Audit meaning before deployment.** High value, no new inference needed for blinded human review of gains, losses, substitutions and matched unchanged controls. Automatic flags can triage cases. A separate automated judge would need validation and new inference. No semantic judging occurred here.
3. **Test contiguous source evidence.** Ten unresolved documents, medium implementation and model cost. Source offsets or exact selections could prevent altered numbers and discontinuities. Guard against losing context through an overly narrow span. New outputs require inference.
4. **Check event and participant binding.** Nine type, two role and two arity failures. High risk of semantically wrong substitutions. Inspect coordination, fallback predicates and reference scope before new inference. Then test targeted alternatives on held-out records. Four persistent reference failures merit a separate context audit. Review the three empty or unsupported cases for missing context and catalog coverage before spending GPU time.
5. **Simplify only as a research comparison.** Removing quote repair and using stop-plus-type can already be examined offline. A fresh corpus is needed to justify permanently removing a safeguard. A complete type-plus-role replay needs new inference for one missing request. Additional model sizes are lower priority and require separate compute.

The corpus informed strategy development. The observations share model draws and nested trajectories. They offer neither held-out generalization nor a causal decomposition. Temperature zero does not guarantee deterministic execution. The external server comparison, independent semantic evaluation and external checker ownership remain open. These results are ready for qualified technical discussion, with no recommendation to merge the experimental strategies into production.
