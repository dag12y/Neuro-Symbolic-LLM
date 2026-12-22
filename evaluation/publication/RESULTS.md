# Structural correction results · December 2026

Both held-out shards completed. This aggregate report supersedes the development-only recommendations. See the [research report](research-report.md), [executive summary](executive-summary.md), [comparison](comparison.md), [locally frozen protocol](../heldout_v1/PROTOCOL.md) and [reproduction guide](README.md).

## Paired outcomes

On 550 held-out EWT sentences, C2 passed 382 (69.45%) and B5 passed 403 (73.27%). The 25 gains and four losses give **+3.82 percentage points** (95% genre-stratified family bootstrap interval +2.19 to +5.53). Both passed 378 and both rejected 143. All 248 initially valid outputs retained their fingerprints. Of 302 initially unsuccessful responses, five hit the generation limit before a candidate was available. Of 297 eligible failures, 134 passed C2 and 155 passed B5 (45.12% and 52.19%). Including the five truncations, the corresponding figures are 44.37% and 51.32%.

The protocol, dataset identity and configurations were frozen locally in Git before inference. There was no independent public timestamp. The family sign-flip test used 297 family groups over the full sample, unrelated to the number of eligible failures. The exact two-sided probability was 388/4,194,304 = 0.00009251. Only 22 families had nonzero sums. The independence-based sentence sensitivity yielded p = 0.00010372. Exploratory clustering by 332 parents yielded p = 0.0003498. The family proxy may miss dependence. Only acceptance was confirmatory.

## One terminal category per rejected sentence

| Primary failure | C2 | B5 |
|---|---:|---:|
| Fully empty structured extraction | 53 | 53 |
| Entities only | 3 | 4 |
| Unknown reference | 22 | 24 |
| Argument type | 29 | 22 |
| Argument role | 31 | 18 |
| Evidence quote | 21 | 18 |
| Initial truncation | 5 | 5 |
| Other | 4 | 3 |
| **Total** | **168** | **147** |

For decoded failures, classify the first message on the last validated candidate. The first two rows preserve the historical totals of 56 and 57 missing an assertion or rule. Their JSON decoded. An empty response has no text, malformed JSON fails decoding and truncation indicates an output limit. None of the first two rows represents those conditions. Short fragments, signatures and headers can leave little to express in the ontology. The affected sentences average 36.8 characters across the union.

Secondary indicators can overlap. The original machine summary groups combinations of codes. Splitting them gives 22/24 unknown reference indicators and two rule indicators in each arm on some of those same sentences. One C2 sentence has both predicate and quote indicators. The catch-all validator code covers 58/59 sentences, including the missing assertion or rule cases. Never add expanded indicator counts to estimate unique failures. Raw diagnostics remain with the private candidates.

## Cost and safety

The arms used 655 and 447 logical corrections and 8,081,128 and 5,682,431 correction tokens. Counting all logical tokens gives 14,835,861 and 12,437,164. The 63.6-minute reduction sums request inference durations. Actual shard sessions lasted about 3 h 31 min and 3 h 22 min. They ran both policies together. Across 3,302 logical calls, 1,365 shared uses left 1,937 physical calls and 17,106,793 physical tokens.

On the 103 stopped paths, C2 used 181 more calls in total. The 87 matching histories accounted for 160 of that difference, with no subsequent C2 recovery. The 16 divergent histories accounted for 21, including two regressions. Their B5 continuations are unknown. Quote restoration directly rescued one sentence. There were 62 type and 104 role feedback actions. Only C2 and B5 ran here, so the individual effects remain unidentified.

Seventeen of 130 common rescues changed fingerprint. Fewer raw assertions or entities appeared on nine C2 and fourteen B5 rescues, including three B5-only passes with fewer assertions. Possible causes include removal of invalid material, deduplication or loss of useful information. Review these changes and the four regressions before production decisions. Semantic quality has not been measured.
