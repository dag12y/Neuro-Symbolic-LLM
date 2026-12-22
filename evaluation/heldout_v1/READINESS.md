> Historical snapshot before held-out inference. See the [completed study](../publication/RESULTS.md) for current findings.

# Pre-execution review · frozen paired correction study

**Recommendation — two separately approved, predefined shards of 275 sentences each.** One 550-record session is possible under central assumptions, with too little reserve for variation in model output length. The 550-record sample and analysis plan remain fixed. This is a local preparation report. No held-out acceptance results exist.

## What is held out

The source is the official [UD English Web Treebank r2.19](https://github.com/UniversalDependencies/UD_English-EWT/tree/6b021622f3ab7902730f313fa5955a8b8cdd52b8). We checked the tag, Git blob identities and release notes. The release README header still refers to 2.18. The changelog includes 2.19. The [copyright section](https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/6b021622f3ab7902730f313fa5955a8b8cdd52b8/README.md) specifies CC BY-SA 4.0 for database rights and annotations and separately identifies possible third-party rights in the underlying texts. The private bundle carries attribution, extraction notice and license. Confirm project clearance for third-party processing of the texts before upload. No clearance for unrestricted redistribution is inferred.

The original evaluation treated a whole sentence text field as one SourceDocument, including fragments. The same 20–600 character length and alphabetic tests are used. No syntax, POS, gold labels or extra context enter the parser. The held-out sample draws across all three UD splits. Earlier sampling drew from train only. Balancing families changes inclusion probabilities. This is a comparison within a frozen, genre-balanced sample.

The inventory scanned 11,830 unique local files or archive members across project checkouts, accessible backup and downloads, including previous source records, evaluation and annotation artifacts, parser examples and distillation candidates. It inspected data, test, configuration, script and parser trees on 14 local branch tips. It identified 100 distinct EWT IDs and 143 unique text keys including prompts and fixtures. All 100 development IDs matched the source corpus. A second literal search for the selected sentences and identifiers found no additional project matches outside the screening materials. Private inventory paths and texts are excluded from the notebook and review packet.

Screening recognizes explicit IDs, selected source fields and example formats, with limited recursion into archives. It cannot rule out text embedded in unsupported binary formats, unrecognized fields, unarchived work, deleted revisions, other systems, undocumented training runs or Qwen pretraining. No separate local EWT training cache was identified. Similarity thresholds are conservative heuristics. A group key is a proxy, not proof of independent authorship.

| Sequential screening step | Removed |
|---|---:|
| Previously evaluated IDs | 100 |
| Additional historical exact text | 3 |
| Additional normalized historical matches | 0 |
| Other sentences from known parents | 4,376 |
| Broader source-family overlap | 979 |
| Length or no alphabetic content | 2,064 |
| Contact patterns | 129 |
| Additional historical near matches | 0 |
| Internal exact duplicates | 157 |
| Further normalized duplicates | 0 |
| Internal near duplicates | 38 |

Of 16,622 source sentences, 8,776 remained eligible. The random seed was fixed at 6190321 before sampling. Frozen sample recreation reproduced the same bytes. The split counts are 199 train, 154 dev and 197 test. The resulting median is 70 characters versus 94.5 historically. The mean is 85.48 versus 109.89. Development performance may not transfer even without strategy changes.

| Genre | Eligible | Selected | Parents | Family proxies | Development mean chars | Held-out mean chars |
|---|---:|---:|---:|---:|---:|---:|
| Answers | 2,659 | 110 | 110 | 110 | 107.05 | 72.61 |
| Email | 2,080 | 110 | 47 | 31 | 104.00 | 72.46 |
| Newsgroup | 639 | 110 | 48 | 37 | 128.15 | 105.76 |
| Reviews | 3,187 | 110 | 110 | 110 | 84.10 | 69.54 |
| Weblog | 211 | 110 | 17 | 9 | 126.15 | 107.02 |

## Power and estimand

There are 332 parents and 297 family proxies. Sentence-level McNemar is a sensitivity analysis. The confirmatory test flips entire family sums under joint exchangeability. The bootstrap resamples families within genres. Nine weblog clusters make subgroup inference particularly fragile. No semantic score will be inferred from acceptance.

Independent design calculation integrates exact two-sided binomial rejection tails over the binomial number of discordances. Each cell is the first sample size on a five-record grid reaching 80% power followed by independent-pair power at 550. The coarser earlier grid rounded the four-point, 10% scenario to 550.

| Gain | 6% discordance | 10% discordance | 15% discordance |
|---|---:|---:|---:|
| 2 pp | 1,245 / 41.4% | 2,045 / 27.4% | 3,030 / 19.5% |
| 3 pp | 565 / 79.0% | 920 / 56.2% | 1,365 / 40.1% |
| 4 pp | 310 / 97.4% | 520 / 82.6% | 775 / 64.3% |

For planning only, a common correlation rho on paired differences inflates variance by 1 + rho × (sum of squared family sizes / 550 − 1). For four points and 10% discordance, rho of 0.05, 0.10 and 0.20 implies approximately 463, 399 and 314 effective observations, with independent-test power proxies of 75%, 67% and 55%. The clustered design may therefore be underpowered. It remains useful for measuring effect sizes, costs and uncertainty on previously unused project data.

## Cost forecast

The previous C2/B5 union used 100 routing and 100 extraction requests, 53 shared corrections and 142 unshared corrections. That is 395 physical calls, 3,575,498 input tokens and 233,296 generated tokens. The corresponding request intervals totaled 5,748 and 6,397 seconds across the two workers. The slower worker determines the modeled completion time. Estimated central throughput is about 64 elapsed seconds per sentence with both workers together. Earlier non-stage time was 257 seconds. The underlying eight-configuration notebook used 470 physical calls. The forecast uses only the matched two-arm subset.

For 550, the central scenario projects 550 shared routes, 550 shared extractions, about 292 shared corrections and 781 unshared corrections. Expected physical volume is about 2,173 calls and 20.95 million tokens, including 13.97 million correction tokens. Logical calls are about 1,881 for C2 and 1,683 for B5. The expected volume is fractional before rounding. The CSV uses nearest integer ties-to-even. The observed length difference is not used to claim faster inference.

| Sentences | Physical calls, central | Tokens, central | Optimistic min | Central min | Stress min |
|---|---:|---:|---:|---:|---:|
| 100 | 395 | 3,808,794 | 92.7 | 121.6 | 186.2 |
| 200 | 790 | 7,617,588 | 175.5 | 228.2 | 342.5 |
| 275 | 1,086 | 10,474,184 | 237.5 | 308.2 | 459.6 |
| 300 | 1,185 | 11,426,382 | 258.2 | 334.9 | 498.7 |
| 400 | 1,580 | 15,235,176 | 340.9 | 441.5 | 654.9 |
| 500 | 1,975 | 19,043,970 | 423.7 | 548.1 | 811.1 |
| 550 | 2,172 | 20,948,367 | 465.0 | 601.4 | 889.2 |

Optimistic assumes 80% correction volume and 90% request duration. Central holds both constant. Stress assumes 125% for each. Fixed startup, CPU and snapshot allowances are 10, 15 and 30 minutes respectively. These are scenarios, without a guarantee of bounded output lengths. The stress ceiling under a 630-minute deadline is roughly 384 records. Of the listed round sizes, 300 leaves substantial reserve. Each fixed 275-record shard is preferable. No ad hoc subset is planned.

Historical compressed receipt bytes project to 64.6 MiB for 550, excluding outcomes and metadata. Allow several times that for the final archive and separate receipt snapshot. Snapshots replace their predecessor atomically every 30 minutes, with transient extra space for staging. Model downloads and extraction dominate disk use. The runtime checks 12 GiB temporary, 1 GiB working and 10 GiB free memory per T4, then verifies actual placement. Historical residency was around 9.3 GiB per GPU. Available GPU quota was 24.70 of 30 hours at the read-only check on 21 December 2026. It can change. The published session limit is 12 hours. Confirm current terms, account readiness and free quota before each approved execution.

## Decision

Proceed to independent review of this frozen package. Prefer two predefined executions if authorized. Keep both strategies unchanged, including inactive-on-development quote repair. No selection, tuning, sample resizing or inferential comparison after only one shard. Archive both executions separately and merge paired records once. A scheduler timeout may still lose unpersisted artifacts. A new approval is required before any upload or model execution.
