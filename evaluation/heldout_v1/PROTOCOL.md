# Held-out English Web Treebank comparison · protocol 1

Frozen before inference. Does combined teacher correction improve structural acceptance relative to clean engineering on fresh project-held-out sentences? A structural pass is the production parser returning an accepted extraction. Semantic quality is outside this endpoint.

## Fixed inputs and interventions

Use UD English EWT r2.19 at 6b021622f3ab7902730f313fa5955a8b8cdd52b8. The release changelog and tag identify r2.19 despite a stale README header. Use whole CoNLL-U text fields with alphabetic content and 20–600 characters, matching the earlier sampling script at 515fe6b. Take all three UD splits. This designation concerns prior project use, independent of the pretrained model and UD supervised training partitions. Evaluation fields are sentence ID, text and corpus ID only. No annotation or grouping enters prompts.

The development archive and local project records are exclusion evidence only. Remove known IDs, raw and NFKC casefold whitespace matches, known parents and broader source families. Exclude recognizable email and telephone patterns. Remove exact, normalized and near duplicates in train/dev/test file order. Near means Jaccard at least 0.80 on character four-gram sets after word normalization, or on word sets for strings of at least five words each. This heuristic can miss paraphrases. Exclusion counts are sequential.

Use family-balanced sampling without replacement with seed 6190321. Draw one sentence per available family each randomized round, favoring the least sampled parent, choosing ties and sentences randomly. Group by answer thread, review ID, Enron file prefix before the underscore, weblog site/author prefix and newsgroup forum with cross-post thread joins. These are conservative observable proxies, with residual dependence possible. Target 110 sentences per genre. Pair adjacent lengths within genre, randomize orientation and shuffle pairs. Worker is row index modulo two. Shard is (pair index + worker) modulo two. Each predeclared shard includes 55 of each genre. The primary population is this balanced sample, without weighting to corpus prevalence.

- Sentence file SHA-256 2c9ec9c844a14b6169c15cfc23888a8f66a8063ecab12d1b469013b526173bd8
- Manifest SHA-256 e72184de7a7b41e84e3bc5242ea2ea30d714123919356cf2f461d0e3ac830c40
- Implementation 8d88ea560a9020309e647ecf2d716aa825c89665 on dd1e550542e74849fef585aeb8e06497ab3919af
- C2 control_engineering, three structural corrections, fingerprint 3d12b56b1d5a3119a9de828c2f1e34b514dc7ecca13a8d3d84ebddde1e57aee0
- B5 b5_combined_correction, same budget plus quote repair, repeat termination, type and role guidance, fingerprint 9cc59491df625d3f152b116c5ea5edf74695ea1a73fe1f57f6b954d9156b2de5

Use the Research V2 pinned Qwen3 8B Q4_K_M with Ollama 0.40.21, context 32768, output ceiling 10000, temperature zero, no generation seed, thinking and semantic checking off. Keep production prompts, automatic repairs, validation and structured output. Run C2 then B5 with separate parser state and identical initial physical calls. Share only exact request occurrences per sentence, including full settings, model, schema and ordered prompt. A second identical request in one trajectory requires a second response. Budget-one and budget-two views re-execute the frozen logic from recorded prefixes only. No training, strategy selection, response retries for quality, adaptive expansion or performance-based exclusions.

## Inference plan

The sole confirmatory endpoint is the paired B5 minus C2 acceptance difference in percentage points across all 550 sentences. Use a two-sided 0.05 test. With repeated sources, compute the exact distribution under independent sign reversal of each entire family's sum of paired differences. Compare the absolute observed sum to both tails including ties. This tests exchangeability of arm labels within independently sampled families under the sharp null. A few large families or asymmetric differences constrain interpretation. Report exact two-sided binomial McNemar as an independence sensitivity check only. If every record has an independent family, McNemar is primary. Report discordances, gross gains, regressions and net change.

Resample whole families with replacement within genre, preserving all paired outcomes and depths, retaining the observed family count per genre. Average within-genre sentence means with equal genre weights. Use 20,000 draws, NumPy default_rng seed 6190322, percentile 95% intervals for acceptance and efficiency. These intervals describe sampling variation conditional on recorded generations. Flag degenerate bootstrap intervals. Primary efficiency estimates are C2 minus B5 correction calls and correction input-plus-output tokens per sentence. All efficiency estimates, budgets, genres, failure transitions, activations, content flags and historical contrasts are descriptive or exploratory. No additional confirmatory tests or pooling with the development data.

Count routing, malformed and truncated document failures as rejections. Count a rescue only for an initially invalid candidate that eventually passes, including deterministic repair. Separate all initially rejected and decoded eligible denominators. Retain absent metrics as null. Infrastructure errors interrupt execution. Never score missing pairs as rejections. No inferential report until complete verified coverage, regardless of interim results. Resume only under identical run, dataset, shard, source and settings identities. Combine both disjoint shards before inference on the paired outcomes. No analysis-dependent stopping or switching between designs.

## Planning limitations

At 10% discordance and four percentage points improvement the exact independent-pair calculation gives 82.6% power at 550. There are only 297 family proxies and 332 distinct parent documents. Effective sample sizes from a common correlation design effect are scenarios, not power guarantees for the clustered test. Results may remain inconclusive. Pretraining exposure, unidentified conversations, unarchived development examples and external overlap cannot be ruled out.
