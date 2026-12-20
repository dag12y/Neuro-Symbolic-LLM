# Offline correction audit and human review protocol

Run from the evaluation directory. Use the existing Python environment with NumPy, SciPy, PyYAML, pytest and the frozen parser dependencies. Keep the original input bundle at `.local/input/paired-qwen.zip.bin` and results at `.local/archive-v1/paired-results.zip`. No GPU, server or credentials are needed. The scripts are specific to the authenticated 100-source archive. They fail on changed inputs. Do not run the launch script.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
PYTHONPATH="$PWD/.local/deps" python offline/archive.py --replay
python offline/investigate.py
python offline/packets.py --readers 2
python -m pytest offline/test_research.py -q --basetemp="$PWD/.local/phase2/browser-fixture"
```

The synthetic browser test needs Node, playwright-core (installed or point PLAYWRIGHT_CORE at its entry file) and Chromium (override CHROMIUM if necessary). The pytest temporary folder is disposable. For the original synthetic harness run `PYTHONPATH="$PWD/.local/deps" python verify_offline.py`. The authenticated parser replay runs from scratch copies of the input bundle with an empty mock queue, so a missing receipt cannot trigger inference. Reported timings come from the original calls.

## Evidence and limits

The shared initial extraction is B0. B1 uses upstream with one correction. B2 through B5 use the engineering implementation with limits of one through four. The engineering trajectory supplies the initial responses to both implementations. Each implementation generates its corrections independently. The offline replay rechecks routing, all prefix decisions, validation feedback, accepted output and the upstream request difference. Initial schema description drift precludes claiming independently sampled whole-pipeline equivalence.

Under `.local/phase2/internal`, request_trace.csv links physical receipts to prompt, schema, raw response and candidate identities. structural.csv separates physical from reconstructed usage. paired_statistics.json reports right (engineering) minus left (upstream). The exact two-sided McNemar test conditions on discordant pairs. A conservative paired 95% interval takes extrema of q(2p−1) over simultaneous 97.5% Clopper–Pearson intervals for discordance q and engineering's share p of discordances. Inference beyond this reused corpus requires independent sources.

See stopping.md for retrospective policies. Only decisions within observed prefixes are possible. diagnostics.py separates the first validator error from additional raw indicators, which may be repaired or masked. It compares multisets across the full trajectory. Values or counts changing need human interpretation. Files here contain research hypotheses, source text and identifying metadata. Never give this directory to readers.

## Reader protocol

Freeze this code, rubric and packets before distribution. Keep the entire .local tree private. Back up private/seed, inventory and reader keys together with the packets on authorized offline storage. Rebuilding uses the same secret and frozen inputs. Do not regenerate or edit packets during annotation. Independent shuffled orders and opaque labels are specific to each reader. Source identity and the complete arm mapping stay in private/. Each handoff/reader-N subdirectory contains separate four-file archives. Give each reader only their own pilot/review.zip first. Extract to an isolated local folder and open review.html. Keep the files and all exports confidential.

The pilot deliberately includes all discordances, late rescues and raw assertion reductions. Within each remaining genre stratum sample up to one shared rescue and two initially accepted controls uniformly without replacement. Sampling rates are recorded in workload.json. Treat this as a targeted diagnostic exercise. Record completion time and ambiguity without revealing methods. If instructions, candidates and rubric stay unchanged, readers may import their pilot JSON into their own complete packet. If meaning or scoring changes, increment the rubric version, freeze a fresh set and re-rate affected material. Finish independent absolute ratings before any comparison or discussion. Lock primary ratings before separately offering supplement/review.zip to study earlier candidates. Keep diagnostic results outside all primary estimates. Avoid reader exposure to the private review, aggregates and answer keys. Repeated texts can still be recognizable.

## Locked analysis plan for Meaning-1.0

Use one final export per reader. JSON is preferred. CSV is supported directly by the validator. Keep original exports immutable. After all readers finish, run for example

```sh
python offline/annotations.py complete reader-1=.local/phase2/private/one.json reader-2=.local/phase2/private/two.csv --out .local/phase2/private/scored.json
```

Choose a fresh destination. The strict default rejects missing, conflicting, duplicate or out-of-packet judgments. Use --allow-partial only for completeness checks. Never report incomplete results as final. The optional --thresholds file supplies a JSON object with all eight dimension names mapped to integer minima from 0 to 2. Declare alternatives before unblinding and report them as sensitivity analyses. Do not optimize thresholds against observations.

- Availability is the fraction of sources with accepted output in an arm. A missing output has no assertions to rate.
- Conditional quality is the reader mean of the equally weighted applicable dimension scores (0–2), averaged by source among rated accepted documents. Report dimension-specific denominators and critical-error rates. Assertion correctness is the within-card fraction of determinate claims rated 2, averaged over readers and then documents. Report Unsure counts separately. Exact binding is the share of determinate binding scores of 2.
- The primary useful-yield rule requires usefulness, completeness, supported content, binding, grounding and logic at 2 where applicable, entities and predicates at least 1, no critical error and no claim scored 0. This makes central omissions and unsupported content disqualifying while permitting minor naming or relation imprecision. N/A is excluded only where allowed. An uncertain applicable score, claim, critical judgment or missing reader leaves usefulness unresolved. Report the fraction of readers meeting the rule per source. Only availability failures contribute an automatic zero to yield across the full source population. Report bounds if unresolved. No semantic zero is imputed for an unavailable individual claim.
- The primary semantic contrast compares upstream and engineering at one correction on jointly rescued sources, alongside joint acceptance and all-source useful yield. Higher budgets, depth and count-loss strata are descriptive, with changing case mix. Pair by source, including identical accepted outputs as ties. Average within source before paired resampling (10,000 source draws, fixed seed, percentile intervals). Report resolved pair counts. Agreement uses exact coincidence and unweighted-category Cohen kappa with equal total weight per source split over its common candidates. Undefined kappa stays missing. Keep each reader's original judgments. Resolve discrepancies through a separate blinded adjudication only after freezing independent returns.
- Do not use the pilot for a population accuracy claim. The full inventory retains unavailable documents in yield denominators. No result from this reused dataset establishes performance on unseen material.
