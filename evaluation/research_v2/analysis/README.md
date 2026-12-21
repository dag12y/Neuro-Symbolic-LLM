# Reproduce the offline Research V2 comparison

Run from the evaluation directory with the prepared local Python 3.12 environment. The replay uses installed NumPy, SciPy, PyYAML, Pydantic and Transformers, the existing parser dependencies, Git objects for both pins and rsvg-convert for PNG export. No network, model weights, model server or accelerator is required.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/.local/deps" python -m research_v2.analysis
```

The default destination is .local/research_v2/phase5/final. Use --name replication for another fresh directory. The inputs under .local/research_v2 are results-v1/research-v2-results.zip, results-v1/research-v2-status.json and input/correction-research-v2.zip.bin. Keep the original notebook and harness checkout available. The optional .local/archive-v1/paired-results.zip checks only agreement with earlier stopping simulation. Run sha256sum -c SHA256SUMS inside the output directory. From evaluation, use the same environment with python -m pytest research_v2/tests research_v2/analysis -q for tests. The private reconstruction test requires local inputs.

## Reading the results

- Start with report.md, figures, mentor.md, briefing.md, claims.md and compliance.md. The findings and editorial materials are specific to the hard-pinned archive. The report inserts reconstructed tables. Never repurpose the prose for another run. analysis.json records parameters, Git and input identities, versions and the replay environment.
- All outputs are private by default. Keep casebook.md, unresolved.csv, trajectories.json, document_matrix.csv, content_deltas.json and other per-document tables outside any submission or blinded packet. Treat all candidate strings as untrusted data. Use a text viewer or an importer with spreadsheet formula evaluation disabled.
- benchmark.csv and genres.csv sum logical receipt costs. Latency percentiles concern prompt evaluation plus generation, excluding network and setup. Rescued and failed columns split costs by final trajectory. Per-rescue divides all correction cost by rescues. Successful per-rescue excludes unresolved work. Ratios are blank for zero denominators. depth.csv depth zero includes the extraction only. Other rows count incremental correction costs.
- physical_receipts.csv records each document-scoped request occurrence once. Shared counts refer to logical consumers other than the generating arm. exclusive_physical.csv counts receipts with exactly one consumer. Neither is a measured standalone wall time.
- pair_inventory.csv labels the right arm relative to the left. Payload hashes sort object keys and retain order in arrays. Serialized acceptance comparisons include provenance and use the same JSON encoder for both. Anchor normalization requires unique entity mentions and avoids variable-bearing rules. Uncertain changes remain unscored.
- feedback.csv links hints to the following request. repeat_events.csv distinguishes effective terminations from repeats at the cap. quote_diagnostics.csv counts diagnosed spans per attempted check. Raw flags describe multiset changes, including additions or deletions. Matched flags require unique anchors and unchanged predicate, relation and bindings. A possible duplicate has repeated predicate, relation and ordered bindings, even if qualifiers differ.
- conditional_replays.csv uses only known documents per row. Its costs are correction-only. Paired columns for budget one compare to C1. Every request must match the actual recorded occurrence. Unknown continuations stay unknown. Additional comparisons and bootstrap intervals are exploratory.
- Repeated runs record their own Git and environment metadata. The numerical reconstruction and sampling seed are deterministic. PNG rendering can depend on local fonts and librsvg.

## Portable review copy

From the same directory and environment, run `python -m research_v2.analysis.reader` after analysis to create phase5/final.html with the installed markdown-it-py. Supply the same --name for a named run. Open the resulting file locally. It embeds only the five aggregate documents and the twelve SVG charts. The original manifest is checked for each included file. No casebook, source records, annotations, scripts or external resources are needed.
