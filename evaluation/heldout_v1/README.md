# Held-out EWT comparison

Both 275-sentence shards completed. Read the [final aggregate report](../publication/RESULTS.md) and the [protocol frozen locally before inference](PROTOCOL.md). The instructions below describe preparation and recovery. Keep the original inputs and results unchanged.

## Recreate locally

Use Python 3.12 with the existing evaluation dependencies, from the repository's evaluation directory. Keep the research Git history and private screening inputs available. The first acquisition needs access to the [official corpus revision](https://github.com/UniversalDependencies/UD_English-EWT/tree/6b021622f3ab7902730f313fa5955a8b8cdd52b8). Cached files are hash checked on every build. Only the acquisition step needs network access.

```bash
umask 077
export PYTHONPATH="$PWD:$PWD/.local/deps"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD/.local/heldout_v1"
python -m heldout_v1.freeze --acquire-only
python -m heldout_v1.screen
python -m heldout_v1.freeze
python -m heldout_v1.planning
python -m heldout_v1.build
```

Use a fresh input directory for the build. The existing package must remain intact. Tests rebuild to a temporary path and compare the digest. Sampling compares bytes if a frozen directory exists. The SHA-256 pins in paired.py block a new sample, protocol or configuration from silently replacing the local freeze. The historical inventory is machine-specific. Use the original private history.json for exact reproduction if the available screening inputs change. The prior authenticated development archive is needed for runtime calibration only.

## Synthetic execution

Use fresh paths. The two workers use synthetic responses and ordinary parser validation. No past model answer is an input to this runner.

```bash
bundle="$base/input/heldout-comparison.zip.bin"
digest=$(sha256sum "$bundle" | cut -d' ' -f1)
payload=$(mktemp -d "$base/payload.XXXXXX")
unzip -q "$bundle" -d "$payload"
(
  cd "$payload"
  export PYTHONPATH="$payload:$base/../deps"
  python -B -m heldout_v1.execute --mock --scope all --bundle "$digest" --out "$base/full"
  python -B -m heldout_v1.execute --mock --scope 0 --bundle "$digest" --out "$base/interrupt" --hours .005
  python -B -m heldout_v1.execute --mock --scope 0 --bundle "$digest" --resume "$base/interrupt/heldout-results.zip" --out "$base/shard0"
  python -B -m heldout_v1.execute --mock --scope 1 --bundle "$digest" --out "$base/shard1"
  python -B -m heldout_v1.execute --merge "$base/shard0/heldout-results.zip" "$base/shard1/heldout-results.zip" --out "$base/merged"
)
python -m pytest -q research_v2/tests research_v2/analysis heldout_v1
```

The interruption timer is for simulation only. Confirm that the interruption status is partial on the local host. The private integration tests check archives and paired outcomes, excluding only two local wall-clock fields in cross-execution equality. Tests requiring absent private artifacts will be explicitly skipped.

## Execution design and recovery

The **only** candidate upload directories are kernel and .local/heldout_v1/input. Do not publish the research checkout, inventory, corpus downloads, review folder, analysis or synthetic outputs. Review third-party text rights and privacy before authorizing private processing. The dataset metadata uses Other because the bundle mixes project source with the EWT database selection. The latter carries its own license and notice. Dataset and notebook must both remain private.

One notebook can select scope 0, 1 or all. Scope 0 is the prepared default. For two separately authorized executions, change only the scope string to 1 for the second, record the new notebook digest and use the identical input bundle. Use fresh private notebook outputs for each. Never pool an all run with shards. Disable any automatic retries. One full run is an alternative with elevated timeout risk. The experiment includes exactly two primary configurations even though the existing preflight also imports the upstream parser for compatibility.

No intervention based on interim outcomes. Check quota, actual session limit, private settings, accelerator and download availability before execution. The original setup tests the runtime, model digest, two GPU allocations and dependencies. Both completed shards passed the runtime checks. A hard deployment deadline for starting new requests is 10.5 hours from startup, including setup. This reserves 90 minutes against the [documented 12-hour GPU session](https://www.kaggle.com/docs/notebooks) for pending calls, verification, reporting and packaging. The original HTTP request timeout is 20 minutes. Local atomic receipts, hashed outcomes, paired completion markers and separate worker progress survive only while accessible. Every 30 minutes a compressed progress snapshot captures immutable receipts and supporting evidence. Its omitted result files and completion markers are rebuilt by re-executing the real parsers from receipts. Estimated 10–20 snapshots per session depending on duration. The final archive includes complete state. Check the internal status even if the notebook appears successful.

If a session pauses, download the final partial archive when available, otherwise the latest available progress snapshot. Verify the SHA256SUMS inventory and archive digest locally. Keep the original immutable. After separate approval, attach a verified snapshot privately, set resume to its path and retain the same scope, notebook logic and input digest. A completed run cannot be resumed. If Kaggle discards the session before persisting either archive, recovery is unavailable. Never infer results from missing records. A replacement execution needs explicit authorization. Preserve separate failed-run costs where available. Session time covers the cumulative recorded attempts through the last durable boundary and excludes lost work.

For the two-shard design, preserve both completed archives to separate directories. From the same extracted payload use the --merge command above with the two real archive paths and a fresh output path. It verifies archive membership, hashes, run and source identity, GPU evidence, disjointness, receipt links and full coverage. The primary sample is analyzed once after merging. No model is needed to merge. Retain both immutable archives, which contain the full trajectory histories.

## Reading the evidence

- The output definition pins every input file and configuration. Discover aligned source groups through dataset_manifest.json in the frozen input. Only the three sentence fields enter the parser.
- Primary and prefix CSVs contain separate logical costs. Secondary views add no physical calls. Each document folder stores sealed raw requests and responses, validation history, actions and outcomes. Physical costs sum each unique receipt once. Actual elapsed time is in status.json or the two recorded session durations in merge.json. Successful-only per-rescue metrics exclude failed paths. Overall per-rescue metrics include them.
- The comparison report is generated for complete real executions. summary.json separates clustered inference from independence sensitivity tests. Confidence bounds for gain are fractions, while delta_pp is in percentage points. Calls and tokens saved use C2 minus B5. Early-stop continuations apply only with identical C2 request prefixes, and even then remain conditional on C2 behavior. The aggregate interaction field lists strategies observed anywhere on the trajectory, including sequential activations.
- Raw first-to-last decoded changes are conservative screening indicators. Argument IDs or ordering alone can trigger a binding flag. They do not score semantic correctness. Prefixes rerun the parser at the target budget, including the difference between noticing a repeat and actually saving a call. Divergent or unavailable receipt requests fail verification.
- The development comparison remains descriptive. The separate mentor server benchmark under R5 and checker ownership remain outstanding. R6 naming is applied to this research namespace. No earlier experimental strategy was migrated.
