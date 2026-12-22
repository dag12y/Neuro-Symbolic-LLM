# Structural correction study

Start with the [executive summary](executive-summary.md), [main report](research-report.md), [failure definitions](RESULTS.md) and [two-sample comparison](comparison.md). The [aggregate data](aggregates.json) and [ten SVG figures](figures/) are shareable without private model responses.

## Offline publication build

From the repository root, use Python 3.12 with markdown-it-py, Chromium on PATH as chromium, librsvg's rsvg-convert, Noto Sans, Noto Serif and DejaVu Sans. No model, service or raw data is needed for rendering. The editable Markdown uses horizontal rules to separate print pages. The build embeds figures in HTML and exports both vector and high-resolution raster versions.

```bash
cd evaluation
python -m publication.render .local/report-build
pdfinfo .local/report-build/research-report.pdf
pdfinfo .local/report-build/executive-summary.pdf
```

Expect nine A4 pages and one A4 page respectively with the reference fonts. Check page breaks if substituting fonts. The report references EWT and the database license. Keep source texts, responses, screening records and annotation material private.

## Restricted offline verification

The [development reconstruction](../research_v2/analysis/README.md) and [held-out merge](../heldout_v1/README.md) require authorized private archives, their exact inputs and pinned Git revisions. Use the separately fetched engineering branch for the dd1e550 object. The evaluation checkout itself descends from 342aca4. Run only on existing local artifacts with the benchmark Python dependencies.

```bash
export PYTHONPATH="$PWD:$PWD/.local/deps"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
python -m publication.verify > .local/recomputed.json
cmp publication/aggregates.json .local/recomputed.json
mkdir -p .local/test-temp
TMPDIR="$PWD/.local/test-temp" python -m pytest -q research_v2/tests research_v2/analysis heldout_v1 publication
```

The checker uses the preserved development archive under .local/research_v2/results-v1, its phase5/final analyses, the heldout_v1 corpus and input bundle and heldout-execution-fdf3d439/results-v1 original and merged outputs under .local. It verifies archive digests and internal manifests and recomputes aggregate comparisons. The private test skips when the archives are absent. The held-out builder serializes the file map in directory traversal order. Different filesystems can change that order and hence the rebuilt ZIP hash with identical inputs. The executed input digest remains authoritative. Do not replace the archived bundle or relax the digest check.
