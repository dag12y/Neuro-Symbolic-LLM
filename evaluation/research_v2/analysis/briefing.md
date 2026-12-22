> Historical snapshot before held-out inference. See the [completed study](../../publication/RESULTS.md) for current findings.

# Five slides for research discussion

## 1 · Why correction matters
- Initial validation accepted 35 of 100 sources.
- Corrections can restore structure, consume repeated calls or remove difficult information.
- Objective — preserve useful content while reducing wasted generation.

## 2 · Paired design
- Qwen3 8B, five genres, 20 sources each, two T4 workers.
- Eight arms share initial engineering responses. Upstream uses its native correction.
- One upstream correction against up to three elsewhere. Compare equal-budget prefixes separately.

## 3 · Where the gains came from
- Clean engineering accepted 66, stopping 66, quote repair 66, type 69, role 69 and combined 70.
- Type and role shared one of their six distinct incremental gains.
- Combined added five, lost one and changed two joint successes.
- Show figures 01 and 07.

## 4 · Efficiency
- Combined saved 36 logical calls, 437,764 tokens and 1,185 summed seconds against clean engineering.
- Earlier passes saved nine calls and earlier repeat terminations saved 27.
- All arms together required 470 physical calls. No measured standalone wall-clock comparison.
- Show figures 05 and 06.

## 5 · What is still uncertain
- Exact paired p = 0.21875. The sample was used for development.
- One incremental pass removed a failing relation. Quote and argument validation still dominate rejections.
- Keep the production default. Prioritize independent held-out confirmation and blinded fidelity assessment.
- Show figures 09 and 11.
