> Historical snapshot before held-out inference. See the [completed study](../../publication/RESULTS.md) for current findings.

# Teacher correction · Research V2

**Recommendation.** Carry the combined strategy into a preregistered held-out study. Keep production unchanged. We found more structurally valid documents and lower logical cost on a development sample. The acceptance difference is uncertain and semantic correctness remains unmeasured.

**Design.** One Qwen3 8B Q4_K_M run covered 100 English Web Treebank documents across five genres. Each document used a shared engineering route and extraction, then the real parser for each arm. Upstream retained its own single-correction behavior. The upstream initial schema has a descriptive wording difference, so this comparison conditions on the same initial responses. The other correcting arms allowed three attempts. The semantic checker was disabled.

| Configuration | Passed / 100 | Correction calls | Correction tokens |
|---|---:|---:|---:|
| Initial only | 35 | 0 | 0 |
| Original upstream | 58 | 65 | 853,649 |
| Clean engineering | 66 | 142 | 1,852,456 |
| Stop on repeat | 66 | 108 | 1,426,518 |
| Quote repair | 66 | 142 | 1,852,456 |
| Type feedback | 69 | 137 | 1,798,105 |
| Role feedback | 69 | 137 | 1,795,063 |
| Combined | 70 | 106 | 1,414,692 |

**Interpretation.** Relative to engineering, combined gained five documents and lost one. Exact paired p = 0.21875, Holm-adjusted p = 1 across five contrasts. The simultaneous interval spans −8.88 to +15.82 percentage points. At a shared single-correction limit, recorded prefixes gave 58 upstream, 60 clean and 64 combined. Two combined attempts gave 68.

Stopping alone preserved all 66 engineering passes. Type and role feedback recovered different documents. Conservative quote repair found no eligible edit. Combined used 25.35% fewer logical correction calls and 23.63% fewer correction tokens than engineering. Shared execution used 470 physical calls. Standalone elapsed savings were not measured.

**Risk.** One additional acceptance dropped a failing assertion. Two joint successes changed participant bindings or coverage. Quote grounding and type mismatch accounted for 19 of the 30 remaining failures. Human fidelity assessment and fresh held-out inference remain necessary for stronger claims. The proposed server-side 27B prompt comparison is still outstanding.
