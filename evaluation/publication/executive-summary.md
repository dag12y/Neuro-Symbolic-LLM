# Teacher correction for a neuro-symbolic parser

**Engineering contribution.** I added configurable teacher retries, precise diagnostics, saved failure state and replay without repeating extraction. The default is one correction. Students still generate once and retain automatic repairs.

### Can we recover more valid structures at lower cost?

A separate research branch compares clean engineering (C2) with combined correction (B5). B5 stops on repeated failed candidates, restores unambiguous quotes and adds type and role guidance. Both policies allow up to three corrections.

On 100 development sentences, Qwen3 8B improved from 66% to 70%. Five gains and one loss were inconclusive (exact McNemar p = 0.21875).

### Held-out English Web Treebank evaluation

The protocol, sample identity and configurations were frozen locally before inference. Both arms received the same initial responses for 550 fresh sentences across five equally represented genres.

| Outcome | C2 engineering | B5 combined |
|---|---:|---:|
| Structurally accepted | 382 (69.45%) | 403 (73.27%) |
| Recovered among 297 eligible failures | 134 (45.12%) | 155 (52.19%) |
| Logical correction calls | 655 | 447 |
| Logical correction tokens | 8,081,128 | 5,682,431 |

> **25 gains and four regressions** gave 21 additional acceptances. The gain was **3.82 percentage points** (95% interval +2.19 to +5.53). The two-sided family sign-flip test gave p = 0.00009251.

The analysis grouped related sentences from 332 parent documents. Of 297 source families, 22 had a nonzero difference. B5 used 31.76% fewer correction calls and 29.68% fewer correction tokens on reconstructed standalone paths. The shared run did not measure separate wall-clock savings.

### Recommendation

Review the engineering change separately. Keep B5 experimental. Semantic accuracy remains unknown. Fourteen B5 rescues had reduced raw counts, including three B5-only passes with fewer assertions. Prioritize blinded review of those cases and the regressions. Confirm the external checker owner and the separate 27B comparison.
