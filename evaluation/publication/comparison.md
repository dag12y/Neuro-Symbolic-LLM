# Development and held-out comparison

Both experiments used shared initial responses and the same frozen engineering and combined policies. Differences are descriptive across samples. Only the held-out comparison tested the prospectively specified primary hypothesis.

| Measure | Development | Held out |
|---|---:|---:|
| Sentences | 100 | 550 |
| Initial acceptance | 35% | 45.09% |
| C2 engineering | 66% | 69.45% |
| B5 combined | 70% | 73.27% |
| Gain in percentage points | +4.00 | +3.82 |
| B5-only / C2-only | 5 / 1 | 25 / 4 |
| Logical correction calls saved | 25.35% | 31.76% |
| Logical correction tokens saved | 23.63% | 29.68% |
| C2 / B5 rescues with fewer raw items | 6 / 6 | 9 / 14 |

The development sample was reused and the exact McNemar result was inconclusive (p = 0.21875). The separate held-out family test found a significant structural gain (p = 0.00009251, 95% bootstrap interval +2.19 to +5.53 points). Do not pool them. The two samples cover 68 and 297 family proxies respectively. Mean length fell from 109.89 to 85.48 characters. B5 rejections with decoded JSON lacking any assertion or rule increased from 2/30 to 57/147. The held-out total includes 53 fully empty and four entities-only objects. [Primary failures and overlapping diagnostics](RESULTS.md) use different counting rules.

Lower-budget results are dependent trajectory prefixes. Held-out C2 passed 353, 379 and 382 sentences at budgets 1–3. B5 passed 360, 396 and 403. The engineering default remains one. The standalone cost reconstruction establishes lower logical usage under the common-start design. Separate wall-clock savings and semantic accuracy remain unmeasured.
