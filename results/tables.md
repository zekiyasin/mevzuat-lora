
**eval set (n=35)**

| Metric | Qwen3-4B base | Qwen3-4B + LoRA | Claude Opus 5.5 (teacher) |
|---|---|---|---|
| Follows the answer format | 94% | 100% | 100% |
| Every citation is a retrieved article | 80% | 100% | 100% |
| Quotes that are verbatim | 57% | 94% | 91% |
| Cites the gold article (answerable) | 81% | 84% | 100% |
| Answers answerable questions | 97% | 87% | 100% |
| Refuses out-of-scope questions | 50% | 100% | 100% |
| Seconds per answer | 4.3 | 6.3 | 4.5 |

**test set (n=122)**

| Metric | Qwen3-4B base | Qwen3-4B + LoRA |
|---|---|---|
| Follows the answer format | 97% | 100% |
| Every citation is a retrieved article | 90% | 99% |
| Quotes that are verbatim | 61% | 97% |
| Cites the gold article (answerable) | 89% | 94% |
| Answers answerable questions | 100% | 98% |
| Refuse/answer decision agrees with teacher | 88% | 91% |
| Seconds per answer | 4.1 | 5.1 |

**LoRA checkpoints and fusing** (eval / test)

| Variant | Format | Grounded | Verbatim quotes | Gold cited | Answered | Out-of-scope refused | Agrees with teacher | tok/s |
|---|---|---|---|---|---|---|---|---|
| 1 epoch | 100% / 100% | 100% / 100% | 96% / 95% | 81% / 82% | 87% / 86% | 100% | 79% | 60 |
| 1.5 epochs | 100% / 100% | 100% / 100% | 95% / 97% | 84% / 94% | 87% / 95% | 100% | 86% | 60 |
| 2 epochs, adapter | 100% / 100% | 100% / 99% | 94% / 97% | 84% / 94% | 87% / 98% | 100% | 91% | 60 |
| 2 epochs, fused → 4-bit | 91% / 95% | 97% / 98% | 67% / 82% | 90% / 91% | 100% / 99% | 75% | 89% | 84 |
| 2 epochs, fused → 8-bit | 100% / 100% | 100% / 100% | 96% / 95% | 84% / 96% | 87% / 98% | 100% | 91% | 50 |
