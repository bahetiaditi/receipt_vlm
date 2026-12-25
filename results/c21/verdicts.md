Test set: CORD 100 receipts, SROIE 347. Differences in F1 points, paired 95% bootstrap intervals over receipts.

| Claim | Verdict | Evidence (test) |
| --- | --- | --- |
| 1. Fine-tuning beats zero-shot and OCR | supported | F-JSON 0.863 (seeds 0.852–0.876); vs B0-JSON +41.2 [+37.8, +44.4]; vs B2 +49.9 [+45.5, +54.1]; vs the 4B model +15.1 [+11.7, +18.1] |
| 2a. A zero-shot TOON gap exists | inconclusive | B0-JSON minus B0-TOON -6.5 (TOON parse failures 35%) |
| 2b. Fine-tuning closes it | falsified | F-TOON minus F-JSON -3.0 [-6.1, -0.2]; output-token saving -1.9% (bar +25%, falsified below +15%) |
| 3. Visual tokens can be cut | inconclusive | cheapest loss at ≤ 50% of R1's tokens: R4 4.1 points at 36% of R1's tokens (R1 0.843, R4 0.802); one seed |
| 4. Rules catch wrong extractions | inconclusive | recall 39% at precision 97% (mean of 3 seeds; bar 50% at 70%) |

Also: constrained minus free decoding at R4 +1.8 [-0.2, +5.6]; SROIE, F-SROIE minus zero-shot +8.4 [+7.0, +9.9] (0.898 against 0.814).
