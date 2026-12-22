# Phase 9.3 — Globally Consistent Per-Lane Viterbi Sequence Selector & Phase 9.2.1 Benchmark

- **Git Commit:** `92ab1d2`
- **Promoted Challenger Bundle (`9.3A-nano`):** `evals/models/phase93_sequence_selector_frozen.json` (`sha256=d5c9182ffdd3fe17...`)
- **Sequence Selector Code SHA-256:** `23d43f6e9cbce87e...`
- **External JamendoLyrics Used in Training:** `False`

## Controlled 37-Song Ablation Ladder (`All-37 Pooled`, `8,873` Matched Words)

| Arm | `@100ms` Starts | `@100ms` Ends | `@100ms` Both | Words Req. Corr. | Interventions | Severe Words (`>1s`) | `0`-Corr Songs | `<=5`-Word Songs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phase 6.2.1A` (Production Control) | `6936` (`78.17%`) | `6529` (`73.58%`) | `5722` (`64.49%`) | `1977` | `908` | `421` | `0` | `0` |
| `Phase 7.2A+B` | `6975` (`78.61%`) | `6561` (`73.94%`) | `5752` (`64.83%`) | `1934` | `904` | `394` | `0` | `0` |
| `Phase 8.2A+B` (Hand-Crafted Rules) | `6994` (`78.82%`) | `6582` (`74.18%`) | `5775` (`65.09%`) | `1903` | `889` | `385` | `0` | `0` |
| `Phase 9.2.1` (Post-Audit Local Refiner) | `7027` (`79.20%`) | `6612` (`74.52%`) | `5808` (`65.46%`) | `1866` | `885` | `385` | `0` | `0` |
| `Phase 9.3A-nano` (`9.2.1` + `Cohere Nano` Viterbi) | `7049` (`79.44%`) | `6628` (`74.70%`) | `5833` (`65.74%`) | `1837` | `870` | `383` | `0` | `0` |
| `Phase 9.3A` (All Intact + `9.3C` Trellis Viterbi) | `7043` (`79.38%`) | `6620` (`74.61%`) | `5823` (`65.63%`) | `1847` | `877` | `383` | `0` | `0` |
| `Phase 9.3A+B` (Recombined Starts & Releases Viterbi) | `7046` (`79.41%`) | `6614` (`74.54%`) | `5827` (`65.67%`) | `1847` | `876` | `385` | `0` | `0` |
| `Phase 9.3-direct` (`7.2A+B+8.2B` -> `9.3A+B` Single-Stage) | `6974` (`78.60%`) | `6570` (`74.04%`) | `5755` (`64.86%`) | `1921` | `893` | `385` | `0` | `0` |

## Cohort Breakdown: `Internal-17 LOAO-13` vs `External Jamendo-20 Zero-Shot`

| Cohort | Arm | `@100ms` Starts | `@100ms` Ends | Words Req. Corr. | Corr. Removed / Created vs `9.2.1` | New Severe Starts / Ends vs `8.2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Internal-17 (LOAO-13 OOF) | `9.2.1` | `2757` (`86.70%`) | `2671` (`83.99%`) | `644` | `-0 / +0` | `+0 / +0` |
| Internal-17 (LOAO-13 OOF) | `9.3A-nano` | `2762` (`86.86%`) | `2678` (`84.21%`) | `638` | `-6 / +0` | `+0 / +0` |
| Internal-17 (LOAO-13 OOF) | `9.3A` (Intact) | `2758` (`86.73%`) | `2673` (`84.06%`) | `643` | `-1 / +0` | `+0 / +0` |
| Internal-17 (LOAO-13 OOF) | `9.3A+B` (Recombined) | `2756` (`86.67%`) | `2670` (`83.96%`) | `645` | `-1 / +2` | `+0 / +0` |
| Internal-17 (LOAO-13 OOF) | `9.3-direct` | `2743` (`86.26%`) | `2665` (`83.81%`) | `658` | `-5 / +19` | `+0 / +0` |
| Jamendo-20 (Zero-Shot) | `9.2.1` | `4270` (`75.00%`) | `3941` (`69.23%`) | `1222` | `-0 / +0` | `+0 / +0` |
| Jamendo-20 (Zero-Shot) | `9.3A-nano` | `4287` (`75.30%`) | `3950` (`69.38%`) | `1199` | `-24 / +1` | `+0 / +0` |
| Jamendo-20 (Zero-Shot) | `9.3A` (Intact) | `4285` (`75.27%`) | `3947` (`69.33%`) | `1204` | `-19 / +1` | `+0 / +0` |
| Jamendo-20 (Zero-Shot) | `9.3A+B` (Recombined) | `4290` (`75.36%`) | `3944` (`69.28%`) | `1202` | `-20 / +0` | `+0 / +0` |
| Jamendo-20 (Zero-Shot) | `9.3-direct` | `4231` (`74.32%`) | `3905` (`68.59%`) | `1263` | `-1 / +42` | `+0 / +0` |
| All-37 Pooled | `9.2.1` | `7027` (`79.20%`) | `6612` (`74.52%`) | `1866` | `-0 / +0` | `+0 / +0` |
| All-37 Pooled | `9.3A-nano` | `7049` (`79.44%`) | `6628` (`74.70%`) | `1837` | `-30 / +1` | `+0 / +0` |
| All-37 Pooled | `9.3A` (Intact) | `7043` (`79.38%`) | `6620` (`74.61%`) | `1847` | `-20 / +1` | `+0 / +0` |
| All-37 Pooled | `9.3A+B` (Recombined) | `7046` (`79.41%`) | `6614` (`74.54%`) | `1847` | `-21 / +2` | `+0 / +0` |
| All-37 Pooled | `9.3-direct` | `6974` (`78.60%`) | `6570` (`74.04%`) | `1921` | `-6 / +61` | `+0 / +0` |

