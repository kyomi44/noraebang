# Phase 6.0 (`6.0A` Nano Candidate Exposure + `6.0B` 7-Fold LOAO Retraining Ledger)

- **Frozen Phase 6.0 Selector Bundle:** `evals/models/phase60_two_stage_selector_frozen.json` (`bundle_sha256=667a4ef10c93dd3c...`, `code_sha256=c76e0cd8b1e51685...`, `parent_commit=dbac992`)
- **Strict Training Isolation:** `11` internal ear-verified songs grouped into `7` artist folds (`1,757` strict token-parity words across `305` lines); `JamendoLyrics` (`20` songs, `5,693` words) strictly excluded (`jamendolyrics_training_excluded = true`, `gpu_calls = 0`).
- ***Radiation* Candidate Ceiling (`154` Words, `27` Lines, Before Downstream Repairs):** Existing `5.4` pool (`117` proposals) reaches `141/154` starts (`135/154` both) -> **`6.0A` Nano-Expanded Pool (`121` proposals) reaches `144/154` (`93.51%`) starts and `136/154` (`88.31%`) both-boundaries!**

## 1. Phase 6.0A Candidate Ceilings (Hindsight Non-Overlap DP, Before Downstream Repairs)

| Cohort & Pool | Active Proposals | Max Onsets `@100ms` | Max Both `@100ms` | Complete Lines (Both) | Min `>1s` Onsets |
| :--- | ---: | ---: | ---: | ---: | ---: |
| *Radiation* (`5.4` Pool) | 117 | 91.56% (141/154) | 87.66% (135/154) | 18/27 | 1 |
| *Radiation* (**`6.0A` Nano Pool**) | 121 | **93.51% (144/154)** | **88.31% (136/154)** | **19/27** | **0** |
| Internal 11 (`5.4` Pool) | 1293 | 87.93% (1545/1757) | 78.60% (1381/1757) | 158/305 | 15 |
| Internal 11 (**`6.0A` Nano Pool**) | 1372 | **88.84% (1561/1757)** | **79.85% (1403/1757)** | **161/305** | **11** |
| Jamendo 20 (`5.4` Pool) | 2340 | 70.79% (4030/5693) | 57.88% (3295/5693) | 148/868 | 658 |
| Jamendo 20 (**`6.0A` Nano Pool**) | 2646 | **78.43% (4465/5693)** | **63.78% (3631/5693)** | **163/868** | **312** |

## 2. Phase 6.0A/B 4-Stage Candidate Survival Funnel (`LOAO-7`, `11` Internal Songs)

| Funnel Stage | Total Surviving | Generated Alts | `cohere_nano_phrase` | `cohere_nano_sustain` | Recoverable `@100ms` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0. Base (`COLD + ANCHORED`) | 530 | 0 | 0 | 0 | 82.72% |
| 1. All Generated Candidates | 1372 | 842 | 46 | 33 | 88.18% |
| 2. After Out-of-Fold Parent Restriction | 1133 | 603 | 46 | 33 | 88.13% |
| 3. After Dual-Head Risk Gate (`Macro + 100ms`) | 845 | 315 | 33 | 30 | 87.11% |
| 4. Actual Global Viterbi Selection | 308 | 12 | 1 | 2 | 82.39% |

## 3. Internal 11 Songs (`LOAO-7` Artist-Held-Out, `1,757` Strict Words)

### 3A. Standalone Selector Output (Before Downstream Phase 5.9.1 Recipe)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` Selector Control (`5.4` Pool) | 84.18% (1479, +0/-0) | 81.10% (1425, +0/-0) | 73.71% (1295) | 142/305 | 89.2 ms | 33 (-0/+0) | 40 (-0/+0) |
| `LOAO-7` Retrained (`5.4` Pool, No Nano) | 83.78% (1472, +0/-7) | 80.93% (1422, +1/-4) | 73.42% (1290) | 141/305 | 91.8 ms | 34 (-0/+1) | 38 (-2/+0) |
| **`Phase 6.0B` `LOAO-7` Retrained (`6.0A` Nano Pool)** | 82.98% (1458, +5/-26) | 80.14% (1408, +8/-25) | 72.62% (1276) | 141/305 | 104.9 ms | 46 (-0/+13) | 49 (-3/+12) |

### 3B. End-to-End (`Selector + Canonical Phase 5.9.1 Post-Selector Recipe`)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` + `Phase 5.9.1` Control | 84.63% (1487, +0/-0) | 81.67% (1435, +0/-0) | 74.33% (1306) | 148/305 | 81.8 ms | 25 (-0/+0) | 30 (-0/+0) |
| `LOAO-7` (`5.4` Pool) + `Phase 5.9.1` | 84.29% (1481, +0/-6) | 81.45% (1431, +1/-5) | 73.99% (1300) | 146/305 | 83.4 ms | 26 (-0/+1) | 28 (-2/+0) |
| **`Phase 6.0B` (`6.0A` Pool) + `Phase 5.9.1`** | 83.78% (1472, +7/-22) | 80.59% (1416, +10/-29) | 73.25% (1287) | 146/305 | 94.6 ms | 36 (-0/+11) | 38 (-3/+11) |

## 4. External-Dev 20 `JamendoLyrics` Songs (`5,693` Words, Read-Only `0` Training Leakage)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` Selector Only (`5.4` Pool) | 66.78% (3802, +0/-0) | 62.34% (3549, +0/-0) | 52.24% (2974) | 100/868 | 672.8 ms | 696 (-0/+0) | 685 (-0/+0) |
| `Phase 6.0B` Selector Only (`6.0A` Nano Pool) | 66.94% (3811, +12/-3) | 62.53% (3560, +13/-2) | 52.24% (2974) | 100/868 | 645.1 ms | 683 (-17/+4) | 671 (-20/+6) |
| `Phase 5.4` + `Phase 5.9.1` Control | 73.55% (4187, +0/-0) | 68.05% (3874, +0/-0) | 57.18% (3255) | 109/868 | 345.5 ms | 301 (-0/+0) | 310 (-0/+0) |
| **`Phase 6.0B` + `Phase 5.9.1`** | 73.51% (4185, +5/-7) | 68.05% (3874, +7/-7) | 57.11% (3251) | 109/868 | 343.9 ms | 301 (-4/+4) | 310 (-4/+4) |

## 5. All 31 Songs Combined End-to-End (`7,450` Strict Words, `1,173` Lines)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` + `Phase 5.9.1` Control | 76.16% (5674, +0/-0) | 71.26% (5309, +0/-0) | 61.22% (4561) | 257/1173 | 283.3 ms | 326 (-0/+0) | 340 (-0/+0) |
| **`Phase 6.0B` + `Phase 5.9.1`** | 75.93% (5657, +12/-29) | 71.01% (5290, +17/-36) | 60.91% (4538) | 255/1173 | 285.1 ms | 337 (-4/+15) | 348 (-7/+15) |

