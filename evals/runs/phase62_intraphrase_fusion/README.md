# Phase 6.2 — Cross-Encoder Intra-Phrase Boundary Fusion & Generalized Sustained-Vowel Releases

- **Promotion State:** `hold_pending_independent_audit_phase591_retained_in_production` (`active_promoted_bundle = evals/models/phase591_two_stage_selector_frozen.json`; Phase 6.2 remains opt-in in `src/deepcuts/intra_phrase_fusion.py` pending independent audit).
- **Read-Only & Zero-GPU Verification:** `read_only_benchmark = True`, `gpu_calls = 0`, `jamendolyrics_training_excluded = True`.
- **Acoustic Cache & Wall Clock:** `wall_clock = 632.11s` (`profile_hits=137`, `profile_misses=0`, `feature_hits=158`, `feature_misses=0`).

## 1. Cohort A — `Internal-11` Matched `LOAO-7` (`1,757` Words, `305` Lines)

| Arm (`LOAO-7` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5.9.1` Control (`5.4` Pool) | 84.29% (1481, +0/-0) | 81.45% (1431, +0/-0) | 73.99% (1300) | 146/305 | 83.4 ms | 26 (-0/+0) | 28 (-0/+0) |
| `+ Phase 6.2A` (Cross-Encoder Onsets) | 84.75% (1489, +8/-0) | 81.62% (1434, +3/-0) | 74.33% (1306) | 146/305 | 80.0 ms | 24 (-2/+0) | 27 (-1/+0) |
| `+ Phase 6.2B` (Unbroken Releases) | 84.29% (1481, +0/-0) | 81.45% (1431, +2/-2) | 73.99% (1300) | 145/305 | 83.4 ms | 26 (-0/+0) | 27 (-1/+0) |
| **`+ Phase 6.2A + 6.2B` Combined** | 84.75% (1489, +8/-0) | 81.62% (1434, +5/-2) | 74.33% (1306) | 145/305 | 80.0 ms | 24 (-2/+0) | 25 (-3/+0) |

## 2. Cohort B — `Phase 6.1 Unsealed-3` (`703` Words, `126` Lines — *Retrospective Post-Unseal*)

| Arm (Sealed `5.9.1` Base) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sealed `5.9.1` Production Baseline | 92.32% (649, +0/-0) | 90.61% (637, +0/-0) | 87.20% (613) | 99/126 | 37.2 ms | 6 (-0/+0) | 9 (-0/+0) |
| `+ Phase 6.2A` (Cross-Encoder Onsets) | 92.60% (651, +2/-0) | 90.61% (637, +0/-0) | 87.48% (615) | 99/126 | 36.2 ms | 6 (-0/+0) | 9 (-0/+0) |
| `+ Phase 6.2B` (Unbroken Releases) | 92.32% (649, +0/-0) | 90.61% (637, +0/-0) | 87.20% (613) | 99/126 | 37.2 ms | 6 (-0/+0) | 8 (-1/+0) |
| **`+ Phase 6.2A + 6.2B` Combined** | 92.60% (651, +2/-0) | 90.75% (638, +1/-0) | 87.62% (616) | 99/126 | 36.2 ms | 6 (-0/+0) | 8 (-1/+0) |
| `+ Phase 6.2A+B+C` (1-Click Studio `ALT` Ceiling) | 95.02% (668, +19/-0) | 93.31% (656, +20/-1) | 90.90% (639) | 101/126 | 25.5 ms | 4 (-2/+0) | 7 (-2/+0) |

## 3. Cohort C — `Internal-14` Matched `LOAO-10` (`2,460` Words, `431` Lines Across `10` Artist Folds)

| Arm (`LOAO-10` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LOAO-10` (`5.4` Pool) + `5.9.1` Control | 85.69% (2108, +0/-0) | 82.64% (2033, +0/-0) | 76.59% (1884) | 241/431 | 77.9 ms | 37 (-0/+0) | 43 (-0/+0) |
| `LOAO-10` (`5.4` Pool) + `5.9.1` + `6.2A` | 86.22% (2121, +13/-0) | 82.85% (2038, +5/-0) | 76.99% (1894) | 241/431 | 74.2 ms | 35 (-2/+0) | 42 (-1/+0) |
| `LOAO-10` (`5.4` Pool) + `5.9.1` + `6.2B` | 85.69% (2108, +0/-0) | 82.72% (2035, +4/-2) | 76.63% (1885) | 241/431 | 77.9 ms | 37 (-0/+0) | 39 (-4/+0) |
| **`LOAO-10` (`5.4` Pool) + `5.9.1` + `6.2A + 6.2B`** | 86.22% (2121, +13/-0) | 82.97% (2041, +10/-2) | 77.07% (1896) | 241/431 | 74.2 ms | 35 (-2/+0) | 37 (-6/+0) |

## 4. Cohort D — `External-Dev JamendoLyrics-20` (`5,693` Words, `868` Lines, `0` Training Leakage)

| Arm (Frozen `5.4` Bundle) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5.9.1` Control | 73.55% (4187, +0/-0) | 68.05% (3874, +0/-0) | 57.18% (3255) | 109/868 | 345.5 ms | 301 (-0/+0) | 310 (-0/+0) |
| `+ Phase 6.2A` (Cross-Encoder Onsets) | 74.14% (4221, +34/-0) | 68.42% (3895, +23/-2) | 57.65% (3282) | 109/868 | 342.5 ms | 300 (-1/+0) | 309 (-1/+0) |
| `+ Phase 6.2B` (Unbroken Releases) | 73.55% (4187, +0/-0) | 68.15% (3880, +8/-2) | 57.26% (3260) | 110/868 | 345.5 ms | 301 (-0/+0) | 308 (-2/+0) |
| **`+ Phase 6.2A + 6.2B` Combined** | 74.14% (4221, +34/-0) | 68.56% (3903, +33/-4) | 57.76% (3288) | 111/868 | 342.5 ms | 300 (-1/+0) | 307 (-3/+0) |

## 5. Cohort E — All `34` Songs Matched End-to-End (`LOAO-10` Internal-14 + Frozen External-20 = `8,153` Words, `1,299` Lines)

| Arm (`All-34` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5.9.1` Control | 77.21% (6295, +0/-0) | 72.45% (5907, +0/-0) | 63.03% (5139) | 350/1299 | 264.7 ms | 338 (-0/+0) | 353 (-0/+0) |
| `+ Phase 6.2A` (Cross-Encoder Onsets) | 77.79% (6342, +47/-0) | 72.77% (5933, +28/-2) | 63.49% (5176) | 350/1299 | 261.6 ms | 335 (-3/+0) | 351 (-2/+0) |
| `+ Phase 6.2B` (Unbroken Releases) | 77.21% (6295, +0/-0) | 72.55% (5915, +12/-4) | 63.11% (5145) | 351/1299 | 264.7 ms | 338 (-0/+0) | 347 (-6/+0) |
| **`+ Phase 6.2A + 6.2B` Combined** | 77.79% (6342, +47/-0) | 72.91% (5944, +43/-6) | 63.58% (5184) | 352/1299 | 261.6 ms | 335 (-3/+0) | 344 (-9/+0) |
| `+ Phase 6.2A+B+C` (1-Click Studio `ALT` Ceiling) | 79.61% (6491, +201/-5) | 74.56% (6079, +186/-14) | 65.39% (5331) | 363/1299 | 239.0 ms | 278 (-61/+1) | 295 (-59/+1) |

## 6. Studio `6.2C` (`INTRA-PHRASE ALT`) Review Queue Burden & One-Click Utility

- **`Phase 6.1 Unsealed-3` (`126` lines):** `8` new `INTRA-PHRASE ALT` lines surfaced (`6/8` improve accuracy in 1 click).
- **All `34` Songs (`1,299` lines):** `49` new `INTRA-PHRASE ALT` lines surfaced alongside existing `5.9.1` queue (`80` total `ALT` lines; `35/49` helpful in 1 click).

