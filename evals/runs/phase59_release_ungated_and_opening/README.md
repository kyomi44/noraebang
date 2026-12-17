# Phase 5.9 — Uniform 31-Song Ablation Ledger (`5.9A` Releases · `5.9B` Opening · `5.9C` `ALT` Queue · `5.9D` Ungated Solo · `5.9E` Split WER)

- **Git Commit (Parent):** `dbac992` (`gpu_calls = 0`, `selector_weights_retrained = false`, `jamendolyrics_training_excluded = true`)
- **Phase 5.9C Studio `NANO PHRASE ALT` Queue (`31` Songs):** Queues `11` release-preserved whole-phrase Nano proposals across `9/31` songs (`+32/-1` onsets and `-14/+0` `>1s` onsets if accepted, `0` new severe releases).
- **Phase 5.9E Free-ASR WER vs Supplied-Lyric Timing:** Internal 11-song audio-only Cohere Nano free-ASR `cleaned WER = 24.65%` (`raw WER = 24.37%`; *Radiation* `WER = 24.03%` due to omitted `P10` refrain & lyric substitutions), External 20-song `JamendoLyrics` free-ASR `cleaned WER = 22.27%` (`raw WER = 26.52%`).

## 1. All 31 Songs Combined Uniform Ladder (`7450` Words, `1173` Lines)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform `Phase 5.8` Control | 75.96% (5659, +0/-0) | 71.21% (5305, +0/-0) | 61.03% (4547) | 252/1173 | 284.9 ms | 332 (-0/+0) | 343 (-0/+0) |
| `5.9A` Only (All-Line Sustained Releases) | 75.96% (5659, +0/-0) | 71.25% (5308, +3/-0) | 61.06% (4549) | 253/1173 | 284.9 ms | 332 (-0/+0) | 340 (-3/+0) |
| `5.9D` Only (Ungated Solo-Vocal Rescue) | 75.97% (5660, +1/-0) | 71.22% (5306, +1/-0) | 61.05% (4548) | 253/1173 | 284.8 ms | 332 (-0/+0) | 343 (-0/+0) |
| `5.9B` Only (CTC-Guarded Opening Repair) | 76.21% (5678, +21/-2) | 71.21% (5305, +0/-0) | 61.21% (4560) | 255/1173 | 282.8 ms | 324 (-8/+0) | 343 (-0/+0) |
| **`5.9A+D+B+C` Production (`ALT` Queue)** | 76.16% (5674, +16/-1) | 71.26% (5309, +4/-0) | 61.22% (4561) | 257/1173 | 283.3 ms | 326 (-6/+0) | 340 (-3/+0) |
| `5.9A+D+B` Experimental Auto-Phrase | 76.58% (5705, +48/-2) | 71.58% (5333, +29/-1) | 61.53% (4584) | 258/1173 | 273.7 ms | 312 (-20/+0) | 329 (-14/+0) |

## 2. Internal 11 Ear-Verified Songs (`1757` Words, `305` Lines)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform `Phase 5.8` Control | 84.35% (1482, +0/-0) | 81.56% (1433, +0/-0) | 73.99% (1300) | 143/305 | 85.4 ms | 30 (-0/+0) | 31 (-0/+0) |
| `5.9A` Only (All-Line Sustained Releases) | 84.35% (1482, +0/-0) | 81.62% (1434, +1/-0) | 74.05% (1301) | 144/305 | 85.4 ms | 30 (-0/+0) | 30 (-1/+0) |
| `5.9D` Only (Ungated Solo-Vocal Rescue) | 84.41% (1483, +1/-0) | 81.62% (1434, +1/-0) | 74.05% (1301) | 144/305 | 85.2 ms | 30 (-0/+0) | 31 (-0/+0) |
| `5.9B` Only (CTC-Guarded Opening Repair) | 84.58% (1486, +6/-2) | 81.56% (1433, +0/-0) | 74.16% (1303) | 146/305 | 81.7 ms | 24 (-6/+0) | 31 (-0/+0) |
| **`5.9A+D+B+C` Production (`ALT` Queue)** | 84.63% (1487, +6/-1) | 81.67% (1435, +2/-0) | 74.33% (1306) | 148/305 | 81.8 ms | 25 (-5/+0) | 30 (-1/+0) |
| `5.9A+D+B` Experimental Auto-Phrase | 85.32% (1499, +19/-2) | 82.30% (1446, +14/-1) | 75.01% (1318) | 149/305 | 70.8 ms | 15 (-15/+0) | 21 (-10/+0) |

## 3. External-Dev 20 `JamendoLyrics` Songs (`5693` Words, `868` Lines)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform `Phase 5.8` Control | 73.37% (4177, +0/-0) | 68.01% (3872, +0/-0) | 57.03% (3247) | 109/868 | 346.4 ms | 302 (-0/+0) | 312 (-0/+0) |
| `5.9A` Only (All-Line Sustained Releases) | 73.37% (4177, +0/-0) | 68.05% (3874, +2/-0) | 57.05% (3248) | 109/868 | 346.4 ms | 302 (-0/+0) | 310 (-2/+0) |
| `5.9D` Only (Ungated Solo-Vocal Rescue) | 73.37% (4177, +0/-0) | 68.01% (3872, +0/-0) | 57.03% (3247) | 109/868 | 346.4 ms | 302 (-0/+0) | 312 (-0/+0) |
| `5.9B` Only (CTC-Guarded Opening Repair) | 73.63% (4192, +15/-0) | 68.01% (3872, +0/-0) | 57.21% (3257) | 109/868 | 344.8 ms | 300 (-2/+0) | 312 (-0/+0) |
| **`5.9A+D+B+C` Production (`ALT` Queue)** | 73.55% (4187, +10/-0) | 68.05% (3874, +2/-0) | 57.18% (3255) | 109/868 | 345.5 ms | 301 (-1/+0) | 310 (-2/+0) |
| `5.9A+D+B` Experimental Auto-Phrase | 73.88% (4206, +29/-0) | 68.28% (3887, +15/-0) | 57.37% (3266) | 109/868 | 336.3 ms | 297 (-5/+0) | 308 (-4/+0) |

## 4. *LUCY (Cooper B. Handy) — Radiation* (`154` Words, `27` Lines)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform `Phase 5.8` Control | 87.66% (135, +0/-0) | 86.36% (133, +0/-0) | 83.12% (128) | 17/27 | 101.0 ms | 6 (-0/+0) | 5 (-0/+0) |
| `5.9A` Only (All-Line Sustained Releases) | 87.66% (135, +0/-0) | 87.01% (134, +1/-0) | 83.77% (129) | 18/27 | 101.0 ms | 6 (-0/+0) | 5 (-0/+0) |
| `5.9D` Only (Ungated Solo-Vocal Rescue) | 88.31% (136, +1/-0) | 87.01% (134, +1/-0) | 83.77% (129) | 18/27 | 98.9 ms | 6 (-0/+0) | 5 (-0/+0) |
| `5.9B` Only (CTC-Guarded Opening Repair) | 88.96% (137, +2/-0) | 86.36% (133, +0/-0) | 83.77% (129) | 18/27 | 85.5 ms | 4 (-2/+0) | 5 (-0/+0) |
| **`5.9A+D+B+C` Production (`ALT` Queue)** | 89.61% (138, +3/-0) | 87.66% (135, +2/-0) | 85.06% (131) | 20/27 | 83.4 ms | 4 (-2/+0) | 5 (-0/+0) |
| `5.9A+D+B` Experimental Auto-Phrase | 92.86% (143, +8/-0) | 90.91% (140, +7/-0) | 87.66% (135) | 20/27 | 33.8 ms | 0 (-6/+0) | 0 (-5/+0) |

## 5. Anchor-Free Regime (*Salem Sisters* + *Radiation*, `327` Strict Words)

| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Anchor-Free `Phase 5.8` Control | 67.58% (221, +0/-0) | 66.36% (217, +0/-0) | 56.88% (186) | 21/55 | 223.8 ms | 19 (-0/+0) | 19 (-0/+0) |
| Anchor-Free **`5.9A+D+B+C` Production** | 69.11% (226, +5/-0) | 66.97% (219, +2/-0) | 58.41% (191) | 23/55 | 208.0 ms | 16 (-3/+0) | 18 (-1/+0) |
| Anchor-Free `5.9A+D+B` Experimental Auto-Phrase | 74.31% (243, +22/-0) | 72.17% (236, +19/-0) | 63.30% (207) | 23/55 | 153.6 ms | 9 (-10/+0) | 11 (-8/+0) |

