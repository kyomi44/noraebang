# Phase 6.2.1 — Hardened Cross-Encoder Intra-Phrase Fusion (`6.2.1A`), Phonetic-Continuity Releases (`6.2.1B`), and Surgical Sub-Span Studio `ALT` (`6.2.1C`)

- **Active Production Reference:** `phase591_review_only` (`evals/models/phase591_two_stage_selector_frozen.json`); **Pre-Registered Primary Challenger for Songs `#15-#17`:** `phase621a_hardened_onsets` (`outcome = pre_register_621a_for_songs_15_17_keep_591_production_default`).
- **Window-Budget Parity:** `p59_only_windows = 113`, `p621_selective_union_windows = 126` (`+13` extra windows across 34 songs, `0.0s` audio) vs `all_cached_windows = 178` -> **`0` timestamp differences**.
- **Read-Only & Cache Telemetry:** `read_only_benchmark = True`, `gpu_calls = 0`, `wall_clock = 603.93s` (`profile_hits=137`, `profile_misses=0`).

## 1. Cohort E — All `34` Songs Matched (`LOAO-10` Internal-14 + Frozen External-20 = `8,153` Words, `1,299` Lines)

| Arm (`All-34` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5.9.1` Production Control | 77.20% (6294, +0/-0) | 72.44% (5906, +0/-0) | 63.01% (5137) | 349/1299 | 264.8 ms | 338 (-0/+0) | 353 (-0/+0) |
| `+ 6.2.1A` (`5.9` Window Budget Only — `0` Extra Windows) | 77.75% (6339, +45/-0) | 72.76% (5932, +27/-1) | 63.45% (5173) | 349/1299 | 261.7 ms | 335 (-3/+0) | 351 (-2/+0) |
| **`+ 6.2.1A` (Primary Challenger — Selective Window Budget)** | 77.78% (6341, +47/-0) | 72.76% (5932, +28/-2) | 63.46% (5174) | 349/1299 | 261.6 ms | 335 (-3/+0) | 351 (-2/+0) |
| `+ 6.2.1B` Only (Experimental Phonetic-Continuity Releases) | 77.20% (6294, +0/-0) | 72.53% (5913, +8/-1) | 63.06% (5141) | 351/1299 | 264.8 ms | 338 (-0/+0) | 347 (-6/+0) |
| `+ 6.2.1A + 6.2.1B` (Experimental Release Challenger) | 77.78% (6341, +47/-0) | 72.87% (5941, +38/-3) | 63.52% (5179) | 351/1299 | 261.6 ms | 335 (-3/+0) | 344 (-9/+0) |

## 2. Incremental `6.2.1C` Surgical `INTRA-PHRASE ALT` Isolation (Strictly Over `6.2.1A`, Excluding Existing `5.9.1` Offers)

- **Offers Surfaced (`All-34`):** `26` surgical `INTRA-PHRASE ALT` lines (`21` word-safe helpful; `understated_disagreement_ms_count = 0`).

| `6.2.1C` Policy Over `6.2.1A` (`All-34`) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blind Stress Test (Accept All New `6.2.1C` Offers) | 78.09% (6367, +26/-0) | 72.94% (5947, +15/-0) | 63.73% (5196) | 349/1299 | 260.1 ms | 334 (-1/+0) | 351 (-0/+0) |
| Word-Safe Oracle (New `6.2.1C` Offers Only) | 78.09% (6367, +26/-0) | 72.93% (5946, +14/-0) | 63.73% (5196) | 349/1299 | 260.2 ms | 334 (-1/+0) | 351 (-0/+0) |

## 3. Cohort A (`Internal-11` `LOAO-7`), Cohort B (`Phase 6.1 Unsealed-3` Retrospective), Cohort C (`Internal-14` `LOAO-10`), Cohort D (`Jamendo-20`)

| Cohort / Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Internal-11 LOAO-7` · `5.9.1` Control | 84.29% (1481, +0/-0) | 81.45% (1431, +0/-0) | 73.99% (1300) | 146/305 | 83.4 ms | 26 (-0/+0) | 28 (-0/+0) |
| `Internal-11 LOAO-7` · `+ 6.2.1A` | 84.75% (1489, +8/-0) | 81.62% (1434, +3/-0) | 74.33% (1306) | 146/305 | 80.0 ms | 24 (-2/+0) | 27 (-1/+0) |
| `Internal-11 LOAO-7` · `+ 6.2.1A+B` | 84.75% (1489, +8/-0) | 81.67% (1435, +4/-0) | 74.39% (1307) | 147/305 | 80.0 ms | 24 (-2/+0) | 25 (-3/+0) |
| `Phase 6.1 Unsealed-3` (Retrospective) · Sealed `5.9.1` | 92.18% (648, +0/-0) | 90.47% (636, +0/-0) | 86.91% (611) | 98/126 | 38.0 ms | 6 (-0/+0) | 9 (-0/+0) |
| `Phase 6.1 Unsealed-3` (Retrospective) · `+ 6.2.1A` | 92.46% (650, +2/-0) | 90.47% (636, +0/-0) | 87.20% (613) | 98/126 | 37.0 ms | 6 (-0/+0) | 9 (-0/+0) |
| `Phase 6.1 Unsealed-3` (Retrospective) · `+ 6.2.1A+B` | 92.46% (650, +2/-0) | 90.61% (637, +1/-0) | 87.34% (614) | 98/126 | 37.0 ms | 6 (-0/+0) | 8 (-1/+0) |
| `Internal-14 LOAO-10` · `5.9.1` Control | 85.65% (2107, +0/-0) | 82.60% (2032, +0/-0) | 76.50% (1882) | 240/431 | 78.1 ms | 37 (-0/+0) | 43 (-0/+0) |
| `Internal-14 LOAO-10` · `+ 6.2.1A` | 86.18% (2120, +13/-0) | 82.80% (2037, +5/-0) | 76.91% (1892) | 240/431 | 74.4 ms | 35 (-2/+0) | 42 (-1/+0) |
| `Internal-14 LOAO-10` · `+ 6.2.1A+B` | 86.18% (2120, +13/-0) | 82.97% (2041, +9/-0) | 77.03% (1895) | 242/431 | 74.4 ms | 35 (-2/+0) | 37 (-6/+0) |
| `Jamendo-20 External-Dev` · `5.9.1` Control | 73.55% (4187, +0/-0) | 68.05% (3874, +0/-0) | 57.18% (3255) | 109/868 | 345.5 ms | 301 (-0/+0) | 310 (-0/+0) |
| `Jamendo-20 External-Dev` · `+ 6.2.1A` | 74.14% (4221, +34/-0) | 68.42% (3895, +23/-2) | 57.65% (3282) | 109/868 | 342.5 ms | 300 (-1/+0) | 309 (-1/+0) |
| `Jamendo-20 External-Dev` · `+ 6.2.1A+B` | 74.14% (4221, +34/-0) | 68.51% (3900, +29/-3) | 57.68% (3284) | 109/868 | 342.5 ms | 300 (-1/+0) | 307 (-3/+0) |

