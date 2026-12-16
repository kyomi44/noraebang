# Phase 5.5 — Both-Boundary Scoreboard, Boundary-Specific CTC & Cohere Transcribe 2.0 Nano 29-Song Ledger

- **Git Commit (Parent):** `496f30c`
- **Cohere Model:** `CohereLabs/cohere-transcribe-2.0-nano` (`transformers==5.27.1`, Modal L4 GPU, zero selector retraining)
- **JamendoLyrics Training Isolation:** `jamendolyrics_training_excluded = true` (`0` Jamendo songs/words in any selector weight or threshold)
- **Release-Error Attribution Fix (`corrections.py`):** `0` lines with `>250 ms` release errors classified as `presentation` (down from `17`; `11` attributed to `generation`, `6` to `selection`).

## 1. Internal 9-Song Ear-Verified Both-Boundary Scoreboard (`1,430` Matched Words, `250` Lines)

| System | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Entire Line (`Both @100ms`) | Onset MAE | Release MAE | Onset `>1s` | Unaligned |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `Qwen3` (`COLD`, unanchored) | 80.21% (1147/1430) | 77.62% | 69.30% | 40.40% (101/250) | 164.1 ms | 190.3 ms | 57 | 0 |
| `Qwen3` (`ANCHORED` where available) | 81.47% (1165/1430) | 78.95% | 71.12% | 42.00% (105/250) | 139.2 ms | 148.5 ms | 57 | 0 |
| `Phase 5.3` Selector (`LOAO-5`) | 83.36% (1192/1430) | 80.21% | 72.38% | 43.20% (108/250) | 113.8 ms | 138.9 ms | 42 | 0 |
| `Phase 5.4` Selector (`LOAO-5`, active frozen) | 85.10% (1217/1430) | 81.75% | 73.78% | 43.60% (109/250) | 79.9 ms | 102.9 ms | 20 | 0 |
| Raw `Cohere Nano` (`80ms` CTC forced align) | 70.70% (1011/1430) | 54.76% | 46.78% | 3.20% (8/250) | 3604.0 ms | 3802.5 ms | 188 | 0 |
| Raw `Cohere Nano` (`10ms` Boundary forced align) | 72.94% (1043/1430) | 61.75% | 54.48% | 5.60% (14/250) | 3597.8 ms | 3788.8 ms | 188 | 0 |
| `Cohere Nano` Verbatim ASR (`10ms`, full corpus) | 63.22% (904/1430) | 54.06% | 48.25% | 6.00% (15/250) | 1204.0 ms | 1385.2 ms | 58 | 334 |

> **Cohere Verbatim ASR Recognition on 9 Internal Songs:** `1099/1439` words recognized (`76.37%` lexical recall); on recognized words alone, Onsets `@100ms` = `82.48%`, Both `@100ms` = `62.96%`.

## 2. External Read-Only 20-Song `JamendoLyrics` Both-Boundary Scoreboard (`5,693` Words, `868` Lines)

| System | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Entire Line (`Both @100ms`) | Onset MAE | Release MAE | Onset `>1s` | Unaligned |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `Qwen3` (`COLD`, unanchored) | 66.61% (3792/5693) | 62.20% | 52.08% | 11.52% (100/868) | 671.8 ms | 681.1 ms | 703 | 0 |
| `Phase 5.4` Frozen Selector (unanchored) | 66.78% (3802/5693) | 62.34% | 52.24% | 11.52% (100/868) | 672.8 ms | 682.5 ms | 696 | 0 |
| Raw `Cohere Nano` (`80ms` CTC forced align) | 77.71% (4424/5693) | 66.64% | 57.54% | 12.44% (108/868) | 739.5 ms | 796.4 ms | 268 | 0 |
| Raw `Cohere Nano` (`10ms` Boundary forced align) | 79.20% (4509/5693) | 71.68% | 62.64% | 16.71% (145/868) | 735.7 ms | 786.4 ms | 275 | 0 |
| `Cohere Nano` Verbatim ASR (`10ms`, full corpus) | 67.63% (3850/5693) | 61.58% | 54.49% | 9.79% (85/868) | 534.1 ms | 581.5 ms | 114 | 1120 |

> **Cohere Verbatim ASR Recognition on 20 Jamendo Songs:** `4573/5693` words recognized (`80.33%` lexical recall); on recognized words alone, Onsets `@100ms` = `84.19%`, Both `@100ms` = `67.83%`.

## 3. Cohere Nano Chunk-Cut, Fallback & Boundary-Head Diagnostics (`29` Songs)

- **Total Audio Chunks Across 29 Songs:** `205` (`29/29` songs split across `>1` chunk)
- **Deferred 35s Chunk Cuts (`blank` condition failed at cut):** `12` across `8/29` songs
- **Infeasible `10ms` Boundary-DP Fallbacks to `80ms` CTC:** `0/29` songs
- **Unaligned Forced-Alignment Subwords (`10ms` / `80ms`):** `0` / `0` across `0/29` songs
- **`10ms` Boundary Head vs `80ms` CTC Movement:** moved `6612` words across 29 songs (max observed refinement shift `480.0 ms`).

## 4. Word-Level Complementarity vs `Phase 5.4` & Non-Overlapping Line-DP Ceilings

| Corpus / Alternative | `5.4` Missed Onsets Recovered (`<=100ms`) | `5.4` Missed Both Recovered (`<=100ms`) | `5.4` `>1s` Errors Rescued (`<=100ms` / `0.1-1s`) | Word-Union Onsets `@100ms` | Word-Union Both `@100ms` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **9 Internal** + `Cohere 80ms CTC` | 100/213 | 104/375 | 5 / 7 (of 20) | 92.10% | 81.05% |
| **9 Internal** + `Cohere 10ms Boundary` | 102/213 | 115/375 | 6 / 6 (of 20) | 92.24% | 81.82% |
| **20 Jamendo** + `Cohere 80ms CTC` | 1095/1891 | 1056/2719 | 366 / 183 (of 696) | 86.02% | 70.79% |
| **20 Jamendo** + `Cohere 10ms Boundary` | 1126/1891 | 1184/2719 | 362 / 180 (of 696) | 86.56% | 73.04% |

### Non-Overlapping Monotonic Line-DP Ceilings (`both_pco` Objective)

| Candidate Pool | 9-Song Onsets `@100ms` | 9-Song Both `@100ms` | 9-Song `>1s` | Jamendo Onsets `@100ms` | Jamendo Both `@100ms` | Jamendo `>1s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` Pool | 88.81% | 79.02% | 9 | 70.58% | 57.88% | 660 |
| `+ Boundary-Specific CTC` (`5.5`) | 89.02% | 79.23% | 7 | 70.75% | 58.02% | 654 |
| `+ Cohere Nano (80ms + 10ms)` | 92.31% | 83.01% | 8 | 85.37% | 72.37% | 165 |
| `+ All Combined (5.4 + Boundary-CTC + Cohere)` | 92.45% | 83.15% | 6 | 85.49% | 72.40% | 165 |
