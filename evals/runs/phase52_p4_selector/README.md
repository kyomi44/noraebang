# Phase 5.2 (`P0.2` + `P1B.2` + `P4`) — 9-Song Artist-Held-Out Selector & External Generalization Ledger

- **Generated deterministically from:** `evals/runs/phase52_p4_selector/phase52_ledger.json`
- **Frozen Phase 5.2 Bundle (`14`-feature Stage 2):** `evals/models/phase52_two_stage_selector_frozen.json` (`bundle_sha256=c8212972a9fa4f18...`, `code_sha256=69fcbb7f2516011b...`, `commit=d8e582f`)
- **Historical Phase 4.25/4.3 Bundle (Untouched):** `evals/models/phase425_two_stage_selector_frozen.json` (`bundle_sha256=cfec0cfded064979...`)
- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only (`jamendolyrics_training_excluded=True`).

## 1. 9-Song 5-Fold Leave-One-Artist-Out (`LOAO-5`) Scoreboard (`1,430` Token-Matched Words)

| Method (`5` Artist Folds: `Cameron Winter` [3], `Sweet Trip` [2], `ear` [2], `Faye Wong` [1], `Dean Blunt` [1]) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Macro Onset MAE | Errors `>1s` | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `4.1A-D` Baseline Selector (`LOAO-5`) | `82.52%` (`1180/1430`) | `80.16%` | `121.4 ms` | `130.2 ms` | `45` | `0` |
| **`Phase 5.2 (P0.2 + P1A + P1B.2)` Selector (`LOAO-5`)** | **`83.99%`** (`1201/1430`) | **`81.41%`** | **`100.9 ms`** | **`113.5 ms`** | **`32`** | **`0`** |
| *`Phase 5.2 PCO-First DP Ceiling` (hindsight)* | `87.97%` (`1258/1430`) | `85.79%` | `60.7 ms` | `69.0 ms` | `12` | `0` |

## 2. Per-Song Out-of-Artist (`LOAO-5`) Comparison (`1,430` Matched Words)

| Song | Matched Words | `4.1A-D` `@100ms` / MAE / `>1s` | **`Phase 5.2` `@100ms` / MAE / `>1s`** | `Phase 5.2` Chosen Sources |
| :--- | ---: | :---: | :---: | :--- |
| Cameron Winter - Drinking Age | 78 | `76.92%` / `197.9 ms` / `4` | **`76.92%` / `197.9 ms` / `4`** | `anchored:15`, `cold:4` |
| Faye Wong - Eyes On Me | 281 | `89.32%` / `43.5 ms` / `2` | **`88.97%` / `33.0 ms` / `0`** | `anchored:38`, `coarse_phrase:1`, `cold:9` |
| ear - Real Life | 62 | `75.81%` / `63.7 ms` / `0` | **`75.81%` / `63.7 ms` / `0`** | `anchored:16`, `cold:1` |
| ear - The Most Dear and The Future | 61 | `78.69%` / `64.8 ms` / `0` | **`78.69%` / `64.8 ms` / `0`** | `anchored:9`, `cold:5`, `joint_boundary:2` |
| Cameron Winter - The Rolling Stones | 199 | `91.46%` / `40.3 ms` / `1` | **`92.46%` / `37.7 ms` / `1`** | `anchored:25`, `cold:6`, `repetition_dtw:1` |
| Cameron Winter - If You Turn Back Now (Live at Carnegie Hall) | 274 | `89.78%` / `106.1 ms` / `6` | **`89.78%` / `106.1 ms` / `6`** | `anchored:28`, `cold:5`, `voicing_changepoint:1` |
| Dean Blunt & Elias Rønnenfelt - 1 | 129 | `68.99%` / `335.5 ms` / `14` | **`68.99%` / `335.5 ms` / `14`** | `cold:21` |
| Sweet Trip - Milk (2021 Remaster) | 158 | `86.08%` / `82.8 ms` / `4` | **`86.08%` / `82.8 ms` / `4`** | `cold:37` |
| Sweet Trip - Dsco | 188 | `64.36%` / `237.3 ms` / `14` | **`75.00%` / `100.0 ms` / `3`** | `cold:20`, `periodic_structure:8` |

## 3. Audit Trap & Invariant Verifications (`P0.2` + `P1B.2`)

- **Training-vs-Inference Disagreement Mismatches:** `0` (`0` across all 9 songs).
- **`Real Life L13` (`"one two three"` instrumental effect trap):** Verified `97.92s` -> `LOAO-5` Selected **`97.92s`** (`error=0.0 ms`).
- **`The Most Dear L1` (`0.78s` ambient intro trap):** Verified `24.72s` -> `LOAO-5` Selected **`24.84s`** (`error=120.0 ms`).
- **`Sweet Trip - Dsco` Out-of-Artist Periodic Canon (`P21-P28`):** Selected **`8/8`** `periodic_structure` bars when `Sweet Trip` was held out (`64.36% -> 75.00%`, `>1s` errors `14 -> 3`).
- **Studio Periodic Propagation (`Dsco P21..P28` All 8 Seeds):** `{'P21': '35/35', 'P22': '35/35', 'P23': '35/35', 'P24': '35/35', 'P25': '35/35', 'P26': '35/35', 'P27': '35/35', 'P28': '35/35'}` (`0` overlaps on every seed, including final-hold `P28`).
- **`P1B.2` Coarse-Jump Pruning (9 Verified Songs):** `56` total `coarse_phrase` proposals (down from `554` unverified proposals in `d8e582f`).

## 4. External Read-Only Generalization: 20-Song `JamendoLyrics` (`5,693` Words, `has_machine_anchors=False`)

| Method (`20` Songs, `868` Lines, `5,693` Words) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Errors `>1s` | Overlaps | Chosen Sources |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain `COLD` One-Shot | `66.61%` (`3792/5693`) | `64.71%` | `671.8 ms` | `703` | `0` | `cold:868` |
| Historical `Phase 4.25` Frozen Selector | `66.66%` (`3795/5693`) | `64.79%` | `668.7 ms` | `699` | `0` | `cold:861`, `detached_island:2`, `joint_boundary:1`, `repetition_dtw:4` |
| **`Phase 5.2` Frozen Selector (`9`-Song Trained)** | **`66.64%`** (`3794/5693`) | **`64.76%`** | **`668.9 ms`** | **`699`** | **`0`** | `cold:863`, `repetition_dtw:5` |
