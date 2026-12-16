# Phase 5.3 — Role-Invariant Alignment, Multi-Occurrence Repetition Consensus & External Validation Ledger

- **Committed Ledger JSON:** `evals/runs/phase53_p4_selector/phase53_ledger.json`
- **Frozen Phase 5.3 Bundle (`14`-feature Stage 2):** `evals/models/phase53_two_stage_selector_frozen.json` (`bundle_sha256=c64b958434d39c6d...`, `code_sha256=34989f7d297d1f1d...`, `commit=46203ef`)
- **Historical Phase 4.25/4.3 Bundle (Untouched):** `evals/models/phase425_two_stage_selector_frozen.json` (`bundle_sha256=cfec0cfded064979...`)
- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only (`jamendolyrics_training_excluded=True`).

## 1. 9-Song 5-Fold Leave-One-Artist-Out (`LOAO-5`) Scoreboard (`1,430` Token-Matched Words)

| Method (`5` Artist Folds: `Cameron Winter` [3], `Sweet Trip` [2], `ear` [2], `Faye Wong` [1], `Dean Blunt` [1]) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Macro Onset MAE | Errors `>1s` | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `4.1A-D` Baseline Selector (`LOAO-5`) | `82.52%` (`1180/1430`) | `80.16%` | `121.4 ms` | `130.2 ms` | `45` | `0` |
| `Phase 5.2` Role-Invariant Baseline (`LOAO-5`) | `83.99%` (`1201/1430`) | `81.41%` | `100.9 ms` | `113.5 ms` | `32` | `0` |
| **`Phase 5.3 (P1 + P2 + P3)` Role-Invariant Selector (`LOAO-5`)** | **`84.48%`** (`1208/1430`) | **`81.80%`** | **`97.7 ms`** | **`110.9 ms`** | **`30`** | **`0`** |
| *`Phase 5.3 PCO-First DP Ceiling` (hindsight)* | `88.46%` (`1265/1430`) | `86.22%` | `57.9 ms` | `66.3 ms` | `11` | `0` |

- **8-Song Subset Excluding *Dsco* (`1,242` Matched Words):** `Phase 5.2` `85.35%` (`1060/1242`, MAE `101.1 ms`) -> **`Phase 5.3` `85.43%` (`1061/1242`, MAE `100.7 ms`, `>1s` `29`)**.

## 2. Per-Song Out-of-Artist (`LOAO-5`) Comparison (`1,430` Matched Words)

| Song | Matched Words | `4.1A-D` `@100ms` / MAE / `>1s` | **`Phase 5.3` `@100ms` / MAE / `>1s`** | `Phase 5.3` Chosen Sources |
| :--- | ---: | :---: | :---: | :--- |
| Cameron Winter - Drinking Age | 78 | `76.92%` / `197.9 ms` / `4` | **`76.92%` / `197.9 ms` / `4`** | `anchored:15`, `cold:4` |
| Faye Wong - Eyes On Me | 281 | `89.32%` / `43.5 ms` / `2` | **`89.32%` / `31.4 ms` / `0`** | `anchored:37`, `coarse_phrase:1`, `cold:9`, `repetition_consensus:1` |
| ear - Real Life | 62 | `75.81%` / `63.7 ms` / `0` | **`75.81%` / `63.7 ms` / `0`** | `anchored:16`, `cold:1` |
| ear - The Most Dear and The Future | 61 | `78.69%` / `64.8 ms` / `0` | **`78.69%` / `64.8 ms` / `0`** | `anchored:9`, `cold:5`, `joint_boundary:2` |
| Cameron Winter - The Rolling Stones | 199 | `91.46%` / `40.3 ms` / `1` | **`92.46%` / `37.7 ms` / `1`** | `anchored:25`, `cold:6`, `repetition_dtw:1` |
| Cameron Winter - If You Turn Back Now (Live at Carnegie Hall) | 274 | `89.78%` / `106.1 ms` / `6` | **`89.78%` / `106.1 ms` / `6`** | `anchored:28`, `cold:5`, `voicing_changepoint:1` |
| Dean Blunt & Elias Rønnenfelt - 1 | 129 | `68.99%` / `335.5 ms` / `14` | **`68.99%` / `335.5 ms` / `14`** | `cold:21` |
| Sweet Trip - Milk (2021 Remaster) | 158 | `86.08%` / `82.8 ms` / `4` | **`86.08%` / `82.8 ms` / `4`** | `cold:36`, `repetition_consensus:1` |
| Sweet Trip - Dsco | 188 | `64.36%` / `237.3 ms` / `14` | **`78.19%` / `78.1 ms` / `1`** | `cold:17`, `periodic_structure:8`, `repetition_consensus:3` |

## 3. Strict Editorial Role & Parenthesis Timing Invariance Proof (`P1`)

- **Tested Song:** `Sweet Trip - Dsco` (`188` words, out-of-artist `Sweet Trip`-held-out selector).
- **Variants Verified (`byte_identical_all_variants=True`):** `orig, strip_parens, p22_lead, post_cand_p22_lead, random_roles`
- **Max Start/End Timestamp Difference Across All Variants:** `0.0000 ms` (`147/188` `@100ms`, `17/24` ordinary outro words, `1` `>1s` error).

## 4. Audit Trap & Invariant Verifications (`P0.2` + `P1B.2` + `P3`)

- **Training-vs-Inference Disagreement Mismatches:** `0` (`0` across all 9 songs).
- **`Real Life L13` (`"one two three"` instrumental effect trap):** Verified `97.92s` -> `LOAO-5` Selected **`97.92s`** (`error=0.0 ms`).
- **`The Most Dear L1` (`0.78s` ambient intro trap):** Verified `24.72s` -> `LOAO-5` Selected **`24.84s`** (`error=120.0 ms`).
- **Studio Periodic Propagation (`Dsco P21..P28` All 8 Seeds):** `{'P21': '35/35', 'P22': '35/35', 'P23': '35/35', 'P24': '35/35', 'P25': '35/35', 'P26': '35/35', 'P27': '35/35', 'P28': '35/35'}` (`0` overlaps on every seed).

## 5. External Read-Only Generalization: 20-Song `JamendoLyrics` (`5,693` Words, `has_machine_anchors=False`)

| Method (`20` Songs, `868` Lines, `5,693` Words) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Errors `>1s` | Overlaps | Chosen Sources |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain `COLD` One-Shot | `66.61%` (`3792/5693`) | `64.71%` | `671.8 ms` | `703` | `0` | `cold:868` |
| Historical `Phase 4.25` Frozen Selector | `66.66%` (`3795/5693`) | `64.79%` | `668.7 ms` | `699` | `0` | `cold:861`, `detached_island:2`, `joint_boundary:1`, `repetition_dtw:4` |
| `Phase 5.2` Frozen Selector | `66.64%` (`3794/5693`) | `64.76%` | `668.9 ms` | `699` | `0` | `cold:863`, `repetition_dtw:5` |
| **`Phase 5.3` Frozen Selector (`9`-Song Trained)** | **`66.75%`** (`3800/5693`) | **`64.88%`** | **`664.7 ms`** | **`703`** | **`0`** | `cold:839`, `repetition_consensus:22`, `repetition_dtw:7` |
