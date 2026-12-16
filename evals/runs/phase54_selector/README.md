# Phase 5.4 — Upstream Punctuation Invariance, Exact 2M+1 CTC Verification & Shortened-Repeat Recovery Ledger

- **Committed Ledger JSON:** `evals/runs/phase54_selector/phase54_ledger.json`
- **Frozen Phase 5.4 Bundle (`14`-feature Stage 2):** `evals/models/phase54_two_stage_selector_frozen.json` (`bundle_sha256=c70216090149dafe...`, `code_sha256=f3ec155f1e9fa8a2...`, `commit=2d969b6`)
- **Historical Phase 4.25/4.3 Bundle (Untouched):** `evals/models/phase425_two_stage_selector_frozen.json` (`bundle_sha256=cfec0cfded064979...`)
- **Connected Neural CTC Character Posteriors:** `29/29` real recordings (`9/9` internal + `20/20` `JamendoLyrics`), verified mean posterior `0.5024`.
- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only (`jamendolyrics_training_excluded=True`).

## 1. 9-Song 5-Fold Leave-One-Artist-Out (`LOAO-5`) Scoreboard (`1,430` Token-Matched Words)

| Method (`5` Artist Folds: `Cameron Winter` [3], `Sweet Trip` [2], `ear` [2], `Faye Wong` [1], `Dean Blunt` [1]) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Macro Onset MAE | Errors `>1s` | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `4.1A-D` Baseline Selector (`LOAO-5`) | `82.52%` (`1180/1430`) | `80.16%` | `121.4 ms` | `130.2 ms` | `45` | `0` |
| `Phase 5.2` Role-Invariant Baseline (`LOAO-5`) | `84.76%` (`1212/1430`) | `82.31%` | `82.6 ms` | `91.6 ms` | `22` | `0` |
| `Phase 5.3` Historical (`LOAO-5`) | `84.48%` (`1208/1430`) | `81.80%` | `97.7 ms` | `110.9 ms` | `30` | `0` |
| **`Phase 5.4 (P0b + P1 + P2 + P3)` Selector (`LOAO-5`)** | **`85.10%`** (`1217/1430`) | **`82.59%`** | **`79.9 ms`** | **`89.3 ms`** | **`20`** | **`0`** |
| *`Phase 5.4 PCO-First DP Ceiling` (hindsight)* | `89.09%` (`1274/1430`) | `87.00%` | `51.8 ms` | `58.8 ms` | `7` | `0` |

- **8-Song Subset Excluding *Dsco* (`1,242` Matched Words):** `Phase 5.3` `85.43%` (`1061/1242`, MAE `100.7 ms`, `>1s` `29`) -> **`Phase 5.4` `86.31%` (`1072/1242`, MAE `79.6 ms`, `>1s` `19`)**.
- **Out-of-Artist Shortened-Repeat Recovery (*Dean Blunt & Elias Rønnenfelt — 1*, `L20–L21` Final `11` Words):** `Phase 5.3` `0/11` (`10` `>1s` errors, max `4180.0 ms`) -> **`Phase 5.4` `10/11` (`0` `>1s` errors, max `120.0 ms`)**.

## 2. Per-Song Out-of-Artist (`LOAO-5`) Comparison (`1,430` Matched Words)

| Song | Matched Words | `Phase 5.3` `@100ms` / MAE / `>1s` | **`Phase 5.4` `@100ms` / MAE / `>1s`** | `Phase 5.4` Chosen Sources |
| :--- | ---: | :---: | :---: | :--- |
| Cameron Winter - Drinking Age | 78 | `76.92%` / `197.9 ms` / `4` | **`76.92%` / `197.9 ms` / `4`** | `anchored:15`, `cold:4` |
| Faye Wong - Eyes On Me | 281 | `89.32%` / `31.4 ms` / `0` | **`89.32%` / `31.4 ms` / `0`** | `anchored:37`, `coarse_phrase:1`, `cold:9`, `repetition_consensus:1` |
| ear - Real Life | 62 | `75.81%` / `63.7 ms` / `0` | **`75.81%` / `63.7 ms` / `0`** | `anchored:16`, `cold:1` |
| ear - The Most Dear and The Future | 61 | `78.69%` / `64.8 ms` / `0` | **`78.69%` / `64.8 ms` / `0`** | `anchored:9`, `cold:5`, `joint_boundary:2` |
| Cameron Winter - The Rolling Stones | 199 | `92.46%` / `37.7 ms` / `1` | **`92.46%` / `37.7 ms` / `1`** | `anchored:25`, `cold:6`, `repetition_dtw:1` |
| Cameron Winter - If You Turn Back Now (Live at Carnegie Hall) | 274 | `89.78%` / `106.1 ms` / `6` | **`90.15%` / `100.8 ms` / `6`** | `anchored:28`, `coarse_phrase:1`, `cold:5` |
| Dean Blunt & Elias Rønnenfelt - 1 | 129 | `68.99%` / `335.5 ms` / `14` | **`76.74%` / `143.3 ms` / `4`** | `cold:18`, `periodic_structure:3` |
| Sweet Trip - Milk (2021 Remaster) | 158 | `86.08%` / `82.8 ms` / `4` | **`86.08%` / `82.8 ms` / `4`** | `cold:36`, `repetition_consensus:1` |
| Sweet Trip - Dsco | 188 | `78.19%` / `78.1 ms` / `1` | **`77.13%` / `81.7 ms` / `1`** | `cold:18`, `periodic_structure:8`, `repetition_consensus:2` |

## 3. Upstream & Downstream Editorial / Punctuation Invariance Proof (`P0b` + `P1`)

- **Upstream `prosody.py` + `polish.py` (`Sweet Trip - Dsco`):** `remove_p18_parens` -> `0` starts (`0.0000 ms`), `remove_all_8_response_parens` -> `0` starts (`0.0000 ms`), `remove_all_song_parens` -> `0` starts (`0.0000 ms`).
- **Downstream Candidate + Out-of-Artist Selector (`byte_identical_all_variants=True`):** `orig, strip_parens, p22_lead, post_cand_p22_lead, random_roles` -> `0.0000 ms` max diff (`145/188` `@100ms`, `17/24` ordinary outro words).

## 4. Audit Trap & Invariant Verifications

- **Training-vs-Inference Disagreement Mismatches:** `0` (`0` across all 9 songs).
- **`Real Life L13` (`"one two three"` instrumental effect trap):** Verified `97.92s` -> `LOAO-5` Selected **`97.92s`** (`error=0.0 ms`).
- **`The Most Dear L1` (`0.78s` ambient intro trap):** Verified `24.72s` -> `LOAO-5` Selected **`24.84s`** (`error=120.0 ms`).
- **Studio Periodic Propagation (`Dsco P21..P28` All 8 Seeds):** `{'P21': '35/35', 'P22': '35/35', 'P23': '35/35', 'P24': '35/35', 'P25': '35/35', 'P26': '35/35', 'P27': '35/35', 'P28': '35/35'}` (`0` overlaps on every seed).

## 5. External Read-Only Generalization: 20-Song `JamendoLyrics` (`5,693` Words, `has_machine_anchors=False`)

| Method (`20` Songs, `868` Lines, `5,693` Words) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Errors `>1s` | Overlaps | Chosen Sources |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain `COLD` One-Shot | `66.61%` (`3792/5693`) | `64.71%` | `671.8 ms` | `703` | `0` | `cold:868` |
| Historical `Phase 4.25` Frozen Selector | `66.66%` (`3795/5693`) | `64.79%` | `668.7 ms` | `699` | `0` | `cold:861`, `detached_island:2`, `joint_boundary:1`, `repetition_dtw:4` |
| `Phase 5.2` Frozen Selector | `66.64%` (`3794/5693`) | `64.76%` | `666.2 ms` | `695` | `0` | `coarse_phrase:1`, `cold:863`, `repetition_dtw:4` |
| `Phase 5.3` Historical Frozen Selector | `66.75%` (`3800/5693`) | `64.88%` | `664.7 ms` | `703` | `0` | `cold:839`, `repetition_consensus:22`, `repetition_dtw:7` |
| **`Phase 5.4` Frozen Selector (`Mode B` Review-Only + `2M+1` CTC)** | **`66.78%`** (`3802/5693`) | **`64.92%`** | **`672.8 ms`** | **`696`** | **`0`** | `coarse_phrase:2`, `cold:843`, `repetition_consensus:21`, `repetition_dtw:2` |
