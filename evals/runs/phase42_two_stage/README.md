# Phase 4.2A-D Neural Uncertainty Replay, Two-Stage Parent-Relative Selector & LOSO/LOAO Ledger

- **Generated automatically from:** `evals/runs/phase42_two_stage/phase42_ledger.json`
- **Frozen selector bundle:** `evals/models/phase42_two_stage_selector_frozen.json` (`SHA-256: 8db822bbc50abc76...`)
- **Sealed datasets:** `Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)`, `Dog Is Dead - Teenage Daughter`, and `JamendoLyrics` remain 100% locked and untouched.
- **External supervision citations:**
  - **VocalSet:** Wilkins, J., Seetharaman, P., Wahl, A., & Pardo, B. (2018). VocalSet: A Singing Voice Dataset. In Proc. 19th ISMIR Conference (pp. 468-474). DOI: 10.5281/zenodo.1193957
  - **GTSinger:** Zhang, Y., Pan, C., Guo, W., Li, R., Zhu, Z., Wang, J., et al. (2024). GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks. NeurIPS 2024 Datasets and Benchmarks Track (arXiv:2409.13832).

## 1. Phase 4.2A — Fresh `SwiftF0` + Real Qwen3/CTC Neural Uncertainty Modal GPU Replay

- **Neural onset-uncertainty coverage:** `DEV-COLD` `564/681` (`82.8%`, mean `prob_100ms=0.455`, `entropy=0.717`); `DEV-ANCHORED` `600/681` (`88.1%`, mean `prob_100ms=0.443`, `entropy=0.731`).

| Benchmark | `155f461` Pooled / Macro PCO@100 | `4.2A-ablation` (`VAD OR F0`) Pooled / Macro | **`4.2A-clean` (`Silero VAD` + `SwiftF0` + Logits)** | `155f461` Macro MAE | **`4.2A-clean` Macro MAE** | `>1s` (`155f` -> `4.2A`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-COLD` | `81.50%` / `78.08%` | `76.80%` / `73.50%` (`565.5 ms`) | **`81.64%` / `78.16%`** | `157.5 ms` | **`157.1 ms`** | `16` -> `16` |
| `DEV-ANCHORED` | `85.17%` / `80.86%` | `81.50%` / `77.48%` (`126.4 ms`) | **`85.32%` / `80.94%`** | `103.8 ms` | **`103.9 ms`** | `9` -> `10` |

## 2. Dual Candidate Coverage Oracles (`PCO-First` vs. `MAE-Balanced`, `0` Overlaps)

| Candidate Pool Stage | Cands | `PCO-First` Pooled (`681W`) | `PCO-First` Macro | `PCO-First` Macro MAE | `MAE-Balanced` Pooled | `MAE-Balanced` Macro | `MAE-Balanced` Macro MAE | `>1s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`COLD + ANCHORED`) | `264` | **`88.69%`** (`604/681`) | **`84.30%`** | `75.6 ms` | `88.69%` (`604/681`) | `84.30%` | `75.6 ms` | `5` |
| `+ 4.1A` Repetition DTW | `287` | **`89.72%`** (`611/681`) | **`85.14%`** | `71.6 ms` | `89.72%` (`611/681`) | `85.14%` | `71.6 ms` | `5` |
| `+ 4.1B` Detached Vocal Island | `290` | **`89.72%`** (`611/681`) | **`85.14%`** | `70.7 ms` | `89.72%` (`611/681`) | `85.14%` | `70.7 ms` | `4` |
| `+ 4.1C` Continuous-Voicing CP (refined) | `401` | **`90.01%`** (`613/681`) | **`85.50%`** | `54.3 ms` | `90.01%` (`613/681`) | `85.50%` | `54.3 ms` | `2` |
| `+ 4.1D` Joint Neighboring-Word Boundary DP | `611` | **`91.48%`** (`623/681`) | **`88.18%`** | `51.6 ms` | `91.48%` (`623/681`) | `88.18%` | `51.6 ms` | `2` |

## 3. Controlled Stage-by-Stage Out-of-Fold Ablation (`LOSO-5` Two-Stage Selector)

| Candidate & Supervision Configuration | Total Cands | Selected Refinements | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | `>1s` Errors | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`COLD + ANCHORED`) + `VocalSet/GTSinger` | `264` | `0` | **`86.34%`** (`588/681`) | **`82.66%`** | `66.0 ms` | `84.1 ms` | `7` | `0` |
| `+ 4.1A` Repetition DTW + `VocalSet/GTSinger` | `287` | `2` | **`86.49%`** (`589/681`) | **`82.76%`** | `64.8 ms` | `83.3 ms` | `7` | `0` |
| `+ 4.1B` Detached Vocal Island + `VocalSet/GTSinger` | `290` | `3` | **`86.49%`** (`589/681`) | **`82.76%`** | `63.3 ms` | `82.3 ms` | `6` | `0` |
| `+ 4.1C` Continuous-Voicing CP (refined) + `VocalSet/GTSinger` | `401` | `3` | **`86.49%`** (`589/681`) | **`82.76%`** | `63.3 ms` | `82.3 ms` | `6` | `0` |
| `+ 4.1D` Full Pool (DEV-only, no external data) | `611` | `3` | **`86.78%`** (`591/681`) | **`82.96%`** | `62.4 ms` | `81.7 ms` | `6` | `0` |
| `+ 4.1D` Joint Neighboring-Word Boundary DP + `VocalSet/GTSinger` | `611` | `4` | **`86.64%`** (`590/681`) | **`82.90%`** | `62.7 ms` | `81.9 ms` | `6` | `0` |

## 4. Phase 4.2D — `LOSO-5` (Leave-One-Song-Out) & `LOAO-3` (Leave-One-Artist-Out) Scoreboard

| Method | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | `interp` | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-COLD` (Phase 4.2A) | `81.64%` (`556/681`) | `78.16%` | `140.3 ms` | `157.1 ms` | `181.2 ms` | `16` | `0` | `0` |
| `DEV-ANCHORED` (Phase 4.2A) | `85.32%` (`581/681`) | `80.94%` | `81.3 ms` | `103.9 ms` | `117.0 ms` | `10` | `0` | `0` |
| **`Phase 4.2 Two-Stage Selector (LOSO-5)`** | `86.64%` (`590/681`) | `82.90%` | `62.7 ms` | `81.9 ms` | `112.4 ms` | `6` | `0` | `0` |
| **`Phase 4.2 Two-Stage Selector (LOAO-3)`** | `86.20%` (`587/681`) | `82.14%` | `63.6 ms` | `82.6 ms` | `114.0 ms` | `6` | `0` | `0` |
| *`PCO-First Coverage Bound` (hindsight)* | `91.48%` (`623/681`) | `88.18%` | `38.0 ms` | `51.6 ms` | `83.8 ms` | `2` | `0` | `0` |
| *`MAE-Balanced Coverage Bound` (hindsight)* | `91.48%` (`623/681`) | `88.18%` | `38.0 ms` | `51.6 ms` | `83.8 ms` | `2` | `0` | `0` |

## 5. Per-Track Out-of-Fold (`LOSO-5` vs. `LOAO-3`) Breakdown

| Track (`lines` / `words` / `cands`) | `COLD` PCO / MAE | `ANCHORED` PCO / MAE | **`LOSO-5`** PCO / MAE | **`LOAO-3`** PCO / MAE | `LOSO` Chosen Sources | `PCO-First` Bound |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| Cameron Winter - Drinking Age (`19L` / `78W` / `94K`) | `74.4%` / `357.8 ms` | `75.6%` / `228.6 ms` | **`76.9%` / `197.9 ms`** | **`76.9%` / `197.9 ms`** | `anchored:15`, `cold:4` | `80.8%` / `109.9 ms` |
| Faye Wong - Eyes On Me (`48L` / `281W` / `241K`) | `84.7%` / `61.1 ms` | `91.5%` / `42.3 ms` | **`89.0%` / `44.4 ms`** | **`89.0%` / `44.4 ms`** | `anchored:29`, `cold:17`, `joint_boundary:2` | `95.4%` / `18.9 ms` |
| ear - Real Life (`17L` / `62W` / `60K`) | `75.8%` / `62.7 ms` | `77.4%` / `63.1 ms` | **`77.4%` / `63.1 ms`** | **`77.4%` / `63.1 ms`** | `anchored:17` | `85.5%` / `44.4 ms` |
| ear - The Most Dear and The Future (`16L` / `61W` / `63K`) | `70.5%` / `100.7 ms` | `73.8%` / `110.0 ms` | **`78.7%` / `71.0 ms`** | **`75.4%` / `72.6 ms`** | `anchored:12`, `cold:4` | `85.2%` / `55.4 ms` |
| Cameron Winter - The Rolling Stones (`32L` / `199W` / `153K`) | `85.4%` / `203.3 ms` | `86.4%` / `75.3 ms` | **`92.5%` / `32.9 ms`** | **`92.0%` / `35.2 ms`** | `anchored:23`, `cold:7`, `detached_island:1`, `repetition_dtw:1` | `94.0%` / `29.5 ms` |

## 6. Diagnostic Case Studies (`Rolling Stones L29` & `Drinking Age L8`)

- **The Rolling Stones — L29 (`"Me and you"`):** Out-of-fold `LOSO-5` selected `repetition_dtw` (`onsets=[158.86, 159.18, 160.12]` vs. verified `[158.82, 159.23, 160.11]`).
- **Drinking Age — L8 (`"... piece of shit, yeah"`):** Candidate pool best `yeah` onset `72.48s` (`source=voicing_changepoint`) vs. verified `72.64s`; out-of-fold `LOSO-5` selected `cold` (`yeah=68.99s`).
