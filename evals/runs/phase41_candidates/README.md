# Phase 4.0 & 4.1A-D Acoustic Signals, Candidate Coverage & LOSO Selection Ledger

- **Generated automatically from:** `evals/runs/phase41_candidates/coverage_and_selection_ledger.json`
- **Strict benchmark separation:** Hindsight non-overlapping **Candidate Coverage** (Section 2) is reported strictly separately from **Out-of-Fold 5-Fold Leave-One-Song-Out (LOSO) Learned Selection** (Section 3).
- **Sealed datasets:** Both genuine blind holdouts (`If You Turn Back Now (Live at Carnegie Hall)`, `Teenage Daughter`) and `JamendoLyrics` remain 100% untouched and locked.

## 1. Phase 4.0 `SwiftF0` Adapter Fix & Independent Pitch Benchmark

- **Synthetic Ground-Truth (`110 / 220 / 440 Hz` + silence):** Voicing Precision `100.0%`, Voicing Recall `100.0%`, Gross Pitch Error (`> 50 cents`) `0.00%`, Pitch MAE `2.04 cents`.

| DEV Track | Historical Voiced % | Fixed `SwiftF0` Voiced % (`frames`) | Median `F0` (`Hz` / `MIDI`) | Mean Voiced Confidence |
| :--- | :---: | :---: | :---: | :---: |
| Cameron Winter - Drinking Age | `0.0%` | **`51.8%`** (`5461/10543`) | `203.1 Hz` (`MIDI 55.6`) | `0.971` |
| Faye Wong - Eyes On Me | `0.0%` | **`63.8%`** (`10936/17142`) | `371.7 Hz` (`MIDI 66.1`) | `0.898` |
| ear - Real Life | `0.0%` | **`24.8%`** (`1732/6980`) | `166.7 Hz` (`MIDI 52.2`) | `0.848` |
| ear - The Most Dear and The Future | `0.0%` | **`57.3%`** (`3152/5500`) | `313.9 Hz` (`MIDI 63.2`) | `0.846` |
| Cameron Winter - The Rolling Stones | `0.0%` | **`64.5%`** (`6388/9901`) | `156.2 Hz` (`MIDI 51.1`) | `0.951` |

## 2. Benchmark A — Incremental Candidate Coverage (`0`-Overlap Hindsight Upper Bound)

> Hindsight monotonic Viterbi upper bound (`0` overlaps) using verified timestamps strictly to measure achievable candidate coverage across stages `4.1A-D` (not trained-model accuracy).

| Candidate Pool Stage | Total Candidates (`132` lines) | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`COLD + ANCHORED`) | `264` | **`88.69%`** (`604/681`) | **`84.30%`** | `54.6 ms` | `75.8 ms` | `98.7 ms` | `5` | `0` |
| `+ 4.1A` Repetition DTW (`shape + dF0`) | `287` | **`90.01%`** (`613/681`) | **`85.80%`** | `50.5 ms` | `70.9 ms` | `94.2 ms` | `5` | `0` |
| `+ 4.1B` Detached Vocal Island | `298` | **`90.01%`** (`613/681`) | **`85.80%`** | `49.1 ms` | `69.9 ms` | `94.2 ms` | `4` | `0` |
| `+ 4.1C` Continuous-Voicing Change-Point | `535` | **`90.46%`** (`616/681`) | **`86.26%`** | `42.1 ms` | `58.3 ms` | `83.9 ms` | `3` | `0` |
| `+ 4.1D` Joint Neighboring-Word Boundary DP | `744` | **`91.92%`** (`626/681`) | **`88.92%`** | `40.4 ms` | `55.5 ms` | `84.0 ms` | `3` | `0` |

## 3. Benchmark B — Strict 5-Fold Leave-One-Song-Out (LOSO) Learned Selection

- **Protocol:** `5-fold Leave-One-Song-Out Cross-Validation (K-Candidate CRF + Viterbi DP)` (`l2_reg=16.0`, `oracle_temp_s=0.2`; neither feature standardization nor CRF weights ever see the held-out song).

| Method | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | `interp` | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-COLD` (`155f461`) | `81.50%` (`555/681`) | `78.08%` | `140.9 ms` | `157.5 ms` | `178.0 ms` | `16` | `0` | `0` |
| `DEV-ANCHORED` (`155f461`) | `85.17%` (`580/681`) | `80.86%` | `80.7 ms` | `103.8 ms` | `112.9 ms` | `9` | `0` | `0` |
| `Phase 4 2-Cand LOSO-CRF` (`438c037`) | `84.43%` (`575/681`) | `81.26%` | `75.2 ms` | `89.1 ms` | `112.3 ms` | `7` | `0` | `0` |
| **`Phase 4.1 K-Cand LOSO-CRF` (out-of-fold)** | `84.88%` (`578/681`) | `81.18%` | `69.3 ms` | `89.3 ms` | `105.6 ms` | `5` | `0` | `0` |
| *`Phase 4.1 K-Cand Coverage Bound` (hindsight)* | `91.92%` (`626/681`) | `88.92%` | `40.4 ms` | `55.5 ms` | `84.0 ms` | `3` | `0` | `0` |

## 4. Per-Track Out-of-Fold Selection vs. Candidate Coverage

| Held-Out Track (`lines` / `words` / `cands`) | `COLD` PCO / MAE | `ANCHORED` PCO / MAE | **`K-Cand LOSO`** PCO / MAE | Out-of-Fold Chosen Sources | `Coverage Bound` PCO / MAE |
| :--- | :---: | :---: | :---: | :--- | :---: |
| Cameron Winter - Drinking Age (`19L` / `78W` / `112K`) | `74.4%` / `358.1 ms` | `75.6%` / `228.8 ms` | **`75.6%` / `206.3 ms`** | `anchored:16`, `cold:3` | `80.8%` / `134.1 ms` |
| Faye Wong - Eyes On Me (`48L` / `281W` / `315K`) | `84.3%` / `62.3 ms` | `91.1%` / `40.9 ms` | **`90.0%` / `29.7 ms`** | `anchored:40`, `cold:5`, `joint_boundary:1`, `repetition_dtw:2` | `95.4%` / `19.1 ms` |
| ear - Real Life (`17L` / `62W` / `63K`) | `75.8%` / `62.7 ms` | `77.4%` / `63.1 ms` | **`77.4%` / `63.1 ms`** | `anchored:17` | `88.7%` / `39.8 ms` |
| ear - The Most Dear and The Future (`16L` / `61W` / `70K`) | `70.5%` / `100.7 ms` | `73.8%` / `110.7 ms` | **`77.0%` / `75.9 ms`** | `anchored:14`, `cold:2` | `85.2%` / `55.4 ms` |
| Cameron Winter - The Rolling Stones (`32L` / `199W` / `184K`) | `85.4%` / `203.5 ms` | `86.4%` / `75.3 ms` | **`85.9%` / `71.5 ms`** | `anchored:29`, `cold:2`, `repetition_dtw:1` | `94.5%` / `29.2 ms` |

## 5. Out-of-Fold Learned `$K$-Candidate` CRF Weights Across the 5 Folds

| Feature | Holdout: `Drinking Age` | Holdout: `Eyes On Me` | Holdout: `Real Life` | Holdout: `The Most Dear an` | Holdout: `The Rolling Ston` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `voiced_sbr_clean_coverage` | `+0.034` | `+0.000` | `+0.023` | `+0.000` | `+0.027` |
| `f0_harmonic_support` | `-0.010` | `-0.029` | `-0.011` | `-0.035` | `-0.004` |
| `boundary_changepoint_agreement` | `+0.000` | `+0.000` | `+0.000` | `+0.000` | `+0.000` |
| `silence_cleanliness` | `+0.198` | `+0.169` | `+0.202` | `+0.202` | `+0.072` |
| `duration_plausibility` | `+0.116` | `+0.071` | `+0.107` | `+0.111` | `+0.103` |
| `neural_conf_and_provenance` | `+0.136` | `+0.143` | `+0.168` | `+0.149` | `+0.137` |
| `disagree_x_quality` | `+0.108` | `+0.163` | `+0.173` | `+0.159` | `+0.162` |
| `delta_vs_best_base_acoustic` | `+0.000` | `+0.000` | `+0.000` | `+0.000` | `+0.000` |
| `is_anchored_small_disagree` | `+0.268` | `+0.106` | `+0.287` | `+0.286` | `+0.224` |
| `is_anchored_large_disagree` | `+0.134` | `-0.027` | `+0.063` | `+0.069` | `+0.106` |
| `is_generated_refinement` | `-0.785` | `-0.494` | `-0.860` | `-0.787` | `-0.742` |
| `is_repetition_dtw` | `-0.098` | `-0.040` | `-0.099` | `-0.058` | `-0.057` |
| `neg_log_uncovered_sbr_vocal` | `+0.119` | `+0.115` | `+0.153` | `+0.128` | `+0.079` |
| `neg_legato_origin_switch` | `+0.000` | `+0.000` | `+0.000` | `+0.000` | `+0.014` |
