# Phase 4 Leave-One-Song-Out Candidate Selector Ledger

- **Generated automatically from:** `evals/runs/phase4_loso_selector/loso_ledger.json`
- **Evaluation protocol:** `5-fold Leave-One-Song-Out Cross-Validation (DEV-5)` (strict out-of-fold feature scaling & convex CRF weights; both blind holdouts sealed)
- **Fixed hyperparameters (untuned prior):** `l2_reg=12.0`, `oracle_temp_s=0.25`
- **Candidate inputs:** `evals/runs/phase35_replay/155f461_dev_cold.json` vs. `155f461_dev_anchored.json` (`5` tracks, `132` lines, `681` words)

## 1. Aggregate `DEV-AVG` Scoreboard (`5` Tracks, `681` Words)

| Strategy | PCO@100ms | PCO@200ms | PCO@300ms | Median AE | Onset MAE | Offset MAE | `interp` | Integrity | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-COLD` (`155f461`) | `78.1%` | `86.3%` | `90.3%` | `10.0 ms` | `157.5 ms` | `178.0 ms` | `0` | `OK` | `0` |
| `DEV-ANCHORED` (`155f461`) | `80.9%` | `88.5%` | `90.9%` | `10.0 ms` | `103.8 ms` | `112.9 ms` | `0` | `OK` | `0` |
| **`PHASE-4 LOSO-CRF-DP` (out-of-fold)** | `81.3%` | `89.7%` | `93.2%` | `10.0 ms` | `89.1 ms` | `112.3 ms` | `0` | `OK` | `0` |
| *`MONOTONIC-LINE-ORACLE` (hindsight bound)* | `84.3%` | `91.7%` | `94.6%` | `6.0 ms` | `75.8 ms` | `100.1 ms` | `0` | `OK` | `0` |

## 2. Per-Track Out-of-Fold Breakdown

| Held-Out Track (`lines` / `words`) | `DEV-COLD` PCO@100 / MAE | `DEV-ANCHORED` PCO@100 / MAE | `LOSO-CRF-DP` PCO@100 / MAE | Chosen (`cold` / `anc`) | Overlaps | `LINE-ORACLE` Bound |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cameron Winter - Drinking Age (`19L` / `78W`) | `74.4%` / `358.1 ms` | `75.6%` / `228.8 ms` | **`76.9%` / `198.5 ms`** | `5C` / `14A` | `0` | `78.2%` / `192.1 ms` |
| Faye Wong - Eyes On Me (`48L` / `281W`) | `84.3%` / `62.3 ms` | `91.1%` / `40.9 ms` | **`87.5%` / `51.9 ms`** | `15C` / `33A` | `0` | `93.6%` / `22.5 ms` |
| ear - Real Life (`17L` / `62W`) | `75.8%` / `62.7 ms` | `77.4%` / `63.1 ms` | **`75.8%` / `63.2 ms`** | `2C` / `15A` | `0` | `77.4%` / `62.1 ms` |
| ear - The Most Dear and The Future (`16L` / `61W`) | `70.5%` / `100.7 ms` | `73.8%` / `110.7 ms` | **`78.7%` / `65.4 ms`** | `3C` / `13A` | `0` | `80.3%` / `60.0 ms` |
| Cameron Winter - The Rolling Stones (`32L` / `199W`) | `85.4%` / `203.5 ms` | `86.4%` / `75.3 ms` | **`87.4%` / `66.7 ms`** | `5C` / `27A` | `0` | `92.0%` / `42.1 ms` |

## 3. Out-of-Fold Learned Feature Weights Across the 5 Folds

| Feature | Holdout: `Drinking Age` | Holdout: `Eyes On Me` | Holdout: `Real Life` | Holdout: `The Most Dear and ` | Holdout: `The Rolling Stones` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mean_confidence` | `+0.201` | `+0.100` | `+0.286` | `+0.253` | `+0.269` |
| `min_confidence` | `+0.011` | `+0.006` | `-0.021` | `+0.010` | `-0.028` |
| `direct_provenance_frac` | `+0.098` | `+0.267` | `+0.110` | `+0.068` | `+0.068` |
| `voiced_sbr_coverage` | `+0.076` | `+0.039` | `+0.094` | `+0.036` | `+0.065` |
| `onset_attack_score` | `+0.023` | `+0.209` | `+0.069` | `+0.044` | `+0.039` |
| `silence_cleanliness` | `+0.064` | `+0.016` | `+0.079` | `+0.082` | `+0.082` |
| `duration_plausibility` | `+0.000` | `+0.055` | `+0.055` | `+0.063` | `+0.065` |
| `disagree_x_quality` | `+0.323` | `+0.298` | `+0.304` | `+0.291` | `+0.239` |
| `is_anchored_small_disagree` | `+0.069` | `-0.003` | `+0.063` | `+0.067` | `+0.058` |
| `is_anchored_large_disagree` | `-0.059` | `-0.074` | `-0.078` | `-0.026` | `-0.025` |
| `neg_log_uncovered_sbr_vocal` | `+0.108` | `+0.068` | `+0.124` | `+0.108` | `+0.112` |
| `neg_legato_switch` | `+0.013` | `+0.000` | `+0.009` | `+0.011` | `+0.032` |
