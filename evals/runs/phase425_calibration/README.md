# Phase 4.25 Dual-Objective OOF Selector Calibration, Survival Funnel & Blind-Eval Hardening Ledger

- **Generated automatically from:** `evals/runs/phase425_calibration/phase425_ledger.json`
- **Frozen selector bundle (schema v2):** `evals/models/phase425_two_stage_selector_frozen.json` (`bundle_sha256=cfec0cfded064979...`, `code_sha256=811aa22f1c0cf435...`, `trained_parent_git_commit=7cbcc63`)
- **Sealed datasets:** `Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)`, `Dog Is Dead - Teenage Daughter`, and `JamendoLyrics` remain 100% locked and untouched.
- **External supervision (`109` examples, `synthetic_disagreements_used=False`):** `9` distinct observed positive disagreements (`min..max=[0.0, 5.24]`).
  - **VocalSet:** Wilkins, J., Seetharaman, P., Wahl, A., & Pardo, B. (2018). VocalSet: A Singing Voice Dataset. In Proc. 19th ISMIR Conference (pp. 468-474). DOI: 10.5281/zenodo.1193957
  - **GTSinger:** Zhang, Y., Pan, C., Guo, W., Li, R., Zhu, Z., Wang, J., et al. (2024). GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks. NeurIPS 2024 Datasets and Benchmarks Track (arXiv:2409.13832).

## 1. Candidate Survival & Recoverable Accuracy Funnel (`LOSO-5` Out-of-Fold)

| Funnel Gate | Surviving Total Cands | Surviving Generated Alts (`4.1A/B/C/D`) | `PCO-First` Pooled (`681W`) | `PCO-First` Macro | `PCO-First` Macro MAE | `MAE-Balanced` Pooled | `>1s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0. Base (`COLD + ANCHORED`) | `264` | `0` (`none`) | **`88.69%`** (`604/681`) | `84.30%` | `75.6 ms` | `88.69%` (`604/681`) | `5` |
| 1. All Generated Candidates | `582` | `318` (`detached_island:3, joint_boundary:215, repetition_dtw:23, voicing_changepoint:77`) | **`91.19%`** (`621/681`) | `87.54%` | `51.6 ms` | `91.19%` (`621/681`) | `2` |
| 2. After Out-of-Fold Parent Restriction | `447` | `183` (`detached_island:1, joint_boundary:124, repetition_dtw:23, voicing_changepoint:35`) | **`91.04%`** (`620/681`) | `87.44%` | `51.7 ms` | `91.04%` (`620/681`) | `2` |
| 3. After Dual-Head Risk Gate (`Macro + 100ms`) | `350` | `86` (`detached_island:1, joint_boundary:63, repetition_dtw:5, voicing_changepoint:17`) | **`90.31%`** (`615/681`) | `86.06%` | `56.0 ms` | `90.31%` (`615/681`) | `2` |
| 4. Actual Global Viterbi Selection | `132` | `6` (`detached_island:1, joint_boundary:1, repetition_dtw:1, voicing_changepoint:3`) | **`86.64%`** (`590/681`) | `82.70%` | `75.3 ms` | `86.64%` (`590/681`) | `5` |

## 2. Main `LOSO-5` (Leave-One-Song-Out) & `LOAO-3` (Leave-One-Artist-Out) Scoreboard

| Method | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | `interp` | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-COLD` (`phase42b`) | `81.64%` (`556/681`) | `78.16%` | `140.3 ms` | `157.1 ms` | `181.2 ms` | `16` | `0` | `0` |
| `DEV-ANCHORED` (`phase42b`) | `85.32%` (`581/681`) | `80.94%` | `81.3 ms` | `103.9 ms` | `117.0 ms` | `10` | `0` | `0` |
| `Stage-1 Base Selector Only (LOSO-5)` | `86.34%` (`588/681`) | `82.66%` | `66.0 ms` | `84.1 ms` | `112.4 ms` | `7` | `0` | `0` |
| **`Phase 4.25 Dual-Head OOF Selector (LOSO-5)`** | `86.64%` (`590/681`) | `82.70%` | `58.9 ms` | `75.3 ms` | `106.1 ms` | `5` | `0` | `0` |
| **`Phase 4.25 Dual-Head OOF Selector (LOAO-3)`** | `86.34%` (`588/681`) | `82.26%` | `63.6 ms` | `83.0 ms` | `113.0 ms` | `6` | `0` | `0` |
| *`PCO-First Coverage Bound` (hindsight)* | `91.19%` (`621/681`) | `87.54%` | `37.8 ms` | `51.6 ms` | `83.4 ms` | `2` | `0` | `0` |
| *`MAE-Balanced Coverage Bound` (hindsight)* | `91.19%` (`621/681`) | `87.54%` | `37.8 ms` | `51.6 ms` | `83.4 ms` | `2` | `0` | `0` |

## 3. Controlled Ablations (`External Supervision`, `Neural Uncertainty`, & `Anchor-Free` Mode)

| Configuration | `LOSO-5` Pooled PCO@100 | `LOSO-5` Macro PCO@100 | `LOSO-5` Pooled / Macro MAE | `LOAO-3` Pooled PCO@100 | `LOAO-3` Pooled / Macro MAE | Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DEV-Only (`OOF Stage-1 + Dual-Head Stage-2`, no external data) | **`86.78%`** (`591/681`) | `82.96%` | `62.6` / `81.8 ms` | **`86.34%`** (`588/681`) | `64.3` / `83.3 ms` | `0` |
| DEV + Observed External (`VocalSet + GTSinger`), **NO Neural Uncertainty** | **`86.20%`** (`587/681`) | `82.86%` | `61.2` / `76.0 ms` | **`86.05%`** (`586/681`) | `61.9` / `76.4 ms` | `0` |
| **Full Phase 4.25 (`DEV + Observed External + Neural Uncertainty`)** | **`86.64%`** (`590/681`) | `82.70%` | `58.9` / `75.3 ms` | **`86.34%`** (`588/681`) | `63.6` / `83.0 ms` | `0` |

### Simulated Anchor-Free (`has_machine_anchors=False`) Evaluation (`5` Tracks, `681` Words)

- **Plain `DEV-COLD`:** `81.64%` Pooled (`556/681`) / `78.16%` Macro, `140.3 ms` Pooled MAE / `157.1 ms` Macro MAE.
- **`BLIND-SELECTOR` Anchor-Free (`LOSO-5`, `has_machine_anchors=False`):** **`81.64%`** Pooled (`556/681`) / **`78.16%`** Macro, **`140.3 ms`** Pooled MAE / **`157.1 ms`** Macro MAE (`0` overlaps).

## 4. Per-Track Out-of-Fold (`LOSO-5` vs. `LOAO-3`) Breakdown

| Track (`lines` / `words` / `cands`) | `COLD` PCO / MAE | `ANCHORED` PCO / MAE | **`LOSO-5`** PCO / MAE | **`LOAO-3`** PCO / MAE | `LOSO` Chosen Sources | `PCO-First` Bound |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| Cameron Winter - Drinking Age (`19L` / `78W` / `94K`) | `74.4%` / `357.8 ms` | `75.6%` / `228.6 ms` | **`75.6%` / `165.1 ms`** | **`75.6%` / `199.2 ms`** | `anchored:12`, `cold:4`, `voicing_changepoint:3` | `80.8%` / `109.9 ms` |
| Faye Wong - Eyes On Me (`48L` / `281W` / `225K`) | `84.7%` / `61.1 ms` | `91.5%` / `42.3 ms` | **`89.3%` / `44.2 ms`** | **`89.3%` / `44.2 ms`** | `anchored:30`, `cold:18` | `95.4%` / `18.6 ms` |
| ear - Real Life (`17L` / `62W` / `59K`) | `75.8%` / `62.7 ms` | `77.4%` / `63.1 ms` | **`77.4%` / `63.1 ms`** | **`77.4%` / `63.1 ms`** | `anchored:17` | `83.9%` / `41.8 ms` |
| ear - The Most Dear and The Future (`16L` / `61W` / `64K`) | `70.5%` / `100.7 ms` | `73.8%` / `110.0 ms` | **`78.7%` / `71.0 ms`** | **`77.0%` / `73.3 ms`** | `anchored:11`, `cold:4`, `joint_boundary:1` | `83.6%` / `58.4 ms` |
| Cameron Winter - The Rolling Stones (`32L` / `199W` / `140K`) | `85.4%` / `203.3 ms` | `86.4%` / `75.3 ms` | **`92.5%` / `32.9 ms`** | **`92.0%` / `35.2 ms`** | `anchored:23`, `cold:7`, `detached_island:1`, `repetition_dtw:1` | `94.0%` / `29.3 ms` |

## 5. Diagnostic Case Studies (`Drinking Age L8` & `The Rolling Stones L29`)

- **Drinking Age — L8 (`"... piece of shit, yeah"`):** Best `4.1C` candidate (`yeah=72.48s` vs. verified `72.64s`) scored by out-of-fold `macro_head` at `P_improve=0.197`, `P_damage=0.738`, `E_delta_mae=-0.032s` (`survived_risk_gate=True`); `LOSO-5` selected `cold` (`yeah=68.99s`).
- **The Rolling Stones — L29 (`"Me and you"`):** Out-of-fold `LOSO-5` selected `repetition_dtw` (`onsets=[158.86, 159.18, 160.12]` vs. verified `[158.82, 159.23, 160.11]`).
