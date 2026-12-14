# Phase 3.5 Four-Benchmark Replay Ledger

- **Generated automatically from:** `evals/runs/phase35_replay/summary_ledger.json`
- **Commits evaluated (`1`):** `155f461`
- **Benchmarks evaluated (`4`):** `DEV-STRICT-ORACLE`, `DEV-ORACLE`, `DEV-ANCHORED`, `DEV-COLD`
- **Total word predictions scored:** `2,724` (`1 commits × 4 benchmarks × 681 verified words`)

## 1. Aggregate `DEV-AVG` Scoreboard (`5` Tracks, `681` Words)

| Benchmark | Commit | PCO@100ms | PCO@200ms | PCO@300ms | Median AE | Onset MAE | Offset MAE | `interp` | Integrity | Acoustic | Line Starts (`150ms`) | Line Ends (`150ms`) | Line Both (`150ms`) | Full Spec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-STRICT-ORACLE` | `155f461` | `81.5%` | `88.9%` | `91.4%` | `8.0 ms` | `114.3 ms` | `133.4 ms` | `0` | `OK` | `3/5` | `115/132` | `108/132` | `94/132` | `0/5` |
| `DEV-ORACLE` | `155f461` | `81.5%` | `88.9%` | `91.4%` | `8.0 ms` | `114.3 ms` | `133.4 ms` | `0` | `OK` | `3/5` | `115/132` | `108/132` | `94/132` | `0/5` |
| `DEV-ANCHORED` | `155f461` | `80.9%` | `88.5%` | `90.9%` | `10.0 ms` | `103.8 ms` | `112.9 ms` | `0` | `OK` | `4/5` | `114/132` | `111/132` | `96/132` | `0/5` |
| `DEV-COLD` | `155f461` | `78.1%` | `86.3%` | `90.3%` | `10.0 ms` | `157.5 ms` | `178.0 ms` | `0` | `OK` | `4/5` | `107/132` | `99/132` | `82/132` | `0/5` |

## 2. Per-Track Breakdown

### `DEV-STRICT-ORACLE`

| Track (`words`) | `155f461` PCO@100 / MAE |
| :--- | :---: |
| Cameron Winter - Drinking Age (`78`) | `75.6%` / `301.2 ms` |
| Faye Wong - Eyes On Me (`281`) | `91.8%` / `39.5 ms` |
| ear - Real Life (`62`) | `77.4%` / `63.1 ms` |
| ear - The Most Dear and The Future (`61`) | `73.8%` / `110.7 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `88.9%` / `56.8 ms` |

### `DEV-ORACLE`

| Track (`words`) | `155f461` PCO@100 / MAE |
| :--- | :---: |
| Cameron Winter - Drinking Age (`78`) | `75.6%` / `301.2 ms` |
| Faye Wong - Eyes On Me (`281`) | `91.8%` / `39.5 ms` |
| ear - Real Life (`62`) | `77.4%` / `63.1 ms` |
| ear - The Most Dear and The Future (`61`) | `73.8%` / `110.7 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `88.9%` / `56.8 ms` |

### `DEV-ANCHORED`

| Track (`words`) | `155f461` PCO@100 / MAE |
| :--- | :---: |
| Cameron Winter - Drinking Age (`78`) | `75.6%` / `228.8 ms` |
| Faye Wong - Eyes On Me (`281`) | `91.1%` / `40.9 ms` |
| ear - Real Life (`62`) | `77.4%` / `63.1 ms` |
| ear - The Most Dear and The Future (`61`) | `73.8%` / `110.7 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `86.4%` / `75.3 ms` |

### `DEV-COLD`

| Track (`words`) | `155f461` PCO@100 / MAE |
| :--- | :---: |
| Cameron Winter - Drinking Age (`78`) | `74.4%` / `358.1 ms` |
| Faye Wong - Eyes On Me (`281`) | `84.3%` / `62.3 ms` |
| ear - Real Life (`62`) | `75.8%` / `62.7 ms` |
| ear - The Most Dear and The Future (`61`) | `70.5%` / `100.7 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `85.4%` / `203.5 ms` |

## 3. Word Provenance Summary

- **`155f461` (fully instrumented `Word.provenance`):**
  - `DEV-STRICT-ORACLE`: `ctc=492`, `qwen3=89`, `singability_repair=27`, `prosody_repair=26`, `formant_nonlex=18`, `entrance_recovery=15`, `canyon_clamp=8`, `sibilant_snap=4`, `acoustic_invariant=2`
  - `DEV-ORACLE`: `ctc=492`, `qwen3=89`, `singability_repair=27`, `prosody_repair=26`, `formant_nonlex=18`, `entrance_recovery=15`, `canyon_clamp=8`, `sibilant_snap=4`, `acoustic_invariant=2`
  - `DEV-ANCHORED`: `ctc=480`, `qwen3=95`, `singability_repair=40`, `prosody_repair=24`, `entrance_recovery=15`, `formant_nonlex=15`, `canyon_clamp=7`, `sibilant_snap=4`, `sibilant_tail=1`
  - `DEV-COLD`: `ctc=435`, `qwen3=104`, `singability_repair=70`, `formant_nonlex=15`, `prosody_repair=15`, `acoustic_invariant=14`, `entrance_recovery=14`, `sibilant_snap=8`, `canyon_clamp=3`, `sibilant_tail=3`
