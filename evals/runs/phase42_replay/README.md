# Benchmark Replay Ledger (`phase42_replay`)

- **Generated automatically from:** `evals/runs/phase42_replay/summary_ledger.json`
- **Commits evaluated (`2`):** `phase42a`, `phase42b`
- **Benchmarks evaluated (`2`):** `DEV-ANCHORED`, `DEV-COLD`
- **Total word predictions scored:** `2,724` (`2 commits × 2 benchmarks × 681 verified words`)

## 1. Aggregate `DEV-AVG` Scoreboard (`5` Tracks, `681` Words)

| Benchmark | Commit | PCO@100ms | PCO@200ms | PCO@300ms | Median AE | Onset MAE | Offset MAE | `interp` | Integrity | Acoustic | Line Starts (`150ms`) | Line Ends (`150ms`) | Line Both (`150ms`) | Full Spec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-ANCHORED` | `phase42a` | `77.5%` | `86.9%` | `90.8%` | `14.0 ms` | `126.4 ms` | `155.3 ms` | `0` | `OK` | `4/5` | `109/132` | `84/132` | `68/132` | `0/5` |
| `DEV-ANCHORED` | `phase42b` | `80.9%` | `88.5%` | `90.9%` | `10.0 ms` | `103.9 ms` | `117.0 ms` | `0` | `OK` | `4/5` | `114/132` | `98/132` | `83/132` | `0/5` |
| `DEV-COLD` | `phase42a` | `73.5%` | `82.0%` | `86.4%` | `12.0 ms` | `565.5 ms` | `601.6 ms` | `0` | `OK` | `2/5` | `103/132` | `89/132` | `73/132` | `0/5` |
| `DEV-COLD` | `phase42b` | `78.2%` | `86.3%` | `90.4%` | `10.0 ms` | `157.1 ms` | `181.2 ms` | `0` | `OK` | `4/5` | `108/132` | `89/132` | `74/132` | `0/5` |

## 2. Per-Track Breakdown

### `DEV-ANCHORED`

| Track (`words`) | `phase42a` PCO@100 / MAE | `phase42b` PCO@100 / MAE |
| :--- | :---: | :---: |
| Cameron Winter - Drinking Age (`78`) | `67.9%` / `343.4 ms` | `75.6%` / `228.6 ms` |
| Faye Wong - Eyes On Me (`281`) | `84.7%` / `64.0 ms` | `91.5%` / `42.3 ms` |
| ear - Real Life (`62`) | `77.4%` / `63.2 ms` | `77.4%` / `63.1 ms` |
| ear - The Most Dear and The Future (`61`) | `70.5%` / `94.3 ms` | `73.8%` / `110.0 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `86.9%` / `67.0 ms` | `86.4%` / `75.3 ms` |

### `DEV-COLD`

| Track (`words`) | `phase42a` PCO@100 / MAE | `phase42b` PCO@100 / MAE |
| :--- | :---: | :---: |
| Cameron Winter - Drinking Age (`78`) | `67.9%` / `2339.3 ms` | `74.4%` / `357.8 ms` |
| Faye Wong - Eyes On Me (`281`) | `75.1%` / `181.2 ms` | `84.7%` / `61.1 ms` |
| ear - Real Life (`62`) | `71.0%` / `133.1 ms` | `75.8%` / `62.7 ms` |
| ear - The Most Dear and The Future (`61`) | `65.6%` / `120.7 ms` | `70.5%` / `100.7 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `87.9%` / `53.2 ms` | `85.4%` / `203.3 ms` |

## 3. Word Provenance Summary

- **`phase42a` (fully instrumented `Word.provenance`):**
  - `DEV-ANCHORED`: `ctc=481`, `qwen3=97`, `singability_repair=40`, `prosody_repair=20`, `formant_nonlex=18`, `entrance_recovery=11`, `canyon_clamp=9`, `sibilant_snap=4`, `sibilant_tail=1`
  - `DEV-COLD`: `ctc=425`, `qwen3=115`, `singability_repair=82`, `prosody_repair=21`, `formant_nonlex=15`, `entrance_recovery=10`, `sibilant_snap=6`, `acoustic_invariant=3`, `canyon_clamp=3`, `sibilant_tail=1`
- **`phase42b` (fully instrumented `Word.provenance`):**
  - `DEV-ANCHORED`: `ctc=482`, `qwen3=95`, `singability_repair=40`, `prosody_repair=23`, `entrance_recovery=15`, `formant_nonlex=15`, `canyon_clamp=7`, `sibilant_snap=4`
  - `DEV-COLD`: `ctc=435`, `qwen3=104`, `singability_repair=70`, `formant_nonlex=15`, `prosody_repair=15`, `acoustic_invariant=14`, `entrance_recovery=14`, `sibilant_snap=8`, `canyon_clamp=4`, `sibilant_tail=2`
