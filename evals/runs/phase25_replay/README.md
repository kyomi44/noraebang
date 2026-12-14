# Phase 2.5 Four-Commit Benchmark Replay Ledger

- **Generated automatically from:** `evals/runs/phase25_replay/summary_ledger.json`
- **Commits evaluated (`4`):** `3cf188c`, `93e1b8c`, `3cad010`, `f48d351`
- **Benchmarks evaluated (`3`):** `DEV-ORACLE`, `DEV-ANCHORED`, `DEV-COLD`
- **Total word predictions scored:** `8,172` (`4 commits × 3 benchmarks × 681 verified words`)

## 1. Aggregate `DEV-AVG` Scoreboard (`5` Tracks, `681` Words)

| Benchmark | Commit | PCO@100ms | PCO@200ms | PCO@300ms | Median AE | Onset MAE | Offset MAE | `interp` | Integrity | Acoustic | Line Starts (`150ms`) | Line Ends (`150ms`) | Line Both (`150ms`) | Full Spec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEV-ORACLE` | `3cf188c` | `62.9%` | `68.7%` | `70.4%` | `667.0 ms` | `828.9 ms` | `843.7 ms` | `1` | `FAIL` | `2/5` | `100/132` | `93/132` | `82/132` | `0/5` |
| `DEV-ORACLE` | `93e1b8c` | `77.3%` | `84.3%` | `86.5%` | `8.0 ms` | `207.3 ms` | `246.7 ms` | `1` | `FAIL` | `1/5` | `108/132` | `104/132` | `91/132` | `0/5` |
| `DEV-ORACLE` | `3cad010` | `77.6%` | `84.5%` | `86.6%` | `8.0 ms` | `206.5 ms` | `226.9 ms` | `1` | `FAIL` | `1/5` | `109/132` | `107/132` | `93/132` | `0/5` |
| `DEV-ORACLE` | `f48d351` | `78.3%` | `84.9%` | `87.4%` | `8.0 ms` | `147.2 ms` | `157.8 ms` | `0` | `OK` | `1/5` | `110/132` | `107/132` | `93/132` | `0/5` |
| `DEV-ANCHORED` | `3cf188c` | `72.7%` | `79.7%` | `82.2%` | `24.0 ms` | `287.4 ms` | `322.2 ms` | `1` | `FAIL` | `2/5` | `103/132` | `99/132` | `85/132` | `0/5` |
| `DEV-ANCHORED` | `93e1b8c` | `72.5%` | `79.6%` | `82.3%` | `29.0 ms` | `270.5 ms` | `287.8 ms` | `1` | `FAIL` | `1/5` | `103/132` | `100/132` | `87/132` | `0/5` |
| `DEV-ANCHORED` | `3cad010` | `72.8%` | `79.8%` | `82.4%` | `29.0 ms` | `269.7 ms` | `285.0 ms` | `1` | `FAIL` | `1/5` | `104/132` | `103/132` | `89/132` | `0/5` |
| `DEV-ANCHORED` | `f48d351` | `73.4%` | `80.1%` | `82.8%` | `29.0 ms` | `213.6 ms` | `225.3 ms` | `0` | `OK` | `2/5` | `105/132` | `104/132` | `90/132` | `0/5` |
| `DEV-COLD` | `3cf188c` | `71.0%` | `78.7%` | `82.3%` | `22.0 ms` | `448.7 ms` | `468.3 ms` | `0` | `OK` | `0/5` | `99/132` | `86/132` | `72/132` | `0/5` |
| `DEV-COLD` | `93e1b8c` | `71.1%` | `78.8%` | `82.4%` | `22.0 ms` | `436.2 ms` | `448.7 ms` | `0` | `OK` | `1/5` | `99/132` | `85/132` | `71/132` | `0/5` |
| `DEV-COLD` | `3cad010` | `71.1%` | `78.8%` | `82.4%` | `22.0 ms` | `436.1 ms` | `444.4 ms` | `0` | `OK` | `1/5` | `99/132` | `88/132` | `73/132` | `0/5` |
| `DEV-COLD` | `f48d351` | `71.8%` | `79.2%` | `83.1%` | `18.0 ms` | `402.4 ms` | `400.2 ms` | `0` | `OK` | `1/5` | `98/132` | `90/132` | `74/132` | `0/5` |

## 2. Per-Track Breakdown

### `DEV-ORACLE`

| Track (`words`) | `3cf188c` PCO@100 / MAE | `93e1b8c` PCO@100 / MAE | `3cad010` PCO@100 / MAE | `f48d351` PCO@100 / MAE |
| :--- | :---: | :---: | :---: | :---: |
| Cameron Winter - Drinking Age (`78`) | `65.4%` / `670.3 ms` (`int=1`) | `66.7%` / `612.8 ms` (`int=1`) | `66.7%` / `612.8 ms` (`int=1`) | `69.2%` / `322.3 ms` |
| Faye Wong - Eyes On Me (`281`) | `90.7%` / `30.3 ms` | `90.7%` / `30.6 ms` | `92.2%` / `26.5 ms` | `92.5%` / `26.8 ms` |
| ear - Real Life (`62`) | `71.0%` / `128.5 ms` | `75.8%` / `87.3 ms` | `75.8%` / `87.3 ms` | `75.8%` / `87.3 ms` |
| ear - The Most Dear and The Future (`61`) | `0.0%` / `3246.7 ms` | `65.6%` / `239.7 ms` | `65.6%` / `239.7 ms` | `65.6%` / `239.7 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `87.4%` / `68.6 ms` | `87.9%` / `66.1 ms` | `87.9%` / `66.1 ms` | `88.4%` / `59.7 ms` |

### `DEV-ANCHORED`

| Track (`words`) | `3cf188c` PCO@100 / MAE | `93e1b8c` PCO@100 / MAE | `3cad010` PCO@100 / MAE | `f48d351` PCO@100 / MAE |
| :--- | :---: | :---: | :---: | :---: |
| Cameron Winter - Drinking Age (`78`) | `64.1%` / `690.6 ms` (`int=1`) | `62.8%` / `628.4 ms` (`int=1`) | `62.8%` / `628.4 ms` (`int=1`) | `65.4%` / `348.1 ms` |
| Faye Wong - Eyes On Me (`281`) | `90.7%` / `30.3 ms` | `89.7%` / `32.8 ms` | `91.1%` / `28.8 ms` | `91.5%` / `28.8 ms` |
| ear - Real Life (`62`) | `71.0%` / `128.9 ms` | `75.8%` / `87.3 ms` | `75.8%` / `87.3 ms` | `75.8%` / `87.3 ms` |
| ear - The Most Dear and The Future (`61`) | `54.1%` / `487.5 ms` | `49.2%` / `511.6 ms` | `49.2%` / `511.6 ms` | `49.2%` / `511.6 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `83.4%` / `99.9 ms` | `84.9%` / `92.3 ms` | `84.9%` / `92.3 ms` | `84.9%` / `92.3 ms` |

### `DEV-COLD`

| Track (`words`) | `3cf188c` PCO@100 / MAE | `93e1b8c` PCO@100 / MAE | `3cad010` PCO@100 / MAE | `f48d351` PCO@100 / MAE |
| :--- | :---: | :---: | :---: | :---: |
| Cameron Winter - Drinking Age (`78`) | `62.8%` / `651.7 ms` | `62.8%` / `651.7 ms` | `62.8%` / `651.7 ms` | `66.7%` / `480.6 ms` |
| Faye Wong - Eyes On Me (`281`) | `71.5%` / `1018.0 ms` | `71.5%` / `1018.0 ms` | `71.9%` / `1017.2 ms` | `71.9%` / `1018.2 ms` |
| ear - Real Life (`62`) | `74.2%` / `79.5 ms` | `74.2%` / `79.5 ms` | `74.2%` / `79.5 ms` | `74.2%` / `79.5 ms` |
| ear - The Most Dear and The Future (`61`) | `63.9%` / `190.8 ms` | `63.9%` / `190.8 ms` | `63.9%` / `190.8 ms` | `63.9%` / `190.8 ms` |
| Cameron Winter - The Rolling Stones (`199`) | `82.4%` / `303.4 ms` | `82.9%` / `241.2 ms` | `82.9%` / `241.2 ms` | `82.4%` / `242.9 ms` |

## 3. Word Provenance Summary

- **`3cf188c`:** Pre-instrumentation historical commit (`provenance: null` in raw JSON; `fill_missing` `confidence == 0.0` words still detected by `score_word_clip_strict`).
- **`93e1b8c`:** Pre-instrumentation historical commit (`provenance: null` in raw JSON; `fill_missing` `confidence == 0.0` words still detected by `score_word_clip_strict`).
- **`3cad010`:** Pre-instrumentation historical commit (`provenance: null` in raw JSON; `fill_missing` `confidence == 0.0` words still detected by `score_word_clip_strict`).
- **`f48d351` (fully instrumented `Word.provenance`):**
  - `DEV-ORACLE`: `ctc=473`, `qwen3=86`, `singability_repair=28`, `prosody_repair=25`, `sibilant_snap=20`, `entrance_recovery=18`, `formant_nonlex=18`, `canyon_clamp=7`, `acoustic_invariant=4`, `sibilant_tail=2`
  - `DEV-ANCHORED`: `ctc=457`, `qwen3=85`, `singability_repair=39`, `prosody_repair=32`, `entrance_recovery=22`, `formant_nonlex=18`, `sibilant_snap=16`, `canyon_clamp=6`, `acoustic_invariant=3`, `sibilant_tail=3`
  - `DEV-COLD`: `ctc=421`, `singability_repair=98`, `qwen3=96`, `formant_nonlex=14`, `prosody_repair=14`, `sibilant_snap=14`, `entrance_recovery=11`, `canyon_clamp=5`, `acoustic_invariant=4`, `sibilant_tail=4`
