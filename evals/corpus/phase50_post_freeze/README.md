# Phase 5.0 (`P0`) — Closed-Loop Studio Correction & 4-Bucket Failure Attribution Ledger

- **Active Selector Bundle:** `evals/models/phase50_two_stage_selector_frozen.json` (`bundle_sha256=93be55b88e4b53f2...`, `code_sha256=5776cde67213a5ca...`)
- **Historical Phase 4.25/4.3 Bundle (Untouched):** `evals/models/phase425_two_stage_selector_frozen.json` (`bundle_sha256=cfec0cfded064979...`)
- **Post-Freeze Ear-Verified Songs:** `4` (`120` lines, `758` verified words, `16` explicit backing-role words preserved)
- **Extracted Genuine Machine Stage-2 Examples (`JamendoLyrics` & synthetic human targets excluded):** `195` (`27` improved, `130` damaged/rejected, `38` neutral; plus `118` human reference target lines preserved separately; Phase 5.1 expanded pool: `462` genuine proposals)
- **Non-Overlapping DP Ceilings (`4.1A-D` Historical Pool -> `5.1A+B` Expanded Pool):** Accuracy `591/749` -> `619/749` (`4.1A-D`) -> `642/749` (`5.1A+B`); Catastrophic `>1s` errors `38` -> `24` (`4.1A-D`) -> `7` (`5.1A+B`)

## 1. Four-Bucket Line Failure Taxonomy (`120` Post-Freeze Lines)

| Bucket | Lines | Share | Subsystem Owner |
| :--- | ---: | ---: | :--- |
| `none` (Approved <=100ms) | 53 | 44.2% | Already publishable as-is |
| `transcription` | 2 | 1.7% | Lyrics discrepancy detector (`P3`) |
| `generation` | 44 | 36.7% | Acoustic & two-stream/periodicity solvers (`P1A` / `P1B`) |
| `selection` | 15 | 12.5% | Learned candidate selector (`P4`) |
| `presentation` | 6 | 5.0% | Release holds, melisma curves & lead/backing cues |

## 2. Per-Song Breakdown & Historical `4.1A-D` Candidate Reachability (`P0.1` Hardened)

| Song | Lines | Words (`Back`) | Selected `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) | `none` | `trans` | `gen` | `sel` | `pres` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cameron Winter - If You Turn Back Now (Live at Carnegie Hall) | 34 | 274 (`0`) | 245/274 (89.4%) | 249/274 (90.9%) | 3/6 | 2 / 1 / 3 | 18 | 0 | 10 | 6 | 0 |
| Dean Blunt & Elias Rønnenfelt - 1 | 21 | 129 (`0`) | 89/129 (69.0%) | 93/129 (72.1%) | 13/14 | 0 / 2 / 12 | 5 | 0 | 12 | 3 | 1 |
| Sweet Trip - Milk (2021 Remaster) | 37 | 167 (`0`) | 136/158 (86.1%) | 139/158 (88.0%) | 1/4 | 1 / 2 / 1 | 22 | 2 | 9 | 1 | 3 |
| Sweet Trip - Dsco | 28 | 188 (`16`) | 121/188 (64.4%) | 138/188 (73.4%) | 7/14 | 7 / 3 / 4 | 8 | 0 | 13 | 5 | 2 |

## 3. Phase 5.1 (`4.1A-D + P1A Musical Structure + P1B Coarse Phrase`) Expanded Pool Reachability

| Song | Word Reachable `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) |
| :--- | ---: | ---: | ---: | ---: |
| Cameron Winter - If You Turn Back Now (Live at Carnegie Hall) | 256/274 (93.4%) | 252/274 (92.0%) | 2/6 | 3 / 1 / 2 |
| Dean Blunt & Elias Rønnenfelt - 1 | 107/129 (82.9%) | 98/129 (76.0%) | 4/14 | 5 / 6 / 3 |
| Sweet Trip - Milk (2021 Remaster) | 141/158 (89.2%) | 140/158 (88.6%) | 1/4 | 2 / 2 / 0 |
| Sweet Trip - Dsco | 164/188 (87.2%) | 152/188 (80.9%) | 0/14 | 13 / 1 / 0 |
