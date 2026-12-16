# Phase 5.0 (`P0`) — Closed-Loop Studio Correction & 4-Bucket Failure Attribution Ledger

- **Active Selector Bundle:** `evals/models/phase50_two_stage_selector_frozen.json` (`bundle_sha256=313af458ba619d05...`, `code_sha256=bcdfe26be140601f...`)
- **Historical Phase 4.25/4.3 Bundle (Untouched):** `evals/models/phase425_two_stage_selector_frozen.json` (`bundle_sha256=cfec0cfded064979...`)
- **Post-Freeze Ear-Verified Songs:** `4` (`120` lines, `758` verified words, `16` explicit backing-role words preserved)
- **Extracted Stage-2 Training Examples (`JamendoLyrics` excluded):** `265` (`198` candidate-pool + `67` human corrections; `94` improved, `131` damaged/rejected, `40` neutral)

## 1. Four-Bucket Line Failure Taxonomy (`120` Post-Freeze Lines)

| Bucket | Lines | Share | Subsystem Owner |
| :--- | ---: | ---: | :--- |
| `none` (Approved <=100ms) | 53 | 44.2% | Already publishable as-is |
| `transcription` | 2 | 1.7% | Lyrics discrepancy detector (`P3`) |
| `generation` | 43 | 35.8% | Acoustic & two-stream/periodicity solvers (`P1A` / `P1B`) |
| `selection` | 16 | 13.3% | Learned candidate selector (`P4`) |
| `presentation` | 6 | 5.0% | Release holds, melisma curves & lead/backing cues |

## 2. Per-Song Breakdown & Candidate Reachability

| Song | Lines | Words (`Back`) | Selected `@100ms` | Pool Reachable `@100ms` | Unreachable `>1s` | `none` | `trans` | `gen` | `sel` | `pres` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cameron Winter - If You Turn Back Now (Live at Carnegie Hall) | 34 | 274 (`0`) | 245/274 (89.4%) | 252/274 (92.0%) | 4/6 | 18 | 0 | 10 | 6 | 0 |
| Dean Blunt & Elias Rønnenfelt - 1 | 21 | 129 (`0`) | 89/129 (69.0%) | 96/129 (74.4%) | 14/14 | 5 | 0 | 12 | 3 | 1 |
| Sweet Trip - Milk (2021 Remaster) | 37 | 167 (`0`) | 136/158 (86.1%) | 140/158 (88.6%) | 3/4 | 22 | 2 | 9 | 1 | 3 |
| Sweet Trip - Dsco | 28 | 188 (`16`) | 121/188 (64.4%) | 141/188 (75.0%) | 11/14 | 8 | 0 | 12 | 6 | 2 |
