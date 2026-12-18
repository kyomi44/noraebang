# Phase 7.2 — Guarded Nano Phrase Promotion (`7.2A`) & Choir-Suppressed Raw-Vocal Rescue (`7.2B`)

- **Git HEAD at run:** `c8a9b9a` · **GPU calls:** `0` · **Read-only guard:** `True`
- **Total corpus:** `37` songs (`8,873` matched / `9089` reference words, `97.62%` transcript coverage)
- **Batch `#15-#17` transcript coverage:** `720 / 909` (`79.21%`)

## All 37 Songs Pooled (`8,873` Matched Words)

| Arm | Onsets @100ms | Δ Onsets | Both @100ms | Onset MAE | Severe Onsets (>1s) | New Severe Onsets | New Severe Releases |
|---|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (control) | `6936` (`78.17%`) | `+0 / -0` | `5722` (`64.49%`) | `249.2 ms` | `340` | `0` | `0` |
| `+ 7.2A` (`P1`) | `6972` (`78.58%`) | `+37 / -1` | `5749` (`64.79%`) | `238.6 ms` | `319` | `0` | `0` |
| `+ 7.2B` (`P2`) | `6939` (`78.2%`) | `+3 / -0` | `5725` (`64.52%`) | `247.1 ms` | `337` | `0` | `0` |
| `+ 7.2A+B` (`P1+P2`) | `6975` (`78.61%`) | `+40 / -1` | `5752` (`64.83%`) | `236.4 ms` | `316` | `0` | `0` |

## Batch `#15-#17` (`720` Matched / `909` Reference Words)

- `6.2.1A` control: `576/720` (`80.0%`), MAE `131.7 ms`, severe onsets `10`
- `7.2A+B` combined: `593/720` (`82.36%`, `+17/-0`), MAE `69.3 ms`, severe onsets `0` (`+0/-10`)
