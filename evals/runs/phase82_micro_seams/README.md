# Phase 8.2 — Tri-Corroborated Seam Snap (`8.2A`) & Melisma Sustained Releases (`8.2B`)

- **Git HEAD at run:** `bec5e99` · **GPU calls:** `0` · **Read-only guard:** `True` · **Phase 7.2 parity:** `Exact`
- **Total corpus:** `37` songs (`8,873` matched / `9089` reference words)

## All 37 Songs Pooled (`8,873` Matched Words)

| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Both @100ms | Words Needing Correction | Zero-Correction Songs | Severe Onsets (>1s) | Severe Releases (>1s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (prod ctrl) | `6936` (`78.17%`) | `baseline` | `6529` (`73.58%`) | `5722` (`64.49%`) | `1977` | `0/37` | `340` | `357` |
| `+ 7.2A+B` | `6975` (`78.61%`) | `+40/-1 vs 6.2.1A` | `6561` (`73.94%`) | `5752` (`64.83%`) | `1934` | `0/37` | `316` | `337` |
| `+ 7.2A+B + 8.2A` | `6994` (`78.82%`) | `+22/-3 vs 7.2A+B` | `6569` (`74.03%`) | `5768` (`65.01%`) | `1921` | `0/37` | `316` | `338` |
| `+ 7.2A+B + 8.2B` | `6975` (`78.61%`) | `+0/-0 vs 7.2A+B` | `6570` (`74.04%`) | `5755` (`64.86%`) | `1920` | `0/37` | `316` | `326` |
| `+ 7.2A+B + 8.2A+B` | `6994` (`78.82%`) | `+62/-4 vs 6.2.1A` (`+22/-3 vs 7.2A+B`) | `6582` (`74.18%`) | `5775` (`65.09%`) | `1903` (`-84/+10 vs 6.2.1A`) | `0/37` | `316` | `326` |
