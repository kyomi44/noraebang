# Phase 9.2 — Full-Edit Risk-Calibrated Refiner & Legal-Path 4-Ceiling Benchmark

- **Git HEAD at run:** `3922de8` · **GPU calls:** `0` · **Read-only guard:** `True` · **Jamendo training:** `False` · **Batch `#18–#20` untouched:** `True`
- **Frozen Phase 9.2 Bundle SHA-256:** `e6d1671e3fa3092dcf47e03e1ba0a13a8b5f9a33d84d135b25a318f7a162e6a4` · **Production Default Preserved:** `AlignConfig.use_phase92_learned_refiner = False`

## 1. Internal-17 Out-of-Fold `LOAO-13` (`3,180` Matched / `3,396` Ref Words)

| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Flagged Words | Interventions | Severe Words (>1s) | Severe Onsets (>1s) | Severe Releases (>1s) | Zero / <=5 Songs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (prod ctrl) | `2715` (`85.38%`) | `baseline` | `2634` | `696` | `252` | `70` | `40` | `48` | `0` / `0` |
| `+ 7.2A+B` | `2744` (`86.29%`) | `+30/-1 vs 6.2.1A` | `2659` | `663` | `248` | `46` | `20` | `30` | `0` / `0` |
| `+ 8.2A+B` (hand rules) | `2750` (`86.48%`) | `+8/-2 vs 7.2A+B` | `2670` (`+15/-4`) | `650` (`-16/+3`) | `240` | `41` | `20` (`+0/-0`) | `23` (`+0/-7`) | `0` / `0` |
| **`+ 9.2` (Full-Edit Learned)** | **`2755` (`86.64%`)** | **`+13/-2 vs 7.2A+B`** (`+43/-3 vs 6.2.1A`) | **`2674`** (`+12/-8 vs 8.2`) | **`643`** (`-15/+8 vs 8.2`) | **`239`** | **`41`** | **`20`** (`+0/-0 vs 8.2`) | **`23`** (`+0/-0 vs 8.2`) | **`0` / `0`** |

## 2. External Jamendo-20 Zero-Shot (`5,693` Matched Words, `0` Training Exposure)

| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Flagged Words | Interventions | Severe Words (>1s) | Severe Onsets (>1s) | Severe Releases (>1s) | Zero / <=5 Songs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (prod ctrl) | `4221` (`74.14%`) | `baseline` | `3895` | `1281` | `656` | `351` | `300` | `309` | `0` / `0` |
| `+ 7.2A+B` | `4231` (`74.32%`) | `+10/-0 vs 6.2.1A` | `3902` | `1271` | `656` | `348` | `296` | `307` | `0` / `0` |
| `+ 8.2A+B` (hand rules) | `4244` (`74.55%`) | `+14/-1 vs 7.2A+B` | `3912` (`+16/-6`) | `1253` (`-25/+7`) | `649` | `344` | `296` (`+0/-0`) | `303` (`+2/-6`) | `0` / `0` |
| **`+ 9.2` (Full-Edit Learned)** | **`4273` (`75.06%`)** | **`+43/-1 vs 7.2A+B`** (`+53/-1 vs 6.2.1A`) | **`3943`** (`+38/-7 vs 8.2`) | **`1218`** (`-44/+9 vs 8.2`) | **`642`** | **`344`** | **`296`** (`+0/-0 vs 8.2`) | **`303`** (`+0/-0 vs 8.2`) | **`0` / `0`** |

## 3. All 37 Songs Pooled (`8,873` Matched / `9,089` Ref Words)

| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Flagged Words | Interventions | Severe Words (>1s) | Severe Onsets (>1s) | Severe Releases (>1s) | Zero / <=5 Songs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (prod ctrl) | `6936` (`78.17%`) | `baseline` | `6529` | `1977` | `908` | `421` | `340` | `357` | `0` / `0` |
| `+ 7.2A+B` | `6975` (`78.61%`) | `+40/-1 vs 6.2.1A` | `6561` | `1934` | `904` | `394` | `316` | `337` | `0` / `0` |
| `+ 8.2A+B` (hand rules) | `6994` (`78.82%`) | `+22/-3 vs 7.2A+B` | `6582` (`+31/-10`) | `1903` (`-41/+10`) | `889` | `385` | `316` (`+0/-0`) | `326` (`+2/-13`) | `0` / `0` |
| **`+ 9.2` (Full-Edit Learned)** | **`7028` (`79.21%`)** | **`+56/-3 vs 7.2A+B`** (`+96/-4 vs 6.2.1A`) | **`6617`** (`+50/-15 vs 8.2`) | **`1861`** (`-59/+17 vs 8.2`) | **`881`** | **`385`** | **`316`** (`+0/-0 vs 8.2`) | **`326`** (`+0/-0 vs 8.2`) | **`0` / `0`** |

## 4. Legal-Path Two-Lane DP Candidate Oracle (`All 37 Songs`)

- **Unconstrained Independent Endpoints Zero-Edit Hits:** `8243` (`92.9%`)
- **Legal Two-Lane DP Recombined Endpoints Hits:** `8226` (`92.71%`)
- **Legal Two-Lane DP Intact Whole-Word Hits:** `8090` (`91.18%`)
- **Full-Transcript Legal Zero-Correction Songs:** `0 / 37`
