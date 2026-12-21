# Phase 9.0–9.1 — 4-Ceiling Diagnostic, Singing-CTC Viterbi (`9.1A`), & `LOAO-13` Learned Conformal Refiner (`9.1B`)

- **Git HEAD at run:** `d1a7a65` · **GPU calls:** `0` · **Read-only guard:** `True` · **Jamendo training:** `False` · **Batch `#18–#20` untouched:** `True`
- **Frozen Refiner Bundle SHA-256:** `59b13883d5b83316e9b6b4df746119d77e98fc9d2a393f3b6d8b46f36f3440d1` · **Production Default Preserved:** `AlignConfig.use_phase91_learned_refiner = False` (`6.2.1A` remains default pending unseen Batch `#18–#20`)

## 1. Internal-17 Strict Out-of-Fold `LOAO-13` (`3,180` Matched / `3,396` Ref Words)

| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Both @100ms | Words Needing Correction | Interventions | Severe Onsets (>1s) | Severe Releases (>1s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (prod ctrl) | `2715` (`85.38%`) | `baseline` | `2634` | `2440` | `696` | `252` | `40` | `48` |
| `+ 7.2A+B` | `2744` (`86.29%`) | `+30/-1 vs 6.2.1A` | `2659` | `2465` | `663` | `248` | `20` (`+0/-20`) | `30` (`+0/-18`) |
| `+ 8.2A+B` (hand rules) | `2750` (`86.48%`) | `+8/-2 vs 7.2A+B` | `2670` (`+15/-4`) | `2477` | `650` (`-16/+3`) | `240` | `20` (`+0/-0`) | `23` (`+0/-7`) |
| **`+ 9.1` (LOAO-13 Learned)** | **`2762` (`86.86%`)** | **`+26/-8 vs 7.2A+B`** (`+56/-9 vs 6.2.1A`) | **`2668`** (`+23/-14`) | **`2479`** | **`636`** (`-36/+9`) | **`241`** | **`19`** (`+0/-1`) | **`26`** (`+1/-5`) |

## 2. External Jamendo-20 Zero-Shot Out-of-Domain (`5,693` Matched Words, `0` Training Exposure)

| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Both @100ms | Words Needing Correction | Interventions | Severe Onsets (>1s) | Severe Releases (>1s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (prod ctrl) | `4221` (`74.14%`) | `baseline` | `3895` | `3282` | `1281` | `656` | `300` | `309` |
| `+ 7.2A+B` | `4231` (`74.32%`) | `+10/-0 vs 6.2.1A` | `3902` | `3287` | `1271` | `656` | `296` (`+0/-4`) | `307` (`+0/-2`) |
| `+ 8.2A+B` (hand rules) | `4244` (`74.55%`) | `+14/-1 vs 7.2A+B` | `3912` (`+16/-6`) | `3298` | `1253` (`-25/+7`) | `649` | `296` (`+0/-0`) | `303` (`+2/-6`) |
| **`+ 9.1` (LOAO-13 Learned)** | **`4338` (`76.2%`)** | **`+109/-2 vs 7.2A+B`** (`+119/-2 vs 6.2.1A`) | **`3995`** (`+101/-8`) | **`3388`** | **`1145`** (`-131/+5`) | **`632`** | **`300`** (`+5/-1`) | **`308`** (`+3/-2`) |

## 3. All 37 Songs Pooled (`17` Internal `LOAO-13` OOF + `20` External Jamendo Zero-Shot = `8,873` Matched Words)

| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Both @100ms | Words Needing Correction | Interventions | Severe Onsets (>1s) | Severe Releases (>1s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.2.1A` (prod ctrl) | `6936` (`78.17%`) | `baseline` | `6529` | `5722` | `1977` | `908` | `340` | `357` |
| `+ 7.2A+B` | `6975` (`78.61%`) | `+40/-1 vs 6.2.1A` | `6561` | `5752` | `1934` | `904` | `316` (`+0/-24`) | `337` (`+0/-20`) |
| `+ 8.2A+B` (hand rules) | `6994` (`78.82%`) | `+22/-3 vs 7.2A+B` | `6582` (`+31/-10`) | `5775` | `1903` (`-41/+10`) | `889` | `316` (`+0/-0`) | `326` (`+2/-13`) |
| **`+ 9.1` (LOAO-13 Learned)** | **`7100` (`80.02%`)** | **`+135/-10 vs 7.2A+B`** (`+175/-11 vs 6.2.1A`) | **`6663`** (`+124/-22`) | **`5867`** | **`1781`** (`-167/+14`) | **`873`** | **`319`** (`+5/-2`) | **`334`** (`+4/-7`) |

## 4. Candidate Generation Oracle Lift (`Phase 9.1A` Singing-CTC+Pitch Viterbi across `8,873` Words)

- **Oracle `@100ms` Onsets:** `7994` (`90.09%`) → **`8235` (`92.81%`)**
- **Oracle `@100ms` Releases:** `7578` (`85.41%`) → **`7884` (`88.85%`)**
- **Oracle Zero-Edit Words:** `8080` (`91.06%`) → **`8293` (`93.46%`)**
