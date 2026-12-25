# Phase 11.1 — Symmetric Release Physics Engine (`Pillar A + Pillar B`) 37-Song `LOAO-13` Ledger

## Governance, Zero-Touch `Jamendo-20` Discipline & Provenance (`AGENTS.md` §4)

- **Phase 11.1 Standalone Code SHA-256:** `88901a3a25688b73d312795ee3a243950649e32dacb60a6cd3bc4bda06763607`
- **Ledger Payload SHA-256:** `bf190720f2c2f165744ff852d0f1c547f4aab176a07b0cb5b3840a301051d94f`
- **Protected Boundaries:** `0` edits to all `10` SHA-locked `PHASE105_TRANSITIVE_CODE_FILES`, `4` `MIXED_PERFORMANCE_LATTICE_CODE_FILES`, `evals/models/*.json`, sealed goldens, sealed `#18-#20`, or `/Users/aseo/deepcuts/*`. `$0.00` Modal / cloud spend.
- **Zero-Touch `Jamendo-20` Protocol:** All physical feature selection and nested `LOAO-13` operating-point selection (`13` artist folds) ran strictly on `Int-17` ONLY (`all_int17` selected: `A_bal` + `B_cons`). `Jamendo-20` (`20` unseen songs) and *Alvvays — Bored in Bristol* were evaluated strictly zero-touch out-of-sample.

## 1. 37-Song (`Int-17` `LOAO-13` + Zero-Touch `Jamendo-20`) Ablation & Placement Scoreboard

| Arm | `Int-17` (`Pure`, `Δ10.5`) | `Int-17` `newSev` (`vs 6.2.1A` / `10.5`) | `Int-17` Lines (`vs 10.5`) | `Jam-20` (`Δ10.5`) | `Jam-20` `newSev` (`vs 6.2.1A` / `10.5`) | `Jam-20` Lines (`vs 6.2.1A` / `10.5`) | `All-37` (`Δ10.5`) | `0-corr/m0` (`<=2`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `6.2.1A` (Strictly Nested) | `689` (`473p`, `+120`) | `0+0` / `22+25` | `+27/-37` | `1281` (`+366`) | `0+0` / `15+17` | `+0/-0` (`+3/-100`) | `1,970` (`+486`) | `0/0` (`0`) | Production pre-lattice control |
| `Phase 10.5` (`P0`) | `569` (`353p`, `+0`) | `0+0` / `0+0` | `+0/-0` | `915` (`+0`) | `0+2` / `0+0` | `+100/-3` (`+0/-0`) | `1,484` (`+0`) | `0/1` (`0`) | Active default neural MBR control |
| `+ Pillar A only` (`LOAO-13`) | `564` (`348p`, `-5`) | `0+0` / `0+0` | `+2/-0` | `911` (`-4`) | `0+3` / `0+1` | `+104/-4` (`+4/-1`) | `1,475` (`-9`) | `0/1` (`0`) | Dead-Silence Gap-Stuff Trimmer only |
| `+ Pillar B only` (`LOAO-13`) | `566` (`350p`, `-3`) | `0+0` / `0+0` | `+3/-0` | `912` (`-3`) | `0+2` / `0+0` | `+102/-3` (`+2/-0`) | `1,478` (`-6`) | `0/1` (`0`) | Voiced-Sustain Protector/Extender only |
| **`+ Pillar A + B Combined` (`LOAO-13`, Post-10.5)** | **`561` (`345p`, `-8`)** | **`0+0` / `0+0`** | **`+5/-0`** | **`908` (`-7`)** | **`0+3` / `0+1`** | **`+106/-4` (`+6/-1`)** | **`1,469` (`-15`)** | **`0/1` (`0`)** | Strict nested 13-fold `Int-17` + zero-touch `Jam-20` |
| `+ Pillar A + B Combined` (Locked `all_int17`, Post-10.5) | `560` (`344p`, `-9`) | `0+0` / `0+0` | `+5/-0` | `908` (`-7`) | `0+3` / `0+1` | `+106/-4` (`+6/-1`) | `1,468` (`-16`) | `0/1` (`0`) | Default config (`A_bal` + `B_cons`) |
| `Upstream Base-Clean + 10.5 + Post-10.5` (`A + B`) | `561` (`345p`, `-8`) | `0+0` / `0+0` | `+5/-0` | `910` (`-5`) | `0+3` / `0+1` | `+106/-4` (`+6/-1`) | `1,471` (`-13`) | `0/1` (`0`) | Placement ablation: cleaning `base` upstream of frozen `10.5` |

## 2. Mandatory Red-Team & Structural Verification Certificates (`37 / 37` Songs)

1. **`+/-12 dB` Stale-Floor `float32` Stem-Gain Invariance (`37` songs, unshifted stale floors + opposite-sign lead/back shifts):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS = True`)
2. **Editorial Punctuation / Parens / Quotes / `role` / `ROUTE` / `singer` Invariance (`37` songs):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS = True`)
3. **`(0, 0)` Explicit-Lane Overlap Non-Enlargement + `preflight.py` Structural Audit + `RuntimeWarning=error` (`37` songs):** `overlap_enlargements = 0`, `preflight_fail_songs = 0`, `PASS = True`
4. **Synthetic `noStem` Stress Audit (`17` `Int-17` songs):** `Int-17 = 559` (`343p`, `-10` vs `10.5`), `newSev vs 6.2.1A = [0, 0]`, `newSev vs 10.5 = [0, 0]`, `maxReg = +0`
5. **End-to-End Held-Out Artist (`sweet trip`) `+1.210s` Perturbation Zero-Leakage Check:** `heldout_diff = 0.000000s`, `PASS = True`

## 3. Bonus Zero-Tuning Out-of-Sample Check — *Alvvays — Bored in Bristol (Mixed Lattice)*

- **Total Edits:** `0` (`Pillar A = 0`, `Pillar B = 0`), `non_enlarging_ok = True`, `preflight_fail_codes = []`

| Line | Word | Start | Before (`Phase 10.5`) | After (`Phase 11.1`) | Delta | Pillar & Trigger |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `P2` | `ride` | `23.440s` | `25.520s` | **`25.520s`** | `+0.000s` | `unchanged` (`unchanged`) |
| `P3` | `playing` | `28.080s` | `31.280s` | **`31.280s`** | `+0.000s` | `unchanged` (`unchanged`) |
| `P4` | `alright` | `35.620s` | `37.580s` | **`37.580s`** | `+0.000s` | `unchanged` (`unchanged`) |
| `P5` | `waiting` | `45.420s` | `47.780s` | **`47.780s`** | `+0.000s` | `unchanged` (`unchanged`) |

## 4. Honest Subtraction-Gate & Placement Accounting (`AGENTS.md` §4)

- **Pillar B (`Voiced-Sustain Protector/Extender`, `B_cons`, 13/13 unanimous `LOAO-13`):** `Int-17 = 566` (`-3`), `Jam-20 = 912` (`-3`), `All-37 = 1,478` (`-6`), `Jam-20 newSev = 0+2` vs `6.2.1A` (`0+0` vs `10.5`), `+5/-0` lines across all 37 songs (`0` broken lines), `rem1s = 2`. Strict `<= 0+2` `Jam-20` safety ceiling: **`PASS`**.
- **Pillar A (`Dead-Silence Gap-Stuff Trimmer`, `A_bal`, 12/13 `LOAO-13`):** `Int-17 = 564` (`-5`, `0+0` newSev, `+2/-0` lines), `Jam-20 = 911` (`-4`, `+4/-1` lines vs `10.5`), `All-37 = 1,475` (`-9`), **HOWEVER** zero-touch `Jam-20 newSev = 0+3` vs `6.2.1A` (`0+1` vs `10.5`). Strict `<= 0+2` `Jam-20` safety ceiling: **`FAIL (0+1 Jam-20 severe release)`**. In strict compliance with Zero-Touch `Jamendo-20`, Pillar A was NOT tuned on `Jamendo-20`; under the Subtraction Gate, `enable_pillar_a=False, enable_pillar_b=True` is the strictly zero-regression production candidate.
- **Placement Ablation (`Post-10.5` vs `Upstream Base-Clean + 10.5 + Post-10.5`):** `Post-10.5` only (`All-37 = 1,469`, `-15`) strictly dominates `Upstream + 10.5 + Post-10.5` (`All-37 = 1,471`, `-13`) because mutating `base` upstream shifts frozen `Phase 10.5` candidate features out of distribution.
