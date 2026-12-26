# Phase 11.2 — Symmetric Neural Boundary Scoring 37-Song `LOAO-13` + Zero-Touch `Jamendo-20` Ledger

## Governance, Zero-Touch `Jamendo-20` Discipline & Provenance (`AGENTS.md` §4)

- **Phase 11.2 Standalone Code SHA-256:** `80a7491ccecb672995b074c4f57eb0ce211802fc76e6208141cc2524f3dc06b7`
- **Phase 11.2 Transitive Code SHA-256:** `72a0373556998b031210a5b74e61bd730a715cf7a6d31c79277222246c565841`
- **Ledger Payload SHA-256:** `dbf086a17ff5b3d6526d9c1f0ae5502cda20b8b8de509fea7a2921479a55d132`
- **Promoted Subtraction-Gate Survivor:** `lever1_pair_no_int_nested` (`retrospective_8of8_passed_subtraction_gate_survivor`)
- **Default Config:** `{"alpha_sym_abs": 0.5, "enable_pairwise_margin": true, "enable_sym_abs_replacement": false, "tau_pair_e": 0.35, "tau_pair_s": 0.35, "use_interval_physics": false, "w_pair_e": 0.6, "w_pair_s": 0.6}`
- **Subtraction Gate Verdict:** `{"lever1_interval_physics": "SUBTRACTED_OPT_IN_ABLATION", "lever1_pair_no_int": "PROMOTED", "lever2_sym_abs_1d2d": "SUBTRACTED_FAILED_GATE"}`
- **Protected Boundaries:** `0` edits to all `10` `PHASE105_TRANSITIVE_CODE_FILES`, `4` `MIXED_PERFORMANCE_LATTICE_CODE_FILES`, `phase111_release_physics.py`, `evals/models/*.json`, sealed goldens, sealed `#18-#20`, or `/Users/aseo/deepcuts/*`. `$0.00` cloud spend.
- **Zero-Touch `Jamendo-20` Protocol:** `jamendolyrics_used_in_training = False`. All feature engineering, Lever 1 vs Lever 2 comparison, and inner-OOF operating-point selection ran strictly on `Int-17` ONLY; `Jamendo-20` ran ONCE at benchmark time with zero post-hoc tuning.

## 1. 37-Song (`Int-17` `LOAO-13` + Zero-Touch `Jamendo-20`) Scoreboard

| Arm | `Int-17` (`Pure`, `Δ10.5`) | `Int-17` `newSev` (`621a`/`10.5`) | `noStem` (`Int17`/`Jam20`) | `Jam-20` (`Δ10.5`) | `Jam-20` `newSev` (`621a`/`10.5`) | `Jam-20` Lines (`621a`) | `All-37` (`Δ10.5`) | Gate | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `6.2.1A` (Strictly Nested) | `689` (`473p`, `+120`) | `0+0` / `22+25` | `n/a` | `1281` (`+366`) | `0+0` / `15+17` | `+0/-0` | `1,970` (`+486`) | Control | Production pre-lattice control |
| `Phase 10.5` (`P0`) | `569` (`353p`, `+0`) | `0+0` / `0+0` | `568` / `933` | `915` (`+0`) | `0+2` / `0+0` | `+100/-3` | `1,484` (`+0`) | Control | Active neural MBR baseline (`1,484`) |
| **`Lever 1: M_pair (no_int, nested)`** | **`568` (`352p`, `-1`)** | **`0+0` / `0+0`** | **`566` / `906`** | **`899` (`-16`)** | **`0+2` / `0+0`** | **`+104/-2`** | **`1,467` (`-17`)** | **`8/8`** | Strict 3-fold inner-OOF selection, no interval physics |
| `Lever 1: M_pair (no_int, locked)` | `559` (`343p`, `-10`) | `0+0` / `0+0` | `558` / `906` | `899` (`-16`) | `0+2` / `0+0` | `+104/-2` | `1,458` (`-26`) | `8/8` | Locked `all_int17` inner-OOF op, no interval physics |
| `Lever 1: M_pair (int, nested)` | `571` (`355p`, `+2`) | `0+0` / `0+0` | `565` / `933` | `915` (`+0`) | `0+2` / `0+0` | `+100/-3` | `1,486` (`+2`) | `6/8` | Strict 3-fold inner-OOF selection, with interval physics |
| `Lever 1: M_pair (int, SE_eq)` | `560` (`344p`, `-9`) | `0+0` / `0+0` | `559` / `913` | `899` (`-16`) | `0+2` / `0+0` | `+105/-3` | `1,459` (`-25`) | `8/8` | Fixed symmetric `SE_eq` ablation with interval physics |
| `Lever 2: M_sym_abs (1D->2D)` | `562` (`346p`, `-7`) | `0+0` / `0+1` | `552` / `879` | `890` (`-25`) | `0+1` / `0+0` | `+106/-3` | `1,452` (`-32`) | `7/8` | Base-blind `abs_head` `p_good` replacement (`0` decoder hyperparams) |
| `Lever 1 (no_int, nested) + Lever 2` | `566` (`350p`, `-3`) | `0+0` / `0+1` | `554` / `874` | `875` (`-40`) | `0+1` / `0+0` | `+110/-4` | `1,441` (`-43`) | `5/8` | Combined nested `M_pair (no_int)` + `M_sym_abs (1D->2D)` |
| `Lever 1 (no_int, locked) + Lever 2` | `559` (`343p`, `-10`) | `0+0` / `0+1` | `551` / `874` | `875` (`-40`) | `0+1` / `0+0` | `+110/-4` | `1,434` (`-50`) | `5/8` | Combined locked `M_pair (no_int)` + `M_sym_abs (1D->2D)` |
| `Lever 1 (int, SE_eq) + Lever 2` | `559` (`343p`, `-10`) | `0+0` / `0+1` | `549` / `875` | `875` (`-40`) | `0+1` / `0+0` | `+111/-4` | `1,434` (`-50`) | `6/8` | Combined `M_pair (int)` + `M_sym_abs (1D->2D)` ablation |
| **`Phase 11.2 (Promoted) + Phase 11.1 Pillar B`** | **`565` (`349p`, `-4`)** | **`0+0` / `0+0`** | `n/a` | **`896` (`-19`)** | **`0+2` / `0+0`** | **`+106/-2`** | **`1,461` (`-23`)** | Composed | Orthogonal composition with Phase 11.1 Voiced-Sustain Protector |

## 2. North Star Song-Level Distribution & Wins/Losses (`Promoted`: `lever1_pair_no_int_nested`)

- **All-37 (`W/T/L` vs `10.5` = `[9, 25, 3]`):** `0-corr=0`, `matched-zero=1`, `<=2=0`, `<=5=0`, `6-10=5`, `11+=32`
- **Int-17 (`W/T/L` vs `10.5` = `[2, 13, 2]`):** `0-corr=0`, `matched-zero=1`, `<=2=0`, `<=5=0`, `6-10=2`, `11+=15`
- **Jam-20 (`W/T/L` vs `10.5` = `[7, 12, 1]`):** `0-corr=0`, `matched-zero=0`, `<=2=0`, `<=5=0`, `6-10=3`, `11+=17`

## 3. All 6 Mandatory Verification Certificates (`37 / 37` Songs)

1. **Cert 1 (`±12 dB` + Arbitrary `float32` Stale-Floor & Sync `±12 dB` Stem-Gain Invariance, `37` songs):** Phase 11.2 stale-floor exact `float64` `max_feat_diff = 0.000206`, `float32` `±12 dB` `max_feat_diff = 0.000727` (arbitrary `(-7.35, +3.37 dB)` `= 0.000727`), `max_decoded_diff_fixed_p105 = 0.000000s`, end-to-end sync `±12 dB` `max_decoded_diff = 0.000000s` (`PASS = True`). *Note:* upstream frozen `Phase 10.5` `x_abs`/`x_rel` drifts under unshifted stale `breath_floor_db` while Phase 11.2 features/heads have `0.000000s` decoded drift.
2. **Cert 2 (Symmetric + Asymmetric Editorial / Parens / Quotes / `role` / `ROUTE` / `singer` Invariance, `37` songs):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS = True`)
3. **Cert 3 (`(0, 0)` Explicit-Lane Overlap Non-Enlargement + `preflight.py` + `RuntimeWarning=error`, `37` songs):** `overlap_enlargements = 0`, `preflight_fail_songs = 0`, `max_const_dev = 7.390e-13` (`PASS = True`)
4. **Cert 4 (Synthetic `noStem` All-37 Stress Audit, Promoted Arm vs `P10.5 noStem`):** `Int-17 = 566` (`350p`, `newSev = [0, 0]`, vs `P10.5 = 568`), `Jam-20 = 906` (`newSev = [0, 3]` / `[0, 1]`, vs `P10.5 = 933`), `All-37 = 1,472` (vs `P10.5 = 1,501`, `PASS = True`)
5. **Cert 5 (End-to-End Held-Out Artist `sweet trip` `+1.210s` Perturbation Zero-Leakage + Positive Train Control):** `heldout_nested_diff = 0.000000s`, `heldout_active_diff = 0.000000s`, `positive_train_ctrl = 0.400000s` (`prob_diff = 0.9642`, `PASS = True`)
6. **Cert 6 (Base-Blindness Contract, `37` songs):** `max_x_sym_diff = 0.000000` (`PASS = True`)

## 4. Bonus Zero-Tuning Check — *Alvvays — Bored in Bristol (Mixed Lattice)*

- **Total Word Edits vs `Phase 10.5`:** `5`, `non_enlarging_ok = True`, `preflight_fail_codes = []`

| Line | Word | Before (`Phase 10.5`) | After (`Phase 11.2`) | Delta (`start / end`) |
| :---: | :---: | :---: | :---: | :---: |
| `P2` | `ride` | `23.440-25.520s` | `23.440-25.520s` | `+0.000s / +0.000s` |
| `P3` | `playing` | `28.080-31.280s` | `28.080-31.280s` | `+0.000s / +0.000s` |
| `P4` | `alright` | `35.620-37.580s` | `35.620-37.580s` | `+0.000s / +0.000s` |
| `P5` | `waiting` | `45.420-47.720s` | `45.420-47.720s` | `+0.000s / +0.000s` |
