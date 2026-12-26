# Phase 11.3 — Clean-Room `Lever 2` (`M_sym_abs` `1D->2D` Multi-Partner CTC DP Fix) + De-Coupled `M_pair` + `Phase 11.1 Pillar B` Ledger

## Governance, Zero-Touch `Jamendo-20` Discipline & Provenance (`AGENTS.md` §4)

- **Phase 11.3 Standalone Code SHA-256:** `4c6e3db66fcddea17e4b0f664afed86dddc2d779f8bdc57ead1f6955311f0428`
- **Phase 11.3 Transitive Code SHA-256:** `0ba7fb4d358c8da9b787a7fcf888287d147a3c52c558f5ec0a7ba5666f22d1c0`
- **Ledger Payload SHA-256:** `c7949cec4cd4ca15c67bc55b9e5371f256b00a987f4f7095b6ad62cdac1e36e3`
- **Promoted Subtraction-Gate Survivor:** `p113_dpfix_pb` (`retrospective_8of8_passed_subtraction_gate_survivor`)
- **Default Config:** `{"alpha_sym_abs": 0.5, "enable_abandoned_sustain_feat": false, "enable_pairwise_margin": false, "enable_pillar_b": true, "enable_sym_backbone": true, "tau_pair_e": 0.35, "tau_pair_s": 0.35, "use_interval_physics": false, "w_pair_e": 0.0, "w_pair_s": 0.0}`
- **Subtraction Gate Verdict:** `{"abandoned_sustain_feat": "SUBTRACTED_OPT_IN_ABLATION", "decoupled_mpair_int": "SUBTRACTED_OPT_IN_ABLATION", "decoupled_mpair_no_int": "SUBTRACTED_OPT_IN_ABLATION", "lever2_dpfix_1d2d": "PROMOTED", "phase111_pillar_b_composition": "PROMOTED"}`
- **Protected Boundaries:** `0` edits to all `10` `PHASE105_TRANSITIVE_CODE_FILES`, `4` `MIXED_PERFORMANCE_LATTICE_CODE_FILES`, `phase111_release_physics.py`, `phase112_symmetric_boundary_scoring.py`, `evals/models/*.json`, sealed goldens, sealed `#18-#20`, or `/Users/aseo/deepcuts/*`. `$0.00` cloud spend.
- **Zero-Touch `Jamendo-20` Protocol:** `jamendolyrics_used_in_training = False`. All feature verification (`dpFix`, `abSust`), inner-OOF calibration, and model freezing ran strictly on `Int-17` ONLY; `Jamendo-20` ran ONCE inside `--write` with zero post-hoc tuning.

### Promotion Governance & `all_int17` Inner-OOF Selection Transparency

- **Summary:** Under strict zero-leakage inner-OOF 2D cross-fitting (`tr_oof_l2`), neither nested `M_pair` arm strictly beat `p113_dpfix_pb` on both `Int-17` and `All-37` with `8/8` gate clearance (`all_int17` selected `no_int=ABSTAIN`, `int=ABSTAIN`; active outer folds `no_int={'dean blunt & elias rønnenfelt': 'SE_w20', 'faye wong': 'SE_w35', 'lcd soundsystem': 'SE_w20'}`, `int={'alvvays': 'SE_w20'}`). Step 2 of the pre-registered Priority Ladder therefore promoted zero-new-hyperparam `p113_dpfix_pb` (`L2_v1_dpFix_a50 + Phase 11.1 Pillar B`), cleanly subtracting `M_pair`.
- **Deployed `Default Config` Equivalent to Zero-Hyperparam `p113_dpfix_pb`:** `True`
- **`all_int17` Inner-OOF Grid (`M_pair no_int` -> `ABSTAIN`):** `ABSTAIN` (cw=591, sev=0, lb=23 (lb_exc=0)), `SE_w20` (cw=589, sev=0, lb=24 (lb_exc=1)), `SE_w35` (cw=587, sev=0, lb=26 (lb_exc=3)), `SE_w50` (cw=586, sev=2, lb=26 (lb_exc=3))
- **`all_int17` Inner-OOF Grid (`M_pair int` -> `ABSTAIN`):** `ABSTAIN` (cw=591, sev=0, lb=23 (lb_exc=0)), `SE_w20` (cw=589, sev=2, lb=25 (lb_exc=2)), `SE_w35` (cw=589, sev=2, lb=26 (lb_exc=3)), `SE_w50` (cw=584, sev=2, lb=27 (lb_exc=4))
- **Active Non-`ABSTAIN` Outer LOAO-13 Folds:** `no_int = {"dean blunt & elias r\u00f8nnenfelt": "SE_w20", "faye wong": "SE_w35", "lcd soundsystem": "SE_w20"}`, `int = {"alvvays": "SE_w20"}`
- **Outer Delta of Selected Arm vs `p113_dpfix_pb`:** `Int-17 = +0`, `Jam-20 = +0`, `All-37 = +0` (`int17_changed_songs = {}`, `jam20_changed_songs = {}`)

## 1. 37-Song (`Int-17` `LOAO-13` + Zero-Touch `Jamendo-20`) Scoreboard

| Arm | `Int-17` (`Pure`, `Δ10.5`) | `Int-17` `newSev` (`621a`/`10.5`) | `Int-17` Lines (`621a`) | `noStem` (`Int17`/`Jam20`) | `Jam-20` (`Δ10.5`) | `Jam-20` `newSev` (`621a`/`10.5`) | `Jam-20` Lines (`621a`) | `All-37` (`Δ10.5`) | Gate | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `6.2.1A` (Strictly Nested) | `689` (`473p`, `+120`) | `0+0` / `22+25` | `+0/-0` | `n/a` | `1281` (`+366`) | `0+0` / `15+17` | `+0/-0` | `1,970` (`+486`) | Reference | Production pre-lattice control |
| `Phase 10.5` (`P0`) | `569` (`353p`, `+0`) | `0+0` / `0+0` | `+37/-27` | `568` / `933` | `915` (`+0`) | `0+2` / `0+0` | `+100/-3` | `1,484` (`+0`) | Reference | Active neural MBR baseline (`1,484`) |
| `Phase 11.1 Pillar B` | `566` (`350p`, `-3`) | `0+0` / `0+0` | `+40/-27` | `564` / `932` | `912` (`-3`) | `0+2` / `0+0` | `+102/-3` | `1,478` (`-6`) | Reference | P10.5 + Voiced-Sustain Protector (`1,478`) |
| `Phase 11.2 Promoted` | `568` (`352p`, `-1`) | `0+0` / `0+0` | `+38/-28` | `566` / `906` | `899` (`-16`) | `0+2` / `0+0` | `+104/-2` | `1,467` (`-17`) | Reference | Lever 1 `M_pair (no_int, nested)` (`1,467`) |
| `Phase 11.2 + Phase 11.1 Pillar B` | `565` (`349p`, `-4`) | `0+0` / `0+0` | `+41/-28` | `562` / `905` | `896` (`-19`) | `0+2` / `0+0` | `+106/-2` | `1,461` (`-23`) | Reference | Previous frontier to beat (`< 1,461`) |
| `p113_dpfix_standalone` | `559` (`343p`, `-10`) | `0+0` / `0+1` | `+35/-24` | `553` / `887` | `895` (`-20`) | `0+1` / `0+0` | `+102/-3` | `1,454` (`-30`) | `5/8` | `L2_v1_dpFix_a50` standalone (without Pillar B) |
| `p113_dpfix_nested_noint_standalone` | `561` (`345p`, `-8`) | `0+0` / `0+1` | `+35/-24` | `553` / `887` | `895` (`-20`) | `0+1` / `0+0` | `+102/-3` | `1,456` (`-28`) | `5/8` | `L2_v1_dpFix_a50 + Nested M_pair(no_int)` (without PB) |
| `p113_dpfix_nested_int_standalone` | `559` (`343p`, `-10`) | `0+0` / `0+1` | `+35/-24` | `553` / `887` | `895` (`-20`) | `0+1` / `0+0` | `+102/-3` | `1,454` (`-30`) | `5/8` | `L2_v1_dpFix_a50 + Nested M_pair(int)` (without PB) |
| `p113_dpfix_absust_a35_standalone` | `562` (`346p`, `-7`) | `0+0` / `0+0` | `+38/-26` | `562` / `894` | `893` (`-22`) | `0+2` / `0+0` | `+103/-2` | `1,455` (`-29`) | `6/8` | Backup `+1` `abSust` arm (`alpha=0.35`, without PB) |
| **`p113_dpfix_pb`** | **`556` (`340p`, `-13`)** | **`0+0` / `0+0`** | **`+38/-24`** | **`549` / `886`** | **`892` (`-23`)** | **`0+1` / `0+0`** | **`+104/-3`** | **`1,448` (`-36`)** | **`8/8`** | `L2_v1_dpFix_a50 + Phase 11.1 Pillar B` (`+0` dims/hyperparams) |
| `p113_dpfix_nested_noint_pb` | `558` (`342p`, `-11`) | `0+0` / `0+0` | `+38/-24` | `549` / `886` | `892` (`-23`) | `0+1` / `0+0` | `+104/-3` | `1,450` (`-34`) | `8/8` | `L2_v1_dpFix_a50 + Nested M_pair(no_int) + Pillar B` |
| `p113_dpfix_nested_int_pb` | `556` (`340p`, `-13`) | `0+0` / `0+0` | `+38/-24` | `549` / `886` | `892` (`-23`) | `0+1` / `0+0` | `+104/-3` | `1,448` (`-36`) | `8/8` | `L2_v1_dpFix_a50 + Nested M_pair(int) + Pillar B` |
| `p113_dpfix_absust_a35_pb` | `559` (`343p`, `-10`) | `0+0` / `0+0` | `+41/-26` | `558` / `893` | `890` (`-25`) | `0+2` / `0+0` | `+105/-2` | `1,449` (`-35`) | `8/8` | `L2_v1_dpFix_abSust_a35 + Phase 11.1 Pillar B` |
| `p113_dpfix_fixed_int_w35_pb` *(Ablation)* | `556` (`340p`, `-13`) | `0+0` / `0+0` | `+41/-26` | `550` / `882` | `887` (`-28`) | `0+1` / `0+0` | `+105/-4` | `1,443` (`-41`) | `5/8` | Transparent fixed `int w=0.35` ablation (never promoted over nested) |

## 2. North Star Song-Level Distribution & Wins/Losses (`Selected`: `p113_dpfix_pb`)

- **All-37 (`W/T/L` vs `10.5` = `[18, 15, 4]`):** `0-corr=0`, `matched-zero=1`, `<=2=0`, `<=5=0`, `6-10=7`, `11+=30`
- **Int-17 (`W/T/L` vs `10.5` = `[7, 8, 2]`):** `0-corr=0`, `matched-zero=1`, `<=2=0`, `<=5=0`, `6-10=4`, `11+=13`
- **Jam-20 (`W/T/L` vs `10.5` = `[11, 7, 2]`):** `0-corr=0`, `matched-zero=0`, `<=2=0`, `<=5=0`, `6-10=3`, `11+=17`

## 3. All 6 Mandatory Verification Certificates (`37 / 37` Songs)

1. **Cert 1 (`±12 dB` + Arbitrary `(-7.35, +3.37 dB)` Stale-Floor [Opp-Sign + Same-Sign + `noStem`] & Sync `±12 dB`, `37` songs):** `feat64 = 0.000206`, `feat32_12 = 0.000667`, `feat32_arb = 0.000667`, `max_decoded_diff = 0.000000s`, `sync_e2e_max_decoded_diff = 0.000000s` (`PASS = True`)
2. **Cert 2 (Symmetric + Asymmetric `lines`-Only Editorial / Parens / Quotes / `role` / `ROUTE` / `singer` Invariance, `37` songs):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS = True`)
3. **Cert 3 (`(0, 0)` Explicit-Lane Overlap Non-Enlargement + `preflight.py` + `RuntimeWarning=error`, `37` songs):** `overlap_enlargements = 0`, `preflight_fail_songs = 0`, `max_const_dev = 5.400e-13` (`PASS = True`)
4. **Cert 4 (Synthetic `noStem` All-37 Stress Audit, `p113_dpfix_pb` vs `P10.5 noStem`):** `Int-17 = 549` (`333p`, `newSev 621a/10.5 = [0, 0]/[0, 0]`, vs `P10.5 = 568`), `Jam-20 = 886` (`newSev 621a/10.5/P10.5ns = [0, 1]/[0, 0]/[0, 1]`, vs `P10.5 = 933`), `All-37 = 1,435` (vs `P10.5 = 1,501`, `PASS = True`)
5. **Cert 5 (End-to-End Held-Out Artist Perturbation `+1.210s` Zero-Leakage + Positive Train Control):** `sweet trip` (`op=ABSTAIN`): `ho_diff=0.000000s`, `ho_prob=0.000000`, `pos_ctrl=0.760000s` (`prob=0.4999`); `ear` (`op=ABSTAIN`): `ho_diff=0.000000s`, `ho_prob=0.000000`, `pos_ctrl=0.260000s` (`prob=0.4999`) (`PASS = True`) — Certifies active L2_v1_dpFix (1D->2D) backbone + Pillar B on ['sweet trip', 'ear'] (M_pair subtracted; no nested M_pair layer enabled).
6. **Cert 6 (Base-Blindness Contract, `37` songs, `dpFix` + `abSust`):** `max_x_sym_diff = 0.000000` (`PASS = True`)

## 4. Bonus Zero-Tuning Check — *Alvvays — Bored in Bristol (Mixed Lattice)*

- **Total Word Edits vs `Phase 10.5`:** `14` (`pillar_b_edits = 0`), `non_enlarging_ok = True`, `preflight_fail_codes = []`

| Line | Word | Before (`Phase 10.5`) | After (`Phase 11.3`) | Delta (`start / end`) |
| :---: | :---: | :---: | :---: | :---: |
| `P2` | `ride` | `23.440-25.520s` | `23.440-25.520s` | `+0.000s / +0.000s` |
| `P3` | `playing` | `28.080-31.280s` | `28.080-31.280s` | `+0.000s / +0.000s` |
| `P4` | `alright` | `35.620-37.580s` | `35.620-37.380s` | `+0.000s / -0.200s` |
| `P5` | `waiting` | `45.420-47.780s` | `45.420-47.780s` | `+0.000s / +0.000s` |
