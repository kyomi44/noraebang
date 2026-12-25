# Phase 10.5 — Zero-Encoder (`c == 0`) Heuristic Prior & Multiplicity Damping + 66-Arm Modal Cloud Ledger

## Governance, `8 / 8` Retrospective Gate Qualification & Prospective Blind-Freeze Status

- **Retrospective Promotion Gate Verdict:** **`8 / 8` pre-registered clauses PASSED** (`retrospective_8of8_passed = True`), eliminating Phase 10.3/10.4's sole remaining holdout line-break violation (`jam20_lines_broken_vs_621a: 4 -> 3 <= 3`) while simultaneously recovering `Int-17` LOAO-13 from Phase 10.4's `571` back to `569` (`353` pure, `-5` vs `P0`'s `574`, `0+0` newSev, `max_reg = +2 <= 2`, `noStem = 568 <= 569` [`0+0` newSev]).
- **Prospective Blind Governance (`AGENTS.md` §4):** **`promoted_to_frontier = False`** (`promotion_status = "retrospective_8of8_qualified_pending_prospective_batch_21_plus"`, `post_outer_oof_audit_ablation = True`, `requires_fresh_prospective_batch_21_plus = True`). `FRONTIER_PROSPECTIVE_ARM` stays `"p101_mbr_lattice"` (`Phase 10.1 R2`) and `Config().align` keeps `6.2.1A` default (`use_phase105_zero_encoder_damping = False`) until prospectively validated on fresh unseen tracks (`#21+`), where `("p105_zero_encoder_damping", "anchor_free_p105_zero_encoder_damping")` are sealed in every blind freeze.
- **Zero-Correction North Star Honest Accounting:** **`0 / 37` full zero-correction songs** (`1 / 17` pure matched-timing zero-correction song: *Alvvays - Lottery Noises* [`0` pure]; `3` pure `R3-FN` errors on *Belle & Sebastian - Sleep the Clock Around* [`0` `L0`-oracle pure]; lowest full-song error counts reach `7` on *Quentin Hannappe - Keep On*, `8` on *ear - The Most Dear and The Future* [`1` `R2a2` + `7` `R3-FN`], and `9` on *ear - Real Life* [`0` `L0`-oracle total; `9` `R3-FN`] and *Jason Miller - Crowdpleaser*).
- **Frozen Bundle:** `evals/models/phase105_zero_encoder_damping_frozen.json` (`bundle_sha256 = ace69f5cfaa51a8dd1c217cb033119a22ab94871a2a531830f55028302c643f2`)
- **Transitive Code SHA-256 (`10` modules):** `ecf2846e9dab9e3ba2dd251d31de0e42205c049041c8241d747bc140f0001fb6`
- **Selected `all_int17` Operating Point:** `r2_mbr25_p98cal` (`0/14` fold abstentions)

## 1. Raw Primary-Evidence 37-Song Failure-Regime Decomposition (Phase 10.4 `1,477` Baseline)

| Failure Regime | `Int-17` (`571`) | `Jam-20` (`906`) | `All-37` (`1,477`) | Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| `R1` Unmatched transcript parity | `216` | `0` | `216` | Upstream coverage/ad-lib parity ceiling |
| `R2a1` Coarse phrase/window miss (`> 800ms`) | `11` | `150` | `161` | Upstream island/window miss beyond local candidate horizon |
| `R2a2` Local candidate miss (`<= 800ms`) | `57` | `181` | `238` | Neither onset nor release proposal hits North-Star gate in `L0` |
| `R2b` Monotone / non-enlarging DP conflict | `4` | `25` | `29` | Individual endpoint exists in `L0` but conflicts with neighbor span bounds |
| `R3-FP` False-positive corruption (`6.2.1A` in-gate -> broken) | `50` (`26` lines) | `17` (`4` lines) | `67` | `15 / 67` (`22.4%`) jump to pure zero-encoder (`c == 0`) frame heuristics (`ac_atk`, `off`, `ac_drop13`, `ac_ctccut`, `ac_sust`) |
| `R3-FN` Within-lattice miss (`6.2.1A` out-of-gate, `L0` oracle fixes) | `233` (`153` stay) | `533` (`374` stay) | `766` | Dominated by `85%` `is_corrob=1` base-rate inertia (`Oracle L0`: `5 / 37` full zero songs, `5 / 17` matched-zero) |

## 2. Modal Cloud 66-Arm Factorial & Second-Pass Subtraction Scoreboard (`70` Cloud Containers)

| Arm | `all17` `op` | `all17` inOOF (`af`) | `Int-17` Words (Pure) | `Int-17` `noStem` | `Jam-20` Words (`newSev`, Lines) | `All-37` | Gate | Scientific Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `P0` (`Phase 10.1 R2`) | `r2_mbr25_aggr` | `596` (`121`) | `574` (`358`) | `569` (`0+0`) | `916` (`1+3`, `+98/-3`) | `1,490` | Frontier | Canonical prospective frontier |
| `Phase 10.3` (`D00_p103_ctrl`) | `r2_mbr25_bal` | `591` (`114`) | `569` (`353`) | `567` (`0+0`) | `912` (`0+2`, `+97/-4`) | `1,481` | `7 / 8` | Prior experimental challenger (`4 > 3` broken lines) |
| `Phase 10.4` (`D01_p104_ctrl`) | `r2_mbr25_p98cal` | `591` (`114`) | `571` (`355`) | `567` (`0+0`) | `906` (`0+2`, `+107/-4`) | `1,477` | `7 / 8` | Anchor-free seam coherence (`4 > 3` broken lines) |
| `HC1` (`exact_gate_harm` head retrain) | `r2_mbr25_mod` | `599` (`114`) | `575` (`359`) | `582` (`0+0`) | `907` (`1+3`, `+112/-7`) | `1,482` | `3 / 8` | **Falsified & subtracted:** removing `0.75*lim` buffer weakened near-boundary calibration & broke `noStem` (`582`) |
| `HC2` (`HC1 + 0.20 x_front` referee) | `r2_mbr25_aggr` | `598` (`118`) | `569` (`353`) | `572` (`0+0`) | `902` (`1+2`, `+118/-12`) | `1,471` | `4 / 8` | **Falsified & subtracted:** broke `is_corrob` inertia on `Jam-20` (`902`), but `noStem = 572`, `max_reg = +3`, and `12` broken lines |
| `A1a` (`exharm045`, `mm_beta_pen=1.25`) | `r2_mbr25_aggr` | `608` (`120`) | `596` (`380`) | `585` (`0+0`) | `949` (`0+2`, `+88/-5`) | `1,545` | `3 / 8` | **Falsified & subtracted:** `mm_beta_pen=1.25` over-damped valid multi-word phrase shifts |
| `A1_pure` (`exharm035`, `mm_beta_pen=0.5`) | `r2_mbr25_p98cal` | `600` (`116`) | `585` (`369`) | `577` (`0+0`) | `921` (`0+2`, `+99/-3`) | `1,506` | `4 / 8` | **Falsified & subtracted:** de-confounded `P_harm` hinge still blocks *Sleep the Clock Around* (`3 -> 7` pure) |
| `A2` (`corconf_tau` adaptive prior) | `r2_mbr25_bal` | `593` (`114`) | `572` (`356`) | `569` (`0+0`) | `908` (`0+2`, `+105/-4`) | `1,480` | `7 / 8` | **Subtracted:** strictly dominated on inner-OOF (`593 > 591`) and `Int-17` (`572 > 569`) |
| `A3a` (`c==0` cut-only, exempt `ac_sust`) | `r2_mbr25_p98cal` | `591` (`114`) | `570` (`354`) | `570` (`0+0`) | `913` (`0+2`, `+102/-3`) | `1,483` | `7 / 8` | **Ablation proof:** exempting `ac_sust` re-admits zero-encoder sustain-tail over-extension on `noStem` (`570 > 569`) |
| `A3d` (`all c==0`, `0.5x` mult, `pen=0.0`) | `r2_mbr25_bal` | `591` (`114`) | `571` (`355`) | `569` (`0+0`) | `900` (`0+2`, `+110/-5`) | `1,471` | `7 / 8` | **Ablation proof:** `0.5x` MBR mult alone reaches `900` `Jam-20`, but `0.035` prior is required to lock `-2` `Int-17` words & `<= 3` broken lines |
| **`Phase 10.5` (`A3_all_c0`: `0.5x` + `0.035`)** | **`r2_mbr25_p98cal`** | **`591` (`114`)** | **`569` (`353`)** | **`568` (`0+0`)** | **`915` (`0+2`, `+100/-3`)** | **`1,484`** | **`8 / 8`** | **Selected Phase 10.5 Challenger (`#1` blind `Int-17` rank & `8 / 8` gate pass):** `-5` `Int-17`, `-1` `noStem` (`568`), `-6` `All-37`, `0+2` `Jam-20` newSev, `3 <= 3` broken lines |
| `B1_strict_lowcor55` (anchored `>=2`-cl seam) | `r2_mbr25_bal` | `594` (`114`) | `567` (`351`) | `567` (`0+0`) | `900` (`0+2`, `+113/-5`) | `1,467` | `7 / 8` | **Subtracted Pareto discovery:** record-low aggregate `All-37 = 1,467` (`Int-17 = 567`, `max_reg = +1`), but `inOOF = 594` and `5 > 3` `Jam-20` broken lines |

## 3. All 6 Mandatory Red-Team Verification Certificates

1. **`+/-12 dB` `float32` Gain Invariance (`12` songs):** `max_decoded_timestamp_diff_s = 0.000000s`
2. **Editorial Punctuation / Parens / Quotes / `role` / `ROUTE` Invariance (`10` songs):** `max_decoded_timestamp_diff_s = 0.000000s`
3. **Synthetic `noStem` LOAO-13 Stress Audit (`17` songs):** `568` words (`<= 569`), `0+0` / `0+0` newSev
4. **End-to-End Held-Out Anchor-Free Artist (`sweet trip`, `seams_scored = 286`, `c0_damped = 446`) `+1.210s` Perturbation:** `heldout_diff = 0.000000s`, `positive_train_ctrl = 1.41s`
5. **`37`-Song `RuntimeWarning=error` + Explicit-Lane Overlap Non-Enlargement + Max-Marginal Constancy:** `0` overlap enlargements, `max_const_dev = 6.537e-13 < 1e-9`, `c0_damped_37songs = 10818`
6. **`20`-Song `Jamendo-20` Runtime-vs-Benchmark Parity:** `max_decoded_timestamp_diff_s = 0.000000s`
