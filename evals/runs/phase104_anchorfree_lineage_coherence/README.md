# Phase 10.4 — Anchor-Free Coherent Non-Base Lineage Seam Coupling & Cloud Factorial Falsification Ledger

## Governance, Honest `7/8` Promotion Gate Verdict & Prospective Blind-Freeze Status

- **Promotion Gate Verdict:** **`promoted_to_frontier = False`** (`promotion_status = "experimental_challenger_not_promoted"`, `failed_promotion_clause = "jam20_lines_broken_vs_621a (4 > 3)"`, `post_outer_oof_audit_ablation = True`, `requires_fresh_prospective_batch_21_plus = True`).
- **Frontier & Default Control Unchanged:** `FRONTIER_PROSPECTIVE_ARM` remains `"p101_mbr_lattice"` (`Phase 10.1 R2`), and `Config().align` keeps `6.2.1A` default (`use_phase104_lineage_coherence = False`).
- **Zero-Correction North Star Honest Accounting:** `0 / 37` songs reach `0` total corrections (`1 / 17` reaches `0` pure matched-timing corrections: *Alvvays - Lottery Noises*; lowest full-song error counts reach `7` on *Quentin Hannappe - Keep On*, `8` on *Jason Miller - Crowdpleaser* [`9 -> 8`], `8` on *ear - The Most Dear and The Future*, `9` on *ear - Real Life*, and `10` on *Explosive ear candy - Like The Sun* [`12 -> 10`]).
- **Opt-In Prospective Challenger Disposition (`AGENTS.md` §4):** Pure Anchor-Free Coherent Non-Base Lineage Seam Coupling (`eta_coh_nonbase = 0.14`, `coh_tol_ms = 25`, `0` extra neural parameters) improved external anchor-free generalization (`Jam-20: 916 -> 912 -> 906`, `newSev: 1+3 -> 0+2`, `+107 / -4` lines vs Phase 10.3's `+97 / -4`; `All-37: 1,490 -> 1,481 -> 1,477`; `inOOF: 596 -> 591` [`114` af]; `Int-17: 574 -> 571` [`355` pure, `0+0` newSev, `max_reg <= 2`]; `noStem: 569 -> 567` [`0+0` newSev]) and is sealed as `("p104_anchorfree_lineage_coherence", "anchor_free_p104_anchorfree_lineage_coherence")` for fresh prospective tracks (`#21+`).
- **Frozen Bundle:** `evals/models/phase104_anchorfree_lineage_coherence_frozen.json` (`bundle_sha256 = 0a3a9af93b319c86347d688464add9475bbe2ab59e74948d0b1f6c832dadf75c`)
- **Transitive Code SHA-256 (`9` modules):** `c6950768ed024830e7eccadd0cf4f6e68759e5e8cc1df7c607a76bc80f63c2b0`
- **Selected `all_int17` Operating Point:** `r2_mbr25_p98cal` (`0/14` fold abstentions)

## 1. Modal Cloud 51-Arm Factorial & Falsification Scoreboard

| Arm | `all17` `op` | `all17` inOOF (`af`) | `Int-17` Words (Pure) | `Int-17` `noStem` | `Jam-20` Words (`newSev`, Lines) | `All-37` | Gate | Scientific Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `P0` (`Phase 10.1 R2`) | `r2_mbr25_aggr` | `596` (`121`) | `574` (`358`) | `569` (`0+0`) | `916` (`1+3`, `+98/-3`) | `1,490` | Frontier | Canonical baseline |
| `Phase 10.3` (`H1_pure + H4_mm`) | `r2_mbr25_bal` | `591` (`114`) | `569` (`353`) | `567` (`0+0`) | `912` (`0+2`, `+97/-4`) | `1,481` | `7 / 8` | Prior experimental challenger |
| `H_gbdt` (`base_gbdt25 / 35 / 50`) | `r2_mbr25_aggr` | `595 / 599 / 605` | `575 / 575 / 581` | `572 / 579 / 580` | `927 / 934 / 943` | `1,502..1,524` | `3 / 8` | **Falsified & subtracted:** depth-3 smooth trees overfit artist quantiles on 12–16 train songs |
| `H_phys` (`phys_zmlp` signed col-62) | `r2_mbr25_safe` | `601` (`118`) | `576` (`360`) | `576` (`0+0`) | `923` (`0+2`, `+91/-3`) | `1,499` | `5 / 8` | **Falsified & subtracted:** cut `Jam-20` broken lines `4->3`, but signed col-62 shifted `op` `bal->safe` & degraded `noStem` |
| `H_line_v1` (`coh14` without `ca` dedup) | `r2_mbr25_p98cal` | `591` (`114`) | `569` (`353`) | `564` (`0+0`) | `906` (`0+2`, `+107/-4`) | `1,475` | `6 / 8` | Confounded by non-deduped `cold` base-clone votes on anchor-free *Dean Blunt - 1* (`15->18`) |
| `H_line_v1` (`iso18` post-revert) | `r2_mbr25_bal` | `593` (`113`) | `568` (`352`) | `567` (`0+0`) | `934` (`0+2`, `+84/-3`) | `1,502` | `6 / 8` | **Subtracted:** cut `Jam-20` broken lines `4->3`, but `0.18` posterior margin blocked 25 valid 1-word fixes |
| `H_line_2cl_strict` (`w1=0.0`, `>=2` cl) | `r2_mbr25_bal` | `592` (`115`) | `570` (`354`) | `567` (`0+0`) | `904` (`0+2`, `+108/-4`) | `1,474` | `7 / 8` | Strong `All-37` (`1,474`), but `+1` inner-OOF word vs `afcoh14` (`592` vs `591`) & still `4 > 3` broken lines |
| **`Phase 10.4` (`afcoh14`, `25ms`, pure)** | **`r2_mbr25_p98cal`** | **`591` (`114`)** | **`571` (`355`)** | **`567` (`0+0`)** | **`906` (`0+2`, `+107/-4`)** | **`1,477`** | **`7 / 8`** | **Selected Phase 10.4 Challenger (strict inner-OOF winner):** `-13` words vs `P0`, `+10` more `Jam-20` lines fixed vs Phase 10.3 |
| `H_line_55ms` (`afcoh14`, `55ms` tol) | `r2_mbr25_aggr` | `594` (`115`) | `571` (`355`) | `569` (`0+0`) | `898` (`1+2`, `+117/-9`) | `1,469` | `7 / 8` | Sub-900 `Jam-20` Pareto point, but widened broken lines `4 -> 9` |

## 2. All 6 Mandatory Red-Team Verification Certificates

1. **`+/-12 dB` `float32` Gain Invariance (`12` songs):** `max_decoded_timestamp_diff_s = 0.000000s`
2. **Editorial Punctuation / Parens / Quotes / `role` / `ROUTE` Invariance (`10` songs):** `max_decoded_timestamp_diff_s = 0.000000s`
3. **Synthetic `noStem` LOAO-13 Stress Audit (`17` songs):** `567` words (`<= 569`), `0+0` / `0+0` newSev
4. **End-to-End Held-Out Anchor-Free Artist (`sweet trip`, `seams_scored = 286`) `+1.210s` Perturbation:** `heldout_diff = 0.000000s`, `positive_train_ctrl = 1.41s`
5. **`37`-Song `RuntimeWarning=error` + Explicit-Lane Overlap Non-Enlargement + Max-Marginal Constancy:** `0` overlap enlargements, `max_const_dev = 5.400e-13 < 1e-9`
6. **`20`-Song `Jamendo-20` Runtime-vs-Benchmark Parity:** `max_decoded_timestamp_diff_s = 0.000000s`
