# Phase 10.3 — Pure Anchor-Free De-Duplication & Factored Max-Marginal 2D MBR Ablation Ledger

## Governance, Honest `7/8` Promotion Gate Verdict & Prospective Blind-Freeze Status

- **Promotion Gate Verdict:** **`promoted_to_frontier = False`** (`promotion_status = "experimental_challenger_not_promoted"`, `failed_promotion_clause = "jam20_lines_broken_vs_621a (4 > 3)"`).
- **Frontier & Default Control Unchanged:** `FRONTIER_PROSPECTIVE_ARM` remains `"p101_mbr_lattice"` (`Phase 10.1 R2`), and `Config().align` keeps `6.2.1A` default (`use_phase101_mbr_lattice = False`, `use_phase103_dedup_max_marginal = False`).
- **Opt-In Prospective Challenger Disposition (`AGENTS.md` §4):** Because `H1_pure_dedup + H4_max_marginal` improved every cohort and stress test (`all17` inner-OOF `596 -> 591` [`af: 121 -> 114`], `Int-17: 574 -> 569` [`358 -> 353` pure, `0+0` newSev], `Jam-20: 916 -> 912` [`newSev: 1+3 -> 0+2`], `All-37: 1,490 -> 1,481`, `noStem: 569 -> 567` [`0+0` newSev]), it is sealed as opt-in experimental prospective challenger arms `("p103_dedup_max_marginal", "anchor_free_p103_dedup_max_marginal")` for fresh unseen prospective tracks (`#21+`).
- **Frozen Bundle:** `evals/models/phase103_dedup_max_marginal_frozen.json` (`bundle_sha256 = 74fd413a85ce239af0a01e387f6766e69b3728554b42ebcd80736e45e104879c`)
- **Transitive Code SHA-256 (`8` modules):** `bdf552bcaff2b00a8548dcb27bafc9611ca85f15dd75e5cbe0b6aee7addc9482`
- **Selected `all_int17` Operating Point:** `r2_mbr25_bal` (`0/14` fold abstentions)

## 1. Phase 10.3 `v1` Single-Factor Falsifications

| Rung | `all17` inOOF (`af`) | `Int-17` Words (Pure) | `Int-17` `noStem` | `Jam-20` Words (`newSev`, Lines) | `All-37` | Scientific Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `P0` (`Phase 10.1 R2`) | `596` (`121`) | `574` (`358`) | `569` (`0+0`) | `916` (`1+3`, `+98/-3`) | `1,490` | Canonical `-int(idx_grid)` baseline |
| `H5` (`vw` covered-window CTC) | — | — | — | — | — | **Terminated in `18.38s` (`0` fits):** `Int-17` `miss_DP` `72 -> 72` (`0 < 6`), `Jam-20` `356 -> 354` (`2 < 8`) |
| `H1_v1` (bundled 4-change) | `591` (`114`) | `580` (`364`) | `585` (`0+0`) | `908` (`0+2`, `+104/-4`) | `1,488` | Confounded by `back_rel = eff_rel` (`noStem 585`) & `+2` `2D Seam` cols (`39->41`) on anchored songs |
| `H2` (2D Singing-CTC + geminate) | `598` (`121`) | `574` (`358`) | `569` (`0+0`) | `943` (`0+3`, `+84/-3`) | `1,517` | **Permanently falsified:** `+12` Span / `+10` Seam dims over-parameterized 2D heads (`op: aggr -> safe`) |
| `H3` (`L_set` ranking `lam=0.15`) | `597` (`119`) | `576` (`360`) | `571` (`0+0`) | `922` (`0+2`, `+94/-4`) | `1,498` | **Permanently falsified:** calibration preserved (`+0.00076` Brier), did not beat `P0` BCE |
| `H4_v1` (sum-product Chain-CRF) | `604` (`119`) | `576` (`360`) | `572` (`0+0`) | `947` (`0+3`, `+82/-4`) | `1,523` | `592` raw words at `aggr`, but sum-product `+ln(K)` out-degree bias created `[0, 1]` release `newSev` -> `strict_sev` |

## 2. Phase 10.3 `v2` De-Confounded `2x2` Factorial Scoreboard

| Arm | `all17` `op` | `all17` inOOF (`af`) | `Int-17` Words (Pure) | `Int-17` New Sev (`621a / 622`) | `Int-17` Lines | `Int-17` `noStem` | `Jam-20` Words | `Jam-20` New Sev | `Jam-20` Lines | `All-37` Words | Promotion Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P0` (`Phase 10.1 R2`) | `r2_mbr25_aggr` | `596` (`121`) | `574` (`358`) | `0+0` / `0+0` | `+35/-26` | `569` (`0+0`) | `916` | `1+3` | `+98/-3` | `1,490` | Frontier Control |
| `H1_pure_dedup` (`64/64/51/39`) | `r2_mbr25_aggr` | `590` (`113`) | `575` (`359`) | `0+0` / `0+0` | `+33/-25` | `578` (`0+0`) | `909` | `0+2` | `+103/-4` | `1,484` | `5 / 8` |
| `H4_max_marginal` (`0` refits) | `r2_mbr25_bal` | `594` (`118`) | `571` (`355`) | `0+0` / `0+0` | `+36/-26` | `571` (`0+0`) | `926` | `0+2` | `+90/-3` | `1,497` | `5 / 8` |
| **`H1_pure_dedup + H4_max_marginal`** | **`r2_mbr25_bal`** | **`591` (`114`)** | **`569` (`353`)** | **`0+0` / `0+0`** | **`+35/-25`** | **`567` (`0+0`)** | **`912`** | **`0+2`** | **`+97/-4`** | **`1,481`** | **`7 / 8` (`Jam brk 4 > 3`)** |

## 3. All 6 Verification Certificates on Frozen Challenger (`0.000000s`)

1. **`+/-12 dB` `float32` Audio + Stem Gain Invariance (`12` songs):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS`).
2. **Editorial Punctuation, Parentheses, Quotes, `role`, and `ROUTE: AUTO | SING | KEEP` Invariance (`10` songs):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS`).
3. **Synthetic `noStem` (`lead_levels_db=None, backing_levels_db=None` across `Int-17` LOAO-13):** `567 <= 569` words (`-2` vs `P0`), `0+0` newSev vs `6.2.1A` & `0+0` vs `6.2.2` (`PASS`).
4. **End-to-End Held-Out Artist (`cameron winter`) `+1.210s` Truth Perturbation Non-Leakage:** `max_heldout_decoded_timestamp_diff_s = 0.000000s`, positive training control `= 2.5000s` (`PASS`).
5. **`RuntimeWarning=error` + Explicit-Lane All-Pairs Overlap Non-Enlargement (`37` songs) + Max-Marginal Constancy:** `0` warnings, `0` enlarged overlaps, `max_const_dev = 4.26e-13 < 1e-9` across `1638` decodes (`PASS`).
6. **20-Song `Jamendo-20` Runtime-vs-Benchmark Parity:** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS`).
