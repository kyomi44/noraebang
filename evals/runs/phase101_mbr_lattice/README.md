# Phase 10.1 (`R2`) — De-Corrupted 5-Cluster Lineage & `25ms` Micro-Clone 2D Linear MBR Lattice Ledger

## Governance & Prospective Blind Status

- **Governance Flags:** `post_outer_oof_audit_ablation = True`, `requires_fresh_prospective_batch_21_plus = True`
- **Opt-In Challenger Status:** `use_phase101_mbr_lattice = False` by default in `Config()` (`6.2.1A` remains active production control until validated on fresh sealed prospective batch `#21+`).
- **Frozen Bundle:** `evals/models/phase101_mbr_lattice_frozen.json` (`bundle_sha256 = a0518ca16a2c6de66b807ce130f96422f59a82dd4fde0b2fc014efe720599dad`)
- **Transitive Code SHA-256 (`7` modules):** `2304a278cc1fc3a1bfb68b2b4bb8ed7298853da0d45142f21fcd498553478737`
- **All-17 Inner-OOF Selected Operating Point:** `r2_mbr25_aggr` (`0/14` fold abstentions; `0+0` inner-OOF newly severe across all 7 operating points)
- **3-Level Nested Stage 5.4 Regime:** `int9 \ (ho_artist ∪ inner_val_bucket)` (`31` subsets, *Dsco* `6.2.1A` `41` vs uniform-17 `70`)
- **Inner-OOF Cross-Fitting:** 3-bucket artist-disjoint outer inner-OOF + 4-subfold (`8-9` songs/fit) 1D->2D stacking (`use_3bucket_4subfold_inner_oof_crossfit = True`)
- **End-to-End `+1.210s` Held-Out Perturbation Certificate (`sweet trip`):** `max_heldout_decoded_timestamp_diff_s = 0.000000s`, `positive_train_perturbation_max_timestamp_diff_s = 1.4100s`

## Constructive Single-Factor Ablation Scoreboard

| Arm | Int-17 Words (Pure) | Int-17 `0`-Corr (`Total / Matched`) | Int-17 New Sev (`vs 621a / vs 622`) | Int-17 Lines (`W/T/L vs 622`) | Jam-20 Words | Jam-20 New Sev (`S+E`) | Jam-20 Lines | All-37 Words |
| :--- | ---: | :---: | :---: | :---: | ---: | :---: | :---: | ---: |
| `ctrl_621a_strictly_nested` | `689` (`473`) | `0 / 0` | `0+0` / `0+0` | `+0/-0` (`2W/9T/6L` vs `6.2.2`) | `1281` | `0+0` | `+0/-0` | `1970` |
| `ctrl_622_strictly_nested` | `680` (`464`) | `0 / 0` | `0+0` / `0+0` | `+2/-2` (`0W/17T/0L` vs `6.2.2`) | `1271` | `0+0` | `+2/-0` | `1951` |
| `p98_strictly_nested_refit` | `578` (`362`) | `0 / 0` | `0+0` / `0+0` | `+28/-20` (`15W/1T/1L` vs `6.2.2`) | `928` | `1+2` | `+94/-8` | `1506` |
| `phase101_r1_point_viterbi` | `589` (`373`) | `0 / 1` | `0+0` / `0+0` | `+30/-26` (`14W/3T/0L` vs `6.2.2`) | `948` | `0+3` | `+81/-3` | `1537` |
| **`phase101_r2_2d_linear_mbr25`** | **`574` (`358`)** | **`0 / 1`** | **`0+0` / `0+0`** | `+35/-26` (`16W/1T/0L` vs `6.2.2`) | **`916`** | **`1+3`** | `+98/-3` | **`1490`** |
| `phase101_r2_diag_bw75` | `586` (`370`) | `0 / 1` | `0+0` / `0+0` | `+30/-26` (`15W/1T/1L` vs `6.2.2`) | `923` | `0+2` | `+94/-3` | `1509` |
| `R3a_plus_dipole_seams_only` *(falsified)* | `567` (`351`) | `0 / 1` | `0+0` / `0+0` | `+33/-22` (`17W/0T/0L` vs `6.2.2`) | `942` | `0+2` | `+85/-1` | `1509` |
| `R3b_plus_singing_hold_ctc_only` *(falsified)* | `575` (`359`) | `0 / 1` | `0+0` / `0+0` | `+32/-25` (`14W/3T/0L` vs `6.2.2`) | `961` | `0+3` | `+80/-2` | `1536` |

## Honest Accounting Notes

1. **First-Attempt Zero-Matched-Timing Song (`Int-17`):** `phase101_r2_2d_linear_mbr25` reaches `574` total (`358` pure matched-timing, vs `p98_strictly_nested_refit` `578` / `362`), achieving `0` pure matched-timing errors on *Alvvays — Lottery Noises* (`1 -> 0`) and `3` pure matched-timing errors on *Belle & Sebastian — Sleep the Clock Around* (`19 -> 5 -> 3`), with `0+0` newly severe starts/releases vs both `6.2.1A` and `6.2.2` across all 17 internal songs.
2. **Jamendo-20 Zero-Touch Generalization & Newly-Severe Accounting (`1+3`):** Under strict inner-OOF selection (`r2_mbr25_aggr`, `596` vs `r2_mbr25_bal`'s `598` on `all_int17` inner-OOF), `phase101_r2_2d_linear_mbr25` drops Jamendo-20 errors to `916` (`-12` vs `p98_strictly_nested_refit` `928`, `-365` vs `6.2.1A` `1281`, `All-37 = 1490`), cuts broken lines from `8` (`p98`) to `3` (`+98/-3`), and records `1+3` newly severe boundaries on Jamendo-20 — fixing both *Songwriterz — Back In Time* L20 `'older'` (`1022.9ms -> 142.9ms` onset) and *Avercage — Embers* L40 `'rendered'` (`947.1ms -> 92.9ms` release), while retaining `1096.0ms` release error on *Avercage — Embers* L12 `'in'` (also `1096.0ms` in `p98`).
3. **Parsimony Rejection of `R3a` (`dip_*`) and `R3b` (`sh_*`):** Adding uncorroborated dipole seam peaks (`R3a`) improved separated-stem `Int-17` (`567`) but degraded unseparated polyphonic `Jamendo-20` (`942`, `All-37 = 1509`); adding singing-hold CTC (`R3b`) degraded both `Int-17` (`575`) and `Jamendo-20` (`961`, `All-37 = 1536`). Both candidate expansions are excluded from `phase101_mbr_lattice.py`.
