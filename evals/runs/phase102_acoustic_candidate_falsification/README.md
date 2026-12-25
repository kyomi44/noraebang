# Phase 10.2 — Selective Acoustic Boundary Candidate Generation Falsification & OOD Dead-Column Guard Ledger

## 1. Governance & Honest Falsification Verdict (`AGENTS.md` §4)

- **Outcome:** **Falsified local zero-encoder (`c == 0`) frame-heuristic acoustic boundary expansion (`ac_pre_atk` / `ac_inflect_rel`); retain frozen `Phase 10.1 R2` (`evals/models/phase101_mbr_lattice_frozen.json`) and `6.2.1A` production control 100% unchanged.**
- **Governance Flags:** `post_outer_oof_audit_ablation = True`, `requires_fresh_prospective_batch_21_plus = True`, `jamendolyrics_used_in_training = False`, `give_way_used_in_training = False`, `sealed_batch_18_20_untouched = True`.
- **Frozen `Phase 10.1` Integrity:** `phase101_code_sha256 = 2304a278cc1fc3a1bfb68b2b4bb8ed7298853da0d45142f21fcd498553478737`, `frozen_bundle_sha256 = a0518ca16a2c6de66b807ce130f96422f59a82dd4fde0b2fc014efe720599dad` (`0` SHA-locked files modified).
- **3-Level Nested Stage 5.4 Regime & Coverage Masks:** `int9 \ (ho_artist ∪ inner_val_bucket)` (`170` trajectories, `61 + 82 = 143` windows, `scoring_mask_sha256_int17 = 5cac6ded2588a786f9a70b9d3844d968b8ba8a9769dcb1be7a12bba49b7162fe`, `scoring_mask_sha256_jam20 = b7040b420c97f6b15bd24654b815d51f11f96da533575bfe959afa9fd833c2ca`).

---

## 2. Two-Pass Empirical Falsification Summary

### Pass 1 (`v1`) — 9-Rung Constructive Nested Ablation Ladder
Adding dedicated `[is_ac_*, ac_*_conf]` columns, encoder-only `_pack_dual` contrast isolation, and `d_uncorrob = 0.35` MBR multiplicity damping without OR-aliasing or unanchored `cold` fishing windows:

| Rung | `all_int17` Inner-OOF (`AF-4`) | Selected `all_int17` Op | Abstain | Int-17 Words (Pure) | Int-17 `0`-Corr (`Tot/Match`) | Int-17 NewSev (`621a / 622`) | Jam-20 Words | Jam-20 NewSev | Jam-20 Lines | All-37 Words | 5-Gate Verdict |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: |
| `Frozen P10.1 R2` *(champion)* | `596` | `r2_mbr25_aggr` | `0/14` | `574` (`358`) | `0 / 1` | `0+0 / 0+0` | `916` | `1+3` | `+98/-3` | `1490` | **Retained Champion** |
| `C0` *(live canonical P10.1)* | `596` (`121`) | `r2_mbr25_aggr` | `0/14` | `572` (`356`) | `0 / 1` | `0+0 / 0+0` | `916` | `1+3` | `+98/-3` | `1488` | Live Control |
| `C1_retro` *(damps P10.1 `off`/`drop13`/`sust`)* | `600` (`120`) | `r2_mbr25_p98cal` | `0/14` | `575` (`359`) | `0 / 1` | `0+0 / 0+0` | `923` | `1+3` | `+90/-3` | `1498` | Reject (`G3,G4,G5`) |
| `C2_clean` (`+ac_pre_atk`) | `592` (`118`) | `r2_mbr25_bal` | `0/14` | `565` (`349`) | `0 / 1` | `0+0 / 0+0` | `923` | `1+3` | `+95/-3` | `1488` | Reject (`Jam 923 > 916`) |
| `C3_only_clean` (`+ac_inflect_rel <=0.80s`) | `592` (`117`) | `r2_mbr25_aggr` | `0/14` | `569` (`353`) | `0 / 1` | `0+0 / 0+0` | `916` | `0+2` | `+98/-6` | `1485` | Reject (`Jam -6 > -3` lines) |
| `C3_joint_clean` (`+pre_atk + inflect_rel`) | `591` (`116`) | `r2_mbr25_bal` | `0/14` | `560` (`344`) | `0 / 1` | `0+0 / 0+0` | `929` | `1+3` | `+93/-6` | `1489` | Reject (`Jam 929 > 916`) |

### Pass 2 (`v2`) — Bug-Fixed Coupled-Seam Dipole & VOT Stop-Closure Pre-Training Circuit-Breaker (`0` Threshold Peeking)
Second-pass adversarial review identified 5 structural clamping/Viterbi-DP bugs in `v1` (including unpaired butt-joined seam proposals `s_k < min(EC_{k-1})` creating dead Viterbi states, `<= 80ms` voiceless stop-closure breaks, and Mode-2 sustain holds locking out Mode-1 intra-span overhang trims). Fixing all 5 from first principles at `< 3.0%` sparsity and running the single-shot pre-training monotone-lane-DP circuit-breaker (`3,379` valid / `3,180` matched `Int-17` words):

| Rung | `Int-17` Net-New Starts (`Pri/Cpl`, `%`) | `Int-17` Net-New Ends (`Pri/Cpl`, `%`) | `Int-17` `miss_monotone_lane_dp` (`Δ`) | `Int-17` `miss_1d` (`on/re/both`) | `Jam-20` `miss_monotone_lane_dp` (`+S/+E`) | Circuit-Breaker Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_exact` | `0` (`0.00%`) | `0` (`0.00%`) | `72` (`0`) | `68` (`39/22/7`) | `356` (`+0/+0`) | Baseline |
| `C2_v2` (`CB-Start`) | `94` (`94/0`, `2.78%`) | `12` (`0/12`, `0.36%`) | `71` (`-1 < 6`) | `67` (`38/22/7`) | `355` (`+163/+44`) | **FAIL (`-1 < 6`)** |
| `C3_v2` (`CB-End`) | `1` (`0/1`, `0.03%`) | `76` (`76/0`, `2.25%`) | `72` (`0 < 5`) | `68` (`39/22/7`) | `352` (`+0/+92`) | **FAIL (`0 < 5`)** |
| `C23_v2` (Joint) | `94` (`94/0`, `2.78%`) | `88` (`76/12`, `2.60%`) | `71` (`-1`) | `67` (`38/22/7`) | `351` (`+163/+136`) | **Terminated Pre-Fit** |

---

## 3. Core Scientific Takeaways & Reusable Infrastructure Shipped for Phase 10.3+

1. **Why Local `c == 0` Heuristic Frame Proposals Fail Bayes' Precision Bar (`80.9%` of Remaining Pure Timing Errors Are Already Lattice-Reachable):**
   - Across `Int-17` (`3,180` matched words), **`5 / 17` songs already have `0` candidate-generation misses** (*Lottery Noises*, *Sleep the Clock Around*, *Real Life*, *Losing Tennessee*, *The Rolling Stones*), **`8 / 17` songs have `0–1` misses** (+ *The Most Dear* `1`, *Radiation* `1`, *Christmas Will Break Your Heart* `1`), and **`288 / 356` (`80.9%`) of remaining pure matched-timing errors already sit inside `Phase 10.1`'s clean 5-cluster encoder lattice**.
   - At a `2.1%` (`68 / 3,180`) true-miss base rate, unsupervised 20ms speech-CTC + broadband/F0 peak detectors yield `~1.4%` true-miss precision (`~98.6%` distractors), diluting anchor-free calibration on `Jamendo-20`.
2. **Zero-Variance OOD & `1 ULP` `float32` Mean Drift Sanitizer (`src/deepcuts/phase102_candidate_falsification.py`):**
   - Discovered that constant-on-train columns (`has_stems_f = 1.0` across `17/17` `Int-17` songs) both leave untrained He-normal weights (`max|W1| = 0.5144`, injecting `+/-3.09` random pre-activation noise when `has_stems=False`) AND exhibit `~1 ULP` IEEE-754 `float32` `.mean(axis=0)` drift across `~13,500`-row subfolds amplified `1000x` by `sd = 1e-3`.
   - `C1_zerovar_only` (`dead_cols = raw_sd < 1e-6`, `has_stems_f = 0.0`, no tie-break sign flip) reproduces `all_int17` inner-OOF `= 596` and `Jamendo-20 = 916` (`1+3`, `+98/-3`) bit-for-bit (`Int-17 = 569`, `All-37 = 1485`, `max|W1[col_stems]| = 0.000000`, all 6 certificates `0.000000s` diff) and is shipped in `src/deepcuts/phase102_candidate_falsification.py` alongside `evaluate_candidate_expansion_circuit_breaker` for Phase 10.3+.
3. **Phase 10.3 Strategic Focus:** Target (a) **within-lattice sequence ranking & calibration** over the `80.9%` (`288 / 356`) already-reachable pure timing errors (using `sanitize_zero_variance_scaler`), and (b) **upstream phrase/window coarse localization** on the `5` songs carrying `77.9%` (`53 / 68`) of the misses (*If You Turn Back Now* `16`, *Play* `15`, *Drinking Age* `10`, *Dsco* `7`, *Salem Sisters* `5`).
