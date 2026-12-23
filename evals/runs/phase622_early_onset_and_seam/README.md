# Phase 6.2.2 — General Dead-Span Silence Rescue, Post-Silence Entrance Snap, & Word-Body Corroborated Seam Fusion

- **Git HEAD at run:** `7a62fb1` · **GPU calls:** `0` · **Read-only guard:** `True` · **Window-parity diffs:** `2`
- **Honest accounting of `ctc_opening_tail_release` (`8a2aa06`):** `0` triggers across Internal-17 (`3,180` matched / `3,396` ref words) and Jamendo-20 (`+0/-0`); recorded as harmless but unvalidated on the benchmark.
- **Songs improved / affected by Phase 6.2.2:** `19 / 37` (`10` internal, `9` external Jamendo).
- **Provenance & scope note:** `Phase 6.2.2` is strictly opt-in (`use_phase622_early_onset_and_seam_fusion=False` by default, decoupled from `use_phase621_production_recipe`) pending prospective blind evaluation on `#18–#20`. Note that `ear - Give Way` (`P04` `"You were right"`, `P07` `"need"`) was named as a diagnostic lead in the audit that motivated `6.2.2` and is therefore an audit-prompted diagnostic target, **not** a zero-shot result.
- **Known `6.2.2` regressions studied (subsequently addressed in `Phase 9.5` without song-specific rules):** *Cameron Winter — The Rolling Stones* `P27` (`"me and"`), *Faye Wong — Eyes On Me* `P28` (`"your heart"`), and *Sweet Trip — Milk* `P22` (`"will"`).

| Cohort | Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Δ Releases | Correction Words | Severe Onsets (>1s) | Severe Releases (>1s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Internal-17 (`3,180`w) | `6.2.1A` | `2715` (`85.38%`) | `baseline` | `2634` | `baseline` | `696` | `40` | `48` |
| Internal-17 (`3,180`w) | **`+ 6.2.2`** | **`2727` (`85.75%`)** | **`+15/-3`** | **`2638`** | **`+10/-6`** | **`685` (`-17/+6`)** | **`40` (`+0/-0`)** | **`48` (`+0/-0`)** |
| Jamendo-20 (`5,693`w) | `6.2.1A` | `4221` (`74.14%`) | `baseline` | `3895` | `baseline` | `1281` | `300` | `309` |
| Jamendo-20 (`5,693`w) | **`+ 6.2.2`** | **`4240` (`74.48%`)** | **`+19/-0`** | **`3902`** | **`+7/-0`** | **`1265` (`-16/+0`)** | **`300` (`+0/-0`)** | **`309` (`+0/-0`)** |
| All-37 (`8,873`w) | `6.2.1A` | `6936` (`78.17%`) | `baseline` | `6529` | `baseline` | `1977` | `340` | `357` |
| All-37 (`8,873`w) | **`+ 6.2.2`** | **`6967` (`78.52%`)** | **`+34/-3`** | **`6540`** | **`+17/-6`** | **`1950` (`-33/+6`)** | **`340` (`+0/-0`)** | **`357` (`+0/-0`)** |
