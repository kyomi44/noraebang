# Phase 9.5 — Unified Decoupled Dual-Head Per-Lane Endpoint Chooser & Foreground-Lead Vocal Reconciler

- **Predetermined Internal-17 LOAO-13 OOF Winner:** `p95_dual_head_balanced` (`sha256=0ba4f8f8acbb48d5...`, `tau=0.08`, `lam=0.15`, `harm_beta_s=0.14`, `harm_beta_e=0.22`)
- **Production Window Budget Enforced:** `141` windows across `37` songs (`0` leaked unselected windows)
- **Source-Level Cloned-Anchor Mask Enforced:** `24 / 37` anchor-free songs (`Jamendo-20` + `Milk`, `Dsco`, `Girl`, `1`)
- **External JamendoLyrics Used in Training/Selection:** `False` (`100%` zero-shot)
- **`ear - Give Way` Used in Training/Selection:** `False` (diagnostic check only)

## Authoritative 37-Song Benchmark (`8,873` Matched Words)

| Arm | Int-17 OOF Corr. Words | Int-17 Severe (`>1s`) | Int-17 Lines Fixed / Broken vs `6.2.2` | Int-17 Songs `W/T/L` vs `6.2.2` | Jam-20 ZS Corr. Words | All-37 Corr. Words | Interventions | Intra-Line Overlaps | New Severe Releases vs `6.2.2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phase 6.2.1A` (Prod Control) | `696` | `70` | — | — | `1,281` | `1,977` | `908` | `0` | `0` |
| `Phase 6.2.2` (Early-Seam Rule) | `685` | `70` | `0 / 0` | `0 / 17 / 0` | `1,265` | `1,950` | `898` | `0` | `0` |
| `Phase 9.3A-nano` (Intact Viterbi) | `640` | `40` | — | — | `1,205` | `1,845` | `873` | `0` | `2` |
| `Phase 9.4A` (Stop-Bloom Intact) | `630` | `40` | — | — | `1,189` | `1,819` | `868` | `0` | `2` |
| **`Phase 9.5` (`p95_dual_head_balanced`)** | **`585`** | **`36`** | **`+28 / -9`** | **`15 / 0 / 2`** | **`1,019`** | **`1,604`** | **`784`** | **`0`** | **`0`** |
| `Phase 9.5` (`p95_dual_head_joint_lg05`) | `592` | `36` | `+25 / -7` | `14 / 1 / 2` | `1,052` | `1,644` | `812` | `0` | `0` |
