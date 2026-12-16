# Phase 5.7 — Selective 28-Window `P2` Routing, `> 500 ms` Disagreement Review Queue & `P3` Sustained-Vowel Releases

- **Git Commit (Parent):** `f5b2978`
- **Default `Config().align.use_selector` / `use_phrase_repair`:** `False` / `False` (`phrase_repair_mode = 'p1b_with_selective_p2'`, `selector_weights_retrained = false`)
- **Evaluation Governance:** `JamendoLyrics` (`20` songs, `5,693` words) is designated an **External Development Benchmark** (`jamendolyrics_training_excluded = true`); prospective generalization requires fresh unseen artists frozen before inspection.
- **Selective `P2` Compute Reduction (`29` Songs):** `151 -> 28` windows (`28 -> 13` songs, `1802.31s -> 468.57s`, **`-74.0%` rerun audio**, **`0` timestamp differences** across all 29 songs).
- **`> 500 ms` `P1b`-vs-`P2` Disagreement Review Queue (`JamendoLyrics`):** Flags `20/868` lines (`2.30%`), capturing **`6/6` newly created `P1b` severe onset errors** and **`12/12` catastrophic-outcome disagreements** (`17/20` flagged lines contain a severe error).

## 1. External-Dev 20-Song `JamendoLyrics` Controlled Ladder (`5,693` Words, `868` Lines)

| Arm | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Perfect Lines | Onsets `>1s` (`-Rem/+New`) | Releases `>1s` (`-Rem/+New`) | Windows (`Audio`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` Frozen Selector (Control) | 66.78% (3802) | 62.34% (3549) | 52.24% (2974) | 100/868 | 696 (-0/+0) | 685 (-0/+0) | 0 (0.0s) |
| `P1b` Full-Song Connected Repair | 74.04% (4215) | 68.42% (3895) | 57.42% (3269) | 109/868 | 266 (-436/+6) | 287 (-413/+15) | 0 (0.0s) |
| Full `P2` (`108` Jamendo Windows) | 73.37% (4177) | 67.78% (3859) | 56.89% (3239) | 108/868 | 302 (-394/+0) | 322 (-373/+10) | 108 (1171.2s) |
| Selective `P2` (`28` Windows, `-60.0%` Jamendo Audio) | 73.37% (4177) | 67.78% (3859) | 56.89% (3239) | 108/868 | 302 (-394/+0) | 322 (-373/+10) | 28 (468.6s) |
| `P1b` + `P3` Sustained-Vowel Releases | 74.04% (4215) | 68.63% (3907) | 57.58% (3278) | 112/868 | 266 (-436/+6) | 277 (-419/+11) | 0 (0.0s) |
| Selective `P2` + `P3` Sustained-Vowel Releases | 73.37% (4177) | 68.01% (3872) | 57.03% (3247) | 109/868 | 302 (-394/+0) | 312 (-379/+6) | 28 (468.6s) |

## 2. Internal 9-Song Ear-Verified Controlled Ladder (`1,430` Matched Words, `250` Lines; `9` Frozen Exclusions on *Milk*)

| Arm | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Perfect Lines | Onsets `>1s` (`-Rem/+New`) | Releases `>1s` (`-Rem/+New`) | Windows (`Audio`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` `LOAO-5` Selector (Control) | 85.10% (1217) | 81.75% (1169) | 73.78% (1055) | 109/250 | 20 (-0/+0) | 24 (-0/+0) | 0 (0.0s) |
| `P1b` Full-Song Connected Repair | 85.10% (1217) | 81.75% (1169) | 73.78% (1055) | 109/250 | 20 (-0/+0) | 24 (-0/+0) | 0 (0.0s) |
| Full `P2` (`43` Internal Windows) | 85.10% (1217) | 81.75% (1169) | 73.78% (1055) | 109/250 | 20 (-0/+0) | 24 (-0/+0) | 43 (631.1s) |
| Selective `P2` (`0` Internal Windows) | 85.10% (1217) | 81.75% (1169) | 73.78% (1055) | 109/250 | 20 (-0/+0) | 24 (-0/+0) | 0 (0.0s) |
| `P1b` + `P3` Sustained-Vowel Releases | 85.10% (1217) | 81.75% (1169) | 73.78% (1055) | 109/250 | 20 (-0/+0) | 24 (-0/+0) | 0 (0.0s) |
| Selective `P2` + `P3` Sustained-Vowel Releases | 85.10% (1217) | 81.75% (1169) | 73.78% (1055) | 109/250 | 20 (-0/+0) | 24 (-0/+0) | 0 (0.0s) |
