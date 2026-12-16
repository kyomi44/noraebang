# Phase 5.1 (`P0.1` + `P1A` + `P1B`) — Candidate Reachability & Non-Overlapping DP Ceiling Ledger

- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only; zero `JamendoLyrics` predictions or timestamps enter any training corpus.

## 1. Post-Freeze 4-Song Ear-Verified Suite (`120` Lines, `749` Matched Words)

| Stage | Gen Alts | Selected `@100ms` | Word Reachable `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) | Words Moving `>900ms` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.1A-D Baseline (P0.1 Fixed) | 240 | 591/749 (78.9%) | 634/749 (84.7%) | 619/749 (82.6%) | 24/38 | 10 / 8 / 20 | 51 (`20` on `>1s`) |
| 4.1A-D + P1A (Periodicity & Canon) | 248 | 591/749 (78.9%) | 651/749 (86.9%) | 631/749 (84.2%) | 17/38 | 16 / 6 / 16 | 54 (`23` on `>1s`) |
| 4.1A-D + P1B (Coarse Phrase DP) | 503 | 591/749 (78.9%) | 653/749 (87.2%) | 631/749 (84.2%) | 11/38 | 18 / 13 / 7 | 655 (`35` on `>1s`) |
| 4.1A-D + P1A + P1B Combined | 511 | 591/749 (78.9%) | 668/749 (89.2%) | 642/749 (85.7%) | 7/38 | 23 / 10 / 5 | 658 (`38` on `>1s`) |

## 2. External `JamendoLyrics` 20-Song Anchor-Free Suite (`868` Lines, `5,693` Words)

| Stage | Gen Alts | Selected `@100ms` | Word Reachable `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) | Words Moving `>900ms` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.1A-D Baseline (P0.1 Fixed) | 1393 | 3794/5693 (66.6%) | 4154/5693 (73.0%) | 4001/5693 (70.3%) | 675/699 | 10 / 20 / 669 | 141 (`69` on `>1s`) |
| 4.1A-D + P1A (Periodicity & Canon) | 1410 | 3794/5693 (66.6%) | 4154/5693 (73.0%) | 4001/5693 (70.3%) | 675/699 | 10 / 20 / 669 | 185 (`69` on `>1s`) |
| 4.1A-D + P1B (Coarse Phrase DP) | 3064 | 3794/5693 (66.6%) | 4295/5693 (75.4%) | 4068/5693 (71.5%) | 528/699 | 58 / 171 / 470 | 4514 (`625` on `>1s`) |
| 4.1A-D + P1A + P1B Combined | 3081 | 3794/5693 (66.6%) | 4295/5693 (75.4%) | 4068/5693 (71.5%) | 528/699 | 58 / 171 / 470 | 4525 (`625` on `>1s`) |
