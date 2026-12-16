# Phase 5.1 (`P0.1` + `P1A` + `P1B`) — Candidate Reachability & Non-Overlapping DP Ceiling Ledger

- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only; zero `JamendoLyrics` predictions or timestamps enter any training corpus.

## 1. Post-Freeze 4-Song Ear-Verified Suite (`120` Lines, `749` Matched Words)

| Stage | Gen Alts | Selected `@100ms` | Word Reachable `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) | Words Moving `>900ms` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.1A-D Baseline (P0.1 Fixed) | 240 | 591/749 (78.9%) | 634/749 (84.7%) | 619/749 (82.6%) | 24/38 | 10 / 8 / 20 | 51 (`20` on `>1s`) |
| 4.1A-D + P1A (Periodicity & Canon) | 248 | 591/749 (78.9%) | 651/749 (86.9%) | 631/749 (84.2%) | 17/38 | 16 / 6 / 16 | 54 (`23` on `>1s`) |
| 4.1A-D + P1B (Coarse Phrase DP) | 281 | 591/749 (78.9%) | 645/749 (86.1%) | 626/749 (83.6%) | 15/38 | 14 / 13 / 11 | 152 (`32` on `>1s`) |
| 4.1A-D + P1A + P1B Combined | 289 | 591/749 (78.9%) | 660/749 (88.1%) | 637/749 (85.0%) | 10/38 | 19 / 11 / 8 | 155 (`35` on `>1s`) |

## 2. External `JamendoLyrics` 20-Song Anchor-Free Suite (`868` Lines, `5,693` Words)

| Stage | Gen Alts | Selected `@100ms` | Word Reachable `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) | Words Moving `>900ms` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.1A-D Baseline (P0.1 Fixed) | 1393 | 3794/5693 (66.6%) | 4154/5693 (73.0%) | 4001/5693 (70.3%) | 675/699 | 10 / 20 / 669 | 141 (`69` on `>1s`) |
| 4.1A-D + P1A (Periodicity & Canon) | 1396 | 3794/5693 (66.6%) | 4154/5693 (73.0%) | 4001/5693 (70.3%) | 675/699 | 10 / 20 / 669 | 160 (`69` on `>1s`) |
| 4.1A-D + P1B (Coarse Phrase DP) | 1615 | 3794/5693 (66.6%) | 4196/5693 (73.7%) | 4026/5693 (70.7%) | 639/699 | 24 / 53 / 622 | 749 (`237` on `>1s`) |
| 4.1A-D + P1A + P1B Combined | 1618 | 3794/5693 (66.6%) | 4196/5693 (73.7%) | 4026/5693 (70.7%) | 639/699 | 24 / 53 / 622 | 768 (`237` on `>1s`) |
