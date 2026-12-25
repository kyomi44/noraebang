# Phase 11.0 — Unified Pre-Alignment Mixed Performance Lattice (`SP-2 + SP-3`) 37-Song `LOAO-13` Ledger

## Governance, Production Defaults & Prospective Blind-Freeze Status (`AGENTS.md` §4)

- **Transitive Code SHA-256 (`4` modules):** `19277bf67378d6929b75e9e5a588c287984a13087c950ec7bb85812a0a494ce5`
- **Ledger Payload SHA-256:** `9872e42b36beba52ad5381e60a5cc893441e57deb25afeb02678f22749d6b0b6`
- **Promoted Active Default Formula:** `AlignConfig.use_mixed_performance_lattice = True` and `AlignConfig.use_phase105_zero_encoder_damping = True` by default (mirrored in `deepcuts.example.toml`), with `FRONTIER_PROSPECTIVE_ARM = "mixed_performance_lattice"` promoted after prospective Batch `#21+` ear-check on *Alvvays — Bored in Bristol* while keeping all historical fixed-transcript timing arms (`6.2.1A`, `Phase 10.1..10.5`) sealed in `frozen_arms`.
- **Prospective Batch `#21+` Frontier Export:** Exported by default via `--export-arm frontier` in `scripts/prepare_unseen_song_ear_verify.py` and `scripts/freeze_unseen_artist_track.py` with fine `Phase 10.5` word-level timing, complete `(role, acoustic_lane)` (`0` vs `1`) stem-routing response map, and non-rendered `official_provenance.json` sidecar persistence.
- **`LOAO-13` Zero-Leakage Protocol:** `13` canonical `Int-17` artist folds + `20` external `Jamendo-20` tracks (`0` corpus-fitted parameters, `0` song-specific rules, `$0.00` cloud spend).

## 1. 37-Song (`Int-17` + `Jamendo-20`) Ablation & Composition Scoreboard

| Arm | `All-37` Strict Edits (`S/D/I`) | `S0` Edits | `S1` Edits | Strict WER | Vocable Edits (WER) | Zero-Edit Songs | `25/25` Raw-Clean Gate | Timed-Word `F1@160ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw `Official` Baseline | `122` (`23/69/30`) | `88` | `34` | `1.34%` | `121` (`1.33%`) | `25 / 37` | `PASS` (`0` FP) | `n/a` (untimed) |
| `SP-2` Only (`Stream-0` Spine) | `86` (`20/50/16`) | `56` | `30` | `0.95%` | `85` (`0.94%`) | `29 / 37` | `PASS` (`0` FP) | `47.01%` |
| `SP-3` Only (`Stream-1` + `T6`) | `76` (`14/45/17`) | `74` | `2` | `0.84%` | `75` (`0.83%`) | `26 / 37` | `PASS` (`0` FP) | `46.12%` |
| **Unified `Mixed Performance Lattice` (`SP-2 + SP-3`)** | `42` (`11/24/7`) | `42` | `0` | `0.46%` | `41` (`0.45%`) | `29 / 37` | `PASS` (`0` FP) | `48.46%` |

### Cohort Breakdown (Unified `Mixed Performance Lattice` vs Raw `Official`)

| Subset | Songs | Ref Words (`S0 + S1`) | Raw Strict Edits (WER) | Unified Strict Edits (WER) | Unified `S0` / `S1` | Unified Vocable Edits | Zero-Edit Songs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all` (`Int-17` + `Jam-20`) | `37` | `9089` (`8840+249`) | `122` (`1.34%`) | **`42`** (`0.46%`) | `42` / `0` | `41` | `29 / 37` |
| `int17` (`13` LOAO artist folds) | `17` | `3396` (`3147+249`) | `122` (`3.59%`) | **`42`** (`1.24%`) | `42` / `0` | `41` | `9 / 17` |
| `jam20` (external holdout) | `20` | `5693` (`5693+0`) | `0` (`0.00%`) | **`0`** (`0.00%`) | `0` / `0` | `0` | `20 / 20` |
| `diverging` (`12` `Int-17` songs) | `12` | `2506` (`2301+205`) | `122` (`4.87%`) | **`42`** (`1.68%`) | `42` / `0` | `41` | `4 / 12` |
| `raw_clean` (`5` `Int-17` + `20` `Jam-20`) | `25` | `6583` (`6539+44`) | `0` (`0.00%`) | **`0`** (`0.00%`) | `0` / `0` | `0` | `25 / 25` |

## 2. `LOAO-13` Artist-Fold Scoreboard (`17` Internal Songs across `13` Folds)

| Artist Fold | Songs | Raw Strict Edits (`S0` / `S1`) | Unified Strict Edits (`S0` / `S1`) | Net Delta | Fold Zero-Edit Songs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `alvvays` | `1` | `44` (`17` / `27`) | `1` (`1` / `0`) | `-43` | `0 / 1` |
| `belle & sebastian` | `1` | `2` (`2` / `0`) | `0` (`0` / `0`) | `-2` | `1 / 1` |
| `black country, new road` | `1` | `1` (`1` / `0`) | `0` (`0` / `0`) | `-1` | `1 / 1` |
| `cameron winter` | `3` | `31` (`27` / `4`) | `27` (`27` / `0`) | `-4` | `0 / 3` |
| `dean blunt & elias rønnenfelt` | `1` | `1` (`1` / `0`) | `2` (`2` / `0`) | `+1` | `0 / 1` |
| `ear` | `2` | `24` (`24` / `0`) | `8` (`8` / `0`) | `-16` | `1 / 2` |
| `faye wong` | `1` | `10` (`10` / `0`) | `2` (`2` / `0`) | `-8` | `0 / 1` |
| `fine` | `1` | `0` (`0` / `0`) | `0` (`0` / `0`) | `+0` | `1 / 1` |
| `james k` | `1` | `3` (`0` / `3`) | `0` (`0` / `0`) | `-3` | `1 / 1` |
| `lcd soundsystem` | `1` | `0` (`0` / `0`) | `0` (`0` / `0`) | `+0` | `1 / 1` |
| `lucy (cooper b. handy)` | `1` | `0` (`0` / `0`) | `0` (`0` / `0`) | `+0` | `1 / 1` |
| `standing on the corner` | `1` | `2` (`2` / `0`) | `0` (`0` / `0`) | `-2` | `1 / 1` |
| `sweet trip` | `2` | `4` (`4` / `0`) | `2` (`2` / `0`) | `-2` | `1 / 2` |

## 3. Mandatory Red-Team & Structural Verification Gates (`37 / 37` Songs)

1. **`25/25` Raw-Clean Zero-Corruption Gate:** `PASS` across `SP-2` (`0` FP), `SP-3` (`0` FP), and Unified `Mixed Performance Lattice` (`0` FP across `6,583` reference words).
2. **`+12 dB` Synchronous Lead -> Backing Unison Chorus Bleed (`6` raw-clean songs):** `PASS` (`0` phantom duplicate backing words).
3. **`+/-12 dB` Stale-Floor `float32` Stem-Gain Invariance (`3` songs):** `PASS` (`token_diffs = 0`, `max_timestamp_diff_s = 0.000000s`).
4. **Adversarial Editorial Wrapper / Quote-Paren Shell / Role / `ROUTE` Invariance (`3` songs):** `PASS` (`token_diffs = 0`, `max_timestamp_diff_s = 0.000000s`).
5. **`preflight.py` Structural Publish-Readiness Audit (`37 / 37` songs x `3` resolved arms):** `PASS` (`unaligned_words = 0`, `invalid_word_interval = 0`, `out_of_bounds_timestamps = 0`, `explicit_intra_lane_overlaps = 0`).

## 4. Honest Song-by-Song Diverging-Track Accounting (`122 -> 42` Edits; `56` `SP-2` S0, `2` `SP-3` S1)

| Song (`12` Diverging `Int-17`) | Raw (`S0`/`S1`) | `SP-2` Only | `SP-3` Only | Unified (`S0`/`S1`) | Vocable | Delta | Primary Residual Class / Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Cameron Winter - Drinking Age* | `16` (`12`/`4`) | `12` | `12` | **`12`** (`12`/`0`) | `11` | `-4` | `unwritten_discourse_particles_and_compound_vocable_grouping` |
| *Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)* | `9` (`9`/`0`) | `9` | `9` | **`9`** (`9`/`0`) | `9` | `+0` | `live_solo_breathy_vocalizations_and_reverb_tail_echo` |
| *ear - Real Life* | `24` (`24`/`0`) | `24` | `8` | **`8`** (`8`/`0`) | `8` | `-16` | `orthographic_compound_tokenization_and_low_snr_clitics` |
| *Cameron Winter - The Rolling Stones* | `6` (`6`/`0`) | `6` | `6` | **`6`** (`6`/`0`) | `6` | `+0` | `hummed_bilabial_hook_and_legato_slurred_clitics` |
| *Faye Wong - Eyes On Me* | `10` (`10`/`0`) | `2` | `10` | **`2`** (`2`/`0`) | `2` | `-8` | `orthographic_contraction_split` |
| *Sweet Trip - Milk (2021 Remaster)* | `4` (`4`/`0`) | `2` | `4` | **`2`** (`2`/`0`) | `2` | `-2` | `polyphonic_tail_adlib_below_t6_gate` |
| *Dean Blunt & Elias Rønnenfelt - 1* | `1` (`1`/`0`) | `0` | `3` | **`2`** (`2`/`0`) | `2` | `+1` | `honest_t6_outro_vocal_vs_lead_only_golden` |
| *Alvvays - Lottery Noises* | `44` (`17`/`27`) | `28` | `19` | **`1`** (`1`/`0`) | `1` | `-43` | `single_pulse_vocalization_below_multi_pulse_bridge_guard` |
| *james K - Play* | `3` (`0`/`3`) | `3` | `0` | **`0`** (`0`/`0`) | `0` | `-3` | `RESOLVED (0 edits)` |
| *Belle & Sebastian - Sleep the Clock Around* | `2` (`2`/`0`) | `0` | `2` | **`0`** (`0`/`0`) | `0` | `-2` | `RESOLVED (0 edits)` |
| *Standing on the Corner - Girl* | `2` (`2`/`0`) | `0` | `2` | **`0`** (`0`/`0`) | `0` | `-2` | `RESOLVED (0 edits)` |
| *Black Country, New Road - Salem Sisters* | `1` (`1`/`0`) | `0` | `1` | **`0`** (`0`/`0`) | `0` | `-1` | `RESOLVED (0 edits)` |

### Why the Remaining `42` Stream-0 Edits (`41` Vocable-Equiv) Remain

- ***Cameron Winter - Drinking Age* (`16 -> 12` strict, `11` vocable-equiv):** Phantom '(table by the door)' (4 S1 edits) is 100% eliminated; the 12 remaining S0 strict edits (11 vocable-equiv) are 3 unwritten conversational 'yeah' interjections, 1 unstressed 'a', 1 consonant-mash mumble ('mblmhmddhlblehbleh'), and Official's hyphenated compound vocable 'ohh mah-mah-mah-mah' vs golden's 7 split tokens ('mah' x6 + 'oh').
- ***Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)* (`9 -> 9` strict, `9` vocable-equiv):** Live Carnegie Hall variation: 6 unwritten quiet breathy non-lexical vocalizations ('ah-ah', 'hm-mm', 'oh-oh' x2, 'ah-ah' x3) sit below the k>=2 / >=1.4s vocable-bridge gate (which prevents false sigh insertions on raw-clean songs), 1 slurred pickup "you're", and 1 trailing 'alone' carrying room reverb voicing above the zero-energy phantom-elision veto.
- ***ear - Real Life* (`24 -> 8` strict, `8` vocable-equiv):** T6 dual-encoder admission recovers the entire missing final stanza (-16 edits, 24 -> 8); 4 of the 8 remaining strict edits are pure orthographic compound/ampersand splits (['con-trol', 'my', 'self', '&'] vs ['control', 'myself', 'and']), 2 are low-SNR breathy 'i love' vs 'in a' below the 3-clause referee's 0-FP landmark threshold, and 2 are unstressed 1-letter function words ('i', 'a') omitted by verbatim free ASR.
- ***Cameron Winter - The Rolling Stones* (`6 -> 6` strict, `6` vocable-equiv):** 3 edits come from Official printing lexical 'me and you' over a hummed bilabial 'Mm, mm, mm' coda (where continuous voiced /m/ + vowel resonance is deliberately protected against aggressive lexical-to-hum overwrites), plus 3 slurred live clitics ("i'm", 'and' x2) across continuous voiced vowel joins with zero junction silence.
- ***Faye Wong - Eyes On Me* (`10 -> 2` strict, `2` vocable-equiv):** Unsung fadeout chorus lines are 100% elided (-8 edits, 10 -> 2); the sole remaining discrepancy is a 1-token vs 2-token orthographic contraction equivalence ("you're" vs golden 'you are' = 2 word-level Levenshtein edits for identical sung phonemes).
- ***Sweet Trip - Milk (2021 Remaster)* (`4 -> 2` strict, `2` vocable-equiv):** 2 of 4 edits resolved; the 2 remaining edits are a brief 2-word tail ad-lib ('you ooh') buried inside dense shoegaze polyphony that verbatim free ASR omits and T6 properly abstains from guessing without dual-encoder lexical corroboration.
- ***Dean Blunt & Elias Rønnenfelt - 1* (`1 -> 2` strict, `2` vocable-equiv):** Honest +1 edit regression (1 -> 2): T6 dual-encoder admission recovers a voiced, CTC-corroborated 2-word outro phrase ("I'm following") audible on the stem that was excluded from the lead-only reference transcript.
- ***Alvvays - Lottery Noises* (`44 -> 1` strict, `1` vocable-equiv):** 43 of 44 edits resolved (44 -> 1, including 27/27 S1 periodic ostinato truncations/mondegreens and 16/17 S0 edits); the single remaining edit is an isolated 1-pulse 'ah' vocalization gated out by the k>=2 single-island vocable-bridge guard that protects raw-clean songs from breath/sigh FPs.
