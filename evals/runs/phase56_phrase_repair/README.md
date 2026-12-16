# Phase 5.6 — Connected Phrase Repair, Exact LCS, Rest Preservation & Island-Windowed Cohere Nano Ledger

- **Git Commit (Parent):** `491fa3e`
- **Default `Config().align.use_selector`:** `False` (benchmark explicitly runs `explicit_loao5_internal_and_frozen_phase54_bundle_external`; `selector_weights_retrained = false`)
- **Evaluation Governance:** `JamendoLyrics` (`20` songs, `5,693` words) is designated an **External Development Benchmark** (`jamendolyrics_training_excluded = true`); prospective generalization requires fresh unseen artists frozen before inspection.
- **Historical Phase 5.3 Control Correction:** Committed Phase 5.3 ([phase53_ledger.json](../../runs/phase53_p4_selector/phase53_ledger.json)) achieved `1208/1430` (`84.48%`, `30` `>1s` errors) -> Phase 5.4 `1217/1430` (`+9` hits, `-10` `>1s` errors). The `1192 / 42` figure is explicitly labeled as the *Dean Blunt shortened-repeat ablation* inside the 5.4 graph.
- **Decoded `16 kHz` PCM Parity (`resolve_alignment_vocal_pcm_16k`):** `29/29` tracks hashed with SHA-256; re-ran full-song Cohere Nano on the `5` `lead! -> vocals_no_choir_spans` tracks (`944.5s` audio) so both aligner arms share identical decoded PCM.
- **`P3` Rest Preservation (`coarse_phrase.py`):** `0` authentic inter-word rests (`>150 ms`) disturbed across all 9 internal songs (*Drinking Age* `L4` `3.92s` rest preserved at `True`).

## 1. External-Dev 20-Song `JamendoLyrics` Controlled Ladder (`5,693` Words, `868` Lines, `0` Training Leakage)

| Arm | Onsets `@100ms` | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` | `>1s` (`-Rem / +New`) | Switched (`Sup / Brg`) | Extra Audio Rerun |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` Frozen Selector (Control) | 66.78% (3802/5693) | 52.24% | 100/868 | 672.8 ms | 696 | -0 / +0 | 0 / 0 | 0.0s (0.0%) |
| `P1` Connected Repair (Cached 5.5 Nano) | 74.04% (4215/5693) | 57.39% | 109/868 | 331.9 ms | 266 | -436 / +6 | 70 / 38 | 0.0s (0.0%) |
| `P1b` Connected Repair (Audio-Parity Nano) | 74.04% (4215/5693) | 57.42% | 109/868 | 331.9 ms | 266 | -436 / +6 | 70 / 38 | 0.0s (0.0%) |
| `P2` Connected Repair (Island-Windowed Nano) | 73.37% (4177/5693) | 56.89% | 108/868 | 346.4 ms | 302 | -394 / +0 | 63 / 33 | 1171.2s (27.0%) |
| Raw Full-Song `Cohere Nano 10ms` (Audio-Parity) | 79.10% (4503/5693) | 62.48% | 144/868 | 737.1 ms | 276 | -542 / +122 | 0 / 0 | 0.0s (0.0%) |
| Island-Windowed `Cohere Nano 10ms` Alone | 79.26% (4512/5693) | 62.67% | 144/868 | 518.1 ms | 265 | -523 / +92 | 0 / 0 | 1171.2s (27.0%) |

## 2. Internal 9-Song Ear-Verified Controlled Ladder (`1,430` Matched Words, `250` Lines; `9` Transcription-Excluded Words on *Milk*)

| Arm | Onsets `@100ms` | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` | `>1s` (`-Rem / +New`) | Switched (`Sup / Brg`) | Extra Audio Rerun |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Phase 5.4` `LOAO-5` Selector (Control) | 85.10% (1217/1430) | 73.78% | 109/250 | 79.9 ms | 20 | -0 / +0 | 0 / 0 | 0.0s (0.0%) |
| `P1` Connected Repair (Cached 5.5 Nano) | 85.10% (1217/1430) | 73.78% | 109/250 | 79.9 ms | 20 | -0 / +0 | 0 / 0 | 0.0s (0.0%) |
| `P1b` Connected Repair (Audio-Parity Nano) | 85.10% (1217/1430) | 73.78% | 109/250 | 79.9 ms | 20 | -0 / +0 | 0 / 0 | 0.0s (0.0%) |
| `P2` Connected Repair (Island-Windowed Nano) | 85.10% (1217/1430) | 73.78% | 109/250 | 79.9 ms | 20 | -0 / +0 | 0 / 0 | 631.1s (33.5%) |
| Raw Full-Song `Cohere Nano 10ms` (Audio-Parity) | 74.06% (1059/1430) | 55.24% | 15/250 | 2499.5 ms | 170 | -13 / +163 | 0 / 0 | 0.0s (0.0%) |
| Island-Windowed `Cohere Nano 10ms` Alone | 78.25% (1119/1430) | 56.92% | 16/250 | 1055.4 ms | 105 | -13 / +98 | 0 / 0 | 631.1s (33.5%) |

## 3. 5-Track Audio-Routing Confound Audit (`lead.wav` in Phase 5.5 vs `vocals.wav` PCM Parity in Phase 5.6)

| Track | Phase 5.5 `lead.wav` Nano `@100ms` (`>1s`, MAE) | Phase 5.6 `vocals.wav` Nano `@100ms` (`>1s`, MAE) | PCM SHA-256 Prefix |
| :--- | ---: | ---: | :--- |
| Cameron Winter - Drinking Age | 15.38% (52, 32641.4 ms) | 34.62% (36, 12545.6 ms) | `839ed9afa2cbe330...` |
| Dean Blunt & Elias Rønnenfelt - 1 | 76.74% (17, 239.0 ms) | 77.52% (15, 215.3 ms) | `c735aea0cdf4d592...` |
| Cortez - Feel (Stripped) | 82.25% (3, 72.0 ms) | 81.97% (3, 72.3 ms) | `5815776bdb150268...` |
| KINEMATIC - Peyote | 72.11% (0, 80.8 ms) | 67.35% (2, 144.3 ms) | `d6e5b3e7ffc7363f...` |
| LUNABLIND - Vision | 84.03% (3, 80.4 ms) | 84.72% (2, 74.4 ms) | `123e742d3a169683...` |
