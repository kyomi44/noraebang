# Phase 4.3 Sealed External & Blind Generalization Ledger

- **Frozen Selector Bundle:** `evals/models/phase425_two_stage_selector_frozen.json`
  - `bundle_sha256`: `cfec0cfded064979425a826799af64615916438405c4598be02c886122c6a98b`
  - `selector_pipeline_code_sha256`: `811aa22f1c0cf43578eb87fc630879e95a36566ec0f5fb37cf1773ba00f10c32`
  - `trained_parent_git_commit`: `553f5b9c00201f36e3fd3faad80c0d3990a013ec`
- **Compute Backend:** `modal` (BS-RoFormer + MelBand-RoFormer Karaoke + Qwen3-ForcedAligner + Phase 4.25 Two-Stage Selector)
- **Protocol:** All `JamendoLyrics` English (`20` songs, `5,693` words) and both blind holdouts (`2` songs, `403` words) were generated and sealed under the identical frozen Phase 4.25 selector bundle with independent human reference annotations frozen in Git (`8bdec85`) prior to unsealing or computing any scores.

## 1. Blind Holdout Generalization (`2` Songs, `403` Words)

*Pre-inference note: `Dean Blunt & Elias Rønnenfelt - 1` replaced `Dog Is Dead - Teenage Daughter` prior to inference because the human annotator was unfamiliar with `Teenage Daughter`.*

| Holdout Track | Regime | Words | `COLD` PCO@100 | `ANCHORED` PCO@100 | `SELECTOR` PCO@100 | `SELECTOR` PCO@200 | `SELECTOR` MedAE | `COLD` MAE | `ANCHORED` MAE | `SELECTOR` MAE | `>1s` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cameron Winter — If You Turn Back Now (Live at Carnegie Hall)** | Live raspy + machine LRC | 274 | 89.4% | 86.9% | **89.4%** | **92.3%** | **0.0 ms** | 139.1 ms | 156.1 ms | **117.2 ms** | 6 |
| **Dean Blunt & Elias Rønnenfelt — 1** | Unseen studio + anchor-free | 129 | 69.0% | — | **69.0%** | **78.3%** | **40.0 ms** | 335.5 ms | — | **335.5 ms** | 14 |
| **Pooled Blind Holdouts (`403` words)** | Combined | **403** | **82.88%** | — | **82.88%** | **87.84%** | **0.0 ms** | **202.0 ms** | — | **187.0 ms** | **20** |
| **Bonus Post-Freeze OOD: Sweet Trip — Milk (2021 Remaster)** | Unseen shoegaze + machine LRC | 166 | — | — | **86.1%** | **88.6%** | **30.0 ms** | — | — | **81.6 ms** | 2 |

### Lexical vs. Non-Lexical Breakdown on Blind Holdouts

| Subset | Words | `SELECTOR` PCO@100 | `SELECTOR` PCO@200 | `SELECTOR` Onset MAE | Errors `>1s` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Carnegie Hall — Lexical words** | 259 | **93.8%** | **96.9%** | **28.5 ms** | **0** |
| **Carnegie Hall — Non-lexical (`Ah-ah` / `Hm-mm` / `Oh-oh`)** | 15 | 13.3% | 13.3% | 1,648.7 ms | 6 |
| **Dean Blunt & Elias Rønnenfelt — Lexical words** | 100 | **77.0%** | **89.0%** | **122.8 ms** | **3** |
| **Dean Blunt & Elias Rønnenfelt — Non-lexical (`Da da dadada`)** | 29 | 41.4% | 41.4% | 1,069.0 ms | 11 |
| **All Blind Holdout Lexical Words** | **359** | **89.14%** | **94.71%** | **54.7 ms** | **3** |
| **All Blind Holdout Non-Lexical Vocalizations** | **44** | **31.82%** | **31.82%** | **1,266.6 ms** | **17** |

## 2. External Benchmark: `JamendoLyrics` English (`20` Songs, `5,693` Words)

Citation: Durand, S., Stoller, D., & Ewert, S. (2023). *Similarity-based Audio-Lyrics Alignment of Multiple Languages.* IEEE ICASSP 2023 (`arXiv:2306.07744`). Evaluated strictly anchor-free (`has_machine_anchors=False`) from raw MP3 mixes.

| Method | Pooled PCO@100 | Pooled PCO@200 | Pooled PCO@300 | Pooled MedAE | Pooled MAE | Macro PCO@100 | Macro PCO@200 | Macro MAE | `>1s` | Overlaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`COLD` (`Qwen3` + BS-RoFormer)** | 66.61% | 77.16% | 80.41% | 56.8 ms | 671.8 ms | 64.71% | 76.26% | 753.8 ms | 703 | 0 |
| **`Phase 4.25 Selector` (anchor-free)** | **66.64%** | **77.22%** | **80.45%** | **56.8 ms** | **668.9 ms** | **64.76%** | **76.34%** | **751.3 ms** | **699** | **0** |
