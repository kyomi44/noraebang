# Phase 9.7 — Vocal-Mass-Conserving Joint Span `(S, E)` & Inter-Word Seam `(E_{k-1}, S_k)` Viterbi Rescorer

Authoritative 37-song (`8,873` matched words, strict `141`-window production budget, `24/37` source-level missing-anchor mask, strictly nested `LOAO-13` OOF on `Internal-17` + `100%` zero-shot on `Jamendo-20`) benchmark for [`src/deepcuts/joint_span_seam_viterbi.py`](../../../src/deepcuts/joint_span_seam_viterbi.py), reproduced via:

```bash
uv run python scripts/run_phase97_joint_span_seam_benchmark.py --dry-run
```

## Architecture & Guardrails

- **Exact Bipartite Per-Lane Viterbi DP (`E_{k-1} -> S_k -> E_k`):** Replaces purely factorized marginal endpoint potentials with learned 2D span (`|S_k| x |E_k|`) and inter-word seam (`|S_k| x |E_{k-1}|`) dual-head ensembles (`0` beam approximations, `0` newly created intra-lane overlaps).
- **Vocal-Mass Conservation in Uncovered Gaps:** Penalizes stranding active sung vocal / Wav2Vec2 lexical CTC / voiced `SwiftF0` mass inside uncovered intra-line gaps `[E_{k-1}, S_k]`, while rewarding true breath/silence troughs.
- **Internal Span Verification & Hook Self-Consistency:** Vectorized `O(1)` prefix-sum Head/Mid/Tail stem-energy and CTC-blank profiles, target-character coverage/progression, and within-song repeated-hook median duration priors eliminate dead reverb tails and multi-second bimodal island stretches.
- **Cryptographic Parent Binding:** `phase97_joint_span_seam_frozen.json` verifies both its own live code SHA-256 and `parent_phase96_bundle_sha256`.

## Summary Scoreboard (`p97_joint_sp35_hb52`, Strictly Nested `LOAO-13` OOF Winner)

- **`Internal-17` (`LOAO-13` Strictly Nested Artist-Held-Out OOF):** `696` (`6.2.1A`) → `585` (`9.5`) → `579` (`9.6`) → **`564`** (`9.7`, `34` severe `>1s` words down from `70`, **`0 + 0` newly created severe starts/releases** vs `6.2.2`, **`+35` lines fixed / `-14` broken = `2.50x`**, **`17W / 0T / 0L` songs** vs `6.2.2`).
- **`Jamendo-20` (`100%` Zero-Shot):** `1,281` (`6.2.1A`) → `1,019` (`9.5`) → `1,001` (`9.6`) → **`988`** (`9.7`, breaking below `1,000` zero-shot correction words; `323` severe words, `-13` vs `9.5`).
- **`All-37` Pooled (`8,873` Matched Words):** `1,977` (`6.2.1A`) → `1,604` (`9.5`) → `1,580` (`9.6`) → **`1,552`** (`9.7`, `771` intervention clusters, `357` severe words, `30 + 5` evaluation-lane overlaps, `0` new intra-line or lane overlaps).
