# Phase 9.6 — Song-Centered Stem-Dominance, Guarded Acoustic-Boundary & Dual-View Endpoint Chooser

Authoritative 37-song (`8,873` matched words, strict `141`-window production budget, `24/37` source-level missing-anchor mask) benchmark for [`src/deepcuts/acoustic_stem_chooser.py`](../../../src/deepcuts/acoustic_stem_chooser.py), reproduced via:

```bash
uv run python scripts/run_phase96_acoustic_stem_chooser_benchmark.py --dry-run
```

## Summary Scoreboard (`p96_dual_view_t04`)

- **`Internal-17` (`LOAO-13` artist-held-out OOF):** `696` (`6.2.1A`) → `585` (`9.5`) → **`579`** (`9.6`, `35` severe `>1s` words, **`0 + 0` newly created severe starts/releases** vs `6.2.2`, **`+27` lines fixed / `-12` broken = `2.25x`**, **`16W / 0T / 1L` songs** vs `6.2.2`).
- **`Jamendo-20` (`100%` Zero-Shot):** `1,281` (`6.2.1A`) → `1,019` (`9.5`) → **`1,001`** (`9.6`, `-18` vs `9.5`; `331` severe words, `-5` vs `9.5`).
- **`All-37` Pooled (`8,873` Matched Words):** `1,977` (`6.2.1A`) → `1,604` (`9.5`) → **`1,580`** (`9.6`, `780` intervention clusters, `30 + 5` evaluation-lane overlaps, `0` new intra-line or lane overlaps).
