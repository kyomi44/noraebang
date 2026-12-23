# Phase 9.4 — Singing-Seam & Consonant-Bloom Per-Lane Viterbi Sequence Selector

- **Predetermined LOAO-13 OOF Winner:** `phase94a_seam_intact` (`sha256=001c769ae35a6ef59735344156db7b93c6c8df3d69f0d8e14a24530742150baf`)
- **External JamendoLyrics Used in Training/Selection:** `False` (`100%` zero-shot)
- **`ear - Give Way` Used in Training/Selection:** `False` (diagnostic check only)

## Authoritative 37-Song Held-Out Benchmark (`8,873` Matched Words)

| Arm | Int-17 OOF Starts | Int-17 OOF Corr. Words | Jam-20 ZS Starts | Jam-20 ZS Corr. Words | All-37 Starts | All-37 Ends | All-37 Corr. Words | Interventions | Severe (`>1s`) | New Severe vs `8.2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phase 6.2.1A` (Prod Control) | `2715` (`+0/-0`) | `696` | `4221` (`+0/-0`) | `1281` | `6936` (`78.17%`) | `6529` (`73.58%`) | `1977` | `908` | `421` | — |
| `Phase 9.2.1` (Local Refiner) | `2757` (`+47/-5`) | `644` | `4270` (`+50/-1`) | `1222` | `7027` (`79.20%`) | `6612` (`74.52%`) | `1866` | `885` | `385` | `+0 / +0` |
| `Phase 9.3A-nano` (Prev Best) | `2760` (`+51/-6`) | `640` | `4284` (`+64/-1`) | `1205` | `7044` (`79.39%`) | `6623` (`74.64%`) | `1845` | `873` | `383` | `+0 / +0` |
| **`Phase 9.4A` (Seam Intact)** | **`2766` (`+61/-10`)** | **`630`** | **`4299` (`+79/-1`)** | **`1189`** | **`7065` (`79.62%`)** | **`6634` (`74.77%`)** | **`1819`** | **`868`** | **`384`** | **`+0 / +0`** |
| `Phase 9.4B` (Seam Pruned-980) | `2767` (`+62/-10`) | `632` | `4297` (`+77/-1`) | `1192` | `7064` (`79.61%`) | `6628` (`74.70%`) | `1824` | `870` | `385` | `+0 / +0` |
