# Phase 9.5 Append-Only Companion Blind Challenger Freezes (`#18–#20`)

Pre-inspection sealed companion challenger predictions for prospective unseen batch `#18–#20` (*Björk — Crying*, *Charli XCX — Sympathy is a knife*, *David Bowie — Ziggy Stardust*), generated via [`scripts/freeze_phase95_prospective_challengers.py`](../../../scripts/freeze_phase95_prospective_challengers.py) from the immutable Phase 8.2 sealed freezes (`evals/runs/phase82_prospective_blind_freeze/*_blind_freeze.json`) **with zero mutation of the original Phase 8.2 freeze files and zero timestamp inspection**.

## Sealed Challenger Files & Cryptographic Digests

| Track | Companion Freeze File | Companion Freeze SHA-256 | Parent Phase 8.2 Payload SHA-256 | Production Selective Windows |
|---|---|---|---|---:|
| **Björk — *Crying*** | `crying_challengers_blind_freeze.json` | `035124b58a4b86b63b581dbb61b41ede877b5ffcd15373f8300251bbe9cad2e6` | `5d1041f48ae09d71e78dc8a73b36276eb7e9ed260e15640e932c9bc5cc6be953` | `4` |
| **Charli XCX — *Sympathy is a knife*** | `sympathy_is_a_knife_challengers_blind_freeze.json` | `425ecc41637a829661a16e378cb6b7af187982e719033e01e0262ea1374e0be5` | `fa2afc7acbaff84cdc6954716fd39e9e972fa313014911ef62fabe03fd7c560c` | `5` |
| **David Bowie — *Ziggy Stardust*** | `ziggy_stardust_challengers_blind_freeze.json` | `3bb29d3ac5ce6b4ea79ce51f72b01fefa54bf9ff074d5592839292865a683eb8` | `d30fb81cec6408ccaa1fd4dba99345b6d7693c6583097978ee4bcc463625dd66` | `1` |

## Pre-Registered Evaluation Arms

- **Active Production Control:** `p621a_hardened_onsets` (in parent `phase82_prospective_blind_freeze`)
- **Pre-Registered Primary Challenger:** `p95_dual_head_endpoint_chooser` (`phase95_endpoint_chooser_frozen.json`, `sha256=0ba4f8f8acbb48d525b33c7c4627d65eeb7600415ff1555f2f53af361137b349`)
- **Secondary Sealed Challengers:**
  - `p622_early_onset_and_seam` (Audit #79 Item 3)
  - `p92_full_edit_learned`
  - `p93a_nano_sequence`
  - `p94a_stop_bloom_seam_sequence`
- **Opt-In Uncovered Lead Vocalization Diagnostic:** `p95d_foreground_lead_vocal_reconciled`
