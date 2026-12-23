# Phase 9.6 & Phase 9.7 Prospective Blind Challenger Freezes (`#18–#20`)

Append-only, pre-inspection companion freezes for `Björk — Crying` (`#18`), `Charli XCX — Sympathy is a knife` (`#19`), and `David Bowie — Ziggy Stardust` (`#20`), generated via [`scripts/freeze_phase97_prospective_challengers.py`](../../../scripts/freeze_phase97_prospective_challengers.py) from the immutable Phase 8.2 sealed inputs (`0` mutations to `evals/runs/phase82_prospective_blind_freeze/` or `evals/runs/phase95_prospective_blind_freeze/`, `0` word timestamps inspected).

- **Active Production Control Arm:** `p621a_hardened_onsets`
- **Pre-Registered Primary Challenger Arm:** `p97_joint_span_seam_viterbi` (alongside `p96_acoustic_stem_chooser`)

| Track | Selective Windows | `p96` Changed Words (`S / E`) | `p97` Changed Words (`S / E`) | `challenger_freeze_sha256` |
| :--- | :---: | :---: | :---: | :--- |
| `Björk - Crying` | `4` | `44` (`23 / 30`) | `48` (`26 / 33`) | `e101b08506c2f59bc05ff40723bb9fd567773d49ebd96c049dc34d5eee46bbfa` |
| `Charli XCX - Sympathy is a knife` | `5` | `97` (`67 / 73`) | `97` (`64 / 74`) | `df7f89d58f1ef2e4d0af60d19420552d983e4128062ed7b14f74f7ca10ff985b` |
| `David Bowie - Ziggy Stardust` | `1` | `3` (`1 / 2`) | `2` (`1 / 1`) | `5de58f7688d17a17dd03facb4c86611395908fb86cfaaed72028aaedb0e8ad62` |
