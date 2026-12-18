"""Phase 7.2 unit & adversarial safety tests:
1. `7.2A` (`apply_phase72a_guarded_nano_phrase_promotion`):
   - Promotes high-confidence `NANO PHRASE ALT` when Wav2Vec2 CTC improves/holds, extending sustained
     final vowel release and clearing stale syllable curves (`w.curve = None`).
   - Vetoes melisma right-anchoring when Wav2Vec2 CTC already confirms `W1` onset at baseline (`cb0 >= 0.42`).
   - Vetoes promotion when target span is an unvoiced desert or degrades word-synchronous CTC posterior.
2. `7.2B` (`apply_phase72b_choir_suppressed_raw_vocal_rescue`):
   - Recovers multi-word phrase displaced `+6.5s` onto a later echo when `choir_gated` crushes raw
     `vocals.wav` by `>= 18 dB` (`lead.wav <= -42 dB`), translating a repeated-phrase sibling template
     via fine `0.02s` CTC alignment on the unsuppressed vocal stream (`Play P33` archetype).
   - Strictly invariant to editorial vocal roles (`role='lead' | 'backing' | None`) and parentheses.
   - Abstains when `lead.wav` is active (`> -42 dB`, i.e. genuine background choir under an active lead)
     or when another line already occupies the raw-vocal island.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from deepcuts.models import Line, Word
from deepcuts.phase72_rescue import (
    apply_phase72a_guarded_nano_phrase_promotion,
    apply_phase72b_choir_suppressed_raw_vocal_rescue,
    run_phase72_post_fusion_rescue,
)

_TESTS_DIR = Path(__file__).resolve().parent


def _load_router_fixture():
    spec = importlib.util.spec_from_file_location(
        "_p70_router_fix_72", (_TESTS_DIR / "test_phase70_stem_router.py").resolve()
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_rf = _load_router_fixture()
_make_synthetic_profile = _rf._make_synthetic_profile
_paint_voiced_span = _rf._paint_voiced_span


def test_phase72a_promotes_ctc_corroborated_nano_phrase_alt_and_clears_stale_curves() -> None:
    prof = _make_synthetic_profile(duration_s=12.0)
    # Wrong baseline placement [2.0-3.2s] has weak/no matching CTC; true placement [5.0-6.8s] has strong CTC + sustain
    _paint_voiced_span(prof, 5.0, 5.5, db=-18.0, midi=64.0, active_chars="where")
    _paint_voiced_span(prof, 5.5, 6.0, db=-18.0, midi=64.0, active_chars="did")
    _paint_voiced_span(prof, 6.0, 6.8, db=-18.0, midi=64.0, active_chars="viewgo")

    ln = Line(
        review_uncertain=True,
        review_reason="NANO PHRASE ALT",
        review_disagreement_ms=3000.0,
        words=[
            Word(text="Where", start=2.0, end=2.4, curve=[(2.0, 0.0), (2.4, 100.0)]),
            Word(text="did", start=2.4, end=2.8, curve=[(2.4, 0.0), (2.8, 100.0)]),
            Word(text="go?", start=2.8, end=3.2, curve=[(2.8, 0.0), (3.2, 100.0)]),
        ],
        review_alt_words=[
            Word(text="Where", start=5.0, end=5.5),
            Word(text="did", start=5.5, end=6.0),
            Word(text="go?", start=6.0, end=6.4),
        ],
    )
    out, edits = apply_phase72a_guarded_nano_phrase_promotion([ln], prof)
    assert len(edits) == 1
    assert out[0].words[0].start == 5.0
    assert out[0].words[-1].end is not None and out[0].words[-1].end >= 6.4
    assert all(w.curve is None for w in out[0].words)
    assert out[0].review_reason is None
    assert out[0].review_alt_words is None


def test_phase72a_vetoes_melisma_right_anchor_and_ctc_degradation() -> None:
    prof = _make_synthetic_profile(duration_s=10.0)
    # Singer enters melisma on "home" at 2.0s and holds through 4.0s; Nano right-anchors at 3.2s
    _paint_voiced_span(prof, 2.0, 3.0, db=-18.0, midi=62.0, active_chars="ho")
    _paint_voiced_span(prof, 3.0, 3.5, db=-18.0, midi=62.0, active_chars="me")
    _paint_voiced_span(prof, 3.5, 4.0, db=-18.0, midi=64.0, active_chars="now")

    ln = Line(
        review_uncertain=True,
        review_reason="NANO PHRASE ALT",
        review_disagreement_ms=1200.0,
        words=[
            Word(text="home", start=2.0, end=3.5),
            Word(text="now", start=3.5, end=4.0),
        ],
        review_alt_words=[
            Word(text="home", start=3.1, end=3.5),
            Word(text="now", start=3.5, end=4.0),
        ],
    )
    out, edits = apply_phase72a_guarded_nano_phrase_promotion([ln], prof)
    assert edits == []
    assert out[0].words[0].start == 2.0
    assert out[0].review_reason == "NANO PHRASE ALT"


def test_phase72b_choir_suppressed_raw_vocal_phrase_rescue_and_editorial_invariance() -> None:
    """Play P33 archetype: `choir_gated` crushes [3.0-4.3s] from -17 dB down to -85 dB while
    `lead.wav` is silent (-80 dB), forcing alignment +4.5s late onto an echo [7.5-8.5s].
    A healthy repeated chorus line at [10.0-11.3s] supplies the exact phrase template, and
    editorial role / parentheses perturbations yield identical timestamps.
    """
    routed_p = _make_synthetic_profile(duration_s=14.0, default_db=-85.0)
    ungated_p = _make_synthetic_profile(duration_s=14.0, default_db=-85.0)
    back_ctc_p = _make_synthetic_profile(duration_s=14.0, default_db=-85.0)

    # Preceding line [1.0-2.2s]
    _paint_voiced_span(routed_p, 1.0, 2.2, db=-18.0, midi=64.0, active_chars="night")
    _paint_voiced_span(ungated_p, 1.0, 2.2, db=-18.0, midi=64.0, active_chars="night")

    # Choir-suppressed solo phrase [3.0-4.3s]: dead in routed_p (-85 dB), loud in ungated_p & back_ctc_p!
    for p in (ungated_p, back_ctc_p):
        _paint_voiced_span(p, 3.00, 3.22, db=-17.0, midi=67.0, active_chars="or")
        _paint_voiced_span(p, 3.22, 3.86, db=-17.0, midi=67.0, active_chars="lose")
        _paint_voiced_span(p, 3.86, 4.30, db=-17.0, midi=67.0, active_chars="it")

    # Faint later echo at [7.5-8.4s] that fooled the starved aligner, followed by next verse [9.0-9.6s]
    _paint_voiced_span(routed_p, 7.5, 8.4, db=-36.0, midi=67.0, active_chars="orloseit")
    _paint_voiced_span(ungated_p, 7.5, 8.4, db=-21.0, midi=67.0, active_chars="orloseit")
    _paint_voiced_span(routed_p, 9.0, 9.6, db=-19.0, midi=64.0, active_chars="fight")
    _paint_voiced_span(ungated_p, 9.0, 9.6, db=-19.0, midi=64.0, active_chars="fight")

    # Healthy repeated chorus occurrence at [10.0-11.3s]
    for p in (routed_p, ungated_p):
        _paint_voiced_span(p, 10.00, 10.22, db=-18.0, midi=67.0, active_chars="or")
        _paint_voiced_span(p, 10.22, 10.86, db=-18.0, midi=67.0, active_chars="lose")
        _paint_voiced_span(p, 10.86, 11.30, db=-18.0, midi=67.0, active_chars="it")

    lead_frame_s = 0.05
    lead_levels = [-80.0] * int(14.0 / lead_frame_s)
    for f in range(int(1.0 / 0.05), int(2.2 / 0.05)):
        lead_levels[f] = -18.0
    for f in range(int(9.0 / 0.05), int(11.4 / 0.05)):
        lead_levels[f] = -18.0
    choir_spans = [(2.80, 4.50)]

    def _build_variant(with_parens: bool, role_val: str | None) -> list[Line]:
        t_or = "(Or" if with_parens else "Or"
        t_it = "it!)" if with_parens else "it!"
        return [
            Line(words=[Word(text="night", start=1.0, end=2.2, role=role_val)]),  # type: ignore[arg-type]
            Line(
                anchor=3.06,
                words=[
                    Word(text=t_or, start=7.50, end=7.70, role=role_val),  # type: ignore[arg-type]
                    Word(text="lose", start=7.70, end=8.05, role=role_val),  # type: ignore[arg-type]
                    Word(text=t_it, start=8.05, end=8.40, role=role_val),  # type: ignore[arg-type]
                ],
            ),
            Line(words=[Word(text="fight", start=9.0, end=9.6, role=role_val)]),  # type: ignore[arg-type]
            Line(
                words=[
                    Word(text="Or", start=10.00, end=10.22, role=role_val),  # type: ignore[arg-type]
                    Word(text="lose", start=10.22, end=10.86, role=role_val),  # type: ignore[arg-type]
                    Word(text="it!", start=10.86, end=11.30, role=role_val),  # type: ignore[arg-type]
                ]
            ),
        ]

    res_plain = run_phase72_post_fusion_rescue(
        _build_variant(False, None),
        routed_profile=routed_p,
        ungated_vocals_profile=ungated_p,
        backing_ctc_profile=back_ctc_p,
        lead_levels_db=lead_levels,
        lead_frame_s=lead_frame_s,
        choir_spans=choir_spans,
    )
    assert len(res_plain.choir_suppressed_rescues) == 1
    r_ws = res_plain.lines[1].words
    assert abs(float(r_ws[0].start) - 3.00) <= 0.08  # type: ignore[arg-type]
    assert abs(float(r_ws[1].start) - 3.22) <= 0.08  # type: ignore[arg-type]
    assert abs(float(r_ws[2].start) - 3.86) <= 0.08  # type: ignore[arg-type]
    assert abs(float(r_ws[2].end) - 4.30) <= 0.10  # type: ignore[arg-type]

    # Strict editorial invariance across parentheses & role perturbations
    for parens, role in [(True, "backing"), (False, "lead"), (True, None)]:
        res_var = run_phase72_post_fusion_rescue(
            _build_variant(parens, role),
            routed_profile=routed_p,
            ungated_vocals_profile=ungated_p,
            backing_ctc_profile=back_ctc_p,
            lead_levels_db=lead_levels,
            lead_frame_s=lead_frame_s,
            choir_spans=choir_spans,
        )
        assert [(w.start, w.end) for w in res_var.lines[1].words] == [
            (w.start, w.end) for w in r_ws
        ]

    # Abstains cleanly when `lead.wav` IS active inside `[3.0-4.3s]` (genuine choir under active lead!)
    active_lead_levels = list(lead_levels)
    for f in range(int(3.0 / 0.05), int(4.3 / 0.05)):
        active_lead_levels[f] = -22.0
    _, rescues_active_lead = apply_phase72b_choir_suppressed_raw_vocal_rescue(
        _build_variant(False, None),
        None,
        routed_p,
        ungated_p,
        back_ctc_p,
        active_lead_levels,
        lead_frame_s,
        choir_spans,
    )
    assert rescues_active_lead == []


def test_phase72_write_once_ledger_invariants() -> None:
    import json

    repo_root = _TESTS_DIR.parent
    ledger_p = (
        repo_root / "evals" / "runs" / "phase72_phrase_and_raw_vocal_rescue" / "phase72_ledger.json"
    )
    manifest_p = (
        repo_root
        / "evals"
        / "runs"
        / "phase72_phrase_and_raw_vocal_rescue"
        / "experiment_manifest.json"
    )
    assert ledger_p.exists() and manifest_p.exists()
    doc = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert doc["phase"] == "7.2"
    assert doc["gpu_calls"] == 0
    assert doc["read_only_benchmark"] is True

    c37 = doc["cohort_5_all_37_songs_pooled"]
    assert c37["matched_words"] == 8873
    ab37 = c37["phase72ab_combined"]
    assert ab37["onsets_gained"] == 40
    assert ab37["onsets_lost"] == 1
    assert ab37["severe_onsets_created"] == 0
    assert ab37["severe_releases_created"] == 0
    assert ab37["lead_lane_overlaps"] == 0
    assert ab37["backing_lane_overlaps"] == 0

    c15 = doc["cohort_3_sealed_batch_15_17"]
    assert c15["matched_words"] == 720
    assert c15["reference_words_total"] == 909
    assert c15["transcript_coverage_pct"] == 79.21
    assert c15["phase72ab_combined"]["onset_errors_gt_1s"] == 0
    assert c15["phase72ab_combined"]["onsets_lost"] == 0
