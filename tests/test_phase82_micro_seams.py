"""Unit, adversarial, and domain-decoupling invariance tests for Phase 8.2 (`8.2A` + `8.2B`)."""

from __future__ import annotations

import math

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.models import Line, Word
from deepcuts.phase82_micro_seams import (
    apply_phase82a_corroborated_seam_and_entrance_fusion,
    apply_phase82b_phoneme_melisma_sustained_releases,
    run_phase82_micro_seam_refinement,
)


def _make_synthetic_profile(
    duration_s: float = 6.0,
    frame_s: float = 0.02,
    *,
    breath_floor_db: float = -52.0,
) -> TrackAcousticProfile:
    n = int(round(duration_s / frame_s))
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    # Default uniform low character log-posteriors (~exp(-6.0) = 0.0025 per char)
    ctc = {ch: [-6.0] * n for ch in alphabet}
    return TrackAcousticProfile(
        duration=duration_s,
        frame_s=frame_s,
        breath_floor_db=breath_floor_db,
        loud_floor_db=-18.0,
        levels_db=[-22.0] * n,
        eff_db=[-22.0] * n,
        sbr_weights=[0.85] * n,
        active=[True] * n,
        onset_strength=[0.05] * n,
        offset_release_score=[0.05] * n,
        articulatory_flux=[0.05] * n,
        word_changepoint_score=[0.05] * n,
        sibilant_ratio=[0.05] * n,
        f0_hz=[220.0] * n,
        f0_midi=[57.0] * n,
        f0_voiced=[True] * n,
        f0_confidence=[0.92] * n,
        f0_vel_st_per_s=[0.0] * n,
        f0_acc_st_per_s2=[0.0] * n,
        note_step_st=[0.05] * n,
        melisma_score=[0.1] * n,
        harmonicity=[0.82] * n,
        cross_stem_coherence=[0.2] * n,
        band_db=[(0.0, 0.0, 0.0, 0.0)] * n,
        shape_db=[(0.0, 0.0, 0.0)] * n,
        f0_source="swiftf0",
        ctc_char_log_posteriors=ctc,
    )


def _boost_word_ctc(
    prof: TrackAcousticProfile,
    text: str,
    start_s: float,
    end_s: float,
    log_p: float = -0.18,
) -> None:
    assert prof.ctc_char_log_posteriors is not None
    chars = [c for c in text.lower() if c.isalpha()]
    if not chars:
        return
    fa = max(0, int(round(start_s / prof.frame_s)))
    fb = min(prof.num_frames, max(fa + 1, int(round(end_s / prof.frame_s))))
    span = max(1, fb - fa)
    for idx, ch in enumerate(chars):
        ca = fa + int(idx * span / len(chars))
        cb = fa + int((idx + 1) * span / len(chars)) + 1
        for f in range(max(0, ca), min(prof.num_frames, cb)):
            prof.ctc_char_log_posteriors[ch][f] = log_p


def test_phase82a_snaps_tri_corroborated_seam_and_trims_preceding_release() -> None:
    prof = _make_synthetic_profile(6.0)
    # True performance: "you're" [0.80, 1.56], "around" [1.60, 2.25], "now" [2.30, 2.80]
    _boost_word_ctc(prof, "youre", 0.80, 1.56)
    _boost_word_ctc(prof, "around", 1.60, 2.25)
    _boost_word_ctc(prof, "now", 2.30, 2.80)

    # Base prematurely started "around" at 1.18s while "you're" vowel was still ringing
    base = [
        Line(
            words=[
                Word(
                    text="you're",
                    start=0.80,
                    end=1.16,
                    curve=[(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)],
                ),
                Word(text="around", start=1.18, end=2.25, curve=[(0.0, 0.0), (1.0, 1.0)]),
                Word(text="now", start=2.30, end=2.80),
            ]
        )
    ]
    nano = [
        Line(
            words=[
                Word(text="you're", start=0.80, end=1.56),
                Word(text="around", start=1.60, end=2.25),
                Word(text="now", start=2.30, end=2.80),
            ]
        )
    ]
    asr_doc = {
        "chunks": [
            {"text": "you're", "start": 0.81, "end": 1.54},
            {"text": "around", "start": 1.61, "end": 2.23},
            {"text": "now", "start": 2.31, "end": 2.79},
        ]
    }

    out, edits, trimmed = apply_phase82a_corroborated_seam_and_entrance_fusion(
        base, nano, asr_doc, None, prof
    )
    assert len(edits) == 1
    assert edits[0].word_idx == 1
    assert edits[0].new_start_s == 1.60
    assert out[0].words[1].start == 1.60
    assert out[0].words[1].curve is None
    assert len(trimmed) == 0  # 1.16s <= 1.59s so no trim required
    assert count_dual_lane_overlaps(out) == (0, 0)

    # Now test when word 1 extended past 1.60s (e.g. moving backward from 1.98s -> 1.60s)
    base_late = [
        Line(
            words=[
                Word(text="you're", start=0.80, end=1.94, curve=[(0.0, 0.0), (1.0, 1.0)]),
                Word(text="around", start=1.98, end=2.25),
                Word(text="now", start=2.30, end=2.80),
            ]
        )
    ]
    out2, edits2, trimmed2 = apply_phase82a_corroborated_seam_and_entrance_fusion(
        base_late, nano, asr_doc, None, prof
    )
    assert len(edits2) == 1
    assert out2[0].words[1].start == 1.60
    assert len(trimmed2) == 1
    assert out2[0].words[0].end == 1.58
    assert out2[0].words[0].curve is None
    assert count_dual_lane_overlaps(out2) == (0, 0)


def test_phase82a_abstains_on_small_correlated_cohere_jitter_and_base_corroboration() -> None:
    prof = _make_synthetic_profile(6.0)
    _boost_word_ctc(prof, "take", 0.80, 1.35)
    _boost_word_ctc(prof, "time", 1.58, 2.20)

    # 200ms (< 280ms min_shift_s) correlated Cohere shift must NOT fire
    base_small = [
        Line(
            words=[Word(text="take", start=0.80, end=1.36), Word(text="time", start=1.38, end=2.20)]
        )
    ]
    nano_small = [
        Line(
            words=[Word(text="take", start=0.80, end=1.55), Word(text="time", start=1.58, end=2.20)]
        )
    ]
    asr_small = {"chunks": [{"text": "take", "start": 0.81}, {"text": "time", "start": 1.59}]}
    out_small, edits_small, _ = apply_phase82a_corroborated_seam_and_entrance_fusion(
        base_small, nano_small, asr_small, None, prof
    )
    assert edits_small == []
    assert out_small[0].words[1].start == 1.38

    # 420ms shift MUST abstain when ASR cue corroborates base within 120ms
    base_corr = [
        Line(
            words=[Word(text="take", start=0.80, end=1.14), Word(text="time", start=1.16, end=2.20)]
        )
    ]
    asr_base_corr = {"chunks": [{"text": "take", "start": 0.80}, {"text": "time", "start": 1.22}]}
    _, edits_corr, _ = apply_phase82a_corroborated_seam_and_entrance_fusion(
        base_corr, nano_small, asr_base_corr, None, prof
    )
    assert edits_corr == []


def test_phase82a_snaps_corroborated_line_entrance_out_of_breath_gap() -> None:
    prof = _make_synthetic_profile(6.0, breath_floor_db=-50.0)
    # Silence in [0.0, 1.38s], singing starts at 1.40s
    for f in range(0, int(1.38 / prof.frame_s)):
        prof.eff_db[f] = -53.0
        prof.f0_voiced[f] = False
    _boost_word_ctc(prof, "feels", 1.40, 1.95)
    _boost_word_ctc(prof, "right", 2.00, 2.55)

    base = [
        Line(
            words=[
                Word(text="Feels", start=0.92, end=1.95),
                Word(text="right", start=2.00, end=2.55),
            ]
        )
    ]
    nano = [
        Line(
            words=[
                Word(text="Feels", start=1.40, end=1.95),
                Word(text="right", start=2.00, end=2.55),
            ]
        )
    ]
    asr_doc = {"chunks": [{"text": "feels", "start": 1.42}, {"text": "right", "start": 2.01}]}

    out, edits, _ = apply_phase82a_corroborated_seam_and_entrance_fusion(
        base, nano, asr_doc, None, prof
    )
    assert len(edits) == 1
    assert edits[0].word_idx == 0
    assert edits[0].trigger_reason == "p82a_corroborated_line_entrance"
    assert out[0].words[0].start == 1.40


def test_phase82b_extends_melisma_vibrato_and_micro_dip_without_trailing_into_silence() -> None:
    prof = _make_synthetic_profile(5.0, breath_floor_db=-52.0)
    # "home" aligned [1.00, 1.40], truly held to 2.10s with:
    # - smooth 3.4 st legato glide across [1.40, 1.80]
    # - -13 dB vibrato trough at [1.60, 1.70]
    # - 2-frame (40ms) nasal micro-dip at [1.80, 1.84]
    # - confirmed singing in [1.84, 2.10]
    # - breath silence from 2.10s onward (next word at 2.80s)
    assert prof.ctc_char_log_posteriors is not None
    for f in range(int(1.00 / 0.02), int(2.10 / 0.02)):
        t = f * 0.02
        prof.ctc_char_log_posteriors["o"][f] = -0.35
        if 1.40 <= t <= 1.80:
            frac = (t - 1.40) / 0.40
            prof.f0_midi[f] = 57.0 + 3.4 * frac
            prof.note_step_st[f] = 0.35
            prof.onset_strength[f] = 0.08
        elif t > 1.80:
            prof.f0_midi[f] = 60.4
        if 1.60 <= t <= 1.70:
            prof.eff_db[f] = -35.0  # 13 dB below -22 dB tail peak, well above -52 + 4.5 = -47.5 dB
    # 2-frame micro-dip at [1.80, 1.84)
    for f in range(int(1.80 / 0.02), int(1.84 / 0.02)):
        prof.f0_voiced[f] = False
        prof.eff_db[f] = -49.0
    # True release into silence at 2.10s
    for f in range(int(2.10 / 0.02), prof.num_frames):
        prof.f0_voiced[f] = False
        prof.eff_db[f] = -53.0

    lines = [
        Line(
            words=[
                Word(text="home", start=1.00, end=1.40),
                Word(text="tonight", start=2.80, end=3.40),
            ]
        )
    ]
    asr_doc = {"chunks": [{"text": "home", "start": 1.01}, {"text": "tonight", "start": 2.81}]}

    out, exts = apply_phase82b_phoneme_melisma_sustained_releases(lines, asr_doc, prof)
    assert len(exts) == 1
    assert math.isclose(out[0].words[0].end or 0.0, 2.10, abs_tol=0.04)


def test_phase82b_blocks_same_pitch_word_swallowing_via_foreign_phoneme_and_asr_cap() -> None:
    prof = _make_synthetic_profile(5.0)
    assert prof.ctc_char_log_posteriors is not None
    # Continuous same-pitch legato singing across [1.00, 2.60], silence after 2.62s,
    # with foreign phoneme 's' firing at 1.50s during the gap after "dreamer"
    for f in range(int(1.50 / 0.02), int(2.60 / 0.02)):
        prof.ctc_char_log_posteriors["s"][f] = math.log(0.45)
    for f in range(int(2.62 / 0.02), prof.num_frames):
        prof.eff_db[f] = -54.0
        prof.f0_voiced[f] = False

    lines = [
        Line(
            words=[
                Word(text="dreamer", start=1.00, end=1.40),
                Word(text="sleeps", start=2.10, end=2.60),
            ]
        )
    ]
    asr_doc = {"chunks": [{"text": "dreamer", "start": 1.00}, {"text": "sleeps", "start": 2.10}]}
    out, exts = apply_phase82b_phoneme_melisma_sustained_releases(lines, asr_doc, prof)
    assert exts == []
    assert out[0].words[0].end == 1.40


def test_phase82_strict_domain_decoupling_invariance_to_punctuation_parentheses_and_roles() -> None:
    prof = _make_synthetic_profile(6.0)
    _boost_word_ctc(prof, "youre", 0.80, 1.56)
    _boost_word_ctc(prof, "around", 1.60, 2.05)
    assert prof.ctc_char_log_posteriors is not None
    for f in range(int(2.05 / 0.02), int(2.45 / 0.02)):
        prof.ctc_char_log_posteriors["o"][f] = -0.35
    for f in range(int(2.45 / 0.02), prof.num_frames):
        prof.eff_db[f] = -53.0
        prof.f0_voiced[f] = False

    asr_doc = {"chunks": [{"text": "you're", "start": 0.80}, {"text": "around", "start": 1.61}]}

    variants = [
        (
            [
                Line(
                    words=[
                        Word(text="you're", start=0.80, end=1.16),
                        Word(text="around", start=1.18, end=2.05),
                    ]
                )
            ],
            [
                Line(
                    words=[
                        Word(text="you're", start=0.80, end=1.56),
                        Word(text="around", start=1.60, end=2.05),
                    ]
                )
            ],
        ),
        (
            [
                Line(
                    words=[
                        Word(text="You're,", start=0.80, end=1.16, role="lead"),
                        Word(text="AROUND?!", start=1.18, end=2.05, role="lead"),
                    ]
                )
            ],
            [
                Line(
                    words=[
                        Word(text="You're,", start=0.80, end=1.56, role="lead"),
                        Word(text="AROUND?!", start=1.60, end=2.05, role="lead"),
                    ]
                )
            ],
        ),
        (
            [
                Line(
                    words=[
                        Word(text="(you're", start=0.80, end=1.16, role="backing"),
                        Word(text="around)", start=1.18, end=2.05, role="backing"),
                    ]
                )
            ],
            [
                Line(
                    words=[
                        Word(text="(you're", start=0.80, end=1.56, role="backing"),
                        Word(text="around)", start=1.60, end=2.05, role="backing"),
                    ]
                )
            ],
        ),
    ]

    results = [
        run_phase82_micro_seam_refinement(b_var, n_var, asr_doc, None, prof)
        for b_var, n_var in variants
    ]
    ref_spans = [(w.start, w.end) for w in results[0].lines[0].words]
    assert ref_spans[1][0] == 1.60
    assert (ref_spans[1][1] or 0.0) >= 2.40
    for res in results[1:]:
        assert [(w.start, w.end) for w in res.lines[0].words] == ref_spans


def test_phase82_clears_converged_review_alt_badge_and_handles_nan_safely() -> None:
    prof = _make_synthetic_profile(6.0)
    _boost_word_ctc(prof, "youre", 0.80, 1.56)
    _boost_word_ctc(prof, "around", 1.60, 2.25)
    for f in range(int(2.26 / 0.02), prof.num_frames):
        prof.eff_db[f] = -54.0
        prof.f0_voiced[f] = False

    base = [
        Line(
            words=[
                Word(text="you're", start=0.80, end=1.16),
                Word(text="around", start=1.18, end=2.25),
            ],
            review_uncertain=True,
            review_reason="INTRA-PHRASE ALT",
            review_disagreement_ms=420.0,
            review_alt_words=[
                Word(text="you're", start=0.80, end=1.56),
                Word(text="around", start=1.60, end=2.25),
            ],
        ),
        Line(
            words=[
                Word(text="bad", start=float("nan"), end=3.5),
                Word(text="span", start=3.6, end=4.0),
            ]
        ),
    ]
    nano = [
        Line(
            words=[
                Word(text="you're", start=0.80, end=1.56),
                Word(text="around", start=1.60, end=2.25),
            ]
        ),
        Line(words=[Word(text="bad", start=3.1, end=3.5), Word(text="span", start=3.6, end=4.0)]),
    ]
    asr_doc = {"chunks": [{"text": "you're", "start": 0.80}, {"text": "around", "start": 1.61}]}

    res = run_phase82_micro_seam_refinement(base, nano, asr_doc, None, prof)
    assert res.lines[0].words[1].start == 1.60
    assert res.lines[0].review_alt_words is None
    assert res.lines[0].review_uncertain is False


def test_phase82_write_once_ledger_and_astra_counterexamples() -> None:
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    ledger_p = repo / "evals" / "runs" / "phase82_micro_seams" / "phase82_ledger.json"
    manifest_p = repo / "evals" / "runs" / "phase82_micro_seams" / "experiment_manifest.json"
    assert ledger_p.exists() and manifest_p.exists()

    ledger = json.loads(ledger_p.read_text("utf-8"))
    assert ledger["read_only_benchmark"] is True
    assert ledger["phase72_exact_parity_verified"] is True
    assert ledger["role_metadata_used_in_timing"] is False
    assert ledger["jamendolyrics_training_excluded"] is True

    c37 = ledger["cohort_5_all_37_songs_pooled"]
    assert c37["matched_words"] == 8873
    assert c37["phase621a_control"]["onsets_100ms_hits"] == 6936
    assert c37["phase72ab_vs_621a"]["onsets_100ms_hits"] == 6975

    ab_vs_72 = c37["phase72ab_plus_82ab_vs_72ab"]
    assert ab_vs_72["onsets_100ms_hits"] == 6994
    assert ab_vs_72["severe_onsets_created"] == 0
    assert ab_vs_72["lead_lane_overlaps"] == 0
    assert ab_vs_72["backing_lane_overlaps"] == 0

    for row in ledger["astra_62b_counterexamples_check"]:
        assert row["delta_err_ms"] == 0.0
