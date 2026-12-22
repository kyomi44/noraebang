"""Unit and domain-decoupling invariance tests for Phase 9.1A (`singing_ctc_trellis.py`)."""

from __future__ import annotations

import math

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.models import Line, Word
from deepcuts.singing_ctc_trellis import (
    generate_singing_ctc_viterbi_line,
    generate_singing_ctc_viterbi_song,
)


def _make_singing_profile(duration_s: float = 5.0, frame_s: float = 0.02) -> TrackAcousticProfile:
    n = int(round(duration_s / frame_s))
    ctc = {ch: [-6.5] * n for ch in "abcdefghijklmnopqrstuvwxyz"}
    return TrackAcousticProfile(
        duration=duration_s,
        frame_s=frame_s,
        breath_floor_db=-52.0,
        loud_floor_db=-18.0,
        levels_db=[-53.0] * n,
        eff_db=[-53.0] * n,
        sbr_weights=[0.10] * n,
        active=[False] * n,
        onset_strength=[0.04] * n,
        offset_release_score=[0.04] * n,
        articulatory_flux=[0.04] * n,
        word_changepoint_score=[0.04] * n,
        sibilant_ratio=[0.04] * n,
        f0_hz=[0.0] * n,
        f0_midi=[0.0] * n,
        f0_voiced=[False] * n,
        f0_confidence=[0.0] * n,
        f0_vel_st_per_s=[0.0] * n,
        f0_acc_st_per_s2=[0.0] * n,
        note_step_st=[0.0] * n,
        melisma_score=[0.0] * n,
        harmonicity=[0.10] * n,
        cross_stem_coherence=[0.0] * n,
        band_db=[(0.0, 0.0, 0.0, 0.0)] * n,
        shape_db=[(0.0, 0.0, 0.0)] * n,
        f0_source="swiftf0",
        ctc_char_log_posteriors=ctc,
    )


def _paint_sung_word(
    prof: TrackAcousticProfile,
    text: str,
    start_s: float,
    char_end_s: float,
    hold_end_s: float,
) -> None:
    assert prof.ctc_char_log_posteriors is not None
    fs = prof.frame_s
    fa = max(0, int(round(start_s / fs)))
    fc = min(prof.num_frames, max(fa + 1, int(round(char_end_s / fs))))
    fh = min(prof.num_frames, max(fc, int(round(hold_end_s / fs))))

    prof.onset_strength[fa] = 0.72
    prof.articulatory_flux[fa] = 0.65
    prof.word_changepoint_score[fa] = 0.60
    if fh < prof.num_frames:
        prof.offset_release_score[fh] = 0.75

    for f in range(fa, fh):
        prof.levels_db[f] = -20.0
        prof.eff_db[f] = -20.0
        prof.sbr_weights[f] = 0.88
        prof.active[f] = True
        prof.f0_hz[f] = 220.0
        prof.f0_midi[f] = 57.0
        prof.f0_voiced[f] = True
        prof.f0_confidence[f] = 0.94
        prof.harmonicity[f] = 0.86

    chars = [c for c in text.lower() if c.isalpha()]
    span = max(1, fc - fa)
    for idx, ch in enumerate(chars):
        ca = fa + int(idx * span / len(chars))
        cb = fa + int((idx + 1) * span / len(chars)) + 1
        for f in range(max(0, ca), min(prof.num_frames, cb)):
            prof.ctc_char_log_posteriors[ch][f] = -0.15
    if chars:
        last_vowel = next((c for c in reversed(chars) if c in "aeiouy"), chars[-1])
        for f in range(fc, fh):
            prof.ctc_char_log_posteriors[last_vowel][f] = -0.40


def test_singing_ctc_trellis_recovers_staggered_onset_and_sustained_hold() -> None:
    prof = _make_singing_profile(5.0)
    # Ground truth singing:
    # W1 "hold" [0.60, 1.30] (held to 1.30), breath [1.30, 1.50]
    # W2 "my"   [1.50, 1.90]
    # W3 "home" [1.96, 3.20] (char core [1.96, 2.36], held vowel [2.36, 3.20], silence after 3.20)
    _paint_sung_word(prof, "hold", 0.60, 0.96, 1.30)
    _paint_sung_word(prof, "my", 1.50, 1.76, 1.90)
    _paint_sung_word(prof, "home", 1.96, 2.36, 3.20)

    # Speech-model draft staggers "my" early to 1.14s and truncates "home" at 2.38s!
    speech_draft = Line(
        words=[
            Word(text="hold", start=0.62, end=1.10),
            Word(text="my", start=1.14, end=1.88),
            Word(text="home", start=1.98, end=2.38),
        ]
    )
    decoded = generate_singing_ctc_viterbi_line(speech_draft, prof)
    assert decoded is not None
    assert math.isclose(decoded.words[0].start or 0.0, 0.60, abs_tol=0.06)
    assert math.isclose(decoded.words[0].end or 0.0, 1.30, abs_tol=0.08)
    assert math.isclose(decoded.words[1].start or 0.0, 1.50, abs_tol=0.06)
    assert math.isclose(decoded.words[2].start or 0.0, 1.96, abs_tol=0.06)
    assert math.isclose(decoded.words[2].end or 0.0, 3.20, abs_tol=0.08)
    assert count_dual_lane_overlaps([decoded]) == (0, 0)


def test_singing_ctc_trellis_strict_domain_decoupling_invariance() -> None:
    prof = _make_singing_profile(4.0)
    _paint_sung_word(prof, "stay", 0.80, 1.20, 1.60)
    _paint_sung_word(prof, "here", 1.70, 2.10, 2.70)

    variants = [
        [
            Line(
                words=[
                    Word(text="stay", start=0.84, end=1.22),
                    Word(text="here", start=1.40, end=2.15),
                ]
            )
        ],
        [
            Line(
                words=[
                    Word(text="STAY,!", start=0.84, end=1.22, role="lead", audio_route="sing"),
                    Word(text="Here?", start=1.40, end=2.15, role="lead", audio_route="sing"),
                ]
            )
        ],
        [
            Line(
                words=[
                    Word(text="(stay", start=0.84, end=1.22, role="backing", audio_route="keep"),
                    Word(text="here)", start=1.40, end=2.15, role="backing", audio_route="keep"),
                ]
            )
        ],
    ]
    outs = [generate_singing_ctc_viterbi_song(v, prof) for v in variants]
    ref = [(w.start, w.end) for w in outs[0][0].words]
    for o in outs[1:]:
        assert [(w.start, w.end) for w in o[0].words] == ref


def test_singing_ctc_trellis_abstains_on_polyphonic_or_nan_lines() -> None:
    prof = _make_singing_profile(4.0)
    poly = Line(
        words=[Word(text="lead", start=1.0, end=2.2), Word(text="(back)", start=1.6, end=2.5)]
    )
    bad_nan = Line(
        words=[Word(text="bad", start=float("nan"), end=1.5), Word(text="ok", start=1.6, end=2.0)]
    )
    assert generate_singing_ctc_viterbi_line(poly, prof) is None
    assert generate_singing_ctc_viterbi_line(bad_nan, prof) is None


def test_singing_ctc_trellis_rejects_unrelated_voiced_pad_and_partial_posteriors() -> None:
    import math

    p = _make_singing_profile(7.0)
    _paint_sung_word(p, "stay", 0.5, 0.8, 1.2)
    _paint_sung_word(p, "x", 1.9, 2.1, 2.85)
    assert p.ctc_char_log_posteriors is not None
    c = p.ctc_char_log_posteriors
    for arr in c.values():
        arr[:] = [-12.0] * len(arr)
    for i, ch in enumerate("stay"):
        c[ch][round(0.5 / p.frame_s) + 3 * i] = -0.01
    c["_"] = [math.log(1.0 - sum(math.exp(a[j]) for a in c.values())) for j in range(p.num_frames)]
    p.onset_strength[95] = 0.13
    line = Line(words=[Word(text="stay", start=0.5, end=1.2)])
    cand = generate_singing_ctc_viterbi_line(line, p)
    assert cand is None or (
        abs(float(cand.words[0].start) - 0.50) <= 0.10
        and abs(float(cand.words[0].end) - 1.20) <= 0.10
    )

    p_trunc = _make_singing_profile(5.0)
    assert p_trunc.ctc_char_log_posteriors is not None
    p_trunc.ctc_char_log_posteriors["s"] = p_trunc.ctc_char_log_posteriors["s"][:40]
    assert generate_singing_ctc_viterbi_line(line, p_trunc) is None


def test_phase93c_per_word_fallback_preserves_supported_word_on_mixed_support_line() -> None:
    """Phase 9.3C: If word 2 drifts onto an unlexicalized voiced pad while word 1 has strong
    lexical+singing support, word 1 retains its SingingCTCTrellis improvement while word 2
    safely falls back to baseline instead of discarding the entire line."""
    p = _make_singing_profile(6.0)
    # Word 1 ("hold") truly sung at [0.50, 1.24] (draft truncated at 0.86)
    _paint_sung_word(p, "hold", 0.50, 0.86, 1.24)
    # Word 2 ("home") truly at [1.40, 1.90], plus a loud unlexicalized voiced pad at [2.50, 3.60]
    _paint_sung_word(p, "home", 1.40, 1.70, 1.90)
    _paint_sung_word(p, "z", 2.50, 2.80, 3.60)
    assert p.ctc_char_log_posteriors is not None
    # Zero out "home" characters on the far [2.50, 3.60] voiced pad so it is purely unlexicalized
    for ch in "home":
        for f in range(int(2.30 / p.frame_s), p.num_frames):
            p.ctc_char_log_posteriors[ch][f] = -12.0

    draft = Line(
        words=[
            Word(text="hold", start=0.52, end=0.86),
            Word(text="home", start=1.42, end=1.88),
        ]
    )
    cand = generate_singing_ctc_viterbi_line(draft, p)
    assert cand is not None
    # Word 1 recovers its full sustained hold (~1.24s)
    assert float(cand.words[0].end or 0.0) >= 1.16
    # Word 2 never drifts onto the [2.50, 3.60] unlexicalized pad
    assert float(cand.words[1].end or 0.0) <= 2.15
    assert count_dual_lane_overlaps([cand]) == (0, 0)
