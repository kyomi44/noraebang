"""Unit tests for Phase 10.1 upgraded `deepcuts.vocal_reconciler`."""

from __future__ import annotations

import math

import pytest

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.config import Config
from deepcuts.models import Line, Word
from deepcuts.vocal_reconciler import (
    _apply_casing_and_wrappers,
    _latin_alpha_key,
    _split_island_at_breath_troughs,
    audit_lyric_discrepancies_with_asr_ctc,
    reconcile_uncovered_foreground_lead_vocals,
)


def _make_profile(
    *,
    duration_s: float = 14.0,
    frame_s: float = 0.02,
    loud_floor_db: float = -34.0,
    breath_floor_db: float = -42.0,
) -> TrackAcousticProfile:
    nf = int(round(duration_s / frame_s))
    alphabet = "_abcdefghijklmnopqrstuvwxyz"
    ctc = {ch: [-7.5] * nf for ch in alphabet}
    ctc["_"] = [-0.05] * nf
    return TrackAcousticProfile(
        frame_s=frame_s,
        duration=duration_s,
        levels_db=[-52.0] * nf,
        eff_db=[-52.0] * nf,
        sbr_weights=[1.0] * nf,
        active=[False] * nf,
        onset_strength=[0.05] * nf,
        f0_voiced=[False] * nf,
        f0_hz=[0.0] * nf,
        f0_midi=[0.0] * nf,
        f0_confidence=[0.05] * nf,
        f0_source="swift_f0",
        loud_floor_db=loud_floor_db,
        breath_floor_db=breath_floor_db,
        harmonicity=[0.85] * nf,
        sibilant_ratio=[0.05] * nf,
        articulatory_flux=[0.2] * nf,
        melisma_score=[0.5] * nf,
        word_changepoint_score=[0.2] * nf,
        offset_release_score=[0.1] * nf,
        cross_stem_coherence=[0.05] * nf,
        note_step_st=[0.05] * nf,
        ctc_char_log_posteriors=ctc,
    )


def _inject_ctc_word(
    prof: TrackAcousticProfile,
    word: str,
    t0: float,
    t1: float,
    *,
    char_lp: float = -0.20,
    blank_lp: float = -2.20,
) -> None:
    assert prof.ctc_char_log_posteriors is not None
    fs = prof.frame_s
    chars = [c for c in word.lower() if c.isalpha() and c in prof.ctc_char_log_posteriors]
    if not chars:
        return
    fa = max(0, int(round(t0 / fs)))
    fb = min(prof.num_frames, max(fa + 2 * len(chars), int(round(t1 / fs))))
    span = max(1, fb - fa)
    for idx, ch in enumerate(chars):
        f_mid = min(prof.num_frames - 1, fa + int(round((idx + 0.35) * span / len(chars))))
        for df in (-1, 0, 1):
            f = max(fa, min(fb - 1, f_mid + df))
            prof.ctc_char_log_posteriors[ch][f] = char_lp
            prof.ctc_char_log_posteriors["_"][f] = blank_lp


def _activate_vocal_span(
    prof: TrackAcousticProfile,
    lead_db: list[float],
    back_db: list[float],
    t0: float,
    t1: float,
    *,
    eff_level_db: float = -16.0,
    lead_level_db: float = -15.0,
    back_level_db: float = -38.0,
    midi: float = 60.0,
    fconf: float = 0.94,
    stem_fs: float = 0.02,
) -> None:
    fs = prof.frame_s
    fa = max(0, int(round(t0 / fs)))
    fb = min(prof.num_frames, int(round(t1 / fs)))
    for f in range(fa, fb):
        prof.eff_db[f] = eff_level_db
        prof.levels_db[f] = eff_level_db
        prof.active[f] = True
        prof.f0_voiced[f] = True
        prof.f0_confidence[f] = fconf
        prof.f0_midi[f] = midi
        prof.f0_hz[f] = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
    sa = max(0, int(round(t0 / stem_fs)))
    sb = min(len(lead_db), int(round(t1 / stem_fs)))
    for s in range(sa, sb):
        lead_db[s] = lead_level_db
        back_db[s] = back_level_db


def test_default_config_keeps_reconcile_uncovered_lead_vocals_disabled() -> None:
    cfg = Config()
    assert cfg.align.reconcile_uncovered_lead_vocals is False


def test_vocable_pulse_physics_pitch_step_breath_release_and_12db_gain_invariance() -> None:
    """Verify non-uniform pitch-step + catch-breath segmentation, release decay, and +/-12 dB gain invariance."""
    prof = _make_profile(duration_s=15.0, frame_s=0.02)
    n_stem = int(round(15.0 / 0.02))
    lead_db = [-55.0] * n_stem
    back_db = [-60.0] * n_stem

    # Existing lines at [0.5, 1.8] and [12.5, 13.8]
    _activate_vocal_span(prof, lead_db, back_db, 0.5, 1.8)
    _activate_vocal_span(prof, lead_db, back_db, 12.5, 13.8)
    lines = [
        Line(words=[Word(text="Take", start=0.5, end=1.1), Word(text="look", start=1.1, end=1.8)]),
        Line(
            words=[Word(text="Now", start=12.5, end=13.1), Word(text="here", start=13.1, end=13.8)]
        ),
    ]

    # Vocable bridge phrase inside [4.00, 8.20]:
    # - 3.84..4.00: quiet pre-phonation bleed (-29 dB, fconf=0.62) -> pf0 must snap to 4.00s attack!
    # - Pulse 1: [4.00, 4.74] on C4 (MIDI 60.0)
    # - Pulse 2: [4.74, 6.20] legato step up +3 semitones to Eb4 (MIDI 63.0), followed by catch-breath [6.20, 6.62]
    # - Pulse 3: [6.62, 7.64] re-entrance on G4 (MIDI 67.0), followed by -14 dB reverb decay tail [7.64, 8.00]
    _activate_vocal_span(
        prof,
        lead_db,
        back_db,
        3.84,
        4.00,
        eff_level_db=-29.5,
        lead_level_db=-28.0,
        fconf=0.61,
        midi=59.5,
    )
    _activate_vocal_span(prof, lead_db, back_db, 4.00, 4.74, midi=60.0, lead_level_db=-14.0)
    prof.onset_strength[int(round(4.00 / 0.02))] = 0.85
    _activate_vocal_span(prof, lead_db, back_db, 4.74, 6.20, midi=63.0, lead_level_db=-13.5)
    for f in range(int(round(4.70 / 0.02)), int(round(4.80 / 0.02))):
        prof.note_step_st[f] = 3.0
    # Catch-breath [6.20, 6.62]: unvoiced & low energy
    # Pulse 3 [6.62, 7.64] + decaying reverb tail [7.64, 7.88] (<1.40s cadential pulse merges onto phrase!)
    _activate_vocal_span(prof, lead_db, back_db, 6.62, 7.64, midi=67.0, lead_level_db=-14.0)
    _activate_vocal_span(
        prof,
        lead_db,
        back_db,
        7.64,
        7.88,
        eff_level_db=-29.0,
        lead_level_db=-27.5,
        fconf=0.72,
        midi=67.0,
    )
    assert prof.ctc_char_log_posteriors is not None
    for f in range(int(round(4.00 / 0.02)), int(round(7.64 / 0.02))):
        prof.ctc_char_log_posteriors["a"][f] = -0.9
        prof.ctc_char_log_posteriors["h"][f] = -1.4

    res_0 = reconcile_uncovered_foreground_lead_vocals(
        lines, prof, lead_levels_db=lead_db, backing_levels_db=back_db, stem_frame_s=0.02
    )
    assert len(res_0.inserted_lines) == 1
    ins = res_0.inserted_lines[0]
    assert ins.kind == "lead_vocalization"
    assert ins.pulse_count == 3
    voc_ln = res_0.lines[1]
    w1, w2, w3 = voc_ln.words

    # Non-uniform physical boundaries:
    assert abs(float(w1.start) - 4.00) <= 0.06
    assert abs(float(w1.end) - 4.74) <= 0.08
    assert abs(float(w2.start) - 4.74) <= 0.08
    # Pulse 2 must release at the catch-breath (~6.20s), NOT stretch 100% duty-cycle to 6.60s!
    assert abs(float(w2.end) - 6.20) <= 0.08
    assert float(w3.start) - float(w2.end) >= 0.30
    assert abs(float(w3.start) - 6.62) <= 0.08
    # Pulse 3 must release at -11.5 dB decay (~7.64s), NOT hang through 8.04s tail!
    assert abs(float(w3.end) - 7.64) <= 0.10

    # Bit-exact +/- 12 dB constant stem-gain invariance
    for gain_db in (+12.0, -12.0):
        res_g = reconcile_uncovered_foreground_lead_vocals(
            lines,
            prof,
            lead_levels_db=[x + gain_db for x in lead_db],
            backing_levels_db=[x + gain_db for x in back_db],
            stem_frame_s=0.02,
        )
        assert res_g.inserted_lines == res_0.inserted_lines
        assert [(w.text, w.start, w.end) for w in res_g.lines[1].words] == [
            (w.text, w.start, w.end) for w in voc_ln.words
        ]


def test_lexical_recovery_in_short_and_edge_gaps_with_zero_vocable_fallthrough() -> None:
    """Recover missing lexical lines in <3.2s gaps and leading/trailing spans without vocable fallthrough."""
    prof = _make_profile(duration_s=12.0, frame_s=0.02)
    n_stem = int(round(12.0 / 0.02))
    lead_db = [-55.0] * n_stem
    back_db = [-60.0] * n_stem

    # Intro uncovered lexical line [0.40, 1.35]: "Wake up"
    # Existing line 1 [2.00, 3.40]: "Stay right here"
    # Short 1.60s interior gap [3.40, 5.00] (<3.20s!) with uncovered lexical line [3.65, 4.70]: "Hold my hand"
    # Existing line 2 [5.00, 6.40]: "Walk away"
    # Long interior gap [6.40, 10.60] with failed-CTC hallucinated ASR chunks -> MUST NOT fall through to "Ah, ah"!
    for s0, s1 in ((0.40, 1.35), (2.00, 3.40), (3.65, 4.70), (5.00, 6.40), (7.20, 9.60)):
        _activate_vocal_span(prof, lead_db, back_db, s0, s1)

    _inject_ctc_word(prof, "wake", 0.40, 0.85)
    _inject_ctc_word(prof, "up", 0.88, 1.35)
    _inject_ctc_word(prof, "stay", 2.00, 2.45)
    _inject_ctc_word(prof, "right", 2.46, 2.90)
    _inject_ctc_word(prof, "here", 2.92, 3.40)
    _inject_ctc_word(prof, "hold", 3.65, 4.00)
    _inject_ctc_word(prof, "my", 4.02, 4.30)
    _inject_ctc_word(prof, "hand", 4.32, 4.70)
    _inject_ctc_word(prof, "walk", 5.00, 5.65)
    _inject_ctc_word(prof, "away", 5.68, 6.40)
    # Note: NO CTC characters injected in [7.20, 9.60], where ASR hallucinates "phantom words"

    lines = [
        Line(
            words=[
                Word(text="Stay", start=2.00, end=2.45),
                Word(text="right", start=2.46, end=2.90),
                Word(text="here", start=2.92, end=3.40),
            ]
        ),
        Line(
            words=[Word(text="Walk", start=5.00, end=5.65), Word(text="away", start=5.68, end=6.40)]
        ),
    ]
    asr_doc = {
        "chunks": [
            {"text": "Wake", "start": 0.40, "end": 0.85},
            {"text": "up", "start": 0.88, "end": 1.35},
            {"text": "Stay", "start": 2.00, "end": 2.45},
            {"text": "right", "start": 2.46, "end": 2.90},
            {"text": "here", "start": 2.92, "end": 3.40},
            {"text": "Hold", "start": 3.65, "end": 4.00},
            {"text": "my", "start": 4.02, "end": 4.30},
            {"text": "hand", "start": 4.32, "end": 4.70},
            {"text": "Walk", "start": 5.00, "end": 5.65},
            {"text": "away", "start": 5.68, "end": 6.40},
            {"text": "phantom", "start": 7.50, "end": 8.10},
            {"text": "words", "start": 8.15, "end": 8.80},
        ]
    }

    res = reconcile_uncovered_foreground_lead_vocals(
        lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.02,
        asr_doc=asr_doc,
    )
    texts = [x.text for x in res.inserted_lines]
    kinds = [x.kind for x in res.inserted_lines]
    assert texts == ["Wake up", "Hold my hand"]
    assert kinds == ["lexical_asr", "lexical_asr"]
    assert all(x.kind != "lead_vocalization" for x in res.inserted_lines)


def test_partial_line_spillover_guard_and_backing_callout_opt_in() -> None:
    """Veto 1-2 word misaligned neighbor spillover while honoring `include_lexical_backing_callouts`."""
    prof = _make_profile(duration_s=11.0, frame_s=0.02)
    n_stem = int(round(11.0 / 0.02))
    lead_db = [-55.0] * n_stem
    back_db = [-60.0] * n_stem

    # Line 1 [0.50, 2.00]: "I don't wanna wait" (misaligned early so "wanna wait" spilled into [2.25, 3.00]!)
    _activate_vocal_span(prof, lead_db, back_db, 0.50, 3.05)
    for w_txt, s0, s1 in (
        ("i", 0.50, 0.85),
        ("dont", 0.88, 1.35),
        ("wanna", 2.25, 2.60),
        ("wait", 2.62, 3.00),
    ):
        _inject_ctc_word(prof, w_txt, s0, s1)

    # Prominent backing response callout at [4.20, 5.25]: "Or lose it" (lead=-36 dB, backing=-17 dB)
    _activate_vocal_span(
        prof,
        lead_db,
        back_db,
        4.20,
        5.25,
        lead_level_db=-36.0,
        back_level_db=-17.0,
        eff_level_db=-17.0,
    )
    for w_txt, s0, s1 in (("or", 4.20, 4.48), ("lose", 4.50, 4.88), ("it", 4.90, 5.25)):
        _inject_ctc_word(prof, w_txt, s0, s1)

    # Line 2 [6.50, 8.00]: "Turn around"
    _activate_vocal_span(prof, lead_db, back_db, 6.50, 8.00)
    _inject_ctc_word(prof, "turn", 6.50, 7.15)
    _inject_ctc_word(prof, "around", 7.18, 8.00)

    lines = [
        Line(
            words=[
                Word(text="I", start=0.50, end=0.80),
                Word(text="don't", start=0.82, end=1.15),
                Word(text="wanna", start=1.18, end=1.55),
                Word(text="wait", start=1.58, end=1.95),
            ]
        ),
        Line(
            words=[
                Word(text="Turn", start=6.50, end=7.15),
                Word(text="around", start=7.18, end=8.00),
            ]
        ),
    ]
    # Even if ASR heard slightly inflected spillover ("wanna waited") so DP-LCS didn't consume "waited",
    # the 50% token/prefix spillover guard must veto it!
    asr_doc = {
        "chunks": [
            {"text": "I", "start": 0.50, "end": 0.85},
            {"text": "don't", "start": 0.88, "end": 1.35},
            {"text": "wanna", "start": 2.25, "end": 2.60},
            {"text": "waited", "start": 2.62, "end": 3.00},
            {"text": "Or", "start": 4.20, "end": 4.48},
            {"text": "lose", "start": 4.50, "end": 4.88},
            {"text": "it!", "start": 4.90, "end": 5.25},
            {"text": "Turn", "start": 6.50, "end": 7.15},
            {"text": "around", "start": 7.18, "end": 8.00},
        ]
    }

    # Default foreground-lead mode: 0 insertions (spillover vetoed AND backing callout skipped)
    res_default = reconcile_uncovered_foreground_lead_vocals(
        lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.02,
        asr_doc=asr_doc,
    )
    assert len(res_default.inserted_lines) == 0

    # Explicit opt-in backing callout mode: recovers ONLY "Or lose it!", still vetoes spillover!
    res_optin = reconcile_uncovered_foreground_lead_vocals(
        lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.02,
        asr_doc=asr_doc,
        include_lexical_backing_callouts=True,
    )
    assert len(res_optin.inserted_lines) == 1
    assert res_optin.inserted_lines[0].text == "Or lose it!"
    assert res_optin.inserted_lines[0].kind == "lexical_asr"


@pytest.mark.parametrize(
    ("lrc_tok", "asr_tok", "next_tok"),
    [
        ("your", "you're", "heart"),
        ("it's", "its", "fine"),
        ("'cause", "because", "you"),
        ("stars", "star", "above"),
        ("rolled", "roll", "away"),
        ("can't", "can", "stop"),
        ("I'm", "I", "going"),
        ("awake", "a way", "now"),
    ],
)
def test_mondegreen_auditor_blacklists_homophones_and_coda_reductions(
    lrc_tok: str,
    asr_tok: str,
    next_tok: str,
) -> None:
    prof = _make_profile(duration_s=6.0, frame_s=0.02)
    asr_parts = asr_tok.split()
    words_spec = [("when", 0.50, 0.90), ("we", 0.92, 1.25)]
    asr_chunks = [
        {"text": "when", "start": 0.50, "end": 0.90},
        {"text": "we", "start": 0.92, "end": 1.25},
    ]
    for idx, p in enumerate(asr_parts):
        s0 = 1.30 + 0.35 * idx
        s1 = s0 + 0.32
        _inject_ctc_word(prof, p, s0, s1, char_lp=-0.08)
        asr_chunks.append({"text": p, "start": s0, "end": s1})
    for w_txt, s0, s1 in [
        ("when", 0.50, 0.90),
        ("we", 0.92, 1.25),
        (next_tok, 2.10, 2.60),
        ("tonight", 2.65, 3.30),
    ]:
        _inject_ctc_word(prof, w_txt, s0, s1, char_lp=-0.12)
    asr_chunks.extend(
        [
            {"text": next_tok, "start": 2.10, "end": 2.60},
            {"text": "tonight", "start": 2.65, "end": 3.30},
        ]
    )

    line = Line(
        words=[
            Word(text=w_t, start=s0, end=s1)
            for w_t, s0, s1 in [
                *words_spec,
                (lrc_tok, 1.30, 2.00),
                (next_tok, 2.10, 2.60),
                ("tonight", 2.65, 3.30),
            ]
        ]
    )
    res = audit_lyric_discrepancies_with_asr_ctc(
        [line], prof, {"chunks": asr_chunks}, apply_high_confidence_repairs=True
    )
    assert len(res.suggestions) == 0
    assert res.repaired_count == 0


def test_mondegreen_auditor_detects_repairs_and_enforces_domain_decoupling() -> None:
    """Verify high-confidence mondegreen repair and mathematical invariance to parens/role/audio_route."""
    prof = _make_profile(duration_s=6.0, frame_s=0.02)
    # Audio clearly sings: "where you help you're a waste" (ZERO 'i','t','s' in [1.80, 2.35], strong 'y','o','u','r','e')
    sung = [
        ("where", 0.40, 0.80),
        ("you", 0.82, 1.18),
        ("help", 1.20, 1.72),
        ("you're", 1.80, 2.32),
        ("a", 2.35, 2.55),
        ("waste", 2.58, 3.25),
    ]
    for txt, s0, s1 in sung:
        _inject_ctc_word(prof, txt, s0, s1, char_lp=-0.06, blank_lp=-2.80)

    asr_doc = {"chunks": [{"text": txt, "start": s0, "end": s1} for txt, s0, s1 in sung]}

    plain_line = Line(
        words=[
            Word(text="Where", start=0.40, end=0.80, role="lead", audio_route="auto"),
            Word(text="you", start=0.82, end=1.18, role="lead", audio_route="auto"),
            Word(text="help,", start=1.20, end=1.72, role="lead", audio_route="auto"),
            Word(
                text="it's", start=1.80, end=2.32, role="lead", audio_route="auto", acoustic_lane=0
            ),
            Word(text="a", start=2.35, end=2.55, role="lead", audio_route="auto"),
            Word(text="waste", start=2.58, end=3.25, role="lead", audio_route="auto"),
        ]
    )
    styled_line = Line(
        role="backing",
        audio_route="keep",
        words=[
            Word(text="(Where", start=0.40, end=0.80, role="backing", audio_route="keep"),
            Word(text="you", start=0.82, end=1.18, role="backing", audio_route="keep"),
            Word(text="help,", start=1.20, end=1.72, role="backing", audio_route="keep"),
            Word(
                text='"(It\'s,)"',
                start=1.80,
                end=2.32,
                role="backing",
                audio_route="keep",
                acoustic_lane=0,
            ),
            Word(text="a", start=2.35, end=2.55, role="backing", audio_route="keep"),
            Word(text="waste)", start=2.58, end=3.25, role="backing", audio_route="keep"),
        ],
    )

    res_plain = audit_lyric_discrepancies_with_asr_ctc(
        [plain_line], prof, asr_doc, apply_high_confidence_repairs=True
    )
    res_styled = audit_lyric_discrepancies_with_asr_ctc(
        [styled_line], prof, asr_doc, apply_high_confidence_repairs=True
    )

    assert len(res_plain.suggestions) == 1
    assert len(res_styled.suggestions) == 1
    s_p = res_plain.suggestions[0]
    s_s = res_styled.suggestions[0]

    # Exact mathematical domain decoupling across editorial wrappers, role, and audio_route!
    assert math.isclose(s_p.ctc_llr, s_s.ctc_llr, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(s_p.context_ctc_llr, s_s.context_ctc_llr, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(s_p.subspan_ctc_llr, s_s.subspan_ctc_llr, rel_tol=0.0, abs_tol=1e-9)
    assert s_p.confidence_tier == s_s.confidence_tier == "auto_repair"
    assert res_plain.repaired_count == res_styled.repaired_count == 1

    assert res_plain.lines[0].words[3].text == "you're"
    rep_styled_w = res_styled.lines[0].words[3]
    assert rep_styled_w.text == '"(You\'re,)"'
    assert rep_styled_w.role == "backing"
    assert rep_styled_w.audio_route == "keep"
    assert rep_styled_w.acoustic_lane == 0
    assert rep_styled_w.start == 1.80
    assert rep_styled_w.end == 2.32


def test_mondegreen_auditor_flags_im_before_finite_verb_as_review_only() -> None:
    """'I'm know' -> 'I know' is surfaced as `review_only` and never auto-mutated."""
    prof = _make_profile(duration_s=5.5, frame_s=0.02)
    sung = [
        ("boy", 0.50, 0.95),
        ("i", 1.00, 1.22),
        ("know", 1.25, 1.70),
        ("you", 1.75, 2.05),
        ("pay", 2.10, 2.80),
    ]
    for txt, s0, s1 in sung:
        _inject_ctc_word(prof, txt, s0, s1, char_lp=-0.08, blank_lp=-2.50)
    asr_doc = {"chunks": [{"text": txt, "start": s0, "end": s1} for txt, s0, s1 in sung]}
    line = Line(
        words=[
            Word(text="boy,", start=0.50, end=0.95),
            Word(text="I'm", start=1.00, end=1.22),
            Word(text="know", start=1.25, end=1.70),
            Word(text="you", start=1.75, end=2.05),
            Word(text="pay", start=2.10, end=2.80),
        ]
    )
    res = audit_lyric_discrepancies_with_asr_ctc(
        [line], prof, asr_doc, apply_high_confidence_repairs=True
    )
    assert len(res.suggestions) == 1
    assert res.suggestions[0].confidence_tier == "review_only"
    assert res.suggestions[0].applied is False
    assert res.repaired_count == 0
    assert res.lines[0].words[1].text == "I'm"


def test_t2_1_caps_cadential_catch_breath_merging_to_at_most_one_tail_pulse() -> None:
    """[Fix T2-1] Never chain-merge consecutive staccato <1.30s bars; allow at most 1 tail merge onto >=1.35s."""
    import numpy as np

    frame_s = 0.02
    nf = int(round(12.0 / frame_s))
    eff = np.full(nf, -50.0, dtype=np.float32)
    lead = np.full(nf, -50.0, dtype=np.float32)
    vo = np.zeros(nf, dtype=np.float32)
    fconf = np.full(nf, 0.05, dtype=np.float32)

    # Case A: 4 staccato 1.10s bars (<1.35s) separated by 0.40s breaths -> must stay 4 distinct segments
    staccato_bars = [(1.00, 2.10), (2.50, 3.60), (4.00, 5.10), (5.50, 6.60)]
    for s0, s1 in staccato_bars:
        fa, fb = int(round(s0 / frame_s)), int(round(s1 / frame_s))
        eff[fa:fb] = -16.0
        lead[fa:fb] = -15.0
        vo[fa:fb] = 1.0
        fconf[fa:fb] = 0.94

    segs_a = _split_island_at_breath_troughs(
        eff,
        vo,
        frame_s,
        int(round(1.00 / frame_s)),
        int(round(6.60 / frame_s)),
        loud_floor_db=-34.0,
        breath_floor_db=-42.0,
        lead_db=lead,
        fconf=fconf,
    )
    assert len(segs_a) == 4

    # Case B: 1.50s phrase (>=1.35s) + 0.40s breath + 1.10s tail1 + 0.40s breath + 1.10s tail2 -> capped at 1 merge (2 segs)
    eff.fill(-50.0)
    lead.fill(-50.0)
    vo.fill(0.0)
    fconf.fill(0.05)
    for s0, s1 in [(1.00, 2.50), (2.90, 4.00), (4.40, 5.50)]:
        fa, fb = int(round(s0 / frame_s)), int(round(s1 / frame_s))
        eff[fa:fb] = -16.0
        lead[fa:fb] = -15.0
        vo[fa:fb] = 1.0
        fconf[fa:fb] = 0.94

    segs_b = _split_island_at_breath_troughs(
        eff,
        vo,
        frame_s,
        int(round(1.00 / frame_s)),
        int(round(5.50 / frame_s)),
        loud_floor_db=-34.0,
        breath_floor_db=-42.0,
        lead_db=lead,
        fconf=fconf,
    )
    assert len(segs_b) == 2
    assert abs(segs_b[0][0] * frame_s - 1.00) <= 0.04
    assert abs(segs_b[0][1] * frame_s - 4.00) <= 0.04
    assert abs(segs_b[1][0] * frame_s - 4.40) <= 0.04
    assert abs(segs_b[1][1] * frame_s - 5.50) <= 0.04


def test_t2_2_allows_valley_onset_attack_inside_pre_release_window_while_guarding_pitch_droop() -> (
    None
):
    """[Fix T2-2] Detect genuine quarter-note valley+onset attacks in [0.34s, 0.68s] pre-release while suppressing droop."""
    # Part 1: Genuine valley + onset + changepoint attack 0.50s before release ([4.00, 5.60], attack at 5.10s)
    prof = _make_profile(duration_s=11.0, frame_s=0.02)
    n_stem = int(round(11.0 / 0.02))
    lead_db = [-55.0] * n_stem
    back_db = [-60.0] * n_stem
    _activate_vocal_span(prof, lead_db, back_db, 0.50, 1.50)
    _activate_vocal_span(prof, lead_db, back_db, 9.00, 10.00)
    lines = [
        Line(words=[Word(text="Start", start=0.50, end=1.50)]),
        Line(words=[Word(text="End", start=9.00, end=10.00)]),
    ]

    _activate_vocal_span(prof, lead_db, back_db, 4.00, 5.60, midi=62.0, lead_level_db=-14.0)
    # Local 5.5 dB valley + onset + word_changepoint attack at 5.10s (0.50s before 5.60s release!)
    f_att = int(round(5.10 / 0.02))
    for df in (-1, 0):
        lead_db[f_att + df] = -20.0
    prof.onset_strength[f_att] = 0.45
    prof.word_changepoint_score[f_att] = 2.10

    res_attack = reconcile_uncovered_foreground_lead_vocals(
        lines, prof, lead_levels_db=lead_db, backing_levels_db=back_db, stem_frame_s=0.02
    )
    assert len(res_attack.inserted_lines) == 1
    assert res_attack.inserted_lines[0].pulse_count == 2
    assert abs(float(res_attack.lines[1].words[1].start) - 5.10) <= 0.06

    # Part 2: Low-attack pitch droop 0.50s before release (no valley, low onset) stays 1 pulse
    prof_droop = _make_profile(duration_s=11.0, frame_s=0.02)
    lead_droop = [-55.0] * n_stem
    back_droop = [-60.0] * n_stem
    _activate_vocal_span(prof_droop, lead_droop, back_droop, 0.50, 1.50)
    _activate_vocal_span(prof_droop, lead_droop, back_droop, 9.00, 10.00)
    _activate_vocal_span(
        prof_droop, lead_droop, back_droop, 4.00, 5.10, midi=62.0, lead_level_db=-14.0
    )
    _activate_vocal_span(
        prof_droop, lead_droop, back_droop, 5.10, 5.60, midi=59.0, lead_level_db=-14.0
    )
    for f in range(int(round(5.08 / 0.02)), int(round(5.14 / 0.02))):
        prof_droop.note_step_st[f] = 3.0

    res_droop = reconcile_uncovered_foreground_lead_vocals(
        lines,
        prof_droop,
        lead_levels_db=lead_droop,
        backing_levels_db=back_droop,
        stem_frame_s=0.02,
    )
    assert len(res_droop.inserted_lines) == 1
    assert res_droop.inserted_lines[0].pulse_count == 1


def test_t2_3_sanitizes_neginf_and_nan_stem_db_without_nan_or_inf_metrics() -> None:
    """[Fix T2-3] Silent `-inf` / `NaN` stem dB frames must never yield `NaN` or `+inf` outputs."""
    prof = _make_profile(duration_s=11.0, frame_s=0.02)
    n_stem = int(round(11.0 / 0.02))
    lead_db = [-math.inf] * n_stem
    back_db = [-math.inf] * n_stem
    prof.eff_db[0] = float("nan")
    prof.eff_db[1] = -math.inf

    _activate_vocal_span(prof, lead_db, back_db, 0.50, 1.50, back_level_db=-math.inf)
    _activate_vocal_span(prof, lead_db, back_db, 8.50, 9.50, back_level_db=-math.inf)
    _activate_vocal_span(
        prof, lead_db, back_db, 3.50, 5.60, lead_level_db=-15.0, back_level_db=-math.inf
    )
    lead_db[10] = float("nan")
    back_db[int(round(4.00 / 0.02))] = float("nan")

    lines = [
        Line(words=[Word(text="One", start=0.50, end=1.50)]),
        Line(words=[Word(text="Two", start=8.50, end=9.50)]),
    ]
    res = reconcile_uncovered_foreground_lead_vocals(
        lines, prof, lead_levels_db=lead_db, backing_levels_db=back_db, stem_frame_s=0.02
    )
    assert len(res.inserted_lines) == 1
    rec = res.inserted_lines[0]
    assert math.isfinite(rec.lead_minus_backing_db)
    assert math.isfinite(rec.mean_f0_confidence)
    assert all(
        w.start is not None
        and w.end is not None
        and math.isfinite(w.start)
        and math.isfinite(w.end)
        for w in res.lines[1].words
    )


def test_t2_4_clamps_path2_vocable_pulses_inside_hard_neighbor_bounds_with_zero_overlap() -> None:
    """[Fix T2-4] Path 2 vocable pulses are strictly clamped inside `[prev_end + 0.02, next_start - 0.02]`."""
    prof = _make_profile(duration_s=9.0, frame_s=0.02)
    n_stem = int(round(9.0 / 0.02))
    lead_db = [-55.0] * n_stem
    back_db = [-60.0] * n_stem

    # Gap [1.50, 5.00] (3.50s >= 3.20s raw gap), vocable active all the way through [1.50, 5.00],
    # plus a tiny late re-onset at 4.90s that leaves <0.12s before 4.98s (`5.00 - 0.02`)!
    _activate_vocal_span(prof, lead_db, back_db, 0.40, 1.50)
    _activate_vocal_span(prof, lead_db, back_db, 1.50, 5.00, midi=60.0, lead_level_db=-14.0)
    _activate_vocal_span(prof, lead_db, back_db, 5.00, 6.20)
    f_late = int(round(4.56 / 0.02))
    lead_db[f_late - 1] = -21.0
    lead_db[f_late] = -21.0
    prof.onset_strength[f_late] = 0.55
    prof.word_changepoint_score[f_late] = 2.40

    lines = [
        Line(words=[Word(text="First", start=0.40, end=1.50)]),
        Line(words=[Word(text="Next", start=5.00, end=6.20)]),
    ]
    res = reconcile_uncovered_foreground_lead_vocals(
        lines, prof, lead_levels_db=lead_db, backing_levels_db=back_db, stem_frame_s=0.02
    )
    assert len(res.inserted_lines) == 1
    voc_words = res.lines[1].words
    assert float(voc_words[0].start) >= 1.52
    assert float(voc_words[-1].end) <= 4.98
    assert not voc_words[-1].text.endswith(",")
    for w_a, w_b in zip(voc_words, voc_words[1:], strict=False):
        assert float(w_a.end) <= float(w_b.start)
    for w in voc_words:
        assert (float(w.end) - float(w.start)) >= 0.12 - 1e-6


def test_t2_5_preserves_untimed_and_overlapping_dual_lane_input_line_order() -> None:
    """[Fix T2-5] Existing untimed headers/markers and overlapping dual-lane lines must never be reordered."""
    prof = _make_profile(duration_s=12.0, frame_s=0.02)
    n_stem = int(round(12.0 / 0.02))
    lead_db = [-55.0] * n_stem
    back_db = [-60.0] * n_stem

    for s0, s1 in ((0.40, 1.30), (2.00, 3.20), (3.80, 4.90), (6.30, 8.20)):
        _activate_vocal_span(prof, lead_db, back_db, s0, s1)
    for w_t, s0, s1 in (
        ("wake", 0.40, 0.82),
        ("up", 0.85, 1.30),
        ("stay", 2.00, 3.20),
        ("hold", 3.80, 4.30),
        ("fast", 4.35, 4.90),
        ("lead", 6.50, 8.00),
        ("echo", 6.30, 7.90),
    ):
        _inject_ctc_word(prof, w_t, s0, s1)

    u_intro = Line(words=[Word(text="[Intro]")])
    l1 = Line(words=[Word(text="Stay", start=2.00, end=3.20)])
    u_mid = Line(words=[Word(text="[Chorus]")])
    # Intentional editorial order: primary lead line (6.50) BEFORE overlapping backing echo line (6.30)
    l2_lead = Line(words=[Word(text="Lead", start=6.50, end=8.00, role="lead")])
    l2_back = Line(words=[Word(text="Echo", start=6.30, end=7.90, role="backing", acoustic_lane=1)])
    u_outro = Line(words=[Word(text="[Outro]")])
    orig_lines = [u_intro, l1, u_mid, l2_lead, l2_back, u_outro]

    asr_doc = {
        "chunks": [
            {"text": "Wake", "start": 0.40, "end": 0.82},
            {"text": "up", "start": 0.85, "end": 1.30},
            {"text": "Stay", "start": 2.00, "end": 3.20},
            {"text": "Hold", "start": 3.80, "end": 4.30},
            {"text": "fast", "start": 4.35, "end": 4.90},
            {"text": "Lead", "start": 6.50, "end": 8.00},
        ]
    }
    res = reconcile_uncovered_foreground_lead_vocals(
        orig_lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.02,
        asr_doc=asr_doc,
    )
    assert [x.text for x in res.inserted_lines] == ["Wake up", "Hold fast"]
    # Exact order: [u_intro, "Wake up", l1, u_mid, "Hold fast", l2_lead, l2_back, u_outro]
    out_texts = [" ".join(w.text for w in ln.words) for ln in res.lines]
    assert out_texts == [
        "[Intro]",
        "Wake up",
        "Stay",
        "[Chorus]",
        "Hold fast",
        "Lead",
        "Echo",
        "[Outro]",
    ]


def test_t2_6_unicode_curly_quote_editorial_decoupling_in_dp_lcs_and_reconciler() -> None:
    """[Fix T2-6] Nested Unicode curly quotes `'“(Stay'` / `'here,)”'` match DP-LCS without false re-insertion."""
    prof = _make_profile(duration_s=8.0, frame_s=0.02)
    n_stem = int(round(8.0 / 0.02))
    lead_db = [-55.0] * n_stem
    back_db = [-60.0] * n_stem

    _activate_vocal_span(prof, lead_db, back_db, 1.80, 3.20)
    _activate_vocal_span(prof, lead_db, back_db, 5.50, 6.80)
    for w_t, s0, s1 in (
        ("stay", 1.80, 2.25),
        ("right", 2.28, 2.70),
        ("here", 2.72, 3.20),
        ("walk", 5.50, 6.10),
        ("on", 6.12, 6.80),
    ):
        _inject_ctc_word(prof, w_t, s0, s1)

    # Line 1 was timed slightly early [0.60, 1.50] while sung audio sits in [1.80, 3.20];
    # DP-LCS must still match curly-quoted words to ASR chunks so [1.80, 3.20] is NOT duplicated!
    curly_lines = [
        Line(
            words=[
                Word(text="“(Stay", start=0.60, end=0.90),
                Word(text="right", start=0.92, end=1.20),
                Word(text="here,)”", start=1.22, end=1.50),
            ]
        ),
        Line(
            words=[Word(text="Walk", start=5.50, end=6.10), Word(text="on", start=6.12, end=6.80)]
        ),
    ]
    asr_doc = {
        "chunks": [
            {"text": "Stay", "start": 1.80, "end": 2.25},
            {"text": "right", "start": 2.28, "end": 2.70},
            {"text": "here", "start": 2.72, "end": 3.20},
            {"text": "Walk", "start": 5.50, "end": 6.10},
            {"text": "on", "start": 6.12, "end": 6.80},
        ]
    }
    res = reconcile_uncovered_foreground_lead_vocals(
        curly_lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.02,
        asr_doc=asr_doc,
    )
    assert len(res.inserted_lines) == 0


def test_t2_7_one_to_two_split_overlap_guard_and_digit_accent_handling() -> None:
    """[Fix T2-7] Guard 1->2 split overlaps (<0.03*m -> review_only; >=0.03*m -> non-overlapping) and digits/accents."""
    assert _latin_alpha_key("“(café,)”") == "cafe"
    assert _latin_alpha_key("señor!") == "senor"

    # Direct boundary check on _apply_casing_and_wrappers for asymmetric 1 -> 2 splits on tight 60ms span
    for toks in (["a", "stranger"], ["stranger", "a"]):
        split_w = _apply_casing_and_wrappers(
            [Word(text="(wrong,)", start=1.80, end=1.86)],
            toks,
            is_line_start=False,
        )
        assert len(split_w) == 2
        assert float(split_w[0].start) == 1.80
        assert float(split_w[0].end) <= float(split_w[1].start)
        assert float(split_w[1].end) == 1.86
        assert float(split_w[0].end) > float(split_w[0].start)
        assert float(split_w[1].end) > float(split_w[1].start)

    # Narrow 1 -> 2 span (0.04s < 0.06s = 0.03 * 2): must downgrade to review_only (applied=False)
    prof = _make_profile(duration_s=7.0, frame_s=0.02)
    sung = [
        ("at", 0.40, 0.75),
        ("the", 0.78, 1.10),
        ("café", 1.15, 1.70),
        ("you", 1.80, 2.05),
        ("are", 2.06, 2.32),
        ("here", 2.38, 2.75),
        ("two", 2.80, 3.20),
        ("miles", 3.25, 3.70),
        ("away", 3.75, 4.25),
    ]
    for txt, s0, s1 in sung:
        _inject_ctc_word(prof, _latin_alpha_key(txt), s0, s1, char_lp=-0.05, blank_lp=-2.90)
    asr_doc = {"chunks": [{"text": txt, "start": s0, "end": s1} for txt, s0, s1 in sung]}

    # Notice:
    # - "cafe" vs "café" -> NFKD accent orthographic match (NOT a discrepancy, acts as left anchor!)
    # - "2" vs "two" (with left_eq=1 "here" and right_eq=2 "miles away") -> digit blacklist (NOT a discrepancy!)
    # - "it" [1.80, 1.84] (0.04s < 0.06s) vs "you are" (1 -> 2 split) -> flagged review_only, NOT auto-applied!
    narrow_line = Line(
        words=[
            Word(text="at", start=0.40, end=0.75),
            Word(text="the", start=0.78, end=1.10),
            Word(text="cafe", start=1.15, end=1.70),
            Word(text="it", start=1.80, end=1.84),
            Word(text="here", start=2.38, end=2.75),
            Word(text="2", start=2.80, end=3.20),
            Word(text="miles", start=3.25, end=3.70),
            Word(text="away", start=3.75, end=4.25),
        ]
    )
    res_narrow = audit_lyric_discrepancies_with_asr_ctc(
        [narrow_line], prof, asr_doc, apply_high_confidence_repairs=True
    )
    # Neither "cafe"/"café" nor "2"/"two" may appear in suggestions; only "it" -> "you are" as review_only
    assert all(s.lrc_text not in ("cafe", "2") for s in res_narrow.suggestions)
    it_suggs = [s for s in res_narrow.suggestions if s.lrc_text == "it"]
    assert len(it_suggs) == 1
    assert it_suggs[0].confidence_tier == "review_only"
    assert it_suggs[0].applied is False
    assert res_narrow.repaired_count == 0

    # Wide enough 1 -> 2 span ([1.80, 1.86] = 0.06s >= 0.03 * 2): auto_repair applies cleanly without overlap!
    wide_line = Line(
        words=[
            Word(text="at", start=0.40, end=0.75),
            Word(text="the", start=0.78, end=1.10),
            Word(text="café", start=1.15, end=1.70),
            Word(text="it", start=1.80, end=1.86),
            Word(text="here", start=2.38, end=2.75),
            Word(text="2", start=2.80, end=3.20),
            Word(text="miles", start=3.25, end=3.70),
            Word(text="away", start=3.75, end=4.25),
        ]
    )
    res_wide = audit_lyric_discrepancies_with_asr_ctc(
        [wide_line], prof, asr_doc, apply_high_confidence_repairs=True
    )
    assert len(res_wide.suggestions) == 1
    assert res_wide.suggestions[0].confidence_tier == "auto_repair"
    assert res_wide.suggestions[0].applied is True
    assert res_wide.repaired_count == 1
    rep_w = res_wide.lines[0].words
    assert [w.text for w in rep_w[3:5]] == ["you", "are"]
    for w_prev, w_cur in zip(rep_w, rep_w[1:], strict=False):
        assert float(w_prev.end) <= float(w_cur.start)


def test_s4_redteam_nan_inf_none_and_ragged_profile_defenses() -> None:
    """[Fixes S4-1..S4-7] Red-Team Suite 4 regression suite: NaN/Inf/+100/ragged CTC, None floors/duration, short aux arrays."""
    import dataclasses
    import warnings

    # S4-1: NaN in ctc_char_log_posteriors must NEVER emit NaN ctc_llr / peaks in audit_lyric_discrepancies_with_asr_ctc
    prof_aud = _make_profile(duration_s=6.0, frame_s=0.02)
    sung = [
        ("where", 0.40, 0.80),
        ("you", 0.82, 1.18),
        ("help", 1.20, 1.72),
        ("you're", 1.80, 2.32),
        ("a", 2.35, 2.55),
        ("waste", 2.58, 3.25),
    ]
    for txt, s0, s1 in sung:
        _inject_ctc_word(prof_aud, txt, s0, s1, char_lp=-0.06, blank_lp=-2.80)
    assert prof_aud.ctc_char_log_posteriors is not None
    prof_aud.ctc_char_log_posteriors["i"][100] = float("nan")
    prof_aud.ctc_char_log_posteriors["y"][101] = float("inf")
    prof_aud.ctc_char_log_posteriors["z"] = [-2.0] * 12  # ragged short column!
    asr_aud = {"chunks": [{"text": txt, "start": s0, "end": s1} for txt, s0, s1 in sung]}
    ln_aud = Line(
        words=[
            Word(text="Where", start=0.40, end=0.80),
            Word(text="you", start=0.82, end=1.18),
            Word(text="help,", start=1.20, end=1.72),
            Word(text="it's", start=1.80, end=2.32),
            Word(text="a", start=2.35, end=2.55),
            Word(text="waste", start=2.58, end=3.25),
        ]
    )
    res_aud = audit_lyric_discrepancies_with_asr_ctc([ln_aud], prof_aud, asr_aud)
    for sg in res_aud.suggestions:
        assert math.isfinite(sg.ctc_llr)
        assert math.isfinite(sg.context_ctc_llr)
        assert math.isfinite(sg.subspan_ctc_llr)
        assert math.isfinite(sg.lrc_unique_char_peak)
        assert math.isfinite(sg.asr_unique_char_peak)

    # S4-2..S4-7: duration=None, breath_floor_db=None, loud_floor_db=NaN, +100.0 CTC overflow,
    # short/ragged CTC columns, NaN f0_confidence, and short auxiliary arrays (< NF)
    prof_rec = _make_profile(duration_s=11.0, frame_s=0.02)
    nf = prof_rec.num_frames
    lead_db = [-55.0] * nf
    back_db = [-60.0] * nf
    _activate_vocal_span(prof_rec, lead_db, back_db, 0.50, 1.50)
    _activate_vocal_span(prof_rec, lead_db, back_db, 3.80, 5.80)
    _activate_vocal_span(prof_rec, lead_db, back_db, 8.50, 9.50)
    assert prof_rec.ctc_char_log_posteriors is not None
    prof_rec.ctc_char_log_posteriors["a"][225] = 100.0  # S4-4 overflow probe
    prof_rec.f0_confidence[225] = float("nan")  # S4-6 NaN fail-open probe
    lines_rec = [
        Line(words=[Word(text="Start", start=0.50, end=1.50)]),
        Line(words=[Word(text="End", start=8.50, end=9.50)]),
    ]

    prof_mut = dataclasses.replace(
        prof_rec,
        duration=None,  # type: ignore[arg-type]
        breath_floor_db=None,  # type: ignore[arg-type]
        loud_floor_db=float("nan"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_mut = reconcile_uncovered_foreground_lead_vocals(
            lines_rec,
            prof_mut,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
            stem_frame_s=0.02,
        )
    for ins in res_mut.inserted_lines:
        assert math.isfinite(ins.mean_f0_confidence)
        assert math.isfinite(ins.lead_minus_backing_db)
    for ln_out in res_mut.lines:
        for w_out in ln_out.words:
            if w_out.confidence is not None:
                assert math.isfinite(float(w_out.confidence))

    # S4-5 & S4-7: short ragged CTC + short auxiliary arrays (`len=30 < NF=550`)
    prof_short = dataclasses.replace(
        prof_rec,
        f0_voiced=[True] * 30,
        f0_confidence=[0.92] * 30,
        onset_strength=[0.2] * 20,
        ctc_char_log_posteriors={"_": [-0.1] * 25, "a": [-1.0] * 25, "h": [-1.0] * 10},
    )
    res_short = reconcile_uncovered_foreground_lead_vocals(
        lines_rec,
        prof_short,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.02,
    )
    assert len(res_short.lines) >= 2
