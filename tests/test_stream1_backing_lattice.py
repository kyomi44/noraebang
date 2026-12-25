"""Hermetic unit tests for SP-3 (`deepcuts.stream1_backing_lattice`).

All tests are 100% synthetic and self-contained (zero filesystem, network, or external cache reads)
and exercise all four SP-3 pillars plus strict `+/-12 dB` `float32` gain invariance, editorial
domain decoupling, `+12 dB` unison-bleed immunity, dirty `NaN`/`Inf` array safety, and per-lane
interval monotonicity contracts.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import warnings

import numpy as np

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.models import Line, Word
from deepcuts.stream1_backing_lattice import (
    Stream1LatticeConfig,
    build_song_phrase_inventory,
    resolve_stream1_and_uncovered_islands,
)

_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_VOWELS = frozenset("aeiouy")


def _empty_ctc_log_posteriors(nf: int) -> dict[str, list[float]]:
    """Initialize blank-dominant log-posterior matrix across `a-z`, `'`, ` `, and `_`."""
    ctc: dict[str, list[float]] = {ch: [-9.5] * nf for ch in _ALPHABET}
    ctc["'"] = [-10.0] * nf
    ctc[" "] = [-7.0] * nf
    ctc["_"] = [-0.02] * nf
    return ctc


def _paint_phrase_ctc_and_acoustics(
    buf: dict,
    *,
    t0: float,
    t1: float,
    phrase: str,
    peak_db: float = -14.0,
    base_midi: float = 64.0,
    char_prob: float = 0.72,
    stop_gap_rel: tuple[float, float] | None = None,
) -> None:
    """Paint synthetic articulated singing + character CTC posteriors into `[t0, t1]`."""
    fs = float(buf["frame_s"])
    eff_db = buf["eff_db"]
    levels_db = buf["levels_db"]
    flux = buf["articulatory_flux"]
    onset = buf["onset_strength"]
    wcp = buf["word_changepoint_score"]
    sbr = buf["sbr_weights"]
    coh = buf["cross_stem_coherence"]
    sib = buf["sibilant_ratio"]
    active = buf["active"]
    f0_voiced = buf["f0_voiced"]
    f0_hz = buf["f0_hz"]
    f0_midi = buf["f0_midi"]
    f0_conf = buf["f0_confidence"]
    ctc = buf["ctc_char_log_posteriors"]
    nf = len(eff_db)
    fa = max(0, min(nf - 2, int(round(t0 / fs))))
    fb = max(fa + 2, min(nf, int(round(t1 / fs))))
    span_f = fb - fa
    words = [w for w in phrase.lower().split() if w]
    raw_chars = [ch for ch in phrase.lower() if ("a" <= ch <= "z") or ch == " "]
    if not raw_chars:
        return
    # Interleave CTC blank `_` transitions between characters (mandatory for double letters like "all")
    chars: list[str] = []
    for ch in raw_chars:
        chars.append(ch)
        chars.append("_")

    for k in range(span_f):
        f = fa + k
        rel = k / float(max(1, span_f))
        if stop_gap_rel is not None and stop_gap_rel[0] <= rel <= stop_gap_rel[1]:
            # Voiceless intra-phrase stop closure (e.g. /t/ before "it")
            eff_db[f] = peak_db - 28.0
            levels_db[f] = peak_db - 26.0
            flux[f] = 2.0
            f0_voiced[f] = False
            f0_midi[f] = 0.0
            f0_conf[f] = 0.1
            continue

        # Modulate pitch and amplitude across syllables so it is unmistakably articulated singing
        mod_db = 2.4 * math.sin(2.0 * math.pi * max(2, len(words)) * rel)
        eff_db[f] = peak_db + mod_db
        levels_db[f] = peak_db + 1.5 + mod_db
        sbr[f] = 0.85
        coh[f] = 0.15
        active[f] = True
        f0_voiced[f] = True
        midi_val = base_midi + 2.2 * math.sin(2.0 * math.pi * 1.5 * rel)
        f0_midi[f] = midi_val
        f0_hz[f] = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
        f0_conf[f] = 0.92

        c_idx = min(len(chars) - 1, int(rel * len(chars)))
        ch = chars[c_idx]
        flux[f] = 9.5 if ch not in _VOWELS else 4.8
        if k == 0 or (c_idx > 0 and chars[c_idx - 1] == " " and ch != " "):
            onset[f] = 2.8
            wcp[f] = 3.2
        else:
            onset[f] = max(onset[f], 0.4)
            wcp[f] = max(wcp[f], 0.5)
        if ch in ("s", "z"):
            sib[f] = 0.24

        if ch in ctc:
            rem_p = max(1e-4, 1.0 - char_prob)
            for other in ctc:
                if other == ch:
                    ctc[other][f] = math.log(char_prob)
                elif other == "_":
                    ctc[other][f] = math.log(0.75 * rem_p)
                else:
                    ctc[other][f] = math.log(0.25 * rem_p / 27.0)


def _make_blank_profile(duration_s: float, fs: float = 0.02, floor_db: float = -52.0) -> dict:
    nf = int(round(duration_s / fs))
    return {
        "duration": duration_s,
        "frame_s": fs,
        "levels_db": [floor_db] * nf,
        "eff_db": [floor_db - 2.0] * nf,
        "sbr_weights": [0.45] * nf,
        "active": [False] * nf,
        "onset_strength": [0.05] * nf,
        "breath_floor_db": floor_db + 8.0,
        "loud_floor_db": floor_db + 24.0,
        "articulatory_flux": [0.4] * nf,
        "word_changepoint_score": [0.1] * nf,
        "f0_voiced": [False] * nf,
        "f0_hz": [0.0] * nf,
        "f0_midi": [0.0] * nf,
        "f0_confidence": [0.0] * nf,
        "f0_source": "synthetic",
        "sibilant_ratio": [0.01] * nf,
        "cross_stem_coherence": [0.10] * nf,
        "ctc_char_log_posteriors": _empty_ctc_log_posteriors(nf),
    }


def _finalize_profile(buf: dict) -> TrackAcousticProfile:
    return TrackAcousticProfile(**buf)


def _shift_gain_f32(prof: TrackAcousticProfile, gain_db: float) -> TrackAcousticProfile:
    g32 = np.float32(gain_db)
    return dataclasses.replace(
        copy.copy(prof),
        eff_db=(np.asarray(prof.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
        levels_db=(np.asarray(prof.levels_db, dtype=np.float32) + g32).astype(float).tolist(),
        breath_floor_db=float(np.float32(prof.breath_floor_db) + g32),
        loud_floor_db=float(np.float32(prof.loud_floor_db) + g32),
    )


def _inject_unison_bleed_plus_12db(
    lead_prof: TrackAcousticProfile,
    backing_prof: TrackAcousticProfile,
) -> TrackAcousticProfile:
    sh_lead = _shift_gain_f32(lead_prof, +12.0)
    nf = min(sh_lead.num_frames, backing_prof.num_frames)
    l_lvl = np.asarray(sh_lead.levels_db[:nf], dtype=np.float64)
    b_lvl = np.asarray(backing_prof.levels_db[:nf], dtype=np.float64)
    lead_dom = l_lvl >= b_lvl
    mix_eff = np.maximum(sh_lead.eff_db[:nf], backing_prof.eff_db[:nf]).tolist()
    mix_lvl = (
        10.0 * np.log10(np.power(10.0, l_lvl / 10.0) + np.power(10.0, b_lvl / 10.0))
    ).tolist()
    mix_ctc: dict[str, list[float]] = {}
    assert sh_lead.ctc_char_log_posteriors and backing_prof.ctc_char_log_posteriors
    for k, b_col in backing_prof.ctc_char_log_posteriors.items():
        l_col = sh_lead.ctc_char_log_posteriors[k][:nf]
        mix_ctc[k] = np.where(lead_dom, l_col, b_col[:nf]).tolist()
    return dataclasses.replace(
        copy.copy(backing_prof),
        eff_db=mix_eff,
        levels_db=mix_lvl,
        articulatory_flux=np.where(
            lead_dom, sh_lead.articulatory_flux[:nf], backing_prof.articulatory_flux[:nf]
        ).tolist(),
        onset_strength=np.where(
            lead_dom, sh_lead.onset_strength[:nf], backing_prof.onset_strength[:nf]
        ).tolist(),
        word_changepoint_score=np.where(
            lead_dom,
            sh_lead.word_changepoint_score[:nf],
            backing_prof.word_changepoint_score[:nf],
        ).tolist(),
        sbr_weights=np.maximum(sh_lead.sbr_weights[:nf], backing_prof.sbr_weights[:nf]).tolist(),
        f0_voiced=[bool(sh_lead.f0_voiced[i] or backing_prof.f0_voiced[i]) for i in range(nf)],
        f0_midi=np.where(lead_dom, sh_lead.f0_midi[:nf], backing_prof.f0_midi[:nf]).tolist(),
        f0_confidence=np.maximum(
            sh_lead.f0_confidence[:nf], backing_prof.f0_confidence[:nf]
        ).tolist(),
        sibilant_ratio=np.where(
            lead_dom, sh_lead.sibilant_ratio[:nf], backing_prof.sibilant_ratio[:nf]
        ).tolist(),
        ctc_char_log_posteriors=mix_ctc,
    )


def _decorate_editorial(lines: list[Line], seed: int = 1) -> list[Line]:
    routes = ("auto", "sing", "keep")
    w_roles = ("lead", "backing", None)
    l_roles = ("lead", "backing", "mixed", None)
    out: list[Line] = []
    for li, ln in enumerate(lines):
        ws = []
        for wi, w in enumerate(ln.words):
            mod = (li + wi + seed) % 3
            if mod == 0:
                txt = f'"({w.text},)"'
            elif mod == 1:
                txt = f"[{w.text}?!]"
            else:
                txt = f"'{w.text}...'"
            ws.append(
                w.model_copy(
                    update={
                        "text": txt,
                        "role": w_roles[(li + wi) % len(w_roles)],
                        "audio_route": routes[(li + wi + seed) % len(routes)],
                    }
                )
            )
        out.append(
            ln.model_copy(
                update={
                    "words": ws,
                    "role": l_roles[li % len(l_roles)],
                    "audio_route": routes[(li + seed) % len(routes)],
                }
            )
        )
    return out


def _timed_line(text: str, t0: float, t1: float) -> Line:
    toks = text.split()
    step = (t1 - t0) / max(1, len(toks))
    return Line(
        words=[
            Word(text=tok, start=round(t0 + i * step, 3), end=round(t0 + (i + 1) * step, 3))
            for i, tok in enumerate(toks)
        ]
    )


def _assert_lane_contracts(lines: list[Line], dur_s: float) -> None:
    prev_s0 = 0.0
    prev_s1 = 0.0
    for ln in lines:
        assert ln.words
        for w in ln.words:
            assert w.start is not None and w.end is not None
            assert math.isfinite(w.start) and math.isfinite(w.end)
            assert w.end > w.start
            assert w.start >= 0.0 and w.end <= dur_s + 1e-6
            if w.role == "backing" or w.acoustic_lane == 1 or ln.role == "backing":
                assert w.start >= prev_s1 - 1e-6
                prev_s1 = w.end
            else:
                assert w.start >= prev_s0 - 1e-6
                prev_s0 = w.end


def test_unison_shadow_bleed_and_wordless_pad_suppression() -> None:
    """Pillar 1: Suppresses synchronous unison/harmony double-tracking (even at +12 dB bleed),
    wordless synth/vocal pads, and unvoiced noise bursts with zero false backing insertions.
    """
    dur = 18.0
    v_buf = _make_blank_profile(dur)
    l_buf = _make_blank_profile(dur)
    b_buf = _make_blank_profile(dur)

    l1 = _timed_line("Hold on to your home", 2.0, 4.4)
    l2 = _timed_line("Running through the night", 6.0, 8.8)
    for phrase, s0, e0 in (
        ("hold on to your home", 2.0, 4.4),
        ("running through the night", 6.0, 8.8),
    ):
        _paint_phrase_ctc_and_acoustics(v_buf, phrase=phrase, t0=s0, t1=e0)
        _paint_phrase_ctc_and_acoustics(l_buf, phrase=phrase, t0=s0, t1=e0)

    # Add a wordless steady-F0 synth/vocal pad on `backing.wav` at [10.5 .. 13.0s] (no consonants!)
    fs = 0.02
    for f in range(int(10.5 / fs), int(13.0 / fs)):
        b_buf["eff_db"][f] = -14.0
        b_buf["levels_db"][f] = -13.0
        b_buf["sbr_weights"][f] = 0.80
        b_buf["f0_voiced"][f] = True
        b_buf["f0_midi"][f] = 67.0
        b_buf["f0_confidence"][f] = 0.95
        b_buf["articulatory_flux"][f] = 0.6
        b_buf["ctc_char_log_posteriors"]["o"][f] = math.log(0.75)
        b_buf["ctc_char_log_posteriors"]["_"][f] = math.log(0.20)

    # Add an unvoiced percussive burst on `backing.wav` at [14.2 .. 15.1s] (`f0_voiced == False`)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase="hold on to your home", t0=14.2, t1=15.1)
    for f in range(int(14.2 / fs), int(15.1 / fs)):
        b_buf["f0_voiced"][f] = False
        b_buf["f0_confidence"][f] = 0.0
        v_buf["f0_voiced"][f] = False

    vp = _finalize_profile(v_buf)
    lp = _finalize_profile(l_buf)
    bp = _finalize_profile(b_buf)
    bp_bleed = _inject_unison_bleed_plus_12db(lp, bp)

    res = resolve_stream1_and_uncovered_islands(
        [l1, l2],
        [l1, l2],
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp_bleed,
    )
    assert res.stream1_lines == []
    assert res.recovered_backing_events == ()
    reasons = {sp.reason for sp in res.suppressed_backing_spans}
    assert "unison_harmony_shadow" in reasons
    assert "wordless_vocal_or_backing_pad" in reasons
    _assert_lane_contracts(res.lines, dur)


def test_unsung_phantom_parenthetical_dropped_vs_real_echo_preserved() -> None:
    """Pillar 1: Drops unsung Official trailing echo parentheticals (clean & +12 dB bleed) while
    preserving genuinely sung trailing echoes.
    """
    dur = 18.0
    v_buf = _make_blank_profile(dur)
    l_buf = _make_blank_profile(dur)
    b_buf = _make_blank_profile(dur)

    # Line 1: "Table by the door (table by the door)" — sung ONCE on lead at [2.0..4.2s], silent after!
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="table by the door", t0=2.0, t1=4.2)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="table by the door", t0=2.0, t1=4.2)
    off_l1 = Line(
        words=[
            Word(text="Table", start=2.0, end=2.6),
            Word(text="by", start=2.6, end=3.0),
            Word(text="the", start=3.0, end=3.4),
            Word(text="door", start=3.4, end=4.2),
            Word(text="(table", start=4.2, end=4.3),
            Word(text="by", start=4.3, end=4.4),
            Word(text="the", start=4.4, end=4.5),
            Word(text="door)", start=4.5, end=4.6),
        ]
    )
    s0_l1 = _timed_line("Table by the door", 2.0, 4.2)

    # Line 2: "Take what is mine (mine)" — lead at [9.0..11.2s], real backing echo "(mine)" at [11.6..12.4s]!
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="take what is mine", t0=9.0, t1=11.2)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="take what is mine", t0=9.0, t1=11.2)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="mine", t0=11.6, t1=12.4)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase="mine", t0=11.6, t1=12.4)
    off_l2 = Line(
        words=[
            Word(text="Take", start=9.0, end=9.5),
            Word(text="what", start=9.5, end=10.0),
            Word(text="is", start=10.0, end=10.5),
            Word(text="mine", start=10.5, end=11.2),
            Word(text="(mine)", start=11.6, end=12.4),
        ]
    )
    s0_l2 = _timed_line("Take what is mine", 9.0, 11.2)

    vp = _finalize_profile(v_buf)
    lp = _finalize_profile(l_buf)
    bp = _finalize_profile(b_buf)

    for b_test in (bp, _inject_unison_bleed_plus_12db(lp, bp)):
        res = resolve_stream1_and_uncovered_islands(
            [off_l1, off_l2],
            [s0_l1, s0_l2],
            vocals_prof=vp,
            lead_prof=lp,
            backing_prof=b_test,
        )
        assert len(res.stream1_lines) == 1
        assert [w.text for w in res.stream1_lines[0].words] == ["(mine)"]
        assert any(
            sp.reason == "unsung_phantom_parenthetical" for sp in res.suppressed_backing_spans
        )
        assert any(ep.get("kind") == "unsung_phantom_parenthetical" for ep in res.elided_provenance)


def test_blank_stripped_ctc_template_callout_recovery_and_echo_reanchoring() -> None:
    """Pillar 2: Re-anchors an echo-displaced Stream-0 call onto its primary utterance and recovers
    the omitted independent `backing.wav` dub echo (bridging intra-phrase voiceless stop closures)
    with `role='backing'` and `acoustic_lane=1`, plus bit-exact gain & editorial invariance.
    """
    dur = 18.0
    v_buf = _make_blank_profile(dur)
    l_buf = _make_blank_profile(dur)
    b_buf = _make_blank_profile(dur)

    l_prev = _timed_line("When you wake at night", 1.0, 3.2)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="when you wake at night", t0=1.0, t1=3.2)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="when you wake at night", t0=1.0, t1=3.2)

    # Primary call "Or lose it!" at [3.8..5.0s] (with a 160ms stop-closure gap before "it"),
    # and omitted backing dub echo "(Or lose it)" at [9.4..10.6s] on `backing.wav`!
    _paint_phrase_ctc_and_acoustics(
        v_buf,
        phrase="or lose it",
        t0=3.8,
        t1=5.0,
        stop_gap_rel=(0.58, 0.71),
    )
    _paint_phrase_ctc_and_acoustics(
        l_buf,
        phrase="or lose it",
        t0=3.8,
        t1=5.0,
        stop_gap_rel=(0.58, 0.71),
    )
    _paint_phrase_ctc_and_acoustics(
        v_buf,
        phrase="or lose it",
        t0=9.4,
        t1=10.6,
        stop_gap_rel=(0.58, 0.71),
    )
    _paint_phrase_ctc_and_acoustics(
        b_buf,
        phrase="or lose it",
        t0=9.4,
        t1=10.6,
        stop_gap_rel=(0.58, 0.71),
    )

    l_next = _timed_line("Hold steady through the storm", 13.0, 16.0)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="hold steady through the storm", t0=13.0, t1=16.0)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="hold steady through the storm", t0=13.0, t1=16.0)

    # Simulate one-shot alignment having misaligned the single Official copy onto the 9.4s backing echo!
    l_displaced = _timed_line("Or lose it!", 9.4, 10.6)
    off_lines = [l_prev, l_displaced, l_next]
    s0_lines = [ln.model_copy(deep=True) for ln in off_lines]

    vp = _finalize_profile(v_buf)
    lp = _finalize_profile(l_buf)
    bp = _finalize_profile(b_buf)

    h_inv = build_song_phrase_inventory(off_lines, s0_lines)
    h_dec = build_song_phrase_inventory(
        _decorate_editorial(off_lines, 2), _decorate_editorial(s0_lines, 5)
    )
    assert [t.tokens for t in h_inv] == [t.tokens for t in h_dec]

    res = resolve_stream1_and_uncovered_islands(
        off_lines,
        s0_lines,
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
    )
    assert len(res.stream1_lines) == 1
    callout = res.stream1_lines[0]
    assert callout.role == "backing"
    assert callout.text == "(Or lose it)"
    assert all(w.role == "backing" and w.acoustic_lane == 1 for w in callout.words)
    assert 9.2 <= float(callout.start) <= 9.7
    # And Stream-0 line 1 was re-anchored onto the primary [3.8..5.0s] utterance!
    assert 3.6 <= float(res.stream0_lines[1].start) <= 4.1
    assert res.recovered_backing_events[0].kind == "ctc_template_callout"
    assert res.recovered_backing_events[0].acoustic_lane == "backing"

    # Bit-exact +/-12 dB float32 stem-gain invariance
    base_sig = [
        (w.text, w.start, w.end, w.role, w.acoustic_lane) for ln in res.lines for w in ln.words
    ]
    for g_db in (-12.0, +12.0):
        res_g = resolve_stream1_and_uncovered_islands(
            off_lines,
            s0_lines,
            vocals_prof=_shift_gain_f32(vp, g_db),
            lead_prof=_shift_gain_f32(lp, g_db),
            backing_prof=_shift_gain_f32(bp, g_db),
        )
        assert [
            (w.text, w.start, w.end, w.role, w.acoustic_lane)
            for ln in res_g.lines
            for w in ln.words
        ] == base_sig

    # Bit-exact editorial decoration invariance (timestamps, backing events, and Stream-1 lane tags)
    res_ed = resolve_stream1_and_uncovered_islands(
        _decorate_editorial(off_lines, 3),
        _decorate_editorial(s0_lines, 7),
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
    )
    assert res_ed.recovered_backing_events == res.recovered_backing_events
    assert res_ed.stream1_lines == res.stream1_lines
    assert [(w.start, w.end, w.acoustic_lane) for ln in res_ed.lines for w in ln.words] == [
        (w.start, w.end, w.acoustic_lane) for ln in res.lines for w in ln.words
    ]
    _assert_lane_contracts(res.lines, dur)


def test_periodic_ostinato_ssm_pooling_full_vs_truncated_and_bleed_invariance() -> None:
    """Pillar 3: Pools CTC posteriors + local ASR votes across periodic ostinato cycles (weighting
    solo unmasked bars highest), replaces interleaved mondegreens, separates full vs truncated
    cycles, and stays invariant under +12 dB unison bleed.
    """
    period_s = 3.80
    n_cycles = 6
    dur = 30.0
    v_buf = _make_blank_profile(dur)
    l_buf = _make_blank_profile(dur)
    b_buf = _make_blank_profile(dur)

    full_phrase = "i want you to take a shot"
    trunc_phrase = "i want you to take"
    is_full_flags = [True, False, True, False, True, False]

    off_lines: list[Line] = []
    s0_lines: list[Line] = []
    asr_chunks: list[dict] = []

    for m in range(n_cycles):
        c_start = 2.0 + m * period_s
        if is_full_flags[m]:
            _paint_phrase_ctc_and_acoustics(
                b_buf,
                phrase=full_phrase,
                t0=c_start,
                t1=c_start + 3.15,
                char_prob=0.80 if m >= 4 else 0.45,
            )
            _paint_phrase_ctc_and_acoustics(
                v_buf,
                phrase=full_phrase,
                t0=c_start,
                t1=c_start + 3.15,
            )
        else:
            _paint_phrase_ctc_and_acoustics(
                b_buf,
                phrase=trunc_phrase,
                t0=c_start,
                t1=c_start + 1.65,
                char_prob=0.80 if m >= 4 else 0.45,
            )
            _paint_phrase_ctc_and_acoustics(
                v_buf,
                phrase=trunc_phrase,
                t0=c_start,
                t1=c_start + 1.65,
            )

        # Cycles 0..3 have overlapping lead vocals; cycles 4..5 are solo unmasked backing bars!
        if m < 4:
            lead_txt = "Waiting on the corner line"
            _paint_phrase_ctc_and_acoustics(
                l_buf,
                phrase=lead_txt.lower(),
                t0=c_start + 0.3,
                t1=c_start + 2.6,
                peak_db=-12.0,
                base_midi=60.0,
            )
            s0_ln = _timed_line(lead_txt, c_start + 0.3, c_start + 2.6)
            s0_lines.append(s0_ln)
            off_lines.append(s0_ln.model_copy(deep=True))

        # Interleave mondegreen "(I won't shoot you down)" on odd Official backing lines!
        if m < 5:
            b_sheet = "(I want you to take a shot)" if m % 2 == 0 else "(I won't shoot you down)"
            off_lines.append(_timed_line(b_sheet, c_start, c_start + 2.7))

    # Verbatim ASR captures the clean solo cycle at m=4
    for idx_w, tok in enumerate(full_phrase.split()):
        ws = 2.0 + 4 * period_s + idx_w * 0.36
        asr_chunks.append({"text": tok, "start": round(ws, 3), "end": round(ws + 0.32, 3)})

    # Also paint melodic F0/tract variation across each cycle so multi-feature autocorrelation locks onto period_s
    fs = 0.02
    for m in range(n_cycles):
        c_start = 2.0 + m * period_s
        for k_f in range(int(period_s / fs)):
            f_idx = min(len(b_buf["eff_db"]) - 1, int(round(c_start / fs)) + k_f)
            b_buf["shape_db"] = b_buf.get("shape_db") or [
                (0.0,) * 8 for _ in range(len(b_buf["eff_db"]))
            ]
            phase_ang = 2.0 * math.pi * (k_f / max(1.0, period_s / fs))
            b_buf["shape_db"][f_idx] = tuple(2.5 * math.sin(phase_ang + 0.4 * b) for b in range(8))

    vp = _finalize_profile(v_buf)
    lp = _finalize_profile(l_buf)
    bp = _finalize_profile(b_buf)

    res = resolve_stream1_and_uncovered_islands(
        off_lines,
        s0_lines,
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
        asr_chunks=asr_chunks,
    )
    assert len(res.stream1_lines) == n_cycles
    texts = [ln.text for ln in res.stream1_lines]
    assert texts == [
        "(I want you to take a shot)",
        "(I want you to take)",
        "(I want you to take a shot)",
        "(I want you to take)",
        "(I want you to take a shot)",
        "(I want you to take)",
    ]
    assert any(ep.get("kind") == "ostinato_mondegreen_replaced" for ep in res.elided_provenance)
    assert [ev.is_truncated_cycle for ev in res.recovered_backing_events] == [
        False,
        True,
        False,
        True,
        False,
        True,
    ]

    # +12 dB synthetic `lead -> backing` unison bleed must produce ZERO phantom extra tokens!
    res_bleed = resolve_stream1_and_uncovered_islands(
        off_lines,
        s0_lines,
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=_inject_unison_bleed_plus_12db(lp, bp),
        asr_chunks=asr_chunks,
    )
    bleed_s1_words = [w.text for ln in res_bleed.stream1_lines for w in ln.words]
    clean_s1_words = [w.text for ln in res.stream1_lines for w in ln.words]
    assert len(bleed_s1_words) <= len(clean_s1_words)
    _assert_lane_contracts(res.lines, dur)


def test_t6_high_gate_dual_encoder_admits_missing_stanza_and_rejects_hallucinations() -> None:
    """Pillar 4 (`T6`): Admits missing uncovered stanza corroborated by CTC + F0 + SNR (with
    time-windowed LCS & stanza-parallel `H_song` CTC refinement) while rejecting uncorroborated
    ASR hallucinations and weak single-word chatter.
    """
    dur = 48.0
    v_buf = _make_blank_profile(dur)

    # Stanza 1 in Official lyrics at [2.0 .. 11.0s]
    s1_l1 = _timed_line("And return to one", 2.0, 4.4)
    s1_l2 = _timed_line("Say all the time", 5.0, 7.4)
    s1_l3 = _timed_line("In real life", 8.0, 10.4)
    for ln_s in (s1_l1, s1_l2, s1_l3):
        _paint_phrase_ctc_and_acoustics(
            v_buf,
            phrase=ln_s.text.lower(),
            t0=float(ln_s.start),
            t1=float(ln_s.end),
            char_prob=0.78,
        )

    # Missing final stanza at [30.0 .. 39.2s] (> 16s later so time-windowed LCS doesn't steal it!)
    _paint_phrase_ctc_and_acoustics(
        v_buf, phrase="and return to one", t0=30.0, t1=32.4, char_prob=0.80
    )
    _paint_phrase_ctc_and_acoustics(
        v_buf, phrase="say all the time", t0=33.4, t1=35.6, char_prob=0.80
    )
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="in real life", t0=36.6, t1=39.0, char_prob=0.80)

    asr_doc = {
        "chunks": [
            # Stanza 1 ASR chunks
            {"text": "And", "start": 2.0, "end": 2.5},
            {"text": "return", "start": 2.5, "end": 3.2},
            {"text": "to", "start": 3.2, "end": 3.7},
            {"text": "one", "start": 3.7, "end": 4.4},
            {"text": "Say", "start": 5.0, "end": 5.6},
            {"text": "all", "start": 5.6, "end": 6.2},
            {"text": "the", "start": 6.2, "end": 6.7},
            {"text": "time", "start": 6.7, "end": 7.4},
            {"text": "In", "start": 8.0, "end": 8.6},
            {"text": "real", "start": 8.6, "end": 9.4},
            {"text": "life", "start": 9.4, "end": 10.4},
            # Uncorroborated instrumental bleed ASR hallucination at [16.0..17.5s] (silent / no CTC!)
            {"text": "phantom", "start": 16.0, "end": 16.7},
            {"text": "guitar", "start": 16.7, "end": 17.5},
            # Missing final stanza at [30.0..39.0s] (first line has minor ASR near-homophone "turn" -> refined by parallel H_song CTC!)
            {"text": "And", "start": 30.0, "end": 30.5},
            {"text": "turn", "start": 30.7, "end": 31.4},
            {"text": "to", "start": 31.4, "end": 31.9},
            {"text": "one", "start": 31.9, "end": 32.4},
            {"text": "Say", "start": 33.4, "end": 34.0},
            {"text": "all", "start": 34.0, "end": 34.5},
            {"text": "the", "start": 34.5, "end": 35.0},
            {"text": "time", "start": 35.0, "end": 35.6},
            {"text": "In", "start": 36.6, "end": 37.2},
            {"text": "real", "start": 37.2, "end": 38.0},
            {"text": "life", "start": 38.0, "end": 39.0},
            # Post-song spoken chatter "Okay" at [44.0..44.7s] -> rejected by weak-word gate!
            {"text": "Okay", "start": 44.0, "end": 44.7},
        ]
    }
    # Even if post-song "Okay" has loud audio, weak single function word gate rejects it
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="okay", t0=44.0, t1=44.7, char_prob=0.85)

    vp = _finalize_profile(v_buf)
    off = [s1_l1, s1_l2, s1_l3]
    res = resolve_stream1_and_uncovered_islands(
        off,
        off,
        vocals_prof=vp,
        asr_chunks=asr_doc,
    )
    admitted_texts = [ln.text for ln in res.uncovered_lexical_lines]
    assert admitted_texts == [
        "And return to one",
        "Say all the time",
        "In real life",
    ]
    assert all(
        "phantom" not in ln.text.lower() and "okay" not in ln.text.lower() for ln in res.lines
    )
    _assert_lane_contracts(res.lines, dur)


def test_nan_inf_dirty_profile_and_untimed_input_resilience() -> None:
    """Adversarial safety: zero RuntimeWarnings and valid intervals on NaN/Inf profiles & untimed lines."""
    dur = 8.0
    v_buf = _make_blank_profile(dur)
    v_buf["eff_db"][3] = float("nan")
    v_buf["eff_db"][4] = float("-inf")
    v_buf["levels_db"][5] = float("inf")
    v_buf["articulatory_flux"][6] = float("nan")
    v_buf["ctc_char_log_posteriors"]["a"][7] = float("nan")
    v_buf["ctc_char_log_posteriors"]["e"][8] = float("-inf")
    vp = _finalize_profile(v_buf)

    untimed_lines = [
        Line(words=[Word(text="First"), Word(text="untimed"), Word(text="phrase")], anchor=1.0),
        Line(words=[Word(text="Second"), Word(text="(echo"), Word(text="hook)")], anchor=4.0),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = resolve_stream1_and_uncovered_islands(
            untimed_lines,
            untimed_lines,
            vocals_prof=vp,
            backing_prof=vp,
            cfg={"tau_blank": 0.04},
        )
    _assert_lane_contracts(res.lines, dur)
    assert isinstance(Stream1LatticeConfig(), Stream1LatticeConfig)


def test_non_sibilant_ostinato_alternating_and_uniform_clean_vamp() -> None:
    """Defect 1 regression: Non-sibilant suffix `'take a ride'` recovers `[True, False] * 3` without
    any `'s'`/`'h'` dependency, and a 100% clean 6-bar `'(Hold on to your love)'` ostinato never
    falsely truncates `'love'`.
    """
    period_s = 3.80
    n_cycles = 6
    dur = 30.0
    fs = 0.02

    # Part A: Alternating non-sibilant ostinato ("i want you to take a ride" vs "i want you to take")
    v_a = _make_blank_profile(dur)
    l_a = _make_blank_profile(dur)
    b_a = _make_blank_profile(dur)
    off_a: list[Line] = []
    s0_a: list[Line] = []
    for m in range(n_cycles):
        c_start = 2.0 + m * period_s
        if m % 2 == 0:
            _paint_phrase_ctc_and_acoustics(
                b_a,
                phrase="i want you to take a ride",
                t0=c_start,
                t1=c_start + 3.15,
                char_prob=0.80,
            )
            _paint_phrase_ctc_and_acoustics(
                v_a,
                phrase="i want you to take a ride",
                t0=c_start,
                t1=c_start + 3.15,
                char_prob=0.80,
            )
        else:
            _paint_phrase_ctc_and_acoustics(
                b_a, phrase="i want you to take", t0=c_start, t1=c_start + 1.65, char_prob=0.80
            )
            _paint_phrase_ctc_and_acoustics(
                v_a, phrase="i want you to take", t0=c_start, t1=c_start + 1.65, char_prob=0.80
            )
        for k_f in range(int(period_s / fs)):
            f_idx = min(len(b_a["eff_db"]) - 1, int(round(c_start / fs)) + k_f)
            b_a["shape_db"] = b_a.get("shape_db") or [(0.0,) * 8 for _ in range(len(b_a["eff_db"]))]
            ang = 2.0 * math.pi * (k_f / max(1.0, period_s / fs))
            b_a["shape_db"][f_idx] = tuple(2.5 * math.sin(ang + 0.4 * b) for b in range(8))
        off_a.append(
            _timed_line(
                "(I want you to take a ride)" if m % 2 == 0 else "(I won't shoot you down)",
                c_start,
                c_start + 2.7,
            )
        )

    res_a = resolve_stream1_and_uncovered_islands(
        off_a,
        s0_a,
        vocals_prof=_finalize_profile(v_a),
        lead_prof=_finalize_profile(l_a),
        backing_prof=_finalize_profile(b_a),
    )
    assert [ln.text for ln in res_a.stream1_lines] == [
        "(I want you to take a ride)",
        "(I want you to take)",
        "(I want you to take a ride)",
        "(I want you to take)",
        "(I want you to take a ride)",
        "(I want you to take)",
    ]

    # Part B: Clean 6-cycle ostinato "(Hold on to your love)" x6 -> zero false deletions!
    v_b = _make_blank_profile(dur)
    l_b = _make_blank_profile(dur)
    b_b = _make_blank_profile(dur)
    off_b: list[Line] = []
    for m in range(n_cycles):
        c_start = 2.0 + m * period_s
        _paint_phrase_ctc_and_acoustics(
            b_b, phrase="hold on to your love", t0=c_start, t1=c_start + 2.50, char_prob=0.85
        )
        _paint_phrase_ctc_and_acoustics(
            v_b, phrase="hold on to your love", t0=c_start, t1=c_start + 2.50, char_prob=0.85
        )
        for k_f in range(int(period_s / fs)):
            f_idx = min(len(b_b["eff_db"]) - 1, int(round(c_start / fs)) + k_f)
            b_b["shape_db"] = b_b.get("shape_db") or [(0.0,) * 8 for _ in range(len(b_b["eff_db"]))]
            ang = 2.0 * math.pi * (k_f / max(1.0, period_s / fs))
            b_b["shape_db"][f_idx] = tuple(2.5 * math.sin(ang + 0.4 * b) for b in range(8))
        off_b.append(_timed_line("(Hold on to your love)", c_start, c_start + 2.50))

    res_b = resolve_stream1_and_uncovered_islands(
        off_b,
        [],
        vocals_prof=_finalize_profile(v_b),
        lead_prof=_finalize_profile(l_b),
        backing_prof=_finalize_profile(b_b),
    )
    assert [ln.text for ln in res_b.stream1_lines] == ["(Hold on to your love)"] * 6
    assert all(not ev.is_truncated_cycle for ev in res_b.recovered_backing_events)


def test_untimed_official_with_presplit_stream0_and_one_word_parentheticals() -> None:
    """Defects 2 & 4 regression: Untimed `official_lines` (`w.start=None`) + pre-split timed
    `stream0_lines` preserves 1-word inline (`'Walk away (yeah)'`), 1-word standalone (`'(Ooh)'`,
    cross-line `'Baby)'`), and `>7`-word standalone parentheticals, anchors standalone blocks inside
    `[prev_s0.end .. next_s0.start]`, and triggers zero duplicate `T6` Stream-0 insertions.
    """
    dur = 36.0
    v_buf = _make_blank_profile(dur)
    l_buf = _make_blank_profile(dur)
    b_buf = _make_blank_profile(dur)

    # S0 line 0 at [2.0..4.0s] with inline 1-word "(yeah)" at [4.2..4.9s]
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="walk away", t0=2.0, t1=4.0)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="walk away", t0=2.0, t1=4.0)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="yeah", t0=4.2, t1=4.9)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase="yeah", t0=4.2, t1=4.9)

    # Cross-line standalone backing block "(Ooh stay / right here / Baby)" at [12.0..18.5s] inside [4.0..24.0s] gap!
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="ooh stay", t0=12.0, t1=14.0, char_prob=0.82)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase="ooh stay", t0=12.0, t1=14.0, char_prob=0.82)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="right here", t0=14.5, t1=16.5, char_prob=0.82)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase="right here", t0=14.5, t1=16.5, char_prob=0.82)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="baby", t0=17.0, t1=18.5, char_prob=0.82)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase="baby", t0=17.0, t1=18.5, char_prob=0.82)

    # S0 line 1 at [24.0..26.5s], followed by 9-word standalone parenthetical at [28.0..33.0s]
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="back on track", t0=24.0, t1=26.5)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="back on track", t0=24.0, t1=26.5)
    long_p = "i bet you think this song is about you"
    _paint_phrase_ctc_and_acoustics(v_buf, phrase=long_p, t0=28.0, t1=33.0)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase=long_p, t0=28.0, t1=33.0)

    untimed_off = [
        Line(words=[Word(text="Walk"), Word(text="away"), Word(text="(yeah)")]),
        Line(words=[Word(text="(Ooh"), Word(text="stay")]),
        Line(words=[Word(text="right"), Word(text="here")]),
        Line(words=[Word(text="Baby)")]),
        Line(words=[Word(text="Back"), Word(text="on"), Word(text="track")]),
        Line(
            words=[
                Word(text="(I"),
                Word(text="bet"),
                Word(text="you"),
                Word(text="think"),
                Word(text="this"),
                Word(text="song"),
                Word(text="is"),
                Word(text="about"),
                Word(text="you)"),
            ]
        ),
    ]
    presplit_s0 = [
        _timed_line("Walk away", 2.0, 4.0),
        _timed_line("Back on track", 24.0, 26.5),
    ]
    asr_chunks = [
        {"text": "Walk", "start": 2.0, "end": 2.9},
        {"text": "away", "start": 2.9, "end": 4.0},
        {"text": "Ooh", "start": 12.0, "end": 12.9},
        {"text": "stay", "start": 13.0, "end": 14.0},
        {"text": "right", "start": 14.5, "end": 15.4},
        {"text": "here", "start": 15.5, "end": 16.5},
        {"text": "Baby", "start": 17.0, "end": 18.5},
        {"text": "Back", "start": 24.0, "end": 24.8},
        {"text": "on", "start": 24.8, "end": 25.4},
        {"text": "track", "start": 25.4, "end": 26.5},
    ]

    res = resolve_stream1_and_uncovered_islands(
        untimed_off,
        presplit_s0,
        vocals_prof=_finalize_profile(v_buf),
        lead_prof=_finalize_profile(l_buf),
        backing_prof=_finalize_profile(b_buf),
        asr_chunks=asr_chunks,
    )
    # Zero false T6 re-insertions of the [12.0..18.5s] backing lines into Stream 0!
    assert res.uncovered_lexical_lines == []
    s1_flat = [w.text.lower().strip("()") for ln in res.stream1_lines for w in ln.words]
    assert s1_flat == [
        "yeah",
        "ooh",
        "stay",
        "right",
        "here",
        "baby",
        "i",
        "bet",
        "you",
        "think",
        "this",
        "song",
        "is",
        "about",
        "you",
    ]
    _assert_lane_contracts(res.lines, dur)


def test_untimed_anchorfree_dp_lcs_scaffold_zero_t6_duplication_and_stale_floor_gain() -> None:
    """Defect 3 regression: Anchor-free untimed lines after a long 22s instrumental intro scaffold
    onto `asr_chunks` via global monotonic DP-LCS with 0 duplicate `T6` insertions, and remain
    bit-exact under +/-12 dB gain shifts even when `prof.loud_floor_db` is left stale/unshifted.
    """
    dur = 40.0
    v_buf = _make_blank_profile(dur)
    # Long 22s instrumental intro before lines 0 & 1 at [22.0..31.0s] (uniform dur*li/N would place L0 at 0s -> >20s error!)
    _paint_phrase_ctc_and_acoustics(
        v_buf, phrase="silver morning light", t0=22.0, t1=25.6, char_prob=0.82
    )
    _paint_phrase_ctc_and_acoustics(
        v_buf, phrase="shining across the water", t0=27.0, t1=31.2, char_prob=0.82
    )

    untimed_clean = [
        Line(words=[Word(text="Silver"), Word(text="morning"), Word(text="light")]),
        Line(
            words=[Word(text="Shining"), Word(text="across"), Word(text="the"), Word(text="water")]
        ),
    ]
    asr_chunks = [
        {"text": "Silver", "start": 22.0, "end": 23.1},
        {"text": "morning", "start": 23.1, "end": 24.3},
        {"text": "light", "start": 24.3, "end": 25.6},
        {"text": "Shining", "start": 27.0, "end": 28.1},
        {"text": "across", "start": 28.1, "end": 29.2},
        {"text": "the", "start": 29.2, "end": 29.7},
        {"text": "water", "start": 29.7, "end": 31.2},
    ]

    vp = _finalize_profile(v_buf)
    res = resolve_stream1_and_uncovered_islands(
        untimed_clean,
        untimed_clean,
        vocals_prof=vp,
        asr_chunks=asr_chunks,
    )
    assert res.uncovered_lexical_lines == []
    assert [ln.text for ln in res.lines] == [
        "Silver morning light",
        "Shining across the water",
    ]
    assert 21.8 <= float(res.lines[0].start) <= 22.4

    # Shift eff_db & levels_db by +/-12 dB WITHOUT shifting loud_floor_db / breath_floor_db!
    base_sig = [(w.text, w.start, w.end) for ln in res.lines for w in ln.words]
    for g_db in (-12.0, +12.0):
        g32 = np.float32(g_db)
        vp_stale = dataclasses.replace(
            copy.copy(vp),
            eff_db=(np.asarray(vp.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
            levels_db=(np.asarray(vp.levels_db, dtype=np.float32) + g32).astype(float).tolist(),
            # Deliberately leave loud_floor_db and breath_floor_db UNSHIFTED!
        )
        res_g = resolve_stream1_and_uncovered_islands(
            untimed_clean,
            untimed_clean,
            vocals_prof=vp_stale,
            asr_chunks=asr_chunks,
        )
        assert [(w.text, w.start, w.end) for ln in res_g.lines for w in ln.words] == base_sig


def test_editorial_invariance_one_word_lines_and_presplit_zero_paren_timings() -> None:
    """Editorial decoration invariance holds on 1-word lead lines + parenthetical backing lines in
    both Mode A and Mode B, and pre-split timed `stream0_lines` preserves timestamps when paired
    with untimed 0-paren `official_lines`.
    """
    dur = 18.0
    v_buf = _make_blank_profile(dur)
    l_buf = _make_blank_profile(dur)
    b_buf = _make_blank_profile(dur)

    _paint_phrase_ctc_and_acoustics(v_buf, phrase="wait", t0=2.0, t1=2.9)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="wait", t0=2.0, t1=2.9)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="carry me home", t0=4.5, t1=7.2)
    _paint_phrase_ctc_and_acoustics(l_buf, phrase="carry me home", t0=4.5, t1=7.2)
    _paint_phrase_ctc_and_acoustics(v_buf, phrase="carry me", t0=9.5, t1=11.1)
    _paint_phrase_ctc_and_acoustics(b_buf, phrase="carry me", t0=9.5, t1=11.1)

    vp = _finalize_profile(v_buf)
    lp = _finalize_profile(l_buf)
    bp = _finalize_profile(b_buf)

    s0_in = [
        _timed_line("Wait", 2.0, 2.9),
        _timed_line("Carry me home", 4.5, 7.2),
    ]
    off_in = [
        _timed_line("Wait", 2.0, 2.9),
        _timed_line("Carry me home", 4.5, 7.2),
        _timed_line("(Carry me)", 9.5, 11.1),
    ]

    for mode_s0 in (s0_in, off_in):
        base = resolve_stream1_and_uncovered_islands(
            off_in, mode_s0, vocals_prof=vp, lead_prof=lp, backing_prof=bp
        )
        dec = resolve_stream1_and_uncovered_islands(
            _decorate_editorial(off_in, seed=2),
            _decorate_editorial(mode_s0, seed=5),
            vocals_prof=vp,
            lead_prof=lp,
            backing_prof=bp,
        )
        base_s0 = [
            (w.text.lower().strip("\"'()[],.?!"), w.start, w.end)
            for ln in base.stream0_lines
            for w in ln.words
        ]
        dec_s0 = [
            (w.text.lower().strip("\"'()[],.?!"), w.start, w.end)
            for ln in dec.stream0_lines
            for w in ln.words
        ]
        base_s1 = [
            (w.text.lower().strip("\"'()[],.?!"), w.start, w.end)
            for ln in base.stream1_lines
            for w in ln.words
        ]
        dec_s1 = [
            (w.text.lower().strip("\"'()[],.?!"), w.start, w.end)
            for ln in dec.stream1_lines
            for w in ln.words
        ]
        assert dec_s0 == base_s0
        assert dec_s1 == base_s1

    # Zero-paren untimed official_lines + timed pre-split stream0_lines preserves exact word timings
    untimed_zero_paren = [
        Line(words=[Word(text="Wait")]),
        Line(words=[Word(text="Carry"), Word(text="me"), Word(text="home")]),
    ]
    res_presplit = resolve_stream1_and_uncovered_islands(
        untimed_zero_paren, s0_in, vocals_prof=vp, lead_prof=lp, backing_prof=bp
    )
    assert [(w.text, w.start, w.end) for ln in res_presplit.stream0_lines for w in ln.words] == [
        (w.text, w.start, w.end) for ln in s0_in for w in ln.words
    ]
