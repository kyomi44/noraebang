"""Hermetic unit tests for SP-4 (`deepcuts.mixed_performance_lattice`).

All tests construct synthetic acoustic profiles and verbatim ASR chunks in memory with zero
dependency on local library directories, external caches, or cloud services (`HOME=/nonexistent`).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import warnings

import numpy as np
import pytest

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
from deepcuts.mixed_performance_lattice import (
    MIXED_PERFORMANCE_LATTICE_CODE_FILES,
    MixedPerformanceLatticeConfig,
    MixedPerformanceProvenance,
    MixedPerformanceResolution,
    compute_mixed_performance_lattice_code_sha256,
    resolve_mixed_performance_lattice,
)
from deepcuts.models import Line, Lyrics, Word
from deepcuts.preflight import _check_structural_integrity
from deepcuts.stages.align.coarse import anchors_for_island_offset
from deepcuts.transcript_lattice_eval import flatten_lines_to_streams, normalize_strict_token

_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_VOWELS = frozenset("aeiouy")


def _empty_ctc_log_posteriors(nf: int) -> dict[str, list[float]]:
    ctc: dict[str, list[float]] = {ch: [-9.5] * nf for ch in _ALPHABET}
    ctc["'"] = [-10.0] * nf
    ctc[" "] = [-7.0] * nf
    ctc["_"] = [-0.02] * nf
    ctc["|"] = [-0.02] * nf
    return ctc


def _make_blank_profile_buf(duration_s: float, fs: float = 0.02, floor_db: float = -52.0) -> dict:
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
        "offset_release_score": [0.05] * nf,
        "note_step_st": [0.0] * nf,
        "f0_voiced": [False] * nf,
        "f0_hz": [0.0] * nf,
        "f0_midi": [0.0] * nf,
        "f0_confidence": [0.0] * nf,
        "f0_source": "synthetic",
        "sibilant_ratio": [0.01] * nf,
        "cross_stem_coherence": [0.10] * nf,
        "ctc_char_log_posteriors": _empty_ctc_log_posteriors(nf),
    }


def _paint_phrase_ctc_and_acoustics(
    buf: dict,
    *,
    t0: float,
    t1: float,
    phrase: str,
    peak_db: float = -14.0,
    base_midi: float = 64.0,
    char_prob: float = 0.80,
) -> None:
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
    chars: list[str] = []
    for ch in raw_chars:
        chars.append(ch)
        chars.append("_")

    for k in range(span_f):
        f = fa + k
        rel = k / float(max(1, span_f))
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
                elif other in ("_", "|"):
                    ctc[other][f] = math.log(0.75 * rem_p)
                else:
                    ctc[other][f] = math.log(0.25 * rem_p / 27.0)


def _finalize_profile(buf: dict) -> TrackAcousticProfile:
    return TrackAcousticProfile(**buf)


def _shift_gain_stale_floors_f32(
    prof: TrackAcousticProfile,
    gain_db: float,
) -> TrackAcousticProfile:
    """Shift `eff_db` & `levels_db` by `gain_db` in `float32` while deliberately leaving
    `loud_floor_db` and `breath_floor_db` stale/unshifted.
    """
    g32 = np.float32(gain_db)
    return dataclasses.replace(
        copy.copy(prof),
        eff_db=(np.asarray(prof.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
        levels_db=(np.asarray(prof.levels_db, dtype=np.float32) + g32).astype(float).tolist(),
    )


def _inject_unison_bleed_plus_12db(
    lead_prof: TrackAcousticProfile,
    backing_prof: TrackAcousticProfile,
) -> TrackAcousticProfile:
    sh_lead = _shift_gain_stale_floors_f32(lead_prof, +12.0)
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


def _decorate_editorial_adversarial(lines: list[Line], seed: int = 1) -> list[Line]:
    routes = ("auto", "sing", "keep")
    w_roles = ("lead", "backing", None)
    l_roles = ("lead", "backing", "mixed", None)
    singers = ("A", "B", None)
    out: list[Line] = []
    for li, ln in enumerate(lines):
        ws: list[Word] = []
        for wi, w in enumerate(ln.words):
            mod = (li + wi + seed) % 4
            if mod == 0:
                txt = f'"({w.text},)"'
            elif mod == 1:
                txt = f"\u201c({w.text}?!)\u201d"
            elif mod == 2:
                txt = f"[{w.text};]"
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
                    "singer": singers[li % len(singers)],
                }
            )
        )
    return out


def _build_mixed_song_fixture(duration_s: float = 34.0):
    """Build a synthetic dual-stem mixed performance exercising SP-2 + SP-3 simultaneously:
    - Line 0 (`[2.0..4.8s]`): Lead sings `'Hold the bright light'` (Official has mondegreen
      `'Hold the salad light'`) + unsung phantom echo `'(bright light)'` (silent after `4.8s`).
    - Independent Stream-1 backing callout (`[7.2..9.0s]`): `backing.wav` sings `'(bright light)'`
      while `lead.wav` is silent.
    - Line 1 (`[12.0..15.2s]`): Lead sings `'Walk across the water'`, while an overlapping
      verified Stream-1 counter-vocal `'(across the water)'` is sung on `backing.wav` at
      `[13.8..16.2s]` (true cross-lane polyphonic overlap!).
    - Uncovered `T6` final stanza (`[21.0..24.8s]`): Lead sings `'Silver morning rises'` omitted
      from Official lyrics.
    - Unsung phantom trailing fadeout Line 2 (`anchor=29.5s`): `'Ghost fadeout chorus'` in dead
      silence `[28.0..34.0s]`.
    """
    v_buf = _make_blank_profile_buf(duration_s)
    l_buf = _make_blank_profile_buf(duration_s)
    b_buf = _make_blank_profile_buf(duration_s)

    # Line 0 lead: "hold the bright light" at [2.0..4.8s]
    _paint_phrase_ctc_and_acoustics(
        v_buf, t0=2.0, t1=4.8, phrase="hold the bright light", char_prob=0.88
    )
    _paint_phrase_ctc_and_acoustics(
        l_buf, t0=2.0, t1=4.8, phrase="hold the bright light", char_prob=0.88
    )

    # Independent backing callout at [10.0..11.8s] (well separated from Line 0's phantom echo window!)
    # Wait: let's use a 3-word repeated hook "walk across the" or "hold the bright" for H_song callout,
    # and keep [4.8..11.5s] completely silent so Line 0's trailing "(light)" or "(salad light)" phantom
    # echo is unmistakably unsung!
    _paint_phrase_ctc_and_acoustics(
        v_buf, t0=12.0, t1=15.2, phrase="walk across the water", char_prob=0.86
    )
    _paint_phrase_ctc_and_acoustics(
        l_buf, t0=12.0, t1=15.2, phrase="walk across the water", char_prob=0.86
    )

    # Overlapping verified Official Stream-1 backing counter-vocal at [13.8..16.4s] on backing.wav
    _paint_phrase_ctc_and_acoustics(
        b_buf, t0=13.8, t1=16.4, phrase="stay right here", peak_db=-13.0, char_prob=0.86
    )
    _paint_phrase_ctc_and_acoustics(
        v_buf, t0=15.3, t1=16.4, phrase="here", peak_db=-15.0, char_prob=0.84
    )

    # Uncovered T6 final stanza at [21.0..24.8s] on vocals + lead
    _paint_phrase_ctc_and_acoustics(
        v_buf, t0=21.0, t1=24.8, phrase="silver morning rises", char_prob=0.88
    )
    _paint_phrase_ctc_and_acoustics(
        l_buf, t0=21.0, t1=24.8, phrase="silver morning rises", char_prob=0.88
    )

    official_lines = [
        Line(
            words=[
                Word(text="Hold"),
                Word(text="the"),
                Word(text="salad"),
                Word(text="light"),
                Word(text="(salad"),
                Word(text="light)"),
            ],
            anchor=2.0,
        ),
        Line(
            words=[
                Word(text="Walk"),
                Word(text="across"),
                Word(text="the"),
                Word(text="water"),
            ],
            anchor=12.0,
        ),
        Line(
            words=[
                Word(text="(Stay", start=13.8, end=14.6),
                Word(text="right", start=14.6, end=15.4),
                Word(text="here)", start=15.4, end=16.4),
            ],
            anchor=13.8,
        ),
        Line(
            words=[
                Word(text="Ghost"),
                Word(text="fadeout"),
                Word(text="chorus"),
            ],
            anchor=29.5,
        ),
    ]

    asr_chunks = [
        {"text": "Hold", "start": 2.00, "end": 2.65},
        {"text": "the", "start": 2.65, "end": 3.10},
        {"text": "bright", "start": 3.15, "end": 3.95},
        {"text": "light", "start": 3.95, "end": 4.80},
        {"text": "Walk", "start": 12.00, "end": 12.75},
        {"text": "across", "start": 12.75, "end": 13.55},
        {"text": "the", "start": 13.55, "end": 14.05},
        {"text": "water", "start": 14.05, "end": 15.20},
        {"text": "Silver", "start": 21.05, "end": 22.25},
        {"text": "morning", "start": 22.25, "end": 23.50},
        {"text": "rises", "start": 23.50, "end": 24.75},
    ]

    return (
        official_lines,
        _finalize_profile(v_buf),
        _finalize_profile(l_buf),
        _finalize_profile(b_buf),
        asr_chunks,
        duration_s,
    )


def test_unified_composition_chronological_lanes_preflight_and_provenance() -> None:
    official_lines, v_prof, l_prof, b_prof, asr_chunks, dur_s = _build_mixed_song_fixture()

    res = resolve_mixed_performance_lattice(
        official_lines,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=b_prof,
        asr_chunks=asr_chunks,
    )
    assert isinstance(res, MixedPerformanceResolution)
    assert isinstance(res.official_provenance, MixedPerformanceProvenance)

    # 1. Stream-0 fixed "salad" -> "bright", dropped phantom "Ghost fadeout chorus", and admitted T6 "Silver morning rises"
    s0_toks, s1_toks = flatten_lines_to_streams(res.lines)
    assert [t.strict_token for t in s0_toks] == [
        "hold",
        "the",
        "bright",
        "light",
        "walk",
        "across",
        "the",
        "water",
        "silver",
        "morning",
        "rises",
    ]
    # 2. Stream-1 dropped phantom "(salad light)" and preserved overlapping polyphonic "(Stay right here)"
    assert [t.strict_token for t in s1_toks] == ["stay", "right", "here"]

    # 3. Chronological ordering across merged lines & explicit role / acoustic_lane (0 vs 1)
    line_starts = [float(ln.start) for ln in res.lines]  # type: ignore[arg-type]
    assert line_starts == sorted(line_starts)
    for ln in res.stream0_lines:
        assert ln.role == "lead"
        assert all(w.role == "lead" and w.acoustic_lane == 0 for w in ln.words)
    for ln in res.stream1_lines:
        assert ln.role == "backing"
        assert all(w.role == "backing" and w.acoustic_lane == 1 for w in ln.words)

    # Verify cross-lane overlap exists in wall-clock time ([12.0..15.2s] vs [13.8..16.4s]) yet per-lane overlaps == (0, 0)!
    assert _count_explicit_lane_finite_overlaps(res.lines) == (0, 0)
    preflight_issues = _check_structural_integrity(res.lines, dur_s, ear_verified=False)
    assert preflight_issues == []

    # 4. Non-rendered `official_provenance` aggregates & deduplicates elided records + edits + T6 admissions
    prov_dict = res.official_provenance.to_dict()
    roundtrip = json.loads(json.dumps(prov_dict))
    assert roundtrip["official_line_count"] == len(official_lines)
    assert roundtrip["resolved_line_count"] == len(res.lines)
    assert roundtrip["uncovered_lexical_line_count"] == 1
    assert len(roundtrip["admitted_uncovered_events"]) == 1
    assert any(ed["kind"] == "substitution" for ed in roundtrip["stream0_edits"])

    elided_norm_sets = [tuple(e["normalized_tokens"]) for e in roundtrip["elided_provenance"]]
    assert ("ghost", "fadeout", "chorus") in elided_norm_sets
    # Phantom "(salad light)" echo is recorded once (deduplicated across SP-2 & SP-3)
    assert elided_norm_sets.count(("salad", "light")) == 1
    assert res.official_provenance["resolved_word_count"] == len(s0_toks) + len(s1_toks)


def test_to_untimed_pre_alignment_lines_preserves_synced_anchors_and_lanes() -> None:
    official_lines, v_prof, l_prof, b_prof, asr_chunks, _ = _build_mixed_song_fixture()
    res = resolve_mixed_performance_lattice(
        official_lines,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=b_prof,
        asr_chunks=asr_chunks,
    )

    untimed_all = res.to_untimed_pre_alignment_lines(include_stream1=True, preserve_anchors=True)
    assert len(untimed_all) == len(res.lines)
    for ln in untimed_all:
        assert ln.anchor is not None
        assert ln.role in ("lead", "backing")
        expected_lane = 1 if ln.role == "backing" else 0
        for w in ln.words:
            assert w.start is None and w.end is None
            assert w.confidence is None and w.curve is None
            assert w.role == ln.role
            assert w.acoustic_lane == expected_lane

    # Monotonic non-decreasing anchors keep `Lyrics.synced == True` and `coarse.py` offset extraction valid!
    lyr_synced = Lyrics(lines=untimed_all, source="lrclib:synced")
    assert lyr_synced.synced is True
    anchors = [float(ln.anchor) for ln in untimed_all]  # type: ignore[arg-type]
    assert anchors == sorted(anchors)
    assert len(anchors_for_island_offset(untimed_all)) >= 3

    # `preserve_anchors=False` produces cold anchor-free pre-alignment lines
    untimed_cold = res.to_untimed_pre_alignment_lines(include_stream1=False, preserve_anchors=False)
    assert len(untimed_cold) == len(res.stream0_lines)
    assert all(ln.anchor is None and ln.role == "lead" for ln in untimed_cold)
    assert Lyrics(lines=untimed_cold, source="cold").synced is False


def test_stale_floor_gain_invariance_unison_bleed_and_adversarial_editorial_invariance() -> None:
    official_lines, v_prof, l_prof, b_prof, asr_chunks, dur_s = _build_mixed_song_fixture()
    # Strip word timings on line 2 as well so untimed scaffolding is exercised end-to-end
    untimed_off = [
        ln.model_copy(
            update={"words": [w.model_copy(update={"start": None, "end": None}) for w in ln.words]}
        )
        for ln in official_lines
    ]

    base_res = resolve_mixed_performance_lattice(
        untimed_off,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=b_prof,
        asr_chunks=asr_chunks,
    )
    base_sig = [
        (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
        for ln in base_res.lines
        for w in ln.words
    ]
    assert _check_structural_integrity(base_res.lines, dur_s, ear_verified=False) == []

    # 1. +/-12 dB float32 constant stem-gain invariance with STALE unshifted floors
    for g_db in (-12.0, +12.0):
        res_g = resolve_mixed_performance_lattice(
            untimed_off,
            vocals_prof=_shift_gain_stale_floors_f32(v_prof, g_db),
            lead_prof=_shift_gain_stale_floors_f32(l_prof, g_db),
            backing_prof=_shift_gain_stale_floors_f32(b_prof, g_db),
            asr_chunks=asr_chunks,
        )
        sig_g = [
            (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
            for ln in res_g.lines
            for w in ln.words
        ]
        assert sig_g == base_sig, f"Gain drift detected at {g_db:+.1f} dB"

    # 2. +12 dB synchronous lead -> backing unison chorus bleed produces 0 phantom duplicate backing tokens
    lead_only_off = [
        ln for ln in untimed_off[:2]
    ]  # remove explicit backing line 2 & phantom line 3
    lead_only_off[0] = Line(
        words=[Word(text="Hold"), Word(text="the"), Word(text="bright"), Word(text="light")],
        anchor=2.0,
    )
    clean_b_buf = _make_blank_profile_buf(dur_s)
    bleed_b_prof = _inject_unison_bleed_plus_12db(l_prof, _finalize_profile(clean_b_buf))
    res_bleed = resolve_mixed_performance_lattice(
        lead_only_off,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=bleed_b_prof,
        asr_chunks=asr_chunks[:8],
    )
    assert res_bleed.stream1_lines == []

    # 3. Adversarial editorial quote-paren shells ('"(word,)"', '“(word?!)”') + scrambled roles/ROUTES/singer
    for seed in (1, 4):
        decorated_off = _decorate_editorial_adversarial(untimed_off, seed=seed)
        res_dec = resolve_mixed_performance_lattice(
            decorated_off,
            vocals_prof=v_prof,
            lead_prof=l_prof,
            backing_prof=b_prof,
            asr_chunks=asr_chunks,
        )
        sig_dec = [
            (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
            for ln in res_dec.lines
            for w in ln.words
        ]
        assert sig_dec == base_sig, f"Editorial perturbation drift on seed={seed}"


def test_config_coercion_ablation_modes_dirty_nan_resilience_and_code_sha(tmp_path) -> None:
    official_lines, v_prof, l_prof, b_prof, asr_chunks, dur_s = _build_mixed_song_fixture()

    # 1. Code-SHA provenance lock & fail-closed missing-file guard
    live_sha = compute_mixed_performance_lattice_code_sha256()
    assert len(live_sha) == 64 and live_sha == live_sha.lower()
    assert len(MIXED_PERFORMANCE_LATTICE_CODE_FILES) == 4
    with pytest.raises(DeepcutsError, match="Missing Mixed Performance Lattice"):
        compute_mixed_performance_lattice_code_sha256(tmp_path)

    # 2. Dict config coercion + SP-2-only & SP-3-only ablation modes stay 100% preflight-valid
    res_sp2_only = resolve_mixed_performance_lattice(
        official_lines,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=b_prof,
        asr_chunks=asr_chunks,
        cfg={
            "enable_stream0": True,
            "enable_stream1": False,
            "stream0": {"min_joint_ctc_llr": 1.0},
        },
    )
    assert _check_structural_integrity(res_sp2_only.lines, dur_s, ear_verified=False) == []
    assert _count_explicit_lane_finite_overlaps(res_sp2_only.lines) == (0, 0)

    res_sp3_only = resolve_mixed_performance_lattice(
        official_lines,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=b_prof,
        asr_chunks=asr_chunks,
        cfg=MixedPerformanceLatticeConfig.coerce({"enable_stream0": False, "enable_stream1": True}),
    )
    assert _check_structural_integrity(res_sp3_only.lines, dur_s, ear_verified=False) == []
    assert _count_explicit_lane_finite_overlaps(res_sp3_only.lines) == (0, 0)

    # 3. Dirty NaN/Inf profile arrays, empty lyrics, and None/tiny profile resilience (0 RuntimeWarnings)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        empty_res = resolve_mixed_performance_lattice([], vocals_prof=v_prof)
        assert empty_res.lines == []

        none_prof_res = resolve_mixed_performance_lattice(official_lines[:2], vocals_prof=None)
        assert _check_structural_integrity(none_prof_res.lines, 15.0, ear_verified=False) == []

        nf = len(v_prof.eff_db)
        dirty_ctc = {
            k: ([float("nan"), float("inf"), -1e305] + list(col[3:]))[:nf]
            for k, col in (v_prof.ctc_char_log_posteriors or {}).items()
        }
        dirty_v = dataclasses.replace(
            copy.copy(v_prof),
            eff_db=[float("nan"), float("-inf"), float("inf"), *list(v_prof.eff_db[3:])],
            loud_floor_db=float("nan"),
            ctc_char_log_posteriors=dirty_ctc,
        )
        dirty_res = resolve_mixed_performance_lattice(
            official_lines,
            vocals_prof=dirty_v,
            lead_prof=l_prof,
            backing_prof=b_prof,
            asr_chunks=asr_chunks,
        )
        assert _check_structural_integrity(dirty_res.lines, dur_s, ear_verified=False) == []


def test_opt_in_config_parity_and_pipeline_sidecar_wiring(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tomllib
    from pathlib import Path

    from deepcuts import acoustic_signals as ac_mod
    from deepcuts import pipeline as pipe_mod
    from deepcuts.config import Config, load_config
    from deepcuts.models import Alignment, SongMeta, StemSet
    from deepcuts.pipeline import Pipeline
    from deepcuts.stages.lyrics import load_lyrics_file
    from deepcuts.workspace import SongDir

    repo_root = Path(__file__).resolve().parents[1]
    toml_path = repo_root / "deepcuts.example.toml"

    # 1. Promoted default True in Config() and exact parity with deepcuts.example.toml
    default_cfg = Config()
    assert default_cfg.align.use_mixed_performance_lattice is True
    assert default_cfg.align.use_phase105_zero_encoder_damping is True
    assert load_config(toml_path) == default_cfg
    raw_toml = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    assert raw_toml["align"]["use_mixed_performance_lattice"] is True
    assert raw_toml["align"]["use_phase105_zero_encoder_damping"] is True

    # 2. Hermetic Pipeline.align test: False (untouched) vs True (resolves lattice + writes official_provenance.json)
    official_lines, v_prof, l_prof, b_prof, asr_chunks, dur_s = _build_mixed_song_fixture()

    sd = SongDir(tmp_path / "Hermetic Artist - Mixed Lattice Song").create()
    sd.save_meta(
        SongMeta(
            artist="Hermetic Artist",
            title="Mixed Lattice Song",
            duration=dur_s,
            source="synthetic",
        )
    )
    for stem_name in ("vocals.wav", "instrumental.wav", "karaoke.wav", "lead.wav", "backing.wav"):
        (sd.stems_dir / stem_name).write_bytes(f"stub-{stem_name}".encode())
    stems = StemSet(
        vocals=sd.stems_dir / "vocals.wav",
        instrumental=sd.stems_dir / "instrumental.wav",
        karaoke=sd.stems_dir / "karaoke.wav",
        lead=sd.stems_dir / "lead.wav",
        backing=sd.stems_dir / "backing.wav",
    )
    sd.save_stems(stems)

    lrc_lines = []
    for ln in official_lines:
        mm = int((ln.anchor or 0.0) // 60)
        ss = (ln.anchor or 0.0) - 60 * mm
        lrc_lines.append(f"[{mm:02d}:{ss:05.2f}] {ln.text}")
    lyr_path = sd.write_lyrics("\n".join(lrc_lines), "lrc", "lrclib:hermetic")
    lyrics = load_lyrics_file(lyr_path, "lrclib:hermetic")

    prof_by_stem = {
        "vocals.wav": v_prof,
        "lead.wav": l_prof,
        "backing.wav": b_prof,
    }

    def _fake_extract_profile(_root, *, stem_name="vocals.wav", **_kwargs):
        return prof_by_stem[stem_name]

    def _fake_pcm_16k(_root, **_kwargs):
        return ([], 16000, b"pcm", "a" * 64, "vocals")

    def _fake_run_alignment(_meta, lyr_in, _stems, _cfg):
        out_lns: list[Line] = []
        cursor = 1.0
        for idx, ln in enumerate(lyr_in.lines):
            anc = float(ln.anchor) if ln.anchor is not None else (2.0 + idx * 6.0)
            s0 = max(cursor, anc)
            ws_out = []
            for wi, w in enumerate(ln.words):
                ws = round(s0 + wi * 0.45, 3)
                we = round(ws + 0.40, 3)
                ws_out.append(w.model_copy(update={"start": ws, "end": we, "confidence": 0.9}))
            cursor = float(ws_out[-1].end) + 0.20  # type: ignore[arg-type]
            out_lns.append(ln.model_copy(update={"words": ws_out}))
        return Alignment(
            lines=out_lns,
            aligner="qwen3",
            stem="vocals.wav",
            strategy="islands",
        )

    class _StubCohereRunner:
        def run_full_songs(self, reqs):
            req = reqs[0]
            return [
                {
                    "song_key": req["song_key"],
                    "cohere_boundary_10ms": {"lines": []},
                    "cohere_verbatim_asr_10ms": {"chunks": asr_chunks},
                    "elapsed_gpu_s": 0.0,
                    "num_audio_chunks": 1,
                }
            ]

    monkeypatch.setattr(ac_mod, "extract_label_free_acoustic_profile", _fake_extract_profile)
    monkeypatch.setattr(ac_mod, "resolve_alignment_vocal_pcm_16k", _fake_pcm_16k)
    monkeypatch.setattr(pipe_mod, "run_alignment", _fake_run_alignment)
    monkeypatch.setattr("deepcuts.evals.find_uncovered_vocal_windows", lambda *a, **k: [])

    # Opt-out False -> does NOT run lattice or create official_provenance.json
    cfg_off = Config(library=tmp_path)
    cfg_off.align.use_mixed_performance_lattice = False
    aln_off = Pipeline(cfg_off).align(sd, lyrics, stems)
    assert not (sd.root / "official_provenance.json").exists()
    assert "+mixed_performance_lattice" not in aln_off.aligner
    assert len(aln_off.lines) == len(official_lines)

    # Default True -> resolves lattice, records official_provenance.json, merges Stream-0 + Stream-1 cleanly
    cfg_on = Config(library=tmp_path)
    assert cfg_on.align.use_mixed_performance_lattice is True
    aln_on = Pipeline(cfg_on, force=("align",), cohere_runner=_StubCohereRunner()).align(
        sd, lyrics, stems
    )
    prov_path = sd.root / "official_provenance.json"
    assert prov_path.is_file()
    prov_doc = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov_doc["song"] == sd.name
    assert len(prov_doc["mixed_performance_lattice_code_sha256"]) == 64
    assert len(prov_doc["admitted_uncovered_events"]) == 1
    assert any(ed["kind"] == "substitution" for ed in prov_doc["stream0_edits"])

    assert "+mixed_performance_lattice" in aln_on.aligner
    assert _check_structural_integrity(aln_on.lines, dur_s, ear_verified=False) == []
    assert _count_explicit_lane_finite_overlaps(aln_on.lines) == (0, 0)

    s0_toks, s1_toks = flatten_lines_to_streams(aln_on.lines)
    assert "bright" in [t.strict_token for t in s0_toks]
    assert "salad" not in [t.strict_token for t in s0_toks]
    assert "ghost" not in [t.strict_token for t in s0_toks]
    assert [t.strict_token for t in s0_toks][-3:] == ["silver", "morning", "rises"]
    assert [t.strict_token for t in s1_toks] == ["stay", "right", "here"]


def test_blind_freeze_challenger_arm_registration_and_helper() -> None:
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import freeze_unseen_artist_track as fz

    # Promoted frontier arm is mixed_performance_lattice while DEFAULT_EXPORT_STUDIO_ARM stays backward-compat
    assert fz.FRONTIER_PROSPECTIVE_ARM == "mixed_performance_lattice"
    assert fz.DEFAULT_EXPORT_STUDIO_ARM == "p621c_surgical_alt_proposals"
    assert "mixed_performance_lattice" in fz.OPTIONAL_MIXED_PERFORMANCE_LATTICE_ARM_NAMES
    assert fz.resolve_export_studio_arm("frontier") == "mixed_performance_lattice"
    assert fz.resolve_export_studio_arm("mixed_performance_lattice") == "mixed_performance_lattice"

    official_lines, v_prof, l_prof, b_prof, asr_chunks, dur_s = _build_mixed_song_fixture()
    arms, prov, tel, sidecar = fz._load_and_run_optional_mixed_performance_lattice_arm(
        official_lines=official_lines,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=b_prof,
        asr_doc={"chunks": asr_chunks},
    )
    assert "mixed_performance_lattice" in arms
    sealed_lines = [Line.model_validate(x) for x in arms["mixed_performance_lattice"]]
    assert _check_structural_integrity(sealed_lines, dur_s, ear_verified=False) == []
    assert _count_explicit_lane_finite_overlaps(sealed_lines) == (0, 0)
    assert len(str(prov["mixed_performance_lattice_code_sha256"])) == 64
    assert tel["mixed_performance_lattice_resolved_lines"] == len(sealed_lines)
    assert sidecar["uncovered_lexical_line_count"] == 1

    # Also verify 0-mutation fine Phase 10.5 timestamp transfer + Stream-1 chronological interleaving:
    clean_official = [
        Line(
            words=[
                Word(text="Hold"),
                Word(text="the"),
                Word(text="line"),
                Word(text="(stay"),
                Word(text="right"),
                Word(text="here)"),
            ],
            anchor=1.0,
        ),
    ]
    fine_p105 = [
        Line(
            words=[
                Word(text="Hold", start=1.123, end=1.456, confidence=0.95, provenance="phase105"),
                Word(text="the", start=1.456, end=1.789, confidence=0.94, provenance="phase105"),
                Word(text="line", start=1.789, end=2.345, confidence=0.96, provenance="phase105"),
                Word(text="(stay", start=3.100, end=3.400, confidence=0.80, acoustic_lane=1),
                Word(text="right", start=3.400, end=3.700, confidence=0.80, acoustic_lane=1),
                Word(text="here)", start=3.700, end=4.200, confidence=0.80, acoustic_lane=1),
            ]
        )
    ]
    clean_asr = [
        {"text": "Hold", "start": 1.12, "end": 1.45},
        {"text": "the", "start": 1.46, "end": 1.78},
        {"text": "line", "start": 1.79, "end": 2.34},
    ]
    arms_tr, prov_tr, tel_tr, _ = fz._load_and_run_optional_mixed_performance_lattice_arm(
        official_lines=clean_official,
        vocals_prof=v_prof,
        lead_prof=l_prof,
        backing_prof=b_prof,
        asr_doc={"chunks": clean_asr},
        p105_lines=fine_p105,
    )
    assert (
        prov_tr["mixed_performance_lattice_timing_source"] == "p105_zero_encoder_damping_transfer"
    )
    assert tel_tr["mixed_performance_lattice_timing_source"] == "p105_zero_encoder_damping_transfer"
    tr_lines = [Line.model_validate(x) for x in arms_tr["mixed_performance_lattice"]]
    tr_s0 = [ln for ln in tr_lines if ln.role == "lead"]
    assert len(tr_s0) == 1
    assert [(w.start, w.end, w.role, w.acoustic_lane) for w in tr_s0[0].words] == [
        (1.123, 1.456, "lead", 0),
        (1.456, 1.789, "lead", 0),
        (1.789, 2.345, "lead", 0),
    ]
    assert _count_explicit_lane_finite_overlaps(tr_lines) == (0, 0)


def test_cross_card_parenthetical_interleaving_and_single_quote_contraction_invariance() -> None:
    """Regression guard:
    1. Multi-line parenthetical Stream-1 blocks (`'(Ooh stay'` ... `'Baby)'`) chronologically
       interleaved with Stream-0 lead lines must self-balance per card so `flatten_lines_to_streams`
       never swallows interleaved Stream-0 lead tokens into Stream 1.
    2. Outer single-quoted contractions & `'c` / `'t` words (`\"'can't...'\"`, `\"'comfort...'\"`,
       `\"'times...'\"`) remain 100% invariant (`0` token diffs, `0.000000s` timestamp diff).
    """
    dur_s = 20.0
    v_buf = _make_blank_profile_buf(dur_s)
    l_buf = _make_blank_profile_buf(dur_s)
    b_buf = _make_blank_profile_buf(dur_s)

    _paint_phrase_ctc_and_acoustics(
        v_buf, t0=2.0, t1=5.2, phrase="can't find comfort these times", char_prob=0.86
    )
    _paint_phrase_ctc_and_acoustics(
        l_buf, t0=2.0, t1=5.2, phrase="can't find comfort these times", char_prob=0.86
    )
    _paint_phrase_ctc_and_acoustics(
        b_buf, t0=1.2, t1=2.6, phrase="ooh stay", peak_db=-13.0, char_prob=0.84
    )
    _paint_phrase_ctc_and_acoustics(
        b_buf, t0=6.0, t1=7.6, phrase="baby", peak_db=-13.0, char_prob=0.84
    )

    vp = _finalize_profile(v_buf)
    lp = _finalize_profile(l_buf)
    bp = _finalize_profile(b_buf)

    # Contiguous 2-card parenthetical in input text whose timestamps [1.2..2.6s] & [6.0..7.6s] straddle Lead [2.0..5.2s] when merged chronologically!
    base_lines = [
        Line(
            words=[
                Word(text="Can't"),
                Word(text="find"),
                Word(text="comfort"),
                Word(text="these"),
                Word(text="times"),
            ],
            anchor=2.0,
        ),
        Line(
            words=[
                Word(text="(Ooh", start=1.2, end=1.9),
                Word(text="stay", start=1.9, end=2.6),
            ],
            anchor=1.2,
        ),
        Line(
            words=[Word(text="Baby)", start=6.0, end=7.6)],
            anchor=6.0,
        ),
    ]
    asr_chunks = [
        {"text": "Can't", "start": 2.00, "end": 2.55},
        {"text": "find", "start": 2.55, "end": 3.15},
        {"text": "comfort", "start": 3.15, "end": 3.95},
        {"text": "these", "start": 3.95, "end": 4.45},
        {"text": "times", "start": 4.45, "end": 5.20},
    ]

    res_base = resolve_mixed_performance_lattice(
        base_lines,
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
        asr_chunks=asr_chunks,
    )
    s0_toks, s1_toks = flatten_lines_to_streams(res_base.lines)
    assert [t.strict_token for t in s0_toks] == ["can't", "find", "comfort", "these", "times"]
    assert [t.strict_token for t in s1_toks] == ["ooh", "stay", "baby"]

    # Also verify SP-2-only mode (`enable_stream1=False`) keeps interleaved lead tokens in Stream 0
    res_sp2 = resolve_mixed_performance_lattice(
        base_lines,
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
        asr_chunks=asr_chunks,
        cfg={"enable_stream0": True, "enable_stream1": False},
    )
    s0_sp2, s1_sp2 = flatten_lines_to_streams(res_sp2.lines)
    assert [t.strict_token for t in s0_sp2] == ["can't", "find", "comfort", "these", "times"]
    assert [t.strict_token for t in s1_sp2] == ["ooh", "stay", "baby"]

    # Single-quote editorial wrappers around "can't", "comfort", "times" -> 0.000000s diff!
    quoted_lines = [
        Line(
            words=[
                Word(text="'Can't...'"),
                Word(text="[find;]"),
                Word(text="'comfort...'"),
                Word(text='"(these,)"'),
                Word(text="'times...'"),
            ],
            anchor=2.0,
        ),
        base_lines[1],
        base_lines[2],
    ]
    res_quoted = resolve_mixed_performance_lattice(
        quoted_lines,
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
        asr_chunks=asr_chunks,
    )
    sig_b = [
        (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
        for ln in res_base.lines
        for w in ln.words
    ]
    sig_q = [
        (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
        for ln in res_quoted.lines
        for w in ln.words
    ]
    assert sig_q == sig_b


def test_committed_phase110_ledger_and_readme_parity_and_tamper_detection(tmp_path) -> None:
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import run_mixed_performance_lattice_benchmark as bm

    if not bm.DEFAULT_LEDGER_PATH.is_file():
        pytest.skip("Phase 11.0 ledger not present in isolated temp checkout")

    doc = bm.verify_ledger_only(bm.DEFAULT_LEDGER_PATH, bm.DEFAULT_README_PATH)
    assert doc["arms"]["mixed_performance_lattice"]["subsets"]["all"]["combined_strict_edits"] == 42
    assert doc["arms"]["mixed_performance_lattice"]["subsets"]["all"]["stream1_strict_edits"] == 0
    assert (
        doc["arms"]["mixed_performance_lattice"]["subsets"]["all"]["zero_strict_edit_songs"] == 29
    )

    # Tampering with either the JSON payload or README.md must fail closed immediately
    tampered_ledger = tmp_path / "tampered_ledger.json"
    tampered_readme = tmp_path / "README.md"
    tampered_doc = copy.deepcopy(doc)
    tampered_doc["arms"]["mixed_performance_lattice"]["subsets"]["all"]["combined_strict_edits"] = (
        41
    )
    tampered_ledger.write_text(json.dumps(tampered_doc, indent=2), encoding="utf-8")
    tampered_readme.write_text(bm.DEFAULT_README_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(AssertionError, match="Ledger SHA-256 mismatch"):
        bm.verify_ledger_only(tampered_ledger, tampered_readme)

    tampered_readme.write_text("# Drifted README\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="README.md drifted"):
        bm.verify_ledger_only(bm.DEFAULT_LEDGER_PATH, tampered_readme)


def test_plain_editorial_quotes_preserve_single_and_multi_word_parentheticals() -> None:
    """Regression guard for red-team finding #26:
    Plain outer editorial quotes (`f'"{w.text}"'`, `f"'{w.text}'"`, `f"“{w.text}”"`) around
    1-word standalone parentheticals (`"(Ooh)"`, `"(Yeah!)"`), 1-word inline trailing
    parentheticals (`"... mine (mine)"`), and multi-word parentheticals (`"(Stay right here)"`)
    must NEVER strip the genuine Stream-1 parentheses or leak backing tokens into Stream 0
    (`0` token, lane, or timestamp diffs).
    """
    dur_s = 20.0
    v_buf = _make_blank_profile_buf(dur_s)
    l_buf = _make_blank_profile_buf(dur_s)
    b_buf = _make_blank_profile_buf(dur_s)

    _paint_phrase_ctc_and_acoustics(v_buf, t0=2.0, t1=4.2, phrase="hold the light", char_prob=0.88)
    _paint_phrase_ctc_and_acoustics(l_buf, t0=2.0, t1=4.2, phrase="hold the light", char_prob=0.88)
    _paint_phrase_ctc_and_acoustics(
        b_buf, t0=5.5, t1=6.6, phrase="ooh", peak_db=-13.0, char_prob=0.86
    )
    _paint_phrase_ctc_and_acoustics(v_buf, t0=8.0, t1=10.4, phrase="forever mine", char_prob=0.88)
    _paint_phrase_ctc_and_acoustics(l_buf, t0=8.0, t1=10.4, phrase="forever mine", char_prob=0.88)
    _paint_phrase_ctc_and_acoustics(
        b_buf, t0=10.6, t1=11.8, phrase="mine", peak_db=-13.0, char_prob=0.86
    )
    _paint_phrase_ctc_and_acoustics(
        b_buf, t0=13.0, t1=15.4, phrase="stay right here", peak_db=-13.0, char_prob=0.86
    )

    vp = _finalize_profile(v_buf)
    lp = _finalize_profile(l_buf)
    bp = _finalize_profile(b_buf)

    base_lines = [
        Line(words=[Word(text="Hold"), Word(text="the"), Word(text="light")], anchor=2.0),
        Line(words=[Word(text="(Ooh)")], anchor=5.5),
        Line(words=[Word(text="Forever"), Word(text="mine"), Word(text="(mine)")], anchor=8.0),
        Line(
            words=[Word(text="(Stay"), Word(text="right"), Word(text="here)")],
            anchor=13.0,
        ),
    ]
    asr_chunks = [
        {"text": "Hold", "start": 2.00, "end": 2.75},
        {"text": "the", "start": 2.75, "end": 3.25},
        {"text": "light", "start": 3.25, "end": 4.20},
        {"text": "Forever", "start": 8.00, "end": 9.10},
        {"text": "mine", "start": 9.10, "end": 10.40},
    ]

    res_base = resolve_mixed_performance_lattice(
        base_lines,
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
        asr_chunks=asr_chunks,
    )
    s0_base, s1_base = flatten_lines_to_streams(res_base.lines)
    assert [t.strict_token for t in s0_base] == ["hold", "the", "light", "forever", "mine"]
    assert [t.strict_token for t in s1_base] == ["ooh", "mine", "stay", "right", "here"]
    sig_base = [
        (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
        for ln in res_base.lines
        for w in ln.words
    ]

    for q_open, q_close in (('"', '"'), ("'", "'"), ("\u201c", "\u201d")):
        plain_quoted = [
            ln.model_copy(
                update={
                    "words": [
                        w.model_copy(update={"text": f"{q_open}{w.text}{q_close}"})
                        for w in ln.words
                    ]
                }
            )
            for ln in base_lines
        ]
        res_q = resolve_mixed_performance_lattice(
            plain_quoted,
            vocals_prof=vp,
            lead_prof=lp,
            backing_prof=bp,
            asr_chunks=asr_chunks,
        )
        sig_q = [
            (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
            for ln in res_q.lines
            for w in ln.words
        ]
        assert sig_q == sig_base, f"Plain quote drift under {q_open}...{q_close}"

    # Also verify adversarial audit quote-paren-punct shells preserve the exact same 1-word & multi-word parens
    res_adv = resolve_mixed_performance_lattice(
        _decorate_editorial_adversarial(base_lines, seed=2),
        vocals_prof=vp,
        lead_prof=lp,
        backing_prof=bp,
        asr_chunks=asr_chunks,
    )
    sig_adv = [
        (normalize_strict_token(w.text), w.acoustic_lane, w.start, w.end)
        for ln in res_adv.lines
        for w in ln.words
    ]
    assert sig_adv == sig_base


def test_auditor_redteam_toml_overrides_offline_cache_and_zero_dup_cohere_calls(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red-team regression tests for promoted default `Config` / `load_config` / `with_overrides`
    and `Pipeline.align` offline/cache/force edge cases (`1A..1C`, `2A..2D`).
    """
    import array
    import shutil
    import wave
    from pathlib import Path

    from deepcuts import acoustic_signals as ac_mod
    from deepcuts import pipeline as pipe_mod
    from deepcuts.config import Config, load_config, with_overrides
    from deepcuts.errors import DeepcutsError
    from deepcuts.models import Alignment, SongMeta, StemSet
    from deepcuts.phrase_repair import compute_cohere_cache_binding_key
    from deepcuts.pipeline import (
        Pipeline,
        _effective_use_phase105,
        _is_phase105_explicitly_set,
    )
    from deepcuts.stages.lyrics import load_lyrics_file
    from deepcuts.workspace import SongDir

    repo_root = Path(__file__).resolve().parents[1]
    copied_toml = tmp_path / "deepcuts.toml"
    shutil.copy2(repo_root / "deepcuts.example.toml", copied_toml)

    # 1B: load_config("deepcuts.toml") == Config(), and setting use_phase101_mbr_lattice=True yields default 105
    cfg_toml = load_config(copied_toml)
    assert cfg_toml == Config()
    assert not _is_phase105_explicitly_set(cfg_toml.align)
    assert _effective_use_phase105(cfg_toml.align)

    cfg_toml_101 = cfg_toml.model_copy(deep=True)
    cfg_toml_101.align.use_phase101_mbr_lattice = True
    assert not _is_phase105_explicitly_set(cfg_toml_101.align)
    assert not _effective_use_phase105(cfg_toml_101.align)

    # 1C: with_overrides setting BOTH 101 and 105 keeps both explicit so mutual-exclusion fails closed!
    cfg_ov_only101 = with_overrides(Config(), **{"align.use_phase101_mbr_lattice": True})
    assert not _is_phase105_explicitly_set(cfg_ov_only101.align)
    assert not _effective_use_phase105(cfg_ov_only101.align)

    cfg_ov_both = with_overrides(
        Config(),
        **{
            "align.use_phase101_mbr_lattice": True,
            "align.use_phase105_zero_encoder_damping": True,
        },
    )
    assert _is_phase105_explicitly_set(cfg_ov_both.align)
    assert _effective_use_phase105(cfg_ov_both.align)

    # Build hermetic workspace for 1A & 2A..2D with real 16kHz RIFF WAV stems
    _official_lines, v_prof, l_prof, b_prof, _asr_chunks, dur_s = _build_mixed_song_fixture()

    def _with_full_signal_arrays(p: TrackAcousticProfile) -> TrackAcousticProfile:
        nf = p.num_frames
        return dataclasses.replace(
            p,
            f0_vel_st_per_s=[0.0] * nf,
            f0_acc_st_per_s2=[0.0] * nf,
            band_db=[(-30.0,) * 8] * nf,
            shape_db=[(0.0,) * 8] * nf,
            harmonicity=[0.75 if act else 0.10 for act in p.active],
            melisma_score=[0.0] * nf,
        )

    v_prof = _with_full_signal_arrays(v_prof)
    l_prof = _with_full_signal_arrays(l_prof)
    b_prof = _with_full_signal_arrays(b_prof)
    sd = SongDir(tmp_path / "RedTeam Artist - RedTeam Song").create()
    sd.save_meta(
        SongMeta(artist="RedTeam Artist", title="RedTeam Song", duration=dur_s, source="syn")
    )
    sr = 16000
    pcm_bytes = array.array("h", [0] * int(dur_s * sr)).tobytes()
    for stem_name in ("vocals.wav", "instrumental.wav", "karaoke.wav", "lead.wav", "backing.wav"):
        with wave.open(str(sd.stems_dir / stem_name), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_bytes)
    stems = StemSet(
        vocals=sd.stems_dir / "vocals.wav",
        instrumental=sd.stems_dir / "instrumental.wav",
        karaoke=sd.stems_dir / "karaoke.wav",
        lead=sd.stems_dir / "lead.wav",
        backing=sd.stems_dir / "backing.wav",
    )
    sd.save_stems(stems)

    prof_by_stem = {"vocals.wav": v_prof, "lead.wav": l_prof, "backing.wav": b_prof}
    monkeypatch.setattr(
        ac_mod,
        "extract_label_free_acoustic_profile",
        lambda _r, *, stem_name="vocals.wav", **_k: prof_by_stem[stem_name],
    )
    _s, _sr, _wb, pcm_sha, _rk = ac_mod.resolve_alignment_vocal_pcm_16k(
        sd.root, stem_name="vocals.wav"
    )
    monkeypatch.setattr("deepcuts.evals.find_uncovered_vocal_windows", lambda *a, **k: [])

    def _fake_align(_meta, lyr_in, _stems, _cfg):
        out_lns: list[Line] = []
        cursor = 1.80
        for ln in lyr_in.lines:
            ws = []
            for wi, w in enumerate(ln.words):
                s = round(cursor + wi * 0.40, 3)
                e = round(s + 0.35, 3)
                ws.append(w.model_copy(update={"start": s, "end": e, "confidence": 0.9}))
            cursor = float(ws[-1].end) + 0.25  # type: ignore[arg-type]
            out_lns.append(ln.model_copy(update={"words": ws}))
        return Alignment(lines=out_lns, aligner="qwen3", stem="vocals.wav", strategy="islands")

    monkeypatch.setattr(pipe_mod, "run_alignment", _fake_align)

    lyr_p = sd.write_lyrics("[00:01.80] Hold the line (stay right here)\n", "lrc", "lrclib:rt")
    lyrics = load_lyrics_file(lyr_p, "lrclib:rt")

    # Verify 1C actually raises mutual-exclusion DeepcutsError inside _apply_canonical_phase59_recipe
    raw_toks = [[w.text for w in ln.words] for ln in lyrics.lines]
    raw_bind = compute_cohere_cache_binding_key(
        pcm_16k_sha256=pcm_sha,
        lines_or_tokens=raw_toks,
        model_id=cfg_ov_both.align.cohere_model_id,
    )
    (sd.root / "cohere_nano_cache.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": cfg_ov_both.align.cohere_model_id,
                "pcm_16k_sha256": pcm_sha,
                "full_song": {
                    "pcm_16k_sha256": pcm_sha,
                    "model_id": cfg_ov_both.align.cohere_model_id,
                    "cache_binding_sha256": raw_bind,
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {
                                    "text": t,
                                    "start": round(1.8 + i * 0.3, 3),
                                    "end": round(2.05 + i * 0.3, 3),
                                }
                                for i, t in enumerate(raw_toks[0])
                            ]
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {"chunks": []},
                },
                "windows": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DeepcutsError, match="Mutually exclusive alignment"):
        Pipeline(cfg_ov_both)._apply_canonical_phase59_recipe(
            sd, stems, _fake_align(sd.load_meta(), lyrics, stems, cfg_ov_both), prof=v_prof
        )
    (sd.root / "cohere_nano_cache.json").unlink()

    # 1A: Copied deepcuts.example.toml -> local Pipeline(load_config("deepcuts.toml")).align() without cache succeeds!
    cfg_1a = load_config(copied_toml)
    cfg_1a.library = tmp_path
    aln_1a = Pipeline(cfg_1a, force=("align",)).align(sd, lyrics, stems)
    assert "+mixed_performance_lattice" in aln_1a.aligner

    # 2B: Same line count (1 line) in cohere_nano_cache.json, but tokens differ after Mixed Lattice strips
    # inline parenthetical ("Hold the line (stay right here)" -> "Hold the line") and cohere_runner is None!
    (sd.root / "cohere_nano_cache.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": cfg_1a.align.cohere_model_id,
                "pcm_16k_sha256": pcm_sha,
                "full_song": {
                    "pcm_16k_sha256": pcm_sha,
                    "model_id": cfg_1a.align.cohere_model_id,
                    "cache_binding_sha256": raw_bind,
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {
                                    "text": t,
                                    "start": round(1.8 + i * 0.3, 3),
                                    "end": round(2.05 + i * 0.3, 3),
                                }
                                for i, t in enumerate(raw_toks[0])
                            ]
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {"text": "Hold", "start": 1.80, "end": 2.10},
                            {"text": "the", "start": 2.10, "end": 2.40},
                            {"text": "line", "start": 2.40, "end": 2.90},
                        ]
                    },
                },
                "windows": [],
            }
        ),
        encoding="utf-8",
    )
    aln_2b = Pipeline(cfg_1a, force=("align",)).align(sd, lyrics, stems)
    assert [w.text for ln in aln_2b.lines if ln.role == "lead" for w in ln.words] == [
        "Hold",
        "the",
        "line",
    ]

    # 2A & 2C: Clean 1-line Stream-0 song with SHA-valid full_song in cache, force=("align",), cohere_runner=None,
    # where full_song triggers a disputed selective window (>500ms shift) while "windows": [] is empty!
    clean_lyr_p = sd.write_lyrics("[00:01.80] Hold the line\n", "lrc", "lrclib:clean")
    clean_lyrics = load_lyrics_file(clean_lyr_p, "lrclib:clean")
    clean_toks = [["Hold", "the", "line"]]
    clean_bind = compute_cohere_cache_binding_key(
        pcm_16k_sha256=pcm_sha,
        lines_or_tokens=clean_toks,
        model_id=cfg_1a.align.cohere_model_id,
    )
    (sd.root / "cohere_nano_cache.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": cfg_1a.align.cohere_model_id,
                "pcm_16k_sha256": pcm_sha,
                "full_song": {
                    "pcm_16k_sha256": pcm_sha,
                    "model_id": cfg_1a.align.cohere_model_id,
                    "cache_binding_sha256": clean_bind,
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {"text": "Hold", "start": 4.20, "end": 4.60},
                                {"text": "the", "start": 4.60, "end": 4.95},
                                {"text": "line", "start": 4.95, "end": 5.50},
                            ]
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {"text": "Hold", "start": 4.20, "end": 4.60},
                            {"text": "the", "start": 4.60, "end": 4.95},
                            {"text": "line", "start": 4.95, "end": 5.50},
                        ]
                    },
                },
                "windows": [],
            }
        ),
        encoding="utf-8",
    )
    aln_2ac = Pipeline(cfg_1a, force=("align",)).align(sd, clean_lyrics, stems)
    assert len(aln_2ac.lines) == 1

    # 2D: With active full CohereRunner + force=("align",) on a 0-mutation song, run_full_songs is called ONCE (not twice!)
    class _CountingFullCohereRunner:
        def __init__(self) -> None:
            self.full_calls = 0
            self.win_calls = 0

        def run_full_songs(self, reqs):
            self.full_calls += 1
            r = reqs[0]
            return [
                {
                    "song_key": r["song_key"],
                    "pcm_16k_sha256": r["pcm_16k_sha256"],
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {"text": "Hold", "start": 1.80, "end": 2.15},
                                {"text": "the", "start": 2.20, "end": 2.55},
                                {"text": "line", "start": 2.60, "end": 2.95},
                            ]
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {"text": "Hold", "start": 1.80, "end": 2.15},
                            {"text": "the", "start": 2.20, "end": 2.55},
                            {"text": "line", "start": 2.60, "end": 2.95},
                        ]
                    },
                    "elapsed_gpu_s": 0.05,
                    "num_audio_chunks": 1,
                }
            ]

        def run_forced_windows(self, wins):
            self.win_calls += len(wins)
            return [
                {
                    **{k: v for k, v in w.items() if k != "wav_16k_mono_bytes"},
                    "unaligned_subwords": 0,
                    "elapsed_gpu_s": 0.01,
                    "lines": [
                        [
                            {"text": "Hold", "start": 1.80, "end": 2.15},
                            {"text": "the", "start": 2.20, "end": 2.55},
                            {"text": "line", "start": 2.60, "end": 2.95},
                        ]
                    ],
                }
                for w in wins
            ]

    counting_runner = _CountingFullCohereRunner()
    aln_2d = Pipeline(cfg_1a, force=("align",), cohere_runner=counting_runner).align(
        sd, clean_lyrics, stems
    )
    assert counting_runner.full_calls == 1
    assert "+phase105_zero_encoder_damping+mixed_performance_lattice" in aln_2d.aligner
