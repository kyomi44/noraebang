"""Hermetic unit, invariance, adversarial stress, and ledger-parity tests for Phase 11.1 Release Physics.

All unit tests run 100% in memory with synthetic acoustic profiles (zero dependency on `HOME`,
external audio caches, or cloud calls — passing with `HOME=/nonexistent`).
"""

from __future__ import annotations

import copy
import dataclasses
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from deepcuts.acoustic_signals import TrackAcousticProfile  # noqa: E402
from deepcuts.intra_phrase_fusion import _explicit_lane_overlaps_non_enlarging_ms  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.phase111_release_physics import (  # noqa: E402
    PHASE111_PILLAR_A_LOAO_GRID,
    PHASE111_PILLAR_B_LOAO_GRID,
    PHASE111_RELEASE_PHYSICS_CODE_FILES,
    Phase111ReleasePhysicsConfig,
    apply_phase111_release_physics,
    compute_phase111_release_physics_code_sha256,
)
from deepcuts.preflight import _check_structural_integrity  # noqa: E402


def _make_blank_profile(duration_s: float = 10.0, frame_s: float = 0.02) -> TrackAcousticProfile:
    nf = int(round(duration_s / frame_s))
    ctc = {ch: [-10.0] * nf for ch in "abcdefghijklmnopqrstuvwxyz"}
    ctc["_"] = [-0.01] * nf
    return TrackAcousticProfile(
        frame_s=frame_s,
        duration=duration_s,
        levels_db=[-52.0] * nf,
        eff_db=[-52.0] * nf,
        sbr_weights=[0.05] * nf,
        active=[False] * nf,
        onset_strength=[0.02] * nf,
        f0_voiced=[False] * nf,
        f0_hz=[0.0] * nf,
        f0_midi=[0.0] * nf,
        f0_confidence=[0.0] * nf,
        f0_source="synthetic",
        harmonicity=[0.10] * nf,
        cross_stem_coherence=[0.05] * nf,
        loud_floor_db=-24.0,
        breath_floor_db=-34.0,
        ctc_char_log_posteriors=ctc,
    )


def _paint_vocal(
    prof: TrackAcousticProfile,
    t0: float,
    t1: float,
    *,
    db: float = -12.0,
    sbr: float = 0.90,
    midi: float = 60.0,
    f0_conf: float = 0.92,
    coher: float = 0.05,
    onset: float = 0.04,
    ctc_char: str | None = None,
    ctc_prob: float = 0.70,
) -> None:
    fs = prof.frame_s
    nf = prof.num_frames
    i0 = max(0, min(nf - 1, int(round(t0 / fs))))
    i1 = max(i0 + 1, min(nf, int(round(t1 / fs))))
    hz = 440.0 * (2.0 ** ((midi - 69.0) / 12.0)) if midi > 20.0 else 0.0
    for f in range(i0, i1):
        prof.eff_db[f] = db
        prof.levels_db[f] = db
        prof.sbr_weights[f] = sbr
        prof.active[f] = True
        prof.onset_strength[f] = onset
        prof.f0_voiced[f] = midi > 20.0
        prof.f0_midi[f] = midi
        prof.f0_hz[f] = hz
        prof.f0_confidence[f] = f0_conf if midi > 20.0 else 0.0
        prof.harmonicity[f] = f0_conf if midi > 20.0 else 0.1
        prof.cross_stem_coherence[f] = coher
        if ctc_char is not None and prof.ctc_char_log_posteriors is not None:
            prof.ctc_char_log_posteriors[ctc_char][f] = math.log(max(1e-4, ctc_prob))
            prof.ctc_char_log_posteriors["_"][f] = math.log(max(1e-4, 1.0 - ctc_prob))


def _line(*pairs: tuple[str, float, float], lane: int | None = None) -> Line:
    return Line(
        words=[Word(text=t, start=s, end=e, acoustic_lane=lane) for t, s, e in pairs],
    )


def test_phase111_code_sha_and_config_ablation_controls() -> None:
    assert PHASE111_RELEASE_PHYSICS_CODE_FILES == ("phase111_release_physics.py",)
    sha = compute_phase111_release_physics_code_sha256()
    assert len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)

    # Subtraction-Gate default: Pillar A disabled (opt-in only), Pillar B enabled (`B_cons`).
    default_cfg = Phase111ReleasePhysicsConfig()
    assert default_cfg.enable_pillar_a is False
    assert default_cfg.enable_pillar_b is True
    assert default_cfg.b_stem_bleed_active_pk_max_db == -6.0
    assert default_cfg.b_min_ext_voiced_frac == 0.25

    cfg = Phase111ReleasePhysicsConfig.coerce({"enable_pillar_a": True, "ignored_key": 123})
    assert cfg.enable_pillar_a is True and cfg.enable_pillar_b is True
    assert dict(PHASE111_PILLAR_A_LOAO_GRID)["A_bal"]["a_min_trim_s"] == 0.28
    assert dict(PHASE111_PILLAR_B_LOAO_GRID)["B_cons"]["b_min_extension_s"] == 0.26

    # Both pillars disabled -> exact no-op
    prof = _make_blank_profile(6.0)
    lines = [_line(("hello", 1.0, 2.0))]
    res = apply_phase111_release_physics(
        lines,
        prof,
        config=Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=False),
    )
    assert res.changed_words_count == 0
    assert res.lines[0].words[0].end == 2.0


def test_pillar_a_dead_silence_trim_with_next_line_reattack_and_open_gap_guard() -> None:
    prof = _make_blank_profile(12.0)
    # Anchor song p95 at -12 dB
    _paint_vocal(prof, 0.20, 1.80, db=-12.0, sbr=0.92, midi=60.0)
    # Line 1 final word "playing": active [1.00, 1.80], dead silence [1.80, 2.74],
    # next-line intake ramp [2.74, 2.94] BEFORE gap-stuffed end=2.94 (gap_next=0.04s)!
    _paint_vocal(prof, 2.74, 4.00, db=-14.0, sbr=0.80, midi=62.0)

    # Line 2 final word "waiting": active [4.50, 5.50], then 1.20s quiet tail [5.50, 6.70]
    # with an OPEN gap to next line (7.50, gap_next=0.80s > 0.10s) -> NOT gap-stuffed, preserved!
    _paint_vocal(prof, 4.50, 5.50, db=-12.0, sbr=0.88, midi=64.0)
    _paint_vocal(prof, 7.50, 8.80, db=-12.0, sbr=0.90, midi=65.0)

    lines = [
        _line(("keep", 0.20, 0.98), ("playing", 1.00, 2.94)),
        _line(("always", 2.98, 4.46), ("waiting", 4.50, 6.70)),
        _line(("done", 7.50, 8.80)),
    ]
    nano_lines = [
        _line(("keep", 0.20, 0.98), ("playing", 1.00, 1.78)),
        _line(("always", 2.98, 4.46), ("waiting", 4.50, 5.42)),
        _line(("done", 7.50, 8.80)),
    ]

    res = apply_phase111_release_physics(
        lines,
        prof,
        full_nano_lines=nano_lines,
        config=Phase111ReleasePhysicsConfig(enable_pillar_a=True, enable_pillar_b=False),
    )
    assert res.pillar_a_edits_count == 1
    assert res.pillar_b_edits_count == 0
    # "playing" trimmed cleanly back to ~1.86s despite next-line ramp at 2.74..2.94s
    e_playing = res.lines[0].words[1].end
    assert e_playing is not None and 1.80 <= e_playing <= 1.94
    assert res.edits[0].sub_reason == "local_corrob_gapstuff"
    # "waiting" (open gap_next=0.80s) must NOT be speculatively trimmed
    assert res.lines[1].words[1].end == 6.70
    assert _explicit_lane_overlaps_non_enlarging_ms(lines, res.lines)


def test_pillar_a_held_note_preservation_sbr_dip_vocable_and_backing_lane_guards() -> None:
    prof = _make_blank_profile(15.0)
    # Anchor p95 at -12 dB
    _paint_vocal(prof, 0.20, 1.20, db=-12.0, sbr=0.92, midi=60.0)
    # Quiet breathy held sustain [1.30, 3.80] (-24 dB = -12 dB rel p95, sbr=0.55) with early Nano=1.80
    _paint_vocal(prof, 1.30, 3.80, db=-24.0, sbr=0.55, midi=60.0, f0_conf=0.70)
    # Non-lexical vocable "ooh" [4.00, 5.40] with dead silence tail [4.60, 5.40] -> must be skipped
    _paint_vocal(prof, 4.00, 4.60, db=-12.0, sbr=0.90, midi=60.0)
    # Backing-lane word (lane=1) [6.00, 7.40] with dead silence tail [6.50, 7.40] -> must be skipped
    _paint_vocal(prof, 6.00, 6.50, db=-12.0, sbr=0.90, midi=60.0)
    # SBR-dipped held vocal under loud guitar fill [8.00, 10.40]: raw levels_db stays strong (-17 dB)
    # while SBR penalty depresses eff_db to -34 dB & sbr=0.25 -> raw levels_db guard MUST protect it!
    _paint_vocal(prof, 8.00, 8.80, db=-12.0, sbr=0.90, midi=62.0)
    _paint_vocal(prof, 8.80, 10.40, db=-34.0, sbr=0.25, midi=62.0)
    for f in range(int(round(8.80 / prof.frame_s)), int(round(10.40 / prof.frame_s))):
        prof.levels_db[f] = -17.0
    _paint_vocal(prof, 10.44, 11.60, db=-12.0, sbr=0.90, midi=64.0)

    lines = [
        _line(("hold", 0.20, 1.20), ("waiting", 1.30, 3.80), lane=0),
        _line(("ooh", 4.00, 5.40), lane=0),
        _line(("echo", 6.00, 7.40), lane=1),
        _line(("sustain", 8.00, 10.40), lane=0),
        _line(("next", 10.44, 11.60), lane=0),
    ]
    nano = [
        _line(("hold", 0.20, 1.20), ("waiting", 1.30, 1.80), lane=0),
        _line(("ooh", 4.00, 4.58), lane=0),
        _line(("echo", 6.00, 6.48), lane=1),
        _line(("sustain", 8.00, 8.78), lane=0),
        _line(("next", 10.44, 11.60), lane=0),
    ]

    res = apply_phase111_release_physics(
        lines,
        prof,
        full_nano_lines=nano,
        config=Phase111ReleasePhysicsConfig(enable_pillar_a=True, enable_pillar_b=False),
    )
    assert res.pillar_a_edits_count == 0
    assert res.lines[0].words[1].end == 3.80
    assert res.lines[1].words[0].end == 5.40
    assert res.lines[2].words[0].end == 7.40
    assert res.lines[3].words[0].end == 10.40


def test_pillar_b_voiced_sustain_extend_octave_flip_and_ctc_asr_caps() -> None:
    prof = _make_blank_profile(10.0)
    # Active held note [1.00, 2.40] chopped early at 1.50s, next line at 3.50s
    _paint_vocal(prof, 1.00, 2.40, db=-12.0, sbr=0.90, midi=60.0, f0_conf=0.92, coher=0.05)
    # Inject a true SwiftF0 +12.0 st octave-doubling glitch on 3 frames [1.80, 1.86]
    _paint_vocal(prof, 1.80, 1.86, db=-12.0, sbr=0.90, midi=72.0, f0_conf=0.88, coher=0.05)
    # Second line [3.50, 4.50] with continuous voicing through 5.60, but a foreign phoneme 'k' at 4.90
    _paint_vocal(prof, 3.50, 5.60, db=-12.0, sbr=0.90, midi=62.0, f0_conf=0.92, coher=0.05)
    _paint_vocal(
        prof, 4.90, 5.00, db=-12.0, sbr=0.90, midi=62.0, f0_conf=0.92, ctc_char="k", ctc_prob=0.80
    )
    _paint_vocal(prof, 7.00, 8.00, db=-12.0, sbr=0.90, midi=64.0)

    lead_db = [
        -12.0 if (1.0 <= i * 0.05 <= 2.40 or 3.50 <= i * 0.05 <= 5.60) else -52.0
        for i in range(200)
    ]
    back_db = [-52.0 for _ in range(200)]

    lines = [
        _line(("shine", 1.00, 1.50)),
        _line(("you", 3.50, 4.20)),
        _line(("end", 7.00, 8.00)),
    ]
    res = apply_phase111_release_physics(
        lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.05,
        config=Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=True),
    )
    assert res.pillar_b_edits_count == 2
    # Line 0 extends right across the +12 st octave glitch to ~2.40s
    e0 = res.lines[0].words[0].end
    assert e0 is not None and 2.34 <= e0 <= 2.46
    # Line 1 extends to foreign CTC consonant 'k' stop at ~4.90s (NOT past 4.92s!)
    e1 = res.lines[1].words[0].end
    assert e1 is not None and 4.84 <= e1 <= 4.94


def test_pillar_b_vetoes_backing_bleed_instrumental_bed_and_8st_pitch_jump() -> None:
    prof = _make_blank_profile(14.0)
    # Trap 1: Backing-only bleed after e=1.50s (vocals stays loud, lead drops to -45 dB, backing takes over)
    _paint_vocal(prof, 1.00, 2.50, db=-12.0, sbr=0.90, midi=60.0, f0_conf=0.92, coher=0.05)
    # Trap 2: Instrumental synth/guitar bed after e=4.50s (high cross_stem_coherence=0.72, low sbr=0.25)
    _paint_vocal(prof, 4.00, 4.50, db=-12.0, sbr=0.90, midi=60.0, f0_conf=0.92, coher=0.05)
    _paint_vocal(prof, 4.50, 6.00, db=-14.0, sbr=0.25, midi=60.0, f0_conf=0.85, coher=0.72)
    # Trap 3: Non-octave 8-semitone pitch jump after e=8.50s (52.0 -> 44.0, NOT 12 +/- 1.5 st!)
    _paint_vocal(prof, 8.00, 8.50, db=-12.0, sbr=0.90, midi=52.0, f0_conf=0.92, coher=0.05)
    _paint_vocal(prof, 8.50, 9.80, db=-12.0, sbr=0.90, midi=44.0, f0_conf=0.92, coher=0.05)
    _paint_vocal(prof, 11.50, 12.50, db=-12.0, sbr=0.90, midi=60.0)

    lead_db = []
    back_db = []
    for i in range(280):
        t = i * 0.05
        if 1.0 <= t <= 1.50:
            lead_db.append(-12.0)
            back_db.append(-50.0)
        elif 1.50 < t <= 2.50:
            # Backing-only bleed!
            lead_db.append(-44.0)
            back_db.append(-12.0)
        elif (4.0 <= t <= 6.0) or (8.0 <= t <= 9.8) or (11.5 <= t <= 12.5):
            lead_db.append(-12.0)
            back_db.append(-50.0)
        else:
            lead_db.append(-52.0)
            back_db.append(-52.0)

    lines = [
        _line(("bleed", 1.00, 1.50)),
        _line(("synth", 4.00, 4.50)),
        _line(("jump", 8.00, 8.50)),
        _line(("end", 11.50, 12.50)),
    ]
    res = apply_phase111_release_physics(
        lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.05,
        config=Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=True),
    )
    assert res.pillar_b_edits_count == 0
    assert [ln.words[0].end for ln in res.lines] == [1.50, 4.50, 8.50, 12.50]


def test_pillar_b_adversarial_c1_c2_bleed_and_c3_unvoiced_bed_vetoes() -> None:
    """Adversarial falsification regressions C1, C2, C3 verified by rel-critic."""
    prof = _make_blank_profile(16.0)
    # C1: Unison -> backing Roformer bleed: lead drops -8.5 dB while backing holds 0 dB (-12 dB)
    _paint_vocal(prof, 1.00, 2.50, db=-12.0, sbr=0.90, midi=60.0, f0_conf=0.90, coher=0.05)
    # C2: Post-word backing entry: lead drops -9.0 dB while backing jumps +40 dB (-52 -> -12 dB)
    _paint_vocal(prof, 5.00, 6.50, db=-12.0, sbr=0.90, midi=62.0, f0_conf=0.90, coher=0.05)
    # C3: 100% unvoiced guitar/noise/hiss bed [9.50, 10.50] at eff_pk=-5 dB, sbr=0.76, coher=0.19
    _paint_vocal(prof, 9.00, 9.50, db=-12.0, sbr=0.90, midi=64.0, f0_conf=0.92, coher=0.05)
    _paint_vocal(
        prof,
        9.50,
        10.50,
        db=-17.0,
        sbr=0.76,
        midi=0.0,
        f0_conf=0.0,
        coher=0.19,
    )
    # Control (must still extend): brief unvoiced boundary dip [12.50, 12.60] followed by voiced sustain [12.60, 13.60]
    _paint_vocal(prof, 12.00, 12.50, db=-12.0, sbr=0.90, midi=64.0, f0_conf=0.92, coher=0.05)
    _paint_vocal(prof, 12.50, 12.60, db=-14.0, sbr=0.80, midi=0.0, f0_conf=0.0, coher=0.10)
    _paint_vocal(prof, 12.60, 13.60, db=-12.0, sbr=0.90, midi=64.0, f0_conf=0.90, coher=0.05)
    _paint_vocal(prof, 14.50, 15.50, db=-12.0, sbr=0.90, midi=60.0, f0_conf=0.90, coher=0.05)

    lead_db = []
    back_db = []
    for i in range(320):
        t = i * 0.05
        if 1.00 <= t <= 1.50:
            # C1 word core: unison lead + backing
            lead_db.append(-12.0)
            back_db.append(-12.0)
        elif 1.50 < t <= 2.50:
            # C1 post-end: lead drops -8.5 dB, backing holds 0 dB!
            lead_db.append(-20.5)
            back_db.append(-12.0)
        elif 5.00 <= t <= 5.50:
            # C2 word core: lead solo, backing silent
            lead_db.append(-12.0)
            back_db.append(-52.0)
        elif 5.50 < t <= 6.50:
            # C2 post-end: lead drops -9.0 dB, backing enters +40 dB!
            lead_db.append(-21.0)
            back_db.append(-12.0)
        elif (9.00 <= t <= 10.50) or (12.00 <= t <= 13.60) or (14.50 <= t <= 15.50):
            lead_db.append(-12.0)
            back_db.append(-52.0)
        else:
            lead_db.append(-52.0)
            back_db.append(-52.0)

    lines = [
        _line(("unison", 1.00, 1.50)),
        _line(("entry", 5.00, 5.50)),
        _line(("hiss", 9.00, 9.50)),
        _line(("bridge", 12.00, 12.50)),
        _line(("end", 14.50, 15.50)),
    ]
    res = apply_phase111_release_physics(
        lines,
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=0.05,
    )
    assert res.pillar_a_edits_count == 0
    assert res.pillar_b_edits_count == 1
    assert res.lines[0].words[0].end == 1.50  # C1 vetoed
    assert res.lines[1].words[0].end == 5.50  # C2 vetoed
    assert res.lines[2].words[0].end == 9.50  # C3 vetoed
    e_bridge = res.lines[3].words[0].end
    assert (
        e_bridge is not None and 13.45 <= e_bridge <= 13.65
    )  # unvoiced bdry -> voiced sustain kept
    assert res.lines[4].words[0].end == 15.50


def test_stale_floor_12db_float32_gain_and_editorial_invariances() -> None:
    prof = _make_blank_profile(12.0)
    # Line 0: Pillar A gap-stuff across dead silence (active only under opt-in enable_pillar_a=True)
    _paint_vocal(prof, 0.40, 1.40, db=-12.0, sbr=0.90, midi=60.0)
    # Line 1: Pillar B early-chopped sustain (active under default config)
    _paint_vocal(prof, 2.50, 5.20, db=-12.0, sbr=0.90, midi=64.0)
    _paint_vocal(prof, 7.50, 8.80, db=-12.0, sbr=0.90, midi=62.0)

    lead_db = [
        -12.0
        if (0.40 <= i * 0.05 <= 1.40 or 2.50 <= i * 0.05 <= 5.20 or 7.50 <= i * 0.05 <= 8.80)
        else -52.0
        for i in range(240)
    ]
    back_db = [-52.0 for _ in range(240)]

    lines = [
        _line(("fade", 0.40, 2.46)),
        _line(("hold", 2.50, 3.60)),
        _line(("fin", 7.50, 8.80)),
    ]
    nano = [
        _line(("fade", 0.40, 1.38)),
        _line(("hold", 2.50, 3.60)),
        _line(("fin", 7.50, 8.80)),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Verify BOTH default (Pillar B only) AND opt-in (Pillar A+B)
        for cfg_mode, exp_a, exp_b in (
            (Phase111ReleasePhysicsConfig(), 0, 1),
            (Phase111ReleasePhysicsConfig(enable_pillar_a=True, enable_pillar_b=True), 1, 1),
        ):
            res0 = apply_phase111_release_physics(
                lines,
                prof,
                full_nano_lines=nano,
                lead_levels_db=lead_db,
                backing_levels_db=back_db,
                stem_frame_s=0.05,
                config=cfg_mode,
            )
            assert res0.pillar_a_edits_count == exp_a
            assert res0.pillar_b_edits_count == exp_b
            sig0 = [(w.start, w.end) for ln in res0.lines for w in ln.words]

            # 6 arbitrary float32 shifts with STALE unshifted breath_floor_db/loud_floor_db
            # AND opposite-sign lead vs. backing gain shifts!
            for g_db in (-12.0, -7.35, -0.37, 0.37, 7.35, 12.0):
                g32 = np.float32(g_db)
                p_sh = dataclasses.replace(
                    copy.copy(prof),
                    eff_db=(np.asarray(prof.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
                    levels_db=(np.asarray(prof.levels_db, dtype=np.float32) + g32)
                    .astype(float)
                    .tolist(),
                )
                lf_sh = (np.asarray(lead_db, dtype=np.float32) + g32).astype(float).tolist()
                bk_sh = (np.asarray(back_db, dtype=np.float32) - g32).astype(float).tolist()
                res_sh = apply_phase111_release_physics(
                    lines,
                    p_sh,
                    full_nano_lines=nano,
                    lead_levels_db=lf_sh,
                    backing_levels_db=bk_sh,
                    stem_frame_s=0.05,
                    config=cfg_mode,
                )
                sig_sh = [(w.start, w.end) for ln in res_sh.lines for w in ln.words]
                assert sig_sh == sig0

            # Asymmetric editorial decoration: lines decorated, full_nano untouched!
            decor_lines = [
                ln.model_copy(
                    update={
                        "role": "backing" if i % 2 == 0 else "mixed",
                        "audio_route": "keep" if i % 2 == 0 else "sing",
                        "singer": "B",
                        "words": [
                            w.model_copy(
                                update={
                                    "text": f'"({w.text}?!)"',
                                    "role": "backing" if i % 2 == 0 else "lead",
                                    "audio_route": "keep" if i % 2 == 0 else "sing",
                                }
                            )
                            for w in ln.words
                        ],
                    }
                )
                for i, ln in enumerate(lines)
            ]
            res_dec = apply_phase111_release_physics(
                decor_lines,
                prof,
                full_nano_lines=nano,
                lead_levels_db=lead_db,
                backing_levels_db=back_db,
                stem_frame_s=0.05,
                config=cfg_mode,
            )
            sig_dec = [(w.start, w.end) for ln in res_dec.lines for w in ln.words]
            assert sig_dec == sig0
            assert res_dec.lines[0].role == "backing"
            assert res_dec.lines[0].audio_route == "keep"
            assert res_dec.lines[0].words[0].text == '"(fade?!)"'


def test_corrupt_profile_nan_inf_safety_and_preflight_structural_cleanliness() -> None:
    prof = _make_blank_profile(8.0)
    _paint_vocal(prof, 1.00, 3.00, db=-12.0, sbr=0.90, midi=60.0)
    prof.eff_db[0] = float("nan")
    prof.eff_db[1] = float("-inf")
    prof.eff_db[2] = float("inf")
    prof.f0_midi[10] = float("nan")
    assert prof.ctc_char_log_posteriors is not None
    prof.ctc_char_log_posteriors["a"][5] = float("nan")
    prof.ctc_char_log_posteriors["_"][6] = float("inf")
    prof_dirty = dataclasses.replace(
        prof,
        duration=float("nan"),
        breath_floor_db=float("-inf"),
        loud_floor_db=float("nan"),
    )

    lines = [
        _line(("hold", 1.00, 1.50)),
        Line(words=[Word(text="ghost", start=None, end=None)]),
        _line(("end", 5.00, 6.00)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = apply_phase111_release_physics(
            lines,
            prof_dirty,
            lead_levels_db=[float("nan"), -12.0, float("-inf"), -50.0],
            backing_levels_db=[float("inf"), -50.0],
            stem_frame_s=float("nan"),
        )
    assert _explicit_lane_overlaps_non_enlarging_ms(lines, res.lines)
    # Clean subset without intentional None word passes preflight structural integrity
    pf_clean = _check_structural_integrity([res.lines[0], res.lines[2]], 8.0, ear_verified=False)
    assert not any(iss.severity == "fail" for iss in pf_clean)


def test_committed_phase111_ledger_and_readme_hermetic_parity() -> None:
    from run_phase111_release_physics_benchmark import (
        DEFAULT_LEDGER_PATH,
        DEFAULT_README_PATH,
        verify_ledger_only,
    )

    if not DEFAULT_LEDGER_PATH.is_file():
        pytest.skip("Phase 11.1 ledger not yet generated")
    verify_ledger_only(DEFAULT_LEDGER_PATH, DEFAULT_README_PATH)
