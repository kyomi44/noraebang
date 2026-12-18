"""Phase 7.0 unit tests: Bidirectional Post-Alignment Karaoke Stem Router."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.models import Alignment, Line, Word
from deepcuts.research_harness import sha256_file
from deepcuts.stem_router import (
    apply_complementary_linear_routing,
    build_complementary_gain_envelopes,
    decompose_alignment_vocal_events,
    plan_bidirectional_stem_routing,
    read_wav_float32,
    route_song_karaoke_stems,
    write_wav_pcm16,
)


def _make_synthetic_profile(
    duration_s: float = 12.0,
    frame_s: float = 0.02,
    default_db: float = -75.0,
) -> TrackAcousticProfile:
    n = int(round(duration_s / frame_s))
    alphabet = "abcdefghijklmnopqrstuvwxyz' "
    ctc = {ch: [-9.0] * n for ch in alphabet}
    ctc["_"] = [-0.05] * n
    return TrackAcousticProfile(
        frame_s=frame_s,
        duration=duration_s,
        levels_db=[default_db] * n,
        eff_db=[default_db] * n,
        sbr_weights=[0.9] * n,
        active=[False] * n,
        onset_strength=[0.0] * n,
        f0_voiced=[False] * n,
        f0_hz=[0.0] * n,
        f0_midi=[0.0] * n,
        f0_confidence=[0.0] * n,
        f0_source="synthetic",
        loud_floor_db=-24.0,
        breath_floor_db=-45.0,
        ctc_char_log_posteriors=ctc,
    )


def _paint_voiced_span(
    prof: TrackAcousticProfile,
    s0: float,
    s1: float,
    *,
    db: float,
    midi: float,
    active_chars: str = "",
) -> None:
    fa = max(0, int(round(s0 / prof.frame_s)))
    fb = min(prof.num_frames, int(round(s1 / prof.frame_s)))
    chars = [c for c in active_chars.lower() if c.isalpha()]
    for idx, f in enumerate(range(fa, fb)):
        prof.levels_db[f] = db
        prof.eff_db[f] = db
        prof.active[f] = db > -48.0
        if midi > 0.0:
            prof.f0_voiced[f] = True
            prof.f0_midi[f] = midi
            prof.f0_hz[f] = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
            prof.f0_confidence[f] = 0.95
        if chars and prof.ctc_char_log_posteriors is not None:
            ch = chars[min(len(chars) - 1, (idx * len(chars)) // max(1, fb - fa))]
            prof.ctc_char_log_posteriors[ch][f] = -0.18
            prof.ctc_char_log_posteriors["_"][f] = -2.20


def test_unison_and_220ms_slapback_bleed_transfer_to_lead() -> None:
    lead_p = _make_synthetic_profile(duration_s=10.0)
    back_p = _make_synthetic_profile(duration_s=10.0)

    # Line 1 (1.0-2.5s): unison stereo double in backing
    _paint_voiced_span(lead_p, 1.0, 2.5, db=-22.0, midi=64.0, active_chars="hello")
    _paint_voiced_span(back_p, 1.0, 2.5, db=-26.0, midi=64.1, active_chars="hello")

    # Line 2 (2.9-4.5s): 220 ms delayed slapback melody (stepping 60 -> 64 -> 67 so 0ms lag mismatches!)
    for k, m_note in enumerate((60.0, 64.0, 67.0, 71.0)):
        seg_s = 2.9 + k * 0.40
        seg_e = seg_s + 0.36
        _paint_voiced_span(lead_p, seg_s, seg_e, db=-23.0, midi=m_note, active_chars="alone")
        _paint_voiced_span(
            back_p, seg_s + 0.22, seg_e + 0.22, db=-25.0, midi=m_note, active_chars="alone"
        )

    lines = [
        Line(words=[Word(text="hello", start=1.0, end=2.5, role="lead")]),
        Line(words=[Word(text="alone", start=2.9, end=4.5, role="lead")]),
    ]
    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert len(decs) == 2
    assert decs[0].classification == "lead_duplicate_bleed"
    assert decs[0].action == "transfer_back_to_lead"
    assert decs[1].classification == "lead_duplicate_bleed"
    assert decs[1].action == "transfer_back_to_lead"
    assert 180 <= decs[1].evidence.best_f0_lag_ms <= 260
    assert decs[1].evidence.lagged_f0_agreement >= 0.85

    # Verify micro-gap bridging between consecutive transfer_back_to_lead lines (gap 2.5 -> 2.9s)
    sr = 1000
    alpha, beta = build_complementary_gain_envelopes(decs, 10 * sr, sr, crossfade_ms=60.0)
    assert np.all(alpha == 0.0)
    assert float(np.min(beta[int(1.1 * sr) : int(4.4 * sr)])) > 0.99


def test_misplaced_solo_lead_and_bidirectional_backing_recovery() -> None:
    lead_p = _make_synthetic_profile(duration_s=10.0)
    back_p = _make_synthetic_profile(duration_s=10.0)

    # P32 archetype (1.0-2.6s): solo lead completely gutted from lead.wav (-80 dB), sitting in backing (-18 dB)
    _paint_voiced_span(back_p, 1.0, 2.6, db=-18.0, midi=67.0, active_chars="whenupnight")

    # P35 archetype (5.0-6.8s): solo backing response routed to lead.wav (-22 dB) instead of backing (-49 dB)
    _paint_voiced_span(lead_p, 5.0, 6.8, db=-22.0, midi=65.0, active_chars="theybetterfight")
    _paint_voiced_span(back_p, 5.0, 6.8, db=-49.0, midi=0.0)

    lines = [
        Line(
            words=[
                Word(text="When", start=1.0, end=1.5, role="lead"),
                Word(text="night", start=1.5, end=2.6, role="lead"),
            ]
        ),
        Line(
            role="backing",
            words=[
                Word(text="(They", start=5.0, end=5.7, role="backing"),
                Word(text="fight)", start=5.7, end=6.8, role="backing"),
            ],
        ),
    ]
    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert len(decs) == 2
    assert decs[0].classification == "misplaced_primary_vocal"
    assert decs[0].action == "transfer_back_to_lead"
    assert decs[0].beta_back_to_lead == 1.0

    assert decs[1].classification == "misplaced_backing_response"
    assert decs[1].action == "recover_lead_to_back"
    assert decs[1].alpha_lead_to_back == 1.0


def test_dual_lane_overlap_protection_and_fourth_harmony_swell() -> None:
    lead_p = _make_synthetic_profile(duration_s=14.0)
    back_p = _make_synthetic_profile(duration_s=14.0)

    # P21 archetype: lead [1.0-3.4s] with unison bleed in prefix [1.0-2.4s], overlapping backing [2.45-3.9s]
    _paint_voiced_span(lead_p, 1.0, 3.4, db=-18.0, midi=66.0, active_chars="buticannotforget")
    _paint_voiced_span(back_p, 1.0, 2.4, db=-28.0, midi=66.0, active_chars="buticannot")
    _paint_voiced_span(back_p, 2.45, 3.9, db=-22.0, midi=71.0, active_chars="nomatter")

    # P47 archetype: lead [7.0-10.0s] at B4 (midi 71.0) while backing swells non-lexical F#4 (midi 66.0, 5.0 st)
    _paint_voiced_span(lead_p, 7.0, 10.0, db=-17.5, midi=71.0, active_chars="whenyrupatnight")
    _paint_voiced_span(back_p, 8.1, 10.0, db=-24.0, midi=66.0, active_chars="")

    lines = [
        Line(
            role="mixed",
            words=[
                Word(text="But", start=1.0, end=1.7, role="lead"),
                Word(text="cannot", start=1.7, end=2.4, role="lead"),
                Word(text="forget", start=2.4, end=3.4, role="lead"),
                Word(text="(no", start=2.45, end=3.1, role="backing"),
                Word(text="matter)", start=3.1, end=3.9, role="backing"),
            ],
        ),
        Line(
            words=[
                Word(text="When", start=7.0, end=8.0, role="lead"),
                Word(text="night", start=8.0, end=10.0, role="lead"),
            ]
        ),
    ]

    events = decompose_alignment_vocal_events(lines)
    assert [e.event_kind for e in events] == ["solo_lead", "overlapping_backing", "solo_lead"]
    assert events[0].end_s <= 2.43

    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert decs[0].action == "transfer_back_to_lead"  # non-overlapping prefix cleaned
    assert decs[1].classification == "independent_backing_response"
    assert decs[1].action == "preserve_backing"  # overlapping response protected
    assert decs[2].classification == "non_unison_harmony_swell"
    assert decs[2].action == "preserve_backing"  # 5.0-semitone 4th harmony swell preserved!


def test_radiation_opening_bleed_removed_while_parallel_fifth_harmony_preserved() -> None:
    lead_p = _make_synthetic_profile(duration_s=12.0)
    back_p = _make_synthetic_profile(duration_s=12.0)

    # Radiation P01 ("Uhh" 1.0-1.6s): 100% dumped in backing (-26 dB vs -100 dB in lead)
    _paint_voiced_span(back_p, 1.0, 1.6, db=-26.0, midi=57.2, active_chars="uhh")

    # Radiation P02 ("All fact, no fiction" 2.2-4.0s): +6.6 dB louder unison lead blasting in backing
    _paint_voiced_span(lead_p, 2.2, 4.0, db=-26.4, midi=56.6, active_chars="allfactnofiction")
    _paint_voiced_span(back_p, 2.2, 4.0, db=-19.8, midi=56.6, active_chars="allfactnofiction")

    # Radiation P22/P14 archetype (5.5-8.5s): intact lead (55.0 MIDI) + parallel 5th harmony overdub (62.0 MIDI)
    _paint_voiced_span(lead_p, 5.5, 8.5, db=-17.5, midi=55.0, active_chars="idontmind")
    _paint_voiced_span(back_p, 5.5, 8.5, db=-14.5, midi=62.0, active_chars="idontmind")

    lines = [
        Line(words=[Word(text="Uhh", start=1.0, end=1.6, role="lead")]),
        Line(words=[Word(text="fiction", start=2.2, end=4.0, role="lead")]),
        Line(words=[Word(text="mind", start=5.5, end=8.5, role="lead")]),
    ]
    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert decs[0].classification == "misplaced_primary_vocal"
    assert decs[0].action == "transfer_back_to_lead"
    assert decs[1].classification == "misplaced_primary_vocal"
    assert decs[1].action == "transfer_back_to_lead"
    assert decs[2].classification == "non_unison_harmony_swell"
    assert decs[2].action == "preserve_backing"


def test_interlude_pad_protection_and_explicit_audio_route_overrides() -> None:
    lead_p = _make_synthetic_profile(duration_s=12.0)
    back_p = _make_synthetic_profile(duration_s=12.0)

    # Lead phrase [1.0-2.2s] followed by atmospheric backing pad starting at 2.34s at different pitch
    _paint_voiced_span(lead_p, 1.0, 2.2, db=-20.0, midi=64.0, active_chars="orloseit")
    _paint_voiced_span(back_p, 1.0, 2.2, db=-22.0, midi=64.0, active_chars="orloseit")
    _paint_voiced_span(back_p, 2.34, 6.0, db=-18.0, midi=69.0, active_chars="")

    # Identical lyrics at [7.0-8.5s] marked role="lead" visually, but explicit audio_route="keep"
    _paint_voiced_span(lead_p, 7.0, 8.5, db=-22.0, midi=64.0, active_chars="theybetter")
    _paint_voiced_span(back_p, 7.0, 8.5, db=-23.0, midi=64.0, active_chars="theybetter")

    lines = [
        Line(words=[Word(text="lose", start=1.0, end=2.2, role="lead")]),
        Line(
            audio_route="keep",
            words=[Word(text="better", start=7.0, end=8.5, role="lead")],
        ),
    ]
    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert decs[0].action == "transfer_back_to_lead"
    assert decs[0].envelope_end_s <= 2.32  # Stopped before the 2.34s pad surge!
    assert decs[1].classification == "explicit_keep_override"
    assert decs[1].action == "preserve_backing"


def test_end_to_end_song_routing_immutability_and_exact_pcm_conservation(tmp_path: Path) -> None:
    song_dir = tmp_path / "Artist - Synth Song"
    stems_dir = song_dir / "stems"
    stems_dir.mkdir(parents=True)

    sr = 16000
    dur_s = 6.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr

    # Stereo signals with deterministic sines in [-0.6, 0.6]
    lead_sig = np.stack(
        [0.40 * np.sin(2.0 * math.pi * 330.0 * t), 0.35 * np.cos(2.0 * math.pi * 330.0 * t)],
        axis=1,
    ).astype(np.float32)
    back_sig = np.stack(
        [0.25 * np.sin(2.0 * math.pi * 330.0 * t + 0.3), 0.25 * np.cos(2.0 * math.pi * 440.0 * t)],
        axis=1,
    ).astype(np.float32)

    raw_lead_wav = stems_dir / "lead.wav"
    raw_back_wav = stems_dir / "backing.wav"
    write_wav_pcm16(raw_lead_wav, lead_sig, sr)
    write_wav_pcm16(raw_back_wav, back_sig, sr)

    lead_sha_orig = sha256_file(raw_lead_wav)
    back_sha_orig = sha256_file(raw_back_wav)

    lead_p = _make_synthetic_profile(duration_s=dur_s)
    back_p = _make_synthetic_profile(duration_s=dur_s)
    _paint_voiced_span(lead_p, 0.8, 2.2, db=-20.0, midi=64.0, active_chars="first")
    _paint_voiced_span(back_p, 0.8, 2.2, db=-24.0, midi=64.0, active_chars="first")
    _paint_voiced_span(lead_p, 3.5, 4.8, db=-21.0, midi=67.0, active_chars="echo")
    _paint_voiced_span(back_p, 3.5, 4.8, db=-48.0, midi=0.0)

    aln = Alignment(
        lines=[
            Line(words=[Word(text="first", start=0.8, end=2.2, role="lead")]),
            Line(role="backing", words=[Word(text="(echo)", start=3.5, end=4.8, role="backing")]),
        ],
        aligner="test",
        stem="lead",
        strategy="test",
    )

    rep = route_song_karaoke_stems(
        song_dir,
        alignment=aln,
        lead_profile=lead_p,
        back_profile=back_p,
    )

    # 1. Raw stems are 100% byte-for-byte untouched
    assert sha256_file(raw_lead_wav) == lead_sha_orig
    assert sha256_file(raw_back_wav) == back_sha_orig

    # 2. Both transfer directions executed
    assert rep.transferred_back_to_lead_count == 1
    assert rep.recovered_lead_to_back_count == 1

    # 3. Sample-accurate linear-PCM sum conservation even across adjacent/arbitrary envelopes
    q_lead, _ = read_wav_float32(raw_lead_wav)
    q_back, _ = read_wav_float32(raw_back_wav)
    r_lead, _ = read_wav_float32(Path(rep.routed_lead_path))
    r_back, _ = read_wav_float32(Path(rep.routed_backing_path))

    residual = np.max(np.abs((r_lead + r_back) - (q_lead + q_back)))
    assert float(residual) < 1e-6

    # Also stress-test complementary conservation on overlapping/adjacent alpha & beta requests
    alpha_stress = np.linspace(0.0, 1.0, 500, dtype=np.float32)
    beta_stress = np.zeros(500, dtype=np.float32)
    rl, rb, max_r = apply_complementary_linear_routing(
        q_lead[:500], q_back[:500], alpha_stress, beta_stress
    )
    assert max_r < 1e-6
    assert np.allclose(rl + rb, q_lead[:500] + q_back[:500], atol=1e-6)


def test_phase71_simultaneous_harmonic_overlap_debleed_spares_harmony_and_shared_overtone(
    tmp_path: Path,
) -> None:
    """Lottery Noises P21 archetype: both stems sing 'Ah' simultaneously — lead at A3 (220 Hz)
    and backing at a major-third harmony C#4 (275 Hz = 5/4 * 220 Hz, sharing 1100 Hz = 5*220 = 4*275),
    WITH ghost unison lead bleed (220, 440, 660 Hz) mixed into backing.wav at the exact same time!
    """
    song_dir = tmp_path / "Alvvays - Synth P21"
    stems_dir = song_dir / "stems"
    stems_dir.mkdir(parents=True)

    sr = 16000
    dur_s = 5.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr

    f_lead = 220.0
    f_back = 275.0  # Just major third: 5 * 220 == 4 * 275 == 1100 Hz shared overtone!

    lead_mono = (
        0.36 * np.sin(2.0 * math.pi * f_lead * t)
        + 0.24 * np.sin(2.0 * math.pi * 2.0 * f_lead * t)
        + 0.16 * np.sin(2.0 * math.pi * 3.0 * f_lead * t)
        + 0.10 * np.sin(2.0 * math.pi * 5.0 * f_lead * t)
    )
    harmony_clean = (
        0.30 * np.sin(2.0 * math.pi * f_back * t)
        + 0.20 * np.sin(2.0 * math.pi * 2.0 * f_back * t)
        + 0.14 * np.sin(2.0 * math.pi * 3.0 * f_back * t)
        + 0.12 * np.sin(2.0 * math.pi * 4.0 * f_back * t)  # 1100 Hz shared chord partial!
    )
    ghost_lead_bleed = 0.30 * lead_mono
    back_mono = harmony_clean + ghost_lead_bleed

    lead_sig = np.stack([lead_mono, lead_mono], axis=1).astype(np.float32)
    back_sig = np.stack([back_mono, back_mono], axis=1).astype(np.float32)

    write_wav_pcm16(stems_dir / "lead.wav", lead_sig, sr)
    write_wav_pcm16(stems_dir / "backing.wav", back_sig, sr)

    lead_p = _make_synthetic_profile(duration_s=dur_s)
    back_p = _make_synthetic_profile(duration_s=dur_s)
    midi_lead = 69.0 + 12.0 * math.log2(f_lead / 440.0)
    midi_back = 69.0 + 12.0 * math.log2(f_back / 440.0)
    _paint_voiced_span(lead_p, 0.5, 4.5, db=-16.0, midi=midi_lead, active_chars="ahah")
    _paint_voiced_span(back_p, 0.5, 4.5, db=-20.0, midi=midi_back, active_chars="ahah")

    aln = Alignment(
        lines=[Line(words=[Word(text="Ah", start=0.5, end=4.5, role="lead")])],
        aligner="test",
        stem="lead",
        strategy="test",
    )

    rep = route_song_karaoke_stems(
        song_dir,
        alignment=aln,
        lead_profile=lead_p,
        back_profile=back_p,
        harmonic_overlap_debleed=True,
    )
    assert rep.decisions[0].classification == "non_unison_harmony_swell"
    assert rep.decisions[0].action == "preserve_backing"
    assert rep.harmonic_overlap_debleed_enabled is True
    assert rep.harmonic_overlap_spans_processed == 1
    assert rep.max_linear_sum_residual < 1e-6

    q_lead, _ = read_wav_float32(stems_dir / "lead.wav")
    q_back, _ = read_wav_float32(stems_dir / "backing.wav")
    r_lead, _ = read_wav_float32(Path(rep.routed_lead_path))
    r_back, _ = read_wav_float32(Path(rep.routed_backing_path))

    # 1. Sample-accurate linear conservation holds even after STFT harmonic extraction!
    assert float(np.max(np.abs((r_lead + r_back) - (q_lead + q_back)))) < 1e-6

    # 2. Measure interior [1.2s, 3.8s] spectral energy at ghost-lead harmonics vs backing harmony
    i0, i1 = int(1.2 * sr), int(3.8 * sr)
    seg_before = q_back[i0:i1, 0].astype(np.float64)
    seg_after = r_back[i0:i1, 0].astype(np.float64)
    freqs = np.fft.rfftfreq(len(seg_before), d=1.0 / sr)
    spec_before = np.abs(np.fft.rfft(seg_before)) ** 2
    spec_after = np.abs(np.fft.rfft(seg_after)) ** 2

    def _tone_db(spec: np.ndarray, f_hz: float) -> float:
        mask = np.abs(freqs - f_hz) <= 4.0
        return 10.0 * math.log10(float(np.sum(spec[mask])) + 1e-12)

    # Unshared ghost lead harmonics (220, 440, 660 Hz) attenuated by >= 10 dB!
    for f_ghost in (220.0, 440.0, 660.0):
        drop_db = _tone_db(spec_before, f_ghost) - _tone_db(spec_after, f_ghost)
        assert drop_db >= 10.0, (
            f"Expected >=10 dB bleed suppression at {f_ghost} Hz, got {drop_db:.2f} dB"
        )

    # Major-third 'Ah' harmony harmonics (275, 550, 825 Hz) AND shared 1100 Hz partial preserved (<0.25 dB change)!
    for f_harm in (275.0, 550.0, 825.0, 1100.0):
        diff_db = abs(_tone_db(spec_before, f_harm) - _tone_db(spec_after, f_harm))
        assert diff_db < 0.25, f"Harmony partial {f_harm} Hz changed by {diff_db:.2f} dB"
