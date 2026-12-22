from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import pytest

from deepcuts.errors import DeepcutsError
from deepcuts.models import Alignment, Line, SongMeta, StemSet, Word
from deepcuts.preflight import (
    discover_sealed_songs,
    run_library_preflight,
    run_song_preflight,
)
from deepcuts.workspace import SongDir


def _write_mono_wav(path: Path, samples: list[float], sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = b"".join(
        struct.pack("<h", max(-32768, min(32767, int(round(x * 32767.0))))) for x in samples
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def _synth_vocal_stem(
    duration_s: float,
    segments: list[tuple[float, float, float, float, float]],
    *,
    sr: int = 16000,
) -> list[float]:
    """Synthesize 16 kHz audio from `(t0, t1, amp, f0_start_hz, f0_end_hz)` segments.
    When `f0_start_hz <= 0`, generates broadband deterministic crowd/applause-like noise.
    """
    n = int(round(duration_s * sr))
    buf = [0.0] * n
    for t0, t1, amp, f0_a, f0_b in segments:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        span = max(1, i1 - i0)
        phase = 0.0
        state = 1234567
        for i in range(i0, i1):
            u = (i - i0) / span
            if f0_a <= 0.0:
                state = (1103515245 * state + 12345) & 0x7FFFFFFF
                noise = (state / 0x3FFFFFFF) - 1.0
                buf[i] += amp * noise
            else:
                f_hz = f0_a + (f0_b - f0_a) * u
                # Syllable envelope modulation when melodic contour moves
                env = 0.55 + 0.45 * math.sin(2.0 * math.pi * 2.8 * ((i - i0) / sr))
                if abs(f0_b - f0_a) < 1.0:
                    env = 1.0
                phase += 2.0 * math.pi * f_hz / sr
                sig = (
                    0.65 * math.sin(phase)
                    + 0.25 * math.sin(2.0 * phase)
                    + 0.10 * math.sin(3.0 * phase)
                )
                buf[i] += amp * env * sig
    return [max(-0.98, min(0.98, x)) for x in buf]


def _make_synthetic_song(
    root: Path,
    name: str,
    *,
    duration_s: float,
    lrc_text: str,
    lines: list[Line],
    vocals_samples: list[float],
    lead_samples: list[float] | None = None,
    backing_samples: list[float] | None = None,
    lrc_offset: float | None = None,
    ear_verified: bool = False,
) -> SongDir:
    sd = SongDir(root / name)
    sd.stems_dir.mkdir(parents=True, exist_ok=True)
    sd.save_meta(
        SongMeta(
            artist="Test Artist",
            title=name,
            duration=duration_s,
            source="test.flac",
            language="eng",
        )
    )
    sd.write_lyrics(lrc_text, "lrc", "file:lyrics.lrc")
    voc_p = sd.stems_dir / "vocals.wav"
    inst_p = sd.stems_dir / "instrumental.wav"
    _write_mono_wav(voc_p, vocals_samples)
    _write_mono_wav(inst_p, [0.0] * len(vocals_samples))
    lead_p = None
    back_p = None
    if lead_samples is not None:
        lead_p = sd.stems_dir / "lead.wav"
        _write_mono_wav(lead_p, lead_samples)
    if backing_samples is not None:
        back_p = sd.stems_dir / "backing.wav"
        _write_mono_wav(back_p, backing_samples)
    sd.save_stems(
        StemSet(
            vocals=voc_p,
            instrumental=inst_p,
            karaoke=inst_p,
            lead=lead_p,
            backing=back_p,
            models=["test"],
        )
    )
    sd.save_alignment(
        Alignment(
            lines=lines,
            aligner="qwen3",
            stem="vocals.wav",
            strategy="islands",
            lrc_offset=lrc_offset,
            ear_verified=ear_verified,
        )
    )
    return sd


def test_preflight_catches_whole_song_negative_lrc_offset_shift(tmp_path: Path) -> None:
    """Reproduces the Give Way failure class: quiet pre-lyric backing pads at 28-44s, main
    singing at 49-72s matching raw LRC anchors, but alignment shifted -14s into the intro.
    """
    dur = 85.0
    back_samps = _synth_vocal_stem(
        dur,
        [
            (29.0, 32.5, 0.04, 196.0, 196.0),
            (35.0, 42.0, 0.05, 220.0, 220.0),
            (49.0, 70.0, 0.30, 220.0, 293.0),
        ],
    )
    lead_samps = _synth_vocal_stem(
        dur,
        [
            (49.0, 70.0, 0.32, 220.0, 293.0),
        ],
    )
    voc_samps = [min(0.98, max(-0.98, a + b)) for a, b in zip(lead_samps, back_samps, strict=True)]
    lrc = "\n".join(
        [
            "[00:49.12] First line here",
            "[00:53.00] Second line here",
            "[00:57.50] Third line here",
            "[01:02.00] Fourth line here",
            "[01:06.00] Fifth line here",
        ]
    )
    anchors = [49.12, 53.00, 57.50, 62.00, 66.00]

    # 1) Shifted (-14s) alignment -> MUST FAIL with `global_timing_shift`
    shifted_lines = [
        Line(
            anchor=a,
            words=[
                Word(text="Line", start=round(a - 14.0, 2), end=round(a - 13.0, 2), confidence=0.8),
                Word(text=str(k), start=round(a - 13.0, 2), end=round(a - 12.0, 2), confidence=0.8),
            ],
        )
        for k, a in enumerate(anchors)
    ]
    sd_bad = _make_synthetic_song(
        tmp_path,
        "Shifted Song",
        duration_s=dur,
        lrc_text=lrc,
        lines=shifted_lines,
        vocals_samples=voc_samps,
        lead_samples=lead_samps,
        backing_samples=back_samps,
        lrc_offset=-13.9,
    )
    rep_bad = run_song_preflight(sd_bad, evals_root=tmp_path / "empty_evals")
    assert rep_bad.status == "fail"
    assert any(
        iss.code == "global_timing_shift" and iss.severity == "fail" for iss in rep_bad.issues
    )

    # 2) Properly aligned (~0.0s offset) -> MUST PASS
    good_lines = [
        Line(
            anchor=a,
            words=[
                Word(text="Line", start=round(a, 2), end=round(a + 1.4, 2), confidence=0.85),
                Word(text=str(k), start=round(a + 1.4, 2), end=round(a + 2.8, 2), confidence=0.85),
            ],
        )
        for k, a in enumerate(anchors)
    ]
    sd_good = _make_synthetic_song(
        tmp_path,
        "Aligned Song",
        duration_s=dur,
        lrc_text=lrc,
        lines=good_lines,
        vocals_samples=voc_samps,
        lead_samples=lead_samps,
        backing_samples=back_samps,
        lrc_offset=0.0,
    )
    rep_good = run_song_preflight(sd_good, evals_root=tmp_path / "empty_evals")
    assert rep_good.status == "pass"
    assert rep_good.fail_count == 0


def test_preflight_triages_uncovered_singing_vs_backing_pad_vs_crowd_noise(tmp_path: Path) -> None:
    """Verifies 3-way uncovered stretch triage:
    - 10-15s: modulated lead singing without lyrics -> `likely_untranscribed_singing` (WARN)
    - 25-30s: backing-only steady vocal pad -> `wordless_vocal_or_backing_pad` (INFO)
    - 40-45s: broadband unpitched crowd applause -> `crowd_or_nonvocal_bleed` (INFO)
    """
    dur = 50.0
    lead_samps = _synth_vocal_stem(
        dur,
        [
            (2.0, 6.0, 0.35, 220.0, 260.0),  # Covered line 1
            (10.0, 15.0, 0.35, 196.0, 330.0),  # Uncovered modulated lead singing!
            (40.0, 45.0, 0.30, 0.0, 0.0),  # Uncovered crowd applause noise!
        ],
    )
    back_samps = _synth_vocal_stem(
        dur,
        [
            (25.0, 30.0, 0.32, 246.9, 246.9),  # Uncovered steady backing pad (lead silent)
        ],
    )
    voc_samps = [min(0.98, max(-0.98, a + b)) for a, b in zip(lead_samps, back_samps, strict=True)]
    lines = [
        Line(
            anchor=2.0,
            words=[
                Word(text="Opening", start=2.0, end=4.0, confidence=0.9),
                Word(text="phrase", start=4.0, end=6.0, confidence=0.9),
            ],
        )
    ]
    sd = _make_synthetic_song(
        tmp_path,
        "Triage Track",
        duration_s=dur,
        lrc_text="[00:02.00] Opening phrase",
        lines=lines,
        vocals_samples=voc_samps,
        lead_samples=lead_samps,
        backing_samples=back_samps,
    )
    rep = run_song_preflight(sd, evals_root=tmp_path / "empty_evals")
    assert rep.status == "warn"
    cats = {round(s.start_s): s.category for s in rep.uncovered_stretches}
    assert any(
        s.category == "likely_untranscribed_singing" and 9.0 <= s.start_s <= 11.5
        for s in rep.uncovered_stretches
    ), f"Expected likely_untranscribed_singing around 10s, got {cats}"
    assert any(
        s.category == "wordless_vocal_or_backing_pad" and 24.0 <= s.start_s <= 26.5
        for s in rep.uncovered_stretches
    ), f"Expected wordless_vocal_or_backing_pad around 25s, got {cats}"
    assert any(
        s.category == "crowd_or_nonvocal_bleed" and 39.0 <= s.start_s <= 41.5
        for s in rep.uncovered_stretches
    ), f"Expected crowd_or_nonvocal_bleed around 40s, got {cats}"


def test_preflight_blocks_and_skips_sealed_holdouts_and_blind_freezes(tmp_path: Path) -> None:
    evals_dir = tmp_path / "evals"
    (evals_dir / "runs" / "phase82_prospective_blind_freeze").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps({"version": 1, "holdouts": [{"song": "Artist A - Locked Holdout"}]}),
        encoding="utf-8",
    )
    (
        evals_dir / "runs" / "phase82_prospective_blind_freeze" / "unseen_blind_freeze.json"
    ).write_text(
        json.dumps({"song": "Artist B - Sealed Prospective"}),
        encoding="utf-8",
    )

    lib_dir = tmp_path / "lib"
    samps = _synth_vocal_stem(10.0, [(1.0, 5.0, 0.3, 220.0, 240.0)])
    lines = [Line(anchor=1.0, words=[Word(text="Hello", start=1.0, end=4.8, confidence=0.9)])]

    sd_hold = _make_synthetic_song(
        lib_dir,
        "Artist A - Locked Holdout",
        duration_s=10.0,
        lrc_text="[00:01.00] Hello",
        lines=lines,
        vocals_samples=samps,
    )
    sd_prosp = _make_synthetic_song(
        lib_dir,
        "Artist B - Sealed Prospective",
        duration_s=10.0,
        lrc_text="[00:01.00] Hello",
        lines=lines,
        vocals_samples=samps,
        ear_verified=False,
    )
    _make_synthetic_song(
        lib_dir,
        "Artist C - Public Song",
        duration_s=10.0,
        lrc_text="[00:01.00] Hello",
        lines=lines,
        vocals_samples=samps,
    )

    sealed = discover_sealed_songs(evals_root=evals_dir, library_root=lib_dir)
    assert "Artist A - Locked Holdout" in sealed
    assert "Artist B - Sealed Prospective" in sealed
    assert "Artist C - Public Song" not in sealed

    with pytest.raises(DeepcutsError, match="sealed"):
        run_song_preflight(sd_hold, evals_root=evals_dir)
    with pytest.raises(DeepcutsError, match="sealed"):
        run_song_preflight(sd_prosp, evals_root=evals_dir)

    batch = run_library_preflight(lib_dir, evals_root=evals_dir)
    assert batch["summary"]["evaluated"] == 1
    assert batch["summary"]["skipped_sealed"] == 2
    assert set(batch["skipped_sealed_songs"]) == {
        "Artist A - Locked Holdout",
        "Artist B - Sealed Prospective",
    }


def test_preflight_is_invariant_to_editorial_roles_and_audio_route(tmp_path: Path) -> None:
    samps = _synth_vocal_stem(12.0, [(2.0, 6.0, 0.3, 220.0, 260.0)])
    base_lines = [
        Line(
            anchor=2.0,
            words=[
                Word(text="Sing", start=2.0, end=4.0, confidence=0.9),
                Word(text="together", start=4.0, end=5.9, confidence=0.9),
            ],
        )
    ]
    sd = _make_synthetic_song(
        tmp_path,
        "Invariance Track",
        duration_s=12.0,
        lrc_text="[00:02.00] Sing together",
        lines=base_lines,
        vocals_samples=samps,
    )
    rep_plain = run_song_preflight(sd, evals_root=tmp_path / "empty_evals")

    decorated = sd.load_alignment().model_copy(deep=True)
    decorated.lines[0].role = "backing"
    decorated.lines[0].audio_route = "keep"
    decorated.lines[0].words[0].role = "backing"
    decorated.lines[0].words[0].audio_route = "sing"
    rep_decorated = run_song_preflight(sd, alignment=decorated, evals_root=tmp_path / "empty_evals")
    assert rep_plain.to_dict() == rep_decorated.to_dict()


def test_coarse_asr_single_noisy_hit_cannot_shift_whole_song_lrc_offset() -> None:
    """Regression test for the Give Way LRC-offset bug: when coarse ASR matches only 1-2 lines on
    a multi-line reverby song, `min(3, len(anchor_deltas))` previously collapsed to `1` and let a
    single noisy ASR hit shift every LRC anchor in the track by -13.9s / -2.6s.
    """
    from deepcuts.stages.align.coarse import TimedToken, match_lines_to_islands
    from deepcuts.stages.align.islands import Island

    islands = [
        Island(start=28.7, end=32.8),
        Island(start=38.4, end=45.1),
        Island(start=47.6, end=88.0),
    ]
    anchors = [49.12, 52.69, 55.96, 59.32, 62.74, 66.00, 68.30, 69.39, 71.50, 72.75, 77.25, 83.35]
    texts = [
        ["It's", "alright"],
        ["It's", "so", "blue"],
        ["Easygoing"],
        ["You", "were", "right"],
        ["Into", "light"],
        ["Sorry", "that", "I", "had", "enough"],
        ["It's", "all", "I", "need"],
        ["Caught", "in", "a", "trail", "of", "a-"],
        ["Its", "all", "of", "you"],
        ["Ah,", "ooh"],
        ["Ooh,", "ooh"],
        ["Ooh,", "ooh"],
    ]
    lines = [
        Line(anchor=a, words=[Word(text=t) for t in toks])
        for a, toks in zip(anchors, texts, strict=True)
    ]
    # Single spurious early ASR token match 13.9s early on line 0:
    tokens = [
        TimedToken("It's", 35.22, 35.55, 1),
        TimedToken("alright", 35.55, 36.40, 1),
    ]
    _matches, lrc_offset = match_lines_to_islands(lines, islands, tokens, duration=152.4)
    assert lrc_offset == 0.0

    # Also reproduce Modal's speech-VAD island drop on wordless trailing "Ooh, ooh" bars (tokens=None):
    # `islands` ends at 76.12s (missing wordless "Ooh, ooh" at 77.25s and 83.35s).
    # Previously, passing non-lexical anchors into `estimate_lrc_island_offset` produced `-14.2s`!
    modal_vad_islands = [
        Island(start=28.71, end=32.87),
        Island(start=34.77, end=37.25),
        Island(start=38.39, end=45.13),
        Island(start=47.59, end=76.12),
        Island(start=115.65, end=117.51),
        Island(start=129.49, end=150.03),
    ]
    _matches_no_asr, offset_no_asr = match_lines_to_islands(
        lines, modal_vad_islands, tokens=None, duration=152.4
    )
    assert offset_no_asr == 0.0
