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


def test_preflight_flags_moderate_1_5_to_3_0s_uniform_shift_as_warning(tmp_path: Path) -> None:
    """Item 4: A uniform 2.0s timing slip must be flagged as `WARN [moderate_timing_shift]`."""
    dur = 60.0
    samps = _synth_vocal_stem(dur, [(10.0, 42.0, 0.32, 220.0, 293.0)])
    anchors = [12.0, 18.0, 24.0, 30.0, 36.0]
    lrc = "\n".join(f"[00:{a:05.2f}] Line {i}" for i, a in enumerate(anchors))
    shifted_2s = [
        Line(
            anchor=a,
            words=[
                Word(text="Line", start=round(a - 2.0, 2), end=round(a - 1.0, 2), confidence=0.85),
                Word(text=str(i), start=round(a - 1.0, 2), end=round(a, 2), confidence=0.85),
            ],
        )
        for i, a in enumerate(anchors)
    ]
    sd = _make_synthetic_song(
        tmp_path,
        "Two Second Slip",
        duration_s=dur,
        lrc_text=lrc,
        lines=shifted_2s,
        vocals_samples=samps,
    )
    rep = run_song_preflight(sd, evals_root=tmp_path / "empty_evals")
    assert rep.status == "warn"
    assert rep.fail_count == 0
    assert any(iss.code == "moderate_timing_shift" and iss.severity == "warn" for iss in rep.issues)


def test_preflight_lists_quiet_backing_only_vocal_stretch_as_info(tmp_path: Path) -> None:
    """Item 5: Quiet (-30..-38 dB) backing-only vocal spans (lead silent) must be listed as INFO."""
    dur = 40.0
    # Main lead vocal at -10 dB on [2..8s], silent afterwards; quiet backing vocal amp=0.025 (~-35 dB) on [15..26s]
    lead_samps = _synth_vocal_stem(dur, [(2.0, 8.0, 0.45, 220.0, 277.0)])
    back_samps = _synth_vocal_stem(
        dur,
        [
            (2.0, 8.0, 0.40, 220.0, 277.0),
            (15.0, 26.0, 0.025, 246.9, 293.7),
        ],
    )
    voc_samps = [min(0.98, max(-0.98, a + b)) for a, b in zip(lead_samps, back_samps, strict=True)]
    lines = [
        Line(
            anchor=2.0,
            words=[
                Word(text="Main", start=2.0, end=5.0, confidence=0.9),
                Word(text="verse", start=5.0, end=7.8, confidence=0.9),
            ],
        )
    ]
    sd = _make_synthetic_song(
        tmp_path,
        "Quiet Backing Bridge",
        duration_s=dur,
        lrc_text="[00:02.00] Main verse",
        lines=lines,
        vocals_samples=voc_samps,
        lead_samples=lead_samps,
        backing_samples=back_samps,
    )
    rep = run_song_preflight(sd, evals_root=tmp_path / "empty_evals")
    assert rep.status == "pass"
    assert any(
        s.category == "wordless_vocal_or_backing_pad" and 14.5 <= s.start_s <= 16.0
        for s in rep.uncovered_stretches
    )
    assert any(iss.code == "uncovered_vocals" and iss.severity == "info" for iss in rep.issues)


def test_room_json_preflight_and_publish_guards(tmp_path: Path) -> None:
    """Items 1 & 2:
    - `run_room_json_preflight` inspects all versions in `room_doc['versions']`.
    - `publish_room_from_library` blocks on room-JSON preflight FAIL.
    - `publish_room_from_library` refuses to overwrite an `ear_verified` live room without override.
    - `sync_live_room_to_library` backs up stale library files and syncs live `ear_verified` timings.
    """
    from deepcuts.config import load_config
    from deepcuts.preflight import run_room_json_preflight
    from deepcuts.publish import publish_room_from_library, sync_live_room_to_library

    cfg = load_config()
    evals_dir = tmp_path / "empty_evals"
    lib_dir = tmp_path / "lib"
    reg_dir = tmp_path / "registry"
    (reg_dir / "rooms").mkdir(parents=True)

    dur = 60.0
    samps = _synth_vocal_stem(dur, [(10.0, 42.0, 0.32, 220.0, 293.0)])
    anchors = [12.0, 18.0, 24.0, 30.0, 36.0]
    lrc = "\n".join(f"[00:{a:05.2f}] Word {i}" for i, a in enumerate(anchors))

    # 1) Shifted library song -> `publish_room_from_library` MUST block on FAIL without writing room JSON
    bad_lines = [
        Line(
            anchor=a,
            words=[
                Word(text="Word", start=round(a - 8.0, 2), end=round(a - 7.0, 2), confidence=0.8)
            ],
        )
        for a in anchors
    ]
    sd_bad = _make_synthetic_song(
        lib_dir,
        "Test Artist - Shifted Publish",
        duration_s=dur,
        lrc_text=lrc,
        lines=bad_lines,
        vocals_samples=samps,
    )
    (reg_dir / "tracks.json").write_text(json.dumps({"tracks": []}), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Preflight blocked publishing"):
        publish_room_from_library(
            sd_bad,
            cfg,
            registry_root=reg_dir,
            slug="shifted-publish",
            evals_root=evals_dir,
        )
    assert not (reg_dir / "rooms" / "shifted-publish.json").exists()

    # 2) Multi-version room JSON with broken `official` version -> `run_room_json_preflight` catches FAIL!
    good_words = [{"text": "Word", "start": 12.0, "end": 13.5}]
    bad_words = [{"text": "Word", "start": 14.0, "end": 13.0}]  # inverted end < start!
    multi_doc = {
        "meta": {"artist": "Test Artist", "title": "Multi Ver", "duration": 30.0},
        "lines": [{"words": good_words}],
        "default_lyrics_version": "transcribed",
        "versions": {
            "transcribed": {"lines": [{"words": good_words}]},
            "official": {"lines": [{"words": bad_words}]},
        },
    }
    rep_multi = run_room_json_preflight(multi_doc, evals_root=evals_dir)
    assert rep_multi.status == "fail"
    assert any(iss.version == "official" and iss.severity == "fail" for iss in rep_multi.issues)

    # 3) Ear-verified live room protection + live -> library sync
    good_lines = [
        Line(
            anchor=a,
            words=[
                Word(text="Word", start=a, end=round(a + 1.0, 2), confidence=0.9),
                Word(text=str(i), start=round(a + 1.0, 2), end=round(a + 2.0, 2), confidence=0.9),
            ],
        )
        for i, a in enumerate(anchors)
    ]
    sd_stale = _make_synthetic_song(
        lib_dir,
        "Test Artist - Verified Live",
        duration_s=dur,
        lrc_text=lrc,
        lines=good_lines,
        vocals_samples=samps,
        ear_verified=False,
    )
    live_room_p = reg_dir / "rooms" / "verified-live.json"
    live_lines_dump = [
        {
            "words": [
                {"text": "Word", "start": round(a + 0.15, 2), "end": round(a + 1.15, 2)},
                {"text": str(i), "start": round(a + 1.15, 2), "end": round(a + 2.15, 2)},
            ]
        }
        for i, a in enumerate(anchors)
    ]
    live_room_p.write_text(
        json.dumps(
            {
                "meta": {"artist": "Test Artist", "title": "Verified Live", "duration": dur},
                "lines": live_lines_dump,
                "default_lyrics_version": "transcribed",
                "versions": {"transcribed": {"lines": live_lines_dump}},
            }
        ),
        encoding="utf-8",
    )
    (reg_dir / "tracks.json").write_text(
        json.dumps({"tracks": [{"slug": "verified-live", "ear_verified": True}]}),
        encoding="utf-8",
    )

    with pytest.raises(DeepcutsError, match="ear-verified live room"):
        publish_room_from_library(
            sd_stale,
            cfg,
            registry_root=reg_dir,
            slug="verified-live",
            evals_root=evals_dir,
        )

    sync_res = sync_live_room_to_library(
        sd_stale,
        registry_root=reg_dir,
        slug="verified-live",
        evals_root=evals_dir,
    )
    assert sync_res["ear_verified"] is True
    assert (sd_stale.root / "alignment.pre_live_sync_backup.json").exists()
    synced_aln = sd_stale.load_alignment()
    assert synced_aln.ear_verified is True
    assert synced_aln.lines[0].words[0].start == pytest.approx(12.15)


def test_opening_tail_grab_with_interior_recoil_repaired_by_ctc_cross_encoder() -> None:
    """Item 6 (General mechanism, zero song-specific rules):
    When a line's opening word grabs the previous line's vowel tail (+820ms early) while pushing
    an interior word -400ms late (falling into Phase 5.9B's boolean dead zone), Phase 6.2.1A
    releases the premature tail-grab when Wav2Vec2 CTC first-char evidence + windowed Nano confirm
    the later attack.
    """
    import importlib.util

    from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion

    spec = importlib.util.spec_from_file_location(
        "phase62_fixture",
        (Path(__file__).resolve().parent / "test_phase62_intraphrase_fusion.py"),
    )
    assert spec is not None and spec.loader is not None
    fix = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fix)

    p, ctc = fix._make_synthetic_profile(10.0)
    ctc["s"][p.frame_at(5.76)] = math.log(0.97)
    ctc["t"][p.frame_at(6.36)] = math.log(0.95)
    prof = fix._finalize_ctc(p, ctc)

    base = [
        Line(
            words=[
                Word(text="Sorry", start=4.92, end=6.54),
                Word(text="that", start=6.54, end=6.90),
                Word(text="I", start=6.90, end=6.98),
                Word(text="had", start=6.98, end=7.12),
                Word(text="enough", start=7.12, end=7.64),
            ]
        )
    ]
    nano = [
        Line(
            words=[
                Word(text="Sorry", start=5.74, end=6.34),
                Word(text="that", start=6.34, end=6.50),
                Word(text="I", start=6.50, end=6.57),
                Word(text="had", start=6.74, end=6.82),
                Word(text="enough", start=7.06, end=7.67),
            ]
        )
    ]
    cand_wins = [
        {
            "window_id": "test::L0-L0",
            "line_start_idx": 0,
            "line_end_idx": 0,
            "window_start_s": 4.0,
            "window_end_s": 8.5,
            "model_id": "cohere",
            "cache_binding_sha256": "abc123",
        }
    ]
    win_res = [
        {
            "window_id": "test::L0-L0",
            "line_start_idx": 0,
            "line_end_idx": 0,
            "window_start_s": 4.0,
            "window_end_s": 8.5,
            "model_id": "cohere",
            "cache_binding_sha256": "abc123",
            "lines": [
                [
                    {"text": "Sorry", "start": 5.75, "end": 6.32},
                    {"text": "that", "start": 6.40, "end": 6.48},
                    {"text": "I", "start": 6.64, "end": 6.71},
                    {"text": "had", "start": 6.72, "end": 6.79},
                    {"text": "enough", "start": 7.12, "end": 7.19},
                ]
            ],
        }
    ]

    res = run_phase62_intraphrase_fusion(
        base,
        nano,
        {"chunks": []},
        win_res,
        prof,
        candidate_windows=cand_wins,
        enable_62a_onsets=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    assert res.lines[0].words[0].start == pytest.approx(5.74)
    assert any(
        ed.word_idx == 0 and ed.trigger_reason == "ctc_opening_tail_release"
        for ed in res.onset_edits
    )


def test_ear_verified_bound_to_timing_hash_clears_on_mutation_and_never_hides_shifts(
    tmp_path: Path,
) -> None:
    """Item 3:
    1. `ear_verified` binds to `ear_verified_timing_sha256` (domain-decoupled from `role`/`audio_route`).
    2. Mutating any word timing via `model_copy`, `SongDir.save_alignment`, `export_studio_room_json`
       (including `overrides.json`), or `alignment_from_room_doc` automatically clears `ear_verified`.
    3. Even when `ear_verified=True` IS validly stamped, a `-14s` shift still emits
       `FAIL [global_timing_shift]` (never downgraded to info/warn).
    """
    from deepcuts.config import Config
    from deepcuts.models import Overrides, compute_alignment_timing_sha256
    from deepcuts.preflight import (
        alignment_from_room_doc,
        run_room_json_preflight,
        run_song_preflight,
    )
    from deepcuts.stages.render import export_studio_room_json

    evals_dir = tmp_path / "evals"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()

    anchors = [49.12, 52.69, 55.96, 59.32, 62.74, 66.00]
    dur = 80.0
    samps = _synth_vocal_stem(dur, [(a, a + 2.2, 0.25, 220.0, 245.0) for a in anchors])
    good_lines = [
        Line(
            anchor=a,
            words=[
                Word(text="Line", start=round(a + 0.05, 2), end=round(a + 0.85, 2)),
                Word(text=str(i), start=round(a + 0.90, 2), end=round(a + 1.90, 2)),
            ],
        )
        for i, a in enumerate(anchors)
    ]
    lrc_text = "\n".join(
        f"[{int(a // 60):02d}:{a % 60:05.2f}] Line {i}" for i, a in enumerate(anchors)
    )
    sd = _make_synthetic_song(
        lib_dir,
        "Test Artist - Hash Locked",
        duration_s=dur,
        lrc_text=lrc_text,
        lines=good_lines,
        vocals_samples=samps,
        ear_verified=True,
    )
    aln = sd.load_alignment()
    aln.stamp_ear_verified(at="2026-12-22")
    sd.save_alignment(aln)
    reloaded = sd.load_alignment()
    assert reloaded.ear_verified is True
    assert reloaded.has_verified_timing_hash() is True
    orig_sha = reloaded.ear_verified_timing_sha256
    assert orig_sha == compute_alignment_timing_sha256(good_lines)

    # Editorial role / audio_route edits do NOT invalidate ear_verified
    role_edited = [ln.model_copy(deep=True) for ln in reloaded.lines]
    role_edited[0].role = "backing"
    role_edited[0].audio_route = "keep"
    role_edited[0].words[0].role = "backing"
    copied_roles = reloaded.model_copy(update={"lines": role_edited})
    assert copied_roles.ear_verified is True
    assert copied_roles.ear_verified_timing_sha256 == orig_sha

    # Any timestamp change via model_copy clears ear_verified immediately
    shifted_lines = [
        Line(
            anchor=a,
            words=[
                Word(text="Line", start=round(a - 14.0, 2), end=round(a - 13.2, 2)),
                Word(text=str(i), start=round(a - 13.1, 2), end=round(a - 12.1, 2)),
            ],
        )
        for i, a in enumerate(anchors)
    ]
    copied_shifted = reloaded.model_copy(update={"lines": shifted_lines})
    assert copied_shifted.ear_verified is False
    assert copied_shifted.ear_verified_timing_sha256 is None

    # In-place Python mutation saved via save_alignment also clears ear_verified on disk
    in_place = sd.load_alignment()
    in_place.lines[0].words[0].start = 35.12
    sd.save_alignment(in_place)
    after_save = sd.load_alignment()
    assert after_save.ear_verified is False
    assert after_save.ear_verified_timing_sha256 is None

    # Restore valid stamp, then verify overrides.json shift clears ear_verified in exported room JSON
    valid_again = Alignment(
        lines=good_lines, aligner="qwen3", stem="vocals.wav", strategy="islands"
    ).stamp_ear_verified(at="2026-12-22")
    sd.save_alignment(valid_again)
    clean_room = export_studio_room_json(sd, Config())
    assert clean_room["meta"]["ear_verified"] is True  # type: ignore[index]
    assert clean_room["meta"]["ear_verified_timing_sha256"] == orig_sha  # type: ignore[index]

    sd.save_overrides(Overrides(global_offset_ms=-500))
    overridden_room = export_studio_room_json(sd, Config())
    assert overridden_room["meta"]["ear_verified"] is False  # type: ignore[index]
    assert "ear_verified_timing_sha256" not in overridden_room["meta"]  # type: ignore[operator]
    sd.save_overrides(Overrides())

    # Tampering with room JSON timings while keeping old ear_verified_timing_sha256 invalidates ear_verified
    tampered_room = json.loads(json.dumps(clean_room))
    tampered_room["lines"][0]["words"][0]["start"] = 35.12
    tampered_room["versions"]["transcribed"]["lines"][0]["words"][0]["start"] = 35.12
    parsed_tampered = alignment_from_room_doc(tampered_room, version_key="transcribed")
    assert parsed_tampered.ear_verified is False
    tampered_rep = run_room_json_preflight(
        tampered_room, song=sd, library_root=lib_dir, evals_root=evals_dir
    )
    assert any(iss.code == "stale_ear_verified_flag" for iss in tampered_rep.issues)

    # Even if a -14s shifted alignment is explicitly stamped ear_verified=True, preflight MUST FAIL!
    # Include vocal islands at both the shifted positions and the true LRC anchor islands so
    # in_vocal_share == 100% AND est_offset == 0.0s, proving ear_verified=True NEVER hides a -14s shift.
    cont_samps = _synth_vocal_stem(
        dur,
        [(35.0, 47.0, 0.20, 210.0, 230.0)] + [(a, a + 2.2, 0.25, 220.0, 245.0) for a in anchors],
    )
    sd_bad_ev = _make_synthetic_song(
        lib_dir,
        "Test Artist - Shifted Verified",
        duration_s=dur,
        lrc_text=lrc_text,
        lines=shifted_lines,
        vocals_samples=cont_samps,
        ear_verified=True,
    )
    bad_aln = sd_bad_ev.load_alignment().stamp_ear_verified(at="2026-12-22")
    sd_bad_ev.save_alignment(bad_aln)
    rep_bad = run_song_preflight(sd_bad_ev, evals_root=evals_dir)
    assert rep_bad.status == "fail"
    assert any(
        iss.code == "global_timing_shift" and iss.severity == "fail" for iss in rep_bad.issues
    )


def test_verify_registry_deploy_guard_blocks_stale_hashes_overwrites_and_fails(
    tmp_path: Path,
) -> None:
    """Items 1 & 3: `verify_registry_deploy_guard` enforces ear-verified baseline protection,
    stale timing-hash rejection, and room-JSON preflight across an outgoing registry.
    """
    from deepcuts.errors import DeepcutsError
    from deepcuts.models import compute_alignment_timing_sha256
    from deepcuts.publish import verify_registry_deploy_guard

    evals_dir = tmp_path / "evals"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")

    base_reg = tmp_path / "base_reg"
    out_reg = tmp_path / "out_reg"
    (base_reg / "rooms").mkdir(parents=True)
    (out_reg / "rooms").mkdir(parents=True)

    lines_model = [
        Line(
            anchor=5.0,
            words=[Word(text="One", start=5.05, end=5.55), Word(text="two", start=5.60, end=6.10)],
        ),
        Line(
            anchor=9.0,
            words=[
                Word(text="Three", start=9.05, end=9.55),
                Word(text="four", start=9.60, end=10.10),
            ],
        ),
    ]
    t_sha = compute_alignment_timing_sha256(lines_model)
    dumped = [ln.model_dump(exclude_none=True) for ln in lines_model]
    room_doc = {
        "meta": {
            "artist": "Test Artist",
            "title": "Locked Room",
            "duration": 20.0,
            "ear_verified": True,
            "ear_verified_timing_sha256": t_sha,
        },
        "default_lyrics_version": "transcribed",
        "lines": dumped,
        "versions": {"transcribed": {"lines": dumped, "ear_verified_timing_sha256": t_sha}},
    }
    tracks_doc = {
        "tracks": [
            {
                "slug": "locked-room",
                "artist": "Test Artist",
                "title": "Locked Room",
                "ear_verified": True,
            }
        ]
    }
    for reg in (base_reg, out_reg):
        (reg / "tracks.json").write_text(json.dumps(tracks_doc), encoding="utf-8")
        (reg / "rooms" / "locked-room.json").write_text(json.dumps(room_doc), encoding="utf-8")

    ok = verify_registry_deploy_guard(
        out_reg, baseline_registry_root=base_reg, evals_root=evals_dir
    )
    assert ok["ok"] is True

    # 1. Stale ear_verified_timing_sha256 inside outgoing room -> blocked
    stale_doc = json.loads(json.dumps(room_doc))
    stale_doc["lines"][0]["words"][0]["start"] = 5.30
    stale_doc["versions"]["transcribed"]["lines"][0]["words"][0]["start"] = 5.30
    (out_reg / "rooms" / "locked-room.json").write_text(json.dumps(stale_doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="stale ear_verified timing hash"):
        verify_registry_deploy_guard(out_reg, baseline_registry_root=base_reg, evals_root=evals_dir)

    # 2. Re-stamped timing overwrite without per-slug allowlist -> blocked
    mut_lines = [ln.model_copy(deep=True) for ln in lines_model]
    mut_lines[0].words[0].start = 5.30
    mut_sha = compute_alignment_timing_sha256(mut_lines)
    mut_dumped = [ln.model_dump(exclude_none=True) for ln in mut_lines]
    mut_doc = json.loads(json.dumps(room_doc))
    mut_doc["meta"]["ear_verified_timing_sha256"] = mut_sha
    mut_doc["lines"] = mut_dumped
    mut_doc["versions"]["transcribed"] = {
        "lines": mut_dumped,
        "ear_verified_timing_sha256": mut_sha,
    }
    (out_reg / "rooms" / "locked-room.json").write_text(json.dumps(mut_doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="ear-verified room protection"):
        verify_registry_deploy_guard(out_reg, baseline_registry_root=base_reg, evals_root=evals_dir)

    # 3. Per-slug allowlist unlocks ONLY the named slug while still protecting sibling ear-verified rooms!
    girls_doc = json.loads(json.dumps(room_doc))
    girls_doc["meta"]["title"] = "Girls"
    tracks_two = {
        "tracks": [
            *tracks_doc["tracks"],
            {"slug": "girls", "artist": "Test Artist", "title": "Girls", "ear_verified": True},
        ]
    }
    for reg in (base_reg, out_reg):
        (reg / "tracks.json").write_text(json.dumps(tracks_two), encoding="utf-8")
        (reg / "rooms" / "girls.json").write_text(json.dumps(girls_doc), encoding="utf-8")
    (out_reg / "rooms" / "locked-room.json").write_text(json.dumps(mut_doc), encoding="utf-8")

    ok_allow = verify_registry_deploy_guard(
        out_reg,
        baseline_registry_root=base_reg,
        allowed_overwrite_ear_verified_slugs=("locked-room",),
        evals_root=evals_dir,
    )
    assert ok_allow["ok"] is True
    assert ok_allow["allowed_overwrite_ear_verified_slugs"] == ["locked-room"]

    # Mutating sibling 'girls' while only 'locked-room' is allowlisted -> BLOCKED!
    girls_mut = json.loads(json.dumps(mut_doc))
    girls_mut["meta"]["title"] = "Girls"
    (out_reg / "rooms" / "girls.json").write_text(json.dumps(girls_mut), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="girls: outgoing word timings differ"):
        verify_registry_deploy_guard(
            out_reg,
            baseline_registry_root=base_reg,
            allowed_overwrite_ear_verified_slugs="locked-room",
            evals_root=evals_dir,
        )

    # Blanket wildcards ('*', True, '1') -> REJECTED!
    for bad_token in ("*", "all", "1", True):
        with pytest.raises(DeepcutsError, match="Blanket ear-verified"):
            verify_registry_deploy_guard(
                out_reg,
                baseline_registry_root=base_reg,
                allowed_overwrite_ear_verified_slugs=bad_token,
                evals_root=evals_dir,
            )

    # 4. Baseline snapshot missing tracks.json -> ABORT (never silently skip ear-verified check!)
    empty_base = tmp_path / "empty_baseline"
    empty_base.mkdir()
    with pytest.raises(DeepcutsError, match="missing tracks.json"):
        verify_registry_deploy_guard(
            out_reg, baseline_registry_root=empty_base, evals_root=evals_dir
        )

    # 5. Phase 6.2.2 flag is strictly opt-in False even when use_phase621_production_recipe=True
    from deepcuts.config import load_config

    cfg_prod = load_config()
    cfg_prod.align.use_phase621_production_recipe = True
    assert cfg_prod.align.use_phase622_early_onset_and_seam_fusion is False


def test_phase622_dead_span_post_silence_entrance_and_body_seam_fusion_with_editorial_invariance() -> (
    None
):
    """Items 4, 5, 7:
    Verifies Phase 6.2.2's three general mechanisms (`post_silence_vocal_entrance`,
    `corroborated_intraphrase_seam` with word-body energy lookahead, and
    `dead_span_silence_starvation`) plus strict editorial invariance to punctuation,
    parentheses, `role`, and `audio_route`.
    """
    import importlib.util

    from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion

    spec = importlib.util.spec_from_file_location(
        "phase62_fixture",
        (Path(__file__).resolve().parent / "test_phase62_intraphrase_fusion.py"),
    )
    assert spec is not None and spec.loader is not None
    fix = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fix)

    p, ctc = fix._make_synthetic_profile(14.0)
    # Line 0: silence [0.6..1.18], voice enters abruptly at 1.22s..2.90s; Nano start 1.17s is 50ms pre-voicing!
    for f in range(p.frame_at(0.60), p.frame_at(1.20) + 1):
        p.eff_db[f] = -64.0
        p.f0_voiced[f] = False
        p.f0_hz[f] = 0.0
    for f in range(p.frame_at(1.22), p.frame_at(2.90) + 1):
        p.eff_db[f] = -20.0
        p.f0_voiced[f] = True
        p.f0_hz[f] = 245.0
    # At 2.26s ("right"), consonant dip to -34 dB at exact onset frame then -20 dB body
    p.eff_db[p.frame_at(2.26)] = -34.0
    ctc["y"][p.frame_at(1.20)] = math.log(0.55)
    ctc["w"][p.frame_at(1.64)] = math.log(0.50)
    ctc["r"][p.frame_at(2.28)] = math.log(0.45)

    # Line 1: voiced singing [5.30..6.20], then post-word dead silence [6.26..6.60] where base stranded "need"
    for f in range(p.frame_at(5.30), p.frame_at(6.22) + 1):
        p.eff_db[f] = -18.0
        p.f0_voiced[f] = True
        p.f0_hz[f] = 210.0
    for f in range(p.frame_at(6.24), p.frame_at(6.70) + 1):
        p.eff_db[f] = -68.0
        p.f0_voiced[f] = False
        p.f0_hz[f] = 0.0
    ctc["i"][p.frame_at(5.34)] = math.log(0.40)
    ctc["a"][p.frame_at(5.58)] = math.log(0.40)
    ctc["n"][p.frame_at(5.94)] = math.log(0.42)
    prof = fix._finalize_ctc(p, ctc)

    base = [
        Line(
            words=[
                Word(text="You", start=1.50, end=1.64),
                Word(text="were", start=1.64, end=2.64),
                Word(text="right", start=2.64, end=2.88),
            ]
        ),
        Line(
            words=[
                Word(text="It's", start=5.32, end=5.55),
                Word(text="all", start=5.55, end=5.74),
                Word(text="I", start=5.74, end=6.30),
                Word(text="need", start=6.30, end=6.56),
            ]
        ),
    ]
    nano = [
        Line(
            words=[
                Word(text="You", start=1.17, end=1.61),
                Word(text="were", start=1.61, end=1.81),
                Word(text="right", start=2.26, end=2.82),
            ]
        ),
        Line(
            words=[
                Word(text="It's", start=5.30, end=5.52),
                Word(text="all", start=5.52, end=5.72),
                Word(text="I", start=5.74, end=5.92),
                Word(text="need", start=5.93, end=6.22),
            ]
        ),
    ]
    asr_doc = {
        "chunks": [
            {"text": "You", "start": 1.17, "end": 1.61},
            {"text": "were", "start": 1.61, "end": 1.81},
            {"text": "right.", "start": 2.26, "end": 2.82},
        ]
    }
    cand_wins = [
        {
            "window_id": "synth::L0-L0",
            "line_start_idx": 0,
            "line_end_idx": 0,
            "window_start_s": 0.5,
            "window_end_s": 3.5,
            "model_id": "cohere",
            "cache_binding_sha256": "w0",
        }
    ]
    win_res = [
        {
            "window_id": "synth::L0-L0",
            "line_start_idx": 0,
            "line_end_idx": 0,
            "window_start_s": 0.5,
            "window_end_s": 3.5,
            "model_id": "cohere",
            "cache_binding_sha256": "w0",
            "lines": [
                [
                    {"text": "You", "start": 1.17, "end": 1.60},
                    {"text": "were", "start": 1.61, "end": 1.81},
                    {"text": "right", "start": 2.27, "end": 2.85},
                ]
            ],
        }
    ]

    res = run_phase62_intraphrase_fusion(
        base,
        nano,
        asr_doc,
        [],
        prof,
        candidate_windows=cand_wins,
        window_runner=lambda specs: [
            w for w in win_res if w["window_id"] in {s["window_id"] for s in specs}
        ],
        enable_62a_onsets=True,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    assert res.lines[0].words[0].start == pytest.approx(1.20, abs=0.03)
    assert res.lines[0].words[2].start == pytest.approx(2.26, abs=0.02)
    assert res.lines[0].words[2].end == pytest.approx(2.88, abs=0.02)
    assert res.lines[1].words[3].start == pytest.approx(5.93, abs=0.02)
    assert res.lines[1].words[3].end == pytest.approx(6.22, abs=0.02)
    reasons = {ed.trigger_reason for ed in res.onset_edits}
    assert "post_silence_vocal_entrance" in reasons
    assert "corroborated_intraphrase_seam" in reasons
    assert "dead_span_silence_starvation" in reasons

    # Editorial invariance: adding parentheses, punctuation, backing roles, and KEEP audio_route
    # must produce mathematically identical timestamps.
    ed_base = [ln.model_copy(deep=True) for ln in base]
    ed_nano = [ln.model_copy(deep=True) for ln in nano]
    ed_base[0].role = "backing"
    ed_base[0].audio_route = "keep"
    ed_base[0].words[0].text = "(You"
    ed_nano[0].words[0].text = "(You"
    ed_base[0].words[2].text = "right!)"
    ed_nano[0].words[2].text = "right!)"
    ed_win = json.loads(json.dumps(win_res))
    ed_win[0]["lines"][0][0]["text"] = "(You"
    ed_win[0]["lines"][0][2]["text"] = "right!)"

    res_ed = run_phase62_intraphrase_fusion(
        ed_base,
        ed_nano,
        asr_doc,
        [],
        prof,
        candidate_windows=cand_wins,
        window_runner=lambda specs: [
            w for w in ed_win if w["window_id"] in {s["window_id"] for s in specs}
        ],
        enable_62a_onsets=True,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    for l1, l2 in zip(res.lines, res_ed.lines, strict=True):
        for w1, w2 in zip(l1.words, l2.words, strict=True):
            assert w1.start == w2.start
            assert w1.end == w2.end
