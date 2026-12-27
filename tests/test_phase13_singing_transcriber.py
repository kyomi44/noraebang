"""Hermetic unit and invariance tests for Phase 13 (`phase13_singing_transcriber.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, SongMeta, StemSet, Word
from deepcuts.phase13_singing_transcriber import (
    DEFAULT_ECHORA_KIKI_PROMPT,
    EchoraKikiConfig,
    EchoraKikiSegment,
    EchoraKikiTranscriptResult,
    Phase13GapReconcilerConfig,
    build_echora_kiki_prompt,
    build_echora_kiki_windows,
    collect_ctc_typo_review_candidates,
    compute_phase13_singing_transcriber_code_sha256,
    compute_w2vbert_ctc_forward_loglik,
    detect_stalled_echora_segments,
    format_echora_kiki_lrc,
    merge_windowed_echora_segments,
    parse_echora_kiki_window_text,
    reconcile_official_lyrics_with_echora_kiki,
    resolve_phase13_runtime_paths,
    run_echora_kiki_transcription,
)
from deepcuts.pipeline import Pipeline
from deepcuts.workspace import SongDir


def _mk_line(words: list[tuple[str, float, float]], **kwargs) -> Line:
    return Line(
        words=[Word(text=t, start=s, end=e) for t, s, e in words],
        **kwargs,
    )


def _mk_untimed(words: list[str], **kwargs) -> Line:
    return Line(words=[Word(text=t) for t in words], **kwargs)


def test_code_sha256_and_prompt_helpers() -> None:
    sha = compute_phase13_singing_transcriber_code_sha256()
    assert len(sha) == 64
    assert build_echora_kiki_prompt(None) == DEFAULT_ECHORA_KIKI_PROMPT
    p_en = build_echora_kiki_prompt("eng")
    assert p_en.startswith("Transcribe the audio in English. Do not translate it.")
    p_ja = build_echora_kiki_prompt("ja-JP")
    assert p_ja.startswith("Transcribe the audio in Japanese. Do not translate it.")
    assert build_echora_kiki_prompt("unknown_lang") == DEFAULT_ECHORA_KIKI_PROMPT


def test_windows_parse_stall_merge_and_lrc_formatting() -> None:
    wins = build_echora_kiki_windows(125.0, window_s=60.0, stride_s=48.0)
    assert wins == [(0.0, 60.0), (48.0, 108.0), (96.0, 125.0)]
    with pytest.raises(DeepcutsError):
        build_echora_kiki_windows(0.0)

    raw = (
        "[1.20][S01]First line here[4.50]"
        "[52.00][S02]Overlap line early[55.00]"
        "[56.00][S01]Overlap line late[59.00]"
    )
    segs0 = parse_echora_kiki_window_text(raw, offset_s=0.0, window_dur_s=60.0)
    assert len(segs0) == 3
    assert segs0[0] == EchoraKikiSegment(1.2, 4.5, "First line here", "S01")

    # Window 1 overlaps [48, 60] with midpoint 54.0 -> [52, 55] mid=53.5 stays in win 0,
    # [56, 59] mid=57.5 owned by win 1!
    segs1 = parse_echora_kiki_window_text(
        "[4.00][S02]Dup early[7.00][8.00][S01]Overlap line late[11.00]",
        offset_s=48.0,
        window_dur_s=60.0,
    )
    merged = merge_windowed_echora_segments([(0.0, 60.0), (48.0, 108.0)], [segs0, segs1], 108.0)
    assert [s.text for s in merged] == [
        "First line here",
        "Overlap line early",
        "Overlap line late",
    ]

    # Stalled repeat detection
    stalled_raw = "[10.00][S01]Loop[11.00]" * 4
    assert detect_stalled_echora_segments(stalled_raw) is True
    assert detect_stalled_echora_segments(raw) is False

    lrc = format_echora_kiki_lrc(merged)
    assert "[00:01.20] First line here" in lrc
    assert "[00:56.00] Overlap line late" in lrc


def test_resolve_runtime_paths_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(DeepcutsError, match="model directory not configured"):
        resolve_phase13_runtime_paths(cache_dir=tmp_path)
    with pytest.raises(DeepcutsError, match="does not exist"):
        resolve_phase13_runtime_paths(model_dir=str(tmp_path / "missing"), cache_dir=tmp_path)
    model_d = tmp_path / "models" / "echora-kiki"
    model_d.mkdir(parents=True)
    with pytest.raises(DeepcutsError, match="python executable does not exist"):
        resolve_phase13_runtime_paths(
            model_dir=str(model_d), python_executable=str(tmp_path / "nope"), cache_dir=tmp_path
        )
    resolved_m, _ = resolve_phase13_runtime_paths(cache_dir=tmp_path)
    assert resolved_m == str(model_d)


def test_gap_reconciler_recovers_missing_interior_and_snapped_outro_with_zero_fp() -> None:
    official = [
        _mk_untimed(["Now", "that", "you're", "around"]),
        _mk_untimed(["Or", "lose", "it!"]),
        _mk_untimed(
            [
                "(I",
                "want",
                "you",
                "to",
                "take",
                "a",
                "shot,",
                "I",
                "want",
                "you",
                "to",
                "take",
                "a",
                "shot)",
            ]
        ),
        _mk_untimed(["(I", "want", "you", "to", "take", "a", "shot)"]),
        _mk_untimed(["Final", "official", "line"]),
    ]
    aligned = [
        _mk_line(
            [
                ("Now", 10.0, 10.6),
                ("that", 10.6, 11.0),
                ("you're", 11.0, 11.5),
                ("around", 11.5, 13.0),
            ]
        ),
        _mk_line([("Or", 20.0, 20.3), ("lose", 20.3, 20.8), ("it!", 20.8, 21.4)]),
        _mk_line(
            [
                (t, 40.0 + i * 0.2, 40.2 + i * 0.2)
                for i, t in enumerate(
                    official[2].words_text
                    if hasattr(official[2], "words_text")
                    else [w.text for w in official[2].words]
                )
            ]
        ),
        _mk_line(
            [(w.text, 50.0 + i * 0.3, 50.3 + i * 0.3) for i, w in enumerate(official[3].words)]
        ),
        _mk_line([("Final", 70.0, 70.8), ("official", 70.8, 71.8), ("line", 71.8, 73.0)]),
    ]
    # 90 seconds at 50 Hz; covered singing around -15 dB, quiet bleed at -40 dB
    rms_db = np.full(90 * 50, -45.0, dtype=np.float64)
    for ln in aligned:
        rms_db[int(ln.start * 50) : int(ln.end * 50)] = -15.0
    # Loud missing interior callout (25.0-26.6s), loud missing interior vocable bridge (30.0-36.0s),
    # short spoken ad-lib (27.5-28.0s), quiet bleed (60.0-62.0s), loud snapped outro repeat (76.0-78.2s),
    # loud trailing non-lexical scat (82.0-86.0s -> must be rejected!)
    rms_db[25 * 50 : 27 * 50] = -16.0
    rms_db[30 * 50 : 36 * 50] = -14.0
    rms_db[27 * 50 + 25 : 28 * 50] = -12.0
    rms_db[60 * 50 : 62 * 50] = -38.0
    rms_db[76 * 50 : 79 * 50] = -17.0
    rms_db[82 * 50 : 86 * 50] = -13.0

    kiki_segs = [
        EchoraKikiSegment(10.0, 13.0, "Now that you're around"),
        EchoraKikiSegment(20.0, 21.4, "I'll lose it"),
        EchoraKikiSegment(
            25.0, 26.6, "I'll lose it"
        ),  # interior missing repeat -> snaps to "Or lose it!"
        EchoraKikiSegment(27.5, 28.0, "Okay"),  # < 1.0s short ad-lib -> rejected
        EchoraKikiSegment(
            30.0, 36.0, "Ah, ah, ah, ah"
        ),  # interior missing vocable bridge -> admitted
        EchoraKikiSegment(40.0, 42.8, "I want you to take a shot"),
        EchoraKikiSegment(50.0, 51.8, "I want you to take a shot"),
        EchoraKikiSegment(60.0, 62.0, "phantom bleed"),  # -23 dB rel -> rejected
        EchoraKikiSegment(70.0, 73.0, "Final official line"),
        EchoraKikiSegment(
            76.0, 78.2, "I want you to take a shot"
        ),  # trailing repeat -> snaps to 6-word (not 12-word!)
        EchoraKikiSegment(82.0, 86.0, "Do-do-do-do-do, da-da-da"),  # trailing scat -> rejected
    ]

    res = reconcile_official_lyrics_with_echora_kiki(
        official, aligned, kiki_segs, vocal_rms_db=rms_db, config=Phase13GapReconcilerConfig()
    )
    assert len(res.recovered_gaps) == 3
    assert [g.final_text for g in res.recovered_gaps] == [
        "Or lose it!",
        "Ah, ah, ah, ah",
        "(I want you to take a shot)",
    ]
    assert res.recovered_gaps[0].snapped_to_official is True
    assert res.recovered_gaps[1].interior is True
    assert res.recovered_gaps[2].snapped_to_official is True
    assert res.recovered_gaps[2].interior is False
    # Existing official lines are preserved verbatim in original relative order
    orig_texts = [" ".join(w.text for w in ln.words) for ln in official]
    out_texts = [" ".join(w.text for w in ln.words) for ln in res.lines]
    pos = [out_texts.index(t) for t in orig_texts]
    assert pos == sorted(pos)

    # Strict +/-12 dB gain invariance
    for gain_db in (-12.0, 12.0):
        res_g = reconcile_official_lyrics_with_echora_kiki(
            official, aligned, kiki_segs, vocal_rms_db=rms_db + gain_db
        )
        assert [
            (g.start_s, g.end_s, g.final_text, g.insert_index) for g in res_g.recovered_gaps
        ] == [(g.start_s, g.end_s, g.final_text, g.insert_index) for g in res.recovered_gaps]

    # Strict 0.000000s editorial invariance (parentheses/quotes/role/route/singer mutations)
    edited_official = [ln.model_copy(deep=True) for ln in official]
    edited_official[1].words[0].text = "(Or"
    edited_official[1].words[-1].text = 'it!)"'
    edited_official[1].role = "backing"
    edited_official[1].audio_route = "keep"
    edited_official[1].singer = "B"
    res_ed = reconcile_official_lyrics_with_echora_kiki(
        edited_official, aligned, kiki_segs, vocal_rms_db=rms_db
    )
    assert [
        (g.start_s, g.end_s, g.interior, g.snapped_to_official, g.insert_index)
        for g in res_ed.recovered_gaps
    ] == [
        (g.start_s, g.end_s, g.interior, g.snapped_to_official, g.insert_index)
        for g in res.recovered_gaps
    ]

    # Critic P0.4 regression: 5-word truncated repeat MUST NOT snap onto 7-word official phrase
    # (phantom "a shot" injection) OR onto a 4-word official prefix (dropping sung "take")!
    official_with_prefix = [
        *official,
        _mk_line([(w, None, None) for w in ["(I", "want", "you", "to)"]]),
    ]
    aligned_with_prefix = [
        *aligned,
        _mk_line(
            [("(I", 55.0, 55.3), ("want", 55.3, 55.6), ("you", 55.6, 55.9), ("to)", 55.9, 56.2)]
        ),
    ]
    kiki_trunc = [
        *kiki_segs,
        EchoraKikiSegment(55.0, 56.2, "I want you to"),
    ]
    kiki_trunc[9] = EchoraKikiSegment(76.0, 78.2, "I want you to take")
    res_trunc = reconcile_official_lyrics_with_echora_kiki(
        official_with_prefix,
        aligned_with_prefix,
        kiki_trunc,
        vocal_rms_db=rms_db,
        config=Phase13GapReconcilerConfig(),
    )
    assert res_trunc.recovered_gaps[2].snapped_to_official is False
    assert res_trunc.recovered_gaps[2].final_text == "I want you to take"


def test_ctc_typo_review_candidates_non_mutating() -> None:
    # Build synthetic 50 Hz w2v-bert log-posteriors strongly emitting "oh as the leaves"
    t_len = 250
    lp = np.full((t_len, 29), -8.0, dtype=np.float32)
    lp[:, 28] = -0.05  # blank default
    seq = "oh as the leaves"
    for idx, ch in enumerate(seq):
        f = 40 + idx * 8
        cid = 27 if ch == " " else (ord(ch) - ord("a"))
        lp[f : f + 4, :] = -8.0
        lp[f : f + 4, cid] = -0.02
    # Normalize log-softmax
    lp = lp - np.log(np.sum(np.exp(lp), axis=1, keepdims=True))

    ll_the = compute_w2vbert_ctc_forward_loglik(
        lp[25:200], [14, 7, 27, 0, 18, 27, 19, 7, 4, 27, 11, 4, 0, 21, 4, 18]
    )
    ll_salad = compute_w2vbert_ctc_forward_loglik(
        lp[25:200], [14, 7, 27, 0, 18, 27, 18, 0, 11, 0, 3, 27, 11, 4, 0, 21, 4, 18]
    )
    assert ll_the - ll_salad > 15.0

    aligned = [
        _mk_line([("Oh,", 0.8, 1.2), ("as", 1.2, 1.6), ("salad", 1.6, 2.4), ("leaves", 2.4, 3.6)])
    ]
    before_text = [w.text for w in aligned[0].words]
    kiki_segs = [EchoraKikiSegment(0.8, 3.6, "Oh, as the leaves")]
    flagged = collect_ctc_typo_review_candidates(aligned, kiki_segs, lp, min_dllr=10.0)
    assert len(flagged) == 1
    assert flagged[0]["official_word"] == "salad"
    assert flagged[0]["proposed_word"] == "the"
    assert flagged[0]["ctc_dllr"] > 10.0
    # Must NEVER mutate official lines
    assert [w.text for w in aligned[0].words] == before_text


def test_pipeline_asr_and_phase13_gap_reconciler_integration(tmp_path: Path) -> None:
    song_root = tmp_path / "Artist - Song"
    song_root.mkdir()
    sd = SongDir(song_root)
    sd.save_meta(
        SongMeta(source="test.wav", artist="Artist", title="Song", duration=40.0, language="eng")
    )
    (song_root / "audio.wav").write_bytes(b"RIFF0000WAVE")
    stems_dir = song_root / "stems"
    stems_dir.mkdir()
    voc_p = stems_dir / "vocals.wav"
    voc_p.write_bytes(b"RIFF0000WAVE")
    stems = StemSet(vocals=voc_p, instrumental=voc_p, karaoke=voc_p, models=["mock"])
    sd.save_stems(stems)

    # 1. Test standalone Pipeline.asr() with asr_backend="echora_kiki"
    def fake_kiki(audio_p: Path, cfg: EchoraKikiConfig) -> EchoraKikiTranscriptResult:
        return EchoraKikiTranscriptResult(
            segments=[
                EchoraKikiSegment(2.0, 5.0, "Hello world"),
                EchoraKikiSegment(14.0, 17.5, "Missing bridge oh"),
                EchoraKikiSegment(25.0, 28.0, "Goodbye now"),
            ],
            duration_s=40.0,
            model_dir="mock-echora-kiki",
        )

    cfg_asr = Config(library=tmp_path)
    cfg_asr.lyrics.asr_backend = "echora_kiki"
    pipe_asr = Pipeline(cfg_asr, phase13_runner=fake_kiki)
    lyr = pipe_asr.asr(sd, stems)
    assert lyr.source == "asr:echora-kiki"
    assert len(lyr.lines) == 3
    assert math.isclose(lyr.lines[0].anchor or 0.0, 2.0, abs_tol=0.02)

    # 2. Test Phase 12 + Phase 13 additive gap reconciler inside Pipeline.align()
    official_lrc = "[00:02.00] Hello world\n[00:25.00] Goodbye now\n"
    sd.write_lyrics(official_lrc, "lrc", "lrclib:1")
    off_lyr = pipe_asr.lyrics(sd)
    assert off_lyr is not None and len(off_lyr.lines) == 2

    align_calls: list[int] = []

    def fake_p12_runner(req):
        align_calls.append(len(req.sanitized_lines_words))
        if len(req.sanitized_lines_words) == 2:
            return [(2.0, 3.2), (3.2, 5.0), (25.0, 26.5), (26.5, 28.0)]
        return [
            (2.0, 3.2),
            (3.2, 5.0),
            (14.0, 15.1),
            (15.1, 16.3),
            (16.3, 17.5),
            (25.0, 26.5),
            (26.5, 28.0),
        ]

    cfg_p13 = Config(library=tmp_path)
    cfg_p13.align.use_phase12_singing_aligner = True
    cfg_p13.align.use_mixed_performance_lattice = False
    cfg_p13.align.phase12_enable_pillar_b = False
    cfg_p13.align.phase12_enable_vocable_guard = False
    cfg_p13.align.phase12_enable_clean_stem_tail_trim = False
    cfg_p13.align.phase12_enable_crush_seam_rescue = False
    cfg_p13.align.phase12_consensus_mode = "off"
    cfg_p13.align.use_phase13_gap_reconciler = True

    pipe_p13 = Pipeline(cfg_p13, phase12_runner=fake_p12_runner, phase13_runner=fake_kiki)
    aln = pipe_p13.align(sd, off_lyr, stems)
    assert align_calls == [2, 3]
    assert len(aln.lines) == 3
    assert " ".join(w.text for w in aln.lines[1].words) == "Missing bridge oh"
    rep_p = song_root / "phase13_reconciliation_report.json"
    assert rep_p.is_file()
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["recovered_count"] == 1
    assert rep["recovered_gaps"][0]["final_text"] == "Missing bridge oh"

    # 3. Fail-closed when use_phase13_gap_reconciler=True without use_phase12_singing_aligner
    cfg_bad = Config(library=tmp_path)
    cfg_bad.align.use_phase13_gap_reconciler = True
    cfg_bad.align.use_phase12_singing_aligner = False
    with pytest.raises(DeepcutsError, match="requires align.use_phase12_singing_aligner=True"):
        Pipeline(cfg_bad).align(sd, off_lyr, stems)

    # 4. Smoke check direct run_echora_kiki_transcription fail-closed on missing audio
    with pytest.raises(DeepcutsError, match="Audio file not found"):
        run_echora_kiki_transcription(tmp_path / "missing.wav")
