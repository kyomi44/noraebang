from __future__ import annotations

import json
from pathlib import Path

from deepcuts.config import Config
from deepcuts.evals import (
    check_alignment,
    check_backing_only_lines,
    check_official_lyric_truncation,
    check_silence_canyons,
    ready_for_publish,
    score_mirex_onsets,
    score_word_clip,
)
from deepcuts.models import Alignment, Line, Lyrics, StemSet, Word
from deepcuts.pipeline import Pipeline
from deepcuts.workspace import SongDir


def W(text: str, start: float, end: float, conf: float = 0.9) -> Word:
    return Word(text=text, start=start, end=end, confidence=conf)


def L(text: str) -> Line:
    return Line(text=text, words=[Word(text=t) for t in text.split()])


def test_golden_rolling_stones_word_clip_is_clean():
    clip = json.loads(Path("evals/word_clips/the_rolling_stones_transcribed.json").read_text())
    assert clip["ear_verified"] is True
    lines = [
        Line(
            text=" ".join(w[0] for w in entry["words"]),
            words=[W(w[0], w[1], w[2]) for w in entry["words"]],
        )
        for entry in clip["lines"]
    ]
    assert len(lines) == 32
    ok, blocking = ready_for_publish(lines)
    assert ok and blocking == []

    # Self-score against word clip truth: 0ms error, 100% PCO@100ms
    pred_ons = [float(w.start) for ln in lines for w in ln.words]  # type: ignore[arg-type]
    mirex = score_mirex_onsets(pred_ons, pred_ons)
    wcm = score_word_clip(lines, clip, [False] * 100, 0.02)
    assert mirex.pco_100ms == 100.0
    assert wcm.onset_mae_ms == 0.0 and wcm.offset_mae_ms == 0.0 and wcm.word_count == 199


def test_truncated_official_line_catches_dropped_half_line_and_allows_line_splits():
    official = [
        L("I will keep rolling down until my best shirt rolls off"),
        L("Until the conga line behind me is a thousand chickens long"),
        L("If it meant I could only roll again, you gotta let me roll down"),
    ]
    # Bug case: Gemini dropped "until my best shirt rolls off"
    buggy_tx = [
        L("I will keep rolling down"),
        L("Until the conga line behind me is a thousand chickens long"),
        L("If it meant I could only roll again"),
        L("You gotta let me roll down"),
    ]
    issues = check_official_lyric_truncation(buggy_tx, official)
    assert len(issues) == 1
    assert issues[0].code == "truncated_official_line"
    assert issues[0].line_idx == 0
    assert issues[0].severity == "error"

    # Fixed case: full line preserved, legitimate 1->2 split passes, and parenthetical backing echo
    # like "Table by the door (table by the door)" is NOT flagged when lead sings "Table by the door".
    official_with_echo = [*official, L("Table by the door (table by the door)")]
    clean_tx = [
        L("I will keep rolling down until my best shirt rolls off"),
        L("Until the conga line behind me is a thousand chickens long"),
        L("If it meant I could only roll again"),
        L("You gotta let me roll down"),
        L("Table by the door"),
    ]
    assert check_official_lyric_truncation(clean_tx, official_with_echo) == []


def test_golden_drinking_age_word_clip_is_clean():
    clip = json.loads(Path("evals/word_clips/drinking_age_transcribed.json").read_text())
    assert clip["ear_verified"] is True
    lines = [
        Line(
            words=[W(w[0], w[1], w[2]) for w in entry["words"]],
        )
        for entry in clip["lines"]
    ]
    assert len(lines) == 19
    ok, blocking = ready_for_publish(lines)
    assert ok and blocking == []


def test_golden_the_most_dear_word_clip_is_clean():
    clip = json.loads(
        Path("evals/word_clips/the_most_dear_and_the_future_transcribed.json").read_text()
    )
    assert clip["ear_verified"] is True
    lines = [Line(words=[W(w[0], w[1], w[2]) for w in entry["words"]]) for entry in clip["lines"]]
    assert len(lines) == 16
    ok, blocking = ready_for_publish(lines)
    assert ok and blocking == []


def test_golden_real_life_word_clip_is_clean():
    clip = json.loads(Path("evals/word_clips/real_life_transcribed.json").read_text())
    assert clip["ear_verified"] is True
    lines = [Line(words=[W(w[0], w[1], w[2]) for w in entry["words"]]) for entry in clip["lines"]]
    assert len(lines) == 17
    ok, blocking = ready_for_publish(lines)
    assert ok and blocking == []


def test_golden_eyes_on_me_word_clip_is_clean():
    clip = json.loads(Path("evals/word_clips/eyes_on_me_transcribed.json").read_text())
    assert clip["ear_verified"] is True
    lines = [Line(words=[W(w[0], w[1], w[2]) for w in entry["words"]]) for entry in clip["lines"]]
    assert len(lines) == 48
    ok, blocking = ready_for_publish(lines)
    assert ok and blocking == []


def test_non_vocal_spans_mask_false_late_line_onset_on_bridge_bleed():
    from deepcuts.evals import _mask_non_vocal_frames, check_late_line_onsets

    frame_s = 0.05
    n = int(110.0 / frame_s)
    active = [False] * n
    levels = [-70.0] * n
    for f in range(int(77.90 / frame_s), int(79.44 / frame_s)):
        active[f] = True
        levels[f] = -20.0
    for f in range(int(93.12 / frame_s), int(97.80 / frame_s)):
        active[f] = True
        levels[f] = -22.0
    for f in range(int(97.92 / frame_s), int(99.70 / frame_s)):
        active[f] = True
        levels[f] = -20.0

    lines = [
        Line(
            words=[
                W("In", 77.92, 78.04),
                W("a", 78.04, 78.34),
                W("real", 78.34, 78.98),
                W("life", 78.98, 79.44),
            ]
        ),
        Line(
            words=[
                W("And", 97.92, 98.12),
                W("return", 97.92 + 0.20, 98.82),
                W("to", 98.82, 99.10),
                W("one", 99.10, 99.70),
            ]
        ),
    ]
    raw_issues = check_late_line_onsets(lines, active, levels, frame_s)
    assert any(x.code == "late_line_onset" and x.line_idx == 1 for x in raw_issues)

    m_act, m_db = _mask_non_vocal_frames(active, levels, frame_s, [(79.50, 97.85)])
    assert check_late_line_onsets(lines, m_act, m_db, frame_s) == []


def test_stretched_w0_monosyllable_steal_caught_in_check_alignment():
    # Exact Rolling Stones bugs:
    #   Phrase 14: With[84.28-85.64] | a[85.64-85.80] | candy[85.80-86.92] | gun[86.92-88.94]
    #   Phrase 21: Send[118.12-119.37] | me[119.37-119.45] | the[119.45-119.53] | basslines[119.53-120.41]
    #   Phrase 29: Me[158.82-161.22] | and[161.22-161.54] | you[161.54-162.40]
    lines = [
        Line(words=[W("born", 83.18, 83.80), W("to", 83.80, 83.88), W("dance", 83.88, 84.24)]),
        Line(
            words=[
                W("With", 84.28, 85.64),
                W("a", 85.64, 85.80),
                W("candy", 85.80, 86.92),
                W("gun", 86.92, 88.94),
            ]
        ),
        Line(
            words=[
                W("Send", 118.12, 119.37),
                W("me", 119.37, 119.45),
                W("the", 119.45, 119.53),
                W("basslines", 119.53, 120.41),
            ]
        ),
        Line(words=[W("Me", 158.82, 161.22), W("and", 161.22, 161.54), W("you", 161.54, 162.40)]),
    ]
    orphans = [x for x in check_alignment(lines) if x.code == "orphan_lead_word"]
    assert [x.line_idx for x in orphans] == [1, 2, 3]
    assert all(x.severity == "error" for x in orphans)


def test_backing_only_line_catches_choir_and_skips_gutted_lead():
    frame_s = 0.1
    # 0..10s: real lead (-18 dB), 10..15s: backing-only choir (lead=-90 dB, back=-24 dB)
    lead_db = [-18.0] * 100 + [-90.0] * 50 + [-18.0] * 100
    back_db = [-60.0] * 100 + [-24.0] * 50 + [-60.0] * 100
    lines = [
        Line(words=[W("Swimming", 2.0, 3.0), W("alone", 3.0, 5.0)]),
        Line(words=[W("Ooh,", 10.5, 12.0), W("ooh", 12.0, 14.5)]),
        Line(words=[W("Send", 16.0, 16.5), W("me", 16.5, 17.5)]),
    ]
    issues = check_backing_only_lines(lines, lead_db, back_db, frame_s)
    assert len(issues) == 1
    assert issues[0].code == "backing_only_line" and issues[0].line_idx == 1

    # Globally gutted lead stem should not false-positive
    gutted_lead = [-55.0] * 250
    loud_back = [-20.0] * 250
    assert check_backing_only_lines(lines, gutted_lead, loud_back, frame_s) == []


def test_silence_canyons_catch_early_swimming_onset_and_there_where_bridge():
    frame_s = 0.05
    # 20s timeline at 50ms frames (400 frames), default loud singing at -18 dB
    levels = [-18.0] * 400
    # 1) Silence pause 4.00..4.68s (-63 dB), then "Swimming" actually attacks at 4.68s..6.50s
    for f in range(int(4.00 / frame_s), int(4.68 / frame_s)):
        levels[f] = -63.0
    # 2) "there" sung 10.00..11.70s, then 0.90s -72 dB canyon 11.70..12.60s, then "Where" 12.60..14.00s
    for f in range(int(11.70 / frame_s), int(12.60 / frame_s)):
        levels[f] = -72.0

    buggy_lines = [
        # "Swimming" placed early at 4.10s (0.58s inside -63 dB silence!)
        Line(words=[W("Swimming", 4.10, 5.00), W("alone", 5.00, 6.50)]),
        # "there" stretched across the 0.90s canyon to 13.20s!
        Line(words=[W("Look", 9.50, 9.75), W("over", 9.75, 10.00), W("there", 10.00, 13.20)]),
        Line(words=[W("Where", 13.24, 13.80), W("standing", 13.80, 15.00)]),
    ]
    issues = check_silence_canyons(buggy_lines, levels, frame_s)
    codes = {(x.code, x.line_idx, x.severity) for x in issues}
    assert ("silent_word_onset", 0, "error") in codes
    assert ("silence_canyon_bridge", 1, "error") in codes

    # Fixed boundaries produce zero issues
    clean_lines = [
        Line(words=[W("Swimming", 4.70, 5.50), W("alone", 5.50, 6.50)]),
        Line(words=[W("Look", 9.50, 9.75), W("over", 9.75, 10.00), W("there", 10.00, 11.68)]),
        Line(words=[W("Where", 12.60, 13.30), W("standing", 13.30, 15.00)]),
    ]
    assert check_silence_canyons(clean_lines, levels, frame_s) == []


def test_ear_verified_lock_blocks_accidental_realign(tmp_path):
    sd = SongDir(tmp_path / "Cameron Winter - The Rolling Stones").create()
    locked = Alignment(
        lines=[Line(words=[W("Locked", 1.0, 2.0)])],
        aligner="qwen3",
        stem="lead.wav",
        strategy="islands",
        ear_verified=True,
        ear_verified_at="2026-12-12",
    )
    sd.save_alignment(locked)
    stems = StemSet(
        vocals=tmp_path / "v.wav",
        instrumental=tmp_path / "i.wav",
        karaoke=tmp_path / "i.wav",
    )
    pipe = Pipeline(Config(), force=("align",))
    got = pipe.align(sd, Lyrics(lines=[L("Different")], source="test"), stems)
    assert got.ear_verified is True
    assert got.lines[0].words[0].text == "Locked"


def test_strip_to_cold_lyrics_and_alignment_override(tmp_path):
    from deepcuts.evals import GoldenLine, GoldenSpec, evaluate_song, strip_to_cold_lyrics

    gold_lines = [
        Line(words=[W("First", 10.0, 10.5), W("line", 10.5, 11.2)], anchor=9.9, stanza=1),
    ]
    cold_unanchored = strip_to_cold_lyrics(gold_lines, keep_line_anchors=False)
    assert cold_unanchored.lines[0].anchor is None
    assert all(not w.timed for w in cold_unanchored.lines[0].words)

    cold_anchored = strip_to_cold_lyrics(gold_lines, keep_line_anchors=True, lrc_anchors=[9.8])
    assert cold_anchored.lines[0].anchor == 9.8
    assert all(not w.timed for w in cold_anchored.lines[0].words)

    sd = SongDir(tmp_path / "Cameron Winter - The Rolling Stones").create()
    sd.save_alignment(
        Alignment(
            lines=gold_lines,
            aligner="qwen3",
            stem="lead.wav",
            strategy="islands",
            ear_verified=True,
        )
    )
    shifted = Alignment(
        lines=[Line(words=[W("First", 10.4, 10.9), W("line", 10.9, 11.6)])],
        aligner="qwen3",
        stem="vocals.wav",
        strategy="islands",
    )
    spec = GoldenSpec(
        song="Cameron Winter - The Rolling Stones", lines=[GoldenLine(line=1, start=10.0, tol=0.2)]
    )
    # Saved golden passes; cold shifted override fails without mutating disk
    assert evaluate_song(sd, spec, check_stems=False).passed is True
    res_cold = evaluate_song(sd, spec, check_stems=False, alignment_override=shifted)
    assert res_cold.passed is False and res_cold.mae_ms == 400.0
    assert sd.load_alignment().lines[0].start == 10.0
