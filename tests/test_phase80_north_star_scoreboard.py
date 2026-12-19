"""Phase 8.0: Unit tests for the North Star Song-Level Scoreboard (`AGENTS.md` §2)."""

from __future__ import annotations

from deepcuts.models import Line, Word
from deepcuts.research_harness import (
    SongZeroCorrectionGate,
    score_authoritative_alignment_corpus,
    score_north_star_song_level_metrics,
)


def _clip(lines_spec: list[list[tuple[str, float, float]]]) -> dict:
    return {
        "lines": [
            {
                "line": idx + 1,
                "words": [[txt, s, e] for txt, s, e in row],
            }
            for idx, row in enumerate(lines_spec)
        ]
    }


def _lines(lines_spec: list[list[tuple[str, float | None, float | None]]]) -> list[Line]:
    return [Line(words=[Word(text=txt, start=s, end=e) for txt, s, e in row]) for row in lines_spec]


def test_north_star_zero_correction_song_lock_and_paired_deltas() -> None:
    clips = {
        "Artist A - Lock Song": _clip(
            [
                [("Hello", 1.00, 1.50), ("world", 1.60, 2.20)],
                [("Sing", 3.00, 3.40), ("along", 3.50, 4.30)],
            ]
        ),
        "Artist B - Needs Nudge": _clip(
            [
                [("Hold", 2.00, 3.50), ("now", 3.60, 4.10)],
            ]
        ),
    }

    # Control: Song A has one premature vowel release (3.50..3.95 vs 4.30 -> 350ms release error);
    # Song B has a 1.4s catastrophic onset miss on "Hold".
    ctrl = {
        "Artist A - Lock Song": _lines(
            [
                [("Hello", 1.04, 1.55), ("world", 1.63, 2.18)],
                [("Sing", 3.02, 3.41), ("along", 3.52, 3.95)],
            ]
        ),
        "Artist B - Needs Nudge": _lines(
            [
                [("Hold", 0.60, 3.48), ("now", 3.62, 4.08)],
            ]
        ),
    }

    # Arm fixes Song A's sustained release (4.24s -> 60ms error) -> Song A becomes a Zero-Correction LOCK!
    arm = {
        "Artist A - Lock Song": _lines(
            [
                [("Hello", 1.04, 1.55), ("world", 1.63, 2.18)],
                [("Sing", 3.02, 3.41), ("along", 3.52, 4.24)],
            ]
        ),
        "Artist B - Needs Nudge": _lines(
            [
                [("Hold", 0.60, 3.48), ("now", 3.62, 4.08)],
            ]
        ),
    }

    sc_ctrl = score_authoritative_alignment_corpus(ctrl, clips)
    assert sc_ctrl["zero_correction_songs"] == 0
    assert sc_ctrl["total_words_requiring_correction"] == 2
    assert sc_ctrl["catastrophic_words_gt_1s"] == 1

    sc_arm = score_authoritative_alignment_corpus(arm, clips, control_preds_by_song=ctrl)
    assert sc_arm["zero_correction_songs"] == 1
    assert sc_arm["zero_correction_songs_pct"] == 50.0
    assert sc_arm["strict_100ms_perfect_songs"] == 1
    assert sc_arm["zero_correction_songs_gained"] == 1
    assert sc_arm["zero_correction_songs_lost"] == 0
    assert sc_arm["correction_words_removed"] == 1
    assert sc_arm["correction_words_created"] == 0
    assert sc_arm["total_words_requiring_correction"] == 1
    assert sc_arm["missing_or_unmatched_words"] == 0


def test_north_star_rejects_missing_lyrics_and_same_lane_overlaps() -> None:
    clips = {
        "Artist C - Missing Outro": _clip(
            [
                [("First", 1.0, 1.5), ("line", 1.6, 2.1)],
                [("Omitted", 3.0, 3.5), ("outro", 3.6, 4.2)],
            ]
        ),
        "Artist D - Overlap Collision": _clip(
            [
                [("One", 1.0, 1.8), ("two", 1.85, 2.4)],
            ]
        ),
    }

    preds = {
        "Artist C - Missing Outro": _lines(
            [
                [("First", 1.0, 1.5), ("line", 1.6, 2.1)],
                [("__LRCLIB_OMITTED__", None, None)],
            ]
        ),
        "Artist D - Overlap Collision": _lines(
            [
                [("One", 1.0, 1.92), ("two", 1.85, 2.4)],
            ]
        ),
    }

    ns = score_north_star_song_level_metrics(preds, clips, gate=SongZeroCorrectionGate())
    assert ns["zero_correction_songs"] == 0
    assert ns["missing_or_unmatched_words"] == 2
    assert ns["per_song"]["Artist C - Missing Outro"]["zero_correction_lock"] is False
    assert ns["per_song"]["Artist C - Missing Outro"]["words_requiring_correction"] == 2
    assert ns["per_song"]["Artist D - Overlap Collision"]["zero_correction_lock"] is False
    assert ns["per_song"]["Artist D - Overlap Collision"]["lead_lane_overlaps"] == 1
