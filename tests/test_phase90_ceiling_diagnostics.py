"""Unit tests for Phase 9.0: 4-Ceiling Decomposition & 5-Tier Song Perfection Distribution."""

from __future__ import annotations

from deepcuts.ceiling_diagnostics import (
    compare_internal_vs_external_generalization,
    compute_four_ceiling_diagnostic,
)
from deepcuts.models import Line, Word
from deepcuts.research_harness import (
    classify_song_perfection_tier,
    score_authoritative_alignment_corpus,
)


def _clip(song: str, lines: list[list[tuple[str, float, float]]]) -> dict[str, object]:
    return {
        "song": song,
        "ear_verified": True,
        "lines": [
            {"line": idx + 1, "words": [[t, s, e] for t, s, e in row]}
            for idx, row in enumerate(lines)
        ],
    }


def _pred(lines: list[list[tuple[str, float, float]]]) -> list[Line]:
    return [Line(words=[Word(text=t, start=s, end=e) for t, s, e in row]) for row in lines]


def test_classify_song_perfection_tiers_matches_astra_buckets() -> None:
    assert classify_song_perfection_tier(0) == "0_publishable_auto"
    assert classify_song_perfection_tier(1) == "1_2_nearly_autonomous"
    assert classify_song_perfection_tier(2) == "1_2_nearly_autonomous"
    assert classify_song_perfection_tier(3) == "3_5_light_supervision"
    assert classify_song_perfection_tier(5) == "3_5_light_supervision"
    assert classify_song_perfection_tier(6) == "6_10_significant_intervention"
    assert classify_song_perfection_tier(10) == "6_10_significant_intervention"
    assert classify_song_perfection_tier(11) == "11_plus_pipeline_failure"
    assert classify_song_perfection_tier(45) == "11_plus_pipeline_failure"


def test_five_tier_histogram_and_connected_intervention_clusters() -> None:
    # Song A: 0 errors -> 0_publishable_auto
    # Song B: 3 contiguous staggered words on one line -> 3 words_requiring_correction,
    #         but 1 connected timing_intervention_cluster (1_2_nearly_autonomous by interventions!)
    # Song C: matched line 1 is 100% zero-edit, line 2 is unmatched transcript gap (4 words) ->
    #         matched_zero_timing_correction_songs counts Song A + Song C = 2!
    clips = {
        "Artist A - Lock": _clip("Artist A - Lock", [[("hello", 1.0, 1.5), ("world", 1.6, 2.2)]]),
        "Artist B - Stagger": _clip(
            "Artist B - Stagger",
            [[("one", 1.0, 1.3), ("two", 1.4, 1.7), ("three", 1.8, 2.1), ("ok", 2.5, 3.0)]],
        ),
        "Artist C - Missing Outro": _clip(
            "Artist C - Missing Outro",
            [
                [("verse", 1.0, 1.5), ("clean", 1.6, 2.2)],
                [("ah", 3.0, 3.5), ("ah", 3.6, 4.1), ("ah", 4.2, 4.7), ("ah", 4.8, 5.3)],
            ],
        ),
    }
    preds = {
        "Artist A - Lock": _pred([[("hello", 1.02, 1.52), ("world", 1.61, 2.18)]]),
        "Artist B - Stagger": _pred(
            [[("one", 1.25, 1.55), ("two", 1.65, 1.95), ("three", 2.05, 2.35), ("ok", 2.52, 3.01)]]
        ),
        "Artist C - Missing Outro": _pred(
            [
                [("verse", 1.01, 1.49), ("clean", 1.62, 2.21)],
                [("wrong", 3.0, 5.3)],
            ]
        ),
    }
    clips["Artist C - Missing Outro"]["lines"][1]["transcription_excluded"] = True  # type: ignore[index]
    sc = score_authoritative_alignment_corpus(preds, clips)
    assert sc["zero_correction_songs"] == 1
    assert sc["matched_zero_timing_correction_songs"] == 2
    assert sc["song_perfection_tiers_by_words"]["0_publishable_auto"] == 1
    assert sc["song_perfection_tiers_by_words"]["3_5_light_supervision"] == 2
    # By connected intervention clusters: Song A = 0, Song B = 1 cluster, Song C = 1 transcript cluster
    assert sc["song_perfection_tiers_by_interventions"]["0_publishable_auto"] == 1
    assert sc["song_perfection_tiers_by_interventions"]["1_2_nearly_autonomous"] == 2
    assert sc["total_matched_timing_only_correction_words"] == 3
    assert sc["total_intervention_clusters_requiring_correction"] == 2


def test_four_ceiling_diagnostic_splits_selection_and_release_generation_gaps() -> None:
    clips = {
        "Artist X - Test": _clip(
            "Artist X - Test",
            [
                [
                    ("perfect", 1.00, 1.50),
                    ("sel_fix", 2.00, 2.50),
                    ("rel_hold", 3.00, 4.20),
                ]
            ],
        )
    }
    # Actual misses W2 onset (1.70 vs 2.00 = 300ms) and W3 release (3.40 vs 4.20 = 800ms)
    actual = {
        "Artist X - Test": _pred(
            [[("perfect", 1.02, 1.48), ("sel_fix", 1.70, 2.48), ("rel_hold", 3.02, 3.40)]]
        )
    }
    # Nano fixes W2 ("sel_fix" -> 2.01..2.49), so W2 is selection-recoverable;
    # EVERY candidate truncates W3 ("rel_hold" -> 3.45 vs 4.20), so W3 is release-only unrecoverable!
    nano = _pred([[("perfect", 1.01, 1.49), ("sel_fix", 2.01, 2.49), ("rel_hold", 3.01, 3.45)]])
    diag = compute_four_ceiling_diagnostic(
        actual,
        {"Artist X - Test": {"actual": actual["Artist X - Test"], "cohere_nano": nano}},
        clips,
    )
    c0 = diag["ceiling_0_transcript_completeness"]
    c1 = diag["ceiling_1_candidate_generation_oracle"]
    c2 = diag["ceiling_2_selection_vs_generation_gap"]
    assert c0["transcript_coverage_pct"] == 100.0
    assert c1["oracle_onsets_100ms_hits"] == 3
    assert c1["oracle_zero_edit_word_hits"] == 2
    assert c2["actual_zero_edit_word_hits"] == 1
    assert c2["selection_recoverable_zero_edit_words"] == 1
    assert c2["generation_unrecoverable_zero_edit_words"] == 1
    assert c2["unrecoverable_breakdown"]["release_only"] == 1
    assert c2["unrecoverable_breakdown"]["onset_only"] == 0

    gen_cmp = compare_internal_vs_external_generalization(diag, diag)
    assert gen_cmp["actual_onsets_100ms_domain_gap_pct"] == 0.0
