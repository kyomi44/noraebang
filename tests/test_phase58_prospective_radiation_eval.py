"""Regression tests for the prospective sealed Phase 5.8 evaluation on LUCY — Radiation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deepcuts.corrections import score_both_boundaries_corpus
from deepcuts.models import Line

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_PATH = REPO_ROOT / "evals" / "runs" / "phase58_blind_freeze" / "radiation_blind_freeze.json"
EVAL_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase58_blind_freeze" / "radiation_blind_evaluation.json"
)
GOLDEN_PATH = REPO_ROOT / "evals" / "post_phase43_golden" / "radiation_transcribed.json"
EXPECTED_FREEZE_PAYLOAD_SHA256 = "d8a8d2d37dde04579a4c151d8bfd9a60b3c17d86b8e0803042e2ccd4650c82e4"


def test_radiation_blind_freeze_payload_is_cryptographically_intact() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    assert freeze_doc["freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    payload = {k: v for k, v in freeze_doc.items() if k != "freeze_payload_sha256"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert freeze_doc["presentation_roles_supplied_to_timing"] is False
    assert len(freeze_doc["frozen_arms"]) == 20


def test_radiation_golden_reference_is_role_free_and_strictly_monotone() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["ear_verified"] is True
    assert golden["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert golden["dual_lane_polyphonic"] is False
    assert len(golden["lines"]) == 27

    total_words = 0
    prev_end = -1.0
    for row in golden["lines"]:
        for w in row["words"]:
            assert len(w) == 3, "Golden timing reference must exclude editorial role labels"
            txt, s, e = str(w[0]), float(w[1]), float(w[2])
            assert txt
            assert e > s
            assert s >= prev_end - 1e-6
            prev_end = e
            total_words += 1

    assert total_words == 154


def test_radiation_prospective_20_arm_evaluation_matches_committed_ledger() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    golden_doc = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    eval_doc = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    song_key = "LUCY (Cooper B. Handy) - Radiation"

    assert eval_doc["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert eval_doc["presentation_roles_supplied_to_timing"] is False
    assert len(eval_doc["arm_results"]) == 20

    # Selective P2 zero-diff compute savings in both LRC and anchor-free regimes
    assert freeze_doc["cohere_compute_and_windowing"]["selective_vs_full_p2_timestamp_diffs"] == 0
    assert freeze_doc["cohere_compute_and_windowing"]["selective_p2_rerun_audio_s"] == 0.0
    assert (
        freeze_doc["anchor_free_compute_and_windowing"]["selective_vs_full_p2_timestamp_diffs"] == 0
    )
    assert freeze_doc["anchor_free_compute_and_windowing"]["selective_p2_rerun_audio_s"] == 0.0

    # Phase 5.8 dual-lane monophonic non-regression (0 timestamp diffs across all 154 words)
    assert eval_doc["phase58_dual_lane_word_diffs_vs_phase57"] == {
        "lrc_p1b": 0,
        "lrc_selective_p2": 0,
        "anchor_free_p1b": 0,
        "anchor_free_selective_p2": 0,
    }

    for arm_name, recorded in eval_doc["arm_results"].items():
        arm_raw = freeze_doc["frozen_arms"][arm_name]
        raw_lines = (
            arm_raw["lines"] if isinstance(arm_raw, dict) and "lines" in arm_raw else arm_raw
        )
        lns = [Line.model_validate(x) for x in raw_lines]

        sc = score_both_boundaries_corpus(
            {song_key: lns},
            {song_key: golden_doc},
            fail_on_unexpected_mismatch=True,
        )
        rec = recorded["strict_154w"]
        assert sc["matched_words"] == 154
        assert sc["transcription_excluded_lines"] == 0
        assert sc["onsets_100ms_hits"] == rec["onsets_100ms_hits"]
        assert sc["releases_100ms_hits"] == rec["releases_100ms_hits"]
        assert sc["both_100ms_hits"] == rec["both_100ms_hits"]
        assert sc["entire_line_onsets_100ms_hits"] == rec["entire_line_onsets_100ms_hits"]
        assert sc["entire_line_both_100ms_hits"] == rec["entire_line_both_100ms_hits"]
        assert sc["onset_errors_gt_1s"] == rec["onset_errors_gt_1s"]
        assert sc["release_errors_gt_1s"] == rec["release_errors_gt_1s"]

    # Selector generalization over both cold and anchored base aligners (+13 onsets, +18 both)
    cold = eval_doc["arm_results"]["cold"]["strict_154w"]
    anchored = eval_doc["arm_results"]["anchored"]["strict_154w"]
    prod = eval_doc["arm_results"]["selective_p2_plus_p3_plus_p58_dual_lane"]["strict_154w"]
    nano = eval_doc["arm_results"]["cohere_nano_10ms_raw"]["strict_154w"]

    assert cold["onsets_100ms_hits"] == 122
    assert anchored["onsets_100ms_hits"] == 122
    assert prod["onsets_100ms_hits"] == 135
    assert prod["both_100ms_hits"] == 128
    assert nano["onset_errors_gt_1s"] == 0
