"""Regression tests for the prospective sealed Phase 6.1 evaluation on LCD Soundsystem — Christmas Will Break Your Heart."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deepcuts.models import Line
from deepcuts.research_harness import (
    ReadOnlyBenchmarkGuard,
    score_authoritative_alignment_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_PATH = (
    REPO_ROOT
    / "evals"
    / "runs"
    / "phase61_blind_freeze"
    / "christmas_will_break_your_heart_blind_freeze.json"
)
EVAL_PATH = (
    REPO_ROOT
    / "evals"
    / "runs"
    / "phase61_blind_freeze"
    / "christmas_will_break_your_heart_blind_evaluation.json"
)
GOLDEN_PATH = (
    REPO_ROOT
    / "evals"
    / "post_phase43_golden"
    / "christmas_will_break_your_heart_transcribed.json"
)
EXPECTED_FREEZE_PAYLOAD_SHA256 = (
    "677ce6bc1ab6760883f7c6f5378a76ca9ec71c398dd7741cc70f4f99efd5c912"
)
EXPECTED_SCORING_MASK_SHA256 = (
    "bc0449fc330ef8eeb9a843ad0b937e5f7444a43f13956430cabd113b0037626d"
)


def test_christmas_blind_freeze_payload_is_cryptographically_intact() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    assert freeze_doc["freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    payload = {k: v for k, v in freeze_doc.items() if k != "freeze_payload_sha256"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert freeze_doc["presentation_roles_supplied_to_timing"] is False
    assert len(freeze_doc["frozen_arms"]) == 28


def test_christmas_golden_reference_is_role_free_and_strictly_monotone() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["ear_verified"] is True
    assert golden["version"] == "transcribed"
    assert golden["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert golden["dual_lane_polyphonic"] is False
    assert len(golden["lines"]) == 42

    total_words = 0
    prev_end = -1.0
    for row in golden["lines"]:
        assert not row.get("transcription_excluded")
        for w in row["words"]:
            assert len(w) == 3, "Golden timing reference must exclude editorial role labels"
            txt, s, e = str(w[0]), float(w[1]), float(w[2])
            assert txt
            assert e > s
            assert s >= prev_end - 1e-6
            prev_end = e
            total_words += 1

    assert total_words == 243


def test_christmas_prospective_28_arm_evaluation_matches_committed_ledger() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    golden_doc = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    eval_doc = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    song_key = "LCD Soundsystem - Christmas Will Break Your Heart"

    assert eval_doc["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert eval_doc["scoring_mask_sha256"] == EXPECTED_SCORING_MASK_SHA256
    assert eval_doc["lyrics_version_locked"] == "transcribed"
    assert eval_doc["presentation_roles_supplied_to_timing"] is False
    assert len(eval_doc["arm_results"]) == 28

    c_win = freeze_doc["cohere_compute_and_windowing"]
    assert c_win["selective_vs_full_p2_timestamp_diffs"] == 0
    assert c_win["full_p2_window_count"] == 5
    assert c_win["selective_p2_window_count"] == 2

    arm_lines_map: dict[str, list[Line]] = {}
    for arm_name, arm_raw in freeze_doc["frozen_arms"].items():
        raw_lines = (
            arm_raw["lines"] if isinstance(arm_raw, dict) and "lines" in arm_raw else arm_raw
        )
        arm_lines_map[arm_name] = [Line.model_validate(x) for x in raw_lines]

    with ReadOnlyBenchmarkGuard():
        for arm_name, recorded in eval_doc["arm_results"].items():
            ctrl_name = (
                "anchor_free_phase54_baseline"
                if arm_name.startswith("anchor_free_")
                else "phase54_baseline"
            )
            sc = score_authoritative_alignment_corpus(
                {song_key: arm_lines_map[arm_name]},
                {song_key: golden_doc},
                control_preds_by_song={song_key: arm_lines_map[ctrl_name]},
            )
            rec = recorded["authoritative_243w"]
            assert sc["matched_words"] == 243
            assert sc["matched_lines"] == 42
            assert sc["scoring_mask_sha256"] == EXPECTED_SCORING_MASK_SHA256
            assert sc["onsets_100ms_hits"] == rec["onsets_100ms_hits"]
            assert sc["releases_100ms_hits"] == rec["releases_100ms_hits"]
            assert sc["both_100ms_hits"] == rec["both_100ms_hits"]
            assert sc["complete_lines_onsets_100ms"] == rec["complete_lines_onsets_100ms"]
            assert sc["complete_lines_both_100ms"] == rec["complete_lines_both_100ms"]
            assert sc["onset_errors_gt_1s"] == rec["onset_errors_gt_1s"]
            assert sc["release_errors_gt_1s"] == rec["release_errors_gt_1s"]

    cold = eval_doc["arm_results"]["cold"]["authoritative_243w"]
    p54 = eval_doc["arm_results"]["phase54_baseline"]["authoritative_243w"]
    prod = eval_doc["arm_results"]["p59_production_review_only"]["authoritative_243w"]
    p60 = eval_doc["arm_results"]["phase60_plus_p59_production"]["authoritative_243w"]

    assert cold["onsets_100ms_hits"] == 204
    assert p54["onsets_100ms_hits"] == 221
    assert prod["onsets_100ms_hits"] == 236
    assert prod["both_100ms_hits"] == 223
    assert prod["onset_errors_gt_1s"] == 2
    assert p60["onsets_100ms_hits"] == 233
    assert (
        eval_doc["prospective_decision_validation"]["holding_phase60_validated_prospectively"]
        is True
    )
