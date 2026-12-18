"""Regression tests for Fine — Losing Tennessee and the Phase 6.1 3-song prospective batch."""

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
    REPO_ROOT / "evals" / "runs" / "phase61_blind_freeze" / "losing_tennessee_blind_freeze.json"
)
EVAL_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase61_blind_freeze" / "losing_tennessee_blind_evaluation.json"
)
BATCH_PATH = (
    REPO_ROOT
    / "evals"
    / "runs"
    / "phase61_blind_freeze"
    / "phase61_batch_3song_prospective_summary.json"
)
GOLDEN_PATH = REPO_ROOT / "evals" / "post_phase43_golden" / "losing_tennessee_transcribed.json"
EXPECTED_FREEZE_PAYLOAD_SHA256 = "21be1b0511acdd82c3e5460c167c102a1ba1ef556ede3feb45cd97827143d3e2"
EXPECTED_SCORING_MASK_SHA256 = "1b8aed69da0feb9b3c794600d8dbde6159480dfd1cb613355064c4fc3e4aae0f"
EXPECTED_BATCH_MASK_SHA256 = "3713085b4251d7d143745894e0590aad7eec18d3cc604b2e5619d78be4d75ba9"


def test_losing_tennessee_blind_freeze_payload_is_cryptographically_intact() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    assert freeze_doc["freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    payload = {k: v for k, v in freeze_doc.items() if k != "freeze_payload_sha256"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert freeze_doc["presentation_roles_supplied_to_timing"] is False
    assert len(freeze_doc["frozen_arms"]) == 28


def test_losing_tennessee_golden_reference_is_role_free_and_strictly_monotone() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["ear_verified"] is True
    assert golden["version"] == "transcribed"
    assert golden["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert golden["dual_lane_polyphonic"] is False
    assert len(golden["lines"]) == 51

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

    assert total_words == 244


def test_losing_tennessee_prospective_28_arm_evaluation_matches_committed_ledger() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    golden_doc = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    eval_doc = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    song_key = "Fine - Losing Tennessee"

    assert eval_doc["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert eval_doc["scoring_mask_sha256"] == EXPECTED_SCORING_MASK_SHA256
    assert eval_doc["lyrics_version_locked"] == "transcribed"
    assert eval_doc["presentation_roles_supplied_to_timing"] is False
    assert len(eval_doc["arm_results"]) == 28

    c_win = freeze_doc["cohere_compute_and_windowing"]
    assert c_win["selective_vs_full_p2_timestamp_diffs"] == 0
    assert c_win["full_p2_window_count"] == 6
    assert c_win["selective_p2_window_count"] == 0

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
            rec = recorded["authoritative_244w"]
            assert sc["matched_words"] == 244
            assert sc["matched_lines"] == 51
            assert sc["scoring_mask_sha256"] == EXPECTED_SCORING_MASK_SHA256
            assert sc["onsets_100ms_hits"] == rec["onsets_100ms_hits"]
            assert sc["releases_100ms_hits"] == rec["releases_100ms_hits"]
            assert sc["both_100ms_hits"] == rec["both_100ms_hits"]
            assert sc["complete_lines_onsets_100ms"] == rec["complete_lines_onsets_100ms"]
            assert sc["complete_lines_both_100ms"] == rec["complete_lines_both_100ms"]
            assert sc["onset_errors_gt_1s"] == rec["onset_errors_gt_1s"]
            assert sc["release_errors_gt_1s"] == rec["release_errors_gt_1s"]


def test_phase61_pooled_3song_prospective_batch_ledger() -> None:
    batch_doc = json.loads(BATCH_PATH.read_text(encoding="utf-8"))
    assert batch_doc["song_count"] == 3
    assert batch_doc["matched_lines"] == 126
    assert batch_doc["matched_words"] == 703
    assert batch_doc["scoring_mask_sha256"] == EXPECTED_BATCH_MASK_SHA256

    sel_comp = batch_doc["selective_p2_batch_compute"]
    assert sel_comp["full_p2_window_count"] == 18
    assert sel_comp["selective_p2_window_count"] == 4
    assert sel_comp["selective_vs_full_p2_timestamp_diffs"] == 0

    prod = batch_doc["pooled_arm_results"]["p59_production_review_only"]["authoritative_703w"]
    p60 = batch_doc["pooled_arm_results"]["phase60_plus_p59_production"]["authoritative_703w"]
    cold = batch_doc["pooled_arm_results"]["cold"]["authoritative_703w"]
    assert cold["onsets_100ms_hits"] == 596
    assert prod["onsets_100ms_hits"] == 649
    assert prod["both_100ms_hits"] == 613
    assert prod["complete_lines_both_100ms"] == 99
    assert prod["onset_errors_gt_1s"] == 6
    assert p60["onsets_100ms_hits"] == 645
    assert p60["onset_errors_gt_1s"] == 7
    assert (
        batch_doc["prospective_promotion_decision"]["holding_phase60_validated_prospectively"]
        is True
    )
