"""Regression tests for the prospective sealed Phase 5.7 evaluation on Salem Sisters."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from deepcuts.corrections import score_both_boundaries_corpus
from deepcuts.models import Line, Word

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase57_blind_freeze" / "salem_sisters_blind_freeze.json"
)
EVAL_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase57_blind_freeze" / "salem_sisters_blind_evaluation.json"
)
GOLDEN_PATH = REPO_ROOT / "evals" / "post_phase43_golden" / "salem_sisters_transcribed.json"
EXPECTED_FREEZE_PAYLOAD_SHA256 = "a96a9c8dcc0eac9aa9081757bc867bc9d39f5dd304634f1de494c5175b7bb73b"


def test_salem_sisters_blind_freeze_payload_is_cryptographically_intact() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    assert freeze_doc["freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    payload = {k: v for k, v in freeze_doc.items() if k != "freeze_payload_sha256"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert freeze_doc["presentation_roles_supplied_to_timing"] is False
    assert len(freeze_doc["frozen_arms"]) == 16


def test_dual_lane_polyphonic_line_bounds_and_golden_intra_lane_monotonicity() -> None:
    ln = Line(
        words=[
            Word(text="In", start=51.54, end=52.02),
            Word(text="a", start=52.04, end=52.16),
            Word(text="tree", start=52.34, end=54.54),
            Word(text="(it's", start=53.34, end=53.64),
        ]
    )
    assert ln.start == 51.54
    assert ln.end == 54.54

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["ear_verified"] is True
    assert golden["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert len(golden["lines"]) == 29

    total_words = 0
    prev_lead_end = -1.0
    prev_back_end = -1.0
    poly_holds = 0
    for row in golden["lines"]:
        ws = row["words"]
        depth = 0
        for wi, w in enumerate(ws):
            txt, s, e = str(w[0]), float(w[1]), float(w[2])
            assert len(w) == 3, "Golden timing reference must exclude editorial role labels"
            assert e > s
            opens = txt.count("(")
            closes = txt.count(")")
            is_back = depth > 0 or opens > 0
            depth = max(0, depth + opens - closes)
            if is_back:
                assert s >= prev_back_end - 1e-6
                prev_back_end = e
            else:
                assert s >= prev_lead_end - 1e-6
                prev_lead_end = e
            if wi + 1 < len(ws) and e > float(ws[wi + 1][1]) + 1e-4:
                poly_holds += 1
            total_words += 1

    assert total_words == 184
    assert poly_holds == 8


def test_salem_sisters_prospective_16_arm_evaluation_matches_committed_ledger() -> None:
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    golden_doc = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    eval_doc = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    song_key = "Black Country, New Road - Salem Sisters"

    assert eval_doc["blind_freeze_payload_sha256"] == EXPECTED_FREEZE_PAYLOAD_SHA256
    assert len(eval_doc["arm_results"]) == 16

    # Selective P2 vs Full P2 zero-timestamp-diff parity in both regimes
    assert freeze_doc["cohere_compute_and_windowing"]["selective_vs_full_p2_timestamp_diffs"] == 0
    assert freeze_doc["cohere_compute_and_windowing"]["selective_p2_rerun_audio_s"] == 0.0
    assert (
        freeze_doc["anchor_free_compute_and_windowing"]["selective_vs_full_p2_timestamp_diffs"] == 0
    )
    assert (
        freeze_doc["anchor_free_compute_and_windowing"]["selective_p2_rerun_audio_s"]
        < freeze_doc["anchor_free_compute_and_windowing"]["full_p2_rerun_audio_s"]
    )

    golden_doc_183 = copy.deepcopy(golden_doc)
    golden_doc_183["lines"][25].pop("transcription_excluded", None)
    golden_doc_183["lines"][25]["words"] = [
        w for idx, w in enumerate(golden_doc["lines"][25]["words"]) if idx != 2
    ]

    for arm_name, recorded in eval_doc["arm_results"].items():
        arm_raw = freeze_doc["frozen_arms"][arm_name]
        raw_lines = (
            arm_raw["lines"] if isinstance(arm_raw, dict) and "lines" in arm_raw else arm_raw
        )
        lns = [Line.model_validate(x) for x in raw_lines]

        sc_strict = score_both_boundaries_corpus(
            {song_key: lns},
            {song_key: golden_doc},
            fail_on_unexpected_mismatch=True,
        )
        assert sc_strict["matched_words"] == 173
        assert sc_strict["transcription_excluded_lines"] == 1
        assert sc_strict["onsets_100ms_hits"] == recorded["strict_173w"]["onsets_100ms_hits"]
        assert sc_strict["releases_100ms_hits"] == recorded["strict_173w"]["releases_100ms_hits"]
        assert sc_strict["both_100ms_hits"] == recorded["strict_173w"]["both_100ms_hits"]
        assert sc_strict["onset_errors_gt_1s"] == recorded["strict_173w"]["onset_errors_gt_1s"]

        lns_183 = copy.deepcopy(lns)
        lns_183[25].words = [w for idx, w in enumerate(lns_183[25].words) if idx != 2]
        sc_183 = score_both_boundaries_corpus(
            {song_key: lns_183},
            {song_key: golden_doc_183},
            fail_on_unexpected_mismatch=True,
        )
        assert sc_183["matched_words"] == 183
        assert sc_183["onsets_100ms_hits"] == recorded["matched_183w"]["onsets_100ms_hits"]
        assert sc_183["onset_errors_gt_1s"] == recorded["matched_183w"]["onset_errors_gt_1s"]

    # Anchor-free Phase 5.7 rescue verification
    af54 = eval_doc["arm_results"]["anchor_free_phase54_baseline"]["strict_173w"]
    af_sp2 = eval_doc["arm_results"]["anchor_free_selective_p2_plus_p3"]["strict_173w"]
    assert af_sp2["onsets_100ms_hits"] - af54["onsets_100ms_hits"] == 27
    assert af54["onset_errors_gt_1s"] == 47
    assert af_sp2["onset_errors_gt_1s"] == 11
    assert (
        eval_doc["arm_results"]["anchor_free_selective_p2_plus_p3"][
            "vs_phase54_and_polyphony_183w"
        ]["new_onset_gt_1s"]
        == 0
    )
