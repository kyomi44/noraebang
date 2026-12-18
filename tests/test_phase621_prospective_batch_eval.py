"""Prospective regression tests for Phase 6.2.1 three-song unseen-artist batch (#15, #16, #17)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deepcuts.config import Config
from deepcuts.models import Line, Word
from deepcuts.research_harness import (
    ReadOnlyBenchmarkGuard,
    score_authoritative_alignment_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_DIR = REPO_ROOT / "evals" / "runs" / "phase621_blind_freeze"
GOLDEN_DIR = REPO_ROOT / "evals" / "post_phase43_golden"
SUMMARY_PATH = FREEZE_DIR / "phase621_batch_3song_prospective_summary.json"

SPECS = (
    ("lottery_noises", "Alvvays - Lottery Noises", True, 33, 248),
    ("play", "james K - Play", True, 68, 375),
    ("sleep_the_clock_around", "Belle & Sebastian - Sleep the Clock Around", False, 30, 286),
)


def _project_freeze_lines(slug: str, flns: list[Line]) -> list[Line]:
    if slug == "lottery_noises":
        return list(flns) + [Line(words=[Word(text="__LRCLIB_OMITTED__", start=0.0, end=0.01)])]
    if slug == "play":
        return (
            list(flns[0:20])
            + [Line(words=list(flns[20].words) + list(flns[21].words))]
            + list(flns[22:34])
            + [Line(words=[Word(text="__LRCLIB_OMITTED__", start=0.0, end=0.01)]), flns[34]]
            + [Line(words=list(flns[35].words) + list(flns[36].words))]
            + list(flns[37:56])
            + [Line(words=list(flns[56].words) + list(flns[57].words))]
            + list(flns[58:70])
        )
    return list(flns)


def test_phase621_blind_freezes_are_cryptographically_intact() -> None:
    for slug, sname, _dl, _nl, _nw in SPECS:
        f_doc = json.loads((FREEZE_DIR / f"{slug}_blind_freeze.json").read_text(encoding="utf-8"))
        expected = f_doc["freeze_payload_sha256"]
        payload = {k: v for k, v in f_doc.items() if k != "freeze_payload_sha256"}
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        assert hashlib.sha256(canonical).hexdigest() == expected, sname
        assert f_doc["presentation_roles_supplied_to_timing"] is False
        assert len(f_doc["frozen_arms"]) == 34
        assert f_doc["pre_registered_primary_challenger_arm"] == "p621a_hardened_onsets"


def test_phase621_golden_references_are_role_free_and_intra_lane_monotone() -> None:
    for slug, sname, is_dl, exp_lines, exp_words in SPECS:
        g_doc = json.loads((GOLDEN_DIR / f"{slug}_transcribed.json").read_text(encoding="utf-8"))
        assert g_doc["song"] == sname
        assert g_doc["ear_verified"] is True
        assert g_doc["dual_lane_polyphonic"] is is_dl
        assert len(g_doc["lines"]) == exp_lines

        total_w = 0
        prev_lead_e = -1.0
        prev_back_e = -1.0
        for row in g_doc["lines"]:
            depth = 0
            for w in row["words"]:
                assert len(w) == 3, "Golden timing reference must exclude editorial role labels"
                txt, s, e = str(w[0]), float(w[1]), float(w[2])
                assert txt
                assert e > s
                if is_dl:
                    opens = txt.count("(")
                    closes = txt.count(")")
                    is_back = depth > 0 or opens > 0
                    depth = max(0, depth + opens - closes)
                    if is_back:
                        assert s >= prev_back_e - 1e-6
                        prev_back_e = e
                    else:
                        assert s >= prev_lead_e - 1e-6
                        prev_lead_e = e
                else:
                    assert s >= prev_lead_e - 1e-6
                    prev_lead_e = e
                total_w += 1
        assert total_w == exp_words


def test_phase621_prospective_batch_summary_and_promotion_verdict() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    dec = summary["prospective_promotion_decision"]
    assert summary["song_count"] == 3
    assert summary["matched_words"] == 720
    assert summary["matched_lines"] == 111
    assert dec["phase591_pooled_onsets_100ms_hits"] == 573
    assert dec["phase621a_pooled_onsets_100ms_hits"] == 576
    assert dec["phase621a_onsets_gained_vs_591"] == 3
    assert dec["phase621a_onsets_lost_vs_591"] == 0
    assert dec["anchor_free_phase621a_onsets_gained_vs_591"] == 2
    assert dec["anchor_free_phase621a_onsets_lost_vs_591"] == 0
    assert dec["promote_621a_to_production"] is True

    clips = {
        sname: json.loads((GOLDEN_DIR / f"{slug}_transcribed.json").read_text(encoding="utf-8"))
        for slug, sname, *_ in SPECS
    }
    p59_map: dict[str, list[Line]] = {}
    p621a_map: dict[str, list[Line]] = {}
    for slug, sname, *_ in SPECS:
        f_doc = json.loads((FREEZE_DIR / f"{slug}_blind_freeze.json").read_text(encoding="utf-8"))
        for arm, dst in (
            ("p59_production_review_only", p59_map),
            ("p621a_hardened_onsets", p621a_map),
        ):
            raw = f_doc["frozen_arms"][arm]
            items = raw["lines"] if isinstance(raw, dict) else raw
            dst[sname] = _project_freeze_lines(slug, [Line.model_validate(x) for x in items])

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        sc = score_authoritative_alignment_corpus(p621a_map, clips, control_preds_by_song=p59_map)
    assert sc["onsets_100ms_hits"] == 576
    assert sc["onsets_gained"] == 3
    assert sc["onsets_lost"] == 0
    assert sc["severe_onsets_created"] == 0

    cfg = Config()
    assert cfg.align.use_phase621_production_recipe is False
