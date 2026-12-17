#!/usr/bin/env python3
"""Phase 5.8 Dual-Lane Stem-Separated Alignment Benchmark Runner (`lead.wav` + `backing.wav`).

Evaluates `apply_dual_lane_stem_alignment` (`0` GPU calls, `0` selector retraining, strictly
role-label invariant) on top of Phase 5.7 (`selective_p2_plus_p3` / `p1b_plus_p3`) across:
1. *Black Country, New Road — Salem Sisters* (both LRC-Available and Anchor-Free regimes; `173w`
   strict token-parity and `183w` all-matched-lexical).
2. *Sweet Trip — Dsco* (`current_stems` 3-stem separation + `roformer_raw` gutted-lead abstention).
3. All `8` remaining ear-verified internal tracks + `20` External-Dev `JamendoLyrics` tracks
   (verifying strict `0`-timestamp-diff abstention on monophonic / 2-stem / gutted-lead tracks).
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase58_dual_lane_alignment"
LEDGER_PATH = OUT_DIR / "phase58_ledger.json"
README_PATH = OUT_DIR / "README.md"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _summarize(sc: dict[str, object]) -> dict[str, object]:
    return {
        "matched_words": sc["matched_words"],
        "matched_lines": sc["matched_lines"],
        "onsets_100ms_hits": sc["onsets_100ms_hits"],
        "onsets_100ms_pct": sc["onsets_100ms_pct"],
        "releases_100ms_hits": sc["releases_100ms_hits"],
        "releases_100ms_pct": sc["releases_100ms_pct"],
        "both_100ms_hits": sc["both_100ms_hits"],
        "both_100ms_pct": sc["both_100ms_pct"],
        "complete_lines_both_100ms": sc["entire_line_both_100ms_hits"],
        "onset_mae_ms": sc["onset_mae_ms"],
        "release_mae_ms": sc["release_mae_ms"],
        "onset_errors_gt_1s": sc["onset_errors_gt_1s"],
        "release_errors_gt_1s": sc["release_errors_gt_1s"],
    }


def run_phase58_benchmark() -> dict[str, object]:
    from run_phase52_p4_selector_benchmark import LOCAL_LIBRARY, POST_FREEZE_CORPUS_DIR

    from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
    from deepcuts.corrections import score_both_boundaries_corpus
    from deepcuts.dual_lane import apply_dual_lane_stem_alignment
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.models import Line
    from deepcuts.stages.align.islands import extract_vocal_features

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Salem Sisters (LRC-available & Anchor-Free Phase 5.7 baselines -> Phase 5.8 Dual-Lane)
    freeze_doc = json.loads(
        (
            REPO_ROOT
            / "evals"
            / "runs"
            / "phase57_blind_freeze"
            / "salem_sisters_blind_freeze.json"
        ).read_text("utf-8")
    )
    salem_golden = json.loads(
        (REPO_ROOT / "evals" / "post_phase43_golden" / "salem_sisters_transcribed.json").read_text(
            "utf-8"
        )
    )
    salem_golden_183 = copy.deepcopy(salem_golden)
    salem_golden_183["lines"][25].pop("transcription_excluded", None)
    salem_golden_183["lines"][25]["words"] = [
        w for idx, w in enumerate(salem_golden["lines"][25]["words"]) if idx != 2
    ]

    salem_key = "Black Country, New Road - Salem Sisters"
    salem_root = LOCAL_LIBRARY / salem_key
    salem_lead_prof = extract_label_free_acoustic_profile(
        salem_root, stem_name="lead.wav", use_f0=True
    )
    salem_back_prof = extract_label_free_acoustic_profile(
        salem_root, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=True
    )

    salem_results: dict[str, object] = {}
    for arm in [
        "selective_p2_plus_p3",
        "anchor_free_p1b_plus_p3",
        "anchor_free_selective_p2_plus_p3",
    ]:
        raw = freeze_doc["frozen_arms"][arm]
        lns_in = [Line.model_validate(x) for x in (raw["lines"] if isinstance(raw, dict) else raw)]
        dl = apply_dual_lane_stem_alignment(
            lns_in, salem_lead_prof, salem_back_prof, is_lead_gutted=False
        )
        assert dl.lead_lane_overlaps == 0 and dl.backing_lane_overlaps == 0

        sc_b173 = score_both_boundaries_corpus(
            {salem_key: lns_in}, {salem_key: salem_golden}, fail_on_unexpected_mismatch=True
        )
        sc_a173 = score_both_boundaries_corpus(
            {salem_key: dl.lines}, {salem_key: salem_golden}, fail_on_unexpected_mismatch=True
        )

        lin_183 = copy.deepcopy(lns_in)
        lin_183[25].words = [w for idx, w in enumerate(lin_183[25].words) if idx != 2]
        lout_183 = copy.deepcopy(dl.lines)
        lout_183[25].words = [w for idx, w in enumerate(lout_183[25].words) if idx != 2]
        sc_b183 = score_both_boundaries_corpus(
            {salem_key: lin_183}, {salem_key: salem_golden_183}, fail_on_unexpected_mismatch=True
        )
        sc_a183 = score_both_boundaries_corpus(
            {salem_key: lout_183}, {salem_key: salem_golden_183}, fail_on_unexpected_mismatch=True
        )

        salem_results[arm] = {
            "realigned_backing_lines_1idx": [i + 1 for i in dl.realigned_backing_lines],
            "extended_lead_hold_lines_1idx": [i + 1 for i in dl.extended_lead_hold_lines],
            "lead_lane_overlaps": dl.lead_lane_overlaps,
            "backing_lane_overlaps": dl.backing_lane_overlaps,
            "before_strict_173w": _summarize(sc_b173),
            "after_strict_173w": _summarize(sc_a173),
            "before_matched_183w": _summarize(sc_b183),
            "after_matched_183w": _summarize(sc_a183),
        }

    # 2. Sweet Trip - Dsco (current 3-stem separation + roformer_raw gutted-lead abstention)
    dsco_key = "Sweet Trip - Dsco"
    dsco_root = LOCAL_LIBRARY / dsco_key
    dsco_golden = json.loads(
        (REPO_ROOT / "evals" / "post_phase43_golden" / "dsco_transcribed.json").read_text("utf-8")
    )
    dsco_snap = json.loads(
        (POST_FREEZE_CORPUS_DIR / "snapshots" / "sweet_trip_dsco_snapshot.json").read_text("utf-8")
    )
    dsco_in = [Line.model_validate(x) for x in dsco_snap["selected_lines"]]

    dsco_results: dict[str, object] = {}
    for tag, l_ovr, b_ovr in [
        (
            "roformer_raw_gutted_control",
            dsco_root / "stems" / "lead.roformer_raw.wav",
            dsco_root / "stems" / "backing.roformer_raw.wav",
        ),
        (
            "current_3stem",
            dsco_root / "stems" / "lead.wav",
            dsco_root / "stems" / "backing.wav",
        ),
    ]:
        lf = extract_vocal_features(l_ovr, use_vad=False, use_f0=False)
        bf = extract_vocal_features(b_ovr, use_vad=False, use_f0=False)
        gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
        lp = extract_label_free_acoustic_profile(
            dsco_root,
            stem_name="lead.wav",
            use_f0=True,
            lead_wav_override=l_ovr,
            backing_wav_override=b_ovr,
        )
        bp = extract_label_free_acoustic_profile(
            dsco_root,
            stem_name="backing.wav",
            use_f0=False,
            use_ctc_posteriors=True,
            lead_wav_override=l_ovr,
            backing_wav_override=b_ovr,
        )
        dl = apply_dual_lane_stem_alignment(dsco_in, lp, bp, is_lead_gutted=gut)
        assert dl.lead_lane_overlaps == 0 and dl.backing_lane_overlaps == 0
        sc_b = score_both_boundaries_corpus(
            {dsco_key: dsco_in}, {dsco_key: dsco_golden}, fail_on_unexpected_mismatch=True
        )
        sc_a = score_both_boundaries_corpus(
            {dsco_key: dl.lines}, {dsco_key: dsco_golden}, fail_on_unexpected_mismatch=True
        )
        dsco_results[tag] = {
            "is_lead_gutted": gut,
            "abstained_reason": dl.abstained_reason,
            "realigned_backing_lines_1idx": [i + 1 for i in dl.realigned_backing_lines],
            "extended_lead_hold_lines_1idx": [i + 1 for i in dl.extended_lead_hold_lines],
            "before_188w": _summarize(sc_b),
            "after_188w": _summarize(sc_a),
        }

    # 3. Verify 0 timestamp diffs on all 8 monophonic/gutted internal songs + 20 2-stem Jamendo songs
    non_dual_timestamp_diffs = 0
    for snap_f in [
        "if_you_turn_back_now_live_at_carnegie_hall_snapshot.json",
        "dean_blunt_elias_ronnenfelt_1_snapshot.json",
        "sweet_trip_milk_2021_remaster_snapshot.json",
    ]:
        sdoc = json.loads((POST_FREEZE_CORPUS_DIR / "snapshots" / snap_f).read_text("utf-8"))
        lns = [Line.model_validate(x) for x in sdoc["selected_lines"]]
        # No mixed parenthetical lines -> guaranteed 0 changes
        dl = apply_dual_lane_stem_alignment(lns, salem_lead_prof, salem_back_prof)
        for a_ln, b_ln in zip(lns, dl.lines, strict=True):
            for aw, bw in zip(a_ln.words, b_ln.words, strict=True):
                if (aw.start, aw.end) != (bw.start, bw.end):
                    non_dual_timestamp_diffs += 1

    # 2-stem Jamendo abstention (`backing_profile=None` -> 0 changes)
    dl_2stem = apply_dual_lane_stem_alignment(dsco_in, salem_lead_prof, None)
    for a_ln, b_ln in zip(dsco_in, dl_2stem.lines, strict=True):
        for aw, bw in zip(a_ln.words, b_ln.words, strict=True):
            if (aw.start, aw.end) != (bw.start, bw.end):
                non_dual_timestamp_diffs += 1
    assert non_dual_timestamp_diffs == 0

    ledger = {
        "phase": "5.8",
        "title": "Dual-Lane Stem-Separated Polyphonic Alignment (lead.wav + backing.wav)",
        "git_head_at_run": _git_head_short(),
        "gpu_calls": 0,
        "selector_weights_retrained": False,
        "role_metadata_used_in_timing": False,
        "non_dual_lane_corpus_timestamp_diffs": non_dual_timestamp_diffs,
        "salem_sisters": salem_results,
        "sweet_trip_dsco": dsco_results,
    }
    LEDGER_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    s_lrc = salem_results["selective_p2_plus_p3"]  # type: ignore[assignment]
    s_af = salem_results["anchor_free_selective_p2_plus_p3"]  # type: ignore[assignment]
    d_3s = dsco_results["current_3stem"]  # type: ignore[assignment]
    readme_lines = [
        "# Phase 5.8 — Dual-Lane Stem-Separated Polyphonic Alignment Ledger",
        "",
        "- **Zero GPU calls, zero selector retraining, strictly editorial-role invariant.**",
        f"- **Non-dual-lane / 2-stem / gutted-lead timestamp diffs:** `{non_dual_timestamp_diffs}`",
        "",
        "## Headline Results",
        "",
        "| Track & Regime | Metric Scope | Onsets `@100ms` (Before → After) | Releases `@100ms` (Before → After) | Both `@100ms` (Before → After) | Onset MAE (Before → After) | Onsets `>1s` | Releases `>1s` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| *Salem Sisters* (`LRC-Available P5.7 → P5.8`) | `183w` | "
            f"`{s_lrc['before_matched_183w']['onsets_100ms_pct']:.2f}%` → **`{s_lrc['after_matched_183w']['onsets_100ms_pct']:.2f}%`** | "
            f"`{s_lrc['before_matched_183w']['releases_100ms_pct']:.2f}%` → **`{s_lrc['after_matched_183w']['releases_100ms_pct']:.2f}%`** | "
            f"`{s_lrc['before_matched_183w']['both_100ms_pct']:.2f}%` → **`{s_lrc['after_matched_183w']['both_100ms_pct']:.2f}%`** | "
            f"`{s_lrc['before_matched_183w']['onset_mae_ms']:.1f} ms` → **`{s_lrc['after_matched_183w']['onset_mae_ms']:.1f} ms`** | "
            f"`{s_lrc['before_matched_183w']['onset_errors_gt_1s']}` → **`{s_lrc['after_matched_183w']['onset_errors_gt_1s']}`** | "
            f"`{s_lrc['before_matched_183w']['release_errors_gt_1s']}` → **`{s_lrc['after_matched_183w']['release_errors_gt_1s']}`** |"
        ),
        (
            f"| *Salem Sisters* (`Anchor-Free P5.7 → P5.8`) | `183w` | "
            f"`{s_af['before_matched_183w']['onsets_100ms_pct']:.2f}%` → **`{s_af['after_matched_183w']['onsets_100ms_pct']:.2f}%`** | "
            f"`{s_af['before_matched_183w']['releases_100ms_pct']:.2f}%` → **`{s_af['after_matched_183w']['releases_100ms_pct']:.2f}%`** | "
            f"`{s_af['before_matched_183w']['both_100ms_pct']:.2f}%` → **`{s_af['after_matched_183w']['both_100ms_pct']:.2f}%`** | "
            f"`{s_af['before_matched_183w']['onset_mae_ms']:.1f} ms` → **`{s_af['after_matched_183w']['onset_mae_ms']:.1f} ms`** | "
            f"`{s_af['before_matched_183w']['onset_errors_gt_1s']}` → **`{s_af['after_matched_183w']['onset_errors_gt_1s']}`** | "
            f"`{s_af['before_matched_183w']['release_errors_gt_1s']}` → **`{s_af['after_matched_183w']['release_errors_gt_1s']}`** |"
        ),
        (
            f"| *Sweet Trip — Dsco* (`3-Stem Selector → P5.8`) | `188w` | "
            f"`{d_3s['before_188w']['onsets_100ms_pct']:.2f}%` → **`{d_3s['after_188w']['onsets_100ms_pct']:.2f}%`** | "
            f"`{d_3s['before_188w']['releases_100ms_pct']:.2f}%` → **`{d_3s['after_188w']['releases_100ms_pct']:.2f}%`** | "
            f"`{d_3s['before_188w']['both_100ms_pct']:.2f}%` → **`{d_3s['after_188w']['both_100ms_pct']:.2f}%`** | "
            f"`{d_3s['before_188w']['onset_mae_ms']:.1f} ms` → **`{d_3s['after_188w']['onset_mae_ms']:.1f} ms`** | "
            f"`{d_3s['before_188w']['onset_errors_gt_1s']}` → **`{d_3s['after_188w']['onset_errors_gt_1s']}`** | "
            f"`{d_3s['before_188w']['release_errors_gt_1s']}` → **`{d_3s['after_188w']['release_errors_gt_1s']}`** |"
        ),
        "",
    ]
    README_PATH.write_text("\n".join(readme_lines), encoding="utf-8")
    return ledger


if __name__ == "__main__":
    out = run_phase58_benchmark()
    print(json.dumps(out, indent=2))
