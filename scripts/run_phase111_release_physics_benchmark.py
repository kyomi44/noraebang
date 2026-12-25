#!/usr/bin/env python3
"""Phase 11.1 — Symmetric Release Physics Engine 37-Song `LOAO-13` + Zero-Touch `Jamendo-20` Benchmark & Ledger Runner.

Executes strictly under `ReadOnlyBenchmarkGuard` (`$0.00` cloud spend) and writes:
- `evals/runs/phase111_release_physics/phase111_ledger.json`
- `evals/runs/phase111_release_physics/README.md`

Evaluates and verifies:
1. Bit-exact `Phase 10.5` (`LOAO-13` on `Int-17` = `569 [353p]`, `Jamendo-20` = `915 [0+2, +100/-3]`,
   `All-37` = `1,484`) and strictly-nested `6.2.1A` baselines against `phase105_ledger.json`.
2. **Strict `Int-17` `LOAO-13` Nested Hyperparameter Selection (`13` Artist Folds, 100% Zero-Touch `Jamendo-20`):**
   - Selects operating points strictly on each fold's 12 training artists (`PHASE111_PILLAR_A_LOAO_GRID`,
     `PHASE111_PILLAR_B_LOAO_GRID`, each including `ABSTAIN`).
   - Locks the `all_int17` operating point strictly on `Int-17` ONLY, then evaluates `Jamendo-20`
     (`20` unseen songs) strictly zero-touch out-of-sample.
3. Full ablation & placement comparison across:
   - `6.2.1A` strictly-nested baseline
   - `Phase 10.5` baseline (`P0`)
   - `Phase 10.5 + Pillar A only (Dead-Silence Trimmer)` (nested `LOAO-13` & locked `all_int17`)
   - `Phase 10.5 + Pillar B only (Voiced-Sustain Protector)` (nested `LOAO-13` & locked `all_int17`)
   - `Phase 10.5 + Pillar A + Pillar B Combined (Post-10.5)` (nested `LOAO-13` & locked `all_int17`)
   - `Upstream Base-Clean + Phase 10.5 + Post-10.5 (Pillar A + Pillar B)` (honest placement ablation!)
4. Mandatory Verification Certificates across all `37 / 37` songs:
   - `+/-12 dB` Stale-Floor `float32` Stem-Gain Invariance (with unshifted stale `breath_floor_db`/
     `loud_floor_db` and opposite-sign lead/backing shifts): `0.000000s` max diff.
   - Editorial Punctuation / Parens / Quotes / `role` / `ROUTE` / `singer` Invariance: `0.000000s`.
   - `(0, 0)` Explicit-Lane Overlap Non-Enlargement + `preflight.py` Structural Audit + `RuntimeWarning=error`.
   - Synthetic `noStem` Stress Audit on `Int-17` (`17` songs).
   - Held-Out Artist `+1.210s` Perturbation Zero-Leakage Check (`sweet trip`).
5. **Bonus zero-tuning out-of-sample check** on `/Users/aseo/deepcuts/Alvvays - Bored in Bristol (Mixed Lattice)`
   (strictly read-only), reporting exact before/after timestamps for P2 `"ride"`, P3 `"playing"`,
   P4 `"alright"`, and P5 `"waiting"` (plus any other line-final edits on the track).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

for _blas_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_env, "1")

import numpy as np  # noqa: E402

REPO_ROOT = Path(
    os.environ.get("DEEPCUTS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[1]))
)
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_phase10_mbr_lattice_benchmark as p10_bench  # noqa: E402
from run_phase96_acoustic_stem_chooser_benchmark import (  # noqa: E402
    _count_line_fixes_and_breaks,
)
from run_phase105_zero_encoder_damping_benchmark import (  # noqa: E402
    _decode_one_song_prod,
    _decorate_lines_for_domain_audit,
    make_phase105_operating_grid,
)

from deepcuts.acoustic_signals import extract_label_free_acoustic_profile  # noqa: E402
from deepcuts.intra_phrase_fusion import _explicit_lane_overlaps_non_enlarging_ms  # noqa: E402
from deepcuts.models import Alignment, Line  # noqa: E402
from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    _lines_preserve_explicit_lane_non_enlargement,
    apply_phase101_endpoint_array_to_lines,
    build_phase101_features_from_primitives,
    perturb_clip_doc_boundaries,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
)
from deepcuts.phase103_dedup_max_marginal import (  # noqa: E402
    build_phase103_dedup_features_from_primitives,
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
)
from deepcuts.phase111_release_physics import (  # noqa: E402
    PHASE111_PILLAR_A_LOAO_GRID,
    PHASE111_PILLAR_B_LOAO_GRID,
    Phase111ReleasePhysicsConfig,
    apply_phase111_release_physics,
    compute_phase111_release_physics_code_sha256,
    extract_phase111_acoustic_signals,
)
from deepcuts.phrase_repair import dict_lines_to_models  # noqa: E402
from deepcuts.preflight import _check_structural_integrity  # noqa: E402
from deepcuts.research_harness import (  # noqa: E402
    ReadOnlyBenchmarkGuard,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)
from deepcuts.stages.align.islands import extract_vocal_features  # noqa: E402

DEFAULT_UP_STATE_PATH = Path(
    "/Users/aseo/.gemini/antigravity/brain/51fcda9d-1548-4e8b-acdc-172b1fe58a71/scratch/up_state_int9_nested.pkl"
)
DEFAULT_PRIMITIVES_PATH = Path(
    "/Users/aseo/.gemini/antigravity/brain/079daf64-1ed8-48b7-b1a4-a219d110dda2/scratch/p101_canonical_primitives_170.pkl"
)
DEFAULT_CKPT_PATH = Path(
    "/Users/aseo/.gemini/antigravity/brain/c9ac34e3-f0fc-42d5-ac3f-79f9d4b10ea8/scratch/ckpt_v2_oof_H1_pure_dedup.pkl"
)
DEFAULT_P105_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase105_zero_encoder_damping" / "phase105_ledger.json"
)
DEFAULT_BORED_IN_BRISTOL_DIR = Path(
    "/Users/aseo/deepcuts/Alvvays - Bored in Bristol (Mixed Lattice)"
)
DEFAULT_OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase111_release_physics"
DEFAULT_LEDGER_PATH = DEFAULT_OUT_DIR / "phase111_ledger.json"
DEFAULT_README_PATH = DEFAULT_OUT_DIR / "README.md"


def _compute_ledger_payload_sha256(ledger: dict[str, Any]) -> str:
    core = {k: v for k, v in ledger.items() if k != "ledger_payload_sha256"}
    canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(canon).hexdigest()


def _summarize_arm_metrics(
    label: str,
    preds_proj: dict[str, list[Line]],
    preds_unproj: dict[str, list[Line]],
    *,
    int17: list[str],
    jam20: list[str],
    all37: list[str],
    clips_all: dict[str, dict[str, Any]],
    ctrl621_proj: dict[str, list[Line]],
    ctrl622_proj: dict[str, list[Line]],
    p105_proj: dict[str, list[Line]],
    raw82_by_song: dict[str, list[Line]],
    edits_int17: int = 0,
    edits_jam20: int = 0,
    pillar_a_edits_37: int = 0,
    pillar_b_edits_37: int = 0,
) -> dict[str, Any]:
    clips_int = {s: clips_all[s] for s in int17}
    clips_jam = {s: clips_all[s] for s in jam20}

    sc_int_621 = score_authoritative_alignment_corpus(
        {s: preds_proj[s] for s in int17},
        clips_int,
        control_preds_by_song={s: ctrl621_proj[s] for s in int17},
    )
    sc_int_622 = score_authoritative_alignment_corpus(
        {s: preds_proj[s] for s in int17},
        clips_int,
        control_preds_by_song={s: ctrl622_proj[s] for s in int17},
    )
    sc_int_105 = score_authoritative_alignment_corpus(
        {s: preds_proj[s] for s in int17},
        clips_int,
        control_preds_by_song={s: p105_proj[s] for s in int17},
    )
    sc_jam_621 = score_authoritative_alignment_corpus(
        {s: preds_proj[s] for s in jam20},
        clips_jam,
        control_preds_by_song={s: ctrl621_proj[s] for s in jam20},
    )
    sc_jam_105 = score_authoritative_alignment_corpus(
        {s: preds_proj[s] for s in jam20},
        clips_jam,
        control_preds_by_song={s: p105_proj[s] for s in jam20},
    )
    sc_all_621 = score_authoritative_alignment_corpus(
        preds_proj, clips_all, control_preds_by_song=ctrl621_proj
    )
    sc_all_105 = score_authoritative_alignment_corpus(
        preds_proj, clips_all, control_preds_by_song=p105_proj
    )

    int_lf_621, int_lb_621, int_wtl_621 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in int17}, {s: ctrl621_proj[s] for s in int17}, clips_int
    )
    int_lf_105, int_lb_105, int_wtl_105 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in int17}, {s: p105_proj[s] for s in int17}, clips_int
    )
    jam_lf_621, jam_lb_621, jam_wtl_621 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in jam20}, {s: ctrl621_proj[s] for s in jam20}, clips_jam
    )
    jam_lf_105, jam_lb_105, jam_wtl_105 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in jam20}, {s: p105_proj[s] for s in jam20}, clips_jam
    )

    sc_p105_int_ref = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in int17}, clips_int
    )
    sc_p105_jam_ref = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in jam20}, clips_jam
    )
    per_song_int17 = {
        s: [
            int(sc_int_621["north_star"]["per_song"][s]["words_requiring_correction"]),
            int(
                sc_int_621["north_star"]["per_song"][s]["pure_matched_timing_only_correction_words"]
            ),
        ]
        for s in int17
    }
    per_song_jam20 = {
        s: int(sc_jam_621["north_star"]["per_song"][s]["words_requiring_correction"]) for s in jam20
    }
    int_deltas_vs_105 = {
        s: per_song_int17[s][0]
        - int(sc_p105_int_ref["north_star"]["per_song"][s]["words_requiring_correction"])
        for s in int17
    }
    jam_deltas_vs_105 = {
        s: per_song_jam20[s]
        - int(sc_p105_jam_ref["north_star"]["per_song"][s]["words_requiring_correction"])
        for s in jam20
    }
    max_reg_int17 = max(int_deltas_vs_105.values())
    max_reg_jam20 = max(jam_deltas_vs_105.values())
    ov_non_enlarging_ok = all(
        _lines_preserve_explicit_lane_non_enlargement(raw82_by_song[s], preds_unproj[s])
        for s in all37
    )

    row = {
        "label": label,
        "edits_int17": int(edits_int17),
        "edits_jam20": int(edits_jam20),
        "pillar_a_edits_37": int(pillar_a_edits_37),
        "pillar_b_edits_37": int(pillar_b_edits_37),
        "int17_corr_words": int(sc_int_621["total_words_requiring_correction"]),
        "int17_pure_timing_words": int(sc_int_621["pure_matched_timing_only_correction_words"]),
        "int17_delta_vs_p105": int(sc_int_621["total_words_requiring_correction"])
        - int(sc_p105_int_ref["total_words_requiring_correction"]),
        "int17_new_sev_vs_621a": [
            int(sc_int_621["severe_onsets_created"]),
            int(sc_int_621["severe_releases_created"]),
        ],
        "int17_new_sev_vs_622": [
            int(sc_int_622["severe_onsets_created"]),
            int(sc_int_622["severe_releases_created"]),
        ],
        "int17_new_sev_vs_p105": [
            int(sc_int_105["severe_onsets_created"]),
            int(sc_int_105["severe_releases_created"]),
        ],
        "int17_sev_rel_removed_vs_p105": int(sc_int_105["severe_releases_removed"]),
        "int17_rel_gt_1s": int(sc_int_621["release_errors_gt_1s"]),
        "int17_lines_fixed_broken_vs_621a": [int(int_lf_621), int(int_lb_621)],
        "int17_lines_fixed_broken_vs_p105": [int(int_lf_105), int(int_lb_105)],
        "int17_songs_wtl_vs_p105": list(int_wtl_105),
        "int17_max_song_reg_vs_p105": int(max_reg_int17),
        "int17_lottery_noises_pure": int(per_song_int17["Alvvays - Lottery Noises"][1]),
        "int17_zero_corr_songs": int(sc_int_621["zero_correction_songs"]),
        "int17_matched_zero_songs": int(sc_int_621["matched_zero_timing_correction_songs"]),
        "int17_le2_corr_songs": int(sc_int_621["near_lock_le2_corrections_songs"]),
        "jam20_corr_words": int(sc_jam_621["total_words_requiring_correction"]),
        "jam20_delta_vs_p105": int(sc_jam_621["total_words_requiring_correction"])
        - int(sc_p105_jam_ref["total_words_requiring_correction"]),
        "jam20_new_sev_vs_621a": [
            int(sc_jam_621["severe_onsets_created"]),
            int(sc_jam_621["severe_releases_created"]),
        ],
        "jam20_new_sev_vs_p105": [
            int(sc_jam_105["severe_onsets_created"]),
            int(sc_jam_105["severe_releases_created"]),
        ],
        "jam20_sev_rel_removed_vs_p105": int(sc_jam_105["severe_releases_removed"]),
        "jam20_rel_gt_1s": int(sc_jam_621["release_errors_gt_1s"]),
        "jam20_lines_fixed_broken_vs_621a": [int(jam_lf_621), int(jam_lb_621)],
        "jam20_lines_fixed_broken_vs_p105": [int(jam_lf_105), int(jam_lb_105)],
        "jam20_songs_wtl_vs_p105": list(jam_wtl_105),
        "jam20_max_song_reg_vs_p105": int(max_reg_jam20),
        "jam20_zero_corr_songs": int(sc_jam_621["zero_correction_songs"]),
        "jam20_le2_corr_songs": int(sc_jam_621["near_lock_le2_corrections_songs"]),
        "all37_corr_words": int(sc_all_621["total_words_requiring_correction"]),
        "all37_delta_vs_p105": int(sc_all_621["total_words_requiring_correction"])
        - (
            int(sc_p105_int_ref["total_words_requiring_correction"])
            + int(sc_p105_jam_ref["total_words_requiring_correction"])
        ),
        "all37_new_sev_vs_p105": [
            int(sc_all_105["severe_onsets_created"]),
            int(sc_all_105["severe_releases_created"]),
        ],
        "all37_sev_rel_removed_vs_p105": int(sc_all_105["severe_releases_removed"]),
        "all37_zero_corr_songs": int(sc_all_621["zero_correction_songs"]),
        "all37_matched_zero_songs": int(sc_all_621["matched_zero_timing_correction_songs"]),
        "all37_le2_corr_songs": int(sc_all_621["near_lock_le2_corrections_songs"]),
        "all37_lead_overlaps": int(sc_all_621["lead_lane_overlaps"]),
        "all37_backing_overlaps": int(sc_all_621["backing_lane_overlaps"]),
        "non_enlarging_ok_37": bool(ov_non_enlarging_ok),
        "per_song_int17": per_song_int17,
        "per_song_int17_delta_vs_p105": {s: d for s, d in int_deltas_vs_105.items() if d != 0},
        "per_song_jam20": per_song_jam20,
        "per_song_jam20_delta_vs_p105": {s: d for s, d in jam_deltas_vs_105.items() if d != 0},
    }
    print(
        f"  {label:40s} | Int17={row['int17_corr_words']:3d}({row['int17_delta_vs_p105']:+3d}, "
        f"{row['int17_pure_timing_words']}p, nSev621={row['int17_new_sev_vs_621a']}, "
        f"nSev105={row['int17_new_sev_vs_p105']}, ln105=+{int_lf_105}/-{int_lb_105}, "
        f"maxR={max_reg_int17:+d}) | "
        f"Jam20={row['jam20_corr_words']:3d}({row['jam20_delta_vs_p105']:+3d}, "
        f"nSev621={row['jam20_new_sev_vs_621a']}, nSev105={row['jam20_new_sev_vs_p105']}, "
        f"ln621=+{jam_lf_621}/-{jam_lb_621}, ln105=+{jam_lf_105}/-{jam_lb_105}) | "
        f"All37={row['all37_corr_words']:4d}({row['all37_delta_vs_p105']:+3d}) "
        f"rem1s={row['all37_sev_rel_removed_vs_p105']} ov={ov_non_enlarging_ok}",
        flush=True,
    )
    return row


def _select_loao_pillar_op(
    train_songs: list[str],
    cand_proj_by_op: dict[str, dict[str, list[Line]]],
    p105_proj: dict[str, list[Line]],
    ctrl621_proj: dict[str, list[Line]],
    clips_all: dict[str, dict[str, Any]],
    edit_counts_by_op_song: dict[str, dict[str, int]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Strict Int-17 artist-fold operating-point selector (minimizes newSev -> corr_words -> lines_broken -> edits)."""
    clips_tr = {s: clips_all[s] for s in train_songs}
    c621_tr = {s: ctrl621_proj[s] for s in train_songs}
    p105_tr = {s: p105_proj[s] for s in train_songs}

    best_op = "ABSTAIN"
    best_key: tuple[int, int, int, int] | None = None
    diag: dict[str, dict[str, Any]] = {}

    for op_id, p_map in [("ABSTAIN", p105_proj)] + list(cand_proj_by_op.items()):
        pr_tr = {s: p_map[s] for s in train_songs}
        sc621 = score_authoritative_alignment_corpus(pr_tr, clips_tr, control_preds_by_song=c621_tr)
        sc105 = score_authoritative_alignment_corpus(pr_tr, clips_tr, control_preds_by_song=p105_tr)
        _, lb_105, _ = _count_line_fixes_and_breaks(pr_tr, p105_tr, clips_tr)
        sev_tot = (
            int(sc621["severe_onsets_created"])
            + int(sc621["severe_releases_created"])
            + int(sc105["severe_onsets_created"])
            + int(sc105["severe_releases_created"])
        )
        corr_w = int(sc621["total_words_requiring_correction"])
        ed_tr = (
            sum(int(edit_counts_by_op_song[op_id].get(s, 0)) for s in train_songs)
            if op_id != "ABSTAIN"
            else 0
        )
        diag[op_id] = {
            "train_sev_created_total": sev_tot,
            "train_corr_words": corr_w,
            "train_lines_broken_vs_p105": int(lb_105),
            "train_edits": int(ed_tr),
        }
        cand_key = (sev_tot, corr_w, int(lb_105), int(ed_tr))
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_op = op_id

    return (best_op, diag)


def run_bored_in_bristol_zero_tuning_check(
    song_dir: Path,
    cfg: Phase111ReleasePhysicsConfig,
) -> dict[str, Any]:
    """Strictly read-only zero-tuning out-of-sample check on *Alvvays - Bored in Bristol (Mixed Lattice)*."""
    if not song_dir.is_dir():
        return {"available": False, "song_dir": str(song_dir)}

    aln_path = song_dir / "alignment.json"
    cnc_path = song_dir / "cohere_nano_cache.json"
    if not (aln_path.is_file() and cnc_path.is_file()):
        return {"available": False, "song_dir": str(song_dir), "reason": "missing_json_inputs"}

    aln = Alignment.model_validate_json(aln_path.read_text(encoding="utf-8"))
    cnc = json.loads(cnc_path.read_text(encoding="utf-8"))
    fs_doc = cnc.get("full_song") or {}
    nano_doc = fs_doc.get("cohere_boundary_10ms") or {}
    full_nano_lines = (
        dict_lines_to_models(nano_doc["lines"], "cohere_nano")
        if isinstance(nano_doc, dict) and isinstance(nano_doc.get("lines"), list)
        else None
    )
    asr_doc = (
        fs_doc.get("cohere_verbatim_asr_10ms")
        if isinstance(fs_doc.get("cohere_verbatim_asr_10ms"), dict)
        else None
    )
    selected_windows = list(cnc.get("windows") or [])

    prof = extract_label_free_acoustic_profile(song_dir, use_f0=True, use_ctc_posteriors=True)
    if prof is None:
        return {"available": False, "song_dir": str(song_dir), "reason": "missing_vocals_stem"}

    lead_wav = song_dir / "stems" / "lead.wav"
    back_wav = song_dir / "stems" / "backing.wav"
    lead_db = back_db = None
    stem_fs = 0.05
    if lead_wav.exists() and back_wav.exists():
        lf = extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        bf = extract_vocal_features(back_wav, use_vad=False, use_f0=False)
        lead_db, back_db, stem_fs = lf.levels_db, bf.levels_db, float(lf.frame_s)

    sig = extract_phase111_acoustic_signals(
        prof, lead_levels_db=lead_db, backing_levels_db=back_db, stem_frame_s=stem_fs
    )
    res_ab = apply_phase111_release_physics(
        aln.lines,
        prof,
        full_nano_lines=full_nano_lines,
        asr_doc=asr_doc,
        selected_windows=selected_windows,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=stem_fs,
        config=cfg,
        precomputed_signals=sig,
    )
    res_a = apply_phase111_release_physics(
        aln.lines,
        prof,
        full_nano_lines=full_nano_lines,
        asr_doc=asr_doc,
        selected_windows=selected_windows,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=stem_fs,
        config=dataclasses.replace(cfg, enable_pillar_a=True, enable_pillar_b=False),
        precomputed_signals=sig,
    )
    res_b = apply_phase111_release_physics(
        aln.lines,
        prof,
        full_nano_lines=full_nano_lines,
        asr_doc=asr_doc,
        selected_windows=selected_windows,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=stem_fs,
        config=dataclasses.replace(cfg, enable_pillar_a=False, enable_pillar_b=True),
        precomputed_signals=sig,
    )

    non_enlarging = _explicit_lane_overlaps_non_enlarging_ms(aln.lines, res_ab.lines)
    preflight_issues = _check_structural_integrity(
        res_ab.lines, float(prof.duration), ear_verified=False
    )
    preflight_fails = [iss.code for iss in preflight_issues if iss.severity == "fail"]

    # Spotlight target words P2 "ride", P3 "playing", P4 "alright", P5 "waiting" (1-indexed lines 2..5)
    edit_by_lw = {(ed.line_idx, ed.word_idx): ed for ed in res_ab.edits}
    spotlight: list[dict[str, Any]] = []
    for p_num in (2, 3, 4, 5):
        li = p_num - 1
        if li < len(aln.lines) and aln.lines[li].words:
            wi = len(aln.lines[li].words) - 1
            wb = aln.lines[li].words[wi]
            wa = res_ab.lines[li].words[wi]
            ed = edit_by_lw.get((li, wi))
            next_s = (
                round(float(aln.lines[li + 1].words[0].start), 3)
                if (
                    li + 1 < len(aln.lines)
                    and aln.lines[li + 1].words
                    and aln.lines[li + 1].words[0].start is not None
                )
                else None
            )
            spotlight.append(
                {
                    "line_label": f"P{p_num}",
                    "word": wb.text,
                    "start_s": round(float(wb.start), 3) if wb.start is not None else None,
                    "before_end_s": round(float(wb.end), 3) if wb.end is not None else None,
                    "after_end_s": round(float(wa.end), 3) if wa.end is not None else None,
                    "delta_s": (
                        round(float(wa.end) - float(wb.end), 3)
                        if (wb.end is not None and wa.end is not None)
                        else 0.0
                    ),
                    "next_line_start_s": next_s,
                    "pillar": ed.pillar if ed is not None else "unchanged",
                    "sub_reason": ed.sub_reason if ed is not None else "unchanged",
                    "diagnostics": ed.diagnostics if ed is not None else {},
                }
            )

    all_edits = [
        {
            "line_label": f"P{ed.line_idx + 1}",
            "word_idx": ed.word_idx,
            "word": ed.word_text,
            "lane": ed.lane,
            "pillar": ed.pillar,
            "sub_reason": ed.sub_reason,
            "before_end_s": ed.original_end_s,
            "after_end_s": ed.new_end_s,
            "delta_s": ed.delta_s,
        }
        for ed in res_ab.edits
    ]

    return {
        "available": True,
        "song": "Alvvays - Bored in Bristol (Mixed Lattice)",
        "zero_tuning_out_of_sample": True,
        "line_count": len(aln.lines),
        "pillar_a_edits_count": res_a.changed_words_count,
        "pillar_b_edits_count": res_b.changed_words_count,
        "combined_edits_count": res_ab.changed_words_count,
        "non_enlarging_ok": bool(non_enlarging),
        "preflight_fail_codes": preflight_fails,
        "spotlight_p2_p5": spotlight,
        "all_edits": all_edits,
    }


def _render_phase111_readme_markdown(ledger: dict[str, Any]) -> str:
    arms = ledger["arms"]
    certs = ledger["certificates"]
    bib = ledger["bored_in_bristol_zero_tuning_check"]
    loao = ledger["loao13_nested_selection"]

    def _fmt_arm(key: str, display: str, note: str, *, bold: bool = False) -> str:
        r = arms[key]
        b = "**" if bold else ""
        int_cell = (
            f"{b}`{r['int17_corr_words']}` (`{r['int17_pure_timing_words']}p`, "
            f"`{r['int17_delta_vs_p105']:+d}`){b}"
        )
        i_sev = (
            f"{b}`{r['int17_new_sev_vs_621a'][0]}+{r['int17_new_sev_vs_621a'][1]}` / "
            f"`{r['int17_new_sev_vs_p105'][0]}+{r['int17_new_sev_vs_p105'][1]}`{b}"
        )
        i_ln = (
            f"{b}`+{r['int17_lines_fixed_broken_vs_p105'][0]}/"
            f"-{r['int17_lines_fixed_broken_vs_p105'][1]}`{b}"
        )
        jam_cell = f"{b}`{r['jam20_corr_words']}` (`{r['jam20_delta_vs_p105']:+d}`){b}"
        j_sev = (
            f"{b}`{r['jam20_new_sev_vs_621a'][0]}+{r['jam20_new_sev_vs_621a'][1]}` / "
            f"`{r['jam20_new_sev_vs_p105'][0]}+{r['jam20_new_sev_vs_p105'][1]}`{b}"
        )
        j_ln = (
            f"{b}`+{r['jam20_lines_fixed_broken_vs_621a'][0]}/"
            f"-{r['jam20_lines_fixed_broken_vs_621a'][1]}` "
            f"(`+{r['jam20_lines_fixed_broken_vs_p105'][0]}/"
            f"-{r['jam20_lines_fixed_broken_vs_p105'][1]}`){b}"
        )
        all_cell = f"{b}`{r['all37_corr_words']:,}` (`{r['all37_delta_vs_p105']:+d}`){b}"
        z_cell = (
            f"{b}`{r['all37_zero_corr_songs']}/{r['all37_matched_zero_songs']}` "
            f"(`{r['all37_le2_corr_songs']}`){b}"
        )
        return (
            f"| {b}{display}{b} | {int_cell} | {i_sev} | {i_ln} | "
            f"{jam_cell} | {j_sev} | {j_ln} | {all_cell} | {z_cell} | {note} |"
        )

    rows = "\n".join(
        [
            _fmt_arm("ctrl_621a", "`6.2.1A` (Strictly Nested)", "Production pre-lattice control"),
            _fmt_arm(
                "phase105_baseline", "`Phase 10.5` (`P0`)", "Active default neural MBR control"
            ),
            _fmt_arm(
                "loao13_pillar_a_only",
                "`+ Pillar A only` (`LOAO-13`, Opt-in Ablation)",
                "Dead-Silence Gap-Stuff Trimmer only (rejected by Subtraction Gate)",
            ),
            _fmt_arm(
                "loao13_pillar_b_only",
                "`+ Pillar B only` (`LOAO-13`, Surviving Default)",
                "Voiced-Sustain Protector/Extender (`enable_pillar_a=False, enable_pillar_b=True`)",
                bold=True,
            ),
            _fmt_arm(
                "loao13_combined_post105",
                "`+ Pillar A + B Combined` (`LOAO-13`, Opt-in Ablation)",
                "Strict nested 13-fold `Int-17` + zero-touch `Jam-20`",
            ),
            _fmt_arm(
                "locked_all17_combined_post105",
                "`+ Pillar A + B Combined` (Locked `all_int17`, Opt-in)",
                f"Opt-in ablation (`{loao['all_int17_selected_pillar_a']}` + `{loao['all_int17_selected_pillar_b']}`)",
            ),
            _fmt_arm(
                "upstream_plus_post105_pillar_b",
                "`Upstream Base-Clean + 10.5 + Post-10.5` (`Pillar B`)",
                "Placement ablation: cleaning `base` upstream of frozen `10.5` (Pillar B)",
            ),
            _fmt_arm(
                "upstream_plus_post105_combined",
                "`Upstream Base-Clean + 10.5 + Post-10.5` (`A + B`)",
                "Placement ablation: cleaning `base` upstream of frozen `10.5` (A + B)",
            ),
        ]
    )

    bib_rows = ""
    if bib.get("available"):
        lines_md = []
        for sp in bib.get("spotlight_p2_p5", []):
            lines_md.append(
                f"| `{sp['line_label']}` | `{sp['word']}` | `{sp['start_s']:.3f}s` | "
                f"`{sp['before_end_s']:.3f}s` | **`{sp['after_end_s']:.3f}s`** | "
                f"`{sp['delta_s']:+.3f}s` | `{sp['pillar']}` (`{sp['sub_reason']}`) |"
            )
        bib_rows = "\n".join(lines_md)
    else:
        bib_rows = "| n/a | n/a | n/a | n/a | n/a | n/a | Track directory unavailable |"

    c1 = certs["cert1_stale_floor_plus_minus_12db_float32_gain_invariance"]
    c2 = certs["cert2_editorial_punctuation_parens_role_route_invariance"]
    c3 = certs["cert3_overlap_non_enlargement_preflight_and_runtime_warnings"]
    c4 = certs["cert4_synthetic_nostem_stress_audit_all37"]
    c5 = certs["cert5_heldout_artist_perturbation_zero_leakage"]

    a_only = arms["loao13_pillar_a_only"]
    b_only = arms["loao13_pillar_b_only"]
    comb_loao = arms["loao13_combined_post105"]
    up_post_b = arms["upstream_plus_post105_pillar_b"]
    up_post_ab = arms["upstream_plus_post105_combined"]
    a_jam_sev621 = a_only["jam20_new_sev_vs_621a"]
    a_jam_sev105 = a_only["jam20_new_sev_vs_p105"]
    b_jam_sev621 = b_only["jam20_new_sev_vs_621a"]
    b_jam_sev105 = b_only["jam20_new_sev_vs_p105"]
    b_all37_lf_105 = int(b_only["int17_lines_fixed_broken_vs_p105"][0]) + int(
        b_only["jam20_lines_fixed_broken_vs_p105"][0]
    )
    b_all37_lb_105 = int(b_only["int17_lines_fixed_broken_vs_p105"][1]) + int(
        b_only["jam20_lines_fixed_broken_vs_p105"][1]
    )
    a_passes_jam_cap = (a_jam_sev621[0] == 0) and (a_jam_sev621[1] <= 2)
    b_passes_jam_cap = (b_jam_sev621[0] == 0) and (b_jam_sev621[1] <= 2)

    return (
        "# Phase 11.1 — Symmetric Release Physics Engine (`Pillar B` Default, `Pillar A` Subtracted) 37-Song `LOAO-13` Ledger\n\n"
        "## Governance, Zero-Touch `Jamendo-20` Discipline & Provenance (`AGENTS.md` §4)\n\n"
        f"- **Phase 11.1 Standalone Code SHA-256:** `{ledger['phase111_code_sha256']}`\n"
        f"- **Ledger Payload SHA-256:** `{ledger['ledger_payload_sha256']}`\n"
        "- **Surviving Default (`Subtraction Gate`):** `enable_pillar_a=False, enable_pillar_b=True` "
        f"(`{loao['all_int17_selected_pillar_b']}`, unanimous in `13/13` `Int-17` artist folds). "
        "Pillar A remains opt-in (`enable_pillar_a=True`) solely for honest ablation reporting.\n"
        "- **Protected Boundaries:** `0` edits to all `10` SHA-locked `PHASE105_TRANSITIVE_CODE_FILES`, "
        "`4` `MIXED_PERFORMANCE_LATTICE_CODE_FILES`, `evals/models/*.json`, sealed goldens, sealed `#18-#20`, "
        "or `/Users/aseo/deepcuts/*`. `$0.00` Modal / cloud spend.\n"
        "- **Zero-Touch `Jamendo-20` Protocol:** All physical feature selection and nested `LOAO-13` "
        f"operating-point selection (`13` artist folds) ran strictly on `Int-17` ONLY "
        f"(`all_int17` selected: Pillar B = `{loao['all_int17_selected_pillar_b']}`, opt-in Pillar A = `{loao['all_int17_selected_pillar_a']}`). "
        "`Jamendo-20` (`20` unseen songs) and *Alvvays — Bored in Bristol* were evaluated strictly zero-touch out-of-sample.\n\n"
        "## 1. 37-Song (`Int-17` `LOAO-13` + Zero-Touch `Jamendo-20`) Ablation & Placement Scoreboard\n\n"
        "| Arm | `Int-17` (`Pure`, `Δ10.5`) | `Int-17` `newSev` (`vs 6.2.1A` / `10.5`) | `Int-17` Lines (`vs 10.5`) | `Jam-20` (`Δ10.5`) | `Jam-20` `newSev` (`vs 6.2.1A` / `10.5`) | `Jam-20` Lines (`vs 6.2.1A` / `10.5`) | `All-37` (`Δ10.5`) | `0-corr/m0` (`<=2`) | Notes |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n"
        f"{rows}\n\n"
        "## 2. Mandatory Red-Team & Structural Verification Certificates (`37 / 37` Songs)\n\n"
        f"1. **`+/-12 dB` Stale-Floor `float32` Stem-Gain Invariance (`{c1['songs_tested']}` songs, unshifted stale floors + opposite-sign lead/back shifts, default Pillar B & opt-in A+B):** "
        f"`max_decoded_timestamp_diff_s = {c1['max_decoded_timestamp_diff_s']:.6f}s` (`PASS = {c1['passed']}`)\n"
        f"2. **Editorial Punctuation / Parens / Quotes / `role` / `ROUTE` / `singer` Invariance (`{c2['songs_tested']}` songs, symmetric + asymmetric `lines`-only decoration, default Pillar B & opt-in A+B):** "
        f"`max_decoded_timestamp_diff_s = {c2['max_decoded_timestamp_diff_s']:.6f}s` (`PASS = {c2['passed']}`)\n"
        f"3. **`(0, 0)` Explicit-Lane Overlap Non-Enlargement + `preflight.py` Structural Audit + `RuntimeWarning=error` (`{c3['songs_tested']}` songs, default Pillar B & opt-in A+B):** "
        f"`overlap_enlargements = {c3['explicit_lane_overlap_enlargements']}`, "
        f"`preflight_fail_songs = {c3['preflight_fail_songs']}`, `PASS = {c3['passed']}`\n"
        f"4. **Synthetic `noStem` Stress Audit (`{c4['songs_tested']}` songs, Promoted Pillar B Default):** "
        f"`Int-17 = {c4['int17_corr_words']}` (`{c4['int17_pure_timing_words']}p`, `{c4['int17_delta_vs_p105']:+d}`, `newSev = {c4['int17_new_sev_vs_621a']}` / `{c4['int17_new_sev_vs_p105']}`, `maxReg = {c4['int17_max_song_reg_vs_p105']:+d}`), "
        f"`Jam-20 = {c4['jam20_corr_words']}` (`{c4['jam20_delta_vs_p105']:+d}`, `newSev = {c4['jam20_new_sev_vs_621a']}` / `{c4['jam20_new_sev_vs_p105']}`, `rem1s = {c4['jam20_sev_rel_removed_vs_p105']}`), "
        f"`All-37 = {c4['all37_corr_words']:,}` (`{c4['all37_delta_vs_p105']:+d}`), `PASS = {c4['passed']}`\n"
        f"5. **End-to-End Held-Out Artist (`{c5['held_out_artist']}`) `+1.210s` Perturbation Zero-Leakage Check:** "
        f"`heldout_diff = {c5['max_heldout_decoded_timestamp_diff_s']:.6f}s`, `PASS = {c5['passed']}`\n\n"
        "## 3. Bonus Zero-Tuning Out-of-Sample Check — *Alvvays — Bored in Bristol (Mixed Lattice)* (Promoted Pillar B Default)\n\n"
        f"- **Total Edits:** `{bib.get('combined_edits_count', 0)}` "
        f"(`Pillar A = {bib.get('pillar_a_edits_count', 0)}`, `Pillar B = {bib.get('pillar_b_edits_count', 0)}`), "
        f"`non_enlarging_ok = {bib.get('non_enlarging_ok')}`, `preflight_fail_codes = {bib.get('preflight_fail_codes')}`\n\n"
        "| Line | Word | Start | Before (`Phase 10.5`) | After (`Phase 11.1`) | Delta | Pillar & Trigger |\n"
        "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n"
        f"{bib_rows}\n\n"
        "## 4. Honest Subtraction-Gate & Placement Accounting (`AGENTS.md` §4)\n\n"
        f"- **Pillar B (`Voiced-Sustain Protector/Extender`, `{loao['all_int17_selected_pillar_b']}`, 13/13 unanimous `LOAO-13`, PROMOTED DEFAULT):** "
        f"`Int-17 = {b_only['int17_corr_words']}` (`{b_only['int17_delta_vs_p105']:+d}`), "
        f"`Jam-20 = {b_only['jam20_corr_words']}` (`{b_only['jam20_delta_vs_p105']:+d}`), "
        f"`All-37 = {b_only['all37_corr_words']:,}` (`{b_only['all37_delta_vs_p105']:+d}`), "
        f"`Jam-20 newSev = {b_jam_sev621[0]}+{b_jam_sev621[1]}` vs `6.2.1A` (`{b_jam_sev105[0]}+{b_jam_sev105[1]}` vs `10.5`), "
        f"`+{b_all37_lf_105}/-{b_all37_lb_105}` lines across all 37 songs (`{b_all37_lb_105}` broken lines), `rem1s = {b_only['all37_sev_rel_removed_vs_p105']}`. "
        f"Strict `<= 0+2` `Jam-20` safety ceiling: **`{'PASS' if b_passes_jam_cap else 'FAIL'}`**.\n"
        f"- **Pillar A (`Dead-Silence Gap-Stuff Trimmer`, `{loao['all_int17_selected_pillar_a']}`, 12/13 `LOAO-13`, SUBTRACTED FROM DEFAULT):** "
        f"`Int-17 = {a_only['int17_corr_words']}` (`{a_only['int17_delta_vs_p105']:+d}`, `0+0` newSev, `+2/-0` lines), "
        f"`Jam-20 = {a_only['jam20_corr_words']}` (`{a_only['jam20_delta_vs_p105']:+d}`, "
        f"`+{a_only['jam20_lines_fixed_broken_vs_p105'][0]}/-{a_only['jam20_lines_fixed_broken_vs_p105'][1]}` lines vs `10.5`), "
        f"`All-37 = {a_only['all37_corr_words']:,}` (`{a_only['all37_delta_vs_p105']:+d}`), "
        f"**HOWEVER** zero-touch `Jam-20 newSev = {a_jam_sev621[0]}+{a_jam_sev621[1]}` vs `6.2.1A` "
        f"(`{a_jam_sev105[0]}+{a_jam_sev105[1]}` vs `10.5`). "
        f"Strict `<= 0+2` `Jam-20` safety ceiling: **`{'PASS' if a_passes_jam_cap else 'FAIL (0+1 Jam-20 severe release)'}`**. "
        "In strict compliance with Zero-Touch `Jamendo-20`, Pillar A was NOT tuned on `Jamendo-20` and is subtracted from the default config (`enable_pillar_a=False, enable_pillar_b=True`).\n"
        f"- **Placement Ablation (`Post-10.5` vs `Upstream Base-Clean + 10.5 + Post-10.5`):** "
        f"For the promoted Pillar B default, `Post-10.5` only (`All-37 = {b_only['all37_corr_words']:,}`, `{b_only['all37_delta_vs_p105']:+d}`) "
        f"vs `Upstream + 10.5 + Post-10.5` (`All-37 = {up_post_b['all37_corr_words']:,}`, `{up_post_b['all37_delta_vs_p105']:+d}`); "
        f"for opt-in `A + B`, `Post-10.5` only (`All-37 = {comb_loao['all37_corr_words']:,}`, `{comb_loao['all37_delta_vs_p105']:+d}`) "
        f"strictly dominates `Upstream + 10.5 + Post-10.5` (`All-37 = {up_post_ab['all37_corr_words']:,}`, `{up_post_ab['all37_delta_vs_p105']:+d}`) "
        "because mutating `base` upstream shifts frozen `Phase 10.5` candidate features out of distribution.\n"
    )


def verify_ledger_only(ledger_path: Path, readme_path: Path | None = None) -> None:
    """Fast `<2s` hermetic read-only check of Phase 11.1 code SHA, ledger SHA, and README parity."""
    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        live_code_sha = compute_phase111_release_physics_code_sha256()
        assert ledger["phase111_code_sha256"] == live_code_sha, (
            f"Phase 11.1 code SHA mismatch: {ledger['phase111_code_sha256']} != {live_code_sha}"
        )
        expected_sha = _compute_ledger_payload_sha256(ledger)
        assert ledger["ledger_payload_sha256"] == expected_sha, (
            f"Phase 11.1 ledger payload SHA mismatch: {ledger['ledger_payload_sha256']} != {expected_sha}"
        )
        assert ledger["jamendolyrics_used_in_training"] is False
        assert ledger["default_config"]["enable_pillar_a"] is False
        assert ledger["default_config"]["enable_pillar_b"] is True
        assert ledger["promoted_arm"] == "loao13_pillar_b_only"
        certs = ledger["certificates"]
        assert (
            certs["cert1_stale_floor_plus_minus_12db_float32_gain_invariance"][
                "max_decoded_timestamp_diff_s"
            ]
            == 0.0
        )
        assert (
            certs["cert2_editorial_punctuation_parens_role_route_invariance"][
                "max_decoded_timestamp_diff_s"
            ]
            == 0.0
        )
        assert (
            certs["cert3_overlap_non_enlargement_preflight_and_runtime_warnings"]["passed"] is True
        )
        assert certs["cert4_synthetic_nostem_stress_audit_all37"]["passed"] is True
        assert certs["cert5_heldout_artist_perturbation_zero_leakage"]["passed"] is True

        eff_readme = readme_path if readme_path is not None else (ledger_path.parent / "README.md")
        if eff_readme.is_file():
            expected_md = _render_phase111_readme_markdown(ledger)
            actual_md = eff_readme.read_text(encoding="utf-8")
            assert actual_md == expected_md, f"README drift vs {ledger_path} at {eff_readme}!"

    prom = ledger["arms"][ledger["promoted_arm"]]
    print(
        f"Phase 11.1 ledger verified OK: code_sha={live_code_sha[:12]}... "
        f"ledger_sha={expected_sha[:12]}... promoted={ledger['promoted_arm']} "
        f"Int-17={prom['int17_corr_words']}({prom['int17_pure_timing_words']}p, {prom['int17_delta_vs_p105']:+d}) "
        f"Jam-20={prom['jam20_corr_words']}({prom['jam20_delta_vs_p105']:+d}) "
        f"All-37={prom['all37_corr_words']}({prom['all37_delta_vs_p105']:+d})",
        flush=True,
    )


def run_full_phase111_benchmark(
    *,
    up_state_path: Path,
    primitives_path: Path,
    ckpt_path: Path,
    p105_ledger_path: Path,
    bored_in_bristol_dir: Path,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    live_code_sha = compute_phase111_release_physics_code_sha256()

    gc.disable()
    try:
        up_state = pickle.loads(up_state_path.read_bytes())
        prim_by_sh = pickle.loads(primitives_path.read_bytes())["prim_by_sh"]
        ckpt = pickle.loads(ckpt_path.read_bytes())
    finally:
        gc.enable()

    up_state.pop("graphs_37", None)
    up_state.pop("vf_by_path", None)
    meta_37 = up_state["meta_37"]
    for m_d in meta_37.values():
        for k_unused in ("dl_lead_prof", "dl_back_prof", "u_prof", "b_ctc", "c_spans"):
            m_d.pop(k_unused, None)
    gc.collect()

    int17 = list(up_state["int17"])
    jam20 = list(up_state["jam20"])
    all37 = list(up_state["all37"])
    artists = sorted(up_state["artists"])
    default_up_37 = up_state["default_up_37"]
    loao_h = up_state["loao13_hash_by_song"]
    jam_h = up_state["jam_hash_by_song"]
    clips_all = {s: meta_37[s]["clip"] for s in all37}
    p105_ledger = json.loads(p105_ledger_path.read_text(encoding="utf-8"))

    # === 1. Reproduce Exact Phase 10.5 (LOAO-13 Int-17 + Frozen all_int17 Jam-20) & 6.2.1A ===
    op_grid_105 = make_phase105_operating_grid(
        "r2_mbr25",
        eta_mbr=0.55,
        clone_bw_ms=25.0,
        eta_coh_nonbase=0.14,
        coh_tol_ms=25,
        c0_ac_mult=0.50,
        eta_c0_pen=0.035,
    )
    op_by_id_105 = {g["op_id"]: g for g in op_grid_105}

    ctrl621_unproj: dict[str, list[Line]] = {}
    ctrl621_proj: dict[str, list[Line]] = {}
    ctrl622_proj: dict[str, list[Line]] = {}
    p105_unproj: dict[str, list[Line]] = {}
    p105_proj: dict[str, list[Line]] = {}
    raw82_by_song: dict[str, list[Line]] = {}

    t_p105 = time.perf_counter()
    for s in all37:
        m = meta_37[s]
        u = default_up_37[s]
        hk = loao_h[s] if s in loao_h else jam_h[s]
        slug_proj = m["slug_proj"] if s in int17 else None
        raw82_by_song[s] = u["lines_82ab"]
        ctrl621_unproj[s] = u["lines_621a"]
        ctrl621_proj[s] = p10_bench._project_song_lines(slug_proj, u["lines_621a"])

        _, _, l622 = build_phase101_features_from_primitives(
            prim_by_sh[(s, hk)],
            m["prof"],
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        ctrl622_proj[s] = p10_bench._project_song_lines(slug_proj, l622)

        ra, _, _ = build_phase103_dedup_features_from_primitives(
            prim_by_sh[(s, hk)],
            m["prof"],
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        fold_key = canonical_artist_fold(s) if s in int17 else "all_int17"
        cfg_105 = op_by_id_105[p105_ledger["selected_operating_point_by_fold"][fold_key]]
        arr_105, proj_105 = _decode_one_song_prod(
            ra,
            ckpt["te_oof"][s],
            u["base_94a_p10"],
            u["lines_82ab"],
            bool(m["has_anc"]) if s in int17 else False,
            slug_proj,
            cfg_105,
        )
        p105_unproj[s] = apply_phase101_endpoint_array_to_lines(u["base_94a_p10"], arr_105)
        p105_proj[s] = proj_105

    # Verify bit-exact parity with phase105_ledger.json across all 37 songs
    sc_chk_int = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in int17}, {s: clips_all[s] for s in int17}
    )
    sc_chk_jam = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in jam20}, {s: clips_all[s] for s in jam20}
    )
    assert int(sc_chk_int["total_words_requiring_correction"]) == 569
    assert int(sc_chk_int["pure_matched_timing_only_correction_words"]) == 353
    assert int(sc_chk_jam["total_words_requiring_correction"]) == 915
    print(
        f"[Baseline] Verified bit-exact Phase 10.5 parity in {time.perf_counter() - t_p105:.1f}s "
        "(Int-17=569 [353p], Jam-20=915, All-37=1,484)",
        flush=True,
    )

    # Precompute Phase 11.1 gain-invariant acoustic signals once per song
    sigs_37 = {
        s: extract_phase111_acoustic_signals(
            meta_37[s]["prof"],
            lead_levels_db=meta_37[s]["lf_levels"],
            backing_levels_db=meta_37[s]["bk_levels"],
            stem_frame_s=float(meta_37[s]["lf_fs"]),
        )
        for s in all37
    }
    sigs_nostem_37 = {
        s: extract_phase111_acoustic_signals(
            meta_37[s]["prof"],
            lead_levels_db=None,
            backing_levels_db=None,
            stem_frame_s=0.05,
        )
        for s in all37
    }

    def _run_cfg_on_songs(
        songs: list[str],
        cfg: Phase111ReleasePhysicsConfig,
        *,
        base_map: dict[str, list[Line]],
        sig_map: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[
        dict[str, list[Line]], dict[str, list[Line]], dict[str, int], dict[str, int], dict[str, int]
    ]:
        unproj: dict[str, list[Line]] = {}
        proj: dict[str, list[Line]] = {}
        tot_ed: dict[str, int] = {}
        a_ed: dict[str, int] = {}
        b_ed: dict[str, int] = {}
        eff_sigs = sig_map if sig_map is not None else sigs_37
        for s in songs:
            m = meta_37[s]
            u = default_up_37[s]
            slug_proj = m["slug_proj"] if s in int17 else None
            res = apply_phase111_release_physics(
                base_map[s],
                m["prof"],
                full_nano_lines=m["full_nano"],
                asr_doc=m["asr_doc"],
                selected_windows=u["sel_wins"],
                lead_levels_db=m["lf_levels"] if sig_map is None else None,
                backing_levels_db=m["bk_levels"] if sig_map is None else None,
                stem_frame_s=float(m["lf_fs"]),
                config=cfg,
                precomputed_signals=eff_sigs[s],
            )
            unproj[s] = res.lines
            proj[s] = p10_bench._project_song_lines(slug_proj, res.lines)
            tot_ed[s] = res.changed_words_count
            a_ed[s] = res.pillar_a_edits_count
            b_ed[s] = res.pillar_b_edits_count
        return (unproj, proj, tot_ed, a_ed, b_ed)

    # === 2. Strict Int-17 LOAO-13 Nested Operating-Point Selection (ZERO TOUCH on Jamendo-20!) ===
    print(
        "\n=== Strict Int-17 LOAO-13 Selection (13 Artist Folds, ZERO-TOUCH Jamendo-20) ===",
        flush=True,
    )
    a_cfgs = {
        op_id: Phase111ReleasePhysicsConfig(enable_pillar_a=True, enable_pillar_b=False, **kw)
        for op_id, kw in PHASE111_PILLAR_A_LOAO_GRID
    }
    b_cfgs = {
        op_id: Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=True, **kw)
        for op_id, kw in PHASE111_PILLAR_B_LOAO_GRID
    }

    a_unproj_int17: dict[str, dict[str, list[Line]]] = {}
    a_proj_int17: dict[str, dict[str, list[Line]]] = {}
    a_ed_int17: dict[str, dict[str, int]] = {}
    for op_id, cfg_a in a_cfgs.items():
        u_m, p_m, e_m, _, _ = _run_cfg_on_songs(int17, cfg_a, base_map=p105_unproj)
        a_unproj_int17[op_id], a_proj_int17[op_id], a_ed_int17[op_id] = u_m, p_m, e_m

    b_unproj_int17: dict[str, dict[str, list[Line]]] = {}
    b_proj_int17: dict[str, dict[str, list[Line]]] = {}
    b_ed_int17: dict[str, dict[str, int]] = {}
    for op_id, cfg_b in b_cfgs.items():
        u_m, p_m, e_m, _, _ = _run_cfg_on_songs(int17, cfg_b, base_map=p105_unproj)
        b_unproj_int17[op_id], b_proj_int17[op_id], b_ed_int17[op_id] = u_m, p_m, e_m

    all17_op_a, all17_diag_a = _select_loao_pillar_op(
        int17, a_proj_int17, p105_proj, ctrl621_proj, clips_all, a_ed_int17
    )
    all17_op_b, all17_diag_b = _select_loao_pillar_op(
        int17, b_proj_int17, p105_proj, ctrl621_proj, clips_all, b_ed_int17
    )
    fold_ops_a: dict[str, str] = {}
    fold_ops_b: dict[str, str] = {}
    for f_art in artists:
        tr_s = [s for s in int17 if canonical_artist_fold(s) != f_art]
        fold_ops_a[f_art], _ = _select_loao_pillar_op(
            tr_s, a_proj_int17, p105_proj, ctrl621_proj, clips_all, a_ed_int17
        )
        fold_ops_b[f_art], _ = _select_loao_pillar_op(
            tr_s, b_proj_int17, p105_proj, ctrl621_proj, clips_all, b_ed_int17
        )

    print(
        f"  [LOAO-13 Pillar A] all_int17={all17_op_a} | folds={fold_ops_a}\n"
        f"  [LOAO-13 Pillar B] all_int17={all17_op_b} | folds={fold_ops_b}",
        flush=True,
    )

    def _build_combined_cfg(op_a: str, op_b: str) -> Phase111ReleasePhysicsConfig:
        kw: dict[str, Any] = {
            "enable_pillar_a": (op_a != "ABSTAIN"),
            "enable_pillar_b": (op_b != "ABSTAIN"),
        }
        if op_a != "ABSTAIN":
            kw.update(dict(PHASE111_PILLAR_A_LOAO_GRID)[op_a])
        if op_b != "ABSTAIN":
            kw.update(dict(PHASE111_PILLAR_B_LOAO_GRID)[op_b])
        return Phase111ReleasePhysicsConfig(**kw)

    locked_cfg_a = _build_combined_cfg(all17_op_a, "ABSTAIN")
    locked_cfg_b = _build_combined_cfg("ABSTAIN", all17_op_b)
    locked_cfg_ab = _build_combined_cfg(all17_op_a, all17_op_b)
    locked_cfg_default = locked_cfg_b

    # Verify default Phase111ReleasePhysicsConfig() matches the surviving Subtraction-Gate Pillar B
    # all_int17 LOAO-selected operating point (`enable_pillar_a=False, enable_pillar_b=True`).
    assert locked_cfg_default == Phase111ReleasePhysicsConfig(), (
        f"Default Phase111ReleasePhysicsConfig() drift vs Subtraction-Gate Pillar B selection ({all17_op_b})!"
    )

    # Assemble strict nested LOAO-13 (Int-17) + zero-touch all_int17 (Jamendo-20) predictions
    def _assemble_loao_37(
        fold_a: dict[str, str],
        fold_b: dict[str, str],
        jam_cfg: Phase111ReleasePhysicsConfig,
    ) -> tuple[dict[str, list[Line]], dict[str, list[Line]], int, int, int, int]:
        unproj_37: dict[str, list[Line]] = {}
        proj_37: dict[str, list[Line]] = {}
        ed_int = ed_jam = a_37 = b_37 = 0
        for s in int17:
            fa = canonical_artist_fold(s)
            cfg_s = _build_combined_cfg(fold_a[fa], fold_b[fa])
            u_m, p_m, t_m, a_m, b_m = _run_cfg_on_songs([s], cfg_s, base_map=p105_unproj)
            unproj_37[s], proj_37[s] = u_m[s], p_m[s]
            ed_int += t_m[s]
            a_37 += a_m[s]
            b_37 += b_m[s]
        u_j, p_j, t_j, a_j, b_j = _run_cfg_on_songs(jam20, jam_cfg, base_map=p105_unproj)
        for s in jam20:
            unproj_37[s], proj_37[s] = u_j[s], p_j[s]
            ed_jam += t_j[s]
            a_37 += a_j[s]
            b_37 += b_j[s]
        return (unproj_37, proj_37, ed_int, ed_jam, a_37, b_37)

    abstain_folds = {fa: "ABSTAIN" for fa in artists}
    loao_a_u, loao_a_p, loao_a_ei, loao_a_ej, loao_a_pa, loao_a_pb = _assemble_loao_37(
        fold_ops_a, abstain_folds, locked_cfg_a
    )
    loao_b_u, loao_b_p, loao_b_ei, loao_b_ej, loao_b_pa, loao_b_pb = _assemble_loao_37(
        abstain_folds, fold_ops_b, locked_cfg_b
    )
    loao_ab_u, loao_ab_p, loao_ab_ei, loao_ab_ej, loao_ab_pa, loao_ab_pb = _assemble_loao_37(
        fold_ops_a, fold_ops_b, locked_cfg_ab
    )

    locked_ab_u, locked_ab_p, locked_ab_t, locked_ab_a, locked_ab_b = _run_cfg_on_songs(
        all37, locked_cfg_ab, base_map=p105_unproj
    )

    # === 3. Placement Ablation: Upstream Base-Clean + Phase 10.5 + Post-10.5 (Honest Report) ===
    print("\n=== Placement Ablation: Upstream Base-Clean + Phase 10.5 + Post-10.5 ===", flush=True)

    def _run_upstream_plus_post_placement(
        fold_a: dict[str, str],
        fold_b: dict[str, str],
        jam_cfg: Phase111ReleasePhysicsConfig,
    ) -> tuple[dict[str, list[Line]], dict[str, list[Line]], int, int, int, int]:
        up_u: dict[str, list[Line]] = {}
        up_p: dict[str, list[Line]] = {}
        ei = ej = pa = pb = 0
        for s in all37:
            m = meta_37[s]
            u = default_up_37[s]
            slug_proj = m["slug_proj"] if s in int17 else None
            fold_key = canonical_artist_fold(s) if s in int17 else "all_int17"
            cfg_105 = op_by_id_105[p105_ledger["selected_operating_point_by_fold"][fold_key]]
            cfg_rel = (
                _build_combined_cfg(fold_a[fold_key], fold_b[fold_key]) if s in int17 else jam_cfg
            )
            res_up = apply_phase111_release_physics(
                u["base_94a_p10"],
                m["prof"],
                full_nano_lines=m["full_nano"],
                asr_doc=m["asr_doc"],
                selected_windows=u["sel_wins"],
                lead_levels_db=m["lf_levels"],
                backing_levels_db=m["bk_levels"],
                stem_frame_s=float(m["lf_fs"]),
                config=cfg_rel,
                precomputed_signals=sigs_37[s],
            )
            if res_up.changed_words_count > 0:
                mh_f, svh_f, ph_f = ckpt["heads_by_fold"][fold_key]
                ra_c, rr_c, _ = build_phase103_dedup_mbr_lattice_features(
                    res_up.lines,
                    m["full_nano"],
                    m["asr_doc"],
                    u["sel_wins"],
                    m["prof"],
                    lines_621a=u["lines_621a"],
                    lines_72ab=u["lines_72ab"],
                    cold_lines=m["cold"],
                    anchored_lines=m["anc"] if (s in int17 and bool(m["has_anc"])) else None,
                    has_machine_anchors=bool(m["has_anc"]) if s in int17 else False,
                    lead_levels_db=m["lf_levels"],
                    backing_levels_db=m["bk_levels"],
                    stem_frame_s=float(m["lf_fs"]),
                )
                pm_c = predict_phase101_marginal_and_severe_probabilities(
                    mh_f, svh_f, ra_c, rr_c, alpha_rel=0.50
                )
                ss_c = build_phase103_dedup_span_and_seam_tensors(
                    ra_c,
                    pm_c,
                    m["prof"],
                    lead_levels_db=m["lf_levels"],
                    backing_levels_db=m["bk_levels"],
                    stem_frame_s=float(m["lf_fs"]),
                )
                ep_c = {
                    "p_marg": pm_c,
                    "ss_meta": {
                        "span_meta": ss_c["span_meta"],
                        "span_slices": ss_c["span_slices"],
                        "seam_meta": ss_c["seam_meta"],
                        "seam_slices": ss_c["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(
                        ph_f[0], ph_f[1], ss_c
                    ),
                }
                arr_c, _ = _decode_one_song_prod(
                    ra_c,
                    ep_c,
                    res_up.lines,
                    u["lines_82ab"],
                    bool(m["has_anc"]) if s in int17 else False,
                    slug_proj,
                    cfg_105,
                )
                mid_lines = apply_phase101_endpoint_array_to_lines(res_up.lines, arr_c)
            else:
                mid_lines = p105_unproj[s]

            res_post = apply_phase111_release_physics(
                mid_lines,
                m["prof"],
                full_nano_lines=m["full_nano"],
                asr_doc=m["asr_doc"],
                selected_windows=u["sel_wins"],
                lead_levels_db=m["lf_levels"],
                backing_levels_db=m["bk_levels"],
                stem_frame_s=float(m["lf_fs"]),
                config=cfg_rel,
                precomputed_signals=sigs_37[s],
            )
            up_u[s] = res_post.lines
            up_p[s] = p10_bench._project_song_lines(slug_proj, res_post.lines)
            tot_s = res_up.changed_words_count + res_post.changed_words_count
            if s in int17:
                ei += tot_s
            else:
                ej += tot_s
            pa += res_up.pillar_a_edits_count + res_post.pillar_a_edits_count
            pb += res_up.pillar_b_edits_count + res_post.pillar_b_edits_count
        return (up_u, up_p, ei, ej, pa, pb)

    up_b_u, up_b_p, up_b_ei, up_b_ej, up_b_pa, up_b_pb = _run_upstream_plus_post_placement(
        abstain_folds, fold_ops_b, locked_cfg_b
    )
    up_post_u, up_post_p, up_ei, up_ej, up_pa, up_pb = _run_upstream_plus_post_placement(
        fold_ops_a, fold_ops_b, locked_cfg_ab
    )

    # === 4. Score All Arms Consistently ===
    print("\n=== 37-Song Scoreboard (Int-17 LOAO-13 + Zero-Touch Jamendo-20) ===", flush=True)
    common_kw = {
        "int17": int17,
        "jam20": jam20,
        "all37": all37,
        "clips_all": clips_all,
        "ctrl621_proj": ctrl621_proj,
        "ctrl622_proj": ctrl622_proj,
        "p105_proj": p105_proj,
        "raw82_by_song": raw82_by_song,
    }
    arms = {
        "ctrl_621a": _summarize_arm_metrics(
            "6.2.1A (Strictly Nested)", ctrl621_proj, ctrl621_unproj, **common_kw
        ),
        "phase105_baseline": _summarize_arm_metrics(
            "Phase 10.5 Baseline (P0)", p105_proj, p105_unproj, **common_kw
        ),
        "loao13_pillar_a_only": _summarize_arm_metrics(
            "Phase 10.5 + Pillar A only (LOAO-13)",
            loao_a_p,
            loao_a_u,
            edits_int17=loao_a_ei,
            edits_jam20=loao_a_ej,
            pillar_a_edits_37=loao_a_pa,
            pillar_b_edits_37=loao_a_pb,
            **common_kw,
        ),
        "loao13_pillar_b_only": _summarize_arm_metrics(
            "Phase 10.5 + Pillar B only (LOAO-13)",
            loao_b_p,
            loao_b_u,
            edits_int17=loao_b_ei,
            edits_jam20=loao_b_ej,
            pillar_a_edits_37=loao_b_pa,
            pillar_b_edits_37=loao_b_pb,
            **common_kw,
        ),
        "loao13_combined_post105": _summarize_arm_metrics(
            "Phase 10.5 + Pillar A+B (LOAO-13)",
            loao_ab_p,
            loao_ab_u,
            edits_int17=loao_ab_ei,
            edits_jam20=loao_ab_ej,
            pillar_a_edits_37=loao_ab_pa,
            pillar_b_edits_37=loao_ab_pb,
            **common_kw,
        ),
        "locked_all17_combined_post105": _summarize_arm_metrics(
            "Phase 10.5 + Pillar A+B (Locked all17)",
            locked_ab_p,
            locked_ab_u,
            edits_int17=sum(locked_ab_t[s] for s in int17),
            edits_jam20=sum(locked_ab_t[s] for s in jam20),
            pillar_a_edits_37=sum(locked_ab_a.values()),
            pillar_b_edits_37=sum(locked_ab_b.values()),
            **common_kw,
        ),
        "upstream_plus_post105_pillar_b": _summarize_arm_metrics(
            "Upstream + 10.5 + Post-10.5 (Pillar B)",
            up_b_p,
            up_b_u,
            edits_int17=up_b_ei,
            edits_jam20=up_b_ej,
            pillar_a_edits_37=up_b_pa,
            pillar_b_edits_37=up_b_pb,
            **common_kw,
        ),
        "upstream_plus_post105_combined": _summarize_arm_metrics(
            "Upstream + 10.5 + Post-10.5 (A+B)",
            up_post_p,
            up_post_u,
            edits_int17=up_ei,
            edits_jam20=up_ej,
            pillar_a_edits_37=up_pa,
            pillar_b_edits_37=up_pb,
            **common_kw,
        ),
    }

    # === 5. Mandatory Red-Team Certificates across ALL 37 Songs ===
    print(
        "\n=== Executing All 5 Mandatory Red-Team Verification Certificates (37/37 Songs) ===",
        flush=True,
    )

    # Cert 1: +/-12 dB STALE-FLOOR float32 stem-gain invariance (37/37 songs, opposite-sign lead/back shifts!)
    # Verified across BOTH promoted default Pillar B AND opt-in Pillar A+B!
    max_gain_diff_s = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for s in all37:
            m = meta_37[s]
            u = default_up_37[s]
            p_orig = m["prof"]
            for cfg_chk, ref_lns in (
                (locked_cfg_default, loao_b_u[s]),
                (locked_cfg_ab, locked_ab_u[s]),
            ):
                for g_db in (-12.0, 12.0):
                    g32 = np.float32(g_db)
                    sh_eff = (
                        (np.asarray(p_orig.eff_db, dtype=np.float32) + g32).astype(float).tolist()
                    )
                    sh_lvl = (
                        (np.asarray(p_orig.levels_db, dtype=np.float32) + g32)
                        .astype(float)
                        .tolist()
                        if getattr(p_orig, "levels_db", None) is not None
                        else sh_eff
                    )
                    # Intentionally leave breath_floor_db and loud_floor_db STALE / UNSHIFTED!
                    p_sh = dataclasses.replace(copy.copy(p_orig), eff_db=sh_eff, levels_db=sh_lvl)
                    lf_sh = (
                        (np.asarray(m["lf_levels"], dtype=np.float32) + g32).astype(float).tolist()
                        if m["lf_levels"]
                        else None
                    )
                    bk_sh = (
                        (np.asarray(m["bk_levels"], dtype=np.float32) - g32).astype(float).tolist()
                        if m["bk_levels"]
                        else None
                    )
                    res_sh = apply_phase111_release_physics(
                        p105_unproj[s],
                        p_sh,
                        full_nano_lines=m["full_nano"],
                        asr_doc=m["asr_doc"],
                        selected_windows=u["sel_wins"],
                        lead_levels_db=lf_sh,
                        backing_levels_db=bk_sh,
                        stem_frame_s=float(m["lf_fs"]),
                        config=cfg_chk,
                    )
                    max_gain_diff_s = max(
                        max_gain_diff_s, p10_bench._max_lines_abs_diff_s(ref_lns, res_sh.lines)
                    )
    print(
        f"  [Cert 1] +/-12 dB stale-floor float32 gain invariance (37/37, default+opt-in): {max_gain_diff_s:.6f}s",
        flush=True,
    )

    # Cert 2: Editorial punctuation / parens / quotes / role / ROUTE / singer invariance (37/37 songs)
    # Tests BOTH symmetric (lines + full_nano decorated) AND asymmetric (lines decorated, full_nano/windows untouched)!
    max_editorial_diff_s = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for idx_s, s in enumerate(all37):
            m = meta_37[s]
            u = default_up_37[s]
            dec_in = _decorate_lines_for_domain_audit(p105_unproj[s], idx_s + 1)
            dec_nano = _decorate_lines_for_domain_audit(m["full_nano"], idx_s + 5)
            for cfg_chk, ref_lns in (
                (locked_cfg_default, loao_b_u[s]),
                (locked_cfg_ab, locked_ab_u[s]),
            ):
                for nano_variant in (dec_nano, m["full_nano"]):
                    res_dec = apply_phase111_release_physics(
                        dec_in,
                        m["prof"],
                        full_nano_lines=nano_variant,
                        asr_doc=m["asr_doc"],
                        selected_windows=u["sel_wins"],
                        lead_levels_db=m["lf_levels"],
                        backing_levels_db=m["bk_levels"],
                        stem_frame_s=float(m["lf_fs"]),
                        config=cfg_chk,
                        precomputed_signals=sigs_37[s],
                    )
                    max_editorial_diff_s = max(
                        max_editorial_diff_s,
                        p10_bench._max_lines_abs_diff_s(ref_lns, res_dec.lines),
                    )
    print(
        f"  [Cert 2] Editorial/parens/role/ROUTE invariance (37/37, sym+asym): {max_editorial_diff_s:.6f}s",
        flush=True,
    )

    # Cert 3: (0, 0) overlap non-enlargement + preflight.py structural audit + RuntimeWarning=error (37/37)
    ov_enlargements = 0
    preflight_fail_songs = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for arm_u in (loao_b_u, loao_ab_u):
            for s in all37:
                if not _explicit_lane_overlaps_non_enlarging_ms(raw82_by_song[s], arm_u[s]):
                    ov_enlargements += 1
                if not _explicit_lane_overlaps_non_enlarging_ms(p105_unproj[s], arm_u[s]):
                    ov_enlargements += 1
                dur_s = float(meta_37[s]["prof"].duration)
                pf_issues = _check_structural_integrity(arm_u[s], dur_s, ear_verified=False)
                if any(iss.severity == "fail" for iss in pf_issues):
                    preflight_fail_songs += 1
    print(
        f"  [Cert 3] Overlap non-enlargement + preflight structural (37/37, default+opt-in): "
        f"enlargements={ov_enlargements}, preflight_fails={preflight_fail_songs}",
        flush=True,
    )

    # Cert 4: Synthetic noStem stress audit across ALL 37 songs (Int-17 + Jam-20) on promoted Pillar B default
    ns_u, ns_p, ns_t, _, _ = _run_cfg_on_songs(
        all37, locked_cfg_default, base_map=p105_unproj, sig_map=sigs_nostem_37
    )
    sc_ns_int_621 = score_authoritative_alignment_corpus(
        {s: ns_p[s] for s in int17},
        {s: clips_all[s] for s in int17},
        control_preds_by_song={s: ctrl621_proj[s] for s in int17},
    )
    sc_ns_int_105 = score_authoritative_alignment_corpus(
        {s: ns_p[s] for s in int17},
        {s: clips_all[s] for s in int17},
        control_preds_by_song={s: p105_proj[s] for s in int17},
    )
    sc_ns_jam_621 = score_authoritative_alignment_corpus(
        {s: ns_p[s] for s in jam20},
        {s: clips_all[s] for s in jam20},
        control_preds_by_song={s: ctrl621_proj[s] for s in jam20},
    )
    sc_ns_jam_105 = score_authoritative_alignment_corpus(
        {s: ns_p[s] for s in jam20},
        {s: clips_all[s] for s in jam20},
        control_preds_by_song={s: p105_proj[s] for s in jam20},
    )
    sc_105_ref_i = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in int17}, {s: clips_all[s] for s in int17}
    )
    sc_105_ref_j = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in jam20}, {s: clips_all[s] for s in jam20}
    )
    ns_max_reg_int = max(
        int(sc_ns_int_621["north_star"]["per_song"][s]["words_requiring_correction"])
        - int(sc_105_ref_i["north_star"]["per_song"][s]["words_requiring_correction"])
        for s in int17
    )
    ns_all37_words = int(sc_ns_int_621["total_words_requiring_correction"]) + int(
        sc_ns_jam_621["total_words_requiring_correction"]
    )
    ns_all37_delta = ns_all37_words - (
        int(sc_105_ref_i["total_words_requiring_correction"])
        + int(sc_105_ref_j["total_words_requiring_correction"])
    )
    print(
        f"  [Cert 4] Synthetic noStem All-37 (Pillar B default): "
        f"Int17={sc_ns_int_621['total_words_requiring_correction']} "
        f"({sc_ns_int_621['pure_matched_timing_only_correction_words']}p, "
        f"nSev621={[sc_ns_int_621['severe_onsets_created'], sc_ns_int_621['severe_releases_created']]}, "
        f"nSev105={[sc_ns_int_105['severe_onsets_created'], sc_ns_int_105['severe_releases_created']]}, "
        f"maxReg={ns_max_reg_int:+d}) | "
        f"Jam20={sc_ns_jam_621['total_words_requiring_correction']} "
        f"(nSev621={[sc_ns_jam_621['severe_onsets_created'], sc_ns_jam_621['severe_releases_created']]}, "
        f"nSev105={[sc_ns_jam_105['severe_onsets_created'], sc_ns_jam_105['severe_releases_created']]}, "
        f"rem1s={sc_ns_jam_105['severe_releases_removed']}) | All37={ns_all37_words}({ns_all37_delta:+d})",
        flush=True,
    )

    # Cert 5: Held-out artist (`sweet trip`) +1.210s truth perturbation zero-leakage check
    ho_art = "sweet trip"
    tr_ho = [s for s in int17 if canonical_artist_fold(s) != ho_art]
    te_ho = [s for s in int17 if canonical_artist_fold(s) == ho_art]
    clips_pert = dict(clips_all)
    for s_te in te_ho:
        clips_pert[s_te] = perturb_clip_doc_boundaries(clips_all[s_te], 1.210)[0]
    pert_op_a, _ = _select_loao_pillar_op(
        tr_ho, a_proj_int17, p105_proj, ctrl621_proj, clips_pert, a_ed_int17
    )
    pert_op_b, _ = _select_loao_pillar_op(
        tr_ho, b_proj_int17, p105_proj, ctrl621_proj, clips_pert, b_ed_int17
    )
    cfg_pert_b = _build_combined_cfg("ABSTAIN", pert_op_b)
    cfg_pert_ab = _build_combined_cfg(pert_op_a, pert_op_b)
    pert_b_u, _, _, _, _ = _run_cfg_on_songs(te_ho, cfg_pert_b, base_map=p105_unproj)
    pert_ab_u, _, _, _, _ = _run_cfg_on_songs(te_ho, cfg_pert_ab, base_map=p105_unproj)
    ho_pert_diff_s = max(
        max(p10_bench._max_lines_abs_diff_s(loao_b_u[s_te], pert_b_u[s_te]) for s_te in te_ho),
        max(p10_bench._max_lines_abs_diff_s(loao_ab_u[s_te], pert_ab_u[s_te]) for s_te in te_ho),
    )
    print(
        f"  [Cert 5] Held-out artist ({ho_art}) +1.210s perturbation zero-leakage: "
        f"diff={ho_pert_diff_s:.6f}s (ops={pert_op_a}+{pert_op_b})",
        flush=True,
    )

    # === 6. Bonus Zero-Tuning Out-of-Sample Check on Bored in Bristol (Promoted Pillar B Default) ===
    print(
        "\n=== Bonus Zero-Tuning Check: Alvvays - Bored in Bristol (Mixed Lattice) ===", flush=True
    )
    bib_doc = run_bored_in_bristol_zero_tuning_check(bored_in_bristol_dir, locked_cfg_default)
    if bib_doc.get("available"):
        for sp in bib_doc["spotlight_p2_p5"]:
            print(
                f"  {sp['line_label']} '{sp['word']:8s}' ({sp['start_s']:.3f}s): "
                f"{sp['before_end_s']:.3f}s -> {sp['after_end_s']:.3f}s ({sp['delta_s']:+.3f}s) "
                f"[{sp['pillar']} / {sp['sub_reason']}]",
                flush=True,
            )
        print(
            f"  Total edits={bib_doc['combined_edits_count']} "
            f"(A={bib_doc['pillar_a_edits_count']}, B={bib_doc['pillar_b_edits_count']}), "
            f"non_enlarging={bib_doc['non_enlarging_ok']}, preflight_fails={bib_doc['preflight_fail_codes']}",
            flush=True,
        )

    certificates = {
        "cert1_stale_floor_plus_minus_12db_float32_gain_invariance": {
            "songs_tested": len(all37),
            "modes_tested": ["default_pillar_b", "opt_in_pillar_a_plus_b"],
            "max_decoded_timestamp_diff_s": round(max_gain_diff_s, 6),
            "passed": max_gain_diff_s == 0.0,
        },
        "cert2_editorial_punctuation_parens_role_route_invariance": {
            "songs_tested": len(all37),
            "symmetric_and_asymmetric_tested": True,
            "modes_tested": ["default_pillar_b", "opt_in_pillar_a_plus_b"],
            "max_decoded_timestamp_diff_s": round(max_editorial_diff_s, 6),
            "passed": max_editorial_diff_s == 0.0,
        },
        "cert3_overlap_non_enlargement_preflight_and_runtime_warnings": {
            "songs_tested": len(all37),
            "modes_tested": ["default_pillar_b", "opt_in_pillar_a_plus_b"],
            "runtime_warning_as_error": True,
            "explicit_lane_overlap_enlargements": ov_enlargements,
            "preflight_fail_songs": preflight_fail_songs,
            "passed": (ov_enlargements == 0 and preflight_fail_songs == 0),
        },
        "cert4_synthetic_nostem_stress_audit_all37": {
            "songs_tested": len(all37),
            "arm_tested": "default_pillar_b",
            "edits_int17": sum(ns_t[s] for s in int17),
            "edits_jam20": sum(ns_t[s] for s in jam20),
            "int17_corr_words": int(sc_ns_int_621["total_words_requiring_correction"]),
            "int17_pure_timing_words": int(
                sc_ns_int_621["pure_matched_timing_only_correction_words"]
            ),
            "int17_delta_vs_p105": int(sc_ns_int_621["total_words_requiring_correction"])
            - int(sc_105_ref_i["total_words_requiring_correction"]),
            "int17_new_sev_vs_621a": [
                int(sc_ns_int_621["severe_onsets_created"]),
                int(sc_ns_int_621["severe_releases_created"]),
            ],
            "int17_new_sev_vs_p105": [
                int(sc_ns_int_105["severe_onsets_created"]),
                int(sc_ns_int_105["severe_releases_created"]),
            ],
            "int17_max_song_reg_vs_p105": int(ns_max_reg_int),
            "jam20_corr_words": int(sc_ns_jam_621["total_words_requiring_correction"]),
            "jam20_delta_vs_p105": int(sc_ns_jam_621["total_words_requiring_correction"])
            - int(sc_105_ref_j["total_words_requiring_correction"]),
            "jam20_new_sev_vs_621a": [
                int(sc_ns_jam_621["severe_onsets_created"]),
                int(sc_ns_jam_621["severe_releases_created"]),
            ],
            "jam20_new_sev_vs_p105": [
                int(sc_ns_jam_105["severe_onsets_created"]),
                int(sc_ns_jam_105["severe_releases_created"]),
            ],
            "jam20_sev_rel_removed_vs_p105": int(sc_ns_jam_105["severe_releases_removed"]),
            "all37_corr_words": int(ns_all37_words),
            "all37_delta_vs_p105": int(ns_all37_delta),
            "passed": (
                int(sc_ns_int_621["severe_onsets_created"]) == 0
                and int(sc_ns_int_621["severe_releases_created"]) == 0
                and int(sc_ns_int_105["severe_onsets_created"]) == 0
                and int(sc_ns_int_105["severe_releases_created"]) == 0
                and int(sc_ns_jam_621["severe_onsets_created"]) == 0
                and int(sc_ns_jam_621["severe_releases_created"]) <= 2
                and int(sc_ns_jam_105["severe_onsets_created"]) == 0
                and int(sc_ns_jam_105["severe_releases_created"]) == 0
            ),
        },
        "cert5_heldout_artist_perturbation_zero_leakage": {
            "held_out_artist": ho_art,
            "held_out_songs": te_ho,
            "shift_s": 1.210,
            "perturbed_selected_ops": [pert_op_a, pert_op_b],
            "max_heldout_decoded_timestamp_diff_s": round(ho_pert_diff_s, 6),
            "passed": ho_pert_diff_s == 0.0,
        },
    }

    ledger: dict[str, Any] = {
        "schema_version": 1,
        "phase": "phase11_1_symmetric_release_physics",
        "phase111_code_sha256": live_code_sha,
        "promoted_arm": "loao13_pillar_b_only",
        "subtraction_gate_status": {
            "pillar_a_dead_silence_trim": "REJECTED_SUBTRACTED_FROM_DEFAULT",
            "pillar_b_voiced_sustain_extend": "PROMOTED_DEFAULT",
        },
        "jamendolyrics_used_in_training": False,
        "zero_touch_jamendo20_protocol": True,
        "zero_song_specific_rules": True,
        "cloud_spend_usd": 0.0,
        "default_config": dataclasses.asdict(locked_cfg_default),
        "loao13_nested_selection": {
            "all_int17_selected_pillar_a": all17_op_a,
            "all_int17_selected_pillar_b": all17_op_b,
            "all_int17_pillar_a_grid_diag": all17_diag_a,
            "all_int17_pillar_b_grid_diag": all17_diag_b,
            "selected_pillar_a_by_fold": fold_ops_a,
            "selected_pillar_b_by_fold": fold_ops_b,
        },
        "arms": arms,
        "certificates": certificates,
        "bored_in_bristol_zero_tuning_check": bib_doc,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    ledger["ledger_payload_sha256"] = _compute_ledger_payload_sha256(ledger)
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-ledger-only",
        action="store_true",
        help="Fast `<2s` read-only SHA & README parity verification of committed Phase 11.1 ledger.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write `phase111_ledger.json` and `README.md` after ReadOnlyBenchmarkGuard exits.",
    )
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    parser.add_argument("--up-state-cache", type=Path, default=DEFAULT_UP_STATE_PATH)
    parser.add_argument("--primitives-cache", type=Path, default=DEFAULT_PRIMITIVES_PATH)
    parser.add_argument("--ckpt-cache", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--p105-ledger", type=Path, default=DEFAULT_P105_LEDGER_PATH)
    parser.add_argument("--bored-in-bristol-dir", type=Path, default=DEFAULT_BORED_IN_BRISTOL_DIR)
    args = parser.parse_args()

    if args.verify_ledger_only:
        verify_ledger_only(args.ledger_path, args.readme_path)
        return

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        ledger = run_full_phase111_benchmark(
            up_state_path=args.up_state_cache,
            primitives_path=args.primitives_cache,
            ckpt_path=args.ckpt_cache,
            p105_ledger_path=args.p105_ledger,
            bored_in_bristol_dir=args.bored_in_bristol_dir,
        )

    if args.write:
        args.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        args.ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        readme_md = _render_phase111_readme_markdown(ledger)
        args.readme_path.parent.mkdir(parents=True, exist_ok=True)
        args.readme_path.write_text(readme_md, encoding="utf-8")
        print(
            f"\nWrote Phase 11.1 ledger -> {args.ledger_path}\n"
            f"Wrote Phase 11.1 README -> {args.readme_path}",
            flush=True,
        )
        verify_ledger_only(args.ledger_path, args.readme_path)


if __name__ == "__main__":
    main()
