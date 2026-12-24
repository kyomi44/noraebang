#!/usr/bin/env python3
# ruff: noqa: E402
"""Authoritative Phase 10 / 10A.1 Artist- & Inner-Bucket-Nested MBR Lattice Benchmark.

Executes 100% self-contained under `ReadOnlyBenchmarkGuard` by default:
1. **Production-Matched Artist- & Inner-Bucket-Nested `int9` Stage 5.4 Upstream (`SP-2`):**
   - Fits `LearnedTwoStageSelector` on `int9 \\ (ho_artist ∪ inner_val_bucket ∪ {art(s)})` across all
     `31` non-empty subsets of the 5 historical `int9` artists (`0` artist leakage across all 17
     internal songs `#1-#17`, `0` inner-bucket Stage 5.4 leakage during 3-bucket OOF, and `0`
     train/inference distribution skew against `Jamendo-20` and live `Pipeline.align`).
   - Verifies bit-exact equivalence between `int9` (`E9 = ∅`) and `evals/models/phase54_selector_frozen.json`,
     and logs the uniform-17 Stage 5.4 *Sweet Trip — Dsco* (`33 -> 70`) train/runtime skew diagnostic.
2. **End-to-End `+1.210s` Decoded Timestamp Perturbation Verification:**
   - Verifies Stage 5.4 held-out isolation across all 13 artists (`>0` mutated boundaries per artist,
     `0` held-out span delta, `>0` positive non-nested control delta).
   - Extends the `+1.210s` `perturb_clip_doc_boundaries` audit **all the way through Phase 10 target
     matching, 3-bucket inner-OOF fitting, strict inner-OOF operating-point selection, and held-out
     Viterbi decoding**, asserting `max_heldout_decoded_timestamp_diff_s == 0.0` and positive
     non-nested end-to-end control `> 0.0s`.
3. **Transparent Post-Audit Scoreboard & Governance (`Phase 10A.1`):**
   - Reports side-by-side:
     * `ctrl_621a_strictly_nested`
     * `ctrl_622_strictly_nested`
     * `p98_strictly_nested_refit`
     * `phase10a_clamped_historical` (documented pre-audit uniform-17 Stage 5.4 run: `618 / 971`)
     * `phase10a1_post_audit_de_clamped_ablation` (`post_outer_oof_audit_ablation=True`,
       `requires_fresh_prospective_batch_21_plus=True`, `line_guard_thresh == 0.0`,
       `deadzone_621a_ms == 0`, `kappa_vo_gap == 0.0`, density-normalized `pi_norm`,
       baseline-relative excess `p_sev`, operating point selected strictly on inner-3-bucket OOF).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import glob
import json
import marshal
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT / "src"))
sys.path.insert(0, str(WT_ROOT / "scripts"))

import run_phase91_learned_refiner_benchmark as p91
from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring
from run_phase52_p4_selector_benchmark import (
    DEV_ANC_PATH,
    DEV_COLD_PATH,
    EXT_CORPUS_PATH,
    JAMENDO_CACHE_DIR,
    JAMENDO_PRED_PATH,
    LOCAL_LIBRARY,
    POST_FREEZE_CORPUS_DIR,
    POST_GOLDEN_DIR,
    _fetch_jamendo_verified_clip_dict,
    _find_jamendo_song_dir,
)
from run_phase96_acoustic_stem_chooser_benchmark import (
    _count_line_fixes_and_breaks,
    _lvl_dist,
)

from deepcuts.acoustic_signals import TrackAcousticProfile, estimate_adaptive_syllable_duration_s
from deepcuts.acoustic_stem_chooser import (
    apply_phase96_endpoint_array_to_lines,
    fit_phase96_dual_view_heads,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.candidates import _lines_nearly_identical, generate_song_line_candidates
from deepcuts.clean_evidence_viterbi import (
    build_phase98_clean_evidence_features,
    decode_phase98_clean_evidence_viterbi,
    partition_inner_artist_folds,
)
from deepcuts.corrections import (
    REFINEMENT_CONTINUOUS_FEATURE_NAMES,
    RefinementTrainingExample,
    _norm_eval_word_token,
    compute_max_word_onset_shift_s,
    extract_parent_relative_refinement_features,
    load_external_singing_supervision,
    resolve_candidate_prev_line_end_s,
    score_candidate_vs_parent_detailed,
)
from deepcuts.errors import DeepcutsError
from deepcuts.evals import _is_lead_globally_gutted
from deepcuts.intra_phrase_fusion import (
    run_phase62_intraphrase_fusion,
    select_phase62_disagreement_windows,
)
from deepcuts.joint_span_seam_viterbi import (
    build_phase97_span_and_seam_tensors,
    fit_phase97_span_and_seam_heads,
    predict_phase97_span_and_seam_probabilities,
)
from deepcuts.models import Line
from deepcuts.phase10_mbr_lattice import (
    FrozenPhase10MbrLatticeBundle,
    _update_ss_marginal_columns,
    apply_phase10_endpoint_array_to_lines,
    build_phase10_mbr_lattice_features,
    build_phase10_span_and_seam_tensors,
    compute_phase10_mbr_lattice_code_sha256,
    decode_phase10_mbr_viterbi,
    fit_phase10_mbr_lattice_heads,
    perturb_clip_doc_boundaries,
    predict_phase10_marginal_and_severe_probabilities,
    predict_phase10_span_and_seam_probabilities,
    run_canonical_phase10_mbr_lattice,
    run_sanitized_stage94a_prepass,
)
from deepcuts.phase72_rescue import run_phase72_post_fusion_rescue
from deepcuts.phase82_micro_seams import run_phase82_micro_seam_refinement
from deepcuts.phrase_repair import (
    dict_lines_to_models,
    run_canonical_phase59_post_selector_recipe,
)
from deepcuts.research_harness import (
    SONG_PERFECTION_TIER_KEYS,
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
    sha256_canonical_json,
)
from deepcuts.seam_sequence_selector import apply_corroborated_stop_bloom_seam_fusion
from deepcuts.selector import (
    MULTI_ALL_FEATURE_NAMES,
    MULTI_UNARY_CONTINUOUS_NAMES,
    MULTI_UNARY_FEATURE_NAMES,
    DualRegimeRefinementScorer,
    FrozenSelectorBundle,
    LearnedMultiCandidateSelector,
    LearnedTwoStageSelector,
    ParentRelativeRefinementScorer,
    _forward_backward_kstate,
    _line_bounds,
    _project_graph_to_base_2cand,
    build_multi_candidate_song_graph,
    compute_multi_candidate_ground_truth_losses_s,
    is_macro_refinement_regime,
)
from deepcuts.stages.align import find_pure_backing_choir_spans
from deepcuts.stages.align.islands import VocalFeatures

# De-clamped Phase 10A.1 operating-point grid (evaluated STRICTLY on inner-3-bucket OOF!):
# Permanently enforces `line_guard_thresh_* == 0.0`, `deadzone_621a_ms == 0`, `kappa_vo_gap == 0.0`.
PHASE10A1_DE_CLAMPED_OPERATING_GRID: tuple[dict[str, Any], ...] = (
    {
        "op_id": "control_621a_abstain",
        "abstain_to_621a": True,
        "mbr_mode": "linear",
        "alpha_span": 0.45,
        "mbr_sharpness": 1.60,
        "tau_anchored": 0.030,
        "tau_anchor_free": 0.015,
        "tau_vocable_bonus": 0.14,
        "beta_sev_s": 0.70,
        "beta_sev_e": 0.85,
        "beta_miss_s": 0.10,
        "beta_miss_e": 0.14,
        "gamma_seam": 0.34,
        "beta_seam_harm": 0.24,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_linear_mbr_aggr",
        "abstain_to_621a": False,
        "mbr_mode": "linear",
        "alpha_span": 0.48,
        "mbr_sharpness": 1.75,
        "tau_anchored": 0.022,
        "tau_anchor_free": 0.010,
        "tau_vocable_bonus": 0.12,
        "beta_sev_s": 0.60,
        "beta_sev_e": 0.75,
        "beta_miss_s": 0.08,
        "beta_miss_e": 0.12,
        "gamma_seam": 0.35,
        "beta_seam_harm": 0.22,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_linear_mbr_bal",
        "abstain_to_621a": False,
        "mbr_mode": "linear",
        "alpha_span": 0.45,
        "mbr_sharpness": 1.60,
        "tau_anchored": 0.030,
        "tau_anchor_free": 0.015,
        "tau_vocable_bonus": 0.14,
        "beta_sev_s": 0.75,
        "beta_sev_e": 0.95,
        "beta_miss_s": 0.10,
        "beta_miss_e": 0.14,
        "gamma_seam": 0.34,
        "beta_seam_harm": 0.24,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_linear_mbr_mod",
        "abstain_to_621a": False,
        "mbr_mode": "linear",
        "alpha_span": 0.44,
        "mbr_sharpness": 1.55,
        "tau_anchored": 0.038,
        "tau_anchor_free": 0.018,
        "tau_vocable_bonus": 0.15,
        "beta_sev_s": 0.95,
        "beta_sev_e": 1.20,
        "beta_miss_s": 0.11,
        "beta_miss_e": 0.15,
        "gamma_seam": 0.33,
        "beta_seam_harm": 0.25,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_linear_mbr_safe",
        "abstain_to_621a": False,
        "mbr_mode": "linear",
        "alpha_span": 0.42,
        "mbr_sharpness": 1.50,
        "tau_anchored": 0.046,
        "tau_anchor_free": 0.022,
        "tau_vocable_bonus": 0.16,
        "beta_sev_s": 1.20,
        "beta_sev_e": 1.50,
        "beta_miss_s": 0.12,
        "beta_miss_e": 0.16,
        "gamma_seam": 0.32,
        "beta_seam_harm": 0.26,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_linear_mbr_strict_sev",
        "abstain_to_621a": False,
        "mbr_mode": "linear",
        "alpha_span": 0.42,
        "mbr_sharpness": 1.50,
        "tau_anchored": 0.052,
        "tau_anchor_free": 0.025,
        "tau_vocable_bonus": 0.18,
        "beta_sev_s": 1.55,
        "beta_sev_e": 1.90,
        "beta_miss_s": 0.12,
        "beta_miss_e": 0.16,
        "gamma_seam": 0.32,
        "beta_seam_harm": 0.28,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_logsurv_mbr_aggr",
        "abstain_to_621a": False,
        "mbr_mode": "log_survival",
        "alpha_span": 0.48,
        "mbr_sharpness": 1.75,
        "tau_anchored": 0.022,
        "tau_anchor_free": 0.010,
        "tau_vocable_bonus": 0.12,
        "beta_sev_s": 0.65,
        "beta_sev_e": 0.80,
        "beta_miss_s": 0.08,
        "beta_miss_e": 0.12,
        "gamma_seam": 0.35,
        "beta_seam_harm": 0.22,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_logsurv_mbr_bal",
        "abstain_to_621a": False,
        "mbr_mode": "log_survival",
        "alpha_span": 0.45,
        "mbr_sharpness": 1.60,
        "tau_anchored": 0.030,
        "tau_anchor_free": 0.015,
        "tau_vocable_bonus": 0.14,
        "beta_sev_s": 0.85,
        "beta_sev_e": 1.05,
        "beta_miss_s": 0.10,
        "beta_miss_e": 0.14,
        "gamma_seam": 0.34,
        "beta_seam_harm": 0.24,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_logsurv_mbr_mod",
        "abstain_to_621a": False,
        "mbr_mode": "log_survival",
        "alpha_span": 0.44,
        "mbr_sharpness": 1.55,
        "tau_anchored": 0.038,
        "tau_anchor_free": 0.018,
        "tau_vocable_bonus": 0.15,
        "beta_sev_s": 1.05,
        "beta_sev_e": 1.30,
        "beta_miss_s": 0.11,
        "beta_miss_e": 0.15,
        "gamma_seam": 0.33,
        "beta_seam_harm": 0.25,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_logsurv_mbr_safe",
        "abstain_to_621a": False,
        "mbr_mode": "log_survival",
        "alpha_span": 0.42,
        "mbr_sharpness": 1.50,
        "tau_anchored": 0.046,
        "tau_anchor_free": 0.022,
        "tau_vocable_bonus": 0.16,
        "beta_sev_s": 1.30,
        "beta_sev_e": 1.60,
        "beta_miss_s": 0.12,
        "beta_miss_e": 0.16,
        "gamma_seam": 0.32,
        "beta_seam_harm": 0.26,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
    {
        "op_id": "p10a1_logsurv_mbr_strict_sev",
        "abstain_to_621a": False,
        "mbr_mode": "log_survival",
        "alpha_span": 0.42,
        "mbr_sharpness": 1.50,
        "tau_anchored": 0.052,
        "tau_anchor_free": 0.025,
        "tau_vocable_bonus": 0.18,
        "beta_sev_s": 1.65,
        "beta_sev_e": 2.05,
        "beta_miss_s": 0.12,
        "beta_miss_e": 0.16,
        "gamma_seam": 0.32,
        "beta_seam_harm": 0.28,
        "kappa_vo_gap": 0.0,
        "deadzone_621a_ms": 0,
        "line_guard_thresh_anchored": 0.0,
        "line_guard_thresh_anchor_free": 0.0,
    },
)

# Transparent pre-audit `Phase 10A` historical record (uniform-17 Stage 5.4 + 6 clamps prior to audit)
PHASE10A_CLAMPED_HISTORICAL_RECORD: dict[str, Any] = {
    "historical_pre_audit_uniform17_stage54_run": True,
    "frozen": False,
    "upstream_stage54_regime": "uniform_17_song_refit_with_dsco_70_skew",
    "selected_all_int17_operating_point": "p10_logsurv_mbr_hypercons_lg15_dz105",
    "int17_total_words_requiring_correction": 618,
    "int17_pure_matched_timing_only_correction_words": 402,
    "int17_zero_correction_songs": 0,
    "int17_matched_zero_timing_correction_songs": 0,
    "int17_near_lock_le2_corrections_songs": 2,
    "int17_severe_onsets_gt_1s": 50,
    "int17_severe_releases_gt_1s": 63,
    "int17_new_severe_vs_621a": [0, 2],
    "int17_new_severe_vs_622": [0, 2],
    "jam20_total_words_requiring_correction": 971,
    "jam20_severe_onsets_gt_1s": 13,
    "jam20_severe_releases_gt_1s": 100,
    "jam20_new_severe_vs_621a": [1, 1],
    "all37_total_words_requiring_correction": 1589,
    "uniform17_baselines_for_reference": {
        "ctrl_621a_uniform17_int17": 739,
        "ctrl_622_uniform17_int17": 730,
        "p98_refit_uniform17_int17": 622,
        "p98_refit_uniform17_jam20": 919,
        "dsco_621a_uniform17_errors": 70,
    },
    "six_root_causes_identified_in_audit": [
        "1. Boolean OR clamp bug `((nb_s_v < 1.99) | (nb_s621 >= 0.99))` penalizing ~100% of >0.78s rescues",
        "2. Post-DP `deadzone_621a_ms` (`1.65 * dz_s` up to 173ms) snapping valid rescues back to raw 6.2.1A",
        "3. Unnormalized duplicate near-base candidate density (5-8x multiplicity weight) inside `pi_norm`",
        "4. `line_guard_thresh > 0` (`lg04..lg15`) seam-blind log-survival line rollbacks",
        "5. Hardcoded `0.38` cliff on `p_sev` giving 0.0 penalty to `p_e_sev = 0.35` on Dsco (+1.8s sh_b)",
        "6. Uniform-17 Stage 5.4 refit derailing Dsco upstream (`33 -> 70`) and causing train/inference skew vs int9",
    ],
}


def _lines_to_spans(lines: list[Line]) -> list[tuple[float | None, float | None]]:
    return [
        (
            round(float(w.start), 4) if w.start is not None else None,
            round(float(w.end), 4) if w.end is not None else None,
        )
        for ln in lines
        for w in ln.words
    ]


def _max_lines_abs_diff_s(lines_a: list[Line], lines_b: list[Line]) -> float:
    mx = 0.0
    for la, lb in zip(lines_a, lines_b, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
            if wa.start is None and wb.start is None:
                pass
            elif wa.start is None or wb.start is None:
                return float("inf")
            else:
                mx = max(mx, abs(float(wa.start) - float(wb.start)))
            if wa.end is None and wb.end is None:
                pass
            elif wa.end is None or wb.end is None:
                return float("inf")
            else:
                mx = max(mx, abs(float(wa.end) - float(wb.end)))
    return mx


def _lines_canonical_hash(lines: list[Line]) -> str:
    return sha256_canonical_json([ln.model_dump(mode="json") for ln in lines])


def align_clip_doc_to_graph_lines(
    clip_doc: dict[str, Any],
    graph_ref_lines: list[Line],
) -> dict[str, Any]:
    """Song-agnostic topological projection of `clip_doc` onto `graph_ref_lines` (`len == num_lines`)."""
    raw_gt = list(clip_doc.get("lines") or [])
    if len(raw_gt) == len(graph_ref_lines):
        aligned_rows = []
        for i, entry in enumerate(raw_gt):
            if isinstance(entry, dict) and entry.get("transcription_excluded") is True:
                aligned_rows.append({"line": i + 1, "words": []})
            else:
                aligned_rows.append(entry)
        return {**clip_doc, "lines": aligned_rows}

    def _b_toks(ln: Line) -> tuple[str, ...]:
        return tuple(
            _norm_eval_word_token(w.text) for w in ln.words if _norm_eval_word_token(w.text)
        )

    def _g_toks(entry: dict[str, Any]) -> tuple[str, ...]:
        if entry.get("transcription_excluded") is True:
            return ()
        return tuple(
            _norm_eval_word_token(
                str(r[0] if isinstance(r, list) else r.get("word", r.get("text", "")))
            )
            for r in entry.get("words", [])
            if _norm_eval_word_token(
                str(r[0] if isinstance(r, list) else r.get("word", r.get("text", "")))
            )
        )

    b_seq = [_b_toks(ln) for ln in graph_ref_lines]
    g_seq = [_g_toks(e) for e in raw_gt]
    out_rows: list[dict[str, Any]] = [
        {"line": i + 1, "words": []} for i in range(len(graph_ref_lines))
    ]

    sm = SequenceMatcher(None, b_seq, g_seq, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for off in range(i2 - i1):
                bi, gj = i1 + off, j1 + off
                if b_seq[bi]:
                    out_rows[bi] = raw_gt[gj]
        elif tag == "replace":
            bi = i1
            gj = j1
            while bi < i2 and gj < j2:
                if not g_seq[gj]:
                    gj += 1
                    continue
                if b_seq[bi] == g_seq[gj]:
                    out_rows[bi] = raw_gt[gj]
                    bi += 1
                    gj += 1
                    continue
                matched_merge = False
                for k_span in range(2, min(5, i2 - bi + 1)):
                    concat_b = tuple(
                        tok for sub_i in range(bi, bi + k_span) for tok in b_seq[sub_i]
                    )
                    if (
                        concat_b
                        and concat_b == g_seq[gj]
                        and len(raw_gt[gj].get("words", []))
                        == sum(
                            len(graph_ref_lines[sub_i].words) for sub_i in range(bi, bi + k_span)
                        )
                    ):
                        g_words = list(raw_gt[gj]["words"])
                        cursor = 0
                        for sub_i in range(bi, bi + k_span):
                            nw_sub = len(graph_ref_lines[sub_i].words)
                            out_rows[sub_i] = {
                                "line": sub_i + 1,
                                "words": g_words[cursor : cursor + nw_sub],
                            }
                            cursor += nw_sub
                        bi += k_span
                        gj += 1
                        matched_merge = True
                        break
                if not matched_merge:
                    if any(b_seq[bi] == g_seq[g_ahead] for g_ahead in range(gj + 1, j2)):
                        gj += 1
                    else:
                        bi += 1

    return {**clip_doc, "lines": out_rows}


# ==============================================================================
# Bit-Exact Vectorized & Pre-Memoized `LearnedTwoStageSelector` Cross-Fitter
# ==============================================================================


def _fast_vec_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    *,
    l2_reg: float,
    nonneg_cols: tuple[int, ...],
    nonpos_cols: tuple[int, ...],
    max_iter: int = 160,
    lr: float = 0.25,
) -> tuple[float, list[float]]:
    if len(X) == 0:
        return (0.0, [])
    d = X.shape[1]
    tot_w = float(sw.sum()) + 1e-9
    pos_rate = min(0.95, max(0.05, float((sw * y).sum()) / tot_w))
    bias = math.log(pos_rate / (1.0 - pos_rate))
    w = np.zeros(d, dtype=np.float64)
    nn_idx = [k for k in nonneg_cols if 0 <= k < d]
    np_idx = [k for k in nonpos_cols if 0 <= k < d]
    for _ in range(max_iter):
        z = np.clip(bias + X @ w, -35.0, 35.0)
        p = np.where(z >= 35.0, 1.0, np.where(z <= -35.0, 0.0, 1.0 / (1.0 + np.exp(-z))))
        err = sw * (p - y)
        g_b = float(err.sum()) / tot_w
        g_w = (l2_reg * w + X.T @ err) / tot_w
        gnorm = math.sqrt(g_b * g_b + float(np.dot(g_w, g_w)))
        if gnorm < 1e-6:
            break
        bias -= lr * g_b
        w -= lr * g_w
        if nn_idx:
            w[nn_idx] = np.maximum(0.0, w[nn_idx])
        if np_idx:
            w[np_idx] = np.minimum(0.0, w[np_idx])
    return (round(float(bias), 6), [round(float(wk), 6) for wk in w])


def _fast_vec_huber(
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    *,
    l2_reg: float,
    nonneg_cols: tuple[int, ...],
    nonpos_cols: tuple[int, ...],
    huber_delta: float = 0.35,
    max_iter: int = 160,
    lr: float = 0.20,
) -> tuple[float, list[float]]:
    if len(X) == 0:
        return (0.0, [])
    d = X.shape[1]
    tot_w = float(sw.sum()) + 1e-9
    bias = float((sw * y).sum()) / tot_w
    w = np.zeros(d, dtype=np.float64)
    nn_idx = [k for k in nonneg_cols if 0 <= k < d]
    np_idx = [k for k in nonpos_cols if 0 <= k < d]
    for _ in range(max_iter):
        res = (bias + X @ w) - y
        grad_r = sw * np.where(
            np.abs(res) <= huber_delta, res, huber_delta * np.where(res > 0.0, 1.0, -1.0)
        )
        g_b = float(grad_r.sum()) / tot_w
        g_w = (l2_reg * w + X.T @ grad_r) / tot_w
        gnorm = math.sqrt(g_b * g_b + float(np.dot(g_w, g_w)))
        if gnorm < 1e-6:
            break
        bias -= lr * g_b
        w -= lr * g_w
        if nn_idx:
            w[nn_idx] = np.maximum(0.0, w[nn_idx])
        if np_idx:
            w[np_idx] = np.minimum(0.0, w[np_idx])
    return (round(float(bias), 6), [round(float(wk), 6) for wk in w])


def _fast_fit_parent_head(
    examples: list[Any],
    l2_reg: float,
    y_imp: list[int],
    y_dmg: list[int],
    y_val: list[float],
    imp_nn: tuple[int, ...],
    imp_np: tuple[int, ...],
    dmg_nn: tuple[int, ...],
    dmg_np: tuple[int, ...],
    val_nn: tuple[int, ...],
    val_np: tuple[int, ...],
) -> ParentRelativeRefinementScorer:
    head = ParentRelativeRefinementScorer(l2_reg=l2_reg)
    n_cont = len(REFINEMENT_CONTINUOUS_FEATURE_NAMES)
    if not examples:
        return head.fit([])
    raw_f = np.asarray([ex.features for ex in examples], dtype=np.float64)
    dis_obs = np.asarray(
        [bool(getattr(ex, "disagreement_observed", True)) for ex in examples], dtype=bool
    )
    ref_means = []
    ref_stds = []
    for k in range(n_cont):
        col = raw_f[dis_obs, k] if k == 0 else raw_f[:, k]
        if len(col) == 0:
            ref_means.append(0.0)
            ref_stds.append(1.0)
        else:
            mu = round(float(col.mean()), 6)
            var = float(((col - mu) ** 2).mean())
            ref_means.append(mu)
            ref_stds.append(round(math.sqrt(var) if var > 1e-8 else 1.0, 6))
    head.ref_means = ref_means
    head.ref_stds = ref_stds

    Z = raw_f.copy()
    Z[:, :n_cont] = np.clip(
        (raw_f[:, :n_cont] - np.asarray(ref_means)) / np.asarray(ref_stds), -4.0, 4.0
    )
    Z[~dis_obs, 0] = 0.0
    sw = np.asarray([float(ex.sample_weight) for ex in examples], dtype=np.float64)
    head.improve_bias, head.improve_weights = _fast_vec_logistic(
        Z,
        np.asarray(y_imp, dtype=np.float64),
        sw,
        l2_reg=l2_reg,
        nonneg_cols=imp_nn,
        nonpos_cols=imp_np,
    )
    head.damage_bias, head.damage_weights = _fast_vec_logistic(
        Z,
        np.asarray(y_dmg, dtype=np.float64),
        sw,
        l2_reg=l2_reg,
        nonneg_cols=dmg_nn,
        nonpos_cols=dmg_np,
    )
    head.mae_bias, head.mae_weights = _fast_vec_huber(
        Z,
        np.asarray(y_val, dtype=np.float64),
        sw,
        l2_reg=l2_reg,
        nonneg_cols=val_nn,
        nonpos_cols=val_np,
    )
    return head


def _batched_fit_stage1_crf(
    bgs: list[Any],
    bls: list[list[list[float]]],
    *,
    l2_reg: float = 16.0,
    oracle_temp_s: float = 0.20,
    w_init: np.ndarray | None = None,
) -> LearnedMultiCandidateSelector:
    if not bgs:
        raise DeepcutsError("_batched_fit_stage1_crf requires >=1 training song graph!")
    n_cont = len(MULTI_UNARY_CONTINUOUS_NAMES)
    n_u = len(MULTI_UNARY_FEATURE_NAMES)
    n_tot = len(MULTI_ALL_FEATURE_NAMES)
    B = len(bgs)
    L_max = max(g.num_lines for g in bgs)

    u_raw_all = np.vstack([np.asarray(g.raw_unary, dtype=np.float64).reshape(-1, n_u) for g in bgs])
    means = u_raw_all[:, :n_cont].mean(axis=0)
    vars_ = ((u_raw_all[:, :n_cont] - means) ** 2).mean(axis=0)
    stds = np.where(vars_ > 1e-8, np.sqrt(vars_), 1.0)

    sel = LearnedMultiCandidateSelector(l2_reg=l2_reg, oracle_temp_s=oracle_temp_s)
    sel.unary_means = [float(x) for x in means]
    sel.unary_stds = [float(x) for x in stds]

    NF_pad = np.zeros((B, L_max, 2, n_tot), dtype=np.float64)
    EF_pad = np.zeros((B, max(1, L_max - 1), 2, 2, 2), dtype=np.float64)
    EV_pad = np.zeros((B, max(1, L_max - 1), 2, 2), dtype=bool)
    U_mask = np.zeros((B, L_max, 2), dtype=np.float64)
    active_node = np.zeros((B, L_max), dtype=bool)
    active_edge = np.zeros((B, max(1, L_max - 1)), dtype=bool)

    temp = max(0.05, oracle_temp_s)
    target_feat_sum = np.zeros(n_tot, dtype=np.float64)

    for b_i, (g, losses) in enumerate(zip(bgs, bls, strict=True)):
        L = g.num_lines
        active_node[b_i, :L] = True
        if L_max > L:
            U_mask[b_i, L:, 1] = -1e30
        ru = np.asarray(g.raw_unary, dtype=np.float64)
        zu = ru.copy()
        zu[:, :, :n_cont] = np.clip((ru[:, :, :n_cont] - means) / stds, -4.0, 4.0)
        NF_pad[b_i, :L, :, :n_u] = zu
        NF_pad[b_i, 0, :, n_u:] += np.asarray(g.intro_edges, dtype=np.float64)
        NF_pad[b_i, L - 1, :, n_u:] += np.asarray(g.outro_edges, dtype=np.float64)
        if L > 1:
            active_edge[b_i, : L - 1] = True
            EF_pad[b_i, : L - 1] = np.asarray(g.interior_edges, dtype=np.float64)
            EV_pad[b_i, : L - 1] = np.asarray(g.edge_valid, dtype=bool)
        if L_max > L:
            EV_pad[b_i, max(0, L - 1) :, :, 0] = True

        u_ora = [[-(lv - min(row_l)) / temp for lv in row_l] for row_l in losses]
        e_ora = [
            [[0.0 if val_mat[pc][cc] else -1e30 for cc in range(2)] for pc in range(2)]
            for val_mat in g.edge_valid
        ]
        _lz, nq, eq = _forward_backward_kstate(u_ora, e_ora)
        nq_a = np.asarray(nq, dtype=np.float64)
        target_feat_sum += (nq_a[:, :, None] * NF_pad[b_i, :L]).sum(axis=(0, 1))
        if L > 1:
            eq_a = np.asarray(eq, dtype=np.float64)
            target_feat_sum[n_u:] += (eq_a[:, :, :, None] * EF_pad[b_i, : L - 1]).sum(
                axis=(0, 1, 2)
            )

    nonneg_idx = [0, 2, 3, 4, 7, n_u, n_u + 1]
    w = w_init.copy() if w_init is not None else np.zeros(n_tot, dtype=np.float64)
    v = w.copy()

    def _obj_and_grad(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
        U = (NF_pad @ w_vec) + U_mask
        E = np.where(EV_pad, EF_pad @ w_vec[n_u:], -1e30)
        alpha = np.zeros((B, L_max, 2), dtype=np.float64)
        alpha[:, 0, :] = U[:, 0, :]
        for t in range(1, L_max):
            m = alpha[:, t - 1, :, None] + E[:, t - 1]
            mx = np.maximum(m[:, 0, :], m[:, 1, :])
            lse = np.where(
                mx <= -1e20,
                -1e30,
                mx + np.log(np.exp(m[:, 0, :] - mx) + np.exp(m[:, 1, :] - mx)),
            )
            alpha[:, t, :] = U[:, t, :] + lse
        mx_z = np.maximum(alpha[:, -1, 0], alpha[:, -1, 1])
        log_z = mx_z + np.log(np.exp(alpha[:, -1, 0] - mx_z) + np.exp(alpha[:, -1, 1] - mx_z))

        beta = np.zeros((B, L_max, 2), dtype=np.float64)
        for t in range(L_max - 2, -1, -1):
            m = E[:, t] + U[:, t + 1, None, :] + beta[:, t + 1, None, :]
            mx = np.maximum(m[:, :, 0], m[:, :, 1])
            beta[:, t, :] = np.where(
                mx <= -1e20,
                -1e30,
                mx + np.log(np.exp(m[:, :, 0] - mx) + np.exp(m[:, :, 1] - mx)),
            )

        np_ = np.exp(np.clip(alpha + beta - log_z[:, None, None], -60.0, 0.0))
        np_ /= np.maximum(1e-12, np_.sum(axis=2, keepdims=True))
        np_ = np.where(active_node[:, :, None], np_, 0.0)

        log_ep = (
            alpha[:, :-1, :, None]
            + E
            + U[:, 1:, None, :]
            + beta[:, 1:, None, :]
            - log_z[:, None, None, None]
        )
        ep_ = np.where(
            (E <= -1e20) | (~active_edge[:, :, None, None]),
            0.0,
            np.exp(np.clip(log_ep, -60.0, 0.0)),
        )

        loss_val = (
            0.5 * l2_reg * float(np.dot(w_vec, w_vec))
            - float(np.dot(w_vec, target_feat_sum))
            + float(log_z.sum())
        )
        model_sum = (np_[:, :, :, None] * NF_pad).sum(axis=(0, 1, 2))
        model_sum[n_u:] += (ep_[:, :, :, :, None] * EF_pad).sum(axis=(0, 1, 2, 3))
        grad = l2_reg * w_vec + (model_sum - target_feat_sum)
        return (loss_val, grad)

    step = sel.lr
    prev_w = w.copy()
    cur_loss, _ = _obj_and_grad(w)
    for it in range(sel.max_iter):
        _, grad = _obj_and_grad(v)
        if float(np.linalg.norm(grad)) < 1e-7:
            w = v.copy()
            break
        accepted = False
        for _ in range(20):
            cand_w = v - step * grad
            cand_w[nonneg_idx] = np.maximum(0.0, cand_w[nonneg_idx])
            cand_loss, _ = _obj_and_grad(cand_w)
            if cand_loss <= cur_loss + 1e-9 or step < 1e-5:
                w = cand_w
                cur_loss = cand_loss
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        beta = it / (it + 3.0)
        v = w + beta * (w - prev_w)
        v[nonneg_idx] = np.maximum(0.0, v[nonneg_idx])
        prev_w = w.copy()
        step = min(0.5, step * 1.05)

    sel.weights = [round(float(wk), 6) for wk in w]
    return sel


def _prememoize_single_song_selector_entry(
    g: Any,
    prof: Any,
    aligned_clip: dict[str, Any],
    *,
    enforce_token_parity: bool = False,
) -> dict[str, Any]:
    bg = _project_graph_to_base_2cand(g)
    bl = compute_multi_candidate_ground_truth_losses_s(
        bg, aligned_clip, for_coverage_oracle=False, enforce_token_parity=enforce_token_parity
    )
    ref_base_lines = [
        g.candidate_line(li, 1 if g.has_machine_anchors else 0) for li in range(g.num_lines)
    ]
    tau = estimate_adaptive_syllable_duration_s(ref_base_lines)
    gt_lines = aligned_clip["lines"]
    artist_name = g.song.split(" - ")[0].strip() if " - " in g.song else g.song

    line_ex_table: list[dict[tuple[int, int], list[RefinementTrainingExample]]] = []
    p_choices = (0, 1) if g.has_machine_anchors else (0,)
    for li in range(g.num_lines):
        cell: dict[tuple[int, int], list[RefinementTrainingExample]] = {}
        k_li = g.candidate_count(li)
        gt_ws = gt_lines[li]["words"]
        gt_norm = [_norm_eval_word_token(str(r[0])) for r in gt_ws]
        dis_s = g.line_disagreements_s[li]
        for p_ci in p_choices:
            parent_src = "anchored" if p_ci == 1 else "cold"
            parent_ln = g.candidate_line(li, p_ci)
            valid_line = (
                k_li > 2
                and len(parent_ln.words) == len(gt_ws)
                and (
                    not enforce_token_parity
                    or [_norm_eval_word_token(w.text) for w in parent_ln.words] == gt_norm
                )
            )
            prev_choices = p_choices if li > 0 else (0,)
            for prev_ci in prev_choices:
                exs_here: list[RefinementTrainingExample] = []
                if valid_line:
                    prev_end = _line_bounds(g.candidate_line(li - 1, prev_ci))[1] if li > 0 else 0.0
                    prev_pool_li = g.candidates[li - 1] if li > 0 else None
                    for ci in range(2, k_li):
                        cand_obj = g.candidates[li][ci]
                        if str(cand_obj.base_origin) not in (
                            parent_src,
                            "repetition",
                            "periodic",
                            "coarse",
                            "cohere_nano",
                        ):
                            continue
                        cand_ln = g.candidate_line(li, ci)
                        if len(cand_ln.words) != len(gt_ws) or (
                            enforce_token_parity
                            and [_norm_eval_word_token(w.text) for w in cand_ln.words] != gt_norm
                        ):
                            continue
                        src_nm = g.candidate_source(li, ci)
                        eff_prev_end = resolve_candidate_prev_line_end_s(
                            src_nm, prev_pool_li, prev_end
                        )
                        feats = extract_parent_relative_refinement_features(
                            cand_obj,
                            parent_ln,
                            disagreement_s=dis_s,
                            tau_syl_s=tau,
                            profile=prof,
                            prev_line_end_s=eff_prev_end,
                        )
                        imp, dmg, d_mae, d_hits = score_candidate_vs_parent_detailed(
                            cand_ln, parent_ln, gt_ws
                        )
                        m_shift = compute_max_word_onset_shift_s(cand_ln, parent_ln)
                        ex_w = (
                            0.30 if src_nm in ("cohere_nano_phrase", "cohere_nano_sustain") else 1.0
                        )
                        exs_here.append(
                            RefinementTrainingExample(
                                example_id=f"{g.song}:L{li + 1}:C{ci}",
                                dataset="dev_fold",
                                artist=artist_name,
                                song=g.song,
                                generator_source=src_nm,
                                features=feats,
                                improved=imp,
                                damaged=dmg,
                                delta_mae_s=d_mae,
                                sample_weight=ex_w,
                                delta_pco_hits=d_hits,
                                max_onset_shift_s=m_shift,
                                disagreement_observed=bool(g.disagreement_observed),
                            )
                        )
                cell[(p_ci, prev_ci)] = exs_here
        line_ex_table.append(cell)
    return {"graph": g, "bg": bg, "bl": bl, "line_ex": line_ex_table}


_SEL_CTX: dict[str, Any] = {}


def _sel_memo_worker(
    args: tuple[Any, list[str], list[str], str | None],
) -> tuple[Any, dict[str, list[Line]]]:
    jkey, tr_names, te_names, pert_artist = args
    if not tr_names:
        raise DeepcutsError(f"Empty Stage 5.4 training song list for job {jkey}!")
    memo_clean = (
        _SEL_CTX["memo_unif17"]
        if (isinstance(jkey, tuple) and jkey and jkey[0] == "diag_unif17_dsco")
        else _SEL_CTX["memo_clean"]
    )
    memo_pert = _SEL_CTX["memo_pert"]
    profs = _SEL_CTX["profs"]
    ext = _SEL_CTX["ext"]

    def _entry(s_nm: str) -> dict[str, Any]:
        if pert_artist is not None and canonical_artist_fold(s_nm) == pert_artist:
            return memo_pert[s_nm]
        return memo_clean[s_nm]

    bgs = [_entry(s)["bg"] for s in tr_names]
    bls = [_entry(s)["bl"] for s in tr_names]
    model = LearnedTwoStageSelector(
        risk_gate_floor=0.05, macro_selection_margin=2.65, precision_selection_margin=1.65
    )
    model.stage1_selector = _batched_fit_stage1_crf(
        bgs, bls, l2_reg=model.base_l2_reg, oracle_temp_s=model.base_oracle_temp_s
    )
    w0 = np.asarray(model.stage1_selector.weights, dtype=np.float64)
    oof_s1 = {}
    if len(tr_names) == 1:
        oof_s1[tr_names[0]] = model.stage1_selector.predict(bgs[0])
    else:
        for hold_i, s_hold in enumerate(tr_names):
            sub_bgs = [bgs[j] for j in range(len(tr_names)) if j != hold_i]
            sub_bls = [bls[j] for j in range(len(tr_names)) if j != hold_i]
            im = _batched_fit_stage1_crf(
                sub_bgs,
                sub_bls,
                l2_reg=model.base_l2_reg,
                oracle_temp_s=model.base_oracle_temp_s,
                w_init=w0,
            )
            oof_s1[s_hold] = im.predict(bgs[hold_i])

    ref_exs: list[Any] = []
    for s in tr_names:
        ent = _entry(s)
        g = ent["graph"]
        s1_idx = oof_s1[s].chosen_indices
        lex = ent["line_ex"]
        for li in range(g.num_lines):
            p_ci = s1_idx[li] if g.has_machine_anchors else 0
            prev_ci = (s1_idx[li - 1] if g.has_machine_anchors else 0) if li > 0 else 0
            ref_exs.extend(lex[li][(p_ci, prev_ci)])
    if ext:
        ref_exs.extend(ext)

    macro_exs = [
        ex
        for ex in ref_exs
        if is_macro_refinement_regime(
            str(ex.generator_source), float(getattr(ex, "max_onset_shift_s", 0.30))
        )
    ]
    prec_exs = [
        ex
        for ex in ref_exs
        if not is_macro_refinement_regime(
            str(ex.generator_source), float(getattr(ex, "max_onset_shift_s", 0.12))
        )
    ]
    y_m_imp = [
        1
        if (
            (float(ex.delta_mae_s) >= 0.08 and int(getattr(ex, "delta_pco_hits", 0)) >= 0)
            or (
                int(getattr(ex, "delta_pco_hits", int(ex.improved))) >= 1
                and float(ex.delta_mae_s) >= -0.01
            )
        )
        else 0
        for ex in macro_exs
    ]
    y_m_dmg = [
        1
        if (
            int(getattr(ex, "delta_pco_hits", -int(ex.damaged))) < 0
            or float(ex.delta_mae_s) <= -0.04
        )
        else 0
        for ex in macro_exs
    ]
    y_m_val = [float(ex.delta_mae_s) for ex in macro_exs]

    y_p_imp = [
        1
        if (
            int(getattr(ex, "delta_pco_hits", int(ex.improved))) >= 1
            and float(ex.delta_mae_s) >= -0.025
        )
        else 0
        for ex in prec_exs
    ]
    y_p_dmg = [
        1
        if (
            int(getattr(ex, "delta_pco_hits", -int(ex.damaged))) <= -1
            or float(ex.delta_mae_s) <= -0.035
        )
        else 0
        for ex in prec_exs
    ]
    y_p_val = [
        0.12 * float(getattr(ex, "delta_pco_hits", 0)) + float(ex.delta_mae_s) for ex in prec_exs
    ]

    s2 = DualRegimeRefinementScorer(
        macro_l2_reg=model.macro_l2_reg, precision_l2_reg=model.precision_l2_reg
    )
    s2.macro_head = _fast_fit_parent_head(
        macro_exs,
        model.macro_l2_reg,
        y_m_imp,
        y_m_dmg,
        y_m_val,
        (0, 1, 2, 3, 4, 5, 6),
        (7,),
        (7,),
        (0, 1, 2, 3, 4, 5, 6),
        (0, 1, 2, 3, 4, 5, 6),
        (7,),
    )
    s2.precision_head = _fast_fit_parent_head(
        prec_exs,
        model.precision_l2_reg,
        y_p_imp,
        y_p_dmg,
        y_p_val,
        (0, 1, 2, 3, 4, 5, 6),
        (0, 7),
        (0, 7),
        (0, 1, 3, 4, 5, 6),
        (0, 1, 2, 3, 4, 5, 6),
        (0, 7),
    )
    model.stage2_scorer = s2
    preds = {
        s: model.predict(_SEL_CTX["graphs_37"][s], profs.get(s)).selected_lines for s in te_names
    }
    return (jkey, preds)


# ==============================================================================
# Fast Read-Only 37-Song Corpus & Production-Matched Nested `int9` Stage 5.4 Loader
# ==============================================================================


def _graph_worker(args: tuple[Any, ...]) -> tuple[str, Any]:
    sname, cold, anc, prof, cand_bp, has_anc_flag, cfg_54 = args
    p54 = generate_song_line_candidates(
        cold, anc, prof, backing_profile=cand_bp, has_machine_anchors=has_anc_flag, **cfg_54
    )
    g = build_multi_candidate_song_graph(sname, p54, prof, has_machine_anchors=has_anc_flag)
    return (sname, g)


_CHAIN_CTX: dict[str, Any] = {}


def _run_upstream_chain_for_selected(
    sel_lines: list[Line],
    m: dict[str, Any],
    p_cache: ContentAddressedProfileCache,
    vf_by_path: dict[str, VocalFeatures],
) -> dict[str, Any]:
    import deepcuts.dual_lane as dl_mod
    import deepcuts.phrase_repair as pr_mod
    import deepcuts.stages.align.islands as islands_mod

    orig_evf = islands_mod.extract_vocal_features
    orig_dl_evf = getattr(dl_mod, "extract_vocal_features", None)
    orig_pr_evf = getattr(pr_mod, "extract_vocal_features", None)

    def _cached_evf(wav_p: Path, *, use_vad: bool = False, use_f0: bool = False):
        if str(wav_p) in vf_by_path and not use_vad and not use_f0:
            return vf_by_path[str(wav_p)]
        return p_cache.get_or_extract_vocal_features(wav_p, use_vad=use_vad, use_f0=use_f0)

    islands_mod.extract_vocal_features = _cached_evf  # type: ignore[assignment]
    if orig_dl_evf is not None:
        dl_mod.extract_vocal_features = _cached_evf  # type: ignore[assignment]
    if orig_pr_evf is not None:
        pr_mod.extract_vocal_features = _cached_evf  # type: ignore[assignment]
    try:
        sd: Path = m["dir"]
        use_raw = bool(m["use_raw"])
        res59 = run_canonical_phase59_post_selector_recipe(
            sel_lines,
            m["full_nano"],
            m["asr_doc"],
            m["prof"],
            song_dir_root=sd,
            precomputed_window_results=m["pre_wins"],
            lead_wav_override=(sd / "stems" / "lead.roformer_raw.wav") if use_raw else None,
            backing_wav_override=(sd / "stems" / "backing.roformer_raw.wav") if use_raw else None,
            precomputed_lead_profile=m["dl_lead_prof"],
            precomputed_backing_profile=m["dl_back_prof"],
            precomputed_ungated_profile=m["ungated_prof"],
            phase59_phrase_mode="review_only",
            enrich_alt_interior_holds=True,
        )
    finally:
        islands_mod.extract_vocal_features = orig_evf  # type: ignore[assignment]
        if orig_dl_evf is not None:
            dl_mod.extract_vocal_features = orig_dl_evf  # type: ignore[assignment]
        if orig_pr_evf is not None:
            pr_mod.extract_vocal_features = orig_pr_evf  # type: ignore[assignment]

    b591 = res59.lines
    p59_ids = set(res59.p57_bundle.selected_window_ids) | set(res59.phase59_selected_window_ids)
    cand_wins = list(m["pre_wins"] or [])
    p621_specs = select_phase62_disagreement_windows(
        cand_wins, b591, m["full_nano"], profile=m["prof"], asr_doc=m["asr_doc"]
    )
    union_ids = p59_ids | {str(w["window_id"]) for w in p621_specs if w.get("window_id")}
    sel_wins = [w for w in cand_wins if str(w.get("window_id", "")) in union_ids]

    r621a = run_phase62_intraphrase_fusion(
        b591,
        m["full_nano"],
        m["asr_doc"],
        sel_wins,
        m["prof"],
        candidate_windows=sel_wins,
        window_runner=None,
        enable_62a_onsets=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    r72ab = run_phase72_post_fusion_rescue(
        r621a.lines,
        full_nano_lines=m["full_nano"],
        routed_profile=m["prof"],
        asr_doc=m["asr_doc"],
        ungated_vocals_profile=m["ungated_prof"],
        backing_ctc_profile=m["dl_back_prof"],
        lead_levels_db=m["lf_levels"],
        lead_frame_s=m["lf_fs"],
        choir_spans=m["choir_spans"],
        enable_72a_phrase_promotion=True,
        enable_72b_choir_raw_vocal_rescue=True,
    )
    r82ab = run_phase82_micro_seam_refinement(
        r72ab.lines,
        m["full_nano"],
        m["asr_doc"],
        sel_wins,
        m["prof"],
        candidate_windows=sel_wins,
        enable_82a_seams=True,
        enable_82b_releases=True,
    )
    b94a = apply_corroborated_stop_bloom_seam_fusion(
        r82ab.lines, m["full_nano"], m["asr_doc"], sel_wins, m["prof"]
    )[0]
    b94a_p10, _ = run_sanitized_stage94a_prepass(
        r82ab.lines, m["full_nano"], m["asr_doc"], sel_wins, m["prof"]
    )
    return {
        "sel_wins": sel_wins,
        "lines_621a": r621a.lines,
        "lines_72ab": r72ab.lines,
        "lines_82ab": r82ab.lines,
        "base_94a": b94a,
        "base_94a_p10": b94a_p10,
    }


def _chain_worker(args: tuple[str, str, list[Line]]) -> tuple[str, str, dict[str, Any]]:
    sname, h_key, sel_lns = args
    up = _run_upstream_chain_for_selected(
        sel_lns,
        _CHAIN_CTX["meta"][sname],
        _CHAIN_CTX["cache"],
        _CHAIN_CTX["vf_by_path"],
    )
    return (sname, h_key, up)


def _e9_key(excluded_artists: frozenset[str], a9: frozenset[str]) -> tuple[str, ...]:
    rem = a9 - (excluded_artists & a9)
    if not rem:
        raise DeepcutsError(f"Empty int9 training subset for excluded={sorted(excluded_artists)}")
    return tuple(sorted(excluded_artists & a9))


def load_full17_nested_int9_and_jam20_inputs(
    p_cache: ContentAddressedProfileCache,
    *,
    max_workers: int = 7,
) -> dict[str, Any]:
    """Load all 37 songs read-only and fit artist- & inner-bucket-nested `int9` Stage 5.4 upstream."""
    t0 = time.perf_counter()
    p54_bundle, _ = FrozenSelectorBundle.load(p91.PHASE54_FROZEN_PATH, verify_code_sha=False)
    FrozenSelectorBundle.load(p91.PHASE591_FROZEN_PATH, verify_code_sha=True)
    cfg_54 = dict(p54_bundle.generator_config)
    ext_examples, _ = load_external_singing_supervision(EXT_CORPUS_PATH)

    p55_cache = json.loads(p91.P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
    p56_cache = json.loads(p91.P56_COHERE_CACHE_PATH.read_text("utf-8"))
    parity_5 = p56_cache["audio_parity_5track_full_songs"]
    win_by_song = p56_cache["disputed_island_windows_by_song"]
    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]

    all_cached_profs: list[tuple[float, TrackAcousticProfile]] = []
    all_cached_vfs: list[tuple[float, VocalFeatures]] = []
    vf_by_path: dict[str, VocalFeatures] = {}

    def _ensure_marshal_index() -> None:
        if all_cached_profs:
            return
        for mp_file in sorted(p_cache._versioned_dir.rglob("*.marshal")):
            st_m = mp_file.stat().st_mtime
            d_m = marshal.loads(mp_file.read_bytes()).get("data", {})
            if "eff_db" in d_m:
                all_cached_profs.append((st_m, TrackAcousticProfile(**d_m)))
            elif "has_vad" in d_m:
                all_cached_vfs.append((st_m, VocalFeatures(**d_m)))

    def _extract_aux(sd: Path, use_raw: bool):
        l_wav = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else (sd / "stems" / "lead.wav")
        b_wav = (
            (sd / "stems" / "backing.roformer_raw.wav")
            if use_raw
            else (sd / "stems" / "backing.wav")
        )
        lp = bp_ctc = bp_no_ctc = u_prof = None
        lf_levels: list[float] = []
        bk_levels: list[float] = []
        lf_fs = 0.05
        c_spans: list[tuple[float, float]] = []
        if l_wav.exists() and b_wav.exists():
            lf = p_cache.get_or_extract_vocal_features(l_wav, use_vad=False, use_f0=False)
            bf = p_cache.get_or_extract_vocal_features(b_wav, use_vad=False, use_f0=False)
            vf_by_path[str(l_wav)] = lf
            vf_by_path[str(b_wav)] = bf
            lf_levels, bk_levels, lf_fs = lf.levels_db, bf.levels_db, float(lf.frame_s)
            gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
            raw_cs = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
            c_spans = [] if gut else list(raw_cs)
            bp_no_ctc = p_cache.get_or_extract_label_free_profile(
                sd,
                stem_name="backing.wav",
                use_f0=False,
                use_ctc_posteriors=False,
                lead_wav_override=l_wav if use_raw else None,
                backing_wav_override=b_wav if use_raw else None,
            )
            if not gut or raw_cs:
                bp_ctc = p_cache.get_or_extract_label_free_profile(
                    sd,
                    stem_name="backing.wav",
                    use_f0=False,
                    use_ctc_posteriors=True,
                    lead_wav_override=l_wav if use_raw else None,
                    backing_wav_override=b_wav if use_raw else None,
                )
            if not gut:
                lp = p_cache.get_or_extract_label_free_profile(
                    sd,
                    stem_name="lead.wav",
                    use_f0=True,
                    use_ctc_posteriors=False,
                    lead_wav_override=l_wav if use_raw else None,
                    backing_wav_override=b_wav if use_raw else None,
                )
            if raw_cs:
                u_prof = p_cache.get_or_extract_ungated_vocals_profile(sd, use_f0=True)
        return (lp, bp_ctc, bp_no_ctc, u_prof, lf_levels, bk_levels, lf_fs, c_spans)

    def _recover_jamendo_from_marshal(dur: float):
        _ensure_marshal_index()
        tol = 0.02
        mps = sorted(
            [(mt, p) for mt, p in all_cached_profs if abs(float(p.duration) - dur) < tol],
            key=lambda x: x[0],
        )
        if not mps:
            tol = 0.05
            mps = sorted(
                [(mt, p) for mt, p in all_cached_profs if abs(float(p.duration) - dur) < tol],
                key=lambda x: x[0],
            )
        mvfs = sorted(
            [
                (mt, v)
                for mt, v in all_cached_vfs
                if abs(float(v.duration) - dur) < tol and not v.has_vad and not v.has_f0
            ],
            key=lambda x: x[0],
        )
        bp_no = next(p for _, p in mps if not any(p.f0_voiced) and not p.ctc_char_log_posteriors)
        bp_ctc_list = [
            p for _, p in mps if not any(p.f0_voiced) and bool(p.ctc_char_log_posteriors)
        ]
        mvfs_scored = sorted(mvfs, key=lambda x: _lvl_dist(x[1].levels_db, bp_no.levels_db))
        bf = mvfs_scored[0][1]
        lf = mvfs_scored[1][1]
        gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
        raw_cs = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
        c_spans = [] if gut else list(raw_cs)
        bp_ctc = bp_ctc_list[-1] if ((not gut or raw_cs) and bp_ctc_list) else None
        lp_cands = [p for _, p in mps if any(p.f0_voiced) and not p.ctc_char_log_posteriors]
        lp = (
            min(lp_cands, key=lambda p: _lvl_dist(p.levels_db, lf.levels_db))
            if (not gut and lp_cands)
            else None
        )
        f0_ctc_profs = [p for _, p in mps if any(p.f0_voiced) and bool(p.ctc_char_log_posteriors)]
        prof = f0_ctc_profs[0]
        u_prof = f0_ctc_profs[-1] if (raw_cs and f0_ctc_profs) else None
        return (prof, lp, bp_ctc, bp_no, u_prof, lf, bf, c_spans)

    meta_37: dict[str, dict[str, Any]] = {}
    # 1a. Original 5 ear-verified word_clips songs (#1-#5 of `int9`)
    for wp in sorted(glob.glob(str(WT_ROOT / "evals" / "word_clips" / "*.json"))):
        d = json.loads(Path(wp).read_text("utf-8"))
        if not d.get("ear_verified"):
            continue
        raw_name = str(d["song"])
        if raw_name not in cold_dev:
            continue
        canon = f"ear - {raw_name}" if " - " not in raw_name else raw_name
        d["song"] = canon
        sd = next(
            p for p in LOCAL_LIBRARY.iterdir() if p.is_dir() and raw_name.lower() in p.name.lower()
        )
        stem_nm = cold_dev[raw_name]["metrics"].get("stem")
        prof = p_cache.get_or_extract_label_free_profile(
            sd, stem_name=stem_nm, use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        lp, bp_ctc, _bp_no, u_prof, lf_lvl, bk_lvl, lf_fs, c_spans = _extract_aux(sd, False)
        raw_entry = parity_5.get(canon) or p55_cache[canon]
        meta_37[canon] = {
            "cohort": "int17",
            "dir": sd,
            "clip": d,
            "prof": prof,
            "cand_back_prof": None,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "bk_levels": bk_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]],
            "anc": [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]],
            "has_anc": True,
            "has_anc_graph_flag": True,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(canon, []),
            "use_raw": False,
            "slug_proj": None,
        }

    # 1b. Post-freeze songs #6-#9 of `int9`
    for snap_f, clip_f, canon, use_raw in [
        (
            "if_you_turn_back_now_live_at_carnegie_hall_snapshot.json",
            "if_you_turn_back_now_live_at_carnegie_hall_transcribed.json",
            "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)",
            False,
        ),
        (
            "dean_blunt_elias_ronnenfelt_1_snapshot.json",
            "dean_blunt_elias_ronnenfelt_1_transcribed.json",
            "Dean Blunt & Elias Rønnenfelt - 1",
            False,
        ),
        (
            "sweet_trip_milk_2021_remaster_snapshot.json",
            "milk_transcribed.json",
            "Sweet Trip - Milk (2021 Remaster)",
            False,
        ),
        ("sweet_trip_dsco_snapshot.json", "dsco_transcribed.json", "Sweet Trip - Dsco", True),
    ]:
        sdoc = json.loads((POST_FREEZE_CORPUS_DIR / "snapshots" / snap_f).read_text("utf-8"))
        cdoc = json.loads((POST_GOLDEN_DIR / clip_f).read_text("utf-8"))
        sd = LOCAL_LIBRARY / canon
        l_ovr = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else None
        b_ovr = (sd / "stems" / "backing.roformer_raw.wav") if use_raw else None
        prof = p_cache.get_or_extract_label_free_profile(
            sd,
            stem_name="vocals.wav",
            use_f0=True,
            use_ctc_posteriors=True,
            lead_wav_override=l_ovr,
            backing_wav_override=b_ovr,
        )
        assert prof is not None
        lp, bp_ctc, bp_no, u_prof, lf_lvl, bk_lvl, lf_fs, c_spans = _extract_aux(sd, use_raw)
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        has_anc = bool(sdoc["has_machine_anchors"]) and not is_dup
        raw_entry = parity_5.get(canon) or p55_cache[canon]
        meta_37[canon] = {
            "cohort": "int17",
            "dir": sd,
            "clip": cdoc,
            "prof": prof,
            "cand_back_prof": bp_no,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "bk_levels": bk_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": c_lns,
            "anc": a_lns,
            "has_anc": has_anc,
            "has_anc_graph_flag": has_anc,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(canon, []),
            "use_raw": use_raw,
            "slug_proj": None,
        }

    # Exact historical 9-song Stage 5.4 training set (preserving insertion order for bit-exact parity!)
    int9 = list(meta_37.keys())
    assert len(int9) == 9

    # 1b2. Songs #10-#11 (Salem Sisters & Radiation)
    for slug, tag_p, gname in [
        ("salem_sisters", 57, "salem_sisters_transcribed.json"),
        ("radiation", 58, "radiation_transcribed.json"),
    ]:
        fdoc = json.loads(
            (
                WT_ROOT
                / "evals"
                / "runs"
                / f"phase{tag_p}_blind_freeze"
                / f"{slug}_blind_freeze.json"
            ).read_text("utf-8")
        )
        gdoc = json.loads((POST_GOLDEN_DIR / gname).read_text("utf-8"))
        canon = str(gdoc["song"])
        sd = LOCAL_LIBRARY / canon
        prof = p_cache.get_or_extract_label_free_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        lp, bp_ctc, bp_no, u_prof, lf_lvl, bk_lvl, lf_fs, c_spans = _extract_aux(sd, False)
        c_raw, a_raw = fdoc["frozen_arms"]["cold"], fdoc["frozen_arms"]["anchored"]
        c_lns = [
            Line.model_validate(x) for x in (c_raw["lines"] if isinstance(c_raw, dict) else c_raw)
        ]
        a_lns = [
            Line.model_validate(x) for x in (a_raw["lines"] if isinstance(a_raw, dict) else a_raw)
        ]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        has_anc = bool(fdoc["has_machine_anchors"]) and not is_dup
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        meta_37[canon] = {
            "cohort": "int17",
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "cand_back_prof": bp_ctc if bp_ctc is not None else bp_no,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "bk_levels": bk_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": c_lns,
            "anc": a_lns,
            "has_anc": has_anc,
            "has_anc_graph_flag": has_anc,
            "full_nano": dict_lines_to_models(
                fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": fdoc["cohere_raw_outputs"]["all_candidate_windows"],
            "use_raw": False,
            "slug_proj": None,
        }

    # 1c. Songs #12-#17 (live artist-nested `int9 \ E` Stage 5.4 upstream!)
    for freeze_sub, slug, gname, slug_proj in [
        ("phase61_blind_freeze", "girl", "girl_official.json", None),
        ("phase61_blind_freeze", "losing_tennessee", "losing_tennessee_transcribed.json", None),
        (
            "phase61_blind_freeze",
            "christmas_will_break_your_heart",
            "christmas_will_break_your_heart_transcribed.json",
            None,
        ),
        (
            "phase621_blind_freeze",
            "lottery_noises",
            "lottery_noises_transcribed.json",
            "lottery_noises",
        ),
        ("phase621_blind_freeze", "play", "play_transcribed.json", "play"),
        (
            "phase621_blind_freeze",
            "sleep_the_clock_around",
            "sleep_the_clock_around_transcribed.json",
            "sleep_the_clock_around",
        ),
    ]:
        fdoc = json.loads(
            (WT_ROOT / "evals" / "runs" / freeze_sub / f"{slug}_blind_freeze.json").read_text(
                "utf-8"
            )
        )
        gdoc = json.loads((POST_GOLDEN_DIR / gname).read_text("utf-8"))
        canon = str(gdoc["song"])
        sd = LOCAL_LIBRARY / canon
        prof = p_cache.get_or_extract_label_free_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        cand_bp = p_cache.get_or_extract_label_free_profile(
            sd, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=True
        )
        lp, bp_ctc, _bp_no, u_prof, lf_lvl, bk_lvl, lf_fs, c_spans = _extract_aux(sd, False)
        c_raw = fdoc["frozen_arms"]["cold"]
        a_raw = fdoc["frozen_arms"]["anchored"]
        c_lns = [
            Line.model_validate(x) for x in (c_raw["lines"] if isinstance(c_raw, dict) else c_raw)
        ]
        a_lns = [
            Line.model_validate(x) for x in (a_raw["lines"] if isinstance(a_raw, dict) else a_raw)
        ]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        meta_37[canon] = {
            "cohort": "int17",
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "cand_back_prof": cand_bp,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "bk_levels": bk_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": c_lns,
            "anc": a_lns,
            "has_anc": bool(fdoc["has_machine_anchors"]) and not is_dup,
            "has_anc_graph_flag": bool(fdoc["has_machine_anchors"]),
            "full_nano": dict_lines_to_models(
                fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": fdoc["cohere_raw_outputs"]["all_candidate_windows"],
            "use_raw": False,
            "slug_proj": slug_proj,
        }

    # 1d. External zero-touch Jamendo-20 songs (read-only annotation cache!)
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = WT_ROOT / ".cache" / "jamendolyrics_en_word_annotations"
    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist, title = str(tr["artist"]), str(tr["title"])
        sname = f"{artist} - {title}"
        sd = (_find_jamendo_song_dir(j_lib, artist, title) if j_lib.exists() else None) or (
            j_lib / sname
        )
        if (sd / "stems" / "vocals.wav").exists():
            prof = p_cache.get_or_extract_label_free_profile(
                sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
            )
            assert prof is not None
            lp, bp_ctc, bp_no, u_prof, lf_lvl, bk_lvl, lf_fs, c_spans = _extract_aux(sd, False)
        else:
            prof, lp, bp_ctc, bp_no, u_prof, lf, bf, c_spans = _recover_jamendo_from_marshal(
                float(tr["duration_s"])
            )
            vf_by_path[str(sd / "stems" / "lead.wav")] = lf
            vf_by_path[str(sd / "stems" / "backing.wav")] = bf
            lf_lvl, bk_lvl, lf_fs = lf.levels_db, bf.levels_db, float(lf.frame_s)
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        cdoc = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)
        raw_entry = p55_cache[sname]
        meta_37[sname] = {
            "cohort": "jam20",
            "dir": sd,
            "clip": cdoc,
            "prof": prof,
            "cand_back_prof": bp_no,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "bk_levels": bk_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": c_lns,
            "anc": dup_anc,
            "has_anc": False,
            "has_anc_graph_flag": False,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(sname, []),
            "use_raw": False,
            "slug_proj": None,
        }

    int17 = sorted(s for s, m in meta_37.items() if m["cohort"] == "int17")
    jam20 = sorted(s for s, m in meta_37.items() if m["cohort"] == "jam20")
    all37 = sorted(meta_37)
    artists = sorted({canonical_artist_fold(s) for s in int17})
    a9_set = frozenset(canonical_artist_fold(s) for s in int9)
    assert len(int17) == 17 and len(jam20) == 20 and len(artists) == 13 and len(a9_set) == 5

    ext_artists = {canonical_artist_fold(str(getattr(ex, "song", ""))) for ex in ext_examples}
    assert not (ext_artists & set(artists)), (
        f"Artist overlap in external singing supervision: {ext_artists & set(artists)}"
    )

    fork_ctx = mp.get_context("fork")
    g_jobs = [
        (
            sname,
            m["cold"],
            m["anc"],
            m["prof"],
            m["cand_back_prof"],
            bool(m["has_anc_graph_flag"]),
            cfg_54,
        )
        for sname, m in sorted(meta_37.items())
    ]
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
        graphs_37 = dict(pool.map(_graph_worker, g_jobs, chunksize=2))

    # Pre-memoize selector features on clean clips AND `+1.210s` perturbed clips!
    profs_37 = {s: meta_37[s]["prof"] for s in all37}
    clips_17_clean: dict[str, dict[str, Any]] = {}
    clips_17_pert: dict[str, dict[str, Any]] = {}
    raw_clips_17_pert: dict[str, dict[str, Any]] = {}
    mutated_endpoints_by_artist: dict[str, int] = {a: 0 for a in artists}
    for s in int17:
        pert_raw, mut_cnt = perturb_clip_doc_boundaries(meta_37[s]["clip"], 1.210)
        raw_clips_17_pert[s] = pert_raw
        mutated_endpoints_by_artist[canonical_artist_fold(s)] += mut_cnt
        clips_17_clean[s] = align_clip_doc_to_graph_lines(meta_37[s]["clip"], meta_37[s]["cold"])
        clips_17_pert[s] = align_clip_doc_to_graph_lines(pert_raw, meta_37[s]["cold"])
    for a, cnt in mutated_endpoints_by_artist.items():
        assert cnt > 0, f"Artist {a!r} had 0 mutated endpoints under +1.210s perturbation!"

    memo_clean = {
        s: _prememoize_single_song_selector_entry(
            graphs_37[s], profs_37[s], clips_17_clean[s], enforce_token_parity=False
        )
        for s in int9
    }
    memo_pert = {
        s: _prememoize_single_song_selector_entry(
            graphs_37[s], profs_37[s], clips_17_pert[s], enforce_token_parity=False
        )
        for s in int9
    }
    memo_unif17 = {
        s: _prememoize_single_song_selector_entry(
            graphs_37[s], profs_37[s], clips_17_clean[s], enforce_token_parity=True
        )
        for s in int17
    }
    _SEL_CTX.update(
        {
            "graphs_37": graphs_37,
            "memo_clean": memo_clean,
            "memo_pert": memo_pert,
            "memo_unif17": memo_unif17,
            "profs": profs_37,
            "ext": ext_examples,
        }
    )

    # 1. Bit-exact production `p54_bundle.selector` parity check on `int9` (`E9 = ∅`)!
    ref_int9_model = LearnedTwoStageSelector().fit(
        [graphs_37[s] for s in int9],
        {s: profs_37[s] for s in int9},
        {s: meta_37[s]["clip"] for s in int9},
        external_examples=ext_examples,
        enforce_token_parity=False,
    )
    q_ref9 = replace(p54_bundle, selector=ref_int9_model).to_json_dict()
    q_p54 = p54_bundle.to_json_dict()
    for k_p54 in ("stage1_base_crf", "gate_hyperparameters"):
        assert q_ref9[k_p54] == q_p54[k_p54], f"int9 production selector parity drift on {k_p54}!"
    for hk_s2 in ("macro_head", "precision_head"):
        h_ref = q_ref9["stage2_dual_regime_heads"][hk_s2]
        h_p54 = q_p54["stage2_dual_regime_heads"][hk_s2]
        for sk in ("ref_means", "ref_stds", "improve_bias", "damage_bias", "mae_bias"):
            assert h_ref[sk] == h_p54[sk], f"int9 Stage 2 parity drift on {hk_s2}.{sk}!"
        for wk in ("improve_weights", "damage_weights", "mae_weights"):
            n54 = len(h_p54[wk])
            assert h_ref[wk][:n54] == h_p54[wk] and all(x == 0.0 for x in h_ref[wk][n54:]), (
                f"int9 Stage 2 weight parity drift on {hk_s2}.{wk}!"
            )
    _, fast_int9_preds = _sel_memo_worker((("verify_int9",), int9, all37, None))
    for s_chk in all37:
        assert _lines_to_spans(
            p54_bundle.selector.predict(graphs_37[s_chk], profs_37[s_chk]).selected_lines
        ) == _lines_to_spans(fast_int9_preds[s_chk]), f"Fast int9 parity failure on {s_chk}"

    # 2. Bit-exact 1-song `int9` subset parity check (`len(tr_names) == 1`)!
    one_song_tr = ["Faye Wong - Eyes On Me"]
    ref_1song = LearnedTwoStageSelector().fit(
        [graphs_37[s] for s in one_song_tr],
        {s: profs_37[s] for s in one_song_tr},
        {s: meta_37[s]["clip"] for s in one_song_tr},
        external_examples=ext_examples,
        enforce_token_parity=False,
    )
    _, fast_1song_preds = _sel_memo_worker((("verify_1song",), one_song_tr, int17, None))
    for s_chk in int17:
        assert _lines_to_spans(
            ref_1song.predict(graphs_37[s_chk], profs_37[s_chk]).selected_lines
        ) == _lines_to_spans(fast_1song_preds[s_chk]), f"Fast 1-song parity failure on {s_chk}"

    # Collect every required `E9 = excluded_artists & A9` subset across outer LOAO-13 AND inner 3-bucket OOF!
    needed_e9: set[tuple[str, ...]] = {()}
    for ho in [None, *artists]:
        ho_set = frozenset([ho]) if ho else frozenset()
        if ho:
            needed_e9.add(_e9_key(ho_set, a9_set))
        tr_s = [s for s in int17 if canonical_artist_fold(s) != ho] if ho else list(int17)
        for s in tr_s:
            needed_e9.add(_e9_key(ho_set | {canonical_artist_fold(s)}, a9_set))
        in_folds = partition_inner_artist_folds(tr_s, canonical_artist_fold, n_folds=3)
        for in_tr, val_b in in_folds:
            val_arts = frozenset(canonical_artist_fold(x) for x in val_b)
            needed_e9.add(_e9_key(ho_set | val_arts, a9_set))
            for s in in_tr:
                needed_e9.add(_e9_key(ho_set | val_arts | {canonical_artist_fold(s)}, a9_set))

    sel_jobs: list[tuple[Any, list[str], list[str], str | None]] = []
    for e9_tup in sorted(needed_e9, key=lambda x: (len(x), x)):
        tr_9 = [s for s in int9 if canonical_artist_fold(s) not in e9_tup]
        if not tr_9:
            raise DeepcutsError(f"Empty int9 subset for e9={e9_tup}")
        te_targets = all37 if e9_tup == () else int17
        sel_jobs.append((("e9_clean", e9_tup), tr_9, te_targets, None))

    # Stage 5.4 `+1.210s` perturbation jobs across all 13 artists + positive non-nested controls on A9
    for a in artists:
        e9_ho = _e9_key(frozenset([a]), a9_set)
        tr_9_ho = [s for s in int9 if canonical_artist_fold(s) not in e9_ho]
        te_a = [s for s in int17 if canonical_artist_fold(s) == a]
        sel_jobs.append((("pert_ho_stage54", a), tr_9_ho, te_a, a))
        if a in a9_set:
            # Positive non-nested control: train on full `int9` WITH `a` perturbed `+1.210s`, predict on `int17 \ te_a`
            te_rest = [s for s in int17 if canonical_artist_fold(s) != a]
            sel_jobs.append((("pos_pert_int9", a), int9, te_rest, a))

    # Diagnostic job: uniform-17 Stage 5.4 on `sweet trip` fold to document the Dsco `33 -> 70` train/runtime skew!
    tr_unif17_st = [s for s in int17 if canonical_artist_fold(s) != "sweet trip"]
    sel_jobs.append((("diag_unif17_dsco",), tr_unif17_st, ["Sweet Trip - Dsco"], None))

    sel_by_e9: dict[tuple[str, ...], dict[str, list[Line]]] = {}
    pert_ho_stage54: dict[str, dict[str, list[Line]]] = {}
    pos_pert_int9: dict[str, dict[str, list[Line]]] = {}
    diag_unif17_dsco_sel: list[Line] = []

    with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
        for jkey, preds in pool.map(_sel_memo_worker, sel_jobs, chunksize=3):
            kind = jkey[0]
            if kind == "e9_clean":
                sel_by_e9[jkey[1]] = preds
            elif kind == "pert_ho_stage54":
                pert_ho_stage54[jkey[1]] = preds
            elif kind == "pos_pert_int9":
                pos_pert_int9[jkey[1]] = preds
            elif kind == "diag_unif17_dsco":
                diag_unif17_dsco_sel = preds["Sweet Trip - Dsco"]

    # Verify 13-artist Stage 5.4 `+1.210s` perturbation audit!
    perturbation_rows: dict[str, dict[str, Any]] = {}
    total_pos_ctrl_span_diffs = 0
    for a in artists:
        e9_ho = _e9_key(frozenset([a]), a9_set)
        ho_diffs = sum(
            x != y
            for s_p, lns_p in pert_ho_stage54[a].items()
            for x, y in zip(
                _lines_to_spans(lns_p), _lines_to_spans(sel_by_e9[e9_ho][s_p]), strict=True
            )
        )
        assert ho_diffs == 0, f"Stage 5.4 held-out leakage on artist {a!r}: {ho_diffs} diffs!"
        pos_diffs = 0
        if a in pos_pert_int9:
            pos_diffs = sum(
                x != y
                for s_p, lns_p in pos_pert_int9[a].items()
                for x, y in zip(
                    _lines_to_spans(lns_p), _lines_to_spans(sel_by_e9[()][s_p]), strict=True
                )
            )
            total_pos_ctrl_span_diffs += pos_diffs
        perturbation_rows[a] = {
            "mutated_endpoints": int(mutated_endpoints_by_artist[a]),
            "in_int9_stage54_pool": bool(a in a9_set),
            "stage54_heldout_span_delta": int(ho_diffs),
            "stage54_positive_non_nested_control_span_delta": int(pos_diffs)
            if a in pos_pert_int9
            else None,
        }
    assert total_pos_ctrl_span_diffs > 0, (
        "Positive non-nested Stage 5.4 control had 0 changed spans across all A9 artists!"
    )

    # Deduplicate ONLY the `(e9_tup, song)` pairs actually referenced by outer test, outer train,
    # inner-3-bucket OOF, or positive non-nested control (`((), s)`), eliminating unused in-sample int9 chains!
    referenced_e9_songs: set[tuple[tuple[str, ...], str]] = {((), s) for s in all37}
    for ho in [None, *artists]:
        ho_set = frozenset([ho]) if ho else frozenset()
        if ho:
            e9_ho_k = _e9_key(ho_set, a9_set)
            for s in int17:
                if canonical_artist_fold(s) == ho:
                    referenced_e9_songs.add((e9_ho_k, s))
        tr_s = [s for s in int17 if canonical_artist_fold(s) != ho] if ho else list(int17)
        for s in tr_s:
            referenced_e9_songs.add((_e9_key(ho_set | {canonical_artist_fold(s)}, a9_set), s))
        for _in_tr, val_b in partition_inner_artist_folds(tr_s, canonical_artist_fold, n_folds=3):
            v_arts = frozenset(canonical_artist_fold(x) for x in val_b)
            for s in tr_s:
                referenced_e9_songs.add(
                    (_e9_key(ho_set | v_arts | {canonical_artist_fold(s)}, a9_set), s)
                )

    unique_sel: dict[str, dict[str, list[Line]]] = {s: {} for s in all37}
    hash_by_e9_song: dict[tuple[tuple[str, ...], str], str] = {}
    for e9_tup, pmap in sel_by_e9.items():
        for s_p, lns_p in pmap.items():
            hk = _lines_canonical_hash(lns_p)
            hash_by_e9_song[(e9_tup, s_p)] = hk
            if (e9_tup, s_p) in referenced_e9_songs:
                unique_sel[s_p][hk] = lns_p

    # Include the 1 diagnostic uniform-17 Dsco chain so we log the exact live `33 vs 70` skew!
    hk_unif17_dsco = _lines_canonical_hash(diag_unif17_dsco_sel)
    unique_sel["Sweet Trip - Dsco"][hk_unif17_dsco] = diag_unif17_dsco_sel

    loao13_hash_by_song = {
        s: hash_by_e9_song[(_e9_key(frozenset([canonical_artist_fold(s)]), a9_set), s)]
        for s in int17
    }
    jam_hash_by_song = {s: hash_by_e9_song[((), s)] for s in jam20}

    chain_jobs = [(s, hk, slns) for s in all37 for hk, slns in unique_sel[s].items()]
    _CHAIN_CTX.update({"meta": meta_37, "cache": p_cache, "vf_by_path": vf_by_path})
    chain_by_sh: dict[tuple[str, str], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
        for s_c, hk_c, up_c in pool.map(_chain_worker, chain_jobs, chunksize=2):
            chain_by_sh[(s_c, hk_c)] = up_c

    default_up_37: dict[str, dict[str, Any]] = {}
    for s in int17:
        default_up_37[s] = chain_by_sh[(s, loao13_hash_by_song[s])]
    for s in jam20:
        default_up_37[s] = chain_by_sh[(s, jam_hash_by_song[s])]

    # Score live Dsco 6.2.1A under `int9 \ {"sweet trip"}` vs `int17 \ {"sweet trip"}`
    dsco_clip = {"Sweet Trip - Dsco": meta_37["Sweet Trip - Dsco"]["clip"]}
    dsco_int9_sc = score_authoritative_alignment_corpus(
        {"Sweet Trip - Dsco": default_up_37["Sweet Trip - Dsco"]["lines_621a"]}, dsco_clip
    )["total_words_requiring_correction"]
    dsco_unif17_sc = score_authoritative_alignment_corpus(
        {"Sweet Trip - Dsco": chain_by_sh[("Sweet Trip - Dsco", hk_unif17_dsco)]["lines_621a"]},
        dsco_clip,
    )["total_words_requiring_correction"]

    int_wins = sum(len(default_up_37[s]["sel_wins"]) for s in int17)
    jam_wins = sum(len(default_up_37[s]["sel_wins"]) for s in jam20)
    ln_lanes = Counter(
        w.acoustic_lane
        for ln in default_up_37["Alvvays - Lottery Noises"]["lines_621a"]
        for w in ln.words
    )
    assert ln_lanes[1] == 45 and ln_lanes[0] == 26, (
        f"Lottery Noises live explicit acoustic_lane restoration mismatch: {dict(ln_lanes)}"
    )

    print(
        f"Built artist- & inner-bucket-nested int9 Stage 5.4 upstream ({len(needed_e9)} E9 subsets, "
        f"{len(chain_jobs)} unique chains, Dsco 621a int9={dsco_int9_sc} vs unif17={dsco_unif17_sc}, "
        f"wins={int_wins}+{jam_wins}={int_wins + jam_wins}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    return {
        "meta_37": meta_37,
        "graphs_37": graphs_37,
        "ext_examples": ext_examples,
        "vf_by_path": vf_by_path,
        "raw_clips_17_pert": raw_clips_17_pert,
        "int9": int9,
        "a9_set": a9_set,
        "int17": int17,
        "jam20": jam20,
        "all37": all37,
        "artists": artists,
        "chain_by_sh": chain_by_sh,
        "default_up_37": default_up_37,
        "hash_by_e9_song": hash_by_e9_song,
        "loao13_hash_by_song": loao13_hash_by_song,
        "jam_hash_by_song": jam_hash_by_song,
        "nested_upstream_audit": {
            "stage54_regime": "int9_minus_ho_artist_union_inner_val_bucket",
            "int9_songs": int9,
            "int9_artists": sorted(a9_set),
            "int9_matches_frozen_phase54_bit_exact": True,
            "distinct_non_empty_e9_subsets_fitted": len(needed_e9),
            "unique_37song_trajectories": len(chain_jobs),
            "dsco_stage54_skew_diagnostic": {
                "dsco_621a_errors_nested_int9_minus_sweet_trip": int(dsco_int9_sc),
                "dsco_621a_errors_uniform_int17_minus_sweet_trip": int(dsco_unif17_sc),
            },
            "lottery_noises_restored_explicit_lanes": {str(k): int(v) for k, v in ln_lanes.items()},
            "play_loao13_selected_windows": len(default_up_37["james K - Play"]["sel_wins"]),
            "perturbation_shift_s": 1.210,
            "total_stage54_positive_non_nested_control_span_delta": int(total_pos_ctrl_span_diffs),
            "per_artist_perturbation_check": perturbation_rows,
        },
        "window_budget": {
            "internal17_windows": int_wins,
            "jamendo20_windows": jam_wins,
            "total_windows": int_wins + jam_wins,
        },
    }


# ==============================================================================
# Feature Construction & Nested 3-Bucket OOF Model Fitting Workers
# ==============================================================================


_FEAT_CTX: dict[str, Any] = {}


def _build_both_p98_and_p10_feat_worker(
    args: tuple[str, str],
) -> tuple[
    str,
    str,
    dict[str, Any],
    dict[str, Any],
    list[Line],
    dict[str, Any],
    dict[str, Any],
    list[Line],
    dict[str, Any],
]:
    s, hk = args
    m = _FEAT_CTX["meta_37"][s]
    up = _FEAT_CTX["chain_by_sh"][(s, hk)]
    ver_lns = _verified_lines_from_clip_doc(m["clip"])
    excl_flags = [
        bool(isinstance(r, dict) and r.get("transcription_excluded") is True)
        for r in m["clip"].get("lines", [])
    ]
    ra98, rr98, l622_98 = build_phase98_clean_evidence_features(
        up["base_94a"],
        m["full_nano"],
        m["asr_doc"],
        up["sel_wins"],
        m["prof"],
        lines_621a=up["lines_621a"],
        lines_72ab=up["lines_72ab"],
        cold_lines=m["cold"],
        anchored_lines=m["anc"] if bool(m["has_anc"]) else None,
        has_machine_anchors=bool(m["has_anc"]),
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
        truth_lines=ver_lns,
    )
    ra10, rr10, l622_10 = build_phase10_mbr_lattice_features(
        up["base_94a_p10"],
        m["full_nano"],
        m["asr_doc"],
        up["sel_wins"],
        m["prof"],
        lines_621a=up["lines_621a"],
        lines_72ab=up["lines_72ab"],
        cold_lines=m["cold"],
        anchored_lines=m["anc"] if bool(m["has_anc"]) else None,
        has_machine_anchors=bool(m["has_anc"]),
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
        truth_lines=ver_lns,
        truth_excluded_flags=excl_flags,
    )
    ns_c = len(ra10["S"][0])
    ne_c = len(ra10["E"][0])
    dummy_pm = {
        "S_good": np.full(ns_c, 0.5, dtype=np.float32),
        "S_sev": np.zeros(ns_c, dtype=np.float32),
        "S_harm": np.zeros(ns_c, dtype=np.float32),
        "E_good": np.full(ne_c, 0.5, dtype=np.float32),
        "E_sev": np.zeros(ne_c, dtype=np.float32),
        "E_harm": np.zeros(ne_c, dtype=np.float32),
    }
    ss10_tmpl = build_phase10_span_and_seam_tensors(
        ra10,
        dummy_pm,
        m["prof"],
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
    )
    return (s, hk, ra98, rr98, l622_98, ra10, rr10, l622_10, ss10_tmpl)


def _fit_p98_nested_int9_buckets(
    recs_abs: dict[str, dict[str, Any]],
    recs_rel: dict[str, dict[str, Any]],
    aux_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    inner_fold_recs: list[tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]],
    *,
    alpha_rel: float = 0.50,
    seeds: int = 4,
    inner_seeds: int = 2,
) -> tuple[Any, Any]:
    """Fit strictly-nested Phase 9.8 1D + 2D heads with per-inner-bucket Stage 5.4 isolation (zero edits to `clean_evidence_viterbi.py`)."""
    in_folds = partition_inner_artist_folds(train_songs, canonical_artist_fold, n_folds=3)
    full_marg_heads = fit_phase96_dual_view_heads(recs_abs, recs_rel, train_songs, seeds=seeds)
    p_marg_oof: dict[str, dict[str, np.ndarray]] = {}
    for hold_idx, (in_tr, val_b) in enumerate(in_folds):
        ra_h, rr_h = inner_fold_recs[hold_idx]
        m_h = fit_phase96_dual_view_heads(ra_h, rr_h, in_tr, seeds=inner_seeds)
        for s in val_b:
            p_marg_oof[s] = predict_phase96_dual_view_probabilities(
                m_h[0], m_h[1], m_h[2], m_h[3], recs_abs[s], recs_rel[s], alpha_rel=alpha_rel
            )
    ss_oof = {
        s: build_phase97_span_and_seam_tensors(
            recs_abs[s],
            p_marg_oof[s],
            aux_by_song[s]["prof"],
            lead_levels_db=aux_by_song[s].get("lead_db"),
            backing_levels_db=aux_by_song[s].get("back_db"),
            stem_frame_s=float(aux_by_song[s].get("stem_fs", 0.05)),
        )
        for s in train_songs
    }
    full_pair_heads = fit_phase97_span_and_seam_heads(ss_oof, train_songs, seeds=seeds)
    return (full_marg_heads, full_pair_heads)


_FIT_CTX: dict[str, Any] = {}


def _resolve_fold_hashes(
    tag: str,
    tr_songs: list[str],
    te_songs: list[str],
    a9_set: frozenset[str],
    hash_by_e9_song: dict[tuple[tuple[str, ...], str], str],
    loao_h: dict[str, str],
    jam_h: dict[str, str],
) -> tuple[dict[str, str], dict[str, str], list[dict[str, str]], dict[str, str]]:
    ho_set = frozenset() if tag == "all_int17" else frozenset([tag])
    tr_hk = {
        s: hash_by_e9_song[(_e9_key(ho_set | {canonical_artist_fold(s)}, a9_set), s)]
        for s in tr_songs
    }
    te_hk = {s: (jam_h[s] if s in jam_h else loao_h[s]) for s in te_songs}
    in_folds = partition_inner_artist_folds(tr_songs, canonical_artist_fold, n_folds=3)
    inner_hks_by_hold: list[dict[str, str]] = []
    inner_val_hk_by_song: dict[str, str] = {}
    for _in_tr, val_b in in_folds:
        val_arts = frozenset(canonical_artist_fold(x) for x in val_b)
        hk_map_h = {
            s: hash_by_e9_song[(_e9_key(ho_set | val_arts | {canonical_artist_fold(s)}, a9_set), s)]
            for s in tr_songs
        }
        inner_hks_by_hold.append(hk_map_h)
        for sv in val_b:
            inner_val_hk_by_song[sv] = hk_map_h[sv]
    return (tr_hk, te_hk, inner_hks_by_hold, inner_val_hk_by_song)


def _fold_fit_worker(args: tuple[str, str, list[str], list[str]]) -> tuple[str, str, Any, Any, Any]:
    arch, tag, tr_songs, te_songs = args
    aux_map = _FIT_CTX["aux_map"]
    a9_set = _FIT_CTX["a9_set"]
    hash_by_e9_song = _FIT_CTX["hash_by_e9_song"]
    loao_h = _FIT_CTX["loao_h"]
    jam_h = _FIT_CTX["jam_h"]

    tr_hk, te_hk, inner_hks_by_hold, _val_hk = _resolve_fold_hashes(
        tag, tr_songs, te_songs, a9_set, hash_by_e9_song, loao_h, jam_h
    )

    if arch == "p98":
        fa = _FIT_CTX["p98_abs"]
        fr = _FIT_CTX["p98_rel"]
        tr_abs = {s: fa[(s, tr_hk[s])] for s in tr_songs}
        tr_rel = {s: fr[(s, tr_hk[s])] for s in tr_songs}
        in_recs98 = [
            ({s: fa[(s, hmap[s])] for s in tr_songs}, {s: fr[(s, hmap[s])] for s in tr_songs})
            for hmap in inner_hks_by_hold
        ]
        mh, ph = _fit_p98_nested_int9_buckets(
            tr_abs,
            tr_rel,
            aux_map,
            tr_songs,
            in_recs98,
            alpha_rel=0.50,
            seeds=4,
            inner_seeds=2,
        )
        te_out = {}
        for s in te_songs:
            ra_te = fa[(s, te_hk[s])]
            rr_te = fr[(s, te_hk[s])]
            pm_te = predict_phase96_dual_view_probabilities(
                mh[0], mh[1], mh[2], mh[3], ra_te, rr_te, alpha_rel=0.50
            )
            ss_te = build_phase97_span_and_seam_tensors(
                ra_te,
                pm_te,
                aux_map[s]["prof"],
                lead_levels_db=aux_map[s]["lead_db"],
                backing_levels_db=aux_map[s]["back_db"],
                stem_frame_s=float(aux_map[s]["stem_fs"]),
            )
            te_out[s] = {
                "p_marg": pm_te,
                "ss_meta": {
                    "span_meta": ss_te["span_meta"],
                    "span_slices": ss_te["span_slices"],
                    "seam_meta": ss_te["seam_meta"],
                    "seam_slices": ss_te["seam_slices"],
                },
                "ss_preds": predict_phase97_span_and_seam_probabilities(ph[0], ph[1], ss_te),
            }
        return (arch, tag, te_out, {}, None)

    fa10 = _FIT_CTX["p10_abs"]
    fr10 = _FIT_CTX["p10_rel"]
    ss_by_id = _FIT_CTX["p10_ss_by_id"]
    tr_abs10 = {s: fa10[(s, tr_hk[s])] for s in tr_songs}
    tr_rel10 = {s: fr10[(s, tr_hk[s])] for s in tr_songs}
    in_recs10 = [
        ({s: fa10[(s, hmap[s])] for s in tr_songs}, {s: fr10[(s, hmap[s])] for s in tr_songs})
        for hmap in inner_hks_by_hold
    ]
    mh10, svh10, ph10, tr_oof10 = fit_phase10_mbr_lattice_heads(
        tr_abs10,
        tr_rel10,
        aux_map,
        tr_songs,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        alpha_rel=0.50,
        seeds=4,
        inner_seeds=3,
        inner_fold_recs=in_recs10,
        ss_templates_by_rec_id=ss_by_id,
    )
    te_out10 = {}
    for s in te_songs:
        ra_te = fa10[(s, te_hk[s])]
        rr_te = fr10[(s, te_hk[s])]
        pm_te = predict_phase10_marginal_and_severe_probabilities(
            mh10, svh10, ra_te, rr_te, alpha_rel=0.50
        )
        ss_te = _update_ss_marginal_columns(ss_by_id[id(ra_te)], ra_te, pm_te)
        te_out10[s] = {
            "p_marg": pm_te,
            "ss_meta": {
                "span_meta": ss_te["span_meta"],
                "span_slices": ss_te["span_slices"],
                "seam_meta": ss_te["seam_meta"],
                "seam_slices": ss_te["seam_slices"],
            },
            "ss_preds": predict_phase10_span_and_seam_probabilities(ph10[0], ph10[1], ss_te),
        }
    heads_full = (mh10, svh10, ph10) if tag == "all_int17" else None
    return (arch, tag, te_out10, tr_oof10, heads_full)


def _project_song_lines(slug_proj: str | None, lines: list[Line]) -> list[Line]:
    return project_freeze_lines_for_scoring(slug_proj, lines) if slug_proj else lines


def select_phase10_operating_point_strict_inner_oof(
    tr_songs: list[str],
    tr_oof_pack: dict[str, dict[str, Any]],
    tr_rec_abs_by_song: dict[str, dict[str, Any]],
    tr_base_94a_by_song: dict[str, list[Line]],
    tr_ctrl621_proj_by_song: dict[str, list[Line]],
    tr_ctrl622_proj_by_song: dict[str, list[Line]],
    tr_clips_by_song: dict[str, dict[str, Any]],
    meta_37: dict[str, dict[str, Any]],
    *,
    grid: tuple[dict[str, Any], ...] = PHASE10A1_DE_CLAMPED_OPERATING_GRID,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select Phase 10A.1 operating point STRICTLY on `tr_songs`'s 3-bucket inner-OOF predictions."""
    best_cfg: dict[str, Any] | None = None
    best_rank: tuple[int, int, int, int] = (10**9, 10**9, 10**9, 10**9)
    grid_diagnostics: dict[str, Any] = {}

    for cfg in grid:
        preds_proj: dict[str, list[Line]] = {}
        for s in tr_songs:
            ep = tr_oof_pack[s]
            arr = decode_phase10_mbr_viterbi(
                tr_rec_abs_by_song[s],
                ep["p_marg"],
                ep["ss_meta"],
                ep["ss_preds"],
                has_machine_anchors=bool(meta_37[s]["has_anc"]),
                abstain_to_621a=bool(cfg["abstain_to_621a"]),
                mbr_mode=str(cfg["mbr_mode"]),
                alpha_span=float(cfg["alpha_span"]),
                mbr_sharpness=float(cfg["mbr_sharpness"]),
                tau_anchored=float(cfg["tau_anchored"]),
                tau_anchor_free=float(cfg["tau_anchor_free"]),
                tau_vocable_bonus=float(cfg["tau_vocable_bonus"]),
                beta_sev_s=float(cfg["beta_sev_s"]),
                beta_sev_e=float(cfg["beta_sev_e"]),
                beta_miss_s=float(cfg["beta_miss_s"]),
                beta_miss_e=float(cfg["beta_miss_e"]),
                gamma_seam=float(cfg["gamma_seam"]),
                beta_seam_harm=float(cfg["beta_seam_harm"]),
                kappa_vo_gap=float(cfg["kappa_vo_gap"]),
                deadzone_621a_ms=int(cfg["deadzone_621a_ms"]),
                line_guard_thresh_anchored=float(cfg.get("line_guard_thresh_anchored", 0.0)),
                line_guard_thresh_anchor_free=float(cfg.get("line_guard_thresh_anchor_free", 0.0)),
            )
            raw_lns = apply_phase10_endpoint_array_to_lines(tr_base_94a_by_song[s], arr)
            preds_proj[s] = _project_song_lines(meta_37[s]["slug_proj"], raw_lns)

        sc621 = score_authoritative_alignment_corpus(
            preds_proj, tr_clips_by_song, control_preds_by_song=tr_ctrl621_proj_by_song
        )
        sc622 = score_authoritative_alignment_corpus(
            preds_proj, tr_clips_by_song, control_preds_by_song=tr_ctrl622_proj_by_song
        )
        _lf622, lb622, _wtl622 = _count_line_fixes_and_breaks(
            preds_proj, tr_ctrl622_proj_by_song, tr_clips_by_song
        )

        sev_new_621 = int(sc621["severe_onsets_created"]) + int(sc621["severe_releases_created"])
        sev_new_622 = int(sc622["severe_onsets_created"]) + int(sc622["severe_releases_created"])
        passes_safety = sev_new_621 == 0 and sev_new_622 == 0

        grid_diagnostics[cfg["op_id"]] = {
            "passes_zero_new_severe_gate": passes_safety,
            "inner_oof_corr_words": int(sc621["total_words_requiring_correction"]),
            "inner_oof_pure_timing_words": int(sc621["pure_matched_timing_only_correction_words"]),
            "inner_oof_zero_corr_songs": int(sc621["zero_correction_songs"]),
            "inner_oof_matched_zero_songs": int(sc621["matched_zero_timing_correction_songs"]),
            "inner_oof_near_lock_le2_songs": int(sc621["near_lock_le2_corrections_songs"]),
            "inner_oof_catastrophic_words": int(sc621["catastrophic_words_gt_1s"]),
            "inner_oof_new_sev_vs_621a": [
                int(sc621["severe_onsets_created"]),
                int(sc621["severe_releases_created"]),
            ],
            "inner_oof_new_sev_vs_622": [
                int(sc622["severe_onsets_created"]),
                int(sc622["severe_releases_created"]),
            ],
            "inner_oof_lines_broken_vs_622": int(lb622),
        }

        if passes_safety:
            lock_bonus = (
                int(sc621["zero_correction_songs"])
                + int(sc621["matched_zero_timing_correction_songs"])
                + int(sc621["near_lock_le2_corrections_songs"])
            )
            rank = (
                int(sc621["total_words_requiring_correction"]),
                -lock_bonus,
                int(sc621["catastrophic_words_gt_1s"]),
                int(lb622),
            )
            if rank < best_rank:
                best_rank = rank
                best_cfg = cfg

    if best_cfg is None:
        best_cfg = grid[0]
    return (best_cfg, grid_diagnostics)


# ==============================================================================
# Full End-to-End `+1.210s` Perturbation Audit Through Decoded Phase 10 Timestamps
# ==============================================================================


_E2E_PERT_CTX: dict[str, Any] = {}


def _e2e_pert_fold_worker(args: tuple[str, str]) -> tuple[str, str, float, str]:
    """Run full Stage 5.4 -> Target Matching -> Inner-OOF Fit -> Op Selection -> Viterbi Decode under `+1.210s` perturbation."""
    mode, pert_art = args
    up_state = _E2E_PERT_CTX["up_state"]
    p_cache = _E2E_PERT_CTX["p_cache"]
    clean_p10_abs = _E2E_PERT_CTX["p10_abs"]
    clean_p10_rel = _E2E_PERT_CTX["p10_rel"]
    clean_l622 = _E2E_PERT_CTX["l622_by_sh"]
    clean_decoded_proj = _E2E_PERT_CTX["clean_decoded_proj"]
    aux_map = _E2E_PERT_CTX["aux_map"]

    meta_37 = up_state["meta_37"]
    int9 = up_state["int9"]
    a9_set = up_state["a9_set"]
    int17 = up_state["int17"]
    vf_by_path = up_state["vf_by_path"]
    raw_clips_17_pert = up_state["raw_clips_17_pert"]
    clean_chain_by_sh = up_state["chain_by_sh"]

    # Mutate `clips` for `pert_art` BEFORE Stage 5.4 refit, target matching, feature build, inner-OOF fit, and decoding!
    clips_run = {
        s: (raw_clips_17_pert[s] if canonical_artist_fold(s) == pert_art else meta_37[s]["clip"])
        for s in int17
    }

    if mode == "heldout":
        tr_songs = [s for s in int17 if canonical_artist_fold(s) != pert_art]
        te_songs = [s for s in int17 if canonical_artist_fold(s) == pert_art]
        ho_set = frozenset([pert_art])
    else:
        # Positive non-nested control: INCLUDE perturbed `pert_art` in training (`ho_set = ∅`) AND
        # use unscoped `int9` Stage 5.4 + full `int17` Phase 10 training to prove perturbation sensitivity!
        tr_songs = list(int17)
        te_songs = [s for s in int17 if canonical_artist_fold(s) in ("sweet trip", "ear")]
        ho_set = frozenset()

    in_folds = partition_inner_artist_folds(tr_songs, canonical_artist_fold, n_folds=3)

    # Fit Stage 5.4 selectors using `pert_artist = pert_art`!
    needed_e9_here: set[tuple[str, ...]] = set()
    if mode == "heldout":
        needed_e9_here.add(_e9_key(ho_set, a9_set))
        for s in tr_songs:
            needed_e9_here.add(_e9_key(ho_set | {canonical_artist_fold(s)}, a9_set))
        for in_tr, val_b in in_folds:
            v_arts = frozenset(canonical_artist_fold(x) for x in val_b)
            needed_e9_here.add(_e9_key(ho_set | v_arts, a9_set))
            for s in in_tr:
                needed_e9_here.add(_e9_key(ho_set | v_arts | {canonical_artist_fold(s)}, a9_set))
    else:
        needed_e9_here.add(())

    local_sel_by_e9: dict[tuple[str, ...], dict[str, list[Line]]] = {}
    for e9_t in sorted(needed_e9_here):
        tr_9 = [s for s in int9 if canonical_artist_fold(s) not in e9_t]
        _, preds_9 = _sel_memo_worker((("e2e_pert", mode, pert_art, e9_t), tr_9, int17, pert_art))
        local_sel_by_e9[e9_t] = preds_9

    local_chains = dict(clean_chain_by_sh)
    local_p10_abs = dict(clean_p10_abs)
    local_p10_rel = dict(clean_p10_rel)
    local_l622 = dict(clean_l622)
    local_hash: dict[tuple[tuple[str, ...], str], str] = {}

    for e9_t, pmap in local_sel_by_e9.items():
        for s_p, lns_p in pmap.items():
            hk = _lines_canonical_hash(lns_p)
            local_hash[(e9_t, s_p)] = hk
            if (s_p, hk) not in local_chains:
                local_chains[(s_p, hk)] = _run_upstream_chain_for_selected(
                    lns_p, meta_37[s_p], p_cache, vf_by_path
                )
            # Rebuild Phase 10 features whenever `(s_p, hk)` is new OR `s_p` belongs to `pert_art` (perturbed truth_lines!)
            if (s_p, hk) not in local_p10_abs or canonical_artist_fold(s_p) == pert_art:
                m_s = meta_37[s_p]
                up_s = local_chains[(s_p, hk)]
                ver_lns = _verified_lines_from_clip_doc(clips_run[s_p])
                excl_flags = [
                    bool(isinstance(r, dict) and r.get("transcription_excluded") is True)
                    for r in clips_run[s_p].get("lines", [])
                ]
                ra10, rr10, l622_10 = build_phase10_mbr_lattice_features(
                    up_s["base_94a_p10"],
                    m_s["full_nano"],
                    m_s["asr_doc"],
                    up_s["sel_wins"],
                    m_s["prof"],
                    lines_621a=up_s["lines_621a"],
                    lines_72ab=up_s["lines_72ab"],
                    cold_lines=m_s["cold"],
                    anchored_lines=m_s["anc"] if bool(m_s["has_anc"]) else None,
                    has_machine_anchors=bool(m_s["has_anc"]),
                    lead_levels_db=m_s["lf_levels"],
                    backing_levels_db=m_s["bk_levels"],
                    stem_frame_s=float(m_s["lf_fs"]),
                    truth_lines=ver_lns,
                    truth_excluded_flags=excl_flags,
                )
                local_p10_abs[(s_p, hk)] = ra10
                local_p10_rel[(s_p, hk)] = rr10
                local_l622[(s_p, hk)] = l622_10

    if mode == "heldout":
        tr_hk = {
            s: local_hash[(_e9_key(ho_set | {canonical_artist_fold(s)}, a9_set), s)]
            for s in tr_songs
        }
        te_hk = {s: local_hash[(_e9_key(ho_set, a9_set), s)] for s in te_songs}
        in_hks = []
        val_hk_map = {}
        for _in_tr, val_b in in_folds:
            v_arts = frozenset(canonical_artist_fold(x) for x in val_b)
            hmap = {
                s: local_hash[(_e9_key(ho_set | v_arts | {canonical_artist_fold(s)}, a9_set), s)]
                for s in tr_songs
            }
            in_hks.append(hmap)
            for sv in val_b:
                val_hk_map[sv] = hmap[sv]
    else:
        tr_hk = {s: local_hash[((), s)] for s in tr_songs}
        te_hk = {s: local_hash[((), s)] for s in te_songs}
        in_hks = [tr_hk for _ in in_folds]
        val_hk_map = dict(tr_hk)

    tr_abs10 = {s: local_p10_abs[(s, tr_hk[s])] for s in tr_songs}
    tr_rel10 = {s: local_p10_rel[(s, tr_hk[s])] for s in tr_songs}
    in_recs10 = [
        (
            {s: local_p10_abs[(s, hmap[s])] for s in tr_songs},
            {s: local_p10_rel[(s, hmap[s])] for s in tr_songs},
        )
        for hmap in in_hks
    ]
    mh10, svh10, ph10, tr_oof10 = fit_phase10_mbr_lattice_heads(
        tr_abs10,
        tr_rel10,
        aux_map,
        tr_songs,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        alpha_rel=0.50,
        seeds=4,
        inner_seeds=3,
        inner_fold_recs=in_recs10,
        ss_templates_by_rec_id=_E2E_PERT_CTX["p10_ss_by_id"],
    )

    tr_val_ra = {s: local_p10_abs[(s, val_hk_map[s])] for s in tr_songs}
    tr_val_b94 = {s: local_chains[(s, val_hk_map[s])]["base_94a_p10"] for s in tr_songs}
    tr_val_c621 = {
        s: _project_song_lines(
            meta_37[s]["slug_proj"], local_chains[(s, val_hk_map[s])]["lines_621a"]
        )
        for s in tr_songs
    }
    tr_val_c622 = {
        s: _project_song_lines(meta_37[s]["slug_proj"], local_l622[(s, val_hk_map[s])])
        for s in tr_songs
    }
    chosen_cfg, _ = select_phase10_operating_point_strict_inner_oof(
        tr_songs,
        tr_oof10,
        tr_val_ra,
        tr_val_b94,
        tr_val_c621,
        tr_val_c622,
        {s: clips_run[s] for s in tr_songs},
        meta_37,
    )

    max_diff_s = 0.0
    for s in te_songs:
        ra_te = local_p10_abs[(s, te_hk[s])]
        rr_te = local_p10_rel[(s, te_hk[s])]
        pm_te = predict_phase10_marginal_and_severe_probabilities(
            mh10, svh10, ra_te, rr_te, alpha_rel=0.50
        )
        ss_by_id_e2e = _E2E_PERT_CTX["p10_ss_by_id"]
        if id(ra_te) in ss_by_id_e2e:
            ss_te = _update_ss_marginal_columns(ss_by_id_e2e[id(ra_te)], ra_te, pm_te)
        else:
            ss_te = build_phase10_span_and_seam_tensors(
                ra_te,
                pm_te,
                aux_map[s]["prof"],
                lead_levels_db=aux_map[s]["lead_db"],
                backing_levels_db=aux_map[s]["back_db"],
                stem_frame_s=float(aux_map[s]["stem_fs"]),
            )
        ss_preds_te = predict_phase10_span_and_seam_probabilities(ph10[0], ph10[1], ss_te)
        arr_te = decode_phase10_mbr_viterbi(
            ra_te,
            pm_te,
            ss_te,
            ss_preds_te,
            has_machine_anchors=bool(meta_37[s]["has_anc"]),
            abstain_to_621a=bool(chosen_cfg["abstain_to_621a"]),
            mbr_mode=str(chosen_cfg["mbr_mode"]),
            alpha_span=float(chosen_cfg["alpha_span"]),
            mbr_sharpness=float(chosen_cfg["mbr_sharpness"]),
            tau_anchored=float(chosen_cfg["tau_anchored"]),
            tau_anchor_free=float(chosen_cfg["tau_anchor_free"]),
            tau_vocable_bonus=float(chosen_cfg["tau_vocable_bonus"]),
            beta_sev_s=float(chosen_cfg["beta_sev_s"]),
            beta_sev_e=float(chosen_cfg["beta_sev_e"]),
            beta_miss_s=float(chosen_cfg["beta_miss_s"]),
            beta_miss_e=float(chosen_cfg["beta_miss_e"]),
            gamma_seam=float(chosen_cfg["gamma_seam"]),
            beta_seam_harm=float(chosen_cfg["beta_seam_harm"]),
            kappa_vo_gap=float(chosen_cfg["kappa_vo_gap"]),
            deadzone_621a_ms=int(chosen_cfg["deadzone_621a_ms"]),
            line_guard_thresh_anchored=float(chosen_cfg.get("line_guard_thresh_anchored", 0.0)),
            line_guard_thresh_anchor_free=float(
                chosen_cfg.get("line_guard_thresh_anchor_free", 0.0)
            ),
        )
        raw_te = apply_phase10_endpoint_array_to_lines(
            local_chains[(s, te_hk[s])]["base_94a_p10"], arr_te
        )
        proj_te = _project_song_lines(meta_37[s]["slug_proj"], raw_te)
        ref_clean = (
            clean_decoded_proj[s]
            if mode == "heldout"
            else _E2E_PERT_CTX["pos_clean_non_nested_proj"][s]
        )
        max_diff_s = max(max_diff_s, _max_lines_abs_diff_s(proj_te, ref_clean))

    return (mode, pert_art, max_diff_s, str(chosen_cfg["op_id"]))


def _evaluate_arm_full_scoreboard(
    label: str,
    preds_proj: dict[str, list[Line]],
    int17: list[str],
    jam20: list[str],
    all37: list[str],
    clips_all: dict[str, dict[str, Any]],
    ctrl621_proj: dict[str, list[Line]],
    ctrl622_proj: dict[str, list[Line]],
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
    sc_jam_621 = score_authoritative_alignment_corpus(
        {s: preds_proj[s] for s in jam20},
        clips_jam,
        control_preds_by_song={s: ctrl621_proj[s] for s in jam20},
    )
    sc_jam_622 = score_authoritative_alignment_corpus(
        {s: preds_proj[s] for s in jam20},
        clips_jam,
        control_preds_by_song={s: ctrl622_proj[s] for s in jam20},
    )
    sc_all_621 = score_authoritative_alignment_corpus(
        preds_proj, clips_all, control_preds_by_song=ctrl621_proj
    )

    lf621, lb621, wtl621 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in int17}, {s: ctrl621_proj[s] for s in int17}, clips_int
    )
    lf622, lb622, wtl622 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in int17}, {s: ctrl622_proj[s] for s in int17}, clips_int
    )
    jlf621, jlb621, jwtl621 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in jam20}, {s: ctrl621_proj[s] for s in jam20}, clips_jam
    )

    t_w = [sc_int_621["song_perfection_tiers_by_words"][k] for k in SONG_PERFECTION_TIER_KEYS]
    t_m = [
        sc_int_621["song_perfection_tiers_by_timing_only_words"][k]
        for k in SONG_PERFECTION_TIER_KEYS
    ]
    print(
        f"  {label:42s} | Int17={sc_int_621['total_words_requiring_correction']:3d} "
        f"(pure={sc_int_621['pure_matched_timing_only_correction_words']:3d} "
        f"0corr={sc_int_621['zero_correction_songs']}/{sc_int_621['matched_zero_timing_correction_songs']} "
        f"le2={sc_int_621['near_lock_le2_corrections_songs']} "
        f"tiersW={t_w} "
        f"tiersM={t_m} "
        f"sevS/E={sc_int_621['onset_errors_gt_1s']}+{sc_int_621['release_errors_gt_1s']} "
        f"newSev621={sc_int_621['severe_onsets_created']}+{sc_int_621['severe_releases_created']} "
        f"newSev622={sc_int_622['severe_onsets_created']}+{sc_int_622['severe_releases_created']} "
        f"lines621=+{lf621}/-{lb621} songs621={wtl621[0]}W/{wtl621[1]}T/{wtl621[2]}L) | "
        f"Jam20={sc_jam_621['total_words_requiring_correction']:4d} "
        f"(0corr={sc_jam_621['zero_correction_songs']}/{sc_jam_621['matched_zero_timing_correction_songs']} "
        f"sevS/E={sc_jam_621['onset_errors_gt_1s']}+{sc_jam_621['release_errors_gt_1s']} "
        f"newSev621={sc_jam_621['severe_onsets_created']}+{sc_jam_621['severe_releases_created']} "
        f"lines621=+{jlf621}/-{jlb621} songs621={jwtl621[0]}W/{jwtl621[1]}T/{jwtl621[2]}L) | "
        f"All37={sc_all_621['total_words_requiring_correction']:4d}",
        flush=True,
    )
    return {
        "int17_vs_621a": sc_int_621,
        "int17_vs_622": sc_int_622,
        "jam20_vs_621a": sc_jam_621,
        "jam20_vs_622": sc_jam_622,
        "all37_vs_621a": sc_all_621,
        "int17_lines_fixed_vs_621a": lf621,
        "int17_lines_broken_vs_621a": lb621,
        "int17_songs_wtl_vs_621a": list(wtl621),
        "int17_lines_fixed_vs_622": lf622,
        "int17_lines_broken_vs_622": lb622,
        "int17_songs_wtl_vs_622": list(wtl622),
        "jam20_lines_fixed_vs_621a": jlf621,
        "jam20_lines_broken_vs_621a": jlb621,
        "jam20_songs_wtl_vs_621a": list(jwtl621),
    }


def _audit_jamendo_4_historical_severe_words(
    preds_by_arm: dict[str, dict[str, list[Line]]],
    clips_all: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    targets = [
        ("Avercage - Embers", 12, "in"),
        ("Avercage - Embers", 40, "rendered"),
        ("Explosive ear candy - Like The Sun", 41, "you"),
        ("Songwriterz - Back In Time", 20, "older"),
    ]
    rows = []
    for sname, line_1idx, word_tok in targets:
        ver_lns = _verified_lines_from_clip_doc(clips_all[sname])
        li = line_1idx - 1
        vln = ver_lns[li]
        wi = next(
            i
            for i, w in enumerate(vln.words)
            if _norm_eval_word_token(w.text) == _norm_eval_word_token(word_tok)
        )
        vw = vln.words[wi]
        gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
        entry: dict[str, Any] = {
            "song": sname,
            "line_1idx": line_1idx,
            "word": word_tok,
            "truth_span_s": [round(gs, 3), round(ge, 3)],
            "arms": {},
        }
        for arm_nm, pmap in preds_by_arm.items():
            pw = pmap[sname][li].words[wi]
            ps, pe = float(pw.start or 0.0), float(pw.end or 0.0)
            on_ms = round(abs(ps - gs) * 1000.0, 1)
            re_ms = round(abs(pe - ge) * 1000.0, 1)
            entry["arms"][arm_nm] = {
                "pred_span_s": [round(ps, 3), round(pe, 3)],
                "onset_err_ms": on_ms,
                "release_err_ms": re_ms,
                "is_severe_gt_1s": bool(on_ms > 1000.0 or re_ms > 1000.0),
            }
        rows.append(entry)
    return rows


def run_benchmark() -> tuple[dict[str, Any], FrozenPhase10MbrLatticeBundle]:
    t_start = time.perf_counter()
    p_cache = ContentAddressedProfileCache(enabled=True)
    up_state = load_full17_nested_int9_and_jam20_inputs(p_cache, max_workers=7)

    meta_37 = up_state["meta_37"]
    a9_set = up_state["a9_set"]
    int17 = up_state["int17"]
    jam20 = up_state["jam20"]
    all37 = up_state["all37"]
    artists = up_state["artists"]
    chain_by_sh = up_state["chain_by_sh"]
    default_up_37 = up_state["default_up_37"]
    hash_by_e9_song = up_state["hash_by_e9_song"]
    loao_h = up_state["loao13_hash_by_song"]
    jam_h = up_state["jam_hash_by_song"]

    # Build Phase 9.8 and Phase 10 features for every unique `(song, trajectory_hash)` pair!
    t_feat = time.perf_counter()
    _FEAT_CTX.update({"meta_37": meta_37, "chain_by_sh": chain_by_sh})
    feat_jobs = sorted(chain_by_sh.keys())
    p98_abs: dict[tuple[str, str], dict[str, Any]] = {}
    p98_rel: dict[tuple[str, str], dict[str, Any]] = {}
    p10_abs: dict[tuple[str, str], dict[str, Any]] = {}
    p10_rel: dict[tuple[str, str], dict[str, Any]] = {}
    p10_ss_by_id: dict[int, dict[str, Any]] = {}
    l622_by_sh: dict[tuple[str, str], list[Line]] = {}

    fork_ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=7, mp_context=fork_ctx) as pool:
        for s_f, hk_f, ra98, rr98, _l98, ra10, rr10, l10, ss10_t in pool.map(
            _build_both_p98_and_p10_feat_worker, feat_jobs, chunksize=2
        ):
            p98_abs[(s_f, hk_f)] = ra98
            p98_rel[(s_f, hk_f)] = rr98
            p10_abs[(s_f, hk_f)] = ra10
            p10_rel[(s_f, hk_f)] = rr10
            p10_ss_by_id[id(ra10)] = ss10_t
            l622_by_sh[(s_f, hk_f)] = l10

    int_exact_p10 = sum(int(p10_abs[(s, loao_h[s])]["T_exact_line"].sum()) for s in int17)
    int_all_p10 = sum(int(np.isfinite(p10_abs[(s, loao_h[s])]["T"][:, 0]).sum()) for s in int17)
    assert int_exact_p10 == 3180, (
        f"Expected 3,180 exact line-local/merged Internal-17 targets, got {int_exact_p10}"
    )
    print(
        f"Built Phase 9.8 & Phase 10A.1 lattices across all {len(feat_jobs)} unique trajectories "
        f"(T_exact_line={int_exact_p10}/{int_all_p10}) in {time.perf_counter() - t_feat:.1f}s",
        flush=True,
    )

    aux_map = {
        s: {
            "prof": meta_37[s]["prof"],
            "lead_db": meta_37[s]["lf_levels"],
            "back_db": meta_37[s]["bk_levels"],
            "stem_fs": float(meta_37[s]["lf_fs"]),
        }
        for s in all37
    }
    _FIT_CTX.update(
        {
            "aux_map": aux_map,
            "a9_set": a9_set,
            "hash_by_e9_song": hash_by_e9_song,
            "loao_h": loao_h,
            "jam_h": jam_h,
            "p98_abs": p98_abs,
            "p98_rel": p98_rel,
            "p10_abs": p10_abs,
            "p10_rel": p10_rel,
            "p10_ss_by_id": p10_ss_by_id,
        }
    )

    fit_jobs: list[tuple[str, str, list[str], list[str]]] = []
    for arch in ("p98", "p10"):
        for f_art in artists:
            tr_s = [s for s in int17 if canonical_artist_fold(s) != f_art]
            te_s = [s for s in int17 if canonical_artist_fold(s) == f_art]
            fit_jobs.append((arch, f_art, tr_s, te_s))
        fit_jobs.append((arch, "all_int17", int17, jam20))

    p98_te_oof: dict[str, dict[str, Any]] = {}
    p10_te_oof: dict[str, dict[str, Any]] = {}
    p10_tr_oof_by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    p10_full_heads: tuple[Any, Any, Any] | None = None

    t_fit = time.perf_counter()
    with ProcessPoolExecutor(max_workers=7, mp_context=fork_ctx) as pool:
        for arch, tag, te_out, tr_oof, f_heads in pool.map(_fold_fit_worker, fit_jobs):
            if arch == "p98":
                p98_te_oof.update(te_out)
            else:
                p10_te_oof.update(te_out)
                p10_tr_oof_by_fold[tag] = tr_oof
                if f_heads is not None:
                    p10_full_heads = f_heads
    assert p10_full_heads is not None
    print(
        f"Fit strictly-nested Phase 9.8 & Phase 10A.1 3-bucket OOF ensembles ({len(fit_jobs)} jobs) "
        f"in {time.perf_counter() - t_fit:.1f}s",
        flush=True,
    )

    # Assemble strictly-nested `6.2.1A` and `6.2.2` control baselines!
    clips_all = {s: meta_37[s]["clip"] for s in all37}
    ctrl621_proj = {
        s: _project_song_lines(meta_37[s]["slug_proj"], default_up_37[s]["lines_621a"])
        for s in all37
    }
    ctrl622_proj = {
        s: _project_song_lines(
            meta_37[s]["slug_proj"],
            l622_by_sh[(s, jam_h[s] if s in jam_h else loao_h[s])],
        )
        for s in all37
    }

    # Strictly-nested Phase 9.8 refit predictions (committed `anc04_free02_sp35` operating point!)
    p98_fixed_proj: dict[str, list[Line]] = {}
    for s in all37:
        hk = jam_h[s] if s in jam_h else loao_h[s]
        ep98 = p98_te_oof[s]
        arr98 = decode_phase98_clean_evidence_viterbi(
            p98_abs[(s, hk)],
            ep98["p_marg"],
            ep98["ss_meta"],
            ep98["ss_preds"],
            has_machine_anchors=bool(meta_37[s]["has_anc"]),
            tau_anchored=0.04,
            tau_anchor_free=0.02,
            tau_vocable_bonus=0.12,
            abandoned_vo_hinge_s=0.25,
            abandoned_vo_hinge_e=0.20,
            lam=0.15,
            harm_beta_s=0.15,
            harm_beta_e=0.23,
            gamma_span=0.35,
            harm_beta_span=0.52,
            gamma_seam=0.30,
            harm_beta_seam=0.20,
            line_guard_thresh_anchored=0.0,
            line_guard_thresh_anchor_free=0.0,
        )
        raw98 = apply_phase96_endpoint_array_to_lines(default_up_37[s]["base_94a"], arr98)
        p98_fixed_proj[s] = _project_song_lines(meta_37[s]["slug_proj"], raw98)

    # Strict Inner-Fold Operating-Point Selection for Phase 10A.1 (`int9 \ (ho_artist ∪ inner_val_bucket)`)!
    selected_op_by_fold: dict[str, dict[str, Any]] = {}
    inner_grid_by_fold: dict[str, dict[str, Any]] = {}
    p10a1_inner_cal_proj: dict[str, list[Line]] = {}

    for f_art in artists:
        tr_s = [s for s in int17 if canonical_artist_fold(s) != f_art]
        te_s = [s for s in int17 if canonical_artist_fold(s) == f_art]
        _tr_hk, _te_hk, _in_hks, val_hk_map = _resolve_fold_hashes(
            f_art, tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
        )
        tr_ra = {s: p10_abs[(s, val_hk_map[s])] for s in tr_s}
        tr_b94 = {s: chain_by_sh[(s, val_hk_map[s])]["base_94a_p10"] for s in tr_s}
        tr_c621 = {
            s: _project_song_lines(
                meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk_map[s])]["lines_621a"]
            )
            for s in tr_s
        }
        tr_c622 = {
            s: _project_song_lines(meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk_map[s])])
            for s in tr_s
        }
        tr_clips = {s: clips_all[s] for s in tr_s}

        chosen_cfg, fold_diag = select_phase10_operating_point_strict_inner_oof(
            tr_s,
            p10_tr_oof_by_fold[f_art],
            tr_ra,
            tr_b94,
            tr_c621,
            tr_c622,
            tr_clips,
            meta_37,
        )
        selected_op_by_fold[f_art] = chosen_cfg
        inner_grid_by_fold[f_art] = fold_diag

        for s in te_s:
            ep10 = p10_te_oof[s]
            arr10 = decode_phase10_mbr_viterbi(
                p10_abs[(s, loao_h[s])],
                ep10["p_marg"],
                ep10["ss_meta"],
                ep10["ss_preds"],
                has_machine_anchors=bool(meta_37[s]["has_anc"]),
                abstain_to_621a=bool(chosen_cfg["abstain_to_621a"]),
                mbr_mode=str(chosen_cfg["mbr_mode"]),
                alpha_span=float(chosen_cfg["alpha_span"]),
                mbr_sharpness=float(chosen_cfg["mbr_sharpness"]),
                tau_anchored=float(chosen_cfg["tau_anchored"]),
                tau_anchor_free=float(chosen_cfg["tau_anchor_free"]),
                tau_vocable_bonus=float(chosen_cfg["tau_vocable_bonus"]),
                beta_sev_s=float(chosen_cfg["beta_sev_s"]),
                beta_sev_e=float(chosen_cfg["beta_sev_e"]),
                beta_miss_s=float(chosen_cfg["beta_miss_s"]),
                beta_miss_e=float(chosen_cfg["beta_miss_e"]),
                gamma_seam=float(chosen_cfg["gamma_seam"]),
                beta_seam_harm=float(chosen_cfg["beta_seam_harm"]),
                kappa_vo_gap=float(chosen_cfg["kappa_vo_gap"]),
                deadzone_621a_ms=int(chosen_cfg["deadzone_621a_ms"]),
                line_guard_thresh_anchored=float(chosen_cfg.get("line_guard_thresh_anchored", 0.0)),
                line_guard_thresh_anchor_free=float(
                    chosen_cfg.get("line_guard_thresh_anchor_free", 0.0)
                ),
            )
            raw10 = apply_phase10_endpoint_array_to_lines(default_up_37[s]["base_94a_p10"], arr10)
            p10a1_inner_cal_proj[s] = _project_song_lines(meta_37[s]["slug_proj"], raw10)

    # Full `all_int17` inner-OOF operating-point selection for zero-touch `Jamendo-20` & candidate frozen bundle!
    _tr_hk17, _te_hk17, _in_hks17, val_hk_all17 = _resolve_fold_hashes(
        "all_int17", int17, jam20, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    all17_cfg, all17_diag = select_phase10_operating_point_strict_inner_oof(
        int17,
        p10_tr_oof_by_fold["all_int17"],
        {s: p10_abs[(s, val_hk_all17[s])] for s in int17},
        {s: chain_by_sh[(s, val_hk_all17[s])]["base_94a_p10"] for s in int17},
        {
            s: _project_song_lines(
                meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk_all17[s])]["lines_621a"]
            )
            for s in int17
        },
        {
            s: _project_song_lines(meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk_all17[s])])
            for s in int17
        },
        {s: clips_all[s] for s in int17},
        meta_37,
    )
    selected_op_by_fold["all_int17"] = all17_cfg
    inner_grid_by_fold["all_int17"] = all17_diag

    for s in jam20:
        ep10 = p10_te_oof[s]
        arr10 = decode_phase10_mbr_viterbi(
            p10_abs[(s, jam_h[s])],
            ep10["p_marg"],
            ep10["ss_meta"],
            ep10["ss_preds"],
            has_machine_anchors=bool(meta_37[s]["has_anc"]),
            abstain_to_621a=bool(all17_cfg["abstain_to_621a"]),
            mbr_mode=str(all17_cfg["mbr_mode"]),
            alpha_span=float(all17_cfg["alpha_span"]),
            mbr_sharpness=float(all17_cfg["mbr_sharpness"]),
            tau_anchored=float(all17_cfg["tau_anchored"]),
            tau_anchor_free=float(all17_cfg["tau_anchor_free"]),
            tau_vocable_bonus=float(all17_cfg["tau_vocable_bonus"]),
            beta_sev_s=float(all17_cfg["beta_sev_s"]),
            beta_sev_e=float(all17_cfg["beta_sev_e"]),
            beta_miss_s=float(all17_cfg["beta_miss_s"]),
            beta_miss_e=float(all17_cfg["beta_miss_e"]),
            gamma_seam=float(all17_cfg["gamma_seam"]),
            beta_seam_harm=float(all17_cfg["beta_seam_harm"]),
            kappa_vo_gap=float(all17_cfg["kappa_vo_gap"]),
            deadzone_621a_ms=int(all17_cfg["deadzone_621a_ms"]),
            line_guard_thresh_anchored=float(all17_cfg.get("line_guard_thresh_anchored", 0.0)),
            line_guard_thresh_anchor_free=float(
                all17_cfg.get("line_guard_thresh_anchor_free", 0.0)
            ),
        )
        raw10 = apply_phase10_endpoint_array_to_lines(default_up_37[s]["base_94a_p10"], arr10)
        p10a1_inner_cal_proj[s] = _project_song_lines(meta_37[s]["slug_proj"], raw10)

    # Full End-to-End `+1.210s` Decoded Timestamp Perturbation Verification!
    t_pert = time.perf_counter()
    # Build clean non-nested reference (`E9 = ()`, `all_int17`) for the positive non-nested end-to-end control
    pos_tr_hk = {s: hash_by_e9_song[((), s)] for s in int17}
    pos_ra17 = {s: p10_abs[(s, pos_tr_hk[s])] for s in int17}
    pos_rr17 = {s: p10_rel[(s, pos_tr_hk[s])] for s in int17}
    pos_in_folds = partition_inner_artist_folds(int17, canonical_artist_fold, n_folds=3)
    pos_mh, pos_svh, pos_ph, pos_tr_oof = fit_phase10_mbr_lattice_heads(
        pos_ra17,
        pos_rr17,
        aux_map,
        int17,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        alpha_rel=0.50,
        seeds=4,
        inner_seeds=3,
        inner_fold_recs=[(pos_ra17, pos_rr17) for _ in pos_in_folds],
        ss_templates_by_rec_id=p10_ss_by_id,
    )
    pos_cfg, _ = select_phase10_operating_point_strict_inner_oof(
        int17,
        pos_tr_oof,
        pos_ra17,
        {s: chain_by_sh[(s, pos_tr_hk[s])]["base_94a_p10"] for s in int17},
        {
            s: _project_song_lines(
                meta_37[s]["slug_proj"], chain_by_sh[(s, pos_tr_hk[s])]["lines_621a"]
            )
            for s in int17
        },
        {
            s: _project_song_lines(meta_37[s]["slug_proj"], l622_by_sh[(s, pos_tr_hk[s])])
            for s in int17
        },
        {s: clips_all[s] for s in int17},
        meta_37,
    )
    pos_clean_non_nested_proj: dict[str, list[Line]] = {}
    for s_pos in [s for s in int17 if canonical_artist_fold(s) in ("sweet trip", "ear")]:
        pm_p = predict_phase10_marginal_and_severe_probabilities(
            pos_mh, pos_svh, pos_ra17[s_pos], pos_rr17[s_pos], alpha_rel=0.50
        )
        ss_p = _update_ss_marginal_columns(p10_ss_by_id[id(pos_ra17[s_pos])], pos_ra17[s_pos], pm_p)
        ssp_p = predict_phase10_span_and_seam_probabilities(pos_ph[0], pos_ph[1], ss_p)
        arr_p = decode_phase10_mbr_viterbi(
            pos_ra17[s_pos],
            pm_p,
            ss_p,
            ssp_p,
            has_machine_anchors=bool(meta_37[s_pos]["has_anc"]),
            abstain_to_621a=bool(pos_cfg["abstain_to_621a"]),
            mbr_mode=str(pos_cfg["mbr_mode"]),
            alpha_span=float(pos_cfg["alpha_span"]),
            mbr_sharpness=float(pos_cfg["mbr_sharpness"]),
            tau_anchored=float(pos_cfg["tau_anchored"]),
            tau_anchor_free=float(pos_cfg["tau_anchor_free"]),
            tau_vocable_bonus=float(pos_cfg["tau_vocable_bonus"]),
            beta_sev_s=float(pos_cfg["beta_sev_s"]),
            beta_sev_e=float(pos_cfg["beta_sev_e"]),
            beta_miss_s=float(pos_cfg["beta_miss_s"]),
            beta_miss_e=float(pos_cfg["beta_miss_e"]),
            gamma_seam=float(pos_cfg["gamma_seam"]),
            beta_seam_harm=float(pos_cfg["beta_seam_harm"]),
            kappa_vo_gap=float(pos_cfg["kappa_vo_gap"]),
            deadzone_621a_ms=int(pos_cfg["deadzone_621a_ms"]),
            line_guard_thresh_anchored=float(pos_cfg.get("line_guard_thresh_anchored", 0.0)),
            line_guard_thresh_anchor_free=float(pos_cfg.get("line_guard_thresh_anchor_free", 0.0)),
        )
        raw_p = apply_phase10_endpoint_array_to_lines(
            chain_by_sh[(s_pos, pos_tr_hk[s_pos])]["base_94a_p10"], arr_p
        )
        pos_clean_non_nested_proj[s_pos] = _project_song_lines(meta_37[s_pos]["slug_proj"], raw_p)

    _E2E_PERT_CTX.update(
        {
            "up_state": up_state,
            "p_cache": p_cache,
            "p10_abs": p10_abs,
            "p10_rel": p10_rel,
            "p10_ss_by_id": p10_ss_by_id,
            "l622_by_sh": l622_by_sh,
            "clean_decoded_proj": p10a1_inner_cal_proj,
            "pos_clean_non_nested_proj": pos_clean_non_nested_proj,
            "aux_map": aux_map,
        }
    )
    e2e_pert_jobs = [
        ("heldout", "cameron winter"),
        ("heldout", "sweet trip"),
        ("heldout", "dean blunt & elias rønnenfelt"),
        ("heldout", "alvvays"),
        ("positive_non_nested_control", "cameron winter"),
    ]
    e2e_pert_results: dict[str, Any] = {"heldout_folds": {}}
    max_heldout_decoded_diff_s = 0.0
    pos_e2e_diff_s = 0.0
    with ProcessPoolExecutor(max_workers=5, mp_context=fork_ctx) as pool:
        for mode_p, art_p, diff_s, op_p in pool.map(_e2e_pert_fold_worker, e2e_pert_jobs):
            if mode_p == "heldout":
                assert diff_s == 0.0, (
                    f"End-to-end held-out decoded timestamp leakage on {art_p!r}: max_diff={diff_s}s!"
                )
                max_heldout_decoded_diff_s = max(max_heldout_decoded_diff_s, diff_s)
                e2e_pert_results["heldout_folds"][art_p] = {
                    "max_heldout_decoded_timestamp_diff_s": float(diff_s),
                    "selected_inner_oof_op_under_perturbation": op_p,
                }
            else:
                assert diff_s > 0.0, (
                    "End-to-end positive non-nested control had 0.0s decoded timestamp diff!"
                )
                pos_e2e_diff_s = float(diff_s)
                e2e_pert_results["positive_non_nested_control_cameron_winter"] = {
                    "max_decoded_timestamp_diff_s": float(diff_s),
                    "selected_op_under_perturbation": op_p,
                }
    e2e_pert_results["max_heldout_decoded_timestamp_diff_s"] = float(max_heldout_decoded_diff_s)
    e2e_pert_results["positive_non_nested_e2e_max_timestamp_diff_s"] = float(pos_e2e_diff_s)
    up_state["nested_upstream_audit"]["end_to_end_phase10_decoded_perturbation_check"] = (
        e2e_pert_results
    )
    print(
        f"Verified end-to-end +1.210s decoded timestamp perturbation across 4 folds "
        f"(max_heldout_diff={max_heldout_decoded_diff_s:.6f}s, pos_ctrl_diff={pos_e2e_diff_s:.3f}s) "
        f"in {time.perf_counter() - t_pert:.1f}s",
        flush=True,
    )

    print(
        "\n=== Strictly Artist- & Inner-Bucket-Nested (`int9` Stage 5.4) Scoreboard ===",
        flush=True,
    )
    arm_summaries: dict[str, Any] = {
        "ctrl_621a_strictly_nested": _evaluate_arm_full_scoreboard(
            "ctrl_621a_strictly_nested",
            ctrl621_proj,
            int17,
            jam20,
            all37,
            clips_all,
            ctrl621_proj,
            ctrl622_proj,
        ),
        "ctrl_622_strictly_nested": _evaluate_arm_full_scoreboard(
            "ctrl_622_strictly_nested",
            ctrl622_proj,
            int17,
            jam20,
            all37,
            clips_all,
            ctrl621_proj,
            ctrl622_proj,
        ),
        "p98_strictly_nested_refit": _evaluate_arm_full_scoreboard(
            "p98_strictly_nested_refit",
            p98_fixed_proj,
            int17,
            jam20,
            all37,
            clips_all,
            ctrl621_proj,
            ctrl622_proj,
        ),
        "phase10a_clamped_historical": PHASE10A_CLAMPED_HISTORICAL_RECORD,
        "phase10a1_post_audit_de_clamped_ablation": _evaluate_arm_full_scoreboard(
            "phase10a1_post_audit_de_clamped_ablation",
            p10a1_inner_cal_proj,
            int17,
            jam20,
            all37,
            clips_all,
            ctrl621_proj,
            ctrl622_proj,
        ),
    }
    print(
        f"  {'phase10a_clamped_historical (pre-audit)':42s} | Int17=618 (pure=402 0corr=0/0 le2=2 "
        f"sevS/E=50+63 newSev621=0+2 [unif17 Dsco=70]) | Jam20= 971 (newSev621=1+1) | All37=1589",
        flush=True,
    )

    print("\nSelected Inner-OOF Operating Points by Fold (Phase 10A.1):", flush=True)
    for k_f, cfg_f in selected_op_by_fold.items():
        print(f"  {k_f:30s} -> {cfg_f['op_id']} (mode={cfg_f['mbr_mode']})", flush=True)

    print(
        "\n=== Per-Song Internal-17 Comparison (Total Flags / Pure Matched Timing) ===", flush=True
    )
    per_song_table: dict[str, Any] = {}
    for s in int17:
        ns_621 = arm_summaries["ctrl_621a_strictly_nested"]["int17_vs_621a"]["north_star"][
            "per_song"
        ][s]
        ns_622 = arm_summaries["ctrl_622_strictly_nested"]["int17_vs_621a"]["north_star"][
            "per_song"
        ][s]
        ns_98 = arm_summaries["p98_strictly_nested_refit"]["int17_vs_621a"]["north_star"][
            "per_song"
        ][s]
        ns_10 = arm_summaries["phase10a1_post_audit_de_clamped_ablation"]["int17_vs_621a"][
            "north_star"
        ]["per_song"][s]
        per_song_table[s] = {
            "621a": [
                ns_621["words_requiring_correction"],
                ns_621["pure_matched_timing_only_correction_words"],
            ],
            "622": [
                ns_622["words_requiring_correction"],
                ns_622["pure_matched_timing_only_correction_words"],
            ],
            "p98_nested": [
                ns_98["words_requiring_correction"],
                ns_98["pure_matched_timing_only_correction_words"],
            ],
            "phase10a1": [
                ns_10["words_requiring_correction"],
                ns_10["pure_matched_timing_only_correction_words"],
            ],
        }
        print(
            f"  {s:54s} | 621a={ns_621['words_requiring_correction']:2d}({ns_621['pure_matched_timing_only_correction_words']:2d}) "
            f"| 622={ns_622['words_requiring_correction']:2d}({ns_622['pure_matched_timing_only_correction_words']:2d}) "
            f"| p98={ns_98['words_requiring_correction']:2d}({ns_98['pure_matched_timing_only_correction_words']:2d}) "
            f"| p10A.1={ns_10['words_requiring_correction']:2d}({ns_10['pure_matched_timing_only_correction_words']:2d})",
            flush=True,
        )

    jam_4_audit = _audit_jamendo_4_historical_severe_words(
        {
            "ctrl_621a": ctrl621_proj,
            "p98_nested": p98_fixed_proj,
            "phase10a1": p10a1_inner_cal_proj,
        },
        clips_all,
    )
    print("\n=== Jamendo-20 4 Historical Severe Words Audit ===", flush=True)
    for row in jam_4_audit:
        a6 = row["arms"]["ctrl_621a"]
        a9 = row["arms"]["p98_nested"]
        a1 = row["arms"]["phase10a1"]
        print(
            f"  {row['song']} L{row['line_1idx']} {row['word']!r} truth={row['truth_span_s']} | "
            f"621a={a6['pred_span_s']} (sev={a6['is_severe_gt_1s']}) | "
            f"p98={a9['pred_span_s']} (sev={a9['is_severe_gt_1s']}) | "
            f"p10A.1={a1['pred_span_s']} (sev={a1['is_severe_gt_1s']})",
            flush=True,
        )

    mh10_full, svh10_full, ph10_full = p10_full_heads
    p10_int = arm_summaries["phase10a1_post_audit_de_clamped_ablation"]["int17_vs_621a"]
    p10_int_622 = arm_summaries["phase10a1_post_audit_de_clamped_ablation"]["int17_vs_622"]
    p10_jam = arm_summaries["phase10a1_post_audit_de_clamped_ablation"]["jam20_vs_621a"]
    p98_int = arm_summaries["p98_strictly_nested_refit"]["int17_vs_621a"]
    p98_jam = arm_summaries["p98_strictly_nested_refit"]["jam20_vs_621a"]
    c621_int = arm_summaries["ctrl_621a_strictly_nested"]["int17_vs_621a"]
    c621_jam = arm_summaries["ctrl_621a_strictly_nested"]["jam20_vs_621a"]

    bundle = FrozenPhase10MbrLatticeBundle(
        schema_version=1,
        model_id=str(all17_cfg["op_id"]),
        phase10_code_sha256=compute_phase10_mbr_lattice_code_sha256(),
        trained_song_count=len(int17),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        nested_upstream_loao13_verified=True,
        use_3bucket_inner_oof_crossfit=True,
        apply_stage94a_stop_bloom_prepass=True,
        abstain_to_621a=bool(all17_cfg["abstain_to_621a"]),
        mbr_mode=str(all17_cfg["mbr_mode"]),
        alpha_rel=0.50,
        alpha_span=float(all17_cfg["alpha_span"]),
        mbr_sharpness=float(all17_cfg["mbr_sharpness"]),
        tau_anchored=float(all17_cfg["tau_anchored"]),
        tau_anchor_free=float(all17_cfg["tau_anchor_free"]),
        tau_vocable_bonus=float(all17_cfg["tau_vocable_bonus"]),
        beta_sev_s=float(all17_cfg["beta_sev_s"]),
        beta_sev_e=float(all17_cfg["beta_sev_e"]),
        beta_miss_s=float(all17_cfg["beta_miss_s"]),
        beta_miss_e=float(all17_cfg["beta_miss_e"]),
        gamma_seam=float(all17_cfg["gamma_seam"]),
        beta_seam_harm=float(all17_cfg["beta_seam_harm"]),
        kappa_vo_gap=float(all17_cfg["kappa_vo_gap"]),
        deadzone_621a_ms=int(all17_cfg["deadzone_621a_ms"]),
        line_guard_thresh_anchored=float(all17_cfg.get("line_guard_thresh_anchored", 0.0)),
        line_guard_thresh_anchor_free=float(all17_cfg.get("line_guard_thresh_anchor_free", 0.0)),
        abs_start_head=mh10_full[0],
        abs_end_head=mh10_full[1],
        rel_start_head=mh10_full[2],
        rel_end_head=mh10_full[3],
        sev_start_head=svh10_full[0],
        sev_end_head=svh10_full[1],
        span_head=ph10_full[0],
        seam_head=ph10_full[1],
        oof_cv_summary={
            "post_outer_oof_audit_ablation": True,
            "requires_fresh_prospective_batch_21_plus": True,
            "internal17_words_requiring_correction": int(
                p10_int["total_words_requiring_correction"]
            ),
            "internal17_pure_matched_timing_errors": int(
                p10_int["pure_matched_timing_only_correction_words"]
            ),
            "internal17_zero_correction_songs": int(p10_int["zero_correction_songs"]),
            "internal17_matched_zero_timing_songs": int(
                p10_int["matched_zero_timing_correction_songs"]
            ),
            "jamendo20_words_requiring_correction": int(
                p10_jam["total_words_requiring_correction"]
            ),
            "all37_words_requiring_correction": int(
                arm_summaries["phase10a1_post_audit_de_clamped_ablation"]["all37_vs_621a"][
                    "total_words_requiring_correction"
                ]
            ),
        },
        post_outer_oof_audit_ablation=True,
        requires_fresh_prospective_batch_21_plus=True,
    )

    # Runtime `run_canonical_phase10_mbr_lattice` bit-exact parity assertion across ALL 20 Jamendo songs!
    for s_j in jam20:
        rt_res = run_canonical_phase10_mbr_lattice(
            default_up_37[s_j]["lines_82ab"],
            meta_37[s_j]["full_nano"],
            meta_37[s_j]["asr_doc"],
            default_up_37[s_j]["sel_wins"],
            meta_37[s_j]["prof"],
            bundle,
            lines_621a=default_up_37[s_j]["lines_621a"],
            lines_72ab=default_up_37[s_j]["lines_72ab"],
            cold_lines=meta_37[s_j]["cold"],
            anchored_lines=None,
            has_machine_anchors=False,
            lead_levels_db=meta_37[s_j]["lf_levels"],
            backing_levels_db=meta_37[s_j]["bk_levels"],
            stem_frame_s=float(meta_37[s_j]["lf_fs"]),
        )
        assert _lines_to_spans(rt_res.lines) == _lines_to_spans(p10a1_inner_cal_proj[s_j]), (
            f"Runtime parity mismatch on {s_j}!"
        )

    qualifies_for_phase10a1_freeze = (
        int(p10_int["total_words_requiring_correction"])
        < int(p98_int["total_words_requiring_correction"])
        and int(p10_int["total_words_requiring_correction"])
        < int(c621_int["total_words_requiring_correction"])
        and int(p10_jam["total_words_requiring_correction"])
        < int(p98_jam["total_words_requiring_correction"])
        and int(p10_jam["total_words_requiring_correction"])
        < int(c621_jam["total_words_requiring_correction"])
        and int(p10_int["severe_onsets_created"]) == 0
        and int(p10_int["severe_releases_created"]) == 0
        and int(p10_int_622["severe_onsets_created"]) == 0
        and int(p10_int_622["severe_releases_created"]) == 0
    )

    ledger = {
        "phase": "phase10a1_post_audit_de_clamped_ablation",
        "post_outer_oof_audit_ablation": True,
        "requires_fresh_prospective_batch_21_plus": True,
        "frozen": False,
        "phase10_code_sha256": bundle.phase10_code_sha256,
        "frozen_bundle_sha256": "unfrozen_read_only",
        "selected_all_int17_operating_point": all17_cfg["op_id"],
        "qualifies_for_phase10a1_freeze": qualifies_for_phase10a1_freeze,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "production_window_budget": up_state["window_budget"],
        "target_coverage_audit": {
            "internal17_exact_line_local_and_merged_targets": int_exact_p10,
            "internal17_total_matched_targets": int_all_p10,
        },
        "nested_upstream_int9_verification": up_state["nested_upstream_audit"],
        "selected_operating_point_by_fold": {
            k_f: cfg_f["op_id"] for k_f, cfg_f in selected_op_by_fold.items()
        },
        "inner_oof_grid_diagnostics_by_fold": inner_grid_by_fold,
        "per_song_internal17_comparison": per_song_table,
        "jamendo20_4_historical_severe_words_audit": jam_4_audit,
        "arms": arm_summaries,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    return (ledger, bundle)


def _finalize_ledger_and_optional_freeze(
    ledger: dict[str, Any],
    bundle: FrozenPhase10MbrLatticeBundle,
    *,
    write_ledger: bool,
    freeze_if_qualified: bool,
    require_freeze: bool,
) -> dict[str, Any]:
    bundle_path = WT_ROOT / "evals" / "models" / "phase10a1_mbr_lattice_frozen.json"
    out_dir = WT_ROOT / "evals" / "runs" / "phase10_mbr_lattice"
    ledger_path = out_dir / "phase10_ledger.json"
    readme_path = out_dir / "README.md"

    qualified = bool(ledger["qualifies_for_phase10a1_freeze"])
    b_sha = "unfrozen_read_only"
    frozen_flag = False

    if require_freeze and not qualified:
        raise RuntimeError(
            "Refusing to freeze Phase 10A.1 bundle: did not strictly beat both strictly-nested "
            "6.2.1A and refit 9.8 on BOTH Internal-17 and Jamendo-20 with 0+0 newly severe boundaries!"
        )

    if (freeze_if_qualified or require_freeze) and qualified:
        b_sha = bundle.save(bundle_path)
        loaded_b, loaded_sha = FrozenPhase10MbrLatticeBundle.load(bundle_path, verify_code_sha=True)
        assert b_sha == loaded_sha
        assert loaded_b.post_outer_oof_audit_ablation is True
        assert loaded_b.requires_fresh_prospective_batch_21_plus is True
        frozen_flag = True
        print(
            f"\nSaved & verified frozen Phase 10A.1 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )
    elif bundle_path.exists():
        _, b_sha = FrozenPhase10MbrLatticeBundle.load(bundle_path, verify_code_sha=True)
        frozen_flag = True
        print(
            f"\nRead-only mode: verified committed Phase 10A.1 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )
    else:
        print(
            f"\nPhase 10A.1 freeze gate qualified={qualified}; bundle left unfrozen ({b_sha}).",
            flush=True,
        )

    ledger["frozen"] = frozen_flag
    ledger["frozen_bundle_sha256"] = b_sha
    arm_summaries = ledger["arms"]

    if write_ledger or (freeze_if_qualified and qualified) or require_freeze:
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        c621 = arm_summaries["ctrl_621a_strictly_nested"]
        c622 = arm_summaries["ctrl_622_strictly_nested"]
        p98 = arm_summaries["p98_strictly_nested_refit"]
        p10a1 = arm_summaries["phase10a1_post_audit_de_clamped_ablation"]
        up_aud = ledger["nested_upstream_int9_verification"]
        e2e_aud = up_aud["end_to_end_phase10_decoded_perturbation_check"]
        dsco_aud = up_aud["dsco_stage54_skew_diagnostic"]
        readme_md = (
            "# Phase 10 / 10A.1 — Artist- & Inner-Bucket-Nested MBR Lattice Ledger\n\n"
            "- **Governance Tags:** `post_outer_oof_audit_ablation = true`, `requires_fresh_prospective_batch_21_plus = true`\n"
            f"- **Qualified for Phase 10A.1 Freeze:** `{qualified}` (`frozen = {frozen_flag}`, `bundle_sha256 = {b_sha}`)\n"
            f"- **All-17 Inner-OOF Selected Operating Point:** `{ledger['selected_all_int17_operating_point']}` (`mbr_mode={bundle.mbr_mode}`)\n"
            f"- **Transitive Code SHA-256 (`7` modules):** `{bundle.phase10_code_sha256}`\n"
            f"- **Stage 5.4 Upstream Regime:** `int9 \\ (ho_artist ∪ inner_val_bucket)` (`{up_aud['distinct_non_empty_e9_subsets_fitted']}` subsets, "
            f"*Dsco* `6.2.1A` `{dsco_aud['dsco_621a_errors_nested_int9_minus_sweet_trip']}` vs uniform-17 `{dsco_aud['dsco_621a_errors_uniform_int17_minus_sweet_trip']}`)\n"
            f"- **End-to-End `+1.210s` Decoded Timestamp Perturbation Audit:** `max_heldout_decoded_timestamp_diff_s = {e2e_aud['max_heldout_decoded_timestamp_diff_s']:.6f}s`, "
            f"`positive_non_nested_e2e_max_timestamp_diff_s = {e2e_aud['positive_non_nested_e2e_max_timestamp_diff_s']:.3f}s`\n\n"
            "## Side-by-Side Scoreboard\n\n"
            "| Arm | Internal-17 Words (Pure) | Int-17 `0`-Corr (`Total / Matched`) | Int-17 New Sev vs `6.2.1A` (`S+E`) | Jamendo-20 Words | Jam-20 New Sev vs `6.2.1A` (`S+E`) | All-37 Words |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
            f"| `ctrl_621a_strictly_nested` | `{c621['int17_vs_621a']['total_words_requiring_correction']}` (`{c621['int17_vs_621a']['pure_matched_timing_only_correction_words']}`) | "
            f"`{c621['int17_vs_621a']['zero_correction_songs']} / {c621['int17_vs_621a']['matched_zero_timing_correction_songs']}` | `0+0` | "
            f"`{c621['jam20_vs_621a']['total_words_requiring_correction']}` | `0+0` | `{c621['all37_vs_621a']['total_words_requiring_correction']}` |\n"
            f"| `ctrl_622_strictly_nested` | `{c622['int17_vs_621a']['total_words_requiring_correction']}` (`{c622['int17_vs_621a']['pure_matched_timing_only_correction_words']}`) | "
            f"`{c622['int17_vs_621a']['zero_correction_songs']} / {c622['int17_vs_621a']['matched_zero_timing_correction_songs']}` | "
            f"`{c622['int17_vs_621a']['severe_onsets_created']}+{c622['int17_vs_621a']['severe_releases_created']}` | "
            f"`{c622['jam20_vs_621a']['total_words_requiring_correction']}` | "
            f"`{c622['jam20_vs_621a']['severe_onsets_created']}+{c622['jam20_vs_621a']['severe_releases_created']}` | `{c622['all37_vs_621a']['total_words_requiring_correction']}` |\n"
            f"| `p98_strictly_nested_refit` | `{p98['int17_vs_621a']['total_words_requiring_correction']}` (`{p98['int17_vs_621a']['pure_matched_timing_only_correction_words']}`) | "
            f"`{p98['int17_vs_621a']['zero_correction_songs']} / {p98['int17_vs_621a']['matched_zero_timing_correction_songs']}` | "
            f"`{p98['int17_vs_621a']['severe_onsets_created']}+{p98['int17_vs_621a']['severe_releases_created']}` | "
            f"`{p98['jam20_vs_621a']['total_words_requiring_correction']}` | "
            f"`{p98['jam20_vs_621a']['severe_onsets_created']}+{p98['jam20_vs_621a']['severe_releases_created']}` | `{p98['all37_vs_621a']['total_words_requiring_correction']}` |\n"
            "| `phase10a_clamped_historical` *(pre-audit uniform-17)* | `618` (`402`) | `0 / 0` | `0+2` | `971` | `1+1` | `1589` |\n"
            f"| **`phase10a1_post_audit_de_clamped_ablation`** | **`{p10a1['int17_vs_621a']['total_words_requiring_correction']}` (`{p10a1['int17_vs_621a']['pure_matched_timing_only_correction_words']}`)** | "
            f"**`{p10a1['int17_vs_621a']['zero_correction_songs']} / {p10a1['int17_vs_621a']['matched_zero_timing_correction_songs']}`** | "
            f"**`{p10a1['int17_vs_621a']['severe_onsets_created']}+{p10a1['int17_vs_621a']['severe_releases_created']}`** | "
            f"**`{p10a1['jam20_vs_621a']['total_words_requiring_correction']}`** | "
            f"**`{p10a1['jam20_vs_621a']['severe_onsets_created']}+{p10a1['jam20_vs_621a']['severe_releases_created']}`** | **`{p10a1['all37_vs_621a']['total_words_requiring_correction']}`** |\n"
        )
        readme_path.write_text(readme_md, encoding="utf-8")
        print(f"Wrote authoritative Phase 10 / 10A.1 ledger -> {ledger_path}", flush=True)
    elif ledger_path.exists():
        committed = json.loads(ledger_path.read_text("utf-8"))
        for k_chk in ("int17_vs_621a", "jam20_vs_621a", "all37_vs_621a"):
            got = arm_summaries["phase10a1_post_audit_de_clamped_ablation"][k_chk][
                "total_words_requiring_correction"
            ]
            exp = committed["arms"]["phase10a1_post_audit_de_clamped_ablation"][k_chk][
                "total_words_requiring_correction"
            ]
            assert got == exp, f"Read-only reproduction mismatch on {k_chk}: {got} != {exp}"
        print(f"Read-only reproduction verified bit-exact against {ledger_path}", flush=True)

    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-ledger",
        action="store_true",
        help="Write authoritative Phase 10 / 10A.1 JSON ledger & README after ReadOnlyBenchmarkGuard exits.",
    )
    parser.add_argument(
        "--freeze-if-qualified",
        action="store_true",
        help="Freeze evals/models/phase10a1_mbr_lattice_frozen.json ONLY IF Phase 10A.1 beats nested 6.2.1A and 9.8 on BOTH Internal-17 & Jamendo-20 with 0+0 newly severe Int-17 boundaries.",
    )
    parser.add_argument(
        "--freeze-phase10a1",
        action="store_true",
        help="Require qualification and write evals/models/phase10a1_mbr_lattice_frozen.json (raises if unqualified).",
    )
    parser.add_argument(
        "--scratch-json",
        type=Path,
        default=None,
        help="Optional external scratch path written AFTER ReadOnlyBenchmarkGuard exits.",
    )
    args = parser.parse_args()
    with ReadOnlyBenchmarkGuard(WT_ROOT):
        ledger, bundle = run_benchmark()
    res = _finalize_ledger_and_optional_freeze(
        ledger,
        bundle,
        write_ledger=bool(args.write_ledger),
        freeze_if_qualified=bool(args.freeze_if_qualified),
        require_freeze=bool(args.freeze_phase10a1),
    )
    if args.scratch_json is not None:
        args.scratch_json.parent.mkdir(parents=True, exist_ok=True)
        args.scratch_json.write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
