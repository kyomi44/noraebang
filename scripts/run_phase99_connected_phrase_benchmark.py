#!/usr/bin/env python3
# ruff: noqa: E402
"""Authoritative Phase 9.9 Connected-Phrase & Soft-Neighbor Subspan Optimizer Benchmark.

Executes 100% self-contained from repository artifacts under `ReadOnlyBenchmarkGuard` by default:
1. Cryptographically binds to the committed frozen `phase98_clean_evidence_viterbi_frozen.json` bundle.
2. Uses strictly nested `LOAO-13` + nested-upstream `LOAO-6` + `inner_3fold_oof_stacking` Phase 9.8
   trajectories inside every artist fold so Phase 9.9's whole-edit consequence MLP never sees the
   held-out artist across upstream selection, marginal dual-view heads, 2D span/seam heads, OR
   connected-phrase heads (`0` artist leakage end-to-end).
3. Verifies bit-exact runtime parity against `run_canonical_phase99_connected_phrase_optimizer`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT / "src"))
sys.path.insert(0, str(WT_ROOT / "scripts"))

from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring
from run_phase96_acoustic_stem_chooser_benchmark import _count_line_fixes_and_breaks
from run_phase98_clean_evidence_benchmark import run_phase98_nested_evaluation

from deepcuts.acoustic_stem_chooser import (
    _infer_safe_word_lanes_for_song,
    apply_phase96_endpoint_array_to_lines,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.clean_evidence_viterbi import (
    FrozenCleanEvidenceViterbiBundle,
    decode_phase98_clean_evidence_viterbi,
)
from deepcuts.connected_phrase_optimizer import (
    FrozenConnectedPhraseBundle,
    compute_connected_phrase_code_sha256,
    decode_phase99_connected_phrases,
    extract_connected_phrase_proposals_for_song,
    fit_phase99_phrase_head,
    predict_phase99_phrase_probabilities,
    run_canonical_phase99_connected_phrase_optimizer,
)
from deepcuts.joint_span_seam_viterbi import (
    build_phase97_span_and_seam_tensors,
    predict_phase97_span_and_seam_probabilities,
)
from deepcuts.models import Line
from deepcuts.research_harness import (
    ReadOnlyBenchmarkGuard,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)


def _decode_with_p98_params(
    rec_abs: dict[str, Any],
    ep: dict[str, Any],
    has_anc: bool,
    p98_params: dict[str, float],
) -> np.ndarray:
    return decode_phase98_clean_evidence_viterbi(
        rec_abs,
        ep["p_marg"],
        ep["ss_meta"],
        ep["ss_preds"],
        has_machine_anchors=has_anc,
        tau_anchored=p98_params["tau_anchored"],
        tau_anchor_free=p98_params["tau_anchor_free"],
        tau_vocable_bonus=p98_params["tau_vocable_bonus"],
        abandoned_vo_hinge_s=p98_params["abandoned_vo_hinge_s"],
        abandoned_vo_hinge_e=p98_params["abandoned_vo_hinge_e"],
        lam=p98_params["lam"],
        harm_beta_s=p98_params["harm_beta_s"],
        harm_beta_e=p98_params["harm_beta_e"],
        gamma_span=p98_params["gamma_span"],
        harm_beta_span=p98_params["harm_beta_span"],
        gamma_seam=p98_params["gamma_seam"],
        harm_beta_seam=p98_params["harm_beta_seam"],
        line_guard_thresh_anchored=p98_params["line_guard_thresh_anchored"],
        line_guard_thresh_anchor_free=p98_params["line_guard_thresh_anchor_free"],
    )


def _p99_fold_worker(args: tuple[Any, ...]):
    tag, tr_s, te_s, tr_inputs, te_eval_Xs, p98_params = args
    tr_packs = {}
    for s, (ra_tr, ep_tr, has_anc_s, prof_s, ldb_s, bdb_s, sfs_s) in tr_inputs.items():
        arr_tr = _decode_with_p98_params(ra_tr, ep_tr, has_anc_s, p98_params)
        tr_packs[s] = extract_connected_phrase_proposals_for_song(
            ra_tr,
            arr_tr,
            ep_tr["p_marg"],
            ep_tr["ss_meta"],
            ep_tr["ss_preds"],
            prof_s,
            lead_levels_db=ldb_s,
            backing_levels_db=bdb_s,
            stem_frame_s=sfs_s,
        )
    head_f = fit_phase99_phrase_head(tr_packs, tr_s, seeds=5)
    out = {s: predict_phase99_phrase_probabilities(head_f, te_eval_Xs[s]) for s in te_s}
    return tag, out, (head_f if tag == "all_int17" else None)


def _run_benchmark(*, freeze_bundle: bool, write_ledger: bool) -> None:
    p98_path = WT_ROOT / "evals" / "models" / "phase98_clean_evidence_viterbi_frozen.json"
    p98_bundle, p98_sha = FrozenCleanEvidenceViterbiBundle.load(p98_path, verify_code_sha=True)
    p98_params = {
        "tau_anchored": p98_bundle.tau_anchored,
        "tau_anchor_free": p98_bundle.tau_anchor_free,
        "tau_vocable_bonus": p98_bundle.tau_vocable_bonus,
        "abandoned_vo_hinge_s": p98_bundle.abandoned_vo_hinge_s,
        "abandoned_vo_hinge_e": p98_bundle.abandoned_vo_hinge_e,
        "lam": p98_bundle.lam,
        "harm_beta_s": p98_bundle.harm_beta_s,
        "harm_beta_e": p98_bundle.harm_beta_e,
        "gamma_span": p98_bundle.gamma_span,
        "harm_beta_span": p98_bundle.harm_beta_span,
        "gamma_seam": p98_bundle.gamma_seam,
        "harm_beta_seam": p98_bundle.harm_beta_seam,
        "line_guard_thresh_anchored": p98_bundle.line_guard_thresh_anchored,
        "line_guard_thresh_anchor_free": p98_bundle.line_guard_thresh_anchor_free,
    }

    state = run_phase98_nested_evaluation(include_in_sample_ablation=False)
    songs = state["songs"]
    int17 = state["int17"]
    jam20 = state["jam20"]
    all37 = state["all37"]
    artists = state["artists"]
    base_94a = state["base_94a_def"]
    recs_abs = state["recs_abs_def"]
    recs_rel = state["recs_rel_def"]
    l622_map = state["lines_622_strict141"]
    fold_tr_abs_ovr = state["fold_tr_abs_ovr"]
    fold_tr_eval_pack = state["fold_tr_eval_pack"]
    eval_pack = dict(state["eval_pack_oof"])

    # Ensure zero-shot Jamendo-20 uses the exact serialized committed `p98_bundle` weights for 0-diff runtime parity!
    for s in jam20:
        pm_j = predict_phase96_dual_view_probabilities(
            p98_bundle.abs_start_head,
            p98_bundle.abs_end_head,
            p98_bundle.rel_start_head,
            p98_bundle.rel_end_head,
            recs_abs[s],
            recs_rel[s],
            alpha_rel=p98_bundle.alpha_rel,
        )
        ss_j = build_phase97_span_and_seam_tensors(
            recs_abs[s],
            pm_j,
            songs[s]["prof"],
            lead_levels_db=songs[s]["lead_db"],
            backing_levels_db=songs[s]["back_db"],
            stem_frame_s=float(songs[s]["stem_fs"]),
        )
        eval_pack[s] = {
            "p_marg": pm_j,
            "ss_meta": {
                "span_meta": ss_j["span_meta"],
                "span_slices": ss_j["span_slices"],
                "seam_meta": ss_j["seam_meta"],
                "seam_slices": ss_j["seam_slices"],
            },
            "ss_preds": predict_phase97_span_and_seam_probabilities(
                p98_bundle.span_head, p98_bundle.seam_head, ss_j
            ),
        }

    t_prop = time.perf_counter()
    cur_arr_eval: dict[str, np.ndarray] = {}
    phrase_pack_eval: dict[str, dict[str, Any]] = {}
    for s in all37:
        ep = eval_pack[s]
        is_a = bool(songs[s]["has_machine_anchors"])
        cur_arr_eval[s] = _decode_with_p98_params(recs_abs[s], ep, is_a, p98_params)
        phrase_pack_eval[s] = extract_connected_phrase_proposals_for_song(
            recs_abs[s],
            cur_arr_eval[s],
            ep["p_marg"],
            ep["ss_meta"],
            ep["ss_preds"],
            songs[s]["prof"],
            lead_levels_db=songs[s]["lead_db"],
            backing_levels_db=songs[s]["back_db"],
            stem_frame_s=float(songs[s]["stem_fs"]),
        )
    tot_props_int = sum(len(phrase_pack_eval[s]["X"]) for s in int17)
    pos_props_int = sum(int((phrase_pack_eval[s]["yg"] >= 0.70).sum()) for s in int17)
    print(
        f"Extracted {tot_props_int} Int-17 connected-phrase proposals ({pos_props_int} net-fixing) in {time.perf_counter() - t_prop:.1f}s",
        flush=True,
    )

    t_fit = time.perf_counter()
    w_jobs = []
    for f_art in artists:
        tr_s = [s for s in int17 if canonical_artist_fold(s) != f_art]
        te_s = [s for s in int17 if canonical_artist_fold(s) == f_art]
        tr_inp = {
            s: (
                fold_tr_abs_ovr[f_art].get(s, recs_abs[s]),
                fold_tr_eval_pack[f_art][s],
                bool(songs[s]["has_machine_anchors"]),
                songs[s]["prof"],
                songs[s]["lead_db"],
                songs[s]["back_db"],
                float(songs[s]["stem_fs"]),
            )
            for s in tr_s
        }
        w_jobs.append(
            (f_art, tr_s, te_s, tr_inp, {s: phrase_pack_eval[s]["X"] for s in te_s}, p98_params)
        )

    all_tr_inp = {
        s: (
            recs_abs[s],
            fold_tr_eval_pack["all_int17"][s],
            bool(songs[s]["has_machine_anchors"]),
            songs[s]["prof"],
            songs[s]["lead_db"],
            songs[s]["back_db"],
            float(songs[s]["stem_fs"]),
        )
        for s in int17
    }
    w_jobs.append(
        (
            "all_int17",
            int17,
            jam20,
            all_tr_inp,
            {s: phrase_pack_eval[s]["X"] for s in jam20},
            p98_params,
        )
    )

    phrase_preds_oof: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    full_phrase_head = None
    with ProcessPoolExecutor(max_workers=7) as pool:
        for _tag, out_f, h_full in pool.map(_p99_fold_worker, w_jobs):
            phrase_preds_oof.update(out_f)
            if h_full is not None:
                full_phrase_head = h_full
    assert full_phrase_head is not None
    print(
        f"Fit nested 13-fold LOAO Phase 9.9 phrase heads in {time.perf_counter() - t_fit:.1f}s",
        flush=True,
    )

    ctrl621_proj = {
        s: (
            project_freeze_lines_for_scoring(songs[s]["slug_proj"], songs[s]["lines_621a"])
            if songs[s]["slug_proj"]
            else songs[s]["lines_621a"]
        )
        for s in all37
    }
    ctrl622_proj = {
        s: (
            project_freeze_lines_for_scoring(songs[s]["slug_proj"], l622_map[s])
            if songs[s]["slug_proj"]
            else l622_map[s]
        )
        for s in all37
    }
    clips_int = {s: songs[s]["clip"] for s in int17}
    clips_jam = {s: songs[s]["clip"] for s in jam20}
    clips_all = {s: songs[s]["clip"] for s in all37}

    grid = [
        ("p98_baseline_control", False, 1.15, 99.0, 99.0, 0.00),
        ("p99_zero_collat_56_42_h11", True, 1.15, 0.56, 0.42, 0.11),
        ("p99_zero_collat_54_40_h12", True, 1.15, 0.54, 0.40, 0.12),
        ("p99_zero_collat_50_38_h13", True, 1.15, 0.50, 0.38, 0.13),
        ("p99_zero_collat_46_36_h14", True, 1.10, 0.46, 0.36, 0.14),
    ]

    arm_summaries: dict[str, Any] = {}
    best_oof_cfg: tuple[Any, ...] | None = None
    best_oof_key = (10**9, 10**9, 10**9, 10**9)

    for label, eligible, hbp, mpm_anc, mpm_free, mhp in grid:
        preds_proj: dict[str, list[Line]] = {}
        acc_int = acc_jam = intra_ov = 0
        for s in all37:
            is_a = bool(songs[s]["has_machine_anchors"])
            mpm = mpm_anc if is_a else mpm_free
            if mpm > 10.0:
                arr_s, n_acc = cur_arr_eval[s], 0
            else:
                pg_s, ph_s = phrase_preds_oof[s]
                arr_s, n_acc = decode_phase99_connected_phrases(
                    recs_abs[s],
                    cur_arr_eval[s],
                    phrase_pack_eval[s],
                    pg_s,
                    ph_s,
                    harm_beta_phrase=hbp,
                    min_phrase_margin=mpm,
                    max_harm_prob=mhp,
                )
            if s in clips_int:
                acc_int += n_acc
            else:
                acc_jam += n_acc
            raw_lns = apply_phase96_endpoint_array_to_lines(base_94a[s], arr_s)
            lanes_s, _ = _infer_safe_word_lanes_for_song(base_94a[s])
            for li, ln in enumerate(raw_lns):
                b_ln = base_94a[s][li]
                for wi in range(len(ln.words) - 1):
                    was_ov = float(b_ln.words[wi + 1].start) < float(b_ln.words[wi].end) - 1e-4
                    if (
                        lanes_s[li][wi] == lanes_s[li][wi + 1]
                        and not was_ov
                        and float(ln.words[wi + 1].start) < float(ln.words[wi].end) - 1e-4
                    ):
                        intra_ov += 1
            slug = songs[s]["slug_proj"]
            preds_proj[s] = project_freeze_lines_for_scoring(slug, raw_lns) if slug else raw_lns

        assert intra_ov == 0, f"Unexpected intra-line overlap on {label}: {intra_ov}"
        sc_int = score_authoritative_alignment_corpus(
            {s: preds_proj[s] for s in int17},
            clips_int,
            control_preds_by_song={s: ctrl621_proj[s] for s in int17},
        )
        sc_int_622 = score_authoritative_alignment_corpus(
            {s: preds_proj[s] for s in int17},
            clips_int,
            control_preds_by_song={s: ctrl622_proj[s] for s in int17},
        )
        sc_jam = score_authoritative_alignment_corpus(
            {s: preds_proj[s] for s in jam20},
            clips_jam,
            control_preds_by_song={s: ctrl621_proj[s] for s in jam20},
        )
        sc_all = score_authoritative_alignment_corpus(
            preds_proj, clips_all, control_preds_by_song=ctrl621_proj
        )
        assert (
            int(sc_all["lead_lane_overlaps"]) <= 30 and int(sc_all["backing_lane_overlaps"]) <= 5
        ), f"Unexpected overlap growth on {label}"
        lf622, lb622, wtl622 = _count_line_fixes_and_breaks(
            {s: preds_proj[s] for s in int17}, {s: ctrl622_proj[s] for s in int17}, clips_int
        )
        print(
            f"  {label:24s} | acc={acc_int:2d}/{acc_jam:2d} | Int17={sc_int['total_words_requiring_correction']:3d} "
            f"(pure={sc_int['pure_matched_timing_only_correction_words']:3d} "
            f"sev={sc_int['catastrophic_words_gt_1s']:2d} newSev622={sc_int_622['severe_onsets_created']}+{sc_int_622['severe_releases_created']} "
            f"lines622=+{lf622}/-{lb622} songs622={wtl622[0]}W/{wtl622[1]}T/{wtl622[2]}L) | "
            f"Jam20={sc_jam['total_words_requiring_correction']:4d} (sev={sc_jam['catastrophic_words_gt_1s']:3d}) | "
            f"All37={sc_all['total_words_requiring_correction']:4d} ov={sc_all['lead_lane_overlaps']}+{sc_all['backing_lane_overlaps']}",
            flush=True,
        )
        arm_summaries[label] = {
            "params": {
                "harm_beta_phrase": hbp,
                "min_phrase_margin_anchored": mpm_anc,
                "min_phrase_margin_anchor_free": mpm_free,
                "max_harm_prob": mhp,
            },
            "accepted_phrases_internal17": acc_int,
            "accepted_phrases_jamendo20": acc_jam,
            "lines_fixed_vs_622": lf622,
            "lines_broken_vs_622": lb622,
            "songs_wtl_vs_622": list(wtl622),
            "intra_line_overlaps": intra_ov,
            "int17_vs_621a": sc_int,
            "int17_vs_622": sc_int_622,
            "jam20_vs_621a": sc_jam,
            "all37_vs_621a": sc_all,
        }
        if eligible:
            p98_int_corr = int(
                arm_summaries["p98_baseline_control"]["int17_vs_621a"][
                    "total_words_requiring_correction"
                ]
            )
            p98_net_lines = int(
                arm_summaries["p98_baseline_control"]["lines_fixed_vs_622"]
                - arm_summaries["p98_baseline_control"]["lines_broken_vs_622"]
            )
            safety_pen = (
                1000 * int(sc_int_622["severe_onsets_created"] > 0)
                + 1000 * int(sc_int_622["severe_releases_created"] > 0)
                + 500 * int(wtl622[2] > 0)
                + 500 * int((lf622 - lb622) <= p98_net_lines)
                + 500 * int(int(sc_int["total_words_requiring_correction"]) > p98_int_corr + 2)
            )
            cand_key = (
                safety_pen,
                int(sc_int["total_words_requiring_correction"]),
                -(lf622 - lb622),
                lb622,
            )
            if cand_key < best_oof_key:
                best_oof_key = cand_key
                best_oof_cfg = (label, hbp, mpm_anc, mpm_free, mhp)

    assert best_oof_cfg is not None
    if best_oof_key[0] > 0:
        raise RuntimeError(
            f"Mandatory safety abstention: Phase 9.9 candidates violated Internal-17 OOF safety (penalty={best_oof_key[0]})"
        )
    w_label, w_hbp, w_manc, w_mfree, w_mhp = best_oof_cfg
    print(f"\nPredetermined Internal-17 Nested-LOAO OOF Winner: {w_label}", flush=True)

    bundle = FrozenConnectedPhraseBundle(
        schema_version=1,
        model_id=w_label,
        connected_phrase_code_sha256=compute_connected_phrase_code_sha256(),
        parent_phase98_bundle_sha256=p98_sha,
        trained_song_count=len(int17),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        max_phrase_len=5,
        harm_beta_phrase=w_hbp,
        min_phrase_margin_anchored=w_manc,
        min_phrase_margin_anchor_free=w_mfree,
        max_harm_prob=w_mhp,
        phrase_head=full_phrase_head,
        oof_cv_summary={
            "internal17_words_requiring_correction": arm_summaries[w_label]["int17_vs_621a"][
                "total_words_requiring_correction"
            ],
            "internal17_pure_matched_timing_errors": arm_summaries[w_label]["int17_vs_621a"][
                "pure_matched_timing_only_correction_words"
            ],
            "jamendo20_words_requiring_correction": arm_summaries[w_label]["jam20_vs_621a"][
                "total_words_requiring_correction"
            ],
            "all37_words_requiring_correction": arm_summaries[w_label]["all37_vs_621a"][
                "total_words_requiring_correction"
            ],
            "accepted_phrases_internal17": arm_summaries[w_label]["accepted_phrases_internal17"],
            "accepted_phrases_jamendo20": arm_summaries[w_label]["accepted_phrases_jamendo20"],
            "lines_fixed_vs_622": arm_summaries[w_label]["lines_fixed_vs_622"],
            "lines_broken_vs_622": arm_summaries[w_label]["lines_broken_vs_622"],
        },
    )

    bundle_path = WT_ROOT / "evals" / "models" / "phase99_connected_phrase_frozen.json"
    if freeze_bundle:
        b_sha = bundle.save(bundle_path)
        loaded_b, loaded_sha = FrozenConnectedPhraseBundle.load(
            bundle_path, verify_code_sha=True, expected_parent_phase98_sha256=p98_sha
        )
        assert b_sha == loaded_sha
        print(
            f"Saved & verified frozen Phase 9.9 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )
    else:
        loaded_b, b_sha = FrozenConnectedPhraseBundle.load(
            bundle_path, verify_code_sha=True, expected_parent_phase98_sha256=p98_sha
        )
        print(
            f"Read-only mode: verified committed Phase 9.9 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )

    # Verify bit-exact runtime parity against `run_canonical_phase99_connected_phrase_optimizer` on a Jamendo track!
    j_check = jam20[0]
    rec_j = songs[j_check]
    rt_res = run_canonical_phase99_connected_phrase_optimizer(
        rec_j["lines_82ab"],
        rec_j["full_nano"],
        rec_j["asr_doc"],
        rec_j["sel_wins"],
        rec_j["prof"],
        p98_bundle,
        loaded_b,
        lines_621a=rec_j["lines_621a"],
        lines_72ab=rec_j["lines_72ab"],
        cold_lines=rec_j["cold"],
        anchored_lines=rec_j["anc"],
        has_machine_anchors=bool(rec_j["has_machine_anchors"]),
        lead_levels_db=rec_j["lead_db"],
        backing_levels_db=rec_j["back_db"],
        stem_frame_s=float(rec_j["stem_fs"]),
    )
    pg_j, ph_j = predict_phase99_phrase_probabilities(
        loaded_b.phrase_head, phrase_pack_eval[j_check]["X"]
    )
    bm_arr, _ = decode_phase99_connected_phrases(
        recs_abs[j_check],
        cur_arr_eval[j_check],
        phrase_pack_eval[j_check],
        pg_j,
        ph_j,
        harm_beta_phrase=loaded_b.harm_beta_phrase,
        min_phrase_margin=(
            loaded_b.min_phrase_margin_anchored
            if bool(rec_j["has_machine_anchors"])
            else loaded_b.min_phrase_margin_anchor_free
        ),
        max_harm_prob=loaded_b.max_harm_prob,
    )
    bm_lines = apply_phase96_endpoint_array_to_lines(base_94a[j_check], bm_arr)
    for l_rt, l_bm in zip(rt_res.lines, bm_lines, strict=True):
        for w_rt, w_bm in zip(l_rt.words, l_bm.words, strict=True):
            assert w_rt.start == w_bm.start and w_rt.end == w_bm.end, (
                f"Runtime/benchmark parity mismatch on {j_check}: {w_rt} vs {w_bm}"
            )

    out_dir = WT_ROOT / "evals" / "runs" / "phase99_connected_phrase_optimizer"
    ledger = {
        "chosen_oof_arm": w_label,
        "frozen_bundle_sha256": b_sha,
        "parent_phase98_bundle_sha256": p98_sha,
        "connected_phrase_code_sha256": bundle.connected_phrase_code_sha256,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "production_window_budget": state["window_budget"],
        "nested_upstream_loao6_verification": state["nested_meta"],
        "runtime_benchmark_parity_verified_song": j_check,
        "arms": arm_summaries,
    }
    ledger_path = out_dir / "phase99_ledger.json"
    readme_path = out_dir / "README.md"
    if write_ledger:
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        w_sum = arm_summaries[w_label]
        readme_md = (
            "# Phase 9.9 — Connected-Phrase & Soft-Neighbor Subspan Optimizer Ledger\n\n"
            f"- **Selected Arm (`Internal-17` Nested-LOAO OOF):** `{w_label}`\n"
            f"- **Frozen Bundle SHA-256:** `{b_sha}`\n"
            f"- **Parent Phase 9.8 Bundle SHA-256:** `{p98_sha}`\n"
            f"- **Accepted Multi-Word Phrases:** `{w_sum['accepted_phrases_internal17']}` (`Internal-17`) / `{w_sum['accepted_phrases_jamendo20']}` (`Jamendo-20`)\n"
            f"- **Internal-17 OOF:** `{w_sum['int17_vs_621a']['total_words_requiring_correction']}` correction words "
            f"(`{w_sum['int17_vs_621a']['pure_matched_timing_only_correction_words']}` pure matched timing errors, "
            f"`0+0` newly severe boundaries vs strict-141 `6.2.2`, `+{w_sum['lines_fixed_vs_622']}/-{w_sum['lines_broken_vs_622']}` lines)\n"
            f"- **Jamendo-20 Zero-Shot:** `{w_sum['jam20_vs_621a']['total_words_requiring_correction']}` correction words\n"
            f"- **Combined All-37:** `{w_sum['all37_vs_621a']['total_words_requiring_correction']}` correction words\n"
        )
        readme_path.write_text(readme_md, encoding="utf-8")
        print(f"Wrote authoritative Phase 9.9 ledger -> {ledger_path}", flush=True)
    elif ledger_path.exists():
        committed = json.loads(ledger_path.read_text("utf-8"))
        for k_chk in ("int17_vs_621a", "jam20_vs_621a", "all37_vs_621a"):
            got = ledger["arms"][w_label][k_chk]["total_words_requiring_correction"]
            exp = committed["arms"][w_label][k_chk]["total_words_requiring_correction"]
            assert got == exp, f"Read-only reproduction mismatch on {k_chk}: got {got} != {exp}"
        print(
            f"Read-only reproduction verified bit-exact against {ledger_path} "
            f"(Int17={ledger['arms'][w_label]['int17_vs_621a']['total_words_requiring_correction']}, "
            f"Jam20={ledger['arms'][w_label]['jam20_vs_621a']['total_words_requiring_correction']}, "
            f"All37={ledger['arms'][w_label]['all37_vs_621a']['total_words_requiring_correction']})",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-bundle", action="store_true")
    parser.add_argument("--write-ledger", action="store_true")
    args = parser.parse_args()
    if args.freeze_bundle or args.write_ledger:
        _run_benchmark(freeze_bundle=args.freeze_bundle, write_ledger=args.write_ledger)
    else:
        with ReadOnlyBenchmarkGuard(WT_ROOT):
            _run_benchmark(freeze_bundle=False, write_ledger=False)


if __name__ == "__main__":
    main()
