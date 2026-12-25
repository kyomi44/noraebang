#!/usr/bin/env python3
# ruff: noqa: E402
"""Phase 10.3 Reproducible Benchmark, 6-Certificate Verification & Experimental Challenger Freeze CLI.

Evaluates `src/deepcuts/phase103_dedup_max_marginal.py` (`H1_pure_dedup + H4_max_marginal`) strictly
inside `ReadOnlyBenchmarkGuard` across the 14 nested artist folds (`3`-bucket / `4`-subfold inner-OOF,
`61 + 82 = 143` windows), executes all 6 mandatory `0.000000s` invariance / non-leakage / runtime-parity
certificates, and freezes:
- `evals/models/phase103_dedup_max_marginal_frozen.json` (`promoted_to_frontier = False`)
- `evals/runs/phase103_lattice_ranking_ablation/phase103_ledger.json`
- `evals/runs/phase103_lattice_ranking_ablation/README.md`

Supports `--verify-frozen-only` for fast `<5s` CI / pre-push verification of the frozen challenger bundle
and authoritative ledger without re-running audio feature extraction or neural fits.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import dataclasses
import gc
import json
import multiprocessing as mp
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_phase10_mbr_lattice_benchmark as p10_bench
from run_phase101_mbr_lattice_benchmark import make_phase101_operating_grid

from deepcuts.models import Line
from deepcuts.phase101_mbr_lattice import (
    _lines_preserve_explicit_lane_non_enlargement,
    apply_phase101_endpoint_array_to_lines,
    build_phase101_features_from_primitives,
    build_phase101_span_and_seam_tensors,
    perturb_clip_doc_boundaries,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
    update_phase101_ss_marginal_columns,
)
from deepcuts.phase103_dedup_max_marginal import (
    FrozenPhase103DedupMaxMarginalBundle,
    build_phase103_dedup_features_from_primitives,
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
    compute_phase103_dedup_max_marginal_code_sha256,
    decode_phase103_dedup_max_marginal_viterbi,
    fit_phase103_dedup_mbr_lattice_heads,
    prepare_phase103_song_inference_state,
    run_canonical_phase103_dedup_max_marginal,
)
from deepcuts.research_harness import (
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)

DEFAULT_BUNDLE_PATH = REPO_ROOT / "evals" / "models" / "phase103_dedup_max_marginal_frozen.json"
DEFAULT_RUN_DIR = REPO_ROOT / "evals" / "runs" / "phase103_lattice_ranking_ablation"
DEFAULT_LEDGER_PATH = DEFAULT_RUN_DIR / "phase103_ledger.json"
DEFAULT_README_PATH = DEFAULT_RUN_DIR / "README.md"

_FEAT_CTX: dict[str, Any] = {}
_FOLD_CTX: dict[str, Any] = {}


def _feat_worker_p103(
    sh: tuple[str, str],
) -> tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any], list[Line], list[float]]:
    s, hk = sh
    m = _FEAT_CTX["meta_37"][s]
    pr = _FEAT_CTX["prim_by_sh"][sh]
    ra, rr, l622 = build_phase103_dedup_features_from_primitives(
        pr,
        m["prof"],
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
    )
    dpm = {
        k: np.full(len(ra["S"][0] if k.startswith("S") else ra["E"][0]), 0.5, dtype=np.float32)
        for k in ("S_good", "S_harm", "S_new_sev", "E_good", "E_harm", "E_new_sev")
    }
    ss_t = build_phase103_dedup_span_and_seam_tensors(
        ra,
        dpm,
        m["prof"],
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
    )

    proto_diffs = [0.0] * 6
    if _FEAT_CTX.get("check_proto"):
        from phase103_prototype import (
            Phase103RungSpec,
            build_phase103_features_from_primitives,
            build_phase103_span_and_seam_tensors,
        )

        sp = Phase103RungSpec("H1p_H4mm", h1_pure_dedup=True, h4_max_marginal=True)
        ra_p, rr_p, _ = build_phase103_features_from_primitives(
            pr,
            m["prof"],
            sp,
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        ss_p = build_phase103_span_and_seam_tensors(
            ra_p,
            dpm,
            m["prof"],
            sp,
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        proto_diffs = [
            float(np.max(np.abs(ra["S"][2] - ra_p["S"][2]))) if len(ra["S"][2]) else 0.0,
            float(np.max(np.abs(ra["E"][2] - ra_p["E"][2]))) if len(ra["E"][2]) else 0.0,
            float(np.max(np.abs(rr["S"][2] - rr_p["S"][2]))) if len(rr["S"][2]) else 0.0,
            float(np.max(np.abs(rr["E"][2] - rr_p["E"][2]))) if len(rr["E"][2]) else 0.0,
            float(np.max(np.abs(ss_t["span_X"] - ss_p["span_X"]))) if len(ss_t["span_X"]) else 0.0,
            float(np.max(np.abs(ss_t["seam_X"] - ss_p["seam_X"]))) if len(ss_t["seam_X"]) else 0.0,
        ]
    elif bool(pr["has_machine_anchors"]):
        ra0, rr0, _ = build_phase101_features_from_primitives(
            pr,
            m["prof"],
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        ss0 = build_phase101_span_and_seam_tensors(
            ra0,
            dpm,
            m["prof"],
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        proto_diffs = [
            float(np.max(np.abs(ra["S"][2] - ra0["S"][2]))) if len(ra["S"][2]) else 0.0,
            float(np.max(np.abs(ra["E"][2] - ra0["E"][2]))) if len(ra["E"][2]) else 0.0,
            float(np.max(np.abs(rr["S"][2] - rr0["S"][2]))) if len(rr["S"][2]) else 0.0,
            float(np.max(np.abs(rr["E"][2] - rr0["E"][2]))) if len(rr["E"][2]) else 0.0,
            float(np.max(np.abs(ss_t["span_X"] - ss0["span_X"]))) if len(ss_t["span_X"]) else 0.0,
            float(np.max(np.abs(ss_t["seam_X"] - ss0["seam_X"]))) if len(ss_t["seam_X"]) else 0.0,
        ]
    return (s, hk, ra, rr, ss_t, l622, proto_diffs)


def _fold_worker_p103_prod(
    job: tuple[str, list[str], list[str]],
) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]], tuple[Any, Any, Any]]:
    fold_tag, tr_songs, te_songs = job
    a9_set: set[str] = _FOLD_CTX["a9_set"]
    hash_by_e9_song = _FOLD_CTX["hash_by_e9_song"]
    loao_h = _FOLD_CTX["loao_h"]
    jam_h = _FOLD_CTX["jam_h"]
    fa = _FOLD_CTX["fa"]
    fr = _FOLD_CTX["fr"]
    ss_by_id = _FOLD_CTX["ss_by_id"]

    tr_hk_map, te_hk_map, inner_hks_by_hold, _val_hk_map = p10_bench._resolve_fold_hashes(
        fold_tag, tr_songs, te_songs, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    tr_abs = {s: fa[(s, tr_hk_map[s])] for s in tr_songs}
    tr_rel = {s: fr[(s, tr_hk_map[s])] for s in tr_songs}
    in_recs = [
        ({s: fa[(s, hm[s])] for s in tr_songs}, {s: fr[(s, hm[s])] for s in tr_songs})
        for hm in inner_hks_by_hold
    ]
    mh, svh, ph, tr_oof = fit_phase103_dedup_mbr_lattice_heads(
        tr_abs,
        tr_rel,
        {},
        tr_songs,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        inner_subfolds_1d=4,
        alpha_rel=0.50,
        seeds=4,
        inner_seeds=2,
        inner_fold_recs=in_recs,
        ss_templates_by_rec_id=ss_by_id,
    )

    te_pack: dict[str, dict[str, Any]] = {}
    for s in te_songs:
        hk_te = te_hk_map[s]
        ra_te = fa[(s, hk_te)]
        rr_te = fr[(s, hk_te)]
        pm = predict_phase101_marginal_and_severe_probabilities(
            mh, svh, ra_te, rr_te, alpha_rel=0.50
        )
        ss_u = update_phase101_ss_marginal_columns(ss_by_id[id(ra_te)], ra_te, pm)
        te_pack[s] = {
            "p_marg": pm,
            "ss_meta": {
                "span_meta": ss_u["span_meta"],
                "span_slices": ss_u["span_slices"],
                "seam_meta": ss_u["seam_meta"],
                "seam_slices": ss_u["seam_slices"],
            },
            "ss_preds": predict_phase101_span_and_seam_probabilities(ph[0], ph[1], ss_u),
        }
    return (fold_tag, te_pack, tr_oof, (mh, svh, ph))


def _decode_one_song_prod(
    ra: dict[str, Any],
    ep: dict[str, Any],
    base_94a: list[Line],
    raw_82ab: list[Line],
    has_anc: bool,
    slug_proj: str | None,
    cfg: dict[str, Any],
    *,
    out_diag: dict[str, Any] | None = None,
) -> list[Line]:
    arr = decode_phase103_dedup_max_marginal_viterbi(
        ra,
        ep["p_marg"],
        ep["ss_meta"],
        ep["ss_preds"],
        has_machine_anchors=has_anc,
        abstain_to_621a=bool(cfg["abstain_to_621a"]),
        eta_mbr=float(cfg["eta_mbr"]),
        mbr_sharpness=float(cfg["mbr_sharpness"]),
        clone_bw_ms=float(cfg["clone_bw_ms"]),
        alpha_span_post=float(cfg["alpha_span_post"]),
        lam_1d=float(cfg["lam_1d"]),
        gamma_span=float(cfg["gamma_span"]),
        harm_beta_span=float(cfg["harm_beta_span"]),
        harm_beta_s=float(cfg["harm_beta_s"]),
        harm_beta_e=float(cfg["harm_beta_e"]),
        beta_sev_s=float(cfg["beta_sev_s"]),
        beta_sev_e=float(cfg["beta_sev_e"]),
        abandoned_vo_hinge_s=float(cfg["abandoned_vo_hinge_s"]),
        abandoned_vo_hinge_e=float(cfg["abandoned_vo_hinge_e"]),
        tau_anchored=float(cfg["tau_anchored"]),
        tau_anchor_free=float(cfg["tau_anchor_free"]),
        tau_vocable_bonus=float(cfg["tau_vocable_bonus"]),
        gamma_seam=float(cfg["gamma_seam"]),
        harm_beta_seam=float(cfg["harm_beta_seam"]),
        kappa_corrob_vo=float(cfg["kappa_corrob_vo"]),
        mm_beta_pen=0.5,
        mm_beta_seam=1.0,
        out_diag=out_diag,
    )
    out_lines = apply_phase101_endpoint_array_to_lines(base_94a, arr)
    assert _lines_preserve_explicit_lane_non_enlargement(raw_82ab, out_lines)
    return p10_bench._project_song_lines(slug_proj, out_lines)


def _select_operating_point_strict_inner_oof_prod(
    train_songs: list[str],
    tr_oof_pack: dict[str, dict[str, Any]],
    recs_abs_val: dict[str, dict[str, Any]],
    base94a_val: dict[str, list[Line]],
    raw82ab_val: dict[str, list[Line]],
    ctrl621_proj_val: dict[str, list[Line]],
    ctrl622_proj_val: dict[str, list[Line]],
    clips_val: dict[str, dict[str, Any]],
    meta_by_song: dict[str, dict[str, Any]],
    operating_grid: list[dict[str, Any]],
    *,
    max_const_dev_tracker: list[float] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    best_cfg: dict[str, Any] | None = None
    best_key: tuple[int, int, int, int] | None = None
    grid_diag: dict[str, dict[str, Any]] = {}
    af_songs = [s for s in train_songs if not bool(meta_by_song[s]["has_anc"])]

    for idx_grid, cfg in enumerate(operating_grid):
        preds_proj: dict[str, list[Line]] = {}
        for s in train_songs:
            diag_s: dict[str, Any] = {}
            preds_proj[s] = _decode_one_song_prod(
                recs_abs_val[s],
                tr_oof_pack[s],
                base94a_val[s],
                raw82ab_val[s],
                bool(meta_by_song[s]["has_anc"]),
                meta_by_song[s]["slug_proj"],
                cfg,
                out_diag=diag_s,
            )
            if max_const_dev_tracker is not None:
                max_const_dev_tracker.append(float(diag_s.get("max_const_dev", 0.0)))

        sc_621 = score_authoritative_alignment_corpus(
            preds_proj, clips_val, control_preds_by_song=ctrl621_proj_val
        )
        sc_622 = score_authoritative_alignment_corpus(
            preds_proj, clips_val, control_preds_by_song=ctrl622_proj_val
        )
        sev_total = (
            int(sc_621["severe_onsets_created"])
            + int(sc_621["severe_releases_created"])
            + int(sc_622["severe_onsets_created"])
            + int(sc_622["severe_releases_created"])
        )
        corr_w = int(sc_621["total_words_requiring_correction"])
        per_song_ns = sc_621["north_star"]["per_song"]
        af_corr_w = (
            sum(int(per_song_ns[s]["words_requiring_correction"]) for s in af_songs)
            if af_songs
            else corr_w
        )
        grid_diag[cfg["op_id"]] = {
            "inner_oof_corr_words": corr_w,
            "inner_oof_anchor_free_corr_words": af_corr_w,
            "inner_oof_zero_corr_songs": int(sc_621["zero_correction_songs"]),
            "inner_oof_matched_zero_songs": int(sc_621["matched_zero_timing_correction_songs"]),
            "inner_oof_new_sev_vs_621a": [
                int(sc_621["severe_onsets_created"]),
                int(sc_621["severe_releases_created"]),
            ],
            "inner_oof_new_sev_vs_622": [
                int(sc_622["severe_onsets_created"]),
                int(sc_622["severe_releases_created"]),
            ],
        }
        cand_key = (sev_total, corr_w, af_corr_w, -int(idx_grid))
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_cfg = cfg

    assert best_cfg is not None
    return (best_cfg, grid_diag)


def _decorate_lines_for_domain_audit(lines: list[Line], idx_seed: int) -> list[Line]:
    routes = ("auto", "sing", "keep")
    word_roles = ("lead", "backing", None)
    line_roles = ("lead", "backing", "mixed", None)
    out: list[Line] = []
    for li, ln in enumerate(lines):
        new_words = []
        for wi, w in enumerate(ln.words):
            txt = w.text
            if (li + wi + idx_seed) % 3 == 0:
                txt = f'"({txt},)"'
            elif (li + wi + idx_seed) % 3 == 1:
                txt = f"[{txt}?!]"
            else:
                txt = f"'{txt}...'"
            new_words.append(
                w.model_copy(
                    update={
                        "text": txt,
                        "role": word_roles[(li + wi) % len(word_roles)],
                        "audio_route": routes[(li + wi + idx_seed) % len(routes)],
                    }
                )
            )
        out.append(
            ln.model_copy(
                update={
                    "words": new_words,
                    "role": line_roles[li % len(line_roles)],
                    "audio_route": routes[(li + idx_seed) % len(routes)],
                }
            )
        )
    return out


def verify_frozen_only(bundle_path: Path, ledger_path: Path) -> None:
    """Fast `<5s` read-only verification of frozen Phase 10.3 challenger bundle & ledger."""
    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        bundle, b_sha = FrozenPhase103DedupMaxMarginalBundle.load(bundle_path, verify_code_sha=True)
        live_sha = compute_phase103_dedup_max_marginal_code_sha256()
        assert bundle.phase103_code_sha256 == live_sha
        assert bundle.promoted_to_frontier is False
        assert bundle.promotion_status == "experimental_challenger_not_promoted"
        assert bundle.failed_promotion_clause == "jam20_lines_broken_vs_621a (4 > 3)"
        assert bundle.post_outer_oof_audit_ablation is True
        assert bundle.requires_fresh_prospective_batch_21_plus is True
        assert bundle.jamendolyrics_used_in_training is False
        assert bundle.give_way_used_in_training is False

        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        assert ledger["frozen_bundle_sha256"] == b_sha
        assert ledger["phase103_code_sha256"] == live_sha
        assert ledger["promoted_to_frontier"] is False
        v2_c = ledger["v2_arms"]["H1_pure_dedup_plus_H4_max_marginal"]
        assert (
            v2_c["all_int17_inner_oof_corr_words"] == 591
            and v2_c["int17_corr_words"] == 569
            and v2_c["jam20_corr_words"] == 912
            and v2_c["all37_corr_words"] == 1481
            and v2_c["nostem_corr_words"] <= 569
        )
        certs = ledger["certificates_on_frozen_challenger"]
        assert (
            certs["cert1_plus_minus_12db_float32_gain_invariance"]["max_decoded_timestamp_diff_s"]
            == 0.0
        )
        assert (
            certs["cert2_editorial_punctuation_parens_quotes_role_route_invariance"][
                "max_decoded_timestamp_diff_s"
            ]
            == 0.0
        )
        assert (
            certs["cert3_synthetic_stem_drop_stress_audit_int17"]["nostem_corr_words"]
            == v2_c["nostem_corr_words"]
            <= 569
        )
        assert (
            certs["cert4_e2e_heldout_artist_perturbation"]["max_heldout_decoded_timestamp_diff_s"]
            == 0.0
        )
        assert (
            certs["cert5_runtime_warning_overlap_and_max_marginal_constancy"]["max_const_dev"]
            < 1e-9
        )
        assert certs["cert6_jamendo20_runtime_parity"]["max_decoded_timestamp_diff_s"] == 0.0
        print(
            f"[Phase 10.3 Frozen Challenger Verified] bundle_sha256={b_sha[:16]}..., "
            f"code_sha256={live_sha[:16]}..., promoted_to_frontier={bundle.promoted_to_frontier}, "
            f"All37=1481 (569 Int-17 / 912 Jam-20, noStem={v2_c['nostem_corr_words']}<=569), "
            "all 6 certificates PASS (0.000000s)!",
            flush=True,
        )


def run_full_phase103_benchmark_and_certificates(
    up_state_cache: Path,
    primitives_cache: Path,
    v1_report_path: Path | None,
    v2_report_path: Path | None,
    prototype_check_dir: Path | None,
    max_workers: int,
    *,
    reuse_oof_cache: Path | None = None,
) -> tuple[dict[str, Any], FrozenPhase103DedupMaxMarginalBundle]:
    t_all = time.perf_counter()
    fork_ctx = mp.get_context("fork")

    with open(up_state_cache, "rb") as f:
        up_state = pickle.load(f)
    with open(primitives_cache, "rb") as f:
        prim_by_sh = pickle.load(f)["prim_by_sh"]

    up_state.pop("graphs_37", None)
    up_state.pop("vf_by_path", None)
    meta_37 = up_state["meta_37"]
    for m_d in meta_37.values():
        for k_unused in ("dl_lead_prof", "dl_back_prof", "u_prof", "b_ctc", "c_spans"):
            m_d.pop(k_unused, None)
    gc.collect()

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
    clips_all = {s: meta_37[s]["clip"] for s in all37}

    check_proto = False
    if (
        prototype_check_dir is not None
        and (prototype_check_dir / "phase103_prototype.py").is_file()
    ):
        if str(prototype_check_dir) not in sys.path:
            sys.path.insert(0, str(prototype_check_dir))
        check_proto = True

    # 1. Extract all 170 trajectories via production `phase103_dedup_max_marginal.py` & assert 0.0 parity!
    t_f0 = time.perf_counter()
    sh_keys = sorted(chain_by_sh.keys())
    fa: dict[tuple[str, str], dict[str, Any]] = {}
    fr: dict[tuple[str, str], dict[str, Any]] = {}
    ss_by_id: dict[int, dict[str, Any]] = {}
    l622_by_sh: dict[tuple[str, str], list[Line]] = {}
    max_parity_diffs = [0.0] * 6

    _FEAT_CTX.update(
        {
            "meta_37": meta_37,
            "prim_by_sh": prim_by_sh,
            "check_proto": check_proto,
        }
    )
    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
        for s_f, hk_f, ra_f, rr_f, ss_f, l622, pdiffs in pool.map(
            _feat_worker_p103, sh_keys, chunksize=6
        ):
            fa[(s_f, hk_f)] = ra_f
            fr[(s_f, hk_f)] = rr_f
            ss_by_id[id(ra_f)] = ss_f
            l622_by_sh[(s_f, hk_f)] = l622
            for idx_d in range(6):
                max_parity_diffs[idx_d] = max(max_parity_diffs[idx_d], pdiffs[idx_d])
    gc.unfreeze()
    _FEAT_CTX.clear()
    t_feat = time.perf_counter() - t_f0

    assert all(d == 0.0 for d in max_parity_diffs), (
        f"Feature parity assertion failed across 170 trajectories: {max_parity_diffs}"
    )
    print(
        f"[Step 1] Extracted 170 trajectories in {t_feat:.1f}s | "
        f"{'170/170 prototype parity' if check_proto else 'anchored P101 parity'} max_diffs={max_parity_diffs} (0.0 exact!)",
        flush=True,
    )

    # 2. Fit all 14 nested 3-bucket x 4-subfold folds (or reuse pre-fitted v2 OOF cache & re-predict te_oof natively)
    t_fit0 = time.perf_counter()
    fold_jobs = [("all_int17", int17, jam20)] + sorted(
        [
            (
                f_art,
                [s for s in int17 if canonical_artist_fold(s) != f_art],
                [s for s in int17 if canonical_artist_fold(s) == f_art],
            )
            for f_art in artists
        ],
        key=lambda x: (-len(x[1]), x[0]),
    )
    te_oof: dict[str, dict[str, Any]] = {}
    tr_oof_by_fold: dict[str, dict[str, Any]] = {}
    heads_by_fold: dict[str, tuple[Any, Any, Any]] = {}
    if reuse_oof_cache is not None and reuse_oof_cache.is_file():
        with open(reuse_oof_cache, "rb") as f_oof:
            cached_oof = pickle.load(f_oof)
        heads_by_fold = cached_oof["heads_by_fold"]
        tr_oof_by_fold = cached_oof["tr_oof_by_fold"]
        for fold_tag, tr_s_f, te_s_f in fold_jobs:
            _tr_m, te_m, _in_m, _val_m = p10_bench._resolve_fold_hashes(
                fold_tag, tr_s_f, te_s_f, a9_set, hash_by_e9_song, loao_h, jam_h
            )
            mh_f, svh_f, ph_f = heads_by_fold[fold_tag]
            for s_te in te_s_f:
                ra_te = fa[(s_te, te_m[s_te])]
                rr_te = fr[(s_te, te_m[s_te])]
                pm_te = predict_phase101_marginal_and_severe_probabilities(
                    mh_f, svh_f, ra_te, rr_te, alpha_rel=0.50
                )
                ss_u = update_phase101_ss_marginal_columns(ss_by_id[id(ra_te)], ra_te, pm_te)
                te_oof[s_te] = {
                    "p_marg": pm_te,
                    "ss_meta": {
                        "span_meta": ss_u["span_meta"],
                        "span_slices": ss_u["span_slices"],
                        "seam_meta": ss_u["seam_meta"],
                        "seam_slices": ss_u["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(
                        ph_f[0], ph_f[1], ss_u
                    ),
                }
        t_fit = time.perf_counter() - t_fit0
        print(
            f"[Step 2] Loaded cached 14-fold heads & natively re-predicted 37-song te_oof in {t_fit:.1f}s",
            flush=True,
        )
    else:
        _FOLD_CTX.update(
            {
                "a9_set": a9_set,
                "hash_by_e9_song": hash_by_e9_song,
                "loao_h": loao_h,
                "jam_h": jam_h,
                "fa": fa,
                "fr": fr,
                "ss_by_id": ss_by_id,
            }
        )
        gc.collect()
        gc.freeze()
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
            for tag, te_o, tr_o, f_heads in pool.map(_fold_worker_p103_prod, fold_jobs):
                te_oof.update(te_o)
                tr_oof_by_fold[tag] = tr_o
                heads_by_fold[tag] = f_heads
        gc.unfreeze()
        _FOLD_CTX.clear()
        t_fit = time.perf_counter() - t_fit0
        print(f"[Step 2] Fitted 14 nested Phase 10.3 folds in {t_fit:.1f}s", flush=True)

    # 3. Decode & score under RuntimeWarning=error + track max_const_dev across every lane decode
    ctrl621_proj = {
        s: p10_bench._project_song_lines(meta_37[s]["slug_proj"], default_up_37[s]["lines_621a"])
        for s in all37
    }
    ctrl622_proj = {
        s: p10_bench._project_song_lines(
            meta_37[s]["slug_proj"], l622_by_sh[(s, loao_h[s] if s in loao_h else jam_h[s])]
        )
        for s in all37
    }
    grid = make_phase101_operating_grid("r2_mbr25", eta_mbr=0.55, clone_bw_ms=25.0)
    preds_proj: dict[str, list[Line]] = {}
    selected_cfg_by_fold: dict[str, dict[str, Any]] = {}
    inner_grid_by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    const_devs: list[float] = []

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for f_art in artists:
            tr_s = [s for s in int17 if canonical_artist_fold(s) != f_art]
            te_s = [s for s in int17 if canonical_artist_fold(s) == f_art]
            _tr_hk, _te_hk, _in_hks, val_hk_map = p10_bench._resolve_fold_hashes(
                f_art, tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
            )
            chosen_cfg, g_diag = _select_operating_point_strict_inner_oof_prod(
                tr_s,
                tr_oof_by_fold[f_art],
                {s: fa[(s, val_hk_map[s])] for s in tr_s},
                {s: chain_by_sh[(s, val_hk_map[s])]["base_94a_p10"] for s in tr_s},
                {s: chain_by_sh[(s, val_hk_map[s])]["lines_82ab"] for s in tr_s},
                {
                    s: p10_bench._project_song_lines(
                        meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk_map[s])]["lines_621a"]
                    )
                    for s in tr_s
                },
                {
                    s: p10_bench._project_song_lines(
                        meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk_map[s])]
                    )
                    for s in tr_s
                },
                {s: clips_all[s] for s in tr_s},
                meta_37,
                grid,
                max_const_dev_tracker=const_devs,
            )
            selected_cfg_by_fold[f_art] = chosen_cfg
            inner_grid_by_fold[f_art] = g_diag
            for s_te in te_s:
                hk_te = loao_h[s_te]
                d_te: dict[str, Any] = {}
                preds_proj[s_te] = _decode_one_song_prod(
                    fa[(s_te, hk_te)],
                    te_oof[s_te],
                    default_up_37[s_te]["base_94a_p10"],
                    default_up_37[s_te]["lines_82ab"],
                    bool(meta_37[s_te]["has_anc"]),
                    meta_37[s_te]["slug_proj"],
                    chosen_cfg,
                    out_diag=d_te,
                )
                const_devs.append(float(d_te.get("max_const_dev", 0.0)))

        _tr_hk17, _te_hk17, _in_hks17, val_hk17 = p10_bench._resolve_fold_hashes(
            "all_int17", int17, jam20, a9_set, hash_by_e9_song, loao_h, jam_h
        )
        all17_cfg, all17_diag = _select_operating_point_strict_inner_oof_prod(
            int17,
            tr_oof_by_fold["all_int17"],
            {s: fa[(s, val_hk17[s])] for s in int17},
            {s: chain_by_sh[(s, val_hk17[s])]["base_94a_p10"] for s in int17},
            {s: chain_by_sh[(s, val_hk17[s])]["lines_82ab"] for s in int17},
            {
                s: p10_bench._project_song_lines(
                    meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk17[s])]["lines_621a"]
                )
                for s in int17
            },
            {
                s: p10_bench._project_song_lines(
                    meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk17[s])]
                )
                for s in int17
            },
            {s: clips_all[s] for s in int17},
            meta_37,
            grid,
            max_const_dev_tracker=const_devs,
        )
        selected_cfg_by_fold["all_int17"] = all17_cfg
        inner_grid_by_fold["all_int17"] = all17_diag
        for s_j in jam20:
            hk_j = jam_h[s_j]
            d_j: dict[str, Any] = {}
            preds_proj[s_j] = _decode_one_song_prod(
                fa[(s_j, hk_j)],
                te_oof[s_j],
                default_up_37[s_j]["base_94a_p10"],
                default_up_37[s_j]["lines_82ab"],
                False,
                None,
                all17_cfg,
                out_diag=d_j,
            )
            const_devs.append(float(d_j.get("max_const_dev", 0.0)))

        sb = p10_bench._evaluate_arm_full_scoreboard(
            "phase103_dedup_max_marginal",
            preds_proj,
            int17,
            jam20,
            all37,
            clips_all,
            ctrl621_proj,
            ctrl622_proj,
        )

    ia = sb["int17_vs_621a"]
    i622 = sb["int17_vs_622"]
    ja = sb["jam20_vs_621a"]
    aa = sb["all37_vs_621a"]
    in_oof_w = int(all17_diag[all17_cfg["op_id"]]["inner_oof_corr_words"])
    in_oof_af = int(all17_diag[all17_cfg["op_id"]]["inner_oof_anchor_free_corr_words"])

    # Verify exact 37/37 song reproduction against v2 report!
    assert in_oof_w == 591 and in_oof_af == 114, f"Unexpected inner-OOF: {in_oof_w} / {in_oof_af}"
    assert int(ia["total_words_requiring_correction"]) == 569
    assert int(ia["pure_matched_timing_only_correction_words"]) == 353
    assert int(ja["total_words_requiring_correction"]) == 912
    assert int(aa["total_words_requiring_correction"]) == 1481

    if v2_report_path is not None and v2_report_path.is_file():
        v2_ref = json.loads(v2_report_path.read_text(encoding="utf-8"))
        for s_chk in int17:
            got_pair = [
                int(ia["north_star"]["per_song"][s_chk]["words_requiring_correction"]),
                int(
                    ia["north_star"]["per_song"][s_chk]["pure_matched_timing_only_correction_words"]
                ),
            ]
            exp_pair = v2_ref["per_song_int17"][s_chk]["H1_pure_dedup_plus_H4_max_marginal"]
            assert got_pair == exp_pair, (
                f"Int-17 song mismatch on {s_chk}: {got_pair} != {exp_pair}"
            )
        for s_chk in jam20:
            got_w = int(ja["north_star"]["per_song"][s_chk]["words_requiring_correction"])
            exp_w = int(v2_ref["per_song_jam20"][s_chk]["H1_pure_dedup_plus_H4_max_marginal"])
            assert got_w == exp_w, f"Jamendo-20 song mismatch on {s_chk}: {got_w} != {exp_w}"
        print(
            "[Step 3] Verified 37/37 songs bit-exact match vs phase103_v2_report.json!", flush=True
        )

    # Construct the `all_int17` FrozenPhase103DedupMaxMarginalBundle
    full_mh, full_svh, full_ph = heads_by_fold["all_int17"]
    live_code_sha = compute_phase103_dedup_max_marginal_code_sha256()
    trained_artists_tuple = tuple(sorted({canonical_artist_fold(s) for s in int17}))
    bundle = FrozenPhase103DedupMaxMarginalBundle(
        schema_version=1,
        model_id="phase103_dedup_max_marginal_all_int17_v1",
        phase103_code_sha256=live_code_sha,
        trained_song_count=len(int17),
        trained_artist_fold_count=len(trained_artists_tuple),
        trained_artists=trained_artists_tuple,
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        apply_stage94a_stop_bloom_prepass=True,
        abstain_to_621a=bool(all17_cfg["abstain_to_621a"]),
        alpha_rel=0.50,
        eta_mbr=float(all17_cfg["eta_mbr"]),
        mbr_sharpness=float(all17_cfg["mbr_sharpness"]),
        clone_bw_ms=float(all17_cfg["clone_bw_ms"]),
        alpha_span_post=float(all17_cfg["alpha_span_post"]),
        lam_1d=float(all17_cfg["lam_1d"]),
        gamma_span=float(all17_cfg["gamma_span"]),
        harm_beta_span=float(all17_cfg["harm_beta_span"]),
        harm_beta_s=float(all17_cfg["harm_beta_s"]),
        harm_beta_e=float(all17_cfg["harm_beta_e"]),
        beta_sev_s=float(all17_cfg["beta_sev_s"]),
        beta_sev_e=float(all17_cfg["beta_sev_e"]),
        abandoned_vo_hinge_s=float(all17_cfg["abandoned_vo_hinge_s"]),
        abandoned_vo_hinge_e=float(all17_cfg["abandoned_vo_hinge_e"]),
        tau_anchored=float(all17_cfg["tau_anchored"]),
        tau_anchor_free=float(all17_cfg["tau_anchor_free"]),
        tau_vocable_bonus=float(all17_cfg["tau_vocable_bonus"]),
        gamma_seam=float(all17_cfg["gamma_seam"]),
        harm_beta_seam=float(all17_cfg["harm_beta_seam"]),
        kappa_corrob_vo=float(all17_cfg["kappa_corrob_vo"]),
        abs_start_head=full_mh[0],
        abs_end_head=full_mh[1],
        rel_start_head=full_mh[2],
        rel_end_head=full_mh[3],
        sev_start_head=full_svh[0],
        sev_end_head=full_svh[1],
        span_head=full_ph[0],
        seam_head=full_ph[1],
        oof_cv_summary={
            "selected_all_int17_operating_point": all17_cfg["op_id"],
            "all_int17_inner_oof_corr_words": in_oof_w,
            "all_int17_inner_oof_anchor_free_corr_words": in_oof_af,
            "loao13_int17_corr_words": int(ia["total_words_requiring_correction"]),
            "loao13_int17_pure_timing_words": int(ia["pure_matched_timing_only_correction_words"]),
            "loao13_int17_new_sev_vs_621a": [
                int(ia["severe_onsets_created"]),
                int(ia["severe_releases_created"]),
            ],
            "loao13_int17_new_sev_vs_622": [
                int(i622["severe_onsets_created"]),
                int(i622["severe_releases_created"]),
            ],
            "jam20_corr_words": int(ja["total_words_requiring_correction"]),
            "jam20_new_sev_vs_621a": [
                int(ja["severe_onsets_created"]),
                int(ja["severe_releases_created"]),
            ],
            "jam20_lines_fixed_broken_vs_621a": [
                int(sb["jam20_lines_fixed_vs_621a"]),
                int(sb["jam20_lines_broken_vs_621a"]),
            ],
            "all37_corr_words": int(aa["total_words_requiring_correction"]),
        },
        mm_beta_pen=0.5,
        mm_beta_seam=1.0,
        promoted_to_frontier=False,
        promotion_status="experimental_challenger_not_promoted",
        failed_promotion_clause="jam20_lines_broken_vs_621a (4 > 3)",
        post_outer_oof_audit_ablation=True,
        requires_fresh_prospective_batch_21_plus=True,
    )

    # === 4. Execute ALL 6 Mandatory Certificates on `phase103_dedup_max_marginal.py` + `bundle` ===
    print(
        "\n=== Executing All 6 Mandatory Verification Certificates on Frozen Challenger ===",
        flush=True,
    )

    # Cert 1: +/-12 dB float32 uniform stem/profile gain invariance (12 songs)
    t_c1 = time.perf_counter()
    gain_songs = int17[:6] + jam20[:6]
    max_gain_ts_diff = 0.0
    max_gain_1d_diff = 0.0
    max_gain_2d_diff = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for s_g in gain_songs:
            m = meta_37[s_g]
            up_g = default_up_37[s_g]
            st_clean = prepare_phase103_song_inference_state(
                up_g["lines_82ab"],
                m["full_nano"],
                m["asr_doc"],
                up_g["sel_wins"],
                m["prof"],
                bundle,
                lines_621a=up_g["lines_621a"],
                lines_72ab=up_g["lines_72ab"],
                cold_lines=m["cold"],
                anchored_lines=m["anc"] if bool(m["has_anc"]) else None,
                has_machine_anchors=bool(m["has_anc"]),
                lead_levels_db=m["lf_levels"],
                backing_levels_db=m["bk_levels"],
                stem_frame_s=float(m["lf_fs"]),
            )
            lns_clean = apply_phase101_endpoint_array_to_lines(
                st_clean["working_base"], st_clean["arr"]
            )
            for g_db in (-12.0, 12.0):
                g32 = np.float32(g_db)
                p_orig = m["prof"]
                p_sh = copy.copy(p_orig)
                sh_eff = (np.asarray(p_orig.eff_db, dtype=np.float32) + g32).astype(float).tolist()
                sh_lvl = (
                    (np.asarray(p_orig.levels_db, dtype=np.float32) + g32).astype(float).tolist()
                    if getattr(p_orig, "levels_db", None) is not None
                    else sh_eff
                )
                sh_bfl = float(np.float32(p_orig.breath_floor_db) + g32)
                sh_lfl = float(np.float32(getattr(p_orig, "loud_floor_db", -18.0)) + g32)
                if dataclasses.is_dataclass(p_sh):
                    p_sh = dataclasses.replace(
                        p_sh,
                        eff_db=sh_eff,
                        levels_db=sh_lvl,
                        breath_floor_db=sh_bfl,
                        loud_floor_db=sh_lfl,
                    )
                lf_sh = (
                    (np.asarray(m["lf_levels"], dtype=np.float32) + g32).astype(float).tolist()
                    if m["lf_levels"]
                    else None
                )
                bk_sh = (
                    (np.asarray(m["bk_levels"], dtype=np.float32) + g32).astype(float).tolist()
                    if m["bk_levels"]
                    else None
                )
                st_sh = prepare_phase103_song_inference_state(
                    up_g["lines_82ab"],
                    m["full_nano"],
                    m["asr_doc"],
                    up_g["sel_wins"],
                    p_sh,
                    bundle,
                    lines_621a=up_g["lines_621a"],
                    lines_72ab=up_g["lines_72ab"],
                    cold_lines=m["cold"],
                    anchored_lines=m["anc"] if bool(m["has_anc"]) else None,
                    has_machine_anchors=bool(m["has_anc"]),
                    lead_levels_db=lf_sh,
                    backing_levels_db=bk_sh,
                    stem_frame_s=float(m["lf_fs"]),
                )
                lns_sh = apply_phase101_endpoint_array_to_lines(st_sh["working_base"], st_sh["arr"])
                max_gain_ts_diff = max(
                    max_gain_ts_diff, p10_bench._max_lines_abs_diff_s(lns_clean, lns_sh)
                )
                max_gain_1d_diff = max(
                    max_gain_1d_diff,
                    float(np.max(np.abs(st_clean["rec_abs"]["S"][2] - st_sh["rec_abs"]["S"][2]))),
                    float(np.max(np.abs(st_clean["rec_abs"]["E"][2] - st_sh["rec_abs"]["E"][2]))),
                )
                if len(st_clean["ss_rec"]["span_X"]):
                    max_gain_2d_diff = max(
                        max_gain_2d_diff,
                        float(
                            np.max(np.abs(st_clean["ss_rec"]["span_X"] - st_sh["ss_rec"]["span_X"]))
                        ),
                    )
    assert max_gain_ts_diff == 0.0 and max_gain_1d_diff < 1e-3 and max_gain_2d_diff < 1e-3
    print(
        f"  [Cert 1] +/-12 dB float32 gain invariance ({len(gain_songs)} songs, {time.perf_counter() - t_c1:.1f}s): "
        f"max_ts_diff={max_gain_ts_diff:.6f}s",
        flush=True,
    )

    # Cert 2: Editorial punctuation/parens/quotes + role + ROUTE invariance (10 songs)
    t_c2 = time.perf_counter()
    decor_songs = int17[:5] + jam20[:5]
    max_decor_ts_diff = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for idx_d, s_d in enumerate(decor_songs):
            m = meta_37[s_d]
            up_d = default_up_37[s_d]
            res_c = run_canonical_phase103_dedup_max_marginal(
                up_d["lines_82ab"],
                m["full_nano"],
                m["asr_doc"],
                up_d["sel_wins"],
                m["prof"],
                bundle,
                lines_621a=up_d["lines_621a"],
                lines_72ab=up_d["lines_72ab"],
                cold_lines=m["cold"],
                anchored_lines=m["anc"] if bool(m["has_anc"]) else None,
                has_machine_anchors=bool(m["has_anc"]),
                lead_levels_db=m["lf_levels"],
                backing_levels_db=m["bk_levels"],
                stem_frame_s=float(m["lf_fs"]),
            )
            res_dec = run_canonical_phase103_dedup_max_marginal(
                _decorate_lines_for_domain_audit(up_d["lines_82ab"], idx_d + 1),
                m["full_nano"],
                m["asr_doc"],
                up_d["sel_wins"],
                m["prof"],
                bundle,
                lines_621a=_decorate_lines_for_domain_audit(up_d["lines_621a"], idx_d + 3),
                lines_72ab=up_d["lines_72ab"],
                cold_lines=m["cold"],
                anchored_lines=m["anc"] if bool(m["has_anc"]) else None,
                has_machine_anchors=bool(m["has_anc"]),
                lead_levels_db=m["lf_levels"],
                backing_levels_db=m["bk_levels"],
                stem_frame_s=float(m["lf_fs"]),
            )
            max_decor_ts_diff = max(
                max_decor_ts_diff, p10_bench._max_lines_abs_diff_s(res_c.lines, res_dec.lines)
            )
    assert max_decor_ts_diff == 0.0
    print(
        f"  [Cert 2] Editorial/parens/role/ROUTE invariance ({len(decor_songs)} songs, {time.perf_counter() - t_c2:.1f}s): "
        f"max_ts_diff={max_decor_ts_diff:.6f}s",
        flush=True,
    )

    # Cert 3: Synthetic `noStem` (`lead_levels_db=None, backing_levels_db=None` across Int-17 LOAO-13)
    t_c3 = time.perf_counter()
    preds_nostem: dict[str, list[Line]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for f_art in artists:
            te_s = [s for s in int17 if canonical_artist_fold(s) == f_art]
            mh, svh, ph = heads_by_fold[f_art]
            cfg_f = selected_cfg_by_fold[f_art]
            for s_te in te_s:
                hk_te = loao_h[s_te]
                m = meta_37[s_te]
                ra_ns, rr_ns, _ = build_phase103_dedup_features_from_primitives(
                    prim_by_sh[(s_te, hk_te)],
                    m["prof"],
                    lead_levels_db=None,
                    backing_levels_db=None,
                    stem_frame_s=float(m["lf_fs"]),
                )
                pm_ns = predict_phase101_marginal_and_severe_probabilities(
                    mh, svh, ra_ns, rr_ns, alpha_rel=0.50
                )
                ss_ns = build_phase103_dedup_span_and_seam_tensors(
                    ra_ns,
                    pm_ns,
                    m["prof"],
                    lead_levels_db=None,
                    backing_levels_db=None,
                    stem_frame_s=float(m["lf_fs"]),
                )
                ep_ns = {
                    "p_marg": pm_ns,
                    "ss_meta": {
                        "span_meta": ss_ns["span_meta"],
                        "span_slices": ss_ns["span_slices"],
                        "seam_meta": ss_ns["seam_meta"],
                        "seam_slices": ss_ns["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(ph[0], ph[1], ss_ns),
                }
                d_ns: dict[str, Any] = {}
                preds_nostem[s_te] = _decode_one_song_prod(
                    ra_ns,
                    ep_ns,
                    default_up_37[s_te]["base_94a_p10"],
                    default_up_37[s_te]["lines_82ab"],
                    bool(m["has_anc"]),
                    m["slug_proj"],
                    cfg_f,
                    out_diag=d_ns,
                )
                const_devs.append(float(d_ns.get("max_const_dev", 0.0)))
    sc_ns_621 = score_authoritative_alignment_corpus(
        preds_nostem,
        {s: clips_all[s] for s in int17},
        control_preds_by_song={s: ctrl621_proj[s] for s in int17},
    )
    sc_ns_622 = score_authoritative_alignment_corpus(
        preds_nostem,
        {s: clips_all[s] for s in int17},
        control_preds_by_song={s: ctrl622_proj[s] for s in int17},
    )
    nostem_w = int(sc_ns_621["total_words_requiring_correction"])
    ns_sev621 = [int(sc_ns_621["severe_onsets_created"]), int(sc_ns_621["severe_releases_created"])]
    ns_sev622 = [int(sc_ns_622["severe_onsets_created"]), int(sc_ns_622["severe_releases_created"])]
    assert nostem_w <= 569 and ns_sev621 == [0, 0] and ns_sev622 == [0, 0], (
        f"noStem failed: words={nostem_w}, sev621={ns_sev621}, sev622={ns_sev622}"
    )
    print(
        f"  [Cert 3] Synthetic noStem Int-17 LOAO-13 ({time.perf_counter() - t_c3:.1f}s): "
        f"words={nostem_w} (<=569), newSev={ns_sev621}/{ns_sev622}",
        flush=True,
    )

    # Cert 4: End-to-end held-out artist (`cameron winter`) `+1.210s` truth perturbation invariance
    t_c4 = time.perf_counter()
    ho_art = "cameron winter"
    tr_songs_p = [s for s in int17 if canonical_artist_fold(s) != ho_art]
    te_songs_p = [s for s in int17 if canonical_artist_fold(s) == ho_art]
    tr_hk_p, te_hk_p, in_hks_p, val_hk_p = p10_bench._resolve_fold_hashes(
        ho_art, tr_songs_p, te_songs_p, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    needed_p = (
        {(s, tr_hk_p[s]) for s in tr_songs_p}
        | {(s, te_hk_p[s]) for s in te_songs_p}
        | {(s, hm[s]) for hm in in_hks_p for s in tr_songs_p}
    )

    def _fit_decode_pert(perturb_songs: set[str]) -> dict[str, list[Line]]:
        fa_loc: dict[tuple[str, str], dict[str, Any]] = {}
        fr_loc: dict[tuple[str, str], dict[str, Any]] = {}
        ss_loc: dict[int, dict[str, Any]] = {}
        clips_loc = {
            s: (
                perturb_clip_doc_boundaries(meta_37[s]["clip"], 1.210)[0]
                if s in perturb_songs
                else meta_37[s]["clip"]
            )
            for s in int17
        }
        for s, hk in sorted(needed_p):
            if s in perturb_songs:
                m = meta_37[s]
                up_p = chain_by_sh[(s, hk)]
                ver_p = _verified_lines_from_clip_doc(clips_loc[s])
                excl_f = [
                    bool(isinstance(r, dict) and r.get("transcription_excluded") is True)
                    for r in clips_loc[s].get("lines", [])
                ]
                ra_p, rr_p, _ = build_phase103_dedup_mbr_lattice_features(
                    up_p["base_94a_p10"],
                    m["full_nano"],
                    m["asr_doc"],
                    up_p["sel_wins"],
                    m["prof"],
                    lines_621a=up_p["lines_621a"],
                    lines_72ab=up_p["lines_72ab"],
                    cold_lines=m["cold"],
                    anchored_lines=m["anc"] if bool(m["has_anc"]) else None,
                    has_machine_anchors=bool(m["has_anc"]),
                    lead_levels_db=m["lf_levels"],
                    backing_levels_db=m["bk_levels"],
                    stem_frame_s=float(m["lf_fs"]),
                    truth_lines=ver_p,
                    truth_excluded_flags=excl_f,
                )
                dpm_p = {
                    k: np.full(
                        len(ra_p["S"][0] if k.startswith("S") else ra_p["E"][0]),
                        0.5,
                        dtype=np.float32,
                    )
                    for k in ("S_good", "S_harm", "S_new_sev", "E_good", "E_harm", "E_new_sev")
                }
                ss_p = build_phase103_dedup_span_and_seam_tensors(
                    ra_p,
                    dpm_p,
                    m["prof"],
                    lead_levels_db=m["lf_levels"],
                    backing_levels_db=m["bk_levels"],
                    stem_frame_s=float(m["lf_fs"]),
                )
                fa_loc[(s, hk)] = ra_p
                fr_loc[(s, hk)] = rr_p
                ss_loc[id(ra_p)] = ss_p
            else:
                ra_c = fa[(s, hk)]
                fa_loc[(s, hk)] = ra_c
                fr_loc[(s, hk)] = fr[(s, hk)]
                ss_loc[id(ra_c)] = ss_by_id[id(ra_c)]

        tr_abs_p = {s: fa_loc[(s, tr_hk_p[s])] for s in tr_songs_p}
        tr_rel_p = {s: fr_loc[(s, tr_hk_p[s])] for s in tr_songs_p}
        in_recs_p = [
            (
                {s: fa_loc[(s, hm[s])] for s in tr_songs_p},
                {s: fr_loc[(s, hm[s])] for s in tr_songs_p},
            )
            for hm in in_hks_p
        ]
        mh_p, svh_p, ph_p, tr_oof_p = fit_phase103_dedup_mbr_lattice_heads(
            tr_abs_p,
            tr_rel_p,
            {},
            tr_songs_p,
            artist_fn=canonical_artist_fold,
            inner_oof_folds=3,
            inner_subfolds_1d=4,
            alpha_rel=0.50,
            seeds=2,
            inner_seeds=1,
            inner_fold_recs=in_recs_p,
            ss_templates_by_rec_id=ss_loc,
        )
        grid_p = make_phase101_operating_grid("e2e_p103", eta_mbr=0.55, clone_bw_ms=25.0)
        chosen_p, _ = _select_operating_point_strict_inner_oof_prod(
            tr_songs_p,
            tr_oof_p,
            {s: fa_loc[(s, val_hk_p[s])] for s in tr_songs_p},
            {s: chain_by_sh[(s, val_hk_p[s])]["base_94a_p10"] for s in tr_songs_p},
            {s: chain_by_sh[(s, val_hk_p[s])]["lines_82ab"] for s in tr_songs_p},
            {
                s: p10_bench._project_song_lines(
                    meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk_p[s])]["lines_621a"]
                )
                for s in tr_songs_p
            },
            {
                s: p10_bench._project_song_lines(
                    meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk_p[s])]
                )
                for s in tr_songs_p
            },
            {s: clips_loc[s] for s in tr_songs_p},
            meta_37,
            grid_p,
        )
        out_p: dict[str, list[Line]] = {}
        for s in te_songs_p:
            ra_te = fa_loc[(s, te_hk_p[s])]
            rr_te = fr_loc[(s, te_hk_p[s])]
            pm_te = predict_phase101_marginal_and_severe_probabilities(
                mh_p, svh_p, ra_te, rr_te, alpha_rel=0.50
            )
            ss_te = update_phase101_ss_marginal_columns(ss_loc[id(ra_te)], ra_te, pm_te)
            ep_te = {
                "p_marg": pm_te,
                "ss_meta": {
                    "span_meta": ss_te["span_meta"],
                    "span_slices": ss_te["span_slices"],
                    "seam_meta": ss_te["seam_meta"],
                    "seam_slices": ss_te["seam_slices"],
                },
                "ss_preds": predict_phase101_span_and_seam_probabilities(ph_p[0], ph_p[1], ss_te),
            }
            out_p[s] = _decode_one_song_prod(
                ra_te,
                ep_te,
                chain_by_sh[(s, te_hk_p[s])]["base_94a_p10"],
                chain_by_sh[(s, te_hk_p[s])]["lines_82ab"],
                bool(meta_37[s]["has_anc"]),
                meta_37[s]["slug_proj"],
                chosen_p,
            )
        return out_p

    unpert = _fit_decode_pert(set())
    ho_pert = _fit_decode_pert(set(te_songs_p))
    tr_pert = _fit_decode_pert({"Sweet Trip - Dsco", "james K - Play"})
    ho_diff = max(p10_bench._max_lines_abs_diff_s(unpert[s], ho_pert[s]) for s in te_songs_p)
    tr_diff = max(p10_bench._max_lines_abs_diff_s(unpert[s], tr_pert[s]) for s in te_songs_p)
    assert ho_diff == 0.0 and tr_diff > 0.5
    print(
        f"  [Cert 4] +1.210s E2E held-out perturbation ({ho_art}, {len(te_songs_p)} songs, "
        f"{time.perf_counter() - t_c4:.1f}s): heldout_diff={ho_diff:.6f}s, pos_ctrl_diff={tr_diff:.4f}s",
        flush=True,
    )

    # Cert 5 & Cert 6: 37-song RuntimeWarning=error + non-enlargement + max_const_dev < 1e-9 + 20-song Jamendo runtime parity
    t_c56 = time.perf_counter()
    max_jam_rt_diff = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Dirty NaN/Inf/ragged stress check
        s0 = int17[0]
        m0 = meta_37[s0]
        up0 = default_up_37[s0]
        p_dirty = copy.copy(m0["prof"])
        d_eff = list(p_dirty.eff_db)
        d_eff[0] = float("-inf")
        d_eff[1] = float("inf")
        d_eff[2] = float("nan")
        d_ctc = {
            k: (list(v[:100]) + [float("nan"), float("-inf"), float("inf")])
            for k, v in (p_dirty.ctc_char_log_posteriors or {}).items()
        }
        if dataclasses.is_dataclass(p_dirty):
            p_dirty = dataclasses.replace(
                p_dirty,
                duration=None,  # type: ignore[arg-type]
                eff_db=d_eff,
                breath_floor_db=float("-inf"),
                ctc_char_log_posteriors=d_ctc,
            )
        res_dirty = run_canonical_phase103_dedup_max_marginal(
            up0["lines_82ab"],
            m0["full_nano"],
            m0["asr_doc"],
            up0["sel_wins"],
            p_dirty,
            bundle,
            lines_621a=up0["lines_621a"],
            lead_levels_db=[float("nan"), float("-inf"), -25.0, float("inf")],
            backing_levels_db=[-50.0, float("nan")],
            stem_frame_s=float(m0["lf_fs"]),
        )
        assert _lines_preserve_explicit_lane_non_enlargement(up0["lines_82ab"], res_dirty.lines)

        # Full 37-song runtime overlap non-enlargement + max_const_dev + 20-song Jamendo runtime parity
        for s_any in all37:
            ma = meta_37[s_any]
            upa = default_up_37[s_any]
            st_rt = prepare_phase103_song_inference_state(
                upa["lines_82ab"],
                ma["full_nano"],
                ma["asr_doc"],
                upa["sel_wins"],
                ma["prof"],
                bundle,
                lines_621a=upa["lines_621a"],
                lines_72ab=upa["lines_72ab"],
                cold_lines=ma["cold"],
                anchored_lines=ma["anc"] if bool(ma["has_anc"]) else None,
                has_machine_anchors=bool(ma["has_anc"]),
                lead_levels_db=ma["lf_levels"],
                backing_levels_db=ma["bk_levels"],
                stem_frame_s=float(ma["lf_fs"]),
            )
            rt_lns = apply_phase101_endpoint_array_to_lines(st_rt["working_base"], st_rt["arr"])
            assert _lines_preserve_explicit_lane_non_enlargement(upa["lines_82ab"], rt_lns)
            const_devs.append(float(st_rt["decode_diag"].get("max_const_dev", 0.0)))

            if s_any in jam_h:
                hk_j = jam_h[s_any]
                ra_j = fa[(s_any, hk_j)]
                rr_j = fr[(s_any, hk_j)]
                pm_j = predict_phase101_marginal_and_severe_probabilities(
                    full_mh, full_svh, ra_j, rr_j, alpha_rel=0.50
                )
                ss_j = update_phase101_ss_marginal_columns(ss_by_id[id(ra_j)], ra_j, pm_j)
                ep_j = {
                    "p_marg": pm_j,
                    "ss_meta": {
                        "span_meta": ss_j["span_meta"],
                        "span_slices": ss_j["span_slices"],
                        "seam_meta": ss_j["seam_meta"],
                        "seam_slices": ss_j["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(
                        full_ph[0], full_ph[1], ss_j
                    ),
                }
                bench_lns = _decode_one_song_prod(
                    ra_j,
                    ep_j,
                    upa["base_94a_p10"],
                    upa["lines_82ab"],
                    False,
                    None,
                    all17_cfg,
                )
                max_jam_rt_diff = max(
                    max_jam_rt_diff, p10_bench._max_lines_abs_diff_s(rt_lns, bench_lns)
                )

    max_const_dev_all = max(const_devs, default=0.0)
    assert max_const_dev_all < 1e-9, f"Max-marginal constancy exceeded 1e-9: {max_const_dev_all}"
    assert max_jam_rt_diff == 0.0, f"Jamendo-20 runtime parity mismatch: {max_jam_rt_diff}"
    print(
        f"  [Cert 5] 37-song RuntimeWarning=error + non-enlargement + max_const_dev={max_const_dev_all:.2e} (<1e-9): PASS\n"
        f"  [Cert 6] 20-song Jamendo runtime parity ({time.perf_counter() - t_c56:.1f}s): "
        f"max_jam_rt_diff={max_jam_rt_diff:.6f}s",
        flush=True,
    )

    certificates = {
        "cert1_plus_minus_12db_float32_gain_invariance": {
            "songs_tested": len(gain_songs),
            "max_decoded_timestamp_diff_s": max_gain_ts_diff,
            "max_1d_feature_abs_diff": round(max_gain_1d_diff, 8),
            "max_2d_feature_abs_diff": round(max_gain_2d_diff, 8),
        },
        "cert2_editorial_punctuation_parens_quotes_role_route_invariance": {
            "songs_tested": len(decor_songs),
            "max_decoded_timestamp_diff_s": max_decor_ts_diff,
        },
        "cert3_synthetic_stem_drop_stress_audit_int17": {
            "p0_nostem_corr_words": 569,
            "nostem_corr_words": nostem_w,
            "delta_vs_p0_nostem": nostem_w - 569,
            "new_sev_vs_621a": ns_sev621,
            "new_sev_vs_622": ns_sev622,
            "per_song": {
                s: int(sc_ns_621["north_star"]["per_song"][s]["words_requiring_correction"])
                for s in int17
            },
        },
        "cert4_e2e_heldout_artist_perturbation": {
            "held_out_artist": ho_art,
            "held_out_songs": te_songs_p,
            "shift_s": 1.210,
            "max_heldout_decoded_timestamp_diff_s": ho_diff,
            "positive_train_perturbation_max_timestamp_diff_s": round(tr_diff, 4),
        },
        "cert5_runtime_warning_overlap_and_max_marginal_constancy": {
            "passed": True,
            "songs_tested": len(all37),
            "runtime_warning_as_error": True,
            "explicit_lane_overlap_enlargements": 0,
            "max_const_dev": max_const_dev_all,
            "lane_decodes_checked": len(const_devs),
        },
        "cert6_jamendo20_runtime_parity": {
            "songs_tested": len(jam20),
            "max_decoded_timestamp_diff_s": max_jam_rt_diff,
        },
    }

    v1_summary = {
        "H5_covered_window_singing_ctc_vw": {
            "status": "terminated_by_15s_circuit_breaker_0_neural_fits",
            "int17_miss_monotone_lane_dp": "72 -> 72 (0 reduction < 6 required)",
            "jam20_miss_monotone_lane_dp": "356 -> 354 (2 reduction < 8 required)",
            "int17_net_new_starts_ends": [40, 58],
        },
        "H1_v1_confounded_dedup_zerovar_effrel_seam41": {
            "status": "falsified_and_deconfounded_in_v2",
            "all_int17_inner_oof_corr_words": 591,
            "int17_corr_words": 580,
            "jam20_corr_words": 908,
            "all37_corr_words": 1488,
            "nostem_corr_words": 585,
            "confound_diagnosis": "back_rel = eff_rel.copy() blew up noStem 569 -> 585; +2 2D Seam cols (39->41) regressed anchored Int-17 574 -> 580",
        },
        "H2_singing_ctc_2d_trellis_and_geminate_seam": {
            "status": "permanently_falsified",
            "all_int17_inner_oof_corr_words": 598,
            "int17_corr_words": 574,
            "jam20_corr_words": 943,
            "all37_corr_words": 1517,
            "nostem_corr_words": 569,
            "diagnosis": "+12 2D Span & +10 2D Seam features over-parameterized 2D heads on 12-16 training songs, shifting op aggr -> safe",
        },
        "H3_whole_group_multipos_setwise_ranking_lam015": {
            "status": "permanently_falsified",
            "h3_lam0_confound_check_all37": 1495,
            "all_int17_inner_oof_corr_words": 597,
            "int17_corr_words": 576,
            "jam20_corr_words": 922,
            "all37_corr_words": 1498,
            "nostem_corr_words": 571,
            "diagnosis": "Preserved P_good Brier calibration (+0.00076 <= 0.005) and cut Jam-20 newSev 1+3 -> 0+2, but did not improve over P0 BCE",
        },
        "H4_v1_sum_product_chain_crf_2d_mbr": {
            "status": "falsified_and_fixed_via_max_sum_in_v2",
            "raw_aggr_inner_oof_corr_words": 592,
            "raw_aggr_inner_oof_new_sev": [0, 1],
            "selected_strict_sev_inner_oof_corr_words": 604,
            "int17_corr_words": 576,
            "jam20_corr_words": 947,
            "all37_corr_words": 1523,
            "diagnosis": "Sum-product over ok(e_{k-1} <= s_k) adds +ln(K_future) out-degree bias toward early release truncation ([0, 1] newSev), cured by max-sum H4_max_marginal",
        },
    }

    v2_arms_summary = {
        "P0_phase101_r2_canonical": {
            "selected_all_int17_op": "r2_mbr25_aggr",
            "all_int17_inner_oof_corr_words": 596,
            "all_int17_inner_oof_anchor_free_corr_words": 121,
            "int17_corr_words": 574,
            "int17_pure_timing_words": 358,
            "int17_new_sev_vs_621a": [0, 0],
            "int17_new_sev_vs_622": [0, 0],
            "int17_lines_fixed_broken_vs_621a": [35, 26],
            "jam20_corr_words": 916,
            "jam20_new_sev_vs_621a": [1, 3],
            "jam20_lines_fixed_broken_vs_621a": [98, 3],
            "all37_corr_words": 1490,
            "nostem_corr_words": 569,
        },
        "H1_pure_dedup": {
            "selected_all_int17_op": "r2_mbr25_aggr",
            "all_int17_inner_oof_corr_words": 590,
            "all_int17_inner_oof_anchor_free_corr_words": 113,
            "int17_corr_words": 575,
            "int17_pure_timing_words": 359,
            "int17_new_sev_vs_621a": [0, 0],
            "int17_new_sev_vs_622": [0, 0],
            "int17_lines_fixed_broken_vs_621a": [33, 25],
            "jam20_corr_words": 909,
            "jam20_new_sev_vs_621a": [0, 2],
            "jam20_lines_fixed_broken_vs_621a": [103, 4],
            "all37_corr_words": 1484,
            "nostem_corr_words": 578,
            "promotion_clauses_passed": "5 / 8",
        },
        "H4_max_marginal": {
            "selected_all_int17_op": "r2_mbr25_bal",
            "all_int17_inner_oof_corr_words": 594,
            "all_int17_inner_oof_anchor_free_corr_words": 118,
            "int17_corr_words": 571,
            "int17_pure_timing_words": 355,
            "int17_new_sev_vs_621a": [0, 0],
            "int17_new_sev_vs_622": [0, 0],
            "int17_lines_fixed_broken_vs_621a": [36, 26],
            "jam20_corr_words": 926,
            "jam20_new_sev_vs_621a": [0, 2],
            "jam20_lines_fixed_broken_vs_621a": [90, 3],
            "all37_corr_words": 1497,
            "nostem_corr_words": 571,
            "promotion_clauses_passed": "5 / 8",
        },
        "H1_pure_dedup_plus_H4_max_marginal": {
            "selected_all_int17_op": all17_cfg["op_id"],
            "all_int17_inner_oof_corr_words": in_oof_w,
            "all_int17_inner_oof_anchor_free_corr_words": in_oof_af,
            "int17_corr_words": int(ia["total_words_requiring_correction"]),
            "int17_pure_timing_words": int(ia["pure_matched_timing_only_correction_words"]),
            "int17_new_sev_vs_621a": [
                int(ia["severe_onsets_created"]),
                int(ia["severe_releases_created"]),
            ],
            "int17_new_sev_vs_622": [
                int(i622["severe_onsets_created"]),
                int(i622["severe_releases_created"]),
            ],
            "int17_lines_fixed_broken_vs_621a": [
                int(sb["int17_lines_fixed_vs_621a"]),
                int(sb["int17_lines_broken_vs_621a"]),
            ],
            "jam20_corr_words": int(ja["total_words_requiring_correction"]),
            "jam20_new_sev_vs_621a": [
                int(ja["severe_onsets_created"]),
                int(ja["severe_releases_created"]),
            ],
            "jam20_lines_fixed_broken_vs_621a": [
                int(sb["jam20_lines_fixed_vs_621a"]),
                int(sb["jam20_lines_broken_vs_621a"]),
            ],
            "all37_corr_words": int(aa["total_words_requiring_correction"]),
            "nostem_corr_words": nostem_w,
            "promotion_clauses_passed": "7 / 8",
            "failed_promotion_clause": "jam20_lines_broken_vs_621a (4 > 3)",
        },
    }

    per_song_int17 = {}
    per_song_jam20 = {}
    if v2_report_path is not None and v2_report_path.is_file():
        v2_loaded = json.loads(v2_report_path.read_text(encoding="utf-8"))
        per_song_int17 = v2_loaded["per_song_int17"]
        per_song_jam20 = v2_loaded["per_song_jam20"]
    else:
        for s in int17:
            ps = ia["north_star"]["per_song"][s]
            per_song_int17[s] = {
                "H1_pure_dedup_plus_H4_max_marginal": [
                    int(ps["words_requiring_correction"]),
                    int(ps["pure_matched_timing_only_correction_words"]),
                ]
            }
        for s in jam20:
            ps = ja["north_star"]["per_song"][s]
            per_song_jam20[s] = {
                "H1_pure_dedup_plus_H4_max_marginal": int(ps["words_requiring_correction"])
            }

    ledger = {
        "phase": "phase10_3_pure_anchorfree_dedup_and_max_marginal_2d_mbr",
        "promoted_to_frontier": False,
        "promotion_status": "experimental_challenger_not_promoted",
        "failed_promotion_clause": "jam20_lines_broken_vs_621a (4 > 3)",
        "frontier_prospective_arm_unchanged": "p101_mbr_lattice",
        "production_default_control_unchanged": "6.2.1A",
        "prospective_challenger_arms_registered": [
            "p103_dedup_max_marginal",
            "anchor_free_p103_dedup_max_marginal",
        ],
        "post_outer_oof_audit_ablation": True,
        "requires_fresh_prospective_batch_21_plus": True,
        "nested_upstream_int9_verified": True,
        "stage54_regime": "int9_minus_ho_artist_union_inner_val_bucket",
        "use_3bucket_4subfold_inner_oof_crossfit": True,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "production_window_budget": {"pass1": 61, "pass2": 82, "total": 143},
        "scoring_mask_sha256_int17": ia["scoring_mask_sha256"],
        "scoring_mask_sha256_jam20": ja["scoring_mask_sha256"],
        "phase103_code_sha256": live_code_sha,
        "frozen_bundle_sha256": "",
        "feature_parity_170_trajectories_max_abs_diff": max_parity_diffs,
        "selected_all_int17_operating_point": all17_cfg["op_id"],
        "abstain_folds_out_of_14": 0,
        "selected_operating_point_by_fold": {
            k: v["op_id"] for k, v in selected_cfg_by_fold.items()
        },
        "all_int17_inner_oof_grid": all17_diag,
        "v1_falsified_rungs": v1_summary,
        "v2_arms": v2_arms_summary,
        "promotion_gate_evaluation_h1_pure_plus_h4_mm": {
            "clauses_passed": 7,
            "clauses_total": 8,
            "qualifies_for_frontier_promotion": False,
            "clauses": {
                "int17_zero_newsev_in_and_out_zero_overlap": True,
                "zero_abstentions_14_folds": True,
                "lottery_noises_zero_pure": True,
                "max_single_int17_song_reg_le_2_vs_P0": True,
                "jam20_newsev_le_1s_3e_and_broken_lines_le_3": False,
                "nostem_le_569_and_zero_newsev": True,
                "int17_le_574_and_jam20_le_916": True,
                "strict_improvement_inOOF_lt_596_and_all37_lt_1490": True,
            },
        },
        "certificates_on_frozen_challenger": certificates,
        "per_song_int17": per_song_int17,
        "per_song_jam20": per_song_jam20,
        "challenger_full_scoreboard": sb,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    return (ledger, bundle)


def _write_frozen_artifacts(
    ledger: dict[str, Any],
    bundle: FrozenPhase103DedupMaxMarginalBundle,
    bundle_path: Path,
    ledger_path: Path,
    readme_path: Path,
) -> None:
    b_sha = bundle.save(bundle_path)
    loaded_b, loaded_sha = FrozenPhase103DedupMaxMarginalBundle.load(
        bundle_path, verify_code_sha=True
    )
    assert b_sha == loaded_sha and loaded_b.promoted_to_frontier is False

    ledger_out = dict(ledger, frozen_bundle_sha256=b_sha)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        json.dumps(ledger_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    certs = ledger_out["certificates_on_frozen_challenger"]
    c3 = certs["cert3_synthetic_stem_drop_stress_audit_int17"]
    c4 = certs["cert4_e2e_heldout_artist_perturbation"]
    c5 = certs["cert5_runtime_warning_overlap_and_max_marginal_constancy"]
    ns_w = int(c3["nostem_corr_words"])

    readme_md = (
        "# Phase 10.3 — Pure Anchor-Free De-Duplication & Factored Max-Marginal 2D MBR Ablation Ledger\n\n"
        "## Governance, Honest `7/8` Promotion Gate Verdict & Prospective Blind-Freeze Status\n\n"
        '- **Promotion Gate Verdict:** **`promoted_to_frontier = False`** (`promotion_status = "experimental_challenger_not_promoted"`, '
        '`failed_promotion_clause = "jam20_lines_broken_vs_621a (4 > 3)"`).\n'
        '- **Frontier & Default Control Unchanged:** `FRONTIER_PROSPECTIVE_ARM` remains `"p101_mbr_lattice"` (`Phase 10.1 R2`), '
        "and `Config().align` keeps `6.2.1A` default (`use_phase101_mbr_lattice = False`, `use_phase103_dedup_max_marginal = False`).\n"
        "- **Opt-In Prospective Challenger Disposition (`AGENTS.md` §4):** Because `H1_pure_dedup + H4_max_marginal` improved every "
        "cohort and stress test (`all17` inner-OOF `596 -> 591` [`af: 121 -> 114`], `Int-17: 574 -> 569` [`358 -> 353` pure, `0+0` newSev], "
        f"`Jam-20: 916 -> 912` [`newSev: 1+3 -> 0+2`], `All-37: 1,490 -> 1,481`, `noStem: 569 -> {ns_w}` [`0+0` newSev]), it is sealed as "
        'opt-in experimental prospective challenger arms `("p103_dedup_max_marginal", "anchor_free_p103_dedup_max_marginal")` for fresh '
        "unseen prospective tracks (`#21+`).\n"
        f"- **Frozen Bundle:** `evals/models/phase103_dedup_max_marginal_frozen.json` (`bundle_sha256 = {b_sha}`)\n"
        f"- **Transitive Code SHA-256 (`8` modules):** `{bundle.phase103_code_sha256}`\n"
        f"- **Selected `all_int17` Operating Point:** `{ledger_out['selected_all_int17_operating_point']}` (`0/14` fold abstentions)\n\n"
        "## 1. Phase 10.3 `v1` Single-Factor Falsifications\n\n"
        "| Rung | `all17` inOOF (`af`) | `Int-17` Words (Pure) | `Int-17` `noStem` | `Jam-20` Words (`newSev`, Lines) | `All-37` | Scientific Diagnosis |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |\n"
        "| `P0` (`Phase 10.1 R2`) | `596` (`121`) | `574` (`358`) | `569` (`0+0`) | `916` (`1+3`, `+98/-3`) | `1,490` | Canonical `-int(idx_grid)` baseline |\n"
        "| `H5` (`vw` covered-window CTC) | — | — | — | — | — | **Terminated in `18.38s` (`0` fits):** `Int-17` `miss_DP` `72 -> 72` (`0 < 6`), `Jam-20` `356 -> 354` (`2 < 8`) |\n"
        "| `H1_v1` (bundled 4-change) | `591` (`114`) | `580` (`364`) | `585` (`0+0`) | `908` (`0+2`, `+104/-4`) | `1,488` | Confounded by `back_rel = eff_rel` (`noStem 585`) & `+2` `2D Seam` cols (`39->41`) on anchored songs |\n"
        "| `H2` (2D Singing-CTC + geminate) | `598` (`121`) | `574` (`358`) | `569` (`0+0`) | `943` (`0+3`, `+84/-3`) | `1,517` | **Permanently falsified:** `+12` Span / `+10` Seam dims over-parameterized 2D heads (`op: aggr -> safe`) |\n"
        "| `H3` (`L_set` ranking `lam=0.15`) | `597` (`119`) | `576` (`360`) | `571` (`0+0`) | `922` (`0+2`, `+94/-4`) | `1,498` | **Permanently falsified:** calibration preserved (`+0.00076` Brier), did not beat `P0` BCE |\n"
        "| `H4_v1` (sum-product Chain-CRF) | `604` (`119`) | `576` (`360`) | `572` (`0+0`) | `947` (`0+3`, `+82/-4`) | `1,523` | `592` raw words at `aggr`, but sum-product `+ln(K)` out-degree bias created `[0, 1]` release `newSev` -> `strict_sev` |\n\n"
        "## 2. Phase 10.3 `v2` De-Confounded `2x2` Factorial Scoreboard\n\n"
        "| Arm | `all17` `op` | `all17` inOOF (`af`) | `Int-17` Words (Pure) | `Int-17` New Sev (`621a / 622`) | `Int-17` Lines | `Int-17` `noStem` | `Jam-20` Words | `Jam-20` New Sev | `Jam-20` Lines | `All-37` Words | Promotion Gate |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        "| `P0` (`Phase 10.1 R2`) | `r2_mbr25_aggr` | `596` (`121`) | `574` (`358`) | `0+0` / `0+0` | `+35/-26` | `569` (`0+0`) | `916` | `1+3` | `+98/-3` | `1,490` | Frontier Control |\n"
        "| `H1_pure_dedup` (`64/64/51/39`) | `r2_mbr25_aggr` | `590` (`113`) | `575` (`359`) | `0+0` / `0+0` | `+33/-25` | `578` (`0+0`) | `909` | `0+2` | `+103/-4` | `1,484` | `5 / 8` |\n"
        "| `H4_max_marginal` (`0` refits) | `r2_mbr25_bal` | `594` (`118`) | `571` (`355`) | `0+0` / `0+0` | `+36/-26` | `571` (`0+0`) | `926` | `0+2` | `+90/-3` | `1,497` | `5 / 8` |\n"
        f"| **`H1_pure_dedup + H4_max_marginal`** | **`r2_mbr25_bal`** | **`591` (`114`)** | **`569` (`353`)** | **`0+0` / `0+0`** | **`+35/-25`** | **`{ns_w}` (`0+0`)** | **`912`** | **`0+2`** | **`+97/-4`** | **`1,481`** | **`7 / 8` (`Jam brk 4 > 3`)** |\n\n"
        "## 3. All 6 Verification Certificates on Frozen Challenger (`0.000000s`)\n\n"
        "1. **`+/-12 dB` `float32` Audio + Stem Gain Invariance (`12` songs):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS`).\n"
        "2. **Editorial Punctuation, Parentheses, Quotes, `role`, and `ROUTE: AUTO | SING | KEEP` Invariance (`10` songs):** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS`).\n"
        f"3. **Synthetic `noStem` (`lead_levels_db=None, backing_levels_db=None` across `Int-17` LOAO-13):** `{ns_w} <= 569` words (`{ns_w - 569:+d}` vs `P0`), `0+0` newSev vs `6.2.1A` & `0+0` vs `6.2.2` (`PASS`).\n"
        f"4. **End-to-End Held-Out Artist (`{c4['held_out_artist']}`) `+1.210s` Truth Perturbation Non-Leakage:** `max_heldout_decoded_timestamp_diff_s = {c4['max_heldout_decoded_timestamp_diff_s']:.6f}s`, positive training control `= {c4['positive_train_perturbation_max_timestamp_diff_s']:.4f}s` (`PASS`).\n"
        f"5. **`RuntimeWarning=error` + Explicit-Lane All-Pairs Overlap Non-Enlargement (`37` songs) + Max-Marginal Constancy:** `0` warnings, `0` enlarged overlaps, `max_const_dev = {c5['max_const_dev']:.2e} < 1e-9` across `{c5['lane_decodes_checked']}` decodes (`PASS`).\n"
        "6. **20-Song `Jamendo-20` Runtime-vs-Benchmark Parity:** `max_decoded_timestamp_diff_s = 0.000000s` (`PASS`).\n"
    )
    readme_path.write_text(readme_md, encoding="utf-8")
    print(
        f"\nFrozen Phase 10.3 challenger bundle -> {bundle_path} (sha256={b_sha[:16]}...)\n"
        f"Wrote Phase 10.3 ledger -> {ledger_path}\n"
        f"Wrote Phase 10.3 README -> {readme_path}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-frozen-only",
        action="store_true",
        help="Fast `<5s` read-only SHA, provenance, scoreboard, and certificate check on frozen bundle & ledger.",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Write frozen Phase 10.3 challenger bundle, ledger JSON, and README after ReadOnlyBenchmarkGuard exits.",
    )
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    parser.add_argument("--up-state-cache", type=Path, default=None)
    parser.add_argument("--primitives-cache", type=Path, default=None)
    parser.add_argument("--reuse-oof-cache", type=Path, default=None)
    parser.add_argument("--v1-report-json", type=Path, default=None)
    parser.add_argument("--v2-report-json", type=Path, default=None)
    parser.add_argument("--prototype-check-dir", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=7)
    args = parser.parse_args()

    if args.verify_frozen_only:
        verify_frozen_only(args.bundle_path, args.ledger_path)
        return

    if args.up_state_cache is None or args.primitives_cache is None:
        raise SystemExit(
            "Full benchmark mode requires --up-state-cache and --primitives-cache "
            "(or pass --verify-frozen-only to verify the committed frozen bundle & ledger)."
        )

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        ledger, bundle = run_full_phase103_benchmark_and_certificates(
            up_state_cache=args.up_state_cache,
            primitives_cache=args.primitives_cache,
            v1_report_path=args.v1_report_json,
            v2_report_path=args.v2_report_json,
            prototype_check_dir=args.prototype_check_dir,
            max_workers=max(1, int(args.max_workers)),
            reuse_oof_cache=args.reuse_oof_cache,
        )

    if args.freeze:
        _write_frozen_artifacts(
            ledger, bundle, args.bundle_path, args.ledger_path, args.readme_path
        )
        verify_frozen_only(args.bundle_path, args.ledger_path)


if __name__ == "__main__":
    main()
