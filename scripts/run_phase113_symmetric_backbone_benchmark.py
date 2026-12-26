#!/usr/bin/env python3
"""Phase 11.3 — Clean-Room `Lever 2` (`M_sym_abs` `1D -> 2D` Multi-Partner CTC DP Fix) + De-Coupled `M_pair` + `Phase 11.1 Pillar B` 37-Song Benchmark & Ledger Runner.

Executes strictly under `ReadOnlyBenchmarkGuard` (`$0.00` cloud spend, 100% local CPU) and writes:
- `evals/runs/phase113_symmetric_backbone/phase113_ledger.json`
- `evals/runs/phase113_symmetric_backbone/README.md`

Evaluates and verifies:
1. Bit-exact prior-phase parity across all 37 songs:
   - `6.2.1A` (`689 / 1,281 / 1,970`)
   - `Phase 10.5` (`Int-17 = 569 [353p]`, `Jam-20 = 915`, `All-37 = 1,484`, `0.000000s` identity when disabled)
   - `Phase 11.1 Pillar B` (`566 / 912 / 1,478`)
   - `Phase 11.2 Promoted` (`568 / 899 / 1,467`) and `Phase 11.2 + Phase 11.1 Pillar B` (`565 / 896 / 1,461`)
2. Strict `Int-17` `13`-outer × `3`-inner nested artist cross-fitting (`jamendolyrics_used_in_training = False`,
   strict ZERO-TOUCH `Jamendo-20` protocol) across all Phase 11.3 arms:
   - `p113_dpfix_pb` (`L2_v1_dpFix_a50 + Phase 11.1 Pillar B`, `+0` new features/hyperparams)
   - `p113_dpfix_nested_noint_pb` (`L2_v1_dpFix_a50 + Nested M_pair(no_int) + Phase 11.1 Pillar B`)
   - `p113_dpfix_nested_int_pb` (`L2_v1_dpFix_a50 + Nested M_pair(int) + Phase 11.1 Pillar B`)
   - `p113_dpfix_absust_a35_pb` (`L2_v1_dpFix_abSust_a35 + Phase 11.1 Pillar B`)
   - Standalone rows WITHOUT Pillar B (`p113_dpfix_standalone`, `p113_dpfix_nested_noint_standalone`,
     `p113_dpfix_nested_int_standalone`, `p113_dpfix_absust_a35_standalone`)
   - Transparent ablation row `p113_dpfix_fixed_int_w35_pb` (NEVER promoted over nested)
3. Automatic honest evaluation of the pre-registered `8/8` Promotion & Subtraction Gate and
   deterministic Promotion Priority Ladder (executed ONCE zero-touch on `Jamendo-20`).
4. Full North Star song-level distribution (`0-corr`, `matched-zero`, `<=2`, `<=5`, `6-10`, `11+`) and
   per-song W/T/L across all 37 songs.
5. All 6 Mandatory Verification Certificates across `37 / 37` songs:
   - Cert 1: `±12 dB` + arbitrary `(-7.35, +3.37 dB)` stale-floor (opposite-sign + same-sign + `noStem`)
     AND end-to-end sync `±12 dB` gain invariance (`max_decoded_diff = 0.000000s`).
   - Cert 2: Symmetric + asymmetric (`lines`-only) editorial/parens/quotes/`role`/`ROUTE`/`singer` invariance (`0.000000s`).
   - Cert 3: `(0, 0)` explicit-lane overlap non-enlargement + `preflight.py` + `RuntimeWarning=error` + max-marginal constancy (`< 1e-9`).
   - Cert 4: Full All-37 synthetic `noStem` stress audit (`Int-17` + `Jam-20`, reporting exact `newSev` vs `6.2.1A`, `10.5`, AND `P10.5 noStem`).
   - Cert 5: End-to-end held-out artist perturbation (`sweet trip` AND active fold `ear`, `+1.210s`) = `0.000000s` held-out diff + positive train control `> 0.0s`.
   - Cert 6: Base-Blindness Contract (`base`/`corrob`/`621a`/row-order permuted -> `0.000000` max diff on `x_sym` for both `dpFix` and `abSust`).
6. Bonus zero-tuning read-only check on `/Users/aseo/deepcuts/Alvvays - Bored in Bristol (Mixed Lattice)`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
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
    P0_PER_SONG_INT17,
    _decode_one_song_prod,
    make_phase105_operating_grid,
)

from deepcuts.clean_evidence_viterbi import partition_inner_artist_folds  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    _lines_preserve_explicit_lane_non_enlargement,
    _predict_ensemble_dual,
    apply_phase101_endpoint_array_to_lines,
    fit_phase101_marginal_and_severe_heads,
    match_line_local_and_merged_targets,
    perturb_clip_doc_boundaries,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
    update_phase101_ss_marginal_columns,
)
from deepcuts.phase103_dedup_max_marginal import (  # noqa: E402
    build_phase103_dedup_features_from_primitives,
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
)
from deepcuts.phase105_zero_encoder_damping import (  # noqa: E402
    FrozenPhase105ZeroEncoderDampingBundle,
    prepare_phase105_song_inference_state,
)
from deepcuts.phase111_release_physics import (  # noqa: E402
    Phase111ReleasePhysicsConfig,
    apply_phase111_release_physics,
    extract_phase111_acoustic_signals,
)
from deepcuts.phase112_symmetric_boundary_scoring import (  # noqa: E402
    PHASE112_PAIRWISE_LOAO_GRID,
    build_phase112_symmetric_features,
    decode_phase112_symmetric_viterbi,
    extract_phase112_precomputed_signals,
    fit_phase112_pairwise_heads,
    predict_phase112_pairwise_probabilities,
)
from deepcuts.phase113_symmetric_backbone import (  # noqa: E402
    PHASE113_PAIRWISE_LOAO_GRID,
    Phase113SymmetricBackboneConfig,
    build_phase113_symmetric_features,
    compute_phase113_symmetric_backbone_code_sha256,
    compute_phase113_transitive_code_sha256,
    decode_phase113_symmetric_backbone_viterbi,
    fit_phase113_pairwise_heads,
    fit_phase113_sym_abs_1d2d_heads,
    predict_phase113_pairwise_probabilities,
    predict_phase113_sym_abs_marginal_probabilities,
)
from deepcuts.preflight import _check_structural_integrity  # noqa: E402
from deepcuts.research_harness import (  # noqa: E402
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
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
DEFAULT_P112_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase112_symmetric_boundary_scoring" / "phase112_ledger.json"
)
DEFAULT_P105_BUNDLE_PATH = (
    REPO_ROOT / "evals" / "models" / "phase105_zero_encoder_damping_frozen.json"
)
DEFAULT_BORED_IN_BRISTOL_DIR = Path(
    "/Users/aseo/deepcuts/Alvvays - Bored in Bristol (Mixed Lattice)"
)
DEFAULT_OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase113_symmetric_backbone"
DEFAULT_LEDGER_PATH = DEFAULT_OUT_DIR / "phase113_ledger.json"
DEFAULT_README_PATH = DEFAULT_OUT_DIR / "README.md"

_PB_CFG = Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=True)
_G: dict[str, Any] = {}


def _compute_ledger_payload_sha256(ledger: dict[str, Any]) -> str:
    core = {k: v for k, v in ledger.items() if k != "ledger_payload_sha256"}
    canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(canon).hexdigest()


def _decorate_lines_with_singer(lines: list[Line], idx_seed: int) -> list[Line]:
    routes = ("auto", "sing", "keep")
    word_roles = ("lead", "backing", None)
    line_roles = ("lead", "backing", "mixed", None)
    singers = ("singer_a", "singer_b", "chorus", None)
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
                    "singer": singers[(li + idx_seed) % len(singers)],
                }
            )
        )
    return out


def _song_level_distribution(per_song_counts: list[int], matched_zero: int) -> dict[str, int]:
    return {
        "zero_corr": sum(1 for c in per_song_counts if c == 0),
        "matched_zero": int(matched_zero),
        "le_2": sum(1 for c in per_song_counts if c <= 2),
        "le_5": sum(1 for c in per_song_counts if c <= 5),
        "bucket_6_10": sum(1 for c in per_song_counts if 6 <= c <= 10),
        "bucket_11_plus": sum(1 for c in per_song_counts if c >= 11),
    }


def _decode_one_song_p113(
    ra: dict[str, Any],
    ep: dict[str, Any],
    base_94a: list[Line],
    raw_82ab: list[Line],
    has_anc: bool,
    slug_proj: str | None,
    cfg_105: dict[str, Any],
    *,
    pair_preds: dict[str, Any] | None = None,
    enable_pairwise_margin: bool = False,
    w_pair_s: float = 0.0,
    tau_pair_s: float = 0.35,
    w_pair_e: float = 0.0,
    tau_pair_e: float = 0.35,
    out_diag: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[Line], list[Line]]:
    arr = decode_phase113_symmetric_backbone_viterbi(
        ra,
        ep["p_marg"],
        ep["ss_meta"],
        ep["ss_preds"],
        pair_preds=pair_preds,
        enable_pairwise_margin=enable_pairwise_margin,
        w_pair_s=w_pair_s,
        tau_pair_s=tau_pair_s,
        w_pair_e=w_pair_e,
        tau_pair_e=tau_pair_e,
        has_machine_anchors=has_anc,
        abstain_to_621a=bool(cfg_105["abstain_to_621a"]),
        eta_mbr=float(cfg_105["eta_mbr"]),
        mbr_sharpness=float(cfg_105["mbr_sharpness"]),
        clone_bw_ms=float(cfg_105["clone_bw_ms"]),
        alpha_span_post=float(cfg_105["alpha_span_post"]),
        lam_1d=float(cfg_105["lam_1d"]),
        gamma_span=float(cfg_105["gamma_span"]),
        harm_beta_span=float(cfg_105["harm_beta_span"]),
        harm_beta_s=float(cfg_105["harm_beta_s"]),
        harm_beta_e=float(cfg_105["harm_beta_e"]),
        beta_sev_s=float(cfg_105["beta_sev_s"]),
        beta_sev_e=float(cfg_105["beta_sev_e"]),
        abandoned_vo_hinge_s=float(cfg_105["abandoned_vo_hinge_s"]),
        abandoned_vo_hinge_e=float(cfg_105["abandoned_vo_hinge_e"]),
        tau_anchored=float(cfg_105["tau_anchored"]),
        tau_anchor_free=float(cfg_105["tau_anchor_free"]),
        tau_vocable_bonus=float(cfg_105["tau_vocable_bonus"]),
        gamma_seam=float(cfg_105["gamma_seam"]),
        harm_beta_seam=float(cfg_105["harm_beta_seam"]),
        kappa_corrob_vo=float(cfg_105["kappa_corrob_vo"]),
        mm_beta_pen=0.5,
        mm_beta_seam=1.0,
        eta_coh_nonbase=float(cfg_105.get("eta_coh_nonbase", 0.14)),
        coh_tol_ms=int(cfg_105.get("coh_tol_ms", 25)),
        c0_ac_mult=float(cfg_105.get("c0_ac_mult", 0.50)),
        eta_c0_pen=float(cfg_105.get("eta_c0_pen", 0.035)),
        out_diag=out_diag,
    )
    unproj = apply_phase101_endpoint_array_to_lines(base_94a, arr)
    assert _lines_preserve_explicit_lane_non_enlargement(raw_82ab, unproj)
    return (arr, unproj, p10_bench._project_song_lines(slug_proj, unproj))


def _apply_pillar_b_song(
    unproj: list[Line],
    raw_82ab: list[Line],
    meta_s: dict[str, Any],
    up_s: dict[str, Any],
    sig_111: dict[str, Any],
    slug_proj: str | None,
    *,
    is_nostem: bool = False,
) -> tuple[list[Line], list[Line]]:
    res = apply_phase111_release_physics(
        unproj,
        meta_s["prof"],
        full_nano_lines=meta_s["full_nano"],
        asr_doc=meta_s["asr_doc"],
        selected_windows=up_s["sel_wins"],
        lead_levels_db=None if is_nostem else meta_s["lf_levels"],
        backing_levels_db=None if is_nostem else meta_s["bk_levels"],
        stem_frame_s=0.05 if is_nostem else float(meta_s["lf_fs"]),
        config=_PB_CFG,
        precomputed_signals=sig_111,
    )
    assert _lines_preserve_explicit_lane_non_enlargement(raw_82ab, res.lines)
    return (res.lines, p10_bench._project_song_lines(slug_proj, res.lines))


def _build_sh_worker(item: tuple[str, str]) -> tuple[tuple[str, str], Any]:
    s_f, hk_f = item
    m = _G["meta_37"][s_f]
    prim = _G["prim_needed"][(s_f, hk_f)]
    sig_s = _G["sigs_37"][s_f]
    ra, rr, l622 = build_phase103_dedup_features_from_primitives(
        prim,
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
    sy113 = build_phase113_symmetric_features(
        ra,
        m["prof"],
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
        precomputed_signals=sig_s,
        include_abandoned_sustain_view=True,
    )
    # Also build compact Phase 11.2 pair_no_int features ONLY for live Phase 11.2 parity verification (1,467 / 1,461)
    sy112_full = build_phase112_symmetric_features(
        ra,
        m["prof"],
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
        precomputed_signals=sig_s,
    )
    sy112_pair = {
        "S_pair_meta": sy112_full["S_pair_meta"],
        "S_pair_X_no_int": sy112_full["S_pair_X_no_int"],
        "E_pair_meta": sy112_full["E_pair_meta"],
        "E_pair_X_no_int": sy112_full["E_pair_X_no_int"],
    }
    return ((s_f, hk_f), (ra, rr, l622, ss_t, sy113, sy112_pair))


def _build_nostem_worker(s: str) -> tuple[str, Any]:
    m = _G["meta_37"][s]
    hk = _G["loao_h"][s] if s in _G["loao_h"] else _G["jam_h"][s]
    fold_key = canonical_artist_fold(s) if s in _G["int17_set"] else "all_int17"
    mh_f, svh_f, ph_f = _G["heads_by_fold"][fold_key]
    ra_n, rr_n, _ = build_phase103_dedup_features_from_primitives(
        _G["prim_needed"][(s, hk)],
        m["prof"],
        lead_levels_db=None,
        backing_levels_db=None,
        stem_frame_s=0.05,
    )
    pm_n = predict_phase101_marginal_and_severe_probabilities(
        mh_f, svh_f, ra_n, rr_n, alpha_rel=0.50
    )
    ss_n = build_phase103_dedup_span_and_seam_tensors(
        ra_n, pm_n, m["prof"], lead_levels_db=None, backing_levels_db=None, stem_frame_s=0.05
    )
    ep_n = {
        "p_marg": pm_n,
        "ss_meta": {
            "span_meta": ss_n["span_meta"],
            "span_slices": ss_n["span_slices"],
            "seam_meta": ss_n["seam_meta"],
            "seam_slices": ss_n["seam_slices"],
        },
        "ss_preds": predict_phase101_span_and_seam_probabilities(ph_f[0], ph_f[1], ss_n),
    }
    sy113_n = build_phase113_symmetric_features(
        ra_n,
        m["prof"],
        lead_levels_db=None,
        backing_levels_db=None,
        stem_frame_s=0.05,
        precomputed_signals=_G["sigs_ns_37"][s],
        include_abandoned_sustain_view=True,
    )
    sy112_n_full = build_phase112_symmetric_features(
        ra_n,
        m["prof"],
        lead_levels_db=None,
        backing_levels_db=None,
        stem_frame_s=0.05,
        precomputed_signals=_G["sigs_ns_37"][s],
    )
    sy112_n_pair = {
        "S_pair_meta": sy112_n_full["S_pair_meta"],
        "S_pair_X_no_int": sy112_n_full["S_pair_X_no_int"],
        "E_pair_meta": sy112_n_full["E_pair_meta"],
        "E_pair_X_no_int": sy112_n_full["E_pair_X_no_int"],
    }
    return (s, (ra_n, rr_n, ss_n, ep_n, sy113_n, sy112_n_pair))


def _precompute_inner_p101_for_fold(
    in_folds: Sequence[tuple[list[str], list[str]]],
    in_fold_recs: Sequence[
        tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]
    ],
    recs_tr: Mapping[str, dict[str, Any]],
    rel_tr: Mapping[str, dict[str, Any]],
    *,
    inner_seeds: int = 2,
) -> dict[str, dict[str, Any]]:
    """Precompute inner 3-fold Phase 10.1 (rel/abs/sev) predictions ONCE per outer fold."""
    out: dict[str, dict[str, Any]] = {}
    for h_i, (in_tr, val_b) in enumerate(in_folds):
        ra_h, rr_h, _ = in_fold_recs[h_i]
        mh_sub, svh_sub = fit_phase101_marginal_and_severe_heads(
            dict(ra_h), dict(rr_h), list(in_tr), seeds=inner_seeds
        )
        for sv in val_b:
            pm_tr = predict_phase101_marginal_and_severe_probabilities(
                mh_sub, svh_sub, recs_tr[sv], rel_tr[sv], alpha_rel=0.50
            )
            sg_rel_tr, _ = _predict_ensemble_dual(mh_sub[2], rel_tr[sv]["S"][2])
            eg_rel_tr, _ = _predict_ensemble_dual(mh_sub[3], rel_tr[sv]["E"][2])

            pm_val = predict_phase101_marginal_and_severe_probabilities(
                mh_sub, svh_sub, ra_h[sv], rr_h[sv], alpha_rel=0.50
            )
            sg_rel_val, _ = _predict_ensemble_dual(mh_sub[2], rr_h[sv]["S"][2])
            eg_rel_val, _ = _predict_ensemble_dual(mh_sub[3], rr_h[sv]["E"][2])
            out[sv] = {
                "pm_tr": pm_tr,
                "sg_rel_tr": sg_rel_tr,
                "eg_rel_tr": eg_rel_tr,
                "pm_val": pm_val,
                "sg_rel_val": sg_rel_val,
                "eg_rel_val": eg_rel_val,
            }
    return out


def _train_fold_worker(f_tag: str) -> dict[str, Any]:
    int17 = _G["int17"]
    jam20 = _G["jam20"]
    a9_set = _G["a9_set"]
    hash_by_e9_song = _G["hash_by_e9_song"]
    loao_h = _G["loao_h"]
    jam_h = _G["jam_h"]
    fa = _G["fa"]
    fr = _G["fr"]
    sym113 = _G["sym113"]
    sym112_p = _G["sym112_p"]
    ss_by_id = _G["ss_by_id"]
    fa_ns = _G["fa_ns"]
    fr_ns = _G["fr_ns"]
    sym113_ns = _G["sym113_ns"]
    sym112_p_ns = _G["sym112_p_ns"]
    ss_ns = _G["ss_ns"]
    heads_by_fold = _G["heads_by_fold"]

    if f_tag == "all_int17":
        tr_s = list(int17)
        te_s = list(jam20)
    else:
        tr_s = [s for s in int17 if canonical_artist_fold(s) != f_tag]
        te_s = [s for s in int17 if canonical_artist_fold(s) == f_tag]

    # Strict zero-touch Jamendo-20 assertion
    assert all(s in int17 for s in tr_s), f"Jamendo song leaked into train fold {f_tag}!"

    tr_hm, te_hm, in_hms, val_hm = p10_bench._resolve_fold_hashes(
        f_tag, tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    recs_tr = {s: fa[(s, tr_hm[s])] for s in tr_s}
    rel_tr = {s: fr[(s, tr_hm[s])] for s in tr_s}
    sym_tr = {s: sym113[(s, tr_hm[s])] for s in tr_s}
    sym112_tr = {s: sym112_p[(s, tr_hm[s])] for s in tr_s}

    in_folds = partition_inner_artist_folds(tr_s, canonical_artist_fold, n_folds=3)
    in_fold_recs = [
        (
            {s: fa[(s, in_hms[h_i][s])] for s in tr_s},
            {s: fr[(s, in_hms[h_i][s])] for s in tr_s},
            {s: sym113[(s, in_hms[h_i][s])] for s in tr_s},
        )
        for h_i in range(len(in_folds))
    ]
    pre_p101 = _precompute_inner_p101_for_fold(
        in_folds, in_fold_recs, recs_tr, rel_tr, inner_seeds=2
    )

    # 1. Core Phase 11.3 Backbone: L2_v1_dpFix_a50 (+ strict inner-OOF L2 for de-coupled M_pair)
    dpfix_res = fit_phase113_sym_abs_1d2d_heads(
        recs_tr,
        rel_tr,
        sym_tr,
        tr_s,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        alpha_sym_abs=0.50,
        enable_abandoned_sustain_feat=False,
        seeds=4,
        inner_seeds=2,
        inner_fold_recs=in_fold_recs,
        ss_templates_by_rec_id=ss_by_id,
        precomputed_inner_p101=pre_p101,
        return_inner_oof_l2=True,
    )
    assert len(dpfix_res) == 3
    dpfix_abs_heads, dpfix_pair_heads, tr_oof_l2_dpfix = dpfix_res

    # 2. Backup standalone-0+0 arm: L2_v1_dpFix_abSust_a35 (reuses pre_p101!)
    absust_res = fit_phase113_sym_abs_1d2d_heads(
        recs_tr,
        rel_tr,
        sym_tr,
        tr_s,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        alpha_sym_abs=0.35,
        enable_abandoned_sustain_feat=True,
        seeds=4,
        inner_seeds=2,
        inner_fold_recs=in_fold_recs,
        ss_templates_by_rec_id=ss_by_id,
        precomputed_inner_p101=pre_p101,
        return_inner_oof_l2=False,
    )
    assert len(absust_res) == 2
    absust_abs_heads, absust_pair_heads = absust_res

    # 3. De-coupled M_pair (no_int & int) on Phase 11.3 dpFix features + inner 3-fold OOF on val_hm
    pair_ni_heads = fit_phase113_pairwise_heads(
        recs_tr, sym_tr, tr_s, use_interval_physics=False, seeds=4
    )
    pair_int_heads = fit_phase113_pairwise_heads(
        recs_tr, sym_tr, tr_s, use_interval_physics=True, seeds=4
    )
    # Also Phase 11.2 parity heads (no_int) to verify exact 1,467 / 1,461 live parity
    p112_ni_heads = fit_phase112_pairwise_heads(
        recs_tr, sym112_tr, tr_s, use_interval_physics=False, seeds=4
    )

    in_oof_ni: dict[str, dict[str, Any]] = {}
    in_oof_int: dict[str, dict[str, Any]] = {}
    in_oof_p112_ni: dict[str, dict[str, Any]] = {}
    for h_i, (in_tr, val_b) in enumerate(in_folds):
        ra_h, _, sy_h = in_fold_recs[h_i]
        sy112_h = {s: sym112_p[(s, in_hms[h_i][s])] for s in tr_s}
        m_ni_h = fit_phase113_pairwise_heads(
            ra_h, sy_h, list(in_tr), use_interval_physics=False, seeds=4
        )
        m_int_h = fit_phase113_pairwise_heads(
            ra_h, sy_h, list(in_tr), use_interval_physics=True, seeds=4
        )
        m_p112_h = fit_phase112_pairwise_heads(
            ra_h, sy112_h, list(in_tr), use_interval_physics=False, seeds=4
        )
        for sv in val_b:
            sf_v = sym113[(sv, val_hm[sv])]
            in_oof_ni[sv] = predict_phase113_pairwise_probabilities(
                m_ni_h, sf_v, use_interval_physics=False
            )
            in_oof_int[sv] = predict_phase113_pairwise_probabilities(
                m_int_h, sf_v, use_interval_physics=True
            )
            in_oof_p112_ni[sv] = predict_phase112_pairwise_probabilities(
                m_p112_h, sym112_p[(sv, val_hm[sv])], use_interval_physics=False
            )

    mh_105, svh_105, _ = heads_by_fold[f_tag]
    te_out: dict[str, Any] = {}
    te_ns_out: dict[str, Any] = {}
    for s in te_s:
        for is_ns in (False, True):
            ra_t = fa_ns[s] if is_ns else fa[(s, te_hm[s])]
            rr_t = fr_ns[s] if is_ns else fr[(s, te_hm[s])]
            sf_t = sym113_ns[s] if is_ns else sym113[(s, te_hm[s])]
            sf112_t = sym112_p_ns[s] if is_ns else sym112_p[(s, te_hm[s])]
            ss_tmpl = ss_ns[s] if is_ns else ss_by_id[id(ra_t)]

            pm_dp = predict_phase113_sym_abs_marginal_probabilities(
                dpfix_abs_heads,
                mh_105,
                svh_105,
                ra_t,
                rr_t,
                sf_t,
                alpha_sym_abs=0.50,
                enable_abandoned_sustain_feat=False,
            )
            ss_dp = update_phase101_ss_marginal_columns(ss_tmpl, ra_t, pm_dp)
            ep_dp = {
                "p_marg": pm_dp,
                "ss_meta": {
                    "span_meta": ss_dp["span_meta"],
                    "span_slices": ss_dp["span_slices"],
                    "seam_meta": ss_dp["seam_meta"],
                    "seam_slices": ss_dp["seam_slices"],
                },
                "ss_preds": predict_phase101_span_and_seam_probabilities(
                    dpfix_pair_heads[0], dpfix_pair_heads[1], ss_dp
                ),
            }

            pm_ab = predict_phase113_sym_abs_marginal_probabilities(
                absust_abs_heads,
                mh_105,
                svh_105,
                ra_t,
                rr_t,
                sf_t,
                alpha_sym_abs=0.35,
                enable_abandoned_sustain_feat=True,
            )
            ss_ab = update_phase101_ss_marginal_columns(ss_tmpl, ra_t, pm_ab)
            ep_ab = {
                "p_marg": pm_ab,
                "ss_meta": {
                    "span_meta": ss_ab["span_meta"],
                    "span_slices": ss_ab["span_slices"],
                    "seam_meta": ss_ab["seam_meta"],
                    "seam_slices": ss_ab["seam_slices"],
                },
                "ss_preds": predict_phase101_span_and_seam_probabilities(
                    absust_pair_heads[0], absust_pair_heads[1], ss_ab
                ),
            }

            pack = {
                "ep_dpfix": ep_dp,
                "ep_absust": ep_ab,
                "pair_ni": predict_phase113_pairwise_probabilities(
                    pair_ni_heads, sf_t, use_interval_physics=False
                ),
                "pair_int": predict_phase113_pairwise_probabilities(
                    pair_int_heads, sf_t, use_interval_physics=True
                ),
                "p112_pair_ni": predict_phase112_pairwise_probabilities(
                    p112_ni_heads, sf112_t, use_interval_physics=False
                ),
            }
            if is_ns:
                te_ns_out[s] = pack
            else:
                te_out[s] = pack

    return {
        "f_tag": f_tag,
        "val_hm": val_hm,
        "tr_oof_l2_dpfix": tr_oof_l2_dpfix,
        "in_oof_ni": in_oof_ni,
        "in_oof_int": in_oof_int,
        "in_oof_p112_ni": in_oof_p112_ni,
        "te_out": te_out,
        "te_ns_out": te_ns_out,
        "heads": {
            "dpfix_abs": dpfix_abs_heads,
            "dpfix_pair": dpfix_pair_heads,
            "absust_abs": absust_abs_heads,
            "absust_pair": absust_pair_heads,
            "pair_ni": pair_ni_heads,
            "pair_int": pair_int_heads,
        },
    }


def _select_inner_oof_pairwise_op_on_l2(
    tr_s: list[str],
    val_hm: dict[str, str],
    cfg_105: dict[str, Any],
    tr_oof_l2: dict[str, dict[str, Any]],
    in_oof_pair: dict[str, dict[str, Any]],
    fa: dict[tuple[str, str], dict[str, Any]],
    chain_by_sh: dict[tuple[str, str], dict[str, Any]],
    l622_by_sh: dict[tuple[str, str], list[Line]],
    meta_37: dict[str, dict[str, Any]],
    clips_all: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
    """Select w in {0.0, 0.20, 0.35, 0.50} (tau=0.35) strictly on L2_v1_dpFix inner-OOF with lb <= lb_l2."""
    tr_c621 = {
        s: p10_bench._project_song_lines(
            meta_37[s]["slug_proj"], chain_by_sh[(s, val_hm[s])]["lines_621a"]
        )
        for s in tr_s
    }
    tr_c622 = {
        s: p10_bench._project_song_lines(meta_37[s]["slug_proj"], l622_by_sh[(s, val_hm[s])])
        for s in tr_s
    }
    tr_clips = {s: clips_all[s] for s in tr_s}

    # Baseline broken lines of L2_v1_dpFix alone (w=0.0) on inner-OOF
    l2_in: dict[str, list[Line]] = {}
    for s in tr_s:
        _, _, l2_in[s] = _decode_one_song_p113(
            fa[(s, val_hm[s])],
            tr_oof_l2[s],
            chain_by_sh[(s, val_hm[s])]["base_94a_p10"],
            chain_by_sh[(s, val_hm[s])]["lines_82ab"],
            bool(meta_37[s]["has_anc"]),
            meta_37[s]["slug_proj"],
            cfg_105,
            enable_pairwise_margin=False,
        )
    _, lb_l2_tr, _ = _count_line_fixes_and_breaks(l2_in, tr_c621, tr_clips)

    best_op_id = "ABSTAIN"
    best_op_kw = dict(PHASE113_PAIRWISE_LOAO_GRID[0][1])
    best_key: tuple[int, int, int, int, int] | None = None
    diag: dict[str, dict[str, Any]] = {}

    for idx_g, (op_id, op_kw) in enumerate(PHASE113_PAIRWISE_LOAO_GRID):
        pr_in: dict[str, list[Line]] = {}
        for s in tr_s:
            _, _, pr_in[s] = _decode_one_song_p113(
                fa[(s, val_hm[s])],
                tr_oof_l2[s],
                chain_by_sh[(s, val_hm[s])]["base_94a_p10"],
                chain_by_sh[(s, val_hm[s])]["lines_82ab"],
                bool(meta_37[s]["has_anc"]),
                meta_37[s]["slug_proj"],
                cfg_105,
                pair_preds=in_oof_pair[s],
                enable_pairwise_margin=bool(op_kw["enable_pairwise_margin"]),
                w_pair_s=float(op_kw["w_pair_s"]),
                tau_pair_s=float(op_kw["tau_pair_s"]),
                w_pair_e=float(op_kw["w_pair_e"]),
                tau_pair_e=float(op_kw["tau_pair_e"]),
            )
        sc1 = score_authoritative_alignment_corpus(pr_in, tr_clips, control_preds_by_song=tr_c621)
        sc2 = score_authoritative_alignment_corpus(pr_in, tr_clips, control_preds_by_song=tr_c622)
        _, lb_in, _ = _count_line_fixes_and_breaks(pr_in, tr_c621, tr_clips)
        sev_t = (
            int(sc1["severe_onsets_created"])
            + int(sc1["severe_releases_created"])
            + int(sc2["severe_onsets_created"])
            + int(sc2["severe_releases_created"])
        )
        cw = int(sc1["total_words_requiring_correction"])
        lb_exc = max(0, int(lb_in) - int(lb_l2_tr))
        diag[op_id] = {
            "inner_oof_corr_words": cw,
            "inner_oof_sev_total": sev_t,
            "inner_oof_lines_broken_vs_621a": int(lb_in),
            "inner_oof_lb_l2_baseline": int(lb_l2_tr),
            "inner_oof_lb_excess": int(lb_exc),
        }
        cand_key = (sev_t, int(lb_exc), cw, int(lb_in), idx_g)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_op_id = op_id
            best_op_kw = dict(op_kw)

    return (best_op_id, best_op_kw, diag)


def _select_inner_oof_p112_parity(
    tr_s: list[str],
    val_hm: dict[str, str],
    cfg_105: dict[str, Any],
    tr_oof_105: dict[str, dict[str, Any]],
    in_oof_pair: dict[str, dict[str, Any]],
    fa: dict[tuple[str, str], dict[str, Any]],
    chain_by_sh: dict[tuple[str, str], dict[str, Any]],
    l622_by_sh: dict[tuple[str, str], list[Line]],
    meta_37: dict[str, dict[str, Any]],
    clips_all: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    tr_c621 = {
        s: p10_bench._project_song_lines(
            meta_37[s]["slug_proj"], chain_by_sh[(s, val_hm[s])]["lines_621a"]
        )
        for s in tr_s
    }
    tr_c622 = {
        s: p10_bench._project_song_lines(meta_37[s]["slug_proj"], l622_by_sh[(s, val_hm[s])])
        for s in tr_s
    }
    tr_clips = {s: clips_all[s] for s in tr_s}
    best_op_id = "ABSTAIN"
    best_op_kw = dict(PHASE112_PAIRWISE_LOAO_GRID[0][1])
    best_key: tuple[int, int, int, int] | None = None
    for idx_g, (op_id, op_kw) in enumerate(PHASE112_PAIRWISE_LOAO_GRID):
        pr_in: dict[str, list[Line]] = {}
        for s in tr_s:
            arr = decode_phase112_symmetric_viterbi(
                fa[(s, val_hm[s])],
                tr_oof_105[s]["p_marg"],
                tr_oof_105[s]["ss_meta"],
                tr_oof_105[s]["ss_preds"],
                pair_preds=in_oof_pair[s],
                enable_pairwise_margin=bool(op_kw["enable_pairwise_margin"]),
                w_pair_s=float(op_kw["w_pair_s"]),
                tau_pair_s=float(op_kw["tau_pair_s"]),
                w_pair_e=float(op_kw["w_pair_e"]),
                tau_pair_e=float(op_kw["tau_pair_e"]),
                has_machine_anchors=bool(meta_37[s]["has_anc"]),
                abstain_to_621a=bool(cfg_105["abstain_to_621a"]),
                eta_mbr=float(cfg_105["eta_mbr"]),
                mbr_sharpness=float(cfg_105["mbr_sharpness"]),
                clone_bw_ms=float(cfg_105["clone_bw_ms"]),
                alpha_span_post=float(cfg_105["alpha_span_post"]),
                lam_1d=float(cfg_105["lam_1d"]),
                gamma_span=float(cfg_105["gamma_span"]),
                harm_beta_span=float(cfg_105["harm_beta_span"]),
                harm_beta_s=float(cfg_105["harm_beta_s"]),
                harm_beta_e=float(cfg_105["harm_beta_e"]),
                beta_sev_s=float(cfg_105["beta_sev_s"]),
                beta_sev_e=float(cfg_105["beta_sev_e"]),
                abandoned_vo_hinge_s=float(cfg_105["abandoned_vo_hinge_s"]),
                abandoned_vo_hinge_e=float(cfg_105["abandoned_vo_hinge_e"]),
                tau_anchored=float(cfg_105["tau_anchored"]),
                tau_anchor_free=float(cfg_105["tau_anchor_free"]),
                tau_vocable_bonus=float(cfg_105["tau_vocable_bonus"]),
                gamma_seam=float(cfg_105["gamma_seam"]),
                harm_beta_seam=float(cfg_105["harm_beta_seam"]),
                kappa_corrob_vo=float(cfg_105["kappa_corrob_vo"]),
                mm_beta_pen=0.5,
                mm_beta_seam=1.0,
                eta_coh_nonbase=float(cfg_105.get("eta_coh_nonbase", 0.14)),
                coh_tol_ms=int(cfg_105.get("coh_tol_ms", 25)),
                c0_ac_mult=float(cfg_105.get("c0_ac_mult", 0.50)),
                eta_c0_pen=float(cfg_105.get("eta_c0_pen", 0.035)),
            )
            unp = apply_phase101_endpoint_array_to_lines(
                chain_by_sh[(s, val_hm[s])]["base_94a_p10"], arr
            )
            pr_in[s] = p10_bench._project_song_lines(meta_37[s]["slug_proj"], unp)
        sc1 = score_authoritative_alignment_corpus(pr_in, tr_clips, control_preds_by_song=tr_c621)
        sc2 = score_authoritative_alignment_corpus(pr_in, tr_clips, control_preds_by_song=tr_c622)
        _, lb_in, _ = _count_line_fixes_and_breaks(pr_in, tr_c621, tr_clips)
        sev_t = (
            int(sc1["severe_onsets_created"])
            + int(sc1["severe_releases_created"])
            + int(sc2["severe_onsets_created"])
            + int(sc2["severe_releases_created"])
        )
        cand_key = (sev_t, int(sc1["total_words_requiring_correction"]), int(lb_in), idx_g)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_op_id = op_id
            best_op_kw = dict(op_kw)
    return (best_op_id, best_op_kw)


def _summarize_arm(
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
    p105_ns_proj: dict[str, list[Line]],
    raw82_by_song: dict[str, list[Line]],
    p105_per_song_int17: dict[str, list[int]],
    p105_per_song_jam20: dict[str, int],
    nostem_proj: dict[str, list[Line]] | None = None,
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

    int_lf_621, int_lb_621, _ = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in int17}, {s: ctrl621_proj[s] for s in int17}, clips_int
    )
    int_lf_105, int_lb_105, int_wtl_105 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in int17}, {s: p105_proj[s] for s in int17}, clips_int
    )
    jam_lf_621, jam_lb_621, _ = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in jam20}, {s: ctrl621_proj[s] for s in jam20}, clips_jam
    )
    jam_lf_105, jam_lb_105, jam_wtl_105 = _count_line_fixes_and_breaks(
        {s: preds_proj[s] for s in jam20}, {s: p105_proj[s] for s in jam20}, clips_jam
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
    int_deltas_vs_105 = {s: per_song_int17[s][0] - int(p105_per_song_int17[s][0]) for s in int17}
    int_deltas_vs_p0 = {s: per_song_int17[s][0] - int(P0_PER_SONG_INT17[s]) for s in int17}
    jam_deltas_vs_105 = {s: per_song_jam20[s] - int(p105_per_song_jam20[s]) for s in jam20}
    max_reg_p0_int = max(int_deltas_vs_p0.values())
    max_reg_105_int = max(int_deltas_vs_105.values())
    max_reg_105_jam = max(jam_deltas_vs_105.values())

    int_counts = [per_song_int17[s][0] for s in int17]
    jam_counts = [per_song_jam20[s] for s in jam20]
    all_counts = int_counts + jam_counts

    ns_block: dict[str, Any] | None = None
    if nostem_proj is not None:
        sn_i621 = score_authoritative_alignment_corpus(
            {s: nostem_proj[s] for s in int17},
            clips_int,
            control_preds_by_song={s: ctrl621_proj[s] for s in int17},
        )
        sn_i622 = score_authoritative_alignment_corpus(
            {s: nostem_proj[s] for s in int17},
            clips_int,
            control_preds_by_song={s: ctrl622_proj[s] for s in int17},
        )
        sn_i105 = score_authoritative_alignment_corpus(
            {s: nostem_proj[s] for s in int17},
            clips_int,
            control_preds_by_song={s: p105_proj[s] for s in int17},
        )
        sn_i105_ns = score_authoritative_alignment_corpus(
            {s: nostem_proj[s] for s in int17},
            clips_int,
            control_preds_by_song={s: p105_ns_proj[s] for s in int17},
        )
        sn_j621 = score_authoritative_alignment_corpus(
            {s: nostem_proj[s] for s in jam20},
            clips_jam,
            control_preds_by_song={s: ctrl621_proj[s] for s in jam20},
        )
        sn_j105 = score_authoritative_alignment_corpus(
            {s: nostem_proj[s] for s in jam20},
            clips_jam,
            control_preds_by_song={s: p105_proj[s] for s in jam20},
        )
        sn_j105_ns = score_authoritative_alignment_corpus(
            {s: nostem_proj[s] for s in jam20},
            clips_jam,
            control_preds_by_song={s: p105_ns_proj[s] for s in jam20},
        )
        ns_block = {
            "int17_corr_words": int(sn_i621["total_words_requiring_correction"]),
            "int17_pure_timing_words": int(sn_i621["pure_matched_timing_only_correction_words"]),
            "int17_new_sev_vs_621a": [
                int(sn_i621["severe_onsets_created"]),
                int(sn_i621["severe_releases_created"]),
            ],
            "int17_new_sev_vs_622": [
                int(sn_i622["severe_onsets_created"]),
                int(sn_i622["severe_releases_created"]),
            ],
            "int17_new_sev_vs_p105": [
                int(sn_i105["severe_onsets_created"]),
                int(sn_i105["severe_releases_created"]),
            ],
            "int17_new_sev_vs_p105_nostem": [
                int(sn_i105_ns["severe_onsets_created"]),
                int(sn_i105_ns["severe_releases_created"]),
            ],
            "jam20_corr_words": int(sn_j621["total_words_requiring_correction"]),
            "jam20_new_sev_vs_621a": [
                int(sn_j621["severe_onsets_created"]),
                int(sn_j621["severe_releases_created"]),
            ],
            "jam20_new_sev_vs_p105": [
                int(sn_j105["severe_onsets_created"]),
                int(sn_j105["severe_releases_created"]),
            ],
            "jam20_new_sev_vs_p105_nostem": [
                int(sn_j105_ns["severe_onsets_created"]),
                int(sn_j105_ns["severe_releases_created"]),
            ],
            "all37_corr_words": int(sn_i621["total_words_requiring_correction"])
            + int(sn_j621["total_words_requiring_correction"]),
        }

    ov_ok = all(
        _lines_preserve_explicit_lane_non_enlargement(raw82_by_song[s], preds_unproj[s])
        for s in all37
    )

    row: dict[str, Any] = {
        "label": label,
        "int17_corr_words": int(sc_int_621["total_words_requiring_correction"]),
        "int17_pure_timing_words": int(sc_int_621["pure_matched_timing_only_correction_words"]),
        "int17_delta_vs_p105": int(sc_int_621["total_words_requiring_correction"]) - 569,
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
        "int17_lines_fixed_broken_vs_621a": [int(int_lf_621), int(int_lb_621)],
        "int17_lines_fixed_broken_vs_p105": [int(int_lf_105), int(int_lb_105)],
        "int17_songs_wtl_vs_p105": list(int_wtl_105),
        "int17_max_song_reg_vs_p0": int(max_reg_p0_int),
        "int17_max_song_reg_vs_p105": int(max_reg_105_int),
        "jam20_corr_words": int(sc_jam_621["total_words_requiring_correction"]),
        "jam20_delta_vs_p105": int(sc_jam_621["total_words_requiring_correction"]) - 915,
        "jam20_new_sev_vs_621a": [
            int(sc_jam_621["severe_onsets_created"]),
            int(sc_jam_621["severe_releases_created"]),
        ],
        "jam20_new_sev_vs_p105": [
            int(sc_jam_105["severe_onsets_created"]),
            int(sc_jam_105["severe_releases_created"]),
        ],
        "jam20_lines_fixed_broken_vs_621a": [int(jam_lf_621), int(jam_lb_621)],
        "jam20_lines_fixed_broken_vs_p105": [int(jam_lf_105), int(jam_lb_105)],
        "jam20_songs_wtl_vs_p105": list(jam_wtl_105),
        "jam20_max_song_reg_vs_p105": int(max_reg_105_jam),
        "all37_corr_words": int(sc_all_621["total_words_requiring_correction"]),
        "all37_delta_vs_p105": int(sc_all_621["total_words_requiring_correction"]) - 1484,
        "all37_delta_vs_p112_pb": int(sc_all_621["total_words_requiring_correction"]) - 1461,
        "all37_new_sev_vs_p105": [
            int(sc_all_105["severe_onsets_created"]),
            int(sc_all_105["severe_releases_created"]),
        ],
        "all37_songs_wtl_vs_p105": [
            int(int_wtl_105[0] + jam_wtl_105[0]),
            int(int_wtl_105[1] + jam_wtl_105[1]),
            int(int_wtl_105[2] + jam_wtl_105[2]),
        ],
        "north_star_song_dist_int17": _song_level_distribution(
            int_counts, int(sc_int_621["matched_zero_timing_correction_songs"])
        ),
        "north_star_song_dist_jam20": _song_level_distribution(
            jam_counts, int(sc_jam_621["matched_zero_timing_correction_songs"])
        ),
        "north_star_song_dist_all37": _song_level_distribution(
            all_counts, int(sc_all_621["matched_zero_timing_correction_songs"])
        ),
        "nostem_audit": ns_block,
        "non_enlarging_ok_37": bool(ov_ok),
        "per_song_int17": per_song_int17,
        "per_song_int17_delta_vs_p105": {s: d for s, d in int_deltas_vs_105.items() if d != 0},
        "per_song_jam20": per_song_jam20,
        "per_song_jam20_delta_vs_p105": {s: d for s, d in jam_deltas_vs_105.items() if d != 0},
    }

    ns_s = (
        f"noStem={ns_block['int17_corr_words']}/{ns_block['jam20_corr_words']}"
        f"(jSev={ns_block['jam20_new_sev_vs_621a']}/{ns_block['jam20_new_sev_vs_p105_nostem']})"
        if ns_block
        else ""
    )
    print(
        f"  {label:46s} | Int17={row['int17_corr_words']:3d}({row['int17_pure_timing_words']}p,{row['int17_delta_vs_p105']:+3d}, "
        f"nSev={row['int17_new_sev_vs_621a']}/{row['int17_new_sev_vs_p105']}, ln=-{int_lb_621}, mR={max_reg_p0_int:+d}/{max_reg_105_int:+d}) | "
        f"Jam20={row['jam20_corr_words']:3d}({row['jam20_delta_vs_p105']:+3d}, "
        f"nSev={row['jam20_new_sev_vs_621a']}/{row['jam20_new_sev_vs_p105']}, ln621=+{jam_lf_621}/-{jam_lb_621}) | "
        f"All37={row['all37_corr_words']:4d}({row['all37_delta_vs_p105']:+3d}) {ns_s}",
        flush=True,
    )
    return row


def _evaluate_phase113_subtraction_gate(
    arm_row: dict[str, Any],
    *,
    certs_passed: bool | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered hard 8/8 Promotion & Subtraction Gate for Phase 11.3."""
    ns = arm_row.get("nostem_audit") or {}
    c1 = (
        int(arm_row["int17_corr_words"]) < 569
        and int(arm_row["int17_pure_timing_words"]) < 353
        and int(arm_row["int17_corr_words"]) <= 565
    )
    c2 = (
        arm_row["int17_new_sev_vs_621a"] == [0, 0]
        and arm_row["int17_new_sev_vs_622"] == [0, 0]
        and arm_row["int17_new_sev_vs_p105"] == [0, 0]
    )
    c3 = (
        int(arm_row["int17_max_song_reg_vs_p0"]) <= 2
        and int(arm_row["int17_max_song_reg_vs_p105"]) <= 2
        and int(arm_row["int17_lines_fixed_broken_vs_621a"][1]) <= 27
    )
    c4 = (
        bool(ns)
        and int(ns.get("int17_corr_words", 9999)) <= 565
        and ns.get("int17_new_sev_vs_621a") == [0, 0]
        and ns.get("int17_new_sev_vs_622") == [0, 0]
        and ns.get("int17_new_sev_vs_p105") == [0, 0]
    )
    c5 = (
        int(arm_row["jam20_corr_words"]) < 915
        and int(arm_row["jam20_new_sev_vs_621a"][0]) == 0
        and int(arm_row["jam20_new_sev_vs_621a"][1]) <= 2
        and arm_row["jam20_new_sev_vs_p105"] == [0, 0]
    )
    c6 = int(arm_row["jam20_lines_fixed_broken_vs_621a"][1]) <= 3
    j_ns_621 = ns.get("jam20_new_sev_vs_621a", [99, 99])
    j_ns_p105ns = ns.get("jam20_new_sev_vs_p105_nostem", [99, 99])
    c7 = (
        int(arm_row["all37_corr_words"]) < 1461
        and bool(ns)
        and int(ns.get("jam20_corr_words", 9999)) < 933
        and ((int(j_ns_621[0]) == 0 and int(j_ns_621[1]) <= 2) or j_ns_p105ns == [0, 0])
    )
    clauses: dict[str, bool] = {
        "c1_int17_beats_p105_and_le_565": c1,
        "c2_int17_zero_new_severe": c2,
        "c3_int17_max_reg_le_2_and_broken_le_27": c3,
        "c4_int17_nostem_le_565_zero_sev": c4,
        "c5_jam20_lt_915_and_new_sev_safe": c5,
        "c6_jam20_broken_lines_le_3": c6,
        "c7_all37_lt_1461_and_jam20_nostem_safe": c7,
    }
    if certs_passed is not None:
        clauses["c8_all_6_certificates_pass"] = bool(certs_passed)
    passed = sum(1 for v in clauses.values() if v)
    failed_names = [k for k, v in clauses.items() if not v]
    return {
        "clauses": clauses,
        "clauses_passed": passed,
        "clauses_total": len(clauses),
        "passed_scoreboard_7": all(clauses[k] for k in list(clauses.keys())[:7]),
        "passed_all_8": (len(clauses) == 8 and passed == 8),
        "failed_clauses": failed_names,
    }


def _cert12_song_worker(item: tuple[int, str]) -> dict[str, float]:
    """Run Cert 1 (+/-12 dB + arb stale-floor opp-sign, same-sign, noStem & sync e2e) + Cert 2 (sym+asym editorial) on 1 song."""
    idx_s, s = item
    m = _G["meta_37"][s]
    u = _G["default_up_37"][s]
    int17_set = _G["int17_set"]
    hk = _G["loao_h"][s] if s in _G["loao_h"] else _G["jam_h"][s]
    fold_key = canonical_artist_fold(s) if s in int17_set else "all_int17"
    cfg_105 = _G["op_by_id_105"][_G["p105_sel_by_fold"][fold_key]]
    has_anc = bool(m["has_anc"]) if s in int17_set else False
    slug_proj = m["slug_proj"] if s in int17_set else None
    p_orig = m["prof"]
    ra_0 = _G["fa"][(s, hk)]
    rr_0 = _G["fr"][(s, hk)]
    sym_0 = _G["sym113"][(s, hk)]
    f_heads = _G["heads_p113_by_fold"][fold_key]
    mh_105, svh_105, ph_105 = _G["heads_by_fold"][fold_key]
    prom_spec = _G["prom_spec"]
    op_kw_s = _G["prom_op_kw_by_fold"][fold_key]
    prom_unproj_s = _G["prom_unproj"][s]

    use_l2 = bool(prom_spec["use_l2"])
    use_absust = bool(prom_spec["use_absust"])
    alpha_sym = float(prom_spec["alpha_sym"])
    pm_mode = str(prom_spec["pair_mode"])
    use_pb = bool(prom_spec["use_pb"])
    l2_abs_k = "absust_abs" if use_absust else "dpfix_abs"
    l2_pair_k = "absust_pair" if use_absust else "dpfix_pair"

    def _run_e2e(
        l_b: list[Line],
        l_n: list[Line],
        l_621: list[Line],
        l_72: list[Line],
        l_c: list[Line],
        l_a: list[Line] | None,
        prof_use: Any,
        lf_use: list[float] | None,
        bk_use: list[float] | None,
        pre_sig: dict[str, Any] | None = None,
    ) -> list[Line]:
        ra_x, rr_x, _ = build_phase103_dedup_mbr_lattice_features(
            l_b,
            l_n,
            m["asr_doc"],
            u["sel_wins"],
            prof_use,
            lines_621a=l_621,
            lines_72ab=l_72,
            cold_lines=l_c,
            anchored_lines=l_a,
            has_machine_anchors=has_anc,
            lead_levels_db=lf_use,
            backing_levels_db=bk_use,
            stem_frame_s=float(m["lf_fs"]),
        )
        sym_x = build_phase113_symmetric_features(
            ra_x,
            prof_use,
            lead_levels_db=lf_use,
            backing_levels_db=bk_use,
            stem_frame_s=float(m["lf_fs"]),
            precomputed_signals=pre_sig,
            enable_abandoned_sustain_feat=use_absust,
        )
        if use_l2:
            pm_x = predict_phase113_sym_abs_marginal_probabilities(
                f_heads[l2_abs_k],
                mh_105,
                svh_105,
                ra_x,
                rr_x,
                sym_x,
                alpha_sym_abs=alpha_sym,
                enable_abandoned_sustain_feat=use_absust,
            )
            ss_x = build_phase103_dedup_span_and_seam_tensors(
                ra_x,
                pm_x,
                prof_use,
                lead_levels_db=lf_use,
                backing_levels_db=bk_use,
                stem_frame_s=float(m["lf_fs"]),
            )
            sp_x, sm_x = f_heads[l2_pair_k]
        else:
            pm_x = predict_phase101_marginal_and_severe_probabilities(
                mh_105, svh_105, ra_x, rr_x, alpha_rel=0.50
            )
            ss_x = build_phase103_dedup_span_and_seam_tensors(
                ra_x,
                pm_x,
                prof_use,
                lead_levels_db=lf_use,
                backing_levels_db=bk_use,
                stem_frame_s=float(m["lf_fs"]),
            )
            sp_x, sm_x = ph_105
        ep_x = {
            "p_marg": pm_x,
            "ss_meta": {
                "span_meta": ss_x["span_meta"],
                "span_slices": ss_x["span_slices"],
                "seam_meta": ss_x["seam_meta"],
                "seam_slices": ss_x["seam_slices"],
            },
            "ss_preds": predict_phase101_span_and_seam_probabilities(sp_x, sm_x, ss_x),
        }
        pp_x = (
            predict_phase113_pairwise_probabilities(
                f_heads[f"pair_{pm_mode}"], sym_x, use_interval_physics=(pm_mode == "int")
            )
            if pm_mode != "none"
            else None
        )
        _, unp_x, _ = _decode_one_song_p113(
            ra_x,
            ep_x,
            l_b,
            u["lines_82ab"],
            has_anc,
            slug_proj,
            cfg_105,
            pair_preds=pp_x,
            enable_pairwise_margin=bool(op_kw_s["enable_pairwise_margin"]),
            w_pair_s=float(op_kw_s["w_pair_s"]),
            tau_pair_s=float(op_kw_s["tau_pair_s"]),
            w_pair_e=float(op_kw_s["w_pair_e"]),
            tau_pair_e=float(op_kw_s["tau_pair_e"]),
        )
        if use_pb:
            pb_x = apply_phase111_release_physics(
                unp_x,
                prof_use,
                full_nano_lines=l_n,
                asr_doc=m["asr_doc"],
                selected_windows=u["sel_wins"],
                lead_levels_db=lf_use,
                backing_levels_db=bk_use,
                stem_frame_s=float(m["lf_fs"]),
                config=_PB_CFG,
            )
            unp_x = pb_x.lines
        return unp_x

    max_f64 = 0.0
    max_f32_12 = 0.0
    max_f32_arb = 0.0
    max_stale_dec = 0.0
    max_sync_e2e = 0.0
    max_ed = 0.0
    feat_keys = (
        "S_sym_raw",
        "S_sym_full",
        "E_sym_raw",
        "E_sym_full",
        "E_sym_absust_raw",
        "E_sym_absust_full",
        "S_pair_X_no_int",
        "S_pair_X_int",
        "E_pair_X_no_int",
        "E_pair_X_int",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        clean_e2e = _run_e2e(
            u["base_94a_p10"],
            m["full_nano"],
            u["lines_621a"],
            u["lines_72ab"],
            m["cold"],
            m["anc"] if has_anc else None,
            p_orig,
            m["lf_levels"],
            m["bk_levels"],
            pre_sig=_G["sigs_37"][s],
        )

        # Float64 exact +/-12 dB stale-floor shifts (opposite-sign + same-sign)
        for g64 in (-12.0, 12.0):
            p_st64 = dataclasses.replace(
                copy.copy(p_orig),
                eff_db=(np.asarray(p_orig.eff_db, dtype=np.float64) + g64).tolist(),
                levels_db=(
                    (np.asarray(p_orig.levels_db, dtype=np.float64) + g64).tolist()
                    if getattr(p_orig, "levels_db", None) is not None
                    else (np.asarray(p_orig.eff_db, dtype=np.float64) + g64).tolist()
                ),
            )
            lf64 = (
                (np.asarray(m["lf_levels"], dtype=np.float64) + g64).tolist()
                if m["lf_levels"]
                else None
            )
            for bk_sign in (-1.0, 1.0):
                bk64 = (
                    (np.asarray(m["bk_levels"], dtype=np.float64) + bk_sign * g64).tolist()
                    if m["bk_levels"]
                    else None
                )
                sym64 = build_phase113_symmetric_features(
                    ra_0,
                    p_st64,
                    lead_levels_db=lf64,
                    backing_levels_db=bk64,
                    stem_frame_s=float(m["lf_fs"]),
                    include_abandoned_sustain_view=True,
                )
                for fk in feat_keys:
                    if sym_0[fk].size > 0:
                        max_f64 = max(max_f64, float(np.max(np.abs(sym_0[fk] - sym64[fk]))))

        # Float32 +/-12 dB & arbitrary (-7.35, +3.37 dB) stale-floor shifts (opposite-sign + same-sign + noStem)
        for g_db in (-12.0, -7.35, 3.37, 12.0):
            g32 = np.float32(g_db)
            sh_eff = (np.asarray(p_orig.eff_db, dtype=np.float32) + g32).astype(float).tolist()
            sh_lvl = (
                (np.asarray(p_orig.levels_db, dtype=np.float32) + g32).astype(float).tolist()
                if getattr(p_orig, "levels_db", None) is not None
                else sh_eff
            )
            p_stale = dataclasses.replace(copy.copy(p_orig), eff_db=sh_eff, levels_db=sh_lvl)
            lf_sh = (
                (np.asarray(m["lf_levels"], dtype=np.float32) + g32).astype(float).tolist()
                if m["lf_levels"]
                else None
            )
            fdiff_g = 0.0
            for bk_sign in (-1.0, 1.0):
                bk_sh = (
                    (np.asarray(m["bk_levels"], dtype=np.float32) + np.float32(bk_sign * g_db))
                    .astype(float)
                    .tolist()
                    if m["bk_levels"]
                    else None
                )
                sym_sh = build_phase113_symmetric_features(
                    ra_0,
                    p_stale,
                    lead_levels_db=lf_sh,
                    backing_levels_db=bk_sh,
                    stem_frame_s=float(m["lf_fs"]),
                    include_abandoned_sustain_view=True,
                )
                for fk in feat_keys:
                    if sym_0[fk].size > 0:
                        fdiff_g = max(fdiff_g, float(np.max(np.abs(sym_0[fk] - sym_sh[fk]))))

                if use_l2:
                    pm_sh = predict_phase113_sym_abs_marginal_probabilities(
                        f_heads[l2_abs_k],
                        mh_105,
                        svh_105,
                        ra_0,
                        rr_0,
                        sym_sh,
                        alpha_sym_abs=alpha_sym,
                        enable_abandoned_sustain_feat=use_absust,
                    )
                    ss_sh = update_phase101_ss_marginal_columns(
                        _G["ss_by_id"][id(ra_0)], ra_0, pm_sh
                    )
                    ep_sh = {
                        "p_marg": pm_sh,
                        "ss_meta": {
                            "span_meta": ss_sh["span_meta"],
                            "span_slices": ss_sh["span_slices"],
                            "seam_meta": ss_sh["seam_meta"],
                            "seam_slices": ss_sh["seam_slices"],
                        },
                        "ss_preds": predict_phase101_span_and_seam_probabilities(
                            f_heads[l2_pair_k][0], f_heads[l2_pair_k][1], ss_sh
                        ),
                    }
                else:
                    ep_sh = _G["te_oof_105"][s]
                pp_sh = (
                    predict_phase113_pairwise_probabilities(
                        f_heads[f"pair_{pm_mode}"], sym_sh, use_interval_physics=(pm_mode == "int")
                    )
                    if pm_mode != "none"
                    else None
                )
                _, unp_stale, _ = _decode_one_song_p113(
                    ra_0,
                    ep_sh,
                    u["base_94a_p10"],
                    u["lines_82ab"],
                    has_anc,
                    slug_proj,
                    cfg_105,
                    pair_preds=pp_sh,
                    enable_pairwise_margin=bool(op_kw_s["enable_pairwise_margin"]),
                    w_pair_s=float(op_kw_s["w_pair_s"]),
                    tau_pair_s=float(op_kw_s["tau_pair_s"]),
                    w_pair_e=float(op_kw_s["w_pair_e"]),
                    tau_pair_e=float(op_kw_s["tau_pair_e"]),
                )
                if use_pb:
                    pb_sh = apply_phase111_release_physics(
                        unp_stale,
                        p_stale,
                        full_nano_lines=m["full_nano"],
                        asr_doc=m["asr_doc"],
                        selected_windows=u["sel_wins"],
                        lead_levels_db=lf_sh,
                        backing_levels_db=bk_sh,
                        stem_frame_s=float(m["lf_fs"]),
                        config=_PB_CFG,
                    )
                    unp_stale = pb_sh.lines
                max_stale_dec = max(
                    max_stale_dec, p10_bench._max_lines_abs_diff_s(prom_unproj_s, unp_stale)
                )

            sym_ns_sh = build_phase113_symmetric_features(
                _G["fa_ns"][s],
                p_stale,
                lead_levels_db=None,
                backing_levels_db=None,
                stem_frame_s=0.05,
                include_abandoned_sustain_view=True,
            )
            for fk in (
                "S_sym_full",
                "E_sym_full",
                "E_sym_absust_full",
                "S_pair_X_int",
                "E_pair_X_int",
            ):
                if _G["sym113_ns"][s][fk].size > 0:
                    fdiff_g = max(
                        fdiff_g, float(np.max(np.abs(_G["sym113_ns"][s][fk] - sym_ns_sh[fk])))
                    )
            if g_db in (-12.0, 12.0):
                max_f32_12 = max(max_f32_12, fdiff_g)
            else:
                max_f32_arb = max(max_f32_arb, fdiff_g)

            if g_db in (-12.0, 12.0):
                p_sync = dataclasses.replace(
                    copy.copy(p_orig),
                    eff_db=sh_eff,
                    levels_db=sh_lvl,
                    breath_floor_db=float(np.float32(p_orig.breath_floor_db) + g32),
                    loud_floor_db=float(np.float32(p_orig.loud_floor_db) + g32),
                )
                bk_sync = (
                    (np.asarray(m["bk_levels"], dtype=np.float32) + g32).astype(float).tolist()
                    if m["bk_levels"]
                    else None
                )
                unp_sy = _run_e2e(
                    u["base_94a_p10"],
                    m["full_nano"],
                    u["lines_621a"],
                    u["lines_72ab"],
                    m["cold"],
                    m["anc"] if has_anc else None,
                    p_sync,
                    lf_sh,
                    bk_sync,
                )
                max_sync_e2e = max(max_sync_e2e, p10_bench._max_lines_abs_diff_s(clean_e2e, unp_sy))

        # Cert 2: Symmetric + Asymmetric (`lines`-only) editorial/parens/quotes/role/ROUTE/singer invariance
        dec_base = _decorate_lines_with_singer(u["base_94a_p10"], idx_s + 1)
        dec_621 = _decorate_lines_with_singer(u["lines_621a"], idx_s + 2)
        dec_72 = _decorate_lines_with_singer(u["lines_72ab"], idx_s + 3)
        dec_cold = _decorate_lines_with_singer(m["cold"], idx_s + 4)
        dec_anc = (
            _decorate_lines_with_singer(m["anc"], idx_s + 5) if (has_anc and m["anc"]) else None
        )
        dec_nano = _decorate_lines_with_singer(m["full_nano"], idx_s + 6)
        for l_b, l_n, l_621, l_72, l_c, l_a in (
            (dec_base, dec_nano, dec_621, dec_72, dec_cold, dec_anc),
            (
                dec_base,
                m["full_nano"],
                u["lines_621a"],
                u["lines_72ab"],
                m["cold"],
                m["anc"] if has_anc else None,
            ),
        ):
            unp_d = _run_e2e(
                l_b,
                l_n,
                l_621,
                l_72,
                l_c,
                l_a,
                p_orig,
                m["lf_levels"],
                m["bk_levels"],
                pre_sig=_G["sigs_37"][s],
            )
            max_ed = max(max_ed, p10_bench._max_lines_abs_diff_s(clean_e2e, unp_d))

    return {
        "max_f64": max_f64,
        "max_f32_12": max_f32_12,
        "max_f32_arb": max_f32_arb,
        "max_stale_dec": max_stale_dec,
        "max_sync_e2e": max_sync_e2e,
        "max_ed": max_ed,
    }


def _run_cert5_artist_perturbation(
    ho_art: str,
    *,
    c5_spec: dict[str, Any],
    c5_unproj: dict[str, list[Line]],
    int17: list[str],
    a9_set: Any,
    hash_by_e9_song: Any,
    loao_h: dict[str, str],
    jam_h: dict[str, str],
    fa: dict[tuple[str, str], dict[str, Any]],
    fr: dict[tuple[str, str], dict[str, Any]],
    sym113: dict[tuple[str, str], dict[str, Any]],
    ss_by_id: dict[int, dict[str, Any]],
    chain_by_sh: dict[tuple[str, str], dict[str, Any]],
    l622_by_sh: dict[tuple[str, str], list[Line]],
    default_up_37: dict[str, dict[str, Any]],
    meta_37: dict[str, dict[str, Any]],
    sigs_111_37: dict[str, dict[str, Any]],
    clips_all: dict[str, dict[str, Any]],
    op_by_id_105: dict[str, dict[str, Any]],
    p105_ledger: dict[str, Any],
    ckpt_heads_by_fold: dict[str, Any],
    te_by_s: dict[str, dict[str, Any]],
    orig_op_id: str = "ABSTAIN",
) -> dict[str, Any]:
    """Cert 5: End-to-end held-out artist +1.210s perturbation zero-leakage + positive train control."""
    use_absust = bool(c5_spec["use_absust"])
    alpha_sym = float(c5_spec["alpha_sym"])
    c5_pm = str(c5_spec["pair_mode"])
    c5_pol = str(c5_spec["op_policy"])
    use_pb = bool(c5_spec["use_pb"])
    ep_key = "ep_absust" if use_absust else "ep_dpfix"

    tr_ho = [s for s in int17 if canonical_artist_fold(s) != ho_art]
    te_ho = [s for s in int17 if canonical_artist_fold(s) == ho_art]
    tr_hm_ho, te_hm_ho, in_hms_ho, val_hm_ho = p10_bench._resolve_fold_hashes(
        ho_art, tr_ho, te_ho, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    cfg_ho = op_by_id_105[p105_ledger["selected_operating_point_by_fold"][ho_art]]
    mh_ho, svh_ho, _ = ckpt_heads_by_fold[ho_art]

    # 5A: Perturb held-out artist truth by +1.210s -> retrain fold -> MUST produce 0.000000s diff!
    clips_ho_pert = dict(clips_all)
    for s_te in te_ho:
        clips_ho_pert[s_te] = perturb_clip_doc_boundaries(clips_all[s_te], 1.210)[0]
    fa_ho_pert = dict(fa)
    for s_te in te_ho:
        hk_te = te_hm_ho[s_te]
        ra_c = copy.deepcopy(fa[(s_te, hk_te)])
        t_lines = _verified_lines_from_clip_doc(clips_ho_pert[s_te])
        t_excl = [
            bool(isinstance(r, dict) and r.get("transcription_excluded") is True)
            for r in clips_ho_pert[s_te].get("lines", [])
        ]
        T_p, Te_p = match_line_local_and_merged_targets(
            default_up_37[s_te]["base_94a_p10"], t_lines, truth_excluded_flags=t_excl
        )
        ra_c["T"], ra_c["T_exact_line"] = T_p, Te_p
        fa_ho_pert[(s_te, hk_te)] = ra_c

    recs_tr_ho = {s: fa_ho_pert[(s, tr_hm_ho[s])] for s in tr_ho}
    rel_tr_ho = {s: fr[(s, tr_hm_ho[s])] for s in tr_ho}
    sym_tr_ho = {s: sym113[(s, tr_hm_ho[s])] for s in tr_ho}
    in_folds_ho = partition_inner_artist_folds(tr_ho, canonical_artist_fold, n_folds=3)
    in_fold_recs_ho = [
        (
            {s: fa_ho_pert[(s, in_hms_ho[h_i][s])] for s in tr_ho},
            {s: fr[(s, in_hms_ho[h_i][s])] for s in tr_ho},
            {s: sym113[(s, in_hms_ho[h_i][s])] for s in tr_ho},
        )
        for h_i in range(len(in_folds_ho))
    ]
    pre_p101_ho = _precompute_inner_p101_for_fold(
        in_folds_ho, in_fold_recs_ho, recs_tr_ho, rel_tr_ho, inner_seeds=2
    )
    need_oof = c5_pm != "none" and c5_pol == "nested"
    l2_ho_res = fit_phase113_sym_abs_1d2d_heads(
        recs_tr_ho,
        rel_tr_ho,
        sym_tr_ho,
        tr_ho,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        alpha_sym_abs=alpha_sym,
        enable_abandoned_sustain_feat=use_absust,
        seeds=4,
        inner_seeds=2,
        inner_fold_recs=in_fold_recs_ho,
        ss_templates_by_rec_id=ss_by_id,
        precomputed_inner_p101=pre_p101_ho,
        return_inner_oof_l2=need_oof,
    )
    if need_oof:
        assert len(l2_ho_res) == 3
        l2_ho_abs, l2_ho_pair, tr_oof_ho_pert = l2_ho_res
    else:
        assert len(l2_ho_res) == 2
        l2_ho_abs, l2_ho_pair = l2_ho_res
        tr_oof_ho_pert = {}

    pair_ho_pert = (
        fit_phase113_pairwise_heads(
            recs_tr_ho, sym_tr_ho, tr_ho, use_interval_physics=(c5_pm == "int"), seeds=4
        )
        if c5_pm != "none"
        else None
    )
    if need_oof:
        in_oof_ho_pert: dict[str, dict[str, Any]] = {}
        for h_i, (in_tr, val_b) in enumerate(in_folds_ho):
            ra_h, _, sy_h = in_fold_recs_ho[h_i]
            m_in = fit_phase113_pairwise_heads(
                ra_h, sy_h, list(in_tr), use_interval_physics=(c5_pm == "int"), seeds=4
            )
            for sv in val_b:
                in_oof_ho_pert[sv] = predict_phase113_pairwise_probabilities(
                    m_in, sym113[(sv, val_hm_ho[sv])], use_interval_physics=(c5_pm == "int")
                )
        pert_op_id, op_kw_ho_pert, _ = _select_inner_oof_pairwise_op_on_l2(
            tr_ho,
            val_hm_ho,
            cfg_ho,
            tr_oof_ho_pert,
            in_oof_ho_pert,
            fa_ho_pert,
            chain_by_sh,
            l622_by_sh,
            meta_37,
            clips_ho_pert,
        )
    else:
        pert_op_id = "ABSTAIN"
        op_kw_ho_pert = dict(PHASE113_PAIRWISE_LOAO_GRID[0][1])

    ho_pert_diff_s = 0.0
    ho_pert_prob_diff = 0.0
    unp_orig_by_s: dict[str, list[Line]] = {}
    pm_orig_by_s: dict[str, dict[str, np.ndarray]] = {}
    pp_orig_by_s: dict[str, dict[str, Any] | None] = {}
    for s_te in te_ho:
        hk_te = te_hm_ho[s_te]
        ra_te = fa_ho_pert[(s_te, hk_te)]
        rr_te = fr[(s_te, hk_te)]
        sf_te = sym113[(s_te, hk_te)]
        ep_u = te_by_s[s_te][ep_key]
        pp_u = te_by_s[s_te][f"pair_{c5_pm}"] if c5_pm != "none" else None
        unp_orig_by_s[s_te] = c5_unproj[s_te]
        pm_orig_by_s[s_te] = ep_u["p_marg"]
        pp_orig_by_s[s_te] = pp_u

        pm_p = predict_phase113_sym_abs_marginal_probabilities(
            l2_ho_abs,
            mh_ho,
            svh_ho,
            ra_te,
            rr_te,
            sf_te,
            alpha_sym_abs=alpha_sym,
            enable_abandoned_sustain_feat=use_absust,
        )
        ss_p = update_phase101_ss_marginal_columns(ss_by_id[id(fa[(s_te, hk_te)])], ra_te, pm_p)
        ep_p = {
            "p_marg": pm_p,
            "ss_meta": {
                "span_meta": ss_p["span_meta"],
                "span_slices": ss_p["span_slices"],
                "seam_meta": ss_p["seam_meta"],
                "seam_slices": ss_p["seam_slices"],
            },
            "ss_preds": predict_phase101_span_and_seam_probabilities(
                l2_ho_pair[0], l2_ho_pair[1], ss_p
            ),
        }
        pp_p = (
            predict_phase113_pairwise_probabilities(
                pair_ho_pert, sf_te, use_interval_physics=(c5_pm == "int")
            )
            if pair_ho_pert is not None
            else None
        )
        ho_pert_prob_diff = max(
            ho_pert_prob_diff,
            float(np.max(np.abs(pm_p["S_good"] - ep_u["p_marg"]["S_good"]))),
            float(np.max(np.abs(pm_p["E_good"] - ep_u["p_marg"]["E_good"]))),
        )
        if pp_p is not None and pp_u is not None:
            ho_pert_prob_diff = max(
                ho_pert_prob_diff,
                float(np.max(np.abs(pp_p["S_win"] - pp_u["S_win"]))) if len(pp_p["S_win"]) else 0.0,
                float(np.max(np.abs(pp_p["E_win"] - pp_u["E_win"]))) if len(pp_p["E_win"]) else 0.0,
            )

        _, unp_ho, _ = _decode_one_song_p113(
            ra_te,
            ep_p,
            default_up_37[s_te]["base_94a_p10"],
            default_up_37[s_te]["lines_82ab"],
            bool(meta_37[s_te]["has_anc"]),
            meta_37[s_te]["slug_proj"],
            cfg_ho,
            pair_preds=pp_p,
            enable_pairwise_margin=bool(op_kw_ho_pert["enable_pairwise_margin"]),
            w_pair_s=float(op_kw_ho_pert["w_pair_s"]),
            tau_pair_s=float(op_kw_ho_pert["tau_pair_s"]),
            w_pair_e=float(op_kw_ho_pert["w_pair_e"]),
            tau_pair_e=float(op_kw_ho_pert["tau_pair_e"]),
        )
        if use_pb:
            unp_ho, _ = _apply_pillar_b_song(
                unp_ho,
                default_up_37[s_te]["lines_82ab"],
                meta_37[s_te],
                default_up_37[s_te],
                sigs_111_37[s_te],
                meta_37[s_te]["slug_proj"],
            )
        ho_pert_diff_s = max(
            ho_pert_diff_s, p10_bench._max_lines_abs_diff_s(unp_orig_by_s[s_te], unp_ho)
        )

    # 5B: Positive Train Control — perturb training artists in ho_art's train set by +1.210s -> diff MUST be > 0.0s!
    recs_tr_pos: dict[str, dict[str, Any]] = {}
    for s_tr in tr_ho:
        ra_c = copy.deepcopy(fa[(s_tr, tr_hm_ho[s_tr])])
        clip_p = perturb_clip_doc_boundaries(clips_all[s_tr], 1.210)[0]
        t_lines = _verified_lines_from_clip_doc(clip_p)
        t_excl = [
            bool(isinstance(r, dict) and r.get("transcription_excluded") is True)
            for r in clip_p.get("lines", [])
        ]
        T_p, Te_p = match_line_local_and_merged_targets(
            chain_by_sh[(s_tr, tr_hm_ho[s_tr])]["base_94a_p10"],
            t_lines,
            truth_excluded_flags=t_excl,
        )
        ra_c["T"], ra_c["T_exact_line"] = T_p, Te_p
        recs_tr_pos[s_tr] = ra_c

    aux_pos = {
        s_tr: {
            "prof": meta_37[s_tr]["prof"],
            "lead_db": meta_37[s_tr]["lf_levels"],
            "back_db": meta_37[s_tr]["bk_levels"],
            "stem_fs": float(meta_37[s_tr]["lf_fs"]),
        }
        for s_tr in tr_ho
    }
    l2_pos = fit_phase113_sym_abs_1d2d_heads(
        recs_tr_pos,
        rel_tr_ho,
        sym_tr_ho,
        tr_ho,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        alpha_sym_abs=alpha_sym,
        enable_abandoned_sustain_feat=use_absust,
        seeds=4,
        inner_seeds=2,
        aux_by_song=aux_pos,
        return_inner_oof_l2=False,
    )
    assert len(l2_pos) == 2
    pair_pos = (
        fit_phase113_pairwise_heads(
            recs_tr_pos, sym_tr_ho, tr_ho, use_interval_physics=(c5_pm == "int"), seeds=4
        )
        if c5_pm != "none"
        else None
    )
    pos_train_diff_s = 0.0
    pos_train_prob_diff = 0.0
    for s_te in te_ho:
        hk_te = te_hm_ho[s_te]
        ra_te, rr_te, sf_te = fa[(s_te, hk_te)], fr[(s_te, hk_te)], sym113[(s_te, hk_te)]
        pm_pos = predict_phase113_sym_abs_marginal_probabilities(
            l2_pos[0],
            mh_ho,
            svh_ho,
            ra_te,
            rr_te,
            sf_te,
            alpha_sym_abs=alpha_sym,
            enable_abandoned_sustain_feat=use_absust,
        )
        ss_pos = update_phase101_ss_marginal_columns(ss_by_id[id(ra_te)], ra_te, pm_pos)
        ep_pos = {
            "p_marg": pm_pos,
            "ss_meta": {
                "span_meta": ss_pos["span_meta"],
                "span_slices": ss_pos["span_slices"],
                "seam_meta": ss_pos["seam_meta"],
                "seam_slices": ss_pos["seam_slices"],
            },
            "ss_preds": predict_phase101_span_and_seam_probabilities(
                l2_pos[1][0], l2_pos[1][1], ss_pos
            ),
        }
        pp_pos = (
            predict_phase113_pairwise_probabilities(
                pair_pos, sf_te, use_interval_physics=(c5_pm == "int")
            )
            if pair_pos is not None
            else None
        )
        pos_train_prob_diff = max(
            pos_train_prob_diff,
            float(np.max(np.abs(pm_pos["S_good"] - pm_orig_by_s[s_te]["S_good"]))),
            float(np.max(np.abs(pm_pos["E_good"] - pm_orig_by_s[s_te]["E_good"]))),
        )
        if pp_pos is not None and pp_orig_by_s[s_te] is not None:
            pos_train_prob_diff = max(
                pos_train_prob_diff,
                float(np.max(np.abs(pp_pos["S_win"] - pp_orig_by_s[s_te]["S_win"])))  # type: ignore[index]
                if len(pp_pos["S_win"])
                else 0.0,
                float(np.max(np.abs(pp_pos["E_win"] - pp_orig_by_s[s_te]["E_win"])))  # type: ignore[index]
                if len(pp_pos["E_win"])
                else 0.0,
            )
        _, unp_pos, _ = _decode_one_song_p113(
            ra_te,
            ep_pos,
            default_up_37[s_te]["base_94a_p10"],
            default_up_37[s_te]["lines_82ab"],
            bool(meta_37[s_te]["has_anc"]),
            meta_37[s_te]["slug_proj"],
            cfg_ho,
            pair_preds=pp_pos,
            enable_pairwise_margin=bool(op_kw_ho_pert["enable_pairwise_margin"]),
            w_pair_s=float(op_kw_ho_pert["w_pair_s"]),
            tau_pair_s=float(op_kw_ho_pert["tau_pair_s"]),
            w_pair_e=float(op_kw_ho_pert["w_pair_e"]),
            tau_pair_e=float(op_kw_ho_pert["tau_pair_e"]),
        )
        if use_pb:
            unp_pos, _ = _apply_pillar_b_song(
                unp_pos,
                default_up_37[s_te]["lines_82ab"],
                meta_37[s_te],
                default_up_37[s_te],
                sigs_111_37[s_te],
                meta_37[s_te]["slug_proj"],
            )
        pos_train_diff_s = max(
            pos_train_diff_s,
            p10_bench._max_lines_abs_diff_s(unp_orig_by_s[s_te], unp_pos),
        )

    return {
        "held_out_artist": ho_art,
        "held_out_songs": te_ho,
        "shift_s": 1.210,
        "orig_selected_op": orig_op_id,
        "selected_op_after_pert": pert_op_id,
        "max_heldout_decoded_timestamp_diff_s": round(ho_pert_diff_s, 6),
        "max_heldout_prob_diff": round(ho_pert_prob_diff, 6),
        "positive_train_perturbation_max_timestamp_diff_s": round(pos_train_diff_s, 6),
        "positive_train_perturbation_max_prob_diff": round(pos_train_prob_diff, 6),
        "passed": (
            pert_op_id == orig_op_id
            and ho_pert_diff_s == 0.0
            and ho_pert_prob_diff == 0.0
            and pos_train_diff_s > 0.0
            and pos_train_prob_diff > 0.0
        ),
    }


def _cert5_artist_worker(task: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    ho_art, orig_op_ho = task
    res = _run_cert5_artist_perturbation(
        ho_art,
        c5_spec=_G["prom_spec"],
        c5_unproj=_G["prom_unproj"],
        int17=_G["int17"],
        a9_set=_G["a9_set"],
        hash_by_e9_song=_G["hash_by_e9_song"],
        loao_h=_G["loao_h"],
        jam_h=_G["jam_h"],
        fa=_G["fa"],
        fr=_G["fr"],
        sym113=_G["sym113"],
        ss_by_id=_G["ss_by_id"],
        chain_by_sh=_G["chain_by_sh"],
        l622_by_sh=_G["l622_by_sh"],
        default_up_37=_G["default_up_37"],
        meta_37=_G["meta_37"],
        sigs_111_37=_G["sigs_111_37"],
        clips_all=_G["clips_all"],
        op_by_id_105=_G["op_by_id_105"],
        p105_ledger=_G["p105_ledger"],
        ckpt_heads_by_fold=_G["heads_by_fold"],
        te_by_s=_G["te_by_s"],
        orig_op_id=orig_op_ho,
    )
    return (ho_art, res)


def _lines_from_arm_dicts(arm_lines: list[dict[str, Any]]) -> list[Line]:
    out: list[Line] = []
    for ln in arm_lines:
        ws = [
            Word(
                text=str(w["text"]),
                start=w.get("start"),
                end=w.get("end"),
                acoustic_lane=w.get("acoustic_lane"),
            )
            for w in ln.get("words", [])
        ]
        out.append(Line(words=ws, anchor=ln.get("anchor")))
    return out


def run_bored_in_bristol_zero_tuning_check(
    song_dir: Path,
    p105_bundle_path: Path,
    all17_heads: dict[str, Any],
    promoted_cfg: Phase113SymmetricBackboneConfig,
) -> dict[str, Any]:
    """Strictly read-only zero-tuning out-of-sample check on *Alvvays - Bored in Bristol (Mixed Lattice)*."""
    freeze_orig = (
        REPO_ROOT
        / "evals"
        / "runs"
        / "prospective_blind_freeze"
        / "alvvays_bored_in_bristol_blind_freeze.json"
    )
    if not (song_dir.is_dir() and freeze_orig.is_file() and p105_bundle_path.is_file()):
        return {"available": False, "song_dir": str(song_dir)}

    cc_path = song_dir / "cohere_nano_cache.json"
    aln_path = song_dir / "alignment.json"
    if not (cc_path.is_file() and aln_path.is_file()):
        return {"available": False, "song_dir": str(song_dir), "reason": "missing_cache_files"}

    aln_doc = json.loads(aln_path.read_text(encoding="utf-8"))
    cc_doc = json.loads(cc_path.read_text(encoding="utf-8"))
    orig_doc = json.loads(freeze_orig.read_text(encoding="utf-8"))
    p105_bundle, _ = FrozenPhase105ZeroEncoderDampingBundle.load(
        p105_bundle_path, verify_code_sha=True
    )

    orig_82ab = _lines_from_arm_dicts(orig_doc["frozen_arms"]["p72ab_plus_p82ab_combined"])
    orig_621a = _lines_from_arm_dicts(orig_doc["frozen_arms"]["p621a_hardened_onsets"])
    orig_72ab = _lines_from_arm_dicts(orig_doc["frozen_arms"]["p72ab_combined_rescue"])
    orig_cold = _lines_from_arm_dicts(orig_doc["frozen_arms"]["cold"])
    orig_anc = _lines_from_arm_dicts(orig_doc["frozen_arms"]["anchored"])
    orig_nano = _lines_from_arm_dicts(orig_doc["frozen_arms"]["cohere_nano_10ms_raw"])
    asr_doc = (cc_doc.get("full_song") or {}).get("cohere_verbatim_asr_10ms")
    sel_wins = list(cc_doc.get("windows") or [])
    has_anc = bool(orig_doc.get("has_machine_anchors", True))

    prof_cache = ContentAddressedProfileCache()
    stem_name = str(aln_doc.get("stem", "vocals.wav"))
    prof = prof_cache.get_or_extract_label_free_profile(
        song_dir, stem_name=stem_name, use_f0=True, use_ctc_posteriors=True
    )
    if prof is None:
        return {"available": False, "song_dir": str(song_dir), "reason": "missing_profile"}

    lead_wav = song_dir / "stems" / "lead.wav"
    back_wav = song_dir / "stems" / "backing.wav"
    lead_db = back_db = None
    stem_fs = 0.05
    if lead_wav.exists() and back_wav.exists():
        lf = extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        bf = extract_vocal_features(back_wav, use_vad=False, use_f0=False)
        lead_db, back_db, stem_fs = lf.levels_db, bf.levels_db, float(lf.frame_s)

    st = prepare_phase105_song_inference_state(
        orig_82ab,
        orig_nano,
        asr_doc,
        sel_wins,
        prof,
        p105_bundle,
        lines_621a=orig_621a,
        lines_72ab=orig_72ab,
        cold_lines=orig_cold,
        anchored_lines=orig_anc,
        has_machine_anchors=has_anc,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=stem_fs,
    )
    p105_lines = apply_phase101_endpoint_array_to_lines(st["working_base"], st["arr"])
    sym_f = build_phase113_symmetric_features(
        st["rec_abs"],
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        stem_frame_s=stem_fs,
        enable_abandoned_sustain_feat=promoted_cfg.enable_abandoned_sustain_feat,
    )

    p105_mh = (
        p105_bundle.abs_start_head,
        p105_bundle.abs_end_head,
        p105_bundle.rel_start_head,
        p105_bundle.rel_end_head,
    )
    p105_svh = (p105_bundle.sev_start_head, p105_bundle.sev_end_head)

    if promoted_cfg.enable_sym_backbone:
        abs_k = "absust_abs" if promoted_cfg.enable_abandoned_sustain_feat else "dpfix_abs"
        pair_k = "absust_pair" if promoted_cfg.enable_abandoned_sustain_feat else "dpfix_pair"
        p_marg_113 = predict_phase113_sym_abs_marginal_probabilities(
            all17_heads[abs_k],
            p105_mh,
            p105_svh,
            st["rec_abs"],
            st["rec_rel"],
            sym_f,
            alpha_sym_abs=promoted_cfg.alpha_sym_abs,
            alpha_rel_harm=p105_bundle.alpha_rel,
            enable_abandoned_sustain_feat=promoted_cfg.enable_abandoned_sustain_feat,
        )
        ss_rec_113 = build_phase103_dedup_span_and_seam_tensors(
            st["rec_abs"],
            p_marg_113,
            prof,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
            stem_frame_s=stem_fs,
        )
        ss_preds_113 = predict_phase101_span_and_seam_probabilities(
            all17_heads[pair_k][0], all17_heads[pair_k][1], ss_rec_113
        )
    else:
        p_marg_113 = st["p_marg"]
        ss_rec_113 = st["ss_rec"]
        ss_preds_113 = st["ss_preds"]

    pair_preds_113 = None
    if promoted_cfg.enable_pairwise_margin and (
        promoted_cfg.w_pair_s > 0.0 or promoted_cfg.w_pair_e > 0.0
    ):
        p_key = "pair_int" if promoted_cfg.use_interval_physics else "pair_ni"
        pair_preds_113 = predict_phase113_pairwise_probabilities(
            all17_heads[p_key],
            sym_f,
            use_interval_physics=promoted_cfg.use_interval_physics,
        )

    arr_113 = decode_phase113_symmetric_backbone_viterbi(
        st["rec_abs"],
        p_marg_113,
        ss_rec_113,
        ss_preds_113,
        pair_preds=pair_preds_113,
        enable_pairwise_margin=promoted_cfg.enable_pairwise_margin,
        w_pair_s=promoted_cfg.w_pair_s,
        tau_pair_s=promoted_cfg.tau_pair_s,
        w_pair_e=promoted_cfg.w_pair_e,
        tau_pair_e=promoted_cfg.tau_pair_e,
        has_machine_anchors=has_anc,
        abstain_to_621a=p105_bundle.abstain_to_621a,
        eta_mbr=p105_bundle.eta_mbr,
        mbr_sharpness=p105_bundle.mbr_sharpness,
        clone_bw_ms=p105_bundle.clone_bw_ms,
        alpha_span_post=p105_bundle.alpha_span_post,
        lam_1d=p105_bundle.lam_1d,
        gamma_span=p105_bundle.gamma_span,
        harm_beta_span=p105_bundle.harm_beta_span,
        harm_beta_s=p105_bundle.harm_beta_s,
        harm_beta_e=p105_bundle.harm_beta_e,
        beta_sev_s=p105_bundle.beta_sev_s,
        beta_sev_e=p105_bundle.beta_sev_e,
        abandoned_vo_hinge_s=p105_bundle.abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=p105_bundle.abandoned_vo_hinge_e,
        tau_anchored=p105_bundle.tau_anchored,
        tau_anchor_free=p105_bundle.tau_anchor_free,
        tau_vocable_bonus=p105_bundle.tau_vocable_bonus,
        gamma_seam=p105_bundle.gamma_seam,
        harm_beta_seam=p105_bundle.harm_beta_seam,
        kappa_corrob_vo=p105_bundle.kappa_corrob_vo,
        mm_beta_pen=p105_bundle.mm_beta_pen,
        mm_beta_seam=p105_bundle.mm_beta_seam,
        eta_coh_nonbase=p105_bundle.eta_coh_nonbase,
        coh_tol_ms=p105_bundle.coh_tol_ms,
        c0_ac_mult=p105_bundle.c0_ac_mult,
        eta_c0_pen=p105_bundle.eta_c0_pen,
    )
    p113_lines = apply_phase101_endpoint_array_to_lines(st["working_base"], arr_113)
    pb_edits = 0
    if promoted_cfg.enable_pillar_b:
        pb_res = apply_phase111_release_physics(
            p113_lines,
            prof,
            full_nano_lines=orig_nano,
            asr_doc=asr_doc,
            selected_windows=sel_wins,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
            stem_frame_s=stem_fs,
            config=_PB_CFG,
        )
        p113_lines = pb_res.lines
        pb_edits = int(pb_res.pillar_b_edits_count)

    non_enlarging = _lines_preserve_explicit_lane_non_enlargement(orig_82ab, p113_lines)
    pf_issues = _check_structural_integrity(p113_lines, float(prof.duration), ear_verified=False)
    pf_fails = [iss.code for iss in pf_issues if iss.severity == "fail"]

    total_edits_vs_p105 = 0
    for la, lb in zip(p105_lines, p113_lines, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
            if (
                wa.start is not None
                and wb.start is not None
                and wa.end is not None
                and wb.end is not None
            ) and (
                abs(float(wa.start) - float(wb.start)) > 1e-4
                or abs(float(wa.end) - float(wb.end)) > 1e-4
            ):
                total_edits_vs_p105 += 1

    spotlight: list[dict[str, Any]] = []
    for p_num in (2, 3, 4, 5):
        li = p_num - 1
        if li < len(p105_lines) and p105_lines[li].words:
            wi = len(p105_lines[li].words) - 1
            wb = p105_lines[li].words[wi]
            wa = p113_lines[li].words[wi]
            spotlight.append(
                {
                    "line_label": f"P{p_num}",
                    "word": wb.text,
                    "before_start_s": round(float(wb.start), 3) if wb.start is not None else None,
                    "before_end_s": round(float(wb.end), 3) if wb.end is not None else None,
                    "after_start_s": round(float(wa.start), 3) if wa.start is not None else None,
                    "after_end_s": round(float(wa.end), 3) if wa.end is not None else None,
                    "delta_start_s": (
                        round(float(wa.start) - float(wb.start), 3)
                        if (wb.start is not None and wa.start is not None)
                        else 0.0
                    ),
                    "delta_end_s": (
                        round(float(wa.end) - float(wb.end), 3)
                        if (wb.end is not None and wa.end is not None)
                        else 0.0
                    ),
                }
            )

    return {
        "available": True,
        "song": "Alvvays - Bored in Bristol (Mixed Lattice)",
        "zero_tuning_out_of_sample": True,
        "line_count": len(p105_lines),
        "total_word_edits_vs_p105": int(total_edits_vs_p105),
        "pillar_b_edits_count": pb_edits,
        "non_enlarging_ok": bool(non_enlarging),
        "preflight_fail_codes": pf_fails,
        "spotlight_p2_p5": spotlight,
    }


def _render_phase113_readme_markdown(ledger: dict[str, Any]) -> str:
    arms = ledger["arms"]
    gates = ledger["subtraction_gate_by_arm"]
    certs = ledger["certificates"]
    bib = ledger["bored_in_bristol_zero_tuning_check"]
    prom_key = ledger["promoted_arm"]

    def _fmt_row(key: str, display: str, note: str, *, bold: bool = False) -> str:
        r = arms[key]
        g = gates.get(key)
        b = "**" if bold else ""
        int_c = f"{b}`{r['int17_corr_words']}` (`{r['int17_pure_timing_words']}p`, `{r['int17_delta_vs_p105']:+d}`){b}"
        isev = f"{b}`{r['int17_new_sev_vs_621a'][0]}+{r['int17_new_sev_vs_621a'][1]}` / `{r['int17_new_sev_vs_p105'][0]}+{r['int17_new_sev_vs_p105'][1]}`{b}"
        iln = f"{b}`+{r['int17_lines_fixed_broken_vs_621a'][0]}/-{r['int17_lines_fixed_broken_vs_621a'][1]}`{b}"
        ns = r.get("nostem_audit")
        ns_c = f"{b}`{ns['int17_corr_words']}` / `{ns['jam20_corr_words']}`{b}" if ns else "`n/a`"
        jam_c = f"{b}`{r['jam20_corr_words']}` (`{r['jam20_delta_vs_p105']:+d}`){b}"
        jsev = f"{b}`{r['jam20_new_sev_vs_621a'][0]}+{r['jam20_new_sev_vs_621a'][1]}` / `{r['jam20_new_sev_vs_p105'][0]}+{r['jam20_new_sev_vs_p105'][1]}`{b}"
        jln = f"{b}`+{r['jam20_lines_fixed_broken_vs_621a'][0]}/-{r['jam20_lines_fixed_broken_vs_621a'][1]}`{b}"
        all_c = f"{b}`{r['all37_corr_words']:,}` (`{r['all37_delta_vs_p105']:+d}`){b}"
        gate_c = (
            f"{b}`{g['clauses_passed']}/{g['clauses_total']}`{b}" if g is not None else "Reference"
        )
        return f"| {b}{display}{b} | {int_c} | {isev} | {iln} | {ns_c} | {jam_c} | {jsev} | {jln} | {all_c} | {gate_c} | {note} |"

    arm_specs = [
        ("ctrl_621a", "`6.2.1A` (Strictly Nested)", "Production pre-lattice control"),
        ("phase105_baseline", "`Phase 10.5` (`P0`)", "Active neural MBR baseline (`1,484`)"),
        (
            "phase111_pillar_b",
            "`Phase 11.1 Pillar B`",
            "P10.5 + Voiced-Sustain Protector (`1,478`)",
        ),
        (
            "phase112_promoted",
            "`Phase 11.2 Promoted`",
            "Lever 1 `M_pair (no_int, nested)` (`1,467`)",
        ),
        (
            "phase112_plus_pillar_b",
            "`Phase 11.2 + Phase 11.1 Pillar B`",
            "Previous frontier to beat (`< 1,461`)",
        ),
        (
            "p113_dpfix_standalone",
            "`p113_dpfix_standalone`",
            "`L2_v1_dpFix_a50` standalone (without Pillar B)",
        ),
        (
            "p113_dpfix_nested_noint_standalone",
            "`p113_dpfix_nested_noint_standalone`",
            "`L2_v1_dpFix_a50 + Nested M_pair(no_int)` (without PB)",
        ),
        (
            "p113_dpfix_nested_int_standalone",
            "`p113_dpfix_nested_int_standalone`",
            "`L2_v1_dpFix_a50 + Nested M_pair(int)` (without PB)",
        ),
        (
            "p113_dpfix_absust_a35_standalone",
            "`p113_dpfix_absust_a35_standalone`",
            "Backup `+1` `abSust` arm (`alpha=0.35`, without PB)",
        ),
        (
            "p113_dpfix_pb",
            "`p113_dpfix_pb`",
            "`L2_v1_dpFix_a50 + Phase 11.1 Pillar B` (`+0` dims/hyperparams)",
        ),
        (
            "p113_dpfix_nested_noint_pb",
            "`p113_dpfix_nested_noint_pb`",
            "`L2_v1_dpFix_a50 + Nested M_pair(no_int) + Pillar B`",
        ),
        (
            "p113_dpfix_nested_int_pb",
            "`p113_dpfix_nested_int_pb`",
            "`L2_v1_dpFix_a50 + Nested M_pair(int) + Pillar B`",
        ),
        (
            "p113_dpfix_absust_a35_pb",
            "`p113_dpfix_absust_a35_pb`",
            "`L2_v1_dpFix_abSust_a35 + Phase 11.1 Pillar B`",
        ),
        (
            "p113_dpfix_fixed_int_w35_pb",
            "`p113_dpfix_fixed_int_w35_pb` *(Ablation)*",
            "Transparent fixed `int w=0.35` ablation (never promoted over nested)",
        ),
    ]
    rows_md = "\n".join(
        _fmt_row(k, disp, note, bold=(k == prom_key)) for k, disp, note in arm_specs if k in arms
    )

    display_arm_key = prom_key if prom_key in arms else "phase112_plus_pillar_b"
    prom = arms[display_arm_key]
    dist_all = prom["north_star_song_dist_all37"]
    dist_int = prom["north_star_song_dist_int17"]
    dist_jam = prom["north_star_song_dist_jam20"]

    c1 = certs["cert1_stale_floor_plus_minus_12db_float32_gain_invariance"]
    c2 = certs["cert2_editorial_punctuation_parens_role_route_singer_invariance"]
    c3 = certs["cert3_overlap_non_enlargement_preflight_runtime_warnings"]
    c4 = certs["cert4_synthetic_nostem_stress_audit_all37"]
    c5 = certs["cert5_heldout_artist_perturbation_zero_leakage_and_pos_ctrl"]
    c6 = certs["cert6_base_blindness_permutation_contract"]

    c5_art_order = c5.get("artists_order") or list(c5["artists"].keys())
    c5_parts = [
        f"`{a}` (`op={c5['artists'][a]['orig_selected_op']}`): "
        f"`ho_diff={c5['artists'][a]['max_heldout_decoded_timestamp_diff_s']:.6f}s`, "
        f"`ho_prob={c5['artists'][a]['max_heldout_prob_diff']:.6f}`, "
        f"`pos_ctrl={c5['artists'][a]['positive_train_perturbation_max_timestamp_diff_s']:.6f}s` "
        f"(`prob={c5['artists'][a]['positive_train_perturbation_max_prob_diff']:.4f}`)"
        for a in c5_art_order
    ]
    c5_summary_str = "; ".join(c5_parts)
    c5_scope_str = str(c5.get("cert5_scope_note") or "").strip()
    c5_scope_suffix = f" — {c5_scope_str}" if c5_scope_str else ""

    gov = ledger.get("promotion_governance_note") or {}
    gov_expl = str(gov.get("explanation") or "").strip()
    gov_grid = gov.get("all_int17_grid_summary") or {}
    gov_active = gov.get("active_outer_folds_by_nested_arm") or {}
    gov_delta = gov.get("outer_delta_vs_dpfix_pb") or {}
    gov_eq_dpfix = gov.get("deployed_default_config_equivalent_to_dpfix_pb")
    gov_block = ""
    if gov:
        ni_grid_str = ", ".join(
            f"`{op}` ({desc})" for op, desc in (gov_grid.get("no_int") or {}).items()
        )
        int_grid_str = ", ".join(
            f"`{op}` ({desc})" for op, desc in (gov_grid.get("int") or {}).items()
        )
        gov_block = (
            "### Promotion Governance & `all_int17` Inner-OOF Selection Transparency\n\n"
            f"- **Summary:** {gov_expl}\n"
            f"- **Deployed `Default Config` Equivalent to Zero-Hyperparam `p113_dpfix_pb`:** `{gov_eq_dpfix}`\n"
            f"- **`all_int17` Inner-OOF Grid (`M_pair no_int` -> `{gov.get('all_int17_selected_ops', {}).get('no_int')}`):** {ni_grid_str}\n"
            f"- **`all_int17` Inner-OOF Grid (`M_pair int` -> `{gov.get('all_int17_selected_ops', {}).get('int')}`):** {int_grid_str}\n"
            f"- **Active Non-`ABSTAIN` Outer LOAO-13 Folds:** `no_int = {json.dumps(gov_active.get('no_int', {}), sort_keys=True)}`, "
            f"`int = {json.dumps(gov_active.get('int', {}), sort_keys=True)}`\n"
            f"- **Outer Delta of Selected Arm vs `p113_dpfix_pb`:** "
            f"`Int-17 = {int(gov_delta.get('int17_total_delta', 0)):+d}`, "
            f"`Jam-20 = {int(gov_delta.get('jam20_total_delta', 0)):+d}`, "
            f"`All-37 = {int(gov_delta.get('all37_total_delta', 0)):+d}` "
            f"(`int17_changed_songs = {json.dumps(gov_delta.get('int17_changed_songs', {}), sort_keys=True)}`, "
            f"`jam20_changed_songs = {json.dumps(gov_delta.get('jam20_changed_songs', {}), sort_keys=True)}`)\n\n"
        )

    bib_rows = ""
    if bib.get("available"):
        bib_rows = "\n".join(
            f"| `{sp['line_label']}` | `{sp['word']}` | `{sp['before_start_s']:.3f}-{sp['before_end_s']:.3f}s` | "
            f"`{sp['after_start_s']:.3f}-{sp['after_end_s']:.3f}s` | `{sp['delta_start_s']:+.3f}s / {sp['delta_end_s']:+.3f}s` |"
            for sp in bib.get("spotlight_p2_p5", [])
        )
    else:
        bib_rows = "| n/a | n/a | n/a | n/a | Track unavailable |"

    return (
        "# Phase 11.3 — Clean-Room `Lever 2` (`M_sym_abs` `1D->2D` Multi-Partner CTC DP Fix) + De-Coupled `M_pair` + `Phase 11.1 Pillar B` Ledger\n\n"
        "## Governance, Zero-Touch `Jamendo-20` Discipline & Provenance (`AGENTS.md` §4)\n\n"
        f"- **Phase 11.3 Standalone Code SHA-256:** `{ledger['phase113_code_sha256']}`\n"
        f"- **Phase 11.3 Transitive Code SHA-256:** `{ledger['phase113_transitive_code_sha256']}`\n"
        f"- **Ledger Payload SHA-256:** `{ledger['ledger_payload_sha256']}`\n"
        f"- **Promoted Subtraction-Gate Survivor:** `{prom_key}` (`{ledger['promotion_status']}`)\n"
        f"- **Default Config:** `{json.dumps(ledger['default_config'], sort_keys=True)}`\n"
        f"- **Subtraction Gate Verdict:** `{json.dumps(ledger['subtraction_gate_verdict'], sort_keys=True)}`\n"
        "- **Protected Boundaries:** `0` edits to all `10` `PHASE105_TRANSITIVE_CODE_FILES`, `4` `MIXED_PERFORMANCE_LATTICE_CODE_FILES`, "
        "`phase111_release_physics.py`, `phase112_symmetric_boundary_scoring.py`, `evals/models/*.json`, sealed goldens, sealed `#18-#20`, or `/Users/aseo/deepcuts/*`. `$0.00` cloud spend.\n"
        "- **Zero-Touch `Jamendo-20` Protocol:** `jamendolyrics_used_in_training = False`. All feature verification (`dpFix`, `abSust`), "
        "inner-OOF calibration, and model freezing ran strictly on `Int-17` ONLY; `Jamendo-20` ran ONCE inside `--write` with zero post-hoc tuning.\n\n"
        f"{gov_block}"
        "## 1. 37-Song (`Int-17` `LOAO-13` + Zero-Touch `Jamendo-20`) Scoreboard\n\n"
        "| Arm | `Int-17` (`Pure`, `Δ10.5`) | `Int-17` `newSev` (`621a`/`10.5`) | `Int-17` Lines (`621a`) | `noStem` (`Int17`/`Jam20`) | `Jam-20` (`Δ10.5`) | `Jam-20` `newSev` (`621a`/`10.5`) | `Jam-20` Lines (`621a`) | `All-37` (`Δ10.5`) | Gate | Notes |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n"
        f"{rows_md}\n\n"
        "## 2. North Star Song-Level Distribution & Wins/Losses (`Selected`: `"
        f"{display_arm_key}`)\n\n"
        f"- **All-37 (`W/T/L` vs `10.5` = `{prom['all37_songs_wtl_vs_p105']}`):** "
        f"`0-corr={dist_all['zero_corr']}`, `matched-zero={dist_all['matched_zero']}`, `<=2={dist_all['le_2']}`, "
        f"`<=5={dist_all['le_5']}`, `6-10={dist_all['bucket_6_10']}`, `11+={dist_all['bucket_11_plus']}`\n"
        f"- **Int-17 (`W/T/L` vs `10.5` = `{prom['int17_songs_wtl_vs_p105']}`):** "
        f"`0-corr={dist_int['zero_corr']}`, `matched-zero={dist_int['matched_zero']}`, `<=2={dist_int['le_2']}`, "
        f"`<=5={dist_int['le_5']}`, `6-10={dist_int['bucket_6_10']}`, `11+={dist_int['bucket_11_plus']}`\n"
        f"- **Jam-20 (`W/T/L` vs `10.5` = `{prom['jam20_songs_wtl_vs_p105']}`):** "
        f"`0-corr={dist_jam['zero_corr']}`, `matched-zero={dist_jam['matched_zero']}`, `<=2={dist_jam['le_2']}`, "
        f"`<=5={dist_jam['le_5']}`, `6-10={dist_jam['bucket_6_10']}`, `11+={dist_jam['bucket_11_plus']}`\n\n"
        "## 3. All 6 Mandatory Verification Certificates (`37 / 37` Songs)\n\n"
        f"1. **Cert 1 (`±12 dB` + Arbitrary `(-7.35, +3.37 dB)` Stale-Floor [Opp-Sign + Same-Sign + `noStem`] & Sync `±12 dB`, `{c1['songs_tested']}` songs):** "
        f"`feat64 = {c1['stale_floor_phase113_max_feature_diff_f64']:.6f}`, "
        f"`feat32_12 = {c1['stale_floor_phase113_max_feature_diff_12db']:.6f}`, "
        f"`feat32_arb = {c1['stale_floor_phase113_max_feature_diff_arb']:.6f}`, "
        f"`max_decoded_diff = {c1['stale_floor_phase113_max_decoded_diff_s']:.6f}s`, "
        f"`sync_e2e_max_decoded_diff = {c1['sync_e2e_max_decoded_diff_s']:.6f}s` (`PASS = {c1['passed']}`)\n"
        f"2. **Cert 2 (Symmetric + Asymmetric `lines`-Only Editorial / Parens / Quotes / `role` / `ROUTE` / `singer` Invariance, `{c2['songs_tested']}` songs):** "
        f"`max_decoded_timestamp_diff_s = {c2['max_decoded_timestamp_diff_s']:.6f}s` (`PASS = {c2['passed']}`)\n"
        f"3. **Cert 3 (`(0, 0)` Explicit-Lane Overlap Non-Enlargement + `preflight.py` + `RuntimeWarning=error`, `{c3['songs_tested']}` songs):** "
        f"`overlap_enlargements = {c3['explicit_lane_overlap_enlargements']}`, `preflight_fail_songs = {c3['preflight_fail_songs']}`, "
        f"`max_const_dev = {c3['max_const_dev']:.3e}` (`PASS = {c3['passed']}`)\n"
        f"4. **Cert 4 (Synthetic `noStem` All-37 Stress Audit, `{c4['arm_tested']}` vs `P10.5 noStem`):** "
        f"`Int-17 = {c4['int17_corr_words']}` (`{c4['int17_pure_timing_words']}p`, `newSev 621a/10.5 = {c4['int17_new_sev_vs_621a']}/{c4['int17_new_sev_vs_p105']}`, vs `P10.5 = {c4['p105_nostem_reference']['int17_corr_words']}`), "
        f"`Jam-20 = {c4['jam20_corr_words']}` (`newSev 621a/10.5/P10.5ns = {c4['jam20_new_sev_vs_621a']}/{c4['jam20_new_sev_vs_p105']}/{c4['jam20_new_sev_vs_p105_nostem']}`, vs `P10.5 = {c4['p105_nostem_reference']['jam20_corr_words']}`), "
        f"`All-37 = {c4['all37_corr_words']:,}` (vs `P10.5 = {c4['p105_nostem_reference']['all37_corr_words']:,}`, `PASS = {c4['passed']}`)\n"
        f"5. **Cert 5 (End-to-End Held-Out Artist Perturbation `+1.210s` Zero-Leakage + Positive Train Control):** "
        f"{c5_summary_str} (`PASS = {c5['passed']}`){c5_scope_suffix}\n"
        f"6. **Cert 6 (Base-Blindness Contract, `{c6['songs_tested']}` songs, `dpFix` + `abSust`):** "
        f"`max_x_sym_diff = {c6['max_x_sym_diff']:.6f}` (`PASS = {c6['passed']}`)\n\n"
        "## 4. Bonus Zero-Tuning Check — *Alvvays — Bored in Bristol (Mixed Lattice)*\n\n"
        f"- **Total Word Edits vs `Phase 10.5`:** `{bib.get('total_word_edits_vs_p105', 0)}` "
        f"(`pillar_b_edits = {bib.get('pillar_b_edits_count', 0)}`), "
        f"`non_enlarging_ok = {bib.get('non_enlarging_ok')}`, `preflight_fail_codes = {bib.get('preflight_fail_codes')}`\n\n"
        "| Line | Word | Before (`Phase 10.5`) | After (`Phase 11.3`) | Delta (`start / end`) |\n"
        "| :---: | :---: | :---: | :---: | :---: |\n"
        f"{bib_rows}\n"
    )


def verify_ledger_only(ledger_path: Path, readme_path: Path | None = None) -> None:
    """Fast `<2s` hermetic read-only check of Phase 11.3 code SHA, transitive SHA, ledger SHA, and README parity."""
    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        live_sha = compute_phase113_symmetric_backbone_code_sha256()
        live_trans_sha = compute_phase113_transitive_code_sha256()
        assert ledger["phase113_code_sha256"] == live_sha, (
            f"Phase 11.3 code SHA mismatch: {ledger['phase113_code_sha256']} != {live_sha}"
        )
        assert ledger["phase113_transitive_code_sha256"] == live_trans_sha, (
            f"Phase 11.3 transitive SHA mismatch: {ledger['phase113_transitive_code_sha256']} != {live_trans_sha}"
        )
        expected_sha = _compute_ledger_payload_sha256(ledger)
        assert ledger["ledger_payload_sha256"] == expected_sha, (
            f"Phase 11.3 ledger payload SHA mismatch: {ledger['ledger_payload_sha256']} != {expected_sha}"
        )
        assert ledger["jamendolyrics_used_in_training"] is False
        assert ledger["zero_touch_jamendo20_protocol"] is True
        assert ledger["zero_song_specific_rules"] is True

        default_cfg = Phase113SymmetricBackboneConfig()
        assert ledger["default_config"] == default_cfg.to_json_dict(), (
            f"Default Phase113SymmetricBackboneConfig() drift vs ledger default_config: "
            f"{default_cfg.to_json_dict()} != {ledger['default_config']}"
        )

        certs = ledger["certificates"]
        for ck in (
            "cert1_stale_floor_plus_minus_12db_float32_gain_invariance",
            "cert2_editorial_punctuation_parens_role_route_singer_invariance",
            "cert3_overlap_non_enlargement_preflight_runtime_warnings",
            "cert4_synthetic_nostem_stress_audit_all37",
            "cert5_heldout_artist_perturbation_zero_leakage_and_pos_ctrl",
            "cert6_base_blindness_permutation_contract",
        ):
            assert certs[ck]["passed"] is True, f"Certificate failed in ledger: {ck}"

        eff_readme = readme_path if readme_path is not None else (ledger_path.parent / "README.md")
        if eff_readme.is_file():
            expected_md = _render_phase113_readme_markdown(ledger)
            actual_md = eff_readme.read_text(encoding="utf-8")
            assert actual_md == expected_md, f"README drift vs {ledger_path} at {eff_readme}!"

    prom_key = ledger["promoted_arm"]
    disp_key = prom_key if prom_key in ledger["arms"] else "phase112_plus_pillar_b"
    prom = ledger["arms"][disp_key]
    print(
        f"Phase 11.3 ledger verified OK: code_sha={live_sha[:12]}... trans_sha={live_trans_sha[:12]}... "
        f"ledger_sha={expected_sha[:12]}... promoted={prom_key} "
        f"Int-17={prom['int17_corr_words']}({prom['int17_pure_timing_words']}p) "
        f"Jam-20={prom['jam20_corr_words']} All-37={prom['all37_corr_words']}",
        flush=True,
    )


def run_full_phase113_benchmark(
    *,
    up_state_path: Path,
    primitives_path: Path,
    ckpt_path: Path,
    p105_ledger_path: Path,
    p112_ledger_path: Path,
    p105_bundle_path: Path,
    bored_in_bristol_dir: Path,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    live_code_sha = compute_phase113_symmetric_backbone_code_sha256()
    live_trans_sha = compute_phase113_transitive_code_sha256()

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
    a9_set = up_state["a9_set"]
    hash_by_e9_song = up_state["hash_by_e9_song"]
    chain_by_sh = up_state["chain_by_sh"]
    default_up_37 = up_state["default_up_37"]
    loao_h = up_state["loao13_hash_by_song"]
    jam_h = up_state["jam_hash_by_song"]
    clips_all = {s: meta_37[s]["clip"] for s in all37}
    p105_ledger = json.loads(p105_ledger_path.read_text(encoding="utf-8"))
    p112_ledger = json.loads(p112_ledger_path.read_text(encoding="utf-8"))

    needed_sh: set[tuple[str, str]] = set()
    for f_tag in ["all_int17"] + artists:
        tr_s = (
            list(int17)
            if f_tag == "all_int17"
            else [s for s in int17 if canonical_artist_fold(s) != f_tag]
        )
        te_s = (
            list(jam20)
            if f_tag == "all_int17"
            else [s for s in int17 if canonical_artist_fold(s) == f_tag]
        )
        tr_hm, te_hm, in_hms, val_hm = p10_bench._resolve_fold_hashes(
            f_tag, tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
        )
        needed_sh |= set(tr_hm.items()) | set(te_hm.items()) | set(val_hm.items())
        for hm in in_hms:
            needed_sh |= set(hm.items())

    prim_needed = {sh: prim_by_sh[sh] for sh in needed_sh}
    del prim_by_sh
    gc.collect()

    t_sig = time.perf_counter()
    sigs_37 = {
        s: extract_phase112_precomputed_signals(
            meta_37[s]["prof"],
            lead_levels_db=meta_37[s]["lf_levels"],
            backing_levels_db=meta_37[s]["bk_levels"],
            stem_frame_s=float(meta_37[s]["lf_fs"]),
        )
        for s in all37
    }
    sigs_ns_37 = {
        s: extract_phase112_precomputed_signals(
            meta_37[s]["prof"],
            lead_levels_db=None,
            backing_levels_db=None,
            stem_frame_s=0.05,
        )
        for s in all37
    }
    sigs_111_37 = {
        s: extract_phase111_acoustic_signals(
            meta_37[s]["prof"],
            lead_levels_db=meta_37[s]["lf_levels"],
            backing_levels_db=meta_37[s]["bk_levels"],
            stem_frame_s=float(meta_37[s]["lf_fs"]),
        )
        for s in all37
    }
    sigs_111_ns_37 = {
        s: extract_phase111_acoustic_signals(
            meta_37[s]["prof"],
            lead_levels_db=None,
            backing_levels_db=None,
            stem_frame_s=0.05,
        )
        for s in all37
    }
    print(
        f"[Signals] Precomputed 37 normal + 37 noStem gain-invariant signals in {time.perf_counter() - t_sig:.1f}s",
        flush=True,
    )

    _G.clear()
    _G.update(
        {
            "meta_37": meta_37,
            "prim_needed": prim_needed,
            "sigs_37": sigs_37,
            "sigs_ns_37": sigs_ns_37,
            "loao_h": loao_h,
            "jam_h": jam_h,
            "int17_set": set(int17),
            "heads_by_fold": ckpt["heads_by_fold"],
        }
    )
    n_procs = min(8, os.cpu_count() or 4)
    ctx = mp.get_context("fork")

    t_feat = time.perf_counter()
    with ctx.Pool(processes=n_procs) as pool:
        built_sh = pool.map(_build_sh_worker, sorted(needed_sh))
        built_ns = pool.map(_build_nostem_worker, all37)

    fa, fr, l622_by_sh, ss_by_id, sym113, sym112_p = {}, {}, {}, {}, {}, {}
    for sh, (ra, rr, l622, ss_t, sy113, sy112_pair) in built_sh:
        fa[sh], fr[sh], l622_by_sh[sh], ss_by_id[id(ra)] = ra, rr, l622, ss_t
        sym113[sh], sym112_p[sh] = sy113, sy112_pair

    fa_ns, fr_ns, ss_ns, ep_ns_105, sym113_ns, sym112_p_ns = {}, {}, {}, {}, {}, {}
    for s, (ra_n, rr_n, ss_n, ep_n, sy113_n, sy112_n_pair) in built_ns:
        fa_ns[s], fr_ns[s], ss_ns[s], ep_ns_105[s] = ra_n, rr_n, ss_n, ep_n
        sym113_ns[s], sym112_p_ns[s] = sy113_n, sy112_n_pair
    print(
        f"[Features] Built {len(needed_sh)} trajectories + 37 noStem in {time.perf_counter() - t_feat:.1f}s",
        flush=True,
    )

    # === 1. Exact Phase 10.5 & Phase 11.1 Pillar B Baseline Parity + 0.000000s Identity ===
    op_by_id_105 = {
        g["op_id"]: g
        for g in make_phase105_operating_grid(
            "r2_mbr25",
            eta_mbr=0.55,
            clone_bw_ms=25.0,
            eta_coh_nonbase=0.14,
            coh_tol_ms=25,
            c0_ac_mult=0.50,
            eta_c0_pen=0.035,
        )
    }
    ctrl621_unproj: dict[str, list[Line]] = {}
    ctrl621_proj: dict[str, list[Line]] = {}
    ctrl622_proj: dict[str, list[Line]] = {}
    p105_unproj: dict[str, list[Line]] = {}
    p105_proj: dict[str, list[Line]] = {}
    p105_ns_unproj: dict[str, list[Line]] = {}
    p105_ns_proj: dict[str, list[Line]] = {}
    p111_pb_unproj: dict[str, list[Line]] = {}
    p111_pb_proj: dict[str, list[Line]] = {}
    p111_pb_ns_proj: dict[str, list[Line]] = {}
    raw82_by_song: dict[str, list[Line]] = {}

    for s in all37:
        m = meta_37[s]
        u = default_up_37[s]
        hk = loao_h[s] if s in loao_h else jam_h[s]
        slug_proj = m["slug_proj"] if s in int17 else None
        has_anc = bool(m["has_anc"]) if s in int17 else False
        raw82_by_song[s] = u["lines_82ab"]
        ctrl621_unproj[s] = u["lines_621a"]
        ctrl621_proj[s] = p10_bench._project_song_lines(slug_proj, u["lines_621a"])
        ctrl622_proj[s] = p10_bench._project_song_lines(slug_proj, l622_by_sh[(s, hk)])
        fold_key = canonical_artist_fold(s) if s in int17 else "all_int17"
        cfg_105 = op_by_id_105[p105_ledger["selected_operating_point_by_fold"][fold_key]]
        arr_105, proj_105 = _decode_one_song_prod(
            fa[(s, hk)],
            ckpt["te_oof"][s],
            u["base_94a_p10"],
            u["lines_82ab"],
            has_anc,
            slug_proj,
            cfg_105,
        )
        p105_unproj[s] = apply_phase101_endpoint_array_to_lines(u["base_94a_p10"], arr_105)
        p105_proj[s] = proj_105

        _, p105_ns_unproj[s], p105_ns_proj[s] = _decode_one_song_p113(
            fa_ns[s],
            ep_ns_105[s],
            u["base_94a_p10"],
            u["lines_82ab"],
            has_anc,
            slug_proj,
            cfg_105,
            enable_pairwise_margin=False,
        )
        p111_pb_unproj[s], p111_pb_proj[s] = _apply_pillar_b_song(
            p105_unproj[s], u["lines_82ab"], m, u, sigs_111_37[s], slug_proj, is_nostem=False
        )
        _, p111_pb_ns_proj[s] = _apply_pillar_b_song(
            p105_ns_unproj[s], u["lines_82ab"], m, u, sigs_111_ns_37[s], slug_proj, is_nostem=True
        )

        # Verify exact 0.000000s mathematical identity when Phase 11.3 options are disabled
        arr_id, _, _ = _decode_one_song_p113(
            fa[(s, hk)],
            ckpt["te_oof"][s],
            u["base_94a_p10"],
            u["lines_82ab"],
            has_anc,
            slug_proj,
            cfg_105,
            enable_pairwise_margin=False,
        )
        assert float(np.max(np.abs(arr_105 - arr_id))) == 0.0, f"P10.5 identity violated on {s}!"

    sc_chk_int = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in int17}, {s: clips_all[s] for s in int17}
    )
    sc_chk_jam = score_authoritative_alignment_corpus(
        {s: p105_proj[s] for s in jam20}, {s: clips_all[s] for s in jam20}
    )
    assert int(sc_chk_int["total_words_requiring_correction"]) == 569
    assert int(sc_chk_int["pure_matched_timing_only_correction_words"]) == 353
    assert int(sc_chk_jam["total_words_requiring_correction"]) == 915
    p105_ps_int17 = {
        s: [
            int(sc_chk_int["north_star"]["per_song"][s]["words_requiring_correction"]),
            int(
                sc_chk_int["north_star"]["per_song"][s]["pure_matched_timing_only_correction_words"]
            ),
        ]
        for s in int17
    }
    p105_ps_jam20 = {
        s: int(sc_chk_jam["north_star"]["per_song"][s]["words_requiring_correction"]) for s in jam20
    }
    print(
        "[Baseline] Bit-exact Phase 10.5 parity + 0.000000s identity verified "
        "(Int-17=569 [353p], Jam-20=915, All-37=1,484)",
        flush=True,
    )

    # === 2. Parallel 14-Fold Training (dpFix + abSust + De-Coupled M_pair + P11.2 Parity on Int-17 ONLY) ===
    _G.update(
        {
            "int17": int17,
            "jam20": jam20,
            "a9_set": a9_set,
            "hash_by_e9_song": hash_by_e9_song,
            "fa": fa,
            "fr": fr,
            "sym113": sym113,
            "sym112_p": sym112_p,
            "ss_by_id": ss_by_id,
            "fa_ns": fa_ns,
            "fr_ns": fr_ns,
            "sym113_ns": sym113_ns,
            "sym112_p_ns": sym112_p_ns,
            "ss_ns": ss_ns,
        }
    )
    t_tr = time.perf_counter()
    with ctx.Pool(processes=n_procs) as pool:
        fold_res_list = pool.map(_train_fold_worker, ["all_int17"] + artists)
    print(
        f"[Train] Trained all 14 nested folds (dpFix + abSust + M_pair + P11.2 parity) in {time.perf_counter() - t_tr:.1f}s",
        flush=True,
    )

    res_by_tag = {r["f_tag"]: r for r in fold_res_list}
    te_by_s: dict[str, Any] = {}
    te_ns_by_s: dict[str, Any] = {}
    for r in fold_res_list:
        te_by_s.update(r["te_out"])
        te_ns_by_s.update(r["te_ns_out"])

    # === 3. Strict Int-17 Inner-OOF Operating-Point Selection on L2_v1_dpFix (ZERO-TOUCH Jamendo-20!) ===
    print(
        "\n=== Strict Int-17 Inner-OOF Selection on L2_v1_dpFix (ZERO-TOUCH Jamendo-20) ===",
        flush=True,
    )
    ni_op_by_fold: dict[str, tuple[str, dict[str, Any]]] = {}
    int_op_by_fold: dict[str, tuple[str, dict[str, Any]]] = {}
    p112_op_by_fold: dict[str, tuple[str, dict[str, Any]]] = {}
    all17_ni_diag: dict[str, dict[str, Any]] = {}
    all17_int_diag: dict[str, dict[str, Any]] = {}

    for f_tag in ["all_int17"] + artists:
        tr_s = (
            list(int17)
            if f_tag == "all_int17"
            else [s for s in int17 if canonical_artist_fold(s) != f_tag]
        )
        cfg_f = op_by_id_105[p105_ledger["selected_operating_point_by_fold"][f_tag]]
        f_r = res_by_tag[f_tag]
        op_ni, kw_ni, d_ni = _select_inner_oof_pairwise_op_on_l2(
            tr_s,
            f_r["val_hm"],
            cfg_f,
            f_r["tr_oof_l2_dpfix"],
            f_r["in_oof_ni"],
            fa,
            chain_by_sh,
            l622_by_sh,
            meta_37,
            clips_all,
        )
        op_in, kw_in, d_in = _select_inner_oof_pairwise_op_on_l2(
            tr_s,
            f_r["val_hm"],
            cfg_f,
            f_r["tr_oof_l2_dpfix"],
            f_r["in_oof_int"],
            fa,
            chain_by_sh,
            l622_by_sh,
            meta_37,
            clips_all,
        )
        op_p112, kw_p112 = _select_inner_oof_p112_parity(
            tr_s,
            f_r["val_hm"],
            cfg_f,
            ckpt["tr_oof_by_fold"][f_tag],
            f_r["in_oof_p112_ni"],
            fa,
            chain_by_sh,
            l622_by_sh,
            meta_37,
            clips_all,
        )
        ni_op_by_fold[f_tag] = (op_ni, kw_ni)
        int_op_by_fold[f_tag] = (op_in, kw_in)
        p112_op_by_fold[f_tag] = (op_p112, kw_p112)
        if f_tag == "all_int17":
            all17_ni_diag = d_ni
            all17_int_diag = d_in

    print(
        f"  [dpFix + M_pair(no_int)] all_int17={ni_op_by_fold['all_int17'][0]} | folds={ {a: ni_op_by_fold[a][0] for a in artists} }",
        flush=True,
    )
    print(
        f"  [dpFix + M_pair(int)   ] all_int17={int_op_by_fold['all_int17'][0]} | folds={ {a: int_op_by_fold[a][0] for a in artists} }",
        flush=True,
    )

    # Decode Phase 11.2 live parity rows (1,467 & 1,461) and assert bit-exact parity!
    p112_unproj: dict[str, list[Line]] = {}
    p112_proj: dict[str, list[Line]] = {}
    p112_ns_unproj: dict[str, list[Line]] = {}
    p112_ns_proj: dict[str, list[Line]] = {}
    p112_pb_unproj: dict[str, list[Line]] = {}
    p112_pb_proj: dict[str, list[Line]] = {}
    p112_pb_ns_proj: dict[str, list[Line]] = {}
    for s in all37:
        m = meta_37[s]
        u = default_up_37[s]
        hk = loao_h[s] if s in loao_h else jam_h[s]
        slug_proj = m["slug_proj"] if s in int17 else None
        has_anc = bool(m["has_anc"]) if s in int17 else False
        fold_key = canonical_artist_fold(s) if s in int17 else "all_int17"
        cfg_105 = op_by_id_105[p105_ledger["selected_operating_point_by_fold"][fold_key]]
        kw112 = p112_op_by_fold[fold_key][1]
        _, p112_unproj[s], p112_proj[s] = _decode_one_song_p113(
            fa[(s, hk)],
            ckpt["te_oof"][s],
            u["base_94a_p10"],
            u["lines_82ab"],
            has_anc,
            slug_proj,
            cfg_105,
            pair_preds=te_by_s[s]["p112_pair_ni"],
            enable_pairwise_margin=bool(kw112["enable_pairwise_margin"]),
            w_pair_s=float(kw112["w_pair_s"]),
            tau_pair_s=float(kw112["tau_pair_s"]),
            w_pair_e=float(kw112["w_pair_e"]),
            tau_pair_e=float(kw112["tau_pair_e"]),
        )
        _, p112_ns_unproj[s], p112_ns_proj[s] = _decode_one_song_p113(
            fa_ns[s],
            ep_ns_105[s],
            u["base_94a_p10"],
            u["lines_82ab"],
            has_anc,
            slug_proj,
            cfg_105,
            pair_preds=te_ns_by_s[s]["p112_pair_ni"],
            enable_pairwise_margin=bool(kw112["enable_pairwise_margin"]),
            w_pair_s=float(kw112["w_pair_s"]),
            tau_pair_s=float(kw112["tau_pair_s"]),
            w_pair_e=float(kw112["w_pair_e"]),
            tau_pair_e=float(kw112["tau_pair_e"]),
        )
        p112_pb_unproj[s], p112_pb_proj[s] = _apply_pillar_b_song(
            p112_unproj[s], u["lines_82ab"], m, u, sigs_111_37[s], slug_proj, is_nostem=False
        )
        _, p112_pb_ns_proj[s] = _apply_pillar_b_song(
            p112_ns_unproj[s], u["lines_82ab"], m, u, sigs_111_ns_37[s], slug_proj, is_nostem=True
        )

    # === 4. Decode All Pre-Registered Phase 11.3 Arms ONCE on All-37 (Normal + noStem, with/without Pillar B) ===
    fixed_w35_kw = dict(dict(PHASE113_PAIRWISE_LOAO_GRID)["SE_w35"])

    def _decode_arm_37(
        spec: dict[str, Any],
    ) -> tuple[dict[str, list[Line]], dict[str, list[Line]], dict[str, list[Line]], float]:
        use_absust = bool(spec["use_absust"])
        pair_mode = str(spec["pair_mode"])
        op_policy = str(spec["op_policy"])
        use_pb = bool(spec["use_pb"])
        ep_key = "ep_absust" if use_absust else "ep_dpfix"

        unproj_37: dict[str, list[Line]] = {}
        proj_37: dict[str, list[Line]] = {}
        ns_proj_37: dict[str, list[Line]] = {}
        max_cdev = 0.0
        for s in all37:
            m = meta_37[s]
            u = default_up_37[s]
            hk = loao_h[s] if s in loao_h else jam_h[s]
            slug_proj = m["slug_proj"] if s in int17 else None
            has_anc = bool(m["has_anc"]) if s in int17 else False
            fold_key = canonical_artist_fold(s) if s in int17 else "all_int17"
            cfg_105 = op_by_id_105[p105_ledger["selected_operating_point_by_fold"][fold_key]]

            ep_s = te_by_s[s][ep_key]
            ep_n = te_ns_by_s[s][ep_key]
            pp_s = te_by_s[s][f"pair_{pair_mode}"] if pair_mode != "none" else None
            pp_n = te_ns_by_s[s][f"pair_{pair_mode}"] if pair_mode != "none" else None

            if op_policy == "none" or pair_mode == "none":
                op_kw = dict(PHASE113_PAIRWISE_LOAO_GRID[0][1])
            elif op_policy == "nested":
                op_kw = (ni_op_by_fold if pair_mode == "ni" else int_op_by_fold)[fold_key][1]
            elif op_policy == "fixed_w35":
                op_kw = fixed_w35_kw
            else:
                raise ValueError(f"Unknown op_policy: {op_policy}")

            diag_s: dict[str, Any] = {}
            _, unp_s, prj_s = _decode_one_song_p113(
                fa[(s, hk)],
                ep_s,
                u["base_94a_p10"],
                u["lines_82ab"],
                has_anc,
                slug_proj,
                cfg_105,
                pair_preds=pp_s,
                enable_pairwise_margin=bool(op_kw["enable_pairwise_margin"]),
                w_pair_s=float(op_kw["w_pair_s"]),
                tau_pair_s=float(op_kw["tau_pair_s"]),
                w_pair_e=float(op_kw["w_pair_e"]),
                tau_pair_e=float(op_kw["tau_pair_e"]),
                out_diag=diag_s,
            )
            max_cdev = max(max_cdev, float(diag_s.get("max_const_dev", 0.0)))
            _, unp_n, prj_n = _decode_one_song_p113(
                fa_ns[s],
                ep_n,
                u["base_94a_p10"],
                u["lines_82ab"],
                has_anc,
                slug_proj,
                cfg_105,
                pair_preds=pp_n,
                enable_pairwise_margin=bool(op_kw["enable_pairwise_margin"]),
                w_pair_s=float(op_kw["w_pair_s"]),
                tau_pair_s=float(op_kw["tau_pair_s"]),
                w_pair_e=float(op_kw["w_pair_e"]),
                tau_pair_e=float(op_kw["tau_pair_e"]),
            )
            if use_pb:
                unp_s, prj_s = _apply_pillar_b_song(
                    unp_s, u["lines_82ab"], m, u, sigs_111_37[s], slug_proj, is_nostem=False
                )
                _, prj_n = _apply_pillar_b_song(
                    unp_n, u["lines_82ab"], m, u, sigs_111_ns_37[s], slug_proj, is_nostem=True
                )
            unproj_37[s] = unp_s
            proj_37[s] = prj_s
            ns_proj_37[s] = prj_n
        return (unproj_37, proj_37, ns_proj_37, max_cdev)

    print("\n=== 37-Song Scoreboard (Int-17 LOAO-13 + Zero-Touch Jamendo-20) ===", flush=True)
    common_kw = {
        "int17": int17,
        "jam20": jam20,
        "all37": all37,
        "clips_all": clips_all,
        "ctrl621_proj": ctrl621_proj,
        "ctrl622_proj": ctrl622_proj,
        "p105_proj": p105_proj,
        "p105_ns_proj": p105_ns_proj,
        "raw82_by_song": raw82_by_song,
        "p105_per_song_int17": p105_ps_int17,
        "p105_per_song_jam20": p105_ps_jam20,
    }

    arms: dict[str, dict[str, Any]] = {
        "ctrl_621a": _summarize_arm(
            "6.2.1A (Strictly Nested)", ctrl621_proj, ctrl621_unproj, **common_kw
        ),
        "phase105_baseline": _summarize_arm(
            "Phase 10.5 Baseline (P0)",
            p105_proj,
            p105_unproj,
            nostem_proj=p105_ns_proj,
            **common_kw,
        ),
        "phase111_pillar_b": _summarize_arm(
            "Phase 11.1 Pillar B (P10.5 + PB)",
            p111_pb_proj,
            p111_pb_unproj,
            nostem_proj=p111_pb_ns_proj,
            **common_kw,
        ),
        "phase112_promoted": _summarize_arm(
            "Phase 11.2 Promoted (M_pair no_int nested)",
            p112_proj,
            p112_unproj,
            nostem_proj=p112_ns_proj,
            **common_kw,
        ),
        "phase112_plus_pillar_b": _summarize_arm(
            "Phase 11.2 + Phase 11.1 Pillar B",
            p112_pb_proj,
            p112_pb_unproj,
            nostem_proj=p112_pb_ns_proj,
            **common_kw,
        ),
    }

    # Verify exact live prior-phase parity!
    assert arms["phase111_pillar_b"]["all37_corr_words"] == 1478, (
        f"Phase 11.1 Pillar B parity drift: {arms['phase111_pillar_b']['all37_corr_words']} != 1478"
    )
    assert arms["phase112_promoted"]["all37_corr_words"] == 1467, (
        f"Phase 11.2 Promoted parity drift: {arms['phase112_promoted']['all37_corr_words']} != 1467"
    )
    assert arms["phase112_plus_pillar_b"]["all37_corr_words"] == 1461, (
        f"Phase 11.2 + Pillar B parity drift: {arms['phase112_plus_pillar_b']['all37_corr_words']} != 1461"
    )
    assert (
        arms["phase112_plus_pillar_b"]["all37_corr_words"]
        == p112_ledger["arms"]["promoted_plus_phase111_pillar_b"]["all37_corr_words"]
    )
    print(
        "[Parity] Verified exact live parity: P10.5=1,484 | P11.1 PB=1,478 | P11.2=1,467 | P11.2+PB=1,461",
        flush=True,
    )

    arm_specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "p113_dpfix_standalone",
            "p113_dpfix_standalone (L2 dpFix a50)",
            {
                "use_l2": True,
                "use_absust": False,
                "alpha_sym": 0.50,
                "pair_mode": "none",
                "op_policy": "none",
                "use_pb": False,
            },
        ),
        (
            "p113_dpfix_nested_noint_standalone",
            "p113_dpfix_nested_noint_standalone",
            {
                "use_l2": True,
                "use_absust": False,
                "alpha_sym": 0.50,
                "pair_mode": "ni",
                "op_policy": "nested",
                "use_pb": False,
            },
        ),
        (
            "p113_dpfix_nested_int_standalone",
            "p113_dpfix_nested_int_standalone",
            {
                "use_l2": True,
                "use_absust": False,
                "alpha_sym": 0.50,
                "pair_mode": "int",
                "op_policy": "nested",
                "use_pb": False,
            },
        ),
        (
            "p113_dpfix_absust_a35_standalone",
            "p113_dpfix_absust_a35_standalone",
            {
                "use_l2": True,
                "use_absust": True,
                "alpha_sym": 0.35,
                "pair_mode": "none",
                "op_policy": "none",
                "use_pb": False,
            },
        ),
        (
            "p113_dpfix_pb",
            "p113_dpfix_pb (L2 dpFix a50 + PB)",
            {
                "use_l2": True,
                "use_absust": False,
                "alpha_sym": 0.50,
                "pair_mode": "none",
                "op_policy": "none",
                "use_pb": True,
            },
        ),
        (
            "p113_dpfix_nested_noint_pb",
            "p113_dpfix_nested_noint_pb (+ Nested ni + PB)",
            {
                "use_l2": True,
                "use_absust": False,
                "alpha_sym": 0.50,
                "pair_mode": "ni",
                "op_policy": "nested",
                "use_pb": True,
            },
        ),
        (
            "p113_dpfix_nested_int_pb",
            "p113_dpfix_nested_int_pb (+ Nested int + PB)",
            {
                "use_l2": True,
                "use_absust": False,
                "alpha_sym": 0.50,
                "pair_mode": "int",
                "op_policy": "nested",
                "use_pb": True,
            },
        ),
        (
            "p113_dpfix_absust_a35_pb",
            "p113_dpfix_absust_a35_pb (abSust a35 + PB)",
            {
                "use_l2": True,
                "use_absust": True,
                "alpha_sym": 0.35,
                "pair_mode": "none",
                "op_policy": "none",
                "use_pb": True,
            },
        ),
        (
            "p113_dpfix_fixed_int_w35_pb",
            "p113_dpfix_fixed_int_w35_pb [Ablation Only]",
            {
                "use_l2": True,
                "use_absust": False,
                "alpha_sym": 0.50,
                "pair_mode": "int",
                "op_policy": "fixed_w35",
                "use_pb": True,
            },
        ),
    ]

    arm_outputs: dict[
        str, tuple[dict[str, list[Line]], dict[str, list[Line]], dict[str, list[Line]]]
    ] = {}
    arm_spec_by_key: dict[str, dict[str, Any]] = {}
    max_const_dev_all = 0.0
    subtraction_gate_by_arm: dict[str, dict[str, Any]] = {}

    for key, lbl, spec in arm_specs:
        u_m, p_m, ns_m, cdev = _decode_arm_37(spec)
        max_const_dev_all = max(max_const_dev_all, cdev)
        arm_outputs[key] = (u_m, p_m, ns_m)
        arm_spec_by_key[key] = spec
        arms[key] = _summarize_arm(lbl, p_m, u_m, nostem_proj=ns_m, **common_kw)
        subtraction_gate_by_arm[key] = _evaluate_phase113_subtraction_gate(arms[key])

    # === 5. Pre-Registered Deterministic Promotion Priority Ladder (Clauses 1-7 -> Certs -> Clause 8) ===
    print("\n=== Pre-Registered Phase 11.3 Subtraction Gate (Clauses 1-7) ===", flush=True)
    for key, _, _ in arm_specs:
        g = subtraction_gate_by_arm[key]
        print(
            f"  {key:36s} | {g['clauses_passed']}/{g['clauses_total']} "
            f"{'PASS_7' if g['passed_scoreboard_7'] else 'FAIL ' + str(g['failed_clauses'])}",
            flush=True,
        )

    dpfix_pb_int = int(arms["p113_dpfix_pb"]["int17_corr_words"])
    dpfix_pb_all = int(arms["p113_dpfix_pb"]["all37_corr_words"])

    # Step 1 of Ladder: nested M_pair arms strictly beating p113_dpfix_pb on BOTH Int-17 AND All-37
    nested_candidates = [
        k
        for k in ("p113_dpfix_nested_noint_pb", "p113_dpfix_nested_int_pb")
        if subtraction_gate_by_arm[k]["passed_scoreboard_7"]
        and int(arms[k]["int17_corr_words"]) < dpfix_pb_int
        and int(arms[k]["all37_corr_words"]) < dpfix_pb_all
    ]
    if nested_candidates:
        # Pick better Int-17, tie-break simpler no_int (index 0 < 1)
        nested_candidates.sort(
            key=lambda k: (
                int(arms[k]["int17_corr_words"]),
                0 if k == "p113_dpfix_nested_noint_pb" else 1,
            )
        )
        candidate_arm = nested_candidates[0]
    elif subtraction_gate_by_arm["p113_dpfix_pb"]["passed_scoreboard_7"]:
        # Step 2 of Ladder: zero-new-hyperparam backbone + PB
        candidate_arm = "p113_dpfix_pb"
    elif subtraction_gate_by_arm["p113_dpfix_absust_a35_pb"]["passed_scoreboard_7"]:
        # Step 3 of Ladder: backup +1 abSust arm (+PB)
        candidate_arm = "p113_dpfix_absust_a35_pb"
    elif subtraction_gate_by_arm["p113_dpfix_absust_a35_standalone"]["passed_scoreboard_7"]:
        # Step 3 of Ladder: backup +1 abSust arm (standalone)
        candidate_arm = "p113_dpfix_absust_a35_standalone"
    else:
        # Step 4 of Ladder: honest NO_PROMOTION
        candidate_arm = "NO_PROMOTION"

    cert_arm = candidate_arm if candidate_arm != "NO_PROMOTION" else "p113_dpfix_pb"
    cert_spec = arm_spec_by_key[cert_arm]
    cert_unproj = arm_outputs[cert_arm][0]
    print(
        f"\n  => Pre-Certificate Candidate Survivor: {candidate_arm} (certifying {cert_arm})",
        flush=True,
    )

    # === 6. Execute All 6 Mandatory Verification Certificates on 37/37 Songs ===
    print("\n=== Executing All 6 Mandatory Verification Certificates (37/37 Songs) ===", flush=True)

    t_c12 = time.perf_counter()
    prom_op_kw_by_fold: dict[str, dict[str, Any]] = {}
    for f_tag in ["all_int17"] + artists:
        if cert_spec["pair_mode"] == "none":
            prom_op_kw_by_fold[f_tag] = dict(PHASE113_PAIRWISE_LOAO_GRID[0][1])
        elif cert_spec["op_policy"] == "nested":
            prom_op_kw_by_fold[f_tag] = (
                ni_op_by_fold if cert_spec["pair_mode"] == "ni" else int_op_by_fold
            )[f_tag][1]
        else:
            prom_op_kw_by_fold[f_tag] = fixed_w35_kw

    _G.update(
        {
            "default_up_37": default_up_37,
            "op_by_id_105": op_by_id_105,
            "p105_sel_by_fold": p105_ledger["selected_operating_point_by_fold"],
            "heads_p113_by_fold": {f_tag: res_by_tag[f_tag]["heads"] for f_tag in res_by_tag},
            "prom_spec": cert_spec,
            "prom_op_kw_by_fold": prom_op_kw_by_fold,
            "prom_unproj": cert_unproj,
            "te_oof_105": ckpt["te_oof"],
        }
    )
    with ctx.Pool(processes=n_procs) as pool:
        c12_rows = pool.map(_cert12_song_worker, list(enumerate(all37)))

    max_stale_feat_diff_f64 = max(r["max_f64"] for r in c12_rows)
    max_stale_feat_diff_12db = max(r["max_f32_12"] for r in c12_rows)
    max_stale_feat_diff_arb = max(r["max_f32_arb"] for r in c12_rows)
    max_stale_dec_diff = max(r["max_stale_dec"] for r in c12_rows)
    max_sync_e2e_diff = max(r["max_sync_e2e"] for r in c12_rows)
    max_editorial_diff = max(r["max_ed"] for r in c12_rows)
    print(
        f"  [Cert 1] +/-12 dB + arb stale-floor [opp+same+noStem] ({time.perf_counter() - t_c12:.1f}s): "
        f"feat64={max_stale_feat_diff_f64:.6f}, feat32_12={max_stale_feat_diff_12db:.6f}, "
        f"feat32_arb={max_stale_feat_diff_arb:.6f}, dec={max_stale_dec_diff:.6f}s, sync_e2e={max_sync_e2e_diff:.6f}s",
        flush=True,
    )
    print(
        f"  [Cert 2] Editorial/parens/role/ROUTE/singer invariance (37/37, sym+asym): {max_editorial_diff:.6f}s",
        flush=True,
    )

    # Cert 3: (0, 0) overlap non-enlargement + preflight.py + RuntimeWarning=error + max_const_dev < 1e-9
    ov_enlargements = 0
    preflight_fail_songs = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for u_map in (cert_unproj, arm_outputs["p113_dpfix_standalone"][0]):
            for s in all37:
                if not _lines_preserve_explicit_lane_non_enlargement(raw82_by_song[s], u_map[s]):
                    ov_enlargements += 1
                dur_s = float(meta_37[s]["prof"].duration)
                pf_issues = _check_structural_integrity(u_map[s], dur_s, ear_verified=False)
                if any(iss.severity == "fail" for iss in pf_issues):
                    preflight_fail_songs += 1
    print(
        f"  [Cert 3] Overlap + preflight + RuntimeWarning=error (37/37): "
        f"enlargements={ov_enlargements}, preflight_fails={preflight_fail_songs}, max_const_dev={max_const_dev_all:.3e}",
        flush=True,
    )

    # Cert 4: Full All-37 synthetic noStem audit
    ns_prom = arms[cert_arm]["nostem_audit"]
    p105_ns = arms["phase105_baseline"]["nostem_audit"]
    assert ns_prom is not None and p105_ns is not None
    c4_j_ok = int(ns_prom["jam20_corr_words"]) < 933 and (
        (
            int(ns_prom["jam20_new_sev_vs_621a"][0]) == 0
            and int(ns_prom["jam20_new_sev_vs_621a"][1]) <= 2
        )
        or ns_prom["jam20_new_sev_vs_p105_nostem"] == [0, 0]
    )
    c4_passed = (
        int(ns_prom["int17_corr_words"]) <= 565
        and ns_prom["int17_new_sev_vs_621a"] == [0, 0]
        and ns_prom["int17_new_sev_vs_622"] == [0, 0]
        and ns_prom["int17_new_sev_vs_p105"] == [0, 0]
        and c4_j_ok
    )
    print(
        f"  [Cert 4] Synthetic noStem All-37 ({cert_arm}): "
        f"Int17={ns_prom['int17_corr_words']}({ns_prom['int17_pure_timing_words']}p, nSev={ns_prom['int17_new_sev_vs_621a']}/{ns_prom['int17_new_sev_vs_p105']}), "
        f"Jam20={ns_prom['jam20_corr_words']}(nSev 621a/10.5/P10.5ns={ns_prom['jam20_new_sev_vs_621a']}/{ns_prom['jam20_new_sev_vs_p105']}/{ns_prom['jam20_new_sev_vs_p105_nostem']}), "
        f"All37={ns_prom['all37_corr_words']} (PASS={c4_passed})",
        flush=True,
    )

    # Cert 5: End-to-end held-out artist perturbation (+1.210s) — always covers `sweet trip` & `ear`,
    # plus dynamically includes at least one actually active non-`ABSTAIN` outer artist when the
    # certified arm uses a nested `M_pair` policy with non-`ABSTAIN` folds.
    t_c5 = time.perf_counter()
    cert5_artists: list[str] = ["sweet trip", "ear"]
    if cert_spec["pair_mode"] != "none" and cert_spec["op_policy"] == "nested":
        sel_map_c5 = ni_op_by_fold if cert_spec["pair_mode"] == "ni" else int_op_by_fold
        active_nested_all = [a for a in artists if sel_map_c5[a][0] != "ABSTAIN"]
        if active_nested_all and not any(a in active_nested_all for a in cert5_artists):
            dpfix_pb_unproj = arm_outputs["p113_dpfix_pb"][0]
            changed_active = [
                a
                for a in active_nested_all
                if any(
                    p10_bench._max_lines_abs_diff_s(dpfix_pb_unproj[s], cert_unproj[s]) > 0.0
                    for s in int17
                    if canonical_artist_fold(s) == a
                )
            ]
            cert5_artists.append(changed_active[0] if changed_active else active_nested_all[0])
        active_nested_in_c5 = [a for a in cert5_artists if a in active_nested_all]
        if active_nested_in_c5:
            cert5_scope_note = (
                f"Certifies active L2_v1_dpFix (1D->2D) backbone + nested M_pair ({cert_spec['pair_mode']}) "
                f"+ Pillar B across {cert5_artists} (active non-ABSTAIN nested fold(s) included: {active_nested_in_c5})."
            )
        else:
            cert5_scope_note = (
                f"Certifies active L2_v1_dpFix (1D->2D) backbone + nested M_pair ({cert_spec['pair_mode']}) "
                f"+ Pillar B across {cert5_artists} (all 13 outer folds selected ABSTAIN)."
            )
    else:
        active_nested_in_c5 = []
        if cert_spec["pair_mode"] == "none":
            cert5_scope_note = (
                f"Certifies active L2_v1_dpFix (1D->2D) backbone + Pillar B on {cert5_artists} "
                "(M_pair subtracted; no nested M_pair layer enabled)."
            )
        else:
            cert5_scope_note = (
                f"Certifies active L2_v1_dpFix (1D->2D) backbone + fixed M_pair ({cert_spec['pair_mode']}) "
                f"+ Pillar B on {cert5_artists}."
            )

    c5_tasks: list[tuple[str, str]] = []
    for ho_art in cert5_artists:
        orig_op_ho = (
            (ni_op_by_fold if cert_spec["pair_mode"] == "ni" else int_op_by_fold)[ho_art][0]
            if (cert_spec["pair_mode"] != "none" and cert_spec["op_policy"] == "nested")
            else "ABSTAIN"
        )
        c5_tasks.append((ho_art, orig_op_ho))

    _G.update(
        {
            "chain_by_sh": chain_by_sh,
            "l622_by_sh": l622_by_sh,
            "sigs_111_37": sigs_111_37,
            "clips_all": clips_all,
            "p105_ledger": p105_ledger,
            "te_by_s": te_by_s,
        }
    )
    with ctx.Pool(processes=min(n_procs, len(c5_tasks))) as pool:
        c5_pairs = pool.map(_cert5_artist_worker, c5_tasks)

    c5_by_artist: dict[str, dict[str, Any]] = {}
    for ho_art, r5 in c5_pairs:
        c5_by_artist[ho_art] = r5
        print(
            f"  [Cert 5:{ho_art} (op={r5['orig_selected_op']})] "
            f"ho_diff={r5['max_heldout_decoded_timestamp_diff_s']:.6f}s, "
            f"ho_prob={r5['max_heldout_prob_diff']:.6f}, "
            f"pos_ctrl={r5['positive_train_perturbation_max_timestamp_diff_s']:.6f}s "
            f"(prob={r5['positive_train_perturbation_max_prob_diff']:.4f}, PASS={r5['passed']})",
            flush=True,
        )
    print(
        f"  [Cert 5] Completed {len(cert5_artists)} artist(s) ({cert5_artists}) in {time.perf_counter() - t_c5:.1f}s",
        flush=True,
    )

    # Cert 6: Base-Blindness Contract across ALL 37/37 songs (dpFix + abSust)!
    max_base_blind_diff = 0.0
    rng_bb = np.random.default_rng(11300)
    for s in all37:
        m = meta_37[s]
        hk = loao_h[s] if s in loao_h else jam_h[s]
        ra_0 = fa[(s, hk)]
        sym_0 = sym113[(s, hk)]
        ks0, ts0, xs0 = ra_0["S"]
        ke0, te0, xe0 = ra_0["E"]
        perm_s = np.arange(len(ks0) - 1, -1, -1, dtype=np.int32)
        perm_e = np.arange(len(ke0) - 1, -1, -1, dtype=np.int32)
        ra_p = dict(ra_0)
        ra_p["base"] = ra_0["base"] + 0.430
        ra_p["s_corrob"] = ra_0["s_corrob"] - 0.610
        ra_p["e_corrob"] = ra_0["e_corrob"] + 0.790
        ra_p["lines_621a_arr"] = ra_0["lines_621a_arr"] + 1.050
        ra_p["lines_622_arr"] = ra_0["lines_622_arr"] - 0.910
        ra_p["S"] = (ks0[perm_s], ts0[perm_s], rng_bb.normal(size=xs0.shape).astype(np.float32))
        ra_p["E"] = (ke0[perm_e], te0[perm_e], rng_bb.normal(size=xe0.shape).astype(np.float32))
        sym_p = build_phase113_symmetric_features(
            ra_p,
            m["prof"],
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
            precomputed_signals=sigs_37[s],
            include_abandoned_sustain_view=True,
        )
        inv_s = np.argsort(perm_s)
        inv_e = np.argsort(perm_e)
        for fk, inv_p in (
            ("S_sym_raw", inv_s),
            ("S_sym_full", inv_s),
            ("E_sym_raw", inv_e),
            ("E_sym_full", inv_e),
            ("E_sym_absust_raw", inv_e),
            ("E_sym_absust_full", inv_e),
        ):
            if sym_0[fk].size > 0:
                max_base_blind_diff = max(
                    max_base_blind_diff, float(np.max(np.abs(sym_0[fk] - sym_p[fk][inv_p])))
                )
    print(
        f"  [Cert 6] Base-Blindness Contract (37/37 songs, dpFix+abSust, base/corrob/row-order permuted): {max_base_blind_diff:.6f}",
        flush=True,
    )

    certificates = {
        "cert1_stale_floor_plus_minus_12db_float32_gain_invariance": {
            "songs_tested": len(all37),
            "arm_tested": cert_arm,
            "stale_floor_shifts_db": [-12.0, -7.35, 3.37, 12.0],
            "stem_sign_modes": ["opposite_sign", "same_sign", "noStem"],
            "stale_floor_phase113_max_feature_diff_f64": round(max_stale_feat_diff_f64, 6),
            "stale_floor_phase113_max_feature_diff_12db": round(max_stale_feat_diff_12db, 6),
            "stale_floor_phase113_max_feature_diff_arb": round(max_stale_feat_diff_arb, 6),
            "stale_floor_phase113_max_decoded_diff_s": round(max_stale_dec_diff, 6),
            "sync_e2e_max_decoded_diff_s": round(max_sync_e2e_diff, 6),
            "passed": (
                max_stale_feat_diff_f64 < 1e-3
                and max_stale_feat_diff_12db < 1e-3
                and max_stale_feat_diff_arb < 1e-3
                and max_stale_dec_diff == 0.0
                and max_sync_e2e_diff == 0.0
            ),
        },
        "cert2_editorial_punctuation_parens_role_route_singer_invariance": {
            "songs_tested": len(all37),
            "arm_tested": cert_arm,
            "symmetric_and_asymmetric_tested": True,
            "max_decoded_timestamp_diff_s": round(max_editorial_diff, 6),
            "passed": max_editorial_diff == 0.0,
        },
        "cert3_overlap_non_enlargement_preflight_runtime_warnings": {
            "songs_tested": len(all37),
            "runtime_warning_as_error": True,
            "explicit_lane_overlap_enlargements": int(ov_enlargements),
            "preflight_fail_songs": int(preflight_fail_songs),
            "max_const_dev": float(max_const_dev_all),
            "passed": (
                ov_enlargements == 0 and preflight_fail_songs == 0 and max_const_dev_all < 1e-9
            ),
        },
        "cert4_synthetic_nostem_stress_audit_all37": {
            "songs_tested": len(all37),
            "arm_tested": cert_arm,
            "p105_nostem_reference": p105_ns,
            **ns_prom,
            "passed": bool(c4_passed),
        },
        "cert5_heldout_artist_perturbation_zero_leakage_and_pos_ctrl": {
            "arm_tested": cert_arm,
            "artists_order": list(cert5_artists),
            "active_nested_folds_in_cert5": list(active_nested_in_c5),
            "cert5_scope_note": cert5_scope_note,
            "artists": c5_by_artist,
            "passed": all(r["passed"] for r in c5_by_artist.values()),
        },
        "cert6_base_blindness_permutation_contract": {
            "songs_tested": len(all37),
            "modes_tested": ["dpFix", "dpFix_abSust"],
            "max_x_sym_diff": round(max_base_blind_diff, 6),
            "passed": max_base_blind_diff == 0.0,
        },
    }
    all_6_certs_passed = all(bool(v["passed"]) for v in certificates.values())

    # Re-evaluate final 8/8 gate including Clause 8 (certificates)!
    for key, _, _ in arm_specs:
        c8_val = (
            all_6_certs_passed
            if key == cert_arm
            else (
                certificates["cert1_stale_floor_plus_minus_12db_float32_gain_invariance"]["passed"]
                and certificates["cert2_editorial_punctuation_parens_role_route_singer_invariance"][
                    "passed"
                ]
                and certificates["cert3_overlap_non_enlargement_preflight_runtime_warnings"][
                    "passed"
                ]
                and certificates["cert5_heldout_artist_perturbation_zero_leakage_and_pos_ctrl"][
                    "passed"
                ]
                and certificates["cert6_base_blindness_permutation_contract"]["passed"]
                and bool(arms[key].get("nostem_audit"))
                and subtraction_gate_by_arm[key]["clauses"]["c4_int17_nostem_le_565_zero_sev"]
                and subtraction_gate_by_arm[key]["clauses"][
                    "c7_all37_lt_1461_and_jam20_nostem_safe"
                ]
            )
        )
        subtraction_gate_by_arm[key] = _evaluate_phase113_subtraction_gate(
            arms[key], certs_passed=c8_val
        )

    if candidate_arm != "NO_PROMOTION" and all_6_certs_passed:
        promoted_arm = candidate_arm
        promotion_status = "retrospective_8of8_passed_subtraction_gate_survivor"
        ps = arm_spec_by_key[promoted_arm]
        if ps["pair_mode"] == "none":
            prom_cfg = Phase113SymmetricBackboneConfig(
                enable_sym_backbone=True,
                enable_abandoned_sustain_feat=bool(ps["use_absust"]),
                alpha_sym_abs=float(ps["alpha_sym"]),
                enable_pairwise_margin=False,
                use_interval_physics=False,
                w_pair_s=0.0,
                tau_pair_s=0.35,
                w_pair_e=0.0,
                tau_pair_e=0.35,
                enable_pillar_b=bool(ps["use_pb"]),
            )
        else:
            op_kw_all17 = (ni_op_by_fold if ps["pair_mode"] == "ni" else int_op_by_fold)[
                "all_int17"
            ][1]
            prom_cfg = Phase113SymmetricBackboneConfig(
                enable_sym_backbone=True,
                enable_abandoned_sustain_feat=bool(ps["use_absust"]),
                alpha_sym_abs=float(ps["alpha_sym"]),
                enable_pairwise_margin=bool(op_kw_all17["enable_pairwise_margin"]),
                use_interval_physics=(
                    bool(op_kw_all17["enable_pairwise_margin"]) and (ps["pair_mode"] == "int")
                ),
                w_pair_s=float(op_kw_all17["w_pair_s"]),
                tau_pair_s=float(op_kw_all17["tau_pair_s"]),
                w_pair_e=float(op_kw_all17["w_pair_e"]),
                tau_pair_e=float(op_kw_all17["tau_pair_e"]),
                enable_pillar_b=bool(ps["use_pb"]),
            )
    else:
        promoted_arm = "NO_PROMOTION"
        promotion_status = "no_arm_passed_8of8_keep_phase112_plus_pillar_b"
        prom_cfg = Phase113SymmetricBackboneConfig(
            enable_sym_backbone=False,
            enable_abandoned_sustain_feat=False,
            alpha_sym_abs=0.50,
            enable_pairwise_margin=False,
            use_interval_physics=False,
            w_pair_s=0.0,
            tau_pair_s=0.35,
            w_pair_e=0.0,
            tau_pair_e=0.35,
            enable_pillar_b=False,
        )

    subtraction_gate_verdict = {
        "lever2_dpfix_1d2d": (
            "PROMOTED"
            if (prom_cfg.enable_sym_backbone and not prom_cfg.enable_abandoned_sustain_feat)
            else (
                "SUBTRACTED_BACKUP_PROMOTED"
                if prom_cfg.enable_abandoned_sustain_feat
                else "SUBTRACTED_NO_PROMOTION"
            )
        ),
        "abandoned_sustain_feat": (
            "PROMOTED" if prom_cfg.enable_abandoned_sustain_feat else "SUBTRACTED_OPT_IN_ABLATION"
        ),
        "decoupled_mpair_no_int": (
            "PROMOTED"
            if (promoted_arm == "p113_dpfix_nested_noint_pb" and prom_cfg.enable_pairwise_margin)
            else (
                "PROMOTED_NESTED_ABSTAINED_ON_ALL17"
                if promoted_arm == "p113_dpfix_nested_noint_pb"
                else "SUBTRACTED_OPT_IN_ABLATION"
            )
        ),
        "decoupled_mpair_int": (
            "PROMOTED"
            if (promoted_arm == "p113_dpfix_nested_int_pb" and prom_cfg.enable_pairwise_margin)
            else (
                "PROMOTED_NESTED_ABSTAINED_ON_ALL17"
                if promoted_arm == "p113_dpfix_nested_int_pb"
                else "SUBTRACTED_OPT_IN_ABLATION"
            )
        ),
        "phase111_pillar_b_composition": (
            "PROMOTED" if prom_cfg.enable_pillar_b else "SUBTRACTED_OPT_IN_ABLATION"
        ),
    }
    dpfix_pb_ref_cfg = Phase113SymmetricBackboneConfig(
        enable_sym_backbone=True,
        enable_abandoned_sustain_feat=False,
        alpha_sym_abs=0.50,
        enable_pairwise_margin=False,
        use_interval_physics=False,
        w_pair_s=0.0,
        tau_pair_s=0.35,
        w_pair_e=0.0,
        tau_pair_e=0.35,
        enable_pillar_b=True,
    )
    deployed_eq_dpfix_pb = prom_cfg.to_json_dict() == dpfix_pb_ref_cfg.to_json_dict()
    disp_gov_arm = promoted_arm if promoted_arm in arms else "p113_dpfix_pb"
    active_outer_ni = {a: ni_op_by_fold[a][0] for a in artists if ni_op_by_fold[a][0] != "ABSTAIN"}
    active_outer_int = {
        a: int_op_by_fold[a][0] for a in artists if int_op_by_fold[a][0] != "ABSTAIN"
    }
    int17_changed_vs_dpfix_pb = {
        s: {
            "artist": canonical_artist_fold(s),
            "dpfix_pb": int(arms["p113_dpfix_pb"]["per_song_int17"][s][0]),
            "selected": int(arms[disp_gov_arm]["per_song_int17"][s][0]),
            "delta": int(arms[disp_gov_arm]["per_song_int17"][s][0])
            - int(arms["p113_dpfix_pb"]["per_song_int17"][s][0]),
        }
        for s in int17
        if int(arms[disp_gov_arm]["per_song_int17"][s][0])
        != int(arms["p113_dpfix_pb"]["per_song_int17"][s][0])
    }
    jam20_changed_vs_dpfix_pb = {
        s: {
            "dpfix_pb": int(arms["p113_dpfix_pb"]["per_song_jam20"][s]),
            "selected": int(arms[disp_gov_arm]["per_song_jam20"][s]),
            "delta": int(arms[disp_gov_arm]["per_song_jam20"][s])
            - int(arms["p113_dpfix_pb"]["per_song_jam20"][s]),
        }
        for s in jam20
        if int(arms[disp_gov_arm]["per_song_jam20"][s])
        != int(arms["p113_dpfix_pb"]["per_song_jam20"][s])
    }

    def _fmt_grid_diag(d_map: dict[str, dict[str, Any]]) -> dict[str, str]:
        return {
            op_id: (
                f"cw={int(d['inner_oof_corr_words'])}, "
                f"sev={int(d['inner_oof_sev_total'])}, "
                f"lb={int(d['inner_oof_lines_broken_vs_621a'])} "
                f"(lb_exc={int(d['inner_oof_lb_excess'])})"
            )
            for op_id, d in d_map.items()
        }

    ni_all17_op = ni_op_by_fold["all_int17"][0]
    int_all17_op = int_op_by_fold["all_int17"][0]
    int17_delta_dpfix = int(arms[disp_gov_arm]["int17_corr_words"]) - int(
        arms["p113_dpfix_pb"]["int17_corr_words"]
    )
    jam20_delta_dpfix = int(arms[disp_gov_arm]["jam20_corr_words"]) - int(
        arms["p113_dpfix_pb"]["jam20_corr_words"]
    )
    all37_delta_dpfix = int(arms[disp_gov_arm]["all37_corr_words"]) - int(
        arms["p113_dpfix_pb"]["all37_corr_words"]
    )

    if promoted_arm in ("p113_dpfix_nested_noint_pb", "p113_dpfix_nested_int_pb"):
        sel_mode_lbl = "no_int" if promoted_arm == "p113_dpfix_nested_noint_pb" else "int"
        sel_all17_op = ni_all17_op if sel_mode_lbl == "no_int" else int_all17_op
        sel_active_folds = active_outer_ni if sel_mode_lbl == "no_int" else active_outer_int
        sel_all17_diag = all17_ni_diag if sel_mode_lbl == "no_int" else all17_int_diag
        if not prom_cfg.enable_pairwise_margin:
            abstain_reasons = "; ".join(
                f"`{op}` hit `sev={int(d['inner_oof_sev_total'])}, lb_exc={int(d['inner_oof_lb_excess'])}`"
                for op, d in sel_all17_diag.items()
                if op != "ABSTAIN"
            )
            gov_explanation = (
                f"Under the pre-registered Priority Ladder (Step 1), nested `{promoted_arm}` passed `8/8` and beat "
                f"`p113_dpfix_pb` on both `Int-17` (`{int17_delta_dpfix:+d}`) and `All-37` (`{all37_delta_dpfix:+d}`) "
                f"via active outer LOAO-13 fold(s) `{sel_active_folds}` (changed songs: `{list(int17_changed_vs_dpfix_pb.keys())}`). "
                f"However, on the full `all_int17` training pool used to freeze deployed defaults and evaluate `Jam-20`, "
                f"strict zero-leakage inner-OOF selection **abstained (`{sel_all17_op}`)** because nonzero weights were "
                f"rejected by the severe-error/broken-line guard ({abstain_reasons}). Consequently, the deployed "
                f"`Phase113SymmetricBackboneConfig()` (`enable_pairwise_margin=False, use_interval_physics=False, "
                f"w_pair_s=w_pair_e=0.0`) is **bit-exact identical to zero-hyperparam `p113_dpfix_pb`** "
                f"(`Jam-20` delta vs `p113_dpfix_pb` = `{jam20_delta_dpfix:+d}`)."
            )
        else:
            gov_explanation = (
                f"Under the pre-registered Priority Ladder (Step 1), nested `{promoted_arm}` passed `8/8`, beat "
                f"`p113_dpfix_pb` on both `Int-17` (`{int17_delta_dpfix:+d}`) and `All-37` (`{all37_delta_dpfix:+d}`) "
                f"with active outer LOAO-13 fold(s) `{sel_active_folds}`, and selected `{sel_all17_op}` on `all_int17` "
                f"(deployed `w_pair_s={prom_cfg.w_pair_s:.2f}, w_pair_e={prom_cfg.w_pair_e:.2f}, "
                f"use_interval_physics={prom_cfg.use_interval_physics}`)."
            )
    elif promoted_arm == "p113_dpfix_pb":
        gov_explanation = (
            f"Under strict zero-leakage inner-OOF 2D cross-fitting (`tr_oof_l2`), neither nested `M_pair` arm strictly "
            f"beat `p113_dpfix_pb` on both `Int-17` and `All-37` with `8/8` gate clearance (`all_int17` selected "
            f"`no_int={ni_all17_op}`, `int={int_all17_op}`; active outer folds `no_int={active_outer_ni}`, "
            f"`int={active_outer_int}`). Step 2 of the pre-registered Priority Ladder therefore promoted zero-new-hyperparam "
            f"`p113_dpfix_pb` (`L2_v1_dpFix_a50 + Phase 11.1 Pillar B`), cleanly subtracting `M_pair`."
        )
    elif promoted_arm in ("p113_dpfix_absust_a35_pb", "p113_dpfix_absust_a35_standalone"):
        gov_explanation = (
            f"Under the pre-registered Priority Ladder (Step 3), backup `+1` `abSust` arm `{promoted_arm}` passed `8/8` "
            f"after Steps 1–2 did not clear (`all_int17` nested `M_pair`: `no_int={ni_all17_op}`, `int={int_all17_op}`)."
        )
    else:
        gov_explanation = (
            f"No arm cleared `8/8` under the pre-registered Subtraction Gate (`NO_PROMOTION`; keep `Phase 11.2 + Phase 11.1 Pillar B`). "
            f"`all_int17` nested `M_pair` selections: `no_int={ni_all17_op}`, `int={int_all17_op}`."
        )

    promotion_governance_note: dict[str, Any] = {
        "promoted_arm": promoted_arm,
        "deployed_default_config_equivalent_to_dpfix_pb": bool(deployed_eq_dpfix_pb),
        "all_int17_selected_ops": {"no_int": ni_all17_op, "int": int_all17_op},
        "all_int17_grid_summary": {
            "no_int": _fmt_grid_diag(all17_ni_diag),
            "int": _fmt_grid_diag(all17_int_diag),
        },
        "active_outer_folds_by_nested_arm": {
            "no_int": active_outer_ni,
            "int": active_outer_int,
        },
        "outer_delta_vs_dpfix_pb": {
            "int17_total_delta": int17_delta_dpfix,
            "jam20_total_delta": jam20_delta_dpfix,
            "all37_total_delta": all37_delta_dpfix,
            "int17_changed_songs": int17_changed_vs_dpfix_pb,
            "jam20_changed_songs": jam20_changed_vs_dpfix_pb,
        },
        "explanation": gov_explanation,
    }

    print(
        f"\n  => FINAL PROMOTION VERDICT: {promoted_arm} | status={promotion_status} | "
        f"cfg={prom_cfg.to_json_dict()} | verdict={subtraction_gate_verdict}",
        flush=True,
    )
    print(f"  => GOVERNANCE NOTE: {gov_explanation}", flush=True)

    # === 7. Bonus Zero-Tuning Check: Alvvays - Bored in Bristol (Mixed Lattice) ===
    print(
        "\n=== Bonus Zero-Tuning Check: Alvvays - Bored in Bristol (Mixed Lattice) ===", flush=True
    )
    bib_cfg = (
        prom_cfg
        if promoted_arm != "NO_PROMOTION"
        else Phase113SymmetricBackboneConfig(
            enable_sym_backbone=True, enable_pairwise_margin=False, enable_pillar_b=True
        )
    )
    bib_doc = run_bored_in_bristol_zero_tuning_check(
        bored_in_bristol_dir,
        p105_bundle_path,
        res_by_tag["all_int17"]["heads"],
        bib_cfg,
    )
    if bib_doc.get("available"):
        for sp in bib_doc["spotlight_p2_p5"]:
            print(
                f"  {sp['line_label']} '{sp['word']:8s}': "
                f"{sp['before_start_s']:.3f}-{sp['before_end_s']:.3f}s -> "
                f"{sp['after_start_s']:.3f}-{sp['after_end_s']:.3f}s "
                f"(dS={sp['delta_start_s']:+.3f}s, dE={sp['delta_end_s']:+.3f}s)",
                flush=True,
            )
        print(
            f"  Total word edits vs P10.5={bib_doc['total_word_edits_vs_p105']} "
            f"(PB={bib_doc['pillar_b_edits_count']}), "
            f"non_enlarging={bib_doc['non_enlarging_ok']}, preflight_fails={bib_doc['preflight_fail_codes']}",
            flush=True,
        )

    ledger: dict[str, Any] = {
        "schema_version": 1,
        "phase": "phase11_3_symmetric_backbone",
        "phase113_code_sha256": live_code_sha,
        "phase113_transitive_code_sha256": live_trans_sha,
        "promoted_arm": promoted_arm,
        "promotion_status": promotion_status,
        "promotion_governance_note": promotion_governance_note,
        "subtraction_gate_verdict": subtraction_gate_verdict,
        "subtraction_gate_by_arm": subtraction_gate_by_arm,
        "jamendolyrics_used_in_training": False,
        "zero_touch_jamendo20_protocol": True,
        "zero_song_specific_rules": True,
        "cloud_spend_usd": 0.0,
        "default_config": prom_cfg.to_json_dict(),
        "loao13_inner_oof_selection": {
            "all_int17_dpfix_mpair_no_int_op": ni_op_by_fold["all_int17"][0],
            "all_int17_dpfix_mpair_no_int_diag": all17_ni_diag,
            "selected_dpfix_mpair_no_int_by_fold": {a: ni_op_by_fold[a][0] for a in artists},
            "all_int17_dpfix_mpair_int_op": int_op_by_fold["all_int17"][0],
            "all_int17_dpfix_mpair_int_diag": all17_int_diag,
            "selected_dpfix_mpair_int_by_fold": {a: int_op_by_fold[a][0] for a in artists},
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
        help="Fast `<2s` read-only SHA & README parity verification of committed Phase 11.3 ledger.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write `phase113_ledger.json` and `README.md` after ReadOnlyBenchmarkGuard exits.",
    )
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    parser.add_argument("--up-state-cache", type=Path, default=DEFAULT_UP_STATE_PATH)
    parser.add_argument("--primitives-cache", type=Path, default=DEFAULT_PRIMITIVES_PATH)
    parser.add_argument("--ckpt-cache", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--p105-ledger", type=Path, default=DEFAULT_P105_LEDGER_PATH)
    parser.add_argument("--p112-ledger", type=Path, default=DEFAULT_P112_LEDGER_PATH)
    parser.add_argument("--p105-bundle", type=Path, default=DEFAULT_P105_BUNDLE_PATH)
    parser.add_argument("--bored-in-bristol-dir", type=Path, default=DEFAULT_BORED_IN_BRISTOL_DIR)
    args = parser.parse_args()

    if args.verify_ledger_only:
        verify_ledger_only(args.ledger_path, args.readme_path)
        return

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        ledger = run_full_phase113_benchmark(
            up_state_path=args.up_state_cache,
            primitives_path=args.primitives_cache,
            ckpt_path=args.ckpt_cache,
            p105_ledger_path=args.p105_ledger,
            p112_ledger_path=args.p112_ledger,
            p105_bundle_path=args.p105_bundle,
            bored_in_bristol_dir=args.bored_in_bristol_dir,
        )

    if args.write:
        args.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        args.ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        readme_md = _render_phase113_readme_markdown(ledger)
        args.readme_path.parent.mkdir(parents=True, exist_ok=True)
        args.readme_path.write_text(readme_md, encoding="utf-8")
        print(
            f"\n[Wrote] {args.ledger_path} (payload_sha={ledger['ledger_payload_sha256'][:12]}...) "
            f"and {args.readme_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
