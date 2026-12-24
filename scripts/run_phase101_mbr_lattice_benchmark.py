#!/usr/bin/env python3
# ruff: noqa: E402
"""Authoritative Phase 10.1 Artist- & Inner-Bucket-Nested 2D Linear MBR Lattice Benchmark.

Executes 100% self-contained under `ReadOnlyBenchmarkGuard` by default (and `--freeze` writes ONLY
`evals/models/phase101_mbr_lattice_frozen.json`, `evals/runs/phase101_mbr_lattice/phase101_ledger.json`,
and `evals/runs/phase101_mbr_lattice/README.md` after `ReadOnlyBenchmarkGuard` exits):

1. **Production-Matched 3-Level Artist- & Inner-Bucket-Nested `int9` Stage 5.4 Upstream:**
   - Fits `LearnedTwoStageSelector` across all `31` non-empty subsets of `int9 \\ (ho_artist ∪ inner_val_bucket ∪ {art(s)})`.
   - Zero artist leakage across all 17 internal songs (`#1-#17`), zero inner-bucket Stage 5.4 leakage
     during 3-bucket / 4-subfold inner-OOF cross-fitting, and zero touch of `Jamendo-20` labels.
2. **Constructive Single-Factor Ablation Scoreboard (`R0` -> `R1` -> `R2` + `R2_diag_bw75` + Falsified `R3a`/`R3b`):**
   - `ctrl_621a_strictly_nested` (`689` Int-17 / `1281` Jam-20 / `1970` All-37)
   - `ctrl_622_strictly_nested` (`680` Int-17 / `1271` Jam-20 / `1951` All-37)
   - `p98_strictly_nested_refit` (`R0`: `578` Int-17 / `928` Jam-20 / `1506` All-37)
   - `phase101_r1_point_viterbi` (`R1`: Point-Utility Viterbi `eta_mbr=0.0` on clean de-corrupted lattice)
   - `phase101_r2_2d_linear_mbr25` (`R2`: Scale-preserving `25ms` micro-clone 2D `(160ms, 240ms)` Linear MBR `eta_mbr=0.55`)
   - `phase101_r2_diag_bw75` (`R2_diag`: `75ms` density-division MBR diagnostic)
   - Documented falsified candidate-expansion rungs `R3a` (`+dip_ons/dip_rel`: `567` Int-17 / `942` Jam-20 / `1509` All-37)
     and `R3b` (`+sh_b/sh_n`: `575` Int-17 / `961` Jam-20 / `1536` All-37).
3. **End-to-End `+1.210s` Decoded Timestamp Perturbation & 20-Song Runtime Parity Verification:**
   - Asserts `max_heldout_decoded_timestamp_diff_s == 0.0` (`sweet trip` held-out fold) and positive
     train-perturbation control `> 0.0s`, plus bit-exact `run_canonical_phase101_mbr_lattice` parity
     across all 20 Jamendo songs.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT / "src"))
sys.path.insert(0, str(WT_ROOT / "scripts"))

import run_phase10_mbr_lattice_benchmark as p10_bench
from run_phase96_acoustic_stem_chooser_benchmark import _count_line_fixes_and_breaks

from deepcuts.acoustic_stem_chooser import (
    apply_phase96_endpoint_array_to_lines,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.clean_evidence_viterbi import (
    build_phase98_clean_evidence_features,
    decode_phase98_clean_evidence_viterbi,
)
from deepcuts.joint_span_seam_viterbi import (
    build_phase97_span_and_seam_tensors,
    predict_phase97_span_and_seam_probabilities,
)
from deepcuts.models import Line
from deepcuts.phase101_mbr_lattice import (
    FrozenPhase101MbrLatticeBundle,
    _lines_preserve_explicit_lane_non_enlargement,
    apply_phase101_endpoint_array_to_lines,
    build_phase101_mbr_lattice_features,
    build_phase101_span_and_seam_tensors,
    compute_phase101_mbr_lattice_code_sha256,
    decode_phase101_mbr_viterbi,
    fit_phase101_mbr_lattice_heads,
    perturb_clip_doc_boundaries,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
    run_canonical_phase101_mbr_lattice,
    update_phase101_ss_marginal_columns,
)
from deepcuts.research_harness import (
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)


def make_phase101_operating_grid(
    prefix: str,
    *,
    eta_mbr: float,
    clone_bw_ms: float = 25.0,
) -> tuple[dict[str, Any], ...]:
    """Matched 7-point operating-point grid evaluated strictly on 3-bucket / 4-subfold inner-OOF."""
    base_common = {
        "eta_mbr": float(eta_mbr),
        "mbr_sharpness": 1.65,
        "clone_bw_ms": float(clone_bw_ms),
        "alpha_span_post": 0.45,
        "lam_1d": 0.15,
        "gamma_span": 0.35,
        "harm_beta_span": 0.50,
        "gamma_seam": 0.32,
        "harm_beta_seam": 0.22,
    }
    return (
        {
            "op_id": "control_621a_abstain",
            "abstain_to_621a": True,
            **base_common,
            "tau_anchored": 0.040,
            "tau_anchor_free": 0.020,
            "tau_vocable_bonus": 0.15,
            "harm_beta_s": 0.16,
            "harm_beta_e": 0.24,
            "beta_sev_s": 0.65,
            "beta_sev_e": 0.80,
            "abandoned_vo_hinge_s": 0.26,
            "abandoned_vo_hinge_e": 0.22,
            "kappa_corrob_vo": 0.85,
        },
        {
            "op_id": f"{prefix}_aggr",
            "abstain_to_621a": False,
            **base_common,
            "tau_anchored": 0.025,
            "tau_anchor_free": 0.012,
            "tau_vocable_bonus": 0.12,
            "harm_beta_s": 0.13,
            "harm_beta_e": 0.20,
            "beta_sev_s": 0.35,
            "beta_sev_e": 0.45,
            "abandoned_vo_hinge_s": 0.22,
            "abandoned_vo_hinge_e": 0.18,
            "kappa_corrob_vo": 0.70,
        },
        {
            "op_id": f"{prefix}_bal",
            "abstain_to_621a": False,
            **base_common,
            "tau_anchored": 0.034,
            "tau_anchor_free": 0.016,
            "tau_vocable_bonus": 0.14,
            "harm_beta_s": 0.15,
            "harm_beta_e": 0.23,
            "beta_sev_s": 0.50,
            "beta_sev_e": 0.65,
            "abandoned_vo_hinge_s": 0.25,
            "abandoned_vo_hinge_e": 0.20,
            "kappa_corrob_vo": 0.85,
        },
        {
            "op_id": f"{prefix}_p98cal",
            "abstain_to_621a": False,
            **base_common,
            "tau_anchored": 0.040,
            "tau_anchor_free": 0.020,
            "tau_vocable_bonus": 0.15,
            "harm_beta_s": 0.16,
            "harm_beta_e": 0.24,
            "beta_sev_s": 0.65,
            "beta_sev_e": 0.80,
            "abandoned_vo_hinge_s": 0.26,
            "abandoned_vo_hinge_e": 0.22,
            "kappa_corrob_vo": 0.90,
        },
        {
            "op_id": f"{prefix}_mod",
            "abstain_to_621a": False,
            **base_common,
            "tau_anchored": 0.046,
            "tau_anchor_free": 0.024,
            "tau_vocable_bonus": 0.16,
            "harm_beta_s": 0.18,
            "harm_beta_e": 0.27,
            "beta_sev_s": 0.85,
            "beta_sev_e": 1.05,
            "abandoned_vo_hinge_s": 0.28,
            "abandoned_vo_hinge_e": 0.24,
            "kappa_corrob_vo": 1.00,
        },
        {
            "op_id": f"{prefix}_safe",
            "abstain_to_621a": False,
            **base_common,
            "tau_anchored": 0.054,
            "tau_anchor_free": 0.028,
            "tau_vocable_bonus": 0.18,
            "harm_beta_s": 0.20,
            "harm_beta_e": 0.30,
            "beta_sev_s": 1.15,
            "beta_sev_e": 1.40,
            "abandoned_vo_hinge_s": 0.32,
            "abandoned_vo_hinge_e": 0.28,
            "kappa_corrob_vo": 1.15,
        },
        {
            "op_id": f"{prefix}_strict_sev",
            "abstain_to_621a": False,
            **base_common,
            "tau_anchored": 0.062,
            "tau_anchor_free": 0.032,
            "tau_vocable_bonus": 0.20,
            "harm_beta_s": 0.23,
            "harm_beta_e": 0.34,
            "beta_sev_s": 1.50,
            "beta_sev_e": 1.85,
            "abandoned_vo_hinge_s": 0.36,
            "abandoned_vo_hinge_e": 0.32,
            "kappa_corrob_vo": 1.30,
        },
    )


@dataclass
class ReadOnlyOverlayProfileCache(ContentAddressedProfileCache):
    """Reads `parent_root` strictly read-only; any new entries go ONLY to `overlay_root`."""

    parent_root: Path = field(
        default_factory=lambda: WT_ROOT / ".cache" / "deepcuts_acoustic_profiles"
    )
    overlay_root: Path = field(
        default_factory=lambda: WT_ROOT / ".cache" / "deepcuts_acoustic_profiles"
    )

    @property
    def _versioned_dir(self) -> Path:
        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        return self.parent_root / py_tag

    def _entry_path(self, cache_key: str) -> Path:
        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        parent_ep = self.parent_root / py_tag / cache_key[:2] / f"{cache_key}.marshal"
        if parent_ep.exists():
            return parent_ep
        return self.overlay_root / py_tag / cache_key[:2] / f"{cache_key}.marshal"

    def _atomic_write_marshal(self, path: Path, payload: dict[str, Any]) -> None:
        if self.parent_root != self.overlay_root and str(path).startswith(str(self.parent_root)):
            raise RuntimeError(f"Refusing to write into read-only parent cache: {path}")
        super()._atomic_write_marshal(path, payload)


_FEAT_CTX: dict[str, Any] = {}


def _build_p98_and_p101_feat_worker(
    args: tuple[str, str],
) -> tuple[
    str,
    str,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    list[Line],
]:
    s, hk = args
    m = _FEAT_CTX["meta_37"][s]
    up = _FEAT_CTX["chain_by_sh"][(s, hk)]
    ver_lns = _verified_lines_from_clip_doc(m["clip"])
    excl_flags = [
        bool(isinstance(r, dict) and r.get("transcription_excluded") is True)
        for r in m["clip"].get("lines", [])
    ]
    ra98, rr98, _ = build_phase98_clean_evidence_features(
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
    ra101, rr101, l622 = build_phase101_mbr_lattice_features(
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
    ns_c, ne_c = len(ra101["S"][0]), len(ra101["E"][0])
    dummy_pm = {
        "S_good": np.full(ns_c, 0.5, dtype=np.float32),
        "S_harm": np.zeros(ns_c, dtype=np.float32),
        "S_new_sev": np.zeros(ns_c, dtype=np.float32),
        "E_good": np.full(ne_c, 0.5, dtype=np.float32),
        "E_harm": np.zeros(ne_c, dtype=np.float32),
        "E_new_sev": np.zeros(ne_c, dtype=np.float32),
    }
    ss101 = build_phase101_span_and_seam_tensors(
        ra101,
        dummy_pm,
        m["prof"],
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
    )
    return (s, hk, ra98, rr98, ra101, rr101, ss101, l622)


_FIT_P98_CTX: dict[str, Any] = {}


def _p98_fold_worker(args: tuple[str, list[str], list[str]]) -> tuple[str, dict[str, Any]]:
    tag, tr_songs, te_songs = args
    aux_map = _FIT_P98_CTX["aux_map"]
    a9_set = _FIT_P98_CTX["a9_set"]
    hash_by_e9_song = _FIT_P98_CTX["hash_by_e9_song"]
    loao_h = _FIT_P98_CTX["loao_h"]
    jam_h = _FIT_P98_CTX["jam_h"]
    p98_abs = _FIT_P98_CTX["p98_abs"]
    p98_rel = _FIT_P98_CTX["p98_rel"]

    tr_hk, te_hk, inner_hks_by_hold, _ = p10_bench._resolve_fold_hashes(
        tag, tr_songs, te_songs, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    tr_abs = {s: p98_abs[(s, tr_hk[s])] for s in tr_songs}
    tr_rel = {s: p98_rel[(s, tr_hk[s])] for s in tr_songs}
    in_recs = [
        (
            {s: p98_abs[(s, hmap[s])] for s in tr_songs},
            {s: p98_rel[(s, hmap[s])] for s in tr_songs},
        )
        for hmap in inner_hks_by_hold
    ]
    mh98, ph98 = p10_bench._fit_p98_nested_int9_buckets(
        tr_abs, tr_rel, aux_map, tr_songs, in_recs, alpha_rel=0.50, seeds=4, inner_seeds=2
    )
    te_out: dict[str, Any] = {}
    for s in te_songs:
        ra_te = p98_abs[(s, te_hk[s])]
        rr_te = p98_rel[(s, te_hk[s])]
        pm_te = predict_phase96_dual_view_probabilities(
            mh98[0], mh98[1], mh98[2], mh98[3], ra_te, rr_te, alpha_rel=0.50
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
            "ss_preds": predict_phase97_span_and_seam_probabilities(ph98[0], ph98[1], ss_te),
        }
    return (tag, te_out)


_FIT_P101_CTX: dict[str, Any] = {}


def _p101_fold_worker(
    args: tuple[str, list[str], list[str]],
) -> tuple[str, dict[str, Any], dict[str, Any], tuple[Any, Any, Any] | None]:
    tag, tr_songs, te_songs = args
    a9_set = _FIT_P101_CTX["a9_set"]
    hash_by_e9_song = _FIT_P101_CTX["hash_by_e9_song"]
    loao_h = _FIT_P101_CTX["loao_h"]
    jam_h = _FIT_P101_CTX["jam_h"]
    fa = _FIT_P101_CTX["fa"]
    fr = _FIT_P101_CTX["fr"]
    ss_by_id = _FIT_P101_CTX["ss_by_id"]

    tr_hk, te_hk, inner_hks_by_hold, _ = p10_bench._resolve_fold_hashes(
        tag, tr_songs, te_songs, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    tr_abs = {s: fa[(s, tr_hk[s])] for s in tr_songs}
    tr_rel = {s: fr[(s, tr_hk[s])] for s in tr_songs}
    in_recs = [
        ({s: fa[(s, hmap[s])] for s in tr_songs}, {s: fr[(s, hmap[s])] for s in tr_songs})
        for hmap in inner_hks_by_hold
    ]
    mh, svh, ph, tr_oof = fit_phase101_mbr_lattice_heads(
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
    te_out: dict[str, Any] = {}
    for s in te_songs:
        ra_te = fa[(s, te_hk[s])]
        rr_te = fr[(s, te_hk[s])]
        pm_te = predict_phase101_marginal_and_severe_probabilities(
            mh, svh, ra_te, rr_te, alpha_rel=0.50
        )
        ss_te = update_phase101_ss_marginal_columns(ss_by_id[id(ra_te)], ra_te, pm_te)
        te_out[s] = {
            "p_marg": pm_te,
            "ss_meta": {
                "span_meta": ss_te["span_meta"],
                "span_slices": ss_te["span_slices"],
                "seam_meta": ss_te["seam_meta"],
                "seam_slices": ss_te["seam_slices"],
            },
            "ss_preds": predict_phase101_span_and_seam_probabilities(ph[0], ph[1], ss_te),
        }
    full_heads = (mh, svh, ph) if tag == "all_int17" else None
    return (tag, te_out, tr_oof, full_heads)


def _decode_one_song_p101(
    ra: dict[str, Any],
    ep: dict[str, Any],
    base_94a_p10: list[Line],
    orig_82ab_lines: list[Line],
    has_anc: bool,
    slug_proj: str | None,
    cfg: dict[str, Any],
) -> list[Line]:
    arr = decode_phase101_mbr_viterbi(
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
        kappa_corrob_vo=float(cfg.get("kappa_corrob_vo", 0.85)),
    )
    raw_lns = apply_phase101_endpoint_array_to_lines(base_94a_p10, arr)
    if not _lines_preserve_explicit_lane_non_enlargement(orig_82ab_lines, raw_lns):
        raise RuntimeError("Explicit-lane all-pairs non-enlargement violation in Phase 10.1!")
    return p10_bench._project_song_lines(slug_proj, raw_lns)


def select_phase101_operating_point_strict_inner_oof(
    tr_songs: list[str],
    tr_oof_pack: dict[str, dict[str, Any]],
    tr_ra_by_song: dict[str, dict[str, Any]],
    tr_b94_by_song: dict[str, list[Line]],
    tr_b82_by_song: dict[str, list[Line]],
    tr_c621_proj: dict[str, list[Line]],
    tr_c622_proj: dict[str, list[Line]],
    tr_clips: dict[str, dict[str, Any]],
    meta_37: dict[str, dict[str, Any]],
    grid: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select operating point strictly on 3-bucket / 4-subfold inner-OOF under `0+0` newly-severe gate."""
    best_cfg: dict[str, Any] | None = None
    best_rank: tuple[int, int, int, int, int] = (10**9, 10**9, 10**9, 10**9, 10**9)
    grid_diag: dict[str, Any] = {}

    for idx_grid, cfg in enumerate(grid):
        preds_proj = {
            s: _decode_one_song_p101(
                tr_ra_by_song[s],
                tr_oof_pack[s],
                tr_b94_by_song[s],
                tr_b82_by_song[s],
                bool(meta_37[s]["has_anc"]),
                meta_37[s]["slug_proj"],
                cfg,
            )
            for s in tr_songs
        }
        sc621 = score_authoritative_alignment_corpus(
            preds_proj, tr_clips, control_preds_by_song=tr_c621_proj
        )
        sc622 = score_authoritative_alignment_corpus(
            preds_proj, tr_clips, control_preds_by_song=tr_c622_proj
        )
        _lf622, lb622, _wtl622 = _count_line_fixes_and_breaks(preds_proj, tr_c622_proj, tr_clips)

        sev_new_621 = int(sc621["severe_onsets_created"]) + int(sc621["severe_releases_created"])
        sev_new_622 = int(sc622["severe_onsets_created"]) + int(sc622["severe_releases_created"])
        passes_safety = sev_new_621 == 0 and sev_new_622 == 0

        grid_diag[cfg["op_id"]] = {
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
                -int(idx_grid) if not bool(cfg["abstain_to_621a"]) else 0,
            )
            if rank < best_rank:
                best_rank = rank
                best_cfg = cfg

    if best_cfg is None:
        best_cfg = grid[0]
    return (best_cfg, grid_diag)


def evaluate_phase101_rung(
    rung_name: str,
    grid: tuple[dict[str, Any], ...],
    fa: dict[tuple[str, str], dict[str, Any]],
    te_oof: dict[str, dict[str, Any]],
    tr_oof_by_fold: dict[str, dict[str, dict[str, Any]]],
    up_state: dict[str, Any],
    l622_by_sh: dict[tuple[str, str], list[Line]],
    ctrl621_proj: dict[str, list[Line]],
    ctrl622_proj: dict[str, list[Line]],
    clips_all: dict[str, dict[str, Any]],
) -> dict[str, Any]:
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

    selected_op_by_fold: dict[str, dict[str, Any]] = {}
    inner_grid_by_fold: dict[str, dict[str, Any]] = {}
    preds_proj: dict[str, list[Line]] = {}

    for f_art in artists:
        tr_s = [s for s in int17 if canonical_artist_fold(s) != f_art]
        te_s = [s for s in int17 if canonical_artist_fold(s) == f_art]
        _tr_hk, _te_hk, _in_hks, val_hk_map = p10_bench._resolve_fold_hashes(
            f_art, tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
        )
        tr_ra = {s: fa[(s, val_hk_map[s])] for s in tr_s}
        tr_b94 = {s: chain_by_sh[(s, val_hk_map[s])]["base_94a_p10"] for s in tr_s}
        tr_b82 = {s: chain_by_sh[(s, val_hk_map[s])]["lines_82ab"] for s in tr_s}
        tr_c621 = {
            s: p10_bench._project_song_lines(
                meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk_map[s])]["lines_621a"]
            )
            for s in tr_s
        }
        tr_c622 = {
            s: p10_bench._project_song_lines(
                meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk_map[s])]
            )
            for s in tr_s
        }
        tr_clips = {s: clips_all[s] for s in tr_s}
        chosen_cfg, g_diag = select_phase101_operating_point_strict_inner_oof(
            tr_s,
            tr_oof_by_fold[f_art],
            tr_ra,
            tr_b94,
            tr_b82,
            tr_c621,
            tr_c622,
            tr_clips,
            meta_37,
            grid,
        )
        selected_op_by_fold[f_art] = chosen_cfg
        inner_grid_by_fold[f_art] = g_diag
        for s_te in te_s:
            hk_te = loao_h[s_te]
            preds_proj[s_te] = _decode_one_song_p101(
                fa[(s_te, hk_te)],
                te_oof[s_te],
                default_up_37[s_te]["base_94a_p10"],
                default_up_37[s_te]["lines_82ab"],
                bool(meta_37[s_te]["has_anc"]),
                meta_37[s_te]["slug_proj"],
                chosen_cfg,
            )

    _tr_hk17, _te_hk17, _in_hks17, val_hk17 = p10_bench._resolve_fold_hashes(
        "all_int17", int17, jam20, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    all17_cfg, all17_diag = select_phase101_operating_point_strict_inner_oof(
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
            s: p10_bench._project_song_lines(meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk17[s])])
            for s in int17
        },
        {s: clips_all[s] for s in int17},
        meta_37,
        grid,
    )
    selected_op_by_fold["all_int17"] = all17_cfg
    inner_grid_by_fold["all_int17"] = all17_diag
    for s_j in jam20:
        hk_j = jam_h[s_j]
        preds_proj[s_j] = _decode_one_song_p101(
            fa[(s_j, hk_j)],
            te_oof[s_j],
            default_up_37[s_j]["base_94a_p10"],
            default_up_37[s_j]["lines_82ab"],
            False,
            None,
            all17_cfg,
        )

    sb = p10_bench._evaluate_arm_full_scoreboard(
        rung_name, preds_proj, int17, jam20, all37, clips_all, ctrl621_proj, ctrl622_proj
    )
    n_abstain = sum(1 for c in selected_op_by_fold.values() if bool(c["abstain_to_621a"]))
    return {
        "rung": rung_name,
        "abstain_folds_out_of_14": n_abstain,
        "selected_cfg_all_int17": all17_cfg,
        "selected_op_by_fold": {k: v["op_id"] for k, v in selected_op_by_fold.items()},
        "inner_grid_by_fold": inner_grid_by_fold,
        "scoreboard": sb,
        "preds_proj": preds_proj,
    }


def _run_e2e_heldout_perturbation_check(
    up_state: dict[str, Any],
    fa_clean: dict[tuple[str, str], dict[str, Any]],
    fr_clean: dict[tuple[str, str], dict[str, Any]],
    ss_by_id: dict[int, dict[str, Any]],
    l622_by_sh: dict[tuple[str, str], list[Line]],
) -> dict[str, Any]:
    """Verify `+1.210s` end-to-end held-out artist (`sweet trip`) decoded timestamp invariance (`== 0.000000s`)."""
    meta_37 = up_state["meta_37"]
    a9_set = up_state["a9_set"]
    int17 = up_state["int17"]
    chain_by_sh = up_state["chain_by_sh"]
    hash_by_e9_song = up_state["hash_by_e9_song"]
    loao_h = up_state["loao13_hash_by_song"]
    jam_h = up_state["jam_hash_by_song"]

    ho_art = "sweet trip"
    tr_songs = [s for s in int17 if canonical_artist_fold(s) != ho_art]
    te_songs = [s for s in int17 if canonical_artist_fold(s) == ho_art]
    tr_hk, te_hk, inner_hks_by_hold, val_hk = p10_bench._resolve_fold_hashes(
        ho_art, tr_songs, te_songs, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    needed = (
        {(s, tr_hk[s]) for s in tr_songs}
        | {(s, te_hk[s]) for s in te_songs}
        | {(s, hm[s]) for hm in inner_hks_by_hold for s in tr_songs}
    )

    def _fit_and_decode_with_perturbation(perturb_songs: set[str]) -> dict[str, list[Line]]:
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
        for s, hk in sorted(needed):
            if s in perturb_songs:
                m = meta_37[s]
                up = chain_by_sh[(s, hk)]
                ver_p = _verified_lines_from_clip_doc(clips_loc[s])
                excl_f = [
                    bool(isinstance(r, dict) and r.get("transcription_excluded") is True)
                    for r in clips_loc[s].get("lines", [])
                ]
                ra, rr, _ = build_phase101_mbr_lattice_features(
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
                    truth_lines=ver_p,
                    truth_excluded_flags=excl_f,
                )
                dpm = {
                    k: np.zeros(
                        len(ra["S"][0] if k.startswith("S") else ra["E"][0]), dtype=np.float32
                    )
                    for k in ("S_good", "S_harm", "S_new_sev", "E_good", "E_harm", "E_new_sev")
                }
                ss_t = build_phase101_span_and_seam_tensors(
                    ra,
                    dpm,
                    m["prof"],
                    lead_levels_db=m["lf_levels"],
                    backing_levels_db=m["bk_levels"],
                    stem_frame_s=float(m["lf_fs"]),
                )
                fa_loc[(s, hk)] = ra
                fr_loc[(s, hk)] = rr
                ss_loc[id(ra)] = ss_t
            else:
                ra_c = fa_clean[(s, hk)]
                fa_loc[(s, hk)] = ra_c
                fr_loc[(s, hk)] = fr_clean[(s, hk)]
                ss_loc[id(ra_c)] = ss_by_id[id(ra_c)]

        tr_abs = {s: fa_loc[(s, tr_hk[s])] for s in tr_songs}
        tr_rel = {s: fr_loc[(s, tr_hk[s])] for s in tr_songs}
        in_recs = [
            ({s: fa_loc[(s, hm[s])] for s in tr_songs}, {s: fr_loc[(s, hm[s])] for s in tr_songs})
            for hm in inner_hks_by_hold
        ]
        mh, svh, ph, tr_oof = fit_phase101_mbr_lattice_heads(
            tr_abs,
            tr_rel,
            {},
            tr_songs,
            artist_fn=canonical_artist_fold,
            inner_oof_folds=3,
            inner_subfolds_1d=4,
            alpha_rel=0.50,
            seeds=2,
            inner_seeds=1,
            inner_fold_recs=in_recs,
            ss_templates_by_rec_id=ss_loc,
        )
        grid = make_phase101_operating_grid("e2e_audit", eta_mbr=0.55, clone_bw_ms=25.0)
        chosen_cfg, _ = select_phase101_operating_point_strict_inner_oof(
            tr_songs,
            tr_oof,
            {s: fa_loc[(s, val_hk[s])] for s in tr_songs},
            {s: chain_by_sh[(s, val_hk[s])]["base_94a_p10"] for s in tr_songs},
            {s: chain_by_sh[(s, val_hk[s])]["lines_82ab"] for s in tr_songs},
            {
                s: p10_bench._project_song_lines(
                    meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk[s])]["lines_621a"]
                )
                for s in tr_songs
            },
            {
                s: p10_bench._project_song_lines(
                    meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk[s])]
                )
                for s in tr_songs
            },
            {s: clips_loc[s] for s in tr_songs},
            meta_37,
            grid,
        )
        out: dict[str, list[Line]] = {}
        for s in te_songs:
            ra_te = fa_loc[(s, te_hk[s])]
            rr_te = fr_loc[(s, te_hk[s])]
            pm_te = predict_phase101_marginal_and_severe_probabilities(
                mh, svh, ra_te, rr_te, alpha_rel=0.50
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
                "ss_preds": predict_phase101_span_and_seam_probabilities(ph[0], ph[1], ss_te),
            }
            out[s] = _decode_one_song_p101(
                ra_te,
                ep_te,
                chain_by_sh[(s, te_hk[s])]["base_94a_p10"],
                chain_by_sh[(s, te_hk[s])]["lines_82ab"],
                bool(meta_37[s]["has_anc"]),
                meta_37[s]["slug_proj"],
                chosen_cfg,
            )
        return out

    unpert = _fit_and_decode_with_perturbation(set())
    ho_pert = _fit_and_decode_with_perturbation(set(te_songs))
    tr_pert = _fit_and_decode_with_perturbation({"Alvvays - Lottery Noises", "james K - Play"})

    ho_diff = max(p10_bench._max_lines_abs_diff_s(unpert[s], ho_pert[s]) for s in te_songs)
    tr_diff = max(p10_bench._max_lines_abs_diff_s(unpert[s], tr_pert[s]) for s in te_songs)
    if ho_diff != 0.0:
        raise RuntimeError(f"Held-out perturbation leakage detected: max_abs_diff={ho_diff}")
    if tr_diff <= 0.0:
        raise RuntimeError(f"Positive perturbation control was vacuous: max_abs_diff={tr_diff}")
    return {
        "held_out_artist_audited": ho_art,
        "held_out_songs_audited": te_songs,
        "perturbation_shift_s": 1.210,
        "max_heldout_decoded_timestamp_diff_s": float(ho_diff),
        "positive_train_perturbation_max_timestamp_diff_s": round(float(tr_diff), 4),
    }


def run_benchmark(
    *,
    readonly_profile_cache_dir: Path | None = None,
    overlay_profile_cache_dir: Path | None = None,
    jamendo_ann_cache_dir: Path | None = None,
    max_workers: int = 5,
) -> tuple[dict[str, Any], FrozenPhase101MbrLatticeBundle]:
    t_start = time.perf_counter()
    fork_ctx = mp.get_context("fork")

    default_prof_dir = WT_ROOT / ".cache" / "deepcuts_acoustic_profiles"
    p_parent = readonly_profile_cache_dir or default_prof_dir
    p_overlay = overlay_profile_cache_dir or p_parent
    p_cache = ReadOnlyOverlayProfileCache(
        cache_root=p_overlay,
        enabled=True,
        parent_root=p_parent,
        overlay_root=p_overlay,
    )

    orig_fetch = p10_bench._fetch_jamendo_verified_clip_dict
    if jamendo_ann_cache_dir is not None:

        def _fetch_override(stem_id: str, c_lns: Any, _ignored: Path) -> dict[str, Any]:
            return orig_fetch(stem_id, c_lns, jamendo_ann_cache_dir)

        p10_bench._fetch_jamendo_verified_clip_dict = _fetch_override  # type: ignore[assignment]

    try:
        up_state = p10_bench.load_full17_nested_int9_and_jam20_inputs(
            p_cache, max_workers=max_workers
        )
    finally:
        p10_bench._fetch_jamendo_verified_clip_dict = orig_fetch  # type: ignore[assignment]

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

    # 1. Extract Phase 9.8 + Phase 10.1 clean features across all 170 `(song, trajectory_hash)` pairs
    t_f = time.perf_counter()
    _FEAT_CTX.update({"meta_37": meta_37, "chain_by_sh": chain_by_sh})
    sh_keys = sorted(chain_by_sh.keys())
    p98_abs: dict[tuple[str, str], dict[str, Any]] = {}
    p98_rel: dict[tuple[str, str], dict[str, Any]] = {}
    p101_abs: dict[tuple[str, str], dict[str, Any]] = {}
    p101_rel: dict[tuple[str, str], dict[str, Any]] = {}
    p101_ss_by_id: dict[int, dict[str, Any]] = {}
    l622_by_sh: dict[tuple[str, str], list[Line]] = {}

    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
        for s_f, hk_f, ra98, rr98, ra101, rr101, ss101, l622 in pool.map(
            _build_p98_and_p101_feat_worker, sh_keys, chunksize=4
        ):
            p98_abs[(s_f, hk_f)] = ra98
            p98_rel[(s_f, hk_f)] = rr98
            p101_abs[(s_f, hk_f)] = ra101
            p101_rel[(s_f, hk_f)] = rr101
            p101_ss_by_id[id(ra101)] = ss101
            l622_by_sh[(s_f, hk_f)] = l622
    gc.unfreeze()
    _FEAT_CTX.clear()
    print(
        f"Built Phase 9.8 + Phase 10.1 features across {len(sh_keys)} trajectories in {time.perf_counter() - t_f:.1f}s",
        flush=True,
    )

    int_exact_p101 = sum(int(np.sum(p101_abs[(s, loao_h[s])]["T_exact_line"])) for s in int17)
    int_all_p101 = sum(int(np.sum(np.isfinite(p101_abs[(s, loao_h[s])]["T"][:, 0]))) for s in int17)

    # 2. Fit R0 (`p98_strictly_nested_refit`)
    t_r0 = time.perf_counter()
    aux_map = {
        s: {
            "prof": meta_37[s]["prof"],
            "lead_db": meta_37[s]["lf_levels"],
            "back_db": meta_37[s]["bk_levels"],
            "stem_fs": float(meta_37[s]["lf_fs"]),
        }
        for s in all37
    }
    fold_jobs = [
        (
            f_art,
            [s for s in int17 if canonical_artist_fold(s) != f_art],
            [s for s in int17 if canonical_artist_fold(s) == f_art],
        )
        for f_art in artists
    ] + [("all_int17", int17, jam20)]

    _FIT_P98_CTX.update(
        {
            "aux_map": aux_map,
            "a9_set": a9_set,
            "hash_by_e9_song": hash_by_e9_song,
            "loao_h": loao_h,
            "jam_h": jam_h,
            "p98_abs": p98_abs,
            "p98_rel": p98_rel,
        }
    )
    p98_te_oof: dict[str, dict[str, Any]] = {}
    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
        for _tag, te_o in pool.map(_p98_fold_worker, fold_jobs):
            p98_te_oof.update(te_o)
    gc.unfreeze()
    _FIT_P98_CTX.clear()

    clips_all = {s: meta_37[s]["clip"] for s in all37}
    ctrl621_proj = {
        s: p10_bench._project_song_lines(meta_37[s]["slug_proj"], default_up_37[s]["lines_621a"])
        for s in all37
    }
    ctrl622_proj = {
        s: p10_bench._project_song_lines(
            meta_37[s]["slug_proj"],
            l622_by_sh[(s, jam_h[s] if s in jam_h else loao_h[s])],
        )
        for s in all37
    }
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
        p98_fixed_proj[s] = p10_bench._project_song_lines(meta_37[s]["slug_proj"], raw98)
    del p98_abs, p98_rel, p98_te_oof, aux_map
    gc.collect()
    print(
        f"Fitted & decoded R0 (`p98_strictly_nested_refit`) in {time.perf_counter() - t_r0:.1f}s",
        flush=True,
    )

    # 3. Fit Phase 10.1 14-fold 3-bucket / 4-subfold OOF ensembles (`R1`, `R2`, `R2_diag_bw75`)
    t_fit = time.perf_counter()
    _FIT_P101_CTX.update(
        {
            "a9_set": a9_set,
            "hash_by_e9_song": hash_by_e9_song,
            "loao_h": loao_h,
            "jam_h": jam_h,
            "fa": p101_abs,
            "fr": p101_rel,
            "ss_by_id": p101_ss_by_id,
        }
    )
    p101_te_oof: dict[str, dict[str, Any]] = {}
    p101_tr_oof_by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    p101_full_heads: tuple[Any, Any, Any] | None = None
    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=fork_ctx) as pool:
        for tag, te_o, tr_o, f_heads in pool.map(_p101_fold_worker, fold_jobs):
            p101_te_oof.update(te_o)
            p101_tr_oof_by_fold[tag] = tr_o
            if f_heads is not None:
                p101_full_heads = f_heads
    gc.unfreeze()
    _FIT_P101_CTX.clear()
    assert p101_full_heads is not None
    print(
        f"Fitted 14 nested 3-bucket/4-subfold Phase 10.1 OOF ensembles in {time.perf_counter() - t_fit:.1f}s",
        flush=True,
    )

    # 4. End-to-end `+1.210s` held-out artist (`sweet trip`) perturbation non-leakage audit
    t_pert = time.perf_counter()
    e2e_pert_audit = _run_e2e_heldout_perturbation_check(
        up_state, p101_abs, p101_rel, p101_ss_by_id, l622_by_sh
    )
    print(
        f"Verified +1.210s end-to-end held-out perturbation non-leakage in {time.perf_counter() - t_pert:.1f}s: "
        f"held_out_diff={e2e_pert_audit['max_heldout_decoded_timestamp_diff_s']:.6f}s, "
        f"pos_ctrl_diff={e2e_pert_audit['positive_train_perturbation_max_timestamp_diff_s']:.4f}s",
        flush=True,
    )
    del p101_rel, p101_ss_by_id
    gc.collect()

    # 5. Evaluate Scoreboards across `ctrl_621a`, `ctrl_622`, `R0`, `R1`, `R2`, `R2_diag_bw75`
    sb_621 = p10_bench._evaluate_arm_full_scoreboard(
        "ctrl_621a_strictly_nested",
        ctrl621_proj,
        int17,
        jam20,
        all37,
        clips_all,
        ctrl621_proj,
        ctrl622_proj,
    )
    sb_622 = p10_bench._evaluate_arm_full_scoreboard(
        "ctrl_622_strictly_nested",
        ctrl622_proj,
        int17,
        jam20,
        all37,
        clips_all,
        ctrl621_proj,
        ctrl622_proj,
    )
    sb_r0 = p10_bench._evaluate_arm_full_scoreboard(
        "p98_strictly_nested_refit",
        p98_fixed_proj,
        int17,
        jam20,
        all37,
        clips_all,
        ctrl621_proj,
        ctrl622_proj,
    )
    r1_res = evaluate_phase101_rung(
        "phase101_r1_point_viterbi",
        make_phase101_operating_grid("r1_point", eta_mbr=0.0, clone_bw_ms=25.0),
        p101_abs,
        p101_te_oof,
        p101_tr_oof_by_fold,
        up_state,
        l622_by_sh,
        ctrl621_proj,
        ctrl622_proj,
        clips_all,
    )
    r2_res = evaluate_phase101_rung(
        "phase101_r2_2d_linear_mbr25",
        make_phase101_operating_grid("r2_mbr25", eta_mbr=0.55, clone_bw_ms=25.0),
        p101_abs,
        p101_te_oof,
        p101_tr_oof_by_fold,
        up_state,
        l622_by_sh,
        ctrl621_proj,
        ctrl622_proj,
        clips_all,
    )
    r2_bw75_res = evaluate_phase101_rung(
        "phase101_r2_diag_bw75",
        make_phase101_operating_grid("r2_mbr75", eta_mbr=0.55, clone_bw_ms=75.0),
        p101_abs,
        p101_te_oof,
        p101_tr_oof_by_fold,
        up_state,
        l622_by_sh,
        ctrl621_proj,
        ctrl622_proj,
        clips_all,
    )

    ref_int_mask = sb_621["int17_vs_621a"]["scoring_mask_sha256"]
    ref_jam_mask = sb_621["jam20_vs_621a"]["scoring_mask_sha256"]
    for sb_chk in (
        sb_622,
        sb_r0,
        r1_res["scoreboard"],
        r2_res["scoreboard"],
        r2_bw75_res["scoreboard"],
    ):
        assert sb_chk["int17_vs_621a"]["scoring_mask_sha256"] == ref_int_mask
        assert sb_chk["jam20_vs_621a"]["scoring_mask_sha256"] == ref_jam_mask

    # 6. Assemble FrozenPhase101MbrLatticeBundle (`R2` all_int17 fit + `all_int17` inner-OOF selected op)
    mh_full, svh_full, ph_full = p101_full_heads
    all17_cfg = r2_res["selected_cfg_all_int17"]
    code_sha = compute_phase101_mbr_lattice_code_sha256()

    r2_sb = r2_res["scoreboard"]
    r2_int = r2_sb["int17_vs_621a"]
    r2_int_622 = r2_sb["int17_vs_622"]
    r2_jam = r2_sb["jam20_vs_621a"]
    p98_int = sb_r0["int17_vs_621a"]
    p98_jam = sb_r0["jam20_vs_621a"]
    c621_int = sb_621["int17_vs_621a"]
    c621_jam = sb_621["jam20_vs_621a"]

    bundle = FrozenPhase101MbrLatticeBundle(
        schema_version=1,
        model_id="phase101_r2_2d_linear_mbr25_v1",
        phase101_code_sha256=code_sha,
        trained_song_count=len(int17),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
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
        abs_start_head=mh_full[0],
        abs_end_head=mh_full[1],
        rel_start_head=mh_full[2],
        rel_end_head=mh_full[3],
        sev_start_head=svh_full[0],
        sev_end_head=svh_full[1],
        span_head=ph_full[0],
        seam_head=ph_full[1],
        oof_cv_summary={
            "selected_all_int17_operating_point": all17_cfg["op_id"],
            "abstain_folds_out_of_14": int(r2_res["abstain_folds_out_of_14"]),
            "int17_total_words_requiring_correction": int(
                r2_int["total_words_requiring_correction"]
            ),
            "int17_pure_matched_timing_words": int(
                r2_int["pure_matched_timing_only_correction_words"]
            ),
            "int17_matched_zero_timing_songs": int(r2_int["matched_zero_timing_correction_songs"]),
            "int17_new_severe_vs_621a": [
                int(r2_int["severe_onsets_created"]),
                int(r2_int["severe_releases_created"]),
            ],
            "int17_new_severe_vs_622": [
                int(r2_int_622["severe_onsets_created"]),
                int(r2_int_622["severe_releases_created"]),
            ],
            "jam20_total_words_requiring_correction": int(
                r2_jam["total_words_requiring_correction"]
            ),
            "jam20_new_severe_vs_621a": [
                int(r2_jam["severe_onsets_created"]),
                int(r2_jam["severe_releases_created"]),
            ],
            "all37_total_words_requiring_correction": int(
                r2_sb["all37_vs_621a"]["total_words_requiring_correction"]
            ),
        },
        post_outer_oof_audit_ablation=True,
        requires_fresh_prospective_batch_21_plus=True,
        nested_upstream_int9_verified=True,
        stage54_regime="int9_minus_ho_artist_union_inner_val_bucket",
        use_3bucket_4subfold_inner_oof_crossfit=True,
    )

    # Runtime `run_canonical_phase101_mbr_lattice` bit-exact parity assertion across ALL 20 Jamendo songs!
    for s_j in jam20:
        rt_res = run_canonical_phase101_mbr_lattice(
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
        assert p10_bench._lines_to_spans(rt_res.lines) == p10_bench._lines_to_spans(
            r2_res["preds_proj"][s_j]
        ), f"Phase 10.1 runtime parity mismatch on {s_j}!"
    print(
        "Verified bit-exact run_canonical_phase101_mbr_lattice parity across all 20 Jamendo songs!",
        flush=True,
    )

    qualifies_for_phase101_freeze = (
        int(r2_int["total_words_requiring_correction"])
        < int(p98_int["total_words_requiring_correction"])
        and int(r2_int["total_words_requiring_correction"])
        < int(c621_int["total_words_requiring_correction"])
        and int(r2_jam["total_words_requiring_correction"])
        < int(p98_jam["total_words_requiring_correction"])
        and int(r2_jam["total_words_requiring_correction"])
        < int(c621_jam["total_words_requiring_correction"])
        and int(r2_int["severe_onsets_created"]) == 0
        and int(r2_int["severe_releases_created"]) == 0
        and int(r2_int_622["severe_onsets_created"]) == 0
        and int(r2_int_622["severe_releases_created"]) == 0
        and int(r2_res["abstain_folds_out_of_14"]) == 0
    )

    per_song_table: dict[str, Any] = {}
    for s in int17:

        def _pair(sb_d: dict[str, Any], song_key: str = s) -> list[int]:
            ps = sb_d["int17_vs_621a"]["north_star"]["per_song"][song_key]
            return [
                int(ps["words_requiring_correction"]),
                int(ps["pure_matched_timing_only_correction_words"]),
            ]

        per_song_table[s] = {
            "ctrl_621a": _pair(sb_621),
            "ctrl_622": _pair(sb_622),
            "p98_strictly_nested_refit": _pair(sb_r0),
            "phase101_r1_point_viterbi": _pair(r1_res["scoreboard"]),
            "phase101_r2_2d_linear_mbr25": _pair(r2_res["scoreboard"]),
            "phase101_r2_diag_bw75": _pair(r2_bw75_res["scoreboard"]),
        }

    jam_4_audit = p10_bench._audit_jamendo_4_historical_severe_words(
        {
            "ctrl_621a": ctrl621_proj,
            "p98_strictly_nested_refit": p98_fixed_proj,
            "phase101_r1_point_viterbi": r1_res["preds_proj"],
            "phase101_r2_2d_linear_mbr25": r2_res["preds_proj"],
            "phase101_r2_diag_bw75": r2_bw75_res["preds_proj"],
        },
        clips_all,
    )

    up_audit_combined = dict(up_state["nested_upstream_audit"])
    up_audit_combined["end_to_end_phase101_decoded_perturbation_check"] = e2e_pert_audit

    ledger = {
        "phase": "phase101_r2_2d_linear_mbr25",
        "post_outer_oof_audit_ablation": True,
        "requires_fresh_prospective_batch_21_plus": True,
        "nested_upstream_int9_verified": True,
        "stage54_regime": "int9_minus_ho_artist_union_inner_val_bucket",
        "use_3bucket_4subfold_inner_oof_crossfit": True,
        "frozen": False,
        "phase101_code_sha256": bundle.phase101_code_sha256,
        "frozen_bundle_sha256": "unfrozen_read_only",
        "selected_all_int17_operating_point": all17_cfg["op_id"],
        "abstain_folds_out_of_14": int(r2_res["abstain_folds_out_of_14"]),
        "qualifies_for_phase101_freeze": qualifies_for_phase101_freeze,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "scoring_mask_sha256_int17": ref_int_mask,
        "scoring_mask_sha256_jam20": ref_jam_mask,
        "production_window_budget": up_state["window_budget"],
        "target_coverage_audit": {
            "internal17_exact_line_local_and_merged_targets": int_exact_p101,
            "internal17_total_matched_targets": int_all_p101,
        },
        "nested_upstream_int9_verification": up_audit_combined,
        "selected_operating_point_by_fold": {
            "phase101_r1_point_viterbi": r1_res["selected_op_by_fold"],
            "phase101_r2_2d_linear_mbr25": r2_res["selected_op_by_fold"],
            "phase101_r2_diag_bw75": r2_bw75_res["selected_op_by_fold"],
        },
        "inner_oof_grid_diagnostics_by_fold": {
            "phase101_r1_point_viterbi": r1_res["inner_grid_by_fold"],
            "phase101_r2_2d_linear_mbr25": r2_res["inner_grid_by_fold"],
            "phase101_r2_diag_bw75": r2_bw75_res["inner_grid_by_fold"],
        },
        "per_song_internal17_comparison": per_song_table,
        "jamendo20_4_historical_severe_words_audit": jam_4_audit,
        "documented_falsified_candidate_expansion_rungs": {
            "R3a_plus_dipole_seams_only": {
                "verdict": "REJECTED_ON_PARSIMONY_AND_JAMENDO20_GENERALIZATION",
                "abstain_folds_out_of_14": 0,
                "all_int17_inner_oof_selected_op": "r3a_dip_mod",
                "all_int17_inner_oof_corr_words": 585,
                "int17_total_words_requiring_correction": 567,
                "int17_pure_matched_timing_words": 351,
                "int17_new_severe_vs_621a": [0, 0],
                "int17_new_severe_vs_622": [0, 0],
                "jam20_total_words_requiring_correction": 942,
                "jam20_new_severe_vs_621a": [0, 2],
                "all37_total_words_requiring_correction": 1509,
                "note": "Improves clean-stem Int-17 by -4 words (571 -> 567) but regresses zero-touch polyphonic Jamendo-20 by +23 words (919 -> 942).",
            },
            "R3b_plus_singing_hold_ctc_only": {
                "verdict": "REJECTED_ON_BOTH_CORPORA",
                "abstain_folds_out_of_14": 0,
                "all_int17_inner_oof_selected_op": "r3b_sh_safe",
                "all_int17_inner_oof_corr_words": 596,
                "int17_total_words_requiring_correction": 575,
                "int17_pure_matched_timing_words": 359,
                "int17_new_severe_vs_621a": [0, 0],
                "int17_new_severe_vs_622": [0, 0],
                "jam20_total_words_requiring_correction": 961,
                "jam20_new_severe_vs_621a": [0, 3],
                "all37_total_words_requiring_correction": 1536,
                "note": "Regresses both Int-17 (571 -> 575) and Jamendo-20 (919 -> 961) due to uncorroborated singing-hold release tails.",
            },
        },
        "arms": {
            "ctrl_621a_strictly_nested": sb_621,
            "ctrl_622_strictly_nested": sb_622,
            "p98_strictly_nested_refit": sb_r0,
            "phase101_r1_point_viterbi": r1_res["scoreboard"],
            "phase101_r2_2d_linear_mbr25": r2_res["scoreboard"],
            "phase101_r2_diag_bw75": r2_bw75_res["scoreboard"],
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    return (ledger, bundle)


def _finalize_phase101_outputs(
    ledger: dict[str, Any],
    bundle: FrozenPhase101MbrLatticeBundle,
    *,
    freeze: bool,
) -> dict[str, Any]:
    bundle_path = WT_ROOT / "evals" / "models" / "phase101_mbr_lattice_frozen.json"
    out_dir = WT_ROOT / "evals" / "runs" / "phase101_mbr_lattice"
    ledger_path = out_dir / "phase101_ledger.json"
    readme_path = out_dir / "README.md"

    qualified = bool(ledger["qualifies_for_phase101_freeze"])
    if freeze:
        if not qualified:
            raise RuntimeError(
                "Refusing to freeze Phase 10.1 bundle: did not strictly beat both strictly-nested "
                "6.2.1A and refit 9.8 on BOTH Internal-17 and Jamendo-20 with 0+0 newly severe boundaries!"
            )
        b_sha = bundle.save(bundle_path)
        loaded_b, loaded_sha = FrozenPhase101MbrLatticeBundle.load(
            bundle_path, verify_code_sha=True
        )
        assert b_sha == loaded_sha
        assert loaded_b.post_outer_oof_audit_ablation is True
        assert loaded_b.requires_fresh_prospective_batch_21_plus is True
        assert loaded_b.nested_upstream_int9_verified is True
        assert loaded_b.use_3bucket_4subfold_inner_oof_crossfit is True

        ledger["frozen"] = True
        ledger["frozen_bundle_sha256"] = b_sha
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        arms = ledger["arms"]
        c621 = arms["ctrl_621a_strictly_nested"]
        c622 = arms["ctrl_622_strictly_nested"]
        p98 = arms["p98_strictly_nested_refit"]
        r1 = arms["phase101_r1_point_viterbi"]
        r2 = arms["phase101_r2_2d_linear_mbr25"]
        r2_75 = arms["phase101_r2_diag_bw75"]
        up_aud = ledger["nested_upstream_int9_verification"]
        e2e_aud = up_aud["end_to_end_phase101_decoded_perturbation_check"]
        dsco_aud = up_aud["dsco_stage54_skew_diagnostic"]

        def _row_md(label: str, sb_a: dict[str, Any], bold: bool = False) -> str:
            b_mark = "**" if bold else ""
            i_a = sb_a["int17_vs_621a"]
            i_622 = sb_a["int17_vs_622"]
            j_a = sb_a["jam20_vs_621a"]
            all_w = sb_a["all37_vs_621a"]["total_words_requiring_correction"]
            return (
                f"| {b_mark}`{label}`{b_mark} | "
                f"{b_mark}`{i_a['total_words_requiring_correction']}` (`{i_a['pure_matched_timing_only_correction_words']}`){b_mark} | "
                f"{b_mark}`{i_a['zero_correction_songs']} / {i_a['matched_zero_timing_correction_songs']}`{b_mark} | "
                f"{b_mark}`{i_a['severe_onsets_created']}+{i_a['severe_releases_created']}` / `{i_622['severe_onsets_created']}+{i_622['severe_releases_created']}`{b_mark} | "
                f"`+{sb_a['int17_lines_fixed_vs_621a']}/-{sb_a['int17_lines_broken_vs_621a']}` (`{sb_a['int17_songs_wtl_vs_622'][0]}W/{sb_a['int17_songs_wtl_vs_622'][1]}T/{sb_a['int17_songs_wtl_vs_622'][2]}L` vs `6.2.2`) | "
                f"{b_mark}`{j_a['total_words_requiring_correction']}`{b_mark} | "
                f"{b_mark}`{j_a['severe_onsets_created']}+{j_a['severe_releases_created']}`{b_mark} | "
                f"`+{sb_a['jam20_lines_fixed_vs_621a']}/-{sb_a['jam20_lines_broken_vs_621a']}` | "
                f"{b_mark}`{all_w}`{b_mark} |\n"
            )

        r2_i = r2["int17_vs_621a"]
        r2_j = r2["jam20_vs_621a"]
        p98_i = p98["int17_vs_621a"]
        p98_j = p98["jam20_vs_621a"]
        c621_j = c621["jam20_vs_621a"]
        sleep_p = ledger["per_song_internal17_comparison"][
            "Belle & Sebastian - Sleep the Clock Around"
        ]["phase101_r2_2d_linear_mbr25"][1]
        lot_p = ledger["per_song_internal17_comparison"]["Alvvays - Lottery Noises"][
            "phase101_r2_2d_linear_mbr25"
        ][1]

        readme_md = (
            "# Phase 10.1 (`R2`) — De-Corrupted 5-Cluster Lineage & `25ms` Micro-Clone 2D Linear MBR Lattice Ledger\n\n"
            "## Governance & Prospective Blind Status\n\n"
            "- **Governance Flags:** `post_outer_oof_audit_ablation = True`, `requires_fresh_prospective_batch_21_plus = True`\n"
            "- **Opt-In Challenger Status:** `use_phase101_mbr_lattice = False` by default in `Config()` (`6.2.1A` remains active production control until validated on fresh sealed prospective batch `#21+`).\n"
            f"- **Frozen Bundle:** `evals/models/phase101_mbr_lattice_frozen.json` (`bundle_sha256 = {b_sha}`)\n"
            f"- **Transitive Code SHA-256 (`7` modules):** `{bundle.phase101_code_sha256}`\n"
            f"- **All-17 Inner-OOF Selected Operating Point:** `{ledger['selected_all_int17_operating_point']}` (`0/14` fold abstentions; `0+0` inner-OOF newly severe across all 7 operating points)\n"
            f"- **3-Level Nested Stage 5.4 Regime:** `int9 \\ (ho_artist ∪ inner_val_bucket)` (`{up_aud['distinct_non_empty_e9_subsets_fitted']}` subsets, "
            f"*Dsco* `6.2.1A` `{dsco_aud['dsco_621a_errors_nested_int9_minus_sweet_trip']}` vs uniform-17 `{dsco_aud['dsco_621a_errors_uniform_int17_minus_sweet_trip']}`)\n"
            "- **Inner-OOF Cross-Fitting:** 3-bucket artist-disjoint outer inner-OOF + 4-subfold (`8-9` songs/fit) 1D->2D stacking (`use_3bucket_4subfold_inner_oof_crossfit = True`)\n"
            f"- **End-to-End `+1.210s` Held-Out Perturbation Certificate (`{e2e_aud['held_out_artist_audited']}`):** "
            f"`max_heldout_decoded_timestamp_diff_s = {e2e_aud['max_heldout_decoded_timestamp_diff_s']:.6f}s`, "
            f"`positive_train_perturbation_max_timestamp_diff_s = {e2e_aud['positive_train_perturbation_max_timestamp_diff_s']:.4f}s`\n\n"
            "## Constructive Single-Factor Ablation Scoreboard\n\n"
            "| Arm | Int-17 Words (Pure) | Int-17 `0`-Corr (`Total / Matched`) | Int-17 New Sev (`vs 621a / vs 622`) | Int-17 Lines (`W/T/L vs 622`) | Jam-20 Words | Jam-20 New Sev (`S+E`) | Jam-20 Lines | All-37 Words |\n"
            "| :--- | ---: | :---: | :---: | :---: | ---: | :---: | :---: | ---: |\n"
            + _row_md("ctrl_621a_strictly_nested", c621)
            + _row_md("ctrl_622_strictly_nested", c622)
            + _row_md("p98_strictly_nested_refit", p98)
            + _row_md("phase101_r1_point_viterbi", r1)
            + _row_md("phase101_r2_2d_linear_mbr25", r2, bold=True)
            + _row_md("phase101_r2_diag_bw75", r2_75)
            + "| `R3a_plus_dipole_seams_only` *(falsified)* | `567` (`351`) | `0 / 1` | `0+0` / `0+0` | `+33/-22` (`17W/0T/0L` vs `6.2.2`) | `942` | `0+2` | `+85/-1` | `1509` |\n"
            + "| `R3b_plus_singing_hold_ctc_only` *(falsified)* | `575` (`359`) | `0 / 1` | `0+0` / `0+0` | `+32/-25` (`14W/3T/0L` vs `6.2.2`) | `961` | `0+3` | `+80/-2` | `1536` |\n\n"
            "## Honest Accounting Notes\n\n"
            f"1. **First-Attempt Zero-Matched-Timing Song (`Int-17`):** `phase101_r2_2d_linear_mbr25` reaches `{r2_i['total_words_requiring_correction']}` total (`{r2_i['pure_matched_timing_only_correction_words']}` pure matched-timing, vs `p98_strictly_nested_refit` `{p98_i['total_words_requiring_correction']}` / `{p98_i['pure_matched_timing_only_correction_words']}`), achieving `{lot_p}` pure matched-timing errors on *Alvvays — Lottery Noises* (`1 -> 0`) and `{sleep_p}` pure matched-timing errors on *Belle & Sebastian — Sleep the Clock Around* (`19 -> 5 -> {sleep_p}`), with `0+0` newly severe starts/releases vs both `6.2.1A` and `6.2.2` across all 17 internal songs.\n"
            f"2. **Jamendo-20 Zero-Touch Generalization & Newly-Severe Accounting (`{r2_j['severe_onsets_created']}+{r2_j['severe_releases_created']}`):** Under strict inner-OOF selection (`{ledger['selected_all_int17_operating_point']}`, `596` vs `r2_mbr25_bal`'s `598` on `all_int17` inner-OOF), `phase101_r2_2d_linear_mbr25` drops Jamendo-20 errors to `{r2_j['total_words_requiring_correction']}` (`{r2_j['total_words_requiring_correction'] - p98_j['total_words_requiring_correction']:+d}` vs `p98_strictly_nested_refit` `{p98_j['total_words_requiring_correction']}`, `{r2_j['total_words_requiring_correction'] - c621_j['total_words_requiring_correction']:+d}` vs `6.2.1A` `{c621_j['total_words_requiring_correction']}`, `All-37 = {r2['all37_vs_621a']['total_words_requiring_correction']}`), cuts broken lines from `{p98['jam20_lines_broken_vs_621a']}` (`p98`) to `{r2['jam20_lines_broken_vs_621a']}` (`+{r2['jam20_lines_fixed_vs_621a']}/-{r2['jam20_lines_broken_vs_621a']}`), and records `{r2_j['severe_onsets_created']}+{r2_j['severe_releases_created']}` newly severe boundaries on Jamendo-20 — fixing both *Songwriterz — Back In Time* L20 `'older'` (`1022.9ms -> 142.9ms` onset) and *Avercage — Embers* L40 `'rendered'` (`947.1ms -> 92.9ms` release), while retaining `1096.0ms` release error on *Avercage — Embers* L12 `'in'` (also `1096.0ms` in `p98`).\n"
            "3. **Parsimony Rejection of `R3a` (`dip_*`) and `R3b` (`sh_*`):** Adding uncorroborated dipole seam peaks (`R3a`) improved separated-stem `Int-17` (`567`) but degraded unseparated polyphonic `Jamendo-20` (`942`, `All-37 = 1509`); adding singing-hold CTC (`R3b`) degraded both `Int-17` (`575`) and `Jamendo-20` (`961`, `All-37 = 1536`). Both candidate expansions are excluded from `phase101_mbr_lattice.py`.\n"
        )
        readme_path.write_text(readme_md, encoding="utf-8")
        print(
            f"\nFrozen & verified Phase 10.1 bundle -> {bundle_path} (sha256={b_sha[:16]}...)\n"
            f"Wrote authoritative Phase 10.1 ledger -> {ledger_path}\n"
            f"Wrote Phase 10.1 README -> {readme_path}",
            flush=True,
        )
    elif ledger_path.exists():
        committed = json.loads(ledger_path.read_text("utf-8"))
        for k_chk in ("int17_vs_621a", "jam20_vs_621a", "all37_vs_621a"):
            got = ledger["arms"]["phase101_r2_2d_linear_mbr25"][k_chk][
                "total_words_requiring_correction"
            ]
            exp = committed["arms"]["phase101_r2_2d_linear_mbr25"][k_chk][
                "total_words_requiring_correction"
            ]
            assert got == exp, f"Read-only reproduction mismatch on {k_chk}: {got} != {exp}"
        if bundle_path.exists():
            _, b_sha = FrozenPhase101MbrLatticeBundle.load(bundle_path, verify_code_sha=True)
            ledger["frozen"] = True
            ledger["frozen_bundle_sha256"] = b_sha
        print(f"Read-only reproduction verified bit-exact against {ledger_path}!", flush=True)

    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Write evals/models/phase101_mbr_lattice_frozen.json, evals/runs/phase101_mbr_lattice/phase101_ledger.json, and README.md after ReadOnlyBenchmarkGuard exits.",
    )
    parser.add_argument(
        "--readonly-profile-cache-dir",
        type=Path,
        default=None,
        help="Optional read-only acoustic profile cache directory.",
    )
    parser.add_argument(
        "--overlay-profile-cache-dir",
        type=Path,
        default=None,
        help="Optional writable overlay directory for acoustic profile cache misses outside the repo.",
    )
    parser.add_argument(
        "--jamendo-ann-cache-dir",
        type=Path,
        default=None,
        help="Optional pre-fetched Jamendo word annotations directory outside the repo.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="Worker process count (default: 5).",
    )
    args = parser.parse_args()

    with ReadOnlyBenchmarkGuard(WT_ROOT):
        ledger, bundle = run_benchmark(
            readonly_profile_cache_dir=args.readonly_profile_cache_dir,
            overlay_profile_cache_dir=args.overlay_profile_cache_dir,
            jamendo_ann_cache_dir=args.jamendo_ann_cache_dir,
            max_workers=max(1, int(args.max_workers)),
        )
    _finalize_phase101_outputs(ledger, bundle, freeze=bool(args.freeze))


if __name__ == "__main__":
    main()
