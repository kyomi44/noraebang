#!/usr/bin/env python3
"""Phase 10.5 Zero-Encoder (`c == 0`) Heuristic Prior & Multiplicity Damping Benchmark & Red-Team Certificate Runner.

Executes strictly under `ReadOnlyBenchmarkGuard`, reads cached benchmark state from
`DEEPCUTS_BENCH_CACHE_DIR` (or `--up-state-cache` / `--primitives-cache`), cross-fits `all_int17`
(`3`-bucket x `4`-subfold inner-OOF), evaluates the full 8-clause Promotion Gate against `P0`
(`Phase 10.1 R2`), runs all 6 Mandatory Red-Team Verification Certificates (`+/-12 dB` `float32`
gain invariance, editorial/parens/`role`/`ROUTE` domain invariance, synthetic `noStem` LOAO-13
stress audit, `+1.210s` end-to-end held-out anchor-free artist truth perturbation on `sweet trip`
exercising both coherent non-base seam scoring and zero-encoder candidate damping, 37-song
`RuntimeWarning=error` + overlap non-enlargement + max-marginal constancy `< 1e-9`, and 20-song
`Jamendo-20` runtime-vs-benchmark parity), and supports `<3s` `--verify-frozen-only`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(
    os.environ.get("DEEPCUTS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[1]))
)
OVERLAY_DIR = Path(os.environ.get("DEEPCUTS_JOB_OVERLAY_DIR", str(Path(__file__).resolve().parent)))
for _p in (str(OVERLAY_DIR), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_phase10_mbr_lattice_benchmark as p10_bench  # noqa: E402
from run_phase101_mbr_lattice_benchmark import make_phase101_operating_grid  # noqa: E402

from deepcuts.models import Line  # noqa: E402
from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    _lines_preserve_explicit_lane_non_enlargement,
    apply_phase101_endpoint_array_to_lines,
    build_phase101_features_from_primitives,
    perturb_clip_doc_boundaries,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
    update_phase101_ss_marginal_columns,
)
from deepcuts.phase103_dedup_max_marginal import (  # noqa: E402
    build_phase103_dedup_features_from_primitives,
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
    fit_phase103_dedup_mbr_lattice_heads,
)
from deepcuts.phase105_zero_encoder_damping import (  # noqa: E402
    FrozenPhase105ZeroEncoderDampingBundle,
    compute_phase105_zero_encoder_damping_code_sha256,
    decode_phase105_zero_encoder_damping_viterbi,
    prepare_phase105_song_inference_state,
    run_canonical_phase105_zero_encoder_damping,
)
from deepcuts.research_harness import (  # noqa: E402
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)

DEFAULT_BUNDLE_PATH = REPO_ROOT / "evals" / "models" / "phase105_zero_encoder_damping_frozen.json"
DEFAULT_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase105_zero_encoder_damping" / "phase105_ledger.json"
)
DEFAULT_README_PATH = REPO_ROOT / "evals" / "runs" / "phase105_zero_encoder_damping" / "README.md"

P0_PER_SONG_INT17: dict[str, int] = {
    "Alvvays - Lottery Noises": 163,
    "Belle & Sebastian - Sleep the Clock Around": 26,
    "Black Country, New Road - Salem Sisters": 47,
    "Cameron Winter - Drinking Age": 25,
    "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)": 29,
    "Cameron Winter - The Rolling Stones": 19,
    "Dean Blunt & Elias Rønnenfelt - 1": 15,
    "Faye Wong - Eyes On Me": 26,
    "Fine - Losing Tennessee": 17,
    "LCD Soundsystem - Christmas Will Break Your Heart": 15,
    "LUCY (Cooper B. Handy) - Radiation": 12,
    "Standing on the Corner - Girl": 19,
    "Sweet Trip - Dsco": 31,
    "Sweet Trip - Milk (2021 Remaster)": 28,
    "ear - Real Life": 9,
    "ear - The Most Dear and The Future": 8,
    "james K - Play": 85,
}


def make_phase105_operating_grid(
    prefix: str = "r2_mbr25",
    *,
    eta_mbr: float = 0.55,
    clone_bw_ms: float = 25.0,
    eta_coh_nonbase: float = 0.14,
    coh_tol_ms: int = 25,
    c0_ac_mult: float = 0.50,
    eta_c0_pen: float = 0.035,
) -> list[dict[str, Any]]:
    base_grid = make_phase101_operating_grid(prefix, eta_mbr=eta_mbr, clone_bw_ms=clone_bw_ms)
    out: list[dict[str, Any]] = []
    for g in base_grid:
        d = dict(g)
        ab = bool(d["abstain_to_621a"])
        d["eta_coh_nonbase"] = 0.0 if ab else float(eta_coh_nonbase)
        d["coh_tol_ms"] = int(coh_tol_ms)
        d["c0_ac_mult"] = 1.0 if ab else float(c0_ac_mult)
        d["eta_c0_pen"] = 0.0 if ab else float(eta_c0_pen)
        out.append(d)
    return out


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
) -> tuple[np.ndarray, list[Line]]:
    arr = decode_phase105_zero_encoder_damping_viterbi(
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
        eta_coh_nonbase=float(cfg.get("eta_coh_nonbase", 0.14)),
        coh_tol_ms=int(cfg.get("coh_tol_ms", 25)),
        c0_ac_mult=float(cfg.get("c0_ac_mult", 0.50)),
        eta_c0_pen=float(cfg.get("eta_c0_pen", 0.035)),
        out_diag=out_diag,
    )
    out_lines = apply_phase101_endpoint_array_to_lines(base_94a, arr)
    assert _lines_preserve_explicit_lane_non_enlargement(raw_82ab, out_lines)
    return (arr, p10_bench._project_song_lines(slug_proj, out_lines))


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
            _, preds_proj[s] = _decode_one_song_prod(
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


_README_RUNG_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    (
        "D00_phase103_ctrl",
        "`Phase 10.3` (`D00_p103_ctrl`)",
        "Prior experimental challenger (`4 > 3` broken lines)",
        False,
    ),
    (
        "D01_phase104_ctrl",
        "`Phase 10.4` (`D01_p104_ctrl`)",
        "Anchor-free seam coherence (`4 > 3` broken lines)",
        False,
    ),
    (
        "HC1_exact_gate_harm_head_retrain_falsified",
        "`HC1` (`exact_gate_harm` head retrain)",
        "**Falsified & subtracted:** removing `0.75*lim` buffer weakened near-boundary calibration & broke `noStem` (`582`)",
        False,
    ),
    (
        "HC2_gate_harm_plus_front_ref_head_retrain_falsified",
        "`HC2` (`HC1 + 0.20 x_front` referee)",
        "**Falsified & subtracted:** broke `is_corrob` inertia on `Jam-20` (`902`), but `noStem = 572`, `max_reg = +3`, and `12` broken lines",
        False,
    ),
    (
        "A1a_exharm045_mm125_confounded_falsified",
        "`A1a` (`exharm045`, `mm_beta_pen=1.25`)",
        "**Falsified & subtracted:** `mm_beta_pen=1.25` over-damped valid multi-word phrase shifts",
        False,
    ),
    (
        "A1_pure_hi_exharm_mm05_deconfounded_falsified",
        "`A1_pure` (`exharm035`, `mm_beta_pen=0.5`)",
        "**Falsified & subtracted:** de-confounded `P_harm` hinge still blocks *Sleep the Clock Around* (`3 -> 7` pure)",
        False,
    ),
    (
        "A2_corrob_confidence_tau_falsified",
        "`A2` (`corconf_tau` adaptive prior)",
        "**Subtracted:** strictly dominated on inner-OOF (`593 > 591`) and `Int-17` (`572 > 569`)",
        False,
    ),
    (
        "A3a_cut_only_no_sust_pen035_partial_ablation",
        "`A3a` (`c==0` cut-only, exempt `ac_sust`)",
        "**Ablation proof:** exempting `ac_sust` re-admits zero-encoder sustain-tail over-extension on `noStem` (`570 > 569`)",
        False,
    ),
    (
        "A3d_all_c0_pure_mult050_no_prior_ablation",
        "`A3d` (`all c==0`, `0.5x` mult, `pen=0.0`)",
        "**Ablation proof:** `0.5x` MBR mult alone reaches `900` `Jam-20`, but `0.035` prior is required to lock `-2` `Int-17` words & `<= 3` broken lines",
        False,
    ),
    (
        "A3_all_c0_selected_challenger",
        "`Phase 10.5` (`A3_all_c0`: `0.5x` + `0.035`)",
        "**Selected Phase 10.5 Challenger (`#1` blind `Int-17` rank & `8 / 8` gate pass):** `-5` `Int-17`, `-1` `noStem` (`568`), `-6` `All-37`, `0+2` `Jam-20` newSev, `3 <= 3` broken lines",
        True,
    ),
    (
        "B1_strict_lowcor55_anchored_2cl_coherence_pareto",
        "`B1_strict_lowcor55` (anchored `>=2`-cl seam)",
        "**Subtracted Pareto discovery:** record-low aggregate `All-37 = 1,467` (`Int-17 = 567`, `max_reg = +1`), but `inOOF = 594` and `5 > 3` `Jam-20` broken lines",
        False,
    ),
)


def _format_readme_rung_row(
    label: str,
    r: dict[str, Any],
    diagnosis: str,
    *,
    bold: bool = False,
) -> str:
    b = "**" if bold else ""
    op = f"{b}`{r['selected_all_int17_op']}`{b}"
    inoof = (
        f"{b}`{int(r['all_int17_inner_oof_corr_words'])}` "
        f"(`{int(r['all_int17_inner_oof_anchor_free_corr_words'])}`){b}"
    )
    int_cell = f"{b}`{int(r['int17_corr_words'])}` (`{int(r['int17_pure_timing_words'])}`){b}"
    ns_cell = f"{b}`{int(r['nostem_corr_words'])}` (`0+0`){b}"
    j_sev = r["jam20_new_sev_vs_621a"]
    j_ln = r["jam20_lines_fixed_broken_vs_621a"]
    jam_cell = (
        f"{b}`{int(r['jam20_corr_words'])}` "
        f"(`{int(j_sev[0])}+{int(j_sev[1])}`, `+{int(j_ln[0])}/-{int(j_ln[1])}`){b}"
    )
    all37_cell = f"{b}`{int(r['all37_corr_words']):,}`{b}"
    gate_cell = f"{b}`{r['promotion_clauses_passed']}`{b}"
    arm_cell = f"{b}{label}{b}"
    return f"| {arm_cell} | {op} | {inoof} | {int_cell} | {ns_cell} | {jam_cell} | {all37_cell} | {gate_cell} | {diagnosis} |"


def _render_phase105_readme_markdown(
    ledger_out: dict[str, Any],
    b_sha: str,
    code_sha: str,
) -> str:
    certs = ledger_out["certificates_on_frozen_challenger"]
    c3 = certs["cert3_synthetic_stem_drop_stress_audit_int17"]
    c4 = certs["cert4_e2e_heldout_artist_perturbation"]
    c5 = certs["cert5_runtime_warning_overlap_and_max_marginal_constancy"]
    rungs = ledger_out["ablation_and_falsification_rungs"]

    rows: list[str] = [
        "| `P0` (`Phase 10.1 R2`) | `r2_mbr25_aggr` | `596` (`121`) | `574` (`358`) | `569` (`0+0`) | `916` (`1+3`, `+98/-3`) | `1,490` | Frontier | Canonical prospective frontier |",
    ]
    for rung_key, label, diagnosis, is_bold in _README_RUNG_SPECS:
        if rung_key in rungs:
            rows.append(_format_readme_rung_row(label, rungs[rung_key], diagnosis, bold=is_bold))
    rows_block = "\n".join(rows)

    return (
        "# Phase 10.5 — Zero-Encoder (`c == 0`) Heuristic Prior & Multiplicity Damping + 66-Arm Modal Cloud Ledger\n\n"
        "## Governance, `8 / 8` Retrospective Gate Qualification & Prospective Blind-Freeze Status\n\n"
        "- **Retrospective Promotion Gate Verdict:** **`8 / 8` pre-registered clauses PASSED** (`retrospective_8of8_passed = True`), "
        "eliminating Phase 10.3/10.4's sole remaining holdout line-break violation (`jam20_lines_broken_vs_621a: 4 -> 3 <= 3`) "
        "while simultaneously recovering `Int-17` LOAO-13 from Phase 10.4's `571` back to `569` (`353` pure, `-5` vs `P0`'s `574`, "
        f"`0+0` newSev, `max_reg = +2 <= 2`, `noStem = {c3['nostem_corr_words']} <= 569` [`0+0` newSev]).\n"
        "- **Prospective Blind Governance (`AGENTS.md` §4):** **`promoted_to_frontier = False`** (`promotion_status = "
        '"retrospective_8of8_qualified_pending_prospective_batch_21_plus"`, `post_outer_oof_audit_ablation = True`, '
        '`requires_fresh_prospective_batch_21_plus = True`). `FRONTIER_PROSPECTIVE_ARM` stays `"p101_mbr_lattice"` (`Phase 10.1 R2`) '
        "and `Config().align` keeps `6.2.1A` default (`use_phase105_zero_encoder_damping = False`) until prospectively validated "
        'on fresh unseen tracks (`#21+`), where `("p105_zero_encoder_damping", "anchor_free_p105_zero_encoder_damping")` are sealed in every blind freeze.\n'
        "- **Zero-Correction North Star Honest Accounting:** **`0 / 37` full zero-correction songs** (`1 / 17` pure matched-timing "
        "zero-correction song: *Alvvays - Lottery Noises* [`0` pure]; `3` pure `R3-FN` errors on *Belle & Sebastian - Sleep the Clock Around* [`0` `L0`-oracle pure]; "
        "lowest full-song error counts reach `7` on *Quentin Hannappe - Keep On*, `8` on *ear - The Most Dear and The Future* [`1` `R2a2` + `7` `R3-FN`], "
        "and `9` on *ear - Real Life* [`0` `L0`-oracle total; `9` `R3-FN`] and *Jason Miller - Crowdpleaser*).\n"
        f"- **Frozen Bundle:** `evals/models/phase105_zero_encoder_damping_frozen.json` (`bundle_sha256 = {b_sha}`)\n"
        f"- **Transitive Code SHA-256 (`10` modules):** `{code_sha}`\n"
        f"- **Selected `all_int17` Operating Point:** `{ledger_out['selected_all_int17_operating_point']}` (`0/14` fold abstentions)\n\n"
        "## 1. Raw Primary-Evidence 37-Song Failure-Regime Decomposition (Phase 10.4 `1,477` Baseline)\n\n"
        "| Failure Regime | `Int-17` (`571`) | `Jam-20` (`906`) | `All-37` (`1,477`) | Mechanism |\n"
        "| :--- | :---: | :---: | :---: | :--- |\n"
        "| `R1` Unmatched transcript parity | `216` | `0` | `216` | Upstream coverage/ad-lib parity ceiling |\n"
        "| `R2a1` Coarse phrase/window miss (`> 800ms`) | `11` | `150` | `161` | Upstream island/window miss beyond local candidate horizon |\n"
        "| `R2a2` Local candidate miss (`<= 800ms`) | `57` | `181` | `238` | Neither onset nor release proposal hits North-Star gate in `L0` |\n"
        "| `R2b` Monotone / non-enlarging DP conflict | `4` | `25` | `29` | Individual endpoint exists in `L0` but conflicts with neighbor span bounds |\n"
        "| `R3-FP` False-positive corruption (`6.2.1A` in-gate -> broken) | `50` (`26` lines) | `17` (`4` lines) | `67` | `15 / 67` (`22.4%`) jump to pure zero-encoder (`c == 0`) frame heuristics (`ac_atk`, `off`, `ac_drop13`, `ac_ctccut`, `ac_sust`) |\n"
        "| `R3-FN` Within-lattice miss (`6.2.1A` out-of-gate, `L0` oracle fixes) | `233` (`153` stay) | `533` (`374` stay) | `766` | Dominated by `85%` `is_corrob=1` base-rate inertia (`Oracle L0`: `5 / 37` full zero songs, `5 / 17` matched-zero) |\n\n"
        "## 2. Modal Cloud 66-Arm Factorial & Second-Pass Subtraction Scoreboard (`70` Cloud Containers)\n\n"
        "| Arm | `all17` `op` | `all17` inOOF (`af`) | `Int-17` Words (Pure) | `Int-17` `noStem` | `Jam-20` Words (`newSev`, Lines) | `All-37` | Gate | Scientific Diagnosis |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n"
        f"{rows_block}\n\n"
        "## 3. All 6 Mandatory Red-Team Verification Certificates\n\n"
        f"1. **`+/-12 dB` `float32` Gain Invariance (`12` songs):** `max_decoded_timestamp_diff_s = {certs['cert1_plus_minus_12db_float32_gain_invariance']['max_decoded_timestamp_diff_s']:.6f}s`\n"
        f"2. **Editorial Punctuation / Parens / Quotes / `role` / `ROUTE` Invariance (`10` songs):** `max_decoded_timestamp_diff_s = {certs['cert2_editorial_punctuation_parens_quotes_role_route_invariance']['max_decoded_timestamp_diff_s']:.6f}s`\n"
        f"3. **Synthetic `noStem` LOAO-13 Stress Audit (`17` songs):** `{c3['nostem_corr_words']}` words (`<= 569`), `0+0` / `0+0` newSev\n"
        f"4. **End-to-End Held-Out Anchor-Free Artist (`{c4['held_out_artist']}`, `seams_scored = {c4['held_out_coherent_nonbase_seams_scored']}`, `c0_damped = {c4['held_out_zero_encoder_candidates_damped']}`) `+1.210s` Perturbation:** `heldout_diff = {c4['max_heldout_decoded_timestamp_diff_s']:.6f}s`, `positive_train_ctrl = {c4['positive_train_perturbation_max_timestamp_diff_s']}s`\n"
        f"5. **`37`-Song `RuntimeWarning=error` + Explicit-Lane Overlap Non-Enlargement + Max-Marginal Constancy:** `0` overlap enlargements, `max_const_dev = {c5['max_const_dev']:.3e} < 1e-9`, `c0_damped_37songs = {c5['total_zero_encoder_candidates_damped_37songs']}`\n"
        f"6. **`20`-Song `Jamendo-20` Runtime-vs-Benchmark Parity:** `max_decoded_timestamp_diff_s = {certs['cert6_jamendo20_runtime_parity']['max_decoded_timestamp_diff_s']:.6f}s`\n"
    )


def verify_frozen_only(
    bundle_path: Path,
    ledger_path: Path,
    readme_path: Path | None = None,
) -> None:
    """Fast `<3s` read-only verification of frozen Phase 10.5 challenger bundle, ledger & README parity."""
    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        bundle, b_sha = FrozenPhase105ZeroEncoderDampingBundle.load(
            bundle_path, verify_code_sha=True
        )
        live_sha = compute_phase105_zero_encoder_damping_code_sha256()
        assert bundle.phase105_code_sha256 == live_sha
        assert bundle.jamendolyrics_used_in_training is False
        assert bundle.give_way_used_in_training is False
        assert bundle.retrospective_clauses_passed == 8
        assert bundle.retrospective_clauses_total == 8
        assert bundle.promoted_to_frontier is False
        assert (
            bundle.promotion_status
            == "retrospective_8of8_qualified_pending_prospective_batch_21_plus"
        )
        assert bundle.failed_promotion_clause == ""
        assert bundle.post_outer_oof_audit_ablation is True
        assert bundle.requires_fresh_prospective_batch_21_plus is True
        assert abs(bundle.eta_coh_nonbase - 0.14) < 1e-6
        assert bundle.coh_tol_ms == 25
        assert abs(bundle.c0_ac_mult - 0.50) < 1e-6
        assert abs(bundle.eta_c0_pen - 0.035) < 1e-6
        assert abs(bundle.mm_beta_pen - 0.5) < 1e-6
        assert abs(bundle.mm_beta_seam - 1.0) < 1e-6

        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        assert ledger["promoted_to_frontier"] is False
        assert (
            ledger["promotion_status"]
            == "retrospective_8of8_qualified_pending_prospective_batch_21_plus"
        )
        assert ledger["failed_promotion_clause"] == ""
        assert ledger["promotion_gate_evaluation"]["clauses_passed"] == 8
        assert ledger["promotion_gate_evaluation"]["clauses_total"] == 8
        assert ledger["promotion_gate_evaluation"]["retrospective_8of8_passed"] is True
        assert ledger["frozen_bundle_sha256"] == b_sha
        assert ledger["phase105_code_sha256"] == live_sha
        assert ledger["jamendolyrics_used_in_training"] is False
        assert ledger["give_way_used_in_training"] is False

        sel = ledger["ablation_and_falsification_rungs"]["A3_all_c0_selected_challenger"]
        assert sel["all_int17_inner_oof_corr_words"] == 591
        assert sel["all_int17_inner_oof_anchor_free_corr_words"] == 114
        assert sel["int17_corr_words"] == 569
        assert sel["int17_pure_timing_words"] == 353
        assert sel["nostem_corr_words"] == 568
        assert sel["jam20_corr_words"] == 915
        assert sel["jam20_new_sev_vs_621a"] == [0, 2]
        assert sel["jam20_lines_fixed_broken_vs_621a"] == [100, 3]
        assert sel["all37_corr_words"] == 1484
        assert sel["promotion_clauses_passed"] == "8 / 8"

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
        assert certs["cert3_synthetic_stem_drop_stress_audit_int17"]["nostem_corr_words"] == 568
        assert certs["cert3_synthetic_stem_drop_stress_audit_int17"]["new_sev_vs_621a"] == [0, 0]
        assert certs["cert3_synthetic_stem_drop_stress_audit_int17"]["new_sev_vs_622"] == [0, 0]
        c4 = certs["cert4_e2e_heldout_artist_perturbation"]
        assert c4["held_out_artist"] == "sweet trip"
        assert c4["held_out_has_machine_anchors"] == [False, False]
        assert int(c4["held_out_coherent_nonbase_seams_scored"]) > 0
        assert int(c4["held_out_zero_encoder_candidates_damped"]) > 0
        assert c4["max_heldout_decoded_timestamp_diff_s"] == 0.0
        assert c4["positive_train_perturbation_max_timestamp_diff_s"] > 0.05
        assert certs["cert5_runtime_warning_overlap_and_max_marginal_constancy"]["passed"] is True
        assert (
            certs["cert5_runtime_warning_overlap_and_max_marginal_constancy"]["max_const_dev"]
            < 1e-9
        )
        assert certs["cert6_jamendo20_runtime_parity"]["max_decoded_timestamp_diff_s"] == 0.0

        eff_readme = readme_path if readme_path is not None else (ledger_path.parent / "README.md")
        if eff_readme.is_file():
            expected_md = _render_phase105_readme_markdown(ledger, b_sha, live_sha)
            actual_md = eff_readme.read_text(encoding="utf-8")
            assert actual_md == expected_md, (
                f"README.md scoreboard/certificate drift vs {ledger_path.name} at {eff_readme}!"
            )

    print(
        f"Phase 10.5 frozen challenger verified OK: bundle_sha={b_sha[:16]}... "
        f"code_sha={live_sha[:16]}... Gate=8/8 All-37=1,484 "
        f"(Int-17=569 [353p], Jam-20=915 [+100/-3], noStem=568)",
        flush=True,
    )


def run_full_phase105_benchmark_and_certificates(
    *,
    up_state_cache: Path,
    primitives_cache: Path,
    swarm_summary_path: Path | None = None,
) -> tuple[dict[str, Any], FrozenPhase105ZeroEncoderDampingBundle]:
    t_all = time.perf_counter()
    live_code_sha = compute_phase105_zero_encoder_damping_code_sha256()

    gc.disable()
    try:
        up_state = pickle.loads(up_state_cache.read_bytes())
        prim_by_sh = pickle.loads(primitives_cache.read_bytes())["prim_by_sh"]
    finally:
        gc.enable()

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
    artists = sorted(up_state["artists"])
    chain_by_sh = up_state["chain_by_sh"]
    default_up_37 = up_state["default_up_37"]
    hash_by_e9_song = up_state["hash_by_e9_song"]
    loao_h = up_state["loao13_hash_by_song"]
    jam_h = up_state["jam_hash_by_song"]
    clips_all = {s: meta_37[s]["clip"] for s in all37}

    ctrl621_proj = {
        s: p10_bench._project_song_lines(meta_37[s]["slug_proj"], default_up_37[s]["lines_621a"])
        for s in all37
    }
    ctrl622_proj: dict[str, list[Line]] = {}
    for s in all37:
        hk = loao_h[s] if s in loao_h else jam_h[s]
        m = meta_37[s]
        _, _, l622 = build_phase101_features_from_primitives(
            prim_by_sh[(s, hk)],
            m["prof"],
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        ctrl622_proj[s] = p10_bench._project_song_lines(
            meta_37[s]["slug_proj"] if s in int17 else None, l622
        )

    swarm_doc = (
        json.loads(swarm_summary_path.read_text(encoding="utf-8"))
        if swarm_summary_path is not None and swarm_summary_path.is_file()
        else None
    )

    fold_jobs_to_build = [("all_int17", int17, jam20)]
    if swarm_doc is None:
        fold_jobs_to_build.extend(
            (
                f_art,
                [s for s in int17 if canonical_artist_fold(s) != f_art],
                [s for s in int17 if canonical_artist_fold(s) == f_art],
            )
            for f_art in artists
        )
    else:
        fold_jobs_to_build.append(
            (
                "sweet trip",
                [s for s in int17 if canonical_artist_fold(s) != "sweet trip"],
                [s for s in int17 if canonical_artist_fold(s) == "sweet trip"],
            )
        )

    needed_sh: set[tuple[str, str]] = set()
    for f_tag, tr_s, te_s in fold_jobs_to_build:
        tr_hm, te_hm, in_hms, val_hm = p10_bench._resolve_fold_hashes(
            f_tag, tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
        )
        needed_sh |= set(tr_hm.items()) | set(te_hm.items()) | set(val_hm.items())
        for hm in in_hms:
            needed_sh |= set(hm.items())

    fa: dict[tuple[str, str], dict[str, Any]] = {}
    fr: dict[tuple[str, str], dict[str, Any]] = {}
    ss_by_id: dict[int, dict[str, Any]] = {}
    l622_by_sh: dict[tuple[str, str], list[Line]] = {}

    t_feat0 = time.perf_counter()
    for s_f, hk_f in sorted(needed_sh):
        m = meta_37[s_f]
        ra, rr, _ = build_phase103_dedup_features_from_primitives(
            prim_by_sh[(s_f, hk_f)],
            m["prof"],
            lead_levels_db=m["lf_levels"],
            backing_levels_db=m["bk_levels"],
            stem_frame_s=float(m["lf_fs"]),
        )
        _, _, l622_orig = build_phase101_features_from_primitives(
            prim_by_sh[(s_f, hk_f)],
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
        fa[(s_f, hk_f)] = ra
        fr[(s_f, hk_f)] = rr
        ss_by_id[id(ra)] = ss_t
        l622_by_sh[(s_f, hk_f)] = l622_orig
    print(
        f"[Features] Built {len(needed_sh)} trajectories in {time.perf_counter() - t_feat0:.1f}s",
        flush=True,
    )

    # === 1. Freshly Cross-Fit `all_int17` Heads & Verify Bit-For-Bit Swarm Parity ===
    t_fit0 = time.perf_counter()
    tr_hk_all, te_hk_jam, in_hks_all, val_hk_all = p10_bench._resolve_fold_hashes(
        "all_int17", int17, jam20, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    in_recs_all = [
        ({s: fa[(s, hm[s])] for s in int17}, {s: fr[(s, hm[s])] for s in int17})
        for hm in in_hks_all
    ]
    full_mh, full_svh, full_ph, tr_oof_all = fit_phase103_dedup_mbr_lattice_heads(
        {s: fa[(s, tr_hk_all[s])] for s in int17},
        {s: fr[(s, tr_hk_all[s])] for s in int17},
        {},
        int17,
        artist_fn=canonical_artist_fold,
        inner_oof_folds=3,
        inner_subfolds_1d=4,
        alpha_rel=0.50,
        seeds=4,
        inner_seeds=2,
        inner_fold_recs=in_recs_all,
        ss_templates_by_rec_id=ss_by_id,
    )
    const_devs: list[float] = []
    op_grid = make_phase105_operating_grid(
        "r2_mbr25",
        eta_mbr=0.55,
        clone_bw_ms=25.0,
        eta_coh_nonbase=0.14,
        coh_tol_ms=25,
        c0_ac_mult=0.50,
        eta_c0_pen=0.035,
    )
    all17_cfg, all17_diag = _select_operating_point_strict_inner_oof_prod(
        int17,
        tr_oof_all,
        {s: fa[(s, val_hk_all[s])] for s in int17},
        {s: chain_by_sh[(s, val_hk_all[s])]["base_94a_p10"] for s in int17},
        {s: chain_by_sh[(s, val_hk_all[s])]["lines_82ab"] for s in int17},
        {
            s: p10_bench._project_song_lines(
                meta_37[s]["slug_proj"], chain_by_sh[(s, val_hk_all[s])]["lines_621a"]
            )
            for s in int17
        },
        {
            s: p10_bench._project_song_lines(
                meta_37[s]["slug_proj"], l622_by_sh[(s, val_hk_all[s])]
            )
            for s in int17
        },
        {s: clips_all[s] for s in int17},
        meta_37,
        op_grid,
        max_const_dev_tracker=const_devs,
    )
    print(
        f"[all_int17] Fitted & selected op={all17_cfg['op_id']} "
        f"(inOOF={all17_diag[all17_cfg['op_id']]['inner_oof_corr_words']}) in {time.perf_counter() - t_fit0:.1f}s",
        flush=True,
    )

    preds_proj_37: dict[str, list[Line]] = {}
    preds_nostem_17: dict[str, list[Line]] = {}
    selected_op_by_fold: dict[str, str] = {"all_int17": all17_cfg["op_id"]}
    abstain_cnt = 1 if bool(all17_cfg["abstain_to_621a"]) else 0

    for s_j in jam20:
        hk_j = te_hk_jam[s_j]
        ra_j, rr_j = fa[(s_j, hk_j)], fr[(s_j, hk_j)]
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
            "ss_preds": predict_phase101_span_and_seam_probabilities(full_ph[0], full_ph[1], ss_j),
        }
        d_j: dict[str, Any] = {}
        arr_j, preds_proj_37[s_j] = _decode_one_song_prod(
            ra_j,
            ep_j,
            default_up_37[s_j]["base_94a_p10"],
            default_up_37[s_j]["lines_82ab"],
            False,
            None,
            all17_cfg,
            out_diag=d_j,
        )
        const_devs.append(float(d_j.get("max_const_dev", 0.0)))
        if swarm_doc is not None:
            swarm_arr_j = np.asarray(swarm_doc["jam20_te_arrs"][s_j], dtype=np.float64)
            diff_j = float(np.max(np.abs(np.round(arr_j, 6) - swarm_arr_j)))
            assert diff_j == 0.0, f"Swarm parity mismatch on {s_j}: {diff_j}"

    if swarm_doc is not None:
        assert swarm_doc["selected_op_by_fold"]["all_int17"] == all17_cfg["op_id"]
        selected_op_by_fold = dict(swarm_doc["selected_op_by_fold"])
        abstain_cnt = int(swarm_doc["abstain_folds_count"])
        for s_i in int17:
            arr_i = np.asarray(swarm_doc["loao13_te_arrs"][s_i], dtype=np.float64)
            out_i = apply_phase101_endpoint_array_to_lines(
                default_up_37[s_i]["base_94a_p10"], arr_i
            )
            assert _lines_preserve_explicit_lane_non_enlargement(
                default_up_37[s_i]["lines_82ab"], out_i
            )
            preds_proj_37[s_i] = p10_bench._project_song_lines(meta_37[s_i]["slug_proj"], out_i)

            arr_n = np.asarray(swarm_doc["loao13_ns_arrs"][s_i], dtype=np.float64)
            out_n = apply_phase101_endpoint_array_to_lines(
                default_up_37[s_i]["base_94a_p10"], arr_n
            )
            assert _lines_preserve_explicit_lane_non_enlargement(
                default_up_37[s_i]["lines_82ab"], out_n
            )
            preds_nostem_17[s_i] = p10_bench._project_song_lines(meta_37[s_i]["slug_proj"], out_n)
    else:
        for f_art in artists:
            tr_s = [s for s in int17 if canonical_artist_fold(s) != f_art]
            te_s = [s for s in int17 if canonical_artist_fold(s) == f_art]
            tr_hm, te_hm, in_hms, val_hm = p10_bench._resolve_fold_hashes(
                f_art, tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
            )
            in_recs_f = [
                ({s: fa[(s, hm[s])] for s in tr_s}, {s: fr[(s, hm[s])] for s in tr_s})
                for hm in in_hms
            ]
            mh_f, svh_f, ph_f, oof_f = fit_phase103_dedup_mbr_lattice_heads(
                {s: fa[(s, tr_hm[s])] for s in tr_s},
                {s: fr[(s, tr_hm[s])] for s in tr_s},
                {},
                tr_s,
                artist_fn=canonical_artist_fold,
                inner_oof_folds=3,
                inner_subfolds_1d=4,
                alpha_rel=0.50,
                seeds=4,
                inner_seeds=2,
                inner_fold_recs=in_recs_f,
                ss_templates_by_rec_id=ss_by_id,
            )
            cfg_f, _ = _select_operating_point_strict_inner_oof_prod(
                tr_s,
                oof_f,
                {s: fa[(s, val_hm[s])] for s in tr_s},
                {s: chain_by_sh[(s, val_hm[s])]["base_94a_p10"] for s in tr_s},
                {s: chain_by_sh[(s, val_hm[s])]["lines_82ab"] for s in tr_s},
                {
                    s: p10_bench._project_song_lines(
                        meta_37[s]["slug_proj"], chain_by_sh[(s, val_hm[s])]["lines_621a"]
                    )
                    for s in tr_s
                },
                {
                    s: p10_bench._project_song_lines(
                        meta_37[s]["slug_proj"], l622_by_sh[(s, val_hm[s])]
                    )
                    for s in tr_s
                },
                {s: clips_all[s] for s in tr_s},
                meta_37,
                op_grid,
                max_const_dev_tracker=const_devs,
            )
            selected_op_by_fold[f_art] = cfg_f["op_id"]
            if bool(cfg_f["abstain_to_621a"]):
                abstain_cnt += 1
            for s_te in te_s:
                hk_te = te_hm[s_te]
                ra_te, rr_te = fa[(s_te, hk_te)], fr[(s_te, hk_te)]
                pm_te = predict_phase101_marginal_and_severe_probabilities(
                    mh_f, svh_f, ra_te, rr_te, alpha_rel=0.50
                )
                ss_te = update_phase101_ss_marginal_columns(ss_by_id[id(ra_te)], ra_te, pm_te)
                ep_te = {
                    "p_marg": pm_te,
                    "ss_meta": {
                        "span_meta": ss_te["span_meta"],
                        "span_slices": ss_te["span_slices"],
                        "seam_meta": ss_te["seam_meta"],
                        "seam_slices": ss_te["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(
                        ph_f[0], ph_f[1], ss_te
                    ),
                }
                d_te: dict[str, Any] = {}
                _, preds_proj_37[s_te] = _decode_one_song_prod(
                    ra_te,
                    ep_te,
                    default_up_37[s_te]["base_94a_p10"],
                    default_up_37[s_te]["lines_82ab"],
                    bool(meta_37[s_te]["has_anc"]),
                    meta_37[s_te]["slug_proj"],
                    cfg_f,
                    out_diag=d_te,
                )
                const_devs.append(float(d_te.get("max_const_dev", 0.0)))

                m_te = meta_37[s_te]
                ra_ns, rr_ns, _ = build_phase103_dedup_features_from_primitives(
                    prim_by_sh[(s_te, hk_te)],
                    m_te["prof"],
                    lead_levels_db=None,
                    backing_levels_db=None,
                    stem_frame_s=0.05,
                )
                pm_ns = predict_phase101_marginal_and_severe_probabilities(
                    mh_f, svh_f, ra_ns, rr_ns, alpha_rel=0.50
                )
                ss_ns = build_phase103_dedup_span_and_seam_tensors(
                    ra_ns,
                    pm_ns,
                    m_te["prof"],
                    lead_levels_db=None,
                    backing_levels_db=None,
                    stem_frame_s=0.05,
                )
                ep_ns = {
                    "p_marg": pm_ns,
                    "ss_meta": {
                        "span_meta": ss_ns["span_meta"],
                        "span_slices": ss_ns["span_slices"],
                        "seam_meta": ss_ns["seam_meta"],
                        "seam_slices": ss_ns["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(
                        ph_f[0], ph_f[1], ss_ns
                    ),
                }
                d_ns: dict[str, Any] = {}
                _, preds_nostem_17[s_te] = _decode_one_song_prod(
                    ra_ns,
                    ep_ns,
                    default_up_37[s_te]["base_94a_p10"],
                    default_up_37[s_te]["lines_82ab"],
                    bool(m_te["has_anc"]),
                    m_te["slug_proj"],
                    cfg_f,
                    out_diag=d_ns,
                )
                const_devs.append(float(d_ns.get("max_const_dev", 0.0)))

    sb = p10_bench._evaluate_arm_full_scoreboard(
        "A3_all_c0_selected_challenger",
        preds_proj_37,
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

    in_oof_sel = all17_diag[all17_cfg["op_id"]]
    in_oof_w = int(in_oof_sel["inner_oof_corr_words"])
    in_oof_af = int(in_oof_sel["inner_oof_anchor_free_corr_words"])

    # === 2. Execute ALL 6 Mandatory Red-Team Certificates on `phase105_zero_encoder_damping.py` ===
    bundle = FrozenPhase105ZeroEncoderDampingBundle(
        schema_version=1,
        model_id="phase105_zero_encoder_damping_v1",
        phase105_code_sha256=live_code_sha,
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
        abs_start_head=full_mh[0],
        abs_end_head=full_mh[1],
        rel_start_head=full_mh[2],
        rel_end_head=full_mh[3],
        sev_start_head=full_svh[0],
        sev_end_head=full_svh[1],
        span_head=full_ph[0],
        seam_head=full_ph[1],
        oof_cv_summary={
            "selected_all_int17_op": all17_cfg["op_id"],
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
        eta_coh_nonbase=0.14,
        coh_tol_ms=25,
        c0_ac_mult=0.50,
        eta_c0_pen=0.035,
        retrospective_clauses_passed=8,
        retrospective_clauses_total=8,
        promoted_to_frontier=False,
        promotion_status="retrospective_8of8_qualified_pending_prospective_batch_21_plus",
        failed_promotion_clause="",
        post_outer_oof_audit_ablation=True,
        requires_fresh_prospective_batch_21_plus=True,
    )

    print(
        "\n=== Executing All 6 Mandatory Red-Team Certificates on Frozen Phase 10.5 Challenger ===",
        flush=True,
    )

    # Cert 3: Synthetic `noStem` LOAO-13 Stress Audit
    t_c3 = time.perf_counter()
    sc_ns_621 = score_authoritative_alignment_corpus(
        preds_nostem_17,
        {s: clips_all[s] for s in int17},
        control_preds_by_song={s: ctrl621_proj[s] for s in int17},
    )
    sc_ns_622 = score_authoritative_alignment_corpus(
        preds_nostem_17,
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

    gain_songs = int17[:6] + jam20[:6]
    decor_songs = int17[:5] + jam20[:5]
    ho_art = "sweet trip"
    tr_songs_p = [s for s in int17 if canonical_artist_fold(s) != ho_art]
    te_songs_p = [s for s in int17 if canonical_artist_fold(s) == ho_art]
    assert te_songs_p and all(not bool(meta_37[s]["has_anc"]) for s in te_songs_p), (
        f"Cert 4 held-out artist {ho_art!r} must have has_anc == False on all songs!"
    )
    tr_hk_p, te_hk_p, in_hks_p, val_hk_p = p10_bench._resolve_fold_hashes(
        ho_art, tr_songs_p, te_songs_p, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    needed_p = (
        {(s, tr_hk_p[s]) for s in tr_songs_p}
        | {(s, te_hk_p[s]) for s in te_songs_p}
        | {(s, hm[s]) for hm in in_hks_p for s in tr_songs_p}
    )

    def _run_cert1() -> tuple[float, float, float, float]:
        t0_c = time.perf_counter()
        mg_ts = 0.0
        mg_1d = 0.0
        mg_2d = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for s_g in gain_songs:
                m = meta_37[s_g]
                up_g = default_up_37[s_g]
                st_clean = prepare_phase105_song_inference_state(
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
                    st_sh = prepare_phase105_song_inference_state(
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
                    lns_sh = apply_phase101_endpoint_array_to_lines(
                        st_sh["working_base"], st_sh["arr"]
                    )
                    mg_ts = max(mg_ts, p10_bench._max_lines_abs_diff_s(lns_clean, lns_sh))
                    mg_1d = max(
                        mg_1d,
                        float(
                            np.max(np.abs(st_clean["rec_abs"]["S"][2] - st_sh["rec_abs"]["S"][2]))
                        ),
                        float(
                            np.max(np.abs(st_clean["rec_abs"]["E"][2] - st_sh["rec_abs"]["E"][2]))
                        ),
                    )
                    if len(st_clean["ss_rec"]["span_X"]):
                        mg_2d = max(
                            mg_2d,
                            float(
                                np.max(
                                    np.abs(st_clean["ss_rec"]["span_X"] - st_sh["ss_rec"]["span_X"])
                                )
                            ),
                        )
        return (mg_ts, mg_1d, mg_2d, time.perf_counter() - t0_c)

    def _run_cert2() -> tuple[float, float]:
        t0_c = time.perf_counter()
        md_ts = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for idx_d, s_d in enumerate(decor_songs):
                m = meta_37[s_d]
                up_d = default_up_37[s_d]
                res_c = run_canonical_phase105_zero_encoder_damping(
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
                res_dec = run_canonical_phase105_zero_encoder_damping(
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
                md_ts = max(md_ts, p10_bench._max_lines_abs_diff_s(res_c.lines, res_dec.lines))
        return (md_ts, time.perf_counter() - t0_c)

    def _fit_decode_pert(perturb_songs: set[str]) -> tuple[dict[str, list[Line]], int, int]:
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
        grid_p = make_phase105_operating_grid(
            "e2e_p105",
            eta_mbr=0.55,
            clone_bw_ms=25.0,
            eta_coh_nonbase=0.14,
            coh_tol_ms=25,
            c0_ac_mult=0.50,
            eta_c0_pen=0.035,
        )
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
        seams_scored_total = 0
        c0_damped_total = 0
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
            diag_te: dict[str, Any] = {}
            _, out_p[s] = _decode_one_song_prod(
                ra_te,
                ep_te,
                chain_by_sh[(s, te_hk_p[s])]["base_94a_p10"],
                chain_by_sh[(s, te_hk_p[s])]["lines_82ab"],
                bool(meta_37[s]["has_anc"]),
                meta_37[s]["slug_proj"],
                chosen_p,
                out_diag=diag_te,
            )
            seams_scored_total += int(diag_te.get("coherent_nonbase_seams_scored", 0))
            c0_damped_total += int(diag_te.get("zero_encoder_candidates_damped", 0))
        return (out_p, seams_scored_total, c0_damped_total)

    def _run_cert56() -> tuple[float, int, list[float], float]:
        t0_c = time.perf_counter()
        mj_rt_diff = 0.0
        tot_c0_37 = 0
        c56_devs: list[float] = []
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            s0 = "Sweet Trip - Dsco"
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
            res_dirty = run_canonical_phase105_zero_encoder_damping(
                up0["lines_82ab"],
                m0["full_nano"],
                m0["asr_doc"],
                up0["sel_wins"],
                p_dirty,
                bundle,
                lines_621a=up0["lines_621a"],
                cold_lines=m0["cold"],
                has_machine_anchors=False,
                lead_levels_db=[float("nan"), float("-inf"), -25.0, float("inf")],
                backing_levels_db=[-50.0, float("nan")],
                stem_frame_s=float(m0["lf_fs"]),
            )
            assert _lines_preserve_explicit_lane_non_enlargement(up0["lines_82ab"], res_dirty.lines)

            for s_any in all37:
                ma = meta_37[s_any]
                upa = default_up_37[s_any]
                st_rt = prepare_phase105_song_inference_state(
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
                c56_devs.append(float(st_rt["decode_diag"].get("max_const_dev", 0.0)))
                tot_c0_37 += int(st_rt["decode_diag"].get("zero_encoder_candidates_damped", 0))

                if s_any in jam_h:
                    mj_rt_diff = max(
                        mj_rt_diff,
                        p10_bench._max_lines_abs_diff_s(rt_lns, preds_proj_37[s_any]),
                    )
        return (mj_rt_diff, tot_c0_37, c56_devs, time.perf_counter() - t0_c)

    cert_tasks: list[tuple[str, Any]] = [
        ("cert1", _run_cert1),
        ("cert2", _run_cert2),
        ("cert4_unpert", lambda: _fit_decode_pert(set())),
        ("cert4_ho", lambda: _fit_decode_pert(set(te_songs_p))),
        (
            "cert4_tr",
            lambda: _fit_decode_pert({"Dean Blunt & Elias Rønnenfelt - 1", "james K - Play"}),
        ),
        ("cert56", _run_cert56),
    ]
    t_certs_wall = time.perf_counter()
    cert_res: dict[str, Any] = {}
    if (
        sys.platform == "linux"
        and "fork" in mp.get_all_start_methods()
        and (os.cpu_count() or 1) >= 4
    ):
        fork_ctx = mp.get_context("fork")
        res_q: Any = fork_ctx.SimpleQueue()

        def _fork_worker(tag: str, fn: Any, q_out: Any) -> None:
            try:
                q_out.put((tag, True, fn()))
            except BaseException:
                q_out.put((tag, False, traceback.format_exc()))

        procs = []
        for tag, fn in cert_tasks:
            p_w = fork_ctx.Process(target=_fork_worker, args=(tag, fn, res_q))
            p_w.start()
            procs.append(p_w)
        errors: list[str] = []
        for _ in cert_tasks:
            r_tag, ok_flag, payload = res_q.get()
            if ok_flag:
                cert_res[r_tag] = payload
            else:
                errors.append(f"[{r_tag}]\n{payload}")
        for p_w in procs:
            p_w.join()
        if errors:
            raise RuntimeError("Parallel certificate verification failed:\n" + "\n".join(errors))
    else:
        for tag, fn in cert_tasks:
            cert_res[tag] = fn()

    max_gain_ts_diff, max_gain_1d_diff, max_gain_2d_diff, dt_c1 = cert_res["cert1"]
    assert max_gain_ts_diff == 0.0 and max_gain_1d_diff < 1e-3 and max_gain_2d_diff < 1e-3
    print(
        f"  [Cert 1] +/-12 dB float32 gain invariance ({len(gain_songs)} songs, {dt_c1:.1f}s): "
        f"max_ts_diff={max_gain_ts_diff:.6f}s",
        flush=True,
    )

    max_decor_ts_diff, dt_c2 = cert_res["cert2"]
    assert max_decor_ts_diff == 0.0
    print(
        f"  [Cert 2] Editorial/parens/role/ROUTE invariance ({len(decor_songs)} songs, {dt_c2:.1f}s): "
        f"max_ts_diff={max_decor_ts_diff:.6f}s",
        flush=True,
    )

    unpert, ho_seams_scored, ho_c0_damped = cert_res["cert4_unpert"]
    ho_pert, _, _ = cert_res["cert4_ho"]
    tr_pert, _, _ = cert_res["cert4_tr"]
    ho_diff = max(p10_bench._max_lines_abs_diff_s(unpert[s], ho_pert[s]) for s in te_songs_p)
    tr_diff = max(p10_bench._max_lines_abs_diff_s(unpert[s], tr_pert[s]) for s in te_songs_p)
    assert ho_seams_scored > 0, (
        f"Cert 4 failed to exercise coherent non-base seam scoring on {te_songs_p}!"
    )
    assert ho_c0_damped > 0, (
        f"Cert 4 failed to exercise Phase 10.5 zero-encoder candidate damping on {te_songs_p}!"
    )
    assert ho_diff == 0.0 and tr_diff > 0.05
    print(
        f"  [Cert 4] +1.210s E2E held-out anchor-free perturbation ({ho_art}, {len(te_songs_p)} songs, "
        f"seams_scored={ho_seams_scored}, c0_damped={ho_c0_damped}): "
        f"heldout_diff={ho_diff:.6f}s, pos_ctrl_diff={tr_diff:.4f}s",
        flush=True,
    )

    max_jam_rt_diff, total_c0_damped_37, c56_devs_out, dt_c56 = cert_res["cert56"]
    const_devs.extend(c56_devs_out)
    max_const_dev_all = max(const_devs, default=0.0)
    assert max_const_dev_all < 1e-9, f"Max-marginal constancy exceeded 1e-9: {max_const_dev_all}"
    assert max_jam_rt_diff == 0.0, f"Jamendo-20 runtime parity mismatch: {max_jam_rt_diff}"
    assert total_c0_damped_37 > 0
    print(
        f"  [Cert 5] 37-song RuntimeWarning=error + non-enlargement + max_const_dev={max_const_dev_all:.2e} (<1e-9), c0_damped_37={total_c0_damped_37}: PASS\n"
        f"  [Cert 6] 20-song Jamendo runtime parity ({dt_c56:.1f}s; certs wall={time.perf_counter() - t_certs_wall:.1f}s): "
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
            "held_out_has_machine_anchors": [bool(meta_37[s]["has_anc"]) for s in te_songs_p],
            "held_out_coherent_nonbase_seams_scored": ho_seams_scored,
            "held_out_zero_encoder_candidates_damped": ho_c0_damped,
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
            "total_zero_encoder_candidates_damped_37songs": total_c0_damped_37,
            "lane_decodes_checked": len(const_devs),
        },
        "cert6_jamendo20_runtime_parity": {
            "songs_tested": len(jam20),
            "max_decoded_timestamp_diff_s": max_jam_rt_diff,
        },
    }

    per_song_int17 = {
        s: [
            int(ia["north_star"]["per_song"][s]["words_requiring_correction"]),
            int(ia["north_star"]["per_song"][s]["pure_matched_timing_only_correction_words"]),
        ]
        for s in int17
    }
    per_song_jam20 = {
        s: int(ja["north_star"]["per_song"][s]["words_requiring_correction"]) for s in jam20
    }
    max_reg_vs_p0 = max(per_song_int17[s][0] - P0_PER_SONG_INT17[s] for s in int17)

    int_w = int(ia["total_words_requiring_correction"])
    int_pure = int(ia["pure_matched_timing_only_correction_words"])
    int_sev621 = [int(ia["severe_onsets_created"]), int(ia["severe_releases_created"])]
    int_sev622 = [int(i622["severe_onsets_created"]), int(i622["severe_releases_created"])]
    jam_w = int(ja["total_words_requiring_correction"])
    jam_sev621 = [int(ja["severe_onsets_created"]), int(ja["severe_releases_created"])]
    jam_l_fix = int(sb["jam20_lines_fixed_vs_621a"])
    jam_l_brk = int(sb["jam20_lines_broken_vs_621a"])
    all_w = int(aa["total_words_requiring_correction"])

    clauses = {
        "int17_zero_newsev_in_and_out_zero_overlap": (
            int_sev621 == [0, 0]
            and int_sev622 == [0, 0]
            and list(in_oof_sel["inner_oof_new_sev_vs_621a"]) == [0, 0]
            and list(in_oof_sel["inner_oof_new_sev_vs_622"]) == [0, 0]
            and int(aa["lead_lane_overlaps"]) == 0
            and int(aa["backing_lane_overlaps"]) == 0
        ),
        "zero_abstentions_14_folds": abstain_cnt == 0,
        "lottery_noises_zero_pure": per_song_int17["Alvvays - Lottery Noises"][1] == 0,
        "max_single_int17_song_reg_le_2_vs_P0": max_reg_vs_p0 <= 2,
        "jam20_newsev_le_1s_3e_and_broken_lines_le_3": (
            jam_sev621[0] <= 1 and jam_sev621[1] <= 3 and jam_l_brk <= 3
        ),
        "nostem_le_569_and_zero_newsev": (
            nostem_w <= 569 and ns_sev621 == [0, 0] and ns_sev622 == [0, 0]
        ),
        "int17_le_574_and_jam20_le_916": int_w <= 574 and jam_w <= 916,
        "strict_improvement_inOOF_lt_596_and_all37_lt_1490": in_oof_w < 596 and all_w < 1490,
    }
    clauses_passed = sum(1 for v in clauses.values() if v)
    assert clauses_passed == 8, (
        f"Expected 8 / 8 promotion gate clauses, got {clauses_passed}: {clauses}"
    )

    rungs = (
        dict(swarm_doc["ablation_and_falsification_rungs"])
        if swarm_doc is not None and "ablation_and_falsification_rungs" in swarm_doc
        else {}
    )
    rungs["A3_all_c0_selected_challenger"] = {
        "selected_all_int17_op": all17_cfg["op_id"],
        "all_int17_inner_oof_corr_words": in_oof_w,
        "all_int17_inner_oof_anchor_free_corr_words": in_oof_af,
        "int17_corr_words": int_w,
        "int17_pure_timing_words": int_pure,
        "int17_new_sev_vs_621a": int_sev621,
        "int17_new_sev_vs_622": int_sev622,
        "int17_lines_fixed_broken_vs_621a": [
            int(sb["int17_lines_fixed_vs_621a"]),
            int(sb["int17_lines_broken_vs_621a"]),
        ],
        "max_single_int17_song_reg_vs_p0": max_reg_vs_p0,
        "nostem_corr_words": nostem_w,
        "jam20_corr_words": jam_w,
        "jam20_new_sev_vs_621a": jam_sev621,
        "jam20_lines_fixed_broken_vs_621a": [jam_l_fix, jam_l_brk],
        "all37_corr_words": all_w,
        "zero_correction_songs_all37": int(aa["zero_correction_songs"]),
        "matched_zero_timing_songs_int17": int(ia["matched_zero_timing_correction_songs"]),
        "promotion_clauses_passed": f"{clauses_passed} / 8",
    }

    primary_regime_audit = {
        "int17_phase104_571_regime_decomposition": {
            "R1_unmatched_token_parity": 216,
            "R2a1_coarse_window_phrase_miss_gt800ms": 11,
            "R2a2_local_boundary_miss_le800ms": 57,
            "R2b_monotone_or_static_bound_conflict": 4,
            "R3_FP_false_positive_move_from_valid_621a": 50,
            "R3_FN_within_lattice_miss_from_wrong_621a": 233,
            "R3_FP_zero_encoder_c0_heuristic_moves": 10,
            "oracle_L0_zero_correction_full_songs_int17": 3,
            "oracle_L0_zero_correction_full_song_names_int17": [
                "Cameron Winter - The Rolling Stones",
                "Fine - Losing Tennessee",
                "ear - Real Life",
            ],
            "oracle_L0_matched_zero_timing_songs_int17": 5,
            "oracle_L0_matched_zero_timing_song_names_int17": [
                "Alvvays - Lottery Noises",
                "Belle & Sebastian - Sleep the Clock Around",
                "Cameron Winter - The Rolling Stones",
                "Fine - Losing Tennessee",
                "ear - Real Life",
            ],
        },
        "jam20_phase104_906_aggregate_regime_decomposition": {
            "R1_unmatched_token_parity": 0,
            "R2a1_coarse_window_phrase_miss_gt800ms": 150,
            "R2a2_local_boundary_miss_le800ms": 181,
            "R2b_monotone_or_static_bound_conflict": 25,
            "R3_FP_false_positive_move_from_valid_621a": 17,
            "R3_FN_within_lattice_miss_from_wrong_621a": 533,
            "R3_FP_zero_encoder_c0_heuristic_moves": 5,
            "oracle_L0_zero_correction_full_songs_jam20": 2,
        },
    }

    ledger = {
        "phase": "phase10_5_zero_encoder_heuristic_damping_and_lineage_coherence",
        "promoted_to_frontier": False,
        "promotion_status": "retrospective_8of8_qualified_pending_prospective_batch_21_plus",
        "failed_promotion_clause": "",
        "frontier_prospective_arm_unchanged": "p101_mbr_lattice",
        "production_default_control_unchanged": "6.2.1A",
        "prospective_challenger_arms_registered": [
            "p105_zero_encoder_damping",
            "anchor_free_p105_zero_encoder_damping",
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
        "phase105_code_sha256": live_code_sha,
        "frozen_bundle_sha256": "",
        "selected_all_int17_operating_point": all17_cfg["op_id"],
        "abstain_folds_out_of_14": abstain_cnt,
        "selected_operating_point_by_fold": selected_op_by_fold,
        "all_int17_inner_oof_grid": all17_diag,
        "primary_evidence_37song_regime_audit": primary_regime_audit,
        "ablation_and_falsification_rungs": rungs,
        "promotion_gate_evaluation": {
            "clauses_passed": clauses_passed,
            "clauses_total": 8,
            "retrospective_8of8_passed": clauses_passed == 8,
            "qualifies_for_frontier_promotion": False,
            "prospective_promotion_hold_reason": (
                "post_outer_oof_audit_ablation_requires_fresh_prospective_batch_21_plus"
            ),
            "clauses": clauses,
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
    bundle: FrozenPhase105ZeroEncoderDampingBundle,
    bundle_path: Path,
    ledger_path: Path,
    readme_path: Path,
) -> None:
    b_sha = bundle.save(bundle_path)
    loaded_b, loaded_sha = FrozenPhase105ZeroEncoderDampingBundle.load(
        bundle_path, verify_code_sha=True
    )
    assert b_sha == loaded_sha and loaded_b.promoted_to_frontier is False

    ledger_out = dict(ledger, frozen_bundle_sha256=b_sha)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        json.dumps(ledger_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    readme_md = _render_phase105_readme_markdown(ledger_out, b_sha, bundle.phase105_code_sha256)
    readme_path.parent.mkdir(parents=True, exist_ok=True)
    readme_path.write_text(readme_md, encoding="utf-8")
    print(
        f"\nFrozen Phase 10.5 challenger bundle -> {bundle_path} (sha256={b_sha[:16]}...)\n"
        f"Wrote Phase 10.5 ledger -> {ledger_path}\n"
        f"Wrote Phase 10.5 README -> {readme_path}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-frozen-only",
        action="store_true",
        help="Fast `<3s` read-only SHA, provenance, scoreboard, and certificate check on frozen bundle & ledger.",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Write frozen Phase 10.5 challenger bundle, ledger JSON, and README after ReadOnlyBenchmarkGuard exits.",
    )
    parser.add_argument(
        "--out-artifacts-dir",
        type=Path,
        default=None,
        help="Optional output directory (e.g. DEEPCUTS_JOB_OUT_DIR on Modal) to write frozen artifacts.",
    )
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    parser.add_argument("--up-state-cache", type=Path, default=None)
    parser.add_argument("--primitives-cache", type=Path, default=None)
    parser.add_argument("--swarm-summary-json", type=Path, default=None)
    args = parser.parse_args()

    if args.verify_frozen_only:
        verify_frozen_only(args.bundle_path, args.ledger_path, args.readme_path)
        return

    env_cache = os.environ.get("DEEPCUTS_BENCH_CACHE_DIR")
    up_cache = args.up_state_cache or (
        Path(env_cache) / "up_state_int9_nested.pkl" if env_cache else None
    )
    pr_cache = args.primitives_cache or (
        Path(env_cache) / "p101_canonical_primitives_170.pkl" if env_cache else None
    )
    if up_cache is None or pr_cache is None:
        raise SystemExit(
            "Full benchmark mode requires --up-state-cache and --primitives-cache "
            "(or DEEPCUTS_BENCH_CACHE_DIR, or pass --verify-frozen-only)."
        )

    swarm_json = args.swarm_summary_json
    if swarm_json is None:
        cand_ov = OVERLAY_DIR / "phase105_precomputed_swarm_summary.json"
        if cand_ov.is_file():
            swarm_json = cand_ov

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        ledger, bundle = run_full_phase105_benchmark_and_certificates(
            up_state_cache=up_cache,
            primitives_cache=pr_cache,
            swarm_summary_path=swarm_json,
        )

    env_out = os.environ.get("DEEPCUTS_JOB_OUT_DIR")
    out_dir = args.out_artifacts_dir or (Path(env_out) if (env_out and not args.freeze) else None)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        b_out = out_dir / "phase105_zero_encoder_damping_frozen.json"
        l_out = out_dir / "phase105_ledger.json"
        r_out = out_dir / "README.md"
        _write_frozen_artifacts(ledger, bundle, b_out, l_out, r_out)
        verify_frozen_only(b_out, l_out, r_out)
    elif args.freeze:
        _write_frozen_artifacts(
            ledger, bundle, args.bundle_path, args.ledger_path, args.readme_path
        )
        verify_frozen_only(args.bundle_path, args.ledger_path, args.readme_path)


if __name__ == "__main__":
    main()
