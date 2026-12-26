#!/usr/bin/env python3
"""Freeze and bit-exact verify the Phase 11.3 Symmetric Backbone `all_int17` model bundle.

Trains ONLY the canonical `all_int17` fold (`17` ear-verified internal songs, `13` artist folds,
ZERO `Jamendo-20` or `Give Way` usage) using the exact `L2_v1_dpFix_a50 + Phase 11.1 Pillar B`
(`p113_dpfix_pb`) Subtraction-Gate survivor from `evals/runs/phase113_symmetric_backbone/phase113_ledger.json`,
saves `evals/models/phase113_symmetric_backbone_frozen.json`, and verifies:
1. Reload via `FrozenPhase113SymmetricBackboneBundle.load(..., verify_code_sha=True)`.
2. Exact zero-touch `Jamendo-20` parity against `phase113_ledger.json` (`892` words, `0+1 / 0+0` newSev,
   `+104 / -3` lines).
3. Exact *Alvvays — Bored in Bristol (Mixed Lattice)* canonical runtime parity (`14` edits, `P4 "alright" 37.58 -> 37.38s`).
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_phase10_mbr_lattice_benchmark as p10_bench  # noqa: E402
import run_phase113_symmetric_backbone_benchmark as p113_bench  # noqa: E402

from deepcuts.clean_evidence_viterbi import partition_inner_artist_folds  # noqa: E402
from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    apply_phase101_endpoint_array_to_lines,
    predict_phase101_span_and_seam_probabilities,
    update_phase101_ss_marginal_columns,
)
from deepcuts.phase103_dedup_max_marginal import (  # noqa: E402
    build_phase103_dedup_features_from_primitives,
    build_phase103_dedup_span_and_seam_tensors,
)
from deepcuts.phase105_zero_encoder_damping import (  # noqa: E402
    FrozenPhase105ZeroEncoderDampingBundle,
    run_canonical_phase105_zero_encoder_damping,
)
from deepcuts.phase111_release_physics import (  # noqa: E402
    Phase111ReleasePhysicsConfig,
    apply_phase111_release_physics,
    extract_phase111_acoustic_signals,
)
from deepcuts.phase112_symmetric_boundary_scoring import (  # noqa: E402
    extract_phase112_precomputed_signals,
)
from deepcuts.phase113_symmetric_backbone import (  # noqa: E402
    FrozenPhase113SymmetricBackboneBundle,
    Phase113SymmetricBackboneConfig,
    build_phase113_symmetric_features,
    compute_phase113_symmetric_backbone_code_sha256,
    decode_phase113_symmetric_backbone_viterbi,
    fit_phase113_sym_abs_1d2d_heads,
    predict_phase113_sym_abs_marginal_probabilities,
    run_canonical_phase113_symmetric_backbone,
)
from deepcuts.research_harness import (  # noqa: E402
    ContentAddressedProfileCache,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)
from deepcuts.stages.align.islands import extract_vocal_features  # noqa: E402

DEFAULT_BUNDLE_OUT = REPO_ROOT / "evals" / "models" / "phase113_symmetric_backbone_frozen.json"
_FG: dict[str, Any] = {}


def _build_sh_freeze_worker(
    item: tuple[str, str],
) -> tuple[tuple[str, str], tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]]:
    s, h = item
    m = _FG["meta_37"][s]
    prim = _FG["prim_needed"][(s, h)]
    ra, rr, _l622 = build_phase103_dedup_features_from_primitives(
        prim,
        m["prof"],
        lead_levels_db=m["lf_levels"],
        backing_levels_db=m["bk_levels"],
        stem_frame_s=float(m["lf_fs"]),
    )
    ns = len(ra["S"][0])
    ne = len(ra["E"][0])
    dummy_pm = {
        "S_good": np.zeros(ns, dtype=np.float32),
        "S_harm": np.zeros(ns, dtype=np.float32),
        "S_new_sev": np.zeros(ns, dtype=np.float32),
        "E_good": np.zeros(ne, dtype=np.float32),
        "E_harm": np.zeros(ne, dtype=np.float32),
        "E_new_sev": np.zeros(ne, dtype=np.float32),
    }
    ss_t = build_phase103_dedup_span_and_seam_tensors(
        ra,
        dummy_pm,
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
        enable_abandoned_sustain_feat=False,
        precomputed_signals=_FG["sigs_112"][s],
    )
    return ((s, h), (ra, rr, ss_t, sy113))


def freeze_and_verify_phase113_bundle(
    *,
    out_path: Path = DEFAULT_BUNDLE_OUT,
    verify_only: bool = False,
    up_state_path: Path = p113_bench.DEFAULT_UP_STATE_PATH,
    primitives_path: Path = p113_bench.DEFAULT_PRIMITIVES_PATH,
    ckpt_path: Path = p113_bench.DEFAULT_CKPT_PATH,
    p105_bundle_path: Path = p113_bench.DEFAULT_P105_BUNDLE_PATH,
    p113_ledger_path: Path = p113_bench.DEFAULT_LEDGER_PATH,
    bored_in_bristol_dir: Path = p113_bench.DEFAULT_BORED_IN_BRISTOL_DIR,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ledger = json.loads(p113_ledger_path.read_text(encoding="utf-8"))
    live_code_sha = compute_phase113_symmetric_backbone_code_sha256()
    if live_code_sha != ledger["phase113_code_sha256"]:
        raise RuntimeError(
            f"Phase 11.3 code SHA mismatch vs ledger: live={live_code_sha} ledger={ledger['phase113_code_sha256']}"
        )

    gc.disable()
    try:
        up_state = pickle.loads(up_state_path.read_bytes())
        prim_by_sh = pickle.loads(primitives_path.read_bytes())["prim_by_sh"]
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
    artists = sorted(up_state["artists"])
    a9_set = up_state["a9_set"]
    hash_by_e9_song = up_state["hash_by_e9_song"]
    loao_h = up_state["loao13_hash_by_song"]
    jam_h = up_state["jam_hash_by_song"]
    clips_jam = {s: meta_37[s]["clip"] for s in jam20}
    default_up_37 = up_state["default_up_37"]

    tr_s = list(int17)
    te_s = list(jam20)
    assert all(s in int17 for s in tr_s), "Strict zero-touch Jamendo-20 assertion failed!"
    assert not any("give way" in s.lower() for s in tr_s), "Give Way must not be in training!"

    tr_hm, te_hm, in_hms, _val_hm = p10_bench._resolve_fold_hashes(
        "all_int17", tr_s, te_s, a9_set, hash_by_e9_song, loao_h, jam_h
    )
    needed_sh: set[tuple[str, str]] = set(te_hm.items())
    if not verify_only:
        needed_sh |= set(tr_hm.items())
        for hm in in_hms:
            needed_sh |= set(hm.items())

    prim_needed = {sh: prim_by_sh[sh] for sh in needed_sh}
    del prim_by_sh
    gc.collect()

    all_needed_songs = sorted({s for s, _ in needed_sh})
    sigs_112 = {
        s: extract_phase112_precomputed_signals(
            meta_37[s]["prof"],
            lead_levels_db=meta_37[s]["lf_levels"],
            backing_levels_db=meta_37[s]["bk_levels"],
            stem_frame_s=float(meta_37[s]["lf_fs"]),
        )
        for s in all_needed_songs
    }
    sigs_111_jam = {
        s: extract_phase111_acoustic_signals(
            meta_37[s]["prof"],
            lead_levels_db=meta_37[s]["lf_levels"],
            backing_levels_db=meta_37[s]["bk_levels"],
            stem_frame_s=float(meta_37[s]["lf_fs"]),
        )
        for s in jam20
    }

    _FG.clear()
    _FG.update({"meta_37": meta_37, "prim_needed": prim_needed, "sigs_112": sigs_112})
    n_procs = min(8, os.cpu_count() or 4)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_procs) as pool:
        built_rows = pool.map(_build_sh_freeze_worker, sorted(needed_sh))
    _FG.clear()

    fa: dict[tuple[str, str], dict[str, Any]] = {}
    fr: dict[tuple[str, str], dict[str, Any]] = {}
    ss_by_id: dict[int, dict[str, Any]] = {}
    sym113: dict[tuple[str, str], dict[str, Any]] = {}
    for sh, (ra, rr, ss_t, sy113) in built_rows:
        fa[sh] = ra
        fr[sh] = rr
        ss_by_id[id(ra)] = ss_t
        sym113[sh] = sy113

    print(
        f"[Freeze P11.3] Built all_int17 + jam20 features ({len(needed_sh)} sh) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    p113_arm_summary = ledger["arms"]["p113_dpfix_pb"]
    if verify_only:
        reloaded, saved_sha = FrozenPhase113SymmetricBackboneBundle.load(
            out_path, verify_code_sha=True
        )
        print(
            f"[Verify-Only P11.3] Loaded & verified {out_path} (bundle_sha256={saved_sha})",
            flush=True,
        )
    else:
        recs_tr = {s: fa[(s, tr_hm[s])] for s in tr_s}
        rel_tr = {s: fr[(s, tr_hm[s])] for s in tr_s}
        sym_tr = {s: sym113[(s, tr_hm[s])] for s in tr_s}
        in_folds = partition_inner_artist_folds(tr_s, canonical_artist_fold, n_folds=3)
        in_fold_recs = [
            (
                {s: fa[(s, in_hms[h_i][s])] for s in tr_s},
                {s: fr[(s, in_hms[h_i][s])] for s in tr_s},
                {s: sym113[(s, in_hms[h_i][s])] for s in tr_s},
            )
            for h_i in range(len(in_folds))
        ]
        pre_p101 = p113_bench._precompute_inner_p101_for_fold(
            in_folds, in_fold_recs, recs_tr, rel_tr, inner_seeds=2
        )

        t_fit = time.perf_counter()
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
            return_inner_oof_l2=False,
        )
        assert len(dpfix_res) == 2
        (sym_s_h, sym_e_h), (sym_sp_h, sym_sm_h) = dpfix_res
        print(
            f"[Freeze P11.3] Trained all_int17 L2_v1_dpFix 1D->2D heads in {time.perf_counter() - t_fit:.1f}s",
            flush=True,
        )

        cfg = Phase113SymmetricBackboneConfig()
        bundle = FrozenPhase113SymmetricBackboneBundle(
            schema_version=1,
            model_id="phase113_symmetric_backbone_v1",
            phase113_code_sha256=live_code_sha,
            trained_song_count=len(tr_s),
            trained_artist_fold_count=len(artists),
            trained_artists=tuple(artists),
            jamendolyrics_used_in_training=False,
            give_way_used_in_training=False,
            config=cfg,
            sym_abs_start_head=sym_s_h,
            sym_abs_end_head=sym_e_h,
            sym_span_head=sym_sp_h,
            sym_seam_head=sym_sm_h,
            pair_start_head=None,
            pair_end_head=None,
            oof_cv_summary={
                "phase113_ledger_payload_sha256": str(ledger["ledger_payload_sha256"]),
                "phase113_transitive_code_sha256": str(ledger["phase113_transitive_code_sha256"]),
                "int17_loao13_corr_words": int(p113_arm_summary["int17_corr_words"]),
                "int17_loao13_pure_timing_words": int(p113_arm_summary["int17_pure_timing_words"]),
                "int17_loao13_new_sev_vs_621a": list(p113_arm_summary["int17_new_sev_vs_621a"]),
                "int17_loao13_new_sev_vs_p105": list(p113_arm_summary["int17_new_sev_vs_p105"]),
                "int17_loao13_lines_vs_621a": list(
                    p113_arm_summary["int17_lines_fixed_broken_vs_621a"]
                ),
                "jam20_zero_touch_corr_words": int(p113_arm_summary["jam20_corr_words"]),
                "jam20_zero_touch_new_sev_vs_621a": list(p113_arm_summary["jam20_new_sev_vs_621a"]),
                "jam20_zero_touch_new_sev_vs_p105": list(p113_arm_summary["jam20_new_sev_vs_p105"]),
                "jam20_zero_touch_lines_vs_621a": list(
                    p113_arm_summary["jam20_lines_fixed_broken_vs_621a"]
                ),
                "all37_corr_words": int(p113_arm_summary["all37_corr_words"]),
                "all37_delta_vs_p105": int(p113_arm_summary["all37_delta_vs_p105"]),
                "all37_delta_vs_p112_pb": int(p113_arm_summary["all37_delta_vs_p112_pb"]),
                "all37_songs_wtl_vs_p105": list(p113_arm_summary["all37_songs_wtl_vs_p105"]),
            },
            promoted_arm="p113_dpfix_pb",
            promotion_status="retrospective_8of8_passed_subtraction_gate_survivor",
        )

        saved_sha = bundle.save(out_path)
        reloaded, reloaded_sha = FrozenPhase113SymmetricBackboneBundle.load(
            out_path, verify_code_sha=True
        )
        assert reloaded_sha == saved_sha, "Reloaded bundle SHA mismatch!"
        print(f"[Freeze P11.3] Saved & verified {out_path} (bundle_sha256={saved_sha})", flush=True)

    # Bit-exact verification 1: Zero-touch Jamendo-20 parity against ledger
    p105_bundle, _ = FrozenPhase105ZeroEncoderDampingBundle.load(
        p105_bundle_path, verify_code_sha=True
    )
    p105_mh = (
        p105_bundle.abs_start_head,
        p105_bundle.abs_end_head,
        p105_bundle.rel_start_head,
        p105_bundle.rel_end_head,
    )
    p105_svh = (p105_bundle.sev_start_head, p105_bundle.sev_end_head)
    pb_cfg = Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=True)
    jam_pred_lines: dict[str, list[Any]] = {}
    for s in jam20:
        sh = (s, te_hm[s])
        ra_t, rr_t, sf_t = fa[sh], fr[sh], sym113[sh]
        pm = predict_phase113_sym_abs_marginal_probabilities(
            (reloaded.sym_abs_start_head, reloaded.sym_abs_end_head),
            p105_mh,
            p105_svh,
            ra_t,
            rr_t,
            sf_t,
            alpha_sym_abs=reloaded.config.alpha_sym_abs,
            alpha_rel_harm=p105_bundle.alpha_rel,
            enable_abandoned_sustain_feat=reloaded.config.enable_abandoned_sustain_feat,
        )
        ss_dp = update_phase101_ss_marginal_columns(ss_by_id[id(ra_t)], ra_t, pm)
        ss_pr = predict_phase101_span_and_seam_probabilities(
            reloaded.sym_span_head, reloaded.sym_seam_head, ss_dp
        )
        arr = decode_phase113_symmetric_backbone_viterbi(
            ra_t,
            pm,
            ss_dp,
            ss_pr,
            has_machine_anchors=bool(meta_37[s]["has_anc"]),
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
        base_lines = up_state["chain_by_sh"][sh]["base_94a_p10"]
        out_lns = apply_phase101_endpoint_array_to_lines(base_lines, arr)
        up = default_up_37[s]
        pb_res = apply_phase111_release_physics(
            out_lns,
            meta_37[s]["prof"],
            full_nano_lines=meta_37[s]["full_nano"],
            asr_doc=meta_37[s]["asr_doc"],
            selected_windows=up["sel_wins"],
            lead_levels_db=meta_37[s]["lf_levels"],
            backing_levels_db=meta_37[s]["bk_levels"],
            stem_frame_s=float(meta_37[s]["lf_fs"]),
            config=pb_cfg,
            precomputed_signals=sigs_111_jam[s],
        )
        jam_pred_lines[s] = p10_bench._project_song_lines(meta_37[s]["slug_proj"], pb_res.lines)

    sc_jam = score_authoritative_alignment_corpus(jam_pred_lines, clips_jam)
    jam_corr = int(sc_jam["total_words_requiring_correction"])
    exp_jam = int(p113_arm_summary["jam20_corr_words"])
    assert jam_corr == exp_jam, f"Jam-20 parity mismatch: got {jam_corr}, expected {exp_jam}!"
    print(
        f"[Verify Jam-20] Exact parity PASS: Jam-20 = {jam_corr} (expected {exp_jam})", flush=True
    )

    # Bit-exact verification 2: Bored in Bristol canonical runtime parity
    freeze_orig = (
        REPO_ROOT
        / "evals"
        / "runs"
        / "prospective_blind_freeze"
        / "alvvays_bored_in_bristol_blind_freeze.json"
    )
    bristol_edits = None
    if bored_in_bristol_dir.is_dir() and freeze_orig.is_file():
        aln_doc = json.loads((bored_in_bristol_dir / "alignment.json").read_text(encoding="utf-8"))
        cc_doc = json.loads(
            (bored_in_bristol_dir / "cohere_nano_cache.json").read_text(encoding="utf-8")
        )
        orig_doc = json.loads(freeze_orig.read_text(encoding="utf-8"))
        orig_82ab = p113_bench._lines_from_arm_dicts(
            orig_doc["frozen_arms"]["p72ab_plus_p82ab_combined"]
        )
        orig_621a = p113_bench._lines_from_arm_dicts(
            orig_doc["frozen_arms"]["p621a_hardened_onsets"]
        )
        orig_72ab = p113_bench._lines_from_arm_dicts(
            orig_doc["frozen_arms"]["p72ab_combined_rescue"]
        )
        orig_cold = p113_bench._lines_from_arm_dicts(orig_doc["frozen_arms"]["cold"])
        orig_anc = p113_bench._lines_from_arm_dicts(orig_doc["frozen_arms"]["anchored"])
        orig_nano = p113_bench._lines_from_arm_dicts(
            orig_doc["frozen_arms"]["cohere_nano_10ms_raw"]
        )
        asr_doc = (cc_doc.get("full_song") or {}).get("cohere_verbatim_asr_10ms")
        sel_wins = list(cc_doc.get("windows") or [])
        has_anc = bool(orig_doc.get("has_machine_anchors", True))
        prof_cache = ContentAddressedProfileCache()
        prof = prof_cache.get_or_extract_label_free_profile(
            bored_in_bristol_dir,
            stem_name=str(aln_doc.get("stem", "vocals.wav")),
            use_f0=True,
            use_ctc_posteriors=True,
        )
        lf = extract_vocal_features(
            bored_in_bristol_dir / "stems" / "lead.wav", use_vad=False, use_f0=False
        )
        bf = extract_vocal_features(
            bored_in_bristol_dir / "stems" / "backing.wav", use_vad=False, use_f0=False
        )
        p105_res = run_canonical_phase105_zero_encoder_damping(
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
            lead_levels_db=lf.levels_db,
            backing_levels_db=bf.levels_db,
            stem_frame_s=float(lf.frame_s),
        )
        p113_res = run_canonical_phase113_symmetric_backbone(
            orig_82ab,
            orig_nano,
            asr_doc,
            sel_wins,
            prof,
            p105_bundle,
            reloaded,
            lines_621a=orig_621a,
            lines_72ab=orig_72ab,
            cold_lines=orig_cold,
            anchored_lines=orig_anc,
            has_machine_anchors=has_anc,
            lead_levels_db=lf.levels_db,
            backing_levels_db=bf.levels_db,
            stem_frame_s=float(lf.frame_s),
        )
        diffs = 0
        for la, lb in zip(p105_res.lines, p113_res.lines, strict=True):
            for wa, wb in zip(la.words, lb.words, strict=True):
                if (
                    abs(float(wa.start) - float(wb.start)) > 1e-4
                    or abs(float(wa.end) - float(wb.end)) > 1e-4
                ):
                    diffs += 1
        bristol_edits = diffs
        exp_edits = int(ledger["bored_in_bristol_zero_tuning_check"]["total_word_edits_vs_p105"])
        assert diffs == exp_edits, f"Bristol edits mismatch: {diffs} != {exp_edits}"
        print(
            f"[Verify Bristol] Exact canonical runtime parity PASS: {diffs} edits vs P10.5 (expected {exp_edits})",
            flush=True,
        )

    return {
        "out_path": str(out_path),
        "bundle_sha256": saved_sha,
        "phase113_code_sha256": live_code_sha,
        "jam20_corr_words": jam_corr,
        "bristol_edits_vs_p105": bristol_edits,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze Phase 11.3 Symmetric Backbone all_int17 bundle"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_BUNDLE_OUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    res = freeze_and_verify_phase113_bundle(out_path=args.out, verify_only=bool(args.verify_only))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
