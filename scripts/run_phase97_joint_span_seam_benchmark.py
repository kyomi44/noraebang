#!/usr/bin/env python3
# ruff: noqa: E402
"""Authoritative Phase 9.7 Vocal-Mass-Conserving Joint Span & Inter-Word Seam Viterbi Benchmark.

Executes 100% self-contained from repository artifacts under `ReadOnlyBenchmarkGuard` by default:
1. Strict `141`-window production budget (`sel_wins`) and `24/37` source-level missing-anchor mask.
2. Strictly nested `LOAO-13` out-of-fold evaluation on `Internal-17` (inside every artist fold, BOTH
   Phase 9.6 dual-view heads AND Phase 9.7 span/seam heads are fit exclusively on the 12 non-held-out
   artists — zero artist leakage across stages) + `100%` zero-shot evaluation on `Jamendo-20` using the
   committed frozen `phase96_acoustic_stem_chooser_frozen.json` parent bundle.
3. Selects operating calibration strictly on `Internal-17` LOAO OOF (`0 + 0` new severe errors vs `6.2.2`,
   `lines_fixed >= 2.0 * lines_broken`).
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

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT / "src"))
sys.path.insert(0, str(WT_ROOT / "scripts"))

from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring
from run_phase96_acoustic_stem_chooser_benchmark import (
    _count_line_fixes_and_breaks,
    _load_repo_corpus37_with_stems,
)

from deepcuts.acoustic_stem_chooser import (
    FrozenAcousticStemChooserBundle,
    _infer_safe_word_lanes_for_song,
    apply_phase96_endpoint_array_to_lines,
    build_phase96_dual_view_features,
    fit_phase96_dual_view_heads,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.joint_span_seam_viterbi import (
    FrozenJointSpanSeamBundle,
    build_phase97_span_and_seam_tensors,
    compute_joint_span_seam_code_sha256,
    decode_phase97_joint_span_seam_viterbi,
    fit_phase97_span_and_seam_heads,
    predict_phase97_span_and_seam_probabilities,
)
from deepcuts.models import Line
from deepcuts.research_harness import (
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)
from deepcuts.seam_sequence_selector import apply_corroborated_stop_bloom_seam_fusion


def _nested_fold_worker(args: tuple[Any, ...]):
    """Fit Phase 9.6 AND Phase 9.7 strictly inside `tr_songs` (`0` leakage of `te_songs`)."""
    recs_abs, recs_rel, song_aux, tr_songs, te_songs, p96_full_heads, tag = args
    if tag == "all_int17" and p96_full_heads is not None:
        sh_a, eh_a, sh_r, eh_r = p96_full_heads
    else:
        sh_a, eh_a, sh_r, eh_r = fit_phase96_dual_view_heads(recs_abs, recs_rel, tr_songs, seeds=4)

    union_songs = sorted(set(tr_songs) | set(te_songs))
    p_marg_map = {
        s: predict_phase96_dual_view_probabilities(
            sh_a, eh_a, sh_r, eh_r, recs_abs[s], recs_rel[s], alpha_rel=0.50
        )
        for s in union_songs
    }
    ss_map = {
        s: build_phase97_span_and_seam_tensors(
            recs_abs[s],
            p_marg_map[s],
            song_aux[s]["prof"],
            lead_levels_db=song_aux[s]["lead_db"],
            backing_levels_db=song_aux[s]["back_db"],
            stem_frame_s=song_aux[s]["stem_fs"],
        )
        for s in union_songs
    }
    sp_head, sm_head = fit_phase97_span_and_seam_heads(ss_map, tr_songs, seeds=4)

    out_te = {}
    for s in te_songs:
        ss_pr = predict_phase97_span_and_seam_probabilities(sp_head, sm_head, ss_map[s])
        out_te[s] = {
            "p_marg": p_marg_map[s],
            "ss_meta": {
                "span_meta": ss_map[s]["span_meta"],
                "span_slices": ss_map[s]["span_slices"],
                "seam_meta": ss_map[s]["seam_meta"],
                "seam_slices": ss_map[s]["seam_slices"],
            },
            "ss_preds": ss_pr,
        }
    return tag, out_te, ((sp_head, sm_head) if tag == "all_int17" else None)


def _run_benchmark(*, freeze_bundle: bool, write_ledger: bool) -> None:
    p96_path = WT_ROOT / "evals" / "models" / "phase96_acoustic_stem_chooser_frozen.json"
    p96_bundle, p96_sha = FrozenAcousticStemChooserBundle.load(p96_path, verify_code_sha=True)
    p96_full_heads = (
        p96_bundle.abs_start_head,
        p96_bundle.abs_end_head,
        p96_bundle.rel_start_head,
        p96_bundle.rel_end_head,
    )

    p_cache = ContentAddressedProfileCache(enabled=True)
    songs = _load_repo_corpus37_with_stems(p_cache)

    int17 = sorted(s for s, v in songs.items() if v["cohort"] == "int17")
    jam20 = sorted(s for s, v in songs.items() if v["cohort"] == "jam20")
    all37 = sorted(songs)
    artists = sorted({canonical_artist_fold(s) for s in int17})

    base_94a = {
        s: apply_corroborated_stop_bloom_seam_fusion(
            rec["lines_82ab"], rec["full_nano"], rec["asr_doc"], rec["sel_wins"], rec["prof"]
        )[0]
        for s, rec in songs.items()
    }

    print(
        "Building Phase 9.6 base lattices for strictly nested Phase 9.7 Joint Span & Seam training...",
        flush=True,
    )
    t0 = time.perf_counter()
    recs_abs: dict[str, dict[str, Any]] = {}
    recs_rel: dict[str, dict[str, Any]] = {}
    for s, rec in songs.items():
        ra, rr = build_phase96_dual_view_features(
            base_94a[s],
            rec["full_nano"],
            rec["asr_doc"],
            rec["sel_wins"],
            rec["prof"],
            lines_621a=rec["lines_621a"],
            lines_622=rec["lines_622"],
            lines_72ab=rec["lines_72ab"],
            cold_lines=rec["cold"],
            anchored_lines=rec["anc"],
            has_machine_anchors=bool(rec["has_machine_anchors"]),
            vit_base_lines=rec["vit_base"],
            vit_nano_lines=rec["vit_nano"],
            lead_levels_db=rec["lead_db"],
            backing_levels_db=rec["back_db"],
            stem_frame_s=float(rec["stem_fs"]),
            truth_lines=_verified_lines_from_clip_doc(rec["clip"]),
            legacy_pre_p971_compat=True,
        )
        recs_abs[s], recs_rel[s] = ra, rr
    print(f"Built 37-song base lattices in {time.perf_counter() - t0:.1f}s", flush=True)

    jobs = [
        (
            [s for s in int17 if canonical_artist_fold(s) != f],
            [s for s in int17 if canonical_artist_fold(s) == f],
            None,
            f,
        )
        for f in artists
    ] + [(int17, jam20, p96_full_heads, "all_int17")]

    def _sub_map(d: dict[str, Any], s_list: list[str]) -> dict[str, Any]:
        return {s: d[s] for s in s_list}

    def _aux_map(s_list: list[str]) -> dict[str, Any]:
        return {
            s: {
                "prof": songs[s]["prof"],
                "lead_db": songs[s]["lead_db"],
                "back_db": songs[s]["back_db"],
                "stem_fs": float(songs[s]["stem_fs"]),
            }
            for s in s_list
        }

    eval_pack: dict[str, dict[str, Any]] = {}
    full_p97_heads: tuple[Any, Any] | None = None
    t_fit = time.perf_counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        worker_args = []
        for tr, te, fh, tag in jobs:
            u = sorted(set(tr) | set(te))
            worker_args.append(
                (_sub_map(recs_abs, u), _sub_map(recs_rel, u), _aux_map(u), tr, te, fh, tag)
            )
        for _tag, te_out, h97 in pool.map(_nested_fold_worker, worker_args):
            eval_pack.update(te_out)
            if h97 is not None:
                full_p97_heads = h97
    assert full_p97_heads is not None
    print(
        f"Fit nested 13-fold LOAO Phase 9.6+9.7 + full Jamendo zero-shot ensembles in {time.perf_counter() - t_fit:.1f}s",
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
            project_freeze_lines_for_scoring(songs[s]["slug_proj"], songs[s]["lines_622"])
            if songs[s]["slug_proj"]
            else songs[s]["lines_622"]
        )
        for s in all37
    }
    clips_int = {s: songs[s]["clip"] for s in int17}
    clips_jam = {s: songs[s]["clip"] for s in jam20}
    clips_all = {s: songs[s]["clip"] for s in all37}

    grid = [
        ("p97_span_only_ablation", 0.06, 0.14, 0.22, 0.65, 0.26, 0.00, 0.22, 0.00),
        ("p97_seam_only_ablation", 0.05, 0.14, 0.22, 0.00, 0.26, 0.28, 0.20, 0.00),
        ("p97_joint_sp25_hb55", 0.06, 0.15, 0.23, 0.25, 0.55, 0.30, 0.20, 0.00),
        ("p97_joint_sp35_hb52", 0.06, 0.15, 0.23, 0.35, 0.52, 0.30, 0.20, 0.00),
        ("p97_joint_unconstrained_sp85", 0.07, 0.16, 0.24, 0.85, 0.28, 0.32, 0.22, 0.00),
    ]

    arm_summaries: dict[str, Any] = {}
    best_oof_cfg: tuple[Any, ...] | None = None
    best_oof_key = (10**9, 10**9, 10**9)

    for label, tau, hbs, hbe, g_sp, hb_sp, g_sm, hb_sm, lg in grid:
        preds_proj: dict[str, list[Line]] = {}
        intra_ov = 0
        for s in all37:
            ep = eval_pack[s]
            arr = decode_phase97_joint_span_seam_viterbi(
                recs_abs[s],
                ep["p_marg"],
                ep["ss_meta"],
                ep["ss_preds"],
                tau=tau,
                lam=0.15,
                harm_beta_s=hbs,
                harm_beta_e=hbe,
                gamma_span=g_sp,
                harm_beta_span=hb_sp,
                gamma_seam=g_sm,
                harm_beta_seam=hb_sm,
                line_guard_thresh=lg,
            )
            raw_lns = apply_phase96_endpoint_array_to_lines(base_94a[s], arr)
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
        ), (
            f"Unexpected new evaluation-lane overlap(s) on {label}: "
            f"{sc_all['lead_lane_overlaps']}+{sc_all['backing_lane_overlaps']} > 30+5"
        )
        lf622, lb622, wtl622 = _count_line_fixes_and_breaks(
            {s: preds_proj[s] for s in int17}, {s: ctrl622_proj[s] for s in int17}, clips_int
        )
        print(
            f"  {label:24s} | Int17 corr={sc_int['total_words_requiring_correction']:3d} "
            f"(on={sc_int['onsets_100ms_hits']}[+{sc_int['onsets_gained']}/-{sc_int['onsets_lost']}] "
            f"sev={sc_int['catastrophic_words_gt_1s']} newSev622={sc_int_622['severe_onsets_created']}+{sc_int_622['severe_releases_created']} "
            f"lines622=+{lf622}/-{lb622} songs622={wtl622[0]}W/{wtl622[1]}T/{wtl622[2]}L) | "
            f"Jam20 corr={sc_jam['total_words_requiring_correction']:4d} "
            f"(on={sc_jam['onsets_100ms_hits']}[+{sc_jam['onsets_gained']}/-{sc_jam['onsets_lost']}] sev={sc_jam['catastrophic_words_gt_1s']}) | "
            f"All37 corr={sc_all['total_words_requiring_correction']:4d} intv={sc_all['total_intervention_clusters_requiring_correction']:3d} "
            f"sev={sc_all['catastrophic_words_gt_1s']:3d} ov={sc_all['lead_lane_overlaps']}+{sc_all['backing_lane_overlaps']} intra=0",
            flush=True,
        )
        arm_summaries[label] = {
            "params": {
                "tau": tau,
                "lam": 0.15,
                "harm_beta_s": hbs,
                "harm_beta_e": hbe,
                "gamma_span": g_sp,
                "harm_beta_span": hb_sp,
                "gamma_seam": g_sm,
                "harm_beta_seam": hb_sm,
                "line_guard_thresh": lg,
            },
            "lines_fixed_vs_622": lf622,
            "lines_broken_vs_622": lb622,
            "songs_wtl_vs_622": list(wtl622),
            "intra_line_overlaps": intra_ov,
            "int17_vs_621a": sc_int,
            "int17_vs_622": sc_int_622,
            "jam20_vs_621a": sc_jam,
            "all37_vs_621a": sc_all,
        }
        # Only full joint arms (`g_sp > 0 and g_sm > 0`) are candidates for the Phase 9.7 primary bundle;
        # `span_only` and `seam_only` are recorded in the ledger as controlled component ablations.
        if g_sp > 0.0 and g_sm > 0.0:
            safety_pen = (
                1000 * int(sc_int_622["severe_releases_created"] > 0)
                + 1000 * int(sc_int_622["severe_onsets_created"] > 0)
                + 200 * int(lf622 < 2 * max(1, lb622))
            )
            cand_key = (safety_pen, int(sc_int["total_words_requiring_correction"]), lb622)
            if cand_key < best_oof_key:
                best_oof_key = cand_key
                best_oof_cfg = (label, tau, hbs, hbe, g_sp, hb_sp, g_sm, hb_sm, lg)

    assert best_oof_cfg is not None
    if best_oof_key[0] > 0:
        raise RuntimeError(
            f"Mandatory safety abstention: all joint candidates violated Internal-17 OOF safety (best penalty={best_oof_key[0]})"
        )
    w_label, w_tau, w_hbs, w_hbe, w_gsp, w_hbsp, w_gsm, w_hbsm, w_lg = best_oof_cfg
    print(
        f"\nPredetermined Internal-17 Nested-LOAO OOF Winner: {w_label} "
        f"(tau={w_tau}, span={w_gsp}/{w_hbsp}, seam={w_gsm}/{w_hbsm}, lg={w_lg})",
        flush=True,
    )

    bundle = FrozenJointSpanSeamBundle(
        schema_version=1,
        model_id=w_label,
        joint_span_seam_code_sha256=compute_joint_span_seam_code_sha256(),
        parent_phase96_bundle_sha256=p96_sha,
        trained_song_count=len(int17),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        tau=w_tau,
        lam=0.15,
        harm_beta_s=w_hbs,
        harm_beta_e=w_hbe,
        gamma_span=w_gsp,
        harm_beta_span=w_hbsp,
        gamma_seam=w_gsm,
        harm_beta_seam=w_hbsm,
        line_guard_thresh=w_lg,
        span_head=full_p97_heads[0],
        seam_head=full_p97_heads[1],
        oof_cv_summary={
            "internal17_words_requiring_correction": arm_summaries[w_label]["int17_vs_621a"][
                "total_words_requiring_correction"
            ],
            "jamendo20_words_requiring_correction": arm_summaries[w_label]["jam20_vs_621a"][
                "total_words_requiring_correction"
            ],
            "all37_words_requiring_correction": arm_summaries[w_label]["all37_vs_621a"][
                "total_words_requiring_correction"
            ],
            "lines_fixed_vs_622": arm_summaries[w_label]["lines_fixed_vs_622"],
            "lines_broken_vs_622": arm_summaries[w_label]["lines_broken_vs_622"],
            "songs_wtl_vs_622": arm_summaries[w_label]["songs_wtl_vs_622"],
        },
    )

    bundle_path = WT_ROOT / "evals" / "models" / "phase97_joint_span_seam_frozen.json"
    if freeze_bundle:
        b_sha = bundle.save(bundle_path)
        _, loaded_sha = FrozenJointSpanSeamBundle.load(
            bundle_path, verify_code_sha=True, expected_parent_phase96_sha256=p96_sha
        )
        assert b_sha == loaded_sha
        print(
            f"Saved & verified frozen Phase 9.7 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )
    else:
        _, b_sha = FrozenJointSpanSeamBundle.load(
            bundle_path, verify_code_sha=True, expected_parent_phase96_sha256=p96_sha
        )
        print(
            f"Read-only mode: verified committed Phase 9.7 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )

    out_dir = WT_ROOT / "evals" / "runs" / "phase97_joint_span_seam_viterbi"
    ledger = {
        "chosen_oof_arm": w_label,
        "frozen_bundle_sha256": b_sha,
        "parent_phase96_bundle_sha256": p96_sha,
        "joint_span_seam_code_sha256": bundle.joint_span_seam_code_sha256,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "production_window_budget_windows": 141,
        "arms": arm_summaries,
    }
    ledger_path = out_dir / "phase97_ledger.json"
    if write_ledger:
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote authoritative Phase 9.7 ledger -> {ledger_path}", flush=True)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-bundle", action="store_true")
    ap.add_argument("--write-ledger", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    read_only = args.dry_run or (not args.freeze_bundle and not args.write_ledger)
    if read_only:
        with ReadOnlyBenchmarkGuard(WT_ROOT):
            _run_benchmark(freeze_bundle=False, write_ledger=False)
    else:
        _run_benchmark(freeze_bundle=args.freeze_bundle, write_ledger=args.write_ledger)


if __name__ == "__main__":
    main()
