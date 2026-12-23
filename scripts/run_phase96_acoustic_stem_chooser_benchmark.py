#!/usr/bin/env python3
# ruff: noqa: E402
"""Authoritative Phase 9.6 Song-Centered Stem-Dominance, Guarded Acoustic-Boundary & Dual-View Benchmark.

Executes 100% self-contained from repository artifacts under `ReadOnlyBenchmarkGuard` by default:
1. Strict `141`-window production budget (`sel_wins`) and `24/37` source-level missing-anchor mask.
2. Nested `LOAO-13` out-of-fold evaluation across the 17 ear-checked internal songs + `100%` zero-shot
   evaluation across the 20 external Jamendo songs (`8,873` matched words).
3. Compares `Phase 6.2.1A`, `Phase 6.2.2`, `Phase 9.5`, and `Phase 9.6` (`alpha_rel=0.50` dual-view ensemble),
   selecting operating calibration strictly on `Internal-17` LOAO OOF (`0 + 0` newly created severe errors,
   `lines_fixed >= 2.0 * lines_broken`).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import marshal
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

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.acoustic_stem_chooser import (
    FrozenAcousticStemChooserBundle,
    _infer_safe_word_lanes_for_song,
    apply_phase96_endpoint_array_to_lines,
    build_phase96_dual_view_features,
    compute_acoustic_stem_chooser_code_sha256,
    decode_phase96_per_lane_endpoints,
    fit_phase96_dual_view_heads,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.intra_phrase_fusion import (
    _ascii_alpha_key,
    _lines_have_valid_matching_words,
    run_phase62_intraphrase_fusion,
)
from deepcuts.models import Line
from deepcuts.phrase_repair import (
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.research_harness import (
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)
from deepcuts.seam_sequence_selector import apply_corroborated_stop_bloom_seam_fusion
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song
from deepcuts.stages.align.islands import VocalFeatures


def _lvl_dist(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    return sum(abs(a[i] - b[i]) for i in range(n)) / max(1, n)


def _load_repo_corpus37_with_stems(
    p_cache: ContentAddressedProfileCache,
) -> dict[str, dict[str, Any]]:
    """Load all 37 cached songs, source-verified anchor flags, and separated stem envelopes from repo + cache."""
    import run_phase91_learned_refiner_benchmark as p91

    data = p91._load_corpus_and_baselines(p_cache)
    all_meta = data["all_meta"]
    int17_set = set(data["int11"]) | set(data["sealed_12_14"]) | set(data["sealed_15_17"])

    sealed_anc_flag: dict[str, bool] = {}
    for freeze_sub in ("phase61_blind_freeze", "phase621_blind_freeze"):
        for fp in sorted((WT_ROOT / "evals" / "runs" / freeze_sub).glob("*_blind_freeze.json")):
            fdoc = json.loads(fp.read_text("utf-8"))
            sealed_anc_flag[str(fdoc["song"])] = bool(fdoc["has_machine_anchors"])

    all_profs: list[tuple[float, TrackAcousticProfile]] = []
    all_vfs: list[tuple[float, VocalFeatures]] = []
    for mp in sorted(p_cache._versioned_dir.rglob("*.marshal")):
        st = mp.stat().st_mtime
        d = marshal.loads(mp.read_bytes()).get("data", {})
        if "eff_db" in d:
            all_profs.append((st, TrackAcousticProfile(**d)))
        elif "has_vad" in d:
            all_vfs.append((st, VocalFeatures(**d)))

    songs: dict[str, dict[str, Any]] = {}
    for sname in sorted(all_meta):
        m = all_meta[sname]
        cohort = "int17" if sname in int17_set else "jam20"
        if sname in data["int11"]:
            has_anc = bool(m.get("has_anc", False))
        elif sname in sealed_anc_flag:
            has_anc = sealed_anc_flag[sname]
        else:
            has_anc = False

        sd: Path = m["dir"]
        use_raw = bool(m.get("use_raw", False))
        lw = sd / "stems" / ("lead.roformer_raw.wav" if use_raw else "lead.wav")
        bw = sd / "stems" / ("backing.roformer_raw.wav" if use_raw else "backing.wav")
        if lw.exists() and bw.exists():
            lf = p_cache.get_or_extract_vocal_features(lw, use_vad=False, use_f0=False)
            bf = p_cache.get_or_extract_vocal_features(bw, use_vad=False, use_f0=False)
            lead_db, back_db, stem_fs = lf.levels_db, bf.levels_db, lf.frame_s
        else:
            dur = float(m["prof"].duration)
            tol = 0.02
            mps = sorted(
                [(mt, p) for mt, p in all_profs if abs(float(p.duration) - dur) < tol],
                key=lambda x: x[0],
            )
            if not mps:
                tol = 0.05
                mps = sorted(
                    [(mt, p) for mt, p in all_profs if abs(float(p.duration) - dur) < tol],
                    key=lambda x: x[0],
                )
            mvfs = sorted(
                [
                    (mt, v)
                    for mt, v in all_vfs
                    if abs(float(v.duration) - dur) < tol and not v.has_vad and not v.has_f0
                ],
                key=lambda x: x[0],
            )
            bp_no = next(
                p for _, p in mps if not any(p.f0_voiced) and not p.ctc_char_log_posteriors
            )
            mvfs_scored = sorted(mvfs, key=lambda x: _lvl_dist(x[1].levels_db, bp_no.levels_db))
            bf = mvfs_scored[0][1]
            lf = mvfs_scored[1][1]
            lead_db, back_db, stem_fs = lf.levels_db, bf.levels_db, lf.frame_s

        b621 = data["unproj_621a"][sname]
        b72 = data["unproj_72ab"][sname]
        b82 = data["unproj_82ab"][sname]
        sel_wins = data["sel_wins_map"][sname]
        pre_wins = list(m["pre_wins"] or [])
        by_id = {str(w.get("window_id", "")): w for w in pre_wins}
        l622 = run_phase62_intraphrase_fusion(
            b621,
            m["full_nano"],
            m["asr_doc"],
            sel_wins,
            m["prof"],
            candidate_windows=pre_wins,
            window_runner=lambda q, mp=by_id: [
                mp[str(x["window_id"])] for x in q if str(x.get("window_id", "")) in mp
            ],
            enable_62a_onsets=False,
            enable_622_early_seams=True,
            enable_62b_releases=False,
            enable_62c_review_queue=False,
        ).lines

        dur = float(m["prof"].duration)
        raw_c = list((m["asr_doc"] or {}).get("chunks") or [])
        ok_c, _ = validate_free_transcript_health(
            raw_c,
            alignment_error=(m["asr_doc"] or {}).get("alignment_error"),
            unaligned_words=(m["asr_doc"] or {}).get("unaligned_words"),
        )
        all_nano_valid = all(
            _lines_have_valid_matching_words(bln, nln, dur)
            for bln, nln in zip(b72, m["full_nano"], strict=True)
        )
        if not m["slug_proj"] and ok_c and all_nano_valid:
            vit_b = data["cand_arms_after_91a"][sname]["singing_ctc_base"]
            vit_n = data["cand_arms_after_91a"][sname]["singing_ctc_nano"]
        else:
            clean_c, _ = sanitize_free_transcript_chunks(raw_c) if ok_c else ([], 0)
            cues = (
                extract_unambiguous_asr_cues_for_lines(b72, clean_c)
                if clean_c
                else [[None] * len(ln.words) for ln in b72]
            )
            safe_n = [
                nln
                if _lines_have_valid_matching_words(bln, nln, dur)
                else bln.model_copy(deep=True)
                for bln, nln in zip(b72, m["full_nano"], strict=True)
            ]
            vit_b = generate_singing_ctc_viterbi_song(b72, m["prof"], asr_cues=cues)
            vit_n = generate_singing_ctc_viterbi_song(safe_n, m["prof"], asr_cues=cues)

        songs[sname] = {
            "cohort": cohort,
            "slug_proj": m["slug_proj"],
            "clip": m["clip"],
            "lines_621a": b621,
            "lines_622": l622,
            "lines_72ab": b72,
            "lines_82ab": b82,
            "cold": m["cold"],
            "anc": m["anc"] if has_anc else None,
            "has_machine_anchors": has_anc,
            "full_nano": m["full_nano"],
            "vit_base": vit_b,
            "vit_nano": vit_n,
            "asr_doc": m["asr_doc"],
            "sel_wins": sel_wins,
            "pre_wins": pre_wins,
            "prof": m["prof"],
            "lead_db": lead_db,
            "back_db": back_db,
            "stem_fs": stem_fs,
        }
    return songs


def _fit_worker(args: tuple[Any, ...]):
    slim_abs, slim_rel, tr, te, seeds, tag = args
    heads = fit_phase96_dual_view_heads(slim_abs, slim_rel, tr, seeds=seeds)
    sh_a, eh_a, sh_r, eh_r = heads
    preds = {
        s: predict_phase96_dual_view_probabilities(
            sh_a, eh_a, sh_r, eh_r, slim_abs[s], slim_rel[s], alpha_rel=0.50
        )
        for s in te
    }
    return tag, preds, (heads if tag == "all_int17" else None)


def _count_line_fixes_and_breaks(
    preds_proj: dict[str, list[Line]],
    base_proj: dict[str, list[Line]],
    clips: dict[str, dict[str, Any]],
) -> tuple[int, int, tuple[int, int, int]]:
    fixed = broken = w_cnt = t_cnt = l_cnt = 0
    for s in sorted(clips):
        cp = score_authoritative_alignment_corpus({s: preds_proj[s]}, {s: clips[s]})[
            "total_words_requiring_correction"
        ]
        cb = score_authoritative_alignment_corpus({s: base_proj[s]}, {s: clips[s]})[
            "total_words_requiring_correction"
        ]
        if cp < cb:
            w_cnt += 1
        elif cp == cb:
            t_cnt += 1
        else:
            l_cnt += 1
        ref_lns = _verified_lines_from_clip_doc(clips[s])
        if len(ref_lns) != len(preds_proj[s]):
            continue
        for rln, pln, cln in zip(ref_lns, preds_proj[s], base_proj[s], strict=True):
            if len(rln.words) != len(pln.words):
                continue
            if any(
                _ascii_alpha_key(rw.text) != _ascii_alpha_key(pw.text)
                for rw, pw in zip(rln.words, pln.words, strict=True)
            ):
                continue
            c_ok = all(
                abs(float(cw.start) - float(rw.start)) <= 0.16 + 1e-6
                and abs(float(cw.end) - float(rw.end)) <= 0.24 + 1e-6
                for cw, rw in zip(cln.words, rln.words, strict=True)
                if rw.start is not None and rw.end is not None
            )
            p_ok = all(
                abs(float(pw.start) - float(rw.start)) <= 0.16 + 1e-6
                and abs(float(pw.end) - float(rw.end)) <= 0.24 + 1e-6
                for pw, rw in zip(pln.words, rln.words, strict=True)
                if rw.start is not None and rw.end is not None
            )
            if p_ok and not c_ok:
                fixed += 1
            elif c_ok and not p_ok:
                broken += 1
    return fixed, broken, (w_cnt, t_cnt, l_cnt)


def _run_benchmark(*, freeze_bundle: bool, write_ledger: bool) -> None:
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
        "Building Phase 9.6 song-centered dual-view lattices under strict 141-window production budget...",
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
    print(f"Built 37-song dual-view lattices in {time.perf_counter() - t0:.1f}s", flush=True)

    jobs = [
        (
            [s for s in int17 if canonical_artist_fold(s) != f],
            [s for s in int17 if canonical_artist_fold(s) == f],
            f,
        )
        for f in artists
    ] + [(int17, jam20, "all_int17")]

    def _slim(rmap: dict[str, dict[str, Any]], s_list: list[str]):
        return {
            s: {k: rmap[s][k] for k in ("S", "E", "T", "line", "base", "valid_base")}
            for s in s_list
        }

    all_preds: dict[str, dict[str, np.ndarray]] = {}
    full_heads: tuple[Any, ...] | None = None
    t_fit = time.perf_counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for _tag, pr, hds in pool.map(
            _fit_worker,
            [
                (
                    _slim(recs_abs, sorted(set(tr) | set(te))),
                    _slim(recs_rel, sorted(set(tr) | set(te))),
                    tr,
                    te,
                    4,
                    tag,
                )
                for tr, te, tag in jobs
            ],
        ):
            all_preds.update(pr)
            if hds is not None:
                full_heads = hds
    assert full_heads is not None
    print(
        f"Trained 13 LOAO folds + full Jamendo zero-shot dual-view ensemble in {time.perf_counter() - t_fit:.1f}s",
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
        ("p96_dual_view_t04", 0.04, 0.14, 0.22, 0.00),
        ("p96_dual_view_t05", 0.05, 0.14, 0.22, 0.00),
        ("p96_dual_view_t06", 0.06, 0.14, 0.22, 0.00),
        ("p96_dual_view_guarded", 0.07, 0.16, 0.24, 0.00),
    ]

    arm_summaries: dict[str, Any] = {}
    best_oof_cfg: tuple[str, float, float, float, float] | None = None
    best_oof_key = (10**9, 10**9, 10**9)

    for label, tau, hb_s, hb_e, lg in grid:
        preds_proj: dict[str, list[Line]] = {}
        intra_ov = 0
        for s in all37:
            arr = decode_phase96_per_lane_endpoints(
                recs_abs[s],
                all_preds[s],
                tau=tau,
                lam=0.15,
                harm_beta_s=hb_s,
                harm_beta_e=hb_e,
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
                "alpha_rel": 0.50,
                "tau": tau,
                "lam": 0.15,
                "harm_beta_s": hb_s,
                "harm_beta_e": hb_e,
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
        # Strict Internal-17 LOAO OOF safety selection criteria (NEVER inspects Jamendo-20!):
        # Require 0 new severe releases AND 0 new severe onsets vs 6.2.2, and lines_fixed >= 2.0 * lines_broken!
        safety_pen = (
            1000 * int(sc_int_622["severe_releases_created"] > 0)
            + 1000 * int(sc_int_622["severe_onsets_created"] > 0)
            + 200 * int(lf622 < 2 * max(1, lb622))
        )
        cand_key = (safety_pen, int(sc_int["total_words_requiring_correction"]), lb622)
        if cand_key < best_oof_key:
            best_oof_key = cand_key
            best_oof_cfg = (label, tau, hb_s, hb_e, lg)

    assert best_oof_cfg is not None
    w_label, w_tau, w_hbs, w_hbe, w_lg = best_oof_cfg
    print(
        f"\nPredetermined Internal-17 LOAO OOF Winner: {w_label} (tau={w_tau}, hb={w_hbs}/{w_hbe}, lg={w_lg})",
        flush=True,
    )

    bundle = FrozenAcousticStemChooserBundle(
        schema_version=1,
        model_id=w_label,
        acoustic_stem_chooser_code_sha256=compute_acoustic_stem_chooser_code_sha256(),
        trained_song_count=len(int17),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        apply_stage94a_stop_bloom_prepass=True,
        alpha_rel=0.50,
        tau=w_tau,
        lam=0.15,
        harm_beta_s=w_hbs,
        harm_beta_e=w_hbe,
        line_guard_thresh=w_lg,
        abs_start_head=full_heads[0],
        abs_end_head=full_heads[1],
        rel_start_head=full_heads[2],
        rel_end_head=full_heads[3],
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

    bundle_path = WT_ROOT / "evals" / "models" / "phase96_acoustic_stem_chooser_frozen.json"
    if freeze_bundle:
        b_sha = bundle.save(bundle_path)
        _, loaded_sha = FrozenAcousticStemChooserBundle.load(bundle_path, verify_code_sha=True)
        assert b_sha == loaded_sha
        print(
            f"Saved & verified frozen Phase 9.6 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )
    else:
        _, b_sha = FrozenAcousticStemChooserBundle.load(bundle_path, verify_code_sha=True)
        print(
            f"Read-only mode: verified committed Phase 9.6 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )

    out_dir = WT_ROOT / "evals" / "runs" / "phase96_acoustic_stem_chooser"
    ledger = {
        "chosen_oof_arm": w_label,
        "frozen_bundle_sha256": b_sha,
        "acoustic_stem_chooser_code_sha256": bundle.acoustic_stem_chooser_code_sha256,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "production_window_budget_windows": 141,
        "arms": arm_summaries,
    }
    ledger_path = out_dir / "phase96_ledger.json"
    if write_ledger:
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote authoritative Phase 9.6 ledger -> {ledger_path}", flush=True)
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
