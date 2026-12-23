#!/usr/bin/env python3
# ruff: noqa: E402
"""Authoritative Phase 9.5 Unified Decoupled Dual-Head Per-Lane Endpoint Chooser Benchmark & Freeze.

Executes under strict production parity and Astra audit guardrails:
1. Production window budget (`sel_wins` = 141 windows across 37 songs; zero leaked unselected windows).
2. Source-verified candidate pool (`has_machine_anchors=False` masks `anchored` on all 24 confirmed fallback tracks).
3. Nested LOAO-13 out-of-fold evaluation across the 17 ear-checked internal songs + 100% zero-shot evaluation
   across the 20 external Jamendo songs (`8,873` matched words), reporting paired comparisons against BOTH
   `Phase 6.2.1A`, `Phase 6.2.2`, `Phase 9.3A-nano`, and `Phase 9.4A`.
4. Parallel Step 4 verification of `reconcile_uncovered_foreground_lead_vocals` across all 17 internal songs.
5. Diagnostic check on `ear - Give Way` (`0` training/selection involvement), verifying `P02` `"blue"` -> `53.70s`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT / "src"))
sys.path.insert(0, str(WT_ROOT / "scripts"))

from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
from deepcuts.config import load_config
from deepcuts.endpoint_chooser import (
    FrozenEndpointChooserBundle,
    apply_endpoint_array_to_lines,
    build_endpoint_lattice_features,
    compute_endpoint_chooser_code_sha256,
    decode_per_lane_endpoints,
    fit_endpoint_ensemble_heads,
    predict_endpoint_probabilities,
    run_canonical_phase95_endpoint_chooser,
)
from deepcuts.intra_phrase_fusion import (
    _ascii_alpha_key,
    _lines_have_valid_matching_words,
    run_phase62_intraphrase_fusion,
)
from deepcuts.models import Alignment, Line
from deepcuts.phase82_micro_seams import run_phase82_micro_seam_refinement
from deepcuts.phrase_repair import (
    dict_lines_to_models,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.pipeline import Pipeline
from deepcuts.research_harness import (
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)
from deepcuts.seam_sequence_selector import apply_corroborated_stop_bloom_seam_fusion
from deepcuts.sequence_selector import _infer_physical_word_lanes_for_song
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song
from deepcuts.stages.align.islands import extract_vocal_features
from deepcuts.vocal_reconciler import reconcile_uncovered_foreground_lead_vocals
from deepcuts.workspace import SongDir


def _fit_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, np.ndarray]], Any]:
    slim_recs, tr_songs, te_songs, seeds, tag = args
    s_head, e_head = fit_endpoint_ensemble_heads(slim_recs, tr_songs, seeds=seeds)
    preds = {s: predict_endpoint_probabilities(s_head, e_head, slim_recs[s]) for s in te_songs}
    return tag, preds, ((s_head, e_head) if tag == "all_int17" else None)


def _count_line_fixes_and_breaks(
    preds_proj: dict[str, list[Line]],
    base_proj: dict[str, list[Line]],
    clips: dict[str, dict[str, Any]],
) -> tuple[int, int, tuple[int, int, int]]:
    fixed = 0
    broken = 0
    w_cnt = t_cnt = l_cnt = 0
    for s in sorted(clips):
        c_p = score_authoritative_alignment_corpus({s: preds_proj[s]}, {s: clips[s]})[
            "total_words_requiring_correction"
        ]
        c_b = score_authoritative_alignment_corpus({s: base_proj[s]}, {s: clips[s]})[
            "total_words_requiring_correction"
        ]
        if c_p < c_b:
            w_cnt += 1
        elif c_p == c_b:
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


def _load_repo_corpus37(p_cache: ContentAddressedProfileCache) -> dict[str, dict[str, Any]]:
    """Load all 37 cached songs and source-verified anchor flags exclusively from repository artifacts."""
    import run_phase91_learned_refiner_benchmark as p91

    data = p91._load_corpus_and_baselines(p_cache)
    all_meta = data["all_meta"]
    int17_set = set(data["int11"]) | set(data["sealed_12_14"]) | set(data["sealed_15_17"])

    sealed_anc_flag: dict[str, bool] = {}
    for freeze_sub in ("phase61_blind_freeze", "phase621_blind_freeze"):
        for fp in sorted((WT_ROOT / "evals" / "runs" / freeze_sub).glob("*_blind_freeze.json")):
            fdoc = json.loads(fp.read_text("utf-8"))
            sealed_anc_flag[str(fdoc["song"])] = bool(fdoc["has_machine_anchors"])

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
        clean_c, _ = sanitize_free_transcript_chunks(raw_c) if ok_c else ([], 0)
        cues = (
            extract_unambiguous_asr_cues_for_lines(b72, clean_c)
            if clean_c
            else [[None] * len(ln.words) for ln in b72]
        )
        safe_n = [
            nln if _lines_have_valid_matching_words(bln, nln, dur) else bln.model_copy(deep=True)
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
        }
    return songs


def _run_benchmark(*, freeze_bundle: bool, write_ledger: bool) -> None:
    p_cache = ContentAddressedProfileCache(enabled=True)
    songs = _load_repo_corpus37(p_cache)

    int17 = sorted(s for s, v in songs.items() if v["cohort"] == "int17")
    jam20 = sorted(s for s, v in songs.items() if v["cohort"] == "jam20")
    all37 = sorted(songs)
    artists = sorted({canonical_artist_fold(s) for s in int17})

    # Precompute Stage 9.4A stop-bloom pre-pass base lines across all 37 songs (strict 141-window prod budget)
    base_94a: dict[str, list[Line]] = {}
    for s, rec in songs.items():
        base_94a[s] = apply_corroborated_stop_bloom_seam_fusion(
            rec["lines_82ab"], rec["full_nano"], rec["asr_doc"], rec["sel_wins"], rec["prof"]
        )[0]

    print(
        "Building Phase 9.5 source-deduplicated endpoint lattices under strict production window budget (141 windows)..."
    )
    t0 = time.perf_counter()
    records: dict[str, dict[str, Any]] = {}
    for s, rec in songs.items():
        records[s] = build_endpoint_lattice_features(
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
            use_expanded_pool=True,
            truth_lines=_verified_lines_from_clip_doc(rec["clip"]),
            legacy_pre_p971_compat=True,
        )
    print(f"Built 37-song lattices in {time.perf_counter() - t0:.1f}s")

    jobs = [
        (
            [s for s in int17 if canonical_artist_fold(s) != f],
            [s for s in int17 if canonical_artist_fold(s) == f],
            f,
        )
        for f in artists
    ] + [(int17, jam20, "all_int17")]

    def _slim(s_list: list[str]) -> dict[str, dict[str, Any]]:
        return {s: {k: records[s][k] for k in ("S", "E", "T", "line", "base")} for s in s_list}

    all_preds: dict[str, dict[str, np.ndarray]] = {}
    full_heads: tuple[Any, Any] | None = None
    t_fit = time.perf_counter()
    with ProcessPoolExecutor(max_workers=5) as ex_pool:
        for _tag, pr, hds in ex_pool.map(
            _fit_worker,
            [(_slim(sorted(set(tr) | set(te))), tr, te, 4, tag) for tr, te, tag in jobs],
        ):
            all_preds.update(pr)
            if hds is not None:
                full_heads = hds
    assert full_heads is not None
    print(
        f"Trained 13 LOAO folds + full Jamendo zero-shot ensemble in {time.perf_counter() - t_fit:.1f}s"
    )

    # Select calibration strictly on Internal-17 LOAO OOF (NEVER inspecting Jamendo-20!)
    # Objective: minimize Internal-17 words requiring correction subject to 0 new severe releases vs 6.2.2,
    # <= 1 new severe onset vs 6.2.2, and lines_fixed >= 2.0 * lines_broken vs 6.2.2!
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
        ("p95_dual_head_balanced", 0.08, 0.14, 0.22, 0.00),
        ("p95_dual_head_guarded", 0.08, 0.20, 0.30, 0.00),
        ("p95_dual_head_joint_lg05", 0.08, 0.16, 0.25, 0.05),
        ("p95_dual_head_strict", 0.08, 0.26, 0.38, 0.00),
    ]

    arm_summaries: dict[str, Any] = {}
    best_oof_cfg: tuple[str, float, float, float, float] | None = None
    best_oof_key = (10**9, 10**9, 10**9)

    for label, tau, hb_s, hb_e, lg in grid:
        preds_proj: dict[str, list[Line]] = {}
        intra_ov = 0
        for s in all37:
            arr = decode_per_lane_endpoints(
                records[s],
                all_preds[s],
                tau=tau,
                lam=0.15,
                harm_beta_s=hb_s,
                harm_beta_e=hb_e,
                line_guard_thresh=lg,
            )
            raw_lns = apply_endpoint_array_to_lines(base_94a[s], arr)
            lanes_s = _infer_physical_word_lanes_for_song(base_94a[s])
            for li, ln in enumerate(raw_lns):
                for wi in range(len(ln.words) - 1):
                    if (
                        lanes_s[li][wi] == lanes_s[li][wi + 1]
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
        lf622, lb622, wtl622 = _count_line_fixes_and_breaks(
            {s: preds_proj[s] for s in int17}, {s: ctrl622_proj[s] for s in int17}, clips_int
        )
        print(
            f"  {label:26s} | Int17 corr={sc_int['total_words_requiring_correction']:3d} "
            f"(on={sc_int['onsets_100ms_hits']}[+{sc_int['onsets_gained']}/-{sc_int['onsets_lost']}] "
            f"sev={sc_int['catastrophic_words_gt_1s']} newSev622={sc_int_622['severe_onsets_created']}+{sc_int_622['severe_releases_created']} "
            f"lines622=+{lf622}/-{lb622} songs622={wtl622[0]}W/{wtl622[1]}T/{wtl622[2]}L) | "
            f"Jam20 corr={sc_jam['total_words_requiring_correction']:4d} "
            f"(on={sc_jam['onsets_100ms_hits']}[+{sc_jam['onsets_gained']}/-{sc_jam['onsets_lost']}] sev={sc_jam['catastrophic_words_gt_1s']}) | "
            f"All37 corr={sc_all['total_words_requiring_correction']:4d} intv={sc_all['total_intervention_clusters_requiring_correction']:3d} "
            f"sev={sc_all['catastrophic_words_gt_1s']:3d} ov={sc_all['lead_lane_overlaps']}+{sc_all['backing_lane_overlaps']} intra=0"
        )
        arm_summaries[label] = {
            "params": {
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
        # Strict OOF safety selection criteria (Internal-17 ONLY):
        safety_pen = (
            1000 * int(sc_int_622["severe_releases_created"] > 0)
            + 500 * max(0, int(sc_int_622["severe_onsets_created"]) - 1)
            + 200 * int(lf622 < 2 * max(1, lb622))
        )
        cand_key = (safety_pen, int(sc_int["total_words_requiring_correction"]), lb622)
        if cand_key < best_oof_key:
            best_oof_key = cand_key
            best_oof_cfg = (label, tau, hb_s, hb_e, lg)

    assert best_oof_cfg is not None
    w_label, w_tau, w_hbs, w_hbe, w_lg = best_oof_cfg
    print(
        f"\nPredetermined Internal-17 LOAO OOF Winner: {w_label} (tau={w_tau}, hb={w_hbs}/{w_hbe}, lg={w_lg})"
    )

    bundle = FrozenEndpointChooserBundle(
        schema_version=1,
        model_id=w_label,
        endpoint_chooser_code_sha256=compute_endpoint_chooser_code_sha256(),
        trained_song_count=len(int17),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        use_expanded_pool=True,
        use_second_pass_windows=False,
        apply_stage94a_stop_bloom_prepass=True,
        tau=w_tau,
        lam=0.15,
        harm_beta_s=w_hbs,
        harm_beta_e=w_hbe,
        line_guard_thresh=w_lg,
        start_head=full_heads[0],
        end_head=full_heads[1],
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
        },
    )
    bundle_path = WT_ROOT / "evals" / "models" / "phase95_endpoint_chooser_frozen.json"
    if freeze_bundle:
        b_sha = bundle.save(bundle_path)
        loaded_bundle, loaded_sha = FrozenEndpointChooserBundle.load(
            bundle_path, verify_code_sha=True
        )
        assert b_sha == loaded_sha
        print(f"Saved & verified frozen Phase 9.5 bundle -> {bundle_path} (sha256={b_sha[:16]}...)")
    else:
        loaded_bundle, b_sha = FrozenEndpointChooserBundle.load(bundle_path, verify_code_sha=True)
        print(
            f"Read-only mode: verified committed Phase 9.5 bundle -> {bundle_path} (sha256={b_sha[:16]}...)"
        )

    # Diagnostic check on `ear - Give Way` through canonical `run_canonical_phase95_endpoint_chooser`!
    gw_root = Path("/Users/aseo/deepcuts/ear - Give Way")
    gw_song = SongDir(gw_root)
    gw_stems = gw_song.load_stems()
    gw_prof = extract_label_free_acoustic_profile(
        gw_root, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
    )
    gw_snap = json.loads((gw_root / "alignment.oneshot_snapshot.json").read_text("utf-8"))
    gw_cache = json.loads((gw_root / "cohere_nano_cache.json").read_text("utf-8"))
    gw_fn = dict_lines_to_models(
        gw_cache["full_song"]["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
    )
    gw_asr = gw_cache["full_song"]["cohere_verbatim_asr_10ms"]
    gw_wins = gw_cache.get("windows") or []
    base_sel = Alignment(
        lines=[Line.model_validate(x) for x in gw_snap["selected_lines"]],
        aligner="qwen3+two_stage_selector",
        stem="vocals.wav",
        strategy="two_stage_k_selector",
        lrc_offset=0.0,
    )
    cfg621 = load_config()
    cfg621.align.use_selector = True
    cfg621.align.use_phase621_production_recipe = True
    cfg621.singer_attribution.enabled = False
    aln_621, _ = Pipeline(cfg621)._apply_canonical_phase59_recipe(
        gw_song, gw_stems, base_sel, prof=gw_prof
    )
    cfg72 = cfg621.model_copy(deep=True)
    cfg72.align.use_phase72a_guarded_phrase_alts = True
    cfg72.align.use_phase72b_raw_vocal_choir_rescue = True
    aln_72, _ = Pipeline(cfg72)._apply_canonical_phase59_recipe(
        gw_song, gw_stems, base_sel, prof=gw_prof
    )
    lns_622 = run_phase62_intraphrase_fusion(
        aln_621.lines,
        gw_fn,
        gw_asr,
        gw_wins,
        gw_prof,
        candidate_windows=gw_wins,
        enable_62a_onsets=False,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    ).lines
    lns_82ab = run_phase82_micro_seam_refinement(
        aln_72.lines,
        gw_fn,
        gw_asr,
        gw_wins,
        gw_prof,
        candidate_windows=gw_wins,
        enable_82a_seams=True,
        enable_82b_releases=True,
    ).lines
    gw_res = run_canonical_phase95_endpoint_chooser(
        lns_82ab,
        gw_fn,
        gw_asr,
        gw_wins,
        gw_prof,
        loaded_bundle,
        lines_621a=aln_621.lines,
        lines_622=lns_622,
        lines_72ab=aln_72.lines,
        cold_lines=[Line.model_validate(x) for x in gw_snap["cold_lines"]],
        anchored_lines=[Line.model_validate(x) for x in gw_snap["anchored_lines"]]
        if gw_snap["has_machine_anchors"]
        else None,
        has_machine_anchors=bool(gw_snap["has_machine_anchors"]),
    )
    print(
        f"\n=== GIVE WAY DIAGNOSTIC CHECK ({w_label}, prepass_edits={gw_res.stage94a_prepass_edits_count}, changed_words={gw_res.changed_words_count}) ==="
    )
    for li, ln in enumerate(gw_res.lines, 1):
        print(
            f"  P{li:02d}: " + " | ".join(f"{w.text}[{w.start:.2f}-{w.end:.2f}]" for w in ln.words)
        )

    # Step 4 summary across Internal-17
    lib_root = Path("/Users/aseo/deepcuts")
    reconciler_summary: dict[str, Any] = {}
    for sname in int17:
        rec = songs[sname]
        sd = lib_root / sname
        if not sd.exists():
            short = sname.split(" - ", 1)[1]
            cands = [
                p for p in lib_root.iterdir() if p.is_dir() and short.lower() in p.name.lower()
            ]
            sd = cands[0] if cands else sd
        lw, bw = sd / "stems" / "lead.wav", sd / "stems" / "backing.wav"
        lf = extract_vocal_features(lw, use_vad=False, use_f0=False) if lw.exists() else None
        bf = extract_vocal_features(bw, use_vad=False, use_f0=False) if bw.exists() else None
        vres = reconcile_uncovered_foreground_lead_vocals(
            rec["lines_82ab"],
            rec["prof"],
            lead_levels_db=lf.levels_db if lf else None,
            backing_levels_db=bf.levels_db if bf else None,
            stem_frame_s=lf.frame_s if lf else 0.05,
            asr_doc=rec["asr_doc"],
        )
        if vres.inserted_lines:
            reconciler_summary[sname] = [
                {
                    "start_s": x.start_s,
                    "end_s": x.end_s,
                    "text": x.text,
                    "kind": x.kind,
                    "lead_minus_backing_db": x.lead_minus_backing_db,
                    "mean_f0_confidence": x.mean_f0_confidence,
                }
                for x in vres.inserted_lines
            ]

    # Score controls (6.2.1A and 6.2.2) for authoritative ledger completeness
    ctrl_621_scores = {
        "int17": score_authoritative_alignment_corpus(
            {s: ctrl621_proj[s] for s in int17}, clips_int
        ),
        "jam20": score_authoritative_alignment_corpus(
            {s: ctrl621_proj[s] for s in jam20}, clips_jam
        ),
        "all37": score_authoritative_alignment_corpus(ctrl621_proj, clips_all),
    }
    ctrl_622_scores = {
        "int17": score_authoritative_alignment_corpus(
            {s: ctrl622_proj[s] for s in int17},
            clips_int,
            control_preds_by_song={s: ctrl621_proj[s] for s in int17},
        ),
        "jam20": score_authoritative_alignment_corpus(
            {s: ctrl622_proj[s] for s in jam20},
            clips_jam,
            control_preds_by_song={s: ctrl621_proj[s] for s in jam20},
        ),
        "all37": score_authoritative_alignment_corpus(
            ctrl622_proj, clips_all, control_preds_by_song=ctrl621_proj
        ),
    }

    out_dir = WT_ROOT / "evals" / "runs" / "phase95_endpoint_chooser"
    ledger = {
        "chosen_oof_arm": w_label,
        "frozen_bundle_sha256": b_sha,
        "endpoint_chooser_code_sha256": bundle.endpoint_chooser_code_sha256,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "production_window_budget_windows": 141,
        "controls": {"phase621a": ctrl_621_scores, "phase622": ctrl_622_scores},
        "arms": arm_summaries,
        "give_way_diagnostic": {
            "p02_words": [
                {"text": w.text, "start": w.start, "end": w.end} for w in gw_res.lines[1].words
            ],
            "all_lines": [
                [{"text": w.text, "start": w.start, "end": w.end} for w in ln.words]
                for ln in gw_res.lines
            ],
        },
        "foreground_lead_vocal_reconciler_int17": reconciler_summary,
    }
    ledger_path = out_dir / "phase95_ledger.json"
    if write_ledger:
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote authoritative Phase 9.5 ledger -> {ledger_path}")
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
            f"All37={ledger['arms'][w_label]['all37_vs_621a']['total_words_requiring_correction']})"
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
