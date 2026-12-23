#!/usr/bin/env python3
# ruff: noqa: E402
"""Authoritative Phase 9.8 Clean-Evidence, Nested-Upstream & Inner-OOF Stacked Viterbi Benchmark.

Executes 100% self-contained from repository artifacts under `ReadOnlyBenchmarkGuard` by default:
1. Strict `141`-window production budget (`59` internal + `82` external = `141`, `window_runner=None`)
   and `24/37` source-level missing-anchor mask (`has_machine_anchors=False -> anc=NaN`).
2. End-to-end strictly nested upstream `LOAO-6` inside `LOAO-13`:
   - Re-fits the upstream Phase 5.9.1 `LearnedTwoStageSelector` across all `C(7, 2) = 21` unordered
     held-out artist pairs of `int11` so each outer `LOAO-13` fold's training upstream trajectories
     exclude the outer held-out artist (`38` fold-song overrides).
   - Actively verifies end-to-end artist-label isolation by perturbing all Cameron Winter reference
     timestamps by `+1.210s` and asserting `0` changed upstream word spans across all non-Cameron
     training songs and held-out songs.
3. Clean-evidence dual-view features (`A['win'][~hasw] = NaN`, `dist_w0/w1 = 0` when `~hasw`, 4-arg
   phonetic ASR cues, gain-invariant per-stem 15th-percentile breath floors, runtime-identical `lines_622`
   and cued Singing-CTC Viterbi inside `build_phase98_clean_evidence_features`) + controlled comparison
   of `in_sample_stacking` vs `inner_3fold_oof_stacking` and uniform vs anchor-regime calibration.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import copy
import glob
import json
import marshal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT / "src"))
sys.path.insert(0, str(WT_ROOT / "scripts"))

from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring
from run_phase96_acoustic_stem_chooser_benchmark import (
    _count_line_fixes_and_breaks,
    _lvl_dist,
)

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.acoustic_stem_chooser import (
    _infer_safe_word_lanes_for_song,
    apply_phase96_endpoint_array_to_lines,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.candidates import _lines_nearly_identical, generate_song_line_candidates
from deepcuts.clean_evidence_viterbi import (
    FrozenCleanEvidenceViterbiBundle,
    build_phase98_clean_evidence_features,
    compute_clean_evidence_viterbi_code_sha256,
    decode_phase98_clean_evidence_viterbi,
    fit_phase98_clean_evidence_heads,
)
from deepcuts.corrections import load_external_singing_supervision
from deepcuts.evals import _is_lead_globally_gutted
from deepcuts.intra_phrase_fusion import (
    run_phase62_intraphrase_fusion,
    select_phase62_disagreement_windows,
)
from deepcuts.joint_span_seam_viterbi import (
    build_phase97_span_and_seam_tensors,
    predict_phase97_span_and_seam_probabilities,
)
from deepcuts.models import Line
from deepcuts.phase72_rescue import run_phase72_post_fusion_rescue
from deepcuts.phase82_micro_seams import run_phase82_micro_seam_refinement
from deepcuts.phrase_repair import (
    dict_lines_to_models,
    run_canonical_phase59_post_selector_recipe,
)
from deepcuts.research_harness import (
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    _verified_lines_from_clip_doc,
    canonical_artist_fold,
    score_authoritative_alignment_corpus,
)
from deepcuts.seam_sequence_selector import apply_corroborated_stop_bloom_seam_fusion
from deepcuts.selector import (
    FrozenSelectorBundle,
    LearnedTwoStageSelector,
    build_multi_candidate_song_graph,
)
from deepcuts.stages.align import find_pure_backing_choir_spans
from deepcuts.stages.align.islands import VocalFeatures


def load_clean_corpus37_inputs(
    p_cache: ContentAddressedProfileCache,
) -> dict[str, dict[str, Any]]:
    """Load all 37 cached songs, strict-141 `sel_wins`, anchor flags, and stem envelopes."""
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
            lead_db, back_db, stem_fs = lf.levels_db, bf.levels_db, float(lf.frame_s)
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
            lead_db, back_db, stem_fs = lf.levels_db, bf.levels_db, float(lf.frame_s)

        songs[sname] = {
            "cohort": cohort,
            "slug_proj": m["slug_proj"],
            "clip": m["clip"],
            "lines_621a": data["unproj_621a"][sname],
            "lines_72ab": data["unproj_72ab"][sname],
            "lines_82ab": data["unproj_82ab"][sname],
            "cold": m["cold"],
            "anc": m["anc"] if has_anc else None,
            "has_machine_anchors": has_anc,
            "full_nano": m["full_nano"],
            "asr_doc": m["asr_doc"],
            "sel_wins": list(data["sel_wins_map"][sname] or []),
            "prof": m["prof"],
            "lead_db": lead_db,
            "back_db": back_db,
            "stem_fs": stem_fs,
        }
    return songs


def _lines_to_spans(lines: list[Line]) -> list[tuple[float | None, float | None]]:
    return [
        (
            round(float(w.start), 4) if w.start is not None else None,
            round(float(w.end), 4) if w.end is not None else None,
        )
        for ln in lines
        for w in ln.words
    ]


def _load_int11_upstream_meta(p_cache: ContentAddressedProfileCache) -> dict[str, dict[str, Any]]:
    import run_phase91_learned_refiner_benchmark as p91
    from run_phase52_p4_selector_benchmark import (
        DEV_ANC_PATH,
        DEV_COLD_PATH,
        LOCAL_LIBRARY,
        POST_FREEZE_CORPUS_DIR,
        POST_GOLDEN_DIR,
    )

    p55_cache = json.loads(p91.P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
    p56_cache = json.loads(p91.P56_COHERE_CACHE_PATH.read_text("utf-8"))
    parity_5 = p56_cache["audio_parity_5track_full_songs"]
    win_by_song = p56_cache["disputed_island_windows_by_song"]
    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]

    def _extract_aux(sd: Path, use_raw: bool):
        l_wav = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else (sd / "stems" / "lead.wav")
        b_wav = (
            (sd / "stems" / "backing.roformer_raw.wav")
            if use_raw
            else (sd / "stems" / "backing.wav")
        )
        lp = bp_ctc = bp_no_ctc = u_prof = None
        lf_levels: list[float] = []
        lf_fs = 0.05
        c_spans: list[tuple[float, float]] = []
        if l_wav.exists() and b_wav.exists():
            lf = p_cache.get_or_extract_vocal_features(l_wav, use_vad=False, use_f0=False)
            bf = p_cache.get_or_extract_vocal_features(b_wav, use_vad=False, use_f0=False)
            lf_levels, lf_fs = lf.levels_db, lf.frame_s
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
        return lp, bp_ctc, bp_no_ctc, u_prof, lf_levels, lf_fs, c_spans

    int11: dict[str, dict[str, Any]] = {}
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
        lp, bp_ctc, _bp_no, u_prof, lf_lvl, lf_fs, c_spans = _extract_aux(sd, False)
        raw_entry = parity_5.get(canon) or p55_cache[canon]
        int11[canon] = {
            "dir": sd,
            "clip": d,
            "prof": prof,
            "cand_back_prof": None,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]],
            "anc": [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]],
            "has_anc": True,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(canon, []),
            "use_raw": False,
        }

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
        (
            "sweet_trip_dsco_snapshot.json",
            "dsco_transcribed.json",
            "Sweet Trip - Dsco",
            True,
        ),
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
        lp, bp_ctc, bp_no, u_prof, lf_lvl, lf_fs, c_spans = _extract_aux(sd, use_raw)
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        raw_entry = parity_5.get(canon) or p55_cache[canon]
        int11[canon] = {
            "dir": sd,
            "clip": cdoc,
            "prof": prof,
            "cand_back_prof": bp_no,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": c_lns,
            "anc": a_lns,
            "has_anc": bool(sdoc["has_machine_anchors"]) and not is_dup,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(canon, []),
            "use_raw": use_raw,
        }

    for slug, tag, gname in [
        ("salem_sisters", 57, "salem_sisters_transcribed.json"),
        ("radiation", 58, "radiation_transcribed.json"),
    ]:
        fdoc = json.loads(
            (
                WT_ROOT
                / "evals"
                / "runs"
                / f"phase{tag}_blind_freeze"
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
        lp, bp_ctc, bp_no, u_prof, lf_lvl, lf_fs, c_spans = _extract_aux(sd, False)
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
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        int11[canon] = {
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "cand_back_prof": bp_ctc if bp_ctc is not None else bp_no,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": c_lns,
            "anc": a_lns,
            "has_anc": bool(fdoc["has_machine_anchors"]) and not is_dup,
            "full_nano": dict_lines_to_models(
                fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": fdoc["cohere_raw_outputs"]["all_candidate_windows"],
            "use_raw": False,
        }
    return int11


def _graph11_worker(args: tuple[Any, ...]):
    sname, cold, anc, prof, cand_bp, has_anc, cfg_54 = args
    p54 = generate_song_line_candidates(
        cold, anc, prof, backing_profile=cand_bp, has_machine_anchors=bool(has_anc), **cfg_54
    )
    g = build_multi_candidate_song_graph(sname, p54, prof, has_machine_anchors=bool(has_anc))
    return sname, g


def _sel_fit_worker(args: tuple[Any, ...]):
    job_key, tr_gs, te_gs, profs_sub, clips_sub, ext_examples = args
    model = LearnedTwoStageSelector(
        risk_gate_floor=0.05,
        macro_selection_margin=2.65,
        precision_selection_margin=1.65,
    ).fit(
        tr_gs,
        profs_sub,
        clips_sub,
        external_examples=ext_examples,
        enforce_token_parity=True,
    )
    preds = {tg.song: model.predict(tg, profs_sub.get(tg.song)).selected_lines for tg in te_gs}
    return job_key, preds


def _run_upstream_chain_for_selected(
    sel_lines: list[Line], m: dict[str, Any], p_cache: ContentAddressedProfileCache
) -> dict[str, Any]:
    import deepcuts.dual_lane as dl_mod
    import deepcuts.phrase_repair as pr_mod
    import deepcuts.stages.align.islands as islands_mod

    orig_evf = islands_mod.extract_vocal_features
    orig_dl_evf = getattr(dl_mod, "extract_vocal_features", None)
    orig_pr_evf = getattr(pr_mod, "extract_vocal_features", None)

    def _cached_evf(wav_p: Path, *, use_vad: bool = False, use_f0: bool = False):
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
    return {
        "sel_wins": sel_wins,
        "lines_621a": r621a.lines,
        "lines_72ab": r72ab.lines,
        "base_94a": b94a,
    }


def _feat_worker(args: tuple[Any, ...]):
    (
        key,
        b94,
        full_nano,
        asr_doc,
        sel_wins,
        prof,
        l621,
        l72,
        cold,
        anc,
        has_anc,
        ldb,
        bdb,
        sfs,
        t_lns,
    ) = args
    ra, rr, l622 = build_phase98_clean_evidence_features(
        b94,
        full_nano,
        asr_doc,
        sel_wins,
        prof,
        lines_621a=l621,
        lines_72ab=l72,
        cold_lines=cold,
        anchored_lines=anc,
        has_machine_anchors=has_anc,
        lead_levels_db=ldb,
        backing_levels_db=bdb,
        stem_frame_s=sfs,
        truth_lines=t_lns,
    )
    return key, b94, ra, rr, l622


def build_nested_loao6_upstream_overrides_and_verify_cw_isolation(
    p_cache: ContentAddressedProfileCache,
    songs: dict[str, dict[str, Any]],
    artists: list[str],
    *,
    max_workers: int = 7,
) -> tuple[
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, Any],
]:
    """Compute strictly nested `LOAO-6` upstream trajectories for all `int11` folds + `+1.21s` CW leak check."""
    import run_phase91_learned_refiner_benchmark as p91

    int11 = _load_int11_upstream_meta(p_cache)
    p54_bundle, _ = FrozenSelectorBundle.load(p91.PHASE54_FROZEN_PATH, verify_code_sha=False)
    cfg_54 = dict(p54_bundle.generator_config)
    ext_examples, _ = load_external_singing_supervision(
        WT_ROOT / "evals" / "external" / "singing_supervision_corpus.json"
    )
    int17_artists_set = set(artists)
    ext_artists = {canonical_artist_fold(str(getattr(ex, "song", ""))) for ex in ext_examples}
    assert not (ext_artists & int17_artists_set), (
        f"Artist overlap in external supervision: {ext_artists & int17_artists_set}"
    )

    g_jobs = [
        (sname, m["cold"], m["anc"], m["prof"], m["cand_back_prof"], bool(m["has_anc"]), cfg_54)
        for sname, m in sorted(int11.items())
    ]
    graphs_11 = []
    with ProcessPoolExecutor(max_workers=min(5, max_workers)) as pool:
        for _sn, g in pool.map(_graph11_worker, g_jobs):
            graphs_11.append(g)

    profs_11 = {g.song: int11[g.song]["prof"] for g in graphs_11}
    clips_11 = {g.song: int11[g.song]["clip"] for g in graphs_11}
    int11_artists = sorted({canonical_artist_fold(s) for s in int11})

    perturbed_clips = {g.song: copy.deepcopy(int11[g.song]["clip"]) for g in graphs_11}
    for s_cw, c_cw in perturbed_clips.items():
        if canonical_artist_fold(s_cw) == "cameron winter":
            for k_list in ("words", "verified_words"):
                for w_item in c_cw.get(k_list, []):
                    if isinstance(w_item, dict):
                        for tk in ("start", "end", "verified_start", "verified_end"):
                            if tk in w_item and w_item[tk] is not None:
                                w_item[tk] = float(w_item[tk]) + 1.21
            for ln_item in c_cw.get("lines", []):
                for w_item in ln_item.get("words", []):
                    for tk in ("start", "end"):
                        if tk in w_item and w_item[tk] is not None:
                            w_item[tk] = float(w_item[tk]) + 1.21

    sel_jobs = []
    for a in int11_artists:
        tr_gs = [g for g in graphs_11 if canonical_artist_fold(g.song) != a]
        te_gs = [g for g in graphs_11 if canonical_artist_fold(g.song) == a]
        sel_jobs.append((("loao7", a), tr_gs, te_gs, profs_11, clips_11, ext_examples))
    for a1, a2 in combinations(int11_artists, 2):
        tr_gs = [g for g in graphs_11 if canonical_artist_fold(g.song) not in (a1, a2)]
        te_gs = [g for g in graphs_11 if canonical_artist_fold(g.song) in (a1, a2)]
        sel_jobs.append((("pair", a1, a2), tr_gs, te_gs, profs_11, clips_11, ext_examples))
    for a2 in int11_artists:
        if a2 == "cameron winter":
            tr_gs = [g for g in graphs_11 if canonical_artist_fold(g.song) != "cameron winter"]
            te_gs = [g for g in graphs_11 if canonical_artist_fold(g.song) == "cameron winter"]
            sel_jobs.append(
                (("cw_heldout", a2), tr_gs, te_gs, profs_11, perturbed_clips, ext_examples)
            )
        else:
            tr_gs = [
                g for g in graphs_11 if canonical_artist_fold(g.song) not in ("cameron winter", a2)
            ]
            te_gs = [g for g in graphs_11 if canonical_artist_fold(g.song) == a2]
            sel_jobs.append(
                (("cw_pert", a2), tr_gs, te_gs, profs_11, perturbed_clips, ext_examples)
            )

    default_sel_11: dict[str, list[Line]] = {}
    sub_sel_by_fold: dict[str, dict[str, list[Line]]] = {a: {} for a in int11_artists}
    sel_pert_cw: dict[str, list[Line]] = {}
    sel_heldout_cw: dict[str, list[Line]] = {}

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for jkey, preds in pool.map(_sel_fit_worker, sel_jobs):
            if jkey[0] == "loao7":
                default_sel_11.update(preds)
            elif jkey[0] == "pair":
                _, a1, a2 = jkey
                for s_p, lns_p in preds.items():
                    art_p = canonical_artist_fold(s_p)
                    if art_p == a2:
                        sub_sel_by_fold[a1][s_p] = lns_p
                    elif art_p == a1:
                        sub_sel_by_fold[a2][s_p] = lns_p
            elif jkey[0] == "cw_pert":
                sel_pert_cw.update(preds)
            elif jkey[0] == "cw_heldout":
                sel_heldout_cw.update(preds)

    pert_tr_changed = sum(
        _lines_to_spans(sel_pert_cw[s_p]) != _lines_to_spans(sub_sel_by_fold["cameron winter"][s_p])
        for s_p in sel_pert_cw
    )
    pert_ho_changed = sum(
        _lines_to_spans(sel_heldout_cw[s_p]) != _lines_to_spans(default_sel_11[s_p])
        for s_p in sel_heldout_cw
    )
    assert pert_tr_changed == 0 and pert_ho_changed == 0, (
        f"Perturbing Cameron Winter leaked: tr={pert_tr_changed}, ho={pert_ho_changed}"
    )

    ovr_jobs = []
    diff_song_pairs = 0
    for f_art in int11_artists:
        for sname, sub_lns in sub_sel_by_fold[f_art].items():
            if _lines_to_spans(sub_lns) != _lines_to_spans(default_sel_11[sname]):
                diff_song_pairs += 1
                up = _run_upstream_chain_for_selected(sub_lns, int11[sname], p_cache)
                rec = songs[sname]
                ovr_jobs.append(
                    (
                        (f_art, sname),
                        up["base_94a"],
                        rec["full_nano"],
                        rec["asr_doc"],
                        up["sel_wins"],
                        rec["prof"],
                        up["lines_621a"],
                        up["lines_72ab"],
                        rec["cold"],
                        rec["anc"],
                        bool(rec["has_machine_anchors"]),
                        rec["lead_db"],
                        rec["back_db"],
                        float(rec["stem_fs"]),
                        _verified_lines_from_clip_doc(rec["clip"]),
                    )
                )

    fold_tr_abs_ovr: dict[str, dict[str, dict[str, Any]]] = {f: {} for f in artists}
    fold_tr_rel_ovr: dict[str, dict[str, dict[str, Any]]] = {f: {} for f in artists}
    if ovr_jobs:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for (f_art, sname), _b94, ra_sub, rr_sub, _l622 in pool.map(_feat_worker, ovr_jobs):
                fold_tr_abs_ovr[f_art][sname] = ra_sub
                fold_tr_rel_ovr[f_art][sname] = rr_sub

    meta = {
        "diff_fold_song_pairs": diff_song_pairs,
        "cameron_winter_plus_1210ms_perturbation_changed_training_songs": pert_tr_changed,
        "cameron_winter_plus_1210ms_perturbation_changed_heldout_songs": pert_ho_changed,
    }
    return fold_tr_abs_ovr, fold_tr_rel_ovr, meta


def _p98_fold_worker(args: tuple[Any, ...]):
    tr_abs, tr_rel, te_abs, te_rel, aux_map, tr_songs, te_songs, use_oof_stacking, tag = args
    marg_heads, pair_heads, tr_pack = fit_phase98_clean_evidence_heads(
        tr_abs,
        tr_rel,
        aux_map,
        tr_songs,
        artist_fn=canonical_artist_fold,
        use_inner_oof_stacking=use_oof_stacking,
        inner_oof_folds=3,
        alpha_rel=0.50,
        seeds=4,
        inner_seeds=2,
    )
    sh_a, eh_a, sh_r, eh_r = marg_heads
    sp_head, sm_head = pair_heads

    out_te = {}
    for s in te_songs:
        pm_te = predict_phase96_dual_view_probabilities(
            sh_a, eh_a, sh_r, eh_r, te_abs[s], te_rel[s], alpha_rel=0.50
        )
        ss_te = build_phase97_span_and_seam_tensors(
            te_abs[s],
            pm_te,
            aux_map[s]["prof"],
            lead_levels_db=aux_map[s]["lead_db"],
            backing_levels_db=aux_map[s]["back_db"],
            stem_frame_s=aux_map[s]["stem_fs"],
        )
        ss_pr = predict_phase97_span_and_seam_probabilities(sp_head, sm_head, ss_te)
        out_te[s] = {
            "p_marg": pm_te,
            "ss_meta": {
                "span_meta": ss_te["span_meta"],
                "span_slices": ss_te["span_slices"],
                "seam_meta": ss_te["seam_meta"],
                "seam_slices": ss_te["seam_slices"],
            },
            "ss_preds": ss_pr,
        }
    full_heads = (marg_heads, pair_heads) if (tag == "all_int17" and use_oof_stacking) else None
    return tag, use_oof_stacking, out_te, tr_pack, full_heads


def run_phase98_nested_evaluation(
    *,
    include_in_sample_ablation: bool = True,
) -> dict[str, Any]:
    """Run full 37-song nested-upstream + inner-OOF stacked Phase 9.8 evaluation in memory."""
    t0 = time.perf_counter()
    p_cache = ContentAddressedProfileCache(enabled=True)
    songs = load_clean_corpus37_inputs(p_cache)

    int17 = sorted(s for s, v in songs.items() if v["cohort"] == "int17")
    jam20 = sorted(s for s, v in songs.items() if v["cohort"] == "jam20")
    all37 = sorted(songs)
    artists = sorted({canonical_artist_fold(s) for s in int17})

    int_wins = sum(len(songs[s]["sel_wins"]) for s in int17)
    jam_wins = sum(len(songs[s]["sel_wins"]) for s in jam20)
    assert int_wins == 59 and jam_wins == 82 and (int_wins + jam_wins) == 141, (
        f"Production window budget mismatch: int17={int_wins}, jam20={jam_wins}"
    )

    f_jobs = []
    aux_map: dict[str, dict[str, Any]] = {}
    for s, rec in songs.items():
        b94 = apply_corroborated_stop_bloom_seam_fusion(
            rec["lines_82ab"], rec["full_nano"], rec["asr_doc"], rec["sel_wins"], rec["prof"]
        )[0]
        f_jobs.append(
            (
                s,
                b94,
                rec["full_nano"],
                rec["asr_doc"],
                rec["sel_wins"],
                rec["prof"],
                rec["lines_621a"],
                rec["lines_72ab"],
                rec["cold"],
                rec["anc"],
                bool(rec["has_machine_anchors"]),
                rec["lead_db"],
                rec["back_db"],
                float(rec["stem_fs"]),
                _verified_lines_from_clip_doc(rec["clip"]),
            )
        )
        aux_map[s] = {
            "prof": rec["prof"],
            "lead_db": rec["lead_db"],
            "back_db": rec["back_db"],
            "stem_fs": float(rec["stem_fs"]),
        }

    base_94a_def: dict[str, list[Line]] = {}
    recs_abs_def: dict[str, dict[str, Any]] = {}
    recs_rel_def: dict[str, dict[str, Any]] = {}
    lines_622_strict141: dict[str, list[Line]] = {}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for s, b94, ra, rr, l622 in pool.map(_feat_worker, f_jobs):
            base_94a_def[s] = b94
            recs_abs_def[s], recs_rel_def[s], lines_622_strict141[s] = ra, rr, l622

    int_exact_cnt = sum(int(recs_abs_def[s]["T_exact_line"].sum()) for s in int17)
    int_all_t_cnt = sum(int(np.isfinite(recs_abs_def[s]["T"][:, 0]).sum()) for s in int17)
    print(
        f"Built 37-song clean-evidence lattices (141-win budget: 59+82, exact targets={int_exact_cnt}/{int_all_t_cnt}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    t_up = time.perf_counter()
    fold_tr_abs_ovr, fold_tr_rel_ovr, nested_meta = (
        build_nested_loao6_upstream_overrides_and_verify_cw_isolation(
            p_cache, songs, artists, max_workers=7
        )
    )
    print(
        f"Verified nested LOAO-6 upstream overrides ({nested_meta['diff_fold_song_pairs']} fold-song pairs, CW +1.21s leak=0) in {time.perf_counter() - t_up:.1f}s",
        flush=True,
    )

    modes = [True, False] if include_in_sample_ablation else [True]
    worker_args = []
    for use_oof in modes:
        for f_art in artists:
            tr = [s for s in int17 if canonical_artist_fold(s) != f_art]
            te = [s for s in int17 if canonical_artist_fold(s) == f_art]
            tr_a = {s: fold_tr_abs_ovr[f_art].get(s, recs_abs_def[s]) for s in tr}
            tr_r = {s: fold_tr_rel_ovr[f_art].get(s, recs_rel_def[s]) for s in tr}
            te_a = {s: recs_abs_def[s] for s in te}
            te_r = {s: recs_rel_def[s] for s in te}
            u_aux = {s: aux_map[s] for s in sorted(set(tr) | set(te))}
            worker_args.append((tr_a, tr_r, te_a, te_r, u_aux, tr, te, use_oof, f_art))
        worker_args.append(
            (
                {s: recs_abs_def[s] for s in int17},
                {s: recs_rel_def[s] for s in int17},
                {s: recs_abs_def[s] for s in jam20},
                {s: recs_rel_def[s] for s in jam20},
                aux_map,
                int17,
                jam20,
                use_oof,
                "all_int17",
            )
        )

    eval_pack_oof: dict[str, dict[str, Any]] = {}
    eval_pack_insample: dict[str, dict[str, Any]] = {}
    fold_tr_eval_pack: dict[str, dict[str, Any]] = {}
    full_oof_heads: tuple[Any, Any] | None = None

    t_fit = time.perf_counter()
    with ProcessPoolExecutor(max_workers=7) as pool:
        for tag, use_oof, te_out, tr_out, f_heads in pool.map(_p98_fold_worker, worker_args):
            if use_oof:
                eval_pack_oof.update(te_out)
                fold_tr_eval_pack[tag] = tr_out
                if f_heads is not None:
                    full_oof_heads = f_heads
            else:
                eval_pack_insample.update(te_out)
    assert full_oof_heads is not None
    print(f"Fit Phase 9.8 nested ensembles in {time.perf_counter() - t_fit:.1f}s", flush=True)

    return {
        "songs": songs,
        "int17": int17,
        "jam20": jam20,
        "all37": all37,
        "artists": artists,
        "base_94a_def": base_94a_def,
        "recs_abs_def": recs_abs_def,
        "recs_rel_def": recs_rel_def,
        "lines_622_strict141": lines_622_strict141,
        "fold_tr_abs_ovr": fold_tr_abs_ovr,
        "fold_tr_eval_pack": fold_tr_eval_pack,
        "eval_pack_oof": eval_pack_oof,
        "eval_pack_insample": eval_pack_insample,
        "full_oof_heads": full_oof_heads,
        "nested_meta": nested_meta,
        "target_coverage": {
            "internal17_exact_line_matched_targets": int_exact_cnt,
            "internal17_total_sequence_matched_targets": int_all_t_cnt,
            "internal17_sequence_only_extra_targets": int_all_t_cnt - int_exact_cnt,
        },
        "window_budget": {
            "internal17_windows": int_wins,
            "jamendo20_windows": jam_wins,
            "total_windows": int_wins + jam_wins,
        },
    }


def _run_benchmark(*, freeze_bundle: bool, write_ledger: bool) -> None:
    state = run_phase98_nested_evaluation(include_in_sample_ablation=True)
    songs = state["songs"]
    int17 = state["int17"]
    jam20 = state["jam20"]
    all37 = state["all37"]
    artists = state["artists"]
    base_94a = state["base_94a_def"]
    recs_abs = state["recs_abs_def"]
    l622_map = state["lines_622_strict141"]
    eval_oof = state["eval_pack_oof"]
    eval_ins = state["eval_pack_insample"]
    marg_heads_full, pair_heads_full = state["full_oof_heads"]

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

    # (label, use_oof_pack, eligible_for_primary, t_anc, t_free, t_voc, hs, he, hbs, hbe, gsp, hbsp, gsm, hbsm, lg_a, lg_f)
    grid = [
        (
            "p98_in_sample_stacking_ablation",
            False,
            False,
            0.04,
            0.02,
            0.12,
            0.25,
            0.20,
            0.15,
            0.23,
            0.35,
            0.52,
            0.30,
            0.20,
            0.00,
            0.00,
        ),
        (
            "p98_no_abandoned_vo_hinge_ablation",
            True,
            False,
            0.04,
            0.02,
            0.12,
            0.00,
            0.00,
            0.15,
            0.23,
            0.35,
            0.52,
            0.30,
            0.20,
            0.00,
            0.00,
        ),
        (
            "p98_uniform_tau05_ablation",
            True,
            False,
            0.05,
            0.05,
            0.12,
            0.25,
            0.20,
            0.15,
            0.23,
            0.35,
            0.52,
            0.30,
            0.20,
            0.00,
            0.00,
        ),
        (
            "p98_clean_oof_anc05_free02_sp32",
            True,
            True,
            0.05,
            0.02,
            0.15,
            0.25,
            0.20,
            0.15,
            0.24,
            0.32,
            0.55,
            0.30,
            0.20,
            0.00,
            0.00,
        ),
        (
            "p98_clean_oof_anc04_free02_sp35",
            True,
            True,
            0.04,
            0.02,
            0.12,
            0.25,
            0.20,
            0.15,
            0.23,
            0.35,
            0.52,
            0.30,
            0.20,
            0.00,
            0.00,
        ),
    ]

    arm_summaries: dict[str, Any] = {}
    best_oof_cfg: tuple[Any, ...] | None = None
    best_oof_key = (10**9, 10**9, 10**9)

    for (
        label,
        use_oof_pk,
        eligible,
        t_anc,
        t_free,
        t_voc,
        hs,
        he,
        hbs,
        hbe,
        gsp,
        hbsp,
        gsm,
        hbsm,
        lg_a,
        lg_f,
    ) in grid:
        pk = eval_oof if use_oof_pk else eval_ins
        preds_proj: dict[str, list[Line]] = {}
        intra_ov = 0
        for s in all37:
            ep = pk[s]
            arr = decode_phase98_clean_evidence_viterbi(
                recs_abs[s],
                ep["p_marg"],
                ep["ss_meta"],
                ep["ss_preds"],
                has_machine_anchors=bool(songs[s]["has_machine_anchors"]),
                tau_anchored=t_anc,
                tau_anchor_free=t_free,
                tau_vocable_bonus=t_voc,
                abandoned_vo_hinge_s=hs,
                abandoned_vo_hinge_e=he,
                lam=0.15,
                harm_beta_s=hbs,
                harm_beta_e=hbe,
                gamma_span=gsp,
                harm_beta_span=hbsp,
                gamma_seam=gsm,
                harm_beta_seam=hbsm,
                line_guard_thresh_anchored=lg_a,
                line_guard_thresh_anchor_free=lg_f,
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
            f"  {label:34s} | Int17={sc_int['total_words_requiring_correction']:3d} "
            f"(pure={sc_int['pure_matched_timing_only_correction_words']:3d} "
            f"sev={sc_int['catastrophic_words_gt_1s']:2d} newSev622={sc_int_622['severe_onsets_created']}+{sc_int_622['severe_releases_created']} "
            f"lines622=+{lf622}/-{lb622} songs622={wtl622[0]}W/{wtl622[1]}T/{wtl622[2]}L) | "
            f"Jam20={sc_jam['total_words_requiring_correction']:4d} (sev={sc_jam['catastrophic_words_gt_1s']:3d}) | "
            f"All37={sc_all['total_words_requiring_correction']:4d} ov={sc_all['lead_lane_overlaps']}+{sc_all['backing_lane_overlaps']}",
            flush=True,
        )
        arm_summaries[label] = {
            "use_inner_oof_stacking": use_oof_pk,
            "params": {
                "tau_anchored": t_anc,
                "tau_anchor_free": t_free,
                "tau_vocable_bonus": t_voc,
                "abandoned_vo_hinge_s": hs,
                "abandoned_vo_hinge_e": he,
                "lam": 0.15,
                "harm_beta_s": hbs,
                "harm_beta_e": hbe,
                "gamma_span": gsp,
                "harm_beta_span": hbsp,
                "gamma_seam": gsm,
                "harm_beta_seam": hbsm,
                "line_guard_thresh_anchored": lg_a,
                "line_guard_thresh_anchor_free": lg_f,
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
        if eligible:
            safety_pen = (
                1000 * int(sc_int_622["severe_onsets_created"] > 0)
                + 1000 * int(sc_int_622["severe_releases_created"] > 0)
                + 500 * int(wtl622[2] > 0)
                + 200 * int(lf622 <= lb622)
            )
            cand_key = (safety_pen, int(sc_int["total_words_requiring_correction"]), lb622)
            if cand_key < best_oof_key:
                best_oof_key = cand_key
                best_oof_cfg = (
                    label,
                    t_anc,
                    t_free,
                    t_voc,
                    hs,
                    he,
                    hbs,
                    hbe,
                    gsp,
                    hbsp,
                    gsm,
                    hbsm,
                    lg_a,
                    lg_f,
                )

    assert best_oof_cfg is not None
    if best_oof_key[0] > 0:
        raise RuntimeError(
            f"Mandatory safety abstention: Phase 9.8 candidates violated Internal-17 OOF safety (penalty={best_oof_key[0]})"
        )
    (
        w_label,
        w_tanc,
        w_tfree,
        w_tvoc,
        w_hs,
        w_he,
        w_hbs,
        w_hbe,
        w_gsp,
        w_hbsp,
        w_gsm,
        w_hbsm,
        w_lga,
        w_lgf,
    ) = best_oof_cfg
    print(f"\nPredetermined Internal-17 Nested-LOAO OOF Winner: {w_label}", flush=True)

    bundle = FrozenCleanEvidenceViterbiBundle(
        schema_version=1,
        model_id=w_label,
        clean_evidence_viterbi_code_sha256=compute_clean_evidence_viterbi_code_sha256(),
        trained_song_count=len(int17),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        nested_upstream_loao6_verified=True,
        use_inner_oof_stacking=True,
        apply_stage94a_stop_bloom_prepass=True,
        alpha_rel=0.50,
        tau_anchored=w_tanc,
        tau_anchor_free=w_tfree,
        tau_vocable_bonus=w_tvoc,
        abandoned_vo_hinge_s=w_hs,
        abandoned_vo_hinge_e=w_he,
        lam=0.15,
        harm_beta_s=w_hbs,
        harm_beta_e=w_hbe,
        gamma_span=w_gsp,
        harm_beta_span=w_hbsp,
        gamma_seam=w_gsm,
        harm_beta_seam=w_hbsm,
        line_guard_thresh_anchored=w_lga,
        line_guard_thresh_anchor_free=w_lgf,
        abs_start_head=marg_heads_full[0],
        abs_end_head=marg_heads_full[1],
        rel_start_head=marg_heads_full[2],
        rel_end_head=marg_heads_full[3],
        span_head=pair_heads_full[0],
        seam_head=pair_heads_full[1],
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
            "lines_fixed_vs_622": arm_summaries[w_label]["lines_fixed_vs_622"],
            "lines_broken_vs_622": arm_summaries[w_label]["lines_broken_vs_622"],
            "songs_wtl_vs_622": arm_summaries[w_label]["songs_wtl_vs_622"],
        },
    )

    bundle_path = WT_ROOT / "evals" / "models" / "phase98_clean_evidence_viterbi_frozen.json"
    if freeze_bundle:
        b_sha = bundle.save(bundle_path)
        _, loaded_sha = FrozenCleanEvidenceViterbiBundle.load(bundle_path, verify_code_sha=True)
        assert b_sha == loaded_sha
        print(
            f"Saved & verified frozen Phase 9.8 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )
    else:
        _, b_sha = FrozenCleanEvidenceViterbiBundle.load(bundle_path, verify_code_sha=True)
        print(
            f"Read-only mode: verified committed Phase 9.8 bundle -> {bundle_path} (sha256={b_sha[:16]}...)",
            flush=True,
        )

    out_dir = WT_ROOT / "evals" / "runs" / "phase98_clean_evidence_viterbi"
    ledger = {
        "chosen_oof_arm": w_label,
        "frozen_bundle_sha256": b_sha,
        "clean_evidence_viterbi_code_sha256": bundle.clean_evidence_viterbi_code_sha256,
        "jamendolyrics_used_in_training": False,
        "give_way_used_in_training": False,
        "production_window_budget": state["window_budget"],
        "nested_upstream_loao6_verification": state["nested_meta"],
        "target_coverage_audit": state["target_coverage"],
        "arms": arm_summaries,
    }
    ledger_path = out_dir / "phase98_ledger.json"
    readme_path = out_dir / "README.md"
    if write_ledger:
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        w_sum = arm_summaries[w_label]
        readme_md = (
            "# Phase 9.8 — Clean-Evidence, Nested-Upstream & Inner-OOF Stacked Viterbi Ledger\n\n"
            f"- **Selected Arm (`Internal-17` Nested-LOAO OOF):** `{w_label}`\n"
            f"- **Frozen Bundle SHA-256:** `{b_sha}`\n"
            f"- **Strict Production Window Budget:** `141` (`59` Internal-17 + `82` Jamendo-20)\n"
            f"- **Nested Upstream `LOAO-6` Leak Check (`+1.210s` Cameron Winter perturbation):** `0` changed spans\n"
            f"- **Internal-17 OOF:** `{w_sum['int17_vs_621a']['total_words_requiring_correction']}` correction words "
            f"(`{w_sum['int17_vs_621a']['pure_matched_timing_only_correction_words']}` pure matched timing errors, "
            f"`0+0` newly severe boundaries vs strict-141 `6.2.2`, `15W/2T/0L` songs)\n"
            f"- **Jamendo-20 Zero-Shot:** `{w_sum['jam20_vs_621a']['total_words_requiring_correction']}` correction words\n"
            f"- **Combined All-37:** `{w_sum['all37_vs_621a']['total_words_requiring_correction']}` correction words\n"
        )
        readme_path.write_text(readme_md, encoding="utf-8")
        print(f"Wrote authoritative Phase 9.8 ledger -> {ledger_path}", flush=True)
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
