#!/usr/bin/env python3
"""Phase 9.1 — Write-Once 37-Song Learned Conformal Refiner & 4-Ceiling Benchmark (`8,873` Words).

Evaluates the transition from hand-crafted rules (`Phase 8.2`) to learned multi-family conformal
refinement (`Phase 9.1`: `SingingCTCTrellis` + `LOAO-13` Dual-Head Logistic & Inner-LOAO Conformal
Abstention) across all 37 cached songs (`0` GPU calls):

- **Internal-17 (`3,180` matched / `3,396` ref words across `13` distinct artist folds):**
  Evaluated strictly **out-of-fold under Leave-One-Artist-Out (`LOAO-13`)** so neither feature
  scalers, logistic weights, nor conformal thresholds ever see the evaluated artist!
- **External Jamendo-20 (`5,693` matched words across `20` unseen external artists):**
  Evaluated **100% zero-shot** using the frozen `evals/models/phase91_learned_refiner_frozen.json`
  bundle trained exclusively on Internal-17 (`jamendolyrics_used_in_training == False`).
- **4-Ceiling & 5-Tier Song Perfection Diagnostics (`Phase 9.0`):**
  Computes `Transcript Completeness`, `Candidate Generation Oracle` (before vs after adding
  `SingingCTCTrellis`), `Selection vs Generation Gap`, and `Internal-vs-External Generalization`,
  plus Astra's 5-tier song perfection histogram across all arms.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import marshal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

P55_RAW_CACHE_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase55_cohere_benchmark" / "cohere_nano_raw_29songs.json"
)
P56_COHERE_CACHE_PATH = (
    REPO_ROOT
    / "evals"
    / "runs"
    / "phase56_phrase_repair"
    / "cohere_nano_phase56_audio_parity_and_windows.json"
)
PHASE54_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json"
PHASE591_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase591_two_stage_selector_frozen.json"
PHASE91_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase91_learned_refiner_frozen.json"
PHASE82_REF_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase82_micro_seams" / "phase82_ledger.json"
)

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase91_learned_refiner"
LEDGER_PATH = OUT_DIR / "phase91_ledger.json"
README_PATH = OUT_DIR / "README.md"
MANIFEST_PATH = OUT_DIR / "experiment_manifest.json"
_CORPUS_MEMO: dict[str, Any] | None = None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_text_exclusive(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(payload)


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _lvl_dist(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b), 250)
    return sum(abs(a[i] - b[i]) for i in range(n)) / max(1, n)


def _load_corpus_and_baselines(p_cache: Any) -> dict[str, Any]:
    global _CORPUS_MEMO
    if _CORPUS_MEMO is not None:
        return _CORPUS_MEMO
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring
    from run_phase52_p4_selector_benchmark import (
        DEV_ANC_PATH,
        DEV_COLD_PATH,
        EXT_CORPUS_PATH,
        JAMENDO_CACHE_DIR,
        JAMENDO_PRED_PATH,
        LOCAL_LIBRARY,
        POST_FREEZE_CORPUS_DIR,
        POST_GOLDEN_DIR,
        _fetch_jamendo_verified_clip_dict,
        _find_jamendo_song_dir,
    )

    from deepcuts.acoustic_signals import TrackAcousticProfile
    from deepcuts.candidates import _lines_nearly_identical, generate_song_line_candidates
    from deepcuts.corrections import load_external_singing_supervision
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.intra_phrase_fusion import (
        run_phase62_intraphrase_fusion,
        select_phase62_disagreement_windows,
    )
    from deepcuts.models import Line
    from deepcuts.phase72_rescue import run_phase72_post_fusion_rescue
    from deepcuts.phase82_micro_seams import run_phase82_micro_seam_refinement
    from deepcuts.phrase_repair import (
        dict_lines_to_models,
        extract_unambiguous_asr_cues_for_lines,
        run_canonical_phase59_post_selector_recipe,
        sanitize_free_transcript_chunks,
        select_phase59_disagreement_windows,
    )
    from deepcuts.research_harness import (
        compute_song_audio_fingerprint,
        run_authoritative_selector_loao_cv,
        sha256_canonical_json,
    )
    from deepcuts.selector import FrozenSelectorBundle, build_multi_candidate_song_graph
    from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song
    from deepcuts.stages.align import find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import VocalFeatures

    p54_bundle, _ = FrozenSelectorBundle.load(PHASE54_FROZEN_PATH, verify_code_sha=False)
    FrozenSelectorBundle.load(PHASE591_FROZEN_PATH, verify_code_sha=True)
    cfg_54 = dict(p54_bundle.generator_config)

    p55_cache = json.loads(P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
    p56_cache = json.loads(P56_COHERE_CACHE_PATH.read_text("utf-8"))
    parity_5 = p56_cache["audio_parity_5track_full_songs"]
    win_by_song = p56_cache["disputed_island_windows_by_song"]
    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]
    ext_examples, _ = load_external_singing_supervision(EXT_CORPUS_PATH)

    all_cached_profs: list[tuple[float, TrackAcousticProfile]] = []
    all_cached_vfs: list[tuple[float, VocalFeatures]] = []
    vf_by_path: dict[str, VocalFeatures] = {}

    def _ensure_marshal_index_loaded() -> None:
        if all_cached_profs:
            return
        for mp in sorted(p_cache._versioned_dir.rglob("*.marshal")):
            st = mp.stat()
            obj = marshal.loads(mp.read_bytes())
            d = obj.get("data", {})
            if "eff_db" in d:
                all_cached_profs.append((st.st_mtime, TrackAcousticProfile(**d)))
            elif "has_vad" in d:
                all_cached_vfs.append((st.st_mtime, VocalFeatures(**d)))

    def _recover_jamendo_from_marshal_cache(dur: float):
        _ensure_marshal_index_loaded()
        tol = 0.02
        mps = sorted(
            [(mt, p) for mt, p in all_cached_profs if abs(float(p.duration) - dur) < tol],
            key=lambda x: x[0],
        )
        if not mps:
            tol = 0.05
            mps = sorted(
                [(mt, p) for mt, p in all_cached_profs if abs(float(p.duration) - dur) < tol],
                key=lambda x: x[0],
            )
        mvfs = sorted(
            [
                (mt, v)
                for mt, v in all_cached_vfs
                if abs(float(v.duration) - dur) < tol and not v.has_vad and not v.has_f0
            ],
            key=lambda x: x[0],
        )
        bp_no = next(p for _, p in mps if not any(p.f0_voiced) and not p.ctc_char_log_posteriors)
        bp_ctc_list = [
            p for _, p in mps if not any(p.f0_voiced) and bool(p.ctc_char_log_posteriors)
        ]
        mvfs_scored = sorted(mvfs, key=lambda x: _lvl_dist(x[1].levels_db, bp_no.levels_db))
        bf = mvfs_scored[0][1]
        lf = mvfs_scored[1][1]
        gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
        raw_cs = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
        c_spans = [] if gut else list(raw_cs)
        bp_ctc = bp_ctc_list[-1] if ((not gut or raw_cs) and bp_ctc_list) else None
        lp_cands = [p for _, p in mps if any(p.f0_voiced) and not p.ctc_char_log_posteriors]
        lp = (
            min(lp_cands, key=lambda p: _lvl_dist(p.levels_db, lf.levels_db))
            if (not gut and lp_cands)
            else None
        )
        f0_ctc_profs = [p for _, p in mps if any(p.f0_voiced) and bool(p.ctc_char_log_posteriors)]
        prof = f0_ctc_profs[0]
        u_prof = f0_ctc_profs[-1] if (raw_cs and f0_ctc_profs) else None
        p_cache.profile_hits += (
            1
            + int(bp_no is not None)
            + int(bp_ctc is not None)
            + int(lp is not None)
            + int(u_prof is not None)
        )
        p_cache.feature_hits += 2
        return prof, lp, bp_ctc, bp_no, u_prof, lf, bf, c_spans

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
            vf_by_path[str(l_wav)] = lf
            vf_by_path[str(b_wav)] = bf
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
    input_fps_all: dict[str, str] = {}
    audio_fps_by_song: dict[str, dict[str, str]] = {}

    for wp in sorted(glob.glob(str(REPO_ROOT / "evals" / "word_clips" / "*.json"))):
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
        afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
        audio_fps_by_song[canon] = afp
        input_fps_all[canon] = sha256_canonical_json(
            {"audio": afp, "cold": cold_dev[raw_name]["lines"], "anc": anc_dev[raw_name]["lines"]}
        )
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
            "slug_proj": None,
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
        ("sweet_trip_dsco_snapshot.json", "dsco_transcribed.json", "Sweet Trip - Dsco", True),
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
        afp = compute_song_audio_fingerprint(sd, use_raw_roformer=use_raw)
        audio_fps_by_song[canon] = afp
        input_fps_all[canon] = sha256_canonical_json(
            {"audio": afp, "cold": sdoc["cold_lines"], "anc": sdoc["anchored_lines"]}
        )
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
            "slug_proj": None,
        }

    for slug, tag, gname in [
        ("salem_sisters", 57, "salem_sisters_transcribed.json"),
        ("radiation", 58, "radiation_transcribed.json"),
    ]:
        fdoc = json.loads(
            (
                REPO_ROOT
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
        c_list = c_raw["lines"] if isinstance(c_raw, dict) else c_raw
        a_list = a_raw["lines"] if isinstance(a_raw, dict) else a_raw
        c_lns = [Line.model_validate(x) for x in c_list]
        a_lns = [Line.model_validate(x) for x in a_list]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
        audio_fps_by_song[canon] = afp
        input_fps_all[canon] = sha256_canonical_json({"audio": afp, "cold": c_list, "anc": a_list})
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
            "slug_proj": None,
        }

    graphs_11 = []
    for sname, m in int11.items():
        p54 = generate_song_line_candidates(
            m["cold"],
            m["anc"],
            m["prof"],
            backing_profile=m["cand_back_prof"],
            has_machine_anchors=bool(m["has_anc"]),
            **cfg_54,
        )
        graphs_11.append(
            build_multi_candidate_song_graph(
                sname, p54, m["prof"], has_machine_anchors=bool(m["has_anc"])
            )
        )
    cv_loao7 = run_authoritative_selector_loao_cv(
        graphs_11,
        {g.song: int11[g.song]["prof"] for g in graphs_11},
        {g.song: int11[g.song]["clip"] for g in graphs_11},
        external_examples=ext_examples,
    )

    sealed_12_14: dict[str, dict[str, Any]] = {}
    base591_12_14: dict[str, list[Line]] = {}
    winids_12_14: dict[str, set[str]] = {}
    for slug, gname in [
        ("girl", "girl_official.json"),
        ("losing_tennessee", "losing_tennessee_transcribed.json"),
        ("christmas_will_break_your_heart", "christmas_will_break_your_heart_transcribed.json"),
    ]:
        fdoc = json.loads(
            (
                REPO_ROOT / "evals" / "runs" / "phase61_blind_freeze" / f"{slug}_blind_freeze.json"
            ).read_text("utf-8")
        )
        gdoc = json.loads((POST_GOLDEN_DIR / gname).read_text("utf-8"))
        canon = str(gdoc["song"])
        sd = LOCAL_LIBRARY / canon
        prof = p_cache.get_or_extract_label_free_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        lp, bp_ctc, _bp_no, u_prof, lf_lvl, lf_fs, c_spans = _extract_aux(sd, False)
        p59_raw = fdoc["frozen_arms"]["p59_production_review_only"]
        s591 = [
            Line.model_validate(x)
            for x in (p59_raw["lines"] if isinstance(p59_raw, dict) else p59_raw)
        ]
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        full_nano_m = dict_lines_to_models(
            fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
        )
        all_cw = fdoc["cohere_raw_outputs"]["all_candidate_windows"]
        sp2_ids = set(fdoc["cohere_compute_and_windowing"].get("selective_p2_window_ids", []))
        p59_extra = {
            str(w["window_id"])
            for w in select_phase59_disagreement_windows(all_cw, s591, full_nano_m)
        }
        afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
        audio_fps_by_song[canon] = afp
        input_fps_all[canon] = sha256_canonical_json(
            {"audio": afp, "freeze": fdoc["freeze_payload_sha256"]}
        )
        c_raw = fdoc["frozen_arms"]["cold"]
        a_raw = fdoc["frozen_arms"]["anchored"]
        base591_12_14[canon] = s591
        winids_12_14[canon] = sp2_ids | p59_extra
        sealed_12_14[canon] = {
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": [
                Line.model_validate(x)
                for x in (c_raw["lines"] if isinstance(c_raw, dict) else c_raw)
            ],
            "anc": [
                Line.model_validate(x)
                for x in (a_raw["lines"] if isinstance(a_raw, dict) else a_raw)
            ],
            "full_nano": full_nano_m,
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": all_cw,
            "use_raw": False,
            "slug_proj": None,
        }

    sealed_15_17: dict[str, dict[str, Any]] = {}
    base591_15_17: dict[str, list[Line]] = {}
    winids_15_17: dict[str, set[str]] = {}
    for slug, gname in [
        ("lottery_noises", "lottery_noises_transcribed.json"),
        ("play", "play_transcribed.json"),
        ("sleep_the_clock_around", "sleep_the_clock_around_transcribed.json"),
    ]:
        fdoc = json.loads(
            (
                REPO_ROOT / "evals" / "runs" / "phase621_blind_freeze" / f"{slug}_blind_freeze.json"
            ).read_text("utf-8")
        )
        gdoc = json.loads((POST_GOLDEN_DIR / gname).read_text("utf-8"))
        canon = str(gdoc["song"])
        sd = LOCAL_LIBRARY / canon
        prof = p_cache.get_or_extract_label_free_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        lp, bp_ctc, _bp_no, u_prof, lf_lvl, lf_fs, c_spans = _extract_aux(sd, False)
        p59_raw = fdoc["frozen_arms"]["p59_production_review_only"]
        s591 = [
            Line.model_validate(x)
            for x in (p59_raw["lines"] if isinstance(p59_raw, dict) else p59_raw)
        ]
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        full_nano_m = dict_lines_to_models(
            fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
        )
        all_cw = fdoc["cohere_raw_outputs"]["all_candidate_windows"]
        sp2_ids = set(fdoc["cohere_compute_and_windowing"].get("selective_p2_window_ids", []))
        p59_extra = {
            str(w["window_id"])
            for w in select_phase59_disagreement_windows(all_cw, s591, full_nano_m)
        }
        afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
        audio_fps_by_song[canon] = afp
        input_fps_all[canon] = sha256_canonical_json(
            {"audio": afp, "freeze": fdoc["freeze_payload_sha256"]}
        )
        c_raw = fdoc["frozen_arms"]["cold"]
        a_raw = fdoc["frozen_arms"]["anchored"]
        base591_15_17[canon] = s591
        winids_15_17[canon] = sp2_ids | p59_extra
        sealed_15_17[canon] = {
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": [
                Line.model_validate(x)
                for x in (c_raw["lines"] if isinstance(c_raw, dict) else c_raw)
            ],
            "anc": [
                Line.model_validate(x)
                for x in (a_raw["lines"] if isinstance(a_raw, dict) else a_raw)
            ],
            "full_nano": full_nano_m,
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": all_cw,
            "use_raw": False,
            "slug_proj": slug,
        }

    jam20: dict[str, dict[str, Any]] = {}
    sel_54_jam: dict[str, list[Line]] = {}
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = REPO_ROOT / ".cache" / "jamendolyrics_en_word_annotations"
    ann_cache.mkdir(parents=True, exist_ok=True)
    for legacy_dir in (
        JAMENDO_CACHE_DIR / "eval_word_annotations_readonly",
        JAMENDO_CACHE_DIR / "raw_lyrics",
    ):
        if legacy_dir.exists():
            for src_f in legacy_dir.iterdir():
                dst_f = ann_cache / src_f.name
                if src_f.is_file() and not dst_f.exists():
                    dst_f.write_bytes(src_f.read_bytes())
    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist, title = str(tr["artist"]), str(tr["title"])
        sname = f"{artist} - {title}"
        sd = (_find_jamendo_song_dir(j_lib, artist, title) if j_lib.exists() else None) or (
            j_lib / sname
        )
        if (sd / "stems" / "vocals.wav").exists():
            prof = p_cache.get_or_extract_label_free_profile(
                sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
            )
            assert prof is not None
            lp, bp_ctc, bp_no, u_prof, lf_lvl, lf_fs, c_spans = _extract_aux(sd, False)
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
        else:
            prof, lp, bp_ctc, bp_no, u_prof, lf, bf, c_spans = _recover_jamendo_from_marshal_cache(
                float(tr["duration_s"])
            )
            vf_by_path[str(sd / "stems" / "lead.wav")] = lf
            vf_by_path[str(sd / "stems" / "backing.wav")] = bf
            lf_lvl, lf_fs = lf.levels_db, lf.frame_s
            afp = {
                "cached_profile_sha256": sha256_canonical_json(
                    {
                        "dur": round(float(prof.duration), 6),
                        "bfloor": round(float(prof.breath_floor_db), 4),
                        "n_frames": prof.num_frames,
                    }
                )
            }
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        cdoc = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)
        raw_entry = p55_cache[sname]
        full_nano = dict_lines_to_models(
            raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
        )
        asr_doc = raw_entry["cohere_verbatim_asr_10ms"]
        pre_wins = win_by_song.get(sname, [])
        audio_fps_by_song[sname] = afp
        input_fps_all[sname] = sha256_canonical_json({"audio": afp, "cold": tr["cold_lines"]})

        p54 = generate_song_line_candidates(
            c_lns, dup_anc, prof, backing_profile=bp_no, has_machine_anchors=False, **cfg_54
        )
        g54 = build_multi_candidate_song_graph(sname, p54, prof, has_machine_anchors=False)
        sel_54_jam[sname] = p54_bundle.selector.predict(g54, prof).selected_lines
        jam20[sname] = {
            "dir": sd,
            "clip": cdoc,
            "prof": prof,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "lf_levels": lf_lvl,
            "lf_fs": lf_fs,
            "choir_spans": c_spans,
            "cold": c_lns,
            "anc": dup_anc,
            "full_nano": full_nano,
            "asr_doc": asr_doc,
            "pre_wins": pre_wins,
            "use_raw": False,
            "slug_proj": None,
        }

    def _run_591_with_window_ids(
        sel_map: dict[str, list[Line]], meta_map: dict[str, dict[str, Any]]
    ) -> tuple[dict[str, list[Line]], dict[str, set[str]]]:
        import deepcuts.dual_lane as dl_mod
        import deepcuts.stages.align.islands as islands_mod

        orig_evf = islands_mod.extract_vocal_features
        orig_dl_evf = getattr(dl_mod, "extract_vocal_features", None)

        def _cached_evf(wav_p: Path, *, use_vad: bool = False, use_f0: bool = False):
            if str(wav_p) in vf_by_path and not use_vad and not use_f0:
                return vf_by_path[str(wav_p)]
            return p_cache.get_or_extract_vocal_features(wav_p, use_vad=use_vad, use_f0=use_f0)

        islands_mod.extract_vocal_features = _cached_evf  # type: ignore[assignment]
        if orig_dl_evf is not None:
            dl_mod.extract_vocal_features = _cached_evf  # type: ignore[assignment]
        try:
            out_lns: dict[str, list[Line]] = {}
            out_wids: dict[str, set[str]] = {}
            for sname, s_lns in sel_map.items():
                m = meta_map[sname]
                sd: Path = m["dir"]
                use_raw = bool(m["use_raw"])
                res = run_canonical_phase59_post_selector_recipe(
                    s_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    m["prof"],
                    song_dir_root=sd,
                    precomputed_window_results=m["pre_wins"],
                    lead_wav_override=(sd / "stems" / "lead.roformer_raw.wav") if use_raw else None,
                    backing_wav_override=(sd / "stems" / "backing.roformer_raw.wav")
                    if use_raw
                    else None,
                    precomputed_lead_profile=m["dl_lead_prof"],
                    precomputed_backing_profile=m["dl_back_prof"],
                    precomputed_ungated_profile=m["ungated_prof"],
                    phase59_phrase_mode="review_only",
                    enrich_alt_interior_holds=True,
                )
                out_lns[sname] = res.lines
                out_wids[sname] = set(res.p57_bundle.selected_window_ids) | set(
                    res.phase59_selected_window_ids
                )
            return (out_lns, out_wids)
        finally:
            islands_mod.extract_vocal_features = orig_evf  # type: ignore[assignment]
            if orig_dl_evf is not None:
                dl_mod.extract_vocal_features = orig_dl_evf  # type: ignore[assignment]

    base591_11, winids_11 = _run_591_with_window_ids(
        dict(cv_loao7["selected_lines_by_song"]), int11
    )
    base591_jam, winids_jam = _run_591_with_window_ids(sel_54_jam, jam20)

    all_meta = {**int11, **sealed_12_14, **sealed_15_17, **jam20}
    all_base591 = {**base591_11, **base591_12_14, **base591_15_17, **base591_jam}
    all_winids = {**winids_11, **winids_12_14, **winids_15_17, **winids_jam}

    unproj_621a: dict[str, list[Line]] = {}
    unproj_72ab: dict[str, list[Line]] = {}
    unproj_82ab: dict[str, list[Line]] = {}
    sel_wins_map: dict[str, list[dict[str, Any]]] = {}
    cues_proj_map: dict[str, list[list[float | None]]] = {}
    cand_arms_before_91a: dict[str, dict[str, list[Line]]] = {}
    cand_arms_after_91a: dict[str, dict[str, list[Line]]] = {}

    for sname, b591 in sorted(all_base591.items()):
        m = all_meta[sname]
        cand_wins = list(m["pre_wins"] or [])
        p59_ids = set(all_winids[sname])
        p621_specs = select_phase62_disagreement_windows(
            cand_wins, b591, m["full_nano"], profile=m["prof"], asr_doc=m["asr_doc"]
        )
        union_ids = p59_ids | {str(w["window_id"]) for w in p621_specs if w.get("window_id")}
        sel_wins = [w for w in cand_wins if str(w.get("window_id", "")) in union_ids]
        sel_wins_map[sname] = sel_wins

        r621a = run_phase62_intraphrase_fusion(
            b591,
            m["full_nano"],
            m["asr_doc"],
            sel_wins,
            m["prof"],
            candidate_windows=cand_wins,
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
            candidate_windows=cand_wins,
            enable_82a_seams=True,
            enable_82b_releases=True,
        )
        unproj_621a[sname] = r621a.lines
        unproj_72ab[sname] = r72ab.lines
        unproj_82ab[sname] = r82ab.lines

        raw_chunks = list((m["asr_doc"] or {}).get("chunks") or [])
        clean_c, _ = sanitize_free_transcript_chunks(raw_chunks)
        cues_u = extract_unambiguous_asr_cues_for_lines(r72ab.lines, clean_c) if clean_c else None
        vit_b = generate_singing_ctc_viterbi_song(r72ab.lines, m["prof"], asr_cues=cues_u)
        vit_n = generate_singing_ctc_viterbi_song(m["full_nano"], m["prof"], asr_cues=cues_u)

        sp = m["slug_proj"]
        arms_b = {
            "cold": project_freeze_lines_for_scoring(sp, m["cold"]) if sp else m["cold"],
            "anchored": project_freeze_lines_for_scoring(sp, m["anc"]) if sp else m["anc"],
            "phase72ab": project_freeze_lines_for_scoring(sp, r72ab.lines) if sp else r72ab.lines,
            "cohere_nano": project_freeze_lines_for_scoring(sp, m["full_nano"])
            if sp
            else m["full_nano"],
        }
        cand_arms_before_91a[sname] = arms_b
        cand_arms_after_91a[sname] = {
            **arms_b,
            "singing_ctc_base": project_freeze_lines_for_scoring(sp, vit_b) if sp else vit_b,
            "singing_ctc_nano": project_freeze_lines_for_scoring(sp, vit_n) if sp else vit_n,
        }
        if not sp and cues_u is not None:
            cues_proj_map[sname] = cues_u

    _CORPUS_MEMO = {
        "int11": int11,
        "sealed_12_14": sealed_12_14,
        "sealed_15_17": sealed_15_17,
        "jam20": jam20,
        "all_meta": all_meta,
        "unproj_621a": unproj_621a,
        "unproj_72ab": unproj_72ab,
        "unproj_82ab": unproj_82ab,
        "sel_wins_map": sel_wins_map,
        "input_fps_all": input_fps_all,
        "audio_fps_by_song": audio_fps_by_song,
        "cand_arms_before_91a": cand_arms_before_91a,
        "cand_arms_after_91a": cand_arms_after_91a,
        "cues_proj_map": cues_proj_map,
    }
    return _CORPUS_MEMO


def freeze_phase91_bundle() -> tuple[str, dict[str, Any]]:
    """Explicit model promotion/freezing step (outside ReadOnlyBenchmarkGuard): train strictly on
    Internal-17 (`13` artist folds, zero Jamendo exposure) and write `PHASE91_FROZEN_PATH`.
    """
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

    from deepcuts.learned_refiner import (
        ONSET_FEATURE_NAMES,
        RELEASE_FEATURE_NAMES,
        FrozenLearnedRefinerBundle,
        apply_learned_refiner_to_song,
        build_supervised_refiner_examples_for_song,
        fit_conformal_dual_head_model,
    )
    from deepcuts.research_harness import (
        ContentAddressedProfileCache,
        canonical_artist_fold,
        score_authoritative_alignment_corpus,
        verify_locked_historical_bundles,
    )

    verify_locked_historical_bundles(REPO_ROOT)
    p_cache = ContentAddressedProfileCache(enabled=True)
    data = _load_corpus_and_baselines(p_cache)
    int17_keys = sorted({**data["int11"], **data["sealed_12_14"], **data["sealed_15_17"]}.keys())

    all_onset_exs: list[dict[str, Any]] = []
    all_rel_exs: list[dict[str, Any]] = []
    for sname in int17_keys:
        m = data["all_meta"][sname]
        af = canonical_artist_fold(sname)
        sp = m["slug_proj"]
        b72 = data["unproj_72ab"][sname]
        proj_b = project_freeze_lines_for_scoring(sp, b72) if sp else None
        o_ex, r_ex = build_supervised_refiner_examples_for_song(
            sname,
            af,
            b72,
            m["full_nano"],
            m["asr_doc"],
            data["sel_wins_map"][sname],
            m["prof"],
            m["clip"],
            candidate_windows=m["pre_wins"],
            projected_base_lines=proj_b,
        )
        all_onset_exs.extend(o_ex)
        all_rel_exs.extend(r_ex)

    artists = sorted({canonical_artist_fold(s) for s in int17_keys})
    oof_preds: dict[str, Any] = {}
    for held_artist in artists:
        tr_on = [e for e in all_onset_exs if e["artist_fold"] != held_artist]
        tr_rel = [e for e in all_rel_exs if e["artist_fold"] != held_artist]
        m_on = fit_conformal_dual_head_model(tr_on, ONSET_FEATURE_NAMES, l2_reg=16.0)
        m_rel = fit_conformal_dual_head_model(tr_rel, RELEASE_FEATURE_NAMES, l2_reg=16.0)
        for sname in int17_keys:
            if canonical_artist_fold(sname) != held_artist:
                continue
            m = data["all_meta"][sname]
            sp = m["slug_proj"]
            res = apply_learned_refiner_to_song(
                data["unproj_72ab"][sname],
                m["full_nano"],
                m["asr_doc"],
                data["sel_wins_map"][sname],
                m["prof"],
                (m_on, m_rel),
                candidate_windows=m["pre_wins"],
            )
            oof_preds[sname] = project_freeze_lines_for_scoring(sp, res.lines) if sp else res.lines

    clips_17 = {k: data["all_meta"][k]["clip"] for k in int17_keys}
    ctrl_72 = {
        k: (
            project_freeze_lines_for_scoring(
                data["all_meta"][k]["slug_proj"], data["unproj_72ab"][k]
            )
            if data["all_meta"][k]["slug_proj"]
            else data["unproj_72ab"][k]
        )
        for k in int17_keys
    }
    sc_oof = score_authoritative_alignment_corpus(
        oof_preds, clips_17, control_preds_by_song=ctrl_72
    )

    full_on = fit_conformal_dual_head_model(all_onset_exs, ONSET_FEATURE_NAMES, l2_reg=16.0)
    full_rel = fit_conformal_dual_head_model(all_rel_exs, RELEASE_FEATURE_NAMES, l2_reg=16.0)
    bundle = FrozenLearnedRefinerBundle(
        schema_version=1,
        model_id="phase91_loao13_conformal_boundary_and_release_refiner_v1",
        trained_song_count=len(int17_keys),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        onset_model=full_on,
        release_model=full_rel,
        oof_cv_summary={
            "protocol": "loao_13fold_internal_17",
            "matched_words": sc_oof["matched_words"],
            "onsets_100ms_hits": sc_oof["onsets_100ms_hits"],
            "onsets_gained_vs_72ab": sc_oof["onsets_gained"],
            "onsets_lost_vs_72ab": sc_oof["onsets_lost"],
            "releases_100ms_hits": sc_oof["releases_100ms_hits"],
            "releases_gained_vs_72ab": sc_oof["releases_gained"],
            "releases_lost_vs_72ab": sc_oof["releases_lost"],
            "both_100ms_hits": sc_oof["both_100ms_hits"],
            "correction_words_removed_vs_72ab": sc_oof["correction_words_removed"],
            "correction_words_created_vs_72ab": sc_oof["correction_words_created"],
            "severe_onsets_created": sc_oof["severe_onsets_created"],
            "severe_releases_created": sc_oof["severe_releases_created"],
        },
    )
    b_sha = bundle.save(PHASE91_FROZEN_PATH)
    _, ver_sha = FrozenLearnedRefinerBundle.load(PHASE91_FROZEN_PATH)
    assert b_sha == ver_sha
    return (b_sha, bundle.oof_cv_summary)


def run_benchmark(*, write_outputs: bool = True) -> dict[str, Any]:
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

    from deepcuts.ceiling_diagnostics import (
        compare_internal_vs_external_generalization,
        compute_four_ceiling_diagnostic,
    )
    from deepcuts.learned_refiner import (
        ONSET_FEATURE_NAMES,
        RELEASE_FEATURE_NAMES,
        FrozenLearnedRefinerBundle,
        apply_learned_refiner_to_song,
        build_supervised_refiner_examples_for_song,
        fit_conformal_dual_head_model,
    )
    from deepcuts.research_harness import (
        ContentAddressedProfileCache,
        ReadOnlyBenchmarkGuard,
        assert_matched_experiment_protocol,
        build_immutable_experiment_manifest,
        build_loao_protocol_spec,
        canonical_artist_fold,
        score_authoritative_alignment_corpus,
        verify_locked_historical_bundles,
        write_immutable_experiment_manifest,
    )

    if write_outputs:
        for out_p in (LEDGER_PATH, README_PATH, MANIFEST_PATH):
            if out_p.exists():
                raise FileExistsError(
                    f"Write-once Phase 9.1 artifact already exists (refusing overwrite): {out_p}"
                )

    t0 = time.perf_counter()
    p_cache = ContentAddressedProfileCache(enabled=True)
    p82_ref = json.loads(PHASE82_REF_LEDGER_PATH.read_text("utf-8"))

    with ReadOnlyBenchmarkGuard():
        verify_locked_historical_bundles(REPO_ROOT)
        frozen_p91, frozen_p91_sha = FrozenLearnedRefinerBundle.load(PHASE91_FROZEN_PATH)
        assert frozen_p91.jamendolyrics_used_in_training is False

        data = _load_corpus_and_baselines(p_cache)
        all_meta = data["all_meta"]
        int17_keys = sorted(
            {**data["int11"], **data["sealed_12_14"], **data["sealed_15_17"]}.keys()
        )
        jam20_keys = sorted(data["jam20"].keys())

        # 1) Strict Out-of-Fold LOAO-13 on Internal-17
        all_onset_exs: list[dict[str, Any]] = []
        all_rel_exs: list[dict[str, Any]] = []
        for sname in int17_keys:
            m = all_meta[sname]
            af = canonical_artist_fold(sname)
            sp = m["slug_proj"]
            b72 = data["unproj_72ab"][sname]
            proj_b = project_freeze_lines_for_scoring(sp, b72) if sp else None
            o_ex, r_ex = build_supervised_refiner_examples_for_song(
                sname,
                af,
                b72,
                m["full_nano"],
                m["asr_doc"],
                data["sel_wins_map"][sname],
                m["prof"],
                m["clip"],
                candidate_windows=m["pre_wins"],
                projected_base_lines=proj_b,
            )
            all_onset_exs.extend(o_ex)
            all_rel_exs.extend(r_ex)

        artists_13 = sorted({canonical_artist_fold(s) for s in int17_keys})
        unproj_91: dict[str, Any] = {}
        onset_edits_log: list[dict[str, Any]] = []
        release_edits_log: list[dict[str, Any]] = []

        for held_artist in artists_13:
            tr_on = [e for e in all_onset_exs if e["artist_fold"] != held_artist]
            tr_rel = [e for e in all_rel_exs if e["artist_fold"] != held_artist]
            m_on = fit_conformal_dual_head_model(tr_on, ONSET_FEATURE_NAMES, l2_reg=16.0)
            m_rel = fit_conformal_dual_head_model(tr_rel, RELEASE_FEATURE_NAMES, l2_reg=16.0)
            for sname in int17_keys:
                if canonical_artist_fold(sname) != held_artist:
                    continue
                m = all_meta[sname]
                res = apply_learned_refiner_to_song(
                    data["unproj_72ab"][sname],
                    m["full_nano"],
                    m["asr_doc"],
                    data["sel_wins_map"][sname],
                    m["prof"],
                    (m_on, m_rel),
                    candidate_windows=m["pre_wins"],
                )
                unproj_91[sname] = res.lines
                for ed in res.applied_onset_edits:
                    onset_edits_log.append({"song": sname, "regime": "loao13_oof", **ed})
                for rx in res.applied_release_edits:
                    release_edits_log.append({"song": sname, "regime": "loao13_oof", **rx})

        # 2) Strict Zero-Shot Out-of-Domain Evaluation on External Jamendo-20 using frozen Internal-17 bundle
        for sname in jam20_keys:
            m = all_meta[sname]
            res_j = apply_learned_refiner_to_song(
                data["unproj_72ab"][sname],
                m["full_nano"],
                m["asr_doc"],
                data["sel_wins_map"][sname],
                m["prof"],
                frozen_p91,
                candidate_windows=m["pre_wins"],
            )
            unproj_91[sname] = res_j.lines
            for ed in res_j.applied_onset_edits:
                onset_edits_log.append({"song": sname, "regime": "jamendo20_zeroshot", **ed})
            for rx in res_j.applied_release_edits:
                release_edits_log.append({"song": sname, "regime": "jamendo20_zeroshot", **rx})

        ctrl_621a_proj: dict[str, Any] = {}
        ctrl_72ab_proj: dict[str, Any] = {}
        rule_82ab_proj: dict[str, Any] = {}
        learned_91_proj: dict[str, Any] = {}
        for sname, m in sorted(all_meta.items()):
            sp = m["slug_proj"]
            ctrl_621a_proj[sname] = (
                project_freeze_lines_for_scoring(sp, data["unproj_621a"][sname])
                if sp
                else data["unproj_621a"][sname]
            )
            ctrl_72ab_proj[sname] = (
                project_freeze_lines_for_scoring(sp, data["unproj_72ab"][sname])
                if sp
                else data["unproj_72ab"][sname]
            )
            rule_82ab_proj[sname] = (
                project_freeze_lines_for_scoring(sp, data["unproj_82ab"][sname])
                if sp
                else data["unproj_82ab"][sname]
            )
            learned_91_proj[sname] = (
                project_freeze_lines_for_scoring(sp, unproj_91[sname]) if sp else unproj_91[sname]
            )

        all_protocol_specs: list[Any] = []

        def _score_cohort(
            name: str,
            song_keys: list[str],
            protocol_kind: str,
            ref82_key: str | None = None,
        ) -> dict[str, Any]:
            clips = {k: all_meta[k]["clip"] for k in song_keys}
            c621 = {k: ctrl_621a_proj[k] for k in song_keys}
            c72 = {k: ctrl_72ab_proj[k] for k in song_keys}
            r82 = {k: rule_82ab_proj[k] for k in song_keys}
            l91 = {k: learned_91_proj[k] for k in song_keys}

            sc_621 = score_authoritative_alignment_corpus(c621, clips)
            sc_72 = score_authoritative_alignment_corpus(c72, clips, control_preds_by_song=c621)
            sc_82_vs_72 = score_authoritative_alignment_corpus(
                r82, clips, control_preds_by_song=c72
            )
            sc_91_vs_72 = score_authoritative_alignment_corpus(
                l91, clips, control_preds_by_song=c72
            )
            sc_91_vs_82 = score_authoritative_alignment_corpus(
                l91, clips, control_preds_by_song=r82
            )
            sc_91_vs_621 = score_authoritative_alignment_corpus(
                l91, clips, control_preds_by_song=c621
            )

            if ref82_key is not None:
                ref_82 = p82_ref[ref82_key]["phase72ab_plus_82ab_vs_72ab"]
                assert sc_82_vs_72["onsets_100ms_hits"] == ref_82["onsets_100ms_hits"], (
                    ref82_key,
                    sc_82_vs_72["onsets_100ms_hits"],
                    ref_82["onsets_100ms_hits"],
                )
                assert sc_82_vs_72["releases_100ms_hits"] == ref_82["releases_100ms_hits"], (
                    ref82_key,
                    sc_82_vs_72["releases_100ms_hits"],
                    ref_82["releases_100ms_hits"],
                )

            fps = {k: data["input_fps_all"][k] for k in song_keys}
            spec_ctrl = build_loao_protocol_spec(
                f"{name}_phase621a_control",
                c621,
                clips,
                fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            for lbl, mp in [("72ab", c72), ("82ab_rules", r82), ("91_learned", l91)]:
                sp_p = build_loao_protocol_spec(
                    f"{name}_phase{lbl}",
                    mp,
                    clips,
                    fps,
                    protocol_kind=protocol_kind,  # type: ignore[arg-type]
                )
                assert_matched_experiment_protocol(spec_ctrl, sp_p)
                all_protocol_specs.append(sp_p)
            all_protocol_specs.append(spec_ctrl)

            cues_sub = {
                k: data["cues_proj_map"][k] for k in song_keys if k in data["cues_proj_map"]
            }
            diag_before_91a = compute_four_ceiling_diagnostic(
                r82,
                {k: data["cand_arms_before_91a"][k] for k in song_keys},
                clips,
                asr_cues_by_song=cues_sub,
            )
            diag_after_91 = compute_four_ceiling_diagnostic(
                l91,
                {
                    k: {**data["cand_arms_after_91a"][k], "phase91_learned": l91[k]}
                    for k in song_keys
                },
                clips,
                asr_cues_by_song=cues_sub,
            )

            ref_words = sum(
                sum(len(r.get("words", [])) for r in clips[k]["lines"]) for k in song_keys
            )
            return {
                "song_count": len(song_keys),
                "reference_words_total": ref_words,
                "matched_words": int(sc_621["matched_words"]),
                "phase621a_control": sc_621,
                "phase72ab_vs_621a": sc_72,
                "phase82ab_rules_vs_72ab": sc_82_vs_72,
                "phase91_learned_vs_72ab": sc_91_vs_72,
                "phase91_learned_vs_82ab_rules": sc_91_vs_82,
                "phase91_learned_vs_621a": sc_91_vs_621,
                "four_ceiling_before_91a": diag_before_91a,
                "four_ceiling_after_91": diag_after_91,
            }

        c_int17 = _score_cohort(
            "internal_17_loao13",
            int17_keys,
            "all34_loao10_plus_frozen20",
            "cohort_internal_17_pooled",
        )
        c_jam20 = _score_cohort(
            "external_jamendo_20_zeroshot",
            jam20_keys,
            "frozen_external_dev_20",
            "cohort_4_external_jamendo_20",
        )
        c_all37 = _score_cohort(
            "all_37_pooled",
            sorted(all_meta.keys()),
            "all34_loao10_plus_frozen20",
            "cohort_5_all_37_songs_pooled",
        )
        gen_cmp = compare_internal_vs_external_generalization(
            c_int17["four_ceiling_after_91"],
            c_jam20["four_ceiling_after_91"],
        )

        elapsed_s = round(time.perf_counter() - t0, 3)
        ctel = p_cache.telemetry_dict()
        manifest = build_immutable_experiment_manifest(
            experiment_id="phase91_learned_conformal_refiner_and_4ceiling_v1",
            hypothesis=(
                "Replacing hand-crafted Phase 8.2 scalar thresholds with SingingCTCTrellis (9.1A) + "
                "LOAO-13 Dual-Head Logistic & Inner-LOAO Conformal Refiner (9.1B) increases "
                "out-of-fold onset/release accuracy and generalizes zero-shot to External Jamendo-20 "
                "without creating severe onset errors."
            ),
            active_promoted_bundle_path=PHASE591_FROZEN_PATH,
            evaluated_bundle_paths=[PHASE54_FROZEN_PATH, PHASE591_FROZEN_PATH],
            protocol_specs=all_protocol_specs,
            audio_fingerprints_by_song=data["audio_fps_by_song"],
            cache_telemetry=ctel,
            benchmark_wall_clock_s=elapsed_s,
            outcome_decision="challenger_validated_loao13_and_zeroshot_jamendo20_retain_621a_default_pending_batch18_20",
            summary_metrics={
                "internal17_loao13_learned_vs_72ab": c_int17["phase91_learned_vs_72ab"],
                "internal17_loao13_learned_vs_82ab": c_int17["phase91_learned_vs_82ab_rules"],
                "jamendo20_zeroshot_learned_vs_72ab": c_jam20["phase91_learned_vs_72ab"],
                "jamendo20_zeroshot_learned_vs_82ab": c_jam20["phase91_learned_vs_82ab_rules"],
                "all37_learned_vs_621a": c_all37["phase91_learned_vs_621a"],
            },
        )

        ledger = {
            "phase": "9.0-9.1",
            "title": "4-Ceiling Diagnostic + Singing-CTC Viterbi Generator (9.1A) + LOAO-13 Learned Conformal Refiner (9.1B)",
            "git_head_at_run": _git_head_short(),
            "gpu_calls": 0,
            "read_only_benchmark": True,
            "phase82_exact_parity_verified": True,
            "jamendolyrics_training_excluded": True,
            "prospective_batch_18_20_untouched": True,
            "role_metadata_used_in_timing": False,
            "benchmark_wall_clock_s": elapsed_s,
            "frozen_learned_refiner_bundle": {
                "path": "evals/models/phase91_learned_refiner_frozen.json",
                "bundle_sha256": frozen_p91_sha,
                "trained_artist_fold_count": frozen_p91.trained_artist_fold_count,
                "onset_conformal_cfg": {
                    "risk_beta": frozen_p91.onset_model.risk_beta,
                    "utility_tau": frozen_p91.onset_model.utility_tau,
                    "max_risk_cap": frozen_p91.onset_model.max_risk_cap,
                },
                "release_conformal_cfg": {
                    "risk_beta": frozen_p91.release_model.risk_beta,
                    "utility_tau": frozen_p91.release_model.utility_tau,
                    "max_risk_cap": frozen_p91.release_model.max_risk_cap,
                },
            },
            "code_provenance": {
                "ceiling_diagnostics_py_sha256": _sha256_file(
                    REPO_ROOT / "src" / "deepcuts" / "ceiling_diagnostics.py"
                ),
                "singing_ctc_trellis_py_sha256": _sha256_file(
                    REPO_ROOT / "src" / "deepcuts" / "singing_ctc_trellis.py"
                ),
                "learned_refiner_py_sha256": _sha256_file(
                    REPO_ROOT / "src" / "deepcuts" / "learned_refiner.py"
                ),
                "benchmark_runner_py_sha256": _sha256_file(Path(__file__).resolve()),
            },
            "cache_telemetry": ctel,
            "cohort_internal_17_loao13": c_int17,
            "cohort_external_jamendo_20_zeroshot": c_jam20,
            "cohort_all_37_pooled": c_all37,
            "ceiling_3_generalization_summary": gen_cmp,
            "applied_onset_edits_count": len(onset_edits_log),
            "applied_release_edits_count": len(release_edits_log),
            "applied_onset_edits": onset_edits_log,
            "applied_release_edits": release_edits_log,
        }

    if write_outputs:
        write_immutable_experiment_manifest(manifest, MANIFEST_PATH, allow_overwrite=False)
        _write_text_exclusive(LEDGER_PATH, json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")

        def _fmt_cohort_table(cohort_obj: dict[str, Any]) -> str:
            s_621 = cohort_obj["phase621a_control"]
            s_72 = cohort_obj["phase72ab_vs_621a"]
            s_82 = cohort_obj["phase82ab_rules_vs_72ab"]
            s_91 = cohort_obj["phase91_learned_vs_72ab"]
            s_tot = cohort_obj["phase91_learned_vs_621a"]
            return (
                "| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Both @100ms | Words Needing Correction | Interventions | Severe Onsets (>1s) | Severe Releases (>1s) |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
                f"| `6.2.1A` (prod ctrl) | `{s_621['onsets_100ms_hits']}` (`{s_621['onsets_100ms_pct']}%`) | `baseline` | `{s_621['releases_100ms_hits']}` | `{s_621['both_100ms_hits']}` | `{s_621['total_words_requiring_correction']}` | `{s_621['total_intervention_clusters_requiring_correction']}` | `{s_621['onset_errors_gt_1s']}` | `{s_621['release_errors_gt_1s']}` |\n"
                f"| `+ 7.2A+B` | `{s_72['onsets_100ms_hits']}` (`{s_72['onsets_100ms_pct']}%`) | `+{s_72['onsets_gained']}/-{s_72['onsets_lost']} vs 6.2.1A` | `{s_72['releases_100ms_hits']}` | `{s_72['both_100ms_hits']}` | `{s_72['total_words_requiring_correction']}` | `{s_72['total_intervention_clusters_requiring_correction']}` | `{s_72['onset_errors_gt_1s']}` (`+{s_72['severe_onsets_created']}/-{s_72['severe_onsets_removed']}`) | `{s_72['release_errors_gt_1s']}` (`+{s_72['severe_releases_created']}/-{s_72['severe_releases_removed']}`) |\n"
                f"| `+ 8.2A+B` (hand rules) | `{s_82['onsets_100ms_hits']}` (`{s_82['onsets_100ms_pct']}%`) | `+{s_82['onsets_gained']}/-{s_82['onsets_lost']} vs 7.2A+B` | `{s_82['releases_100ms_hits']}` (`+{s_82['releases_gained']}/-{s_82['releases_lost']}`) | `{s_82['both_100ms_hits']}` | `{s_82['total_words_requiring_correction']}` (`-{s_82['correction_words_removed']}/+{s_82['correction_words_created']}`) | `{s_82['total_intervention_clusters_requiring_correction']}` | `{s_82['onset_errors_gt_1s']}` (`+{s_82['severe_onsets_created']}/-{s_82['severe_onsets_removed']}`) | `{s_82['release_errors_gt_1s']}` (`+{s_82['severe_releases_created']}/-{s_82['severe_releases_removed']}`) |\n"
                f"| **`+ 9.1` (LOAO-13 Learned)** | **`{s_91['onsets_100ms_hits']}` (`{s_91['onsets_100ms_pct']}%`)** | **`+{s_91['onsets_gained']}/-{s_91['onsets_lost']} vs 7.2A+B`** (`+{s_tot['onsets_gained']}/-{s_tot['onsets_lost']} vs 6.2.1A`) | **`{s_91['releases_100ms_hits']}`** (`+{s_91['releases_gained']}/-{s_91['releases_lost']}`) | **`{s_91['both_100ms_hits']}`** | **`{s_91['total_words_requiring_correction']}`** (`-{s_91['correction_words_removed']}/+{s_91['correction_words_created']}`) | **`{s_91['total_intervention_clusters_requiring_correction']}`** | **`{s_91['onset_errors_gt_1s']}`** (`+{s_91['severe_onsets_created']}/-{s_91['severe_onsets_removed']}`) | **`{s_91['release_errors_gt_1s']}`** (`+{s_91['severe_releases_created']}/-{s_91['severe_releases_removed']}`) |\n"
            )

        c1_37_b = c_all37["four_ceiling_before_91a"]["ceiling_1_candidate_generation_oracle"]
        c1_37_a = c_all37["four_ceiling_after_91"]["ceiling_1_candidate_generation_oracle"]
        readme = (
            f"# Phase 9.0–9.1 — 4-Ceiling Diagnostic, Singing-CTC Viterbi (`9.1A`), & `LOAO-13` Learned Conformal Refiner (`9.1B`)\n\n"
            f"- **Git HEAD at run:** `{ledger['git_head_at_run']}` · **GPU calls:** `0` · **Read-only guard:** `True` · **Jamendo training:** `False` · **Batch `#18–#20` untouched:** `True`\n"
            f"- **Frozen Refiner Bundle SHA-256:** `{frozen_p91_sha}` · **Production Default Preserved:** `AlignConfig.use_phase91_learned_refiner = False` (`6.2.1A` remains default pending unseen Batch `#18–#20`)\n\n"
            f"## 1. Internal-17 Strict Out-of-Fold `LOAO-13` (`3,180` Matched / `3,396` Ref Words)\n\n"
            f"{_fmt_cohort_table(c_int17)}\n"
            f"## 2. External Jamendo-20 Zero-Shot Out-of-Domain (`5,693` Matched Words, `0` Training Exposure)\n\n"
            f"{_fmt_cohort_table(c_jam20)}\n"
            f"## 3. All 37 Songs Pooled (`17` Internal `LOAO-13` OOF + `20` External Jamendo Zero-Shot = `8,873` Matched Words)\n\n"
            f"{_fmt_cohort_table(c_all37)}\n"
            f"## 4. Candidate Generation Oracle Lift (`Phase 9.1A` Singing-CTC+Pitch Viterbi across `8,873` Words)\n\n"
            f"- **Oracle `@100ms` Onsets:** `{c1_37_b['oracle_onsets_100ms_hits']}` (`{c1_37_b['oracle_onsets_100ms_pct']}%`) → **`{c1_37_a['oracle_onsets_100ms_hits']}` (`{c1_37_a['oracle_onsets_100ms_pct']}%`)**\n"
            f"- **Oracle `@100ms` Releases:** `{c1_37_b['oracle_releases_100ms_hits']}` (`{c1_37_b['oracle_releases_100ms_pct']}%`) → **`{c1_37_a['oracle_releases_100ms_hits']}` (`{c1_37_a['oracle_releases_100ms_pct']}%`)**\n"
            f"- **Oracle Zero-Edit Words:** `{c1_37_b['oracle_zero_edit_word_hits']}` (`{c1_37_b['oracle_zero_edit_word_pct']}%`) → **`{c1_37_a['oracle_zero_edit_word_hits']}` (`{c1_37_a['oracle_zero_edit_word_pct']}%`)**\n"
        )
        _write_text_exclusive(README_PATH, readme)

    return ledger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--freeze-bundle",
        action="store_true",
        help="Explicitly train and freeze evals/models/phase91_learned_refiner_frozen.json on Internal-17 before benchmarking",
    )
    ap.add_argument("--dry-run", action="store_true", help="Run read-only without writing ledger")
    args = ap.parse_args()
    if args.freeze_bundle:
        b_sha, oof_sum = freeze_phase91_bundle()
        print(f"[FROZEN BUNDLE] sha256={b_sha} oof={oof_sum}")
    ledger = run_benchmark(write_outputs=not args.dry_run)
    for k in (
        "cohort_internal_17_loao13",
        "cohort_external_jamendo_20_zeroshot",
        "cohort_all_37_pooled",
    ):
        c = ledger[k]
        print(f"=== {k} ({c['matched_words']}/{c['reference_words_total']} words) ===")
        for arm in (
            "phase621a_control",
            "phase72ab_vs_621a",
            "phase82ab_rules_vs_72ab",
            "phase91_learned_vs_72ab",
            "phase91_learned_vs_82ab_rules",
            "phase91_learned_vs_621a",
        ):
            s = c[arm]
            print(
                f"  {arm:30s} on={s['onsets_100ms_hits']} ({s['onsets_100ms_pct']}%) "
                f"+{s['onsets_gained']}/-{s['onsets_lost']} "
                f"rel={s['releases_100ms_hits']} (+{s['releases_gained']}/-{s['releases_lost']}) "
                f"both={s['both_100ms_hits']} mae={s['onset_mae_ms']}/{s['release_mae_ms']}ms "
                f"corrW={s['total_words_requiring_correction']} (-{s['correction_words_removed']}/+{s['correction_words_created']}) "
                f"interv={s['total_intervention_clusters_requiring_correction']} "
                f"sevOn={s['onset_errors_gt_1s']} (+{s['severe_onsets_created']}/-{s['severe_onsets_removed']}) "
                f"sevRel={s['release_errors_gt_1s']} (+{s['severe_releases_created']}/-{s['severe_releases_removed']}) "
                f"tiers(interv)={s['song_perfection_tiers_by_interventions']}"
            )
        c1_b = c["four_ceiling_before_91a"]["ceiling_1_candidate_generation_oracle"]
        c1_a = c["four_ceiling_after_91"]["ceiling_1_candidate_generation_oracle"]
        c2_a = c["four_ceiling_after_91"]["ceiling_2_selection_vs_generation_gap"]
        print(
            f"  [CEILING 1 LIFT] Oracle On100: {c1_b['oracle_onsets_100ms_hits']} -> {c1_a['oracle_onsets_100ms_hits']} | "
            f"Oracle Rel100: {c1_b['oracle_releases_100ms_hits']} -> {c1_a['oracle_releases_100ms_hits']} | "
            f"Oracle ZeroEdit: {c1_b['oracle_zero_edit_word_hits']} -> {c1_a['oracle_zero_edit_word_hits']}"
        )
        print(
            f"  [CEILING 2 GAP ] SelRecovOn100={c2_a['selection_recoverable_onsets_100ms']} GenUnrecovOn100={c2_a['generation_unrecoverable_onsets_100ms']} | "
            f"SelRecovZeroEdit={c2_a['selection_recoverable_zero_edit_words']} GenUnrecovZeroEdit={c2_a['generation_unrecoverable_zero_edit_words']} ({c2_a['unrecoverable_breakdown']})"
        )
    print("=== CEILING 3 GENERALIZATION ===", ledger["ceiling_3_generalization_summary"])


if __name__ == "__main__":
    main()
