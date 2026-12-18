#!/usr/bin/env python3
"""Phase 7.2 — Write-Once 37-Song Benchmark Runner (`8,873` Strict Matched Words).

Evaluates Phase 7.2 (`src/deepcuts/phase72_rescue.py`) on top of promoted `Phase 6.2.1A` across all
37 cached songs (`11` Internal LOAO-7 + `3` Sealed `#12-#14` + `3` Sealed `#15-#17` + `20` External
JamendoLyrics = `8,873` strict matched words, `0` GPU calls, `ReadOnlyBenchmarkGuard` enforced):
1. `phase621a_control`: Promoted Phase 6.2.1A onset baseline (identical selective window budget).
2. `phase72a_guarded_phrase_alts` (`P1`): Guarded promotion of pre-existing `NANO PHRASE ALT` offers.
3. `phase72b_choir_raw_vocal_rescue` (`P2`): Choir-suppression destruction raw-vocal & sibling rescue.
4. `phase72ab_combined` (`P1 + P2`): Combined `7.2A` + `7.2B` post-fusion rescue.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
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

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase72_phrase_and_raw_vocal_rescue"
LEDGER_PATH = OUT_DIR / "phase72_ledger.json"
README_PATH = OUT_DIR / "README.md"
MANIFEST_PATH = OUT_DIR / "experiment_manifest.json"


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


def run_benchmark(*, write_outputs: bool = True) -> dict[str, Any]:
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

    from deepcuts.candidates import _lines_nearly_identical, generate_song_line_candidates
    from deepcuts.corrections import load_external_singing_supervision
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.intra_phrase_fusion import (
        run_phase62_intraphrase_fusion,
        select_phase62_disagreement_windows,
    )
    from deepcuts.models import Line
    from deepcuts.phase72_rescue import run_phase72_post_fusion_rescue
    from deepcuts.phrase_repair import (
        dict_lines_to_models,
        run_canonical_phase59_post_selector_recipe,
        select_phase59_disagreement_windows,
    )
    from deepcuts.research_harness import (
        ContentAddressedProfileCache,
        ReadOnlyBenchmarkGuard,
        assert_matched_experiment_protocol,
        build_immutable_experiment_manifest,
        build_loao_protocol_spec,
        compute_song_audio_fingerprint,
        run_authoritative_selector_loao_cv,
        score_authoritative_alignment_corpus,
        sha256_canonical_json,
        verify_locked_historical_bundles,
        write_immutable_experiment_manifest,
    )
    from deepcuts.selector import FrozenSelectorBundle, build_multi_candidate_song_graph
    from deepcuts.stages.align import find_pure_backing_choir_spans

    if write_outputs:
        for out_p in (LEDGER_PATH, README_PATH, MANIFEST_PATH):
            if out_p.exists():
                raise FileExistsError(
                    f"Write-once Phase 7.2 artifact already exists (refusing overwrite): {out_p}"
                )

    t0 = time.perf_counter()
    p_cache = ContentAddressedProfileCache(enabled=True)

    with ReadOnlyBenchmarkGuard():
        verify_locked_historical_bundles(REPO_ROOT)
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

        def _extract_aux(sd: Path, use_raw: bool):
            l_wav = (
                (sd / "stems" / "lead.roformer_raw.wav") if use_raw else (sd / "stems" / "lead.wav")
            )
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

        # 1) Load Internal-11 (LOAO-7) + Sealed #12-#14 + Sealed #15-#17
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
                p
                for p in LOCAL_LIBRARY.iterdir()
                if p.is_dir() and raw_name.lower() in p.name.lower()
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
                {
                    "audio": afp,
                    "cold": cold_dev[raw_name]["lines"],
                    "anc": anc_dev[raw_name]["lines"],
                }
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
            input_fps_all[canon] = sha256_canonical_json(
                {"audio": afp, "cold": c_list, "anc": a_list}
            )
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

        # Build LOAO-7 on Internal-11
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

        # 2) Load Sealed #12-#14 & Sealed #15-#17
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
                    REPO_ROOT
                    / "evals"
                    / "runs"
                    / "phase61_blind_freeze"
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
                    REPO_ROOT
                    / "evals"
                    / "runs"
                    / "phase621_blind_freeze"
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
                "full_nano": full_nano_m,
                "asr_doc": fs["cohere_verbatim_asr_10ms"],
                "pre_wins": all_cw,
                "use_raw": False,
                "slug_proj": slug,
            }

        # 3) Load External Jamendo-20
        jam20: dict[str, dict[str, Any]] = {}
        sel_54_jam: dict[str, list[Line]] = {}
        j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
        j_lib = JAMENDO_CACHE_DIR / "library"
        ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"
        for stem_id, tr in sorted(j_doc["tracks"].items()):
            artist, title = str(tr["artist"]), str(tr["title"])
            sname = f"{artist} - {title}"
            sd = _find_jamendo_song_dir(j_lib, artist, title)
            assert sd is not None
            prof = p_cache.get_or_extract_label_free_profile(
                sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
            )
            assert prof is not None
            lp, bp_ctc, bp_no, u_prof, lf_lvl, lf_fs, c_spans = _extract_aux(sd, False)
            c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
            dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
            cdoc = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)
            raw_entry = p55_cache[sname]
            full_nano = dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            )
            asr_doc = raw_entry["cohere_verbatim_asr_10ms"]
            pre_wins = win_by_song.get(sname, [])
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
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
                "full_nano": full_nano,
                "asr_doc": asr_doc,
                "pre_wins": pre_wins,
                "use_raw": False,
                "slug_proj": None,
            }

        def _run_591_with_window_ids(
            sel_map: dict[str, list[Line]], meta_map: dict[str, dict[str, Any]]
        ) -> tuple[dict[str, list[Line]], dict[str, set[str]]]:
            import deepcuts.stages.align.islands as islands_mod

            orig_evf = islands_mod.extract_vocal_features

            def _cached_evf(wav_p: Path, *, use_vad: bool = False, use_f0: bool = False):
                return p_cache.get_or_extract_vocal_features(wav_p, use_vad=use_vad, use_f0=use_f0)

            islands_mod.extract_vocal_features = _cached_evf  # type: ignore[assignment]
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
                        lead_wav_override=(sd / "stems" / "lead.roformer_raw.wav")
                        if use_raw
                        else None,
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

        base591_11, winids_11 = _run_591_with_window_ids(
            dict(cv_loao7["selected_lines_by_song"]), int11
        )
        base591_jam, winids_jam = _run_591_with_window_ids(sel_54_jam, jam20)

        all_meta: dict[str, dict[str, Any]] = {
            **int11,
            **sealed_12_14,
            **sealed_15_17,
            **jam20,
        }
        all_base591: dict[str, list[Line]] = {
            **base591_11,
            **base591_12_14,
            **base591_15_17,
            **base591_jam,
        }
        all_winids: dict[str, set[str]] = {
            **winids_11,
            **winids_12_14,
            **winids_15_17,
            **winids_jam,
        }

        ctrl_621a_raw: dict[str, list[Line]] = {}
        arm_72a_raw: dict[str, list[Line]] = {}
        arm_72b_raw: dict[str, list[Line]] = {}
        arm_72ab_raw: dict[str, list[Line]] = {}

        promoted_log: list[dict[str, Any]] = []
        choir_rescue_log: list[dict[str, Any]] = []

        for sname, b591 in sorted(all_base591.items()):
            m = all_meta[sname]
            cand_wins = list(m["pre_wins"] or [])
            p59_ids = set(all_winids[sname])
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
                candidate_windows=cand_wins,
                enable_62a_onsets=True,
                enable_62b_releases=False,
                enable_62c_review_queue=False,
            )
            base_621a = r621a.lines

            r72a = run_phase72_post_fusion_rescue(
                base_621a,
                full_nano_lines=m["full_nano"],
                routed_profile=m["prof"],
                asr_doc=m["asr_doc"],
                ungated_vocals_profile=m["ungated_prof"],
                backing_ctc_profile=m["dl_back_prof"],
                lead_levels_db=m["lf_levels"],
                lead_frame_s=m["lf_fs"],
                choir_spans=m["choir_spans"],
                enable_72a_phrase_promotion=True,
                enable_72b_choir_raw_vocal_rescue=False,
            )
            r72b = run_phase72_post_fusion_rescue(
                base_621a,
                full_nano_lines=m["full_nano"],
                routed_profile=m["prof"],
                asr_doc=m["asr_doc"],
                ungated_vocals_profile=m["ungated_prof"],
                backing_ctc_profile=m["dl_back_prof"],
                lead_levels_db=m["lf_levels"],
                lead_frame_s=m["lf_fs"],
                choir_spans=m["choir_spans"],
                enable_72a_phrase_promotion=False,
                enable_72b_choir_raw_vocal_rescue=True,
            )
            r72ab = run_phase72_post_fusion_rescue(
                base_621a,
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

            for ed in r72a.promoted_phrase_alts:
                promoted_log.append({"song": sname, **ed.__dict__})
            for rc in r72b.choir_suppressed_rescues:
                choir_rescue_log.append({"song": sname, **rc.__dict__})

            slug_p = m["slug_proj"]
            ctrl_621a_raw[sname] = (
                project_freeze_lines_for_scoring(slug_p, base_621a) if slug_p else base_621a
            )
            arm_72a_raw[sname] = (
                project_freeze_lines_for_scoring(slug_p, r72a.lines) if slug_p else r72a.lines
            )
            arm_72b_raw[sname] = (
                project_freeze_lines_for_scoring(slug_p, r72b.lines) if slug_p else r72b.lines
            )
            arm_72ab_raw[sname] = (
                project_freeze_lines_for_scoring(slug_p, r72ab.lines) if slug_p else r72ab.lines
            )

        all_protocol_specs: list[dict[str, Any]] = []

        def _score_cohort(name: str, song_keys: list[str], protocol_kind: str) -> dict[str, Any]:
            clips = {k: all_meta[k]["clip"] for k in song_keys}
            c_map = {k: ctrl_621a_raw[k] for k in song_keys}
            a_map = {k: arm_72a_raw[k] for k in song_keys}
            b_map = {k: arm_72b_raw[k] for k in song_keys}
            ab_map = {k: arm_72ab_raw[k] for k in song_keys}

            sc_ctrl = score_authoritative_alignment_corpus(c_map, clips)
            sc_a = score_authoritative_alignment_corpus(a_map, clips, control_preds_by_song=c_map)
            sc_b = score_authoritative_alignment_corpus(b_map, clips, control_preds_by_song=c_map)
            sc_ab = score_authoritative_alignment_corpus(ab_map, clips, control_preds_by_song=c_map)

            fps = {k: input_fps_all[k] for k in song_keys}
            spec_ctrl = build_loao_protocol_spec(
                f"{name}_phase621a_control",
                c_map,
                clips,
                fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            for lbl, mp in [("72a", a_map), ("72b", b_map), ("72ab", ab_map)]:
                sp = build_loao_protocol_spec(
                    f"{name}_phase{lbl}",
                    mp,
                    clips,
                    fps,
                    protocol_kind=protocol_kind,  # type: ignore[arg-type]
                )
                assert_matched_experiment_protocol(spec_ctrl, sp)
                all_protocol_specs.append(sp)
            all_protocol_specs.append(spec_ctrl)

            ref_words = sum(
                sum(len(r.get("words", [])) for r in clips[k]["lines"]) for k in song_keys
            )
            matched_w = int(sc_ctrl["matched_words"])
            return {
                "song_count": len(song_keys),
                "reference_words_total": ref_words,
                "matched_words": matched_w,
                "unmatched_reference_words": ref_words - matched_w,
                "transcript_coverage_pct": round(100.0 * matched_w / max(1, ref_words), 2),
                "phase621a_control": sc_ctrl,
                "phase72a_guarded_phrase_alts": sc_a,
                "phase72b_choir_raw_vocal_rescue": sc_b,
                "phase72ab_combined": sc_ab,
            }

        c_int11 = _score_cohort("int11_loao7", sorted(int11), "loao_7fold")
        c_12_14 = _score_cohort("sealed_12_14", sorted(sealed_12_14), "retrospective_post_unseal_3")
        c_15_17 = _score_cohort("sealed_15_17", sorted(sealed_15_17), "retrospective_post_unseal_3")
        c_jam20 = _score_cohort("jamendo_20", sorted(jam20), "frozen_external_dev_20")
        c_all37 = _score_cohort("all_37_pooled", sorted(all_meta), "all34_loao10_plus_frozen20")

        elapsed_s = round(time.perf_counter() - t0, 3)
        ctel = p_cache.telemetry_dict()
        manifest = build_immutable_experiment_manifest(
            experiment_id="phase72_phrase_and_raw_vocal_rescue_v1",
            hypothesis=(
                "Guarded promotion of pre-existing NANO PHRASE ALT proposals (7.2A) plus "
                "choir-suppression destruction raw-vocal & sibling template rescue (7.2B) "
                "reduces severe (>1s) onset errors on unseen artists without degrading earlier cohorts."
            ),
            active_promoted_bundle_path=PHASE591_FROZEN_PATH,
            evaluated_bundle_paths=[PHASE54_FROZEN_PATH, PHASE591_FROZEN_PATH],
            protocol_specs=all_protocol_specs,
            audio_fingerprints_by_song=audio_fps_by_song,
            cache_telemetry=ctel,
            benchmark_wall_clock_s=elapsed_s,
            outcome_decision="seal_72a_72b_as_pre_registered_challenger_arms_for_batch_18_20",
            summary_metrics={
                "all37_control_621a": c_all37["phase621a_control"],
                "all37_plus_72a": c_all37["phase72a_guarded_phrase_alts"],
                "all37_plus_72b": c_all37["phase72b_choir_raw_vocal_rescue"],
                "all37_plus_72ab": c_all37["phase72ab_combined"],
                "batch15_17_control_621a": c_15_17["phase621a_control"],
                "batch15_17_plus_72ab": c_15_17["phase72ab_combined"],
            },
        )

        ledger = {
            "phase": "7.2",
            "title": "Guarded Pre-Existing Nano Phrase Promotion (7.2A) + Choir-Suppressed Raw-Vocal & Repeated-Phrase Rescue (7.2B)",
            "git_head_at_run": _git_head_short(),
            "gpu_calls": 0,
            "read_only_benchmark": True,
            "benchmark_wall_clock_s": elapsed_s,
            "active_production_control": "phase621a_control",
            "jamendolyrics_training_excluded": True,
            "role_metadata_used_in_timing": False,
            "code_provenance": {
                "phase72_rescue_py_sha256": _sha256_file(
                    REPO_ROOT / "src" / "deepcuts" / "phase72_rescue.py"
                ),
                "intra_phrase_fusion_py_sha256": _sha256_file(
                    REPO_ROOT / "src" / "deepcuts" / "intra_phrase_fusion.py"
                ),
                "benchmark_runner_py_sha256": _sha256_file(Path(__file__).resolve()),
            },
            "cache_telemetry": ctel,
            "cohort_1_internal_11_loao7": c_int11,
            "cohort_2_sealed_batch_12_14": c_12_14,
            "cohort_3_sealed_batch_15_17": c_15_17,
            "cohort_4_external_jamendo_20": c_jam20,
            "cohort_5_all_37_songs_pooled": c_all37,
            "promoted_phrase_alts_count": len(promoted_log),
            "choir_suppressed_rescues_count": len(choir_rescue_log),
            "promoted_phrase_alts": promoted_log,
            "choir_suppressed_rescues": choir_rescue_log,
        }

    if write_outputs:
        write_immutable_experiment_manifest(manifest, MANIFEST_PATH, allow_overwrite=False)
        _write_text_exclusive(LEDGER_PATH, json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")
        c37_ctrl = c_all37["phase621a_control"]
        c37_a = c_all37["phase72a_guarded_phrase_alts"]
        c37_b = c_all37["phase72b_choir_raw_vocal_rescue"]
        c37_ab = c_all37["phase72ab_combined"]
        c15_ctrl = c_15_17["phase621a_control"]
        c15_ab = c_15_17["phase72ab_combined"]
        readme = (
            f"# Phase 7.2 — Guarded Nano Phrase Promotion (`7.2A`) & Choir-Suppressed Raw-Vocal Rescue (`7.2B`)\n\n"
            f"- **Git HEAD at run:** `{ledger['git_head_at_run']}` · **GPU calls:** `0` · **Read-only guard:** `True`\n"
            f"- **Total corpus:** `37` songs (`8,873` matched / `{c_all37['reference_words_total']}` reference words, `{c_all37['transcript_coverage_pct']}%` transcript coverage)\n"
            f"- **Batch `#15-#17` transcript coverage:** `{c_15_17['matched_words']} / {c_15_17['reference_words_total']}` (`{c_15_17['transcript_coverage_pct']}%`)\n\n"
            f"## All 37 Songs Pooled (`8,873` Matched Words)\n\n"
            f"| Arm | Onsets @100ms | Δ Onsets | Both @100ms | Onset MAE | Severe Onsets (>1s) | New Severe Onsets | New Severe Releases |\n"
            f"|---|---:|---:|---:|---:|---:|---:|---:|\n"
            f"| `6.2.1A` (control) | `{c37_ctrl['onsets_100ms_hits']}` (`{c37_ctrl['onsets_100ms_pct']}%`) | `+0 / -0` | `{c37_ctrl['both_100ms_hits']}` (`{c37_ctrl['both_100ms_pct']}%`) | `{c37_ctrl['onset_mae_ms']} ms` | `{c37_ctrl['onset_errors_gt_1s']}` | `0` | `0` |\n"
            f"| `+ 7.2A` (`P1`) | `{c37_a['onsets_100ms_hits']}` (`{c37_a['onsets_100ms_pct']}%`) | `+{c37_a['onsets_gained']} / -{c37_a['onsets_lost']}` | `{c37_a['both_100ms_hits']}` (`{c37_a['both_100ms_pct']}%`) | `{c37_a['onset_mae_ms']} ms` | `{c37_a['onset_errors_gt_1s']}` | `{c37_a['severe_onsets_created']}` | `{c37_a['severe_releases_created']}` |\n"
            f"| `+ 7.2B` (`P2`) | `{c37_b['onsets_100ms_hits']}` (`{c37_b['onsets_100ms_pct']}%`) | `+{c37_b['onsets_gained']} / -{c37_b['onsets_lost']}` | `{c37_b['both_100ms_hits']}` (`{c37_b['both_100ms_pct']}%`) | `{c37_b['onset_mae_ms']} ms` | `{c37_b['onset_errors_gt_1s']}` | `{c37_b['severe_onsets_created']}` | `{c37_b['severe_releases_created']}` |\n"
            f"| `+ 7.2A+B` (`P1+P2`) | `{c37_ab['onsets_100ms_hits']}` (`{c37_ab['onsets_100ms_pct']}%`) | `+{c37_ab['onsets_gained']} / -{c37_ab['onsets_lost']}` | `{c37_ab['both_100ms_hits']}` (`{c37_ab['both_100ms_pct']}%`) | `{c37_ab['onset_mae_ms']} ms` | `{c37_ab['onset_errors_gt_1s']}` | `{c37_ab['severe_onsets_created']}` | `{c37_ab['severe_releases_created']}` |\n\n"
            f"## Batch `#15-#17` (`720` Matched / `909` Reference Words)\n\n"
            f"- `6.2.1A` control: `{c15_ctrl['onsets_100ms_hits']}/720` (`{c15_ctrl['onsets_100ms_pct']}%`), MAE `{c15_ctrl['onset_mae_ms']} ms`, severe onsets `{c15_ctrl['onset_errors_gt_1s']}`\n"
            f"- `7.2A+B` combined: `{c15_ab['onsets_100ms_hits']}/720` (`{c15_ab['onsets_100ms_pct']}%`, `+{c15_ab['onsets_gained']}/-{c15_ab['onsets_lost']}`), MAE `{c15_ab['onset_mae_ms']} ms`, severe onsets `{c15_ab['onset_errors_gt_1s']}` (`+{c15_ab['severe_onsets_created']}/-{c15_ab['severe_onsets_removed']}`)\n"
        )
        _write_text_exclusive(README_PATH, readme)

    return ledger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Run read-only without writing ledger")
    args = ap.parse_args()
    ledger = run_benchmark(write_outputs=not args.dry_run)
    for k in (
        "cohort_1_internal_11_loao7",
        "cohort_2_sealed_batch_12_14",
        "cohort_3_sealed_batch_15_17",
        "cohort_4_external_jamendo_20",
        "cohort_5_all_37_songs_pooled",
    ):
        c = ledger[k]
        print(f"=== {k} ({c['matched_words']}/{c['reference_words_total']} words) ===")
        for arm in (
            "phase621a_control",
            "phase72a_guarded_phrase_alts",
            "phase72b_choir_raw_vocal_rescue",
            "phase72ab_combined",
        ):
            s = c[arm]
            print(
                f"  {arm:32s} on={s['onsets_100ms_hits']} ({s['onsets_100ms_pct']}%) "
                f"+{s['onsets_gained']}/-{s['onsets_lost']} "
                f"rel=+{s['releases_gained']}/-{s['releases_lost']} "
                f"both={s['both_100ms_hits']} mae={s['onset_mae_ms']}ms "
                f"sevOn={s['onset_errors_gt_1s']} (+{s['severe_onsets_created']}/-{s['severe_onsets_removed']}) "
                f"sevRel={s['release_errors_gt_1s']} (+{s['severe_releases_created']}/-{s['severe_releases_removed']})"
            )


if __name__ == "__main__":
    main()
