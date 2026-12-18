#!/usr/bin/env python3
"""Phase 6.2 — Authoritative Read-Only Benchmark Runner (`1,757` / `2,460` / `5,693` / `8,153` Strict Words).

Evaluates the isolated Phase 6.2 hypothesis (`src/deepcuts/intra_phrase_fusion.py`) under strict
ML-research-lab controls (`ReadOnlyBenchmarkGuard` + `score_authoritative_alignment_corpus` +
`assert_matched_experiment_protocol`, `0` GPU calls, `0` frozen model mutations, `Phase 5.9.1`
retained as active production default pending independent audit and explicit promotion):

1. **Cohort A — `Internal-11` Matched `LOAO-7` (`1,757` words, `305` lines):**
   Pre-Phase-6.1 development corpus under uniform 7-fold Leave-One-Artist-Out cross-validation.
2. **Cohort B — `Phase 6.1 Unsealed-3` Retrospective Post-Unseal (`703` words, `126` lines):**
   Newly locked `#12 Girl`, `#13 Losing Tennessee`, `#14 Christmas Will Break Your Heart` evaluated
   against their sealed `p59_production_review_only` baselines (explicitly labeled post-unseal
   retrospective analysis, NOT prospective).
3. **Cohort C — `Internal-14` Matched `LOAO-10` (`2,460` words, `431` lines across `10` artist folds):**
   Uniform 10-fold Leave-One-Artist-Out across all 14 internal songs, ALSO testing whether `6.0A`
   Nano-pool selector retraining (`Phase 6.0B @ LOAO-10`) improves or still trails the `5.4`-pool
   selector now that 3 new unseen artists are in the CV pool.
4. **Cohort D — `External-Dev JamendoLyrics-20` (`5,693` words, `868` lines, `0` training leakage):**
   Frozen `5.4` selector + canonical `5.9.1` control vs `+6.2A`, `+6.2B`, and `+6.2A+6.2B`.
5. **Cohort E — `All-34 Songs Matched End-to-End` (`8,153` words, `1,299` lines):**
   `LOAO-10` Internal-14 + Frozen External-20, plus `6.2C` Studio `INTRA-PHRASE ALT` review queue
   precision/recall and 1-click acceptance ceiling.
"""

from __future__ import annotations

import argparse
import glob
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
PHASE60_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase60_two_stage_selector_frozen.json"

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase62_intraphrase_fusion"
LEDGER_PATH = OUT_DIR / "phase62_ledger.json"
README_PATH = OUT_DIR / "README.md"
MANIFEST_PATH = OUT_DIR / "experiment_manifest.json"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _apply_one_click_studio_alt_oracle(
    lines_by_song: dict[str, list[Any]],
    clips_by_song: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[Any]], dict[str, int]]:
    """Simulate a Studio reviewer clicking `ALT` strictly on queued lines (`review_alt_words`)
    where the surfaced `ALT` line improves net word accuracy without adding a severe error.
    Measures human-in-the-loop 1-click leverage and review queue precision.
    """
    from deepcuts.corrections import _verified_lines_from_clip_doc, lines_have_token_parity
    from deepcuts.models import Line, Word

    out_by_song: dict[str, list[Line]] = {}
    total_queued = 0
    intraphrase_queued = 0
    helpful_queued = 0
    intraphrase_helpful = 0

    for sname, lns in sorted(lines_by_song.items()):
        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        song_out: list[Line] = []
        for pln, vln in zip(lns, ver_lns, strict=True):
            cp = pln.model_copy(deep=True)
            if cp.review_alt_words and len(cp.review_alt_words) == len(cp.words):
                total_queued += 1
                is_intra = cp.review_reason == "INTRA-PHRASE ALT"
                if is_intra:
                    intraphrase_queued += 1
                if lines_have_token_parity(cp, vln):
                    base_on = alt_on = base_bo = alt_bo = base_sev = alt_sev = 0
                    for bw, aw, vw in zip(cp.words, cp.review_alt_words, vln.words, strict=True):
                        gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
                        bo_e = round(abs(float(bw.start) - gs) * 1000.0, 3)
                        br_e = round(abs(float(bw.end) - ge) * 1000.0, 3)
                        ao_e = round(abs(float(aw.start) - gs) * 1000.0, 3)
                        ar_e = round(abs(float(aw.end) - ge) * 1000.0, 3)
                        base_on += int(bo_e <= 100.0)
                        alt_on += int(ao_e <= 100.0)
                        base_bo += int(bo_e <= 100.0 and br_e <= 100.0)
                        alt_bo += int(ao_e <= 100.0 and ar_e <= 100.0)
                        base_sev += int(bo_e > 1000.0 or br_e > 1000.0)
                        alt_sev += int(ao_e > 1000.0 or ar_e > 1000.0)
                    if (alt_on, alt_bo, -alt_sev) > (
                        base_on,
                        base_bo,
                        -base_sev,
                    ) and alt_sev <= base_sev:
                        helpful_queued += 1
                        if is_intra:
                            intraphrase_helpful += 1
                        cp.words = [
                            Word(text=bw.text, start=aw.start, end=aw.end, role=bw.role)
                            for bw, aw in zip(cp.words, cp.review_alt_words, strict=True)
                        ]
            song_out.append(cp)
        out_by_song[sname] = song_out

    return (
        out_by_song,
        {
            "total_queued_alt_lines": total_queued,
            "helpful_queued_alt_lines": helpful_queued,
            "intraphrase_62c_queued_lines": intraphrase_queued,
            "intraphrase_62c_helpful_lines": intraphrase_helpful,
        },
    )


def render_phase62_markdown(ledger: dict[str, Any]) -> str:
    def _row(lbl: str, d: dict[str, Any]) -> str:
        return (
            f"| {lbl} | {d['onsets_100ms_pct']:.2f}% ({d['onsets_100ms_hits']}, +{d['onsets_gained']}/-{d['onsets_lost']}) "
            f"| {d['releases_100ms_pct']:.2f}% ({d['releases_100ms_hits']}, +{d['releases_gained']}/-{d['releases_lost']}) "
            f"| {d['both_100ms_pct']:.2f}% ({d['both_100ms_hits']}) "
            f"| {d['complete_lines_both_100ms']}/{d['matched_lines']} "
            f"| {d['onset_mae_ms']:.1f} ms "
            f"| {d['onset_errors_gt_1s']} (-{d['severe_onsets_removed']}/+{d['severe_onsets_created']}) "
            f"| {d['release_errors_gt_1s']} (-{d['severe_releases_removed']}/+{d['severe_releases_created']}) |"
        )

    c11 = ledger["cohort_a_internal_11_loao7"]
    c3 = ledger["cohort_b_phase61_unsealed_3_retrospective"]
    c14 = ledger["cohort_c_internal_14_loao10"]
    c20 = ledger["cohort_d_external_jamendo_20"]
    c34 = ledger["cohort_e_all_34_songs_matched"]
    rev = ledger["studio_62c_review_queue_analysis"]
    ctel = ledger["cache_telemetry"]

    lines = [
        "# Phase 6.2 — Cross-Encoder Intra-Phrase Boundary Fusion & Generalized Sustained-Vowel Releases",
        "",
        f"- **Promotion State:** `{ledger['outcome_decision']}` (`active_promoted_bundle = {ledger['active_promoted_bundle']}`; Phase 6.2 remains opt-in in `src/deepcuts/intra_phrase_fusion.py` pending independent audit).",
        f"- **Read-Only & Zero-GPU Verification:** `read_only_benchmark = {ledger['read_only_benchmark']}`, `gpu_calls = {ledger['gpu_calls']}`, `jamendolyrics_training_excluded = {ledger['jamendolyrics_training_excluded']}`.",
        f"- **Acoustic Cache & Wall Clock:** `wall_clock = {ledger['benchmark_wall_clock_s']:.2f}s` (`profile_hits={ctel['profile_hits']}`, `profile_misses={ctel['profile_misses']}`, `feature_hits={ctel['feature_hits']}`, `feature_misses={ctel['feature_misses']}`).",
        "",
        "## 1. Cohort A — `Internal-11` Matched `LOAO-7` (`1,757` Words, `305` Lines)",
        "",
        "| Arm (`LOAO-7` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`5.9.1` Control (`5.4` Pool)", c11["control_591"]),
        _row("`+ Phase 6.2A` (Cross-Encoder Onsets)", c11["plus_62a_onsets"]),
        _row("`+ Phase 6.2B` (Unbroken Releases)", c11["plus_62b_releases"]),
        _row("**`+ Phase 6.2A + 6.2B` Combined**", c11["plus_62ab_combined"]),
        "",
        "## 2. Cohort B — `Phase 6.1 Unsealed-3` (`703` Words, `126` Lines — *Retrospective Post-Unseal*)",
        "",
        "| Arm (Sealed `5.9.1` Base) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("Sealed `5.9.1` Production Baseline", c3["control_591"]),
        _row("`+ Phase 6.2A` (Cross-Encoder Onsets)", c3["plus_62a_onsets"]),
        _row("`+ Phase 6.2B` (Unbroken Releases)", c3["plus_62b_releases"]),
        _row("**`+ Phase 6.2A + 6.2B` Combined**", c3["plus_62ab_combined"]),
        _row(
            "`+ Phase 6.2A+B+C` (1-Click Studio `ALT` Ceiling)",
            c3["plus_62abc_one_click_studio_ceiling"],
        ),
        "",
        "## 3. Cohort C — `Internal-14` Matched `LOAO-10` (`2,460` Words, `431` Lines Across `10` Artist Folds)",
        "",
        "| Arm (`LOAO-10` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`LOAO-10` (`5.4` Pool) + `5.9.1` Control", c14["control_591"]),
        _row("`LOAO-10` (`5.4` Pool) + `5.9.1` + `6.2A`", c14["plus_62a_onsets"]),
        _row("`LOAO-10` (`5.4` Pool) + `5.9.1` + `6.2B`", c14["plus_62b_releases"]),
        _row("**`LOAO-10` (`5.4` Pool) + `5.9.1` + `6.2A + 6.2B`**", c14["plus_62ab_combined"]),
        "",
        "## 4. Cohort D — `External-Dev JamendoLyrics-20` (`5,693` Words, `868` Lines, `0` Training Leakage)",
        "",
        "| Arm (Frozen `5.4` Bundle) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`5.9.1` Control", c20["control_591"]),
        _row("`+ Phase 6.2A` (Cross-Encoder Onsets)", c20["plus_62a_onsets"]),
        _row("`+ Phase 6.2B` (Unbroken Releases)", c20["plus_62b_releases"]),
        _row("**`+ Phase 6.2A + 6.2B` Combined**", c20["plus_62ab_combined"]),
        "",
        "## 5. Cohort E — All `34` Songs Matched End-to-End (`LOAO-10` Internal-14 + Frozen External-20 = `8,153` Words, `1,299` Lines)",
        "",
        "| Arm (`All-34` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`5.9.1` Control", c34["control_591"]),
        _row("`+ Phase 6.2A` (Cross-Encoder Onsets)", c34["plus_62a_onsets"]),
        _row("`+ Phase 6.2B` (Unbroken Releases)", c34["plus_62b_releases"]),
        _row("**`+ Phase 6.2A + 6.2B` Combined**", c34["plus_62ab_combined"]),
        _row(
            "`+ Phase 6.2A+B+C` (1-Click Studio `ALT` Ceiling)",
            c34["plus_62abc_one_click_studio_ceiling"],
        ),
        "",
        "## 6. Studio `6.2C` (`INTRA-PHRASE ALT`) Review Queue Burden & One-Click Utility",
        "",
        f"- **`Phase 6.1 Unsealed-3` (`126` lines):** `{rev['phase61_3']['intraphrase_62c_queued_lines']}` new `INTRA-PHRASE ALT` lines surfaced (`{rev['phase61_3']['intraphrase_62c_helpful_lines']}/{rev['phase61_3']['intraphrase_62c_queued_lines']}` improve accuracy in 1 click).",
        f"- **All `34` Songs (`1,299` lines):** `{rev['all_34']['intraphrase_62c_queued_lines']}` new `INTRA-PHRASE ALT` lines surfaced alongside existing `5.9.1` queue (`{rev['all_34']['total_queued_alt_lines']}` total `ALT` lines; `{rev['all_34']['intraphrase_62c_helpful_lines']}/{rev['all_34']['intraphrase_62c_queued_lines']}` helpful in 1 click).",
        "",
    ]
    return "\n".join(lines)


def run_phase62_benchmark(
    *,
    use_profile_cache: bool = True,
    cache_root: Path | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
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
    from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion
    from deepcuts.models import Line
    from deepcuts.phrase_repair import (
        dict_lines_to_models,
        run_canonical_phase59_post_selector_recipe,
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

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_cache = (
        ContentAddressedProfileCache(cache_root=cache_root, enabled=use_profile_cache)
        if cache_root is not None
        else ContentAddressedProfileCache(enabled=use_profile_cache)
    )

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

        audio_fps_by_song: dict[str, dict[str, str]] = {}
        int14: dict[str, dict[str, Any]] = {}
        input_fps_int14: dict[str, str] = {}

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
            if l_wav.exists() and b_wav.exists():
                lf = p_cache.get_or_extract_vocal_features(l_wav, use_vad=False, use_f0=False)
                bf = p_cache.get_or_extract_vocal_features(b_wav, use_vad=False, use_f0=False)
                gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
                c_spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
                bp_no_ctc = p_cache.get_or_extract_label_free_profile(
                    sd,
                    stem_name="backing.wav",
                    use_f0=False,
                    use_ctc_posteriors=False,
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
                    bp_ctc = p_cache.get_or_extract_label_free_profile(
                        sd,
                        stem_name="backing.wav",
                        use_f0=False,
                        use_ctc_posteriors=True,
                        lead_wav_override=l_wav if use_raw else None,
                        backing_wav_override=b_wav if use_raw else None,
                    )
                if c_spans:
                    u_prof = p_cache.get_or_extract_ungated_vocals_profile(sd, use_f0=True)
            return lp, bp_ctc, bp_no_ctc, u_prof

        # 1a) 5 Dev Songs
        for wp in sorted(glob.glob(str(REPO_ROOT / "evals" / "word_clips" / "*.json"))):
            d = json.loads(Path(wp).read_text("utf-8"))
            if not d.get("ear_verified"):
                continue
            raw_name = str(d["song"])
            if raw_name not in cold_dev:
                continue
            canon = f"ear - {raw_name}" if " - " not in raw_name else raw_name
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
            lp, bp_ctc, _, u_prof = _extract_aux(sd, False)
            raw_entry = parity_5.get(canon) or p55_cache[canon]
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
            audio_fps_by_song[canon] = afp
            input_fps_int14[canon] = sha256_canonical_json(
                {
                    "audio": afp,
                    "cold": cold_dev[raw_name]["lines"],
                    "anc": anc_dev[raw_name]["lines"],
                }
            )
            int14[canon] = {
                "dir": sd,
                "clip": d,
                "prof": prof,
                "cand_back_prof": None,
                "dl_lead_prof": lp,
                "dl_back_prof": bp_ctc,
                "ungated_prof": u_prof,
                "cold": [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]],
                "anc": [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]],
                "has_anc": True,
                "full_nano": dict_lines_to_models(
                    raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
                ),
                "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
                "pre_wins": win_by_song.get(canon, []),
                "use_raw": False,
                "is_int11": True,
                "sealed_p591": None,
            }

        # 1b) 4 Post-Freeze Songs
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
            lp, bp_ctc, bp_no, u_prof = _extract_aux(sd, use_raw)
            c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
            a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
            is_dup = all(
                _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
            )
            raw_entry = parity_5.get(canon) or p55_cache[canon]
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=use_raw)
            audio_fps_by_song[canon] = afp
            input_fps_int14[canon] = sha256_canonical_json(
                {"audio": afp, "cold": sdoc["cold_lines"], "anc": sdoc["anchored_lines"]}
            )
            int14[canon] = {
                "dir": sd,
                "clip": cdoc,
                "prof": prof,
                "cand_back_prof": bp_no,
                "dl_lead_prof": lp,
                "dl_back_prof": bp_ctc,
                "ungated_prof": u_prof,
                "cold": c_lns,
                "anc": a_lns,
                "has_anc": bool(sdoc["has_machine_anchors"]) and not is_dup,
                "full_nano": dict_lines_to_models(
                    raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
                ),
                "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
                "pre_wins": win_by_song.get(canon, []),
                "use_raw": use_raw,
                "is_int11": True,
                "sealed_p591": None,
            }

        # 1c) 5 Blind-Freeze Songs (#10 Salem Sisters, #11 Radiation, #12 Girl, #13 Losing Tennessee, #14 Christmas)
        for slug, tag, gname, is_11 in [
            ("salem_sisters", 57, "salem_sisters_transcribed.json", True),
            ("radiation", 58, "radiation_transcribed.json", True),
            ("girl", 61, "girl_official.json", False),
            ("losing_tennessee", 61, "losing_tennessee_transcribed.json", False),
            (
                "christmas_will_break_your_heart",
                61,
                "christmas_will_break_your_heart_transcribed.json",
                False,
            ),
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
            lp, bp_ctc, bp_no, u_prof = _extract_aux(sd, False)
            c_raw = fdoc["frozen_arms"]["cold"]
            a_raw = fdoc["frozen_arms"]["anchored"]
            c_list = c_raw["lines"] if isinstance(c_raw, dict) else c_raw
            a_list = a_raw["lines"] if isinstance(a_raw, dict) else a_raw
            c_lns = [Line.model_validate(x) for x in c_list]
            a_lns = [Line.model_validate(x) for x in a_list]
            is_dup = all(
                _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
            )
            fs = fdoc["cohere_raw_outputs"]["full_song"]
            sealed_591 = None
            if not is_11:
                p59_raw = fdoc["frozen_arms"]["p59_production_review_only"]
                sealed_591 = [
                    Line.model_validate(x)
                    for x in (p59_raw["lines"] if isinstance(p59_raw, dict) else p59_raw)
                ]
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
            audio_fps_by_song[canon] = afp
            input_fps_int14[canon] = sha256_canonical_json(
                {"audio": afp, "cold": c_list, "anc": a_list}
            )
            int14[canon] = {
                "dir": sd,
                "clip": gdoc,
                "prof": prof,
                "cand_back_prof": bp_ctc if bp_ctc is not None else bp_no,
                "dl_lead_prof": lp,
                "dl_back_prof": bp_ctc,
                "ungated_prof": u_prof,
                "cold": c_lns,
                "anc": a_lns,
                "has_anc": bool(fdoc["has_machine_anchors"]) and not is_dup,
                "full_nano": dict_lines_to_models(
                    fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
                ),
                "asr_doc": fs["cohere_verbatim_asr_10ms"],
                "pre_wins": fdoc["cohere_raw_outputs"]["all_candidate_windows"],
                "use_raw": False,
                "is_int11": is_11,
                "sealed_p591": sealed_591,
            }

        # 2) Build graphs & run LOAO-7 (Internal-11) and LOAO-10 (Internal-14)
        graphs_54_14 = []
        for sname, m in int14.items():
            p54 = generate_song_line_candidates(
                m["cold"],
                m["anc"],
                m["prof"],
                backing_profile=m["cand_back_prof"],
                has_machine_anchors=bool(m["has_anc"]),
                **cfg_54,
            )
            graphs_54_14.append(
                build_multi_candidate_song_graph(
                    sname, p54, m["prof"], has_machine_anchors=bool(m["has_anc"])
                )
            )

        graphs_54_11 = [g for g in graphs_54_14 if int14[g.song]["is_int11"]]
        cv_loao7_54 = run_authoritative_selector_loao_cv(
            graphs_54_11,
            {g.song: int14[g.song]["prof"] for g in graphs_54_11},
            {g.song: int14[g.song]["clip"] for g in graphs_54_11},
            external_examples=ext_examples,
        )
        cv_loao10_54 = run_authoritative_selector_loao_cv(
            graphs_54_14,
            {k: m["prof"] for k, m in int14.items()},
            {k: m["clip"] for k, m in int14.items()},
            external_examples=ext_examples,
        )

        # 3) Load External Jamendo-20
        jam20: dict[str, dict[str, Any]] = {}
        sel_54_jam: dict[str, list[Line]] = {}
        input_fps_jam: dict[str, str] = {}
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
            lp, bp_ctc, bp_no, u_prof = _extract_aux(sd, False)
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
            input_fps_jam[sname] = sha256_canonical_json({"audio": afp, "cold": tr["cold_lines"]})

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
                "full_nano": full_nano,
                "asr_doc": asr_doc,
                "pre_wins": pre_wins,
                "use_raw": False,
            }

        def _run_591(sel_map: dict[str, list[Line]], meta_map: dict[str, dict[str, Any]]):
            import deepcuts.stages.align.islands as islands_mod

            orig_evf = islands_mod.extract_vocal_features

            def _cached_evf(wav_p: Path, *, use_vad: bool = False, use_f0: bool = False):
                return p_cache.get_or_extract_vocal_features(wav_p, use_vad=use_vad, use_f0=use_f0)

            islands_mod.extract_vocal_features = _cached_evf  # type: ignore[assignment]
            try:
                out: dict[str, list[Line]] = {}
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
                    out[sname] = res.lines
                return out
            finally:
                islands_mod.extract_vocal_features = orig_evf  # type: ignore[assignment]

        def _evaluate_cohort_ablations(
            base_591_map: dict[str, list[Line]],
            meta_map: dict[str, dict[str, Any]],
            *,
            input_fps: dict[str, str],
            protocol_kind: str,
        ) -> tuple[dict[str, Any], dict[str, int], dict[str, list[Line]], dict[str, list[Line]]]:
            clips = {k: meta_map[k]["clip"] for k in base_591_map}
            arm_a: dict[str, list[Line]] = {}
            arm_b: dict[str, list[Line]] = {}
            arm_ab: dict[str, list[Line]] = {}
            arm_abc: dict[str, list[Line]] = {}
            n_edits = n_exts = 0

            for sname, b_lns in base_591_map.items():
                m = meta_map[sname]
                ra = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    m["pre_wins"],
                    m["prof"],
                    enable_62a_onsets=True,
                    enable_62b_releases=False,
                    enable_62c_review_queue=False,
                )
                rb = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    m["pre_wins"],
                    m["prof"],
                    enable_62a_onsets=False,
                    enable_62b_releases=True,
                    enable_62c_review_queue=False,
                )
                rab = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    m["pre_wins"],
                    m["prof"],
                    enable_62a_onsets=True,
                    enable_62b_releases=True,
                    enable_62c_review_queue=True,
                )
                arm_a[sname] = ra.lines
                arm_b[sname] = rb.lines
                arm_ab[sname] = rab.lines
                arm_abc[sname] = rab.lines
                n_edits += len(ra.onset_edits)
                n_exts += len(rab.release_extensions)

            spec_ctrl = build_loao_protocol_spec(
                f"{protocol_kind}_ctrl591",
                base_591_map,
                clips,
                input_fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            spec_ab = build_loao_protocol_spec(
                f"{protocol_kind}_p62ab",
                arm_ab,
                clips,
                input_fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            assert_matched_experiment_protocol(spec_ctrl, spec_ab)

            oracle_lines, rev_stats = _apply_one_click_studio_alt_oracle(arm_abc, clips)

            scores = {
                "onset_edits_count": n_edits,
                "release_extensions_count": n_exts,
                "control_591": score_authoritative_alignment_corpus(
                    base_591_map, clips, control_preds_by_song=base_591_map
                ),
                "plus_62a_onsets": score_authoritative_alignment_corpus(
                    arm_a, clips, control_preds_by_song=base_591_map
                ),
                "plus_62b_releases": score_authoritative_alignment_corpus(
                    arm_b, clips, control_preds_by_song=base_591_map
                ),
                "plus_62ab_combined": score_authoritative_alignment_corpus(
                    arm_ab, clips, control_preds_by_song=base_591_map
                ),
                "plus_62abc_one_click_studio_ceiling": score_authoritative_alignment_corpus(
                    oracle_lines, clips, control_preds_by_song=base_591_map
                ),
            }
            return (scores, rev_stats, arm_ab, oracle_lines)

        # Cohort A: Internal-11 LOAO-7
        int11_meta = {k: m for k, m in int14.items() if m["is_int11"]}
        int11_fps = {k: input_fps_int14[k] for k in int11_meta}
        base591_l7_11 = _run_591(cv_loao7_54["selected_lines_by_song"], int11_meta)
        cohort_a_scores, rev_a, _, _ = _evaluate_cohort_ablations(
            base591_l7_11, int11_meta, input_fps=int11_fps, protocol_kind="loao_7fold"
        )

        # Cohort B: Phase 6.1 Unsealed-3 (Retrospective Post-Unseal)
        p61_3_meta = {k: m for k, m in int14.items() if not m["is_int11"]}
        p61_3_fps = {k: input_fps_int14[k] for k in p61_3_meta}
        sealed_591_3 = {k: m["sealed_p591"] for k, m in p61_3_meta.items()}
        cohort_b_scores, rev_b, _, _ = _evaluate_cohort_ablations(
            sealed_591_3,
            p61_3_meta,
            input_fps=p61_3_fps,
            protocol_kind="retrospective_post_unseal_3",
        )

        # Cohort C: Internal-14 LOAO-10
        base591_l10_54 = _run_591(cv_loao10_54["selected_lines_by_song"], int14)
        cohort_c_scores, rev_c, ab_l10_14, _ = _evaluate_cohort_ablations(
            base591_l10_54, int14, input_fps=input_fps_int14, protocol_kind="loao_10fold"
        )
        clips_14 = {k: int14[k]["clip"] for k in int14}
        spec_l10_54 = build_loao_protocol_spec(
            "loao10_54_pool", base591_l10_54, clips_14, input_fps_int14, protocol_kind="loao_10fold"
        )
        spec_l10_62ab = build_loao_protocol_spec(
            "loao10_54_pool_plus_62ab",
            ab_l10_14,
            clips_14,
            input_fps_int14,
            protocol_kind="loao_10fold",
        )
        assert_matched_experiment_protocol(spec_l10_54, spec_l10_62ab)

        # Cohort D: External Jamendo-20
        base591_jam = _run_591(sel_54_jam, jam20)
        cohort_d_scores, rev_d, ab_jam20, oracle_jam20 = _evaluate_cohort_ablations(
            base591_jam, jam20, input_fps=input_fps_jam, protocol_kind="frozen_external_dev_20"
        )

        # Cohort E: All-34 Matched End-to-End (LOAO-10 Internal-14 + Frozen External-20)
        all34_ctrl = {**base591_l10_54, **base591_jam}
        all34_meta = {**int14, **jam20}
        all34_fps = {**input_fps_int14, **input_fps_jam}
        cohort_e_scores, rev_e, _, _ = _evaluate_cohort_ablations(
            all34_ctrl, all34_meta, input_fps=all34_fps, protocol_kind="all34_loao10_plus_frozen20"
        )

        wall_s = round(time.perf_counter() - t_start, 3)
        ctel = p_cache.telemetry_dict()

        manifest = build_immutable_experiment_manifest(
            experiment_id="phase62_cross_encoder_intraphrase_fusion_v1",
            hypothesis=(
                "Within entrance-anchored non-polyphonic lines, using independent Wav2Vec2 CTC + "
                "SwiftF0 acoustics as a cross-encoder referee on Cohere Nano vs Qwen3 interior "
                "word-onset disputes (6.2A), followed by unbroken-voicing sustained-vowel release "
                "extension on phrase-interior and multi-second holds (6.2B) and Studio INTRA-PHRASE "
                "ALT review surfacing (6.2C), recovers intra-phrase drift without losing previously "
                "accurate onsets or creating severe errors."
            ),
            active_promoted_bundle_path=PHASE591_FROZEN_PATH,
            evaluated_bundle_paths=[PHASE54_FROZEN_PATH, PHASE591_FROZEN_PATH, PHASE60_FROZEN_PATH],
            protocol_specs=[spec_l10_54, spec_l10_62ab],
            audio_fingerprints_by_song=audio_fps_by_song,
            cache_telemetry=ctel,
            benchmark_wall_clock_s=wall_s,
            outcome_decision="hold_pending_independent_audit_phase591_retained_in_production",
            summary_metrics={
                "all34_control_591": cohort_e_scores["control_591"],
                "all34_plus_62ab": cohort_e_scores["plus_62ab_combined"],
                "jamendo20_plus_62ab": cohort_d_scores["plus_62ab_combined"],
                "internal14_loao10_plus_62ab": cohort_c_scores["plus_62ab_combined"],
            },
            repo_root=REPO_ROOT,
        )

        ledger: dict[str, Any] = {
            "phase": "6.2",
            "title": "Cross-Encoder Intra-Phrase Boundary Fusion, Unbroken Sustained Releases, and Studio INTRA-PHRASE ALT Queue",
            "git_head_at_run": _git_head_short(),
            "gpu_calls": 0,
            "read_only_benchmark": True,
            "outcome_decision": "hold_pending_independent_audit_phase591_retained_in_production",
            "active_promoted_bundle": "evals/models/phase591_two_stage_selector_frozen.json",
            "jamendolyrics_training_excluded": True,
            "benchmark_wall_clock_s": wall_s,
            "cache_telemetry": ctel,
            "experiment_manifest_sha256": str(manifest["manifest_sha256"]),
            "cohort_a_internal_11_loao7": cohort_a_scores,
            "cohort_b_phase61_unsealed_3_retrospective": cohort_b_scores,
            "cohort_c_internal_14_loao10": cohort_c_scores,
            "cohort_d_external_jamendo_20": cohort_d_scores,
            "cohort_e_all_34_songs_matched": cohort_e_scores,
            "studio_62c_review_queue_analysis": {
                "internal_11": rev_a,
                "phase61_3": rev_b,
                "internal_14": rev_c,
                "jamendo_20": rev_d,
                "all_34": rev_e,
            },
        }

    if write_outputs:
        write_immutable_experiment_manifest(
            manifest,
            MANIFEST_PATH,
            allow_overwrite=True,
        )
        LEDGER_PATH.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        README_PATH.write_text(render_phase62_markdown(ledger) + "\n", encoding="utf-8")

    return ledger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    ledger = run_phase62_benchmark(
        use_profile_cache=not args.no_cache,
        write_outputs=not args.no_write,
    )
    print(render_phase62_markdown(ledger))


if __name__ == "__main__":
    main()
