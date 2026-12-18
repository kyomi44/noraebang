#!/usr/bin/env python3
"""Phase 6.0A + 6.0B — Authoritative Read-Only Benchmark Runner (`1,757` / `5,693` / `7,450` Strict Words).

Implements the unified ML-research-lab evaluation discipline:
1. **Read-Only by Default (`ReadOnlyBenchmarkGuard`):**
   Running this benchmark NEVER modifies `evals/models/*.json` or sealed `*_blind_freeze.json`
   files. Saving/updating `phase60_two_stage_selector_frozen.json` requires `--write-phase60-bundle`,
   and all 5 historical frozen bundles (`phase425`, `phase50`, `phase52`, `phase53`, `phase54`) are
   permanently write-locked at their original ledger SHA-256 digests.
2. **One Authoritative Scorer (`score_authoritative_alignment_corpus`):**
   Eliminates the `1,777` vs `1,757` denominator split — candidate ceilings, all 5 stages of the
   `LOAO-7` candidate survival funnel, standalone selector CV, and end-to-end `Selector + Phase 5.9.1`
   are scored on the identical strict token-parity denominator (`1,757` Internal-11 words across
   `305` lines, `5,693` Jamendo-20 words across `868` lines, `7,450` All-31 words across `1,173` lines).
3. **Matched Seven-Fold Primary Comparison (`assert_matched_experiment_protocol`):**
   Compares `Phase 6.0B` (`6.0A` Nano Pool) directly against matched `LOAO-7` (`5.4` Pool, `84.29%`
   vs `83.78%` end-to-end; `83.21%` vs `82.98%` selector-only) across identical artist folds, inputs,
   and scoring masks, while reporting the mixed `LOAO-5 + sealed blind #10/#11` (`84.63%`) row
   separately as an explicit non-matched historical production reference.
4. **Content-Addressed Acoustic Profile Cache & Immutable Experiment Manifest:**
   Uses `ContentAddressedProfileCache` and writes `evals/runs/phase60_selector/experiment_manifest.json`.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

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

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase60_selector"
LEDGER_PATH = OUT_DIR / "phase60_ledger.json"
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


def render_phase60_markdown(ledger: dict[str, object]) -> str:
    ceil = ledger["phase60a_candidate_ceilings"]  # type: ignore[index]
    fun = ledger["phase60a_internal11_loao7_survival_funnel"]  # type: ignore[index]
    sel11 = ledger["internal_11_loao7_selector_only"]  # type: ignore[index]
    e2e11 = ledger["internal_11_loao7_end_to_end_with_591_recipe"]  # type: ignore[index]
    hist11 = ledger["internal_11_unmatched_historical_production_reference"]  # type: ignore[index]
    sel20 = ledger["external_jamendo_20_selector_only"]  # type: ignore[index]
    e2e20 = ledger["external_jamendo_20_end_to_end_with_591_recipe"]  # type: ignore[index]
    all31 = ledger["all_31_songs_matched_end_to_end_with_591_recipe"]  # type: ignore[index]
    froz = ledger["frozen_phase60_bundle"]  # type: ignore[index]
    ctel = ledger["cache_telemetry"]  # type: ignore[index]

    def _row(lbl: str, d: dict[str, object]) -> str:
        return (
            f"| {lbl} | {d['onsets_100ms_pct']:.2f}% ({d['onsets_100ms_hits']}, +{d['onsets_gained']}/-{d['onsets_lost']}) "
            f"| {d['releases_100ms_pct']:.2f}% ({d['releases_100ms_hits']}, +{d['releases_gained']}/-{d['releases_lost']}) "
            f"| {d['both_100ms_pct']:.2f}% ({d['both_100ms_hits']}) "
            f"| {d['complete_lines_both_100ms']}/{d['matched_lines']} "
            f"| {d['onset_mae_ms']:.1f} ms "
            f"| {d['onset_errors_gt_1s']} (-{d['severe_onsets_removed']}/+{d['severe_onsets_created']}) "
            f"| {d['release_errors_gt_1s']} (-{d['severe_releases_removed']}/+{d['severe_releases_created']}) |"
        )

    r_c54_on = ceil["radiation"]["phase54_pool_onset_ceiling"]
    r_c60_on = ceil["radiation"]["phase60a_nano_pool_onset_ceiling"]
    r_c54_bo = ceil["radiation"]["phase54_pool_both_ceiling"]
    r_c60_bo = ceil["radiation"]["phase60a_nano_pool_both_ceiling"]

    md = [
        "# Phase 6.0 (`6.0A` Nano Candidate Exposure + `6.0B` Matched `LOAO-7` Retraining Ledger)",
        "",
        f"- **Evaluated Phase 6.0 Selector Bundle (`Read-Only Verified`):** `{froz['path']}` (`bundle_sha256={froz['bundle_sha256'][:16]}...`, `code_sha256={froz['selector_pipeline_code_sha256'][:16]}...`, `promoted_to_production = false`)",
        f"- **Active Promoted Production Bundle (Retained):** `evals/models/phase591_two_stage_selector_frozen.json` (`outcome_decision = {ledger['outcome_decision']}`)",
        "- **Unified Authoritative Denominator & Training Isolation:** Every table (ceilings, 5-stage survival funnel, standalone selector CV, and end-to-end recipe) uses `score_authoritative_alignment_corpus` (`1,757` strict token-parity Internal-11 words across `305` lines; `5,693` External-Dev `JamendoLyrics` words across `868` lines; `7,450` combined words across `1,173` lines; `jamendolyrics_training_excluded = true`, `gpu_calls = 0`).",
        f"- **Acoustic Cache & Runtime:** `wall_clock = {ledger['benchmark_wall_clock_s']:.2f}s` (`profile_hits={ctel['profile_hits']}`, `profile_misses={ctel['profile_misses']}`, `feature_hits={ctel['feature_hits']}`, `feature_misses={ctel['feature_misses']}`, `cache_read_s={ctel['cache_read_s']:.3f}s`).",
        f"- ***Radiation* Candidate Ceiling (`154` Words, `27` Lines, Before Downstream Repairs):** Existing `5.4` pool (`{r_c54_on['total_active_proposals']}` proposals) reaches `{r_c54_on['onsets_100ms_hits']}/154` starts (`{r_c54_bo['both_100ms_hits']}/154` both) -> **`6.0A` Nano-Expanded Pool (`{r_c60_on['total_active_proposals']}` proposals) reaches `{r_c60_on['onsets_100ms_hits']}/154` (`{r_c60_on['onsets_100ms_pct']:.2f}%`) starts and `{r_c60_bo['both_100ms_hits']}/154` (`{r_c60_bo['both_100ms_pct']:.2f}%`) both-boundaries!**",
        "",
        "## 1. Phase 6.0A Candidate Ceilings (Hindsight Non-Overlap DP, Before Downstream Repairs)",
        "",
        "| Cohort & Pool | Active Proposals | Max Onsets `@100ms` | Max Both `@100ms` | Complete Lines (Both) | Min `>1s` Onsets |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| *Radiation* (`5.4` Pool) | {r_c54_on['total_active_proposals']} | {r_c54_on['onsets_100ms_pct']:.2f}% ({r_c54_on['onsets_100ms_hits']}/154) | {r_c54_bo['both_100ms_pct']:.2f}% ({r_c54_bo['both_100ms_hits']}/154) | {r_c54_bo['complete_lines_both_100ms']}/27 | {r_c54_on['onset_errors_gt_1s']} |",
        f"| *Radiation* (**`6.0A` Nano Pool**) | {r_c60_on['total_active_proposals']} | **{r_c60_on['onsets_100ms_pct']:.2f}% ({r_c60_on['onsets_100ms_hits']}/154)** | **{r_c60_bo['both_100ms_pct']:.2f}% ({r_c60_bo['both_100ms_hits']}/154)** | **{r_c60_bo['complete_lines_both_100ms']}/27** | **{r_c60_on['onset_errors_gt_1s']}** |",
        f"| Internal 11 (`5.4` Pool) | {ceil['internal_11']['phase54_pool_onset_ceiling']['total_active_proposals']} | {ceil['internal_11']['phase54_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['internal_11']['phase54_pool_onset_ceiling']['onsets_100ms_hits']}/1757) | {ceil['internal_11']['phase54_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['internal_11']['phase54_pool_both_ceiling']['both_100ms_hits']}/1757) | {ceil['internal_11']['phase54_pool_both_ceiling']['complete_lines_both_100ms']}/305 | {ceil['internal_11']['phase54_pool_onset_ceiling']['onset_errors_gt_1s']} |",
        f"| Internal 11 (**`6.0A` Nano Pool**) | {ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['total_active_proposals']} | **{ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_hits']}/1757)** | **{ceil['internal_11']['phase60a_nano_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['internal_11']['phase60a_nano_pool_both_ceiling']['both_100ms_hits']}/1757)** | **{ceil['internal_11']['phase60a_nano_pool_both_ceiling']['complete_lines_both_100ms']}/305** | **{ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['onset_errors_gt_1s']}** |",
        f"| Jamendo 20 (`5.4` Pool) | {ceil['jamendo_20']['phase54_pool_onset_ceiling']['total_active_proposals']} | {ceil['jamendo_20']['phase54_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase54_pool_onset_ceiling']['onsets_100ms_hits']}/5693) | {ceil['jamendo_20']['phase54_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase54_pool_both_ceiling']['both_100ms_hits']}/5693) | {ceil['jamendo_20']['phase54_pool_both_ceiling']['complete_lines_both_100ms']}/868 | {ceil['jamendo_20']['phase54_pool_onset_ceiling']['onset_errors_gt_1s']} |",
        f"| Jamendo 20 (**`6.0A` Nano Pool**) | {ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['total_active_proposals']} | **{ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_hits']}/5693)** | **{ceil['jamendo_20']['phase60a_nano_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase60a_nano_pool_both_ceiling']['both_100ms_hits']}/5693)** | **{ceil['jamendo_20']['phase60a_nano_pool_both_ceiling']['complete_lines_both_100ms']}/868** | **{ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['onset_errors_gt_1s']}** |",
        "",
        "## 2. Phase 6.0A/B 5-Stage Candidate Survival Funnel (`LOAO-7`, `1,757` Strict Words)",
        "",
        "| Funnel Stage | Total Surviving | Generated Alts | `cohere_nano_phrase` | `cohere_nano_sustain` | Strict Onsets `@100ms` (`1,757w`) | Min `>1s` Onsets |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in fun:
        by_s = st["surviving_by_source"]
        md.append(
            f"| {st['stage_label']} | {st['surviving_total_candidates']} | {st['surviving_generated_alternatives']} "
            f"| {by_s.get('cohere_nano_phrase', 0)} | {by_s.get('cohere_nano_sustain', 0)} "
            f"| {st['recoverable_onsets_100ms_pct']:.2f}% ({st['recoverable_onsets_100ms_hits']}/{st['matched_words']}) "
            f"| {st['recoverable_onset_errors_gt_1s']} |"
        )

    md.extend(
        [
            "",
            "## 3. Matched Seven-Fold Internal Evaluation (`LOAO-7` Artist-Held-Out, `1,757` Strict Words)",
            "",
            "### 3A. Matched `LOAO-7` Standalone Selector Output (`+G/-L` vs Matched `LOAO-7` `5.4`-Pool Control)",
            "",
            "| Arm (`LOAO-7` Matched Folds) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row(
                "`LOAO-7` Control (`5.4` Pool, No Nano)", sel11["loao7_retrained_54_pool_control"]
            ),
            _row(
                "**`Phase 6.0B` `LOAO-7` (`6.0A` Nano Pool)**",
                sel11["phase60b_loao7_nano_pool"],
            ),
            "",
            "### 3B. Matched `LOAO-7` End-to-End (`Selector + Canonical Phase 5.9.1 Recipe`)",
            "",
            "| Arm (`LOAO-7` Matched Folds) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row(
                "`LOAO-7` (`5.4` Pool) + `Phase 5.9.1` Control",
                e2e11["loao7_54_pool_plus_591_control"],
            ),
            _row("**`Phase 6.0B` (`6.0A` Pool) + `Phase 5.9.1`**", e2e11["phase60b_plus_591"]),
            "",
            "### 3C. Non-Matched Historical Production Reference (`LOAO-5` on Songs 1–9 + Sealed Blind `5.4` on Songs 10–11)",
            "",
            "> Reported separately so mixed validation setups are never conflated with matched `LOAO-7` cross-validation.",
            "",
            "| Historical Reference (`Mixed Protocol`) | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("Historical `5.4` Selector Reference", hist11["phase54_selector_only_reference"]),
            _row(
                "Historical `5.4` + `5.9.1` Production Reference",
                hist11["phase54_plus_591_production_reference"],
            ),
            "",
            "## 4. External-Dev 20 `JamendoLyrics` Songs (`5,693` Words, Read-Only `0` Training Leakage)",
            "",
            "| Arm (`Frozen Full-Internal Bundle`) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("`Phase 5.4` Selector Only (`5.4` Pool)", sel20["phase54_control"]),
            _row("`Phase 6.0B` Selector Only (`6.0A` Nano Pool)", sel20["phase60b_nano_pool"]),
            _row("`Phase 5.4` + `Phase 5.9.1` Control", e2e20["phase54_plus_591_control"]),
            _row("**`Phase 6.0B` + `Phase 5.9.1`**", e2e20["phase60b_plus_591"]),
            "",
            "## 5. All 31 Songs Matched End-to-End (`LOAO-7` Internal + Frozen External, `7,450` Strict Words)",
            "",
            "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row(
                "Matched `LOAO-7` (`5.4` Pool) + `Phase 5.9.1` Control",
                all31["matched_loao7_54_plus_591_control"],
            ),
            _row("**`Phase 6.0B` + `Phase 5.9.1`**", all31["phase60b_plus_591"]),
            "",
        ]
    )
    return "\n".join(md)


def run_phase60_benchmark(
    *,
    use_profile_cache: bool = True,
    cache_root: Path | None = None,
    write_phase60_bundle: bool = False,
    write_outputs: bool = True,
) -> dict[str, object]:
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
        compute_authoritative_dp_ceiling,
        compute_song_audio_fingerprint,
        run_authoritative_selector_loao_cv,
        save_selector_bundle_explicitly,
        score_authoritative_alignment_corpus,
        sha256_canonical_json,
        verify_locked_historical_bundles,
        write_immutable_experiment_manifest,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        LearnedTwoStageSelector,
        build_multi_candidate_song_graph,
        compute_selector_pipeline_code_sha256,
    )
    from deepcuts.stages.align import find_pure_backing_choir_spans

    t_bench_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_cache = (
        ContentAddressedProfileCache(cache_root=cache_root, enabled=use_profile_cache)
        if cache_root is not None
        else ContentAddressedProfileCache(enabled=use_profile_cache)
    )

    def _execute_core() -> tuple[dict[str, object], FrozenSelectorBundle]:
        locked_hist = verify_locked_historical_bundles(REPO_ROOT)
        p54_bundle, p54_sha = FrozenSelectorBundle.load(PHASE54_FROZEN_PATH, verify_code_sha=False)
        _, p591_sha = FrozenSelectorBundle.load(PHASE591_FROZEN_PATH, verify_code_sha=True)

        live_code_sha = compute_selector_pipeline_code_sha256()
        parent_git_sha = _git_head_short()

        p55_cache = json.loads(P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
        p56_cache = json.loads(P56_COHERE_CACHE_PATH.read_text("utf-8"))
        parity_5 = p56_cache["audio_parity_5track_full_songs"]
        win_by_song = p56_cache["disputed_island_windows_by_song"]

        cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
        anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]
        ext_examples, _ = load_external_singing_supervision(EXT_CORPUS_PATH)

        int_songs: dict[str, dict[str, object]] = {}
        audio_fps_by_song: dict[str, dict[str, str]] = {}
        input_fps_int: dict[str, str] = {}

        def _extract_aux_profiles(sd: Path, use_raw: bool):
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

        # 1a) 5 DEV Songs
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
            lp, bp_ctc, _bp_no, u_prof = _extract_aux_profiles(sd, False)
            raw_entry = parity_5.get(canon) or p55_cache[canon]
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
            audio_fps_by_song[canon] = afp
            input_fps_int[canon] = sha256_canonical_json(
                {
                    "audio": afp,
                    "cold": cold_dev[raw_name]["lines"],
                    "anc": anc_dev[raw_name]["lines"],
                }
            )
            int_songs[canon] = {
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
                "is_earlier_9": True,
            }

        # 1b) 4 Post-Freeze Songs
        snap_specs = [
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
        ]
        for snap_f, clip_f, canon, use_raw in snap_specs:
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
            lp, bp_ctc, bp_no, u_prof = _extract_aux_profiles(sd, use_raw)
            c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
            a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
            is_dup = all(
                _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
            )
            raw_entry = parity_5.get(canon) or p55_cache[canon]
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=use_raw)
            audio_fps_by_song[canon] = afp
            input_fps_int[canon] = sha256_canonical_json(
                {"audio": afp, "cold": sdoc["cold_lines"], "anc": sdoc["anchored_lines"]}
            )
            int_songs[canon] = {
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
                "is_earlier_9": True,
            }

        # 1c) 2 Prospective Blind-Freeze Songs (Salem Sisters #10 & Radiation #11)
        for slug, tag in [("salem_sisters", 57), ("radiation", 58)]:
            fdoc = json.loads(
                (
                    REPO_ROOT
                    / "evals"
                    / "runs"
                    / f"phase{tag}_blind_freeze"
                    / f"{slug}_blind_freeze.json"
                ).read_text("utf-8")
            )
            gdoc = json.loads((POST_GOLDEN_DIR / f"{slug}_transcribed.json").read_text("utf-8"))
            canon = str(gdoc["song"])
            sd = LOCAL_LIBRARY / canon
            prof = p_cache.get_or_extract_label_free_profile(
                sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
            )
            assert prof is not None
            lp, bp_ctc, bp_no, u_prof = _extract_aux_profiles(sd, False)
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
            p54_raw = fdoc["frozen_arms"]["phase54_baseline"]
            p54_sealed = [
                Line.model_validate(x)
                for x in (p54_raw["lines"] if isinstance(p54_raw, dict) else p54_raw)
            ]
            afp = compute_song_audio_fingerprint(sd, use_raw_roformer=False)
            audio_fps_by_song[canon] = afp
            input_fps_int[canon] = sha256_canonical_json(
                {"audio": afp, "cold": c_list, "anc": a_list}
            )
            int_songs[canon] = {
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
                "is_earlier_9": False,
                "sealed_p54_lines": p54_sealed,
            }

        # 2) Build Phase 5.4 Pools vs Phase 6.0A Nano-Expanded Pools on Internal-11
        cfg_54 = dict(p54_bundle.generator_config)
        cfg_60 = {**cfg_54, "enable_60a_cohere_nano": True}

        pools_54_int: dict[str, list[list]] = {}
        pools_60_int: dict[str, list[list]] = {}
        graphs_54_int = []
        graphs_60_int = []
        profiles_int = {k: m["prof"] for k, m in int_songs.items()}
        clips_int = {k: m["clip"] for k, m in int_songs.items()}
        has_anc_int = {k: bool(m["has_anc"]) for k, m in int_songs.items()}

        for sname, m in int_songs.items():
            p54 = generate_song_line_candidates(
                m["cold"],  # type: ignore[arg-type]
                m["anc"],  # type: ignore[arg-type]
                m["prof"],  # type: ignore[arg-type]
                backing_profile=m["cand_back_prof"],  # type: ignore[arg-type]
                has_machine_anchors=bool(m["has_anc"]),
                **cfg_54,
            )
            p60 = generate_song_line_candidates(
                m["cold"],  # type: ignore[arg-type]
                m["anc"],  # type: ignore[arg-type]
                m["prof"],  # type: ignore[arg-type]
                backing_profile=m["cand_back_prof"],  # type: ignore[arg-type]
                has_machine_anchors=bool(m["has_anc"]),
                cohere_nano_lines=m["full_nano"],  # type: ignore[arg-type]
                cohere_window_results=m["pre_wins"],  # type: ignore[arg-type]
                cohere_asr_chunks=m["asr_doc"]["chunks"],  # type: ignore[index]
                **cfg_60,
            )
            pools_54_int[sname] = p54
            pools_60_int[sname] = p60
            graphs_54_int.append(
                build_multi_candidate_song_graph(
                    sname,
                    p54,
                    m["prof"],  # type: ignore[arg-type]
                    has_machine_anchors=bool(m["has_anc"]),
                )
            )
            graphs_60_int.append(
                build_multi_candidate_song_graph(
                    sname,
                    p60,
                    m["prof"],  # type: ignore[arg-type]
                    has_machine_anchors=bool(m["has_anc"]),
                )
            )

        # Matched 7-Fold Leave-One-Artist-Out (`LOAO-7`) across all 11 Internal Songs
        cv_loao7_54 = run_authoritative_selector_loao_cv(
            graphs_54_int,
            profiles_int,  # type: ignore[arg-type]
            clips_int,  # type: ignore[arg-type]
            external_examples=ext_examples,
        )
        cv_loao7_60 = run_authoritative_selector_loao_cv(
            graphs_60_int,
            profiles_int,  # type: ignore[arg-type]
            clips_int,  # type: ignore[arg-type]
            external_examples=ext_examples,
        )
        sel_loao7_54_int = cv_loao7_54["selected_lines_by_song"]
        sel_loao7_60_int = cv_loao7_60["selected_lines_by_song"]

        # Separate non-matched historical production reference (`LOAO-5` on earlier 9 + sealed blind #10/#11)
        graphs_54_9 = [g for g in graphs_54_int if int_songs[g.song]["is_earlier_9"]]
        cv_54_9 = run_authoritative_selector_loao_cv(
            graphs_54_9,
            {g.song: profiles_int[g.song] for g in graphs_54_9},  # type: ignore[arg-type]
            {g.song: clips_int[g.song] for g in graphs_54_9},  # type: ignore[arg-type]
            external_examples=ext_examples,
            enforce_token_parity=False,
        )
        sel_hist_ref_int: dict[str, list[Line]] = {}
        for sname, m in int_songs.items():
            if m["is_earlier_9"]:
                sel_hist_ref_int[sname] = cv_54_9["selected_lines_by_song"][sname]
            else:
                sel_hist_ref_int[sname] = m["sealed_p54_lines"]  # type: ignore[assignment]

        # Fit full 11-song selector in memory (read-only unless --write-phase60-bundle is passed!)
        frozen_60_sel = LearnedTwoStageSelector().fit(
            graphs_60_int,
            profiles_int,  # type: ignore[arg-type]
            clips_int,  # type: ignore[arg-type]
            external_examples=ext_examples,
            enforce_token_parity=True,
        )
        candidate_bundle_60 = FrozenSelectorBundle(
            schema_version=2,
            trained_parent_git_commit=parent_git_sha,
            selector_pipeline_code_sha256=live_code_sha,
            generator_config=cfg_60,
            selector=frozen_60_sel,
        )
        if not write_phase60_bundle and PHASE60_FROZEN_PATH.exists():
            on_disk_60, b60_sha = FrozenSelectorBundle.load(
                PHASE60_FROZEN_PATH, verify_code_sha=True
            )
            parent_git_for_60 = on_disk_60.trained_parent_git_commit
            assert (
                on_disk_60.selector.stage1_selector.weights == frozen_60_sel.stage1_selector.weights
            )
            assert (
                on_disk_60.selector.stage2_scorer.macro_head.improve_weights
                == frozen_60_sel.stage2_scorer.macro_head.improve_weights
            )
        else:
            b60_sha = candidate_bundle_60.compute_bundle_sha256()
            parent_git_for_60 = parent_git_sha

        # 3) Load 20 External-Dev JamendoLyrics Songs (Read-Only, Zero Training Leakage)
        jam_songs: dict[str, dict[str, object]] = {}
        pools_54_jam: dict[str, list[list]] = {}
        pools_60_jam: dict[str, list[list]] = {}
        sel_54_jam: dict[str, list[Line]] = {}
        sel_60_jam: dict[str, list[Line]] = {}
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
            lp, bp_ctc, bp_no, u_prof = _extract_aux_profiles(sd, False)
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
            p60 = generate_song_line_candidates(
                c_lns,
                dup_anc,
                prof,
                backing_profile=bp_no,
                has_machine_anchors=False,
                cohere_nano_lines=full_nano,
                cohere_window_results=pre_wins,
                cohere_asr_chunks=asr_doc["chunks"],
                **cfg_60,
            )
            pools_54_jam[sname] = p54
            pools_60_jam[sname] = p60

            g54 = build_multi_candidate_song_graph(sname, p54, prof, has_machine_anchors=False)
            g60 = build_multi_candidate_song_graph(sname, p60, prof, has_machine_anchors=False)
            sel_54_jam[sname] = p54_bundle.selector.predict(g54, prof).selected_lines
            sel_60_jam[sname] = frozen_60_sel.predict(g60, prof).selected_lines

            jam_songs[sname] = {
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

        # 4) Run Canonical Phase 5.9.1 Post-Selector Recipe on Every Selector Arm
        def _apply_591(sel_map: dict[str, list[Line]], meta_map: dict[str, dict[str, object]]):
            out_lns: dict[str, list[Line]] = {}
            alt_cnt = 0
            for sname, s_lines in sel_map.items():
                m = meta_map[sname]
                sd: Path = m["dir"]  # type: ignore[assignment]
                use_raw = bool(m["use_raw"])
                res = run_canonical_phase59_post_selector_recipe(
                    s_lines,
                    m["full_nano"],  # type: ignore[arg-type]
                    m["asr_doc"],  # type: ignore[arg-type]
                    m["prof"],
                    song_dir_root=sd,
                    precomputed_window_results=m["pre_wins"],  # type: ignore[arg-type]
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
                alt_cnt += len(res.queued_phrase_alt_indices)
            return out_lns, alt_cnt

        e2e_hist_ref_int, alt_hist_int = _apply_591(sel_hist_ref_int, int_songs)
        e2e_l7_54_int, alt_l7_54_int = _apply_591(sel_loao7_54_int, int_songs)
        e2e_60_int, alt_60_int = _apply_591(sel_loao7_60_int, int_songs)

        e2e_54_jam, alt_54_jam = _apply_591(sel_54_jam, jam_songs)
        e2e_60_jam, alt_60_jam = _apply_591(sel_60_jam, jam_songs)

        clips_jam = {k: m["clip"] for k, m in jam_songs.items()}
        has_anc_jam = {k: False for k in jam_songs}

        # 5) Enforce Matched Protocol Verification Automatically Before Scoring Comparisons!
        spec_int_l7_54 = build_loao_protocol_spec(
            "loao7_54_pool",
            e2e_l7_54_int,
            clips_int,
            input_fps_int,
            protocol_kind="loao_7fold",  # type: ignore[arg-type]
        )
        spec_int_l7_60 = build_loao_protocol_spec(
            "phase60b_loao7_nano_pool",
            e2e_60_int,
            clips_int,  # type: ignore[arg-type]
            input_fps_int,
            protocol_kind="loao_7fold",
        )
        assert_matched_experiment_protocol(spec_int_l7_54, spec_int_l7_60)

        spec_jam_54 = build_loao_protocol_spec(
            "jamendo_phase54_frozen",
            e2e_54_jam,
            clips_jam,  # type: ignore[arg-type]
            input_fps_jam,
            protocol_kind="frozen_external_dev_20",
        )
        spec_jam_60 = build_loao_protocol_spec(
            "jamendo_phase60b_frozen",
            e2e_60_jam,
            clips_jam,  # type: ignore[arg-type]
            input_fps_jam,
            protocol_kind="frozen_external_dev_20",
        )
        assert_matched_experiment_protocol(spec_jam_54, spec_jam_60)

        rad_key = "LUCY (Cooper B. Handy) - Radiation"
        ceilings = {
            "radiation": {
                "phase54_pool_onset_ceiling": compute_authoritative_dp_ceiling(
                    {rad_key: pools_54_int[rad_key]},
                    {rad_key: has_anc_int[rad_key]},
                    {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                    primary_metric="onsets",
                ),
                "phase54_pool_both_ceiling": compute_authoritative_dp_ceiling(
                    {rad_key: pools_54_int[rad_key]},
                    {rad_key: has_anc_int[rad_key]},
                    {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                    primary_metric="both",
                ),
                "phase60a_nano_pool_onset_ceiling": compute_authoritative_dp_ceiling(
                    {rad_key: pools_60_int[rad_key]},
                    {rad_key: has_anc_int[rad_key]},
                    {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                    primary_metric="onsets",
                ),
                "phase60a_nano_pool_both_ceiling": compute_authoritative_dp_ceiling(
                    {rad_key: pools_60_int[rad_key]},
                    {rad_key: has_anc_int[rad_key]},
                    {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                    primary_metric="both",
                ),
            },
            "internal_11": {
                "phase54_pool_onset_ceiling": compute_authoritative_dp_ceiling(
                    pools_54_int,
                    has_anc_int,
                    clips_int,  # type: ignore[arg-type]
                    primary_metric="onsets",
                ),
                "phase54_pool_both_ceiling": compute_authoritative_dp_ceiling(
                    pools_54_int,
                    has_anc_int,
                    clips_int,  # type: ignore[arg-type]
                    primary_metric="both",
                ),
                "phase60a_nano_pool_onset_ceiling": compute_authoritative_dp_ceiling(
                    pools_60_int,
                    has_anc_int,
                    clips_int,  # type: ignore[arg-type]
                    primary_metric="onsets",
                ),
                "phase60a_nano_pool_both_ceiling": compute_authoritative_dp_ceiling(
                    pools_60_int,
                    has_anc_int,
                    clips_int,  # type: ignore[arg-type]
                    primary_metric="both",
                ),
            },
            "jamendo_20": {
                "phase54_pool_onset_ceiling": compute_authoritative_dp_ceiling(
                    pools_54_jam,
                    has_anc_jam,
                    clips_jam,  # type: ignore[arg-type]
                    primary_metric="onsets",
                ),
                "phase54_pool_both_ceiling": compute_authoritative_dp_ceiling(
                    pools_54_jam,
                    has_anc_jam,
                    clips_jam,  # type: ignore[arg-type]
                    primary_metric="both",
                ),
                "phase60a_nano_pool_onset_ceiling": compute_authoritative_dp_ceiling(
                    pools_60_jam,
                    has_anc_jam,
                    clips_jam,  # type: ignore[arg-type]
                    primary_metric="onsets",
                ),
                "phase60a_nano_pool_both_ceiling": compute_authoritative_dp_ceiling(
                    pools_60_jam,
                    has_anc_jam,
                    clips_jam,  # type: ignore[arg-type]
                    primary_metric="both",
                ),
            },
        }

        clips_all31 = {**clips_int, **clips_jam}
        e2e_matched_54_all31 = {**e2e_l7_54_int, **e2e_54_jam}
        e2e_60_all31 = {**e2e_60_int, **e2e_60_jam}

        sel11_ctrl = score_authoritative_alignment_corpus(
            sel_loao7_54_int,
            clips_int,  # type: ignore[arg-type]
            control_preds_by_song=sel_loao7_54_int,
        )
        sel11_60 = score_authoritative_alignment_corpus(
            sel_loao7_60_int,
            clips_int,  # type: ignore[arg-type]
            control_preds_by_song=sel_loao7_54_int,
        )
        # Verify single-denominator identity between Survival Funnel Stage 4 and Table 3A!
        assert (
            cv_loao7_60["survival_funnel"][-1]["recoverable_onsets_100ms_hits"]
            == sel11_60["onsets_100ms_hits"]
        )
        assert (
            cv_loao7_60["survival_funnel"][-1]["recoverable_onsets_100ms_pct"]
            == sel11_60["onsets_100ms_pct"]
        )
        assert (
            cv_loao7_60["survival_funnel"][-1]["matched_words"] == sel11_60["matched_words"] == 1757
        )

        e2e11_ctrl = score_authoritative_alignment_corpus(
            e2e_l7_54_int,
            clips_int,  # type: ignore[arg-type]
            control_preds_by_song=e2e_l7_54_int,
        )
        e2e11_60 = score_authoritative_alignment_corpus(
            e2e_60_int,
            clips_int,  # type: ignore[arg-type]
            control_preds_by_song=e2e_l7_54_int,
        )

        wall_s = round(time.perf_counter() - t_bench_start, 3)
        outcome_decision = "retain_phase591_active_production_bundle"

        manifest = build_immutable_experiment_manifest(
            experiment_id="phase60_nano_candidates_loao7",
            hypothesis=(
                "Exposing corroborated Cohere Nano phrase and sustain candidates to the 15-feature "
                "two-stage selector under 7-fold artist-held-out CV improves alignment without "
                "regressing internal precision."
            ),
            active_promoted_bundle_path=PHASE591_FROZEN_PATH,
            evaluated_bundle_paths=[PHASE54_FROZEN_PATH, PHASE591_FROZEN_PATH, PHASE60_FROZEN_PATH],
            protocol_specs=[spec_int_l7_54, spec_int_l7_60, spec_jam_54, spec_jam_60],
            audio_fingerprints_by_song=audio_fps_by_song,
            cache_telemetry=p_cache.telemetry_dict(),
            benchmark_wall_clock_s=wall_s,
            outcome_decision=outcome_decision,
            summary_metrics={
                "internal_11_matched_loao7_selector_only_54_pct": sel11_ctrl["onsets_100ms_pct"],
                "internal_11_matched_loao7_selector_only_60b_pct": sel11_60["onsets_100ms_pct"],
                "internal_11_matched_loao7_e2e_54_pct": e2e11_ctrl["onsets_100ms_pct"],
                "internal_11_matched_loao7_e2e_60b_pct": e2e11_60["onsets_100ms_pct"],
            },
            repo_root=REPO_ROOT,
        )

        ledger: dict[str, object] = {
            "phase": "6.0",
            "title": "Phase 6.0A Cohere Nano Candidate Exposure & Phase 6.0B Matched 7-Fold LOAO Retraining across 11 Internal Songs",
            "git_head_at_run": parent_git_sha,
            "gpu_calls": 0,
            "read_only_benchmark": not write_phase60_bundle,
            "outcome_decision": outcome_decision,
            "active_promoted_bundle": {
                "path": "evals/models/phase591_two_stage_selector_frozen.json",
                "bundle_sha256": p591_sha,
            },
            "jamendolyrics_training_excluded": True,
            "enforce_identical_token_parity_mask": True,
            "authoritative_strict_denominators": {
                "internal_11_words": 1757,
                "internal_11_lines": 305,
                "external_jamendo_20_words": 5693,
                "external_jamendo_20_lines": 868,
                "combined_all_31_words": 7450,
                "combined_all_31_lines": 1173,
            },
            "matched_protocol_verification": {
                "internal_loao7_matched": True,
                "external_jamendo20_matched": True,
                "internal_scoring_mask_sha256": spec_int_l7_54.scoring_mask_sha256,
                "external_scoring_mask_sha256": spec_jam_54.scoring_mask_sha256,
            },
            "benchmark_wall_clock_s": wall_s,
            "cache_telemetry": p_cache.telemetry_dict(),
            "experiment_manifest_sha256": manifest["manifest_sha256"],
            "artist_folds_count": 7,
            "artist_folds": {
                "cameron winter": 3,
                "sweet trip": 2,
                "ear": 2,
                "faye wong": 1,
                "dean blunt & elias rønnenfelt": 1,
                "black country, new road": 1,
                "lucy (cooper b. handy)": 1,
            },
            "frozen_phase60_bundle": {
                "path": "evals/models/phase60_two_stage_selector_frozen.json",
                "bundle_sha256": b60_sha,
                "selector_pipeline_code_sha256": live_code_sha,
                "trained_parent_git_commit": parent_git_for_60,
                "generator_config": cfg_60,
            },
            "historical_bundles_preserved": {
                "phase425_bundle_sha256": locked_hist["phase425_two_stage_selector_frozen.json"],
                "phase50_bundle_sha256": locked_hist["phase50_two_stage_selector_frozen.json"],
                "phase52_bundle_sha256": locked_hist["phase52_two_stage_selector_frozen.json"],
                "phase53_bundle_sha256": locked_hist["phase53_two_stage_selector_frozen.json"],
                "phase54_bundle_sha256": p54_sha,
            },
            "phase60a_candidate_ceilings": ceilings,
            "phase60a_internal11_loao7_survival_funnel": cv_loao7_60["survival_funnel"],
            "phase60a_internal11_generated_sources": cv_loao7_60["generated_source_totals"],
            "phase60a_internal11_chosen_sources": cv_loao7_60["chosen_source_totals"],
            "internal_11_loao7_selector_only": {
                "loao7_retrained_54_pool_control": sel11_ctrl,
                "phase60b_loao7_nano_pool": sel11_60,
            },
            "internal_11_loao7_end_to_end_with_591_recipe": {
                "loao7_54_pool_plus_591_control": e2e11_ctrl,
                "phase60b_plus_591": e2e11_60,
            },
            "internal_11_unmatched_historical_production_reference": {
                "protocol_note": "LOAO-5 on songs 1-9 + sealed blind Phase 5.4 bundle on songs 10-11 (not matched to 7-fold LOAO).",
                "phase54_selector_only_reference": score_authoritative_alignment_corpus(
                    sel_hist_ref_int,
                    clips_int,  # type: ignore[arg-type]
                ),
                "phase54_plus_591_production_reference": score_authoritative_alignment_corpus(
                    e2e_hist_ref_int,
                    clips_int,  # type: ignore[arg-type]
                ),
            },
            "external_jamendo_20_selector_only": {
                "phase54_control": score_authoritative_alignment_corpus(
                    sel_54_jam,
                    clips_jam,  # type: ignore[arg-type]
                    control_preds_by_song=sel_54_jam,
                ),
                "phase60b_nano_pool": score_authoritative_alignment_corpus(
                    sel_60_jam,
                    clips_jam,  # type: ignore[arg-type]
                    control_preds_by_song=sel_54_jam,
                ),
            },
            "external_jamendo_20_end_to_end_with_591_recipe": {
                "phase54_plus_591_control": score_authoritative_alignment_corpus(
                    e2e_54_jam,
                    clips_jam,  # type: ignore[arg-type]
                    control_preds_by_song=e2e_54_jam,
                ),
                "phase60b_plus_591": score_authoritative_alignment_corpus(
                    e2e_60_jam,
                    clips_jam,  # type: ignore[arg-type]
                    control_preds_by_song=e2e_54_jam,
                ),
            },
            "all_31_songs_matched_end_to_end_with_591_recipe": {
                "matched_loao7_54_plus_591_control": score_authoritative_alignment_corpus(
                    e2e_matched_54_all31,
                    clips_all31,  # type: ignore[arg-type]
                    control_preds_by_song=e2e_matched_54_all31,
                ),
                "phase60b_plus_591": score_authoritative_alignment_corpus(
                    e2e_60_all31,
                    clips_all31,  # type: ignore[arg-type]
                    control_preds_by_song=e2e_matched_54_all31,
                ),
            },
            "review_burden_queued_alt_lines": {
                "internal_11_historical_54_plus_591": alt_hist_int,
                "internal_11_loao7_54pool_plus_591": alt_l7_54_int,
                "internal_11_phase60b_plus_591": alt_60_int,
                "jamendo_20_phase54_plus_591": alt_54_jam,
                "jamendo_20_phase60b_plus_591": alt_60_jam,
                "estimated_review_minutes_per_song_at_12s_per_alt": round(
                    ((alt_60_int + alt_60_jam) * 12.0 / 60.0) / 31.0, 3
                ),
            },
            "_manifest_obj": manifest,
        }
        return ledger, candidate_bundle_60

    if not write_phase60_bundle:
        with ReadOnlyBenchmarkGuard(REPO_ROOT):
            ledger, _ = _execute_core()
    else:
        ledger, candidate_bundle_60 = _execute_core()
        saved_sha = save_selector_bundle_explicitly(
            candidate_bundle_60,
            PHASE60_FROZEN_PATH,
            allow_overwrite_experimental=True,
        )
        ledger["frozen_phase60_bundle"]["bundle_sha256"] = saved_sha  # type: ignore[index]

    manifest_obj = ledger.pop("_manifest_obj")
    if write_outputs:
        write_immutable_experiment_manifest(
            manifest_obj,  # type: ignore[arg-type]
            MANIFEST_PATH,
            allow_overwrite=True,
        )
        LEDGER_PATH.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        README_PATH.write_text(render_phase60_markdown(ledger) + "\n", encoding="utf-8")
    return ledger


def main() -> None:
    ap = argparse.ArgumentParser(description="Run authoritative read-only Phase 6.0 benchmark.")
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable content-addressed disk caching of acoustic profiles.",
    )
    ap.add_argument(
        "--write-phase60-bundle",
        action="store_true",
        help="Explicitly write/update evals/models/phase60_two_stage_selector_frozen.json (default: strictly read-only).",
    )
    args = ap.parse_args()
    out = run_phase60_benchmark(
        use_profile_cache=not args.no_cache,
        write_phase60_bundle=args.write_phase60_bundle,
    )
    print(render_phase60_markdown(out))


if __name__ == "__main__":
    main()
