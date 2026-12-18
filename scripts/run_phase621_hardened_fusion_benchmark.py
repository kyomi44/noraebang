#!/usr/bin/env python3
"""Phase 6.2.1 — Hardened Write-Once Benchmark Runner (`1,757` / `703` / `2,460` / `5,693` / `8,153` Strict Words).

Evaluates hardened `Phase 6.2.1` (`src/deepcuts/intra_phrase_fusion.py`) addressing all 4 findings
from Astra's independent Phase 6.2 audit (`kyomi44/noraebang@8dae8a5`):
1. Identical benchmark <-> production selective window budgets (`p59_only` 113-window zero-extra-GPU
   budget AND `p59 U select_phase62_disagreement_windows` selective budget vs all 178 cached windows,
   with unexecuted windows treated as unknown evidence).
2. `6.2.1A` (Pre-Registered Primary Challenger for unseen songs `#15-#17`): strong-attack neighbor
   splitting/protection, `TrimmedPrecedingRelease` logging, and `NaN`/token-parity hygiene.
3. `6.2.1B` (Separate Experimental Release Arm): Wav2Vec2 CTC phonetic continuity + next-distinct-ASR
   caps + articulation checks across BOTH phrase-interior and line-final words.
4. `6.2.1C` (Surgical Sub-Span Studio `INTRA-PHRASE ALT` Preview): Incremental `6.2.1C`-only evaluation
   over `6.2.1A` separating blind stress-test acceptance (`0` new severe errors) from word-safe oracle
   selection (never substituting one severe error for another), with exact `max(|Δstart|, |Δend|)`
   recorded in `review_disagreement_ms`.
5. Write-once run directory (`evals/runs/phase621_hardened_fusion/`, `allow_overwrite=False`) recording
   all 5 cohort protocol pairs plus SHA-256 digests of engine, runner, caches, bundles, and selected
   windows while leaving historical `evals/runs/phase62_intraphrase_fusion/` immutable.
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
PHASE60_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase60_two_stage_selector_frozen.json"

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase621_hardened_fusion"
LEDGER_PATH = OUT_DIR / "phase621_ledger.json"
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


def _evaluate_incremental_621c_over_base(
    lines_with_alts_by_song: dict[str, list[Any]],
    base_without_new_alts_by_song: dict[str, list[Any]],
    clips_by_song: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Isolate `6.2.1C` new `INTRA-PHRASE ALT` offers strictly over `base_without_new_alts_by_song`
    (`6.2.1A`), separating:
    1. `blind_stress_accept_all`: applying every new `INTRA-PHRASE ALT` offer unconditionally.
    2. `oracle_word_safe_new_only`: applying new `INTRA-PHRASE ALT` offers that increase `(onsets, both)`
       with ZERO newly created word-level severe errors (`>1000ms`) on either start or end (never
       substituting one severe error for another).
    """
    from deepcuts.corrections import _verified_lines_from_clip_doc, lines_have_token_parity
    from deepcuts.models import Line, Word
    from deepcuts.research_harness import score_authoritative_alignment_corpus

    stress_map: dict[str, list[Line]] = {}
    oracle_new_map: dict[str, list[Line]] = {}
    new_offers = 0
    existing_offers = 0
    oracle_new_taken = 0
    understated_delta_count = 0

    for sname, lns in sorted(lines_with_alts_by_song.items()):
        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        stress_song: list[Line] = []
        oracle_song: list[Line] = []
        for pln, vln in zip(lns, ver_lns, strict=True):
            cp_stress = pln.model_copy(deep=True)
            cp_oracle = pln.model_copy(deep=True)
            if pln.review_alt_words and len(pln.review_alt_words) == len(pln.words):
                is_intra = pln.review_reason == "INTRA-PHRASE ALT"
                if is_intra:
                    new_offers += 1
                    true_max_ms = round(
                        max(
                            max(
                                abs(float(aw.start) - float(bw.start)),  # type: ignore[arg-type]
                                abs(float(aw.end) - float(bw.end)),  # type: ignore[arg-type]
                            )
                            * 1000.0
                            for bw, aw in zip(pln.words, pln.review_alt_words, strict=True)
                        ),
                        1,
                    )
                    stored_ms = float(pln.review_disagreement_ms or 0.0)
                    if true_max_ms > stored_ms + 0.5:
                        understated_delta_count += 1

                    # 1) Blind stress test accepts EVERY new 6.2.1C offer unconditionally
                    cp_stress.words = [
                        Word(
                            text=bw.text,
                            start=aw.start,
                            end=aw.end,
                            role=bw.role,
                            curve=bw.curve
                            if (
                                abs(float(bw.start) - float(aw.start)) < 1e-4  # type: ignore[arg-type]
                                and abs(float(bw.end) - float(aw.end)) < 1e-4  # type: ignore[arg-type]
                            )
                            else None,
                        )
                        for bw, aw in zip(cp_stress.words, pln.review_alt_words, strict=True)
                    ]

                    # 2) Word-safe oracle checks zero newly created severe errors on ANY word edge!
                    if lines_have_token_parity(pln, vln):
                        b_on = a_on = b_bo = a_bo = 0
                        new_word_sev = 0
                        for bw, aw, vw in zip(
                            pln.words, pln.review_alt_words, vln.words, strict=True
                        ):
                            gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
                            bo_e = round(abs(float(bw.start) - gs) * 1000.0, 3)  # type: ignore[arg-type]
                            br_e = round(abs(float(bw.end) - ge) * 1000.0, 3)  # type: ignore[arg-type]
                            ao_e = round(abs(float(aw.start) - gs) * 1000.0, 3)  # type: ignore[arg-type]
                            ar_e = round(abs(float(aw.end) - ge) * 1000.0, 3)  # type: ignore[arg-type]
                            b_on += int(bo_e <= 100.0)
                            a_on += int(ao_e <= 100.0)
                            b_bo += int(bo_e <= 100.0 and br_e <= 100.0)
                            a_bo += int(ao_e <= 100.0 and ar_e <= 100.0)
                            if (ao_e > 1000.0 and bo_e <= 1000.0) or (
                                ar_e > 1000.0 and br_e <= 1000.0
                            ):
                                new_word_sev += 1
                        if new_word_sev == 0 and (a_on, a_bo) > (b_on, b_bo):
                            oracle_new_taken += 1
                            cp_oracle.words = [
                                Word(
                                    text=bw.text,
                                    start=aw.start,
                                    end=aw.end,
                                    role=bw.role,
                                    curve=bw.curve
                                    if (
                                        abs(float(bw.start) - float(aw.start)) < 1e-4  # type: ignore[arg-type]
                                        and abs(float(bw.end) - float(aw.end)) < 1e-4  # type: ignore[arg-type]
                                    )
                                    else None,
                                )
                                for bw, aw in zip(
                                    cp_oracle.words, pln.review_alt_words, strict=True
                                )
                            ]
                else:
                    existing_offers += 1
            stress_song.append(cp_stress)
            oracle_song.append(cp_oracle)
        stress_map[sname] = stress_song
        oracle_new_map[sname] = oracle_song

    return {
        "new_621c_offers_count": new_offers,
        "existing_591_offers_count": existing_offers,
        "oracle_word_safe_new_offers_taken": oracle_new_taken,
        "understated_disagreement_ms_count": understated_delta_count,
        "blind_stress_accept_all": score_authoritative_alignment_corpus(
            stress_map, clips_by_song, control_preds_by_song=base_without_new_alts_by_song
        ),
        "oracle_word_safe_new_only": score_authoritative_alignment_corpus(
            oracle_new_map, clips_by_song, control_preds_by_song=base_without_new_alts_by_song
        ),
    }


def render_phase621_markdown(ledger: dict[str, Any]) -> str:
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
    c_inc = ledger["incremental_621c_only_over_621a"]["all_34"]
    wprov = ledger["code_and_window_provenance"]
    ctel = ledger["cache_telemetry"]

    lines = [
        "# Phase 6.2.1 — Hardened Cross-Encoder Intra-Phrase Fusion (`6.2.1A`), Phonetic-Continuity Releases (`6.2.1B`), and Surgical Sub-Span Studio `ALT` (`6.2.1C`)",
        "",
        f"- **Active Production Reference:** `{ledger['active_production_control']}` (`{ledger['active_promoted_bundle']}`); **Pre-Registered Primary Challenger for Songs `#15-#17`:** `{ledger['pre_registered_primary_challenger']}` (`outcome = {ledger['outcome_decision']}`).",
        f"- **Window-Budget Parity:** `p59_only_windows = {wprov['p59_only_window_count']}`, `p621_selective_union_windows = {wprov['p621_selective_union_window_count']}` (`+{wprov['p621_incremental_extra_windows']}` extra windows across 34 songs, `{wprov['p621_incremental_extra_audio_s']:.1f}s` audio) vs `all_cached_windows = {wprov['all_cached_window_count']}` -> **`{ledger['Selective_vs_All178_window_timestamp_diffs_on_621A']}` timestamp differences**.",
        f"- **Read-Only & Cache Telemetry:** `read_only_benchmark = {ledger['read_only_benchmark']}`, `gpu_calls = {ledger['gpu_calls']}`, `wall_clock = {ledger['benchmark_wall_clock_s']:.2f}s` (`profile_hits={ctel['profile_hits']}`, `profile_misses={ctel['profile_misses']}`).",
        "",
        "## 1. Cohort E — All `34` Songs Matched (`LOAO-10` Internal-14 + Frozen External-20 = `8,153` Words, `1,299` Lines)",
        "",
        "| Arm (`All-34` Matched) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`5.9.1` Production Control", c34["control_591"]),
        _row(
            "`+ 6.2.1A` (`5.9` Window Budget Only — `0` Extra Windows)",
            c34["plus_621a_strict_p59_windows_only"],
        ),
        _row(
            "**`+ 6.2.1A` (Primary Challenger — Selective Window Budget)**",
            c34["plus_621a_selective_windows"],
        ),
        _row(
            "`+ 6.2.1B` Only (Experimental Phonetic-Continuity Releases)",
            c34["plus_621b_releases_only"],
        ),
        _row(
            "`+ 6.2.1A + 6.2.1B` (Experimental Release Challenger)",
            c34["plus_621ab_experimental_releases"],
        ),
        "",
        "## 2. Incremental `6.2.1C` Surgical `INTRA-PHRASE ALT` Isolation (Strictly Over `6.2.1A`, Excluding Existing `5.9.1` Offers)",
        "",
        f"- **Offers Surfaced (`All-34`):** `{c_inc['new_621c_offers_count']}` surgical `INTRA-PHRASE ALT` lines (`{c_inc['oracle_word_safe_new_offers_taken']}` word-safe helpful; `understated_disagreement_ms_count = {c_inc['understated_disagreement_ms_count']}`).",
        "",
        "| `6.2.1C` Policy Over `6.2.1A` (`All-34`) | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row(
            "Blind Stress Test (Accept All New `6.2.1C` Offers)", c_inc["blind_stress_accept_all"]
        ),
        _row("Word-Safe Oracle (New `6.2.1C` Offers Only)", c_inc["oracle_word_safe_new_only"]),
        "",
        "## 3. Cohort A (`Internal-11` `LOAO-7`), Cohort B (`Phase 6.1 Unsealed-3` Retrospective), Cohort C (`Internal-14` `LOAO-10`), Cohort D (`Jamendo-20`)",
        "",
        "| Cohort / Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`Internal-11 LOAO-7` · `5.9.1` Control", c11["control_591"]),
        _row("`Internal-11 LOAO-7` · `+ 6.2.1A`", c11["plus_621a_selective_windows"]),
        _row("`Internal-11 LOAO-7` · `+ 6.2.1A+B`", c11["plus_621ab_experimental_releases"]),
        _row("`Phase 6.1 Unsealed-3` (Retrospective) · Sealed `5.9.1`", c3["control_591"]),
        _row(
            "`Phase 6.1 Unsealed-3` (Retrospective) · `+ 6.2.1A`", c3["plus_621a_selective_windows"]
        ),
        _row(
            "`Phase 6.1 Unsealed-3` (Retrospective) · `+ 6.2.1A+B`",
            c3["plus_621ab_experimental_releases"],
        ),
        _row("`Internal-14 LOAO-10` · `5.9.1` Control", c14["control_591"]),
        _row("`Internal-14 LOAO-10` · `+ 6.2.1A`", c14["plus_621a_selective_windows"]),
        _row("`Internal-14 LOAO-10` · `+ 6.2.1A+B`", c14["plus_621ab_experimental_releases"]),
        _row("`Jamendo-20 External-Dev` · `5.9.1` Control", c20["control_591"]),
        _row("`Jamendo-20 External-Dev` · `+ 6.2.1A`", c20["plus_621a_selective_windows"]),
        _row("`Jamendo-20 External-Dev` · `+ 6.2.1A+B`", c20["plus_621ab_experimental_releases"]),
        "",
    ]
    return "\n".join(lines)


def run_phase621_benchmark(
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
    from deepcuts.intra_phrase_fusion import (
        run_phase62_intraphrase_fusion,
        select_phase62_disagreement_windows,
    )
    from deepcuts.models import Line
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
                    f"Write-once Phase 6.2.1 artifact already exists (refusing overwrite): {out_p}"
                )

    t_start = time.perf_counter()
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
                "sealed_p59_win_ids": None,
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
                "sealed_p59_win_ids": None,
            }

        # 1c) 5 Blind-Freeze Songs (#10 Salem Sisters .. #14 Christmas)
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
            full_nano_m = dict_lines_to_models(
                fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            )
            all_cw = fdoc["cohere_raw_outputs"]["all_candidate_windows"]
            sealed_591 = None
            sealed_win_ids = None
            if not is_11:
                p59_raw = fdoc["frozen_arms"]["p59_production_review_only"]
                sealed_591 = [
                    Line.model_validate(x)
                    for x in (p59_raw["lines"] if isinstance(p59_raw, dict) else p59_raw)
                ]
                sp2_ids = set(
                    fdoc["cohere_compute_and_windowing"].get("selective_p2_window_ids", [])
                )
                p59_extra = {
                    str(w["window_id"])
                    for w in select_phase59_disagreement_windows(all_cw, sealed_591, full_nano_m)
                }
                sealed_win_ids = sp2_ids | p59_extra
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
                "full_nano": full_nano_m,
                "asr_doc": fs["cohere_verbatim_asr_10ms"],
                "pre_wins": all_cw,
                "use_raw": False,
                "is_int11": is_11,
                "sealed_p591": sealed_591,
                "sealed_p59_win_ids": sealed_win_ids,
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

        all_protocol_specs: list[dict[str, Any]] = []

        def _evaluate_cohort(
            base_591_map: dict[str, list[Line]],
            p59_win_ids_map: dict[str, set[str]],
            meta_map: dict[str, dict[str, Any]],
            *,
            input_fps: dict[str, str],
            protocol_kind: str,
        ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            clips = {k: meta_map[k]["clip"] for k in base_591_map}
            arm_a_p59_only: dict[str, list[Line]] = {}
            arm_a_sel: dict[str, list[Line]] = {}
            arm_a_all178: dict[str, list[Line]] = {}
            arm_b: dict[str, list[Line]] = {}
            arm_ab_sel: dict[str, list[Line]] = {}
            arm_ac_sel: dict[str, list[Line]] = {}

            n_edits = n_trimmed = n_exts = 0
            p59_win_cnt = p621_union_cnt = all_win_cnt = 0
            extra_win_cnt = 0
            extra_audio_s = 0.0
            selected_win_ids_by_song: dict[str, list[str]] = {}

            for sname, b_lns in sorted(base_591_map.items()):
                m = meta_map[sname]
                cand_wins = list(m["pre_wins"] or [])
                p59_ids = set(p59_win_ids_map[sname])
                p621_specs = select_phase62_disagreement_windows(
                    cand_wins, b_lns, m["full_nano"], profile=m["prof"], asr_doc=m["asr_doc"]
                )
                p621_ids = {str(w["window_id"]) for w in p621_specs if w.get("window_id")}
                union_ids = p59_ids | p621_ids
                extra_ids = p621_ids - p59_ids

                p59_wins = [w for w in cand_wins if str(w.get("window_id", "")) in p59_ids]
                sel_wins = [w for w in cand_wins if str(w.get("window_id", "")) in union_ids]

                p59_win_cnt += len(p59_wins)
                p621_union_cnt += len(sel_wins)
                all_win_cnt += len(cand_wins)
                extra_win_cnt += len(extra_ids)
                for w in cand_wins:
                    if str(w.get("window_id", "")) in extra_ids:
                        w_end = float(
                            w["window_end_s"]
                            if w.get("window_end_s") is not None
                            else w.get("win_end_s", 0.0)
                        )
                        w_start = float(
                            w["window_start_s"]
                            if w.get("window_start_s") is not None
                            else w.get("win_start_s", 0.0)
                        )
                        extra_audio_s += max(0.0, w_end - w_start)
                selected_win_ids_by_song[sname] = sorted(union_ids)

                ra_p59 = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    p59_wins,
                    m["prof"],
                    candidate_windows=cand_wins,
                    enable_62a_onsets=True,
                    enable_62b_releases=False,
                    enable_62c_review_queue=False,
                )
                ra_sel = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    sel_wins,
                    m["prof"],
                    candidate_windows=cand_wins,
                    enable_62a_onsets=True,
                    enable_62b_releases=False,
                    enable_62c_review_queue=False,
                )
                ra_all = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    cand_wins,
                    m["prof"],
                    candidate_windows=cand_wins,
                    enable_62a_onsets=True,
                    enable_62b_releases=False,
                    enable_62c_review_queue=False,
                )
                rb = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    sel_wins,
                    m["prof"],
                    candidate_windows=cand_wins,
                    enable_62a_onsets=False,
                    enable_62b_releases=True,
                    enable_62c_review_queue=False,
                )
                rab = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    sel_wins,
                    m["prof"],
                    candidate_windows=cand_wins,
                    enable_62a_onsets=True,
                    enable_62b_releases=True,
                    enable_62c_review_queue=False,
                )
                rac = run_phase62_intraphrase_fusion(
                    b_lns,
                    m["full_nano"],
                    m["asr_doc"],
                    sel_wins,
                    m["prof"],
                    candidate_windows=cand_wins,
                    enable_62a_onsets=True,
                    enable_62b_releases=False,
                    enable_62c_review_queue=True,
                )

                arm_a_p59_only[sname] = ra_p59.lines
                arm_a_sel[sname] = ra_sel.lines
                arm_a_all178[sname] = ra_all.lines
                arm_b[sname] = rb.lines
                arm_ab_sel[sname] = rab.lines
                arm_ac_sel[sname] = rac.lines

                n_edits += len(ra_sel.onset_edits)
                n_trimmed += len(ra_sel.trimmed_preceding_releases)
                n_exts += len(rab.release_extensions)

            spec_ctrl = build_loao_protocol_spec(
                f"{protocol_kind}_ctrl591",
                base_591_map,
                clips,
                input_fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            spec_a = build_loao_protocol_spec(
                f"{protocol_kind}_p621a",
                arm_a_sel,
                clips,
                input_fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            spec_ab = build_loao_protocol_spec(
                f"{protocol_kind}_p621ab",
                arm_ab_sel,
                clips,
                input_fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            assert_matched_experiment_protocol(spec_ctrl, spec_a)
            assert_matched_experiment_protocol(spec_ctrl, spec_ab)
            all_protocol_specs.extend([spec_ctrl, spec_a, spec_ab])

            sel_vs_all_diffs = sum(
                1
                for s in arm_a_sel
                for l1, l2 in zip(arm_a_sel[s], arm_a_all178[s], strict=True)
                for w1, w2 in zip(l1.words, l2.words, strict=True)
                if (w1.start, w1.end) != (w2.start, w2.end)
            )

            scores = {
                "onset_edits_count": n_edits,
                "trimmed_preceding_releases_count": n_trimmed,
                "release_extensions_count": n_exts,
                "selective_vs_all_windows_timestamp_diffs_621a": sel_vs_all_diffs,
                "control_591": score_authoritative_alignment_corpus(
                    base_591_map, clips, control_preds_by_song=base_591_map
                ),
                "plus_621a_strict_p59_windows_only": score_authoritative_alignment_corpus(
                    arm_a_p59_only, clips, control_preds_by_song=base_591_map
                ),
                "plus_621a_selective_windows": score_authoritative_alignment_corpus(
                    arm_a_sel, clips, control_preds_by_song=base_591_map
                ),
                "plus_621b_releases_only": score_authoritative_alignment_corpus(
                    arm_b, clips, control_preds_by_song=base_591_map
                ),
                "plus_621ab_experimental_releases": score_authoritative_alignment_corpus(
                    arm_ab_sel, clips, control_preds_by_song=base_591_map
                ),
            }
            c_only = _evaluate_incremental_621c_over_base(arm_ac_sel, arm_a_sel, clips)
            win_meta = {
                "p59_only_window_count": p59_win_cnt,
                "p621_selective_union_window_count": p621_union_cnt,
                "p621_incremental_extra_windows": extra_win_cnt,
                "p621_incremental_extra_audio_s": round(extra_audio_s, 3),
                "all_cached_window_count": all_win_cnt,
                "selected_window_ids_by_song": selected_win_ids_by_song,
                "selective_vs_all_windows_timestamp_diffs_621a": sel_vs_all_diffs,
            }
            return (scores, c_only, win_meta)

        # Cohort A: Internal-11 LOAO-7
        int11_meta = {k: m for k, m in int14.items() if m["is_int11"]}
        int11_fps = {k: input_fps_int14[k] for k in int11_meta}
        base591_l7_11, wids_l7_11 = _run_591_with_window_ids(
            cv_loao7_54["selected_lines_by_song"], int11_meta
        )
        cohort_a_scores, c_only_a, _ = _evaluate_cohort(
            base591_l7_11, wids_l7_11, int11_meta, input_fps=int11_fps, protocol_kind="loao_7fold"
        )

        # Cohort B: Phase 6.1 Unsealed-3 (Retrospective Post-Unseal)
        p61_3_meta = {k: m for k, m in int14.items() if not m["is_int11"]}
        p61_3_fps = {k: input_fps_int14[k] for k in p61_3_meta}
        sealed_591_3 = {k: m["sealed_p591"] for k, m in p61_3_meta.items()}
        sealed_wids_3 = {k: set(m["sealed_p59_win_ids"]) for k, m in p61_3_meta.items()}
        cohort_b_scores, c_only_b, _ = _evaluate_cohort(
            sealed_591_3,
            sealed_wids_3,
            p61_3_meta,
            input_fps=p61_3_fps,
            protocol_kind="retrospective_post_unseal_3",
        )

        # Cohort C: Internal-14 LOAO-10
        base591_l10_54, wids_l10_14 = _run_591_with_window_ids(
            cv_loao10_54["selected_lines_by_song"], int14
        )
        cohort_c_scores, c_only_c, _ = _evaluate_cohort(
            base591_l10_54,
            wids_l10_14,
            int14,
            input_fps=input_fps_int14,
            protocol_kind="loao_10fold",
        )

        # Cohort D: External Jamendo-20
        base591_jam, wids_jam = _run_591_with_window_ids(sel_54_jam, jam20)
        cohort_d_scores, c_only_d, _ = _evaluate_cohort(
            base591_jam,
            wids_jam,
            jam20,
            input_fps=input_fps_jam,
            protocol_kind="frozen_external_dev_20",
        )

        # Cohort E: All-34 Matched End-to-End (LOAO-10 Internal-14 + Frozen External-20)
        all34_ctrl = {**base591_l10_54, **base591_jam}
        all34_wids = {**wids_l10_14, **wids_jam}
        all34_meta = {**int14, **jam20}
        all34_fps = {**input_fps_int14, **input_fps_jam}
        cohort_e_scores, c_only_e, win_meta_34 = _evaluate_cohort(
            all34_ctrl,
            all34_wids,
            all34_meta,
            input_fps=all34_fps,
            protocol_kind="all34_loao10_plus_frozen20",
        )

        wall_s = round(time.perf_counter() - t_start, 3)
        ctel = p_cache.telemetry_dict()

        engine_sha = _sha256_file(REPO_ROOT / "src" / "deepcuts" / "intra_phrase_fusion.py")
        runner_sha = _sha256_file(Path(__file__).resolve())
        p55_sha = _sha256_file(P55_RAW_CACHE_PATH)
        p56_sha = _sha256_file(P56_COHERE_CACHE_PATH)

        manifest = build_immutable_experiment_manifest(
            experiment_id="phase621_hardened_intraphrase_fusion_v1",
            hypothesis=(
                "Under identical production selective window budgets (treating unexecuted disputed "
                "windows as unknown evidence), hardened cross-encoder onset fusion (6.2.1A) recovers "
                "interior word drift with zero lost accurate onsets and zero strong-attack neighbor "
                "drags; phonetic-continuity-guarded sustained release repair (6.2.1B, experimental) "
                "stops when Wav2Vec2 CTC foreign phoneme mass or next-ASR tokens indicate continuous "
                "singing across distinct words; and surgical sub-span INTRA-PHRASE ALT proposals "
                "(6.2.1C) eliminate blind-acceptance severe errors."
            ),
            active_promoted_bundle_path=PHASE591_FROZEN_PATH,
            evaluated_bundle_paths=[PHASE54_FROZEN_PATH, PHASE591_FROZEN_PATH, PHASE60_FROZEN_PATH],
            protocol_specs=all_protocol_specs,
            audio_fingerprints_by_song=audio_fps_by_song,
            cache_telemetry=ctel,
            benchmark_wall_clock_s=wall_s,
            outcome_decision="pre_register_621a_for_songs_15_17_keep_591_production_default",
            summary_metrics={
                "all34_control_591": cohort_e_scores["control_591"],
                "all34_plus_621a_selective": cohort_e_scores["plus_621a_selective_windows"],
                "all34_plus_621a_p59_budget_only": cohort_e_scores[
                    "plus_621a_strict_p59_windows_only"
                ],
                "all34_plus_621ab_experimental": cohort_e_scores[
                    "plus_621ab_experimental_releases"
                ],
                "intra_phrase_fusion_py_sha256": engine_sha,
                "benchmark_runner_py_sha256": runner_sha,
            },
            repo_root=REPO_ROOT,
        )

        ledger: dict[str, Any] = {
            "phase": "6.2.1",
            "title": "Hardened Cross-Encoder Intra-Phrase Fusion (6.2.1A), Experimental Phonetic-Continuity Releases (6.2.1B), and Surgical Sub-Span Studio ALT (6.2.1C)",
            "git_head_at_run": _git_head_short(),
            "gpu_calls": 0,
            "read_only_benchmark": True,
            "active_production_control": "phase591_review_only",
            "pre_registered_primary_challenger": "phase621a_hardened_onsets",
            "pre_registered_experimental_release_arm": "phase621ab_experimental_releases",
            "outcome_decision": "pre_register_621a_for_songs_15_17_keep_591_production_default",
            "active_promoted_bundle": "evals/models/phase591_two_stage_selector_frozen.json",
            "jamendolyrics_training_excluded": True,
            "benchmark_wall_clock_s": wall_s,
            "cache_telemetry": ctel,
            "experiment_manifest_sha256": str(manifest["manifest_sha256"]),
            "Selective_vs_All178_window_timestamp_diffs_on_621A": win_meta_34[
                "selective_vs_all_windows_timestamp_diffs_621a"
            ],
            "code_and_window_provenance": {
                "intra_phrase_fusion_py_sha256": engine_sha,
                "benchmark_runner_py_sha256": runner_sha,
                "cohere_nano_raw_29songs_sha256": p55_sha,
                "cohere_nano_phase56_windows_sha256": p56_sha,
                **win_meta_34,
            },
            "cohort_a_internal_11_loao7": cohort_a_scores,
            "cohort_b_phase61_unsealed_3_retrospective": cohort_b_scores,
            "cohort_c_internal_14_loao10": cohort_c_scores,
            "cohort_d_external_jamendo_20": cohort_d_scores,
            "cohort_e_all_34_songs_matched": cohort_e_scores,
            "incremental_621c_only_over_621a": {
                "internal_11": c_only_a,
                "phase61_3": c_only_b,
                "internal_14": c_only_c,
                "jamendo_20": c_only_d,
                "all_34": c_only_e,
            },
        }

    if write_outputs:
        write_immutable_experiment_manifest(
            manifest,
            MANIFEST_PATH,
            allow_overwrite=False,
        )
        _write_text_exclusive(
            LEDGER_PATH,
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n",
        )
        _write_text_exclusive(
            README_PATH,
            render_phase621_markdown(ledger) + "\n",
        )

    return ledger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    ledger = run_phase621_benchmark(
        use_profile_cache=not args.no_cache,
        write_outputs=not args.no_write,
    )
    print(render_phase621_markdown(ledger))


if __name__ == "__main__":
    main()
