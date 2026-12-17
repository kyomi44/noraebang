#!/usr/bin/env python3
"""Phase 5.9 Uniform 31-Song Benchmark & Split Scoreboard Runner (`0` GPU calls, `0` selector retraining).

Evaluates all Phase 5.9 mechanisms separately and together on ONE uniform Phase 5.8 baseline across:
- `11` internal ear-verified songs (`9` earlier LOAO-5 tracks + prospective unseen #10 *Salem Sisters*
  + prospective unseen #11 *Radiation* = `1,767` matched words across `306` lines; `1,777` with
  *Salem Sisters* `183w` token-normalized match).
- `20` External-Dev `JamendoLyrics` tracks (`5,693` matched words across `868` lines; strictly
  excluded from selector training).
- Separate Anchor-Free regime evaluation on *Salem Sisters* and *Radiation*.
- Separate Phase 5.9E Audio-Only Free-ASR Word Error Rate (`WER`) vs Supplied-Lyric Timing Accuracy,
  plus Studio `ALT` Review Queue burden & error capture.
"""

from __future__ import annotations

import glob
import json
import subprocess
import sys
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

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase59_release_ungated_and_opening"
LEDGER_PATH = OUT_DIR / "phase59_ledger.json"
README_PATH = OUT_DIR / "README.md"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _compare_arm_against_control(
    arm_preds: dict[str, list],
    ctrl_preds: dict[str, list],
    clips_by_song: dict[str, dict],
) -> dict[str, object]:
    from deepcuts.corrections import (
        _verified_lines_from_clip_doc,
        lines_have_token_parity,
        score_both_boundaries_corpus,
    )
    from deepcuts.dual_lane import count_dual_lane_overlaps

    sc = score_both_boundaries_corpus(
        arm_preds,
        clips_by_song,
        fail_on_unexpected_mismatch=True,
    )
    on_gained = on_lost = rel_gained = rel_lost = 0
    sev_on_removed = sev_on_created = sev_rel_removed = sev_rel_created = 0
    lead_overlaps = back_overlaps = 0

    for sname, clip_doc in clips_by_song.items():
        ver_lns = _verified_lines_from_clip_doc(clip_doc)
        a_lns = arm_preds[sname]
        c_lns = ctrl_preds[sname]
        lo, bo = count_dual_lane_overlaps(a_lns)
        lead_overlaps += lo
        back_overlaps += bo
        for li in range(min(len(ver_lns), len(a_lns), len(c_lns))):
            vln, aln, cln = ver_lns[li], a_lns[li], c_lns[li]
            if not lines_have_token_parity(aln, vln) or not lines_have_token_parity(cln, vln):
                continue
            for vw, aw, cw in zip(vln.words, aln.words, cln.words, strict=True):
                gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
                a_on = round(abs(float(aw.start) - gs) * 1000.0, 3) if aw.start is not None else 1e9
                c_on = round(abs(float(cw.start) - gs) * 1000.0, 3) if cw.start is not None else 1e9
                a_re = round(abs(float(aw.end) - ge) * 1000.0, 3) if aw.end is not None else 1e9
                c_re = round(abs(float(cw.end) - ge) * 1000.0, 3) if cw.end is not None else 1e9

                on_gained += int(a_on <= 100.0 < c_on)
                on_lost += int(c_on <= 100.0 < a_on)
                rel_gained += int(a_re <= 100.0 < c_re)
                rel_lost += int(c_re <= 100.0 < a_re)

                sev_on_removed += int(a_on <= 1000.0 < c_on)
                sev_on_created += int(c_on <= 1000.0 < a_on)
                sev_rel_removed += int(a_re <= 1000.0 < c_re)
                sev_rel_created += int(c_re <= 1000.0 < a_re)

    return {
        "matched_words": sc["matched_words"],
        "matched_lines": sc["matched_lines"],
        "onsets_100ms_hits": sc["onsets_100ms_hits"],
        "onsets_100ms_pct": round(float(sc["onsets_100ms_pct"]), 2),
        "onsets_gained": on_gained,
        "onsets_lost": on_lost,
        "releases_100ms_hits": sc["releases_100ms_hits"],
        "releases_100ms_pct": round(float(sc["releases_100ms_pct"]), 2),
        "releases_gained": rel_gained,
        "releases_lost": rel_lost,
        "both_100ms_hits": sc["both_100ms_hits"],
        "both_100ms_pct": round(float(sc["both_100ms_pct"]), 2),
        "complete_lines_onsets_100ms": sc["entire_line_onsets_100ms_hits"],
        "complete_lines_both_100ms": sc["entire_line_both_100ms_hits"],
        "onset_mae_ms": round(float(sc["onset_mae_ms"]), 2),
        "release_mae_ms": round(float(sc["release_mae_ms"]), 2),
        "onset_errors_gt_1s": sc["onset_errors_gt_1s"],
        "release_errors_gt_1s": sc["release_errors_gt_1s"],
        "severe_onsets_removed": sev_on_removed,
        "severe_onsets_created": sev_on_created,
        "severe_releases_removed": sev_rel_removed,
        "severe_releases_created": sev_rel_created,
        "lead_lane_overlaps": lead_overlaps,
        "backing_lane_overlaps": back_overlaps,
    }


def render_phase59_markdown(ledger: dict[str, object]) -> str:
    all31 = ledger["all_31_songs_uniform_ladder"]  # type: ignore[index]
    int11 = ledger["internal_11_songs_uniform_ladder"]  # type: ignore[index]
    jam20 = ledger["external_dev_jamendo_20_songs_uniform_ladder"]  # type: ignore[index]
    rad = ledger["radiation_ablation"]  # type: ignore[index]
    af = ledger["anchor_free_prospective_2songs"]  # type: ignore[index]
    wer = ledger["phase59e_free_asr_wer_vs_timing"]  # type: ignore[index]
    rev = ledger["phase59c_studio_alt_queue"]  # type: ignore[index]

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

    arm_labels = [
        ("uniform_phase58_control", "Uniform `Phase 5.8` Control"),
        ("only_59a_all_line_releases", "`5.9A` Only (All-Line Sustained Releases)"),
        ("only_59d_ungated_solo_rescue", "`5.9D` Only (Ungated Solo-Vocal Rescue)"),
        ("only_59b_opening_repair", "`5.9B` Only (CTC-Guarded Opening Repair)"),
        ("combined_59ad_59b_59c_production", "**`5.9A+D+B+C` Production (`ALT` Queue)**"),
        ("combined_59ad_59b_auto_guarded", "`5.9A+D+B` Experimental Auto-Phrase"),
    ]

    md = [
        "# Phase 5.9 — Uniform 31-Song Ablation Ledger (`5.9A` Releases · `5.9B` Opening · `5.9C` `ALT` Queue · `5.9D` Ungated Solo · `5.9E` Split WER)",
        "",
        f"- **Git Commit (Parent):** `{ledger['git_head_at_run']}` (`gpu_calls = 0`, `selector_weights_retrained = false`, `jamendolyrics_training_excluded = true`)",
        f"- **Phase 5.9C Studio `NANO PHRASE ALT` Queue (`31` Songs):** Queues `{rev['queued_phrase_alt_lines']}` release-preserved whole-phrase Nano proposals across `{rev['songs_with_queued_phrase_alt']}/31` songs (`+{rev['hindsight_onsets_gained_if_accepted']}/-{rev['hindsight_onsets_lost_if_accepted']}` onsets and `-{rev['hindsight_severe_onsets_removed_if_accepted']}/+{rev['hindsight_severe_onsets_created_if_accepted']}` `>1s` onsets if accepted, `0` new severe releases).",
        f"- **Phase 5.9E Free-ASR WER vs Supplied-Lyric Timing:** Internal 11-song audio-only Cohere Nano free-ASR `cleaned WER = {wer['internal_11']['cleaned_wer_pct']:.2f}%` (`raw WER = {wer['internal_11']['raw_wer_pct']:.2f}%`; *Radiation* `WER = {wer['radiation']['cleaned_wer_pct']:.2f}%` due to omitted `P10` refrain & lyric substitutions), External 20-song `JamendoLyrics` free-ASR `cleaned WER = {wer['jamendo_20']['cleaned_wer_pct']:.2f}%` (`raw WER = {wer['jamendo_20']['raw_wer_pct']:.2f}%`).",
        "",
        f"## 1. All 31 Songs Combined Uniform Ladder (`{all31['uniform_phase58_control']['matched_words']}` Words, `{all31['uniform_phase58_control']['matched_lines']}` Lines)",
        "",
        "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[_row(lbl, all31[k]) for k, lbl in arm_labels],
        "",
        f"## 2. Internal 11 Ear-Verified Songs (`{int11['uniform_phase58_control']['matched_words']}` Words, `{int11['uniform_phase58_control']['matched_lines']}` Lines)",
        "",
        "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[_row(lbl, int11[k]) for k, lbl in arm_labels],
        "",
        f"## 3. External-Dev 20 `JamendoLyrics` Songs (`{jam20['uniform_phase58_control']['matched_words']}` Words, `{jam20['uniform_phase58_control']['matched_lines']}` Lines)",
        "",
        "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[_row(lbl, jam20[k]) for k, lbl in arm_labels],
        "",
        "## 4. *LUCY (Cooper B. Handy) — Radiation* (`154` Words, `27` Lines)",
        "",
        "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[_row(lbl, rad[k]) for k, lbl in arm_labels],
        "",
        "## 5. Anchor-Free Regime (*Salem Sisters* + *Radiation*, `327` Strict Words)",
        "",
        "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("Anchor-Free `Phase 5.8` Control", af["uniform_phase58_control"]),
        _row("Anchor-Free **`5.9A+D+B+C` Production**", af["combined_59ad_59b_59c_production"]),
        _row(
            "Anchor-Free `5.9A+D+B` Experimental Auto-Phrase", af["combined_59ad_59b_auto_guarded"]
        ),
        "",
    ]
    return "\n".join(md)


def run_phase59_benchmark() -> dict[str, object]:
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

    from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
    from deepcuts.candidates import _lines_nearly_identical, generate_song_line_candidates
    from deepcuts.corrections import (
        _verified_lines_from_clip_doc,
        load_external_singing_supervision,
    )
    from deepcuts.dual_lane import apply_dual_lane_stem_alignment
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.models import Line
    from deepcuts.phrase_repair import (
        apply_phase59_opening_and_phrase_repairs,
        apply_sustained_vowel_releases,
        apply_ungated_suppressed_vocal_rescues,
        compute_free_asr_wer,
        dict_lines_to_models,
        extract_ungated_vocals_profile,
        propose_interior_phonetic_gap_repairs,
        propose_sustained_vowel_release_candidates,
        propose_ungated_suppressed_vocal_rescues,
        reconcile_p1b_and_selective_p2,
        run_canonical_phase59_post_selector_recipe,
        select_phase59_disagreement_windows,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        build_multi_candidate_song_graph,
        run_two_stage_cv,
    )
    from deepcuts.stages.align import find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p55_cache = json.loads(P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
    p56_cache = json.loads(P56_COHERE_CACHE_PATH.read_text("utf-8"))
    parity_5 = p56_cache["audio_parity_5track_full_songs"]
    win_by_song = p56_cache["disputed_island_windows_by_song"]

    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]

    clips_9: dict[str, dict] = {}
    profiles_9: dict[str, object] = {}
    back_profiles_9: dict[str, object] = {}
    cold_9: dict[str, list[Line]] = {}
    anc_9: dict[str, list[Line]] = {}
    has_anc_9: dict[str, bool] = {}
    dirs_9: dict[str, Path] = {}
    use_raw_9: dict[str, bool] = {}

    for wp in sorted(glob.glob(str(REPO_ROOT / "evals" / "word_clips" / "*.json"))):
        d = json.loads(Path(wp).read_text("utf-8"))
        if not d.get("ear_verified"):
            continue
        raw_name = str(d["song"])
        if raw_name not in cold_dev:
            continue
        canon = f"ear - {raw_name}" if " - " not in raw_name else raw_name
        sd = next(
            p for p in LOCAL_LIBRARY.iterdir() if p.is_dir() and raw_name.lower() in p.name.lower()
        )
        stem_nm = cold_dev[raw_name]["metrics"].get("stem")
        prof = extract_label_free_acoustic_profile(
            sd, stem_name=stem_nm, use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        clips_9[canon] = d
        profiles_9[canon] = prof
        back_profiles_9[canon] = None
        cold_9[canon] = [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]]
        anc_9[canon] = [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]]
        has_anc_9[canon] = True
        dirs_9[canon] = sd
        use_raw_9[canon] = False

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
        lead_ovr = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else None
        back_ovr = (sd / "stems" / "backing.roformer_raw.wav") if use_raw else None
        prof = extract_label_free_acoustic_profile(
            sd,
            stem_name="vocals.wav",
            use_f0=True,
            use_ctc_posteriors=True,
            lead_wav_override=lead_ovr,
            backing_wav_override=back_ovr,
        )
        assert prof is not None
        has_back = (back_ovr is not None and back_ovr.exists()) or (
            sd / "stems" / "backing.wav"
        ).exists()
        b_prof = (
            extract_label_free_acoustic_profile(
                sd,
                stem_name="backing.wav",
                use_f0=False,
                use_ctc_posteriors=False,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if has_back
            else None
        )
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        clips_9[canon] = cdoc
        profiles_9[canon] = prof
        back_profiles_9[canon] = b_prof
        cold_9[canon] = c_lns
        anc_9[canon] = a_lns
        has_anc_9[canon] = bool(sdoc["has_machine_anchors"]) and not is_dup
        dirs_9[canon] = sd
        use_raw_9[canon] = use_raw

    p54_bundle, _ = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json",
        verify_code_sha=True,
    )
    ext_examples, _ = load_external_singing_supervision(EXT_CORPUS_PATH)
    graphs_54_9 = [
        build_multi_candidate_song_graph(
            sname,
            generate_song_line_candidates(
                cold_9[sname],
                anc_9[sname],
                profiles_9[sname],  # type: ignore[arg-type]
                backing_profile=back_profiles_9[sname],  # type: ignore[arg-type]
                has_machine_anchors=has_anc_9[sname],
                **p54_bundle.generator_config,
            ),
            profiles_9[sname],  # type: ignore[arg-type]
            has_machine_anchors=has_anc_9[sname],
        )
        for sname in clips_9
    ]
    cv_54 = run_two_stage_cv(
        graphs_54_9,
        profiles_9,  # type: ignore[arg-type]
        clips_9,
        split_mode="loao",
        external_examples=ext_examples,
    )

    songs_meta: dict[str, dict[str, object]] = {}
    for sname in clips_9:
        p54_lns = [Line.model_validate(x) for x in cv_54["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        raw_entry = parity_5.get(sname) or p55_cache[sname]
        songs_meta[sname] = {
            "cohort": "internal_11",
            "dir": dirs_9[sname],
            "clip": clips_9[sname],
            "prof": profiles_9[sname],
            "p54_lines": p54_lns,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(sname, []),
            "use_raw": use_raw_9[sname],
        }

    # Add Salem Sisters (#10) and Radiation (#11) from sealed pre-inspection freezes
    af_meta: dict[str, dict[str, object]] = {}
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
        sname = str(gdoc["song"])
        sd = LOCAL_LIBRARY / sname
        prof = extract_label_free_acoustic_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        p54_raw = fdoc["frozen_arms"]["phase54_baseline"]
        p54_lns = [
            Line.model_validate(x)
            for x in (p54_raw["lines"] if isinstance(p54_raw, dict) else p54_raw)
        ]
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        full_nano = dict_lines_to_models(
            fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
        )
        songs_meta[sname] = {
            "cohort": "internal_11",
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "p54_lines": p54_lns,
            "full_nano": full_nano,
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": fdoc["cohere_raw_outputs"]["all_candidate_windows"],
            "use_raw": False,
        }
        af_raw = fdoc["frozen_arms"]["anchor_free_phase54_baseline"]
        af_lns = [
            Line.model_validate(x)
            for x in (af_raw["lines"] if isinstance(af_raw, dict) else af_raw)
        ]
        af_meta[sname] = {
            "cohort": "anchor_free_2",
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "p54_lines": af_lns,
            "full_nano": full_nano,
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": fdoc["cohere_raw_outputs"]["anchor_free_candidate_windows"],
            "use_raw": False,
        }

    # Add 20 External-Dev JamendoLyrics songs
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"
    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist, title = str(tr["artist"]), str(tr["title"])
        sname = f"{artist} - {title}"
        sd = _find_jamendo_song_dir(j_lib, artist, title)
        assert sd is not None
        prof = extract_label_free_acoustic_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        b_prof = (
            extract_label_free_acoustic_profile(
                sd, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=False
            )
            if (sd / "stems" / "backing.wav").exists()
            else None
        )
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        cdoc = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)
        p54_cands = generate_song_line_candidates(
            c_lns,
            dup_anc,
            prof,
            backing_profile=b_prof,
            has_machine_anchors=False,
            **p54_bundle.generator_config,
        )
        g54 = build_multi_candidate_song_graph(sname, p54_cands, prof, has_machine_anchors=False)
        p54_lns = p54_bundle.selector.predict(g54, prof).selected_lines
        raw_entry = p55_cache[sname]
        songs_meta[sname] = {
            "cohort": "jamendo_20",
            "dir": sd,
            "clip": cdoc,
            "prof": prof,
            "p54_lines": p54_lns,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(sname, []),
            "use_raw": False,
        }

    def _run_suite_on_group(meta_group: dict[str, dict[str, object]]) -> dict[str, object]:
        arms: dict[str, dict[str, list[Line]]] = {
            "uniform_phase58_control": {},
            "only_59a_all_line_releases": {},
            "only_59d_ungated_solo_rescue": {},
            "only_59b_opening_repair": {},
            "combined_59ad_59b_59c_production": {},
            "combined_59ad_59b_auto_guarded": {},
        }
        solo_rescues_log = []
        melisma_blocks_log = []
        queued_alt_log = []
        budgeted_win_cnt = 0
        budgeted_win_audio_s = 0.0

        for sname, m in meta_group.items():
            sd: Path = m["dir"]  # type: ignore[assignment]
            prof = m["prof"]
            asr_doc: dict[str, object] = m["asr_doc"]  # type: ignore[assignment]
            asr_chunks: list[dict[str, object]] = asr_doc["chunks"]  # type: ignore[assignment]
            pre_wins: list[dict[str, object]] = m["pre_wins"]  # type: ignore[assignment]
            full_nano: list[Line] = m["full_nano"]  # type: ignore[assignment]
            p54_lns: list[Line] = m["p54_lines"]  # type: ignore[assignment]

            b57 = reconcile_p1b_and_selective_p2(
                p54_lns,
                full_nano,
                asr_chunks,
                alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
                unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
                precomputed_window_results=pre_wins,
                profile=prof,
                mode="selective_p2",
                use_sustained_release_repair=True,
                include_unswitched_releases=False,
            )
            lns58 = [x.model_copy(deep=True) for x in b57.primary_lines]

            choir_spans: list[tuple[float, float]] = []
            lf_levels: list[float] = []
            lf_fs = 0.05
            lp_clean = None
            bp_clean = None
            gut = True
            if (sd / "stems" / "lead.wav").exists() and (sd / "stems" / "backing.wav").exists():
                l_ovr = (
                    (sd / "stems" / "lead.roformer_raw.wav")
                    if m.get("use_raw")
                    else (sd / "stems" / "lead.wav")
                )
                b_ovr = (
                    (sd / "stems" / "backing.roformer_raw.wav")
                    if m.get("use_raw")
                    else (sd / "stems" / "backing.wav")
                )
                lf = extract_vocal_features(l_ovr, use_vad=False, use_f0=False)
                bf = extract_vocal_features(b_ovr, use_vad=False, use_f0=False)
                lf_levels, lf_fs = lf.levels_db, lf.frame_s
                gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
                choir_spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
                if not gut:
                    lp_clean = extract_label_free_acoustic_profile(
                        sd,
                        stem_name="lead.wav",
                        use_f0=True,
                        use_ctc_posteriors=False,
                        lead_wav_override=l_ovr,
                        backing_wav_override=b_ovr,
                    )
                    bp_clean = extract_label_free_acoustic_profile(
                        sd,
                        stem_name="backing.wav",
                        use_f0=False,
                        use_ctc_posteriors=True,
                        lead_wav_override=l_ovr,
                        backing_wav_override=b_ovr,
                    )
                    lns58 = apply_dual_lane_stem_alignment(
                        lns58, lp_clean, bp_clean, is_lead_gutted=False
                    ).lines

            arms["uniform_phase58_control"][sname] = lns58

            # 1) 5.9A Only: All-line sustained-vowel release extension on top of Phase 5.8
            rc_all, _ = propose_sustained_vowel_release_candidates(
                lns58,
                ["base"] * len(lns58),
                prof,
                asr_chunks,
                include_unswitched_lines=True,
            )
            lns_59a = (
                apply_sustained_vowel_releases(lns58, rc_all)
                if rc_all
                else [x.model_copy(deep=True) for x in lns58]
            )
            arms["only_59a_all_line_releases"][sname] = lns_59a

            # 2) 5.9D Only: Ungated solo-vocal rescue on top of Phase 5.8
            lns_59d_only = [x.model_copy(deep=True) for x in lns58]
            rescues_here = []
            if choir_spans and lf_levels:
                u_prof = extract_ungated_vocals_profile(sd, use_f0=True)
                rescues_here = propose_ungated_suppressed_vocal_rescues(
                    lns58, prof, u_prof, lf_levels, lf_fs, choir_spans
                )
                if rescues_here:
                    lns_59d_only = apply_ungated_suppressed_vocal_rescues(lns58, rescues_here)
                    for r in rescues_here:
                        solo_rescues_log.append(
                            {
                                "song": sname,
                                "line": r.line_idx + 1,
                                "word": r.word_text,
                                "before": [r.original_start_s, r.original_end_s],
                                "after": [r.rescued_start_s, r.rescued_end_s],
                                "reversible_no_lead_mix_span_s": list(
                                    r.reversible_no_lead_mix_span_s
                                ),
                            }
                        )
            arms["only_59d_ungated_solo_rescue"][sname] = lns_59d_only

            # Budgeted pre-selection disagreement windows (5.9B/C)
            sel_59_wins = select_phase59_disagreement_windows(pre_wins, lns58, full_nano)
            budgeted_win_cnt += len(sel_59_wins)
            budgeted_win_audio_s += sum(
                float(w.get("duration_s", float(w["window_end_s"]) - float(w["window_start_s"])))
                for w in sel_59_wins
            )

            # 3) 5.9B Only: CTC-guarded opening repair on top of Phase 5.8
            res_b_only = apply_phase59_opening_and_phrase_repairs(
                lns58,
                full_nano,
                sel_59_wins,
                profile=prof,
                phrase_mode="opening_only",
                use_ctc_melisma_guard=True,
            )
            arms["only_59b_opening_repair"][sname] = res_b_only.lines

            # 4) Combined 5.9A + 5.9D + 5.9B + 5.9C Production via shared canonical post-selector recipe
            l_ovr_arg = (sd / "stems" / "lead.roformer_raw.wav") if m.get("use_raw") else None
            b_ovr_arg = (sd / "stems" / "backing.roformer_raw.wav") if m.get("use_raw") else None
            res_prod = run_canonical_phase59_post_selector_recipe(
                p54_lns,
                full_nano,
                asr_doc,
                prof,
                song_dir_root=sd,
                precomputed_window_results=pre_wins,
                lead_wav_override=l_ovr_arg,
                backing_wav_override=b_ovr_arg,
                phase59_phrase_mode="review_only",
                enrich_alt_interior_holds=True,
            )
            arms["combined_59ad_59b_59c_production"][sname] = res_prod.lines

            for bi in res_prod.blocked_melisma_indices:
                melisma_blocks_log.append(
                    {"song": sname, "line": bi + 1, "word": res_prod.lines[bi].words[0].text}
                )
            for qi in res_prod.queued_phrase_alt_indices:
                queued_alt_log.append(
                    {
                        "song": sname,
                        "line": qi + 1,
                        "disagreement_ms": res_prod.lines[qi].review_disagreement_ms,
                    }
                )

            # 5) Combined 5.9A + 5.9D + 5.9B Experimental Auto-Guarded Phrase (with 5.9.1 interior hold enrichment)
            res_auto = run_canonical_phase59_post_selector_recipe(
                p54_lns,
                full_nano,
                asr_doc,
                prof,
                song_dir_root=sd,
                precomputed_window_results=pre_wins,
                lead_wav_override=l_ovr_arg,
                backing_wav_override=b_ovr_arg,
                phase59_phrase_mode="auto_guarded",
                enrich_alt_interior_holds=True,
            )
            arms["combined_59ad_59b_auto_guarded"][sname] = res_auto.lines

        return {
            "arms": arms,
            "solo_rescues": solo_rescues_log,
            "melisma_blocks": melisma_blocks_log,
            "queued_alt": queued_alt_log,
            "budgeted_win_cnt": budgeted_win_cnt,
            "budgeted_win_audio_s": round(budgeted_win_audio_s, 2),
        }

    suite_31 = _run_suite_on_group(songs_meta)
    arms_31: dict[str, dict[str, list[Line]]] = suite_31["arms"]  # type: ignore[assignment]

    def _ladder_for_subset(sub_keys: list[str]) -> dict[str, object]:
        sub_clips = {k: songs_meta[k]["clip"] for k in sub_keys}  # type: ignore[misc]
        ctrl = {k: arms_31["uniform_phase58_control"][k] for k in sub_keys}
        return {
            arm_k: _compare_arm_against_control(
                {k: arms_31[arm_k][k] for k in sub_keys}, ctrl, sub_clips
            )  # type: ignore[arg-type]
            for arm_k in arms_31
        }

    int_keys = [k for k, m in songs_meta.items() if m["cohort"] == "internal_11"]
    jam_keys = [k for k, m in songs_meta.items() if m["cohort"] == "jamendo_20"]
    all_keys = list(songs_meta.keys())
    rad_keys = ["LUCY (Cooper B. Handy) - Radiation"]

    ladder_31 = _ladder_for_subset(all_keys)
    ladder_11 = _ladder_for_subset(int_keys)
    ladder_20 = _ladder_for_subset(jam_keys)
    ladder_rad = _ladder_for_subset(rad_keys)

    # Anchor-Free prospective 2-song evaluation
    suite_af = _run_suite_on_group(af_meta)
    arms_af: dict[str, dict[str, list[Line]]] = suite_af["arms"]  # type: ignore[assignment]
    af_clips = {k: af_meta[k]["clip"] for k in af_meta}  # type: ignore[misc]
    af_ctrl = arms_af["uniform_phase58_control"]
    ladder_af = {
        arm_k: _compare_arm_against_control(arms_af[arm_k], af_ctrl, af_clips)  # type: ignore[arg-type]
        for arm_k in [
            "uniform_phase58_control",
            "combined_59ad_59b_59c_production",
            "combined_59ad_59b_auto_guarded",
        ]
    }

    # Phase 5.9C: Hindsight delta if human reviewer clicks ALT on all queued NANO PHRASE ALT proposals
    prod_31 = ladder_31["combined_59ad_59b_59c_production"]  # type: ignore[index]
    auto_31 = ladder_31["combined_59ad_59b_auto_guarded"]  # type: ignore[index]
    queued_list: list[dict[str, object]] = suite_31["queued_alt"]  # type: ignore[assignment]
    review_queue_summary = {
        "queued_phrase_alt_lines": len(queued_list),
        "songs_with_queued_phrase_alt": len({q["song"] for q in queued_list}),
        "queued_items": queued_list,
        "hindsight_onsets_gained_if_accepted": int(auto_31["onsets_gained"])
        - int(prod_31["onsets_gained"]),
        "hindsight_onsets_lost_if_accepted": int(auto_31["onsets_lost"])
        - int(prod_31["onsets_lost"]),
        "hindsight_severe_onsets_removed_if_accepted": int(auto_31["severe_onsets_removed"])
        - int(prod_31["severe_onsets_removed"]),
        "hindsight_severe_onsets_created_if_accepted": int(auto_31["severe_onsets_created"])
        - int(prod_31["severe_onsets_created"]),
        "hindsight_severe_releases_created_if_accepted": int(auto_31["severe_releases_created"])
        - int(prod_31["severe_releases_created"]),
        "budgeted_disagreement_windows_31songs": suite_31["budgeted_win_cnt"],
        "budgeted_disagreement_audio_s_31songs": suite_31["budgeted_win_audio_s"],
    }

    # Phase 5.9E: Audio-only Free-ASR Word Error Rate (WER) — report BOTH cleaned and raw WER!
    def _agg_wer(keys: list[str]) -> dict[str, object]:
        ref_tot = hyp_tot = subs = dels = ins = dist = 0
        r_hyp_tot = r_subs = r_dels = r_ins = r_dist = stripped_tot = 0
        per_song: dict[str, object] = {}
        for k in keys:
            ver_lns = _verified_lines_from_clip_doc(songs_meta[k]["clip"])  # type: ignore[arg-type]
            chunks = songs_meta[k]["asr_doc"]["chunks"]  # type: ignore[index]
            w = compute_free_asr_wer(ver_lns, chunks)
            per_song[k] = w
            ref_tot += int(w["ref_words"])
            hyp_tot += int(w["hyp_words"])
            subs += int(w["substitutions"])
            dels += int(w["deletions"])
            ins += int(w["insertions"])
            dist += int(w["edit_distance"])
            r_hyp_tot += int(w["raw_hyp_words"])
            r_subs += int(w["raw_substitutions"])
            r_dels += int(w["raw_deletions"])
            r_ins += int(w["raw_insertions"])
            r_dist += int(w["raw_edit_distance"])
            stripped_tot += int(w["stripped_repetition_tokens"])
        clean_pct = round(100.0 * dist / max(1, ref_tot), 2)
        raw_pct = round(100.0 * r_dist / max(1, ref_tot), 2)
        return {
            "ref_words": ref_tot,
            "hyp_words": hyp_tot,
            "substitutions": subs,
            "deletions": dels,
            "insertions": ins,
            "edit_distance": dist,
            "wer_pct": clean_pct,
            "cleaned_wer_pct": clean_pct,
            "raw_hyp_words": r_hyp_tot,
            "raw_substitutions": r_subs,
            "raw_deletions": r_dels,
            "raw_insertions": r_ins,
            "raw_edit_distance": r_dist,
            "raw_wer_pct": raw_pct,
            "stripped_repetition_tokens": stripped_tot,
            "per_song": per_song,
        }

    int_wer = _agg_wer(int_keys)
    jam_wer = _agg_wer(jam_keys)

    # Phase 5.9.1: Interior phonetic gap recovery scan across all 31 songs' raw Nano lines
    interior_gap_proposals: list[dict[str, object]] = []
    for k in all_keys:
        ver_lns = _verified_lines_from_clip_doc(songs_meta[k]["clip"])  # type: ignore[arg-type]
        props = propose_interior_phonetic_gap_repairs(
            songs_meta[k]["full_nano"],  # type: ignore[arg-type]
            songs_meta[k]["prof"],
        )
        for pr in props:
            ver_s = None
            if pr.line_idx < len(ver_lns) and pr.word_idx < len(ver_lns[pr.line_idx].words):
                ver_s = ver_lns[pr.line_idx].words[pr.word_idx].start
            interior_gap_proposals.append(
                {
                    "song": k,
                    "line": pr.line_idx + 1,
                    "word_idx_1based": pr.word_idx + 1,
                    "word": pr.word_text,
                    "raw_nano_start_s": pr.original_start_s,
                    "proposed_start_s": pr.proposed_start_s,
                    "verified_start_s": ver_s,
                    "error_before_ms": (
                        round(abs(pr.original_start_s - float(ver_s)) * 1000.0, 1)
                        if ver_s is not None
                        else None
                    ),
                    "error_after_ms": (
                        round(abs(pr.proposed_start_s - float(ver_s)) * 1000.0, 1)
                        if ver_s is not None
                        else None
                    ),
                    "voiced_ratio": pr.voiced_ratio,
                    "first_char_prob": pr.first_char_prob,
                }
            )

    # Phase 5.9.1: Adjacent reference boundary overlap diagnostic (>200ms in transcript order)
    ref_overlaps_gt_200ms: list[dict[str, object]] = []
    for k in all_keys:
        ver_lns = _verified_lines_from_clip_doc(songs_meta[k]["clip"])  # type: ignore[arg-type]
        flat_ver: list[tuple[int, int, str, float, float, bool]] = []
        in_paren = False
        for li_v, vln in enumerate(ver_lns, 1):
            for wi_v, vw in enumerate(vln.words, 1):
                if "(" in vw.text:
                    in_paren = True
                is_p = in_paren
                if ")" in vw.text:
                    in_paren = False
                if vw.start is not None and vw.end is not None:
                    flat_ver.append((li_v, wi_v, vw.text, float(vw.start), float(vw.end), is_p))
        for prev_it, next_it in zip(flat_ver, flat_ver[1:], strict=False):
            ov_ms = round((prev_it[4] - next_it[3]) * 1000.0, 3)
            if ov_ms > 200.0:
                ref_overlaps_gt_200ms.append(
                    {
                        "song": k,
                        "cohort": songs_meta[k]["cohort"],
                        "previous_line": prev_it[0],
                        "previous_word": prev_it[1],
                        "next_line": next_it[0],
                        "next_word": next_it[1],
                        "reference_overlap_ms": ov_ms,
                        "cross_line": int(prev_it[0] != next_it[0]),
                        "parenthesis_lane_change": int(prev_it[5] != next_it[5]),
                    }
                )

    hila_prod = arms_31["combined_59ad_59b_59c_production"]["HILA - Give Me The Same"]
    af_salem_prod = arms_af["combined_59ad_59b_59c_production"][
        "Black Country, New Road - Salem Sisters"
    ]
    canonical_order_invariants = {
        "hila_l53_end_s": hila_prod[52].end,
        "hila_l54_start_s": hila_prod[53].start,
        "anchor_free_salem_sisters_l23_w9_end_s": af_salem_prod[22].words[8].end,
    }

    ledger: dict[str, object] = {
        "phase": "5.9",
        "title": "All-Line Sustained Releases (5.9A), CTC-Guarded Opening Repair (5.9B), Studio NANO PHRASE ALT Queue (5.9C), Ungated Solo Rescue (5.9D), and Split Free-ASR WER (5.9E)",
        "git_head_at_run": _git_head_short(),
        "gpu_calls": 0,
        "selector_weights_retrained": False,
        "jamendolyrics_training_excluded": True,
        "role_metadata_used_in_timing": False,
        "all_31_songs_uniform_ladder": ladder_31,
        "internal_11_songs_uniform_ladder": ladder_11,
        "external_dev_jamendo_20_songs_uniform_ladder": ladder_20,
        "radiation_ablation": ladder_rad,
        "anchor_free_prospective_2songs": ladder_af,
        "phase59d_ungated_solo_rescues": suite_31["solo_rescues"],
        "phase59b_ctc_melisma_blocks": suite_31["melisma_blocks"],
        "phase59c_studio_alt_queue": review_queue_summary,
        "phase59e_free_asr_wer_vs_timing": {
            "internal_11": {k: v for k, v in int_wer.items() if k != "per_song"},
            "jamendo_20": {k: v for k, v in jam_wer.items() if k != "per_song"},
            "radiation": int_wer["per_song"]["LUCY (Cooper B. Handy) - Radiation"],  # type: ignore[index]
            "salem_sisters": int_wer["per_song"]["Black Country, New Road - Salem Sisters"],  # type: ignore[index]
            "internal_per_song": int_wer["per_song"],
        },
        "phase591_interior_phonetic_gap_probe": interior_gap_proposals,
        "phase591_reference_overlap_diagnostic": {
            "total_pairs_gt_200ms": len(ref_overlaps_gt_200ms),
            "parenthetical_dual_lane_pairs": sum(
                1 for r in ref_overlaps_gt_200ms if r["parenthesis_lane_change"] == 1
            ),
            "unmarked_jamendo_overlap_pairs": sum(
                1
                for r in ref_overlaps_gt_200ms
                if r["cohort"] == "jamendo_20" and r["parenthesis_lane_change"] == 0
            ),
            "pairs": ref_overlaps_gt_200ms,
        },
        "phase591_canonical_order_invariants": canonical_order_invariants,
    }

    LEDGER_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    README_PATH.write_text(render_phase59_markdown(ledger) + "\n", encoding="utf-8")
    return ledger


if __name__ == "__main__":
    out = run_phase59_benchmark()
    print(render_phase59_markdown(out))
