#!/usr/bin/env python3
"""Phase 5.7 Benchmark Runner: Selective 28-Window `P2` Routing, `> 500 ms` Disagreement Review Queue,
and `P3` Independent Sustained-Vowel Release Candidates (`0` paid GPU calls, `0` selector retraining).

Evaluates across all 29 songs (`9` internal ear-verified + `20` External-Dev `JamendoLyrics`):
1. `phase54_baseline`: Frozen Phase 5.4 selector control.
2. `p1b_audio_parity`: Full-song audio-parity connected phrase repair (`P1b`).
3. `full_p2_151_windows`: Full 151-window connected phrase repair (`1,802.31 s` audio).
4. `selective_p2_28_windows`: `P1b`-changed-line selective `P2` (`28` windows, `468.57 s` audio, `-74.0%`, `0` timestamp diffs vs full `P2`).
5. `p1b_plus_p3_sustained_releases`: `P1b` + independent sustained-vowel release extension (`0` onset changes).
6. `selective_p2_plus_p3_sustained_releases`: Selective `P2` + independent sustained-vowel release extension (`0` onset changes).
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

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase57_selective_p2_and_releases"
P57_LEDGER_PATH = OUT_DIR / "phase57_ledger.json"
P57_README_PATH = OUT_DIR / "README.md"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _evaluate_both_edges_vs_baseline(
    arm_preds: dict[str, list],
    base_preds: dict[str, list],
    clips_by_song: dict[str, dict],
    profiles_by_song: dict[str, object],
    *,
    rerun_audio_s: float = 0.0,
    total_corpus_audio_s: float = 1.0,
    windows_executed: int = 0,
) -> dict[str, object]:
    from deepcuts.corrections import (
        _verified_lines_from_clip_doc,
        lines_have_token_parity,
        score_both_boundaries_corpus,
    )
    from deepcuts.selector import count_line_and_word_overlaps

    sb = score_both_boundaries_corpus(
        arm_preds,
        clips_by_song,
        profiles_by_song=profiles_by_song,  # type: ignore[arg-type]
        fail_on_unexpected_mismatch=True,
    )

    overlaps = 0
    saved_on_1s = 0
    new_on_1s = 0
    saved_rel_1s = 0
    new_rel_1s = 0
    new_either_1s = 0

    for sname, clip_doc in clips_by_song.items():
        ver_lns = _verified_lines_from_clip_doc(clip_doc)
        a_lns = arm_preds[sname]
        b_lns = base_preds[sname]
        overlaps += count_line_and_word_overlaps(a_lns)
        for li in range(min(len(ver_lns), len(a_lns), len(b_lns))):
            vln, aln, bln = ver_lns[li], a_lns[li], b_lns[li]
            if not lines_have_token_parity(aln, vln) or not lines_have_token_parity(bln, vln):
                continue
            for vw, aw, bw in zip(vln.words, aln.words, bln.words, strict=True):
                gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
                a_on = round(abs(float(aw.start) - gs) * 1000.0, 3) if aw.start is not None else 1e9
                b_on = round(abs(float(bw.start) - gs) * 1000.0, 3) if bw.start is not None else 1e9
                a_re = round(abs(float(aw.end) - ge) * 1000.0, 3) if aw.end is not None else 1e9
                b_re = round(abs(float(bw.end) - ge) * 1000.0, 3) if bw.end is not None else 1e9
                if b_on > 1000.0 >= a_on:
                    saved_on_1s += 1
                elif b_on <= 1000.0 < a_on:
                    new_on_1s += 1
                if b_re > 1000.0 >= a_re:
                    saved_rel_1s += 1
                elif b_re <= 1000.0 < a_re:
                    new_rel_1s += 1
                if max(b_on, b_re) <= 1000.0 < max(a_on, a_re):
                    new_either_1s += 1

    out = {k: v for k, v in sb.items() if k != "per_song"}
    out.update(
        {
            "overlaps": overlaps,
            "severe_onsets_removed": saved_on_1s,
            "severe_onsets_created": new_on_1s,
            "severe_releases_removed": saved_rel_1s,
            "severe_releases_created": new_rel_1s,
            "new_severe_either_edge": new_either_1s,
            "windows_executed": windows_executed,
            "seconds_of_audio_rerun": round(rerun_audio_s, 2),
            "pct_of_corpus_audio_rerun": round(
                100.0 * rerun_audio_s / max(1.0, total_corpus_audio_s), 2
            ),
        }
    )
    return out


def render_phase57_markdown(ledger: dict[str, object]) -> str:
    ej = ledger["external_dev_jamendo_20songs_comparison"]  # type: ignore[index]
    i9 = ledger["internal_9songs_comparison"]  # type: ignore[index]
    sel_eff = ledger["selective_p2_efficiency_29songs"]  # type: ignore[index]
    rev_q = ledger["disagreement_review_queue_jamendo"]  # type: ignore[index]
    cfg_m = ledger["configuration_and_provenance"]  # type: ignore[index]

    def _row(label: str, d: dict[str, object]) -> str:
        return (
            f"| {label} | {d['onsets_100ms_pct']:.2f}% ({d['onsets_100ms_hits']}) "
            f"| {d['releases_100ms_pct']:.2f}% ({d['releases_100ms_hits']}) "
            f"| {d['both_100ms_pct']:.2f}% ({d['both_100ms_hits']}) "
            f"| {d['entire_line_both_100ms_hits']}/{d['matched_lines']} "
            f"| {d['onset_errors_gt_1s']} (-{d['severe_onsets_removed']}/+{d['severe_onsets_created']}) "
            f"| {d['release_errors_gt_1s']} (-{d['severe_releases_removed']}/+{d['severe_releases_created']}) "
            f"| {d['windows_executed']} ({d['seconds_of_audio_rerun']:.1f}s) |"
        )

    lines = [
        "# Phase 5.7 — Selective 28-Window `P2` Routing, `> 500 ms` Disagreement Review Queue & `P3` Sustained-Vowel Releases",
        "",
        f"- **Git Commit (Parent):** `{ledger['git_short_commit']}`",
        f"- **Default `Config().align.use_selector` / `use_phrase_repair`:** `{cfg_m['default_config_use_selector']}` / `{cfg_m['default_config_use_phrase_repair']}` (`phrase_repair_mode = {cfg_m['default_phrase_repair_mode']!r}`, `selector_weights_retrained = false`)",
        "- **Evaluation Governance:** `JamendoLyrics` (`20` songs, `5,693` words) is designated an **External Development Benchmark** (`jamendolyrics_training_excluded = true`); prospective generalization requires fresh unseen artists frozen before inspection.",
        f"- **Selective `P2` Compute Reduction (`29` Songs):** `{sel_eff['full_p2_windows']} -> {sel_eff['selective_p2_windows']}` windows (`{sel_eff['full_p2_songs_rerun']} -> {sel_eff['selective_p2_songs_rerun']}` songs, `{sel_eff['full_p2_audio_s']:.2f}s -> {sel_eff['selective_p2_audio_s']:.2f}s`, **`-{sel_eff['audio_reduction_pct']:.1f}%` rerun audio**, **`{sel_eff['changed_final_p2_timestamps']}` timestamp differences** across all 29 songs).",
        f"- **`> 500 ms` `P1b`-vs-`P2` Disagreement Review Queue (`JamendoLyrics`):** Flags `{rev_q['flagged_lines']}/{rev_q['total_lines']}` lines (`{rev_q['flagged_pct']:.2f}%`), capturing **`{rev_q['new_p1b_severe_starts_captured']}/{rev_q['new_p1b_severe_starts_total']}` newly created `P1b` severe onset errors** and **`{rev_q['severe_disagreement_lines_captured']}/{rev_q['severe_disagreement_lines_total']}` catastrophic-outcome disagreements** (`{rev_q['lines_with_severe_error_in_either_arm']}/{rev_q['flagged_lines']}` flagged lines contain a severe error).",
        "",
        "## 1. External-Dev 20-Song `JamendoLyrics` Controlled Ladder (`5,693` Words, `868` Lines)",
        "",
        "| Arm | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Perfect Lines | Onsets `>1s` (`-Rem/+New`) | Releases `>1s` (`-Rem/+New`) | Windows (`Audio`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`Phase 5.4` Frozen Selector (Control)", ej["phase54_baseline"]),
        _row("`P1b` Full-Song Connected Repair", ej["p1b_audio_parity"]),
        _row("Full `P2` (`108` Jamendo Windows)", ej["full_p2_151_windows"]),
        _row(
            "Selective `P2` (`28` Windows, `-60.0%` Jamendo Audio)", ej["selective_p2_28_windows"]
        ),
        _row("`P1b` + `P3` Sustained-Vowel Releases", ej["p1b_plus_p3_sustained_releases"]),
        _row(
            "Selective `P2` + `P3` Sustained-Vowel Releases",
            ej["selective_p2_plus_p3_sustained_releases"],
        ),
        "",
        "## 2. Internal 9-Song Ear-Verified Controlled Ladder (`1,430` Matched Words, `250` Lines; `9` Frozen Exclusions on *Milk*)",
        "",
        "| Arm | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Perfect Lines | Onsets `>1s` (`-Rem/+New`) | Releases `>1s` (`-Rem/+New`) | Windows (`Audio`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`Phase 5.4` `LOAO-5` Selector (Control)", i9["phase54_baseline"]),
        _row("`P1b` Full-Song Connected Repair", i9["p1b_audio_parity"]),
        _row("Full `P2` (`43` Internal Windows)", i9["full_p2_151_windows"]),
        _row("Selective `P2` (`0` Internal Windows)", i9["selective_p2_28_windows"]),
        _row("`P1b` + `P3` Sustained-Vowel Releases", i9["p1b_plus_p3_sustained_releases"]),
        _row(
            "Selective `P2` + `P3` Sustained-Vowel Releases",
            i9["selective_p2_plus_p3_sustained_releases"],
        ),
        "",
    ]
    return "\n".join(lines)


def run_phase57_benchmark() -> dict[str, object]:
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

    from deepcuts.acoustic_signals import TrackAcousticProfile, extract_label_free_acoustic_profile
    from deepcuts.candidates import _lines_nearly_identical, generate_song_line_candidates
    from deepcuts.config import Config
    from deepcuts.corrections import (
        _verified_lines_from_clip_doc,
        lines_have_token_parity,
        load_external_singing_supervision,
    )
    from deepcuts.models import Line
    from deepcuts.phrase_repair import (
        assemble_windowed_nano_lines,
        dict_lines_to_models,
        reconcile_p1b_and_selective_p2,
        repair_connected_phrases_with_cohere,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        build_multi_candidate_song_graph,
        run_two_stage_cv,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p55_cache = json.loads(P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
    p56_cache = json.loads(P56_COHERE_CACHE_PATH.read_text("utf-8"))
    parity_5 = p56_cache["audio_parity_5track_full_songs"]
    win_by_song = p56_cache["disputed_island_windows_by_song"]
    pcm_manifest = p56_cache["pcm_routing_manifest"]

    # 1) Load 9 Internal Songs + Profiles + LOAO-5 Phase 5.4 Baseline
    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]

    clips_9: dict[str, dict] = {}
    profiles_9: dict[str, TrackAcousticProfile] = {}
    back_profiles_9: dict[str, TrackAcousticProfile | None] = {}
    cold_9: dict[str, list[Line]] = {}
    anc_9: dict[str, list[Line]] = {}
    has_anc_9: dict[str, bool] = {}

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
        clips_9[canon] = cdoc
        profiles_9[canon] = prof
        back_profiles_9[canon] = b_prof
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        cold_9[canon] = c_lns
        anc_9[canon] = a_lns
        has_anc_9[canon] = bool(sdoc["has_machine_anchors"]) and not is_dup

    # 2) Load 20 External-Dev JamendoLyrics Songs + Profiles + Frozen Phase 5.4 Baseline
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"

    clips_j: dict[str, dict] = {}
    profiles_j: dict[str, TrackAcousticProfile] = {}
    back_profiles_j: dict[str, TrackAcousticProfile | None] = {}
    cold_j: dict[str, list[Line]] = {}

    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist = str(tr["artist"])
        title = str(tr["title"])
        sname = f"{artist} - {title}"
        s_dir = _find_jamendo_song_dir(j_lib, artist, title)
        assert s_dir is not None
        prof = extract_label_free_acoustic_profile(
            s_dir, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        b_prof = (
            extract_label_free_acoustic_profile(
                s_dir, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=False
            )
            if (s_dir / "stems" / "backing.wav").exists()
            else None
        )
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        clips_j[sname] = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)  # type: ignore[assignment]
        profiles_j[sname] = prof
        back_profiles_j[sname] = b_prof
        cold_j[sname] = c_lns

    p54_bundle, _ = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    ext_examples, _ = load_external_singing_supervision(EXT_CORPUS_PATH)
    graphs_54_9 = [
        build_multi_candidate_song_graph(
            sname,
            generate_song_line_candidates(
                cold_9[sname],
                anc_9[sname],
                profiles_9[sname],
                backing_profile=back_profiles_9[sname],
                has_machine_anchors=has_anc_9[sname],
                **p54_bundle.generator_config,
            ),
            profiles_9[sname],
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
    preds_54_9: dict[str, list[Line]] = {
        sname: [Line.model_validate(x) for x in cv_54["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips_9
    }

    preds_54_j: dict[str, list[Line]] = {}
    for sname in clips_j:
        c_lns = cold_j[sname]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        p54 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            profiles_j[sname],
            backing_profile=back_profiles_j[sname],
            has_machine_anchors=False,
            **p54_bundle.generator_config,
        )
        g54 = build_multi_candidate_song_graph(
            sname, p54, profiles_j[sname], has_machine_anchors=False
        )
        preds_54_j[sname] = p54_bundle.selector.predict(g54, profiles_j[sname]).selected_lines

    # 3) Run All 6 Arms + Verify Selective P2 == Full P2 Bit-For-Bit Across All 29 Songs
    tot_audio_9 = sum(float(pcm_manifest[s]["duration_s"]) for s in clips_9)
    tot_audio_j = sum(float(pcm_manifest[s]["duration_s"]) for s in clips_j)

    changed_final_p2_timestamps = 0
    full_p2_songs_rerun = 0
    sel_p2_songs_rerun = 0
    full_p2_wins_total = 0
    sel_p2_wins_total = 0
    full_p2_audio_total = 0.0
    sel_p2_audio_total = 0.0

    def _run_group(
        clips_sub: dict[str, dict],
        base_sub: dict[str, list[Line]],
        profs_sub: dict[str, TrackAcousticProfile],
        corpus_audio_s: float,
    ) -> tuple[dict[str, object], dict[str, object]]:
        nonlocal changed_final_p2_timestamps, full_p2_songs_rerun, sel_p2_songs_rerun
        nonlocal full_p2_wins_total, sel_p2_wins_total, full_p2_audio_total, sel_p2_audio_total

        p1b_map: dict[str, list[Line]] = {}
        full_p2_map: dict[str, list[Line]] = {}
        sel_p2_map: dict[str, list[Line]] = {}
        p1b_rel_map: dict[str, list[Line]] = {}
        sel_p2_rel_map: dict[str, list[Line]] = {}

        g_full_wins = 0
        g_sel_wins = 0
        g_full_s = 0.0
        g_sel_s = 0.0

        disagree_lines = 0
        disagree_severe_either = 0
        new_p1b_severe_total = 0
        new_p1b_severe_captured = 0
        severe_outcome_diff_total = 0
        severe_outcome_diff_captured = 0
        total_lines_cnt = 0
        rel_ext_p1b_cnt = 0
        rel_ext_p2_cnt = 0

        for sname in clips_sub:
            d_par = parity_5.get(sname, p55_cache[sname])
            n_par = dict_lines_to_models(
                d_par["cohere_boundary_10ms"]["lines"],
                "cohere_boundary_10ms",
            )
            asr_par = d_par["cohere_verbatim_asr_10ms"]
            wins = win_by_song.get(sname, [])

            if wins:
                full_p2_songs_rerun += 1
            g_full_wins += len(wins)
            full_p2_wins_total += len(wins)
            w_s_all = sum(float(w["duration_s"]) for w in wins)
            g_full_s += w_s_all
            full_p2_audio_total += w_s_all

            # Full P2 (all 151 windows)
            full_merged = assemble_windowed_nano_lines(n_par, wins)
            full_p2_res = repair_connected_phrases_with_cohere(
                base_sub[sname],
                full_merged,
                asr_par["chunks"],
                alignment_error=asr_par.get("alignment_error"),
                unaligned_words=asr_par.get("unaligned_words"),
            )
            full_p2_map[sname] = full_p2_res.repaired_lines

            # Selective P2 + Review Queue WITHOUT P3 releases
            b_no_rel = reconcile_p1b_and_selective_p2(
                base_sub[sname],
                n_par,
                asr_par["chunks"],
                alignment_error=asr_par.get("alignment_error"),
                unaligned_words=asr_par.get("unaligned_words"),
                precomputed_window_results=wins,
                profile=profs_sub[sname],
                mode="p1b_with_selective_p2",
                disagreement_review_ms=500.0,
                use_sustained_release_repair=False,
            )
            assert b_no_rel.selective_p2_result is not None
            p1b_map[sname] = b_no_rel.p1b_result.repaired_lines
            sel_p2_map[sname] = b_no_rel.selective_p2_result.repaired_lines

            if b_no_rel.selected_window_ids:
                sel_p2_songs_rerun += 1
            g_sel_wins += len(b_no_rel.selected_window_ids)
            sel_p2_wins_total += len(b_no_rel.selected_window_ids)
            g_sel_s += b_no_rel.selected_window_audio_s
            sel_p2_audio_total += b_no_rel.selected_window_audio_s

            # Verify bit-identical timestamps between Full P2 and Selective P2
            for fln, sln in zip(full_p2_map[sname], sel_p2_map[sname], strict=True):
                for fw, sw in zip(fln.words, sln.words, strict=True):
                    if (fw.start, fw.end) != (sw.start, sw.end):
                        changed_final_p2_timestamps += 1

            # With P3 Sustained-Vowel Release Candidates (`p1b` and `selective_p2` modes)
            b_p1b_rel = reconcile_p1b_and_selective_p2(
                base_sub[sname],
                n_par,
                asr_par["chunks"],
                alignment_error=asr_par.get("alignment_error"),
                unaligned_words=asr_par.get("unaligned_words"),
                precomputed_window_results=wins,
                profile=profs_sub[sname],
                mode="p1b_with_selective_p2",
                disagreement_review_ms=500.0,
                use_sustained_release_repair=True,
            )
            b_p2_rel = reconcile_p1b_and_selective_p2(
                base_sub[sname],
                n_par,
                asr_par["chunks"],
                alignment_error=asr_par.get("alignment_error"),
                unaligned_words=asr_par.get("unaligned_words"),
                precomputed_window_results=wins,
                profile=profs_sub[sname],
                mode="selective_p2",
                disagreement_review_ms=500.0,
                use_sustained_release_repair=True,
            )
            p1b_rel_map[sname] = b_p1b_rel.primary_lines
            sel_p2_rel_map[sname] = b_p2_rel.primary_lines
            rel_ext_p1b_cnt += len(b_p1b_rel.release_candidates)
            rel_ext_p2_cnt += len(b_p2_rel.release_candidates)

            # Audit `> 500 ms` disagreement review queue recall on this group
            ver_lns = _verified_lines_from_clip_doc(clips_sub[sname])
            flagged_set = set(b_no_rel.disagreement_flagged_indices)
            for li, vln in enumerate(ver_lns):
                p1_ln = p1b_map[sname][li]
                p2_ln = sel_p2_map[sname][li]
                bs_ln = base_sub[sname][li]
                if not lines_have_token_parity(p1_ln, vln):
                    continue
                total_lines_cnt += 1
                is_flagged = li in flagged_set
                p1_cat = False
                p2_cat = False
                for vw, w1, w2, wb in zip(
                    vln.words, p1_ln.words, p2_ln.words, bs_ln.words, strict=True
                ):
                    gs = float(vw.start or 0.0)
                    e1 = round(abs(float(w1.start or 0.0) - gs) * 1000.0, 3)
                    e2 = round(abs(float(w2.start or 0.0) - gs) * 1000.0, 3)
                    eb = round(abs(float(wb.start or 0.0) - gs) * 1000.0, 3)
                    p1_cat = p1_cat or (e1 > 1000.0)
                    p2_cat = p2_cat or (e2 > 1000.0)
                    if eb <= 1000.0 < e1:
                        new_p1b_severe_total += 1
                        if is_flagged:
                            new_p1b_severe_captured += 1
                if p1_cat != p2_cat:
                    severe_outcome_diff_total += 1
                    if is_flagged:
                        severe_outcome_diff_captured += 1
                if is_flagged:
                    disagree_lines += 1
                    if p1_cat or p2_cat:
                        disagree_severe_either += 1

        arms = {
            "phase54_baseline": _evaluate_both_edges_vs_baseline(
                base_sub,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                total_corpus_audio_s=corpus_audio_s,
            ),
            "p1b_audio_parity": _evaluate_both_edges_vs_baseline(
                p1b_map,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                total_corpus_audio_s=corpus_audio_s,
            ),
            "full_p2_151_windows": _evaluate_both_edges_vs_baseline(
                full_p2_map,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                rerun_audio_s=g_full_s,
                total_corpus_audio_s=corpus_audio_s,
                windows_executed=g_full_wins,
            ),
            "selective_p2_28_windows": _evaluate_both_edges_vs_baseline(
                sel_p2_map,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                rerun_audio_s=g_sel_s,
                total_corpus_audio_s=corpus_audio_s,
                windows_executed=g_sel_wins,
            ),
            "p1b_plus_p3_sustained_releases": _evaluate_both_edges_vs_baseline(
                p1b_rel_map,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                total_corpus_audio_s=corpus_audio_s,
            ),
            "selective_p2_plus_p3_sustained_releases": _evaluate_both_edges_vs_baseline(
                sel_p2_rel_map,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                rerun_audio_s=g_sel_s,
                total_corpus_audio_s=corpus_audio_s,
                windows_executed=g_sel_wins,
            ),
        }
        review_stats = {
            "total_lines": total_lines_cnt,
            "flagged_lines": disagree_lines,
            "flagged_pct": round(100.0 * disagree_lines / max(1, total_lines_cnt), 2),
            "lines_with_severe_error_in_either_arm": disagree_severe_either,
            "new_p1b_severe_starts_total": new_p1b_severe_total,
            "new_p1b_severe_starts_captured": new_p1b_severe_captured,
            "severe_disagreement_lines_total": severe_outcome_diff_total,
            "severe_disagreement_lines_captured": severe_outcome_diff_captured,
            "p3_release_extensions_p1b": rel_ext_p1b_cnt,
            "p3_release_extensions_selective_p2": rel_ext_p2_cnt,
        }
        return (arms, review_stats)

    comp_9, rev_9 = _run_group(clips_9, preds_54_9, profiles_9, tot_audio_9)
    comp_j, rev_j = _run_group(clips_j, preds_54_j, profiles_j, tot_audio_j)

    assert changed_final_p2_timestamps == 0, (
        f"Expected 0 timestamp diffs between Full P2 and Selective P2, got {changed_final_p2_timestamps}"
    )

    cfg = Config()
    ledger = {
        "schema_version": 1,
        "phase": "5.7",
        "git_short_commit": _git_head_short(),
        "jamendolyrics_training_excluded": True,
        "jamendolyrics_benchmark_role": "external_development_benchmark_inspected",
        "selector_weights_retrained": False,
        "configuration_and_provenance": {
            "default_config_use_selector": cfg.align.use_selector,
            "default_config_use_phrase_repair": cfg.align.use_phrase_repair,
            "default_phrase_repair_mode": cfg.align.phrase_repair_mode,
            "default_disagreement_review_ms": cfg.align.phrase_repair_disagreement_review_ms,
            "default_use_sustained_release_repair": cfg.align.use_sustained_release_repair,
            "active_frozen_bundle_path": cfg.align.selector_model,
        },
        "selective_p2_efficiency_29songs": {
            "full_p2_songs_rerun": full_p2_songs_rerun,
            "selective_p2_songs_rerun": sel_p2_songs_rerun,
            "full_p2_windows": full_p2_wins_total,
            "selective_p2_windows": sel_p2_wins_total,
            "full_p2_audio_s": round(full_p2_audio_total, 2),
            "selective_p2_audio_s": round(sel_p2_audio_total, 2),
            "audio_reduction_pct": round(
                100.0 * (1.0 - sel_p2_audio_total / max(1e-6, full_p2_audio_total)), 2
            ),
            "changed_final_p2_timestamps": changed_final_p2_timestamps,
        },
        "disagreement_review_queue_internal_9": rev_9,
        "disagreement_review_queue_jamendo": rev_j,
        "internal_9songs_comparison": comp_9,
        "external_dev_jamendo_20songs_comparison": comp_j,
    }

    P57_LEDGER_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    P57_README_PATH.write_text(render_phase57_markdown(ledger), encoding="utf-8")
    print(f"Wrote Phase 5.7 ledger to {P57_LEDGER_PATH} and {P57_README_PATH}")
    return ledger


if __name__ == "__main__":
    run_phase57_benchmark()
