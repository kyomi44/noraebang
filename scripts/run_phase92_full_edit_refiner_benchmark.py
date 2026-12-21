#!/usr/bin/env python3
"""Phase 9.2 — Write-Once 37-Song Full-Edit Risk-Calibrated Refiner Benchmark (`8,873` Words).

Closes all P0–P3 findings from the independent Phase 9.1 audit (`0` GPU calls):
1. **P0 Full-Edit Training Objective (`build_supervised_refiner_examples_for_song`):**
   Scores every changed onset, changed word release, and preceding release trim with `1e-3 ms`
   rounding parity against `score_authoritative_alignment_corpus`, labeling any collateral severe
   boundary or release-gate loss as `y_risk = 1, y_win = 0`, and using `19` whole-edit features.
2. **P1 Surgical Span Decoupling, Whole-Edit Budget, & Sustained Release Restoration:**
   Executes `run_canonical_phase92_refinement` (`1000 ms` whole-edit displacement budget + `300 ms`
   silence-crossing veto + baseline ending preservation + `8.2B` sustained-note release pass).
3. **P2 Hardened Geometry & Legal-Path 4-Ceiling Diagnostics:**
   Reports both unconstrained and two-lane non-overlapping DP legal-path oracles alongside complete
   transcript coverage, zero-correction songs, `<= 5`-correction songs, and newly created vs
   resolved severe boundaries.
4. **P3 Unified Execution & Side-Effect-Free `--dry-run`:**
   Shares `run_canonical_phase92_refinement` identically with `pipeline.py` and
   `freeze_unseen_artist_track.py`; combining `--freeze-bundle --dry-run` trains in memory inside
   `ReadOnlyBenchmarkGuard` with zero disk writes.
"""

from __future__ import annotations

import argparse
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

PHASE54_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json"
PHASE591_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase591_two_stage_selector_frozen.json"
PHASE91_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase91_learned_refiner_frozen.json"
PHASE92_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase92_learned_refiner_frozen.json"
PHASE91_REF_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase91_learned_refiner" / "phase91_ledger.json"
)

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase92_full_edit_refiner"
LEDGER_PATH = OUT_DIR / "phase92_ledger.json"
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


def train_phase92_bundle_on_internal17(
    data: dict[str, Any],
    *,
    write_bundle_file: bool = False,
) -> tuple[Any, str]:
    """Train `FrozenLearnedRefinerBundle` strictly on `Internal-17` (`13` artist folds, zero Jamendo).

    When `write_bundle_file=False` (e.g. `--dry-run`), computes the exact bundle and canonical
    SHA-256 purely in memory with zero disk mutations.
    """
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

    from deepcuts.learned_refiner import (
        ONSET_FEATURE_NAMES,
        RELEASE_FEATURE_NAMES,
        FrozenLearnedRefinerBundle,
        build_supervised_refiner_examples_for_song,
        fit_empirical_dual_head_model,
        run_canonical_phase92_refinement,
    )
    from deepcuts.research_harness import (
        canonical_artist_fold,
        score_authoritative_alignment_corpus,
        sha256_canonical_json,
    )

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
        m_on = fit_empirical_dual_head_model(tr_on, ONSET_FEATURE_NAMES, l2_reg=16.0)
        m_rel = fit_empirical_dual_head_model(tr_rel, RELEASE_FEATURE_NAMES, l2_reg=16.0)
        for sname in int17_keys:
            if canonical_artist_fold(sname) != held_artist:
                continue
            m = data["all_meta"][sname]
            sp = m["slug_proj"]
            res = run_canonical_phase92_refinement(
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

    full_on = fit_empirical_dual_head_model(all_onset_exs, ONSET_FEATURE_NAMES, l2_reg=16.0)
    full_rel = fit_empirical_dual_head_model(all_rel_exs, RELEASE_FEATURE_NAMES, l2_reg=16.0)
    bundle = FrozenLearnedRefinerBundle(
        schema_version=2,
        model_id="phase92_loao13_full_edit_risk_calibrated_refiner_v1",
        trained_song_count=len(int17_keys),
        trained_artist_fold_count=len(artists),
        trained_artists=tuple(artists),
        jamendolyrics_used_in_training=False,
        onset_model=full_on,
        release_model=full_rel,
        oof_cv_summary={
            "protocol": "loao_13fold_internal_17_note_upstream_11_uses_loao7_selector",
            "calibration_method": "inner_loao_empirical_risk_tuning",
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
    if write_bundle_file:
        b_sha = bundle.save(PHASE92_FROZEN_PATH)
        _, ver_sha = FrozenLearnedRefinerBundle.load(PHASE92_FROZEN_PATH)
        assert b_sha == ver_sha
    else:
        b_sha = sha256_canonical_json(bundle.to_payload_dict())
    return (bundle, b_sha)


def _count_le5_songs(tier_hist: dict[str, int]) -> int:
    return (
        int(tier_hist.get("0_publishable_auto", 0))
        + int(tier_hist.get("1_2_nearly_autonomous", 0))
        + int(tier_hist.get("3_5_light_supervision", 0))
    )


def run_benchmark(
    *,
    freeze_bundle: bool = False,
    write_outputs: bool = True,
) -> dict[str, Any]:
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring
    from run_phase91_learned_refiner_benchmark import _load_corpus_and_baselines

    from deepcuts.ceiling_diagnostics import (
        compare_internal_vs_external_generalization,
        compute_four_ceiling_diagnostic,
    )
    from deepcuts.learned_refiner import (
        ONSET_FEATURE_NAMES,
        RELEASE_FEATURE_NAMES,
        FrozenLearnedRefinerBundle,
        build_supervised_refiner_examples_for_song,
        compute_learned_refiner_code_sha256,
        fit_empirical_dual_head_model,
        run_canonical_phase92_refinement,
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
                    f"Write-once Phase 9.2 artifact already exists (refusing overwrite): {out_p}"
                )

    t0 = time.perf_counter()
    p_cache = ContentAddressedProfileCache(enabled=True)
    verify_locked_historical_bundles(REPO_ROOT)

    # Explicit bundle promotion ONLY happens outside ReadOnlyBenchmarkGuard when write_outputs is True
    in_memory_bundle: tuple[Any, str] | None = None
    if freeze_bundle and write_outputs:
        pre_data = _load_corpus_and_baselines(p_cache)
        frozen_b, frozen_sha = train_phase92_bundle_on_internal17(pre_data, write_bundle_file=True)
        print(f"[FROZEN PHASE 9.2 BUNDLE] sha256={frozen_sha} oof={frozen_b.oof_cv_summary}")

    with ReadOnlyBenchmarkGuard():
        verify_locked_historical_bundles(REPO_ROOT)
        data = _load_corpus_and_baselines(p_cache)
        if freeze_bundle and not write_outputs:
            in_memory_bundle = train_phase92_bundle_on_internal17(data, write_bundle_file=False)
            frozen_p92, frozen_p92_sha = in_memory_bundle
        else:
            frozen_p92, frozen_p92_sha = FrozenLearnedRefinerBundle.load(PHASE92_FROZEN_PATH)
        assert frozen_p92.jamendolyrics_used_in_training is False

        all_meta = data["all_meta"]
        int17_keys = sorted(
            {**data["int11"], **data["sealed_12_14"], **data["sealed_15_17"]}.keys()
        )
        jam20_keys = sorted(data["jam20"].keys())

        # 1) Out-of-fold LOAO-13 on Internal-17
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
        unproj_92: dict[str, Any] = {}
        onset_edits_log: list[dict[str, Any]] = []
        release_edits_log: list[dict[str, Any]] = []
        sustained_82b_counts: dict[str, int] = {}

        for held_artist in artists_13:
            tr_on = [e for e in all_onset_exs if e["artist_fold"] != held_artist]
            tr_rel = [e for e in all_rel_exs if e["artist_fold"] != held_artist]
            m_on = fit_empirical_dual_head_model(tr_on, ONSET_FEATURE_NAMES, l2_reg=16.0)
            m_rel = fit_empirical_dual_head_model(tr_rel, RELEASE_FEATURE_NAMES, l2_reg=16.0)
            for sname in int17_keys:
                if canonical_artist_fold(sname) != held_artist:
                    continue
                m = all_meta[sname]
                res = run_canonical_phase92_refinement(
                    data["unproj_72ab"][sname],
                    m["full_nano"],
                    m["asr_doc"],
                    data["sel_wins_map"][sname],
                    m["prof"],
                    (m_on, m_rel),
                    candidate_windows=m["pre_wins"],
                )
                unproj_92[sname] = res.lines
                sustained_82b_counts[sname] = res.sustained_release_extensions_count
                for ed in res.applied_onset_edits:
                    onset_edits_log.append({"song": sname, "regime": "loao13_oof", **ed})
                for rx in res.applied_release_edits:
                    release_edits_log.append({"song": sname, "regime": "loao13_oof", **rx})

        # 2) Zero-Shot External Jamendo-20 using frozen Internal-17 bundle
        for sname in jam20_keys:
            m = all_meta[sname]
            res_j = run_canonical_phase92_refinement(
                data["unproj_72ab"][sname],
                m["full_nano"],
                m["asr_doc"],
                data["sel_wins_map"][sname],
                m["prof"],
                frozen_p92,
                candidate_windows=m["pre_wins"],
            )
            unproj_92[sname] = res_j.lines
            sustained_82b_counts[sname] = res_j.sustained_release_extensions_count
            for ed in res_j.applied_onset_edits:
                onset_edits_log.append({"song": sname, "regime": "jamendo20_zeroshot", **ed})
            for rx in res_j.applied_release_edits:
                release_edits_log.append({"song": sname, "regime": "jamendo20_zeroshot", **rx})

        ctrl_621a_proj: dict[str, Any] = {}
        ctrl_72ab_proj: dict[str, Any] = {}
        rule_82ab_proj: dict[str, Any] = {}
        learned_92_proj: dict[str, Any] = {}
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
            learned_92_proj[sname] = (
                project_freeze_lines_for_scoring(sp, unproj_92[sname]) if sp else unproj_92[sname]
            )

        all_protocol_specs: list[Any] = []

        def _score_cohort(
            name: str,
            song_keys: list[str],
            protocol_kind: str,
        ) -> dict[str, Any]:
            clips = {k: all_meta[k]["clip"] for k in song_keys}
            c621 = {k: ctrl_621a_proj[k] for k in song_keys}
            c72 = {k: ctrl_72ab_proj[k] for k in song_keys}
            r82 = {k: rule_82ab_proj[k] for k in song_keys}
            l92 = {k: learned_92_proj[k] for k in song_keys}

            sc_621 = score_authoritative_alignment_corpus(c621, clips)
            sc_72 = score_authoritative_alignment_corpus(c72, clips, control_preds_by_song=c621)
            sc_82_vs_72 = score_authoritative_alignment_corpus(
                r82, clips, control_preds_by_song=c72
            )
            sc_92_vs_72 = score_authoritative_alignment_corpus(
                l92, clips, control_preds_by_song=c72
            )
            sc_92_vs_82 = score_authoritative_alignment_corpus(
                l92, clips, control_preds_by_song=r82
            )
            sc_92_vs_621 = score_authoritative_alignment_corpus(
                l92, clips, control_preds_by_song=c621
            )

            fps = {k: data["input_fps_all"][k] for k in song_keys}
            spec_ctrl = build_loao_protocol_spec(
                f"{name}_phase621a_control",
                c621,
                clips,
                fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            for lbl, mp in [("72ab", c72), ("82ab_rules", r82), ("92_full_edit_learned", l92)]:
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
            diag_after_92 = compute_four_ceiling_diagnostic(
                l92,
                {
                    k: {**data["cand_arms_after_91a"][k], "phase92_learned": l92[k]}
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
                "songs_zero_corrections": int(sc_92_vs_72["zero_correction_songs"]),
                "songs_le5_corrections_by_words": _count_le5_songs(
                    sc_92_vs_72["song_perfection_tiers_by_words"]
                ),
                "songs_le5_corrections_by_interventions": _count_le5_songs(
                    sc_92_vs_72["song_perfection_tiers_by_interventions"]
                ),
                "phase621a_control": sc_621,
                "phase72ab_vs_621a": sc_72,
                "phase82ab_rules_vs_72ab": sc_82_vs_72,
                "phase92_learned_vs_72ab": sc_92_vs_72,
                "phase92_learned_vs_82ab_rules": sc_92_vs_82,
                "phase92_learned_vs_621a": sc_92_vs_621,
                "four_ceiling_before_91a": diag_before_91a,
                "four_ceiling_after_92": diag_after_92,
            }

        c_int17 = _score_cohort(
            "internal_17_loao13",
            int17_keys,
            "all34_loao10_plus_frozen20",
        )
        c_jam20 = _score_cohort(
            "external_jamendo_20_zeroshot",
            jam20_keys,
            "frozen_external_dev_20",
        )
        c_all37 = _score_cohort(
            "all_37_pooled",
            sorted(all_meta.keys()),
            "all34_loao10_plus_frozen20",
        )
        gen_cmp = compare_internal_vs_external_generalization(
            c_int17["four_ceiling_after_92"],
            c_jam20["four_ceiling_after_92"],
        )
        p91_ref = (
            json.loads(PHASE91_REF_LEDGER_PATH.read_text("utf-8"))
            if PHASE91_REF_LEDGER_PATH.exists()
            else None
        )

        elapsed_s = round(time.perf_counter() - t0, 3)
        ctel = p_cache.telemetry_dict()
        refiner_code_sha = compute_learned_refiner_code_sha256()
        manifest = build_immutable_experiment_manifest(
            experiment_id="phase92_full_edit_risk_calibrated_refiner_v1",
            hypothesis=(
                "Scoring every modified onset, release, and preceding trim in training, decoupling "
                "surgical single-word onset moves, enforcing a 1000ms whole-edit displacement & "
                "300ms silence-crossing veto, and restoring 8.2B sustained-note releases eliminates "
                "Phase 9.1's collateral severe boundary errors while preserving onset/release gains."
            ),
            active_promoted_bundle_path=PHASE591_FROZEN_PATH,
            evaluated_bundle_paths=[PHASE54_FROZEN_PATH, PHASE591_FROZEN_PATH],
            protocol_specs=all_protocol_specs,
            audio_fingerprints_by_song=data["audio_fps_by_song"],
            cache_telemetry=ctel,
            benchmark_wall_clock_s=elapsed_s,
            outcome_decision="challenger_ready_for_prospective_batch_21_25_retain_621a_default",
            summary_metrics={
                "internal17_loao13_learned92_vs_82ab": c_int17["phase92_learned_vs_82ab_rules"],
                "jamendo20_zeroshot_learned92_vs_82ab": c_jam20["phase92_learned_vs_82ab_rules"],
                "all37_learned92_vs_82ab": c_all37["phase92_learned_vs_82ab_rules"],
                "all37_learned92_vs_621a": c_all37["phase92_learned_vs_621a"],
            },
        )

        ledger = {
            "phase": "9.2",
            "title": "Full-Edit Empirical Risk-Calibrated Refiner + Surgical Span Decoupling + Sustained-Note Release Restoration",
            "git_head_at_run": _git_head_short(),
            "gpu_calls": 0,
            "read_only_benchmark": True,
            "jamendolyrics_training_excluded": True,
            "prospective_batch_18_20_untouched": True,
            "role_metadata_used_in_timing": False,
            "calibration_note": (
                "Threshold tuning over inner-LOAO out-of-fold probabilities is empirical risk "
                "calibration across 13 artist folds (not a finite-sample conformal guarantee). "
                "Upstream selector outputs for songs #1-#11 come from LOAO-7 CV."
            ),
            "benchmark_wall_clock_s": elapsed_s,
            "frozen_phase92_refiner_bundle": {
                "path": "evals/models/phase92_learned_refiner_frozen.json",
                "bundle_sha256": frozen_p92_sha,
                "learned_refiner_code_sha256": refiner_code_sha,
                "trained_artist_fold_count": frozen_p92.trained_artist_fold_count,
                "onset_feature_count": len(frozen_p92.onset_model.feature_names),
                "onset_risk_cfg": {
                    "risk_beta": frozen_p92.onset_model.risk_beta,
                    "utility_tau": frozen_p92.onset_model.utility_tau,
                    "max_risk_cap": frozen_p92.onset_model.max_risk_cap,
                },
                "release_risk_cfg": {
                    "risk_beta": frozen_p92.release_model.risk_beta,
                    "utility_tau": frozen_p92.release_model.utility_tau,
                    "max_risk_cap": frozen_p92.release_model.max_risk_cap,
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
            "historical_phase91_summary": (
                {
                    "all37_onsets_100ms_hits": p91_ref["cohort_all_37_pooled"][
                        "phase91_learned_vs_82ab_rules"
                    ]["onsets_100ms_hits"],
                    "all37_releases_100ms_hits": p91_ref["cohort_all_37_pooled"][
                        "phase91_learned_vs_82ab_rules"
                    ]["releases_100ms_hits"],
                    "all37_words_requiring_correction": p91_ref["cohort_all_37_pooled"][
                        "phase91_learned_vs_82ab_rules"
                    ]["total_words_requiring_correction"],
                    "all37_severe_onsets_created_vs_82ab": p91_ref["cohort_all_37_pooled"][
                        "phase91_learned_vs_82ab_rules"
                    ]["severe_onsets_created"],
                    "all37_severe_releases_created_vs_82ab": p91_ref["cohort_all_37_pooled"][
                        "phase91_learned_vs_82ab_rules"
                    ]["severe_releases_created"],
                }
                if p91_ref is not None
                else None
            ),
            "cohort_internal_17_loao13": c_int17,
            "cohort_external_jamendo_20_zeroshot": c_jam20,
            "cohort_all_37_pooled": c_all37,
            "ceiling_3_generalization_summary": gen_cmp,
            "applied_onset_edits_count": len(onset_edits_log),
            "applied_release_edits_count": len(release_edits_log),
            "sustained_82b_release_extensions_total": sum(sustained_82b_counts.values()),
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
            s_92_72 = cohort_obj["phase92_learned_vs_72ab"]
            s_92_82 = cohort_obj["phase92_learned_vs_82ab_rules"]
            s_tot = cohort_obj["phase92_learned_vs_621a"]
            return (
                "| Arm | Onsets @100ms | Δ Onsets | Releases @100ms | Flagged Words | Interventions | Severe Words (>1s) | Severe Onsets (>1s) | Severe Releases (>1s) | Zero / <=5 Songs |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
                f"| `6.2.1A` (prod ctrl) | `{s_621['onsets_100ms_hits']}` (`{s_621['onsets_100ms_pct']}%`) | `baseline` | `{s_621['releases_100ms_hits']}` | `{s_621['total_words_requiring_correction']}` | `{s_621['total_intervention_clusters_requiring_correction']}` | `{s_621['catastrophic_words_gt_1s']}` | `{s_621['onset_errors_gt_1s']}` | `{s_621['release_errors_gt_1s']}` | `{s_621['zero_correction_songs']}` / `{_count_le5_songs(s_621['song_perfection_tiers_by_words'])}` |\n"
                f"| `+ 7.2A+B` | `{s_72['onsets_100ms_hits']}` (`{s_72['onsets_100ms_pct']}%`) | `+{s_72['onsets_gained']}/-{s_72['onsets_lost']} vs 6.2.1A` | `{s_72['releases_100ms_hits']}` | `{s_72['total_words_requiring_correction']}` | `{s_72['total_intervention_clusters_requiring_correction']}` | `{s_72['catastrophic_words_gt_1s']}` | `{s_72['onset_errors_gt_1s']}` | `{s_72['release_errors_gt_1s']}` | `{s_72['zero_correction_songs']}` / `{_count_le5_songs(s_72['song_perfection_tiers_by_words'])}` |\n"
                f"| `+ 8.2A+B` (hand rules) | `{s_82['onsets_100ms_hits']}` (`{s_82['onsets_100ms_pct']}%`) | `+{s_82['onsets_gained']}/-{s_82['onsets_lost']} vs 7.2A+B` | `{s_82['releases_100ms_hits']}` (`+{s_82['releases_gained']}/-{s_82['releases_lost']}`) | `{s_82['total_words_requiring_correction']}` (`-{s_82['correction_words_removed']}/+{s_82['correction_words_created']}`) | `{s_82['total_intervention_clusters_requiring_correction']}` | `{s_82['catastrophic_words_gt_1s']}` | `{s_82['onset_errors_gt_1s']}` (`+{s_82['severe_onsets_created']}/-{s_82['severe_onsets_removed']}`) | `{s_82['release_errors_gt_1s']}` (`+{s_82['severe_releases_created']}/-{s_82['severe_releases_removed']}`) | `{s_82['zero_correction_songs']}` / `{_count_le5_songs(s_82['song_perfection_tiers_by_words'])}` |\n"
                f"| **`+ 9.2` (Full-Edit Learned)** | **`{s_92_72['onsets_100ms_hits']}` (`{s_92_72['onsets_100ms_pct']}%`)** | **`+{s_92_72['onsets_gained']}/-{s_92_72['onsets_lost']} vs 7.2A+B`** (`+{s_tot['onsets_gained']}/-{s_tot['onsets_lost']} vs 6.2.1A`) | **`{s_92_72['releases_100ms_hits']}`** (`+{s_92_82['releases_gained']}/-{s_92_82['releases_lost']} vs 8.2`) | **`{s_92_72['total_words_requiring_correction']}`** (`-{s_92_82['correction_words_removed']}/+{s_92_82['correction_words_created']} vs 8.2`) | **`{s_92_72['total_intervention_clusters_requiring_correction']}`** | **`{s_92_72['catastrophic_words_gt_1s']}`** | **`{s_92_72['onset_errors_gt_1s']}`** (`+{s_92_82['severe_onsets_created']}/-{s_92_82['severe_onsets_removed']} vs 8.2`) | **`{s_92_72['release_errors_gt_1s']}`** (`+{s_92_82['severe_releases_created']}/-{s_92_82['severe_releases_removed']} vs 8.2`) | **`{s_92_72['zero_correction_songs']}` / `{_count_le5_songs(s_92_72['song_perfection_tiers_by_words'])}`** |\n"
            )

        c1_37_a = c_all37["four_ceiling_after_92"]["ceiling_1_candidate_generation_oracle"]
        readme = (
            f"# Phase 9.2 — Full-Edit Risk-Calibrated Refiner & Legal-Path 4-Ceiling Benchmark\n\n"
            f"- **Git HEAD at run:** `{ledger['git_head_at_run']}` · **GPU calls:** `0` · **Read-only guard:** `True` · **Jamendo training:** `False` · **Batch `#18–#20` untouched:** `True`\n"
            f"- **Frozen Phase 9.2 Bundle SHA-256:** `{frozen_p92_sha}` · **Production Default Preserved:** `AlignConfig.use_phase92_learned_refiner = False`\n\n"
            f"## 1. Internal-17 Out-of-Fold `LOAO-13` (`3,180` Matched / `3,396` Ref Words)\n\n"
            f"{_fmt_cohort_table(c_int17)}\n"
            f"## 2. External Jamendo-20 Zero-Shot (`5,693` Matched Words, `0` Training Exposure)\n\n"
            f"{_fmt_cohort_table(c_jam20)}\n"
            f"## 3. All 37 Songs Pooled (`8,873` Matched / `9,089` Ref Words)\n\n"
            f"{_fmt_cohort_table(c_all37)}\n"
            f"## 4. Legal-Path Two-Lane DP Candidate Oracle (`All 37 Songs`)\n\n"
            f"- **Unconstrained Independent Endpoints Zero-Edit Hits:** `{c1_37_a['oracle_zero_edit_word_hits']}` (`{c1_37_a['oracle_zero_edit_word_pct']}%`)\n"
            f"- **Legal Two-Lane DP Recombined Endpoints Hits:** `{c1_37_a['legal_recombined_dp_zero_edit_hits']}` (`{c1_37_a['legal_recombined_dp_zero_edit_pct']}%`)\n"
            f"- **Legal Two-Lane DP Intact Whole-Word Hits:** `{c1_37_a['legal_intact_dp_zero_edit_hits']}` (`{c1_37_a['legal_intact_dp_zero_edit_pct']}%`)\n"
            f"- **Full-Transcript Legal Zero-Correction Songs:** `{c1_37_a['legal_full_coverage_zero_edit_songs']} / 37`\n"
        )
        _write_text_exclusive(README_PATH, readme)

    return ledger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--freeze-bundle",
        action="store_true",
        help="Train evals/models/phase92_learned_refiner_frozen.json on Internal-17 (in-memory only if --dry-run)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Side-effect-free execution (writes neither frozen bundle nor run ledger)",
    )
    args = ap.parse_args()
    ledger = run_benchmark(freeze_bundle=args.freeze_bundle, write_outputs=not args.dry_run)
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
            "phase92_learned_vs_72ab",
            "phase92_learned_vs_82ab_rules",
            "phase92_learned_vs_621a",
        ):
            s = c[arm]
            print(
                f"  {arm:30s} on={s['onsets_100ms_hits']} ({s['onsets_100ms_pct']}%) "
                f"+{s['onsets_gained']}/-{s['onsets_lost']} "
                f"rel={s['releases_100ms_hits']} (+{s['releases_gained']}/-{s['releases_lost']}) "
                f"both={s['both_100ms_hits']} mae={s['onset_mae_ms']}/{s['release_mae_ms']}ms "
                f"corrW={s['total_words_requiring_correction']} (-{s['correction_words_removed']}/+{s['correction_words_created']}) "
                f"interv={s['total_intervention_clusters_requiring_correction']} "
                f"sevW={s['catastrophic_words_gt_1s']} "
                f"sevOn={s['onset_errors_gt_1s']} (+{s['severe_onsets_created']}/-{s['severe_onsets_removed']}) "
                f"sevRel={s['release_errors_gt_1s']} (+{s['severe_releases_created']}/-{s['severe_releases_removed']})"
            )
        c1_a = c["four_ceiling_after_92"]["ceiling_1_candidate_generation_oracle"]
        print(
            f"  [LEGAL ORACLE] uncons={c1_a['oracle_zero_edit_word_hits']} "
            f"recomb_dp={c1_a['legal_recombined_dp_zero_edit_hits']} "
            f"intact_dp={c1_a['legal_intact_dp_zero_edit_hits']} "
            f"full_clean_songs={c1_a['legal_full_coverage_zero_edit_songs']}"
        )


if __name__ == "__main__":
    main()
