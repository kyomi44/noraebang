#!/usr/bin/env python3
"""Phase 9.3 — Write-Once 37-Song Globally Consistent Viterbi Sequence Selector Benchmark (`8,873` Words).

Evaluates Phase 9.2.1 (post-audit refiner) + Phase 9.3 (`9.3A-nano`, `9.3A` intact whole-word with
`9.3C` per-word recovered `SingingCTCTrellis`, `9.3A+B` recombined starts & releases, and direct
single-stage `7.2A+B+8.2B -> 9.3A+B`) across all 37 cached songs (`0` GPU calls):

- **Internal-17 (`3,180` matched / `3,396` ref words across `13` distinct artist folds):**
  Evaluated strictly **out-of-fold under Leave-One-Artist-Out (`LOAO-13`)** so neither base `9.2.1`
  weights, sequence-selector feature scalers/weights, nor inner-LOAO Viterbi thresholds ever see
  the evaluated artist.
- **External Jamendo-20 (`5,693` matched words across `20` unseen external artists):**
  Evaluated **100% zero-shot** using models trained exclusively on Internal-17
  (`jamendolyrics_used_in_training == False`).
- **Read-Only Dry-Run Parity (`ReadOnlyBenchmarkGuard`):**
  Combining `--freeze-bundle --dry-run` trains and evaluates every arm purely in memory with zero
  disk mutations; historical frozen bundles and `#18-#20` blind freezes remain byte-for-byte untouched.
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
PHASE92_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase92_learned_refiner_frozen.json"
PHASE93_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase93_sequence_selector_frozen.json"
OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase93_sequence_selector"
LEDGER_PATH = OUT_DIR / "phase93_ledger.json"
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


def _count_le5_songs(tier_hist: dict[str, int]) -> int:
    return (
        int(tier_hist.get("0_publishable_auto", 0))
        + int(tier_hist.get("1_2_nearly_autonomous", 0))
        + int(tier_hist.get("3_5_light_supervision", 0))
    )


def _compute_phase921_oof_and_zeroshot(data: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    """Run post-audit Phase 9.2.1 (atomic word-risk labels + live inter-line collision check + 9.3C trellis)
    strictly out-of-fold on Internal-17 (`LOAO-13`) and zero-shot on Jamendo-20."""
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

    from deepcuts.learned_refiner import (
        ONSET_FEATURE_NAMES,
        RELEASE_FEATURE_NAMES,
        FrozenLearnedRefinerBundle,
        build_supervised_refiner_examples_for_song,
        fit_empirical_dual_head_model,
        run_canonical_phase92_refinement,
    )
    from deepcuts.research_harness import canonical_artist_fold

    all_meta = data["all_meta"]
    int17_keys = sorted({**data["int11"], **data["sealed_12_14"], **data["sealed_15_17"]}.keys())
    jam20_keys = sorted(data["jam20"].keys())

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
    unproj_921: dict[str, Any] = {}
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
            unproj_921[sname] = res.lines

    # On Jamendo-20 (and live unseen tracks in pipeline / blind freeze), execute the exact frozen
    # approved Phase 9.2 bundle (`evals/models/phase92_learned_refiner_frozen.json`) for 100%
    # production parity, while Internal-17 stays strictly out-of-fold under LOAO-13!
    p92_frozen_bundle, _ = FrozenLearnedRefinerBundle.load(PHASE92_FROZEN_PATH)
    for sname in jam20_keys:
        m = all_meta[sname]
        res_j = run_canonical_phase92_refinement(
            data["unproj_72ab"][sname],
            m["full_nano"],
            m["asr_doc"],
            data["sel_wins_map"][sname],
            m["prof"],
            p92_frozen_bundle,
            candidate_windows=m["pre_wins"],
        )
        unproj_921[sname] = res_j.lines
    return (unproj_921, p92_frozen_bundle)


def _run_sequence_selector_arm(
    data: dict[str, Any],
    base_unproj_by_song: dict[str, Any],
    *,
    model_id: str,
    enabled_families: tuple[str, ...],
    allow_endpoint_recombination: bool,
    viterbi_base_by_song: dict[str, Any] | None = None,
    viterbi_nano_by_song: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    """Run LOAO-13 OOF on Internal-17 + zero-shot on Jamendo-20 for one Phase 9.3 variant."""
    t_arm = time.perf_counter()
    print(f"[phase93] running arm {model_id} ...", flush=True)
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

    from deepcuts.research_harness import (
        canonical_artist_fold,
        score_authoritative_alignment_corpus,
    )
    from deepcuts.sequence_selector import (
        FrozenSequenceSelectorBundle,
        compute_sequence_selector_code_sha256,
        fit_sequence_selector_model,
        prepare_sequence_training_song,
        run_canonical_phase93_sequence_selection,
    )

    all_meta = data["all_meta"]
    int17_keys = sorted({**data["int11"], **data["sealed_12_14"], **data["sealed_15_17"]}.keys())
    jam20_keys = sorted(data["jam20"].keys())
    artists_13 = sorted({canonical_artist_fold(s) for s in int17_keys})

    prepped_17 = []
    prepped_by_song = {}
    for sname in int17_keys:
        m = all_meta[sname]
        af = canonical_artist_fold(sname)
        sp = m["slug_proj"]
        b_lns = base_unproj_by_song[sname]
        proj_b = project_freeze_lines_for_scoring(sp, b_lns) if sp else None
        ps = prepare_sequence_training_song(
            sname,
            af,
            b_lns,
            m["full_nano"],
            m["asr_doc"],
            data["sel_wins_map"][sname],
            m["prof"],
            m["clip"],
            candidate_windows=m["pre_wins"],
            projected_base_lines=proj_b,
            enabled_families=enabled_families,
            allow_endpoint_recombination=allow_endpoint_recombination,
            precomputed_viterbi_base=(
                viterbi_base_by_song[sname] if viterbi_base_by_song is not None else None
            ),
            precomputed_viterbi_nano=(
                viterbi_nano_by_song[sname] if viterbi_nano_by_song is not None else None
            ),
        )
        prepped_17.append(ps)
        prepped_by_song[sname] = ps

    code_sha = compute_sequence_selector_code_sha256()
    unproj_out: dict[str, Any] = {}
    edits_log: list[dict[str, Any]] = []

    for held_artist in artists_13:
        tr_songs = [ps for ps in prepped_17 if ps.artist_fold != held_artist]
        fold_head, fold_edge = fit_sequence_selector_model(tr_songs, l2_reg=18.0)
        fold_bundle = FrozenSequenceSelectorBundle(
            schema_version=1,
            model_id=model_id,
            sequence_selector_code_sha256=code_sha,
            trained_song_count=len(tr_songs),
            trained_artist_fold_count=len(artists_13) - 1,
            trained_artists=tuple(sorted({ps.artist_fold for ps in tr_songs})),
            jamendolyrics_used_in_training=False,
            enabled_families=enabled_families,
            allow_endpoint_recombination=allow_endpoint_recombination,
            apply_post_82b_releases=False,
            edge_scale=fold_edge,
            coherence_bonus=0.04 if fold_edge > 0.0 else 0.0,
            node_model=fold_head,
            oof_cv_summary={},
        )
        for sname in int17_keys:
            if canonical_artist_fold(sname) != held_artist:
                continue
            m = all_meta[sname]
            ps_s = prepped_by_song[sname]
            res = run_canonical_phase93_sequence_selection(
                base_unproj_by_song[sname],
                m["full_nano"],
                m["asr_doc"],
                data["sel_wins_map"][sname],
                m["prof"],
                fold_bundle,
                candidate_windows=m["pre_wins"],
                precomputed_lattice=ps_s.sites_by_lane,
                precomputed_transitions=ps_s.transitions_by_lane,
            )
            unproj_out[sname] = res.lines
            for ed in res.selected_word_edits:
                edits_log.append({"song": sname, "regime": "loao13_oof", **ed})

    # Fit full Internal-17 bundle (`0%` Jamendo exposure) and evaluate Jamendo-20 zero-shot
    full_head, full_edge = fit_sequence_selector_model(prepped_17, l2_reg=18.0)
    clips_17 = {k: all_meta[k]["clip"] for k in int17_keys}
    oof_proj_17 = {
        k: (
            project_freeze_lines_for_scoring(all_meta[k]["slug_proj"], unproj_out[k])
            if all_meta[k]["slug_proj"]
            else unproj_out[k]
        )
        for k in int17_keys
    }
    base_proj_17 = {
        k: (
            project_freeze_lines_for_scoring(all_meta[k]["slug_proj"], base_unproj_by_song[k])
            if all_meta[k]["slug_proj"]
            else base_unproj_by_song[k]
        )
        for k in int17_keys
    }
    sc_oof_17 = score_authoritative_alignment_corpus(
        oof_proj_17, clips_17, control_preds_by_song=base_proj_17
    )

    full_bundle = FrozenSequenceSelectorBundle(
        schema_version=1,
        model_id=model_id,
        sequence_selector_code_sha256=code_sha,
        trained_song_count=len(int17_keys),
        trained_artist_fold_count=len(artists_13),
        trained_artists=tuple(artists_13),
        jamendolyrics_used_in_training=False,
        enabled_families=enabled_families,
        allow_endpoint_recombination=allow_endpoint_recombination,
        apply_post_82b_releases=False,
        edge_scale=full_edge,
        coherence_bonus=0.04 if full_edge > 0.0 else 0.0,
        node_model=full_head,
        oof_cv_summary={
            "protocol": "loao_13fold_internal_17_sequence_viterbi",
            "calibration_method": "inner_loao_sequence_viterbi_risk_tuning",
            "matched_words": sc_oof_17["matched_words"],
            "onsets_100ms_hits": sc_oof_17["onsets_100ms_hits"],
            "onsets_gained_vs_base": sc_oof_17["onsets_gained"],
            "onsets_lost_vs_base": sc_oof_17["onsets_lost"],
            "releases_100ms_hits": sc_oof_17["releases_100ms_hits"],
            "releases_gained_vs_base": sc_oof_17["releases_gained"],
            "releases_lost_vs_base": sc_oof_17["releases_lost"],
            "both_100ms_hits": sc_oof_17["both_100ms_hits"],
            "correction_words_removed_vs_base": sc_oof_17["correction_words_removed"],
            "correction_words_created_vs_base": sc_oof_17["correction_words_created"],
            "severe_onsets_created": sc_oof_17["severe_onsets_created"],
            "severe_releases_created": sc_oof_17["severe_releases_created"],
        },
    )

    for sname in jam20_keys:
        m = all_meta[sname]
        res_j = run_canonical_phase93_sequence_selection(
            base_unproj_by_song[sname],
            m["full_nano"],
            m["asr_doc"],
            data["sel_wins_map"][sname],
            m["prof"],
            full_bundle,
            candidate_windows=m["pre_wins"],
            precomputed_viterbi_base=(
                viterbi_base_by_song[sname] if viterbi_base_by_song is not None else None
            ),
            precomputed_viterbi_nano=(
                viterbi_nano_by_song[sname] if viterbi_nano_by_song is not None else None
            ),
        )
        unproj_out[sname] = res_j.lines
        for ed in res_j.selected_word_edits:
            edits_log.append({"song": sname, "regime": "jamendo20_zeroshot", **ed})

    print(
        f"[phase93] finished {model_id} in {time.perf_counter() - t_arm:.1f}s "
        f"(edits={len(edits_log)}, beta={full_head.risk_beta}, tau={full_head.utility_tau}, cap={full_head.max_risk_cap}, edge={full_edge})",
        flush=True,
    )
    return (unproj_out, full_bundle, edits_log)


def render_phase93_markdown(ledger: dict[str, Any]) -> str:
    c = ledger["cohorts"]
    lines = [
        "# Phase 9.3 — Globally Consistent Per-Lane Viterbi Sequence Selector & Phase 9.2.1 Benchmark",
        "",
        f"- **Git Commit:** `{ledger['git_commit']}`",
        f"- **Promoted Challenger Bundle (`9.3A-nano`):** `{ledger['frozen_phase93_bundle']['path']}` (`sha256={ledger['frozen_phase93_bundle']['bundle_sha256'][:16]}...`)",
        f"- **Sequence Selector Code SHA-256:** `{ledger['sequence_selector_code_sha256'][:16]}...`",
        f"- **External JamendoLyrics Used in Training:** `{ledger['frozen_phase93_bundle']['jamendolyrics_used_in_training']}`",
        "",
        "## Controlled 37-Song Ablation Ladder (`All-37 Pooled`, `8,873` Matched Words)",
        "",
        "| Arm | `@100ms` Starts | `@100ms` Ends | `@100ms` Both | Words Req. Corr. | Interventions | Severe Words (`>1s`) | `0`-Corr Songs | `<=5`-Word Songs |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    a37 = c["all_37_pooled"]
    for label, key in [
        ("`Phase 6.2.1A` (Production Control)", "phase621a_control"),
        ("`Phase 7.2A+B`", "phase72ab_vs_621a"),
        ("`Phase 8.2A+B` (Hand-Crafted Rules)", "phase82ab_rules_vs_72ab"),
        ("`Phase 9.2.1` (Post-Audit Local Refiner)", "phase921_refiner_vs_72ab"),
        ("`Phase 9.3A-nano` (`9.2.1` + `Cohere Nano` Viterbi)", "phase93a_nano_vs_72ab"),
        ("`Phase 9.3A` (All Intact + `9.3C` Trellis Viterbi)", "phase93a_intact_vs_72ab"),
        ("`Phase 9.3A+B` (Recombined Starts & Releases Viterbi)", "phase93ab_recombined_vs_72ab"),
        ("`Phase 9.3-direct` (`7.2A+B+8.2B` -> `9.3A+B` Single-Stage)", "phase93_direct_vs_72ab"),
    ]:
        sc = a37[key]
        le5 = _count_le5_songs(sc["song_perfection_tiers_by_words"])
        lines.append(
            f"| {label} | `{sc['onsets_100ms_hits']}` (`{sc['onsets_100ms_pct']:.2f}%`) "
            f"| `{sc['releases_100ms_hits']}` (`{sc['releases_100ms_pct']:.2f}%`) "
            f"| `{sc['both_100ms_hits']}` (`{sc['both_100ms_pct']:.2f}%`) "
            f"| `{sc['total_words_requiring_correction']}` "
            f"| `{sc['total_intervention_clusters_requiring_correction']}` "
            f"| `{sc['catastrophic_words_gt_1s']}` "
            f"| `{sc['zero_correction_songs']}` | `{le5}` |"
        )
    lines.append("")
    lines.append("## Cohort Breakdown: `Internal-17 LOAO-13` vs `External Jamendo-20 Zero-Shot`")
    lines.append("")
    lines.append(
        "| Cohort | Arm | `@100ms` Starts | `@100ms` Ends | Words Req. Corr. | Corr. Removed / Created vs `9.2.1` | New Severe Starts / Ends vs `8.2` |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for cname, clabel in [
        ("internal_17_loao13", "Internal-17 (LOAO-13 OOF)"),
        ("external_jamendo_20_zeroshot", "Jamendo-20 (Zero-Shot)"),
        ("all_37_pooled", "All-37 Pooled"),
    ]:
        cd = c[cname]
        for albl, vs921_k, vs82_k in [
            ("`9.2.1`", "phase921_vs_921", "phase921_vs_82ab"),
            ("`9.3A-nano`", "phase93a_nano_vs_921", "phase93a_nano_vs_82ab"),
            ("`9.3A` (Intact)", "phase93a_intact_vs_921", "phase93a_intact_vs_82ab"),
            (
                "`9.3A+B` (Recombined)",
                "phase93ab_recombined_vs_921",
                "phase93ab_recombined_vs_82ab",
            ),
            ("`9.3-direct`", "phase93_direct_vs_921", "phase93_direct_vs_82ab"),
        ]:
            s921 = cd[vs921_k]
            s82 = cd[vs82_k]
            lines.append(
                f"| {clabel} | {albl} | `{s921['onsets_100ms_hits']}` (`{s921['onsets_100ms_pct']:.2f}%`) "
                f"| `{s921['releases_100ms_hits']}` (`{s921['releases_100ms_pct']:.2f}%`) "
                f"| `{s921['total_words_requiring_correction']}` "
                f"| `-{s921['correction_words_removed']} / +{s921['correction_words_created']}` "
                f"| `+{s82['severe_onsets_created']} / +{s82['severe_releases_created']}` |"
            )
    lines.append("")
    return "\n".join(lines)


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
    from deepcuts.phase82_micro_seams import apply_phase82b_phoneme_melisma_sustained_releases
    from deepcuts.research_harness import (
        ContentAddressedProfileCache,
        ReadOnlyBenchmarkGuard,
        assert_matched_experiment_protocol,
        build_immutable_experiment_manifest,
        build_loao_protocol_spec,
        score_authoritative_alignment_corpus,
        sha256_canonical_json,
        verify_locked_historical_bundles,
        write_immutable_experiment_manifest,
    )
    from deepcuts.sequence_selector import (
        DEFAULT_INTACT_FAMILIES,
        FrozenSequenceSelectorBundle,
        compute_sequence_selector_code_sha256,
    )
    from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

    if write_outputs:
        for out_p in (LEDGER_PATH, README_PATH, MANIFEST_PATH):
            if out_p.exists():
                raise FileExistsError(
                    f"Write-once Phase 9.3 artifact already exists (refusing overwrite): {out_p}"
                )

    t0 = time.perf_counter()
    p_cache = ContentAddressedProfileCache(enabled=True)
    verify_locked_historical_bundles(REPO_ROOT)

    cached_pre_921: dict[str, Any] | None = None
    pre_frozen_bundle: tuple[Any, str] | None = None
    if freeze_bundle and write_outputs:
        pre_data = _load_corpus_and_baselines(p_cache)
        cached_pre_921, _ = _compute_phase921_oof_and_zeroshot(pre_data)
        _, b93_full, _ = _run_sequence_selector_arm(
            pre_data,
            cached_pre_921,
            model_id="phase93a_nano_loao13_viterbi_sequence_selector_v1",
            enabled_families=("full_nano",),
            allow_endpoint_recombination=False,
        )
        f_sha = b93_full.save(PHASE93_FROZEN_PATH)
        _, v_sha = FrozenSequenceSelectorBundle.load(PHASE93_FROZEN_PATH, verify_code_sha=True)
        assert f_sha == v_sha
        pre_frozen_bundle = (b93_full, f_sha)
        print(f"[FROZEN PHASE 9.3 BUNDLE] sha256={f_sha} oof={b93_full.oof_cv_summary}")

    with ReadOnlyBenchmarkGuard():
        verify_locked_historical_bundles(REPO_ROOT)
        data = _load_corpus_and_baselines(p_cache)
        all_meta = data["all_meta"]
        int17_keys = sorted(
            {**data["int11"], **data["sealed_12_14"], **data["sealed_15_17"]}.keys()
        )
        jam20_keys = sorted(data["jam20"].keys())
        all37_keys = sorted(all_meta.keys())

        print("[phase93] computing Phase 9.2.1 base & 9.3C SingingCTCTrellis caches...", flush=True)
        unproj_921 = (
            cached_pre_921
            if cached_pre_921 is not None
            else _compute_phase921_oof_and_zeroshot(data)[0]
        )

        from deepcuts.intra_phrase_fusion import _lines_have_valid_matching_words
        from deepcuts.phrase_repair import (
            extract_unambiguous_asr_cues_for_lines,
            sanitize_free_transcript_chunks,
            validate_free_transcript_health,
        )

        # Direct 7.2A+B + 8.2B base (single-stage check without 9.2.1) & shared 9.3C trellises
        unproj_72_plus_82b: dict[str, Any] = {}
        vit_base_921: dict[str, Any] = {}
        vit_base_72: dict[str, Any] = {}
        vit_nano_all: dict[str, Any] = {}
        for sname, m in all_meta.items():
            prof = m["prof"]
            dur_t = float(prof.duration)
            l82b, _ = apply_phase82b_phoneme_melisma_sustained_releases(
                data["unproj_72ab"][sname], m["asr_doc"], prof
            )
            unproj_72_plus_82b[sname] = l82b
            asr_dict = m["asr_doc"] or {}
            raw_c = list(asr_dict.get("chunks") or [])
            ok_c, _ = validate_free_transcript_health(
                raw_c,
                alignment_error=asr_dict.get("alignment_error"),
                unaligned_words=asr_dict.get("unaligned_words"),
            )
            clean_c, _ = sanitize_free_transcript_chunks(raw_c) if ok_c else ([], 0)
            b921_lns = unproj_921[sname]
            cues_s = (
                extract_unambiguous_asr_cues_for_lines(b921_lns, clean_c)
                if clean_c
                else [[None] * len(ln.words) for ln in b921_lns]
            )
            safe_n = [
                nln
                if _lines_have_valid_matching_words(bln, nln, dur_t)
                else bln.model_copy(deep=True)
                for bln, nln in zip(b921_lns, m["full_nano"], strict=True)
            ]
            vit_base_921[sname] = generate_singing_ctc_viterbi_song(b921_lns, prof, asr_cues=cues_s)
            vit_base_72[sname] = generate_singing_ctc_viterbi_song(l82b, prof, asr_cues=cues_s)
            vit_nano_all[sname] = generate_singing_ctc_viterbi_song(safe_n, prof, asr_cues=cues_s)

        unproj_93a_nano, bundle_93a_nano, edits_93a_nano = _run_sequence_selector_arm(
            data,
            unproj_921,
            model_id="phase93a_nano_loao13_viterbi_sequence_selector_v1",
            enabled_families=("full_nano",),
            allow_endpoint_recombination=False,
            viterbi_base_by_song=vit_base_921,
            viterbi_nano_by_song=vit_nano_all,
        )
        unproj_93a_intact, bundle_93a_intact, edits_93a_intact = _run_sequence_selector_arm(
            data,
            unproj_921,
            model_id="phase93a_intact_loao13_viterbi_sequence_selector_v1",
            enabled_families=DEFAULT_INTACT_FAMILIES,
            allow_endpoint_recombination=False,
            viterbi_base_by_song=vit_base_921,
            viterbi_nano_by_song=vit_nano_all,
        )
        unproj_93ab, bundle_93ab, edits_93ab = _run_sequence_selector_arm(
            data,
            unproj_921,
            model_id="phase93ab_loao13_viterbi_sequence_selector_v1",
            enabled_families=DEFAULT_INTACT_FAMILIES,
            allow_endpoint_recombination=True,
            viterbi_base_by_song=vit_base_921,
            viterbi_nano_by_song=vit_nano_all,
        )
        unproj_93_direct, bundle_93_direct, edits_93_direct = _run_sequence_selector_arm(
            data,
            unproj_72_plus_82b,
            model_id="phase93_direct_loao13_viterbi_sequence_selector_v1",
            enabled_families=DEFAULT_INTACT_FAMILIES,
            allow_endpoint_recombination=True,
            viterbi_base_by_song=vit_base_72,
            viterbi_nano_by_song=vit_nano_all,
        )

        if pre_frozen_bundle is not None:
            frozen_b93, frozen_sha93 = pre_frozen_bundle
        elif PHASE93_FROZEN_PATH.exists():
            frozen_b93, frozen_sha93 = FrozenSequenceSelectorBundle.load(
                PHASE93_FROZEN_PATH, verify_code_sha=True
            )
        else:
            frozen_b93 = bundle_93a_nano
            frozen_sha93 = sha256_canonical_json(bundle_93a_nano.to_payload_dict())
        assert frozen_b93.jamendolyrics_used_in_training is False

        def _proj_map(src_map: dict[str, Any]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for sname, m in sorted(all_meta.items()):
                sp = m["slug_proj"]
                out[sname] = (
                    project_freeze_lines_for_scoring(sp, src_map[sname]) if sp else src_map[sname]
                )
            return out

        p621 = _proj_map(data["unproj_621a"])
        p72 = _proj_map(data["unproj_72ab"])
        p82 = _proj_map(data["unproj_82ab"])
        p921 = _proj_map(unproj_921)
        p93a_nano = _proj_map(unproj_93a_nano)
        p93a_intact = _proj_map(unproj_93a_intact)
        p93ab = _proj_map(unproj_93ab)
        p93_direct = _proj_map(unproj_93_direct)

        # Recompute Phase 9.3C recovered SingingCTCTrellis candidates for 4-Ceiling diagnostic
        vit93c_proj: dict[str, Any] = {}
        for sname, m in sorted(all_meta.items()):
            sp = m["slug_proj"]
            v_lns = generate_singing_ctc_viterbi_song(data["unproj_72ab"][sname], m["prof"])
            vit93c_proj[sname] = project_freeze_lines_for_scoring(sp, v_lns) if sp else v_lns

        all_protocol_specs: list[Any] = []

        def _score_cohort(name: str, song_keys: list[str], protocol_kind: str) -> dict[str, Any]:
            clips = {k: all_meta[k]["clip"] for k in song_keys}
            c621 = {k: p621[k] for k in song_keys}
            c72 = {k: p72[k] for k in song_keys}
            r82 = {k: p82[k] for k in song_keys}
            l921 = {k: p921[k] for k in song_keys}
            l93n = {k: p93a_nano[k] for k in song_keys}
            l93i = {k: p93a_intact[k] for k in song_keys}
            l93ab = {k: p93ab[k] for k in song_keys}
            l93d = {k: p93_direct[k] for k in song_keys}

            fps = {k: data["input_fps_all"][k] for k in song_keys}
            spec_ctrl = build_loao_protocol_spec(
                f"{name}_p621a",
                c621,
                clips,
                fps,
                protocol_kind=protocol_kind,  # type: ignore[arg-type]
            )
            for lbl, arm_p in [
                ("72ab", c72),
                ("82ab", r82),
                ("921", l921),
                ("93a_nano", l93n),
                ("93a_intact", l93i),
                ("93ab", l93ab),
                ("93_direct", l93d),
            ]:
                sp_p = build_loao_protocol_spec(
                    f"{name}_{lbl}",
                    arm_p,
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
            diag_93 = compute_four_ceiling_diagnostic(
                l93n,
                {
                    k: {
                        **data["cand_arms_after_91a"][k],
                        "singing_viterbi_93c": vit93c_proj[k],
                        "phase921_refiner": l921[k],
                        "phase93a_nano_viterbi": l93n[k],
                        "phase93ab_viterbi": l93ab[k],
                    }
                    for k in song_keys
                },
                clips,
                asr_cues_by_song=cues_sub,
            )

            sc_621 = score_authoritative_alignment_corpus(c621, clips)
            return {
                "song_count": len(song_keys),
                "matched_words": int(sc_621["matched_words"]),
                "phase621a_control": sc_621,
                "phase72ab_vs_621a": score_authoritative_alignment_corpus(
                    c72, clips, control_preds_by_song=c621
                ),
                "phase82ab_rules_vs_72ab": score_authoritative_alignment_corpus(
                    r82, clips, control_preds_by_song=c72
                ),
                "phase921_refiner_vs_72ab": score_authoritative_alignment_corpus(
                    l921, clips, control_preds_by_song=c72
                ),
                "phase93a_nano_vs_72ab": score_authoritative_alignment_corpus(
                    l93n, clips, control_preds_by_song=c72
                ),
                "phase93a_intact_vs_72ab": score_authoritative_alignment_corpus(
                    l93i, clips, control_preds_by_song=c72
                ),
                "phase93ab_recombined_vs_72ab": score_authoritative_alignment_corpus(
                    l93ab, clips, control_preds_by_song=c72
                ),
                "phase93_direct_vs_72ab": score_authoritative_alignment_corpus(
                    l93d, clips, control_preds_by_song=c72
                ),
                "phase921_vs_921": score_authoritative_alignment_corpus(
                    l921, clips, control_preds_by_song=l921
                ),
                "phase93a_nano_vs_921": score_authoritative_alignment_corpus(
                    l93n, clips, control_preds_by_song=l921
                ),
                "phase93a_intact_vs_921": score_authoritative_alignment_corpus(
                    l93i, clips, control_preds_by_song=l921
                ),
                "phase93ab_recombined_vs_921": score_authoritative_alignment_corpus(
                    l93ab, clips, control_preds_by_song=l921
                ),
                "phase93_direct_vs_921": score_authoritative_alignment_corpus(
                    l93d, clips, control_preds_by_song=l921
                ),
                "phase921_vs_82ab": score_authoritative_alignment_corpus(
                    l921, clips, control_preds_by_song=r82
                ),
                "phase93a_nano_vs_82ab": score_authoritative_alignment_corpus(
                    l93n, clips, control_preds_by_song=r82
                ),
                "phase93a_intact_vs_82ab": score_authoritative_alignment_corpus(
                    l93i, clips, control_preds_by_song=r82
                ),
                "phase93ab_recombined_vs_82ab": score_authoritative_alignment_corpus(
                    l93ab, clips, control_preds_by_song=r82
                ),
                "phase93_direct_vs_82ab": score_authoritative_alignment_corpus(
                    l93d, clips, control_preds_by_song=r82
                ),
                "four_ceiling_after_93": diag_93,
            }

        cohorts = {
            "internal_17_loao13": _score_cohort("internal_17", int17_keys, "loao_artist_held_out"),
            "external_jamendo_20_zeroshot": _score_cohort(
                "jamendo_20", jam20_keys, "external_held_out"
            ),
            "all_37_pooled": _score_cohort("all_37", all37_keys, "external_held_out"),
        }
        gen_diag = compare_internal_vs_external_generalization(
            cohorts["internal_17_loao13"]["four_ceiling_after_93"],
            cohorts["external_jamendo_20_zeroshot"]["four_ceiling_after_93"],
        )

    elapsed_s = round(time.perf_counter() - t0, 3)
    ctel = p_cache.telemetry_dict()
    code_sha93 = compute_sequence_selector_code_sha256()

    manifest = build_immutable_experiment_manifest(
        experiment_id="phase93_viterbi_sequence_selector_v1",
        hypothesis=(
            "Phase 9.2.1 contract hardening + Phase 9.3C per-word SingingCTCTrellis recovery + "
            "Phase 9.3A/9.3B global per-lane Viterbi sequence selection with base-protection "
            "shields and sequence-level inner-LOAO risk calibration improves whole-song timing "
            "and reduces human correction flags without introducing severe boundary errors."
        ),
        active_promoted_bundle_path=PHASE591_FROZEN_PATH,
        evaluated_bundle_paths=[PHASE54_FROZEN_PATH, PHASE591_FROZEN_PATH],
        protocol_specs=all_protocol_specs,
        audio_fingerprints_by_song=data["audio_fps_by_song"],
        cache_telemetry=ctel,
        benchmark_wall_clock_s=elapsed_s,
        outcome_decision="challenger_evaluated_for_prospective_batch_21_25_retain_621a_default",
        summary_metrics={
            "internal17_loao13_phase93a_nano_vs_921": cohorts["internal_17_loao13"][
                "phase93a_nano_vs_921"
            ],
            "jamendo20_zeroshot_phase93a_nano_vs_921": cohorts["external_jamendo_20_zeroshot"][
                "phase93a_nano_vs_921"
            ],
            "all37_phase93a_nano_vs_921": cohorts["all_37_pooled"]["phase93a_nano_vs_921"],
            "all37_phase93a_nano_vs_82ab": cohorts["all_37_pooled"]["phase93a_nano_vs_82ab"],
        },
    )

    ledger = {
        "schema_version": 1,
        "phase": "9.3",
        "git_commit": _git_head_short(),
        "elapsed_wall_s": elapsed_s,
        "sequence_selector_code_sha256": code_sha93,
        "frozen_phase93_bundle": {
            "path": "evals/models/phase93_sequence_selector_frozen.json",
            "bundle_sha256": frozen_sha93,
            "model_id": frozen_b93.model_id,
            "jamendolyrics_used_in_training": frozen_b93.jamendolyrics_used_in_training,
            "enabled_families": list(frozen_b93.enabled_families),
            "allow_endpoint_recombination": frozen_b93.allow_endpoint_recombination,
            "edge_scale": frozen_b93.edge_scale,
            "coherence_bonus": frozen_b93.coherence_bonus,
            "node_hyperparameters": {
                "risk_beta": frozen_b93.node_model.risk_beta,
                "utility_tau": frozen_b93.node_model.utility_tau,
                "max_risk_cap": frozen_b93.node_model.max_risk_cap,
                "l2_reg": frozen_b93.node_model.l2_reg,
            },
            "oof_cv_summary": frozen_b93.oof_cv_summary,
        },
        "ablation_bundle_hyperparameters": {
            "93a_nano": {
                "risk_beta": bundle_93a_nano.node_model.risk_beta,
                "utility_tau": bundle_93a_nano.node_model.utility_tau,
                "max_risk_cap": bundle_93a_nano.node_model.max_risk_cap,
                "edge_scale": bundle_93a_nano.edge_scale,
                "selected_edits_count": len(edits_93a_nano),
            },
            "93a_intact": {
                "risk_beta": bundle_93a_intact.node_model.risk_beta,
                "utility_tau": bundle_93a_intact.node_model.utility_tau,
                "max_risk_cap": bundle_93a_intact.node_model.max_risk_cap,
                "edge_scale": bundle_93a_intact.edge_scale,
                "selected_edits_count": len(edits_93a_intact),
            },
            "93ab_recombined": {
                "risk_beta": bundle_93ab.node_model.risk_beta,
                "utility_tau": bundle_93ab.node_model.utility_tau,
                "max_risk_cap": bundle_93ab.node_model.max_risk_cap,
                "edge_scale": bundle_93ab.edge_scale,
                "selected_edits_count": len(edits_93ab),
            },
            "93_direct": {
                "risk_beta": bundle_93_direct.node_model.risk_beta,
                "utility_tau": bundle_93_direct.node_model.utility_tau,
                "max_risk_cap": bundle_93_direct.node_model.max_risk_cap,
                "edge_scale": bundle_93_direct.edge_scale,
                "selected_edits_count": len(edits_93_direct),
            },
        },
        "cohorts": cohorts,
        "generalization_diagnostic": gen_diag,
        "selected_edits_93a_nano": edits_93a_nano,
        "selected_edits_93ab": edits_93ab,
    }

    if write_outputs:
        write_immutable_experiment_manifest(manifest, MANIFEST_PATH, allow_overwrite=False)
        _write_text_exclusive(LEDGER_PATH, json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")
        _write_text_exclusive(README_PATH, render_phase93_markdown(ledger) + "\n")

    return ledger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--freeze-bundle",
        action="store_true",
        help="Train & freeze evals/models/phase93_sequence_selector_frozen.json (in-memory only if --dry-run).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run read-only benchmark in memory and print markdown summary without writing any files.",
    )
    args = ap.parse_args()
    ledger = run_benchmark(freeze_bundle=bool(args.freeze_bundle), write_outputs=not args.dry_run)
    print(render_phase93_markdown(ledger))
    print(
        "\n[Hyperparameters & Edits]",
        json.dumps(ledger["ablation_bundle_hyperparameters"], indent=2),
    )
    c1 = ledger["cohorts"]["all_37_pooled"]["four_ceiling_after_93"][
        "ceiling_1_candidate_generation_oracle"
    ]
    print(
        "\n[Legal Two-Lane DP Ceiling After 9.3C]",
        json.dumps(
            {
                "legal_intact_dp_zero_edit_hits": c1.get("legal_intact_dp_zero_edit_hits"),
                "legal_recombined_dp_zero_edit_hits": c1.get("legal_recombined_dp_zero_edit_hits"),
                "legal_full_coverage_zero_edit_songs": c1.get(
                    "legal_full_coverage_zero_edit_songs"
                ),
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
