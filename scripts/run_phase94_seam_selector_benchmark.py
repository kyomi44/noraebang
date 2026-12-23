#!/usr/bin/env python3
"""Phase 9.4 — Authoritative 37-Song Singing-Seam & Consonant-Bloom Viterbi Selector Benchmark.

Evaluates `Phase 9.4` (`9.4A-seam-intact` and `9.4B-seam-pruned980`) strictly on songs it was NOT
tuned on:
- **Internal-17 (`3,180` matched / `3,396` ref words across `13` distinct artist folds):**
  Evaluated strictly **out-of-fold under Leave-One-Artist-Out (`LOAO-13`)** so neither Stage-1
  `9.2.1` weights, Stage-2 `9.4` scalers/weights, nor inner-LOAO Viterbi thresholds ever see any
  song by the evaluated artist.
- **External Jamendo-20 (`5,693` matched words across `20` unseen external artists):**
  Evaluated **100% zero-shot** using the bundle fitted exclusively on Internal-17
  (`jamendolyrics_used_in_training == False`).
- **Zero `Give Way` Exposure & `ReadOnlyBenchmarkGuard`:**
  `ear - Give Way` is not in Internal-17 or Jamendo-20, and all historical frozen bundles and
  `#18-#20` blind freezes remain 100% byte-for-byte untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKTREE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "src"))
if str(WORKTREE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))

PHASE94_FROZEN_PATH = (
    WORKTREE_ROOT / "evals" / "models" / "phase94_seam_sequence_selector_frozen.json"
)
OUT_DIR = WORKTREE_ROOT / "evals" / "runs" / "phase94_seam_sequence_selector"
LEDGER_PATH = OUT_DIR / "phase94_ledger.json"
README_PATH = OUT_DIR / "README.md"


def _run_phase94_arm(
    data: dict[str, Any],
    base_unproj_by_song: dict[str, Any],
    *,
    model_id: str,
    prune_end_only_truncs: bool,
    max_corroborated_shift_s: float,
    viterbi_base_by_song: dict[str, Any] | None = None,
    viterbi_nano_by_song: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    t_arm = time.perf_counter()
    print(f"[phase94] running arm {model_id} ...", flush=True)
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

    from deepcuts.research_harness import (
        canonical_artist_fold,
        score_authoritative_alignment_corpus,
    )
    from deepcuts.seam_sequence_selector import (
        FrozenSeamSequenceSelectorBundle,
        compute_seam_sequence_selector_code_sha256,
        fit_seam_sequence_selector_model,
        prepare_seam_sequence_training_song,
        run_canonical_phase94_seam_sequence_selection,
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
        ps = prepare_seam_sequence_training_song(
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
            enabled_families=("full_nano", "win_nano"),
            prune_end_only_truncs=prune_end_only_truncs,
            max_corroborated_shift_s=max_corroborated_shift_s,
            precomputed_viterbi_base=(
                viterbi_base_by_song[sname] if viterbi_base_by_song is not None else None
            ),
            precomputed_viterbi_nano=(
                viterbi_nano_by_song[sname] if viterbi_nano_by_song is not None else None
            ),
        )
        prepped_17.append(ps)
        prepped_by_song[sname] = ps

    code_sha = compute_seam_sequence_selector_code_sha256()
    unproj_out: dict[str, Any] = {}
    edits_log: list[dict[str, Any]] = []

    for held_artist in artists_13:
        tr_songs = [ps for ps in prepped_17 if ps.artist_fold != held_artist]
        fold_head, fold_edge = fit_seam_sequence_selector_model(tr_songs, l2_reg=18.0)
        fold_bundle = FrozenSeamSequenceSelectorBundle(
            schema_version=1,
            model_id=model_id,
            seam_selector_code_sha256=code_sha,
            trained_song_count=len(tr_songs),
            trained_artist_fold_count=len(artists_13) - 1,
            trained_artists=tuple(sorted({ps.artist_fold for ps in tr_songs})),
            jamendolyrics_used_in_training=False,
            enabled_families=("full_nano", "win_nano"),
            prune_end_only_truncs=prune_end_only_truncs,
            max_corroborated_shift_s=max_corroborated_shift_s,
            close_legato_prev_hold=True,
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
            res = run_canonical_phase94_seam_sequence_selection(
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

    full_head, full_edge = fit_seam_sequence_selector_model(prepped_17, l2_reg=18.0)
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

    full_bundle = FrozenSeamSequenceSelectorBundle(
        schema_version=1,
        model_id=model_id,
        seam_selector_code_sha256=code_sha,
        trained_song_count=len(int17_keys),
        trained_artist_fold_count=len(artists_13),
        trained_artists=tuple(artists_13),
        jamendolyrics_used_in_training=False,
        enabled_families=("full_nano", "win_nano"),
        prune_end_only_truncs=prune_end_only_truncs,
        max_corroborated_shift_s=max_corroborated_shift_s,
        close_legato_prev_hold=True,
        apply_post_82b_releases=False,
        edge_scale=full_edge,
        coherence_bonus=0.04 if full_edge > 0.0 else 0.0,
        node_model=full_head,
        oof_cv_summary={
            "protocol": "loao_13fold_internal_17_seam_viterbi",
            "matched_words": sc_oof_17["matched_words"],
            "onsets_100ms_hits": sc_oof_17["onsets_100ms_hits"],
            "onsets_gained_vs_921": sc_oof_17["onsets_gained"],
            "onsets_lost_vs_921": sc_oof_17["onsets_lost"],
            "releases_100ms_hits": sc_oof_17["releases_100ms_hits"],
            "total_words_requiring_correction": sc_oof_17["total_words_requiring_correction"],
            "correction_words_removed_vs_921": sc_oof_17["correction_words_removed"],
            "correction_words_created_vs_921": sc_oof_17["correction_words_created"],
            "severe_onsets_created": sc_oof_17["severe_onsets_created"],
            "severe_releases_created": sc_oof_17["severe_releases_created"],
        },
    )

    for sname in jam20_keys:
        m = all_meta[sname]
        res_j = run_canonical_phase94_seam_sequence_selection(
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
        f"[phase94] finished {model_id} in {time.perf_counter() - t_arm:.1f}s "
        f"(edits={len(edits_log)}, beta={full_head.risk_beta}, tau={full_head.utility_tau}, "
        f"cap={full_head.max_risk_cap}, edge={full_edge})",
        flush=True,
    )
    return (unproj_out, full_bundle, edits_log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-bundle", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import run_phase91_learned_refiner_benchmark as p91
    import run_phase93_sequence_selector_benchmark as p93
    from evaluate_phase621_prospective_batch import project_freeze_lines_for_scoring

    from deepcuts.research_harness import (
        ContentAddressedProfileCache,
        ReadOnlyBenchmarkGuard,
        score_authoritative_alignment_corpus,
    )

    p_cache = ContentAddressedProfileCache(enabled=True)
    with ReadOnlyBenchmarkGuard(WORKTREE_ROOT):
        data = p91._load_corpus_and_baselines(p_cache)
        all_meta = data["all_meta"]
        int17_keys = sorted(
            {**data["int11"], **data["sealed_12_14"], **data["sealed_15_17"]}.keys()
        )
        jam20_keys = sorted(data["jam20"].keys())
        all37_keys = sorted(int17_keys + jam20_keys)

        unproj_921, _ = p93._compute_phase921_oof_and_zeroshot(data)

        from deepcuts.intra_phrase_fusion import _lines_have_valid_matching_words
        from deepcuts.phrase_repair import (
            extract_unambiguous_asr_cues_for_lines,
            sanitize_free_transcript_chunks,
            validate_free_transcript_health,
        )
        from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

        vit_921_base: dict[str, Any] = {}
        vit_921_nano: dict[str, Any] = {}
        for sname in all37_keys:
            m = all_meta[sname]
            b_lns = unproj_921[sname]
            dur = float(m["prof"].duration)
            raw_c = list((m["asr_doc"] or {}).get("chunks") or [])
            ok_c, _ = validate_free_transcript_health(
                raw_c,
                alignment_error=(m["asr_doc"] or {}).get("alignment_error"),
                unaligned_words=(m["asr_doc"] or {}).get("unaligned_words"),
            )
            clean_c, _ = sanitize_free_transcript_chunks(raw_c) if ok_c else ([], 0)
            cues = (
                extract_unambiguous_asr_cues_for_lines(b_lns, clean_c)
                if clean_c
                else [[None] * len(ln.words) for ln in b_lns]
            )
            safe_n = [
                nln
                if _lines_have_valid_matching_words(bln, nln, dur)
                else bln.model_copy(deep=True)
                for bln, nln in zip(b_lns, m["full_nano"], strict=True)
            ]
            vit_921_base[sname] = generate_singing_ctc_viterbi_song(b_lns, m["prof"], asr_cues=cues)
            vit_921_nano[sname] = generate_singing_ctc_viterbi_song(
                safe_n, m["prof"], asr_cues=cues
            )

        unproj_93a_nano, _, _ = p93._run_sequence_selector_arm(
            data,
            unproj_921,
            model_id="phase93a_nano_control",
            enabled_families=("full_nano", "win_nano"),
            allow_endpoint_recombination=False,
            viterbi_base_by_song=vit_921_base,
            viterbi_nano_by_song=vit_921_nano,
        )
        unproj_94a, bundle_94a, edits_94a = _run_phase94_arm(
            data,
            unproj_921,
            model_id="phase94a_seam_intact_v1",
            prune_end_only_truncs=False,
            max_corroborated_shift_s=1.45,
            viterbi_base_by_song=vit_921_base,
            viterbi_nano_by_song=vit_921_nano,
        )
        unproj_94b, bundle_94b, edits_94b = _run_phase94_arm(
            data,
            unproj_921,
            model_id="phase94b_seam_pruned980_v1",
            prune_end_only_truncs=True,
            max_corroborated_shift_s=0.98,
            viterbi_base_by_song=vit_921_base,
            viterbi_nano_by_song=vit_921_nano,
        )

        def _score_cohort(
            keys: list[str], pred_map: dict[str, Any], ctrl_map: dict[str, Any]
        ) -> dict[str, Any]:
            p_proj = {
                k: (
                    project_freeze_lines_for_scoring(all_meta[k]["slug_proj"], pred_map[k])
                    if all_meta[k]["slug_proj"]
                    else pred_map[k]
                )
                for k in keys
            }
            c_proj = {
                k: (
                    project_freeze_lines_for_scoring(all_meta[k]["slug_proj"], ctrl_map[k])
                    if all_meta[k]["slug_proj"]
                    else ctrl_map[k]
                )
                for k in keys
            }
            return score_authoritative_alignment_corpus(
                p_proj,
                {k: all_meta[k]["clip"] for k in keys},
                control_preds_by_song=c_proj,
            )

        arms = {
            "phase621a_control": data["unproj_621a"],
            "phase921_refiner": unproj_921,
            "phase93a_nano": unproj_93a_nano,
            "phase94a_seam_intact": unproj_94a,
            "phase94b_seam_pruned980": unproj_94b,
        }
        summary: dict[str, Any] = {
            "internal_17_loao13": {},
            "jamendo_20_zeroshot": {},
            "all_37_pooled": {},
        }
        for arm_k, pred_m in arms.items():
            summary["internal_17_loao13"][arm_k] = _score_cohort(
                int17_keys, pred_m, data["unproj_621a"]
            )
            summary["jamendo_20_zeroshot"][arm_k] = _score_cohort(
                jam20_keys, pred_m, data["unproj_621a"]
            )
            summary["all_37_pooled"][arm_k] = _score_cohort(all37_keys, pred_m, data["unproj_621a"])
            # Also store direct delta vs 8.2A+B for severe regression verification
            sc_vs_82 = _score_cohort(all37_keys, pred_m, data["unproj_82ab"])
            summary["all_37_pooled"][f"{arm_k}_vs_82ab_new_severe"] = {
                "severe_onsets_created": sc_vs_82["severe_onsets_created"],
                "severe_releases_created": sc_vs_82["severe_releases_created"],
            }

    for arm_k in arms:
        s17 = summary["internal_17_loao13"][arm_k]
        s20 = summary["jamendo_20_zeroshot"][arm_k]
        s37 = summary["all_37_pooled"][arm_k]
        sv82 = summary["all_37_pooled"][f"{arm_k}_vs_82ab_new_severe"]
        print(
            f"{arm_k:24s} | Int17 on={s17['onsets_100ms_hits']} end={s17['releases_100ms_hits']} corr={s17['total_words_requiring_correction']} "
            f"| Jam20 on={s20['onsets_100ms_hits']} end={s20['releases_100ms_hits']} corr={s20['total_words_requiring_correction']} "
            f"| All37 on={s37['onsets_100ms_hits']} ({s37['onsets_100ms_pct']:.2f}%) end={s37['releases_100ms_hits']} "
            f"both={s37['both_100ms_hits']} corr={s37['total_words_requiring_correction']} "
            f"intv={s37['total_intervention_clusters_requiring_correction']} sev={s37['catastrophic_words_gt_1s']} "
            f"newSevVs82={sv82['severe_onsets_created']}+{sv82['severe_releases_created']}",
            flush=True,
        )

    # Select winner strictly by Internal-17 LOAO-13 OOF correction count (tie-broken by OOF @100ms starts),
    # never touching Jamendo-20 for model selection!
    s17_a = summary["internal_17_loao13"]["phase94a_seam_intact"]
    s17_b = summary["internal_17_loao13"]["phase94b_seam_pruned980"]
    if (s17_b["total_words_requiring_correction"], -s17_b["onsets_100ms_hits"]) < (
        s17_a["total_words_requiring_correction"],
        -s17_a["onsets_100ms_hits"],
    ):
        chosen_bundle, chosen_arm, chosen_edits = bundle_94b, "phase94b_seam_pruned980", edits_94b
    else:
        chosen_bundle, chosen_arm, chosen_edits = bundle_94a, "phase94a_seam_intact", edits_94a

    if not args.dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        bundle_sha = None
        if args.freeze_bundle:
            bundle_sha = chosen_bundle.save(PHASE94_FROZEN_PATH)
            print(
                f"[phase94] Frozen {chosen_arm} bundle -> {PHASE94_FROZEN_PATH} (sha256={bundle_sha[:16]}...)",
                flush=True,
            )
        ledger = {
            "chosen_oof_arm": chosen_arm,
            "frozen_bundle_sha256": bundle_sha,
            "jamendolyrics_used_in_training": False,
            "give_way_used_in_training_or_tuning": False,
            "summary": summary,
            "chosen_edits_count": len(chosen_edits),
            "chosen_edits": chosen_edits,
        }
        LEDGER_PATH.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

        md_lines = [
            "# Phase 9.4 — Singing-Seam & Consonant-Bloom Per-Lane Viterbi Sequence Selector",
            "",
            f"- **Predetermined LOAO-13 OOF Winner:** `{chosen_arm}` (`sha256={(bundle_sha or 'dry-run')[:16]}...`)",
            "- **External JamendoLyrics Used in Training/Selection:** `False`",
            "- **`ear - Give Way` Used in Training/Selection:** `False`",
            "",
            "## Authoritative 37-Song Benchmark (`8,873` Matched Words)",
            "",
            "| Arm | Int-17 OOF Starts | Int-17 OOF Corr. Words | Jam-20 ZS Starts | Jam-20 ZS Corr. Words | All-37 Starts | All-37 Ends | All-37 Corr. Words | Interventions | Severe (`>1s`) | New Severe vs `8.2` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for lbl, ak in [
            ("`Phase 6.2.1A` (Prod Control)", "phase621a_control"),
            ("`Phase 9.2.1` (Local Refiner)", "phase921_refiner"),
            ("`Phase 9.3A-nano` (Prev Best)", "phase93a_nano"),
            ("`Phase 9.4A` (Seam Intact)", "phase94a_seam_intact"),
            ("`Phase 9.4B` (Seam Pruned-980)", "phase94b_seam_pruned980"),
        ]:
            s17 = summary["internal_17_loao13"][ak]
            s20 = summary["jamendo_20_zeroshot"][ak]
            s37 = summary["all_37_pooled"][ak]
            sv = summary["all_37_pooled"][f"{ak}_vs_82ab_new_severe"]
            md_lines.append(
                f"| {lbl} | `{s17['onsets_100ms_hits']}` | `{s17['total_words_requiring_correction']}` "
                f"| `{s20['onsets_100ms_hits']}` | `{s20['total_words_requiring_correction']}` "
                f"| `{s37['onsets_100ms_hits']}` (`{s37['onsets_100ms_pct']:.2f}%`) "
                f"| `{s37['releases_100ms_hits']}` (`{s37['releases_100ms_pct']:.2f}%`) "
                f"| `{s37['total_words_requiring_correction']}` "
                f"| `{s37['total_intervention_clusters_requiring_correction']}` "
                f"| `{s37['catastrophic_words_gt_1s']}` "
                f"| `+{sv['severe_onsets_created']} / +{sv['severe_releases_created']}` |"
            )
        README_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
