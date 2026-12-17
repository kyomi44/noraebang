#!/usr/bin/env python3
"""Prospective Unseen-Artist Pre-Inspection Blind Freeze Runner (Phase 5.7 + Phase 5.8 Dual-Lane).

Executes and cryptographically seals ALL 20 prospective evaluation arms (LRC-Available + Anchor-Free,
including Phase 5.8 Dual-Lane stem-separated arms) on a fresh unseen artist recording BEFORE any
human or agent inspects generated word timestamps:
- `cold`, `anchored`, `phase54_baseline`, `cohere_nano_10ms_raw`
- `p1b_audio_parity`, `full_p2`, `selective_p2`, `p1b_plus_p3`, `full_p2_plus_p3`, `selective_p2_plus_p3`
- `p1b_plus_p3_plus_p58_dual_lane`, `selective_p2_plus_p3_plus_p58_dual_lane`
- `anchor_free_phase54_baseline`, `anchor_free_p1b`, `anchor_free_full_p2`, `anchor_free_selective_p2`,
  `anchor_free_p1b_plus_p3`, `anchor_free_selective_p2_plus_p3`,
  `anchor_free_p1b_plus_p3_plus_p58_dual_lane`, `anchor_free_selective_p2_plus_p3_plus_p58_dual_lane`

Prints ONLY aggregate counts and cryptographic SHA-256 digests to stdout (zero timestamps printed!).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _git_head_full() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _lines_dump(lines: list) -> list[dict[str, object]]:
    return [ln.model_dump(exclude_none=True) for ln in lines]


def freeze_unseen_song(song_root: Path, out_freeze_path: Path) -> dict[str, object]:
    from run_phase56_phrase_repair_and_windowed_nano import CoherePhase56Worker, app

    from deepcuts.acoustic_signals import (
        compute_song_stem_sha256s,
        extract_label_free_acoustic_profile,
        resolve_alignment_vocal_pcm_16k,
    )
    from deepcuts.candidates import generate_song_line_candidates
    from deepcuts.config import load_config
    from deepcuts.corrections import build_song_alignment_snapshot
    from deepcuts.dual_lane import apply_dual_lane_stem_alignment, count_dual_lane_overlaps
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.models import Alignment
    from deepcuts.phrase_repair import (
        apply_phase59_opening_and_phrase_repairs,
        apply_sustained_vowel_releases,
        apply_ungated_suppressed_vocal_rescues,
        assemble_windowed_nano_lines,
        build_label_free_disputed_island_windows,
        compute_cohere_cache_binding_key,
        compute_normalized_tokens_sha256,
        dict_lines_to_models,
        extract_ungated_vocals_profile,
        propose_sustained_vowel_release_candidates,
        propose_ungated_suppressed_vocal_rescues,
        reconcile_p1b_and_selective_p2,
        repair_connected_phrases_with_cohere,
        select_phase59_disagreement_windows,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        build_multi_candidate_song_graph,
        count_line_and_word_overlaps,
    )
    from deepcuts.stages.align import find_pure_backing_choir_spans, run_alignment
    from deepcuts.stages.align.islands import extract_vocal_features
    from deepcuts.stages.lyrics import load_lyrics_file
    from deepcuts.stages.render import export_studio_room_json, run_render
    from deepcuts.workspace import SongDir

    assert app is not None, "Modal is required to run prospective GPU blind freeze"

    song = SongDir(song_root)
    meta = song.load_meta()
    stems = song.load_stems()
    lyr_file = song.lyrics_file()
    assert lyr_file is not None, f"Missing lyrics file in {song_root}"
    lyr_src = song.lyrics_source() or f"file:{lyr_file.name}"
    lyrics = load_lyrics_file(lyr_file, lyr_src)

    # Ensure zero presentation roles leak into any timing objective
    for ln in lyrics.lines:
        ln.role = None
        for w in ln.words:
            w.role = None

    lyrics_bytes_sha256 = hashlib.sha256(lyr_file.read_bytes()).hexdigest()
    norm_tokens_sha256 = compute_normalized_tokens_sha256(lyrics.lines)
    stem_shas = compute_song_stem_sha256s(song.root)

    cfg = load_config()
    cfg.compute = "modal"
    cfg.render.video = False

    sel_path = REPO_ROOT / cfg.align.selector_model
    frozen_bundle, bundle_sha = FrozenSelectorBundle.load(sel_path, verify_code_sha=True)

    # 1) Run COLD and ANCHORED Qwen3-ForcedAligner-0.6B on Modal GPU
    cold_lyr = lyrics.model_copy(deep=True)
    for cln in cold_lyr.lines:
        cln.anchor = None
        cln.anchor_end = None
    has_mach_anc = any(ln.anchor is not None for ln in lyrics.lines)

    print(f"[1/4] Running COLD Qwen3 alignment on Modal for {song.name!r}...", flush=True)
    cold_aln = run_alignment(
        meta.model_copy(deep=True),
        cold_lyr,
        stems.model_copy(deep=True),
        cfg,
    )
    if has_mach_anc:
        print(f"[1/4] Running ANCHORED Qwen3 alignment on Modal for {song.name!r}...", flush=True)
        anc_aln = run_alignment(
            meta.model_copy(deep=True),
            lyrics.model_copy(deep=True),
            stems.model_copy(deep=True),
            cfg,
        )
    else:
        anc_aln = cold_aln.model_copy(deep=True)

    # 2) Extract 20ms SwiftF0 + Wav2Vec2 CTC Profiles & Run Frozen Phase 5.4 Selector (LRC + Anchor-Free)
    print(
        "[2/4] Extracting 20ms SwiftF0 + CTC acoustic profiles & running Phase 5.4 frozen selector...",
        flush=True,
    )
    prof = extract_label_free_acoustic_profile(
        song.root, stem_name=cold_aln.stem, use_f0=True, use_ctc_posteriors=True
    )
    assert (
        prof is not None
        and prof.f0_source == "swift_f0"
        and prof.ctc_char_log_posteriors is not None
    )
    has_sep_stems = bool(
        stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists()
    )
    is_lead_gutted = True
    lead_prof = None
    back_prof = None
    if has_sep_stems:
        lf = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)  # type: ignore[arg-type]
        bf = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)  # type: ignore[arg-type]
        is_lead_gutted = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
        lead_prof = extract_label_free_acoustic_profile(
            song.root, stem_name="lead.wav", use_f0=True, use_ctc_posteriors=False
        )
        back_prof = extract_label_free_acoustic_profile(
            song.root, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=True
        )

    pools = generate_song_line_candidates(
        cold_aln.lines,
        anc_aln.lines,
        prof,
        backing_profile=back_prof,
        has_machine_anchors=has_mach_anc,
        **frozen_bundle.generator_config,
    )
    m_graph = build_multi_candidate_song_graph(
        song.name, pools, prof, has_machine_anchors=has_mach_anc
    )
    sel_res = frozen_bundle.selector.predict(m_graph, prof)
    assert sel_res.overlaps == 0
    base_54_lines = sel_res.selected_lines

    # Anchor-Free Phase 5.4 Selector Baseline (`cold` only, `has_machine_anchors=False`)
    af_dup = [ln.model_copy(deep=True) for ln in cold_aln.lines]
    af_pools = generate_song_line_candidates(
        cold_aln.lines,
        af_dup,
        prof,
        backing_profile=back_prof,
        has_machine_anchors=False,
        **frozen_bundle.generator_config,
    )
    af_graph = build_multi_candidate_song_graph(
        song.name, af_pools, prof, has_machine_anchors=False
    )
    af_sel_res = frozen_bundle.selector.predict(af_graph, prof)
    assert af_sel_res.overlaps == 0
    af_base_54_lines = af_sel_res.selected_lines

    # 3) Resolve Exact `run_alignment` 16kHz Mono PCM & Run Cohere Nano Full-Song + Disputed Windows on Modal L4
    samps, sr, wbytes, psha, rkind = resolve_alignment_vocal_pcm_16k(
        song.root, stem_name=cold_aln.stem
    )
    lines_toks = [[w.text for w in ln.words] for ln in base_54_lines]
    cohere_model_id = cfg.align.cohere_model_id
    full_bind_sha = compute_cohere_cache_binding_key(
        pcm_16k_sha256=psha,
        lines_or_tokens=lines_toks,
        model_id=cohere_model_id,
    )

    print(
        f"[3/4] Running Modal L4 Cohere Nano full-song + disputed windows (route={rkind}, pcm_sha={psha[:16]}...)...",
        flush=True,
    )
    with app.run():
        worker = CoherePhase56Worker()
        full_doc = dict(
            worker.run_full_songs.remote(
                [
                    {
                        "song_key": song.name,
                        "dataset": "prospective_blind_freeze",
                        "pcm_16k_sha256": psha,
                        "wav_16k_mono_bytes": wbytes,
                        "lines_tokens": lines_toks,
                    }
                ]
            )[0]
        )
        full_doc.pop("wav_16k_mono_bytes", None)
        full_doc["model_id"] = cohere_model_id
        full_doc["cache_binding_sha256"] = full_bind_sha

        full_nano_lines = dict_lines_to_models(
            full_doc["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
            "cohere_boundary_10ms",
        )
        asr_doc: dict[str, object] = full_doc["cohere_verbatim_asr_10ms"]  # type: ignore[assignment]

        cand_wins = build_label_free_disputed_island_windows(
            song.name,
            base_54_lines,
            full_nano_lines,
            asr_doc,
            prof,
            samps,
            sr,
            psha,
            model_id=cohere_model_id,
            max_single_chunk_s=34.5,
        )
        af_cand_wins = build_label_free_disputed_island_windows(
            f"{song.name}__anchor_free",
            af_base_54_lines,
            full_nano_lines,
            asr_doc,
            prof,
            samps,
            sr,
            psha,
            model_id=cohere_model_id,
            max_single_chunk_s=34.5,
        )
        all_win_results: list[dict[str, object]] = []
        if cand_wins:
            for w_spec, w_out in zip(
                cand_wins, worker.run_forced_windows.remote(cand_wins), strict=True
            ):
                enriched = dict(w_out)
                enriched.pop("wav_16k_mono_bytes", None)
                enriched["model_id"] = cohere_model_id
                enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                all_win_results.append(enriched)

        af_win_results: list[dict[str, object]] = []
        if af_cand_wins:
            for w_spec, w_out in zip(
                af_cand_wins, worker.run_forced_windows.remote(af_cand_wins), strict=True
            ):
                enriched = dict(w_out)
                enriched.pop("wav_16k_mono_bytes", None)
                enriched["model_id"] = cohere_model_id
                enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                af_win_results.append(enriched)

    # 4) Compute All 20 Prospective Arms (LRC-Available + Anchor-Free, Phase 5.7 + Phase 5.8 Dual-Lane)
    print("[4/4] Sealing all 20 prospective arms and verifying invariants...", flush=True)

    def _compute_regime_arms(base_lns: list, win_res: list[dict[str, object]]):
        merged_nano = assemble_windowed_nano_lines(full_nano_lines, win_res)
        fp2 = repair_connected_phrases_with_cohere(
            base_lns,
            merged_nano,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
        )
        fp2_rc, _ = propose_sustained_vowel_release_candidates(
            fp2.repaired_lines,
            fp2.chosen_sources,
            prof,
            asr_doc["chunks"],  # type: ignore[arg-type]
        )
        fp2_p3 = apply_sustained_vowel_releases(fp2.repaired_lines, fp2_rc)

        bno = reconcile_p1b_and_selective_p2(
            base_lns,
            full_nano_lines,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
            precomputed_window_results=win_res,
            profile=prof,
            mode="p1b_with_selective_p2",
            disagreement_review_ms=500.0,
            use_sustained_release_repair=False,
        )
        assert bno.selective_p2_result is not None
        bp1_rel = reconcile_p1b_and_selective_p2(
            base_lns,
            full_nano_lines,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
            precomputed_window_results=win_res,
            profile=prof,
            mode="p1b_with_selective_p2",
            disagreement_review_ms=500.0,
            use_sustained_release_repair=True,
        )
        bsp2_rel = reconcile_p1b_and_selective_p2(
            base_lns,
            full_nano_lines,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
            precomputed_window_results=win_res,
            profile=prof,
            mode="selective_p2",
            disagreement_review_ms=500.0,
            use_sustained_release_repair=True,
        )
        diffs = sum(
            1
            for fln, sln in zip(
                fp2.repaired_lines, bno.selective_p2_result.repaired_lines, strict=True
            )
            for fw, sw in zip(fln.words, sln.words, strict=True)
            if (fw.start, fw.end) != (sw.start, sw.end)
        )
        dl_p1b = apply_dual_lane_stem_alignment(
            bp1_rel.primary_lines, lead_prof, back_prof, is_lead_gutted=is_lead_gutted
        )
        dl_sp2 = apply_dual_lane_stem_alignment(
            bsp2_rel.primary_lines, lead_prof, back_prof, is_lead_gutted=is_lead_gutted
        )
        assert count_dual_lane_overlaps(dl_p1b.lines) == (0, 0)
        assert count_dual_lane_overlaps(dl_sp2.lines) == (0, 0)

        # Phase 5.9 arms on top of Phase 5.8 dual-lane (`5.9A` + `5.9D` + `5.9B/C`)
        rc_59a, _ = propose_sustained_vowel_release_candidates(
            dl_sp2.lines,
            ["base"] * len(dl_sp2.lines),
            prof,
            asr_doc["chunks"],  # type: ignore[arg-type]
            include_unswitched_lines=True,
        )
        lns_59ad = (
            apply_sustained_vowel_releases(dl_sp2.lines, rc_59a)
            if rc_59a
            else [x.model_copy(deep=True) for x in dl_sp2.lines]
        )
        if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
            lf_c = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
            bf_c = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
            c_spans = find_pure_backing_choir_spans(lf_c.levels_db, bf_c.levels_db, lf_c.frame_s)
            if c_spans:
                u_prof = extract_ungated_vocals_profile(song.root, use_f0=True)
                s_rescues = propose_ungated_suppressed_vocal_rescues(
                    lns_59ad, prof, u_prof, lf_c.levels_db, lf_c.frame_s, c_spans
                )
                if s_rescues:
                    lns_59ad = apply_ungated_suppressed_vocal_rescues(lns_59ad, s_rescues)

        sel_59_wins = select_phase59_disagreement_windows(win_res, lns_59ad, full_nano_lines)
        p59_prod = apply_phase59_opening_and_phrase_repairs(
            lns_59ad,
            full_nano_lines,
            sel_59_wins,
            profile=prof,
            phrase_mode="review_only",
            use_ctc_melisma_guard=True,
        )
        p59_auto = apply_phase59_opening_and_phrase_repairs(
            lns_59ad,
            full_nano_lines,
            sel_59_wins,
            profile=prof,
            phrase_mode="auto_guarded",
            use_ctc_melisma_guard=True,
        )
        assert count_dual_lane_overlaps(p59_prod.lines) == (0, 0)
        assert count_dual_lane_overlaps(p59_auto.lines) == (0, 0)
        return (fp2, fp2_p3, bno, bp1_rel, bsp2_rel, diffs, dl_p1b, dl_sp2, p59_prod, p59_auto)

    (
        fp2,
        fp2_p3,
        b_no_rel,
        b_p1b_rel,
        b_sel_p2_rel,
        sel_vs_full_diffs,
        dl_p1b,
        dl_sp2,
        p59_prod,
        p59_auto,
    ) = _compute_regime_arms(base_54_lines, all_win_results)
    (
        af_fp2,
        _af_fp2_p3,
        af_b_no_rel,
        af_b_p1b_rel,
        af_b_sel_p2_rel,
        af_sel_vs_full_diffs,
        af_dl_p1b,
        af_dl_sp2,
        af_p59_prod,
        af_p59_auto,
    ) = _compute_regime_arms(af_base_54_lines, af_win_results)

    for arm_nm, arm_lns in [
        ("cold", cold_aln.lines),
        ("anchored", anc_aln.lines),
        ("phase54_baseline", base_54_lines),
        ("p1b", b_no_rel.p1b_result.repaired_lines),
        ("full_p2", fp2.repaired_lines),
        ("selective_p2", b_no_rel.selective_p2_result.repaired_lines),  # type: ignore[union-attr]
        ("p1b_plus_p3", b_p1b_rel.primary_lines),
        ("full_p2_plus_p3", fp2_p3),
        ("selective_p2_plus_p3", b_sel_p2_rel.primary_lines),
        ("af_phase54", af_base_54_lines),
        ("af_p1b", af_b_no_rel.p1b_result.repaired_lines),
        ("af_full_p2", af_fp2.repaired_lines),
        ("af_selective_p2", af_b_no_rel.selective_p2_result.repaired_lines),  # type: ignore[union-attr]
        ("af_p1b_plus_p3", af_b_p1b_rel.primary_lines),
        ("af_selective_p2_plus_p3", af_b_sel_p2_rel.primary_lines),
    ]:
        ov = count_line_and_word_overlaps(arm_lns)
        assert ov == 0, f"1D arm {arm_nm} produced {ov} overlaps!"

    sel_id_set = set(b_no_rel.selected_window_ids)
    full_win_gpu_s = round(sum(float(w.get("elapsed_gpu_s", 0.0)) for w in all_win_results), 4)
    sel_win_gpu_s = round(
        sum(
            float(w.get("elapsed_gpu_s", 0.0))
            for w in all_win_results
            if str(w["window_id"]) in sel_id_set
        ),
        4,
    )

    freeze_core = {
        "schema_version": 2,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_head_full(),
        "song": song.name,
        "artist": meta.artist,
        "title": meta.title,
        "album": meta.album,
        "duration_s": round(float(meta.duration), 4),
        "lyrics_source": lyr_src,
        "lyrics_file_sha256": lyrics_bytes_sha256,
        "normalized_tokens_sha256": norm_tokens_sha256,
        "line_count": len(lyrics.lines),
        "word_count": sum(len(ln.words) for ln in lyrics.lines),
        "has_machine_anchors": has_mach_anc,
        "presentation_roles_supplied_to_timing": False,
        "pcm_routing": {
            "route_kind": rkind,
            "pcm_16k_sha256": psha,
            "is_lead_gutted": is_lead_gutted,
            "stem_sha256s": stem_shas,
        },
        "selector_provenance": {
            "bundle_path": cfg.align.selector_model,
            "bundle_sha256": bundle_sha,
            "selector_pipeline_code_sha256": frozen_bundle.selector_pipeline_code_sha256,
            "total_candidates": m_graph.total_candidates,
            "chosen_sources": list(sel_res.chosen_sources),
        },
        "cohere_compute_and_windowing": {
            "cohere_model_id": cohere_model_id,
            "full_song_gpu_elapsed_s": full_doc["elapsed_gpu_s"],
            "full_song_audio_chunks": full_doc["num_audio_chunks"],
            "full_p2_window_count": len(all_win_results),
            "full_p2_rerun_audio_s": b_no_rel.total_candidate_window_audio_s,
            "full_p2_gpu_elapsed_s": full_win_gpu_s,
            "selective_p2_window_count": len(b_no_rel.selected_window_ids),
            "selective_p2_window_ids": b_no_rel.selected_window_ids,
            "selective_p2_rerun_audio_s": b_no_rel.selected_window_audio_s,
            "selective_p2_gpu_elapsed_s": sel_win_gpu_s,
            "selective_vs_full_p2_timestamp_diffs": sel_vs_full_diffs,
            "p1b_supported_switched_indices": b_no_rel.p1b_result.supported_switched_indices,
            "p1b_bridge_switched_indices": b_no_rel.p1b_result.bridge_switched_indices,
            "p1b_abstained_for_asr_failure": b_no_rel.p1b_result.abstained_for_asr_failure,
            "disagreement_gt_500ms_line_indices": b_no_rel.disagreement_flagged_indices,
            "p3_release_extensions_on_p1b": len(b_p1b_rel.release_candidates),
            "p3_release_extensions_on_selective_p2": len(b_sel_p2_rel.release_candidates),
            "questionable_release_line_indices": b_p1b_rel.questionable_release_indices,
            "p58_dual_lane_abstained_reason": dl_p1b.abstained_reason,
            "p58_dual_lane_realigned_backing_lines": dl_p1b.realigned_backing_lines,
            "p58_dual_lane_extended_lead_hold_lines": dl_p1b.extended_lead_hold_lines,
        },
        "anchor_free_compute_and_windowing": {
            "full_p2_window_count": len(af_win_results),
            "full_p2_rerun_audio_s": af_b_no_rel.total_candidate_window_audio_s,
            "selective_p2_window_count": len(af_b_no_rel.selected_window_ids),
            "selective_p2_rerun_audio_s": af_b_no_rel.selected_window_audio_s,
            "selective_vs_full_p2_timestamp_diffs": af_sel_vs_full_diffs,
            "p1b_supported_switched_indices": af_b_no_rel.p1b_result.supported_switched_indices,
            "p1b_bridge_switched_indices": af_b_no_rel.p1b_result.bridge_switched_indices,
            "disagreement_gt_500ms_line_indices": af_b_no_rel.disagreement_flagged_indices,
            "p3_release_extensions_on_p1b": len(af_b_p1b_rel.release_candidates),
            "p58_dual_lane_realigned_backing_lines": af_dl_p1b.realigned_backing_lines,
            "p58_dual_lane_extended_lead_hold_lines": af_dl_p1b.extended_lead_hold_lines,
        },
        "cohere_raw_outputs": {
            "full_song": full_doc,
            "all_candidate_windows": all_win_results,
            "anchor_free_candidate_windows": af_win_results,
        },
        "frozen_arms": {
            "cold": _lines_dump(cold_aln.lines),
            "anchored": _lines_dump(anc_aln.lines),
            "phase54_baseline": _lines_dump(base_54_lines),
            "cohere_nano_10ms_raw": _lines_dump(full_nano_lines),
            "p1b_audio_parity": _lines_dump(b_no_rel.p1b_result.repaired_lines),
            "full_p2": _lines_dump(fp2.repaired_lines),
            "selective_p2": _lines_dump(b_no_rel.selective_p2_result.repaired_lines),  # type: ignore[union-attr]
            "p1b_plus_p3": _lines_dump(b_p1b_rel.primary_lines),
            "full_p2_plus_p3": _lines_dump(fp2_p3),
            "selective_p2_plus_p3": _lines_dump(b_sel_p2_rel.primary_lines),
            "p1b_plus_p3_plus_p58_dual_lane": _lines_dump(dl_p1b.lines),
            "selective_p2_plus_p3_plus_p58_dual_lane": _lines_dump(dl_sp2.lines),
            "p59_production_review_only": _lines_dump(p59_prod.lines),
            "p59_auto_guarded": _lines_dump(p59_auto.lines),
            "anchor_free_phase54_baseline": _lines_dump(af_base_54_lines),
            "anchor_free_p1b": _lines_dump(af_b_no_rel.p1b_result.repaired_lines),
            "anchor_free_full_p2": _lines_dump(af_fp2.repaired_lines),
            "anchor_free_selective_p2": _lines_dump(
                af_b_no_rel.selective_p2_result.repaired_lines  # type: ignore[union-attr]
            ),
            "anchor_free_p1b_plus_p3": _lines_dump(af_b_p1b_rel.primary_lines),
            "anchor_free_selective_p2_plus_p3": _lines_dump(af_b_sel_p2_rel.primary_lines),
            "anchor_free_p1b_plus_p3_plus_p58_dual_lane": _lines_dump(af_dl_p1b.lines),
            "anchor_free_selective_p2_plus_p3_plus_p58_dual_lane": _lines_dump(af_dl_sp2.lines),
            "anchor_free_p59_production_review_only": _lines_dump(af_p59_prod.lines),
            "anchor_free_p59_auto_guarded": _lines_dump(af_p59_auto.lines),
        },
    }
    canonical_bytes = json.dumps(
        freeze_core, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    freeze_sha = hashlib.sha256(canonical_bytes).hexdigest()
    freeze_doc = {"freeze_payload_sha256": freeze_sha, **freeze_core}

    out_freeze_path.parent.mkdir(parents=True, exist_ok=True)
    out_freeze_path.write_text(
        json.dumps(freeze_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    backup_aln = song.root / "alignment.pre_phase25_backup.json"
    if song.alignment_path.exists() and not backup_aln.exists():
        shutil.copy2(song.alignment_path, backup_aln)

    s1_idxs, _, _, _, _ = frozen_bundle.selector.evaluate_gate_masks_and_potentials(m_graph, prof)
    s1_srcs = [("anchored" if ci == 1 else "cold") if has_mach_anc else "cold" for ci in s1_idxs]
    snap = build_song_alignment_snapshot(
        song=song.name,
        artist=meta.artist,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines,
        selected_lines=base_54_lines,
        chosen_sources=list(sel_res.chosen_sources),
        candidate_pools=pools,
        has_machine_anchors=has_mach_anc,
        selector_bundle_sha256=bundle_sha,
        selector_pipeline_code_sha256=frozen_bundle.selector_pipeline_code_sha256,
        stage1_parent_sources=s1_srcs,
        stem_sha256s=stem_shas,
        baseline_note="Prospective Phase 5.8 blind freeze pre-review snapshot",
    )
    (song.root / "alignment.oneshot_snapshot.json").write_text(
        snap.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (song.root / "cohere_nano_cache.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": cohere_model_id,
                "pcm_16k_sha256": psha,
                "full_song": full_doc,
                "windows": all_win_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    dl_suffix = (
        "+dual_lane_v1"
        if (dl_p1b.realigned_backing_lines or dl_p1b.extended_lead_hold_lines)
        else ""
    )
    studio_draft_aln = Alignment(
        lines=dl_p1b.lines,
        aligner=f"{cold_aln.aligner}+two_stage_selector+cohere_phrase_repair_p1b_with_selective_p2{dl_suffix}",
        stem=cold_aln.stem,
        strategy="two_stage_k_selector",
        lrc_offset=anc_aln.lrc_offset,
        non_vocal_spans=anc_aln.non_vocal_spans or cold_aln.non_vocal_spans,
        compute_backend="modal",
    )
    song.save_alignment(studio_draft_aln)
    run_render(song, stems, cfg)
    room_json = export_studio_room_json(song, cfg)
    (song.out_dir / "studio_room.json").write_text(
        json.dumps(room_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    cw = freeze_core["cohere_compute_and_windowing"]
    print(
        json.dumps(
            {
                "status": "BLIND_FREEZE_SEALED",
                "song": song.name,
                "arms_sealed": len(freeze_core["frozen_arms"]),
                "freeze_payload_sha256": freeze_sha,
                "pcm_16k_sha256": psha,
                "route_kind": rkind,
                "is_lead_gutted": is_lead_gutted,
                "lines": freeze_core["line_count"],
                "words": freeze_core["word_count"],
                "full_p2_windows": cw["full_p2_window_count"],
                "full_p2_rerun_audio_s": cw["full_p2_rerun_audio_s"],
                "selective_p2_windows": cw["selective_p2_window_count"],
                "selective_p2_rerun_audio_s": cw["selective_p2_rerun_audio_s"],
                "selective_vs_full_p2_timestamp_diffs": cw["selective_vs_full_p2_timestamp_diffs"],
                "p1b_supported_switches": len(cw["p1b_supported_switched_indices"]),
                "p1b_bridge_switches": len(cw["p1b_bridge_switched_indices"]),
                "disagreement_gt_500ms_lines": len(cw["disagreement_gt_500ms_line_indices"]),
                "p3_release_extensions_p1b": cw["p3_release_extensions_on_p1b"],
                "p58_dual_lane_realigned_backing": len(cw["p58_dual_lane_realigned_backing_lines"]),
                "p58_dual_lane_extended_lead_holds": len(
                    cw["p58_dual_lane_extended_lead_hold_lines"]
                ),
            },
            indent=2,
        ),
        flush=True,
    )
    return freeze_doc


if __name__ == "__main__":
    target_song = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("/Users/aseo/deepcuts/LUCY (Cooper B. Handy) - Radiation")
    )
    target_out = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else (REPO_ROOT / "evals" / "runs" / "phase58_blind_freeze" / "radiation_blind_freeze.json")
    )
    freeze_unseen_song(target_song, target_out)
