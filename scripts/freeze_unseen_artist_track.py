#!/usr/bin/env python3
"""Prospective Unseen-Artist Pre-Inspection Blind Freeze Runner (Phase 5.7).

Executes and cryptographically seals ALL evaluation arms on a fresh unseen artist recording
BEFORE any human or agent inspects generated word timestamps:
- `cold`: Unanchored Qwen3-ForcedAligner-0.6B (`run_alignment` with anchors stripped)
- `anchored`: Machine-LRC anchored Qwen3-ForcedAligner-0.6B (`run_alignment` with LRC anchors)
- `phase54_baseline`: Frozen Phase 5.4 two-stage multi-candidate selector (`verify_code_sha=True`)
- `p1b_audio_parity`: Full-song mandatory-LCS connected phrase repair (`Cohere Nano 10ms`)
- `full_p2`: Full vocal-island-windowed connected phrase repair (all disputed single-chunk windows)
- `selective_p2`: Selective `P1b`-changed-line windowed connected phrase repair
- `p1b_plus_p3`: `P1b` + independent voiced-pitch/SBR sustained-vowel release candidates
- `selective_p2_plus_p3`: Selective `P2` + independent voiced-pitch/SBR sustained-vowel releases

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
    from deepcuts.models import Alignment
    from deepcuts.phrase_repair import (
        apply_sustained_vowel_releases,
        assemble_windowed_nano_lines,
        build_label_free_disputed_island_windows,
        compute_cohere_cache_binding_key,
        compute_normalized_tokens_sha256,
        dict_lines_to_models,
        propose_sustained_vowel_release_candidates,
        reconcile_p1b_and_selective_p2,
        repair_connected_phrases_with_cohere,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        build_multi_candidate_song_graph,
        count_line_and_word_overlaps,
    )
    from deepcuts.stages.align import run_alignment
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

    # 2) Extract 20ms SwiftF0 + Wav2Vec2 CTC Profile & Run Frozen Phase 5.4 Selector Baseline
    print(
        "[2/4] Extracting 20ms SwiftF0 + CTC acoustic profile & running Phase 5.4 frozen selector...",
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
    back_prof = (
        extract_label_free_acoustic_profile(
            song.root, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=False
        )
        if (stems.backing and stems.backing.exists())
        else None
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

    # 3) Resolve Exact `run_alignment` 16kHz Mono PCM & Run Cohere Nano Full-Song + All Disputed Windows on Modal L4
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
        all_win_results: list[dict[str, object]] = []
        if cand_wins:
            for w_spec, w_out in zip(
                cand_wins, worker.run_forced_windows.remote(cand_wins), strict=True
            ):
                enriched = dict(w_out)
                enriched["model_id"] = cohere_model_id
                enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                all_win_results.append(enriched)

    # 4) Compute All Prospective Arms (`P1b`, `Full P2`, `Selective P2`, `+ P3 Releases`) Without Inspection
    print("[4/4] Sealing prospective arms and verifying 0 overlaps...", flush=True)
    full_merged_nano = assemble_windowed_nano_lines(full_nano_lines, all_win_results)
    full_p2_res = repair_connected_phrases_with_cohere(
        base_54_lines,
        full_merged_nano,
        asr_doc["chunks"],  # type: ignore[arg-type]
        alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
        unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
    )
    full_p2_rel_cands, _ = propose_sustained_vowel_release_candidates(
        full_p2_res.repaired_lines,
        full_p2_res.chosen_sources,
        prof,
        asr_doc["chunks"],  # type: ignore[arg-type]
    )
    full_p2_plus_p3_lines = apply_sustained_vowel_releases(
        full_p2_res.repaired_lines, full_p2_rel_cands
    )

    b_no_rel = reconcile_p1b_and_selective_p2(
        base_54_lines,
        full_nano_lines,
        asr_doc["chunks"],  # type: ignore[arg-type]
        alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
        unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
        precomputed_window_results=all_win_results,
        profile=prof,
        mode="p1b_with_selective_p2",
        disagreement_review_ms=500.0,
        use_sustained_release_repair=False,
    )
    assert b_no_rel.selective_p2_result is not None

    b_p1b_rel = reconcile_p1b_and_selective_p2(
        base_54_lines,
        full_nano_lines,
        asr_doc["chunks"],  # type: ignore[arg-type]
        alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
        unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
        precomputed_window_results=all_win_results,
        profile=prof,
        mode="p1b_with_selective_p2",
        disagreement_review_ms=500.0,
        use_sustained_release_repair=True,
    )
    b_sel_p2_rel = reconcile_p1b_and_selective_p2(
        base_54_lines,
        full_nano_lines,
        asr_doc["chunks"],  # type: ignore[arg-type]
        alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
        unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
        precomputed_window_results=all_win_results,
        profile=prof,
        mode="selective_p2",
        disagreement_review_ms=500.0,
        use_sustained_release_repair=True,
    )

    sel_vs_full_diffs = sum(
        1
        for fln, sln in zip(
            full_p2_res.repaired_lines, b_no_rel.selective_p2_result.repaired_lines, strict=True
        )
        for fw, sw in zip(fln.words, sln.words, strict=True)
        if (fw.start, fw.end) != (sw.start, sw.end)
    )

    for arm_nm, arm_lns in [
        ("cold", cold_aln.lines),
        ("anchored", anc_aln.lines),
        ("phase54_baseline", base_54_lines),
        ("p1b", b_no_rel.p1b_result.repaired_lines),
        ("full_p2", full_p2_res.repaired_lines),
        ("selective_p2", b_no_rel.selective_p2_result.repaired_lines),
        ("p1b_plus_p3", b_p1b_rel.primary_lines),
        ("full_p2_plus_p3", full_p2_plus_p3_lines),
        ("selective_p2_plus_p3", b_sel_p2_rel.primary_lines),
    ]:
        ov = count_line_and_word_overlaps(arm_lns)
        assert ov == 0, f"Arm {arm_nm} produced {ov} overlaps!"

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
        "schema_version": 1,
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
        },
        "cohere_raw_outputs": {
            "full_song": full_doc,
            "all_candidate_windows": all_win_results,
        },
        "frozen_arms": {
            "cold": _lines_dump(cold_aln.lines),
            "anchored": _lines_dump(anc_aln.lines),
            "phase54_baseline": _lines_dump(base_54_lines),
            "cohere_nano_10ms_raw": _lines_dump(full_nano_lines),
            "p1b_audio_parity": _lines_dump(b_no_rel.p1b_result.repaired_lines),
            "full_p2": _lines_dump(full_p2_res.repaired_lines),
            "selective_p2": _lines_dump(b_no_rel.selective_p2_result.repaired_lines),
            "p1b_plus_p3": _lines_dump(b_p1b_rel.primary_lines),
            "full_p2_plus_p3": _lines_dump(full_p2_plus_p3_lines),
            "selective_p2_plus_p3": _lines_dump(b_sel_p2_rel.primary_lines),
        },
    }
    canonical_bytes = json.dumps(freeze_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    freeze_sha = hashlib.sha256(canonical_bytes).hexdigest()
    freeze_doc = {"freeze_payload_sha256": freeze_sha, **freeze_core}

    out_freeze_path.parent.mkdir(parents=True, exist_ok=True)
    out_freeze_path.write_text(
        json.dumps(freeze_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Save song-folder snapshot, SHA-bound Cohere cache, and Studio draft alignment (`p1b_plus_p3` + `selective_p2_plus_p3` ALT)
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
        baseline_note="Prospective Phase 5.7 blind freeze pre-review snapshot",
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

    studio_draft_aln = Alignment(
        lines=b_p1b_rel.primary_lines,
        aligner=f"{cold_aln.aligner}+two_stage_selector+cohere_phrase_repair_p1b_with_selective_p2",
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
                "freeze_payload_sha256": freeze_sha,
                "pcm_16k_sha256": psha,
                "route_kind": rkind,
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
        else Path("/Users/aseo/deepcuts/Black Country, New Road - Salem Sisters")
    )
    target_out = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else (
            REPO_ROOT
            / "evals"
            / "runs"
            / "phase57_blind_freeze"
            / "salem_sisters_blind_freeze.json"
        )
    )
    freeze_unseen_song(target_song, target_out)
