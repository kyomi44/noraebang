#!/usr/bin/env python3
"""Append-Only Prospective Challenger Blind Freeze Runner for Sealed Batch #18–#20.

Reads the immutable Phase 8.2 sealed prospective blind freezes (`crying`, `sympathy_is_a_knife`,
`ziggy_stardust`) WITHOUT modifying them and WITHOUT printing or inspecting any word timestamps,
computes every post-8.2 challenger arm under the exact sealed selective window budget:
- `p622_early_onset_and_seam` (Audit #79 Item 3)
- `p92_full_edit_learned`
- `p93a_nano_sequence`
- `p94a_stop_bloom_seam_sequence`
- `p95_dual_head_endpoint_chooser` (pre-registered primary challenger)
- `p95d_foreground_lead_vocal_reconciled` (opt-in uncovered lead vocalization diagnostic)

Seals exclusive-create (`O_CREAT | O_EXCL`) companion JSONs in `evals/runs/phase95_prospective_blind_freeze/`
and outputs ONLY cryptographic SHA-256 digests and aggregate counts to stdout.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _git_head_full() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _write_text_exclusive(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(payload)


def _lines_dump(lines: list[Any]) -> list[dict[str, Any]]:
    return [ln.model_dump(exclude_none=True) for ln in lines]


def seal_batch18_20_challengers() -> list[dict[str, Any]]:
    from deepcuts.endpoint_chooser import (
        FrozenEndpointChooserBundle,
        run_canonical_phase95_endpoint_chooser,
    )
    from deepcuts.errors import DeepcutsError
    from deepcuts.intra_phrase_fusion import (
        run_phase62_intraphrase_fusion,
        select_phase62_disagreement_windows,
    )
    from deepcuts.learned_refiner import run_canonical_phase92_refinement
    from deepcuts.models import Line
    from deepcuts.phase92_contract import load_phase92_bundle
    from deepcuts.phase93_contract import load_phase93_bundle
    from deepcuts.phrase_repair import (
        dict_lines_to_models,
        select_phase59_disagreement_windows,
    )
    from deepcuts.research_harness import ContentAddressedProfileCache
    from deepcuts.seam_sequence_selector import (
        FrozenSeamSequenceSelectorBundle,
        run_canonical_phase94_seam_sequence_selection,
    )
    from deepcuts.sequence_selector import run_canonical_phase93_sequence_selection
    from deepcuts.stages.align.islands import extract_vocal_features
    from deepcuts.vocal_reconciler import reconcile_uncovered_foreground_lead_vocals

    p92_bundle, p92_sha, p92_code_sha = load_phase92_bundle(
        REPO_ROOT / "evals" / "models" / "phase92_learned_refiner_frozen.json"
    )
    p93_bundle, p93_sha, p93_code_sha = load_phase93_bundle(
        REPO_ROOT / "evals" / "models" / "phase93_sequence_selector_frozen.json"
    )
    p94_bundle, p94_sha = FrozenSeamSequenceSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase94_seam_sequence_selector_frozen.json",
        verify_code_sha=True,
    )
    p95_bundle, p95_sha = FrozenEndpointChooserBundle.load(
        REPO_ROOT / "evals" / "models" / "phase95_endpoint_chooser_frozen.json",
        verify_code_sha=True,
    )

    src_dir = REPO_ROOT / "evals" / "runs" / "phase82_prospective_blind_freeze"
    out_dir = REPO_ROOT / "evals" / "runs" / "phase95_prospective_blind_freeze"
    lib_root = Path("/Users/aseo/deepcuts")
    p_cache = ContentAddressedProfileCache(enabled=True)

    summaries: list[dict[str, Any]] = []
    for src_p in sorted(src_dir.glob("*_blind_freeze.json")):
        slug = src_p.name.removesuffix("_blind_freeze.json")
        out_p = out_dir / f"{slug}_challengers_blind_freeze.json"
        if out_p.exists():
            raise DeepcutsError(f"Refusing to overwrite existing sealed challenger freeze: {out_p}")

        raw_bytes = src_p.read_bytes()
        parent_file_sha = hashlib.sha256(raw_bytes).hexdigest()
        fdoc = json.loads(raw_bytes.decode("utf-8"))
        song_name = str(fdoc["song"])
        sd = lib_root / song_name
        if not sd.is_dir():
            raise DeepcutsError(f"Missing local song workspace for sealed freeze: {sd}")

        # Verify song is NOT already ear-verified
        aln_p = sd / "alignment.json"
        if aln_p.exists():
            adoc = json.loads(aln_p.read_text("utf-8"))
            if bool(adoc.get("ear_verified")):
                raise DeepcutsError(f"Refusing prospective freeze on ear-verified track: {aln_p}")

        prof = p_cache.get_or_extract_label_free_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None

        arms = fdoc["frozen_arms"]
        has_anc = bool(fdoc["has_machine_anchors"])
        cold_lines = [Line.model_validate(x) for x in arms["cold"]]
        anc_lines = [Line.model_validate(x) for x in arms["anchored"]] if has_anc else None
        p59_lines = [Line.model_validate(x) for x in arms["p59_production_review_only"]]
        p621a_lines = [Line.model_validate(x) for x in arms["p621a_hardened_onsets"]]
        p72ab_lines = [Line.model_validate(x) for x in arms["p72ab_combined_rescue"]]
        p82ab_lines = [Line.model_validate(x) for x in arms["p72ab_plus_p82ab_combined"]]

        fs = fdoc["cohere_raw_outputs"]["full_song"]
        full_nano = dict_lines_to_models(
            fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
        )
        asr_doc = fs["cohere_verbatim_asr_10ms"]
        all_cw = list(fdoc["cohere_raw_outputs"]["all_candidate_windows"] or [])
        by_id = {str(w.get("window_id", "")): w for w in all_cw}

        # Reconstruct exact production selective window budget identically to benchmark & Pipeline!
        sp2_ids = set(fdoc["cohere_compute_and_windowing"].get("selective_p2_window_ids") or [])
        p59_ids = {
            str(w["window_id"])
            for w in select_phase59_disagreement_windows(all_cw, p59_lines, full_nano)
        }
        p621_ids = {
            str(w["window_id"])
            for w in select_phase62_disagreement_windows(
                all_cw, p59_lines, full_nano, profile=prof, asr_doc=asr_doc
            )
        }
        prod_win_ids = sp2_ids | p59_ids | p621_ids
        sel_wins = [w for w in all_cw if str(w.get("window_id", "")) in prod_win_ids]

        # 1. Phase 6.2.2 (Audit #79 Item 3)
        p622_res = run_phase62_intraphrase_fusion(
            p621a_lines,
            full_nano,
            asr_doc,
            sel_wins,
            prof,
            candidate_windows=all_cw,
            window_runner=lambda q, mp=by_id: [
                mp[str(x["window_id"])] for x in q if str(x.get("window_id", "")) in mp
            ],
            enable_62a_onsets=False,
            enable_622_early_seams=True,
            enable_62b_releases=False,
            enable_62c_review_queue=False,
        )

        # 2. Phase 9.2
        p92_res = run_canonical_phase92_refinement(
            p72ab_lines, full_nano, asr_doc, sel_wins, prof, p92_bundle, candidate_windows=all_cw
        )

        # 3. Phase 9.3A-nano
        p93_res = run_canonical_phase93_sequence_selection(
            p92_res.lines, full_nano, asr_doc, sel_wins, prof, p93_bundle, candidate_windows=all_cw
        )

        # 4. Phase 9.4A
        p94_res = run_canonical_phase94_seam_sequence_selection(
            p92_res.lines, full_nano, asr_doc, sel_wins, prof, p94_bundle, candidate_windows=all_cw
        )

        # 5. Phase 9.5 Unified Dual-Head Per-Lane Endpoint Chooser (Pre-Registered Primary Challenger)
        p95_res = run_canonical_phase95_endpoint_chooser(
            p82ab_lines,
            full_nano,
            asr_doc,
            sel_wins,
            prof,
            p95_bundle,
            lines_621a=p621a_lines,
            lines_622=p622_res.lines,
            lines_72ab=p72ab_lines,
            cold_lines=cold_lines,
            anchored_lines=anc_lines,
            has_machine_anchors=has_anc,
        )

        # 6. Phase 9.5D Foreground-Lead Vocal Reconciler (opt-in diagnostic companion)
        lw, bw = sd / "stems" / "lead.wav", sd / "stems" / "backing.wav"
        lf = extract_vocal_features(lw, use_vad=False, use_f0=False) if lw.exists() else None
        bf = extract_vocal_features(bw, use_vad=False, use_f0=False) if bw.exists() else None
        vrec_res = reconcile_uncovered_foreground_lead_vocals(
            p95_res.lines,
            prof,
            lead_levels_db=lf.levels_db if lf else None,
            backing_levels_db=bf.levels_db if bf else None,
            stem_frame_s=lf.frame_s if lf else 0.05,
            asr_doc=asr_doc,
        )

        core_payload = {
            "schema_version": 1,
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_head_full(),
            "song": song_name,
            "parent_phase82_freeze_file": src_p.name,
            "parent_phase82_freeze_file_sha256": parent_file_sha,
            "parent_phase82_payload_sha256": str(fdoc["freeze_payload_sha256"]),
            "has_machine_anchors": has_anc,
            "active_production_control_arm": "p621a_hardened_onsets",
            "pre_registered_primary_challenger_arm": "p95_dual_head_endpoint_chooser",
            "production_selective_window_count": len(sel_wins),
            "total_candidate_window_count": len(all_cw),
            "model_provenance": {
                "phase92_bundle_sha256": p92_sha,
                "phase92_code_sha256": p92_code_sha,
                "phase93_bundle_sha256": p93_sha,
                "phase93_code_sha256": p93_code_sha,
                "phase94_bundle_sha256": p94_sha,
                "phase94_code_sha256": p94_bundle.seam_selector_code_sha256,
                "phase95_bundle_sha256": p95_sha,
                "phase95_code_sha256": p95_bundle.endpoint_chooser_code_sha256,
            },
            "challenger_telemetry": {
                "p622_onset_edits": len(p622_res.onset_edits),
                "p92_onset_edits": len(p92_res.applied_onset_edits),
                "p92_release_edits": len(p92_res.applied_release_edits),
                "p93_word_edits": len(p93_res.selected_word_edits),
                "p94_word_edits": len(p94_res.selected_word_edits),
                "p95_stage94a_prepass_edits": p95_res.stage94a_prepass_edits_count,
                "p95_changed_words": p95_res.changed_words_count,
                "p95_changed_starts": p95_res.changed_starts_count,
                "p95_changed_ends": p95_res.changed_ends_count,
                "p95d_reconciled_lead_lines": len(vrec_res.inserted_lines),
            },
            "frozen_challenger_arms": {
                "p622_early_onset_and_seam": _lines_dump(p622_res.lines),
                "p92_full_edit_learned": _lines_dump(p92_res.lines),
                "p93a_nano_sequence": _lines_dump(p93_res.lines),
                "p94a_stop_bloom_seam_sequence": _lines_dump(p94_res.lines),
                "p95_dual_head_endpoint_chooser": _lines_dump(p95_res.lines),
                "p95d_foreground_lead_vocal_reconciled": _lines_dump(vrec_res.lines),
            },
        }
        for req_arm in (
            "p622_early_onset_and_seam",
            "p92_full_edit_learned",
            "p93a_nano_sequence",
            "p94a_stop_bloom_seam_sequence",
            "p95_dual_head_endpoint_chooser",
        ):
            if len(core_payload["frozen_challenger_arms"][req_arm]) != int(fdoc["line_count"]):
                raise DeepcutsError(f"Line count mismatch on {song_name} arm {req_arm}")

        canon_bytes = json.dumps(
            core_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        payload_sha = hashlib.sha256(canon_bytes).hexdigest()
        wrapped = {"challenger_freeze_sha256": payload_sha, **core_payload}
        _write_text_exclusive(out_p, json.dumps(wrapped, indent=2, ensure_ascii=False) + "\n")

        # Print ONLY SHA-256 digests and aggregate counts (ZERO timestamps!)
        summary = {
            "song": song_name,
            "out_file": out_p.name,
            "challenger_freeze_sha256": payload_sha,
            "parent_phase82_payload_sha256": core_payload["parent_phase82_payload_sha256"],
            "production_selective_windows": len(sel_wins),
            "telemetry": core_payload["challenger_telemetry"],
        }
        summaries.append(summary)

    print(json.dumps({"status": "PROSPECTIVE_CHALLENGERS_SEALED", "tracks": summaries}, indent=2))
    return summaries


if __name__ == "__main__":
    seal_batch18_20_challengers()
