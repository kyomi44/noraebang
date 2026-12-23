#!/usr/bin/env python3
"""Append-Only Prospective Challenger Blind Freeze Runner for Phase 9.6 & Phase 9.7 (`#18–#20`).

Reads the immutable Phase 8.2 sealed prospective blind freezes (`crying`, `sympathy_is_a_knife`,
`ziggy_stardust`) WITHOUT modifying `phase82_prospective_blind_freeze` or `phase95_prospective_blind_freeze`
and WITHOUT printing or inspecting any word timestamps, computes:
- `p96_acoustic_stem_chooser`
- `p97_joint_span_seam_viterbi` (pre-registered primary challenger)

Seals exclusive-create (`O_CREAT | O_EXCL`) companion JSONs in `evals/runs/phase97_prospective_blind_freeze/`
and prints ONLY cryptographic SHA-256 digests and aggregate edit counts.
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


def seal_batch18_20_p96_p97() -> list[dict[str, Any]]:
    from deepcuts.acoustic_stem_chooser import (
        FrozenAcousticStemChooserBundle,
        run_canonical_phase96_acoustic_stem_chooser,
    )
    from deepcuts.errors import DeepcutsError
    from deepcuts.intra_phrase_fusion import (
        run_phase62_intraphrase_fusion,
        select_phase62_disagreement_windows,
    )
    from deepcuts.joint_span_seam_viterbi import (
        FrozenJointSpanSeamBundle,
        run_canonical_phase97_joint_span_seam_viterbi,
    )
    from deepcuts.models import Line
    from deepcuts.phrase_repair import (
        dict_lines_to_models,
        select_phase59_disagreement_windows,
    )
    from deepcuts.research_harness import ContentAddressedProfileCache
    from deepcuts.stages.align.islands import extract_vocal_features

    p96_bundle, p96_sha = FrozenAcousticStemChooserBundle.load(
        REPO_ROOT / "evals" / "models" / "phase96_acoustic_stem_chooser_frozen.json",
        verify_code_sha=True,
    )
    p97_bundle, p97_sha = FrozenJointSpanSeamBundle.load(
        REPO_ROOT / "evals" / "models" / "phase97_joint_span_seam_frozen.json",
        verify_code_sha=True,
        expected_parent_phase96_sha256=p96_sha,
    )

    src_dir = REPO_ROOT / "evals" / "runs" / "phase82_prospective_blind_freeze"
    out_dir = REPO_ROOT / "evals" / "runs" / "phase97_prospective_blind_freeze"
    lib_root = Path("/Users/aseo/deepcuts")
    p_cache = ContentAddressedProfileCache(enabled=True)

    summaries: list[dict[str, Any]] = []
    for src_p in sorted(src_dir.glob("*_blind_freeze.json")):
        slug = src_p.name.removesuffix("_blind_freeze.json")
        out_p = out_dir / f"{slug}_p96_p97_blind_freeze.json"
        if out_p.exists():
            raise DeepcutsError(f"Refusing to overwrite existing sealed freeze: {out_p}")

        raw_bytes = src_p.read_bytes()
        parent_file_sha = hashlib.sha256(raw_bytes).hexdigest()
        fdoc = json.loads(raw_bytes.decode("utf-8"))
        song_name = str(fdoc["song"])
        sd = lib_root / song_name
        if not sd.is_dir():
            raise DeepcutsError(f"Missing local song workspace for sealed freeze: {sd}")

        aln_p = sd / "alignment.json"
        if aln_p.exists():
            adoc = json.loads(aln_p.read_text("utf-8"))
            if bool(adoc.get("ear_verified")):
                raise DeepcutsError(f"Refusing prospective freeze on ear-verified track: {aln_p}")

        prof = p_cache.get_or_extract_label_free_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None

        lw, bw = sd / "stems" / "lead.wav", sd / "stems" / "backing.wav"
        lf = extract_vocal_features(lw, use_vad=False, use_f0=False) if lw.exists() else None
        bf = extract_vocal_features(bw, use_vad=False, use_f0=False) if bw.exists() else None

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

        p96_res = run_canonical_phase96_acoustic_stem_chooser(
            p82ab_lines,
            full_nano,
            asr_doc,
            sel_wins,
            prof,
            p96_bundle,
            lines_621a=p621a_lines,
            lines_622=p622_res.lines,
            lines_72ab=p72ab_lines,
            cold_lines=cold_lines,
            anchored_lines=anc_lines,
            has_machine_anchors=has_anc,
            lead_levels_db=lf.levels_db if lf else None,
            backing_levels_db=bf.levels_db if bf else None,
            stem_frame_s=lf.frame_s if lf else 0.05,
        )

        p97_res = run_canonical_phase97_joint_span_seam_viterbi(
            p82ab_lines,
            full_nano,
            asr_doc,
            sel_wins,
            prof,
            p96_bundle,
            p97_bundle,
            lines_621a=p621a_lines,
            lines_622=p622_res.lines,
            lines_72ab=p72ab_lines,
            cold_lines=cold_lines,
            anchored_lines=anc_lines,
            has_machine_anchors=has_anc,
            lead_levels_db=lf.levels_db if lf else None,
            backing_levels_db=bf.levels_db if bf else None,
            stem_frame_s=lf.frame_s if lf else 0.05,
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
            "pre_registered_primary_challenger_arm": "p97_joint_span_seam_viterbi",
            "production_selective_window_count": len(sel_wins),
            "model_provenance": {
                "phase96_bundle_sha256": p96_sha,
                "phase96_code_sha256": p96_bundle.acoustic_stem_chooser_code_sha256,
                "phase97_bundle_sha256": p97_sha,
                "phase97_code_sha256": p97_bundle.joint_span_seam_code_sha256,
            },
            "challenger_telemetry": {
                "p96_changed_words": p96_res.changed_words_count,
                "p96_changed_starts": p96_res.changed_starts_count,
                "p96_changed_ends": p96_res.changed_ends_count,
                "p97_changed_words": p97_res.changed_words_count,
                "p97_changed_starts": p97_res.changed_starts_count,
                "p97_changed_ends": p97_res.changed_ends_count,
            },
            "frozen_challenger_arms": {
                "p96_acoustic_stem_chooser": _lines_dump(p96_res.lines),
                "p97_joint_span_seam_viterbi": _lines_dump(p97_res.lines),
            },
        }
        for req_arm in ("p96_acoustic_stem_chooser", "p97_joint_span_seam_viterbi"):
            if len(core_payload["frozen_challenger_arms"][req_arm]) != int(fdoc["line_count"]):
                raise DeepcutsError(f"Line count mismatch on {song_name} arm {req_arm}")

        canon_bytes = json.dumps(
            core_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        payload_sha = hashlib.sha256(canon_bytes).hexdigest()
        wrapped = {"challenger_freeze_sha256": payload_sha, **core_payload}
        _write_text_exclusive(out_p, json.dumps(wrapped, indent=2, ensure_ascii=False) + "\n")

        summaries.append(
            {
                "song": song_name,
                "out_file": out_p.name,
                "challenger_freeze_sha256": payload_sha,
                "parent_phase82_payload_sha256": core_payload["parent_phase82_payload_sha256"],
                "production_selective_windows": len(sel_wins),
                "telemetry": core_payload["challenger_telemetry"],
            }
        )

    print(
        json.dumps(
            {"status": "PROSPECTIVE_P96_P97_CHALLENGERS_SEALED", "tracks": summaries}, indent=2
        )
    )
    return summaries


if __name__ == "__main__":
    seal_batch18_20_p96_p97()
