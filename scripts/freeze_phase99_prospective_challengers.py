#!/usr/bin/env python3
"""Append-Only Runtime-Identical Prospective Challenger Blind Freeze Runner for Phase 9.8 & 9.9 (`#18–#20`).

Reads the immutable Phase 8.2 sealed prospective blind freezes (`crying`, `sympathy_is_a_knife`,
`ziggy_stardust`) WITHOUT modifying `phase82_prospective_blind_freeze`, `phase95_prospective_blind_freeze`,
or `phase97_prospective_blind_freeze` and WITHOUT printing or inspecting any word timestamps, computes:
- `p98_clean_evidence_viterbi`
- `p99_connected_phrase_optimizer` (pre-registered clean-evidence connected-phrase challenger)

Calls the single canonical runtime/benchmark inference entrypoints (`run_canonical_phase98_clean_evidence_viterbi`
and `run_canonical_phase99_connected_phrase_optimizer`) under the strict production selective window budget
(`window_runner=None`), seals exclusive-create (`O_CREAT | O_EXCL`) companion JSONs + `README.md` in
`evals/runs/phase99_prospective_blind_freeze/`, and prints ONLY cryptographic SHA-256 digests and aggregate
edit counts.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import unicodedata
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


def seal_batch18_20_p98_p99() -> list[dict[str, Any]]:
    from deepcuts.acoustic_signals import compute_song_stem_sha256s
    from deepcuts.clean_evidence_viterbi import (
        FrozenCleanEvidenceViterbiBundle,
        run_canonical_phase98_clean_evidence_viterbi,
    )
    from deepcuts.connected_phrase_optimizer import (
        FrozenConnectedPhraseBundle,
        run_canonical_phase99_connected_phrase_optimizer,
    )
    from deepcuts.errors import DeepcutsError
    from deepcuts.intra_phrase_fusion import select_phase62_disagreement_windows
    from deepcuts.models import Line
    from deepcuts.phrase_repair import (
        compute_cohere_cache_binding_key,
        compute_normalized_tokens_sha256,
        dict_lines_to_models,
        normalize_transcript_token,
        select_phase59_disagreement_windows,
    )
    from deepcuts.research_harness import ContentAddressedProfileCache
    from deepcuts.stages.align.islands import extract_vocal_features

    p98_bundle, p98_sha = FrozenCleanEvidenceViterbiBundle.load(
        REPO_ROOT / "evals" / "models" / "phase98_clean_evidence_viterbi_frozen.json",
        verify_code_sha=True,
    )
    p99_bundle, p99_sha = FrozenConnectedPhraseBundle.load(
        REPO_ROOT / "evals" / "models" / "phase99_connected_phrase_frozen.json",
        verify_code_sha=True,
        expected_parent_phase98_sha256=p98_sha,
    )
    if (
        not isinstance(p99_bundle.parent_phase98_bundle_sha256, str)
        or not p99_bundle.parent_phase98_bundle_sha256.strip()
        or p99_bundle.parent_phase98_bundle_sha256 != p98_sha
    ):
        raise DeepcutsError(
            "Phase 9.9 bundle missing or mismatched parent_phase98_bundle_sha256: "
            f"expected {p98_sha!r}, got {p99_bundle.parent_phase98_bundle_sha256!r}"
        )

    src_dir = REPO_ROOT / "evals" / "runs" / "phase82_prospective_blind_freeze"
    out_dir = REPO_ROOT / "evals" / "runs" / "phase99_prospective_blind_freeze"
    lib_root = Path("/Users/aseo/deepcuts")
    p_cache = ContentAddressedProfileCache(enabled=True)

    freeze_files = sorted(src_dir.glob("*_blind_freeze.json"))
    if not freeze_files:
        raise DeepcutsError(f"No sealed Phase 8.2 blind freeze files found in {src_dir}")

    # Pre-validate batch atomically (no existing outputs, valid parent payload digests, unique NFC-casefolded songs)
    parsed_batch: list[tuple[Any, Any, str, dict[str, Any], str]] = []
    seen_songs_canonical: dict[str, str] = {}
    for src_p in freeze_files:
        slug = src_p.name.removesuffix("_blind_freeze.json")
        out_p = out_dir / f"{slug}_p98_p99_blind_freeze.json"
        if out_p.exists():
            raise DeepcutsError(f"Refusing to overwrite existing sealed freeze: {out_p}")

        raw_bytes = src_p.read_bytes()
        parent_file_sha = hashlib.sha256(raw_bytes).hexdigest()
        try:
            fdoc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise DeepcutsError(f"Corrupt parent freeze JSON {src_p}: {exc}") from exc
        if not isinstance(fdoc, dict):
            raise DeepcutsError(f"Invalid parent freeze JSON object in {src_p}")

        rec_parent_sha = fdoc.get("freeze_payload_sha256")
        if not isinstance(rec_parent_sha, str) or not rec_parent_sha.strip():
            raise DeepcutsError(f"Missing freeze_payload_sha256 in parent freeze: {src_p}")
        parent_core = {k: v for k, v in fdoc.items() if k != "freeze_payload_sha256"}
        recomputed_parent_sha = hashlib.sha256(
            json.dumps(
                parent_core, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()
        if recomputed_parent_sha != rec_parent_sha:
            raise DeepcutsError(
                f"Tampered parent Phase 8.2 freeze payload in {src_p}: "
                f"recorded={rec_parent_sha}, recomputed={recomputed_parent_sha}"
            )

        raw_song = fdoc.get("song")
        if not isinstance(raw_song, str) or not raw_song.strip():
            raise DeepcutsError(f"Missing or empty 'song' in parent freeze: {src_p}")
        song_name = raw_song.strip()
        canon_song = unicodedata.normalize("NFC", song_name).casefold()
        if canon_song in seen_songs_canonical:
            raise DeepcutsError(
                f"Duplicate song {song_name!r} across prospective freeze batch: "
                f"{seen_songs_canonical[canon_song]} and {src_p.name}"
            )
        seen_songs_canonical[canon_song] = src_p.name
        parsed_batch.append((src_p, out_p, parent_file_sha, fdoc, song_name))

    summaries: list[dict[str, Any]] = []
    for src_p, out_p, parent_file_sha, fdoc, song_name in parsed_batch:
        sd = lib_root / song_name
        if not sd.is_dir():
            raise DeepcutsError(f"Missing local song workspace for sealed freeze: {sd}")

        voc_p = sd / "stems" / "vocals.wav"
        if not voc_p.is_file():
            raise DeepcutsError(f"Missing vocals.wav for sealed freeze song workspace: {voc_p}")
        pcm_routing = fdoc.get("pcm_routing")
        parent_stem_shas = (
            pcm_routing.get("stem_sha256s") if isinstance(pcm_routing, dict) else None
        )
        if not isinstance(parent_stem_shas, dict) or not parent_stem_shas:
            raise DeepcutsError(f"Missing pcm_routing.stem_sha256s in parent freeze: {src_p}")
        live_stem_shas = compute_song_stem_sha256s(sd)
        norm_parent_shas = {
            str(k): str(v) for k, v in parent_stem_shas.items() if str(v) != "absent"
        }
        norm_live_shas = {str(k): str(v) for k, v in live_stem_shas.items()}
        if (
            "vocals.wav" not in norm_live_shas
            or norm_live_shas["vocals.wav"] == "absent"
            or parent_stem_shas.get("vocals.wav") in (None, "", "absent")
            or norm_live_shas != norm_parent_shas
        ):
            raise DeepcutsError(
                f"Live stem SHA-256 mismatch against sealed parent freeze {src_p.name} on {song_name!r}"
            )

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
        cw_by_id: dict[str, dict[str, Any]] = {}
        seen_bind_shas: set[str] = set()
        parent_pcm_sha = str(
            fs.get("pcm_16k_sha256")
            or (pcm_routing.get("pcm_16k_sha256") if isinstance(pcm_routing, dict) else "")
            or ""
        ).strip()
        parent_model_id = str(fs.get("model_id") or "").strip()
        for w in all_cw:
            if not isinstance(w, dict):
                raise DeepcutsError(f"Invalid candidate window entry in {src_p}")
            wid = str(w.get("window_id") or "").strip()
            if not wid:
                raise DeepcutsError(f"Candidate window missing window_id in {src_p}")
            if wid in cw_by_id:
                raise DeepcutsError(
                    f"Duplicate candidate window_id {wid!r} in parent freeze {src_p}"
                )
            if "cache_binding_sha256" in w and w["cache_binding_sha256"] is not None:
                rec_b = w["cache_binding_sha256"]
                if (
                    not isinstance(rec_b, str)
                    or len(rec_b) != 64
                    or any(c not in "0123456789abcdef" for c in rec_b)
                ):
                    raise DeepcutsError(
                        f"Malformed cache_binding_sha256 on window {wid!r} in {src_p}"
                    )
                if rec_b in seen_bind_shas:
                    raise DeepcutsError(
                        f"Duplicate cache_binding_sha256 {rec_b} on window {wid!r} in {src_p}"
                    )
                seen_bind_shas.add(rec_b)
                la = int(w.get("line_start_idx", -1))
                lb = int(w.get("line_end_idx", -1))
                ws_f = float(w.get("window_start_s", float("nan")))
                we_f = float(w.get("window_end_s", float("nan")))
                if (
                    la < 0
                    or lb < la
                    or lb >= len(p59_lines)
                    or not (math.isfinite(ws_f) and math.isfinite(we_f))
                    or we_f <= ws_f
                ):
                    raise DeepcutsError(
                        f"Invalid line/time bounds on candidate window {wid!r} in {src_p}"
                    )
                exp_pcm = str(w.get("pcm_16k_sha256") or parent_pcm_sha).strip()
                exp_mod = str(w.get("model_id") or parent_model_id).strip()
                exp_toks: Any = (
                    w["lines_tokens"]
                    if isinstance(w.get("lines_tokens"), list)
                    else p59_lines[la : lb + 1]
                )
                if exp_pcm and exp_mod:
                    exp_b = compute_cohere_cache_binding_key(
                        pcm_16k_sha256=exp_pcm,
                        lines_or_tokens=exp_toks,
                        model_id=exp_mod,
                        window_start_s=ws_f,
                        window_end_s=we_f,
                    )
                    if rec_b != exp_b:
                        raise DeepcutsError(
                            f"Window cache_binding_sha256 mismatch on {wid!r} in {src_p}: "
                            f"recorded={rec_b}, expected={exp_b}"
                        )
                if isinstance(w.get("lines"), list):
                    cached_toks = [
                        [
                            normalize_transcript_token(str(wd.get("text", "")))
                            for wd in row
                            if isinstance(wd, dict)
                        ]
                        for row in w["lines"]
                        if isinstance(row, list)
                    ]
                    if compute_normalized_tokens_sha256(
                        cached_toks
                    ) != compute_normalized_tokens_sha256(exp_toks):
                        raise DeepcutsError(
                            f"Window normalized tokens mismatch on {wid!r} in {src_p}"
                        )
            cw_by_id[wid] = w

        sp2_ids = {
            str(x)
            for x in (
                (fdoc.get("cohere_compute_and_windowing") or {}).get("selective_p2_window_ids")
                or []
            )
            if str(x).strip()
        }
        p621_tel = fdoc.get("phase621_challenger_telemetry")
        rec_budget_ids = {
            str(x)
            for x in (
                (p621_tel.get("budget_window_ids") if isinstance(p621_tel, dict) else None) or []
            )
            if str(x).strip()
        }
        recorded_required_ids = sp2_ids | rec_budget_ids
        missing_recorded_ids = sorted(recorded_required_ids - set(cw_by_id.keys()))
        if missing_recorded_ids:
            raise DeepcutsError(
                f"Recorded selective budget window(s) missing from all_candidate_windows in {src_p.name}: "
                + ", ".join(missing_recorded_ids)
            )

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
        prod_win_ids = recorded_required_ids | p59_ids | p621_ids
        sel_wins = [w for w in all_cw if str(w.get("window_id", "")) in prod_win_ids]

        p98_res = run_canonical_phase98_clean_evidence_viterbi(
            p82ab_lines,
            full_nano,
            asr_doc,
            sel_wins,
            prof,
            p98_bundle,
            lines_621a=p621a_lines,
            lines_72ab=p72ab_lines,
            cold_lines=cold_lines,
            anchored_lines=anc_lines,
            has_machine_anchors=has_anc,
            lead_levels_db=lf.levels_db if lf else None,
            backing_levels_db=bf.levels_db if bf else None,
            stem_frame_s=float(lf.frame_s) if lf else 0.05,
        )

        p99_res = run_canonical_phase99_connected_phrase_optimizer(
            p82ab_lines,
            full_nano,
            asr_doc,
            sel_wins,
            prof,
            p98_bundle,
            p99_bundle,
            lines_621a=p621a_lines,
            lines_72ab=p72ab_lines,
            cold_lines=cold_lines,
            anchored_lines=anc_lines,
            has_machine_anchors=has_anc,
            lead_levels_db=lf.levels_db if lf else None,
            backing_levels_db=bf.levels_db if bf else None,
            stem_frame_s=float(lf.frame_s) if lf else 0.05,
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
            "pre_registered_clean_viterbi_arm": "p98_clean_evidence_viterbi",
            "pre_registered_primary_challenger_arm": "p99_connected_phrase_optimizer",
            "production_selective_window_count": len(sel_wins),
            "selected_window_binding_sha256s": [
                str(w["cache_binding_sha256"])
                for w in sel_wins
                if isinstance(w.get("cache_binding_sha256"), str) and w["cache_binding_sha256"]
            ],
            "model_provenance": {
                "phase98_bundle_sha256": p98_sha,
                "phase98_code_sha256": p98_bundle.clean_evidence_viterbi_code_sha256,
                "phase99_bundle_sha256": p99_sha,
                "phase99_code_sha256": p99_bundle.connected_phrase_code_sha256,
            },
            "challenger_telemetry": {
                "stage94a_prepass_edits": p98_res.stage94a_prepass_edits_count,
                "p98_changed_words": p98_res.changed_words_count,
                "p98_changed_starts": p98_res.changed_starts_count,
                "p98_changed_ends": p98_res.changed_ends_count,
                "p99_accepted_phrases": p99_res.accepted_phrases_count,
                "p99_changed_words": p99_res.changed_words_count,
                "p99_changed_starts": p99_res.changed_starts_count,
                "p99_changed_ends": p99_res.changed_ends_count,
            },
            "frozen_challenger_arms": {
                "p98_clean_evidence_viterbi": _lines_dump(p98_res.lines),
                "p99_connected_phrase_optimizer": _lines_dump(p99_res.lines),
            },
        }
        for req_arm in ("p98_clean_evidence_viterbi", "p99_connected_phrase_optimizer"):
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

    readme_lines = [
        "# Phase 9.8 & 9.9 — Append-Only Runtime-Identical Blind Challenger Freezes (`#18–#20`)",
        "",
        f"- **Phase 9.8 Bundle SHA-256:** `{p98_sha}`",
        f"- **Phase 9.9 Bundle SHA-256:** `{p99_sha}`",
        "- **Historical Sealed Freezes Mutated:** `0` (`phase82_*`, `phase95_*`, and `phase97_*` remain untouched)",
        "- **Word Timestamps Inspected:** `0`",
        "",
        "| Track | Companion File | Selective Windows | Phase 9.8 Changed Words | Phase 9.9 Accepted Phrases | Phase 9.9 Changed Words | Challenger Payload SHA-256 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for row in summaries:
        tel = row["telemetry"]
        readme_lines.append(
            f"| `{row['song']}` | `{row['out_file']}` | `{row['production_selective_windows']}` | "
            f"`{tel['p98_changed_words']}` | `{tel['p99_accepted_phrases']}` | "
            f"`{tel['p99_changed_words']}` | `{row['challenger_freeze_sha256'][:16]}...` |"
        )
    _write_text_exclusive(out_dir / "README.md", "\n".join(readme_lines) + "\n")

    print(
        json.dumps(
            {"status": "PROSPECTIVE_P98_P99_CHALLENGERS_SEALED", "tracks": summaries}, indent=2
        )
    )
    return summaries


if __name__ == "__main__":
    seal_batch18_20_p98_p99()
