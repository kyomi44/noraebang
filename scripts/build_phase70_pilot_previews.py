#!/usr/bin/env python3
"""Phase 7.3 (`P4`) — Private Reversible Versioned Stem-Routing Pilot Previews.

Builds and verifies Astra's 4-song pilot cohort without touching live S3/CloudFront rooms or
mutating committed golden `alignment.json` hashes:
1. `james K - Play` (dual-lane reviewed + non-destructive `P47`/`P67` `audio_route='sing'` manifest
   overrides; restores `alignment.json` on disk to its exact golden `play_transcribed.json` SHA-256!).
2. `Alvvays - Lottery Noises` (dual-lane reviewed; `L01-L16` verse solo lead confirmed + all `P21-P33`
   3rd/5th harmonies & 11 outro backing responses preserved).
3. `Faye Wong - Eyes On Me` (high-transfer catalogue ballad; explicit non-destructive `sing` manifest
   confirmation on non-harmony solo-lead phrases while preserving all 3rd-harmony chorus swells).
4. `Cameron Winter - Drinking Age` (unchanged zero-transfer control; `0` transfers, `0.00 dB` delta).

Verifies decoded WAV AND post-AAC (`256k` M4A -> PCM) metrics in `lead-off`, `full-mix`, and
`solo-backing` modes, stages local Studio preview media under `/tmp/norae_local_preview_media/`,
and writes `evals/runs/phase73_pilot_previews/phase73_pilot_manifest_ledger.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

LOCAL_LIBRARY = Path("/Users/aseo/deepcuts")
PREVIEW_MEDIA_DIR = Path("/tmp/norae_local_preview_media")
OUT_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase73_pilot_previews" / "phase73_pilot_manifest_ledger.json"
)


def _rms_dbfs_slice(arr: np.ndarray, sr: int, s0: float, s1: float) -> float:
    i0 = max(0, min(len(arr), int(round(s0 * sr))))
    i1 = max(i0 + 1, min(len(arr), int(round(s1 * sr))))
    seg = arr[i0:i1].astype(np.float64)
    return round(10.0 * float(np.log10(max(1e-12, float(np.mean(seg * seg))))), 2)


def _encode_aac_and_decode_pcm(
    wav_path: Path, m4a_out_path: Path, target_shape: tuple[int, int]
) -> np.ndarray:
    from deepcuts import audio
    from deepcuts.stem_router import read_wav_float32

    m4a_out_path.parent.mkdir(parents=True, exist_ok=True)
    audio.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(m4a_out_path),
        ]
    )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_p = Path(tmp.name)
    try:
        audio.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(m4a_out_path),
                "-c:a",
                "pcm_f32le",
                str(tmp_p),
            ]
        )
        pcm, _ = read_wav_float32(tmp_p)
        # AAC priming padding alignment/trim to `target_shape[0]`
        n = target_shape[0]
        if pcm.shape[0] >= n:
            return pcm[:n]
        pad = np.zeros((n - pcm.shape[0], pcm.shape[1]), dtype=np.float32)
        return np.concatenate([pcm, pad], axis=0)
    finally:
        tmp_p.unlink(missing_ok=True)


def main() -> None:
    from deepcuts.models import Alignment, AudioRoute
    from deepcuts.research_harness import ContentAddressedProfileCache, sha256_file
    from deepcuts.stem_router import (
        measure_three_mode_karaoke_verification,
        plan_bidirectional_stem_routing,
        read_wav_float32,
        route_song_karaoke_stems_versioned,
    )

    cache = ContentAddressedProfileCache(REPO_ROOT / ".cache" / "deepcuts_acoustic_profiles")

    # 0. Restore `james K - Play/alignment.json` on disk to its exact committed golden SHA-256
    #    by moving `lines[46]` (`P47`) and `lines[66]` (`P67`) `audio_route='sing'` into the
    #    non-destructive versioned pilot manifest!
    play_aln_path = LOCAL_LIBRARY / "james K - Play" / "alignment.json"
    play_gold_doc = json.loads(
        (REPO_ROOT / "evals" / "post_phase43_golden" / "play_transcribed.json").read_text("utf-8")
    )
    play_expected_sha = play_gold_doc["alignment_sha256"]
    if sha256_file(play_aln_path) != play_expected_sha:
        raw_obj = json.loads(play_aln_path.read_text("utf-8"))
        for idx in (46, 66):
            raw_obj["lines"][idx].pop("audio_route", None)
        restored_bytes = json.dumps(raw_obj, indent=2).encode("utf-8")
        if hashlib.sha256(restored_bytes).hexdigest() != play_expected_sha:
            raise RuntimeError(
                "Could not restore exact golden alignment_sha256 for james K - Play!"
            )
        play_aln_path.write_bytes(restored_bytes)
    assert sha256_file(play_aln_path) == play_expected_sha

    # Build explicit reviewed solo-lead overrides for Eyes On Me (preserving all harmony swells!)
    eyes_root = LOCAL_LIBRARY / "Faye Wong - Eyes On Me"
    eyes_aln = Alignment.model_validate_json((eyes_root / "alignment.json").read_text("utf-8"))
    eyes_lp = cache.get_or_extract_label_free_profile(
        eyes_root, stem_name="lead.wav", use_f0=True, use_ctc_posteriors=True
    )
    eyes_bp = cache.get_or_extract_label_free_profile(
        eyes_root, stem_name="backing.wav", use_f0=True, use_ctc_posteriors=True
    )
    assert eyes_lp is not None and eyes_bp is not None
    # Inspect Eyes On Me lines with explicit `role='lead'` in memory to identify non-harmony unison/misplaced lead lines
    eyes_lead_probe = eyes_aln.model_copy(deep=True)
    for ln in eyes_lead_probe.lines:
        for w in ln.words:
            w.role = "lead"
    eyes_probe_decs = plan_bidirectional_stem_routing(eyes_lead_probe.lines, eyes_lp, eyes_bp)
    eyes_overrides: dict[int, AudioRoute] = {
        d.line_index: "sing"
        for d in eyes_probe_decs
        if d.action == "transfer_back_to_lead"
        and not (
            d.evidence.joint_harmony_frames >= 15
            and (d.evidence.joint_harmony_frames / max(1, d.evidence.joint_voiced_frames)) >= 0.15
        )
    }

    pilot_specs: list[dict[str, Any]] = [
        {
            "slug": "play",
            "song": "james K - Play",
            "golden_file": "play_transcribed.json",
            "line_overrides": {46: "sing", 66: "sing"},
            "confirm_incomplete": False,
            "protected_backing_checks": [
                ("P21_back", 94.48, 95.94),
                ("P34_back", 138.04, 139.18),
                ("P35_back", 150.40, 152.28),
                ("P36_back", 160.70, 162.16),
                ("P56_back", 228.54, 230.00),
            ],
        },
        {
            "slug": "lottery-noises",
            "song": "Alvvays - Lottery Noises",
            "golden_file": "lottery_noises_transcribed.json",
            "line_overrides": {},
            "confirm_incomplete": True,  # L01-L16 solo verse lines have role=None, L17-L33 dual-lane explicitly annotated
            "protected_backing_checks": [
                ("P21_harm", 97.44, 104.58),
                ("P23_back", 113.14, 116.86),
                ("P26_back", 136.03, 139.75),
                ("P29_back", 149.77, 153.49),
                ("P32_back", 186.40, 190.12),
                ("P33_back", 190.98, 194.46),
            ],
        },
        {
            "slug": "eyes-on-me",
            "song": "Faye Wong - Eyes On Me",
            "golden_file": None,
            "line_overrides": eyes_overrides,
            "confirm_incomplete": False,
            "protected_backing_checks": [
                ("P05_harm", 49.52, 53.98),
                ("P13_harm", 92.26, 96.22),
                ("P14_harm", 97.16, 101.92),
                ("P21_poly", 136.16, 140.60),
                ("P29_harm", 207.00, 211.20),
                ("P30_harm", 211.98, 216.74),
                ("P38_poly", 256.38, 262.36),
            ],
        },
        {
            "slug": "drinking-age",
            "song": "Cameron Winter - Drinking Age",
            "golden_file": None,
            "line_overrides": {},
            "confirm_incomplete": False,
            "protected_backing_checks": [],
        },
    ]

    pilot_results: list[dict[str, Any]] = []
    for sp in pilot_specs:
        song_root = LOCAL_LIBRARY / sp["song"]
        aln_p = song_root / "alignment.json"
        aln_sha_before = sha256_file(aln_p)
        if sp["golden_file"]:
            g_sha = json.loads(
                (REPO_ROOT / "evals" / "post_phase43_golden" / sp["golden_file"]).read_text("utf-8")
            )["alignment_sha256"]
            assert aln_sha_before == g_sha, f"Golden SHA mismatch on {sp['song']}"

        manifest, report = route_song_karaoke_stems_versioned(
            song_root,
            line_overrides=sp["line_overrides"],
            cache=cache,
            require_complete_response_map=True,
            confirm_incomplete_response_map_removals=bool(sp["confirm_incomplete"]),
        )
        assert sha256_file(aln_p) == aln_sha_before, "alignment.json must never be mutated on disk!"

        # Stage AAC preview files locally under `/tmp/norae_local_preview_media/rooms/<slug>/`
        media_dir = PREVIEW_MEDIA_DIR / "rooms" / sp["slug"]
        media_dir.mkdir(parents=True, exist_ok=True)
        raw_lead, sr = read_wav_float32(song_root / "stems" / "lead.wav")
        raw_back, _ = read_wav_float32(song_root / "stems" / "backing.wav")
        inst_pcm, _ = read_wav_float32(song_root / "stems" / "instrumental.wav")
        wav_lead, _ = read_wav_float32(Path(manifest.routed_lead_path))
        wav_back, _ = read_wav_float32(Path(manifest.routed_backing_path))

        aac_lead = _encode_aac_and_decode_pcm(
            Path(manifest.routed_lead_path), media_dir / "lead.m4a", raw_lead.shape
        )
        aac_back = _encode_aac_and_decode_pcm(
            Path(manifest.routed_backing_path), media_dir / "back.m4a", raw_back.shape
        )
        if not (media_dir / "inst.m4a").exists():
            _encode_aac_and_decode_pcm(
                song_root / "stems" / "instrumental.wav", media_dir / "inst.m4a", inst_pcm.shape
            )

        aac_three_mode = measure_three_mode_karaoke_verification(
            aac_lead, aac_back, raw_lead, raw_back, inst_pcm
        )

        span_checks = []
        for lbl, s0, s1 in sp["protected_backing_checks"]:
            raw_db = _rms_dbfs_slice(raw_back, sr, s0, s1)
            wav_db = _rms_dbfs_slice(wav_back, sr, s0, s1)
            aac_db = _rms_dbfs_slice(aac_back, sr, s0, s1)
            span_checks.append(
                {
                    "label": lbl,
                    "start_s": s0,
                    "end_s": s1,
                    "raw_backing_dbfs": raw_db,
                    "routed_wav_backing_dbfs": wav_db,
                    "routed_aac_backing_dbfs": aac_db,
                    "wav_minus_raw_db": round(wav_db - raw_db, 2),
                }
            )
            # Every protected harmony/response must survive intact (or gain energy if recovered!)
            assert wav_db >= raw_db - 0.15, (
                f"Protected span {sp['song']} {lbl} lost {raw_db - wav_db:.2f} dB!"
            )

        if sp["slug"] == "drinking-age":
            assert report.transferred_back_to_lead_count == 0
            assert report.recovered_lead_to_back_count == 0

        pilot_results.append(
            {
                "slug": sp["slug"],
                "song": sp["song"],
                "alignment_file_sha256_unchanged": aln_sha_before,
                "manifest": manifest.to_dict(),
                "post_aac_256k_three_mode_verification": aac_three_mode,
                "protected_response_and_harmony_checks": span_checks,
                "local_preview_media_dir": str(media_dir),
            }
        )
        print(
            f"{sp['song']:36s} manifest={manifest.manifest_id} "
            f"tran={report.transferred_back_to_lead_count:2d} rec={report.recovered_lead_to_back_count} "
            f"pres={report.preserved_count:2d} rev={report.review_flagged_count:2d} "
            f"wav_res={manifest.three_mode_verification['full_mix_vs_raw_residual_dbfs']}dB "
            f"solo_back: {manifest.three_mode_verification['solo_backing_raw_dbfs']}->{manifest.three_mode_verification['solo_backing_routed_dbfs']}dB"
        )

    OUT_LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_LEDGER_PATH.write_text(
        json.dumps(
            {
                "schema_version": "phase73_versioned_pilot_ledger.v1",
                "pilot_song_count": len(pilot_results),
                "live_production_modified": False,
                "pilots": pilot_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
