#!/usr/bin/env python3
"""Turnkey Unseen-Song Drop, Pre-Inspection Blind Freeze, Post-Freeze Bidirectional Stem Routing,
Dual Vocal-Reconciler Sidecar, and Timestamp-Free Room Preflight Runner.

Enforces an exact 7-step fail-closed execution order (`Traps B1, B2, B3, B4, B6` + `Fixes S1..S5`):
0. Fail-Fast Compute & Export-Arm Guard (`Fix S1`): validates `--export-arm` and rejects non-Modal
   `--compute` (when `_cohere_runner is None`) BEFORE running local Demucs/Roformer separation.
1. Source Resolution & Pre-Ingest Tag Probe (`Trap B6` + `Fix S4`): single audio file, existing
   unverified `SongDir`, or raw folder (e.g. Soulseek album download directory — fails closed when
   `> 1` track is present unless `--title` uniquely matches 1 track by filename stem or embedded
   audio tag title; auto-discovers `<audio_stem>.lrc`/`.txt`). Probes embedded tags via
   `audio.tags(...)` and checks all sealed/holdout/golden/library locks BEFORE `pipe.ingest()`
   ever writes into `library/`.
2. Ingest (`Pipeline.ingest`): creates/resolves `SongDir` without touching any `ear_verified` or
   blind-frozen workspace.
3. Fail-Fast Lyrics & Raw Stem Separation: in `official` mode (without `--asr`), fetches/loads
   lyrics *before* GPU stem separation (`0` GPU seconds burned on `LyricsNotFound`); in `verify` /
   `transcribe` / `--asr` modes, separates stems first and locks `lyrics.lrc`/`lyrics.txt` on disk.
4. Pre-Inspection Multi-Arm Blind Freeze (`freeze_unseen_song(..., cfg=freeze_cfg)`): seals all
   competing arms (`6.2.1A..frontier`) via `O_CREAT | O_EXCL` on raw immutable stems, then exports
   `export_arm` (default `"frontier"`) with `Trap B3` hygiene. Supports safe `--resume-post-freeze`
   (`Fix S2`) to recover Steps 5–7 after an interruption without mutating any sealed freeze file.
5. Post-Freeze Bidirectional Karaoke Stem Routing (`Trap B2` + `Fix S5`): runs
   `route_song_karaoke_stems_versioned(..., confirm_incomplete_response_map_removals=True)`,
   backs up `stems/karaoke.wav` -> `stems/karaoke.raw_roformer.wav`, renders clean bidirectional
   `instrumental.wav + routed_backing.wav` with `NaN/Inf` sanitization, `0.999` browser clipping
   ceiling, and atomic `.tmp.wav` -> `os.replace` to `stems/karaoke.wav`, populates real stem
   waveform `instPeaks`/`voxPeaks` in `out/studio_room.json`, and verifies raw
   `vocals`/`lead`/`backing`/`instrumental` SHA-256s stay 100% bit-identical to `freeze_doc`.
6. Non-Mutating Dual Vocal-Reconciler Sidecar (`vocal_reconciler_audit.json`): runs both
   `reconcile_uncovered_foreground_lead_vocals` and `audit_lyric_discrepancies_with_asr_ctc`
   without mutating `alignment.json` or `out/studio_room.json`.
7. Timestamp-Free Room Preflight (`preflight_report.json`, `Trap B1`): runs
   `run_room_json_preflight(..., include_sealed=True)` and prints a pure, 100% timestamp-free
   JSON summary to stdout (`0` word/line timestamp floats emitted to stdout or stderr!).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tomllib
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".flac", ".mp3", ".wav", ".m4a", ".ogg", ".opus", ".aac"}
)
VALID_LYRICS_MODES: tuple[str, ...] = ("official", "verify", "transcribe")
VALID_COMPUTE_BACKENDS: tuple[str, ...] = ("modal", "local", "auto", "worker", "gcp")
PROTECTED_RAW_STEM_KEYS: tuple[str, ...] = (
    "vocals.wav",
    "lead.wav",
    "backing.wav",
    "instrumental.wav",
)


def _freeze_file_slug(song_name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(song_name or ""))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_str).strip("_")
    return slug or "unseen_song"


def _default_freeze_out_path(song_name: str, evals_root: Path) -> Path:
    slug = _freeze_file_slug(song_name)
    return evals_root / "runs" / "prospective_blind_freeze" / f"{slug}_blind_freeze.json"


def _discover_sidecar_lyrics(audio_file: Path) -> Path | None:
    """Auto-discover `<audio_stem>.lrc` (preferred) or `<audio_stem>.txt` in `audio_file.parent`."""
    parent = audio_file.parent
    if not parent.is_dir():
        return None
    target_stem = unicodedata.normalize("NFC", audio_file.stem).casefold()
    for preferred_ext in (".lrc", ".txt"):
        exact = audio_file.with_suffix(preferred_ext)
        if exact.is_file():
            return exact
        for cand in sorted(parent.iterdir()):
            if (
                cand.is_file()
                and not cand.name.startswith(".")
                and cand.suffix.lower() == preferred_ext
                and unicodedata.normalize("NFC", cand.stem).casefold() == target_stem
            ):
                return cand
    return None


def _is_existing_song_dir(folder: Path) -> bool:
    if not folder.is_dir() or not (folder / "meta.json").is_file():
        return False
    if (folder / "audio.wav").is_file():
        return True
    return any(
        p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS for p in folder.glob("source.*")
    )


def _scan_raw_folder_audio_files(folder: Path) -> list[Path]:
    direct = [
        p
        for p in sorted(folder.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    if direct:
        return direct
    nested: list[Path] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        rel_parts = p.relative_to(folder).parts
        if any(part.startswith(".") or part in ("stems", "_raw", "out") for part in rel_parts):
            continue
        nested.append(p)
    return nested


def _probe_audio_tags_safe(audio_file: Path) -> dict[str, str]:
    from deepcuts import audio

    with contextlib.suppress(Exception):
        raw = audio.tags(audio_file)
        if isinstance(raw, dict):
            return {str(k).lower(): str(v) for k, v in raw.items() if v is not None}
    return {}


def _pick_audio_file(
    folder: Path,
    audio_files: list[Path],
    *,
    title: str | None = None,
) -> Path:
    """Pick a single audio file from `audio_files`, NEVER guessing `audio_files[0]` when `len > 1`.

    Matches `--title` against filename stem, filename, parsed filename title, and embedded audio
    tag `title` (`Fix S4`).
    """
    from deepcuts.errors import DeepcutsError
    from deepcuts.stages.ingest import parse_filename

    if not audio_files:
        raise DeepcutsError(f"No supported audio files found in folder: {folder}")
    if len(audio_files) == 1:
        return audio_files[0]

    track_listing = ", ".join(p.name for p in audio_files[:20])
    if len(audio_files) > 20:
        track_listing += f", ... (+{len(audio_files) - 20} more)"

    if not title or not title.strip():
        raise DeepcutsError(
            f"Raw folder {folder} contains {len(audio_files)} audio tracks ({track_listing}); "
            "refusing to guess! Pass --title <track_title> to uniquely match 1 track or pass "
            "the specific audio file path directly."
        )

    needle = unicodedata.normalize("NFC", title.strip()).casefold()
    tag_titles_by_path: dict[Path, str] = {}
    matches: list[Path] = []
    for p in audio_files:
        stem_norm = unicodedata.normalize("NFC", p.stem).casefold()
        name_norm = unicodedata.normalize("NFC", p.name).casefold()
        t_tags = _probe_audio_tags_safe(p)
        raw_tag_title = str(t_tags.get("title") or "").strip()
        tag_title_norm = (
            unicodedata.normalize("NFC", raw_tag_title).casefold() if raw_tag_title else ""
        )
        tag_titles_by_path[p] = tag_title_norm
        if (
            needle in stem_norm
            or needle in name_norm
            or (tag_title_norm and needle in tag_title_norm)
        ):
            matches.append(p)

    if len(matches) > 1:
        exact_matches = [
            p
            for p in matches
            if unicodedata.normalize("NFC", parse_filename(p.stem)[1]).casefold() == needle
            or (tag_titles_by_path.get(p) == needle)
        ]
        if len(exact_matches) == 1:
            matches = exact_matches

    if not matches:
        raise DeepcutsError(
            f"--title {title!r} matched 0 tracks in {folder} (available: {track_listing})."
        )
    if len(matches) > 1:
        ambig = ", ".join(p.name for p in matches)
        raise DeepcutsError(
            f"--title {title!r} ambiguously matched {len(matches)} tracks in {folder} "
            f"({ambig}); pass a more specific --title or the exact file path."
        )
    return matches[0]


def resolve_input_source(
    source_path: Path,
    *,
    title: str | None = None,
    lyrics_path: Path | None = None,
) -> tuple[str, Path, Path | None]:
    """Resolve `source_path` into `(kind, resolved_target, effective_lyrics_path)` where
    `kind` is `'audio_file'` or `'song_dir'`. Fails closed on empty or ambiguous multi-track folders.
    """
    from deepcuts.errors import DeepcutsError

    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise DeepcutsError(f"Source path does not exist: {src}")

    eff_lyrics: Path | None = None
    if lyrics_path is not None:
        eff_lyrics = Path(lyrics_path).expanduser().resolve()
        if not eff_lyrics.is_file():
            raise DeepcutsError(f"Explicit --lyrics file does not exist: {eff_lyrics}")

    if src.is_file():
        if src.suffix.lower() not in AUDIO_EXTENSIONS:
            raise DeepcutsError(
                f"Unsupported audio file extension {src.suffix!r} for {src.name}; "
                f"expected one of {sorted(AUDIO_EXTENSIONS)}"
            )
        return ("audio_file", src, eff_lyrics or _discover_sidecar_lyrics(src))

    if _is_existing_song_dir(src):
        return ("song_dir", src, eff_lyrics)

    audio_files = _scan_raw_folder_audio_files(src)
    chosen = _pick_audio_file(src, audio_files, title=title)
    return ("audio_file", chosen, eff_lyrics or _discover_sidecar_lyrics(chosen))


def _collect_forbidden_existing_songs(evals_root: Path) -> dict[str, str]:
    """Collect all locked holdouts, sealed prospective tracks, existing blind freezes, and
    committed ear-verified goldens so we refuse to re-freeze or overwrite any of them.
    """
    from deepcuts.preflight import _CanonicalSealedSongMap, discover_sealed_songs

    forbidden = _CanonicalSealedSongMap()
    if not evals_root.exists():
        return forbidden

    # `library_root=None` ensures every holdout, sealed_prospective_tracks entry, and
    # `evals/runs/*/*_blind_freeze.json` song is retained even if later ear-verified in library.
    for s_name, reason in discover_sealed_songs(evals_root=evals_root, library_root=None).items():
        forbidden[s_name] = reason

    for golden_subdir in ("word_clips", "post_golden", "post_phase43_golden"):
        g_dir = evals_root / golden_subdir
        if not g_dir.is_dir():
            continue
        for gp in sorted(g_dir.glob("*.json")):
            try:
                gdoc = json.loads(gp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(gdoc, dict):
                raw_song = gdoc.get("song")
                if (
                    isinstance(raw_song, str)
                    and raw_song.strip()
                    and raw_song.strip() not in forbidden
                ):
                    forbidden[raw_song.strip()] = f"sealed_golden:{golden_subdir}/{gp.name}"
    return forbidden


def _assert_not_forbidden_song(
    candidates: list[str],
    forbidden_map: dict[str, str],
) -> None:
    from deepcuts.errors import DeepcutsError
    from deepcuts.preflight import lookup_sealed_song_reason

    for cand in candidates:
        if not cand or not cand.strip():
            continue
        reason = lookup_sealed_song_reason(cand, forbidden_map)
        if reason is not None:
            raise DeepcutsError(
                f"Refusing to run unseen-song preparation on existing locked/sealed track "
                f"{cand!r} ({reason})."
            )


def _preview_artist_title_for_audio(
    audio_file: Path,
    *,
    artist: str | None,
    title: str | None,
) -> tuple[str, str, dict[str, str]]:
    """Probe embedded audio tags via `deepcuts.audio.tags` BEFORE `pipe.ingest()` touches `library/`."""
    from deepcuts.stages.ingest import parse_filename

    tags = _probe_audio_tags_safe(audio_file)
    guess_artist, guess_title = parse_filename(audio_file.stem)
    eff_artist = (
        artist or tags.get("artist") or tags.get("album_artist") or guess_artist or "Unknown Artist"
    )
    eff_title = title or tags.get("title") or guess_title
    return (eff_artist, eff_title, tags)


def _render_routed_karaoke_mix(
    instrumental_wav: Path,
    routed_backing_wav: Path,
    out_karaoke_wav: Path,
    *,
    peak_ceiling: float = 0.999,
) -> Path:
    """Render `instrumental.wav + routed_backing.wav` into `out_karaoke_wav` (`pcm_f32le`)
    with `NaN/Inf` sanitization, transparent `0.999` browser clipping attenuation, and atomic
    sibling `.tmp.wav` -> `os.replace` (`Fix S5`).
    """
    from deepcuts import audio
    from deepcuts.errors import DeepcutsError
    from deepcuts.stem_router import read_wav_float32, write_wav_float32

    inst_pcm, sr_i = read_wav_float32(instrumental_wav)
    back_pcm, sr_b = read_wav_float32(routed_backing_wav)

    out_karaoke_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mix_wav = out_karaoke_wav.with_name(f".{out_karaoke_wav.stem}.{os.getpid()}.rawmix.tmp.wav")
    tmp_out_wav = out_karaoke_wav.with_name(f".{out_karaoke_wav.stem}.{os.getpid()}.tmp.wav")

    try:
        if sr_i != sr_b:
            audio.mix([instrumental_wav, routed_backing_wav], tmp_mix_wav)
            raw_mixed_pcm, target_sr = read_wav_float32(tmp_mix_wav)
            mixed64 = np.nan_to_num(
                raw_mixed_pcm.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
        else:
            target_sr = sr_i
            c_i = int(inst_pcm.shape[1])
            c_b = int(back_pcm.shape[1])
            target_c = max(c_i, c_b)
            if c_i != target_c:
                if c_i == 1:
                    inst_pcm = np.repeat(inst_pcm, target_c, axis=1)
                else:
                    raise DeepcutsError(
                        f"Incompatible channel counts for karaoke mix: instrumental={c_i}, routed_backing={c_b}"
                    )
            if c_b != target_c:
                if c_b == 1:
                    back_pcm = np.repeat(back_pcm, target_c, axis=1)
                else:
                    raise DeepcutsError(
                        f"Incompatible channel counts for karaoke mix: instrumental={c_i}, routed_backing={c_b}"
                    )

            n_i = int(inst_pcm.shape[0])
            n_b = int(back_pcm.shape[0])
            target_n = max(n_i, n_b)
            if n_i < target_n:
                inst_pcm = np.pad(inst_pcm, ((0, target_n - n_i), (0, 0)))
            if n_b < target_n:
                back_pcm = np.pad(back_pcm, ((0, target_n - n_b), (0, 0)))

            inst64 = np.nan_to_num(inst_pcm.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            back64 = np.nan_to_num(back_pcm.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            mixed64 = np.nan_to_num(inst64 + back64, nan=0.0, posinf=0.0, neginf=0.0)

        peak = float(np.max(np.abs(mixed64))) if mixed64.size > 0 else 0.0
        if peak > peak_ceiling:
            mixed64 = mixed64 * (peak_ceiling / peak)
        mixed = np.nan_to_num(mixed64, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        write_wav_float32(tmp_out_wav, mixed, target_sr)
        os.replace(tmp_out_wav, out_karaoke_wav)
    finally:
        tmp_mix_wav.unlink(missing_ok=True)
        tmp_out_wav.unlink(missing_ok=True)

    return out_karaoke_wav


def _write_studio_room_json_with_real_peaks(song: Any, cfg: Any) -> Path:
    """Write `out/studio_room.json` atomically, populating real decoded stem waveform
    `instPeaks`/`voxPeaks` via `build_publishable_room_json` (`Fix S5`).
    """
    from deepcuts.publish import build_publishable_room_json
    from deepcuts.stages.render import export_studio_room_json

    try:
        room_doc: dict[str, object] = build_publishable_room_json(song, cfg)
    except Exception:
        room_doc = export_studio_room_json(song, cfg)

    out_path: Path = song.out_dir / "studio_room.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_name(f".studio_room.{os.getpid()}.tmp.json")
    try:
        tmp_p.write_text(
            json.dumps(room_doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_p, out_path)
    finally:
        tmp_p.unlink(missing_ok=True)
    return out_path


def _verify_and_load_resumable_freeze(
    song: Any,
    resolved_freeze_out: Path,
    *,
    requested_export_arm: str,
    explicit_requested_export_arm: str | None,
) -> tuple[dict[str, Any], str]:
    """Verify strict fail-closed preconditions for `--resume-post-freeze` (`Fix S2`)."""
    from deepcuts.acoustic_signals import compute_song_stem_sha256s
    from deepcuts.errors import DeepcutsError
    from deepcuts.research_harness import sha256_file

    if not song.root.is_dir() or not song.meta_path.is_file():
        raise DeepcutsError(
            f"--resume-post-freeze requires an existing ingested SongDir: {song.root}"
        )
    if not resolved_freeze_out.is_file():
        raise DeepcutsError(
            f"--resume-post-freeze requires an already-sealed blind freeze JSON: {resolved_freeze_out}"
        )

    oneshot_p = song.root / "alignment.oneshot_snapshot.json"
    draft_p = song.root / "alignment.review_draft_snapshot.json"
    for req_p in (oneshot_p, draft_p, song.alignment_path, song.stems_path):
        if not req_p.is_file():
            raise DeepcutsError(
                f"--resume-post-freeze missing required sealed Step-4 artifact: {req_p}"
            )

    try:
        freeze_doc = json.loads(resolved_freeze_out.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DeepcutsError(
            f"Corrupt or unreadable blind freeze JSON {resolved_freeze_out}: {exc}"
        ) from exc
    if not isinstance(freeze_doc, dict) or not isinstance(
        freeze_doc.get("freeze_payload_sha256"), str
    ):
        raise DeepcutsError(f"Malformed blind freeze JSON at {resolved_freeze_out}")

    rec_sha = freeze_doc["freeze_payload_sha256"]
    core = {k: v for k, v in freeze_doc.items() if k != "freeze_payload_sha256"}
    recomputed_sha = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if recomputed_sha != rec_sha:
        raise DeepcutsError(
            f"Tampered blind freeze payload in {resolved_freeze_out}: "
            f"recorded={rec_sha}, recomputed={recomputed_sha}"
        )

    try:
        draft_doc = json.loads(draft_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DeepcutsError(f"Unreadable {draft_p}: {exc}") from exc
    if not isinstance(draft_doc, dict) or draft_doc.get("freeze_payload_sha256") != rec_sha:
        raise DeepcutsError(
            f"--resume-post-freeze SHA binding mismatch between {draft_p.name} "
            f"({draft_doc.get('freeze_payload_sha256')!r}) and {resolved_freeze_out.name} ({rec_sha!r})"
        )

    aln_obj = song.load_alignment()
    if aln_obj.ear_verified:
        raise DeepcutsError(
            f"Refusing --resume-post-freeze on locked ear_verified song: {song.root}"
        )
    room_p = song.out_dir / "studio_room.json"
    if room_p.is_file():
        try:
            rdoc = json.loads(room_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(f"Unreadable {room_p}: {exc}") from exc
        rmeta = rdoc.get("meta") if isinstance(rdoc, dict) else None
        if isinstance(rmeta, dict) and bool(rmeta.get("ear_verified")):
            raise DeepcutsError(
                f"Refusing --resume-post-freeze on locked ear_verified studio_room.json: {room_p}"
            )

    frozen_stem_shas = dict((freeze_doc.get("pcm_routing") or {}).get("stem_sha256s") or {})
    if not frozen_stem_shas or "vocals.wav" not in frozen_stem_shas:
        raise DeepcutsError(
            f"Missing pcm_routing.stem_sha256s in blind freeze JSON {resolved_freeze_out}"
        )
    live_shas = compute_song_stem_sha256s(song.root)
    for raw_key in PROTECTED_RAW_STEM_KEYS:
        if raw_key in frozen_stem_shas and live_shas.get(raw_key) != frozen_stem_shas[raw_key]:
            raise DeepcutsError(
                f"--resume-post-freeze stem SHA-256 mismatch on {raw_key}: "
                f"frozen={frozen_stem_shas[raw_key]} vs live={live_shas.get(raw_key)}"
            )
    raw_backup = song.stems_dir / "karaoke.raw_roformer.wav"
    if (
        "karaoke.wav" in frozen_stem_shas
        and raw_backup.is_file()
        and sha256_file(raw_backup) != frozen_stem_shas["karaoke.wav"]
    ):
        raise DeepcutsError(
            "--resume-post-freeze karaoke.raw_roformer.wav SHA-256 mismatch against freeze_doc!"
        )

    draft_exported_arm = str(draft_doc.get("exported_arm") or "").strip()
    if (
        draft_exported_arm
        and explicit_requested_export_arm is not None
        and explicit_requested_export_arm != draft_exported_arm
    ):
        raise DeepcutsError(
            f"--resume-post-freeze cannot switch exported arm from {draft_exported_arm!r} "
            f"to {explicit_requested_export_arm!r} without mutating sealed review draft."
        )
    eff_arm = draft_exported_arm or requested_export_arm
    return (freeze_doc, eff_arm)


def _assert_zero_floats_in_summary(obj: Any, path: str = "summary") -> None:
    """Defense-in-depth guard ensuring ZERO floats (no timestamps!) ever appear in stdout JSON."""
    from deepcuts.errors import DeepcutsError

    if isinstance(obj, float):
        raise DeepcutsError(f"Timestamp-free stdout invariant violated: float at {path}={obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_zero_floats_in_summary(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_zero_floats_in_summary(v, f"{path}[{idx}]")


def parse_prepare_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Turnkey unseen-song ingestion, pre-inspection blind freeze, post-freeze bidirectional "
            "stem routing, non-mutating dual vocal-reconciler audit, and timestamp-free preflight."
        )
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Path to a single audio file, an existing unverified SongDir, or a raw track folder.",
    )
    parser.add_argument("--artist", "-a", default=None, help="Override track artist metadata.")
    parser.add_argument(
        "--title",
        "-t",
        default=None,
        help="Override track title (or select 1 track inside a multi-track folder).",
    )
    parser.add_argument("--album", default=None, help="Override album metadata.")
    parser.add_argument(
        "--lyrics",
        "-l",
        type=Path,
        default=None,
        help="Explicit .lrc or .txt lyrics file (auto-discovered next to audio when omitted).",
    )
    parser.add_argument(
        "--lyrics-mode",
        choices=VALID_LYRICS_MODES,
        default="official",
        help="official (fail-fast before GPU!) | verify | transcribe (default: official).",
    )
    parser.add_argument(
        "--asr",
        action="store_true",
        help="Allow WhisperX ASR fallback when official lyrics are unavailable.",
    )
    parser.add_argument(
        "--export-arm",
        default=None,
        help=(
            "Frozen arm to export to Studio alignment.json & studio_room.json "
            "(default: frontier on fresh runs; preserves sealed draft arm on --resume-post-freeze)."
        ),
    )
    parser.add_argument(
        "--freeze-out",
        type=Path,
        default=None,
        help="Explicit destination path for exclusive blind-freeze JSON (must not exist unless --resume-post-freeze).",
    )
    parser.add_argument(
        "--compute",
        choices=VALID_COMPUTE_BACKENDS,
        default=None,
        help="Compute backend for stem separation & alignment (modal | local | auto | worker | gcp).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional deepcuts TOML config path.",
    )
    parser.add_argument(
        "--resume-post-freeze",
        action="store_true",
        help="Resume Steps 5–7 after an already-sealed Step 4 blind freeze without touching sealed files.",
    )
    return parser.parse_args(argv)


def prepare_unseen_song_ear_verify(
    source_path: Path,
    *,
    artist: str | None = None,
    title: str | None = None,
    album: str | None = None,
    lyrics_path: Path | None = None,
    lyrics_mode: str = "official",
    asr_fallback: bool = False,
    export_arm: str | None = None,
    freeze_out: Path | None = None,
    compute: str | None = None,
    config_path: Path | None = None,
    resume_post_freeze: bool = False,
    cfg_override: Any | None = None,
    evals_root: Path | None = None,
    _separate_fn: Callable[[Any], Any] | None = None,
    _align_fn: object | None = None,
    _cohere_runner: object | None = None,
) -> dict[str, Any]:
    """Execute the 7-step turnkey unseen-song ear-verification preparation pipeline."""
    from freeze_unseen_artist_track import (
        FRONTIER_PROSPECTIVE_ARM,
        freeze_unseen_song,
        resolve_export_studio_arm,
        validate_blind_freeze_preconditions,
    )

    from deepcuts.acoustic_signals import compute_song_stem_sha256s
    from deepcuts.config import load_config
    from deepcuts.errors import DeepcutsError, LyricsNotFound
    from deepcuts.pipeline import Pipeline
    from deepcuts.preflight import run_room_json_preflight
    from deepcuts.research_harness import ContentAddressedProfileCache, sha256_file
    from deepcuts.stages.align.islands import extract_vocal_features
    from deepcuts.stages.ingest import parse_filename
    from deepcuts.stages.render import run_render
    from deepcuts.stem_router import route_song_karaoke_stems_versioned
    from deepcuts.vocal_reconciler import (
        audit_lyric_discrepancies_with_asr_ctc,
        reconcile_uncovered_foreground_lead_vocals,
    )
    from deepcuts.workspace import SongDir, slugify

    if lyrics_mode not in VALID_LYRICS_MODES:
        raise DeepcutsError(
            f"Invalid --lyrics-mode {lyrics_mode!r}; expected one of {VALID_LYRICS_MODES}"
        )
    if compute is not None and compute not in VALID_COMPUTE_BACKENDS:
        raise DeepcutsError(
            f"Invalid --compute {compute!r}; expected one of {VALID_COMPUTE_BACKENDS}"
        )

    # Step 0 (`Fix S1`): Validate --export-arm and Modal requirement BEFORE running Demucs/Roformer!
    explicit_requested_export_arm = (
        resolve_export_studio_arm(export_arm) if export_arm is not None else None
    )
    resolved_export_arm = (
        explicit_requested_export_arm
        if explicit_requested_export_arm is not None
        else resolve_export_studio_arm("frontier")
    )
    if not resume_post_freeze and _cohere_runner is None:
        if compute not in (None, "modal", "auto"):
            raise DeepcutsError(
                f"--compute {compute!r} is unsupported for prospective blind freeze without a custom "
                "Cohere runner (Cohere Nano Phase 5.6 requires Modal GPU; use --compute modal or --compute auto)."
            )
        if compute is None and config_path is not None:
            cfg_p = Path(config_path).expanduser().resolve()
            if cfg_p.is_file():
                raw_toml = tomllib.loads(cfg_p.read_text(encoding="utf-8"))
                toml_compute = raw_toml.get("compute")
                if toml_compute not in (None, "modal", "auto"):
                    raise DeepcutsError(
                        f"--config {cfg_p} sets compute={toml_compute!r}, which cannot run prospective "
                        "Cohere Nano blind freeze (use --compute modal or --compute auto)."
                    )

    eff_evals_root = (
        Path(evals_root).expanduser().resolve() if evals_root is not None else (REPO_ROOT / "evals")
    )

    cfg = (
        cfg_override.model_copy(deep=True) if cfg_override is not None else load_config(config_path)
    )
    if compute is not None:
        cfg.compute = compute  # type: ignore[assignment]
    cfg.lyrics.mode = lyrics_mode  # type: ignore[assignment]
    if asr_fallback:
        cfg.lyrics.asr_fallback = True
    cfg.render.video = False

    src_kind, resolved_src, eff_lyrics_path = resolve_input_source(
        source_path, title=title, lyrics_path=lyrics_path
    )

    sealed_resume_snapshots: dict[Path, bytes] = {}

    if resume_post_freeze:
        # ---------------------------------------------------------------------
        # `--resume-post-freeze` (`Fix S2`): Skip Steps 1–4 without touching any
        # sealed freeze/snapshot/alignment file after strict SHA verification!
        # ---------------------------------------------------------------------
        if src_kind == "song_dir":
            song = SongDir(resolved_src)
        else:
            prev_artist, prev_title, _ = _preview_artist_title_for_audio(
                resolved_src, artist=artist, title=title
            )
            song = SongDir(cfg.library_path / slugify(prev_artist, prev_title))
        resolved_freeze_out = (
            Path(freeze_out).expanduser().resolve()
            if freeze_out is not None
            else _default_freeze_out_path(song.name, eff_evals_root)
        )
        freeze_doc, resolved_export_arm = _verify_and_load_resumable_freeze(
            song,
            resolved_freeze_out,
            requested_export_arm=resolved_export_arm,
            explicit_requested_export_arm=explicit_requested_export_arm,
        )
        meta = song.load_meta()
        for sealed_p in (
            resolved_freeze_out,
            song.root / "alignment.oneshot_snapshot.json",
            song.root / "alignment.review_draft_snapshot.json",
            song.root / "cohere_nano_cache.json",
            song.root / "official_provenance.json",
            song.alignment_path,
        ):
            if sealed_p.is_file():
                sealed_resume_snapshots[sealed_p] = sealed_p.read_bytes()
    else:
        # ---------------------------------------------------------------------
        # STEP 1: Source Resolution & Pre-Ingest Tag Probe (`Trap B6` + `Fix S4`)
        # ---------------------------------------------------------------------
        forbidden_songs = _collect_forbidden_existing_songs(eff_evals_root)
        if src_kind == "song_dir":
            existing_sd = SongDir(resolved_src)
            existing_meta = existing_sd.load_meta()
            _assert_not_forbidden_song(
                [existing_sd.name, f"{existing_meta.artist} - {existing_meta.title}"],
                forbidden_songs,
            )
            resolved_freeze_out = (
                Path(freeze_out).expanduser().resolve()
                if freeze_out is not None
                else _default_freeze_out_path(existing_sd.name, eff_evals_root)
            )
            validate_blind_freeze_preconditions(existing_sd.root, resolved_freeze_out)
        else:
            prev_artist, prev_title, probed_tags = _preview_artist_title_for_audio(
                resolved_src, artist=artist, title=title
            )
            cand_slug = slugify(prev_artist, prev_title)
            forbidden_candidates = [cand_slug, f"{prev_artist} - {prev_title}"]
            if (
                probed_tags.get("artist")
                or probed_tags.get("album_artist")
                or probed_tags.get("title")
            ):
                g_art, g_ttl = parse_filename(resolved_src.stem)
                tag_art = (
                    probed_tags.get("artist")
                    or probed_tags.get("album_artist")
                    or g_art
                    or "Unknown Artist"
                )
                tag_ttl = probed_tags.get("title") or g_ttl
                forbidden_candidates.extend([slugify(tag_art, tag_ttl), f"{tag_art} - {tag_ttl}"])
            _assert_not_forbidden_song(forbidden_candidates, forbidden_songs)

            resolved_freeze_out = (
                Path(freeze_out).expanduser().resolve()
                if freeze_out is not None
                else _default_freeze_out_path(cand_slug, eff_evals_root)
            )
            if resolved_freeze_out.exists():
                raise DeepcutsError(
                    f"Refusing to overwrite existing blind freeze file: {resolved_freeze_out}"
                )
            cand_song_dir = cfg.library_path / cand_slug
            if cand_song_dir.exists():
                validate_blind_freeze_preconditions(cand_song_dir, resolved_freeze_out)

        # ---------------------------------------------------------------------
        # STEP 2: Ingest (`Pipeline.ingest`)
        # ---------------------------------------------------------------------
        err_console = Console(stderr=True)
        pipe = Pipeline(cfg, console=err_console)

        if src_kind == "song_dir":
            song = SongDir(resolved_src)
            if not song.audio.is_file():
                src_audio = song.source_file()
                if src_audio is None:
                    raise DeepcutsError(
                        f"SongDir {song.root} is missing both audio.wav and source.*"
                    )
                meta_pre = song.load_meta()
                song = pipe.ingest(
                    str(src_audio),
                    artist=artist or meta_pre.artist,
                    title=title or meta_pre.title,
                    album=album or meta_pre.album,
                )
        else:
            song = pipe.ingest(str(resolved_src), artist=artist, title=title, album=album)

        meta = song.load_meta()
        _assert_not_forbidden_song(
            [song.name, f"{meta.artist} - {meta.title}"],
            forbidden_songs,
        )
        if freeze_out is None:
            resolved_freeze_out = _default_freeze_out_path(song.name, eff_evals_root)
        validate_blind_freeze_preconditions(song.root, resolved_freeze_out)

        # ---------------------------------------------------------------------
        # STEP 3: Lyrics & Raw Stem Separation (Trap B6 Fail-Fast)
        # ---------------------------------------------------------------------
        def _exec_separate(sd_target: SongDir):
            st = _separate_fn(sd_target) if callable(_separate_fn) else pipe.separate(sd_target)
            if not sd_target.stems_path.is_file():
                sd_target.save_stems(st)
            return st

        if lyrics_mode == "official" and not asr_fallback:
            lyr = pipe.lyrics(song, eff_lyrics_path)
            if lyr is None or not lyr.lines:
                raise LyricsNotFound(
                    f"No official lyrics found for {song.name!r} (0 GPU seconds burned). "
                    "Pass --lyrics <path>, --lyrics-mode transcribe, or --asr."
                )
            stems = _exec_separate(song)
        elif lyrics_mode == "official" and asr_fallback:
            lyr = pipe.lyrics(song, eff_lyrics_path)
            stems = _exec_separate(song)
            if lyr is None or not lyr.lines:
                lyr = pipe.asr(song, stems)
        elif lyrics_mode == "verify":
            draft_lyr = pipe.lyrics(song, eff_lyrics_path)
            stems = _exec_separate(song)
            lyr = pipe.gemini_lyrics(song, stems, draft=draft_lyr)
        else:  # lyrics_mode == "transcribe"
            stems = _exec_separate(song)
            if eff_lyrics_path is not None:
                lyr = pipe.lyrics(song, eff_lyrics_path)
            else:
                lyr = pipe.gemini_lyrics(song, stems, draft=None)

        if lyr is None or not lyr.lines or song.lyrics_file() is None:
            raise LyricsNotFound(
                f"Lyrics acquisition produced no valid lines for {song.name!r}; "
                "pass --lyrics <path> or --lyrics-mode transcribe."
            )

        # ---------------------------------------------------------------------
        # STEP 4: Pre-Inspection Multi-Arm Blind Freeze (`Fix S1` cfg propagated)
        # ---------------------------------------------------------------------
        freeze_cfg = cfg.model_copy(deep=True)
        if compute in (None, "modal", "auto"):
            freeze_cfg.compute = "modal"  # type: ignore[assignment]
        freeze_cfg.render.video = False

        with contextlib.redirect_stdout(sys.stderr):
            freeze_doc = freeze_unseen_song(
                song.root,
                resolved_freeze_out,
                export_studio_arm=resolved_export_arm,
                cfg=freeze_cfg,
                quiet=True,
                _align_fn=_align_fn,
                _cohere_runner=_cohere_runner,
            )

    # -------------------------------------------------------------------------
    # STEP 5: Post-Freeze Bidirectional Karaoke Stem Routing (`Trap B2` + `Fix S5`)
    # -------------------------------------------------------------------------
    stems = song.load_stems()
    prof_cache = ContentAddressedProfileCache()
    aln_bytes_post_freeze = song.alignment_path.read_bytes()
    frozen_stem_shas = dict((freeze_doc.get("pcm_routing") or {}).get("stem_sha256s") or {})  # type: ignore[arg-type]

    stem_routing_applied = False
    active_manifest_id: str | None = None
    if (
        stems.lead is not None
        and stems.lead.is_file()
        and stems.backing is not None
        and stems.backing.is_file()
        and stems.instrumental.is_file()
    ):
        raw_karaoke_backup = song.stems_dir / "karaoke.raw_roformer.wav"
        if stems.karaoke.is_file() and not raw_karaoke_backup.exists():
            shutil.copy2(stems.karaoke, raw_karaoke_backup)

        routing_manifest, _routing_report = route_song_karaoke_stems_versioned(
            song.root,
            cache=prof_cache,
            use_ctc_posteriors=True,
            require_complete_response_map=True,
            confirm_incomplete_response_map_removals=True,
        )
        _render_routed_karaoke_mix(
            stems.instrumental,
            Path(routing_manifest.routed_backing_path),
            stems.karaoke,
        )
        stem_routing_applied = True
        active_manifest_id = routing_manifest.manifest_id

        if song.alignment_path.read_bytes() != aln_bytes_post_freeze:
            raise DeepcutsError("Trap B2 violation: stem routing mutated alignment.json on disk!")

        if "karaoke.wav" in frozen_stem_shas and raw_karaoke_backup.is_file():
            backup_sha = sha256_file(raw_karaoke_backup)
            if backup_sha != frozen_stem_shas["karaoke.wav"]:
                raise DeepcutsError(
                    "Trap B2 violation: karaoke.raw_roformer.wav SHA-256 does not match "
                    "pre-routing frozen karaoke.wav!"
                )

    run_render(song, stems, cfg)
    room_json_path = _write_studio_room_json_with_real_peaks(song, cfg)

    live_stem_shas = compute_song_stem_sha256s(song.root)
    for raw_key in PROTECTED_RAW_STEM_KEYS:
        if raw_key in frozen_stem_shas and live_stem_shas.get(raw_key) != frozen_stem_shas[raw_key]:
            raise DeepcutsError(
                f"Trap B2 raw stem immutability violated on {raw_key}: "
                f"frozen={frozen_stem_shas[raw_key]} vs live={live_stem_shas.get(raw_key)}"
            )
    raw_stem_shas_preserved = all(
        live_stem_shas.get(k) == frozen_stem_shas[k]
        for k in PROTECTED_RAW_STEM_KEYS
        if k in frozen_stem_shas
    )

    # -------------------------------------------------------------------------
    # STEP 6: Non-Mutating Dual Vocal-Reconciler Sidecar (Trap B6)
    # -------------------------------------------------------------------------
    aln_bytes_before_reconciler = song.alignment_path.read_bytes()
    room_bytes_before_reconciler = room_json_path.read_bytes()

    exported_aln = song.load_alignment()
    cohere_cache_path = song.root / "cohere_nano_cache.json"
    asr_doc: dict[str, Any] | None = None
    if cohere_cache_path.is_file():
        cache_payload = json.loads(cohere_cache_path.read_text(encoding="utf-8"))
        full_song_doc = cache_payload.get("full_song") if isinstance(cache_payload, dict) else None
        if isinstance(full_song_doc, dict):
            raw_asr = full_song_doc.get("cohere_verbatim_asr_10ms")
            if isinstance(raw_asr, dict):
                asr_doc = raw_asr

    routed_prof = prof_cache.get_or_extract_label_free_profile(
        song.root,
        stem_name=exported_aln.stem,
        use_f0=True,
        use_ctc_posteriors=True,
    )
    lead_lvl_db: list[float] | None = None
    back_lvl_db: list[float] | None = None
    stem_fs = 0.05
    if (
        stems.lead is not None
        and stems.lead.is_file()
        and stems.backing is not None
        and stems.backing.is_file()
    ):
        lf_rec = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
        bf_rec = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
        lead_lvl_db, back_lvl_db, stem_fs = lf_rec.levels_db, bf_rec.levels_db, lf_rec.frame_s

    uncov_res = reconcile_uncovered_foreground_lead_vocals(
        [ln.model_copy(deep=True) for ln in exported_aln.lines],
        routed_prof,
        lead_levels_db=lead_lvl_db,
        backing_levels_db=back_lvl_db,
        stem_frame_s=stem_fs,
        asr_doc=asr_doc,
    )
    disc_res = audit_lyric_discrepancies_with_asr_ctc(
        [ln.model_copy(deep=True) for ln in exported_aln.lines],
        routed_prof,
        asr_doc,
        apply_high_confidence_repairs=False,
    )

    reconciler_audit_path = song.root / "vocal_reconciler_audit.json"
    reconciler_doc = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "song": song.name,
        "artist": meta.artist,
        "title": meta.title,
        "exported_studio_arm": resolved_export_arm,
        "alignment_mutated": False,
        "uncovered_vocal_suggestions_count": len(uncov_res.inserted_lines),
        "uncovered_vocal_suggestions": [
            dataclasses.asdict(rec) for rec in uncov_res.inserted_lines
        ],
        "lyric_discrepancy_flags_count": len(disc_res.suggestions),
        "lyric_discrepancy_auto_repair_tier_count": sum(
            1 for s in disc_res.suggestions if s.confidence_tier == "auto_repair"
        ),
        "lyric_discrepancy_suggestions": [dataclasses.asdict(s) for s in disc_res.suggestions],
    }
    reconciler_audit_path.write_text(
        json.dumps(reconciler_doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if song.alignment_path.read_bytes() != aln_bytes_before_reconciler:
        raise DeepcutsError("Vocal reconciler sidecar unexpectedly mutated alignment.json!")
    if room_json_path.read_bytes() != room_bytes_before_reconciler:
        raise DeepcutsError("Vocal reconciler sidecar unexpectedly mutated studio_room.json!")

    # -------------------------------------------------------------------------
    # STEP 7: Timestamp-Free Room Preflight Report (Trap B1)
    # -------------------------------------------------------------------------
    preflight_rep = run_room_json_preflight(
        room_json_path,
        song=song,
        library_root=cfg.library_path,
        include_sealed=True,
        evals_root=eff_evals_root,
    )
    preflight_report_path = song.root / "preflight_report.json"
    preflight_report_path.write_text(
        json.dumps(preflight_rep.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Verify byte-for-byte immutability of all sealed artifacts across `--resume-post-freeze`
    for sealed_p, orig_bytes in sealed_resume_snapshots.items():
        if not sealed_p.is_file() or sealed_p.read_bytes() != orig_bytes:
            raise DeepcutsError(
                f"--resume-post-freeze immutability invariant violated on sealed file: {sealed_p}"
            )

    frozen_arms_obj = freeze_doc.get("frozen_arms")
    arms_sealed_count = len(frozen_arms_obj) if isinstance(frozen_arms_obj, dict) else 0

    summary: dict[str, Any] = {
        "status": "READY_FOR_EAR_VERIFICATION",
        "resumed_post_freeze": bool(resume_post_freeze),
        "song": song.name,
        "song_dir": str(song.root),
        "studio_room_json": str(room_json_path),
        "serve_command": f"uv run deepcuts serve {shlex.quote(song.name)}",
        "exported_studio_arm": resolved_export_arm,
        "frontier_prospective_arm": str(
            freeze_doc.get("frontier_prospective_arm", FRONTIER_PROSPECTIVE_ARM)
        ),
        "freeze_path": str(resolved_freeze_out),
        "freeze_payload_sha256": str(freeze_doc["freeze_payload_sha256"]),
        "arms_sealed": int(arms_sealed_count),
        "line_count": int(freeze_doc["line_count"]),  # type: ignore[arg-type]
        "word_count": int(freeze_doc["word_count"]),  # type: ignore[arg-type]
        "stem_routing_applied": bool(stem_routing_applied),
        "active_stem_routing_manifest_id": active_manifest_id,
        "raw_stem_shas_preserved": bool(raw_stem_shas_preserved),
        "reconciler_audit_json": str(reconciler_audit_path),
        "reconciler_uncovered_suggestions": int(len(uncov_res.inserted_lines)),
        "reconciler_lyric_discrepancy_flags": int(len(disc_res.suggestions)),
        "preflight_report_json": str(preflight_report_path),
        "preflight_status": str(preflight_rep.status),
        "preflight_fail_count": int(preflight_rep.fail_count),
        "preflight_warn_count": int(preflight_rep.warn_count),
    }
    _assert_zero_floats_in_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ns = parse_prepare_cli_args(argv)
    return prepare_unseen_song_ear_verify(
        ns.source,
        artist=ns.artist,
        title=ns.title,
        album=ns.album,
        lyrics_path=ns.lyrics,
        lyrics_mode=ns.lyrics_mode,
        asr_fallback=bool(ns.asr),
        export_arm=ns.export_arm,
        freeze_out=ns.freeze_out,
        compute=ns.compute,
        config_path=ns.config,
        resume_post_freeze=bool(ns.resume_post_freeze),
    )


if __name__ == "__main__":
    main()
