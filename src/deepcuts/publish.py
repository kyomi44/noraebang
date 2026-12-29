"""Safe Studio/live room JSON publishing and live-to-library `ear_verified` reconciliation.

Enforces two permanent production invariants:
1. **Preflight on the Exact Published Room JSON (`Item 1`):** Every outgoing `registry/rooms/<slug>.json`
   payload is built in memory and validated via `run_room_json_preflight` across all versions BEFORE
   touching disk; any blocking `FAIL` (`global_timing_shift`, `intra_lane_overlap`, `unaligned_words`,
   etc.) aborts publishing immediately.
2. **Ear-Verified Live Room Overwrite Protection (`Item 2`):** Refuses to overwrite any live room
   marked `ear_verified` in either `registry/tracks.json` or `registry/rooms/<slug>.json` without an
   explicit `allow_overwrite_ear_verified=True` (`--force-ear-verified`) override, and provides
   non-destructive `sync_live_room_to_library` reconciliation so hand-verified live timings are
   preserved as the source of truth in the local library.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Alignment, compute_alignment_timing_sha256
from deepcuts.preflight import (
    PreflightSongReport,
    alignment_from_room_doc,
    discover_sealed_songs,
    lookup_sealed_song_reason,
    run_registry_preflight,
    run_room_json_preflight,
)
from deepcuts.stages.render import export_studio_room_json, prepared_lines
from deepcuts.stem_router import read_wav_float32
from deepcuts.workspace import SongDir

_CANONICAL_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _validate_rooms_directory_inventory(
    rooms_dir: Path,
    indexed_slugs: set[str],
    *,
    label: str,
    parse_json_objects: bool = False,
) -> None:
    """Enforce zero symlinks, zero subdirectories, and exact `<indexed_slug>.json` filenames."""
    if rooms_dir.is_symlink():
        raise DeepcutsError(
            f"Deploy blocked: {label} rooms directory cannot be a symlink: {rooms_dir}"
        )
    if not rooms_dir.exists():
        return
    if not rooms_dir.is_dir():
        raise DeepcutsError(f"Deploy blocked: {label} rooms path is not a directory: {rooms_dir}")

    expected_filenames = {f"{s}.json" for s in indexed_slugs}
    for dirpath, dirnames, filenames in os.walk(rooms_dir, followlinks=False):
        dp = Path(dirpath)
        for dname in sorted(dirnames):
            sub_p = dp / dname
            rel_sub = sub_p.relative_to(rooms_dir).as_posix()
            if sub_p.is_symlink():
                raise DeepcutsError(
                    f"Deploy blocked by symlinked directory under {label} rooms/: {rel_sub}"
                )
            raise DeepcutsError(
                f"Deploy blocked by nested subdirectory under {label} rooms/: {rel_sub}"
            )
        for fname in sorted(filenames):
            fp = dp / fname
            rel_f = fp.relative_to(rooms_dir).as_posix()
            if fp.is_symlink():
                raise DeepcutsError(
                    f"Deploy blocked by symlink room file under {label} rooms/: {rel_f}"
                )
            if dp != rooms_dir or fname not in expected_filenames:
                raise DeepcutsError(
                    f"Deploy blocked by unlisted or non-canonical file under {label} rooms/: {rel_f}"
                )
            if parse_json_objects:
                try:
                    parsed = json.loads(fp.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise DeepcutsError(
                        f"Corrupt or unreadable {label} room JSON {fp}: {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise DeepcutsError(
                        f"Invalid {label} room JSON payload in {fp}: expected JSON object"
                    )


def slugify_song_title(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.strip().lower()).strip("-")
    return s or "track"


def is_live_room_ear_verified(slug: str, registry_root: Path) -> tuple[bool, str]:
    """Check whether `slug` is marked `ear_verified` in `tracks.json` or `rooms/<slug>.json`."""
    reasons: list[str] = []
    tracks_p = registry_root / "tracks.json"
    if tracks_p.exists():
        try:
            tdoc = json.loads(tracks_p.read_text(encoding="utf-8"))
            for entry in tdoc.get("tracks") or []:
                if (
                    isinstance(entry, dict)
                    and entry.get("slug") == slug
                    and entry.get("ear_verified")
                ):
                    reasons.append(f"{tracks_p.name}[slug={slug!r}].ear_verified=true")
                    break
        except Exception:
            pass

    room_p = registry_root / "rooms" / f"{slug}.json"
    if room_p.exists():
        try:
            rdoc = json.loads(room_p.read_text(encoding="utf-8"))
            meta = rdoc.get("meta") if isinstance(rdoc, dict) else None
            if isinstance(meta, dict) and meta.get("ear_verified"):
                reasons.append(f"rooms/{slug}.json meta.ear_verified=true")
        except Exception:
            pass

    return (bool(reasons), "; ".join(reasons))


def _compute_real_waveform_peaks(wav_path: Path, bins: int = 240) -> list[float] | None:
    if not wav_path.exists():
        return None
    try:
        pcm, _sr = read_wav_float32(wav_path)
        mono = np.max(np.abs(pcm), axis=1) if pcm.ndim == 2 else np.abs(pcm)
        n = len(mono)
        if n == 0:
            return None
        raw: list[float] = []
        for i in range(bins):
            a = int((i * n) / bins)
            b = max(a + 1, int(((i + 1) * n) / bins))
            raw.append(float(np.percentile(mono[a:b], 95)))
        peak = max(max(raw), 1e-6)
        return [round(max(0.02, min(1.0, v / peak)), 3) for v in raw]
    except Exception:
        return None


def build_publishable_room_json(
    song: SongDir,
    cfg: Config,
    *,
    waveform_bins: int = 240,
) -> dict[str, Any]:
    """Build a complete multi-version `registry/rooms/<slug>.json` payload from `song`."""
    room_doc = dict(
        export_studio_room_json(song, cfg, version_key="transcribed", waveform_bins=waveform_bins)
    )
    versions = dict(room_doc.get("versions") or {})  # type: ignore[arg-type]
    if "transcribed" in versions and isinstance(versions["transcribed"], dict):
        versions["transcribed"] = {
            "label": "Transcribed",
            **versions["transcribed"],
        }

    off_aln_path = song.root / "alignment.official.json"
    if off_aln_path.exists() and song.alignment_path.exists():
        off_aln = Alignment.model_validate_json(off_aln_path.read_text(encoding="utf-8"))
        off_lines = [
            ln.model_dump(exclude_none=True) for ln in prepared_lines(song, cfg, alignment=off_aln)
        ]
        versions["official"] = {
            "label": "Official",
            "lines": off_lines,
        }
    versions_out: dict[str, Any] = {}
    for v_key, v_val in versions.items():
        if not isinstance(v_val, dict):
            continue
        v_copy = dict(v_val)
        if isinstance(v_copy.get("lines"), list) and bool(
            (room_doc.get("meta") or {}).get("ear_verified")  # type: ignore[union-attr]
        ):
            v_aln = alignment_from_room_doc({"versions": {v_key: v_copy}}, version_key=v_key)
            v_copy["ear_verified_timing_sha256"] = v_aln.current_timing_sha256()
        versions_out[v_key] = v_copy
    room_doc["versions"] = versions_out

    if song.stems_path.exists():
        stems = song.load_stems()
        inst_peaks = _compute_real_waveform_peaks(stems.instrumental, bins=waveform_bins)
        vox_peaks = _compute_real_waveform_peaks(stems.vocals, bins=waveform_bins)
        if inst_peaks is not None:
            room_doc["instPeaks"] = inst_peaks
        if vox_peaks is not None:
            room_doc["voxPeaks"] = vox_peaks

    return room_doc


def publish_room_from_library(
    song: SongDir,
    cfg: Config,
    *,
    registry_root: Path,
    slug: str | None = None,
    allow_overwrite_ear_verified: bool = False,
    strict_preflight: bool = True,
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
) -> tuple[Path, PreflightSongReport]:
    """Validate and write `registry_root/rooms/<slug>.json` from `song`.

    1. Blocks sealed blind holdout / prospective freeze tracks unconditionally.
    2. Refuses to overwrite an `ear_verified` live room unless `allow_overwrite_ear_verified=True`.
    3. Runs `run_room_json_preflight` on the exact outgoing `room_doc` JSON and blocks on `FAIL`.
    """
    sealed = discover_sealed_songs(evals_root=evals_root, library_root=song.root.parent)
    pub_sealed_reason = lookup_sealed_song_reason(song.name, sealed)
    if pub_sealed_reason is not None:
        raise DeepcutsError(
            f"Refusing to publish sealed track {song.name!r} ({pub_sealed_reason})."
        )

    meta = song.load_meta()
    eff_slug = (slug or slugify_song_title(meta.title)).strip()
    is_ev, ev_reason = is_live_room_ear_verified(eff_slug, registry_root)
    if is_ev and not allow_overwrite_ear_verified:
        raise DeepcutsError(
            f"Refusing to overwrite ear-verified live room {eff_slug!r} ({ev_reason}); "
            "sync live -> library first or pass --force-ear-verified to override explicitly."
        )

    room_doc = build_publishable_room_json(song, cfg)
    report = run_room_json_preflight(
        room_doc,
        song=song,
        library_root=song.root.parent,
        min_uncovered_gap_s=min_uncovered_gap_s,
        evals_root=evals_root,
        sealed_map=sealed,
    )
    if strict_preflight and report.fail_count > 0:
        details = "; ".join(iss.detail for iss in report.issues if iss.severity == "fail")
        raise DeepcutsError(
            f"Preflight blocked publishing {eff_slug!r} ({report.fail_count} FAIL): {details}"
        )

    out_path = registry_root / "rooms" / f"{eff_slug}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(room_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return (out_path, report)


def _format_lrc_from_alignment(aln_lines: list[Any]) -> str:
    rows: list[str] = []
    for ln in aln_lines:
        txt = " ".join(w.text for w in ln.words if w.text).strip()
        ts = ln.anchor if ln.anchor is not None else ln.start
        if ts is not None:
            mm = int(float(ts) // 60)
            ss = float(ts) - mm * 60
            rows.append(f"[{mm:02d}:{ss:05.2f}] {txt}")
        else:
            rows.append(txt)
    return "\n".join(rows) + "\n"


def sync_live_room_to_library(
    song: SongDir,
    *,
    registry_root: Path,
    slug: str,
    backup: bool = True,
    evals_root: Path | None = None,
) -> dict[str, Any]:
    """Treat `registry_root/rooms/<slug>.json` as the source of truth: back up library files
    non-destructively and sync live timings + `ear_verified` status into `song`.
    """
    sealed = discover_sealed_songs(evals_root=evals_root, library_root=song.root.parent)
    sync_sealed_reason = lookup_sealed_song_reason(song.name, sealed)
    if sync_sealed_reason is not None:
        raise DeepcutsError(
            f"Refusing to mutate sealed track {song.name!r} ({sync_sealed_reason})."
        )

    room_p = registry_root / "rooms" / f"{slug}.json"
    if not room_p.exists():
        raise DeepcutsError(f"Live room JSON not found: {room_p}")
    room_doc = json.loads(room_p.read_text(encoding="utf-8"))
    is_ev, _ = is_live_room_ear_verified(slug, registry_root)

    backups_created: list[str] = []
    if backup:
        for fname, bak_name in (
            ("alignment.json", "alignment.pre_live_sync_backup.json"),
            ("alignment.official.json", "alignment.official.pre_live_sync_backup.json"),
            ("lyrics.lrc", "lyrics.pre_live_sync_backup.lrc"),
            ("lyrics.txt", "lyrics.pre_live_sync_backup.txt"),
        ):
            src = song.root / fname
            dst = song.root / bak_name
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
                backups_created.append(str(dst))

    prev_non_vocal: list[tuple[float, float]] = []
    prev_lrc_offset: float | None = None
    if song.alignment_path.exists():
        try:
            old_aln = song.load_alignment()
            prev_non_vocal = list(old_aln.non_vocal_spans or [])
            prev_lrc_offset = old_aln.lrc_offset
        except Exception:
            pass

    versions = room_doc.get("versions") if isinstance(room_doc.get("versions"), dict) else {}
    def_ver = str(room_doc.get("default_lyrics_version") or "transcribed")
    primary_vkey = def_ver if def_ver in versions else None
    primary_aln = alignment_from_room_doc(
        room_doc,
        version_key=primary_vkey,
        ear_verified_override=True if is_ev else None,
    )
    primary_aln.non_vocal_spans = prev_non_vocal
    primary_aln.lrc_offset = prev_lrc_offset
    if is_ev:
        primary_aln.stamp_ear_verified()
    song.save_alignment(primary_aln)

    synced_official = False
    if "official" in versions and primary_vkey != "official":
        off_aln = alignment_from_room_doc(
            room_doc,
            version_key="official",
            ear_verified_override=True if is_ev else None,
        )
        off_aln.non_vocal_spans = prev_non_vocal
        if is_ev:
            off_aln.stamp_ear_verified()
        (song.root / "alignment.official.json").write_text(
            off_aln.model_dump_json(indent=2, exclude_none=True) + "\n",
            encoding="utf-8",
        )
        synced_official = True

    # Ensure primary lyrics file matches synced primary line count & words (e.g. Girls 35 vs 38 lines,
    # Lucre-1 21 bars) while preserving existing raw LRC anchors whenever line counts already match!
    lyr_p = song.lyrics_file()
    lyrics_updated = False
    if lyr_p is not None and lyr_p.exists():
        from deepcuts.stages.lyrics import load_lyrics_file

        cur_lyr = load_lyrics_file(lyr_p, song.lyrics_source())
        cur_words = [[w.text for w in ln.words] for ln in cur_lyr.lines]
        new_words = [[w.text for w in ln.words] for ln in primary_aln.lines]
        if cur_words != new_words:
            if lyr_p.suffix.lower() == ".lrc":
                # Preserve original LRC file as lyrics.official.lrc if absent before updating lyrics.lrc
                off_lrc = song.root / "lyrics.official.lrc"
                if not off_lrc.exists():
                    shutil.copy2(lyr_p, off_lrc)
                lyr_p.write_text(_format_lrc_from_alignment(primary_aln.lines), encoding="utf-8")
            else:
                txt_body = "\n".join(
                    " ".join(w.text for w in ln.words if w.text).strip() for ln in primary_aln.lines
                )
                lyr_p.write_text(txt_body + "\n", encoding="utf-8")
            lyrics_updated = True

    return {
        "song": song.name,
        "slug": slug,
        "ear_verified": primary_aln.ear_verified,
        "ear_verified_timing_sha256": primary_aln.ear_verified_timing_sha256,
        "lines": len(primary_aln.lines),
        "words": sum(len(ln.words) for ln in primary_aln.lines),
        "synced_official": synced_official,
        "lyrics_updated": lyrics_updated,
        "backups_created": backups_created,
    }


def _room_version_timing_hashes(room_doc: dict[str, Any]) -> dict[str, str]:
    """Return `{version_key: canonical_timing_sha256}` across all versions (and primary `lines`)."""
    hashes: dict[str, str] = {}
    versions = room_doc.get("versions")
    if isinstance(versions, dict) and versions:
        for vk in sorted(versions.keys()):
            aln_v = alignment_from_room_doc(
                room_doc, version_key=str(vk), ear_verified_override=False
            )
            hashes[str(vk)] = compute_alignment_timing_sha256(aln_v.lines)
    if isinstance(room_doc.get("lines"), list):
        aln_top = alignment_from_room_doc(room_doc, version_key=None, ear_verified_override=False)
        hashes["__lines__"] = compute_alignment_timing_sha256(aln_top.lines)
    return hashes


def _normalize_ear_verified_override_slugs(
    slugs: Any,
) -> set[str]:
    """Parse and validate an explicit per-slug allowlist; reject blanket wildcards."""
    if slugs is None or slugs is False:
        return set()
    if slugs is True:
        raise DeepcutsError(
            "Blanket ear-verified overwrite is prohibited; pass explicit slug(s) via "
            "allowed_overwrite_ear_verified_slugs / ALLOW_OVERWRITE_EAR_VERIFIED_SLUGS."
        )
    items = [slugs] if isinstance(slugs, str) else list(slugs)
    out: set[str] = set()
    for raw in items:
        for tok in str(raw).split(","):
            s = tok.strip()
            if not s:
                continue
            if s in ("*", "all", "ALL", "1", "true", "TRUE"):
                raise DeepcutsError(
                    f"Blanket ear-verified override token {s!r} is prohibited; name specific room slug(s)."
                )
            out.add(s)
    return out


def verify_registry_deploy_guard(
    registry_root: Path,
    *,
    baseline_registry_root: Path | None = None,
    library_root: Path | None = None,
    allowed_overwrite_ear_verified_slugs: Any = (),
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
    full_acoustic_preflight: bool = False,
) -> dict[str, Any]:
    """Pre-deploy gate for `no-rae-web/scripts/deploy.sh`:

    1. Verifies no outgoing room has a stale/mismatched `ear_verified_timing_sha256`.
    2. When `baseline_registry_root` (e.g. live S3 `registry/` snapshot) is provided, requires
       `baseline_registry_root/tracks.json` to exist (aborting if missing!) and verifies no
       baseline `ear_verified` room was deleted, downgraded, or had any word timing mutated unless
       its exact slug is listed in `allowed_overwrite_ear_verified_slugs`.
    3. Runs `run_registry_preflight` across all room JSONs in `registry_root` and raises `DeepcutsError`
       if any room reports `FAIL`.
    """
    allow_slugs = _normalize_ear_verified_override_slugs(allowed_overwrite_ear_verified_slugs)
    if registry_root.is_symlink():
        raise DeepcutsError(f"Registry root cannot be a symlink: {registry_root}")
    tracks_p = registry_root / "tracks.json"
    if tracks_p.is_symlink():
        raise DeepcutsError(f"Registry tracks.json cannot be a symlink: {tracks_p}")
    if not tracks_p.is_file():
        raise DeepcutsError(f"Registry tracks.json not found: {tracks_p}")
    try:
        tracks_doc = json.loads(tracks_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DeepcutsError(f"Corrupt or unreadable tracks.json in {tracks_p}: {exc}") from exc
    tracks = tracks_doc.get("tracks") if isinstance(tracks_doc, dict) else None
    if not isinstance(tracks, list):
        raise DeepcutsError(f"Invalid tracks.json format in {tracks_p}")

    # 0. Validate canonical slug syntax (`[a-z0-9]+(?:-[a-z0-9]+)*`), non-empty `artist`/`title`,
    #    and reject any symlinks, nested subdirectories, non-`.json` artifacts, or unlisted rooms.
    indexed_out_slugs: set[str] = set()
    for idx_t, t in enumerate(tracks):
        if not isinstance(t, dict):
            raise DeepcutsError(
                f"Invalid tracks.json entry #{idx_t} in {tracks_p}: expected object"
            )
        raw_slug = t.get("slug")
        raw_artist = t.get("artist")
        raw_title = t.get("title")
        if (
            not isinstance(raw_slug, str)
            or raw_slug != raw_slug.strip()
            or not _CANONICAL_SLUG_RE.fullmatch(raw_slug)
        ):
            raise DeepcutsError(
                f"Invalid tracks.json slug {raw_slug!r} at entry #{idx_t} in {tracks_p}: "
                "expected canonical trimmed slug matching [a-z0-9]+(?:-[a-z0-9]+)*"
            )
        if not isinstance(raw_artist, str) or not raw_artist.strip():
            raise DeepcutsError(
                f"Invalid tracks.json entry {raw_slug!r} in {tracks_p}: non-empty string 'artist' is required"
            )
        if not isinstance(raw_title, str) or not raw_title.strip():
            raise DeepcutsError(
                f"Invalid tracks.json entry {raw_slug!r} in {tracks_p}: non-empty string 'title' is required"
            )
        if raw_slug in indexed_out_slugs:
            raise DeepcutsError(
                f"Duplicate track slug {raw_slug!r} in outgoing tracks.json: {tracks_p}"
            )
        indexed_out_slugs.add(raw_slug)

    out_rooms_dir = registry_root / "rooms"
    _validate_rooms_directory_inventory(
        out_rooms_dir, indexed_out_slugs, label="outgoing", parse_json_objects=False
    )

    sealed_map = discover_sealed_songs(evals_root=evals_root, library_root=library_root)

    # Identify grandfathered live permanent holdouts: tracks that were ALREADY live in
    # `baseline_registry_root` before holdouts.json was locked and whose outgoing `tracks.json`
    # entry + `rooms/<slug>.json` bytes are 100% identical to the baseline. Newly added holdouts,
    # modified holdouts (even 1 byte different), or ANY prospective blind-freeze track remain
    # strictly blocked.
    grandfathered_holdout_slugs: set[str] = set()
    grandfathered_holdout_names: set[str] = set()
    if baseline_registry_root is not None and not baseline_registry_root.is_symlink():
        base_tp_pre = baseline_registry_root / "tracks.json"
        if base_tp_pre.is_file() and not base_tp_pre.is_symlink():
            try:
                base_tdoc_pre = json.loads(base_tp_pre.read_text(encoding="utf-8"))
                base_tracks_pre = (
                    base_tdoc_pre.get("tracks") if isinstance(base_tdoc_pre, dict) else None
                )
            except Exception:
                base_tracks_pre = None
            if isinstance(base_tracks_pre, list):
                base_by_slug_pre = {
                    str(bt["slug"]): bt
                    for bt in base_tracks_pre
                    if isinstance(bt, dict) and isinstance(bt.get("slug"), str)
                }
                for t in tracks:
                    slug = str(t["slug"])
                    idx_song_name = f"{str(t['artist']).strip()} - {str(t['title']).strip()}"
                    if lookup_sealed_song_reason(idx_song_name, sealed_map) != "permanent_holdout":
                        continue
                    bt = base_by_slug_pre.get(slug)
                    if bt is None or bt != t:
                        continue
                    out_rp_pre = registry_root / "rooms" / f"{slug}.json"
                    base_rp_pre = baseline_registry_root / "rooms" / f"{slug}.json"
                    if (
                        out_rp_pre.is_file()
                        and not out_rp_pre.is_symlink()
                        and base_rp_pre.is_file()
                        and not base_rp_pre.is_symlink()
                        and out_rp_pre.read_bytes() == base_rp_pre.read_bytes()
                    ):
                        grandfathered_holdout_slugs.add(slug)
                        grandfathered_holdout_names.add(
                            unicodedata.normalize("NFC", idx_song_name).casefold()
                        )

    # 1. Check sealed tracks (NFC + casefold), meta parity, top-level `lines` vs default version parity,
    #    and stale ear_verified_timing_sha256
    stale_hash_violations: list[str] = []
    for t in tracks:
        slug = str(t["slug"])
        t_artist = str(t["artist"]).strip()
        t_title = str(t["title"]).strip()
        idx_song_name = f"{t_artist} - {t_title}"
        idx_sealed_reason = lookup_sealed_song_reason(idx_song_name, sealed_map)
        if idx_sealed_reason is not None and slug not in grandfathered_holdout_slugs:
            raise DeepcutsError(
                f"Deploy blocked: sealed holdout / unverified prospective track {idx_song_name!r} "
                f"({idx_sealed_reason}) cannot be deployed."
            )
        rp = registry_root / "rooms" / f"{slug}.json"
        if rp.is_symlink():
            raise DeepcutsError(f"Deploy blocked: room file cannot be a symlink: {rp}")
        if not rp.exists():
            continue
        try:
            rdoc = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(f"Corrupt or unreadable room JSON {rp}: {exc}") from exc
        if not isinstance(rdoc, dict):
            raise DeepcutsError(f"Invalid room JSON payload in {rp}: expected JSON object")
        rmeta = rdoc.get("meta")
        if rmeta is not None and not isinstance(rmeta, dict):
            raise DeepcutsError(f"Invalid room JSON `meta` in {rp}: expected JSON object")
        if isinstance(rmeta, dict):
            if "artist" in rmeta and unicodedata.normalize(
                "NFC", str(rmeta.get("artist") or "").strip()
            ) != unicodedata.normalize("NFC", t_artist):
                raise DeepcutsError(
                    f"Deploy blocked: {slug} tracks.json artist {t_artist!r} mismatches room meta.artist {rmeta.get('artist')!r}"
                )
            if "title" in rmeta and unicodedata.normalize(
                "NFC", str(rmeta.get("title") or "").strip()
            ) != unicodedata.normalize("NFC", t_title):
                raise DeepcutsError(
                    f"Deploy blocked: {slug} tracks.json title {t_title!r} mismatches room meta.title {rmeta.get('title')!r}"
                )
        v_dict = rdoc.get("versions") if isinstance(rdoc.get("versions"), dict) else {}
        def_ver = str(rdoc.get("default_lyrics_version") or "transcribed")
        if isinstance(rdoc.get("lines"), list) and v_dict:
            if def_ver not in v_dict:
                raise DeepcutsError(
                    f"Deploy blocked: {slug} default_lyrics_version {def_ver!r} missing from versions"
                )
            top_aln = alignment_from_room_doc(rdoc, version_key=None, ear_verified_override=False)
            def_aln = alignment_from_room_doc(
                rdoc, version_key=def_ver, ear_verified_override=False
            )
            if compute_alignment_timing_sha256(top_aln.lines) != compute_alignment_timing_sha256(
                def_aln.lines
            ):
                raise DeepcutsError(
                    f"Deploy blocked: {slug} top-level `lines` word timings diverge from default version {def_ver!r}"
                )
        if (
            isinstance(rmeta, dict)
            and bool(rmeta.get("ear_verified"))
            and isinstance(rmeta.get("ear_verified_timing_sha256"), str)
        ):
            p_vkey = def_ver if def_ver in v_dict else None
            raw_aln = alignment_from_room_doc(rdoc, version_key=p_vkey, ear_verified_override=False)
            if rmeta["ear_verified_timing_sha256"] != raw_aln.current_timing_sha256():
                stale_hash_violations.append(
                    f"{slug}: meta.ear_verified=true does not match ear_verified_timing_sha256"
                )
            if isinstance(rdoc.get("lines"), list):
                top_check_aln = alignment_from_room_doc(
                    rdoc, version_key=None, ear_verified_override=False
                )
                if rmeta["ear_verified_timing_sha256"] != top_check_aln.current_timing_sha256():
                    stale_hash_violations.append(
                        f"{slug}: top-level lines do not match meta.ear_verified_timing_sha256"
                    )
        for v_key, v_entry in sorted(v_dict.items()):
            if isinstance(v_entry, dict) and isinstance(
                v_entry.get("ear_verified_timing_sha256"), str
            ):
                raw_v_aln = alignment_from_room_doc(
                    rdoc, version_key=str(v_key), ear_verified_override=False
                )
                if v_entry["ear_verified_timing_sha256"] != raw_v_aln.current_timing_sha256():
                    stale_hash_violations.append(
                        f"{slug}[{v_key}]: version ear_verified_timing_sha256 is stale"
                    )
    if stale_hash_violations:
        raise DeepcutsError(
            "Deploy blocked by stale ear_verified timing hash(es): "
            + "; ".join(stale_hash_violations)
        )

    # 2. Ear-verified overwrite guard against baseline (live S3) registry
    ev_overwrite_violations: list[str] = []
    baseline_checked = False
    if baseline_registry_root is not None:
        if baseline_registry_root.is_symlink():
            raise DeepcutsError(
                f"Baseline registry root cannot be a symlink: {baseline_registry_root}"
            )
        base_tracks_p = baseline_registry_root / "tracks.json"
        if base_tracks_p.is_symlink():
            raise DeepcutsError(f"Baseline tracks.json cannot be a symlink: {base_tracks_p}")
        if not base_tracks_p.is_file():
            raise DeepcutsError(
                f"Baseline live registry snapshot is missing tracks.json: {base_tracks_p} "
                "(refusing to skip ear-verified overwrite protection)."
            )
        try:
            base_tdoc = json.loads(base_tracks_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(
                f"Corrupt or unreadable baseline tracks.json in {base_tracks_p}: {exc}"
            ) from exc
        base_tracks_list = base_tdoc.get("tracks") if isinstance(base_tdoc, dict) else None
        if not isinstance(base_tracks_list, list):
            raise DeepcutsError(f"Invalid baseline tracks.json format: {base_tracks_p}")
        baseline_checked = True
        indexed_base_slugs: set[str] = set()
        for idx_bt, bt in enumerate(base_tracks_list):
            if not isinstance(bt, dict):
                raise DeepcutsError(
                    f"Invalid baseline tracks.json entry #{idx_bt} in {base_tracks_p}: expected object"
                )
            b_slug_raw = bt.get("slug")
            if (
                not isinstance(b_slug_raw, str)
                or b_slug_raw != b_slug_raw.strip()
                or not _CANONICAL_SLUG_RE.fullmatch(b_slug_raw)
            ):
                raise DeepcutsError(
                    f"Invalid baseline tracks.json slug {b_slug_raw!r} at entry #{idx_bt} in {base_tracks_p}"
                )
            if b_slug_raw in indexed_base_slugs:
                raise DeepcutsError(
                    f"Duplicate track slug {b_slug_raw!r} in baseline tracks.json: {base_tracks_p}"
                )
            indexed_base_slugs.add(b_slug_raw)
        base_rooms_dir = baseline_registry_root / "rooms"
        _validate_rooms_directory_inventory(
            base_rooms_dir, indexed_base_slugs, label="baseline", parse_json_objects=True
        )
        out_by_slug = {str(t["slug"]): t for t in tracks}
        for bt in base_tracks_list:
            slug = str(bt["slug"]).strip()
            slug_allowed = slug in allow_slugs
            base_rp = baseline_registry_root / "rooms" / f"{slug}.json"
            out_rp = registry_root / "rooms" / f"{slug}.json"
            if not base_rp.is_file():
                is_ev_idx, ev_idx_reason = is_live_room_ear_verified(slug, baseline_registry_root)
                if is_ev_idx:
                    ev_overwrite_violations.append(
                        f"{slug}: baseline snapshot is missing ear-verified room file {base_rp} ({ev_idx_reason})"
                    )
                elif not slug_allowed:
                    ev_overwrite_violations.append(
                        f"{slug}: baseline snapshot is missing room file {base_rp} "
                        "(cannot verify whether room meta.ear_verified was true)"
                    )
                continue
            try:
                base_rdoc = json.loads(base_rp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise DeepcutsError(
                    f"Corrupt or unreadable baseline room JSON {base_rp}: {exc}"
                ) from exc
            if not isinstance(base_rdoc, dict):
                raise DeepcutsError(
                    f"Invalid baseline room JSON payload in {base_rp}: expected JSON object"
                )
            is_ev, ev_reason = is_live_room_ear_verified(slug, baseline_registry_root)
            if not is_ev:
                continue
            if slug not in out_by_slug or not out_rp.exists():
                if not slug_allowed:
                    ev_overwrite_violations.append(
                        f"{slug}: ear-verified live room missing in outgoing registry ({ev_reason})"
                    )
                continue
            if not slug_allowed:
                out_rdoc = json.loads(out_rp.read_text(encoding="utf-8"))
                base_hashes = _room_version_timing_hashes(base_rdoc)
                out_hashes = _room_version_timing_hashes(out_rdoc)
                if base_hashes != out_hashes:
                    ev_overwrite_violations.append(
                        f"{slug}: outgoing word timings differ from ear-verified live room ({ev_reason})"
                    )
                out_ev, _ = is_live_room_ear_verified(slug, registry_root)
                if not out_ev:
                    ev_overwrite_violations.append(
                        f"{slug}: ear_verified flag dropped on ear-verified live room ({ev_reason})"
                    )
    if ev_overwrite_violations:
        raise DeepcutsError(
            "Deploy blocked by ear-verified room protection: "
            + "; ".join(ev_overwrite_violations)
            + " (pass ALLOW_OVERWRITE_EAR_VERIFIED_SLUGS=<slug> / --allow-overwrite-ear-verified-slugs <slug> to override specific room(s))."
        )

    # 3. Full room-JSON preflight across outgoing registry.
    #    Every room still undergoes full structural preflight (unaligned words, intra-lane overlaps,
    #    bounds, flat fallbacks, anchor shifts). Expensive local-WAV acoustic checks run on every
    #    new or modified room; rooms byte-identical to `baseline_registry_root` skip redundant WAV
    #    reads unless `full_acoustic_preflight=True`.
    unchanged_live_slugs: set[str] = set()
    if baseline_registry_root is not None and not full_acoustic_preflight:
        for t in tracks:
            slug = str(t["slug"])
            if slug in grandfathered_holdout_slugs:
                continue
            out_rp = registry_root / "rooms" / f"{slug}.json"
            base_rp = baseline_registry_root / "rooms" / f"{slug}.json"
            if (
                out_rp.is_file()
                and base_rp.is_file()
                and out_rp.read_bytes() == base_rp.read_bytes()
            ):
                unchanged_live_slugs.add(slug)

    preflight_payload = run_registry_preflight(
        registry_root,
        library_root=library_root,
        include_sealed=False,
        min_uncovered_gap_s=min_uncovered_gap_s,
        evals_root=evals_root,
        acoustic_skip_slugs=unchanged_live_slugs,
    )
    skipped_sealed_songs = [
        f"{s_row['song']} ({s_row.get('sealed_reason') or 'sealed'})"
        for s_row in preflight_payload["songs"]
        if s_row["status"] == "skipped_sealed"
        and unicodedata.normalize("NFC", str(s_row.get("song") or "")).casefold()
        not in grandfathered_holdout_names
    ]
    if skipped_sealed_songs:
        raise DeepcutsError(
            "Deploy blocked: sealed holdout / unverified prospective room(s) cannot be deployed: "
            + " | ".join(skipped_sealed_songs)
        )
    if int(preflight_payload["summary"]["fail"]) > 0:
        failed_details: list[str] = []
        for s_row in preflight_payload["songs"]:
            if s_row["status"] == "fail":
                fails = [i["detail"] for i in s_row["issues"] if i["severity"] == "fail"]
                failed_details.append(f"{s_row['song']} ({'; '.join(fails)})")
        raise DeepcutsError(
            f"Deploy blocked by room-JSON preflight ({preflight_payload['summary']['fail']} FAIL): "
            + " | ".join(failed_details)
        )

    acoustic_checked_count = max(
        0, int(preflight_payload["summary"]["evaluated"]) - len(unchanged_live_slugs)
    )
    return {
        "ok": True,
        "registry_root": str(registry_root),
        "baseline_checked": baseline_checked,
        "allowed_overwrite_ear_verified_slugs": sorted(allow_slugs),
        "acoustic_checked_count": acoustic_checked_count,
        "acoustic_skipped_unchanged_count": len(unchanged_live_slugs),
        "preflight": preflight_payload,
    }
