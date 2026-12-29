"""Pre-publish health, global-shift, and uncovered-singing preflight gate (`deepcuts preflight`).

Audits BOTH local library `alignment.json` tracks AND published/staged Studio room JSON payloads
(`registry/rooms/<slug>.json`, checking every version in `versions` as well as top-level `lines`).

Catches:
- Whole-track timing shifts (`>= 3.0s` `FAIL [global_timing_shift]`, `1.5–3.0s` `WARN [moderate_timing_shift]`)
  and multi-line stanza shifts (`>= 2.0s` `WARN`, `>= 6.5s` `FAIL [stanza_timing_shift]`).
- Uncovered singing stretches (`>= 2.3s`), including quiet (`-30..-40 dB`) backing-only vocal spans,
  acoustically triaged into `likely_untranscribed_singing` (`WARN`),
  `wordless_vocal_or_backing_pad` (`INFO`), and `crowd_or_nonvocal_bleed` (`INFO`).
- Structural publish-readiness defects (`unaligned_words`, `invalid_word_interval`,
  `out_of_bounds_timestamps`, `intra_lane_overlap`, `flat_fallback_lines`).

Strict Guardrails:
- Sealed holdouts (`evals/holdouts.json`) and unverified prospective blind-freeze tracks
  (`evals/runs/*/*_blind_freeze.json`) are automatically skipped/blocked unless `include_sealed=True`.
- Mathematically invariant to editorial `role` (`lead | backing`), `audio_route` (`auto | sing | keep`),
  and `singer_attribution.json` sidecars.
- Completely decoupled from frozen selector/refiner code hashes.
"""

from __future__ import annotations

import array
import concurrent.futures
import contextlib
import json
import math
import statistics
import subprocess
import unicodedata
import wave
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from deepcuts.errors import DeepcutsError
from deepcuts.evals import (
    _is_lead_globally_gutted,
    _mask_non_vocal_frames,
    check_late_line_onsets,
    check_uncovered_vocals,
    load_holdout_songs,
)
from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
from deepcuts.models import Alignment, Line, Word, compute_alignment_timing_sha256
from deepcuts.stages.align.coarse import estimate_lrc_island_offset
from deepcuts.stages.align.islands import (
    Island,
    VocalFeatures,
    _swift_f0_track,
    compute_onset_strength,
    compute_soft_sbr_weights,
    detect_islands,
    fuse_activity,
)
from deepcuts.stages.align.prosody import flat_fallback_reason
from deepcuts.stages.lyrics import load_lyrics_file
from deepcuts.workspace import SongDir

PreflightSeverity = Literal["fail", "warn", "info"]
UncoveredCategory = Literal[
    "likely_untranscribed_singing",
    "wordless_vocal_or_backing_pad",
    "crowd_or_nonvocal_bleed",
]
PreflightStatus = Literal["pass", "warn", "fail", "skipped_sealed", "skipped_unaligned"]


@dataclass(frozen=True)
class PreflightIssue:
    code: str
    severity: PreflightSeverity
    detail: str
    line_index: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    version: str | None = None


@dataclass(frozen=True)
class UncoveredStretchReport:
    start_s: float
    end_s: float
    duration_s: float
    category: UncoveredCategory
    vocals_db: float
    lead_db: float | None
    backing_db: float | None
    voiced_frac: float
    f0_iqr_st: float
    level_std_db: float
    mean_zcr_hz: float
    mean_sbr: float
    prev_line: str
    next_line: str


@dataclass
class PreflightSongReport:
    song: str
    artist: str = ""
    title: str = ""
    source_kind: str = "library"
    source_path: str | None = None
    checked_versions: list[str] = field(default_factory=list)
    status: PreflightStatus = "pass"
    ear_verified: bool = False
    sealed_reason: str | None = None
    line_count: int = 0
    word_count: int = 0
    first_line_start_s: float | None = None
    first_lrc_anchor_s: float | None = None
    recorded_lrc_offset_s: float | None = None
    estimated_lrc_offset_s: float | None = None
    median_anchor_shift_s: float | None = None
    in_vocal_line_share: float | None = None
    uncovered_stretches: list[UncoveredStretchReport] = field(default_factory=list)
    issues: list[PreflightIssue] = field(default_factory=list)

    @property
    def fail_count(self) -> int:
        return sum(1 for iss in self.issues if iss.severity == "fail")

    @property
    def warn_count(self) -> int:
        return sum(1 for iss in self.issues if iss.severity == "warn")

    @property
    def likely_missing_lyric_stretches(self) -> int:
        return sum(
            1 for s in self.uncovered_stretches if s.category == "likely_untranscribed_singing"
        )

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["fail_count"] = self.fail_count
        doc["warn_count"] = self.warn_count
        doc["likely_missing_lyric_stretches"] = self.likely_missing_lyric_stretches
        return doc


def canonical_sealed_song_key(name: str) -> str:
    """Return NFC-normalized, whitespace-trimmed, casefolded canonical key for sealed song lookup."""
    return unicodedata.normalize("NFC", str(name or "").strip()).casefold()


class _CanonicalSealedSongMap(dict[str, str]):
    """`dict[str, str]` preserving display keys while matching lookups under NFC + `casefold()`."""

    def __init__(self) -> None:
        super().__init__()
        self._canon_to_reason: dict[str, str] = {}

    def __setitem__(self, key: str, value: str) -> None:
        ck = canonical_sealed_song_key(key)
        if ck not in self._canon_to_reason:
            super().__setitem__(unicodedata.normalize("NFC", str(key).strip()), value)
            self._canon_to_reason[ck] = value

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return canonical_sealed_song_key(key) in self._canon_to_reason

    def __getitem__(self, key: str) -> str:
        ck = canonical_sealed_song_key(key)
        if ck in self._canon_to_reason:
            return self._canon_to_reason[ck]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        ck = canonical_sealed_song_key(key)
        return self._canon_to_reason.get(ck, default)


def lookup_sealed_song_reason(
    name: str,
    sealed_map: Mapping[str, str],
) -> str | None:
    """Look up `name` in `sealed_map` using NFC + `casefold()` even when `sealed_map` is a plain `dict`."""
    if not name or not name.strip():
        return None
    if isinstance(sealed_map, _CanonicalSealedSongMap):
        return sealed_map.get(name)
    target = canonical_sealed_song_key(name)
    for k, v in sealed_map.items():
        if canonical_sealed_song_key(k) == target:
            return v
    return None


def _is_library_song_ear_verified(library_root: Path | None, song_name: str) -> bool:
    if library_root is None or not library_root.is_dir():
        return False
    exact_aln = library_root / song_name / "alignment.json"
    candidates: list[Path] = []
    if exact_aln.is_file():
        candidates.append(exact_aln)
    else:
        target_ck = canonical_sealed_song_key(song_name)
        for d in sorted(library_root.iterdir()):
            if d.is_dir() and canonical_sealed_song_key(d.name) == target_ck:
                ap = d / "alignment.json"
                if ap.is_file():
                    candidates.append(ap)
                break
    for aln_p in candidates:
        try:
            aln_doc = json.loads(aln_p.read_text(encoding="utf-8"))
            if isinstance(aln_doc, dict) and bool(aln_doc.get("ear_verified")):
                return True
        except Exception:
            continue
    return False


def discover_sealed_songs(
    *,
    evals_root: Path | None = None,
    library_root: Path | None = None,
) -> dict[str, str]:
    """Return `{song_dir_name: reason}` for permanent blind holdouts and active unverified
    prospective blind-freeze tracks, validating JSON schemas fail-closed and matching under
    `NFC + casefold()`.
    """
    ev_root = evals_root or (Path(__file__).resolve().parents[2] / "evals")
    sealed = _CanonicalSealedSongMap()

    holdouts_p = ev_root / "holdouts.json"
    if holdouts_p.exists():
        try:
            hdoc = json.loads(holdouts_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(
                f"Corrupt or unreadable holdouts.json: {holdouts_p}: {exc}"
            ) from exc
        if not isinstance(hdoc, dict) or not isinstance(hdoc.get("holdouts"), list):
            raise DeepcutsError(
                f"Invalid holdouts.json schema in {holdouts_p}: "
                "expected JSON object with 'holdouts' list."
            )
        for idx_h, entry in enumerate(hdoc["holdouts"]):
            if isinstance(entry, str):
                h_raw = entry
            elif isinstance(entry, dict) and isinstance(entry.get("song"), str):
                h_raw = entry["song"]
            else:
                raise DeepcutsError(
                    f"Invalid holdouts entry #{idx_h} in {holdouts_p}: "
                    f"expected non-empty 'song' string, got {entry!r}"
                )
            if not h_raw.strip():
                raise DeepcutsError(
                    f"Invalid empty holdout song name at entry #{idx_h} in {holdouts_p}"
                )
            sealed[h_raw.strip()] = "permanent_holdout"
        for h_loaded in sorted(load_holdout_songs(ev_root)):
            if h_loaded.strip():
                sealed[h_loaded.strip()] = "permanent_holdout"

    manifest_p = ev_root / "sealed_prospective_tracks.json"
    if manifest_p.exists():
        try:
            mdoc = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(
                f"Corrupt or unreadable sealed prospective manifest: {manifest_p}: {exc}"
            ) from exc
        if not isinstance(mdoc, dict) or not isinstance(mdoc.get("prospective_tracks"), list):
            raise DeepcutsError(
                f"Invalid sealed prospective manifest schema in {manifest_p}: "
                "expected JSON object with 'prospective_tracks' list."
            )
        for s_raw in mdoc["prospective_tracks"]:
            if not isinstance(s_raw, str) or not s_raw.strip():
                raise DeepcutsError(
                    f"Invalid prospective_tracks entry in {manifest_p}: "
                    f"expected non-empty string, got {s_raw!r}"
                )
            s_name = unicodedata.normalize("NFC", s_raw.strip())
            if s_name in sealed:
                continue
            if not _is_library_song_ear_verified(library_root, s_name):
                sealed[s_name] = "prospective_blind_freeze:manifest"

    runs_dir = ev_root / "runs"
    if runs_dir.exists():
        for freeze_p in sorted(runs_dir.glob("*/*_blind_freeze.json")):
            try:
                fdoc = json.loads(freeze_p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise DeepcutsError(
                    f"Corrupt or unreadable blind freeze JSON {freeze_p}: {exc}"
                ) from exc
            if not isinstance(fdoc, dict):
                raise DeepcutsError(
                    f"Invalid blind freeze JSON payload in {freeze_p}: expected JSON object."
                )
            raw_song = fdoc.get("song") if "song" in fdoc else fdoc.get("song_name")
            if not isinstance(raw_song, str) or not raw_song.strip():
                raise DeepcutsError(
                    f"Blind freeze JSON {freeze_p} missing non-empty string 'song'."
                )
            s_name = unicodedata.normalize("NFC", raw_song.strip())
            if s_name in sealed:
                continue
            if not _is_library_song_ear_verified(library_root, s_name):
                sealed[s_name] = f"prospective_blind_freeze:{freeze_p.parent.name}"
    return sealed


def alignment_from_room_doc(
    room_doc: dict[str, Any],
    *,
    version_key: str | None = None,
    ear_verified_override: bool | None = None,
) -> Alignment:
    """Convert a Studio/live room JSON (`registry/rooms/<slug>.json`) into an `Alignment`."""
    if not isinstance(room_doc, dict):
        raise DeepcutsError("Room JSON payload must be a JSON object.")
    meta = room_doc.get("meta") if isinstance(room_doc.get("meta"), dict) else {}
    raw_lines: Any = None
    if version_key is not None:
        versions = room_doc.get("versions")
        if not isinstance(versions, dict) or version_key not in versions:
            raise DeepcutsError(f"Room JSON missing version {version_key!r}")
        v_obj = versions[version_key]
        raw_lines = v_obj.get("lines") if isinstance(v_obj, dict) else None
    else:
        raw_lines = room_doc.get("lines")
        if raw_lines is None and isinstance(room_doc.get("versions"), dict):
            def_ver = str(room_doc.get("default_lyrics_version") or "transcribed")
            v_obj = room_doc["versions"].get(def_ver) or next(
                iter(room_doc["versions"].values()), None
            )
            if isinstance(v_obj, dict):
                raw_lines = v_obj.get("lines")

    if not isinstance(raw_lines, list):
        raise DeepcutsError("Room JSON contains no valid `lines` array.")

    parsed_lines: list[Line] = []
    for raw_ln in raw_lines:
        if not isinstance(raw_ln, dict):
            raise DeepcutsError("Room JSON `lines` entries must be JSON objects.")
        raw_words = raw_ln.get("words")
        if raw_words is not None and not isinstance(raw_words, list):
            raise DeepcutsError("Room JSON line `words` must be a JSON array.")
        raw_stanza = raw_ln.get("stanza")
        if raw_stanza is None or raw_stanza == "":
            stanza_val = 0
        elif isinstance(raw_stanza, bool):
            raise DeepcutsError("Room JSON line `stanza` must be an integer.")
        else:
            try:
                stanza_f = float(raw_stanza)
                if not math.isfinite(stanza_f) or int(stanza_f) != stanza_f:
                    raise ValueError("non-integer stanza")
                stanza_val = int(stanza_f)
            except (TypeError, ValueError) as exc:
                raise DeepcutsError(f"Invalid room JSON line `stanza`: {raw_stanza!r}") from exc
        try:
            words: list[Word] = []
            for rw in raw_words or []:
                if not isinstance(rw, dict):
                    raise DeepcutsError("Room JSON `words` entries must be JSON objects.")
                raw_txt = rw.get("text")
                words.append(
                    Word(
                        text="" if raw_txt is None else str(raw_txt),
                        start=rw.get("start"),
                        end=rw.get("end"),
                        confidence=rw.get("confidence"),
                        role=rw.get("role") if rw.get("role") in ("lead", "backing") else None,
                        audio_route=(
                            rw.get("audio_route")
                            if rw.get("audio_route") in ("auto", "sing", "keep")
                            else None
                        ),
                        acoustic_lane=rw.get("acoustic_lane"),
                        provenance=rw.get("provenance"),
                    )
                )
            parsed_lines.append(
                Line(
                    words=words,
                    anchor=raw_ln.get("anchor"),
                    anchor_end=raw_ln.get("anchor_end"),
                    stanza=stanza_val,
                    role=raw_ln.get("role") if raw_ln.get("role") in ("lead", "backing") else None,
                    audio_route=(
                        raw_ln.get("audio_route")
                        if raw_ln.get("audio_route") in ("auto", "sing", "keep")
                        else None
                    ),
                    review_uncertain=raw_ln.get("review_uncertain"),
                    review_reason=raw_ln.get("review_reason"),
                    review_disagreement_ms=raw_ln.get("review_disagreement_ms"),
                )
            )
        except DeepcutsError:
            raise
        except Exception as exc:
            raise DeepcutsError(f"Invalid room JSON timing payload: {exc}") from exc

    default_ver = str(room_doc.get("default_lyrics_version") or "transcribed")
    v_meta_sha: str | None = None
    if version_key is not None and isinstance(room_doc.get("versions"), dict):
        v_entry = room_doc["versions"].get(version_key)
        if isinstance(v_entry, dict) and isinstance(v_entry.get("ear_verified_timing_sha256"), str):
            v_meta_sha = str(v_entry["ear_verified_timing_sha256"])
    if (
        v_meta_sha is None
        and (version_key is None or version_key == default_ver)
        and isinstance(meta.get("ear_verified_timing_sha256"), str)
    ):
        v_meta_sha = str(meta["ear_verified_timing_sha256"])

    ev = (
        ear_verified_override
        if ear_verified_override is not None
        else bool(meta.get("ear_verified"))
    )
    if (
        ev
        and v_meta_sha is not None
        and v_meta_sha != compute_alignment_timing_sha256(parsed_lines)
    ):
        ev = False
        v_meta_sha = None

    return Alignment(
        lines=parsed_lines,
        aligner=str(meta.get("aligner") or "room_json"),
        stem=str(meta.get("stem") or "vocals.wav"),
        strategy=str(meta.get("strategy") or "room_json"),
        ear_verified=ev,
        ear_verified_at=(
            str(meta["ear_verified_date"]) if (ev and meta.get("ear_verified_date")) else None
        ),
        ear_verified_timing_sha256=v_meta_sha if ev else None,
    )


def resolve_library_song_for_room(
    room_doc: dict[str, Any],
    library_root: Path | None,
) -> SongDir | None:
    if library_root is None or not library_root.exists():
        return None
    meta = room_doc.get("meta") if isinstance(room_doc.get("meta"), dict) else {}
    artist = str(meta.get("artist") or "").strip()
    title = str(meta.get("title") or "").strip()
    if not artist or not title:
        return None
    exact = library_root / f"{artist} - {title}"
    if exact.is_dir() and (exact / "meta.json").exists():
        return SongDir(exact)
    target = f"{artist} - {title}".lower()
    for d in sorted(library_root.iterdir()):
        if not d.is_dir() or not (d / "meta.json").exists():
            continue
        if d.name.lower() == target:
            return SongDir(d)
        try:
            sd = SongDir(d)
            sm = sd.load_meta()
            if (
                sm.artist.strip().lower() == artist.lower()
                and sm.title.strip().lower() == title.lower()
            ):
                return sd
        except Exception:
            continue
    return None


def _mean_power_db_slice(levels_db: list[float], frame_s: float, s0: float, s1: float) -> float:
    if not levels_db or frame_s <= 0.0:
        return -100.0
    n = len(levels_db)
    fa = max(0, min(n - 1, int(math.floor(s0 / frame_s))))
    fb = max(fa + 1, min(n, int(math.ceil(s1 / frame_s))))
    lin = [10.0 ** (max(-100.0, float(levels_db[f])) / 10.0) for f in range(fa, fb)]
    return round(10.0 * math.log10(max(1e-12, sum(lin) / len(lin))), 2)


def _extract_raw_lrc_anchors(song: SongDir | None, lines: list[Line]) -> list[float | None]:
    """Load raw unshifted LRC line anchors from matching `.lrc` files in `song` when line counts
    match (supporting both `transcribed` and `official` room versions), falling back to `line.anchor`.
    """
    if song is not None and song.root.exists():
        candidates: list[Path] = []
        primary = song.lyrics_file()
        if primary is not None and primary.exists() and primary.suffix.lower() == ".lrc":
            candidates.append(primary)
        for extra_name in ("lyrics.lrc", "lyrics.official.lrc", "lyrics.gemini.lrc"):
            ep = song.root / extra_name
            if ep.exists() and ep not in candidates:
                candidates.append(ep)
        for cand_p in candidates:
            try:
                lyr = load_lyrics_file(cand_p, f"file:{cand_p.name}")
                if len(lyr.lines) == len(lines) and any(ln.anchor is not None for ln in lyr.lines):
                    return [float(ln.anchor) if ln.anchor is not None else None for ln in lyr.lines]
            except Exception:
                continue
    return [float(ln.anchor) if ln.anchor is not None else None for ln in lines]


def _anchor_hit_share(anchors: list[float], islands: list[Island], shift: float) -> float:
    if not anchors or not islands:
        return 0.0
    hits = 0
    for a in anchors:
        t = a + shift
        if any(isl.start - 0.35 <= t <= isl.end + 0.25 for isl in islands):
            hits += 1
    return hits / len(anchors)


def _check_structural_integrity(
    lines: list[Line],
    duration_s: float,
    *,
    ear_verified: bool,
) -> list[PreflightIssue]:
    issues: list[PreflightIssue] = []
    if not lines:
        issues.append(
            PreflightIssue(
                code="empty_lyrics",
                severity="fail",
                detail="room/alignment contains zero lyric lines",
            )
        )
        return issues

    unaligned_cnt = 0
    bad_order_cnt = 0
    oob_cnt = 0
    first_bad_line: int | None = None

    for li, ln in enumerate(lines):
        for w in ln.words:
            if w.start is None or w.end is None:
                unaligned_cnt += 1
                if first_bad_line is None:
                    first_bad_line = li
                continue
            ws = float(w.start)
            we = float(w.end)
            if not (math.isfinite(ws) and math.isfinite(we)) or we < ws - 1e-3:
                bad_order_cnt += 1
                if first_bad_line is None:
                    first_bad_line = li
                continue
            if ws < -0.05 or (duration_s > 0.0 and we > duration_s + 1.5):
                oob_cnt += 1
                if first_bad_line is None:
                    first_bad_line = li

    if unaligned_cnt > 0:
        issues.append(
            PreflightIssue(
                code="unaligned_words",
                severity="fail",
                line_index=first_bad_line,
                detail=f"{unaligned_cnt} word(s) missing start/end timestamps",
            )
        )
    if bad_order_cnt > 0:
        issues.append(
            PreflightIssue(
                code="invalid_word_interval",
                severity="fail",
                line_index=first_bad_line,
                detail=f"{bad_order_cnt} word(s) have non-finite or inverted (end < start) timestamps",
            )
        )
    if oob_cnt > 0:
        issues.append(
            PreflightIssue(
                code="out_of_bounds_timestamps",
                severity="fail",
                line_index=first_bad_line,
                detail=f"{oob_cnt} word(s) fall outside track duration [0.0, {duration_s:.2f}s]",
            )
        )

    scratch_lines: list[Line] = []
    for ln in lines:
        cp = ln.model_copy(deep=True)
        cp.role = None
        cp.audio_route = None
        for w in cp.words:
            w.role = None
            w.audio_route = None
        scratch_lines.append(cp)

    ov_lead, ov_back = _count_explicit_lane_finite_overlaps(scratch_lines)
    if ov_lead > 0 or ov_back > 0:
        issues.append(
            PreflightIssue(
                code="intra_lane_overlap",
                severity="fail",
                detail=f"intra-lane word overlaps detected (lead={ov_lead}, backing={ov_back})",
            )
        )

    if not ear_verified:
        flat_lines: list[int] = []
        for li, ln in enumerate(scratch_lines):
            reason = flat_fallback_reason(ln)
            if reason is not None and "conf=0.00" in reason:
                flat_lines.append(li)
        if flat_lines:
            sev: PreflightSeverity = (
                "fail"
                if (len(flat_lines) >= 3 or len(flat_lines) / max(1, len(lines)) >= 0.25)
                else "warn"
            )
            preview = ", ".join(f"P{idx + 1:02d}" for idx in flat_lines[:5])
            issues.append(
                PreflightIssue(
                    code="flat_fallback_lines",
                    severity=sev,
                    line_index=flat_lines[0],
                    detail=f"{len(flat_lines)} line(s) used conf=0.0 linear fallback ({preview})",
                )
            )
    return issues


def _check_global_and_stanza_shifts(
    alignment: Alignment,
    raw_anchors: list[float | None],
    voc_feats: VocalFeatures,
    islands: list[Island],
    *,
    lead_feats: VocalFeatures | None = None,
    back_feats: VocalFeatures | None = None,
) -> tuple[
    list[PreflightIssue],
    float | None,
    float | None,
    float | None,
]:
    """Detect whole-track (`>= 3.0s` FAIL, `1.5–3.0s` WARN) or multi-line stanza (`>= 2.0s` WARN,
    `>= 6.5s` FAIL) timing shifts against LRC anchors and vocal islands.
    """
    issues: list[PreflightIssue] = []
    lines = alignment.lines
    timed_lines = [
        (i, float(ln.start), float(ln.end))
        for i, ln in enumerate(lines)
        if ln.start is not None and ln.end is not None
    ]
    if not timed_lines:
        return (issues, None, None, None)

    valid_raw_anchors = [
        float(a)
        for idx, a in enumerate(raw_anchors)
        if a is not None and not (idx == 0 and float(a) < 1.0)
    ]
    est_offset: float | None = None
    if len(valid_raw_anchors) >= 3 and islands:
        est_offset = round(float(estimate_lrc_island_offset(valid_raw_anchors, islands)), 3)

    ranked_db = sorted(voc_feats.levels_db) if voc_feats.levels_db else [-100.0]
    p95_db = ranked_db[min(len(ranked_db) - 1, int(0.95 * len(ranked_db)))]
    active_line_floor_db = max(-48.0, p95_db - 24.0)

    in_vocal_cnt = 0
    per_line_voc_db: dict[int, float] = {}
    for li, ls, le in timed_lines:
        ldb = _mean_power_db_slice(voc_feats.levels_db, voc_feats.frame_s, ls, le)
        per_line_voc_db[li] = ldb
        in_isl = any(isl.end >= ls + 0.05 and isl.start <= le - 0.05 for isl in islands)
        if ldb >= active_line_floor_db or in_isl:
            in_vocal_cnt += 1
    in_vocal_share = round(in_vocal_cnt / len(timed_lines), 4)

    anchor_deltas: list[tuple[int, float, float, float]] = []
    for li, ln in enumerate(lines):
        ra = raw_anchors[li] if li < len(raw_anchors) else None
        if ln.start is None or ra is None or (li == 0 and ra < 1.0):
            continue
        ls = float(ln.start)
        anchor_deltas.append((li, ls - ra, ls, ra))

    med_shift: float | None = None
    if len(anchor_deltas) >= 4:
        deltas = [d for _, d, _, _ in anchor_deltas]
        med_shift = round(float(statistics.median(deltas)), 3)
        inliers = sum(1 for d in deltas if abs(d - med_shift) <= 2.5)
        inlier_share = inliers / len(deltas)

        if est_offset is not None:
            est_hit_share = _anchor_hit_share(valid_raw_anchors, islands, est_offset)
            shift_discrepancy = med_shift - est_offset
            abs_disc = abs(shift_discrepancy)
            if abs_disc >= 1.5 and inlier_share >= 0.50 and est_hit_share >= 0.65:
                first_li, _, first_ls, first_ra = anchor_deltas[0]
                if abs_disc >= 3.0:
                    issues.append(
                        PreflightIssue(
                            code="global_timing_shift",
                            severity="fail",
                            line_index=first_li,
                            start_s=first_ls,
                            detail=(
                                f"whole-track timing shift of {med_shift:+.2f}s vs LRC anchors "
                                f"(island-verified offset={est_offset:+.2f}s; P{first_li + 1:02d} at "
                                f"{first_ls:.2f}s vs LRC {first_ra:.2f}s)"
                            ),
                        )
                    )
                else:
                    issues.append(
                        PreflightIssue(
                            code="moderate_timing_shift",
                            severity="warn",
                            line_index=first_li,
                            start_s=first_ls,
                            detail=(
                                f"uniform timing shift of {med_shift:+.2f}s vs LRC anchors "
                                f"(island-verified offset={est_offset:+.2f}s; P{first_li + 1:02d} at "
                                f"{first_ls:.2f}s vs LRC {first_ra:.2f}s)"
                            ),
                        )
                    )

        # Contiguous stanza shift (>=3 consecutive anchored lines drifting >=2.0s together
        # relative to the track's own consensus anchor offset).
        if (
            not any(iss.code in ("global_timing_shift", "moderate_timing_shift") for iss in issues)
            and inlier_share >= 0.55
        ):
            run: list[tuple[int, float, float, float]] = []
            for item in anchor_deltas:
                drift = item[1] - med_shift
                if abs(drift) >= 2.0 and (not run or (drift * (run[-1][1] - med_shift) > 0)):
                    run.append(item)
                else:
                    if len(run) >= 3:
                        d_med = statistics.median(x[1] - med_shift for x in run)
                        sev: PreflightSeverity = "fail" if abs(d_med) >= 6.5 else "warn"
                        issues.append(
                            PreflightIssue(
                                code="stanza_timing_shift",
                                severity=sev,
                                line_index=run[0][0],
                                start_s=run[0][2],
                                end_s=run[-1][2],
                                detail=(
                                    f"P{run[0][0] + 1:02d}–P{run[-1][0] + 1:02d} shifted "
                                    f"{d_med:+.2f}s from track LRC consensus ({med_shift:+.2f}s)"
                                ),
                            )
                        )
                    run = []
            if len(run) >= 3:
                d_med = statistics.median(x[1] - med_shift for x in run)
                sev = "fail" if abs(d_med) >= 6.5 else "warn"
                issues.append(
                    PreflightIssue(
                        code="stanza_timing_shift",
                        severity=sev,
                        line_index=run[0][0],
                        start_s=run[0][2],
                        end_s=run[-1][2],
                        detail=(
                            f"P{run[0][0] + 1:02d}–P{run[-1][0] + 1:02d} shifted "
                            f"{d_med:+.2f}s from track LRC consensus ({med_shift:+.2f}s)"
                        ),
                    )
                )

    if not any(iss.code in ("global_timing_shift", "moderate_timing_shift") for iss in issues):
        main_islands = [
            isl for isl in islands if isl.peak_db >= p95_db - 10.0 and isl.duration >= 1.2
        ]
        if (
            lead_feats is not None
            and back_feats is not None
            and not _is_lead_globally_gutted(lead_feats.levels_db, back_feats.levels_db)
        ):
            lead_main = [
                isl
                for isl in main_islands
                if _mean_power_db_slice(
                    lead_feats.levels_db, lead_feats.frame_s, isl.start, isl.end
                )
                >= -40.0
            ]
            if lead_main:
                main_islands = lead_main

        if main_islands:
            first_main_entry_s = main_islands[0].start
            opening_lines = timed_lines[: min(4, len(timed_lines))]
            premature = [
                (li, ls, le)
                for li, ls, le in opening_lines
                if le <= first_main_entry_s - 1.5
                and ls <= first_main_entry_s - 3.5
                and per_line_voc_db.get(li, -100.0) < p95_db - 16.0
            ]
            if len(premature) >= 2:
                li0, ls0, _ = premature[0]
                issues.append(
                    PreflightIssue(
                        code="opening_pre_vocal_shift",
                        severity="fail",
                        line_index=li0,
                        start_s=ls0,
                        detail=(
                            f"{len(premature)} opening line(s) placed at {ls0:.2f}s in low-energy "
                            f"intro before main vocal entry at {first_main_entry_s:.2f}s"
                        ),
                    )
                )

    return (issues, est_offset, med_shift, in_vocal_share)


def _load_mono_16k_f64(audio_path: Path) -> np.ndarray:
    """Fast 16 kHz mono loader: reads native 16 kHz WAVs directly in memory, else pipes ffmpeg."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            if sr == 16000 and sw in (2, 4) and ch >= 1:
                raw = wf.readframes(wf.getnframes())
                frame_bytes = ch * sw
                usable = (len(raw) // frame_bytes) * frame_bytes
                if sw == 2:
                    arr = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float64) / 32768.0
                else:
                    arr = np.frombuffer(raw[:usable], dtype="<i4").astype(np.float64) / 2147483648.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                return arr
    except Exception:
        pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    n_bytes = (len(proc.stdout) // 4) * 4
    return np.frombuffer(proc.stdout[:n_bytes], dtype="<f4").astype(np.float64)


def _load_slice_mono_16k(audio_path: Path, s0: float, s1: float) -> list[float]:
    dur = max(0.05, s1 - s0)
    start_clamped = max(0.0, s0)
    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            total_f = wf.getnframes()
            if sr == 16000 and sw in (2, 4) and ch >= 1:
                i0 = min(total_f, max(0, int(round(start_clamped * sr))))
                n_want = max(0, min(total_f - i0, int(round(dur * sr))))
                wf.setpos(i0)
                raw = wf.readframes(n_want)
                frame_bytes = ch * sw
                usable = (len(raw) // frame_bytes) * frame_bytes
                if sw == 2:
                    arr = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
                else:
                    arr = np.frombuffer(raw[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1, dtype=np.float32)
                return arr.tolist()
    except Exception:
        pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_clamped:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    arr_f = array.array("f")
    arr_f.frombytes(proc.stdout[: (len(proc.stdout) // 4) * 4])
    return list(arr_f)


def _extract_uncovered_windows_from_feats(
    feats: VocalFeatures,
    lines: list[Line],
    *,
    min_gap_s: float = 2.3,
    merge_within_s: float = 0.35,
    max_window_s: float = 10.0,
    non_vocal_spans: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float, str, str]]:
    import re

    masked_active, masked_db = _mask_non_vocal_frames(
        feats.active, feats.levels_db, feats.frame_s, non_vocal_spans
    )
    raw_issues = check_uncovered_vocals(
        lines,
        masked_active,
        masked_db,
        feats.frame_s,
        min_gap_s=min_gap_s,
        non_vocal_spans=non_vocal_spans,
    )
    spans: list[tuple[float, float]] = []
    for iss in raw_issues:
        m = re.search(r"at (\d+(?:\.\d+)?)–(\d+(?:\.\d+)?)s", iss.detail)
        if m:
            spans.append((float(m.group(1)), float(m.group(2))))

    onset_issues = check_late_line_onsets(lines, masked_active, masked_db, feats.frame_s)
    for iss in onset_issues:
        m = re.search(r"\((\d+(?:\.\d+)?)s vs (\d+(?:\.\d+)?)s\)", iss.detail)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            if b - a >= 2.0:
                spans.append((a, b))

    if not spans:
        return []
    spans.sort()
    merged: list[tuple[float, float]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_within_s and (max(pe, e) - ps) <= max_window_s:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    split_spans: list[tuple[float, float]] = []
    n_f = len(feats.levels_db)
    for s, e in merged:
        cur = s
        while e - cur > max_window_s + 1.0:
            lo_f = max(0, int((cur + 5.0) / feats.frame_s))
            hi_f = min(n_f, int((cur + max_window_s) / feats.frame_s))
            if hi_f > lo_f + 2:
                dip_f = min(range(lo_f, hi_f), key=lambda f: feats.levels_db[f])
                cut = round(dip_f * feats.frame_s, 2)
            else:
                cut = round(cur + 7.5, 2)
            split_spans.append((cur, cut))
            cur = round(cut + 0.05, 2)
        split_spans.append((cur, e))

    timed_lines = [
        (float(ln.start), float(ln.end), ln.text)
        for ln in lines
        if ln.start is not None and ln.end is not None
    ]
    out: list[tuple[float, float, str, str]] = []
    for s, e in split_spans:
        prev_txt = ""
        nxt_txt = ""
        for ls, le, txt in timed_lines:
            if le <= s + 0.4:
                prev_txt = txt
            elif ls >= e - 0.4 and not nxt_txt:
                nxt_txt = txt
        out.append((round(s, 2), round(e, 2), prev_txt, nxt_txt))
    return out


def _extract_quiet_backing_uncovered_windows(
    lead_feats: VocalFeatures,
    back_feats: VocalFeatures,
    lines: list[Line],
    *,
    min_gap_s: float = 2.3,
    pad_s: float = 0.25,
    min_back_db: float = -40.0,
    min_back_margin_db: float = 8.0,
    non_vocal_spans: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float, str, str]]:
    """Detect uncovered backing-only vocal stretches down to `-40 dBFS` (such as `ear — Ceremony`
    `95–112s`, where `lead.wav <= -76 dB` while `backing.wav` sings at `-25..-36 dB`), which sit
    below `check_uncovered_vocals`'s `-28 dB` primary-lead threshold.
    """
    n = min(len(lead_feats.levels_db), len(back_feats.levels_db))
    fs = back_feats.frame_s
    if n == 0 or fs <= 0.0 or not lines:
        return []

    covered = [False] * n
    pad_f = max(1, int(round(pad_s / fs)))
    for b0, b1 in non_vocal_spans or []:
        f0 = max(0, int(float(b0) / fs) - pad_f)
        f1 = min(n, int(round(float(b1) / fs)) + pad_f)
        for f in range(f0, f1):
            covered[f] = True

    for ln in lines:
        word_spans = [
            (float(w.start), float(w.end))
            for w in ln.words
            if w.start is not None and w.end is not None
        ]
        spans = (
            word_spans
            if word_spans
            else (
                [(float(ln.start), float(ln.end))]
                if ln.start is not None and ln.end is not None
                else []
            )
        )
        for s, e in spans:
            f0 = max(0, int(s / fs) - pad_f)
            f1 = min(n, int(round(e / fs)) + pad_f)
            for f in range(f0, f1):
                covered[f] = True

    max_dip = max(1, int(round(0.55 / fs)))
    raw_spans: list[tuple[float, float]] = []
    f = 0
    while f < n:
        bdb = float(back_feats.levels_db[f])
        ldb = float(lead_feats.levels_db[f])
        is_back_vox = (not covered[f]) and bdb >= min_back_db and (bdb - ldb) >= min_back_margin_db
        if not is_back_vox:
            f += 1
            continue
        run_start = f
        last_good = f
        dip = 0
        f += 1
        while f < n and not covered[f]:
            bdb_k = float(back_feats.levels_db[f])
            ldb_k = float(lead_feats.levels_db[f])
            if bdb_k >= min_back_db and (bdb_k - ldb_k) >= min_back_margin_db:
                last_good = f
                dip = 0
            else:
                dip += 1
                if dip > max_dip:
                    break
            f += 1
        dur = (last_good - run_start + 1) * fs
        if dur >= min_gap_s:
            raw_spans.append((round(run_start * fs, 2), round((last_good + 1) * fs, 2)))

    timed_lines = [
        (float(ln.start), float(ln.end), ln.text)
        for ln in lines
        if ln.start is not None and ln.end is not None
    ]
    out: list[tuple[float, float, str, str]] = []
    for s, e in raw_spans:
        prev_txt = ""
        nxt_txt = ""
        for ls, le, txt in timed_lines:
            if le <= s + 0.4:
                prev_txt = txt
            elif ls >= e - 0.4 and not nxt_txt:
                nxt_txt = txt
        out.append((s, e, prev_txt, nxt_txt))
    return out


def _classify_uncovered_window(
    s0: float,
    s1: float,
    prev_txt: str,
    next_txt: str,
    vocals_wav: Path,
    voc_feats: VocalFeatures,
    lead_wav: Path | None,
    lead_feats: VocalFeatures | None,
    backing_wav: Path | None,
    back_feats: VocalFeatures | None,
    *,
    lead_gutted: bool,
) -> UncoveredStretchReport:
    fs = voc_feats.frame_s
    n = len(voc_feats.levels_db)
    fa = max(0, min(n - 1, int(math.floor(s0 / fs))))
    fb = max(fa + 1, min(n, int(math.ceil(s1 / fs))))

    voc_db = _mean_power_db_slice(voc_feats.levels_db, fs, s0, s1)
    lead_db = (
        _mean_power_db_slice(lead_feats.levels_db, lead_feats.frame_s, s0, s1)
        if lead_feats is not None
        else None
    )
    back_db = (
        _mean_power_db_slice(back_feats.levels_db, back_feats.frame_s, s0, s1)
        if back_feats is not None
        else None
    )

    lead_p95 = (
        sorted(lead_feats.levels_db)[int(0.95 * (len(lead_feats.levels_db) - 1))]
        if (lead_feats is not None and lead_feats.levels_db)
        else -100.0
    )
    lead_has_singing = lead_p95 >= -42.0
    is_pure_backing = (
        lead_has_singing
        and lead_db is not None
        and back_db is not None
        and (back_db - lead_db) >= 6.5
        and lead_db <= -35.0
    )

    probe = voc_feats
    probe_wav = vocals_wav
    if is_pure_backing and back_feats is not None and backing_wav is not None:
        probe = back_feats
        probe_wav = backing_wav
    elif (
        lead_feats is not None
        and lead_wav is not None
        and not lead_gutted
        and lead_db is not None
        and (back_db is None or lead_db >= back_db - 4.0)
    ):
        probe = lead_feats
        probe_wav = lead_wav

    p_n = len(probe.levels_db)
    p_fa = max(0, min(p_n - 1, int(math.floor(s0 / probe.frame_s))))
    p_fb = max(p_fa + 1, min(p_n, int(math.ceil(s1 / probe.frame_s))))
    span_f = max(1, p_fb - p_fa)

    active_dbs = [float(probe.levels_db[f]) for f in range(p_fa, p_fb)]
    peak_w_db = max(active_dbs, default=-100.0)
    aud_rel_indices = [k for k, db in enumerate(active_dbs) if db >= max(-48.0, peak_w_db - 18.0)]
    eval_rel = aud_rel_indices if aud_rel_indices else list(range(span_f))
    denom = max(1, len(eval_rel))

    voiced_midis: list[float] = []
    try:
        slice_samples = _load_slice_mono_16k(probe_wav, s0, s1)
        tracked = _swift_f0_track(slice_samples, 16000, span_f, probe.frame_s)
        if tracked is not None:
            sl_voiced, _sl_hz, sl_midi, _sl_conf = tracked
            voiced_midis = [
                float(sl_midi[k])
                for k in eval_rel
                if k < len(sl_voiced) and sl_voiced[k] and float(sl_midi[k]) > 0.0
            ]
    except Exception:
        voiced_midis = []

    voiced_frac = round(len(voiced_midis) / denom, 3)
    if len(voiced_midis) >= 4:
        sm = sorted(voiced_midis)
        q25 = sm[int(0.25 * (len(sm) - 1))]
        q75 = sm[int(0.75 * (len(sm) - 1))]
        f0_iqr_st = round(max(0.0, q75 - q25), 2)
    else:
        f0_iqr_st = 0.0

    aud_dbs = [active_dbs[k] for k in eval_rel if k < len(active_dbs)]
    level_std_db = round(float(statistics.pstdev(aud_dbs)), 2) if len(aud_dbs) >= 2 else 0.0
    zcrs = [float(voc_feats.zcr_hz[f]) for f in range(fa, fb) if f < len(voc_feats.zcr_hz)]
    mean_zcr = round(sum(zcrs) / len(zcrs), 1) if zcrs else 0.0
    sbrs = [
        float(voc_feats.sbr_weights[f]) for f in range(fa, fb) if f < len(voc_feats.sbr_weights)
    ]
    mean_sbr = round(sum(sbrs) / len(sbrs), 3) if sbrs else 1.0

    if voiced_frac < 0.22 or (not is_pure_backing and mean_sbr < 0.30 and voiced_frac < 0.35):
        category: UncoveredCategory = "crowd_or_nonvocal_bleed"
    elif is_pure_backing or (f0_iqr_st < 1.0 and level_std_db < 3.8):
        category = "wordless_vocal_or_backing_pad"
    else:
        category = "likely_untranscribed_singing"

    return UncoveredStretchReport(
        start_s=round(s0, 2),
        end_s=round(s1, 2),
        duration_s=round(max(0.0, s1 - s0), 2),
        category=category,
        vocals_db=voc_db,
        lead_db=lead_db,
        backing_db=back_db,
        voiced_frac=voiced_frac,
        f0_iqr_st=f0_iqr_st,
        level_std_db=level_std_db,
        mean_zcr_hz=mean_zcr,
        mean_sbr=mean_sbr,
        prev_line=prev_txt,
        next_line=next_txt,
    )


def _find_all_uncovered_stretches(
    vocals_wav: Path,
    lines: list[Line],
    voc_feats: VocalFeatures,
    *,
    non_vocal_spans: list[tuple[float, float]] | None = None,
    lead_wav: Path | None = None,
    backing_wav: Path | None = None,
    lead_feats: VocalFeatures | None = None,
    back_feats: VocalFeatures | None = None,
    min_gap_s: float = 2.3,
) -> list[UncoveredStretchReport]:
    clean_lines: list[Line] = []
    for ln in lines:
        cp = ln.model_copy(deep=True)
        cp.role = None
        cp.audio_route = None
        for w in cp.words:
            w.role = None
            w.audio_route = None
        clean_lines.append(cp)

    lead_gutted = True
    if lead_feats is not None and back_feats is not None:
        lead_gutted = _is_lead_globally_gutted(lead_feats.levels_db, back_feats.levels_db)
    elif lead_feats is not None and back_feats is None:
        lead_gutted = False

    primary_feats = lead_feats if (lead_feats is not None and not lead_gutted) else voc_feats
    primary_wins = _extract_uncovered_windows_from_feats(
        primary_feats,
        clean_lines,
        min_gap_s=min_gap_s,
        non_vocal_spans=non_vocal_spans,
    )
    full_voc_wins = (
        _extract_uncovered_windows_from_feats(
            voc_feats,
            clean_lines,
            min_gap_s=min_gap_s,
            non_vocal_spans=non_vocal_spans,
        )
        if primary_feats is not voc_feats
        else []
    )
    lead_p95 = (
        sorted(lead_feats.levels_db)[int(0.95 * (len(lead_feats.levels_db) - 1))]
        if (lead_feats is not None and lead_feats.levels_db)
        else -100.0
    )
    lead_has_singing = lead_p95 >= -42.0
    quiet_back_wins = (
        _extract_quiet_backing_uncovered_windows(
            lead_feats,
            back_feats,
            clean_lines,
            min_gap_s=min_gap_s,
            non_vocal_spans=non_vocal_spans,
        )
        if (lead_feats is not None and back_feats is not None and lead_has_singing)
        else []
    )

    combined: list[tuple[float, float, str, str]] = list(primary_wins)
    for w_cand in [*full_voc_wins, *quiet_back_wins]:
        s0, s1, p_txt, n_txt = w_cand
        overlaps_existing = any(
            min(s1, es1) - max(s0, es0) >= 0.4 * min(max(0.01, s1 - s0), max(0.01, es1 - es0))
            for es0, es1, _, _ in combined
        )
        if not overlaps_existing:
            combined.append((s0, s1, p_txt, n_txt))
    combined.sort(key=lambda x: (x[0], x[1]))

    reports: list[UncoveredStretchReport] = []
    for s0, s1, p_txt, n_txt in combined:
        rep = _classify_uncovered_window(
            s0,
            s1,
            p_txt,
            n_txt,
            vocals_wav,
            voc_feats,
            lead_wav,
            lead_feats,
            backing_wav,
            back_feats,
            lead_gutted=lead_gutted,
        )
        # Filter out low-level unpitched stem hiss on quiet (-30..-40 dB) backing-only windows.
        if (s0, s1, p_txt, n_txt) in quiet_back_wins and rep.category == "crowd_or_nonvocal_bleed":
            continue
        reports.append(rep)
    return reports


def _build_fast_preflight_features(
    samples: np.ndarray,
    *,
    inst_levels_db: list[float] | None = None,
    compute_zcr: bool = True,
    sr: int = 16000,
    frame_s: float = 0.02,
    rel_db: float = 35.0,
    floor_db: float = -55.0,
    hangover_s: float = 0.08,
) -> VocalFeatures:
    """Vectorized NumPy equivalent of `extract_vocal_features(..., use_vad=False, use_f0=False)`."""
    hop = max(1, round(sr * frame_s))
    n = int(len(samples))
    n_frames = max(1, math.ceil(n / hop))
    duration = n / float(sr)
    full_f = n // hop
    levels = np.full(n_frames, -100.0, dtype=np.float64)
    zcr = np.zeros(n_frames, dtype=np.float64)
    if full_f > 0:
        mat = samples[: full_f * hop].reshape(full_f, hop)
        levels[:full_f] = 10.0 * np.log10(np.mean(mat * mat, axis=1) + 1e-10)
        if compute_zcr and hop > 1:
            zc = np.sum((mat[:, 1:] >= 0.0) != (mat[:, :-1] >= 0.0), axis=1)
            zcr[:full_f] = zc / (hop / float(sr))
    if full_f < n_frames:
        rem = samples[full_f * hop :]
        if len(rem) > 0:
            levels[full_f] = 10.0 * np.log10(float(np.mean(rem * rem)) + 1e-10)
            if compute_zcr and len(rem) > 1:
                zc_r = int(np.sum((rem[1:] >= 0.0) != (rem[:-1] >= 0.0)))
                zcr[full_f] = zc_r / (len(rem) / float(sr))

    levels_db = levels.tolist()
    zcr_hz = zcr.tolist() if compute_zcr else [0.0] * n_frames
    hangover = max(0, round(hangover_s / frame_s))
    active = fuse_activity(
        levels_db,
        None,
        None,
        rel_db=rel_db,
        floor_db=floor_db,
        hangover=hangover,
    )
    onset_strength = compute_onset_strength(levels_db, floor_db=floor_db)
    sbr_weights = (
        compute_soft_sbr_weights(levels_db, inst_levels_db[:n_frames])
        if inst_levels_db is not None
        else [1.0] * n_frames
    )
    zeros = [0.0] * n_frames
    return VocalFeatures(
        frame_s=frame_s,
        duration=duration,
        levels_db=levels_db,
        vad_probs=zeros,
        f0_voiced=[False] * n_frames,
        onset_strength=onset_strength,
        active=active,
        open_db=[],
        zcr_hz=zcr_hz,
        sbr_weights=sbr_weights,
        f0_hz=zeros,
        f0_midi=zeros,
        f0_confidence=zeros,
        has_vad=False,
        has_f0=False,
    )


def _load_song_stem_features(
    song: SongDir | None,
) -> tuple[
    Path | None,
    VocalFeatures | None,
    list[Island],
    Path | None,
    VocalFeatures | None,
    Path | None,
    VocalFeatures | None,
]:
    if song is None or not song.stems_path.exists():
        return (None, None, [], None, None, None, None)
    stems = song.load_stems()
    if not stems.vocals.exists():
        return (None, None, [], None, None, None, None)
    inst_p = stems.instrumental if stems.instrumental.exists() else None
    lead_wav = stems.lead if (stems.lead and stems.lead.exists()) else None
    back_wav = stems.backing if (stems.backing and stems.backing.exists()) else None

    targets: dict[str, Path] = {"vocals": stems.vocals}
    if inst_p is not None:
        targets["inst"] = inst_p
    if lead_wav is not None:
        targets["lead"] = lead_wav
    if back_wav is not None:
        targets["back"] = back_wav

    decoded: dict[str, np.ndarray] = {}
    if len(targets) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
            futs = {k: pool.submit(_load_mono_16k_f64, p) for k, p in targets.items()}
            for k, fut in futs.items():
                if k == "inst":
                    with contextlib.suppress(Exception):
                        decoded[k] = fut.result()
                else:
                    decoded[k] = fut.result()
    else:
        decoded["vocals"] = _load_mono_16k_f64(stems.vocals)

    inst_levels: list[float] | None = None
    if "inst" in decoded:
        inst_levels = _build_fast_preflight_features(decoded["inst"], compute_zcr=False).levels_db

    voc_feats = _build_fast_preflight_features(
        decoded["vocals"],
        inst_levels_db=inst_levels,
        compute_zcr=True,
    )
    islands = detect_islands(
        voc_feats.active,
        voc_feats.levels_db,
        None,
        None,
        voc_feats.frame_s,
    )
    lead_feats = (
        _build_fast_preflight_features(decoded["lead"], compute_zcr=False)
        if "lead" in decoded
        else None
    )
    back_feats = (
        _build_fast_preflight_features(decoded["back"], compute_zcr=False)
        if "back" in decoded
        else None
    )
    return (stems.vocals, voc_feats, islands, lead_wav, lead_feats, back_wav, back_feats)


def _evaluate_alignment_against_features(
    aln: Alignment,
    *,
    song: SongDir | None,
    duration_s: float,
    version_tag: str | None,
    min_uncovered_gap_s: float,
    stem_bundle: tuple[
        Path | None,
        VocalFeatures | None,
        list[Island],
        Path | None,
        VocalFeatures | None,
        Path | None,
        VocalFeatures | None,
    ],
    include_uncovered: bool = True,
) -> tuple[
    list[PreflightIssue],
    list[UncoveredStretchReport],
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    issues: list[PreflightIssue] = []
    for iss in _check_structural_integrity(
        aln.lines,
        duration_s,
        ear_verified=bool(aln.ear_verified),
    ):
        issues.append(
            PreflightIssue(
                code=iss.code,
                severity=iss.severity,
                detail=f"[{version_tag}] {iss.detail}" if version_tag else iss.detail,
                line_index=iss.line_index,
                start_s=iss.start_s,
                end_s=iss.end_s,
                version=version_tag,
            )
        )

    raw_anchors = _extract_raw_lrc_anchors(song, aln.lines)
    first_line_start = next((float(ln.start) for ln in aln.lines if ln.start is not None), None)
    first_anchor = next(
        (
            float(a)
            for idx, a in enumerate(raw_anchors)
            if a is not None and not (idx == 0 and a < 1.0)
        ),
        None,
    )

    est_offset: float | None = None
    med_shift: float | None = None
    in_vocal_share: float | None = None
    stretches: list[UncoveredStretchReport] = []

    voc_wav, voc_feats, islands, lead_wav, lead_feats, back_wav, back_feats = stem_bundle
    if voc_wav is not None and voc_feats is not None:
        shift_issues, est_offset, med_shift, in_vocal_share = _check_global_and_stanza_shifts(
            aln,
            raw_anchors,
            voc_feats,
            islands,
            lead_feats=lead_feats,
            back_feats=back_feats,
        )
        for iss in shift_issues:
            issues.append(
                PreflightIssue(
                    code=iss.code,
                    severity=iss.severity,
                    detail=f"[{version_tag}] {iss.detail}" if version_tag else iss.detail,
                    line_index=iss.line_index,
                    start_s=iss.start_s,
                    end_s=iss.end_s,
                    version=version_tag,
                )
            )

        if include_uncovered:
            non_voc = list(aln.non_vocal_spans or [])
            if not non_voc and song is not None and song.alignment_path.exists():
                try:
                    non_voc = list(song.load_alignment().non_vocal_spans or [])
                except Exception:
                    non_voc = []
            stretches = _find_all_uncovered_stretches(
                voc_wav,
                aln.lines,
                voc_feats,
                non_vocal_spans=non_voc,
                lead_wav=lead_wav,
                backing_wav=back_wav,
                lead_feats=lead_feats,
                back_feats=back_feats,
                min_gap_s=min_uncovered_gap_s,
            )
            for st in stretches:
                sev: PreflightSeverity = (
                    "warn" if st.category == "likely_untranscribed_singing" else "info"
                )
                ctx = ""
                if st.prev_line or st.next_line:
                    ctx = f" between {st.prev_line[:24]!r} and {st.next_line[:24]!r}"
                db_note = f"voc={st.vocals_db:.1f}dB"
                if st.backing_db is not None and (
                    st.lead_db is None or st.backing_db >= st.lead_db + 6.0
                ):
                    db_note += f", back={st.backing_db:.1f}dB"
                pfx = f"[{version_tag}] " if version_tag else ""
                issues.append(
                    PreflightIssue(
                        code="uncovered_vocals",
                        severity=sev,
                        start_s=st.start_s,
                        end_s=st.end_s,
                        version=version_tag,
                        detail=(
                            f"{pfx}{st.duration_s:.1f}s [{st.start_s:.1f}–{st.end_s:.1f}s] "
                            f"{st.category} ({db_note}, "
                            f"voiced={st.voiced_frac:.0%}, dF0={st.f0_iqr_st:.1f}st){ctx}"
                        ),
                    )
                )

    return (
        issues,
        stretches,
        first_line_start,
        first_anchor,
        est_offset,
        med_shift,
        in_vocal_share,
    )


def run_song_preflight(
    song: SongDir,
    *,
    alignment: Alignment | None = None,
    include_sealed: bool = False,
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
    sealed_map: dict[str, str] | None = None,
) -> PreflightSongReport:
    """Run pre-publish shift, uncovered-singing, and structural sanity checks on a library song."""
    eff_sealed = (
        sealed_map
        if sealed_map is not None
        else discover_sealed_songs(evals_root=evals_root, library_root=song.root.parent)
    )
    sealed_reason_song = lookup_sealed_song_reason(song.name, eff_sealed)
    if sealed_reason_song is not None and not include_sealed:
        raise DeepcutsError(
            f"Song {song.name!r} is sealed ({sealed_reason_song}); "
            "refusing preflight inspection without --include-sealed."
        )

    if not song.meta_path.exists():
        return PreflightSongReport(song=song.name, status="skipped_unaligned")
    meta = song.load_meta()
    stale_ev_issue: PreflightIssue | None = None
    if alignment is None:
        if not song.alignment_path.exists():
            return PreflightSongReport(
                song=song.name,
                artist=meta.artist,
                title=meta.title,
                status="skipped_unaligned",
            )
        try:
            raw_aln_doc = json.loads(song.alignment_path.read_text(encoding="utf-8"))
        except Exception:
            raw_aln_doc = {}
        aln = song.load_alignment()
        if (
            isinstance(raw_aln_doc, dict)
            and bool(raw_aln_doc.get("ear_verified"))
            and isinstance(raw_aln_doc.get("ear_verified_timing_sha256"), str)
            and not aln.ear_verified
        ):
            stale_ev_issue = PreflightIssue(
                code="stale_ear_verified_flag",
                severity="warn",
                detail=(
                    "ear_verified=true invalidated because word timings changed since "
                    f"ear_verified_timing_sha256={raw_aln_doc['ear_verified_timing_sha256'][:12]}"
                ),
            )
    else:
        aln = alignment

    stem_bundle = _load_song_stem_features(song)
    (
        issues,
        stretches,
        first_line_start,
        first_anchor,
        est_offset,
        med_shift,
        in_vocal_share,
    ) = _evaluate_alignment_against_features(
        aln,
        song=song,
        duration_s=float(meta.duration),
        version_tag=None,
        min_uncovered_gap_s=min_uncovered_gap_s,
        stem_bundle=stem_bundle,
        include_uncovered=True,
    )
    if stale_ev_issue is not None:
        issues.insert(0, stale_ev_issue)

    has_fail = any(iss.severity == "fail" for iss in issues)
    has_warn = any(iss.severity == "warn" for iss in issues)
    status: PreflightStatus = "fail" if has_fail else ("warn" if has_warn else "pass")

    return PreflightSongReport(
        song=song.name,
        artist=meta.artist,
        title=meta.title,
        source_kind="library",
        source_path=str(song.alignment_path),
        checked_versions=["primary"],
        status=status,
        ear_verified=bool(aln.ear_verified),
        line_count=len(aln.lines),
        word_count=sum(len(ln.words) for ln in aln.lines),
        first_line_start_s=round(first_line_start, 2) if first_line_start is not None else None,
        first_lrc_anchor_s=round(first_anchor, 2) if first_anchor is not None else None,
        recorded_lrc_offset_s=(
            round(float(aln.lrc_offset), 2) if aln.lrc_offset is not None else None
        ),
        estimated_lrc_offset_s=est_offset,
        median_anchor_shift_s=med_shift,
        in_vocal_line_share=in_vocal_share,
        uncovered_stretches=stretches,
        issues=issues,
    )


def run_room_json_preflight(
    room_json_or_doc: Path | dict[str, Any],
    *,
    song: SongDir | None = None,
    library_root: Path | None = None,
    ear_verified_override: bool | None = None,
    include_sealed: bool = False,
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
    sealed_map: dict[str, str] | None = None,
) -> PreflightSongReport:
    """Run preflight directly against a Studio/live room JSON (`registry/rooms/<slug>.json`),
    checking its primary `lines` AND every version under `versions`.
    """
    src_path: str | None = None
    if isinstance(room_json_or_doc, Path):
        src_path = str(room_json_or_doc)
        room_doc = json.loads(room_json_or_doc.read_text(encoding="utf-8"))
    else:
        room_doc = room_json_or_doc

    if not isinstance(room_doc, dict):
        raise DeepcutsError("Room JSON payload must be a JSON object.")
    meta = room_doc.get("meta") if isinstance(room_doc.get("meta"), dict) else {}
    artist = str(meta.get("artist") or "").strip()
    title = str(meta.get("title") or "").strip()
    raw_dur = meta.get("duration")
    if raw_dur is None or raw_dur == "":
        duration_s = 0.0
    elif isinstance(raw_dur, bool):
        raise DeepcutsError("Room JSON `meta.duration` must be a finite non-negative number.")
    else:
        try:
            duration_s = float(raw_dur)
        except (TypeError, ValueError) as exc:
            raise DeepcutsError(f"Invalid room JSON `meta.duration`: {raw_dur!r}") from exc
        if not math.isfinite(duration_s) or duration_s < 0.0:
            raise DeepcutsError(
                f"Room JSON `meta.duration` must be finite and non-negative, got {raw_dur!r}"
            )

    resolved_song = song or resolve_library_song_for_room(room_doc, library_root)
    song_label = (
        resolved_song.name
        if resolved_song is not None
        else (f"{artist} - {title}" if artist and title else (src_path or "room_json"))
    )
    eff_lib_root = (
        library_root
        if library_root is not None
        else (resolved_song.root.parent if resolved_song is not None else None)
    )
    eff_sealed = (
        sealed_map
        if sealed_map is not None
        else discover_sealed_songs(evals_root=evals_root, library_root=eff_lib_root)
    )
    sealed_reason_room = lookup_sealed_song_reason(song_label, eff_sealed)
    if sealed_reason_room is None and artist and title:
        sealed_reason_room = lookup_sealed_song_reason(f"{artist} - {title}", eff_sealed)
    if sealed_reason_room is not None and not include_sealed:
        raise DeepcutsError(
            f"Room {song_label!r} is sealed ({sealed_reason_room}); "
            "refusing preflight inspection without --include-sealed."
        )

    if duration_s <= 0.0 and resolved_song is not None and resolved_song.meta_path.exists():
        duration_s = float(resolved_song.load_meta().duration)

    versions_dict = room_doc.get("versions") if isinstance(room_doc.get("versions"), dict) else {}
    default_ver = str(room_doc.get("default_lyrics_version") or "transcribed")

    version_targets: list[tuple[str | None, Alignment, bool]] = []
    if versions_dict:
        ordered_keys = sorted(
            versions_dict.keys(), key=lambda k: (0 if k == default_ver else 1, str(k))
        )
        for idx, vk in enumerate(ordered_keys):
            v_aln = alignment_from_room_doc(
                room_doc,
                version_key=str(vk),
                ear_verified_override=ear_verified_override,
            )
            # Run uncovered-vocal triage on the primary/default version; structural + shift checks run on ALL versions!
            version_targets.append((str(vk), v_aln, idx == 0))
        # Also verify top-level `lines` if it differs from the default version!
        if isinstance(room_doc.get("lines"), list):
            top_aln = alignment_from_room_doc(
                room_doc, version_key=None, ear_verified_override=ear_verified_override
            )
            if [ln.model_dump(exclude_none=True) for ln in top_aln.lines] != [
                ln.model_dump(exclude_none=True) for ln in version_targets[0][1].lines
            ]:
                version_targets.append(("lines", top_aln, False))
    else:
        primary_aln = alignment_from_room_doc(
            room_doc,
            version_key=None,
            ear_verified_override=ear_verified_override,
        )
        version_targets.append((None, primary_aln, True))

    stem_bundle = _load_song_stem_features(resolved_song)
    all_issues: list[PreflightIssue] = []
    primary_stretches: list[UncoveredStretchReport] = []
    p_first_start: float | None = None
    p_first_anc: float | None = None
    p_est_off: float | None = None
    p_med_shift: float | None = None
    p_in_voc: float | None = None

    for idx, (vtag, v_aln, run_uncov) in enumerate(version_targets):
        (
            v_issues,
            v_stretches,
            v_first_s,
            v_first_a,
            v_est,
            v_med,
            v_inv,
        ) = _evaluate_alignment_against_features(
            v_aln,
            song=resolved_song,
            duration_s=duration_s,
            version_tag=vtag if len(version_targets) > 1 else None,
            min_uncovered_gap_s=min_uncovered_gap_s,
            stem_bundle=stem_bundle,
            include_uncovered=run_uncov,
        )
        all_issues.extend(v_issues)
        if idx == 0:
            primary_stretches = v_stretches
            p_first_start = v_first_s
            p_first_anc = v_first_a
            p_est_off = v_est
            p_med_shift = v_med
            p_in_voc = v_inv

    primary_aln = version_targets[0][1]
    if (
        bool(meta.get("ear_verified"))
        and isinstance(meta.get("ear_verified_timing_sha256"), str)
        and meta["ear_verified_timing_sha256"] != primary_aln.current_timing_sha256()
    ):
        all_issues.insert(
            0,
            PreflightIssue(
                code="stale_ear_verified_flag",
                severity="warn",
                detail=(
                    "meta.ear_verified=true invalidated because room timings changed since "
                    f"ear_verified_timing_sha256={str(meta['ear_verified_timing_sha256'])[:12]}"
                ),
            ),
        )
    has_fail = any(iss.severity == "fail" for iss in all_issues)
    has_warn = any(iss.severity == "warn" for iss in all_issues)
    status: PreflightStatus = "fail" if has_fail else ("warn" if has_warn else "pass")

    return PreflightSongReport(
        song=song_label,
        artist=artist,
        title=title,
        source_kind="room_json",
        source_path=src_path,
        checked_versions=[vt[0] or "primary" for vt in version_targets],
        status=status,
        ear_verified=bool(primary_aln.ear_verified),
        line_count=len(primary_aln.lines),
        word_count=sum(len(ln.words) for ln in primary_aln.lines),
        first_line_start_s=round(p_first_start, 2) if p_first_start is not None else None,
        first_lrc_anchor_s=round(p_first_anc, 2) if p_first_anc is not None else None,
        recorded_lrc_offset_s=None,
        estimated_lrc_offset_s=p_est_off,
        median_anchor_shift_s=p_med_shift,
        in_vocal_line_share=p_in_voc,
        uncovered_stretches=primary_stretches,
        issues=all_issues,
    )


def _summarize_preflight_reports(
    reports: list[PreflightSongReport],
    *,
    root_label: str,
    source_kind: str = "library",
) -> dict[str, Any]:
    evaluated = [r for r in reports if r.status not in ("skipped_sealed", "skipped_unaligned")]
    counts_by_status = {
        "evaluated": len(evaluated),
        "pass": sum(1 for r in evaluated if r.status == "pass"),
        "warn": sum(1 for r in evaluated if r.status == "warn"),
        "fail": sum(1 for r in evaluated if r.status == "fail"),
        "skipped_sealed": sum(1 for r in reports if r.status == "skipped_sealed"),
        "skipped_unaligned": sum(1 for r in reports if r.status == "skipped_unaligned"),
    }
    stretches_by_cat = {
        "likely_untranscribed_singing": sum(
            1
            for r in evaluated
            for s in r.uncovered_stretches
            if s.category == "likely_untranscribed_singing"
        ),
        "wordless_vocal_or_backing_pad": sum(
            1
            for r in evaluated
            for s in r.uncovered_stretches
            if s.category == "wordless_vocal_or_backing_pad"
        ),
        "crowd_or_nonvocal_bleed": sum(
            1
            for r in evaluated
            for s in r.uncovered_stretches
            if s.category == "crowd_or_nonvocal_bleed"
        ),
    }
    return {
        "root": root_label,
        "library_root": root_label,
        "source_kind": source_kind,
        "summary": counts_by_status,
        "uncovered_stretches_by_category": stretches_by_cat,
        "failed_songs": [r.song for r in evaluated if r.status == "fail"],
        "warned_songs": [r.song for r in evaluated if r.status == "warn"],
        "skipped_sealed_songs": {
            r.song: r.sealed_reason for r in reports if r.status == "skipped_sealed"
        },
        "songs": [r.to_dict() for r in reports],
    }


def run_library_preflight(
    library_root: Path,
    *,
    include_sealed: bool = False,
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
) -> dict[str, Any]:
    """Scan all library tracks under `library_root`, skipping sealed holdouts/blind-freezes."""
    sealed_map = discover_sealed_songs(evals_root=evals_root, library_root=library_root)
    reports: list[PreflightSongReport] = []
    for d in sorted(library_root.glob("*/")):
        if not d.is_dir():
            continue
        sd = SongDir(d)
        if not sd.meta_path.exists():
            continue
        sd_sealed_reason = lookup_sealed_song_reason(sd.name, sealed_map)
        if sd_sealed_reason is not None and not include_sealed:
            reports.append(
                PreflightSongReport(
                    song=sd.name,
                    status="skipped_sealed",
                    sealed_reason=sd_sealed_reason,
                )
            )
            continue
        if not sd.alignment_path.exists():
            meta = sd.load_meta()
            reports.append(
                PreflightSongReport(
                    song=sd.name,
                    artist=meta.artist,
                    title=meta.title,
                    status="skipped_unaligned",
                )
            )
            continue
        reports.append(
            run_song_preflight(
                sd,
                include_sealed=include_sealed,
                min_uncovered_gap_s=min_uncovered_gap_s,
                evals_root=evals_root,
                sealed_map=sealed_map,
            )
        )
    return _summarize_preflight_reports(
        reports, root_label=str(library_root), source_kind="library"
    )


def run_registry_preflight(
    registry_root: Path,
    *,
    library_root: Path | None = None,
    include_sealed: bool = False,
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
    acoustic_skip_slugs: Collection[str] | None = None,
) -> dict[str, Any]:
    """Audit published/staged room JSONs in `registry_root/rooms/*.json` using `tracks.json`.

    Rooms whose slug is in `acoustic_skip_slugs` (e.g. rooms byte-identical to live S3 baseline)
    still undergo full structural room-JSON preflight (`unaligned_words`, `intra_lane_overlap`,
    `out_of_bounds_timestamps`, `flat_fallback_lines`, anchor shifts) without re-reading local WAVs.
    """
    tracks_p = registry_root / "tracks.json"
    if not tracks_p.exists():
        raise DeepcutsError(f"Registry tracks.json not found: {tracks_p}")
    tracks_doc = json.loads(tracks_p.read_text(encoding="utf-8"))
    tracks = tracks_doc.get("tracks") if isinstance(tracks_doc, dict) else None
    if not isinstance(tracks, list):
        raise DeepcutsError(f"Invalid tracks.json format in {tracks_p}")

    skip_acoustic = set(acoustic_skip_slugs or ())
    sealed_map = discover_sealed_songs(evals_root=evals_root, library_root=library_root)
    reports: list[PreflightSongReport] = []
    for t in tracks:
        if not isinstance(t, dict):
            continue
        slug = str(t.get("slug") or "").strip()
        artist = str(t.get("artist") or "").strip()
        title = str(t.get("title") or "").strip()
        song_name = f"{artist} - {title}" if artist and title else slug
        reg_sealed_reason = lookup_sealed_song_reason(song_name, sealed_map)
        if reg_sealed_reason is not None and not include_sealed:
            reports.append(
                PreflightSongReport(
                    song=song_name,
                    artist=artist,
                    title=title,
                    source_kind="room_json",
                    status="skipped_sealed",
                    sealed_reason=reg_sealed_reason,
                )
            )
            continue

        room_p = registry_root / "rooms" / f"{slug}.json"
        if not room_p.exists():
            reports.append(
                PreflightSongReport(
                    song=song_name,
                    artist=artist,
                    title=title,
                    source_kind="room_json",
                    source_path=str(room_p),
                    status="fail",
                    issues=[
                        PreflightIssue(
                            code="missing_room_json",
                            severity="fail",
                            detail=f"missing room JSON for {slug!r}: {room_p}",
                        )
                    ],
                )
            )
            continue

        room_doc_raw: dict[str, Any] = {}
        try:
            room_doc_raw = json.loads(room_p.read_text(encoding="utf-8"))
        except Exception:
            room_doc_raw = {}
        rm_meta = room_doc_raw.get("meta") if isinstance(room_doc_raw, dict) else None
        rm_explicit_false = isinstance(rm_meta, dict) and rm_meta.get("ear_verified") is False
        rm_has_hash = isinstance(rm_meta, dict) and isinstance(
            rm_meta.get("ear_verified_timing_sha256"), str
        )
        ev_override = (
            True
            if (bool(t.get("ear_verified")) and not rm_explicit_false and not rm_has_hash)
            else None
        )
        eff_lib_root = None if slug in skip_acoustic else library_root
        reports.append(
            run_room_json_preflight(
                room_p,
                library_root=eff_lib_root,
                ear_verified_override=ev_override,
                include_sealed=include_sealed,
                min_uncovered_gap_s=min_uncovered_gap_s,
                evals_root=evals_root,
                sealed_map=sealed_map,
            )
        )

    return _summarize_preflight_reports(
        reports, root_label=str(registry_root), source_kind="room_json"
    )
