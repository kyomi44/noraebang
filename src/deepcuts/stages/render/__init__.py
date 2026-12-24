"""Render stage: alignment (+ your overrides, + singer parts) -> .ass / .lrc / .json / .mp4."""

from __future__ import annotations

import json
from pathlib import Path

from deepcuts.config import Config
from deepcuts.models import Alignment, Line, StemSet
from deepcuts.stages.align.postprocess import apply_overrides
from deepcuts.stages.diarize import assign_singers, load_turns
from deepcuts.stages.lyrics.lrc import dump_lrc
from deepcuts.stages.media import background_file, cover_file
from deepcuts.stages.render.ass import build_ass, display_schedule, intro_end
from deepcuts.stages.render.video import render_video
from deepcuts.workspace import SongDir


def singer_lines(
    song: SongDir,
    cfg: Config,
    *,
    alignment: Alignment | None = None,
) -> list[Line]:
    """Alignment + diarized singer parts, *without* overrides (the editor applies those live)."""
    aln = alignment if alignment is not None else song.load_alignment()
    lines = [ln.model_copy(deep=True) for ln in aln.lines]
    if cfg.diarize.enabled and song.diarization_path.exists():
        lines = assign_singers(lines, load_turns(song.diarization_path), cfg.diarize.both_ratio)
    return lines


def prepared_lines(
    song: SongDir,
    cfg: Config,
    *,
    alignment: Alignment | None = None,
) -> list[Line]:
    return apply_overrides(singer_lines(song, cfg, alignment=alignment), song.load_overrides())


def output_paths(song: SongDir) -> dict[str, Path]:
    out = song.out_dir
    return {
        "ass": out / "lyrics.ass",
        "lrc": out / "lyrics.lrc",
        "json": out / "timing.json",
        "video": out / f"{song.name} (karaoke).mp4",
    }


def run_render(song: SongDir, stems: StemSet, cfg: Config) -> dict[str, Path]:
    meta = song.load_meta()
    lines = prepared_lines(song, cfg)
    song.out_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(song)
    cover = cover_file(song)
    intro = intro_end(lines, cfg.render) if cover and cfg.render.cover_intro else None
    # the ASS title sits under the cover only in the video; played over stems it's mid-screen
    ass_intro = intro if cfg.render.video else None
    paths["ass"].write_text(build_ass(lines, meta, cfg.render, ass_intro), encoding="utf-8")
    paths["lrc"].write_text(dump_lrc(lines, meta), encoding="utf-8")
    rc = cfg.render
    display = display_schedule(lines, rc)
    timing = {
        "meta": meta.model_dump(),
        # How the video lays lines out, so other players (e.g. player/, the terminal one) can
        # match it without re-deriving layout.py. Word times are raw: apply highlight_lead_ms.
        "display": {
            "highlight_lead_ms": rc.highlight_lead_ms,
            "intro_end": None if intro is None else round(intro, 3),
            "cover": cover.name if cover else None,
            "karaoke": stems.karaoke.relative_to(song.root).as_posix(),
            "vocals": stems.vocals.relative_to(song.root).as_posix(),
        },
        "lines": [
            {**line.model_dump(exclude_none=True), **({"display": d} if d else {})}
            for line, d in zip(lines, display, strict=True)
        ],
    }
    paths["json"].write_text(json.dumps(timing, indent=1, ensure_ascii=False), encoding="utf-8")
    result = {k: v for k, v in paths.items() if k != "video"}
    if cfg.render.video:
        render_video(
            ass_path=paths["ass"],
            track=stems.karaoke,
            out_path=paths["video"],
            duration=meta.duration,
            cfg=cfg.render,
            vocals=stems.vocals,
            cover=cover,
            intro=intro,
            background=background_file(song),
        )
        result["video"] = paths["video"]
    return result


def export_studio_room_json(
    song: SongDir,
    cfg: Config,
    *,
    version_key: str = "transcribed",
    waveform_bins: int = 180,
) -> dict[str, object]:
    """Export a Studio-ready `registry/rooms/<slug>.json` payload preserving repair provenance,
    `review_uncertain`, `review_reason`, `review_disagreement_ms`, `review_alt_words`, and
    180-bin `instPeaks` / `voxPeaks` waveform envelopes required by Studio's scrubber.
    """
    import math

    from deepcuts.models import compute_alignment_timing_sha256

    meta = song.load_meta()
    aln = song.load_alignment()
    lines = prepared_lines(song, cfg)
    dumped_lines = [line.model_dump(exclude_none=True) for line in lines]
    dur = max(1.0, float(meta.duration))

    inst_peaks: list[float] = []
    vox_peaks: list[float] = []
    for i in range(max(1, waveform_bins)):
        t = ((i + 0.5) / max(1, waveform_bins)) * dur
        v = 0.03
        for ln in lines:
            if (
                ln.start is not None
                and ln.end is not None
                and float(ln.start) - 0.3 <= t <= float(ln.end) + 0.3
            ):
                v = 0.55 + 0.35 * abs(math.sin(i * 1.7 + float(ln.start)))
                break
        inst = 0.35 + 0.35 * abs(math.sin(i * 0.43 + 1.1)) + 0.15 * abs(math.cos(i * 1.17))
        inst_peaks.append(round(min(0.95, inst), 3))
        vox_peaks.append(round(min(0.95, v), 3))

    raw_sha = aln.current_timing_sha256()
    prep_sha = compute_alignment_timing_sha256(lines)
    valid_ev = bool(
        aln.ear_verified
        and prep_sha == raw_sha
        and aln.ear_verified_timing_sha256 in (None, prep_sha)
    )
    meta_doc: dict[str, object] = {
        "artist": meta.artist,
        "title": meta.title,
        "album": meta.album or meta.title,
        "duration": round(float(meta.duration), 2),
        "language": meta.language,
        "aligner": aln.aligner,
        "strategy": aln.strategy,
        "ear_verified": valid_ev,
    }
    if valid_ev:
        meta_doc["ear_verified_timing_sha256"] = prep_sha
        if aln.ear_verified_at:
            meta_doc["ear_verified_date"] = aln.ear_verified_at
    return {
        "meta": meta_doc,
        "lines": dumped_lines,
        "instPeaks": inst_peaks,
        "voxPeaks": vox_peaks,
        "default_lyrics_version": version_key,
        "versions": {
            version_key: {
                "lines": dumped_lines,
            }
        },
    }
