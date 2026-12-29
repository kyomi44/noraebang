"""deepcuts command line.

deepcuts make song.flac                     # everything, end to end
deepcuts make "https://...bandcamp..." -a "Artist" -t "Title"
deepcuts serve "title"                      # fix timing by ear in the browser
deepcuts nudge "title" --ms -120            # or just shift everything
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import webbrowser
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from deepcuts import __version__
from deepcuts.config import Config, load_config, with_overrides
from deepcuts.errors import DeepcutsError
from deepcuts.pipeline import STAGES, Pipeline
from deepcuts.workspace import SongDir, resolve_song

app = typer.Typer(
    name="deepcuts",
    help="Karaoke for deep cuts: any track -> separated stems + word-accurate lyrics -> video.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
out = Console()
err = Console(stderr=True)

ConfigOpt = Annotated[Path | None, typer.Option("--config", "-c", help="Path to a deepcuts.toml.")]
ForceOpt = Annotated[
    list[str],
    typer.Option(
        "--force", "-f", help=f"Re-run stage(s) even if cached: {', '.join(STAGES)}, all."
    ),
]
SongArg = Annotated[str, typer.Argument(help="Song folder, or any unique part of its name.")]
ComputeOpt = Annotated[
    str | None,
    typer.Option("--compute", help="Where GPU stages run: local | modal | worker | gcp | auto."),
]


def _cfg(config: Path | None, **dotted: object) -> Config:
    return with_overrides(load_config(config), **dotted)


def _song(ref: str, cfg: Config) -> SongDir:
    try:
        return resolve_song(ref, cfg.library_path)
    except FileNotFoundError as exc:
        raise DeepcutsError(str(exc)) from exc


def _media_args(
    background: str | None, cover: Path | None
) -> tuple[str | None, dict[str, Path | None]]:
    """--background is a colour / "cover" (a setting) or a file (saved in the song folder).

    Returns (render.background override, media slots to import or clear). An explicit colour or
    "cover" clears the song's own background file, which would otherwise win.
    """
    media: dict[str, Path | None] = {}
    if cover is not None:
        media["cover"] = cover
    if background is None:
        return None, media
    if background.startswith("#") or background == "cover":
        media["background"] = None
        return background, media
    media["background"] = Path(background)
    return None, media


def _lyrics_or_die(pipe: Pipeline, song: SongDir):
    lyrics = pipe.lyrics(song)
    if lyrics is None:
        raise DeepcutsError(f"no lyrics yet: add lyrics.txt or lyrics.lrc to {song.root}")
    return lyrics


def _print_flagged(song: SongDir, cfg: Config) -> None:
    from deepcuts.stages.align.postprocess import low_confidence

    aln = song.load_alignment()
    flagged = low_confidence(aln.lines, cfg.align.low_confidence, cfg.align.low_word_confidence)
    if not flagged:
        out.print("[green]All lines aligned confidently.[/]")
        return
    table = Table(
        title=f"{len(flagged)} line(s) worth a listen", show_edge=False, header_style="bold"
    )
    table.add_column("#", justify="right")
    table.add_column("time", justify="right")
    table.add_column("conf", justify="right")
    table.add_column("line")
    for i, conf in flagged[:25]:
        line = aln.lines[i]
        table.add_row(str(i + 1), f"{line.start or 0:.2f}", f"{conf:.0%}", line.text[:70])
    out.print(table)
    out.print(f'Fix by ear: [bold]deepcuts serve "{song.name}"[/]')


@app.callback(invoke_without_command=True)
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
    version: Annotated[bool, typer.Option("--version", help="Show version and exit.")] = False,
) -> None:
    # -v is for deepcuts' own logs. Third-party DEBUG logs are noise, and some leak secrets
    # (Modal's grpc/hpack layer logs auth headers).
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    if verbose:
        logging.getLogger("deepcuts").setLevel(logging.DEBUG)
    if version:
        out.print(f"deepcuts {__version__}")
        raise typer.Exit()


@app.command()
def make(
    source: Annotated[str, typer.Argument(help="Audio file (flac/mp3/wav/...) or URL.")],
    artist: Annotated[str | None, typer.Option("--artist", "-a")] = None,
    title: Annotated[str | None, typer.Option("--title", "-t")] = None,
    album: Annotated[str | None, typer.Option("--album")] = None,
    lyrics: Annotated[
        Path | None, typer.Option("--lyrics", "-l", help=".lrc or .txt to use.")
    ] = None,
    lyrics_mode: Annotated[
        str | None,
        typer.Option(
            "--lyrics-mode",
            help="official | verify (Gemini audio-check) | transcribe (Gemini audio-only)",
        ),
    ] = None,
    language: Annotated[str | None, typer.Option(help="ISO 639-3, e.g. eng, fra, jpn.")] = None,
    backing: Annotated[str | None, typer.Option(help="keep | remove backing vocals.")] = None,
    separator: Annotated[str | None, typer.Option(help="local | mvsep")] = None,
    aligner: Annotated[str | None, typer.Option(help="qwen3 | ctc | whisperx")] = None,
    stem: Annotated[str | None, typer.Option(help="Align against: lead | vocals")] = None,
    selector: Annotated[
        bool | None,
        typer.Option(
            "--selector/--no-selector",
            help="Run frozen Phase 4.25 two-stage K-candidate selector (Cold + Anchored + SwiftF0 + 4.1A-D).",
        ),
    ] = None,
    diarize: Annotated[
        bool | None, typer.Option("--diarize/--no-diarize", help="Detect duet parts.")
    ] = None,
    asr: Annotated[
        bool, typer.Option("--asr", help="Transcribe if no lyrics exist anywhere.")
    ] = False,
    guide_vocals: Annotated[
        float | None, typer.Option(help="Mix vocals back in at this gain.")
    ] = None,
    background: Annotated[
        str | None,
        typer.Option(help='Behind the lyrics: #hex, "cover", or an image/video file.'),
    ] = None,
    cover: Annotated[
        Path | None,
        typer.Option(help="Intro image or video (default: the art embedded in the file)."),
    ] = None,
    no_video: Annotated[
        bool, typer.Option("--no-video", help="Only write .ass/.lrc/.json.")
    ] = False,
    compute: ComputeOpt = None,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """Run the whole pipeline: ingest -> lyrics -> separate -> align -> render."""
    background, media = _media_args(background, cover)
    cfg = _cfg(
        config,
        language=language,
        compute=compute,
        **{
            "separation.backing": backing,
            "separation.backend": separator,
            "align.aligner": aligner,
            "align.stem": stem,
            "align.use_selector": selector,
            "diarize.enabled": diarize,
            "lyrics.asr_fallback": True if asr else None,
            "lyrics.mode": lyrics_mode,
            "render.guide_vocals": guide_vocals,
            "render.background": background,
            "render.video": False if no_video else None,
        },
    )
    result = Pipeline(cfg, force, err).make(source, artist, title, album, lyrics, media)
    out.print()
    for kind, path in result.outputs.items():
        out.print(f"  [dim]{kind:>5}[/]  {path}")
    out.print()
    _print_flagged(result.song, cfg)


@app.command("lyrics")
def lyrics_cmd(
    song: SongArg,
    file: Annotated[Path | None, typer.Option("--file", help="Use this .lrc/.txt instead.")] = None,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode", help="official | verify (Gemini audio-check) | transcribe (Gemini audio-only)"
        ),
    ] = None,
    refetch: Annotated[
        bool, typer.Option("--refetch", help="Look lyrics up again online.")
    ] = False,
    compute: ComputeOpt = None,
    config: ConfigOpt = None,
) -> None:
    """Fetch, audio-verify, transcribe, or replace a song's lyrics."""
    cfg = _cfg(config, compute=compute, **{"lyrics.mode": mode})
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, ["lyrics"] if refetch else [], err)
    if cfg.lyrics.mode in ("verify", "transcribe") and file is None:
        draft = pipe.lyrics(sd) if cfg.lyrics.mode == "verify" else None
        stems = pipe.separate(sd)
        lyr = pipe.gemini_lyrics(sd, stems, draft=draft)
    else:
        lyr = pipe.lyrics(sd, file)
    if lyr is None:
        raise DeepcutsError("no lyrics found; pass --file or --mode transcribe")
    out.print(lyr.path)


@app.command()
def separate(
    song: SongArg, compute: ComputeOpt = None, force: ForceOpt = [], config: ConfigOpt = None
) -> None:
    """(Re)run stem separation."""
    cfg = _cfg(config, compute=compute)
    Pipeline(cfg, force, err).separate(_song(song, cfg))


@app.command()
def align(
    song: SongArg,
    aligner: Annotated[str | None, typer.Option(help="qwen3 | ctc | whisperx")] = None,
    stem: Annotated[str | None, typer.Option(help="lead | vocals")] = None,
    strategy: Annotated[str | None, typer.Option(help="islands | auto | global | anchored")] = None,
    selector: Annotated[
        bool | None,
        typer.Option(
            "--selector/--no-selector",
            help="Run frozen Phase 4.25 two-stage K-candidate selector (Cold + Anchored + SwiftF0 + 4.1A-D).",
        ),
    ] = None,
    compute: ComputeOpt = None,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """(Re)align lyrics. Re-runs automatically when you edit the lyrics file."""
    cfg = _cfg(
        config,
        compute=compute,
        **{
            "align.aligner": aligner,
            "align.stem": stem,
            "align.strategy": strategy,
            "align.use_selector": selector,
        },
    )
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, force, err)
    pipe.align(sd, _lyrics_or_die(pipe, sd), pipe.separate(sd))
    _print_flagged(sd, cfg)


@app.command("diarize")
def diarize_cmd(song: SongArg, force: ForceOpt = [], config: ConfigOpt = None) -> None:
    """Detect which singer sings each line (duets). Enables diarization for later renders too."""
    cfg = _cfg(config, **{"diarize.enabled": True})
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, force, err)
    pipe.diarize(sd, pipe.separate(sd))


@app.command()
def render(
    song: SongArg,
    guide_vocals: Annotated[
        float | None, typer.Option(help="Mix vocals back in at this gain.")
    ] = None,
    background: Annotated[
        str | None,
        typer.Option(help='Behind the lyrics: #hex, "cover", or an image/video file.'),
    ] = None,
    cover: Annotated[
        Path | None, typer.Option(help="Use this image or video as the song's intro.")
    ] = None,
    no_video: Annotated[bool, typer.Option("--no-video")] = False,
    diarize: Annotated[bool | None, typer.Option("--diarize/--no-diarize")] = None,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """Re-render outputs from the current alignment + overrides (no ML needed)."""
    background, media = _media_args(background, cover)
    cfg = _cfg(
        config,
        **{
            "render.guide_vocals": guide_vocals,
            "render.background": background,
            "render.video": False if no_video else None,
            "diarize.enabled": diarize,
        },
    )
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, force, err)
    pipe.set_media(sd, media)
    outputs = pipe.render(sd)
    for kind, path in outputs.items():
        out.print(f"  [dim]{kind:>5}[/]  {path}")


@app.command()
def nudge(
    song: SongArg,
    ms: Annotated[int, typer.Option("--ms", help="Milliseconds to add (negative = earlier).")] = 0,
    line: Annotated[
        int | None, typer.Option("--line", help="1-based line number; omit for all.")
    ] = None,
    reset: Annotated[bool, typer.Option("--reset", help="Drop all overrides.")] = False,
    rerender: Annotated[bool, typer.Option("--render/--no-render")] = True,
    config: ConfigOpt = None,
) -> None:
    """Shift timing without re-aligning: whole song, or one line."""
    from deepcuts.models import Overrides

    cfg = _cfg(config)
    sd = _song(song, cfg)
    ov = Overrides() if reset else sd.load_overrides()
    if line is None:
        ov.global_offset_ms += ms
    else:
        idx = line - 1
        ov.line_shift_ms[idx] = ov.line_shift_ms.get(idx, 0) + ms
        if not ov.line_shift_ms[idx]:
            del ov.line_shift_ms[idx]
    sd.save_overrides(ov)
    out.print(f"global {ov.global_offset_ms:+d} ms, {len(ov.line_shift_ms)} line override(s)")
    if rerender:
        Pipeline(cfg, (), err).render(sd)


@app.command()
def report(
    song: SongArg,
    stems: Annotated[
        bool, typer.Option("--stems/--no-stems", help="Check lead/backing stem leakage.")
    ] = True,
    config: ConfigOpt = None,
) -> None:
    """List low-confidence lines plus alignment and stem-separation health checks."""
    from deepcuts.evals import check_alignment, check_stem_leakage

    cfg = _cfg(config)
    sd = _song(song, cfg)
    aln = sd.load_alignment()
    out.print(f"[bold]{sd.name}[/]  aligner={aln.aligner} strategy={aln.strategy} stem={aln.stem}")
    if aln.lrc_offset is not None:
        out.print(f"LRC anchors were {aln.lrc_offset:+.2f}s off this audio (auto-corrected)")
    issues = check_alignment(aln.lines)
    if stems and sd.stems_path.exists():
        issues.extend(check_stem_leakage(sd.load_stems(), aln.lines))
    if issues:
        htable = Table(
            title=f"{len(issues)} alignment / stem health issue(s)",
            show_edge=False,
            header_style="bold",
        )
        htable.add_column("#", justify="right")
        htable.add_column("check")
        htable.add_column("detail")
        for iss in issues[:25]:
            color = "red" if iss.severity == "error" else "yellow"
            htable.add_row(str(iss.line_idx + 1), f"[{color}]{iss.code}[/]", escape(iss.detail))
        out.print(htable)
    _print_flagged(sd, cfg)


@app.command("eval")
def eval_cmd(
    song: Annotated[
        str | None,
        typer.Argument(
            help="Optional song name/substring (evaluates golden spec or health checks)."
        ),
    ] = None,
    specs_dir: Annotated[
        Path, typer.Option("--dir", help="Directory containing golden *.json specs.")
    ] = Path("evals/golden"),
    all_library: Annotated[
        bool,
        typer.Option(
            "--all", help="Audit every aligned song in your library against strict gates."
        ),
    ] = False,
    stems: Annotated[
        bool, typer.Option("--stems/--no-stems", help="Also run stem-leakage checks.")
    ] = True,
    cold: Annotated[
        bool,
        typer.Option(
            "--cold",
            help="Stage B cold eval: strip all timestamps and run generic aligner in memory against golden truth.",
        ),
    ] = False,
    cold_anchored: Annotated[
        bool,
        typer.Option(
            "--cold-anchored",
            help="DEV-ANCHORED: cold eval using frozen pre-audit machine/LRCLIB line anchors.",
        ),
    ] = False,
    cold_oracle: Annotated[
        bool,
        typer.Option(
            "--cold-oracle",
            help="DEV-ORACLE: cold eval using verified human first-word line starts (word timings stripped).",
        ),
    ] = False,
    cold_strict_oracle: Annotated[
        bool,
        typer.Option(
            "--cold-strict-oracle",
            help="DEV-STRICT-ORACLE: cold eval using verified line starts with global offset locked to 0.0s.",
        ),
    ] = False,
    unlock_holdouts: Annotated[
        bool,
        typer.Option(
            "--unlock-holdouts",
            help="Explicitly authorize evaluating blind holdout tracks listed in evals/holdouts.json.",
        ),
    ] = False,
    save_predictions: Annotated[
        Path | None,
        typer.Option(
            "--save-predictions",
            help="Save full per-word predicted timestamps, provenance, and MIREX report JSON.",
        ),
    ] = None,
    report_only: Annotated[
        bool,
        typer.Option(
            "--report-only",
            help="Exit 0 even when golden/integrity checks fail (for historical baseline logging).",
        ),
    ] = False,
    cold_lyrics: Annotated[
        bool,
        typer.Option(
            "--cold-lyrics",
            help="Stage A cold eval: run generic lyric verifier in memory and score WER/truncation vs golden text.",
        ),
    ] = False,
    verified_only: Annotated[
        bool,
        typer.Option(
            "--verified",
            help="Evaluate strictly ear_verified=true golden tracks in the library.",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Run golden regression evals (or `--cold` / `--cold-lyrics` to benchmark the generic pipeline from scratch)."""
    from deepcuts.evals import (
        GoldenSpec,
        _load_blind_input_lyrics,
        _word_error_rate,
        check_benchmark_regression_gate,
        check_official_lyric_truncation,
        enforce_holdout_unlocked,
        evaluate_song,
        is_holdout_song,
        load_benchmark_manifest,
        load_golden_specs,
        load_holdout_songs,
        strip_to_cold_lyrics,
    )
    from deepcuts.models import Alignment

    cfg = _cfg(config)
    holdout_songs = load_holdout_songs()
    if (specs_dir.parent / "holdouts.json").exists():
        holdout_songs = holdout_songs | load_holdout_songs(specs_dir.parent)
    if song is not None and not unlock_holdouts and is_holdout_song(song, holdout_songs):
        raise DeepcutsError(
            f"Holdout track matching {song!r} is locked in evals/holdouts.json; "
            "pass --unlock-holdouts only during authorized holdout validation."
        )
    specs = load_golden_specs(specs_dir) if specs_dir.exists() else []
    if all_library:
        by_name: dict[str, GoldenSpec] = {}
        for s in specs:
            try:
                sd_m = resolve_song(s.song, cfg.library_path)
                if not unlock_holdouts and is_holdout_song(sd_m.name, holdout_songs):
                    continue
                by_name[sd_m.name] = s
            except FileNotFoundError:
                if not unlock_holdouts and is_holdout_song(s.song, holdout_songs):
                    continue
                by_name[s.song] = s
        for d in sorted(p for p in cfg.library_path.glob("*/") if (p / "alignment.json").exists()):
            if not unlock_holdouts and is_holdout_song(d.name, holdout_songs):
                continue
            if d.name not in by_name:
                by_name[d.name] = GoldenSpec(song=d.name)
        specs = list(by_name.values())
    elif song is not None:
        q = song.lower()
        matched_specs = [s for s in specs if q in s.song.lower()]
        if matched_specs:
            for ms in matched_specs:
                enforce_holdout_unlocked(
                    ms.song, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs
                )
                try:
                    sd_ms = resolve_song(ms.song, cfg.library_path)
                    enforce_holdout_unlocked(
                        sd_ms.name, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs
                    )
                except FileNotFoundError:
                    pass
            specs = matched_specs
        else:
            sd_one = _song(song, cfg)
            enforce_holdout_unlocked(
                sd_one.name, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs
            )
            specs = [GoldenSpec(song=sd_one.name)]
    wc_dir = specs_dir.parent / "word_clips"
    machine_anchors_by_song: dict[str, list[float | None]] = {}
    verified_clip_songs: set[str] = set()
    if wc_dir.exists():
        import json as _json_pre

        for _wp in sorted(wc_dir.glob("*.json")):
            _cdoc = _json_pre.loads(_wp.read_text(encoding="utf-8"))
            if "song" in _cdoc and _cdoc.get("ear_verified"):
                verified_clip_songs.add(str(_cdoc["song"]))
            if "song" in _cdoc and "machine_anchors" in _cdoc:
                machine_anchors_by_song[str(_cdoc["song"])] = [
                    float(x) if x is not None else None for x in _cdoc["machine_anchors"]
                ]

    if verified_only:
        filtered: list[GoldenSpec] = []
        for s in specs:
            if s.song in verified_clip_songs or any(
                s.song.lower() in vs.lower() for vs in verified_clip_songs
            ):
                filtered.append(s)
                continue
            try:
                sd_v = resolve_song(s.song, cfg.library_path)
                if sd_v.name in verified_clip_songs or (
                    sd_v.alignment_path.exists() and sd_v.load_alignment().ear_verified
                ):
                    filtered.append(s)
            except FileNotFoundError:
                continue
        specs = filtered
    if not specs:
        raise DeepcutsError(f"no golden specs found in {specs_dir}")

    if sum(bool(x) for x in (cold, cold_anchored, cold_oracle, cold_strict_oracle)) > 1:
        raise DeepcutsError(
            "Pass at most one of --cold, --cold-anchored, --cold-oracle, or --cold-strict-oracle."
        )
    run_cold_align = cold or cold_anchored or cold_oracle or cold_strict_oracle
    anchor_mode_str = (
        "strict_oracle"
        if cold_strict_oracle
        else ("oracle" if cold_oracle else ("machine" if cold_anchored else "none"))
    )
    cold_alignments: dict[str, Alignment | None] = {}

    def _get_cold_alignment(sd_target) -> Alignment | None:
        enforce_holdout_unlocked(
            sd_target.name, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs
        )
        if not run_cold_align:
            return None
        if sd_target.name in cold_alignments:
            return cold_alignments[sd_target.name]
        if not sd_target.stems_path.exists():
            cold_alignments[sd_target.name] = None
            return None
        from deepcuts.stages.align import run_alignment
        from deepcuts.stages.lyrics import load_lyrics_file

        try:
            if sd_target.alignment_path.exists():
                gold_aln = sd_target.load_alignment()
                lrc_ancs: list[float | None] | None = None
                if cold_anchored:
                    lrc_ancs = machine_anchors_by_song.get(sd_target.name)
                    if lrc_ancs is None:
                        for fn_cand in ("lyrics.gemini.lrc", "lyrics.official.lrc", "lyrics.lrc"):
                            lrc_p = sd_target.root / fn_cand
                            if lrc_p.exists():
                                lrc_loaded = load_lyrics_file(lrc_p, source="lrc")
                                if len(lrc_loaded.lines) == len(gold_aln.lines):
                                    lrc_ancs = [ln.anchor for ln in lrc_loaded.lines]
                                    break
                cold_lyr = strip_to_cold_lyrics(
                    gold_aln.lines,
                    lrc_anchors=lrc_ancs,
                    anchor_mode=anchor_mode_str,  # type: ignore[arg-type]
                )
            elif anchor_mode_str in ("none", "machine"):
                cold_lyr, _, _ = _load_blind_input_lyrics(
                    sd_target,
                    anchor_mode=anchor_mode_str,  # type: ignore[arg-type]
                )
            else:
                cold_alignments[sd_target.name] = None
                return None
            mode_desc = (
                "DEV-STRICT-ORACLE zero-offset verified starts"
                if cold_strict_oracle
                else (
                    "DEV-ORACLE verified line starts"
                    if cold_oracle
                    else ("DEV-ANCHORED pre-audit LRC" if cold_anchored else "DEV-COLD unanchored")
                )
            )
            out.print(
                f"[cyan]· cold-align[/] {sd_target.name} ({len(cold_lyr.lines)} lines, {mode_desc})…"
            )
            c_aln = run_alignment(sd_target.load_meta(), cold_lyr, sd_target.load_stems(), cfg)
        except Exception as exc:
            err.print(f"[red]✗ cold-align failed on {sd_target.name}: {exc}[/]")
            cold_alignments[sd_target.name] = None
            return None
        cold_alignments[sd_target.name] = c_aln
        return c_aln

    mode_tag = (
        " [DEV-STRICT-ORACLE]"
        if cold_strict_oracle
        else (
            " [DEV-ORACLE]"
            if cold_oracle
            else (" [DEV-ANCHORED]" if cold_anchored else (" [DEV-COLD]" if cold else ""))
        )
    )
    table = Table(title=f"deepcuts golden evals{mode_tag}", show_edge=False, header_style="bold")
    for col in ("song", "status", "acoustic", "line start", "line end", "MAE", "max err", "issues"):
        table.add_column(col)

    saved_pred_payload: dict[str, object] = {
        "mode": anchor_mode_str if run_cold_align else "golden_disk",
        "tracks": {},
    }

    def _serialize_pred_lines(lines_obj) -> list[list[dict[str, object]]] | None:
        if lines_obj is None:
            return None
        return [
            [
                {
                    "text": w.text,
                    "start": w.start,
                    "end": w.end,
                    "confidence": w.confidence,
                    "provenance": w.provenance,
                }
                for w in ln.words
            ]
            for ln in lines_obj
        ]

    any_failed = False
    for spec in specs:
        enforce_holdout_unlocked(spec.song, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs)
        try:
            sd = resolve_song(spec.song, cfg.library_path)
        except FileNotFoundError:
            if verified_only or run_cold_align:
                any_failed = True
                table.add_row(spec.song, "[red]FAIL[/]", "–", "–", "–", "–", "–", "not in library")
            else:
                table.add_row(spec.song, "[dim]skip[/]", "–", "–", "–", "–", "–", "not in library")
            continue
        enforce_holdout_unlocked(sd.name, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs)
        aln_override = _get_cold_alignment(sd)
        if run_cold_align and aln_override is None:
            any_failed = True
            saved_pred_payload["tracks"][sd.name] = {  # type: ignore[index]
                "acoustic_health": {"passed": False, "error_count": 1, "warn_count": 0},
                "lines": None,
            }
            table.add_row(
                sd.name,
                "[red]FAIL[/]",
                "[red]FAIL[/]",
                f"0/{len(spec.lines)}",
                f"0/{len(spec.lines)}",
                "–",
                "–",
                "cold alignment failed or missing stems",
            )
            continue
        res = evaluate_song(
            sd,
            spec,
            check_stems=stems,
            alignment_override=aln_override,
            unlock_holdouts=unlock_holdouts,
            holdouts=holdout_songs,
        )
        if res.skipped:
            table.add_row(res.song_name, "[dim]skip[/]", "–", "–", "–", "–", "–", res.skipped)
            continue
        aln_saved_obj = (
            aln_override
            if run_cold_align
            else (sd.load_alignment() if sd.alignment_path.exists() else None)
        )
        s_ok_n, s_tot_n = res.line_starts_passed
        e_ok_n, e_tot_n = res.line_ends_passed
        b_ok_n, b_tot_n = res.line_boundaries_passed
        saved_pred_payload["tracks"][sd.name] = {  # type: ignore[index]
            "alignment_meta": (
                {
                    "aligner": aln_saved_obj.aligner,
                    "stem": aln_saved_obj.stem,
                    "strategy": aln_saved_obj.strategy,
                    "lrc_offset": aln_saved_obj.lrc_offset,
                    "compute_backend": cfg.compute,
                }
                if aln_saved_obj is not None
                else None
            ),
            "acoustic_health": {
                "passed": res.acoustic_health_passed,
                "error_count": res.acoustic_error_count,
                "warn_count": res.acoustic_warn_count,
                "issues": [f"L{x.line_idx + 1}:{x.code}({x.severity})" for x in res.issues],
            },
            "line_boundaries": {
                "starts_passed": f"{s_ok_n}/{s_tot_n}",
                "ends_passed": f"{e_ok_n}/{e_tot_n}",
                "combined_passed": f"{b_ok_n}/{b_tot_n}",
                "start_mae_ms": res.mae_ms,
                "end_mae_ms": res.end_mae_ms,
            },
            "lines": _serialize_pred_lines(
                aln_saved_obj.lines if aln_saved_obj is not None else None
            ),
        }
        ok = res.passed
        if not ok:
            any_failed = True
        ac_cell = "[green]OK[/]" if res.acoustic_health_passed else "[red]FAIL[/]"
        ls_cell = f"{s_ok_n}/{s_tot_n}" if s_tot_n else "–"
        le_cell = f"{e_ok_n}/{e_tot_n}" if e_tot_n else "–"
        mae = f"{res.mae_ms:.0f} ms" if res.mae_ms is not None else "–"
        mx = f"{res.max_err_ms:.0f} ms" if res.max_err_ms is not None else "–"
        iss_summary = (
            ", ".join(f"L{x.line_idx + 1}:{x.code}" for x in res.issues[:4])
            if res.issues
            else "none"
        )
        if len(res.issues) > 4:
            iss_summary += f" (+{len(res.issues) - 4})"
        table.add_row(
            res.song_name,
            "[green]PASS[/]" if ok else "[red]FAIL[/]",
            ac_cell,
            ls_cell,
            le_cell,
            mae,
            mx,
            iss_summary,
        )
        for r in res.line_results:
            if not r.passed:
                err.print(f"  [red]✗[/] {res.song_name} line {r.line}: {r.note}")

    out.print(table)

    # Stage B Word-Clip MIREX Scoreboard (+ tamper-proof DEV-AVG across all evaluated clips)
    if wc_dir.exists():
        import json as _json

        from deepcuts.evals import StrictWordClipReport, score_word_clip_strict

        wc_reports: list[StrictWordClipReport] = []
        for wp in sorted(wc_dir.glob("*.json")):
            clip = _json.loads(wp.read_text(encoding="utf-8"))
            if verified_only and not clip.get("ear_verified"):
                continue
            c_song = str(clip.get("song", ""))
            if song is not None and song.lower() not in c_song.lower():
                continue
            enforce_holdout_unlocked(
                c_song, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs
            )
            pred_lines_w = None
            resolved_key = c_song
            try:
                sd_w = resolve_song(c_song, cfg.library_path)
                enforce_holdout_unlocked(
                    sd_w.name, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs
                )
                resolved_key = sd_w.name
                if run_cold_align:
                    # NEVER fall back to cached golden alignment when running cold benchmarks!
                    c_aln_w = _get_cold_alignment(sd_w)
                    pred_lines_w = c_aln_w.lines if c_aln_w is not None else None
                elif sd_w.alignment_path.exists():
                    pred_lines_w = sd_w.load_alignment().lines
            except FileNotFoundError:
                # Skip legacy optional clip (e.g. sotc_girl) when not part of verified suite
                if not verified_only and song is None and not clip.get("ear_verified"):
                    continue
                pred_lines_w = None

            rep = score_word_clip_strict(pred_lines_w, clip)
            wc_reports.append(rep)
            if not rep.passed_integrity:
                any_failed = True
                for note in rep.integrity_errors[:3]:
                    err.print(f"  [red]✗ integrity[/] {c_song}: {note}")
                if rep.interpolated_words > 0:
                    err.print(
                        f"  [red]✗ provenance[/] {c_song}: {rep.interpolated_words}/{rep.word_count} words synthetically interpolated by fill_missing()"
                    )
            existing_tr = dict(
                saved_pred_payload["tracks"].get(resolved_key)  # type: ignore[union-attr]
                or saved_pred_payload["tracks"].get(c_song)  # type: ignore[union-attr]
                or {}
            )
            if resolved_key != c_song and resolved_key in saved_pred_payload["tracks"]:  # type: ignore[operator]
                del saved_pred_payload["tracks"][resolved_key]  # type: ignore[attr-defined]
            existing_tr["metrics"] = {
                "word_count": rep.word_count,
                "median_ae_ms": rep.median_ae_ms,
                "onset_mae_ms": rep.onset_mae_ms,
                "onset_p90_ms": rep.onset_p90_ms,
                "offset_mae_ms": rep.offset_mae_ms,
                "pco_100ms": rep.pco_100ms,
                "pco_200ms": rep.pco_200ms,
                "pco_300ms": rep.pco_300ms,
                "interpolated_words": rep.interpolated_words,
                "mismatched_words": rep.mismatched_words,
                "extra_words": rep.extra_words,
                "provenance_counts": rep.provenance_counts,
                "passed_integrity": rep.passed_integrity,
            }
            existing_tr["lines"] = _serialize_pred_lines(pred_lines_w)
            saved_pred_payload["tracks"][c_song] = existing_tr  # type: ignore[index]

        if wc_reports:
            wtable = Table(
                title=f"deepcuts word-level MIREX evals{mode_tag}",
                show_edge=False,
                header_style="bold",
            )
            for col in (
                "song",
                "words",
                "median AE",
                "onset MAE",
                "onset P90",
                "offset MAE",
                "PCO@100ms",
                "PCO@200ms",
                "interp",
                "integrity",
            ):
                wtable.add_column(col)
            for rep in wc_reports:
                integ_str = (
                    "[green]OK[/]"
                    if rep.passed_integrity
                    else f"[red]FAIL (mis={rep.mismatched_words},ext={rep.extra_words},int={rep.interpolated_words})[/]"
                )
                wtable.add_row(
                    rep.song,
                    str(rep.word_count),
                    f"{rep.median_ae_ms:.0f} ms",
                    f"{rep.onset_mae_ms:.0f} ms",
                    f"{rep.onset_p90_ms:.0f} ms",
                    f"{rep.offset_mae_ms:.0f} ms",
                    f"{rep.pco_100ms:.1f}%",
                    f"{rep.pco_200ms:.1f}%",
                    str(rep.interpolated_words),
                    integ_str,
                )
            if len(wc_reports) >= 2:
                n_r = len(wc_reports)
                tot_w = sum(r.word_count for r in wc_reports)
                tot_int = sum(r.interpolated_words for r in wc_reports)
                all_ok = all(r.passed_integrity for r in wc_reports)
                avg_summary = {
                    "track_count": n_r,
                    "word_count": tot_w,
                    "median_ae_ms": round(sum(r.median_ae_ms for r in wc_reports) / n_r, 1),
                    "onset_mae_ms": round(sum(r.onset_mae_ms for r in wc_reports) / n_r, 1),
                    "onset_p90_ms": round(sum(r.onset_p90_ms for r in wc_reports) / n_r, 1),
                    "offset_mae_ms": round(sum(r.offset_mae_ms for r in wc_reports) / n_r, 1),
                    "pco_100ms": round(sum(r.pco_100ms for r in wc_reports) / n_r, 1),
                    "pco_200ms": round(sum(r.pco_200ms for r in wc_reports) / n_r, 1),
                    "pco_300ms": round(sum(r.pco_300ms for r in wc_reports) / n_r, 1),
                    "interpolated_words": tot_int,
                    "passed_integrity": all_ok,
                }
                saved_pred_payload["dev_avg"] = avg_summary
                wtable.add_section()
                wtable.add_row(
                    f"[bold]DEV-AVG ({n_r} tracks)[/]",
                    str(tot_w),
                    f"[bold]{avg_summary['median_ae_ms']:.0f} ms[/]",
                    f"[bold]{avg_summary['onset_mae_ms']:.0f} ms[/]",
                    f"[bold]{avg_summary['onset_p90_ms']:.0f} ms[/]",
                    f"[bold]{avg_summary['offset_mae_ms']:.0f} ms[/]",
                    f"[bold]{avg_summary['pco_100ms']:.1f}%[/]",
                    f"[bold]{avg_summary['pco_200ms']:.1f}%[/]",
                    str(tot_int),
                    "[green]OK[/]" if all_ok else "[red]FAIL[/]",
                )
            out.print(wtable)

        # Enforce verified suite completeness & automated benchmark regression gates
        if verified_only:
            scored_songs = {r.song for r in wc_reports}
            for sp_req in specs:
                try:
                    exp_name = resolve_song(sp_req.song, cfg.library_path).name
                except FileNotFoundError:
                    exp_name = sp_req.song
                if exp_name not in scored_songs and not any(
                    sp_req.song.lower() in ss.lower() for ss in scored_songs
                ):
                    any_failed = True
                    err.print(f"  [red]✗ manifest[/] missing reference word clip for {exp_name}")

            gate_mode = anchor_mode_str if run_cold_align else "golden_disk"
            manifest_cand = specs_dir.parent / "benchmark_manifest.json"
            manifest_obj = (
                load_benchmark_manifest(manifest_cand)
                if (song is None and manifest_cand.exists())
                else None
            )
            gate_failures = check_benchmark_regression_gate(wc_reports, gate_mode, manifest_obj)
            for gf in gate_failures:
                any_failed = True
                err.print(f"  [red]✗ gate[/] {gf}")
            if gate_failures:
                saved_pred_payload["gate_failures"] = gate_failures

    if save_predictions is not None:
        import json as _json_out

        tracks_saved = saved_pred_payload.get("tracks") or {}
        if not tracks_saved or any(
            not isinstance(v, dict) or not v.get("lines")
            for v in tracks_saved.values()  # type: ignore[union-attr]
        ):
            any_failed = True
            err.print(
                f"  [red]✗ save-predictions[/] zero or incomplete track predictions saved to {save_predictions}"
            )
        save_predictions.parent.mkdir(parents=True, exist_ok=True)
        save_predictions.write_text(
            _json_out.dumps(saved_pred_payload, indent=2) + "\n", encoding="utf-8"
        )

    # Stage A Cold Lyric Verification Scoreboard
    if cold_lyrics and wc_dir.exists():
        import json as _json

        from deepcuts.stages.lyrics import load_lyrics_file
        from deepcuts.stages.lyrics.gemini import transcribe_or_verify_lyrics
        from deepcuts.stages.lyrics.lrc import parse_lrc
        from deepcuts.text import parse_plain

        ltable = Table(
            title="deepcuts Stage-A cold lyric verification evals",
            show_edge=False,
            header_style="bold",
        )
        for col in ("song", "gold lines", "pred lines", "WER vs gold", "truncated official"):
            ltable.add_column(col)
        for wp in sorted(wc_dir.glob("*.json")):
            clip = _json.loads(wp.read_text(encoding="utf-8"))
            if verified_only and not clip.get("ear_verified"):
                continue
            c_song = str(clip.get("song", ""))
            if song is not None and song.lower() not in c_song.lower():
                continue
            try:
                sd_l = resolve_song(c_song, cfg.library_path)
            except FileNotFoundError:
                continue
            enforce_holdout_unlocked(
                sd_l.name, unlock_holdouts=unlock_holdouts, holdouts=holdout_songs
            )
            if not sd_l.stems_path.exists():
                continue
            st_l = sd_l.load_stems()
            target_v = st_l.lead if (st_l.lead and st_l.lead.exists()) else st_l.vocals
            off_p = sd_l.root / "lyrics.official.lrc"
            draft_txt = off_p.read_text(encoding="utf-8") if off_p.exists() else None
            mode_l = "verify" if draft_txt else "transcribe"
            content, kind, _ = transcribe_or_verify_lyrics(
                target_v,
                sd_l.load_meta(),
                mode=mode_l,  # type: ignore[arg-type]
                draft_lyrics=draft_txt,
                model=cfg.lyrics.gemini_model,
                api_key_env=cfg.lyrics.gemini_api_key_env,
            )
            pred_lines = parse_lrc(content) if kind == "lrc" else parse_plain(content)
            gold_words = [w[0] for e in clip.get("lines", []) for w in e["words"]]
            pred_words = [w.text for ln in pred_lines for w in ln.words]
            wer = _word_error_rate(gold_words, pred_words)
            trunc = 0
            if off_p.exists():
                off_lyr = load_lyrics_file(off_p, source="official")
                trunc = len(check_official_lyric_truncation(pred_lines, off_lyr.lines))
            ltable.add_row(
                c_song,
                str(len(clip.get("lines", []))),
                str(len(pred_lines)),
                f"{wer * 100:.1f}%",
                str(trunc),
            )
        out.print(ltable)

    # also fail when evaluating golden specs in cold mode if stems/alignment returned None
    for spec_chk in specs:
        try:
            chk_key = resolve_song(spec_chk.song, cfg.library_path).name
        except FileNotFoundError:
            chk_key = spec_chk.song
        if run_cold_align and cold_alignments.get(chk_key) is None:
            any_failed = True
    if any_failed and not report_only:
        raise typer.Exit(1)


@app.command("blind-eval")
def blind_eval(
    out_file: Annotated[
        Path,
        typer.Option(
            "--out",
            help="Destination JSON artifact for blind holdout predictions (refuses to overwrite by default).",
        ),
    ],
    song: Annotated[
        list[str] | None,
        typer.Option(
            "--song",
            "-s",
            help="Target holdout song(s) (defaults to all locked tracks in evals/holdouts.json).",
        ),
    ] = None,
    anchored: Annotated[
        bool,
        typer.Option(
            "--anchored",
            help="Run BLIND-ANCHORED using raw .lrc timestamps (default: BLIND-COLD untimed text).",
        ),
    ] = False,
    selector: Annotated[
        bool,
        typer.Option(
            "--selector",
            help="Run BLIND-SELECTOR K-candidate two-stage selector using frozen model weights.",
        ),
    ] = False,
    selector_model: Annotated[
        Path | None,
        typer.Option(
            "--selector-model",
            help="Frozen selector bundle JSON path for --selector (defaults to Config().align.selector_model).",
        ),
    ] = None,
    unlock_holdouts: Annotated[
        bool,
        typer.Option(
            "--unlock-holdouts",
            help="Explicitly authorize blind validation on locked holdouts (required).",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Allow overwriting an existing --out blind prediction artifact.",
        ),
    ] = False,
    evals_dir: Annotated[
        Path,
        typer.Option("--evals-dir", help="Evals root directory containing holdouts.json."),
    ] = Path("evals"),
    lyrics_file: Annotated[
        Path | None,
        typer.Option(
            "--lyrics-file",
            help="Explicit untimed/LRC lyrics file (only valid when targeting a single --song).",
        ),
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """Dedicated blind holdout validation runner (saves full predictions + SHA-256 provenance independently of word-clip references)."""
    from deepcuts.evals import run_blind_holdout

    cfg = _cfg(config)
    if anchored and selector:
        err.print("[red]✗ blind-eval blocked:[/] Pass at most one of --anchored or --selector.")
        raise typer.Exit(1)
    if lyrics_file is not None and (not song or len(song) != 1):
        raise DeepcutsError("--lyrics-file requires targeting exactly one --song.")
    lyr_map = {song[0]: lyrics_file} if (lyrics_file is not None and song) else None
    eff_mode: str = "selector" if selector else ("machine" if anchored else "none")
    if not evals_dir.exists():
        err.print(f"[red]✗ blind-eval blocked:[/] Evals directory not found: {evals_dir}")
        raise typer.Exit(1)
    try:
        payload, all_ok = run_blind_holdout(
            cfg,
            out_file,
            songs=song,
            anchor_mode=eff_mode,  # type: ignore[arg-type]
            selector_bundle_path=selector_model,
            unlock_holdouts=unlock_holdouts,
            overwrite=overwrite,
            evals_root=evals_dir,
            lyrics_files=lyr_map,
        )
    except DeepcutsError as exc:
        err.print(f"[red]✗ blind-eval blocked:[/] {exc}")
        raise typer.Exit(1) from exc

    btable = Table(
        title=f"deepcuts blind holdout validation [{payload['benchmark']}]",
        show_edge=False,
        header_style="bold",
    )
    for col in ("song", "words", "interp", "integrity", "acoustic", "aligner", "stem", "elapsed"):
        btable.add_column(col)
    tracks_dict: dict[str, dict] = payload.get("tracks", {})  # type: ignore[assignment]
    for sname, tr in tracks_dict.items():
        integ = tr["integrity"]
        ac = tr["acoustic_health"]
        am = tr["alignment_meta"]
        btable.add_row(
            sname,
            str(integ["word_count"]),
            str(integ["interpolated_words"]),
            "[green]OK[/]" if integ["passed"] else "[red]FAIL[/]",
            "[green]OK[/]"
            if ac["passed"]
            else f"[yellow]WARN/ERR ({ac['error_count']}e/{ac['warn_count']}w)[/]",
            str(am.get("aligner") or "–"),
            str(am.get("stem") or "–"),
            f"{tr['elapsed_s']:.1f}s",
        )
    out.print(btable)
    out.print(
        f"[green]✓[/] blind predictions saved to {out_file} "
        f"(commit={payload['git_short_commit']}, compute={payload['compute_backend']}, "
        f"config_sha256={str(payload['config_sha256'])[:12]})"
    )
    if not all_ok:
        err.print("[red]✗ blind holdout validation failed integrity checks[/]")
        raise typer.Exit(1)


@app.command()
def inspect(
    song: SongArg,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
    config: ConfigOpt = None,
) -> None:
    """Generate an interactive vocal-waveform + word-alignment plot (`out/inspect.html`)."""
    from deepcuts.stages.render.inspect_plot import write_inspect_html

    cfg = _cfg(config)
    sd = _song(song, cfg)
    dst = write_inspect_html(sd)
    out.print(f"[green]✓[/] inspect   {dst}")
    if open_browser:
        webbrowser.open(dst.as_uri())


@app.command()
def serve(
    song: SongArg,
    port: Annotated[int, typer.Option(help="Port for the local editor.")] = 8765,
    host: Annotated[
        str, typer.Option(help="Use 0.0.0.0 to open it from a phone on your Wi-Fi.")
    ] = "127.0.0.1",
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
    config: ConfigOpt = None,
) -> None:
    """Open the in-browser timing editor for a song."""
    from deepcuts.serve import serve as make_server

    cfg = _cfg(config)
    sd = _song(song, cfg)
    httpd = make_server(sd, cfg, host, port)
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    out.print(f"Timing editor for [bold]{sd.name}[/] at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


@app.command()
def worker(
    host: Annotated[
        str, typer.Option(help="Bind address (use 0.0.0.0 for LAN / Tailscale).")
    ] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="HTTP port for the GPU worker.")] = 8787,
    device: Annotated[str, typer.Option(help="auto | cuda | mps | cpu")] = "auto",
    config: ConfigOpt = None,
) -> None:
    """Run a self-hosted GPU worker daemon (e.g. on a spare RTX 2080 PC) for `--compute worker`."""
    from deepcuts.remote.http_worker import LocalGpuEngine, make_worker_server

    cfg = _cfg(config)
    tok = os.environ.get(cfg.worker.token_env, "").strip() or None
    eng = LocalGpuEngine(device=device)
    srv = make_worker_server(host, port, token=tok, device=device, engine=eng)
    auth_note = f"auth=${cfg.worker.token_env}" if tok else "no auth token (LAN mode)"
    out.print(
        f"deepcuts GPU worker listening on [bold]http://{host}:{port}[/] "
        f"({eng.gpu_name}, {eng.vram_gb:.1f} GB VRAM, device={eng.device}, {auth_note})"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


@app.command("batch")
def batch_cmd(
    inputs: Annotated[
        list[Path],
        typer.Argument(
            help="Audio files or folders of audio files (.flac/.mp3/.wav/.m4a) to process."
        ),
    ],
    compute: ComputeOpt = None,
    aligner: Annotated[str | None, typer.Option(help="qwen3 | ctc | whisperx")] = None,
    no_video: Annotated[
        bool,
        typer.Option(
            "--no-video/--video", help="Skip MP4 render (fast stem + JSON catalogue mode)."
        ),
    ] = True,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """Batch-import tracks through separation + alignment + strict `ready_for_publish` quality gate."""
    from deepcuts.evals import ready_for_publish

    cfg = _cfg(
        config,
        compute=compute,
        **{"align.aligner": aligner, "render.video": False if no_video else None},
    )
    exts = {".flac", ".mp3", ".wav", ".m4a", ".ogg", ".opus", ".aac"}
    files: list[Path] = []
    for p in inputs:
        if p.is_dir():
            files.extend(
                sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in exts)
            )
        elif p.is_file():
            files.append(p)
    if not files:
        raise DeepcutsError("no audio files found in inputs")

    pipe = Pipeline(cfg, force, err)
    table = Table(
        title=f"batch catalogue run ({len(files)} track(s))", show_edge=False, header_style="bold"
    )
    for col in ("track", "status", "detail"):
        table.add_column(col)

    ready_n = review_n = fail_n = 0
    for idx, f in enumerate(files, 1):
        err.print(f"[dim]({idx}/{len(files)})[/] [bold]{f.name}[/]")
        try:
            res = pipe.make(str(f))
            aln = res.song.load_alignment()
            ok, blocking = ready_for_publish(aln.lines)
            if ok:
                ready_n += 1
                table.add_row(res.song.name, "[green]READY[/]", f"{len(aln.lines)} lines clean")
            else:
                review_n += 1
                summary = ", ".join(f"L{x.line_idx + 1}:{x.code}" for x in blocking[:4])
                table.add_row(res.song.name, "[yellow]QUARANTINE[/]", summary)
        except Exception as exc:
            fail_n += 1
            table.add_row(f.name, "[red]ERROR[/]", escape(str(exc))[:80])

    out.print()
    out.print(table)
    out.print(
        f"[green]{ready_n} ready[/], [yellow]{review_n} quarantined for review[/], [red]{fail_n} failed[/]"
    )


@app.command("ls")
def list_songs(config: ConfigOpt = None) -> None:
    """List songs in your library."""
    cfg = _cfg(config)
    lib = cfg.library_path
    table = Table(show_edge=False, header_style="bold")
    for col in ("song", "lyrics", "stems", "aligned", "video"):
        table.add_column(col)
    tick = lambda ok: "[green]✓[/]" if ok else "[dim]–[/]"  # noqa: E731
    for d in sorted(p for p in lib.glob("*/") if (p / "meta.json").exists()):
        sd = SongDir(d)
        video = any(sd.out_dir.glob("*.mp4"))
        table.add_row(
            sd.name,
            tick(sd.lyrics_file()),
            tick(sd.stems_path.exists()),
            tick(sd.alignment_path.exists()),
            tick(video),
        )
    out.print(table if table.row_count else f"[dim]library is empty: {lib}[/]")


@app.command()
def doctor(config: ConfigOpt = None) -> None:
    """Check system dependencies, optional extras and hardware."""
    from deepcuts import audio

    cfg = _cfg(config)
    rows: list[tuple[str, bool, str]] = []
    rows.append(("python", sys.version_info >= (3, 11), sys.version.split()[0]))
    for binary in ("ffmpeg", "ffprobe"):
        try:
            rows.append((binary, True, audio.require(binary)))
        except DeepcutsError as exc:
            rows.append((binary, False, str(exc)))
    rows.append(("ffmpeg libass", audio.has_filter("ass"), "needed to burn karaoke subtitles"))
    extras = {
        "audio_separator": "separate",
        "ctc_forced_aligner": "align",
        "whisperx": "see README",
        "pyannote.audio": "diarize",
        "yt_dlp": "download",
        "syncedlyrics": "lyrics",
    }
    for module, extra in extras.items():
        found = importlib.util.find_spec(module.split(".")[0]) is not None
        how = "see README > WhisperX" if extra == "see README" else f"uv sync --extra {extra}"
        rows.append((module, found, "installed" if found else f"optional: {how}"))
    if importlib.util.find_spec("torch"):
        from deepcuts.stages.align import resolve_device

        dev = resolve_device("auto")
        rows.append(
            ("torch device", True, dev + ("" if dev != "cpu" else " (separation will be slow)"))
        )
    for name, env in (
        ("HF token", cfg.diarize.hf_token_env),
        ("MVSEP token", cfg.mvsep.api_token_env),
    ):
        rows.append(
            (
                name,
                bool(os.environ.get(env)),
                f"${env}" + ("" if os.environ.get(env) else " not set (optional)"),
            )
        )
    if cfg.compute == "modal" or importlib.util.find_spec("modal"):
        has_modal = importlib.util.find_spec("modal") is not None
        token = Path("~/.modal.toml").expanduser().exists() or bool(
            os.environ.get("MODAL_TOKEN_ID")
        )
        gpu = cfg.modal.gpu if isinstance(cfg.modal.gpu, str) else " > ".join(cfg.modal.gpu)
        detail = f"compute = {cfg.compute}, gpu = {gpu}"
        if not has_modal:
            detail += " (uv sync --extra modal)"
        elif not token:
            detail += " (run: uv run modal token new)"
        rows.append(("modal", has_modal and token, detail))
    if cfg.compute == "worker":
        from deepcuts.remote.http_worker import ping_worker

        try:
            info = ping_worker(cfg)
            rows.append(
                (
                    "worker",
                    True,
                    f"{cfg.worker.url} -> {info.get('gpu')} ({info.get('vram_gb')} GB)",
                )
            )
        except DeepcutsError as exc:
            rows.append(("worker", False, str(exc)))
    from deepcuts.phase12_singing_aligner import (
        Phase12SingingAlignerConfig,
        resolve_phase12_runtime_paths,
    )

    p12_probe = resolve_phase12_runtime_paths(
        Phase12SingingAlignerConfig(
            model_dir=cfg.align.phase12_singing_model_dir,
            fusion=cfg.align.phase12_singing_fusion,
            fusion_model=cfg.align.phase12_singing_fusion_model,
            python_executable=cfg.align.phase12_singing_python,
            lid_model=cfg.align.phase12_singing_lid_model,
            consensus_mode=cfg.align.phase12_consensus_mode,
            secondary_model_dir=cfg.align.phase12_secondary_model_dir,
            w2vbert_model_dir=cfg.align.phase12_w2vbert_model_dir,
        )
    )
    p12_ready = bool(p12_probe.model_dir and Path(p12_probe.model_dir).exists())
    if p12_ready:
        parts = [Path(p12_probe.model_dir).name]
        if p12_probe.secondary_model_dir and Path(p12_probe.secondary_model_dir).exists():
            parts.append("300m")
        if p12_probe.w2vbert_model_dir and Path(p12_probe.w2vbert_model_dir).exists():
            parts.append("w2v-bert")
        p12_detail = (
            f"{' + '.join(parts)} "
            f"(fusion={p12_probe.fusion}, consensus={p12_probe.consensus_mode}, opt-in)"
        )
    else:
        p12_detail = "optional: install echora-kara under ~/.cache/deepcuts/phase12"
    rows.append(("phase12 singing", p12_ready, p12_detail))
    rows.append(("library", True, str(cfg.library_path)))
    table = Table(show_edge=False, show_header=False)
    for name, ok, detail in rows:
        table.add_row("[green]✓[/]" if ok else "[yellow]·[/]", name, f"[dim]{escape(detail)}[/]")
    out.print(table)


@app.command()
def preflight(
    song: Annotated[
        str | None,
        typer.Argument(help="Song folder / substring (or omit when passing --all or --room-json)."),
    ] = None,
    room_json: Annotated[
        Path | None,
        typer.Option(
            "--room-json",
            help="Audit a published/staged Studio room JSON payload directly (all versions).",
        ),
    ] = None,
    registry: Annotated[
        Path | None,
        typer.Option(
            "--registry",
            help="Audit published room JSONs in <registry>/rooms/*.json via <registry>/tracks.json.",
        ),
    ] = None,
    all_songs: Annotated[
        bool,
        typer.Option("--all", "-A", help="Audit all non-sealed tracks in library or --registry."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON preflight report."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write JSON preflight report to this path."),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict/--no-strict",
            help="Exit non-zero when any blocking FAIL issue (shift/overlap/unaligned) is detected.",
        ),
    ] = True,
    min_gap: Annotated[
        float,
        typer.Option("--min-gap", help="Minimum uncovered vocal duration (seconds) to inspect."),
    ] = 2.3,
    include_sealed: Annotated[
        bool,
        typer.Option(
            "--include-sealed",
            help="Unlock sealed blind holdout / prospective freeze tracks (off by default).",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Pre-publish timing-shift, uncovered-singing, and structural sanity check."""
    import json as _json

    from deepcuts.preflight import (
        run_library_preflight,
        run_registry_preflight,
        run_room_json_preflight,
        run_song_preflight,
    )

    if song is None and room_json is None and not all_songs and registry is None:
        raise DeepcutsError(
            "Pass a song name/substring, --room-json <PATH>, --registry <DIR>, or --all."
        )
    cfg = _cfg(config)

    if all_songs or (registry is not None and song is None and room_json is None):
        if registry is not None:
            payload = run_registry_preflight(
                registry,
                library_root=cfg.library_path,
                include_sealed=include_sealed,
                min_uncovered_gap_s=min_gap,
            )
        else:
            payload = run_library_preflight(
                cfg.library_path,
                include_sealed=include_sealed,
                min_uncovered_gap_s=min_gap,
            )
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(_json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
        if as_json:
            out.print_json(_json.dumps(payload))
        else:
            summ = payload["summary"]
            cats = payload["uncovered_stretches_by_category"]
            src_lbl = "Registry Room JSONs" if registry is not None else "Library"
            table = Table(
                title=(
                    f"Preflight Audit ({src_lbl}) — {summ['evaluated']} evaluated "
                    f"([green]{summ['pass']} pass[/], [yellow]{summ['warn']} warn[/], "
                    f"[red]{summ['fail']} fail[/], [dim]{summ['skipped_sealed']} sealed skipped[/])"
                ),
                show_edge=False,
                header_style="bold",
            )
            table.add_column("Status")
            table.add_column("Song")
            table.add_column("P01 / LRC", justify="right")
            table.add_column("Shift", justify="right")
            table.add_column("Findings")
            for row in payload["songs"]:
                st = row["status"]
                if st in ("skipped_sealed", "skipped_unaligned"):
                    continue
                badge = (
                    "[red]FAIL[/]"
                    if st == "fail"
                    else ("[yellow]WARN[/]" if st == "warn" else "[green]PASS[/]")
                )
                p01 = (
                    f"{row['first_line_start_s']:.1f}s"
                    if row["first_line_start_s"] is not None
                    else "-"
                )
                if row["first_lrc_anchor_s"] is not None:
                    p01 += f" / {row['first_lrc_anchor_s']:.1f}s"
                sh = (
                    f"{row['median_anchor_shift_s']:+.2f}s"
                    if row["median_anchor_shift_s"] is not None
                    else "-"
                )
                notable = [
                    iss["detail"]
                    for iss in row["issues"]
                    if iss["severity"] in ("fail", "warn") or st != "pass"
                ]
                if not notable and row["uncovered_stretches"]:
                    notable = [
                        f"{len(row['uncovered_stretches'])} info span(s) (backing pad / crowd)"
                    ]
                table.add_row(
                    badge,
                    escape(row["song"]),
                    p01,
                    sh,
                    escape("; ".join(notable[:2]) or "clean"),
                )
            out.print(table)
            out.print(
                f"[dim]Uncovered stretches: {cats['likely_untranscribed_singing']} likely missing lyrics, "
                f"{cats['wordless_vocal_or_backing_pad']} wordless/backing pad, "
                f"{cats['crowd_or_nonvocal_bleed']} crowd/bleed.[/]"
            )
        if strict and payload["summary"]["fail"] > 0:
            raise typer.Exit(code=1)
        return

    if room_json is not None:
        sd_opt = _song(song, cfg) if song is not None else None
        rep = run_room_json_preflight(
            room_json,
            song=sd_opt,
            library_root=cfg.library_path,
            include_sealed=include_sealed,
            min_uncovered_gap_s=min_gap,
        )
    else:
        assert song is not None
        sd = _song(song, cfg)
        rep = run_song_preflight(
            sd,
            include_sealed=include_sealed,
            min_uncovered_gap_s=min_gap,
        )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(_json.dumps(rep.to_dict(), indent=2, ensure_ascii=False) + "\n", "utf-8")
    if as_json:
        out.print_json(_json.dumps(rep.to_dict()))
    else:
        badge = (
            "[red]FAIL[/]"
            if rep.status == "fail"
            else ("[yellow]WARN[/]" if rep.status == "warn" else "[green]PASS[/]")
        )
        ver_note = (
            f", versions={','.join(rep.checked_versions)}" if rep.source_kind == "room_json" else ""
        )
        out.print(
            f"{badge} [bold]{escape(rep.song)}[/] ({rep.line_count} lines, {rep.word_count} words{ver_note})"
        )
        for iss in rep.issues:
            c = "red" if iss.severity == "fail" else ("yellow" if iss.severity == "warn" else "dim")
            out.print(
                f"  [{c}]{iss.severity.upper():<4}[/] [{escape(iss.code)}] {escape(iss.detail)}"
            )
    if strict and rep.fail_count > 0:
        raise typer.Exit(code=1)


@app.command("publish-room")
def publish_room_cmd(
    song: SongArg,
    registry: Annotated[
        Path,
        typer.Option("--registry", "-r", help="Path to no-rae-web registry directory."),
    ],
    slug: Annotated[
        str | None,
        typer.Option("--slug", "-s", help="Room slug (defaults to slugified song title)."),
    ] = None,
    force_ear_verified: Annotated[
        bool,
        typer.Option(
            "--force-ear-verified",
            help="Explicitly allow overwriting an ear_verified live room JSON.",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Export `<registry>/rooms/<slug>.json`, gating on room-JSON preflight and ear-verified protection."""
    from deepcuts.publish import publish_room_from_library

    cfg = _cfg(config)
    sd = _song(song, cfg)
    out_p, rep = publish_room_from_library(
        sd,
        cfg,
        registry_root=registry,
        slug=slug,
        allow_overwrite_ear_verified=force_ear_verified,
        strict_preflight=True,
    )
    out.print(
        f"[green]✓[/] published [bold]{escape(out_p.name)}[/] -> {escape(str(out_p))} "
        f"(preflight={rep.status.upper()}, warns={rep.warn_count})"
    )


@app.command("sync-live-room")
def sync_live_room_cmd(
    song: SongArg,
    registry: Annotated[
        Path,
        typer.Option("--registry", "-r", help="Path to no-rae-web registry directory."),
    ],
    slug: Annotated[
        str,
        typer.Option("--slug", "-s", help="Live room slug in <registry>/rooms/<slug>.json."),
    ],
    config: ConfigOpt = None,
) -> None:
    """Back up local library alignment/lyrics and sync an ear-verified live room JSON into the library."""
    from deepcuts.publish import sync_live_room_to_library

    cfg = _cfg(config)
    sd = _song(song, cfg)
    res = sync_live_room_to_library(sd, registry_root=registry, slug=slug, backup=True)
    out.print(
        f"[green]✓[/] synced live room [bold]{escape(slug)}[/] -> {escape(sd.name)} "
        f"(ear_verified={res['ear_verified']}, lines={res['lines']}, backups={len(res['backups_created'])})"
    )


@app.command("verify-registry-deploy")
def verify_registry_deploy_cmd(
    registry: Annotated[
        Path,
        typer.Option("--registry", "-r", help="Outgoing no-rae-web registry directory to deploy."),
    ],
    baseline_registry: Annotated[
        Path | None,
        typer.Option(
            "--baseline-registry",
            "-b",
            help="Optional live S3 registry snapshot directory to enforce ear-verified overwrite protection.",
        ),
    ] = None,
    allow_overwrite_ear_verified_slugs: Annotated[
        str | None,
        typer.Option(
            "--allow-overwrite-ear-verified-slugs",
            help="Comma-separated allowlist of specific ear_verified room slugs permitted to change.",
        ),
    ] = None,
    full_acoustic_preflight: Annotated[
        bool,
        typer.Option(
            "--full-acoustic-preflight",
            help="Force local-WAV acoustic preflight even on rooms byte-identical to live baseline.",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Pre-deploy gate for `no-rae-web/scripts/deploy.sh`: checks ear-verified protection and room-JSON preflight."""
    from deepcuts.publish import verify_registry_deploy_guard

    cfg = _cfg(config)
    res = verify_registry_deploy_guard(
        registry,
        baseline_registry_root=baseline_registry,
        library_root=cfg.library_path,
        allowed_overwrite_ear_verified_slugs=allow_overwrite_ear_verified_slugs or (),
        full_acoustic_preflight=full_acoustic_preflight,
    )
    s = res["preflight"]["summary"]
    out.print(
        f"[green]✓[/] registry deploy preflight passed "
        f"(evaluated={s['evaluated']}, acoustic={res['acoustic_checked_count']}, "
        f"unchanged={res['acoustic_skipped_unchanged_count']}, "
        f"pass={s['pass']}, warn={s['warn']}, fail={s['fail']}, "
        f"baseline_checked={res['baseline_checked']})"
    )


@app.command()
def singers(
    song: Annotated[
        str | None,
        typer.Argument(help="Song folder / substring (or omit when passing --artist)."),
    ] = None,
    artist: Annotated[
        str | None,
        typer.Option(
            "--artist", "-a", help="Batch-attribute and inspect all library songs by artist."
        ),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option(
            "--refresh", "-r", help="Force recomputing singer_attribution.json sidecar(s)."
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print raw singer_attribution.json payload."),
    ] = False,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="Override singer_attribution.backend encoder ID."),
    ] = None,
    catalog_link: Annotated[
        bool | None,
        typer.Option(
            "--catalog-link/--no-catalog-link",
            help="Pool voiceprints across sibling artist tracks (per-song by default).",
        ),
    ] = None,
    allow_noncommercial: Annotated[
        bool | None,
        typer.Option(
            "--allow-noncommercial/--no-allow-noncommercial",
            help="Permit voice models licensed for non-commercial use only (off by default).",
        ),
    ] = None,
    benchmark: Annotated[
        bool,
        typer.Option(
            "--benchmark",
            help="Evaluate per-song sidecars against provisional corpus, baselines, and solo controls.",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Inspect or refresh the background UI-decoupled `singer_attribution.json` sidecar."""
    if song is None and artist is None and not benchmark:
        raise DeepcutsError("Pass a song name/substring, --artist <NAME>, or --benchmark.")
    cfg = _cfg(
        config,
        **{
            "singer_attribution.enabled": True,
            "singer_attribution.backend": backend,
            "singer_attribution.non_blocking": False,
            "singer_attribution.catalog_link": catalog_link,
            "singer_attribution.allow_noncommercial": allow_noncommercial,
        },
    )
    # Asking for a different method must not show what another one saved earlier.
    update = refresh or backend is not None or allow_noncommercial is not None
    pipe = Pipeline(cfg, force=("singers",) if refresh else ())

    if benchmark:
        import json as _json

        from deepcuts.singer_attribution import (
            compute_song_singer_attribution,
            evaluate_against_provisional_corpus,
        )

        corpus_p = (
            Path(__file__).resolve().parents[2]
            / "evals"
            / "corpus"
            / "singer_attribution_ear_provisional_v1.json"
        )
        cdoc = _json.loads(corpus_p.read_text(encoding="utf-8"))
        sidecars = {}
        for s_name in sorted(cdoc["songs"]):
            sd = _song(s_name, cfg)
            if update or not sd.singer_attribution_path.exists():
                pipe.attribute_singers(sd)
            sidecars[s_name] = sd.load_singer_attribution()
        solo_sc = {}
        for ctrl_name in cdoc.get("solo_negative_controls", []):
            sd_c = _song(ctrl_name, cfg)
            solo_sc[ctrl_name] = compute_song_singer_attribution(
                song_name=sd_c.name,
                meta=sd_c.load_meta(),
                alignment=sd_c.load_alignment(),
                stems=sd_c.load_stems(),
                backend_id=cfg.singer_attribution.backend,
                allow_noncommercial=cfg.singer_attribution.allow_noncommercial,
                stickiness=cfg.singer_attribution.stickiness,
            )
        report = evaluate_against_provisional_corpus(corpus_p, sidecars, solo_sc)
        out.print_json(_json.dumps(report))
        return

    targets: list[SongDir] = []
    if artist is not None:
        needle = artist.strip().lower()
        for d in sorted(cfg.library_path.glob("*/")):
            sd = SongDir(d)
            if (
                sd.meta_path.exists()
                and sd.alignment_path.exists()
                and sd.stems_path.exists()
                and sd.load_meta().artist.strip().lower() == needle
            ):
                targets.append(sd)
        if not targets:
            raise DeepcutsError(
                f"No aligned songs found for artist {artist!r} in {cfg.library_path}"
            )
    else:
        assert song is not None
        targets.append(_song(song, cfg))

    payloads = []
    for sd in targets:
        if update or not sd.singer_attribution_path.exists():
            pipe.attribute_singers(sd)
        if not sd.singer_attribution_path.exists():
            raise DeepcutsError(f"No singer_attribution.json available for {sd.name!r}")
        attr = sd.load_singer_attribution()
        if as_json:
            payloads.append(attr.model_dump(mode="json"))
            continue
        diag = attr.diagnosis
        hdr = (
            f"[bold]{escape(attr.artist)} — {escape(attr.title)}[/]  "
            f"([cyan]{'multi-singer' if diag.is_likely_multi_singer else 'solo'}[/], "
            f"sep={diag.vocal_tract_separation:.2f}, sil={diag.vocal_tract_silhouette:.2f}, "
            f"linked={len(diag.catalog_linked_songs)}, backend={attr.backend_id})"
        )
        table = Table(title=hdr, show_edge=False, header_style="bold")
        table.add_column("Line", justify="right")
        table.add_column("Time", justify="right")
        table.add_column("Pred")
        table.add_column("Conf")
        table.add_column("F0 Hz", justify="right")
        table.add_column("Proj", justify="right")
        table.add_column("Harm/Pedal", justify="right")
        table.add_column("Ref")
        table.add_column("Lyric")
        for ln in attr.lines:
            t_str = (
                f"{ln.start_s:.1f}-{ln.end_s:.1f}s"
                if ln.start_s is not None and ln.end_s is not None
                else "-"
            )
            pred_str = ln.predicted_singer_name or ln.predicted_label
            if ln.also_heard:
                pred_str += f" (+{ln.also_heard} behind)"
            f0_str = f"{ln.evidence.f0_median_hz:.0f}" if ln.evidence.f0_median_hz else "-"
            p_str = (
                f"{ln.evidence.tract_axis_projection:+.2f}"
                if ln.evidence.tract_axis_projection is not None
                else "-"
            )
            hp_str = f"{ln.evidence.octave_harmony_ratio:.2f}/{ln.evidence.pedal_lock_score:.2f}"
            ref_labels = [
                f"{k.replace('gemini_blind_', '')}:{v.get('label')}"
                for k, v in ln.reference_annotations.items()
            ]
            table.add_row(
                ln.line_id,
                t_str,
                pred_str,
                f"{ln.confidence} ({ln.posterior_prob:.0%})",
                f0_str,
                p_str,
                hp_str,
                ", ".join(ref_labels) or "-",
                escape(ln.text[:44]),
            )
        out.print(table)
    if as_json:
        import json as _json

        out.print_json(_json.dumps(payloads[0] if len(payloads) == 1 else payloads))


@app.command("mvsep-algorithms")
def mvsep_algorithms(
    query: Annotated[
        str, typer.Argument(help="Filter by name, e.g. 'karaoke' or 'roformer'.")
    ] = "",
) -> None:
    """List MVSEP sep_type ids and model options (for the mvsep config section)."""
    from deepcuts.stages.separate.mvsep import list_algorithms

    for algo in list_algorithms():
        name = str(algo.get("name", ""))
        if query.lower() not in name.lower():
            continue
        out.print(f"[bold]{algo.get('render_id')}[/]  {name}")
        for fld in algo.get("algorithm_fields") or []:
            opts = fld.get("options")
            if isinstance(opts, dict):
                preview = ", ".join(f"{k}={v}" for k, v in list(opts.items())[:12])
                out.print(f"     [dim]{fld.get('name')}: {preview}[/]")


def run() -> None:
    try:
        app()
    except DeepcutsError as exc:
        err.print(f"[red]✗[/] {exc}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    run()
