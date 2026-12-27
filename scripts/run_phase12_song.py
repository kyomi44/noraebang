#!/usr/bin/env python3
"""Run Phase 12 Singing-Trained Alignment (`echora-kara-700m-muq` + Phase 11.1 Pillar B) on any deepcuts song.

Safe by default: stages a non-destructive read-only-symlinked preview folder under
`~/.cache/deepcuts/phase12/previews/<slug>` (leaving `~/deepcuts/<Song>` untouched), exports
`out/studio_room.json`, runs `preflight.py`, and optionally launches the Norae Studio UI preview
server (`scripts/preview_studio_room.py`). Pass `--in-place` only when explicitly updating a song
folder (still refuses to overwrite `ear_verified=True` without `--force-ear-verified`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.acoustic_signals import extract_label_free_acoustic_profile  # noqa: E402
from deepcuts.config import Config  # noqa: E402
from deepcuts.errors import DeepcutsError  # noqa: E402
from deepcuts.models import Alignment, SongMeta  # noqa: E402
from deepcuts.phase12_singing_aligner import (  # noqa: E402
    DEFAULT_PHASE12_CACHE_DIR,
    Phase12SingingAlignerConfig,
    resolve_phase12_runtime_paths,
    run_phase12_singing_aligner,
)
from deepcuts.preflight import run_song_preflight  # noqa: E402
from deepcuts.stages.align.islands import extract_vocal_features  # noqa: E402
from deepcuts.stages.lyrics import load_lyrics_file  # noqa: E402
from deepcuts.stages.render import export_studio_room_json, run_render  # noqa: E402
from deepcuts.stem_router import route_song_karaoke_stems  # noqa: E402
from deepcuts.workspace import SongDir  # noqa: E402


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return s or "track"


def _stage_readonly_copy(src: Path, dst: Path, *, title_suffix: str = "") -> SongDir:
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "out").mkdir(exist_ok=True)
    for fname in (
        "audio.wav",
        "lyrics.lrc",
        "lyrics.txt",
        "lyrics.source.json",
        "singer_attribution.json",
    ):
        sp = src / fname
        if sp.exists():
            dp = dst / fname
            if dp.is_symlink() or dp.exists():
                dp.unlink()
            os.symlink(sp, dp)
    for sp in src.glob("source.*"):
        dp = dst / sp.name
        if dp.is_symlink() or dp.exists():
            dp.unlink()
        os.symlink(sp, dp)
    stems_src = src / "stems"
    if stems_src.is_dir():
        stems_dst = dst / "stems"
        stems_dst.mkdir(exist_ok=True)
        for sf_p in stems_src.iterdir():
            if not sf_p.is_file():
                continue
            if sf_p.name.startswith("routed_") or sf_p.name == "stem_routing_report.json":
                continue
            dp = stems_dst / sf_p.name
            if dp.is_symlink() or dp.exists():
                dp.unlink()
            if sf_p.name == "stems.json":
                shutil.copy2(sf_p, dp)
            else:
                os.symlink(sf_p, dp)
    meta_raw = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    if title_suffix:
        meta_raw["title"] = f"{meta_raw.get('title', src.name)}{title_suffix}"
    sd = SongDir(dst)
    sd.save_meta(SongMeta.model_validate(meta_raw))
    return sd


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Align any deepcuts song folder with Phase 12 (echora-kara + Pillar B)."
    )
    ap.add_argument(
        "song_dir", type=Path, help="Path to an existing ~/deepcuts/<Artist - Title> folder"
    )
    ap.add_argument(
        "--model",
        default="auto",
        help="'auto' (700m-muq from ~/.cache/deepcuts/phase12), '700m-muq', '300m', or explicit path",
    )
    ap.add_argument(
        "--consensus",
        default="auto",
        choices=("auto", "off", "two_model", "three_model"),
        help="Phase 12.2 multi-singing-model consensus mode (default: auto = 700m-muq + 300m + w2v-bert)",
    )
    ap.add_argument(
        "--no-vocable-guard",
        action="store_true",
        help="Disable Phase 12.2 strict vowel-only SwiftF0 vocable collapse guard",
    )
    ap.add_argument(
        "--no-tail-trim",
        action="store_true",
        help="Disable Phase 12.3 body-verified clean-stem unvoiced-silence tail trimmer",
    )
    ap.add_argument(
        "--no-crush-seam",
        action="store_true",
        help="Disable Phase 12.4 outer-anchor guarded floor-crush interior seam rescue",
    )
    ap.add_argument(
        "--no-clean-stem-secondary",
        action="store_true",
        help="Disable Phase 12.5 clean-stem vocals.wav routing for secondary echora-kara-300m",
    )
    ap.add_argument(
        "--no-sing-hold",
        action="store_true",
        help="Disable Phase 12.6 singing-native held-note release extender",
    )
    ap.add_argument(
        "--transcribe-kiki",
        action="store_true",
        help="Phase 13 standalone mode: transcribe lyrics directly from vocals.wav/audio.wav with echora-kiki instead of loading existing lyrics",
    )
    ap.add_argument(
        "--phase13-gap-reconcile",
        action="store_true",
        help="Phase 13 hybrid mode: run strictly additive uncovered-singing-gap recovery via echora-kiki after initial Phase 12 alignment",
    )
    ap.add_argument(
        "--no-stem-routing",
        action="store_true",
        help="Disable Layer A duet-aware bidirectional karaoke stem routing (routed_lead/backing)",
    )
    ap.add_argument(
        "--no-pillar-b", action="store_true", help="Disable Phase 11.1 Pillar B sustain extender"
    )
    ap.add_argument(
        "--no-bg-head", action="store_true", help="Disable explicit acoustic_lane=1 background_head"
    )
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for echora-kara inference")
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Write alignment directly into song_dir (default: isolated preview dir)",
    )
    ap.add_argument(
        "--force-ear-verified",
        action="store_true",
        help="Allow overwriting an ear_verified=True song when --in-place is set",
    )
    ap.add_argument(
        "--out-dir", type=Path, default=None, help="Explicit isolated preview output directory"
    )
    ap.add_argument("--slug", default=None, help="Preview URL slug for Studio UI")
    ap.add_argument(
        "--preview",
        action="store_true",
        help="Launch Norae Studio UI preview server after aligning",
    )
    ap.add_argument(
        "--port", type=int, default=48873, help="Port for Norae Studio UI preview server"
    )
    args = ap.parse_args()

    src = args.song_dir.expanduser().resolve()
    if not (src / "meta.json").is_file():
        raise DeepcutsError(f"Not a valid deepcuts song directory (missing meta.json): {src}")

    src_sd = SongDir(src)
    if args.in_place:
        if (
            src_sd.alignment_path.exists()
            and src_sd.load_alignment().ear_verified
            and not args.force_ear_verified
        ):
            raise DeepcutsError(
                f"Refusing to overwrite ear_verified alignment in {src}; pass --force-ear-verified or omit --in-place."
            )
        target_sd = src_sd
    else:
        meta_src = src_sd.load_meta()
        eff_slug = _slugify(args.slug or f"{meta_src.title}-p126")
        out_dir = (
            args.out_dir.expanduser().resolve()
            if args.out_dir is not None
            else Path(os.path.expanduser(str(DEFAULT_PHASE12_CACHE_DIR))) / "previews" / eff_slug
        )
        suffix = " (Phase 12.1)" if args.consensus == "off" else " (Phase 12.6)"
        target_sd = _stage_readonly_copy(src, out_dir, title_suffix=suffix)

    meta = target_sd.load_meta()
    stems = target_sd.load_stems() if target_sd.stems_path.exists() else None
    mix_audio = target_sd.audio if target_sd.audio.exists() else (stems.vocals if stems else None)
    if mix_audio is None or not mix_audio.exists():
        raise DeepcutsError(f"Missing audio.wav and vocals.wav in {target_sd.root}")

    # Preserve existing word/lane structure if alignment.json exists in src; else load lyrics file
    if args.transcribe_kiki:
        from deepcuts.phase13_singing_transcriber import (
            EchoraKikiConfig,
            format_echora_kiki_lrc,
            run_echora_kiki_transcription,
        )

        kiki_audio = stems.vocals if (stems is not None and stems.vocals.exists()) else mix_audio
        print(f"Phase 13 transcribing {kiki_audio.name} with echora-kiki...", flush=True)
        kiki_res = run_echora_kiki_transcription(
            kiki_audio,
            EchoraKikiConfig(language=meta.language, threads=args.threads),
        )
        lrc_text = format_echora_kiki_lrc(kiki_res.segments)
        lrc_p = target_sd.write_lyrics(lrc_text, "lrc", "asr:echora-kiki")
        untimed_lines = load_lyrics_file(lrc_p, "asr:echora-kiki").lines
        print(f"  transcribed {len(untimed_lines)} synced line(s)", flush=True)
    elif src_sd.alignment_path.exists():
        base_aln = src_sd.load_alignment()
        untimed_lines = [
            ln.model_copy(
                update={
                    "words": [
                        w.model_copy(update={"start": None, "end": None, "curve": None})
                        for w in ln.words
                    ],
                    "review_uncertain": None,
                    "review_reason": None,
                    "review_disagreement_ms": None,
                    "review_alt_words": None,
                },
                deep=True,
            )
            for ln in base_aln.lines
        ]
    else:
        lyr_f = src_sd.lyrics_file()
        if lyr_f is None:
            raise DeepcutsError(f"No lyrics file or alignment.json found in {src}")
        untimed_lines = load_lyrics_file(lyr_f, src_sd.lyrics_source() or "file").lines

    cache_models = Path(os.path.expanduser(str(DEFAULT_PHASE12_CACHE_DIR))) / "models"
    if args.model == "auto":
        model_dir = ""
        fusion_mode = "auto"
    elif args.model == "700m-muq":
        model_dir = str(cache_models / "echora-kara-700m-muq")
        fusion_mode = "on"
    elif args.model == "300m":
        model_dir = str(cache_models / "echora-kara-300m")
        fusion_mode = "off"
    else:
        model_dir = args.model
        fusion_mode = "auto"

    p12_cfg = resolve_phase12_runtime_paths(
        Phase12SingingAlignerConfig(
            model_dir=model_dir,
            fusion=fusion_mode,  # type: ignore[arg-type]
            language=meta.language,
            num_threads=args.threads,
            enable_pillar_b=not args.no_pillar_b,
            enable_lane_background_head=not args.no_bg_head,
            consensus_mode=args.consensus,  # type: ignore[arg-type]
            enable_vocable_guard=not args.no_vocable_guard,
            enable_clean_stem_tail_trim=not args.no_tail_trim,
            enable_crush_seam_rescue=not args.no_crush_seam,
            enable_clean_stem_secondary=not args.no_clean_stem_secondary,
            enable_singing_held_note_extender=not args.no_sing_hold,
        )
    )
    print(
        f"Phase 12 aligning {meta.artist} — {meta.title}\n"
        f"  primary:   {p12_cfg.model_dir} (fusion={p12_cfg.fusion}, {p12_cfg.fusion_model or 'none'})\n"
        f"  secondary: {p12_cfg.secondary_model_dir or 'none'} (clean_stem={p12_cfg.enable_clean_stem_secondary})\n"
        f"  w2v-bert:  {p12_cfg.w2vbert_model_dir or 'none'}\n"
        f"  consensus: {p12_cfg.consensus_mode} | vocable_guard={p12_cfg.enable_vocable_guard} "
        f"| tail_trim={p12_cfg.enable_clean_stem_tail_trim} "
        f"| crush_seam={p12_cfg.enable_crush_seam_rescue} "
        f"| sing_hold={p12_cfg.enable_singing_held_note_extender}\n"
        f"  python:    {p12_cfg.python_executable or sys.executable}",
        flush=True,
    )

    prof = None
    l_db = b_db = None
    s_fs = 0.05
    need_prof = (
        (not args.no_pillar_b)
        or (not args.no_vocable_guard)
        or (not args.no_tail_trim)
        or args.consensus != "off"
    )
    if need_prof and stems is not None and stems.vocals.exists():
        prof = extract_label_free_acoustic_profile(
            src, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=not args.no_pillar_b
        )
        if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
            lf = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
            bf = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
            l_db, b_db, s_fs = lf.levels_db, bf.levels_db, lf.frame_s

    sec_vocals = stems.vocals if (stems is not None and stems.vocals.exists()) else None
    res = run_phase12_singing_aligner(
        mix_audio,
        untimed_lines,
        duration_s=meta.duration,
        config=p12_cfg,
        profile=prof,
        secondary_audio_path=sec_vocals,
        lead_levels_db=l_db,
        backing_levels_db=b_db,
        stem_frame_s=s_fs,
    )
    if args.phase13_gap_reconcile and not args.transcribe_kiki:
        from deepcuts.phase13_singing_transcriber import (
            EchoraKikiConfig,
            compute_vocal_rms_db_frames,
            reconcile_official_lyrics_with_echora_kiki,
            run_echora_kiki_transcription,
        )

        kiki_audio = stems.vocals if (stems is not None and stems.vocals.exists()) else mix_audio
        print(f"Phase 13 checking uncovered singing gaps on {kiki_audio.name}...", flush=True)
        kiki_res = run_echora_kiki_transcription(
            kiki_audio,
            EchoraKikiConfig(language=meta.language, threads=args.threads),
        )
        rms_db = compute_vocal_rms_db_frames(kiki_audio)
        rec = reconcile_official_lyrics_with_echora_kiki(
            untimed_lines,
            res.lines,
            kiki_res.segments,
            vocal_rms_db=rms_db,
        )
        (target_sd.root / "phase13_reconciliation_report.json").write_text(
            json.dumps(rec.to_report_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if rec.recovered_gaps:
            print(
                f"  recovered {len(rec.recovered_gaps)} uncovered gap line(s); re-aligning with Phase 12...",
                flush=True,
            )
            res = run_phase12_singing_aligner(
                mix_audio,
                rec.lines,
                duration_s=meta.duration,
                config=p12_cfg,
                profile=prof,
                secondary_audio_path=sec_vocals,
                precomputed_w2vbert_bundle=res.w2vbert_bundle,
                lead_levels_db=l_db,
                backing_levels_db=b_db,
                stem_frame_s=s_fs,
            )
    aln = Alignment(
        lines=res.lines,
        aligner=res.backend_tag,
        stem=mix_audio.name,
        strategy="singing_full_mix",
        compute_backend="local",
    )
    target_sd.save_alignment(aln)

    route_rep = None
    if (
        not args.no_stem_routing
        and stems is not None
        and stems.lead is not None
        and stems.lead.exists()
        and stems.backing is not None
        and stems.backing.exists()
    ):
        route_rep = route_song_karaoke_stems(
            target_sd.root,
            alignment=aln,
            write_outputs=True,
            export_singer_stems=True,
        )

    cfg = Config(library=target_sd.root.parent)
    cfg.render.video = False
    if stems is not None:
        run_render(target_sd, stems, cfg)
    room_doc = export_studio_room_json(target_sd, cfg)
    (target_sd.out_dir / "studio_room.json").write_text(
        json.dumps(room_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rep = run_song_preflight(target_sd)
    route_line = ""
    if route_rep is not None:
        route_line = (
            f"\n  routing:   mode={route_rep.song_vocal_mode} "
            f"co_leads={list(route_rep.co_lead_singers)} "
            f"back->lead={route_rep.transferred_back_to_lead_count} "
            f"lead->back={route_rep.recovered_lead_to_back_count} "
            f"preserved={route_rep.preserved_count} "
            f"singer_stems={len(route_rep.singer_stem_paths)} "
            f"pcm_res={route_rep.max_linear_sum_residual:.2e}"
        )
    print(
        f"Done -> {target_sd.root}\n"
        f"  aligner:   {res.backend_tag}\n"
        f"  consensus: mode={res.consensus_mode_used} stats={res.consensus_stats}\n"
        f"  edits:     pillar_b={res.pillar_b_edits_count} | interp={res.interpolated_words_count}"
        f"{route_line}\n"
        f"  preflight: status={rep.status}, issues={len(rep.issues)}",
        flush=True,
    )
    for iss in rep.issues:
        print(f"    [{iss.severity}] {iss.code}: {iss.detail}", flush=True)

    if args.preview:
        eff_slug = _slugify(args.slug or f"{meta.title}")
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "preview_studio_room.py"),
                str(target_sd.root),
                "--slug",
                eff_slug,
                "--port",
                str(args.port),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
