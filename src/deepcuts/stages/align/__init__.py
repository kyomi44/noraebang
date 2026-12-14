"""Alignment stage: lyrics + vocal stem -> word-level timings."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from deepcuts.config import AlignConfig, Config
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet
from deepcuts.stages.align.postprocess import finalize


class Aligner(Protocol):
    name: str

    def align(
        self, audio: Path, lines: list[Line], language: str, strategy: str
    ) -> tuple[list[Line], float | None]: ...


def resolve_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def get_aligner(cfg: AlignConfig, device: str) -> Aligner:
    if cfg.aligner == "qwen3":
        from deepcuts.stages.align.qwen3 import Qwen3Aligner

        return Qwen3Aligner(cfg, device)
    if cfg.aligner == "whisperx":
        from deepcuts.stages.align.whisperx_aligner import WhisperXAligner

        return WhisperXAligner(cfg, device)
    from deepcuts.stages.align.ctc import CtcAligner

    return CtcAligner(cfg, device)


def _lead_gutted_by_backing(stems: StemSet) -> bool:
    """True when the karaoke lead/backing splitter routed substantial vocal energy into
    backing.wav (common on reverbed ballads, shoegaze, and group harmonies). Aligning on
    a gutted lead.wav misses soft breathy onsets by 0.4-2.0s; fall back to full vocals.wav.
    """
    if not stems.lead or not stems.backing or not stems.backing.exists():
        return False
    try:
        from deepcuts.evals import _mean_volume_db

        lead_db = _mean_volume_db(stems.lead, 0.0, 9999.0)
        back_db = _mean_volume_db(stems.backing, 0.0, 9999.0)
        if lead_db is None or back_db is None:
            return False
        return back_db >= lead_db - 4.0 and back_db > -45.0
    except Exception:
        return False


def alignment_stem(stems: StemSet, cfg: AlignConfig) -> Path:
    if cfg.stem == "lead" and stems.lead and not _lead_gutted_by_backing(stems):
        return stems.lead
    return stems.vocals


def find_pure_backing_choir_spans(
    lead_levels_db: list[float],
    back_levels_db: list[float],
    frame_s: float,
    *,
    max_lead_db: float = -44.0,
    min_back_db: float = -36.0,
    min_margin_db: float = 14.0,
    min_dur_s: float = 0.45,
) -> list[tuple[float, float]]:
    """On healthy 3-stem separations, locate pure backing-choir spans (`Ooh / Ah`) where `lead.wav`
    is silent (`<= -44 dB`) while `backing.wav` carries loud vocals (`>= -36 dB`, `>= +14 dB` over lead).
    """
    from deepcuts.evals import _is_lead_globally_gutted

    n = min(len(lead_levels_db), len(back_levels_db))
    if n == 0 or frame_s <= 0 or _is_lead_globally_gutted(lead_levels_db, back_levels_db):
        return []
    min_frames = max(1, int(round(min_dur_s / frame_s)))
    max_bridge = max(1, int(round(0.20 / frame_s)))
    is_choir = [
        lead_levels_db[f] <= max_lead_db
        and back_levels_db[f] >= min_back_db
        and (back_levels_db[f] - lead_levels_db[f]) >= min_margin_db
        for f in range(n)
    ]
    # Bridge brief <=200ms breath dips inside a continuous choir phrase.
    f = 0
    while f < n:
        if not is_choir[f]:
            f += 1
            continue
        while f < n and is_choir[f]:
            f += 1
        gap0 = f
        while f < n and not is_choir[f] and (f - gap0) <= max_bridge:
            f += 1
        if f < n and is_choir[f] and (f - gap0) <= max_bridge:
            for g in range(gap0, f):
                is_choir[g] = True
    spans: list[tuple[float, float]] = []
    f = 0
    while f < n:
        if not is_choir[f]:
            f += 1
            continue
        r0 = f
        while f < n and is_choir[f]:
            f += 1
        if f - r0 >= min_frames:
            spans.append((round(r0 * frame_s, 3), round(f * frame_s, 3)))
    return spans


def _build_choir_gated_wav(vocals_wav: Path, lead_wav: Path, spans: list[tuple[float, float]], dst: Path) -> Path:
    """Crossfade pure backing-choir spans from `vocals.wav` to `lead.wav` (80ms cosine ramps)."""
    import array
    import math
    import wave

    with wave.open(str(vocals_wav), "rb") as wv, wave.open(str(lead_wav), "rb") as wl:
        ch = wv.getnchannels()
        sw = wv.getsampwidth()
        sr = wv.getframerate()
        nf = min(wv.getnframes(), wl.getnframes())
        if sw != 2 or wl.getnchannels() != ch or wl.getframerate() != sr:
            return vocals_wav
        v_pcm = array.array("h")
        v_pcm.frombytes(wv.readframes(nf))
        l_pcm = array.array("h")
        l_pcm.frombytes(wl.readframes(nf))

    fade = 0.08
    half = fade * 0.5
    for s0, s1 in spans:
        f_lo = max(0, int((s0 - half) * sr))
        f_hi = min(nf, int((s1 + half) * sr))
        for f in range(f_lo, f_hi):
            ts = f / sr
            if ts <= s0 - half or ts >= s1 + half:
                w = 0.0
            elif s0 + half <= ts <= s1 - half:
                w = 1.0
            elif ts < s0 + half:
                u = (ts - (s0 - half)) / fade
                w = 0.5 - 0.5 * math.cos(math.pi * u)
            else:
                u = ((s1 + half) - ts) / fade
                w = 0.5 - 0.5 * math.cos(math.pi * u)
            base = f * ch
            if w >= 0.999:
                for c in range(ch):
                    v_pcm[base + c] = l_pcm[base + c]
            elif w > 0.001:
                iw = 1.0 - w
                for c in range(ch):
                    v_pcm[base + c] = int(round(v_pcm[base + c] * iw + l_pcm[base + c] * w))

    with wave.open(str(dst), "wb") as wo:
        wo.setnchannels(ch)
        wo.setsampwidth(2)
        wo.setframerate(sr)
        wo.writeframes(v_pcm.tobytes())
    return dst


def run_alignment(meta: SongMeta, lyrics: Lyrics, stems: StemSet, cfg: Config) -> Alignment:
    import contextlib
    import tempfile

    raw_stem = alignment_stem(stems, cfg.align)
    if lyrics.source == "cold_eval:strict_oracle":
        strategy = "strict_anchored"
    else:
        strategy = cfg.align.strategy
        if strategy not in ("global", "islands") and not lyrics.synced:
            strategy = "global"

    with contextlib.ExitStack() as stack:
        eff_stem = raw_stem
        if (
            raw_stem == stems.vocals
            and stems.lead is not None
            and stems.backing is not None
            and stems.lead.exists()
            and stems.backing.exists()
        ):
            try:
                from deepcuts.stages.align.islands import extract_vocal_features

                lf = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                bf = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                choir_spans = find_pure_backing_choir_spans(
                    lf.levels_db, bf.levels_db, lf.frame_s
                )
                if choir_spans:
                    import os

                    td = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                    eff_stem = _build_choir_gated_wav(
                        stems.vocals, stems.lead, choir_spans, td / "vocals_choir_gated.wav"
                    )
                    if stems.instrumental.exists():
                        with contextlib.suppress(OSError):
                            os.symlink(stems.instrumental.resolve(), td / "instrumental.wav")
            except Exception:
                eff_stem = raw_stem

        def _run_with(target: str) -> tuple[list[Line], float | None, str]:
            if target == "modal":
                from deepcuts.remote.client import RemoteAligner

                al: Aligner = RemoteAligner(cfg)
            elif target in ("worker", "gcp"):
                from deepcuts.remote.http_worker import HttpWorkerAligner

                al = HttpWorkerAligner(cfg, target=target)
            else:
                al = get_aligner(cfg.align, resolve_device(cfg.align.device))
            res_lines, res_off = al.align(eff_stem, lyrics.lines, meta.language, strategy)
            return res_lines, res_off, al.name

        if cfg.compute in ("modal", "worker", "gcp", "auto"):
            from deepcuts.remote.http_worker import run_compute_chain

            lines, offset, aligner_name = run_compute_chain(
                cfg,
                {
                    "modal": lambda: _run_with("modal"),
                    "worker": lambda: _run_with("worker"),
                    "gcp": lambda: _run_with("gcp"),
                    "local": lambda: _run_with("local"),
                },
            )
        else:
            lines, offset, aligner_name = _run_with("local")

    return Alignment(
        lines=finalize(lines, cfg.align),
        aligner=aligner_name,
        stem=raw_stem.name,
        strategy=strategy,
        lrc_offset=None if offset is None else round(offset, 3),
    )
