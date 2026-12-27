"""Phase 13 — Singing-Trained Lyric Transcription & Hybrid Uncovered-Gap Reconciler (`echora-kiki`).

Replaces speech-trained ASR fallbacks (WhisperX) with a dedicated singing-trained music lyric
transcriber (`hcxlabs/echora-kiki`, Apache-2.0, `OpenMOSS-Team/MOSS-Transcribe-Diarize` fine-tune)
and composes an additive, zero-false-positive uncovered-singing-gap reconciler cleanly with
Phase 12 (`echora-kara` + `w2v-bert` + Phase 11.1 Pillar B) without touching any legacy speech
aligner cascades or SHA-locked historical modules.

Permanent Engineering Guardrails (`AGENTS.md` §4):
- **Zero Auto-Corruption of Official Lyrics:** Empirical 12-song ablation falsified automatic
  1-word CTC overwrite (`87/89` isolated diffs were false positives, including `4` FP vs `2` TP
  above `ΔLLR >= +15`). Phase 13 therefore NEVER auto-mutates existing official lines; it ONLY
  recovers genuinely uncovered loud singing gaps (`best_overlap < 0.30s`, duration `>= 1.0s`,
  gain-invariant relative vocal loudness `>= -18 dB`) and optionally surfaces high-`ΔLLR` typo
  candidates as non-mutating review diagnostics.
- **Strict `±12 dB` Gain Invariance:** Relative vocal-stem RMS loudness is measured against the
  song's own covered-official median vocal dB (quantized to `1e-6 dB`), and the `echora-kiki`
  worker peak-normalizes non-silent audio to `-1 dBFS` before encoding.
- **Strict Editorial Invariance (`0.000000s`):** Editorial wrappers, parentheses, quotes,
  punctuation, `role`, `audio_route`, and `singer` are stripped before lexical normalization and
  never influence gap admission or repeat snapping.
- **Lightweight Core Dependencies:** Zero top-level `torch` or `transformers` imports; executes
  `echora-kiki` inside an isolated Python worker (`~/.cache/deepcuts/phase12/venv/bin/python`)
  with a pluggable `transcript_runner` callback for hermetic unit tests.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phase12_singing_aligner import (
    DEFAULT_PHASE12_CACHE_DIR,
    sanitize_phase12_word_for_phonetics,
)
from deepcuts.text import tokenize

PHASE13_SINGING_TRANSCRIBER_CODE_FILES: tuple[str, ...] = ("phase13_singing_transcriber.py",)

DEFAULT_ECHORA_KIKI_PROMPT = (
    "Transcribe the audio. For each segment, start with the timestamp and speaker ID "
    "([S01], [S02], [S03], ...), then the spoken text, and end with the segment timestamp."
)

_ECHORA_SEG_RE = re.compile(r"\[(\d+(?:\.\d+)?)\]\[(S\d+|MULTI)\]([^\[\]]*)\[(\d+(?:\.\d+)?)\]")
_NORM_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

_ISO639_TO_LANGUAGE_NAME: dict[str, str] = {
    "eng": "English",
    "en": "English",
    "jpn": "Japanese",
    "ja": "Japanese",
    "kor": "Korean",
    "ko": "Korean",
    "zho": "Chinese",
    "zh": "Chinese",
    "cmn": "Chinese",
    "yue": "Cantonese",
    "spa": "Spanish",
    "es": "Spanish",
    "fra": "French",
    "fr": "French",
    "fre": "French",
    "deu": "German",
    "de": "German",
    "ger": "German",
    "ita": "Italian",
    "it": "Italian",
    "por": "Portuguese",
    "pt": "Portuguese",
    "rus": "Russian",
    "ru": "Russian",
}

_NON_LEXICAL_VOCABLES: frozenset[str] = frozenset(
    {
        "ah",
        "ahh",
        "ahhh",
        "oh",
        "ohh",
        "ooh",
        "oooh",
        "uh",
        "uhh",
        "mm",
        "mmm",
        "hm",
        "hmm",
        "la",
        "da",
        "do",
        "doo",
        "na",
        "hey",
        "yeah",
        "yea",
        "ya",
        "woah",
        "whoa",
        "ha",
        "hah",
        "heh",
        "tu",
        "mo",
    }
)

_W2VBERT_CHAR_TO_ID: dict[str, int] = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
_W2VBERT_CHAR_TO_ID["'"] = 26
_W2VBERT_CHAR_TO_ID[" "] = 27
_W2VBERT_BLANK_ID = 28


def compute_phase13_singing_transcriber_code_sha256(src_dir: Path | None = None) -> str:
    """Return SHA-256 across Phase 13 singing transcriber & gap reconciler source file(s)."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE13_SINGING_TRANSCRIBER_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 13 source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def build_echora_kiki_prompt(language: str | None = None) -> str:
    """Return the official `echora-kiki` prompt, with optional language constraint."""
    if not language:
        return DEFAULT_ECHORA_KIKI_PROMPT
    key = re.split(r"[-_]", language.strip().lower(), maxsplit=1)[0]
    lang_name = _ISO639_TO_LANGUAGE_NAME.get(key)
    if not lang_name:
        return DEFAULT_ECHORA_KIKI_PROMPT
    return (
        f"Transcribe the audio in {lang_name}. Do not translate it. "
        + DEFAULT_ECHORA_KIKI_PROMPT[20:]
    )


def build_echora_kiki_windows(
    duration_s: float,
    *,
    window_s: float = 60.0,
    stride_s: float = 48.0,
) -> list[tuple[float, float]]:
    """Return overlapping `(start_s, end_s)` windows (`60s` window, `48s` stride -> `12s` overlap)."""
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise DeepcutsError(f"Invalid audio duration for echora-kiki transcription: {duration_s!r}")
    if window_s <= 0.0 or stride_s <= 0.0 or stride_s > window_s:
        raise DeepcutsError(f"Invalid window/stride ({window_s}, {stride_s}) for echora-kiki")
    ranges: list[tuple[float, float]] = []
    start = 0.0
    while True:
        end = min(duration_s, start + window_s)
        ranges.append((round(start, 6), round(end, 6)))
        if end >= duration_s - 1e-6:
            break
        start += stride_s
    return ranges


@dataclass(frozen=True)
class EchoraKikiSegment:
    """One parsed timestamped lyric segment from `echora-kiki`."""

    start_s: float
    end_s: float
    text: str
    speaker: str = "S01"


@dataclass(frozen=True)
class EchoraKikiConfig:
    """Runtime configuration for `hcxlabs/echora-kiki` isolated worker inference."""

    model_dir: str = ""
    python_executable: str = ""
    language: str | None = None
    device: str = "auto"
    threads: int = 4
    window_s: float = 60.0
    stride_s: float = 48.0
    max_new_tokens: int = 768
    timeout_s: float = 1800.0
    cache_dir: Path = DEFAULT_PHASE12_CACHE_DIR


@dataclass(frozen=True)
class EchoraKikiTranscriptResult:
    """Structured output returned by `run_echora_kiki_transcription`."""

    segments: list[EchoraKikiSegment]
    duration_s: float
    model_dir: str
    diagnostics: list[dict[str, Any]] = field(default_factory=list)


TranscriptRunner = Callable[
    [Path, EchoraKikiConfig],
    EchoraKikiTranscriptResult,
]


def parse_echora_kiki_window_text(
    raw_text: str,
    *,
    offset_s: float = 0.0,
    window_dur_s: float | None = None,
) -> list[EchoraKikiSegment]:
    """Parse canonical `[start][Sxx]lyric text[end]` segments from one `echora-kiki` window."""
    segments: list[EchoraKikiSegment] = []
    max_end = (window_dur_s + 0.5) if window_dur_s is not None else float("inf")
    for m in _ECHORA_SEG_RE.finditer((raw_text or "").strip()):
        a = float(m.group(1))
        spk = m.group(2)
        txt = m.group(3).strip()
        b = float(m.group(4))
        if not txt or not (0.0 <= a < b <= max_end):
            continue
        clamped_b = min(b, window_dur_s) if window_dur_s is not None else b
        if clamped_b <= a:
            continue
        segments.append(
            EchoraKikiSegment(
                start_s=round(a + offset_s, 3),
                end_s=round(clamped_b + offset_s, 3),
                text=txt,
                speaker=spk,
            )
        )
    return segments


def detect_stalled_echora_segments(raw_text: str) -> bool:
    """Return True when the last 4 parsed segments repeat identical `(start, end, text)`."""
    matches = _ECHORA_SEG_RE.findall(raw_text or "")
    if len(matches) < 4:
        return False
    tail = [(float(a), float(b), t.strip()) for a, _, t, b in matches[-4:]]
    return len(set(tail)) == 1


def merge_windowed_echora_segments(
    ranges: Sequence[tuple[float, float]],
    per_window_segments: Sequence[Sequence[EchoraKikiSegment]],
    duration_s: float,
) -> list[EchoraKikiSegment]:
    """Deduplicate overlapping windows via midpoint ownership (`left <= midpoint < right`)."""
    if len(ranges) != len(per_window_segments):
        raise DeepcutsError("Window range count does not match decoded segment batch count")
    merged: list[EchoraKikiSegment] = []
    for i, (s0, s1) in enumerate(ranges):
        left = 0.0 if i == 0 else 0.5 * (ranges[i - 1][1] + s0)
        right = (duration_s + 1.0) if i == len(ranges) - 1 else 0.5 * (s1 + ranges[i + 1][0])
        for seg in per_window_segments[i]:
            mid = 0.5 * (seg.start_s + seg.end_s)
            if left <= mid < right:
                merged.append(seg)
    merged.sort(key=lambda s: (s.start_s, s.end_s))
    return merged


def format_echora_kiki_lrc(segments: Sequence[EchoraKikiSegment]) -> str:
    """Format `echora-kiki` timestamped segments as canonical LRC (`[mm:ss.xx] text`)."""
    header = [
        "# Auto-transcribed by deepcuts (Phase 13 hcxlabs/echora-kiki).",
        "# Timestamps are approximate line anchors; run Phase 12 alignment for word-level sync.",
    ]
    rows: list[str] = list(header)
    for seg in segments:
        txt = seg.text.strip()
        if not txt:
            continue
        t = max(0.0, float(seg.start_s))
        mins = int(t // 60)
        secs = t - 60 * mins
        rows.append(f"[{mins:02d}:{secs:05.2f}] {txt}")
    return "\n".join(rows) + "\n"


def resolve_phase13_runtime_paths(
    *,
    model_dir: str = "",
    python_executable: str = "",
    cache_dir: Path = DEFAULT_PHASE12_CACHE_DIR,
) -> tuple[str, str]:
    """Resolve `(model_dir, python_executable)` with local cache auto-discovery; fail closed."""
    cache = cache_dir.expanduser()
    resolved_model = model_dir.strip()
    if not resolved_model:
        candidate = cache / "models" / "echora-kiki"
        if candidate.is_dir():
            resolved_model = str(candidate)
    else:
        mp = Path(resolved_model).expanduser()
        if mp.exists():
            resolved_model = str(mp)

    if not resolved_model:
        raise DeepcutsError(
            "Phase 13 echora-kiki model directory not configured and not found at "
            f"{cache / 'models' / 'echora-kiki'}. Download hcxlabs/echora-kiki or set "
            "[lyrics] echora_kiki_model_dir."
        )
    if not Path(resolved_model).is_dir():
        raise DeepcutsError(
            f"Phase 13 echora-kiki model directory does not exist: {resolved_model}"
        )

    resolved_py = python_executable.strip()
    if not resolved_py:
        venv_py = cache / "venv" / "bin" / "python"
        resolved_py = str(venv_py) if venv_py.is_file() else sys.executable
    elif not Path(resolved_py).expanduser().is_file():
        raise DeepcutsError(f"Phase 13 python executable does not exist: {resolved_py}")
    else:
        resolved_py = str(Path(resolved_py).expanduser())

    return (resolved_model, resolved_py)


_ECHORA_KIKI_WORKER_SCRIPT = r"""
import json, math, re, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
)

SEG_RE = re.compile(r"\[(\d+(?:\.\d+)?)\]\[(S\d+|MULTI)\]([^\[\]]*)\[(\d+(?:\.\d+)?)\]")

class SegmentGuard(LogitsProcessor):
    def __init__(self, tokenizer, plen):
        self.tokenizer = tokenizer
        self.plen = plen
        self.events = 0
        self.safe = {}

    def __call__(self, input_ids, scores):
        ids = input_ids[0, self.plen:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        m = re.search(r"\[(?:S\d+|MULTI)\]([^\[\]]*)$", text)
        if not m:
            return scores
        tail = self.tokenizer.encode(m[1], add_special_tokens=False)
        for n in range(1, 7):
            if len(tail) < n * 5:
                continue
            prefix = tail[-(n - 1):] if n > 1 else []
            counts = {}
            for i in range(len(tail) - n + 1):
                gram = tail[i : i + n]
                if gram[:-1] == prefix:
                    counts[gram[-1]] = counts.get(gram[-1], 0) + 1
            for tok, cnt in counts.items():
                if cnt < 4:
                    continue
                if tok not in self.safe:
                    dec = self.tokenizer.decode([tok])
                    self.safe[tok] = (
                        bool(dec.strip())
                        and not any(c in dec for c in "[]0123456789")
                        and tok not in self.tokenizer.all_special_ids
                    )
                if self.safe[tok]:
                    scores[0, tok] = -float("inf")
                    self.events += 1
        return scores

def stalled(text):
    matches = SEG_RE.findall(text)
    if len(matches) < 4:
        return False
    tail = [(float(a), float(b), t.strip()) for a, _, t, b in matches[-4:]]
    return len(set(tail)) == 1

class StallStop(StoppingCriteria):
    def __init__(self, tokenizer, plen):
        self.tokenizer = tokenizer
        self.plen = plen
    def __call__(self, input_ids, scores, **kwargs):
        gen = input_ids.shape[1] - self.plen
        if gen % 16:
            return False
        return stalled(self.tokenizer.decode(input_ids[0, self.plen:].tolist(), skip_special_tokens=True))

def parse_win(raw, offset, dur):
    out = []
    for m in SEG_RE.finditer(raw.strip()):
        a, b = float(m[1]), float(m[4])
        txt = m[3].strip()
        if not txt or not (0.0 <= a < b <= dur + 0.5):
            continue
        cb = min(b, dur)
        if cb <= a:
            continue
        out.append({"start_s": round(a + offset, 3), "end_s": round(cb + offset, 3), "speaker": m[2], "text": txt})
    return out

def main():
    req = json.loads(sys.stdin.read())
    audio_path = req["audio_path"]
    model_dir = req["model_dir"]
    prompt_text = req["prompt"]
    threads = int(req.get("threads", 4))
    window_s = float(req.get("window_s", 60.0))
    stride_s = float(req.get("stride_s", 48.0))
    max_new_tokens = int(req.get("max_new_tokens", 768))
    dev_req = str(req.get("device", "auto")).lower()

    if dev_req == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif dev_req == "cuda" and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cpu" and threads > 0:
        torch.set_num_threads(threads)

    import librosa
    wav, _ = librosa.load(audio_path, sr=16000, mono=True)
    wav = wav.astype(np.float32, copy=False)
    dur = float(len(wav) / 16000.0)
    if dur <= 0.0:
        print(json.dumps({"duration_s": 0.0, "segments": [], "diagnostics": []}))
        return

    # Peak-normalize non-silent audio to -1 dBFS for strict +/-12 dB gain invariance.
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = (wav * (0.8912509381337456 / peak)).astype(np.float32, copy=False)

    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    model.config.use_cache = True
    if hasattr(model.config, "language_config"):
        model.config.language_config.use_cache = True

    messages = [{"role": "user", "content": [{"type": "audio", "audio": "in-memory"}, {"type": "text", "text": prompt_text}]}]
    prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    ranges = []
    st = 0.0
    while True:
        en = min(dur, st + window_s)
        ranges.append((st, en))
        if en >= dur - 1e-6:
            break
        st += stride_s

    def decode_window(s0, s1, depth=0):
        seg = wav[int(round(s0 * 16000)) : int(round(s1 * 16000))]
        if seg.size < 1600:
            return [], {"start": round(s0, 2), "end": round(s1, 2), "status": "short"}
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        rms_db = 20.0 * math.log10(max(rms, 1e-12))
        if rms_db < -55.0:
            return [], {"start": round(s0, 2), "end": round(s1, 2), "status": "silent", "rms_db": round(rms_db, 1)}
        inp = proc(text=prompt, audio=[seg], return_tensors="pt").to(device)
        plen = inp["input_ids"].shape[1]
        guard = SegmentGuard(proc.tokenizer, plen)
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                logits_processor=LogitsProcessorList([guard]),
                stopping_criteria=StoppingCriteriaList([StallStop(proc.tokenizer, plen)]),
            )
        gen_ids = out[0, plen:]
        raw = proc.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        ntok = int(gen_ids.numel())
        dt = time.time() - t0
        is_stalled = stalled(raw)
        hit_lim = ntok >= max_new_tokens
        segs = parse_win(raw, s0, s1 - s0)
        if (is_stalled or hit_lim) and depth < 2 and (s1 - s0) > 15.0:
            mid = 0.5 * (s0 + s1)
            ctx = min(2.0, (s1 - s0) / 10.0)
            l_s, l_d = decode_window(s0, mid + ctx, depth + 1)
            r_s, r_d = decode_window(mid - ctx, s1, depth + 1)
            merged = (
                [s for s in l_s if 0.5 * (s["start_s"] + s["end_s"]) < mid]
                + [s for s in r_s if 0.5 * (s["start_s"] + s["end_s"]) >= mid]
            )
            return merged, {"start": round(s0, 2), "end": round(s1, 2), "status": "recovered_halves", "sub": [l_d, r_d]}
        return segs, {"start": round(s0, 2), "end": round(s1, 2), "sec": round(dt, 2), "tokens": ntok, "guard": guard.events, "stalled": is_stalled, "hit_lim": hit_lim, "n_segs": len(segs)}

    decoded, diags = [], []
    for s0, s1 in ranges:
        segs, diag = decode_window(s0, s1)
        decoded.append(segs)
        diags.append(diag)

    merged = []
    for i, (s0, s1) in enumerate(ranges):
        left = 0.0 if i == 0 else 0.5 * (ranges[i - 1][1] + s0)
        right = (dur + 1.0) if i == len(ranges) - 1 else 0.5 * (s1 + ranges[i + 1][0])
        for s in decoded[i]:
            mid = 0.5 * (s["start_s"] + s["end_s"])
            if left <= mid < right:
                merged.append(s)
    merged.sort(key=lambda s: (s["start_s"], s["end_s"]))
    print(json.dumps({"duration_s": round(dur, 3), "segments": merged, "diagnostics": diags}, ensure_ascii=False))

if __name__ == "__main__":
    main()
"""


def run_echora_kiki_transcription(
    audio_path: Path,
    config: EchoraKikiConfig | None = None,
    *,
    transcript_runner: TranscriptRunner | None = None,
) -> EchoraKikiTranscriptResult:
    """Transcribe sung lyrics + approximate timestamps from audio using `hcxlabs/echora-kiki`."""
    cfg = config or EchoraKikiConfig()
    ap = Path(audio_path)
    if not ap.is_file():
        raise DeepcutsError(f"Audio file not found for Phase 13 echora-kiki transcription: {ap}")

    if transcript_runner is not None:
        return transcript_runner(ap, cfg)

    model_dir, py_exe = resolve_phase13_runtime_paths(
        model_dir=cfg.model_dir,
        python_executable=cfg.python_executable,
        cache_dir=cfg.cache_dir,
    )
    payload = {
        "audio_path": str(ap),
        "model_dir": model_dir,
        "prompt": build_echora_kiki_prompt(cfg.language),
        "threads": int(cfg.threads),
        "window_s": float(cfg.window_s),
        "stride_s": float(cfg.stride_s),
        "max_new_tokens": int(cfg.max_new_tokens),
        "device": cfg.device,
    }
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(max(1, int(cfg.threads)))
    env["TOKENIZERS_PARALLELISM"] = "false"
    try:
        proc = subprocess.run(
            [py_exe, "-c", _ECHORA_KIKI_WORKER_SCRIPT],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=False,
            timeout=float(cfg.timeout_s),
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise DeepcutsError(
            f"Phase 13 echora-kiki worker timed out after {cfg.timeout_s:.0f}s on {ap.name}"
        ) from exc
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise DeepcutsError(
            f"Phase 13 echora-kiki worker failed (rc={proc.returncode}): {err_tail}"
        )
    raw_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not raw_lines:
        raise DeepcutsError("Phase 13 echora-kiki worker returned empty stdout")
    try:
        data = json.loads(raw_lines[-1])
    except json.JSONDecodeError as exc:
        raise DeepcutsError(
            f"Phase 13 echora-kiki worker returned malformed JSON: {raw_lines[-1][:200]}"
        ) from exc

    segments: list[EchoraKikiSegment] = []
    for item in data.get("segments") or []:
        try:
            s0 = float(item["start_s"])
            e0 = float(item["end_s"])
            txt = str(item["text"]).strip()
            spk = str(item.get("speaker", "S01"))
        except (KeyError, TypeError, ValueError) as exc:
            raise DeepcutsError(f"Malformed echora-kiki segment payload: {item!r}") from exc
        if txt and 0.0 <= s0 < e0:
            segments.append(EchoraKikiSegment(start_s=s0, end_s=e0, text=txt, speaker=spk))
    return EchoraKikiTranscriptResult(
        segments=segments,
        duration_s=float(data.get("duration_s", 0.0)),
        model_dir=model_dir,
        diagnostics=list(data.get("diagnostics") or []),
    )


# =============================================================================
# Phase 13 Hybrid Uncovered-Gap Reconciler (Strictly Additive, 0-FP Guarded)
# =============================================================================


def _norm_lexical_words(text: str) -> list[str]:
    """Strip editorial wrappers/punctuation before lexical normalization (`0.000000s` invariant)."""
    cleaned = sanitize_phase12_word_for_phonetics(text)
    return _NORM_WORD_RE.findall(cleaned.lower())


def _line_span_s(line: Line) -> tuple[float, float] | None:
    starts = [float(w.start) for w in line.words if w.start is not None and math.isfinite(w.start)]
    ends = [float(w.end) for w in line.words if w.end is not None and math.isfinite(w.end)]
    if not starts or not ends:
        return None
    s0, e0 = min(starts), max(ends)
    return (s0, e0) if e0 > s0 else None


def _line_clean_text(line: Line) -> str:
    return " ".join(w.text.strip() for w in line.words if w.text.strip())


def compute_vocal_rms_db_frames(audio_path: Path, *, frame_s: float = 0.02) -> np.ndarray:
    """Compute mono 16 kHz RMS dBFS frame curve via ffmpeg (no torch/soundfile dependency)."""
    ap = Path(audio_path)
    if not ap.is_file():
        raise DeepcutsError(f"Audio file missing for RMS envelope: {ap}")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(ap),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "-",
    ]
    try:
        raw = subprocess.check_output(cmd)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DeepcutsError(f"ffmpeg failed decoding RMS frames for {ap}: {exc}") from exc
    wav = np.frombuffer(raw, dtype=np.float32)
    hop = max(1, int(round(frame_s * 16000)))
    n_fr = max(1, len(wav) // hop)
    if len(wav) < hop:
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-18)) if wav.size else 1e-9
        return np.array([20.0 * math.log10(rms)], dtype=np.float64)
    frames = wav[: n_fr * hop].reshape(n_fr, hop)
    rms_arr = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-18)
    return 20.0 * np.log10(rms_arr)


@dataclass(frozen=True)
class Phase13GapReconcilerConfig:
    """Configuration for additive uncovered-sung-gap reconciliation with `echora-kiki`."""

    min_segment_dur_s: float = 1.0
    max_official_overlap_s: float = 0.30
    covered_lexicon_overlap_frac: float = 0.35
    min_rel_vocal_db: float = -18.0
    repeat_snap_min_sim: float = 0.72
    repeat_snap_min_len_ratio: float = 0.65
    repeat_snap_max_len_ratio: float = 1.50
    repeat_snap_max_word_diff: int = 0
    edge_min_distinct_lexical_words: int = 2
    frame_s: float = 0.02


@dataclass(frozen=True)
class Phase13RecoveredGap:
    """Provenance record for one uncovered sung gap admitted into the lyric sheet."""

    start_s: float
    end_s: float
    raw_text: str
    final_text: str
    rel_vocal_db: float
    interior: bool
    snapped_to_official: bool
    snap_similarity: float
    insert_index: int


@dataclass(frozen=True)
class Phase13GapReconciliationResult:
    """Result of `reconcile_official_lyrics_with_echora_kiki`."""

    lines: list[Line]
    recovered_gaps: list[Phase13RecoveredGap]
    skipped_uncovered: list[dict[str, Any]]
    ref_vocal_db: float | None

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "recovered_count": len(self.recovered_gaps),
            "ref_vocal_db": round(self.ref_vocal_db, 3) if self.ref_vocal_db is not None else None,
            "recovered_gaps": [
                {
                    "start_s": g.start_s,
                    "end_s": g.end_s,
                    "raw_text": g.raw_text,
                    "final_text": g.final_text,
                    "rel_vocal_db": g.rel_vocal_db,
                    "interior": g.interior,
                    "snapped_to_official": g.snapped_to_official,
                    "snap_similarity": g.snap_similarity,
                    "insert_index": g.insert_index,
                }
                for g in self.recovered_gaps
            ],
            "skipped_uncovered": list(self.skipped_uncovered),
        }


def _select_same_song_official_snap(
    kiki_norm: list[str],
    covered_pairs: Sequence[tuple[list[str], list[str], str]],
    cfg: Phase13GapReconcilerConfig,
) -> tuple[str | None, float]:
    """Match an uncovered `echora-kiki` segment back to an earlier official phrase cleanly.

    Uses both direct `kiki_norm <-> official_norm` similarity and self-template
    `kiki_norm <-> earlier_kiki_norm` similarity, strictly bounded by exact normalized word-count
    parity (`repeat_snap_max_word_diff=0` by default, alongside `[0.65, 1.50]` ratio bounds) so a
    repeat never injects phantom words or truncates sung words onto a mismatched official phrase.
    """
    if not kiki_norm:
        return (None, 0.0)
    k_len = len(kiki_norm)
    best_score = 0.0
    best_sim = 0.0
    best_text: str | None = None
    best_len_diff = 10**9

    for prev_kn, prev_off_norm, prev_off_raw in covered_pairs:
        if not prev_off_norm:
            continue
        ratio = len(prev_off_norm) / float(k_len)
        len_diff = abs(len(prev_off_norm) - k_len)
        if (
            ratio < cfg.repeat_snap_min_len_ratio
            or ratio > cfg.repeat_snap_max_len_ratio
            or len_diff > cfg.repeat_snap_max_word_diff
        ):
            continue
        direct_sim = difflib.SequenceMatcher(None, kiki_norm, prev_off_norm).ratio()
        self_sim = difflib.SequenceMatcher(None, kiki_norm, prev_kn).ratio() if prev_kn else 0.0
        # Prefer direct official match when strong; otherwise allow high self-template match.
        eff_sim = max(direct_sim, self_sim)
        if eff_sim < cfg.repeat_snap_min_sim:
            continue
        # Composite tie-break favors direct lexical agreement + exact word count match.
        score = eff_sim + 0.05 * direct_sim - 0.01 * len_diff
        if score > best_score + 1e-9 or (
            abs(score - best_score) <= 1e-9 and len_diff < best_len_diff
        ):
            best_score = score
            best_sim = eff_sim
            best_text = prev_off_raw
            best_len_diff = len_diff

    return (best_text, round(best_sim, 3))


def reconcile_official_lyrics_with_echora_kiki(
    official_lines: Sequence[Line],
    aligned_official_lines: Sequence[Line],
    kiki_segments: Sequence[EchoraKikiSegment],
    *,
    vocal_rms_db: np.ndarray | None = None,
    config: Phase13GapReconcilerConfig | None = None,
) -> Phase13GapReconciliationResult:
    """Strictly additive recovery of genuinely uncovered sung gaps from `echora-kiki`.

    Never mutates or deletes any existing official line or word. Editorial wrappers/metadata
    are stripped before lexical normalization (`0.000000s` editorial invariance), and loudness
    is evaluated relative to the track's own covered-official vocal median (`±12 dB` gain
    invariant).
    """
    cfg = config or Phase13GapReconcilerConfig()
    if len(official_lines) != len(aligned_official_lines):
        raise DeepcutsError(
            "official_lines and aligned_official_lines must have identical length "
            f"({len(official_lines)} vs {len(aligned_official_lines)})"
        )

    base_out = [ln.model_copy(deep=True) for ln in official_lines]
    if not aligned_official_lines or not kiki_segments:
        return Phase13GapReconciliationResult(
            lines=base_out,
            recovered_gaps=[],
            skipped_uncovered=[],
            ref_vocal_db=None,
        )

    aligned_spans: list[tuple[int, float, float, str, list[str]]] = []
    for idx, aln_ln in enumerate(aligned_official_lines):
        span = _line_span_s(aln_ln)
        if span is None:
            continue
        raw_txt = _line_clean_text(official_lines[idx])
        aligned_spans.append((idx, span[0], span[1], raw_txt, _norm_lexical_words(raw_txt)))

    if not aligned_spans:
        return Phase13GapReconciliationResult(
            lines=base_out,
            recovered_gaps=[],
            skipped_uncovered=[],
            ref_vocal_db=None,
        )

    hz = 1.0 / float(cfg.frame_s)
    ref_vocal_db: float | None = None
    if vocal_rms_db is not None and len(vocal_rms_db) > 0:
        cov_dbs: list[float] = []
        n_fr = len(vocal_rms_db)
        for _, s0, e0, _, _ in aligned_spans:
            i0 = max(0, int(s0 * hz))
            i1 = min(n_fr, int(e0 * hz))
            if i1 > i0:
                cov_dbs.append(float(np.percentile(vocal_rms_db[i0:i1], 75)))
        if cov_dbs:
            ref_vocal_db = float(np.median(cov_dbs))

    first_off = min(x[1] for x in aligned_spans)
    last_off = max(x[2] for x in aligned_spans)

    # Pass 1: build covered same-song (kiki_norm, official_norm, official_raw) lexicon.
    covered_pairs: list[tuple[list[str], list[str], str]] = []
    for seg in kiki_segments:
        dur_s = max(1e-6, seg.end_s - seg.start_s)
        best_ov = 0.0
        best_entry: tuple[int, float, float, str, list[str]] | None = None
        for entry in aligned_spans:
            ov = max(0.0, min(seg.end_s, entry[2]) - max(seg.start_s, entry[1]))
            if ov > best_ov:
                best_ov = ov
                best_entry = entry
        if best_entry is not None and (best_ov / dur_s) >= cfg.covered_lexicon_overlap_frac:
            kn = _norm_lexical_words(seg.text)
            if kn:
                covered_pairs.append((kn, best_entry[4], best_entry[3]))

    # Pass 2: evaluate genuinely uncovered sung segments cleanly.
    admitted_items: list[tuple[float, Line, Phase13RecoveredGap]] = []
    skipped: list[dict[str, Any]] = []
    for seg in kiki_segments:
        dur_s = seg.end_s - seg.start_s
        max_ov = max(
            (
                max(0.0, min(seg.end_s, e0) - max(seg.start_s, s0))
                for _, s0, e0, _, _ in aligned_spans
            ),
            default=0.0,
        )
        if max_ov >= cfg.max_official_overlap_s:
            continue
        if dur_s < cfg.min_segment_dur_s:
            skipped.append(
                {
                    "start_s": seg.start_s,
                    "end_s": seg.end_s,
                    "text": seg.text,
                    "reason": "short_duration",
                }
            )
            continue

        rel_db = 0.0
        if vocal_rms_db is not None and ref_vocal_db is not None and len(vocal_rms_db) > 0:
            i0 = max(0, int(seg.start_s * hz))
            i1 = min(len(vocal_rms_db), int(seg.end_s * hz))
            seg_db = float(np.percentile(vocal_rms_db[i0:i1], 75)) if i1 > i0 else -120.0
            # Quantize relative dB to 1e-6 dB for exact floating-point gain invariance.
            rel_db = round(seg_db - ref_vocal_db, 6)
            if rel_db < cfg.min_rel_vocal_db:
                skipped.append(
                    {
                        "start_s": seg.start_s,
                        "end_s": seg.end_s,
                        "text": seg.text,
                        "rel_vocal_db": round(rel_db, 2),
                        "reason": "quiet_relative_rms",
                    }
                )
                continue

        kn = _norm_lexical_words(seg.text)
        if not kn:
            continue
        snap_text, snap_sim = _select_same_song_official_snap(kn, covered_pairs, cfg)
        is_interior = (seg.start_s >= first_off) and (seg.end_s <= last_off)
        non_voc = {w for w in kn if w not in _NON_LEXICAL_VOCABLES}
        if (
            not is_interior
            and snap_text is None
            and len(non_voc) < cfg.edge_min_distinct_lexical_words
        ):
            skipped.append(
                {
                    "start_s": seg.start_s,
                    "end_s": seg.end_s,
                    "text": seg.text,
                    "rel_vocal_db": round(rel_db, 2),
                    "reason": "edge_non_lexical_vocable",
                }
            )
            continue

        final_text = snap_text if snap_text is not None else seg.text.strip()
        toks = tokenize(final_text)
        if not toks:
            continue
        new_line = Line(
            words=[t if isinstance(t, Word) else Word(text=str(t)) for t in toks],
            anchor=round(seg.start_s, 3),
            anchor_end=round(seg.end_s, 3),
        )
        admitted_items.append(
            (
                seg.start_s,
                new_line,
                Phase13RecoveredGap(
                    start_s=round(seg.start_s, 3),
                    end_s=round(seg.end_s, 3),
                    raw_text=seg.text.strip(),
                    final_text=final_text,
                    rel_vocal_db=round(rel_db, 2),
                    interior=is_interior,
                    snapped_to_official=snap_text is not None,
                    snap_similarity=snap_sim,
                    insert_index=-1,
                ),
            )
        )

    if not admitted_items:
        return Phase13GapReconciliationResult(
            lines=base_out,
            recovered_gaps=[],
            skipped_uncovered=skipped,
            ref_vocal_db=ref_vocal_db,
        )

    # Merge chronologically with existing official lines without reordering any official lines.
    timeline: list[tuple[float, int, Line, Phase13RecoveredGap | None]] = []
    prev_t = 0.0
    span_by_idx = {idx: s0 for idx, s0, _, _, _ in aligned_spans}
    for idx, ln in enumerate(base_out):
        t_pos = span_by_idx.get(idx, ln.anchor if ln.anchor is not None else prev_t)
        prev_t = max(prev_t, t_pos)
        timeline.append((prev_t, idx, ln, None))

    for k_i, (s0, new_ln, rec) in enumerate(admitted_items):
        timeline.append((s0, len(base_out) + k_i, new_ln, rec))

    timeline.sort(key=lambda item: (item[0], item[1]))

    merged_lines: list[Line] = []
    final_recovered: list[Phase13RecoveredGap] = []
    for out_idx, (_, _, ln, rec) in enumerate(timeline):
        merged_lines.append(ln)
        if rec is not None:
            final_recovered.append(
                Phase13RecoveredGap(
                    start_s=rec.start_s,
                    end_s=rec.end_s,
                    raw_text=rec.raw_text,
                    final_text=rec.final_text,
                    rel_vocal_db=rec.rel_vocal_db,
                    interior=rec.interior,
                    snapped_to_official=rec.snapped_to_official,
                    snap_similarity=rec.snap_similarity,
                    insert_index=out_idx,
                )
            )

    return Phase13GapReconciliationResult(
        lines=merged_lines,
        recovered_gaps=final_recovered,
        skipped_uncovered=skipped,
        ref_vocal_db=ref_vocal_db,
    )


# =============================================================================
# Non-Mutating w2v-bert CTC ΔLLR Typo Review Diagnostics (Advisory Only)
# =============================================================================


def _text_to_w2vbert_ctc_ids(text: str) -> list[int]:
    s = re.sub(r"[^a-z' ]+", " ", sanitize_phase12_word_for_phonetics(text).lower())
    s = re.sub(r"\s+", " ", s).strip()
    return [_W2VBERT_CHAR_TO_ID[c] for c in s if c in _W2VBERT_CHAR_TO_ID]


def compute_w2vbert_ctc_forward_loglik(lp29: np.ndarray, tokens: Sequence[int]) -> float:
    """Exact CTC forward-algorithm log-likelihood `log P(tokens | lp29)` (`0..25=a-z, 26=', 27=sp, 28=blank`)."""
    t_len = int(lp29.shape[0])
    if t_len == 0 or not tokens:
        return -1e9
    s_len = 2 * len(tokens) + 1
    ext = np.full(s_len, _W2VBERT_BLANK_ID, dtype=np.int32)
    ext[1::2] = np.asarray(tokens, dtype=np.int32)
    neg_inf = -1e30
    alpha = np.full(s_len, neg_inf, dtype=np.float64)
    alpha[0] = float(lp29[0, ext[0]])
    if s_len > 1:
        alpha[1] = float(lp29[0, ext[1]])
    for t in range(1, t_len):
        em = lp29[t, ext].astype(np.float64)
        new_a = alpha.copy()
        a_prev = np.full(s_len, neg_inf, dtype=np.float64)
        a_prev[1:] = alpha[:-1]
        m1 = np.maximum(new_a, a_prev)
        new_a = m1 + np.log1p(np.exp(np.minimum(new_a, a_prev) - m1))
        if s_len > 2:
            can_skip = (ext[2:] != _W2VBERT_BLANK_ID) & (ext[2:] != ext[:-2])
            a_skip = np.where(can_skip, alpha[:-2], neg_inf)
            cur = new_a[2:]
            m2 = np.maximum(cur, a_skip)
            new_a[2:] = m2 + np.log1p(np.exp(np.minimum(cur, a_skip) - m2))
        alpha = new_a + em
    end1 = float(alpha[-1])
    end2 = float(alpha[-2]) if s_len > 1 else neg_inf
    m = max(end1, end2)
    return float(m + math.log1p(math.exp(min(end1, end2) - m)))


def collect_ctc_typo_review_candidates(
    aligned_official_lines: Sequence[Line],
    kiki_segments: Sequence[EchoraKikiSegment],
    w2vbert_lp29: np.ndarray,
    *,
    frame_s: float = 0.02,
    min_line_similarity: float = 0.65,
    min_dllr: float = 11.0,
) -> list[dict[str, Any]]:
    """Return non-mutating advisory typo review candidates backed by `w2v-bert` CTC `ΔLLR`.

    NEVER mutates `aligned_official_lines`. Flags context-anchored isolated 1-word disagreements
    where `echora-kiki` and `w2v-bert` CTC jointly prefer an alternative word by `>= min_dllr`.
    """
    if w2vbert_lp29.ndim != 2 or w2vbert_lp29.shape[1] != 29:
        raise DeepcutsError(f"Expected w2v-bert lp29 shape (T, 29), got {w2vbert_lp29.shape}")
    hz = 1.0 / float(frame_s)
    n_fr = int(w2vbert_lp29.shape[0])
    flagged: list[dict[str, Any]] = []

    for li, ln in enumerate(aligned_official_lines):
        span = _line_span_s(ln)
        if span is None:
            continue
        s0, e0 = span
        ov_segs = [
            seg
            for seg in kiki_segments
            if max(0.0, min(e0, seg.end_s) - max(s0, seg.start_s))
            >= 0.30 * max(0.01, min(e0 - s0, seg.end_s - seg.start_s))
        ]
        if not ov_segs:
            continue
        off_w = _norm_lexical_words(_line_clean_text(ln))
        kiki_w = _norm_lexical_words(" ".join(s.text for s in ov_segs))
        if not off_w or not kiki_w or off_w == kiki_w:
            continue
        sm = difflib.SequenceMatcher(None, off_w, kiki_w)
        if sm.ratio() < min_line_similarity:
            continue
        ops = sm.get_opcodes()
        f0 = max(0, int((s0 - 0.25) * hz))
        f1 = min(n_fr, int((e0 + 0.25) * hz))
        if f1 <= f0:
            continue
        win = w2vbert_lp29[f0:f1]
        ll_off = compute_w2vbert_ctc_forward_loglik(win, _text_to_w2vbert_ctc_ids(" ".join(off_w)))

        for oi, (tag, i1, i2, j1, j2) in enumerate(ops):
            if tag == "equal" or (i2 - i1) > 1 or (j2 - j1) > 1:
                continue
            left_eq = ops[oi - 1][2] - ops[oi - 1][1] if oi > 0 and ops[oi - 1][0] == "equal" else 0
            right_eq = (
                ops[oi + 1][2] - ops[oi + 1][1]
                if oi + 1 < len(ops) and ops[oi + 1][0] == "equal"
                else 0
            )
            left_ok = oi == 0 or left_eq >= 1
            right_ok = oi == len(ops) - 1 or right_eq >= 1
            if not (left_ok and right_ok and (left_eq + right_eq) >= 2):
                continue
            prop_w = off_w[:i1] + kiki_w[j1:j2] + off_w[i2:]
            if not prop_w:
                continue
            ll_prop = compute_w2vbert_ctc_forward_loglik(
                win, _text_to_w2vbert_ctc_ids(" ".join(prop_w))
            )
            dll = ll_prop - ll_off
            if dll >= min_dllr:
                flagged.append(
                    {
                        "line_idx": li,
                        "start_s": round(s0, 3),
                        "end_s": round(e0, 3),
                        "official_word": " ".join(off_w[i1:i2]),
                        "proposed_word": " ".join(kiki_w[j1:j2]),
                        "ctc_dllr": round(dll, 2),
                        "official_line": _line_clean_text(ln),
                        "proposed_line": " ".join(prop_w),
                    }
                )

    flagged.sort(key=lambda r: -float(r["ctc_dllr"]))
    return flagged
