"""Learned voice fingerprints for sung lines (ONNX, CPU, no PyTorch).

One line of singing -> one vector per model; lines by the same person point the same way.
Each line is read from the full vocal stem and, where the lead stem is audible, from the lead
stem too, and the two are averaged (as in VoicePalette, arXiv 2611.38813).

The model files are not in the repo. `available_models` lists what is installed in the model
folder; nothing here ever downloads anything.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

SR = 16000
MAX_LINE_S = 15.0
MIN_LINE_S = 0.5
LEAD_AUDIBLE = (
    0.25  # use the lead stem when it is at least this loud vs the song's average lead line
)
MODEL_FILES = {
    "eres2net": ("eres2net/model.onnx",),
    "campplus": ("campplus_zh_en/model.onnx",),
    "voicepalette": ("voicepalette/encoder.onnx", "voicepalette/front.npz"),
}


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def available_models(model_dir: Path) -> list[str]:
    return [n for n, fs in MODEL_FILES.items() if all((model_dir / f).is_file() for f in fs)]


def model_fingerprint(model_dir: Path, name: str) -> str:
    """Identifies the installed weights, so results are never reused across models."""
    f = model_dir / MODEL_FILES[name][0]
    digest = hashlib.sha256(f"{name}:{f.stat().st_size}:".encode())
    with f.open("rb") as fh:
        digest.update(fh.read(1 << 20))
    return digest.hexdigest()[:16]


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


@lru_cache(maxsize=1)
def _kaldi_bank() -> tuple[np.ndarray, np.ndarray]:
    k = _hz_to_mel(np.arange(256) * SR / 512)
    e = np.linspace(_hz_to_mel(20.0), _hz_to_mel(SR / 2), 82)
    up = (k - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None]
    down = (e[2:, None] - k) / (e[2:] - e[1:-1])[:, None]
    bank = np.pad(np.maximum(0.0, np.minimum(up, down)), ((0, 0), (0, 1)))
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
    return bank.astype(np.float32), window


def kaldi_fbank(x: np.ndarray) -> np.ndarray:
    """`(T, 80)` log-mel as Kaldi computes it (25/10 ms, povey window, no dither), mean-normalised."""
    bank, window = _kaldi_bank()
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 400:
        x = np.pad(x, (0, 400 - len(x)))
    n = 1 + (len(x) - 400) // 160
    f = x[np.arange(400)[None] + 160 * np.arange(n)[:, None]]
    f = f - f.mean(axis=1, keepdims=True)
    f = np.concatenate([f[:, :1] * 0.03, f[:, 1:] - 0.97 * f[:, :-1]], axis=1) * window
    power = np.abs(np.fft.rfft(f, 512)) ** 2
    y = np.log(np.maximum(power @ bank.T, 1.1920929e-07)).astype(np.float32)
    return y - y.mean(axis=0)


def redimnet_mel(x: np.ndarray, bank: np.ndarray, window: np.ndarray) -> np.ndarray:
    """`(72, T)` log-mel as ReDimNet computes it (pre-emphasis, 25/10 ms hamming), mean-normalised."""
    x = np.asarray(x, dtype=np.float32)
    y = np.concatenate([[x[0] - 0.97 * x[1]], x[1:] - 0.97 * x[:-1]])
    y = np.pad(y, 256, "reflect")
    n = 1 + (len(y) - 512) // 160
    f = y[np.arange(512)[None] + 160 * np.arange(n)[:, None]] * np.pad(window, 56)
    s = np.log((np.abs(np.fft.rfft(f, axis=1)) ** 2) @ bank + 1e-6).T.astype(np.float32)
    return s - s.mean(axis=1, keepdims=True)


class VoiceprintModels:
    """The installed models, loaded once."""

    def __init__(self, model_dir: Path, names: list[str] | None = None, threads: int = 2) -> None:
        import onnxruntime as ort

        self.names = names or available_models(model_dir)
        if not self.names:
            raise FileNotFoundError(f"no voice models in {model_dir}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        # Idle worker threads must sleep, not spin: this runs in the background next to real work.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._sessions: dict[str, Any] = {}
        for n in self.names:
            path = model_dir / MODEL_FILES[n][0]
            self._sessions[n] = ort.InferenceSession(
                str(path), opts, providers=["CPUExecutionProvider"]
            )
        self._front = None
        if "voicepalette" in self.names:
            front = np.load(model_dir / MODEL_FILES["voicepalette"][1])
            self._front = (front["bank"], front["window"])
        self.fingerprint = "+".join(model_fingerprint(model_dir, n) for n in self.names)

    def embed(self, name: str, clip: np.ndarray) -> np.ndarray:
        x = np.asarray(clip[: int(MAX_LINE_S * SR)], dtype=np.float32)
        short = int(MIN_LINE_S * SR)
        if name == "voicepalette":
            if len(x) < short:
                x = np.pad(x, (0, short - len(x)))
            feed = {"mel": redimnet_mel(x, *self._front)[None]}
        else:
            if len(x) < short:
                x = np.tile(x, int(np.ceil(short / max(1, len(x)))))
            feed = {"x": kaldi_fbank(x)[None]}
        return self._sessions[name].run(None, feed)[0][0]


Span = list[tuple[float, float]]
"""The sung parts of one line, in seconds. Long pauses inside a line are left out."""


def sung_parts(words: list[tuple[float, float]], join: float = 1.0) -> Span:
    """Word times joined into stretches; a gap longer than `join` seconds splits them.

    Only long gaps: cutting short breaths gained nothing on solo songs, but another singer answering in
    a long gap would otherwise be mixed into this line's fingerprint.
    """
    out: Span = []
    for a, b in sorted(words):
        if out and a - out[-1][1] <= join:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _cut(x: np.ndarray, span: Span | None) -> np.ndarray:
    parts = [x[int(a * SR) : int(b * SR)] for a, b in span or []]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def load_mono_16k(path: Path) -> np.ndarray:
    import subprocess

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path)]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def _pitch(x: np.ndarray, spans: list[Span | None]) -> np.ndarray:
    """Median pitch per line in semitones above 110 Hz (nan when too little is clearly voiced)."""
    from deepcuts.stages.align.islands import _get_swift_f0_detector

    out = np.full(len(spans), np.nan)
    det = _get_swift_f0_detector()
    if det is None or not len(x):
        return out
    r = det.detect(x, SR, fmin=55.0, fmax=1200.0)
    t, hz, conf = (np.asarray(v) for v in (r.timestamps, r.pitch_hz, r.confidence))
    for i, s in enumerate(spans):
        if not s:
            continue
        k = np.any([(t >= a) & (t <= b) for a, b in s], axis=0) & (conf > 0.85)
        if k.sum() >= 8:
            out[i] = float(np.median(12.0 * np.log2(hz[k] / 110.0)))
    return out


def _envelope_db(x: np.ndarray, hop: int = 320) -> np.ndarray:
    n = len(x) // hop
    return 10.0 * np.log10((x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1) + 1e-9)


def _moves_together(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two stems' loudness: high when both sing the same words at the same time."""
    ea, eb = _envelope_db(a), _envelope_db(b)
    if len(ea) < 15:
        return 0.0
    ea, eb = np.maximum(ea, ea.max() - 30), np.maximum(eb, eb.max() - 30)
    if ea.std() < 0.5 or eb.std() < 0.5:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


STEMS = ("vocals", "lead", "backing")


def line_prints(
    models: VoiceprintModels,
    name: str,
    stem_paths: dict[str, Path | None],
    spans: list[Span | None],
    cache: Path | None = None,
) -> dict[str, np.ndarray]:
    """Per line: fingerprint, loudness (dB) and pitch for each stem, and how far lead/backing move together.

    Reading a line takes a noticeable fraction of a second, so results are cached next to the song,
    keyed by the stems, the line timings and the model.
    """
    key = hashlib.sha256(f"{models.fingerprint}:{name}:v2".encode())
    for s in STEMS:
        p = stem_paths.get(s)
        st = p.stat() if p is not None and p.exists() else None
        key.update(f"{s}:{(st.st_size, st.st_mtime_ns) if st else None}".encode())
    key.update(repr([[(round(a, 3), round(b, 3)) for a, b in s or []] for s in spans]).encode())
    digest = key.hexdigest()
    if cache is not None and cache.exists():
        try:
            with np.load(cache) as z:
                if str(z["key"]) == digest:
                    return {k: z[k] for k in z.files if k != "key"}
        except Exception:  # unreadable cache: recompute
            pass
    audio = {
        s: load_mono_16k(p) for s in STEMS if (p := stem_paths.get(s)) is not None and p.exists()
    }
    out: dict[str, np.ndarray] = {}
    clips: dict[str, list[np.ndarray]] = {}
    for s, x in audio.items():
        clips[s] = [_cut(x, sp) for sp in spans]
        level = [
            10.0 * np.log10(float(np.mean(c.astype(np.float64) ** 2)) + 1e-12)
            if len(c) >= SR // 10
            else -120.0
            for c in clips[s]
        ]
        prints = [
            models.embed(name, c) if db > -60.0 else None
            for c, db in zip(clips[s], level, strict=True)
        ]
        dim = next((len(e) for e in prints if e is not None), 192)
        out[f"{s}_print"] = np.array(
            [np.full(dim, np.nan) if e is None else unit(e) for e in prints], dtype=np.float32
        ).reshape(len(spans), dim)
        out[f"{s}_db"] = np.array(level)
        out[f"{s}_pitch"] = _pitch(x, spans)
    if "lead" in clips and "backing" in clips:
        out["together"] = np.array(
            [_moves_together(a, b) for a, b in zip(clips["lead"], clips["backing"], strict=True)]
        )
    if cache is not None:
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, key=np.array(digest), **out)
        tmp.replace(cache)
    return out
