"""Self-hosted LAN / Tailscale GPU worker (`compute = "worker"`).

Turns any spare GPU machine (e.g. an 8GB RTX 2080 Linux/Windows PC on LAN or Tailscale) into a
zero-marginal-cost stem-separation + forced-alignment server for `deepcuts`.

Protocol (pure stdlib HTTP server + `httpx` client — zero extra web framework dependencies):
  - `GET  /health`   -> `{"ok": true, "gpu": "...", "vram_gb": ...}`
  - `POST /separate` -> body: JSON `{"audio_b64": "...", "cfg": {...}}` (16-bit FLAC)
                        resp: `{"stems": {name: b64_flac}, "models": [...], "log": [...]}`
  - `POST /align`    -> body: JSON `{"stem_b64": "...", "lines": [...], "language": "...",
                                     "strategy": "...", "align_cfg": {...}}`
                        resp: `{"lines": [...], "offset": ..., "log": [...]}`
  - Optional Bearer token authentication via `DEEPCUTS_WORKER_TOKEN` (or `worker.token_env`).

VRAM discipline for 8GB GPUs (RTX 2080):
  - Before `separate` runs two 3.2GB RoFormer passes, any cached aligner weights are evicted from
    VRAM if total GPU memory is <= 10GB, then `align` reloads the 0.6B aligner cleanly.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import gc
import json
import logging
import os
import subprocess
import tempfile
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import numpy as np

from deepcuts import audio
from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, StemSet
from deepcuts.remote.client import flac_bytes, write_wav
from deepcuts.workspace import SongDir

log = logging.getLogger(__name__)

STEMS = ("vocals", "instrumental", "lead", "backing")


def _gpu_info() -> tuple[str, float]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.name, round(props.total_memory / (1024**3), 2)
    except Exception:
        pass
    return "cpu/mps", 0.0


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@contextlib.contextmanager
def _captured_logs():
    notes: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            notes.append(record.getMessage())

    logger = logging.getLogger("deepcuts")
    handler, old_level = _Collect(level=logging.INFO), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield notes
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


class LocalGpuEngine:
    """Stateful single-GPU execution engine with automatic 8GB VRAM eviction."""

    def __init__(self, device: str = "auto") -> None:
        from deepcuts.stages.align import resolve_device

        self.device = resolve_device(device)
        self.gpu_name, self.vram_gb = _gpu_info()
        self._aligners: dict[tuple, object] = {}

    def _evict_aligners_if_tight_vram(self) -> None:
        if self._aligners and (0.0 < self.vram_gb <= 10.5):
            log.info(
                "8GB-class GPU (%.1f GB): evicting aligner before RoFormer separation", self.vram_gb
            )
            self._aligners.clear()
            _free_gpu()

    def separate_payload(self, payload: dict) -> dict:
        from deepcuts.stages.separate import run_separation

        self._evict_aligners_if_tight_vram()
        audio_flac = base64.b64decode(payload["audio_b64"])
        c = Config.model_validate(payload["cfg"])
        c.compute = "local"
        c.separation.backend = "local"
        if os.environ.get("DEEPCUTS_MODEL_DIR"):
            c.separation.model_dir = Path(os.environ["DEEPCUTS_MODEL_DIR"])
        t0 = time.monotonic()
        with _captured_logs() as notes, tempfile.TemporaryDirectory() as td:
            song = SongDir(Path(td) / "song").create()
            src = song.root / "source.flac"
            src.write_bytes(audio_flac)
            audio.to_wav(src, song.audio)
            stems = run_separation(song, c)
            t1 = time.monotonic()
            out = {
                name: base64.b64encode(flac_bytes(getattr(stems, name))).decode("ascii")
                for name in STEMS
                if getattr(stems, name) is not None
            }
            notes.append(
                f"on {self.gpu_name}: separation {t1 - t0:.1f}s, encode {time.monotonic() - t1:.1f}s"
            )
        _free_gpu()
        return {"stems": out, "models": stems.models, "log": notes}

    def align_payload(self, payload: dict) -> dict:
        from deepcuts.config import AlignConfig
        from deepcuts.stages.align import get_aligner

        stem_flac = base64.b64decode(payload["stem_b64"])
        cfg = AlignConfig.model_validate(payload["align_cfg"])
        key = (cfg.aligner, cfg.ctc_model, cfg.qwen3_model)
        aligner = self._aligners.get(key)
        if aligner is None:
            if len(self._aligners) >= 1 and (0.0 < self.vram_gb <= 10.5):
                self._aligners.clear()
                _free_gpu()
            aligner = self._aligners[key] = get_aligner(cfg, self.device)
        aligner.cfg = cfg  # type: ignore[attr-defined]
        lines = [Line.model_validate(x) for x in payload["lines"]]
        with _captured_logs() as notes, tempfile.TemporaryDirectory() as td:
            src = Path(td) / "stem.flac"
            src.write_bytes(stem_flac)
            wav = audio.to_wav(src, Path(td) / "stem.wav")
            out, offset = aligner.align(  # type: ignore[attr-defined]
                wav, lines, payload["language"], payload["strategy"]
            )
        _free_gpu()
        return {
            "lines": [line.model_dump(mode="json") for line in out],
            "offset": offset,
            "log": notes,
        }


def make_worker_server(
    host: str = "0.0.0.0",
    port: int = 8787,
    *,
    token: str | None = None,
    device: str = "auto",
    engine: LocalGpuEngine | None = None,
) -> HTTPServer:
    """Create a stdlib HTTPServer exposing `/health`, `/separate`, and `/align`."""
    eng = engine or LocalGpuEngine(device=device)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            log.debug("worker http: " + fmt, *args)

        def _check_auth(self) -> bool:
            if not token:
                return True
            got = self.headers.get("Authorization", "")
            if got == f"Bearer {token}":
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("", "/health"):
                if not self._check_auth():
                    return
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "device": eng.device,
                        "gpu": eng.gpu_name,
                        "vram_gb": eng.vram_gb,
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if self.path == "/separate":
                    self._send_json(200, eng.separate_payload(body))
                elif self.path == "/align":
                    self._send_json(200, eng.align_payload(body))
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as exc:
                log.exception("worker job failed")
                self._send_json(500, {"error": str(exc)})

    return HTTPServer((host, port), Handler)


# ---- Client side (`compute = "worker"` or `compute = "gcp"`) ---------------------------


def _worker_cfg(cfg: Config, target: str = "worker"):
    return cfg.gcp if target == "gcp" else cfg.worker


def _worker_headers(cfg: Config, target: str = "worker") -> dict[str, str]:
    wc = _worker_cfg(cfg, target)
    tok = os.environ.get(wc.token_env, "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _worker_url(cfg: Config, target: str = "worker") -> str:
    env_key = "DEEPCUTS_GCP_URL" if target == "gcp" else "DEEPCUTS_WORKER_URL"
    wc = _worker_cfg(cfg, target)
    url = (os.environ.get(env_key) or wc.url or "").strip().rstrip("/")
    if not url:
        hint = (
            "https://deepcuts-gpu-worker-xxxx.a.run.app"
            if target == "gcp"
            else "http://rtx2080.local:8787"
        )
        raise DeepcutsError(
            f"compute={target!r} requires `{target}.url` in deepcuts.toml (or ${env_key}), "
            f"e.g. {hint}"
        )
    return url


def ping_worker(cfg: Config, target: str = "worker") -> dict:
    base = _worker_url(cfg, target)
    try:
        r = httpx.get(f"{base}/health", headers=_worker_headers(cfg, target), timeout=5.0)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        raise DeepcutsError(f"GPU worker ({target}) at {base} unreachable: {exc}") from exc


_LAST_EXECUTED_BACKEND: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "deepcuts_last_executed_backend", default=None
)


def reset_executed_backend() -> None:
    """Clear recorded compute backend before running a stage."""
    _LAST_EXECUTED_BACKEND.set(None)


def get_executed_backend() -> str | None:
    """Return the actual compute backend ('worker', 'gcp', 'modal', 'local') that last succeeded."""
    return _LAST_EXECUTED_BACKEND.get()


def run_compute_chain(cfg: Config, runners: dict[str, object]):
    """Execute a GPU stage across `cfg.compute` or `cfg.compute_order` when `compute == 'auto'`.

    Skips unconfigured/unreachable backends and falls back automatically (e.g. local RTX 2080 ->
    Modal -> GCP Cloud Run L4 credits). Records the winning backend via `_LAST_EXECUTED_BACKEND`.
    """
    order = list(cfg.compute_order) if cfg.compute == "auto" else [cfg.compute]
    errors: list[str] = []
    for target in order:
        fn = runners.get(target)
        if fn is None:
            continue
        try:
            result = fn()  # type: ignore[operator]
            _LAST_EXECUTED_BACKEND.set(target)
            return result
        except Exception as exc:
            errors.append(f"{target}: {exc}")
            if len(order) > 1:
                log.warning(
                    "compute backend '%s' unavailable (%s); trying next fallback", target, exc
                )
            else:
                raise
    raise DeepcutsError("all compute backends failed: " + " | ".join(errors))


_GCP_MAX_SEPARATE_CHUNK_S = 75.0
_GCP_SEPARATE_OVERLAP_S = 8.0


def _read_pcm16_wav(path: Path) -> tuple[np.ndarray, int, int]:
    """Read a 16-bit PCM WAV into float64 `(frames, channels)` in `[-32768, 32767]`."""
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise DeepcutsError(f"Expected 16-bit PCM WAV at {path}, got {sw * 8}-bit")
    arr = np.frombuffer(raw, dtype="<i2").reshape(-1, ch).astype(np.float64)
    return arr, sr, ch


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int, ch: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.rint(samples), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _compute_separate_chunk_ranges(
    n_frames: int,
    sr: int,
    *,
    chunk_s: float = _GCP_MAX_SEPARATE_CHUNK_S,
    overlap_s: float = _GCP_SEPARATE_OVERLAP_S,
) -> list[tuple[int, int]]:
    """Split `n_frames` into overlapping `[start, end)` sample ranges under Cloud Run's 32 MB cap."""
    chunk_frames = max(1, int(round(chunk_s * sr)))
    if n_frames <= chunk_frames:
        return [(0, n_frames)]
    overlap_frames = min(chunk_frames // 2, max(1, int(round(overlap_s * sr))))
    step = max(1, chunk_frames - overlap_frames)
    min_tail = min(chunk_frames, overlap_frames + int(round(4.0 * sr)))
    ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < n_frames:
        end = min(n_frames, pos + chunk_frames)
        if end == n_frames and ranges and (end - pos) < min_tail:
            pos = max(0, n_frames - chunk_frames)
        ranges.append((pos, end))
        if end >= n_frames:
            break
        pos += step
    return ranges


def _stitch_separate_chunks(
    chunks: list[np.ndarray],
    ranges: list[tuple[int, int]],
    n_frames: int,
    sr: int,
) -> np.ndarray:
    """Stitch overlapping separated chunks using an interior-trimmed raised-cosine crossfade.

    Using identical fade weights across all 4 stems preserves exact linear additivity
    (`vocals + instrumental == mix`, `lead + backing == vocals`) through every seam.
    """
    if not chunks:
        raise DeepcutsError("No separated audio chunks to stitch")
    ch = chunks[0].shape[1]
    out = np.zeros((n_frames, ch), dtype=np.float64)
    prev_end = 0
    for idx, (chunk, (s0, s1)) in enumerate(zip(chunks, ranges, strict=True)):
        need = s1 - s0
        if chunk.shape[0] < need:
            pad = np.zeros((need - chunk.shape[0], ch), dtype=np.float64)
            chunk = np.vstack([chunk, pad])
        elif chunk.shape[0] > need:
            chunk = chunk[:need]
        if idx == 0:
            out[s0:s1] = chunk
            prev_end = s1
            continue
        ov = prev_end - s0
        if ov <= 0:
            out[s0:s1] = chunk
            prev_end = s1
            continue
        # Trim the outer 1.5s of each overlapping boundary so both chunks have full RoFormer context
        edge = min(int(round(1.5 * sr)), ov // 4)
        fade_start = s0 + edge
        fade_end = prev_end - edge
        fade_len = max(1, fade_end - fade_start)
        t = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)
        w = (0.5 * (1.0 - np.cos(np.pi * t)))[:, None]
        c_off = fade_start - s0
        out[fade_start:fade_end] = (1.0 - w) * out[fade_start:fade_end] + w * chunk[
            c_off : c_off + fade_len
        ]
        # After fade_end, take 100% of the new chunk (including the trimmed tail of the previous chunk)
        after_off = fade_end - s0
        out[fade_end:s1] = chunk[after_off:]
        prev_end = s1
    return out


def _post_separate_request(
    wav_path: Path, cfg: Config, *, target: str, base: str, wc
) -> tuple[dict, int]:
    upload = flac_bytes(wav_path)
    try:
        resp = httpx.post(
            f"{base}/separate",
            headers=_worker_headers(cfg, target),
            json={
                "audio_b64": base64.b64encode(upload).decode("ascii"),
                "cfg": cfg.model_dump(mode="json"),
            },
            timeout=wc.timeout,
        )
    except Exception as exc:
        raise DeepcutsError(f"GPU worker ({target}) /separate failed at {base}: {exc}") from exc
    if resp.status_code != 200:
        detail = resp.json().get("error", resp.text) if resp.content else f"HTTP {resp.status_code}"
        raise DeepcutsError(f"GPU worker ({target}) /separate error: {detail}")
    return resp.json(), len(upload)


def separate(song: SongDir, cfg: Config, *, target: str = "worker") -> StemSet:
    """Run stem separation on an HTTP GPU worker (`worker` LAN/Tailscale or `gcp` Cloud Run L4).

    Cloud Run HTTP/1.1 enforces a hard 32 MB response body cap; returning 4 stereo 44.1 kHz
    base64-encoded FLAC stems exceeds 32 MB for tracks longer than ~2 minutes. For `target='gcp'`,
    tracks exceeding 75s are automatically split into overlapping 75s windows and crossfade-stitched
    back to exact sample length while preserving linear stem additivity.
    """
    from deepcuts.stages.separate import make_karaoke

    base = _worker_url(cfg, target)
    wc = _worker_cfg(cfg, target)
    t0 = time.monotonic()

    use_chunked = False
    n_frames = sr = ch = 0
    pcm_samples: np.ndarray | None = None
    ranges: list[tuple[int, int]] = []
    if target == "gcp":
        try:
            pcm_samples, sr, ch = _read_pcm16_wav(song.audio)
            n_frames = pcm_samples.shape[0]
            ranges = _compute_separate_chunk_ranges(n_frames, sr)
            use_chunked = len(ranges) > 1
        except DeepcutsError:
            use_chunked = False

    stems_dir = song.stems_dir
    stems_dir.mkdir(parents=True, exist_ok=True)

    if not use_chunked:
        res, up_bytes = _post_separate_request(song.audio, cfg, target=target, base=base, wc=wc)
        log.info(
            "%s separate: %.1fs round trip (%.1f MB up)",
            target,
            time.monotonic() - t0,
            up_bytes / 1e6,
        )
        for note in res.get("log", []):
            log.debug("%s: %s", target, note)
        paths = {
            name: write_wav(base64.b64decode(b64), stems_dir / f"{name}.wav")
            for name, b64 in res["stems"].items()
        }
        models = list(res["models"])
    else:
        assert pcm_samples is not None
        log.info(
            "%s separate: chunking %.1fs audio into %d overlapping windows (Cloud Run 32 MB cap)",
            target,
            n_frames / sr,
            len(ranges),
        )
        per_stem_chunks: dict[str, list[np.ndarray]] = {}
        models: list[str] = []
        total_up = 0
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for idx, (s0, s1) in enumerate(ranges):
                chunk_wav = _write_pcm16_wav(td_p / f"chunk_{idx}.wav", pcm_samples[s0:s1], sr, ch)
                res, up_bytes = _post_separate_request(
                    chunk_wav, cfg, target=target, base=base, wc=wc
                )
                total_up += up_bytes
                if not models:
                    models = list(res.get("models") or [])
                for note in res.get("log", []):
                    log.debug("%s[chunk %d/%d]: %s", target, idx + 1, len(ranges), note)
                for name, b64 in res["stems"].items():
                    dec_wav = write_wav(base64.b64decode(b64), td_p / f"chunk_{idx}_{name}.wav")
                    arr, _, _ = _read_pcm16_wav(dec_wav)
                    per_stem_chunks.setdefault(name, []).append(arr)
        log.info(
            "%s separate (%d chunks): %.1fs round trip (%.1f MB up)",
            target,
            len(ranges),
            time.monotonic() - t0,
            total_up / 1e6,
        )
        paths = {
            name: _write_pcm16_wav(
                stems_dir / f"{name}.wav",
                _stitch_separate_chunks(chunks, ranges, n_frames, sr),
                sr,
                ch,
            )
            for name, chunks in per_stem_chunks.items()
            if len(chunks) == len(ranges)
        }

    if "vocals" not in paths or "instrumental" not in paths:
        raise DeepcutsError(f"{target} separation returned {sorted(paths)}")
    karaoke = make_karaoke(stems_dir, paths["instrumental"], paths.get("backing"), cfg)
    return StemSet(
        vocals=paths["vocals"],
        instrumental=paths["instrumental"],
        karaoke=karaoke,
        lead=paths.get("lead"),
        backing=paths.get("backing"),
        backend=target,
        models=models,
    )


class HttpWorkerAligner:
    """Aligner protocol executed over HTTP on a self-hosted LAN/Tailscale or GCP Cloud Run worker."""

    def __init__(self, cfg: Config, *, target: str = "worker") -> None:
        self.cfg = cfg
        self.target = target
        self.name = cfg.align.aligner

    def align(
        self, audio_path: Path, lines: list[Line], language: str, strategy: str
    ) -> tuple[list[Line], float | None]:
        base = _worker_url(self.cfg, self.target)
        wc = _worker_cfg(self.cfg, self.target)
        # Qwen3, CTC, VAD, and F0 all operate on 16kHz mono; 16kHz mono FLAC is ~4 MB for a 6-min
        # ballad (vs ~34 MB base64 for 44.1kHz stereo), staying well inside Cloud Run's 32 MB limit.
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "flac", "pipe:1",
            ],
            capture_output=True,
            check=True,
        )  # fmt: skip
        upload = proc.stdout
        try:
            resp = httpx.post(
                f"{base}/align",
                headers=_worker_headers(self.cfg, self.target),
                json={
                    "stem_b64": base64.b64encode(upload).decode("ascii"),
                    "lines": [line.model_dump(mode="json") for line in lines],
                    "language": language,
                    "strategy": strategy,
                    "align_cfg": self.cfg.align.model_dump(mode="json"),
                },
                timeout=wc.timeout,
            )
        except Exception as exc:
            raise DeepcutsError(
                f"GPU worker ({self.target}) /align failed at {base}: {exc}"
            ) from exc
        if resp.status_code != 200:
            try:
                detail = resp.json().get("error", resp.text[:300])
            except ValueError:
                detail = f"HTTP {resp.status_code}: {resp.text[:200]}"
            raise DeepcutsError(f"GPU worker ({self.target}) /align error: {detail}")
        res = resp.json()
        for note in res.get("log", []):
            log.debug("%s: %s", self.target, note)
        return [Line.model_validate(x) for x in res["lines"]], res["offset"]
