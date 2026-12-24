"""Background, strictly UI-decoupled line-level singer attribution sidecar.

Design guarantees (per AGENTS.md Rule #4 — Strict Domain Decoupling):
1. Writes exclusively to ``<song_dir>/singer_attribution.json`` (disabled by default:
   ``Config.singer_attribution.enabled = False``).
2. NEVER mutates ``alignment.json``, ``Line.singer``, ``diarization.json``, ``out/timing.json``,
   ``out/lyrics.ass``, ``out/studio_room.json``, or karaoke stem-routing decisions.
3. Passes native ``StemSet`` paths to ``SingerEmbeddingEncoder`` so full-band 44.1 kHz models
   (e.g. ``SonyCSLParis/ssl-singer-identity``) read untouched 44.1 kHz stems rather than 16 kHz
   downsampled audio, with separate per-model threshold specs (``EncoderThresholdSpec``).
4. Loads confirmed human artist rosters and anchor lines (``evals/singer_rosters.json``),
   abstains from unanchored multi-singer splits when using uncalibrated acoustic features,
   and withholds ``"sure"`` confidence whenever solo/multi separation or register evidence is
   borderline.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

from deepcuts.models import Alignment, Line, SongMeta, StemSet
from deepcuts.stages.align.islands import _get_swift_f0_detector, _load_mono_16k

SingerLabel = Literal["A", "B", "C", "D", "Both", "Other", "Unsure"]
ConfidenceTier = Literal["sure", "not_sure"]

_SR_16K = 16000
_HOP_16K = 320  # 20 ms hop matching _swift_f0_track
_N_FFT_16K = 512
_N_MELS = 32
_N_CEP = 10

_TRACT_DIM_SCALES = np.array(
    [4.2, 3.1, 2.5, 2.1, 1.8, 1.6, 1.45, 1.35, 1.25, 1.2, 4.5, 4.5],
    dtype=np.float64,
)


def compute_singer_attribution_code_sha256() -> str:
    """Deterministic SHA-256 of the singer-attribution code for sidecar provenance."""
    here = Path(__file__)
    h = hashlib.sha256()
    for f in (here.name, "voiceprint.py", "singer_id.py", "voice_sidecar.py"):
        h.update((here.parent / f).read_bytes())
    return h.hexdigest()


def _sha256_head(path: Path | None, max_bytes: int = 2 * 1024 * 1024) -> str:
    if path is None or not path.exists():
        return "absent"
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:".encode())
    with path.open("rb") as fh:
        h.update(fh.read(max_bytes))
    return h.hexdigest()


def load_native_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV stem at its original native sample rate (e.g. 44.1 kHz) without 16 kHz loss."""
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            signed = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            x = signed.astype(np.float32) / 8388608.0
        else:
            samps, sr16 = _load_mono_16k(path)
            return np.asarray(samps, dtype=np.float32), sr16
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x, int(sr)
    except Exception:
        samps, sr16 = _load_mono_16k(path)
        return np.asarray(samps, dtype=np.float32), sr16


class EncoderThresholdSpec(BaseModel):
    """Per-model solo/multi decision & confidence thresholds (calibrated separately per encoder)."""

    unanchored_multi_singer_allowed: bool = False
    separation_min: float = 1.0
    silhouette_min: float = 0.25
    clear_solo_max_sep: float = 0.60
    borderline_margin_ratio: float = 0.22


class LineAcousticVoiceEvidence(BaseModel):
    voiced_frames: int = 0
    f0_median_hz: float | None = None
    f0_p10_hz: float | None = None
    f0_p90_hz: float | None = None
    lead_f0_median_hz: float | None = None
    backing_f0_median_hz: float | None = None
    formant_tilt_db: float | None = None
    breathiness_ratio_db: float | None = None
    high_air_44k_ratio_db: float | None = None
    lead_rms_db: float | None = None
    backing_rms_db: float | None = None
    dual_stem_timbre_divergence: float | None = None
    dual_register_bimodality: float = 0.0
    octave_harmony_ratio: float = 0.0
    pedal_lock_score: float = 0.0
    tract_axis_projection: float | None = None
    voice_margin: float | None = None
    """How much closer the line is to this voice than to the next one (cosine; `voice_id_v1`)."""
    sung_together: float | None = None
    """How far lead and backing move together in loudness (1 = the same words at the same time)."""


class LineSingerAttribution(BaseModel):
    line_index: int
    line_id: str
    start_s: float | None = None
    end_s: float | None = None
    text: str
    predicted_label: SingerLabel
    predicted_singer_name: str | None = None
    also_heard: str | None = None
    """A different singer in the backing behind the main one (not singing the line with them)."""
    confidence: ConfidenceTier
    posterior_prob: float
    reason: str
    evidence: LineAcousticVoiceEvidence
    reference_annotations: dict[str, dict[str, Any]] = Field(default_factory=dict)


class SongSingerDiagnosis(BaseModel):
    is_likely_multi_singer: bool
    estimated_singer_count: int
    solo_multi_borderline: bool = False
    vocal_tract_separation: float
    vocal_tract_silhouette: float
    calibration_status: Literal[
        "uncalibrated_acoustic_telemetry",
        "anchor_conditioned",
        "calibrated_neural_encoder",
    ] = "uncalibrated_acoustic_telemetry"
    abstention_reason: str | None = None
    catalog_linked_songs: list[str] = Field(default_factory=list)
    roster: list[dict[str, str]] = Field(default_factory=list)


class SongSingerAttribution(BaseModel):
    schema_version: int = 2
    song: str
    artist: str
    title: str
    generated_at_utc: str
    backend_id: str
    code_sha256: str
    audio_sha256s: dict[str, str] = Field(default_factory=dict)
    diagnosis: SongSingerDiagnosis
    lines: list[LineSingerAttribution]


class SingerEmbeddingEncoder(Protocol):
    """Pluggable line-level singing voiceprint encoder contract.

    Receives ``StemSet`` paths directly so full-band 44.1 kHz models (such as
    ``SonyCSLParis/ssl-singer-identity``) access native 44.1 kHz audio stems.
    """

    encoder_id: str
    is_pitch_invariant_neural: bool

    def encode_line_spans(
        self,
        stems: StemSet,
        line_word_spans: list[list[tuple[float, float]]],
        f0_hz_20ms: np.ndarray,
        f0_voiced_20ms: np.ndarray,
    ) -> np.ndarray:
        """Return ``(N_lines, D)`` voiceprint matrix (``np.nan`` rows for unvoiced lines)."""


_DEFAULT_ACOUSTIC_THRESHOLDS = EncoderThresholdSpec(
    # Derived from held-out dev solo tracks (e.g. LCD Soundsystem sep=2.61, Nausicaa sep=1.73):
    # unlearned spectral features cannot distinguish dynamic solo register shifts from 2 singers
    # without human anchors.
    unanchored_multi_singer_allowed=False,
    separation_min=1.15,
    silhouette_min=0.25,
    clear_solo_max_sep=0.58,
    borderline_margin_ratio=0.25,
)

_ENCODER_REGISTRY: dict[str, tuple[Callable[[], SingerEmbeddingEncoder], EncoderThresholdSpec]] = {}


def register_singer_encoder(
    name: str,
    factory: Callable[[], SingerEmbeddingEncoder],
    thresholds: EncoderThresholdSpec | None = None,
) -> None:
    """Register a pluggable neural/SSL singing encoder with its own dedicated thresholds."""
    spec = thresholds or EncoderThresholdSpec(
        unanchored_multi_singer_allowed=True,
        separation_min=0.45,
        silhouette_min=0.22,
        clear_solo_max_sep=0.30,
        borderline_margin_ratio=0.20,
    )
    _ENCODER_REGISTRY[name] = (factory, spec)


def resolve_singer_backend(backend_id: str, allow_noncommercial: bool = False) -> str:
    """``auto`` = the singing-voice model when installed *and permitted*, else the acoustic baseline."""
    if backend_id != "auto" and backend_id.partition(":")[0] != "voice_id_v1":
        return backend_id
    from deepcuts.voice_sidecar import resolve_voice_backend

    return resolve_voice_backend(backend_id, allow_noncommercial) or "acoustic_spectral_viterbi_v1"


def get_encoder_thresholds(backend_id: str) -> EncoderThresholdSpec:
    if backend_id == "auto":
        backend_id = "acoustic_spectral_viterbi_v1"
    if (
        backend_id.partition(":")[0] == "voice_id_v1"
    ):  # tuned in singer_id.TUNING, not by these thresholds
        return EncoderThresholdSpec(unanchored_multi_singer_allowed=True)
    if backend_id == "acoustic_spectral_viterbi_v1":
        return _DEFAULT_ACOUSTIC_THRESHOLDS
    if backend_id in _ENCODER_REGISTRY:
        return _ENCODER_REGISTRY[backend_id][1]
    raise ValueError(f"Unknown singer attribution backend {backend_id!r}")


def list_registered_singer_encoders() -> list[str]:
    return sorted({"acoustic_spectral_viterbi_v1", "voice_id_v1", *_ENCODER_REGISTRY.keys()})


def load_artist_roster_and_anchors(
    artist: str,
    rosters_path: Path | None,
) -> tuple[list[dict[str, str]], dict[str, dict[int, str]]]:
    """Load human-confirmed singer roster and 0-based anchor line map for ``artist``."""
    if rosters_path is None or not rosters_path.exists():
        return ([], {})
    try:
        doc = json.loads(rosters_path.read_text(encoding="utf-8"))
    except Exception:
        return ([], {})
    needle = artist.strip().lower()
    for band_name, entry in doc.items():
        if band_name.strip().lower() != needle or not isinstance(entry, dict):
            continue
        roster = [
            {str(k): str(v) for k, v in s.items()}
            for s in (entry.get("singers") or [])
            if isinstance(s, dict) and "id" in s and "name" in s
        ]
        anchors_by_song: dict[str, dict[int, str]] = {}
        for anc in entry.get("anchors") or []:
            if not isinstance(anc, dict) or not anc.get("song"):
                continue
            s_key = str(anc["song"])
            line_map: dict[int, str] = {}
            for one_based_str, role_ab in (anc.get("lines") or {}).items():
                idx0 = int(one_based_str) - 1
                if idx0 >= 0 and role_ab in ("A", "B", "C", "D"):
                    line_map[idx0] = role_ab
            if line_map:
                anchors_by_song[s_key] = line_map
        return (roster, anchors_by_song)
    return ([], {})


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _hz_to_midi_scalar(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(hz, 1e-3) / 440.0)


def _build_mel_filterbank(
    sr: int = _SR_16K,
    n_fft: int = _N_FFT_16K,
    n_mels: int = _N_MELS,
    fmin: float = 130.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    mels = np.linspace(float(_hz_to_mel(fmin)), float(_hz_to_mel(fmax)), n_mels + 2)
    hz = _mel_to_hz(mels)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - left) / max(1e-6, center - left)
        down = (right - freqs) / max(1e-6, right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        norm = fb[m].sum()
        if norm > 0:
            fb[m] /= norm
    return fb


def _build_dct_matrix(n_cep: int = _N_CEP, n_mels: int = _N_MELS) -> np.ndarray:
    k = np.arange(1, n_cep + 1, dtype=np.float64)[:, None]
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * k * (2.0 * n + 1.0) / (2.0 * n_mels)) * math.sqrt(2.0 / n_mels)
    lifter = 1.0 + (n_cep / 2.0) * np.sin(math.pi * k[:, 0] / n_cep)
    return basis * (lifter[:, None] / np.mean(lifter))


_MEL_FB_16K = _build_mel_filterbank()
_DCT_LIFTERED = _build_dct_matrix()
_HANN_16K = np.hanning(_N_FFT_16K).astype(np.float64)
_FREQS_16K = np.fft.rfftfreq(_N_FFT_16K, d=1.0 / _SR_16K)


def _stft_power_frames_16k(samples_16k: np.ndarray) -> np.ndarray:
    x = np.asarray(samples_16k, dtype=np.float64)
    if x.size == 0:
        return np.zeros((0, _N_FFT_16K // 2 + 1), dtype=np.float64)
    n_frames = max(1, 1 + max(0, len(x) - 1) // _HOP_16K)
    pad_needed = (n_frames - 1) * _HOP_16K + _N_FFT_16K
    padded = np.zeros(max(len(x) + _N_FFT_16K, pad_needed), dtype=np.float64)
    half = _N_FFT_16K // 2
    padded[half : half + len(x)] = x
    idx = np.arange(_N_FFT_16K)[None, :] + (np.arange(n_frames) * _HOP_16K)[:, None]
    frames = padded[idx] * _HANN_16K[None, :]
    spec = np.fft.rfft(frames, axis=1)
    return (spec.real * spec.real + spec.imag * spec.imag) / float(_N_FFT_16K)


def _band_db_16k(power: np.ndarray, lo_hz: float, hi_hz: float) -> np.ndarray:
    freqs = _FREQS_16K
    mask = (freqs >= lo_hz) & (freqs < hi_hz)
    if not np.any(mask):
        return np.full(len(power), -100.0, dtype=np.float64)
    band_pow = np.mean(power[:, mask], axis=1)
    return 10.0 * np.log10(np.maximum(band_pow, 1e-12))


def _native_high_air_ratio_db(
    native_samples: np.ndarray,
    native_sr: int,
    spans: list[tuple[float, float]],
) -> float | None:
    """Measure 8-16 kHz full-band vocal air relative to 0.3-3.5 kHz body on native >=32 kHz stems."""
    if native_sr < 32000 or native_samples.size == 0 or not spans:
        return None
    segs: list[np.ndarray] = []
    for s, e in spans:
        i0 = max(0, int(round(s * native_sr)))
        i1 = min(len(native_samples), int(round(e * native_sr)))
        if i1 - i0 >= 1024:
            segs.append(native_samples[i0:i1])
    if not segs:
        return None
    cat = np.concatenate(segs).astype(np.float64)
    n_fft = 2048
    hop = 1024
    if len(cat) < n_fft:
        return None
    n_fr = 1 + (len(cat) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_fr) * hop)[:, None]
    win = np.hanning(n_fft)
    spec = np.fft.rfft(cat[idx] * win[None, :], axis=1)
    pw = (spec.real * spec.real + spec.imag * spec.imag) / float(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(native_sr))
    body_m = (freqs >= 300.0) & (freqs < 3500.0)
    air_m = (freqs >= 8000.0) & (freqs <= min(16000.0, 0.48 * native_sr))
    if not np.any(body_m) or not np.any(air_m):
        return None
    body_db = 10.0 * np.log10(np.maximum(np.mean(pw[:, body_m], axis=1), 1e-12))
    active = body_db > (float(np.percentile(body_db, 85)) - 22.0)
    if not np.any(active):
        return None
    air_db = 10.0 * np.log10(np.maximum(np.mean(pw[:, air_m], axis=1), 1e-12))
    return float(np.median(air_db[active] - body_db[active]))


def _frame_tract_features(power: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(power) == 0:
        empty = np.zeros((0, _N_CEP + 2), dtype=np.float64)
        z = np.zeros(0, dtype=np.float64)
        return empty, z, z
    mel_pow = np.maximum(power @ _MEL_FB_16K.T, 1e-12)
    log_mel = np.log(mel_pow)
    log_mel_centered = log_mel - np.mean(log_mel, axis=1, keepdims=True)
    cep = log_mel_centered @ _DCT_LIFTERED.T
    low_formant_db = _band_db_16k(power, 250.0, 1250.0)
    high_formant_db = _band_db_16k(power, 1650.0, 4200.0)
    body_db = _band_db_16k(power, 250.0, 2500.0)
    air_db = _band_db_16k(power, 4200.0, 7600.0)
    formant_tilt = high_formant_db - low_formant_db
    breathiness = air_db - body_db
    raw = np.column_stack([cep, formant_tilt, breathiness])
    return raw / _TRACT_DIM_SCALES[None, :], formant_tilt, breathiness


def _line_word_spans(line: Line) -> list[tuple[float, float]]:
    spans = [
        (float(w.start), float(w.end))
        for w in line.words
        if w.start is not None and w.end is not None and float(w.end) > float(w.start)
    ]
    if spans:
        return spans
    if line.start is not None and line.end is not None and float(line.end) > float(line.start):
        return [(float(line.start), float(line.end))]
    return []


def _frame_mask_for_spans(n_frames: int, spans: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(n_frames, dtype=bool)
    if n_frames == 0 or not spans:
        return mask
    t = (np.arange(n_frames, dtype=np.float64) + 0.5) * (_HOP_16K / float(_SR_16K))
    for s, e in spans:
        mask |= (t >= s) & (t <= e)
    return mask


def _load_mono_16k_f32(path: Path) -> tuple[np.ndarray, int]:
    """Load 16 kHz mono float32 samples directly into NumPy without 3.8M Python float boxing."""
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            if sr == _SR_16K and sw in (2, 4) and ch >= 1:
                raw = wf.readframes(wf.getnframes())
                frame_bytes = ch * sw
                usable = (len(raw) // frame_bytes) * frame_bytes
                if sw == 2:
                    arr = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
                else:
                    arr = np.frombuffer(raw[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1, dtype=np.float32)
                return arr, _SR_16K
    except Exception:
        pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(_SR_16K),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    n_bytes = (len(proc.stdout) // 4) * 4
    return np.frombuffer(proc.stdout[:n_bytes], dtype="<f4").copy(), _SR_16K


def _swift_f0_track_np(
    samples_f32: np.ndarray,
    sr: int,
    n_frames: int,
    frame_s: float,
    *,
    fmin: float = 55.0,
    fmax: float = 1200.0,
    voicing_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy equivalent of `_swift_f0_track` returning `(voiced_bool, f0_hz_f64)`."""
    if n_frames <= 0 or samples_f32.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    detector = _get_swift_f0_detector()
    if detector is None:
        return np.zeros(n_frames, dtype=bool), np.zeros(n_frames, dtype=np.float64)
    try:
        arr = np.asarray(samples_f32, dtype=np.float32)
        res = detector.detect(arr, sr, fmin=fmin, fmax=fmax)  # type: ignore[attr-defined]
    except Exception:
        return np.zeros(n_frames, dtype=bool), np.zeros(n_frames, dtype=np.float64)

    ts = getattr(res, "timestamps", None)
    pitches = getattr(res, "pitch_hz", None)
    confs = getattr(res, "confidence", None)
    if ts is None or pitches is None or confs is None or len(ts) == 0:
        return np.zeros(n_frames, dtype=bool), np.zeros(n_frames, dtype=np.float64)

    ts_a = np.asarray(ts, dtype=np.float64)
    p_a = np.asarray(pitches, dtype=np.float64)
    c_a = np.asarray(confs, dtype=np.float64)
    m = min(len(ts_a), len(p_a), len(c_a))
    if m == 0:
        return np.zeros(n_frames, dtype=bool), np.zeros(n_frames, dtype=np.float64)

    t0 = float(ts_a[0])
    dt_ts = (
        float(ts_a[1] - ts_a[0])
        if m >= 2 and float(ts_a[1] - ts_a[0]) > 1e-6
        else (256.0 / float(sr))
    )
    t_c = (np.arange(n_frames, dtype=np.float64) + 0.5) * frame_s
    pos = (t_c - t0) / dt_ts
    clamped = (pos <= 0.0) | (pos >= m - 1)
    idx0 = np.where(pos <= 0.0, 0, np.where(pos >= m - 1, m - 1, np.floor(pos).astype(np.int64)))
    idx1 = np.where(clamped, idx0, np.minimum(m - 1, idx0 + 1))
    alpha = np.where(clamped, 0.0, pos - idx0)

    c0, c1 = c_a[idx0], c_a[idx1]
    p0, p1 = p_a[idx0], p_a[idx1]
    conf = np.clip((1.0 - alpha) * c0 + alpha * c1, 0.0, 1.0)
    active = conf >= voicing_threshold
    both_ok = (
        active & (c0 >= voicing_threshold) & (c1 >= voicing_threshold) & (p0 > 0.0) & (p1 > 0.0)
    )
    m0 = np.where(p0 > 0.0, 69.0 + 12.0 * np.log2(np.maximum(p0, 1e-9) / 440.0), 0.0)
    m1 = np.where(p1 > 0.0, 69.0 + 12.0 * np.log2(np.maximum(p1, 1e-9) / 440.0), 0.0)
    smooth = both_ok & (np.abs(m1 - m0) <= 2.0)
    midi_interp = (1.0 - alpha) * m0 + alpha * m1
    hz_smooth = 440.0 * (2.0 ** ((midi_interp - 69.0) / 12.0))
    hz_step = np.where(alpha < 0.5, p0, p1)
    hz_single = np.where((c0 >= c1) & (p0 > 0.0), p0, np.where(p1 > 0.0, p1, 0.0))
    hz = np.where(both_ok, np.where(smooth, hz_smooth, hz_step), hz_single)
    voiced = active & (hz > 0.0)
    hz_out = np.where(voiced, np.round(hz, 3), 0.0)
    return voiced, hz_out


class CepstralVocalTractEncoder:
    """Zero-download liftered vocal-tract cepstral + full-band 44.1 kHz air encoder."""

    encoder_id = "acoustic_spectral_viterbi_v1"
    is_pitch_invariant_neural = False

    def _encode_from_precomputed(
        self,
        power: np.ndarray,
        tract_frames: np.ndarray,
        line_word_spans: list[list[tuple[float, float]]],
        f0_voiced_20ms: np.ndarray,
    ) -> np.ndarray:
        n_frames = min(len(tract_frames), len(f0_voiced_20ms))
        out = np.full((len(line_word_spans), tract_frames.shape[1]), np.nan, dtype=np.float64)
        rms_db = _band_db_16k(power[:n_frames], 100.0, 7600.0) if n_frames > 0 else np.zeros(0)
        for i, spans in enumerate(line_word_spans):
            m = _frame_mask_for_spans(n_frames, spans)
            voiced_m = m & f0_voiced_20ms[:n_frames] & (rms_db > -52.0)
            if int(np.sum(voiced_m)) < 3:
                voiced_m = m & (rms_db > -45.0)
            if int(np.sum(voiced_m)) >= 3:
                out[i] = np.median(tract_frames[:n_frames][voiced_m], axis=0)
        return out

    def encode_line_spans(
        self,
        stems: StemSet,
        line_word_spans: list[list[tuple[float, float]]],
        f0_hz_20ms: np.ndarray,
        f0_voiced_20ms: np.ndarray,
    ) -> np.ndarray:
        samples_16k, _ = _load_mono_16k_f32(stems.vocals)
        power = _stft_power_frames_16k(np.asarray(samples_16k, dtype=np.float64))
        tract_frames, _, _ = _frame_tract_features(power)
        return self._encode_from_precomputed(power, tract_frames, line_word_spans, f0_voiced_20ms)


def _octave_and_pedal_metrics(
    power: np.ndarray,
    f0_hz: np.ndarray,
    voiced_mask: np.ndarray,
    lead_power: np.ndarray | None,
    backing_power: np.ndarray | None,
    lead_tract: np.ndarray | None,
    backing_tract: np.ndarray | None,
    lead_f0_hz: np.ndarray | None,
    lead_f0_voiced: np.ndarray | None,
    back_f0_hz: np.ndarray | None,
    back_f0_voiced: np.ndarray | None,
    span_mask: np.ndarray,
) -> tuple[
    float,
    float,
    float,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """Measure narrowband sub-octave harmony, dual-stem pitch/timbre split, and DSP pedal lock."""
    n = len(voiced_mask)
    if n == 0 or int(np.sum(voiced_mask)) < 4:
        return (0.0, 0.0, 0.0, None, None, None, None, None)

    lead_rms: float | None = None
    back_rms: float | None = None
    stem_div: float | None = None
    lead_f0_med: float | None = None
    back_f0_med: float | None = None

    if lead_power is not None and backing_power is not None:
        nl = min(n, len(lead_power), len(backing_power))
        vm = voiced_mask[:nl]
        sm = span_mask[:nl]
        if int(np.sum(vm)) >= 3:
            l_db_all = _band_db_16k(lead_power[:nl], 120.0, 7000.0)
            b_db_all = _band_db_16k(backing_power[:nl], 120.0, 7000.0)
            lead_rms = float(np.median(l_db_all[vm]))
            back_rms = float(np.median(b_db_all[vm]))
            if lead_f0_hz is not None and lead_f0_voiced is not None:
                lm = sm & lead_f0_voiced[:nl] & (l_db_all > -44.0)
                if int(np.sum(lm)) >= 3:
                    lp = lead_f0_hz[:nl][lm]
                    lp = lp[lp > 55.0]
                    if len(lp):
                        lead_f0_med = float(np.median(lp))
            if back_f0_hz is not None and back_f0_voiced is not None:
                bm = sm & back_f0_voiced[:nl] & (b_db_all > -44.0)
                if int(np.sum(bm)) >= 3:
                    bp = back_f0_hz[:nl][bm]
                    bp = bp[bp > 55.0]
                    if len(bp):
                        back_f0_med = float(np.median(bp))
            if (
                lead_tract is not None
                and backing_tract is not None
                and lead_rms > -41.0
                and back_rms > -41.0
                and abs(lead_rms - back_rms) < 14.0
            ):
                vl = np.median(lead_tract[:nl][vm], axis=0)
                vb = np.median(backing_tract[:nl][vm], axis=0)
                stem_div = float(np.linalg.norm(vl - vb) / math.sqrt(len(vl)))

    # Within-line bimodal F0 switching (e.g. tracker alternating between lower & upper octave voices)
    pitches = f0_hz[voiced_mask]
    pitches = pitches[pitches > 60.0]
    bimodality = 0.0
    if len(pitches) >= 8:
        midi_vals = 69.0 + 12.0 * np.log2(pitches / 440.0)
        p20, p80 = float(np.percentile(midi_vals, 20)), float(np.percentile(midi_vals, 80))
        if p80 - p20 >= 9.0:
            mid_m = 0.5 * (p20 + p80)
            lo_sh = float(np.mean(midi_vals <= mid_m - 2.5))
            hi_sh = float(np.mean(midi_vals >= mid_m + 2.5))
            bimodality = float(min(1.0, 2.0 * min(lo_sh, hi_sh)))

    idx = np.where(voiced_mask)[0]
    freqs = _FREQS_16K
    sub_hits = 0
    sub_env: list[float] = []
    main_env: list[float] = []

    for t in idx:
        f0 = float(f0_hz[t])
        if f0 <= 75.0:
            continue
        p_row = power[t]
        f0_mask = (freqs >= 0.88 * f0) & (freqs <= 1.12 * f0)
        e_f0 = float(np.max(p_row[f0_mask])) if np.any(f0_mask) else 1e-12
        if e_f0 <= 1e-11:
            continue

        # Narrowband sub-octave check: rejects broadband synth/pad bleed by requiring a sharp peak
        # at 0.5 * f0 above adjacent non-harmonic sidelobes (0.35*f0 and 0.66*f0).
        e_sub = 1e-12
        if f0 >= 170.0:
            sub_mask = (freqs >= 0.45 * f0) & (freqs <= 0.55 * f0)
            side_mask = ((freqs >= 0.32 * f0) & (freqs <= 0.41 * f0)) | (
                (freqs >= 0.61 * f0) & (freqs <= 0.72 * f0)
            )
            if np.any(sub_mask) and np.any(side_mask):
                e_sub = float(np.max(p_row[sub_mask]))
                e_side = float(np.median(p_row[side_mask]))
                rel_to_f0_db = 10.0 * math.log10(max(e_sub, 1e-12) / e_f0)
                peak_snr_db = 10.0 * math.log10(max(e_sub, 1e-12) / max(e_side, 1e-12))
                if rel_to_f0_db > -9.5 and peak_snr_db > 7.5:
                    sub_hits += 1
        sub_env.append(10.0 * math.log10(max(e_sub, 1e-12)))
        main_env.append(10.0 * math.log10(max(e_f0, 1e-12)))

    m_cnt = max(1, len(main_env))
    oct_ratio = float(sub_hits) / float(m_cnt)

    pedal_lock = 0.0
    if len(main_env) >= 6 and oct_ratio >= 0.22:
        a = np.asarray(sub_env, dtype=np.float64)
        b = np.asarray(main_env, dtype=np.float64)
        if float(np.std(a)) > 0.35 and float(np.std(b)) > 0.35:
            corr = float(np.corrcoef(a, b)[0, 1])
            if math.isfinite(corr):
                pedal_lock = float(np.clip((corr - 0.55) / 0.38, 0.0, 1.0))

    is_unison_double_bleed = False
    if (
        lead_f0_med is not None
        and back_f0_med is not None
        and lead_rms is not None
        and back_rms is not None
        and lead_rms > -39.0
        and back_rms > -39.0
        and abs(lead_rms - back_rms) < 13.0
    ):
        st_diff = abs(_hz_to_midi_scalar(lead_f0_med) - _hz_to_midi_scalar(back_f0_med))
        if st_diff < 3.5:
            # Unison double-track / Roformer stereo-chorus reverb bleed (Phase 7.0 physics)
            is_unison_double_bleed = True
        elif st_diff >= 7.0:
            oct_ratio = max(oct_ratio, min(1.0, st_diff / 12.0))
            pedal_lock *= 0.25

    if stem_div is not None and stem_div > 0.65 and not is_unison_double_bleed:
        oct_ratio = max(oct_ratio, min(1.0, stem_div))
        pedal_lock *= 0.35

    return (
        round(oct_ratio, 4),
        round(pedal_lock, 4),
        round(bimodality, 4),
        round(lead_rms, 2) if lead_rms is not None else None,
        round(back_rms, 2) if back_rms is not None else None,
        round(stem_div, 4) if stem_div is not None else None,
        round(lead_f0_med, 1) if lead_f0_med is not None else None,
        round(back_f0_med, 1) if back_f0_med is not None else None,
    )


def _deterministic_two_means(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = X - np.median(X, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = centered @ vt[0]
    lo_q = float(np.percentile(pc1, 30))
    hi_q = float(np.percentile(pc1, 70))
    lo_mask = pc1 <= lo_q
    hi_mask = pc1 >= hi_q
    c0 = np.median(X[lo_mask], axis=0) if np.any(lo_mask) else X[int(np.argmin(pc1))].copy()
    c1 = np.median(X[hi_mask], axis=0) if np.any(hi_mask) else X[int(np.argmax(pc1))].copy()
    labels = np.zeros(len(X), dtype=np.int64)
    for _ in range(25):
        d0 = np.linalg.norm(X - c0[None, :], axis=1)
        d1 = np.linalg.norm(X - c1[None, :], axis=1)
        new_labels = (d1 < d0).astype(np.int64)
        if np.all(new_labels == 0) or np.all(new_labels == 1):
            break
        nc0 = np.median(X[new_labels == 0], axis=0)
        nc1 = np.median(X[new_labels == 1], axis=0)
        if np.allclose(nc0, c0) and np.allclose(nc1, c1) and np.array_equal(new_labels, labels):
            labels = new_labels
            break
        c0, c1, labels = nc0, nc1, new_labels
    return c0, c1, labels


def _silhouette_k2(X: np.ndarray, labels: np.ndarray) -> float:
    n0 = int(np.sum(labels == 0))
    n1 = int(np.sum(labels == 1))
    if n0 < 2 or n1 < 2:
        return 0.0
    dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    s_vals: list[float] = []
    for i in range(len(X)):
        same = labels == labels[i]
        other = ~same
        same[i] = False
        a = float(np.mean(dists[i, same])) if np.any(same) else 0.0
        b = float(np.mean(dists[i, other])) if np.any(other) else 0.0
        s_vals.append((b - a) / max(a, b, 1e-8))
    return float(np.mean(s_vals))


def _decode_sticky_viterbi(
    log_emissions: np.ndarray,
    stickiness: float = 0.38,
) -> tuple[np.ndarray, np.ndarray]:
    n_lines, n_states = log_emissions.shape
    if n_lines == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, n_states), dtype=np.float64)

    log_trans = np.full((n_states, n_states), -stickiness, dtype=np.float64)
    np.fill_diagonal(log_trans, 0.0)
    row_lse = np.log(np.sum(np.exp(log_trans), axis=1, keepdims=True))
    log_trans = log_trans - row_lse

    dp = np.zeros((n_lines, n_states), dtype=np.float64)
    ptr = np.zeros((n_lines, n_states), dtype=np.int64)
    dp[0] = log_emissions[0] - math.log(n_states)
    for t in range(1, n_lines):
        scores = dp[t - 1][:, None] + log_trans
        ptr[t] = np.argmax(scores, axis=0)
        dp[t] = log_emissions[t] + scores[ptr[t], np.arange(n_states)]
    path = np.zeros(n_lines, dtype=np.int64)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n_lines - 2, -1, -1):
        path[t] = ptr[t + 1, path[t + 1]]

    alpha = np.zeros((n_lines, n_states), dtype=np.float64)
    alpha[0] = log_emissions[0] - math.log(n_states)
    for t in range(1, n_lines):
        m = alpha[t - 1][:, None] + log_trans
        mx = np.max(m, axis=0)
        alpha[t] = log_emissions[t] + mx + np.log(np.sum(np.exp(m - mx[None, :]), axis=0))

    beta = np.zeros((n_lines, n_states), dtype=np.float64)
    for t in range(n_lines - 2, -1, -1):
        m = log_trans + (log_emissions[t + 1] + beta[t + 1])[None, :]
        mx = np.max(m, axis=1)
        beta[t] = mx + np.log(np.sum(np.exp(m - mx[:, None]), axis=1))

    log_post = alpha + beta
    mx_p = np.max(log_post, axis=1, keepdims=True)
    post = np.exp(log_post - mx_p)
    post /= np.sum(post, axis=1, keepdims=True)
    return path, post


_RAW_LINE_DATA_CACHE: dict[
    tuple[str, int, str, tuple[tuple[tuple[float, float], ...], ...]],
    dict[str, Any],
] = {}


def _extract_song_raw_line_data(
    song_name: str,
    lines: list[Line],
    stems: StemSet,
    encoder: SingerEmbeddingEncoder,
) -> dict[str, Any]:
    spans_per_line = [_line_word_spans(ln) for ln in lines]
    spans_key = tuple(tuple(sp) for sp in spans_per_line)
    vox_mtime = stems.vocals.stat().st_mtime_ns if stems.vocals.exists() else 0
    cache_key = (str(stems.vocals.resolve()), vox_mtime, encoder.encoder_id, spans_key)
    cached = _RAW_LINE_DATA_CACHE.get(cache_key)
    if cached is not None:
        return {
            "song_name": song_name,
            "embeddings": cached["embeddings"].copy(),
            "evidences": [ev.model_copy(deep=True) for ev in cached["evidences"]],
            "audio_sha256s": dict(cached["audio_sha256s"]),
        }

    has_dual_stems = bool(
        stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists()
    )
    if has_dual_stems:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f_vox16 = pool.submit(_load_mono_16k_f32, stems.vocals)
            f_lead16 = pool.submit(_load_mono_16k_f32, stems.lead)  # type: ignore[arg-type]
            f_back16 = pool.submit(_load_mono_16k_f32, stems.backing)  # type: ignore[arg-type]
            native_vox, native_sr = load_native_wav_mono(stems.vocals)
            vox_f32, sr16 = f_vox16.result()
            l_f32, l_sr = f_lead16.result()
            b_f32, b_sr = f_back16.result()
    else:
        vox_f32, sr16 = _load_mono_16k_f32(stems.vocals)
        native_vox, native_sr = load_native_wav_mono(stems.vocals)
        l_f32 = b_f32 = np.zeros(0, dtype=np.float32)
        l_sr = b_sr = _SR_16K

    power = _stft_power_frames_16k(vox_f32.astype(np.float64, copy=False))
    n_frames = len(power)
    tract_frames, tilt_frames, breath_frames = _frame_tract_features(power)
    line_masks = [_frame_mask_for_spans(n_frames, spans) for spans in spans_per_line]

    lead_power: np.ndarray | None = None
    back_power: np.ndarray | None = None
    lead_tract: np.ndarray | None = None
    back_tract: np.ndarray | None = None
    lead_f0_hz: np.ndarray | None = None
    lead_f0_voiced: np.ndarray | None = None
    back_f0_hz: np.ndarray | None = None
    back_f0_voiced: np.ndarray | None = None

    if has_dual_stems:
        lead_power = _stft_power_frames_16k(l_f32.astype(np.float64, copy=False))
        back_power = _stft_power_frames_16k(b_f32.astype(np.float64, copy=False))
        lead_tract, _, _ = _frame_tract_features(lead_power)
        back_tract, _, _ = _frame_tract_features(back_power)
        nl = min(n_frames, len(lead_power), len(back_power))
        l_db_chk = _band_db_16k(lead_power[:nl], 120.0, 7000.0) if nl > 0 else np.zeros(0)
        b_db_chk = _band_db_16k(back_power[:nl], 120.0, 7000.0) if nl > 0 else np.zeros(0)
        need_lead_f0 = any(int(np.sum(m[:nl] & (l_db_chk > -44.0))) >= 3 for m in line_masks)
        need_back_f0 = any(int(np.sum(m[:nl] & (b_db_chk > -44.0))) >= 3 for m in line_masks)

        frame_hop_s = _HOP_16K / float(_SR_16K)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f_vf0 = pool.submit(_swift_f0_track_np, vox_f32, sr16, n_frames, frame_hop_s)
            f_lf0 = (
                pool.submit(_swift_f0_track_np, l_f32, l_sr, len(lead_power), frame_hop_s)
                if need_lead_f0
                else None
            )
            f_bf0 = (
                pool.submit(_swift_f0_track_np, b_f32, b_sr, len(back_power), frame_hop_s)
                if need_back_f0
                else None
            )
            f0_voiced, f0_hz = f_vf0.result()
            if f_lf0 is not None:
                lead_f0_voiced, lead_f0_hz = f_lf0.result()
            else:
                lead_f0_voiced = np.zeros(len(lead_power), dtype=bool)
                lead_f0_hz = np.zeros(len(lead_power), dtype=np.float64)
            if f_bf0 is not None:
                back_f0_voiced, back_f0_hz = f_bf0.result()
            else:
                back_f0_voiced = np.zeros(len(back_power), dtype=bool)
                back_f0_hz = np.zeros(len(back_power), dtype=np.float64)
    else:
        f0_voiced, f0_hz = _swift_f0_track_np(vox_f32, sr16, n_frames, _HOP_16K / float(_SR_16K))

    # Pass full StemSet (preserving original 44.1 kHz paths) to external pluggable encoders,
    # while reusing already-computed STFT + cepstral frames for the built-in acoustic encoder.
    if type(encoder) is CepstralVocalTractEncoder:
        embs = encoder._encode_from_precomputed(power, tract_frames, spans_per_line, f0_voiced)
    else:
        embs = encoder.encode_line_spans(stems, spans_per_line, f0_hz, f0_voiced)
    rms_db = _band_db_16k(power[:n_frames], 100.0, 7600.0) if n_frames > 0 else np.zeros(0)

    evidences: list[LineAcousticVoiceEvidence] = []
    for spans, m in zip(spans_per_line, line_masks, strict=True):
        vm = m & f0_voiced[:n_frames] & (rms_db > -52.0)
        vf_count = int(np.sum(vm))
        if vf_count >= 2:
            pitches = f0_hz[:n_frames][vm]
            pitches = pitches[pitches > 55.0]
            f0_med = float(np.median(pitches)) if len(pitches) else None
            f0_p10 = float(np.percentile(pitches, 10)) if len(pitches) else None
            f0_p90 = float(np.percentile(pitches, 90)) if len(pitches) else None
            tilt_med = float(np.median(tilt_frames[:n_frames][vm]))
            breath_med = float(np.median(breath_frames[:n_frames][vm]))
        else:
            f0_med = f0_p10 = f0_p90 = tilt_med = breath_med = None
        hi_air_44k = _native_high_air_ratio_db(native_vox, native_sr, spans)
        (
            oct_ratio,
            pedal_lock,
            bimod,
            l_rms,
            b_rms,
            s_div,
            l_f0,
            b_f0,
        ) = _octave_and_pedal_metrics(
            power[:n_frames],
            f0_hz[:n_frames],
            vm,
            lead_power,
            back_power,
            lead_tract,
            back_tract,
            lead_f0_hz,
            lead_f0_voiced,
            back_f0_hz,
            back_f0_voiced,
            m,
        )
        evidences.append(
            LineAcousticVoiceEvidence(
                voiced_frames=vf_count,
                f0_median_hz=round(f0_med, 1) if f0_med is not None else None,
                f0_p10_hz=round(f0_p10, 1) if f0_p10 is not None else None,
                f0_p90_hz=round(f0_p90, 1) if f0_p90 is not None else None,
                lead_f0_median_hz=l_f0,
                backing_f0_median_hz=b_f0,
                formant_tilt_db=round(tilt_med, 2) if tilt_med is not None else None,
                breathiness_ratio_db=round(breath_med, 2) if breath_med is not None else None,
                high_air_44k_ratio_db=round(hi_air_44k, 2) if hi_air_44k is not None else None,
                lead_rms_db=l_rms,
                backing_rms_db=b_rms,
                dual_stem_timbre_divergence=s_div,
                dual_register_bimodality=bimod,
                octave_harmony_ratio=oct_ratio,
                pedal_lock_score=pedal_lock,
            )
        )

    result = {
        "song_name": song_name,
        "embeddings": embs,
        "evidences": evidences,
        "audio_sha256s": {
            "vocals": _sha256_head(stems.vocals),
            "lead": _sha256_head(stems.lead),
            "backing": _sha256_head(stems.backing),
        },
    }
    if len(_RAW_LINE_DATA_CACHE) >= 32:
        _RAW_LINE_DATA_CACHE.clear()
    _RAW_LINE_DATA_CACHE[cache_key] = {
        "embeddings": embs.copy(),
        "evidences": [ev.model_copy(deep=True) for ev in evidences],
        "audio_sha256s": dict(result["audio_sha256s"]),
    }
    return result


def compute_song_singer_attribution(
    *,
    song_name: str,
    meta: SongMeta,
    alignment: Alignment,
    stems: StemSet,
    backend_id: str = "acoustic_spectral_viterbi_v1",
    allow_noncommercial: bool = False,
    sibling_songs: list[tuple[str, Alignment, StemSet]] | None = None,
    roster: list[dict[str, str]] | None = None,
    anchor_lines: dict[int, str] | None = None,
    sibling_anchor_lines: dict[str, dict[int, str]] | None = None,
    existing_references: dict[int, dict[str, dict[str, Any]]] | None = None,
    thresholds_override: EncoderThresholdSpec | None = None,
    stickiness: float = 0.38,
) -> SongSingerAttribution:
    """Compute line-level singer attribution sidecar without mutating any alignment or UI file."""
    backend_id = resolve_singer_backend(backend_id, allow_noncommercial)
    if backend_id.partition(":")[0] == "voice_id_v1":
        from deepcuts.voice_sidecar import attribute_by_voice

        return attribute_by_voice(
            backend_id=backend_id,
            song_name=song_name,
            meta=meta,
            alignment=alignment,
            stems=stems,
            siblings=[s for s in sibling_songs or [] if s[0] != song_name and s[2].vocals.exists()],
            roster=roster or [],
            anchor_lines=anchor_lines or {},
            sibling_anchor_lines=sibling_anchor_lines or {},
            existing_references=existing_references or {},
        )
    # The acoustic baseline only knows two singers.
    anchor_lines = {i: c for i, c in (anchor_lines or {}).items() if c in ("A", "B")} or None
    sibling_anchor_lines = {
        n: kept
        for n, m in (sibling_anchor_lines or {}).items()
        if (kept := {i: c for i, c in m.items() if c in ("A", "B")})
    } or None
    encoder: SingerEmbeddingEncoder
    if backend_id == "acoustic_spectral_viterbi_v1":
        encoder = CepstralVocalTractEncoder()
    elif backend_id in _ENCODER_REGISTRY:
        encoder = _ENCODER_REGISTRY[backend_id][0]()
    else:
        raise ValueError(
            f"Unknown singer attribution backend {backend_id!r}; "
            f"available: {list_registered_singer_encoders()}"
        )
    tspec = thresholds_override or get_encoder_thresholds(backend_id)

    target_data = _extract_song_raw_line_data(song_name, alignment.lines, stems, encoder)
    all_records: list[tuple[str, int, np.ndarray, LineAcousticVoiceEvidence]] = []

    def _collect_solo_candidates(s_name: str, raw: dict[str, Any]) -> None:
        embs = raw["embeddings"]
        evs: list[LineAcousticVoiceEvidence] = raw["evidences"]
        for idx, ev in enumerate(evs):
            vec = embs[idx]
            if not np.all(np.isfinite(vec)):
                continue
            is_obvious_duet = (
                ev.dual_stem_timbre_divergence is not None
                and ev.dual_stem_timbre_divergence > 0.72
                and ev.pedal_lock_score < 0.55
            )
            if ev.voiced_frames >= 6 and not is_obvious_duet:
                all_records.append((s_name, idx, vec, ev))

    _collect_solo_candidates(song_name, target_data)
    linked_names: list[str] = []
    sibling_raw_by_name: dict[str, dict[str, Any]] = {}
    if sibling_songs:
        for sib_name, sib_aln, sib_stems in sibling_songs:
            if sib_name == song_name or not sib_stems.vocals.exists():
                continue
            sib_raw = _extract_song_raw_line_data(sib_name, sib_aln.lines, sib_stems, encoder)
            sibling_raw_by_name[sib_name] = sib_raw
            _collect_solo_candidates(sib_name, sib_raw)
            linked_names.append(sib_name)

    anchors_A: list[tuple[np.ndarray, LineAcousticVoiceEvidence]] = []
    anchors_B: list[tuple[np.ndarray, LineAcousticVoiceEvidence]] = []
    if anchor_lines:
        for l_idx, role_ab in anchor_lines.items():
            if 0 <= l_idx < len(target_data["embeddings"]):
                v = target_data["embeddings"][l_idx]
                ev = target_data["evidences"][l_idx]
                if np.all(np.isfinite(v)):
                    (anchors_A if role_ab == "A" else anchors_B).append((v, ev))
    if sibling_anchor_lines:
        for sib_name, amap in sibling_anchor_lines.items():
            sib_raw = sibling_raw_by_name.get(sib_name)
            if sib_raw is None:
                continue
            for l_idx, role_ab in amap.items():
                if 0 <= l_idx < len(sib_raw["embeddings"]):
                    v = sib_raw["embeddings"][l_idx]
                    ev = sib_raw["evidences"][l_idx]
                    if np.all(np.isfinite(v)):
                        (anchors_A if role_ab == "A" else anchors_B).append((v, ev))

    has_anchors = bool(anchors_A and anchors_B)
    cal_status: Literal[
        "uncalibrated_acoustic_telemetry",
        "anchor_conditioned",
        "calibrated_neural_encoder",
    ] = (
        "anchor_conditioned"
        if has_anchors
        else (
            "calibrated_neural_encoder"
            if encoder.is_pitch_invariant_neural
            else "uncalibrated_acoustic_telemetry"
        )
    )
    name_map = {r["id"]: r["name"] for r in (roster or []) if "id" in r and "name" in r}

    if len(all_records) < 4 and not has_anchors:
        diag = SongSingerDiagnosis(
            is_likely_multi_singer=False,
            estimated_singer_count=1,
            solo_multi_borderline=True,
            vocal_tract_separation=0.0,
            vocal_tract_silhouette=0.0,
            calibration_status=cal_status,
            abstention_reason="insufficient_voiced_lines",
            catalog_linked_songs=linked_names,
            roster=roster or [],
        )
        line_objs: list[LineSingerAttribution] = []
        for i, ln in enumerate(alignment.lines):
            ev = target_data["evidences"][i]
            lbl: SingerLabel = "A" if ev.voiced_frames >= 4 else "Unsure"
            line_objs.append(
                LineSingerAttribution(
                    line_index=i,
                    line_id=f"P{i + 1:02d}",
                    start_s=ln.start,
                    end_s=ln.end,
                    text=ln.text,
                    predicted_label=lbl,
                    predicted_singer_name=name_map.get(lbl),
                    confidence="not_sure",
                    posterior_prob=0.55 if lbl == "A" else 0.0,
                    reason="insufficient_voiced_lines_for_clustering",
                    evidence=ev,
                    reference_annotations=(existing_references or {}).get(i, {}),
                )
            )
        return SongSingerAttribution(
            song=song_name,
            artist=meta.artist,
            title=meta.title,
            generated_at_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            backend_id=encoder.encoder_id,
            code_sha256=compute_singer_attribution_code_sha256(),
            audio_sha256s=target_data["audio_sha256s"],
            diagnosis=diag,
            lines=line_objs,
        )

    X_pool = (
        np.vstack([rec[2] for rec in all_records])
        if all_records
        else np.vstack([a[0] for a in (anchors_A + anchors_B)])
    )
    dim_norm = math.sqrt(float(X_pool.shape[1]))

    if has_anchors:
        cA = np.median(np.vstack([a[0] for a in anchors_A]), axis=0)
        cB = np.median(np.vstack([b[0] for b in anchors_B]), axis=0)
        lbls_pool = (
            np.linalg.norm(X_pool - cB[None, :], axis=1)
            < np.linalg.norm(X_pool - cA[None, :], axis=1)
        ).astype(np.int64)
        sep = float(np.linalg.norm(cA - cB) / dim_norm)
        sil = _silhouette_k2(X_pool, lbls_pool) if len(X_pool) >= 4 else 1.0
        is_multi = True
        borderline = False
        abstain_why = None
    else:
        c0, c1, lbls_pool = _deterministic_two_means(X_pool)
        f0_by_cluster: list[float] = []
        for cid, centroid in ((0, c0), (1, c1)):
            pitches_c = [
                rec[3].f0_median_hz
                for rec, lb in zip(all_records, lbls_pool, strict=True)
                if lb == cid and rec[3].f0_median_hz is not None
            ]
            tilt_score = float(centroid[-2]) if len(centroid) >= 2 else 0.0
            f0_tie = (float(np.median(pitches_c)) / 500.0) if pitches_c else 0.0
            f0_by_cluster.append(tilt_score + 0.25 * f0_tie)
        if f0_by_cluster[0] <= f0_by_cluster[1]:
            cA, cB = c0, c1
        else:
            cA, cB = c1, c0
            lbls_pool = 1 - lbls_pool

        sep = float(np.linalg.norm(cA - cB) / dim_norm)
        sil = _silhouette_k2(X_pool, lbls_pool)
        min_cluster_count = min(int(np.sum(lbls_pool == 0)), int(np.sum(lbls_pool == 1)))

        if not tspec.unanchored_multi_singer_allowed:
            is_multi = False
            # Without neural identity invariance, wide acoustic spread makes solo/multi uncertain
            song_pitches = [
                ev.f0_median_hz
                for ev in target_data["evidences"]
                if ev.f0_median_hz is not None and ev.voiced_frames >= 5
            ]
            f0_oct_span = (
                math.log2(max(song_pitches) / max(min(song_pitches), 1.0))
                if len(song_pitches) >= 2
                else 0.0
            )
            borderline = sep > tspec.clear_solo_max_sep or f0_oct_span >= 0.75
            abstain_why = (
                "unanchored_wide_register_requires_neural_encoder"
                if borderline
                else "unimodal_vocal_tract_solo_artist"
            )
        else:
            passes_sep = sep >= tspec.separation_min
            passes_sil = sil >= tspec.silhouette_min
            is_multi = passes_sep and passes_sil and min_cluster_count >= 2
            hi_sep = tspec.separation_min * (1.0 + tspec.borderline_margin_ratio)
            lo_sep = tspec.separation_min * (1.0 - tspec.borderline_margin_ratio)
            hi_sil = tspec.silhouette_min * (1.0 + tspec.borderline_margin_ratio)
            lo_sil = tspec.silhouette_min * (1.0 - tspec.borderline_margin_ratio)
            borderline = (lo_sep <= sep <= hi_sep) or (lo_sil <= sil <= hi_sil)
            abstain_why = None if is_multi else "unimodal_vocal_tract_solo_artist"

    if not is_multi:
        diag = SongSingerDiagnosis(
            is_likely_multi_singer=False,
            estimated_singer_count=1,
            solo_multi_borderline=borderline,
            vocal_tract_separation=round(sep, 4),
            vocal_tract_silhouette=round(sil, 4),
            calibration_status=cal_status,
            abstention_reason=abstain_why,
            catalog_linked_songs=linked_names,
            roster=roster or [],
        )
        solo_lines: list[LineSingerAttribution] = []
        for i, ln in enumerate(alignment.lines):
            ev = target_data["evidences"][i]
            voiced_ok = ev.voiced_frames >= 3
            # Never mark "sure" when solo/multi check is borderline!
            is_sure = (not borderline) and ev.voiced_frames >= 6
            prob = 0.88 if is_sure else (0.58 if voiced_ok else 0.0)
            why = (
                "borderline_solo_multi_unanchored"
                if borderline and voiced_ok
                else ("solo_vocal_tract_consistent" if voiced_ok else "unvoiced_or_whispered_line")
            )
            solo_lines.append(
                LineSingerAttribution(
                    line_index=i,
                    line_id=f"P{i + 1:02d}",
                    start_s=ln.start,
                    end_s=ln.end,
                    text=ln.text,
                    predicted_label="A" if voiced_ok else "Unsure",
                    predicted_singer_name=name_map.get("A") if voiced_ok else None,
                    confidence="sure" if is_sure else "not_sure",
                    posterior_prob=prob,
                    reason=why,
                    evidence=ev,
                    reference_annotations=(existing_references or {}).get(i, {}),
                )
            )
        return SongSingerAttribution(
            song=song_name,
            artist=meta.artist,
            title=meta.title,
            generated_at_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            backend_id=encoder.encoder_id,
            code_sha256=compute_singer_attribution_code_sha256(),
            audio_sha256s=target_data["audio_sha256s"],
            diagnosis=diag,
            lines=solo_lines,
        )

    # Multi-singer decoding over states {0: A, 1: B, 2: Both}
    axis = cB - cA
    axis_norm_sq = max(1e-8, float(np.dot(axis, axis)))
    c_mid = 0.5 * (cA + cB)
    temp = max(0.18, 0.35 * (sep**2))

    # Measure anchor F0 separation (in MIDI semitones) when anchors are available
    anc_A_midis = [
        _hz_to_midi_scalar(ev.f0_median_hz) for _, ev in anchors_A if ev.f0_median_hz is not None
    ]
    anc_B_midis = [
        _hz_to_midi_scalar(ev.f0_median_hz) for _, ev in anchors_B if ev.f0_median_hz is not None
    ]
    use_anchor_register = False
    anc_midi_A = 0.0
    anc_midi_B = 0.0
    if anc_A_midis and anc_B_midis and not encoder.is_pitch_invariant_neural:
        anc_midi_A = float(np.median(anc_A_midis))
        anc_midi_B = float(np.median(anc_B_midis))
        if abs(anc_midi_B - anc_midi_A) >= 7.0:
            use_anchor_register = True

    n_target = len(alignment.lines)
    log_em = np.zeros((n_target, 3), dtype=np.float64)

    for i in range(n_target):
        vec = target_data["embeddings"][i]
        ev = target_data["evidences"][i]
        if not np.all(np.isfinite(vec)) or ev.voiced_frames < 3:
            log_em[i] = np.array([0.0, 0.0, -0.40], dtype=np.float64)
            continue

        tract_proj = float(2.0 * np.dot(vec - c_mid, axis) / axis_norm_sq)

        if use_anchor_register and ev.f0_median_hz is not None:
            m_i = _hz_to_midi_scalar(ev.f0_median_hz)
            m_mid = 0.5 * (anc_midi_A + anc_midi_B)
            half_span = max(3.5, 0.5 * (anc_midi_B - anc_midi_A))
            pitch_proj = (m_i - m_mid) / half_span
            # Blend pitch register (mix-EQ invariant) with tract projection
            comb_proj = float(
                np.clip(0.80 * pitch_proj + 0.20 * np.clip(tract_proj, -1.5, 1.5), -2.0, 2.0)
            )
            ev.tract_axis_projection = round(comb_proj, 4)
            dA_cost = (comb_proj - (-1.0)) ** 2
            dB_cost = (comb_proj - 1.0) ** 2
            dM_cost = comb_proj**2
            local_temp = 0.65
        else:
            comb_proj = tract_proj
            ev.tract_axis_projection = round(tract_proj, 4)
            dA_cost = float(np.sum((vec - cA) ** 2)) / float(len(vec))
            dB_cost = float(np.sum((vec - cB) ** 2)) / float(len(vec))
            dM_cost = float(np.sum((vec - c_mid) ** 2)) / float(len(vec))
            local_temp = temp

        has_dual_stem_duet = False
        # Require pitch divergence (or unvoiced-stem fallback) so Roformer unison bleed doesn't trigger Both
        if (
            ev.dual_stem_timbre_divergence is not None
            and ev.dual_stem_timbre_divergence > 0.65
            and not (
                ev.lead_f0_median_hz is not None
                and ev.backing_f0_median_hz is not None
                and abs(
                    _hz_to_midi_scalar(ev.lead_f0_median_hz)
                    - _hz_to_midi_scalar(ev.backing_f0_median_hz)
                )
                < 3.5
            )
        ):
            has_dual_stem_duet = True
        # Also detect dual-stem register split across anchor registers
        if (
            use_anchor_register
            and ev.lead_f0_median_hz is not None
            and ev.backing_f0_median_hz is not None
            and ev.lead_rms_db is not None
            and ev.backing_rms_db is not None
            and ev.lead_rms_db > -39.0
            and ev.backing_rms_db > -39.0
            and abs(ev.lead_rms_db - ev.backing_rms_db) < 13.0
        ):
            m_mid = 0.5 * (anc_midi_A + anc_midi_B)
            l_side = (_hz_to_midi_scalar(ev.lead_f0_median_hz) - m_mid) * (anc_midi_B - anc_midi_A)
            b_side = (_hz_to_midi_scalar(ev.backing_f0_median_hz) - m_mid) * (
                anc_midi_B - anc_midi_A
            )
            if (
                l_side * b_side < 0
                and abs(
                    _hz_to_midi_scalar(ev.lead_f0_median_hz)
                    - _hz_to_midi_scalar(ev.backing_f0_median_hz)
                )
                >= 7.0
            ):
                has_dual_stem_duet = True

        eff_harmony = max(
            ev.octave_harmony_ratio * (1.0 - 0.85 * ev.pedal_lock_score),
            ev.dual_register_bimodality * (1.0 - 0.75 * ev.pedal_lock_score),
        )
        if has_dual_stem_duet:
            div_val = (
                ev.dual_stem_timbre_divergence
                if ev.dual_stem_timbre_divergence is not None
                else 0.85
            )
            eff_harmony = max(eff_harmony, max(0.78, 0.85 * div_val))

        pole_excess = max(0.0, abs(comb_proj) - 0.65) if not has_dual_stem_duet else 0.0
        duet_prior = -1.25 + 2.55 * eff_harmony - 2.10 * pole_excess
        if ev.pedal_lock_score > 0.70:
            duet_prior -= 1.45 * ev.pedal_lock_score

        log_em[i, 0] = -dA_cost / local_temp
        log_em[i, 1] = -dB_cost / local_temp
        log_em[i, 2] = (-dM_cost / local_temp) + duet_prior

        if anchor_lines and i in anchor_lines:
            pinned = 0 if anchor_lines[i] == "A" else 1
            log_em[i] = np.array([-14.0, -14.0, -14.0], dtype=np.float64)
            log_em[i, pinned] = 0.0

    v_path, post = _decode_sticky_viterbi(log_em, stickiness=stickiness)
    state_labels: tuple[SingerLabel, SingerLabel, SingerLabel] = ("A", "B", "Both")

    out_lines: list[LineSingerAttribution] = []
    for i, ln in enumerate(alignment.lines):
        ev = target_data["evidences"][i]
        vec = target_data["embeddings"][i]
        st_idx = int(v_path[i])
        p_best = float(post[i, st_idx])
        sorted_p = np.sort(post[i])
        margin = float(sorted_p[-1] - sorted_p[-2])

        is_pinned_anchor = bool(anchor_lines and i in anchor_lines)
        if not np.all(np.isfinite(vec)) or ev.voiced_frames < 3:
            lbl: SingerLabel = "Unsure"
            conf: ConfidenceTier = "not_sure"
            why = "unvoiced_or_whispered_line"
            sname = None
        elif not is_pinned_anchor and (p_best < 0.48 or margin < 0.12):
            lbl = "Unsure"
            conf = "not_sure"
            why = "ambiguous_processed_or_blended_timbre"
            sname = None
        else:
            lbl = state_labels[st_idx]
            if is_pinned_anchor:
                conf = "sure"
                why = "verified_anchor_line"
            else:
                clear_line = (
                    not borderline and p_best >= 0.76 and margin >= 0.34 and ev.voiced_frames >= 6
                )
                conf = "sure" if clear_line else "not_sure"
                if lbl == "Both":
                    why = "dual_vocal_tract_harmony_non_pedal"
                elif ev.pedal_lock_score >= 0.68:
                    why = f"solo_{lbl}_with_pitch_pedal_octave"
                else:
                    why = (
                        f"anchor_conditioned_{lbl}" if has_anchors else f"vocal_tract_cluster_{lbl}"
                    )
            if lbl in ("A", "B"):
                sname = name_map.get(lbl)
            elif lbl == "Both" and "A" in name_map and "B" in name_map:
                sname = f"{name_map['A']} + {name_map['B']}"
            else:
                sname = None

        out_lines.append(
            LineSingerAttribution(
                line_index=i,
                line_id=f"P{i + 1:02d}",
                start_s=ln.start,
                end_s=ln.end,
                text=ln.text,
                predicted_label=lbl,
                predicted_singer_name=sname,
                confidence=conf,
                posterior_prob=round(p_best, 4),
                reason=why,
                evidence=ev,
                reference_annotations=(existing_references or {}).get(i, {}),
            )
        )

    diag = SongSingerDiagnosis(
        is_likely_multi_singer=True,
        estimated_singer_count=2,
        solo_multi_borderline=borderline,
        vocal_tract_separation=round(sep, 4),
        vocal_tract_silhouette=round(sil, 4),
        calibration_status=cal_status,
        abstention_reason=None,
        catalog_linked_songs=linked_names,
        roster=roster or [],
    )
    return SongSingerAttribution(
        song=song_name,
        artist=meta.artist,
        title=meta.title,
        generated_at_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        backend_id=encoder.encoder_id,
        code_sha256=compute_singer_attribution_code_sha256(),
        audio_sha256s=target_data["audio_sha256s"],
        diagnosis=diag,
        lines=out_lines,
    )


def load_existing_references(sidecar_path: Path) -> dict[int, dict[str, dict[str, Any]]]:
    """Preserve existing ``reference_annotations`` across sidecar refreshes."""
    if not sidecar_path.exists():
        return {}
    try:
        doc = json.loads(sidecar_path.read_text(encoding="utf-8"))
        out: dict[int, dict[str, dict[str, Any]]] = {}
        for ln in doc.get("lines") or []:
            refs = ln.get("reference_annotations")
            if isinstance(refs, dict) and refs:
                out[int(ln["line_index"])] = refs
        return out
    except Exception:
        return {}


def evaluate_against_provisional_corpus(
    corpus_path: Path,
    sidecars_by_song: dict[str, SongSingerAttribution],
    solo_control_sidecars: dict[str, SongSingerAttribution] | None = None,
) -> dict[str, Any]:
    """Score sidecar predictions against the provisional corpus and explicit baselines."""
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    roster_map = {r["id"]: r["name"] for r in corpus.get("roster", [])}
    both_display = (
        f"{roster_map.get('A', 'A')} + {roster_map.get('B', 'B')}"
        if "A" in roster_map and "B" in roster_map
        else "Both"
    )

    # Determine pitch midpoint from the 3 confirmed human anchors on song 1 solely for pitch baseline
    anc_info = corpus["human_confirmed_anchors"]
    anc_song = anc_info["song"]
    anc_sc = sidecars_by_song.get(anc_song)
    pitch_midpoint_hz = 190.0
    if anc_sc is not None:
        a_pitches: list[float] = []
        b_pitches: list[float] = []
        for lid, sname in anc_info["lines"].items():
            idx = int(lid.lstrip("P")) - 1
            f0 = anc_sc.lines[idx].evidence.f0_median_hz
            if f0 is not None:
                (a_pitches if sname == roster_map.get("A") else b_pitches).append(f0)
        if a_pitches and b_pitches:
            pitch_midpoint_hz = math.sqrt(float(np.median(a_pitches)) * float(np.median(b_pitches)))

    majority_name = corpus["provenance_summary"]["majority_class_baseline"]["always_label"]
    total_lines = 0
    scorable_lines = 0
    maj_all = 0
    maj_scorable = 0
    pitch_all = 0
    pitch_scorable = 0
    model_all = 0
    model_scorable = 0
    sure_total = 0
    sure_correct = 0
    anchor_hits = 0
    anchor_total = 0
    per_song: dict[str, dict[str, Any]] = {}

    for s_name, s_doc in sorted(corpus["songs"].items()):
        sc = sidecars_by_song[s_name]
        s_tot = len(s_doc["lines"])
        s_scr = s_maj = s_pit = s_mod = 0
        for entry in s_doc["lines"]:
            idx = int(entry["line_index"])
            prov_lbl = str(entry["provisional_label"])
            tier = str(entry["evidence_tier"])
            ln_pred = sc.lines[idx]

            norm_pred = ln_pred.predicted_label
            if norm_pred in ("A", "B"):
                pred_name = roster_map.get(norm_pred, norm_pred)
            elif norm_pred == "Both":
                pred_name = "Both"
            else:
                pred_name = norm_pred
            if ln_pred.predicted_singer_name == both_display:
                pred_name = "Both"

            f0 = ln_pred.evidence.f0_median_hz
            pit_name = (
                (roster_map["A"] if f0 < pitch_midpoint_hz else roster_map["B"])
                if f0 is not None
                else "Unsure"
            )

            total_lines += 1
            if prov_lbl == majority_name:
                maj_all += 1
            if prov_lbl == pit_name:
                pitch_all += 1
            if prov_lbl == pred_name:
                model_all += 1

            if tier == "human_confirmed_anchor":
                anchor_total += 1
                if pred_name == prov_lbl:
                    anchor_hits += 1

            if prov_lbl in (roster_map.get("A"), roster_map.get("B"), "Both"):
                scorable_lines += 1
                s_scr += 1
                if prov_lbl == majority_name:
                    maj_scorable += 1
                    s_maj += 1
                if prov_lbl == pit_name:
                    pitch_scorable += 1
                    s_pit += 1
                if prov_lbl == pred_name:
                    model_scorable += 1
                    s_mod += 1
                if ln_pred.confidence == "sure":
                    sure_total += 1
                    if prov_lbl == pred_name:
                        sure_correct += 1

        per_song[s_name] = {
            "total_lines": s_tot,
            "scorable_lines": s_scr,
            "majority_baseline_correct": s_maj,
            "anchor_pitch_baseline_correct": s_pit,
            "model_correct": s_mod,
        }

    solo_controls_summary: dict[str, Any] = {}
    if solo_control_sidecars:
        false_splits = [
            name
            for name, sc in solo_control_sidecars.items()
            if sc.diagnosis.is_likely_multi_singer
        ]
        solo_controls_summary = {
            "tested_songs": len(solo_control_sidecars),
            "false_multi_singer_splits": len(false_splits),
            "false_split_songs": false_splits,
            "per_song": {
                name: {
                    "is_likely_multi_singer": sc.diagnosis.is_likely_multi_singer,
                    "solo_multi_borderline": sc.diagnosis.solo_multi_borderline,
                    "sure_line_count": sum(1 for x in sc.lines if x.confidence == "sure"),
                    "vocal_tract_separation": sc.diagnosis.vocal_tract_separation,
                }
                for name, sc in sorted(solo_control_sidecars.items())
            },
        }

    return {
        "corpus_id": corpus["corpus_id"],
        "status": corpus["status"],
        "total_lines": total_lines,
        "scorable_lines": scorable_lines,
        "human_confirmed_anchors_correct": f"{anchor_hits}/{anchor_total}",
        "over_all_lines": {
            "majority_baseline": f"{maj_all}/{total_lines} ({100.0 * maj_all / max(1, total_lines):.1f}%)",
            "anchor_pitch_baseline": f"{pitch_all}/{total_lines} ({100.0 * pitch_all / max(1, total_lines):.1f}%)",
            "model": f"{model_all}/{total_lines} ({100.0 * model_all / max(1, total_lines):.1f}%)",
        },
        "over_scorable_lines": {
            "majority_baseline": f"{maj_scorable}/{scorable_lines} ({100.0 * maj_scorable / max(1, scorable_lines):.1f}%)",
            "anchor_pitch_baseline": f"{pitch_scorable}/{scorable_lines} ({100.0 * pitch_scorable / max(1, scorable_lines):.1f}%)",
            "model": f"{model_scorable}/{scorable_lines} ({100.0 * model_scorable / max(1, scorable_lines):.1f}%)",
        },
        "sure_tier_precision": (
            f"{sure_correct}/{sure_total} ({100.0 * sure_correct / sure_total:.1f}%)"
            if sure_total
            else "0/0"
        ),
        "solo_controls": solo_controls_summary,
        "per_song": per_song,
    }
