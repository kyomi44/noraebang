"""Phase 4.0: Multi-Scale Melodic, Articulatory, Cross-Stem Coherence & Boundary Uncertainty Signals.

Preserves continuous musical and vocal-tract evidence on a unified `20 ms` frame grid (`frame_s = 0.02`):
1. Continuous melodic pitch (`f0_hz`, `f0_midi`, `f0_confidence`, semitone velocity/acceleration,
   and vibrato-robust multi-scale `note_step_st` transitions), backed by `SwiftF0` ONNX when
   installed with a deterministic normalized-autocorrelation fallback for lightweight CI environments.
2. 8-band log-spectral vocal-tract envelope (`80..7900 Hz`) and loudness-invariant mean-centered
   spectral shape (`shape_db`), using vectorized `numpy.fft.rfft` when available and a pure-Python
   radix-2 FFT fallback when `numpy` is absent.
3. Multi-timescale (`20, 60, 120, 240 ms` = `1, 3, 6, 12` frames) articulatory change-point
   detection inside continuous voicing with an explicit **melisma safeguard** (requiring vocal-tract
   formant/fricative/constriction change so pure `F0`-only note glides/steps never fabricate word
   boundaries).
4. Cross-stem time-frequency trajectory coherence (`vocals` vs. `instrumental` 8-band patches) to
   separate accompaniment bleed (e.g. guitar/fx licks sharing harmonic trajectories) from singing.
5. Calibrated frame-level boundary uncertainty (`prob_mass_100ms`, `boundary_entropy`, `top2_margin`)
   for both raw CTC frame log-posteriors (`[T, V]`) and multi-scale acoustic boundary likelihoods,
   plus song-adaptive syllable-duration trigger estimation (`3x` expected syllable duration + `1.2s`).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from pathlib import Path

from deepcuts.evals import _est_word_syllables
from deepcuts.models import Line
from deepcuts.stages.align.islands import (
    VocalFeatures,
    _load_mono_16k,
    _swift_f0_track,
    apply_sbr_confidence_db,
    compute_onset_strength,
    compute_soft_sbr_weights,
    fuse_activity,
    hz_to_midi,
)
from deepcuts.stages.align.matching import is_nonlexical_word
from deepcuts.stages.align.prosody import vocal_floors

# 8 vocal-tract & articulation frequency bands (Hz) at 16 kHz sample rate (8 kHz Nyquist):
# Band 0: fundamental chest (80-220 Hz)
# Band 1: low F1 / nasal murmur (220-480 Hz)
# Band 2: open-mouth high F1 (480-950 Hz)
# Band 3: back-vowel low F2 (950-1650 Hz)
# Band 4: front-vowel / palatal glide high F2 (1650-2700 Hz)
# Band 5: F3 / singer's formant cluster (2700-4100 Hz)
# Band 6: postalveolar fricatives & plosive bursts (4100-5800 Hz)
# Band 7: alveolar sibilants & aspiration (5800-7900 Hz)
SPECTRAL_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (80.0, 220.0),
    (220.0, 480.0),
    (480.0, 950.0),
    (950.0, 1650.0),
    (1650.0, 2700.0),
    (2700.0, 4100.0),
    (4100.0, 5800.0),
    (5800.0, 7900.0),
)

MULTI_SCALE_FRAMES: tuple[int, ...] = (1, 3, 6, 12)  # 20ms, 60ms, 120ms, 240ms at 20ms hop
_N_FFT = 512


@dataclass
class BoundaryUncertainty:
    """Calibrated boundary placement uncertainty around a candidate word transition."""

    boundary_s: float
    prob_mass_100ms: float
    boundary_entropy: float
    top2_margin: float
    best_alt_s: float
    best_alt_gain: float


@dataclass
class TrackAcousticProfile:
    """Unified 20ms frame-aligned melodic, spectral, coherence, and change-point profile."""

    frame_s: float
    duration: float
    levels_db: list[float]
    eff_db: list[float]
    sbr_weights: list[float]
    active: list[bool]
    onset_strength: list[float]
    f0_voiced: list[bool]
    f0_hz: list[float]
    f0_midi: list[float]
    f0_confidence: list[float]
    f0_source: str
    f0_vel_st_per_s: list[float] = field(default_factory=list)
    f0_acc_st_per_s2: list[float] = field(default_factory=list)
    note_step_st: list[float] = field(default_factory=list)
    band_db: list[tuple[float, ...]] = field(default_factory=list)
    shape_db: list[tuple[float, ...]] = field(default_factory=list)
    harmonicity: list[float] = field(default_factory=list)
    sibilant_ratio: list[float] = field(default_factory=list)
    articulatory_flux: list[float] = field(default_factory=list)
    melisma_score: list[float] = field(default_factory=list)
    word_changepoint_score: list[float] = field(default_factory=list)
    offset_release_score: list[float] = field(default_factory=list)
    cross_stem_coherence: list[float] = field(default_factory=list)
    loud_floor_db: float = -26.0
    breath_floor_db: float = -34.0
    ctc_char_log_posteriors: dict[str, list[float]] | None = None

    @property
    def num_frames(self) -> int:
        return len(self.levels_db)

    def frame_at(self, t_s: float) -> int:
        if not self.levels_db or self.frame_s <= 0.0:
            return 0
        return max(0, min(len(self.levels_db) - 1, int(round(t_s / self.frame_s))))

    def to_vocal_features(self) -> VocalFeatures:
        """Project onto a `VocalFeatures` instance with continuous F0 populated."""
        n = len(self.levels_db)
        open_db = [
            b[2] if len(b) > 2 else db for b, db in zip(self.band_db, self.levels_db, strict=False)
        ]
        zcr_est = [1200.0 + 4800.0 * s for s in self.sibilant_ratio]
        return VocalFeatures(
            frame_s=self.frame_s,
            duration=self.duration,
            levels_db=list(self.levels_db),
            vad_probs=[0.0] * n,
            f0_voiced=list(self.f0_voiced),
            onset_strength=list(self.onset_strength),
            active=list(self.active),
            open_db=open_db,
            zcr_hz=zcr_est,
            sbr_weights=list(self.sbr_weights),
            f0_hz=list(self.f0_hz),
            f0_midi=list(self.f0_midi),
            f0_confidence=list(self.f0_confidence),
            has_vad=False,
            has_f0=any(self.f0_voiced) or self.f0_source == "swift_f0",
        )


def _bit_reverse_indices(n: int) -> list[int]:
    bits = int(round(math.log2(n)))
    out = [0] * n
    for i in range(n):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        out[i] = rev
    return out


_REV_512 = _bit_reverse_indices(_N_FFT)
_HANN_512 = [0.5 * (1.0 - math.cos(2.0 * math.pi * k / (_N_FFT - 1))) for k in range(_N_FFT)]
_TWIDDLES_512: dict[int, list[complex]] = {}
for _length in (2, 4, 8, 16, 32, 64, 128, 256, 512):
    _half = _length // 2
    _ang = -2.0 * math.pi / _length
    _TWIDDLES_512[_length] = [cmath.exp(1j * _ang * k) for k in range(_half)]


def _pure_python_rfft_power_512(buf: list[float]) -> list[float]:
    """Iterative radix-2 512-point FFT power spectrum (`0..256` bins) without `numpy`."""
    a = [complex(buf[_REV_512[i]], 0.0) for i in range(_N_FFT)]
    length = 2
    while length <= _N_FFT:
        half = length // 2
        tw = _TWIDDLES_512[length]
        for start in range(0, _N_FFT, length):
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * tw[k]
                a[start + k] = u + v
                a[start + k + half] = u - v
        length <<= 1
    inv_n2 = 1.0 / (_N_FFT * _N_FFT)
    return [
        (a[b].real * a[b].real + a[b].imag * a[b].imag) * inv_n2 for b in range(_N_FFT // 2 + 1)
    ]


def _extract_8band_spectrogram(
    samples: list[float],
    sr: int,
    n_frames: int,
    frame_s: float,
) -> tuple[list[float], list[tuple[float, ...]], list[tuple[float, ...]], list[float]]:
    """Compute per-frame `(levels_db, band_db_8, shape_db_8, sibilant_ratio)`.

    Uses vectorized `numpy.fft.rfft` when `numpy` is installed (`< 25 ms` per 4-minute stem),
    falling back seamlessly to `_pure_python_rfft_power_512` in `numpy`-free CI environments.
    """
    hop = max(1, round(sr * frame_s))
    bin_hz = sr / float(_N_FFT)
    band_bins: list[tuple[int, int]] = []
    for lo_hz, hi_hz in SPECTRAL_BANDS_HZ:
        b0 = max(1, int(math.floor(lo_hz / bin_hz)))
        b1 = min(_N_FFT // 2 + 1, max(b0 + 1, int(math.ceil(hi_hz / bin_hz))))
        band_bins.append((b0, b1))

    levels_db: list[float] = []
    band_db: list[tuple[float, ...]] = []
    shape_db: list[tuple[float, ...]] = []
    sib_ratio: list[float] = []

    n_s = len(samples)
    if n_s == 0 or n_frames <= 0:
        z8 = (0.0,) * len(SPECTRAL_BANDS_HZ)
        return (
            [-100.0] * max(0, n_frames),
            [(-100.0,) * 8] * max(0, n_frames),
            [z8] * max(0, n_frames),
            [0.0] * max(0, n_frames),
        )

    try:
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32)
        # RMS levels on exact `hop` slices to match `extract_vocal_features` 1:1
        pad_rms = max(0, n_frames * hop - len(arr))
        arr_rms = np.pad(arr, (0, pad_rms))[: n_frames * hop].reshape(n_frames, hop)
        rms_vals = 10.0 * np.log10(np.mean(arr_rms * arr_rms, axis=1) + 1e-10)
        levels_db = [float(v) for v in rms_vals]

        # Centered 512-sample Hann windows around `(f + 0.5) * hop`
        half_w = _N_FFT // 2
        padded = np.pad(arr, (half_w, half_w + hop * 2))
        centers = (np.arange(n_frames) * hop + hop // 2 + half_w).astype(np.int64)
        idx = centers[:, None] - half_w + np.arange(_N_FFT)[None, :]
        frames_mat = padded[idx] * np.asarray(_HANN_512, dtype=np.float32)[None, :]
        spec = np.fft.rfft(frames_mat, n=_N_FFT, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag) / float(_N_FFT * _N_FFT)

        b_cols = []
        b_lin_cols = []
        for b0, b1 in band_bins:
            p_b = np.mean(power[:, b0:b1], axis=1)
            b_lin_cols.append(p_b)
            b_cols.append(10.0 * np.log10(p_b + 1e-12))
        b_mat = np.stack(b_cols, axis=1)  # [n_frames, 8]
        # Clamp per-frame dynamic range to 45 dB below frame's loudest band so inaudible
        # noise-floor fluctuations (-120 dB vs -80 dB) never distort mean-centered shape_db.
        b_floor = np.max(b_mat, axis=1, keepdims=True) - 45.0
        b_mat_clamped = np.maximum(b_mat, b_floor)
        b_lin = np.stack(b_lin_cols, axis=1)
        tot_lin = np.sum(b_lin, axis=1) + 1e-12
        hi_lin = b_lin[:, 6] + b_lin[:, 7]
        sib_arr = np.clip(hi_lin / tot_lin, 0.0, 1.0)

        mean_b = np.mean(b_mat_clamped, axis=1, keepdims=True)
        sh_mat = b_mat_clamped - mean_b
        for f in range(n_frames):
            band_db.append(tuple(round(float(x), 3) for x in b_mat[f]))
            if levels_db[f] <= -68.0:
                shape_db.append((0.0,) * 8)
                sib_ratio.append(0.0)
            else:
                shape_db.append(tuple(round(float(x), 3) for x in sh_mat[f]))
                sib_ratio.append(round(float(sib_arr[f]), 4))
        return levels_db, band_db, shape_db, sib_ratio
    except ImportError:
        pass

    # Pure-Python fallback (used on numpy-free CI runners)
    half_w = _N_FFT // 2
    for f in range(n_frames):
        chunk = samples[f * hop : (f + 1) * hop]
        if not chunk:
            rms_db = -100.0
        else:
            sq = sum(x * x for x in chunk)
            rms_db = 10.0 * math.log10(sq / len(chunk) + 1e-10)
        levels_db.append(rms_db)

        center = f * hop + hop // 2
        win_buf = [0.0] * _N_FFT
        for k in range(_N_FFT):
            si = center - half_w + k
            if 0 <= si < n_s:
                win_buf[k] = samples[si] * _HANN_512[k]
        pw = _pure_python_rfft_power_512(win_buf)
        b_vals: list[float] = []
        b_lins: list[float] = []
        for b0, b1 in band_bins:
            seg = pw[b0:b1]
            mp = sum(seg) / max(1, len(seg))
            b_lins.append(mp)
            b_vals.append(round(10.0 * math.log10(mp + 1e-12), 3))
        band_db.append(tuple(b_vals))
        if rms_db <= -68.0:
            shape_db.append((0.0,) * 8)
            sib_ratio.append(0.0)
        else:
            b_fl = max(b_vals) - 45.0
            b_cl = [max(v, b_fl) for v in b_vals]
            mb = sum(b_cl) / len(b_cl)
            shape_db.append(tuple(round(v - mb, 3) for v in b_cl))
            tot_l = sum(b_lins) + 1e-12
            sib_ratio.append(round(min(1.0, max(0.0, (b_lins[6] + b_lins[7]) / tot_l)), 4))
    return levels_db, band_db, shape_db, sib_ratio


def _autocorr_f0_fallback(
    samples: list[float],
    sr: int,
    n_frames: int,
    frame_s: float,
    levels_db: list[float],
    *,
    fmin: float = 65.0,
    fmax: float = 900.0,
    voicing_threshold: float = 0.48,
) -> tuple[list[bool], list[float], list[float], list[float]]:
    """Deterministic normalized-autocorrelation F0 & harmonicity tracker when `swift-f0` is absent."""
    hop = max(1, round(sr * frame_s))
    win = max(hop * 2, round(sr * 0.04))  # 40ms analysis window
    half = win // 2
    lag_min = max(2, int(sr / fmax))
    lag_max = min(win - 4, int(sr / fmin))
    n_s = len(samples)

    voiced = [False] * n_frames
    hz_out = [0.0] * n_frames
    midi_out = [0.0] * n_frames
    conf_out = [0.0] * n_frames

    for f in range(n_frames):
        if f >= len(levels_db) or levels_db[f] <= -60.0:
            continue
        c = f * hop + hop // 2
        lo = max(0, c - half)
        hi = min(n_s, c + half)
        seg = samples[lo:hi]
        m = len(seg)
        if m <= lag_max + 2:
            continue
        mean_x = sum(seg) / m
        x = [v - mean_x for v in seg]
        e0 = sum(v * v for v in x)
        if e0 <= 1e-9:
            continue

        # Subsample every 2nd lag first, collecting local peaks after first zero/dip so fundamental
        # period T_0 is preferred over subharmonics (2*T_0, 3*T_0) that cause octave-halving errors.
        coarse_r: list[tuple[int, float]] = []
        seen_dip = False
        for lag in range(lag_min, min(lag_max + 1, m - 2), 2):
            num = 0.0
            e1 = 0.0
            e2 = 0.0
            limit = m - lag
            for i in range(0, limit, 2):
                xi = x[i]
                xl = x[i + lag]
                num += xi * xl
                e1 += xi * xi
                e2 += xl * xl
            denom = math.sqrt(e1 * e2) + 1e-12
            r = num / denom
            if r < 0.2:
                seen_dip = True
            if seen_dip:
                coarse_r.append((lag, r))

        if not coarse_r:
            continue
        global_max_r = max(rv for _lg, rv in coarse_r)
        best_lag = coarse_r[0][0]
        # Pick earliest local peak within 88% of global maximum correlation (Praat/YIN octave rule)
        found_first_peak = False
        for idx_c, (lg, rv) in enumerate(coarse_r):
            left_ok = idx_c == 0 or rv >= coarse_r[idx_c - 1][1]
            right_ok = idx_c == len(coarse_r) - 1 or rv >= coarse_r[idx_c + 1][1]
            if left_ok and right_ok and rv >= 0.88 * global_max_r:
                best_lag = lg
                found_first_peak = True
                break
        if not found_first_peak:
            best_lag = max(coarse_r, key=lambda item: item[1])[0]

        # Refine lag +-1 with full sample resolution and parabolic interpolation
        refined_r = -1.0
        refined_lag = float(best_lag)
        r_neighbors: dict[int, float] = {}
        for dl in (-2, -1, 0, 1, 2):
            lag = best_lag + dl
            if lag < lag_min or lag >= m - 2:
                continue
            limit = m - lag
            num = sum(x[i] * x[i + lag] for i in range(limit))
            e1 = sum(x[i] * x[i] for i in range(limit))
            e2 = sum(x[i + lag] * x[i + lag] for i in range(limit))
            r = num / (math.sqrt(e1 * e2) + 1e-12)
            r_neighbors[lag] = r
            if r > refined_r:
                refined_r = r
                refined_lag = float(lag)

        bl = int(refined_lag)
        if (bl - 1) in r_neighbors and (bl + 1) in r_neighbors:
            r_m1, r_0, r_p1 = r_neighbors[bl - 1], r_neighbors[bl], r_neighbors[bl + 1]
            denom_p = r_m1 - 2.0 * r_0 + r_p1
            if abs(denom_p) > 1e-9:
                delta = max(-0.5, min(0.5, 0.5 * (r_m1 - r_p1) / denom_p))
                refined_lag = bl + delta

        conf = max(0.0, min(1.0, refined_r))
        conf_out[f] = round(conf, 4)
        if conf >= voicing_threshold and refined_lag > 0.0:
            hz = sr / refined_lag
            voiced[f] = True
            hz_out[f] = round(hz, 3)
            midi_out[f] = round(hz_to_midi(hz), 4)

    return voiced, hz_out, midi_out, conf_out


def _compute_pitch_dynamics(
    f0_voiced: list[bool],
    f0_midi: list[float],
    frame_s: float,
) -> tuple[list[float], list[float], list[float]]:
    """Compute `(f0_vel_st_per_s, f0_acc_st_per_s2, note_step_st)` across continuous F0."""
    n = len(f0_midi)
    vel = [0.0] * n
    acc = [0.0] * n
    note_step = [0.0] * n
    if n == 0 or frame_s <= 0.0:
        return vel, acc, note_step

    for f in range(1, n - 1):
        if f0_voiced[f - 1] and f0_voiced[f + 1] and f0_midi[f - 1] > 0 and f0_midi[f + 1] > 0:
            vel[f] = round((f0_midi[f + 1] - f0_midi[f - 1]) / (2.0 * frame_s), 3)
        elif f0_voiced[f] and f0_voiced[f - 1]:
            vel[f] = round((f0_midi[f] - f0_midi[f - 1]) / frame_s, 3)
    for f in range(1, n - 1):
        if f0_voiced[f - 1] and f0_voiced[f] and f0_voiced[f + 1]:
            acc[f] = round((vel[f + 1] - vel[f - 1]) / (2.0 * frame_s), 2)

    # Multi-window median pitch step (60ms & 120ms) suppresses symmetric vibrato while spiking at note changes
    for f in range(n):
        best_st = 0.0
        for w in (3, 6):
            left = [f0_midi[k] for k in range(max(0, f - w), f) if f0_voiced[k] and f0_midi[k] > 0]
            right = [f0_midi[k] for k in range(f, min(n, f + w)) if f0_voiced[k] and f0_midi[k] > 0]
            if len(left) >= max(1, w // 2) and len(right) >= max(1, w // 2):
                left_s = sorted(left)
                right_s = sorted(right)
                med_l = left_s[len(left_s) // 2]
                med_r = right_s[len(right_s) // 2]
                best_st = max(best_st, abs(med_r - med_l))
        note_step[f] = round(best_st, 3)
    return vel, acc, note_step


def _compute_multiscale_changepoints(
    eff_db: list[float],
    sbr_weights: list[float],
    shape_db: list[tuple[float, ...]],
    f0_voiced: list[bool],
    f0_midi: list[float],
    f0_confidence: list[float],
    sibilant_ratio: list[float],
    note_step_st: list[float],
    breath_floor_db: float,
) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    """Compute `(harmonicity, articulatory_flux, melisma_score, word_changepoint_score, offset_release_score)`.

    Explicitly separates vocal-tract articulatory transitions (formant reconfiguration across
    `220..7900 Hz`, consonant constriction dips, periodic<->noisy transitions) from pure `F0`
    melismas where pitch jumps while vowel shape and voicing remain continuous.
    """
    n = len(eff_db)
    if n == 0:
        return [], [], [], [], []

    harmonicity = [
        round(max(0.0, min(1.0, f0_confidence[f] * (1.0 - 0.85 * sibilant_ratio[f]))), 4)
        for f in range(n)
    ]

    # Broad vocal-tract articulatory coordinates (excluding band 0 chest fundamental so pure F0
    # pitch steps do not masquerade as vowel changes, and grouping F1/F2 lightly to resist harmonic bin-hopping):
    # c0 = F1 open-vs-closed balance (band2 - band1)
    # c1 = F2 front-vs-back balance (band4 - band3)
    # c2 = F1+F2 vowel resonance vs upper spectrum ((band1+band2+band3+band4)/4 - (band5+band6)/2)
    # c3 = F3 singer resonance (band5)
    # c4 = High fricative / sibilant shelf ((band6 + band7) / 2)
    tract_coords: list[tuple[float, float, float, float, float]] = []
    for sh in shape_db:
        c0 = 0.55 * (sh[2] - sh[1])
        c1 = 0.65 * (sh[4] - sh[3])
        c2 = 0.50 * (0.25 * (sh[1] + sh[2] + sh[3] + sh[4]) - 0.5 * (sh[5] + sh[6]))
        c3 = 0.45 * sh[5]
        c4 = 0.65 * (0.5 * (sh[6] + sh[7]))
        tract_coords.append((c0, c1, c2, c3, c4))

    art_flux = [0.0] * n
    melisma = [0.0] * n
    word_cp = [0.0] * n
    release_sc = [0.0] * n

    scale_weights = {1: 0.15, 3: 0.35, 6: 0.30, 12: 0.20}

    for f in range(n):
        sw = sbr_weights[f] if f < len(sbr_weights) else 1.0
        acc_art = 0.0
        acc_dip = 0.0
        acc_harm = 0.0
        acc_on_step = 0.0
        acc_off_step = 0.0
        w_used = 0.0

        for k in MULTI_SCALE_FRAMES:
            if f - k < 0 or f + k > n:
                continue
            wk = scale_weights[k]
            l_lo, l_hi = f - k, f
            r_lo, r_hi = f, f + k

            mean_l_db = sum(eff_db[l_lo:l_hi]) / k
            mean_r_db = sum(eff_db[r_lo:r_hi]) / k
            acc_on_step += wk * max(0.0, mean_r_db - mean_l_db)
            acc_off_step += wk * max(0.0, mean_l_db - mean_r_db)

            # Continuous-voicing articulatory comparison requires both sides to carry audible signal
            if mean_l_db < breath_floor_db - 4.0 or mean_r_db < breath_floor_db - 4.0:
                continue

            w_used += wk
            dist_sq = 0.0
            for d_idx in range(5):
                ml = sum(tract_coords[t][d_idx] for t in range(l_lo, l_hi)) / k
                mr = sum(tract_coords[t][d_idx] for t in range(r_lo, r_hi)) / k
                diff = mr - ml
                dist_sq += diff * diff
            raw_dist_k = math.sqrt(dist_sq)

            # Brief consonant closure / constriction dip at the boundary between two sustained vowels
            center_min_db = min(eff_db[max(0, f - 1) : min(n, f + 2)])
            dip_db = max(0.0, min(mean_l_db, mean_r_db) - center_min_db)
            acc_dip += wk * dip_db

            mean_l_h = sum(harmonicity[l_lo:l_hi]) / k
            mean_r_h = sum(harmonicity[r_lo:r_hi]) / k
            center_min_h = min(harmonicity[max(0, f - 1) : min(n, f + 2)])
            harm_change = abs(mean_r_h - mean_l_h) + max(
                0.0, min(mean_l_h, mean_r_h) - center_min_h
            )
            sib_spike = max(
                0.0,
                max(sibilant_ratio[max(0, f - 1) : min(n, f + 2)])
                - min(
                    sum(sibilant_ratio[l_lo:l_hi]) / k,
                    sum(sibilant_ratio[r_lo:r_hi]) / k,
                ),
            )
            harm_k = harm_change + 1.4 * sib_spike
            acc_harm += wk * harm_k

            # Scale-matched melisma discount: at scale `k`, subtract only the harmonic-sampling shift
            # explained by scale `k`'s own voiced semitone difference when voicing is unbroken.
            vl_k = [f0_midi[t] for t in range(l_lo, l_hi) if f0_voiced[t] and f0_midi[t] > 0.0]
            vr_k = [f0_midi[t] for t in range(r_lo, r_hi) if f0_voiced[t] and f0_midi[t] > 0.0]
            if vl_k and vr_k and dip_db < 1.2 and harm_k < 0.10:
                p_step_k = abs((sum(vr_k) / len(vr_k)) - (sum(vl_k) / len(vl_k)))
                allow_k = min(4.5, 0.72 * p_step_k)
            else:
                allow_k = 0.0
            acc_art += wk * max(0.0, raw_dist_k - allow_k)

        norm_art = (acc_art / w_used) if w_used > 0 else 0.0
        norm_dip = (acc_dip / w_used) if w_used > 0 else 0.0
        norm_harm = (acc_harm / w_used) if w_used > 0 else 0.0
        art_flux[f] = round(norm_art, 4)

        p_step = note_step_st[f]
        eff_art = norm_art

        # Melisma score: high when pitch steps >= 0.75 semitones inside unbroken voiced vowel with low articulation change
        if (
            p_step >= 0.75
            and w_used >= 0.45
            and norm_dip < 1.5
            and norm_harm < 0.14
            and eff_art < 2.2
        ):
            mel = min(1.0, (p_step / 2.5) * max(0.0, 1.0 - eff_art / 2.4))
        else:
            mel = 0.0
        melisma[f] = round(mel, 4)

        # Combined continuous-voicing + onset change-point evidence (0..1+)
        # Requires genuine vocal-tract articulatory / constriction / onset attack evidence;
        # pitch step ONLY boosts an already-valid articulatory transition (melisma safeguard).
        tract_evidence = 0.22 * eff_art + 0.18 * min(8.0, norm_dip) + 1.35 * norm_harm
        onset_evidence = 0.11 * max(0.0, acc_on_step - 1.2)
        raw_cp = tract_evidence + onset_evidence
        if tract_evidence >= 0.55 and p_step >= 0.7:
            raw_cp *= 1.0 + 0.15 * min(2.0, p_step)
        if mel > 0.35 and onset_evidence < 0.25:
            raw_cp *= max(0.08, 1.0 - 0.90 * mel)

        engaged = 1.0 if eff_db[max(0, min(n - 1, f + 1))] >= breath_floor_db - 2.0 else 0.25
        word_cp[f] = round(sw * engaged * raw_cp, 4)
        release_sc[f] = round(
            0.14 * acc_off_step + 0.12 * eff_art + 0.45 * max(0.0, norm_harm),
            4,
        )

    return harmonicity, art_flux, melisma, word_cp, release_sc


def _compute_cross_stem_coherence(
    voc_band_db: list[tuple[float, ...]],
    inst_band_db: list[tuple[float, ...]] | None,
    voc_levels_db: list[float],
    sbr_weights: list[float] | None = None,
) -> list[float]:
    """Measure `0..1` cross-stem temporal-spectral co-modulation coherence (`vocals` vs `instrumental`).

    Removes each band's static `1/f` spectral tilt over a `+-160 ms` (`17`-frame) local window so
    correlation strictly measures **synchronous multi-band temporal & harmonic co-modulation**
    between stems, scaled by physical bleed plausibility (when `vocals` far exceeds `instrumental`
    in energy, conservation of energy rules out passive accompaniment leakage).
    """
    n = len(voc_band_db)
    if not inst_band_db or n == 0:
        return [0.0] * n
    m = min(n, len(inst_band_db))
    n_bands = len(voc_band_db[0]) if voc_band_db else 8
    out = [0.0] * n

    for f in range(m):
        if voc_levels_db[f] <= -65.0:
            continue
        lo = max(0, f - 8)
        hi = min(m, f + 9)
        win_len = hi - lo
        if win_len < 5:
            continue

        # Remove per-band local DC mean so static 1/f pink-noise tilt never inflates coherence
        num = 0.0
        dv = 0.0
        di = 0.0
        for b in range(n_bands):
            mv_b = sum(voc_band_db[t][b] for t in range(lo, hi)) / win_len
            mi_b = sum(inst_band_db[t][b] for t in range(lo, hi)) / win_len
            for t in range(lo, hi):
                cv = voc_band_db[t][b] - mv_b
                ci = inst_band_db[t][b] - mi_b
                num += cv * ci
                dv += cv * cv
                di += ci * ci
        if dv <= 1e-6 or di <= 1e-6:
            continue
        raw_corr = max(0.0, min(1.0, num / math.sqrt(dv * di)))
        # Conservation of energy: passive instrumental bleed cannot strongly exceed the instrumental stem itself
        sw = sbr_weights[f] if (sbr_weights is not None and f < len(sbr_weights)) else 0.5
        bleed_prior = 1.0 - 0.65 * max(0.0, (sw - 0.70) / 0.30) if sw > 0.70 else 1.0
        out[f] = round(max(0.0, min(1.0, raw_corr * bleed_prior)), 4)
    return out


def build_acoustic_profile_from_samples(
    vocal_samples: list[float],
    sr: int = 16000,
    *,
    frame_s: float = 0.02,
    inst_samples: list[float] | None = None,
    use_f0: bool = True,
    rel_db: float = 35.0,
    floor_db: float = -55.0,
    hangover_s: float = 0.08,
) -> TrackAcousticProfile:
    """Build a complete Phase 4.0 `TrackAcousticProfile` from in-memory 16 kHz mono samples."""
    hop = max(1, round(sr * frame_s))
    n_frames = max(1, math.ceil(len(vocal_samples) / hop)) if vocal_samples else 0
    duration = len(vocal_samples) / float(sr) if sr > 0 else 0.0

    levels_db, band_db, shape_db, sib_ratio = _extract_8band_spectrogram(
        vocal_samples, sr, n_frames, frame_s
    )

    inst_band_db: list[tuple[float, ...]] | None = None
    sbr_weights = [1.0] * n_frames
    if inst_samples:
        inst_levels_db, inst_band_db, _ish, _isib = _extract_8band_spectrogram(
            inst_samples, sr, n_frames, frame_s
        )
        sbr_weights = compute_soft_sbr_weights(levels_db, inst_levels_db)

    f0_source = "none"
    f0_voiced = [False] * n_frames
    f0_hz = [0.0] * n_frames
    f0_midi = [0.0] * n_frames
    f0_conf = [0.0] * n_frames
    if use_f0 and n_frames > 0:
        tracked = _swift_f0_track(vocal_samples, sr, n_frames, frame_s)
        if tracked is not None:
            f0_voiced, f0_hz, f0_midi, f0_conf = tracked
            f0_source = "swift_f0"
        else:
            f0_voiced, f0_hz, f0_midi, f0_conf = _autocorr_f0_fallback(
                vocal_samples, sr, n_frames, frame_s, levels_db
            )
            f0_source = "autocorr_fallback"

    hangover = max(0, round(hangover_s / frame_s))
    active = fuse_activity(
        levels_db,
        None,
        f0_voiced if f0_source != "none" else None,
        rel_db=rel_db,
        floor_db=floor_db,
        hangover=hangover,
    )
    eff_db = apply_sbr_confidence_db(levels_db, sbr_weights)
    onset_strength = compute_onset_strength(eff_db, floor_db=floor_db)
    loud_floor, breath_floor = vocal_floors(eff_db) if eff_db else (-26.0, -34.0)

    vel, acc, note_step = _compute_pitch_dynamics(f0_voiced, f0_midi, frame_s)
    harmonicity, art_flux, melisma, word_cp, release_sc = _compute_multiscale_changepoints(
        eff_db,
        sbr_weights,
        shape_db,
        f0_voiced,
        f0_midi,
        f0_conf,
        sib_ratio,
        note_step,
        breath_floor,
    )
    coherence = _compute_cross_stem_coherence(band_db, inst_band_db, levels_db, sbr_weights)

    return TrackAcousticProfile(
        frame_s=frame_s,
        duration=duration,
        levels_db=levels_db,
        eff_db=eff_db,
        sbr_weights=sbr_weights,
        active=active,
        onset_strength=onset_strength,
        f0_voiced=f0_voiced,
        f0_hz=f0_hz,
        f0_midi=f0_midi,
        f0_confidence=f0_conf,
        f0_source=f0_source,
        f0_vel_st_per_s=vel,
        f0_acc_st_per_s2=acc,
        note_step_st=note_step,
        band_db=band_db,
        shape_db=shape_db,
        harmonicity=harmonicity,
        sibilant_ratio=sib_ratio,
        articulatory_flux=art_flux,
        melisma_score=melisma,
        word_changepoint_score=word_cp,
        offset_release_score=release_sc,
        cross_stem_coherence=coherence,
        loud_floor_db=loud_floor,
        breath_floor_db=breath_floor,
    )


def compute_song_stem_sha256s(
    song_dir_root: Path,
    *,
    lead_wav_override: Path | None = None,
    backing_wav_override: Path | None = None,
) -> dict[str, str]:
    """Compute SHA-256 digests for all stem WAV files present under `song_dir_root / 'stems'`."""
    import hashlib

    stems_dir = song_dir_root / "stems"
    out: dict[str, str] = {}
    if not stems_dir.exists():
        return out
    candidates: list[tuple[str, Path]] = [
        ("vocals.wav", stems_dir / "vocals.wav"),
        ("instrumental.wav", stems_dir / "instrumental.wav"),
        ("karaoke.wav", stems_dir / "karaoke.wav"),
        (
            "lead.wav",
            lead_wav_override if lead_wav_override is not None else (stems_dir / "lead.wav"),
        ),
        (
            "backing.wav",
            backing_wav_override
            if backing_wav_override is not None
            else (stems_dir / "backing.wav"),
        ),
    ]
    for label, wav_p in candidates:
        if wav_p.exists() and wav_p.is_file():
            h = hashlib.sha256()
            with wav_p.open("rb") as fh:
                while chunk := fh.read(1024 * 1024):
                    h.update(chunk)
            key = label if wav_p.name == label else f"{label}({wav_p.name})"
            out[key] = h.hexdigest()
    return out


_CTC_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_CTC_ONNX_REPO = "Xenova/wav2vec2-base-960h"
_CTC_ONNX_SESSION_CACHE: tuple[object, dict[str, int]] | None = None


def _ctc_model_cache_dir() -> Path:
    import os

    env_d = os.environ.get("DEEPCUTS_CTC_MODEL_DIR")
    if env_d:
        return Path(env_d)
    return Path.home() / ".cache" / "deepcuts" / "ctc_onnx" / "wav2vec2_base_960h_fp16"


def _ctc_posterior_cache_dir() -> Path:
    import os

    env_d = os.environ.get("DEEPCUTS_CTC_CACHE_DIR")
    if env_d:
        return Path(env_d)
    return Path.home() / ".cache" / "deepcuts" / "ctc_posteriors_v1"


def _get_ctc_onnx_session_and_vocab(
    *, allow_download: bool = True
) -> tuple[object, dict[str, int]] | None:
    """Lazy singleton loader for the deterministic fp16 Wav2Vec2 character-CTC ONNX model."""
    global _CTC_ONNX_SESSION_CACHE
    if _CTC_ONNX_SESSION_CACHE is not None:
        return _CTC_ONNX_SESSION_CACHE

    try:
        import json
        import os

        import onnxruntime as ort
    except Exception:
        return None

    m_dir = _ctc_model_cache_dir()
    vocab_p = m_dir / "vocab.json"
    onnx_p = m_dir / "onnx_model_fp16.onnx"

    if not (vocab_p.exists() and onnx_p.exists()):
        if not allow_download:
            return None
        try:
            import httpx

            m_dir.mkdir(parents=True, exist_ok=True)
            files = [
                ("vocab.json", vocab_p),
                ("onnx/model_fp16.onnx", onnx_p),
            ]
            for remote_rel, dst_p in files:
                if dst_p.exists() and dst_p.stat().st_size > 0:
                    continue
                tmp_p = dst_p.with_suffix(f".tmp.{os.getpid()}")
                url = f"https://huggingface.co/{_CTC_ONNX_REPO}/resolve/main/{remote_rel}"
                with httpx.stream("GET", url, follow_redirects=True, timeout=90.0) as resp:
                    resp.raise_for_status()
                    with tmp_p.open("wb") as fh:
                        for chunk in resp.iter_bytes(262144):
                            fh.write(chunk)
                tmp_p.replace(dst_p)
        except Exception:
            return None

    try:
        vocab_raw = json.loads(vocab_p.read_text(encoding="utf-8"))
        vocab: dict[str, int] = {str(k): int(v) for k, v in vocab_raw.items()}
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        _CTC_ONNX_SESSION_CACHE = (sess, vocab)
        return _CTC_ONNX_SESSION_CACHE
    except Exception:
        return None


def extract_neural_ctc_char_log_posteriors(
    samples: list[float],
    sr: int,
    target_num_frames: int,
    *,
    allow_download: bool = True,
) -> dict[str, list[float]] | None:
    """Extract 20ms framewise character-level CTC log-posteriors (`'a'..'z'` + `'_'` blank).

    Uses the deterministic Wav2Vec2 character-CTC ONNX graph (`CPUExecutionProvider`) with
    content-addressed SHA-256 `.npz` disk caching (`float16`, bit-identical cold vs warm runs),
    falling back to `ctc_forced_aligner` (`MMS-300M`) if PyTorch is installed without ONNX.
    """
    if not samples or sr <= 0 or target_num_frames < 2:
        return None
    try:
        import hashlib
        import os

        import numpy as np
    except Exception:
        return None

    arr = np.asarray(samples, dtype=np.float32)
    if sr != 16000:
        n_16k = max(160, int(round(len(arr) * 16000.0 / sr)))
        old_idx = np.linspace(0.0, max(0.0, float(len(arr) - 1)), num=len(arr), dtype=np.float32)
        new_idx = np.linspace(0.0, max(0.0, float(len(arr) - 1)), num=n_16k, dtype=np.float32)
        arr = np.interp(new_idx, old_idx, arr).astype(np.float32)

    if len(arr) < 640:
        return None

    h = hashlib.sha256()
    h.update(b"ctc_char_post_v1_w2v2_fp16\0")
    h.update(str(len(arr)).encode("ascii") + b"\0")
    q_bytes = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()
    h.update(q_bytes)
    cache_key = h.hexdigest()[:28]

    c_dir = _ctc_posterior_cache_dir()
    cache_file = c_dir / f"{cache_key}.npz"
    mat_f16 = None

    if cache_file.exists():
        try:
            with np.load(cache_file) as npz:
                loaded = npz["logp_f16"]
                if loaded.ndim == 2 and loaded.shape[1] == 27 and loaded.shape[0] >= 1:
                    mat_f16 = loaded.astype(np.float16, copy=False)
        except Exception:
            mat_f16 = None

    if mat_f16 is None:
        loaded_ort = _get_ctc_onnx_session_and_vocab(allow_download=allow_download)
        if loaded_ort is not None:
            sess, vocab = loaded_ort
            in_name = sess.get_inputs()[0].name  # type: ignore[attr-defined]
            win = 30 * 16000
            pad = 16000
            n_s = len(arr)
            chunks = []
            pos = 0
            while pos < n_s:
                end = min(n_s, pos + win)
                lo = max(0, pos - pad)
                hi = min(n_s, end + pad)
                seg = arr[lo:hi]
                if len(seg) < 640:
                    seg = np.pad(seg, (0, 640 - len(seg)))
                seg_norm = (seg - float(seg.mean())) / (float(seg.std()) + 1e-7)
                logits = sess.run(None, {in_name: seg_norm[None, :]})[0][0].astype(np.float32)  # type: ignore[attr-defined]
                lse = np.logaddexp.reduce(logits, axis=-1, keepdims=True)
                lp = logits - lse
                trim_l = (pos - lo) // 320
                keep_n = max(1, int(round((end - pos) / 320.0)))
                sliced = lp[trim_l : trim_l + keep_n]
                if len(sliced) == 0:
                    sliced = lp[-1:]
                chunks.append(sliced)
                pos = end
            full_lp = np.concatenate(chunks, axis=0)
            cols_27 = [full_lp[:, vocab[ch.upper()]] for ch in _CTC_ALPHABET]
            blank_lp = np.logaddexp(full_lp[:, vocab["<pad>"]], full_lp[:, vocab["|"]])
            cols_27.append(blank_lp)
            mat_f16 = np.stack(cols_27, axis=1).astype(np.float16)
        else:
            # Optional PyTorch / MMS-300M fallback if ONNX session is unavailable
            try:
                import ctc_forced_aligner as cfa
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
                model, tokenizer = cfa.load_alignment_model(device, dtype=torch.float32)
                wav_t = torch.from_numpy(arr).to(dtype=model.dtype, device=model.device)
                emissions, _stride = cfa.generate_emissions(model, wav_t, batch_size=8)
                em_np = emissions.detach().float().cpu().numpy()
                lse = np.logaddexp.reduce(em_np, axis=-1, keepdims=True)
                lp = em_np - lse
                t_vocab = {str(k).lower(): int(v) for k, v in tokenizer.get_vocab().items()}
                cols_27 = [
                    lp[:, t_vocab[ch]]
                    if ch in t_vocab
                    else np.full(len(lp), -12.0, dtype=np.float32)
                    for ch in _CTC_ALPHABET
                ]
                b_id = int(t_vocab.get("<blank>", getattr(tokenizer, "pad_token_id", 0) or 0))
                u_id = t_vocab.get("|") or t_vocab.get("<unk>")
                b_col = lp[:, b_id]
                if u_id is not None and u_id != b_id:
                    b_col = np.logaddexp(b_col, lp[:, int(u_id)])
                cols_27.append(b_col)
                mat_f16 = np.stack(cols_27, axis=1).astype(np.float16)
            except Exception:
                return None

        try:
            c_dir.mkdir(parents=True, exist_ok=True)
            tmp_npz = c_dir / f"{cache_key}.tmp.{os.getpid()}.npz"
            np.savez_compressed(tmp_npz, logp_f16=mat_f16)
            Path(str(tmp_npz) if str(tmp_npz).endswith(".npz") else f"{tmp_npz}.npz").replace(
                cache_file
            )
        except Exception:
            pass

    t_cur = int(mat_f16.shape[0])
    if t_cur < target_num_frames:
        pad_rows = np.repeat(mat_f16[-1:, :], target_num_frames - t_cur, axis=0)
        aligned_f32 = np.concatenate([mat_f16, pad_rows], axis=0).astype(np.float32)
    else:
        aligned_f32 = mat_f16[:target_num_frames, :].astype(np.float32)

    out: dict[str, list[float]] = {
        ch: aligned_f32[:, idx].tolist() for idx, ch in enumerate(_CTC_ALPHABET)
    }
    out["_"] = aligned_f32[:, 26].tolist()
    return out


def extract_label_free_acoustic_profile(
    song_dir_root: Path,
    stem_name: str | None = None,
    *,
    frame_s: float = 0.02,
    use_f0: bool = True,
    use_ctc_posteriors: bool | None = None,
    lead_wav_override: Path | None = None,
    backing_wav_override: Path | None = None,
) -> TrackAcousticProfile | None:
    """Extract a full label-free Phase 4.0 `TrackAcousticProfile` from `song_dir_root / 'stems'`.

    Applies the same label-free pure-backing choir gating used by alignment (`vocals.wav` vs
    `lead.wav` / `backing.wav`) and pairs against `instrumental.wav` for soft SBR and cross-stem
    time-frequency coherence. Supports `lead_wav_override` / `backing_wav_override` for exact
    historical stem-revision replay. Never reads `alignment.json` or any ground-truth annotation.
    """
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.stages.align import _build_choir_gated_wav, find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    stems_dir = song_dir_root / "stems"
    vocals_wav = stems_dir / "vocals.wav"
    lead_wav = lead_wav_override if lead_wav_override is not None else (stems_dir / "lead.wav")
    back_wav = (
        backing_wav_override if backing_wav_override is not None else (stems_dir / "backing.wav")
    )
    inst_wav = stems_dir / "instrumental.wav"
    if not vocals_wav.exists():
        return None

    inst_samples: list[float] | None = None
    if inst_wav.exists():
        try:
            inst_samples, _ = _load_mono_16k(inst_wav)
        except Exception:
            inst_samples = None

    target_wav = vocals_wav
    if stem_name == "backing.wav" and back_wav.exists():
        target_wav = back_wav
    elif stem_name == "lead.wav" and lead_wav.exists():
        target_wav = lead_wav
    elif lead_wav.exists() and back_wav.exists():
        lf = extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        bf = extract_vocal_features(back_wav, use_vad=False, use_f0=False)
        if not _is_lead_globally_gutted(lf.levels_db, bf.levels_db):
            spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
            if spans:
                import tempfile

                with tempfile.TemporaryDirectory() as td:
                    gated = _build_choir_gated_wav(
                        vocals_wav, lead_wav, spans, Path(td) / "vocals_gated.wav"
                    )
                    voc_samples, sr = _load_mono_16k(gated)
                    prof = build_acoustic_profile_from_samples(
                        voc_samples,
                        sr,
                        frame_s=frame_s,
                        inst_samples=inst_samples,
                        use_f0=use_f0,
                    )
                    _maybe_attach_ctc_posteriors(
                        prof,
                        voc_samples,
                        sr,
                        stem_name=stem_name,
                        use_ctc_posteriors=use_ctc_posteriors,
                    )
                    return prof
            target_wav = lead_wav

    voc_samples, sr = _load_mono_16k(target_wav)
    prof = build_acoustic_profile_from_samples(
        voc_samples,
        sr,
        frame_s=frame_s,
        inst_samples=inst_samples,
        use_f0=use_f0,
    )
    _maybe_attach_ctc_posteriors(
        prof,
        voc_samples,
        sr,
        stem_name=stem_name,
        use_ctc_posteriors=use_ctc_posteriors,
    )
    return prof


def resolve_alignment_vocal_pcm_16k(
    song_dir_root: Path,
    stem_name: str | None = "vocals.wav",
    *,
    lead_wav_override: Path | None = None,
    backing_wav_override: Path | None = None,
) -> tuple[list[float], int, bytes, str, str]:
    """Resolve the exact 16 kHz mono PCM routed to `run_alignment` (`stages/align/__init__.py`).

    Eliminates the 5-track healthy-lead / zero-choir-span routing divergence (`route_kind='vocals'`
    when `choir_spans == []` and `stem_name != 'lead.wav'`, matching `run_alignment` 100%) and returns
    `(samples_16k, sample_rate, wav_16bit_bytes, pcm_16k_sha256, route_kind)` so multi-aligner arms
    cryptographically prove identical decoded PCM input.
    """
    import array
    import hashlib
    import io
    import tempfile
    import wave

    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.stages.align import _build_choir_gated_wav, find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    stems_dir = song_dir_root / "stems"
    vocals_wav = stems_dir / "vocals.wav"
    lead_wav = lead_wav_override if lead_wav_override is not None else (stems_dir / "lead.wav")
    back_wav = (
        backing_wav_override if backing_wav_override is not None else (stems_dir / "backing.wav")
    )

    route_kind = "vocals"
    samples: list[float]
    sr: int
    if stem_name == "backing.wav" and back_wav.exists():
        route_kind = "backing"
        samples, sr = _load_mono_16k(back_wav)
    elif stem_name == "lead.wav" and lead_wav.exists():
        route_kind = "explicit_stem:lead.wav"
        samples, sr = _load_mono_16k(lead_wav)
    elif vocals_wav.exists() and lead_wav.exists() and back_wav.exists():
        lf = extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        bf = extract_vocal_features(back_wav, use_vad=False, use_f0=False)
        choir_spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
        if choir_spans:
            route_kind = "choir_gated"
            with tempfile.TemporaryDirectory() as td:
                gated = _build_choir_gated_wav(
                    vocals_wav, lead_wav, choir_spans, Path(td) / "vocals_choir_gated.wav"
                )
                samples, sr = _load_mono_16k(gated)
        else:
            # Match `stages/align/__init__.py` (`run_alignment`): keep `vocals.wav` when `choir_spans` is empty!
            is_gutted = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
            route_kind = "vocals_gutted_lead" if is_gutted else "vocals_no_choir_spans"
            samples, sr = _load_mono_16k(vocals_wav)
    else:
        samples, sr = _load_mono_16k(vocals_wav)

    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples),
    )
    pcm_bytes = pcm.tobytes()
    pcm_sha = hashlib.sha256(pcm_bytes).hexdigest()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    return (samples, sr, buf.getvalue(), pcm_sha, route_kind)


def _maybe_attach_ctc_posteriors(
    prof: TrackAcousticProfile,
    voc_samples: list[float],
    sr: int,
    *,
    stem_name: str | None,
    use_ctc_posteriors: bool | None,
) -> None:
    import os

    if use_ctc_posteriors is False:
        return
    if use_ctc_posteriors is None and stem_name == "backing.wav":
        return
    in_pytest = "PYTEST_CURRENT_TEST" in os.environ
    if use_ctc_posteriors is None and in_pytest:
        # Keep synthetic CI tests hermetic & offline unless explicitly requested (`use_ctc_posteriors=True`)
        return
    allow_dl = True if use_ctc_posteriors is True else (not in_pytest)
    prof.ctc_char_log_posteriors = extract_neural_ctc_char_log_posteriors(
        voc_samples,
        sr,
        prof.num_frames,
        allow_download=allow_dl,
    )


def _distribution_uncertainty(
    scores: list[float],
    placed_idx: int,
    lo_frame: int,
    frame_s: float,
    *,
    temp: float = 1.0,
) -> BoundaryUncertainty:
    """Convert raw boundary log-scores over `[lo_frame .. lo_frame + len(scores) - 1]` into calibrated uncertainty."""
    m = len(scores)
    placed_rel = max(0, min(m - 1, placed_idx - lo_frame))
    boundary_s = round(placed_idx * frame_s, 3)
    if m <= 1:
        return BoundaryUncertainty(
            boundary_s=boundary_s,
            prob_mass_100ms=1.0,
            boundary_entropy=0.0,
            top2_margin=1.0,
            best_alt_s=boundary_s,
            best_alt_gain=0.0,
        )

    inv_t = 1.0 / max(1e-3, temp)
    scaled = [s * inv_t for s in scores]
    mx = max(scaled)
    exps = [math.exp(max(-50.0, v - mx)) for v in scaled]
    z = sum(exps) + 1e-12
    probs = [v / z for v in exps]

    rad = max(1, int(round(0.10 / frame_s)))  # +-100ms window
    mass_100 = sum(probs[max(0, placed_rel - rad) : min(m, placed_rel + rad + 1)])

    ent = -sum(p * math.log(p + 1e-12) for p in probs) / math.log(m)

    # Local maxima separated by >= 2 frames for top-2 peak margin
    peaks: list[tuple[float, int]] = []
    for i in range(m):
        left_ok = i == 0 or probs[i] >= probs[i - 1]
        right_ok = i == m - 1 or probs[i] > probs[i + 1]
        if left_ok and right_ok:
            peaks.append((probs[i], i))
    if not peaks:
        peaks = [(probs[placed_rel], placed_rel)]
    peaks.sort(reverse=True)
    p1, idx1 = peaks[0]
    p2 = 0.0
    for pk, idxk in peaks[1:]:
        if abs(idxk - idx1) >= 2:
            p2 = pk
            break
    margin = max(0.0, min(1.0, p1 - p2))

    best_abs_f = lo_frame + idx1
    gain = max(0.0, scores[idx1] - scores[placed_rel])
    return BoundaryUncertainty(
        boundary_s=boundary_s,
        prob_mass_100ms=round(min(1.0, max(0.0, mass_100)), 4),
        boundary_entropy=round(min(1.0, max(0.0, ent)), 4),
        top2_margin=round(margin, 4),
        best_alt_s=round(best_abs_f * frame_s, 3),
        best_alt_gain=round(gain, 4),
    )


def compute_ctc_frame_boundary_uncertainty(
    log_probs: list[list[float]],
    boundary_frame: int,
    *,
    blank_id: int = 0,
    search_radius_frames: int = 15,
    frame_s: float = 0.02,
) -> BoundaryUncertainty:
    """Compute phonetic boundary uncertainty directly from `[T, V]` CTC frame log-posteriors.

    Measures frame-to-frame phonetic posterior flux `(1 - P(blank)) * ||P_t - P_{t-1}||_1` around
    `boundary_frame`, returning `prob_mass_100ms`, normalized `boundary_entropy`, and `top2_margin`.
    """
    T = len(log_probs)
    if T <= 1:
        return BoundaryUncertainty(round(boundary_frame * frame_s, 3), 1.0, 0.0, 1.0, 0.0, 0.0)

    lo = max(1, boundary_frame - search_radius_frames)
    hi = min(T - 1, boundary_frame + search_radius_frames)
    if hi < lo:
        lo = hi = max(0, min(T - 1, boundary_frame))

    # Convert needed slice `[lo-1 .. hi]` into probabilities
    probs_slice: dict[int, list[float]] = {}
    for t in range(max(0, lo - 1), hi + 1):
        row = log_probs[t]
        mx = max(row)
        ex = [math.exp(max(-50.0, v - mx)) for v in row]
        z = sum(ex) + 1e-12
        probs_slice[t] = [v / z for v in ex]

    scores: list[float] = []
    for t in range(lo, hi + 1):
        pt = probs_slice[t]
        pp = probs_slice[max(0, t - 1)]
        non_blank = 1.0 - (pt[blank_id] if 0 <= blank_id < len(pt) else 0.0)
        # L1 phonetic identity change across non-blank tokens + fresh token attack from blank
        l1_nonblank = sum(abs(pt[v] - pp[v]) for v in range(len(pt)) if v != blank_id)
        scores.append(2.5 * non_blank + 1.8 * l1_nonblank)

    return _distribution_uncertainty(scores, boundary_frame, lo, frame_s, temp=0.65)


def compute_acoustic_boundary_uncertainty(
    profile: TrackAcousticProfile,
    boundary_s: float,
    search_lo_s: float,
    search_hi_s: float,
) -> BoundaryUncertainty:
    """Compute calibrated multi-scale acoustic boundary uncertainty across `[search_lo_s, search_hi_s]`."""
    n = profile.num_frames
    if n <= 1 or profile.frame_s <= 0.0:
        return BoundaryUncertainty(round(boundary_s, 3), 1.0, 0.0, 1.0, round(boundary_s, 3), 0.0)

    bf = profile.frame_at(boundary_s)
    lo = max(0, min(n - 1, int(math.floor(search_lo_s / profile.frame_s))))
    hi = max(lo, min(n - 1, int(math.ceil(search_hi_s / profile.frame_s))))
    bf = max(lo, min(hi, bf))

    scores = [
        1.6 * profile.word_changepoint_score[f]
        + 1.4 * profile.onset_strength[f] * profile.sbr_weights[f]
        - 0.45 * profile.cross_stem_coherence[f]
        for f in range(lo, hi + 1)
    ]
    return _distribution_uncertainty(scores, bf, lo, profile.frame_s, temp=0.45)


def estimate_adaptive_syllable_duration_s(lines: list[Line]) -> float:
    """Estimate a song's characteristic sung syllable duration `tau_syl_s` (`[0.14, 0.55]s`) from
    confidently aligned lexical phrases, powering the adaptive `3x` continuous-voicing trigger.
    """
    per_syl: list[float] = []
    for ln in lines:
        timed = [
            w
            for w in ln.words
            if w.start is not None
            and w.end is not None
            and not is_nonlexical_word(w.text)
            and (w.provenance != "interpolated")
        ]
        if len(timed) < 2:
            continue
        for w in timed:
            dur = float(w.end) - float(w.start)  # type: ignore[arg-type]
            if 0.06 <= dur <= 1.60:
                ns = max(1, _est_word_syllables(w.text))
                per_syl.append(dur / ns)
    if not per_syl:
        return 0.25
    per_syl.sort()
    med = per_syl[len(per_syl) // 2]
    return round(max(0.14, min(0.55, med)), 4)


def adaptive_word_trigger_threshold_s(
    word_text: str,
    tau_syl_s: float,
    *,
    multiplier: float = 3.0,
    fixed_cap_s: float = 1.20,
    min_floor_s: float = 0.54,
) -> float:
    """Return the adaptive duration threshold (`min(1.20s, max(0.54s, 3x * tau_syl_s * syllables))`)
    above which a sustained word is inspected for missed internal continuous-voicing word transitions.
    """
    n_syl = max(1, _est_word_syllables(word_text))
    return round(min(fixed_cap_s, max(min_floor_s, multiplier * tau_syl_s * n_syl)), 4)
