"""Phase 12.2–12.7 — Independent-Family Hybrid Singing Consensus & Singing-Native Boundary Physics.

Composes three complementary singing-trained aligners without any label-fitted parameters
or song-specific rules:

1. **Primary Family (`echora-kara-700m-muq` full mix + `echora-kara-300m` clean vocals stem):**
   Frame-supervised blank-free paced Viterbi singing aligners (`v3-sung` vocal phonetics + MuQ
   musical-context fusion on full-mix 700M, decorrelated against clean-stem `vocals.wav` 300M).
2. **Independent Second Family (`w2v-bert-2.0-music-lyrics-ctc`, MIT):** 600M Conformer music-CTC
   acoustic model on the full mix, decoded via fast pure-NumPy corridor-guided CTC Viterbi guided
   by `-24 dB` reverb-gated separated-vocal `SwiftF0` voicing (`~30-60 ms/song`, zero PyTorch in
   `deepcuts` core).
3. **Strict Vowel-Only `SwiftF0` Vocable Collapse Guard:** Gain-invariant (`±12 dB`) and
   editorial-invariant (`0.000000s`) 1D dynamic-programming redistributor that fires strictly when
   `>= 3` contiguous consonant-free vowel vocables (`ah/aw/oh/uh/um/mm/hm/oo/ee`) are crushed into
   `<= 25%` of `>= 2.5s` of active voiced singing (`median duration <= 0.18s`).

Key First-Principles Mechanisms:
- **Label-Free Song-Level CTC Peak-Lag Self-Calibration:** Pure CTC encoders emit character spikes
  systematically `+25..120 ms` after frame-supervised acoustic onsets. Estimating independent
  song-wide median start and end offsets across closely agreeing anchors (`±0.15s` cap) removes
  CTC peak lag with zero ground-truth labels.
- **Disagreeing-Boundary `(S, E)` 2-of-3 Pocket Arbitration (Phase 12.7):** On contiguous
  `>= 0.45s` `700m` vs `300m` disagreement pockets, scores `300m` vs `700m` against independently
  `(S, E)`-debiased `w2v-bert` strictly on the disagreeing start/end boundaries (eliminating
  bridge-word dilution and start-only blindness), switching to `300m` when `med_3w <= 0.65s`,
  `med_7w >= 0.50s`, and margin `>= 0.20s`.
- **Closed-Dead-Zone Clean-Stem-Adaptive Micro-Consensus (`0.40s` starts / `0.45s` ends):**
  Combines `0.50` Echora-Kara family (`0.25/0.25` when `300m` runs on clean `vocals.wav`, else
  `0.35/0.15`) + `0.50` debiased `w2v-bert` on starts, and `0.60` Echora + `0.40` end-debiased
  `w2v-bert` on ends.
- **Singing-Native Held-Note Release Extender:** Extends premature vowel/sonorant cutoffs across
  wide `>= 0.50s` gaps using clean-stem voicing + `w2v-bert` CTC blank confirmation.

Permanent Guardrails (`AGENTS.md` §4):
- Zero mutation of prior SHA-locked modules (`phase101`–`phase113`, `singing_ctc_trellis.py`).
- Strict `0.000000s` editorial/punctuation/parenthesis/role/route/singer invariance.
- Strict `±12 dB` gain invariance across all acoustic energy gates.
- Explicit-lane separation (`Word.acoustic_lane == 1` never feeds monotonic single-stream CTC).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from deepcuts.errors import DeepcutsError
from deepcuts.models import Line
from deepcuts.phase12_singing_aligner import sanitize_phase12_word_for_phonetics

ConsensusMode = Literal["off", "auto", "two_model", "three_model"]

_ALPHA = "abcdefghijklmnopqrstuvwxyz"
# Unified 29-column ordering for w2v-bert CTC log-posteriors:
# 0..25='a'..'z', 26="'", 27='|' (word separator), 28='_' (CTC blank)
_CHAR_TO_COL: dict[str, int] = {c: i for i, c in enumerate(_ALPHA)}
_CHAR_TO_COL["'"] = 26
_CHAR_TO_COL["|"] = 27
_SEP_COL = 27
_BLANK_COL = 28

# Strictly consonant-free vowel/hum vocables (excludes words with lexical consonants like "mah"/"la")
_STRICT_VOWEL_VOCABLE_UNIT = r"(?:a+h+|a+w+|o+h+|u+h+|u+m+|m{2,}h*m*|m+h+m+|h+m+|o{2,}|e{2,})"
_STRICT_VOWEL_VOCABLE_RE = re.compile(
    rf"^{_STRICT_VOWEL_VOCABLE_UNIT}(?:[-']{_STRICT_VOWEL_VOCABLE_UNIT})*$"
)


@dataclass(frozen=True)
class W2vBertPosteriorBundle:
    """Compact 50 Hz (20 ms) full-mix singing CTC posteriors + music-VAD / voicing heads."""

    lp29: np.ndarray  # shape [T, 29], float32 log-probabilities
    frame_s: float
    vad_prob: np.ndarray | None = None  # shape [T], float32 in [0, 1]
    f0_voiced: np.ndarray | None = None  # shape [T], float32 in [0, 1]


W2vBertPosteriorRunner = Callable[[str], W2vBertPosteriorBundle]


@dataclass(frozen=True)
class Phase122ConsensusConfig:
    """Zero-training, label-free parameters for Phase 12.2 multi-singing-model consensus."""

    disagree_thr_s: float = 0.45
    max_bridge_words: int = 2
    # 2-of-3 independent singing consensus scored strictly on disagreeing (S, E) boundaries
    # (|700m - 300m| >= disagree_thr_s) using SE-debiased w2v-bert (Phase 12.7)
    c2of3_min_73_s: float = 0.45
    c2of3_max_3w_s: float = 0.65
    c2of3_min_7w_s: float = 0.50
    c2of3_min_margin_s: float = 0.20
    # Label-free song-level CTC peak-lag self-calibration
    ctc_lag_max_abs_s: float = 0.15
    ctc_lag_min_pairs: int = 15
    ctc_lag_agree_73_s: float = 0.15
    ctc_lag_agree_7w_s: float = 0.35
    # Independent-family micro-consensus weights & closed-dead-zone agreement windows (Phase 12.6):
    # Full-mix fallback keeps 700m > 300m (0.35/0.15, 0.65/0.35); clean-stem 300m uses equal 50/50
    # within the Echora family (0.25/0.25 starts, 0.50/0.50 two-model/end-base).
    micro_start_agree_s: float = 0.40
    micro_end_agree_s: float = 0.45
    w_start_700: float = 0.35
    w_start_300: float = 0.15
    w_start_700_clean_sec: float = 0.25
    w_start_300_clean_sec: float = 0.25
    w_start_wb: float = 0.50
    w_two_model_700: float = 0.65
    w_two_model_300: float = 0.35
    w_two_model_700_clean_sec: float = 0.50
    w_two_model_300_clean_sec: float = 0.50
    # Corridor CTC decoding parameters for w2v-bert
    corridor_pad_s: float = 3.0
    corridor_soft_slope_per_s: float = 1.2
    corridor_hard_pad_s: float = 10.0
    # Strict vowel-only SwiftF0 vocable collapse guard
    enable_vocable_guard: bool = True
    vocable_min_run_len: int = 3
    vocable_min_active_s: float = 2.5
    vocable_max_coverage_ratio: float = 0.25
    vocable_max_med_dur_s: float = 0.18
    # Phase 12.3/12.5: Clean-stem w2v-bert release (with -24 dB f0_voiced reverb gate)
    use_clean_stem_w2vbert_release: bool = True
    clean_stem_f0_gate_db: float = -24.0
    enable_independent_end_lag: bool = True
    ctc_end_lag_agree_73_s: float = 0.20
    ctc_end_lag_agree_7w_s: float = 0.45
    enable_clean_stem_end_consensus: bool = True
    w_end_wb: float = 0.40
    micro_end_wb_agree_s: float = 0.45
    enable_word_2of3_start_arb: bool = True
    word_2of3_pair_agree_s: float = 0.16
    word_2of3_outlier_min_s: float = 0.24
    enable_clean_stem_tail_trim: bool = True
    tail_trim_db_thr: float = -24.0
    tail_trim_min_dead_s: float = 0.24
    tail_trim_keep_pad_s: float = 0.06
    tail_trim_min_trim_s: float = 0.14
    tail_trim_min_body_vo: float = 0.35
    tail_trim_min_body_p50_db: float = -20.0
    tail_trim_roformer_gate_floor_db: float = -55.0
    # Phase 12.4: Outer-anchor guarded floor-crush interior seam rescue via clean-stem w2v-bert
    enable_crush_seam_rescue: bool = True
    crush_seam_max_dur_s: float = 0.16
    crush_seam_min_wb_dur_s: float = 0.32
    crush_seam_min_shift_s: float = 0.25
    crush_seam_max_outer_73_s: float = 1.0
    # Phase 12.6: Phoneme-, loudness-, and w2v-bert-CTC-blank-guarded singing held-note release physics
    enable_singing_held_note_extender: bool = True
    sing_hold_min_ext_s: float = 0.40
    sing_hold_max_ext_s: float = 3.50
    sing_hold_db_thr: float = -18.0
    sing_hold_min_p50_db: float = -12.0
    sing_hold_min_voiced_frac: float = 0.70
    sing_hold_max_dip_s: float = 0.14
    sing_hold_max_wb_nb: float = 0.10
    sing_hold_burst_wb_nb: float = 0.45
    sing_hold_min_gap_s: float = 0.50
    min_word_span_s: float = 0.04


@dataclass(frozen=True)
class Phase122ConsensusStats:
    """Diagnostic telemetry emitted by Phase 12.2–12.7 consensus and boundary physics."""

    gap_swaps: int = 0
    c2of3_swaps: int = 0
    micro_edits: int = 0
    vocable_edits: int = 0
    ctc_lag_ms: float = 0.0
    ctc_end_lag_ms: float = 0.0
    start_outlier_edits: int = 0
    end_consensus_edits: int = 0
    tail_trim_edits: int = 0
    crush_seam_edits: int = 0
    sing_hold_edits: int = 0


def is_phase122_strict_vowel_vocable(text: str) -> bool:
    """Return True iff `text` is a consonant-free vowel/hum vocable (editorial-invariant)."""
    clean = sanitize_phase12_word_for_phonetics(text).lower()
    if not clean or len(clean) <= 1:
        return False
    return bool(_STRICT_VOWEL_VOCABLE_RE.match(clean))


def estimate_phase122_vocable_syllables(text: str) -> int:
    """Estimate syllable weight for a sanitized vocable token (editorial-invariant)."""
    clean = sanitize_phase12_word_for_phonetics(text).lower()
    parts = [p for p in re.split(r"[-']+", clean) if p]
    syls = 0
    for p in parts:
        groups = re.findall(r"[aeiouy]+|[mh]+", p)
        syls += max(1, len(groups))
    return max(1, syls)


def _norm_word_for_ctc(text: str) -> str:
    clean = sanitize_phase12_word_for_phonetics(text).lower()
    return re.sub(r"[^a-z']", "", clean)


def decode_w2vbert_corridor_spans(
    lp29: np.ndarray,
    frame_s: float,
    words: Sequence[str],
    corridors_s: Sequence[tuple[float, float]] | None = None,
    *,
    use_sep_filler: bool = True,
    soft_slope_per_s: float = 1.2,
    hard_pad_s: float = 10.0,
    vad_prob: np.ndarray | None = None,
    f0_voiced: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Pure-NumPy corridor-guided CTC Viterbi decoder with music-VAD/F0 release extension.

    Editorial-invariant (`sanitize_phase12_word_for_phonetics` before char lookup) and runs in
    `~20-60 ms` per full song on CPU with zero PyTorch dependency.
    """
    n_words = len(words)
    if n_words == 0 or lp29.ndim != 2 or lp29.shape[0] == 0 or lp29.shape[1] < 29:
        return [(float("nan"), float("nan"))] * n_words

    lp_f32 = np.asarray(lp29, dtype=np.float32)
    n_f = int(lp_f32.shape[0])
    fs = max(1e-4, float(frame_s))

    tokens: list[int] = []
    tok_word: list[int] = []
    word_tok_ranges: list[tuple[int, int]] = []
    if use_sep_filler:
        tokens.append(_SEP_COL)
        tok_word.append(-1)
    for wi, raw_w in enumerate(words):
        nw = _norm_word_for_ctc(raw_w)
        chars = [_CHAR_TO_COL[c] for c in nw if c in _CHAR_TO_COL]
        if not chars:
            chars = [_CHAR_TO_COL[c] for c in re.sub(r"[^a-z]", "", nw) if c in _CHAR_TO_COL]
        c0 = len(tokens)
        for cid in chars:
            tokens.append(cid)
            tok_word.append(wi)
        c1 = len(tokens)
        word_tok_ranges.append((c0, c1))
        if use_sep_filler:
            tokens.append(_SEP_COL)
            tok_word.append(-1)

    if not tokens:
        return [(float("nan"), float("nan"))] * n_words

    n_tok = len(tokens)
    n_states = 2 * n_tok + 1
    state_col = np.full(n_states, _BLANK_COL, dtype=np.int32)
    state_col[1::2] = np.asarray(tokens, dtype=np.int32)
    state_word = np.full(n_states, -1, dtype=np.int32)
    state_word[1::2] = np.asarray(tok_word, dtype=np.int32)

    can_skip = np.zeros(n_states, dtype=bool)
    for s in range(3, n_states, 2):
        if state_col[s] != state_col[s - 2]:
            can_skip[s] = True

    has_corr = corridors_s is not None and len(corridors_s) == n_words
    c_lo_f = np.zeros(n_states, dtype=np.float32)
    c_hi_f = np.full(n_states, float(n_f - 1), dtype=np.float32)
    h_lo_f = np.zeros(n_states, dtype=np.float32)
    h_hi_f = np.full(n_states, float(n_f - 1), dtype=np.float32)

    if has_corr and corridors_s is not None:
        for s in range(1, n_states, 2):
            wi = int(state_word[s])
            if wi >= 0:
                lo_s, hi_s = corridors_s[wi]
                c_lo_f[s] = max(0.0, float(lo_s) / fs)
                c_hi_f[s] = min(float(n_f - 1), float(hi_s) / fs)

        prev_hi_arr = np.zeros(n_states, dtype=np.float32)
        next_lo_arr = np.full(n_states, float(n_f - 1), dtype=np.float32)
        cur_lo = 0.0
        for s in range(n_states):
            if state_word[s] >= 0:
                cur_lo = float(c_lo_f[s])
            prev_hi_arr[s] = cur_lo
        cur_hi = float(n_f - 1)
        for s in range(n_states - 1, -1, -1):
            if state_word[s] >= 0:
                cur_hi = float(c_hi_f[s])
            next_lo_arr[s] = cur_hi
        for s in range(n_states):
            if state_word[s] < 0:
                c_lo_f[s] = min(prev_hi_arr[s], next_lo_arr[s])
                c_hi_f[s] = max(prev_hi_arr[s], next_lo_arr[s])

        c_lo_f = np.maximum.accumulate(c_lo_f)
        c_hi_f = np.minimum.accumulate(c_hi_f[::-1])[::-1]
        c_hi_f = np.maximum(c_hi_f, c_lo_f + 2.0)

        hard_pad_f = float(hard_pad_s) / fs
        h_lo_f = np.maximum(0.0, c_lo_f - hard_pad_f)
        h_hi_f = np.minimum(float(n_f - 1), c_hi_f + hard_pad_f)
        h_lo_f[0] = 0.0
        if n_states > 1:
            h_lo_f[1] = 0.0
        h_hi_f[n_states - 1] = float(n_f - 1)
        if n_states > 1:
            h_hi_f[n_states - 2] = float(n_f - 1)

        h_lo_f = np.maximum.accumulate(h_lo_f)
        h_hi_f = np.minimum.accumulate(h_hi_f[::-1])[::-1]
        h_hi_f = np.maximum(h_hi_f, h_lo_f + 4.0)
        for s in range(1, n_states):
            if h_lo_f[s] > h_hi_f[s - 1]:
                h_hi_f[s - 1] = h_lo_f[s] + 2.0
        h_hi_f = np.maximum.accumulate(h_hi_f)

    neg_inf = np.float32(-1e30)
    dp_prev = np.full(n_states, neg_inf, dtype=np.float32)
    bt = np.zeros((n_f, n_states), dtype=np.uint8)

    lp0 = lp_f32[0]
    dp_prev[0] = lp0[state_col[0]]
    if n_states > 1:
        dp_prev[1] = lp0[state_col[1]]

    slope_per_f = np.float32(float(soft_slope_per_s) * fs)
    is_word_state = state_word >= 0
    skip_idx_all = np.where(can_skip)[0]

    for t in range(1, n_f):
        if has_corr:
            a0 = int(np.searchsorted(h_hi_f, float(t), side="left"))
            a1 = int(np.searchsorted(h_lo_f, float(t), side="right"))
            if a1 <= a0:
                dp_prev.fill(neg_inf)
                continue
            sc_sl = state_col[a0:a1]
            emit = lp_f32[t, sc_sl].astype(np.float32, copy=True)
            d_lo = np.maximum(0.0, c_lo_f[a0:a1] - float(t))
            d_hi = np.maximum(0.0, float(t) - c_hi_f[a0:a1])
            pen = np.where(is_word_state[a0:a1], slope_per_f * (d_lo + d_hi), 0.0).astype(
                np.float32
            )
            emit -= pen

            best = dp_prev[a0:a1].copy()
            choice = np.zeros(a1 - a0, dtype=np.uint8)

            off1 = 1 if a0 == 0 else 0
            if a1 - (a0 + off1) > 0:
                from_1 = dp_prev[a0 + off1 - 1 : a1 - 1]
                better_1 = from_1 > best[off1:]
                best[off1:] = np.where(better_1, from_1, best[off1:])
                choice[off1:] = np.where(better_1, 1, choice[off1:])

            k0 = int(np.searchsorted(skip_idx_all, a0, side="left"))
            k1 = int(np.searchsorted(skip_idx_all, a1, side="left"))
            if k1 > k0:
                sk = skip_idx_all[k0:k1]
                rel = sk - a0
                from_2 = dp_prev[sk - 2]
                better_2 = from_2 > best[rel]
                best[rel] = np.where(better_2, from_2, best[rel])
                choice[rel] = np.where(better_2, 2, choice[rel])

            dp_curr = np.full(n_states, neg_inf, dtype=np.float32)
            dp_curr[a0:a1] = np.where(best <= neg_inf * 0.5, neg_inf, best + emit)
            bt[t, a0:a1] = choice
            dp_prev = dp_curr
        else:
            emit = lp_f32[t, state_col].astype(np.float32, copy=False)
            best = dp_prev.copy()
            choice = np.zeros(n_states, dtype=np.uint8)
            from_1 = dp_prev[:-1]
            better_1 = from_1 > best[1:]
            best[1:] = np.where(better_1, from_1, best[1:])
            choice[1:] = np.where(better_1, 1, choice[1:])
            if len(skip_idx_all) > 0:
                from_2 = dp_prev[skip_idx_all - 2]
                better_2 = from_2 > best[skip_idx_all]
                best[skip_idx_all] = np.where(better_2, from_2, best[skip_idx_all])
                choice[skip_idx_all] = np.where(better_2, 2, choice[skip_idx_all])
            dp_prev = np.where(best <= neg_inf * 0.5, neg_inf, best + emit)
            bt[t] = choice

    end_s = n_states - 1 if dp_prev[n_states - 1] >= dp_prev[n_states - 2] else n_states - 2
    if dp_prev[end_s] <= neg_inf * 0.5:
        if has_corr:
            return decode_w2vbert_corridor_spans(
                lp_f32,
                fs,
                words,
                corridors_s=None,
                use_sep_filler=use_sep_filler,
                soft_slope_per_s=0.0,
                vad_prob=vad_prob,
                f0_voiced=f0_voiced,
            )
        return [(float("nan"), float("nan"))] * n_words

    path = np.empty(n_f, dtype=np.int32)
    cur = end_s
    for t in range(n_f - 1, -1, -1):
        path[t] = cur
        cur -= int(bt[t, cur])

    raw_out: list[tuple[float, float]] = []
    for c0, c1 in word_tok_ranges:
        if c1 <= c0:
            raw_out.append((float("nan"), float("nan")))
            continue
        s_lo = 2 * c0 + 1
        s_hi = 2 * (c1 - 1) + 1
        frames = np.where((path >= s_lo) & (path <= s_hi))[0]
        if len(frames) == 0:
            raw_out.append((float("nan"), float("nan")))
        else:
            ws = max(0.0, float(frames[0]) * fs)
            we = max(ws + 0.04, float(frames[-1] + 1) * fs)
            raw_out.append((round(ws, 4), round(we, 4)))

    if vad_prob is None or len(vad_prob) == 0:
        return raw_out

    vp = np.asarray(vad_prob, dtype=np.float32)
    q10, q90 = float(np.percentile(vp, 10)), float(np.percentile(vp, 90))
    scaled_vad = np.clip((vp - q10) / max(1e-6, q90 - q10), 0.0, 1.0)
    if f0_voiced is not None and len(f0_voiced) == len(scaled_vad):
        activity = np.maximum(scaled_vad, 0.85 * np.asarray(f0_voiced, dtype=np.float32))
    else:
        activity = scaled_vad

    vad_out: list[tuple[float, float]] = []
    n_act = len(activity)
    for wi, (s_t, e_t) in enumerate(raw_out):
        if not (math.isfinite(s_t) and math.isfinite(e_t)):
            vad_out.append((s_t, e_t))
            continue
        next_s = (
            raw_out[wi + 1][0]
            if wi + 1 < n_words and math.isfinite(raw_out[wi + 1][0])
            else (n_f * fs)
        )
        max_f = min(n_act, int(round(next_s / fs)))
        cur_f = min(max_f, int(round(e_t / fs)))
        unv_run = 0
        best_f = cur_f
        for fi in range(cur_f, max_f):
            if activity[fi] >= 0.30:
                unv_run = 0
                best_f = fi + 1
            else:
                unv_run += 1
                if unv_run >= 4:
                    break
        new_e = min(next_s, max(e_t, best_f * fs))
        vad_out.append((round(s_t, 4), round(new_e, 4)))
    return vad_out


def debias_ctc_spans_independent_se(
    spans_700: Sequence[tuple[float, float]],
    spans_300: Sequence[tuple[float, float]],
    spans_wb: Sequence[tuple[float, float]] | None,
    *,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[tuple[float, float]] | None, float, float]:
    """Self-calibrate START and END CTC peak lags independently against agreeing `(700m, 300m)` anchors.

    Zero ground-truth labels: estimates separate song-wide median lags for starts (`lag_s`) and
    ends (`lag_e`), clipped to `±config.ctc_lag_max_abs_s`.
    """
    if spans_wb is None:
        return None, 0.0, 0.0
    ds_list: list[float] = []
    de_list: list[float] = []
    for a7, a3, aw in zip(spans_700, spans_300, spans_wb, strict=True):
        if (
            math.isfinite(a7[0])
            and math.isfinite(a3[0])
            and math.isfinite(aw[0])
            and abs(a7[0] - a3[0]) <= config.ctc_lag_agree_73_s
            and abs(aw[0] - a7[0]) <= config.ctc_lag_agree_7w_s
        ):
            ds_list.append(aw[0] - a7[0])
        if (
            math.isfinite(a7[1])
            and math.isfinite(a3[1])
            and math.isfinite(aw[1])
            and abs(a7[1] - a3[1]) <= config.ctc_end_lag_agree_73_s
            and abs(aw[1] - a7[1]) <= config.ctc_end_lag_agree_7w_s
        ):
            de_list.append(aw[1] - a7[1])

    lag_s = (
        float(
            np.clip(
                float(np.median(ds_list)),
                -config.ctc_lag_max_abs_s,
                config.ctc_lag_max_abs_s,
            )
        )
        if len(ds_list) >= config.ctc_lag_min_pairs
        else 0.0
    )
    lag_e = (
        float(
            np.clip(
                float(np.median(de_list)),
                -config.ctc_lag_max_abs_s,
                config.ctc_lag_max_abs_s,
            )
        )
        if len(de_list) >= config.ctc_lag_min_pairs
        else lag_s
    )
    if lag_s == 0.0 and lag_e == 0.0:
        return [tuple(p) for p in spans_wb], 0.0, 0.0

    shifted: list[tuple[float, float]] = []
    for s_v, e_v in spans_wb:
        if math.isfinite(s_v) and math.isfinite(e_v):
            ns = max(0.0, s_v - lag_s)
            ne = max(ns + config.min_word_span_s, e_v - lag_e)
            shifted.append((round(ns, 4), round(ne, 4)))
        else:
            shifted.append((s_v, e_v))
    return shifted, lag_s, lag_e


def build_clean_stem_w2vbert_activity(
    profile: Any | None,
    n_frames: int,
    target_frame_s: float,
    *,
    f0_gate_db: float = -24.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build strictly `±12 dB` gain-invariant `(vad_prob, f0_voiced)` tracks from `vocals.wav` profile.

    Replaces noisy full-mix `w2v-bert` VAD/F0 with separated-vocal `SwiftF0` voicing and
    `p95`-normalized relative loudness (`round(eff - p95, 2)`) resampled onto the `w2v-bert` grid.
    Gates `f0_voiced` to `0.0` whenever relative vocal loudness drops below `f0_gate_db` so
    quiet room-reverb pitch tracking cannot drag `w2v-bert` word ends into post-word tails.
    """
    if profile is None or n_frames <= 0:
        return None
    eff_raw = getattr(profile, "eff_db", None)
    vo_raw = getattr(profile, "f0_voiced", None)
    if eff_raw is None or vo_raw is None:
        return None
    prof_fs = float(getattr(profile, "frame_s", 0.02) or 0.02)
    eff = np.clip(
        np.nan_to_num(
            np.asarray(eff_raw, dtype=np.float64).ravel(),
            nan=-200.0,
            neginf=-200.0,
            posinf=120.0,
        ),
        -300.0,
        300.0,
    )
    vo = np.clip(
        np.nan_to_num(
            np.asarray(vo_raw, dtype=np.float64).ravel(),
            nan=0.0,
            neginf=0.0,
            posinf=1.0,
        ),
        0.0,
        1.0,
    )
    n_src = min(len(eff), len(vo))
    if n_src < 10:
        return None
    eff, vo = eff[:n_src], vo[:n_src]
    eff_rel = np.round(eff - float(np.percentile(eff, 95)), 2)
    clean_act = np.clip((eff_rel + 22.0) / 18.0, 0.0, 1.0)
    vo_gated = np.where(eff_rel >= float(f0_gate_db), vo, 0.0)
    t_src = np.arange(n_src, dtype=np.float64) * prof_fs
    t_dst = np.arange(n_frames, dtype=np.float64) * max(1e-4, float(target_frame_s))
    vad_dst = np.interp(t_dst, t_src, clean_act).astype(np.float32)
    vo_dst = np.interp(t_dst, t_src, vo_gated).astype(np.float32)
    return vad_dst, vo_dst


def apply_phase123_word_2of3_start_arb(
    spans: Sequence[tuple[float, float]],
    spans_700: Sequence[tuple[float, float]],
    spans_300: Sequence[tuple[float, float]],
    spans_wb_se: Sequence[tuple[float, float]] | None,
    *,
    word_lanes: Sequence[int] | None = None,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[tuple[float, float]], int]:
    """Symmetric word-level 2-of-3 start outlier arbitration on primary lane-0 words.

    Whenever two singing models agree tightly (`<= word_2of3_pair_agree_s`) while the third
    diverges by `>= word_2of3_outlier_min_s`, replaces the start with the agreeing pair's midpoint
    subject to strict lane-0 monotonicity (`prev_end <= ns <= cur_end - min_word_span_s`).
    """
    n = len(spans)
    out = [list(p) for p in spans]
    if (
        spans_wb_se is None
        or n == 0
        or len(spans_700) != n
        or len(spans_300) != n
        or len(spans_wb_se) != n
    ):
        return [(float(p[0]), float(p[1])) for p in out], 0

    lanes = [int(x) for x in word_lanes] if word_lanes is not None else [0] * n
    pair_agree = float(config.word_2of3_pair_agree_s)
    outlier_min = float(config.word_2of3_outlier_min_s)
    min_span = float(config.min_word_span_s)
    edited = 0

    for k in range(n):
        if lanes[k] != 0:
            continue
        v7, v3, vw = spans_700[k][0], spans_300[k][0], spans_wb_se[k][0]
        cs, ce = out[k]
        if not (
            math.isfinite(v7)
            and math.isfinite(v3)
            and math.isfinite(vw)
            and math.isfinite(cs)
            and math.isfinite(ce)
        ):
            continue
        d73, d7w, d3w = abs(v7 - v3), abs(v7 - vw), abs(v3 - vw)
        cand: float | None = None
        if d3w <= pair_agree and min(d73, d7w) >= outlier_min:
            cand = 0.5 * (v3 + vw)
        elif d7w <= pair_agree and min(d73, d3w) >= outlier_min:
            mid = 0.5 * (v7 + vw)
            if abs(mid - cs) >= 0.04:
                cand = mid
        if cand is None:
            continue

        prev_e = 0.0
        for p in range(k - 1, -1, -1):
            if lanes[p] == 0 and math.isfinite(out[p][1]):
                prev_e = out[p][1]
                break
        if prev_e - 0.02 <= cand <= ce - min_span:
            ns = round(max(prev_e, cand), 4)
            if ce > ns + min_span:
                out[k] = [ns, ce]
                edited += 1

    return [(float(p[0]), float(p[1])) for p in out], edited


def apply_phase124_anchored_crush_seam_rescue(
    spans: Sequence[tuple[float, float]],
    spans_700: Sequence[tuple[float, float]],
    spans_300: Sequence[tuple[float, float]],
    spans_wb_se: Sequence[tuple[float, float]] | None,
    profile: Any | None,
    *,
    word_lanes: Sequence[int] | None = None,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[tuple[float, float]], int]:
    """Rescue Echora-Kara `min_token_ms=100` floor-crushed interior seams using clean-stem `w2v-bert`.

    Strictly zero-training, `0.000000s` editorial-invariant, and `±12 dB` gain-invariant.
    Operates strictly on primary `acoustic_lane == 0` adjacent pairs `(A, B)` whose outer phrase
    boundaries are anchored by agreeing `(700m, 300m)` predictions (`<= crush_seam_max_outer_73_s`),
    preventing edits inside multi-second teleport pockets:
    - **Pattern A (forward hold theft):** `A` is crushed (`<= crush_seam_max_dur_s`) right before `B`
      (`|B.start - A.end| <= 0.08s`), while `w2v-bert` anchors `A.start` and places `B.start`
      `>= crush_seam_min_shift_s` later across active voiced `vocals.wav` singing.
    - **Pattern B (backward hold theft):** `B` is crushed right after a long word `A` (`>= 0.80s`)
      that absorbed `B`'s hold, while `w2v-bert` anchors `A.start` and places the interior seam
      `>= crush_seam_min_shift_s` earlier across active voiced `vocals.wav` singing.
    """
    n = len(spans)
    out = [list(p) for p in spans]
    if (
        not config.enable_crush_seam_rescue
        or spans_wb_se is None
        or n == 0
        or len(spans_700) != n
        or len(spans_300) != n
        or len(spans_wb_se) != n
    ):
        return [(float(p[0]), float(p[1])) for p in out], 0

    eff_rel = np.zeros(0, dtype=np.float64)
    vo = np.zeros(0, dtype=np.float64)
    fs = 0.02
    if profile is not None:
        fs = float(getattr(profile, "frame_s", 0.02) or 0.02)
        raw_eff = np.nan_to_num(
            np.asarray(getattr(profile, "eff_db", []), dtype=np.float64), nan=-200.0, neginf=-200.0
        )
        raw_vo = np.nan_to_num(
            np.asarray(getattr(profile, "f0_voiced", []), dtype=np.float64), nan=0.0
        )
        nf = min(len(raw_eff), len(raw_vo))
        if nf >= 10:
            raw_eff, raw_vo = raw_eff[:nf], raw_vo[:nf]
            eff_rel = np.round(raw_eff - float(np.percentile(raw_eff, 95)), 2)
            vo = raw_vo

    nf = len(eff_rel)

    def _vo_ok(t0: float, t1: float) -> bool:
        if nf < 10:
            return True
        a = max(0, int(round(t0 / fs)))
        b = min(nf, max(a + 1, int(round(t1 / fs))))
        return float(np.mean(vo[a:b] > 0.5)) >= 0.40 and float(np.median(eff_rel[a:b])) >= -22.0

    lanes = [int(x) for x in word_lanes] if word_lanes is not None else [0] * n
    l0 = [k for k in range(n) if lanes[k] == 0]
    m = len(l0)
    crush_dur = float(config.crush_seam_max_dur_s)
    min_wb_dur = float(config.crush_seam_min_wb_dur_s)
    min_shift = float(config.crush_seam_min_shift_s)
    max_outer_73 = float(config.crush_seam_max_outer_73_s)
    edited = 0

    for pos in range(m):
        k = l0[pos]
        cs, ce = out[k]
        ws, we = spans_wb_se[k]
        if not (
            math.isfinite(cs) and math.isfinite(ce) and math.isfinite(ws) and math.isfinite(we)
        ):
            continue
        if (ce - cs) > crush_dur or (we - ws) < min_wb_dur:
            continue

        # Pattern A: word k is crushed right before word kn (kn stole k's hold)
        if pos + 1 < m:
            kn = l0[pos + 1]
            ns, ne = out[kn]
            wns, wne = spans_wb_se[kn]
            outer_ok = (
                math.isfinite(spans_700[k][0])
                and math.isfinite(spans_300[k][0])
                and abs(spans_700[k][0] - spans_300[k][0]) <= max_outer_73
                and math.isfinite(spans_700[kn][1])
                and math.isfinite(spans_300[kn][1])
                and abs(spans_700[kn][1] - spans_300[kn][1]) <= max_outer_73
            )
            if (
                outer_ok
                and math.isfinite(ns)
                and math.isfinite(ne)
                and math.isfinite(wns)
                and math.isfinite(wne)
                and abs(cs - ws) <= 0.20
                and abs(ns - ce) <= 0.08
                and (wns - ns) >= min_shift
                and wns <= ne - 0.12
                and _vo_ok(cs, wns)
            ):
                seam = round(min(ne - 0.08, max(cs + 0.12, wns)), 4)
                out[k][1] = seam
                out[kn][0] = seam
                edited += 2
                continue

        # Pattern B: word k is crushed right after a long word kp (kp stole k's hold)
        if pos > 0:
            kp = l0[pos - 1]
            ps, pe = out[kp]
            wps, wpe = spans_wb_se[kp]
            outer_ok = (
                math.isfinite(spans_700[kp][0])
                and math.isfinite(spans_300[kp][0])
                and abs(spans_700[kp][0] - spans_300[kp][0]) <= max_outer_73
                and math.isfinite(spans_700[k][1])
                and math.isfinite(spans_300[k][1])
                and abs(spans_700[k][1] - spans_300[k][1]) <= max_outer_73
            )
            if (
                outer_ok
                and math.isfinite(ps)
                and math.isfinite(pe)
                and math.isfinite(wps)
                and math.isfinite(wpe)
                and (pe - ps) >= 0.80
                and abs(ps - wps) <= 0.25
                and abs(cs - pe) <= 0.08
                and (cs - ws) >= min_shift
                and ws >= ps + 0.25
                and abs(wpe - ws) <= 0.25
                and _vo_ok(ws, ce)
            ):
                seam = round(max(ps + 0.15, min(ce - 0.10, ws)), 4)
                out[kp][1] = seam
                out[k][0] = seam
                edited += 2
                continue

    return [(float(p[0]), float(p[1])) for p in out], edited


def apply_phase123_clean_stem_end_consensus(
    spans: Sequence[tuple[float, float]],
    spans_700: Sequence[tuple[float, float]],
    spans_300: Sequence[tuple[float, float]],
    spans_wb_se: Sequence[tuple[float, float]] | None,
    *,
    word_lanes: Sequence[int] | None = None,
    secondary_clean_stem: bool = False,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[tuple[float, float]], int]:
    """Blend independent end-debiased clean-stem `w2v-bert` into closely agreeing lane-0 word ends."""
    n = len(spans)
    out = [tuple(p) for p in spans]
    w_wb = float(config.w_end_wb)
    if (
        spans_wb_se is None
        or w_wb <= 0.0
        or n == 0
        or len(spans_700) != n
        or len(spans_300) != n
        or len(spans_wb_se) != n
    ):
        return out, 0

    lanes = [int(x) for x in word_lanes] if word_lanes is not None else [0] * n
    w_ech = 1.0 - w_wb
    w7_two = (
        float(config.w_two_model_700_clean_sec)
        if secondary_clean_stem
        else float(config.w_two_model_700)
    )
    w3_two = (
        float(config.w_two_model_300_clean_sec)
        if secondary_clean_stem
        else float(config.w_two_model_300)
    )
    agree_s = float(config.micro_end_wb_agree_s)
    end_agree_73 = float(config.micro_end_agree_s)
    min_span = float(config.min_word_span_s)
    edited = 0

    for k in range(n):
        if lanes[k] != 0:
            continue
        a7, a3, aw = spans_700[k], spans_300[k], spans_wb_se[k]
        cs, ce = out[k]
        if not (
            math.isfinite(a7[1])
            and math.isfinite(a3[1])
            and math.isfinite(aw[1])
            and math.isfinite(cs)
            and math.isfinite(ce)
        ):
            continue
        if (
            a7[1] > cs
            and a3[1] > cs
            and abs(a7[1] - a3[1]) <= end_agree_73
            and abs(ce - aw[1]) <= agree_s
        ):
            ech_e = w7_two * a7[1] + w3_two * a3[1]
            ne = round(w_ech * ech_e + w_wb * aw[1], 4)
            if ne > cs + min_span:
                out[k] = (cs, ne)
                edited += 1

    return out, edited


_SUSTAINABLE_HOLD_END_RE = re.compile(r"(?:[aeiouy]h?|[rlmnw])$")
_HARD_OBSTRUENT_END_RE = re.compile(r"(?:[tpkdbgszfvxcj]|ch|sh|th)$")
_GH_VOICELESS_F_WORDS: frozenset[str] = frozenset(
    {"cough", "rough", "tough", "enough", "trough", "laugh", "draught", "sough", "chough"}
)
_EXPLICIT_SUSTAINABLE_E_WORDS: frozenset[str] = frozenset(
    {"maybe", "karaoke", "tongue", "acne", "recipe", "epitome", "hyperbole", "finale"}
)


def is_phase126_sustainable_hold_word(text: str) -> bool:
    """Return True iff `text` ends in a vowel or sustainable sonorant (strictly editorial-invariant).

    NFKD-folds Latin diacritics (`café -> cafe`, `tú -> tu`), allows nasal `-ng` (`crying`, `sing`)
    and silent `-igh`/`-ough` vowel codas (`high`, `through`) while rejecting `/f/` `-gh` words
    (`laugh`, `cough`, `enough`), `-che`/`-que`/`-gue` obstruents (`ache`, `unique`, `vague`),
    and stop/sibilant codas (`night`, `sides`, `breath`, `stop`, `like`, `love`).
    """
    sanitized = sanitize_phase12_word_for_phonetics(text).lower()
    # Check before stripping diacritics: an accented final vowel (café, cliché, touché, tú, está)
    # is always a pronounced open vowel, never a silent English final '-e'.
    alpha_chars = [ch for ch in sanitized if ch.isalpha()]
    if alpha_chars:
        last_nfkd = unicodedata.normalize("NFKD", alpha_chars[-1])
        if (
            len(last_nfkd) >= 2
            and last_nfkd[0] in "aeiouy"
            and any(unicodedata.category(c) == "Mn" for c in last_nfkd[1:])
        ):
            return True
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", sanitized) if unicodedata.category(ch) != "Mn"
    )
    clean = re.sub(r"[^a-z]+", "", folded)
    if not clean:
        return False
    # Explicit vowel/nasal exceptions checked BEFORE obstruent rejection
    if clean in _EXPLICIT_SUSTAINABLE_E_WORDS:
        return True
    if clean.endswith("ng"):
        return True
    if clean.endswith("gh"):
        if clean in _GH_VOICELESS_F_WORDS or clean.endswith("augh"):
            return False
        return clean.endswith(("igh", "ough"))
    # Reject silent-e obstruents (-che, -que, -gue, and consonant-obstruent + e like -ke/-de/-ve)
    if clean.endswith(("che", "que", "gue")):
        return False
    if clean.endswith("e") and len(clean) >= 3 and clean[-2] in "tpkdbgszfvxcj":
        return False
    if _HARD_OBSTRUENT_END_RE.search(clean):
        return False
    return bool(_SUSTAINABLE_HOLD_END_RE.search(clean))


def apply_phase126_singing_held_note_extender(
    lines: Sequence[Any],
    wb_bundle: W2vBertPosteriorBundle | None,
    profile: Any | None,
    *,
    lead_levels_db: Sequence[float] | None = None,
    backing_levels_db: Sequence[float] | None = None,
    stem_frame_s: float = 0.05,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[Any], int]:
    """Extend premature held-note cutoffs using clean-stem voicing + singing `w2v-bert` CTC blanks.

    Strictly zero-training, `±12 dB` gain-invariant, `0.000000s` editorial-invariant, and
    `(0, 0)` intra-lane overlap-safe. Operates only on explicit `acoustic_lane == 0` words ending
    in sustainable vowels/sonorants followed by a wide `>= sing_hold_min_gap_s` gap where:
      1. Clean `vocals.wav` stays voiced & strong (`eff_rel >= sing_hold_db_thr`, median body
         `>= sing_hold_min_p50_db`, voiced fraction `>= sing_hold_min_voiced_frac`), bridging
         brief `<= sing_hold_max_dip_s` unvoiced consonant/glottal dips;
      2. Singing-trained `w2v-bert` confirms CTC blank (`mean(1 - P(blank)) <= sing_hold_max_wb_nb`)
         and stops immediately on any `> sing_hold_burst_wb_nb` new-phoneme burst;
      3. When `lead`/`backing` stems exist, blocks extension if a lead-dominant word hands off
         to a backing-only hold.
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if not config.enable_singing_held_note_extender or wb_bundle is None or profile is None:
        return out, 0
    lp29 = getattr(wb_bundle, "lp29", None)
    if lp29 is None or lp29.ndim != 2 or lp29.shape[0] < 10 or lp29.shape[1] <= 28:
        return out, 0
    eff_raw = getattr(profile, "eff_db", None)
    vo_raw = getattr(profile, "f0_voiced", None)
    if eff_raw is None or vo_raw is None:
        return out, 0

    prof_fs = max(1e-4, float(getattr(profile, "frame_s", 0.02) or 0.02))
    eff = np.clip(
        np.nan_to_num(
            np.asarray(eff_raw, dtype=np.float64).ravel(),
            nan=-200.0,
            neginf=-200.0,
            posinf=120.0,
        ),
        -300.0,
        300.0,
    )
    vo = np.clip(
        np.nan_to_num(
            np.asarray(vo_raw, dtype=np.float64).ravel(),
            nan=0.0,
            neginf=0.0,
            posinf=1.0,
        ),
        0.0,
        1.0,
    )
    n_src = min(len(eff), len(vo))
    if n_src < 10:
        return out, 0
    eff, vo = eff[:n_src], vo[:n_src]
    # Gain-invariant dynamic-range guard: flatline silence / all-NaN profiles cannot drive holds
    p95 = float(np.percentile(eff, 95))
    if p95 - float(np.percentile(eff, 5)) < 6.0:
        return out, 0
    rel = np.round(eff - p95, 2)
    prof_dur = float(getattr(profile, "duration", 0.0) or 0.0)
    if prof_dur <= 0.0 or not math.isfinite(prof_dur):
        prof_dur = n_src * prof_fs

    wfs = max(1e-4, float(getattr(wb_bundle, "frame_s", 0.02) or 0.02))
    # Fail-closed on NaN/-inf blank log-probs (mapped to -20.0 -> p_nb ~= 1.0, never passes guard)
    blank_lp = np.nan_to_num(
        np.asarray(lp29[:, 28], dtype=np.float64), nan=-20.0, neginf=-20.0, posinf=0.0
    )
    p_nb_all = 1.0 - np.exp(np.clip(blank_lp, -20.0, 0.0))
    n_wb = len(p_nb_all)
    wb_dur = n_wb * wfs

    s_fs = max(1e-4, float(stem_frame_s or 0.05))
    has_lb = False
    l_rel = np.zeros(0, dtype=np.float64)
    lb_diff = np.zeros(0, dtype=np.float64)
    if lead_levels_db is not None and backing_levels_db is not None:
        l_arr = np.clip(
            np.nan_to_num(
                np.asarray(lead_levels_db, dtype=np.float64).ravel(),
                nan=-200.0,
                neginf=-200.0,
                posinf=120.0,
            ),
            -300.0,
            300.0,
        )
        b_arr = np.clip(
            np.nan_to_num(
                np.asarray(backing_levels_db, dtype=np.float64).ravel(),
                nan=-200.0,
                neginf=-200.0,
                posinf=120.0,
            ),
            -300.0,
            300.0,
        )
        n_lb = min(len(l_arr), len(b_arr))
        if n_lb > 10:
            has_lb = True
            l_arr, b_arr = l_arr[:n_lb], b_arr[:n_lb]
            l_rel = np.round(l_arr - float(np.percentile(l_arr, 95)), 2)
            lb_diff = np.round(l_arr - b_arr, 2)

    min_span = float(config.min_word_span_s)
    min_ext = float(config.sing_hold_min_ext_s)
    max_ext = float(config.sing_hold_max_ext_s)
    db_thr = float(config.sing_hold_db_thr)
    min_p50 = float(config.sing_hold_min_p50_db)
    min_vo_frac = float(config.sing_hold_min_voiced_frac)
    max_dip_frames = max(1, int(round(float(config.sing_hold_max_dip_s) / prof_fs)))
    burst_warmup_frames = max(1, int(round(0.10 / prof_fs)))
    max_wb_nb = float(config.sing_hold_max_wb_nb)
    burst_wb_nb = float(config.sing_hold_burst_wb_nb)
    min_gap = float(config.sing_hold_min_gap_s)

    flat = [(li, wi, w) for li, ln in enumerate(out) for wi, w in enumerate(ln.words)]
    edited = 0

    for idx_f, (_li, _wi, w) in enumerate(flat):
        if (getattr(w, "acoustic_lane", None) or 0) != 0:
            continue
        base_prov = str(getattr(w, "provenance", "") or "")
        if "+sing_hold" in base_prov or base_prov == "sing_hold":
            continue
        if w.start is None or w.end is None:
            continue
        ps, pe = float(w.start), float(w.end)
        if not (math.isfinite(ps) and math.isfinite(pe) and pe > ps):
            continue
        if not is_phase126_sustainable_hold_word(str(getattr(w, "text", ""))):
            continue

        next_s = prof_dur
        for j_f in range(idx_f + 1, len(flat)):
            nw = flat[j_f][2]
            if (
                (getattr(nw, "acoustic_lane", None) or 0) == 0
                and nw.start is not None
                and math.isfinite(float(nw.start))
            ):
                next_s = float(nw.start)
                break
        if next_s - pe < min_gap:
            continue

        f_cur = max(0, int(round(pe / prof_fs)))
        hard_cap_t = min(prof_dur, wb_dur, next_s - min_span, pe + max_ext)
        f_lim = min(n_src, int(round(hard_cap_t / prof_fs)))
        if f_lim <= f_cur:
            continue

        unv = 0
        last_act = f_cur
        for fi in range(f_cur, f_lim):
            wf = int(round((fi * prof_fs) / wfs))
            if wf >= n_wb:
                break
            if fi > f_cur + burst_warmup_frames and p_nb_all[wf] > burst_wb_nb:
                break
            if rel[fi] >= db_thr and vo[fi] > 0.5:
                unv = 0
                last_act = fi + 1
            else:
                unv += 1
                if unv > max_dip_frames:
                    break

        new_e = min(hard_cap_t, last_act * prof_fs)
        if new_e - pe < min_ext:
            continue

        e_i0 = max(0, int(round((pe + min_span) / prof_fs)))
        e_i1 = min(n_src, int(round(new_e / prof_fs)))
        if e_i1 <= e_i0 + 2:
            continue
        if float(np.percentile(rel[e_i0:e_i1], 50)) < min_p50:
            continue
        if float(np.mean(vo[e_i0:e_i1] > 0.5)) < min_vo_frac:
            continue

        w0 = max(0, int(round((pe + min_span) / wfs)))
        w1 = min(n_wb, int(round(new_e / wfs)))
        if w1 <= w0 or float(np.mean(p_nb_all[w0:w1])) > max_wb_nb:
            continue

        if has_lb:
            n_lb = len(lb_diff)
            s0 = max(0, int(round(ps / s_fs)))
            s1 = min(n_lb, max(s0 + 1, int(round(pe / s_fs))))
            e0 = max(0, int(round(pe / s_fs)))
            e1 = min(n_lb, max(e0 + 1, int(round(new_e / s_fs))))
            if s1 > s0 and e1 > e0:
                body_lead_dom = float(np.median(lb_diff[s0:s1]))
                ext_lead_dom = float(np.median(lb_diff[e0:e1]))
                ext_lead_rel = float(np.percentile(l_rel[e0:e1], 75))
                if body_lead_dom >= 3.0 and ext_lead_dom <= -6.0 and ext_lead_rel < -24.0:
                    continue

        w.end = round(new_e, 4)
        base_prov = str(getattr(w, "provenance", "") or "")
        if "+sing_hold" not in base_prov and base_prov != "sing_hold":
            w.provenance = f"{base_prov}+sing_hold" if base_prov else "sing_hold"
        edited += 1

    return out, edited


def apply_phase123_clean_stem_tail_trim(
    lines: Sequence[Line],
    profile: Any | None,
    *,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
    provenance_suffix: str = "+tail_trim",
) -> tuple[list[Line], int]:
    """Trim overstretched word ends sitting in unvoiced silence on separated `vocals.wav`.

    Physical safety guards:
    - Strictly `±12 dB` gain-invariant (`eff_rel = round(eff - p95, 2)`).
    - Strictly `0.000000s` editorial-invariant (reads only numeric timestamps + audio profile).
    - **Body Verification Guard:** requires `vocals.wav` to genuinely capture the word's sung body
      (`median(body_eff) >= tail_trim_min_body_p50_db` and `mean(body_vo > 0.5) >= tail_trim_min_body_vo`).
    - **RoFormer Digital-Gate Guard:** skips trimming when the tail's 90th-percentile energy sits
      below `tail_trim_roformer_gate_floor_db` (protecting whispered/whistled/screamed fadeouts).
    - Strictly overlap-preserving: only shortens `w.end` while preserving `w.end >= w.start + 0.08`.
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if profile is None or not config.enable_clean_stem_tail_trim:
        return out, 0

    fs = float(getattr(profile, "frame_s", 0.02) or 0.02)
    eff = np.nan_to_num(
        np.asarray(getattr(profile, "eff_db", []), dtype=np.float64), nan=-200.0, neginf=-200.0
    )
    vo = np.nan_to_num(np.asarray(getattr(profile, "f0_voiced", []), dtype=np.float64), nan=0.0)
    nf = min(len(eff), len(vo))
    if nf < 10:
        return out, 0
    eff, vo = eff[:nf], vo[:nf]
    eff_rel = np.round(eff - float(np.percentile(eff, 95)), 2)

    db_thr = float(config.tail_trim_db_thr)
    min_dead = float(config.tail_trim_min_dead_s)
    keep_pad = float(config.tail_trim_keep_pad_s)
    min_trim = float(config.tail_trim_min_trim_s)
    min_body_vo = float(config.tail_trim_min_body_vo)
    min_body_p50 = float(config.tail_trim_min_body_p50_db)
    gate_floor = float(config.tail_trim_roformer_gate_floor_db)

    edited = 0
    for ln in out:
        for w in ln.words:
            if w.start is None or w.end is None:
                continue
            ws, we = float(w.start), float(w.end)
            if we - ws < min_dead + 0.10:
                continue
            fa = max(0, int(round(ws / fs)))
            fb = min(nf, int(round(we / fs)))
            if fb - fa < 12:
                continue
            last_act = fb - 1
            while last_act > fa and vo[last_act] <= 0.5 and eff_rel[last_act] < db_thr:
                last_act -= 1
            if ((fb - 1) - last_act) * fs < min_dead:
                continue
            body_eff = eff_rel[fa : last_act + 1]
            body_vo = vo[fa : last_act + 1]
            if (
                len(body_eff) < 3
                or float(np.median(body_eff)) < min_body_p50
                or float(np.mean(body_vo > 0.5)) < min_body_vo
            ):
                continue
            tail_eff = eff_rel[last_act + 1 : fb]
            if (
                gate_floor > -200.0
                and len(tail_eff) > 0
                and float(np.percentile(tail_eff, 90)) < gate_floor
            ):
                continue
            new_e = round(max(ws + 0.08, (last_act + 1) * fs + keep_pad), 3)
            if we - new_e < min_trim:
                continue
            w.end = new_e
            if (
                provenance_suffix
                and (w.provenance or "")
                and provenance_suffix not in (w.provenance or "")
            ):
                w.provenance = f"{w.provenance}{provenance_suffix}"
            edited += 1

    return out, edited


def debias_ctc_spans_to_primary(
    spans_700: Sequence[tuple[float, float]],
    spans_300: Sequence[tuple[float, float]],
    spans_wb: Sequence[tuple[float, float]] | None,
    *,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[tuple[float, float]] | None, float]:
    """Subtract label-free song-wide CTC peak lag from `spans_wb` relative to agreeing anchors.

    Returns `(shifted_wb_spans, lag_seconds)`.
    """
    if spans_wb is None:
        return None, 0.0
    diffs: list[float] = []
    for a7, a3, aw in zip(spans_700, spans_300, spans_wb, strict=True):
        if (
            math.isfinite(a7[0])
            and math.isfinite(a3[0])
            and math.isfinite(aw[0])
            and abs(a7[0] - a3[0]) <= config.ctc_lag_agree_73_s
            and abs(aw[0] - a7[0]) <= config.ctc_lag_agree_7w_s
        ):
            diffs.append(aw[0] - a7[0])
    if len(diffs) < config.ctc_lag_min_pairs:
        return [tuple(p) for p in spans_wb], 0.0

    lag = float(
        np.clip(
            float(np.median(diffs)),
            -config.ctc_lag_max_abs_s,
            config.ctc_lag_max_abs_s,
        )
    )
    shifted: list[tuple[float, float]] = []
    for s_v, e_v in spans_wb:
        if math.isfinite(s_v) and math.isfinite(e_v):
            ns = max(0.0, s_v - lag)
            ne = max(ns + config.min_word_span_s, e_v - lag)
            shifted.append((round(ns, 4), round(ne, 4)))
        else:
            shifted.append((s_v, e_v))
    return shifted, lag


def _extract_gain_invariant_active_mask(
    prof: Any | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract strictly `±12 dB` gain-invariant active-voicing mask from `TrackAcousticProfile`."""
    if prof is None:
        empty = np.zeros(0, dtype=np.float64)
        return np.zeros(0, dtype=bool), empty, empty, empty, 0.02
    frame_s = float(getattr(prof, "frame_s", 0.02) or 0.02)
    eff = np.nan_to_num(
        np.asarray(getattr(prof, "eff_db", []), dtype=np.float64), nan=-200.0, neginf=-200.0
    )
    vo = np.nan_to_num(np.asarray(getattr(prof, "f0_voiced", []), dtype=np.float64), nan=0.0)
    f0m = np.nan_to_num(np.asarray(getattr(prof, "f0_midi", []), dtype=np.float64), nan=0.0)
    ons = np.nan_to_num(np.asarray(getattr(prof, "onset_strength", []), dtype=np.float64), nan=0.0)
    n = min(len(eff), len(vo), len(f0m), len(ons))
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return np.zeros(0, dtype=bool), empty, empty, empty, frame_s
    eff, vo, f0m, ons = eff[:n], vo[:n], f0m[:n], ons[:n]
    eff_rel = np.round(eff - float(np.percentile(eff, 95)), 2)
    act = (vo > 0.5) & (eff_rel >= -18.0)
    return act, eff_rel, f0m, ons, frame_s


def combine_phase122_consensus_spans(
    spans_700: Sequence[tuple[float, float]],
    spans_300: Sequence[tuple[float, float]],
    *,
    spans_wb: Sequence[tuple[float, float]] | None = None,
    wb_vad: np.ndarray | None = None,
    wb_frame_s: float = 0.02,
    profile: Any | None = None,
    word_lanes: Sequence[int] | None = None,
    secondary_clean_stem: bool = False,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[tuple[float, float]], Phase122ConsensusStats]:
    """Arbitrate primary (`700m`), secondary (`300m`), and independent CTC (`w2v-bert`) spans.

    Runs per explicit acoustic lane so simultaneous `acoustic_lane == 1` backing vocals never
    interfere with lane-0 monotonicity or single-stream CTC lag calibration.
    """
    n = len(spans_700)
    if len(spans_300) != n:
        raise DeepcutsError(
            f"Phase 12.2 consensus span length mismatch: primary={n}, secondary={len(spans_300)}"
        )
    if spans_wb is not None and len(spans_wb) != n:
        raise DeepcutsError(
            f"Phase 12.2 consensus w2v-bert span length mismatch: primary={n}, wb={len(spans_wb)}"
        )
    if n == 0:
        return [], Phase122ConsensusStats()

    lanes = [int(x) for x in word_lanes] if word_lanes is not None else [0] * n
    # Estimate song-level CTC peak lag strictly on primary lane-0 anchors
    l0_idx = [k for k in range(n) if lanes[k] == 0]
    wb_debiased: list[tuple[float, float]] | None = None
    ctc_lag_s = 0.0
    ctc_end_lag_s = 0.0
    if spans_wb is not None and l0_idx:
        if config.enable_independent_end_lag:
            l0_wb_deb, ctc_lag_s, ctc_end_lag_s = debias_ctc_spans_independent_se(
                [spans_700[k] for k in l0_idx],
                [spans_300[k] for k in l0_idx],
                [spans_wb[k] for k in l0_idx],
                config=config,
            )
        else:
            l0_wb_deb, ctc_lag_s = debias_ctc_spans_to_primary(
                [spans_700[k] for k in l0_idx],
                [spans_300[k] for k in l0_idx],
                [spans_wb[k] for k in l0_idx],
                config=config,
            )
            ctc_end_lag_s = ctc_lag_s
        wb_debiased = [(float("nan"), float("nan"))] * n
        if l0_wb_deb is not None:
            for k, val in zip(l0_idx, l0_wb_deb, strict=True):
                wb_debiased[k] = val

    _ = (wb_vad, wb_frame_s, profile)
    w_s7 = (
        float(config.w_start_700_clean_sec) if secondary_clean_stem else float(config.w_start_700)
    )
    w_s3 = (
        float(config.w_start_300_clean_sec) if secondary_clean_stem else float(config.w_start_300)
    )
    w_two7 = (
        float(config.w_two_model_700_clean_sec)
        if secondary_clean_stem
        else float(config.w_two_model_700)
    )
    w_two3 = (
        float(config.w_two_model_300_clean_sec)
        if secondary_clean_stem
        else float(config.w_two_model_300)
    )
    out = [tuple(p) for p in spans_700]
    c2of3_swaps = 0
    micro_edits = 0

    for lane_val in (0, 1):
        idxs = [k for k in range(n) if lanes[k] == lane_val]
        if not idxs:
            continue
        m = len(idxs)
        s7 = [spans_700[k] for k in idxs]
        s3 = [spans_300[k] for k in idxs]
        sw = [wb_debiased[k] for k in idxs] if (wb_debiased is not None and lane_val == 0) else None
        lane_out = [list(p) for p in s7]

        # 1. Contiguous disagreement pockets (|700m - 300m| >= disagree_thr_s on start or end)
        dis_flags = [
            (
                math.isfinite(s7[k][0])
                and math.isfinite(s3[k][0])
                and abs(s7[k][0] - s3[k][0]) >= config.disagree_thr_s
            )
            or (
                math.isfinite(s7[k][1])
                and math.isfinite(s3[k][1])
                and abs(s7[k][1] - s3[k][1]) >= config.disagree_thr_s
            )
            for k in range(m)
        ]
        pockets: list[tuple[int, int]] = []
        k = 0
        while k < m:
            if not dis_flags[k]:
                k += 1
                continue
            st = k
            en = k + 1
            while en < m:
                nxt = en
                while nxt < m and nxt - en <= config.max_bridge_words and not dis_flags[nxt]:
                    nxt += 1
                if nxt < m and nxt - en <= config.max_bridge_words and dis_flags[nxt]:
                    en = nxt + 1
                else:
                    break
            pockets.append((st, en))
            k = en

        swapped = [False] * m
        for pi, pj in pockets:
            # Scan past any unaligned (NaN, NaN) tokens to the nearest finite lane neighbors.
            prev_end = 0.0
            for p_idx in range(pi - 1, -1, -1):
                if math.isfinite(lane_out[p_idx][1]):
                    prev_end = lane_out[p_idx][1]
                    break
            next_start = 1e9
            fallback_next_start: float | None = None
            for q_idx in range(pj, m):
                if math.isfinite(s7[q_idx][0]):
                    if not dis_flags[q_idx]:
                        next_start = s7[q_idx][0]
                        break
                    if fallback_next_start is None:
                        fallback_next_start = s7[q_idx][0]
            else:
                if fallback_next_start is not None:
                    next_start = fallback_next_start

            # Fail closed on non-finite, negative, zero-width, or non-monotonic interior s3 spans.
            if not all(
                math.isfinite(s3[idx][0])
                and math.isfinite(s3[idx][1])
                and s3[idx][0] >= 0.0
                and s3[idx][1] > s3[idx][0]
                for idx in range(pi, pj)
            ):
                continue
            if not all(
                s3[idx][0] >= s3[idx - 1][0] and s3[idx][0] >= s3[idx - 1][1] - 0.30
                for idx in range(pi + 1, pj)
            ):
                continue
            c3_s = min(s3[idx][0] for idx in range(pi, pj))
            c3_e = max(s3[idx][1] for idx in range(pi, pj))

            # Phase 12.7: 2-of-3 independent singing consensus scored strictly on disagreeing
            # (start and end) boundaries where |700m - 300m| >= disagree_thr_s, eliminating
            # bridge-word dilution and start-only blindness.
            choose_300 = False
            if sw is not None:
                d_73: list[float] = []
                d_3w: list[float] = []
                d_7w: list[float] = []
                for idx in range(pi, pj):
                    for b_idx in (0, 1):
                        v7 = s7[idx][b_idx]
                        v3 = s3[idx][b_idx]
                        vw = sw[idx][b_idx]
                        if (
                            math.isfinite(v7)
                            and math.isfinite(v3)
                            and math.isfinite(vw)
                            and abs(v7 - v3) >= config.disagree_thr_s
                        ):
                            d_73.append(abs(v7 - v3))
                            d_3w.append(abs(v3 - vw))
                            d_7w.append(abs(v7 - vw))
                if d_73 and d_3w and d_7w:
                    med_73 = float(np.median(d_73))
                    med_3w = float(np.median(d_3w))
                    med_7w = float(np.median(d_7w))
                    if (
                        med_73 >= config.c2of3_min_73_s
                        and med_3w <= config.c2of3_max_3w_s
                        and med_7w >= config.c2of3_min_7w_s
                        and (med_7w - med_3w) >= config.c2of3_min_margin_s
                        and c3_s >= max(0.0, prev_end - 0.30)
                        and c3_e <= next_start + 0.30
                    ):
                        choose_300 = True

            if choose_300:
                for idx in range(pi, pj):
                    lane_out[idx] = [s3[idx][0], s3[idx][1]]
                    swapped[idx] = True
                c2of3_swaps += pj - pi

        # 2. Tight-agreement micro-consensus on non-swapped words
        for idx in range(m):
            if swapped[idx]:
                continue
            a7 = lane_out[idx]
            a3 = s3[idx]
            if not (math.isfinite(a7[0]) and math.isfinite(a3[0])):
                continue
            aw = sw[idx] if (sw is not None and math.isfinite(sw[idx][0])) else None
            ns, ne = a7[0], a7[1]
            edited = False

            if (
                aw is not None
                and abs(a7[0] - a3[0]) <= config.micro_start_agree_s
                and abs(a7[0] - aw[0]) <= config.micro_start_agree_s
            ):
                ns = w_s7 * a7[0] + w_s3 * a3[0] + config.w_start_wb * aw[0]
                edited = True
            elif abs(a7[0] - a3[0]) <= config.micro_start_agree_s:
                ns = w_two7 * a7[0] + w_two3 * a3[0]
                edited = True

            if abs(a7[1] - a3[1]) <= config.micro_end_agree_s:
                ne = w_two7 * a7[1] + w_two3 * a3[1]
                edited = True

            if edited and ne > ns + config.min_word_span_s:
                lane_out[idx] = [round(ns, 4), round(ne, 4)]
                micro_edits += 1

        for k_glob, pair in zip(idxs, lane_out, strict=True):
            out[k_glob] = (float(pair[0]), float(pair[1]))

    stats = Phase122ConsensusStats(
        gap_swaps=0,
        c2of3_swaps=c2of3_swaps,
        micro_edits=micro_edits,
        vocable_edits=0,
        ctc_lag_ms=round(ctc_lag_s * 1000.0, 2),
        ctc_end_lag_ms=round(ctc_end_lag_s * 1000.0, 2),
    )
    return out, stats


def apply_phase122_vocable_collapse_guard(
    spans: Sequence[tuple[float, float]],
    words: Sequence[str],
    profile: Any | None,
    *,
    word_lanes: Sequence[int] | None = None,
    config: Phase122ConsensusConfig = Phase122ConsensusConfig(),
) -> tuple[list[tuple[float, float]], int]:
    """Redistribute severely crushed consonant-free vowel vocable runs onto SwiftF0 voiced singing.

    Strictly label-free, `0.000000s` editorial-invariant, and `±12 dB` gain-invariant. Operates
    only on primary `acoustic_lane == 0` runs of `>= vocable_min_run_len` vowel vocables whose
    predicted duration is crushed to `<= vocable_max_coverage_ratio` of `>= vocable_min_active_s`
    active voiced singing with `median duration <= vocable_max_med_dur_s`.
    """
    n = len(words)
    out = [list(p) for p in spans]
    if profile is None or n == 0 or len(spans) != n:
        return [(float(p[0]), float(p[1])) for p in out], 0

    act, eff_rel, f0m, ons, frame_s = _extract_gain_invariant_active_mask(profile)
    n_f = len(act)
    if n_f < 10:
        return [(float(p[0]), float(p[1])) for p in out], 0
    dur_s = float(getattr(profile, "duration", 0.0) or (n_f * frame_s))

    # Precompute gain-invariant pitch-step + energy-dip re-attack salience
    pitch_step = np.zeros(n_f, dtype=np.float64)
    for fi in range(3, n_f - 1):
        if act[fi] and f0m[fi] > 20.0:
            prev_f = f0m[max(0, fi - 4) : fi]
            prev_v = prev_f[prev_f > 20.0]
            if len(prev_v) > 0:
                dp = abs(f0m[fi] - float(np.median(prev_v)))
                if 1.5 <= dp <= 18.0:
                    pitch_step[fi] = min(1.0, dp / 5.0)
            else:
                pitch_step[fi] = 1.0

    dip_reattack = np.zeros(n_f, dtype=np.float64)
    for fi in range(5, n_f - 2):
        if act[fi]:
            local_min = float(np.min(eff_rel[fi - 5 : fi]))
            if eff_rel[fi] - local_min >= 5.0:
                dip_reattack[fi] = min(1.0, (eff_rel[fi] - local_min) / 10.0)

    salience = np.clip(
        0.50 * pitch_step + 0.35 * dip_reattack + 0.15 * np.clip(ons, 0.0, 1.0), 0.0, 1.5
    )

    lanes = [int(x) for x in word_lanes] if word_lanes is not None else [0] * n
    l0_idxs = [k for k in range(n) if lanes[k] == 0]
    m = len(l0_idxs)
    edited_words = 0

    pos = 0
    while pos < m:
        if not is_phase122_strict_vowel_vocable(words[l0_idxs[pos]]):
            pos += 1
            continue
        end_pos = pos
        while end_pos < m and is_phase122_strict_vowel_vocable(words[l0_idxs[end_pos]]):
            end_pos += 1
        run_len = end_pos - pos
        if run_len < config.vocable_min_run_len:
            pos = end_pos
            continue

        run_idxs = l0_idxs[pos:end_pos]
        t_left = (
            float(out[l0_idxs[pos - 1]][1])
            if pos > 0 and math.isfinite(out[l0_idxs[pos - 1]][1])
            else max(0.0, float(out[run_idxs[0]][0]) - 3.0)
        )
        t_right = (
            float(out[l0_idxs[end_pos]][0])
            if end_pos < m and math.isfinite(out[l0_idxs[end_pos]][0])
            else min(dur_s, float(out[run_idxs[-1]][1]) + 10.0)
        )
        if not (math.isfinite(t_left) and math.isfinite(t_right)) or (
            t_right - t_left < config.vocable_min_active_s
        ):
            pos = end_pos
            continue

        durs = [
            max(0.0, out[k][1] - out[k][0])
            for k in run_idxs
            if math.isfinite(out[k][0]) and math.isfinite(out[k][1])
        ]
        if not durs:
            pos = end_pos
            continue
        pred_tot = float(sum(durs))
        med_dur = float(np.median(durs))

        fi0 = max(0, int(round((t_left + 0.04) / frame_s)))
        fi1 = min(n_f, int(round((t_right - 0.04) / frame_s)))
        if fi1 <= fi0 + 10:
            pos = end_pos
            continue

        sub_act = act[fi0:fi1]
        act_s = float(sub_act.sum()) * frame_s
        if act_s < max(config.vocable_min_active_s, 0.35 * run_len):
            pos = end_pos
            continue
        if not (
            pred_tot <= config.vocable_max_coverage_ratio * act_s
            and med_dur <= config.vocable_max_med_dur_s
        ):
            pos = end_pos
            continue

        # Extract contiguous active voiced islands (merge <= 0.14s dips, drop < 0.14s blips)
        raw_islands: list[tuple[int, int]] = []
        in_isl = False
        st = 0
        for off in range(len(sub_act)):
            if sub_act[off] and not in_isl:
                in_isl = True
                st = fi0 + off
            elif not sub_act[off] and in_isl:
                in_isl = False
                raw_islands.append((st, fi0 + off))
        if in_isl:
            raw_islands.append((st, fi1))

        merged_isl: list[tuple[int, int]] = []
        for a, b in raw_islands:
            if merged_isl and (a - merged_isl[-1][1]) * frame_s <= 0.14:
                merged_isl[-1] = (merged_isl[-1][0], b)
            else:
                merged_isl.append((a, b))
        voiced_islands = [(a, b) for a, b in merged_isl if (b - a) * frame_s >= 0.14]
        if not voiced_islands:
            pos = end_pos
            continue

        active_frames: list[int] = []
        is_island_start: list[bool] = []
        for a, b in voiced_islands:
            for idx_f, fi in enumerate(range(a, b)):
                active_frames.append(fi)
                is_island_start.append(idx_f == 0)

        n_act = len(active_frames)
        if n_act < run_len * 3:
            pos = end_pos
            continue

        syl_w = [float(estimate_phase122_vocable_syllables(words[k])) for k in run_idxs]
        syl_tot = sum(syl_w)
        targets = [max(3.0, n_act * (w / syl_tot)) for w in syl_w]

        cand_pos = sorted(
            set(
                [0] + list(range(0, n_act, 3)) + [p for p, flg in enumerate(is_island_start) if flg]
            )
        )
        n_cand = len(cand_pos)
        if n_cand < run_len:
            pos = end_pos
            continue

        cand_bonus = np.zeros(n_cand, dtype=np.float64)
        for ci, p in enumerate(cand_pos):
            fi = active_frames[p]
            sal_loc = float(np.max(salience[max(0, fi - 2) : min(n_f, fi + 3)]))
            isl_b = 1.2 if is_island_start[p] else 0.0
            cand_bonus[ci] = isl_b + 0.8 * sal_loc

        neg_inf = -1e18
        dp = np.full((run_len, n_cand), neg_inf, dtype=np.float64)
        back = np.full((run_len, n_cand), -1, dtype=np.int32)
        dp[0, 0] = cand_bonus[0]

        for w_idx in range(1, run_len):
            tgt_prev = targets[w_idx - 1]
            for ci in range(w_idx, n_cand):
                p_cur = cand_pos[ci]
                best_sc = neg_inf
                best_prev = -1
                for pi_c in range(w_idx - 1, ci):
                    prev_sc = dp[w_idx - 1, pi_c]
                    if prev_sc <= neg_inf * 0.5:
                        continue
                    dur_f = float(p_cur - cand_pos[pi_c])
                    if dur_f < 2.0:
                        continue
                    ratio = dur_f / max(2.0, tgt_prev)
                    dur_pen = -1.6 * (math.log(max(0.1, ratio)) ** 2)
                    sc = prev_sc + dur_pen + cand_bonus[ci]
                    if sc > best_sc:
                        best_sc = sc
                        best_prev = pi_c
                dp[w_idx, ci] = best_sc
                back[w_idx, ci] = best_prev

        tgt_last = targets[run_len - 1]
        best_final = neg_inf
        best_c_last = -1
        for ci in range(run_len - 1, n_cand):
            if dp[run_len - 1, ci] <= neg_inf * 0.5:
                continue
            dur_f = float(n_act - cand_pos[ci])
            if dur_f < 2.0:
                continue
            ratio = dur_f / max(2.0, tgt_last)
            sc = dp[run_len - 1, ci] - 1.6 * (math.log(max(0.1, ratio)) ** 2)
            if sc > best_final:
                best_final = sc
                best_c_last = ci

        if best_c_last < 0:
            pos = end_pos
            continue

        chosen_c = [0] * run_len
        cur_c = best_c_last
        for w_idx in range(run_len - 1, -1, -1):
            chosen_c[w_idx] = cur_c
            cur_c = int(back[w_idx, cur_c])

        for w_idx, k_glob in enumerate(run_idxs):
            p0 = cand_pos[chosen_c[w_idx]]
            p1 = (cand_pos[chosen_c[w_idx + 1]] - 1) if w_idx + 1 < run_len else (n_act - 1)
            p1 = max(p0, p1)
            s_new = round(active_frames[p0] * frame_s, 3)
            e_new = round(min(t_right - 0.02, (active_frames[p1] + 1) * frame_s), 3)
            if e_new <= s_new + config.min_word_span_s:
                e_new = round(min(t_right - 0.02, s_new + 0.08), 3)
            out[k_glob] = [s_new, e_new]
        edited_words += run_len
        pos = end_pos

    return [(float(p[0]), float(p[1])) for p in out], edited_words


# Self-contained JSON/NPZ worker script executed inside the isolated Phase 12 Python venv
# (`transformers`, `torch`, `safetensors`, `librosa`, `soundfile`, `numpy` — zero deepcuts imports).
_W2VBERT_WORKER_SCRIPT = r"""
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

payload = json.loads(sys.stdin.read())
n_thr = max(1, int(payload.get("num_threads") or 4))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = str(n_thr)

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file as load_safetensors
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

torch.set_num_threads(n_thr)

mdir = Path(str(payload["model_dir"]))
out_npz = Path(str(payload["out_npz"]))

wav, sr = sf.read(str(payload["audio_path"]), dtype="float32", always_2d=True)
mono = wav.mean(axis=1).astype(np.float32)
if sr != 16000:
    mono = librosa.resample(mono, orig_sr=sr, target_sr=16000).astype(np.float32)
sr = 16000

proc = Wav2Vec2BertProcessor.from_pretrained(str(mdir))
model = Wav2Vec2BertForCTC.from_pretrained(str(mdir)).eval()
vocab = json.loads((mdir / "vocab.json").read_text(encoding="utf-8"))
alpha = "abcdefghijklmnopqrstuvwxyz"
col_idx = [vocab[c] for c in alpha] + [vocab["'"], vocab["|"], 0]

aux_path = mdir / "aux_heads.safetensors"
has_aux = aux_path.is_file()
vad_w = vad_b = f0_w = f0_b = None
if has_aux:
    aux = load_safetensors(str(aux_path))
    vad_w, vad_b = aux["vad.weight"], aux["vad.bias"]
    f0_w, f0_b = aux["f0.weight"], aux["f0.bias"]

n_tot = len(mono)
n_f = max(1, int(round((n_tot / sr) * 50.0)))
out = np.zeros((n_f, 29), dtype=np.float32)
vad = np.zeros(n_f, dtype=np.float32) if has_aux else None
f0_v = np.zeros(n_f, dtype=np.float32) if has_aux else None
cov = np.zeros(n_f, dtype=bool)

step, ctx = int(26.0 * sr), int(2.0 * sr)
pos = 0
while pos < n_tot:
    k0, k1 = pos, min(n_tot, pos + step)
    i0, i1 = max(0, k0 - ctx), min(n_tot, k1 + ctx)
    seg = mono[i0:i1]
    if len(seg) < 1600:
        break
    inputs = proc(seg, sampling_rate=sr, return_tensors="pt")
    with torch.inference_mode():
        res = model(**inputs, output_hidden_states=has_aux)
        lp_full = torch.log_softmax(res.logits[0], dim=-1).numpy()
        vl = fv = None
        if has_aux:
            h_last = res.hidden_states[-1][0]
            vl = torch.sigmoid(torch.nn.functional.linear(h_last, vad_w, vad_b).squeeze(-1)).numpy()
            f0_logits = torch.nn.functional.linear(h_last, f0_w, f0_b)
            fv = torch.sigmoid(f0_logits[:, 0]).numpy()
    lp29 = lp_full[:, col_idx]
    tc = lp29.shape[0]
    fts = (i0 / sr) + (np.arange(tc) + 0.5) * ((len(seg) / sr) / tc)
    kt0, kt1 = k0 / sr, k1 / sr
    for fi in range(tc):
        ft = fts[fi]
        if kt0 <= ft < kt1 or (k1 == n_tot and ft >= kt0):
            gi = int(round(ft * 50.0 - 0.5))
            if 0 <= gi < n_f and not cov[gi]:
                out[gi] = lp29[fi]
                if has_aux and vad is not None and f0_v is not None and vl is not None and fv is not None:
                    vad[gi] = vl[fi]
                    f0_v[gi] = fv[fi]
                cov[gi] = True
    pos += step

if not np.all(cov):
    idx = np.where(cov)[0]
    if len(idx) > 0:
        for gi in np.where(~cov)[0]:
            ni = idx[np.argmin(np.abs(idx - gi))]
            out[gi] = out[ni]
            if has_aux and vad is not None and f0_v is not None:
                vad[gi] = vad[ni]
                f0_v[gi] = f0_v[ni]

save_kw = {"lp29_f16": out.astype(np.float16), "dur_s": np.float32(n_tot / float(sr))}
if has_aux and vad is not None and f0_v is not None:
    save_kw["vad_f16"] = vad.astype(np.float16)
    save_kw["f0_voiced_f16"] = f0_v.astype(np.float16)
np.savez_compressed(out_npz, **save_kw)
sys.stdout.write(json.dumps({"ok": True, "frames": int(n_f)}))
"""


def run_w2vbert_posterior_worker(
    audio_path: str | Path,
    *,
    model_dir: str,
    python_executable: str = "",
    num_threads: int = 4,
    timeout_s: float = 600.0,
) -> W2vBertPosteriorBundle:
    """Extract 50 Hz singing CTC posteriors + VAD/F0 aux heads via isolated Python worker."""
    mdir = os.path.expanduser(model_dir.strip())
    if not mdir or not Path(mdir).is_dir():
        raise DeepcutsError(f"Phase 12.2 w2v-bert model directory not found: {mdir or '(empty)'}")
    py_exe = (
        os.path.expanduser(python_executable.strip())
        if python_executable.strip()
        else sys.executable
    )
    if not Path(py_exe).is_file():
        raise DeepcutsError(f"Phase 12.2 w2v-bert Python executable not found: {py_exe}")

    with tempfile.TemporaryDirectory(prefix="deepcuts_w2vbert_") as td:
        out_npz = Path(td) / "posteriors.npz"
        payload = {
            "audio_path": str(Path(audio_path)),
            "model_dir": mdir,
            "out_npz": str(out_npz),
            "num_threads": max(1, int(num_threads)),
        }
        proc = subprocess.run(
            [py_exe, "-c", _W2VBERT_WORKER_SCRIPT],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=max(30.0, float(timeout_s)),
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-1200:]
            raise DeepcutsError(
                f"Phase 12.2 w2v-bert worker failed (exit={proc.returncode}): {err_tail}"
            )
        if not out_npz.is_file():
            raise DeepcutsError("Phase 12.2 w2v-bert worker exited 0 without writing posteriors")
        with np.load(out_npz) as z:
            lp29 = z["lp29_f16"].astype(np.float32)
            dur_s = float(z["dur_s"]) if "dur_s" in z else (lp29.shape[0] * 0.02)
            frame_s = dur_s / max(1, int(lp29.shape[0]))
            vad = z["vad_f16"].astype(np.float32) if "vad_f16" in z else None
            f0_v = z["f0_voiced_f16"].astype(np.float32) if "f0_voiced_f16" in z else None
        return W2vBertPosteriorBundle(
            lp29=lp29,
            frame_s=frame_s,
            vad_prob=vad,
            f0_voiced=f0_v,
        )


__all__ = [
    "ConsensusMode",
    "Phase122ConsensusConfig",
    "Phase122ConsensusStats",
    "W2vBertPosteriorBundle",
    "W2vBertPosteriorRunner",
    "apply_phase122_vocable_collapse_guard",
    "apply_phase123_clean_stem_end_consensus",
    "apply_phase123_clean_stem_tail_trim",
    "apply_phase123_word_2of3_start_arb",
    "apply_phase124_anchored_crush_seam_rescue",
    "apply_phase126_singing_held_note_extender",
    "build_clean_stem_w2vbert_activity",
    "combine_phase122_consensus_spans",
    "debias_ctc_spans_independent_se",
    "debias_ctc_spans_to_primary",
    "decode_w2vbert_corridor_spans",
    "estimate_phase122_vocable_syllables",
    "is_phase122_strict_vowel_vocable",
    "is_phase126_sustainable_hold_word",
    "run_w2vbert_posterior_worker",
]
