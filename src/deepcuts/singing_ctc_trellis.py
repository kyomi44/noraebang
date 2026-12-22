"""Phase 9.1A: Singing-Aware 20ms CTC + Pitch/Harmonicity/Breath Viterbi Candidate Generator.

Attacks **Ceiling 1 (Candidate Generation Ceiling)** without extra GPU inference by decoding a
third orthogonal word-boundary & sustained-release candidate family directly over the 20 ms
(`50 Hz`) `TrackAcousticProfile` (`Wav2Vec2` character posteriors + `SwiftF0` pitch/voicing +
harmonicity/SBR + onset/flux/offset contours):

- Unlike speech-trained forced aligners (`Qwen3-ForcedAligner-0.6B`, `Cohere Transcribe Nano`),
  which treat inter-word `<blank>` frames symmetrically and truncate sustained singing notes right
  after the final character spike, this Viterbi decoder models an explicit 3-regime singing state
  topology per word `w_k`:
    1. `CHAR(k, j)` (`j = 0 .. L_k - 1`): Collapsed alphabetic character sequence with a consonant/
       formant attack bonus on `j = 0` (`onset_strength`, `articulatory_flux`, `word_changepoint`,
       `sibilant_ratio`) and silence starvation penalty below `breath_floor_db + 3.5`.
    2. `HOLD(k)`: Explicit singing vowel/sonorant sustain state scored continuously by harmonicity,
       SBR, voiced pitch stability, level above breath floor, and *absence* of foreign CTC phoneme
       emissions or sharp consonant re-attacks.
    3. `REST(k)`: Explicit inter-word / post-line breath & silence state scored by proximity to
       `breath_floor_db`, unvoiced decay, and `offset_release_score` transitions.

- Strictly domain-decoupled (`AGENTS.md` §4): strips all editorial punctuation and parentheses via
  `_ascii_alpha_key` and never inspects `role` or `audio_route`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from deepcuts.intra_phrase_fusion import (
    _ascii_alpha_key,
    _is_finite_valid_span,
    _is_polyphonic_line,
    _phonetic_compatible_hold_chars,
)
from deepcuts.models import Line

_SIBILANT_OR_PLOSIVE_INITIALS = frozenset("szcfvtkphjqx")


def _collapsed_ctc_chars(word_key: str, ctc_map: dict[str, Any]) -> list[str]:
    """Collapse adjacent duplicate characters (`'all'` -> `['a', 'l']`) per CTC topology."""
    out: list[str] = []
    for ch in word_key:
        if ch in ctc_map and (not out or out[-1] != ch):
            out.append(ch)
    return out


def generate_singing_ctc_viterbi_line(
    base_line: Line,
    profile: Any | None,
    *,
    prev_line_end_s: float = 0.0,
    next_line_start_s: float | None = None,
    guide_starts_s: list[float | None] | None = None,
    pad_before_s: float = 0.55,
    pad_after_s: float = 1.65,
    guide_sigma_s: float = 0.70,
    guide_weight: float = 0.45,
) -> Line | None:
    """Decode a singing-aware 20ms CTC + Pitch/Harmonicity/Breath Viterbi candidate for `base_line`.

    Returns `None` if `profile` lacks CTC posteriors, `base_line` is polyphonic/corrupt, or the
    local search window has insufficient frames for a monotonic alignment.
    """
    if profile is None or not base_line.words or _is_polyphonic_line(base_line):
        return None
    ctc_map: dict[str, list[float]] | None = getattr(profile, "ctc_char_log_posteriors", None)
    if not ctc_map:
        return None

    dur_total = float(profile.duration)
    fs = float(profile.frame_s)
    n_f = int(profile.num_frames)
    if not (math.isfinite(dur_total) and dur_total > 0.0 and fs > 0.0 and n_f >= 8):
        return None

    for w in base_line.words:
        if not _is_finite_valid_span(w.start, w.end, dur_total):
            return None

    m_words = len(base_line.words)
    b_s0 = float(base_line.words[0].start)  # type: ignore[arg-type]
    b_el = float(base_line.words[-1].end)  # type: ignore[arg-type]
    hard_lo = max(0.0, prev_line_end_s + 0.02)
    hard_hi = min(
        dur_total,
        (next_line_start_s - 0.02) if next_line_start_s is not None else dur_total,
    )
    win_lo = max(hard_lo, b_s0 - pad_before_s)
    win_hi = min(hard_hi, b_el + pad_after_s)
    if win_hi - win_lo < 0.12 * m_words:
        return None

    f_lo = max(0, min(n_f - 2, int(math.floor(win_lo / fs))))
    f_hi = max(f_lo + 2, min(n_f, int(math.ceil(win_hi / fs))))
    n_win = f_hi - f_lo

    word_chars: list[list[str]] = []
    word_keys: list[str] = []
    for w in base_line.words:
        wk = _ascii_alpha_key(w.text)
        chars = _collapsed_ctc_chars(wk, ctc_map)
        if not chars:
            # Non-alphabetic token (e.g. numeric "1" or symbol): fall back to single neutral token
            chars = [""]
        word_keys.append(wk)
        word_chars.append(chars)

    min_req_frames = sum(max(2, len(cs)) for cs in word_chars)
    if n_win < min_req_frames + 2:
        return None

    bfloor = float(profile.breath_floor_db)
    for req_arr in (
        profile.eff_db,
        profile.sbr_weights,
        profile.f0_voiced,
        profile.onset_strength,
        profile.offset_release_score,
        profile.articulatory_flux,
        profile.word_changepoint_score,
        profile.sibilant_ratio,
        profile.note_step_st,
    ):
        if len(req_arr) < f_hi:
            return None
    for ch_arr in ctc_map.values():
        if len(ch_arr) < f_hi:
            return None

    eff_db = np.asarray(profile.eff_db[f_lo:f_hi], dtype=np.float64)
    sbr_w = np.asarray(profile.sbr_weights[f_lo:f_hi], dtype=np.float64)
    harm_raw = getattr(profile, "harmonicity", None)
    harm = (
        np.asarray(harm_raw[f_lo:f_hi], dtype=np.float64)
        if (harm_raw and len(harm_raw) >= f_hi)
        else np.full(n_win, 0.65, dtype=np.float64)
    )
    f0_v = np.asarray(profile.f0_voiced[f_lo:f_hi], dtype=np.float64)
    ons = np.asarray(profile.onset_strength[f_lo:f_hi], dtype=np.float64)
    off_rel = np.asarray(profile.offset_release_score[f_lo:f_hi], dtype=np.float64)
    flux = np.asarray(profile.articulatory_flux[f_lo:f_hi], dtype=np.float64)
    w_cp = np.asarray(profile.word_changepoint_score[f_lo:f_hi], dtype=np.float64)
    sib = np.asarray(profile.sibilant_ratio[f_lo:f_hi], dtype=np.float64)
    step_st = np.asarray(profile.note_step_st[f_lo:f_hi], dtype=np.float64)

    snr_above_breath = np.clip((eff_db - bfloor) / 14.0, -0.5, 2.0)
    is_silent = eff_db < (bfloor + 3.5)

    # Pre-slice CTC character log-posteriors & probabilities over [f_lo:f_hi]
    alpha_keys = [ch for ch in ctc_map if len(ch) == 1 and ch.isalpha()]
    ctc_lp_mat = {
        ch: np.clip(np.asarray(ctc_map[ch][f_lo:f_hi], dtype=np.float64), -8.0, 0.0)
        for ch in alpha_keys
    }
    ctc_p_mat = {ch: np.exp(lp) for ch, lp in ctc_lp_mat.items()}

    # Build state list:
    # State 0: PRE_REST
    # For each word k in 0..m_words-1:
    #   CHAR(k, 0), ..., CHAR(k, L_k - 1)
    #   HOLD(k)
    #   REST(k)
    state_kinds: list[str] = ["PRE_REST"]
    state_word_idx: list[int] = [-1]
    word_first_char_state: list[int] = []
    word_last_char_state: list[int] = []
    word_hold_state: list[int] = []
    word_rest_state: list[int] = []

    emit_mat_rows: list[np.ndarray] = []
    # PRE_REST emission: favors quiet/unvoiced frames before singing starts
    rest_base_emit = (
        0.55 * (1.0 - np.clip((eff_db - (bfloor + 2.5)) / 10.0, 0.0, 1.4))
        + 0.35 * (1.0 - f0_v)
        - 0.65 * np.clip((eff_db - (bfloor + 11.0)) / 10.0, 0.0, 1.5) * f0_v
    )
    emit_mat_rows.append(rest_base_emit)

    onset_enter_bonus: dict[int, np.ndarray] = {}
    release_exit_bonus: dict[int, np.ndarray] = {}

    for k in range(m_words):
        wk = word_keys[k]
        chars = word_chars[k]
        compat = _phonetic_compatible_hold_chars(wk) if wk else set()
        foreign_mass = np.zeros(n_win, dtype=np.float64)
        compat_mass = np.zeros(n_win, dtype=np.float64)
        for ch, p_arr in ctc_p_mat.items():
            if ch in compat:
                compat_mass += p_arr
            else:
                foreign_mass += p_arr

        first_st = len(state_kinds)
        word_first_char_state.append(first_st)
        for ch in chars:
            state_kinds.append("CHAR")
            state_word_idx.append(k)
            if ch and ch in ctc_lp_mat:
                # Blend clipped CTC log-posterior with active vocal presence so multi-frame vowels
                # between spiky CTC emissions don't collapse to 1 frame
                lp_c = ctc_lp_mat[ch]
                # 3-frame local max smooths 20ms CTC spike alignment with acoustic frame
                lp_smooth = np.maximum(
                    lp_c,
                    0.5 * (np.roll(lp_c, 1) + np.roll(lp_c, -1)),
                )
                lp_smooth[0] = lp_c[0]
                lp_smooth[-1] = lp_c[-1]
                ch_emit = (
                    0.42 * np.maximum(lp_smooth, -4.2)
                    + 0.45 * np.clip(snr_above_breath, -0.4, 1.2)
                    + 0.25 * sbr_w
                    - 1.35 * is_silent.astype(np.float64)
                )
            else:
                ch_emit = (
                    0.45 * np.clip(snr_above_breath, -0.4, 1.2)
                    + 0.30 * sbr_w
                    - 1.20 * is_silent.astype(np.float64)
                )
            emit_mat_rows.append(ch_emit)
        last_st = len(state_kinds) - 1
        word_last_char_state.append(last_st)

        # Attack bonus on entering CHAR(k, 0) at frame t
        c0 = chars[0]
        is_sib = bool(c0 and c0 in _SIBILANT_OR_PLOSIVE_INITIALS)
        c0_peak = np.zeros(n_win, dtype=np.float64)
        if c0 and c0 in ctc_p_mat:
            p0 = ctc_p_mat[c0]
            for shift in (0, 1, 2):
                shifted = np.zeros(n_win, dtype=np.float64)
                if shift == 0:
                    shifted[:] = p0
                else:
                    shifted[:-shift] = p0[shift:]
                c0_peak = np.maximum(c0_peak, shifted)

        guide_t = (
            guide_starts_s[k]
            if (
                guide_starts_s is not None
                and k < len(guide_starts_s)
                and guide_starts_s[k] is not None
            )
            else float(base_line.words[k].start)  # type: ignore[arg-type]
        )
        frame_times = (f_lo + np.arange(n_win, dtype=np.float64)) * fs
        guide_pen = guide_weight * np.minimum(
            ((frame_times - float(guide_t)) / max(0.20, guide_sigma_s)) ** 2, 4.0
        )
        att_bonus = (
            1.45 * c0_peak
            + 0.85 * ons
            + 0.55 * flux
            + 0.45 * w_cp
            + (0.50 * sib if is_sib else 0.0)
            - 2.20 * is_silent.astype(np.float64)
            - guide_pen
        )
        onset_enter_bonus[first_st] = att_bonus

        # HOLD(k) state: sustained vowel / sonorant hold
        hold_st = len(state_kinds)
        word_hold_state.append(hold_st)
        state_kinds.append("HOLD")
        state_word_idx.append(k)
        hold_emit = (
            0.52 * f0_v * harm
            + 0.36 * sbr_w
            + 0.32 * np.clip(snr_above_breath, -0.5, 1.1)
            + 0.28 * np.minimum(compat_mass, 0.8)
            - 2.40 * np.maximum(0.0, foreign_mass - 0.16)
            - 1.65 * np.maximum(0.0, ons - 0.20)
            - 0.35 * np.maximum(0.0, step_st - 3.2)
            - 1.90 * is_silent.astype(np.float64)
        )
        emit_mat_rows.append(hold_emit)

        # REST(k) state: inter-word or post-line breath/silence release
        rest_st = len(state_kinds)
        word_rest_state.append(rest_st)
        state_kinds.append("REST")
        state_word_idx.append(k)
        emit_mat_rows.append(rest_base_emit)
        release_exit_bonus[rest_st] = 0.70 * off_rel + 0.35 * (1.0 - f0_v)

    n_states = len(state_kinds)
    emit_mat = np.vstack(emit_mat_rows)  # shape (n_states, n_win)

    # Precompute allowed predecessors for each state s:
    # - PRE_REST (0): from 0
    # - CHAR(k, 0):
    #     if k == 0: from PRE_REST (0) or self
    #     if k > 0: from CHAR(k-1, last), HOLD(k-1), REST(k-1), or self
    # - CHAR(k, j>0): from CHAR(k, j-1) or self
    # - HOLD(k): from CHAR(k, last) or self
    # - REST(k): from CHAR(k, last), HOLD(k), or self
    preds: list[list[tuple[int, bool]]] = [[] for _ in range(n_states)]
    # tuple is (prev_state, is_new_entry)
    preds[0] = [(0, False)]
    for k in range(m_words):
        fc = word_first_char_state[k]
        lc = word_last_char_state[k]
        hs = word_hold_state[k]
        rs = word_rest_state[k]
        if k == 0:
            preds[fc] = [(fc, False), (0, True)]
        else:
            prev_lc = word_last_char_state[k - 1]
            prev_hs = word_hold_state[k - 1]
            prev_rs = word_rest_state[k - 1]
            preds[fc] = [(fc, False), (prev_lc, True), (prev_hs, True), (prev_rs, True)]
        for st in range(fc + 1, lc + 1):
            preds[st] = [(st, False), (st - 1, True)]
        preds[hs] = [(hs, False), (lc, True)]
        preds[rs] = [(rs, False), (lc, True), (hs, True)]

    neg_inf = -1e15
    dp = np.full((n_states, n_win), neg_inf, dtype=np.float64)
    bt = np.full((n_states, n_win), -1, dtype=np.int32)

    # Initialize t = 0: can start in PRE_REST (0) or CHAR(0, 0)
    fc0 = word_first_char_state[0]
    dp[0, 0] = emit_mat[0, 0]
    dp[fc0, 0] = emit_mat[fc0, 0] + onset_enter_bonus[fc0][0]

    for t in range(1, n_win):
        for s in range(n_states):
            best_val = neg_inf
            best_p = -1
            em = emit_mat[s, t]
            att_b = onset_enter_bonus[s][t] if s in onset_enter_bonus else 0.0
            rel_b = release_exit_bonus[s][t] if s in release_exit_bonus else 0.0
            for p_st, is_entry in preds[s]:
                prev_v = dp[p_st, t - 1]
                if prev_v <= neg_inf * 0.5:
                    continue
                cand_v = prev_v + em
                if is_entry:
                    if s in onset_enter_bonus:
                        cand_v += att_b
                    elif s in release_exit_bonus:
                        cand_v += rel_b
                if cand_v > best_val:
                    best_val = cand_v
                    best_p = p_st
            dp[s, t] = best_val
            bt[s, t] = best_p

    # Valid terminal states at t = n_win - 1: CHAR(m-1, last), HOLD(m-1), REST(m-1)
    term_cands = [
        word_last_char_state[-1],
        word_hold_state[-1],
        word_rest_state[-1],
    ]
    best_end_st = max(term_cands, key=lambda s: dp[s, n_win - 1])
    if dp[best_end_st, n_win - 1] <= neg_inf * 0.5:
        return None

    path = [0] * n_win
    cur_s = best_end_st
    for t in range(n_win - 1, -1, -1):
        path[t] = cur_s
        cur_s = int(bt[cur_s, t]) if t > 0 else cur_s

    # Extract each word k's active singing span: frames assigned to CHAR(k, *) or HOLD(k) (NOT REST(k)!)
    # Phase 9.3C: Instead of rejecting an entire multi-word line when one word lacks CTC posterior
    # support and drifts onto a voiced pad, revert only the unsupported word(s) to baseline while
    # preserving all lexically corroborated words under strict monotonicity and voiced-pad safety.
    raw_ws: list[float] = []
    raw_we: list[float] = []
    pad_rejected: list[bool] = []
    base_peaks: list[float] = []
    for k in range(m_words):
        fc = word_first_char_state[k]
        hs = word_hold_state[k]
        active_frames = [t for t in range(n_win) if fc <= path[t] <= hs]
        if not active_frames:
            return None
        ws = round((f_lo + active_frames[0]) * fs, 3)
        we = round((f_lo + active_frames[-1] + 1) * fs, 3)
        raw_ws.append(ws)
        raw_we.append(we)

        real_chars = [ch for ch in word_chars[k] if ch and ch in ctc_p_mat]
        b_sk = float(base_line.words[k].start)  # type: ignore[arg-type]
        b_ek = float(base_line.words[k].end)  # type: ignore[arg-type]
        base_lo = max(0, int(math.floor((b_sk - 0.12) / fs)) - f_lo)
        base_hi = min(n_win, int(math.ceil((b_ek + 0.12) / fs)) - f_lo)
        base_peak = (
            max(float(np.max(ctc_p_mat[ch][base_lo:base_hi])) for ch in real_chars)
            if (real_chars and base_hi > base_lo)
            else 0.0
        )
        base_peaks.append(base_peak)
        bad_pad = False
        if real_chars and (abs(ws - b_sk) > 0.25 or abs(we - b_ek) > 0.35):
            dec_lo = max(0, active_frames[0] - 1)
            dec_hi = min(n_win, active_frames[-1] + 2)
            dec_peak = (
                max(float(np.max(ctc_p_mat[ch][dec_lo:dec_hi])) for ch in real_chars)
                if dec_hi > dec_lo
                else 0.0
            )
            if dec_peak < 0.05 and base_peak >= 0.18:
                bad_pad = True
        pad_rejected.append(bad_pad)

    if all(pad_rejected):
        return None

    cand_s = [
        float(base_line.words[k].start) if pad_rejected[k] else raw_ws[k]  # type: ignore[arg-type]
        for k in range(m_words)
    ]
    cand_e = [
        float(base_line.words[k].end) if pad_rejected[k] else raw_we[k]  # type: ignore[arg-type]
        for k in range(m_words)
    ]
    if any(pad_rejected):
        upper_bound = hard_hi
        for k in range(m_words - 1, -1, -1):
            if not pad_rejected[k]:
                if cand_s[k] + 0.05 > upper_bound + 1e-6:
                    return None
                cand_e[k] = min(cand_e[k], upper_bound)
                upper_bound = cand_s[k] - 0.01
            else:
                if cand_e[k] > upper_bound:
                    cand_e[k] = upper_bound
                if cand_s[k] > cand_e[k] - 0.05:
                    cand_s[k] = cand_e[k] - 0.05
                upper_bound = cand_s[k] - 0.01

    out_line = base_line.model_copy(deep=True)
    prev_end_t = hard_lo - 0.02
    for k in range(m_words):
        ws = round(max(cand_s[k], round(prev_end_t, 3)), 3)
        we = round(cand_e[k], 3)
        if we < ws + 0.05:
            we = round(min(hard_hi, ws + 0.05), 3)
        if k + 1 < m_words and not pad_rejected[k + 1]:
            we = min(we, round(cand_s[k + 1] - 0.01, 3))
        if we < ws + 0.05 - 1e-6 or we <= ws + 1e-6 or we > hard_hi + 0.02 + 1e-6:
            return None

        # Re-verify voiced-pad safety after any monotonic clamping
        real_chars = [ch for ch in word_chars[k] if ch and ch in ctc_p_mat]
        b_sk = float(base_line.words[k].start)  # type: ignore[arg-type]
        b_ek = float(base_line.words[k].end)  # type: ignore[arg-type]
        if real_chars and (abs(ws - b_sk) > 0.25 or abs(we - b_ek) > 0.35):
            dec_lo = max(0, int(math.floor(ws / fs)) - 1 - f_lo)
            dec_hi = min(n_win, int(math.ceil(we / fs)) + 1 - f_lo)
            dec_peak = (
                max(float(np.max(ctc_p_mat[ch][dec_lo:dec_hi])) for ch in real_chars)
                if dec_hi > dec_lo
                else 0.0
            )
            if dec_peak < 0.05 and base_peaks[k] >= 0.18:
                return None

        out_line.words[k].start = ws
        out_line.words[k].end = we
        out_line.words[k].curve = None
        prev_end_t = we

    return out_line


def generate_singing_ctc_viterbi_song(
    base_lines: list[Line],
    profile: Any | None,
    *,
    asr_cues: list[list[float | None]] | None = None,
) -> list[Line]:
    """Generate singing-aware CTC+Pitch Viterbi candidate lines across a full song."""
    out: list[Line] = []
    if not base_lines or profile is None:
        return [ln.model_copy(deep=True) for ln in base_lines]

    dur_total = float(profile.duration)
    n_lines = len(base_lines)
    for li, bln in enumerate(base_lines):
        prev_e = (
            max(
                (
                    float(w.end)  # type: ignore[arg-type]
                    for w in out[li - 1].words
                    if _is_finite_valid_span(w.start, w.end, dur_total)
                ),
                default=0.0,
            )
            if li > 0
            else 0.0
        )
        next_s = (
            min(
                (
                    float(w.start)  # type: ignore[arg-type]
                    for w in base_lines[li + 1].words
                    if _is_finite_valid_span(w.start, w.end, dur_total)
                ),
                default=dur_total,
            )
            if li + 1 < n_lines
            else dur_total
        )
        guides = asr_cues[li] if (asr_cues is not None and li < len(asr_cues)) else None
        cand = generate_singing_ctc_viterbi_line(
            bln,
            profile,
            prev_line_end_s=prev_e,
            next_line_start_s=next_s,
            guide_starts_s=guides,
        )
        out.append(cand if cand is not None else bln.model_copy(deep=True))
    return out
