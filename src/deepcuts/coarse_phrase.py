"""Phase 5.1B (`P1B`): Independent Coarse Phrase Alignment for Anchor-Free & High-Drift Songs.

Generates genuinely independent coarse phrase-placement hypotheses (`source='coarse_phrase'`,
`base_origin='coarse'`) capable of moving mis-anchored lines by `0.5s .. 20.0s+` without LRC
timestamp hints:
1. **Global Monotonic Phrase-to-Vocal-Island Sequence DP (`_solve_global_phrase_island_alignment`):**
   Segments the `20 ms` `TrackAcousticProfile` into bleed-filtered sung phrase units, splits
   multi-phrase breath groups at internal energy/pitch resets, and solves a global monotonic
   `1-to-k` / `r-to-1` sequence DP conserving high-SBR voiced energy and syllable duration priors.
2. **Bidirectional Whole-Phrase Island Hopping (`_generate_bidirectional_phrase_hop_candidates`):**
   Recovers both *forward* (early-placed lines latching onto pre-entrance breath/bleed) and
   *backward* (late-placed multi-word lexical lines skipped by `4.1B`'s single-word gap cap)
   whole-phrase shifts onto uncovered voiced vocal islands, distributing word boundaries via
   melisma-guarded articulatory change-point DP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from deepcuts.acoustic_signals import (
    TrackAcousticProfile,
    estimate_adaptive_syllable_duration_s,
)
from deepcuts.evals import _est_word_syllables
from deepcuts.models import Line
from deepcuts.stages.align.matching import is_nonlexical_word

_SIBILANT_PREFIXES = ("sh", "ch", "th", "st", "sp", "sk", "sl", "sw", "s", "z", "f", "h")
_PLOSIVE_PREFIXES = ("t", "p", "k", "b", "d", "g", "c")


@dataclass(frozen=True)
class VocalPhraseUnit:
    """One contiguous, bleed-filtered sung phrase unit `[start_s, end_s]`."""

    start_s: float
    end_s: float
    voiced_sbr_s: float
    mean_sbr: float
    peak_db: float
    attack_strength: float


def _timed_idxs(ln: Line) -> list[int]:
    return [i for i, w in enumerate(ln.words) if w.start is not None and w.end is not None]


def _bounds(ln: Line) -> tuple[float, float]:
    idxs = _timed_idxs(ln)
    if not idxs:
        return (0.0, 0.0)
    return (float(ln.words[idxs[0]].start), float(ln.words[idxs[-1]].end))  # type: ignore[arg-type]


def _line_syllables(ln: Line) -> int:
    return max(1, sum(max(1, _est_word_syllables(w.text)) for w in ln.words))


def extract_sung_phrase_units(
    profile: TrackAcousticProfile,
    *,
    min_gap_s: float = 0.24,
    min_unit_dur_s: float = 0.22,
    max_unit_dur_s: float = 4.60,
) -> list[VocalPhraseUnit]:
    """Segment `profile` into clean sung phrase units, rejecting accompaniment bleed and
    subdividing oversized multi-phrase breath groups at internal breath dips + pitch resets.
    """
    n_f = profile.num_frames
    if n_f < 10:
        return []

    min_gap_f = max(2, int(round(min_gap_s / profile.frame_s)))
    min_dur_f = max(3, int(round(min_unit_dur_s / profile.frame_s)))
    max_dur_f = max(20, int(round(max_unit_dur_s / profile.frame_s)))

    mask: list[bool] = []
    for f in range(n_f):
        sung = (
            profile.eff_db[f] >= profile.breath_floor_db - 1.5
            and profile.sbr_weights[f] >= 0.34
            and profile.cross_stem_coherence[f] <= 0.74
            and (
                profile.active[f]
                or profile.f0_voiced[f]
                or profile.eff_db[f] >= profile.loud_floor_db - 0.5
            )
        )
        mask.append(sung)

    runs: list[tuple[int, int]] = []
    i = 0
    while i < n_f:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n_f and mask[j]:
            j += 1
        runs.append((i, j))
        i = j

    if not runs:
        return []

    merged: list[tuple[int, int]] = [runs[0]]
    for a, b in runs[1:]:
        pa, pb = merged[-1]
        gap_f = a - pb
        min_gap_db = min(profile.eff_db[pb:a]) if a > pb else profile.loud_floor_db
        if gap_f < min_gap_f and min_gap_db > profile.breath_floor_db - 5.0:
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))

    # Subdivide long continuous spans (`> max_unit_dur_s`) at clearest internal breath/onset resets
    split_spans: list[tuple[int, int]] = []
    min_piece_f = max(12, int(round(1.35 / profile.frame_s)))
    for a, b in merged:
        if b - a < min_dur_f:
            continue
        cur_a = a
        while b - cur_a > max_dur_f:
            s_lo = cur_a + min_piece_f
            s_hi = min(b - min_piece_f, cur_a + max_dur_f)
            if s_hi <= s_lo:
                break
            # Prefer a local energy dip immediately followed by a strong vocal onset/change-point
            best_f = max(
                range(s_lo, s_hi + 1),
                key=lambda f: (
                    0.85 * profile.onset_strength[f]
                    + 0.60 * profile.word_changepoint_score[f]
                    - 0.08 * (profile.eff_db[max(cur_a, f - 2)] - profile.breath_floor_db)
                    - 0.65 * profile.melisma_score[f]
                ),
            )
            split_spans.append((cur_a, best_f))
            cur_a = best_f
        if b - cur_a >= min_dur_f:
            split_spans.append((cur_a, b))

    units: list[VocalPhraseUnit] = []
    for a, b in split_spans:
        dur_f = b - a
        if dur_f < min_dur_f:
            continue
        pk = max(profile.eff_db[a:b])
        mean_sbr = sum(profile.sbr_weights[a:b]) / dur_f
        mean_coh = sum(profile.cross_stem_coherence[a:b]) / dur_f
        v_frac = sum(1 for f in range(a, b) if profile.f0_voiced[f]) / dur_f
        if pk < profile.loud_floor_db - 2.5:
            continue
        if (mean_sbr < 0.36 and v_frac < 0.22) or (mean_coh > 0.68 and v_frac < 0.22):
            continue

        # Trim faint leading breath before crisp entrance
        s_f = a
        while s_f < b - 2 and profile.eff_db[s_f] < profile.breath_floor_db + 0.5:
            s_f += 1
        if s_f > a and profile.onset_strength[s_f] < profile.onset_strength[s_f - 1]:
            s_f -= 1

        v_sbr_s = sum(
            profile.frame_s * profile.sbr_weights[f]
            for f in range(s_f, b)
            if profile.eff_db[f] >= profile.breath_floor_db
        )
        att = (
            max(profile.onset_strength[max(0, s_f - 1) : min(n_f, s_f + 3)])
            + 0.40 * profile.word_changepoint_score[min(n_f - 1, s_f)]
        )
        units.append(
            VocalPhraseUnit(
                start_s=round(s_f * profile.frame_s, 3),
                end_s=round(b * profile.frame_s, 3),
                voiced_sbr_s=round(v_sbr_s, 3),
                mean_sbr=round(mean_sbr, 3),
                peak_db=round(pk, 2),
                attack_strength=round(att, 3),
            )
        )
    return units


def align_words_inside_span_dp(
    base_line: Line,
    span_lo_s: float,
    span_hi_s: float,
    profile: TrackAcousticProfile,
    tau_syl_s: float,
) -> Line | None:
    """Place all timed words of `base_line` across `[span_lo_s, span_hi_s]` via intra-phrase
    articulatory change-point & syllable-ratio dynamic programming.
    """
    from deepcuts.candidates import _clone_with_boundaries

    idxs = _timed_idxs(base_line)
    if not idxs:
        return None
    m = len(idxs)
    n_f = profile.num_frames
    if n_f < 4 or span_hi_s <= span_lo_s + 0.05 * m:
        return None

    # Snap phrase entrance `s0` near `span_lo_s` (`-40ms .. +240ms`) to sharpest vocal attack
    f_lo = max(0, min(n_f - 2, profile.frame_at(span_lo_s)))
    f_hi = max(f_lo + m, min(n_f, profile.frame_at(span_hi_s)))

    w0_clean = "".join(ch for ch in base_line.words[idxs[0]].text.lower() if ch.isalpha())
    ent_lo = max(0, f_lo - 2)
    ent_hi = min(f_hi - m, f_lo + int(round(0.22 / profile.frame_s)))
    best_s0_f = f_lo
    best_s0_sc = -1e9
    for f in range(ent_lo, max(ent_lo, ent_hi) + 1):
        if profile.eff_db[min(n_f - 1, f + 1)] < profile.breath_floor_db - 2.0:
            continue
        sc = (
            profile.onset_strength[f]
            + 0.45 * profile.word_changepoint_score[f]
            - 0.08 * abs(f - f_lo)
        )
        if w0_clean.startswith(_SIBILANT_PREFIXES):
            sc += 0.70 * profile.sibilant_ratio[f]
        if sc > best_s0_sc:
            best_s0_sc = sc
            best_s0_f = f
    if (
        w0_clean.startswith(_PLOSIVE_PREFIXES)
        and best_s0_f > 0
        and profile.eff_db[best_s0_f - 1] >= profile.breath_floor_db - 1.5
        and profile.eff_db[best_s0_f - 1] - profile.eff_db[max(0, best_s0_f - 2)] >= 2.2
    ):
        best_s0_f -= 1

    # Trim trailing dead silence at `f_hi` while capping excessive multi-second single-word stretch
    syls = [max(1, _est_word_syllables(base_line.words[wi].text)) for wi in idxs]
    tot_syl = sum(syls)
    max_reasonable_f = best_s0_f + max(
        int(round(1.6 / profile.frame_s)),
        int(round((tot_syl * tau_syl_s * 2.6 + 1.4) / profile.frame_s)),
    )
    f_end = min(f_hi, max_reasonable_f)
    while f_end > best_s0_f + m * 2 and profile.eff_db[f_end - 1] < profile.breath_floor_db - 2.5:
        f_end -= 1

    s0_s = round(best_s0_f * profile.frame_s, 3)
    e_end_s = round(max(s0_s + 0.06 * m, f_end * profile.frame_s), 3)
    if m == 1:
        return _clone_with_boundaries(
            base_line, [s0_s], [e_end_s], provenance_tag="cand_coarse_phrase"
        )

    # Multi-word intra-span boundary DP (`m - 1` internal boundaries across `[best_s0_f .. f_end]`)
    span_f = max(m * 2, f_end - best_s0_f)
    min_step_f = max(2, min(4, span_f // (m + 1)))

    # Precompute frame boundary transition quality `b_score[f]`
    b_scores: list[list[float]] = []
    for k in range(1, m):
        wk_clean = "".join(ch for ch in base_line.words[idxs[k]].text.lower() if ch.isalpha())
        wants_sib = wk_clean.startswith(_SIBILANT_PREFIXES)
        row_b = [0.0] * (span_f + 1)
        for rel_f in range(1, span_f):
            af = min(n_f - 1, best_s0_f + rel_f)
            mel_pen = 0.85 * profile.melisma_score[af]
            sc = (
                0.75 * profile.word_changepoint_score[af]
                + 0.65 * profile.onset_strength[af] * profile.sbr_weights[af]
                + (0.65 * profile.sibilant_ratio[af] if wants_sib else 0.0)
                - mel_pen
            )
            row_b[rel_f] = sc
        b_scores.append(row_b)

    exp_durs_f = [max(min_step_f, (syls[k] / tot_syl) * span_f) for k in range(m)]

    neg_inf = -1e15
    # `dp[k][rel_f]`: best score placing word `k` (`k = 1..m-1`) onset at `best_s0_f + rel_f`
    dp = [[neg_inf] * (span_f + 1) for _ in range(m)]
    bp = [[0] * (span_f + 1) for _ in range(m)]
    dp[0][0] = 0.0

    for k in range(1, m):
        lo_rf = k * min_step_f
        hi_rf = span_f - (m - k) * min_step_f
        exp_prev = exp_durs_f[k - 1]
        bs_row = b_scores[k - 1]
        for rf in range(lo_rf, hi_rf + 1):
            p_lo = (k - 1) * min_step_f if k > 1 else 0
            p_hi = 0 if k == 1 else (rf - min_step_f)
            best_v = neg_inf
            best_p = p_lo
            for pf in range(p_lo, p_hi + 1):
                if dp[k - 1][pf] <= neg_inf * 0.5:
                    continue
                dur_f = rf - pf
                ratio = dur_f / max(1.0, exp_prev)
                dur_cost = 0.95 * (math.log(max(0.15, ratio)) ** 2)
                v = dp[k - 1][pf] + bs_row[rf] - dur_cost
                if k == m - 1:
                    # Include final word duration plausibility
                    last_dur = span_f - rf
                    l_ratio = last_dur / max(1.0, exp_durs_f[m - 1])
                    # Final word in a sung phrase can naturally hold longer than interior words
                    l_cost = (
                        0.85 * (math.log(max(0.15, l_ratio)) ** 2)
                        if l_ratio < 1.0
                        else 0.30 * (math.log(min(5.0, l_ratio)) ** 2)
                    )
                    v -= l_cost
                if v > best_v:
                    best_v = v
                    best_p = pf
            dp[k][rf] = best_v
            bp[k][rf] = best_p

    last_lo = (m - 1) * min_step_f
    last_hi = span_f - min_step_f
    if last_hi < last_lo:
        step_s = (e_end_s - s0_s) / m
        starts = [round(s0_s + k * step_s, 3) for k in range(m)]
        ends = [round(s0_s + (k + 1) * step_s, 3) for k in range(m)]
        return _clone_with_boundaries(base_line, starts, ends, provenance_tag="cand_coarse_phrase")

    best_last_rf = max(range(last_lo, last_hi + 1), key=lambda rf: dp[m - 1][rf])
    rel_onsets = [0] * m
    cur_rf = best_last_rf
    for k in range(m - 1, 0, -1):
        rel_onsets[k] = cur_rf
        cur_rf = bp[k][cur_rf]
    rel_onsets[0] = 0

    starts = [round((best_s0_f + rf) * profile.frame_s, 3) for rf in rel_onsets]
    ends: list[float] = []
    for k in range(m - 1):
        # Trim inter-word breath canyon if a deep quiet dip sits before `starts[k + 1]`
        fa = best_s0_f + rel_onsets[k] + 2
        fb = best_s0_f + rel_onsets[k + 1]
        end_f = fb
        if fb - fa >= 6:
            for f in range(fa, fb):
                if profile.eff_db[min(n_f - 1, f)] < profile.breath_floor_db - 4.0:
                    end_f = f
                    break
        ends.append(round(max(starts[k] + 0.06, end_f * profile.frame_s), 3))
    ends.append(e_end_s)
    return _clone_with_boundaries(base_line, starts, ends, provenance_tag="cand_coarse_phrase")


def _solve_global_phrase_island_alignment(
    base_lines: list[Line],
    units: list[VocalPhraseUnit],
    tau_syl_s: float,
) -> list[tuple[float, float, float] | None]:
    """Global monotonic sequence DP mapping `L` lyric lines onto `M` vocal phrase units.

    Allows:
    - `1` line -> `1..3` contiguous phrase units (`[u .. u + k - 1]`)
    - `2..3` consecutive lines sharing `1` multi-phrase unit `U_u` (partitioned by syllable share)
    while penalizing skipped high-SBR vocal units (`vocal energy conservation`).
    """
    n_lines = len(base_lines)
    n_units = len(units)
    if n_lines == 0 or n_units == 0:
        return [None] * n_lines

    syls = [_line_syllables(ln) for ln in base_lines]
    cold_s0 = [_bounds(ln)[0] for ln in base_lines]
    unit_v_prefix = [0.0] * (n_units + 1)
    for u in range(n_units):
        unit_v_prefix[u + 1] = unit_v_prefix[u] + units[u].voiced_sbr_s

    def _skipped_vocal_cost(u_from_excl: int, u_to_excl: int) -> float:
        if u_to_excl <= u_from_excl:
            return 0.0
        skipped_s = unit_v_prefix[u_to_excl] - unit_v_prefix[u_from_excl]
        return 1.15 * skipped_s

    def _span_fit_score(
        tot_syl: int,
        u_a: int,
        u_b: int,
        ref_cold_s: float,
    ) -> float:
        span_s0 = units[u_a].start_s
        span_e1 = units[u_b].end_s
        span_dur = max(0.12, span_e1 - span_s0)
        voiced_s = max(0.08, unit_v_prefix[u_b + 1] - unit_v_prefix[u_a])
        internal_gap_s = max(
            0.0, span_dur - sum(units[q].end_s - units[q].start_s for q in range(u_a, u_b + 1))
        )
        if internal_gap_s > 2.20:
            return -1e9
        exp_s = max(0.28, tot_syl * tau_syl_s)
        ratio = voiced_s / exp_s
        dur_pen = 1.35 * (math.log(max(0.12, min(8.0, ratio))) ** 2)
        gap_pen = 0.55 * internal_gap_s
        att_bonus = 0.32 * min(1.8, units[u_a].attack_strength) + 0.45 * units[u_a].mean_sbr
        # Very gentle chronological tie-breaker so identical choruses don't swap across the whole song
        drift_pen = 0.035 * min(25.0, abs(span_s0 - ref_cold_s))
        return 2.0 + att_bonus - dur_pen - gap_pen - drift_pen

    neg_inf = -1e15
    # `dp[i][u]`: best score after aligning lines `0 .. i-1` using a prefix of units `0 .. u-1`
    dp = [[neg_inf] * (n_units + 1) for _ in range(n_lines + 1)]
    # Backpointer `(prev_i, prev_u, mode_code)`
    bp: list[list[tuple[int, int, str] | None]] = [
        [None] * (n_units + 1) for _ in range(n_lines + 1)
    ]

    for u in range(n_units + 1):
        dp[0][u] = -_skipped_vocal_cost(0, u)

    for i in range(n_lines):
        for u_prev in range(n_units):
            base_v = dp[i][u_prev]
            if base_v <= neg_inf * 0.5:
                continue
            # Allow skipping up to 4 noisy/ad-lib units before placing line `i` at `u_a`
            max_ua = min(n_units, u_prev + 5)
            for u_a in range(u_prev, max_ua):
                skip_pen = _skipped_vocal_cost(u_prev, u_a)

                # Transition A: 1 line `i` -> `1..3` contiguous units `u_a .. u_b`
                for k_u in (1, 2, 3):
                    u_b = u_a + k_u - 1
                    if u_b >= n_units:
                        break
                    sc = _span_fit_score(syls[i], u_a, u_b, cold_s0[i])
                    if sc <= -1e8:
                        continue
                    cand_v = base_v - skip_pen + sc
                    if cand_v > dp[i + 1][u_b + 1]:
                        dp[i + 1][u_b + 1] = cand_v
                        bp[i + 1][u_b + 1] = (i, u_prev, f"1:{u_a}:{u_b}")

                # Transition B: `r in (2, 3)` consecutive lines sharing single long unit `u_a`
                u_dur = units[u_a].end_s - units[u_a].start_s
                if u_dur >= 1.40:
                    for r_lns in (2, 3):
                        if i + r_lns > n_lines:
                            break
                        comb_syl = sum(syls[i : i + r_lns])
                        sc_r = _span_fit_score(comb_syl, u_a, u_a, cold_s0[i]) * r_lns - 0.25 * (
                            r_lns - 1
                        )
                        cand_vr = base_v - skip_pen + sc_r
                        if cand_vr > dp[i + r_lns][u_a + 1]:
                            dp[i + r_lns][u_a + 1] = cand_vr
                            bp[i + r_lns][u_a + 1] = (i, u_prev, f"R{r_lns}:{u_a}")

    # Pick best terminal unit `u_end`, penalizing uncovered trailing vocal units
    best_u_end = -1
    best_final_v = neg_inf
    for u_end in range(1, n_units + 1):
        if dp[n_lines][u_end] <= neg_inf * 0.5:
            continue
        v_fin = dp[n_lines][u_end] - _skipped_vocal_cost(u_end, n_units)
        if v_fin > best_final_v:
            best_final_v = v_fin
            best_u_end = u_end

    if best_u_end < 0:
        return [None] * n_lines

    placements: list[tuple[float, float, float] | None] = [None] * n_lines
    ci, cu = n_lines, best_u_end
    while ci > 0 and cu > 0:
        step = bp[ci][cu]
        if step is None:
            break
        pi, pu, code = step
        if code.startswith("1:"):
            _, ua_s, ub_s = code.split(":")
            ua, ub = int(ua_s), int(ub_s)
            conf = min(
                2.0, max(0.35, 0.55 + 0.55 * units[ua].mean_sbr + 0.20 * units[ua].attack_strength)
            )
            placements[pi] = (units[ua].start_s, units[ub].end_s, round(conf, 4))
        elif code.startswith("R"):
            r_s, ua_s = code[1:].split(":")
            r_cnt, ua = int(r_s), int(ua_s)
            u_s0, u_e1 = units[ua].start_s, units[ua].end_s
            u_span = max(0.20, u_e1 - u_s0)
            sub_syls = syls[pi : pi + r_cnt]
            tot_sub = max(1, sum(sub_syls))
            cum = 0
            conf = min(1.8, max(0.35, 0.50 + 0.50 * units[ua].mean_sbr))
            for off in range(r_cnt):
                frac_a = cum / tot_sub
                cum += sub_syls[off]
                frac_b = cum / tot_sub
                placements[pi + off] = (
                    round(u_s0 + frac_a * u_span, 3),
                    round(u_s0 + frac_b * u_span - (0.02 if off < r_cnt - 1 else 0.0), 3),
                    round(conf, 4),
                )
        ci, cu = pi, pu

    return placements


_SIBILANT_CODAS = ("sh", "ch", "th", "ce", "se", "ze", "ss", "s", "z", "x", "f")
_CONSONANT_ONSETS = ("m", "n", "p", "t", "k", "b", "d", "g", "c", "l", "r", "w", "y", "j", "v", "q")
_VOWEL_CHARS = set("aeiouy")


@dataclass(frozen=True)
class PhoneticSpanVerification:
    """Independent acoustic-phonetic, sequential trajectory, CTC posterior & cross-stem summary for a timed `Line`."""

    voiced_word_coverage: float
    mean_sbr: float
    mean_coherence: float
    voiced_f0_fraction: float
    manner_articulation_score: float
    syllable_nucleus_agreement: float
    error_silence_canyons: int
    composite_score: float
    phonetic_sequence_score: float = 0.5
    neural_ctc_score: float | None = None


def _sigmoid_clamped(x: float) -> float:
    if x >= 12.0:
        return 1.0
    if x <= -12.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _word_broad_phoneme_segments(raw_text: str) -> list[int]:
    """Map alphabetic text into ordered 4-class broad articulatory segments (role/parenthesis invariant):
    `0` = `SIB` (high-freq fricative), `1` = `STOP` (plosive/affricate),
    `2` = `OPEN_V` (high-F1 open/mid vowel), `3` = `CLOSE_N` (low-F1 close vowel / nasal / sonorant).
    """
    alpha = "".join(ch for ch in raw_text.lower() if ch.isalpha())
    if not alpha:
        return []
    segs: list[int] = []
    i = 0
    n = len(alpha)
    while i < n:
        two = alpha[i : i + 2]
        if two in ("sh", "ch", "th", "ph", "ss"):
            segs.append(0)
            i += 2
            continue
        if two in ("ee", "oo", "ea", "ng", "ll", "mm", "nn"):
            segs.append(3)
            i += 2
            continue
        if two in ("ar", "or", "aw", "ow", "ou", "aa", "ah", "oh", "ai", "ay"):
            segs.append(2)
            i += 2
            continue
        ch = alpha[i]
        nxt = alpha[i + 1] if i + 1 < n else ""
        is_open_i = ch == "i" and (
            alpha[i : i + 3] == "igh" or (i + 2 < n and nxt not in "aeiou" and alpha[i + 2] == "e")
        )
        is_open_u = ch == "u" and i > 0 and i + 1 < n and nxt not in "aeiouw"
        if ch in "szxf" or (ch == "c" and nxt in "eiy"):
            segs.append(0)
        elif ch in "ptkbdgqj" or ch == "c":
            segs.append(1)
        elif ch in "ao" or is_open_i or is_open_u:
            segs.append(2)
        else:
            segs.append(3)
        i += 1
    # Collapse consecutive identical broad classes so duration allocation reflects distinct gestures
    dedup: list[int] = []
    for c in segs:
        if not dedup or dedup[-1] != c:
            dedup.append(c)
    return dedup


def _compute_phonetic_trajectory_agreement(
    line: Line,
    idxs: list[int],
    profile: TrackAcousticProfile,
) -> float:
    """Compare expected 4-class broad-phoneme sequence across `line` against observed 20ms
    spectral-band (`F1`/`F2`), sibilant, harmonicity, and articulatory-flux trajectories.
    """
    n_f = profile.num_frames
    exp_seq: list[tuple[float, float, float, float]] = []
    obs_seq: list[tuple[float, float, float, float]] = []

    for wi in idxs:
        w = line.words[wi]
        wa = profile.frame_at(float(w.start))  # type: ignore[arg-type]
        wb = max(wa + 1, min(n_f, profile.frame_at(float(w.end))))  # type: ignore[arg-type]
        segs = _word_broad_phoneme_segments(w.text)
        if not segs:
            continue
        # Weight vowels heavier in sustained singing frames than brief onset consonants
        weights = [0.55 if c in (0, 1) else 1.35 for c in segs]
        tot_w = sum(weights)
        cum: list[float] = []
        acc = 0.0
        for wt in weights:
            acc += wt / tot_w
            cum.append(acc)

        dur_f = max(1, wb - wa)
        for rel_f in range(dur_f):
            f = min(n_f - 1, wa + rel_f)
            pos = (rel_f + 0.5) / dur_f
            seg_idx = 0
            while seg_idx < len(cum) - 1 and pos > cum[seg_idx]:
                seg_idx += 1
            cls_id = segs[seg_idx]
            e_vec = (
                1.0 if cls_id == 0 else 0.0,
                1.0 if cls_id == 1 else 0.0,
                1.0 if cls_id == 2 else 0.0,
                1.0 if cls_id == 3 else 0.0,
            )
            exp_seq.append(e_vec)

            sib_v = min(
                1.0, (profile.sibilant_ratio[f] if f < len(profile.sibilant_ratio) else 0.0) / 0.25
            )
            harm_v = profile.harmonicity[f] if f < len(profile.harmonicity) else 0.5
            flux_v = profile.articulatory_flux[f] if f < len(profile.articulatory_flux) else 0.0
            stop_v = min(1.0, max(0.0, 0.58 * flux_v + 0.42 * max(0.0, 0.85 - harm_v)))
            if f < len(profile.band_db) and len(profile.band_db[f]) >= 5:
                b1 = profile.band_db[f][1]  # 220-480 Hz (low F1 / nasal murmur)
                b2 = profile.band_db[f][2]  # 480-950 Hz (open vowel F1)
                b3 = profile.band_db[f][3]  # 950-1650 Hz (open/mid F1-F2)
                b4 = profile.band_db[f][4]  # 1650-2700 Hz (front F2)
                open_v = _sigmoid_clamped(((0.7 * b2 + 0.3 * b3) - b1 - 0.5) / 4.2) * (
                    0.30 + 0.70 * harm_v
                )
                close_v = _sigmoid_clamped(((0.65 * b1 + 0.35 * b4) - b2 + 1.0) / 4.2) * (
                    0.30 + 0.70 * harm_v
                )
            else:
                open_v = 0.5 * harm_v
                close_v = 0.5 * harm_v
            aud_gate = (
                1.0 if profile.eff_db[f] >= profile.breath_floor_db - 2.0 else 0.20
            ) * profile.sbr_weights[f]
            obs_seq.append(
                (
                    sib_v * max(0.35, profile.sbr_weights[f]),
                    stop_v * max(0.35, profile.sbr_weights[f]),
                    open_v * aud_gate,
                    close_v * aud_gate,
                )
            )

    m_frames = len(exp_seq)
    if m_frames < 3:
        return 0.5

    # 1) Class-balanced phonetic realization across every phoneme class expected in `line`
    class_realizations: list[float] = []
    for c in range(4):
        c_vals = [obs_seq[t][c] for t in range(m_frames) if exp_seq[t][c] > 0.5]
        if c_vals:
            class_realizations.append(min(1.0, (sum(c_vals) / len(c_vals)) / 0.48))
    pos_match = sum(class_realizations) / len(class_realizations) if class_realizations else 0.5

    # 2) Centered temporal trajectory correlation across channels with genuine phonetic transitions
    corrs: list[float] = []
    for c in range(4):
        ec = [exp_seq[t][c] for t in range(m_frames)]
        em = sum(ec) / m_frames
        ev = [v - em for v in ec]
        e_norm = math.sqrt(sum(v * v for v in ev))
        if e_norm < 0.35:
            continue
        oc = [obs_seq[t][c] for t in range(m_frames)]
        om = sum(oc) / m_frames
        ov = [v - om for v in oc]
        o_norm = math.sqrt(sum(v * v for v in ov))
        if o_norm < 1e-4:
            corrs.append(-0.35)
        else:
            r = sum(a * b for a, b in zip(ev, ov, strict=True)) / (e_norm * o_norm)
            corrs.append(max(-1.0, min(1.0, r)))

    seq_corr_01 = (0.5 * (sum(corrs) / len(corrs) + 1.0)) if corrs else pos_match
    return max(0.0, min(1.0, 0.55 * pos_match + 0.45 * seq_corr_01))


def _logaddexp2(a: float, b: float, neg_inf: float = -1e12) -> float:
    if a <= neg_inf * 0.5:
        return b if b > neg_inf * 0.5 else neg_inf
    if b <= neg_inf * 0.5:
        return a
    hi = a if a >= b else b
    lo = b if a >= b else a
    diff = lo - hi
    return hi if diff < -36.0 else (hi + math.log1p(math.exp(diff)))


def _logaddexp3(a: float, b: float, c: float, neg_inf: float = -1e12) -> float:
    return _logaddexp2(_logaddexp2(a, b, neg_inf), c, neg_inf)


def compute_ctc_span_character_posterior(
    line: Line,
    ctc_char_log_posteriors: dict[str, list[float]],
    frame_s: float,
) -> float | None:
    """Compute exact Graves (2006) `2M + 1` CTC character-alignment posterior (`[0, 1]`) for `line`.

    Guarantees:
    1. Exact `2M + 1` expanded state lattice `[<blank>, c_0, <blank>, ..., c_{M-1}, <blank>]` with
       mandatory `<blank>` separation between identical consecutive characters (`chars[k] == chars[k-1]`).
    2. Returns `0.0` whenever `span_f < M + n_repeats` (physically impossible CTC span).
    3. Strict unit `1.0` per-frame probability conservation (`sum_v P(v | t) <= 1.0`, `P(<blank> | t) < 1`)
       and strict terminal boundary enforcement in `{2M, 2M - 1}` at `t = span_f - 1`, normalized by
       `2.5 * M` (independent of `span_f`) so appending trailing silence or trailing garbage strictly
       lowers the score instead of inflating it.
    """
    idxs = _timed_idxs(line)
    if not idxs or not ctc_char_log_posteriors or frame_s <= 0.0:
        return None
    sample_col = next(iter(ctc_char_log_posteriors.values()), [])
    n_f = len(sample_col)
    if n_f < 2:
        return None

    chars = [
        ch
        for wi in idxs
        for ch in line.words[wi].text.lower()
        if ch.isalpha() and ch in ctc_char_log_posteriors
    ]
    if not chars:
        return None

    s0, e1 = _bounds(line)
    fa = max(0, min(n_f - 1, int(round(s0 / frame_s))))
    fb = max(fa + 1, min(n_f, int(round(e1 / frame_s))))
    span_f = fb - fa
    m_ch = len(chars)
    n_repeats = sum(1 for k in range(1, m_ch) if chars[k] == chars[k - 1])
    min_frames = m_ch + n_repeats
    if span_f < min_frames:
        return 0.0

    raw_blank_col = (
        ctc_char_log_posteriors["_"]
        if "_" in ctc_char_log_posteriors
        else ctc_char_log_posteriors.get("<blank>")
    )
    all_cols = list(ctc_char_log_posteriors.values())
    uniq_chars = sorted(set(chars))
    b_lp = [0.0] * span_f
    char_lp: dict[str, list[float]] = {c: [0.0] * span_f for c in uniq_chars}

    for t in range(span_f):
        f = fa + t
        p_sum = 0.0
        for col in all_cols:
            v = float(col[f])
            if v > -40.0:
                p_sum += math.exp(min(20.0, v))
        if raw_blank_col is None:
            p_blank = max(1e-4, 1.0 - min(0.9999, p_sum))
            tot_p = p_sum + p_blank
            shift = math.log(tot_p) if tot_p > 1.0 + 1e-6 else 0.0
            b_lp[t] = min(-1e-4, max(-40.0, math.log(p_blank) - shift))
        else:
            shift = math.log(max(1e-12, p_sum))
            b_lp[t] = min(-1e-4, max(-40.0, float(raw_blank_col[f]) - shift))
        for c in uniq_chars:
            char_lp[c][t] = min(-1e-5, max(-40.0, float(ctc_char_log_posteriors[c][f]) - shift))

    s_cnt = 2 * m_ch + 1
    neg_inf = -1e12
    dp = [neg_inf] * s_cnt
    dp[0] = b_lp[0]
    dp[1] = char_lp[chars[0]][0]

    for t in range(1, span_f):
        nxt = [neg_inf] * s_cnt
        blp = b_lp[t]
        nxt[0] = (dp[0] + blp) if dp[0] > neg_inf * 0.5 else neg_inf
        for k in range(m_ch):
            s_ch = 2 * k + 1
            clp = char_lp[chars[k]][t]
            can_skip = k >= 1 and chars[k] != chars[k - 1]
            prev_lp = _logaddexp3(
                dp[s_ch],
                dp[s_ch - 1],
                dp[s_ch - 2] if can_skip else neg_inf,
                neg_inf,
            )
            if prev_lp > neg_inf * 0.5:
                nxt[s_ch] = prev_lp + clp
            s_bl = 2 * k + 2
            prev_bl = _logaddexp2(dp[s_bl], dp[s_ch], neg_inf)
            if prev_bl > neg_inf * 0.5:
                nxt[s_bl] = prev_bl + blp
        dp = nxt

    total_lp = _logaddexp2(dp[s_cnt - 1], dp[s_cnt - 2], neg_inf)
    if total_lp <= neg_inf * 0.5:
        return 0.0
    mean_lp = total_lp / (2.5 * float(m_ch))
    return round(max(0.0, min(1.0, math.exp(max(-14.0, min(0.0, mean_lp))))), 4)


def _ctc_span_score_for_chars(
    chars: list[str],
    fa: int,
    fb: int,
    ctc_char_log_posteriors: dict[str, list[float]],
) -> float:
    """Run unit-conserved `2M + 1` Graves CTC forward trellis for `chars` over `[fa, fb)`."""
    sample_col = next(iter(ctc_char_log_posteriors.values()), [])
    n_f = len(sample_col)
    fa_c = max(0, min(n_f - 1, fa))
    fb_c = max(fa_c + 1, min(n_f, fb))
    span_f = fb_c - fa_c
    m_ch = len(chars)
    if m_ch == 0:
        return 0.5
    n_repeats = sum(1 for k in range(1, m_ch) if chars[k] == chars[k - 1])
    if span_f < m_ch + n_repeats:
        return 0.0

    raw_blank_col = (
        ctc_char_log_posteriors["_"]
        if "_" in ctc_char_log_posteriors
        else ctc_char_log_posteriors.get("<blank>")
    )
    all_cols = list(ctc_char_log_posteriors.values())
    uniq_chars = sorted(set(chars))
    b_lp = [0.0] * span_f
    char_lp: dict[str, list[float]] = {c: [0.0] * span_f for c in uniq_chars}

    for t in range(span_f):
        f = fa_c + t
        p_sum = 0.0
        for col in all_cols:
            v = float(col[f])
            if v > -40.0:
                p_sum += math.exp(min(20.0, v))
        if raw_blank_col is None:
            p_blank = max(1e-4, 1.0 - min(0.9999, p_sum))
            tot_p = p_sum + p_blank
            shift = math.log(tot_p) if tot_p > 1.0 + 1e-6 else 0.0
            b_lp[t] = min(-1e-4, max(-40.0, math.log(p_blank) - shift))
        else:
            shift = math.log(max(1e-12, p_sum))
            b_lp[t] = min(-1e-4, max(-40.0, float(raw_blank_col[f]) - shift))
        for c in uniq_chars:
            char_lp[c][t] = min(-1e-5, max(-40.0, float(ctc_char_log_posteriors[c][f]) - shift))

    s_cnt = 2 * m_ch + 1
    neg_inf = -1e12
    dp = [neg_inf] * s_cnt
    dp[0] = b_lp[0]
    dp[1] = char_lp[chars[0]][0]
    for t in range(1, span_f):
        nxt = [neg_inf] * s_cnt
        blp = b_lp[t]
        nxt[0] = (dp[0] + blp) if dp[0] > neg_inf * 0.5 else neg_inf
        for k in range(m_ch):
            s_ch = 2 * k + 1
            clp = char_lp[chars[k]][t]
            can_skip = k >= 1 and chars[k] != chars[k - 1]
            prev_lp = _logaddexp3(
                dp[s_ch],
                dp[s_ch - 1],
                dp[s_ch - 2] if can_skip else neg_inf,
                neg_inf,
            )
            if prev_lp > neg_inf * 0.5:
                nxt[s_ch] = prev_lp + clp
            s_bl = 2 * k + 2
            prev_bl = _logaddexp2(dp[s_bl], dp[s_ch], neg_inf)
            if prev_bl > neg_inf * 0.5:
                nxt[s_bl] = prev_bl + blp
        dp = nxt

    total_lp = _logaddexp2(dp[s_cnt - 1], dp[s_cnt - 2], neg_inf)
    if total_lp <= neg_inf * 0.5:
        return 0.0
    mean_lp = total_lp / (2.5 * float(m_ch))
    return max(0.0, min(1.0, math.exp(max(-14.0, min(0.0, mean_lp)))))


def compute_word_synchronous_ctc_posterior(
    line: Line,
    ctc_char_log_posteriors: dict[str, list[float]] | None,
    frame_s: float,
) -> float | None:
    """Phase 5.5 Boundary-Specific CTC Verifier: evaluate each word's character trellis strictly
    within its predicted `[w.start, w.end]` window plus opening-attack character support in `[w.start, w.start + 0.36s]`.

    Unlike `compute_ctc_span_character_posterior` (which only sees outer phrase boundaries `[line.start, line.end]`
    and gave identical `0.5581` scores to *Drinking Age* `L8` `"yeah"` at `68.99s` vs `72.64s`), this
    verifier penalizes misplaced internal word boundaries even when `[line.start, line.end]` is fixed.
    """
    idxs = _timed_idxs(line)
    if not idxs or not ctc_char_log_posteriors or frame_s <= 0.0:
        return None
    sample_col = next(iter(ctc_char_log_posteriors.values()), [])
    n_f = len(sample_col)
    if n_f < 2:
        return None

    word_scores: list[float] = []
    word_weights: list[float] = []
    for wi in idxs:
        w = line.words[wi]
        w_chars = [ch for ch in w.text.lower() if ch.isalpha() and ch in ctc_char_log_posteriors]
        if not w_chars:
            continue
        ws = float(w.start)  # type: ignore[arg-type]
        we = float(w.end)  # type: ignore[arg-type]
        fa = max(0, min(n_f - 1, int(round(ws / frame_s)) - 1))
        fb = max(fa + 1, min(n_f, int(round(we / frame_s)) + 1))
        full_w_sc = _ctc_span_score_for_chars(w_chars, fa, fb, ctc_char_log_posteriors)

        # Also check opening character activation in the first 360ms after `w.start` so stretching a
        # word 3.6s early into silence/preceding vowel (e.g. Drinking Age L8 "yeah" at 68.99..73.10s)
        # cannot hide behind firing its characters 3.6s later at the very end of the window!
        att_fb = min(n_f, max(fa + 1, min(fb, int(round((ws + 0.38) / frame_s)) + 1)))
        open_chars = w_chars[: min(2, len(w_chars))]
        max_open_lp = -40.0
        for f in range(fa, att_fb):
            for ch in open_chars:
                max_open_lp = max(max_open_lp, float(ctc_char_log_posteriors[ch][f]))
        open_prob = max(0.0, min(1.0, math.exp(max(-14.0, min(0.0, max_open_lp)))))

        comb_w = 0.68 * full_w_sc + 0.32 * math.sqrt(open_prob)
        word_scores.append(comb_w)
        word_weights.append(float(len(w_chars)))

    if not word_scores:
        return None
    w_mean = sum(s * wt for s, wt in zip(word_scores, word_weights, strict=True)) / max(
        1.0, sum(word_weights)
    )
    w_min = min(word_scores)
    return round(max(0.0, min(1.0, 0.72 * w_mean + 0.28 * w_min)), 4)


def align_line_words_with_ctc_posteriors(
    base_line: Line,
    ctc_char_log_posteriors: dict[str, list[float]] | None,
    frame_s: float,
    *,
    profile: TrackAcousticProfile | None = None,
    tau_syl_s: float = 0.28,
) -> tuple[Line | None, float]:
    """Phase 5.5 Localized Boundary-Specific CTC Intra-Line Refiner.

    Scans shared internal word boundaries `(w_{k-1}.end, w_k.start)` bordering an over-stretched
    word (`>= 1.05s` or `>= 2.8x` expected syllable duration), keeping compact neighboring words
    fixed while finding the split `tau` that maximizes `w_{k-1}`'s prefix CTC support + `w_k`'s
    localized onset-window (`~0.9s`) CTC character trellis support.
    """
    from deepcuts.candidates import _clone_with_boundaries

    idxs = _timed_idxs(base_line)
    m_w = len(idxs)
    if m_w < 2 or not ctc_char_log_posteriors or frame_s <= 0.0:
        return (None, 0.0)
    sample_col = next(iter(ctc_char_log_posteriors.values()), [])
    n_f = len(sample_col)
    if n_f < 6:
        return (None, 0.0)

    starts = [float(base_line.words[i].start) for i in idxs]  # type: ignore[arg-type]
    ends = [float(base_line.words[i].end) for i in idxs]  # type: ignore[arg-type]
    new_starts = list(starts)
    new_ends = list(ends)
    moved_any = False

    for k in range(1, m_w):
        w_prev = base_line.words[idxs[k - 1]]
        w_cur = base_line.words[idxs[k]]
        s_prev = new_starts[k - 1]
        e_prev = new_ends[k - 1]
        e_cur = new_ends[k]
        cur_b = new_starts[k]
        # Measure each word's ACTUAL own duration (`e_prev - s_prev` and `e_cur - cur_b`), NOT
        # including an already-detected inter-word rest `[e_prev, cur_b]` (e.g. Drinking Age L4's
        # authentic 3.82s dramatic pause 38.38s .. 42.20s)!
        dur_prev = e_prev - s_prev
        dur_cur = e_cur - cur_b

        exp_prev = max(0.22, max(1, _est_word_syllables(w_prev.text)) * tau_syl_s)
        exp_cur = max(0.22, max(1, _est_word_syllables(w_cur.text)) * tau_syl_s)
        prev_stretched = dur_prev >= max(1.05, 2.8 * exp_prev)
        cur_stretched = dur_cur >= max(1.05, 2.8 * exp_cur)
        if not (prev_stretched or cur_stretched):
            continue

        chars_prev = [
            ch for ch in w_prev.text.lower() if ch.isalpha() and ch in ctc_char_log_posteriors
        ]
        chars_cur = [
            ch for ch in w_cur.text.lower() if ch.isalpha() and ch in ctc_char_log_posteriors
        ]
        if not chars_cur:
            continue

        min_prev_dur = max(0.28, min(0.50, 0.08 * max(1, len(chars_prev)) + 0.04))
        min_cur_dur = max(0.24, min(0.45, 0.07 * len(chars_cur) + 0.04))
        t_lo = s_prev + min_prev_dur
        t_hi = min(e_cur - min_cur_dur, s_prev + 10.0)

        # Phase 5.6 (`P3`): Detect any existing authentic inter-word quiet rest `[e_prev, cur_b]`
        # BEFORE searching `f_split`, so `w_k.start` can never jump backward across a silent rest
        # into `w_{k-1}`'s island (e.g. Drinking Age L19 / Rolling Stones L32), an already-anchored
        # post-rest island entrance (e.g. Drinking Age L4 `42.20s` after a `3.82s` rest) is never
        # pushed late onto a CTC vowel peak, and `w_{k-1}.end` remains strictly preserved at `e_prev`.
        existing_rest_preserves_prev_end = False
        if cur_b - e_prev >= 0.15:
            if profile is not None and profile.num_frames > 4:
                fa_gap = max(0, min(profile.num_frames - 1, int(round(e_prev / frame_s))))
                fb_gap = max(fa_gap, min(profile.num_frames, int(round(cur_b / frame_s))))
                q_run = 0
                last_rest_end_f: int | None = None
                for qf in range(fa_gap, fb_gap):
                    if profile.eff_db[qf] < profile.breath_floor_db - 1.5:
                        q_run += 1
                        if q_run >= 6:
                            last_rest_end_f = qf + 1
                    else:
                        q_run = 0
                if last_rest_end_f is not None:
                    existing_rest_preserves_prev_end = True
                    rest_end_s = round(last_rest_end_f * frame_s, 3)
                    if cur_b <= rest_end_s + 0.18:
                        continue
                    t_lo = max(t_lo, e_prev, rest_end_s - 0.02)
            else:
                existing_rest_preserves_prev_end = True
                t_lo = max(t_lo, e_prev)

        if t_hi <= t_lo + 0.08:
            continue

        win_cur_f = max(24, min(52, int(round((0.16 * len(chars_cur) + 0.28) / frame_s))))
        win_prev_f = max(22, min(48, int(round((0.16 * max(1, len(chars_prev)) + 0.26) / frame_s))))
        f_prev_s = max(0, min(n_f - 2, int(round(s_prev / frame_s))))
        f_cur_e = max(f_prev_s + 4, min(n_f, int(round(e_cur / frame_s))))
        f_lo = max(f_prev_s + 2, int(round(t_lo / frame_s)))
        f_hi = min(f_cur_e - 3, int(round(t_hi / frame_s)))
        if f_hi <= f_lo:
            continue

        def _score_split(
            f_split: int,
            *,
            _f_prev_s: int = f_prev_s,
            _f_cur_e: int = f_cur_e,
            _win_prev_f: int = win_prev_f,
            _win_cur_f: int = win_cur_f,
            _chars_prev: list[str] = chars_prev,
            _chars_cur: list[str] = chars_cur,
        ) -> float:
            if (
                profile is not None
                and f_split < profile.num_frames
                and profile.eff_db[f_split] < profile.breath_floor_db - 2.5
                and profile.eff_db[min(profile.num_frames - 1, f_split + 1)]
                < profile.breath_floor_db - 2.0
            ):
                return -1e9
            fb_w = min(_f_cur_e, f_split + _win_cur_f)
            sc_c = _ctc_span_score_for_chars(_chars_cur, f_split, fb_w, ctc_char_log_posteriors)
            sc_p = (
                _ctc_span_score_for_chars(
                    _chars_prev,
                    _f_prev_s,
                    min(f_split, _f_prev_s + _win_prev_f),
                    ctc_char_log_posteriors,
                )
                if _chars_prev
                else 0.4
            )
            att_lp = max(
                float(ctc_char_log_posteriors[_chars_cur[0]][af])
                for af in range(max(0, f_split - 1), min(n_f, f_split + 5))
            )
            att_p = math.exp(max(-12.0, min(0.0, att_lp)))
            cp_bonus = (
                0.035 * min(2.5, profile.word_changepoint_score[f_split])
                if (profile is not None and f_split < len(profile.word_changepoint_score))
                else 0.0
            )
            return 0.66 * sc_c + 0.16 * sc_p + 0.18 * math.sqrt(att_p) + cp_bonus

        orig_f = max(f_lo, min(f_hi, int(round(cur_b / frame_s))))
        orig_sc = _score_split(orig_f)
        best_f = orig_f
        best_sc = orig_sc
        for f in range(f_lo, f_hi + 1):
            sc = _score_split(f)
            if sc > best_sc:
                best_sc = sc
                best_f = f

        best_tau = round(best_f * frame_s, 3)
        if abs(best_tau - cur_b) >= 0.12 and best_sc >= orig_sc + 0.035:
            # Phase 5.6 (`P3`): Only couple `w_{k-1}.end = best_tau` when continuous singing is
            # acoustically established across `[s_prev, best_tau]`.
            if existing_rest_preserves_prev_end and e_prev <= best_tau:
                decoupled_prev_end = e_prev
            else:
                decoupled_prev_end = best_tau
                if profile is not None and profile.num_frames > 4:
                    f_chk_lo = max(
                        0, min(profile.num_frames - 1, int(round((s_prev + 0.08) / frame_s)))
                    )
                    f_chk_hi = max(f_chk_lo, min(profile.num_frames, best_f))
                    quiet_run = 0
                    first_rest_f: int | None = None
                    last_rest_f: int | None = None
                    for qf in range(f_chk_lo, f_chk_hi):
                        if profile.eff_db[qf] < profile.breath_floor_db - 1.5:
                            quiet_run += 1
                            if quiet_run >= 6:
                                if first_rest_f is None:
                                    first_rest_f = qf - 5
                                last_rest_f = qf + 1
                        else:
                            quiet_run = 0
                    if first_rest_f is not None and last_rest_f is not None:
                        rest_onset_s = round(max(s_prev + 0.08, first_rest_f * frame_s), 3)
                        rest_finish_s = round(last_rest_f * frame_s, 3)
                        if e_prev <= rest_finish_s + 0.12 and e_prev <= best_tau:
                            decoupled_prev_end = e_prev
                        else:
                            decoupled_prev_end = round(min(best_tau, rest_onset_s), 3)

            new_ends[k - 1] = decoupled_prev_end
            new_starts[k] = best_tau
            moved_any = True

    if not moved_any:
        return (None, 0.0)

    cand_ln = _clone_with_boundaries(
        base_line, new_starts, new_ends, provenance_tag="cand_ctc_word_boundary"
    )
    if cand_ln is None:
        return (None, 0.0)

    base_sc = (
        compute_word_synchronous_ctc_posterior(base_line, ctc_char_log_posteriors, frame_s) or 0.0
    )
    cand_sc = (
        compute_word_synchronous_ctc_posterior(cand_ln, ctc_char_log_posteriors, frame_s) or 0.0
    )
    return (cand_ln, round(cand_sc - base_sc, 4))


def _word_manner_expectations(raw_text: str) -> tuple[bool, bool, bool, bool]:
    """Return `(wants_sib_onset, wants_sib_coda, wants_cons_onset, wants_vowel_nucleus)`."""
    alpha = "".join(ch for ch in raw_text.lower() if ch.isalpha())
    if not alpha:
        return (False, False, False, False)
    sib_on = alpha.startswith(_SIBILANT_PREFIXES) or alpha.startswith(("ce", "ci", "cy"))
    sib_end = len(alpha) >= 2 and alpha.endswith(_SIBILANT_CODAS)
    cons_on = (not sib_on) and alpha.startswith(_CONSONANT_ONSETS)
    has_vowel = any(ch in _VOWEL_CHARS for ch in alpha) or is_nonlexical_word(raw_text)
    return (sib_on, sib_end, cons_on, has_vowel)


def _count_span_syllable_nuclei(
    profile: TrackAcousticProfile,
    f_lo: int,
    f_hi: int,
) -> int:
    """Count distinct voiced vowel-nucleus peaks separated by `>=100ms` dips/articulatory transitions."""
    n_f = profile.num_frames
    a = max(0, min(n_f, f_lo))
    b = max(a, min(n_f, f_hi))
    if b - a < 3:
        return 1 if (a < n_f and profile.eff_db[a] >= profile.breath_floor_db) else 0

    drive: list[float] = []
    for f in range(a, b):
        if profile.eff_db[f] < profile.breath_floor_db - 2.0 or profile.sbr_weights[f] < 0.28:
            drive.append(0.0)
            continue
        lvl = max(0.0, min(1.0, (profile.eff_db[f] - profile.breath_floor_db + 2.0) / 14.0))
        harm = profile.harmonicity[f] if f < len(profile.harmonicity) else 0.5
        vf = 1.0 if profile.f0_voiced[f] else 0.35
        drive.append(lvl * profile.sbr_weights[f] * (0.35 + 0.40 * harm + 0.25 * vf))

    m = len(drive)
    smooth = [
        (drive[max(0, i - 1)] + 2.0 * drive[i] + drive[min(m - 1, i + 1)]) * 0.25 for i in range(m)
    ]
    min_sep = max(3, int(round(0.10 / max(0.01, profile.frame_s))))
    peaks: list[int] = []
    for i in range(m):
        val = smooth[i]
        if val < 0.16:
            continue
        left_ok = i == 0 or val >= smooth[i - 1]
        right_ok = i == m - 1 or val > smooth[i + 1]
        if not (left_ok and right_ok):
            continue
        if not peaks:
            peaks.append(i)
        elif i - peaks[-1] >= min_sep:
            valley = min(smooth[peaks[-1] : i + 1])
            flux_btwn = max(
                (
                    profile.articulatory_flux[a + j]
                    if (a + j) < len(profile.articulatory_flux)
                    else 0.0
                )
                for j in range(peaks[-1], i + 1)
            )
            if valley <= 0.80 * min(val, smooth[peaks[-1]]) or flux_btwn >= 0.42:
                peaks.append(i)
            elif val > smooth[peaks[-1]]:
                peaks[-1] = i
        elif val > smooth[peaks[-1]]:
            peaks[-1] = i

    if not peaks and max(smooth, default=0.0) >= 0.18:
        return 1
    return len(peaks)


def compute_span_phonetic_verification(
    line: Line,
    profile: TrackAcousticProfile,
    tau_syl_s: float,
) -> PhoneticSpanVerification:
    """Compute independent manner-of-articulation, syllable-nucleus, and cross-stem vocal evidence."""
    from deepcuts.evals import check_silence_canyons

    idxs = _timed_idxs(line)
    n_f = profile.num_frames
    if not idxs or n_f < 4:
        return PhoneticSpanVerification(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1, 0.0)

    s0, e1 = _bounds(line)
    fa_all = profile.frame_at(s0)
    fb_all = max(fa_all + 1, min(n_f, profile.frame_at(e1)))

    sbr_vals: list[float] = []
    coh_vals: list[float] = []
    v_cnt = 0
    tot_f = 0
    voiced_words = 0
    manner_scores: list[float] = []

    for wi in idxs:
        w = line.words[wi]
        ws = float(w.start)  # type: ignore[arg-type]
        we = float(w.end)  # type: ignore[arg-type]
        wa = profile.frame_at(ws)
        wb = max(wa + 1, min(n_f, profile.frame_at(we)))
        sib_on, sib_end, cons_on, has_vowel = _word_manner_expectations(w.text)

        w_aud_frames = 0
        w_harm_max = 0.0
        w_mid_res = 0.0
        for f in range(wa, wb):
            sbr_vals.append(profile.sbr_weights[f])
            coh_vals.append(
                profile.cross_stem_coherence[f] if f < len(profile.cross_stem_coherence) else 0.0
            )
            if profile.f0_voiced[f]:
                v_cnt += 1
            tot_f += 1
            is_aud_vocal = (
                profile.eff_db[f] >= profile.breath_floor_db - 1.5
                and profile.sbr_weights[f] >= 0.34
                and (
                    f >= len(profile.cross_stem_coherence)
                    or profile.cross_stem_coherence[f] <= 0.68
                )
            )
            if is_aud_vocal:
                w_aud_frames += 1
            if f < len(profile.harmonicity):
                w_harm_max = max(w_harm_max, profile.harmonicity[f] * profile.sbr_weights[f])
            if f < len(profile.band_db) and len(profile.band_db[f]) >= 5:
                # Vocal F1/F2 resonance bands (480..2700 Hz) relative tobreath floor
                f12_db = max(profile.band_db[f][2], profile.band_db[f][3], profile.band_db[f][4])
                if f12_db >= profile.breath_floor_db - 2.0:
                    w_mid_res = max(
                        w_mid_res, min(1.0, (f12_db - profile.breath_floor_db + 4.0) / 14.0)
                    )

        if w_aud_frames >= max(1, int(0.25 * (wb - wa))):
            voiced_words += 1

        # Manner-of-articulation check for word `w`
        checks: list[float] = []
        on_lo = max(0, wa - 2)
        on_hi = min(n_f, max(wa + 2, min(wb, wa + 6)))
        if sib_on:
            sib_pk = max(
                (profile.sibilant_ratio[f] if f < len(profile.sibilant_ratio) else 0.0)
                for f in range(on_lo, on_hi)
            )
            checks.append(min(1.0, sib_pk / 0.28))
        elif cons_on:
            cp_pk = max(
                (
                    0.55 * profile.word_changepoint_score[f]
                    + 0.65 * profile.onset_strength[f] * profile.sbr_weights[f]
                )
                for f in range(on_lo, on_hi)
            )
            checks.append(min(1.0, cp_pk / 0.95))
        if sib_end:
            cd_lo = max(wa, wb - 5)
            cd_hi = min(n_f, wb + 2)
            sib_cd = max(
                (profile.sibilant_ratio[f] if f < len(profile.sibilant_ratio) else 0.0)
                for f in range(cd_lo, max(cd_lo + 1, cd_hi))
            )
            checks.append(min(1.0, sib_cd / 0.26))
        if has_vowel:
            checks.append(min(1.0, 0.55 * (w_harm_max / 0.55) + 0.45 * w_mid_res))
        manner_scores.append(sum(checks) / len(checks) if checks else 0.5)

    v_word_cov = voiced_words / len(idxs)
    mean_sbr = sum(sbr_vals) / max(1, len(sbr_vals))
    mean_coh = sum(coh_vals) / max(1, len(coh_vals))
    v_f0_frac = v_cnt / max(1, tot_f)
    manner_sc = sum(manner_scores) / max(1, len(manner_scores))

    exp_syl = _line_syllables(line)
    det_nuc = _count_span_syllable_nuclei(profile, fa_all, fb_all)
    # Continuous singing / legato slurs can merge adjacent vowels slightly, so allow +-25% tolerance
    syl_diff = max(0.0, abs(det_nuc - exp_syl) - 0.25 * exp_syl)
    syl_agree = max(0.0, 1.0 - min(1.0, syl_diff / max(2.0, 0.85 * exp_syl)))

    err_canyons = sum(
        1
        for iss in check_silence_canyons([line], profile.eff_db, profile.frame_s)
        if iss.severity == "error"
    )
    isolation = max(0.0, min(1.0, 1.15 * mean_sbr * (1.0 - 0.55 * mean_coh)))
    canyon_pen = min(0.35, 0.20 * err_canyons)
    phon_seq_sc = _compute_phonetic_trajectory_agreement(line, idxs, profile)
    ctc_post = getattr(profile, "ctc_char_log_posteriors", None)
    neural_ctc_sc = (
        compute_ctc_span_character_posterior(line, ctc_post, profile.frame_s)
        if ctc_post is not None
        else None
    )
    acoustic_comp = (
        0.27 * v_word_cov
        + 0.21 * manner_sc
        + 0.14 * phon_seq_sc
        + 0.16 * syl_agree
        + 0.22 * isolation
        - canyon_pen
    )
    if neural_ctc_sc is not None:
        # Conservative conjunctive phonetic verification: low character-CTC support pulls down
        # `composite_score`, while high character-CTC support never inflates an acoustically weak span.
        acoustic_comp = min(acoustic_comp, 0.72 * acoustic_comp + 0.28 * neural_ctc_sc)
    comp = max(0.0, min(1.0, acoustic_comp))
    return PhoneticSpanVerification(
        voiced_word_coverage=round(v_word_cov, 4),
        mean_sbr=round(mean_sbr, 4),
        mean_coherence=round(mean_coh, 4),
        voiced_f0_fraction=round(v_f0_frac, 4),
        manner_articulation_score=round(manner_sc, 4),
        syllable_nucleus_agreement=round(syl_agree, 4),
        error_silence_canyons=err_canyons,
        composite_score=round(comp, 4),
        phonetic_sequence_score=round(phon_seq_sc, 4),
        neural_ctc_score=neural_ctc_sc,
    )


def _base_line_neural_certainty(line: Line) -> float:
    """Estimate intrinsic phonetic-aligner certainty (`[0, 1]`) on `line` before acoustic defects."""
    idxs = _timed_idxs(line)
    if not idxs:
        return 0.0
    ws = [line.words[i] for i in idxs]
    confs = [float(w.confidence) if w.confidence is not None else 0.5 for w in ws]
    mean_c = sum(confs) / len(confs)
    interp = sum(
        1
        for w in ws
        if w.provenance == "interpolated" or (w.provenance is None and (w.confidence or 0.0) == 0.0)
    )
    if interp > 0:
        return max(0.0, 0.30 * mean_c * (1.0 - interp / len(ws)))
    probs = [
        float(w.onset_prob_100ms)
        for w in ws
        if w.onset_prob_100ms is not None and math.isfinite(float(w.onset_prob_100ms))
    ]
    ents = [
        float(w.onset_entropy)
        for w in ws
        if w.onset_entropy is not None and math.isfinite(float(w.onset_entropy))
    ]
    logit_q = (
        (0.65 * (sum(probs) / len(probs)) + 0.35 * max(0.0, 1.0 - 0.35 * (sum(ents) / len(ents))))
        if (probs and ents)
        else mean_c
    )
    return max(0.0, min(1.0, 0.55 * mean_c + 0.45 * logit_q))


def verify_coarse_jump_phonetic_plausibility(
    base_line: Line,
    cand_line: Line,
    profile: TrackAcousticProfile,
    tau_syl_s: float,
    *,
    cold_line: Line | None = None,
    anchored_line: Line | None = None,
    disagreement_observed: bool = False,
    line_disagreement_s: float = 0.0,
    coupled_push_from_prev: bool = False,
) -> tuple[bool, float]:
    """Phase 5.2 (`P1B.2`) Phonetic & Cross-Stem Verification Gate for large coarse timing jumps.

    Verifies independent phonetic manner-of-articulation, syllable-nucleus parity, vocal-vs-bleed
    cross-stem isolation, and dual-pipeline (`cold` vs `anchored`) phonetic corroboration before
    emitting any large `coarse_phrase` jump (`>= 420ms`).
    """
    b_idxs = _timed_idxs(base_line)
    c_idxs = _timed_idxs(cand_line)
    if not b_idxs or len(b_idxs) != len(c_idxs):
        return (False, 0.0)

    max_shift_s = max(
        abs(float(cand_line.words[ci].start) - float(base_line.words[bi].start))  # type: ignore[arg-type]
        for bi, ci in zip(b_idxs, c_idxs, strict=True)
    )
    cand_ver = compute_span_phonetic_verification(cand_line, profile, tau_syl_s)
    base_ver = compute_span_phonetic_verification(base_line, profile, tau_syl_s)
    all_nonlex = all(is_nonlexical_word(cand_line.words[i].text) for i in c_idxs)

    # Small local adjustments (< 420ms) only require basic vocal-isolation sanity
    if max_shift_s < 0.42:
        ok_small = (
            cand_ver.error_silence_canyons == 0
            and cand_ver.mean_sbr >= 0.40
            and cand_ver.voiced_word_coverage >= 0.60
        )
        return (ok_small, round(0.65 + 0.95 * cand_ver.composite_score, 4))

    # 1) Absolute Target Cross-Stem & Phonetic Floor (blocks instrumental samples, bleed & pads!)
    if cand_ver.error_silence_canyons > 0:
        return (False, 0.0)
    if cand_ver.mean_sbr < 0.46 or cand_ver.mean_coherence > 0.56:
        return (False, 0.0)
    if not all_nonlex and cand_ver.voiced_f0_fraction < 0.22 and cand_ver.mean_sbr < 0.65:
        return (False, 0.0)
    min_word_cov = 0.55 if all_nonlex else 0.72
    if cand_ver.voiced_word_coverage < min_word_cov or cand_ver.composite_score < 0.48:
        return (False, 0.0)
    if not all_nonlex and cand_ver.phonetic_sequence_score < 0.28:
        return (False, 0.0)
    if cand_ver.neural_ctc_score is not None:
        if cand_ver.neural_ctc_score < 0.22:
            return (False, 0.0)
        if (
            base_ver.neural_ctc_score is not None
            and base_ver.neural_ctc_score >= 0.30
            and cand_ver.neural_ctc_score < 0.50 * base_ver.neural_ctc_score
        ):
            return (False, 0.0)

    # Assess whether `base_line` is already acoustically & structurally healthy
    b_s0, b_e1 = _bounds(base_line)
    b_f0 = profile.frame_at(b_s0)
    b_w0_audible = max(
        profile.eff_db[max(0, b_f0 - 1) : min(profile.num_frames, b_f0 + 4)],
        default=-80.0,
    ) >= (profile.breath_floor_db - 2.0)
    crushed_or_runaway = any(
        (float(base_line.words[i].end) - float(base_line.words[i].start)) < 0.055  # type: ignore[arg-type]
        or (
            idx_k < len(b_idxs) - 1
            and not is_nonlexical_word(base_line.words[i].text)
            and (float(base_line.words[i].end) - float(base_line.words[i].start))  # type: ignore[arg-type]
            > max(2.4, 5.0 * max(0.18, _est_word_syllables(base_line.words[i].text) * tau_syl_s))
        )
        for idx_k, i in enumerate(b_idxs)
    )
    base_is_healthy = (
        base_ver.error_silence_canyons == 0
        and b_w0_audible
        and not crushed_or_runaway
        and base_ver.voiced_word_coverage >= (0.65 if all_nonlex else 0.78)
        and base_ver.mean_sbr >= 0.48
    )

    # 1b) Bridge-Crossing / Vocal-Abandonment Guard: never abandon an already healthy sung phrase
    #     by jumping across a multi-second instrumental bridge onto a disjoint earlier/later ad-lib
    #     (e.g. Milk L25 jumping -19.08s backward across an 18s bridge onto L24's trailing "ooh"s).
    cand_s0, cand_e1 = _bounds(cand_line)
    disjoint_gap_s = max(0.0, b_s0 - cand_e1, cand_s0 - b_e1)
    if (
        base_is_healthy
        and disjoint_gap_s > 2.80
        and (not disagreement_observed or line_disagreement_s < 1.50)
    ):
        return (False, 0.0)

    # 2) Dual-Pipeline Phonetic Corroboration Guard (`disagreement_observed == True`)
    if disagreement_observed:
        # When both unanchored Qwen3/CTC (`cold`) and LRC-anchored alignment independently agreed
        # within <= 450ms on healthy voiced singing (e.g. Real Life L13 at 97.92s, dis=0.00s!),
        # refuse phonetically uncorroborated jumps onto neighboring musical effects.
        if line_disagreement_s <= 0.45 and base_is_healthy:
            return (False, 0.0)
        if cold_line is not None and anchored_line is not None:
            c_s0, c_e1 = _bounds(cold_line)
            a_s0, a_e1 = _bounds(anchored_line)
            env_lo = min(c_s0, a_s0)
            env_hi = max(c_e1, a_e1)
            cand_s0, cand_e1 = _bounds(cand_line)
            outside_dist = max(0.0, env_lo - cand_s0, cand_e1 - env_hi)
            # When both phonetic aligners localized the lyrics inside `[env_lo, env_hi]` within
            # <= 1.25s agreement (e.g. The Most Dear L1 at ~24.8s, dis=0.58s), block multi-second
            # excursions (> 2.5s outside `[env_lo, env_hi]`, e.g. 0.78s intro pad!) unless base is broken.
            if line_disagreement_s <= 1.25 and outside_dist > 2.50 and base_is_healthy:
                return (False, 0.0)

    # 3) Comparative Phonetic-Manner & Syllable-Nucleus Gain over Healthy Base Lines
    base_cert = _base_line_neural_certainty(base_line)
    phon_delta = cand_ver.composite_score - base_ver.composite_score
    if base_is_healthy:
        if coupled_push_from_prev:
            req_delta = -0.01
        else:
            req_delta = 0.07 if (base_cert >= 0.68 and not disagreement_observed) else 0.03
            if disagreement_observed and line_disagreement_s >= 1.20:
                req_delta = 0.01
        if phon_delta < req_delta:
            return (False, 0.0)
        if cand_ver.manner_articulation_score < base_ver.manner_articulation_score - 0.05:
            return (False, 0.0)
        if (
            cand_ver.neural_ctc_score is not None
            and base_ver.neural_ctc_score is not None
            and cand_ver.neural_ctc_score < base_ver.neural_ctc_score - 0.06
        ):
            return (False, 0.0)
    else:
        # Defective base line (silent onset, canyon, low SBR, or crushed words): accept whenever
        # candidate clears the phonetic floor and doesn't regress composite phonetic match.
        if phon_delta < -0.05 and base_ver.voiced_word_coverage >= 0.50:
            return (False, 0.0)

    cal_score = (
        0.55
        + 0.95 * cand_ver.composite_score
        + 0.55 * max(-0.2, phon_delta)
        + (0.20 if not base_is_healthy else 0.0)
    )
    return (True, round(max(0.15, min(2.4, cal_score)), 4))


def _discarded_prefix_is_defective_or_gapped(
    profile: TrackAcousticProfile,
    cur_s0: float,
    hop_s0: float,
) -> bool:
    """Verify before an internal forward hop (`cur_s0 -> hop_s0` inside `[cur_s0, cur_e1]`) that
    `[cur_s0, hop_s0]` is genuinely pre-entrance silence/bleed or separated by a `>=220ms` breath break,
    preventing `#2B` from truncating the sung first half of a healthy multi-word line.
    """
    fa = profile.frame_at(cur_s0)
    fb = profile.frame_at(max(cur_s0, hop_s0 - 0.04))
    if fb - fa < 3:
        return True
    active_vocal_f = sum(
        1
        for f in range(fa, fb)
        if profile.eff_db[f] >= profile.breath_floor_db - 1.0
        and profile.sbr_weights[f] >= 0.42
        and (profile.f0_voiced[f] or profile.active[f])
    )
    if active_vocal_f / (fb - fa) < 0.46:
        return True
    # Check for a distinct >= 220ms internal quiet break separating a false early start from `hop_s0`
    min_quiet_f = max(5, int(round(0.22 / max(0.01, profile.frame_s))))
    q_run = 0
    for f in range(fa, fb):
        if profile.eff_db[f] < profile.breath_floor_db - 1.5 or profile.sbr_weights[f] < 0.30:
            q_run += 1
            if q_run >= min_quiet_f:
                return True
        else:
            q_run = 0
    return False


def generate_independent_coarse_phrase_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[object]]:
    """Phase 5.1B + 5.2 (`P1B` + `P1B.2`): Generate phonetically verified coarse phrase candidates.

    Combines:
    1. Global monotonic phrase-to-vocal-island sequence DP (for anchor-free & high-disagreement lines).
    2. Bidirectional (forward AND backward) whole-phrase uncovered-island hopping.
    3. `P1B.2` Phonetic manner-of-articulation, syllable-nucleus, cross-stem isolation, and
       dual-pipeline corroboration verification gate (`verify_coarse_jump_phonetic_plausibility`).
    """
    from deepcuts.candidates import LineCandidate, _lines_nearly_identical
    from deepcuts.corrections import compute_line_disagreement_s

    out: dict[int, list[object]] = {}
    n_lines = len(cold_lines)
    if n_lines == 0 or profile.num_frames < 20:
        return out

    dis_observed = bool(has_machine_anchors) and not (
        len(cold_lines) == len(anchored_lines)
        and all(
            _lines_nearly_identical(cl, al, tol_s=1e-4)
            for cl, al in zip(cold_lines, anchored_lines, strict=True)
        )
    )
    line_disagreements = [
        compute_line_disagreement_s(cold_lines[i], anchored_lines[i])
        if (dis_observed and i < len(anchored_lines))
        else 0.0
        for i in range(n_lines)
    ]

    base_lines = anchored_lines if has_machine_anchors else cold_lines
    tau_syl = estimate_adaptive_syllable_duration_s(base_lines)
    units = extract_sung_phrase_units(profile)
    if not units:
        return out

    raw_verified_by_line: dict[int, list[tuple[float, Line]]] = {}

    def _verify_and_stage(
        li: int,
        ref_base_ln: Line,
        cand_ln: Line | None,
        raw_hint: float,
        *,
        coupled_push: bool = False,
    ) -> None:
        if cand_ln is None:
            return
        base_ex = [cold_lines[li], anchored_lines[li]] if has_machine_anchors else [cold_lines[li]]
        staged = [ln_s for _sc, ln_s in raw_verified_by_line.get(li, [])]
        if any(_lines_nearly_identical(cand_ln, ex, tol_s=0.035) for ex in (*base_ex, *staged)):
            return
        ok, cal_sc = verify_coarse_jump_phonetic_plausibility(
            ref_base_ln,
            cand_ln,
            profile,
            tau_syl,
            cold_line=cold_lines[li],
            anchored_line=anchored_lines[li] if li < len(anchored_lines) else None,
            disagreement_observed=dis_observed,
            line_disagreement_s=line_disagreements[li],
            coupled_push_from_prev=coupled_push,
        )
        if not ok:
            return
        blended_sc = round(max(0.15, min(2.4, 0.75 * cal_sc + 0.25 * raw_hint)), 4)
        raw_verified_by_line.setdefault(li, []).append((blended_sc, cand_ln))

    # 1) Global Monotonic Phrase-to-Island Sequence Alignment DP
    #    Primarily serves anchor-free songs; on dual-pipeline (`dis_observed`) songs, only consider
    #    lines with genuine `>850ms` cold-vs-anchored disagreement.
    dp_placements = _solve_global_phrase_island_alignment(cold_lines, units, tau_syl)
    for li, pl in enumerate(dp_placements):
        if pl is None:
            continue
        if dis_observed and line_disagreements[li] < 0.85:
            continue
        dp_s0, dp_e1, conf = pl
        ref_b = base_lines[li]
        c_s0, c_e1 = _bounds(cold_lines[li])
        if abs(dp_s0 - c_s0) >= 0.32 or abs(dp_e1 - c_e1) >= 0.50:
            prev_pushed = False
            if li > 0 and (li - 1) in raw_verified_by_line:
                prev_best_sc, prev_best_ln = max(raw_verified_by_line[li - 1], key=lambda x: x[0])
                if prev_best_sc >= 1.65 and _bounds(prev_best_ln)[1] > _bounds(ref_b)[0] + 0.02:
                    prev_pushed = True
            cand_dp = align_words_inside_span_dp(cold_lines[li], dp_s0, dp_e1, profile, tau_syl)
            _verify_and_stage(li, ref_b, cand_dp, conf, coupled_push=prev_pushed)

    # 2) Bidirectional Whole-Phrase Uncovered-Island Hopping (Forward & Backward!)
    origins = (
        (("anchored", anchored_lines), ("cold", cold_lines))
        if dis_observed
        else (("cold", cold_lines),)
    )
    for _orig_nm, src_lines in origins:
        for li in range(n_lines):
            ln = src_lines[li]
            if not _timed_idxs(ln):
                continue
            cur_s0, cur_e1 = _bounds(ln)
            prev_e1 = _bounds(src_lines[li - 1])[1] if li > 0 else 0.0
            next_s0 = _bounds(src_lines[li + 1])[0] if li + 1 < n_lines else profile.duration
            exp_dur = max(0.35, _line_syllables(ln) * tau_syl)
            all_nonlex = all(is_nonlexical_word(w.text) for w in ln.words)

            # 2A) Backward whole-phrase hop into uncovered vocal units in `[prev_e1 + 0.08 .. cur_s0 - 0.30]`
            if cur_s0 - prev_e1 >= 0.70:
                back_units = [
                    u for u in units if u.start_s >= prev_e1 + 0.04 and u.start_s <= cur_s0 - 0.30
                ]
                for idx_u, bu in enumerate(back_units[:2]):
                    end_u = bu.end_s
                    if (
                        end_u - bu.start_s < 0.75 * exp_dur
                        and idx_u + 1 < len(back_units)
                        and back_units[idx_u + 1].start_s - end_u <= 0.85
                    ):
                        end_u = min(cur_s0 - 0.04, back_units[idx_u + 1].end_s)
                    else:
                        end_u = min(
                            cur_s0 - 0.04,
                            max(
                                bu.end_s,
                                bu.start_s + min(exp_dur * 1.6, cur_s0 - bu.start_s - 0.04),
                            ),
                        )
                    if end_u - bu.start_s < (0.20 if all_nonlex else 0.32):
                        continue
                    cand_b = align_words_inside_span_dp(ln, bu.start_s, end_u, profile, tau_syl)
                    sc_b = 0.65 + 0.55 * bu.mean_sbr + 0.25 * min(1.5, bu.attack_strength)
                    _verify_and_stage(li, base_lines[li], cand_b, sc_b)

            # 2B) Forward whole-phrase hop into later vocal units in `[cur_s0 + 0.40 .. next_s0 - 0.20]`
            if next_s0 - cur_s0 >= 0.90:
                fwd_units = [
                    u for u in units if u.start_s >= cur_s0 + 0.40 and u.start_s <= next_s0 - 0.25
                ]
                fwd_ranked = sorted(
                    fwd_units,
                    key=lambda u: (
                        (0.45 if u.start_s >= cur_e1 - 0.15 else 0.0)
                        + 0.55 * u.mean_sbr
                        + 0.30 * min(1.5, u.attack_strength)
                        - 0.04 * abs((u.end_s - u.start_s) - exp_dur)
                    ),
                    reverse=True,
                )
                for fu in fwd_ranked[:2]:
                    # Guard against self-truncating the sung first half of a healthy line!
                    if fu.start_s < cur_e1 - 0.15 and not _discarded_prefix_is_defective_or_gapped(
                        profile, cur_s0, fu.start_s
                    ):
                        continue
                    end_f = min(next_s0 - 0.04, fu.end_s)
                    if end_f - fu.start_s < 0.75 * exp_dur:
                        later = [
                            u2
                            for u2 in units
                            if u2.start_s > fu.end_s
                            and u2.start_s - end_f <= 0.85
                            and u2.start_s < next_s0 - 0.15
                        ]
                        if later:
                            end_f = min(next_s0 - 0.04, later[0].end_s)
                    min_req_span = 0.20 if all_nonlex else max(0.32, 0.52 * exp_dur)
                    if end_f - fu.start_s < min_req_span:
                        continue
                    cand_f = align_words_inside_span_dp(ln, fu.start_s, end_f, profile, tau_syl)
                    sc_f = 0.65 + 0.55 * fu.mean_sbr + 0.25 * min(1.5, fu.attack_strength)
                    _verify_and_stage(li, base_lines[li], cand_f, sc_f)

    # Emit at most top-2 highest-phonetic-score verified coarse candidates per line, then prune
    # any orphaned musical-chairs candidate that has no valid non-overlapping path to line 0 & N-1!
    staged_top: dict[int, list[tuple[float, Line]]] = {}
    for li, items in raw_verified_by_line.items():
        items.sort(key=lambda pair: pair[0], reverse=True)
        staged_top[li] = items[:2]

    all_line_pools: list[list[Line]] = []
    for li in range(n_lines):
        row_lns = [cold_lines[li], anchored_lines[li]] if dis_observed else [cold_lines[li]]
        row_lns.extend(ln_c for _sc, ln_c in staged_top.get(li, []))
        all_line_pools.append(row_lns)

    fwd_ok: list[list[bool]] = [[True] * len(all_line_pools[0])]
    for li in range(1, n_lines):
        prev_ends = [
            _bounds(all_line_pools[li - 1][pi])[1] for pi, ok_p in enumerate(fwd_ok[li - 1]) if ok_p
        ]
        min_prev_e = min(prev_ends, default=0.0)
        fwd_ok.append([_bounds(ln_c)[0] >= min_prev_e - 1e-4 for ln_c in all_line_pools[li]])

    bwd_ok: list[list[bool]] = [[False] * len(all_line_pools[li]) for li in range(n_lines)]
    bwd_ok[n_lines - 1] = [True] * len(all_line_pools[n_lines - 1])
    for li in range(n_lines - 2, -1, -1):
        next_starts = [
            _bounds(all_line_pools[li + 1][ni])[0] for ni, ok_n in enumerate(bwd_ok[li + 1]) if ok_n
        ]
        max_next_s = max(next_starts, default=profile.duration + 10.0)
        bwd_ok[li] = [_bounds(ln_c)[1] <= max_next_s + 1e-4 for ln_c in all_line_pools[li]]

    base_cnt = 2 if dis_observed else 1
    for li, top_items in staged_top.items():
        kept = [
            LineCandidate(
                source="coarse_phrase",
                base_origin="coarse",
                line=cand_ln,
                generator_score=sc,
            )
            for k_off, (sc, cand_ln) in enumerate(top_items)
            if fwd_ok[li][base_cnt + k_off] and bwd_ok[li][base_cnt + k_off]
        ]
        if kept:
            out[li] = kept

    return out
