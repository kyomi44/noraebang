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


def generate_independent_coarse_phrase_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[object]]:
    """Phase 5.1B (`P1B`): Generate independent coarse phrase-placement candidates (`coarse_phrase`).

    Combines:
    1. Global monotonic phrase-to-vocal-island sequence DP (recovering multi-line stanza drift).
    2. Bidirectional (forward AND backward) whole-phrase uncovered-island hopping.
    """
    from deepcuts.candidates import LineCandidate, _lines_nearly_identical

    out: dict[int, list[object]] = {}
    n_lines = len(cold_lines)
    if n_lines == 0 or profile.num_frames < 20:
        return out

    base_lines = anchored_lines if has_machine_anchors else cold_lines
    tau_syl = estimate_adaptive_syllable_duration_s(base_lines)
    units = extract_sung_phrase_units(profile)
    if not units:
        return out

    def _emit_if_distinct(li: int, cand_ln: Line | None, score: float) -> None:
        if cand_ln is None:
            return
        base_ex = [cold_lines[li], anchored_lines[li]] if has_machine_anchors else [cold_lines[li]]
        existing = base_ex + [c.line for c in out.get(li, [])]  # type: ignore[attr-defined]
        if any(_lines_nearly_identical(cand_ln, ex, tol_s=0.035) for ex in existing):
            return
        out.setdefault(li, []).append(
            LineCandidate(
                source="coarse_phrase",
                base_origin="coarse",
                line=cand_ln,
                generator_score=round(max(0.1, min(2.4, score)), 4),
            )
        )

    # 1) Global Monotonic Phrase-to-Island Sequence Alignment DP
    dp_placements = _solve_global_phrase_island_alignment(cold_lines, units, tau_syl)
    for li, pl in enumerate(dp_placements):
        if pl is None:
            continue
        dp_s0, dp_e1, conf = pl
        c_s0, c_e1 = _bounds(cold_lines[li])
        # Emit whenever global phrase DP proposes a distinct coarse placement (>= 320ms shift)
        if abs(dp_s0 - c_s0) >= 0.32 or abs(dp_e1 - c_e1) >= 0.50:
            cand_dp = align_words_inside_span_dp(cold_lines[li], dp_s0, dp_e1, profile, tau_syl)
            _emit_if_distinct(li, cand_dp, conf)

    # 2) Bidirectional Whole-Phrase Uncovered-Island Hopping (Forward & Backward!)
    origins = (
        (("anchored", anchored_lines), ("cold", cold_lines))
        if has_machine_anchors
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
                    # Group up to 2 adjacent uncovered units if needed to cover `exp_dur`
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
                    _emit_if_distinct(li, cand_b, sc_b)

            # 2B) Forward whole-phrase hop into later vocal units in `[cur_s0 + 0.40 .. next_s0 - 0.20]`
            #     (Recovers early-placed lines like Dean Blunt P11/P14/P18-P21 & Jamendo intro drifts!)
            if next_s0 - cur_s0 >= 0.90:
                fwd_units = [
                    u for u in units if u.start_s >= cur_s0 + 0.40 and u.start_s <= next_s0 - 0.25
                ]
                # Prioritize the strongest uncovered units in `[cur_e1 - 0.10 .. next_s0]` AND internal restarts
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
                    # Combine with following unit inside `next_s0` if `fu` is shorter than `0.75 * exp_dur`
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
                    if end_f - fu.start_s < (0.20 if all_nonlex else 0.32):
                        continue
                    cand_f = align_words_inside_span_dp(ln, fu.start_s, end_f, profile, tau_syl)
                    sc_f = 0.65 + 0.55 * fu.mean_sbr + 0.25 * min(1.5, fu.attack_strength)
                    _emit_if_distinct(li, cand_f, sc_f)

    return out
