"""Phase 5.1A (`P1A`): Musical Structure, Acoustic Periodicity & Coupled Lead/Backing Canon Solver.

Provides three general, label-free mechanisms for structured & polyphonic vocal sections:
1. **Inline Parenthetical Role & Lead-Skeleton Decomposition (`infer_line_parenthetical_roles`):**
   Separates mixed call-and-response lines (e.g. `To the comfort (woah-oh, oh-oh-oh)`) into their
   primary `lead` lexical skeleton and inline/trailing `(parenthetical)` `backing` response tokens
   while leaving full-line parentheticals untouched unless explicitly tagged.
2. **Multi-Signal Acoustic Periodicity & Stacked-Bar Canon Candidate Generator
   (`detect_vocal_period_s`, `generate_periodic_structure_candidates`):**
   Detects repeating musical vamps/choruses/outros (`M >= 3` bars), estimates the repeating bar
   period `T` directly from multi-feature vocal autocorrelation (`shape_db`, `eff_db`,
   `onset_strength`, relative `f0_midi`), links preceding solo suffix templates (e.g. a climax line
   ending with `... to the comfort` right before an 8-bar `To the comfort (woah-oh)` canon), and
   jointly solves lead + backing response boundaries on the phase-folded ensemble bar profile.
3. **One-Click Studio Periodic Phrase Correction Propagation (`propagate_periodic_phrase_correction`):**
   Propagates a single human-verified bar across all periodic repetitions in a vamp/chorus using the
   audio-measured period `T` + local onset snapping, preserving vocal roles and melisma wipe curves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from deepcuts.acoustic_signals import (
    TrackAcousticProfile,
    estimate_adaptive_syllable_duration_s,
)
from deepcuts.evals import _est_word_syllables, check_silence_canyons
from deepcuts.models import Line, Word
from deepcuts.stages.align.matching import is_nonlexical_word


@dataclass(frozen=True)
class LineRoleDecomposition:
    """Decomposition of a `Line` into primary `lead` skeleton indices and `backing` response indices."""

    lead_indices: tuple[int, ...]
    backing_indices: tuple[int, ...]
    lead_skeleton_key: tuple[str, ...]
    full_key: tuple[str, ...]
    has_inline_backing_response: bool


@dataclass(frozen=True)
class PeriodEstimate:
    """Detected repeating musical period `period_s` inside an acoustic window `[t_lo, t_hi]`."""

    period_s: float
    confidence: float
    harmonic_consistency: float


def _norm_tok(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _timed_idxs(ln: Line) -> list[int]:
    return [i for i, w in enumerate(ln.words) if w.start is not None and w.end is not None]


def _bounds(ln: Line) -> tuple[float, float]:
    idxs = _timed_idxs(ln)
    if not idxs:
        return (0.0, 0.0)
    return (float(ln.words[idxs[0]].start), float(ln.words[idxs[-1]].end))  # type: ignore[arg-type]


def infer_line_parenthetical_roles(ln: Line) -> LineRoleDecomposition:
    """Decompose `ln` into `lead` skeleton words and inline/trailing `(parenthetical)` `backing` words.

    Full-line parentheticals (where *every* word in `ln` is enclosed in parentheses, such as
    standalone `(run away)` lines) are preserved as `lead` unless explicitly tagged `role='backing'`.
    """
    n = len(ln.words)
    if n == 0:
        return LineRoleDecomposition((), (), (), (), False)

    in_paren: list[bool] = [False] * n
    depth = 0
    for idx, w in enumerate(ln.words):
        raw = w.text.strip()
        opens = sum(1 for ch in raw if ch in "([")
        closes = sum(1 for ch in raw if ch in ")]")
        starts_open = raw.startswith(("(", "["))
        if starts_open or depth > 0:
            in_paren[idx] = True
        depth = max(0, depth + opens - closes)

    all_paren = all(in_paren)
    lead_idxs: list[int] = []
    back_idxs: list[int] = []

    for idx, w in enumerate(ln.words):
        if w.role == "backing":
            back_idxs.append(idx)
        elif w.role == "lead":
            lead_idxs.append(idx)
        elif in_paren[idx] and not all_paren or ln.role == "backing":
            back_idxs.append(idx)
        else:
            lead_idxs.append(idx)

    # Guarantee non-empty lead skeleton when all words were tagged backing
    if not lead_idxs:
        lead_idxs = list(range(n))
        back_idxs = []

    lead_key = tuple(t for t in (_norm_tok(ln.words[i].text) for i in lead_idxs) if t)
    full_key = tuple(t for t in (_norm_tok(w.text) for w in ln.words) if t)
    return LineRoleDecomposition(
        lead_indices=tuple(lead_idxs),
        backing_indices=tuple(back_idxs),
        lead_skeleton_key=lead_key,
        full_key=full_key,
        has_inline_backing_response=bool(back_idxs and lead_idxs),
    )


def detect_vocal_period_s(
    profile: TrackAcousticProfile,
    t_lo: float,
    t_hi: float,
    *,
    min_period_s: float = 1.6,
    max_period_s: float = 12.0,
    expected_period_s: float | None = None,
) -> PeriodEstimate | None:
    """Estimate repeating musical bar period `T` in `[t_lo, t_hi]` from multi-signal autocorrelation."""
    n_f = profile.num_frames
    if n_f < 40 or t_hi - t_lo < 2.0 * min_period_s:
        return None

    f0 = max(0, min(n_f - 1, profile.frame_at(max(0.0, t_lo))))
    f1 = max(f0 + 1, min(n_f, profile.frame_at(min(profile.duration, t_hi))))

    # Downsample to 40ms steps (`step = 2` frames) for fast, noise-robust spectral + envelope ACF
    step = 2
    dt = step * profile.frame_s
    tracts: list[tuple[float, ...]] = []
    envs: list[float] = []
    atts: list[float] = []
    pitches: list[float] = []
    voiced_flags: list[bool] = []

    voiced_all = [
        profile.f0_midi[f]
        for f in range(f0, f1)
        if profile.f0_voiced[f] and profile.f0_midi[f] > 0.0
    ]
    med_midi = sorted(voiced_all)[len(voiced_all) // 2] if voiced_all else 0.0

    for a in range(f0, f1, step):
        b = min(f1, a + step)
        cnt = max(1, b - a)
        t_vec = tuple(
            sum(profile.shape_db[f][band] for f in range(a, b)) / cnt for band in range(1, 8)
        )
        tracts.append(t_vec)
        mdb = sum(profile.eff_db[f] for f in range(a, b)) / cnt
        msbr = sum(profile.sbr_weights[f] for f in range(a, b)) / cnt
        envs.append(max(-1.0, min(1.5, ((mdb - profile.breath_floor_db) / 16.0) * msbr)))
        atts.append(
            max(
                profile.onset_strength[f] + 0.35 * profile.word_changepoint_score[f]
                for f in range(a, b)
            )
        )
        v_sub = [
            profile.f0_midi[f]
            for f in range(a, b)
            if profile.f0_voiced[f] and profile.f0_midi[f] > 0.0
        ]
        if v_sub and med_midi > 0.0:
            voiced_flags.append(True)
            pitches.append((sum(v_sub) / len(v_sub)) - med_midi)
        else:
            voiced_flags.append(False)
            pitches.append(0.0)

    n_steps = len(envs)
    lag_min = max(4, int(math.floor(min_period_s / dt)))
    lag_max = min(n_steps - 16, int(math.ceil(max_period_s / dt)))
    if lag_max <= lag_min:
        return None

    # Mean-center envelope, attack, and per-band vocal-tract shape
    env_mean = sum(envs) / n_steps
    env_c = [v - env_mean for v in envs]
    env_var = sum(v * v for v in env_c) / n_steps + 1e-6

    att_mean = sum(atts) / n_steps
    att_c = [v - att_mean for v in atts]
    att_var = sum(v * v for v in att_c) / n_steps + 1e-6

    tract_means = [sum(tr[b] for tr in tracts) / n_steps for b in range(7)]
    tract_c = [tuple(tr[b] - tract_means[b] for b in range(7)) for tr in tracts]
    tract_var = sum(sum(v * v for v in tc) for tc in tract_c) / n_steps + 1e-6

    acf: dict[int, float] = {}
    max_eval_lag = min(n_steps - 10, lag_max * 2 + 4)
    for lag in range(lag_min, max_eval_lag + 1):
        m = n_steps - lag
        if m < 10:
            break
        c_env = sum(env_c[i] * env_c[i + lag] for i in range(m)) / (m * env_var)
        c_att = sum(att_c[i] * att_c[i + lag] for i in range(m)) / (m * att_var)
        c_tr = sum(sum(tract_c[i][b] * tract_c[i + lag][b] for b in range(7)) for i in range(m)) / (
            m * tract_var
        )
        p_num = 0.0
        p_cnt = 0
        for i in range(m):
            if voiced_flags[i] and voiced_flags[i + lag]:
                p_num += math.exp(-abs(pitches[i] - pitches[i + lag]) / 1.75)
                p_cnt += 1
        c_f0 = (p_num / p_cnt - 0.35) if p_cnt >= 6 else 0.0
        acf[lag] = 0.42 * c_tr + 0.30 * c_env + 0.18 * c_att + 0.10 * c_f0

    best_lag = lag_min
    best_combined = -1e9
    best_harm = 0.0
    for lag in range(lag_min, lag_max + 1):
        r1 = acf.get(lag, -1.0)
        r2 = acf.get(2 * lag)
        comb = r1 if r2 is None else (0.68 * r1 + 0.32 * r2)
        # Gentle prior toward expected average bar duration when supplied (avoids 2x super-period)
        if expected_period_s is not None and expected_period_s > 0.5:
            ratio = (lag * dt) / expected_period_s
            if ratio < 0.58 or ratio > 1.65:
                comb -= 0.25
            else:
                comb -= 0.08 * abs(math.log(max(0.2, ratio)))
        if comb > best_combined:
            best_combined = comb
            best_lag = lag
            best_harm = r2 if r2 is not None else r1

    # Refine at 20ms frame resolution around `best_lag * step` (+-3 frames) + parabolic sub-frame peak
    center_f = best_lag * step
    fine_scores: dict[int, float] = {}
    f_span = f1 - f0
    p_env_mean = sum(profile.eff_db[f0:f1]) / max(1, f_span)
    p_env_c = [profile.eff_db[f] - p_env_mean for f in range(f0, f1)]
    p_env_var = sum(v * v for v in p_env_c) / max(1, f_span) + 1e-6
    p_att_c = [
        profile.onset_strength[f] + 0.35 * profile.word_changepoint_score[f] for f in range(f0, f1)
    ]
    p_att_mean = sum(p_att_c) / max(1, f_span)
    p_att_c = [v - p_att_mean for v in p_att_c]
    p_att_var = sum(v * v for v in p_att_c) / max(1, f_span) + 1e-6

    for lf in range(max(4, center_f - 4), min(f_span - 16, center_f + 5)):
        # Evaluate fundamental `lf` and `2*lf`, `3*lf` when inside span to eliminate cumulative multi-bar drift!
        h_sum = 0.0
        h_w = 0.0
        for mult, wt in ((1, 1.0), (2, 0.75), (3, 0.55)):
            mlf = mult * lf
            m = f_span - mlf
            if m < 20:
                continue
            ce = sum(p_env_c[i] * p_env_c[i + mlf] for i in range(m)) / (m * p_env_var)
            ca = sum(p_att_c[i] * p_att_c[i + mlf] for i in range(m)) / (m * p_att_var)
            h_sum += wt * (0.62 * ce + 0.38 * ca)
            h_w += wt
        fine_scores[lf] = (h_sum / h_w) if h_w > 0 else -1.0

    best_f = max(fine_scores, key=lambda k: fine_scores[k])
    s_l = fine_scores.get(best_f - 1, fine_scores[best_f])
    s_c = fine_scores[best_f]
    s_r = fine_scores.get(best_f + 1, fine_scores[best_f])
    denom = s_l - 2.0 * s_c + s_r
    delta_f = 0.0
    if abs(denom) > 1e-6 and s_c >= s_l and s_c >= s_r:
        delta_f = max(-0.5, min(0.5, 0.5 * (s_l - s_r) / denom))

    period_s = round((best_f + delta_f) * profile.frame_s, 4)
    conf = round(max(0.0, min(1.0, acf.get(best_lag, 0.0))), 4)
    if conf < 0.22:
        return None
    return PeriodEstimate(
        period_s=period_s,
        confidence=conf,
        harmonic_consistency=round(max(0.0, min(1.0, best_harm)), 4),
    )


def _lead_occurrence_quality(
    ln: Line,
    word_indices: tuple[int, ...],
    profile: TrackAcousticProfile,
    tau_syl_s: float,
) -> float:
    """Label-free acoustic quality of `ln`'s `word_indices` sub-phrase."""
    if not word_indices or profile.num_frames == 0:
        return -10.0
    ws = [ln.words[i] for i in word_indices]
    if any(w.start is None or w.end is None for w in ws):
        return -10.0
    s0 = float(ws[0].start)  # type: ignore[arg-type]
    e1 = float(ws[-1].end)  # type: ignore[arg-type]
    dur = e1 - s0
    if dur < 0.30:
        return -10.0

    v_sum = 0.0
    v_cnt = 0
    dur_pen = 0.0
    for k, w in enumerate(ws):
        ws_f, we_f = float(w.start), float(w.end)  # type: ignore[arg-type]
        wd = we_f - ws_f
        exp_d = max(0.14, _est_word_syllables(w.text) * tau_syl_s)
        if wd < 0.08:
            dur_pen += 1.1
        elif k < len(ws) - 1 and wd > max(1.15, 3.4 * exp_d):
            # Interior function/content word stretched unnaturally (e.g. 'the' stretched 1.6s!)
            dur_pen += min(2.2, (wd - 2.2 * exp_d) / 0.6)
        fa = profile.frame_at(ws_f)
        fb = max(fa + 1, min(profile.num_frames, profile.frame_at(we_f)))
        for f in range(fa, fb):
            aud = 1.0 if profile.eff_db[f] >= profile.breath_floor_db else 0.0
            v_sum += aud * profile.sbr_weights[f] * (1.0 - 0.35 * profile.cross_stem_coherence[f])
            v_cnt += 1
    cov = (v_sum / v_cnt) if v_cnt > 0 else 0.0
    sub_ln = Line(words=[w.model_copy(deep=True) for w in ws])
    canyons = check_silence_canyons([sub_ln], profile.eff_db, profile.frame_s)
    c_pen = sum(1.0 if c.severity == "error" else 0.45 for c in canyons)
    f_att = profile.frame_at(s0)
    att_bonus = min(0.8, 0.35 * profile.onset_strength[f_att])
    return 1.8 * cov + att_bonus - dur_pen - c_pen


def _partition_response_slot_on_folded_bar(
    resp_words: list[Word],
    slot_lo_s: float,
    slot_hi_s: float,
    fold_onset: list[float],
    fold_cp: list[float],
    fold_flux: list[float],
    fold_db: list[float],
    breath_floor_db: float,
    frame_s: float,
) -> tuple[list[float], list[float]]:
    """Place `R` parenthetical backing-response words across `[slot_lo_s, slot_hi_s]` on the
    phase-folded ensemble bar profile (`0 .. T`).
    """
    r_cnt = len(resp_words)
    n_fold = len(fold_db)
    if r_cnt == 0 or slot_hi_s <= slot_lo_s + 0.08 or n_fold == 0:
        step = max(0.05, (slot_hi_s - slot_lo_s) / max(1, r_cnt))
        return (
            [round(slot_lo_s + k * step, 3) for k in range(r_cnt)],
            [round(slot_lo_s + (k + 1) * step, 3) for k in range(r_cnt)],
        )

    f_center = max(0, min(n_fold - 1, int(round(slot_lo_s / frame_s))))
    f_hi = max(f_center + r_cnt, min(n_fold, int(round(slot_hi_s / frame_s))))

    # 1) Detect response entrance `f_ent` across the call-and-response handoff window
    #    `[slot_lo_s - 0.18s .. slot_lo_s + 0.18s]` (backing vocals frequently enter on the
    #    decay tail of the final lead vowel!).
    ent_lo = max(1, f_center - int(round(0.18 / frame_s)))
    max_ent_search = min(f_hi - r_cnt, f_center + max(2, int(round(0.18 / frame_s))))
    best_ent_f = f_center
    best_ent_sc = -1e9
    for f in range(ent_lo, max(ent_lo, max_ent_search) + 1):
        if fold_db[min(n_fold - 1, f + 1)] < breath_floor_db - 2.0:
            continue
        dist_s = (f - f_center) * frame_s
        prox = -0.60 * abs(dist_s)
        sc = fold_onset[f] + 0.55 * fold_cp[f] + 0.35 * fold_flux[f] + prox
        if sc > best_ent_sc:
            best_ent_sc = sc
            best_ent_f = f

    # Detect audible response tail `f_end` inside `[best_ent_f + r_cnt .. f_hi]`
    f_end = f_hi
    while f_end > best_ent_f + r_cnt + 2 and fold_db[f_end - 1] < breath_floor_db - 3.5:
        f_end -= 1

    ent_s = round(best_ent_f * frame_s, 3)
    end_s = round(max(ent_s + 0.08 * r_cnt, f_end * frame_s), 3)
    if r_cnt == 1:
        return ([ent_s], [end_s])

    # 2) Multi-word response (`r_cnt >= 2`, e.g. `(woah-oh,` / `oh-oh-oh)`):
    #    Find `r_cnt - 1` internal change-point splits combining articulatory flux + syllable ratios!
    syls = [max(1, _est_word_syllables(w.text)) for w in resp_words]
    tot_syl = sum(syls)
    total_frames = max(r_cnt * 3, f_end - best_ent_f)
    min_w_f = max(4, int(round(0.22 / frame_s)))

    if r_cnt == 2:
        # Ideal proportional split guided by syllable ratio, allowing flexible musical phrasing
        exp_frac = syls[0] / max(1, tot_syl)
        lo_split = best_ent_f + min_w_f
        hi_split = max(lo_split, f_end - min_w_f)
        best_sp = lo_split
        best_sp_sc = -1e9
        for f in range(lo_split, min(n_fold - 1, hi_split + 1)):
            frac = (f - best_ent_f) / max(1, total_frames)
            dur_prior = -1.15 * ((frac - exp_frac) ** 2)
            sc = 0.75 * fold_cp[f] + 0.65 * fold_onset[f] + 0.45 * fold_flux[f] + dur_prior
            if sc > best_sp_sc:
                best_sp_sc = sc
                best_sp = f
        sp_s = round(best_sp * frame_s, 3)
        return ([ent_s, sp_s], [sp_s, end_s])

    # General DP for `r_cnt >= 3` response words
    starts: list[float] = [ent_s]
    ends: list[float] = []
    cum_syl = 0
    prev_f = best_ent_f
    for k in range(r_cnt - 1):
        cum_syl += syls[k]
        target_f = best_ent_f + int(round((cum_syl / tot_syl) * total_frames))
        s_lo = max(prev_f + min_w_f, target_f - int(round(0.36 / frame_s)))
        s_hi = min(f_end - (r_cnt - 1 - k) * min_w_f, target_f + int(round(0.36 / frame_s)))
        if s_hi < s_lo:
            sp_f = max(prev_f + 2, min(f_end - 2, target_f))
        else:
            sp_f = max(
                range(s_lo, min(n_fold, s_hi + 1)),
                key=lambda f: (
                    0.75 * fold_cp[f]
                    + 0.65 * fold_onset[f]
                    + 0.40 * fold_flux[f]
                    - 0.03 * abs(f - target_f)
                ),
            )
        t_sp = round(sp_f * frame_s, 3)
        ends.append(t_sp)
        starts.append(t_sp)
        prev_f = sp_f
    ends.append(end_s)
    return (starts, ends)


def generate_periodic_structure_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    backing_profile: TrackAcousticProfile | None = None,
    has_machine_anchors: bool = True,
    min_repetitions: int = 3,
) -> dict[int, list[object]]:
    """Phase 5.1A (`P1A`): Generate phase-locked periodic vamp & coupled lead/backing canon candidates.

    Uses `profile` (`lead.wav` / primary vocal profile) for lead-skeleton phase-locking and
    `backing_profile` (`backing.wav` / full `vocals.wav` when available) for inline/trailing
    `(parenthetical)` backing-response boundary placement.
    """
    from deepcuts.candidates import LineCandidate, _clone_with_boundaries, _lines_nearly_identical

    out: dict[int, list[object]] = {}
    n_lines = len(cold_lines)
    if n_lines < min_repetitions or profile.num_frames < 40:
        return out
    b_prof = (
        backing_profile
        if (backing_profile is not None and backing_profile.num_frames == profile.num_frames)
        else profile
    )

    base_lines = anchored_lines if has_machine_anchors else cold_lines
    tau_syl = estimate_adaptive_syllable_duration_s(base_lines)
    decomps = [infer_line_parenthetical_roles(ln) for ln in base_lines]

    # Discover contiguous blocks `[i0 .. i1]` (`M >= min_repetitions`) sharing identical `lead_skeleton_key`
    blocks: list[tuple[int, int]] = []
    i = 0
    while i < n_lines:
        skel = decomps[i].lead_skeleton_key
        if len(skel) < 2 or not any(not is_nonlexical_word(tok) for tok in skel):
            i += 1
            continue
        j = i + 1
        while (
            j < n_lines
            and decomps[j].lead_skeleton_key == skel
            and decomps[j].full_key == decomps[i].full_key
        ):
            j += 1
        if j - i >= min_repetitions:
            blocks.append((i, j - 1))
        i = j

    for i0, i1 in blocks:
        m_bars = i1 - i0 + 1
        decomp = decomps[i0]
        skel = decomp.lead_skeleton_key
        k_skel = len(skel)

        # Safe outer window bounded by non-block neighbors
        hard_floor = 0.0
        if i0 > 0:
            hard_floor = (
                min(_bounds(cold_lines[i0 - 1])[1], _bounds(anchored_lines[i0 - 1])[1])
                if has_machine_anchors
                else _bounds(cold_lines[i0 - 1])[1]
            )
        hard_ceil = profile.duration
        if i1 + 1 < n_lines:
            hard_ceil = (
                max(_bounds(cold_lines[i1 + 1])[0], _bounds(anchored_lines[i1 + 1])[0])
                if has_machine_anchors
                else _bounds(cold_lines[i1 + 1])[0]
            )

        b_s0 = (
            min(_bounds(cold_lines[i0])[0], _bounds(anchored_lines[i0])[0])
            if has_machine_anchors
            else _bounds(cold_lines[i0])[0]
        )
        b_e1 = (
            max(_bounds(cold_lines[i1])[1], _bounds(anchored_lines[i1])[1])
            if has_machine_anchors
            else _bounds(cold_lines[i1])[1]
        )
        # Extend analysis window slightly to capture final bar tail if compressed early
        approx_bar_s = max(1.6, (b_e1 - b_s0) / max(1, m_bars))

        # Check if preceding line `i0 - 1` ends with a solo suffix matching `skel` (e.g. Dsco P20 -> P21..P28!)
        prev_suffix_template: tuple[Line, tuple[int, ...], float] | None = None
        if i0 > 0:
            prev_cand_lines = (
                (anchored_lines[i0 - 1], cold_lines[i0 - 1])
                if has_machine_anchors
                else (cold_lines[i0 - 1],)
            )
            for p_ln in prev_cand_lines:
                p_toks = [_norm_tok(w.text) for w in p_ln.words]
                if len(p_toks) >= k_skel and tuple(p_toks[-k_skel:]) == skel:
                    suf_idxs = tuple(range(len(p_ln.words) - k_skel, len(p_ln.words)))
                    q_suf = _lead_occurrence_quality(p_ln, suf_idxs, profile, tau_syl)
                    if q_suf > 0.35 and (
                        prev_suffix_template is None or q_suf > prev_suffix_template[2]
                    ):
                        prev_suffix_template = (p_ln, suf_idxs, q_suf)

        acf_lo = max(
            0.0, (b_s0 - approx_bar_s) if prev_suffix_template is not None else (b_s0 - 0.5)
        )
        acf_hi = min(profile.duration, hard_ceil, b_e1 + 1.2 * approx_bar_s)
        per = detect_vocal_period_s(
            profile,
            acf_lo,
            acf_hi,
            min_period_s=max(1.5, 0.55 * approx_bar_s),
            max_period_s=min(12.0, 1.65 * approx_bar_s + 1.0),
            expected_period_s=approx_bar_s,
        )
        if per is None:
            continue
        period_s = per.period_s

        # Measure how well the incoming phonetic alignment `base_lines[i0..i1]` already conforms
        # to a consistent periodic grid near `period_s`. If a pure single-stream solo chorus
        # (`not decomp.has_inline_backing_response`) is ALREADY evenly spaced (`own_resid <= 0.55s`)
        # within 16% of `period_s`, Qwen3/CTC already nailed the periodic chorus — never override
        # its phonetic word boundaries with a blind onset-accent shift!
        base_block_s0s = [_bounds(base_lines[i0 + k])[0] for k in range(m_bars)]
        own_slopes = sorted(
            (base_block_s0s[b] - base_block_s0s[a]) / (b - a)
            for a in range(m_bars)
            for b in range(a + 1, m_bars)
            if base_block_s0s[b] > base_block_s0s[a] + 0.3
        )
        t_own = (
            (
                own_slopes[len(own_slopes) // 2]
                if len(own_slopes) % 2 == 1
                else 0.5 * (own_slopes[len(own_slopes) // 2 - 1] + own_slopes[len(own_slopes) // 2])
            )
            if own_slopes
            else period_s
        )
        own_phases = sorted(base_block_s0s[k] - k * t_own for k in range(m_bars))
        t0_own = (
            own_phases[m_bars // 2]
            if m_bars % 2 == 1
            else 0.5 * (own_phases[m_bars // 2 - 1] + own_phases[m_bars // 2])
        )
        own_resid = max(abs(base_block_s0s[k] - (t0_own + k * t_own)) for k in range(m_bars))
        phase_ests = sorted(base_block_s0s[k] - k * period_s for k in range(m_bars))
        t0_med = (
            phase_ests[m_bars // 2]
            if m_bars % 2 == 1
            else 0.5 * (phase_ests[m_bars // 2 - 1] + phase_ests[m_bars // 2])
        )
        if (
            not decomp.has_inline_backing_response
            and own_resid <= 0.55
            and abs(t_own - period_s) / max(1.0, period_s) <= 0.16
        ):
            continue

        # Select cleanest lead-skeleton template `(rel_lead_starts, rel_lead_ends)`.
        # When the repeating block has overlapping backing responses (`has_inline_backing_response`),
        # an adjacent solo occurrence right before the canon enters (`prev_suffix_template`) is the
        # ONLY uncontaminated measurement of the solo lead phrase duration and takes priority.
        best_lead_q = -1e9
        best_lead_ln: Line | None = None
        best_lead_idxs: tuple[int, ...] = decomp.lead_indices
        used_uncontaminated_solo_tpl = False

        if prev_suffix_template is not None:
            p_ln, suf_idxs, q_suf = prev_suffix_template
            p_suf_s0 = float(p_ln.words[suf_idxs[0]].start or 0.0)
            if abs((p_suf_s0 + period_s) - b_s0) <= 0.55 * period_s:
                best_lead_q = q_suf + (2.50 if decomp.has_inline_backing_response else 0.35)
                best_lead_ln = p_ln
                best_lead_idxs = suf_idxs
                used_uncontaminated_solo_tpl = decomp.has_inline_backing_response

        for li in range(i0, i1 + 1):
            cand_lns = (
                (anchored_lines[li], cold_lines[li]) if has_machine_anchors else (cold_lines[li],)
            )
            for c_ln in cand_lns:
                q = _lead_occurrence_quality(c_ln, decomp.lead_indices, profile, tau_syl)
                if q > best_lead_q:
                    best_lead_q = q
                    best_lead_ln = c_ln
                    best_lead_idxs = decomp.lead_indices
                    used_uncontaminated_solo_tpl = False

        if best_lead_ln is None or best_lead_q < 0.25:
            continue

        tpl_s0 = float(best_lead_ln.words[best_lead_idxs[0]].start or 0.0)
        rel_lead_starts = [
            max(0.0, float(best_lead_ln.words[wi].start or tpl_s0) - tpl_s0)
            for wi in best_lead_idxs
        ]
        rel_lead_ends = [
            max(rel_lead_starts[k] + 0.06, float(best_lead_ln.words[wi].end or tpl_s0) - tpl_s0)
            for k, wi in enumerate(best_lead_idxs)
        ]
        # Clamp lead skeleton end inside `[0, 0.88 * period_s]` when trailing backing response exists
        has_trailing_resp = bool(
            decomp.backing_indices and min(decomp.backing_indices) > max(decomp.lead_indices)
        )
        max_lead_span = (0.76 * period_s) if has_trailing_resp else (0.96 * period_s)
        if rel_lead_ends[-1] > max_lead_span and rel_lead_ends[-1] > 0.1:
            scale = max_lead_span / rel_lead_ends[-1]
            rel_lead_starts = [round(v * scale, 4) for v in rel_lead_starts]
            rel_lead_ends = [
                round(max(rel_lead_starts[k] + 0.05, v * scale), 4)
                for k, v in enumerate(rel_lead_ends)
            ]

        # Phase-lock bar 0 onset `t0` maximizing stacked M-bar onset & voiced coverage
        if prev_suffix_template is not None:
            p_ln, suf_idxs, _qs = prev_suffix_template
            p_suf_s0 = float(p_ln.words[suf_idxs[0]].start or 0.0)
            pred_t0 = p_suf_s0 + period_s
            if abs(pred_t0 - b_s0) <= 0.55 * period_s:
                t0_lo = max(hard_floor + 0.02, pred_t0 - 0.24)
                t0_hi = min(hard_ceil - (m_bars - 0.15) * period_s, pred_t0 + 0.24)
            else:
                t0_lo = max(hard_floor + 0.02, b_s0 - 0.65 * period_s)
                t0_hi = min(hard_ceil - (m_bars - 0.15) * period_s, b_s0 + 0.65 * period_s)
        else:
            t0_lo = max(hard_floor + 0.02, b_s0 - 0.65 * period_s)
            t0_hi = min(hard_ceil - (m_bars - 0.15) * period_s, b_s0 + 0.65 * period_s)

        if t0_hi < t0_lo:
            t0_lo = max(hard_floor, b_s0 - 0.12)
            t0_hi = max(t0_lo, b_s0 + 0.12)

        best_t0 = b_s0
        best_phase_sc = -1e9
        n_f = profile.num_frames
        lead_dur_f = max(2, int(round(rel_lead_ends[-1] / profile.frame_s)))
        f_t0_lo = profile.frame_at(t0_lo)
        f_t0_hi = max(f_t0_lo, profile.frame_at(t0_hi))
        for f_cand in range(f_t0_lo, f_t0_hi + 1):
            cand_t0 = f_cand * profile.frame_s
            sc = 0.0
            for k in range(m_bars):
                bk_s = cand_t0 + k * period_s
                fk = profile.frame_at(bk_s)
                if fk >= n_f - 2:
                    sc -= 2.0
                    continue
                att = (
                    max(profile.onset_strength[max(0, fk - 1) : min(n_f, fk + 2)])
                    + 0.40 * profile.word_changepoint_score[fk]
                )
                # Voiced SBR support across lead span
                fk_end = min(n_f, fk + lead_dur_f)
                v_sup = sum(
                    (1.0 if profile.eff_db[f] >= profile.breath_floor_db else 0.0)
                    * profile.sbr_weights[f]
                    for f in range(fk, max(fk + 1, fk_end))
                ) / max(1, fk_end - fk)
                sc += att + 1.35 * v_sup
            if prev_suffix_template is not None:
                p_suf_s0 = float(
                    prev_suffix_template[0].words[prev_suffix_template[1][0]].start or 0.0
                )
                sc -= 0.75 * abs(cand_t0 - (p_suf_s0 + period_s))
            else:
                sc -= 0.45 * abs(cand_t0 - t0_med)
            if sc > best_phase_sc:
                best_phase_sc = sc
                best_t0 = cand_t0

        # Build phase-folded ensemble bar profiles `[0 .. period_s)` across all `m_bars` repetitions:
        # - `fold_*` from `profile` (lead stem) for lead boundaries
        # - `bfold_*` from `b_prof` (backing / full vocal stem) for parenthetical backing responses!
        bar_frames = max(8, int(round(period_s / profile.frame_s)))
        fold_onset = [0.0] * bar_frames
        fold_cp = [0.0] * bar_frames
        fold_db = [0.0] * bar_frames
        bfold_onset = [0.0] * bar_frames
        bfold_cp = [0.0] * bar_frames
        bfold_flux = [0.0] * bar_frames
        bfold_db = [0.0] * bar_frames
        for u in range(bar_frames):
            cnt_u = 0
            for k in range(m_bars):
                f_abs = profile.frame_at(best_t0 + k * period_s) + u
                if 0 <= f_abs < n_f:
                    fold_onset[u] += profile.onset_strength[f_abs]
                    fold_cp[u] += profile.word_changepoint_score[f_abs]
                    fold_db[u] += profile.eff_db[f_abs]
                    bfold_onset[u] += b_prof.onset_strength[f_abs]
                    bfold_cp[u] += b_prof.word_changepoint_score[f_abs]
                    bfold_flux[u] += b_prof.articulatory_flux[f_abs]
                    bfold_db[u] += b_prof.eff_db[f_abs]
                    cnt_u += 1
            if cnt_u > 0:
                fold_onset[u] /= cnt_u
                fold_cp[u] /= cnt_u
                fold_db[u] /= cnt_u
                bfold_onset[u] /= cnt_u
                bfold_cp[u] /= cnt_u
                bfold_flux[u] /= cnt_u
                bfold_db[u] /= cnt_u

        # Align obstruent consonant pre-attack on `best_t0` if word 0 begins with plosive/fricative
        first_w_clean = _norm_tok(base_lines[i0].words[0].text)
        if first_w_clean.startswith(tuple("tpkbdgfszcvhj")):
            # If the folded frame right before u=0 (-20..-40ms) already has a sharp consonant rise, shift `best_t0` back
            pre_shift_f = 0
            for back_f in (1, 2):
                cnt_rise = 0
                for k in range(m_bars):
                    fa = profile.frame_at(best_t0 + k * period_s) - back_f
                    if 1 <= fa < n_f and (
                        profile.eff_db[fa] >= profile.breath_floor_db - 1.5
                        and profile.eff_db[fa] - profile.eff_db[fa - 1] >= 2.2
                    ):
                        cnt_rise += 1
                if cnt_rise >= (m_bars + 1) // 2:
                    pre_shift_f = back_f
            if pre_shift_f > 0:
                best_t0 = max(hard_floor, best_t0 - pre_shift_f * profile.frame_s)

        # Solve relative `[0 .. period_s)` template for ALL words in the block line (lead + backing!)
        n_words = len(base_lines[i0].words)
        rel_all_starts = [0.0] * n_words
        rel_all_ends = [0.1] * n_words

        # Also check median in-block relative starts for short function words if solo template compressed word 0
        for k_l, wi in enumerate(decomp.lead_indices):
            s_rel = rel_lead_starts[k_l]
            e_rel = rel_lead_ends[k_l]
            if k_l > 0:
                uf = max(1, min(bar_frames - 2, int(round(s_rel / profile.frame_s))))
                rad_u = 1 if used_uncontaminated_solo_tpl else 2
                best_uf = max(
                    range(max(1, uf - rad_u), min(bar_frames - 1, uf + rad_u + 1)),
                    key=lambda u: fold_onset[u] + 0.55 * fold_cp[u] - 0.14 * abs(u - uf),
                )
                snapped = round(best_uf * profile.frame_s, 3)
                prev_li_w = decomp.lead_indices[k_l - 1]
                if snapped > rel_all_starts[prev_li_w] + 0.08 and snapped < e_rel - 0.08:
                    s_rel = snapped
                    rel_all_ends[prev_li_w] = snapped
            rel_all_starts[wi] = round(s_rel, 3)
            rel_all_ends[wi] = round(e_rel, 3)

        # Solve contiguous runs of `backing_indices` on the backing vocal stream `bfold_*`!
        if decomp.backing_indices:
            b_runs: list[list[int]] = []
            for bi in decomp.backing_indices:
                if b_runs and bi == b_runs[-1][-1] + 1:
                    b_runs[-1].append(bi)
                else:
                    b_runs.append([bi])

            for run in b_runs:
                r_first, r_last = run[0], run[-1]
                prev_lead = [li_w for li_w in decomp.lead_indices if li_w < r_first]
                next_lead = [li_w for li_w in decomp.lead_indices if li_w > r_last]
                slot_lo = rel_all_ends[prev_lead[-1]] if prev_lead else 0.0
                slot_hi = (
                    max(slot_lo + 0.12, rel_all_starts[next_lead[0]] - 0.02)
                    if next_lead
                    else max(slot_lo + 0.16, period_s - 0.04)
                )
                if prev_lead and next_lead and rel_all_starts[next_lead[0]] <= slot_lo + 0.18:
                    p_li = prev_lead[-1]
                    slot_lo = round(
                        0.5 * (rel_all_starts[p_li] + rel_all_ends[p_li]),
                        3,
                    )
                    rel_all_ends[p_li] = slot_lo
                    slot_hi = max(slot_lo + 0.12, rel_all_starts[next_lead[0]])

                r_words = [base_lines[i0].words[wi] for wi in run]
                r_starts, r_ends = _partition_response_slot_on_folded_bar(
                    r_words,
                    slot_lo,
                    slot_hi,
                    bfold_onset,
                    bfold_cp,
                    bfold_flux,
                    bfold_db,
                    b_prof.breath_floor_db,
                    profile.frame_s,
                )
                if prev_lead and r_starts and r_starts[0] < rel_all_ends[prev_lead[-1]]:
                    p_li = prev_lead[-1]
                    rel_all_ends[p_li] = max(
                        round(rel_all_starts[p_li] + 0.08, 3),
                        round(r_starts[0] - 0.02, 3),
                    )
                for rk, wi in enumerate(run):
                    rel_all_starts[wi] = r_starts[rk]
                    rel_all_ends[wi] = r_ends[rk]

        # Emit strictly monotonic, non-overlapping per-bar candidates across `k = 0 .. m_bars - 1`
        prev_bar_end = hard_floor
        gen_score = round(
            min(2.4, 0.95 + 1.25 * per.confidence + 0.35 * per.harmonic_consistency), 4
        )
        for k in range(m_bars):
            li = i0 + k
            bar_t0 = best_t0 + k * period_s
            next_bar_t0 = (best_t0 + (k + 1) * period_s) if k < m_bars - 1 else hard_ceil

            # Local +-60ms bar-0 attack polish on bar `k`
            f_bar = profile.frame_at(bar_t0)
            lo_f = max(profile.frame_at(prev_bar_end), f_bar - 3)
            hi_f = min(n_f - 2, f_bar + 3)
            if hi_f >= lo_f:
                best_fb = max(
                    range(lo_f, hi_f + 1),
                    key=lambda f: (
                        profile.onset_strength[f]
                        + 0.40 * profile.word_changepoint_score[f]
                        - 0.12 * abs(f - f_bar)
                        if profile.eff_db[min(n_f - 1, f + 1)] >= profile.breath_floor_db - 2.0
                        else -2.0
                    ),
                )
                snapped_bar_t0 = best_fb * profile.frame_s
                delta_b = snapped_bar_t0 - bar_t0 if abs(snapped_bar_t0 - bar_t0) <= 0.065 else 0.0
            else:
                delta_b = 0.0

            abs_starts = [
                max(prev_bar_end, round(bar_t0 + delta_b + rs, 3)) for rs in rel_all_starts
            ]
            abs_ends = [round(bar_t0 + delta_b + re, 3) for re in rel_all_ends]

            # Clamp bar end cleanly before `next_bar_t0` (and extend final bar outro hold if audible!)
            if k < m_bars - 1:
                ceil_k = round(next_bar_t0 - 0.02, 3)
                abs_ends[-1] = min(abs_ends[-1], ceil_k)
            else:
                # Final bar of vamp: allow final sustained vowel/echo to ring until vocal drops below breath floor
                f_tail = profile.frame_at(abs_ends[-1])
                f_max_tail = min(n_f, profile.frame_at(min(hard_ceil, abs_ends[-1] + 3.2)))
                while (
                    f_tail < f_max_tail
                    and profile.eff_db[f_tail] >= profile.breath_floor_db
                    and profile.sbr_weights[f_tail] >= 0.35
                ):
                    f_tail += 1
                abs_ends[-1] = round(max(abs_ends[-1], min(hard_ceil, f_tail * profile.frame_s)), 3)

            base_ln = base_lines[li]
            cand_ln = _clone_with_boundaries(
                base_ln,
                abs_starts,
                abs_ends,
                provenance_tag="cand_periodic_structure",
            )
            if cand_ln is None:
                continue

            # Preserve explicit roles and tag inferred inline parenthetical backing words
            if decomp.has_inline_backing_response:
                for bi in decomp.backing_indices:
                    if cand_ln.words[bi].role is None:
                        cand_ln.words[bi].role = "backing"

            prev_bar_end = float(cand_ln.words[-1].end or prev_bar_end)
            dup = _lines_nearly_identical(cand_ln, cold_lines[li]) or (
                has_machine_anchors and _lines_nearly_identical(cand_ln, anchored_lines[li])
            )
            if not dup:
                out.setdefault(li, []).append(
                    LineCandidate(
                        source="periodic_structure",
                        base_origin="periodic",
                        line=cand_ln,
                        generator_score=gen_score,
                    )
                )

    return out


def propagate_periodic_phrase_correction(
    lines: list[Line],
    corrected_line_idx: int,
    corrected_line: Line,
    profile: TrackAcousticProfile | None = None,
    *,
    target_indices: list[int] | None = None,
    snap_window_s: float = 0.04,
) -> dict[int, Line]:
    """Propagate a single human-corrected bar (`corrected_line` at `corrected_line_idx`) across all
    periodic repetitions in the same repeating section, preserving relative word timings, vocal
    roles (`lead` / `backing`), and relative melisma `curve` keypoints.
    """
    n_lines = len(lines)
    if not (0 <= corrected_line_idx < n_lines):
        return {}
    ref_idxs = _timed_idxs(corrected_line)
    if not ref_idxs:
        return {}

    ref_decomp = infer_line_parenthetical_roles(corrected_line)
    if target_indices is not None:
        targets = [i for i in target_indices if 0 <= i < n_lines and i != corrected_line_idx]
    else:
        # Expand contiguous block sharing identical `full_key` around `corrected_line_idx`
        lo = corrected_line_idx
        while (
            lo > 0 and infer_line_parenthetical_roles(lines[lo - 1]).full_key == ref_decomp.full_key
        ):
            lo -= 1
        hi = corrected_line_idx
        while (
            hi + 1 < n_lines
            and infer_line_parenthetical_roles(lines[hi + 1]).full_key == ref_decomp.full_key
        ):
            hi += 1
        targets = [i for i in range(lo, hi + 1) if i != corrected_line_idx]

    if not targets:
        return {}

    all_block = sorted([corrected_line_idx, *targets])
    m_bars = all_block[-1] - all_block[0] + 1
    ref_s0, ref_e1 = _bounds(corrected_line)
    ref_span = max(0.5, ref_e1 - ref_s0)

    # Estimate nominal bar spacing `typical_bar_s` using block onset progression and non-final bar
    # spans so a sustained final outro note (e.g. Dsco P28's 5.78s hold vs 3.56s bar!) NEVER forces
    # `min_period_s > T` and doubles the estimated period to `2*T`!
    block_s0s = [
        ref_s0 if idx == corrected_line_idx else _bounds(lines[idx])[0] for idx in all_block
    ]
    onset_diffs = [
        (sb - sa) / (b - a)
        for (a, sa), (b, sb) in zip(
            zip(all_block, block_s0s, strict=True),
            zip(all_block[1:], block_s0s[1:], strict=True),
            strict=False,
        )
        if b > a and sb > sa + 0.5
    ]
    nonfinal_spans = [
        (
            ref_span
            if idx == corrected_line_idx
            else (_bounds(lines[idx])[1] - _bounds(lines[idx])[0])
        )
        for idx in all_block[:-1]
    ]
    nonfinal_spans = [sp for sp in nonfinal_spans if sp > 0.5]
    if m_bars >= 3 and block_s0s[-1] > block_s0s[0] + 1.0:
        macro_bar_s = (block_s0s[-1] - block_s0s[0]) / max(1, all_block[-1] - all_block[0])
    elif onset_diffs:
        macro_bar_s = sorted(onset_diffs)[len(onset_diffs) // 2]
    elif nonfinal_spans:
        macro_bar_s = sorted(nonfinal_spans)[len(nonfinal_spans) // 2]
    else:
        macro_bar_s = ref_span
    typical_bar_s = max(1.2, macro_bar_s)

    # Estimate repeating period `T` from audio profile first, bounded around `typical_bar_s`
    period_s: float | None = None
    if profile is not None and profile.num_frames >= 40:
        b_lo = min(block_s0s[0], ref_s0) - 0.5
        b_hi = max(_bounds(lines[all_block[-1]])[1], block_s0s[0] + m_bars * typical_bar_s) + 1.0
        est = detect_vocal_period_s(
            profile,
            max(0.0, b_lo),
            min(profile.duration, b_hi),
            min_period_s=max(1.2, 0.62 * typical_bar_s),
            max_period_s=min(14.0, 1.55 * typical_bar_s),
            expected_period_s=typical_bar_s,
        )
        if est is not None:
            period_s = est.period_s

    if period_s is None:
        period_s = (
            sorted(onset_diffs)[len(onset_diffs) // 2]
            if onset_diffs
            else round(typical_bar_s + 0.06, 3)
        )

    rel_starts = [float(corrected_line.words[wi].start) - ref_s0 for wi in ref_idxs]  # type: ignore[arg-type]
    rel_ends = [float(corrected_line.words[wi].end) - ref_s0 for wi in ref_idxs]  # type: ignore[arg-type]
    last_block_idx = all_block[-1]

    propagated: dict[int, Line] = {}
    for tgt_li in sorted(targets):
        if len(lines[tgt_li].words) != len(corrected_line.words):
            continue
        bar_offset = (tgt_li - corrected_line_idx) * period_s
        tgt_s0 = ref_s0 + bar_offset

        if profile is not None and snap_window_s > 0.0 and profile.num_frames > 10:
            fc = profile.frame_at(tgt_s0)
            rad = max(1, int(round(snap_window_s / profile.frame_s)))
            lo_f = max(0, fc - rad)
            hi_f = min(profile.num_frames - 2, fc + rad)
            if hi_f >= lo_f:
                best_f = max(
                    range(lo_f, hi_f + 1),
                    key=lambda f: (
                        profile.onset_strength[f]
                        + 0.40 * profile.word_changepoint_score[f]
                        - 0.18 * abs(f - fc)
                    ),
                )
                tgt_s0 = best_f * profile.frame_s

        new_words: list[Word] = []
        prev_e = 0.0
        max_nonfinal_end = round(tgt_s0 + period_s - 0.04, 3)
        for wi, tgt_w in enumerate(lines[tgt_li].words):
            ref_w = corrected_line.words[wi]
            cw = tgt_w.model_copy(deep=True)
            cw.role = ref_w.role if ref_w.role is not None else cw.role
            if wi in ref_idxs:
                k = ref_idxs.index(wi)
                ns = round(max(prev_e, tgt_s0 + rel_starts[k]), 3)
                ne = round(max(ns + 0.04, tgt_s0 + rel_ends[k]), 3)
                # Clamp non-final bars' final sustained word before the next bar's entrance
                # when propagating backward from a final bar with an outro ring-out (e.g. P28 -> P21..P27)
                if k == len(ref_idxs) - 1 and tgt_li < last_block_idx and ne > max_nonfinal_end:
                    ne = max(round(ns + 0.06, 3), max_nonfinal_end)
                # Preserve existing final outro hold when propagating forward onto the final bar
                elif k == len(ref_idxs) - 1 and tgt_li == last_block_idx and tgt_w.end is not None:
                    orig_end = float(tgt_w.end)
                    if ns < orig_end <= ns + 2.2 * period_s and orig_end > ne:
                        ne = round(orig_end, 3)
                cw.start = ns
                cw.end = ne
                cw.provenance = "periodic_propagation"
                prev_e = ne
                if ref_w.curve:
                    shift_k = ns - float(ref_w.start or 0.0)
                    cw.curve = [
                        (round(min(ne, max(ns, t_pt + shift_k)), 3), pct)
                        for t_pt, pct in ref_w.curve
                    ]
            new_words.append(cw)

        new_ln = lines[tgt_li].model_copy(deep=True)
        new_ln.words = new_words
        if corrected_line.role is not None:
            new_ln.role = corrected_line.role
        propagated[tgt_li] = new_ln

    return propagated
