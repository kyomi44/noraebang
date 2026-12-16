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


def _full_alnum_key(ln: Line) -> tuple[str, ...]:
    """Editorial-invariant alphanumeric token sequence for `ln` (ignores parentheses/punctuation/roles)."""
    return tuple(t for t in (_norm_tok(w.text) for w in ln.words) if t)


def _discover_periodic_bar_split(
    full_key: tuple[str, ...],
    n_words: int,
    prev_cand_lines: tuple[Line, ...],
    profile: TrackAcousticProfile,
    backing_profile: TrackAcousticProfile | None,
    b_s0: float,
    b_e1: float,
    tau_syl: float,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    bool,
    tuple[Line, tuple[int, ...], float] | None,
]:
    """Decompose a `n_words` periodic bar into `(lead_indices, resp_indices, has_two_part_split, prev_suffix_tpl)`
    strictly from normalized alphanumeric tokens and acoustic stems (zero dependence on `Word.role`,
    `Line.role`, or `(parentheses)`).
    """
    if len(full_key) != n_words or n_words < 2:
        return (tuple(range(n_words)), (), False, None)

    # Signal 1: Preceding line `i0 - 1` ends with a clean solo phrase matching `full_key[:k_pref]`
    # (`2 <= k_pref < n_words`, e.g. climax solo `... to the comfort` -> 8-bar `To the comfort woah-oh oh-oh`)
    best_split_tpl: tuple[int, Line, tuple[int, ...], float] | None = None
    best_full_tpl: tuple[Line, tuple[int, ...], float] | None = None
    for p_ln in prev_cand_lines:
        p_toks = [_norm_tok(w.text) for w in p_ln.words]
        for k_pref in range(n_words - 1, 1, -1):
            pref = full_key[:k_pref]
            if not any(not is_nonlexical_word(t) for t in pref):
                continue
            if len(p_toks) >= k_pref and tuple(p_toks[-k_pref:]) == pref:
                suf_idxs = tuple(range(len(p_ln.words) - k_pref, len(p_ln.words)))
                q_suf = _lead_occurrence_quality(p_ln, suf_idxs, profile, tau_syl)
                if q_suf > 0.35 and (best_split_tpl is None or q_suf > best_split_tpl[3]):
                    best_split_tpl = (k_pref, p_ln, suf_idxs, q_suf)
        if len(p_toks) >= n_words and tuple(p_toks[-n_words:]) == full_key:
            suf_idxs_full = tuple(range(len(p_ln.words) - n_words, len(p_ln.words)))
            q_full = _lead_occurrence_quality(p_ln, suf_idxs_full, profile, tau_syl)
            if q_full > 0.35 and (best_full_tpl is None or q_full > best_full_tpl[2]):
                best_full_tpl = (p_ln, suf_idxs_full, q_full)

    if best_split_tpl is not None:
        k_sp, p_ln, suf_idxs, q_suf = best_split_tpl
        return (
            tuple(range(k_sp)),
            tuple(range(k_sp, n_words)),
            True,
            (p_ln, suf_idxs, q_suf),
        )

    # Signal 2: Lexical prefix (`>=2` words) transitioning to a purely non-lexical vocable tail
    # accompanied by secondary/backing vocal energy inside `[b_s0 .. b_e1]`.
    if backing_profile is not None and backing_profile.num_frames == profile.num_frames:
        fa = backing_profile.frame_at(max(0.0, b_s0))
        fb = max(fa + 1, min(backing_profile.num_frames, backing_profile.frame_at(b_e1)))
        back_active_frac = sum(
            1 for f in range(fa, fb) if backing_profile.eff_db[f] >= backing_profile.breath_floor_db
        ) / max(1, fb - fa)
        if back_active_frac >= 0.12:
            for k_voc in range(2, n_words):
                if (
                    any(not is_nonlexical_word(t) for t in full_key[:k_voc])
                    and not is_nonlexical_word(full_key[k_voc - 1])
                    and all(is_nonlexical_word(t) for t in full_key[k_voc:])
                ):
                    return (
                        tuple(range(k_voc)),
                        tuple(range(k_voc, n_words)),
                        True,
                        best_full_tpl,
                    )

    return (tuple(range(n_words)), (), False, best_full_tpl)


def generate_periodic_structure_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    backing_profile: TrackAcousticProfile | None = None,
    has_machine_anchors: bool = True,
    min_repetitions: int = 3,
) -> dict[int, list[object]]:
    """Phase 5.1A / 5.3 (`P1`): Generate phase-locked periodic vamp & coupled call/response canon candidates.

    Strictly invariant to editorial roles (`Word.role`, `Line.role`) and `(parentheses)` punctuation:
    decomposes repeating bars purely from normalized alphanumeric tokens and dual-stream acoustic
    profiles (`profile` + `backing_profile`), leaving incoming `Word.role` metadata untouched.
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
    full_keys = [_full_alnum_key(ln) for ln in base_lines]

    # Discover contiguous blocks `[i0 .. i1]` (`M >= min_repetitions` full bars, OR `M >= min_repetitions - 1`
    # full bars followed immediately by 1 guarded exact-prefix-truncated trailing bar when a collapsed
    # zipper bar + stolen/stretched neighbor bar is present).
    blocks: list[tuple[int, int]] = []
    i = 0
    while i < n_lines:
        fkey = full_keys[i]
        has_lexical = any(not is_nonlexical_word(tok) for tok in fkey)
        if (
            len(fkey) < 2
            or len(fkey) != len(base_lines[i].words)
            or (not has_lexical and len(fkey) < 4)
        ):
            i += 1
            continue
        j = i + 1
        while (
            j < n_lines
            and full_keys[j] == fkey
            and len(base_lines[j].words) == len(base_lines[i].words)
        ):
            j += 1

        full_cnt = j - i
        include_truncated_tail = False
        if full_cnt >= max(2, min_repetitions - 1) and j < n_lines:
            tr_key = full_keys[j]
            k_tr = len(tr_key)
            min_tr = max(3, int(math.ceil(0.60 * len(fkey))))
            is_end_of_run = (j + 1 >= n_lines) or (
                full_keys[j + 1][: min(2, len(fkey))] != fkey[: min(2, len(fkey))]
            )
            if (
                min_tr <= k_tr < len(fkey)
                and k_tr == len(base_lines[j].words)
                and tr_key == fkey[:k_tr]
                and is_end_of_run
            ):
                cand_idxs = list(range(i, j + 1))
                bar_spans = [
                    max(0.0, _bounds(base_lines[idx])[1] - _bounds(base_lines[idx])[0])
                    for idx in cand_idxs
                ]
                tot_span = max(0.5, _bounds(base_lines[j])[1] - _bounds(base_lines[i])[0])
                approx_b = max(1.4, tot_span / len(cand_idxs))
                has_healthy_full = any(
                    bar_spans[u] >= 0.55 * approx_b
                    and min(
                        (
                            float(w.end) - float(w.start)  # type: ignore[arg-type]
                            for w in base_lines[i + u].words
                            if w.start is not None and w.end is not None
                        ),
                        default=0.0,
                    )
                    >= 0.11
                    for u in range(full_cnt)
                )
                has_collapsed_bar = any(
                    bar_spans[u] <= 0.40 * approx_b
                    or (
                        sorted(
                            float(w.end) - float(w.start)  # type: ignore[arg-type]
                            for w in base_lines[i + u].words
                            if w.start is not None and w.end is not None
                        )[len(base_lines[i + u].words) // 2]
                        < 0.105
                    )
                    for u in range(1, len(cand_idxs))
                    if _timed_idxs(base_lines[i + u])
                )
                has_stolen_stretched_bar = any(
                    bar_spans[u] >= 1.28 * approx_b for u in range(1, len(cand_idxs))
                )
                if has_healthy_full and has_collapsed_bar and has_stolen_stretched_bar:
                    include_truncated_tail = True

        if include_truncated_tail:
            blocks.append((i, j))
            i = j + 1
        else:
            if full_cnt >= min_repetitions:
                blocks.append((i, j - 1))
            i = j

    for i0, i1 in blocks:
        m_bars = i1 - i0 + 1
        full_key = full_keys[i0]
        n_words = len(base_lines[i0].words)
        has_truncated_tail = len(base_lines[i1].words) < n_words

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

        prev_cand_lines: tuple[Line, ...] = ()
        if i0 > 0:
            prev_cand_lines = (
                (anchored_lines[i0 - 1], cold_lines[i0 - 1])
                if has_machine_anchors
                else (cold_lines[i0 - 1],)
            )
        lead_indices, resp_indices, has_two_part_split, prev_suffix_template = (
            _discover_periodic_bar_split(
                full_key,
                n_words,
                prev_cand_lines,
                profile,
                backing_profile,
                b_s0,
                b_e1,
                tau_syl,
            )
        )

        acf_lo = max(
            0.0, (b_s0 - approx_bar_s) if prev_suffix_template is not None else (b_s0 - 0.5)
        )
        acf_hi = min(profile.duration, hard_ceil, b_e1 + 1.2 * approx_bar_s)
        f_scan_lo = profile.frame_at(max(0.0, b_s0))
        f_scan_hi = min(profile.num_frames, profile.frame_at(min(profile.duration, hard_ceil)))
        last_aud_f = f_scan_lo
        for f_sc in range(f_scan_lo, f_scan_hi):
            if profile.eff_db[f_sc] >= profile.breath_floor_db - 1.0:
                last_aud_f = f_sc
        last_aud_s = max(b_e1, (last_aud_f + 1) * profile.frame_s)
        phys_max_period_s = max(1.6, (last_aud_s - b_s0 + 0.35) / max(1.0, float(m_bars) - 0.60))
        eff_max_period_s = min(12.0, 1.65 * approx_bar_s + 1.0, phys_max_period_s)
        eff_min_period_s = min(max(1.5, 0.55 * approx_bar_s), max(1.2, eff_max_period_s - 0.3))
        per = detect_vocal_period_s(
            profile,
            acf_lo,
            acf_hi,
            min_period_s=eff_min_period_s,
            max_period_s=eff_max_period_s,
            expected_period_s=approx_bar_s,
        )
        if per is None or (has_truncated_tail and per.confidence < 0.26):
            continue
        period_s = per.period_s

        # Role-free periodic grid check: measure per-bar median word-onset grid residual across all
        # `n_words` words. If every bar's words ALREADY conform closely (`max_bar_med_resid <= 0.42s`)
        # to a period within 16% of `period_s` (and a two-part bar isn't crushed early `< 0.58 * T`),
        # Qwen3/CTC already phase-locked the chorus — do not override its phonetic boundaries.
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
        word_t0s: list[float] = []
        for wi in range(n_words):
            w_phs = sorted(
                float(base_lines[i0 + k].words[wi].start or base_block_s0s[k]) - k * t_own
                for k in range(m_bars)
                if wi < len(base_lines[i0 + k].words)
            )
            word_t0s.append(
                w_phs[len(w_phs) // 2]
                if len(w_phs) % 2 == 1
                else 0.5 * (w_phs[len(w_phs) // 2 - 1] + w_phs[len(w_phs) // 2])
            )
        bar_med_resids: list[float] = []
        bar_fills: list[float] = []
        for k in range(m_bars):
            ln_k = base_lines[i0 + k]
            nw_k = min(n_words, len(ln_k.words))
            res_k = sorted(
                abs(float(ln_k.words[wi].start or base_block_s0s[k]) - (word_t0s[wi] + k * t_own))
                for wi in range(nw_k)
            )
            bar_med_resids.append(res_k[nw_k // 2])
            bk_s0, bk_e1 = _bounds(ln_k)
            bar_fills.append((bk_e1 - bk_s0) / max(0.5, period_s))
        max_bar_med_resid = max(bar_med_resids)
        bar_fills_s = sorted(bar_fills)
        med_bar_fill = bar_fills_s[m_bars // 2]

        phase_ests = sorted(base_block_s0s[k] - k * period_s for k in range(m_bars))
        t0_med = (
            phase_ests[m_bars // 2]
            if m_bars % 2 == 1
            else 0.5 * (phase_ests[m_bars // 2 - 1] + phase_ests[m_bars // 2])
        )
        if (
            max_bar_med_resid <= 0.42
            and abs(t_own - period_s) / max(1.0, period_s) <= 0.16
            and not (has_two_part_split and med_bar_fill < 0.58)
        ):
            continue

        # Select cleanest lead-prefix template `(rel_lead_starts, rel_lead_ends)`.
        # When the repeating block is a two-part call-and-response (`has_two_part_split`),
        # an adjacent solo occurrence right before the canon enters (`prev_suffix_template`) is an
        # uncontaminated measurement of the solo call phrase duration and takes priority.
        best_lead_q = -1e9
        best_lead_ln: Line | None = None
        best_lead_idxs: tuple[int, ...] = lead_indices
        best_lead_bar_k: int | None = None
        used_uncontaminated_solo_tpl = False

        if prev_suffix_template is not None:
            p_ln, suf_idxs, q_suf = prev_suffix_template
            p_suf_s0 = float(p_ln.words[suf_idxs[0]].start or 0.0)
            if abs((p_suf_s0 + period_s) - b_s0) <= 0.55 * period_s:
                best_lead_q = q_suf + (2.50 if has_two_part_split else 0.35)
                best_lead_ln = p_ln
                best_lead_idxs = suf_idxs
                used_uncontaminated_solo_tpl = has_two_part_split

        for li in range(i0, i1 + 1):
            if len(base_lines[li].words) < n_words:
                continue
            cand_lns = (
                (anchored_lines[li], cold_lines[li]) if has_machine_anchors else (cold_lines[li],)
            )
            for c_ln in cand_lns:
                q = _lead_occurrence_quality(c_ln, lead_indices, profile, tau_syl)
                if q > best_lead_q:
                    best_lead_q = q
                    best_lead_ln = c_ln
                    best_lead_idxs = lead_indices
                    best_lead_bar_k = li - i0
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
        # Clamp call prefix end inside `[0, 0.76 * period_s]` when trailing response exists
        has_trailing_resp = bool(resp_indices and min(resp_indices) > max(lead_indices))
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
        elif has_truncated_tail and best_lead_bar_k is not None:
            pred_t0 = tpl_s0 - best_lead_bar_k * period_s
            t0_lo = max(hard_floor + 0.02, pred_t0 - 0.28)
            t0_hi = min(hard_ceil - (m_bars - 0.25) * period_s, pred_t0 + 0.28)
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
                # Voiced SBR support across lead span (sliced cleanly for a prefix-truncated final bar)
                nw_k = len(base_lines[i0 + k].words)
                lead_k_cnt = sum(1 for wi in lead_indices if wi < nw_k)
                dur_f_k = (
                    max(2, int(round(rel_lead_ends[lead_k_cnt - 1] / profile.frame_s)))
                    if lead_k_cnt > 0
                    else lead_dur_f
                )
                fk_end = min(n_f, fk + dur_f_k)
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

        # Solve relative `[0 .. period_s)` template for ALL words in the block line (call + response!)
        rel_all_starts = [0.0] * n_words
        rel_all_ends = [0.1] * n_words

        # Also check median in-block relative starts for short function words if solo template compressed word 0
        for k_l, wi in enumerate(lead_indices):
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
                prev_li_w = lead_indices[k_l - 1]
                if snapped > rel_all_starts[prev_li_w] + 0.08 and snapped < e_rel - 0.08:
                    s_rel = snapped
                    rel_all_ends[prev_li_w] = snapped
            rel_all_starts[wi] = round(s_rel, 3)
            rel_all_ends[wi] = round(e_rel, 3)

        # Solve contiguous runs of `resp_indices` on the secondary/full vocal stream `bfold_*`!
        if resp_indices:
            b_runs: list[list[int]] = []
            for bi in resp_indices:
                if b_runs and bi == b_runs[-1][-1] + 1:
                    b_runs[-1].append(bi)
                else:
                    b_runs.append([bi])

            for run in b_runs:
                r_first, r_last = run[0], run[-1]
                prev_lead = [li_w for li_w in lead_indices if li_w < r_first]
                next_lead = [li_w for li_w in lead_indices if li_w > r_last]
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

            base_ln = base_lines[li]
            nw_bar = len(base_ln.words)
            abs_starts = [
                max(prev_bar_end, round(bar_t0 + delta_b + rs, 3)) for rs in rel_all_starts[:nw_bar]
            ]
            abs_ends = [round(bar_t0 + delta_b + re, 3) for re in rel_all_ends[:nw_bar]]

            # Clamp bar end cleanly before `next_bar_t0` (and extend final bar outro hold if audible!)
            if k < m_bars - 1:
                ceil_k = round(next_bar_t0 - 0.02, 3)
                abs_ends[-1] = min(abs_ends[-1], ceil_k)
            else:
                # Final bar of vamp: allow final sustained vowel/echo to ring until vocal drops below breath floor
                max_tail_ext = 0.85 if nw_bar < n_words else 3.2
                f_tail = profile.frame_at(abs_ends[-1])
                f_max_tail = min(n_f, profile.frame_at(min(hard_ceil, abs_ends[-1] + max_tail_ext)))
                while (
                    f_tail < f_max_tail
                    and profile.eff_db[f_tail] >= profile.breath_floor_db
                    and profile.sbr_weights[f_tail] >= 0.35
                ):
                    f_tail += 1
                abs_ends[-1] = round(max(abs_ends[-1], min(hard_ceil, f_tail * profile.frame_s)), 3)

            cand_ln = _clone_with_boundaries(
                base_ln,
                abs_starts,
                abs_ends,
                provenance_tag="cand_periodic_structure",
            )
            if cand_ln is None:
                continue

            # Preserve incoming editorial `Word.role` metadata untouched (never mutate roles during timing alignment)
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

    ref_fkey = _full_alnum_key(corrected_line)
    if target_indices is not None:
        targets = [i for i in target_indices if 0 <= i < n_lines and i != corrected_line_idx]
    else:
        # Expand contiguous block sharing identical `full_key` around `corrected_line_idx`
        lo = corrected_line_idx
        while lo > 0 and _full_alnum_key(lines[lo - 1]) == ref_fkey:
            lo -= 1
        hi = corrected_line_idx
        while hi + 1 < n_lines and _full_alnum_key(lines[hi + 1]) == ref_fkey:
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


# ==============================================================================
# Phase 5.3 (`P2`): Role-Free Multi-Occurrence Bidirectional Repetition Consensus
# ==============================================================================


def _median_float(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s)
    return s[m // 2] if m % 2 == 1 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def _subspan_occurrence_quality(
    ln: Line,
    off: int,
    m_sub: int,
    line_dis_s: float | None,
    profile: TrackAcousticProfile,
    tau_syl_s: float,
) -> tuple[float, float]:
    """Return `(health_score, word_duration_defect)` for `ln.words[off : off + m_sub]`.

    100% invariant to `Word.role`, `Line.role`, and `(parentheses)`.
    """
    ws = ln.words[off : off + m_sub]
    if len(ws) != m_sub or any(w.start is None or w.end is None for w in ws):
        return (-10.0, 5.0)
    s0 = float(ws[0].start)  # type: ignore[arg-type]
    e1 = float(ws[-1].end)  # type: ignore[arg-type]
    if e1 - s0 < 0.08 * m_sub:
        return (-5.0, 4.0)

    v_sum = 0.0
    v_cnt = 0
    defect = 0.0
    for k, w in enumerate(ws):
        ws_f, we_f = float(w.start), float(w.end)  # type: ignore[arg-type]
        wd = we_f - ws_f
        exp_d = max(0.16, _est_word_syllables(w.text) * tau_syl_s)
        nonlex = is_nonlexical_word(w.text)
        min_ok = 0.10 if nonlex else 0.14
        if wd < min_ok:
            defect += min(1.6, (min_ok + 0.08 - wd) / 0.10)
        elif k < m_sub - 1 and not nonlex and wd > max(1.25, 2.9 * exp_d):
            defect += min(1.6, (wd - 2.2 * exp_d) / 0.70)
        elif k == m_sub - 1 and wd > max(2.80, 5.8 * exp_d):
            defect += 0.8
        fa = profile.frame_at(ws_f)
        fb = max(fa + 1, min(profile.num_frames, profile.frame_at(we_f)))
        for f in range(fa, fb):
            aud = 1.0 if profile.eff_db[f] >= profile.breath_floor_db - 1.0 else 0.0
            coh = profile.cross_stem_coherence[f] if f < len(profile.cross_stem_coherence) else 0.0
            v_sum += aud * profile.sbr_weights[f] * (1.0 - 0.35 * coh)
            v_cnt += 1

    cov = (v_sum / v_cnt) if v_cnt > 0 else 0.0
    sub_ln = Line(words=[w.model_copy(deep=True) for w in ws])
    canyons = check_silence_canyons([sub_ln], profile.eff_db, profile.frame_s)
    c_pen = sum(1.1 if c.severity == "error" else 0.40 for c in canyons)
    agree = 0.50 if line_dis_s is None else math.exp(-line_dis_s / 0.30)
    confs = [float(w.confidence if w.confidence is not None else 0.65) for w in ws]
    mean_c = sum(confs) / len(confs)
    q = 1.50 * cov + 0.75 * agree + 0.45 * mean_c - 0.80 * defect - c_pen
    return (q, defect)


def _word_onset_patch_vec(
    profile: TrackAcousticProfile,
    f_onset: int,
    dur_frames: int = 8,
) -> tuple[float, ...]:
    """10-D vocal-articulation descriptor over `[f_onset .. f_onset + dur_frames)`."""
    n_f = profile.num_frames
    if n_f == 0:
        return (0.0,) * 10
    a = max(0, min(n_f - 1, f_onset))
    b = max(a + 1, min(n_f, a + max(3, min(12, dur_frames))))
    cnt = b - a
    bands = [
        sum(profile.shape_db[f][band] for f in range(a, b)) / (cnt * 10.0) for band in range(1, 8)
    ]
    lvl = ((sum(profile.eff_db[f] for f in range(a, b)) / cnt) - profile.breath_floor_db) / 14.0
    sib = (
        sum(
            (profile.sibilant_ratio[f] if f < len(profile.sibilant_ratio) else 0.0)
            for f in range(a, min(b, a + 4))
        )
        / max(1, min(b, a + 4) - a)
    ) * 2.2
    att = (
        max(profile.onset_strength[max(0, a - 1) : min(n_f, a + 2)]) * 0.55
        + 0.35 * profile.word_changepoint_score[a]
    )
    return (*bands, max(-0.8, min(1.4, lvl)), sib, min(1.5, att))


def _vec_cosine(va: tuple[float, ...], vb: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(va, vb, strict=True))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _mean_vecs(vecs: list[tuple[float, ...]]) -> tuple[float, ...]:
    if not vecs:
        return (0.0,) * 10
    d = len(vecs[0])
    m = len(vecs)
    return tuple(sum(v[k] for v in vecs) / m for k in range(d))


def _extract_resampled_phrase_descriptor(
    profile: TrackAcousticProfile,
    s0: float,
    e1: float,
    n_steps: int,
) -> tuple[list[tuple[float, ...]], float]:
    """Resample `[s0, e1]` onto `n_steps` 9-D vocal-tract + level + attack steps and return `(seq, isolation)`."""
    n_f = profile.num_frames
    if n_f < 4 or e1 <= s0 + 0.12 or n_steps < 4:
        return ([], 0.0)
    dur = e1 - s0
    seq: list[tuple[float, ...]] = []
    iso_acc = 0.0
    for step_i in range(n_steps):
        ta = s0 + (step_i / n_steps) * dur
        tb = s0 + ((step_i + 1) / n_steps) * dur
        fa = max(0, min(n_f - 1, profile.frame_at(ta)))
        fb = max(fa + 1, min(n_f, profile.frame_at(tb)))
        cnt = fb - fa
        tr = [
            sum(profile.shape_db[f][band] for f in range(fa, fb)) / (cnt * 9.0)
            for band in range(1, 8)
        ]
        mdb = sum(profile.eff_db[f] for f in range(fa, fb)) / cnt
        lvl = max(-0.7, min(1.4, (mdb - profile.breath_floor_db) / 15.0))
        att = max(
            profile.onset_strength[f] + 0.35 * profile.word_changepoint_score[f]
            for f in range(fa, fb)
        )
        aud = 1.0 if mdb >= profile.breath_floor_db - 1.5 else 0.15
        msbr = sum(profile.sbr_weights[f] for f in range(fa, fb)) / cnt
        mcoh = (
            sum(
                (profile.cross_stem_coherence[f] if f < len(profile.cross_stem_coherence) else 0.0)
                for f in range(fa, fb)
            )
            / cnt
        )
        iso_acc += aud * msbr * (1.0 - 0.40 * mcoh)
        seq.append((*tr, lvl, min(1.4, 0.55 * att)))
    return (seq, max(0.0, min(1.0, iso_acc / n_steps)))


def _phrase_template_similarity(
    seq: list[tuple[float, ...]],
    iso: float,
    tpl: list[tuple[float, ...]],
) -> float:
    if not seq or len(seq) != len(tpl):
        return -1.0
    cos_mean = sum(_vec_cosine(a, b) for a, b in zip(seq, tpl, strict=True)) / len(tpl)
    iso_factor = min(1.0, max(0.0, iso / 0.52))
    return cos_mean * (0.30 + 0.70 * iso_factor)


def generate_repetition_consensus_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
    include_whole_line_jumps: bool = False,
    review_only_out: dict[int, list[object]] | None = None,
) -> dict[int, list[object]]:
    """Phase 5.3 / 5.4 (`P1`/`P2`): Role-free Multi-Occurrence Bidirectional Acoustic Repetition Consensus.

    Compares ALL occurrences (`j != i`, earlier AND later) of repeated lyrical lines and shared
    `>= 5`-word chorus sub-phrases across a song, with zero dependence on `Word.role`, `Line.role`,
    or `(parentheses)`.

    Phase 5.4 (`P1`) operating point: Mode A (anchor-subspan consensus) enters active Viterbi
    candidate pools, while Mode B (whole-line repetition jumps) defaults to review-only
    (`include_whole_line_jumps=False`) and can be retrieved via `review_only_out` or
    `find_review_only_repetition_jumps()`.
    """
    from deepcuts.candidates import LineCandidate, _clone_with_boundaries, _lines_nearly_identical
    from deepcuts.coarse_phrase import align_words_inside_span_dp

    out: dict[int, list[object]] = {}
    n_lines = len(cold_lines)
    if n_lines < 2 or profile.num_frames < 30:
        return out

    base_lines = anchored_lines if has_machine_anchors else cold_lines
    tau_syl = estimate_adaptive_syllable_duration_s(base_lines)

    toks_by_line: list[tuple[str, ...]] = []
    valid_line: list[bool] = []
    line_dis: list[float | None] = []
    for li in range(n_lines):
        ln = base_lines[li]
        t_idxs = _timed_idxs(ln)
        toks = tuple(_norm_tok(w.text) for w in ln.words)
        ok = (
            len(t_idxs) == len(ln.words)
            and len(toks) >= 3
            and all(bool(t) for t in toks)
            and (len(toks) >= 5 or any(not is_nonlexical_word(t) for t in toks))
        )
        toks_by_line.append(toks if ok else ())
        valid_line.append(ok)
        if (
            has_machine_anchors
            and ok
            and len(cold_lines[li].words) == len(anchored_lines[li].words)
        ):
            c_idxs = _timed_idxs(cold_lines[li])
            a_idxs = _timed_idxs(anchored_lines[li])
            if len(c_idxs) == len(ln.words) and len(a_idxs) == len(ln.words):
                line_dis.append(
                    max(
                        abs(float(cw.start) - float(aw.start))  # type: ignore[arg-type]
                        for cw, aw in zip(
                            cold_lines[li].words, anchored_lines[li].words, strict=True
                        )
                    )
                )
            else:
                line_dis.append(None)
        else:
            line_dis.append(None)

    # Identify `>= 4`-bar contiguous periodic vamps (owned by `periodic_structure`)
    in_long_vamp = [False] * n_lines
    idx_v = 0
    while idx_v < n_lines:
        if not valid_line[idx_v]:
            idx_v += 1
            continue
        jv = idx_v + 1
        while jv < n_lines and valid_line[jv] and toks_by_line[jv] == toks_by_line[idx_v]:
            jv += 1
        if jv - idx_v >= 4:
            for kv in range(idx_v, jv):
                in_long_vamp[kv] = True
        idx_v = jv

    full_groups: dict[tuple[str, ...], list[int]] = {}
    for li in range(n_lines):
        if valid_line[li] and not in_long_vamp[li]:
            full_groups.setdefault(toks_by_line[li], []).append(li)

    subspan_groups: list[tuple[int, list[tuple[int, int]]]] = []
    seen_group_sigs: set[tuple[tuple[int, int, int], ...]] = set()
    for key, l_idxs in full_groups.items():
        if len(l_idxs) >= 2:
            occs = [(li, 0) for li in l_idxs]
            sig = tuple((li, 0, len(key)) for li in l_idxs)
            seen_group_sigs.add(sig)
            subspan_groups.append((len(key), occs))

    cand_sub_map: dict[tuple[str, ...], dict[int, int]] = {}
    for li in range(n_lines):
        if not valid_line[li] or in_long_vamp[li]:
            continue
        tk = toks_by_line[li]
        L_tk = len(tk)
        for m_sub in range(5, L_tk + 1):
            if any(not is_nonlexical_word(t) for t in tk[:m_sub]):
                cand_sub_map.setdefault(tk[:m_sub], {}).setdefault(li, 0)
            if m_sub < L_tk and any(not is_nonlexical_word(t) for t in tk[L_tk - m_sub :]):
                cand_sub_map.setdefault(tk[L_tk - m_sub :], {}).setdefault(li, L_tk - m_sub)

    for sub_toks, occ_dict in sorted(cand_sub_map.items(), key=lambda kv: -len(kv[0])):
        if len(occ_dict) < 3:
            continue
        m_sub = len(sub_toks)
        if not any(len(toks_by_line[li]) > m_sub for li in occ_dict):
            continue
        occs_sorted = sorted(occ_dict.items())
        sig = tuple((li, off, m_sub) for li, off in occs_sorted)
        if sig in seen_group_sigs:
            continue
        line_set = {li for li, _ in occs_sorted}
        if any(
            prev_m > m_sub and {pli for pli, _ in prev_occs} >= line_set
            for prev_m, prev_occs in subspan_groups
        ):
            continue
        seen_group_sigs.add(sig)
        subspan_groups.append((m_sub, occs_sorted))

    n_f = profile.num_frames
    repaired_by_mode_a: set[int] = set()

    # --------------------------------------------------------------------------
    # Mode A: Anchor-Subspan Intra-Occurrence Consensus Repair
    # --------------------------------------------------------------------------
    for m_sub, occs in subspan_groups:
        qual_map: dict[int, tuple[float, float]] = {}
        for li, off in occs:
            qual_map[li] = _subspan_occurrence_quality(
                base_lines[li], off, m_sub, line_dis[li], profile, tau_syl
            )

        for li, off in occs:
            if li in repaired_by_mode_a:
                continue
            q_i, def_i = qual_map[li]
            peers = [
                (lj, off_j)
                for lj, off_j in occs
                if lj != li and qual_map[lj][0] >= 0.45 and qual_map[lj][1] <= 1.10
            ]
            if not peers:
                continue
            if len(peers) == 1:
                pj, _ = peers[0]
                q_p, def_p = qual_map[pj]
                if q_p < q_i + 0.15 and not (def_i >= 0.65 and def_p <= 0.15):
                    continue

            ln_i = base_lines[li]
            all_s = [float(w.start) for w in ln_i.words]  # type: ignore[arg-type]
            all_e = [float(w.end) for w in ln_i.words]  # type: ignore[arg-type]
            s_i = all_s[off : off + m_sub]
            e_i = all_e[off : off + m_sub]
            peer_s = [
                [float(base_lines[pj].words[poff + w].start) for w in range(m_sub)]  # type: ignore[arg-type]
                for pj, poff in peers
            ]
            peer_durs = [
                _median_float(
                    [
                        max(
                            0.08,
                            float(base_lines[pj].words[poff + w].end)  # type: ignore[arg-type]
                            - float(base_lines[pj].words[poff + w].start),  # type: ignore[arg-type]
                        )
                        for pj, poff in peers
                    ]
                )
                for w in range(m_sub)
            ]

            best_r = 0
            best_anchor_set: list[int] = []
            best_anchor_err = 1e9
            best_med_ds: list[float] = []
            best_mad_ds: list[float] = []
            for r in range(m_sub):
                med_ds = [_median_float([ps[w] - ps[r] for ps in peer_s]) for w in range(m_sub)]
                mad_ds = [
                    _median_float([abs((ps[w] - ps[r]) - med_ds[w]) for ps in peer_s])
                    for w in range(m_sub)
                ]
                a_set = [
                    w
                    for w in range(m_sub)
                    if abs((s_i[w] - s_i[r]) - med_ds[w]) <= 0.18 and mad_ds[w] <= 0.22
                ]
                a_err = sum(abs((s_i[w] - s_i[r]) - med_ds[w]) for w in a_set)
                if len(a_set) > len(best_anchor_set) or (
                    len(a_set) == len(best_anchor_set) and a_err < best_anchor_err
                ):
                    best_r = r
                    best_anchor_set = a_set
                    best_anchor_err = a_err
                    best_med_ds = med_ds
                    best_mad_ds = mad_ds

            allow_single_w0 = False
            if (
                len(best_anchor_set) == 1
                and best_r == 0
                and len(peers) >= 2
                and m_sub >= 4
                and best_mad_ds[-1] <= 0.18
            ):
                exp_tail_end = s_i[0] + best_med_ds[-1] + peer_durs[-1]
                next_s0 = (
                    _bounds(base_lines[li + 1])[0]
                    if (li + 1 < n_lines and off + m_sub == len(ln_i.words))
                    else (all_s[off + m_sub] if off + m_sub < len(ln_i.words) else profile.duration)
                )
                f_w0 = profile.frame_at(s_i[0])
                w0_has_vocal_onset = (
                    profile.eff_db[min(n_f - 1, f_w0 + 1)] >= profile.breath_floor_db - 1.0
                    and max(
                        profile.onset_strength[max(0, f_w0 - 1) : min(n_f, f_w0 + 3)],
                        default=0.0,
                    )
                    >= 0.28
                )
                if (
                    w0_has_vocal_onset
                    and (s_i[-1] - s_i[0]) <= best_med_ds[-1] - 0.36
                    and exp_tail_end <= next_s0 - 0.02
                ):
                    fa_t = profile.frame_at(e_i[-1])
                    fb_t = max(fa_t + 1, min(n_f, profile.frame_at(exp_tail_end)))
                    act_tail = sum(
                        1
                        for f in range(fa_t, fb_t)
                        if profile.eff_db[f] >= profile.breath_floor_db - 1.0
                        and profile.sbr_weights[f] >= 0.35
                    ) / max(1, fb_t - fa_t)
                    if act_tail >= 0.42:
                        allow_single_w0 = True

            # When only 1 peer exists (`K == 2` occurrences), require >= 3 tightly agreed anchor words
            min_anchors = 2 if len(peers) >= 2 else 3
            if len(best_anchor_set) < min_anchors and not allow_single_w0:
                continue

            # Verify anchor words genuinely lock onto the peer vocal-articulation template (prevents
            # accidental 2-word duration coincidences when an entire anchor-free line is on the wrong island!)
            anchor_sims: list[float] = []
            for aw in best_anchor_set:
                adur_f = max(4, min(12, int(round(peer_durs[aw] / profile.frame_s))))
                ap_mean = _mean_vecs(
                    [
                        _word_onset_patch_vec(
                            profile,
                            profile.frame_at(float(base_lines[pj].words[poff + aw].start)),  # type: ignore[arg-type]
                            adur_f,
                        )
                        for pj, poff in peers
                    ]
                )
                af_i = profile.frame_at(s_i[aw])
                if profile.eff_db[min(n_f - 1, af_i + 1)] < profile.breath_floor_db - 2.0:
                    anchor_sims.append(-0.5)
                else:
                    anchor_sims.append(
                        _vec_cosine(_word_onset_patch_vec(profile, af_i, adur_f), ap_mean)
                    )
            mean_anchor_sim = sum(anchor_sims) / max(1, len(anchor_sims))
            anchor_span_s = s_i[max(best_anchor_set)] - s_i[min(best_anchor_set)]
            is_final_cadence_anchor = (m_sub - 1) in best_anchor_set
            if mean_anchor_sim < 0.30:
                continue
            if (
                not allow_single_w0
                and len(best_anchor_set) == 2
                and anchor_span_s < 0.45
                and not (is_final_cadence_anchor and mean_anchor_sim >= 0.36)
            ):
                continue

            anchor_set_s = set(best_anchor_set)
            t_clock = _median_float([s_i[a] - best_med_ds[a] for a in best_anchor_set])
            outliers = [
                w
                for w in range(m_sub)
                if w not in anchor_set_s
                and best_mad_ds[w] <= 0.25
                and abs((s_i[w] - t_clock) - best_med_ds[w]) >= 0.28
            ]
            if not outliers:
                continue

            outlier_crushed = any((e_i[w] - s_i[w]) < 0.095 for w in outliers)
            if (
                has_machine_anchors
                and line_dis[li] is not None
                and line_dis[li] < 0.12
                and not outlier_crushed
            ):
                continue

            hard_lo = (
                all_e[off - 1]
                if off > 0
                else ((_bounds(base_lines[li - 1])[1] + 0.02) if li > 0 else 0.0)
            )
            hard_hi = (
                (all_s[off + m_sub] - 0.02)
                if (off + m_sub < len(ln_i.words))
                else (
                    (_bounds(base_lines[li + 1])[0] - 0.02)
                    if (li + 1 < n_lines)
                    else profile.duration
                )
            )
            if hard_hi <= hard_lo + 0.08 * m_sub:
                continue

            peer_patches: dict[int, tuple[float, ...]] = {}
            for w in outliers:
                dur_f = max(4, min(12, int(round(peer_durs[w] / profile.frame_s))))
                p_vecs = [
                    _word_onset_patch_vec(
                        profile,
                        profile.frame_at(float(base_lines[pj].words[poff + w].start)),  # type: ignore[arg-type]
                        dur_f,
                    )
                    for pj, poff in peers
                ]
                peer_patches[w] = _mean_vecs(p_vecs)

            new_sub_s = list(s_i)
            for w in range(m_sub):
                if w in anchor_set_s:
                    new_sub_s[w] = s_i[w]
                    continue
                prev_bound = (new_sub_s[w - 1] + 0.08) if w > 0 else hard_lo
                next_anchors = [a for a in best_anchor_set if a > w]
                if next_anchors:
                    na = next_anchors[0]
                    slots_left = na - w
                    next_bound = s_i[na] - 0.08 * slots_left
                else:
                    slots_left = m_sub - w
                    next_bound = hard_hi - 0.08 * slots_left
                if next_bound <= prev_bound:
                    new_sub_s[w] = round(prev_bound, 3)
                    continue
                if w not in peer_patches:
                    new_sub_s[w] = round(min(next_bound, max(prev_bound, s_i[w])), 3)
                    continue

                t_proj = min(next_bound, max(prev_bound, t_clock + best_med_ds[w]))
                f_proj = profile.frame_at(t_proj)
                rad_back_f = int(round(0.14 / profile.frame_s))
                rad_fwd_f = int(round(min(0.14, max(0.06, 0.42 * peer_durs[w])) / profile.frame_s))
                f_lo_s = max(profile.frame_at(prev_bound), f_proj - rad_back_f)
                f_hi_s = min(min(n_f - 2, profile.frame_at(next_bound)), f_proj + rad_fwd_f)
                dur_f = max(4, min(12, int(round(peer_durs[w] / profile.frame_s))))
                if f_hi_s < f_lo_s:
                    new_sub_s[w] = round(t_proj, 3)
                else:
                    w_clean = _norm_tok(ln_i.words[off + w].text)
                    wants_sib = w_clean.startswith(
                        ("sh", "ch", "th", "st", "sp", "sk", "s", "z", "f", "h")
                    )
                    best_fw = f_proj
                    best_fsc = -1e9
                    for f_c in range(f_lo_s, f_hi_s + 1):
                        if profile.eff_db[min(n_f - 1, f_c + 1)] < profile.breath_floor_db - 2.5:
                            continue
                        p_cos = _vec_cosine(
                            _word_onset_patch_vec(profile, f_c, dur_f), peer_patches[w]
                        )
                        sib_b = (
                            0.45 * profile.sibilant_ratio[f_c]
                            if (wants_sib and f_c < len(profile.sibilant_ratio))
                            else 0.0
                        )
                        sc = (
                            0.85 * p_cos
                            + 0.50 * profile.onset_strength[f_c] * profile.sbr_weights[f_c]
                            + 0.50 * profile.word_changepoint_score[f_c]
                            + sib_b
                            - 0.85 * abs(f_c * profile.frame_s - t_proj)
                        )
                        if sc > best_fsc:
                            best_fsc = sc
                            best_fw = f_c
                    new_sub_s[w] = round(
                        min(next_bound, max(prev_bound, best_fw * profile.frame_s)), 3
                    )

            new_sub_e = list(e_i)
            for w in range(m_sub - 1):
                if w in anchor_set_s and (w + 1) in anchor_set_s:
                    new_sub_e[w] = min(new_sub_s[w + 1], max(new_sub_s[w] + 0.06, e_i[w]))
                else:
                    raw_end = round(new_sub_s[w] + peer_durs[w], 3)
                    if new_sub_s[w + 1] - raw_end <= 0.18:
                        new_sub_e[w] = new_sub_s[w + 1]
                    else:
                        new_sub_e[w] = min(
                            new_sub_s[w + 1], max(round(new_sub_s[w] + 0.08, 3), raw_end)
                        )
            if (m_sub - 1) in anchor_set_s and abs(new_sub_s[-1] - s_i[-1]) < 0.04:
                new_sub_e[-1] = min(hard_hi, max(new_sub_s[-1] + 0.08, e_i[-1]))
            else:
                new_sub_e[-1] = min(
                    hard_hi,
                    max(round(new_sub_s[-1] + 0.10, 3), round(new_sub_s[-1] + peer_durs[-1], 3)),
                )

            max_shift = max(abs(new_sub_s[w] - s_i[w]) for w in range(m_sub))
            if max_shift < 0.22:
                continue

            # Continuous Phrase-Connectivity Invariant: if peer occurrences sing `[w .. w+1]`
            # continuously (`med_peer_gap <= 0.25s`), never detach an outlier word across a >= 400ms
            # dead-silence chasm (`eff_db < breath_floor_db - 3.0`) into a neighboring instrumental gap.
            min_chasm_f = max(16, int(round(0.38 / profile.frame_s)))
            creates_silent_chasm = False
            for w_k in range(m_sub - 1):
                if w_k in anchor_set_s and (w_k + 1) in anchor_set_s:
                    continue
                med_pg = _median_float(
                    [
                        max(
                            0.0,
                            float(base_lines[pj].words[poff + w_k + 1].start)  # type: ignore[arg-type]
                            - float(base_lines[pj].words[poff + w_k].end),  # type: ignore[arg-type]
                        )
                        for pj, poff in peers
                    ]
                )
                if med_pg > 0.28:
                    continue
                fa_g = profile.frame_at(new_sub_s[w_k])
                fb_g = profile.frame_at(new_sub_s[w_k + 1])
                q_run = 0
                for fg in range(fa_g, fb_g):
                    if (
                        profile.eff_db[fg] < profile.breath_floor_db - 3.0
                        or profile.sbr_weights[fg] < 0.24
                    ):
                        q_run += 1
                        if q_run >= min_chasm_f:
                            creates_silent_chasm = True
                            break
                    else:
                        q_run = 0
                if creates_silent_chasm:
                    break
            if creates_silent_chasm:
                continue

            # Never abandon active high-SBR voiced singing at the start of a line when shifting s0 later
            if off == 0 and new_sub_s[0] > s_i[0] + 0.18:
                fa_ab = profile.frame_at(s_i[0])
                fb_ab = max(fa_ab + 1, min(n_f, profile.frame_at(new_sub_s[0] - 0.06)))
                ab_voiced = sum(
                    1
                    for f in range(fa_ab, fb_ab)
                    if profile.eff_db[f] >= profile.loud_floor_db - 2.0
                    and profile.sbr_weights[f] >= 0.45
                    and profile.f0_voiced[f]
                    and (
                        f >= len(profile.cross_stem_coherence)
                        or profile.cross_stem_coherence[f] <= 0.60
                    )
                ) / max(1, fb_ab - fa_ab)
                if ab_voiced >= 0.48:
                    continue

            cand_all_s = list(all_s)
            cand_all_e = list(all_e)
            if off > 0 and new_sub_s[0] < cand_all_e[off - 1]:
                cand_all_e[off - 1] = max(round(cand_all_s[off - 1] + 0.06, 3), new_sub_s[0])
            cand_all_s[off : off + m_sub] = new_sub_s
            cand_all_e[off : off + m_sub] = new_sub_e

            cand_ln = _clone_with_boundaries(
                ln_i, cand_all_s, cand_all_e, provenance_tag="cand_rep_consensus"
            )
            if cand_ln is None:
                continue

            q_after, def_after = _subspan_occurrence_quality(
                cand_ln, off, m_sub, line_dis[li], profile, tau_syl
            )
            canyons_before = sum(
                1
                for c in check_silence_canyons([ln_i], profile.eff_db, profile.frame_s)
                if c.severity == "error"
            )
            canyons_after = sum(
                1
                for c in check_silence_canyons([cand_ln], profile.eff_db, profile.frame_s)
                if c.severity == "error"
            )
            if canyons_after > canyons_before:
                continue

            sim_bef_list: list[float] = []
            sim_aft_list: list[float] = []
            cp_diff_list: list[float] = []
            for w in outliers:
                dur_f = max(4, min(12, int(round(peer_durs[w] / profile.frame_s))))
                fb_old = profile.frame_at(s_i[w])
                fb_new = profile.frame_at(float(cand_ln.words[off + w].start))  # type: ignore[arg-type]
                sim_bef_list.append(
                    _vec_cosine(_word_onset_patch_vec(profile, fb_old, dur_f), peer_patches[w])
                )
                sim_aft_list.append(
                    _vec_cosine(_word_onset_patch_vec(profile, fb_new, dur_f), peer_patches[w])
                )
                cp_old = (
                    0.55 * profile.word_changepoint_score[fb_old]
                    + 0.45 * profile.onset_strength[fb_old] * profile.sbr_weights[fb_old]
                )
                cp_new = (
                    0.55 * profile.word_changepoint_score[fb_new]
                    + 0.45 * profile.onset_strength[fb_new] * profile.sbr_weights[fb_new]
                )
                cp_diff_list.append(cp_new - cp_old)

            sim_bef = sum(sim_bef_list) / len(sim_bef_list)
            sim_aft = sum(sim_aft_list) / len(sim_aft_list)
            cp_delta = sum(cp_diff_list) / len(cp_diff_list)
            def_gain = def_i - def_after
            acoustic_gain = (
                1.10 * (sim_aft - sim_bef)
                + 0.45 * cp_delta
                + 0.55 * def_gain
                + 0.30 * (q_after - q_i)
            )
            min_gain = 0.10 if len(peers) >= 2 else 0.22
            if sim_aft < 0.34 or (
                acoustic_gain < min_gain
                and not (len(peers) >= 2 and def_gain >= 0.45 and sim_aft >= sim_bef - 0.04)
            ):
                continue

            dup = _lines_nearly_identical(cand_ln, cold_lines[li]) or (
                has_machine_anchors and _lines_nearly_identical(cand_ln, anchored_lines[li])
            )
            if not dup:
                gs = round(
                    min(
                        2.45,
                        0.95
                        + 0.32 * min(3, len(peers))
                        + 0.85 * max(0.0, acoustic_gain)
                        + 0.25 * (len(best_anchor_set) / m_sub),
                    ),
                    4,
                )
                out.setdefault(li, []).append(
                    LineCandidate(
                        source="repetition_consensus",
                        base_origin="repetition",
                        line=cand_ln,
                        generator_score=gs,
                    )
                )
                repaired_by_mode_a.add(li)

    # --------------------------------------------------------------------------
    # Mode B: Whole-Occurrence Cross-Chorus Spectral Template Rescue
    # (Phase 5.4 P1: review-only by default unless `include_whole_line_jumps=True` or `review_only_out` is supplied)
    # --------------------------------------------------------------------------
    if not include_whole_line_jumps and review_only_out is None:
        return out
    for key, l_idxs in full_groups.items():
        if len(l_idxs) < 2:
            continue
        m_words = len(key)
        q_full = {
            li: _subspan_occurrence_quality(
                base_lines[li], 0, m_words, line_dis[li], profile, tau_syl
            )
            for li in l_idxs
        }
        for li in l_idxs:
            if li in repaired_by_mode_a:
                continue
            q_i, _def_i = q_full[li]
            healthy_peers = sorted(
                [
                    lj
                    for lj in l_idxs
                    if lj != li and q_full[lj][0] >= 0.65 and q_full[lj][1] <= 0.60
                ],
                key=lambda lj: -q_full[lj][0],
            )
            if not healthy_peers:
                continue
            if (
                has_machine_anchors
                and line_dis[li] is not None
                and line_dis[li] < 0.18
                and q_i >= 0.72
            ):
                continue

            top_peers = healthy_peers[:3]
            # Build template over the articulated core `[s_0 .. s_{m-1} + min(0.60s, dur_{m-1})]`
            # so variable multi-second phrase-final vowel holds never block sliding inside `[prev_end, next_s0]`.
            peer_core_spans: list[tuple[float, float]] = []
            peer_onset_spans: list[float] = []
            peer_tail_durs: list[float] = []
            for pj in top_peers:
                p_ws = base_lines[pj].words
                ps0 = float(p_ws[0].start)  # type: ignore[arg-type]
                ps_last = float(p_ws[-1].start)  # type: ignore[arg-type]
                pe_last = float(p_ws[-1].end)  # type: ignore[arg-type]
                p_core_e = ps_last + min(0.60, max(0.16, pe_last - ps_last))
                peer_core_spans.append((ps0, p_core_e))
                peer_onset_spans.append(max(0.15, ps_last - ps0))
                peer_tail_durs.append(max(0.16, pe_last - ps_last))

            med_core_dur = _median_float([max(0.35, pe - ps) for ps, pe in peer_core_spans])
            med_onset_span = _median_float(peer_onset_spans)
            med_tail_dur = _median_float(peer_tail_durs)
            n_steps = max(8, min(44, int(round(med_core_dur / 0.08))))
            peer_seqs = [
                _extract_resampled_phrase_descriptor(profile, ps, pe, n_steps)[0]
                for ps, pe in peer_core_spans
            ]
            peer_seqs = [sq for sq in peer_seqs if len(sq) == n_steps]
            if not peer_seqs:
                continue
            tpl_seq = [
                tuple(sum(sq[st][d] for sq in peer_seqs) / len(peer_seqs) for d in range(9))
                for st in range(n_steps)
            ]

            cur_ws = base_lines[li].words
            cur_s0 = float(cur_ws[0].start)  # type: ignore[arg-type]
            cur_s_last = float(cur_ws[-1].start)  # type: ignore[arg-type]
            cur_e1 = float(cur_ws[-1].end)  # type: ignore[arg-type]
            cur_core_e = cur_s_last + min(0.60, max(0.16, cur_e1 - cur_s_last))
            cur_onset_span = max(0.05, cur_s_last - cur_s0)
            cur_seq, cur_iso = _extract_resampled_phrase_descriptor(
                profile, cur_s0, max(cur_s0 + 0.20, cur_core_e), n_steps
            )
            cur_sim = _phrase_template_similarity(cur_seq, cur_iso, tpl_seq)
            has_big_dis = line_dis[li] is not None and line_dis[li] >= 0.45
            cur_is_defective = q_i < 0.42 or _def_i >= 1.15 or cur_iso < 0.32
            if not has_big_dis and not cur_is_defective:
                continue

            prev_end = (_bounds(base_lines[li - 1])[1] + 0.02) if li > 0 else 0.0
            next_s0 = (
                (_bounds(base_lines[li + 1])[0] - 0.02) if (li + 1 < n_lines) else profile.duration
            )
            hard_lo = max(0.0, prev_end, cur_s0 - 12.0)
            hard_hi = min(profile.duration, next_s0, cur_e1 + 12.0)
            if hard_hi - hard_lo < 0.85 * med_core_dur + 0.04:
                continue

            best_sim = -1.0
            best_span: tuple[float, float, float] | None = None
            step_s = 0.04
            for scale in (0.90, 1.00, 1.10):
                sc_dur = med_core_dur * scale
                if sc_dur > hard_hi - hard_lo:
                    continue
                n_cand = int(math.floor((hard_hi - sc_dur - hard_lo) / step_s)) + 1
                for ci_step in range(max(1, n_cand)):
                    cs0 = round(hard_lo + ci_step * step_s, 3)
                    ce_core = round(cs0 + sc_dur, 3)
                    if abs(cs0 - cur_s0) < 0.38 and abs(cur_onset_span - med_onset_span) < 0.45:
                        continue
                    c_seq, c_iso = _extract_resampled_phrase_descriptor(
                        profile, cs0, ce_core, n_steps
                    )
                    if c_iso < 0.34:
                        continue
                    f_att = profile.frame_at(cs0)
                    att_b = 0.04 * min(
                        1.5,
                        max(profile.onset_strength[max(0, f_att - 1) : min(n_f, f_att + 2)]),
                    )
                    sim = (
                        _phrase_template_similarity(c_seq, c_iso, tpl_seq)
                        + att_b
                        - 0.02 * abs(scale - 1.0)
                    )
                    if sim > best_sim:
                        best_sim = sim
                        best_span = (cs0, ce_core, scale)

            req_gain = (
                0.08
                if (has_big_dis and len(healthy_peers) >= 2)
                else (0.14 if len(healthy_peers) >= 2 else 0.22)
            )
            if best_span is None or best_sim < 0.56 or best_sim < cur_sim + req_gain:
                continue

            bs0, be_core, bscale = best_span
            # Extend final word end from `be_core` through continuous active singing up to `med_tail_dur`
            raw_be1 = min(hard_hi, round(bs0 + bscale * (med_onset_span + med_tail_dur), 3))
            f_ce = profile.frame_at(be_core)
            f_lim = profile.frame_at(raw_be1)
            while (
                f_ce < f_lim and profile.eff_db[min(n_f - 1, f_ce)] >= profile.breath_floor_db - 2.0
            ):
                f_ce += 1
            be1 = round(min(hard_hi, max(be_core, f_ce * profile.frame_s)), 3)
            med_rel_s = [
                _median_float(
                    [
                        (
                            float(base_lines[pj].words[w].start)  # type: ignore[arg-type]
                            - float(base_lines[pj].words[0].start)  # type: ignore[arg-type]
                        )
                        for pj in top_peers
                    ]
                )
                for w in range(m_words)
            ]
            med_w_dur = [
                _median_float(
                    [
                        max(
                            0.08,
                            float(base_lines[pj].words[w].end)  # type: ignore[arg-type]
                            - float(base_lines[pj].words[w].start),  # type: ignore[arg-type]
                        )
                        for pj in top_peers
                    ]
                )
                for w in range(m_words)
            ]

            proj_s: list[float] = []
            for w in range(m_words):
                raw_t = min(
                    hard_hi - 0.06 * (m_words - w), max(hard_lo, bs0 + bscale * med_rel_s[w])
                )
                lo_t = (proj_s[-1] + 0.06) if proj_s else hard_lo
                hi_t = hard_hi - 0.06 * (m_words - w)
                fw_c = profile.frame_at(min(hi_t, max(lo_t, raw_t)))
                rad = 2 if w == 0 else 3
                f_lo_w = max(profile.frame_at(lo_t), fw_c - rad)
                f_hi_w = min(min(n_f - 2, profile.frame_at(hi_t)), fw_c + rad)
                if f_hi_w >= f_lo_w:
                    best_fw = max(
                        range(f_lo_w, f_hi_w + 1),
                        key=lambda f: (
                            0.55 * profile.onset_strength[f] * profile.sbr_weights[f]
                            + 0.45 * profile.word_changepoint_score[f]
                            - 0.12 * abs(f - fw_c)
                            if profile.eff_db[min(n_f - 1, f + 1)] >= profile.breath_floor_db - 2.0
                            else -2.0
                        ),
                    )
                    proj_s.append(round(min(hi_t, max(lo_t, best_fw * profile.frame_s)), 3))
                else:
                    proj_s.append(round(min(hi_t, max(lo_t, raw_t)), 3))

            proj_e: list[float] = []
            for w in range(m_words - 1):
                re_w = round(proj_s[w] + bscale * med_w_dur[w], 3)
                proj_e.append(
                    proj_s[w + 1]
                    if (proj_s[w + 1] - re_w <= 0.18)
                    else min(proj_s[w + 1], max(round(proj_s[w] + 0.06, 3), re_w))
                )
            proj_e.append(min(hard_hi, max(round(proj_s[-1] + 0.10, 3), be1)))

            cand_ln = _clone_with_boundaries(
                base_lines[li], proj_s, proj_e, provenance_tag="cand_rep_consensus"
            )
            if cand_ln is None:
                cand_ln = align_words_inside_span_dp(base_lines[li], bs0, be1, profile, tau_syl)
            if cand_ln is None:
                continue

            err_canyons = sum(
                1
                for c in check_silence_canyons([cand_ln], profile.eff_db, profile.frame_s)
                if c.severity == "error"
            )
            if err_canyons > 0:
                continue

            dup = _lines_nearly_identical(cand_ln, cold_lines[li]) or (
                has_machine_anchors and _lines_nearly_identical(cand_ln, anchored_lines[li])
            )
            if not dup:
                gs = round(
                    min(
                        2.45,
                        0.92 + 0.30 * min(3, len(healthy_peers)) + 1.35 * (best_sim - cur_sim),
                    ),
                    4,
                )
                cand_obj = LineCandidate(
                    source="repetition_dtw"
                    if include_whole_line_jumps
                    else "repetition_whole_line_review",
                    base_origin="repetition",
                    line=cand_ln,
                    generator_score=gs,
                )
                if review_only_out is not None:
                    review_only_out.setdefault(li, []).append(cand_obj)
                if include_whole_line_jumps:
                    out.setdefault(li, []).append(cand_obj)

    return out


def find_review_only_repetition_jumps(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[object]]:
    """Return Mode B whole-line repetition jump suggestions for human Studio review without
    injecting them into active Viterbi candidate pools.
    """
    rev: dict[int, list[object]] = {}
    generate_repetition_consensus_candidates(
        cold_lines,
        anchored_lines,
        profile,
        has_machine_anchors=has_machine_anchors,
        include_whole_line_jumps=False,
        review_only_out=rev,
    )
    return rev
