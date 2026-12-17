"""Phase 4.1A-D: Four Label-Free Multi-Signal Line Alignment Candidate Generators.

Generates alternative line-level timing hypotheses when base `COLD` and `ANCHORED` candidates
either disagree or share continuous-voicing / detached-island / coupled-boundary errors, while
**always preserving the original `COLD` and `ANCHORED` candidates untouched**:

- `4.1A` (`repetition_dtw`): Intra-song repeated-phrase matching using flexible multi-speed
  (`0.5x..2.0x`) normalized Subsequence DTW over vocal-tract spectral shape (`shape_db`),
  transposition-invariant relative melodic contour (`delta_f0_midi`), and SBR-weighted energy,
  anchored strictly to the highest label-free quality occurrence of each repeated lyric phrase.
- `4.1B` (`detached_island`): Detached vocal-island candidate generation across genuine quiet
  valleys (`>= 0.35s` below breath floor), recovering uncovered high-SBR, low-bleed-coherence
  sung sub-islands (e.g. detached non-lexical hums or delayed phrase entrances).
- `4.1C` (`voicing_changepoint`): Continuous-voicing acoustic change-point candidate generation
  triggered by the song-adaptive `3x` expected syllable duration (`+ 1.20s` cap) threshold and
  protected by the **melisma safeguard** (requiring vocal-tract articulatory/constriction evidence
  and suppressing pure `F0`-only pitch melismas).
- `4.1D` (`joint_boundary`): Intra-line dynamic programming jointly optimizing coupled neighboring
  word boundaries `(w_{m-1}.end, w_m.start)` and selective sub-breath-floor release shortening,
  jointly scoring onset likelihood, preceding offset likelihood, word-duration plausibility, and
  internal voiced/SBR continuity with `0` intra-line overlaps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from deepcuts.acoustic_signals import (
    TrackAcousticProfile,
    adaptive_word_trigger_threshold_s,
    estimate_adaptive_syllable_duration_s,
)
from deepcuts.evals import _est_word_syllables, check_silence_canyons
from deepcuts.models import Line
from deepcuts.stages.align.matching import is_nonlexical_word

_SIBILANT_PREFIXES = ("sh", "ch", "th", "st", "sp", "sk", "sl", "sw", "s", "z", "f", "h")
_NASAL_GLIDE_PREFIXES = ("m", "n", "y", "w", "l", "r")


@dataclass(frozen=True)
class LineCandidate:
    """One candidate alignment for a single lyric line with explicit generator metadata."""

    source: str  # 'cold', 'anchored', 'repetition_dtw', 'detached_island', 'voicing_changepoint', 'joint_boundary'
    base_origin: str  # 'cold', 'anchored', or 'repetition'
    line: Line
    generator_score: float = 0.0


def _norm_token(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _line_key(ln: Line) -> tuple[str, ...]:
    return tuple(t for t in (_norm_token(w.text) for w in ln.words) if t)


def _timed_word_indices(ln: Line) -> list[int]:
    return [idx for idx, w in enumerate(ln.words) if w.start is not None and w.end is not None]


def _line_bounds(ln: Line) -> tuple[float, float]:
    idxs = _timed_word_indices(ln)
    if not idxs:
        return (0.0, 0.0)
    return (float(ln.words[idxs[0]].start), float(ln.words[idxs[-1]].end))  # type: ignore[arg-type]


def _lines_nearly_identical(a: Line, b: Line, tol_s: float = 0.019) -> bool:
    if len(a.words) != len(b.words):
        return False
    for wa, wb in zip(a.words, b.words, strict=True):
        if (wa.start is None) != (wb.start is None) or (wa.end is None) != (wb.end is None):
            return False
        if wa.start is not None and abs(float(wa.start) - float(wb.start)) > tol_s:  # type: ignore[arg-type]
            return False
        if wa.end is not None and abs(float(wa.end) - float(wb.end)) > tol_s:  # type: ignore[arg-type]
            return False
    return True


def _clone_with_boundaries(
    base_line: Line,
    starts: list[float],
    ends: list[float],
    *,
    provenance_tag: str,
    tol_s: float = 0.015,
) -> Line | None:
    """Create a deep-copied `Line` with updated `(starts, ends)` on timed words, guaranteeing
    strict monotonicity (`s < e`, `prev_e <= cur_s`) and tagging modified words' provenance.
    """
    out = base_line.model_copy(deep=True)
    idxs = _timed_word_indices(out)
    if len(idxs) != len(starts) or len(idxs) != len(ends):
        return None
    prev_e = -1.0
    for k, wi in enumerate(idxs):
        s = round(max(0.0, starts[k]), 3)
        e = round(ends[k], 3)
        if prev_e >= 0.0 and s < prev_e:
            s = prev_e
        if e < s + 0.04:
            e = round(s + 0.04, 3)
        w = out.words[wi]
        orig_s = float(w.start)  # type: ignore[arg-type]
        orig_e = float(w.end)  # type: ignore[arg-type]
        if abs(s - orig_s) >= tol_s or abs(e - orig_e) >= tol_s:
            w.provenance = provenance_tag
            if w.confidence is None or w.confidence == 0.0:
                w.confidence = 0.72
        w.start = s
        w.end = e
        prev_e = e
    return out


# ==============================================================================
# 4.1A: Intra-Song Acoustic + Delta-F0 Repetition Matching (Flexible Subseq DTW)
# ==============================================================================


def _label_free_reference_quality(
    ln: Line,
    disagreement_s: float | None,
    profile: TrackAcousticProfile,
    tau_syl_s: float,
) -> float:
    """Rank candidate occurrences of a repeated phrase strictly without ground truth."""
    idxs = _timed_word_indices(ln)
    if not idxs or profile.num_frames == 0:
        return -10.0
    s0, e1 = _line_bounds(ln)
    if e1 - s0 < 0.35:
        return -10.0

    # 1) Cold-vs-anchored agreement bonus (neutral 0.5 prior when anchor-free so fake 0ms agreement isn't rewarded)
    agree_score = 0.5 if disagreement_s is None else math.exp(-disagreement_s / 0.30)

    # 2) Voiced + high-SBR + low-bleed-coherence support
    v_sum = 0.0
    v_cnt = 0
    for wi in idxs:
        w = ln.words[wi]
        fa = profile.frame_at(float(w.start))  # type: ignore[arg-type]
        fb = max(fa + 1, min(profile.num_frames, profile.frame_at(float(w.end))))  # type: ignore[arg-type]
        for f in range(fa, fb):
            audible = 1.0 if profile.eff_db[f] >= profile.breath_floor_db else 0.0
            sw = profile.sbr_weights[f]
            coh = profile.cross_stem_coherence[f]
            v_sum += audible * sw * (1.0 - 0.35 * coh)
            v_cnt += 1
    cov = (v_sum / v_cnt) if v_cnt > 0 else 0.0

    # 3) Word-duration naturalness
    dur_pen = 0.0
    for wi in idxs:
        w = ln.words[wi]
        wd = float(w.end) - float(w.start)  # type: ignore[arg-type]
        exp_d = max(0.16, _est_word_syllables(w.text) * tau_syl_s)
        if wd < 0.08:
            dur_pen += 1.2
        elif wd > max(2.8, 5.5 * exp_d):
            dur_pen += 0.8

    # 4) Silence-canyon check
    canyons = check_silence_canyons([ln], profile.eff_db, profile.frame_s)
    canyon_pen = sum(1.0 if c.severity == "error" else 0.4 for c in canyons)

    confs = [float(ln.words[wi].confidence or 0.5) for wi in idxs]
    mean_c = sum(confs) / len(confs)
    return 1.4 * agree_score + 1.6 * cov + 0.6 * mean_c - dur_pen - canyon_pen


def _downsample_step_features(
    profile: TrackAcousticProfile,
    f_lo: int,
    f_hi: int,
    step_frames: int = 2,
) -> tuple[
    list[tuple[float, ...]],
    list[float],
    list[bool],
    list[float],
    list[float],
    list[float],
]:
    """Extract `40 ms` (`step_frames=2`) sequences `(tract_vec7, rel_f0_st, is_voiced, norm_db, sbr, attack)`."""
    n = profile.num_frames
    f_lo = max(0, min(n, f_lo))
    f_hi = max(f_lo, min(n, f_hi))

    voiced_midis = [
        profile.f0_midi[f]
        for f in range(f_lo, f_hi)
        if profile.f0_voiced[f] and profile.f0_midi[f] > 0.0
    ]
    if voiced_midis:
        vm_s = sorted(voiced_midis)
        med_midi = vm_s[len(vm_s) // 2]
    else:
        med_midi = 0.0

    tracts: list[tuple[float, ...]] = []
    rel_f0: list[float] = []
    v_flags: list[bool] = []
    norm_dbs: list[float] = []
    sbrs: list[float] = []
    attacks: list[float] = []

    for a in range(f_lo, f_hi, step_frames):
        b = min(f_hi, a + step_frames)
        cnt = max(1, b - a)
        # Mean vocal-tract bands 1..7 (`220..7900 Hz`)
        t_vec = tuple(
            sum(profile.shape_db[f][band] for f in range(a, b)) / cnt for band in range(1, 8)
        )
        tracts.append(t_vec)

        v_sub = [
            profile.f0_midi[f]
            for f in range(a, b)
            if profile.f0_voiced[f] and profile.f0_midi[f] > 0.0
        ]
        if v_sub and med_midi > 0.0:
            v_flags.append(True)
            rel_f0.append((sum(v_sub) / len(v_sub)) - med_midi)
        else:
            v_flags.append(False)
            rel_f0.append(0.0)

        mdb = sum(profile.eff_db[f] for f in range(a, b)) / cnt
        norm_dbs.append(max(-0.6, min(1.5, (mdb - profile.breath_floor_db) / 18.0)))
        msbr = (
            sum(
                profile.sbr_weights[f] * (1.0 - 0.35 * profile.cross_stem_coherence[f])
                for f in range(a, b)
            )
            / cnt
        )
        sbrs.append(max(0.0, min(1.0, msbr)))
        att = max(
            profile.onset_strength[f] + 0.35 * profile.word_changepoint_score[f]
            for f in range(a, b)
        )
        attacks.append(min(1.5, att))

    return tracts, rel_f0, v_flags, norm_dbs, sbrs, attacks


def generate_repetition_dtw_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[LineCandidate]]:
    """Phase 4.1A: Generate repeated-phrase candidates via flexible multi-speed Subsequence DTW."""
    out: dict[int, list[LineCandidate]] = {}
    L = len(cold_lines)
    if L < 2 or profile.num_frames < 10:
        return out

    tau_syl = estimate_adaptive_syllable_duration_s(
        anchored_lines if has_machine_anchors else cold_lines
    )
    groups: dict[tuple[str, ...], list[int]] = {}
    for li, ln in enumerate(cold_lines):
        key = _line_key(ln)
        if len(key) >= 2 and any(not is_nonlexical_word(tok) for tok in key):
            groups.setdefault(key, []).append(li)

    step_frames = 2  # 40ms DTW step
    step_s = step_frames * profile.frame_s

    for _key, indices in groups.items():
        if len(indices) < 2:
            continue

        # Select highest label-free quality occurrence as acoustic + melodic template
        best_q = -1e9
        ref_li = -1
        ref_line: Line | None = None
        for li in indices:
            cb = _line_bounds(cold_lines[li])
            ab = _line_bounds(anchored_lines[li])
            dis: float | None = abs(cb[0] - ab[0]) if has_machine_anchors else None
            cand_lns = (
                (anchored_lines[li], cold_lines[li]) if has_machine_anchors else (cold_lines[li],)
            )
            for cand_ln in cand_lns:
                q = _label_free_reference_quality(cand_ln, dis, profile, tau_syl)
                if q > best_q:
                    best_q = q
                    ref_li = li
                    ref_line = cand_ln
        if ref_line is None or best_q < 1.35:
            continue

        ref_s0, ref_e1 = _line_bounds(ref_line)
        ref_dur = ref_e1 - ref_s0
        if ref_dur < 0.45 or ref_dur > 14.0:
            continue
        ref_f0 = profile.frame_at(ref_s0)
        ref_f1 = max(ref_f0 + 4, min(profile.num_frames, profile.frame_at(ref_e1)))
        r_tr, r_f0, r_vf, r_db, _r_sbr, _r_att = _downsample_step_features(
            profile, ref_f0, ref_f1, step_frames
        )
        n_ref = len(r_tr)
        if n_ref < 6:
            continue

        ref_w_idxs = _timed_word_indices(ref_line)

        for tgt_li in indices:
            if tgt_li == ref_li:
                continue
            c_ln = cold_lines[tgt_li]
            a_ln = anchored_lines[tgt_li]
            cb = _line_bounds(c_ln)
            ab = _line_bounds(a_ln)

            # Define safe search window bounded by neighboring lines + generous margin around Cold/Anchored
            prev_floor = 0.0
            if tgt_li > 0:
                c_prev_e = _line_bounds(cold_lines[tgt_li - 1])[1]
                prev_floor = (
                    min(c_prev_e, _line_bounds(anchored_lines[tgt_li - 1])[1])
                    if has_machine_anchors
                    else c_prev_e
                )
            next_ceil = profile.duration
            if tgt_li + 1 < L:
                c_next_s = _line_bounds(cold_lines[tgt_li + 1])[0]
                next_ceil = (
                    max(c_next_s, _line_bounds(anchored_lines[tgt_li + 1])[0])
                    if has_machine_anchors
                    else c_next_s
                )

            lo_ref = min(cb[0], ab[0]) if has_machine_anchors else cb[0]
            hi_ref = max(cb[1], ab[1]) if has_machine_anchors else cb[1]
            win_lo_s = max(0.0, prev_floor - 0.04, lo_ref - 2.2)
            win_hi_s = min(profile.duration, next_ceil + 0.04, hi_ref + 2.2)
            if win_hi_s - win_lo_s < max(0.60, 0.55 * ref_dur):
                continue

            wf0 = profile.frame_at(win_lo_s)
            wf1 = max(wf0 + 6, min(profile.num_frames, profile.frame_at(win_hi_s)))
            w_tr, w_f0, w_vf, w_db, w_sbr, w_att = _downsample_step_features(
                profile, wf0, wf1, step_frames
            )
            n_win = len(w_tr)
            if n_win < max(6, n_ref // 2 + 1):
                continue

            # Precompute local frame-to-frame cost matrix C[i][j]
            # Normalize window pitch relative to each local sub-window median when computing cost:
            # `w_f0` is already centered to the window's median voiced MIDI.
            cost_mat: list[list[float]] = []
            for i in range(n_ref):
                rti = r_tr[i]
                rf0i = r_f0[i]
                rvfi = r_vf[i]
                rdbi = r_db[i]
                row_c: list[float] = []
                for j in range(n_win):
                    wtj = w_tr[j]
                    sq = sum((rti[b] - wtj[b]) ** 2 for b in range(7))
                    spec_d = math.sqrt(sq) / 14.0
                    if rvfi and w_vf[j]:
                        f0_d = 0.35 * min(4.0, abs(rf0i - w_f0[j])) / 3.0
                    elif rvfi and not w_vf[j]:
                        f0_d = 0.22
                    else:
                        f0_d = 0.06
                    db_d = 0.45 * abs(rdbi - w_db[j])
                    bleed_d = 0.85 * (1.0 - w_sbr[j])
                    # Extra penalty if template frame is clearly audible but window frame is deep silence
                    sil_d = 0.75 if (rdbi > 0.15 and w_db[j] < -0.15) else 0.0
                    row_c.append(spec_d + f0_d + db_d + bleed_d + sil_d)
                cost_mat.append(row_c)

            # Normalized Subsequence DTW with (1,1), (1,2), and (2,1) step transitions
            inf = 1e15
            dp = [[inf] * n_win for _ in range(n_ref)]
            bp: list[list[tuple[int, int]]] = [[(-1, -1)] * n_win for _ in range(n_ref)]

            for j in range(n_win):
                # Reward phrase entrance landing on a genuine vocal attack
                dp[0][j] = cost_mat[0][j] - 0.22 * w_att[j]

            for i in range(1, n_ref):
                ci = cost_mat[i]
                dpi = dp[i]
                bpi = bp[i]
                dp_m1 = dp[i - 1]
                dp_m2 = dp[i - 2] if i >= 2 else None
                for j in range(1, n_win):
                    # (1, 1) diagonal 1.0x speed
                    best_v = dp_m1[j - 1] + ci[j]
                    best_p = (i - 1, j - 1)
                    # (1, 2) horizontal 0.5x stretched speed
                    if j >= 2:
                        v12 = dp_m1[j - 2] + 0.52 * (ci[j - 1] + ci[j])
                        if v12 < best_v:
                            best_v = v12
                            best_p = (i - 1, j - 2)
                    # (2, 1) vertical 2.0x compressed speed (advances 2 ref steps -> weight ~2.08)
                    if dp_m2 is not None:
                        v21 = dp_m2[j - 1] + 2.08 * ci[j]
                        if v21 < best_v:
                            best_v = v21
                            best_p = (i - 2, j - 1)
                    dpi[j] = best_v
                    bpi[j] = best_p

            # Pick best subsequence endpoint j*
            best_end_j = min(range(n_win), key=lambda j: dp[n_ref - 1][j])
            norm_dtw_cost = dp[n_ref - 1][best_end_j] / float(n_ref)
            if norm_dtw_cost > 2.25:
                continue

            # Backtrack warping map ref_step_to_win[i]
            path_pairs: list[tuple[int, int]] = []
            ci_p, cj_p = n_ref - 1, best_end_j
            while ci_p >= 0 and cj_p >= 0:
                path_pairs.append((ci_p, cj_p))
                pi, pj = bp[ci_p][cj_p]
                if pi < 0:
                    break
                ci_p, cj_p = pi, pj
            if not path_pairs or path_pairs[-1][0] != 0:
                continue
            path_pairs.reverse()

            # Interpolate complete mapping i in [0..n_ref] -> window step j
            ref_to_win: list[float] = [0.0] * (n_ref + 1)
            known: dict[int, list[int]] = {}
            for ri, wj in path_pairs:
                known.setdefault(ri, []).append(wj)
            last_j = float(path_pairs[0][1])
            for ri in range(n_ref):
                if ri in known:
                    vals = known[ri]
                    ref_to_win[ri] = vals[0] if ri == 0 else (sum(vals) / len(vals))
                    last_j = float(vals[-1])
                else:
                    ref_to_win[ri] = last_j
            ref_to_win[n_ref] = last_j + 1.0

            base_t0 = wf0 * profile.frame_s
            new_starts: list[float] = []
            new_ends: list[float] = []
            for wi in ref_w_idxs:
                rw = ref_line.words[wi]
                rs_rel = max(0.0, min(float(n_ref), (float(rw.start) - ref_s0) / step_s))  # type: ignore[arg-type]
                re_rel = max(rs_rel, min(float(n_ref), (float(rw.end) - ref_s0) / step_s))  # type: ignore[arg-type]
                i0 = min(n_ref - 1, int(math.floor(rs_rel)))
                a0 = rs_rel - i0
                wj_s = (1.0 - a0) * ref_to_win[i0] + a0 * ref_to_win[i0 + 1]

                i1 = min(n_ref - 1, int(math.floor(re_rel)))
                a1 = re_rel - i1
                wj_e = (1.0 - a1) * ref_to_win[i1] + a1 * ref_to_win[i1 + 1]
                new_starts.append(base_t0 + wj_s * step_s)
                new_ends.append(base_t0 + max(wj_s + 1.0, wj_e) * step_s)

            # Snap first word start lightly (+-60ms) to exact 20ms frame onset peak if stronger
            if new_starts:
                f_s0 = profile.frame_at(new_starts[0])
                lo_snap = max(wf0, f_s0 - 3)
                hi_snap = min(wf1 - 1, f_s0 + 3)
                best_f = max(
                    range(lo_snap, hi_snap + 1),
                    key=lambda f: (
                        (
                            profile.onset_strength[f]
                            + 0.45 * profile.word_changepoint_score[f]
                            - 0.08 * abs(f - f_s0)
                        )
                        if profile.eff_db[min(profile.num_frames - 1, f + 1)]
                        >= profile.breath_floor_db
                        else -1.0
                    ),
                )
                snapped_s0 = best_f * profile.frame_s
                if len(new_starts) == 1 or snapped_s0 < new_starts[1] - 0.05:
                    new_starts[0] = snapped_s0

            base_tgt = a_ln if has_machine_anchors else c_ln
            cand_line = _clone_with_boundaries(
                base_tgt, new_starts, new_ends, provenance_tag="cand_rep_dtw"
            )
            dup_of_base = _lines_nearly_identical(cand_line, c_ln) or (
                has_machine_anchors and _lines_nearly_identical(cand_line, a_ln)
            )
            if cand_line is not None and not dup_of_base:
                out.setdefault(tgt_li, []).append(
                    LineCandidate(
                        source="repetition_dtw",
                        base_origin="repetition",
                        line=cand_line,
                        generator_score=round(max(0.0, 2.2 - norm_dtw_cost), 4),
                    )
                )

    return out


# ==============================================================================
# 4.1B: Detached Vocal-Island Candidate Generation
# ==============================================================================


def _find_clean_voiced_subislands(
    profile: TrackAcousticProfile,
    t_lo: float,
    t_hi: float,
    *,
    min_quiet_gap_s: float = 0.28,
    min_island_dur_s: float = 0.22,
) -> list[tuple[float, float, float]]:
    """Find contiguous high-SBR, low-coherence sung sub-islands `(start_s, end_s, peak_db)` in `[t_lo, t_hi]`."""
    n = profile.num_frames
    if n == 0 or t_hi - t_lo < min_island_dur_s:
        return []
    f0 = max(0, min(n, int(math.floor(t_lo / profile.frame_s))))
    f1 = max(f0, min(n, int(math.ceil(t_hi / profile.frame_s))))
    min_gap_f = max(2, int(round(min_quiet_gap_s / profile.frame_s)))
    min_dur_f = max(3, int(round(min_island_dur_s / profile.frame_s)))

    # Frame is sung when above breath floor with high SBR and not pure accompaniment bleed
    mask: list[bool] = []
    for f in range(f0, f1):
        is_sung = (
            profile.eff_db[f] >= profile.breath_floor_db - 1.5
            and profile.sbr_weights[f] >= 0.40
            and profile.cross_stem_coherence[f] <= 0.72
            and (
                profile.active[f]
                or profile.f0_voiced[f]
                or profile.eff_db[f] >= profile.loud_floor_db
            )
        )
        mask.append(is_sung)

    # Extract runs and bridge tiny dips (< min_gap_f) ONLY when the dip does not drop below breath_floor - 5 dB
    runs: list[tuple[int, int]] = []
    i = 0
    m = len(mask)
    while i < m:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < m and mask[j]:
            j += 1
        runs.append((f0 + i, f0 + j))
        i = j

    if not runs:
        return []

    merged: list[tuple[int, int]] = [runs[0]]
    for a, b in runs[1:]:
        pa, pb = merged[-1]
        gap_f = a - pb
        min_gap_db = min(profile.eff_db[pb:a]) if a > pb else profile.loud_floor_db
        if gap_f < min_gap_f and min_gap_db > profile.breath_floor_db - 5.5:
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))

    islands: list[tuple[float, float, float]] = []
    for a, b in merged:
        if b - a < min_dur_f:
            continue
        pk = max(profile.eff_db[a:b])
        mean_coh = sum(profile.cross_stem_coherence[a:b]) / (b - a)
        voiced_frac = sum(1 for f in range(a, b) if profile.f0_voiced[f]) / (b - a)
        if pk < profile.loud_floor_db - 1.5:
            continue
        if mean_coh > 0.65 and voiced_frac < 0.25:
            continue
        # Refine exact attack frame at front of sub-island where eff_db crosses breath_floor
        s_f = a
        while s_f < b - 2 and profile.eff_db[s_f] < profile.breath_floor_db + 1.0:
            s_f += 1
        if s_f > a and profile.onset_strength[s_f] < profile.onset_strength[s_f - 1]:
            s_f -= 1
        islands.append(
            (round(s_f * profile.frame_s, 3), round(b * profile.frame_s, 3), round(pk, 2))
        )
    return islands


def generate_detached_island_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[LineCandidate]]:
    """Phase 4.1B: Recover uncovered detached vocal sub-islands separated by genuine quiet rests."""
    out: dict[int, list[LineCandidate]] = {}
    L = len(cold_lines)
    if L == 0 or profile.num_frames < 10:
        return out

    min_rest_s = 0.35
    min_rest_f = max(4, int(round(min_rest_s / profile.frame_s)))
    origins: tuple[tuple[str, list[Line]], ...] = (
        (("anchored", anchored_lines), ("cold", cold_lines))
        if has_machine_anchors
        else (("cold", cold_lines),)
    )

    for li in range(L):
        for origin_name, base_lines in origins:
            ln = base_lines[li]
            idxs = _timed_word_indices(ln)
            if not idxs:
                continue
            cur_s0, cur_e1 = _line_bounds(ln)
            prev_end = _line_bounds(base_lines[li - 1])[1] if li > 0 else 0.0
            gap_s = cur_s0 - prev_end
            if gap_s < 0.85:
                continue

            # Require a genuine quiet rest (`<= breath_floor - 4.5 dB` for >= 0.35s) after `prev_end`
            # followed by an uncovered voiced vocal island strictly before `cur_s0 - 0.25s`.
            f_prev = profile.frame_at(prev_end + 0.06)
            f_cur = profile.frame_at(cur_s0 - 0.16)
            if f_cur - f_prev < min_rest_f + 6:
                continue

            quiet_end_f: int | None = None
            q_run = 0
            quiet_thresh = min(-38.0, profile.breath_floor_db - 4.0)
            for f in range(f_prev, f_cur):
                if profile.eff_db[f] <= quiet_thresh or profile.sbr_weights[f] < 0.22:
                    q_run += 1
                    if q_run >= min_rest_f and quiet_end_f is None:
                        quiet_end_f = f + 1
                else:
                    if quiet_end_f is not None:
                        break
                    q_run = 0

            if quiet_end_f is None:
                continue

            search_start_s = quiet_end_f * profile.frame_s
            if cur_s0 - search_start_s < 0.35:
                continue

            pre_islands = _find_clean_voiced_subislands(
                profile, search_start_s, cur_s0 - 0.10, min_island_dur_s=0.22
            )
            if not pre_islands:
                continue

            first_pre_s = pre_islands[0][0]
            all_nonlex = all(is_nonlexical_word(ln.words[wi].text) for wi in idxs)
            m_words = len(idxs)

            new_starts = [float(ln.words[wi].start) for wi in idxs]  # type: ignore[arg-type]
            new_ends = [float(ln.words[wi].end) for wi in idxs]  # type: ignore[arg-type]

            if all_nonlex and m_words >= 2:
                # Map detached non-lexical tokens (e.g. `Mm, mm, mm`) onto the full sequence of
                # detached vocal sub-islands across `[first_pre_s .. cur_e1]`.
                span_islands = _find_clean_voiced_subislands(
                    profile,
                    first_pre_s - 0.04,
                    cur_e1 + 0.20,
                    min_quiet_gap_s=0.22,
                    min_island_dur_s=0.22,
                )
                if len(span_islands) >= m_words:
                    chosen_isl = span_islands[:m_words]
                    new_starts = [isl[0] for isl in chosen_isl]
                    new_ends = [isl[1] for isl in chosen_isl]
                else:
                    # Shift first hum onto `pre_islands[0]` while keeping non-overlapping later hums
                    if pre_islands[0][1] <= new_starts[1] - 0.02:
                        new_starts[0] = pre_islands[0][0]
                        new_ends[0] = pre_islands[0][1]
                    else:
                        # Partition `[first_pre_s .. cur_e1]` across strongest change-points
                        new_starts[0] = first_pre_s
                        new_ends[0] = min(new_ends[0], new_starts[1])
            else:
                # Lexical line with uncovered entrance island after a quiet rest:
                # Guard against detaching word 0 across a multi-second intra-phrase silent chasm
                # (e.g. an instrumental intro/interlude vocal effect 3-5s before word 1).
                if m_words == 1:
                    new_starts[0] = first_pre_s
                else:
                    has_clause_punc = (
                        ln.words[idxs[0]].text.rstrip(")]\"'").endswith((",", ";", ":", "—", "-"))
                    )
                    max_intra_gap_s = 1.35 if has_clause_punc else 0.65
                    if new_starts[1] - pre_islands[0][1] > max_intra_gap_s:
                        continue
                    if pre_islands[0][1] <= new_starts[1] - 0.02:
                        new_starts[0] = first_pre_s
                        new_ends[0] = max(first_pre_s + 0.10, min(new_starts[1], pre_islands[0][1]))
                    else:
                        new_starts[0] = first_pre_s

            cand_ln = _clone_with_boundaries(
                ln, new_starts, new_ends, provenance_tag="cand_detached_island"
            )
            if cand_ln is None:
                continue
            base_existing = (
                [cold_lines[li], anchored_lines[li]] if has_machine_anchors else [cold_lines[li]]
            )
            existing = base_existing + [c.line for c in out.get(li, [])]
            if any(_lines_nearly_identical(cand_ln, ex) for ex in existing):
                continue
            out.setdefault(li, []).append(
                LineCandidate(
                    source="detached_island",
                    base_origin=origin_name,
                    line=cand_ln,
                    generator_score=round(min(2.0, (cur_s0 - first_pre_s) * 0.6), 4),
                )
            )

    return out


# ==============================================================================
# 4.1C: Continuous-Voicing Acoustic Change-Point Candidates (Melisma-Guarded)
# ==============================================================================


def _pick_changepoint_peaks(
    profile: TrackAcousticProfile,
    t_lo: float,
    t_hi: float,
    next_word_text: str,
    *,
    max_peaks: int = 2,
    min_sep_s: float = 0.24,
) -> list[tuple[float, float]]:
    """Return top `(score, time_s)` melisma-guarded articulatory change-point peaks in `[t_lo, t_hi]`."""
    n = profile.num_frames
    f_lo = max(1, min(n - 2, int(math.ceil(t_lo / profile.frame_s))))
    f_hi = max(f_lo, min(n - 2, int(math.floor(t_hi / profile.frame_s))))
    if f_hi <= f_lo:
        return []

    w_clean = "".join(ch for ch in next_word_text.lower() if ch.isalpha())
    wants_sib = w_clean.startswith(_SIBILANT_PREFIXES)
    wants_nasal_glide = w_clean.startswith(_NASAL_GLIDE_PREFIXES)

    scored_frames: list[tuple[float, int]] = []
    for f in range(f_lo, f_hi + 1):
        # Melisma safeguard (including +-4 frame FFT window halo around strong pure-F0 melisma centers)
        if (
            profile.melisma_score[f] >= 0.45
            or max(profile.melisma_score[max(0, f - 4) : min(n, f + 5)]) >= 0.68
        ):
            continue
        # Require continuous voicing / audible vocal engagement around the candidate split
        if (
            profile.eff_db[f] < profile.breath_floor_db - 4.0
            and profile.eff_db[min(n - 1, f + 1)] < profile.breath_floor_db - 2.0
        ):
            continue
        sc = (
            profile.word_changepoint_score[f]
            + 0.55 * profile.onset_strength[f] * profile.sbr_weights[f]
        )
        if wants_sib:
            sc += 0.90 * profile.sibilant_ratio[f]
        if wants_nasal_glide:
            sc += 0.16 * profile.articulatory_flux[f]
        sc -= 0.40 * profile.cross_stem_coherence[f]
        scored_frames.append((sc, f))

    if not scored_frames:
        return []

    # Local peak picking with >= min_sep_s separation
    local_max: list[tuple[float, float]] = []
    score_by_f = dict((f, sc) for sc, f in scored_frames)
    for sc, f in scored_frames:
        if sc < 0.55:
            continue
        if sc >= score_by_f.get(f - 1, -1e9) and sc >= score_by_f.get(f + 1, -1e9):
            local_max.append((sc, round(f * profile.frame_s, 3)))

    local_max.sort(reverse=True)
    chosen: list[tuple[float, float]] = []
    for sc, ts in local_max:
        if all(abs(ts - ots) >= min_sep_s for _osc, ots in chosen):
            chosen.append((round(sc, 4), ts))
        if len(chosen) >= max_peaks:
            break
    return chosen


def generate_voicing_changepoint_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[LineCandidate]]:
    """Phase 4.1C: Propose melisma-guarded continuous-voicing shared-boundary candidates on
    words exceeding the song-adaptive `3x` expected syllable duration (`+ 1.20s` cap) trigger.
    """
    out: dict[int, list[LineCandidate]] = {}
    L = len(cold_lines)
    if L == 0 or profile.num_frames < 10:
        return out

    tau_syl = estimate_adaptive_syllable_duration_s(
        anchored_lines if has_machine_anchors else cold_lines
    )
    origin_pairs = (
        (("anchored", anchored_lines), ("cold", cold_lines))
        if has_machine_anchors
        else (("cold", cold_lines),)
    )

    for li in range(L):
        corroborated_line = False
        if has_machine_anchors and li < len(anchored_lines):
            c_ws_dis = [w for w in cold_lines[li].words if w.start is not None]
            a_ws_dis = [w for w in anchored_lines[li].words if w.start is not None]
            if c_ws_dis and len(c_ws_dis) == len(a_ws_dis):
                line_dis = max(
                    abs(float(cw.start) - float(aw.start))  # type: ignore[arg-type]
                    for cw, aw in zip(c_ws_dis, a_ws_dis, strict=True)
                )
                corroborated_line = line_dis < 0.18

        for origin_name, base_lines in origin_pairs:
            ln = base_lines[li]
            idxs = _timed_word_indices(ln)
            m_words = len(idxs)
            if m_words < 2:
                continue

            starts = [float(ln.words[wi].start) for wi in idxs]  # type: ignore[arg-type]
            ends = [float(ln.words[wi].end) for wi in idxs]  # type: ignore[arg-type]

            # Inspect shared boundaries `b_k = (w_{k-1}.end, w_k.start)` (`k = 1 .. m_words - 1`)
            # where an interior word overran (`dur_prev >= trig_prev`) OR `w_k` started prematurely
            # inside `w_{k-1}`'s sustain (avoiding false splits on normal 1.2-2.4s phrase-final notes).
            per_boundary_best: list[tuple[float, int, float]] = []
            for k in range(1, m_words):
                w_prev = ln.words[idxs[k - 1]]
                w_cur = ln.words[idxs[k]]
                dur_prev = ends[k - 1] - starts[k - 1]
                dur_cur = ends[k] - starts[k]
                gap = starts[k] - ends[k - 1]
                if gap > 0.28:
                    continue

                exp_prev = max(0.18, _est_word_syllables(w_prev.text) * tau_syl)
                exp_cur = max(0.18, _est_word_syllables(w_cur.text) * tau_syl)
                trig_prev = adaptive_word_trigger_threshold_s(w_prev.text, tau_syl)
                trig_cur = adaptive_word_trigger_threshold_s(w_cur.text, tau_syl)

                prev_overlong = dur_prev >= trig_prev
                swallowed_prev = (
                    dur_cur >= max(1.45, trig_cur)
                    and dur_prev <= max(0.40, 0.85 * exp_prev)
                    and dur_cur >= 3.2 * max(0.05, dur_prev)
                )
                if k < m_words - 1:
                    cur_overlong = swallowed_prev or (
                        dur_cur >= trig_cur and dur_cur >= 2.4 * max(0.08, dur_prev)
                    )
                else:
                    # Phrase-final sustained notes (1.2-2.5s) are natural in singing; only trigger
                    # when the final word is severely runaway or crushed the preceding word.
                    cur_overlong = swallowed_prev or dur_cur >= max(2.65, 6.0 * exp_cur)

                if not (prev_overlong or cur_overlong):
                    continue
                # When Cold and Anchored independently corroborated every word within <180ms,
                # only split multi-second spans if there is severe duration asymmetry/overrun.
                if (
                    corroborated_line
                    and not swallowed_prev
                    and dur_prev < max(2.2, 4.2 * exp_prev)
                    and dur_cur < max(2.4, 4.8 * exp_cur)
                ):
                    continue

                # Search across the joint 2-word interval `[starts[k-1] + min_prev, ends[k] - min_cur]`.
                # When the combined 2-word span exceeds 1.5s, guard the first ~280-360ms of `w_{k-1}`
                # so `w_{k-1}`'s own initial consonant->vowel release (e.g. `/sh/ -> /i/` in "shit"
                # at +200ms) is never mistaken for the onset of `w_k`.
                total_pair_span = ends[k] - starts[k - 1]
                if total_pair_span >= 1.50:
                    min_prev = max(0.28, min(0.40, 1.15 * exp_prev))
                    min_cur = max(0.18, min(0.32, 0.85 * exp_cur))
                else:
                    min_prev = max(0.12, min(0.24, 0.55 * exp_prev))
                    min_cur = max(0.12, min(0.24, 0.55 * exp_cur))
                t_lo = starts[k - 1] + min_prev
                t_hi = ends[k] - min_cur
                if t_hi - t_lo < 0.22:
                    continue

                cur_bf = profile.frame_at(starts[k])
                raw_cur_sc = (
                    profile.word_changepoint_score[cur_bf]
                    + 0.55 * profile.onset_strength[cur_bf] * profile.sbr_weights[cur_bf]
                )
                # If `starts[k]` was parked within 420ms of `w_{k-1}`'s own attack while `w_k` ran
                # 3.2x+ longer (`Drinking Age` L8 `shit,[0.32s] | yeah[4.72s]`), `raw_cur_sc` is
                # contaminated by `w_{k-1}`'s 240ms multi-scale onset halo.
                in_prev_attack_halo = dur_prev <= 0.42 and dur_cur >= 3.2 * max(0.05, dur_prev)

                peaks = _pick_changepoint_peaks(profile, t_lo, t_hi, w_cur.text, max_peaks=2)
                best_for_k: tuple[float, int, float] | None = None
                quiet_hole_db = min(-38.0, profile.breath_floor_db - 6.0)
                min_hole_frames = max(6, int(round(0.32 / profile.frame_s)))
                for pk_sc, pk_t in peaks:
                    if abs(pk_t - starts[k]) < 0.08:
                        continue
                    # Continuous-voicing split invariant: moving `w_k.start` earlier (`pk_t < starts[k]`)
                    # or later (`pk_t > starts[k]`) must NEVER drag a word across a >=320ms dead-silence
                    # rest (`Drinking Age` L19 2.5s rest between `oh...` and `hm,`).
                    chk_lo = profile.frame_at(min(pk_t, starts[k]))
                    chk_hi = profile.frame_at(max(pk_t, starts[k]))
                    q_streak = 0
                    crosses_silence_rest = False
                    for f_chk in range(chk_lo, chk_hi):
                        if (
                            profile.eff_db[f_chk] <= quiet_hole_db
                            or profile.sbr_weights[f_chk] < 0.25
                        ):
                            q_streak += 1
                            if q_streak >= min_hole_frames:
                                crosses_silence_rest = True
                                break
                        else:
                            q_streak = 0
                    if crosses_silence_rest:
                        continue
                    eff_cur_sc = (
                        min(raw_cur_sc, 0.90)
                        if (in_prev_attack_halo and pk_t >= starts[k] + 0.35)
                        else raw_cur_sc
                    )
                    if pk_sc >= max(0.85, eff_cur_sc + 0.25):
                        cand_tuple = (pk_sc - eff_cur_sc, k, pk_t)
                        if best_for_k is None or cand_tuple[0] > best_for_k[0]:
                            best_for_k = cand_tuple
                if best_for_k is not None:
                    per_boundary_best.append(best_for_k)

            if not per_boundary_best:
                continue

            per_boundary_best.sort(reverse=True)
            # Emit top proposal per triggered anomalous boundary (up to 3 distinct boundaries per line)
            emitted_for_origin = 0
            for gain, k_idx, new_b in per_boundary_best:
                cand_s = list(starts)
                cand_e = list(ends)
                cand_e[k_idx - 1] = new_b
                cand_s[k_idx] = new_b
                cand_ln = _clone_with_boundaries(
                    ln, cand_s, cand_e, provenance_tag="cand_voicing_cp"
                )
                if cand_ln is None:
                    continue
                base_existing = (
                    [cold_lines[li], anchored_lines[li]]
                    if has_machine_anchors
                    else [cold_lines[li]]
                )
                existing = base_existing + [c.line for c in out.get(li, [])]
                if any(_lines_nearly_identical(cand_ln, ex) for ex in existing):
                    continue
                out.setdefault(li, []).append(
                    LineCandidate(
                        source="voicing_changepoint",
                        base_origin=origin_name,
                        line=cand_ln,
                        generator_score=round(gain, 4),
                    )
                )
                emitted_for_origin += 1
                if emitted_for_origin >= 3:
                    break

    return out


# ==============================================================================
# 4.1D: Joint Neighboring-Word Shared-Boundary Optimization (Intra-Line DP)
# ==============================================================================


def _onset_frame_likelihood(
    profile: TrackAcousticProfile,
    f: int,
    word_text: str,
) -> float:
    n = profile.num_frames
    if f < 0 or f >= n:
        return -5.0
    f_post = min(n - 1, f + 1)
    # Penalize placing a word onset inside deep silence
    engaged = max(-1.6, min(0.8, (profile.eff_db[f_post] - profile.breath_floor_db) / 10.0))
    cp = (
        0.0
        if profile.melisma_score[f] >= 0.45
        else min(2.2, 0.42 * profile.word_changepoint_score[f])
    )
    att = 1.35 * profile.onset_strength[f] * profile.sbr_weights[f]
    w_clean = "".join(ch for ch in word_text.lower() if ch.isalpha())
    sib_bonus = 0.70 * profile.sibilant_ratio[f] if w_clean.startswith(_SIBILANT_PREFIXES) else 0.0
    bleed_pen = 0.45 * profile.cross_stem_coherence[f] * (1.0 - profile.sbr_weights[f])
    return att + cp + 0.55 * engaged + sib_bonus - bleed_pen


def _optimal_coupled_word_end(
    profile: TrackAcousticProfile,
    w_start_s: float,
    next_boundary_s: float,
    orig_gap_s: float,
) -> tuple[float, float]:
    """Determine optimal `w.end <= next_boundary_s` (supporting selective previous-word shortening
    when vocals release into sub-breath-floor decay before `next_boundary_s`) and its offset score.
    """
    min_end_s = min(next_boundary_s, w_start_s + 0.06)
    default_end_s = max(min_end_s, next_boundary_s - max(0.0, orig_gap_s))
    n = profile.num_frames
    if n == 0:
        return (round(default_end_s, 3), 0.0)

    f_start = profile.frame_at(w_start_s)
    f_def = max(f_start + 1, min(n - 1, profile.frame_at(default_end_s)))

    # Selective previous-word release shortening: if trailing frames before `f_def` have already
    # fallen below `breath_floor - 3.5 dB` after an earlier voiced nucleus, trim back cleanly.
    peak_in_word = max(profile.eff_db[f_start : f_def + 1]) if f_def >= f_start else -60.0
    f_trim = f_def
    if peak_in_word >= profile.loud_floor_db - 1.0:
        release_floor = profile.breath_floor_db - 3.0
        while f_trim > f_start + 3 and profile.eff_db[f_trim - 1] < release_floor:
            f_trim -= 1

    best_f = f_trim
    best_sc = min(1.5, 0.55 * profile.offset_release_score[best_f])
    # Also check +-2 frames around `f_trim` (never exceeding `next_boundary_s`) for sharpest release
    f_cap = profile.frame_at(next_boundary_s)
    for cand_f in range(max(f_start + 2, f_trim - 2), min(n - 1, f_cap, f_trim + 2) + 1):
        pre_f = max(0, cand_f - 1)
        pre_audible = 0.35 if profile.eff_db[pre_f] >= profile.breath_floor_db - 2.0 else -0.55
        sc = (
            min(1.5, 0.55 * profile.offset_release_score[cand_f])
            + pre_audible
            - 0.04 * abs(cand_f - f_def)
        )
        if sc > best_sc:
            best_sc = sc
            best_f = cand_f

    chosen_end = max(min_end_s, min(next_boundary_s, best_f * profile.frame_s))
    return (round(chosen_end, 3), best_sc)


def optimize_line_joint_boundaries(
    ln: Line,
    profile: TrackAcousticProfile,
    *,
    hard_min_s: float,
    hard_max_s: float,
    tau_syl_s: float,
    max_shift_s: float = 0.24,
) -> tuple[Line | None, float]:
    """Solve exact intra-line Viterbi DP over coupled neighboring word boundaries `(b_0, ..., b_M)`."""
    idxs = _timed_word_indices(ln)
    M = len(idxs)
    if M == 0 or profile.num_frames < 6:
        return (None, 0.0)

    orig_starts = [float(ln.words[wi].start) for wi in idxs]  # type: ignore[arg-type]
    orig_ends = [float(ln.words[wi].end) for wi in idxs]  # type: ignore[arg-type]
    orig_durs = [max(0.04, e - s) for s, e in zip(orig_starts, orig_ends, strict=True)]
    orig_gaps = [
        max(0.0, orig_starts[m] - orig_ends[m - 1]) if m < M else 0.0 for m in range(1, M + 1)
    ]
    # Preserve large genuine intra-line rests (> 0.35s) unchanged by capping orig_gap cleanly
    base_b = list(orig_starts) + [orig_ends[-1]]

    # Build local candidate grid `B_m` around each boundary `b_m` (`m = 0..M`), ALWAYS containing `base_b[m]`
    step_s = (
        2 * profile.frame_s
    )  # 40ms grid steps (+ exact original boundary + strongest local peak)
    n_steps = max(1, int(round(max_shift_s / step_s)))
    grids: list[list[float]] = []
    stiffness_m: list[float] = []
    for m in range(M + 1):
        bm = base_b[m]
        cands_set: set[float] = {round(bm, 3)}
        stiff = 0.85
        lock_boundary = False
        forbid_ctc_vowel_drag = False
        starts_sib = False
        fp = profile.frame_at(bm)

        if m < M:
            pw = ln.words[idxs[m]]
            pv = str(pw.provenance or "")
            in_deep_sil = profile.eff_db[fp] < profile.breath_floor_db - 10.5
            w_clean = "".join(ch for ch in pw.text.lower() if ch.isalpha())
            starts_sib = w_clean.startswith(_SIBILANT_PREFIXES)
            if pv == "qwen3" and pw.onset_prob_100ms is not None and not in_deep_sil:
                p100 = float(pw.onset_prob_100ms)
                if p100 >= 0.80:
                    lock_boundary = True
                stiff = max(0.65, 0.70 + 0.95 * p100)
            elif pv == "ctc":
                if not in_deep_sil:
                    # 20ms CTC already anchors consonant entrances ahead of vowel energy peaks;
                    # prevent forward vowel-drag unless snapping onto a sharper sibilant burst.
                    forbid_ctc_vowel_drag = True
                if pw.onset_prob_100ms is not None:
                    stiff = max(0.70, 0.65 + 0.75 * float(pw.onset_prob_100ms))
            elif pv in (
                "singability_repair",
                "prosody_repair",
                "entrance_recovery",
                "acoustic_invariant",
            ):
                stiff = 0.60

        stiffness_m.append(stiff)

        def _allow_grid_time(
            t_cand: float,
            *,
            _bm: float = bm,
            _lock: bool = lock_boundary,
            _forbid: bool = forbid_ctc_vowel_drag,
            _sib: bool = starts_sib,
            _fp: int = fp,
        ) -> bool:
            if not (hard_min_s <= t_cand <= hard_max_s):
                return False
            if abs(t_cand - _bm) < 1e-4:
                return True
            if _lock:
                return False
            if _forbid and t_cand > _bm + 0.025:
                fc = profile.frame_at(t_cand)
                if not (_sib and profile.sibilant_ratio[fc] > profile.sibilant_ratio[_fp] + 0.12):
                    return False
            return True

        for k in range(-n_steps, n_steps + 1):
            t_c = round(bm + k * step_s, 3)
            if _allow_grid_time(t_c):
                cands_set.add(t_c)
        # Include exact 20ms frame peak within +-max_shift_s so 20ms onset resolution isn't quantized
        f_lo = profile.frame_at(max(hard_min_s, bm - max_shift_s))
        f_hi = profile.frame_at(min(hard_max_s, bm + max_shift_s))
        if f_hi > f_lo and not lock_boundary:
            if m < M:
                w_txt = ln.words[idxs[m]].text
                valid_fs = [
                    f
                    for f in range(f_lo, f_hi + 1)
                    if _allow_grid_time(round(f * profile.frame_s, 3))
                ]
                if valid_fs:
                    pk_f = max(valid_fs, key=lambda f: _onset_frame_likelihood(profile, f, w_txt))
                    cands_set.add(round(pk_f * profile.frame_s, 3))
            else:
                pk_f = max(range(f_lo, f_hi + 1), key=lambda f: profile.offset_release_score[f])
                pk_t = round(pk_f * profile.frame_s, 3)
                if hard_min_s <= pk_t <= hard_max_s:
                    cands_set.add(pk_t)
        grids.append(sorted(cands_set))

    # Precompute unary onset scores and cumulative voiced-SBR prefix sum for O(1) interval continuity
    n_f = profile.num_frames
    prefix_vsbr = [0.0] * (n_f + 1)
    prefix_hole = [0] * (n_f + 1)
    hole_thresh = profile.breath_floor_db - 5.0
    for f in range(n_f):
        aud = 1.0 if profile.eff_db[f] >= profile.breath_floor_db - 1.0 else 0.0
        prefix_vsbr[f + 1] = prefix_vsbr[f] + aud * profile.sbr_weights[f]
        prefix_hole[f + 1] = prefix_hole[f] + (1 if profile.eff_db[f] < hole_thresh else 0)

    unary_on: list[list[float]] = []
    for m in range(M + 1):
        row_u: list[float] = []
        stiff_val = stiffness_m[m]
        for t in grids[m]:
            shift_pen = stiff_val * (((t - base_b[m]) / 0.18) ** 2)
            if m < M:
                on_sc = _onset_frame_likelihood(
                    profile, profile.frame_at(t), ln.words[idxs[m]].text
                )
            else:
                on_sc = 0.0
            row_u.append(on_sc - shift_pen)
        unary_on.append(row_u)

    # Exact Viterbi DP over `m = 0 .. M`
    neg_inf = -1e15
    dp: list[list[float]] = [list(unary_on[0])]
    back: list[list[int]] = []
    chosen_ends_cache: list[list[list[float]]] = []

    for m in range(1, M + 1):
        prev_grid = grids[m - 1]
        cur_grid = grids[m]
        w_obj = ln.words[idxs[m - 1]]
        exp_syl_dur = max(0.14, _est_word_syllables(w_obj.text) * tau_syl_s)
        orig_d = orig_durs[m - 1]
        orig_g = orig_gaps[m - 1] if orig_gaps[m - 1] <= 0.35 else orig_gaps[m - 1]
        is_nonlex = is_nonlexical_word(w_obj.text)

        cur_dp = [neg_inf] * len(cur_grid)
        cur_bp = [-1] * len(cur_grid)
        end_mat = [[0.0] * len(cur_grid) for _ in range(len(prev_grid))]

        for j, t_cur in enumerate(cur_grid):
            u_j = unary_on[m][j]
            best_val = neg_inf
            best_i = -1
            for i, t_prev in enumerate(prev_grid):
                if t_cur < t_prev + 0.06:
                    continue
                prev_sc = dp[m - 1][i]
                if prev_sc <= neg_inf * 0.5:
                    continue

                w_end, off_sc = _optimal_coupled_word_end(profile, t_prev, t_cur, orig_g)
                end_mat[i][j] = w_end
                dur = max(0.04, w_end - t_prev)

                # Coupled duration plausibility: reward preserving healthy relative word duration
                # when neighboring boundaries shift together (`Real Life` "it ... if"), while also
                # pulling crushed/stretched durations gently toward syllable-rate expectation.
                rel_keep = -0.75 * (((dur - orig_d) / max(0.14, 0.55 * orig_d)) ** 2)
                syl_prior = (
                    0.0 if is_nonlex else -0.30 * ((math.log(max(0.06, dur) / exp_syl_dur)) ** 2)
                )
                crush_pen = -1.40 if dur < 0.085 else 0.0

                # Acoustic continuity inside `[t_prev, w_end]`
                fa = profile.frame_at(t_prev)
                fb = max(fa + 1, min(n_f, profile.frame_at(w_end)))
                span_f = max(1, fb - fa)
                cont_vsbr = (prefix_vsbr[fb] - prefix_vsbr[fa]) / span_f
                hole_frac = (prefix_hole[fb] - prefix_hole[fa]) / span_f
                cont_sc = 0.70 * cont_vsbr - (
                    1.10 * hole_frac if not is_nonlex else 0.35 * hole_frac
                )

                cand_val = (
                    prev_sc + u_j + 0.55 * off_sc + rel_keep + syl_prior + crush_pen + cont_sc
                )
                if cand_val > best_val:
                    best_val = cand_val
                    best_i = i
            cur_dp[j] = best_val
            cur_bp[j] = best_i

        dp.append(cur_dp)
        back.append(cur_bp)
        chosen_ends_cache.append(end_mat)

    best_last_j = max(range(len(grids[M])), key=lambda j: dp[M][j])
    best_total = dp[M][best_last_j]
    if best_total <= neg_inf * 0.5:
        return (None, 0.0)

    # Compute baseline score of the exact original boundaries `base_b` for gain reporting
    orig_indices = [grids[m].index(round(base_b[m], 3)) for m in range(M + 1)]
    orig_score = unary_on[0][orig_indices[0]]
    for m in range(1, M + 1):
        i_o, j_o = orig_indices[m - 1], orig_indices[m]
        t_p, t_c = grids[m - 1][i_o], grids[m][j_o]
        w_e = orig_ends[m - 1]
        dur = max(0.04, w_e - t_p)
        fa = profile.frame_at(t_p)
        fb = max(fa + 1, min(n_f, profile.frame_at(w_e)))
        span_f = max(1, fb - fa)
        cont_vsbr = (prefix_vsbr[fb] - prefix_vsbr[fa]) / span_f
        hole_frac = (prefix_hole[fb] - prefix_hole[fa]) / span_f
        is_nl = is_nonlexical_word(ln.words[idxs[m - 1]].text)
        exp_sd = max(0.14, _est_word_syllables(ln.words[idxs[m - 1]].text) * tau_syl_s)
        syl_p = 0.0 if is_nl else -0.30 * ((math.log(max(0.06, dur) / exp_sd)) ** 2)
        wf_e = profile.frame_at(w_e)
        pre_aud_o = (
            0.35 if profile.eff_db[max(0, wf_e - 1)] >= profile.breath_floor_db - 2.0 else -0.55
        )
        off_o = min(1.5, 0.55 * profile.offset_release_score[wf_e]) + pre_aud_o
        orig_score += (
            unary_on[m][j_o]
            + 0.55 * off_o
            + syl_p
            + (-1.40 if dur < 0.085 else 0.0)
            + 0.70 * cont_vsbr
            - (1.10 * hole_frac if not is_nl else 0.35 * hole_frac)
        )

    # Backtrack optimal `(b_0, ..., b_M)` and coupled `ends`
    chosen_j = [0] * (M + 1)
    chosen_j[M] = best_last_j
    for m in range(M, 0, -1):
        prev_i = back[m - 1][chosen_j[m]]
        if prev_i < 0:
            return (None, 0.0)
        chosen_j[m - 1] = prev_i

    opt_starts = [grids[m][chosen_j[m]] for m in range(M)]
    opt_ends = [chosen_ends_cache[m - 1][chosen_j[m - 1]][chosen_j[m]] for m in range(1, M + 1)]

    cand_ln = _clone_with_boundaries(ln, opt_starts, opt_ends, provenance_tag="cand_joint_boundary")
    if cand_ln is None or _lines_nearly_identical(cand_ln, ln):
        return (None, 0.0)
    return (cand_ln, round(max(0.0, best_total - orig_score), 4))


def generate_joint_boundary_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[LineCandidate]]:
    """Phase 4.1D: Generate joint neighboring-word shared-boundary DP alternatives around
    existing `ANCHORED` and `COLD` candidates (always preserving the original candidates).
    """
    out: dict[int, list[LineCandidate]] = {}
    L = len(cold_lines)
    if L == 0 or profile.num_frames < 10:
        return out

    tau_syl = estimate_adaptive_syllable_duration_s(
        anchored_lines if has_machine_anchors else cold_lines
    )
    origin_pairs = (
        (("anchored", anchored_lines), ("cold", cold_lines))
        if has_machine_anchors
        else (("cold", cold_lines),)
    )

    for li in range(L):
        for origin_name, base_lines in origin_pairs:
            ln = base_lines[li]
            s0, e1 = _line_bounds(ln)
            prev_end = _line_bounds(base_lines[li - 1])[1] if li > 0 else 0.0
            next_start = _line_bounds(base_lines[li + 1])[0] if li + 1 < L else profile.duration
            hard_min = max(0.0, prev_end - 0.16, s0 - 0.28)
            hard_max = min(profile.duration, max(e1, next_start + 0.16), e1 + 0.28)
            if li == 0:
                hard_min = max(0.0, s0 - 0.28)
            if li == L - 1:
                hard_max = min(profile.duration, e1 + 0.28)

            opt_ln, gain = optimize_line_joint_boundaries(
                ln,
                profile,
                hard_min_s=hard_min,
                hard_max_s=hard_max,
                tau_syl_s=tau_syl,
            )
            if opt_ln is None or gain < 0.08:
                continue
            base_existing = (
                [cold_lines[li], anchored_lines[li]] if has_machine_anchors else [cold_lines[li]]
            )
            existing = base_existing + [c.line for c in out.get(li, [])]
            if any(_lines_nearly_identical(opt_ln, ex) for ex in existing):
                continue
            out.setdefault(li, []).append(
                LineCandidate(
                    source="joint_boundary",
                    base_origin=origin_name,
                    line=opt_ln,
                    generator_score=gain,
                )
            )
    return out


# ==============================================================================
# Unified Multi-Generator Candidate Pool Builder (Configurable Stages)
# ==============================================================================


def generate_ctc_word_boundary_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile,
    *,
    has_machine_anchors: bool = True,
) -> dict[int, list[LineCandidate]]:
    """Phase 5.5: Generate intra-line word-boundary CTC Viterbi candidates (`source='ctc_word_boundary'`).

    Targets multi-word lines where an interior word is severely stretched (`>= 1.10s` or `>= 3x`
    adaptive syllable duration) or cold-vs-anchored internal boundaries disagree (`>= 0.25s`),
    recovering transitions inside continuous vocal energy (e.g. *Drinking Age* `L8` & `L17`)
    while preserving candidate-level gating (`L18` control).
    """
    from deepcuts.coarse_phrase import align_line_words_with_ctc_posteriors

    out: dict[int, list[LineCandidate]] = {}
    L = len(cold_lines)
    ctc_post = getattr(profile, "ctc_char_log_posteriors", None)
    if L == 0 or profile.num_frames < 10 or not ctc_post:
        return out

    tau_syl = estimate_adaptive_syllable_duration_s(
        anchored_lines if has_machine_anchors else cold_lines
    )
    origin_pairs = (
        (("anchored", anchored_lines), ("cold", cold_lines))
        if has_machine_anchors
        else (("cold", cold_lines),)
    )

    for li in range(L):
        for origin_name, base_lines in origin_pairs:
            ln = base_lines[li]
            idxs = _timed_word_indices(ln)
            if len(idxs) < 2:
                continue
            durs = [
                float(ln.words[i].end) - float(ln.words[i].start)  # type: ignore[arg-type]
                for i in idxs
            ]
            has_long_span = any(
                d >= max(1.05, 2.8 * max(1, _est_word_syllables(ln.words[idxs[k]].text)) * tau_syl)
                for k, d in enumerate(durs)
            )
            has_low_conf = any(
                (ln.words[i].confidence is not None and float(ln.words[i].confidence) < 0.55)
                or ln.words[i].provenance == "interpolated"
                for i in idxs
            )
            if not (has_long_span or has_low_conf):
                continue

            cand_ln, ctc_gain = align_line_words_with_ctc_posteriors(
                ln,
                ctc_post,
                profile.frame_s,
                profile=profile,
                tau_syl_s=tau_syl,
            )
            if cand_ln is None:
                continue
            max_move_s = max(
                abs(float(cand_ln.words[i].start) - float(ln.words[i].start))  # type: ignore[arg-type]
                for i in idxs
            )
            if max_move_s < 0.10 or ctc_gain < -0.02:
                continue

            base_existing = (
                [cold_lines[li], anchored_lines[li]] if has_machine_anchors else [cold_lines[li]]
            )
            existing = base_existing + [c.line for c in out.get(li, [])]
            if any(_lines_nearly_identical(cand_ln, ex) for ex in existing):
                continue
            out.setdefault(li, []).append(
                LineCandidate(
                    source="ctc_word_boundary",
                    base_origin=origin_name,
                    line=cand_ln,
                    generator_score=round(max(0.10, min(2.0, 0.70 + 1.80 * ctc_gain)), 4),
                )
            )
    return out


def generate_cohere_nano_phrase_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile | None,
    cohere_nano_lines: list[Line] | None,
    *,
    has_machine_anchors: bool = True,
    cohere_window_results: list[dict[str, object]] | None = None,
    cohere_asr_chunks: list[dict[str, object]] | None = None,
    require_corroboration: bool = True,
) -> dict[int, list[LineCandidate]]:
    """Phase 6.0A: Expose Cohere Nano forced-alignment line candidates to `LearnedTwoStageSelector`.

    For each line `li` with valid monotonic Nano boundaries and normalized token parity:
    1. `cohere_nano_phrase` (`base_origin='cohere_nano'`): Raw 10ms refined Cohere Nano phrase.
    2. `cohere_nano_sustain` (`base_origin='cohere_nano'`): Sustain-preserving Nano alternative
       combining interior phonetic-gap attack recovery, unbroken-voicing interior release holds,
       and line-final sustained vowel preservation across unbroken `SwiftF0` voicing.

    Assigns a strictly label-free `generator_score` combining unambiguous free-ASR LCS corroboration,
    independent local vocal-island window confirmation, CTC character-attack melisma guarding, and
    sustained-hold retention.
    """
    from deepcuts.phrase_repair import (
        _ctc_first_char_peak,
        _dist_ms,
        _line_is_valid_monotonic,
        _signed_shift_ms,
        apply_sustained_vowel_releases,
        assemble_windowed_nano_lines_with_coverage,
        enrich_nano_line_with_interior_holds,
        extract_unambiguous_asr_cues_for_lines,
        normalize_transcript_token,
        propose_sustained_vowel_release_candidates,
        sanitize_free_transcript_chunks,
    )

    if not cohere_nano_lines or len(cohere_nano_lines) != len(cold_lines):
        return {}

    ref_lines = anchored_lines if has_machine_anchors else cold_lines
    win_list = list(cohere_window_results or [])
    merged_win, win_covered = (
        assemble_windowed_nano_lines_with_coverage(
            cohere_nano_lines, win_list, base_lines=ref_lines
        )
        if win_list
        else ([], set())
    )

    clean_chunks, _ = sanitize_free_transcript_chunks(list(cohere_asr_chunks or []))
    asr_cues = (
        extract_unambiguous_asr_cues_for_lines(ref_lines, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in ref_lines]
    )

    out: dict[int, list[LineCandidate]] = {}
    n_lines = len(cold_lines)
    for li in range(n_lines):
        nln = cohere_nano_lines[li]
        rln = ref_lines[li]
        if not nln.words or len(nln.words) != len(rln.words) or not _line_is_valid_monotonic(nln):
            continue
        if not all(
            normalize_transcript_token(nw.text) == normalize_transcript_token(rw.text)
            for nw, rw in zip(nln.words, rln.words, strict=True)
        ):
            continue

        # Compute label-free corroboration score
        asr_net_votes = 0
        for wi, cue_s in enumerate(asr_cues[li]):
            if cue_s is None:
                continue
            ns = float(nln.words[wi].start)  # type: ignore[arg-type]
            rs = float(rln.words[wi].start or ns)
            dn = _dist_ms(ns, cue_s)
            dr = _dist_ms(rs, cue_s)
            if dn <= 200.0 and dr > 1000.0:
                asr_net_votes += 1
            elif dr <= 200.0 and dn > 1000.0:
                asr_net_votes -= 1

        win_support_cnt = 0
        shifts_ms = [
            _signed_shift_ms(float(nw.start), float(rw.start or nw.start))  # type: ignore[arg-type]
            for nw, rw in zip(nln.words, rln.words, strict=True)
        ]
        max_abs_shift_ms = max((abs(d) for d in shifts_ms), default=0.0)
        # Only propose macro Nano phrase candidates when Nano actually disagrees with the base phrase by >= 350 ms
        # (sub-350ms speech-trained Nano jitter inside an already-located Qwen3 syllable is 6.5:1 damaging).
        if max_abs_shift_ms < 350.0:
            continue
        if li in win_covered and li < len(merged_win):
            cln = merged_win[li]
            for j, (nw, rw, cw) in enumerate(zip(nln.words, rln.words, cln.words, strict=True)):
                if rw.start is None or nw.start is None or cw.start is None:
                    continue
                d_nb = shifts_ms[j]
                d_cb = _signed_shift_ms(float(cw.start), float(rw.start))
                d_nc = _dist_ms(float(nw.start), float(cw.start))
                if abs(d_nb) >= 350.0 and d_nc <= 150.0 and d_nb * d_cb > 0.0:
                    win_support_cnt += 1

        if require_corroboration and asr_net_votes < 1 and win_support_cnt < 1:
            continue

        # Detect speech-trained Nano rightward melisma crush on opening word
        melisma_crushed = False
        if profile is not None and rln.words[0].start is not None and rln.words[0].end is not None:
            r0, r1 = float(rln.words[0].start), float(rln.words[0].end)
            n0, n1 = float(nln.words[0].start), float(nln.words[0].end)  # type: ignore[arg-type]
            if n0 > r0 + 0.15 and abs(n1 - r1) <= 0.25:
                cb = _ctc_first_char_peak(profile, rln.words[0].text, r0)
                cn = _ctc_first_char_peak(profile, rln.words[0].text, n0)
                if cb >= 0.45 and cb >= cn + 0.30:
                    melisma_crushed = True

        win_majority = (win_support_cnt >= 3 and win_support_cnt * 2 >= len(nln.words)) or (
            len(nln.words) <= 2 and win_support_cnt >= max(1, len(nln.words))
        )
        base_score = 0.28
        if asr_net_votes >= 2:
            base_score += 0.95 + 0.15 * min(4, asr_net_votes - 2)
        elif asr_net_votes == 1:
            base_score += 0.35
        elif asr_net_votes < 0:
            base_score = max(0.05, base_score + 0.25 * asr_net_votes)
        if win_majority:
            base_score += 0.72
        elif win_support_cnt >= 1 and len(nln.words) > 0:
            base_score += 0.22
        if melisma_crushed:
            continue
        base_score = round(max(0.04, min(2.20, base_score)), 4)

        raw_cand_ln = cold_lines[li].model_copy(deep=True)
        for rw_out, nw_in in zip(raw_cand_ln.words, nln.words, strict=True):
            rw_out.start = nw_in.start
            rw_out.end = nw_in.end
            rw_out.confidence = nw_in.confidence
            rw_out.provenance = "cohere_nano_phrase"
            rw_out.curve = None
            rw_out.onset_entropy = None
            rw_out.onset_prob_100ms = None
            rw_out.onset_margin = None

        # Build sustain-preserving Nano alternative (`cohere_nano_sustain`)
        sus_enriched, n_int_on, n_int_rel = enrich_nano_line_with_interior_holds(
            raw_cand_ln, profile, extend_interior_voiced_releases=True
        )
        sus_ln = cold_lines[li].model_copy(deep=True)
        for sw_out, sw_in in zip(sus_ln.words, sus_enriched.words, strict=True):
            sw_out.start = sw_in.start
            sw_out.end = sw_in.end
            sw_out.confidence = sw_in.confidence
            sw_out.provenance = "cohere_nano_sustain"
            sw_out.curve = None
            sw_out.onset_entropy = None
            sw_out.onset_prob_100ms = None
            sw_out.onset_margin = None
        next_bound = float("inf")
        if li + 1 < n_lines:
            nb_cands = [
                float(x.start)
                for x in (cohere_nano_lines[li + 1], rln if False else ref_lines[li + 1])
                if x.start is not None
            ]
            if nb_cands:
                next_bound = max(nb_cands)

        # Extend truncated line-final Nano vowel hold along unbroken SwiftF0 voicing
        rel_extended = False
        if profile is not None:
            rc_list, _ = propose_sustained_vowel_release_candidates(
                [sus_ln],
                ["cohere_nano"],
                profile,
                clean_chunks,
                include_unswitched_lines=True,
            )
            if rc_list:
                ext_ln = apply_sustained_vowel_releases([sus_ln], rc_list)[0]
                if ext_ln.end is not None and float(ext_ln.end) <= next_bound - 0.02 + 1e-6:
                    sus_ln = ext_ln
                    rel_extended = True
            # Also check voiced hold up to base parent's end if base ended later across voiced frames
            r_end = float(rln.words[-1].end) if rln.words[-1].end is not None else 0.0
            s_end = float(sus_ln.words[-1].end) if sus_ln.words[-1].end is not None else 0.0
            if (
                r_end >= s_end + 0.15
                and r_end <= next_bound - 0.02 + 1e-6
                and r_end - float(sus_ln.words[-1].start or 0.0) <= 5.0
            ):
                fa = profile.frame_at(s_end)
                fb = min(profile.num_frames, profile.frame_at(r_end))
                if fb > fa and (
                    sum(1 for i in range(fa, fb) if profile.f0_voiced[i]) / (fb - fa) >= 0.70
                ):
                    sus_ln.words[-1].end = round(r_end, 3)
                    sus_ln.words[-1].curve = None
                    rel_extended = True

        for w in sus_ln.words:
            w.provenance = "cohere_nano_sustain"
            w.curve = None

        base_existing = (
            [cold_lines[li], anchored_lines[li]] if has_machine_anchors else [cold_lines[li]]
        )
        line_cands: list[LineCandidate] = []
        sustain_differs = _line_is_valid_monotonic(sus_ln) and not _lines_nearly_identical(
            sus_ln, raw_cand_ln
        )

        # Discount raw Nano score slightly when sustain alternative rescued a truncated voiced hold
        raw_score = (
            round(max(0.04, base_score * 0.72), 4)
            if (sustain_differs and (n_int_on > 0 or n_int_rel > 0 or rel_extended))
            else base_score
        )
        if not any(_lines_nearly_identical(raw_cand_ln, ex) for ex in base_existing):
            line_cands.append(
                LineCandidate(
                    source="cohere_nano_phrase",
                    base_origin="cohere_nano",
                    line=raw_cand_ln,
                    generator_score=raw_score,
                )
            )
        if sustain_differs and not any(
            _lines_nearly_identical(sus_ln, ex)
            for ex in [*base_existing, *(c.line for c in line_cands)]
        ):
            sus_bonus = 0.12 if (n_int_on > 0 or n_int_rel > 0 or rel_extended) else 0.0
            line_cands.append(
                LineCandidate(
                    source="cohere_nano_sustain",
                    base_origin="cohere_nano",
                    line=sus_ln,
                    generator_score=round(min(2.30, base_score + sus_bonus), 4),
                )
            )
        if line_cands:
            out[li] = line_cands
    return out


def generate_song_line_candidates(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    profile: TrackAcousticProfile | None,
    *,
    backing_profile: TrackAcousticProfile | None = None,
    enable_41a_repetition: bool = True,
    enable_41b_detached: bool = True,
    enable_41c_changepoint: bool = True,
    enable_41d_joint_boundary: bool = True,
    enable_51a_musical_structure: bool = False,
    enable_51b_coarse_phrase: bool = False,
    enable_53_repetition_consensus: bool = False,
    enable_55_ctc_word_boundary: bool = False,
    enable_60a_cohere_nano: bool = False,
    cohere_nano_lines: list[Line] | None = None,
    cohere_window_results: list[dict[str, object]] | None = None,
    cohere_asr_chunks: list[dict[str, object]] | None = None,
    cohere_require_corroboration: bool = True,
    has_machine_anchors: bool = True,
) -> list[list[LineCandidate]]:
    """Build the `$K_i$-candidate` list for every line `0..L-1` of a song.

    Indices `0` and `1` are ALWAYS the unmodified `cold` and `anchored` candidates, followed by
    deduplicated generated alternatives from enabled `4.1A-D` and `5.1A-B` stages.
    """
    L = len(cold_lines)
    assert len(anchored_lines) == L
    pools: list[list[LineCandidate]] = [
        [
            LineCandidate(
                source="cold", base_origin="cold", line=cold_lines[li].model_copy(deep=True)
            ),
            LineCandidate(
                source="anchored",
                base_origin="anchored",
                line=anchored_lines[li].model_copy(deep=True),
            ),
        ]
        for li in range(L)
    ]
    if profile is None or profile.num_frames < 10:
        return pools

    stage_maps: list[dict[int, list[LineCandidate]]] = []
    if enable_41a_repetition:
        stage_maps.append(
            generate_repetition_dtw_candidates(
                cold_lines, anchored_lines, profile, has_machine_anchors=has_machine_anchors
            )
        )
    if enable_53_repetition_consensus:
        from deepcuts.musical_structure import generate_repetition_consensus_candidates

        stage_maps.append(
            generate_repetition_consensus_candidates(  # type: ignore[arg-type]
                cold_lines, anchored_lines, profile, has_machine_anchors=has_machine_anchors
            )
        )
    if enable_51a_musical_structure:
        from deepcuts.musical_structure import generate_periodic_structure_candidates

        stage_maps.append(
            generate_periodic_structure_candidates(  # type: ignore[arg-type]
                cold_lines,
                anchored_lines,
                profile,
                backing_profile=backing_profile,
                has_machine_anchors=has_machine_anchors,
            )
        )
    if enable_41b_detached:
        stage_maps.append(
            generate_detached_island_candidates(
                cold_lines, anchored_lines, profile, has_machine_anchors=has_machine_anchors
            )
        )
    if enable_51b_coarse_phrase:
        from deepcuts.coarse_phrase import generate_independent_coarse_phrase_candidates

        stage_maps.append(
            generate_independent_coarse_phrase_candidates(  # type: ignore[arg-type]
                cold_lines,
                anchored_lines,
                profile,
                has_machine_anchors=has_machine_anchors,
            )
        )
    if enable_41c_changepoint:
        stage_maps.append(
            generate_voicing_changepoint_candidates(
                cold_lines, anchored_lines, profile, has_machine_anchors=has_machine_anchors
            )
        )
    if enable_41d_joint_boundary:
        stage_maps.append(
            generate_joint_boundary_candidates(
                cold_lines, anchored_lines, profile, has_machine_anchors=has_machine_anchors
            )
        )
    if enable_55_ctc_word_boundary:
        stage_maps.append(
            generate_ctc_word_boundary_candidates(
                cold_lines, anchored_lines, profile, has_machine_anchors=has_machine_anchors
            )
        )
    if enable_60a_cohere_nano and cohere_nano_lines is not None:
        stage_maps.append(
            generate_cohere_nano_phrase_candidates(
                cold_lines,
                anchored_lines,
                profile,
                cohere_nano_lines,
                has_machine_anchors=has_machine_anchors,
                cohere_window_results=cohere_window_results,
                cohere_asr_chunks=cohere_asr_chunks,
                require_corroboration=cohere_require_corroboration,
            )
        )

    for smap in stage_maps:
        for li, cands in smap.items():
            cur_pool = pools[li]
            for cand in cands:
                if not any(_lines_nearly_identical(cand.line, ex.line) for ex in cur_pool):
                    cur_pool.append(cand)
    return pools
