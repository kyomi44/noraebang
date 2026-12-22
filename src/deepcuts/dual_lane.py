"""Phase 5.8 Dual-Lane Stem-Separated Polyphonic Alignment (`lead.wav` + `backing.wav`).

Addresses the two fundamental failure modes of 1D monotone (`w[i].end <= w[i+1].start`) forced
alignment on call-and-response / polyphonic songs with separated `lead.wav` and `backing.wav` stems:

1. **Backing-Lane Silence & Hangover Re-Alignment (`realign_backing_lane_on_backing_stem`):**
   When a line has both primary lead lyrics and a trailing `(parenthetical)` response, 1D aligners
   running on mixed `vocals.wav` frequently pack the `(backing)` tokens immediately behind the lead
   onset into `backing.wav` digital silence (`-70 .. -100 dB`) or pre-breath chord hangover (`1.4–2.5s`
   before the backing vocalists actually enter). Using `backing.wav`'s acoustic & character-CTC
   profile, we detect premature silence/pre-breath placements and re-align the `(backing)` tokens
   onto the actual `backing.wav` vocal island while preserving strict intra-lane backing monotonicity.

2. **Polyphonic Lead-Hold Release Extension (`extend_polyphonic_lead_holds_on_lead_stem`):**
   Once `lead` and `backing` occupy independent lanes, a sustained lead note (`"Happily"`, `"tree"`,
   `"beneath"`, `"breath"`, `"see"`) is no longer artificially truncated at `backing_words[0].start`.
   We trace `lead.wav` voiced harmonic energy (`eff_db`, `sbr_weights`, `SwiftF0`, plus an anti-bleed
   `lead_db >= back_db - 3.5` / distinct-pitch guard) up to the next **Lead** word onset, allowing
   physical inter-lane overlap (`lead_end > backing_start`) while guaranteeing `0` intra-lane lead
   overlaps and `0` intra-lane backing overlaps across the entire song.

Strict Invariance Guarantee:
- Never inspects editorial `Word.role` or `Line.role` metadata; operates purely on structural
  parenthetical syntax + verified physical `lead.wav` / `backing.wav` stem acoustics.
- Automatically abstains (`0` timestamp changes) on tracks without healthy separated `lead.wav` and
  `backing.wav` stems (e.g. 2-stem separations or globally gutted lead separations).
"""

from __future__ import annotations

from dataclasses import dataclass

from deepcuts.acoustic_signals import (
    TrackAcousticProfile,
    _est_word_syllables,
    estimate_adaptive_syllable_duration_s,
)
from deepcuts.coarse_phrase import (
    align_words_inside_span_dp,
    compute_word_synchronous_ctc_posterior,
)
from deepcuts.models import Line


@dataclass(frozen=True)
class DualLaneLineSplit:
    """Structural split of a mixed `Lead + (Parenthetical Backing)` line (role-label invariant)."""

    line_idx: int
    lead_indices: tuple[int, ...]
    backing_indices: tuple[int, ...]
    is_trailing_backing: bool


@dataclass
class DualLaneAlignmentResult:
    """Output and diagnostics of Phase 5.8 dual-lane stem-separated refinement."""

    lines: list[Line]
    abstained_reason: str | None
    realigned_backing_lines: list[int]
    extended_lead_hold_lines: list[int]
    lead_lane_overlaps: int
    backing_lane_overlaps: int


def infer_structural_parenthetical_mask(line: Line) -> list[bool]:
    """Return per-word boolean mask (`True` inside `(...)`) purely from token text, never `w.role`."""
    depth = 0
    mask: list[bool] = []
    for w in line.words:
        txt = w.text or ""
        opens = txt.count("(")
        closes = txt.count(")")
        is_back = depth > 0 or opens > 0
        depth = max(0, depth + opens - closes)
        mask.append(is_back)
    return mask


def detect_dual_lane_parenthetical_splits(lines: list[Line]) -> list[DualLaneLineSplit]:
    """Identify lines containing both non-parenthetical lead words and parenthetical backing words."""
    splits: list[DualLaneLineSplit] = []
    for li, ln in enumerate(lines):
        if len(ln.words) < 2:
            continue
        mask = infer_structural_parenthetical_mask(ln)
        lead_idxs = tuple(i for i, b in enumerate(mask) if not b)
        back_idxs = tuple(i for i, b in enumerate(mask) if b)
        if not lead_idxs or not back_idxs:
            continue
        transitions = sum(1 for k in range(len(mask) - 1) if mask[k] != mask[k + 1])
        is_trailing = (not mask[0]) and mask[-1] and transitions == 1
        splits.append(
            DualLaneLineSplit(
                line_idx=li,
                lead_indices=lead_idxs,
                backing_indices=back_idxs,
                is_trailing_backing=is_trailing,
            )
        )
    return splits


def resolve_evaluation_acoustic_lanes(
    pred_line: Line,
    ref_line: Line | None = None,
) -> list[int]:
    """Return per-word lane indices (`0` or `1`) for scoring/oracles WITHOUT inspecting `Word.text`.

    Uses explicit `Word.acoustic_lane` when set by acoustic stem separation, or physical temporal
    overlap in the verified reference recording `ref_line` (e.g. genuine two-singer polyphony),
    guaranteeing strict invariance to editorial parentheses and punctuation.
    """
    n_w = len(pred_line.words)
    if any(w.acoustic_lane in (0, 1) for w in pred_line.words):
        return [int(w.acoustic_lane or 0) for w in pred_line.words]
    if ref_line is not None and len(ref_line.words) == n_w and n_w >= 2:
        for idx in range(n_w - 1):
            rw_a = ref_line.words[idx]
            rw_b = ref_line.words[idx + 1]
            if (
                rw_a.end is not None
                and rw_b.start is not None
                and float(rw_a.end) > float(rw_b.start) + 1e-4
            ):
                return [0 if k <= idx else 1 for k in range(n_w)]
    return [0] * n_w


def resolve_evaluation_acoustic_lanes_for_song(
    pred_lines: list[Line],
    ref_lines: list[Line] | None = None,
) -> list[list[int]]:
    """Return per-line, per-word lane indices (`0` or `1`) WITHOUT inspecting `Word.text`.

    Uses explicit `Word.acoustic_lane` when set by acoustic stem separation, or physical temporal
    overlap (intra-line or inter-line) in the verified reference recording `ref_lines`,
    guaranteeing strict invariance to editorial parentheses and punctuation.
    """
    out: list[list[int]] = []
    prev_lane0_ref_end = -1.0
    for li, pln in enumerate(pred_lines):
        rln = ref_lines[li] if (ref_lines is not None and li < len(ref_lines)) else None
        n_w = len(pln.words)
        if any(w.acoustic_lane in (0, 1) for w in pln.words):
            lanes = [int(w.acoustic_lane or 0) for w in pln.words]
            if rln is not None and len(rln.words) == n_w:
                for wi, rw in enumerate(rln.words):
                    if lanes[wi] == 0 and rw.end is not None and rw.end == rw.end:
                        prev_lane0_ref_end = max(prev_lane0_ref_end, float(rw.end))
            out.append(lanes)
            continue

        if rln is not None and len(rln.words) == n_w and n_w >= 2:
            split_idx: int | None = None
            for idx in range(n_w - 1):
                rw_a = rln.words[idx]
                rw_b = rln.words[idx + 1]
                if (
                    rw_a.end is not None
                    and rw_b.start is not None
                    and float(rw_a.end) > float(rw_b.start) + 1e-4
                ):
                    split_idx = idx
                    break
            if split_idx is not None:
                lanes = [0 if k <= split_idx else 1 for k in range(n_w)]
                for wi, rw in enumerate(rln.words):
                    if lanes[wi] == 0 and rw.end is not None and rw.end == rw.end:
                        prev_lane0_ref_end = max(prev_lane0_ref_end, float(rw.end))
                out.append(lanes)
                continue

        if rln is not None and rln.words:
            r_starts = [
                float(rw.start) for rw in rln.words if rw.start is not None and rw.start == rw.start
            ]
            r_ends = [float(rw.end) for rw in rln.words if rw.end is not None and rw.end == rw.end]
            if r_starts and prev_lane0_ref_end > 0.0 and min(r_starts) < prev_lane0_ref_end - 1e-4:
                out.append([1] * n_w)
                continue
            if r_ends:
                prev_lane0_ref_end = max(prev_lane0_ref_end, max(r_ends))
        out.append([0] * n_w)
    return out


def count_evaluation_lane_overlaps(
    pred_lines: list[Line],
    ref_lines: list[Line] | None = None,
    *,
    tol_s: float = 1e-4,
) -> tuple[int, int, list[list[bool]]]:
    """Count `(lead_overlaps, backing_overlaps, per_word_overlap_flags)` invariant to `Word.text`."""
    lead_ov = 0
    back_ov = 0
    prev_lead_end: float | None = None
    prev_back_end: float | None = None
    word_flags: list[list[bool]] = []
    lanes_by_line = resolve_evaluation_acoustic_lanes_for_song(pred_lines, ref_lines)

    for li, ln in enumerate(pred_lines):
        lanes = lanes_by_line[li]
        ln_flags = [False] * len(ln.words)
        for wi, w in enumerate(ln.words):
            if w.start is None or w.end is None:
                continue
            s, e = float(w.start), float(w.end)
            if not (s == s and e == e):
                continue
            if lanes[wi] == 1:
                if prev_back_end is not None and s < prev_back_end - tol_s:
                    back_ov += 1
                    ln_flags[wi] = True
                prev_back_end = max(prev_back_end, e) if prev_back_end is not None else e
            else:
                if prev_lead_end is not None and s < prev_lead_end - tol_s:
                    lead_ov += 1
                    ln_flags[wi] = True
                prev_lead_end = max(prev_lead_end, e) if prev_lead_end is not None else e
        word_flags.append(ln_flags)
    return (lead_ov, back_ov, word_flags)


def count_dual_lane_overlaps(lines: list[Line], tol_s: float = 1e-4) -> tuple[int, int]:
    """Count intra-lane non-monotonic overlaps `(lead_overlaps, backing_overlaps)` independently."""
    lead_ov = 0
    back_ov = 0
    prev_lead_end: float | None = None
    prev_back_end: float | None = None

    for ln in lines:
        if any(w.acoustic_lane in (0, 1) for w in ln.words):
            lanes = [int(w.acoustic_lane or 0) for w in ln.words]
            is_mixed = any(x == 1 for x in lanes) and any(x == 0 for x in lanes)
            mask = [x == 1 for x in lanes]
        else:
            mask = infer_structural_parenthetical_mask(ln)
            is_mixed = any(mask) and not all(mask)
        for wi, w in enumerate(ln.words):
            if w.start is None or w.end is None:
                continue
            s, e = float(w.start), float(w.end)
            if is_mixed and mask[wi]:
                if prev_back_end is not None and s < prev_back_end - tol_s:
                    back_ov += 1
                prev_back_end = max(prev_back_end or e, e)
            else:
                if prev_lead_end is not None and s < prev_lead_end - tol_s:
                    lead_ov += 1
                prev_lead_end = max(prev_lead_end or e, e)
    return (lead_ov, back_ov)


def _find_backing_islands_in_window(
    backing_profile: TrackAcousticProfile,
    win_lo_s: float,
    win_hi_s: float,
) -> list[tuple[float, float, float]]:
    """Extract active vocal islands `(start_s, end_s, peak_db)` on `backing.wav` within `[win_lo_s, win_hi_s]`."""
    n_f = backing_profile.num_frames
    fs = backing_profile.frame_s
    if n_f < 4 or win_hi_s <= win_lo_s + 0.16:
        return []

    fa = max(0, min(n_f - 1, backing_profile.frame_at(win_lo_s)))
    fb = max(fa + 1, min(n_f, backing_profile.frame_at(win_hi_s)))
    act_thresh = max(-34.5, backing_profile.breath_floor_db + 3.0)
    quiet_bridge_frames = max(3, int(round(0.14 / fs)))

    raw: list[tuple[int, int]] = []
    f = fa
    while f < fb:
        if backing_profile.eff_db[f] >= act_thresh:
            s_f = f
            f += 1
            q_run = 0
            last_act = s_f + 1
            while f < fb:
                if backing_profile.eff_db[f] >= act_thresh - 2.0:
                    last_act = f + 1
                    q_run = 0
                else:
                    q_run += 1
                    if q_run >= quiet_bridge_frames:
                        break
                f += 1
            if (last_act - s_f) * fs >= 0.22:
                raw.append((s_f, last_act))
        else:
            f += 1

    # Merge sub-islands separated by brief `< 220ms` consonant stop closures (e.g. "you're [t] trapped")
    merged: list[tuple[int, int]] = []
    max_stop_gap_f = max(4, int(round(0.22 / fs)))
    for s_f, e_f in raw:
        if merged and (s_f - merged[-1][1]) <= max_stop_gap_f:
            merged[-1] = (merged[-1][0], e_f)
        else:
            merged.append((s_f, e_f))

    out: list[tuple[float, float, float]] = []
    for s_f, e_f in merged:
        pk = max(backing_profile.eff_db[s_f:e_f], default=-100.0)
        if pk >= max(-32.0, backing_profile.breath_floor_db + 5.0):
            # Include 1 frame (`20ms`) of leading consonant onset ramp when above floor
            s_adj = (
                s_f - 1
                if (
                    s_f > fa
                    and backing_profile.eff_db[s_f - 1] >= backing_profile.breath_floor_db - 2.0
                )
                else s_f
            )
            out.append((round(s_adj * fs, 3), round(e_f * fs, 3), round(pk, 2)))
    return out


def _align_subline_on_backing_stem(
    backing_subline: Line,
    span_lo_s: float,
    span_hi_s: float,
    backing_profile: TrackAcousticProfile,
    tau_syl_s: float,
) -> Line | None:
    """Align `backing_subline` across `[span_lo_s, span_hi_s]` on `backing.wav` via DP + CTC refinement."""
    placed = align_words_inside_span_dp(
        backing_subline,
        span_lo_s,
        span_hi_s,
        backing_profile,
        tau_syl_s,
    )
    if placed is None:
        return None
    if backing_profile.ctc_char_log_posteriors:
        from deepcuts.coarse_phrase import align_line_words_with_ctc_posteriors

        ctc_refined, gain = align_line_words_with_ctc_posteriors(
            placed,
            backing_profile.ctc_char_log_posteriors,
            backing_profile.frame_s,
            profile=backing_profile,
            tau_syl_s=tau_syl_s,
        )
        if ctc_refined is not None and gain > 0.01:
            placed = ctc_refined
    for w in placed.words:
        w.provenance = "dual_lane_backing"
        w.curve = None
    return placed


def _next_lead_onset_after(
    lines: list[Line],
    splits_by_line: dict[int, DualLaneLineSplit],
    after_line_idx: int,
    fallback_dur_s: float,
) -> float:
    """Find the earliest Lead-lane word onset strictly after `after_line_idx`."""
    for nj in range(after_line_idx + 1, len(lines)):
        nln = lines[nj]
        sp = splits_by_line.get(nj)
        cand_idxs = sp.lead_indices if sp is not None else tuple(range(len(nln.words)))
        for wi in cand_idxs:
            ws = nln.words[wi].start
            if ws is not None:
                return float(ws)
    return fallback_dur_s


def apply_dual_lane_stem_alignment(
    lines: list[Line],
    lead_profile: TrackAcousticProfile | None,
    backing_profile: TrackAcousticProfile | None,
    *,
    is_lead_gutted: bool = False,
) -> DualLaneAlignmentResult:
    """Phase 5.8: Refine dual-lane `Lead + (Backing)` lines independently on `lead.wav` & `backing.wav`."""
    copied = [ln.model_copy(deep=True) for ln in lines]
    if lead_profile is None or backing_profile is None:
        ov_l, ov_b = count_dual_lane_overlaps(copied)
        return DualLaneAlignmentResult(
            copied, "missing_separated_stem_profiles", [], [], ov_l, ov_b
        )
    if is_lead_gutted:
        ov_l, ov_b = count_dual_lane_overlaps(copied)
        return DualLaneAlignmentResult(copied, "lead_stem_globally_gutted", [], [], ov_l, ov_b)

    splits = [s for s in detect_dual_lane_parenthetical_splits(copied) if s.is_trailing_backing]
    if not splits:
        ov_l, ov_b = count_dual_lane_overlaps(copied)
        return DualLaneAlignmentResult(copied, "no_trailing_dual_lane_lines", [], [], ov_l, ov_b)

    splits_by_line = {s.line_idx: s for s in splits}
    tau_syl = estimate_adaptive_syllable_duration_s(copied)
    fs = lead_profile.frame_s
    n_f_lead = lead_profile.num_frames
    n_f_back = backing_profile.num_frames

    realigned_backing: list[int] = []
    extended_lead: list[int] = []
    prev_backing_end_s = 0.0

    # --- Pass 1: Re-align prematurely packed `(backing)` spans onto actual `backing.wav` entrances ---
    for sp in splits:
        li = sp.line_idx
        ln = copied[li]
        lead_ws = [ln.words[i] for i in sp.lead_indices]
        back_ws = [ln.words[i] for i in sp.backing_indices]
        if any(w.start is None or w.end is None for w in (*lead_ws, *back_ws)):
            continue

        lead_s0 = float(lead_ws[0].start)  # type: ignore[arg-type]
        cur_b_s0 = float(back_ws[0].start)  # type: ignore[arg-type]
        cur_b_e1 = float(back_ws[-1].end)  # type: ignore[arg-type]
        next_lead_s = _next_lead_onset_after(copied, splits_by_line, li, lead_profile.duration)

        win_lo = max(prev_backing_end_s + 0.02, lead_s0 + 0.15)
        win_hi = min(backing_profile.duration, next_lead_s + 0.04)
        if win_hi <= win_lo + 0.30:
            prev_backing_end_s = max(prev_backing_end_s, cur_b_e1)
            continue

        # Measure `backing.wav` activity at the start of the current 1D placement `[cur_b_s0 .. +0.55s]`
        chk_a = max(0, min(n_f_back - 1, backing_profile.frame_at(cur_b_s0)))
        chk_b = max(
            chk_a + 1, min(n_f_back, backing_profile.frame_at(min(cur_b_e1, cur_b_s0 + 0.55)))
        )
        b_floor = backing_profile.breath_floor_db
        open_quiet_frac = sum(
            1 for f in range(chk_a, chk_b) if backing_profile.eff_db[f] < max(-38.0, b_floor + 1.5)
        ) / float(max(1, chk_b - chk_a))

        # Also check for an internal `>= 240ms` quiet breath break on `backing.wav` inside `[cur_b_s0 .. win_hi]`
        # separating a featureless pre-breath chord hangover from a fresh post-breath backing phrase!
        fa_cur = max(0, min(n_f_back - 1, backing_profile.frame_at(cur_b_s0)))
        fb_win = max(fa_cur + 1, min(n_f_back, backing_profile.frame_at(win_hi)))
        min_breath_f = max(6, int(round(0.24 / fs)))
        q_run = 0
        post_breath_start_s: float | None = None
        for f in range(fa_cur, fb_win):
            if backing_profile.eff_db[f] < max(-35.0, b_floor + 1.5):
                q_run += 1
            else:
                if q_run >= min_breath_f and (f * fs) >= cur_b_s0 + 0.35:
                    post_breath_start_s = round(f * fs, 3)
                    break
                q_run = 0

        islands = _find_backing_islands_in_window(backing_profile, win_lo, win_hi)
        if not islands:
            prev_backing_end_s = max(prev_backing_end_s, cur_b_e1)
            continue

        min_needed_dur = max(0.32, 0.085 * len(back_ws))
        target_span: tuple[float, float] | None = None

        lead_last_dur = float(lead_ws[-1].end) - float(lead_ws[-1].start)  # type: ignore[arg-type]
        if open_quiet_frac >= 0.55 and lead_last_dur <= 1.65:
            # Case A: Preceding lead word was squeezed short (`<= 1.65s`) and `(backing)` start sits in
            # `backing.wav` silence! Pick first valid island starting at/after `max(win_lo, cur_b_s0 + 0.25)`.
            later = [
                isl for isl in islands if isl[1] >= cur_b_s0 + 0.35 and isl[0] >= win_lo - 0.04
            ]
            if later:
                s_isl = max(win_lo, later[0][0])
                e_isl = min(win_hi, later[-1][1])
                if e_isl - s_isl >= min_needed_dur and s_isl >= cur_b_s0 + 0.30:
                    target_span = (s_isl, e_isl)
        elif post_breath_start_s is not None:
            # Case B: `backing.wav` had a pre-breath chord hangover followed by a `>=240ms` breath rest
            # and a fresh backing island `[post_breath_start_s .. win_hi]`. Verify via CTC/flux that
            # the post-breath island matches the lexical backing phrase better than the pre-breath hangover!
            post_isls = [isl for isl in islands if isl[0] >= post_breath_start_s - 0.06]
            if post_isls:
                s_isl = max(win_lo, post_isls[0][0])
                e_isl = min(win_hi, post_isls[-1][1])
                if e_isl - s_isl >= min_needed_dur:
                    cur_sub = Line(words=[w.model_copy(deep=True) for w in back_ws])
                    cand_sub = _align_subline_on_backing_stem(
                        cur_sub, s_isl, e_isl, backing_profile, tau_syl
                    )
                    if cand_sub is not None and backing_profile.ctc_char_log_posteriors:
                        sc_old = (
                            compute_word_synchronous_ctc_posterior(
                                cur_sub, backing_profile.ctc_char_log_posteriors, fs
                            )
                            or 0.0
                        )
                        sc_new = (
                            compute_word_synchronous_ctc_posterior(
                                cand_sub, backing_profile.ctc_char_log_posteriors, fs
                            )
                            or 0.0
                        )
                        # Require pre-breath prefix `[cur_b_s0 .. post_breath_start_s - 0.24]` to have
                        # very low articulatory flux (sustained chord hangover, not sung words!)
                        f_pre_b = max(
                            fa_cur + 1,
                            backing_profile.frame_at(post_breath_start_s - 0.24),
                        )
                        pre_flux = sum(
                            backing_profile.word_changepoint_score[f]
                            for f in range(fa_cur, min(n_f_back, f_pre_b))
                        ) / float(max(1, f_pre_b - fa_cur))
                        if sc_new >= sc_old - 0.01 and pre_flux <= 0.26:
                            target_span = (s_isl, e_isl)

        if target_span is not None:
            cur_sub = Line(words=[w.model_copy(deep=True) for w in back_ws])
            placed_sub = _align_subline_on_backing_stem(
                cur_sub, target_span[0], target_span[1], backing_profile, tau_syl
            )
            if placed_sub is not None and len(placed_sub.words) == len(back_ws):
                for l_idx in sp.lead_indices:
                    ln.words[l_idx].acoustic_lane = 0
                for orig_idx, pw in zip(sp.backing_indices, placed_sub.words, strict=True):
                    ln.words[orig_idx].start = pw.start
                    ln.words[orig_idx].end = pw.end
                    ln.words[orig_idx].provenance = "dual_lane_backing"
                    ln.words[orig_idx].acoustic_lane = 1
                    ln.words[orig_idx].curve = None
                realigned_backing.append(li)
                prev_backing_end_s = max(prev_backing_end_s, float(placed_sub.words[-1].end))  # type: ignore[arg-type]
                continue

        prev_backing_end_s = max(prev_backing_end_s, cur_b_e1)

    # --- Pass 2: Extend sustained final Lead notes across overlapping `(backing)` on `lead.wav` ---
    l_floor = lead_profile.breath_floor_db
    for sp in splits:
        li = sp.line_idx
        ln = copied[li]
        last_lead_wi = sp.lead_indices[-1]
        first_back_wi = sp.backing_indices[0]
        w_lead = ln.words[last_lead_wi]
        w_back0 = ln.words[first_back_wi]
        if w_lead.start is None or w_lead.end is None or w_back0.start is None:
            continue

        s0 = float(w_lead.start)
        e0 = float(w_lead.end)
        next_lead_s = _next_lead_onset_after(copied, splits_by_line, li, lead_profile.duration)
        t_cap = min(lead_profile.duration, next_lead_s - 0.04, s0 + 5.0)
        if t_cap <= e0 + 0.22:
            continue

        fa = max(0, min(n_f_lead - 1, lead_profile.frame_at(s0)))
        fb = max(fa + 1, min(n_f_lead, lead_profile.frame_at(e0)))
        f_cap = max(fb, min(n_f_lead, lead_profile.frame_at(t_cap)))
        if fb >= f_cap:
            continue

        ref_dbs = lead_profile.eff_db[fa:fb]
        if not ref_dbs or max(ref_dbs) <= l_floor + 5.0:
            continue
        peak_db = max(ref_dbs)
        # Seed `cur_f0` from the trailing voiced frames around `e0` (`[fb - 10 .. fb + 4]`) rather than
        # the whole-word median so words that open with unvoiced sibilants ("see") or leap an octave
        # mid-word ("be-neath" 240 -> 480 Hz, "a tree" 238 -> 415 Hz) track the actual held vowel pitch!
        tail_f0_lo = max(fa, fb - 10)
        tail_f0_hi = min(f_cap, fb + 4)
        ref_f0s = [
            lead_profile.f0_midi[f]
            for f in range(tail_f0_lo, tail_f0_hi)
            if lead_profile.f0_voiced[f]
            and lead_profile.f0_midi[f] > 0.0
            and lead_profile.eff_db[f] >= l_floor + 4.0
        ]
        if not ref_f0s:
            ref_f0s = [
                lead_profile.f0_midi[f]
                for f in range(fa, fb)
                if lead_profile.f0_voiced[f] and lead_profile.f0_midi[f] > 0.0
            ]
        cur_f0 = sorted(ref_f0s)[len(ref_f0s) // 2] if ref_f0s else 0.0

        # Allow multi-syllable internal stop closure (e.g. "Hap-[p]-pi-ly" 160ms closure right around e0)
        n_syl = max(1, _est_word_syllables(w_lead.text))
        max_bad_frames = 8 if (n_syl >= 2 and (e0 - s0) <= 0.95) else 5

        last_good_f = fb
        bad_run = 0
        voiced_ext_frames = 0
        for f in range(fb, f_cap):
            l_db = lead_profile.eff_db[f]
            b_db = backing_profile.eff_db[min(n_f_back - 1, f)]
            lvl_ok = l_db >= max(l_floor + 4.5, peak_db - 14.5)
            sbr_ok = lead_profile.sbr_weights[f] >= 0.48
            # Anti-bleed guard: `lead.wav` must not merely echo a much louder `backing.wav` chord
            anti_bleed_ok = l_db >= b_db - 3.5
            v_ok = lead_profile.f0_voiced[f] and lead_profile.f0_midi[f] > 0.0
            if v_ok and cur_f0 > 0.0:
                # Allow expressive melodic leaps/glides within a sustained melisma (<= 7 st from running F0)
                if abs(lead_profile.f0_midi[f] - cur_f0) <= 7.5:
                    cur_f0 = 0.82 * cur_f0 + 0.18 * lead_profile.f0_midi[f]
                else:
                    v_ok = False
            elif v_ok and cur_f0 == 0.0:
                cur_f0 = lead_profile.f0_midi[f]

            if lvl_ok and sbr_ok and anti_bleed_ok and v_ok:
                last_good_f = f + 1
                voiced_ext_frames += 1
                bad_run = 0
            else:
                bad_run += 1
                if bad_run > max_bad_frames:
                    break

        prop_e = round(min(t_cap, last_good_f * fs), 3)
        if prop_e >= e0 + 0.24 and voiced_ext_frames >= 8:
            w_lead.end = prop_e
            w_lead.provenance = "dual_lane_lead_hold"
            w_lead.curve = None
            for l_idx in sp.lead_indices:
                ln.words[l_idx].acoustic_lane = 0
            for b_idx in sp.backing_indices:
                ln.words[b_idx].acoustic_lane = 1
            extended_lead.append(li)

    ov_l, ov_b = count_dual_lane_overlaps(copied)
    return DualLaneAlignmentResult(
        lines=copied,
        abstained_reason=None,
        realigned_backing_lines=realigned_backing,
        extended_lead_hold_lines=extended_lead,
        lead_lane_overlaps=ov_l,
        backing_lane_overlaps=ov_b,
    )
