"""Stage 2: Coarse structural alignment of known lyrics to vocal islands.

Decouples *where in the song each line is sung* from *exact word-level boundaries*:
  1. Optionally transcribe only the vocal islands with a fast ASR model (Whisper turbo / Qwen3-ASR).
     On a 9-minute song with 90 s of singing, ASR only runs on those 90 s.
  2. Align the known lyric words to the island transcript with fuzzy monotonic sequence alignment
     (semi-global Needleman-Wunsch), so repeated choruses stay in order, ad-libs/humming in the
     audio are skipped cheaply, and garbage LRC stamps (e.g. 0:00 for a 2:53 intro) can't mislead.
  3. Group contiguous lines into bounded `AlignmentChunk`s inside their true vocal islands so the
     fine aligner (Stage 3) never sees long instrumentals.

When ASR is unavailable or disabled, falls back to matching lines against vocal islands using an
outlier-robust LRC-to-island shift search (or proportional island mapping for unsynced lyrics).

All matching and chunking logic is pure Python and unit-tested without ML models.
"""

from __future__ import annotations

import difflib
import logging
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from deepcuts.models import Line
from deepcuts.stages.align.islands import Island
from deepcuts.stages.align.matching import is_nonlexical_word, normalize_melisma_word
from deepcuts.text import is_alignable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimedToken:
    """One word/token produced by coarse island ASR on the real song timeline."""

    text: str
    start: float
    end: float
    island_idx: int


@dataclass
class LineMatch:
    """Coarse placement of a single lyric line onto the song timeline."""

    line_idx: int
    start: float
    end: float
    island_indices: list[int] = field(default_factory=list)
    text_sim: float | None = None
    """0..1 phonetic/text agreement with coarse ASR, or None when matched without ASR."""
    matched_words: int = 0
    total_words: int = 0


@dataclass
class AlignmentChunk:
    """A contiguous group of lyric lines localized to a bounded singing region."""

    start: float
    end: float
    line_indices: list[int]
    island_indices: list[int] = field(default_factory=list)


def _norm(s: str) -> str:
    s2 = normalize_melisma_word(s)
    return "".join(ch for ch in s2.lower() if ch.isalnum())


def word_similarity(a: str, b: str) -> float:
    """0..1 similarity between two normalized words (fast exact path + SequenceMatcher)."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
        if len(shorter) >= 3:
            return max(0.65, len(shorter) / len(longer))
    return difflib.SequenceMatcher(None, na, nb).ratio()


def align_words_to_tokens(
    lyric_words: list[str],
    tokens: list[TimedToken],
    *,
    match_threshold: float = 0.55,
    skip_token_penalty: float = 0.08,
    skip_lyric_penalty: float = 0.35,
) -> list[tuple[int, float] | None]:
    """Semi-global monotonic DP aligning known lyric words to coarse ASR tokens.

    Skipping an ASR token (ad-lib, backing vocal, hallucination) is cheap; skipping a lyric word
    is moderately penalized; matching similar words earns positive score. Returns for each lyric
    word either `(token_idx, similarity)` or `None`.
    """
    m, n = len(lyric_words), len(tokens)
    if m == 0 or n == 0:
        return [None] * m

    # Pre-normalize tokens once.
    norm_l = [_norm(w) for w in lyric_words]
    norm_t = [_norm(t.text) for t in tokens]

    # dp[i][j] = best score aligning lyric_words[:i] with tokens[:j].
    # 0 = diag (match), 1 = up (skip lyric), 2 = left (skip token).
    neg_inf = -1e9
    dp = [[neg_inf] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]

    for j in range(n + 1):
        dp[0][j] = 0.0  # free leading tokens (e.g. intro humming / vocalizations)
        bt[0][j] = 2
    for i in range(1, m + 1):
        dp[i][0] = -i * skip_lyric_penalty
        bt[i][0] = 1

    for i in range(1, m + 1):
        wl = norm_l[i - 1]
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        for j in range(1, n + 1):
            wt = norm_t[j - 1]
            if wl == wt and wl:
                sim = 1.0
            elif wl and wt:
                sim = word_similarity(wl, wt)
            else:
                sim = 0.0

            # Diagonal: reward strong matches, penalize poor substitutions.
            pair_score = (1.0 + sim) if sim >= match_threshold else (sim - 0.6)
            best = prev_dp[j - 1] + pair_score
            move = 0

            # Up: skip lyric word (ASR missed or garbled it).
            up = prev_dp[j] - skip_lyric_penalty
            if up > best:
                best = up
                move = 1

            # Left: skip ASR token (ad-lib, echo, extra vocalization).
            left = row_dp[j - 1] - skip_token_penalty
            if left > best:
                best = left
                move = 2

            row_dp[j] = best
            row_bt[j] = move

    # Free trailing tokens: pick best j in the last row.
    best_j = max(range(n + 1), key=lambda j: dp[m][j])
    out: list[tuple[int, float] | None] = [None] * m
    i, j = m, best_j
    while i > 0:
        move = bt[i][j]
        if move == 0 and j > 0:
            sim = word_similarity(norm_l[i - 1], norm_t[j - 1])
            if sim >= match_threshold:
                out[i - 1] = (j - 1, sim)
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return out


def _densest_token_cluster(
    toks: list[tuple[TimedToken, float]], max_gap: float = 6.0
) -> list[tuple[TimedToken, float]]:
    """Keep the cluster with the most matched tokens so one stray chorus hit can't stretch a line."""
    if len(toks) <= 1:
        return toks
    clusters: list[list[tuple[TimedToken, float]]] = [[toks[0]]]
    for item in toks[1:]:
        prev_tok = clusters[-1][-1][0]
        if item[0].start - prev_tok.end > max_gap:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    return max(
        clusters, key=lambda c: (len(c), sum(s for _, s in c), -(c[-1][0].end - c[0][0].start))
    )


def estimate_lrc_island_offset(
    anchors: list[float],
    islands: list[Island],
    *,
    max_shift: float = 15.0,
    step: float = 0.10,
    onset_pad: float = 0.22,
) -> float:
    """Find the shift that best aligns LRC anchors with vocal islands and their true onsets.

    Accounts for `island_pad` (`~0.22s` pre-onset island padding) and applies an explicit
    zero-offset confidence gate: `shift = 0.0` is retained unless `|best_shift| >= 0.55s` AND
    independent multi-island / multi-anchor evidence (either `>= 15%` / `>= 2` anchors rescued out
    of silence into active islands, or `>= 3` distinct vocal islands showing `>= 0.50s` opener
    entrance error reduction) justifies shifting the entire track globally.
    """
    if not anchors or not islands:
        return 0.0
    is_opener = [
        (idx == 0 and a > 0.25) or (idx > 0 and (a - anchors[idx - 1]) >= 3.5)
        for idx, a in enumerate(anchors)
    ]

    def _eval_shift(shift: float) -> tuple[float, int, dict[int, float]]:
        hits = 0.0
        in_count = 0
        first_in_isl: dict[int, float] = {}
        opener_err_by_isl: dict[int, float] = {}
        for idx, a in enumerate(anchors):
            t = a + shift
            for isl_i, isl in enumerate(islands):
                if isl.start - 0.35 <= t <= isl.end:
                    if t >= isl.start - 0.15:
                        in_count += 1
                    base = 0.65 + 0.35 * ((t - (isl.start - 0.35)) / 0.35) if t < isl.start else 1.0
                    att_t = min(isl.end, isl.start + onset_pad)
                    w_on = 0.45 if is_opener[idx] else 0.06
                    onset_bonus = w_on * max(0.0, 1.0 - abs(t - att_t) / 0.75)
                    hits += base + onset_bonus
                    if isl_i not in first_in_isl or t < first_in_isl[isl_i]:
                        first_in_isl[isl_i] = t
                    if is_opener[idx]:
                        err = abs(t - att_t)
                        if isl_i not in opener_err_by_isl or err < opener_err_by_isl[isl_i]:
                            opener_err_by_isl[isl_i] = err
                    break
        orphan_pen = 0.0
        for isl_i, first_t in first_in_isl.items():
            lag = first_t - islands[isl_i].start
            if lag > 1.5:
                orphan_pen += min(0.45, 0.15 * (lag - 1.0))
        shift_pen = 0.035 * min(abs(shift), 10.0) + abs(shift) * 1e-4
        return hits - orphan_pen - shift_pen, in_count, opener_err_by_isl

    zero_score, zero_in, _ = _eval_shift(0.0)
    best_shift = 0.0
    best_score = zero_score
    best_in = zero_in
    best_openers: dict[int, float] = {}

    n_steps = int(round(2 * max_shift / step))
    for k in range(n_steps + 1):
        shift = round(-max_shift + k * step, 4)
        sc, s_in, s_op = _eval_shift(shift)
        if sc > best_score:
            best_score, best_shift, best_in, best_openers = sc, shift, s_in, s_op

    if abs(best_shift) < 0.55:
        return 0.0

    valid_anchors = [a for idx, a in enumerate(anchors) if not (idx == 0 and a <= 0.25)]
    rescued = best_in - zero_in
    min_rescued = max(2, int(0.15 * max(1, len(valid_anchors))))

    improved_islands = 0
    for isl_i, b_err in best_openers.items():
        if b_err <= 0.65:
            att_t = min(islands[isl_i].end, islands[isl_i].start + onset_pad)
            z_dists = [abs(a - att_t) for idx, a in enumerate(anchors) if is_opener[idx]]
            z_err = min(z_dists) if z_dists else 999.0
            if z_err - b_err >= 0.50:
                improved_islands += 1

    has_multi_evidence = (rescued >= min_rescued) or (
        improved_islands >= 3 and (best_score - zero_score) >= 1.15
    )
    if not has_multi_evidence:
        return 0.0
    return round(best_shift, 3)


def anchors_for_island_offset(lines: list[Line]) -> list[float]:
    """Return line anchors for global VAD-island offset estimation.

    Speech-trained neural VAD (`silero_vad`) routinely misses pure non-lexical singing melismas
    (`"Ooh, ooh"`, `"Ah, ooh"`, `"Mmm"`). When `>= 3` anchored lines contain lexical words,
    estimate the global LRC offset from lexical anchors only so wordless ad-libs never shift
    the entire track's sung lyrics off their verified islands.
    """
    lex_anchors = [
        float(ln.anchor)
        for ln in lines
        if ln.anchor is not None
        and ln.words
        and not all(is_nonlexical_word(w.text) for w in ln.words)
    ]
    if len(lex_anchors) >= 3:
        return lex_anchors
    return [float(ln.anchor) for ln in lines if ln.anchor is not None]


def match_lines_to_islands(
    lines: list[Line],
    islands: list[Island],
    tokens: list[TimedToken] | None = None,
    *,
    duration: float | None = None,
    pad_before: float = 0.5,
    pad_after: float = 0.8,
    lock_offset: bool = False,
) -> tuple[list[LineMatch], float | None]:
    """Match each lyric line to its true singing region using coarse ASR tokens and/or islands.

    Returns `(line_matches, estimated_lrc_offset)`.
    """
    if not lines:
        return [], None
    if duration is None:
        duration = max((isl.end for isl in islands), default=0.0)

    if tokens:
        return _match_with_asr(
            lines,
            islands,
            tokens,
            duration=duration,
            pad_before=pad_before,
            pad_after=pad_after,
            lock_offset=lock_offset,
        )
    return _match_without_asr(
        lines,
        islands,
        duration=duration,
        pad_before=pad_before,
        pad_after=pad_after,
        lock_offset=lock_offset,
    )


def _match_with_asr(
    lines: list[Line],
    islands: list[Island],
    tokens: list[TimedToken],
    *,
    duration: float,
    pad_before: float,
    pad_after: float,
    lock_offset: bool = False,
) -> tuple[list[LineMatch], float | None]:
    flat_words: list[str] = []
    word_line_idx: list[int] = []
    line_word_counts: list[int] = []
    for li, line in enumerate(lines):
        alignable = [w.text for w in line.words if is_alignable(w.text)]
        line_word_counts.append(len(alignable))
        for text in alignable:
            flat_words.append(text)
            word_line_idx.append(li)

    alignment = align_words_to_tokens(flat_words, tokens)

    per_line: list[list[tuple[TimedToken, float]]] = [[] for _ in lines]
    for li, hit in zip(word_line_idx, alignment, strict=True):
        if hit is not None:
            tok_idx, sim = hit
            per_line[li].append((tokens[tok_idx], sim))

    # Build initial matches for lines that matched ASR tokens.
    matches: list[LineMatch | None] = [None] * len(lines)
    anchor_deltas: list[float] = []
    for li, hits in enumerate(per_line):
        total = line_word_counts[li]
        if not hits:
            continue
        cluster = _densest_token_cluster(hits)
        s = max(0.0, cluster[0][0].start - pad_before)
        e = min(duration, cluster[-1][0].end + pad_after)
        isl_ids = sorted({tok.island_idx for tok, _ in cluster})
        sim_score = sum(sim for _, sim in cluster) / max(1, total)
        matches[li] = LineMatch(
            line_idx=li,
            start=round(s, 3),
            end=round(e, 3),
            island_indices=isl_ids,
            text_sim=round(min(1.0, sim_score), 3),
            matched_words=len(cluster),
            total_words=total,
        )
        if lines[li].anchor is not None and sim_score >= 0.4:
            anchor_deltas.append(cluster[0][0].start - lines[li].anchor)  # type: ignore[operator]

    if lock_offset and all(line.anchor is not None for line in lines):
        lrc_offset = 0.0
    else:
        anchored_line_cnt = sum(1 for ln in lines if ln.anchor is not None)
        min_asr_agree = min(3, max(1, anchored_line_cnt))
        if len(anchor_deltas) >= min_asr_agree:
            raw_med = float(statistics.median(anchor_deltas))
            agree = sum(1 for d in anchor_deltas if abs(d - raw_med) <= 0.75)
            lrc_offset = (
                round(raw_med, 3) if (abs(raw_med) >= 0.55 and agree >= min_asr_agree) else 0.0
            )
        else:
            lrc_offset = None
        if lrc_offset is None and islands and all(line.anchor is not None for line in lines):
            lrc_offset = round(
                estimate_lrc_island_offset(anchors_for_island_offset(lines), islands),
                3,
            )

    # Guard against chorus-repeat steals: when >=4 lines confirm a tight, consistent LRC offset,
    # drop weak partial ASR matches (<=2 words, sim < 0.55) that jumped >2.0s off their anchor.
    consistent_lrc = (
        lrc_offset is not None
        and len(anchor_deltas) >= 4
        and sum(1 for d in anchor_deltas if abs(d - lrc_offset) <= 1.0)
        >= max(4, len(anchor_deltas) // 2)
    )
    if consistent_lrc and lrc_offset is not None:
        for li, m in enumerate(matches):
            if m is None or lines[li].anchor is None:
                continue
            if (m.text_sim or 0.0) >= 0.55 or m.matched_words >= 3:
                continue
            est = float(lines[li].anchor) + lrc_offset
            if abs((m.start + pad_before) - est) > 2.0:
                matches[li] = None

    # Prune isolated 1-word partial ASR jumps (e.g. a stray function word matching 16s ahead on a
    # later stanza when ASR missed an entire verse) so unmatched-stanza subdivision can cover the gap.
    for li, m in enumerate(matches):
        if m is None or m.matched_words != 1 or m.total_words < 4 or (m.text_sim or 0.0) >= 0.30:
            continue
        prev_m = next((x for x in reversed(matches[:li]) if x is not None), None)
        has_unmatched_neighbor = (li > 0 and matches[li - 1] is None) or (
            li + 1 < len(matches) and matches[li + 1] is None
        )
        gap_before = (m.start - prev_m.end) if prev_m is not None else 0.0
        if has_unmatched_neighbor and gap_before >= 4.0:
            matches[li] = None

    # Fill any unmatched lines monotonically between their matched neighbours.
    resolved: list[LineMatch | None] = list(matches)
    li = 0
    while li < len(matches):
        if resolved[li] is not None:
            li += 1
            continue
        run_end = li
        while run_end + 1 < len(matches) and resolved[run_end + 1] is None:
            run_end += 1

        prev_m = next((x for x in reversed(matches[:li]) if x is not None), None)
        next_m = next((x for x in matches[run_end + 1 :] if x is not None), None)
        lo_raw = prev_m.end if prev_m is not None else (islands[0].start if islands else 0.0)
        hi_raw = next_m.start if next_m is not None else (islands[-1].end if islands else duration)
        if hi_raw <= lo_raw:
            lo_raw = max(0.0, lo_raw - 0.5)
            hi_raw = min(duration, lo_raw + 4.0)

        overlapping_all = [
            idx for idx, isl in enumerate(islands) if isl.end > lo_raw and isl.start < hi_raw
        ]
        span_lo = max(lo_raw, islands[overlapping_all[0]].start) if overlapping_all else lo_raw
        span_hi = min(hi_raw, islands[overlapping_all[-1]].end) if overlapping_all else hi_raw
        if span_hi <= span_lo:
            span_lo, span_hi = lo_raw, max(hi_raw, lo_raw + 0.5)

        run_indices = list(range(li, run_end + 1))
        has_anchored_sub = lrc_offset is not None and any(
            lines[k].anchor is not None for k in run_indices
        )
        if len(run_indices) == 1 or has_anchored_sub:
            for k in run_indices:
                lo, hi = span_lo, span_hi
                if lines[k].anchor is not None and lrc_offset is not None:
                    est = float(lines[k].anchor) + lrc_offset
                    if lo - 1.0 <= est <= hi + 1.0:
                        s = max(lo, est - pad_before)
                        e = min(hi, est + 6.0)
                        if e > s + 0.2:
                            lo, hi = s, e
                ov_k = [idx for idx, isl in enumerate(islands) if isl.end > lo and isl.start < hi]
                resolved[k] = LineMatch(
                    line_idx=k,
                    start=round(lo, 3),
                    end=round(max(hi, lo + 0.5), 3),
                    island_indices=ov_k,
                    text_sim=0.0,
                    matched_words=0,
                    total_words=line_word_counts[k],
                )
        else:
            # Subdivide multi-line unmatched stanza proportionally across active island segments
            active_segs: list[tuple[float, float, int]] = []
            for idx in overlapping_all:
                s_seg = max(span_lo, islands[idx].start)
                e_seg = min(span_hi, islands[idx].end)
                if e_seg > s_seg:
                    active_segs.append((s_seg, e_seg, idx))
            if not active_segs:
                active_segs = [(span_lo, max(span_hi, span_lo + 0.5), -1)]
            tot_act = sum(e - s for s, e, _ in active_segs)
            cum_segs: list[tuple[float, float, float, int]] = []
            acc_t = 0.0
            for s_seg, e_seg, idx in active_segs:
                d_seg = e_seg - s_seg
                cum_segs.append((acc_t, acc_t + d_seg, s_seg, idx))
                acc_t += d_seg

            def _map_comp(
                ct: float,
                segs: list[tuple[float, float, float, int]] = cum_segs,
                end_t: float = active_segs[-1][1],
            ) -> float:
                for c0, c1, s_seg, _ in segs:
                    if ct <= c1 + 1e-9:
                        return s_seg + max(0.0, ct - c0)
                return end_t

            weights = [
                max(1, sum(max(1, len(w.text)) for w in lines[k].words if is_alignable(w.text)))
                for k in run_indices
            ]
            tot_w = sum(weights)
            cur_c = 0.0
            for k, wt in zip(run_indices, weights, strict=True):
                d_c = tot_act * (wt / tot_w)
                raw_s = _map_comp(cur_c)
                raw_e = _map_comp(cur_c + d_c)
                cur_c += d_c
                s_pad = max(span_lo, raw_s - 0.65)
                e_pad = min(max(span_hi, span_lo + 0.5), max(raw_e + 0.65, s_pad + 0.5))
                ov_k = [
                    idx for idx, isl in enumerate(islands) if isl.end > s_pad and isl.start < e_pad
                ]
                resolved[k] = LineMatch(
                    line_idx=k,
                    start=round(s_pad, 3),
                    end=round(e_pad, 3),
                    island_indices=ov_k,
                    text_sim=0.0,
                    matched_words=0,
                    total_words=line_word_counts[k],
                )
        li = run_end + 1

    return [m for m in resolved if m is not None], lrc_offset


def _match_without_asr(
    lines: list[Line],
    islands: list[Island],
    *,
    duration: float,
    pad_before: float,
    pad_after: float,
    lock_offset: bool = False,
) -> tuple[list[LineMatch], float | None]:
    """Fallback when ASR is disabled/unavailable: map lines onto vocal islands directly."""
    if not islands:
        # Degenerate silent stem: span the whole duration evenly.
        step = duration / max(1, len(lines))
        return [
            LineMatch(line_idx=i, start=round(i * step, 3), end=round((i + 1) * step, 3))
            for i in range(len(lines))
        ], None

    has_anchors = all(line.anchor is not None for line in lines)
    if has_anchors:
        anchors = [float(line.anchor) for line in lines]  # type: ignore[arg-type]
        offset = (
            0.0
            if lock_offset
            else estimate_lrc_island_offset(anchors_for_island_offset(lines), islands)
        )
        shifted = [a + offset for a in anchors]
        out: list[LineMatch] = []
        max_line_span = 20.0
        for i, s in enumerate(shifted):
            nxt = shifted[i + 1] if i + 1 < len(shifted) else min(duration, s + 15.0)
            has_end = lines[i].anchor_end is not None
            end = (lines[i].anchor_end + offset) if has_end else nxt  # type: ignore[operator]
            ws = max(0.0, s - pad_before)
            we = min(duration, max(end, s + 0.5) + pad_after)
            # Snap to overlapping islands; if the anchor landed in silence (e.g. bad 0:00 stamp),
            # snap to the nearest island after the previous line.
            overlapping = [
                idx for idx, isl in enumerate(islands) if isl.end > ws and isl.start < we
            ]
            # An oversized single-line window (> 20 s) usually means a bogus early LRC stamp
            # (e.g. 0:00 for a 2:53 entrance) or a long instrumental after the line.
            if len(overlapping) > 1 and (we - ws) > max_line_span:
                near_start = [idx for idx in overlapping if islands[idx].start <= s + max_line_span]
                if near_start and not (
                    has_end and islands[near_start[0]].start - s > max_line_span
                ):
                    # Keep islands near the line's anchor (ignore later instrumental blips).
                    overlapping = near_start
                else:
                    # Bogus early start with a real anchor_end/nxt: keep the last island before end.
                    last = overlapping[-1]
                    overlapping = [
                        idx for idx in overlapping if islands[last].start - islands[idx].end <= 3.0
                    ]
            # Don't let an open-ended line window steal the next line's island.
            if not has_end and i + 1 < len(shifted) and len(overlapping) > 1:
                before_nxt = [idx for idx in overlapping if islands[idx].start < nxt - 0.5]
                if before_nxt:
                    overlapping = before_nxt
                    we = min(we, nxt - 0.1)

            if not overlapping:
                prev_end = out[-1].end if out else 0.0
                cand = [idx for idx, isl in enumerate(islands) if isl.end > prev_end]
                if cand:
                    nearest = min(cand, key=lambda idx: abs(islands[idx].start - s))
                    overlapping = [nearest]
                    ws, we = islands[nearest].start, islands[nearest].end
            else:
                ws = max(ws, islands[overlapping[0]].start)
                we = min(we, islands[overlapping[-1]].end)
            out.append(
                LineMatch(
                    line_idx=i,
                    start=round(ws, 3),
                    end=round(max(we, ws + 0.5), 3),
                    island_indices=overlapping,
                    text_sim=None,
                    total_words=sum(1 for w in lines[i].words if is_alignable(w.text)),
                )
            )
        return out, offset

    # Unsynced lyrics without ASR: distribute lines proportionally across total active island time.
    total_active = sum(isl.duration for isl in islands)
    weights = [max(1, sum(len(w.text) for w in line.words)) for line in lines]
    total_w = sum(weights)
    out = []
    # Walk along the concatenated active timeline.
    cursor = 0.0
    cum_islands: list[tuple[float, float, int]] = []
    acc = 0.0
    for idx, isl in enumerate(islands):
        cum_islands.append((acc, acc + isl.duration, idx))
        acc += isl.duration

    def comp_to_real(ct: float) -> tuple[float, int]:
        for c0, c1, idx in cum_islands:
            if ct <= c1 + 1e-9:
                return islands[idx].start + max(0.0, ct - c0), idx
        return islands[-1].end, len(islands) - 1

    for i, wt in enumerate(weights):
        span = total_active * wt / total_w
        s, i0 = comp_to_real(cursor)
        e, i1 = comp_to_real(cursor + span)
        cursor += span
        out.append(
            LineMatch(
                line_idx=i,
                start=round(max(0.0, s - pad_before), 3),
                end=round(min(duration, e + pad_after), 3),
                island_indices=list(range(i0, i1 + 1)),
                text_sim=None,
                total_words=sum(1 for w in lines[i].words if is_alignable(w.text)),
            )
        )
    return out, None


def group_into_chunks(
    matches: list[LineMatch],
    *,
    max_gap: float = 2.0,
    max_chunk_dur: float = 24.0,
    max_lines: int = 5,
    grounded: bool = True,
    max_single_pass_dur: float = 270.0,
) -> list[AlignmentChunk]:
    """Group neighbouring lines that live in the same singing stretch into bounded chunks.

    Lines separated by a long instrumental (> max_gap) are guaranteed to land in separate chunks,
    so the fine aligner never sees an instrumental gap between them.

    When `grounded=False` (unsynced lyrics with no coarse ASR), avoid blindly slicing a short track
    (<= max_single_pass_dur) by character proportion, which can cut right through a verse.
    """
    if not matches:
        return []
    if not grounded:
        total_start = matches[0].start
        total_end = max(m.end for m in matches)
        if total_end - total_start <= max_single_pass_dur:
            all_islands = sorted({idx for m in matches for idx in m.island_indices})
            return [
                AlignmentChunk(
                    start=total_start,
                    end=total_end,
                    line_indices=[m.line_idx for m in matches],
                    island_indices=all_islands,
                )
            ]
    chunks: list[AlignmentChunk] = []
    for m in matches:
        if not chunks:
            chunks.append(
                AlignmentChunk(
                    start=m.start,
                    end=m.end,
                    line_indices=[m.line_idx],
                    island_indices=list(m.island_indices),
                )
            )
            continue
        cur = chunks[-1]
        same_island = bool(set(cur.island_indices) & set(m.island_indices))
        gap = m.start - cur.end
        merged_end = max(cur.end, m.end)
        merged_dur = merged_end - cur.start
        if (
            (same_island or gap <= max_gap)
            and merged_dur <= max_chunk_dur
            and len(cur.line_indices) < max_lines
        ):
            cur.end = merged_end
            cur.line_indices.append(m.line_idx)
            cur.island_indices = sorted(set(cur.island_indices) | set(m.island_indices))
        else:
            chunks.append(
                AlignmentChunk(
                    start=m.start,
                    end=m.end,
                    line_indices=[m.line_idx],
                    island_indices=list(m.island_indices),
                )
            )
    return chunks


def build_silent_stanza_chunks(
    lines: list[Line],
    offset: float,
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    duration: float,
    *,
    min_silence_s: float = 0.30,
    max_chunk_dur: float = 22.0,
    max_lines: int = 4,
) -> tuple[list[AlignmentChunk], list[tuple[float, float]]]:
    """Partition anchored lines into silent-bounded multi-line stanza chunks.

    Never slices audio through continuous legato singing unless a single uninterrupted stretch
    exceeds `max_chunk_dur` (or a line is purely non-lexical, which needs its own bar window so
    repeated 'Oooh' / 'Ohh' lines don't collapse together). Cuts happen at the exact midpoint of
    real silent pauses with zero unprompted neighbor-vocal overlap.
    """
    from deepcuts.stages.align.matching import is_nonlexical_word

    n_lines = len(lines)
    if n_lines == 0:
        return [], []
    n_frames = min(len(active), len(levels_db)) if levels_db else len(active)
    shifted = [max(0.0, float(ln.anchor or 0.0) + offset) for ln in lines]
    is_nonlex = [
        bool(al) and all(is_nonlexical_word(w.text) for w in al)
        for al in ([w for w in ln.words if is_alignable(w.text)] for ln in lines)
    ]

    def _find_silent_midpoint(t_lo: float, t_hi: float, target: float) -> float | None:
        if n_frames == 0 or frame_s <= 0 or t_hi - t_lo < min_silence_s:
            return None
        f0 = max(0, int(t_lo / frame_s))
        f1 = min(n_frames, int(round(t_hi / frame_s)))
        min_run = max(1, int(round(min_silence_s / frame_s)))
        runs: list[tuple[float, float]] = []
        f = f0
        while f < f1:
            if active[f]:
                f += 1
                continue
            r0 = f
            while f < f1 and not active[f]:
                f += 1
            if f - r0 >= min_run:
                runs.append((r0 * frame_s, f * frame_s))
        if not runs:
            return None
        best = min(
            runs,
            key=lambda r: abs(0.5 * (r[0] + r[1]) - target) - 0.15 * min(2.0, r[1] - r[0]),
        )
        return round(0.5 * (best[0] + best[1]), 3)

    def _find_quietest_valley(t_lo: float, t_hi: float, target: float) -> float:
        if n_frames == 0 or frame_s <= 0 or not levels_db or t_hi <= t_lo:
            return round(max(0.0, min(duration, target)), 3)
        f0 = max(0, int(t_lo / frame_s))
        f1 = min(n_frames, max(f0 + 1, int(round(t_hi / frame_s))))
        best_f = min(
            range(f0, f1),
            key=lambda f: levels_db[f] + 1.8 * abs(f * frame_s - target),
        )
        return round(best_f * frame_s, 3)

    # First active frame before line 0: after a >=8s instrumental intro, keep pre-pad tight (<=0.65s)
    # so synth/guitar intro swells right before vocal entrance cannot pull word 0 early.
    if shifted[0] >= 8.0 and n_frames > 0 and frame_s > 0:
        first_ws = _find_quietest_valley(
            max(0.0, shifted[0] - 0.65), min(duration, shifted[0] + 0.08), shifted[0] - 0.22
        )
    else:
        first_ws = max(0.0, shifted[0] - 1.5)
        if n_frames > 0 and frame_s > 0:
            sil0 = _find_silent_midpoint(
                max(0.0, shifted[0] - 3.0), shifted[0] + 0.15, shifted[0] - 0.4
            )
            if sil0 is not None:
                first_ws = sil0

    # Precompute breath floor for verifying true >=2.2s instrumental bridge silences.
    breath_floor = -36.0
    if n_frames > 0 and levels_db:
        from deepcuts.stages.align.prosody import vocal_floors as _vfloors

        _, breath_floor = _vfloors(levels_db[:n_frames])

    def _find_bridge_silence_run(
        t_lo: float, t_hi: float, min_bridge_s: float = 2.2
    ) -> tuple[float, float] | None:
        if n_frames == 0 or frame_s <= 0 or t_hi - t_lo < min_bridge_s:
            return None
        f0 = max(0, int(t_lo / frame_s))
        f1 = min(n_frames, int(round(t_hi / frame_s)))
        min_f = max(1, int(round(min_bridge_s / frame_s)))
        f = f0
        while f < f1:
            is_quiet = (not active[f]) and (not levels_db or levels_db[f] < breath_floor)
            if not is_quiet:
                f += 1
                continue
            r0 = f
            while f < f1 and (not active[f]) and (not levels_db or levels_db[f] < breath_floor):
                f += 1
            if f - r0 >= min_f:
                return (round(r0 * frame_s, 3), round(f * frame_s, 3))
        return None

    chunks: list[AlignmentChunk] = []
    cur_start = first_ws
    cur_indices: list[int] = [0]
    hard_nonlex_bounds: dict[int, tuple[float, float]] = {}

    for i in range(1, n_lines):
        prev_s = shifted[i - 1]
        cur_s = shifted[i]
        # Long >=12s gap between line starts: only excise an instrumental bridge when acoustic
        # evidence confirms a real >=2.2s quiet/unvoiced bridge span (so 14s continuous singing +
        # mumbling lines like Drinking Age L18 are never chopped mid-vocal).
        if cur_s - prev_s >= 12.0:
            prev_lo = max(cur_start + 0.5, prev_s + 8.0)
            bridge_run = _find_bridge_silence_run(prev_lo, max(prev_lo + 0.5, cur_s - 0.50))
            # Also handle synth-bleed bridges (>=16s gap after a short lexical line) when an
            # explicit >=0.55s deep vocal-release canyon (<=-42 dB) separates the line from bleed.
            bleed_release_cut: float | None = None
            if (
                bridge_run is None
                and n_frames > 0
                and levels_db
                and (cur_s - prev_s) >= 16.0
                and not is_nonlex[i - 1]
                and len(lines[i - 1].words) <= 6
            ):
                rel_lo = max(cur_start + 0.5, prev_s + 2.0)
                rel_hi = min(cur_s - 2.0, prev_s + 10.5)
                f_r0 = max(0, int(rel_lo / frame_s))
                f_r1 = min(n_frames, int(round(rel_hi / frame_s)))
                min_canyon_f = max(1, int(round(0.55 / frame_s)))
                deep_floor = min(breath_floor - 6.0, -42.0)
                rf = f_r0
                while rf < f_r1:
                    if levels_db[rf] <= deep_floor:
                        rc0 = rf
                        while rf < f_r1 and levels_db[rf] <= deep_floor:
                            rf += 1
                        if rf - rc0 >= min_canyon_f:
                            prev_hi = min(cur_s - 0.70, max(prev_lo + 0.2, prev_s + 14.0))
                            bleed_release_cut = _find_quietest_valley(
                                prev_lo, prev_hi, prev_s + 9.5
                            )
                            break
                    else:
                        rf += 1

            if bridge_run is not None or bleed_release_cut is not None:
                prev_end_cut = (
                    round(min(bridge_run[1], bridge_run[0] + 0.35), 3)
                    if bridge_run is not None
                    else float(bleed_release_cut)  # type: ignore[arg-type]
                )
                chunks.append(
                    AlignmentChunk(start=cur_start, end=prev_end_cut, line_indices=cur_indices)
                )
                reentry_lo = max(prev_end_cut + 0.10, cur_s - 0.65)
                reentry_hi = min(duration - 0.1, max(reentry_lo + 0.08, cur_s + 0.08))
                if n_frames > 0 and levels_db and frame_s > 0:
                    f_rl = max(0, int(reentry_lo / frame_s))
                    f_rh = min(n_frames, max(f_rl + 1, int(round(reentry_hi / frame_s))))
                    if min(levels_db[f_rl:f_rh], default=-80.0) >= breath_floor:
                        # Anchor `cur_s` lags the post-bridge vocal attack and sits mid-phrase;
                        # walk back up to 1.6s to locate the true pre-entrance silence valley.
                        early_lo = max(prev_end_cut + 0.10, cur_s - 1.60)
                        cur_start = _find_quietest_valley(early_lo, reentry_hi, cur_s - 0.90)
                    else:
                        cur_start = _find_quietest_valley(reentry_lo, reentry_hi, cur_s - 0.22)
                else:
                    cur_start = _find_quietest_valley(reentry_lo, reentry_hi, cur_s - 0.22)
                cur_indices = [i]
                continue
            if n_frames == 0:
                prev_end_cut = round(min(cur_s - 0.70, max(cur_start + 0.5, prev_s + 9.5)), 3)
                chunks.append(
                    AlignmentChunk(start=cur_start, end=prev_end_cut, line_indices=cur_indices)
                )
                cur_start = round(max(prev_end_cut + 0.10, cur_s - 0.22), 3)
                cur_indices = [i]
                continue

        search_lo = max(cur_start + 0.35, prev_s + 0.30, cur_s - 2.2)
        search_hi = min(duration - 0.1, cur_s + 1.4)
        if i + 1 < n_lines:
            search_hi = min(search_hi, shifted[i + 1] - 0.25)

        sil_cut = (
            _find_silent_midpoint(search_lo, search_hi, cur_s) if search_hi > search_lo else None
        )
        force_split = (
            is_nonlex[i - 1]
            or is_nonlex[i]
            or (cur_s - cur_start) >= max_chunk_dur
            or len(cur_indices) >= max_lines
        )

        if sil_cut is not None:
            chunks.append(AlignmentChunk(start=cur_start, end=sil_cut, line_indices=cur_indices))
            cur_start = sil_cut
            cur_indices = [i]
        elif force_split:
            v_lo = max(cur_start + 0.4, prev_s + 0.35, cur_s - 1.5)
            v_hi = min(duration - 0.1, max(v_lo + 0.1, cur_s + 0.8))
            valley = _find_quietest_valley(v_lo, v_hi, cur_s)
            chunks.append(AlignmentChunk(start=cur_start, end=valley, line_indices=cur_indices))
            cur_start = valley
            cur_indices = [i]
        else:
            # Continuous legato singing across line i-1 -> i: keep in same joint stanza chunk!
            cur_indices.append(i)

    # Final chunk end: cut at real silence after the last line if one exists before instrumental outro
    last_s = shifted[-1]
    last_end_anchor = (
        float(lines[-1].anchor_end) + offset
        if lines[-1].anchor_end is not None
        else min(duration, last_s + 12.0)
    )
    tail_sil = _find_silent_midpoint(
        min(duration, last_s + 1.0),
        min(duration, max(last_end_anchor + 4.0, last_s + 16.0)),
        last_end_anchor + 0.8,
    )
    final_end = (
        tail_sil
        if tail_sil is not None
        else min(duration, max(last_end_anchor + 2.5, cur_start + 1.0))
    )
    chunks.append(
        AlignmentChunk(start=cur_start, end=round(final_end, 3), line_indices=cur_indices)
    )

    # Build soft line_bounds: tight on isolated non-lexical chunks, generous (±2.5s) on lexical lines
    line_bounds: list[tuple[float, float]] = [(0.0, duration)] * n_lines
    for ch in chunks:
        for li in ch.line_indices:
            if is_nonlex[li] and len(ch.line_indices) == 1:
                hard_nonlex_bounds[li] = (ch.start, ch.end)
                line_bounds[li] = (ch.start, ch.end)
            else:
                s_lo = max(ch.start, shifted[li] - 2.0)
                nxt_s = shifted[li + 1] if li + 1 < n_lines else ch.end
                s_hi = min(ch.end, max(s_lo + 0.8, nxt_s + 0.65))
                line_bounds[li] = (round(s_lo, 3), round(s_hi, 3))

    return chunks, line_bounds


# ---- Coarse island ASR (lazy imports) --------------------------------------------------

DEFAULT_QWEN3_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B"


def _slice_wav(audio_path: Path, start: float, end: float, dst: Path) -> Path:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-i", str(audio_path),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    return dst


def split_islands_for_asr(
    islands: list[Island],
    levels_db: list[float] | None = None,
    frame_s: float = 0.02,
    *,
    max_dur: float = 22.0,
    target_dur: float = 16.0,
) -> list[tuple[int, Island]]:
    """Split >22s vocal islands at their deepest breath valleys before coarse ASR transcription.

    Prevents 30s audio-encoder window truncation / middle-stanza dropout on long 35-45s legato
    islands while preserving each sub-window's original `island_idx`.
    """
    out: list[tuple[int, Island]] = []
    n = len(levels_db) if levels_db else 0
    for idx, isl in enumerate(islands):
        cur_s = isl.start
        while isl.end - cur_s > max_dur:
            if n > 0 and frame_s > 0:
                lo_t = cur_s + 8.0
                hi_t = min(isl.end - 5.0, cur_s + max_dur)
                f0 = max(0, int(lo_t / frame_s))
                f1 = min(n, max(f0 + 1, int(round(hi_t / frame_s))))
                target_t = cur_s + target_dur
                best_f = min(
                    range(f0, f1),
                    key=lambda f: levels_db[f] + 0.8 * abs(f * frame_s - target_t),  # type: ignore[index]
                )
                cut_t = round(best_f * frame_s, 3)
                if cut_t <= cur_s + 2.0 or cut_t >= isl.end - 2.0:
                    cut_t = round(cur_s + target_dur, 3)
            else:
                cut_t = round(cur_s + target_dur, 3)
            out.append((idx, Island(start=round(cur_s, 3), end=cut_t)))
            cur_s = cut_t
        out.append((idx, Island(start=round(cur_s, 3), end=round(isl.end, 3))))
    return out


def _transcribe_islands_qwen3(
    audio_path: Path,
    islands: list[Island],
    language: str,
    device: str,
    model_name: str = DEFAULT_QWEN3_ASR_MODEL,
    aligner_model=None,
    *,
    levels_db: list[float] | None = None,
    frame_s: float = 0.02,
) -> list[TimedToken] | None:
    """Singing-grade PyTorch-native coarse ASR on vocal islands via Qwen3-ASR.

    Returns `None` if `qwen_asr` isn't installed or fails to load (so caller can fall back).
    """
    try:
        import torch
        from qwen_asr import Qwen3ASRModel
    except ImportError:
        return None

    from deepcuts.stages.align.qwen3 import _cuda_dtype, qwen3_language

    lang_name = qwen3_language(language)
    dtype = _cuda_dtype(torch, device)
    device_map = "cuda:0" if device == "cuda" else device
    try:
        asr = Qwen3ASRModel.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device_map,
            max_inference_batch_size=8,
            max_new_tokens=256,
        )
    except Exception as exc:
        log.warning("Qwen3-ASR %r failed to load (%s); trying fallback", model_name, exc)
        return None

    sub_islands = split_islands_for_asr(islands, levels_db, frame_s)
    tokens: list[TimedToken] = []
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        valid: list[tuple[int, Island, Path]] = []
        for sub_i, (orig_idx, isl) in enumerate(sub_islands):
            if isl.duration < 0.15:
                continue
            wav = _slice_wav(audio_path, isl.start, isl.end, tmp_dir / f"isl_{sub_i}.wav")
            valid.append((orig_idx, isl, wav))

        if not valid:
            return []

        try:
            with torch.inference_mode():
                results = asr.transcribe(
                    audio=[str(w) for _, _, w in valid],
                    language=[lang_name] * len(valid),
                )
        except Exception as exc:
            log.warning("Qwen3-ASR transcription failed (%s)", exc)
            return None

        for (idx, isl, wav), res in zip(valid, results, strict=False):
            text = str(getattr(res, "text", "") or "").strip()
            if not text:
                continue
            # If we already have a loaded Qwen3ForcedAligner, get exact word timestamps on the island.
            aligned_ok = False
            if aligner_model is not None:
                try:
                    with torch.inference_mode():
                        al = aligner_model.align(audio=str(wav), text=text, language=lang_name)
                    for item in al[0] if al else []:
                        tok_text = str(item.text).strip()
                        if not tok_text:
                            continue
                        tokens.append(
                            TimedToken(
                                text=tok_text,
                                start=round(isl.start + float(item.start_time), 3),
                                end=round(isl.start + float(item.end_time), 3),
                                island_idx=idx,
                            )
                        )
                    aligned_ok = True
                except Exception as exc:
                    log.debug("island %d Qwen3 word-timing fallback (%s)", idx, exc)

            if not aligned_ok:
                words = text.split()
                if not words:
                    continue
                step = isl.duration / len(words)
                for k, w_txt in enumerate(words):
                    tokens.append(
                        TimedToken(
                            text=w_txt,
                            start=round(isl.start + k * step, 3),
                            end=round(isl.start + (k + 1) * step, 3),
                            island_idx=idx,
                        )
                    )

    # Release ASR weights promptly so VRAM stays free for downstream alignment (critical on 8GB RTX 2080).
    import gc

    del asr
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    log.info("coarse Qwen3-ASR: %d tokens across %d vocal islands", len(tokens), len(islands))
    return tokens


def transcribe_islands(
    audio_path: Path,
    islands: list[Island],
    language: str,
    device: str,
    model_name: str = "large-v3-turbo",
    *,
    aligner_model=None,
    levels_db: list[float] | None = None,
    frame_s: float = 0.02,
) -> list[TimedToken]:
    """Run fast ASR *only* on the vocal islands and return real-timeline TimedTokens.

    Prefers PyTorch-native `Qwen3-ASR` (trained on singing + BGM, no cuDNN/ctranslate2 issues),
    then falls back to `faster-whisper` (with automatic CPU fallback if CUDA cuDNN is missing).
    """
    if not islands:
        return []

    # 1. Prefer Qwen3-ASR when installed (singing-capable + PyTorch-native).
    qwen_model = model_name if "qwen" in model_name.lower() else DEFAULT_QWEN3_ASR_MODEL
    qwen_tokens = _transcribe_islands_qwen3(
        audio_path,
        islands,
        language,
        device,
        model_name=qwen_model,
        aligner_model=aligner_model,
        levels_db=levels_db,
        frame_s=frame_s,
    )
    if qwen_tokens is not None:
        return qwen_tokens

    # 2. Fallback: faster-whisper (with automatic CPU int8 fallback if CUDA cuDNN fails).
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log.debug("neither qwen-asr nor faster-whisper installed; skipping coarse island ASR")
        return []

    from deepcuts.lang import to_iso1

    lang2 = to_iso1(language)
    fw_attempts = [("cuda", "float16"), ("cpu", "int8")] if device == "cuda" else [("cpu", "int8")]
    sub_islands = split_islands_for_asr(islands, levels_db, frame_s)

    for fw_device, compute_type in fw_attempts:
        try:
            model = WhisperModel(model_name, device=fw_device, compute_type=compute_type)
        except Exception as exc:
            log.warning("faster-whisper load failed on %s (%s)", fw_device, exc)
            continue

        tokens: list[TimedToken] = []
        failed = False
        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            for sub_i, (idx, isl) in enumerate(sub_islands):
                if isl.duration < 0.15:
                    continue
                chunk_wav = _slice_wav(audio_path, isl.start, isl.end, tmp_dir / f"isl_{sub_i}.wav")
                try:
                    segments, _ = model.transcribe(
                        str(chunk_wav),
                        language=lang2,
                        word_timestamps=True,
                        vad_filter=False,
                        condition_on_previous_text=False,
                    )
                    for seg in segments:
                        for w in getattr(seg, "words", None) or []:
                            text = str(w.word).strip()
                            if not text:
                                continue
                            tokens.append(
                                TimedToken(
                                    text=text,
                                    start=round(isl.start + float(w.start), 3),
                                    end=round(isl.start + float(w.end), 3),
                                    island_idx=idx,
                                )
                            )
                except Exception as exc:
                    log.warning(
                        "faster-whisper failed on %s island %d (%.1f-%.1fs): %s",
                        fw_device,
                        idx,
                        isl.start,
                        isl.end,
                        exc,
                    )
                    failed = True
                    break
        if not failed or tokens:
            import gc

            del model
            gc.collect()
            log.info(
                "coarse ASR (%s): %d tokens across %d vocal islands",
                fw_device,
                len(tokens),
                len(islands),
            )
            return tokens

    return []
