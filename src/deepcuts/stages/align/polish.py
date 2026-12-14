"""Stage 4: Acoustic boundary polishing (F0 voicing + onset snapping) and calibrated confidence.

Fixes the two perceptual timing issues left after raw forced alignment:
  1. Highlight lag: acoustic aligners often place word starts slightly after the perceptual vocal
     onset; `snap_to_onsets` gently pulls starts toward the nearest strong vocal onset (±60 ms).
  2. Reverb/hangover drag: `fit_to_voicing` trims silent padding and extends word ends *only*
     while vocal F0 stays continuously voiced (held notes/melismas), stopping sharply when the
     singer releases the note instead of dragging across reverb tails.

And `calibrate_confidence` replaces uncalibrated CTC log-probs (which scored ~97% on silence) with
a composite of aligner score, actual vocal activity coverage, and coarse ASR agreement.

All functions are pure Python and unit-tested without torch.
"""

from __future__ import annotations

from deepcuts.models import Line
from deepcuts.stages.align.coarse import LineMatch
from deepcuts.stages.align.matching import is_nonlexical_word
from deepcuts.stages.align.prosody import is_unstressed_function_word


def fit_to_voicing(
    lines: list[Line],
    active: list[bool],
    f0_voiced: list[bool] | None,
    frame_s: float,
    *,
    has_f0: bool = False,
    levels_db: list[float] | None = None,
    onset_strength: list[float] | None = None,
    max_hold: float = 5.95,
) -> None:
    """In place: trim words to active singing and hold through sustained sung vowels.

    Bridges short (<=220ms) pitch-tracker dropouts caused by nasal codas (`I'm`, `on`, `lying`),
    consonants, or raw vibrato/vocal fry while stopping cleanly at the true note release (before
    room reverb decays below the line's vocal reference level).
    """
    words = [w for line in lines for w in line.words if w.start is not None and w.end is not None]
    n = len(active)
    if not words or n == 0:
        return
    voicing = f0_voiced if (has_f0 and f0_voiced is not None and len(f0_voiced) == n) else active
    has_levels = levels_db is not None and len(levels_db) == n
    has_onsets = onset_strength is not None and len(onset_strength) == n

    # 1. Trim padding outside active singing (keeping loud raspy/belted frames where speech-VAD drops).
    loud_trim_floor = -26.0
    if has_levels:
        ranked_lv = sorted(levels_db)  # type: ignore[arg-type]
        loud_trim_floor = max(-29.0, ranked_lv[min(n - 1, int(0.95 * n))] - 13.5)
    for w in words:
        a = max(0, int(w.start / frame_s))  # type: ignore[operator]
        b = min(n, int(round(w.end / frame_s)))  # type: ignore[operator]
        idx = [
            f
            for f in range(a, b)
            if active[f] or voicing[f] or (has_levels and levels_db[f] >= loud_trim_floor)  # type: ignore[index]
        ]
        if idx:
            w.start = max(w.start, idx[0] * frame_s)  # type: ignore[type-var]
            w.end = min(w.end, (idx[-1] + 1) * frame_s)  # type: ignore[type-var]

    # Precompute each line's 85th-percentile sung dB reference and phrase-ending words.
    phrase_end_ids: set[int] = set()
    word_ref_db: dict[int, float] = {}
    for line in lines:
        timed = [w for w in line.words if w.start is not None and w.end is not None]
        if not timed:
            continue
        phrase_end_ids.add(id(timed[-1]))
        for k in range(len(timed) - 1):
            if timed[k + 1].text.lstrip().startswith("("):
                phrase_end_ids.add(id(timed[k]))
        if has_levels:
            f0 = max(0, int(timed[0].start / frame_s))  # type: ignore[operator]
            f1 = min(n, max(f0 + 1, int(round(timed[-1].end / frame_s))))  # type: ignore[operator]
            span_dbs = sorted(levels_db[f0:f1])  # type: ignore[index]
            ref = span_dbs[int(0.85 * (len(span_dbs) - 1))] if span_dbs else -25.0
            for w in timed:
                word_ref_db[id(w)] = ref

    # 2. Hold through sustained sung notes:
    #    - Phrase-final words (last word in a line, before inline `(echo)`, or before >=0.35s pause)
    #      hold up to `max_hold` through sustained singing, bridging brief <=220ms F0/vibrato dips.
    #    - Inner words in a flowing phrase only extend by a brief tail (<=0.12s) so they never
    #      steal the next word's attack.
    max_dip_frames = max(1, int(round(0.22 / frame_s)))
    for i, w in enumerate(words):
        next_start = words[i + 1].start if i + 1 < len(words) else n * frame_s
        gap_after = next_start - w.end  # type: ignore[operator]
        subphrase_gap = False
        if gap_after >= 0.35:
            has_clause_punct = w.text.rstrip().endswith((",", ";", ":", "—", "?", "!"))
            if has_clause_punct or not is_unstressed_function_word(w.text):
                subphrase_gap = True
            else:
                g0 = max(0, int(w.end / frame_s))  # type: ignore[operator]
                g1 = min(n, max(g0 + 1, int(round(next_start / frame_s))))  # type: ignore[operator]
                act_ratio = sum(1 for f in range(g0, g1) if active[f]) / max(1, g1 - g0)
                subphrase_gap = act_ratio < 0.80
        is_phrase_end = (i == len(words) - 1) or (id(w) in phrase_end_ids) or subphrase_gap
        if not is_phrase_end:
            cap = min(next_start, w.end + 0.12)  # type: ignore[operator,type-var]
            f = int(round(w.end / frame_s))  # type: ignore[operator]
            while f < n and voicing[f] and (f + 1) * frame_s <= cap:
                f += 1
            w.end = max(w.end, min(f * frame_s, cap))  # type: ignore[type-var]
            continue

        is_nonlex = is_nonlexical_word(w.text)
        cap = min(max(w.end, next_start - 0.04), w.start + max_hold)  # type: ignore[operator,type-var]
        if cap <= w.end:  # type: ignore[operator]
            continue
        ref_db = word_ref_db.get(id(w), -25.0)
        voiced_floor = max(-38.0, ref_db - 16.0)
        strong_floor = max(-34.0, ref_db - 11.5)
        belt_floor = max(-27.5, ref_db - 9.5)

        f_start = max(0, int(w.start / frame_s))  # type: ignore[operator]
        f_end_init = int(round(w.end / frame_s))  # type: ignore[operator]
        f_reattack_guard = max(f_end_init + int(0.16 / frame_s), f_start + int(1.0 / frame_s))
        f_lim = min(n, int(round(cap / frame_s)))
        last_sung_f = f_end_init
        dip = 0
        for f in range(f_start, f_lim):
            # Stop holding a lexical word if the singer articulates a distinct new word/ad-lib
            # re-attack after the aligner's offset (e.g. "meat" tapering to -23dB -> "yeah"
            # surging +5.5dB back to -17dB at 157.5s, including 60-80ms vowel-glide attacks).
            if not is_nonlex and has_levels and f >= f_reattack_guard:
                win_pre = levels_db[max(f_start, f - 18) : max(f_start, f - 2)]  # type: ignore[index]
                if len(win_pre) >= 8:
                    hi_cur = min(n, f + 3)
                    cur_db = sum(levels_db[f:hi_cur]) / max(1, hi_cur - f)  # type: ignore[index]
                    rmean = sum(win_pre) / len(win_pre)
                    rmin = min(win_pre)
                    tapered = rmin <= ref_db - 4.5
                    sharp_single = (
                        tapered
                        and has_onsets
                        and onset_strength[f] >= 0.35
                        and (levels_db[f] - rmin) >= 3.8
                    )  # type: ignore[index]
                    glide_surge = (
                        tapered
                        and cur_db >= voiced_floor
                        and (cur_db - rmean) >= 4.2
                        and (cur_db - rmin) >= 5.2
                    )
                    if sharp_single or glide_surge:
                        last_sung_f = min(last_sung_f, max(f_end_init, f - 2))
                        break
            if has_levels:
                db = levels_db[f]  # type: ignore[index]
                # Continues a verified word through raspy/overdriven belts (`db >= belt_floor`) even
                # when speech-trained VAD and clean-pitch F0 drop out on steady vocal distortion.
                sung = (
                    active[f] and db >= voiced_floor and (voicing[f] or db >= strong_floor)
                ) or (db >= belt_floor)
            else:
                sung = bool(voicing[f])
            if sung:
                if f + 1 > last_sung_f:
                    last_sung_f = f + 1
                dip = 0
            elif f >= f_end_init:
                in_soft_hold = active[f] or (has_levels and levels_db[f] >= voiced_floor)  # type: ignore[index]
                if in_soft_hold:
                    dip += 1
                    if dip > max_dip_frames:
                        break
                else:
                    break
        w.end = max(w.end, min(last_sung_f * frame_s, cap))  # type: ignore[type-var]


def close_legato_gaps(
    lines: list[Line],
    active: list[bool],
    frame_s: float,
    *,
    max_gap: float = 0.60,
    min_active_ratio: float = 0.75,
) -> None:
    """In place: close intra-line gaps up to `max_gap` when the voice stays continuously active.

    Eliminates visual `zip -> stop -> zip` wipe stutter during continuous legato singing while
    keeping real breaths (where `active` drops) open so the wipe pauses naturally.
    """
    n = len(active)
    if n == 0:
        return
    for line in lines:
        timed = [w for w in line.words if w.start is not None and w.end is not None]
        for a, b in zip(timed, timed[1:], strict=False):
            gap = b.start - a.end  # type: ignore[operator]
            if not (0.0 < gap <= max_gap):
                continue
            f0 = max(0, int(a.end / frame_s))  # type: ignore[operator]
            f1 = min(n, max(f0 + 1, int(round(b.start / frame_s))))  # type: ignore[operator]
            ratio = sum(1 for f in range(f0, f1) if active[f]) / max(1, f1 - f0)
            if ratio >= min_active_ratio:
                a.end = b.start


def snap_to_onsets(
    lines: list[Line],
    onset_strength: list[float],
    active: list[bool],
    frame_s: float,
    *,
    max_shift: float = 0.06,
    min_onset: float = 0.25,
    min_dur: float = 0.05,
) -> None:
    """In place: pull word starts gently toward the nearest strong vocal onset within ±max_shift."""
    words = [w for line in lines for w in line.words if w.start is not None and w.end is not None]
    n = min(len(onset_strength), len(active))
    if not words or n == 0 or max_shift <= 0:
        return

    rad = max(1, round(max_shift / frame_s))
    for i, w in enumerate(words):
        prev_bound = words[i - 1].end if i > 0 else 0.0
        f0 = int(round(w.start / frame_s))  # type: ignore[operator]
        lo = max(0, f0 - rad)
        hi = min(n - 1, f0 + rad)
        best_f: int | None = None
        best_score = 0.0
        for f in range(lo, hi + 1):
            if not active[f] or onset_strength[f] < min_onset:
                continue
            # Prefer strong onsets close to the aligned start.
            dist_pen = 1.0 - 0.35 * (abs(f - f0) / max(1, rad))
            score = onset_strength[f] * dist_pen
            if score > best_score:
                best_score = score
                best_f = f
        if best_f is None:
            continue
        cand = best_f * frame_s
        if cand >= prev_bound and cand <= w.end - min_dur:  # type: ignore[operator]
            w.start = cand


def calibrate_confidence(
    lines: list[Line],
    matches: list[LineMatch],
    active: list[bool],
    f0_voiced: list[bool] | None,
    frame_s: float,
    *,
    has_f0: bool = False,
) -> None:
    """In place: calibrate per-word confidence using vocal coverage and coarse ASR agreement.

    Words sitting in silence get capped near 0 so they are always flagged for review.
    """
    n = len(active)
    if n == 0:
        return
    voicing = f0_voiced if (has_f0 and f0_voiced is not None and len(f0_voiced) == n) else active
    match_by_line = {m.line_idx: m for m in matches}

    for li, line in enumerate(lines):
        m = match_by_line.get(li)
        asr_sim = m.text_sim if m is not None else None
        for w in line.words:
            if w.start is None or w.end is None:
                continue
            a = max(0, int(w.start / frame_s))
            b = min(n, max(a + 1, int(round(w.end / frame_s))))
            span_len = max(1, b - a)
            cov = sum(1 for f in range(a, b) if active[f] or voicing[f]) / span_len

            if cov < 0.1:
                w.confidence = round(0.15 * (cov / 0.1), 3)
                continue

            base = w.confidence if w.confidence is not None else 0.85
            cov_factor = 0.35 + 0.65 * cov
            asr_factor = (0.5 + 0.5 * asr_sim) if asr_sim is not None else 1.0
            w.confidence = round(max(0.0, min(1.0, base * cov_factor * asr_factor)), 3)


def clamp_silence_canyons(
    lines: list[Line],
    levels_db: list[float] | None,
    frame_s: float,
) -> int:
    """In place: trim leading pause/reverb tails on word onsets and truncate phrase-ending words
    before internal deep silence canyons (recovering stolen next-line openings across canyons).
    """
    if not levels_db or frame_s <= 0:
        return 0
    n = len(levels_db)
    min_lead_f = max(2, int(round(0.24 / frame_s)))
    min_rem_f = max(2, int(round(0.18 / frame_s)))
    min_canyon_f = max(2, int(round(0.28 / frame_s)))
    touched = 0

    for li, ln in enumerate(lines):
        timed = [w for w in ln.words if w.start is not None and w.end is not None]
        for wi, w in enumerate(timed):
            if is_nonlexical_word(w.text):
                continue
            s0 = float(w.start)  # type: ignore[arg-type]
            e0 = float(w.end)  # type: ignore[arg-type]
            dur = e0 - s0
            f0 = max(0, int(s0 / frame_s))
            f1 = min(n, int(round(e0 / frame_s)))
            if f1 - f0 < min_lead_f + min_rem_f:
                continue
            w_peak = max(levels_db[f0:f1])
            if w_peak < -30.5:
                continue

            # Pass A: Leading quiet/pause onset clamp (e.g. mid-bar comma pauses before 'but'/'just')
            lead_ceil = min(-40.5 if wi == 0 else -28.5, w_peak - (21.0 if wi == 0 else 16.0))
            k = 0
            while f0 + k < f1 and levels_db[f0 + k] <= lead_ceil:
                k += 1
            if k >= min_lead_f and (f1 - (f0 + k)) >= min_rem_f:
                new_s = round(max(s0, (f0 + k) * frame_s - 0.03), 3)
                if new_s - s0 >= 0.08:
                    w.start = new_s
                    w.provenance = "canyon_clamp"
                    s0 = new_s
                    f0 = max(0, int(s0 / frame_s))
                    dur = e0 - s0
                    touched += 1

            # Pass B: Internal deep silence-canyon offset clamp on phrase/clause-final words
            is_clause_end = (
                wi == len(timed) - 1
                or w.text.rstrip().endswith((",", ";", ":", "—", "?", "!"))
                or (wi + 1 < len(timed) and float(timed[wi + 1].start) - e0 >= 0.15)  # type: ignore[arg-type]
            )
            if not is_clause_end or dur < 0.85:
                continue
            sung_count = 0
            f_ready: int | None = None
            need_sung = max(2, int(round(0.20 / frame_s)))
            for f in range(f0, f1):
                if levels_db[f] >= w_peak - 12.0:
                    sung_count += 1
                    if sung_count >= need_sung and (f - f0 + 1) * frame_s >= 0.24:
                        f_ready = f + 1
                        break
            if f_ready is None:
                continue
            canyon_ceil = min(-42.0, w_peak - 22.0)
            f = f_ready
            while f < f1:
                if levels_db[f] > canyon_ceil:
                    f += 1
                    continue
                c0 = f
                while f < f1 and levels_db[f] <= canyon_ceil:
                    f += 1
                if f - c0 >= min_canyon_f:
                    new_e = round(max(s0 + 0.24, c0 * frame_s + 0.02), 3)
                    if e0 - new_e >= 0.15:
                        w.end = new_e
                        w.provenance = "canyon_clamp"
                        touched += 1
                        # Recover next line's opening word when this overhang stole its attack
                        if wi == len(timed) - 1 and li + 1 < len(lines):
                            nxt_timed = [nw for nw in lines[li + 1].words if nw.timed]
                            if nxt_timed:
                                wn = nxt_timed[0]
                                ns0 = float(wn.start)  # type: ignore[arg-type]
                                ne0 = float(wn.end)  # type: ignore[arg-type]
                                if abs(ns0 - e0) <= 0.15 and (ne0 - ns0) <= 0.26:
                                    sf0 = max(f, int((ns0 - 0.32) / frame_s))
                                    sf1 = min(n, int(round(ns0 / frame_s)))
                                    for sf in range(sf0, sf1):
                                        if levels_db[sf] >= max(-28.0, w_peak - 12.0):
                                            rec_s = round(max(new_e + 0.15, sf * frame_s - 0.02), 3)
                                            if ns0 - rec_s >= 0.06:
                                                wn.start = rec_s
                                                wn.provenance = "canyon_clamp"
                                            break
                    break
    return touched


_SIB_ENDINGS = ("sh", "ch", "st", "ce", "se", "ze", "fe", "th", "s", "z", "x", "f")
_SIB_STARTS = ("sh", "ch", "s", "z", "j")


def _alpha_lower(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalpha())


def extend_sibilant_tails(
    lines: list[Line],
    levels_db: list[float] | None,
    zcr_hz: list[float] | None,
    frame_s: float,
) -> int:
    """In place: extend line-final sibilant/fricative words (`songs`, `words`, `voice`) through
    their unvoiced high-ZCR release (`>= 8.5 kHz` at 16 kHz SR) where F0 pitch trackers drop out,
    requiring a real post-sibilant energy release so steady accompaniment hiss is never absorbed.
    """
    if not levels_db or not zcr_hz or frame_s <= 0:
        return 0
    n = min(len(levels_db), len(zcr_hz))
    touched = 0
    max_quiet_f = max(2, int(round(0.10 / frame_s)))

    for li, ln in enumerate(lines):
        timed = [w for w in ln.words if w.start is not None and w.end is not None]
        if not timed:
            continue
        w = timed[-1]
        aw = _alpha_lower(w.text)
        if not aw or not aw.endswith(_SIB_ENDINGS):
            continue
        e0 = float(w.end)  # type: ignore[arg-type]
        nxt_starts = [
            float(nw.start)  # type: ignore[arg-type]
            for nl in lines[li + 1 :]
            for nw in nl.words
            if nw.start is not None
        ]
        hi_t = min(nxt_starts[0] - 0.28 if nxt_starts else n * frame_s, e0 + 0.56)
        if hi_t <= e0 + 0.04:
            continue
        f0 = max(0, int(round(e0 / frame_s)))
        f1 = min(n, int(round(hi_t / frame_s)))
        already_entered_sib = max(zcr_hz[max(0, f0 - 4) : min(n, f0 + 1)], default=0.0) >= 5800.0
        quiet_run = 0
        non_sib_run = 0
        last_sib: int | None = None
        sib_peak_db = -100.0
        for f in range(f0, f1):
            if levels_db[f] < -45.0:
                quiet_run += 1
                if quiet_run >= max_quiet_f:
                    break
            else:
                quiet_run = 0
            if already_entered_sib:
                if zcr_hz[f] < 7200.0:
                    non_sib_run += 1
                    if non_sib_run >= 2:
                        break
                else:
                    non_sib_run = 0
            if zcr_hz[f] >= 8500.0 and levels_db[f] >= -33.5:
                has_pair = (
                    f + 1 < f1 and zcr_hz[f + 1] >= 8000.0 and levels_db[f + 1] >= -40.0
                ) or (f > f0 and zcr_hz[f - 1] >= 8000.0 and levels_db[f - 1] >= -40.0)
                if has_pair:
                    last_sib = f
                    sib_peak_db = max(sib_peak_db, levels_db[f])
        if last_sib is not None:
            end_f = last_sib + 1
            if end_f < f1 and zcr_hz[end_f] >= 7500.0 and levels_db[end_f] >= -41.5:
                end_f += 1
            # Verify the sibilant actually releases afterward (distinguishes vocal /s/ release from
            # continuous -29 dB accompaniment hi-hat/cymbal noise as on Eyes On Me L42 'face').
            post_hi = min(n, end_f + max(3, int(round(0.22 / frame_s))))
            post_min_db = min(levels_db[end_f:post_hi], default=-60.0)
            if post_min_db <= min(-37.0, sib_peak_db - 4.5) or post_min_db <= sib_peak_db - 6.0:
                new_e = round(end_f * frame_s, 3)
                if new_e - e0 >= 0.06:
                    w.end = new_e
                    w.provenance = "sibilant_tail"
                    touched += 1
    return touched


def snap_sibilant_boundaries(
    lines: list[Line],
    levels_db: list[float] | None,
    zcr_hz: list[float] | None,
    frame_s: float,
) -> int:
    """In place: snap genuinely displaced adjacent intra-line word boundaries (`Closest | I`,
    `my | songs`) to 20ms sibilant ZCR transitions while preserving boundaries already seated
    at the transition and rejecting pre-word breath-hiss false positives.
    """
    if not levels_db or not zcr_hz or frame_s <= 0:
        return 0
    n = min(len(levels_db), len(zcr_hz))
    touched = 0
    for ln in lines:
        timed = [w for w in ln.words if w.start is not None and w.end is not None]
        for a, b in zip(timed, timed[1:], strict=False):
            if float(b.start) - float(a.end) > 0.06:  # type: ignore[arg-type]
                continue
            aa, ab = _alpha_lower(a.text), _alpha_lower(b.text)
            if not aa or not ab:
                continue
            tb = float(b.start)  # type: ignore[arg-type]
            f_tb = max(2, min(n - 3, int(round(tb / frame_s))))

            if aa.endswith(_SIB_ENDINGS) and ab[0] in "aeiouy" and not ab.startswith(_SIB_STARTS):
                # Preservation gate: if `tb` is already seated at the low-ZCR vowel onset right
                # after high-ZCR sibilant frication (within <=60ms), do not perturb it.
                if (
                    zcr_hz[f_tb] <= 4500.0
                    and max(zcr_hz[max(0, f_tb - 4) : f_tb + 1], default=0.0) >= 7200.0
                ):
                    continue
                lo_t = max(float(a.start) + 0.16, tb - 0.34)  # type: ignore[arg-type]
                hi_t = min(float(b.end) - 0.12, tb + 0.18)  # type: ignore[arg-type]
                if hi_t <= lo_t + 0.04:
                    continue
                f_lo = max(2, int(round(lo_t / frame_s)))
                f_hi = min(n - 2, int(round(hi_t / frame_s)))
                best_f: int | None = None
                for f in range(f_hi, f_lo - 1, -1):
                    if zcr_hz[f] <= 4200.0 and levels_db[f] >= -28.0:
                        sib_prev = sum(
                            1
                            for k in range(max(0, f - 4), f)
                            if zcr_hz[k] >= 8200.0 and levels_db[k] >= -35.0
                        )
                        if sib_prev >= 2 and max(zcr_hz[f - 1], zcr_hz[f - 2]) >= 8500.0:
                            best_f = f
                            break
                if best_f is not None:
                    nt = round(best_f * frame_s, 3)
                    if abs(nt - tb) >= 0.08:
                        a.end = b.start = nt
                        a.provenance = b.provenance = "sibilant_snap"
                        touched += 1
                continue

            if not aa.endswith(_SIB_ENDINGS) and ab.startswith(_SIB_STARTS):
                # Preservation gate: if `tb` already sits on the directional /V/ (low ZCR left) ->
                # /s/ (high ZCR right) step (within +-40ms), leave the boundary untouched.
                if (
                    min(zcr_hz[max(0, f_tb - 3) : f_tb + 1], default=99999.0) <= 5500.0
                    and max(zcr_hz[f_tb : min(n, f_tb + 2)], default=0.0) >= 7800.0
                ):
                    continue
                lo_t = max(float(a.start) + 0.16, tb - 0.22)  # type: ignore[arg-type]
                hi_t = min(float(b.end) - 0.12, tb + 0.16)  # type: ignore[arg-type]
                if hi_t <= lo_t + 0.04:
                    continue
                f_lo = max(2, int(round(lo_t / frame_s)))
                f_hi = min(n - 2, int(round(hi_t / frame_s)))
                f_b_end = min(n, max(f_hi + 2, int(round(float(b.end) / frame_s))))  # type: ignore[arg-type]
                b_peak_db = max(levels_db[f_tb:f_b_end], default=-20.0)
                best_f = None
                for f in range(f_lo, f_hi + 1):
                    sib_burst_db = max(levels_db[f : min(n, f + 4)], default=levels_db[f])
                    if (
                        zcr_hz[f - 1] <= 4800.0
                        and zcr_hz[f] >= 8500.0
                        and zcr_hz[f + 1] >= 8000.0
                        and levels_db[f] >= -32.0
                        and sib_burst_db >= max(-27.0, b_peak_db - 13.5)
                    ):
                        # Genuine word-initial /s/ transitions directly from high-ZCR frication
                        # into the voiced vowel (at most 1 transitional frame); detached pre-word
                        # breath intakes drop out of high ZCR while remaining well below vowel peak.
                        sib_end = f + 1
                        while sib_end < f_b_end and zcr_hz[sib_end] >= 7200.0:
                            sib_end += 1
                        vowel_thresh = max(-28.0, b_peak_db - 12.0)
                        post_end = min(f_b_end, sib_end + 2)
                        if max(levels_db[sib_end:post_end], default=-80.0) < vowel_thresh:
                            continue
                        best_f = f
                        break
                if best_f is not None:
                    nt = round(best_f * frame_s, 3)
                    if abs(nt - tb) >= 0.08:
                        a.end = b.start = nt
                        a.provenance = b.provenance = "sibilant_snap"
                        touched += 1
    return touched
