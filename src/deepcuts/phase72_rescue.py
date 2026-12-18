"""Phase 7.2: Guarded Pre-Existing Nano Phrase Promotion (`7.2A`) & Choir-Suppressed Raw-Vocal
Phrase Rescue (`7.2B`).

Addresses Astra's two Phase 7.2 alignment recommendations from the 18 Dec 2026 audit:
1. `7.2A` (`P1`): Guarded promotion of high-confidence `NANO PHRASE ALT` proposals (where full-song
   Cohere Nano and local disputed-island windowed Nano already agree within `<= 150 ms` on a majority
   of words shifting `>= 350 ms` in unison), protected by Wav2Vec2 CTC non-degradation, melisma
   onset protection, sustained-vowel release extension, and syllable-curve clearing.
2. `7.2B` (`P2`): Raw-vocal evidence retention & repeated-phrase template translation when
   `choir_gated` crushes a solo sung phrase by `>= 18 dB` (`lead.wav <= -42 dB` while `vocals.wav`
   carries strong `SwiftF0`-voiced singing, e.g. *james K — Play* `P33` `"Or lose it!"` where
   `choir_gated` dropped vocal RMS from `-16.7` to `-92.43 dBFS` and forced alignment `+6.54s` onto
   a later echo). Strictly invariant to editorial lyric roles and parentheses/punctuation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from deepcuts.coarse_phrase import compute_word_synchronous_ctc_posterior
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    _ctc_first_char_peak,
    apply_sustained_vowel_releases,
    propose_interior_phonetic_gap_repairs,
    propose_sustained_vowel_release_candidates,
)


def _alnum_token(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum() or ch == "'").strip("'")


def _is_polyphonic_line(line: Line) -> bool:
    for u, v in zip(line.words, line.words[1:], strict=False):
        if u.end is None or v.start is None:
            continue
        if float(u.end) > float(v.start) + 1e-6:
            return True
    return False


def _valid_monotonic_words(words: list[Word], max_time_s: float) -> bool:
    if not words:
        return False
    prev_e = -1.0
    for w in words:
        if w.start is None or w.end is None:
            return False
        ws, we = float(w.start), float(w.end)
        if not (math.isfinite(ws) and math.isfinite(we)):
            return False
        if ws < -1e-6 or we > max_time_s + 1.0 or we - ws < 0.04 - 1e-6:
            return False
        if ws < prev_e - 1e-6:
            return False
        prev_e = we
    return True


def _mean_linear_power_db(levels_db: list[float], fa: int, fb: int) -> float:
    n = len(levels_db)
    a = max(0, min(n, fa))
    b = max(a, min(n, fb))
    if b <= a:
        return -120.0
    pwr = sum(10.0 ** (max(-120.0, float(levels_db[f])) / 10.0) for f in range(a, b)) / float(b - a)
    return 10.0 * math.log10(max(1e-12, pwr))


@dataclass(frozen=True)
class Phase72PhrasePromotionEdit:
    """Audit record for a `NANO PHRASE ALT` line promoted by Phase 7.2A."""

    line_idx: int
    text: str
    original_start_s: float
    original_end_s: float
    promoted_start_s: float
    promoted_end_s: float
    ctc_base: float | None
    ctc_promoted: float | None


@dataclass(frozen=True)
class ChoirSuppressedPhraseRescue:
    """Audit record for a `choir_gated`-destroyed phrase recovered by Phase 7.2B."""

    line_idx: int
    text: str
    word_count: int
    original_start_s: float
    original_end_s: float
    rescued_start_s: float
    rescued_end_s: float
    ungated_rms_db: float
    routed_rms_db: float
    suppression_drop_db: float
    ctc_rescued: float | None
    template_source: str


@dataclass
class Phase72RescueResult:
    """Combined output and audit telemetry for Phase 7.2 (`7.2A` + `7.2B`)."""

    lines: list[Line]
    promoted_phrase_alts: list[Phase72PhrasePromotionEdit]
    choir_suppressed_rescues: list[ChoirSuppressedPhraseRescue]


def apply_phase72a_guarded_nano_phrase_promotion(
    lines: list[Line],
    routed_profile: Any | None,
    *,
    asr_doc: dict[str, Any] | None = None,
    min_ctc_delta: float = -0.02,
) -> tuple[list[Line], list[Phase72PhrasePromotionEdit]]:
    """Phase 7.2A (`P1`): Promote high-confidence `NANO PHRASE ALT` proposals when acoustically safe.

    Guards:
    1. Exact token parity, finite monotonic word spans (`>= 40 ms`), and strict neighbor non-overlap.
    2. Melisma right-anchor veto: never shift `W1` later onto a phrase tail when Wav2Vec2 CTC already
       confirms `W1`'s onset at `base_s0` (`cb0 >= 0.42` and `cb0 >= ca0 + 0.20`).
    3. Active-singing check on `routed_profile` + Wav2Vec2 word-synchronous CTC non-degradation
       (`ctc_alt >= ctc_base + min_ctc_delta`, and never overriding an already strong `ctc_base >= 0.45`
       unless `ctc_alt >= ctc_base + 0.03`).
    4. Sustained-vowel release extension at the promoted location + clearing stale syllable curves.
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if not out:
        return (out, [])

    dur_total = float(getattr(routed_profile, "duration", 36000.0) or 36000.0)
    ctc_map = getattr(routed_profile, "ctc_char_log_posteriors", None) if routed_profile else None
    frame_s = float(getattr(routed_profile, "frame_s", 0.02) or 0.02)
    eff_db: list[float] = list(getattr(routed_profile, "eff_db", []) or [])
    bfloor = float(getattr(routed_profile, "breath_floor_db", -55.0) or -55.0)
    asr_chunks = list((asr_doc or {}).get("chunks") or [])

    edits: list[Phase72PhrasePromotionEdit] = []

    for li, ln in enumerate(out):
        if ln.review_reason != "NANO PHRASE ALT" or not ln.review_alt_words:
            continue
        if len(ln.review_alt_words) != len(ln.words) or _is_polyphonic_line(ln):
            continue
        if not _valid_monotonic_words(ln.words, dur_total) or not _valid_monotonic_words(
            ln.review_alt_words, dur_total
        ):
            continue
        if any(
            _alnum_token(bw.text) != _alnum_token(aw.text)
            for bw, aw in zip(ln.words, ln.review_alt_words, strict=True)
        ):
            continue

        prev_lim = (
            max((float(w.end) for w in out[li - 1].words if w.end is not None), default=0.0)
            if li > 0
            else 0.0
        )
        next_lim = (
            min(
                (float(w.start) for w in out[li + 1].words if w.start is not None),
                default=dur_total,
            )
            if li + 1 < len(out)
            else dur_total
        )

        base_s0 = float(ln.words[0].start)  # type: ignore[arg-type]
        base_e1 = float(ln.words[-1].end)  # type: ignore[arg-type]
        alt_s0 = float(ln.review_alt_words[0].start)  # type: ignore[arg-type]
        alt_e1 = float(ln.review_alt_words[-1].end)  # type: ignore[arg-type]

        if alt_s0 < prev_lim - 1e-6 or alt_e1 > next_lim + 1e-6:
            continue

        # 1. Melisma right-anchor guard
        if routed_profile is not None and alt_s0 > base_s0 + 0.25 and abs(alt_e1 - base_e1) <= 0.30:
            cb0 = _ctc_first_char_peak(routed_profile, ln.words[0].text, base_s0)
            ca0 = _ctc_first_char_peak(routed_profile, ln.words[0].text, alt_s0)
            if cb0 >= 0.42 and cb0 >= ca0 + 0.20:
                continue

        # 2. Target span must contain audible vocal energy above breath floor
        if eff_db and frame_s > 0.0:
            fa = max(0, min(len(eff_db) - 1, int(round(alt_s0 / frame_s))))
            fb = max(fa + 1, min(len(eff_db), int(round(alt_e1 / frame_s))))
            if max(eff_db[fa:fb]) < bfloor + 4.0:
                continue

        cand_ln = Line(
            words=[
                Word(
                    text=bw.text,
                    start=round(float(aw.start), 3),  # type: ignore[arg-type]
                    end=round(float(aw.end), 3),  # type: ignore[arg-type]
                    role=bw.role,
                    audio_route=bw.audio_route,
                )
                for bw, aw in zip(ln.words, ln.review_alt_words, strict=True)
            ]
        )

        # 3. Word-synchronous Wav2Vec2 CTC referee check
        ctc_b: float | None = None
        ctc_a: float | None = None
        if ctc_map:
            ctc_b = compute_word_synchronous_ctc_posterior(ln, ctc_map, frame_s)
            ctc_a = compute_word_synchronous_ctc_posterior(cand_ln, ctc_map, frame_s)
            if ctc_b is not None and ctc_a is not None:
                if ctc_a < ctc_b + min_ctc_delta:
                    continue
                if ctc_b >= 0.45 and ctc_a < ctc_b + 0.03:
                    continue

        # 4. Extend any prematurely clipped sustained final vowel hold at the promoted location
        if routed_profile is not None:
            harm_list = getattr(routed_profile, "harmonicity", None)
            n_prof_f = int(getattr(routed_profile, "num_frames", 0) or 0)
            if harm_list and len(harm_list) >= n_prof_f > 0:
                rel_cands, _ = propose_sustained_vowel_release_candidates(
                    [cand_ln],
                    ["nano_phrase_alt"],
                    routed_profile,
                    asr_chunks,
                    include_unswitched_lines=True,
                )
                if rel_cands:
                    ext_ln = apply_sustained_vowel_releases([cand_ln], rel_cands)[0]
                    last_e = float(ext_ln.words[-1].end)  # type: ignore[arg-type]
                    if last_e <= next_lim - 0.02 + 1e-6:
                        cand_ln = ext_ln
            else:
                cand_ln = Line(
                    words=_extend_final_release_on_ungated_voicing(
                        cand_ln.words, routed_profile, next_lim - 0.02
                    )
                )

        if not _valid_monotonic_words(cand_ln.words, dur_total):
            continue
        final_s0 = float(cand_ln.words[0].start)  # type: ignore[arg-type]
        final_e1 = float(cand_ln.words[-1].end)  # type: ignore[arg-type]
        if final_s0 < prev_lim - 1e-6 or final_e1 > next_lim + 1e-6:
            continue

        ln.words = cand_ln.words
        ln.review_uncertain = False
        ln.review_reason = None
        ln.review_disagreement_ms = None
        ln.review_alt_words = None

        edits.append(
            Phase72PhrasePromotionEdit(
                line_idx=li,
                text=ln.text,
                original_start_s=round(base_s0, 3),
                original_end_s=round(base_e1, 3),
                promoted_start_s=round(final_s0, 3),
                promoted_end_s=round(final_e1, 3),
                ctc_base=round(ctc_b, 4) if ctc_b is not None else None,
                ctc_promoted=round(ctc_a, 4) if ctc_a is not None else None,
            )
        )

    return (out, edits)


def _extend_final_release_on_ungated_voicing(
    words: list[Word],
    ungated_profile: Any,
    hard_cap_s: float,
) -> list[Word]:
    """Extend `words[-1].end` across unbroken `SwiftF0` voicing on `ungated_profile` up to `hard_cap_s`."""
    if not words or ungated_profile is None:
        return words
    u_voiced: list[bool] = list(getattr(ungated_profile, "f0_voiced", []) or [])
    u_lvl: list[float] = list(getattr(ungated_profile, "levels_db", []) or [])
    u_bfloor = float(getattr(ungated_profile, "breath_floor_db", -55.0) or -55.0)
    u_fs = float(getattr(ungated_profile, "frame_s", 0.02) or 0.02)
    if not u_voiced or not u_lvl or u_fs <= 0.0:
        return words

    last_w = words[-1]
    ws, we = float(last_w.start), float(last_w.end)  # type: ignore[arg-type]
    if hard_cap_s <= we + 0.04:
        return words
    f_cur = max(0, min(len(u_voiced) - 1, int(round(we / u_fs))))
    f_cap = max(f_cur, min(len(u_voiced), int(round(hard_cap_s / u_fs))))
    last_v = -1
    gap = 0
    for f in range(max(0, f_cur - 1), f_cap):
        if u_voiced[f] and float(u_lvl[f]) >= u_bfloor + 3.0:
            last_v = f
            gap = 0
        else:
            gap += 1
            if gap > 2 and f >= f_cur:
                break
    if last_v >= f_cur:
        new_e = round(min(hard_cap_s, (last_v + 1) * u_fs), 3)
        if new_e >= ws + 0.05 and new_e > we + 0.03:
            out_ws = [w.model_copy(deep=True) for w in words]
            out_ws[-1].end = new_e
            out_ws[-1].curve = None
            return out_ws
    return words


def apply_phase72b_choir_suppressed_raw_vocal_rescue(
    lines: list[Line],
    full_nano_lines: list[Line] | None,
    routed_profile: Any | None,
    ungated_vocals_profile: Any | None,
    backing_ctc_profile: Any | None,
    lead_levels_db: list[float],
    lead_frame_s: float,
    choir_spans: list[tuple[float, float]],
    *,
    max_lead_db_in_island: float = -42.0,
    min_suppression_drop_db: float = 18.0,
) -> tuple[list[Line], list[ChoirSuppressedPhraseRescue]]:
    """Phase 7.2B (`P2`): Recover multi-word (and single-word) phrases displaced when `choir_gated`
    destroyed a solo vocal (`u_rms - r_rms >= 18 dB` with `lead.wav <= -42 dB`).

    Strictly invariant to editorial roles and parentheses/brackets. Uses repeated-phrase sibling
    templates (`full_nano_lines` / `lines`) fine-aligned via Wav2Vec2 CTC on the unsuppressed vocal
    stream (`ungated_vocals_profile` or `backing_ctc_profile`), falling back to direct CTC-guided
    placement when no repeated sibling exists.
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if (
        not out
        or routed_profile is None
        or ungated_vocals_profile is None
        or not choir_spans
        or not lead_levels_db
        or lead_frame_s <= 0.0
    ):
        return (out, [])

    u_voiced: list[bool] = list(getattr(ungated_vocals_profile, "f0_voiced", []) or [])
    u_lvl: list[float] = list(getattr(ungated_vocals_profile, "levels_db", []) or [])
    u_bfloor = float(getattr(ungated_vocals_profile, "breath_floor_db", -55.0) or -55.0)
    u_fs = float(getattr(ungated_vocals_profile, "frame_s", 0.02) or 0.02)
    u_num = len(u_lvl)

    r_voiced: list[bool] = list(getattr(routed_profile, "f0_voiced", []) or [])
    r_lvl: list[float] = list(getattr(routed_profile, "levels_db", []) or [])
    r_fs = float(getattr(routed_profile, "frame_s", 0.02) or 0.02)
    r_num = len(r_lvl)
    dur_total = float(getattr(ungated_vocals_profile, "duration", u_num * u_fs) or (u_num * u_fs))

    if not u_voiced or not u_lvl or not r_lvl or u_fs <= 0.0 or r_fs <= 0.0:
        return (out, [])

    raw_ctc_prof = (
        ungated_vocals_profile
        if getattr(ungated_vocals_profile, "ctc_char_log_posteriors", None)
        else backing_ctc_profile
    )
    raw_ctc_map = (
        getattr(raw_ctc_prof, "ctc_char_log_posteriors", None) if raw_ctc_prof is not None else None
    )
    raw_ctc_fs = float(getattr(raw_ctc_prof, "frame_s", 0.02) or 0.02)
    routed_ctc_map = getattr(routed_profile, "ctc_char_log_posteriors", None)

    rescues: list[ChoirSuppressedPhraseRescue] = []

    for li, ln in enumerate(out):
        m_words = len(ln.words)
        if m_words < 1 or m_words > 10 or _is_polyphonic_line(ln):
            continue
        if not _valid_monotonic_words(ln.words, dur_total):
            continue

        cur_s = float(ln.words[0].start)  # type: ignore[arg-type]
        cur_e = float(ln.words[-1].end)  # type: ignore[arg-type]
        prev_e = (
            max((float(w.end) for w in out[li - 1].words if w.end is not None), default=0.0)
            if li > 0
            else 0.0
        )
        next_s = (
            min(
                (float(w.start) for w in out[li + 1].words if w.start is not None),
                default=dur_total,
            )
            if li + 1 < len(out)
            else dur_total
        )

        # Search window spans `[prev_e + 0.05, max(cur_e + 1.0, next_s - 0.08)]` clamped to neighbor bounds
        search_lo = max(0.0, prev_e + 0.05 if li > 0 else 0.0)
        search_hi = min(dur_total, next_s - 0.08 if li + 1 < len(out) else dur_total)
        if search_hi - search_lo < 0.30:
            continue
        if not any(min(search_hi, cs1) - max(search_lo, cs0) >= 0.25 for cs0, cs1 in choir_spans):
            continue

        # Collect intervals covered by OTHER lines so we never steal an already-occupied vocal island
        other_spans = [
            (float(oln.start), float(oln.end))
            for oli, oln in enumerate(out)
            if oli != li and oln.start is not None and oln.end is not None
        ]

        # Scan `ungated_vocals_profile` inside `[search_lo, search_hi]` for choir-destroyed solo islands
        uf0 = max(0, min(u_num - 1, int(round(search_lo / u_fs))))
        uf1 = max(uf0 + 1, min(u_num, int(round(search_hi / u_fs))))
        min_island_frames = 8 if m_words == 1 else max(14, m_words * 5)

        suppressed_islands: list[tuple[float, float, float, float, float]] = []
        f = uf0
        while f < uf1:
            if u_voiced[f] and float(u_lvl[f]) >= u_bfloor + 3.0:
                r0 = f
                r_last = f
                gap = 0
                v_cnt = 1
                f += 1
                while f < uf1:
                    if u_voiced[f] and float(u_lvl[f]) >= u_bfloor - 1.0:
                        r_last = f
                        gap = 0
                        v_cnt += 1
                    else:
                        gap += 1
                        if gap > 3:
                            break
                    f += 1
                if v_cnt >= min_island_frames and (r_last - r0 + 1) >= min_island_frames:
                    isl_s = round(r0 * u_fs, 3)
                    isl_e = round((r_last + 1) * u_fs, 3)
                    # Must intersect `choir_spans` by >= 0.25s and NOT overlap any other line
                    choir_ov = sum(
                        max(0.0, min(isl_e, cs1) - max(isl_s, cs0)) for cs0, cs1 in choir_spans
                    )
                    if choir_ov < 0.25:
                        continue
                    if any(min(isl_e, oe) - max(isl_s, os) >= 0.05 for os, oe in other_spans):
                        continue
                    # `lead.wav` must be dead across `[isl_s, isl_e]` (solo vocal, not choir over lead!)
                    lf0 = max(0, int(isl_s / lead_frame_s))
                    lf1 = min(len(lead_levels_db), int(isl_e / lead_frame_s) + 1)
                    if lf1 <= lf0 or any(
                        float(db) > max_lead_db_in_island for db in lead_levels_db[lf0:lf1]
                    ):
                        continue
                    u_rms = _mean_linear_power_db(u_lvl, r0, r_last + 1)
                    rf0 = max(0, min(r_num - 1, int(round(isl_s / r_fs))))
                    rf1 = max(rf0 + 1, min(r_num, int(round(isl_e / r_fs))))
                    r_rms = _mean_linear_power_db(r_lvl, rf0, rf1)
                    drop_db = u_rms - r_rms
                    if u_rms >= -33.0 and drop_db >= min_suppression_drop_db:
                        suppressed_islands.append((drop_db, isl_s, isl_e, u_rms, r_rms))
            else:
                f += 1

        if not suppressed_islands:
            continue

        # Prefer island closest to `ln.anchor` if `ln.anchor` is within 1.5s, else strongest suppression drop
        anc_val = (
            float(ln.anchor)
            if (ln.anchor is not None and math.isfinite(float(ln.anchor)))
            else None
        )
        if anc_val is not None:
            near_anc = [x for x in suppressed_islands if abs(x[1] - anc_val) <= 1.50]
            if near_anc:
                near_anc.sort(key=lambda x: abs(x[1] - anc_val))
                chosen_isl = near_anc[0]
            else:
                suppressed_islands.sort(key=lambda x: x[0], reverse=True)
                chosen_isl = suppressed_islands[0]
        else:
            suppressed_islands.sort(key=lambda x: x[0], reverse=True)
            chosen_isl = suppressed_islands[0]

        drop_db, isl_s, isl_e, u_rms, r_rms = chosen_isl

        # Verify current placement is either:
        # (a) displaced >= 1.5s away from a machine anchor sitting directly on `[isl_s, isl_e]`, OR
        # (b) locally starved in place (`cur_routed_voiced < 4` within `<= 0.85s` of `isl_s`).
        # Never jump unanchored lines across distant spans onto unrelated choir ad-libs!
        cf0 = max(0, min(r_num - 1, int(round(cur_s / r_fs))))
        cf1 = max(cf0 + 1, min(r_num, int(round(cur_e / r_fs))))
        cur_routed_voiced = sum(1 for k in range(cf0, cf1) if k < len(r_voiced) and r_voiced[k])
        anchor_corroborates = (
            anc_val is not None and abs(anc_val - isl_s) <= 1.25 and abs(cur_s - anc_val) >= 1.50
        )
        starved_in_place = cur_routed_voiced < 4 and abs(cur_s - isl_s) <= 0.85

        if not (anchor_corroborates or starved_in_place):
            continue

        # Build candidate placement(s) on `[isl_s, isl_e]`
        target_toks = [_alnum_token(w.text) for w in ln.words]
        candidate_templates: list[tuple[str, list[tuple[float, float]]]] = []

        if m_words >= 2:
            for sib_li, sib_ln in enumerate(out):
                if sib_li == li or len(sib_ln.words) != m_words or _is_polyphonic_line(sib_ln):
                    continue
                if [_alnum_token(w.text) for w in sib_ln.words] != target_toks:
                    continue
                if not _valid_monotonic_words(sib_ln.words, dur_total):
                    continue
                sf0 = max(0, min(r_num - 1, int(round(float(sib_ln.words[0].start) / r_fs))))  # type: ignore[arg-type]
                sf1 = max(sf0 + 1, min(r_num, int(round(float(sib_ln.words[-1].end) / r_fs))))  # type: ignore[arg-type]
                sib_v = sum(1 for k in range(sf0, sf1) if k < len(r_voiced) and r_voiced[k])
                if sib_v >= 6:
                    s0_sib = float(sib_ln.words[0].start)  # type: ignore[arg-type]
                    candidate_templates.append(
                        (
                            f"sibling_line_L{sib_li + 1:02d}",
                            [
                                (float(w.start) - s0_sib, float(w.end) - s0_sib)  # type: ignore[arg-type]
                                for w in sib_ln.words
                            ],
                        )
                    )
                    if full_nano_lines and sib_li < len(full_nano_lines):
                        n_sib = full_nano_lines[sib_li]
                        if (
                            len(n_sib.words) == m_words
                            and [_alnum_token(w.text) for w in n_sib.words] == target_toks
                            and _valid_monotonic_words(n_sib.words, dur_total)
                            and abs(float(n_sib.words[0].start) - s0_sib) <= 0.50  # type: ignore[arg-type]
                        ):
                            ns0 = float(n_sib.words[0].start)  # type: ignore[arg-type]
                            candidate_templates.append(
                                (
                                    f"sibling_cohere_nano_L{sib_li + 1:02d}",
                                    [
                                        (float(w.start) - ns0, float(w.end) - ns0)  # type: ignore[arg-type]
                                        for w in n_sib.words
                                    ],
                                )
                            )

        best_words: list[Word] | None = None
        best_ctc: float | None = None
        best_src = ""

        if candidate_templates:
            ref_t0 = anc_val if (anc_val is not None and abs(anc_val - isl_s) <= 0.35) else isl_s
            best_obj = -1e9
            for src_name, rel_spans in candidate_templates:
                tpl_dur = rel_spans[-1][1]
                lo_t0 = max(search_lo, min(isl_s, ref_t0) - 0.28)
                hi_t0 = min(search_hi - tpl_dur, max(isl_s, ref_t0) + 0.28)
                if hi_t0 < lo_t0 - 1e-6:
                    continue
                steps = max(1, int(round((hi_t0 - lo_t0) / 0.02)) + 1)
                for st_i in range(steps):
                    t0 = round(lo_t0 + st_i * 0.02, 3)
                    trial_ws = [
                        Word(
                            text=bw.text,
                            start=round(t0 + rs, 3),
                            end=round(t0 + re, 3),
                            role=bw.role,
                            audio_route=bw.audio_route,
                        )
                        for bw, (rs, re) in zip(ln.words, rel_spans, strict=True)
                    ]
                    if not _valid_monotonic_words(trial_ws, dur_total):
                        continue
                    trial_ln = Line(words=trial_ws)
                    sc = (
                        compute_word_synchronous_ctc_posterior(trial_ln, raw_ctc_map, raw_ctc_fs)
                        if raw_ctc_map
                        else None
                    )
                    prox_pen = 0.08 * abs(t0 - isl_s)
                    obj = (sc if sc is not None else 0.25) - prox_pen
                    if obj > best_obj:
                        best_obj = obj
                        best_words = trial_ws
                        best_ctc = sc
                        best_src = src_name
        elif m_words == 1:
            w0 = ln.words[0]
            best_words = [
                Word(
                    text=w0.text,
                    start=round(max(search_lo, isl_s), 3),
                    end=round(min(search_hi, max(isl_s + 0.16, isl_e)), 3),
                    role=w0.role,
                    audio_route=w0.audio_route,
                )
            ]
            best_ctc = (
                compute_word_synchronous_ctc_posterior(
                    Line(words=best_words), raw_ctc_map, raw_ctc_fs
                )
                if raw_ctc_map
                else None
            )
            best_src = "single_word_ungated_island"
        elif anchor_corroborates:
            # Proportional character-weighted layout across `[isl_s, isl_e]` refined by raw CTC
            # (allowed only when an explicit machine anchor corroborates `[isl_s, isl_e]`)
            span_s = max(search_lo, isl_s)
            span_e = min(search_hi, isl_e)
            tot_dur = span_e - span_s
            if tot_dur >= 0.06 * m_words:
                weights = [max(1, len(_alnum_token(w.text))) for w in ln.words]
                w_sum = float(sum(weights))
                cursor = span_s
                prop_ws: list[Word] = []
                for idx_w, (bw, wt) in enumerate(zip(ln.words, weights, strict=True)):
                    w_end = (
                        span_e
                        if idx_w == m_words - 1
                        else round(cursor + tot_dur * (wt / w_sum), 3)
                    )
                    w_end = max(round(cursor + 0.05, 3), min(span_e, w_end))
                    prop_ws.append(
                        Word(
                            text=bw.text,
                            start=round(cursor, 3),
                            end=w_end,
                            role=bw.role,
                            audio_route=bw.audio_route,
                        )
                    )
                    cursor = w_end
                if _valid_monotonic_words(prop_ws, dur_total):
                    tmp_ln = Line(words=prop_ws)
                    if raw_ctc_prof is not None:
                        for gr in propose_interior_phonetic_gap_repairs([tmp_ln], raw_ctc_prof):
                            gw = tmp_ln.words[gr.word_idx]
                            pe = float(tmp_ln.words[gr.word_idx - 1].end or 0.0)
                            if (
                                gr.proposed_start_s >= pe
                                and float(gw.end or 0.0) - gr.proposed_start_s >= 0.04
                            ):
                                gw.start = round(gr.proposed_start_s, 3)
                    best_words = tmp_ln.words
                    best_ctc = (
                        compute_word_synchronous_ctc_posterior(tmp_ln, raw_ctc_map, raw_ctc_fs)
                        if raw_ctc_map
                        else None
                    )
                    best_src = "proportional_ungated_ctc_island"

        if best_words is None:
            continue

        # Extend final word across unbroken `SwiftF0` voicing on `ungated_vocals_profile`
        hard_end_cap = min(search_hi, isl_e + 0.08)
        best_words = _extend_final_release_on_ungated_voicing(
            best_words, ungated_vocals_profile, hard_end_cap
        )
        if not _valid_monotonic_words(best_words, dur_total):
            continue
        if float(best_words[0].start) < prev_e - 1e-6 or float(best_words[-1].end) > next_s + 1e-6:  # type: ignore[arg-type]
            continue

        # Phonetic referee acceptance gate when displacing a multi-word phrase >= 1.2s
        if raw_ctc_map and m_words >= 2:
            cur_routed_ctc = (
                compute_word_synchronous_ctc_posterior(ln, routed_ctc_map, r_fs)
                if routed_ctc_map
                else None
            )
            min_req_ctc = 0.14 if anchor_corroborates else 0.20
            if best_ctc is None or best_ctc < min_req_ctc:
                continue
            if (
                not anchor_corroborates
                and cur_routed_ctc is not None
                and best_ctc < cur_routed_ctc + 0.08
            ):
                continue

        ln.words = best_words
        ln.review_uncertain = False
        ln.review_reason = None
        ln.review_disagreement_ms = None
        ln.review_alt_words = None

        rescues.append(
            ChoirSuppressedPhraseRescue(
                line_idx=li,
                text=ln.text,
                word_count=m_words,
                original_start_s=round(cur_s, 3),
                original_end_s=round(cur_e, 3),
                rescued_start_s=round(float(best_words[0].start), 3),  # type: ignore[arg-type]
                rescued_end_s=round(float(best_words[-1].end), 3),  # type: ignore[arg-type]
                ungated_rms_db=round(u_rms, 2),
                routed_rms_db=round(r_rms, 2),
                suppression_drop_db=round(drop_db, 2),
                ctc_rescued=round(best_ctc, 4) if best_ctc is not None else None,
                template_source=best_src,
            )
        )

    lo, bo = count_dual_lane_overlaps(out)
    if lo > 0 or bo > 0:
        raise DeepcutsError(
            f"Phase 7.2B choir-suppressed raw-vocal rescue created overlaps: lead={lo}, backing={bo}"
        )
    return (out, rescues)


def run_phase72_post_fusion_rescue(
    lines: list[Line],
    *,
    full_nano_lines: list[Line] | None = None,
    routed_profile: Any | None = None,
    asr_doc: dict[str, Any] | None = None,
    ungated_vocals_profile: Any | None = None,
    backing_ctc_profile: Any | None = None,
    lead_levels_db: list[float] | None = None,
    lead_frame_s: float = 0.05,
    choir_spans: list[tuple[float, float]] | None = None,
    enable_72a_phrase_promotion: bool = True,
    enable_72b_choir_raw_vocal_rescue: bool = True,
) -> Phase72RescueResult:
    """Execute Phase 7.2 (`7.2A` guarded Nano phrase promotion + `7.2B` choir-suppressed raw-vocal
    rescue) on top of Phase 6.2.1 (`6.2.1A + 6.2.1C`) output, verifying zero intra-lane overlaps.
    """
    cur_lines = [ln.model_copy(deep=True) for ln in lines]
    promoted: list[Phase72PhrasePromotionEdit] = []
    rescues: list[ChoirSuppressedPhraseRescue] = []

    if enable_72a_phrase_promotion:
        cur_lines, promoted = apply_phase72a_guarded_nano_phrase_promotion(
            cur_lines,
            routed_profile,
            asr_doc=asr_doc,
        )

    if enable_72b_choir_raw_vocal_rescue and choir_spans and lead_levels_db:
        cur_lines, rescues = apply_phase72b_choir_suppressed_raw_vocal_rescue(
            cur_lines,
            full_nano_lines,
            routed_profile,
            ungated_vocals_profile,
            backing_ctc_profile,
            lead_levels_db,
            lead_frame_s,
            choir_spans,
        )

    lo, bo = count_dual_lane_overlaps(cur_lines)
    if lo > 0 or bo > 0:
        raise DeepcutsError(
            f"Phase 7.2 post-fusion rescue produced intra-lane overlaps: lead={lo}, backing={bo}"
        )

    return Phase72RescueResult(
        lines=cur_lines,
        promoted_phrase_alts=promoted,
        choir_suppressed_rescues=rescues,
    )
