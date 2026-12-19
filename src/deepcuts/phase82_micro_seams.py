"""Phase 8.2: Tri-Corroborated Intra-Phrase & Entrance Seam Snap (`8.2A`) + Phoneme-Guarded
Melisma-Aware Sustained Vowel Releases (`8.2B`).

Targets the two primary sub-second failure classes identified by the Phase 8.0 North Star
Song-Level Scoreboard (`AGENTS.md` §1A & §2) without introducing new severe (`>1s`) errors or
coupling to editorial punctuation, parentheses, or vocal-role metadata:

1. **`8.2A` (`apply_phase82a_corroborated_seam_and_entrance_fusion`):**
   - Resolves premature/sluggish intra-phrase word seams (`140 ms - 1,250 ms`) during legato singing
     where the base onset is NOT in silence because the preceding vowel is still sounding (so
     `6.2.1A`'s `silence_breath_starvation` could not fire, and short vowels/function words fell
     below `6.2.1A`'s `0.50` first-character CTC wall), plus moderate (`160 ms - 1,100 ms`)
     line-entrance shifts (`wi == 0`) skipped by `6.2.1A`'s `wi >= 1` loop.
   - Fires ONLY when full-song Cohere Nano `10 ms` boundary predictions are independently
     corroborated within `<= 85 ms` by free verbatim ASR (`cue`) and/or local disputed-island
     windowed Nano (`ws`), while base disagrees by `>= 160 ms`, base lacks an independently
     corroborated acoustic/phonetic anchor, and word-synchronous CTC posterior across the affected
     sub-span is non-degrading.

2. **`8.2B` (`apply_phase82b_phoneme_melisma_sustained_releases`):**
   - Extends prematurely truncated sustained vowel & sonorant holds (`"I'm"`, `"home"`, `"of"`,
     `"you"`, `"love"`) while keeping strict frame-by-frame CTC foreign-phoneme (`< 0.22`),
     re-articulated consonant (`< 0.58`), onset-spike (`< 0.25`), and next-distinct-ASR-token caps
     (preserving 100% immunity to same-pitch word-transition swallowing).
   - Fixes the three physical singing bottlenecks that halted `6.2.1B`:
     (a) allows smooth legato vocal bends / melismas (`<= 4.2 st` when `ons < 0.18` and
         `foreign_mass < 0.12`),
     (b) accommodates natural dynamic vibrato troughs (`tail_peak - 15.5 dB`, floored at
         `breath_floor + 4.5 dB`), and
     (c) bridges `<= 2`-frame (`40 ms`) nasal/glottal micro-closures ONLY when followed immediately
         by `>= 3` (`60 ms`) verified sustained vocal frames (never extending into trailing silence).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from deepcuts.coarse_phrase import compute_word_synchronous_ctc_posterior
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    GeneralizedReleaseExtension,
    IntraPhraseOnsetEdit,
    TrimmedPrecedingRelease,
    _ascii_alpha_key,
    _ctc_first_char_peak,
    _filter_bound_window_results,
    _is_finite_valid_span,
    _is_polyphonic_line,
    _is_repeated_vocable_line,
    _is_same_or_part_asr_word,
    _lines_have_valid_matching_words,
    _phonetic_compatible_hold_chars,
)
from deepcuts.models import Line
from deepcuts.phrase_repair import (
    assemble_windowed_nano_lines_with_coverage,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)


def _latest_preceding_word_end(lines: list[Line], li: int, dur_total: float) -> float:
    """Return latest finite `word.end` across lines `< li` (or `dur_total` if immediate predecessor is corrupt)."""
    if li <= 0:
        return 0.0
    if any(not _is_finite_valid_span(w.start, w.end, dur_total) for w in lines[li - 1].words):
        return dur_total
    vals = [
        float(w.end)  # type: ignore[arg-type]
        for k in range(li)
        for w in lines[k].words
        if _is_finite_valid_span(w.start, w.end, dur_total)
    ]
    return max(vals) if vals else 0.0


def _earliest_subsequent_word_start(
    lines: list[Line],
    li: int,
    wi: int,
    dur_total: float,
    *,
    fallback_on_corrupt_neighbor: float = 0.0,
) -> float:
    """Return earliest finite `word.start` strictly after `(li, wi)` (abstaining if immediate neighbor is corrupt)."""
    ln = lines[li]
    if wi + 1 < len(ln.words):
        nw = ln.words[wi + 1]
        if not _is_finite_valid_span(nw.start, nw.end, dur_total):
            return fallback_on_corrupt_neighbor
        return float(nw.start)  # type: ignore[arg-type]
    if li + 1 < len(lines) and any(
        not _is_finite_valid_span(w.start, w.end, dur_total) for w in lines[li + 1].words
    ):
        return fallback_on_corrupt_neighbor
    vals = [
        float(w.start)  # type: ignore[arg-type]
        for k in range(li + 1, len(lines))
        for w in lines[k].words
        if _is_finite_valid_span(w.start, w.end, dur_total)
    ]
    return min(vals) if vals else dur_total


@dataclass
class Phase82MicroSeamResult:
    """Output and audit telemetry for Phase 8.2 (`8.2A` + `8.2B`)."""

    lines: list[Line]
    seam_and_entrance_edits: list[IntraPhraseOnsetEdit]
    trimmed_preceding_releases: list[TrimmedPrecedingRelease]
    melisma_release_extensions: list[GeneralizedReleaseExtension]


def apply_phase82a_corroborated_seam_and_entrance_fusion(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    min_shift_s: float = 0.28,
    max_shift_s: float = 1.25,
    max_line_entrance_diff_s: float = 1.15,
    max_line_tail_onset_diff_s: float = 1.35,
) -> tuple[list[Line], list[IntraPhraseOnsetEdit], list[TrimmedPrecedingRelease]]:
    """Phase 8.2A: Corroborated intra-phrase word-seam & line-entrance refinement."""
    out = [ln.model_copy(deep=True) for ln in base_lines]
    if not out or len(out) != len(full_nano_lines) or profile is None:
        return (out, [], [])

    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return (out, [], [])

    exec_wins = _filter_bound_window_results(candidate_windows, window_results)
    safe_nano_for_win = [
        nln if _lines_have_valid_matching_words(bln, nln, dur_total) else bln.model_copy(deep=True)
        for bln, nln in zip(out, full_nano_lines, strict=True)
    ]
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        safe_nano_for_win, exec_wins, base_lines=out
    )

    asr_dict = asr_doc or {}
    raw_chunks = list(asr_dict.get("chunks") or [])
    asr_ok, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=asr_dict.get("alignment_error"),
        unaligned_words=asr_dict.get("unaligned_words"),
    )
    clean_chunks, _ = sanitize_free_transcript_chunks(raw_chunks) if asr_ok else ([], 0)
    cues = (
        extract_unambiguous_asr_cues_for_lines(out, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in out]
    )

    n_f = int(profile.num_frames)
    bfloor = float(profile.breath_floor_db)
    edits: list[IntraPhraseOnsetEdit] = []
    trimmed_rels: list[TrimmedPrecedingRelease] = []

    for li, (bln, nln, wln) in enumerate(zip(out, full_nano_lines, w_lns, strict=True)):
        if not _lines_have_valid_matching_words(bln, nln, dur_total):
            continue
        if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
            continue

        m_words = len(bln.words)
        b_s0, n_s0 = float(bln.words[0].start), float(nln.words[0].start)  # type: ignore[arg-type]
        b_sl, n_sl = float(bln.words[-1].start), float(nln.words[-1].start)  # type: ignore[arg-type]
        if (
            round(abs(b_s0 - n_s0), 4) > max_line_entrance_diff_s
            or round(abs(b_sl - n_sl), 4) > max_line_tail_onset_diff_s
        ):
            continue

        prev_line_end = _latest_preceding_word_end(out, li, dur_total)
        next_line_start = _earliest_subsequent_word_start(
            out,
            li,
            m_words - 1,
            dur_total,
            fallback_on_corrupt_neighbor=float(bln.words[-1].end) + 0.02,  # type: ignore[arg-type]
        )

        bridge_vetoed = [False] * m_words
        strong_uncorroborated_attack = [False] * m_words
        trigger_reasons: list[str | None] = [None] * m_words

        for wi in range(0, m_words):
            bw, nw = bln.words[wi], nln.words[wi]
            bs, ns, ne = float(bw.start), float(nw.start), float(nw.end)  # type: ignore[arg-type]
            shift_s = round(ns - bs, 4)
            if abs(shift_s) > max_shift_s + 1e-6 or round(ne - ns, 4) < 0.06:
                bridge_vetoed[wi] = True
                continue

            cue_raw = cues[li][wi]
            cue = (
                float(cue_raw) if (cue_raw is not None and math.isfinite(float(cue_raw))) else None
            )
            ws_raw = wln.words[wi].start if (li in cov_set and len(wln.words) == m_words) else None
            ws = float(ws_raw) if (ws_raw is not None and math.isfinite(float(ws_raw))) else None

            # Base already corroborated by verbatim ASR or local windowed Nano -> protect it!
            if cue is not None and round(abs(bs - cue), 4) <= 0.12:
                bridge_vetoed[wi] = True
                continue
            if ws is not None and round(abs(bs - ws), 4) <= 0.10:
                bridge_vetoed[wi] = True
                continue
            if cue is not None and round(abs(ns - cue), 4) > 0.14:
                bridge_vetoed[wi] = True
                continue
            if ws is not None and round(abs(ns - ws), 4) > 0.14:
                bridge_vetoed[wi] = True
                continue

            fb = min(n_f - 1, max(0, int(profile.frame_at(bs))))
            fn = min(n_f - 1, max(0, int(profile.frame_at(ns))))
            db_b = max(profile.eff_db[max(0, fb - 1) : min(n_f, fb + 2)])
            db_n = max(profile.eff_db[max(0, fn - 1) : min(n_f, fn + 2)])
            if db_n < bfloor + 4.0:
                bridge_vetoed[wi] = True
                continue

            ons_b = max(profile.onset_strength[max(0, fb - 1) : min(n_f, fb + 3)])
            ons_n = max(profile.onset_strength[max(0, fn - 1) : min(n_f, fn + 3)])

            alpha_key = _ascii_alpha_key(bw.text)
            ctc_b_wide = (
                _ctc_first_char_peak(profile, alpha_key, bs, pre_s=0.05, post_s=0.18)
                if alpha_key
                else 0.0
            )
            ctc_n = (
                _ctc_first_char_peak(profile, alpha_key, ns, pre_s=0.04, post_s=0.16)
                if alpha_key
                else 0.0
            )
            if (ctc_b_wide >= 0.34 and ctc_b_wide >= ctc_n - 0.04) or ctc_b_wide >= 0.45:
                bridge_vetoed[wi] = True
                continue

            has_strong_base_attack = (
                db_b >= bfloor + 6.5 and ons_b >= 0.30 and ons_b >= ons_n + 0.12
            )
            twin_corroborated = (
                cue is not None
                and round(abs(ns - cue), 4) <= 0.08
                and (
                    (ws is not None and round(abs(ns - ws), 4) <= 0.08)
                    or (ctc_n >= 0.28 and ctc_n >= ctc_b_wide + 0.20)
                )
            )
            if has_strong_base_attack and not twin_corroborated:
                strong_uncorroborated_attack[wi] = True
                continue

            if abs(shift_s) < min_shift_s - 1e-6 or round(ne - ns, 4) < 0.08:
                continue

            cue_locks_ns = (
                cue is not None
                and round(abs(ns - cue), 4) <= 0.085
                and round(abs(bs - cue), 4) >= 0.16
            )
            win_locks_ns = (
                ws is not None
                and round(abs(ns - ws), 4) <= 0.085
                and round(abs(bs - ws), 4) >= 0.16
            )

            if wi == 0:
                # Line-entrance adjustment requires explicit cue+window or cue+strong-CTC cross-encoder agreement
                f_lo, f_hi = min(fb, fn), max(fb, fn)
                min_btw = min(profile.eff_db[f_lo : f_hi + 1]) if f_hi > f_lo else db_b
                entrance_acoustic_ok = (
                    shift_s > 0.0
                    and (db_b <= bfloor + 2.0 or min_btw <= bfloor - 0.5)
                    and ctc_n >= ctc_b_wide + 0.10
                ) or (
                    shift_s < 0.0
                    and ons_n >= max(0.24, ons_b + 0.10)
                    and ctc_n >= ctc_b_wide + 0.14
                )
                if (cue_locks_ns or win_locks_ns) and entrance_acoustic_ok:
                    trigger_reasons[wi] = "p82a_corroborated_line_entrance"
            else:
                if (
                    cue_locks_ns
                    and (ws is None or round(abs(ns - ws), 4) <= 0.10)
                    and ctc_n >= ctc_b_wide + 0.04
                ):
                    trigger_reasons[wi] = "p82a_asr_nano_ctc_seam_consensus"
                elif (
                    win_locks_ns
                    and (cue is None or round(abs(ns - cue), 4) <= 0.10)
                    and ctc_n >= ctc_b_wide + 0.08
                ):
                    trigger_reasons[wi] = "p82a_window_nano_ctc_seam_consensus"

        wi = 0
        while wi < m_words:
            trig = trigger_reasons[wi]
            if trig is None:
                wi += 1
                continue
            wa = wb = wi
            while (
                wb + 1 < m_words
                and float(nln.words[wb].end) > float(bln.words[wb + 1].start) - 0.02 + 1e-6  # type: ignore[arg-type]
            ):
                if (
                    strong_uncorroborated_attack[wb + 1]
                    and trigger_reasons[wb + 1] is None
                    and float(nln.words[wb].start) + 0.08
                    <= float(bln.words[wb + 1].start) - 0.02 + 1e-6  # type: ignore[arg-type]
                ):
                    break
                wb += 1

            while (
                wa > 0 and float(nln.words[wa].start) < float(bln.words[wa - 1].start) + 0.08 - 1e-6  # type: ignore[arg-type]
            ):
                wa -= 1

            if any(
                bridge_vetoed[k] or (k != wi and strong_uncorroborated_attack[k])
                for k in range(wa, wb + 1)
            ):
                wi = wb + 1
                continue

            left_bound = (
                (float(bln.words[wa - 1].start) + 0.06)  # type: ignore[arg-type]
                if wa > 0
                else ((prev_line_end + 0.02) if li > 0 else 0.0)
            )
            right_bound = (
                float(bln.words[wb + 1].start) - 0.02  # type: ignore[arg-type]
                if (wb + 1 < m_words)
                else (next_line_start - 0.02)
            )

            prop: list[tuple[int, float, float]] = []
            ok_span = True
            prev_t = left_bound
            for k in range(wa, wb + 1):
                ks = round(float(nln.words[k].start), 3)  # type: ignore[arg-type]
                ke = round(float(nln.words[k].end), 3)  # type: ignore[arg-type]
                if k == m_words - 1:
                    b_last_e = round(float(bln.words[k].end), 3)  # type: ignore[arg-type]
                    if b_last_e >= ks + 0.08 and b_last_e <= right_bound + 0.02 + 1e-6:
                        ke = max(ke, min(b_last_e, round(next_line_start - 0.02, 3)))
                elif k == wb and ke > right_bound and ks + 0.08 <= right_bound + 1e-6:
                    ke = round(right_bound, 3)
                if ks < prev_t - 1e-6 or ke > right_bound + 1e-6 or round(ke - ks, 4) < 0.05:
                    ok_span = False
                    break
                prop.append((k, ks, ke))
                prev_t = ke
            if not ok_span:
                wi = wb + 1
                continue

            # Phonetic trellis non-degradation guard over the whole line with proposed sub-span applied
            cand_words = [w.model_copy(deep=True) for w in bln.words]
            if wa > 0:
                prev_orig_e = round(float(cand_words[wa - 1].end), 3)  # type: ignore[arg-type]
                if prev_orig_e > prop[0][1] - 0.01 + 1e-6:
                    trimmed_e = round(prop[0][1] - 0.02, 3)
                    if round(trimmed_e - float(cand_words[wa - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                        wi = wb + 1
                        continue
                    cand_words[wa - 1].end = trimmed_e
            for k, ks, ke in prop:
                cand_words[k].start = ks
                cand_words[k].end = ke

            ctc_map = getattr(profile, "ctc_char_log_posteriors", None)
            p_fs = float(getattr(profile, "frame_s", 0.02) or 0.02)
            ctc_before = (
                compute_word_synchronous_ctc_posterior(bln, ctc_map, p_fs) if ctc_map else None
            )
            ctc_after = (
                compute_word_synchronous_ctc_posterior(Line(words=cand_words), ctc_map, p_fs)
                if ctc_map
                else None
            )
            if ctc_before is not None and ctc_after is not None and ctc_after < ctc_before + 0.002:
                wi = wb + 1
                continue

            if wa > 0:
                prev_orig_e = round(float(bln.words[wa - 1].end), 3)  # type: ignore[arg-type]
                if prev_orig_e > prop[0][1] - 0.01 + 1e-6:
                    trimmed_e = round(prop[0][1] - 0.02, 3)
                    bln.words[wa - 1].end = trimmed_e
                    bln.words[wa - 1].curve = None
                    trimmed_rels.append(
                        TrimmedPrecedingRelease(
                            line_idx=li,
                            word_idx=wa - 1,
                            word_text=bln.words[wa - 1].text,
                            original_end_s=prev_orig_e,
                            trimmed_end_s=trimmed_e,
                            caused_by_word_idx=wa,
                        )
                    )

            for k, ks, ke in prop:
                old_s = round(float(bln.words[k].start), 3)  # type: ignore[arg-type]
                old_e = round(float(bln.words[k].end), 3)  # type: ignore[arg-type]
                bln.words[k].start = ks
                bln.words[k].end = ke
                bln.words[k].curve = None
                edits.append(
                    IntraPhraseOnsetEdit(
                        line_idx=li,
                        word_idx=k,
                        word_text=bln.words[k].text,
                        original_start_s=old_s,
                        original_end_s=old_e,
                        new_start_s=ks,
                        new_end_s=ke,
                        trigger_reason=trigger_reasons[k] or f"p82a_bridge_from_w{wi + 1}",
                    )
                )
            wi = wb + 1

    return (out, edits, trimmed_rels)


def apply_phase82b_phoneme_melisma_sustained_releases(
    lines: list[Line],
    asr_doc: dict[str, Any] | None,
    profile: Any | None,
    *,
    min_gap_s: float = 0.22,
    min_extension_s: float = 0.18,
    max_extension_s: float = 2.50,
    max_micro_dip_frames: int = 2,
    min_post_dip_confirm_frames: int = 3,
) -> tuple[list[Line], list[GeneralizedReleaseExtension]]:
    """Phase 8.2B: Phoneme-guarded, melisma- and vibrato-aware sustained vowel release extension."""
    out = [ln.model_copy(deep=True) for ln in lines]
    if not out or profile is None:
        return (out, [])

    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return (out, [])

    n_f = int(profile.num_frames)
    fs = float(profile.frame_s)
    bfloor = float(profile.breath_floor_db)
    eff_db: list[float] = profile.eff_db
    sbr_w: list[float] = profile.sbr_weights
    harm: list[float] = list(getattr(profile, "harmonicity", []) or [])
    has_harm = len(harm) >= n_f
    f0_v: list[bool] = profile.f0_voiced
    f0_m: list[float] = profile.f0_midi
    ons: list[float] = profile.onset_strength
    step: list[float] = profile.note_step_st
    clp: dict[str, Any] = getattr(profile, "ctc_char_log_posteriors", None) or {}

    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    clean_asr, _ = sanitize_free_transcript_chunks(raw_chunks)
    asr_items = sorted(
        (float(c["start"]), _ascii_alpha_key(str(c.get("text", ""))))
        for c in clean_asr
        if c.get("start") is not None and math.isfinite(float(c["start"]))
    )
    extensions: list[GeneralizedReleaseExtension] = []

    for li, ln in enumerate(out):
        if not ln.words or _is_polyphonic_line(ln):
            continue
        for wi, w in enumerate(ln.words):
            if not _is_finite_valid_span(w.start, w.end, dur_total):
                continue
            s0, e0 = float(w.start), float(w.end)  # type: ignore[arg-type]
            is_last = wi == len(ln.words) - 1
            next_w_s = _earliest_subsequent_word_start(
                out,
                li,
                wi,
                dur_total,
                fallback_on_corrupt_neighbor=e0,
            )
            if round(next_w_s - e0, 4) < min_gap_s:
                continue

            w_key = _ascii_alpha_key(w.text)
            if not w_key:
                continue
            next_asr_s = next(
                (
                    t
                    for t, ck in asr_items
                    if t >= max(e0 - 0.04, s0 + 0.14) and not _is_same_or_part_asr_word(w_key, ck)
                ),
                dur_total,
            )
            t_cap = min(
                dur_total,
                next_w_s - 0.03,
                next_asr_s - 0.03,
                e0 + max_extension_s,
            )
            if round(t_cap - e0, 4) < min_extension_s:
                continue

            fa_tail = int(profile.frame_at(max(s0, e0 - 0.36)))
            fb = max(fa_tail + 1, int(profile.frame_at(e0)))
            f_cap = min(n_f, int(profile.frame_at(t_cap)))
            if fb >= f_cap:
                continue

            chk_lo = max(fa_tail, fb - 2)
            chk_hi = min(n_f, fb + 2)
            if not any(f0_v[f] and eff_db[f] >= bfloor + 4.5 for f in range(chk_lo, chk_hi)):
                continue

            seed_hi = min(f_cap, max(fa_tail + 6, fb))
            ref_dbs = eff_db[fa_tail:seed_hi]
            ref_f0s = [f0_m[f] for f in range(fa_tail, seed_hi) if f0_v[f] and f0_m[f] > 0.0]
            if not ref_dbs or not ref_f0s or max(ref_dbs) <= bfloor + 6.0:
                continue

            compat_chars = _phonetic_compatible_hold_chars(w_key)
            foreign_chars = [ch for ch in clp if ch.isalpha() and ch not in compat_chars]
            own_consonants = [ch for ch in clp if ch in compat_chars and ch not in "aeiouywhmnlr"]

            tail_peak_db = max(ref_dbs)
            # Track pitch from the most recent voiced frames right before `fb` so mid-word glides carry over cleanly
            recent_f0s = [
                f0_m[f] for f in range(max(fa_tail, fb - 4), seed_hi) if f0_v[f] and f0_m[f] > 0.0
            ]
            cur_f0 = recent_f0s[-1] if recent_f0s else sorted(ref_f0s)[len(ref_f0s) // 2]
            last_confirmed_f = fb
            dip_run = 0
            post_dip_good_run = 0

            for f in range(fb, f_cap):
                foreign_mass = sum(math.exp(clp[ch][f]) for ch in foreign_chars) if clp else 0.0
                own_cons_mass = (
                    sum(math.exp(clp[ch][f]) for ch in own_consonants)
                    if (clp and f >= fb + 4)
                    else 0.0
                )
                # Hard non-negotiable termination on foreign phoneme emission, consonant re-articulation, or sharp attack!
                if foreign_mass >= 0.22 or own_cons_mass >= 0.58 or ons[f] >= 0.25:
                    break

                lvl_ok = eff_db[f] >= max(bfloor + 4.5, tail_peak_db - 15.5)
                sbr_ok = sbr_w[f] >= 0.48
                harm_ok = (not has_harm) or (harm[f] >= 0.46)
                # Allow smooth legato melisma/portamento up to 4.2 st ONLY when attack & foreign mass are quiet
                melisma_quiet = ons[f] < 0.18 and foreign_mass < 0.12
                max_pitch_dev = 4.2 if melisma_quiet else 2.6
                max_step_dev = 4.2 if melisma_quiet else 2.4
                pitch_diff = abs(f0_m[f] - cur_f0) if (f0_v[f] and f0_m[f] > 0.0) else 99.0
                # Also tolerate brief subharmonic/fifth vocal-fry tracker flip (~5.0 or ~7.0 st) ONLY if harmonicity >= 0.75 and foreign_mass < 0.06
                subharm_fry_ok = (
                    has_harm
                    and harm[f] >= 0.75
                    and foreign_mass < 0.06
                    and ons[f] < 0.12
                    and (
                        abs(pitch_diff - 5.0) <= 0.45
                        or abs(pitch_diff - 7.0) <= 0.45
                        or abs(pitch_diff - 12.0) <= 0.55
                    )
                )
                v_ok = f0_v[f] and f0_m[f] > 0.0 and (pitch_diff <= max_pitch_dev or subharm_fry_ok)
                artic_ok = step[f] <= max_step_dev or subharm_fry_ok

                if lvl_ok and sbr_ok and harm_ok and v_ok and artic_ok:
                    if not subharm_fry_ok:
                        cur_f0 = 0.75 * cur_f0 + 0.25 * f0_m[f]
                    if dip_run == 0:
                        last_confirmed_f = f + 1
                    else:
                        post_dip_good_run += 1
                        if post_dip_good_run >= min_post_dip_confirm_frames:
                            last_confirmed_f = f + 1
                            dip_run = 0
                            post_dip_good_run = 0
                else:
                    if post_dip_good_run > 0:
                        break
                    dip_run += 1
                    if dip_run > max_micro_dip_frames:
                        break

            prop_e = round(min(t_cap, last_confirmed_f * fs), 3)
            if round(prop_e - e0, 4) >= min_extension_s:
                w.end = prop_e
                w.curve = None
                extensions.append(
                    GeneralizedReleaseExtension(
                        line_idx=li,
                        word_idx=wi,
                        word_text=w.text,
                        is_line_final=is_last,
                        onset_s=round(s0, 3),
                        original_end_s=round(e0, 3),
                        new_end_s=prop_e,
                        extension_s=round(prop_e - e0, 3),
                    )
                )

    return (out, extensions)


def run_phase82_micro_seam_refinement(
    lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    enable_82a_seams: bool = True,
    enable_82b_releases: bool = True,
) -> Phase82MicroSeamResult:
    """Execute Phase 8.2 (`8.2A` corroborated seam/entrance snap + `8.2B` melisma vowel holds)."""
    cur = [ln.model_copy(deep=True) for ln in lines]
    seam_edits: list[IntraPhraseOnsetEdit] = []
    trimmed: list[TrimmedPrecedingRelease] = []
    rel_exts: list[GeneralizedReleaseExtension] = []

    if enable_82a_seams:
        cur, seam_edits, trimmed = apply_phase82a_corroborated_seam_and_entrance_fusion(
            cur,
            full_nano_lines,
            asr_doc,
            window_results,
            profile,
            candidate_windows=candidate_windows,
        )
    if enable_82b_releases:
        cur, rel_exts = apply_phase82b_phoneme_melisma_sustained_releases(
            cur,
            asr_doc,
            profile,
        )

    # Recompute or clear stale review_alt_words deltas if 8.2 converged onto a queued Studio ALT
    for ln in cur:
        if ln.review_alt_words and len(ln.review_alt_words) == len(ln.words):
            max_delta_ms = round(
                max(
                    max(
                        abs(float(aw.start or 0.0) - float(bw.start or 0.0)),
                        abs(float(aw.end or 0.0) - float(bw.end or 0.0)),
                    )
                    * 1000.0
                    for bw, aw in zip(ln.words, ln.review_alt_words, strict=True)
                ),
                1,
            )
            if max_delta_ms < 20.0:
                ln.review_alt_words = None
                ln.review_uncertain = False
                ln.review_reason = None
                ln.review_disagreement_ms = None
            else:
                ln.review_disagreement_ms = max_delta_ms

    lo, bo = count_dual_lane_overlaps(cur)
    if lo > 0 or bo > 0:
        raise DeepcutsError(
            f"Phase 8.2 micro-seam refinement produced intra-lane overlaps: lead={lo}, backing={bo}"
        )

    return Phase82MicroSeamResult(
        lines=cur,
        seam_and_entrance_edits=seam_edits,
        trimmed_preceding_releases=trimmed,
        melisma_release_extensions=rel_exts,
    )
