"""Phase 6.2 — Cross-Encoder Intra-Phrase Boundary Fusion, Generalized Sustained-Vowel Releases,
and Studio `INTRA-PHRASE ALT` Review Surfacing.

Kept strictly isolated in `intra_phrase_fusion.py` (opt-in / non-default until independent audit and
explicit promotion) so that:
1. Active production (`Phase 5.9.1`) behavior and all frozen selector/acoustic cache SHA-256 digests
   (`compute_selector_pipeline_code_sha256`, `compute_acoustic_extraction_code_sha256`) remain 100%
   unchanged.
2. All operations are strictly invariant to editorial vocal-role labels (`word.role`) and editorial
   wrapper punctuation (`(...)`, `[...]`, quotes, trailing commas/question marks), preserving every
   word's `text` and `role` verbatim while clearing stale absolute-time `word.curve` arrays whenever
   a boundary moves.
3. Polyphonic dual-lane lines (`u.end > v.start`) are never flattened.

Three orthogonal, independently ablatable sub-mechanisms:
- **Phase 6.2A (`apply_phase62a_cross_encoder_intraphrase_onsets`):**
  Within entrance-anchored non-polyphonic lines (`|b_w0.start - n_w0.start| <= 0.65s`), uses
  independent **Wav2Vec2-Base-960h CTC** character posteriors + **SwiftF0** breath-floor/pitch-step
  acoustics as a cross-encoder referee whenever **Cohere Transcribe 2.0 Nano** challenges **Qwen3**
  on interior word onsets (`wi >= 1`, `260 ms <= |ns - bs| <= 1,800 ms`), propagating across minimal
  contiguous non-vetoed interior sub-spans `[wa .. wb]`.
- **Phase 6.2B (`apply_phase62b_unbroken_sustained_releases`):**
  Runs *after* `6.2A` so preceding words newly unblocked by right-shifted interior onsets — alongside
  phrase-interior holds before `>= 240 ms` gaps and multi-second line-final holds (`dur <= 6.80s`)
  previously skipped by Phase 5.9A's `0.85s` cap — extend strictly through unbroken `SwiftF0`
  harmonic voicing (`<= 2.6 st` drift, `sbr >= 0.52`, `harm >= 0.48`), never bridging genuine rests.
- **Phase 6.2C (`attach_phase62c_intraphrase_review_alts`):**
  Surfaces sustain-preserved hybrid `INTRA-PHRASE ALT` proposals into Studio's review queue on
  entrance-anchored lines containing `>= 1` un-vetoed interior onset disagreement (`>= 320 ms`)
  where `6.2A` conservatively abstained from unattended auto-application (e.g. vowel/glide/nasal
  initial words with softer CTC spikes), closing Phase 5.9C's `is_majority` + `covered_lines` blind spot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    _ctc_first_char_peak,
    assemble_windowed_nano_lines_with_coverage,
    enrich_nano_line_with_interior_holds,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)


def _ascii_alpha_key(word_text: str) -> str:
    """Return lowercase ASCII alphabetic stem, strictly invariant to punctuation and wrapper parens."""
    return "".join(ch.lower() for ch in word_text if ch.isalpha() and ("a" <= ch.lower() <= "z"))


def _is_polyphonic_line(line: Line) -> bool:
    """Return True if any adjacent words in `line` overlap in time (dual-lane polyphonic)."""
    return any(
        float(u.end or 0.0) > float(v.start or 0.0) + 1e-6
        for u, v in zip(line.words, line.words[1:], strict=False)
    )


def _is_repeated_vocable_line(line: Line) -> bool:
    """Return True if `>= 50%` of words share repeated non-lexical tokens (e.g. `'da da da'`)."""
    toks = [_ascii_alpha_key(w.text) for w in line.words]
    non_empty = [t for t in toks if t]
    if len(non_empty) < 3:
        return False
    return len(set(non_empty)) * 2 <= len(non_empty)


@dataclass(frozen=True)
class IntraPhraseOnsetEdit:
    """Audit record for a single interior word shifted by Phase 6.2A."""

    line_idx: int
    word_idx: int
    word_text: str
    original_start_s: float
    original_end_s: float
    new_start_s: float
    new_end_s: float
    trigger_reason: str


@dataclass(frozen=True)
class GeneralizedReleaseExtension:
    """Audit record for a phrase-interior or multi-second line-final release extension (Phase 6.2B)."""

    line_idx: int
    word_idx: int
    word_text: str
    is_line_final: bool
    onset_s: float
    original_end_s: float
    new_end_s: float
    extension_s: float


@dataclass
class Phase62IntraPhraseFusionResult:
    """Combined output and telemetry for Phase 6.2 (`6.2A` + `6.2B` + `6.2C`)."""

    lines: list[Line]
    onset_edits: list[IntraPhraseOnsetEdit]
    release_extensions: list[GeneralizedReleaseExtension]
    queued_intraphrase_alt_indices: list[int]


def apply_phase62a_cross_encoder_intraphrase_onsets(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    precomputed_window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    min_shift_s: float = 0.26,
    max_shift_s: float = 1.80,
    max_line_entrance_diff_s: float = 0.65,
    max_line_tail_onset_diff_s: float = 2.20,
) -> tuple[list[Line], list[IntraPhraseOnsetEdit]]:
    """Phase 6.2A: Cross-encoder referee intra-phrase onset fusion on `wi >= 1`."""
    out = [ln.model_copy(deep=True) for ln in base_lines]
    if not out or len(out) != len(full_nano_lines) or profile is None:
        return (out, [])

    asr_dict = dict(asr_doc or {})
    raw_chunks = list(asr_dict.get("chunks") or [])
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        full_nano_lines, list(precomputed_window_results or []), base_lines=out
    )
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
    dur_total = float(profile.duration)
    edits: list[IntraPhraseOnsetEdit] = []

    for li, (bln, nln, wln) in enumerate(zip(out, full_nano_lines, w_lns, strict=True)):
        m_words = len(bln.words)
        if m_words < 2 or len(nln.words) != m_words:
            continue
        if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
            continue
        if any(
            bw.start is None or bw.end is None or nw.start is None or nw.end is None
            for bw, nw in zip(bln.words, nln.words, strict=True)
        ):
            continue

        # Onset-based macro-anchor check so sustained line-final vowel holds never disqualify a line
        b_s0, n_s0 = float(bln.words[0].start), float(nln.words[0].start)  # type: ignore[arg-type]
        b_sl, n_sl = float(bln.words[-1].start), float(nln.words[-1].start)  # type: ignore[arg-type]
        if (
            round(abs(b_s0 - n_s0), 4) > max_line_entrance_diff_s
            or round(abs(b_sl - n_sl), 4) > max_line_tail_onset_diff_s
        ):
            continue

        next_line_start = (
            float(out[li + 1].words[0].start)
            if (li + 1 < len(out) and out[li + 1].words and out[li + 1].words[0].start is not None)
            else dur_total
        )

        bridge_vetoed = [False] * m_words
        trigger_reasons: list[str | None] = [None] * m_words

        for wi in range(1, m_words):
            bw, nw = bln.words[wi], nln.words[wi]
            bs, ns, ne = float(bw.start), float(nw.start), float(nw.end)  # type: ignore[arg-type]
            shift_s = round(ns - bs, 4)
            if abs(shift_s) > max_shift_s + 1e-6 or round(ne - ns, 4) < 0.06:
                bridge_vetoed[wi] = True
                continue

            cue = cues[li][wi]
            ws = (
                float(wln.words[wi].start)
                if (li in cov_set and len(wln.words) == m_words and wln.words[wi].start is not None)
                else None
            )

            if cue is not None and round(abs(bs - float(cue)), 4) <= 0.14:
                bridge_vetoed[wi] = True
                continue
            if cue is not None and round(abs(ns - float(cue)), 4) > 0.18:
                bridge_vetoed[wi] = True
                continue
            if ws is not None and round(abs(ns - ws), 4) > 0.16:
                bridge_vetoed[wi] = True
                continue

            fb = min(n_f - 1, max(0, int(profile.frame_at(bs))))
            fn = min(n_f - 1, max(0, int(profile.frame_at(ns))))
            db_b = max(profile.eff_db[max(0, fb - 1) : min(n_f, fb + 2)])
            db_n = max(profile.eff_db[max(0, fn - 1) : min(n_f, fn + 2)])
            if db_n < bfloor + 3.0:
                bridge_vetoed[wi] = True
                continue

            ons_b = max(profile.onset_strength[max(0, fb - 1) : min(n_f, fb + 3)])
            ons_n = max(profile.onset_strength[max(0, fn - 1) : min(n_f, fn + 3)])
            step_b = max(profile.note_step_st[max(0, fb - 1) : min(n_f, fb + 3)])
            step_n = max(profile.note_step_st[max(0, fn - 1) : min(n_f, fn + 3)])

            alpha_key = _ascii_alpha_key(bw.text)
            ctc_b_wide = (
                _ctc_first_char_peak(profile, alpha_key, bs, pre_s=0.06, post_s=0.22)
                if alpha_key
                else 0.0
            )
            ctc_n = (
                _ctc_first_char_peak(profile, alpha_key, ns, pre_s=0.04, post_s=0.16)
                if alpha_key
                else 0.0
            )

            if (ctc_b_wide >= 0.24 and ctc_b_wide >= ctc_n - 0.12) or ctc_b_wide >= 0.42:
                bridge_vetoed[wi] = True
                continue

            # Trigger-level acoustic onset-attack guard and minimum shift threshold
            if db_b >= bfloor + 6.0 and ons_b >= 0.30 and ons_b >= ons_n + 0.12:
                continue
            if abs(shift_s) < min_shift_s - 1e-6 or round(ne - ns, 4) < 0.11:
                continue

            f_lo, f_hi = min(fb, fn), max(fb, fn)
            min_btw = min(profile.eff_db[f_lo : f_hi + 1]) if f_hi > f_lo else db_b

            ok_ctc = (
                ctc_n >= 0.50
                and ctc_b_wide <= 0.08
                and (ctc_n - ctc_b_wide) >= 0.42
                and (
                    shift_s > 0.0
                    or (cue is not None and round(abs(ns - float(cue)), 4) <= 0.08)
                    or (ws is not None and round(abs(ns - ws), 4) <= 0.08)
                )
            )
            ok_silence = (
                shift_s > 0.0
                and (
                    db_b <= bfloor + 1.0
                    or (min_btw <= bfloor - 2.0 and ons_n >= max(0.24, ons_b + 0.14))
                )
                and db_n >= bfloor + 8.0
                and ons_n >= 0.22
            )
            ok_pitch = (
                shift_s > 0.0
                and step_n >= 3.0
                and step_n >= step_b + 1.8
                and (
                    (cue is not None and round(abs(ns - float(cue)), 4) <= 0.08)
                    or (ctc_n >= 0.18 and ctc_b_wide <= 0.04)
                )
            )
            if ok_ctc:
                trigger_reasons[wi] = "ctc_cross_encoder"
            elif ok_silence:
                trigger_reasons[wi] = "silence_breath_starvation"
            elif ok_pitch:
                trigger_reasons[wi] = "pitch_step_corroborated"

        wi = 1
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
                wb += 1
            while (
                wa > 1 and float(nln.words[wa].start) < float(bln.words[wa - 1].start) + 0.08 - 1e-6  # type: ignore[arg-type]
            ):
                wa -= 1

            if any(bridge_vetoed[k] for k in range(wa, wb + 1)):
                wi = wb + 1
                continue

            left_anchor_start = float(bln.words[wa - 1].start)  # type: ignore[arg-type]
            right_bound = (
                float(bln.words[wb + 1].start) - 0.02  # type: ignore[arg-type]
                if (wb + 1 < m_words)
                else (next_line_start - 0.02)
            )
            prop: list[tuple[int, float, float]] = []
            ok_span = True
            prev_t = left_anchor_start + 0.06
            for k in range(wa, wb + 1):
                ks = round(float(nln.words[k].start), 3)  # type: ignore[arg-type]
                ke = round(float(nln.words[k].end), 3)  # type: ignore[arg-type]
                if k == m_words - 1:
                    b_last_e = round(float(bln.words[k].end), 3)  # type: ignore[arg-type]
                    if b_last_e >= ks + 0.08 and b_last_e <= right_bound + 0.02 + 1e-6:
                        ke = max(ke, min(b_last_e, round(next_line_start - 0.02, 3)))
                if ks < prev_t - 1e-6 or ke > right_bound + 1e-6 or round(ke - ks, 4) < 0.05:
                    ok_span = False
                    break
                prop.append((k, ks, ke))
                prev_t = ke
            if not ok_span:
                wi = wb + 1
                continue

            first_ks = prop[0][1]
            if float(bln.words[wa - 1].end) > first_ks - 0.01 + 1e-6:  # type: ignore[arg-type]
                trimmed_e = round(first_ks - 0.02, 3)
                if round(trimmed_e - float(bln.words[wa - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                    wi = wb + 1
                    continue
                bln.words[wa - 1].end = trimmed_e
                bln.words[wa - 1].curve = None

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
                        trigger_reason=trigger_reasons[k] or f"subspan_bridge_from_w{wi + 1}",
                    )
                )
            wi = wb + 1

    return (out, edits)


def apply_phase62b_unbroken_sustained_releases(
    lines: list[Line],
    asr_doc: dict[str, Any] | None,
    profile: Any | None,
    *,
    min_gap_s: float = 0.24,
    min_extension_s: float = 0.18,
    max_initial_dur_s: float = 6.80,
    max_extension_s: float = 2.50,
) -> tuple[list[Line], list[GeneralizedReleaseExtension]]:
    """Phase 6.2B: Extend phrase-interior and multi-second line-final sustained vowel holds strictly
    through unbroken `SwiftF0` harmonic continuity (`0` onset changes, `0` bridging across rests).
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if not out or profile is None:
        return (out, [])

    n_f = int(profile.num_frames)
    fs = float(profile.frame_s)
    bfloor = float(profile.breath_floor_db)
    dur_total = float(profile.duration)
    eff_db: list[float] = profile.eff_db
    sbr_w: list[float] = profile.sbr_weights
    harm: list[float] = profile.harmonicity
    f0_v: list[bool] = profile.f0_voiced
    f0_m: list[float] = profile.f0_midi
    ons: list[float] = profile.onset_strength
    step: list[float] = profile.note_step_st

    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    clean_asr, _ = sanitize_free_transcript_chunks(raw_chunks)
    asr_starts = sorted(float(c["start"]) for c in clean_asr if c.get("start") is not None)
    extensions: list[GeneralizedReleaseExtension] = []

    for li, ln in enumerate(out):
        if not ln.words or _is_polyphonic_line(ln):
            continue
        for wi, w in enumerate(ln.words):
            if w.start is None or w.end is None:
                continue
            s0, e0 = float(w.start), float(w.end)
            is_last = wi == len(ln.words) - 1
            next_w_s = (
                float(ln.words[wi + 1].start)  # type: ignore[arg-type]
                if (not is_last and ln.words[wi + 1].start is not None)
                else (
                    float(out[li + 1].words[0].start)
                    if (
                        li + 1 < len(out)
                        and out[li + 1].words
                        and out[li + 1].words[0].start is not None
                    )
                    else dur_total
                )
            )
            if round(next_w_s - e0, 4) < min_gap_s or round(e0 - s0, 4) > max_initial_dur_s:
                continue

            next_asr_s = next((t for t in asr_starts if t > max(e0 + 0.14, s0 + 0.28)), dur_total)
            t_cap = min(
                dur_total,
                next_w_s - 0.03,
                (next_asr_s - 0.04) if is_last else (next_w_s - 0.03),
                e0 + max_extension_s,
            )
            if round(t_cap - e0, 4) < min_extension_s:
                continue

            fa_tail = int(profile.frame_at(max(s0, e0 - 0.36)))
            fb = max(fa_tail + 1, int(profile.frame_at(e0)))
            f_cap = min(n_f, int(profile.frame_at(t_cap)))
            if fb >= f_cap:
                continue

            # Must be actively voiced RIGHT at the current cutoff (never jump across a silent rest!)
            chk_lo = max(fa_tail, fb - 2)
            chk_hi = min(n_f, fb + 1)
            if not any(f0_v[f] and eff_db[f] >= bfloor + 5.0 for f in range(chk_lo, chk_hi)):
                continue

            seed_hi = min(f_cap, max(fa_tail + 6, fb))
            ref_dbs = eff_db[fa_tail:seed_hi]
            ref_f0s = [f0_m[f] for f in range(fa_tail, seed_hi) if f0_v[f] and f0_m[f] > 0.0]
            if not ref_dbs or not ref_f0s or max(ref_dbs) <= bfloor + 6.0:
                continue

            tail_peak_db = max(ref_dbs)
            cur_f0 = sorted(ref_f0s)[len(ref_f0s) // 2]
            last_good_f = fb
            bad_run = 0

            for f in range(fb, f_cap):
                lvl_ok = eff_db[f] >= max(bfloor + 4.5, tail_peak_db - 12.0)
                sbr_ok = sbr_w[f] >= 0.52
                harm_ok = harm[f] >= 0.48
                v_ok = f0_v[f] and f0_m[f] > 0.0 and abs(f0_m[f] - cur_f0) <= 2.6
                artic_ok = True if is_last else (ons[f] < 0.28 and step[f] <= 2.4)
                if lvl_ok and sbr_ok and harm_ok and v_ok and artic_ok:
                    cur_f0 = 0.85 * cur_f0 + 0.15 * f0_m[f]
                    last_good_f = f + 1
                    bad_run = 0
                elif is_last and lvl_ok and sbr_ok and bad_run < 1:
                    bad_run += 1
                else:
                    break

            prop_e = round(min(t_cap, last_good_f * fs), 3)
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


def attach_phase62c_intraphrase_review_alts(
    lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    precomputed_window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    min_disagreement_ms: float = 350.0,
    max_line_entrance_diff_s: float = 0.65,
) -> tuple[list[Line], list[int]]:
    """Phase 6.2C: Surface sustain-preserved `INTRA-PHRASE ALT` review proposals in Studio on
    non-queued entrance-anchored lines where `>= 1` interior word (`wi >= 1`) has an un-vetoed
    corroborated disagreement (`>= min_disagreement_ms`) that `6.2A` conservatively left for human ear.
    Does NOT modify primary timestamps (`0` autonomous timing changes).
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if not out or len(out) != len(full_nano_lines) or profile is None:
        return (out, [])

    asr_dict = dict(asr_doc or {})
    raw_chunks = list(asr_dict.get("chunks") or [])
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        full_nano_lines, list(precomputed_window_results or []), base_lines=out
    )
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
    dur_total = float(profile.duration)
    min_s = round(min_disagreement_ms / 1000.0, 4)
    queued_idxs: list[int] = []

    for li, (bln, nln, wln) in enumerate(zip(out, full_nano_lines, w_lns, strict=True)):
        if bln.review_alt_words or len(bln.words) < 2 or len(nln.words) != len(bln.words):
            continue
        if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
            continue
        if any(
            bw.start is None or bw.end is None or nw.start is None or nw.end is None
            for bw, nw in zip(bln.words, nln.words, strict=True)
        ):
            continue

        b_s0, n_s0 = float(bln.words[0].start), float(nln.words[0].start)  # type: ignore[arg-type]
        if round(abs(b_s0 - n_s0), 4) > max_line_entrance_diff_s:
            continue

        prev_lim = (
            float(out[li - 1].words[-1].end)
            if (li > 0 and out[li - 1].words and out[li - 1].words[-1].end is not None)
            else 0.0
        )
        next_lim = (
            float(out[li + 1].words[0].start)
            if (li + 1 < len(out) and out[li + 1].words and out[li + 1].words[0].start is not None)
            else dur_total
        )

        max_interior_shift_ms = 0.0
        has_supported_interior = False
        line_vetoed = False

        for wi in range(1, len(bln.words)):
            bw, nw = bln.words[wi], nln.words[wi]
            bs, ns, ne = float(bw.start), float(nw.start), float(nw.end)  # type: ignore[arg-type]
            diff_s = round(abs(ns - bs), 4)
            if diff_s < min_s:
                continue
            if diff_s > 2.20 or round(ne - ns, 4) < 0.08:
                line_vetoed = True
                break

            alpha_key = _ascii_alpha_key(bw.text)
            ctc_b_wide = (
                _ctc_first_char_peak(profile, alpha_key, bs, pre_s=0.06, post_s=0.22)
                if alpha_key
                else 0.0
            )
            ctc_n = (
                _ctc_first_char_peak(profile, alpha_key, ns, pre_s=0.04, post_s=0.16)
                if alpha_key
                else 0.0
            )
            if ctc_b_wide >= 0.40 and ctc_b_wide >= ctc_n + 0.15:
                continue

            cue = cues[li][wi]
            ws = (
                float(wln.words[wi].start)
                if (
                    li in cov_set
                    and len(wln.words) == len(bln.words)
                    and wln.words[wi].start is not None
                )
                else None
            )
            if cue is not None and round(abs(bs - float(cue)), 4) <= 0.12:
                continue

            fn = min(n_f - 1, max(0, int(profile.frame_at(ns))))
            fb = min(n_f - 1, max(0, int(profile.frame_at(bs))))
            db_n = max(profile.eff_db[max(0, fn - 1) : min(n_f, fn + 2)])
            if db_n < bfloor + 4.0:
                continue

            f_lo, f_hi = min(fb, fn), max(fb, fn)
            min_btw = min(profile.eff_db[f_lo : f_hi + 1]) if f_hi > f_lo else db_n
            step_n = max(profile.note_step_st[max(0, fn - 1) : min(n_f, fn + 3)])

            corroborated = (
                (cue is not None and round(abs(ns - float(cue)), 4) <= 0.12)
                or (ws is not None and round(abs(ns - ws), 4) <= 0.12)
                or (ns > bs and (min_btw <= bfloor + 1.0 or step_n >= 2.5))
            )
            if corroborated:
                has_supported_interior = True
                max_interior_shift_ms = max(max_interior_shift_ms, round(diff_s * 1000.0, 1))

        if not has_supported_interior or line_vetoed:
            continue

        # Construct sustain-preserved hybrid ALT line (keep W1 base start, adopt interior Nano starts + interior/final sustained holds)
        enriched_nano, _, _ = enrich_nano_line_with_interior_holds(nln, profile)
        alt_line_list, _ = apply_phase62b_unbroken_sustained_releases(
            [enriched_nano], asr_doc, profile
        )
        alt_ln = alt_line_list[0]
        prop_pairs = [(float(w.start), float(w.end)) for w in alt_ln.words]  # type: ignore[arg-type]
        # Anchor W1 start to base W1 start when W1 agreed within 200ms, and preserve sustained final release
        if abs(b_s0 - prop_pairs[0][0]) <= 0.20 and b_s0 + 0.05 <= prop_pairs[0][1]:
            prop_pairs[0] = (round(b_s0, 3), prop_pairs[0][1])
        b_last_end = float(bln.words[-1].end)  # type: ignore[arg-type]
        if (
            b_last_end >= prop_pairs[-1][0] + 0.05
            and b_last_end <= next_lim - 0.01 + 1e-6
            and b_last_end > prop_pairs[-1][1]
        ):
            prop_pairs[-1] = (prop_pairs[-1][0], round(b_last_end, 3))

        if prop_pairs[0][0] < prev_lim - 1e-6 or prop_pairs[-1][1] > next_lim + 1e-6:
            continue
        if any(e - s < 0.04 - 1e-6 for s, e in prop_pairs):
            continue
        if any(u[1] > v[0] + 1e-6 for u, v in zip(prop_pairs, prop_pairs[1:], strict=False)):
            continue

        bln.review_uncertain = True
        bln.review_reason = "INTRA-PHRASE ALT"
        bln.review_disagreement_ms = max_interior_shift_ms
        bln.review_alt_words = [
            Word(
                text=bw.text,
                start=round(ps, 3),
                end=round(pe, 3),
                role=bw.role,
            )
            for bw, (ps, pe) in zip(bln.words, prop_pairs, strict=True)
        ]
        queued_idxs.append(li)

    return (out, queued_idxs)


def run_phase62_intraphrase_fusion(
    phase591_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    precomputed_window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    enable_62a_onsets: bool = True,
    enable_62b_releases: bool = True,
    enable_62c_review_queue: bool = True,
) -> Phase62IntraPhraseFusionResult:
    """Execute opt-in Phase 6.2 (`6.2A` -> `6.2B` -> `6.2C`) on top of canonical Phase 5.9.1 output,
    verifying zero intra-lane overlaps before returning.
    """
    cur_lines = [ln.model_copy(deep=True) for ln in phase591_lines]
    onset_edits: list[IntraPhraseOnsetEdit] = []
    rel_exts: list[GeneralizedReleaseExtension] = []
    queued_idxs: list[int] = []

    if enable_62a_onsets:
        cur_lines, onset_edits = apply_phase62a_cross_encoder_intraphrase_onsets(
            cur_lines,
            full_nano_lines,
            asr_doc,
            precomputed_window_results,
            profile,
        )

    if enable_62b_releases:
        cur_lines, rel_exts = apply_phase62b_unbroken_sustained_releases(
            cur_lines,
            asr_doc,
            profile,
        )

    if enable_62c_review_queue:
        cur_lines, queued_idxs = attach_phase62c_intraphrase_review_alts(
            cur_lines,
            full_nano_lines,
            asr_doc,
            precomputed_window_results,
            profile,
        )

    lo, bo = count_dual_lane_overlaps(cur_lines)
    if lo > 0 or bo > 0:
        raise DeepcutsError(
            f"Phase 6.2 intra-phrase fusion produced intra-lane overlaps: lead={lo}, backing={bo}"
        )

    return Phase62IntraPhraseFusionResult(
        lines=cur_lines,
        onset_edits=onset_edits,
        release_extensions=rel_exts,
        queued_intraphrase_alt_indices=queued_idxs,
    )
