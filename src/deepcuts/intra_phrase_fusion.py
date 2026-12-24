"""Phase 6.2.1 — Hardened Cross-Encoder Intra-Phrase Boundary Fusion (`6.2.1A`), Experimental
Phonetic/ASR-Guarded Sustained-Vowel Releases (`6.2.1B`), and Surgical Sub-Span Studio
`INTRA-PHRASE ALT` Proposals (`6.2.1C`).

Kept strictly isolated in `intra_phrase_fusion.py` (opt-in / non-default while `Phase 5.9.1` remains
the active production reference for unseen songs `#15–#17`) so that:
1. Active production (`Phase 5.9.1`) behavior and all frozen selector/acoustic cache SHA-256 digests
   (`compute_selector_pipeline_code_sha256`, `compute_acoustic_extraction_code_sha256`) remain 100%
   unchanged.
2. Benchmark and production share identical window-evidence selection (`select_phase62_disagreement_windows`),
   and unexecuted disputed-island windows are treated as unknown evidence rather than clean clearance.
3. Normalized token identity, finite in-range timestamps, positive durations, and lane monotonicity
   are validated before any frame or CTC lookup (`NaN` / token-mismatch safe).
4. Connected neighbor shifts split before uncorroborated strong acoustic attacks rather than
   dragging protected neighbors, and any trimmed preceding release is explicitly logged.
5. `6.2.1B` enforces next-ASR-token caps and articulation/changepoint continuity across both
   phrase-interior and line-final words (retained as an experimental arm separate from `6.2.1A`).
6. `6.2.1C` builds surgical sub-span `INTRA-PHRASE ALT` proposals that never override another word's
   CTC/ASR veto, leave unaffected words identical to baseline, and record the true maximum boundary
   movement (`max(|Δstart|, |Δend|)`) in `review_disagreement_ms`.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from deepcuts.coarse_phrase import compute_word_synchronous_ctc_posterior
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    _ctc_first_char_peak,
    assemble_windowed_nano_lines_with_coverage,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)


def _ascii_alpha_key(word_text: str) -> str:
    """Return lowercase ASCII alphabetic stem, strictly invariant to punctuation and wrapper parens."""
    return "".join(ch.lower() for ch in word_text if ch.isalpha() and ("a" <= ch.lower() <= "z"))


def _normalized_token_identity(word_text: str) -> str:
    """Return punctuation/wrapper-invariant lowercase alphanumeric/Unicode letter stem for parity checks."""
    norm = unicodedata.normalize("NFKC", word_text)
    return "".join(ch.lower() for ch in norm if ch.isalnum())


def _is_finite_valid_span(start: float | None, end: float | None, max_time_s: float) -> bool:
    if start is None or end is None:
        return False
    s, e = float(start), float(end)
    if not (math.isfinite(s) and math.isfinite(e)):
        return False
    return -1e-6 <= s < e <= max_time_s + 2.0


def _count_explicit_lane_finite_overlaps(
    lines: list[Line],
    tol_s: float = 1e-4,
) -> tuple[int, int]:
    """Count all-pairs same-lane overlaps `(lane0_overlaps, lane1_overlaps)` across the whole song
    using ONLY explicit `Word.acoustic_lane` (`1` vs default `0`), skipping partial/non-finite
    (`None`/`NaN`/`Inf` or `end <= start`) spans and ignoring editorial parentheses, `role`, and `audio_route`.
    """
    spans_by_lane: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    for ln in lines:
        for w in ln.words:
            if w.start is None or w.end is None:
                continue
            s, e = float(w.start), float(w.end)
            if not (math.isfinite(s) and math.isfinite(e)) or e <= s:
                continue
            lane = 1 if getattr(w, "acoustic_lane", None) == 1 else 0
            spans_by_lane[lane].append((s, e))

    counts = [0, 0]
    for lane_idx in (0, 1):
        sp = spans_by_lane[lane_idx]
        m = len(sp)
        if m <= 1:
            continue
        arr = np.asarray(sp, dtype=np.float64)
        s_arr = arr[:, 0]
        e_arr = arr[:, 1]
        tri_p, tri_q = np.triu_indices(m, k=1)
        collides = (e_arr[tri_p] > s_arr[tri_q] + tol_s) | (
            np.minimum(e_arr[tri_p], e_arr[tri_q]) > np.maximum(s_arr[tri_p], s_arr[tri_q]) + tol_s
        )
        counts[lane_idx] = int(np.count_nonzero(collides))
    return (counts[0], counts[1])


def _explicit_lane_overlaps_non_enlarging_ms(
    before_lines: list[Line],
    after_lines: list[Line],
) -> bool:
    """Verify all-pairs integer-ms directional and physical same-lane overlap non-enlargement."""
    if len(before_lines) != len(after_lines):
        return False
    lane_before_ms: tuple[list[tuple[int, int, bool]], list[tuple[int, int, bool]]] = ([], [])
    lane_after_ms: tuple[list[tuple[int, int, bool]], list[tuple[int, int, bool]]] = ([], [])

    for bln, aln in zip(before_lines, after_lines, strict=True):
        if len(bln.words) != len(aln.words):
            return False
        for bw, aw in zip(bln.words, aln.words, strict=True):
            b_ok = (
                bw.start is not None
                and bw.end is not None
                and math.isfinite(float(bw.start))
                and math.isfinite(float(bw.end))
                and float(bw.end) > float(bw.start)
            )
            a_ok = (
                aw.start is not None
                and aw.end is not None
                and math.isfinite(float(aw.start))
                and math.isfinite(float(aw.end))
                and float(aw.end) > float(aw.start)
            )
            if not a_ok:
                if b_ok:
                    return False
                continue
            assert aw.start is not None and aw.end is not None
            ns_ms = int(round(float(aw.start) * 1000.0))
            ne_ms = int(round(float(aw.end) * 1000.0))
            changed = (bw.start != aw.start) or (bw.end != aw.end)
            if changed and ne_ms <= ns_ms:
                return False
            if b_ok:
                assert bw.start is not None and bw.end is not None
                bs_ms = int(round(float(bw.start) * 1000.0))
                be_ms = int(round(float(bw.end) * 1000.0))
            else:
                bs_ms, be_ms = ns_ms, ns_ms
            lane = 1 if getattr(aw, "acoustic_lane", None) == 1 else 0
            lane_before_ms[lane].append((bs_ms, be_ms, b_ok))
            lane_after_ms[lane].append((ns_ms, ne_ms, a_ok))

    for lane_idx in (0, 1):
        b_list = lane_before_ms[lane_idx]
        a_list = lane_after_ms[lane_idx]
        m = len(a_list)
        if m <= 1:
            continue
        b_arr = np.asarray([(x[0], x[1]) for x in b_list], dtype=np.int64)
        b_valid = np.asarray([x[2] for x in b_list], dtype=bool)
        a_arr = np.asarray([(x[0], x[1]) for x in a_list], dtype=np.int64)
        tri_p, tri_q = np.triu_indices(m, k=1)
        both_b_valid = b_valid[tri_p] & b_valid[tri_q]

        old_dir = np.where(both_b_valid, np.maximum(0, b_arr[tri_p, 1] - b_arr[tri_q, 0]), 0)
        new_dir = np.maximum(0, a_arr[tri_p, 1] - a_arr[tri_q, 0])
        if np.any(new_dir > old_dir):
            return False

        old_phys = np.where(
            both_b_valid,
            np.maximum(
                0,
                np.minimum(b_arr[tri_p, 1], b_arr[tri_q, 1])
                - np.maximum(b_arr[tri_p, 0], b_arr[tri_q, 0]),
            ),
            0,
        )
        new_phys = np.maximum(
            0,
            np.minimum(a_arr[tri_p, 1], a_arr[tri_q, 1])
            - np.maximum(a_arr[tri_p, 0], a_arr[tri_q, 0]),
        )
        if np.any(new_phys > old_phys):
            return False
    return True


def _prefilter_finite_asr_chunks(raw_chunks: list[Any]) -> list[dict[str, Any]]:
    """Normalize and retain only ASR chunks with finite numeric start timestamps.

    Supports both Cohere (`{"start": s, "end": e}`) and HuggingFace (`{"timestamp": [s, e]}`)
    chunk payloads while discarding open-ended or corrupt `[None, None]` / `NaN` entries before
    downstream `extract_unambiguous_asr_cues_for_lines` parsing.
    """
    out: list[dict[str, Any]] = []
    for raw in raw_chunks:
        if not isinstance(raw, dict):
            continue
        s_raw = raw.get("start")
        e_raw = raw.get("end")
        ts = raw.get("timestamp")
        if s_raw is None and isinstance(ts, (list, tuple)) and len(ts) >= 1:
            s_raw = ts[0]
            if e_raw is None and len(ts) >= 2:
                e_raw = ts[1]
        if s_raw is None or isinstance(s_raw, bool):
            continue
        try:
            s_val = float(s_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(s_val):
            continue
        item = dict(raw)
        item["start"] = s_val
        if e_raw is not None and not isinstance(e_raw, bool):
            try:
                e_val = float(e_raw)
                item["end"] = e_val if math.isfinite(e_val) else s_val
            except (TypeError, ValueError):
                item.pop("end", None)
        else:
            item.pop("end", None)
        out.append(item)
    return out


def _lines_have_valid_matching_words(base_ln: Line, nano_ln: Line, max_time_s: float) -> bool:
    """Verify word-count parity, normalized token parity, finite in-range bounds, and nano monotonicity."""
    if len(base_ln.words) < 2 or len(base_ln.words) != len(nano_ln.words):
        return False
    prev_nano_e = -1.0
    for bw, nw in zip(base_ln.words, nano_ln.words, strict=True):
        if _normalized_token_identity(bw.text) != _normalized_token_identity(nw.text):
            return False
        if not _is_finite_valid_span(bw.start, bw.end, max_time_s):
            return False
        if not _is_finite_valid_span(nw.start, nw.end, max_time_s):
            return False
        ns, ne = float(nw.start), float(nw.end)  # type: ignore[arg-type]
        if ns < prev_nano_e - 1e-4:
            return False
        prev_nano_e = ne
    return True


def _is_polyphonic_line(line: Line) -> bool:
    """Return True if any adjacent words in `line` overlap in time (dual-lane polyphonic)."""
    for u, v in zip(line.words, line.words[1:], strict=False):
        if u.end is None or v.start is None:
            continue
        ue, vs = float(u.end), float(v.start)
        if not (math.isfinite(ue) and math.isfinite(vs)):
            return True
        if ue > vs + 1e-6:
            return True
    return False


def _is_repeated_vocable_line(line: Line) -> bool:
    """Return True if `>= 50%` of words share repeated non-lexical tokens (e.g. `'da da da'`)."""
    toks = [_ascii_alpha_key(w.text) for w in line.words]
    non_empty = [t for t in toks if t]
    if len(non_empty) < 3:
        return False
    return len(set(non_empty)) * 2 <= len(non_empty)


_COMMON_NONLEXICAL_VOCABLES = frozenset(
    {
        "ah",
        "aha",
        "ahah",
        "oh",
        "oho",
        "ooh",
        "uh",
        "uhh",
        "mm",
        "hmm",
        "hm",
        "na",
        "nana",
        "nanana",
        "la",
        "lala",
        "da",
        "dada",
        "dadada",
        "woah",
        "woahoh",
        "whoa",
    }
)


def _is_vocable_token(word_text: str) -> bool:
    return _ascii_alpha_key(word_text) in _COMMON_NONLEXICAL_VOCABLES


def _is_same_or_part_asr_word(word_key: str, chunk_key: str) -> bool:
    """Return True when an ASR chunk represents the same word or a `>=3`-letter sub-syllable of it."""
    if not word_key or not chunk_key:
        return False
    if word_key == chunk_key:
        return True
    return len(chunk_key) >= 3 and (chunk_key in word_key or word_key in chunk_key)


def _phonetic_compatible_hold_chars(word_key: str) -> set[str]:
    """Return Wav2Vec2 CTC characters compatible with holding a vowel/sonorant of `word_key`."""
    compat = set(word_key)
    if compat & {"a", "e", "i", "y"}:
        compat |= {"a", "e", "i", "y"}
    if compat & {"o", "u", "w"}:
        compat |= {"o", "u", "w", "a"}
    return compat


@dataclass(frozen=True)
class IntraPhraseOnsetEdit:
    """Audit record for a single interior word shifted by Phase 6.2.1A."""

    line_idx: int
    word_idx: int
    word_text: str
    original_start_s: float
    original_end_s: float
    new_start_s: float
    new_end_s: float
    trigger_reason: str


@dataclass(frozen=True)
class TrimmedPrecedingRelease:
    """Audit record when shifting `wa` earlier trims `wa - 1`'s release end."""

    line_idx: int
    word_idx: int
    word_text: str
    original_end_s: float
    trimmed_end_s: float
    caused_by_word_idx: int


@dataclass(frozen=True)
class GeneralizedReleaseExtension:
    """Audit record for a phrase-interior or multi-second line-final release extension (Phase 6.2.1B)."""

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
    """Combined output and telemetry for Phase 6.2.1 (`6.2.1A` + `6.2.1B` + `6.2.1C`)."""

    lines: list[Line]
    onset_edits: list[IntraPhraseOnsetEdit]
    trimmed_preceding_releases: list[TrimmedPrecedingRelease]
    release_extensions: list[GeneralizedReleaseExtension]
    queued_intraphrase_alt_indices: list[int]
    selected_window_ids: list[str]


def select_phase62_disagreement_windows(
    candidate_windows: list[dict[str, Any]] | None,
    base_lines: list[Line],
    full_nano_lines: list[Line],
    *,
    profile: Any | None = None,
    asr_doc: dict[str, Any] | None = None,
    min_shift_s: float = 0.26,
    max_shift_s: float = 1.80,
    max_line_entrance_diff_s: float = 0.65,
    max_line_tail_onset_diff_s: float = 2.20,
    enable_622_early_seams: bool = False,
) -> list[dict[str, Any]]:
    """Select candidate disputed-island windows intersecting lines eligible for Phase 6.2.1A
    (and optional Phase 6.2.2 when `enable_622_early_seams=True`) so online production
    (`window_runner`) and offline benchmarks share identical window budgets.

    When `profile` is provided, pre-evaluates `6.2.1A`'s label-free acoustic/CTC triggers with
    empty window results so only windows covering real candidate edits are requested.
    """
    wins = list(candidate_windows or [])
    if not wins or not base_lines or len(base_lines) != len(full_nano_lines):
        return []

    eligible_lines: set[int] = set()
    if profile is not None:
        after_a, pre_edits = apply_phase62a_cross_encoder_intraphrase_onsets(
            base_lines,
            full_nano_lines,
            asr_doc,
            [],
            profile,
            candidate_windows=None,
            min_shift_s=min_shift_s,
            max_shift_s=max_shift_s,
            max_line_entrance_diff_s=max_line_entrance_diff_s,
            max_line_tail_onset_diff_s=max_line_tail_onset_diff_s,
        )
        eligible_lines = {ed.line_idx for ed in pre_edits}
        if enable_622_early_seams:
            _, pre_622, _ = apply_phase622_early_onset_and_seam_fusion(
                after_a,
                full_nano_lines,
                asr_doc,
                [],
                profile,
                candidate_windows=None,
                include_windowless_candidates_for_selection=True,
            )
            eligible_lines |= {ed.line_idx for ed in pre_622}
    else:
        max_t = 36000.0
        for li, (bln, nln) in enumerate(zip(base_lines, full_nano_lines, strict=True)):
            if not _lines_have_valid_matching_words(bln, nln, max_t):
                continue
            if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
                continue
            b_s0, n_s0 = float(bln.words[0].start), float(nln.words[0].start)  # type: ignore[arg-type]
            b_sl, n_sl = float(bln.words[-1].start), float(nln.words[-1].start)  # type: ignore[arg-type]
            if (
                round(abs(b_s0 - n_s0), 4) > max_line_entrance_diff_s
                or round(abs(b_sl - n_sl), 4) > max_line_tail_onset_diff_s
            ):
                continue
            for wi in range(1, len(bln.words)):
                bs = float(bln.words[wi].start)  # type: ignore[arg-type]
                ns = float(nln.words[wi].start)  # type: ignore[arg-type]
                if min_shift_s - 1e-6 <= round(abs(ns - bs), 4) <= max_shift_s + 1e-6:
                    eligible_lines.add(li)
                    break

    if not eligible_lines:
        return []

    selected: list[dict[str, Any]] = []
    for w in wins:
        la = int(w.get("line_start_idx", -1))
        lb = int(w.get("line_end_idx", -1))
        if any(la <= li <= lb for li in eligible_lines):
            selected.append(w)
    return selected


def _window_result_matches_spec(res: dict[str, Any], spec: dict[str, Any]) -> bool:
    """Verify a cached window result matches `spec`'s content binding SHA, line range, bounds, and model."""
    spec_sha = spec.get("cache_binding_sha256")
    res_sha = res.get("cache_binding_sha256")
    if spec_sha and res_sha != spec_sha:
        return False
    if res_sha and spec_sha and res_sha != spec_sha:
        return False
    spec_model = spec.get("model_id")
    res_model = res.get("model_id")
    if spec_model and str(res_model or "") != str(spec_model):
        return False
    for idx_k in ("line_start_idx", "line_end_idx"):
        if idx_k in spec and (idx_k not in res or int(res[idx_k]) != int(spec[idx_k])):
            return False
    for bound_k in ("window_start_s", "window_end_s"):
        if bound_k in spec and spec[bound_k] is not None:
            rv = res.get(bound_k)
            if rv is None or not math.isfinite(float(rv)):
                return False
            if abs(float(rv) - float(spec[bound_k])) > 1e-3:
                return False
    return True


def _filter_bound_window_results(
    candidate_windows: list[dict[str, Any]] | None,
    window_results: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Filter `window_results` against `candidate_windows` when specs are supplied so stale or
    mismatched `cache_binding_sha256` / `window_start_s` / `window_end_s` entries never suppress
    `window_runner` or pollute intra-phrase evidence.
    """
    wins = list(window_results or [])
    if candidate_windows is None:
        return wins
    spec_by_id = {str(w.get("window_id", "")): w for w in candidate_windows if w.get("window_id")}
    valid: list[dict[str, Any]] = []
    for res in wins:
        if not isinstance(res, dict):
            continue
        wid = str(res.get("window_id", ""))
        if not wid or wid not in spec_by_id:
            continue
        if _window_result_matches_spec(res, spec_by_id[wid]):
            valid.append(res)
    return valid


def _unexecuted_window_covered_lines(
    candidate_windows: list[dict[str, Any]] | None,
    executed_windows: list[dict[str, Any]] | None,
) -> set[int]:
    """Return line indices covered by an available `candidate_window` that was NOT executed.
    An absent window on a disputed island is unknown evidence, never positive confirmation.
    """
    if not candidate_windows:
        return set()
    exec_ids = {str(w.get("window_id", "")) for w in (executed_windows or [])}
    missing_lines: set[int] = set()
    for w in candidate_windows:
        wid = str(w.get("window_id", ""))
        if wid and wid not in exec_ids:
            la = int(w.get("line_start_idx", -1))
            lb = int(w.get("line_end_idx", -1))
            for li in range(max(0, la), lb + 1):
                missing_lines.add(li)
    return missing_lines


def apply_phase62a_cross_encoder_intraphrase_onsets(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    precomputed_window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    min_shift_s: float = 0.26,
    max_shift_s: float = 1.80,
    max_line_entrance_diff_s: float = 0.65,
    max_line_tail_onset_diff_s: float = 2.20,
    return_trimmed_releases: bool = False,
) -> (
    tuple[list[Line], list[IntraPhraseOnsetEdit]]
    | tuple[list[Line], list[IntraPhraseOnsetEdit], list[TrimmedPrecedingRelease]]
):
    """Phase 6.2.1A: Hardened cross-encoder referee intra-phrase onset fusion on `wi >= 1`."""
    out = [ln.model_copy(deep=True) for ln in base_lines]
    if not out or len(out) != len(full_nano_lines) or profile is None:
        return (out, [], []) if return_trimmed_releases else (out, [])

    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return (out, [], []) if return_trimmed_releases else (out, [])
    raw_nf_a = int(getattr(profile, "num_frames", 0) or 0)
    eff_a = getattr(profile, "eff_db", None)
    ons_a = getattr(profile, "onset_strength", None)
    step_a = getattr(profile, "note_step_st", None)
    if raw_nf_a <= 0 or not eff_a or not ons_a or not step_a:
        return (out, [], []) if return_trimmed_releases else (out, [])

    exec_wins = _filter_bound_window_results(candidate_windows, precomputed_window_results)
    unknown_win_lines = _unexecuted_window_covered_lines(candidate_windows, exec_wins)

    asr_dict = dict(asr_doc or {})
    raw_chunks = _prefilter_finite_asr_chunks(list(asr_dict.get("chunks") or []))
    # Sanitize valid lines only before passing to window assembler
    safe_nano_for_win = [
        nln if _lines_have_valid_matching_words(bln, nln, dur_total) else bln.model_copy(deep=True)
        for bln, nln in zip(out, full_nano_lines, strict=True)
    ]
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        safe_nano_for_win, exec_wins, base_lines=out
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

    n_f = min(raw_nf_a, len(eff_a), len(ons_a), len(step_a))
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
        b_e0, n_e0 = float(bln.words[0].end), float(nln.words[0].end)  # type: ignore[arg-type]
        b_sl, n_sl = float(bln.words[-1].start), float(nln.words[-1].start)  # type: ignore[arg-type]
        missing_win_evidence = li in unknown_win_lines

        # CTC-corroborated opening-word tail-release (`wi == 0`):
        # When Qwen3 stretches a line's first word backward onto the previous line's sustained
        # vowel tail (`n_s0 - b_s0 in [0.35s, max_shift_s]`) while pushing an interior word
        # slightly late (causing Phase 5.9B's `all(|d| <= 350ms)` check to abstain even though
        # the line is not a whole-line forward shift), release W0's premature tail-grab when
        # Wav2Vec2 CTC first-char evidence decisively supports `n_s0` (`>= 0.50` vs `<= 0.08`)
        # and windowed Nano or verbatim ASR corroborates `n_s0`.
        shift_0 = round(n_s0 - b_s0, 4)
        if (
            0.35 - 1e-6 <= shift_0 <= max_shift_s + 1e-6
            and round(abs(b_sl - n_sl), 4) <= max_line_tail_onset_diff_s
            and round(n_e0 - n_s0, 4) >= 0.08
            and round(b_e0 - n_s0, 4) >= 0.08
        ):
            prev_line_end = (
                float(out[li - 1].words[-1].end)
                if (
                    li > 0
                    and out[li - 1].words
                    and _is_finite_valid_span(
                        out[li - 1].words[-1].start, out[li - 1].words[-1].end, dur_total
                    )
                )
                else 0.0
            )
            fwd_interior = sum(
                1
                for j in range(1, m_words)
                if float(nln.words[j].start) - float(bln.words[j].start) >= 0.35  # type: ignore[arg-type]
            )
            is_whole_line_fwd = m_words >= 2 and (fwd_interior * 2 >= m_words)
            if not is_whole_line_fwd and round(n_s0, 3) >= round(prev_line_end, 3) - 1e-6:
                cue0_raw = cues[li][0]
                cue0 = (
                    float(cue0_raw)
                    if (cue0_raw is not None and math.isfinite(float(cue0_raw)))
                    else None
                )
                ws0_raw = (
                    wln.words[0].start if (li in cov_set and len(wln.words) == m_words) else None
                )
                ws0 = (
                    float(ws0_raw)
                    if (ws0_raw is not None and math.isfinite(float(ws0_raw)))
                    else None
                )
                win_or_cue_ok = (
                    (ws0 is not None and round(abs(n_s0 - ws0), 4) <= 0.15)
                    or (
                        not missing_win_evidence
                        and cue0 is not None
                        and round(abs(n_s0 - cue0), 4) <= 0.12
                    )
                    or (candidate_windows is None and not exec_wins)
                )
                cue_consistent = cue0 is None or (
                    round(abs(b_s0 - cue0), 4) > 0.16 and round(abs(n_s0 - cue0), 4) <= 0.18
                )
                win_consistent = ws0 is None or round(abs(n_s0 - ws0), 4) <= 0.15
                if win_or_cue_ok and cue_consistent and win_consistent:
                    fb0 = min(n_f - 1, max(0, int(profile.frame_at(b_s0))))
                    fn0 = min(n_f - 1, max(0, int(profile.frame_at(n_s0))))
                    db_b0 = max(profile.eff_db[max(0, fb0 - 1) : min(n_f, fb0 + 2)])
                    db_n0 = max(profile.eff_db[max(0, fn0 - 1) : min(n_f, fn0 + 2)])
                    ons_b0 = max(profile.onset_strength[max(0, fb0 - 1) : min(n_f, fb0 + 3)])
                    ons_n0 = max(profile.onset_strength[max(0, fn0 - 1) : min(n_f, fn0 + 3)])
                    strong_base_0 = (
                        db_b0 >= bfloor + 6.0 and ons_b0 >= 0.30 and ons_b0 >= ons_n0 + 0.12
                    )
                    akey0 = _ascii_alpha_key(bln.words[0].text)
                    ctc_b0 = (
                        _ctc_first_char_peak(profile, akey0, b_s0, pre_s=0.06, post_s=0.22)
                        if akey0
                        else 0.0
                    )
                    ctc_n0 = (
                        _ctc_first_char_peak(profile, akey0, n_s0, pre_s=0.06, post_s=0.20)
                        if akey0
                        else 0.0
                    )
                    if (
                        not strong_base_0
                        and db_n0 >= bfloor + 3.0
                        and ctc_n0 >= 0.50
                        and ctc_b0 <= 0.08
                        and (ctc_n0 - ctc_b0) >= 0.42
                    ):
                        old_s0 = round(b_s0, 3)
                        old_e0 = round(b_e0, 3)
                        new_s0 = round(n_s0, 3)
                        bln.words[0].start = new_s0
                        bln.words[0].curve = None
                        b_s0 = new_s0
                        edits.append(
                            IntraPhraseOnsetEdit(
                                line_idx=li,
                                word_idx=0,
                                word_text=bln.words[0].text,
                                original_start_s=old_s0,
                                original_end_s=old_e0,
                                new_start_s=new_s0,
                                new_end_s=old_e0,
                                trigger_reason="ctc_opening_tail_release",
                            )
                        )
                        # Benchmark accounting note (Item 7): `ctc_opening_tail_release` fired 0 times
                        # across Internal-17 (3,180 matched / 3,396 ref words) and Jamendo-20 (+0/-0);
                        # retained as harmless but unvalidated on the 37-song golden corpus.

        if (
            round(abs(b_s0 - n_s0), 4) > max_line_entrance_diff_s
            or round(abs(b_sl - n_sl), 4) > max_line_tail_onset_diff_s
        ):
            continue

        next_line_start = (
            float(out[li + 1].words[0].start)
            if (
                li + 1 < len(out)
                and out[li + 1].words
                and _is_finite_valid_span(
                    out[li + 1].words[0].start, out[li + 1].words[0].end, dur_total
                )
            )
            else dur_total
        )

        bridge_vetoed = [False] * m_words
        strong_uncorroborated_attack = [False] * m_words
        trigger_reasons: list[str | None] = [None] * m_words

        for wi in range(1, m_words):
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

            if cue is not None and round(abs(bs - cue), 4) <= 0.14:
                bridge_vetoed[wi] = True
                continue
            if cue is not None and round(abs(ns - cue), 4) > 0.18:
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

            has_strong_base_attack = (
                db_b >= bfloor + 6.0 and ons_b >= 0.30 and ons_b >= ons_n + 0.12
            )
            neighbor_corroborated = (
                (cue is not None and round(abs(ns - cue), 4) <= 0.12)
                or (ws is not None and round(abs(ns - ws), 4) <= 0.12)
                or (ctc_n >= 0.25 and ctc_n >= ctc_b_wide + 0.18)
            )
            if has_strong_base_attack and not neighbor_corroborated:
                strong_uncorroborated_attack[wi] = True

            if has_strong_base_attack:
                continue

            # When a disputed-island window exists for this line but was NOT executed, treat the
            # missing window as unknown evidence: do not fire marginal (<350ms) shifts blind.
            eff_min_shift = max(min_shift_s, 0.35) if missing_win_evidence else min_shift_s
            if abs(shift_s) < eff_min_shift - 1e-6 or round(ne - ns, 4) < 0.11:
                continue

            f_lo, f_hi = min(fb, fn), max(fb, fn)
            min_btw = min(profile.eff_db[f_lo : f_hi + 1]) if f_hi > f_lo else db_b

            ok_ctc = (
                ctc_n >= 0.50
                and ctc_b_wide <= 0.08
                and (ctc_n - ctc_b_wide) >= 0.42
                and (
                    shift_s > 0.0
                    or (cue is not None and round(abs(ns - cue), 4) <= 0.08)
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
                    (cue is not None and round(abs(ns - cue), 4) <= 0.08)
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
            # Expand right: if wb+1 sits on an uncorroborated strong attack AND wb's Nano onset fits
            # cleanly before wb+1's base start (>= 80ms), SPLIT the edit right at wb+1 instead of dragging wb+1!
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
                wa > 1 and float(nln.words[wa].start) < float(bln.words[wa - 1].start) + 0.08 - 1e-6  # type: ignore[arg-type]
            ):
                wa -= 1

            # Recheck whole connected group: reject if any word is bridge-vetoed OR if a passive neighbor
            # k != wi sits on a strong uncorroborated base acoustic attack.
            if any(
                bridge_vetoed[k] or (k != wi and strong_uncorroborated_attack[k])
                for k in range(wa, wb + 1)
            ):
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
                elif k == wb and ke > right_bound and ks + 0.08 <= right_bound + 1e-6:
                    # Clean split before a protected right neighbor
                    ke = round(right_bound, 3)
                if ks < prev_t - 1e-6 or ke > right_bound + 1e-6 or round(ke - ks, 4) < 0.05:
                    ok_span = False
                    break
                prop.append((k, ks, ke))
                prev_t = ke
            if not ok_span:
                wi = wb + 1
                continue

            first_ks = prop[0][1]
            prev_orig_e = round(float(bln.words[wa - 1].end), 3)  # type: ignore[arg-type]
            if prev_orig_e > first_ks - 0.01 + 1e-6:
                trimmed_e = round(first_ks - 0.02, 3)
                if round(trimmed_e - float(bln.words[wa - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                    wi = wb + 1
                    continue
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
                        trigger_reason=trigger_reasons[k] or f"subspan_bridge_from_w{wi + 1}",
                    )
                )
            wi = wb + 1

    return (out, edits, trimmed_rels) if return_trimmed_releases else (out, edits)


def apply_phase62b_unbroken_sustained_releases(
    lines: list[Line],
    asr_doc: dict[str, Any] | None,
    profile: Any | None,
    *,
    min_gap_s: float = 0.24,
    min_extension_s: float = 0.18,
    max_extension_s: float = 2.50,
) -> tuple[list[Line], list[GeneralizedReleaseExtension]]:
    """Phase 6.2.1B (Experimental): Extend phrase-interior and line-final sustained vowel holds
    strictly while harmonic pitch continuity, Wav2Vec2 CTC phonetic continuity (zero foreign phoneme
    mass `>= 0.25` or re-articulated consonant spike `>= 0.65`), and next-distinct-ASR-token caps
    ALL hold simultaneously across both interior and final words.
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if not out or profile is None:
        return (out, [])

    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return (out, [])

    raw_nf_b = int(getattr(profile, "num_frames", 0) or 0)
    fs = float(profile.frame_s)
    bfloor = float(profile.breath_floor_db)
    eff_db: list[float] = profile.eff_db
    sbr_w: list[float] = profile.sbr_weights
    harm: list[float] = profile.harmonicity
    f0_v: list[bool] = profile.f0_voiced
    f0_m: list[float] = profile.f0_midi
    ons: list[float] = profile.onset_strength
    step: list[float] = profile.note_step_st
    if (
        raw_nf_b <= 0
        or fs <= 0.0
        or not eff_db
        or not sbr_w
        or not harm
        or not f0_v
        or not f0_m
        or not ons
        or not step
    ):
        return (out, [])
    n_f = min(
        raw_nf_b, len(eff_db), len(sbr_w), len(harm), len(f0_v), len(f0_m), len(ons), len(step)
    )
    clp: dict[str, Any] = getattr(profile, "ctc_char_log_posteriors", None) or {}

    raw_chunks = _prefilter_finite_asr_chunks(list((asr_doc or {}).get("chunks") or []))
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
            next_w_s = (
                float(ln.words[wi + 1].start)  # type: ignore[arg-type]
                if (
                    not is_last
                    and _is_finite_valid_span(
                        ln.words[wi + 1].start, ln.words[wi + 1].end, dur_total
                    )
                )
                else (
                    float(out[li + 1].words[0].start)
                    if (
                        li + 1 < len(out)
                        and out[li + 1].words
                        and _is_finite_valid_span(
                            out[li + 1].words[0].start, out[li + 1].words[0].end, dur_total
                        )
                    )
                    else dur_total
                )
            )
            if round(next_w_s - e0, 4) < min_gap_s:
                continue

            w_key = _ascii_alpha_key(w.text)
            # Enforce next-distinct-ASR-token cap across BOTH interior and final words!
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
            chk_hi = min(n_f, fb + 1)
            if not any(f0_v[f] and eff_db[f] >= bfloor + 5.0 for f in range(chk_lo, chk_hi)):
                continue

            seed_hi = min(f_cap, max(fa_tail + 6, fb))
            ref_dbs = eff_db[fa_tail:seed_hi]
            ref_f0s = [f0_m[f] for f in range(fa_tail, seed_hi) if f0_v[f] and f0_m[f] > 0.0]
            if not ref_dbs or not ref_f0s or max(ref_dbs) <= bfloor + 6.0:
                continue

            compat_chars = _phonetic_compatible_hold_chars(w_key)
            foreign_chars = [ch for ch in clp if ch.isalpha() and ch not in compat_chars]
            own_consonants = [ch for ch in clp if ch in compat_chars and ch not in "aeiouywhm"]

            tail_peak_db = max(ref_dbs)
            cur_f0 = sorted(ref_f0s)[len(ref_f0s) // 2]
            last_good_f = fb

            for f in range(fb, f_cap):
                lvl_ok = eff_db[f] >= max(bfloor + 4.5, tail_peak_db - 12.0)
                sbr_ok = sbr_w[f] >= 0.52
                harm_ok = harm[f] >= 0.48
                v_ok = f0_v[f] and f0_m[f] > 0.0 and abs(f0_m[f] - cur_f0) <= 2.6
                # Enforce articulation AND phonetic continuity on BOTH interior and final words!
                artic_ok = ons[f] < 0.25 and step[f] <= 2.4
                phon_ok = True
                if clp:
                    foreign_mass = sum(math.exp(clp[ch][f]) for ch in foreign_chars)
                    own_cons_mass = (
                        sum(math.exp(clp[ch][f]) for ch in own_consonants) if f >= fb + 4 else 0.0
                    )
                    if foreign_mass >= 0.25 or own_cons_mass >= 0.65:
                        phon_ok = False
                if lvl_ok and sbr_ok and harm_ok and v_ok and artic_ok and phon_ok:
                    cur_f0 = 0.85 * cur_f0 + 0.15 * f0_m[f]
                    last_good_f = f + 1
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
    candidate_windows: list[dict[str, Any]] | None = None,
    min_disagreement_ms: float = 350.0,
    max_shift_s: float = 1.80,
    max_line_entrance_diff_s: float = 0.65,
) -> tuple[list[Line], list[int]]:
    """Phase 6.2.1C: Construct surgical sub-span `INTRA-PHRASE ALT` proposals in Studio on
    entrance-anchored lines where `>= 1` interior word (`wi >= 1`) has an un-vetoed corroborated
    disagreement (`>= min_disagreement_ms`).

    Hardened invariants:
    - Never rewrites the entire line: only corroborated non-vetoed interior sub-spans `[wa .. wb]`
      move, leaving all unaffected words' `(start, end)` identical to `bln` (so Studio preserves
      their timestamps and syllable curves untouched, and melismatic/CTC-protected words are never
      overridden).
    - Requires multi-signal corroboration (ASR cue, executed window, or Wav2Vec2 CTC gain — never
      bare pitch steps on trailing words or non-lexical vocables).
    - Sets `review_disagreement_ms` to the exact largest proposed edge delta `max(|Δstart|, |Δend|)`.
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    if not out or len(out) != len(full_nano_lines) or profile is None:
        return (out, [])

    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return (out, [])
    raw_nf_c = int(getattr(profile, "num_frames", 0) or 0)
    eff_c = getattr(profile, "eff_db", None)
    if raw_nf_c <= 0 or not eff_c:
        return (out, [])

    asr_dict = dict(asr_doc or {})
    raw_chunks = _prefilter_finite_asr_chunks(list(asr_dict.get("chunks") or []))
    safe_nano_for_win = [
        nln if _lines_have_valid_matching_words(bln, nln, dur_total) else bln.model_copy(deep=True)
        for bln, nln in zip(out, full_nano_lines, strict=True)
    ]
    bound_win_results = _filter_bound_window_results(candidate_windows, precomputed_window_results)
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        safe_nano_for_win, bound_win_results, base_lines=out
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

    n_f = min(raw_nf_c, len(eff_c))
    bfloor = float(profile.breath_floor_db)
    min_s = round(min_disagreement_ms / 1000.0, 4)
    queued_idxs: list[int] = []

    for li, (bln, nln, wln) in enumerate(zip(out, full_nano_lines, w_lns, strict=True)):
        if bln.review_alt_words or not _lines_have_valid_matching_words(bln, nln, dur_total):
            continue
        if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
            continue

        m_words = len(bln.words)
        b_s0, n_s0 = float(bln.words[0].start), float(nln.words[0].start)  # type: ignore[arg-type]
        if round(abs(b_s0 - n_s0), 4) > max_line_entrance_diff_s:
            continue

        next_lim = (
            float(out[li + 1].words[0].start)
            if (
                li + 1 < len(out)
                and out[li + 1].words
                and _is_finite_valid_span(
                    out[li + 1].words[0].start, out[li + 1].words[0].end, dur_total
                )
            )
            else dur_total
        )

        # Per-word veto & support evaluation (CTC-vetoed words are STRICTLY locked!)
        word_locked = [False] * m_words
        word_supported = [False] * m_words
        word_locked[0] = True  # W1 stays anchored to baseline in 6.2.1C

        for wi in range(1, m_words):
            bw, nw = bln.words[wi], nln.words[wi]
            bs, ns, ne = float(bw.start), float(nw.start), float(nw.end)  # type: ignore[arg-type]
            diff_s = round(abs(ns - bs), 4)
            if (
                diff_s > max_shift_s + 1e-6
                or round(ne - ns, 4) < 0.06
                or _is_vocable_token(bw.text)
            ):
                word_locked[wi] = True
                continue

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
            # Never override strong Wav2Vec2 CTC confirmation at base timestamp!
            if (ctc_b_wide >= 0.32 and ctc_b_wide >= ctc_n - 0.05) or ctc_b_wide >= 0.45:
                word_locked[wi] = True
                continue

            cue_raw = cues[li][wi]
            cue = (
                float(cue_raw) if (cue_raw is not None and math.isfinite(float(cue_raw))) else None
            )
            ws_raw = wln.words[wi].start if (li in cov_set and len(wln.words) == m_words) else None
            ws = float(ws_raw) if (ws_raw is not None and math.isfinite(float(ws_raw))) else None

            if cue is not None and round(abs(bs - cue), 4) <= 0.12:
                word_locked[wi] = True
                continue
            if ws is not None and round(abs(ns - ws), 4) > 0.18:
                word_locked[wi] = True
                continue

            fn = min(n_f - 1, max(0, int(profile.frame_at(ns))))
            db_n = max(profile.eff_db[max(0, fn - 1) : min(n_f, fn + 2)])
            if db_n < bfloor + 4.0:
                word_locked[wi] = True
                continue

            if diff_s < min_s - 1e-6:
                continue

            # Require genuine cross-signal corroboration (ASR cue, executed window, or CTC gain)
            corroborated = (
                (cue is not None and round(abs(ns - cue), 4) <= 0.12)
                or (ws is not None and round(abs(ns - ws), 4) <= 0.12)
                or (ctc_n >= 0.32 and ctc_b_wide <= 0.08)
            )
            if corroborated:
                word_supported[wi] = True

        if not any(word_supported):
            continue

        # Start from exact baseline coordinates and surgically splice ONLY non-locked sub-spans [wa .. wb]
        prop_pairs = [(round(float(w.start), 3), round(float(w.end), 3)) for w in bln.words]  # type: ignore[arg-type]
        applied_any_subspan = False

        wi = 1
        while wi < m_words:
            if not word_supported[wi]:
                wi += 1
                continue
            wa = wb = wi
            while (
                wb + 1 < m_words and float(nln.words[wb].end) > prop_pairs[wb + 1][0] - 0.02 + 1e-6  # type: ignore[arg-type]
            ):
                if (
                    word_locked[wb + 1]
                    and float(nln.words[wb].start) + 0.08 <= prop_pairs[wb + 1][0] - 0.02 + 1e-6  # type: ignore[arg-type]
                ):
                    break
                wb += 1
            while (
                wa > 1 and float(nln.words[wa].start) < prop_pairs[wa - 1][0] + 0.08 - 1e-6  # type: ignore[arg-type]
            ):
                wa -= 1

            if any(word_locked[k] for k in range(wa, wb + 1)):
                wi = wb + 1
                continue

            left_start = prop_pairs[wa - 1][0]
            right_bound = prop_pairs[wb + 1][0] - 0.02 if (wb + 1 < m_words) else (next_lim - 0.02)
            cand_slice: list[tuple[int, float, float]] = []
            ok_sub = True
            prev_t = left_start + 0.06
            for k in range(wa, wb + 1):
                ks = round(float(nln.words[k].start), 3)  # type: ignore[arg-type]
                ke = round(float(nln.words[k].end), 3)  # type: ignore[arg-type]
                if k == m_words - 1:
                    b_last_e = prop_pairs[k][1]
                    if b_last_e >= ks + 0.06 and b_last_e <= right_bound + 0.02 + 1e-6:
                        ke = max(ke, min(b_last_e, round(next_lim - 0.02, 3)))
                elif k == wb:
                    b_wb_e = prop_pairs[k][1]
                    if ke > right_bound and ks + 0.06 <= right_bound + 1e-6:
                        ke = round(right_bound, 3)
                    elif b_wb_e > ke + 0.35 and b_wb_e <= right_bound + 0.02 + 1e-6:
                        # Preserve an existing unbroken voiced hold at the right seam of the sub-span
                        f_ke = min(n_f - 1, max(0, int(profile.frame_at(ke))))
                        f_be = min(n_f, max(f_ke + 1, int(profile.frame_at(b_wb_e))))
                        voiced_frac = sum(
                            1
                            for f in range(f_ke, f_be)
                            if profile.f0_voiced[f] and profile.eff_db[f] >= bfloor + 6.0
                        ) / max(1, f_be - f_ke)
                        if voiced_frac >= 0.70:
                            ke = min(b_wb_e, round(right_bound, 3))
                if ks < prev_t - 1e-6 or ke > right_bound + 1e-6 or round(ke - ks, 4) < 0.05:
                    ok_sub = False
                    break
                cand_slice.append((k, ks, ke))
                prev_t = ke

            if not ok_sub:
                wi = wb + 1
                continue

            first_ks = cand_slice[0][1]
            prev_s, prev_e = prop_pairs[wa - 1]
            new_prev_e = prev_e
            if prev_e > first_ks - 0.01 + 1e-6:
                # Never clip a preceding word's sustained release by >450ms in an ALT suggestion!
                if prev_e - (first_ks - 0.02) > 0.45 or (first_ks - 0.02) - prev_s < 0.05:
                    wi = wb + 1
                    continue
                new_prev_e = round(first_ks - 0.02, 3)

            prop_pairs[wa - 1] = (prev_s, new_prev_e)
            for k, ks, ke in cand_slice:
                prop_pairs[k] = (ks, ke)
            applied_any_subspan = True
            wi = wb + 1

        if not applied_any_subspan:
            continue

        # Extend any newly opened voiced interior holds inside the surgical ALT line only on moved words
        moved_indices = {
            k
            for k, (bw, (ps, pe)) in enumerate(zip(bln.words, prop_pairs, strict=True))
            if abs(float(bw.start) - ps) > 1e-4 or abs(float(bw.end) - pe) > 1e-4  # type: ignore[arg-type]
        }
        if not moved_indices:
            continue

        temp_line = Line(
            words=[
                Word(text=bw.text, start=ps, end=pe, role=bw.role)
                for bw, (ps, pe) in zip(bln.words, prop_pairs, strict=True)
            ]
        )
        ext_lines, _ = apply_phase62b_unbroken_sustained_releases([temp_line], asr_doc, profile)
        for k in range(m_words):
            if k in moved_indices:
                ew = ext_lines[0].words[k]
                prop_pairs[k] = (round(float(ew.start), 3), round(float(ew.end), 3))  # type: ignore[arg-type]

        # Reject if shifting a word forward leaves an unexplained >=0.45s actively voiced singing gap
        # (melismatic hold like "o-o-on" where baseline captured the real note onset and Nano only caught the tail)
        orphaned_voiced_melisma = False
        for k in range(1, m_words):
            orig_s = float(bln.words[k].start)  # type: ignore[arg-type]
            new_s = prop_pairs[k][0]
            prev_new_e = prop_pairs[k - 1][1]
            if new_s > orig_s + 0.35 and (new_s - prev_new_e) >= 0.45:
                f_ga = min(n_f - 1, max(0, int(profile.frame_at(max(orig_s, prev_new_e) + 0.04))))
                f_gb = min(n_f, max(f_ga + 1, int(profile.frame_at(new_s - 0.04))))
                if f_gb - f_ga >= 12:
                    v_frac = sum(
                        1
                        for f in range(f_ga, f_gb)
                        if profile.f0_voiced[f] and profile.eff_db[f] >= bfloor + 8.0
                    ) / float(f_gb - f_ga)
                    if v_frac >= 0.65:
                        orphaned_voiced_melisma = True
                        break
        if orphaned_voiced_melisma:
            continue

        if any(e - s < 0.04 - 1e-6 for s, e in prop_pairs):
            continue
        if any(u[1] > v[0] + 1e-6 for u, v in zip(prop_pairs, prop_pairs[1:], strict=False)):
            continue

        # True maximum boundary movement across BOTH starts and ends (never understates the edit!)
        true_max_delta_ms = round(
            max(
                max(
                    abs(ps - float(bw.start)),  # type: ignore[arg-type]
                    abs(pe - float(bw.end)),  # type: ignore[arg-type]
                )
                * 1000.0
                for bw, (ps, pe) in zip(bln.words, prop_pairs, strict=True)
            ),
            1,
        )
        if true_max_delta_ms < min_disagreement_ms - 1e-3:
            continue

        bln.review_uncertain = True
        bln.review_reason = "INTRA-PHRASE ALT"
        bln.review_disagreement_ms = true_max_delta_ms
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


def apply_phase622_early_onset_and_seam_fusion(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    include_windowless_candidates_for_selection: bool = False,
) -> tuple[list[Line], list[IntraPhraseOnsetEdit], list[TrimmedPrecedingRelease]]:
    """Phase 6.2.2: General post-vocal dead-span rescue, post-silence vocal-entrance snap, and
    word-body-aware corroborated intra-phrase seam fusion.

    Closes three structural blind spots in `6.2.1A` without song-specific thresholds:
    1. `dead_span_silence_starvation`: Symmetric `shift_s <= -0.25s` counterpart to `ok_silence` when
       an interior/trailing word's core `[bs, be - 40ms]` sits entirely in post-word unvoiced silence
       while Nano's `[ns, ne]` sits in active `SwiftF0`-voiced singing corroborated by CTC/ASR/window.
    2. `post_silence_vocal_entrance`: Delayed line openings (`wi == 0`, `shift_s <= -0.25s`) preceded
       by silence where unbroken voiced singing enters `>= 200 ms` before `bs`, snapped directly onto
       the physical vocal entrance frame inside `[ns, bs]`.
    3. `corroborated_intraphrase_seam`: Evaluates word-body vocal energy over `[ns - 20ms, min(ne, ns + 140ms)]`
       (fixing `6.2.1A`/`8.2A`'s `±20 ms` pre-voicing lead-in veto) when Full Nano agrees within
       `<= 85 ms` with Free-ASR and/or local Windowed Nano, guarded by `SwiftF0` note-step anchors,
       fresh post-silence base attacks, `<= 0.80s` release caps, dual-lane overlap invariance, and
       line-level `compute_word_synchronous_ctc_posterior` non-degradation.
    """
    out = [ln.model_copy(deep=True) for ln in base_lines]
    if not out or len(out) != len(full_nano_lines) or profile is None:
        return (out, [], [])

    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return (out, [], [])
    raw_nf_622 = int(getattr(profile, "num_frames", 0) or 0)
    eff_622 = getattr(profile, "eff_db", None)
    ons_622 = getattr(profile, "onset_strength", None)
    step_622 = getattr(profile, "note_step_st", None)
    f0v_622 = getattr(profile, "f0_voiced", None)
    if raw_nf_622 <= 0 or not eff_622 or not ons_622 or not step_622 or not f0v_622:
        return (out, [], [])

    exec_wins = _filter_bound_window_results(candidate_windows, window_results)
    unexec_win_lines = _unexecuted_window_covered_lines(candidate_windows, exec_wins)
    safe_nano_for_win = [
        nln if _lines_have_valid_matching_words(bln, nln, dur_total) else bln.model_copy(deep=True)
        for bln, nln in zip(out, full_nano_lines, strict=True)
    ]
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        safe_nano_for_win, exec_wins, base_lines=out
    )

    asr_dict = asr_doc or {}
    raw_chunks = _prefilter_finite_asr_chunks(list(asr_dict.get("chunks") or []))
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

    n_f = min(raw_nf_622, len(eff_622), len(ons_622), len(step_622), len(f0v_622))
    bfloor = float(profile.breath_floor_db)
    ctc_map = getattr(profile, "ctc_char_log_posteriors", None)
    p_fs = float(getattr(profile, "frame_s", 0.02) or 0.02)
    initial_lines_snapshot = [ln.model_copy(deep=True) for ln in out]
    base_overlaps = _count_explicit_lane_finite_overlaps(out)
    edits: list[IntraPhraseOnsetEdit] = []
    trimmed_rels: list[TrimmedPrecedingRelease] = []

    for li, (bln, nln, wln) in enumerate(zip(out, full_nano_lines, w_lns, strict=True)):
        if not _lines_have_valid_matching_words(bln, nln, dur_total):
            continue
        if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
            continue

        m_words = len(bln.words)
        missing_win_evidence = li in unexec_win_lines
        b_s0, n_s0 = float(bln.words[0].start), float(nln.words[0].start)  # type: ignore[arg-type]
        b_sl, n_sl = float(bln.words[-1].start), float(nln.words[-1].start)  # type: ignore[arg-type]
        if round(abs(b_s0 - n_s0), 4) > 1.15 or round(abs(b_sl - n_sl), 4) > 1.35:
            continue

        orig_line_ctc = (
            compute_word_synchronous_ctc_posterior(bln, ctc_map, p_fs) if ctc_map else None
        )
        prev_end = (
            float(out[li - 1].words[-1].end)
            if (
                li > 0
                and out[li - 1].words
                and _is_finite_valid_span(
                    out[li - 1].words[-1].start, out[li - 1].words[-1].end, dur_total
                )
            )
            else 0.0
        )
        next_line_s = (
            float(out[li + 1].words[0].start)
            if (
                li + 1 < len(out)
                and out[li + 1].words
                and _is_finite_valid_span(
                    out[li + 1].words[0].start, out[li + 1].words[0].end, dur_total
                )
            )
            else dur_total
        )

        trig: list[str | None] = [None] * m_words
        veto = [False] * m_words
        strong_att = [False] * m_words
        tri_consensus = [False] * m_words
        eff_ns = [float(w.start) for w in nln.words]  # type: ignore[arg-type]

        for wi in range(m_words):
            bw, nw = bln.words[wi], nln.words[wi]
            bs, be = float(bw.start), float(bw.end)  # type: ignore[arg-type]
            ns, ne = float(nw.start), float(nw.end)  # type: ignore[arg-type]
            sh = round(ns - bs, 4)
            if abs(sh) > 1.25 + 1e-6 or round(ne - ns, 4) < 0.06:
                veto[wi] = True
                continue

            cue_raw = cues[li][wi]
            cue = (
                float(cue_raw) if (cue_raw is not None and math.isfinite(float(cue_raw))) else None
            )
            ws_raw = wln.words[wi].start if (li in cov_set and len(wln.words) == m_words) else None
            ws = float(ws_raw) if (ws_raw is not None and math.isfinite(float(ws_raw))) else None

            if cue is not None and round(abs(bs - cue), 4) <= 0.12:
                veto[wi] = True
                continue
            if ws is not None and round(abs(bs - ws), 4) <= 0.10:
                veto[wi] = True
                continue
            if cue is not None and round(abs(ns - cue), 4) > 0.15:
                veto[wi] = True
                continue
            if ws is not None and round(abs(ns - ws), 4) > 0.15:
                veto[wi] = True
                continue

            fb = min(n_f - 1, max(0, int(profile.frame_at(bs))))
            fbe_core = min(n_f, max(fb + 1, int(profile.frame_at(max(bs + 0.02, be - 0.04))) + 1))
            fn = min(n_f - 1, max(0, int(profile.frame_at(ns))))
            fne_full = min(n_f, max(fn + 1, int(profile.frame_at(ne)) + 1))
            fne_body = min(n_f, max(fn + 2, int(profile.frame_at(min(ne, ns + 0.14))) + 1))

            db_b = max(profile.eff_db[max(0, fb - 1) : min(n_f, fb + 2)])
            db_n_body = max(profile.eff_db[max(0, fn - 1) : fne_body])
            if db_n_body < bfloor + 4.0:
                veto[wi] = True
                continue

            ons_b = max(profile.onset_strength[max(0, fb - 1) : min(n_f, fb + 3)])
            ons_n_body = max(profile.onset_strength[max(0, fn - 1) : min(n_f, fn + 6)])
            step_b = max(profile.note_step_st[max(0, fb - 1) : min(n_f, fb + 3)])
            step_n = max(profile.note_step_st[max(0, fn - 1) : min(n_f, fn + 4)])

            ak = _ascii_alpha_key(bw.text)
            cb = _ctc_first_char_peak(profile, ak, bs, pre_s=0.05, post_s=0.18) if ak else 0.0
            cn = _ctc_first_char_peak(profile, ak, ns, pre_s=0.05, post_s=0.18) if ak else 0.0
            if (cb >= 0.34 and cb >= cn - 0.04) or cb >= 0.45:
                veto[wi] = True
                continue

            pre_b_min = min(profile.eff_db[max(0, fb - 4) : max(1, fb)])
            fresh_post_silence_attack = (
                sh > 0.0 and pre_b_min <= bfloor - 4.0 and ons_b >= 0.25 and db_b >= bfloor + 3.0
            )
            note_step_anchor = (
                ws is None
                and not include_windowless_candidates_for_selection
                and step_b >= 3.0
                and step_b >= step_n + 1.5
                and db_b >= bfloor + 6.0
            )
            has_att = (
                (db_b >= bfloor + 6.5 and ons_b >= 0.30 and ons_b >= ons_n_body + 0.10)
                or fresh_post_silence_attack
                or note_step_anchor
            )
            corrob = (
                ws is not None
                and round(abs(ns - ws), 4) <= 0.085
                and cue is not None
                and round(abs(ns - cue), 4) <= 0.085
            ) or (
                ws is not None
                and round(abs(ns - ws), 4) <= 0.085
                and cn >= 0.28
                and cn >= cb + 0.20
            )
            if has_att and not corrob:
                strong_att[wi] = True
                continue

            if abs(sh) < 0.25 - 1e-6 or round(ne - ns, 4) < 0.08:
                continue

            cue_ok = (
                cue is not None
                and round(abs(ns - cue), 4) <= 0.085
                and round(abs(bs - cue), 4) >= 0.16
            )
            win_ok = (
                ws is not None
                and round(abs(ns - ws), 4) <= 0.085
                and round(abs(bs - ws), 4) >= 0.16
            )
            tri_consensus[wi] = bool(cue_ok and win_ok)

            # 1. Dead-span post-vocal silence starvation (sh <= -0.25s)
            if wi >= 1 and sh <= -0.25 + 1e-6:
                b_voiced_cnt = sum(
                    1
                    for f in range(fb, fbe_core)
                    if profile.f0_voiced[f] and profile.eff_db[f] >= bfloor + 4.0
                )
                b_core_max_db = max(profile.eff_db[fb:fbe_core])
                n_voiced_cnt = sum(
                    1
                    for f in range(fn, fne_full)
                    if profile.f0_voiced[f] and profile.eff_db[f] >= bfloor + 6.0
                )
                if (
                    b_voiced_cnt == 0
                    and b_core_max_db <= bfloor + 2.0
                    and n_voiced_cnt >= 3
                    and db_n_body >= bfloor + 8.0
                    and (
                        (cn >= 0.20 and cn >= cb + 0.15)
                        or cue_ok
                        or win_ok
                        or (include_windowless_candidates_for_selection and ws is None)
                    )
                    and not (missing_win_evidence and not cue_ok and cn < 0.20)
                ):
                    trig[wi] = "dead_span_silence_starvation"

            # 2. Unbroken voiced entrance after silence (wi == 0, sh <= -0.25s)
            if wi == 0 and sh <= -0.25 + 1e-6 and trig[wi] is None:
                f_pre_a = max(0, int(profile.frame_at(max(0.0, ns - 0.32))))
                f_pre_b = max(f_pre_a + 1, fn + 1)
                pre_quiet = min(profile.eff_db[f_pre_a:f_pre_b]) <= bfloor + 2.0
                entry_f: int | None = None
                for f_cand in range(fn, max(fn, fb - 2)):
                    if profile.eff_db[f_cand] >= bfloor + 6.0 and profile.f0_voiced[f_cand]:
                        silent_run = 0
                        broken = False
                        for f_chk in range(f_cand, fb):
                            if profile.eff_db[f_chk] <= bfloor + 0.5:
                                silent_run += 1
                                if silent_run >= 2:
                                    broken = True
                                    break
                            else:
                                silent_run = 0
                        if not broken and (fb - f_cand) >= 3:
                            entry_f = f_cand
                            break
                if (
                    pre_quiet
                    and entry_f is not None
                    and (
                        cue_ok
                        or win_ok
                        or (cn >= 0.35 and cn >= cb + 0.25)
                        or include_windowless_candidates_for_selection
                    )
                    and cn >= cb + 0.10
                    and not (missing_win_evidence and not cue_ok and cn < 0.35)
                ):
                    snapped_s = round(max(ns, entry_f * p_fs - 0.02), 3)
                    if round(bs - snapped_s, 4) >= 0.20 and snapped_s < ne - 0.06:
                        eff_ns[0] = snapped_s
                        trig[0] = "post_silence_vocal_entrance"

            # 3. Corroborated intra-phrase seam with word-body energy lookahead
            if (
                wi >= 1
                and trig[wi] is None
                and abs(sh) >= 0.28 - 1e-6
                and (
                    (cue_ok and win_ok)
                    or (not missing_win_evidence and cue_ok and ws is None and cn >= cb + 0.04)
                    or (win_ok and cue is None and cn >= cb + 0.08)
                    or (
                        include_windowless_candidates_for_selection
                        and ws is None
                        and (cue_ok or (cue is None and cn >= cb + 0.08))
                    )
                )
            ):
                trig[wi] = "corroborated_intraphrase_seam"

        wi = 0
        while wi < m_words:
            tr_reason = trig[wi]
            if tr_reason is None:
                wi += 1
                continue
            wa = wb = wi
            while (
                wb + 1 < m_words
                and float(nln.words[wb].end) > float(bln.words[wb + 1].start) - 0.02 + 1e-6  # type: ignore[arg-type]
            ):
                if (
                    strong_att[wb + 1]
                    and trig[wb + 1] is None
                    and eff_ns[wb] + 0.08 <= float(bln.words[wb + 1].start) - 0.02 + 1e-6  # type: ignore[arg-type]
                ):
                    break
                wb += 1
            while wa > 0 and eff_ns[wa] < float(bln.words[wa - 1].start) + 0.08 - 1e-6:  # type: ignore[arg-type]
                wa -= 1

            if any(veto[k] or (k != wi and strong_att[k]) for k in range(wa, wb + 1)):
                wi = wb + 1
                continue
            if wa > 0 and abs(float(bln.words[wa - 1].end) - (eff_ns[wa] - 0.02)) > 0.80:  # type: ignore[arg-type]
                wi = wb + 1
                continue

            left_b = (
                (float(bln.words[wa - 1].start) + 0.06)  # type: ignore[arg-type]
                if wa > 0
                else (
                    max(0.0, prev_end + 0.02) if (li > 0 and prev_end <= eff_ns[0] + 0.05) else 0.0
                )
            )
            right_b = (
                (float(bln.words[wb + 1].start) - 0.02)  # type: ignore[arg-type]
                if (wb + 1 < m_words)
                else max(next_line_s - 0.02, round(float(bln.words[-1].end), 3))  # type: ignore[arg-type]
            )

            prop: list[tuple[int, float, float]] = []
            ok_sp = True
            pt = left_b
            for k in range(wa, wb + 1):
                ks = round(eff_ns[k], 3)
                ke = round(float(nln.words[k].end), 3)  # type: ignore[arg-type]
                b_ke = round(float(bln.words[k].end), 3)  # type: ignore[arg-type]
                if k == m_words - 1:
                    if trig[k] != "dead_span_silence_starvation" and b_ke >= ks + 0.08:
                        ke = max(ke, b_ke)
                elif k == wb:
                    if ke > right_b and ks + 0.08 <= right_b + 1e-6:
                        ke = round(right_b, 3)
                    elif (
                        trig[k] != "dead_span_silence_starvation"
                        and b_ke <= right_b + 1e-6
                        and b_ke > ke
                    ):
                        ke = b_ke
                if ks < pt - 1e-6 or ke > right_b + 1e-6 or round(ke - ks, 4) < 0.05:
                    ok_sp = False
                    break
                if trig[k] != "dead_span_silence_starvation" and abs(b_ke - ke) > 0.80:
                    ok_sp = False
                    break
                prop.append((k, ks, ke))
                pt = ke
            if not ok_sp:
                wi = wb + 1
                continue

            cand_w = [w.model_copy(deep=True) for w in bln.words]
            trimmed_record: TrimmedPrecedingRelease | None = None
            if wa > 0:
                prev_orig_e = round(float(cand_w[wa - 1].end), 3)  # type: ignore[arg-type]
                if prev_orig_e > prop[0][1] - 0.01 + 1e-6:
                    te = round(prop[0][1] - 0.02, 3)
                    if round(te - float(cand_w[wa - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                        wi = wb + 1
                        continue
                    cand_w[wa - 1].end = te
                    cand_w[wa - 1].curve = None
                    trimmed_record = TrimmedPrecedingRelease(
                        line_idx=li,
                        word_idx=wa - 1,
                        word_text=cand_w[wa - 1].text,
                        original_end_s=prev_orig_e,
                        trimmed_end_s=te,
                        caused_by_word_idx=wa,
                    )
            for k, ks, ke in prop:
                cand_w[k].start = ks
                cand_w[k].end = ke
                cand_w[k].curve = None

            if ctc_map and not include_windowless_candidates_for_selection:
                cb_line = compute_word_synchronous_ctc_posterior(bln, ctc_map, p_fs)
                ca_line = compute_word_synchronous_ctc_posterior(Line(words=cand_w), ctc_map, p_fs)
                if tr_reason == "dead_span_silence_starvation":
                    ctc_ok = cb_line is None or ca_line is None or ca_line >= cb_line - 0.015
                elif tri_consensus[wi]:
                    ctc_ok = (
                        cb_line is None
                        or ca_line is None
                        or (
                            ca_line >= cb_line - 0.025
                            and (orig_line_ctc is None or ca_line >= orig_line_ctc - 0.010)
                        )
                    )
                else:
                    ctc_ok = cb_line is None or ca_line is None or ca_line >= cb_line + 0.002
                if not ctc_ok:
                    wi = wb + 1
                    continue

            pre_step_lines = [ln.model_copy(deep=True) for ln in out]
            old_words = bln.words
            bln.words = cand_w
            cur_lo, cur_bo = _count_explicit_lane_finite_overlaps(out)
            if (
                cur_lo > base_overlaps[0]
                or cur_bo > base_overlaps[1]
                or not _explicit_lane_overlaps_non_enlarging_ms(pre_step_lines, out)
                or not _explicit_lane_overlaps_non_enlarging_ms(initial_lines_snapshot, out)
            ):
                bln.words = old_words
                wi = wb + 1
                continue

            if trimmed_record is not None:
                trimmed_rels.append(trimmed_record)
            for k, ks, ke in prop:
                edits.append(
                    IntraPhraseOnsetEdit(
                        line_idx=li,
                        word_idx=k,
                        word_text=cand_w[k].text,
                        original_start_s=round(float(old_words[k].start), 3),  # type: ignore[arg-type]
                        original_end_s=round(float(old_words[k].end), 3),  # type: ignore[arg-type]
                        new_start_s=ks,
                        new_end_s=ke,
                        trigger_reason=tr_reason
                        if k == wi
                        else f"connected_from_w{wi}_{tr_reason}",
                    )
                )
            wi = wb + 1

    return (out, edits, trimmed_rels)


def run_phase62_intraphrase_fusion(
    phase591_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    precomputed_window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    window_runner: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    enable_62a_onsets: bool = True,
    enable_622_early_seams: bool = False,
    enable_62b_releases: bool = True,
    enable_62c_review_queue: bool = True,
) -> Phase62IntraPhraseFusionResult:
    """Execute opt-in Phase 6.2.1 (`6.2.1A` -> optional `6.2.2` -> `6.2.1B` -> `6.2.1C`) on top of
    canonical Phase 5.9.1 output, sharing identical selective window selection
    (`select_phase62_disagreement_windows`) between online production (`window_runner`) and offline
    benchmarks, and verifying zero intra-lane overlaps before returning.
    """
    base_lo, base_bo = _count_explicit_lane_finite_overlaps(phase591_lines)
    cur_lines = [ln.model_copy(deep=True) for ln in phase591_lines]
    onset_edits: list[IntraPhraseOnsetEdit] = []
    trimmed_rels: list[TrimmedPrecedingRelease] = []
    rel_exts: list[GeneralizedReleaseExtension] = []
    queued_idxs: list[int] = []

    sel_wins = (
        select_phase62_disagreement_windows(
            candidate_windows,
            cur_lines,
            full_nano_lines,
            profile=profile,
            asr_doc=asr_doc,
            enable_622_early_seams=enable_622_early_seams,
        )
        if (enable_62a_onsets or enable_622_early_seams or enable_62c_review_queue)
        else []
    )
    sel_win_ids = [str(w.get("window_id", "")) for w in sel_wins if w.get("window_id")]

    effective_wins = _filter_bound_window_results(
        candidate_windows if candidate_windows is not None else (sel_wins or None),
        precomputed_window_results,
    )
    if window_runner is not None and sel_wins:
        have_ids = {str(w.get("window_id", "")) for w in effective_wins if w.get("window_id")}
        missing_specs = [w for w in sel_wins if str(w.get("window_id", "")) not in have_ids]
        if missing_specs:
            fresh_wins = _filter_bound_window_results(
                candidate_windows if candidate_windows is not None else sel_wins,
                list(window_runner(missing_specs) or []),
            )
            effective_wins.extend(fresh_wins)

    if enable_62a_onsets:
        res_a = apply_phase62a_cross_encoder_intraphrase_onsets(
            cur_lines,
            full_nano_lines,
            asr_doc,
            effective_wins,
            profile,
            candidate_windows=candidate_windows,
            return_trimmed_releases=True,
        )
        cur_lines, onset_edits, trimmed_rels = res_a  # type: ignore[misc]

    if enable_622_early_seams:
        cur_lines, eds_622, trims_622 = apply_phase622_early_onset_and_seam_fusion(
            cur_lines,
            full_nano_lines,
            asr_doc,
            effective_wins,
            profile,
            candidate_windows=candidate_windows,
        )
        onset_edits = list(onset_edits) + list(eds_622)
        trimmed_rels = list(trimmed_rels) + list(trims_622)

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
            effective_wins,
            profile,
            candidate_windows=candidate_windows,
        )

    lo, bo = _count_explicit_lane_finite_overlaps(cur_lines)
    if (
        lo > base_lo
        or bo > base_bo
        or not _explicit_lane_overlaps_non_enlarging_ms(phase591_lines, cur_lines)
    ):
        raise DeepcutsError(
            f"Phase 6.2.1 intra-phrase fusion produced intra-lane overlaps: lead={lo}, backing={bo}"
        )

    return Phase62IntraPhraseFusionResult(
        lines=cur_lines,
        onset_edits=onset_edits,
        trimmed_preceding_releases=trimmed_rels,
        release_extensions=rel_exts,
        queued_intraphrase_alt_indices=queued_idxs,
        selected_window_ids=sel_win_ids,
    )
